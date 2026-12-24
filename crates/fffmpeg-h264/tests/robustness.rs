//! Damaged input must produce errors or frames, never a panic, a hang or a frame of
//! the wrong size. Every test runs under a watchdog, and the rounds alternate between
//! decoding on the calling thread and frame threading with different thread counts.
mod common;
use common::*;
use fffmpeg_core::{Decoder, Packet};
use fffmpeg_h264::H264Decoder;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

fn damage(packets: &[Packet], rng: &mut Rng, mode: usize) -> Vec<Packet> {
    let mut out = Vec::with_capacity(packets.len());
    for p in packets {
        let mut p = p.clone();
        match mode {
            // Flip random bytes, sparing the first few so that some packets survive.
            0 => {
                if rng.below(3) == 0 && p.data.len() > 8 {
                    for _ in 0..1 + rng.below(4) {
                        let i = rng.below(p.data.len());
                        p.data[i] ^= 1 << rng.below(8);
                    }
                }
            }
            // Truncate.
            1 => {
                if rng.below(4) == 0 {
                    let n = rng.below(p.data.len() + 1);
                    p.data.truncate(n);
                }
            }
            // Drop packets (missing references, frame number gaps).
            2 => {
                if rng.below(5) == 0 {
                    continue;
                }
            }
            // Overwrite a run with random bytes.
            3 => {
                if rng.below(4) == 0 && p.data.len() > 16 {
                    let start = rng.below(p.data.len());
                    let end = (start + 1 + rng.below(32)).min(p.data.len());
                    for b in &mut p.data[start..end] {
                        *b = rng.next() as u8;
                    }
                }
            }
            // Shuffle neighbouring packets.
            _ => {
                if rng.below(4) == 0 {
                    if let Some(prev) = out.pop() {
                        out.push(p);
                        p = prev;
                    }
                }
            }
        }
        out.push(p);
    }
    out
}

/// Thread counts the rounds cycle through.
const THREADS: [usize; 5] = [1, 4, 2, 16, 3];

#[test]
fn damaged_streams_do_not_panic() {
    with_watchdog("damaged streams", 900, damaged_streams);
}

fn damaged_streams() {
    if !have_ffmpeg() || !have_encoder("libx264") {
        eprintln!("skipping: ffmpeg / libx264 not found");
        return;
    }
    let src = "testsrc2=s=176x144:r=25,rotate=a=t*0.7:c=gray,noise=alls=12:allf=t";
    let streams = [
        ("cabac.mp4", "-c:v libx264 -profile:v high -bf 3 -refs 4 -x264-params b-pyramid=normal:weightp=2:weightb=1"),
        ("cavlc.mp4", "-c:v libx264 -profile:v baseline -refs 3 -slices 3"),
        ("temporal.h264", "-c:v libx264 -profile:v main -bf 2 -x264-params direct=temporal:slices=2"),
        ("cavlc_b.h264", "-c:v libx264 -profile:v main -coder 0 -bf 2 -x264-params weightb=1 -g 10"),
        (
            "mbaff.mp4",
            "-c:v libx264 -profile:v high -flags +ildct+ilme -bf 3 -refs 4 -x264-params b-pyramid=normal:weightb=1:direct=temporal",
        ),
        ("mbaff_cavlc.h264", "-c:v libx264 -profile:v main -coder 0 -flags +ildct+ilme -bf 2 -refs 3 -slices 2 -g 10"),
    ];
    let tmp = TempDir::new("robust");
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut inputs = Vec::new();
    for (name, enc) in streams {
        let file = tmp.path(name);
        encode(src, 30, &format!("-pix_fmt yuv420p {enc}"), &file).expect("encode");
        inputs.push((name.to_string(), file, Some((176, 144))));
    }
    // Field pictures (with and without adaptive frames), when the conformance streams
    // are there.
    if let Some(dir) = conformance_dir() {
        const NAMES: [&str; 6] =
            ["CABREF3_Sand_D", "CAFI1_SVA_C", "CVMP_MOT_FLD_L30_B", "CAPA1_TOSHIBA_B", "CAPAMA3_Sand_F", "MR9_BT_B"];
        for file in conformance_files(&dir) {
            let name = file.file_stem().unwrap().to_string_lossy().into_owned();
            if NAMES.contains(&name.as_str()) {
                inputs.push((name, file, None));
            }
        }
    }
    for (name, file, size) in inputs {
        let (params, packets) = read_packets(&file);
        for round in 0..300 {
            let damaged = damage(&packets, &mut rng, round % 5);
            // Every few rounds the parameter sets in the extradata are damaged as well.
            let mut params = params.clone();
            if round % 7 == 3 && params.extradata.len() > 12 {
                for _ in 0..1 + rng.below(3) {
                    let i = 6 + rng.below(params.extradata.len() - 6);
                    params.extradata[i] ^= 1 << rng.below(8);
                }
            }
            let Ok(mut dec) = H264Decoder::with_threads(&params, THREADS[round / 5 % 5]) else { continue };
            if round % 2 == 1 {
                dec.set_dsp(fffmpeg_h264::dsp::Dsp::scalar());
            }
            let (frames, _errors) = decode_all(&mut dec, &damaged);
            assert!(frames.len() <= packets.len() + 16, "{name}: too many frames");
            for f in &frames {
                assert_eq!(f.planes.len(), 3);
                assert_eq!(f.planes[0].data.len(), f.width * f.height);
                assert_eq!(f.planes[1].data.len(), f.width.div_ceil(2) * f.height.div_ceil(2));
                if let (Some(size), true) = (size, round % 7 != 3) {
                    assert_eq!((f.width, f.height), size, "{name}: frame size changed");
                }
            }
        }
    }
}

/// Random slice data behind intact parameter sets and slice headers reaches the
/// macroblock parsers with arbitrary syntax elements.
#[test]
fn random_slice_data_does_not_panic() {
    with_watchdog("random slice data", 900, random_slice_data);
}

fn random_slice_data() {
    if !have_ffmpeg() || !have_encoder("libx264") {
        eprintln!("skipping: ffmpeg / libx264 not found");
        return;
    }
    let src = "testsrc2=s=64x48:r=25,noise=alls=20:allf=t";
    let streams = [
        ("cabac.h264", "-c:v libx264 -profile:v high -bf 2 -refs 3 -x264-params weightp=2:weightb=1:direct=temporal"),
        ("cavlc.h264", "-c:v libx264 -profile:v main -coder 0 -bf 2 -refs 3"),
        (
            "mbaff.h264",
            "-c:v libx264 -profile:v high -flags +ildct+ilme -bf 2 -refs 3 -x264-params weightb=1:direct=temporal",
        ),
        ("mbaff_cavlc.h264", "-c:v libx264 -profile:v main -coder 0 -flags +ildct+ilme -bf 2 -refs 3"),
    ];
    let tmp = TempDir::new("random");
    let mut rng = Rng(0x1234_5678_9abc_def1);
    for (name, enc) in streams {
        let file = tmp.path(name);
        encode(src, 12, &format!("-pix_fmt yuv420p {enc}"), &file).expect("encode");
        let (params, packets) = read_packets(&file);
        for round in 0..1500 {
            let mut dec = H264Decoder::with_threads(&params, THREADS[round % 5]).expect("decoder");
            if round % 2 == 1 {
                dec.set_dsp(fffmpeg_h264::dsp::Dsp::scalar());
            }
            let mut damaged = packets.clone();
            for p in damaged.iter_mut().skip(1) {
                if rng.below(2) == 0 {
                    continue;
                }
                // Keep the first bytes (start code, NAL header, most of the slice
                // header) and randomise from a random point on.
                let keep = (5 + rng.below(12)).min(p.data.len());
                let zero_bias = rng.below(3) == 0;
                for b in &mut p.data[keep..] {
                    *b = if zero_bias && rng.below(4) != 0 { 0 } else { rng.next() as u8 };
                }
            }
            let (frames, _) = decode_all(&mut dec, &damaged);
            assert!(frames.len() <= packets.len() + 16);
        }
    }
}

/// Garbage extradata and packets are rejected or ignored.
#[test]
fn garbage_input_is_handled() {
    with_watchdog("garbage input", 900, garbage_input);
}

fn garbage_input() {
    let mut rng = Rng(42);
    for round in 0..2000 {
        let mut params = fffmpeg_core::CodecParameters::new(fffmpeg_core::CodecId::H264);
        let n = rng.below(64);
        let mut extra: Vec<u8> = (0..n).map(|_| rng.next() as u8).collect();
        if round % 2 == 0 && extra.len() > 4 {
            extra[..4].copy_from_slice(&[0, 0, 0, 1]);
        } else if round % 3 == 0 && !extra.is_empty() {
            extra[0] = 1;
        }
        params.extradata = extra;
        let Ok(mut dec) = H264Decoder::with_threads(&params, THREADS[round % 5]) else { continue };
        for _ in 0..4 {
            let len = rng.below(200);
            let mut data: Vec<u8> = (0..len).map(|_| rng.next() as u8).collect();
            if data.len() > 5 {
                data[..4].copy_from_slice(&[0, 0, 0, 1]);
                data[4] = [0x65, 0x41, 0x67, 0x68, 0x01][rng.below(5)];
            }
            let mut p = Packet::new(0, data);
            p.pts = Some(0);
            let _ = dec.send_packet(&p);
            while dec.receive_frame().is_ok() {}
        }
        let _ = dec.flush();
        while dec.receive_frame().is_ok() {}
    }
}
