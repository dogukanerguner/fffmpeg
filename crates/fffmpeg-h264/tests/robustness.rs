//! Damaged input must produce errors or frames, never a panic, a hang or a frame whose
//! planes do not fit its size, and the same input must always decode to the same
//! frames. Every test runs under a watchdog, and the rounds alternate between decoding
//! on the calling thread and frame threading with different thread counts.
//!
//! The damage is pseudo-random with a fixed seed, and every round has its own
//! generator, derived from the seed, the stream and the round number. A failure names
//! all three and a checksum of the undamaged stream (the streams are made with the
//! system's ffmpeg, so they differ between machines). `FFFMPEG_H264_TEST_SEED` selects
//! another seed, `FFFMPEG_H264_TEST_ONLY=<stream>:<round>` runs one round only, and with `FFFMPEG_H264_TEST_DUMP=<directory>` the input of a failing
//! round is written there (extradata and packets, each with a 32-bit big-endian length
//! in front).
mod common;
use common::*;
use fffmpeg_core::{CodecParameters, Decoder, Packet, PixelKind, VideoFrame};
use fffmpeg_h264::H264Decoder;

struct Rng(u64);

/// The seed all rounds derive from: `FFFMPEG_H264_TEST_SEED` (decimal or 0x hex), else
/// a constant.
fn seed() -> u64 {
    let Ok(v) = std::env::var("FFFMPEG_H264_TEST_SEED") else { return 0x9e37_79b9_7f4a_7c15 };
    let v = v.trim();
    match v.strip_prefix("0x") {
        Some(h) => u64::from_str_radix(h, 16),
        None => v.parse(),
    }
    .expect("FFFMPEG_H264_TEST_SEED: not a number")
}

fn fnv(h: u64, data: &[u8]) -> u64 {
    data.iter().fold(h, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
}

/// Checksum of a stream as the decoder gets it.
fn checksum(params: &CodecParameters, packets: &[Packet]) -> u64 {
    packets.iter().fold(fnv(0xcbf2_9ce4_8422_2325, &params.extradata), |h, p| fnv(h, &p.data))
}

/// One decode of damaged input, described well enough to repeat it.
struct Round<'a> {
    test: &'a str,
    stream: &'a str,
    /// Checksum of the undamaged stream.
    stream_sum: u64,
    seed: u64,
    round: usize,
    threads: usize,
    scalar: bool,
}

impl Round<'_> {
    /// The generator of this round.
    fn rng(&self) -> Rng {
        let mut r = Rng(fnv(self.seed ^ 0x2545_f491_4f6c_dd1d, self.stream.as_bytes()) ^ (self.round as u64) << 32 | 1);
        for _ in 0..4 {
            r.next();
        }
        r
    }

    /// `FFFMPEG_H264_TEST_ONLY=<stream>:<round>` runs a single round.
    fn selected(&self) -> bool {
        match std::env::var("FFFMPEG_H264_TEST_ONLY") {
            Ok(only) => only == format!("{}:{}", self.stream, self.round),
            Err(_) => true,
        }
    }

    fn describe(&self) -> String {
        format!(
            "{}: stream {} (checksum {:016x}), round {}, {} threads, {} kernels, seed {:#x}",
            self.test,
            self.stream,
            self.stream_sum,
            self.round,
            self.threads,
            if self.scalar { "scalar" } else { "best" },
            self.seed
        )
    }

    fn decode(
        &self,
        params: &CodecParameters,
        packets: &[Packet],
        threads: usize,
        poison: bool,
    ) -> Option<Vec<VideoFrame>> {
        let mut dec = H264Decoder::with_threads(params, threads).ok()?;
        if self.scalar {
            dec.set_dsp(fffmpeg_h264::dsp::Dsp::scalar());
        }
        dec.set_poison(poison);
        Some(decode_all(&mut dec, packets).0)
    }

    /// Decode the damaged stream and check what comes out; `size`: the frame size the
    /// stream must keep. On failure the input is dumped (if asked for) and the test
    /// fails with the description of the round.
    fn check(&self, params: &CodecParameters, damaged: &[Packet], max_frames: usize, size: Option<(usize, usize)>) {
        let run = || -> Result<(), String> {
            let Some(frames) = self.decode(params, damaged, self.threads, false) else { return Ok(()) };
            if frames.len() > max_frames {
                return Err(format!("{} frames from {} packets", frames.len(), damaged.len()));
            }
            for (i, f) in frames.iter().enumerate() {
                // (a damaged parameter set may ask for another chroma format or bit depth)
                let bytes = |p: usize| f.format.plane_row_bytes(p, f.width) * f.format.plane_height(p, f.height);
                let planes = if f.format.desc().kind == PixelKind::Gray { 1 } else { 3 };
                let fits = f.planes.len() == planes
                    && f.width > 0
                    && f.height > 0
                    && f.planes.iter().enumerate().all(|(i, p)| p.data.len() == bytes(i));
                if !fits {
                    return Err(format!("frame {i}: planes do not fit {}x{}", f.width, f.height));
                }
                if size.is_some_and(|s| s != (f.width, f.height)) {
                    return Err(format!("frame {i}: size changed to {}x{}", f.width, f.height));
                }
            }
            // The same frames again from one thread, with picture storage that starts
            // out filled with other data: nothing may depend on thread timing or on
            // what a buffer held before.
            let again = self.decode(params, damaged, 1, true).ok_or("no decoder the second time")?;
            if again.len() != frames.len() {
                return Err(format!("{} frames, but {} from one thread", frames.len(), again.len()));
            }
            for (i, (a, b)) in frames.iter().zip(&again).enumerate() {
                if (a.width, a.height) != (b.width, b.height) {
                    return Err(format!(
                        "frame {i} is {}x{}, but {}x{} from one thread",
                        a.width, a.height, b.width, b.height
                    ));
                }
                if a.planes.iter().zip(&b.planes).any(|(x, y)| x.data != y.data) {
                    return Err(format!("frame {i} differs from the one decoded by one thread"));
                }
            }
            Ok(())
        };
        let failure = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(run)) {
            Ok(Ok(())) => return,
            Ok(Err(e)) => e,
            Err(p) => {
                let text =
                    p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
                format!("panic: {}", text.unwrap_or_default())
            }
        };
        let mut dumped = String::new();
        if let Some(dir) = std::env::var_os("FFFMPEG_H264_TEST_DUMP") {
            let file =
                std::path::Path::new(&dir).join(format!("{}-{}-round{}.bin", self.test, self.stream, self.round));
            let mut bytes = Vec::new();
            for part in std::iter::once(&params.extradata).chain(damaged.iter().map(|p| &p.data)) {
                bytes.extend_from_slice(&(part.len() as u32).to_be_bytes());
                bytes.extend_from_slice(part);
            }
            let _ = std::fs::create_dir_all(&dir);
            match std::fs::write(&file, bytes) {
                Ok(()) => dumped = format!(" (input written to {})", file.display()),
                Err(e) => dumped = format!(" (could not write {}: {e})", file.display()),
            }
        }
        panic!("{}: {failure}{dumped}", self.describe());
    }
}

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
    with_watchdog("damaged streams", 1800, damaged_streams);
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
        // Many more rows than the decoder keeps the motion of in pictures that nothing
        // predicts from, with slices that get lost at the start, middle and end.
        ("tall.mp4", "-s 96x416 -c:v libx264 -profile:v high -bf 4 -refs 2 -slices 4 -x264-params b-pyramid=none"),
        // The kernels and the storage for other formats.
        (
            "high10.mp4",
            "-pix_fmt yuv420p10le -c:v libx264 -bf 3 -refs 4 -x264-params b-pyramid=normal:weightp=2:weightb=1",
        ),
        ("high444.mp4", "-pix_fmt yuv444p -c:v libx264 -bf 2 -refs 3 -slices 2"),
        ("high422.mp4", "-pix_fmt yuv422p10le -c:v libx264 -coder 0 -bf 2 -refs 3 -slices 2"),
        (
            "mbaff422.mp4",
            "-pix_fmt yuv422p -c:v libx264 -flags +ildct+ilme -bf 3 -refs 4 -x264-params weightb=1:direct=temporal",
        ),
        ("gray10.mp4", "-pix_fmt gray10le -c:v libx264 -bf 2"),
    ];
    let tmp = TempDir::new("robust");
    let seed = seed();
    let mut inputs = Vec::new();
    for (name, enc) in streams {
        let file = tmp.path(name);
        encode(src, 30, &format!("-pix_fmt yuv420p {enc}"), &file).expect("encode");
        // Parameter sets inside the packets (raw streams) get damaged like everything
        // else, and a damaged sequence parameter set that still parses changes the
        // cropping or the picture size from there on, as it does in ffmpeg. Only
        // streams that carry them outside the packets must keep their frame size.
        let fixed_size = name.ends_with(".mp4").then_some(if name == "tall.mp4" { (96, 416) } else { (176, 144) });
        inputs.push((name.to_string(), file, fixed_size));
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
        let stream_sum = checksum(&params, &packets);
        eprintln!("damaged streams: {name}: {} packets, checksum {stream_sum:016x}, seed {seed:#x}", packets.len());
        for round in 0..300 {
            let info = Round {
                test: "damaged streams",
                stream: &name,
                stream_sum,
                seed,
                round,
                threads: THREADS[round / 5 % 5],
                scalar: round % 2 == 1,
            };
            if !info.selected() {
                continue;
            }
            let mut rng = info.rng();
            let damaged = damage(&packets, &mut rng, round % 5);
            // Every few rounds the parameter sets in the extradata are damaged as well.
            let mut params = params.clone();
            let extradata_damaged = round % 7 == 3 && params.extradata.len() > 12;
            if extradata_damaged {
                for _ in 0..1 + rng.below(3) {
                    let i = 6 + rng.below(params.extradata.len() - 6);
                    params.extradata[i] ^= 1 << rng.below(8);
                }
            }
            info.check(&params, &damaged, packets.len() + 16, if extradata_damaged { None } else { size });
        }
    }
}

/// Random slice data behind intact parameter sets and slice headers reaches the
/// macroblock parsers with arbitrary syntax elements.
#[test]
fn random_slice_data_does_not_panic() {
    with_watchdog("random slice data", 1800, random_slice_data);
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
        ("high10.h264", "-pix_fmt yuv420p10le -c:v libx264 -bf 2 -refs 3 -x264-params weightp=2:weightb=1"),
        ("high10_cavlc.h264", "-pix_fmt yuv420p10le -c:v libx264 -coder 0 -bf 2 -refs 3"),
        ("mbaff422.h264", "-pix_fmt yuv422p10le -c:v libx264 -flags +ildct+ilme -bf 2 -refs 3"),
        ("high422_cavlc.h264", "-pix_fmt yuv422p -c:v libx264 -coder 0 -bf 2 -refs 3"),
        ("mbaff444.h264", "-pix_fmt yuv444p10le -c:v libx264 -flags +ildct+ilme -bf 2 -refs 3"),
        ("high444_cavlc.h264", "-pix_fmt yuv444p -c:v libx264 -coder 0 -bf 2 -refs 3"),
    ];
    let tmp = TempDir::new("random");
    let seed = seed();
    for (name, enc) in streams {
        let file = tmp.path(name);
        encode(src, 12, &format!("-pix_fmt yuv420p {enc}"), &file).expect("encode");
        let (params, packets) = read_packets(&file);
        let stream_sum = checksum(&params, &packets);
        eprintln!("random slice data: {name}: {} packets, checksum {stream_sum:016x}, seed {seed:#x}", packets.len());
        for round in 0..1500 {
            let info = Round {
                test: "random slice data",
                stream: name,
                stream_sum,
                seed,
                round,
                threads: THREADS[round % 5],
                scalar: round % 2 == 1,
            };
            if !info.selected() {
                continue;
            }
            let mut rng = info.rng();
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
            info.check(&params, &damaged, packets.len() + 16, None);
        }
    }
}

/// Garbage extradata and packets are rejected or ignored.
#[test]
fn garbage_input_is_handled() {
    with_watchdog("garbage input", 1800, garbage_input);
}

fn garbage_input() {
    let seed = seed();
    eprintln!("garbage input: seed {seed:#x}");
    let mut rng = Rng(seed | 1);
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
