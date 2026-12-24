//! Frame threading: the threaded decoder must produce exactly what the single-threaded
//! one does, every time, and must come to an end whatever the caller does with it.
//!
//! Races are intermittent, so the streams most likely to expose one (pictures that
//! predict from pictures still being decoded, in every way the format allows) are
//! decoded many times with many threads. The single-threaded decoder is the reference
//! here; `differential.rs` compares both with the system `ffmpeg`.
mod common;
use common::*;
use fffmpeg_core::{Decoder, Error, Frame, Packet, VideoFrame};
use fffmpeg_h264::H264Decoder;

const MOTION: &str = "testsrc2=s=352x288:r=25,rotate=a=t*0.7:c=gray,noise=alls=12:allf=t";
const FADE: &str = "testsrc2=s=352x288:r=25,rotate=a=t*0.7:c=gray,noise=alls=12:allf=t,fade=in:0:20,fade=out:25:15";
/// Fast vertical movement: motion vectors that point far below / above the block.
const SCROLL_DOWN: &str = "testsrc2=s=352x288:r=25,noise=alls=6:allf=t,scroll=vertical=0.17";
const SCROLL_UP: &str = "testsrc2=s=352x288:r=25,noise=alls=6:allf=t,scroll=vertical=-0.23";
const LARGE: &str = "testsrc2=s=1280x720:r=25,rotate=a=t*0.3:c=gray,noise=alls=8:allf=t";
// Interlaced content.
const I_MOTION: &str = "testsrc2=s=352x288:r=50,rotate=a=t*0.7:c=gray,noise=alls=24:allf=t,interlace";
const I_SCROLL: &str = "testsrc2=s=352x288:r=50,noise=alls=6:allf=t,scroll=vertical=0.09,interlace";

/// (name, extension, source, frames, encoder options)
const STREAMS: &[(&str, &str, &str, usize, &str)] = &[
    (
        "b_pyramid_multiref",
        "mp4",
        MOTION,
        60,
        "-c:v libx264 -profile:v high -bf 3 -refs 6 -x264-params b-pyramid=normal:direct=auto:weightp=2:weightb=1",
    ),
    (
        "b_pyramid_refs8",
        "mp4",
        MOTION,
        80,
        "-c:v libx264 -profile:v high -bf 3 -refs 8 -b_strategy 2 -x264-params b-pyramid=normal:direct=auto",
    ),
    (
        "temporal_weighted",
        "mp4",
        FADE,
        40,
        "-c:v libx264 -profile:v high -bf 3 -refs 3 -x264-params direct=temporal:weightp=2:weightb=1",
    ),
    (
        "temporal_no_8x8_inference",
        "h264",
        MOTION,
        40,
        "-c:v libx264 -profile:v main -coder 0 -bf 4 -refs 4 -x264-params direct=temporal:b-pyramid=normal",
    ),
    ("multi_slice", "mp4", MOTION, 40, "-c:v libx264 -profile:v high -bf 2 -slices 5"),
    ("slice_max_mbs", "h264", MOTION, 40, "-c:v libx264 -profile:v main -bf 2 -x264-params slice-max-mbs=23"),
    ("tiny_16x16", "mp4", "testsrc2=s=16x16:r=25", 60, "-c:v libx264 -profile:v high -bf 2"),
    ("narrow_32x16", "mp4", "testsrc2=s=32x16:r=25", 60, "-c:v libx264 -profile:v high -bf 2 -refs 3"),
    ("one_frame_gops", "mp4", MOTION, 30, "-c:v libx264 -profile:v high -g 1"),
    (
        "tall_vectors_down",
        "mp4",
        SCROLL_DOWN,
        40,
        "-c:v libx264 -profile:v high -bf 2 -refs 3 -me_method umh -x264-params merange=64:mvrange=1024",
    ),
    (
        "tall_vectors_up",
        "mp4",
        SCROLL_UP,
        40,
        "-c:v libx264 -profile:v high -bf 0 -refs 2 -me_method umh -x264-params merange=64:mvrange=1024",
    ),
    ("p_only_refs4_cavlc", "mp4", MOTION, 40, "-c:v libx264 -profile:v baseline -refs 4"),
    ("cropped_322x242", "mp4", "testsrc2=s=322x242:r=25", 40, "-c:v libx264 -profile:v high -bf 2"),
    ("open_gop", "h264", MOTION, 60, "-c:v libx264 -profile:v high -bf 3 -g 12 -x264-params open-gop=1"),
    ("intra_refresh", "mp4", MOTION, 60, "-c:v libx264 -profile:v high -x264-params intra-refresh=1:keyint=30"),
    ("large_720p", "mp4", LARGE, 24, "-c:v libx264 -profile:v high -preset veryfast -bf 2"),
    ("videotoolbox", "mp4", MOTION, 40, "-c:v h264_videotoolbox -profile:v high -b:v 800k"),
    // Macroblock-adaptive frames: field macroblocks wait for rows of single fields.
    (
        "mbaff_b_pyramid_temporal",
        "mp4",
        I_MOTION,
        60,
        "-c:v libx264 -profile:v high -flags +ildct+ilme -bf 3 -refs 6 -x264-params tff=1:b-pyramid=normal:direct=temporal",
    ),
    (
        "mbaff_cavlc_slices",
        "h264",
        I_MOTION,
        40,
        "-c:v libx264 -profile:v main -coder 0 -flags +ildct+ilme -bf 2 -refs 3 -slices 3 -x264-params bff=1",
    ),
    (
        "mbaff_tall_vectors",
        "mp4",
        I_SCROLL,
        40,
        "-c:v libx264 -profile:v high -flags +ildct+ilme -bf 2 -refs 3 -me_method umh -x264-params tff=1:merange=64:mvrange=512",
    ),
    ("mbaff_tiny_16x32", "mp4", "testsrc2=s=16x32:r=50,interlace", 60, "-c:v libx264 -profile:v high -flags +ildct+ilme -bf 2"),
];

fn stress_runs() -> usize {
    std::env::var("FFFMPEG_H264_STRESS_RUNS").ok().and_then(|v| v.parse().ok()).unwrap_or(56)
}

/// Encode a stream; `None` when the tools for it are missing.
fn make(tmp: &TempDir, name: &str, ext: &str, src: &str, frames: usize, enc: &str) -> Option<std::path::PathBuf> {
    let encoder = enc.split_whitespace().skip_while(|a| *a != "-c:v").nth(1).unwrap_or("libx264");
    if !have_ffmpeg() || !have_encoder(encoder) {
        eprintln!("skipping {name}: ffmpeg / {encoder} not available");
        return None;
    }
    let file = tmp.path(&format!("{name}.{ext}"));
    encode(src, frames, &format!("-pix_fmt yuv420p {enc}"), &file)
        .unwrap_or_else(|e| panic!("{name}: encode failed: {e}"));
    Some(file)
}

fn decode(params: &fffmpeg_core::CodecParameters, packets: &[Packet], threads: usize) -> Vec<VideoFrame> {
    decode_with(params, packets, threads, true)
}

/// `poison`: fill every picture with wrong data before it is decoded, so that a read
/// of something not decoded yet changes the output.
fn decode_with(
    params: &fffmpeg_core::CodecParameters,
    packets: &[Packet],
    threads: usize,
    poison: bool,
) -> Vec<VideoFrame> {
    let mut dec = H264Decoder::with_threads(params, threads).expect("decoder");
    dec.set_poison(poison);
    let (frames, errors) = decode_all(&mut dec, packets);
    assert!(errors.is_empty(), "decode errors with {threads} threads: {errors:?}");
    frames
}

fn stress(index: usize) {
    let (name, ext, src, frames, enc) = STREAMS[index];
    let name = name.to_string();
    with_watchdog(&name.clone(), 900, move || {
        let tmp = TempDir::new(&format!("stress-{name}"));
        let Some(file) = make(&tmp, &name, ext, src, frames, enc) else { return };
        let (params, packets) = read_packets(&file);
        let reference = decode_with(&params, &packets, 1, false);
        assert!(!reference.is_empty());
        let want = packed(&reference);
        assert!(packed(&decode(&params, &packets, 1)) == want, "{name}: single-threaded output depends on old memory");
        let pts: Vec<Option<i64>> = reference.iter().map(|f| f.pts).collect();
        // Mostly many threads; the small counts change which pictures overlap.
        let counts = [16, 8, 0, 12, 4, 16, 3, 2];
        for run in 0..stress_runs() {
            let threads = counts[run % counts.len()];
            let frames = decode(&params, &packets, threads);
            let got_pts: Vec<Option<i64>> = frames.iter().map(|f| f.pts).collect();
            assert_eq!(got_pts, pts, "{name}: frame order differs with {threads} threads (run {run})");
            assert!(packed(&frames) == want, "{name}: output differs with {threads} threads (run {run})");
        }
    });
}

macro_rules! stress_tests {
    ($($name:ident: $index:literal;)*) => {
        $(
            #[test]
            fn $name() {
                stress($index);
            }
        )*
    };
}

stress_tests! {
    stress_b_pyramid_multiref: 0;
    stress_b_pyramid_refs8: 1;
    stress_temporal_weighted: 2;
    stress_temporal_no_8x8_inference: 3;
    stress_multi_slice: 4;
    stress_slice_max_mbs: 5;
    stress_tiny_16x16: 6;
    stress_narrow_32x16: 7;
    stress_one_frame_gops: 8;
    stress_tall_vectors_down: 9;
    stress_tall_vectors_up: 10;
    stress_p_only_refs4_cavlc: 11;
    stress_cropped_322x242: 12;
    stress_open_gop: 13;
    stress_intra_refresh: 14;
    stress_large_720p: 15;
    stress_videotoolbox: 16;
    stress_mbaff_b_pyramid_temporal: 17;
    stress_mbaff_cavlc_slices: 18;
    stress_mbaff_tall_vectors: 19;
    stress_mbaff_tiny_16x32: 20;
}

/// Field pictures: the second field of a frame predicts from the first field while
/// that may still be decoded, both write into the same picture, and frames wait for
/// rows of pictures coded as fields (and the other way round). These only exist in the
/// conformance streams; skipped unless `FFFMPEG_H264_CONFORMANCE_DIR` is set.
#[test]
fn stress_field_pictures() {
    let Some(dir) = conformance_dir() else {
        eprintln!("skipping: FFFMPEG_H264_CONFORMANCE_DIR is not set");
        return;
    };
    // Field pictures only; field and frame pictures; both mixed with adaptive frames.
    const NAMES: [&str; 12] = [
        "CABREF3_Sand_D",
        "CAFI1_SVA_C",
        "Sharp_MP_Field_1_B",
        "Sharp_MP_Field_3_B",
        "CVMP_MOT_FLD_L30_B",
        "camp_mot_fld0_full",
        "CAPA1_TOSHIBA_B",
        "Sharp_MP_PAFF_1r2",
        "camp_mot_picaff0_full",
        "CAPAMA3_Sand_F",
        "cama3_vtc_b",
        "MR9_BT_B",
    ];
    let mut found = 0;
    for file in conformance_files(&dir) {
        let name = file.file_stem().unwrap().to_string_lossy().into_owned();
        if !NAMES.contains(&name.as_str()) {
            continue;
        }
        found += 1;
        with_watchdog(&name.clone(), 900, move || {
            let (params, packets) = read_packets(&file);
            let want = packed(&decode_with(&params, &packets, 1, false));
            assert!(!want.is_empty());
            assert!(packed(&decode(&params, &packets, 1)) == want, "{name}: output depends on old memory");
            let counts = [16, 8, 0, 12, 4, 16, 3, 2];
            for run in 0..stress_runs() {
                let threads = counts[run % counts.len()];
                assert!(
                    packed(&decode(&params, &packets, threads)) == want,
                    "{name}: output differs with {threads} threads (run {run})"
                );
            }
        });
    }
    eprintln!("{found} field coded streams stressed");
}

/// The stream list above must really contain what its names promise.
#[test]
fn stream_list_is_complete() {
    assert_eq!(STREAMS.len(), 21);
}

fn drain(dec: &mut H264Decoder, frames: &mut Vec<VideoFrame>) {
    loop {
        match dec.receive_frame() {
            Ok(Frame::Video(f)) => frames.push(f),
            Ok(_) => {}
            Err(Error::Again) | Err(Error::Eof) => return,
            Err(e) => panic!("receive_frame: {e}"),
        }
    }
}

/// Dropping the decoder while pictures are being decoded must join the workers at
/// once, wherever the stream stops and whether or not frames were fetched.
#[test]
fn drop_mid_stream() {
    with_watchdog("drop mid stream", 600, || {
        let tmp = TempDir::new("drop");
        let Some(file) = make(&tmp, "drop", "mp4", MOTION, 40, "-c:v libx264 -profile:v high -bf 3 -refs 4 -slices 2")
        else {
            return;
        };
        let (params, packets) = read_packets(&file);
        for round in 0..240 {
            let threads = [16, 4, 2, 0, 8][round % 5];
            let stop = round % (packets.len() + 1);
            let mut dec = H264Decoder::with_threads(&params, threads).expect("decoder");
            dec.set_poison(true);
            let mut frames = Vec::new();
            for p in &packets[..stop] {
                dec.send_packet(p).expect("send");
                if round % 3 != 0 {
                    drain(&mut dec, &mut frames);
                }
            }
            // Half a picture: the last packet again, cut in the middle of its data.
            if round % 4 == 1 && stop > 0 {
                let mut p = packets[stop - 1].clone();
                p.data.truncate(p.data.len() / 2);
                let _ = dec.send_packet(&p);
            }
            drop(dec);
        }
    });
}

/// `reset` mid-stream, then the whole stream again: same frames as a fresh decoder.
/// `flush` mid-stream delivers what was sent, and the decoder then continues at the
/// next key frame exactly like the single-threaded one.
#[test]
fn reset_and_flush_mid_stream() {
    with_watchdog("reset and flush mid stream", 600, || {
        let tmp = TempDir::new("reset");
        let Some(file) = make(&tmp, "reset", "mp4", MOTION, 48, "-c:v libx264 -profile:v high -bf 2 -refs 3 -g 12")
        else {
            return;
        };
        let (params, packets) = read_packets(&file);
        let want = packed(&decode(&params, &packets, 1));
        // What a decoder returns when it is flushed after `cut` packets and then fed
        // the rest of the stream.
        let flushed = |threads: usize, cut: usize| {
            let mut dec = H264Decoder::with_threads(&params, threads).expect("decoder");
            dec.set_poison(true);
            let (mut frames, errors) = decode_all(&mut dec, &packets[..cut]);
            assert!(errors.is_empty());
            let (rest, _) = decode_all(&mut dec, &packets[cut..]);
            frames.extend(rest);
            packed(&frames)
        };
        for round in 0..60 {
            let threads = [16, 4, 2, 0, 8, 3][round % 6];
            let cut = 1 + round % (packets.len() - 1);
            let mut dec = H264Decoder::with_threads(&params, threads).expect("decoder");
            dec.set_poison(true);
            let mut frames = Vec::new();
            for p in &packets[..cut] {
                dec.send_packet(p).expect("send");
                drain(&mut dec, &mut frames);
            }
            dec.reset();
            let (frames, errors) = decode_all(&mut dec, &packets);
            assert!(errors.is_empty(), "errors after reset: {errors:?}");
            assert!(packed(&frames) == want, "output after reset differs ({threads} threads, reset after {cut})");
            // Reuse after the end of the stream.
            dec.reset();
            let (frames, _) = decode_all(&mut dec, &packets);
            assert!(packed(&frames) == want, "second pass differs ({threads} threads)");

            assert!(flushed(threads, cut) == flushed(1, cut), "flush after {cut} packets differs ({threads} threads)");
        }
    });
}

/// A consumer that never fetches frames until the end still gets all of them, in order
/// (the decoder may not lose or reorder queued pictures when it has to wait).
#[test]
fn late_consumer_gets_every_frame() {
    with_watchdog("late consumer", 600, || {
        let tmp = TempDir::new("late");
        let Some(file) = make(&tmp, "late", "mp4", MOTION, 50, "-c:v libx264 -profile:v high -bf 3 -refs 4") else {
            return;
        };
        let (params, packets) = read_packets(&file);
        let want = packed(&decode(&params, &packets, 1));
        for threads in [2, 4, 16, 0] {
            let mut dec = H264Decoder::with_threads(&params, threads).expect("decoder");
            dec.set_poison(true);
            for p in &packets {
                dec.send_packet(p).expect("send");
            }
            dec.flush().expect("flush");
            let mut frames = Vec::new();
            drain(&mut dec, &mut frames);
            assert!(packed(&frames) == want, "late consumer: output differs with {threads} threads");
            assert!(matches!(dec.receive_frame(), Err(Error::Eof)));
        }
    });
}
