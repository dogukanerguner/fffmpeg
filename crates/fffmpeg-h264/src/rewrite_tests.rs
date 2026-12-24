//! Differential tests on rewritten streams.
//!
//! The encoders available to the test suite never use long-term references, most
//! memory management operations or picture order count type 1. These tests take an
//! encoded stream, rewrite its parameter sets and slice headers to use those features
//! (the macroblock data is copied untouched) and compare the decoder with the system
//! `ffmpeg` on the result. The rewritten streams are valid; their pictures are not
//! meant to look right, only to decode identically everywhere.
use crate::bits::{BitReader, PADDING};
use crate::ctx::{SLICE_B, SLICE_I, SLICE_P};
use crate::ps::{parse_pps, parse_sps, Pps, Sps};
use crate::slice::{parse_slice_header, Op, SliceHeader};
use crate::H264Decoder;
use fffmpeg_core::{CodecId, Decoder, Error, Frame, Input, Options, VideoFrame};
use std::path::{Path, PathBuf};
use std::process::Command;

fn have_tools() -> bool {
    let ok = Command::new("ffmpeg").args(["-hide_banner", "-h", "encoder=libx264"]).output();
    ok.map(|o| o.status.success() && !String::from_utf8_lossy(&o.stdout).contains("is not recognized")).unwrap_or(false)
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        let dir = std::env::temp_dir().join(format!("fffmpeg-h264-rw-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        TempDir(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Run ffmpeg; returns its stderr (empty when nothing was reported at level `error`).
fn ffmpeg(args: &[&str]) -> String {
    let out = Command::new("ffmpeg").args(["-v", "error", "-y", "-nostdin"]).args(args).output().expect("run ffmpeg");
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "ffmpeg {args:?} failed: {err}");
    err
}

struct BitWriter {
    bytes: Vec<u8>,
    bits: usize,
}

impl BitWriter {
    fn new() -> BitWriter {
        BitWriter { bytes: Vec::new(), bits: 0 }
    }

    fn put(&mut self, n: u32, v: u32) {
        for i in (0..n).rev() {
            if self.bits.is_multiple_of(8) {
                self.bytes.push(0);
            }
            let bit = ((v >> i) & 1) as u8;
            *self.bytes.last_mut().unwrap() |= bit << (7 - self.bits % 8);
            self.bits += 1;
        }
    }

    fn ue(&mut self, v: u32) {
        let x = v as u64 + 1;
        let len = 64 - x.leading_zeros();
        self.put(len - 1, 0);
        for i in (0..len).rev() {
            self.put(1, ((x >> i) & 1) as u32);
        }
    }

    fn se(&mut self, v: i32) {
        self.ue(if v > 0 { 2 * v as u32 - 1 } else { 2 * v.unsigned_abs() });
    }

    /// Append bits `from..to` of `src`.
    fn copy_bits(&mut self, src: &[u8], from: usize, to: usize) {
        for i in from..to {
            self.put(1, ((src[i / 8] >> (7 - i % 8)) & 1) as u32);
        }
    }

    /// RBSP trailing bits: a one, then zeros up to the byte boundary.
    fn trailing(&mut self) {
        self.put(1, 1);
        while !self.bits.is_multiple_of(8) {
            self.put(1, 0);
        }
    }
}

/// NAL units (header byte included) of an Annex B stream.
fn split_nals(data: &[u8]) -> Vec<&[u8]> {
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            starts.push(i + 3);
            i += 3;
        } else {
            i += 1;
        }
    }
    let mut nals = Vec::new();
    for (k, &s) in starts.iter().enumerate() {
        let mut e = if k + 1 < starts.len() { starts[k + 1] - 3 } else { data.len() };
        while e > s && data[e - 1] == 0 {
            e -= 1;
        }
        if e > s {
            nals.push(&data[s..e]);
        }
    }
    nals
}

/// Remove emulation prevention bytes; the result is followed by reader padding.
fn unescape(payload: &[u8]) -> (Vec<u8>, usize) {
    let mut out = Vec::with_capacity(payload.len() + PADDING);
    let mut zeros = 0;
    for &b in payload {
        if zeros >= 2 && b == 3 {
            zeros = 0;
            continue;
        }
        zeros = if b == 0 { zeros + 1 } else { 0 };
        out.push(b);
    }
    let len = out.len();
    out.resize(len + PADDING, 0);
    (out, len)
}

fn push_nal(out: &mut Vec<u8>, header: u8, rbsp: &[u8]) {
    out.extend_from_slice(&[0, 0, 0, 1, header]);
    let mut zeros = 0;
    for &b in rbsp {
        if zeros >= 2 && b <= 3 {
            out.push(3);
            zeros = 0;
        }
        zeros = if b == 0 { zeros + 1 } else { 0 };
        out.push(b);
    }
}

/// What to do with a slice.
#[derive(PartialEq)]
enum Edit {
    /// Copy the NAL unit unchanged.
    Keep,
    /// Re-serialise the (modified) header.
    Rewrite,
    /// Remove the NAL unit from the stream.
    Drop,
}

fn stop_bit(rbsp: &[u8], len: usize) -> usize {
    let mut n = len;
    while n > 0 && rbsp[n - 1] == 0 {
        n -= 1;
    }
    (n - 1) * 8 + 7 - rbsp[n - 1].trailing_zeros() as usize
}

/// A minimal SPS (no VUI) carrying the fields of `s`.
fn write_sps(s: &Sps) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.put(8, s.profile_idc as u32);
    w.put(8, 0);
    w.put(8, s.level_idc as u32);
    w.ue(s.id as u32);
    if matches!(s.profile_idc, 100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128) {
        w.ue(1);
        w.ue(0);
        w.ue(0);
        w.put(1, 0);
        assert!(!s.scaling_present, "scaling lists are not rewritten");
        w.put(1, 0);
    }
    w.ue(s.log2_max_frame_num - 4);
    w.ue(s.poc_type as u32);
    match s.poc_type {
        0 => w.ue(s.log2_max_poc_lsb - 4),
        1 => {
            w.put(1, s.delta_pic_order_always_zero as u32);
            w.se(s.offset_for_non_ref_pic);
            w.se(s.offset_for_top_to_bottom);
            w.ue(s.ref_frame_offsets.len() as u32);
            for &o in &s.ref_frame_offsets {
                w.se(o);
            }
        }
        _ => {}
    }
    w.ue(s.max_num_ref_frames);
    w.put(1, s.gaps_allowed as u32);
    w.ue(s.mb_width as u32 - 1);
    w.ue(s.mb_height as u32 - 1);
    w.put(1, 1);
    w.put(1, s.direct_8x8_inference as u32);
    if s.crop != [0; 4] {
        w.put(1, 1);
        for c in s.crop {
            w.ue(c as u32 / 2);
        }
    } else {
        w.put(1, 0);
    }
    w.put(1, 0);
    w.trailing();
    w.bytes
}

fn write_slice_header(w: &mut BitWriter, h: &SliceHeader, sps: &Sps, pps: &Pps) {
    w.ue(h.first_mb as u32);
    w.ue(h.slice_type as u32);
    w.ue(h.pps_id as u32);
    w.put(sps.log2_max_frame_num, h.frame_num as u32);
    if h.idr {
        w.ue(h.idr_pic_id);
    }
    if sps.poc_type == 0 {
        w.put(sps.log2_max_poc_lsb, h.poc_lsb as u32);
        if pps.pic_order_present {
            w.se(h.delta_poc_bottom);
        }
    } else if sps.poc_type == 1 && !sps.delta_pic_order_always_zero {
        w.se(h.delta_poc[0]);
        if pps.pic_order_present {
            w.se(h.delta_poc[1]);
        }
    }
    if pps.redundant_pic_cnt_present {
        w.ue(h.redundant_pic_cnt);
    }
    if h.slice_type == SLICE_B {
        w.put(1, h.direct_spatial as u32);
    }
    if h.slice_type != SLICE_I {
        let lists = if h.slice_type == SLICE_B { 2 } else { 1 };
        w.put(1, 1);
        for l in 0..lists {
            w.ue(h.num_ref[l] as u32 - 1);
        }
        for l in 0..lists {
            w.put(1, (h.rplm_count[l] > 0) as u32);
            if h.rplm_count[l] > 0 {
                for op in &h.rplm[l][..h.rplm_count[l]] {
                    w.ue(op.op as u32);
                    w.ue(op.a);
                }
                w.ue(3);
            }
        }
        if (pps.weighted_pred && h.slice_type == SLICE_P) || (pps.weighted_bipred_idc == 1 && h.slice_type == SLICE_B) {
            w.ue(h.luma_log2_denom as u32);
            w.ue(h.chroma_log2_denom as u32);
            for l in 0..lists {
                for e in &h.weights[l][..h.num_ref[l]] {
                    w.put(1, e.luma_flag as u32);
                    if e.luma_flag {
                        w.se(e.luma[0] as i32);
                        w.se(e.luma[1] as i32);
                    }
                    w.put(1, e.chroma_flag as u32);
                    if e.chroma_flag {
                        for c in e.chroma {
                            w.se(c[0] as i32);
                            w.se(c[1] as i32);
                        }
                    }
                }
            }
        }
    }
    if h.nal_ref_idc != 0 {
        if h.idr {
            w.put(1, 0);
            w.put(1, h.long_term_reference as u32);
        } else {
            w.put(1, h.adaptive_marking as u32);
            if h.adaptive_marking {
                for op in &h.mmco[..h.mmco_count] {
                    w.ue(op.op as u32);
                    match op.op {
                        1 | 2 | 4 => w.ue(op.a),
                        3 => {
                            w.ue(op.a);
                            w.ue(op.b);
                        }
                        6 => w.ue(op.b),
                        _ => {}
                    }
                }
                w.ue(0);
            }
        }
    }
    if pps.cabac && h.slice_type != SLICE_I {
        w.ue(h.cabac_init_idc as u32);
    }
    w.se(h.qp - pps.init_qp);
    if pps.deblocking_control_present {
        w.ue(h.deblock_idc as u32);
        if h.deblock_idc != 1 {
            w.se(h.alpha_offset / 2);
            w.se(h.beta_offset / 2);
        }
    }
}

/// Rewrite an Annex B stream. `edit_sps` may change the SPS (return `true` to have it
/// re-serialised); `edit_slice` gets the decoding-order picture index and the parsed
/// header of every slice and decides what happens to it.
fn rewrite(
    data: &[u8],
    mut edit_sps: impl FnMut(&mut Sps) -> bool,
    mut edit_slice: impl FnMut(usize, &mut SliceHeader) -> Edit,
) -> Vec<u8> {
    let mut out = Vec::new();
    let mut sps: Option<(Sps, Sps)> = None;
    let mut pps: Vec<Option<Pps>> = (0..256).map(|_| None).collect();
    let mut picture = 0usize;
    let mut seen_slice = false;
    for nal in split_nals(data) {
        let header = nal[0];
        let (rbsp, len) = unescape(&nal[1..]);
        // SAFETY: `rbsp` holds `len` bytes followed by PADDING zero bytes.
        let mut br = unsafe { BitReader::new(rbsp.as_ptr(), len) };
        match header & 31 {
            7 => {
                let orig = parse_sps(&mut br).expect("SPS");
                let mut new = orig.clone();
                if edit_sps(&mut new) {
                    push_nal(&mut out, header, &write_sps(&new));
                } else {
                    push_nal(&mut out, header, &rbsp[..len]);
                }
                sps = Some((orig, new));
            }
            8 => {
                let (orig, _) = sps.as_ref().expect("SPS before PPS");
                let p = parse_pps(&mut br, stop_bit(&rbsp, len), |_| Some(orig)).expect("PPS");
                let id = p.id as usize;
                pps[id] = Some(p);
                push_nal(&mut out, header, &rbsp[..len]);
            }
            t @ (1 | 5) => {
                let (orig, new) = sps.as_ref().expect("SPS before slice");
                let pps_id = {
                    let mut b = br;
                    b.ue();
                    b.ue();
                    b.ue() as usize
                };
                let p = pps[pps_id].as_ref().expect("PPS before slice");
                let mut h = parse_slice_header(&mut br, t, (header >> 5) & 3, orig, p).expect("slice header");
                if h.first_mb == 0 && seen_slice {
                    picture += 1;
                }
                seen_slice = true;
                match edit_slice(picture, &mut h) {
                    Edit::Keep => {
                        push_nal(&mut out, header, &rbsp[..len]);
                        continue;
                    }
                    Edit::Drop => continue,
                    Edit::Rewrite => {}
                }
                let mut w = BitWriter::new();
                write_slice_header(&mut w, &h, new, p);
                if p.cabac {
                    // cabac_alignment_one_bit, then the arithmetic coded bytes as they were.
                    while !w.bits.is_multiple_of(8) {
                        w.put(1, 1);
                    }
                    w.bytes.extend_from_slice(&rbsp[br.pos().div_ceil(8)..len]);
                } else {
                    w.copy_bits(&rbsp, br.pos(), stop_bit(&rbsp, len));
                    w.trailing();
                }
                push_nal(&mut out, header, &w.bytes);
            }
            _ => push_nal(&mut out, header, &rbsp[..len]),
        }
    }
    out
}

fn decode_file(path: &Path, threads: usize, poison: bool) -> Vec<VideoFrame> {
    let input = Input::open(path.to_str().unwrap()).expect("open");
    let mut demux = fffmpeg_formats::es::open_h264(input, &Options::new()).expect("demux");
    let stream = demux.streams().iter().find(|s| s.params.codec_id == CodecId::H264).expect("stream").clone();
    let mut dec = H264Decoder::with_threads(&stream.params, threads).expect("decoder");
    // Reads of picture data that has not been decoded yet must show (see `set_poison`).
    dec.set_poison(poison);
    let mut frames = Vec::new();
    let drain = |dec: &mut H264Decoder, frames: &mut Vec<VideoFrame>| {
        while let Ok(Frame::Video(f)) = dec.receive_frame() {
            frames.push(f);
        }
    };
    loop {
        match demux.read_packet() {
            Ok(p) => {
                dec.send_packet(&p).unwrap_or_else(|e| panic!("decode error: {e}"));
                drain(&mut dec, &mut frames);
            }
            Err(Error::Eof) => break,
            Err(e) => panic!("demux: {e}"),
        }
    }
    dec.flush().expect("flush");
    drain(&mut dec, &mut frames);
    frames
}

/// Encode, rewrite, and compare the native decoder with ffmpeg on the rewritten stream.
fn check(
    name: &str,
    enc: &str,
    frames: usize,
    edit_sps: impl FnMut(&mut Sps) -> bool,
    edit_slice: impl FnMut(usize, &mut SliceHeader) -> Edit,
) {
    if !have_tools() {
        eprintln!("skipping {name}: ffmpeg with libx264 not found");
        return;
    }
    let tmp = TempDir::new(name);
    let (src, dst, yuv) = (tmp.0.join("src.h264"), tmp.0.join("dst.h264"), tmp.0.join("ref.yuv"));
    let n = frames.to_string();
    let mut args = vec![
        "-f",
        "lavfi",
        "-i",
        "testsrc2=s=176x144:r=25,rotate=a=t*0.7:c=gray,noise=alls=12:allf=t",
        "-frames:v",
        &n,
        "-pix_fmt",
        "yuv420p",
        "-c:v",
        "libx264",
    ];
    args.extend(enc.split_whitespace());
    args.push(src.to_str().unwrap());
    ffmpeg(&args);
    let rewritten = rewrite(&std::fs::read(&src).unwrap(), edit_sps, edit_slice);
    std::fs::write(&dst, rewritten).unwrap();
    if let Some(dir) = std::env::var_os("FFFMPEG_H264_KEEP") {
        std::fs::copy(&dst, Path::new(&dir).join(format!("{name}.h264"))).unwrap();
    }
    let complaints = ffmpeg(&[
        "-hwaccel",
        "none",
        "-i",
        dst.to_str().unwrap(),
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        yuv.to_str().unwrap(),
    ]);
    // A stream the oracle itself complains about would prove nothing.
    assert!(complaints.trim().is_empty(), "{name}: the rewritten stream is not clean for ffmpeg: {complaints}");
    let reference = std::fs::read(&yuv).unwrap();
    let frame_size = 176 * 144 * 3 / 2;
    // On the calling thread, then with frame threading (0 = one thread per CPU); the
    // threaded runs are repeated because a race would only show up now and then.
    for (threads, runs) in [(1, 2), (2, 3), (3, 3), (4, 3), (8, 3), (16, 3), (0, 3)] {
        for run in 0..runs {
            let decoded = decode_file(&dst, threads, threads != 1 || run == 1);
            let mut ours = Vec::with_capacity(reference.len());
            for f in &decoded {
                ours.extend_from_slice(&f.to_packed_bytes());
            }
            let name = format!("{name} [{threads} threads, run {run}]");
            assert_eq!(ours.len() / frame_size, reference.len() / frame_size, "{name}: frame count differs");
            if let Some(i) = ours.iter().zip(&reference).position(|(a, b)| a != b) {
                panic!("{name}: frame {} differs (byte {} of the frame)", i / frame_size, i % frame_size);
            }
        }
    }
}

fn push_mmco(h: &mut SliceHeader, op: u8, a: u32, b: u32) {
    h.adaptive_marking = true;
    h.mmco[h.mmco_count] = Op { op, a, b };
    h.mmco_count += 1;
}

/// Re-serialising every slice header unchanged must not change the decoded pictures:
/// this validates the rewriter itself on headers with weights and list modifications.
#[test]
fn identity_rewrite() {
    for (name, enc) in [
        ("identity-cabac", "-profile:v high -bf 2 -refs 4 -x264-params weightp=2:weightb=1:b-pyramid=normal"),
        ("identity-cavlc", "-profile:v main -coder 0 -bf 2 -refs 3 -x264-params weightp=2"),
    ] {
        check(name, enc, 40, |_| false, |_, _| Edit::Rewrite);
    }
}

/// Long-term references in P pictures: an IDR picture marked long-term, short-term
/// pictures converted with operation 3, the current picture stored with operation 6,
/// long-term pictures removed with operations 2 and 4, short-term ones with operation 1,
/// and long-term entries moved to the front of the list.
#[test]
fn long_term_references_p() {
    for (name, enc) in [
        ("lt-p-cavlc", "-profile:v baseline -refs 3 -g 100"),
        ("lt-p-cabac", "-profile:v main -bf 0 -refs 3 -g 100 -x264-params weightp=0"),
    ] {
        check(
            name,
            enc,
            30,
            |s| {
                s.max_num_ref_frames = 8;
                true
            },
            |pic, h| {
                match pic {
                    0 => h.long_term_reference = true,
                    // The previous picture becomes long-term index 1.
                    3 => push_mmco(h, 3, 0, 1),
                    // The current picture becomes long-term index 2.
                    5 => push_mmco(h, 6, 0, 2),
                    // Long-term picture 0 (the IDR picture) is dropped.
                    8 => push_mmco(h, 2, 0, 0),
                    // Only long-term indices below 2 may stay.
                    10 => push_mmco(h, 4, 2, 0),
                    // Drop the short-term picture two back, then keep this one as long-term 0.
                    12 => {
                        push_mmco(h, 1, 1, 0);
                        push_mmco(h, 6, 0, 0);
                    }
                    // Long-term picture 1 goes first, then the previous picture.
                    14 | 15 => {
                        h.rplm[0][0] = Op { op: 2, a: 1, b: 0 };
                        h.rplm[0][1] = Op { op: 0, a: 0, b: 0 };
                        h.rplm_count[0] = 2;
                    }
                    // A long-term index that is already in use is reassigned.
                    18 => push_mmco(h, 3, 1, 1),
                    _ => {}
                }
                Edit::Rewrite
            },
        );
    }
}

/// Long-term references in B pictures: list construction, temporal and spatial direct
/// prediction and implicit weights all special-case them.
#[test]
fn long_term_references_b() {
    for (name, enc) in [
        (
            "lt-b-temporal",
            "-profile:v main -bf 2 -refs 3 -g 100 -x264-params direct=temporal:weightb=1:weightp=0:b-pyramid=none",
        ),
        (
            "lt-b-spatial",
            "-profile:v high -bf 2 -refs 3 -g 100 -x264-params direct=spatial:weightb=1:weightp=0:b-pyramid=none",
        ),
        (
            "lt-b-cavlc",
            "-profile:v main -coder 0 -bf 3 -refs 3 -g 100 -x264-params direct=auto:weightb=0:weightp=0:b-pyramid=none",
        ),
    ] {
        let mut p_pictures = 0;
        check(
            name,
            enc,
            40,
            |s| {
                s.max_num_ref_frames = 8;
                true
            },
            move |_, h| {
                if h.idr {
                    h.long_term_reference = true;
                } else if h.slice_type == SLICE_P && h.first_mb == 0 {
                    p_pictures += 1;
                    match p_pictures {
                        // The previous reference picture becomes long-term index 1.
                        2 => push_mmco(h, 3, 0, 1),
                        // The current picture becomes long-term index 2.
                        4 => push_mmco(h, 6, 0, 2),
                        // Long-term picture 1 is dropped.
                        7 => push_mmco(h, 2, 1, 0),
                        _ => {}
                    }
                }
                Edit::Rewrite
            },
        );
    }
}

/// Picture order count type 1 (derived from frame_num and a cycle of offsets).
#[test]
fn poc_type_1() {
    check(
        "poc1",
        "-profile:v baseline -refs 2 -g 100",
        30,
        |s| {
            assert_eq!(s.poc_type, 2, "the encoder is expected to use POC type 2 without B-frames");
            s.poc_type = 1;
            s.delta_pic_order_always_zero = true;
            s.ref_frame_offsets = vec![2];
            true
        },
        |_, _| Edit::Keep,
    );
    // A longer cycle with uneven steps.
    check(
        "poc1-cycle",
        "-profile:v main -bf 0 -refs 2 -g 100",
        30,
        |s| {
            s.poc_type = 1;
            s.delta_pic_order_always_zero = true;
            s.ref_frame_offsets = vec![2, 4, 2];
            true
        },
        |_, _| Edit::Keep,
    );
}

/// Memory management operation 5 resets frame numbering and picture order mid-stream.
#[test]
fn mmco_reset() {
    for (name, enc) in
        [("mmco5-cavlc", "-profile:v baseline -refs 1 -g 100"), ("mmco5-cabac", "-profile:v main -bf 0 -refs 1 -g 100")]
    {
        let mut base = 0;
        let log2 = std::cell::Cell::new(4);
        check(
            name,
            enc,
            30,
            |s| {
                log2.set(s.log2_max_frame_num);
                false
            },
            |pic, h| {
                // Pictures after the reset count frame_num from it.
                h.frame_num = (h.frame_num - base).rem_euclid(1 << log2.get());
                if pic == 9 || pic == 20 {
                    push_mmco(h, 5, 0, 0);
                    base = (base + h.frame_num).rem_euclid(1 << log2.get());
                }
                Edit::Rewrite
            },
        );
    }
}

/// Operation 5 in a stream with B pictures: the pictures after the reset predict from
/// the reset picture, so its picture order count (zero after the reset) feeds temporal
/// direct prediction and implicit weights.
#[test]
fn mmco_reset_with_b_pictures() {
    for (name, enc) in [
        ("mmco5-b-temporal", "-profile:v main -bf 2 -refs 1 -g 100 -x264-params b-adapt=0:b-pyramid=none:direct=temporal:weightb=1:weightp=0"),
        ("mmco5-b-spatial", "-profile:v high -bf 2 -refs 1 -g 100 -x264-params b-adapt=0:b-pyramid=none:direct=spatial:weightb=1:weightp=0"),
    ] {
        let (frame_bits, poc_bits) = (std::cell::Cell::new(4), std::cell::Cell::new(4));
        let (mut frame_base, mut poc_base) = (0, 0);
        let mut p_pictures = 0;
        let mut dropping = false;
        check(
            name,
            enc,
            40,
            |s| {
                assert_eq!(s.poc_type, 0);
                frame_bits.set(s.log2_max_frame_num);
                poc_bits.set(s.log2_max_poc_lsb);
                false
            },
            |_, h| {
                if h.idr {
                    return Edit::Keep;
                }
                if h.slice_type == SLICE_B && dropping {
                    // These would need the reference pictures the reset removed.
                    return Edit::Drop;
                }
                dropping = false;
                let reset = h.slice_type == SLICE_P && h.first_mb == 0 && {
                    p_pictures += 1;
                    p_pictures == 3 || p_pictures == 7
                };
                let (frame_num, poc_lsb) = (h.frame_num, h.poc_lsb);
                h.frame_num = (frame_num - frame_base).rem_euclid(1 << frame_bits.get());
                h.poc_lsb = (poc_lsb - poc_base).rem_euclid(1 << poc_bits.get());
                if reset {
                    push_mmco(h, 5, 0, 0);
                    // Later pictures count from this one.
                    frame_base = frame_num;
                    poc_base = poc_lsb;
                    dropping = true;
                }
                Edit::Rewrite
            },
        );
    }
}
