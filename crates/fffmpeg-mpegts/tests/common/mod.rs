//! Helpers shared by the integration tests.
#![allow(dead_code)]
use fffmpeg_core::bits::BitWriter;
use fffmpeg_core::{
    CodecId, CodecParameters, Demuxer, Input, Metadata, Options, Output, Packet, PixelFormat, Rational, Registry,
    SampleFormat, Stream,
};
use std::path::PathBuf;

pub const TB: Rational = Rational { num: 1, den: 90000 };

pub fn registry() -> Registry {
    let mut r = Registry::new();
    fffmpeg_mpegts::register(&mut r);
    r
}

/// Deterministic pseudo random bytes without zeros (so that no start codes appear).
pub fn noise(seed: u32, len: usize) -> Vec<u8> {
    let mut x = seed.wrapping_mul(2654435761).wrapping_add(12345) | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x % 255) as u8 + 1
        })
        .collect()
}

/// Insert emulation prevention bytes.
pub fn escape_rbsp(rbsp: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut zeros = 0;
    for &b in rbsp {
        if zeros >= 2 && b <= 3 {
            out.push(3);
            zeros = 0;
        }
        zeros = if b == 0 { zeros + 1 } else { 0 };
        out.push(b);
    }
    out
}

/// A baseline profile SPS NAL unit with VUI timing.
pub fn h264_sps(width: usize, height: usize, fps: u32) -> Vec<u8> {
    let mut w = BitWriter::new();
    w.put(8, 66);
    w.put(8, 0);
    w.put(8, 30);
    w.put_ue(0); // sps id
    w.put_ue(0); // log2_max_frame_num
    w.put_ue(0); // poc type
    w.put_ue(0); // log2_max_poc_lsb
    w.put_ue(1); // ref frames
    w.put_bit(false);
    w.put_ue((width / 16 - 1) as u32);
    w.put_ue((height / 16 - 1) as u32);
    w.put_bit(true); // frame_mbs_only
    w.put_bit(true); // direct_8x8
    w.put_bit(false); // cropping
    w.put_bit(true); // vui
    w.put_bit(false); // aspect ratio
    w.put_bit(false); // overscan
    w.put_bit(false); // video signal
    w.put_bit(false); // chroma loc
    w.put_bit(true); // timing
    w.put(32, 1);
    w.put(32, fps * 2);
    w.put_bit(true);
    w.put_bit(false);
    w.put_bit(false);
    w.put_bit(false);
    w.put_bit(false);
    w.put_bit(true); // rbsp stop bit
    let mut nal = vec![0x67];
    nal.extend(escape_rbsp(&w.finish()));
    nal
}

pub fn h264_pps() -> Vec<u8> {
    vec![0x68, 0xCE, 0x3C, 0x80]
}

/// One fake H.264 access unit in Annex B: AUD, (SPS, PPS on keyframes), one slice.
pub fn h264_au(n: u32, key: bool, size: usize, sps: &[u8]) -> Vec<u8> {
    let mut d = vec![0, 0, 0, 1, 0x09, 0xF0];
    if key {
        d.extend_from_slice(&[0, 0, 0, 1]);
        d.extend_from_slice(sps);
        d.extend_from_slice(&[0, 0, 0, 1]);
        d.extend_from_slice(&h264_pps());
    }
    d.extend_from_slice(&[0, 0, 1]);
    d.push(if key { 0x65 } else { 0x41 });
    d.push(0x88); // first_mb_in_slice = 0
    d.extend(noise(n + 1, size));
    d
}

pub fn video_stream(index: usize, sps: &[u8]) -> Stream {
    let mut p = CodecParameters::video(CodecId::H264, 320, 240, PixelFormat::Yuv420p);
    let mut extra = vec![0, 0, 0, 1];
    extra.extend_from_slice(sps);
    extra.extend_from_slice(&[0, 0, 0, 1]);
    extra.extend_from_slice(&h264_pps());
    p.extradata = extra;
    p.frame_rate = Rational::new(25, 1);
    Stream::new(index, p, TB)
}

pub fn aac_stream(index: usize, rate: u32, channels: u16) -> Stream {
    let mut p = CodecParameters::audio(CodecId::Aac, rate, channels, SampleFormat::F32);
    p.extradata = fffmpeg_core::h26x::aac_make_asc(2, rate, channels as u8);
    Stream::new(index, p, TB)
}

/// An MPEG-1 layer 2/3 frame, 48 kHz stereo (layer 2: 192 kb/s, layer 3: 128 kb/s).
pub fn mpa_frame(layer: u8, n: u32) -> Vec<u8> {
    let (hdr, size) = if layer == 2 { ([0xFF, 0xFD, 0xA4, 0x00], 576) } else { ([0xFF, 0xFB, 0x94, 0x00], 384) };
    let mut f = hdr.to_vec();
    f.extend(noise(n + 7, size - 4).iter().map(|b| b & 0x7F));
    f
}

/// An AC-3 frame: 48 kHz, 192 kb/s, stereo (768 bytes).
pub fn ac3_frame(n: u32) -> Vec<u8> {
    let mut f = vec![0x0B, 0x77, 0x12, 0x34, 0x14, 0x40, 0x40, 0x00];
    f.extend(noise(n + 3, 768 - 8).iter().map(|b| b & 0x7F));
    f
}

pub fn packet(stream: usize, data: Vec<u8>, pts: i64, dts: i64, dur: i64, key: bool) -> Packet {
    let mut p = Packet::new(stream, data);
    p.pts = Some(pts);
    p.dts = Some(dts);
    p.duration = dur;
    p.time_base = TB;
    p.key = key;
    p
}

pub fn mux_to_memory(fmt: &str, streams: &[Stream], meta: &Metadata, opts: &Options, packets: &[Packet]) -> Vec<u8> {
    let reg = registry();
    let desc = reg.muxer_by_name(fmt).unwrap();
    let path = temp_dir("mem").join("out.ts");
    let mut m = (desc.muxer.unwrap())(Output::create(path.to_str().unwrap()).unwrap(), opts).unwrap();
    m.write_header(streams, meta).unwrap();
    for p in packets {
        m.write_packet(p).unwrap();
    }
    m.write_trailer().unwrap();
    drop(m);
    let data = std::fs::read(&path).unwrap();
    let _ = std::fs::remove_dir_all(path.parent().unwrap());
    data
}

pub fn open_memory(data: Vec<u8>) -> Box<dyn Demuxer> {
    fffmpeg_mpegts::demux::open(Input::from_memory(data, "mem.ts"), &Options::new()).unwrap()
}

pub fn read_all(d: &mut dyn Demuxer) -> Vec<Packet> {
    let mut out = Vec::new();
    loop {
        match d.read_packet() {
            Ok(p) => out.push(p),
            Err(e) if e.is_eof() => break,
            Err(e) => panic!("read_packet: {e}"),
        }
    }
    out
}

/// A unique scratch directory under the system temp dir.
pub fn temp_dir(tag: &str) -> PathBuf {
    use std::sync::atomic::{AtomicU32, Ordering};
    static N: AtomicU32 = AtomicU32::new(0);
    let dir = std::env::temp_dir().join(format!(
        "fffmpeg-mpegts-{tag}-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

pub fn have(tool: &str) -> bool {
    std::process::Command::new(tool).arg("-version").output().map(|o| o.status.success()).unwrap_or(false)
}

pub fn adler32(d: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for chunk in d.chunks(5552) {
        for &x in chunk {
            a += x as u32;
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    (b << 16) | a
}

/// A simple test programme: 25 fps video with a keyframe every `gop` frames (no B-frames)
/// plus 48 kHz AAC, interleaved by dts. Returns (streams, packets).
pub fn av_programme(frames: u32, gop: u32) -> (Vec<Stream>, Vec<Packet>) {
    let sps = h264_sps(320, 240, 25);
    let streams = vec![video_stream(0, &sps), aac_stream(1, 48000, 2)];
    let mut packets = Vec::new();
    let mut a = 0u32;
    for n in 0..frames {
        let key = n % gop == 0;
        let t = n as i64 * 3600;
        packets.push(packet(
            0,
            h264_au(n, key, if key { 3000 } else { 700 + (n as usize % 5) * 150 }, &sps),
            t,
            t,
            3600,
            key,
        ));
        while (a as i64) * 1920 < t + 3600 {
            packets.push(packet(
                1,
                noise(1000 + a, 180 + (a as usize % 7) * 11),
                a as i64 * 1920,
                a as i64 * 1920,
                1920,
                true,
            ));
            a += 1;
        }
    }
    (streams, packets)
}
