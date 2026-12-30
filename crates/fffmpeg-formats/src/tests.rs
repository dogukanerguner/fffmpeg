//! Cross-format tests: round trips through the muxers and demuxers of this crate,
//! robustness against damaged input, and interoperability with the system `ffmpeg` /
//! `ffprobe` (those tests skip themselves when the tools are missing).
use crate::hash::{hex, md5};
use crate::util::{self, SharedBuf};
use fffmpeg_core::{
    CodecId, CodecParameters, Demuxer, Error, Input, MediaType, Metadata, Muxer, Options, Packet, PixelFormat,
    Rational, Registry, Result, SampleFormat, Stream,
};
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};

const TINY_H264: &[u8] = include_bytes!("testdata/tiny.h264");
const TINY_HEVC: &[u8] = include_bytes!("testdata/tiny.hevc");
const TINY_M4V: &[u8] = include_bytes!("testdata/tiny.m4v");

/// A unique directory below the system temp dir, removed on drop.
struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.subsec_nanos());
        let name =
            format!("fffmpeg-formats-{tag}-{}-{}-{nanos}", std::process::id(), COUNTER.fetch_add(1, Ordering::Relaxed));
        let path = std::env::temp_dir().join(name);
        std::fs::create_dir_all(&path).expect("create temp dir");
        TempDir(path)
    }
    fn file(&self, name: &str) -> String {
        self.0.join(name).to_string_lossy().into_owned()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Deterministic pseudo random bytes.
fn noise(seed: u64, len: usize) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 32) as u8
        })
        .collect()
}

fn packet(stream: usize, data: Vec<u8>, ts: i64, duration: i64, tb: Rational, key: bool) -> Packet {
    let mut p = Packet::new(stream, data);
    p.pts = Some(ts);
    p.dts = Some(ts);
    p.duration = duration;
    p.time_base = tb;
    p.key = key;
    p
}

fn video_stream(index: usize, codec: CodecId, w: usize, h: usize, pix: PixelFormat, fps: i64) -> Stream {
    let mut p = CodecParameters::video(codec, w, h, pix);
    p.frame_rate = Rational::new(fps, 1);
    Stream::new(index, p, Rational::new(1, fps))
}

fn audio_stream(index: usize, codec: CodecId, rate: u32, channels: u16) -> Stream {
    let p = CodecParameters::audio(codec, rate, channels, SampleFormat::S16);
    Stream::new(index, p, Rational::new(1, rate as i64))
}

fn open_bytes(reg: &Registry, format: &str, bytes: Vec<u8>) -> Result<Box<dyn Demuxer>> {
    let desc = reg.demuxer_by_name(format).expect("demuxer registered");
    (desc.demuxer.expect("has demuxer"))(Input::from_memory(bytes, format), &Options::new())
}

/// Open as a pipe: nothing can be seeked.
fn open_stream(reg: &Registry, format: &str, bytes: Vec<u8>) -> Result<Box<dyn Demuxer>> {
    let desc = reg.demuxer_by_name(format).expect("demuxer registered");
    let reader = Box::new(std::io::Cursor::new(bytes));
    (desc.demuxer.expect("has demuxer"))(Input::from_reader(reader, format), &Options::new())
}

fn read_all(d: &mut dyn Demuxer) -> Vec<Packet> {
    let mut out = Vec::new();
    loop {
        match d.read_packet() {
            Ok(p) => out.push(p),
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet failed: {e}"),
        }
        assert!(out.len() < 1_000_000, "demuxer does not terminate");
    }
    out
}

/// Read until an error or the end; used with damaged input where errors are fine.
fn drain(d: &mut dyn Demuxer) -> usize {
    let mut n = 0;
    while d.read_packet().is_ok() {
        n += 1;
        assert!(n < 1_000_000, "demuxer does not terminate");
    }
    n
}

/// Mux into a file (seekable output, so headers get patched) and return its bytes.
fn mux(
    reg: &Registry,
    dir: &TempDir,
    name: &str,
    opts: &Options,
    streams: &[Stream],
    metadata: &Metadata,
    packets: &[Packet],
) -> Vec<u8> {
    let path = dir.file(name);
    let mut m = util::create_muxer(reg, &path, None, opts).expect("create muxer");
    m.write_header(streams, metadata).expect("write_header");
    for p in packets {
        m.write_packet(p).expect("write_packet");
    }
    m.write_trailer().expect("write_trailer");
    drop(m);
    std::fs::read(&path).expect("read back")
}

/// Mux into a non-seekable sink.
fn mux_stream(reg: &Registry, format: &str, streams: &[Stream], metadata: &Metadata, packets: &[Packet]) -> Vec<u8> {
    let buf = SharedBuf::default();
    let desc = reg.muxer_by_name(format).expect("muxer registered");
    let mut m: Box<dyn Muxer> = (desc.muxer.expect("has muxer"))(buf.output(), &Options::new()).expect("create");
    m.write_header(streams, metadata).expect("write_header");
    for p in packets {
        m.write_packet(p).expect("write_packet");
    }
    m.write_trailer().expect("write_trailer");
    buf.take()
}

fn of_stream(packets: &[Packet], stream: usize) -> Vec<&Packet> {
    packets.iter().filter(|p| p.stream_index == stream).collect()
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

/// VP8-like frames: the lowest bit of the first byte is clear on key frames.
fn vp8_packets(count: usize, size: usize, gop: usize) -> Vec<Packet> {
    (0..count)
        .map(|i| {
            let key = i % gop == 0;
            let mut data = noise(i as u64 + 1, size + (i % 7));
            data[0] = if key { 0x10 } else { 0x11 };
            packet(0, data, i as i64, 1, Rational::new(1, 25), key)
        })
        .collect()
}

fn pcm_packets(stream: usize, count: usize, samples: usize, block: usize, rate: i64) -> Vec<Packet> {
    (0..count)
        .map(|i| {
            let data = noise(1000 + i as u64, samples * block);
            packet(stream, data, (i * samples) as i64, samples as i64, Rational::new(1, rate), true)
        })
        .collect()
}

/// Interleave two packet lists by time.
fn interleave(a: Vec<Packet>, b: Vec<Packet>) -> Vec<Packet> {
    let time = |p: &Packet| p.dts.unwrap_or(0) as f64 * p.time_base.as_f64();
    let mut all: Vec<Packet> = a.into_iter().chain(b).collect();
    all.sort_by(|x, y| time(x).partial_cmp(&time(y)).unwrap());
    all
}

// ---------------------------------------------------------------------------------
// AVI
// ---------------------------------------------------------------------------------

#[test]
fn avi_video_and_pcm_roundtrip() {
    let reg = util::registry();
    let dir = TempDir::new("avi-rt");
    let streams =
        [video_stream(0, CodecId::Vp8, 64, 48, PixelFormat::Yuv420p, 25), audio_stream(1, CodecId::PcmS16le, 44100, 2)];
    let video = vp8_packets(50, 300, 10);
    let audio = pcm_packets(1, 50, 1764, 4, 44100);
    let sent = interleave(video.clone(), audio.clone());
    let mut meta = Metadata::new();
    meta.set("title", "Round trip");
    meta.set("artist", "fffmpeg");
    meta.set("encoder", "FFFmpeg test");
    let bytes = mux(&reg, &dir, "a.avi", &Options::new(), &streams, &meta, &sent);
    assert_eq!(reg.probe(&fffmpeg_core::ProbeData { buf: &bytes, filename: "x" }).map(|(d, _)| d.name), Some("avi"));

    let mut d = open_bytes(&reg, "avi", bytes.clone()).unwrap();
    assert_eq!(d.metadata().get("title"), Some("Round trip"));
    assert_eq!(d.metadata().get("artist"), Some("fffmpeg"));
    assert_eq!(d.metadata().get("software"), Some("FFFmpeg test"));
    let st = d.streams().to_vec();
    assert_eq!(st.len(), 2);
    assert_eq!((st[0].params.codec_id, st[0].params.width, st[0].params.height), (CodecId::Vp8, 64, 48));
    assert_eq!(st[0].params.frame_rate, Rational::new(25, 1));
    assert_eq!(st[0].nb_frames, Some(50));
    assert_eq!(st[1].params.codec_id, CodecId::PcmS16le);
    assert_eq!((st[1].params.sample_rate, st[1].params.channels, st[1].params.block_align), (44100, 2, 4));
    assert_eq!(d.duration(), Some(2_000_000));
    let got = read_all(d.as_mut());
    let v = of_stream(&got, 0);
    assert_eq!(v.len(), video.len());
    for (g, s) in v.iter().zip(&video) {
        assert_eq!(g.data, s.data);
        assert_eq!((g.pts, g.dts, g.key, g.duration), (s.pts, s.dts, s.key, 1));
        assert_eq!(g.time_base, Rational::new(1, 25));
    }
    // PCM comes back in pieces of 1024 samples: the bytes and the timeline are unchanged.
    let a = of_stream(&got, 1);
    let joined: Vec<u8> = a.iter().flat_map(|p| p.data.iter().copied()).collect();
    let original: Vec<u8> = audio.iter().flat_map(|p| p.data.iter().copied()).collect();
    assert_eq!(joined, original);
    let mut next = 0;
    for p in &a {
        assert_eq!(p.pts, Some(next));
        assert_eq!(p.duration, p.data.len() as i64 / 4);
        next += p.duration;
    }
    // Seeking lands on the key frame at or before the target.
    d.seek(1_500_000).unwrap();
    let after = read_all(d.as_mut());
    let first_video = after.iter().find(|p| p.stream_index == 0).unwrap();
    assert_eq!((first_video.pts, first_video.key), (Some(30), true));
    assert_eq!(first_video.data, video[30].data);
    let first_audio = after.iter().find(|p| p.stream_index == 1).unwrap();
    let audio_time = first_audio.pts.unwrap() as f64 / 44100.0;
    assert!((audio_time - 1.2).abs() < 0.1, "audio resumes near the video: {audio_time}");
    d.seek(0).unwrap();
    assert_eq!(read_all(d.as_mut()).len(), got.len());

    // The same file through a pipe: no index, key frames are found in the payload.
    let mut piped = open_stream(&reg, "avi", bytes).unwrap();
    let got2 = read_all(piped.as_mut());
    assert_eq!(got2.len(), got.len());
    for (a, b) in got.iter().zip(&got2) {
        assert_eq!((a.stream_index, a.pts, a.key, &a.data), (b.stream_index, b.pts, b.key, &b.data));
    }
    assert!(piped.seek(0).is_err());

    // Written to a pipe the headers cannot be patched, the content is still all there.
    let unpatched = mux_stream(&reg, "avi", &streams, &meta, &sent);
    let mut d = open_bytes(&reg, "avi", unpatched).unwrap();
    assert_eq!(of_stream(&read_all(d.as_mut()), 0).len(), 50);
}

#[test]
fn avi_seek_without_index() {
    let reg = util::registry();
    let dir = TempDir::new("avi-noidx");
    let streams = [video_stream(0, CodecId::Vp8, 64, 48, PixelFormat::Yuv420p, 25)];
    let video = vp8_packets(40, 500, 8);
    let mut bytes = mux(&reg, &dir, "a.avi", &Options::new(), &streams, &Metadata::new(), &video);
    // Cut the idx1 chunk off, as in a recording that was never finished.
    let idx = bytes.windows(4).rposition(|w| w == b"idx1").unwrap();
    bytes.truncate(idx);
    let mut d = open_bytes(&reg, "avi", bytes).unwrap();
    assert_eq!(read_all(d.as_mut()).len(), 40);
    d.seek(1_000_000).unwrap();
    let p = d.read_packet().unwrap();
    assert_eq!((p.pts, p.key), (Some(24), true));
    assert_eq!(p.data, video[24].data);
}

#[test]
fn avi_raw_video_layouts() {
    let reg = util::registry();
    let dir = TempDir::new("avi-raw");
    let (w, h) = (5usize, 3usize);
    let cases: [(PixelFormat, usize); 6] = [
        (PixelFormat::Bgr24, w * h * 3),
        (PixelFormat::Rgb24, w * h * 3),
        (PixelFormat::Bgra, w * h * 4),
        (PixelFormat::Pal8, w * h + 1024),
        (PixelFormat::Yuv420p, w * h + 2 * 3 * 2),
        (PixelFormat::Yuyv422, 6 * h * 2),
    ];
    for (n, (pix, size)) in cases.into_iter().enumerate() {
        let width = if pix == PixelFormat::Yuyv422 { 6 } else { w };
        let streams = [video_stream(0, CodecId::RawVideo, width, h, pix, 10)];
        assert_eq!(pix.image_size(width, h), size, "{}", pix.name());
        let frames: Vec<Packet> = (0..3)
            .map(|i| {
                let mut data = noise(n as u64 * 10 + i, size);
                if pix == PixelFormat::Pal8 {
                    // opaque palette entries
                    for e in data[w * h..].chunks_exact_mut(4) {
                        e[3] = 0xff;
                    }
                }
                packet(0, data, i as i64, 1, Rational::new(1, 10), true)
            })
            .collect();
        let bytes = mux(&reg, &dir, "raw.avi", &Options::new(), &streams, &Metadata::new(), &frames);
        let mut d = open_bytes(&reg, "avi", bytes).unwrap();
        let st = &d.streams()[0];
        assert_eq!(st.params.codec_id, CodecId::RawVideo);
        let expect_pix = match pix {
            PixelFormat::Rgb24 => PixelFormat::Bgr24,
            other => other,
        };
        assert_eq!(st.params.pix_fmt, Some(expect_pix), "{}", pix.name());
        assert_eq!((st.params.width, st.params.height), (width, h));
        let got = read_all(d.as_mut());
        assert_eq!(got.len(), 3);
        for (g, s) in got.iter().zip(&frames) {
            let mut expect = s.data.clone();
            if pix == PixelFormat::Rgb24 {
                for px in expect.chunks_exact_mut(3) {
                    px.swap(0, 2);
                }
            }
            if pix == PixelFormat::Pal8 {
                // The palette is stored once, in the header: that of the first frame.
                expect[w * h..].copy_from_slice(&frames[0].data[w * h..]);
            }
            assert_eq!(g.data, expect, "{}", pix.name());
            assert!(g.key);
        }
    }
    // A frame that is too small is refused instead of written as garbage.
    let streams = [video_stream(0, CodecId::RawVideo, 8, 8, PixelFormat::Bgr24, 10)];
    let mut m = util::create_muxer(&reg, &dir.file("bad.avi"), None, &Options::new()).unwrap();
    m.write_header(&streams, &Metadata::new()).unwrap();
    assert!(m.write_packet(&packet(0, vec![0; 10], 0, 1, Rational::new(1, 10), true)).is_err());
}

#[test]
fn avi_opendml_segments() {
    let reg = util::registry();
    let dir = TempDir::new("avi-odml");
    let streams =
        [video_stream(0, CodecId::Vp8, 64, 48, PixelFormat::Yuv420p, 25), audio_stream(1, CodecId::PcmS16le, 8000, 1)];
    let video = vp8_packets(200, 2000, 20);
    let audio = pcm_packets(1, 200, 320, 2, 8000);
    let sent = interleave(video.clone(), audio.clone());
    let mut opts = Options::new();
    opts.set("max_riff_size", "65536");
    let bytes = mux(&reg, &dir, "odml.avi", &opts, &streams, &Metadata::new(), &sent);
    assert!(bytes.len() > 400_000);
    for tag in [&b"AVIX"[..], b"indx", b"ix00", b"ix01", b"dmlh", b"idx1"] {
        assert!(contains(&bytes, tag), "missing {}", String::from_utf8_lossy(tag));
    }
    let segments = bytes.windows(4).filter(|w| w == b"AVIX").count();
    assert!(segments >= 6, "{segments} continuation segments");

    let mut d = open_bytes(&reg, "avi", bytes.clone()).unwrap();
    assert_eq!(d.streams()[0].nb_frames, Some(200));
    assert_eq!(d.duration(), Some(8_000_000));
    let got = read_all(d.as_mut());
    let v = of_stream(&got, 0);
    assert_eq!(v.len(), 200);
    for (g, s) in v.iter().zip(&video) {
        assert_eq!((g.pts, g.key, &g.data), (s.pts, s.key, &s.data));
    }
    let joined: Vec<u8> = of_stream(&got, 1).iter().flat_map(|p| p.data.iter().copied()).collect();
    let original: Vec<u8> = audio.iter().flat_map(|p| p.data.iter().copied()).collect();
    assert_eq!(joined, original);
    // Seek into the last segment through the super index.
    d.seek(7_500_000).unwrap();
    let p = loop {
        let p = d.read_packet().unwrap();
        if p.stream_index == 0 {
            break p;
        }
    };
    assert_eq!((p.pts, p.key), (Some(180), true));
    assert_eq!(p.data, video[180].data);
    // Sequential reading walks through every segment as well.
    let mut piped = open_stream(&reg, "avi", bytes).unwrap();
    assert_eq!(of_stream(&read_all(piped.as_mut()), 0).len(), 200);
}

#[test]
fn avi_non_interleaved_is_read_in_time_order() {
    let reg = util::registry();
    let dir = TempDir::new("avi-ni");
    let streams =
        [video_stream(0, CodecId::Vp8, 64, 48, PixelFormat::Yuv420p, 25), audio_stream(1, CodecId::PcmU8, 8000, 1)];
    let video = vp8_packets(50, 200, 10);
    let audio = pcm_packets(1, 50, 320, 1, 8000);
    // All of the video first, then all of the audio.
    let sent: Vec<Packet> = video.iter().cloned().chain(audio.iter().cloned()).collect();
    let bytes = mux(&reg, &dir, "ni.avi", &Options::new(), &streams, &Metadata::new(), &sent);
    let mut d = open_bytes(&reg, "avi", bytes.clone()).unwrap();
    let got = read_all(d.as_mut());
    assert_eq!(got.len(), 100);
    let time = |p: &Packet| p.dts.unwrap() as f64 * p.time_base.as_f64();
    for w in got.windows(2) {
        assert!(time(&w[1]) + 1e-9 >= time(&w[0]), "packets come out ordered by time");
    }
    assert!(got[..4].iter().any(|p| p.stream_index == 1), "audio is interleaved with the video");
    for (g, s) in of_stream(&got, 1).iter().zip(&audio) {
        assert_eq!((g.pts, &g.data), (s.pts, &s.data));
    }
    d.seek(1_000_000).unwrap();
    let after = read_all(d.as_mut());
    assert_eq!(after.iter().find(|p| p.stream_index == 0).unwrap().pts, Some(20));
    assert_eq!(after.iter().find(|p| p.stream_index == 1).unwrap().pts, Some(6400));
    // Without seeking the file order is all that can be offered.
    let mut piped = open_stream(&reg, "avi", bytes).unwrap();
    let got = read_all(piped.as_mut());
    assert!(got[..50].iter().all(|p| p.stream_index == 0));
}

/// MPEG-1 layer III frames, 128 kbit/s at 44.1 kHz: 417 bytes without padding.
fn mp3_frames(count: usize) -> Vec<Vec<u8>> {
    (0..count)
        .map(|i| {
            let mut f = noise(77 + i as u64, 417);
            f[..4].copy_from_slice(&[0xff, 0xfb, 0x90, 0x00]);
            // no accidental sync words inside the frame
            for b in f[4..].iter_mut() {
                if *b == 0xff {
                    *b = 0xfe;
                }
            }
            f
        })
        .collect()
}

#[test]
fn avi_mp3_is_reframed() {
    let reg = util::registry();
    let dir = TempDir::new("avi-mp3");
    let mut st = audio_stream(0, CodecId::Mp3, 44100, 2);
    st.params.bit_rate = 128_000;
    let frames = mp3_frames(30);
    // Hand the muxer two frames per packet: the demuxer must cut them apart again.
    let sent: Vec<Packet> = frames
        .chunks(2)
        .enumerate()
        .map(|(i, pair)| packet(0, pair.concat(), i as i64 * 2304, 2304, Rational::new(1, 44100), true))
        .collect();
    let bytes = mux(&reg, &dir, "a.avi", &Options::new(), &[st], &Metadata::new(), &sent);
    let mut d = open_bytes(&reg, "avi", bytes).unwrap();
    let s = &d.streams()[0];
    assert_eq!(s.params.codec_id, CodecId::Mp3);
    assert_eq!((s.params.sample_rate, s.params.channels, s.params.frame_size), (44100, 2, 1152));
    assert_eq!(s.time_base, Rational::new(1, 44100));
    let got = read_all(d.as_mut());
    assert_eq!(got.len(), 30);
    for (i, (g, f)) in got.iter().zip(&frames).enumerate() {
        assert_eq!(&g.data, f);
        assert_eq!((g.pts, g.duration), (Some(i as i64 * 1152), 1152));
    }
}

fn es_packets(reg: &Registry, format: &str, bytes: &[u8]) -> (Vec<Stream>, Vec<Packet>) {
    let mut d = open_bytes(reg, format, bytes.to_vec()).unwrap();
    let streams = d.streams().to_vec();
    (streams, read_all(d.as_mut()))
}

#[test]
fn avi_derives_pts_for_b_frames() {
    let reg = util::registry();
    let dir = TempDir::new("avi-pts");
    for (format, bytes, codec) in
        [("h264", TINY_H264, CodecId::H264), ("hevc", TINY_HEVC, CodecId::Hevc), ("m4v", TINY_M4V, CodecId::Mpeg4)]
    {
        let (streams, source) = es_packets(&reg, format, bytes);
        assert_eq!(source.len(), 8, "{format}");
        assert!(source.windows(2).any(|w| w[1].pts < w[0].pts), "{format} has reordered frames");
        let avi = mux(&reg, &dir, "b.avi", &Options::new(), &streams, &Metadata::new(), &source);
        let mut d = open_bytes(&reg, "avi", avi.clone()).unwrap();
        let st = d.streams()[0].clone();
        assert_eq!(st.params.codec_id, codec);
        assert_eq!(st.params.pix_fmt, Some(PixelFormat::Yuv420p), "{format}");
        assert_eq!((st.params.width, st.params.height), (streams[0].params.width, streams[0].params.height));
        assert!(!st.params.extradata.is_empty(), "{format}: parameter sets become extradata");
        let got = read_all(d.as_mut());
        assert_eq!(got.len(), source.len());
        let offset = source[0].pts.unwrap() - source[0].dts.unwrap();
        for (i, (g, s)) in got.iter().zip(&source).enumerate() {
            assert_eq!(g.data, s.data, "{format} packet {i}");
            assert_eq!(g.key, s.key, "{format} packet {i}");
            assert_eq!(g.dts, Some(i as i64));
            // The same display order as the elementary stream demuxer found.
            assert_eq!(g.pts.unwrap() - g.dts.unwrap(), s.pts.unwrap() - s.dts.unwrap(), "{format} packet {i}");
            assert!(g.pts.unwrap() >= g.dts.unwrap());
        }
        assert!(offset >= 1, "{format}");
        // Back to an elementary stream: byte for byte the original.
        let es = mux_stream(&reg, format, &d.streams().to_vec(), &Metadata::new(), &got);
        assert_eq!(es, bytes, "{format}");
        // Seeking restarts the analysis at a key frame.
        d.seek(250_000).unwrap();
        let p = d.read_packet().unwrap();
        assert!(p.key && p.dts.unwrap() >= 4, "{format}: {:?}", p.dts);
        // No panics on any prefix of the file.
        for len in (0..avi.len()).step_by(41) {
            if let Ok(mut d) = open_bytes(&reg, "avi", avi[..len].to_vec()) {
                drain(d.as_mut());
            }
        }
    }
}

// ---------------------------------------------------------------------------------
// FLV
// ---------------------------------------------------------------------------------

#[test]
fn flv_h264_aac_roundtrip() {
    let reg = util::registry();
    let dir = TempDir::new("flv-rt");
    let (mut streams, video) = es_packets(&reg, "h264", TINY_H264);
    let mut audio = audio_stream(1, CodecId::Aac, 44100, 2);
    audio.params.extradata = vec![0x12, 0x10];
    streams.push(audio);
    let aac: Vec<Packet> = (0..14)
        .map(|i| packet(1, noise(500 + i, 90 + i as usize), i as i64 * 1024, 1024, Rational::new(1, 44100), true))
        .collect();
    let sent = interleave(video.clone(), aac.clone());
    let mut meta = Metadata::new();
    meta.set("title", "Tiny");
    // the writing program comes from the `encoder` tag (none with -bitexact)
    meta.set("encoder", "FFFmpeg test");
    let bytes = mux(&reg, &dir, "a.flv", &Options::new(), &streams, &meta, &sent);
    let mut d = open_bytes(&reg, "flv", bytes.clone()).unwrap();
    assert_eq!(d.metadata().get("title"), Some("Tiny"));
    assert_eq!(d.metadata().get("encoder"), Some("FFFmpeg test"));
    let st = d.streams().to_vec();
    let v = st.iter().find(|s| s.params.media_type == MediaType::Video).unwrap();
    let a = st.iter().find(|s| s.params.media_type == MediaType::Audio).unwrap();
    assert_eq!((v.params.codec_id, v.params.width, v.params.height), (CodecId::H264, 32, 32));
    assert_eq!(v.params.extradata.first(), Some(&1), "avcC record");
    assert_eq!(v.params.pix_fmt, Some(PixelFormat::Yuv420p));
    assert_eq!((a.params.codec_id, a.params.sample_rate, a.params.channels), (CodecId::Aac, 44100, 2));
    assert_eq!(a.params.extradata, vec![0x12, 0x10]);
    let duration = d.duration().unwrap();
    assert!((300_000..=450_000).contains(&duration), "{duration}");
    let got = read_all(d.as_mut());
    let gv = of_stream(&got, v.index);
    let ga = of_stream(&got, a.index);
    assert_eq!((gv.len(), ga.len()), (8, 14));
    for (i, (g, s)) in gv.iter().zip(&video).enumerate() {
        // Timestamps are shifted so that the first dts is 0, at 40 ms per frame.
        assert_eq!(g.dts, Some(i as i64 * 40));
        assert_eq!(g.pts.unwrap() - g.dts.unwrap(), (s.pts.unwrap() - s.dts.unwrap()) * 40);
        assert_eq!(g.key, s.key);
    }
    for (g, s) in ga.iter().zip(&aac) {
        assert_eq!(g.data, s.data);
    }
    // FLV to a raw H.264 stream gives the original bitstream back.
    let es =
        mux_stream(&reg, "h264", &[v.clone()], &Metadata::new(), &gv.iter().map(|p| (*p).clone()).collect::<Vec<_>>());
    let nals = |d: &[u8]| fffmpeg_core::h26x::annexb_nals(d).into_iter().map(<[u8]>::to_vec).collect::<Vec<_>>();
    assert_eq!(nals(&es), nals(TINY_H264));
    // Seek to the second key frame.
    d.seek(250_000).unwrap();
    let p = loop {
        let p = d.read_packet().unwrap();
        if p.stream_index == v.index {
            break p;
        }
    };
    assert_eq!((p.dts, p.key), (Some(200), true));
    // HEVC travels in enhanced FLV packets.
    let (hs, hv) = es_packets(&reg, "hevc", TINY_HEVC);
    let bytes = mux(&reg, &dir, "h.flv", &Options::new(), &hs, &Metadata::new(), &hv);
    assert!(contains(&bytes, b"hvc1"));
    let mut d = open_bytes(&reg, "flv", bytes).unwrap();
    let st = d.streams()[0].clone();
    assert_eq!((st.params.codec_id, st.params.width, st.params.height), (CodecId::Hevc, 64, 64));
    let got = read_all(d.as_mut());
    assert_eq!(got.len(), 8);
    let es = mux_stream(&reg, "hevc", &[st], &Metadata::new(), &got);
    assert_eq!(nals(&es), nals(TINY_HEVC));
}

// ---------------------------------------------------------------------------------
// Damaged input
// ---------------------------------------------------------------------------------

#[test]
fn damaged_files_never_panic() {
    let reg = util::registry();
    let dir = TempDir::new("damage");
    let mut samples: Vec<(&str, Vec<u8>)> = Vec::new();
    // AVI with two streams and OpenDML structures.
    let streams =
        [video_stream(0, CodecId::Vp8, 64, 48, PixelFormat::Yuv420p, 25), audio_stream(1, CodecId::PcmS16le, 8000, 1)];
    let sent = interleave(vp8_packets(12, 300, 4), pcm_packets(1, 12, 320, 2, 8000));
    let mut opts = Options::new();
    opts.set("max_riff_size", "4096");
    samples.push(("avi", mux(&reg, &dir, "a.avi", &opts, &streams, &Metadata::new(), &sent)));
    // AVI with H.264 (bitstream analysis) and MP3 (re-framing).
    let (mut hs, hv) = es_packets(&reg, "h264", TINY_H264);
    hs.push(audio_stream(1, CodecId::Mp3, 44100, 2));
    let mp3: Vec<Packet> = mp3_frames(8)
        .into_iter()
        .enumerate()
        .map(|(i, f)| packet(1, f, i as i64 * 1152, 1152, Rational::new(1, 44100), true))
        .collect();
    let both = interleave(hv.clone(), mp3);
    samples.push(("avi", mux(&reg, &dir, "b.avi", &Options::new(), &hs, &Metadata::new(), &both)));
    samples.push(("flv", mux(&reg, &dir, "b.flv", &Options::new(), &hs, &Metadata::new(), &both)));
    samples.push((
        "ivf",
        mux(&reg, &dir, "a.ivf", &Options::new(), &streams[..1], &Metadata::new(), &vp8_packets(6, 100, 3)),
    ));
    samples.push(("h264", TINY_H264.to_vec()));
    samples.push(("hevc", TINY_HEVC.to_vec()));
    samples.push(("m4v", TINY_M4V.to_vec()));
    samples.push((
        "srt",
        b"1\n00:00:01,000 --> 00:00:02,000\nHello\n\n2\n00:00:03,000 --> 00:00:04,000\n<i>World</i>\n".to_vec(),
    ));
    samples.push(("webvtt", b"WEBVTT\n\nNOTE x\n\n00:01.000 --> 00:02.000 line:0\nHello\n".to_vec()));
    samples.push((
        "ass",
        b"[Script Info]\nScriptType: v4.00+\n\n[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\nDialogue: 0,0:00:01.00,0:00:02.00,Default,,0,0,0,,Hi\n"
            .to_vec(),
    ));
    for (format, bytes) in &samples {
        // Intact files open.
        let mut d = open_bytes(&reg, format, bytes.clone()).unwrap_or_else(|e| panic!("{format}: {e}"));
        assert!(drain(d.as_mut()) > 0, "{format}");
        // Every kind of truncation.
        let step = (bytes.len() / 400).max(1);
        for len in (0..bytes.len()).step_by(step) {
            if let Ok(mut d) = open_bytes(&reg, format, bytes[..len].to_vec()) {
                drain(d.as_mut());
                let _ = d.seek(100_000);
                drain(d.as_mut());
            }
            if let Ok(mut d) = open_stream(&reg, format, bytes[..len].to_vec()) {
                drain(d.as_mut());
            }
        }
        // Random damage: single bytes, and runs of 0xff (huge sizes and counts).
        let positions = noise(bytes.len() as u64, 600);
        for (n, pair) in positions.chunks_exact(4).enumerate() {
            let mut damaged = bytes.clone();
            let at = (u32::from_le_bytes([pair[0], pair[1], pair[2], 0]) as usize) % damaged.len();
            // Favour the headers, where the structure lives.
            let at = if n % 2 == 0 { at % damaged.len().min(600) } else { at };
            if n % 3 == 0 {
                for b in damaged[at..].iter_mut().take(4) {
                    *b = 0xff;
                }
            } else {
                damaged[at] ^= pair[3] | 1;
            }
            if let Ok(mut d) = open_bytes(&reg, format, damaged) {
                drain(d.as_mut());
                let _ = d.seek(50_000);
                drain(d.as_mut());
            }
        }
    }
}

// ---------------------------------------------------------------------------------
// Interoperability with ffmpeg / ffprobe
// ---------------------------------------------------------------------------------

fn tool(name: &str) -> bool {
    Command::new(name).arg("-version").output().is_ok_and(|o| o.status.success())
}

/// Run ffmpeg quietly; `false` when it fails (e.g. an encoder is not compiled in).
fn ffmpeg(args: &[&str]) -> bool {
    Command::new("ffmpeg").args(["-v", "error", "-nostdin", "-y"]).args(args).output().is_ok_and(|o| o.status.success())
}

/// (stream, size, md5) of every packet, as ffprobe sees the file.
fn ffprobe_packets(path: &str) -> Vec<(usize, usize, String)> {
    let out = Command::new("ffprobe")
        .args(["-v", "error", "-show_packets", "-show_data_hash", "md5", "-of", "compact", path])
        .output()
        .expect("run ffprobe");
    assert!(out.status.success(), "ffprobe failed on {path}: {}", String::from_utf8_lossy(&out.stderr));
    let text = String::from_utf8_lossy(&out.stdout);
    let mut packets = Vec::new();
    for line in text.lines().filter(|l| l.starts_with("packet|")) {
        let field = |name: &str| {
            line.split('|')
                .find_map(|f| f.strip_prefix(name).and_then(|v| v.strip_prefix('=')))
                .unwrap_or("")
                .to_string()
        };
        let hash = field("data_hash").trim_start_matches("MD5:").to_string();
        packets.push((field("stream_index").parse().unwrap(), field("size").parse().unwrap(), hash));
    }
    packets
}

/// Per stream packet hashes of `ffmpeg -c copy -f framemd5`.
fn ffmpeg_copy_hashes(path: &str, extra: &[&str]) -> Vec<Vec<String>> {
    let mut args = vec!["-v", "error", "-nostdin", "-i", path, "-map", "0", "-c", "copy"];
    args.extend_from_slice(extra);
    args.extend_from_slice(&["-f", "framemd5", "-"]);
    let out = Command::new("ffmpeg").args(&args).output().expect("run ffmpeg");
    assert!(out.status.success(), "ffmpeg failed on {path}: {}", String::from_utf8_lossy(&out.stderr));
    let mut streams: Vec<Vec<String>> = Vec::new();
    for line in String::from_utf8_lossy(&out.stdout).lines().filter(|l| !l.starts_with('#')) {
        let cols: Vec<&str> = line.split(',').map(str::trim).collect();
        let s: usize = cols[0].parse().unwrap();
        if streams.len() <= s {
            streams.resize(s + 1, Vec::new());
        }
        streams[s].push(format!("{}:{}", cols[4], cols[5]));
    }
    streams
}

fn our_packets(reg: &Registry, path: &str) -> Vec<(usize, usize, String)> {
    let mut d = util::open_demuxer(reg, path, None, &Options::new()).unwrap_or_else(|e| panic!("{path}: {e}"));
    read_all(d.as_mut()).iter().map(|p| (p.stream_index, p.data.len(), hex(&md5(&p.data)))).collect()
}

fn per_stream(packets: &[(usize, usize, String)]) -> Vec<Vec<(usize, String)>> {
    let mut out: Vec<Vec<(usize, String)>> = Vec::new();
    for (s, size, hash) in packets {
        if out.len() <= *s {
            out.resize(*s + 1, Vec::new());
        }
        out[*s].push((*size, hash.clone()));
    }
    out
}

const VIDEO_SRC: &[&str] = &["-f", "lavfi", "-i", "testsrc=d=1:s=160x120:r=25"];
const AUDIO_SRC: &[&str] = &["-f", "lavfi", "-i", "sine=d=1:f=440:r=44100"];

fn generate(dir: &TempDir, name: &str, codec_args: &[&str]) -> Option<String> {
    let path = dir.file(name);
    let mut args: Vec<&str> = Vec::new();
    args.extend_from_slice(VIDEO_SRC);
    args.extend_from_slice(AUDIO_SRC);
    args.extend_from_slice(codec_args);
    args.push(&path);
    ffmpeg(&args).then_some(path)
}

#[test]
fn ffmpeg_files_demux_like_ffprobe() {
    if !tool("ffmpeg") || !tool("ffprobe") {
        eprintln!("skipped: ffmpeg / ffprobe not found");
        return;
    }
    let reg = util::registry();
    let dir = TempDir::new("interop-demux");
    let cases: &[(&str, &[&str])] = &[
        ("mpeg4_mp2.avi", &["-c:v", "mpeg4", "-bf", "2", "-c:a", "mp2"]),
        ("mjpeg_pcm.avi", &["-c:v", "mjpeg", "-c:a", "pcm_s16le"]),
        ("h264_mp3.avi", &["-c:v", "libx264", "-bf", "2", "-pix_fmt", "yuv420p", "-c:a", "libmp3lame"]),
        ("yuv_ac3.avi", &["-c:v", "rawvideo", "-pix_fmt", "yuv420p", "-c:a", "ac3"]),
        ("flv1_mp3.flv", &["-c:v", "flv1", "-c:a", "libmp3lame", "-ar", "22050"]),
        ("h264_aac.flv", &["-c:v", "libx264", "-bf", "2", "-pix_fmt", "yuv420p", "-c:a", "aac"]),
        ("hevc_aac.flv", &["-c:v", "libx265", "-x265-params", "log-level=error", "-c:a", "aac"]),
        ("flv1_pcm.flv", &["-c:v", "flv1", "-c:a", "pcm_s16le"]),
        ("vp8.ivf", &["-c:v", "libvpx", "-an"]),
        ("vp9.ivf", &["-c:v", "libvpx-vp9", "-an"]),
        ("a.h264", &["-c:v", "libx264", "-bf", "2", "-pix_fmt", "yuv420p", "-an"]),
        ("a.hevc", &["-c:v", "libx265", "-x265-params", "log-level=error", "-an"]),
        ("a.m2v", &["-c:v", "mpeg2video", "-bf", "2", "-an"]),
        ("a.m1v", &["-c:v", "mpeg1video", "-bf", "2", "-an"]),
    ];
    let mut checked = 0;
    for (name, args) in cases {
        let Some(path) = generate(&dir, name, args) else {
            eprintln!("skipped {name}: ffmpeg cannot encode it");
            continue;
        };
        let theirs = per_stream(&ffprobe_packets(&path));
        let ours = per_stream(&our_packets(&reg, &path));
        assert_eq!(ours.len(), theirs.len(), "{name}: stream count");
        for (s, (o, t)) in ours.iter().zip(&theirs).enumerate() {
            assert_eq!(o.len(), t.len(), "{name}: packet count of stream {s}");
            assert_eq!(o, t, "{name}: packets of stream {s}");
        }
        checked += 1;
    }
    assert!(checked >= 4, "only {checked} files could be generated");
}

#[test]
fn ffmpeg_reads_our_files() {
    if !tool("ffmpeg") || !tool("ffprobe") {
        eprintln!("skipped: ffmpeg / ffprobe not found");
        return;
    }
    let reg = util::registry();
    let dir = TempDir::new("interop-mux");
    // (source, codec arguments, our output, bitstream filter ffmpeg needs for the reference)
    let cases: &[(&str, &[&str], &str, &[&str])] = &[
        ("s1.avi", &["-c:v", "mpeg4", "-bf", "2", "-c:a", "mp2"], "o1.avi", &[]),
        ("s2.avi", &["-c:v", "mjpeg", "-c:a", "pcm_s16le"], "o2.avi", &[]),
        ("s3.avi", &["-c:v", "libx264", "-bf", "2", "-pix_fmt", "yuv420p", "-c:a", "libmp3lame"], "o3.avi", &[]),
        (
            "s4.avi",
            &["-c:v", "libx264", "-bf", "2", "-pix_fmt", "yuv420p", "-c:a", "libmp3lame"],
            "o4.flv",
            &["decode"],
        ),
        ("s5.flv", &["-c:v", "libx264", "-bf", "2", "-pix_fmt", "yuv420p", "-c:a", "aac"], "o5.flv", &[]),
        (
            "s6.flv",
            &["-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac"],
            "o6.avi",
            &["-bsf:v", "h264_mp4toannexb"],
        ),
        ("s7.flv", &["-c:v", "flv1", "-c:a", "libmp3lame", "-ar", "22050"], "o7.flv", &[]),
        ("s8.flv", &["-c:v", "libx265", "-x265-params", "log-level=error", "-c:a", "aac"], "o8.flv", &[]),
        ("s9.ivf", &["-c:v", "libvpx", "-an"], "o9.avi", &[]),
        ("s10.ivf", &["-c:v", "libvpx", "-an"], "o10.ivf", &[]),
        ("s11.avi", &["-c:v", "mpeg2video", "-bf", "2", "-an"], "o11.m2v", &[]),
        (
            "s12.flv",
            &["-c:v", "libx264", "-bf", "2", "-pix_fmt", "yuv420p", "-an"],
            "o12.h264",
            &["-bsf:v", "h264_mp4toannexb"],
        ),
    ];
    let mut checked = 0;
    for (source, args, output, bsf) in cases {
        let Some(src) = generate(&dir, source, args) else {
            eprintln!("skipped {source}: ffmpeg cannot encode it");
            continue;
        };
        let out = dir.file(output);
        util::remux(&reg, &src, None, &out, None, &Options::new(), &Options::new())
            .unwrap_or_else(|e| panic!("{source} -> {output}: {e}"));
        // ffmpeg decodes the result without complaints ...
        let decode =
            Command::new("ffmpeg").args(["-v", "error", "-nostdin", "-i", &out, "-f", "null", "-"]).output().unwrap();
        assert!(decode.status.success(), "{output}: ffmpeg failed to decode");
        assert!(decode.stderr.is_empty(), "{output}: {}", String::from_utf8_lossy(&decode.stderr));
        if bsf == &["decode"] {
            // Annex B became length prefixed NAL units: the decoded pictures must agree.
            let pictures = |p: &str| {
                let o = Command::new("ffmpeg")
                    .args(["-v", "error", "-nostdin", "-i", p, "-map", "0:v", "-f", "framemd5", "-"])
                    .output()
                    .unwrap();
                assert!(o.status.success());
                let text = String::from_utf8_lossy(&o.stdout).into_owned();
                let hashes: Vec<String> = text
                    .lines()
                    .filter(|l| !l.starts_with('#'))
                    .map(|l| l.rsplit(',').next().unwrap().trim().to_string())
                    .collect();
                hashes
            };
            assert_eq!(pictures(&out), pictures(&src), "{source} -> {output}");
            assert_eq!(ffmpeg_copy_hashes(&out, &[])[1], ffmpeg_copy_hashes(&src, &[])[1], "{source} -> {output}");
        } else {
            // ... and sees exactly the packets of the source.
            let expect = ffmpeg_copy_hashes(&src, bsf);
            let got = ffmpeg_copy_hashes(&out, &[]);
            assert_eq!(got, expect, "{source} -> {output}");
        }
        checked += 1;
    }
    assert!(checked >= 3, "only {checked} files could be generated");

    // Raw video is stored bottom-up by us and top-down by ffmpeg: compare decoded frames.
    if let Some(src) =
        generate(&dir, "raw.avi", &["-c:v", "rawvideo", "-pix_fmt", "bgr24", "-s", "162x122", "-c:a", "pcm_u8"])
    {
        let out = dir.file("raw_out.avi");
        util::remux(&reg, &src, None, &out, None, &Options::new(), &Options::new()).unwrap();
        let frames = |p: &str| {
            let o = Command::new("ffmpeg")
                .args(["-v", "error", "-nostdin", "-i", p, "-f", "framemd5", "-"])
                .output()
                .unwrap();
            assert!(o.status.success());
            String::from_utf8_lossy(&o.stdout)
                .lines()
                .filter(|l| !l.starts_with('#'))
                .map(str::to_string)
                .collect::<Vec<_>>()
        };
        assert_eq!(frames(&out), frames(&src));
        // Our packets are the tightly packed, top-down frames ffmpeg decodes.
        let decoded: Vec<String> = frames(&src)
            .iter()
            .filter(|l| l.starts_with("0,"))
            .map(|l| l.rsplit(',').next().unwrap().trim().to_string())
            .collect();
        let ours: Vec<String> = our_packets(&reg, &src).into_iter().filter(|p| p.0 == 0).map(|p| p.2).collect();
        assert_eq!(ours, decoded);
    }

    // An OpenDML file of ours, read by ffmpeg through its index.
    if let Some(src) = generate(&dir, "big.avi", &["-c:v", "mjpeg", "-q:v", "2", "-c:a", "pcm_s16le"]) {
        let out = dir.file("odml.avi");
        let mut opts = Options::new();
        opts.set("max_riff_size", "100000");
        util::remux(&reg, &src, None, &out, None, &Options::new(), &opts).unwrap();
        assert!(contains(&std::fs::read(&out).unwrap(), b"AVIX"));
        assert_eq!(ffmpeg_copy_hashes(&out, &[]), ffmpeg_copy_hashes(&src, &[]));
        let frames = Command::new("ffprobe")
            .args(["-v", "error", "-select_streams", "v", "-show_entries", "stream=nb_frames", "-of", "csv=p=0", &out])
            .output()
            .unwrap();
        assert_eq!(String::from_utf8_lossy(&frames.stdout).trim(), "25");
    }
}

#[test]
fn checksum_muxers_match_ffmpeg() {
    if !tool("ffmpeg") {
        eprintln!("skipped: ffmpeg not found");
        return;
    }
    let reg = util::registry();
    let dir = TempDir::new("interop-hash");
    let Some(src) = generate(&dir, "s.avi", &["-c:v", "mjpeg", "-c:a", "pcm_s16le"]) else {
        eprintln!("skipped: ffmpeg cannot encode the sample");
        return;
    };
    for (format, per_frame) in [("framemd5", true), ("framecrc", true), ("md5", false), ("crc", false)] {
        let out = dir.file(&format!("out.{format}"));
        let mut opts = Options::new();
        opts.set("bitexact", "1");
        util::remux(&reg, &src, None, &out, Some(format), &Options::new(), &opts).unwrap();
        let ours = std::fs::read_to_string(&out).unwrap();
        let theirs = Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-nostdin",
                "-i",
                &src,
                "-map",
                "0",
                "-c",
                "copy",
                "-fflags",
                "+bitexact",
                "-f",
                format,
                "-",
            ])
            .output()
            .unwrap();
        assert!(theirs.status.success());
        let theirs = String::from_utf8_lossy(&theirs.stdout).into_owned();
        if per_frame {
            let lines = |t: &str| t.lines().filter(|l| !l.starts_with('#')).map(str::to_string).collect::<Vec<_>>();
            assert_eq!(lines(&ours), lines(&theirs), "{format}");
            assert!(lines(&ours).len() > 25);
        } else {
            assert_eq!(ours, theirs, "{format}");
        }
    }
}

#[test]
fn ffmpeg_reads_our_subtitles() {
    if !tool("ffmpeg") || !tool("ffprobe") {
        eprintln!("skipped: ffmpeg / ffprobe not found");
        return;
    }
    let reg = util::registry();
    let dir = TempDir::new("interop-subs");
    let srt = dir.file("in.srt");
    std::fs::write(
        &srt,
        "1\n00:00:01,000 --> 00:00:02,500\nHello <i>there</i>\n\n2\n00:00:03,000 --> 00:00:04,000\nSecond\nline\n\n3\n00:00:05,000 --> 00:00:06,000\nThird\n",
    )
    .unwrap();
    for name in ["out.srt", "out.vtt", "out.ass"] {
        let out = dir.file(name);
        util::remux(&reg, &srt, None, &out, None, &Options::new(), &Options::new()).unwrap();
        let theirs = ffprobe_packets(&out);
        assert_eq!(theirs.len(), 3, "{name}");
        // And we read what ffprobe reads.
        let ours = our_packets(&reg, &out);
        assert_eq!(per_stream(&ours), per_stream(&theirs), "{name}");
        let times = Command::new("ffprobe")
            .args(["-v", "error", "-show_entries", "packet=pts_time,duration_time", "-of", "csv=p=0", &out])
            .output()
            .unwrap();
        let times = String::from_utf8_lossy(&times.stdout);
        let first = times.lines().next().unwrap_or("");
        assert!(first.starts_with("1.000000,1.500000"), "{name}: {first}");
    }
}

/// Pictures of several sizes (one larger than some packets) and audio, with B pictures.
fn write_asf(create: fffmpeg_core::registry::CreateMuxerFn, size: &str, seekable: bool) -> (Vec<u8>, Vec<Packet>) {
    let mut opts = Options::new();
    opts.set("packet_size", size);
    let dir = TempDir::new("asf");
    let path = dir.file("a.asf");
    let shared = SharedBuf::default();
    let out = match seekable {
        true => fffmpeg_core::Output::create(&path).unwrap(),
        false => shared.output(),
    };
    let mut m = create(out, &opts).unwrap();
    let ms = Rational::new(1, 1000);
    let mut video = CodecParameters::video(CodecId::Mjpeg, 64, 48, PixelFormat::Yuv420p);
    video.bit_rate = 100_000;
    let mut audio = CodecParameters::audio(CodecId::PcmS16le, 8000, 1, SampleFormat::S16);
    audio.bit_rate = 128_000;
    let streams = [Stream::new(0, video, ms), Stream::new(1, audio, ms)];
    let mut tags = Metadata::new();
    tags.set("title", "Şu");
    m.write_header(&streams, &tags).unwrap();
    let mut all = Vec::new();
    for n in 0..60i64 {
        let len = [1, 700, 9000, 3174, 40, 3171, 6348][n as usize % 7];
        all.push(packet(0, noise(n as u64 + 1, len), n * 40, 40, ms, n % 5 == 0));
        all.push(packet(1, noise(n as u64 + 99, 640), n * 40, 40, ms, true));
    }
    for p in &all {
        m.write_packet(p).unwrap();
    }
    m.write_trailer().unwrap();
    drop(m);
    (if seekable { std::fs::read(&path).unwrap() } else { shared.take() }, all)
}

/// The payloads of the packets put together again: stream, key, time, data.
fn read_asf(packets: &[u8], size: usize) -> Vec<(u8, bool, u32, Vec<u8>)> {
    let le = |b: &[u8]| b.iter().rev().fold(0usize, |v, &b| v << 8 | usize::from(b));
    let mut objects: Vec<(u8, bool, u32, Vec<u8>)> = Vec::new();
    let mut open = [usize::MAX; 128];
    assert_eq!(packets.len() % size, 0);
    for p in packets.chunks(size) {
        assert_eq!((&p[..3], p[4]), (&[0x82, 0, 0][..], 0x5d));
        let several = p[3] & 1 != 0;
        let field = usize::from(p[3] >> 3 & 3);
        let padding = le(&p[5..5 + field]);
        let mut at = 5 + field + 6;
        let count = if several { p[at] & 63 } else { 1 };
        at += usize::from(several);
        for _ in 0..count {
            let (stream, key) = (p[at] & 127, p[at] & 128 != 0);
            let (offset, total, time) = (le(&p[at + 2..at + 6]), le(&p[at + 7..at + 11]), le(&p[at + 11..at + 15]));
            assert_eq!(p[at + 6], 8);
            at += 15;
            let len = if several { le(&p[at..at + 2]) } else { size - at - padding };
            at += if several { 2 } else { 0 };
            if offset == 0 {
                open[usize::from(stream)] = objects.len();
                objects.push((stream, key, time as u32, Vec::new()));
            }
            let o = &mut objects[open[usize::from(stream)]];
            assert_eq!(o.3.len(), offset);
            o.3.extend_from_slice(&p[at..at + len]);
            assert!(o.3.len() <= total);
            at += len;
        }
        assert_eq!(at + padding, size);
    }
    objects
}

#[test]
fn asf_is_read_as_it_was_written() {
    for size in ["100", "700", "3200", "65536"] {
        for seekable in [true, false] {
            let (file, all) = write_asf(crate::asf::create, size, seekable);
            use crate::asfdemux::{open, probe};
            let opts = Options::new();
            assert!(probe(&fffmpeg_core::ProbeData { buf: &file, filename: "x" }) > 0);
            let mut d = open(Input::from_memory(file.clone(), "a.asf"), &opts).unwrap();
            assert_eq!(d.metadata().get("title"), Some("Şu"));
            let codecs: Vec<_> = d.streams().iter().map(|s| s.params.codec_id).collect();
            assert_eq!(codecs, [CodecId::Mjpeg, CodecId::PcmS16le]);
            assert_eq!(d.streams()[0].params.frame_rate, Rational::new(25, 1));
            assert_eq!(d.duration(), seekable.then_some(2_400_000));
            let read = |d: &mut dyn fffmpeg_core::Demuxer| -> Vec<Packet> {
                std::iter::from_fn(|| d.read_packet().ok()).collect()
            };
            let mut got = read(d.as_mut());
            // (the order is that of the ends of the packets)
            got.sort_by_key(|p| (p.pts, p.stream_index));
            assert_eq!(got.len(), all.len());
            for (g, p) in got.iter().zip(&all) {
                assert_eq!((g.stream_index, g.pts, g.dts, g.duration), (p.stream_index, p.pts, p.dts, 40));
                assert!(g.data == p.data && g.key == p.key);
            }
            // every fifth picture is a key picture, 200 ms apart
            for (at, key) in [(0, 0), (1_000_000, 1000), (1_190_000, 1000), (2_399_000, 2200), (9_000_000, 2200)] {
                d.seek(at).unwrap();
                let first = read(d.as_mut()).into_iter().find(|p| p.stream_index == 0).unwrap();
                assert_eq!((first.pts, first.key), (Some(key), true), "{at}");
            }
            // damage and cuts are no reason to stop working
            for i in (0..file.len()).step_by(file.len() / 97 + 1) {
                let mut bad = file.clone();
                bad[i] ^= 0xff;
                for f in [bad, file[..i].to_vec()] {
                    if let Ok(mut d) = open(Input::from_memory(f, "a.asf"), &opts) {
                        read(d.as_mut());
                        let _ = d.seek(1_000_000);
                        read(d.as_mut());
                    }
                }
            }
        }
    }
}

#[test]
fn asf_packets_hold_what_was_written() {
    use crate::asf;
    let same = |packets: &[u8], size: usize, all: &[Packet]| {
        let objects = read_asf(packets, size);
        assert_eq!(objects.len(), all.len());
        for (o, p) in objects.iter().zip(all) {
            assert_eq!((usize::from(o.0) - 1, i64::from(o.2) - 3100), (p.stream_index, p.pts.unwrap()));
            assert!(o.1 == (p.key && p.stream_index == 0) && o.3 == p.data);
        }
    };
    let size_of = |b: &[u8]| u64::from_le_bytes(b[16..24].try_into().unwrap()) as usize;
    for size in [100, 700, 3200, 65536] {
        let (file, all) = write_asf(asf::create, &size.to_string(), true);
        let header = size_of(&file);
        assert_eq!(size_of(&file[30..]), 104);
        assert_eq!(u64::from_le_bytes(file[70..78].try_into().unwrap()), file.len() as u64);
        let data = size_of(&file[header..]);
        same(&file[header + 50..header + data], size, &all);
        assert_eq!(header + data + size_of(&file[header + data..]), file.len(), "the index is the last one");
        // to a pipe the sizes are not known
        let (piped, _) = write_asf(asf::create, &size.to_string(), false);
        assert_eq!(size_of(&piped[header..]), 50);
        assert_eq!(piped[header + 50..], file[header + 50..header + data]);
    }
    let (framed, all) = write_asf(asf::create_stream, "3200", false);
    let (mut at, mut packets, mut kinds) = (0, Vec::new(), Vec::new());
    while at < framed.len() {
        let len = usize::from(u16::from_le_bytes([framed[at + 2], framed[at + 3]])) + 4;
        assert_eq!((framed[at], framed[at + 4]), (b'$', kinds.len() as u8));
        kinds.push(framed[at + 1]);
        if framed[at + 1] == b'D' {
            packets.extend_from_slice(&framed[at + 12..at + len]);
        }
        at += len;
    }
    assert!(kinds[0] == b'H' && kinds.last() == Some(&b'E'));
    same(&packets, 3200, &all);
}

#[test]
fn ffprobe_sees_the_same_in_our_asf() {
    if !tool("ffmpeg") || !tool("ffprobe") {
        eprintln!("skipped: ffmpeg / ffprobe not found");
        return;
    }
    let reg = util::registry();
    let dir = TempDir::new("interop-asf");
    let Some(src) = generate(&dir, "s.avi", &["-c:v", "mjpeg", "-c:a", "pcm_s16le"]) else {
        eprintln!("skipped: ffmpeg cannot encode the sample");
        return;
    };
    let (ours, theirs) = (dir.file("ours.asf"), dir.file("theirs.asf"));
    util::remux(&reg, &src, None, &ours, None, &Options::new(), &Options::new()).unwrap();
    let copy = ["-v", "error", "-nostdin", "-i", &src, "-map", "0", "-c", "copy", &theirs];
    assert!(Command::new("ffmpeg").args(copy).status().unwrap().success());
    let look = |file: &str| {
        let entries = "packet=stream_index,pts,dts,size,flags:stream=codec_name,width,height,sample_rate,channels";
        let out = Command::new("ffprobe")
            .args(["-v", "error", "-show_entries", entries, "-of", "csv", file])
            .output()
            .unwrap();
        // (sorted: which of two packets with the same time comes first is up to the one who copies)
        let mut lines: Vec<String> = String::from_utf8_lossy(&out.stdout).lines().map(str::to_string).collect();
        lines.sort();
        lines
    };
    let (ours, theirs) = (look(&ours), look(&theirs));
    assert!(ours.len() > 25);
    assert_eq!(ours, theirs);
}
