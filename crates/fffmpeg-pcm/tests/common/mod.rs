//! Shared helpers for the integration tests.
#![allow(dead_code)]
use fffmpeg_core::sample::interleave;
use fffmpeg_core::{
    AudioData, AudioFrame, CodecId, CodecParameters, Demuxer, EncoderConfig, Error, Frame, Input, Metadata, Options,
    Output, Packet, ProbeData, Rational, Registry, SampleFormat, Stream,
};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};

pub fn registry() -> Registry {
    let mut reg = Registry::new();
    fffmpeg_pcm::register(&mut reg);
    reg
}

fn tool(name: &str) -> Option<PathBuf> {
    for dir in ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"] {
        let p = Path::new(dir).join(name);
        if p.exists() {
            return Some(p);
        }
    }
    let out = Command::new("which").arg(name).output().ok()?;
    let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (out.status.success() && !s.is_empty()).then(|| PathBuf::from(s))
}

pub fn ffmpeg_path() -> Option<PathBuf> {
    tool("ffmpeg")
}
pub fn ffprobe_path() -> Option<PathBuf> {
    tool("ffprobe")
}

/// Run ffmpeg; panics with its stderr on failure. Returns stdout.
pub fn ffmpeg(args: &[&str]) -> Vec<u8> {
    try_ffmpeg(args).unwrap_or_else(|e| panic!("ffmpeg {args:?} failed:\n{e}"))
}

pub fn try_ffmpeg(args: &[&str]) -> Result<Vec<u8>, String> {
    let out = Command::new(ffmpeg_path().expect("ffmpeg"))
        .args(["-hide_banner", "-loglevel", "error", "-nostdin", "-y"])
        .args(args)
        .stdin(Stdio::null())
        .output()
        .expect("spawn ffmpeg");
    if out.status.success() {
        Ok(out.stdout)
    } else {
        Err(String::from_utf8_lossy(&out.stderr).into_owned())
    }
}

/// `ffprobe -show_entries <entries>` as `key=value` lines.
pub fn ffprobe(path: &str, entries: &str) -> String {
    let out = Command::new(ffprobe_path().expect("ffprobe"))
        .args(["-v", "error", "-show_entries", entries, "-of", "default=noprint_wrappers=1", path])
        .output()
        .expect("spawn ffprobe");
    assert!(out.status.success(), "ffprobe {path}: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// A unique temporary directory that is removed on drop.
pub struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new(tag: &str) -> TempDir {
        static N: AtomicU32 = AtomicU32::new(0);
        let dir = std::env::temp_dir().join(format!(
            "fffmpeg-pcm-{tag}-{}-{}",
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        TempDir(dir)
    }
    pub fn path(&self, name: &str) -> String {
        self.0.join(name).to_string_lossy().into_owned()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

pub struct Rng(pub u32);
impl Rng {
    pub fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
}

/// Deterministic full-scale noise in `fmt`. `mask` clears low bits of S32 samples (24-bit audio).
pub fn noise(fmt: SampleFormat, ch: usize, n: usize, s32_mask: i32) -> AudioData {
    let mut r = Rng(0x9E37_79B9);
    let mut plane = |f: &mut dyn FnMut(u32)| {
        for _ in 0..n {
            f(r.next())
        }
    };
    match fmt {
        SampleFormat::U8 => AudioData::U8(
            (0..ch)
                .map(|_| {
                    let mut v = Vec::new();
                    plane(&mut |x| v.push(x as u8));
                    v
                })
                .collect(),
        ),
        SampleFormat::S16 => AudioData::S16(
            (0..ch)
                .map(|_| {
                    let mut v = Vec::new();
                    plane(&mut |x| v.push(x as i16));
                    v
                })
                .collect(),
        ),
        SampleFormat::S32 => AudioData::S32(
            (0..ch)
                .map(|_| {
                    let mut v = Vec::new();
                    plane(&mut |x| v.push(x as i32 & s32_mask));
                    v
                })
                .collect(),
        ),
        SampleFormat::F32 => AudioData::F32(
            (0..ch)
                .map(|_| {
                    let mut v = Vec::new();
                    plane(&mut |x| v.push(x as i32 as f32 / 2147483648.0));
                    v
                })
                .collect(),
        ),
        SampleFormat::F64 => AudioData::F64(
            (0..ch)
                .map(|_| {
                    let mut v = Vec::new();
                    plane(&mut |x| v.push(x as i32 as f64 / 2147483648.0 + 1e-12));
                    v
                })
                .collect(),
        ),
    }
}

/// A smooth multi-tone signal (suits ADPCM).
pub fn tone(ch: usize, n: usize, rate: u32) -> AudioData {
    AudioData::S16(
        (0..ch)
            .map(|c| {
                (0..n)
                    .map(|i| {
                        let t = i as f64 / rate as f64;
                        let tau = std::f64::consts::TAU;
                        ((t * 330.0 * (c + 1) as f64 * tau).sin() * 11000.0
                            + (t * 1250.0 * tau).sin() * 5000.0
                            + (t * 61.0 * tau).sin() * 7000.0) as i16
                    })
                    .collect()
            })
            .collect(),
    )
}

/// The raw ffmpeg format name / native-endian bytes of planar data in its own sample format.
pub fn native_format(fmt: SampleFormat) -> &'static str {
    match fmt {
        SampleFormat::U8 => "u8",
        SampleFormat::S16 => "s16le",
        SampleFormat::S32 => "s32le",
        SampleFormat::F32 => "f32le",
        SampleFormat::F64 => "f64le",
    }
}

pub fn native_bytes(data: &AudioData) -> Vec<u8> {
    match data {
        AudioData::U8(p) => interleave(p),
        AudioData::S16(p) => interleave(p).iter().flat_map(|s| s.to_le_bytes()).collect(),
        AudioData::S32(p) => interleave(p).iter().flat_map(|s| s.to_le_bytes()).collect(),
        AudioData::F32(p) => interleave(p).iter().flat_map(|s| s.to_le_bytes()).collect(),
        AudioData::F64(p) => interleave(p).iter().flat_map(|s| s.to_le_bytes()).collect(),
    }
}

pub struct Decoded {
    pub data: AudioData,
    pub stream: Stream,
    pub metadata: Metadata,
    pub packets: usize,
    pub format: String,
}

/// Probe + demux + decode a whole input with this crate.
pub fn read_input(reg: &Registry, mut input: Input, format: Option<&str>, opts: &Options) -> Decoded {
    let desc = match format {
        Some(f) => reg.demuxer_by_name(f).unwrap_or_else(|| panic!("no demuxer {f}")),
        None => {
            let name = input.name().to_string();
            let buf = input.peek(4096).unwrap().to_vec();
            let (d, score) = reg.probe(&ProbeData { buf: &buf, filename: &name }).expect("probe failed");
            assert!(score >= 99, "weak probe score {score} for {name}");
            d
        }
    };
    let mut demux = (desc.demuxer.unwrap())(input, opts).unwrap_or_else(|e| panic!("open {}: {e}", desc.name));
    let (data, packets) = decode_all(reg, demux.as_mut());
    Decoded {
        data,
        stream: demux.streams()[0].clone(),
        metadata: demux.metadata().clone(),
        packets,
        format: desc.name.to_string(),
    }
}

pub fn read_file(reg: &Registry, path: &str, format: Option<&str>, opts: &Options) -> Decoded {
    read_input(reg, Input::open(path).unwrap(), format, opts)
}

/// Decode everything the demuxer still has, checking timestamps on the way.
pub fn decode_all(reg: &Registry, demux: &mut dyn Demuxer) -> (AudioData, usize) {
    let st = demux.streams()[0].clone();
    let mut dec = reg.make_decoder(&st.params, &Options::new()).unwrap();
    let mut out: Option<AudioData> = None;
    let mut packets = 0;
    let push = |f: Frame, out: &mut Option<AudioData>| {
        let a = f.into_audio().unwrap();
        assert_eq!(a.sample_rate, st.params.sample_rate);
        match out {
            Some(o) => o.append(&a.data).unwrap(),
            None => *out = Some(a.data),
        }
    };
    loop {
        match demux.read_packet() {
            Ok(p) => {
                assert_eq!(p.time_base, st.time_base);
                assert!(p.key && !p.data.is_empty());
                packets += 1;
                dec.send_packet(&p).unwrap();
                loop {
                    match dec.receive_frame() {
                        Ok(f) => push(f, &mut out),
                        Err(Error::Again) => break,
                        Err(e) => panic!("decode: {e}"),
                    }
                }
            }
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet: {e}"),
        }
    }
    dec.flush().unwrap();
    loop {
        match dec.receive_frame() {
            Ok(f) => push(f, &mut out),
            Err(Error::Eof) => break,
            Err(e) => panic!("drain: {e}"),
        }
    }
    let fmt = st.params.sample_fmt.unwrap_or(SampleFormat::S16);
    (out.unwrap_or_else(|| AudioData::new(fmt, st.params.channels as usize, 0)), packets)
}

/// Encode `data` with `codec` and return `(stream, packets)`. Frames of `frame_len` samples.
pub fn encode(
    reg: &Registry,
    codec: CodecId,
    data: &AudioData,
    rate: u32,
    frame_len: usize,
    enc_opts: &Options,
) -> (Stream, Vec<Packet>) {
    let desc = reg.encoder(codec).unwrap_or_else(|| panic!("no encoder {codec}"));
    assert!(desc.sample_fmts.contains(&data.format()), "{codec} does not list {:?}", data.format());
    let tb = Rational::new(1, rate as i64);
    let mut cfg = EncoderConfig::new(CodecParameters::audio(codec, rate, data.channels() as u16, data.format()), tb);
    cfg.options = enc_opts.clone();
    let mut enc = (desc.encoder.unwrap())(&cfg).unwrap();
    let mut pkts = Vec::new();
    let n = data.samples();
    let mut at = 0;
    while at < n {
        let len = frame_len.min(n - at);
        let mut f = AudioFrame::new(data.slice(at, len), rate);
        f.pts = Some(at as i64);
        enc.send_frame(&Frame::Audio(f)).unwrap();
        loop {
            match enc.receive_packet() {
                Ok(p) => pkts.push(p),
                Err(Error::Again) => break,
                Err(e) => panic!("encode: {e}"),
            }
        }
        at += len;
    }
    enc.flush().unwrap();
    loop {
        match enc.receive_packet() {
            Ok(p) => pkts.push(p),
            Err(Error::Eof) => break,
            Err(e) => panic!("encode drain: {e}"),
        }
    }
    let total: i64 = pkts.iter().map(|p| p.duration).sum();
    assert_eq!(total, n as i64, "{codec}: packet durations must add up");
    let mut st = Stream::new(0, enc.params().clone(), tb);
    st.duration = Some(n as i64);
    (st, pkts)
}

/// Mux packets with this crate into `out`.
pub fn mux(reg: &Registry, format: &str, out: Output, st: &Stream, pkts: &[Packet], meta: &Metadata, opts: &Options) {
    let desc = reg.muxer_by_name(format).unwrap_or_else(|| panic!("no muxer {format}"));
    assert!(desc.supports_codec(st.params.codec_id), "{format} does not list {}", st.params.codec_id);
    let mut m = (desc.muxer.unwrap())(out, opts).unwrap();
    m.write_header(std::slice::from_ref(st), meta).unwrap_or_else(|e| panic!("{format} header: {e}"));
    for p in pkts {
        m.write_packet(p).unwrap();
    }
    m.write_trailer().unwrap();
}

pub fn write_file(
    reg: &Registry,
    format: &str,
    path: &str,
    codec: CodecId,
    data: &AudioData,
    rate: u32,
    meta: &Metadata,
) -> Stream {
    let (st, pkts) = encode(reg, codec, data, rate, 1000, &Options::new());
    mux(reg, format, Output::create(path).unwrap(), &st, &pkts, meta, &Options::new());
    st
}

/// A `Write` sink that can be read back after the muxer is done (non-seekable output).
#[derive(Clone, Default)]
pub struct SharedSink(pub std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

impl std::io::Write for SharedSink {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
