//! Test-only helpers: ffmpeg/ffprobe oracles, a temp dir, and minimal elementary
//! stream "containers" (Annex B access unit splitter, ADTS writer / parser).
#![allow(dead_code)]
use fffmpeg_core::{CodecParameters, Decoder, Encoder, Error, Frame, Packet, Rational, Registry, VideoFrame};
use fffmpeg_videotoolbox::bitstream::Nal;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};

pub fn have(bin: &str) -> bool {
    Command::new("which").arg(bin).output().map(|o| o.status.success()).unwrap_or(false)
}

/// True when the ffmpeg / ffprobe oracles are installed (tests skip otherwise).
pub fn have_ffmpeg() -> bool {
    let ok = have("ffmpeg") && have("ffprobe");
    if !ok {
        eprintln!("skipping: ffmpeg/ffprobe not found");
    }
    ok
}

pub fn registry() -> Registry {
    let mut reg = Registry::new();
    fffmpeg_videotoolbox::register(&mut reg);
    reg
}

pub struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new(tag: &str) -> TempDir {
        static N: AtomicU32 = AtomicU32::new(0);
        let p = std::env::temp_dir().join(format!(
            "fffmpeg-vt-{}-{}-{}",
            tag,
            std::process::id(),
            N.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }
    pub fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
    pub fn s(&self, name: &str) -> String {
        self.path(name).to_string_lossy().into_owned()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Run ffmpeg with `-y -v error`; panics with stderr on failure. Returns stderr.
pub fn ffmpeg(args: &[&str]) -> String {
    let out =
        Command::new("ffmpeg").args(["-y", "-hide_banner", "-nostdin", "-v", "error"]).args(args).output().unwrap();
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "ffmpeg {args:?} failed:\n{err}");
    err
}

/// Run ffmpeg at info level and return stderr (for filters that log statistics).
pub fn ffmpeg_info(args: &[&str]) -> String {
    let out = Command::new("ffmpeg").args(["-y", "-hide_banner", "-nostdin"]).args(args).output().unwrap();
    let err = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(out.status.success(), "ffmpeg {args:?} failed:\n{err}");
    err
}

pub fn ffprobe(args: &[&str]) -> String {
    let out = Command::new("ffprobe").args(["-v", "error"]).args(args).output().unwrap();
    assert!(out.status.success(), "ffprobe {args:?} failed:\n{}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// (pts, dts, key) of every video packet in file order.
pub fn probe_packets(path: &str) -> Vec<(i64, i64, bool)> {
    ffprobe(&["-select_streams", "v:0", "-show_entries", "packet=pts,dts,flags", "-of", "csv=p=0", path])
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| {
            let f: Vec<&str> = l.split(',').collect();
            (f[0].parse().unwrap(), f[1].parse().unwrap_or(0), f.get(2).is_some_and(|s| s.contains('K')))
        })
        .collect()
}

/// Number of frames ffmpeg decodes from a file.
pub fn count_frames(path: &str) -> usize {
    ffprobe(&[
        "-count_frames",
        "-select_streams",
        "0",
        "-show_entries",
        "stream=nb_read_frames",
        "-of",
        "csv=p=0",
        path,
    ])
    .trim()
    .trim_end_matches(',')
    .parse()
    .unwrap()
}

/// Positions of NAL units (payload ranges, start codes excluded) in an Annex B buffer.
fn nal_ranges(data: &[u8]) -> Vec<(usize, usize, usize)> {
    // (start code position, payload start, payload end)
    let mut out: Vec<(usize, usize, usize)> = Vec::new();
    let mut i = 0;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            let sc = if i > 0 && data[i - 1] == 0 { i - 1 } else { i };
            if let Some(last) = out.last_mut() {
                last.2 = sc;
            }
            out.push((sc, i + 3, data.len()));
            i += 3;
        } else {
            i += 1;
        }
    }
    out
}

/// Split an Annex B elementary stream into access units (one coded picture each).
pub fn split_access_units(data: &[u8], codec: Nal) -> Vec<Vec<u8>> {
    let mut aus = Vec::new();
    let mut start = None;
    let mut has_vcl = false;
    for (sc, ps, pe) in nal_ranges(data) {
        let nal = &data[ps..pe];
        if nal.is_empty() {
            continue;
        }
        let t = codec.unit_type(nal);
        let vcl = codec.is_vcl(t);
        let boundary = match codec {
            Nal::H264 => match t {
                9 => true,
                6..=8 | 14..=18 => has_vcl,
                1..=5 => has_vcl && nal.len() > 1 && nal[1] & 0x80 != 0,
                _ => false,
            },
            Nal::Hevc => match t {
                35 => true,
                32..=34 | 39 | 41..=44 | 48..=55 => has_vcl,
                0..=31 => has_vcl && nal.len() > 2 && nal[2] & 0x80 != 0,
                _ => false,
            },
        };
        if boundary {
            if let Some(s) = start {
                if sc > s {
                    aus.push(data[s..sc].to_vec());
                }
            }
            start = Some(sc);
            has_vcl = false;
        }
        if start.is_none() {
            start = Some(sc);
        }
        has_vcl |= vcl;
    }
    if let Some(s) = start {
        if s < data.len() {
            aus.push(data[s..].to_vec());
        }
    }
    aus
}

/// Feed packets through a decoder following the trait protocol; returns all frames.
pub fn decode_all(dec: &mut dyn Decoder, packets: &[Packet]) -> Vec<Frame> {
    let mut frames = Vec::new();
    let drain = |dec: &mut dyn Decoder, frames: &mut Vec<Frame>| loop {
        match dec.receive_frame() {
            Ok(f) => frames.push(f),
            Err(Error::Again) | Err(Error::Eof) => break,
            Err(e) => panic!("decode error: {e}"),
        }
    };
    for p in packets {
        dec.send_packet(p).unwrap();
        drain(dec, &mut frames);
    }
    dec.flush().unwrap();
    loop {
        match dec.receive_frame() {
            Ok(f) => frames.push(f),
            Err(Error::Eof) => break,
            Err(e) => panic!("decode error while draining: {e}"),
        }
    }
    frames
}

/// Feed frames through an encoder following the trait protocol; returns all packets.
pub fn encode_all(enc: &mut dyn Encoder, frames: impl Iterator<Item = Frame>) -> Vec<Packet> {
    let mut packets = Vec::new();
    for f in frames {
        enc.send_frame(&f).unwrap();
        loop {
            match enc.receive_packet() {
                Ok(p) => packets.push(p),
                Err(Error::Again) => break,
                Err(e) => panic!("encode error: {e}"),
            }
        }
    }
    enc.flush().unwrap();
    loop {
        match enc.receive_packet() {
            Ok(p) => packets.push(p),
            Err(Error::Eof) => break,
            Err(e) => panic!("encode error while draining: {e}"),
        }
    }
    packets
}

/// Read a rawvideo file into frames with pts 0, 1, 2 ... in `tb`.
pub fn read_raw_frames(
    path: &Path,
    fmt: fffmpeg_core::PixelFormat,
    w: usize,
    h: usize,
    tb: Rational,
) -> Vec<VideoFrame> {
    let data = std::fs::read(path).unwrap();
    let size = fmt.image_size(w, h);
    data.chunks_exact(size)
        .enumerate()
        .map(|(i, c)| {
            let mut f = VideoFrame::from_packed_bytes(fmt, w, h, c).unwrap();
            f.pts = Some(i as i64);
            f.time_base = tb;
            f.duration = 1;
            f
        })
        .collect()
}

/// Packets for an elementary stream: access units in decode order with the timestamps
/// ffprobe reports for the same stream in a real container.
pub fn es_packets(es: &[u8], codec: Nal, times: &[(i64, i64, bool)], tb: Rational) -> Vec<Packet> {
    let aus = split_access_units(es, codec);
    assert_eq!(aus.len(), times.len(), "access unit count must match the container's packet count");
    aus.into_iter()
        .zip(times)
        .map(|(au, &(pts, dts, key))| {
            let mut p = Packet::new(0, au);
            p.pts = Some(pts);
            p.dts = Some(dts);
            p.time_base = tb;
            p.duration = 1;
            p.key = key;
            p
        })
        .collect()
}

pub fn video_params(id: fffmpeg_core::CodecId, w: usize, h: usize) -> CodecParameters {
    let mut p = CodecParameters::new(id);
    p.width = w;
    p.height = h;
    p
}

/// 7-byte ADTS header for a raw AAC-LC frame.
pub fn adts_header(sample_rate: u32, channels: u8, payload: usize) -> [u8; 7] {
    let idx = fffmpeg_core::h26x::AAC_SAMPLE_RATES.iter().position(|&r| r == sample_rate).unwrap() as u8;
    let len = payload + 7;
    let cfg = if channels == 8 { 7 } else { channels };
    [
        0xff,
        0xf1,
        (1 << 6) | (idx << 2) | (cfg >> 2),
        ((cfg & 3) << 6) | ((len >> 11) & 3) as u8,
        ((len >> 3) & 0xff) as u8,
        (((len & 7) << 5) as u8) | 0x1f,
        0xfc,
    ]
}

/// Split an ADTS stream into raw AAC frames.
pub fn parse_adts(data: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut i = 0;
    while i + 7 <= data.len() {
        assert!(data[i] == 0xff && data[i + 1] & 0xf0 == 0xf0, "lost ADTS sync at {i}");
        let hdr = if data[i + 1] & 1 == 1 { 7 } else { 9 };
        let len = (((data[i + 3] & 3) as usize) << 11) | ((data[i + 4] as usize) << 3) | ((data[i + 5] as usize) >> 5);
        assert!(len >= hdr && i + len <= data.len());
        out.push(data[i + hdr..i + len].to_vec());
        i += len;
    }
    out
}

/// PSNR (dB) over all planes of two equally sized frame sequences given as packed bytes.
/// `wide`: samples are 16-bit little endian with `depth` significant bits.
pub fn psnr_bytes(a: &[u8], b: &[u8], depth: u32) -> f64 {
    assert_eq!(a.len(), b.len(), "PSNR inputs differ in size");
    let mut sse = 0f64;
    let n;
    if depth > 8 {
        n = a.len() / 2;
        for (x, y) in a.chunks_exact(2).zip(b.chunks_exact(2)) {
            let d = u16::from_le_bytes([x[0], x[1]]) as f64 - u16::from_le_bytes([y[0], y[1]]) as f64;
            sse += d * d;
        }
    } else {
        n = a.len();
        let mut acc = 0u64;
        for (x, y) in a.iter().zip(b) {
            let d = *x as i64 - *y as i64;
            acc += (d * d) as u64;
        }
        sse = acc as f64;
    }
    if sse == 0.0 {
        return 100.0;
    }
    let max = ((1u32 << depth) - 1) as f64;
    10.0 * (max * max * n as f64 / sse).log10()
}

pub fn frames_to_bytes(frames: &[Frame]) -> Vec<u8> {
    let mut out = Vec::new();
    for f in frames {
        match f {
            Frame::Video(v) => v.write_packed(&mut out),
            _ => panic!("expected video"),
        }
    }
    out
}

/// Assert that frames come out in strictly increasing pts order.
pub fn assert_presentation_order(frames: &[Frame]) {
    let mut last = i64::MIN;
    for f in frames {
        let pts = f.pts().expect("frame without pts");
        assert!(pts > last, "frames out of presentation order: {pts} after {last}");
        last = pts;
    }
}

/// Index of the first differing frame between two packed sequences.
pub fn first_mismatch(a: &[u8], b: &[u8], frame_size: usize) -> Option<usize> {
    if a == b {
        return None;
    }
    let n = a.len().min(b.len()) / frame_size;
    for i in 0..n {
        if a[i * frame_size..(i + 1) * frame_size] != b[i * frame_size..(i + 1) * frame_size] {
            return Some(i);
        }
    }
    Some(n)
}

/// Parse an IVF file into (pts, frame) pairs.
pub fn parse_ivf(data: &[u8]) -> Vec<(i64, Vec<u8>)> {
    assert_eq!(&data[..4], b"DKIF");
    let hdr = u16::from_le_bytes([data[6], data[7]]) as usize;
    let mut i = hdr;
    let mut out = Vec::new();
    while i + 12 <= data.len() {
        let size = u32::from_le_bytes(data[i..i + 4].try_into().unwrap()) as usize;
        let pts = u64::from_le_bytes(data[i + 4..i + 12].try_into().unwrap()) as i64;
        out.push((pts, data[i + 12..i + 12 + size].to_vec()));
        i += 12 + size;
    }
    out
}

/// Codec extradata of the first stream, parsed from ffprobe's hex dump.
pub fn probe_extradata(path: &str) -> Vec<u8> {
    let text = ffprobe(&[
        "-select_streams",
        "0",
        "-show_entries",
        "stream=extradata",
        "-show_data",
        "-of",
        "default=nw=1",
        path,
    ]);
    let mut out = Vec::new();
    for line in text.lines() {
        // "00000000: 0000 0024 616c 6163 ...  ascii"
        let Some((off, rest)) = line.split_once(": ") else { continue };
        if off.len() != 8 || !off.bytes().all(|b| b.is_ascii_hexdigit()) {
            continue;
        }
        let hex: String = rest.chars().take(40).filter(|c| !c.is_whitespace()).collect();
        for i in (0..hex.len() / 2 * 2).step_by(2) {
            out.push(u8::from_str_radix(&hex[i..i + 2], 16).unwrap());
        }
    }
    out
}

/// Packets of the first stream of a container: payload bytes come from a `-c copy -f data`
/// dump, boundaries and timestamps from ffprobe.
pub fn container_packets(t: &TempDir, path: &str, tb: Rational) -> Vec<Packet> {
    let dump = t.s("packets.bin");
    ffmpeg(&["-i", path, "-map", "0:0", "-c", "copy", "-f", "data", &dump]);
    let data = std::fs::read(&dump).unwrap();
    let mut out = Vec::new();
    let mut off = 0usize;
    for line in
        ffprobe(&["-select_streams", "0", "-show_entries", "packet=pts,duration,size", "-of", "csv=p=0", path]).lines()
    {
        let f: Vec<&str> = line.split(',').collect();
        if f.len() < 3 {
            continue;
        }
        let size: usize = f[2].parse().unwrap();
        let mut p = Packet::new(0, data[off..off + size].to_vec());
        off += size;
        p.pts = f[0].parse().ok();
        p.dts = p.pts;
        p.duration = f[1].parse().unwrap_or(0);
        p.time_base = tb;
        p.key = true;
        out.push(p);
    }
    assert_eq!(off, data.len(), "packet sizes must cover the dump");
    out
}

/// Read interleaved little-endian f32 PCM into planar channels.
pub fn read_f32le(path: &str, channels: usize) -> Vec<Vec<f32>> {
    let data = std::fs::read(path).unwrap();
    let mut out = vec![Vec::with_capacity(data.len() / 4 / channels); channels];
    for (i, s) in data.chunks_exact(4).enumerate() {
        out[i % channels].push(f32::from_le_bytes([s[0], s[1], s[2], s[3]]));
    }
    out
}

/// Lag (in samples, 0..max_lag) at which `b` best matches `a` (`b[i + lag] ~ a[i]`).
pub fn best_lag(a: &[f32], b: &[f32], max_lag: usize) -> usize {
    let n = a.len().min(b.len().saturating_sub(max_lag)).min(20000);
    let mut best = (0usize, f64::MIN);
    for lag in 0..=max_lag {
        let mut acc = 0f64;
        for i in 0..n {
            acc += a[i] as f64 * b[i + lag] as f64;
        }
        if acc > best.1 {
            best = (lag, acc);
        }
    }
    best.0
}

/// Signal-to-noise ratio in dB of `b[i + lag]` against the reference `a[i]`.
pub fn snr_db(a: &[f32], b: &[f32], lag: usize) -> f64 {
    let n = a.len().min(b.len().saturating_sub(lag));
    let (mut sig, mut noise) = (0f64, 0f64);
    for i in 0..n {
        let d = a[i] as f64 - b[i + lag] as f64;
        sig += (a[i] as f64).powi(2);
        noise += d * d;
    }
    if noise == 0.0 {
        return 200.0;
    }
    10.0 * (sig / noise).log10()
}

/// Power of the frequency `f` in a signal (Goertzel), normalised by length.
pub fn tone_power(x: &[f32], f: f64, rate: f64) -> f64 {
    let w = 2.0 * std::f64::consts::PI * f / rate;
    let coeff = 2.0 * w.cos();
    let (mut s1, mut s2) = (0f64, 0f64);
    for &v in x {
        let s0 = v as f64 + coeff * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    (s1 * s1 + s2 * s2 - coeff * s1 * s2) / (x.len() as f64).powi(2)
}

pub fn audio_frames(planes: &[Vec<f32>], rate: u32, chunk: usize) -> Vec<Frame> {
    let n = planes[0].len();
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < n {
        let len = chunk.min(n - pos);
        let data = fffmpeg_core::AudioData::F32(planes.iter().map(|p| p[pos..pos + len].to_vec()).collect());
        let mut f = fffmpeg_core::AudioFrame::new(data, rate);
        f.pts = Some(pos as i64);
        out.push(Frame::Audio(f));
        pos += len;
    }
    out
}

/// Deterministic test signal: logarithmic sine sweep plus low level noise, per channel.
pub fn sweep_noise(rate: u32, channels: usize, seconds: f64) -> Vec<Vec<f32>> {
    let n = (rate as f64 * seconds) as usize;
    let mut seed = 0x9e37_79b9u32;
    (0..channels)
        .map(|c| {
            let (f0, f1) = (80.0 * (c + 1) as f64, (rate as f64 * 0.2).min(6000.0));
            let k = (f1 / f0).ln() / seconds;
            (0..n)
                .map(|i| {
                    let t = i as f64 / rate as f64;
                    let phase = 2.0 * std::f64::consts::PI * f0 * ((k * t).exp() - 1.0) / k;
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    let noise = (seed as f64 / u32::MAX as f64 - 0.5) * 0.01;
                    (0.4 * phase.sin() + noise) as f32
                })
                .collect()
        })
        .collect()
}

fn atom(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut o = Vec::with_capacity(body.len() + 8);
    o.extend_from_slice(&((body.len() + 8) as u32).to_be_bytes());
    o.extend_from_slice(kind);
    o.extend_from_slice(body);
    o
}

/// Minimal QuickTime writer for one video track (test-only): enough for ffmpeg to demux
/// what a real muxer would store — sample entry `tag` with optional configuration atom
/// (`avcC` / `hvcC`), decode deltas from dts, composition offsets from pts - dts.
pub fn write_mov(
    path: &str,
    tag: &[u8; 4],
    w: usize,
    h: usize,
    timescale: u32,
    packets: &[Packet],
    config: Option<(&[u8; 4], &[u8])>,
) {
    let be32 = |v: u32| v.to_be_bytes();
    let be16 = |v: u16| v.to_be_bytes();
    let matrix: Vec<u8> =
        [0x10000u32, 0, 0, 0, 0x10000, 0, 0, 0, 0x4000_0000].iter().flat_map(|v| v.to_be_bytes()).collect();
    let n = packets.len() as u32;
    let dts: Vec<i64> = packets.iter().map(|p| p.dts.unwrap()).collect();
    let last_dur = packets.last().map_or(1, |p| p.duration.max(1));
    let duration = (dts[dts.len() - 1] - dts[0] + last_dur) as u32;

    let ftyp = atom(b"ftyp", &[b"qt  ".as_slice(), &be32(0), b"qt  "].concat());
    let mdat_body: Vec<u8> = packets.iter().flat_map(|p| p.data.iter().copied()).collect();
    let mdat = atom(b"mdat", &mdat_body);
    let data_offset = (ftyp.len() + 8) as u32;

    let mut mvhd = vec![0u8; 4];
    mvhd.extend_from_slice(&[be32(0), be32(0), be32(timescale), be32(duration), be32(0x10000)].concat());
    mvhd.extend_from_slice(&be16(0x100));
    mvhd.extend_from_slice(&[0u8; 10]);
    mvhd.extend_from_slice(&matrix);
    mvhd.extend_from_slice(&[0u8; 24]);
    mvhd.extend_from_slice(&be32(2));

    let mut tkhd = vec![0, 0, 0, 3];
    tkhd.extend_from_slice(&[be32(0), be32(0), be32(1), be32(0), be32(duration)].concat());
    tkhd.extend_from_slice(&[0u8; 16]);
    tkhd.extend_from_slice(&matrix);
    tkhd.extend_from_slice(&be32((w as u32) << 16));
    tkhd.extend_from_slice(&be32((h as u32) << 16));

    let mut mdhd = vec![0u8; 4];
    mdhd.extend_from_slice(&[be32(0), be32(0), be32(timescale), be32(duration)].concat());
    mdhd.extend_from_slice(&[0x55, 0xc4, 0, 0]);
    let hdlr = [&[0u8; 4][..], b"mhlr", b"vide", &[0u8; 12], &[0u8]].concat();
    let vmhd = [0u8, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0];
    let dref = atom(b"dref", &[&[0u8; 4][..], &be32(1), &atom(b"url ", &[0, 0, 0, 1])].concat());
    let dinf = atom(b"dinf", &dref);

    let mut entry = vec![0u8; 6];
    entry.extend_from_slice(&be16(1));
    entry.extend_from_slice(&[0u8; 16]);
    entry.extend_from_slice(&be16(w as u16));
    entry.extend_from_slice(&be16(h as u16));
    entry.extend_from_slice(&[be32(0x0048_0000), be32(0x0048_0000), be32(0)].concat());
    entry.extend_from_slice(&be16(1));
    entry.extend_from_slice(&[0u8; 32]);
    entry.extend_from_slice(&be16(24));
    entry.extend_from_slice(&be16(0xffff));
    if let Some((kind, body)) = config {
        entry.extend_from_slice(&atom(kind, body));
    }
    let stsd = atom(b"stsd", &[&[0u8; 4][..], &be32(1), &atom(tag, &entry)].concat());

    let mut stts = vec![0u8; 4];
    stts.extend_from_slice(&be32(n));
    let mut ctts = vec![0u8; 4];
    ctts.extend_from_slice(&be32(n));
    let mut stsz = vec![0u8; 8];
    stsz.extend_from_slice(&be32(n));
    let mut stss = vec![0u8; 4];
    stss.extend_from_slice(&be32(packets.iter().filter(|p| p.key).count() as u32));
    for (i, p) in packets.iter().enumerate() {
        let delta = if i + 1 < packets.len() { dts[i + 1] - dts[i] } else { last_dur };
        assert!(delta > 0, "dts must increase");
        stts.extend_from_slice(&[be32(1), be32(delta as u32)].concat());
        let offset = p.pts.unwrap() - dts[i];
        assert!(offset >= 0, "pts must not precede dts");
        ctts.extend_from_slice(&[be32(1), be32(offset as u32)].concat());
        stsz.extend_from_slice(&be32(p.data.len() as u32));
        if p.key {
            stss.extend_from_slice(&be32(i as u32 + 1));
        }
    }
    let stsc = [&[0u8; 4][..], &be32(1), &be32(1), &be32(n), &be32(1)].concat();
    let stco = [&[0u8; 4][..], &be32(1), &be32(data_offset)].concat();
    let stbl = atom(
        b"stbl",
        &[
            stsd,
            atom(b"stts", &stts),
            atom(b"ctts", &ctts),
            atom(b"stss", &stss),
            atom(b"stsc", &stsc),
            atom(b"stsz", &stsz),
            atom(b"stco", &stco),
        ]
        .concat(),
    );
    let minf = atom(b"minf", &[atom(b"vmhd", &vmhd), dinf, stbl].concat());
    let mdia = atom(b"mdia", &[atom(b"mdhd", &mdhd), atom(b"hdlr", &hdlr), minf].concat());
    let trak = atom(b"trak", &[atom(b"tkhd", &tkhd), mdia].concat());
    let moov = atom(b"moov", &[atom(b"mvhd", &mvhd), trak].concat());
    std::fs::write(path, [ftyp, mdat, moov].concat()).unwrap();
}
