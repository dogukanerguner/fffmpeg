//! Test-only helpers: tiny demuxers / muxers (Ogg, MP3 frames, ADTS), ffmpeg
//! invocation, PCM comparison. Sibling crates provide the real containers.
#![allow(dead_code)]

use std::path::{Path, PathBuf};
use std::process::Command;

use fffmpeg_core::{AudioData, CodecParameters, Decoder, Encoder, Error, Frame, Packet, Rational};

// ---------------------------------------------------------------- environment

pub fn have(bin: &str) -> bool {
    Command::new(bin).arg("-version").output().map(|o| o.status.success()).unwrap_or(false)
}

/// `true` when both ffmpeg and ffprobe can be run.
pub fn have_ffmpeg() -> bool {
    have("ffmpeg") && have("ffprobe")
}

/// A unique temporary directory, removed on drop.
pub struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new(tag: &str) -> TempDir {
        let nanos =
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
        let p = std::env::temp_dir().join(format!("fffmpeg-codecs-audio-{tag}-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&p).expect("create temp dir");
        TempDir(p)
    }
    pub fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Run ffmpeg with `-hide_banner -loglevel error -y` + `args`. Panics on failure.
pub fn ffmpeg(args: &[&str]) {
    let out = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "error", "-nostdin", "-y"])
        .args(args)
        .output()
        .expect("run ffmpeg");
    assert!(out.status.success(), "ffmpeg {:?} failed: {}", args, String::from_utf8_lossy(&out.stderr));
}

/// Run ffmpeg and return (success, stderr) with warnings enabled.
pub fn ffmpeg_stderr(args: &[&str]) -> (bool, String) {
    let out = Command::new("ffmpeg")
        .args(["-hide_banner", "-loglevel", "warning", "-nostdin", "-y"])
        .args(args)
        .output()
        .expect("run ffmpeg");
    (out.status.success(), String::from_utf8_lossy(&out.stderr).into_owned())
}

pub fn ffprobe(args: &[&str]) -> String {
    let out = Command::new("ffprobe").args(["-v", "error"]).args(args).output().expect("run ffprobe");
    assert!(out.status.success(), "ffprobe {:?} failed: {}", args, String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout).into_owned()
}

/// The lavfi expression of a deterministic, spectrally rich test signal.
pub fn test_signal(channels: u16, rate: u32, seconds: f64) -> String {
    // A sweep, two tones with vibrato and a little noise per channel.
    let ch = |k: f64| {
        format!(
            "0.25*sin(2*PI*({f0}+{sw}*t)*t)+0.2*sin(2*PI*{f1}*t+2*sin(2*PI*3*t))+0.15*sin(2*PI*{f2}*t)*(0.5+0.5*sin(2*PI*1.3*t))+0.02*(random({seed})*2-1)",
            f0 = 110.0 * k,
            sw = 900.0 / seconds.max(0.1),
            f1 = 440.0 * k,
            f2 = 2793.0 / k,
            seed = (k * 10.0) as u32,
        )
    };
    let exprs = if channels == 1 { ch(1.0) } else { format!("{}|{}", ch(1.0), ch(1.5)) };
    format!("aevalsrc='{exprs}':s={rate}:d={seconds}")
}

/// Generate a file with ffmpeg from the test signal. `out_args` go before the output path.
pub fn gen(dir: &TempDir, name: &str, channels: u16, rate: u32, seconds: f64, out_args: &[&str]) -> PathBuf {
    let path = dir.path(name);
    let sig = test_signal(channels, rate, seconds);
    let mut args: Vec<&str> = vec!["-f", "lavfi", "-i", &sig];
    args.extend_from_slice(out_args);
    let p = path.to_string_lossy().into_owned();
    args.push(&p);
    ffmpeg(&args);
    path
}

/// Decode any file with ffmpeg to planar f32. `in_args` go before `-i`.
pub fn ffmpeg_decode_f32(path: &Path, channels: usize, in_args: &[&str]) -> Vec<Vec<f32>> {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);
    cmd.args(in_args);
    cmd.arg("-i").arg(path).args(["-f", "f32le", "-c:a", "pcm_f32le", "-"]);
    let out = cmd.output().expect("run ffmpeg");
    assert!(out.status.success(), "ffmpeg decode failed: {}", String::from_utf8_lossy(&out.stderr));
    let flat: Vec<f32> = out.stdout.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    fffmpeg_core::sample::deinterleave(&flat, channels)
}

pub fn write_f32le(path: &Path, planes: &[Vec<f32>]) {
    let flat = fffmpeg_core::sample::interleave(planes);
    let mut bytes = Vec::with_capacity(flat.len() * 4);
    for s in flat {
        bytes.extend_from_slice(&s.to_le_bytes());
    }
    std::fs::write(path, bytes).expect("write pcm");
}

// ------------------------------------------------------------------ comparing

/// Signal-to-noise ratio in dB of `test` against `reference` over the common length,
/// with `test` shifted by `offset` samples (test[i + offset] ~ reference[i]).
pub fn snr_db(reference: &[Vec<f32>], test: &[Vec<f32>], offset: usize) -> f64 {
    let mut sig = 0f64;
    let mut noise = 0f64;
    for (r, t) in reference.iter().zip(test.iter()) {
        if t.len() <= offset {
            return f64::NEG_INFINITY;
        }
        for (a, b) in r.iter().zip(t[offset..].iter()) {
            sig += (*a as f64) * (*a as f64);
            let d = *a as f64 - *b as f64;
            noise += d * d;
        }
    }
    if noise == 0.0 {
        return 200.0;
    }
    if sig == 0.0 {
        return f64::NEG_INFINITY;
    }
    10.0 * (sig / noise).log10()
}

/// Search the delay (0..=max_delay) of `test` relative to `reference` that maximises
/// the SNR. Returns `(delay, snr)`.
pub fn best_alignment(reference: &[Vec<f32>], test: &[Vec<f32>], max_delay: usize) -> (usize, f64) {
    let mut best = (0usize, f64::NEG_INFINITY);
    // Coarse search on a prefix, then exact SNR.
    let n = reference[0].len().min(20_000);
    let short_ref: Vec<Vec<f32>> = reference.iter().map(|c| c[..n.min(c.len())].to_vec()).collect();
    for d in 0..=max_delay {
        let s = snr_db(&short_ref, test, d);
        if s > best.1 {
            best = (d, s);
        }
    }
    (best.0, snr_db(reference, test, best.0))
}

// ------------------------------------------------------- driving codec traits

/// Push packets through a decoder and collect all audio as planar f32 plus the
/// first frame's pts. Packets that fail to decode are counted, not fatal.
pub struct Decoded {
    pub planes: Vec<Vec<f32>>,
    pub first_pts: Option<i64>,
    pub frames: usize,
    pub errors: usize,
    pub format: Option<fffmpeg_core::SampleFormat>,
    pub sample_rate: u32,
    pub data: Option<AudioData>,
    pub pts_list: Vec<(Option<i64>, usize)>,
}

pub fn decode_all(dec: &mut dyn Decoder, packets: &[Packet]) -> Decoded {
    let mut out = Decoded {
        planes: Vec::new(),
        first_pts: None,
        frames: 0,
        errors: 0,
        format: None,
        sample_rate: 0,
        data: None,
        pts_list: Vec::new(),
    };
    let drain = |dec: &mut dyn Decoder, out: &mut Decoded, at_end: bool| loop {
        match dec.receive_frame() {
            Ok(Frame::Audio(a)) => {
                if out.frames == 0 {
                    out.first_pts = a.pts;
                }
                out.frames += 1;
                out.format = Some(a.data.format());
                out.sample_rate = a.sample_rate;
                out.pts_list.push((a.pts, a.data.samples()));
                let f = a.data.to_f32();
                if out.planes.is_empty() {
                    out.planes = f;
                } else {
                    for (dst, src) in out.planes.iter_mut().zip(f) {
                        dst.extend_from_slice(&src);
                    }
                }
                match &mut out.data {
                    Some(d) => d.append(&a.data).expect("consistent frames"),
                    None => out.data = Some(a.data.clone()),
                }
            }
            Ok(_) => panic!("audio decoder produced a non-audio frame"),
            Err(Error::Again) if !at_end => break,
            Err(Error::Eof) if at_end => break,
            Err(e) => panic!("receive_frame: {e}"),
        }
    };
    for p in packets {
        match dec.send_packet(p) {
            Ok(()) => {}
            Err(Error::InvalidData(_)) => out.errors += 1,
            Err(e) => panic!("send_packet: {e}"),
        }
        drain(dec, &mut out, false);
    }
    dec.flush().expect("flush");
    drain(dec, &mut out, true);
    out
}

/// Feed planar f32 audio to an encoder in chunks of `chunk` samples; return all packets.
pub fn encode_all(enc: &mut dyn Encoder, planes: &[Vec<f32>], rate: u32, chunk: usize, s16: bool) -> Vec<Packet> {
    let mut packets = Vec::new();
    let total = planes[0].len();
    let tb = Rational::new(1, rate as i64);
    let mut pos = 0;
    let drain = |enc: &mut dyn Encoder, packets: &mut Vec<Packet>, at_end: bool| loop {
        match enc.receive_packet() {
            Ok(p) => packets.push(p),
            Err(Error::Again) if !at_end => break,
            Err(Error::Eof) if at_end => break,
            Err(e) => panic!("receive_packet: {e}"),
        }
    };
    while pos < total {
        let n = chunk.min(total - pos);
        let slice: Vec<Vec<f32>> = planes.iter().map(|c| c[pos..pos + n].to_vec()).collect();
        let data = AudioData::F32(slice);
        let data = if s16 { data.convert(fffmpeg_core::SampleFormat::S16) } else { data };
        let mut frame = fffmpeg_core::AudioFrame::new(data, rate);
        frame.pts = Some(pos as i64);
        frame.time_base = tb;
        enc.send_frame(&Frame::Audio(frame)).expect("send_frame");
        drain(enc, &mut packets, false);
        pos += n;
    }
    enc.flush().expect("flush");
    drain(enc, &mut packets, true);
    packets
}

pub fn packet(data: Vec<u8>, pts: Option<i64>, duration: i64, rate: u32) -> Packet {
    let mut p = Packet::new(0, data);
    p.pts = pts;
    p.dts = pts;
    p.duration = duration;
    p.time_base = Rational::new(1, rate as i64);
    p.key = true;
    p
}

// ------------------------------------------------------------------------ Ogg

fn ogg_crc_table() -> [u32; 256] {
    let mut t = [0u32; 256];
    for (i, e) in t.iter_mut().enumerate() {
        let mut r = (i as u32) << 24;
        for _ in 0..8 {
            r = if r & 0x8000_0000 != 0 { (r << 1) ^ 0x04c1_1db7 } else { r << 1 };
        }
        *e = r;
    }
    t
}

fn ogg_crc(data: &[u8]) -> u32 {
    let t = ogg_crc_table();
    let mut crc = 0u32;
    for &b in data {
        crc = (crc << 8) ^ t[((crc >> 24) as u8 ^ b) as usize];
    }
    crc
}

pub struct OggPacket {
    pub data: Vec<u8>,
    /// Granule position of the page on which this packet ends, if it is the last
    /// packet completed on that page.
    pub granule: Option<i64>,
}

/// Read every packet of the first logical stream of an Ogg file. Verifies CRCs.
pub fn ogg_read_packets(file: &[u8]) -> Vec<OggPacket> {
    let mut packets = Vec::new();
    let mut pos = 0usize;
    let mut cur: Vec<u8> = Vec::new();
    let mut serial: Option<u32> = None;
    while pos + 27 <= file.len() {
        assert_eq!(&file[pos..pos + 4], b"OggS", "lost Ogg sync at {pos}");
        let granule = i64::from_le_bytes(file[pos + 6..pos + 14].try_into().unwrap());
        let ser = u32::from_le_bytes(file[pos + 14..pos + 18].try_into().unwrap());
        let nsegs = file[pos + 26] as usize;
        let lacing = &file[pos + 27..pos + 27 + nsegs];
        let body_len: usize = lacing.iter().map(|&l| l as usize).sum();
        let body_start = pos + 27 + nsegs;
        let page_end = body_start + body_len;
        assert!(page_end <= file.len(), "truncated Ogg page");
        let mut page = file[pos..page_end].to_vec();
        let stored = u32::from_le_bytes(page[22..26].try_into().unwrap());
        page[22..26].fill(0);
        assert_eq!(ogg_crc(&page), stored, "Ogg CRC mismatch");
        if serial.is_none() {
            serial = Some(ser);
        }
        if serial == Some(ser) {
            let first_new = packets.len();
            let mut off = body_start;
            for &l in lacing {
                cur.extend_from_slice(&file[off..off + l as usize]);
                off += l as usize;
                if l < 255 {
                    packets.push(OggPacket { data: std::mem::take(&mut cur), granule: None });
                }
            }
            if packets.len() > first_new && granule >= 0 {
                packets.last_mut().unwrap().granule = Some(granule);
            }
        }
        pos = page_end;
    }
    packets
}

/// Minimal Ogg page writer (one logical stream).
pub struct OggWriter {
    pub out: Vec<u8>,
    serial: u32,
    seq: u32,
    segs: Vec<u8>,
    body: Vec<u8>,
    granule: i64,
    bos: bool,
}

impl OggWriter {
    pub fn new(serial: u32) -> OggWriter {
        OggWriter { out: Vec::new(), serial, seq: 0, segs: Vec::new(), body: Vec::new(), granule: 0, bos: true }
    }

    fn flush_page(&mut self, eos: bool, granule: i64) {
        let mut page = Vec::with_capacity(27 + self.segs.len() + self.body.len());
        page.extend_from_slice(b"OggS");
        page.push(0);
        page.push(if self.bos { 2 } else { 0 } | if eos { 4 } else { 0 });
        page.extend_from_slice(&granule.to_le_bytes());
        page.extend_from_slice(&self.serial.to_le_bytes());
        page.extend_from_slice(&self.seq.to_le_bytes());
        page.extend_from_slice(&[0; 4]);
        page.push(self.segs.len() as u8);
        page.extend_from_slice(&self.segs);
        page.extend_from_slice(&self.body);
        let crc = ogg_crc(&page);
        page[22..26].copy_from_slice(&crc.to_le_bytes());
        self.out.extend_from_slice(&page);
        self.segs.clear();
        self.body.clear();
        self.seq += 1;
        self.bos = false;
    }

    /// Append a packet (must be < 255*255 bytes). `granule` is the stream position
    /// after this packet. `flush` forces a page boundary after it.
    pub fn packet(&mut self, data: &[u8], granule: i64, flush: bool, eos: bool) {
        let nsegs = data.len() / 255 + 1;
        assert!(nsegs <= 255, "packet too large for this test writer");
        if self.segs.len() + nsegs > 255 {
            let g = self.granule;
            self.flush_page(false, g);
        }
        let mut left = data.len();
        loop {
            let l = left.min(255);
            self.segs.push(l as u8);
            left -= l;
            if l < 255 {
                break;
            }
        }
        self.body.extend_from_slice(data);
        self.granule = granule;
        // Short pages: a stream whose only audio page is also the last one confuses
        // ffmpeg's start / end trimming.
        if flush || eos || self.segs.len() >= 40 {
            self.flush_page(eos, granule);
        }
    }
}

/// Wrap Opus packets (as produced by an encoder) into an Ogg Opus file.
/// `total_samples` is the number of 48 kHz input samples (for end trimming).
pub fn ogg_opus_file(params: &CodecParameters, packets: &[Packet], total_samples_48k: i64) -> Vec<u8> {
    let mut w = OggWriter::new(0x4646_4d50);
    w.packet(&params.extradata, 0, true, false);
    let mut tags = Vec::new();
    tags.extend_from_slice(b"OpusTags");
    let vendor = b"fffmpeg-test";
    tags.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
    tags.extend_from_slice(vendor);
    tags.extend_from_slice(&0u32.to_le_bytes());
    w.packet(&tags, 0, true, false);
    let pre_skip = u16::from_le_bytes([params.extradata[10], params.extradata[11]]) as i64;
    let mut granule = 0i64;
    for (i, p) in packets.iter().enumerate() {
        let last = i + 1 == packets.len();
        let dur48 = fffmpeg_core::rescale(p.duration, p.time_base, Rational::new(1, 48000));
        granule += dur48;
        let g = if last { granule.min(total_samples_48k + pre_skip) } else { granule };
        w.packet(&p.data, g, false, last);
    }
    w.out
}

/// Build Matroska-style Xiph-laced extradata from the three Vorbis header packets.
pub fn xiph_lace(headers: &[&[u8]]) -> Vec<u8> {
    let mut out = vec![(headers.len() - 1) as u8];
    for h in &headers[..headers.len() - 1] {
        let mut n = h.len();
        while n >= 255 {
            out.push(255);
            n -= 255;
        }
        out.push(n as u8);
    }
    for h in headers {
        out.extend_from_slice(h);
    }
    out
}

// ------------------------------------------------------------------------ MP3

pub struct Mp3Frame {
    pub data: Vec<u8>,
    pub samples: usize,
    pub sample_rate: u32,
    pub channels: u16,
    pub layer: u8,
    /// This frame is a Xing / Info / VBRI tag frame (carries no audio).
    pub is_info: bool,
    pub bitrate: u32,
}

/// Parse a 4-byte MPEG audio header: (frame bytes, samples, rate, channels, layer, version, bitrate).
pub fn mpa_header(h: &[u8]) -> Option<(usize, usize, u32, u16, u8, u8, u32)> {
    if h.len() < 4 || h[0] != 0xff || h[1] & 0xe0 != 0xe0 {
        return None;
    }
    let ver = (h[1] >> 3) & 3; // 0 = 2.5, 2 = 2, 3 = 1
    let layer = 4 - ((h[1] >> 1) & 3); // 1..3
    if ver == 1 || layer == 4 {
        return None;
    }
    let br_idx = (h[2] >> 4) as usize;
    let sr_idx = ((h[2] >> 2) & 3) as usize;
    if br_idx == 0 || br_idx == 15 || sr_idx == 3 {
        return None;
    }
    let pad = ((h[2] >> 1) & 1) as usize;
    let mpeg1 = ver == 3;
    const BR: [[u32; 15]; 5] = [
        [0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448],
        [0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384],
        [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320],
        [0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256],
        [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
    ];
    let row = match (mpeg1, layer) {
        (true, 1) => 0,
        (true, 2) => 1,
        (true, _) => 2,
        (false, 1) => 3,
        (false, _) => 4,
    };
    let bitrate = BR[row][br_idx] * 1000;
    let base = [44100u32, 48000, 32000][sr_idx];
    let rate = match ver {
        3 => base,
        2 => base / 2,
        _ => base / 4,
    };
    let samples = match (layer, mpeg1) {
        (1, _) => 384,
        (2, _) => 1152,
        (_, true) => 1152,
        (_, false) => 576,
    };
    let size = if layer == 1 {
        (12 * bitrate as usize / rate as usize + pad) * 4
    } else {
        samples / 8 * bitrate as usize / rate as usize + pad
    };
    let channels = if h[3] >> 6 == 3 { 1 } else { 2 };
    Some((size, samples, rate, channels, layer, ver, bitrate))
}

/// Split an MPEG audio elementary stream into frames (skips ID3v2 and junk).
pub fn mp3_split(file: &[u8]) -> Vec<Mp3Frame> {
    let mut pos = 0usize;
    if file.len() > 10 && &file[..3] == b"ID3" {
        let size = ((file[6] as usize & 0x7f) << 21)
            | ((file[7] as usize & 0x7f) << 14)
            | ((file[8] as usize & 0x7f) << 7)
            | (file[9] as usize & 0x7f);
        pos = 10 + size;
    }
    let mut frames = Vec::new();
    while pos + 4 <= file.len() {
        let Some((size, samples, rate, channels, layer, ver, bitrate)) = mpa_header(&file[pos..]) else {
            pos += 1;
            continue;
        };
        if size < 4 || pos + size > file.len() {
            break;
        }
        let data = file[pos..pos + size].to_vec();
        let is_info = layer == 3 && {
            let side = match (ver == 3, channels) {
                (true, 1) => 17,
                (true, _) => 32,
                (false, 1) => 9,
                (false, _) => 17,
            };
            let crc = if data[1] & 1 == 0 { 2 } else { 0 };
            let o = 4 + crc + side;
            (data.len() >= o + 4 && (&data[o..o + 4] == b"Xing" || &data[o..o + 4] == b"Info"))
                || (data.len() >= 40 && &data[36..40] == b"VBRI")
        };
        frames.push(Mp3Frame { data, samples, sample_rate: rate, channels, layer, is_info, bitrate });
        pos += size;
    }
    frames
}

// ----------------------------------------------------------------------- ADTS

pub struct AdtsFrame {
    /// The complete ADTS frame including its header.
    pub full: Vec<u8>,
    /// Header length (7 or 9).
    pub header_len: usize,
    pub object_type: u8,
    pub sample_rate: u32,
    pub sr_index: u8,
    pub channel_config: u8,
}

pub fn adts_split(file: &[u8]) -> Vec<AdtsFrame> {
    const RATES: [u32; 13] = [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350];
    let mut pos = 0;
    let mut frames = Vec::new();
    while pos + 7 <= file.len() {
        let h = &file[pos..];
        assert!(h[0] == 0xff && h[1] & 0xf6 == 0xf0, "lost ADTS sync at {pos}");
        let protection_absent = h[1] & 1 == 1;
        let object_type = (h[2] >> 6) + 1;
        let sr_index = (h[2] >> 2) & 15;
        let channel_config = ((h[2] & 1) << 2) | (h[3] >> 6);
        let len = ((h[3] as usize & 3) << 11) | ((h[4] as usize) << 3) | (h[5] as usize >> 5);
        assert!(len >= 7 && pos + len <= file.len(), "bad ADTS frame length");
        frames.push(AdtsFrame {
            full: file[pos..pos + len].to_vec(),
            header_len: if protection_absent { 7 } else { 9 },
            object_type,
            sample_rate: RATES[sr_index as usize],
            sr_index,
            channel_config,
        });
        pos += len;
    }
    frames
}

// ------------------------------------------------- ffprobe as a generic demuxer

/// Use `ffprobe -show_packets` to get (pos, size, pts, duration) of each packet of the
/// first audio stream, then slice the payloads out of the file. Works for containers
/// that store packets contiguously and unmodified (mp4, caf, wav).
pub fn ffprobe_packets(path: &Path) -> Vec<(Vec<u8>, i64, i64)> {
    let file = std::fs::read(path).expect("read file");
    let txt = ffprobe(&[
        "-select_streams",
        "a:0",
        "-show_entries",
        "packet=pos,size,pts,duration",
        "-of",
        "csv=p=0",
        &path.to_string_lossy(),
    ]);
    let mut out = Vec::new();
    for line in txt.lines() {
        // Field order follows ffprobe's own: pts,duration,size,pos
        let f: Vec<&str> = line.trim().trim_end_matches(',').split(',').collect();
        if f.len() < 4 {
            continue;
        }
        let pts: i64 = f[0].parse().unwrap_or(0);
        let dur: i64 = f[1].parse().unwrap_or(0);
        let size: usize = f[2].parse().expect("size");
        let pos: usize = f[3].parse().expect("pos");
        out.push((file[pos..pos + size].to_vec(), pts, dur));
    }
    out
}

pub fn find_bytes(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

/// Wrap Vorbis packets (as produced by an encoder, Xiph-laced extradata) into an Ogg
/// Vorbis file. Granule positions come from the packets' pts + duration.
pub fn ogg_vorbis_file(params: &CodecParameters, packets: &[Packet]) -> Vec<u8> {
    let e = &params.extradata;
    assert_eq!(e[0], 2, "Xiph-laced extradata with three packets");
    let mut i = 1;
    let mut sizes = Vec::new();
    for _ in 0..2 {
        let mut n = 0usize;
        while e[i] == 255 {
            n += 255;
            i += 1;
        }
        n += e[i] as usize;
        i += 1;
        sizes.push(n);
    }
    let h0 = &e[i..i + sizes[0]];
    let h1 = &e[i + sizes[0]..i + sizes[0] + sizes[1]];
    let h2 = &e[i + sizes[0] + sizes[1]..];
    let mut w = OggWriter::new(0x0f0f_1234);
    w.packet(h0, 0, true, false);
    w.packet(h1, 0, false, false);
    w.packet(h2, 0, true, false);
    let tb = Rational::new(1, params.sample_rate as i64);
    for (k, p) in packets.iter().enumerate() {
        let end = p.pts.unwrap() + p.duration;
        let granule = fffmpeg_core::rescale(end, p.time_base, tb).max(0);
        w.packet(&p.data, granule, false, k + 1 == packets.len());
    }
    w.out
}

/// Decode without collecting the audio (for timing); returns the sample count.
pub fn decode_all_fast(dec: &mut dyn Decoder, packets: &[Packet]) -> usize {
    let mut samples = 0;
    for p in packets {
        let _ = dec.send_packet(p);
        while let Ok(Frame::Audio(a)) = dec.receive_frame() {
            samples += a.data.samples();
        }
    }
    let _ = dec.flush();
    while let Ok(Frame::Audio(a)) = dec.receive_frame() {
        samples += a.data.samples();
    }
    samples
}
