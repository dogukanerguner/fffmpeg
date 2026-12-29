//! FLV (Flash Video), including the enhanced RTMP ("E-RTMP") extensions that carry
//! HEVC, AV1, VP9, Opus, FLAC and AC-3 through FourCC tagged packets.
use crate::av1;
use crate::mpa::MpaHeader;
use crate::nalu::{H264Sps, HevcSps, HvccConfig, ToMp4Form, HEVC_NAL_SPS};
use fffmpeg_core::h26x::{self, AvcConfig};
use fffmpeg_core::{
    rescale, CodecId, CodecParameters, Demuxer, Error, Input, MediaType, Metadata, Muxer, Options, Output, Packet,
    PixelFormat, ProbeData, Rational, Result, SampleFormat, Stream, PROBE_MAX,
};
use std::collections::VecDeque;

const TAG_AUDIO: u8 = 8;
const TAG_VIDEO: u8 = 9;
const TAG_SCRIPT: u8 = 18;
/// Largest body of a tag (24 bit size field).
const MAX_TAG: usize = 0xff_ffff;

pub fn probe(p: &ProbeData) -> u32 {
    let b = p.buf;
    if b.len() >= 9
        && &b[..3] == b"FLV"
        && b[3] < 5
        && b[4] & 0xfa == 0
        && u32::from_be_bytes([b[5], b[6], b[7], b[8]]) >= 9
    {
        PROBE_MAX
    } else {
        0
    }
}

// ---------------------------------------------------------------------------------
// AMF0
// ---------------------------------------------------------------------------------

/// An AMF0 value.
#[derive(Clone, Debug, PartialEq)]
pub enum Amf {
    Number(f64),
    Bool(bool),
    String(String),
    Object(Vec<(String, Amf)>),
    Array(Vec<Amf>),
    Null,
}

impl Amf {
    pub fn get(&self, key: &str) -> Option<&Amf> {
        match self {
            Amf::Object(v) => v.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Amf::Number(n) => Some(*n),
            Amf::Bool(b) => Some(*b as u8 as f64),
            Amf::String(s) => s.trim().parse().ok(),
            _ => None,
        }
    }
}

struct AmfReader<'a> {
    d: &'a [u8],
    pos: usize,
}

impl<'a> AmfReader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let s = self.d.get(self.pos..self.pos.checked_add(n)?)?;
        self.pos += n;
        Some(s)
    }
    fn u8(&mut self) -> Option<u8> {
        self.take(1).map(|s| s[0])
    }
    fn u16(&mut self) -> Option<usize> {
        self.take(2).map(|s| u16::from_be_bytes([s[0], s[1]]) as usize)
    }
    fn u32(&mut self) -> Option<usize> {
        self.take(4).map(|s| u32::from_be_bytes([s[0], s[1], s[2], s[3]]) as usize)
    }
    fn string(&mut self, long: bool) -> Option<String> {
        let len = if long { self.u32()? } else { self.u16()? };
        Some(String::from_utf8_lossy(self.take(len)?).into_owned())
    }
    /// Key/value pairs up to the object end marker (or the end of the data).
    fn properties(&mut self, depth: u32) -> Option<Vec<(String, Amf)>> {
        let mut out = Vec::new();
        loop {
            if self.d.len().saturating_sub(self.pos) < 3 {
                break; // truncated: keep what we have
            }
            let key = self.string(false)?;
            if key.is_empty() && self.d.get(self.pos) == Some(&9) {
                self.pos += 1;
                break;
            }
            let Some(v) = self.value(depth + 1) else { break };
            out.push((key, v));
        }
        Some(out)
    }
    fn value(&mut self, depth: u32) -> Option<Amf> {
        if depth > 16 {
            return None;
        }
        Some(match self.u8()? {
            0 => Amf::Number(f64::from_be_bytes(self.take(8)?.try_into().ok()?)),
            1 => Amf::Bool(self.u8()? != 0),
            2 => Amf::String(self.string(false)?),
            3 => Amf::Object(self.properties(depth)?),
            5 | 6 => Amf::Null,
            8 => {
                self.u32()?; // approximate count
                Amf::Object(self.properties(depth)?)
            }
            10 => {
                let n = self.u32()?;
                let mut v = Vec::new();
                for _ in 0..n {
                    match self.value(depth + 1) {
                        Some(x) => v.push(x),
                        None => break,
                    }
                }
                Amf::Array(v)
            }
            11 => {
                let ms = f64::from_be_bytes(self.take(8)?.try_into().ok()?);
                self.take(2)?;
                Amf::Number(ms)
            }
            12 => Amf::String(self.string(true)?),
            _ => return None,
        })
    }
}

/// Parse a sequence of AMF0 values (the body of a script tag).
pub fn parse_amf(data: &[u8]) -> Vec<Amf> {
    let mut r = AmfReader { d: data, pos: 0 };
    let mut out = Vec::new();
    while r.pos < data.len() {
        match r.value(0) {
            Some(v) => out.push(v),
            None => break,
        }
    }
    out
}

// ---------------------------------------------------------------------------------
// Demuxer
// ---------------------------------------------------------------------------------

struct Track {
    stream: usize,
    codec: CodecId,
    /// Codec configuration arrives in a sequence header before it is usable.
    needs_config: bool,
    has_config: bool,
}

impl Track {
    fn ready(&self) -> bool {
        !self.needs_config || self.has_config
    }
}

struct FlvDemuxer {
    input: Input,
    streams: Vec<Stream>,
    metadata: Metadata,
    video: Option<Track>,
    audio: Option<Track>,
    /// New streams may still be created (while reading the header).
    scanning: bool,
    queue: VecDeque<Packet>,
    meta: Option<Amf>,
    duration_us: Option<i64>,
    /// Seek points: (timestamp in ms, file position of the tag, the clock there).
    index: Vec<(i64, u64, Clock)>,
    data_start: u64,
    video_duration: i64,
    clock: Clock,
}

/// Times have 32 bits, which are used up after 49.7 days: then they begin at 0 again. ffmpeg uses
/// 31 of them and begins again after 24.9 days.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
struct Clock {
    last: u32,
    /// What has been left behind.
    before: i64,
}

impl Clock {
    /// `time` without the leap. Anything but a step over an end (within 74 hours on both sides,
    /// back and forth, because tags are not always in order) is what the file says.
    fn follow(&mut self, time: u32) -> i64 {
        const NEAR: i64 = 1 << 28;
        let (last, now) = (self.last as i64, time as i64);
        for end in [1i64 << 31, 1 << 32] {
            let late = end - NEAR..end;
            if late.contains(&last) && now < NEAR {
                self.before += end;
            } else if last < NEAR && late.contains(&now) && self.before >= end {
                self.before -= end;
            }
        }
        self.last = time;
        self.before + now
    }
}

fn si24(b: &[u8]) -> i64 {
    let v = ((b[0] as i32) << 16) | ((b[1] as i32) << 8) | b[2] as i32;
    ((v << 8) >> 8) as i64
}

fn video_fourcc(tag: &[u8]) -> CodecId {
    match tag {
        b"avc1" => CodecId::H264,
        b"hvc1" => CodecId::Hevc,
        b"av01" => CodecId::Av1,
        b"vp09" => CodecId::Vp9,
        b"vp08" => CodecId::Vp8,
        _ => CodecId::Unknown,
    }
}

fn audio_fourcc(tag: &[u8]) -> CodecId {
    match tag {
        b"Opus" => CodecId::Opus,
        b"fLaC" => CodecId::Flac,
        b"ac-3" => CodecId::Ac3,
        b"ec-3" => CodecId::Eac3,
        b".mp3" => CodecId::Mp3,
        b"mp4a" => CodecId::Aac,
        _ => CodecId::Unknown,
    }
}

/// What a media tag turned out to be.
enum Parsed<'a> {
    /// Sequence header: codec configuration.
    Config(CodecId, &'a [u8]),
    /// Coded data with its composition time offset in ms.
    Frame(CodecId, &'a [u8], i64, bool),
    /// Channel count from an enhanced multichannel configuration.
    Channels(CodecId, u16),
    Skip,
}

fn parse_video_tag(body: &[u8]) -> (Parsed<'_>, u32) {
    let Some(&b0) = body.first() else { return (Parsed::Skip, 0) };
    if b0 & 0x80 != 0 {
        let frame_type = (b0 >> 4) & 7;
        let mut ptype = b0 & 15;
        let mut off = 1;
        if ptype == 6 {
            // Multitrack: only "one track" bodies with track id 0 are supported.
            let Some(&mt) = body.get(1) else { return (Parsed::Skip, 0) };
            if mt >> 4 != 0 || body.get(6) != Some(&0) {
                return (Parsed::Skip, 0);
            }
            ptype = mt & 15;
            off = 2;
        }
        let Some(fourcc) = body.get(off..off + 4) else { return (Parsed::Skip, 0) };
        let tag = u32::from_le_bytes([fourcc[0], fourcc[1], fourcc[2], fourcc[3]]);
        let codec = video_fourcc(fourcc);
        off += 4 + (b0 & 15 == 6) as usize;
        let key = frame_type == 1 || frame_type == 4;
        let parsed = match ptype {
            0 => Parsed::Config(codec, &body[off..]),
            1 if matches!(codec, CodecId::H264 | CodecId::Hevc) => match body.get(off..off + 3) {
                Some(c) => Parsed::Frame(codec, &body[off + 3..], si24(c), key),
                None => Parsed::Skip,
            },
            1 | 3 => Parsed::Frame(codec, &body[off..], 0, key),
            _ => Parsed::Skip,
        };
        return (parsed, tag);
    }
    let frame_type = b0 >> 4;
    let cid = b0 & 15;
    if frame_type == 5 {
        return (Parsed::Skip, cid as u32); // video info / command frame
    }
    let key = frame_type == 1 || frame_type == 4;
    let parsed = match cid {
        7 | 12 => {
            let codec = if cid == 7 { CodecId::H264 } else { CodecId::Hevc };
            match body.get(1..5) {
                Some(h) if h[0] == 0 => Parsed::Config(codec, &body[5..]),
                Some(h) if h[0] == 1 => Parsed::Frame(codec, &body[5..], si24(&h[1..]), key),
                _ => Parsed::Skip,
            }
        }
        2 => Parsed::Frame(CodecId::Flv1, &body[1..], 0, key),
        // VP6 / VP6 with alpha: one adjustment byte precedes the frame.
        4 | 5 => Parsed::Frame(CodecId::Unknown, body.get(2..).unwrap_or(&[]), 0, key),
        _ => Parsed::Frame(CodecId::Unknown, &body[1..], 0, key),
    };
    (parsed, cid as u32)
}

/// Returns the parsed tag, the codec tag, and (sample rate, channels, bits) from the legacy flags.
fn parse_audio_tag(body: &[u8]) -> (Parsed<'_>, u32, (u32, u16, u32)) {
    let Some(&b0) = body.first() else { return (Parsed::Skip, 0, (0, 0, 0)) };
    let fmt = b0 >> 4;
    if fmt == 9 {
        let mut ptype = b0 & 15;
        let mut off = 1;
        if ptype == 5 {
            let Some(&mt) = body.get(1) else { return (Parsed::Skip, 0, (0, 0, 0)) };
            if mt >> 4 != 0 || body.get(6) != Some(&0) {
                return (Parsed::Skip, 0, (0, 0, 0));
            }
            ptype = mt & 15;
            off = 2;
        }
        let Some(fourcc) = body.get(off..off + 4) else { return (Parsed::Skip, 0, (0, 0, 0)) };
        let tag = u32::from_le_bytes([fourcc[0], fourcc[1], fourcc[2], fourcc[3]]);
        let codec = audio_fourcc(fourcc);
        off += 4 + (b0 & 15 == 5) as usize;
        let parsed = match ptype {
            0 => Parsed::Config(codec, &body[off..]),
            1 => Parsed::Frame(codec, &body[off..], 0, true),
            4 => match body.get(off + 1) {
                Some(&ch) => Parsed::Channels(codec, ch as u16),
                None => Parsed::Skip,
            },
            _ => Parsed::Skip,
        };
        return (parsed, tag, (0, 0, 0));
    }
    let rate = [5512u32, 11025, 22050, 44100][((b0 >> 2) & 3) as usize];
    let bits = if b0 & 2 != 0 { 16 } else { 8 };
    let ch = (b0 & 1) as u16 + 1;
    let flags = (rate, ch, bits);
    let parsed = match fmt {
        10 => match body.get(1) {
            Some(0) => Parsed::Config(CodecId::Aac, &body[2..]),
            Some(1) => Parsed::Frame(CodecId::Aac, &body[2..], 0, true),
            _ => Parsed::Skip,
        },
        2 | 14 => Parsed::Frame(CodecId::Mp3, &body[1..], 0, true),
        0 | 3 => Parsed::Frame(if bits == 16 { CodecId::PcmS16le } else { CodecId::PcmU8 }, &body[1..], 0, true),
        7 => Parsed::Frame(CodecId::PcmAlaw, &body[1..], 0, true),
        8 => Parsed::Frame(CodecId::PcmMulaw, &body[1..], 0, true),
        11 => Parsed::Frame(CodecId::Speex, &body[1..], 0, true),
        // ADPCM (SWF), Nellymoser, device specific: exposed with their tag only.
        _ => Parsed::Frame(CodecId::Unknown, &body[1..], 0, true),
    };
    (parsed, fmt as u32, flags)
}

fn samples_to_ms(samples: i64, rate: u32) -> i64 {
    (samples * 1000 + rate as i64 / 2) / rate.max(1) as i64
}

/// Duration of an Opus packet in microseconds, from its TOC byte.
pub(crate) fn opus_packet_duration_us(data: &[u8]) -> i64 {
    let Some(&toc) = data.first() else { return 0 };
    let config = toc >> 3;
    let frame_us: i64 = match config {
        0..=11 => [10_000, 20_000, 40_000, 60_000][(config & 3) as usize],
        12..=15 => [10_000, 20_000][(config & 1) as usize],
        _ => [2_500, 5_000, 10_000, 20_000][(config & 3) as usize],
    };
    let frames = match toc & 3 {
        0 => 1,
        1 | 2 => 2,
        _ => data.get(1).map_or(0, |b| (b & 63) as i64),
    };
    frame_us * frames
}

impl FlvDemuxer {
    /// Read one tag header: (type, body size, timestamp). `Eof` at the end.
    fn tag_header(&mut self) -> Result<(u8, usize, i64)> {
        let mut h = [0u8; 11];
        self.input.read_exact(&mut h)?;
        let size = ((h[1] as usize) << 16) | ((h[2] as usize) << 8) | h[3] as usize;
        let ts = u32::from_be_bytes([h[7], h[4], h[5], h[6]]);
        let media = matches!(h[0] & 0x1f, TAG_AUDIO | TAG_VIDEO);
        Ok((h[0], size, if media { self.clock.follow(ts) } else { ts as i64 }))
    }

    fn track_for(&mut self, video: bool, codec: CodecId, tag: u32) -> Option<&mut Track> {
        let slot = if video { &mut self.video } else { &mut self.audio };
        if slot.is_none() {
            if !self.scanning {
                return None;
            }
            let index = self.streams.len();
            let mut params = CodecParameters::new(codec);
            params.media_type = if video { MediaType::Video } else { MediaType::Audio };
            params.codec_tag = tag;
            self.streams.push(Stream::new(index, params, Rational::MILLIS));
            *slot = Some(Track {
                stream: index,
                codec,
                needs_config: matches!(
                    codec,
                    CodecId::H264 | CodecId::Hevc | CodecId::Av1 | CodecId::Aac | CodecId::Opus | CodecId::Flac
                ),
                has_config: false,
            });
        }
        // A track never changes its codec.
        slot.as_mut().filter(|t| t.codec == codec)
    }

    /// Read the next tag. `None` for tags that produce no packet.
    fn read_tag(&mut self) -> Result<Option<Packet>> {
        let pos = self.input.tell();
        let (ty, size, ts) = self.tag_header()?;
        let kind = ty & 0x1f;
        if ty & 0x20 != 0 || !matches!(kind, TAG_AUDIO | TAG_VIDEO | TAG_SCRIPT) {
            // Encrypted or unknown tag: skip its body and the back pointer.
            self.input.skip(size as u64 + 4)?;
            return Ok(None);
        }
        // (a tag cut short by the end of the file is handed out as far as it goes)
        let body = self.input.read_up_to(size)?;
        if body.is_empty() && size > 0 {
            return Err(Error::Eof);
        }
        // PreviousTagSize; missing after the very last tag of truncated files.
        let _ = self.input.skip(4);
        if kind == TAG_SCRIPT {
            if self.meta.is_none() {
                let values = parse_amf(&body);
                let is_meta = values.iter().any(|v| matches!(v, Amf::String(s) if s == "onMetaData"));
                if is_meta {
                    self.meta = values.into_iter().find(|v| matches!(v, Amf::Object(_)));
                }
            }
            return Ok(None);
        }
        let video = kind == TAG_VIDEO;
        let (parsed, tag, flags) = if video {
            let (p, t) = parse_video_tag(&body);
            (p, t, (0, 0, 0))
        } else {
            parse_audio_tag(&body)
        };
        match parsed {
            Parsed::Skip => Ok(None),
            Parsed::Channels(codec, ch) => {
                let scanning = self.scanning;
                if let Some(t) = self.track_for(false, codec, tag) {
                    let i = t.stream;
                    if scanning && ch > 0 {
                        self.streams[i].params.channels = ch;
                    }
                }
                Ok(None)
            }
            Parsed::Config(codec, data) => {
                let scanning = self.scanning;
                if let Some(t) = self.track_for(video, codec, tag) {
                    // Only the first configuration can be reported: streams are fixed afterwards.
                    if scanning && !t.has_config {
                        t.has_config = true;
                        let i = t.stream;
                        self.streams[i].params.extradata = data.to_vec();
                    }
                }
                Ok(None)
            }
            Parsed::Frame(codec, data, cts, key) => {
                let scanning = self.scanning;
                let video_duration = self.video_duration;
                let Some(t) = self.track_for(video, codec, tag) else { return Ok(None) };
                let i = t.stream;
                if data.is_empty() {
                    return Ok(None);
                }
                let st = &mut self.streams[i];
                let mut duration = if video { video_duration } else { 0 };
                if !video {
                    if scanning && st.params.sample_rate == 0 && flags.0 > 0 {
                        st.params.sample_rate = flags.0;
                        st.params.channels = flags.1;
                        st.params.bits_per_sample = flags.2;
                    }
                    match codec {
                        CodecId::Mp3 => {
                            if let Some(h) = MpaHeader::parse(data) {
                                if scanning && st.params.frame_size == 0 {
                                    st.params.sample_rate = h.sample_rate;
                                    st.params.channels = h.channels;
                                    st.params.frame_size = h.samples;
                                    st.params.bit_rate = h.bit_rate as u64;
                                }
                                duration = samples_to_ms(h.samples as i64, h.sample_rate);
                            }
                        }
                        CodecId::Aac if st.params.sample_rate > 0 => {
                            duration = samples_to_ms(1024, st.params.sample_rate);
                        }
                        CodecId::Ac3 if st.params.sample_rate > 0 => {
                            duration = samples_to_ms(1536, st.params.sample_rate);
                        }
                        CodecId::Opus => duration = opus_packet_duration_us(data) / 1000,
                        CodecId::PcmS16le | CodecId::PcmU8 | CodecId::PcmAlaw | CodecId::PcmMulaw => {
                            let block =
                                (st.params.channels.max(1) as i64) * if codec == CodecId::PcmS16le { 2 } else { 1 };
                            if st.params.sample_rate > 0 {
                                duration = samples_to_ms(data.len() as i64 / block, st.params.sample_rate);
                            }
                        }
                        _ => {}
                    }
                }
                let mut p = Packet::new(i, data.to_vec());
                p.time_base = Rational::MILLIS;
                p.dts = Some(ts);
                p.pts = Some(ts + cts);
                p.duration = duration;
                p.key = key;
                p.pos = Some(pos);
                Ok(Some(p))
            }
        }
    }

    /// Fill in the stream parameters once the header scan is over.
    fn finalize_streams(&mut self) {
        let meta = self.meta.clone().unwrap_or(Amf::Null);
        let num = |k: &str| meta.get(k).and_then(Amf::as_f64).filter(|v| v.is_finite());
        if let Some(t) = &self.video {
            let p = &mut self.streams[t.stream].params;
            if let (Some(w), Some(h)) = (num("width"), num("height")) {
                if w > 0.0 && h > 0.0 && w < 65536.0 && h < 65536.0 {
                    p.width = w as usize;
                    p.height = h as usize;
                }
            }
            if let Some(r) = num("framerate").filter(|r| *r > 0.0 && *r < 1000.0) {
                p.frame_rate = Rational::from_f64(r, 1001 * 60);
                self.video_duration = (1000.0 / r).round() as i64;
            }
            // kilobits of 1024 bits, as ffmpeg writes and reads them
            if let Some(r) = num("videodatarate").filter(|r| *r > 0.0) {
                p.bit_rate = (r * 1024.0) as u64;
            }
            let e = p.extradata.clone();
            match t.codec {
                CodecId::H264 => {
                    if let Some(sps) = AvcConfig::parse(&e).ok().and_then(|c| c.sps.into_iter().next()) {
                        if let Ok(info) = h26x::parse_h264_sps(&sps) {
                            p.width = info.width;
                            p.height = info.height;
                            p.profile = Some(info.profile as i32);
                            p.level = Some(info.level as i32);
                            p.sar = Rational::new(info.sar.0 as i64, info.sar.1 as i64);
                        }
                        p.pix_fmt = H264Sps::parse(&sps).ok().and_then(|s| s.pix_fmt());
                    }
                }
                CodecId::Hevc => {
                    let sps = HvccConfig::parse(&e)
                        .ok()
                        .and_then(|c| c.nals.into_iter().find(|n| crate::nalu::hevc_nal_type(n) == HEVC_NAL_SPS));
                    if let Some(s) = sps.and_then(|n| HevcSps::parse(&n).ok()) {
                        p.width = s.width;
                        p.height = s.height;
                        p.profile = Some(s.profile() as i32);
                        p.level = Some(s.level() as i32);
                        p.pix_fmt = s.pix_fmt();
                        p.sar = Rational::new(s.sar.0 as i64, s.sar.1 as i64);
                    }
                }
                CodecId::Av1 => {
                    if let Some((s, _)) = av1::sequence_header_from_extradata(&e) {
                        s.apply(p);
                    }
                }
                CodecId::Flv1 | CodecId::Vp8 => p.pix_fmt = Some(PixelFormat::Yuv420p),
                _ => {}
            }
        }
        if let Some(t) = &self.audio {
            let p = &mut self.streams[t.stream].params;
            if let Some(r) = num("audiodatarate").filter(|r| *r > 0.0) {
                if p.bit_rate == 0 {
                    p.bit_rate = (r * 1024.0) as u64;
                }
            }
            let meta_rate = num("audiosamplerate").filter(|r| *r >= 1000.0 && *r <= 768_000.0).map(|r| r as u32);
            let meta_stereo = meta.get("stereo").and_then(Amf::as_f64).map(|v| v != 0.0);
            let e = p.extradata.clone();
            match t.codec {
                CodecId::Aac => {
                    if let Ok((_, rate, ch)) = h26x::aac_parse_asc(&e) {
                        p.sample_rate = rate;
                        p.channels = ch as u16;
                    }
                    p.frame_size = 1024;
                    p.bits_per_sample = 0;
                }
                CodecId::Opus => {
                    p.sample_rate = 48000;
                    p.channels =
                        if e.len() >= 10 && e.starts_with(b"OpusHead") { e[9] as u16 } else { p.channels.max(2) };
                    if e.len() >= 12 {
                        p.initial_padding = u16::from_le_bytes([e[10], e[11]]) as u32;
                    }
                }
                CodecId::Flac => {
                    // Normalise to the bare STREAMINFO block.
                    let info = if e.starts_with(b"fLaC") && e.len() >= 42 { e[8..42].to_vec() } else { e };
                    if info.len() >= 18 {
                        let v = u64::from_be_bytes([
                            info[10], info[11], info[12], info[13], info[14], info[15], info[16], info[17],
                        ]);
                        p.sample_rate = (v >> 44) as u32;
                        p.channels = ((v >> 41) & 7) as u16 + 1;
                        p.bits_per_sample = ((v >> 36) & 31) as u32 + 1;
                    }
                    p.extradata = info;
                }
                CodecId::Ac3 | CodecId::Eac3 => {
                    if let Some(r) = meta_rate {
                        p.sample_rate = r;
                    }
                    if p.channels == 0 {
                        p.channels = if meta_stereo == Some(false) { 1 } else { 2 };
                    }
                }
                CodecId::PcmAlaw | CodecId::PcmMulaw => {
                    // The flags cannot express 8 kHz: trust the metadata when present.
                    if let Some(r) = meta_rate {
                        p.sample_rate = r;
                    }
                    p.bits_per_sample = 8;
                }
                CodecId::Speex => {
                    p.sample_rate = 16000;
                    p.channels = 1;
                }
                CodecId::Unknown => {
                    // Nellymoser variants carry fixed rates.
                    match p.codec_tag {
                        4 => p.sample_rate = 16000,
                        5 => p.sample_rate = 8000,
                        _ => {}
                    }
                }
                _ => {}
            }
            p.sample_fmt = match t.codec {
                CodecId::PcmU8 => Some(SampleFormat::U8),
                CodecId::PcmS16le | CodecId::PcmAlaw | CodecId::PcmMulaw => Some(SampleFormat::S16),
                _ => None,
            };
            if matches!(t.codec, CodecId::PcmS16le | CodecId::PcmU8) {
                p.block_align = p.channels as u32 * p.bits_per_sample / 8;
            }
        }
        // Container metadata.
        if let Some(d) = num("duration").filter(|d| *d > 0.0 && *d < 1e9) {
            self.duration_us = Some((d * 1e6).round() as i64);
        }
        const TECHNICAL: &[&str] = &[
            "duration",
            "width",
            "height",
            "videodatarate",
            "framerate",
            "videocodecid",
            "audiodatarate",
            "audiosamplerate",
            "audiosamplesize",
            "stereo",
            "audiocodecid",
            "filesize",
            "keyframes",
            "datasize",
            "videosize",
            "audiosize",
            "lasttimestamp",
            "lastkeyframetimestamp",
            "lastkeyframelocation",
            "totalframes",
            "totalduration",
            "totaldatarate",
            "bytelength",
            "canSeekToEnd",
            "hasVideo",
            "hasAudio",
            "hasMetadata",
            "hasKeyframes",
            "hasCuePoints",
            "audiodelay",
            "canseekontime",
            "starttime",
        ];
        if let Amf::Object(props) = &meta {
            for (k, v) in props {
                if TECHNICAL.contains(&k.as_str()) || k.is_empty() {
                    continue;
                }
                let text = match v {
                    Amf::String(s) => s.clone(),
                    Amf::Number(n) if n.fract() == 0.0 && n.abs() < 1e15 => format!("{}", *n as i64),
                    Amf::Number(n) => format!("{n}"),
                    Amf::Bool(b) => (*b as u8).to_string(),
                    _ => continue,
                };
                self.metadata.0.push((k.clone(), text));
            }
        }
        // Seek index from the `keyframes` object.
        let lists = meta.get("keyframes").map(|k| (k.get("filepositions"), k.get("times")));
        if let Some((Some(Amf::Array(pos)), Some(Amf::Array(times)))) = lists {
            let size = self.input.size().unwrap_or(u64::MAX);
            for (p, t) in pos.iter().zip(times.iter()) {
                if let (Some(p), Some(t)) = (p.as_f64(), t.as_f64()) {
                    if p >= self.data_start as f64 && (p as u64) < size && t >= 0.0 && t < 1e9 {
                        let t = (t * 1000.0).round() as i64;
                        self.index.push((t, p as u64, Clock { last: t as u32, before: t >> 32 << 32 }));
                    }
                }
            }
            self.index.sort();
            self.index.dedup();
        }
    }

    /// Duration from the timestamp of the last tag (via its back pointer).
    fn probe_duration(&mut self) -> Option<i64> {
        let size = self.input.size()?;
        if !self.input.is_seekable() || size < self.data_start + 15 {
            return None;
        }
        let (here, clock) = (self.input.tell(), self.clock);
        let found = (|| -> Result<Option<i64>> {
            self.input.seek(size - 4)?;
            let prev = self.input.read_u32be()? as u64;
            if prev < 11 || prev + 4 > size - self.data_start {
                return Ok(None);
            }
            self.input.seek(size - 4 - prev)?;
            let (ty, body, ts) = self.tag_header()?;
            if !matches!(ty & 0x1f, TAG_AUDIO | TAG_VIDEO) || body as u64 + 11 != prev {
                return Ok(None);
            }
            Ok(Some(ts))
        })();
        let _ = self.input.seek(here);
        self.clock = clock;
        let last_ms = found.ok().flatten()?;
        let first_ms = self.queue.iter().filter_map(|p| p.dts).min().unwrap_or(0);
        Some((last_ms - first_ms + self.video_duration.max(0)).max(0) * 1000)
    }

    /// Build the seek index by walking over every tag header of the file.
    fn scan_index(&mut self) -> Result<()> {
        self.input.seek(self.data_start)?;
        self.clock = Clock::default();
        let has_video = self.video.is_some();
        let mut last = i64::MIN;
        loop {
            let pos = self.input.tell();
            let (ty, size, ts) = match self.tag_header() {
                Ok(v) => v,
                Err(Error::Eof) => break,
                Err(e) => return Err(e),
            };
            let head = self.input.peek(size.min(8))?;
            let kind = ty & 0x1f;
            let point = if has_video {
                kind == TAG_VIDEO && {
                    let (parsed, _) = parse_video_tag(head);
                    // An empty frame slice here only means the peek was short.
                    matches!(parsed, Parsed::Frame(_, _, _, true))
                }
            } else {
                kind == TAG_AUDIO && ts > last
            };
            if point && ty & 0x20 == 0 {
                self.index.push((ts, pos, self.clock));
                last = ts;
            }
            if self.input.skip(size as u64 + 4).is_err() {
                break;
            }
        }
        self.index.sort();
        Ok(())
    }
}

pub fn open(mut input: Input, _opts: &Options) -> Result<Box<dyn Demuxer>> {
    let mut h = [0u8; 9];
    input.read_exact(&mut h).map_err(|_| Error::invalid("flv: truncated header"))?;
    if &h[..3] != b"FLV" {
        return Err(Error::invalid("flv: missing FLV signature"));
    }
    let flags = h[4];
    let offset = u32::from_be_bytes([h[5], h[6], h[7], h[8]]) as u64;
    if !(9..=1 << 20).contains(&offset) {
        return Err(Error::invalid("flv: bad header size"));
    }
    input.skip(offset - 9)?;
    // PreviousTagSize0
    if input.skip(4).is_err() {
        return Err(Error::invalid("flv: no tags"));
    }
    let data_start = input.tell();
    let mut d = FlvDemuxer {
        input,
        streams: Vec::new(),
        metadata: Metadata::new(),
        video: None,
        audio: None,
        scanning: true,
        queue: VecDeque::new(),
        meta: None,
        duration_us: None,
        index: Vec::new(),
        data_start,
        video_duration: 0,
        clock: Clock::default(),
    };
    // Read ahead until every announced stream showed up with its configuration.
    let (want_video, want_audio) = (flags & 1 != 0, flags & 4 != 0);
    let mut tags = 0usize;
    let mut bytes = 0usize;
    loop {
        match d.read_tag() {
            Ok(Some(p)) => {
                bytes += p.data.len();
                d.queue.push_back(p);
            }
            Ok(None) => {}
            Err(Error::Eof) => break,
            Err(e) => {
                if d.streams.is_empty() {
                    return Err(e);
                }
                break;
            }
        }
        tags += 1;
        let ready = d.video.as_ref().map_or(true, Track::ready) && d.audio.as_ref().map_or(true, Track::ready);
        let all_present = (!want_video || d.video.is_some()) && (!want_audio || d.audio.is_some());
        let any = d.video.is_some() || d.audio.is_some();
        // (and until each has a frame, whose time is where the stream starts; not for long,
        // a stream may stay silent)
        let started =
            tags >= 200 || (0..d.streams.len()).all(|i| d.queue.iter().any(|p| p.stream_index == i && p.pts.is_some()));
        if any && ready && all_present && started && (want_video || want_audio || tags >= 64) {
            break;
        }
        // A live source is not waited for longer than this for what it announced (or did
        // not announce): five seconds of the streams that are there.
        let times = || d.queue.iter().filter_map(|p| p.dts);
        let waited = times().max().unwrap_or(0) - times().min().unwrap_or(0);
        if tags >= 4000 || bytes > (32 << 20) || (any && ready && waited > 5000 && !d.input.is_seekable()) {
            break;
        }
    }
    d.scanning = false;
    if d.streams.is_empty() {
        return Err(Error::invalid("flv: no audio or video found"));
    }
    d.finalize_streams();
    for (i, st) in d.streams.iter_mut().enumerate() {
        st.start_time = d.queue.iter().find(|p| p.stream_index == i).and_then(Packet::pts_or_dts);
    }
    // Packets queued before the frame rate was known get their duration now.
    if d.video_duration > 0 {
        if let Some(v) = d.video.as_ref().map(|t| t.stream) {
            for p in d.queue.iter_mut().filter(|p| p.stream_index == v) {
                p.duration = d.video_duration;
            }
        }
    }
    if let Some(a) = d.audio.as_ref().filter(|t| t.codec == CodecId::Aac).map(|t| t.stream) {
        let rate = d.streams[a].params.sample_rate as i64;
        if rate > 0 {
            for p in d.queue.iter_mut().filter(|p| p.stream_index == a) {
                p.duration = samples_to_ms(1024, rate as u32);
            }
        }
    }
    if !d.input.is_seekable() {
        // Joining a live stream: its clock has been running for a while.
        for i in 0..d.streams.len() {
            d.streams[i].start_time = d.queue.iter().filter(|p| p.stream_index == i).filter_map(|p| p.pts).min();
        }
    }
    if d.duration_us.is_none() {
        d.duration_us = d.probe_duration();
    }
    Ok(Box::new(d))
}

impl Demuxer for FlvDemuxer {
    fn streams(&self) -> &[Stream] {
        &self.streams
    }
    fn metadata(&self) -> &Metadata {
        &self.metadata
    }
    fn duration(&self) -> Option<i64> {
        self.duration_us
    }
    fn read_packet(&mut self) -> Result<Packet> {
        if let Some(p) = self.queue.pop_front() {
            return Ok(p);
        }
        loop {
            if let Some(p) = self.read_tag()? {
                return Ok(p);
            }
        }
    }
    fn seek(&mut self, ts_us: i64) -> Result<()> {
        if !self.input.is_seekable() {
            return Err(Error::unsupported("flv: cannot seek in a non-seekable input"));
        }
        if self.index.is_empty() {
            self.scan_index()?;
        }
        let target = rescale(ts_us, Rational::MICROS, Rational::MILLIS);
        let i = self.index.partition_point(|&(t, ..)| t <= target);
        let (_, pos, clock) =
            self.index.get(i.saturating_sub(1)).copied().unwrap_or((0, self.data_start, Clock::default()));
        self.clock = clock;
        self.queue.clear();
        self.input.seek(pos)
    }
}

// ---------------------------------------------------------------------------------
// Muxer
// ---------------------------------------------------------------------------------

enum Config {
    /// Nothing to send.
    None,
    /// Sent already.
    Done,
    /// To be sent before the first frame (known up front).
    Ready(Vec<u8>),
    /// Derived from the first key frame.
    FromStream,
}

struct MuxTrack {
    video: bool,
    codec: CodecId,
    /// Enhanced FourCC, when the codec has no legacy id.
    fourcc: Option<[u8; 4]>,
    /// First byte of legacy audio tags.
    audio_flags: u8,
    conv: Option<ToMp4Form>,
    config: Config,
    extradata: Vec<u8>,
    channels: u16,
    time_base: Rational,
}

struct FlvMuxer {
    out: Output,
    tracks: Vec<MuxTrack>,
    /// Added to every timestamp so that the file starts at 0.
    offset: Option<i64>,
    /// Where the first packet is: `duration` counts from there (`-output_ts_offset`).
    first_ms: Option<i64>,
    end_ms: i64,
    /// Time stamp of the last video tag (the end-of-sequence tag repeats it).
    last_video_ms: i64,
    duration_pos: u64,
    filesize_pos: u64,
    body: Vec<u8>,
    /// `-flvflags no_duration_filesize`: no `duration` / `filesize` entries in `onMetaData`.
    no_duration_filesize: bool,
    /// `-flvflags no_sequence_end`
    no_sequence_end: bool,
    /// `-flvflags no_metadata`: no `onMetaData` tag at all.
    no_metadata: bool,
    /// `-flvflags add_keyframe_index`
    index: Option<KeyframeIndex>,
}

/// What `add_keyframe_index` puts into `onMetaData` when the file is complete.
#[derive(Default)]
struct KeyframeIndex {
    /// Where the first of its numbers is in the file.
    datasize: u64,
    /// Behind the count of the array of positions.
    positions: u64,
    /// Behind the count of the array of times.
    times: u64,
    /// Size of the script tag's body, and the end of the tag in the file.
    body_len: u32,
    end: u64,
    /// Position and time (ms) of the tag of every key frame.
    keys: Vec<(u64, i64)>,
    video_size: u64,
    audio_size: u64,
    last_ms: i64,
}

pub fn create(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    let (mut no_duration_filesize, mut no_sequence_end, mut no_metadata, mut index) = (false, false, false, false);
    for f in opts.get("flvflags").unwrap_or("").split(['+', '|', ',']).map(str::trim).filter(|f| !f.is_empty()) {
        match f {
            "no_duration_filesize" => no_duration_filesize = true,
            "no_sequence_end" => no_sequence_end = true,
            "no_metadata" => no_metadata = true,
            // The AAC sequence header is always taken from the stream when it is not known.
            "aac_seq_header_detect" => {}
            "add_keyframe_index" => index = true,
            other => return Err(Error::arg(format!("flv: unknown flvflags value '{other}'"))),
        }
    }
    Ok(Box::new(FlvMuxer {
        out,
        tracks: Vec::new(),
        offset: None,
        first_ms: None,
        end_ms: 0,
        last_video_ms: 0,
        duration_pos: 0,
        filesize_pos: 0,
        body: Vec::new(),
        no_duration_filesize,
        no_sequence_end,
        no_metadata,
        index: index.then(KeyframeIndex::default),
    }))
}

/// The numbers behind `datasize`.
const INDEX_NUMBERS: [&str; 5] =
    ["videosize", "audiosize", "lasttimestamp", "lastkeyframetimestamp", "lastkeyframelocation"];

/// Move the bytes `[from, to)` of a file `by` bytes towards its end.
fn move_tail(name: &str, from: u64, to: u64, by: u64) -> std::io::Result<()> {
    use std::io::{Read, Seek, SeekFrom, Write};
    let path = name.strip_prefix("file:").unwrap_or(name);
    let mut f = std::fs::OpenOptions::new().read(true).write(true).open(path)?;
    if !f.metadata()?.is_file() || f.metadata()?.len() != to {
        return Err(std::io::Error::other("unexpected output size"));
    }
    let mut buf = vec![0u8; 4 << 20];
    let mut end = to;
    while end > from {
        let n = (end - from).min(buf.len() as u64) as usize;
        end -= n as u64;
        f.seek(SeekFrom::Start(end))?;
        f.read_exact(&mut buf[..n])?;
        f.seek(SeekFrom::Start(end + by))?;
        f.write_all(&buf[..n])?;
    }
    f.flush()
}

fn amf_key(b: &mut Vec<u8>, k: &str) {
    b.extend_from_slice(&(k.len().min(65535) as u16).to_be_bytes());
    b.extend_from_slice(&k.as_bytes()[..k.len().min(65535)]);
}
fn amf_number(b: &mut Vec<u8>, k: &str, v: f64) {
    amf_key(b, k);
    b.push(0);
    b.extend_from_slice(&v.to_be_bytes());
}
fn amf_bool(b: &mut Vec<u8>, k: &str, v: bool) {
    amf_key(b, k);
    b.extend_from_slice(&[1, v as u8]);
}
fn amf_string(b: &mut Vec<u8>, k: &str, v: &str) {
    amf_key(b, k);
    b.push(2);
    amf_key(b, v);
}

impl FlvMuxer {
    fn write_tag(&mut self, kind: u8, ts: i64, body: &[u8]) -> Result<()> {
        if body.len() > MAX_TAG {
            return Err(Error::arg("flv: packet too large for an FLV tag (16 MiB limit)"));
        }
        // The field has 32 bits: a live stream starts over after 49.7 days.
        let ts = ts.max(0) as u32;
        let size = body.len() as u32;
        let head = [
            kind,
            (size >> 16) as u8,
            (size >> 8) as u8,
            size as u8,
            (ts >> 16) as u8,
            (ts >> 8) as u8,
            ts as u8,
            (ts >> 24) as u8,
            0,
            0,
            0,
        ];
        self.out.write(&head)?;
        self.out.write(body)?;
        self.out.put_u32be(size + 11)
    }

    /// Make room for the key frame index in the script tag at the front, and fill it in.
    fn write_index(&mut self, x: &KeyframeIndex) -> Result<()> {
        let end = self.out.tell();
        let n = x.keys.len() as u64;
        // each of the two arrays grows by a type byte and a double per key frame
        let grow = n * 18;
        let number = |v: f64| {
            let mut b = [0u8; 9];
            b[1..].copy_from_slice(&v.to_be_bytes());
            b
        };
        let mut b: Vec<u8> = Vec::with_capacity(grow as usize + 64);
        b.extend(x.keys.iter().flat_map(|k| number((k.0 + grow) as f64)));
        let between = {
            // the name of the second array and its marker
            let mut t = Vec::new();
            amf_key(&mut t, "times");
            t.push(10);
            t.extend_from_slice(&(n as u32).to_be_bytes());
            t
        };
        b.extend_from_slice(&between);
        b.extend(x.keys.iter().flat_map(|k| number(k.1 as f64 / 1000.0)));
        b.extend_from_slice(&[0, 0, 9, 0, 0, 9]);
        let body_len = x.body_len + grow as u32;
        b.extend_from_slice(&(body_len + 11).to_be_bytes());
        self.out.flush()?;
        if grow > 0 {
            if body_len as usize > MAX_TAG {
                return Err(Error::arg("flv: too many key frames for an index"));
            }
            move_tail(self.out.name(), x.end, end, grow)
                .map_err(|_| Error::unsupported("flv: add_keyframe_index needs a regular output file"))?;
        }
        self.out.seek(x.positions - 4)?;
        self.out.put_u32be(n as u32)?;
        self.out.write(&b)?;
        let last = x.keys.last().copied().unwrap_or((0, 0));
        let numbers = [
            (end - x.end) as f64,
            x.video_size as f64,
            x.audio_size as f64,
            x.last_ms as f64 / 1000.0,
            last.1 as f64 / 1000.0,
            if n > 0 { (last.0 + grow) as f64 } else { 0.0 },
        ];
        let mut at = x.datasize;
        for (k, v) in numbers.into_iter().enumerate() {
            self.out.seek(at)?;
            self.out.write(&v.to_be_bytes())?;
            // over the name of the next number and its type byte
            at += 8 + INDEX_NUMBERS.get(k).map_or(0, |name| 2 + name.len() as u64 + 1);
        }
        // the script tag is the first one, behind the 13 bytes of the file header
        self.out.seek(14)?;
        self.out.write(&body_len.to_be_bytes()[1..])?;
        self.out.seek(end + grow)
    }

    /// Send the codec configuration of track `i` as a sequence header tag.
    fn write_config(&mut self, i: usize, ts: i64, config: &[u8]) -> Result<()> {
        let t = &self.tracks[i];
        let mut body = Vec::with_capacity(config.len() + 16);
        let kind = if t.video { TAG_VIDEO } else { TAG_AUDIO };
        match (t.video, t.fourcc) {
            (true, Some(cc)) => {
                body.push(0x90);
                body.extend_from_slice(&cc);
            }
            (true, None) => body.extend_from_slice(&[0x17, 0, 0, 0, 0]),
            (false, Some(cc)) => {
                body.push(0x90);
                body.extend_from_slice(&cc);
            }
            (false, None) => body.extend_from_slice(&[t.audio_flags, 0]),
        }
        body.extend_from_slice(config);
        let multichannel = (!t.video && t.fourcc.is_some()).then(|| {
            // MultichannelConfig with an unspecified channel order.
            let mut m = vec![0x94];
            m.extend_from_slice(&t.fourcc.unwrap_or_default());
            m.extend_from_slice(&[0, t.channels.clamp(1, 255) as u8]);
            m
        });
        self.write_tag(kind, ts, &body)?;
        if let Some(m) = multichannel {
            self.write_tag(TAG_AUDIO, ts, &m)?;
        }
        self.tracks[i].config = Config::Done;
        Ok(())
    }
}

/// Strip an ADTS header; returns (AudioSpecificConfig, payload) when one was present.
pub(crate) fn strip_adts(data: &[u8]) -> Option<(Vec<u8>, &[u8])> {
    if data.len() < 7 || data[0] != 0xff || data[1] & 0xf6 != 0xf0 {
        return None;
    }
    let header = if data[1] & 1 == 0 { 9 } else { 7 };
    let object_type = (data[2] >> 6) + 1;
    let rate_idx = (data[2] >> 2) & 15;
    let channels = ((data[2] & 1) << 2) | (data[3] >> 6);
    let asc = vec![(object_type << 3) | (rate_idx >> 1), (rate_idx << 7) | (channels << 3)];
    data.get(header..).map(|p| (asc, p))
}

impl Muxer for FlvMuxer {
    fn time_base(&self, _stream: usize) -> Option<Rational> {
        Some(Rational::MILLIS)
    }
    fn write_header(&mut self, streams: &[Stream], metadata: &Metadata) -> Result<()> {
        let mut video: Option<&Stream> = None;
        let mut audio: Option<&Stream> = None;
        for s in streams {
            let p = &s.params;
            let slot = match p.media_type {
                MediaType::Video => &mut video,
                MediaType::Audio => &mut audio,
                other => return Err(Error::unsupported(format!("flv: {} streams are not supported", other.name()))),
            };
            if slot.is_some() {
                return Err(Error::unsupported("flv: at most one video and one audio stream"));
            }
            *slot = Some(s);
            let mut t = MuxTrack {
                video: p.media_type == MediaType::Video,
                codec: p.codec_id,
                fourcc: None,
                audio_flags: 0,
                conv: None,
                config: Config::None,
                extradata: p.extradata.clone(),
                channels: p.channels,
                time_base: s.time_base,
            };
            match p.codec_id {
                CodecId::H264 | CodecId::Hevc => {
                    if p.codec_id == CodecId::Hevc {
                        t.fourcc = Some(*b"hvc1");
                    }
                    let conv = ToMp4Form::new(p.codec_id, &p.extradata)?;
                    t.config = match conv.config() {
                        Some(c) => Config::Ready(c.to_vec()),
                        None => Config::FromStream,
                    };
                    t.conv = Some(conv);
                }
                CodecId::Av1 => {
                    t.fourcc = Some(*b"av01");
                    t.config = match av1::make_av1c(&p.extradata, &[]) {
                        Some(c) => Config::Ready(c),
                        None => Config::FromStream,
                    };
                }
                CodecId::Vp9 => {
                    t.fourcc = Some(*b"vp09");
                    t.config = if p.extradata.len() >= 8 && p.extradata[..4] == [1, 0, 0, 0] {
                        Config::Ready(p.extradata.clone())
                    } else {
                        Config::FromStream
                    };
                }
                CodecId::Vp8 => {
                    t.fourcc = Some(*b"vp08");
                    t.config = Config::Ready(Vec::new());
                }
                CodecId::Flv1 => {}
                CodecId::Aac => {
                    t.audio_flags = 0xaf;
                    t.config =
                        if p.extradata.is_empty() { Config::FromStream } else { Config::Ready(p.extradata.clone()) };
                }
                CodecId::Mp3 | CodecId::PcmS16le | CodecId::PcmU8 | CodecId::PcmAlaw | CodecId::PcmMulaw => {
                    let (fmt, bits16) = match p.codec_id {
                        CodecId::Mp3 if p.sample_rate == 8000 => (14, true),
                        CodecId::Mp3 => (2, true),
                        CodecId::PcmS16le => (3, true),
                        CodecId::PcmU8 => (3, false),
                        CodecId::PcmAlaw => (7, true),
                        _ => (8, true),
                    };
                    let rate = match p.sample_rate {
                        44100 => 3,
                        // (MP3 says its real rate itself)
                        48000 if fmt == 2 => 3,
                        22050 => 2,
                        11025 => 1,
                        5512 => 0,
                        8000 if matches!(fmt, 7 | 8 | 14) => 0,
                        other => {
                            return Err(Error::unsupported(format!(
                                "FLV does not support sample rate {other}, choose from (44100, 22050, 11025)\nAudio codec {} not compatible with flv",
                                p.codec_id
                            )))
                        }
                    };
                    if p.channels > 2 {
                        return Err(Error::unsupported("flv: more than two channels need AAC, AC-3, Opus or FLAC"));
                    }
                    t.audio_flags = (fmt << 4) | (rate << 2) | ((bits16 as u8) << 1) | (p.channels == 2) as u8;
                }
                CodecId::Speex => t.audio_flags = 0xb2,
                CodecId::Opus => {
                    t.fourcc = Some(*b"Opus");
                    t.config = Config::Ready(p.extradata.clone());
                }
                CodecId::Flac => {
                    t.fourcc = Some(*b"fLaC");
                    let e = &p.extradata;
                    let info = if e.starts_with(b"fLaC") && e.len() >= 42 { e[8..42].to_vec() } else { e.clone() };
                    if info.len() < 34 {
                        return Err(Error::arg("flv: FLAC needs its STREAMINFO as extradata"));
                    }
                    t.config = Config::Ready(info);
                }
                CodecId::Ac3 => {
                    t.fourcc = Some(*b"ac-3");
                    t.config = Config::Ready(Vec::new());
                }
                CodecId::Eac3 => {
                    t.fourcc = Some(*b"ec-3");
                    t.config = Config::Ready(Vec::new());
                }
                other => return Err(Error::unsupported(format!("flv: codec '{other}' is not supported"))),
            }
            self.tracks.push(t);
        }
        if self.tracks.is_empty() {
            return Err(Error::arg("flv: no streams"));
        }
        self.out.write(b"FLV\x01")?;
        self.out.put_u8((audio.is_some() as u8) << 2 | video.is_some() as u8)?;
        self.out.put_u32be(9)?;
        self.out.put_u32be(0)?;

        // onMetaData
        let mut b = vec![2];
        amf_key(&mut b, "onMetaData");
        b.push(8);
        let count_at = b.len();
        b.extend_from_slice(&[0; 4]);
        let mut count = 0u32;
        let codec_number = |t: &MuxTrack, legacy: f64| match t.fourcc {
            Some(cc) => u32::from_be_bytes(cc) as f64,
            None => legacy,
        };
        let mut duration_at = None;
        if !self.no_duration_filesize {
            amf_number(&mut b, "duration", 0.0);
            duration_at = Some(b.len() - 8);
            count += 1;
        }
        if let Some(s) = video {
            let p = &s.params;
            let t = self.tracks.iter().find(|t| t.video);
            amf_number(&mut b, "width", p.width as f64);
            amf_number(&mut b, "height", p.height as f64);
            amf_number(&mut b, "videodatarate", p.bit_rate as f64 / 1024.0);
            count += 3;
            if p.frame_rate.num > 0 && p.frame_rate.den > 0 {
                amf_number(&mut b, "framerate", p.frame_rate.as_f64());
                count += 1;
            }
            let legacy = if p.codec_id == CodecId::H264 { 7.0 } else { 2.0 };
            amf_number(&mut b, "videocodecid", t.map_or(legacy, |t| codec_number(t, legacy)));
            count += 1;
        }
        if let Some(s) = audio {
            let p = &s.params;
            let t = self.tracks.iter().find(|t| !t.video);
            amf_number(&mut b, "audiodatarate", p.bit_rate as f64 / 1024.0);
            amf_number(&mut b, "audiosamplerate", p.sample_rate as f64);
            amf_number(&mut b, "audiosamplesize", if p.codec_id == CodecId::PcmU8 { 8.0 } else { 16.0 });
            amf_bool(&mut b, "stereo", p.channels >= 2);
            let legacy = t.map_or(0.0, |t| (t.audio_flags >> 4) as f64);
            amf_number(&mut b, "audiocodecid", t.map_or(legacy, |t| codec_number(t, legacy)));
            count += 5;
        }
        for (k, v) in metadata.iter() {
            if k.eq_ignore_ascii_case("encoder")
                || k.eq_ignore_ascii_case("duration")
                || k.is_empty()
                || v.len() > 60000
            {
                continue;
            }
            amf_string(&mut b, k, v);
            count += 1;
        }
        // the muxing program, from the `encoder` tag (absent with -bitexact)
        if let Some(e) = metadata.get_ci("encoder").filter(|v| !v.is_empty() && v.len() < 256) {
            amf_string(&mut b, "encoder", e);
            count += 1;
        }
        let mut filesize_at = None;
        if !self.no_duration_filesize {
            amf_number(&mut b, "filesize", 0.0);
            filesize_at = Some(b.len() - 8);
            count += 1;
        }
        let mut places = [0usize; 3];
        if self.index.is_some() {
            amf_bool(&mut b, "hasVideo", video.is_some());
            amf_bool(&mut b, "hasKeyframes", true);
            amf_bool(&mut b, "hasAudio", audio.is_some());
            amf_bool(&mut b, "hasMetadata", true);
            amf_bool(&mut b, "canSeekToEnd", true);
            amf_number(&mut b, "datasize", 0.0);
            places[0] = b.len() - 8;
            for name in INDEX_NUMBERS {
                amf_number(&mut b, name, 0.0);
            }
            amf_key(&mut b, "keyframes");
            b.push(3);
            for (place, name) in [(1, "filepositions"), (2, "times")] {
                amf_key(&mut b, name);
                b.push(10);
                b.extend_from_slice(&[0; 4]);
                places[place] = b.len();
            }
            b.extend_from_slice(&[0, 0, 9]);
            count += 12;
        }
        b[count_at..count_at + 4].copy_from_slice(&count.to_be_bytes());
        b.extend_from_slice(&[0, 0, 9]);
        if !self.no_metadata {
            let tag_start = self.out.tell();
            self.duration_pos = duration_at.map_or(0, |at| tag_start + 11 + at as u64);
            self.filesize_pos = filesize_at.map_or(0, |at| tag_start + 11 + at as u64);
            self.write_tag(TAG_SCRIPT, 0, &b)?;
            if let Some(x) = &mut self.index {
                [x.datasize, x.positions, x.times] = places.map(|p| tag_start + 11 + p as u64);
                x.body_len = b.len() as u32;
                x.end = self.out.tell();
            }
        }

        // Sequence headers that are known up front.
        for i in 0..self.tracks.len() {
            if let Config::Ready(c) = std::mem::replace(&mut self.tracks[i].config, Config::Done) {
                self.write_config(i, 0, &c)?;
            } else if matches!(self.tracks[i].codec, CodecId::Flv1)
                || !self.tracks[i].video && self.tracks[i].fourcc.is_none() && self.tracks[i].codec != CodecId::Aac
            {
                self.tracks[i].config = Config::None;
            } else {
                self.tracks[i].config = Config::FromStream;
            }
        }
        Ok(())
    }

    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        let i = packet.stream_index;
        let Some(t) = self.tracks.get(i) else { return Err(Error::arg("flv: packet for an undeclared stream")) };
        if packet.data.is_empty() {
            return Ok(());
        }
        let tb = if packet.time_base.den != 0 { packet.time_base } else { t.time_base };
        let dts = packet.dts_or_pts().map_or(self.end_ms, |d| rescale(d, tb, Rational::MILLIS));
        let pts = packet.pts_or_dts().map_or(dts, |p| rescale(p, tb, Rational::MILLIS));
        let offset = *self.offset.get_or_insert(if dts < 0 { -dts } else { 0 });
        let ts = (dts + offset).max(0);
        self.first_ms.get_or_insert(ts);
        let cts = (pts - dts).clamp(-0x80_0000, 0x7f_ffff);
        let dur = rescale(packet.duration.max(0), tb, Rational::MILLIS);

        let video = t.video;
        let codec = t.codec;
        let fourcc = t.fourcc;
        let audio_flags = t.audio_flags;
        let mut payload: std::borrow::Cow<[u8]> = std::borrow::Cow::Borrowed(&packet.data);
        let mut key = packet.key;

        // Codec specific payload conversion and late configuration.
        match codec {
            CodecId::H264 | CodecId::Hevc => {
                let t = &mut self.tracks[i];
                let conv = t.conv.as_mut().ok_or_else(|| Error::arg("flv: write_header was not called"))?;
                let data = conv.convert(&packet.data)?;
                key = key || crate::nalu::packet_is_key(codec, &data, true, 4);
                if matches!(t.config, Config::FromStream) {
                    match conv.config().map(<[u8]>::to_vec) {
                        Some(c) => self.write_config(i, ts, &c)?,
                        None => return Ok(()), // nothing decodable before the parameter sets
                    }
                }
                if data.is_empty() {
                    return Ok(());
                }
                payload = std::borrow::Cow::Owned(data);
            }
            CodecId::Av1 => {
                if matches!(self.tracks[i].config, Config::FromStream) {
                    match av1::make_av1c(&[], &packet.data) {
                        Some(c) => self.write_config(i, ts, &c)?,
                        None => return Ok(()),
                    }
                }
            }
            CodecId::Vp9 => {
                if matches!(self.tracks[i].config, Config::FromStream) {
                    // vpcC built from the frame header: profile, level (unknown), 8 or 10 bit,
                    // 4:2:0 for even profiles and 4:4:4 for odd ones, unspecified colours.
                    let b = packet.data[0];
                    let profile = ((b >> 3) & 2) | ((b >> 5) & 1);
                    let depth = if profile >= 2 { 10 } else { 8 };
                    let chroma = if profile & 1 == 1 { 3 } else { 1 };
                    let c = [1, 0, 0, 0, profile, 10, (depth << 4) | (chroma << 1), 2, 2, 2, 0, 0];
                    self.write_config(i, ts, &c)?;
                }
            }
            CodecId::Aac => {
                let stripped = if self.tracks[i].extradata.is_empty() { strip_adts(&packet.data) } else { None };
                if matches!(self.tracks[i].config, Config::FromStream) {
                    match &stripped {
                        Some((asc, _)) => {
                            let asc = asc.clone();
                            self.write_config(i, ts, &asc)?;
                        }
                        None => {
                            return Err(Error::arg("flv: AAC needs an AudioSpecificConfig (extradata) or ADTS headers"))
                        }
                    }
                }
                if let Some((_, raw)) = stripped {
                    payload = std::borrow::Cow::Owned(raw.to_vec());
                }
            }
            _ => {}
        }

        let mut body = std::mem::take(&mut self.body);
        body.clear();
        let frame_type: u8 = if key { 1 } else { 2 };
        if video {
            match (codec, fourcc) {
                (CodecId::H264, _) => {
                    body.extend_from_slice(&[(frame_type << 4) | 7, 1, (cts >> 16) as u8, (cts >> 8) as u8, cts as u8]);
                }
                (CodecId::Hevc, Some(cc)) => {
                    body.push(0x80 | (frame_type << 4) | 1);
                    body.extend_from_slice(&cc);
                    body.extend_from_slice(&[(cts >> 16) as u8, (cts >> 8) as u8, cts as u8]);
                }
                (_, Some(cc)) => {
                    body.push(0x80 | (frame_type << 4) | 1);
                    body.extend_from_slice(&cc);
                }
                _ => body.push((frame_type << 4) | 2),
            }
        } else {
            match fourcc {
                Some(cc) => {
                    body.push(0x91);
                    body.extend_from_slice(&cc);
                }
                None if codec == CodecId::Aac => body.extend_from_slice(&[audio_flags, 1]),
                None => body.push(audio_flags),
            }
        }
        body.extend_from_slice(&payload);
        let at = self.out.tell();
        let r = self.write_tag(if video { TAG_VIDEO } else { TAG_AUDIO }, ts, &body);
        self.body = body;
        r?;
        if let Some(x) = &mut self.index {
            let size = self.out.tell() - at;
            if video {
                x.video_size += size;
                x.last_ms = x.last_ms.max(ts);
                if key {
                    x.keys.push((at, ts));
                }
            } else {
                x.audio_size += size;
            }
        }
        self.end_ms = self.end_ms.max(ts + if video { (pts - dts).max(0) } else { 0 } + dur);
        if video {
            self.last_video_ms = ts;
        }
        Ok(())
    }

    fn write_trailer(&mut self) -> Result<()> {
        // AVC end of sequence, as players of the format expect.
        if !self.no_sequence_end
            && self.tracks.iter().any(|t| t.codec == CodecId::H264 && matches!(t.config, Config::Done))
        {
            let ts = self.last_video_ms;
            self.write_tag(TAG_VIDEO, ts, &[0x17, 2, 0, 0, 0])?;
        }
        if let Some(x) = self.index.take().filter(|x| x.end > 0 && self.out.is_seekable()) {
            self.write_index(&x)?;
        }
        if self.out.is_seekable() && self.duration_pos > 0 && self.filesize_pos > 0 {
            let end = self.out.tell();
            self.out.seek(self.duration_pos)?;
            let length_ms = self.end_ms - self.first_ms.unwrap_or(0);
            self.out.write(&(length_ms as f64 / 1000.0).to_be_bytes())?;
            self.out.seek(self.filesize_pos)?;
            self.out.write(&(end as f64).to_be_bytes())?;
            self.out.seek(end)?;
        }
        self.out.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::SharedBuf;

    #[test]
    fn flvflags() {
        let mux = |flags: &str| -> Result<Vec<u8>> {
            let buf = SharedBuf::default();
            let mut o = Options::new();
            if !flags.is_empty() {
                o.set("flvflags", flags);
            }
            let mut m = create(buf.output(), &o)?;
            let mut p = fffmpeg_core::CodecParameters::audio(CodecId::Mp3, 44100, 2, fffmpeg_core::SampleFormat::S16);
            p.bit_rate = 128_000;
            m.write_header(&[Stream::new(0, p, Rational::MILLIS)], &Metadata::new())?;
            let mut pk = Packet::new(0, vec![0xff, 0xfb, 0x90, 0x00, 1, 2, 3]);
            pk.pts = Some(0);
            pk.time_base = Rational::MILLIS;
            m.write_packet(&pk)?;
            m.write_trailer()?;
            Ok(buf.take())
        };
        let has = |d: &[u8], needle: &[u8]| d.windows(needle.len()).any(|w| w == needle);
        let plain = mux("").unwrap();
        assert!(has(&plain, b"onMetaData") && has(&plain, b"duration") && has(&plain, b"filesize"));
        let trimmed = mux("no_duration_filesize").unwrap();
        assert!(has(&trimmed, b"onMetaData") && !has(&trimmed, b"duration") && !has(&trimmed, b"filesize"));
        assert!(!has(&mux("+no_metadata").unwrap(), b"onMetaData"));
        assert!(mux("nonsense").is_err());
    }

    #[test]
    fn amf_roundtrip() {
        let mut b = vec![2];
        amf_key(&mut b, "onMetaData");
        b.push(8);
        b.extend_from_slice(&3u32.to_be_bytes());
        amf_number(&mut b, "duration", 12.5);
        amf_bool(&mut b, "stereo", true);
        amf_string(&mut b, "title", "héllo");
        // nested object with a strict array
        amf_key(&mut b, "keyframes");
        b.push(3);
        amf_key(&mut b, "times");
        b.push(10);
        b.extend_from_slice(&2u32.to_be_bytes());
        for v in [0.0f64, 2.0] {
            b.push(0);
            b.extend_from_slice(&v.to_be_bytes());
        }
        b.extend_from_slice(&[0, 0, 9]);
        b.extend_from_slice(&[0, 0, 9]);
        let v = parse_amf(&b);
        assert_eq!(v[0], Amf::String("onMetaData".into()));
        let o = &v[1];
        assert_eq!(o.get("duration"), Some(&Amf::Number(12.5)));
        assert_eq!(o.get("stereo"), Some(&Amf::Bool(true)));
        assert_eq!(o.get("title"), Some(&Amf::String("héllo".into())));
        assert_eq!(
            o.get("keyframes").unwrap().get("times"),
            Some(&Amf::Array(vec![Amf::Number(0.0), Amf::Number(2.0)]))
        );
        // truncation at every length never panics
        for len in 0..b.len() {
            let _ = parse_amf(&b[..len]);
        }
        // absurd counts and deep nesting are bounded
        let _ = parse_amf(&[10, 0xff, 0xff, 0xff, 0xff, 0, 0]);
        let deep: Vec<u8> = std::iter::repeat([3u8, 0, 1, b'a']).take(100).flatten().collect();
        let _ = parse_amf(&deep);
    }

    fn pcm_stream() -> Stream {
        let mut p = CodecParameters::audio(CodecId::PcmS16le, 44100, 2, SampleFormat::S16);
        p.bits_per_sample = 16;
        Stream::new(0, p, Rational::new(1, 44100))
    }

    #[test]
    fn pcm_roundtrip_in_memory() {
        let buf = SharedBuf::default();
        let mut m = create(buf.output(), &Options::new()).unwrap();
        let mut meta = Metadata::new();
        meta.set("title", "T");
        m.write_header(&[pcm_stream()], &meta).unwrap();
        let mut sent = Vec::new();
        for i in 0..5i64 {
            let data: Vec<u8> = (0..4096u32).map(|x| (x as i64 * (i + 1)) as u8).collect();
            let mut p = Packet::new(0, data.clone());
            p.time_base = Rational::new(1, 44100);
            p.pts = Some(i * 1024);
            p.dts = Some(i * 1024);
            p.duration = 1024;
            p.key = true;
            m.write_packet(&p).unwrap();
            sent.push(data);
        }
        m.write_trailer().unwrap();
        let bytes = buf.take();
        assert_eq!(probe(&ProbeData { buf: &bytes, filename: "x" }), PROBE_MAX);
        let mut d = open(Input::from_memory(bytes, "mem"), &Options::new()).unwrap();
        assert_eq!(d.metadata().get("title"), Some("T"));
        let st = &d.streams()[0];
        assert_eq!(st.params.codec_id, CodecId::PcmS16le);
        assert_eq!((st.params.sample_rate, st.params.channels, st.params.block_align), (44100, 2, 4));
        for (i, data) in sent.iter().enumerate() {
            let p = d.read_packet().unwrap();
            assert_eq!(&p.data, data);
            assert_eq!(p.pts, Some((i as f64 * 1024.0 * 1000.0 / 44100.0).round() as i64));
            assert_eq!(p.duration, 23);
            assert!(p.key);
        }
        assert!(d.read_packet().unwrap_err().is_eof());
        // in-memory inputs are seekable: the index is built by scanning
        d.seek(60_000).unwrap();
        assert_eq!(d.read_packet().unwrap().pts, Some(46));
        assert!(d.duration().unwrap() > 90_000);
    }

    #[test]
    fn rejects_bad_input() {
        assert!(open(Input::from_memory(b"FLV".to_vec(), "m"), &Options::new()).is_err());
        assert!(open(Input::from_memory(b"FLV\x01\x05\0\0\0\x09\0\0\0\0".to_vec(), "m"), &Options::new()).is_err());
        // a tag that claims more data than the file has
        let mut b = b"FLV\x01\x01\0\0\0\x09\0\0\0\0".to_vec();
        b.extend_from_slice(&[9, 0xff, 0xff, 0xff, 0, 0, 0, 0, 0, 0, 0, 0x17]);
        assert!(open(Input::from_memory(b, "m"), &Options::new()).is_err());
        // a sample rate FLV has no code for (48 kHz MP3 is written with the code of 44.1 kHz)
        let mut m = create(SharedBuf::default().output(), &Options::new()).unwrap();
        let s = Stream::new(0, CodecParameters::audio(CodecId::Mp3, 48000, 2, SampleFormat::S16), Rational::MILLIS);
        assert!(m.write_header(&[s], &Metadata::new()).is_ok());
        let mut m = create(SharedBuf::default().output(), &Options::new()).unwrap();
        let s = Stream::new(0, CodecParameters::audio(CodecId::Mp3, 32000, 2, SampleFormat::S16), Rational::MILLIS);
        assert!(m.write_header(&[s], &Metadata::new()).is_err());
    }

    #[test]
    fn times_after_seven_weeks() {
        let mut c = Clock::default();
        let end = u32::MAX as i64 + 1;
        let times = [5, 0, u32::MAX - 20, 10, u32::MAX - 5, 30, 1 << 30, 7, u32::MAX - 1, 0];
        let want = [5, 0, end - 21, end + 10, end - 6, end + 30, end + (1 << 30), end + 7, end - 2, end];
        assert_eq!(times.map(|t| c.follow(t)), want);
        // as ffmpeg writes it
        let (mut c, end) = (Clock::default(), 1i64 << 31);
        assert_eq!(
            [9, (1 << 31) - 1, 4, (1 << 31) - 2, 8].map(|t| c.follow(t)),
            [9, end - 1, end + 4, end - 2, end + 8]
        );
    }

    #[test]
    fn adts() {
        // AAC-LC 44.1 kHz stereo, no CRC
        let frame = [0xff, 0xf1, 0x50, 0x80, 0x01, 0x3f, 0xfc, 0xaa, 0xbb];
        let (asc, raw) = strip_adts(&frame).unwrap();
        assert_eq!(asc, vec![0x12, 0x10]);
        assert_eq!(raw, &[0xaa, 0xbb]);
        assert!(strip_adts(&[0x21, 0x10, 0, 0, 0, 0, 0, 0]).is_none());
    }
}
