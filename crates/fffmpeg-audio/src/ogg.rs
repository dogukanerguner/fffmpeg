//! Ogg container (RFC 3533): demuxer and muxer for Vorbis, Opus, FLAC, Theora and Speex.
use crate::flac::{self, StreamInfo, STREAMINFO_SIZE};
use crate::util::{
    build_vorbis_comment, lace_xiph_headers, ogg_crc_update, parse_vorbis_comment, split_xiph_headers, VENDOR,
};
use fffmpeg_core::traits::Chapter;
use fffmpeg_core::{
    rescale, CodecId, CodecParameters, Demuxer, Error, Input, MediaType, Metadata, Muxer, Options, Output, Packet,
    PixelFormat, ProbeData, Rational, Result, SampleFormat, Stream,
};
use std::collections::VecDeque;

const FLAG_CONTINUED: u8 = 1;
const FLAG_BOS: u8 = 2;
const FLAG_EOS: u8 = 4;
/// Offset of STREAMINFO in the first Ogg FLAC packet: `0x7F "FLAC"`, version (2),
/// header packet count (2), `fLaC`, metadata block header (4).
const FLAC_INFO_OFFSET: usize = 17;
/// Upper bound for a single reassembled packet.
const MAX_PACKET: usize = 64 << 20;

/// Content probe.
pub fn probe(p: &ProbeData) -> u32 {
    if p.buf.len() >= 27 && &p.buf[..4] == b"OggS" && p.buf[4] == 0 && p.buf[5] <= 7 {
        100
    } else {
        0
    }
}

// ---------------------------------------------------------------------------------
// Pages
// ---------------------------------------------------------------------------------

struct Page {
    /// File offset of the capture pattern.
    pos: u64,
    /// Total size in bytes.
    len: usize,
    flags: u8,
    granule: i64,
    serial: u32,
    seq: u32,
    lacing: Vec<u8>,
    body: Vec<u8>,
}

fn page_crc(page: &[u8]) -> u32 {
    let crc = ogg_crc_update(0, &page[..22]);
    let crc = ogg_crc_update(crc, &[0; 4]);
    ogg_crc_update(crc, &page[26..])
}

/// Read the next valid page (capture pattern + CRC), skipping garbage. Stops looking
/// at `limit` (absolute offset of the last acceptable page start).
fn read_page(input: &mut Input, limit: u64) -> Result<Page> {
    loop {
        if input.tell() > limit {
            return Err(Error::Eof);
        }
        let head = input.peek(27)?;
        if head.len() < 27 {
            return Err(Error::Eof);
        }
        if &head[..4] == b"OggS" && head[4] == 0 {
            let nsegs = head[26] as usize;
            let table = input.peek(27 + nsegs)?;
            if table.len() < 27 + nsegs {
                return Err(Error::Eof);
            }
            let body_len: usize = table[27..].iter().map(|&b| b as usize).sum();
            let total = 27 + nsegs + body_len;
            let pos = input.tell();
            let page = input.peek(total)?;
            if page.len() == total {
                let stored = u32::from_le_bytes([page[22], page[23], page[24], page[25]]);
                if page_crc(page) == stored {
                    let out = Page {
                        pos,
                        len: total,
                        flags: page[5],
                        granule: i64::from_le_bytes(page[6..14].try_into().unwrap()),
                        serial: u32::from_le_bytes(page[14..18].try_into().unwrap()),
                        seq: u32::from_le_bytes(page[18..22].try_into().unwrap()),
                        lacing: page[27..27 + nsegs].to_vec(),
                        body: page[27 + nsegs..].to_vec(),
                    };
                    input.skip(total as u64)?;
                    return Ok(out);
                }
                fffmpeg_core::flog::damage("ogg", "CRC mismatch!");
            }
            // Truncated or damaged page: fall through and resynchronise behind it.
        }
        let buf = input.peek(1 << 16)?;
        if buf.len() < 28 {
            return Err(Error::Eof);
        }
        let step = buf[1..].windows(4).position(|w| w == b"OggS").map_or(buf.len() - 3, |i| i + 1);
        input.skip(step as u64)?;
    }
}

// ---------------------------------------------------------------------------------
// Codec mappings
// ---------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Vorbis,
    Opus,
    Flac,
    Theora,
    Speex,
    Unknown,
}

fn detect(packet: &[u8]) -> Kind {
    if packet.starts_with(b"\x01vorbis") && packet.len() >= 30 {
        Kind::Vorbis
    } else if packet.starts_with(b"OpusHead") && packet.len() >= 19 {
        Kind::Opus
    } else if packet.starts_with(b"\x7fFLAC") && packet.len() >= FLAC_INFO_OFFSET + STREAMINFO_SIZE {
        Kind::Flac
    } else if packet.starts_with(b"\x80theora") && packet.len() >= 42 {
        Kind::Theora
    } else if packet.starts_with(b"Speex   ") && packet.len() >= 80 {
        Kind::Speex
    } else {
        Kind::Unknown
    }
}

/// Samples (at 48 kHz) coded by an Opus packet, from its TOC byte.
pub fn opus_packet_samples(data: &[u8]) -> i64 {
    let Some(&toc) = data.first() else { return 0 };
    let config = toc >> 3;
    let frame = match config {
        0..=11 => [480, 960, 1920, 2880][(config & 3) as usize],
        12..=15 => [480, 960][(config & 1) as usize],
        _ => [120, 240, 480, 960][(config & 3) as usize],
    };
    let count = match toc & 3 {
        0 => 1,
        1 | 2 => 2,
        _ => (data.get(1).copied().unwrap_or(0) & 0x3f) as i64,
    };
    frame * count
}

/// Block flags of the modes of a Vorbis setup header.
///
/// The mode list sits at the very end of the header (`[6 bit count - 1]`, then per
/// mode `[1 bit block flag][16 bit window type = 0][16 bit transform type = 0][8 bit
/// mapping]`, then the framing bit), so it is read backwards from the framing bit
/// instead of parsing the codebooks, floors and residues in front of it.
fn vorbis_mode_flags(setup: &[u8]) -> Option<Vec<bool>> {
    let bit = |i: usize| (setup[i >> 3] >> (i & 7)) & 1;
    let bits = |start: usize, n: usize| (0..n).fold(0u32, |v, i| v | ((bit(start + i) as u32) << i));
    // The framing bit is the last set bit of the packet.
    let last_byte = setup.iter().rposition(|&b| b != 0)?;
    let framing = last_byte * 8 + (7 - setup[last_byte].leading_zeros() as usize);
    let mut flags_rev = Vec::new();
    let mut best: Option<usize> = None;
    for n in 1..=64usize {
        let Some(start) = framing.checked_sub(41 * n) else { break };
        // window type and transform type must be zero
        if bits(start + 1, 16) != 0 || bits(start + 17, 16) != 0 {
            break;
        }
        flags_rev.push(bit(start) != 0);
        if start >= 6 && bits(start - 6, 6) as usize == n - 1 {
            best = Some(n);
        }
    }
    let n = best?;
    Some(flags_rev[..n].iter().rev().copied().collect())
}

/// Per logical stream state of the demuxer.
struct Logical {
    serial: u32,
    kind: Kind,
    /// Index in the demuxer's stream list (`None`: ignored stream).
    index: Option<usize>,
    headers: Vec<Vec<u8>>,
    /// Header packets still expected (`usize::MAX`: until the first audio frame, FLAC).
    headers_left: usize,
    /// End offset of the page that completed the headers.
    headers_end: u64,
    partial: Vec<u8>,
    in_packet: bool,
    next_seq: Option<u32>,
    /// End timestamp of the last packet, in stream time base units.
    next_ts: Option<i64>,
    /// Added to every timestamp (chained streams continue the timeline).
    ts_offset: i64,
    eos: bool,
    /// After a seek: drop packets that end at or before this timestamp.
    skip_before: Option<i64>,
    /// After a seek: drop video packets up to the next keyframe.
    need_key: bool,
    // codec specifics
    time_base: Rational,
    vorbis_blocks: [u32; 2],
    vorbis_modes: Vec<bool>,
    vorbis_prev: Option<u32>,
    pre_skip: i64,
    speex_packet: i64,
    theora_shift: u32,
    theora_new: bool,
    flac_info: Option<StreamInfo>,
    params: Option<CodecParameters>,
    tags: Metadata,
}

impl Logical {
    fn new(serial: u32, kind: Kind) -> Logical {
        Logical {
            serial,
            kind,
            index: None,
            headers: Vec::new(),
            headers_left: match kind {
                Kind::Vorbis | Kind::Theora => 3,
                Kind::Opus | Kind::Speex => 2,
                Kind::Flac => usize::MAX,
                Kind::Unknown => 0,
            },
            headers_end: 0,
            partial: Vec::new(),
            in_packet: false,
            next_seq: None,
            next_ts: None,
            ts_offset: 0,
            eos: false,
            skip_before: None,
            need_key: false,
            time_base: Rational::new(1, 1),
            vorbis_blocks: [0; 2],
            vorbis_modes: Vec::new(),
            vorbis_prev: None,
            pre_skip: 0,
            speex_packet: 0,
            theora_shift: 0,
            theora_new: true,
            flac_info: None,
            params: None,
            tags: Metadata::new(),
        }
    }

    /// Consume a header packet. Returns true when the packet was a header.
    fn take_header(&mut self, packet: &[u8]) -> Result<bool> {
        if self.headers_left == 0 {
            return Ok(false);
        }
        if self.kind == Kind::Flac && !self.headers.is_empty() && self.headers_left == usize::MAX {
            if packet.first() == Some(&0xff) {
                self.headers_left = 0;
                self.finish_headers()?;
                return Ok(false);
            }
        } else {
            self.headers_left -= 1;
        }
        if self.kind == Kind::Flac && self.headers.is_empty() {
            // 0x7F "FLAC" major minor [header packets u16be] "fLaC" [block header] STREAMINFO
            let count = u16::from_be_bytes([packet[7], packet[8]]) as usize;
            self.headers_left = if count == 0 { usize::MAX } else { count };
        }
        self.headers.push(packet.to_vec());
        if self.headers_left == 0 {
            self.finish_headers()?;
        }
        Ok(true)
    }

    /// All headers are in: derive the stream parameters.
    fn finish_headers(&mut self) -> Result<()> {
        let bad = |what: &str| Error::invalid(format!("Ogg: malformed {what} header"));
        let h = &self.headers;
        let le32 = |d: &[u8], o: usize| u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]]);
        let be24 = |d: &[u8], o: usize| u32::from_be_bytes([0, d[o], d[o + 1], d[o + 2]]);
        match self.kind {
            Kind::Vorbis => {
                let id = &h[0];
                let (channels, rate) = (id[11], le32(id, 12));
                if rate == 0 || channels == 0 {
                    return Err(bad("Vorbis"));
                }
                let (b0, b1) = (id[28] & 15, id[28] >> 4);
                if !(6..=13).contains(&b0) || !(6..=13).contains(&b1) || b0 > b1 {
                    return Err(bad("Vorbis"));
                }
                self.vorbis_blocks = [1 << b0, 1 << b1];
                if h.len() >= 3 {
                    self.vorbis_modes = vorbis_mode_flags(&h[2]).unwrap_or_default();
                    if h[1].starts_with(b"\x03vorbis") {
                        let _ = parse_vorbis_comment(&h[1][7..], &mut self.tags);
                    }
                }
                let mut p = CodecParameters::audio(CodecId::Vorbis, rate, channels as u16, SampleFormat::F32);
                p.bit_rate = (le32(id, 20) as i32).max(0) as u64;
                let refs: Vec<&[u8]> = h.iter().map(|v| v.as_slice()).collect();
                p.extradata = lace_xiph_headers(&refs);
                self.time_base = Rational::new(1, rate as i64);
                self.params = Some(p);
            }
            Kind::Opus => {
                let id = &h[0];
                let channels = id[9];
                if channels == 0 {
                    return Err(bad("Opus"));
                }
                self.pre_skip = u16::from_le_bytes([id[10], id[11]]) as i64;
                if h.len() >= 2 && h[1].starts_with(b"OpusTags") {
                    let _ = parse_vorbis_comment(&h[1][8..], &mut self.tags);
                }
                let mut p = CodecParameters::audio(CodecId::Opus, 48000, channels as u16, SampleFormat::F32);
                p.initial_padding = self.pre_skip as u32;
                p.extradata = id.clone();
                self.time_base = Rational::new(1, 48000);
                self.params = Some(p);
            }
            Kind::Flac => {
                let info = StreamInfo::parse(&h[0][FLAC_INFO_OFFSET..])?;
                if info.sample_rate == 0 {
                    return Err(bad("FLAC"));
                }
                for block in &h[1..] {
                    if block.len() > 4 && block[0] & 0x7f == 4 {
                        let _ = parse_vorbis_comment(&block[4..], &mut self.tags);
                    }
                }
                self.time_base = Rational::new(1, info.sample_rate as i64);
                self.params = Some(flac::format::codec_parameters(&info));
                self.flac_info = Some(info);
            }
            Kind::Theora => {
                let id = &h[0];
                let version = be24(id, 7);
                let (width, height) = (be24(id, 14) as usize, be24(id, 17) as usize);
                let (frn, frd) = (
                    u32::from_be_bytes([id[22], id[23], id[24], id[25]]),
                    u32::from_be_bytes([id[26], id[27], id[28], id[29]]),
                );
                if width == 0 || height == 0 || frn == 0 || frd == 0 {
                    return Err(bad("Theora"));
                }
                let (parn, pard) = (be24(id, 30), be24(id, 33));
                self.theora_shift = (((id[40] & 3) as u32) << 3) | (id[41] >> 5) as u32;
                self.theora_new = version >= 0x030201;
                let fmt = match (id[41] >> 3) & 3 {
                    2 => PixelFormat::Yuv422p,
                    3 => PixelFormat::Yuv444p,
                    _ => PixelFormat::Yuv420p,
                };
                if h.len() >= 2 && h[1].starts_with(b"\x81theora") {
                    let _ = parse_vorbis_comment(&h[1][7..], &mut self.tags);
                }
                let mut p = CodecParameters::video(CodecId::Theora, width, height, fmt);
                p.frame_rate = Rational::new(frn as i64, frd as i64);
                if parn > 0 && pard > 0 {
                    p.sar = Rational::new(parn as i64, pard as i64);
                }
                p.bit_rate = be24(id, 37) as u64;
                let refs: Vec<&[u8]> = h.iter().map(|v| v.as_slice()).collect();
                p.extradata = lace_xiph_headers(&refs);
                self.time_base = Rational::new(frd as i64, frn as i64);
                self.params = Some(p);
            }
            Kind::Speex => {
                let id = &h[0];
                let (rate, channels) = (le32(id, 36), le32(id, 48));
                let (frame, per_packet) = (le32(id, 56), le32(id, 64).max(1));
                if rate == 0 || rate > 192_000 || channels == 0 || channels > 2 || frame > 8192 || per_packet > 64 {
                    return Err(bad("Speex"));
                }
                self.speex_packet = (frame * per_packet) as i64;
                if h.len() >= 2 {
                    let _ = parse_vorbis_comment(&h[1], &mut self.tags);
                }
                let mut p = CodecParameters::audio(CodecId::Speex, rate, channels as u16, SampleFormat::S16);
                p.frame_size = self.speex_packet as u32;
                p.bit_rate = (le32(id, 52) as i32).max(0) as u64;
                p.extradata = id.clone();
                self.time_base = Rational::new(1, rate as i64);
                self.params = Some(p);
            }
            Kind::Unknown => {}
        }
        Ok(())
    }

    /// Duration of a data packet in time base units.
    fn packet_duration(&mut self, data: &[u8]) -> i64 {
        match self.kind {
            Kind::Vorbis => {
                let Some(&first) = data.first() else { return 0 };
                if first & 1 != 0 || self.vorbis_modes.is_empty() {
                    return 0;
                }
                let n = self.vorbis_modes.len();
                let mode_bits = usize::BITS - (n - 1).leading_zeros();
                let mode = ((first >> 1) as usize) & ((1usize << mode_bits) - 1);
                let flag = self.vorbis_modes.get(mode).copied().unwrap_or(false);
                let bs = self.vorbis_blocks[flag as usize];
                let dur = self.vorbis_prev.map_or(0, |p| (p + bs) / 4);
                self.vorbis_prev = Some(bs);
                dur as i64
            }
            Kind::Opus => opus_packet_samples(data),
            Kind::Flac => flac::parse_frame_header(data).map_or(0, |h| h.block_size as i64),
            Kind::Speex => self.speex_packet,
            Kind::Theora => 1,
            Kind::Unknown => 0,
        }
    }

    /// End timestamp (time base units) of the last packet completed on a page with
    /// granule position `g`.
    fn granule_to_ts(&self, g: i64) -> i64 {
        match self.kind {
            Kind::Opus => g - self.pre_skip,
            Kind::Theora => {
                let key = g >> self.theora_shift;
                let delta = g & ((1i64 << self.theora_shift) - 1);
                key + delta + if self.theora_new { 0 } else { 1 }
            }
            _ => g,
        }
    }

    fn is_key(&self, data: &[u8]) -> bool {
        match self.kind {
            Kind::Theora => data.first().is_some_and(|b| b & 0x40 == 0),
            _ => true,
        }
    }

    /// How much audio before a seek target the decoder needs to converge.
    fn preroll(&self) -> i64 {
        match self.kind {
            Kind::Opus => 3840,
            Kind::Vorbis => self.vorbis_blocks[1] as i64,
            _ => 0,
        }
    }

    /// Forget everything that depends on the read position.
    fn reset_position(&mut self) {
        self.partial.clear();
        self.in_packet = false;
        self.next_seq = None;
        self.next_ts = None;
        self.vorbis_prev = None;
    }
}

pub struct OggDemuxer {
    input: Input,
    chapters: Vec<Chapter>,
    streams: Vec<Stream>,
    metadata: Metadata,
    logical: Vec<Logical>,
    queue: VecDeque<Packet>,
    /// First byte after the header pages.
    data_start: u64,
    opened: bool,
}

/// The time in a `CHAPTERxxx` comment, `HH:MM:SS.mmm`, in microseconds.
fn chapter_time(v: &str) -> Option<i64> {
    let mut parts = v.trim().splitn(3, ':');
    let (h, m) = (parts.next()?.parse::<u32>().ok()?, parts.next()?.parse::<u32>().ok()?);
    let (s, frac) = parts.next()?.split_once('.').unwrap_or((v.rsplit(':').next()?, "0"));
    let s = s.parse::<u32>().ok()?;
    let millis = frac.get(..frac.len().min(3))?.parse::<u32>().ok()? * [100, 100, 10, 1][frac.len().min(3)];
    Some((((h as i64 * 60 + m as i64) * 60 + s as i64) * 1000 + millis as i64) * 1000)
}

/// Take the chapters out of a stream's comments (`CHAPTER001=00:01:02.500`,
/// `CHAPTER001NAME=title`). Each lasts until the next one starts.
fn take_chapters(tags: &mut Metadata) -> Vec<Chapter> {
    let number = |k: &str| -> Option<(u32, bool)> {
        let k = k.to_ascii_uppercase();
        let rest = k.strip_prefix("CHAPTER")?;
        let (digits, name) = rest.strip_suffix("NAME").map_or((rest, false), |d| (d, true));
        (digits.len() == 3 && digits.bytes().all(|c| c.is_ascii_digit())).then_some(())?;
        Some((digits.parse().ok()?, name))
    };
    let mut found: Vec<(u32, Chapter)> = Vec::new();
    for (k, v) in tags.iter() {
        if let (Some((n, false)), Some(start_us)) = (number(k), chapter_time(v)) {
            found.push((n, Chapter { start_us, end_us: start_us, title: String::new() }));
        }
    }
    if found.is_empty() {
        return Vec::new();
    }
    tags.0.retain(|(k, v)| match number(k) {
        Some((n, name)) => {
            let chapter = found.iter_mut().find(|(i, _)| *i == n);
            match chapter {
                Some((_, c)) if name => c.title = v.clone(),
                Some(_) => {}
                None => return true,
            }
            false
        }
        None => true,
    });
    found.sort_by_key(|(_, c)| c.start_us);
    let mut chapters: Vec<Chapter> = found.into_iter().map(|(_, c)| c).collect();
    for i in 1..chapters.len() {
        chapters[i - 1].end_us = chapters[i].start_us;
    }
    chapters
}

/// Demuxer factory.
pub fn open(input: Input, _opts: &Options) -> Result<Box<dyn Demuxer>> {
    let mut d = OggDemuxer {
        input,
        chapters: Vec::new(),
        streams: Vec::new(),
        metadata: Metadata::new(),
        logical: Vec::new(),
        queue: VecDeque::new(),
        data_start: 0,
        opened: false,
    };
    // Read pages until the headers of every stream are complete.
    let mut pages = 0;
    loop {
        let page = match read_page(&mut d.input, u64::MAX) {
            Ok(p) => p,
            Err(Error::Eof) if !d.logical.is_empty() => break,
            Err(Error::Eof) => return Err(Error::invalid("not an Ogg file")),
            Err(e) => return Err(e),
        };
        d.handle_page(page)?;
        pages += 1;
        let known = d.logical.iter().filter(|l| l.kind != Kind::Unknown).count();
        if known > 0 && d.logical.iter().all(|l| l.kind == Kind::Unknown || l.params.is_some()) {
            break;
        }
        if pages > 20_000 {
            break;
        }
    }
    // Build the stream list in order of appearance.
    let mut next = 0;
    let mut remap: Vec<(usize, usize)> = Vec::new();
    for l in d.logical.iter_mut() {
        let Some(params) = l.params.clone() else {
            l.kind = Kind::Unknown;
            l.index = None;
            continue;
        };
        if let Some(old) = l.index {
            remap.push((old, next));
        }
        l.index = Some(next);
        let mut st = Stream::new(next, params, l.time_base);
        st.id = l.serial as u64;
        st.metadata = l.tags.clone();
        let chapters = take_chapters(&mut st.metadata);
        if d.chapters.is_empty() {
            d.chapters = chapters;
        }
        d.streams.push(st);
        d.data_start = d.data_start.max(l.headers_end);
        next += 1;
    }
    if d.streams.is_empty() {
        return Err(Error::invalid("Ogg: no supported stream found"));
    }
    // (The comments stay with their streams: as in ffmpeg, an Ogg file has no tags of
    // its own, so `-map_metadata 0:s:0` is what carries them to another container.)
    // Packets queued while reading headers carry provisional stream numbers.
    d.opened = true;
    let queued = std::mem::take(&mut d.queue);
    for mut p in queued {
        if let Some(&(_, new)) = remap.iter().find(|(old, _)| *old == p.stream_index) {
            p.stream_index = new;
            d.queue.push_back(p);
        }
    }
    d.find_durations();
    // (the last chapter ends with the file)
    let end = d.streams.iter().filter_map(|s| Some(rescale(s.duration?, s.time_base, Rational::MICROS))).max();
    if let (Some(c), Some(end)) = (d.chapters.last_mut(), end) {
        c.end_us = c.end_us.max(end);
    }
    Ok(Box::new(d))
}

impl OggDemuxer {
    fn handle_page(&mut self, page: Page) -> Result<()> {
        let li =
            match self.logical.iter().position(|l| l.serial == page.serial && !(l.eos && page.flags & FLAG_BOS != 0)) {
                Some(i) => i,
                None if page.flags & FLAG_BOS != 0 => {
                    // The identification packet is the only packet of a BOS page.
                    let first_len = page
                        .lacing
                        .iter()
                        .position(|&l| l < 255)
                        .map_or(page.body.len(), |i| page.lacing[..=i].iter().map(|&l| l as usize).sum());
                    let kind = detect(&page.body[..first_len.min(page.body.len())]);
                    if !self.opened {
                        let mut l = Logical::new(page.serial, kind);
                        // Stream indexes are provisional until `open` finishes.
                        l.index = Some(self.logical.iter().filter(|x| x.kind != Kind::Unknown).count());
                        if kind == Kind::Unknown {
                            l.index = None;
                        }
                        self.logical.push(l);
                        self.logical.len() - 1
                    } else {
                        // A chained stream: continue an ended stream of the same codec.
                        let Some(i) = self
                            .logical
                            .iter()
                            .position(|l| l.kind == kind && l.eos && l.index.is_some() && kind != Kind::Unknown)
                        else {
                            return Ok(());
                        };
                        let old = &self.logical[i];
                        let mut l = Logical::new(page.serial, kind);
                        l.index = old.index;
                        l.ts_offset = old.next_ts.unwrap_or(old.ts_offset).max(0);
                        self.logical[i] = l;
                        i
                    }
                }
                None => return Ok(()),
            };
        let l = &mut self.logical[li];
        if l.kind == Kind::Unknown {
            return Ok(());
        }
        // Lost pages: the pending packet cannot be completed.
        if l.next_seq.is_some_and(|s| s != page.seq) {
            l.reset_position();
        }
        l.next_seq = Some(page.seq.wrapping_add(1));
        let mut skip_first = false;
        if page.flags & FLAG_CONTINUED != 0 {
            skip_first = !l.in_packet;
        } else if l.in_packet {
            l.partial.clear();
            l.in_packet = false;
        }
        // Reassemble packets from the lacing values.
        let mut packets: Vec<Vec<u8>> = Vec::new();
        let mut off = 0usize;
        let mut seg_start = 0usize;
        for &lace in &page.lacing {
            off += lace as usize;
            if lace < 255 {
                let chunk = &page.body[seg_start..off];
                seg_start = off;
                if skip_first {
                    skip_first = false;
                    continue;
                }
                if l.partial.len() + chunk.len() > MAX_PACKET {
                    l.partial.clear();
                    l.in_packet = false;
                    continue;
                }
                l.partial.extend_from_slice(chunk);
                l.in_packet = false;
                packets.push(std::mem::take(&mut l.partial));
            }
        }
        if seg_start < page.body.len() || page.lacing.last() == Some(&255) {
            // The last packet continues on the next page.
            if !skip_first && l.partial.len() + (page.body.len() - seg_start) <= MAX_PACKET {
                l.partial.extend_from_slice(&page.body[seg_start..]);
                l.in_packet = true;
            }
        }
        // Headers first, then timestamps for the data packets.
        let mut data: Vec<(Vec<u8>, i64)> = Vec::with_capacity(packets.len());
        for p in packets {
            if l.params.is_none() || l.headers_left > 0 {
                if l.headers.is_empty() && detect(&p) != l.kind {
                    l.kind = Kind::Unknown;
                    l.index = None;
                    return Ok(());
                }
                match l.take_header(&p) {
                    Ok(true) => {
                        if l.params.is_some() {
                            l.headers_end = page.pos + page.len as u64;
                        }
                        continue;
                    }
                    Ok(false) => {
                        if l.headers_end == 0 {
                            l.headers_end = page.pos;
                        }
                    }
                    Err(e) => {
                        if self.opened {
                            l.kind = Kind::Unknown;
                            return Ok(());
                        }
                        return Err(e);
                    }
                }
            }
            if l.params.is_none() {
                continue;
            }
            // In-band header repeats (odd first byte in Vorbis, header bit in Theora) carry no media.
            let skip = match l.kind {
                Kind::Vorbis => p.first().is_some_and(|b| b & 1 != 0),
                Kind::Theora => p.first().is_some_and(|b| b & 0x80 != 0),
                Kind::Opus => p.starts_with(b"OpusHead") || p.starts_with(b"OpusTags"),
                _ => false,
            };
            if skip {
                continue;
            }
            let dur = l.packet_duration(&p);
            data.push((p, dur));
        }
        if page.flags & FLAG_EOS != 0 {
            l.eos = true;
        }
        if data.is_empty() {
            return Ok(());
        }
        let total: i64 = data.iter().map(|d| d.1).sum();
        let end = (page.granule >= 0).then(|| l.granule_to_ts(page.granule) + l.ts_offset);
        let mut ts = match (l.next_ts, end) {
            (Some(t), _) => Some(t),
            (None, Some(e)) => Some(e - total),
            (None, None) => None,
        };
        let Some(index) = l.index else { return Ok(()) };
        let time_base = l.time_base;
        let audio_kind = matches!(l.kind, Kind::Opus | Kind::Vorbis | Kind::Flac | Kind::Speex);
        let last = data.len() - 1;
        for (i, (bytes, mut dur)) in data.into_iter().enumerate() {
            let mut discard = 0u32;
            if let (Some(t), Some(e)) = (ts, end) {
                // End trimming: the final granule position may cut the last packet short.
                if i == last && page.flags & FLAG_EOS != 0 && t + dur > e {
                    let kept = (e - t).max(0);
                    if audio_kind {
                        discard = (dur - kept).clamp(0, u32::MAX as i64) as u32;
                    }
                    dur = kept;
                }
            }
            let key = l.is_key(&bytes);
            if let (Some(limit), Some(t)) = (l.skip_before, ts) {
                if t + dur <= limit {
                    ts = Some(t + dur);
                    continue;
                }
                l.skip_before = None;
            }
            if l.need_key {
                if !key {
                    ts = ts.map(|t| t + dur);
                    continue;
                }
                l.need_key = false;
            }
            self.queue.push_back(Packet {
                stream_index: index,
                data: bytes,
                pts: ts,
                dts: ts,
                duration: dur,
                time_base,
                key,
                pos: Some(page.pos),
                discard_padding: discard,
                ..Default::default()
            });
            ts = ts.map(|t| t + dur);
        }
        // The granule position is authoritative for where the page ends.
        l.next_ts = end.or(ts);
        Ok(())
    }

    /// Stream durations from the last granule positions in the file.
    fn find_durations(&mut self) {
        let (Some(size), true) = (self.input.size(), self.input.is_seekable()) else { return };
        let here = self.input.tell();
        let mut tail = 64u64 << 10;
        let mut found = vec![None; self.streams.len()];
        loop {
            let from = size.saturating_sub(tail).max(self.data_start);
            if self.input.seek(from).is_err() {
                break;
            }
            while let Ok(page) = read_page(&mut self.input, u64::MAX) {
                if page.granule < 0 {
                    continue;
                }
                if let Some(l) = self.logical.iter().find(|l| l.serial == page.serial) {
                    if let Some(i) = l.index {
                        // ffmpeg reports the granule position itself for Opus (the
                        // pre-skip counts into the stream duration).
                        let extra = if l.kind == Kind::Opus { l.pre_skip } else { 0 };
                        found[i] = Some(l.granule_to_ts(page.granule) + l.ts_offset + extra);
                    }
                }
            }
            if found.iter().all(|f| f.is_some()) || from == self.data_start || tail >= (4 << 20) {
                break;
            }
            tail *= 8;
        }
        for (st, f) in self.streams.iter_mut().zip(found) {
            if let Some(end) = f {
                st.duration = Some(end.max(0));
                st.start_time = Some(0);
            }
        }
        let _ = self.input.seek(here);
    }

    /// Bisect for the last page of logical stream `li` that ends at or before `target`
    /// (stream time base units). Returns the offset to resume reading from and where that
    /// page ends.
    fn bisect(&mut self, li: usize, target: i64) -> Result<(u64, i64)> {
        let size = self.input.size().unwrap_or(u64::MAX);
        let serial = self.logical[li].serial;
        let (mut lo, mut hi) = (self.data_start, size);
        let mut best = (self.data_start, i64::MIN);
        for _ in 0..64 {
            if hi <= lo {
                break;
            }
            let mid = lo + (hi - lo) / 2;
            self.input.seek(mid)?;
            let mut hit = None;
            loop {
                match read_page(&mut self.input, hi.saturating_sub(1)) {
                    Ok(p) if p.serial == serial && p.granule >= 0 && p.pos < hi => {
                        hit = Some(p);
                        break;
                    }
                    Ok(p) if p.pos >= hi => break,
                    Ok(_) => continue,
                    Err(Error::Eof) => break,
                    Err(e) => return Err(e),
                }
            }
            match hit {
                Some(p) if self.logical[li].granule_to_ts(p.granule) + self.logical[li].ts_offset <= target => {
                    best = (p.pos, self.logical[li].granule_to_ts(p.granule) + self.logical[li].ts_offset);
                    lo = p.pos + p.len as u64;
                }
                _ => hi = mid,
            }
        }
        Ok(best)
    }
}

impl Demuxer for OggDemuxer {
    fn chapters(&self) -> &[Chapter] {
        &self.chapters
    }
    fn streams(&self) -> &[Stream] {
        &self.streams
    }
    fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    fn read_packet(&mut self) -> Result<Packet> {
        loop {
            if let Some(p) = self.queue.pop_front() {
                return Ok(p);
            }
            let page = read_page(&mut self.input, u64::MAX)?;
            self.handle_page(page)?;
        }
    }

    fn seek(&mut self, ts_us: i64) -> Result<()> {
        if !self.input.is_seekable() {
            return Err(Error::unsupported("cannot seek in a non-seekable Ogg stream"));
        }
        // Video decides where to land (keyframes); otherwise the first stream.
        let si = self.streams.iter().position(|s| s.media_type() == MediaType::Video).unwrap_or(0);
        let Some(li) = self.logical.iter().position(|l| l.index == Some(si)) else {
            return Err(Error::invalid("Ogg: stream vanished"));
        };
        let ref_tb = self.logical[li].time_base;
        let mut target = rescale(ts_us.max(0), Rational::MICROS, ref_tb);
        if let Some(d) = self.streams[si].duration {
            // Seeking past the end lands on the last packet.
            target = target.min(d - 1).max(0);
        }
        let (mut pos, mut page_start) = self.bisect(li, target)?;
        if self.logical[li].kind == Kind::Theora {
            // Find the keyframe the target frame depends on and seek again to it.
            self.input.seek(pos)?;
            let serial = self.logical[li].serial;
            let mut key_frame = None;
            while let Ok(p) = read_page(&mut self.input, u64::MAX) {
                if p.serial != serial || p.granule < 0 {
                    continue;
                }
                let l = &self.logical[li];
                if l.granule_to_ts(p.granule) + l.ts_offset > target {
                    let key_count = p.granule >> l.theora_shift;
                    key_frame = Some(key_count - if l.theora_new { 1 } else { 0 } + l.ts_offset);
                    break;
                }
            }
            if let Some(k) = key_frame {
                if k <= target {
                    target = k.max(0);
                    (pos, page_start) = self.bisect(li, target)?;
                }
            }
        }
        // Other streams may have data for the target on earlier pages: start at the
        // earliest position any stream needs.
        for i in 0..self.logical.len() {
            if i != li && self.logical[i].index.is_some() {
                let t = rescale(target, ref_tb, self.logical[i].time_base) - self.logical[i].preroll();
                pos = pos.min(self.bisect(i, t.max(0))?.0);
            }
        }
        self.input.seek(pos)?;
        self.queue.clear();
        let alone = self.logical.len() == 1;
        for (i, l) in self.logical.iter_mut().enumerate() {
            l.reset_position();
            let t = if i == li { target } else { rescale(target, ref_tb, l.time_base) };
            // Everything that ends before the target (minus decoder pre-roll) is dropped.
            // (a lone stream is delivered from the start of its page, as by ffmpeg)
            l.skip_before = Some(if alone { page_start } else { t - l.preroll() });
            l.need_key = l.kind == Kind::Theora;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------
// Muxer
// ---------------------------------------------------------------------------------

struct OutStream {
    kind: Kind,
    serial: u32,
    seq: u32,
    /// Unit of the granule position (frames for Theora).
    time_base: Rational,
    headers: Vec<Vec<u8>>,
    // page being assembled
    lacing: Vec<u8>,
    body: Vec<u8>,
    continued: bool,
    /// Granule of the last packet completed in the page, -1 = none.
    page_granule: i64,
    page_start_ts: Option<i64>,
    bos_pending: bool,
    last_granule: i64,
    /// End timestamp of the last packet (fallback for packets without pts).
    next_ts: i64,
    /// Media packets written so far.
    packets: u64,
    pre_skip: i64,
    speex_packet: i64,
    theora_shift: u32,
    theora_new: bool,
    theora_key_count: i64,
}

pub struct OggMuxer {
    out: Output,
    chapters: Vec<Chapter>,
    streams: Vec<OutStream>,
    /// Target payload size of a page.
    page_size: usize,
    /// Maximum duration of a page in microseconds.
    page_duration: i64,
    serial_offset: Option<u32>,
    header_written: bool,
}

/// Muxer factory. Options: `page_duration` (microseconds, default 1 s), `page_size`
/// (target payload bytes, default 4096), `serial_offset` (first serial number;
/// random when not given).
pub fn create(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(OggMuxer {
        out,
        chapters: Vec::new(),
        streams: Vec::new(),
        page_size: opts.get_parsed::<usize>("page_size")?.unwrap_or(4096).clamp(1, 65025),
        page_duration: opts.get_parsed::<i64>("page_duration")?.unwrap_or(1_000_000).max(0),
        serial_offset: opts.get_parsed("serial_offset")?,
        header_written: false,
    }))
}

/// The comments of a stream, as ffmpeg collects them: the stream's own tags, then the
/// container's that the stream does not have.
fn comment_tags(stream: &Stream, metadata: &Metadata) -> Metadata {
    let mut tags = stream.metadata.clone();
    for (k, v) in metadata.iter() {
        if tags.get_ci(k).is_none() {
            tags.0.push((k.to_string(), v.to_string()));
        }
    }
    tags
}

impl OggMuxer {
    fn write_page(out: &mut Output, st: &mut OutStream, mut flags: u8, granule: i64) -> Result<()> {
        if st.continued {
            flags |= FLAG_CONTINUED;
        }
        if st.bos_pending {
            flags |= FLAG_BOS;
            st.bos_pending = false;
        }
        let mut page = Vec::with_capacity(27 + st.lacing.len() + st.body.len());
        page.extend_from_slice(b"OggS");
        page.push(0);
        page.push(flags);
        page.extend_from_slice(&granule.to_le_bytes());
        page.extend_from_slice(&st.serial.to_le_bytes());
        page.extend_from_slice(&st.seq.to_le_bytes());
        page.extend_from_slice(&[0; 4]);
        page.push(st.lacing.len() as u8);
        page.extend_from_slice(&st.lacing);
        page.extend_from_slice(&st.body);
        let crc = ogg_crc_update(0, &page);
        page[22..26].copy_from_slice(&crc.to_le_bytes());
        out.write(&page)?;
        st.seq = st.seq.wrapping_add(1);
        // A page that ends inside a packet makes the next one a continuation.
        st.continued = st.lacing.last() == Some(&255);
        st.lacing.clear();
        st.body.clear();
        st.page_granule = -1;
        st.page_start_ts = None;
        Ok(())
    }

    /// Append one packet to the stream's current page, emitting full pages.
    fn add_packet(out: &mut Output, st: &mut OutStream, data: &[u8], granule: i64) -> Result<()> {
        let mut rest = data;
        loop {
            if st.lacing.len() == 255 {
                let g = st.page_granule;
                Self::write_page(out, st, 0, g)?;
            }
            let room = 255 - st.lacing.len();
            let full = (rest.len() / 255).min(room);
            st.lacing.extend(std::iter::repeat(255u8).take(full));
            st.body.extend_from_slice(&rest[..full * 255]);
            rest = &rest[full * 255..];
            if rest.len() < 255 && st.lacing.len() < 255 {
                st.lacing.push(rest.len() as u8);
                st.body.extend_from_slice(rest);
                break;
            }
        }
        st.page_granule = granule;
        st.last_granule = granule;
        Ok(())
    }

    fn flush_page(out: &mut Output, st: &mut OutStream, flags: u8) -> Result<()> {
        if st.lacing.is_empty() && flags & FLAG_EOS == 0 {
            return Ok(());
        }
        let g = if st.lacing.is_empty() { st.last_granule } else { st.page_granule };
        Self::write_page(out, st, flags, g)
    }
}

impl Muxer for OggMuxer {
    fn set_chapters(&mut self, chapters: &[Chapter]) {
        self.chapters = chapters.to_vec();
    }
    fn write_header(&mut self, streams: &[Stream], metadata: &Metadata) -> Result<()> {
        if streams.is_empty() {
            return Err(Error::arg("ogg muxer: no streams"));
        }
        let seed = self.serial_offset.unwrap_or_else(|| {
            let t =
                std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
            (t ^ (t >> 29) ^ ((std::process::id() as u64) << 16)).wrapping_mul(0x9e37_79b9_7f4a_7c15) as u32 >> 1
        });
        for (i, s) in streams.iter().enumerate() {
            let p = &s.params;
            let mut tags = comment_tags(s, metadata);
            if matches!(p.codec_id, CodecId::Vorbis | CodecId::Opus | CodecId::Theora | CodecId::Speex) {
                for (n, c) in self.chapters.iter().enumerate().take(1000) {
                    let ms = c.start_us.max(0) / 1000;
                    let (h, m, s) = (ms / 3_600_000, ms / 60_000 % 60, ms / 1000 % 60);
                    let time = format!("{h:02}:{m:02}:{s:02}.{:03}", ms % 1000);
                    tags.0.push((format!("CHAPTER{n:03}"), time));
                    if !c.title.is_empty() {
                        tags.0.push((format!("CHAPTER{n:03}NAME"), c.title.clone()));
                    }
                }
            }
            let bad = |m: &str| Error::arg(format!("ogg muxer: stream {i}: {m}"));
            let mut st = OutStream {
                kind: Kind::Unknown,
                serial: seed.wrapping_add(i as u32),
                seq: 0,
                time_base: Rational::new(1, p.sample_rate.max(1) as i64),
                headers: Vec::new(),
                lacing: Vec::new(),
                body: Vec::new(),
                continued: false,
                page_granule: -1,
                page_start_ts: None,
                bos_pending: true,
                last_granule: 0,
                next_ts: 0,
                pre_skip: 0,
                speex_packet: 0,
                theora_shift: 0,
                theora_new: true,
                theora_key_count: 0,
                packets: 0,
            };
            match p.codec_id {
                CodecId::Vorbis | CodecId::Theora => {
                    let (magic, name): (&[u8], &str) = if p.codec_id == CodecId::Vorbis {
                        (b"\x03vorbis", "Vorbis")
                    } else {
                        (b"\x81theora", "Theora")
                    };
                    let parts = split_xiph_headers(&p.extradata)
                        .map_err(|_| bad(&format!("{name} needs Xiph-laced extradata")))?;
                    if parts.len() != 3
                        || detect(parts[0]) != if p.codec_id == CodecId::Vorbis { Kind::Vorbis } else { Kind::Theora }
                    {
                        return Err(bad(&format!("invalid {name} headers")));
                    }
                    let mut comment = parts[1].to_vec();
                    if !tags.is_empty() {
                        // Keep the encoder's vendor string, replace the tags.
                        let mut old = Metadata::new();
                        let vendor = parts[1]
                            .get(7..)
                            .and_then(|d| parse_vorbis_comment(d, &mut old).ok())
                            .unwrap_or_else(|| VENDOR.to_string());
                        comment = magic.to_vec();
                        comment.extend_from_slice(&build_vorbis_comment(&vendor, &tags));
                        if p.codec_id == CodecId::Vorbis {
                            comment.push(1);
                        }
                    }
                    st.headers = vec![parts[0].to_vec(), comment, parts[2].to_vec()];
                    if p.codec_id == CodecId::Vorbis {
                        st.kind = Kind::Vorbis;
                        let rate = u32::from_le_bytes([parts[0][12], parts[0][13], parts[0][14], parts[0][15]]);
                        st.time_base = Rational::new(1, rate.max(1) as i64);
                    } else {
                        st.kind = Kind::Theora;
                        let id = parts[0];
                        let frn = u32::from_be_bytes([id[22], id[23], id[24], id[25]]);
                        let frd = u32::from_be_bytes([id[26], id[27], id[28], id[29]]);
                        if frn == 0 || frd == 0 {
                            return Err(bad("invalid Theora frame rate"));
                        }
                        st.time_base = Rational::new(frd as i64, frn as i64);
                        st.theora_shift = (((id[40] & 3) as u32) << 3) | (id[41] >> 5) as u32;
                        st.theora_new = u32::from_be_bytes([0, id[7], id[8], id[9]]) >= 0x030201;
                    }
                }
                CodecId::Opus => {
                    let head = if detect(&p.extradata) == Kind::Opus {
                        p.extradata.clone()
                    } else {
                        if p.channels == 0 || p.channels > 2 {
                            return Err(bad("Opus needs an OpusHead in extradata"));
                        }
                        let mut h = b"OpusHead\x01".to_vec();
                        h.push(p.channels as u8);
                        h.extend_from_slice(&(p.initial_padding.min(65535) as u16).to_le_bytes());
                        h.extend_from_slice(&(if p.sample_rate > 0 { p.sample_rate } else { 48000 }).to_le_bytes());
                        h.extend_from_slice(&[0, 0, 0]);
                        h
                    };
                    st.pre_skip = u16::from_le_bytes([head[10], head[11]]) as i64;
                    let mut tags_packet = b"OpusTags".to_vec();
                    tags_packet.extend_from_slice(&build_vorbis_comment(VENDOR, &tags));
                    st.headers = vec![head, tags_packet];
                    st.kind = Kind::Opus;
                    st.time_base = Rational::new(1, 48000);
                }
                CodecId::Flac => {
                    let info = flac::streaminfo_bytes(&p.extradata)
                        .ok_or_else(|| bad("FLAC needs STREAMINFO in extradata"))?;
                    let parsed = StreamInfo::parse(info)?;
                    if parsed.sample_rate == 0 {
                        return Err(bad("invalid FLAC STREAMINFO"));
                    }
                    let mut first = b"\x7fFLAC\x01\x00\x00\x01fLaC\x00\x00\x00\x22".to_vec();
                    first.extend_from_slice(info);
                    let vc = build_vorbis_comment(VENDOR, &tags);
                    let mut second = vec![0x84];
                    second.extend_from_slice(&(vc.len().min(0xff_ffff) as u32).to_be_bytes()[1..]);
                    second.extend_from_slice(&vc);
                    st.headers = vec![first, second];
                    st.kind = Kind::Flac;
                    st.time_base = Rational::new(1, parsed.sample_rate as i64);
                }
                CodecId::Speex => {
                    if detect(&p.extradata) != Kind::Speex {
                        return Err(bad("Speex needs its header packet in extradata"));
                    }
                    let id = &p.extradata;
                    let le32 = |o: usize| u32::from_le_bytes([id[o], id[o + 1], id[o + 2], id[o + 3]]);
                    if le32(36) == 0 {
                        return Err(bad("invalid Speex header"));
                    }
                    st.speex_packet = (le32(56) as i64) * (le32(64).max(1) as i64);
                    st.headers = vec![id[..80].to_vec(), build_vorbis_comment(VENDOR, &tags)];
                    st.kind = Kind::Speex;
                    st.time_base = Rational::new(1, le32(36) as i64);
                }
                other => return Err(bad(&format!("codec '{other}' cannot be stored in Ogg"))),
            }
            self.streams.push(st);
        }
        // Identification pages first (video before audio), then the remaining headers.
        let mut order: Vec<usize> = (0..self.streams.len()).collect();
        order.sort_by_key(|&i| self.streams[i].kind != Kind::Theora);
        for &i in &order {
            let st = &mut self.streams[i];
            let first = st.headers[0].clone();
            Self::add_packet(&mut self.out, st, &first, 0)?;
            Self::flush_page(&mut self.out, st, 0)?;
        }
        for &i in &order {
            let st = &mut self.streams[i];
            for h in st.headers.clone().iter().skip(1) {
                Self::add_packet(&mut self.out, st, h, 0)?;
            }
            Self::flush_page(&mut self.out, st, 0)?;
            st.last_granule = 0;
        }
        self.header_written = true;
        Ok(())
    }

    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        if !self.header_written {
            return Err(Error::arg("ogg muxer: write_header was not called"));
        }
        let (page_size, page_duration) = (self.page_size, self.page_duration);
        let Some(st) = self.streams.get_mut(packet.stream_index) else {
            return Err(Error::arg("ogg muxer: packet for an unknown stream"));
        };
        let tb = st.time_base;
        let mut pts = packet.pts.or(packet.dts).map_or(st.next_ts, |t| rescale(t, packet.time_base, tb));
        let mut dur = rescale(packet.duration.max(0), packet.time_base, tb);
        if st.kind == Kind::Opus {
            // Sources with a coarse clock (Matroska: 1 ms) cannot place Opus packets on the
            // sample grid: within their rounding error, continue where the previous packet
            // ended (the first one at -pre_skip) and take lengths from the packets.
            const SLACK: i64 = 96;
            let expect = if st.packets == 0 { -st.pre_skip } else { st.next_ts };
            if (pts - expect).abs() <= SLACK {
                pts = expect;
            }
            let nominal = opus_packet_samples(&packet.data);
            if packet.discard_padding > 0 {
                dur = (nominal - packet.discard_padding as i64).max(0);
            } else if nominal > 0 && (dur - nominal).abs() <= SLACK {
                dur = nominal;
            }
        }
        st.packets += 1;
        if dur == 0 {
            dur = match st.kind {
                Kind::Opus => opus_packet_samples(&packet.data),
                Kind::Flac => flac::parse_frame_header(&packet.data).map_or(0, |h| h.block_size as i64),
                Kind::Speex => st.speex_packet,
                Kind::Theora => 1,
                _ => 0,
            };
        }
        let end = pts + dur;
        st.next_ts = end;
        let granule = match st.kind {
            Kind::Opus => end + st.pre_skip,
            Kind::Theora => {
                let count = pts + if st.theora_new { 1 } else { 0 };
                let key = packet.data.first().map_or(packet.key, |b| b & 0x40 == 0);
                if key || st.theora_key_count == 0 || count - st.theora_key_count >= (1i64 << st.theora_shift) {
                    st.theora_key_count = count;
                }
                (st.theora_key_count << st.theora_shift) | (count - st.theora_key_count).max(0)
            }
            _ => end,
        }
        .max(0);
        // Start a new page when this one is full enough.
        let needed = packet.data.len() / 255 + 1;
        let page_us = st.page_start_ts.map_or(0, |s| rescale(end - s, tb, Rational::MICROS));
        let keyframe_page = st.kind == Kind::Theora && packet.data.first().is_some_and(|b| b & 0x40 == 0);
        if !st.lacing.is_empty()
            && (st.lacing.len() + needed > 255
                || st.body.len() >= page_size
                || page_us > page_duration
                || keyframe_page)
        {
            Self::flush_page(&mut self.out, st, 0)?;
        }
        if st.page_start_ts.is_none() {
            st.page_start_ts = Some(pts);
        }
        Self::add_packet(&mut self.out, st, &packet.data, granule)
    }

    fn write_trailer(&mut self) -> Result<()> {
        if !self.header_written {
            return Err(Error::arg("ogg muxer: write_header was not called"));
        }
        for st in self.streams.iter_mut() {
            Self::flush_page(&mut self.out, st, FLAG_EOS)?;
        }
        self.out.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flac::codec_tests::{decode, encode};
    use crate::util::testutil::{ffmpeg, ffprobe, have, synth, TempDir};

    fn read_all(d: &mut dyn Demuxer) -> Vec<Packet> {
        let mut v = Vec::new();
        loop {
            match d.read_packet() {
                Ok(p) => v.push(p),
                Err(e) => {
                    assert!(e.is_eof(), "{e}");
                    return v;
                }
            }
        }
    }

    fn mux_file(path: &str, streams: &[Stream], packets: &[Packet], meta: &Metadata, opts: &Options) {
        let mut m = create(Output::create(path).unwrap(), opts).unwrap();
        m.write_header(streams, meta).unwrap();
        for p in packets {
            m.write_packet(p).unwrap();
        }
        m.write_trailer().unwrap();
    }

    #[test]
    fn chapters_in_comments() {
        let mut tags = Metadata::new();
        for (k, v) in [
            ("title", "T"),
            ("CHAPTER001", "00:01:02.500"),
            ("chapter000", "00:00:00.000"),
            ("CHAPTER001NAME", "Two"),
            ("CHAPTER002", "nonsense"),
            ("CHAPTERS", "2"),
        ] {
            tags.0.push((k.to_string(), v.to_string()));
        }
        let c = take_chapters(&mut tags);
        assert_eq!(c.len(), 2);
        assert_eq!((c[0].start_us, c[0].end_us, c[0].title.as_str()), (0, 62_500_000, ""));
        assert_eq!((c[1].start_us, c[1].title.as_str()), (62_500_000, "Two"));
        // what is no chapter stays a comment
        let left: Vec<&str> = tags.iter().map(|(k, _)| k).collect();
        assert_eq!(left, ["title", "CHAPTER002", "CHAPTERS"]);
        for bad in ["", ":", "1:2", "a:b:c", "1:2:3.x", "1:2:3.\u{e9}\u{e9}", "99999999999:0:0"] {
            assert_eq!(chapter_time(bad), None, "{bad}");
        }
        assert_eq!(chapter_time("0:0:1.5"), Some(1_500_000));
    }

    #[test]
    fn opus_toc_durations() {
        assert_eq!(opus_packet_samples(&[0xfc]), 960); // CELT 20 ms, one frame
        assert_eq!(opus_packet_samples(&[0x78 | 1]), 2 * 960); // hybrid 20 ms x 2
        assert_eq!(opus_packet_samples(&[0x03, 5]), 5 * 480); // SILK 10 ms x 5
        assert_eq!(opus_packet_samples(&[]), 0);
    }

    #[test]
    fn flac_in_ogg_roundtrip() {
        let dir = TempDir::new("ogg-flac");
        let pcm = synth(2, 150_000, 44100, 16);
        let enc = encode(&pcm, 44100, 16, 5, 0, 4096);
        let st = Stream::new(0, enc.params.clone(), Rational::new(1, 44100));
        let mut meta = Metadata::new();
        meta.set("title", "Ogg FLAC");
        meta.set("artist", "Tester");
        let path = dir.path("a.oga");
        mux_file(&path, &[st], &enc.packets, &meta, &Options::new());
        let mut d = open(Input::open(&path).unwrap(), &Options::new()).unwrap();
        assert_eq!(d.streams().len(), 1);
        assert_eq!(d.streams()[0].params.codec_id, CodecId::Flac);
        assert_eq!(d.streams()[0].params.extradata, enc.params.extradata);
        assert_eq!(d.streams()[0].duration, Some(150_000));
        // as in ffmpeg the comments belong to the stream, the file has no tags of its own
        assert_eq!(d.streams()[0].metadata.get_ci("title"), Some("Ogg FLAC"));
        assert!(d.metadata().is_empty());
        let packets = read_all(d.as_mut());
        assert_eq!(packets.len(), enc.packets.len());
        for (a, b) in packets.iter().zip(&enc.packets) {
            assert_eq!(a.data, b.data);
            assert_eq!(a.pts, b.pts);
            assert_eq!(a.duration, b.duration);
        }
        assert_eq!(decode(&d.streams()[0].params, &packets), pcm);
        // Seeking: the first packet after a seek starts at or before the target.
        for target in [100_000i64, 0, 149_000, 33_333, 5_000_000] {
            d.seek(target * 1_000_000 / 44100).unwrap();
            let p = d.read_packet().unwrap();
            let t = target.min(149_999);
            assert!(p.pts.unwrap() <= t, "seek {target}: landed at {:?}", p.pts);
            assert!(t - p.pts.unwrap() < 3 * 4096, "seek {target}: landed too early at {:?}", p.pts);
            let orig = enc.packets.iter().find(|q| q.pts == p.pts).expect("pts of a real frame");
            assert_eq!(orig.data, p.data);
        }
        if have("ffmpeg") {
            let out = dir.path("dec.pcm");
            ffmpeg(&["-i", &path, "-f", "s16le", &out]);
            let got = std::fs::read(&out).unwrap();
            let mut expect = Vec::new();
            for i in 0..pcm[0].len() {
                for c in &pcm {
                    expect.extend_from_slice(&(c[i] as i16).to_le_bytes());
                }
            }
            assert!(got == expect, "ffmpeg decodes our Ogg FLAC differently");
            let info = ffprobe(&[
                "-show_entries",
                "stream=codec_name,duration:stream_tags=title:format_tags=title",
                "-of",
                "default=nw=1",
                &path,
            ]);
            assert!(info.contains("codec_name=flac"), "{info}");
            assert!(info.to_lowercase().contains("title=ogg flac"), "{info}");
        }
    }

    #[test]
    fn large_packets_span_pages() {
        // Packets larger than a page (255 * 255 bytes) and exact multiples of 255.
        let dir = TempDir::new("ogg-big");
        let mut params = CodecParameters::audio(CodecId::Opus, 48000, 2, SampleFormat::F32);
        params.extradata = b"OpusHead\x01\x02\x38\x01\x80\xbb\x00\x00\x00\x00\x00".to_vec();
        params.initial_padding = 312;
        let st = Stream::new(0, params, Rational::new(1, 48000));
        let sizes = [10usize, 255, 510, 70_000, 2, 1, 65025, 130_050, 254, 256, 200_000, 3];
        let mut packets = Vec::new();
        let mut pts = -312i64;
        for (i, &n) in sizes.iter().enumerate() {
            let mut data: Vec<u8> = (0..n).map(|j| (j * 7 + i * 13) as u8).collect();
            if let Some(b) = data.first_mut() {
                *b = 0xfc;
            }
            let mut p = Packet::new(0, data);
            p.pts = Some(pts);
            p.dts = Some(pts);
            p.duration = 960;
            p.time_base = Rational::new(1, 48000);
            p.key = true;
            pts += 960;
            packets.push(p);
        }
        let path = dir.path("big.opus");
        mux_file(&path, &[st], &packets, &Metadata::new(), &Options::new());
        let mut d = open(Input::open(&path).unwrap(), &Options::new()).unwrap();
        assert_eq!(d.streams()[0].params.initial_padding, 312);
        let got = read_all(d.as_mut());
        assert_eq!(got.len(), packets.len());
        for (a, b) in got.iter().zip(&packets) {
            assert_eq!(a.data, b.data);
            assert_eq!(a.pts, b.pts, "pts");
        }
        // like ffmpeg, the stream's duration is the final granule position (pre-skip included)
        assert_eq!(d.streams()[0].duration, Some(pts + 312));
    }

    #[test]
    fn multiplexed_streams_and_damage() {
        let dir = TempDir::new("ogg-multi");
        let a = encode(&synth(2, 60_000, 44100, 16), 44100, 16, 3, 0, 4096);
        let b = encode(&synth(1, 40_000, 22050, 16), 22050, 16, 3, 0, 4096);
        let streams = [
            Stream::new(0, a.params.clone(), Rational::new(1, 44100)),
            Stream::new(1, b.params.clone(), Rational::new(1, 22050)),
        ];
        let mut packets: Vec<Packet> = a.packets.clone();
        packets.extend(b.packets.iter().cloned().map(|mut p| {
            p.stream_index = 1;
            p
        }));
        packets.sort_by(|x, y| {
            let tx = rescale(x.pts.unwrap(), x.time_base, Rational::MICROS);
            let ty = rescale(y.pts.unwrap(), y.time_base, Rational::MICROS);
            tx.cmp(&ty)
        });
        let path = dir.path("multi.ogg");
        let mut opts = Options::new();
        opts.set("serial_offset", "1000");
        mux_file(&path, &streams, &packets, &Metadata::new(), &opts);
        let mut d = open(Input::open(&path).unwrap(), &Options::new()).unwrap();
        assert_eq!(d.streams().len(), 2);
        assert_eq!(d.streams()[0].id, 1000);
        assert_eq!(d.streams()[1].params.sample_rate, 22050);
        let got = read_all(d.as_mut());
        for idx in 0..2 {
            let mine: Vec<&Packet> = got.iter().filter(|p| p.stream_index == idx).collect();
            let orig = if idx == 0 { &a.packets } else { &b.packets };
            assert_eq!(mine.len(), orig.len());
            for (x, y) in mine.iter().zip(orig) {
                assert_eq!(x.data, y.data);
                assert_eq!(x.pts, y.pts);
            }
        }
        // Random damage must never panic and still yield most packets.
        let good = std::fs::read(&path).unwrap();
        let mut seed = 5u64;
        let mut rnd = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 33) as usize
        };
        for round in 0..60 {
            let mut bad = good.clone();
            for _ in 0..1 + round % 4 {
                let i = rnd() % bad.len();
                bad[i] = rnd() as u8;
            }
            if round % 5 == 0 {
                bad.truncate(rnd() % bad.len());
            }
            if let Ok(mut d) = open(Input::from_memory(bad, "bad.ogg"), &Options::new()) {
                let both = d.streams().len() == 2;
                let mut n = 0;
                while let Ok(_p) = d.read_packet() {
                    n += 1;
                    assert!(n < 100_000);
                }
                let _ = d.seek(500_000);
                let _ = d.read_packet();
                if round % 5 != 0 && both {
                    assert!(n + 12 >= got.len(), "lost too many packets: {n} of {}", got.len());
                }
            }
        }
    }

    #[test]
    fn chained_streams_continue_the_timeline() {
        let dir = TempDir::new("ogg-chain");
        let a = encode(&synth(2, 30_000, 44100, 16), 44100, 16, 3, 0, 4096);
        let st = [Stream::new(0, a.params.clone(), Rational::new(1, 44100))];
        let (p1, p2) = (dir.path("1.ogg"), dir.path("2.ogg"));
        let mut o = Options::new();
        o.set("serial_offset", "7");
        mux_file(&p1, &st, &a.packets, &Metadata::new(), &o);
        o.set("serial_offset", "99");
        mux_file(&p2, &st, &a.packets, &Metadata::new(), &o);
        let mut both = std::fs::read(&p1).unwrap();
        both.extend_from_slice(&std::fs::read(&p2).unwrap());
        let mut d = open(Input::from_memory(both, "chain.ogg"), &Options::new()).unwrap();
        let got = read_all(d.as_mut());
        assert_eq!(got.len(), 2 * a.packets.len());
        let half = a.packets.len();
        assert_eq!(got[half].pts, Some(30_000));
        assert_eq!(got[half].data, a.packets[0].data);
        assert_eq!(got.last().unwrap().pts.unwrap() + got.last().unwrap().duration, 60_000);
    }

    /// (pts, duration, size) of every packet of the first stream according to ffprobe.
    fn ffprobe_packets(path: &str) -> Vec<(i64, i64, usize)> {
        let out =
            ffprobe(&["-select_streams", "0", "-show_entries", "packet=pts,duration,size", "-of", "csv=p=0", path]);
        out.lines()
            .filter_map(|l| {
                let mut it = l.split(',');
                Some((
                    it.next()?.trim().parse().ok()?,
                    it.next()?.trim().parse().ok()?,
                    it.next()?.trim().parse().ok()?,
                ))
            })
            .collect()
    }

    #[test]
    fn ffmpeg_interop_vorbis_opus_theora() {
        if !have("ffmpeg") || !have("ffprobe") {
            eprintln!("ffmpeg not found: skipping");
            return;
        }
        let dir = TempDir::new("ogg-ff");
        let encoders = String::from_utf8_lossy(
            &std::process::Command::new("ffmpeg").args(["-hide_banner", "-encoders"]).output().unwrap().stdout,
        )
        .into_owned();
        let audio =
            "sine=frequency=440:sample_rate=48000:duration=4,aeval=val(0)*0.5+0.3*sin(2*PI*t*t*900)|val(0):c=stereo";
        let mut cases: Vec<(&str, Vec<&str>, CodecId)> =
            vec![("v.ogg", vec!["-c:a", "vorbis", "-strict", "-2", "-ac", "2"], CodecId::Vorbis)];
        if encoders.contains("libvorbis") {
            cases.push(("lv.ogg", vec!["-c:a", "libvorbis", "-q:a", "3"], CodecId::Vorbis));
        }
        if encoders.contains("libopus") {
            cases.push(("o.opus", vec!["-c:a", "libopus", "-b:a", "96k"], CodecId::Opus));
            cases.push(("o60.opus", vec!["-c:a", "libopus", "-frame_duration", "60", "-ac", "1"], CodecId::Opus));
        }
        if encoders.contains("libspeex") {
            cases.push(("s.spx", vec!["-c:a", "libspeex", "-ar", "16000", "-ac", "1"], CodecId::Speex));
        }
        cases.push(("f.oga", vec!["-c:a", "flac", "-sample_fmt", "s16"], CodecId::Flac));
        for (name, args, codec) in &cases {
            let path = dir.path(name);
            let mut a = vec!["-f", "lavfi", "-i", audio];
            a.extend_from_slice(args);
            a.extend_from_slice(&["-metadata", "title=Interop Test", "-metadata", "artist=FFFmpeg", path.as_str()]);
            ffmpeg(&a);
            let mut d = open(Input::open(&path).unwrap(), &Options::new()).unwrap();
            let st = d.streams()[0].clone();
            assert_eq!(st.params.codec_id, *codec, "{name}");
            assert_eq!(st.metadata.get_ci("title"), Some("Interop Test"), "{name}");
            let ours = read_all(d.as_mut());
            let theirs = ffprobe_packets(&path);
            assert_eq!(ours.len(), theirs.len(), "{name}: packet count");
            for (i, (p, t)) in ours.iter().zip(&theirs).enumerate() {
                assert_eq!(p.data.len(), t.2, "{name}: size of packet {i}");
                // ffmpeg reports Opus from 0 and starts Vorbis with its own priming convention;
                // compare timelines relative to the first packet and durations from the second on.
                if i > 0 && i + 1 < ours.len() {
                    assert_eq!(p.duration, t.1, "{name}: duration of packet {i}");
                    assert_eq!(p.pts.unwrap() - ours[1].pts.unwrap(), t.0 - theirs[1].0, "{name}: pts of packet {i}");
                }
            }
            let dur = st.duration.unwrap() as f64 * st.time_base.as_f64();
            assert!((dur - 4.0).abs() < 0.08, "{name}: duration {dur}");
            // Seek to 2.5 s and make sure we land on a real packet at or shortly before it.
            d.seek(2_500_000).unwrap();
            let p = d.read_packet().unwrap();
            let t = p.pts.unwrap() as f64 * st.time_base.as_f64();
            assert!(t <= 2.5 + 1e-9 && t > 2.5 - 1.1, "{name}: seek landed at {t}");
            // Remux with our muxer: ffmpeg must read identical packets and tags back.
            let remux = dir.path(&format!("re-{name}"));
            let mut meta = Metadata::new();
            meta.set("title", "Remuxed");
            // (the stream's own comments would win over the file's)
            let mut bare = st.clone();
            bare.metadata = Metadata::new();
            mux_file(&remux, &[bare], &ours, &meta, &Options::new());
            let again = ffprobe_packets(&remux);
            assert_eq!(again.len(), theirs.len(), "{name}: remuxed packet count");
            for (i, (x, y)) in again.iter().zip(&theirs).enumerate() {
                assert_eq!(x.2, y.2, "{name}: remuxed size of packet {i}");
                if i > 0 && i + 1 < again.len() {
                    assert_eq!(
                        (x.0 - again[1].0, x.1),
                        (y.0 - theirs[1].0, y.1),
                        "{name}: remuxed timing of packet {i}"
                    );
                }
            }
            let info = ffprobe(&[
                "-show_entries",
                "format=duration:stream_tags=title:format_tags=title",
                "-of",
                "default=nw=1",
                &remux,
            ]);
            assert!(info.contains("=Remuxed"), "{name}: {info}");
            let d2: f64 = info.lines().find_map(|l| l.strip_prefix("duration=")).unwrap().parse().unwrap();
            assert!((d2 - 4.0).abs() < 0.08, "{name}: remuxed duration {d2}");
            // And it decodes cleanly.
            ffmpeg(&["-xerror", "-i", &remux, "-f", "null", "-"]);
            let mut d = open(Input::open(&remux).unwrap(), &Options::new()).unwrap();
            let back = read_all(d.as_mut());
            assert_eq!(back.len(), ours.len());
            for (x, y) in back.iter().zip(&ours) {
                assert_eq!(x.data, y.data, "{name}");
                assert_eq!(x.pts, y.pts, "{name}");
            }
        }
        if encoders.contains("libtheora") {
            let path = dir.path("t.ogv");
            ffmpeg(&[
                "-f",
                "lavfi",
                "-i",
                "testsrc=size=160x120:rate=25:duration=4",
                "-f",
                "lavfi",
                "-i",
                audio,
                "-c:v",
                "libtheora",
                "-g",
                "20",
                "-c:a",
                "flac",
                "-sample_fmt",
                "s16",
                "-shortest",
                &path,
            ]);
            let mut d = open(Input::open(&path).unwrap(), &Options::new()).unwrap();
            assert_eq!(d.streams().len(), 2);
            let v = d.streams()[0].clone();
            assert_eq!(v.params.codec_id, CodecId::Theora);
            assert_eq!((v.params.width, v.params.height), (160, 120));
            assert_eq!(v.params.frame_rate, Rational::new(25, 1));
            let all = read_all(d.as_mut());
            let video: Vec<&Packet> = all.iter().filter(|p| p.stream_index == 0).collect();
            assert_eq!(video.len(), 100);
            for (i, p) in video.iter().enumerate() {
                assert_eq!(p.pts, Some(i as i64));
                assert_eq!(p.key, i % 20 == 0, "keyframe flag of frame {i}");
            }
            d.seek(2_300_000).unwrap();
            let first_video = loop {
                let p = d.read_packet().unwrap();
                if p.stream_index == 0 {
                    break p;
                }
            };
            assert!(
                first_video.pts.unwrap() <= 40,
                "theora seek must land at or before the keyframe: {:?}",
                first_video.pts
            );
            let mut saw_key = first_video.key;
            let mut pts = first_video.pts.unwrap();
            while !saw_key {
                let p = d.read_packet().unwrap();
                if p.stream_index == 0 {
                    pts = p.pts.unwrap();
                    saw_key = p.key;
                }
            }
            assert_eq!(pts, 40, "first keyframe after seeking to frame 57");
            // Remux both streams.
            let remux = dir.path("re.ogv");
            mux_file(&remux, d.streams(), &all, &Metadata::new(), &Options::new());
            ffmpeg(&["-xerror", "-i", &remux, "-f", "null", "-"]);
            let out = ffprobe(&["-select_streams", "v", "-show_entries", "packet=pts,flags", "-of", "csv=p=0", &remux]);
            let rows: Vec<&str> = out.lines().filter(|l| !l.trim().is_empty()).collect();
            assert_eq!(rows.len(), 100, "{out}");
            assert!(rows[20].contains('K') && !rows[21].contains('K'), "{out}");
        }
    }

    /// Theora and Speex cannot be produced by every ffmpeg build: exercise both with
    /// hand-made headers and opaque payloads (stream copy only needs the framing).
    #[test]
    fn synthetic_theora_and_speex() {
        let dir = TempDir::new("ogg-theora-speex");
        // Theora identification header: 3.2.1, 320x240, 25 fps, granule shift 6, 4:2:0.
        let mut id = b"\x80theora\x03\x02\x01".to_vec();
        id.extend_from_slice(&[0, 20, 0, 15]); // size in macro blocks
        id.extend_from_slice(&[0, 1, 64, 0, 0, 240, 0, 0]); // picture 320x240 at 0,0
        id.extend_from_slice(&25u32.to_be_bytes());
        id.extend_from_slice(&1u32.to_be_bytes());
        id.extend_from_slice(&[0, 0, 1, 0, 0, 1, 0]); // 1:1 pixels, colour space
        id.extend_from_slice(&[0x03, 0x0d, 0x40]); // nominal bit rate 200000
        id.extend_from_slice(&[0x00, 0xc0]); // quality 0, keyframe shift 6, 4:2:0
        assert_eq!(id.len(), 42);
        let comment = [b"\x81theora".as_slice(), &build_vorbis_comment("test", &Metadata::new())].concat();
        let setup = [b"\x82theora".as_slice(), &[7u8; 300]].concat();
        let mut vp = CodecParameters::video(CodecId::Theora, 320, 240, PixelFormat::Yuv420p);
        vp.extradata = lace_xiph_headers(&[&id, &comment, &setup]);
        vp.frame_rate = Rational::new(25, 1);
        // Speex header: 16 kHz mono wideband, 320 samples per frame, 2 frames per packet.
        let mut sp = b"Speex   ".to_vec();
        sp.extend_from_slice(&[b'1'; 20]);
        for v in [1u32, 80, 16000, 1, 4, 1, 28000, 320, 0, 2, 0, 0, 0] {
            sp.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(sp.len(), 80);
        let mut ap = CodecParameters::audio(CodecId::Speex, 16000, 1, SampleFormat::S16);
        ap.extradata = sp.clone();
        let streams = [Stream::new(0, vp.clone(), Rational::new(1, 25)), Stream::new(1, ap, Rational::new(1, 16000))];
        // 50 video frames (keyframe every 10) interleaved with 50 audio packets of 40 ms.
        let mut packets = Vec::new();
        for i in 0..50i64 {
            let key = i % 10 == 0;
            let mut data: Vec<u8> = (0..400 + i as usize * 3).map(|j| (j as i64 * 3 + i) as u8).collect();
            data[0] = if key { 0x00 } else { 0x40 };
            let mut v = Packet::new(0, data);
            v.pts = Some(i);
            v.dts = Some(i);
            v.duration = 1;
            v.time_base = Rational::new(1, 25);
            v.key = key;
            packets.push(v);
            let mut a = Packet::new(1, (0..70).map(|j| (j as i64 + i) as u8).collect());
            a.pts = Some(i * 640);
            a.dts = Some(i * 640);
            a.duration = 640;
            a.time_base = Rational::new(1, 16000);
            a.key = true;
            packets.push(a);
        }
        let mut meta = Metadata::new();
        meta.set("title", "Synthetic");
        let path = dir.path("ts.ogv");
        mux_file(&path, &streams, &packets, &meta, &Options::new());
        let raw = std::fs::read(&path).unwrap();
        assert!(probe(&ProbeData { buf: &raw[..raw.len().min(4096)], filename: "ts.ogv" }) > 0);
        let mut d = open(Input::open(&path).unwrap(), &Options::new()).unwrap();
        assert_eq!(d.streams().len(), 2);
        let (vi, ai) = if d.streams()[0].params.codec_id == CodecId::Theora { (0, 1) } else { (1, 0) };
        let v = d.streams()[vi].clone();
        let a = d.streams()[ai].clone();
        assert_eq!(v.params.codec_id, CodecId::Theora);
        assert_eq!((v.params.width, v.params.height), (320, 240));
        assert_eq!(v.params.frame_rate, Rational::new(25, 1));
        assert_eq!(v.params.bit_rate, 200_000);
        assert_eq!(split_xiph_headers(&v.params.extradata).unwrap()[0], &id[..]);
        assert_eq!(split_xiph_headers(&v.params.extradata).unwrap()[2], &setup[..]);
        assert_eq!(v.duration, Some(50));
        assert_eq!(a.params.codec_id, CodecId::Speex);
        assert_eq!((a.params.sample_rate, a.params.channels, a.params.frame_size), (16000, 1, 640));
        assert_eq!(a.params.extradata, sp);
        assert_eq!(a.duration, Some(50 * 640));
        assert!(d.streams().iter().any(|s| s.metadata.get_ci("title") == Some("Synthetic")));
        let got = read_all(d.as_mut());
        assert_eq!(got.len(), packets.len());
        for (kind, index) in [(0usize, vi), (1, ai)] {
            let ours: Vec<&Packet> = got.iter().filter(|p| p.stream_index == index).collect();
            let orig: Vec<&Packet> = packets.iter().filter(|p| p.stream_index == kind).collect();
            assert_eq!(ours.len(), orig.len());
            for (x, y) in ours.iter().zip(&orig) {
                assert_eq!(x.data, y.data);
                assert_eq!(x.pts, y.pts, "stream {kind}");
                assert_eq!(x.key, y.key, "stream {kind} at {:?}", y.pts);
                assert_eq!(x.duration, y.duration);
            }
        }
        // Seeking lands on the keyframe at or before the target.
        for (frame, want) in [(27i64, 20i64), (10, 10), (49, 40), (3, 0), (500, 40)] {
            d.seek(frame * 40_000 + 1000).unwrap();
            let first_video = loop {
                let p = d.read_packet().unwrap();
                if p.stream_index == vi {
                    break p;
                }
            };
            assert!(first_video.key, "seek to frame {frame}: not a keyframe");
            assert_eq!(first_video.pts, Some(want), "seek to frame {frame}");
        }
        // No ffprobe check here: the fake setup header is not decodable by a real Theora decoder.
    }
}
