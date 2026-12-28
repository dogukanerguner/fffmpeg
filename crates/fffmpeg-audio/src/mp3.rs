//! MPEG audio elementary streams (MP1 / MP2 / MP3): demuxer and muxers.
use crate::id3;
use fffmpeg_core::{
    rescale, CodecId, CodecParameters, Demuxer, Error, Input, Metadata, Muxer, Options, Output, Packet, ProbeData,
    Rational, Result, SampleFormat, Stream,
};
use std::collections::VecDeque;

/// A decoded MPEG audio frame header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MpaHeader {
    /// 1 = MPEG-1, 2 = MPEG-2, 25 = MPEG-2.5.
    pub version: u8,
    /// 1, 2 or 3.
    pub layer: u8,
    pub sample_rate: u32,
    pub channels: u16,
    /// Bits per second.
    pub bit_rate: u32,
    /// Size of the whole frame in bytes, header included.
    pub frame_size: usize,
    /// Samples per channel in this frame.
    pub samples: u32,
    /// The frame carries a CRC-16 after the header.
    pub crc: bool,
}

const BITRATES: [[u16; 15]; 5] = [
    [0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448], // V1 L1
    [0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384],    // V1 L2
    [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320],     // V1 L3
    [0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256],    // V2 L1
    [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],         // V2 L2 / L3
];

impl MpaHeader {
    /// Parse the 4 header bytes. `None` for anything that is not a valid frame header
    /// (free-format streams are not supported).
    pub fn parse(h: &[u8]) -> Option<MpaHeader> {
        if h.len() < 4 || h[0] != 0xff || h[1] & 0xe0 != 0xe0 {
            return None;
        }
        let version = match (h[1] >> 3) & 3 {
            0 => 25,
            2 => 2,
            3 => 1,
            _ => return None,
        };
        let layer = match (h[1] >> 1) & 3 {
            1 => 3,
            2 => 2,
            3 => 1,
            _ => return None,
        };
        let br_idx = (h[2] >> 4) as usize;
        let sr_idx = ((h[2] >> 2) & 3) as usize;
        if br_idx == 0 || br_idx == 15 || sr_idx == 3 {
            return None;
        }
        // Emphasis value 2 is reserved.
        if h[3] & 3 == 2 {
            return None;
        }
        let padding = ((h[2] >> 1) & 1) as usize;
        let table = match (version, layer) {
            (1, l) => l as usize - 1,
            (_, 1) => 3,
            _ => 4,
        };
        let bit_rate = BITRATES[table][br_idx] as u32 * 1000;
        let sample_rate = [44100u32, 48000, 32000][sr_idx]
            >> match version {
                1 => 0,
                2 => 1,
                _ => 2,
            };
        let (frame_size, samples) = match layer {
            1 => ((12 * bit_rate / sample_rate) as usize * 4 + padding * 4, 384),
            2 => ((144 * bit_rate / sample_rate) as usize + padding, 1152),
            _ if version == 1 => ((144 * bit_rate / sample_rate) as usize + padding, 1152),
            _ => ((72 * bit_rate / sample_rate) as usize + padding, 576),
        };
        Some(MpaHeader {
            version,
            layer,
            sample_rate,
            channels: if h[3] >> 6 == 3 { 1 } else { 2 },
            bit_rate,
            frame_size,
            samples,
            crc: h[1] & 1 == 0,
        })
    }

    /// Same stream (version, layer and sample rate)?
    pub fn compatible(&self, o: &MpaHeader) -> bool {
        self.version == o.version && self.layer == o.layer && self.sample_rate == o.sample_rate
    }

    pub fn codec_id(&self) -> CodecId {
        match self.layer {
            1 => CodecId::Mp1,
            2 => CodecId::Mp2,
            _ => CodecId::Mp3,
        }
    }

    /// Offset of a Xing / Info tag inside a layer 3 frame.
    fn xing_offset(&self) -> usize {
        4 + match (self.version == 1, self.channels == 1) {
            (true, false) => 32,
            (true, true) | (false, false) => 17,
            (false, true) => 9,
        }
    }
}

/// Count the consecutive compatible frames starting at `buf[pos]`.
fn chain_len(buf: &[u8], mut pos: usize, max: usize) -> usize {
    let mut n = 0;
    let mut first: Option<MpaHeader> = None;
    while n < max {
        let Some(h) = buf.get(pos..pos + 4).and_then(MpaHeader::parse) else { break };
        if first.is_some_and(|f| !f.compatible(&h)) {
            break;
        }
        first.get_or_insert(h);
        n += 1;
        pos += h.frame_size;
    }
    n
}

/// Content probe.
pub fn probe(p: &ProbeData) -> u32 {
    let off = id3::id3v2_prefix_len(p.buf);
    if off >= p.buf.len() {
        // A tag larger than the probe buffer (cover art): weak evidence only.
        return if off > 0 { 10 } else { 0 };
    }
    let buf = &p.buf[off..];
    let at_start = chain_len(buf, 0, 12);
    if at_start >= 10 {
        return 85;
    }
    if at_start >= 4 {
        return 75;
    }
    if at_start >= 2 && off > 0 {
        return 60;
    }
    // Junk before the first frame is common; require a longer run then.
    let limit = buf.len().min(16 << 10);
    for pos in 1..limit {
        if buf[pos] == 0xff && chain_len(buf, pos, 10) >= 10 {
            return if off > 0 { 60 } else { 40 };
        }
    }
    if off > 0 {
        10
    } else {
        0
    }
}

/// Information from a Xing / Info / VBRI header frame.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VbrInfo {
    pub frames: Option<u32>,
    pub bytes: Option<u32>,
    pub toc: Option<[u8; 100]>,
    /// Encoder delay and end padding in samples (LAME extension).
    pub delay: Option<(u32, u32)>,
    /// `Info` tag: constant bit rate.
    pub cbr: bool,
}

/// Parse the Xing / Info / VBRI tag of a frame, if it has one.
pub fn parse_vbr_header(frame: &[u8]) -> Option<VbrInfo> {
    let h = MpaHeader::parse(frame)?;
    let be32 = |d: &[u8], o: usize| d.get(o..o + 4).map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]));
    if h.layer == 3 {
        let off = h.xing_offset();
        let tag = frame.get(off..off + 4)?;
        if tag == b"Xing" || tag == b"Info" {
            let flags = be32(frame, off + 4)?;
            let mut pos = off + 8;
            let mut info = VbrInfo { cbr: tag == b"Info", ..Default::default() };
            if flags & 1 != 0 {
                info.frames = Some(be32(frame, pos)?).filter(|&f| f > 0);
                pos += 4;
            }
            if flags & 2 != 0 {
                info.bytes = Some(be32(frame, pos)?).filter(|&b| b > 0);
                pos += 4;
            }
            if flags & 4 != 0 {
                let mut toc = [0u8; 100];
                toc.copy_from_slice(frame.get(pos..pos + 100)?);
                info.toc = Some(toc);
                pos += 100;
            }
            if flags & 8 != 0 {
                pos += 4;
            }
            // LAME extension: 9 byte encoder string, ..., delay / padding at +21.
            if let Some(ext) = frame.get(pos..pos + 24) {
                if ext[..4].iter().all(|b| b.is_ascii_graphic()) {
                    let delay = ((ext[21] as u32) << 4) | (ext[22] >> 4) as u32;
                    let padding = (((ext[22] & 15) as u32) << 8) | ext[23] as u32;
                    info.delay = Some((delay, padding));
                }
            }
            return Some(info);
        }
    }
    // Fraunhofer VBRI: always 32 bytes after the header.
    if frame.get(36..40)? == b"VBRI" {
        return Some(VbrInfo {
            bytes: be32(frame, 46).filter(|&b| b > 0),
            frames: be32(frame, 50).filter(|&f| f > 0),
            ..Default::default()
        });
    }
    None
}

/// Decoder delay of an MP3 decoder in samples (added to the encoder delay).
const DECODER_DELAY: u32 = 529;
/// Ticks per second of the stream time base (as ffmpeg's mp3 demuxer).
const MPA_TICKS: i64 = 14_112_000;
/// Distance of the entries of the seek index, in frames.
const INDEX_STEP: u64 = 32;

pub struct Mp3Demuxer {
    input: Input,
    /// Attached pictures not yet delivered.
    pending_pics: VecDeque<Packet>,
    chapters: Vec<fffmpeg_core::Chapter>,
    streams: Vec<Stream>,
    metadata: Metadata,
    first: MpaHeader,
    /// The last frame found: joined files may change the rate on the way.
    current: MpaHeader,
    data_start: u64,
    /// End of the audio data (start of an ID3v1 tag), when known.
    data_end: Option<u64>,
    vbr: Option<VbrInfo>,
    use_toc: bool,
    /// Ticks of the stream time base per sample.
    scale: i64,
    /// Samples to cut from the end of the last frame (LAME tag padding).
    end_trim: i64,
    /// The next packet follows the one before it (no seek in between).
    contiguous: bool,
    /// Samples before the frame at the current position.
    sample_pos: i64,
    /// Frames before the current position.
    frame_pos: u64,
    /// `index[i]` = (offset, first sample) of frame `i * INDEX_STEP`.
    index: Vec<(u64, i64)>,
    /// Timestamps are exact (false after a TOC based seek).
    exact: bool,
    /// Position of the frame that holds the target of the last seek.
    landing: Option<u64>,
}

/// So many frames of another version or sample rate in a row are a new part of the stream.
const OTHER_RUN: usize = 4;

/// Find the next frame start at or after the current position: a valid header that is
/// followed by further compatible frames. Leaves the input positioned on it.
fn sync(input: &mut Input, like: Option<&MpaHeader>, end: Option<u64>, max_scan: u64) -> Result<MpaHeader> {
    let mut scanned = 0u64;
    loop {
        let buf = input.peek(64 << 10)?;
        if buf.len() < 4 {
            return Err(Error::Eof);
        }
        let at_eof = buf.len() < (64 << 10);
        let mut hit = None;
        // Leave room to verify the following frames unless this is the end of the file.
        let usable = if at_eof { buf.len() - 3 } else { buf.len().saturating_sub(8 << 10).max(1) };
        for pos in 0..usable {
            if buf[pos] != 0xff {
                continue;
            }
            let Some(h) = MpaHeader::parse(&buf[pos..]) else { continue };
            // (files put one behind the other may differ in the rate: only a longer run of
            // such frames is no accident)
            let other = like.is_some_and(|l| !l.compatible(&h));
            if other && like.is_some_and(|l| l.layer != h.layer) {
                continue;
            }
            let need = if other { OTHER_RUN } else { 2 + like.is_none() as usize };
            let chain = chain_len(buf, pos, need);
            // Near the end of the file fewer frames can follow.
            let tail_ok = at_eof
                && !other
                && chain >= 1
                && pos + h.frame_size * chain + 4 > buf.len()
                && pos + h.frame_size <= buf.len();
            if chain >= need || tail_ok {
                hit = Some((pos, h));
                break;
            }
        }
        match hit {
            Some((pos, h)) => {
                input.skip(pos as u64)?;
                if end.is_some_and(|e| input.tell() + h.frame_size as u64 > e) {
                    return Err(Error::Eof);
                }
                return Ok(h);
            }
            None => {
                if at_eof {
                    return Err(Error::Eof);
                }
                input.skip(usable as u64)?;
                scanned += usable as u64;
                if scanned > max_scan {
                    return Err(Error::invalid("no MPEG audio frame found"));
                }
            }
        }
    }
}

/// Demuxer factory. Options: `usetoc` (1 = seek with the Xing table of contents
/// instead of scanning frame by frame: faster on huge files, approximate timestamps).
pub fn open(mut input: Input, opts: &Options) -> Result<Box<dyn Demuxer>> {
    let mut metadata = Metadata::new();
    let mut extras = id3::Extras::default();
    id3::read_id3v2_pictures(&mut input, &mut metadata, Some(&mut extras))?;
    let id3::Extras { pictures, chapters } = extras;
    let first = match sync(&mut input, None, None, 8 << 20) {
        Ok(h) => h,
        Err(Error::Eof) => return Err(Error::invalid("no MPEG audio frame found")),
        Err(e) => return Err(e),
    };
    let mut data_start = input.tell();
    // Trailing ID3v1 tag.
    let mut data_end = None;
    if let (true, Some(size)) = (input.is_seekable(), input.size()) {
        data_end = Some(size);
        if size >= data_start + 128 {
            input.seek(size - 128)?;
            let tag = input.read_vec(128)?;
            if id3::parse_id3v1(&tag, &mut metadata) {
                data_end = Some(size - 128);
            }
            input.seek(data_start)?;
        }
    }
    // Xing / Info / VBRI header frame: metadata only, not audio.
    let frame = input.peek(first.frame_size)?;
    let vbr = if frame.len() == first.frame_size { parse_vbr_header(frame) } else { None };
    if vbr.is_some() {
        input.skip(first.frame_size as u64)?;
        data_start = input.tell();
    }
    let mut params = CodecParameters::audio(first.codec_id(), first.sample_rate, first.channels, SampleFormat::F32);
    params.frame_size = first.samples;
    params.bit_rate = first.bit_rate as u64;
    // Timestamps count in 1/14112000 s like ffmpeg's: a whole number of ticks per sample
    // at every MPEG audio rate. Internally the demuxer counts samples.
    let scale = (MPA_TICKS / first.sample_rate.max(1) as i64).max(1);
    let mut stream = Stream::new(0, params, Rational::new(1, scale * first.sample_rate as i64));
    stream.start_time = Some(0);
    let audio_bytes = data_end.map(|e| e.saturating_sub(data_start));
    let frames = vbr.as_ref().and_then(|v| v.frames);
    if let Some(f) = frames {
        let samples = f as i64 * first.samples as i64;
        stream.duration = Some(samples * scale);
        stream.nb_frames = Some(f as u64);
        let bytes = vbr.as_ref().and_then(|v| v.bytes).map(|b| b as u64).or(audio_bytes);
        if let Some(b) = bytes {
            stream.params.bit_rate = (b as u128 * 8 * first.sample_rate as u128 / samples.max(1) as u128) as u64;
        }
    } else if let Some(b) = audio_bytes {
        // Constant bit rate assumption.
        stream.duration =
            Some((b as u128 * 8 * first.sample_rate as u128 / first.bit_rate.max(1) as u128) as i64 * scale);
    }
    // Gapless information of the LAME tag: the decoder drops the encoder + decoder delay
    // at the start (the stream starts that much later, the first packet is at 0), and
    // the padding of the last frame is cut through its packet duration.
    let mut end_trim = 0i64;
    if let Some((delay, padding)) = vbr.as_ref().and_then(|v| v.delay) {
        let skip = delay + DECODER_DELAY;
        stream.params.initial_padding = skip;
        stream.params.padding_source = fffmpeg_core::PaddingSource::FrameHeader;
        stream.start_time = Some(skip as i64 * scale);
        end_trim = (padding as i64 - DECODER_DELAY as i64).max(0);
        if let (Some(d), true) = (stream.duration, frames.is_some()) {
            stream.duration = Some((d - (skip as i64 + end_trim) * scale).max(0));
        }
        // Files glued together: the first one's header does not know where the end is.
        if let (Some(told), Some(end)) = (vbr.as_ref().and_then(|v| v.bytes), data_end) {
            let real = end.saturating_sub(data_start);
            if real > told as u64 + told as u64 / 16 {
                end_trim = 0;
            }
        }
    }
    // Attached pictures (APIC): one video stream each, delivered as a single packet.
    let mut streams = vec![stream];
    let mut pending_pics = VecDeque::new();
    for pic in pictures {
        let Some(mut st) = pic.to_stream(streams.len()) else { continue };
        st.start_time = streams[0].start_time.map(|t| rescale(t, streams[0].time_base, st.time_base));
        st.duration = streams[0].duration.map(|t| rescale(t, streams[0].time_base, st.time_base));
        let mut pkt = Packet::new(st.index, pic.data);
        pkt.pts = Some(0);
        pkt.dts = Some(0);
        pkt.key = true;
        pkt.time_base = st.time_base;
        pending_pics.push_back(pkt);
        streams.push(st);
    }
    Ok(Box::new(Mp3Demuxer {
        input,
        landing: None,
        chapters,
        pending_pics,
        streams,
        metadata,
        first,
        current: first,
        data_start,
        data_end,
        vbr,
        use_toc: opts.get_bool("usetoc", false),
        scale,
        end_trim,
        sample_pos: 0,
        frame_pos: 0,
        index: Vec::new(),
        exact: true,
        contiguous: false,
    }))
}

impl Mp3Demuxer {
    /// Header of the frame at the current position, resynchronising when needed.
    fn next_header(&mut self) -> Result<MpaHeader> {
        if self.data_end.is_some_and(|e| self.input.tell() + 4 > e) {
            return Err(Error::Eof);
        }
        loop {
            let pos = self.input.tell();
            let first = self.current;
            let end = self.data_end;
            let buf = self.input.peek(8 << 10)?;
            let Some(h) = MpaHeader::parse(buf).filter(|h| h.compatible(&first)) else { break };
            // In sync when another frame follows (or the stream ends here).
            let fs = h.frame_size;
            let at_end = buf.len() < fs + 4 || end.is_some_and(|e| pos + fs as u64 + 4 > e);
            if at_end || MpaHeader::parse(&buf[fs..]).is_some_and(|n| n.compatible(&first)) {
                return Ok(h);
            }
            // Something is wrong behind this header. When a run of real frames starts
            // inside its claimed extent, the header itself was a false sync.
            let real = (1..fs).find(|&p| {
                buf[p] == 0xff
                    && MpaHeader::parse(&buf[p..]).is_some_and(|n| n.compatible(&first))
                    && chain_len(buf, p, 2) >= 2
            });
            match real {
                Some(p) => self.input.skip(p as u64)?,
                None => return Ok(h),
            }
        }
        let h = sync(&mut self.input, Some(&self.current), self.data_end, 16 << 20)?;
        self.current = h;
        Ok(h)
    }

    /// Go to a frame found before; the frames there may have another rate than the last one.
    fn rejoin(&mut self, pos: u64) -> Result<()> {
        self.input.seek(pos)?;
        self.current = MpaHeader::parse(self.input.peek(4)?).unwrap_or(self.first);
        Ok(())
    }

    /// The length of a frame in samples at the rate the stream began with.
    fn length_of(&self, h: &MpaHeader) -> i64 {
        if h.sample_rate == self.first.sample_rate {
            return h.samples as i64;
        }
        rescale(
            h.samples as i64,
            Rational::new(1, h.sample_rate.max(1) as i64),
            Rational::new(1, self.first.sample_rate as i64),
        )
    }

    fn note_index(&mut self) {
        if self.exact && self.frame_pos % INDEX_STEP == 0 && (self.frame_pos / INDEX_STEP) as usize == self.index.len()
        {
            self.index.push((self.input.tell(), self.sample_pos));
        }
    }
}

impl Demuxer for Mp3Demuxer {
    fn chapters(&self) -> &[fffmpeg_core::Chapter] {
        &self.chapters
    }
    fn streams(&self) -> &[Stream] {
        &self.streams
    }
    fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    fn read_packet(&mut self) -> Result<Packet> {
        if let Some(p) = self.pending_pics.pop_front() {
            return Ok(p);
        }
        let before = self.input.tell();
        let h = self.next_header()?;
        self.note_index();
        let mut pos = self.input.tell();
        // Junk in the middle (the tags of the next file in `concat:a.mp3|b.mp3`) goes out
        // in front of the frame behind it, as from ffmpeg's parser: a decoder drops both.
        let mut junk = if self.contiguous { (pos - before).min(1024) } else { 0 };
        self.contiguous = true;
        if junk > 0 {
            // (a pipe can only go back within what is still buffered)
            match self.input.seek(pos - junk) {
                Ok(()) => pos -= junk,
                Err(_) => junk = 0,
            }
        }
        // (what there is of a truncated last frame is handed out, as ffmpeg does)
        let left = self.data_end.map_or(u64::MAX, |e| e.saturating_sub(pos));
        let data = self.input.read_up_to((junk as usize + h.frame_size).min(left.min(1 << 20) as usize))?;
        let pts = self.sample_pos * self.scale;
        let duration = self.length_of(&h);
        self.sample_pos += duration;
        self.frame_pos += 1;
        let mut discard = 0u32;
        // (ffmpeg does not know where a pipe ends and leaves the padding in)
        if self.end_trim > 0 && !self.input.name().starts_with("pipe:") {
            let at_end = self.data_end.map(|end| self.input.tell() + 4 > end);
            let last = match (at_end, self.vbr.as_ref().and_then(|v| v.frames)) {
                // (a file that was cut short has no padding at its end)
                (Some(end), Some(frames)) if self.exact => end && self.frame_pos >= frames as u64,
                (Some(end), _) => end,
                (None, Some(frames)) => self.frame_pos >= frames as u64,
                (None, None) => false,
            };
            if last {
                let kept = (duration - self.end_trim).max(1);
                discard = (duration - kept) as u32;
            }
        }
        Ok(Packet {
            stream_index: 0,
            data,
            pts: Some(pts),
            dts: Some(pts),
            duration: duration * self.scale,
            time_base: self.streams[0].time_base,
            key: true,
            pos: Some(pos),
            discard_padding: discard,
            ..Default::default()
        })
    }

    fn seek_landing(&self) -> Option<u64> {
        self.landing
    }

    fn seek(&mut self, ts_us: i64) -> Result<()> {
        self.landing = None;
        self.contiguous = false;
        if !self.input.is_seekable() {
            return Err(Error::unsupported("cannot seek in a non-seekable MPEG audio stream"));
        }
        let tb = Rational::new(1, self.first.sample_rate.max(1) as i64);
        let mut target = rescale(ts_us.max(0), Rational::MICROS, tb);
        if let Some(d) = self.streams[0].duration {
            let end = (d + self.streams[0].start_time.unwrap_or(0)) / self.scale;
            target = target.min(end - 1).max(0);
        }
        let toc = self.vbr.as_ref().and_then(|v| Some((v.toc?, v.bytes?, v.frames?)));
        if let (true, Some((toc, bytes, frames))) = (self.use_toc, toc) {
            // Table of contents: 100 byte positions (in 1/256 of the stream size) at
            // equal distances in time.
            let total = frames as i64 * self.first.samples as i64;
            let percent = (target as f64 * 100.0 / total.max(1) as f64).clamp(0.0, 99.0);
            let slot = percent as usize;
            let a = toc[slot] as f64;
            let b = if slot < 99 { toc[slot + 1] as f64 } else { 256.0 };
            let frac = (a + (b - a) * (percent - slot as f64)) / 256.0;
            // Offsets count from the Xing frame, which sits right before `data_start`.
            let xing_start = self.data_start.saturating_sub(self.first.frame_size as u64);
            let offset = (xing_start + (frac * bytes as f64) as u64).max(self.data_start);
            self.input.seek(offset)?;
            self.current = self.first;
            sync(&mut self.input, Some(&self.first), self.data_end, 16 << 20)?;
            let frame = (target / self.first.samples as i64).max(0);
            self.frame_pos = frame as u64;
            self.sample_pos = frame * self.first.samples as i64;
            self.exact = false;
            return Ok(());
        }
        // Exact: walk the frame headers from the nearest indexed frame. Layer 3 frames
        // borrow bits from their predecessors, so start a little early.
        let backoff = if self.first.layer == 3 { 2 * self.first.samples as i64 } else { 0 };
        let goal = (target - backoff).max(0);
        if !self.exact || self.index.is_empty() {
            self.index.clear();
            self.rejoin(self.data_start)?;
            self.frame_pos = 0;
            self.sample_pos = 0;
            self.exact = true;
        }
        // Largest indexed frame at or before the goal.
        let slot = self.index.partition_point(|&(_, s)| s <= goal).saturating_sub(1);
        if let Some(&(pos, sample)) = self.index.get(slot) {
            self.rejoin(pos)?;
            self.frame_pos = slot as u64 * INDEX_STEP;
            self.sample_pos = sample;
        } else {
            self.rejoin(self.data_start)?;
            self.frame_pos = 0;
            self.sample_pos = 0;
        }
        self.walk_to(goal)?;
        // a copy begins with the frame at the target itself
        let start = (self.input.tell(), self.frame_pos, self.sample_pos);
        self.walk_to(target)?;
        self.landing = Some(self.input.tell());
        self.rejoin(start.0)?;
        (self.frame_pos, self.sample_pos) = (start.1, start.2);
        Ok(())
    }
}

impl Mp3Demuxer {
    /// Step over frame headers up to the frame that holds sample `goal`.
    fn walk_to(&mut self, goal: i64) -> Result<()> {
        loop {
            let h = match self.next_header() {
                Ok(h) => h,
                Err(Error::Eof) => return Ok(()),
                Err(e) => return Err(e),
            };
            self.note_index();
            let length = self.length_of(&h);
            if self.sample_pos + length > goal {
                return Ok(());
            }
            self.input.skip(h.frame_size as u64)?;
            self.sample_pos += length;
            self.frame_pos += 1;
        }
    }
}

// ---------------------------------------------------------------------------------
// Muxers
// ---------------------------------------------------------------------------------

pub struct Mp3Muxer {
    out: Output,
    /// Write tags and a Xing header (the `mp3` muxer; `mp2` is a plain concatenation).
    rich: bool,
    id3v2_version: u8,
    write_id3v1: bool,
    write_xing: bool,
    metadata: Metadata,
    initial_padding: u32,
    header_written: bool,
    /// Offset and bytes of the Xing frame, once written.
    xing: Option<(u64, Vec<u8>, usize)>,
    first: Option<MpaHeader>,
    frames: u64,
    audio_bytes: u64,
    /// End offsets (relative to the Xing frame) of every `toc_step`-th frame.
    positions: Vec<u64>,
    toc_step: u64,
    toc_seen: u64,
    /// Bit rate the stream declares (chooses the size of the Xing frame).
    bit_rate: u64,
    vbr: bool,
    /// Index of the audio stream and the attached-picture streams (stream index, stream).
    audio_index: usize,
    pic_streams: Vec<(usize, Stream)>,
    pictures: Vec<Option<id3::Picture>>,
    chapters: Vec<fffmpeg_core::Chapter>,
    /// The ID3v2 tag is written once every picture has arrived; audio waits here.
    started: bool,
    queue: Vec<Packet>,
    /// CRC-16 of the audio frames (LAME tag "music CRC").
    music_crc: u16,
    /// Samples the last packet's duration fell short of its frame (end padding).
    last_short: u32,
}

/// CRC-16 (reflected 0x8005, initial value 0) as used by the LAME tag.
fn crc16_lame(data: &[u8], mut crc: u16) -> u16 {
    static TABLE: std::sync::OnceLock<[u16; 256]> = std::sync::OnceLock::new();
    let t = TABLE.get_or_init(|| {
        let mut t = [0u16; 256];
        for (i, e) in t.iter_mut().enumerate() {
            let mut c = i as u16;
            for _ in 0..8 {
                c = if c & 1 != 0 { (c >> 1) ^ 0xA001 } else { c >> 1 };
            }
            *e = c;
        }
        t
    });
    for &b in data {
        crc = (crc >> 8) ^ t[((crc ^ b as u16) & 0xff) as usize];
    }
    crc
}

fn new_muxer(out: Output, opts: &Options, rich: bool) -> Result<Box<dyn Muxer>> {
    let version: u8 = opts.get_parsed("id3v2_version")?.unwrap_or(4);
    if version != 0 && version != 3 && version != 4 {
        return Err(Error::arg("mp3 muxer: id3v2_version must be 0, 3 or 4"));
    }
    Ok(Box::new(Mp3Muxer {
        out,
        rich,
        id3v2_version: version,
        write_id3v1: opts.get_bool("write_id3v1", false),
        write_xing: opts.get_bool("write_xing", true),
        metadata: Metadata::new(),
        initial_padding: 0,
        header_written: false,
        xing: None,
        first: None,
        frames: 0,
        audio_bytes: 0,
        positions: Vec::new(),
        toc_step: 1,
        toc_seen: 0,
        bit_rate: 0,
        vbr: false,
        audio_index: 0,
        pic_streams: Vec::new(),
        pictures: Vec::new(),
        chapters: Vec::new(),
        started: false,
        queue: Vec::new(),
        music_crc: 0,
        last_short: 0,
    }))
}

/// `mp3` muxer factory. Options: `id3v2_version` (0 = no tag, 3, 4; default 4),
/// `write_id3v1` (default 0), `write_xing` (default 1).
pub fn create(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    new_muxer(out, opts, true)
}

/// `mp2` muxer factory: the frames are written as they are.
pub fn create_mp2(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    new_muxer(out, opts, false)
}

/// Build an empty layer 3 frame that carries a Xing / Info tag. Returns the frame and
/// the offset of the tag inside it.
fn build_xing_frame(first: &[u8], bit_rate: u64) -> Option<(Vec<u8>, usize)> {
    let h = MpaHeader::parse(first)?;
    if h.layer != 3 {
        return None;
    }
    let off = h.xing_offset();
    let need = off + 120 + 36;
    // Like ffmpeg: of the bit rates whose frame is large enough, the one closest to the
    // stream's. Same version / layer / sample rate; no CRC, no padding; plain stereo or mono.
    let mode = if h.channels == 1 { 0xc0 } else { 0 };
    let mut best: Option<(u64, [u8; 4], usize)> = None;
    for br_idx in 1..15u8 {
        let head = [first[0], first[1] | 1, (br_idx << 4) | (first[2] & 0x0c), mode];
        let Some(x) = MpaHeader::parse(&head) else { continue };
        if x.frame_size < need {
            continue;
        }
        let dist = (x.bit_rate as u64).abs_diff(bit_rate);
        if best.map_or(true, |(d, _, _)| dist < d) {
            best = Some((dist, head, x.frame_size));
        }
    }
    let (_, head, size) = best?;
    let mut frame = vec![0u8; size];
    frame[..4].copy_from_slice(&head);
    Some((frame, off))
}

/// Entries of the seek table the Xing table of contents is made from.
const XING_SEEK_POINTS: usize = 400;

impl Mp3Muxer {
    fn fill_xing(&self, frame: &mut [u8], off: usize) {
        let frames = self.frames.min(u32::MAX as u64) as u32;
        let bytes = (self.audio_bytes + frame.len() as u64).min(u32::MAX as u64) as u32;
        frame[off..off + 4].copy_from_slice(if self.vbr { b"Xing" } else { b"Info" });
        frame[off + 4..off + 8].copy_from_slice(&0x0fu32.to_be_bytes());
        frame[off + 8..off + 12].copy_from_slice(&frames.to_be_bytes());
        frame[off + 12..off + 16].copy_from_slice(&bytes.to_be_bytes());
        // Table of contents, from the seek table (the first entry is the start).
        let n = self.positions.len();
        for i in 1..100usize {
            let pos = self.positions.get(i * n / 100).copied().unwrap_or(0);
            frame[off + 16 + i] = (pos.saturating_mul(256) / (bytes as u64).max(1)).min(255) as u8;
        }
        // quality
        frame[off + 116..off + 120].copy_from_slice(&0u32.to_be_bytes());
        // LAME style extension. The "Lavf" prefix is what makes readers (ffmpeg included)
        // honour the delay / padding fields.
        let ext = &mut frame[off + 120..off + 156];
        if self.initial_padding >= DECODER_DELAY {
            ext[..9].copy_from_slice(b"Lavf.FFFm");
            let delay = (self.initial_padding - DECODER_DELAY).min(4095);
            // End padding: what the last frame holds beyond the end of the stream, plus
            // the decoder delay (the reader subtracts it again).
            let padding = (self.last_short + DECODER_DELAY).min(4095);
            ext[21] = (delay >> 4) as u8;
            ext[22] = ((delay & 15) << 4) as u8 | (padding >> 8) as u8;
            ext[23] = padding as u8;
        }
        ext[28..32].copy_from_slice(&bytes.to_be_bytes());
        ext[32..34].copy_from_slice(&self.music_crc.to_be_bytes());
        let tag_crc = crc16_lame(&frame[..off + 154], 0);
        frame[off + 154..off + 156].copy_from_slice(&tag_crc.to_be_bytes());
    }
}

impl Muxer for Mp3Muxer {
    fn set_chapters(&mut self, chapters: &[fffmpeg_core::Chapter]) {
        self.chapters = chapters.to_vec();
    }
    fn write_header(&mut self, streams: &[Stream], metadata: &Metadata) -> Result<()> {
        let is_audio = |s: &Stream| matches!(s.params.codec_id, CodecId::Mp1 | CodecId::Mp2 | CodecId::Mp3);
        let audio: Vec<usize> = (0..streams.len()).filter(|&i| is_audio(&streams[i])).collect();
        let pics: Vec<usize> = (0..streams.len())
            .filter(|&i| streams[i].params.is_video() && id3::Picture::mime_for(streams[i].params.codec_id).is_some())
            .collect();
        if audio.len() != 1 || audio.len() + pics.len() != streams.len() || (!self.rich && !pics.is_empty()) {
            return Err(Error::arg(
                "the MPEG audio muxers take exactly one mp1 / mp2 / mp3 stream (mp3: plus attached pictures)",
            ));
        }
        if !pics.is_empty() && self.id3v2_version == 0 {
            return Err(Error::arg("mp3 muxer: attached pictures need an ID3v2 tag (id3v2_version 3 or 4)"));
        }
        self.audio_index = audio[0];
        self.pic_streams = pics.iter().map(|&i| (i, streams[i].clone())).collect();
        self.pictures = vec![None; pics.len()];
        let ast = &streams[audio[0]];
        self.initial_padding = ast.params.initial_padding;
        self.bit_rate = ast.params.bit_rate;
        // Only the container's tags go into the ID3 tags (ffmpeg ignores the stream's).
        self.metadata = metadata.clone();
        self.header_written = true;
        if self.pic_streams.is_empty() {
            self.start()?;
        }
        Ok(())
    }

    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        if !self.header_written {
            return Err(Error::arg("mp3 muxer: write_header was not called"));
        }
        if packet.data.is_empty() {
            return Ok(());
        }
        if packet.stream_index != self.audio_index {
            // An attached picture: the first packet of its stream goes into the tag.
            if let Some(slot) = self.pic_streams.iter().position(|(i, _)| *i == packet.stream_index) {
                if !self.started && self.pictures[slot].is_none() {
                    self.pictures[slot] = id3::Picture::from_stream(&self.pic_streams[slot].1, &packet.data);
                    if self.pictures.iter().all(|p| p.is_some()) {
                        self.start()?;
                    }
                }
            }
            return Ok(());
        }
        if !self.started {
            self.queue.push(packet.clone());
            return Ok(());
        }
        self.write_audio(packet)
    }

    fn write_trailer(&mut self) -> Result<()> {
        if !self.header_written {
            return Err(Error::arg("mp3 muxer: write_header was not called"));
        }
        if !self.started {
            self.start()?;
        }
        // ffmpeg 8 writes no ID3v1 tag either when the ID3v2 tag is switched off
        // (`-id3v2_version 0 -write_id3v1 1` leaves the file without any tag).
        if self.rich && self.write_id3v1 && self.id3v2_version != 0 && !self.metadata.is_empty() {
            self.out.write(&id3::build_id3v1(&self.metadata))?;
        }
        if let Some((pos, mut frame, off)) = self.xing.take() {
            self.fill_xing(&mut frame, off);
            self.out.seek(pos)?;
            self.out.write(&frame)?;
            self.out.seek_end()?;
        }
        self.out.flush()
    }
}

impl Mp3Muxer {
    /// Write the ID3v2 tag (with the pictures received so far) and the queued audio.
    fn start(&mut self) -> Result<()> {
        self.started = true;
        if self.rich && self.id3v2_version != 0 {
            let pics: Vec<id3::Picture> = self.pictures.drain(..).flatten().collect();
            let tag = id3::build_id3v2_with(&self.metadata, self.id3v2_version, &pics, &self.chapters);
            self.out.write(&tag)?;
        }
        for p in std::mem::take(&mut self.queue) {
            self.write_audio(&p)?;
        }
        Ok(())
    }

    fn write_audio(&mut self, packet: &Packet) -> Result<()> {
        let header = MpaHeader::parse(&packet.data);
        if self.frames == 0 && self.rich && self.write_xing && self.out.is_seekable() {
            if let Some((frame, off)) = build_xing_frame(&packet.data, self.bit_rate) {
                let pos = self.out.tell();
                self.out.write(&frame)?;
                self.xing = Some((pos, frame, off));
            }
        }
        if let Some(h) = header {
            if self.first.is_some_and(|f| f.bit_rate != h.bit_rate) {
                self.vbr = true;
            }
            self.first.get_or_insert(h);
        }
        self.frames += 1;
        self.audio_bytes += packet.data.len() as u64;
        if let Some((_, xing, _)) = &self.xing {
            // Seek table: the end of every `toc_step`-th frame, counted from the Xing
            // frame; when full, every other entry goes and the step doubles.
            self.toc_seen += 1;
            if self.toc_seen == self.toc_step {
                self.toc_seen = 0;
                self.positions.push(xing.len() as u64 + self.audio_bytes);
                if self.positions.len() == XING_SEEK_POINTS {
                    let mut i = 0;
                    self.positions.retain(|_| {
                        i += 1;
                        i % 2 == 0
                    });
                    self.toc_step *= 2;
                }
            }
        }
        if self.xing.is_some() {
            self.music_crc = crc16_lame(&packet.data, self.music_crc);
            self.last_short = packet.discard_padding;
            if packet.discard_padding > 0 {
                // exact, from the source
            } else if let (Some(h), true) = (header, packet.duration > 0 && packet.time_base.is_valid()) {
                let have = rescale(packet.duration, packet.time_base, Rational::new(1, h.sample_rate.max(1) as i64));
                if have > 0 && have < h.samples as i64 {
                    self.last_short = (h.samples as i64 - have) as u32;
                }
            }
        }
        self.out.write(&packet.data)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::testutil::{ffmpeg, ffprobe, have, TempDir};

    /// A syntactically valid frame with pseudo-random payload.
    fn fake_frame(head: [u8; 4], seed: u64) -> Vec<u8> {
        let h = MpaHeader::parse(&head).unwrap();
        let mut s = seed.wrapping_mul(0x9e3779b97f4a7c15) | 1;
        let mut f: Vec<u8> = (0..h.frame_size)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                // Avoid accidental sync words inside the payload.
                (s as u8) & 0x7f
            })
            .collect();
        f[..4].copy_from_slice(&head);
        f
    }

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

    #[test]
    fn header_parsing() {
        // MPEG-1 layer 3, 128 kbit/s, 44.1 kHz, joint stereo
        let h = MpaHeader::parse(&[0xff, 0xfb, 0x90, 0x64]).unwrap();
        assert_eq!((h.version, h.layer, h.sample_rate, h.channels, h.bit_rate), (1, 3, 44100, 2, 128_000));
        assert_eq!((h.frame_size, h.samples), (417, 1152));
        assert_eq!(MpaHeader::parse(&[0xff, 0xfb, 0x92, 0x64]).unwrap().frame_size, 418);
        // MPEG-2 layer 3, 64 kbit/s, 22.05 kHz, mono
        let h = MpaHeader::parse(&[0xff, 0xf3, 0x80, 0xc4]).unwrap();
        assert_eq!((h.version, h.layer, h.sample_rate, h.channels, h.samples), (2, 3, 22050, 1, 576));
        assert_eq!(h.frame_size, 208);
        // MPEG-1 layer 2, 192 kbit/s, 48 kHz
        let h = MpaHeader::parse(&[0xff, 0xfd, 0xa4, 0x04]).unwrap();
        assert_eq!((h.layer, h.bit_rate, h.frame_size, h.codec_id()), (2, 192_000, 576, CodecId::Mp2));
        // MPEG-1 layer 1, 256 kbit/s, 32 kHz
        let h = MpaHeader::parse(&[0xff, 0xff, 0x88, 0x04]).unwrap();
        assert_eq!((h.layer, h.frame_size, h.samples, h.codec_id()), (1, 384, 384, CodecId::Mp1));
        // MPEG-2.5 layer 3, 8 kHz
        let h = MpaHeader::parse(&[0xff, 0xe3, 0x28, 0xc4]).unwrap();
        assert_eq!((h.version, h.sample_rate), (25, 8000));
        for bad in [
            [0xff, 0xfb, 0xf0, 0x64],
            [0xff, 0xfb, 0x00, 0x64],
            [0xff, 0xfb, 0x9c, 0x64],
            [0xff, 0xe9, 0x90, 0x64],
            [0xff, 0xf9, 0x90, 0x64],
            [0x00, 0xfb, 0x90, 0x64],
        ] {
            assert!(MpaHeader::parse(&bad).is_none(), "{bad:x?}");
        }
    }

    fn mux_to_memory(frames: &[Vec<u8>], meta: &Metadata, opts: &Options, path: &str) {
        let mut m = create(Output::create(path).unwrap(), opts).unwrap();
        let h = MpaHeader::parse(&frames[0]).unwrap();
        let mut params = CodecParameters::audio(h.codec_id(), h.sample_rate, h.channels, SampleFormat::F32);
        params.initial_padding = 1105;
        m.write_header(&[Stream::new(0, params, Rational::new(1, h.sample_rate as i64))], meta).unwrap();
        for f in frames {
            m.write_packet(&Packet::new(0, f.clone())).unwrap();
        }
        m.write_trailer().unwrap();
    }

    #[test]
    fn roundtrip_with_tags_xing_and_seeking() {
        let dir = TempDir::new("mp3-rt");
        // VBR: alternate 128 and 192 kbit/s frames, some with padding.
        let frames: Vec<Vec<u8>> = (0..400u64)
            .map(|i| {
                fake_frame([0xff, 0xfb, if i % 3 == 0 { 0xb0 } else { 0x90 } | if i % 5 == 0 { 2 } else { 0 }, 0x64], i)
            })
            .collect();
        let mut meta = Metadata::new();
        meta.set("title", "Début ✓");
        meta.set("artist", "Somebody");
        meta.set("track", "5/9");
        meta.set("genre", "Jazz");
        let path = dir.path("rt.mp3");
        let mut opts = Options::new();
        opts.set("write_id3v1", "1");
        mux_to_memory(&frames, &meta, &opts, &path);
        let raw = std::fs::read(&path).unwrap();
        assert_eq!(&raw[..3], b"ID3");
        assert_eq!(&raw[raw.len() - 128..raw.len() - 125], b"TAG");
        assert_eq!(probe(&ProbeData { buf: &raw[..raw.len().min(65536)], filename: "x" }), 85);

        let mut d = open(Input::open(&path).unwrap(), &Options::new()).unwrap();
        assert_eq!(d.metadata().get("title"), Some("Début ✓"));
        assert_eq!(d.metadata().get("track"), Some("5/9"));
        assert_eq!(d.metadata().get("genre"), Some("Jazz"));
        let st = d.streams()[0].clone();
        assert_eq!(st.params.codec_id, CodecId::Mp3);
        // ffmpeg's MP3 time base: 14112000 ticks per second, 320 per sample at 44.1 kHz
        const T: i64 = 320;
        assert_eq!(st.time_base, Rational::new(1, 14_112_000));
        // without the encoder delay the LAME tag declares
        assert_eq!(st.duration, Some((400 * 1152 - 1105) * T));
        assert_eq!(st.nb_frames, Some(400));
        assert_eq!(st.params.initial_padding, 1105);
        let total: usize = frames.iter().map(|f| f.len()).sum();
        let expect_rate = total as f64 * 8.0 * 44100.0 / (400.0 * 1152.0);
        assert!((st.params.bit_rate as f64 - expect_rate).abs() / expect_rate < 0.01, "{}", st.params.bit_rate);
        let packets = read_all(d.as_mut());
        assert_eq!(packets.len(), frames.len());
        for (i, (p, f)) in packets.iter().zip(&frames).enumerate() {
            assert_eq!(&p.data, f, "frame {i}");
            assert_eq!(p.pts, Some(i as i64 * 1152 * T));
            assert_eq!(p.duration, 1152 * T);
        }
        // Exact seeking (with the layer 3 pre-roll of two frames).
        for target_frame in [250usize, 3, 399, 0, 120, 10_000] {
            let ts = (target_frame as i64 * 1152 + 500) * 1_000_000 / 44100;
            d.seek(ts).unwrap();
            let p = d.read_packet().unwrap();
            let want = target_frame.min(399).saturating_sub(2);
            assert_eq!(p.pts, Some(want as i64 * 1152 * T), "seek to frame {target_frame}");
            assert_eq!(p.data, frames[want]);
        }
        // TOC based seeking is approximate but must land on a real frame near the target.
        let mut o = Options::new();
        o.set("usetoc", "1");
        let mut d = open(Input::open(&path).unwrap(), &o).unwrap();
        d.seek(200 * 1152 * 1_000_000 / 44100).unwrap();
        let p = d.read_packet().unwrap();
        let landed = frames.iter().position(|f| *f == p.data).expect("a real frame");
        assert!((190..=210).contains(&landed), "TOC seek landed on frame {landed}");
    }

    #[test]
    fn joined_files_of_different_rates() {
        let a: Vec<Vec<u8>> = (0..20u64).map(|i| fake_frame([0xff, 0xfb, 0x90, 0x64], i)).collect();
        let b: Vec<Vec<u8>> = (0..20u64).map(|i| fake_frame([0xff, 0xf3, 0x80, 0x64], i)).collect();
        let raw = [a.concat(), b"ID3\x03\0\0\0\0\0\x05hello".to_vec(), b.concat()].concat();
        let mut d = open(Input::from_memory(raw, "joined.mp3"), &Options::new()).unwrap();
        let packets = read_all(d.as_mut());
        assert_eq!(packets.len(), 40);
        // 1152 samples at 44.1 kHz last as long as 576 at 22.05 kHz
        assert!(packets.windows(2).all(|p| p[1].pts.unwrap() - p[0].pts.unwrap() == p[0].duration));
        assert!(packets.iter().all(|p| p.duration == packets[0].duration));
        // into the second part, and back to the last frames of the first one
        for (us, from, to) in [(700_000, 22, 27), (500_000, 15, 20), (0, 0, 1)] {
            d.seek(us).unwrap();
            let p = d.read_packet().unwrap();
            let i = packets.iter().position(|q| q.pts == p.pts).unwrap();
            assert!((from..to).contains(&i), "{us}: {i}");
            assert_eq!(p.data, packets[i].data);
            assert_eq!(read_all(d.as_mut()).len(), 39 - i);
        }
    }

    #[test]
    fn junk_and_damage_are_skipped() {
        let frames: Vec<Vec<u8>> = (0..60u64).map(|i| fake_frame([0xff, 0xfb, 0x90, 0x64], i)).collect();
        let mut raw = vec![0x55u8; 777];
        for (i, f) in frames.iter().enumerate() {
            raw.extend_from_slice(f);
            if i == 20 {
                raw.extend_from_slice(&[0xff, 0xfb, 0x12, 0x34, 0xff, 0xff, 0xff]);
            }
        }
        raw.truncate(raw.len() - 100); // truncated last frame
        let mut d = open(Input::from_memory(raw.clone(), "junk.mp3"), &Options::new()).unwrap();
        let packets = read_all(d.as_mut());
        assert_eq!(packets.len(), 60);
        assert_eq!(packets[59].data, frames[59][..frames[59].len() - 100]);
        for (i, (p, f)) in packets[..59].iter().zip(&frames).enumerate() {
            // (what lies between two frames comes in front of the second one, as from ffmpeg)
            let junk = if i == 21 { 7 } else { 0 };
            assert_eq!(&p.data[junk..], &f[..], "frame {i}");
        }
        assert!(open(Input::from_memory(vec![0u8; 5000], "zero.mp3"), &Options::new()).is_err());
        assert!(open(Input::from_memory(vec![0xffu8; 5000], "ff.mp3"), &Options::new()).is_err());
        // Non-seekable input works too.
        let mut d = open(Input::from_reader(Box::new(std::io::Cursor::new(raw)), "pipe"), &Options::new()).unwrap();
        let piped = read_all(d.as_mut());
        assert_eq!(piped.len(), 60);
        assert!(piped[..59].iter().zip(&frames).all(|(p, f)| p.data.ends_with(f)));
        assert!(d.seek(0).is_err());
    }

    #[test]
    fn ffmpeg_interop() {
        if !have("ffmpeg") || !have("ffprobe") {
            eprintln!("ffmpeg not found: skipping");
            return;
        }
        let dir = TempDir::new("mp3-ff");
        let encoders = String::from_utf8_lossy(
            &std::process::Command::new("ffmpeg").args(["-hide_banner", "-encoders"]).output().unwrap().stdout,
        )
        .into_owned();
        let src = "sine=frequency=500:sample_rate=44100:duration=5";
        let mut cases: Vec<(&str, Vec<&str>, CodecId)> =
            vec![("a.mp2", vec!["-c:a", "mp2", "-b:a", "192k"], CodecId::Mp2)];
        if encoders.contains("libmp3lame") {
            cases.push(("cbr.mp3", vec!["-c:a", "libmp3lame", "-b:a", "128k"], CodecId::Mp3));
            cases.push(("vbr.mp3", vec!["-c:a", "libmp3lame", "-q:a", "4", "-ac", "2"], CodecId::Mp3));
            cases.push((
                "lsf.mp3",
                vec!["-c:a", "libmp3lame", "-ar", "16000", "-ac", "1", "-b:a", "32k", "-id3v2_version", "3"],
                CodecId::Mp3,
            ));
        }
        for (name, args, codec) in &cases {
            let path = dir.path(name);
            let mut a = vec!["-f", "lavfi", "-i", src];
            a.extend_from_slice(args);
            a.extend_from_slice(&[
                "-metadata",
                "title=Tést Title",
                "-metadata",
                "artist=An Artist",
                "-metadata",
                "genre=Rock",
                path.as_str(),
            ]);
            ffmpeg(&a);
            let raw = std::fs::read(&path).unwrap();
            assert!(probe(&ProbeData { buf: &raw[..raw.len().min(65536)], filename: "x" }) >= 60, "{name}: probe");
            let mut d = open(Input::open(&path).unwrap(), &Options::new()).unwrap();
            let st = d.streams()[0].clone();
            assert_eq!(st.params.codec_id, *codec, "{name}");
            if *codec == CodecId::Mp3 {
                assert_eq!(d.metadata().get_ci("title"), Some("Tést Title"), "{name}");
                assert_eq!(d.metadata().get_ci("genre"), Some("Rock"), "{name}");
                assert!(st.params.initial_padding >= 529 + 576, "{name}: encoder delay {}", st.params.initial_padding);
            }
            let ours = read_all(d.as_mut());
            let out = ffprobe(&["-show_entries", "packet=size,duration_time", "-of", "csv=p=0", &path]);
            let theirs: Vec<usize> =
                out.lines().filter_map(|l| l.split(',').nth(1).and_then(|s| s.trim().parse().ok())).collect();
            let sizes: Vec<usize> = ours.iter().map(|p| p.data.len()).collect();
            assert_eq!(sizes, theirs, "{name}: packet sizes");
            let dur = st.duration.unwrap() as f64 * st.time_base.as_f64();
            assert!((dur - 5.0).abs() < 0.1, "{name}: duration {dur}");
            // Remux and let ffmpeg read it back.
            let remux = dir.path(&format!("re-{name}"));
            let mut meta = Metadata::new();
            meta.set("title", "Remuxéd");
            meta.set("album", "Album");
            let mut m = if *codec == CodecId::Mp3 {
                create(Output::create(&remux).unwrap(), &Options::new())
            } else {
                create_mp2(Output::create(&remux).unwrap(), &Options::new())
            }
            .unwrap();
            m.write_header(&[st.clone()], &meta).unwrap();
            for p in &ours {
                m.write_packet(p).unwrap();
            }
            m.write_trailer().unwrap();
            let out = ffprobe(&[
                "-show_entries",
                "packet=size:format=duration:format_tags=title,album:stream=codec_name",
                "-of",
                "default=nw=1",
                &remux,
            ]);
            let again: Vec<usize> =
                out.lines().filter_map(|l| l.strip_prefix("size=").and_then(|s| s.parse().ok())).collect();
            assert_eq!(again, theirs, "{name}: remuxed packet sizes");
            let d2: f64 = out.lines().find_map(|l| l.strip_prefix("duration=")).unwrap().parse().unwrap();
            assert!((d2 - 5.0).abs() < 0.1, "{name}: remuxed duration {d2}");
            if *codec == CodecId::Mp3 {
                assert!(out.contains("TAG:title=Remuxéd") && out.contains("TAG:album=Album"), "{name}: {out}");
                // Our Xing frame must agree with what we parse back.
                let d = open(Input::open(&remux).unwrap(), &Options::new()).unwrap();
                assert_eq!(d.streams()[0].nb_frames, Some(ours.len() as u64), "{name}");
                assert_eq!(d.streams()[0].params.initial_padding, st.params.initial_padding, "{name}");
            }
            ffmpeg(&["-xerror", "-i", &remux, "-f", "null", "-"]);
        }
    }
}
