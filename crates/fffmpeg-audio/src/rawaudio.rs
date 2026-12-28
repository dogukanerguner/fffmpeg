//! Generic demuxer for self-framing audio elementary streams (ADTS AAC, AC-3,
//! E-AC-3): every frame starts with a sync word and a header that gives its size.
use crate::id3;
use fffmpeg_core::{rescale, CodecParameters, Demuxer, Error, Input, Metadata, Packet, Rational, Result, Stream};

/// Describes the framing of one elementary stream type.
pub(crate) trait Framing: Send + 'static {
    type Header: Copy + Send;
    /// Bytes needed to parse a header.
    const HEADER_LEN: usize;
    /// Parse a header at the start of `buf` (`buf.len() >= HEADER_LEN`).
    fn parse(buf: &[u8]) -> Option<Self::Header>;
    /// Size of the whole frame in bytes (never 0).
    fn frame_size(h: &Self::Header) -> usize;
    /// Samples per channel coded by the frame.
    fn samples(h: &Self::Header) -> u32;
    fn sample_rate(h: &Self::Header) -> u32;
    /// Do both headers belong to the same stream?
    fn compatible(a: &Self::Header, b: &Self::Header) -> bool;
    /// The frame `h` continues the packet started by the previous frame. Such a frame
    /// never starts a packet: one without its leading frame is skipped.
    fn continues_packet(_h: &Self::Header) -> bool {
        false
    }
    /// A frame cut short by the end of the stream is still delivered (as ffmpeg's
    /// parsers do for these codecs; the decoder conceals it).
    const KEEP_TRUNCATED: bool = false;
    /// Every frame lasts as long as one of the first rate, whatever its own is (what ffmpeg
    /// counts for ADTS).
    const EVEN_STEPS: bool = false;
    /// Bytes to strip from the start of each frame to get the packet payload. (A frame unlike
    /// the first one keeps them: they say how to decode it.)
    fn payload_offset(_h: &Self::Header) -> usize {
        0
    }
    /// The parameters of a stream that starts with the frame `h`; `buf` starts with it, too.
    fn params(h: &Self::Header, buf: &[u8]) -> CodecParameters;
}

/// Number of consecutive compatible frames starting at `buf[pos]` (at most `max`).
pub(crate) fn chain_len<F: Framing>(buf: &[u8], mut pos: usize, max: usize) -> usize {
    let mut n = 0;
    let mut first: Option<F::Header> = None;
    while n < max {
        let Some(h) = buf.get(pos..).filter(|b| b.len() >= F::HEADER_LEN).and_then(F::parse) else { break };
        if first.is_some_and(|f| !F::compatible(&f, &h)) {
            break;
        }
        first.get_or_insert(h);
        n += 1;
        pos += F::frame_size(&h);
    }
    n
}

/// Probe score from the frames at the start of the buffer (after ID3v2 tags).
pub(crate) fn probe_score<F: Framing>(buf: &[u8], accept: impl Fn(&F::Header) -> bool) -> u32 {
    let off = id3::id3v2_prefix_len(buf);
    let Some(buf) = buf.get(off..) else { return 0 };
    if buf.len() < F::HEADER_LEN || !F::parse(buf).is_some_and(|h| accept(&h)) {
        return 0;
    }
    match chain_len::<F>(buf, 0, 8) {
        8.. => 90,
        4..=7 => 80,
        2..=3 => 51,
        _ => 0,
    }
}

const INDEX_STEP: u64 = 32;
const WINDOW: usize = 64 << 10;
/// Frames in a row that show that the stream goes on with other parameters.
const NEW_KIND: usize = 4;

pub(crate) struct FramedDemuxer<F: Framing> {
    input: Input,
    streams: Vec<Stream>,
    metadata: Metadata,
    /// The kind of frames at the start of the file, and at the current position.
    origin: F::Header,
    first: F::Header,
    data_start: u64,
    sample_pos: i64,
    frame_pos: u64,
    /// (offset, first sample) of every `INDEX_STEP`-th frame.
    index: Vec<(u64, i64)>,
}

/// Position the input on the next frame start that is followed by more frames.
fn sync<F: Framing>(input: &mut Input, like: Option<&F::Header>, max_scan: u64) -> Result<F::Header> {
    let mut scanned = 0u64;
    loop {
        let buf = input.peek(WINDOW)?;
        if buf.len() < F::HEADER_LEN {
            return Err(Error::Eof);
        }
        let at_eof = buf.len() < WINDOW;
        let usable = if at_eof { buf.len() - F::HEADER_LEN + 1 } else { WINDOW / 2 };
        let need = if like.is_some() { 2 } else { 3 };
        let mut hit = None;
        for pos in 0..usable {
            let Some(h) = F::parse(&buf[pos..]) else { continue };
            if F::continues_packet(&h) {
                continue;
            }
            let other = like.is_some_and(|l| !F::compatible(l, &h));
            let need = if other { NEW_KIND } else { need };
            let chain = chain_len::<F>(buf, pos, need);
            let size = F::frame_size(&h);
            // At the end of the file fewer frames can follow.
            let tail_ok = at_eof
                && chain >= if other { 2 } else { 1 }
                && pos + size <= buf.len()
                && pos + size * chain + F::HEADER_LEN > buf.len();
            if chain >= need || tail_ok {
                hit = Some((pos, h));
                break;
            }
        }
        match hit {
            Some((pos, h)) => {
                input.skip(pos as u64)?;
                return Ok(h);
            }
            None if at_eof => return Err(Error::Eof),
            None => {
                input.skip(usable as u64)?;
                scanned += usable as u64;
                if scanned > max_scan {
                    return Err(Error::invalid("no audio frame found"));
                }
            }
        }
    }
}

impl<F: Framing> FramedDemuxer<F> {
    pub(crate) fn open(mut input: Input) -> Result<FramedDemuxer<F>> {
        let mut metadata = Metadata::new();
        id3::read_id3v2(&mut input, &mut metadata)?;
        let first = match sync::<F>(&mut input, None, 8 << 20) {
            Ok(h) => h,
            Err(Error::Eof) => return Err(Error::invalid("no audio frame found")),
            Err(e) => return Err(e),
        };
        let data_start = input.tell();
        let rate = F::sample_rate(&first).max(1);
        let mut stream = Stream::new(0, F::params(&first, input.peek(WINDOW)?), Rational::new(1, rate as i64));
        stream.start_time = Some(0);
        // Estimate duration and bit rate from the frames at the start of the file.
        let buf = input.peek(WINDOW)?;
        let (mut bytes, mut samples, mut pos) = (0u64, 0u64, 0usize);
        while let Some(h) = buf.get(pos..).filter(|b| b.len() >= F::HEADER_LEN).and_then(F::parse) {
            if !F::compatible(&first, &h) || pos + F::frame_size(&h) > buf.len() {
                break;
            }
            bytes += F::frame_size(&h) as u64;
            samples += F::samples(&h) as u64;
            pos += F::frame_size(&h);
        }
        if bytes > 0 && samples > 0 {
            if stream.params.bit_rate == 0 {
                stream.params.bit_rate = (bytes as u128 * 8 * rate as u128 / samples as u128) as u64;
            }
            if let Some(size) = input.size() {
                let total = size.saturating_sub(data_start) as u128;
                stream.duration = Some((total * samples as u128 / bytes as u128) as i64);
            }
        }
        Ok(FramedDemuxer {
            input,
            streams: vec![stream],
            metadata,
            origin: first,
            first,
            data_start,
            sample_pos: 0,
            frame_pos: 0,
            index: Vec::new(),
        })
    }

    /// Header of the frame at the current position, resynchronising when needed.
    fn next_header(&mut self) -> Result<F::Header> {
        loop {
            let first = self.first;
            let buf = self.input.peek(16 << 10)?;
            if buf.len() < F::HEADER_LEN {
                return Err(Error::Eof);
            }
            let Some(h) = F::parse(buf).filter(|h| F::compatible(&first, h)) else { break };
            let size = F::frame_size(&h);
            let at_end = buf.len() < size + F::HEADER_LEN;
            if at_end || buf.get(size..).and_then(F::parse).is_some_and(|n| F::compatible(&first, &n)) {
                return Ok(h);
            }
            // A run of real frames starting inside this "frame" exposes a false sync.
            let real = (1..size.min(buf.len() - F::HEADER_LEN)).find(|&p| {
                F::parse(&buf[p..]).is_some_and(|n| F::compatible(&first, &n)) && chain_len::<F>(buf, p, 2) >= 2
            });
            match real {
                Some(p) => self.input.skip(p as u64)?,
                None => return Ok(h),
            }
        }
        let h = sync::<F>(&mut self.input, Some(&self.first), 16 << 20)?;
        self.first = h;
        Ok(h)
    }

    /// How long a frame lasts, in samples of the first rate.
    fn duration(&self, h: &F::Header) -> i64 {
        let (n, rate, first) = (F::samples(h) as i64, F::sample_rate(h), F::sample_rate(&self.origin));
        if F::EVEN_STEPS || rate == first {
            return n;
        }
        rescale(n, Rational::new(1, rate.max(1) as i64), Rational::new(1, first.max(1) as i64))
    }

    fn note_index(&mut self) {
        if self.frame_pos % INDEX_STEP == 0 && (self.frame_pos / INDEX_STEP) as usize == self.index.len() {
            self.index.push((self.input.tell(), self.sample_pos));
        }
    }
}

impl<F: Framing> Demuxer for FramedDemuxer<F> {
    fn streams(&self) -> &[Stream] {
        &self.streams
    }
    fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    fn read_packet(&mut self) -> Result<Packet> {
        let mut h = self.next_header()?;
        while F::continues_packet(&h) {
            // its leading frame was lost
            self.input.skip(F::frame_size(&h) as u64)?;
            h = self.next_header()?;
        }
        self.note_index();
        let pos = self.input.tell();
        let mut size = F::frame_size(&h);
        if F::KEEP_TRUNCATED {
            let left = self.input.peek(size)?.len();
            if left < F::HEADER_LEN {
                return Err(Error::Eof);
            }
            size = size.min(left);
        }
        let mut frame = self.input.read_vec(size)?;
        let same = F::compatible(&self.origin, &h);
        let skip = if same { F::payload_offset(&h).min(frame.len()) } else { 0 };
        if skip > 0 {
            frame.drain(..skip);
        }
        // Dependent frames (E-AC-3 substreams) travel with their independent frame.
        loop {
            let buf = self.input.peek(F::HEADER_LEN)?;
            if buf.len() < F::HEADER_LEN {
                break;
            }
            let Some(n) = F::parse(buf).filter(F::continues_packet) else { break };
            let mut size = F::frame_size(&n);
            if F::KEEP_TRUNCATED {
                size = size.min(self.input.peek(size)?.len());
            }
            match self.input.read_vec(size) {
                Ok(more) => frame.extend_from_slice(&more),
                Err(_) => break,
            }
        }
        let pts = self.sample_pos;
        let duration = self.duration(&h);
        self.sample_pos += duration;
        self.frame_pos += 1;
        Ok(Packet {
            stream_index: 0,
            data: frame,
            pts: Some(pts),
            dts: Some(pts),
            duration,
            time_base: self.streams[0].time_base,
            key: true,
            pos: Some(pos),
            ..Default::default()
        })
    }

    fn seek(&mut self, ts_us: i64) -> Result<()> {
        if !self.input.is_seekable() {
            return Err(Error::unsupported("cannot seek in a non-seekable stream"));
        }
        let goal = rescale(ts_us.max(0), Rational::MICROS, self.streams[0].time_base);
        // Walk the frame headers from the nearest indexed frame: exact and cheap.
        let slot = self.index.partition_point(|&(_, s)| s <= goal).saturating_sub(1);
        match self.index.get(slot) {
            Some(&(pos, sample)) => {
                self.input.seek(pos)?;
                self.frame_pos = slot as u64 * INDEX_STEP;
                self.sample_pos = sample;
            }
            None => {
                self.input.seek(self.data_start)?;
                self.frame_pos = 0;
                self.sample_pos = 0;
            }
        }
        let mut last = None;
        loop {
            let h = match self.next_header() {
                Ok(h) => h,
                Err(Error::Eof) => break,
                Err(e) => return Err(e),
            };
            if F::continues_packet(&h) {
                self.input.skip(F::frame_size(&h) as u64)?;
                continue;
            }
            self.note_index();
            if self.sample_pos + self.duration(&h) > goal {
                return Ok(());
            }
            last = Some((self.input.tell(), self.sample_pos, self.frame_pos));
            self.input.skip(F::frame_size(&h) as u64)?;
            self.sample_pos += F::samples(&h) as i64;
            self.frame_pos += 1;
        }
        // Past the end: land on the last frame.
        if let Some((pos, sample, frame)) = last {
            self.input.seek(pos)?;
            self.sample_pos = sample;
            self.frame_pos = frame;
        }
        Ok(())
    }
}
