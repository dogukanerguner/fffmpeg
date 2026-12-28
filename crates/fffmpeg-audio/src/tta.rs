//! True Audio (TTA1): lossless codec and its file format, from the published format description.
//!
//! A file is a 22-byte header, a table of frame sizes and the frames; both header and table end
//! in a CRC-32, as does every frame. A frame holds 256/245 seconds. Per sample and channel:
//! stereo decorrelation, a fixed first-order predictor, an adaptive sign-sign filter of eight
//! taps, an adaptive Golomb code with two parameters.
use fffmpeg_core::{
    rescale, AudioData, AudioFrame, CodecId, CodecParameters, Decoder, Demuxer, Encoder, EncoderConfig, Error, Frame,
    Input, Metadata, Muxer, Options, Output, Packet, ProbeData, Rational, Result, SampleFormat, Stream,
};
use std::collections::VecDeque;

const HEADER: usize = 22;
/// More samples per frame or frames per file than this are damage.
const MAX_FRAMES: u32 = 1 << 24;

/// CRC-32 as in zip files.
fn crc32(data: &[u8]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut t = [0u32; 256];
        let mut i = 0;
        while i < 256 {
            let mut c = i as u32;
            let mut k = 0;
            while k < 8 {
                c = if c & 1 != 0 { 0xedb8_8320 ^ (c >> 1) } else { c >> 1 };
                k += 1;
            }
            t[i] = c;
            i += 1;
        }
        t
    };
    !data.iter().fold(!0u32, |c, b| TABLE[((c ^ *b as u32) & 0xff) as usize] ^ (c >> 8))
}

/// What the header says.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Format {
    channels: u16,
    bits: u16,
    rate: u32,
    samples: u32,
}

impl Format {
    fn parse(d: &[u8]) -> Result<Format> {
        if d.len() < HEADER - 4 || &d[..4] != b"TTA1" {
            return Err(Error::invalid("tta: missing header"));
        }
        let u16at = |i: usize| u16::from_le_bytes([d[i], d[i + 1]]);
        let u32at = |i: usize| u32::from_le_bytes([d[i], d[i + 1], d[i + 2], d[i + 3]]);
        if u16at(4) != 1 {
            return Err(Error::unsupported(format!("tta: format {} (encrypted or unknown)", u16at(4))));
        }
        let f = Format { channels: u16at(6), bits: u16at(8), rate: u32at(10), samples: u32at(14) };
        if f.channels == 0 || f.channels > 16 || f.rate == 0 || f.rate > 1_000_000 {
            return Err(Error::invalid("tta: invalid channel count or sample rate"));
        }
        if !matches!(f.bits, 8 | 16 | 24) {
            return Err(Error::unsupported(format!("tta: {} bits per sample", f.bits)));
        }
        Ok(f)
    }

    fn header(&self) -> Vec<u8> {
        let mut h = b"TTA1\x01\0".to_vec();
        h.extend_from_slice(&self.channels.to_le_bytes());
        h.extend_from_slice(&self.bits.to_le_bytes());
        h.extend_from_slice(&self.rate.to_le_bytes());
        h.extend_from_slice(&self.samples.to_le_bytes());
        let crc = crc32(&h);
        h.extend_from_slice(&crc.to_le_bytes());
        h
    }

    fn frame_len(&self) -> usize {
        (256 * self.rate as u64 / 245).max(1) as usize
    }

    fn sample_fmt(&self) -> SampleFormat {
        match self.bits {
            8 => SampleFormat::U8,
            16 => SampleFormat::S16,
            _ => SampleFormat::S32,
        }
    }
}

// ---------------------------------------------------------------------------------------
// prediction and entropy coding
// ---------------------------------------------------------------------------------------

/// The adaptive filter: eight taps whose weights follow the sign of the last error.
struct Filter {
    shift: u32,
    error: i32,
    weight: [i32; 8],
    step: [i32; 8],
    past: [i32; 8],
}

impl Filter {
    fn new(bits: u16) -> Filter {
        let shift = match bits {
            16 => 9,
            _ => 10,
        };
        Filter { shift, error: 0, weight: [0; 8], step: [0; 8], past: [0; 8] }
    }

    /// Adapt the weights to the last error and predict the next value.
    fn predict(&mut self) -> i32 {
        let sign = self.error.signum();
        let mut sum = 1i32 << (self.shift - 1);
        for ((w, s), p) in self.weight.iter_mut().zip(&self.step).zip(&self.past) {
            *w = w.wrapping_add(s.wrapping_mul(sign));
            sum = sum.wrapping_add(w.wrapping_mul(*p));
        }
        sum >> self.shift
    }

    /// Take in the true value and its prediction error.
    fn update(&mut self, value: i32, error: i32) {
        self.error = error;
        self.step.copy_within(1..5, 0);
        self.step[4] = self.past[4] >> 30 | 1;
        self.step[5] = (self.past[5] >> 30 | 2) & !1;
        self.step[6] = (self.past[6] >> 30 | 2) & !1;
        self.step[7] = (self.past[7] >> 30 | 4) & !3;
        self.past.copy_within(1..5, 0);
        // the last four are the value and its first, second and third differences
        let (a, b, c) = (self.past[5], self.past[6], self.past[7]);
        self.past[7] = value;
        self.past[6] = value.wrapping_sub(c);
        self.past[5] = self.past[6].wrapping_sub(b);
        self.past[4] = self.past[5].wrapping_sub(a);
    }
}

/// The adaptive Golomb parameters of a channel.
struct Rice {
    k: [u32; 2],
    sum: [u32; 2],
}

impl Rice {
    fn adapt(&mut self, i: usize, v: u32) {
        let (k, sum) = (&mut self.k[i], &mut self.sum[i]);
        *sum = sum.wrapping_add(v).wrapping_sub(*sum >> 4);
        let limit = |k: u32| 1u64 << (k + 4);
        if *k > 0 && (*sum as u64) < limit(*k) {
            *k -= 1;
        } else if *sum as u64 > limit(*k + 1) && *k < 27 {
            *k += 1;
        }
    }
}

struct Channel {
    filter: Filter,
    rice: Rice,
    last: i32,
    /// Shift of the fixed predictor.
    fixed: u32,
}

impl Channel {
    fn new(bits: u16) -> Channel {
        Channel {
            filter: Filter::new(bits),
            rice: Rice { k: [10; 2], sum: [1 << 14; 2] },
            last: 0,
            fixed: if bits == 8 { 4 } else { 5 },
        }
    }

    fn fixed(&self) -> i32 {
        ((self.last as i64 * ((1 << self.fixed) - 1)) >> self.fixed) as i32
    }

    fn encode(&mut self, value: i32, out: &mut BitWriter) {
        let rest = value.wrapping_sub(self.fixed());
        self.last = value;
        let error = rest.wrapping_sub(self.filter.predict());
        self.filter.update(rest, error);
        let mut v = if error > 0 {
            (error as u32).wrapping_mul(2).wrapping_sub(1)
        } else {
            error.unsigned_abs().wrapping_mul(2)
        };
        let mut k = self.rice.k[0];
        self.rice.adapt(0, v);
        let mut ones = 0;
        if v >= 1 << k {
            v -= 1 << k;
            k = self.rice.k[1];
            self.rice.adapt(1, v);
            ones = 1 + (v >> k);
        }
        out.ones(ones);
        out.put(v & ((1 << k) - 1), k);
    }

    fn decode(&mut self, r: &mut BitReader) -> Result<i32> {
        let ones = r.ones()?;
        let v = if ones == 0 {
            r.get(self.rice.k[0])?
        } else {
            let k = self.rice.k[1];
            let low = r.get(k)?;
            let v = u32::try_from(((ones - 1) as u64) << k | low as u64)
                .map_err(|_| Error::invalid("tta: value out of range"))?;
            self.rice.adapt(1, v);
            v.wrapping_add(1 << self.rice.k[0])
        };
        self.rice.adapt(0, v);
        let error = if v & 1 != 0 { (v >> 1).wrapping_add(1) as i32 } else { ((v >> 1) as i32).wrapping_neg() };
        let rest = error.wrapping_add(self.filter.predict());
        self.filter.update(rest, error);
        self.last = rest.wrapping_add(self.fixed());
        Ok(self.last)
    }
}

/// Bits from the lowest one up.
#[derive(Default)]
struct BitWriter {
    out: Vec<u8>,
    acc: u64,
    n: u32,
}

impl BitWriter {
    fn put(&mut self, v: u32, n: u32) {
        self.acc |= (v as u64) << self.n;
        self.n += n;
        while self.n >= 8 {
            self.out.push(self.acc as u8);
            self.acc >>= 8;
            self.n -= 8;
        }
    }
    /// `n` ones and a zero.
    fn ones(&mut self, mut n: u32) {
        while n >= 24 {
            self.put((1 << 24) - 1, 24);
            n -= 24;
        }
        self.put((1 << n) - 1, n + 1);
    }
    fn finish(mut self) -> Vec<u8> {
        self.put(0, (8 - self.n % 8) % 8);
        self.out
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    acc: u64,
    n: u32,
}

impl BitReader<'_> {
    fn fill(&mut self) {
        while self.n <= 56 {
            let Some((b, rest)) = self.data.split_first() else { return };
            self.acc |= (*b as u64) << self.n;
            self.n += 8;
            self.data = rest;
        }
    }
    fn get(&mut self, n: u32) -> Result<u32> {
        self.fill();
        if self.n < n {
            return Err(Error::invalid("tta: frame cut short"));
        }
        let v = self.acc & ((1u64 << n) - 1);
        self.acc >>= n;
        self.n -= n;
        Ok(v as u32)
    }
    /// Nothing is left but less than a byte of zeros.
    fn at_padding(&mut self) -> bool {
        self.fill();
        self.n < 8 && self.acc == 0
    }
    /// The number of ones in front of the next zero.
    fn ones(&mut self) -> Result<u32> {
        let mut total = 0;
        loop {
            self.fill();
            if self.n == 0 {
                return Err(Error::invalid("tta: frame cut short"));
            }
            let run = self.acc.trailing_ones().min(self.n);
            total += run;
            if run < self.n {
                self.acc >>= run + 1;
                self.n -= run + 1;
                return Ok(total);
            }
            (self.acc, self.n) = (0, 0);
        }
    }
}

/// Code one frame of interleaved-by-plane samples.
fn encode_frame(planes: &[Vec<i32>], bits: u16) -> Vec<u8> {
    let mut chans: Vec<Channel> = planes.iter().map(|_| Channel::new(bits)).collect();
    let mut w = BitWriter::default();
    let last = planes.len() - 1;
    for i in 0..planes[0].len() {
        let mut before = 0i32;
        for (c, ch) in chans.iter_mut().enumerate() {
            let x = planes[c][i];
            let v = if c < last { planes[c + 1][i].wrapping_sub(x) } else { x.wrapping_sub(before / 2) };
            before = v;
            ch.encode(v, &mut w);
        }
    }
    let mut d = w.finish();
    let crc = crc32(&d);
    d.extend_from_slice(&crc.to_le_bytes());
    d
}

/// `least`: the length is not known exactly (Matroska rounds it to milliseconds). The frame
/// has this many samples or more, up to `samples`, and ends with its data. The zeros that fill
/// the last byte can look like samples: `about`, the length by the header, decides then.
fn decode_frame(
    data: &[u8],
    channels: usize,
    bits: u16,
    samples: usize,
    least: Option<usize>,
    about: usize,
) -> Result<Vec<Vec<i32>>> {
    let mut chans: Vec<Channel> = (0..channels).map(|_| Channel::new(bits)).collect();
    let mut r = BitReader { data, acc: 0, n: 0 };
    // (a sample takes a bit at least: no memory for more than there can be)
    let samples = samples.min(data.len().saturating_mul(8) / channels.max(1) + 1);
    let mut out = vec![Vec::with_capacity(samples); channels];
    let mut row = vec![0i32; channels];
    let mut may_end = None;
    for i in 0..samples {
        if may_end.is_none() && least.is_some_and(|n| i >= n) && r.at_padding() {
            may_end = Some(i);
        }
        let mut whole = Ok(());
        for (v, ch) in row.iter_mut().zip(&mut chans) {
            match ch.decode(&mut r) {
                Ok(x) => *v = x,
                Err(e) => whole = Err(e),
            }
        }
        match whole {
            Err(_) if may_end.is_some() => break,
            r => r?,
        }
        if channels > 1 {
            row[channels - 1] = row[channels - 1].wrapping_add(row[channels - 2] / 2);
            for c in (0..channels - 1).rev() {
                row[c] = row[c + 1].wrapping_sub(row[c]);
            }
        }
        for (o, v) in out.iter_mut().zip(&row) {
            o.push(*v);
        }
    }
    if let Some(first) = may_end {
        let n = about.clamp(first, out[0].len());
        out.iter_mut().for_each(|o| o.truncate(n));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------
// codec
// ---------------------------------------------------------------------------------------

pub struct TtaEncoder {
    params: CodecParameters,
    bits: u16,
    time_base: Rational,
    buf: Vec<Vec<i32>>,
    start: Option<i64>,
    done: i64,
    queue: VecDeque<Packet>,
    flushed: bool,
}

pub fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    let p = &cfg.params;
    if p.channels == 0 || p.channels > 16 || p.sample_rate == 0 {
        return Err(Error::arg("tta: channel count or sample rate not supported"));
    }
    let bits = match p.sample_fmt {
        Some(SampleFormat::U8) => 8,
        Some(SampleFormat::S16) | None => 16,
        _ => 24,
    };
    // the number of samples is not known yet: the muxer writes it
    let f = Format { channels: p.channels, bits, rate: p.sample_rate, samples: 0 };
    let mut params = CodecParameters::audio(CodecId::Tta, p.sample_rate, p.channels, f.sample_fmt());
    params.channel_mask = p.channel_mask;
    params.bits_per_sample = bits as u32;
    params.frame_size = f.frame_len() as u32;
    params.extradata = f.header();
    Ok(Box::new(TtaEncoder {
        params,
        bits,
        time_base: if cfg.time_base.is_valid() { cfg.time_base } else { Rational::new(1, p.sample_rate as i64) },
        buf: vec![Vec::new(); p.channels as usize],
        start: None,
        done: 0,
        queue: VecDeque::new(),
        flushed: false,
    }))
}

impl TtaEncoder {
    fn code(&mut self, all: bool) {
        let full = self.params.frame_size as usize;
        while self.buf[0].len() >= full || all && !self.buf[0].is_empty() {
            let n = full.min(self.buf[0].len());
            let block: Vec<Vec<i32>> = self.buf.iter_mut().map(|b| b.drain(..n).collect()).collect();
            let rate = Rational::new(1, self.params.sample_rate as i64);
            let at = |samples: i64| self.start.unwrap_or(0) + rescale(samples, rate, self.time_base);
            let pts = at(self.done);
            self.done += n as i64;
            self.queue.push_back(Packet {
                data: encode_frame(&block, self.bits),
                pts: Some(pts),
                dts: Some(pts),
                duration: at(self.done) - pts,
                time_base: self.time_base,
                key: true,
                ..Default::default()
            });
        }
    }
}

impl Encoder for TtaEncoder {
    fn params(&self) -> &CodecParameters {
        &self.params
    }
    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        let Frame::Audio(f) = frame else {
            return Err(Error::arg("tta encoder: expected an audio frame"));
        };
        if f.channels() != self.buf.len() {
            return Err(Error::arg("tta encoder: the channel count changed"));
        }
        if self.start.is_none() {
            self.start = Some(f.pts.map_or(0, |p| rescale(p, f.time_base, self.time_base)));
        }
        match (self.bits, &f.data) {
            (8, AudioData::U8(p)) => {
                self.buf.iter_mut().zip(p).for_each(|(b, p)| b.extend(p.iter().map(|v| *v as i32 - 128)))
            }
            (8, d) => {
                self.buf.iter_mut().zip(&d.to_s16()).for_each(|(b, p)| b.extend(p.iter().map(|v| (*v >> 8) as i32)))
            }
            (16, AudioData::S16(p)) => {
                self.buf.iter_mut().zip(p).for_each(|(b, p)| b.extend(p.iter().map(|v| *v as i32)))
            }
            (16, d) => self.buf.iter_mut().zip(&d.to_s16()).for_each(|(b, p)| b.extend(p.iter().map(|v| *v as i32))),
            (_, d) => self.buf.iter_mut().zip(&d.to_s32()).for_each(|(b, p)| b.extend(p.iter().map(|v| *v >> 8))),
        }
        self.code(false);
        Ok(())
    }
    fn receive_packet(&mut self) -> Result<Packet> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
            None if self.flushed => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }
    fn flush(&mut self) -> Result<()> {
        if !self.flushed {
            self.code(true);
            self.flushed = true;
        }
        Ok(())
    }
}

pub struct TtaDecoder {
    format: Format,
    mask: u64,
    queue: VecDeque<Frame>,
    flushed: bool,
    next: i64,
}

pub fn make_decoder(params: &CodecParameters, _opts: &Options) -> Result<Box<dyn Decoder>> {
    let format = Format::parse(&params.extradata)?;
    Ok(Box::new(TtaDecoder { format, mask: params.channel_mask, queue: VecDeque::new(), flushed: false, next: 0 }))
}

impl Decoder for TtaDecoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        let f = &self.format;
        let Some(body) = packet.data.len().checked_sub(4).filter(|n| *n > 0) else {
            return if packet.data.is_empty() { Ok(()) } else { Err(Error::invalid("tta: frame too short")) };
        };
        let (data, crc) = packet.data.split_at(body);
        if crc != crc32(data).to_le_bytes() {
            return Err(Error::invalid("tta: checksum mismatch"));
        }
        let rate = Rational::new(1, f.rate as i64);
        let mut samples = f.frame_len();
        let mut least = None;
        if packet.duration > 0 && packet.time_base.is_valid() {
            let given = rescale(packet.duration, packet.time_base, rate).max(1) as usize;
            // two ticks: the times of both ends are rounded
            let play = rescale(2, packet.time_base, rate).max(0) as usize;
            if play > 2 {
                least = Some(given.saturating_sub(play));
            } else {
                samples = samples.min(given);
            }
        } else {
            least = Some(0);
        }
        let about = match f.samples as usize % f.frame_len() {
            0 => f.frame_len(),
            n => n,
        };
        let planes = decode_frame(data, f.channels as usize, f.bits, samples, least, about)?;
        let n = planes[0].len();
        let data = match f.bits {
            8 => AudioData::U8(planes.iter().map(|p| p.iter().map(|v| (v + 128) as u8).collect()).collect()),
            16 => AudioData::S16(planes.iter().map(|p| p.iter().map(|v| *v as i16).collect()).collect()),
            _ => AudioData::S32(planes.iter().map(|p| p.iter().map(|v| v << 8).collect()).collect()),
        };
        let mut out = AudioFrame::new(data, f.rate);
        out.channel_mask = self.mask;
        let tb = if packet.time_base.is_valid() { packet.time_base } else { rate };
        let pts = packet.pts.unwrap_or(self.next);
        (out.pts, out.time_base) = (Some(pts), tb);
        self.next = pts + rescale(n as i64, rate, tb);
        self.queue.push_back(Frame::Audio(out));
        Ok(())
    }
    fn receive_frame(&mut self) -> Result<Frame> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None if self.flushed => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }
    fn flush(&mut self) -> Result<()> {
        self.flushed = true;
        Ok(())
    }
    fn reset(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }
}

// ---------------------------------------------------------------------------------------
// file format
// ---------------------------------------------------------------------------------------

pub fn probe(p: &ProbeData) -> u32 {
    let b = p.buf;
    if b.len() > 9 && &b[..4] == b"TTA1" && matches!(b[4], 1 | 2) && b[5] == 0 {
        80
    } else {
        0
    }
}

pub struct TtaDemuxer {
    input: Input,
    streams: Vec<Stream>,
    metadata: Metadata,
    /// Position and size of every frame.
    frames: Vec<(u64, u32)>,
    frame_len: u32,
    samples: u32,
    at: usize,
}

pub fn open(mut input: Input, _opts: &Options) -> Result<Box<dyn Demuxer>> {
    let header = input.read_vec(HEADER).map_err(|_| Error::invalid("tta: truncated header"))?;
    let f = Format::parse(&header)?;
    let frame_len = f.frame_len() as u32;
    let count = f.samples.div_ceil(frame_len);
    if count > MAX_FRAMES {
        return Err(Error::invalid("tta: too many frames"));
    }
    let table = input.read_vec(count as usize * 4 + 4).map_err(|_| Error::invalid("tta: truncated seek table"))?;
    let mut pos = (HEADER + table.len()) as u64;
    let mut frames = Vec::with_capacity(count as usize);
    for e in table[..count as usize * 4].chunks_exact(4) {
        let n = u32::from_le_bytes([e[0], e[1], e[2], e[3]]);
        frames.push((pos, n));
        pos += n as u64;
    }
    let mut metadata = Metadata::new();
    if input.is_seekable() {
        crate::ape::read(&mut input, &mut metadata);
        input.seek((HEADER + table.len()) as u64)?;
    }
    let mut p = CodecParameters::audio(CodecId::Tta, f.rate, f.channels, f.sample_fmt());
    p.bits_per_sample = f.bits as u32;
    p.frame_size = frame_len;
    p.extradata = header;
    let mut st = Stream::new(0, p, Rational::new(1, f.rate as i64));
    st.start_time = Some(0);
    st.duration = Some(f.samples as i64);
    Ok(Box::new(TtaDemuxer { input, streams: vec![st], metadata, frames, frame_len, samples: f.samples, at: 0 }))
}

impl Demuxer for TtaDemuxer {
    fn streams(&self) -> &[Stream] {
        &self.streams
    }
    fn metadata(&self) -> &Metadata {
        &self.metadata
    }
    fn read_packet(&mut self) -> Result<Packet> {
        let Some(&(pos, size)) = self.frames.get(self.at) else { return Err(Error::Eof) };
        let data = self.input.read_up_to(size as usize)?;
        if data.is_empty() {
            return Err(Error::Eof);
        }
        let start = self.at as i64 * self.frame_len as i64;
        self.at += 1;
        let mut p = Packet::new(0, data);
        p.pts = Some(start);
        p.dts = p.pts;
        p.duration = (self.frame_len as i64).min(self.samples as i64 - start);
        p.time_base = self.streams[0].time_base;
        p.key = true;
        p.pos = Some(pos);
        Ok(p)
    }
    fn seek(&mut self, ts_us: i64) -> Result<()> {
        if !self.input.is_seekable() {
            return Err(Error::unsupported("tta: input is not seekable"));
        }
        let sample = rescale(ts_us.max(0), Rational::MICROS, self.streams[0].time_base);
        self.at = ((sample / self.frame_len as i64) as usize).min(self.frames.len().saturating_sub(1));
        match self.frames.get(self.at) {
            Some(f) => self.input.seek(f.0),
            None => Ok(()),
        }
    }
}

/// The table of frame sizes stands in front of the frames, so these wait for the end.
pub struct TtaMuxer {
    out: Output,
    format: Option<Format>,
    sizes: Vec<u32>,
    data: Vec<u8>,
    samples: u64,
    metadata: Metadata,
}

pub fn create(out: Output, _opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(TtaMuxer {
        out,
        format: None,
        sizes: Vec::new(),
        data: Vec::new(),
        samples: 0,
        metadata: Metadata::new(),
    }))
}

impl Muxer for TtaMuxer {
    fn write_header(&mut self, streams: &[Stream], metadata: &Metadata) -> Result<()> {
        match streams {
            [s] if s.params.codec_id == CodecId::Tta => self.format = Some(Format::parse(&s.params.extradata)?),
            _ => return Err(Error::arg("tta muxer: exactly one tta stream is needed")),
        }
        self.metadata = metadata.clone();
        Ok(())
    }
    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        let Some(f) = &self.format else {
            return Err(Error::invalid("muxer: write_header was not called"));
        };
        let n = rescale(packet.duration, packet.time_base, Rational::new(1, f.rate as i64));
        self.samples += n.clamp(0, f.frame_len() as i64) as u64;
        self.sizes.push(packet.data.len() as u32);
        self.data.extend_from_slice(&packet.data);
        Ok(())
    }
    fn write_trailer(&mut self) -> Result<()> {
        let Some(f) = &mut self.format else {
            return Err(Error::invalid("muxer: write_header was not called"));
        };
        f.samples = u32::try_from(self.samples).map_err(|_| Error::arg("tta muxer: too many samples"))?;
        self.out.write(&f.header())?;
        let table: Vec<u8> = self.sizes.iter().flat_map(|n| n.to_le_bytes()).collect();
        self.out.write(&table)?;
        self.out.write(&crc32(&table).to_le_bytes())?;
        self.out.write(&self.data)?;
        self.out.write(&crate::ape::render(&self.metadata))?;
        self.out.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize, bits: u16, seed: u32) -> Vec<i32> {
        let mut s = seed;
        (0..n)
            .map(|i| {
                s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let loud = if i % 700 < 350 { 0 } else { 3 };
                (s as i32 >> (32 - bits)) >> loud
            })
            .collect()
    }

    #[test]
    fn frames_come_back() {
        for (channels, bits) in [(1, 8), (1, 16), (2, 16), (2, 24), (6, 16), (3, 24)] {
            let planes: Vec<Vec<i32>> = (0..channels).map(|c| noise(3000, bits, c as u32 + 7)).collect();
            let d = encode_frame(&planes, bits);
            let body = &d[..d.len() - 4];
            assert!(decode_frame(body, channels, bits, 3000, None, 0).unwrap() == planes, "{channels} {bits}");
            assert!(decode_frame(body, channels, bits, 9000, Some(2950), 3000).unwrap() == planes, "{channels} {bits}");
            assert!(decode_frame(&d[..d.len() / 2], channels, bits, 3000, None, 0).is_err());
        }
        // silence takes next to nothing
        assert!(encode_frame(&[vec![0; 5000]], 16).len() < 1000);
    }

    #[test]
    fn header_of_a_file() {
        // from ffmpeg: 16 bit stereo, 44.1 kHz, 220500 samples
        let f = Format { channels: 2, bits: 16, rate: 44100, samples: 220_500 };
        let h = b"TTA1\x01\0\x02\0\x10\0\x44\xac\0\0\x54\x5d\x03\0\xfe\x0f\xa8\x44";
        assert_eq!(f.header(), h);
        assert_eq!((Format::parse(h).unwrap(), f.frame_len()), (f, 46080));
        for n in 0..h.len() {
            let _ = open(Input::from_memory(h[..n].to_vec(), "x"), &Options::new());
            let mut bad = h.to_vec();
            bad[n] ^= 0xff;
            let _ = open(Input::from_memory(bad, "x"), &Options::new());
        }
    }
}
