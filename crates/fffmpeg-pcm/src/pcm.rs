//! Linear PCM and G.711 (A-law / mu-law) codecs.
//!
//! Packets hold interleaved samples in the codec's byte order; frames are planar.
use fffmpeg_core::{
    rescale, AudioData, AudioFrame, CodecId, CodecParameters, Decoder, Encoder, EncoderConfig, Error, Frame, MediaType,
    Options, Packet, Rational, Result, SampleFormat,
};
use std::collections::VecDeque;

/// Bytes per coded sample and the natural decoded sample format of a PCM-like codec.
pub fn pcm_layout(id: CodecId) -> Option<(usize, SampleFormat)> {
    use CodecId::*;
    Some(match id {
        PcmU8 | PcmS8 => (1, SampleFormat::U8),
        PcmAlaw | PcmMulaw => (1, SampleFormat::S16),
        PcmS16le | PcmS16be | PcmU16le | PcmU16be => (2, SampleFormat::S16),
        PcmS24le | PcmS24be | PcmU24le | PcmU24be => (3, SampleFormat::S32),
        PcmS32le | PcmS32be | PcmU32le | PcmU32be => (4, SampleFormat::S32),
        PcmF32le | PcmF32be => (4, SampleFormat::F32),
        PcmF64le | PcmF64be => (8, SampleFormat::F64),
        _ => return None,
    })
}

// ---------------------------------------------------------------------------------
// G.711
// ---------------------------------------------------------------------------------

const fn alaw_expand(code: u8) -> i16 {
    let a = code ^ 0x55;
    let seg = (a & 0x70) >> 4;
    let mut t = ((a & 0x0f) as i32) << 4;
    t = match seg {
        0 => t + 8,
        1 => t + 0x108,
        _ => (t + 0x108) << (seg - 1),
    };
    (if a & 0x80 != 0 { t } else { -t }) as i16
}

const fn mulaw_expand(code: u8) -> i16 {
    let u = !code;
    let t = ((((u & 0x0f) as i32) << 3) + 0x84) << ((u & 0x70) >> 4);
    (if u & 0x80 != 0 { 0x84 - t } else { t - 0x84 }) as i16
}

const fn expand_table(alaw: bool) -> [i16; 256] {
    let mut t = [0i16; 256];
    let mut i = 0;
    while i < 256 {
        t[i] = if alaw { alaw_expand(i as u8) } else { mulaw_expand(i as u8) };
        i += 1;
    }
    t
}

/// A-law code -> linear 16-bit.
pub static ALAW_TO_LINEAR: [i16; 256] = expand_table(true);
/// mu-law code -> linear 16-bit.
pub static MULAW_TO_LINEAR: [i16; 256] = expand_table(false);

/// Compression table indexed by `(sample + 32768) >> 2`: each 14-bit input level maps
/// to the code whose expansion is nearest. Built by inverting the expansion table, so
/// encode(decode(x)) == x for every code that has a unique expansion.
const fn compress_table(alaw: bool) -> [u8; 16384] {
    // `level ^ mask` is the positive code with the `level`-th smallest magnitude.
    let mask: u8 = if alaw { 0xd5 } else { 0xff };
    let mut t = [0u8; 16384];
    t[8192] = mask;
    let mut level = 0usize;
    let mut j = 1usize;
    while j < 8192 {
        // advance to the highest level whose lower decision threshold is <= j
        while level < 127 {
            let lo = level as u8 ^ mask;
            let hi = (level + 1) as u8 ^ mask;
            let (a, b) = if alaw {
                (alaw_expand(lo) as i32, alaw_expand(hi) as i32)
            } else {
                (mulaw_expand(lo) as i32, mulaw_expand(hi) as i32)
            };
            // midpoint of two neighbouring reconstruction values, in 14-bit units
            let threshold = (a + b + 4) >> 3;
            if (j as i32) < threshold {
                break;
            }
            level += 1;
        }
        t[8192 + j] = level as u8 ^ mask;
        t[8192 - j] = level as u8 ^ mask ^ 0x80;
        j += 1;
    }
    t[0] = t[1];
    t
}

static LINEAR_TO_ALAW: [u8; 16384] = compress_table(true);
static LINEAR_TO_MULAW: [u8; 16384] = compress_table(false);

#[inline]
pub fn linear_to_alaw(s: i16) -> u8 {
    LINEAR_TO_ALAW[((s as i32 + 32768) >> 2) as usize]
}
#[inline]
pub fn linear_to_mulaw(s: i16) -> u8 {
    LINEAR_TO_MULAW[((s as i32 + 32768) >> 2) as usize]
}

// ---------------------------------------------------------------------------------
// interleave / de-interleave kernels
// ---------------------------------------------------------------------------------

#[inline(always)]
fn arr<const B: usize>(s: &[u8]) -> [u8; B] {
    let mut a = [0u8; B];
    a.copy_from_slice(&s[..B]);
    a
}

/// Split interleaved `B`-byte samples into planes. `data.len()` must be a multiple of `B * ch`.
///
/// One pass over the input for up to eight channels, a frame at a time, into buffers
/// that are not cleared first: the compiler turns the one and two channel loops into
/// vector code, and the wider ones write every channel of a frame while its bytes are at
/// hand. More channels are split in runs of frames short enough to stay in the cache.
#[inline(always)]
fn deint<const B: usize, T: Copy>(data: &[u8], ch: usize, f: impl Fn([u8; B]) -> T + Copy) -> Vec<Vec<T>> {
    let n = data.len() / (B * ch);
    match ch {
        1 => vec![data.chunks_exact(B).map(|c| f(arr(c))).collect()],
        2 => {
            let mut l = Vec::with_capacity(n);
            let mut r = Vec::with_capacity(n);
            for ((c, a), b) in data.chunks_exact(2 * B).zip(l.spare_capacity_mut()).zip(r.spare_capacity_mut()) {
                a.write(f(arr(c)));
                b.write(f(arr(&c[B..])));
            }
            // SAFETY: `chunks_exact` yielded `n` frames, each wrote one element of both.
            unsafe {
                l.set_len(n);
                r.set_len(n);
            }
            vec![l, r]
        }
        3 => deint_frames::<B, 3, T>(data, f),
        4 => deint_frames::<B, 4, T>(data, f),
        5 => deint_frames::<B, 5, T>(data, f),
        6 => deint_frames::<B, 6, T>(data, f),
        7 => deint_frames::<B, 7, T>(data, f),
        8 => deint_frames::<B, 8, T>(data, f),
        _ => {
            let mut planes: Vec<Vec<T>> = (0..ch).map(|_| Vec::with_capacity(n)).collect();
            for run in data[..n * B * ch].chunks(RUN * B * ch) {
                for (c, plane) in planes.iter_mut().enumerate() {
                    plane.extend(run[c * B..].chunks(B * ch).map(|x| f(arr(x))));
                }
            }
            planes
        }
    }
}

/// Frames per run where the channels are walked one after another.
const RUN: usize = 256;

#[inline(always)]
fn deint_frames<const B: usize, const CH: usize, T: Copy>(data: &[u8], f: impl Fn([u8; B]) -> T + Copy) -> Vec<Vec<T>> {
    let n = data.len() / (B * CH);
    let mut planes: Vec<Vec<T>> = (0..CH).map(|_| Vec::with_capacity(n)).collect();
    let mut to = [std::ptr::null_mut::<T>(); CH];
    for (p, v) in to.iter_mut().zip(planes.iter_mut()) {
        *p = v.as_mut_ptr();
    }
    for (i, frame) in data.chunks_exact(B * CH).enumerate() {
        for (c, p) in to.iter().enumerate() {
            // SAFETY: `i < n`, the capacity of every plane, and the planes are apart.
            unsafe { p.add(i).write(f(arr(&frame[c * B..]))) };
        }
    }
    for v in &mut planes {
        // SAFETY: the loop above wrote the first `n` elements of every plane.
        unsafe { v.set_len(n) };
    }
    planes
}

/// Interleave planes into `B`-byte samples; the counterpart of [`deint`].
#[inline(always)]
fn inter<const B: usize, T: Copy>(planes: &[Vec<T>], f: impl Fn(T) -> [u8; B] + Copy) -> Vec<u8> {
    let ch = planes.len();
    let n = planes.iter().map(|p| p.len()).min().unwrap_or(0);
    let mut out = Vec::<u8>::with_capacity(n * ch * B);
    // SAFETY (every `write` below): `o` is `B` bytes of the spare capacity of `out`.
    match ch {
        0 => {}
        1 => {
            for (o, &s) in out.spare_capacity_mut().chunks_exact_mut(B).zip(&planes[0][..n]) {
                unsafe { o.as_mut_ptr().cast::<[u8; B]>().write(f(s)) };
            }
        }
        2 => {
            for ((o, &a), &b) in
                out.spare_capacity_mut().chunks_exact_mut(2 * B).zip(&planes[0][..n]).zip(&planes[1][..n])
            {
                let (x, y) = o.split_at_mut(B);
                unsafe {
                    x.as_mut_ptr().cast::<[u8; B]>().write(f(a));
                    y.as_mut_ptr().cast::<[u8; B]>().write(f(b));
                }
            }
        }
        3 => inter_frames::<B, 3, T>(planes, n, &mut out, f),
        4 => inter_frames::<B, 4, T>(planes, n, &mut out, f),
        5 => inter_frames::<B, 5, T>(planes, n, &mut out, f),
        6 => inter_frames::<B, 6, T>(planes, n, &mut out, f),
        7 => inter_frames::<B, 7, T>(planes, n, &mut out, f),
        8 => inter_frames::<B, 8, T>(planes, n, &mut out, f),
        _ => {
            let spare = &mut out.spare_capacity_mut()[..n * ch * B];
            for (r, run) in spare.chunks_mut(RUN * ch * B).enumerate() {
                for (c, p) in planes.iter().enumerate() {
                    for (o, &s) in run[c * B..].chunks_mut(ch * B).zip(&p[r * RUN..n]) {
                        unsafe { o.as_mut_ptr().cast::<[u8; B]>().write(f(s)) };
                    }
                }
            }
        }
    }
    // SAFETY: every arm wrote `n` frames of `ch` samples of `B` bytes.
    unsafe { out.set_len(n * ch * B) };
    out
}

#[inline(always)]
fn inter_frames<const B: usize, const CH: usize, T: Copy>(
    planes: &[Vec<T>],
    n: usize,
    out: &mut Vec<u8>,
    f: impl Fn(T) -> [u8; B] + Copy,
) {
    let from: [&[T]; CH] = std::array::from_fn(|c| &planes[c][..n]);
    for (i, frame) in out.spare_capacity_mut().chunks_exact_mut(B * CH).take(n).enumerate() {
        for (c, p) in from.iter().enumerate() {
            // SAFETY: `i < n`, the length of every slice of `from`; `frame` has room
            // for `CH` samples of `B` bytes.
            unsafe { frame.as_mut_ptr().add(c * B).cast::<[u8; B]>().write(f(*p.get_unchecked(i))) };
        }
    }
}

/// Decode interleaved PCM bytes (a whole number of sample frames) into planar samples.
pub fn decode_pcm(id: CodecId, data: &[u8], channels: usize) -> Result<AudioData> {
    use CodecId::*;
    if channels == 0 {
        return Err(Error::invalid("PCM stream without channels"));
    }
    let ch = channels;
    Ok(match id {
        PcmU8 => AudioData::U8(deint::<1, _>(data, ch, |b| b[0])),
        PcmS8 => AudioData::U8(deint::<1, _>(data, ch, |b| b[0] ^ 0x80)),
        PcmAlaw => AudioData::S16(deint::<1, _>(data, ch, |b| ALAW_TO_LINEAR[b[0] as usize])),
        PcmMulaw => AudioData::S16(deint::<1, _>(data, ch, |b| MULAW_TO_LINEAR[b[0] as usize])),
        PcmS16le => AudioData::S16(deint::<2, _>(data, ch, i16::from_le_bytes)),
        PcmS16be => AudioData::S16(deint::<2, _>(data, ch, i16::from_be_bytes)),
        PcmU16le => AudioData::S16(deint::<2, _>(data, ch, |b| (u16::from_le_bytes(b) ^ 0x8000) as i16)),
        PcmU16be => AudioData::S16(deint::<2, _>(data, ch, |b| (u16::from_be_bytes(b) ^ 0x8000) as i16)),
        PcmU24le => AudioData::S32(deint::<3, _>(data, ch, |b| i32::from_le_bytes([0, b[0], b[1], b[2] ^ 0x80]))),
        PcmU24be => AudioData::S32(deint::<3, _>(data, ch, |b| i32::from_be_bytes([b[0] ^ 0x80, b[1], b[2], 0]))),
        PcmU32le => AudioData::S32(deint::<4, _>(data, ch, |b| i32::from_le_bytes(b) ^ i32::MIN)),
        PcmU32be => AudioData::S32(deint::<4, _>(data, ch, |b| i32::from_be_bytes(b) ^ i32::MIN)),
        PcmS24le => AudioData::S32(deint::<3, _>(data, ch, |b| i32::from_le_bytes([0, b[0], b[1], b[2]]))),
        PcmS24be => AudioData::S32(deint::<3, _>(data, ch, |b| i32::from_be_bytes([b[0], b[1], b[2], 0]))),
        PcmS32le => AudioData::S32(deint::<4, _>(data, ch, i32::from_le_bytes)),
        PcmS32be => AudioData::S32(deint::<4, _>(data, ch, i32::from_be_bytes)),
        PcmF32le => AudioData::F32(deint::<4, _>(data, ch, f32::from_le_bytes)),
        PcmF32be => AudioData::F32(deint::<4, _>(data, ch, f32::from_be_bytes)),
        PcmF64le => AudioData::F64(deint::<8, _>(data, ch, f64::from_le_bytes)),
        PcmF64be => AudioData::F64(deint::<8, _>(data, ch, f64::from_be_bytes)),
        _ => return Err(Error::unsupported(format!("'{id}' is not a PCM codec"))),
    })
}

/// Encode planar samples (already in the codec's natural sample format) to interleaved bytes.
pub fn encode_pcm(id: CodecId, data: &AudioData) -> Result<Vec<u8>> {
    use CodecId::*;
    Ok(match (id, data) {
        (PcmU8, AudioData::U8(p)) => inter::<1, _>(p, |s| [s]),
        (PcmS8, AudioData::U8(p)) => inter::<1, _>(p, |s| [s ^ 0x80]),
        (PcmAlaw, AudioData::S16(p)) => inter::<1, _>(p, |s| [linear_to_alaw(s)]),
        (PcmMulaw, AudioData::S16(p)) => inter::<1, _>(p, |s| [linear_to_mulaw(s)]),
        (PcmS16le, AudioData::S16(p)) => inter::<2, _>(p, i16::to_le_bytes),
        (PcmS16be, AudioData::S16(p)) => inter::<2, _>(p, i16::to_be_bytes),
        (PcmU16le, AudioData::S16(p)) => inter::<2, _>(p, |s| (s as u16 ^ 0x8000).to_le_bytes()),
        (PcmU16be, AudioData::S16(p)) => inter::<2, _>(p, |s| (s as u16 ^ 0x8000).to_be_bytes()),
        (PcmS24le, AudioData::S32(p)) => inter::<3, _>(p, |s| {
            let b = s.to_le_bytes();
            [b[1], b[2], b[3]]
        }),
        (PcmS24be, AudioData::S32(p)) => inter::<3, _>(p, |s| {
            let b = s.to_be_bytes();
            [b[0], b[1], b[2]]
        }),
        (PcmU24le, AudioData::S32(p)) => inter::<3, _>(p, |s| {
            let b = s.to_le_bytes();
            [b[1], b[2], b[3] ^ 0x80]
        }),
        (PcmU24be, AudioData::S32(p)) => inter::<3, _>(p, |s| {
            let b = s.to_be_bytes();
            [b[0] ^ 0x80, b[1], b[2]]
        }),
        (PcmU32le, AudioData::S32(p)) => inter::<4, _>(p, |s| (s ^ i32::MIN).to_le_bytes()),
        (PcmU32be, AudioData::S32(p)) => inter::<4, _>(p, |s| (s ^ i32::MIN).to_be_bytes()),
        (PcmS32le, AudioData::S32(p)) => inter::<4, _>(p, i32::to_le_bytes),
        (PcmS32be, AudioData::S32(p)) => inter::<4, _>(p, i32::to_be_bytes),
        (PcmF32le, AudioData::F32(p)) => inter::<4, _>(p, f32::to_le_bytes),
        (PcmF32be, AudioData::F32(p)) => inter::<4, _>(p, f32::to_be_bytes),
        (PcmF64le, AudioData::F64(p)) => inter::<8, _>(p, f64::to_le_bytes),
        (PcmF64be, AudioData::F64(p)) => inter::<8, _>(p, f64::to_be_bytes),
        _ => return Err(Error::invalid(format!("sample format {} does not match codec '{id}'", data.format().name()))),
    })
}

// ---------------------------------------------------------------------------------
// timestamp helpers shared with the ADPCM codecs
// ---------------------------------------------------------------------------------

/// Tracks decoder output timestamps: anchored at packet pts, continued by sample count.
pub(crate) struct DecClock {
    rate: Rational,
    tb: Rational,
    base: Option<i64>,
    since: i64,
}

impl DecClock {
    pub fn new(sample_rate: u32) -> DecClock {
        let rate = Rational::new(1, sample_rate.max(1) as i64);
        DecClock { rate, tb: rate, base: None, since: 0 }
    }
    /// Call once per packet. `aligned`: the packet starts on a frame/block boundary.
    pub fn packet(&mut self, pkt: &Packet, aligned: bool) {
        if let Some(pts) = pkt.pts {
            if aligned && pkt.time_base.num > 0 && pkt.time_base.den > 0 {
                self.base = Some(pts);
                self.tb = pkt.time_base;
                self.since = 0;
            }
        }
    }
    /// `samples` samples are left out.
    pub fn skip(&mut self, samples: usize) {
        self.since += samples as i64;
    }
    /// Stamp a frame of `samples` samples.
    pub fn stamp(&mut self, frame: &mut AudioFrame, samples: usize) {
        match self.base {
            Some(b) => {
                frame.pts = Some(b + rescale(self.since, self.rate, self.tb));
                frame.time_base = self.tb;
            }
            None => {
                frame.pts = None;
                frame.time_base = self.rate;
            }
        }
        self.since += samples as i64;
    }
    pub fn reset(&mut self) {
        self.base = None;
        self.since = 0;
        self.tb = self.rate;
    }
}

/// Encoder side: running sample counter anchored at the first frame's pts.
pub(crate) struct EncClock {
    rate: Rational,
    tb: Rational,
    anchor: Option<i64>,
    samples: i64,
}

impl EncClock {
    pub fn new(sample_rate: u32, tb: Rational) -> EncClock {
        let rate = Rational::new(1, sample_rate.max(1) as i64);
        let tb = if tb.num > 0 && tb.den > 0 { tb } else { rate };
        EncClock { rate, tb, anchor: None, samples: 0 }
    }
    /// Remember the pts of the first frame.
    pub fn anchor(&mut self, frame: &AudioFrame) {
        if self.anchor.is_none() {
            self.anchor = Some(frame.pts.map_or(0, |p| rescale(p, frame.time_base, self.tb)));
        }
    }
    /// That many samples in time base units.
    pub fn span(&self, samples: usize) -> i64 {
        rescale(samples as i64, self.rate, self.tb)
    }
    /// Build a packet covering the next `samples` samples.
    pub fn packet(&mut self, data: Vec<u8>, samples: usize) -> Packet {
        let a = self.anchor.unwrap_or(0);
        let start = a + rescale(self.samples, self.rate, self.tb);
        self.samples += samples as i64;
        let end = a + rescale(self.samples, self.rate, self.tb);
        let mut p = Packet::new(0, data);
        p.pts = Some(start);
        p.dts = Some(start);
        p.duration = end - start;
        p.time_base = self.tb;
        p.key = true;
        p
    }
}

pub(crate) fn audio_params_check(params: &CodecParameters) -> Result<(usize, u32)> {
    if params.channels == 0 {
        return Err(Error::invalid(format!("{}: channel count is not set", params.codec_id)));
    }
    if params.sample_rate == 0 {
        return Err(Error::invalid(format!("{}: sample rate is not set", params.codec_id)));
    }
    Ok((params.channels as usize, params.sample_rate))
}

// ---------------------------------------------------------------------------------
// decoder
// ---------------------------------------------------------------------------------

pub struct PcmDecoder {
    id: CodecId,
    channels: usize,
    sample_rate: u32,
    frame_bytes: usize,
    channel_mask: u64,
    leftover: Vec<u8>,
    clock: DecClock,
    queue: VecDeque<Frame>,
    flushed: bool,
}

pub fn make_decoder(params: &CodecParameters, _opts: &Options) -> Result<Box<dyn Decoder>> {
    let (bytes, _) = pcm_layout(params.codec_id)
        .ok_or_else(|| Error::unsupported(format!("'{}' is not a PCM codec", params.codec_id)))?;
    let (channels, sample_rate) = audio_params_check(params)?;
    Ok(Box::new(PcmDecoder {
        id: params.codec_id,
        channels,
        sample_rate,
        frame_bytes: bytes * channels,
        channel_mask: params.channel_mask,
        leftover: Vec::new(),
        clock: DecClock::new(sample_rate),
        queue: VecDeque::new(),
        flushed: false,
    }))
}

impl PcmDecoder {
    fn emit(&mut self, data: AudioData) {
        let n = data.samples();
        let mut frame = AudioFrame::new(data, self.sample_rate);
        frame.channel_mask = self.channel_mask;
        self.clock.stamp(&mut frame, n);
        self.queue.push_back(Frame::Audio(frame));
    }
}

impl Decoder for PcmDecoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        let fb = self.frame_bytes;
        self.clock.packet(packet, self.leftover.is_empty());
        if self.leftover.is_empty() {
            // Fast path: decode straight from the packet.
            let whole = packet.data.len() - packet.data.len() % fb;
            if whole > 0 {
                let data = decode_pcm(self.id, &packet.data[..whole], self.channels)?;
                self.emit(data);
            }
            // Bytes a packet's duration does not count are the end of a cut file, not the first half
            // of a sample frame: with `-stream_loop` they would shift everything behind them.
            if packet.duration <= 0 || packet.duration != (whole / fb) as i64 {
                self.leftover.extend_from_slice(&packet.data[whole..]);
            }
        } else {
            self.leftover.extend_from_slice(&packet.data);
            let whole = self.leftover.len() - self.leftover.len() % fb;
            if whole > 0 {
                let data = decode_pcm(self.id, &self.leftover[..whole], self.channels)?;
                self.leftover.drain(..whole);
                self.emit(data);
            }
        }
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
        // A trailing partial sample frame cannot be decoded; drop it.
        self.leftover.clear();
        self.flushed = true;
        Ok(())
    }
    fn reset(&mut self) {
        self.leftover.clear();
        self.queue.clear();
        self.clock.reset();
        self.flushed = false;
    }
}

// ---------------------------------------------------------------------------------
// encoder
// ---------------------------------------------------------------------------------

pub struct PcmEncoder {
    id: CodecId,
    params: CodecParameters,
    natural: SampleFormat,
    clock: EncClock,
    queue: VecDeque<Packet>,
    flushed: bool,
}

pub fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    let id = cfg.params.codec_id;
    let (bytes, natural) = pcm_layout(id).ok_or_else(|| Error::unsupported(format!("'{id}' is not a PCM codec")))?;
    let (channels, sample_rate) = audio_params_check(&cfg.params)?;
    let mut params = cfg.params.clone();
    params.media_type = MediaType::Audio;
    params.sample_fmt = Some(natural);
    params.bits_per_sample = bytes as u32 * 8;
    params.block_align = (bytes * channels) as u32;
    params.bit_rate = sample_rate as u64 * params.block_align as u64 * 8;
    params.frame_size = 0;
    params.initial_padding = 0;
    params.extradata.clear();
    Ok(Box::new(PcmEncoder {
        id,
        params,
        natural,
        clock: EncClock::new(sample_rate, cfg.time_base),
        queue: VecDeque::new(),
        flushed: false,
    }))
}

impl Encoder for PcmEncoder {
    fn params(&self) -> &CodecParameters {
        &self.params
    }
    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        let Frame::Audio(a) = frame else {
            return Err(Error::invalid("PCM encoder needs audio frames"));
        };
        if a.channels() != self.params.channels as usize {
            return Err(Error::invalid(format!(
                "{}: frame has {} channels, encoder was configured for {}",
                self.id,
                a.channels(),
                self.params.channels
            )));
        }
        self.clock.anchor(a);
        let n = a.samples();
        if n == 0 {
            return Ok(());
        }
        let bytes = if a.format() == self.natural {
            encode_pcm(self.id, &a.data)?
        } else {
            encode_pcm(self.id, &a.data.convert(self.natural))?
        };
        let pkt = self.clock.packet(bytes, n);
        self.queue.push_back(pkt);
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
        self.flushed = true;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) const ALL: &[CodecId] = &[
        CodecId::PcmU8,
        CodecId::PcmS8,
        CodecId::PcmS16le,
        CodecId::PcmS16be,
        CodecId::PcmU16le,
        CodecId::PcmU16be,
        CodecId::PcmU24le,
        CodecId::PcmU24be,
        CodecId::PcmU32le,
        CodecId::PcmU32be,
        CodecId::PcmS24le,
        CodecId::PcmS24be,
        CodecId::PcmS32le,
        CodecId::PcmS32be,
        CodecId::PcmF32le,
        CodecId::PcmF32be,
        CodecId::PcmF64le,
        CodecId::PcmF64be,
        CodecId::PcmAlaw,
        CodecId::PcmMulaw,
    ];

    fn noise(fmt: SampleFormat, ch: usize, n: usize, bits24: bool) -> AudioData {
        let mut x = 0x1234_5678u32;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        match fmt {
            SampleFormat::U8 => AudioData::U8((0..ch).map(|_| (0..n).map(|_| next() as u8).collect()).collect()),
            SampleFormat::S16 => AudioData::S16((0..ch).map(|_| (0..n).map(|_| next() as i16).collect()).collect()),
            SampleFormat::S32 => AudioData::S32(
                (0..ch)
                    .map(|_| (0..n).map(|_| if bits24 { (next() as i32) & !0xff } else { next() as i32 }).collect())
                    .collect(),
            ),
            SampleFormat::F32 => {
                AudioData::F32((0..ch).map(|_| (0..n).map(|_| next() as i32 as f32 / 2147483648.0).collect()).collect())
            }
            SampleFormat::F64 => {
                AudioData::F64((0..ch).map(|_| (0..n).map(|_| next() as i32 as f64 / 2147483648.0).collect()).collect())
            }
        }
    }

    #[test]
    fn roundtrip_every_codec_and_channel_count() {
        for &id in ALL {
            let (bytes, fmt) = pcm_layout(id).unwrap();
            for ch in [1usize, 2, 3, 6] {
                let src = noise(fmt, ch, 1000, bytes == 3);
                let cfg =
                    EncoderConfig::new(CodecParameters::audio(id, 48000, ch as u16, fmt), Rational::new(1, 48000));
                let mut enc = make_encoder(&cfg).unwrap();
                let mut f = AudioFrame::new(src.clone(), 48000);
                f.pts = Some(77);
                enc.send_frame(&Frame::Audio(f)).unwrap();
                let pkt = enc.receive_packet().unwrap();
                assert!(enc.receive_packet().unwrap_err().is_again());
                assert_eq!(pkt.data.len(), 1000 * ch * bytes);
                assert_eq!((pkt.pts, pkt.duration, pkt.key), (Some(77), 1000, true));
                assert_eq!(enc.params().block_align as usize, ch * bytes);

                let mut dec = make_decoder(enc.params(), &Options::new()).unwrap();
                dec.send_packet(&pkt).unwrap();
                let out = dec.receive_frame().unwrap().into_audio().unwrap();
                assert_eq!(out.pts, Some(77));
                if matches!(id, CodecId::PcmAlaw | CodecId::PcmMulaw) {
                    // lossy: the decoded value must re-encode to the same code
                    let again = encode_pcm(id, &out.data).unwrap();
                    let d2 = decode_pcm(id, &again, ch).unwrap();
                    assert_eq!(d2, out.data, "{id}");
                    let (AudioData::S16(a), AudioData::S16(b)) = (&src, &out.data) else { panic!() };
                    for (x, y) in a.iter().flatten().zip(b.iter().flatten()) {
                        let tol = (x.unsigned_abs() as i32 / 16).max(16) + 8;
                        assert!((*x as i32 - *y as i32).abs() <= tol, "{id}: {x} -> {y}");
                    }
                } else {
                    assert_eq!(out.data, src, "{id} ch={ch}");
                }
            }
        }
    }

    /// The byte layout for every channel count is the one-channel encoding of each
    /// plane, a frame after another; and decoding splits it the same way.
    #[test]
    fn channels_are_interleaved_frame_by_frame() {
        fn planes_of(data: &AudioData) -> Vec<AudioData> {
            match data {
                AudioData::U8(v) => v.iter().map(|p| AudioData::U8(vec![p.clone()])).collect(),
                AudioData::S16(v) => v.iter().map(|p| AudioData::S16(vec![p.clone()])).collect(),
                AudioData::S32(v) => v.iter().map(|p| AudioData::S32(vec![p.clone()])).collect(),
                AudioData::F32(v) => v.iter().map(|p| AudioData::F32(vec![p.clone()])).collect(),
                AudioData::F64(v) => v.iter().map(|p| AudioData::F64(vec![p.clone()])).collect(),
            }
        }
        for &id in ALL {
            let (bytes, fmt) = pcm_layout(id).unwrap();
            for ch in 1usize..=11 {
                for n in [0usize, 1, 7, 255, 256, 257, 1000] {
                    let src = noise(fmt, ch, n, bytes == 3);
                    let mono: Vec<Vec<u8>> = planes_of(&src).iter().map(|p| encode_pcm(id, p).unwrap()).collect();
                    let mut want = Vec::with_capacity(n * ch * bytes);
                    for i in 0..n {
                        for m in &mono {
                            want.extend_from_slice(&m[i * bytes..(i + 1) * bytes]);
                        }
                    }
                    let got = encode_pcm(id, &src).unwrap();
                    assert_eq!(got, want, "{id} ch={ch} n={n}: encoded bytes");
                    let back = decode_pcm(id, &got, ch).unwrap();
                    assert_eq!(back.channels(), ch);
                    for (c, (plane, m)) in planes_of(&back).iter().zip(&mono).enumerate() {
                        assert_eq!(*plane, decode_pcm(id, m, 1).unwrap(), "{id} ch={ch} n={n}: decoded channel {c}");
                    }
                }
            }
        }
    }

    #[test]
    fn g711_tables_are_consistent() {
        // Reference points from ITU-T G.711.
        assert_eq!(ALAW_TO_LINEAR[0xd5], 8);
        assert_eq!(ALAW_TO_LINEAR[0x55], -8);
        assert_eq!(ALAW_TO_LINEAR[0xaa], 32256);
        assert_eq!(MULAW_TO_LINEAR[0xff], 0);
        assert_eq!(MULAW_TO_LINEAR[0x00], -32124);
        assert_eq!(MULAW_TO_LINEAR[0x80], 32124);
        for c in 0..=255u8 {
            assert_eq!(linear_to_alaw(ALAW_TO_LINEAR[c as usize]), c);
            let m = linear_to_mulaw(MULAW_TO_LINEAR[c as usize]);
            assert_eq!(MULAW_TO_LINEAR[m as usize], MULAW_TO_LINEAR[c as usize]);
        }
    }

    #[test]
    fn decoder_keeps_partial_frames_between_packets() {
        let src = noise(SampleFormat::S16, 2, 999, false);
        let bytes = encode_pcm(CodecId::PcmS16le, &src).unwrap();
        let params = CodecParameters::audio(CodecId::PcmS16le, 44100, 2, SampleFormat::S16);
        let mut dec = make_decoder(&params, &Options::new()).unwrap();
        let mut got = AudioData::new(SampleFormat::S16, 2, 0);
        let mut expect_pts = 0i64;
        for (i, chunk) in bytes.chunks(7).enumerate() {
            let mut p = Packet::new(0, chunk.to_vec());
            p.time_base = Rational::new(1, 44100);
            p.pts = (i == 0).then_some(0);
            dec.send_packet(&p).unwrap();
            loop {
                match dec.receive_frame() {
                    Ok(f) => {
                        let f = f.into_audio().unwrap();
                        assert_eq!(f.pts, Some(expect_pts));
                        expect_pts += f.samples() as i64;
                        got.append(&f.data).unwrap();
                    }
                    Err(e) if e.is_again() => break,
                    Err(e) => panic!("{e}"),
                }
            }
        }
        dec.flush().unwrap();
        assert!(dec.receive_frame().unwrap_err().is_eof());
        assert_eq!(got, src);
    }

    #[test]
    fn encoder_converts_foreign_sample_formats_and_rescales_pts() {
        let cfg = EncoderConfig::new(
            CodecParameters::audio(CodecId::PcmS16le, 48000, 1, SampleFormat::F32),
            Rational::new(1, 1000),
        );
        let mut enc = make_encoder(&cfg).unwrap();
        let mut f = AudioFrame::new(AudioData::F32(vec![vec![0.5; 480]]), 48000);
        f.pts = Some(48000);
        enc.send_frame(&Frame::Audio(f.clone())).unwrap();
        f.pts = None;
        enc.send_frame(&Frame::Audio(f)).unwrap();
        let a = enc.receive_packet().unwrap();
        let b = enc.receive_packet().unwrap();
        assert_eq!(&a.data[..2], &16384i16.to_le_bytes());
        assert_eq!((a.pts, a.duration), (Some(1000), 10));
        assert_eq!((b.pts, b.duration), (Some(1010), 10));
        enc.flush().unwrap();
        assert!(enc.receive_packet().unwrap_err().is_eof());
    }

    #[test]
    fn rejects_bad_parameters() {
        let p = CodecParameters::audio(CodecId::PcmS16le, 44100, 0, SampleFormat::S16);
        assert!(make_decoder(&p, &Options::new()).is_err());
        let p = CodecParameters::audio(CodecId::Mp3, 44100, 2, SampleFormat::S16);
        assert!(make_decoder(&p, &Options::new()).is_err());
    }
}
