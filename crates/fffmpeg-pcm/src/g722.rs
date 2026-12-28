//! ITU-T G.722: two sub-bands of ADPCM, eight bits for two samples (64 kbit/s at 16 kHz), and
//! its raw format (`.g722`). Written from the recommendation's block descriptions.
use crate::common::{audio_stream, single_audio, Chunker};
use crate::pcm::{audio_params_check, DecClock, EncClock};
use fffmpeg_core::{
    AudioData, AudioFrame, CodecId, CodecParameters, Decoder, Demuxer, Encoder, EncoderConfig, Error, Frame, Input,
    Metadata, Muxer, Options, Output, Packet, Result, SampleFormat, Stream,
};
use std::collections::VecDeque;

/// Samples of delay of the analysis filter bank.
const DELAY: usize = 22;
/// Samples per packet of the encoder: 20 ms at 16 kHz.
const FRAME: usize = 320;
/// Bytes per packet of the raw demuxer.
const RAW_PACKET: usize = 1024;

/// Half of the symmetric quadrature mirror filter.
const QMF: [i32; 12] = [3, -11, 12, 32, -210, 951, 3876, -805, 362, -156, 53, -11];
/// Decision levels of the lower band's 60-level quantizer.
const Q6: [i32; 31] = [
    0, 35, 72, 110, 150, 190, 233, 276, 323, 370, 422, 473, 530, 587, 650, 714, 786, 858, 940, 1023, 1121, 1219, 1339,
    1458, 1612, 1765, 1980, 2195, 2557, 2919, 0,
];
/// Output levels of the lower band for six bit codes.
const QM6: [i32; 64] = [
    -136, -136, -136, -136, -24808, -21904, -19008, -16704, -14984, -13512, -12280, -11192, -10232, -9360, -8576,
    -7856, -7192, -6576, -6000, -5456, -4944, -4464, -4008, -3576, -3168, -2776, -2400, -2032, -1688, -1360, -1040,
    -728, 24808, 21904, 19008, 16704, 14984, 13512, 12280, 11192, 10232, 9360, 8576, 7856, 7192, 6576, 6000, 5456,
    4944, 4464, 4008, 3576, 3168, 2776, 2400, 2032, 1688, 1360, 1040, 728, 432, 136, -432, -136,
];
/// The same for the four bits that drive the predictor.
const QM4: [i32; 16] =
    [0, -20456, -12896, -8968, -6288, -4240, -2584, -1200, 20456, 12896, 8968, 6288, 4240, 2584, 1200, 0];
const QM2: [i32; 4] = [-7408, -1616, 7408, 1616];
/// Changes of the logarithmic scale factors by code.
const WL: [i32; 16] = [-60, 3042, 1198, 538, 334, 172, 58, -30, 3042, 1198, 538, 334, 172, 58, -30, -60];
const WH: [i32; 4] = [798, -214, 798, -214];
/// `2048 * 2^(i / 32)`
const ILB: [i32; 32] = [
    2048, 2093, 2139, 2186, 2233, 2282, 2332, 2383, 2435, 2489, 2543, 2599, 2656, 2714, 2774, 2834, 2896, 2960, 3025,
    3091, 3158, 3228, 3298, 3371, 3444, 3520, 3597, 3676, 3756, 3838, 3922, 4008,
];

fn sat(v: i32) -> i32 {
    v.clamp(-32768, 32767)
}

/// The adaptive predictor and quantizer scale of a sub-band.
#[derive(Clone)]
struct Band {
    /// Prediction: the sum of the pole and the zero section.
    s: i32,
    sz: i32,
    r: [i32; 2],
    p: [i32; 2],
    a: [i32; 2],
    d: [i32; 6],
    b: [i32; 6],
    /// Logarithmic and linear quantizer scale factor.
    nb: i32,
    det: i32,
}

impl Band {
    fn new(det: i32) -> Band {
        Band { s: 0, sz: 0, r: [0; 2], p: [0; 2], a: [0; 2], d: [0; 6], b: [0; 6], nb: 0, det }
    }

    fn scale(&mut self, change: i32, limit: i32, shift: i32) {
        self.nb = (((self.nb * 127) >> 7) + change).clamp(0, limit);
        let mantissa = ILB[(self.nb >> 6 & 31) as usize];
        let e = shift - (self.nb >> 11);
        self.det = (if e < 0 { mantissa << -e } else { mantissa >> e }) << 2;
    }

    /// Adapt the predictor to the quantized difference `d` and predict the next value.
    fn adapt(&mut self, d: i32) {
        let r = sat(self.s + d);
        let p = sat(self.sz + d);
        let same = |a: i32, b: i32| (a < 0) == (b < 0);

        let doubled = sat(self.a[0] << 2);
        let lead = if same(p, self.p[0]) { -doubled } else { doubled }.min(32767);
        let a2 = (lead >> 7) + if same(p, self.p[1]) { 128 } else { -128 } + ((self.a[1] * 32512) >> 15);
        let a2 = a2.clamp(-12288, 12288);
        let a1 = sat((if same(p, self.p[0]) { 192 } else { -192 }) + ((self.a[0] * 32640) >> 15));
        let limit = sat(15360 - a2);
        self.a = [a1.clamp(-limit, limit), a2];

        let step = if d == 0 { 0 } else { 128 };
        for (b, &old) in self.b.iter_mut().zip(&self.d) {
            *b = sat((if same(old, d) { step } else { -step }) + ((*b * 32640) >> 15));
        }
        self.d.copy_within(0..5, 1);
        self.d[0] = d;
        (self.r, self.p) = ([r, self.r[0]], [p, self.p[0]]);

        let pole = |a: i32, r: i32| (a * sat(2 * r)) >> 15;
        let sp = sat(pole(self.a[0], self.r[0]) + pole(self.a[1], self.r[1]));
        self.sz = sat(self.b.iter().zip(&self.d).map(|(&b, &d)| (b * sat(2 * d)) >> 15).sum());
        self.s = sat(sp + self.sz);
    }

    fn adapt_low(&mut self, code: usize) {
        let d = (self.det * QM4[code >> 2]) >> 15;
        self.scale(WL[code >> 2], 18432, 8);
        self.adapt(d);
    }

    fn adapt_high(&mut self, code: usize) {
        let d = (self.det * QM2[code]) >> 15;
        self.scale(WH[code], 22528, 10);
        self.adapt(d);
    }
}

/// Both bands and the memory of the filter bank.
#[derive(Clone)]
struct Bands {
    low: Band,
    high: Band,
    x: [i32; 24],
}

impl Bands {
    fn new() -> Bands {
        Bands { low: Band::new(32), high: Band::new(8), x: [0; 24] }
    }

    /// Take in two values and filter: the sums over the even and the odd taps.
    fn filter(&mut self, a: i32, b: i32) -> (i32, i32) {
        self.x.copy_within(2.., 0);
        (self.x[22], self.x[23]) = (a, b);
        let even = (0..12).map(|i| self.x[2 * i] * QMF[i]).sum();
        let odd = (0..12).map(|i| self.x[2 * i + 1] * QMF[11 - i]).sum();
        (even, odd)
    }

    fn encode(&mut self, a: i16, b: i16) -> u8 {
        let (even, odd) = self.filter(a as i32, b as i32);
        let (low, high) = ((even + odd) >> 14, (odd - even) >> 14);

        let e = sat(low - self.low.s);
        let size = if e >= 0 { e } else { !e };
        let level = (1..30).find(|&i| size < (Q6[i] * self.low.det) >> 12).unwrap_or(30);
        let code = if e >= 0 {
            62 - level
        } else if level < 3 {
            64 - level
        } else {
            34 - level
        };
        self.low.adapt_low(code);

        let e = sat(high - self.high.s);
        let size = if e >= 0 { e } else { !e };
        let outer = size >= (564 * self.high.det) >> 12;
        let top = if e >= 0 { 3 - outer as usize } else { 1 - outer as usize };
        self.high.adapt_high(top);
        (top << 6 | code) as u8
    }

    fn decode(&mut self, byte: u8) -> [i16; 2] {
        let (code, top) = ((byte & 63) as usize, (byte >> 6) as usize);
        let low = (self.low.s + ((self.low.det * QM6[code]) >> 15)).clamp(-16384, 16383);
        self.low.adapt_low(code);
        let high = (self.high.s + ((self.high.det * QM2[top]) >> 15)).clamp(-16384, 16383);
        self.high.adapt_high(top);
        let (even, odd) = self.filter(low + high, low - high);
        // (the taps belong to the samples in the other order here)
        [sat(odd >> 11) as i16, sat(even >> 11) as i16]
    }
}

pub struct G722Decoder {
    rate: u32,
    bands: Bands,
    clock: DecClock,
    /// Samples at the start that the container says are not part of the sound.
    skip: usize,
    queue: VecDeque<Frame>,
    flushed: bool,
}

pub fn make_decoder(params: &CodecParameters, _opts: &Options) -> Result<Box<dyn Decoder>> {
    let (channels, rate) = audio_params_check(params)?;
    if channels != 1 {
        return Err(Error::unsupported(format!("g722: {channels} channels (only mono is defined)")));
    }
    Ok(Box::new(G722Decoder {
        rate,
        bands: Bands::new(),
        clock: DecClock::new(rate),
        skip: params.initial_padding as usize,
        queue: VecDeque::new(),
        flushed: false,
    }))
}

impl Decoder for G722Decoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        if packet.data.is_empty() {
            return Ok(());
        }
        self.clock.packet(packet, true);
        let mut out: Vec<i16> = packet.data.iter().flat_map(|&b| self.bands.decode(b)).collect();
        let skipped = self.skip.min(out.len());
        self.skip -= skipped;
        self.clock.skip(skipped);
        out.drain(..skipped);
        if out.is_empty() {
            return Ok(());
        }
        let n = out.len();
        let mut frame = AudioFrame::new(AudioData::S16(vec![out]), self.rate);
        self.clock.stamp(&mut frame, n);
        self.queue.push_back(Frame::Audio(frame));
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
        // like ffmpeg's, the predictors go on from where they are
        self.queue.clear();
        self.clock.reset();
        self.flushed = false;
    }
}

pub struct G722Encoder {
    params: CodecParameters,
    bands: Bands,
    pending: Vec<i16>,
    clock: EncClock,
    queue: VecDeque<Packet>,
    flushed: bool,
}

pub fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    let (channels, rate) = audio_params_check(&cfg.params)?;
    if channels != 1 {
        return Err(Error::arg(format!("g722: {channels} channels are not supported (only mono)")));
    }
    let mut params = CodecParameters::audio(CodecId::AdpcmG722, rate, 1, SampleFormat::S16);
    params.channel_mask = cfg.params.channel_mask;
    params.bits_per_sample = 4;
    params.bit_rate = rate as u64 * 4;
    params.frame_size = FRAME as u32;
    params.initial_padding = DELAY as u32;
    Ok(Box::new(G722Encoder {
        params,
        bands: Bands::new(),
        pending: Vec::new(),
        clock: EncClock::new(rate, cfg.time_base),
        queue: VecDeque::new(),
        flushed: false,
    }))
}

impl G722Encoder {
    fn code(&mut self, all: bool) {
        let full = self.pending.len() / FRAME * FRAME;
        let take = if all { self.pending.len() } else { full };
        let samples: Vec<i16> = self.pending.drain(..take).collect();
        for block in samples.chunks(FRAME) {
            // (an odd last sample is followed by silence)
            let data = block.chunks(2).map(|p| self.bands.encode(p[0], *p.get(1).unwrap_or(&0))).collect();
            let mut packet = self.clock.packet(data, block.len());
            let delay = self.clock.span(DELAY);
            packet.pts = packet.pts.map(|p| p - delay);
            packet.dts = packet.pts;
            self.queue.push_back(packet);
        }
    }
}

impl Encoder for G722Encoder {
    fn params(&self) -> &CodecParameters {
        &self.params
    }
    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        let Frame::Audio(a) = frame else {
            return Err(Error::arg("g722 encoder needs audio frames"));
        };
        if a.channels() != 1 {
            return Err(Error::arg("g722 encoder: only mono is supported"));
        }
        self.clock.anchor(a);
        match &a.data {
            AudioData::S16(p) => self.pending.extend_from_slice(&p[0]),
            other => self.pending.extend_from_slice(&other.to_s16()[0]),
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

/// Parameters of a G.722 stream in a container.
pub(crate) fn params(rate: u32) -> CodecParameters {
    let mut p = CodecParameters::audio(CodecId::AdpcmG722, rate, 1, SampleFormat::S16);
    p.bits_per_sample = 4;
    p.block_align = 1;
    p.bit_rate = rate as u64 * 4;
    p
}

pub struct RawDemuxer {
    streams: Vec<Stream>,
    metadata: Metadata,
    ck: Chunker,
}

/// Opens a raw stream: always 16 kHz mono.
pub fn open(input: Input, _opts: &Options) -> Result<Box<dyn Demuxer>> {
    let params = params(16000);
    let (start, end) = (input.tell(), input.size());
    let mut ck = Chunker::new(input, start, end, &params);
    ck.packet_blocks = RAW_PACKET;
    let stream = audio_stream(params, ck.total_samples());
    Ok(Box::new(RawDemuxer { streams: vec![stream], metadata: Metadata::new(), ck }))
}

impl Demuxer for RawDemuxer {
    fn streams(&self) -> &[Stream] {
        &self.streams
    }
    fn metadata(&self) -> &Metadata {
        &self.metadata
    }
    fn read_packet(&mut self) -> Result<Packet> {
        self.ck.read_packet()
    }
    fn seek(&mut self, ts_us: i64) -> Result<()> {
        if !self.ck.input.is_seekable() {
            return Err(Error::unsupported("g722: input is not seekable"));
        }
        self.ck.seek(ts_us)
    }
}

pub struct RawMuxer {
    out: Output,
}

pub fn create(out: Output, _opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(RawMuxer { out }))
}

impl Muxer for RawMuxer {
    fn write_header(&mut self, streams: &[Stream], _metadata: &Metadata) -> Result<()> {
        let s = single_audio(streams, "g722")?;
        if s.params.codec_id != CodecId::AdpcmG722 {
            return Err(Error::arg(format!("g722 muxer: codec '{}' is not supported", s.params.codec_id)));
        }
        Ok(())
    }
    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        self.out.write(&packet.data)
    }
    fn write_trailer(&mut self) -> Result<()> {
        self.out.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fffmpeg_core::Rational;

    fn encode(x: &[i16]) -> Vec<Packet> {
        let p = CodecParameters::audio(CodecId::AdpcmG722, 16000, 1, SampleFormat::S16);
        let mut e = make_encoder(&EncoderConfig::new(p, Rational::new(1, 16000))).unwrap();
        for c in x.chunks(777) {
            e.send_frame(&Frame::Audio(AudioFrame::new(AudioData::S16(vec![c.to_vec()]), 16000))).unwrap();
        }
        e.flush().unwrap();
        std::iter::from_fn(|| e.receive_packet().ok()).collect()
    }

    #[test]
    fn tone_survives() {
        let x: Vec<i16> = (0..16001).map(|i| ((i as f64 * 0.2).sin() * 12000.0) as i16).collect();
        let packets = encode(&x);
        assert_eq!(packets.iter().map(|p| p.data.len()).sum::<usize>(), 8001);
        assert_eq!((packets[0].pts, packets[0].duration, packets[0].data.len()), (Some(-22), 320, 160));
        let mut d = make_decoder(&params(16000), &Options::new()).unwrap();
        let mut y = Vec::new();
        for p in &packets {
            d.send_packet(p).unwrap();
            let Ok(Frame::Audio(f)) = d.receive_frame() else { panic!("no frame") };
            let AudioData::S16(p) = f.data else { panic!("format") };
            y.extend_from_slice(&p[0]);
        }
        let (mut s, mut n) = (0f64, 0f64);
        for (a, b) in x[2000..15000].iter().zip(&y[2000 + DELAY..]) {
            s += (*a as f64).powi(2);
            n += (*a as f64 - *b as f64).powi(2);
        }
        assert!(s / n > 1000.0, "signal to noise ratio {}", s / n);
    }

    #[test]
    fn any_bytes_decode() {
        let mut b = Bands::new();
        let mut v = 1u32;
        for i in 0..200_000u32 {
            v = v.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            // loudest codes for a while, then noise
            b.decode(if i % 5000 < 2500 { 0x84 } else { (v >> 24) as u8 });
        }
        let mut b = Bands::new();
        for i in 0..50_000 {
            let s = if i / 7 % 2 == 0 { i16::MAX } else { i16::MIN };
            b.encode(s, s);
        }
    }
}
