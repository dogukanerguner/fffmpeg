//! SBC, the low-complexity sub-band codec of Bluetooth audio, with its raw format; written from
//! the codec's description in the A2DP specification (appendix B), mSBC from HFP 1.7.
//!
//! The analysis filter is a fixed-point one: sums of 16-bit products rounded to integers, then a
//! cosine transform with 15 fractional bits. Its constants (tap and cosine scale of each phase)
//! were measured on the output of ffmpeg's encoder, so that both write the same streams.
use crate::rawaudio::{probe_score, FramedDemuxer, Framing};
use fffmpeg_core::{
    rescale, AudioData, AudioFrame, CodecId, CodecParameters, Decoder, Demuxer, Encoder, EncoderConfig, Error, Frame,
    Input, Metadata, Muxer, Options, Output, Packet, ProbeData, Rational, Result, SampleFormat, Stream,
};
use std::collections::VecDeque;

const RATES: [u32; 4] = [16000, 32000, 44100, 48000];
/// Units of `global_quality` per step of the bit pool.
const QUALITY: i64 = 118;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Mono,
    Dual,
    Stereo,
    Joint,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Header {
    msbc: bool,
    /// Index into [`RATES`].
    rate: usize,
    blocks: usize,
    mode: Mode,
    /// Bits by signal to noise ratio alone instead of loudness.
    snr: bool,
    bands: usize,
    bitpool: usize,
}

impl Header {
    fn parse(d: &[u8]) -> Option<Header> {
        match d {
            [0xad, 0, 0, _, ..] => Some(Header::msbc()),
            [0x9c, b, pool, _, ..] => Some(Header {
                msbc: false,
                rate: (b >> 6) as usize,
                blocks: ((b >> 4 & 3) as usize + 1) * 4,
                mode: [Mode::Mono, Mode::Dual, Mode::Stereo, Mode::Joint][(b >> 2 & 3) as usize],
                snr: b & 2 != 0,
                bands: if b & 1 != 0 { 8 } else { 4 },
                bitpool: *pool as usize,
            }),
            _ => None,
        }
    }

    fn msbc() -> Header {
        Header { msbc: true, rate: 0, blocks: 15, mode: Mode::Mono, snr: false, bands: 8, bitpool: 26 }
    }

    fn channels(&self) -> usize {
        if self.mode == Mode::Mono {
            1
        } else {
            2
        }
    }

    /// Bits of a frame without the samples.
    fn overhead(&self) -> usize {
        32 + 4 * self.bands * self.channels() + if self.mode == Mode::Joint { self.bands } else { 0 }
    }

    /// Size in bytes.
    fn size(&self) -> usize {
        let pools = if self.mode == Mode::Dual { 2 } else { 1 };
        (self.overhead() + self.blocks * self.bitpool * pools).div_ceil(8)
    }

    fn samples(&self) -> usize {
        self.blocks * self.bands
    }

    /// Sixteen bits for every value.
    fn largest_pool(&self) -> usize {
        16 * self.bands * if self.mode == Mode::Mono || self.mode == Mode::Dual { 1 } else { 2 }
    }

    /// Bits per sample of every channel and band.
    fn allocate(&self, scale: &[[u8; 8]; 2]) -> [[u8; 8]; 2] {
        const LOUDNESS4: [[i32; 4]; 4] = [[-1, 0, 0, 0], [-2, 0, 0, 1], [-2, 0, 0, 1], [-2, 0, 0, 1]];
        const LOUDNESS8: [[i32; 8]; 4] = [
            [-2, 0, 0, 0, 0, 0, 0, 1],
            [-3, 0, 0, 0, 0, 0, 1, 2],
            [-4, 0, 0, 0, 0, 0, 1, 2],
            [-4, 0, 0, 0, 0, 0, 1, 2],
        ];
        let mut need = [[0i32; 8]; 2];
        for (need, scale) in need.iter_mut().zip(scale) {
            for (sb, (n, &s)) in need.iter_mut().zip(scale).enumerate().take(self.bands) {
                let s = s as i32;
                *n = if self.snr {
                    s
                } else if s == 0 {
                    -5
                } else {
                    let l = s - if self.bands == 8 { LOUDNESS8[self.rate][sb] } else { LOUDNESS4[self.rate][sb] };
                    if l > 0 {
                        l / 2
                    } else {
                        l
                    }
                };
            }
        }
        let mut bits = [[0u8; 8]; 2];
        let groups: &[&[usize]] = match self.mode {
            Mode::Mono => &[&[0]],
            Mode::Dual => &[&[0], &[1]],
            _ => &[&[0, 1]],
        };
        let pool = self.bitpool.min(self.largest_pool());
        for group in groups {
            let order = || (0..self.bands).flat_map(|sb| group.iter().map(move |&c| (c, sb)));
            let mut slice = order().map(|(c, sb)| need[c][sb]).max().unwrap_or(0) + 1;
            let (mut count, mut more) = (0, 0);
            loop {
                slice -= 1;
                count += more;
                more = 0;
                for (c, sb) in order() {
                    let n = need[c][sb];
                    if n > slice + 1 && n < slice + 16 {
                        more += 1;
                    } else if n == slice + 1 {
                        more += 2;
                    }
                }
                if count + more >= pool {
                    break;
                }
            }
            if count + more == pool {
                count += more;
                slice -= 1;
            }
            for (c, sb) in order() {
                let n = need[c][sb];
                bits[c][sb] = if n < slice + 2 { 0 } else { (n - slice).min(16) as u8 };
            }
            for (c, sb) in order() {
                if count >= pool {
                    break;
                }
                let b = &mut bits[c][sb];
                if (2..16).contains(b) {
                    *b += 1;
                    count += 1;
                } else if need[c][sb] == slice + 1 && pool > count + 1 {
                    *b = 2;
                    count += 2;
                }
            }
            for (c, sb) in order() {
                if count >= pool {
                    break;
                }
                let b = &mut bits[c][sb];
                if *b < 16 {
                    *b += 1;
                    count += 1;
                }
            }
        }
        bits
    }
}

/// CRC-8 (x^8 + x^4 + x^3 + x^2 + 1) of `bits` bits, going on from `crc`.
fn crc8(mut crc: u8, data: impl Iterator<Item = (u8, u32)>) -> u8 {
    for (value, bits) in data {
        for i in (0..bits).rev() {
            let top = crc >> 7 ^ (value >> i & 1);
            crc = crc << 1 ^ if top != 0 { 0x1d } else { 0 };
        }
    }
    crc
}

/// The check byte of a frame whose first `4 + side / 8` bytes are there.
fn check(frame: &[u8], side: usize) -> u8 {
    let last = side % 8;
    let bytes = frame[1..3].iter().chain(&frame[4..4 + side / 8]).map(|&b| (b, 8));
    let rest = (last > 0).then(|| (frame[4 + side / 8] >> (8 - last), last as u32));
    crc8(0x0f, bytes.chain(rest))
}

// ---------------------------------------------------------------------------------------
// filter banks
// ---------------------------------------------------------------------------------------

/// One of the integer sums of the analysis filter: taps `(first index, values)` two blocks apart
/// and the first half of its cosines (the second half mirrors it, with the sign of the parity).
struct Phase {
    taps: [(usize, [i32; 5]); 2],
    cosines: [i32; 4],
}

const fn phase(a: usize, ta: [i32; 5], b: usize, tb: [i32; 5], cosines: [i32; 4]) -> Phase {
    Phase { taps: [(a, ta), (b, tb)], cosines }
}

static PHASES8: [Phase; 8] = [
    phase(0, [0, 1035, 12436, -12436, -1035], 8, [368, 2366, 26876, 2366, 368], [8303, -8303, -8303, 8303]),
    phase(1, [25, 1277, 13199, -8460, -556], 7, [284, 2436, 23125, 1409, 335], [11226, -2634, -13242, -7501]),
    phase(2, [63, 1920, 17915, -7174, -303], 6, [271, 2978, 25843, 537, 366], [10806, 4476, -4476, -10806]),
    phase(3, [115, 2649, 23109, -5426, -37], 5, [237, 3305, 27695, -1022, 336], [10135, 8592, 5741, 2016]),
    phase(4, [-137, -2437, -20501, 2435, -150], 12, [0; 5], [-12912; 4]),
    phase(9, [335, 1409, 23125, 2436, 284], 15, [556, 8460, -13199, -1277, -25], [7501, -13242, 2634, 11226]),
    phase(10, [366, 537, 25843, 2978, 271], 14, [303, 7174, -17915, -1920, -63], [4476, -10806, 10806, -4476]),
    phase(11, [336, -1022, 27695, 3305, 237], 13, [37, 5426, -23109, -2649, -115], [2016, -5741, 8592, -10135]),
];
static PHASES4: [Phase; 4] = [
    phase(0, [0, 782, 9715, -9715, -782], 4, [275, 1854, 21087, 1854, 275], [21194, -21194, 0, 0]),
    phase(1, [46, 1749, 16685, -6644, -262], 3, [234, 2755, 24116, 525, 333], [23186, 9604, 0, 0]),
    phase(2, [-164, -3174, -27110, 3168, -205], 6, [0; 5], [-19537, -19537, 0, 0]),
    phase(5, [333, 525, 24116, 2755, 234], 7, [262, 6644, -16685, -1749, -46], [9604, -23186, 0, 0]),
];

/// Sub-band values of a block with 15 fractional bits. `x`: the newest samples and those before
/// them, ten blocks in all, in the order of time.
fn analyse(x: &[i16], bands: usize) -> [i32; 8] {
    let phases: &[Phase] = if bands == 8 { &PHASES8 } else { &PHASES4 };
    let last = 10 * bands - 1;
    let mut out = [0i32; 8];
    for (g, p) in phases.iter().enumerate() {
        let mut sum = 0x8000i32;
        for (first, taps) in &p.taps {
            for (j, &t) in taps.iter().enumerate() {
                sum = sum.wrapping_add(t * x[last - first - 2 * bands * j] as i32);
            }
        }
        sum >>= 16;
        for i in 0..bands / 2 {
            let v = sum.wrapping_mul(p.cosines[i]);
            out[i] = out[i].wrapping_add(v);
            let mirrored = &mut out[bands - 1 - i];
            *mirrored = if g % 2 == 0 { mirrored.wrapping_add(v) } else { mirrored.wrapping_sub(v) };
        }
    }
    out
}

/// First half of the window of eight bands, and of four: the A2DP tables.
const WINDOW8: [f32; 41] = [
    0.0,
    1.565_754e-4,
    3.432_564_2e-4,
    5.546_202e-4,
    8.239_195e-4,
    1.139_925_1e-3,
    1.476_401_7e-3,
    1.783_717_2e-3,
    2.011_825_4e-3,
    2.103_719_9e-3,
    1.994_545_5e-3,
    1.616_562_8e-3,
    9.021_545e-4,
    -1.788_053_6e-4,
    -1.649_731e-3,
    -3.497_174_5e-3,
    5.659_494_7e-3,
    8.029_412e-3,
    1.045_844_4e-2,
    1.274_723_4e-2,
    1.465_252_6e-2,
    1.590_456e-2,
    1.622_084_7e-2,
    1.531_841_1e-2,
    1.293_718_1e-2,
    8.857_575e-3,
    2.924_084_4e-3,
    -4.915_78e-3,
    -1.464_040_8e-2,
    -2.610_987_5e-2,
    -3.907_514e-2,
    -5.318_730_3e-2,
    6.799_894_3e-2,
    8.298_476e-2,
    9.757_539e-2,
    1.111_966_9e-1,
    1.232_645_5e-1,
    1.332_644_2e-1,
    1.407_535e-1,
    1.453_898_5e-1,
    1.469_550_7e-1,
];
const WINDOW4: [f32; 21] = [
    0.0,
    5.365_49e-4,
    1.491_883_6e-3,
    2.733_709e-3,
    3.837_202e-3,
    3.892_051_5e-3,
    1.865_816_9e-3,
    -3.060_123e-3,
    1.091_376_2e-2,
    2.043_850_9e-2,
    2.887_573_9e-2,
    3.219_393e-2,
    2.587_678e-2,
    6.132_452e-3,
    -2.882_172_7e-2,
    -7.764_635e-2,
    1.355_932_7e-1,
    1.949_878_4e-1,
    2.466_366_6e-1,
    2.818_282e-1,
    2.943_153_3e-1,
];

struct Synthesis {
    bands: usize,
    window: Vec<f32>,
    cosines: Vec<[f32; 8]>,
    v: Vec<Vec<f32>>,
}

impl Synthesis {
    fn new(bands: usize, channels: usize) -> Synthesis {
        let half: &[f32] = if bands == 8 { &WINDOW8 } else { &WINDOW4 };
        let n = 10 * bands;
        let window = (0..n)
            .map(|i| {
                let j = i.min(n - i);
                // the sign of the second half changes with every other block
                let odd = i != j && !(i / (2 * bands) + j / (2 * bands)).is_multiple_of(2);
                half[j] * bands as f32 * if odd { 1.0 } else { -1.0 }
            })
            .collect();
        let cosines = (0..2 * bands)
            .map(|k| {
                std::array::from_fn(|i| {
                    let x = (i as f64 + 0.5) * (k + bands / 2) as f64 * std::f64::consts::PI / bands as f64;
                    x.cos() as f32
                })
            })
            .collect();
        Synthesis { bands, window, cosines, v: vec![vec![0.0; 20 * bands]; channels] }
    }

    fn run(&mut self, channel: usize, s: &[f32; 8], out: &mut Vec<i16>) {
        let m = self.bands;
        let v = &mut self.v[channel];
        v.copy_within(..18 * m, 2 * m);
        for (v, c) in v.iter_mut().zip(&self.cosines) {
            *v = s[..m].iter().zip(c).map(|(a, b)| a * b).sum();
        }
        for j in 0..m {
            let sum: f32 = (0..5)
                .map(|i| {
                    v[4 * m * i + j] * self.window[2 * m * i + j]
                        + v[4 * m * i + 3 * m + j] * self.window[2 * m * i + m + j]
                })
                .sum();
            out.push(sum.round().clamp(-32768.0, 32767.0) as i16);
        }
    }
}

// ---------------------------------------------------------------------------------------
// encoder
// ---------------------------------------------------------------------------------------

struct BitWriter {
    out: Vec<u8>,
    acc: u32,
    n: u32,
}

impl BitWriter {
    fn put(&mut self, v: u32, bits: u32) {
        self.acc = self.acc << bits | v;
        self.n += bits;
        while self.n >= 8 {
            self.n -= 8;
            self.out.push((self.acc >> self.n) as u8);
        }
    }
}

/// Scale factor of values with 15 fractional bits: they are below `2^(factor + 1)`.
fn scale_factor(values: impl Iterator<Item = i32>) -> u8 {
    let largest = values.fold(0, |m, v| m.max(v.unsigned_abs()));
    (32 - (largest >> 16).leading_zeros()).min(15) as u8
}

/// `values[channel][block][band]`
fn encode_frame(h: &Header, values: &mut [Vec<[i32; 8]>]) -> Vec<u8> {
    let mut scale = [[0u8; 8]; 2];
    for (s, v) in scale.iter_mut().zip(values.iter()) {
        for (sb, s) in s.iter_mut().enumerate().take(h.bands) {
            *s = scale_factor(v.iter().map(|b| b[sb]));
        }
    }
    let mut join = 0u32;
    if let (Mode::Joint, [left, right]) = (h.mode, &mut *values) {
        for sb in 0..h.bands - 1 {
            let mid = |l: &[i32; 8], r: &[i32; 8]| ((l[sb] as i64 + r[sb] as i64) >> 1) as i32;
            let side = |l: &[i32; 8], r: &[i32; 8]| ((l[sb] as i64 - r[sb] as i64) >> 1) as i32;
            let m = scale_factor(left.iter().zip(right.iter()).map(|(l, r)| mid(l, r)));
            let s = scale_factor(left.iter().zip(right.iter()).map(|(l, r)| side(l, r)));
            if scale[0][sb] + scale[1][sb] > m + s {
                join |= 1 << (h.bands - 1 - sb);
                (scale[0][sb], scale[1][sb]) = (m, s);
                for (l, r) in left.iter_mut().zip(right.iter_mut()) {
                    (l[sb], r[sb]) = (mid(l, r), side(l, r));
                }
            }
        }
    }
    let bits = h.allocate(&scale);
    let mut w = BitWriter { out: Vec::with_capacity(h.size()), acc: 0, n: 0 };
    if h.msbc {
        w.out.extend([0xad, 0, 0, 0]);
    } else {
        let mode = h.mode as u8;
        let b = (h.rate as u8) << 6 | (h.blocks as u8 / 4 - 1) << 4 | mode << 2 | (h.snr as u8) << 1;
        w.out.extend([0x9c, b | (h.bands == 8) as u8, h.bitpool as u8, 0]);
    }
    if h.mode == Mode::Joint {
        w.put(join, h.bands as u32);
    }
    for s in &scale[..values.len()] {
        for &s in &s[..h.bands] {
            w.put(s as u32, 4);
        }
    }
    for b in 0..h.blocks {
        for (c, v) in values.iter().enumerate() {
            for sb in 0..h.bands {
                let n = bits[c][sb] as u32;
                if n > 0 {
                    let levels = (1i64 << n) - 1;
                    let q = (((v[b][sb] as i64 * levels) >> (scale[c][sb] + 16)) + levels) >> 1;
                    w.put(q.clamp(0, levels) as u32, n);
                }
            }
        }
    }
    w.put(0, (8 - w.n) % 8);
    let mut out = w.out;
    out.resize(h.size(), 0);
    out[3] = check(&out, h.overhead() - 32);
    out
}

pub struct SbcEncoder {
    params: CodecParameters,
    header: Header,
    time_base: Rational,
    /// Samples not coded yet behind nine blocks of the past.
    buf: Vec<Vec<i16>>,
    start: Option<i64>,
    done: i64,
    queue: VecDeque<Packet>,
    flushed: bool,
}

/// Encoder factory. Options: `sbc_delay` (longest algorithmic delay, 0.001 - 0.013 s), `msbc`,
/// `global_quality` (118 per step of the bit pool, in place of the bit rate) or `q`.
pub fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    let p = &cfg.params;
    let o = &cfg.options;
    let Some(rate) = RATES.iter().position(|&r| r == p.sample_rate) else {
        return Err(Error::arg(format!(
            "sbc: sample rate {} (16000, 32000, 44100, 48000 are possible)",
            p.sample_rate
        )));
    };
    if !(1..=2).contains(&p.channels) {
        return Err(Error::arg(format!("sbc: {} channels are not supported (mono or stereo)", p.channels)));
    }
    let delay = match o.get("sbc_delay") {
        None => 13_000,
        Some(v) => fffmpeg_core::rational::parse_time(v)
            .ok_or_else(|| Error::arg(format!("sbc: invalid duration '{v}' for sbc_delay")))?,
    };
    if !(1_000..=13_000).contains(&delay) {
        return Err(Error::arg(format!("sbc: sbc_delay {} is out of range [0.001 - 0.013]", delay as f64 / 1e6)));
    }
    let header = if o.get_bool("msbc", false) {
        if p.channels != 1 || p.sample_rate != 16000 {
            return Err(Error::arg("sbc: mSBC requires mono channel at 16000 Hz"));
        }
        Header::msbc()
    } else {
        let bit_rate = if p.bit_rate == 0 { 128_000 } else { p.bit_rate };
        let quality = match o.get_parsed::<f64>("q")? {
            Some(q) => q * QUALITY as f64,
            None => o.get_parsed::<f64>("global_quality")?.unwrap_or(0.0),
        };
        choose(rate, p.channels, bit_rate, quality as i64, delay as u64)
    };
    let mut params = CodecParameters::audio(CodecId::Sbc, p.sample_rate, p.channels, SampleFormat::S16);
    params.channel_mask = p.channel_mask;
    params.frame_size = header.samples() as u32;
    params.bit_rate = header.size() as u64 * 8 * p.sample_rate as u64 / header.samples() as u64;
    Ok(Box::new(SbcEncoder {
        params,
        header,
        time_base: if cfg.time_base.is_valid() { cfg.time_base } else { Rational::new(1, p.sample_rate as i64) },
        buf: vec![vec![0; 9 * header.bands]; p.channels as usize],
        start: None,
        done: 0,
        queue: VecDeque::new(),
        flushed: false,
    }))
}

/// The parameters ffmpeg's encoder takes for a rate, a quality and a delay (in microseconds).
fn choose(rate: usize, channels: u16, bit_rate: u64, quality: i64, delay: u64) -> Header {
    let mono = channels == 1;
    let mode = match () {
        _ if mono => Mode::Mono,
        _ if bit_rate >= 180_000 => Mode::Stereo,
        _ => Mode::Joint,
    };
    let (fast, low) = if mono { (270_000, 3_000) } else { (420_000, 4_000) };
    let (bands, mode) = match bit_rate > fast || delay <= low {
        // (joint again at the highest rates)
        true if !mono && bit_rate > fast => (4, Mode::Joint),
        true => (4, mode),
        false => (8, mode),
    };
    let sr = RATES[rate] as u64;
    let fits = |blocks: u64| (blocks + 10) * bands as u64 * 1_000_000 <= delay * sr;
    let blocks = [16, 12, 8].into_iter().find(|&b| fits(b)).unwrap_or(4) as usize;
    let mut h = Header { msbc: false, rate, blocks, mode, snr: false, bands, bitpool: 0 };
    let pool = if quality > 0 {
        quality / QUALITY
    } else {
        let bits = bit_rate as f64 * h.samples() as f64 / sr as f64;
        ((bits - h.overhead() as f64) / blocks as f64).round() as i64
    };
    // (ffmpeg's lets rates that are out of reach overflow the field)
    h.bitpool = pool.clamp(0, h.largest_pool().min(250) as i64) as usize;
    h
}

impl SbcEncoder {
    fn code(&mut self) {
        let h = self.header;
        let past = 9 * h.bands;
        let mut at = 0;
        while self.buf[0].len() >= at + past + h.samples() {
            let mut values: Vec<Vec<[i32; 8]>> = self
                .buf
                .iter()
                .map(|x| (0..h.blocks).map(|b| analyse(&x[at + b * h.bands..][..10 * h.bands], h.bands)).collect())
                .collect();
            let data = encode_frame(&h, &mut values);
            at += h.samples();
            let rate = Rational::new(1, self.params.sample_rate as i64);
            let ts = |samples: i64| self.start.unwrap_or(0) + rescale(samples, rate, self.time_base);
            let pts = ts(self.done);
            self.done += h.samples() as i64;
            self.queue.push_back(Packet {
                data,
                pts: Some(pts),
                dts: Some(pts),
                duration: ts(self.done) - pts,
                time_base: self.time_base,
                key: true,
                ..Default::default()
            });
        }
        for b in &mut self.buf {
            b.drain(..at);
        }
    }
}

impl Encoder for SbcEncoder {
    fn params(&self) -> &CodecParameters {
        &self.params
    }
    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        let Frame::Audio(f) = frame else {
            return Err(Error::arg("sbc encoder: expected an audio frame"));
        };
        if f.channels() != self.buf.len() {
            return Err(Error::arg("sbc encoder: the number of channels changed"));
        }
        if self.start.is_none() {
            self.start = Some(f.pts.map_or(0, |p| rescale(p, f.time_base, self.time_base)));
        }
        let mut append = |planes: &[Vec<i16>]| {
            let n = planes.iter().map(|p| p.len()).min().unwrap_or(0);
            for (b, p) in self.buf.iter_mut().zip(planes) {
                b.extend_from_slice(&p[..n]);
            }
        };
        match &f.data {
            AudioData::S16(p) => append(p),
            other => append(&other.to_s16()),
        }
        self.code();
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
        // like ffmpeg's: the samples of an incomplete last frame are not coded
        self.flushed = true;
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// decoder
// ---------------------------------------------------------------------------------------

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl BitReader<'_> {
    /// At most 16 bits; zeros behind the end.
    fn get(&mut self, n: u32) -> u32 {
        let at = self.pos / 8;
        let word = (0..3).fold(0u32, |w, i| w << 8 | self.data.get(at + i).copied().unwrap_or(0) as u32);
        let v = word >> (24 - self.pos % 8 - n as usize) & ((1 << n) - 1);
        self.pos += n as usize;
        v
    }
}

pub struct SbcDecoder {
    synthesis: Option<(usize, usize, Synthesis)>,
    queue: VecDeque<Frame>,
    flushed: bool,
}

pub fn make_decoder(_params: &CodecParameters, _opts: &Options) -> Result<Box<dyn Decoder>> {
    Ok(Box::new(SbcDecoder { synthesis: None, queue: VecDeque::new(), flushed: false }))
}

impl SbcDecoder {
    fn frame(&mut self, h: &Header, d: &[u8], out: &mut [Vec<i16>]) -> Result<()> {
        if check(d, h.overhead() - 32) != d[3] {
            return Err(Error::invalid("sbc: header check failed"));
        }
        let channels = h.channels();
        let mut r = BitReader { data: d, pos: 32 };
        let join = if h.mode == Mode::Joint { r.get(h.bands as u32) & !1 } else { 0 };
        let mut scale = [[0u8; 8]; 2];
        for s in &mut scale[..channels] {
            for s in &mut s[..h.bands] {
                *s = r.get(4) as u8;
            }
        }
        let bits = h.allocate(&scale);
        if !matches!(&self.synthesis, Some((b, c, _)) if (*b, *c) == (h.bands, channels)) {
            self.synthesis = Some((h.bands, channels, Synthesis::new(h.bands, channels)));
        }
        let Some((_, _, synthesis)) = &mut self.synthesis else { return Ok(()) };
        for _ in 0..h.blocks {
            let mut s = [[0f32; 8]; 2];
            for c in 0..channels {
                for sb in 0..h.bands {
                    let n = bits[c][sb] as u32;
                    if n > 0 {
                        let level = (2 * r.get(n) + 1) as f32 / ((1u32 << n) - 1) as f32 - 1.0;
                        s[c][sb] = level * (2u32 << scale[c][sb]) as f32;
                    }
                }
            }
            for sb in 0..h.bands {
                if join >> (h.bands - 1 - sb) & 1 != 0 {
                    (s[0][sb], s[1][sb]) = (s[0][sb] + s[1][sb], s[0][sb] - s[1][sb]);
                }
            }
            for (c, out) in out.iter_mut().enumerate() {
                synthesis.run(c, &s[c], out);
            }
        }
        Ok(())
    }
}

impl Decoder for SbcDecoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        let mut d = &packet.data[..];
        let mut samples = 0;
        while !d.is_empty() {
            let h = Header::parse(d).ok_or_else(|| Error::invalid("sbc: no frame header"))?;
            if d.len() < h.size() || d.len() < 4 + (h.overhead() - 32).div_ceil(8) {
                return Err(Error::invalid("sbc: frame cut short"));
            }
            let (now, rest) = d.split_at(h.size());
            let mut out = vec![Vec::with_capacity(h.samples()); h.channels()];
            self.frame(&h, now, &mut out)?;
            let mut f = AudioFrame::new(AudioData::S16(out), RATES[h.rate]);
            let rate = Rational::new(1, RATES[h.rate] as i64);
            f.pts = packet.pts.map(|p| p + rescale(samples, rate, packet.time_base));
            f.time_base = packet.time_base;
            samples += h.samples() as i64;
            self.queue.push_back(Frame::Audio(f));
            d = rest;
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
        self.flushed = true;
        Ok(())
    }
    fn reset(&mut self) {
        self.synthesis = None;
        self.queue.clear();
        self.flushed = false;
    }
}

// ---------------------------------------------------------------------------------------
// raw format
// ---------------------------------------------------------------------------------------

struct Raw;

impl Framing for Raw {
    type Header = Header;
    const HEADER_LEN: usize = 4;
    fn parse(buf: &[u8]) -> Option<Header> {
        Header::parse(buf)
    }
    fn frame_size(h: &Header) -> usize {
        h.size()
    }
    fn samples(h: &Header) -> u32 {
        h.samples() as u32
    }
    fn sample_rate(h: &Header) -> u32 {
        RATES[h.rate]
    }
    fn compatible(a: &Header, b: &Header) -> bool {
        (a.msbc, a.rate, a.channels()) == (b.msbc, b.rate, b.channels())
    }
    fn params(h: &Header, _: &[u8]) -> CodecParameters {
        let mut p = CodecParameters::audio(CodecId::Sbc, RATES[h.rate], h.channels() as u16, SampleFormat::S16);
        p.frame_size = h.samples() as u32;
        p
    }
}

/// Content probe: the sync word is a byte only, so many frames in a row are asked for.
pub fn probe(p: &ProbeData) -> u32 {
    match probe_score::<Raw>(p.buf, |_| true) {
        90 => 51,
        _ => 0,
    }
}

pub fn open(input: Input, _opts: &Options) -> Result<Box<dyn Demuxer>> {
    Ok(Box::new(FramedDemuxer::<Raw>::open(input)?))
}

pub struct SbcMuxer {
    out: Output,
}

pub fn create(out: Output, _opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(SbcMuxer { out }))
}

impl Muxer for SbcMuxer {
    fn write_header(&mut self, streams: &[Stream], _metadata: &Metadata) -> Result<()> {
        if streams.len() != 1 || streams[0].params.codec_id != CodecId::Sbc {
            return Err(Error::arg("the sbc muxer takes exactly one sbc stream"));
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

    fn config(rate: u32, channels: u16, bits: u64, options: &[(&str, &str)]) -> EncoderConfig {
        let mut p = CodecParameters::audio(CodecId::Sbc, rate, channels, SampleFormat::S16);
        p.bit_rate = bits;
        let mut c = EncoderConfig::new(p, Rational::new(1, rate as i64));
        for (k, v) in options {
            c.options.set(*k, *v);
        }
        c
    }

    fn encode(cfg: &EncoderConfig, x: &[Vec<i16>]) -> Vec<Packet> {
        let mut e = make_encoder(cfg).unwrap();
        for at in (0..x[0].len()).step_by(1000) {
            let part = x.iter().map(|c| c[at..(at + 1000).min(c.len())].to_vec()).collect();
            e.send_frame(&Frame::Audio(AudioFrame::new(AudioData::S16(part), cfg.params.sample_rate))).unwrap();
        }
        e.flush().unwrap();
        std::iter::from_fn(|| e.receive_packet().ok()).collect()
    }

    fn decode(packets: &[Packet]) -> Vec<Vec<i16>> {
        let mut d = make_decoder(&CodecParameters::new(CodecId::Sbc), &Options::new()).unwrap();
        let mut out: Vec<Vec<i16>> = Vec::new();
        for p in packets {
            d.send_packet(p).unwrap();
            while let Ok(Frame::Audio(f)) = d.receive_frame() {
                let AudioData::S16(planes) = f.data else { panic!("format") };
                out.resize(planes.len(), Vec::new());
                for (o, p) in out.iter_mut().zip(&planes) {
                    o.extend_from_slice(p);
                }
            }
        }
        out
    }

    /// The first bytes of what ffmpeg's encoder writes for these settings.
    #[test]
    fn parameters() {
        for (rate, ch, bits, options, want) in [
            (44100, 2, 0, &[][..], [0xbd, 0x11]),
            (44100, 2, 200_000, &[], [0xb9, 0x1e]),
            (44100, 2, 179_999, &[], [0xbd, 0x1a]),
            (44100, 2, 180_000, &[], [0xb9, 0x1b]),
            (44100, 2, 450_000, &[], [0xbc, 0x25]),
            (32000, 2, 420_000, &[], [0x79, 0x63]),
            (44100, 1, 229_000, &[], [0xb1, 0x26]),
            (44100, 1, 270_001, &[], [0xb0, 0x15]),
            (16000, 1, 128_000, &[("sbc_delay", "0.004")], [0x01, 0x30]),
            (48000, 1, 128_000, &[("sbc_delay", "0.0015")], [0xd0, 0x05]),
            (44100, 1, 128_000, &[("sbc_delay", "0.0035")], [0x91, 0x0f]),
            (44100, 2, 128_000, &[("sbc_delay", "0.0045")], [0xad, 0x0f]),
            (44100, 2, 128_000, &[("global_quality", "4000")], [0xbd, 0x21]),
        ] {
            let x = vec![vec![100i16; 256]; ch as usize];
            let p = encode(&config(rate, ch, bits, options), &x);
            assert_eq!(p[0].data[1..3], want, "{rate} {ch} {bits} {options:?}");
            assert_eq!(p[0].data.len(), Header::parse(&p[0].data).unwrap().size());
        }
    }

    #[test]
    fn round_trips() {
        for (rate, ch, bits, options, floor) in [
            (44100, 2, 328_000, &[][..], 1e4),
            (48000, 2, 600_000, &[], 1e4),
            (48000, 1, 200_000, &[], 1e4),
            (16000, 1, 0, &[("msbc", "1")], 1e2),
            (44100, 2, 128_000, &[], 1e2),
        ] {
            let x: Vec<Vec<i16>> = (0..ch)
                .map(|c| (0..9000).map(|i| (9000.0 * (i as f64 * (0.05 + 0.03 * c as f64)).sin()) as i16).collect())
                .collect();
            let packets = encode(&config(rate, ch, bits, options), &x);
            let y = decode(&packets);
            let bands = Header::parse(&packets[0].data).unwrap().bands;
            let delay = 9 * bands + 1;
            for (x, y) in x.iter().zip(&y) {
                let (mut s, mut n) = (0f64, 0f64);
                for (a, b) in x[1000..8000].iter().zip(&y[1000 + delay..]) {
                    s += (*a as f64).powi(2);
                    n += (*a as f64 - *b as f64).powi(2);
                }
                assert!(s / n > floor, "{rate} {ch} {bits}: {:.1}", s / n);
            }
        }
    }

    #[test]
    fn damage_is_an_error() {
        let mut v = 7u32;
        let mut d = make_decoder(&CodecParameters::new(CodecId::Sbc), &Options::new()).unwrap();
        for i in 0..20_000 {
            let mut data: Vec<u8> = (0..600)
                .map(|_| {
                    v = v.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (v >> 24) as u8
                })
                .collect();
            data[0] = 0x9c;
            let h = Header::parse(&data).unwrap();
            data.truncate(if i % 3 == 0 { i % 40 } else { h.size() });
            if i % 3 != 0 && data.len() > 4 + (h.overhead() - 32) / 8 {
                data[3] = check(&data, h.overhead() - 32);
            }
            let _ = d.send_packet(&Packet::new(0, data));
            while d.receive_frame().is_ok() {}
        }
    }
}
