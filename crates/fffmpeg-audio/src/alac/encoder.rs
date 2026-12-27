//! ALAC framing: channel elements, stereo decorrelation, predictor search.
//!
//! Packets are independent of each other, so a batch of blocks is encoded in parallel.
//!
//! | `compression_level` | prediction |
//! |---|---|
//! | 0 | none (samples stored as they are) |
//! | 1 | order 4, one stereo mode, no search |
//! | 2 (default) | order chosen from the Levinson-Durbin prediction error, stereo mode by estimate |
//! | 3 and up | several orders and all stereo modes, really coded |
use super::predict;
use super::rice;
use crate::flac::encoder::{autocorr, levinson, order2_cost, tukey_window, BitW, MAX_LPC_ORDER};
use fffmpeg_core::{
    rescale, AudioData, CodecId, CodecParameters, Encoder, EncoderConfig, Error, Frame, Packet, Rational, Result,
    SampleFormat,
};
use rayon::prelude::*;
use std::collections::VecDeque;

/// Samples per channel in every packet but the last.
pub const FRAME_SIZE: usize = 4096;
/// Autocorrelation lags computed (one more than the largest order tried by default).
const LAGS: usize = 33;

/// Channel elements of a packet, as indices into the channels of the input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Element {
    Single(usize),
    Pair(usize, usize),
    Lfe(usize),
}

/// The elements for `channels` channels in the order of ffmpeg's native layouts; the
/// format has one layout per channel count (centre first, LFE last).
fn elements(channels: usize, mask: u64) -> Vec<Element> {
    use Element::*;
    /// FL FR FC LFE BL BR BC, "6.1(back)"; the usual 6.1 has BC SL SR instead.
    const BACK_61: u64 = 0x13f;
    match channels {
        1 => vec![Single(0)],
        2 => vec![Pair(0, 1)],
        3 => vec![Single(2), Pair(0, 1)],
        4 => vec![Single(2), Pair(0, 1), Single(3)],
        5 => vec![Single(2), Pair(0, 1), Pair(3, 4)],
        6 => vec![Single(2), Pair(0, 1), Pair(4, 5), Lfe(3)],
        7 if mask == BACK_61 => vec![Single(2), Pair(0, 1), Pair(4, 5), Single(6), Lfe(3)],
        7 => vec![Single(2), Pair(0, 1), Pair(5, 6), Single(4), Lfe(3)],
        // the format's 7.1 has front centre pairs where the usual one has side channels
        _ => vec![Single(2), Pair(6, 7), Pair(0, 1), Pair(4, 5), Lfe(3)],
    }
}

/// How hard to look for a good predictor.
#[derive(Clone, Copy, Debug)]
struct Search {
    store: bool,
    min_order: usize,
    max_order: usize,
    /// Orders are multiples of this (four has SIMD kernels), unless the limits say otherwise.
    step: usize,
    /// Orders really coded, best estimate first.
    tries: usize,
    /// Try every stereo mode instead of the best by estimate.
    all_stereo: bool,
}

struct BlockConfig {
    search: Search,
    channels: usize,
    bits: u32,
    elements: Vec<Element>,
    window: Vec<f64>,
}

#[derive(Default)]
struct Scratch {
    /// Work copies of the two channels of an element.
    a: Vec<i32>,
    b: Vec<i32>,
    low: Vec<u32>,
    windowed: Vec<f64>,
    residual: Vec<i32>,
}

struct Predicted {
    /// Oldest tap first.
    coefs: [i32; predict::MAX_ORDER],
    order: usize,
    residual: Vec<i32>,
    bits: u64,
}

/// Find a predictor for `x` (`bits` wide) and run it.
fn predict_channel(cfg: &BlockConfig, x: &[i32], bits: u32, sc: &mut Scratch) -> Predicted {
    let s = &cfg.search;
    let n = x.len();
    let max = s.max_order.min(n.saturating_sub(1) / 2).max(1);
    let min = s.min_order.min(max);
    let mut r = [0f64; LAGS];
    sc.windowed.clear();
    if n == cfg.window.len() {
        sc.windowed.extend(x.iter().zip(&cfg.window).map(|(&v, &w)| v as f64 * w));
    } else {
        let w = tukey_window(n, 0, n, 0.5);
        sc.windowed.extend(x.iter().zip(&w).map(|(&v, &w)| v as f64 * w));
    }
    sc.windowed.resize(n + LAGS, 0.0);
    match max {
        0..=8 => autocorr::<9>(&sc.windowed, n, &mut r),
        9..=16 => autocorr::<17>(&sc.windowed, n, &mut r),
        _ => autocorr::<33>(&sc.windowed, n, &mut r),
    }
    // a little white noise keeps the recursion stable
    r[0] *= 1.0 + 1e-9;
    let mut coefs = [[0f64; MAX_LPC_ORDER]; MAX_LPC_ORDER];
    let mut err = [0f64; MAX_LPC_ORDER + 1];
    let top = levinson(&r, max, &mut coefs, &mut err);
    let allowed = |m: usize| m == min || m == max || m.is_multiple_of(s.step);
    let mut orders: Vec<(f64, usize)> = (min..=max)
        .filter(|&m| allowed(m) && m <= top.max(min))
        .map(|m| {
            let e = err[m.min(top)].max(1e-3) / n as f64;
            (n as f64 * 0.5 * e.max(1e-9).log2() + 16.0 * m as f64, m)
        })
        .collect();
    orders.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut best: Option<Predicted> = None;
    for &(_, order) in orders.iter().take(s.tries) {
        let mut q = [0i32; predict::MAX_ORDER];
        if order <= top {
            let mut carry = 0.0;
            for (j, &c) in coefs[order - 1][..order].iter().enumerate() {
                let v = c * (1 << predict::SHIFT) as f64 + carry;
                let i = v.round().clamp(-32768.0, 32767.0);
                carry = (v - i).clamp(-1.0, 1.0);
                q[order - 1 - j] = i as i32;
            }
        }
        let mut adapted = q;
        let mut residual = std::mem::take(&mut sc.residual);
        predict::residual(x, &mut adapted[..order], bits, &mut residual);
        let cost = if s.tries > 1 { rice::estimate(&residual) + 16 * order as u64 } else { 0 };
        if best.as_ref().is_none_or(|b| cost < b.bits) {
            if let Some(b) = best.take() {
                sc.residual = b.residual;
            }
            best = Some(Predicted { coefs: q, order, residual, bits: cost });
        } else {
            sc.residual = residual;
        }
    }
    best.expect("at least one order is tried")
}

/// `(mix bits, mix weight)` of a stereo mode; weight 0 keeps left and right.
type Mix = (u32, i32);
const STEREO: [Mix; 5] = [(0, 0), (2, 1), (2, 2), (2, 3), (2, 4)];

/// Left / right to a weighted mean and the difference.
fn mix(l: &[i32], r: &[i32], (shift, weight): Mix, u: &mut Vec<i32>, v: &mut Vec<i32>) {
    u.clear();
    v.clear();
    if weight == 0 {
        u.extend_from_slice(l);
        v.extend_from_slice(r);
    } else {
        // r + weight * (l - r) / 2^shift, rounded down
        u.extend(l.iter().zip(r).map(|(&l, &r)| r + ((weight * (l - r)) >> shift)));
        v.extend(l.iter().zip(r).map(|(&l, &r)| l - r));
    }
}

fn bits_of(cost: u64, n: usize) -> f64 {
    n as f64 * ((cost as f64 / n.max(1) as f64) + 0.5).log2()
}

fn choose_mix(l: &[i32], r: &[i32], sc: &mut Scratch) -> Mix {
    let n = l.len();
    let (cl, cr) = (bits_of(order2_cost(l), n), bits_of(order2_cost(r), n));
    let (mut u, mut v) = (std::mem::take(&mut sc.a), std::mem::take(&mut sc.b));
    mix(l, r, (2, 2), &mut u, &mut v);
    let (cm, cd) = (bits_of(order2_cost(&u), n), bits_of(order2_cost(&v), n));
    (sc.a, sc.b) = (u, v);
    [(cl + cr, (0, 0)), (cm + cd, (2, 2)), (cl + cd, (2, 4))]
        .into_iter()
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map_or((0, 0), |o| o.1)
}

fn put_header(w: &mut BitW, tag: u64, instance: u32, n: usize, low_bytes: u32, stored: bool) {
    let partial = n != FRAME_SIZE;
    w.put(3, tag);
    w.put(4, instance as u64);
    w.put(12, 0);
    w.put(1, partial as u64);
    w.put(2, low_bytes as u64);
    w.put(1, stored as u64);
    if partial {
        w.put(32, n as u64);
    }
}

fn put_stored(w: &mut BitW, tag: u64, instance: u32, chans: &[&[i32]], bits: u32) {
    let n = chans[0].len();
    put_header(w, tag, instance, n, 0, true);
    for i in 0..n {
        for c in chans {
            w.put_signed(bits, c[i]);
        }
    }
}

/// Bytes to split off the bottom of every sample before prediction: they are noise in
/// anything but quiet material, and the Rice parameter cannot grow enough to carry them.
fn low_bytes(chans: &[&[i32]], bits: u32) -> u32 {
    match bits {
        0..=20 => 0,
        21..=24 => {
            let n = chans[0].len() as u64;
            let mean = chans.iter().map(|c| order2_cost(c) / n.max(1)).max().unwrap_or(0);
            (mean > 1 << 11) as u32
        }
        _ => 2,
    }
}

/// Code one element with one stereo mode. False: this data needs the stored form.
#[allow(clippy::too_many_arguments)]
fn put_coded(
    cfg: &BlockConfig,
    w: &mut BitW,
    tag: u64,
    instance: u32,
    chans: &[&[i32]],
    low: u32,
    stereo: Mix,
    sc: &mut Scratch,
) -> bool {
    let n = chans[0].len();
    put_header(w, tag, instance, n, low, false);
    w.put(8, stereo.0 as u64);
    w.put(8, stereo.1 as u64);
    let width = cfg.bits - 8 * low + (chans.len() as u32 - 1);
    let (mut a, mut b) = (std::mem::take(&mut sc.a), std::mem::take(&mut sc.b));
    if let [l, r] = chans {
        mix(l, r, stereo, &mut a, &mut b);
    } else {
        a.clear();
        a.extend_from_slice(chans[0]);
    }
    let first = predict_channel(cfg, &a, width, sc);
    let second = (chans.len() == 2).then(|| predict_channel(cfg, &b, width, sc));
    (sc.a, sc.b) = (a, b);
    for p in [Some(&first), second.as_ref()].into_iter().flatten() {
        w.put(4, 0);
        w.put(4, predict::SHIFT as u64);
        w.put(3, 4); // history multiplier in quarters of the cookie's
        w.put(5, p.order as u64);
        for &c in p.coefs[..p.order].iter().rev() {
            w.put_signed(16, c);
        }
    }
    if low > 0 {
        for &v in &sc.low {
            w.put(8 * low, v as u64);
        }
    }
    let ok = rice::encode(w, &first.residual, width);
    let ok = ok && second.as_ref().is_none_or(|p| rice::encode(w, &p.residual, width));
    sc.residual = first.residual;
    ok
}

fn encode_element(cfg: &BlockConfig, w: &mut BitW, tag: u64, instance: u32, chans: &[&[i32]], sc: &mut Scratch) {
    let n = chans[0].len();
    let partial = if n != FRAME_SIZE { 32 } else { 0 };
    let stored = 23 + partial + n * chans.len() * cfg.bits as usize;
    let start = w.mark();
    let from = w.bit_len();
    if !cfg.search.store && n > 2 {
        let low = low_bytes(chans, cfg.bits);
        let mut high: [Vec<i32>; 2] = Default::default();
        let mut parts: [&[i32]; 2] = [&[]; 2];
        sc.low.clear();
        if low > 0 {
            let shift = 8 * low;
            let mask = (1u32 << shift) - 1;
            for (h, c) in high.iter_mut().zip(chans) {
                h.extend(c.iter().map(|&s| s >> shift));
            }
            for i in 0..n {
                sc.low.extend(chans.iter().map(|c| c[i] as u32 & mask));
            }
            for (p, h) in parts.iter_mut().zip(&high) {
                *p = h;
            }
        } else {
            for (p, c) in parts.iter_mut().zip(chans) {
                *p = c;
            }
        }
        let parts = &parts[..chans.len()];
        let modes: &[Mix] = match parts {
            [_] => &STEREO[..1],
            _ if cfg.search.all_stereo => &STEREO,
            [l, r, ..] => &[choose_mix(l, r, sc)],
            [] => return,
        };
        let mut best: Option<(usize, Mix)> = None;
        let mut current = None;
        for &m in modes {
            w.rewind(start);
            current = None;
            if put_coded(cfg, w, tag, instance, parts, low, m, sc) {
                let len = w.bit_len() - from;
                if best.is_none_or(|b| len < b.0) {
                    best = Some((len, m));
                }
                current = Some(m);
            }
        }
        if let Some((_, m)) = best.filter(|b| b.0 < stored) {
            if current != Some(m) {
                w.rewind(start);
                let _ = put_coded(cfg, w, tag, instance, parts, low, m, sc);
            }
            return;
        }
        w.rewind(start);
    }
    put_stored(w, tag, instance, chans, cfg.bits);
}

fn encode_block(cfg: &BlockConfig, chans: &[&[i32]], sc: &mut Scratch) -> Vec<u8> {
    let n = chans[0].len();
    let mut w = BitW::new(Vec::new(), n * cfg.channels * (cfg.bits as usize) / 8 + 256);
    let mut count = [0u32; 4];
    for e in &cfg.elements {
        let (tag, list): (u64, &[&[i32]]) = match *e {
            Element::Single(c) => (0, &[chans[c]]),
            Element::Pair(l, r) => (1, &[chans[l], chans[r]]),
            Element::Lfe(c) => (3, &[chans[c]]),
        };
        encode_element(cfg, &mut w, tag, count[tag as usize], list, sc);
        count[tag as usize] += 1;
    }
    w.put(3, 7);
    w.finish()
}

pub struct AlacEncoder {
    params: CodecParameters,
    cfg: BlockConfig,
    time_base: Rational,
    buf: Vec<Vec<i32>>,
    /// Blocks encoded together.
    batch: usize,
    parallel: bool,
    pool: Option<rayon::ThreadPool>,
    samples_out: u64,
    /// pts of the first sample in `time_base` units; `None` until the first frame.
    start_pts: Option<i64>,
    queue: VecDeque<Packet>,
    flushed: bool,
}

/// Encoder factory registered for [`CodecId::Alac`].
///
/// Options: `compression_level` (0-12, default 2), `min_prediction_order` and
/// `max_prediction_order` (1-30), `bits_per_raw_sample` (20, 24 or 32 for 32-bit input;
/// default 24 like ffmpeg).
pub fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    Ok(Box::new(AlacEncoder::new(cfg)?))
}

/// The 36-byte magic cookie: an `alac` atom around the 24-byte ALACSpecificConfig.
fn cookie(bits: u32, channels: u16, sample_rate: u32) -> Vec<u8> {
    let raw = FRAME_SIZE * channels as usize * bits as usize;
    // stored elements: 55 bits of header each, at most one per channel, and the end tag
    let largest = (raw + 55 * channels as usize + 3).div_ceil(8) as u32;
    let mut c = Vec::with_capacity(36);
    c.extend_from_slice(&36u32.to_be_bytes());
    c.extend_from_slice(b"alac");
    c.extend_from_slice(&0u32.to_be_bytes());
    c.extend_from_slice(&(FRAME_SIZE as u32).to_be_bytes());
    c.extend_from_slice(&[
        0,
        bits as u8,
        rice::HISTORY_MULT as u8,
        rice::INITIAL_HISTORY as u8,
        rice::RICE_LIMIT as u8,
        channels as u8,
    ]);
    c.extend_from_slice(&255u16.to_be_bytes());
    c.extend_from_slice(&largest.to_be_bytes());
    c.extend_from_slice(&sample_rate.saturating_mul(channels as u32 * bits).to_be_bytes());
    c.extend_from_slice(&sample_rate.to_be_bytes());
    c
}

impl AlacEncoder {
    pub fn new(cfg: &EncoderConfig) -> Result<AlacEncoder> {
        let p = &cfg.params;
        if p.channels == 0 || p.channels > 8 {
            return Err(Error::arg(format!("alac: unsupported channel count {} (1-8)", p.channels)));
        }
        if p.sample_rate == 0 {
            return Err(Error::arg("alac: the sample rate is not set"));
        }
        let level: i64 = cfg.options.get_parsed("compression_level")?.unwrap_or(2);
        if !(0..=12).contains(&level) {
            return Err(Error::arg(format!("alac: compression_level {level} is out of range (0-12)")));
        }
        let order = |name: &str| -> Result<Option<usize>> {
            match cfg.options.get_parsed::<i64>(name)? {
                None => Ok(None),
                Some(v) if (1..=predict::MAX_ORDER as i64).contains(&v) => Ok(Some(v as usize)),
                Some(v) => Err(Error::arg(format!("alac: {name} {v} is out of range (1-30)"))),
            }
        };
        let (min, max) = (order("min_prediction_order")?, order("max_prediction_order")?);
        let mut search = match level {
            0 | 1 => Search { store: level == 0, min_order: 4, max_order: 4, step: 4, tries: 1, all_stereo: false },
            2 => Search { store: false, min_order: 8, max_order: 8, step: 4, tries: 1, all_stereo: false },
            3..=5 => Search { store: false, min_order: 4, max_order: 16, step: 4, tries: 2, all_stereo: false },
            _ => Search { store: false, min_order: 4, max_order: 24, step: 4, tries: 4, all_stereo: true },
        };
        if min.is_some() || max.is_some() {
            search.min_order = min.unwrap_or(4);
            search.max_order = max.unwrap_or(search.max_order.max(search.min_order));
            search.step = 1;
            if search.min_order > search.max_order {
                return Err(Error::arg(format!(
                    "alac: invalid prediction orders: min={} max={}",
                    search.min_order, search.max_order
                )));
            }
        }
        let asked: Option<u32> = cfg.options.get_parsed("bits_per_raw_sample")?;
        let (fmt, bits) = match p.sample_fmt {
            Some(SampleFormat::S32 | SampleFormat::F32 | SampleFormat::F64) => {
                let bits = match asked.filter(|&b| b > 0).unwrap_or(p.bits_per_sample) {
                    b @ (20 | 24 | 32) => b,
                    0 => 24,
                    b if asked.is_none() => {
                        if b > 24 {
                            32
                        } else {
                            24
                        }
                    }
                    b => {
                        return Err(Error::arg(format!("alac: bits_per_raw_sample {b} is not supported (20, 24, 32)")))
                    }
                };
                (SampleFormat::S32, bits)
            }
            _ => match asked {
                None | Some(0 | 16) => (SampleFormat::S16, 16),
                Some(b) => {
                    return Err(Error::arg(format!(
                        "alac: bits_per_raw_sample {b} needs 32-bit input (-sample_fmt s32)"
                    )))
                }
            },
        };
        let mut params = CodecParameters::audio(CodecId::Alac, p.sample_rate, p.channels, fmt);
        params.channel_mask = fffmpeg_core::sample::alac_channel_mask(p.channels);
        params.bits_per_sample = bits;
        params.frame_size = FRAME_SIZE as u32;
        params.extradata = cookie(bits, p.channels, p.sample_rate);
        let time_base = if cfg.time_base.num > 0 && cfg.time_base.den > 0 {
            cfg.time_base
        } else {
            Rational::new(1, p.sample_rate as i64)
        };
        let workers = match cfg.threads {
            0 => rayon::current_num_threads(),
            n => n,
        };
        Ok(AlacEncoder {
            params,
            cfg: BlockConfig {
                search,
                channels: p.channels as usize,
                bits,
                elements: elements(p.channels as usize, p.channel_mask),
                window: tukey_window(FRAME_SIZE, 0, FRAME_SIZE, 0.5),
            },
            time_base,
            buf: vec![Vec::new(); p.channels as usize],
            batch: if workers > 1 { (workers * 4).clamp(8, 256) } else { 1 },
            parallel: workers > 1,
            pool: (cfg.threads > 1)
                .then(|| rayon::ThreadPoolBuilder::new().num_threads(cfg.threads).build().ok())
                .flatten(),
            samples_out: 0,
            start_pts: None,
            queue: VecDeque::new(),
            flushed: false,
        })
    }

    fn encode_buffered(&mut self, flush: bool) {
        let avail = self.buf[0].len();
        let blocks = if flush { avail.div_ceil(FRAME_SIZE) } else { avail / FRAME_SIZE };
        if blocks == 0 || (!flush && blocks < self.batch) {
            return;
        }
        let total = (blocks * FRAME_SIZE).min(avail);
        let (cfg, buf) = (&self.cfg, &self.buf);
        let one = |i: usize, sc: &mut Scratch| {
            let mut chans: [&[i32]; 8] = [&[]; 8];
            for (dst, src) in chans.iter_mut().zip(buf) {
                *dst = &src[i * FRAME_SIZE..((i + 1) * FRAME_SIZE).min(total)];
            }
            encode_block(cfg, &chans[..cfg.channels], sc)
        };
        let packets: Vec<Vec<u8>> = if self.parallel && blocks > 1 {
            let run = || (0..blocks).into_par_iter().map_init(Scratch::default, |sc, i| one(i, sc)).collect();
            match &self.pool {
                Some(pool) => pool.install(run),
                None => run(),
            }
        } else {
            let mut sc = Scratch::default();
            (0..blocks).map(|i| one(i, &mut sc)).collect()
        };
        let rate = Rational::new(1, self.params.sample_rate as i64);
        let start = self.start_pts.unwrap_or(0);
        for (i, data) in packets.into_iter().enumerate() {
            let n = FRAME_SIZE.min(total - i * FRAME_SIZE) as u64;
            let pts = start + rescale(self.samples_out as i64, rate, self.time_base);
            self.samples_out += n;
            let end = start + rescale(self.samples_out as i64, rate, self.time_base);
            self.queue.push_back(Packet {
                data,
                pts: Some(pts),
                dts: Some(pts),
                duration: end - pts,
                time_base: self.time_base,
                key: true,
                ..Default::default()
            });
        }
        for ch in self.buf.iter_mut() {
            ch.drain(..total);
        }
    }
}

impl Encoder for AlacEncoder {
    fn params(&self) -> &CodecParameters {
        &self.params
    }

    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        let Frame::Audio(af) = frame else {
            return Err(Error::arg("alac encoder: expected an audio frame"));
        };
        if self.flushed {
            return Err(Error::arg("alac encoder: frame sent after flush"));
        }
        if af.channels() != self.cfg.channels {
            return Err(Error::arg(format!(
                "alac encoder: frame has {} channels, expected {}",
                af.channels(),
                self.cfg.channels
            )));
        }
        if self.start_pts.is_none() {
            self.start_pts = Some(af.pts.map_or(0, |p| rescale(p, af.time_base, self.time_base)));
            if af.channel_mask != 0 {
                self.cfg.elements = elements(self.cfg.channels, af.channel_mask);
            }
        }
        let shift = 32 - self.cfg.bits;
        let wide = |buf: &mut [Vec<i32>], planes: &[Vec<i32>]| {
            for (dst, src) in buf.iter_mut().zip(planes) {
                dst.extend(src.iter().map(|&s| s >> shift));
            }
        };
        let narrow = |buf: &mut [Vec<i32>], planes: &[Vec<i16>]| {
            for (dst, src) in buf.iter_mut().zip(planes) {
                dst.extend(src.iter().map(|&s| s as i32));
            }
        };
        match (&af.data, self.cfg.bits) {
            (AudioData::S16(p), 16) => narrow(&mut self.buf, p),
            (other, 16) => narrow(&mut self.buf, &other.to_s16()),
            (AudioData::S32(p), _) => wide(&mut self.buf, p),
            (other, _) => wide(&mut self.buf, &other.to_s32()),
        }
        self.encode_buffered(false);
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
            self.encode_buffered(true);
            self.flushed = true;
        }
        Ok(())
    }
}
