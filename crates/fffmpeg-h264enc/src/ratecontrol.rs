//! Rate control: constant QP, constant rate factor, average bitrate, and a VBV
//! (leaky bucket) constraint on top of the latter two. An average bitrate can be planned
//! from the statistics of a first pass.
use crate::config::{Params, RateControl};
use crate::fmath;
use crate::mbenc::{SLICE_B, SLICE_I, SLICE_P};
use fffmpeg_core::{Error, Result};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};

#[inline]
pub fn qp2qscale(qp: f64) -> f64 {
    0.85 * crate::fmath::exp2((qp - 12.0) / 6.0)
}

#[inline]
pub fn qscale2qp(q: f64) -> f64 {
    12.0 + 6.0 * crate::fmath::log2(q / 0.85)
}

/// Complexity (look-ahead cost per macroblock) at which CRF equals the QP.
const BASE_CPLX: f64 = 300.0;
/// Complexity that even a still picture has, when adaptive quantisation is on (measured).
const CPLX_FLOOR: f64 = 100.0;
/// Initial guess of `bits * qscale / cost` per picture type (P, B, I).
const PRED_INIT: [f64; 3] = [1.2, 0.8, 3.0];
/// The part of the buffer that a picture may take, and how much larger than planned it may
/// become if it fits: hardly, for that leaves too little for the pictures that follow. A buffer of
/// less than a quarter of a second is full again soon enough (both measured).
const ROOM: f64 = 0.94;
const OVER: f64 = 1.15;
const OVER_SHORT: f64 = 1.5;
/// The largest step of a size prediction, as a factor.
const LEARN: f64 = 1.7;
/// How bits follow the quantiser scale when a second pass moves the QP of a picture.
const PASS_SLOPE: f64 = 1.15;

/// How bits follow the quantiser scale within a picture.
const ROW_SLOPE: f64 = 1.1;
/// Bits of an intra macroblock against those of an inter macroblock of the same look-ahead
/// cost.
pub const INTRA_COST: f64 = PRED_INIT[2] / PRED_INIT[0];

/// The size of a picture, watched while its macroblock rows are coded: they are quantised
/// so that it ends within its limits. A row goes by the rows that are at least `window` above
/// it, whatever is finished besides: the stream is the same for any number of threads.
pub struct Rows {
    pub window: usize,
    /// Bits expected of the rows, and the limits of the picture.
    plan: Vec<f64>,
    least: f64,
    most: f64,
    /// Bits by unit of `size`.
    unit: f64,
    /// What the rows have come to, in units.
    size: Vec<AtomicU64>,
    /// QP relative to the plan.
    step: Vec<AtomicI32>,
}

impl Rows {
    pub fn step(&self, y: usize) -> i32 {
        self.step[y].load(Ordering::Relaxed)
    }

    pub fn add(&self, y: usize, units: u32) {
        self.size[y].fetch_add(units as u64, Ordering::Relaxed);
    }

    /// All units.
    pub fn units(&self) -> u64 {
        self.size.iter().map(|s| s.load(Ordering::Relaxed)).sum()
    }

    /// The QP step of the picture as a whole.
    pub fn mean_step(&self) -> f64 {
        let all: f64 = self.plan.iter().sum();
        self.plan.iter().enumerate().map(|(y, p)| p * self.step(y) as f64).sum::<f64>() / all.max(1.0)
    }

    /// Choose the QP of row `y`, before its first macroblock.
    pub fn start(&self, y: usize) {
        if y < self.window {
            return;
        }
        let scale = |step: f64| fmath::exp2(-step * ROW_SLOPE / 6.0);
        let known = y - self.window + 1;
        let at = |r: usize| self.plan[r] * scale(self.step(r) as f64);
        let done = self.size[..known].iter().map(|s| s.load(Ordering::Relaxed)).sum::<u64>() as f64 * self.unit;
        let planned: f64 = (0..known).map(at).sum();
        let all: f64 = self.plan.iter().sum();
        // What the first rows say about the rest: more, the more of them there are.
        let trust = 0.08 * all;
        let ratio = (done + trust) / (planned + trust);
        let fixed = done + ratio * (known..y).map(at).sum::<f64>();
        let rest = ratio * self.plan[y..].iter().sum::<f64>();
        let step_for = |bits: f64| 6.0 / ROW_SLOPE * fmath::log2(rest / (bits - fixed).max(rest * 0.03));
        let (hi, lo) = (step_for(self.least).floor(), step_for(self.most).ceil());
        let last = self.step(y - 1);
        let step = (0.0f64.min(hi).max(lo) as i32).clamp(last - 2, last + 2).clamp(-8, 25);
        self.step[y].store(step, Ordering::Relaxed);
    }
}

/// A picture the look-ahead already knows: its type and look-ahead cost.
#[derive(Clone, Copy, Debug)]
pub struct Planned {
    pub slice_type: u8,
    pub cost: u64,
}

pub struct RateCtl {
    mode: RateControl,
    fps: f64,
    mbs: f64,
    qcomp: f64,
    crf_offset: f64,
    cplx_floor: f64,
    /// Added to the look-ahead cost of a picture to predict its size: headers and skips.
    still_cost: f64,
    ip: f64,
    pb: f64,
    mbtree: bool,
    qmin: f64,
    qmax: f64,
    cplx_sum: f64,
    cplx_count: f64,
    last_rceq: f64,
    /// Pictures to come, in coding order (the current one is not among them).
    plan: VecDeque<Planned>,
    /// Pictures from the end of the plan to the next key picture.
    to_key: usize,
    keyint: usize,
    // ---- average bitrate
    bitrate: f64,
    cplxr_sum: f64,
    wanted_window: f64,
    window_decay: f64,
    /// The bitrate is the rate at which the buffer fills.
    constant: bool,
    total_bits: f64,
    wanted_bits: f64,
    started: bool,
    passes: Option<SecondPass>,
    // ---- VBV
    pub vbv: bool,
    buf_size: f64,
    filler: bool,
    max_rate: f64,
    pub fill: f64,
    /// Bitrate, largest rate and buffer of the options.
    full: [f64; 3],
    pred: [f64; 3],
    /// Bits by unit of [`Rows`], per picture type.
    unit: [f64; 3],
    /// Look-ahead cost of the last picture of each type.
    last_cost: [u64; 3],
    /// QP (before picture type offsets) of the last P picture.
    last_qp: f64,
}

impl RateCtl {
    pub fn new(p: &Params, first_pass: Option<FirstPass>) -> RateCtl {
        let fps = p.fps.as_f64().max(1.0);
        let bitrate = match p.rc {
            RateControl::Abr(b) => b as f64,
            _ => 0.0,
        };
        let vbv = p.vbv_bufsize > 0 && p.vbv_maxrate > 0 && !matches!(p.rc, RateControl::Cqp(_));
        // A constant rate must answer to its buffer, not to the whole past.
        let window_decay = if vbv && bitrate * 1.2 > p.vbv_maxrate as f64 {
            1.0 - 1.0 / ((2.0 * p.vbv_bufsize as f64 / bitrate).max(2.0) * fps)
        } else {
            1.0
        };
        RateCtl {
            mode: p.rc,
            fps,
            still_cost: 8.0 * (p.mb_w * p.mb_h) as f64,
            mbs: (p.mb_w * p.mb_h) as f64,
            qcomp: p.qcomp as f64,
            crf_offset: p.crf_offset,
            cplx_floor: if p.aq_strength > 0.0 { CPLX_FLOOR } else { 1.0 },
            ip: p.ip_factor as f64,
            pb: p.pb_factor as f64,
            mbtree: p.mbtree,
            qmin: p.qmin as f64,
            qmax: p.qmax as f64,
            cplx_sum: 0.0,
            cplx_count: 0.0,
            last_rceq: 1.0,
            plan: VecDeque::new(),
            to_key: usize::MAX,
            keyint: p.keyint,
            bitrate,
            cplxr_sum: 0.0,
            wanted_window: 0.0,
            window_decay,
            constant: vbv
                && first_pass.is_none()
                && matches!(p.rc, RateControl::Abr(_))
                && bitrate * 1.02 >= p.vbv_maxrate as f64,
            total_bits: 0.0,
            wanted_bits: 0.0,
            started: false,
            passes: first_pass.map(|f| SecondPass::new(f, p, bitrate / fps)),
            vbv,
            buf_size: p.vbv_bufsize as f64,
            filler: p.filler && vbv,
            max_rate: p.vbv_maxrate as f64,
            fill: p.vbv_bufsize as f64 * p.vbv_init.max(p.vbv_maxrate as f64 / fps / p.vbv_bufsize.max(1) as f64),
            full: [bitrate, p.vbv_maxrate as f64, p.vbv_bufsize as f64],
            pred: PRED_INIT,
            unit: [1.0; 3],
            last_cost: [0; 3],
            last_qp: 26.0,
        }
    }

    /// The rate that can be changed while it runs, 0 if there is none.
    pub fn full_rate(&self) -> u64 {
        match self.mode {
            _ if self.passes.is_some() || self.filler => 0,
            RateControl::Abr(_) => self.full[0] as u64,
            _ if self.vbv => self.full[1] as u64,
            _ => 0,
        }
    }

    /// Go on with this part of it.
    pub fn set_rate(&mut self, part: f64) {
        let [rate, most, buffer] = self.full.map(|v| v * part);
        if self.bitrate > 0.0 {
            // As if it had been so from the beginning: the next picture is coarser at once, and
            // nothing has to be made up for.
            let step = rate / self.bitrate;
            self.bitrate = rate;
            self.wanted_window *= step;
            self.total_bits = (self.total_bits - self.wanted_bits) * step;
            self.wanted_bits = 0.0;
        }
        if self.vbv {
            // (no smaller than one picture)
            let buffer = buffer.max(most / self.fps);
            self.fill *= buffer / self.buf_size;
            (self.max_rate, self.buf_size) = (most, buffer);
        }
    }

    /// Later pictures matter for the QP of this one.
    pub fn needs_plan(&self) -> bool {
        self.needs_bits() && self.passes.is_none() || self.vbv
    }

    /// The size of a picture matters for the QP of the next one.
    pub fn needs_bits(&self) -> bool {
        self.vbv || matches!(self.mode, RateControl::Abr(_))
    }

    /// Tell which pictures follow, beginning with the one that is coded next. `to_key`:
    /// how many more follow until the next key picture.
    pub fn set_plan(&mut self, plan: VecDeque<Planned>, to_key: usize) {
        (self.plan, self.to_key) = (plan, to_key);
    }

    fn type_offset(&self, slice_type: u8) -> f64 {
        match slice_type {
            SLICE_I => -6.0 * fmath::log2(self.ip),
            SLICE_B => 6.0 * fmath::log2(self.pb),
            _ => 0.0,
        }
    }

    /// QP of the next picture (before adaptive offsets and the buffer's say). `cost` is
    /// the look-ahead cost of the picture for its type.
    pub fn frame_qp(&mut self, slice_type: u8, cost: u64, display: i64) -> f64 {
        self.plan.pop_front();
        let known = cost;
        let cost = cost.max(1) as f64;
        // Pictures shown for a shorter time than at 25 per second may be coarser.
        let rate = 6.0 * (1.0 - self.qcomp) * fmath::log2(self.fps.clamp(10.0, 100.0) / 25.0);
        let mut qp = match self.mode {
            RateControl::Cqp(q) => {
                return (q as f64 + self.type_offset(slice_type).round()).clamp(self.qmin, self.qmax)
            }
            RateControl::Crf(crf) => {
                let crf = crf as f64 + rate + self.crf_offset;
                if self.mbtree || known == 0 {
                    crf
                } else if slice_type == SLICE_B {
                    self.last_qp
                } else {
                    let rceq = self.rceq(slice_type, cost);
                    qscale2qp(rceq * qp2qscale(crf) / fmath::pow(BASE_CPLX, 1.0 - self.qcomp))
                }
            }
            RateControl::Abr(_) => {
                if let Some(s) = &mut self.passes {
                    // The plan holds QPs with the type offsets already in.
                    return s.qp(display, slice_type).clamp(self.qmin, self.qmax);
                }
                if slice_type == SLICE_B {
                    self.last_qp
                } else {
                    let rceq = if self.mbtree { 1.0 } else { self.rceq(slice_type, cost) };
                    if !self.started {
                        self.started = true;
                        let per_frame = self.bitrate / self.fps;
                        let q0 = self.first_qscale(slice_type, cost);
                        // Worth a few pictures: soon corrected by what really happens.
                        let weight = 4.0;
                        self.wanted_window = per_frame * weight;
                        self.cplxr_sum = per_frame * weight * q0 / rceq;
                    }
                    let q = rceq * self.cplxr_sum / self.wanted_window;
                    // Half of what is over (or under) the target goes away within the
                    // buffer time.
                    let buffer = 2.0 * self.bitrate;
                    let overflow = (1.0 + (self.total_bits - self.wanted_bits) / buffer).clamp(0.5, 2.0);
                    qscale2qp((q * overflow).max(0.01))
                }
            }
        };
        if slice_type != SLICE_B {
            self.last_qp = qp;
        }
        qp += self.type_offset(slice_type);
        qp.clamp(self.qmin, self.qmax)
    }

    /// Quantiser scale at which the pictures the look-ahead knows meet the bitrate.
    fn first_qscale(&self, slice_type: u8, cost: f64) -> f64 {
        let weight =
            |t: u8, c: f64| self.pred[t as usize] * (c + self.still_cost) / fmath::exp2(self.type_offset(t) / 6.0);
        let first = weight(slice_type, cost);
        let per_frame = self.bitrate / self.fps;
        if self.plan.len() < 4 {
            // Nothing known: inter costs are typically a third of the intra cost.
            return (PRED_INIT[0] * cost * 0.35 / per_frame).max(0.1);
        }
        // The first picture is spread over the two seconds it takes to pay it back.
        let rest: f64 = self.plan.iter().map(|f| weight(f.slice_type, f.cost as f64)).sum();
        let mean = rest / self.plan.len() as f64 + first / (2.0 * self.fps);
        (mean / per_frame).max(0.1)
    }

    /// The lowest QP not below `qp` with which this and the coming pictures are
    /// predicted to stay within the buffer.
    pub fn limit(&self, slice_type: u8, cost: u64, qp: f64) -> f64 {
        if !self.vbv {
            return qp;
        }
        let fits = |qp: f64| self.simulate(slice_type, cost.max(1), qp).0;
        if fits(qp) {
            let (mut lo, mut hi) = ((qp - 8.0).max(self.qmin.max(8.0)), qp);
            // At a constant bitrate what does not fit into the full buffer is lost: spend it.
            if !self.constant
                || slice_type == SLICE_B
                || lo >= hi
                || self.simulate(slice_type, cost.max(1), qp).1 <= 0.0
            {
                return qp;
            }
            for _ in 0..7 {
                let mid = (lo + hi) / 2.0;
                let (ok, lost) = self.simulate(slice_type, cost.max(1), mid);
                if ok && lost > 0.0 {
                    hi = mid;
                } else {
                    lo = mid;
                }
            }
            return hi;
        }
        let (mut lo, mut hi) = (qp, self.qmax.max(qp));
        for _ in 0..8 {
            let mid = (lo + hi) / 2.0;
            if fits(mid) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        hi.min(self.qmax)
    }

    /// Run the buffer over the known pictures, and on with pictures like the last ones
    /// until a buffer's worth of time has passed. Returns whether the buffer holds, and
    /// the bits that come in while it is full.
    fn simulate(&self, slice_type: u8, cost: u64, qp: f64) -> (bool, f64) {
        let per = self.max_rate / self.fps;
        let base = qp - self.type_offset(slice_type);
        let size = |t: u8, c: u64| {
            self.pred[t as usize] * (c as f64 + self.still_cost)
                / qp2qscale((base + self.type_offset(t)).max(self.qmin))
        };
        // What a wrong prediction may take without harm.
        let floor = 0.1 * self.buf_size;
        let mut fill = self.fill - 1.1 * size(slice_type, cost);
        if fill < floor {
            return (false, 0.0);
        }
        let horizon = ((self.buf_size / per) as usize).clamp(self.plan.len().max(1), self.plan.len().max(250));
        let last_p = self.last_cost[SLICE_P as usize];
        // After a key picture or a change of scene the next ones have something to go by.
        let p_cost = if slice_type != SLICE_P || cost > 3 * last_p { last_p.max(cost / 3) } else { cost };
        let i_cost = if slice_type == SLICE_I { cost } else { self.last_cost[SLICE_I as usize].max(p_cost) };
        // Beyond the plan pictures cost what the known ones cost on average.
        let inter = self.plan.iter().filter(|f| f.slice_type != SLICE_I);
        let (mut sum, mut n) = (0.0, 0usize);
        for f in inter {
            sum += size(f.slice_type, f.cost.max(1));
            n += 1;
        }
        let usual = if n >= 4 { sum / n as f64 } else { size(SLICE_P, p_cost) };
        let mut to_key = self.to_key;
        for k in 0..horizon {
            fill += per;
            if fill > self.buf_size {
                // Full again: what comes after does not depend on this picture any more.
                return (true, fill - self.buf_size);
            }
            fill -= match self.plan.get(k) {
                Some(f) => size(f.slice_type, f.cost.max(1)),
                None if to_key == 0 => {
                    to_key = self.keyint;
                    size(SLICE_I, i_cost)
                }
                None => {
                    to_key -= 1;
                    usual
                }
            };
            if fill < floor {
                return (false, 0.0);
            }
        }
        // Some room for what the look-ahead cannot see.
        (fill >= (0.3 * self.buf_size).min(0.8 * self.fill), 0.0)
    }

    /// The next picture starts a scene whose pictures will cost about `cost`.
    pub fn start_scene(&mut self, cost: u64) {
        self.cplx_sum = cost as f64 / self.mbs;
        self.cplx_count = 1.0;
    }

    /// The complexity term of the quantizer. The average is slow: the level follows the
    /// scene, but the pictures of a scene get much the same quantizer (measured: best).
    fn rceq(&mut self, slice_type: u8, cost: f64) -> f64 {
        // Intra costs are on a different scale than inter costs: an I picture keeps
        // the running complexity.
        if slice_type != SLICE_I {
            self.cplx_sum = self.cplx_sum * 0.95 + cost / self.mbs;
            self.cplx_count = self.cplx_count * 0.95 + 1.0;
        }
        self.last_rceq = fmath::pow(self.cplx_sum / self.cplx_count + self.cplx_floor, 1.0 - self.qcomp);
        self.last_rceq
    }

    /// Bits that must be added to a picture of `bits` so that the buffer does not run over
    /// before the next one is taken out.
    pub fn filler(&self, bits: u64) -> u64 {
        if !self.filler {
            return 0;
        }
        (self.fill - bits as f64 + self.max_rate / self.fps - self.buf_size).max(0.0).ceil() as u64
    }

    /// Initial removal delay and offset of a buffering period that starts with the next
    /// picture, in units of a 90 kHz clock.
    pub fn delays(&self) -> [u32; 2] {
        let all = 90000.0 * self.buf_size / self.max_rate;
        let now = (90000.0 * self.fill / self.max_rate).floor().max(1.0);
        [now as u32, (all.floor() - now).max(0.0) as u32]
    }

    /// Watch the size of a picture while it is coded, if a wrong guess would matter. `costs`
    /// are the look-ahead costs of its rows.
    pub fn rows(&self, slice_type: u8, costs: &[u64], qp: f64) -> Option<Rows> {
        if !self.vbv || costs.len() < 6 {
            return None;
        }
        let still = self.still_cost / costs.len() as f64;
        let k = self.pred[slice_type as usize] / qp2qscale(qp);
        let plan: Vec<f64> = costs.iter().map(|&c| k * (c as f64 + still)).collect();
        let size: f64 = plan.iter().sum();
        let per = self.max_rate / self.fps;
        let over = if self.buf_size < self.max_rate / 4.0 { OVER_SHORT } else { OVER };
        let most = (ROOM * self.fill).max(1.0).min((over * size).max(per).max(0.35 * self.fill));
        let least = if self.constant { (self.fill + per - self.buf_size).min(0.98 * most) } else { 0.0 };
        if size < 0.2 * self.fill && size > 1.5 * least {
            return None;
        }
        Some(Rows {
            window: (costs.len() / 6).clamp(3, 12),
            least,
            most,
            unit: self.unit[slice_type as usize],
            size: plan.iter().map(|_| AtomicU64::new(0)).collect(),
            step: plan.iter().map(|_| AtomicI32::new(0)).collect(),
            plan,
        })
    }

    /// A watched picture came to `bits`.
    pub fn learn_unit(&mut self, slice_type: u8, units: u64, bits: u64) {
        let u = &mut self.unit[slice_type as usize];
        *u = 0.5 * *u + 0.5 * bits as f64 / units.max(1) as f64;
    }

    /// Would a picture of `bits` underflow the buffer?
    pub fn overflows(&self, bits: u64) -> bool {
        self.vbv && bits as f64 > self.fill
    }

    /// QP increase for another attempt at a picture that came out at `bits`.
    pub fn retry_step(&self, bits: u64) -> f64 {
        (6.0 * fmath::log2(bits as f64 / (self.fill * 0.9).max(1.0))).ceil().max(1.0)
    }

    /// Account for a coded picture and the filler data after it: `base` is the QP it was
    /// given, before the adaptive offsets.
    pub fn update(&mut self, slice_type: u8, bits: u64, filler: u64, base: f64, cost: u64, display: i64) {
        let bits = bits as f64;
        let q = qp2qscale(base);
        if cost > 0 {
            let k = bits * q / (cost as f64 + self.still_cost);
            let p = &mut self.pred[slice_type as usize];
            // A picture of skipped macroblocks says little about the next one: no big steps.
            *p = *p * 0.5 + k.clamp(*p / LEARN, *p * LEARN) * 0.5;
            self.last_cost[slice_type as usize] = cost;
        }
        if let Some(s) = &mut self.passes {
            s.coded(display, bits);
        } else if let RateControl::Abr(_) = self.mode {
            let norm = bits * q / fmath::exp2(self.type_offset(slice_type) / 6.0) / self.last_rceq;
            // An I picture is far more expensive than the pictures it stands for.
            let w = if slice_type == SLICE_I && self.keyint > 1 { 0.25 } else { 1.0 };
            self.cplxr_sum = self.cplxr_sum * self.window_decay + norm * w;
            self.wanted_window = self.wanted_window * self.window_decay + self.bitrate / self.fps * w;
            self.total_bits += bits + filler as f64;
            self.wanted_bits += self.bitrate / self.fps;
        }
        if self.vbv {
            // Below zero: the picture is late, and those after it have to make up for that.
            self.fill -= bits + filler as f64;
            self.fill = (self.fill + self.max_rate / self.fps).min(self.buf_size);
        }
    }
}

// ----------------------------------------------------------------------------------
// Two passes
// ----------------------------------------------------------------------------------

const STATS_MAGIC: &str = "#libfffh264 first pass 1";

/// What the first pass found out about a picture.
#[derive(Clone, Copy, Debug)]
struct PassFrame {
    display: i64,
    slice_type: u8,
    bits: f64,
    /// QP before the adaptive offsets.
    qp: f64,
}

/// The statistics of a first pass.
#[derive(Clone, Debug, Default)]
pub struct FirstPass(Vec<PassFrame>);

impl FirstPass {
    pub fn header(p: &Params) -> String {
        format!("{STATS_MAGIC} {}x{} {}/{}\n", p.width, p.height, p.fps.num, p.fps.den)
    }

    pub fn line(slice_type: u8, bits: u64, qp: f64, display: i64) -> String {
        format!("{display} {} {bits} {qp:.3}\n", ["P", "B", "I"][slice_type as usize])
    }

    pub fn parse(text: &str, p: &Params) -> Result<FirstPass> {
        let mut lines = text.lines();
        let head = lines.next().unwrap_or("");
        if !head.starts_with(STATS_MAGIC) {
            return Err(Error::invalid(
                "libfffh264: the statistics file was not written by a first pass of libfffh264",
            ));
        }
        if head != FirstPass::header(p).trim_end() {
            return Err(Error::invalid(format!(
                "libfffh264: the first pass was made for another size or frame rate ({})",
                head[STATS_MAGIC.len()..].trim()
            )));
        }
        let mut v = Vec::new();
        for l in lines.filter(|l| !l.is_empty()) {
            let mut w = l.split(' ');
            let mut parse = || -> Option<PassFrame> {
                Some(PassFrame {
                    display: w.next()?.parse().ok()?,
                    slice_type: match w.next()? {
                        "P" => SLICE_P,
                        "B" => SLICE_B,
                        "I" => SLICE_I,
                        _ => return None,
                    },
                    bits: w.next()?.parse::<f64>().ok().filter(|b| *b > 0.0)?,
                    qp: w.next()?.parse::<f64>().ok().filter(|q| q.is_finite())?,
                })
            };
            v.push(parse().ok_or_else(|| Error::invalid(format!("libfffh264: bad line in the statistics file: {l}")))?);
        }
        if v.is_empty() {
            return Err(Error::invalid("libfffh264: the statistics file of the first pass is empty"));
        }
        Ok(FirstPass(v))
    }
}

/// The second pass: every picture has its share of the bits, and what earlier pictures
/// used more or less than planned moves the QP of the later ones.
struct SecondPass {
    /// By display index: planned bits at `qp0` and the picture's QP relative to it.
    frames: HashMap<i64, (f64, f64)>,
    qp0: f64,
    /// Planned bits of the pictures still to come.
    left: f64,
    target_left: f64,
    total: f64,
    /// Correction of the last picture (it moves slowly).
    shift: f64,
}

impl SecondPass {
    fn new(first: FirstPass, p: &Params, per_frame: f64) -> SecondPass {
        let ip = -6.0 * fmath::log2(p.ip_factor as f64);
        let pb = 6.0 * fmath::log2(p.pb_factor as f64);
        let mut v = first.0;
        v.sort_by_key(|f| f.display);
        // Complexity of a picture: its bits at a fixed quantiser, averaged over its
        // neighbours in time (pictures of a type vary, the scene does not).
        let cplx: Vec<f64> = v.iter().map(|f| f.bits * fmath::exp2(f.qp / 6.0 * PASS_SLOPE)).collect();
        let radius = p.fps.as_f64().clamp(5.0, 60.0) as usize;
        let mut sums = vec![0.0; v.len() + 1];
        for (i, c) in cplx.iter().enumerate() {
            sums[i + 1] = sums[i] + c;
        }
        let mean = sums[v.len()] / v.len() as f64;
        let mut frames = HashMap::new();
        let mut left = 0.0;
        for (i, f) in v.iter().enumerate() {
            let (a, b) = (i.saturating_sub(radius), (i + radius + 1).min(v.len()));
            // The macroblock tree already favours what stays on screen.
            let near = (sums[b] - sums[a]) / (b - a) as f64;
            let curve = if p.mbtree { 0.0 } else { 6.0 * (1.0 - p.qcomp as f64) * fmath::log2(near / mean) };
            let rel = curve
                + match f.slice_type {
                    SLICE_I => ip,
                    SLICE_B => pb,
                    _ => 0.0,
                };
            let bits = cplx[i] * fmath::exp2(-rel / 6.0 * PASS_SLOPE);
            left += bits;
            frames.insert(f.display, (bits, rel));
        }
        let total = per_frame * v.len() as f64;
        SecondPass { frames, qp0: 0.0, left, target_left: total, total, shift: f64::NAN }
    }

    /// QP of picture `display`, with its type offset.
    fn qp(&mut self, display: i64, slice_type: u8) -> f64 {
        let want = self.qp0
            + 6.0 / PASS_SLOPE * fmath::log2(self.left.max(1.0) / self.target_left.max(self.total * 1e-3).max(1.0));
        // Near the end single pictures weigh a lot: no jumps.
        let step = if self.shift.is_nan() { f64::INFINITY } else { 0.5 };
        self.shift = if self.shift.is_nan() { want } else { want.clamp(self.shift - step, self.shift + step) };
        match self.frames.get(&display) {
            Some(f) => self.shift + f.1,
            // A picture the first pass did not see.
            None => self.shift + if slice_type == SLICE_B { 2.0 } else { 0.0 },
        }
    }

    fn coded(&mut self, display: i64, bits: f64) {
        if let Some(f) = self.frames.get(&display) {
            self.left -= f.0;
        }
        self.target_left -= bits;
    }
}
