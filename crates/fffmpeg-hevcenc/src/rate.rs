//! Rate control: a constant quantiser or quality, a mean bitrate, the buffer of a decoder, and a second
//! pass with the statistics of a first.
//!
//! Pictures are decided before the sizes of all earlier ones are known. Those still under way count with
//! the sizes that are expected of them: how many that are is fixed, so that a stream does not depend on
//! the number of threads.
use crate::config::{Params, Rate};
use crate::fmath::{exp2, log2, pow};
use crate::gop::{Expected, STILL};
use crate::plan::{Done, Kind, Rows};
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

pub fn scale_of(qp: f64) -> f64 {
    0.85 * exp2((qp - 12.0) / 6.0)
}
pub fn qp_of(scale: f64) -> f64 {
    12.0 + 6.0 * log2(scale / 0.85)
}

/// Look-ahead cost of a block at which CRF is the QP, and what even a still picture has.
const BASE_COST: f64 = 300.0;
const COST_FLOOR: f64 = 100.0;
/// First guess of `bits * scale / cost`: intra pictures, anchors, and the layers of B pictures.
const GUESS: [f64; 6] = [1.8, 0.9, 0.7, 0.55, 0.45, 0.4];
/// The largest step of this guess, as a factor.
const LEARN: f64 = 1.7;
/// How bits follow the scale when a second pass moves a QP, and within a picture.
const PASS_SLOPE: f64 = 1.15;
const ROW_SLOPE: f64 = 1.1;
/// The part of the buffer a picture may take, and how much larger than planned it may become if it fits.
/// A buffer of less than a quarter of a second is full again soon enough.
const ROOM: f64 = 0.94;
const OVER: f64 = 1.15;
const OVER_SHORT: f64 = 1.5;
/// Rows of tree blocks from which on a picture is watched while it is coded.
const LEAST_ROWS: usize = 4;

fn class(kind: Kind, layer: u8) -> usize {
    if kind.intra() {
        0
    } else {
        1 + (layer as usize).min(4)
    }
}

/// A picture that is decided and not finished.
#[derive(Clone, Copy, Debug)]
struct Flying {
    coding: u64,
    display: i64,
    class: usize,
    cost: u64,
    /// Before the adaptive offsets, with that of its class.
    qp: f64,
    /// Bits that are expected of it.
    bits: f64,
    /// The complexity it was given its QP by.
    complexity: f64,
}

pub struct Control {
    p: Arc<Params>,
    blocks: f64,
    still: f64,
    flying: VecDeque<Flying>,
    guess: [f64; 6],
    last_cost: [u64; 6],
    /// Of the last anchor, without offsets.
    last_qp: f64,
    complexity: f64,
    costs: f64,
    count: f64,
    /// Of the next picture, see [`Est::noise`](crate::look::Est::noise).
    pub noise: f32,
    // mean bitrate
    bitrate: f64,
    started: bool,
    made: f64,
    wanted: f64,
    decay: f64,
    spent: f64,
    planned: f64,
    /// The bitrate is the rate at which the buffer fills.
    constant: bool,
    passes: Option<Second>,
    // buffer
    fill: f64,
}

/// What the offsets of layers are multiplied by in noise: it is coded anew in every picture, and a good
/// reference saves little.
pub fn closer(noise: f32) -> f32 {
    1.0 - 0.5 * noise
}

impl Control {
    pub fn new(p: Arc<Params>, first: Option<&First>) -> Control {
        let bitrate = match p.rate {
            Rate::Average(b) => b,
            _ => 0.0,
        };
        let blocks = (p.width.div_ceil(16) * p.height.div_ceil(16)) as f64;
        let mut decay = 1.0;
        let (mut fill, mut constant) = (0.0, false);
        if let Some(b) = p.buffer {
            // a constant rate must answer to its buffer, not to all that has been
            if bitrate * 1.2 > b.rate {
                decay = 1.0 - 1.0 / ((2.0 * b.size / bitrate).max(2.0) * p.fps);
            }
            fill = b.size * b.start.max((b.rate / p.fps / b.size).min(1.0));
            constant = first.is_none() && bitrate * 1.02 >= b.rate;
        }
        Control {
            blocks,
            still: STILL * blocks,
            flying: VecDeque::new(),
            guess: GUESS,
            last_cost: [0; 6],
            last_qp: 26.0,
            noise: 0.0,
            complexity: 1.0,
            costs: 0.0,
            count: 0.0,
            bitrate,
            started: false,
            made: 0.0,
            wanted: 0.0,
            decay,
            spent: 0.0,
            planned: 0.0,
            constant,
            passes: first.map(|f| Second::new(f, &p, bitrate / p.fps)),
            fill,
            p,
        }
    }

    /// The sizes of earlier pictures matter.
    pub fn needs_sizes(&self) -> bool {
        matches!(self.p.rate, Rate::Average(_)) || self.buffered()
    }

    fn buffered(&self) -> bool {
        self.p.buffer.is_some() && !matches!(self.p.rate, Rate::Qp(_))
    }

    fn offset(&self, class: usize) -> f64 {
        match class {
            0 => self.p.intra_qp as f64,
            1 => 0.0,
            c => (self.p.layer_qp[c - 2] * closer(self.noise)) as f64,
        }
    }

    /// Bits that a picture should have at a QP with the offset of its class in it.
    fn size(&self, class: usize, cost: u64, qp: f64) -> f64 {
        self.guess[class] * (cost as f64 + self.still) / scale_of(qp)
    }

    /// The next picture starts a scene whose pictures will cost about `cost`.
    pub fn start_scene(&mut self, cost: u64) {
        (self.costs, self.count) = (cost as f64 / self.blocks, 1.0);
    }

    /// The QP of the next picture, with the offset of its kind and layer. `ahead`: see
    /// [`Placed::ahead`](crate::gop::Placed::ahead).
    pub fn decide(
        &mut self,
        (coding, display): (u64, i64),
        kind: Kind,
        layer: u8,
        cost: u64,
        ahead: Option<&(Vec<Expected>, usize)>,
    ) -> f64 {
        let class = class(kind, layer);
        let known = ahead.map_or(&[][..], |a| &a.0[..]);
        // Pictures shown for a shorter time than at 25 per second may be coarser.
        let time = 6.0 * (1.0 - self.p.qcomp as f64) * log2(self.p.fps.clamp(10.0, 100.0) / 25.0);
        let base = match self.p.rate {
            Rate::Qp(q) => q as f64,
            Rate::Crf(crf) => {
                let (usual, noisy) = (self.p.crf_offset, self.p.noise_offset);
                let crf = crf as f64 + time + (usual + (noisy - usual) * self.noise) as f64;
                if self.p.tree {
                    crf
                } else if class > 1 {
                    self.last_qp
                } else {
                    let c = self.complexity(class, cost);
                    qp_of(c * scale_of(crf) / pow(BASE_COST, 1.0 - self.p.qcomp as f64))
                }
            }
            Rate::Average(_) if self.passes.is_some() => {
                let flying: f64 = self.flying.iter().map(|f| f.bits).sum();
                let offset = self.offset(class);
                let s = self.passes.as_mut().unwrap();
                s.qp(display, offset, &self.flying, flying) - offset
            }
            Rate::Average(_) if class > 1 => self.last_qp,
            Rate::Average(_) => {
                let c = if self.p.tree { 1.0 } else { self.complexity(class, cost) };
                self.complexity = c;
                if !self.started {
                    self.started = true;
                    // worth a few pictures: soon corrected by what really happens
                    self.wanted = 4.0 * self.bitrate / self.p.fps;
                    self.made = self.wanted * self.first_scale(class, cost, known) / c;
                }
                let flying: f64 = self.flying.iter().map(|f| f.bits).sum();
                let planned = self.planned + self.flying.len() as f64 * self.bitrate / self.p.fps;
                // Half of what is over (or under) goes away within the time of the buffer.
                let over = (1.0 + (self.spent + flying - planned) / (2.0 * self.bitrate)).clamp(0.5, 2.0);
                qp_of((c * self.made / self.wanted * over).max(0.01))
            }
        };
        if class <= 1 {
            self.last_qp = base;
        }
        let (least, most) = (self.p.qmin as f64, self.p.qmax as f64);
        let mut qp = (base + self.offset(class)).clamp(least, most);
        if self.buffered() {
            qp = self.limit(class, cost, qp, known, ahead.map_or(usize::MAX, |a| a.1)).clamp(least, most);
        }
        let bits = self.size(class, cost, qp);
        self.flying.push_back(Flying { coding, display, class, cost, qp, bits, complexity: self.complexity });
        qp
    }

    /// The term of complexity in the scale. The mean is slow: the level follows the scene, but its pictures
    /// get much the same quantiser.
    fn complexity(&mut self, class: usize, cost: u64) -> f64 {
        // (intra costs are on another scale)
        if class > 0 {
            self.costs = self.costs * 0.95 + cost as f64 / self.blocks;
            self.count = self.count * 0.95 + 1.0;
        }
        let floor = if self.p.aq { COST_FLOOR } else { 1.0 };
        pow(self.costs / self.count.max(1e-9) + floor, 1.0 - self.p.qcomp as f64)
    }

    /// The scale at which the pictures that are known meet the bitrate.
    fn first_scale(&self, class0: usize, cost: u64, known: &[Expected]) -> f64 {
        let weight = |c: usize, cost: u64| self.guess[c] * (cost as f64 + self.still) / exp2(self.offset(c) / 6.0);
        let each = self.bitrate / self.p.fps;
        if known.len() < 4 {
            // (inter costs are typically a third of the intra cost)
            return (self.guess[1] * (0.35 * cost as f64 + self.still) / each).max(0.1);
        }
        // The first picture is spread over the two seconds it takes to pay it back.
        let rest: f64 = known.iter().map(|e| weight(class(e.kind, e.layer), e.cost)).sum();
        ((rest / known.len() as f64 + weight(class0, cost) / (2.0 * self.p.fps)) / each).max(0.1)
    }

    /// What is in the buffer when the pictures under way are out.
    fn fill_now(&self) -> f64 {
        let b = self.p.buffer.expect("a buffer");
        self.flying.iter().fold(self.fill, |fill, f| (fill - f.bits + b.rate / self.p.fps).min(b.size))
    }

    /// The least QP from `qp` on with which this and the coming pictures should stay within the buffer.
    fn limit(&self, class: usize, cost: u64, qp: f64, known: &[Expected], to_key: usize) -> f64 {
        let run = |qp: f64| self.simulate(class, cost, qp, known, to_key);
        let (ok, lost) = run(qp);
        // At a constant rate what does not fit into the full buffer is lost: spend it.
        let finer = ok && self.constant && class <= 1 && lost > 0.0;
        if ok && !finer {
            return qp;
        }
        let (mut lo, mut hi) = match finer {
            true => ((qp - 8.0).max(self.p.qmin as f64).max(8.0).min(qp), qp),
            false => (qp, (self.p.qmax as f64).max(qp)),
        };
        for _ in 0..8 {
            let mid = (lo + hi) / 2.0;
            let (ok, lost) = run(mid);
            if ok && (!finer || lost > 0.0) {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        hi
    }

    /// Runs the buffer over the known pictures, and on with such as the last ones until its time has
    /// passed. Does it hold, and what comes in while it is full?
    fn simulate(&self, class0: usize, cost: u64, qp: f64, known: &[Expected], mut to_key: usize) -> (bool, f64) {
        let b = self.p.buffer.expect("a buffer");
        let each = b.rate / self.p.fps;
        let base = qp - self.offset(class0);
        let size = |c: usize, cost: u64| self.size(c, cost.max(1), (base + self.offset(c)).max(self.p.qmin as f64));
        // (what a wrong guess may take without harm)
        let floor = 0.1 * b.size;
        let start = self.fill_now();
        // (a picture of few rows cannot be held back while it is coded)
        let margin = if self.p.height.div_ceil(self.p.ctb) < LEAST_ROWS { 1.6 } else { 1.1 };
        let mut fill = start - margin * size(class0, cost);
        if fill < floor {
            return (false, 0.0);
        }
        let time = ((b.size / each) as usize).clamp(known.len().max(1), known.len().max(250));
        // after a key picture the next ones have something to go by
        let last = self.last_cost[1];
        let anchor = if class0 != 1 || cost > 3 * last { last.max(cost / 3) } else { cost };
        let intra = if class0 == 0 { cost } else { self.last_cost[0].max(anchor) };
        // beyond what is known pictures cost what the known ones do in the mean
        let inter = known.iter().filter(|e| !e.kind.intra());
        let (sum, n) = inter.fold((0.0, 0), |(s, n), e| (s + size(class(e.kind, e.layer), e.cost), n + 1));
        let usual = if n >= 4 { sum / n as f64 } else { size(1, anchor) };
        for k in 0..time {
            fill += each;
            if fill > b.size {
                // full again: what comes after does not depend on this picture any more
                return (true, fill - b.size);
            }
            fill -= match known.get(k) {
                Some(e) => size(class(e.kind, e.layer), e.cost),
                None if to_key == 0 => {
                    to_key = self.p.keyint;
                    size(0, intra)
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
        // (some room for what cannot be seen)
        (fill >= (0.3 * b.size).min(0.8 * start), 0.0)
    }

    /// Watch the picture decided last while it is coded, if a wrong guess would matter: `costs` are those
    /// of its rows of tree blocks.
    pub fn rows(&self, costs: &[u64]) -> Option<Rows> {
        let b = self.p.buffer.filter(|_| self.buffered() && costs.len() >= LEAST_ROWS)?;
        let last = self.flying.back()?;
        let all: u64 = costs.iter().sum();
        let part = |c: u64| (c as f64 + self.still / costs.len() as f64) / (all as f64 + self.still);
        let expect: Vec<f64> = costs.iter().map(|c| last.bits * part(*c)).collect();
        let each = b.rate / self.p.fps;
        // (before it is taken out)
        let fill = self.flying.iter().rev().skip(1).rev();
        let fill = fill.fold(self.fill, |v, f| (v - f.bits + each).min(b.size));
        let over = if b.size < b.rate / 4.0 { OVER_SHORT } else { OVER };
        let most = (ROOM * fill).max(1.0).min((over * last.bits).max(each).max(0.35 * fill));
        let least = if self.constant { (fill + each - b.size).min(0.98 * most).max(0.0) } else { 0.0 };
        // (where a picture much larger than expected would be late, rows go by those just above them, though
        // fewer can be coded at a time then)
        let tight = fill - 2.5 * last.bits < 0.1 * b.size;
        let lag = if tight { (costs.len() / 12).clamp(1, 2) } else { (costs.len() / 6).clamp(2, 4) };
        Some(Rows { lag, expect, least, most })
    }

    /// Bits that must be added to a picture of `bits` so that the buffer does not run over.
    pub fn filler(&self, bits: f64) -> f64 {
        match self.p.buffer {
            Some(b) if self.p.filler => (self.fill - bits + b.rate / self.p.fps - b.size).max(0.0).ceil(),
            _ => 0.0,
        }
    }

    /// A picture is finished. To be called in coding order.
    pub fn learn(&mut self, d: &Done) {
        let Some(f) = self.flying.pop_front() else { return };
        debug_assert_eq!(f.coding, d.coding);
        let bits = d.bits as f64;
        let scale = scale_of(f.qp);
        if f.cost > 0 {
            let k = bits * scale / (f.cost as f64 + self.still);
            let g = &mut self.guess[f.class];
            // (a picture of skipped blocks says little about the next one: no big steps)
            let was = *g;
            *g = *g * 0.5 + k.clamp(*g / LEARN, *g * LEARN) * 0.5;
            // (what the first picture of a class shows holds for the classes that have had none: at the start
            // of a stream a wrong guess for each in turn would empty a small buffer)
            let more = (k / was).clamp(1.0, LEARN);
            if f.class > 0 && self.last_cost[f.class] == 0 && self.p.buffer.is_some() {
                self.guess[f.class] = was * more.max(self.guess[f.class] / was);
                for c in f.class + 1..self.guess.len() {
                    if self.last_cost[c] == 0 {
                        self.guess[c] *= more;
                    }
                }
            }
            self.last_cost[f.class] = f.cost;
        }
        let all = bits + self.filler(bits);
        if let Some(s) = &mut self.passes {
            s.coded(f.display, bits);
        } else if self.bitrate > 0.0 {
            let each = self.bitrate / self.p.fps;
            // an intra picture costs far more than the pictures it stands for
            let w = if f.class == 0 && self.p.keyint > 1 { 0.25 } else { 1.0 };
            self.made = self.made * self.decay + w * bits * scale / exp2(self.offset(f.class) / 6.0) / f.complexity;
            self.wanted = self.wanted * self.decay + w * each;
            self.spent += all;
            self.planned += each;
        }
        if let Some(b) = self.p.buffer {
            // (below zero: the picture is late, and those after it have to make up for that)
            self.fill = (self.fill - all + b.rate / self.p.fps).min(b.size);
        }
    }

    /// Time until the first picture of a buffering period is taken out, and what is missing to a full
    /// buffer, in units of 90 kHz.
    pub fn delays(&self) -> [u32; 2] {
        let Some(b) = self.p.buffer else { return [0; 2] };
        let all = 90000.0 * b.size / b.rate;
        let now = (90000.0 * self.fill_now() / b.rate).floor().max(1.0);
        [now as u32, (all.floor() - now).max(0.0) as u32]
    }
}

/// Keeps a picture within [`Rows`] while its rows are coded.
pub struct Watch {
    rows: Arc<Rows>,
    /// Bits and QP step of the rows so far.
    bits: Vec<f64>,
    step: Vec<i32>,
}

impl Watch {
    pub fn new(rows: Arc<Rows>) -> Watch {
        Watch { bits: Vec::new(), step: Vec::new(), rows }
    }

    /// Row `bits.len()` has come to this size.
    pub fn coded(&mut self, bits: f64) {
        self.bits.push(bits);
    }

    /// What to add to the QP of the next row: it goes by rows that are at least `lag` above it, whatever
    /// else is finished, so that the stream does not depend on the number of threads.
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self) -> i32 {
        let y = self.step.len();
        let r = &self.rows;
        let step = if y < r.lag {
            0
        } else {
            let at = |i: usize| r.expect[i] * exp2(-self.step[i] as f64 * ROW_SLOPE / 6.0);
            let known = y - r.lag + 1;
            let done: f64 = self.bits[..known].iter().sum();
            let planned: f64 = (0..known).map(at).sum();
            let all: f64 = r.expect.iter().sum();
            // the more rows there are, the more they say about the rest
            let trust = 0.08 * all;
            let ratio = (done + trust) / (planned + trust);
            let fixed = done + ratio * (known..y).map(at).sum::<f64>();
            let rest = (ratio * r.expect[y..].iter().sum::<f64>()).max(1.0);
            let step_for = |bits: f64| 6.0 / ROW_SLOPE * log2(rest / (bits - fixed).max(rest * 0.03));
            let (hi, lo) = (step_for(r.least).floor(), step_for(r.most).ceil());
            let last = self.step[y - 1];
            (0.0f64.min(hi).max(lo) as i32).clamp(last - 2, last + 12).clamp(-8, 25)
        };
        self.step.push(step);
        step
    }
}

// ---- two passes

const MAGIC: &str = "#libfffh265 first pass 1";

/// What a first pass found out about a picture.
#[derive(Clone, Copy, Debug)]
struct Seen {
    display: i64,
    class: usize,
    bits: f64,
    /// Before the adaptive offsets.
    qp: f64,
}

/// The statistics of a first pass.
#[derive(Clone, Debug, Default)]
pub struct First(Vec<Seen>);

impl First {
    pub fn header(p: &Params) -> String {
        format!("{MAGIC} {}x{} {:.3}\n", p.width, p.height, p.fps)
    }

    pub fn line(kind: Kind, layer: u8, display: i64, bits: u64, qp: f32) -> String {
        format!("{display} {} {bits} {qp:.3}\n", class(kind, layer))
    }

    pub fn parse(text: &str, p: &Params) -> Result<First, String> {
        let mut lines = text.lines();
        let head = lines.next().unwrap_or("");
        if !head.starts_with(MAGIC) {
            return Err("the statistics file was not written by a first pass of libfffh265".into());
        }
        if head != First::header(p).trim_end() {
            return Err(format!(
                "the first pass was made for another size or frame rate ({})",
                head[MAGIC.len()..].trim()
            ));
        }
        let parse = |l: &str| -> Option<Seen> {
            let mut w = l.split(' ');
            Some(Seen {
                display: w.next()?.parse().ok()?,
                class: w.next()?.parse().ok().filter(|c| *c < 6)?,
                bits: w.next()?.parse().ok().filter(|b: &f64| *b > 0.0 && b.is_finite())?,
                qp: w.next()?.parse().ok().filter(|q: &f64| q.abs() < 100.0)?,
            })
        };
        let all: Result<Vec<_>, _> = lines
            .filter(|l| !l.is_empty())
            .map(|l| parse(l).ok_or_else(|| format!("bad line in the statistics file: {l}")))
            .collect();
        let all = all?;
        if all.is_empty() {
            return Err("the statistics file of the first pass is empty".into());
        }
        Ok(First(all))
    }
}

/// The second pass: every picture has its share of the bits, and what earlier ones took more or less than
/// planned moves the QP of the later ones.
struct Second {
    /// By display number: bits at QP 0 and the picture's QP relative to that.
    pictures: HashMap<i64, (f64, f64)>,
    /// Of the pictures still to come.
    left: f64,
    target: f64,
    total: f64,
    /// Of the last picture; it moves slowly.
    shift: Option<f64>,
}

impl Second {
    fn new(first: &First, p: &Params, each: f64) -> Second {
        let mut v = first.0.clone();
        v.sort_by_key(|f| f.display);
        // The complexity of a picture: its bits at a fixed quantiser, as the mean of those around it
        // (pictures of a layer vary, the scene does not).
        let all: Vec<f64> = v.iter().map(|f| f.bits * exp2(f.qp / 6.0 * PASS_SLOPE)).collect();
        let radius = p.fps.clamp(5.0, 60.0) as usize;
        let mut sums = vec![0.0; v.len() + 1];
        for (i, c) in all.iter().enumerate() {
            sums[i + 1] = sums[i] + c;
        }
        let mean = sums[v.len()] / v.len() as f64;
        let (mut pictures, mut left) = (HashMap::new(), 0.0);
        for (i, f) in v.iter().enumerate() {
            let (a, b) = (i.saturating_sub(radius), (i + radius + 1).min(v.len()));
            let near = (sums[b] - sums[a]) / (b - a) as f64;
            // (the tree already favours what stays)
            let curve = if p.tree { 0.0 } else { 6.0 * (1.0 - p.qcomp as f64) * log2(near / mean) };
            let offset = match f.class {
                0 => p.intra_qp as f64,
                1 => 0.0,
                c => p.layer_qp[c - 2] as f64,
            };
            let bits = all[i] * exp2(-(curve + offset) / 6.0 * PASS_SLOPE);
            left += bits;
            pictures.insert(f.display, (bits, curve + offset));
        }
        let total = each * v.len() as f64;
        Second { pictures, left, target: total, total, shift: None }
    }

    fn qp(&mut self, display: i64, offset: f64, flying: &VecDeque<Flying>, bits: f64) -> f64 {
        let under_way: f64 = flying.iter().filter_map(|f| self.pictures.get(&f.display)).map(|p| p.0).sum();
        let (left, target) = ((self.left - under_way).max(1.0), (self.target - bits).max(self.total * 1e-3).max(1.0));
        let want = 6.0 / PASS_SLOPE * log2(left / target);
        // (near the end single pictures weigh a lot: no jumps)
        let shift = self.shift.map_or(want, |s| want.clamp(s - 0.5, s + 0.5));
        self.shift = Some(shift);
        // (or a picture that the first pass did not see)
        shift + self.pictures.get(&display).map_or(offset, |p| p.1)
    }

    fn coded(&mut self, display: i64, bits: f64) {
        if let Some(p) = self.pictures.get(&display) {
            self.left -= p.0;
        }
        self.target -= bits;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Buffer;

    /// Runs `n` pictures in groups of four. Sizes follow costs and quantisers, with errors, and are told
    /// `late` pictures after they are decided.
    fn run(c: &mut Control, n: usize, late: usize, scene: impl Fn(usize) -> u64) -> Vec<(Kind, u8, u64, f64)> {
        let kind = |i: usize| match i {
            i if i % 100 == 0 => (Kind::Idr, 0),
            i => [(Kind::P, 0), (Kind::B, 1), (Kind::B, 2), (Kind::B, 2)][(i - 1) % 4],
        };
        let cost = |i: usize| if kind(i).0.intra() { 4 * scene(i) } else { scene(i) };
        let (mut out, mut told, mut seed) = (Vec::new(), 0, 1u32);
        for i in 0..n {
            let (k, layer) = kind(i);
            let ahead: Vec<Expected> =
                (i + 1..n.min(i + 30)).map(|i| Expected { kind: kind(i).0, layer: kind(i).1, cost: cost(i) }).collect();
            let to_key = 99 - (i + ahead.len()) % 100;
            let qp = c.decide((i as u64, i as i64), k, layer, cost(i), Some(&(ahead, to_key)));
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let error = 0.8 + 0.4 * (seed >> 16) as f64 / 65536.0;
            out.push((k, layer, (1.7 * error * cost(i) as f64 / scale_of(qp)) as u64 + 100, qp));
            if i >= late {
                c.learn(&Done { coding: told as u64, bits: out[told].2, ..Done::default() });
                told += 1;
            }
        }
        for i in told..n {
            c.learn(&Done { coding: i as u64, bits: out[i].2, ..Done::default() });
        }
        out
    }

    fn params(rate: f64) -> Params {
        Params { rate: Rate::Average(rate), ..Params::new(640, 352) }
    }

    fn total(v: &[(Kind, u8, u64, f64)]) -> f64 {
        v.iter().map(|v| v.2).sum::<u64>() as f64
    }

    #[test]
    fn the_mean_is_met() {
        for late in [0, 5] {
            let mut c = Control::new(Arc::new(params(1e6)), None);
            let v = run(&mut c, 500, late, |i| if i / 120 % 2 == 0 { 100_000 } else { 250_000 });
            let rate = total(&v) / 20.0;
            assert!((rate / 1e6 - 1.0).abs() < 0.08, "{rate}");
        }
    }

    #[test]
    fn the_buffer_holds() {
        for late in [0, 3] {
            for (size, rate, most) in [(1e6, 1e6, 1e6), (5e5, 8e5, 1e6), (2e6, 3e6, 1e6)] {
                let b = Buffer { size, rate: most, start: 0.9 };
                let p = Params { buffer: Some(b), ..params(rate) };
                let v =
                    run(&mut Control::new(Arc::new(p), None), 500, late, |i| 100_000 + 300_000 * (i / 90 % 2) as u64);
                let (mut fill, mut low) = (0.9 * size, 0);
                for p in &v {
                    fill -= p.2 as f64;
                    low += (fill < 0.0) as u32;
                    fill = (fill + most / 25.0).min(size);
                }
                assert!(low == 0, "{low} of 500 too late with {late}, {size}, {rate}");
            }
        }
    }

    #[test]
    fn a_second_pass() {
        let p = Params { rate: Rate::Crf(24.0), ..Params::new(640, 352) };
        let scene = |i: usize| [60_000, 300_000, 120_000][i / 90 % 3];
        let v = run(&mut Control::new(Arc::new(p.clone()), None), 300, 0, scene);
        let mut text = First::header(&p);
        for (i, v) in v.iter().enumerate() {
            text += &First::line(v.0, v.1, i as i64, v.2, v.3 as f32);
        }
        let first = First::parse(&text, &p).unwrap();
        for late in [0, 6] {
            let v = run(&mut Control::new(Arc::new(params(7e5)), Some(&first)), 300, late, scene);
            let rate = total(&v) / 12.0;
            assert!((rate / 7e5 - 1.0).abs() < 0.03, "{rate}");
        }
        assert!(First::parse("nothing", &p).is_err() && First::parse(&First::header(&p), &p).is_err());
        assert!(First::parse(&text, &Params::new(64, 64)).is_err());
        assert!(First::parse(&(text + "1 9 1 1\n"), &p).is_err());
    }

    #[test]
    fn rows_come_to_their_limits() {
        for (factor, most, least) in [(2.0, 1.0, 0.0), (0.4, 2.0, 0.8), (1.0, 1.2, 0.0)] {
            let rows = Rows { lag: 2, expect: vec![1000.0; 34], least: least * 34000.0, most: most * 34000.0 };
            let mut w = Watch::new(Arc::new(rows));
            let mut all = 0.0;
            for _ in 0..34 {
                let bits = factor * 1000.0 * exp2(-w.next() as f64 * ROW_SLOPE / 6.0);
                w.coded(bits);
                all += bits / 34000.0;
            }
            assert!(all <= most * 1.02 && all >= least * 0.95, "{all} with {factor}");
        }
    }
}
