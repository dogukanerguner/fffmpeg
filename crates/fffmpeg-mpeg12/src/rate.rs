//! The quantiser of every picture.
//!
//! Without `-q:v` ffmpeg aims at `-b:v`, 200 kbit/s if that is not given, with a very long
//! memory: the pictures at the beginning are fine whatever they cost, and the quantiser
//! rises by at most three a picture until the books are in order. The model here is that of
//! the MJPEG encoder (fitted to what ffmpeg does), with the three kinds of pictures.

use crate::passes::{Plan, Seen};

/// Limits and wishes from the command line.
#[derive(Clone, Debug)]
pub(crate) struct Wishes {
    /// `-q:v`: the same quantiser throughout.
    pub fixed: Option<f64>,
    pub bit_rate: f64,
    pub frame_rate: f64,
    pub qmin: f64,
    pub qmax: f64,
    /// Largest step between two pictures of a kind.
    pub step: f64,
    /// Rate and size (bits) of the decoder's buffer.
    pub buffer: Option<(f64, f64)>,
    /// The buffer fills at a constant rate.
    pub constant: bool,
    /// The quantisers are whole numbers.
    pub whole: bool,
}

/// `q = FIRST * (sum of the variances of the macroblocks)^(1/4)` for the first picture.
const FIRST: f64 = 0.1949;
// The others were fitted to ffmpeg's quantisers and sizes with four clips at four rates.
/// The budget (bits) that the first picture finds in the books.
const START: f64 = 5.591e+06;
/// What stays in the books from one picture to the next: of the bits used, of the budget.
const KEEP_USED: f64 = 0.0052;
const KEEP_BUDGET: f64 = 0.3568;
/// Weight of a picture's bits in the books, and of a B picture there.
const WEIGHT: f64 = 1.0414;
const SHARE_B: f64 = 0.2162;
/// The overspent bits, as a part of this tolerance, raise the quantiser by this power.
const TOLERANCE: f64 = 4e6 * 0.4249;
const POWER: f64 = 0.4770;
const LEAST: f64 = 0.1215;
/// How much of the last quantiser remains in the next one.
const SMOOTH: f64 = 0.8296;
/// I pictures are finer than P pictures, B pictures coarser than what they come from.
const FINER: f64 = 0.8120;
const COARSER: f64 = 1.25;
/// How far beyond the last P picture a B picture looks ahead.
const AHEAD: f64 = 0.1442;

pub(crate) struct Rate {
    w: Wishes,
    /// What the first of two passes found.
    plan: Option<Plan>,
    /// Bits in the decoder's buffer when the next picture is taken out.
    full: f64,
    budget: f64,
    used: f64,
    allowed: f64,
    over: f64,
    /// The last quantiser of each kind, and the bits it took by quantiser and variance.
    last: [Option<(f64, f64)>; 4],
    /// The kind and quantiser of the last reference, and the root of the variance of the
    /// last P picture.
    reference: (u8, f64),
    root: f64,
}

/// Below this part of the decoder's buffer the pictures take less than comes in.
const LOW: f64 = 0.4;

fn root(variance: f64) -> f64 {
    variance.max(1.0).powf(0.25)
}

impl Rate {
    pub fn new(w: Wishes, plan: Option<Plan>) -> Rate {
        Rate {
            // (a decoder starts when the buffer is three quarters full)
            full: w.buffer.map_or(0.0, |b| b.1 * 0.75),
            budget: w.bit_rate / w.frame_rate,
            used: FIRST * START,
            allowed: START,
            over: 0.0,
            last: [None; 4],
            reference: (1, w.qmin),
            root: 1.0,
            plan,
            w,
        }
    }

    /// Whether the variances of the pictures make a difference.
    pub fn looks(&self) -> bool {
        self.w.fixed.is_none() || self.w.buffer.is_some()
    }

    pub fn plan(&self) -> Option<&Plan> {
        self.plan.as_ref()
    }

    /// The quantiser for a picture of type `kind`, whose macroblocks have `variance` in sum.
    pub fn quantiser(&self, number: u64, kind: u8, variance: f64) -> f64 {
        if let Some(p) = &self.plan {
            let q = p.quantiser(number);
            return self.fit(kind, variance, if self.w.whole { p.whole(kind, q) } else { q });
        }
        if let Some(q) = self.w.fixed {
            // the kinds are alike then
            return self.fit(kind, variance, q);
        }
        let left = ((TOLERANCE - self.over) / TOLERANCE).max(LEAST);
        let factor = self.used / self.allowed / left.powf(POWER);
        let own = self.last[usize::from(kind)].map(|l| l.0);
        let mut q = match (kind, self.last[2]) {
            (1, Some(p)) => p.0 * FINER,
            (3, _) if self.reference.0 == 1 => self.reference.1 * COARSER,
            (3, _) => (self.root * factor).clamp(self.reference.1, self.reference.1 + AHEAD) * COARSER,
            _ => root(variance) * factor,
        };
        if let (2, Some(before)) = (kind, own) {
            q = q.powf(1.0 - SMOOTH) * before.powf(SMOOTH);
        }
        if let (2 | 3, Some(before)) = (kind, own) {
            q = q.clamp(before - self.w.step, before + self.w.step);
        }
        self.fit(kind, variance, q.clamp(self.w.qmin, self.w.qmax))
    }

    /// `q`, changed so that the picture is likely to suit the decoder's buffer.
    fn fit(&self, kind: u8, variance: f64, q: f64) -> f64 {
        let Some((rate, size)) = self.w.buffer else { return q };
        let Some((_, each)) = self.last[usize::from(kind)] else { return q };
        let bits = each * root(variance);
        // An I picture may take most of what is there. The others live on what comes in, less
        // while the buffer is low and more while it is high, so that the next one fits.
        let income = rate / self.w.frame_rate;
        let level = self.full / (size * LOW);
        let may = match kind {
            1 => self.full * 0.7,
            _ => income * level.min(1.0) + (self.full - size * LOW).max(0.0) * 0.25,
        };
        let mut q = q.max(bits / may.min(self.full * 0.8).max(1.0));
        if self.w.constant {
            // what does not fit in any more has to be filled up
            let least = self.full + income - size;
            if least > 0.0 {
                q = q.min(bits / least);
            }
        }
        q.clamp(self.w.qmin, self.w.qmax)
    }

    /// The picture took `bits` with `q`. A coarser quantiser, if it has to be coded again.
    pub fn again(&self, q: f64, bits: f64) -> Option<f64> {
        self.w.buffer?;
        let next = (q * (bits / (self.full * 0.9).max(1.0)).max(1.0)).max(q + 1.0).min(self.w.qmax);
        (bits > self.full && q < self.w.qmax).then_some(next)
    }

    /// A guess before the picture is known.
    pub fn likely(&self, number: u64, kind: u8) -> f64 {
        if let Some(p) = &self.plan {
            return p.quantiser(number);
        }
        let last = self.last[usize::from(kind)].or(self.last[2]);
        self.w.fixed.or(last.map(|l| l.0)).unwrap_or(self.w.qmin)
    }

    /// How long, in 90 kHz ticks, the buffer takes to fill to where it is.
    pub fn delay(&self) -> u16 {
        match self.w.buffer {
            Some((rate, _)) if self.w.constant && rate > 0.0 => {
                (self.full * 90_000.0 / rate).clamp(0.0, 65534.0) as u16
            }
            _ => 0xffff,
        }
    }

    /// The picture took so many bits; returns how many more have to follow so that the
    /// buffer does not overflow.
    pub fn coded(&mut self, s: &Seen, variance: f64) -> f64 {
        let (kind, q, bits) = (s.kind, s.quantiser, s.bits);
        if let Some(p) = &mut self.plan {
            p.coded(s, p.quantiser(s.number));
        }
        let root = root(variance);
        self.last[usize::from(kind)] = Some((q, bits * q / root));
        if kind != 3 {
            self.reference = (kind, q);
        }
        if kind == 2 {
            self.root = root;
        }
        let mut fill = 0.0;
        if let Some((rate, size)) = self.w.buffer {
            self.full += rate / self.w.frame_rate - bits;
            if self.w.constant {
                fill = (self.full - size).max(0.0);
            }
            self.full = self.full.min(size);
        }
        let share = if kind == 3 { SHARE_B } else { 1.0 };
        self.used = self.used * (1.0 - share * (1.0 - KEEP_USED)) + share * WEIGHT * bits * q / root;
        self.allowed = self.allowed * (1.0 - share * (1.0 - KEEP_BUDGET)) + share * self.budget;
        self.over += bits + fill - self.budget;
        fill
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seen(number: u64, kind: u8, quantiser: f64, bits: f64) -> Seen {
        Seen { number, kind, quantiser, bits, texture: bits }
    }

    fn wishes() -> Wishes {
        let (bit_rate, frame_rate) = (200_000.0, 25.0);
        let (qmin, qmax) = (2.0, 31.0);
        Wishes { fixed: None, bit_rate, frame_rate, qmin, qmax, step: 3.0, buffer: None, constant: false, whole: true }
    }

    #[test]
    fn from_the_finest_to_the_coarsest_in_small_steps() {
        let mut r = Rate::new(wishes(), None);
        let mut before = 2.0;
        for n in 0..60 {
            let (kind, variance) = if n % 12 == 0 { (1, 4e6) } else { (2, 2e6) };
            let q = r.quantiser(n, kind, variance);
            if kind == 2 {
                assert!((before..=before + 3.0).contains(&q), "{before} {q}");
                before = q;
            }
            r.coded(&seen(n, kind, q, 1e6 / q), variance);
        }
        assert_eq!(before, 31.0);
    }

    #[test]
    fn a_constant_rate_keeps_the_buffer_between_its_ends() {
        let (rate, size) = (1e6, 4e5);
        let mut r = Rate::new(Wishes { bit_rate: rate, buffer: Some((rate, size)), constant: true, ..wishes() }, None);
        let mut sum = 0.0;
        for n in 0..500 {
            // now and then hardly anything has to be coded
            let hard = if n % 100 < 40 { 1e3 } else { 6e5 };
            let kind = if n % 12 == 0 { 1 } else { 2 };
            let mut q = r.quantiser(n, kind, hard);
            let bits = |q: f64| hard / q * if kind == 1 { 2.0 } else { 1.0 };
            while let Some(next) = r.again(q, bits(q)) {
                q = next;
            }
            assert!(bits(q) <= r.full, "{n}: {} of {}", bits(q), r.full);
            sum += bits(q) + r.coded(&seen(n, kind, q, bits(q)), hard);
            assert!(r.full <= size && r.full >= 0.0);
        }
        assert!((sum / 500.0 - rate / 25.0).abs() < rate / 25.0 * 0.03);
    }
}
