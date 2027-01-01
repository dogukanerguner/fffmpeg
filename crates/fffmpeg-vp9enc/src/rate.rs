//! Chooses the base step of the quantizer, group by group.
use crate::engine::{Config, RateControl};
use crate::look::{Link, Look};

/// How fast the bits fall with the step: keys, others.
const POWER: [f64; 2] = [0.85, 1.15];

/// Pictures after which the quantizers repeat if none is coded ahead.
const CYCLE: usize = 8;

/// What the look-ahead estimates of a picture.
#[derive(Clone, Copy, Debug, Default)]
pub struct Cost {
    pub intra: f64,
    pub inter: f64,
    pub key: bool,
}

pub struct Rate {
    kind: RateControl,
    /// Bits a unit of cost takes at a step of 1: keys, others.
    unit: [f64; 2],
    known: [bool; 2],
    /// Bits to spare from the pictures before.
    credit: f64,
    /// Pictures that a debt is spread over.
    window: f64,
    gop: f64,
    base: f64,
    /// Cost of the group under way, and its bits.
    cost: f64,
    bits: f64,
    left: usize,
    key: bool,
    /// Bits at a step of 1 of all pictures in sight: keys, others.
    ahead: [f64; 2],
    /// What the pictures in sight cost predicted from others, as a part of what they cost without.
    pub change: f64,
    /// What all pictures took in a first pass, as bits at a step of 1, and whether they were keys.
    first_pass: Option<Vec<(f64, bool)>>,
    done: usize,
    /// (key, step, cost, bits per cost at a step of 1) by group, for reports.
    pub log: Vec<(bool, f64, f64, f64)>,
}

impl Rate {
    pub fn new(c: &Config) -> Rate {
        Rate {
            kind: c.rate.clone(),
            // (what five clips had at three qualities, within a third)
            unit: [12.0, 33.0],
            known: [false; 2],
            credit: 0.0,
            window: (c.fps * 4.0).clamp(24.0, 240.0),
            gop: (c.gop.max(1) as f64).min(c.fps * 10.0),
            base: 0.0,
            cost: 0.0,
            bits: 0.0,
            left: 0,
            key: false,
            ahead: [0.0; 2],
            change: 0.0,
            first_pass: None,
            done: 0,
            log: Vec::new(),
        }
    }

    pub fn set_first_pass(&mut self, bits: Vec<(f64, bool)>) {
        if !bits.is_empty() {
            self.unit = [1.0; 2];
            self.known = [true; 2];
            self.first_pass = Some(bits);
        }
    }

    /// The bits of a picture at a step of 1, as well as they can be told from those at another.
    pub fn at_one(bytes: usize, step: f64, key: bool) -> f64 {
        bytes as f64 * 8.0 * step.powf(POWER[!key as usize])
    }

    /// Cost of a picture as the look-ahead sees it: predicted, and from itself.
    pub fn cost(look: &mut Look, l: &Link) -> Cost {
        let intra: f64 = look.small.get(&l.number).map_or(0.0, |s| s.intra.iter().map(|v| *v as f64).sum());
        Cost { intra, inter: look.inter_cost(l).unwrap_or(intra), key: l.from[0].is_none() }
    }

    /// The step for the next `n` pictures, the first of `links`; the others are those behind.
    pub fn start(&mut self, look: &mut Look, links: &[Link], n: usize, key: bool) -> f64 {
        let (bits, finest) = match self.kind {
            RateControl::Lossless => return 1.0,
            RateControl::Quality(q) => (1.0, q),
            RateControl::Bitrate { bits, finest } => (bits, finest),
        };
        let costs: Vec<Cost> = links.iter().map(|l| Rate::cost(look, l)).collect();
        let u = self.unit;
        self.ahead = [0.0; 2];
        let (inter, intra) = costs.iter().filter(|c| !c.key).fold((0.0, 0.0), |s, c| (s.0 + c.inter, s.1 + c.intra));
        self.change = if intra > 0.0 { inter / intra } else { 0.0 };
        for c in &costs {
            self.ahead[!c.key as usize] += if c.key { c.intra * u[0] } else { c.inter * u[1] };
        }
        let (keys, others, have) = if let Some(all) = &self.first_pass {
            // all that is left has to share what is left
            let rest = &all[self.done.min(all.len())..];
            let sum = |key: bool| -> f64 { rest.iter().filter(|c| c.1 == key).map(|c| c.0).sum() };
            (sum(true) * u[0], sum(false) * u[1], rest.len() as f64 * bits + self.credit)
        } else {
            let keys: f64 = costs.iter().filter(|c| c.key).map(|c| c.intra * u[0]).sum();
            let others: Vec<f64> = costs.iter().filter(|c| !c.key).map(|c| c.inter * u[1]).collect();
            let mean = if others.is_empty() { keys } else { others.iter().sum::<f64>() / others.len() as f64 };
            let horizon = if key { self.gop } else { self.window };
            (keys, mean * horizon, bits * horizon + self.credit)
        };
        let have = have.max(bits * n as f64 * 0.25);
        // the step at which what is needed is there
        let (mut low, mut high) = (0.0, 11.0);
        for _ in 0..24 {
            let log = (low + high) * 0.5;
            let need = keys * f64::exp2(-log * POWER[0]) + others * f64::exp2(-log * POWER[1]);
            if need > have {
                low = log;
            } else {
                high = log;
            }
        }
        let mut step = f64::exp2(high);
        if key {
            self.left = 0;
        }
        if self.base > 0.0 && !key {
            step = step.clamp(self.base * 0.7, self.base * 1.5);
        }
        self.base = if let RateControl::Quality(q) = self.kind { q } else { step.clamp(finest.max(1.0), 1828.0) };
        let cost: f64 = match &self.first_pass {
            Some(all) => all.iter().skip(self.done).take(n).map(|c| c.0).sum(),
            None => costs.iter().take(n).map(|c| if c.key { c.intra } else { c.inter }).sum(),
        };
        if self.left > 0 {
            // one picture of several that belong together
            self.cost += cost;
        } else {
            (self.bits, self.cost) = (0.0, cost);
            // (single pictures are not alike: good ones and others take turns)
            self.left = if key || n > 1 { n } else { CYCLE };
        }
        self.key = key;
        self.base
    }

    /// Bits of the pictures that were in sight at the last start, if coded with a step.
    pub fn expected(&self, step: f64) -> f64 {
        self.ahead[0] * step.powf(-POWER[0]) + self.ahead[1] * step.powf(-POWER[1])
    }

    /// A picture was coded.
    pub fn coded(&mut self, _number: u64, _key: bool, bytes: usize) {
        self.bits += bytes as f64 * 8.0;
        if let RateControl::Bitrate { bits, .. } = self.kind {
            self.credit += bits - bytes as f64 * 8.0;
        }
        self.left = self.left.saturating_sub(1);
        self.done += 1;
        if self.left == 0 && self.cost > 0.0 {
            let k = if self.key { 0 } else { 1 };
            let unit = self.bits / self.cost * self.base.powf(POWER[k]);
            let w = if self.known[k] { 0.5 } else { 1.0 };
            if !self.known[1 - k] {
                // most of the error is that of the scale
                self.unit[1 - k] *= unit / self.unit[k].max(1e-9);
            }
            self.unit[k] += w * (unit - self.unit[k]);
            self.known[k] = true;
            self.log.push((self.key, self.base, self.cost, unit));
        }
    }
}
