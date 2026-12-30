//! Two passes: what the first one writes down of every picture, and what the second one makes
//! of it.
//!
//! The bits of a picture are those of its coefficients, which fall with a power of the
//! quantiser, and the others, which hardly change. The second pass knows them all in advance
//! and looks for the one factor with which the whole film gets the bits it may have. What
//! comes out differently on the way is settled with the pictures that are left.

use std::collections::VecDeque;
use std::fmt::Write;

/// The first line of the file.
const TITLE: &str = "# fffmpeg mpeg12 two passes, version 1";
/// The bits for coefficients in I, P and B pictures fall with a power of the quantiser that
/// itself grows with the logarithm of it: the power at 1, and by how much it grows (measured
/// with five clips from quantiser 2 to 24).
const FALL: [(f64, f64); 3] = [(0.56, 0.17), (0.47, 0.50), (0.50, 0.65)];
/// Quantisers of I and B pictures compared with P pictures.
const SHARE: [f64; 3] = [0.8, 1.0, 1.25];
/// So many pictures on either side count for how difficult a place in the film is.
const NEAR: usize = 24;
/// A deviation is made good within so many pictures.
const SOON: usize = 200;

/// The bits for coefficients with a quantiser, as a part of those with 1.
fn fall(kind: u8, quantiser: f64) -> f64 {
    let (power, growth) = FALL[usize::from(kind) - 1];
    let l = quantiser.ln();
    (-(power + growth / 2.0 * l) * l).exp()
}

/// By how much the factor changes at most when it is chosen again.
const STEP: f64 = 1.15;

/// What a picture took.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Seen {
    /// Its place in the order they are shown.
    pub number: u64,
    pub kind: u8,
    pub quantiser: f64,
    pub bits: f64,
    /// Those for coefficients.
    pub texture: f64,
}

impl Seen {
    /// The bits for coefficients with a quantiser of 1.
    fn cost(&self) -> f64 {
        self.texture / fall(self.kind, self.quantiser)
    }
}

pub(crate) fn title() -> String {
    format!("{TITLE}\n")
}

pub(crate) fn line(s: &Seen) -> String {
    let mut l = String::new();
    let _ = writeln!(l, "in:{} type:{} q:{} bits:{} texture:{}", s.number, s.kind, s.quantiser, s.bits, s.texture);
    l
}

/// The pictures of a file, in the order they were coded; `None` if it is not one of ours.
fn parse(text: &str) -> Option<Vec<Seen>> {
    let mut lines = text.lines();
    if lines.next()? != TITLE {
        return None;
    }
    let pictures = lines.map(|l| {
        let mut parts = l.split(' ');
        let mut next = |name: &str| -> Option<f64> {
            let v: f64 = parts.next()?.strip_prefix(name)?.parse().ok()?;
            (0.0..1e15).contains(&v).then_some(v)
        };
        let (number, kind) = (next("in:")? as u64, next("type:")? as u8);
        let s = Seen { number, kind, quantiser: next("q:")?, bits: next("bits:")?, texture: next("texture:")? };
        ((1..=3).contains(&s.kind) && s.quantiser >= 1.0 && s.quantiser <= 256.0 && s.texture <= s.bits).then_some(s)
    });
    pictures.collect()
}

/// Limits of the second pass.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Limits {
    /// Bits a picture has on average.
    pub each: f64,
    pub qmin: f64,
    pub qmax: f64,
    /// `-qcomp`: 0 gives every picture about the same bits, 1 the same quantiser.
    pub even: f64,
}

#[derive(Debug)]
pub(crate) struct Plan {
    limits: Limits,
    seen: Vec<Seen>,
    /// The bits of their coefficients with a quantiser of 1.
    cost: Vec<f64>,
    /// Where a picture is in `seen`, by the order they are shown.
    place: Vec<usize>,
    /// The quantisers, but for the factor.
    shape: Vec<f64>,
    factor: f64,
    /// The bits expected of the pictures before each one, since the factor was chosen.
    ahead: Vec<f64>,
    /// How many are done, the bits they took, and those since the factor was chosen.
    done: usize,
    used: f64,
    since: f64,
    /// Measured against expected bits for coefficients, by kind.
    truth: [f64; 3],
    count: [f64; 3],
    /// What rounding has left over, by kind.
    carry: [f64; 3],
}

impl Plan {
    pub fn new(text: &str, limits: Limits) -> Result<Plan, &'static str> {
        const BAD: &str = "the statistics file is not one of this encoder's first pass";
        let seen = parse(text).filter(|s| !s.is_empty()).ok_or(BAD)?;
        let mut place = vec![usize::MAX; seen.len()];
        for (i, s) in seen.iter().enumerate() {
            match place.get_mut(s.number as usize) {
                Some(p) if *p == usize::MAX => *p = i,
                _ => return Err(BAD),
            }
        }
        // the first picture needs no other one
        if seen[place[0]].kind != 1 {
            return Err(BAD);
        }
        // as many B pictures in a row as the encoder can make
        let mut row = 0;
        for &p in &place {
            row = if seen[p].kind == 3 { row + 1 } else { 0 };
            if row > 16 {
                return Err(BAD);
            }
        }
        let shape = shape(&seen, &place, limits.even);
        let mut plan = Plan {
            limits,
            shape,
            place,
            factor: 1.0,
            ahead: Vec::new(),
            done: 0,
            used: 0.0,
            since: 0.0,
            truth: [1.0; 3],
            count: [0.0; 3],
            carry: [0.0; 3],
            cost: seen.iter().map(Seen::cost).collect(),
            seen,
        };
        let least: f64 = (0..plan.seen.len()).map(|i| plan.expected(i, limits.qmax)).sum();
        if least > limits.each * plan.seen.len() as f64 {
            return Err("bitrate too low for this video with these parameters");
        }
        plan.solve();
        Ok(plan)
    }

    /// The type of the picture shown at `number`.
    pub fn kind(&self, number: u64) -> Option<u8> {
        self.place.get(number as usize).map(|&p| self.seen[p].kind)
    }

    fn expected(&self, i: usize, q: f64) -> f64 {
        let s = &self.seen[i];
        let k = usize::from(s.kind) - 1;
        s.bits - s.texture + self.cost[i] * fall(s.kind, q) * self.truth[k]
    }

    fn wanted(&self, i: usize, factor: f64) -> f64 {
        (self.shape[i] * factor).clamp(self.limits.qmin, self.limits.qmax)
    }

    /// Choose the factor for the pictures that are left.
    fn solve(&mut self) {
        let left = self.done..self.seen.len();
        let may = self.limits.each * self.seen.len() as f64 - self.used;
        let (mut low, mut high) = (1e-6f64, 1e6f64);
        for _ in 0..40 {
            let middle = (low * high).sqrt();
            let sum: f64 = left.clone().map(|i| self.expected(i, self.wanted(i, middle))).sum();
            if sum > may {
                low = middle;
            } else {
                high = middle;
            }
        }
        if self.done > 0 {
            // (the last few pictures cannot make good what thousands did)
            high = high.clamp(self.factor / STEP, self.factor * STEP);
        }
        self.factor = high;
        let mut sum = 0.0;
        self.ahead.clear();
        self.ahead.push(0.0);
        for i in left {
            sum += self.expected(i, self.wanted(i, high));
            self.ahead.push(sum);
        }
        self.since = 0.0;
    }

    /// The quantiser for the picture shown at `number`.
    pub fn quantiser(&self, number: u64) -> f64 {
        let Some(&i) = self.place.get(number as usize) else { return self.limits.qmax };
        // (`ahead` begins with the first picture after the factor was chosen)
        let begin = self.seen.len() + 1 - self.ahead.len();
        let now = (self.done - begin).min(self.ahead.len() - 1);
        let expected = self.ahead[now];
        let soon = self.ahead[(now + SOON).min(self.ahead.len() - 1)] - expected;
        let over = self.since - expected;
        let factor = (soon / (soon - over).max(soon * 0.5)).clamp(0.67, 1.5);
        self.wanted(i, self.factor * if factor.is_finite() { factor } else { 1.0 })
    }

    /// `q` as a whole number; what is left over goes to the next picture of its kind.
    pub fn whole(&self, kind: u8, q: f64) -> f64 {
        (q + self.carry[usize::from(kind) - 1]).round().clamp(self.limits.qmin.ceil(), self.limits.qmax.floor())
    }

    /// The picture at `s.number` was coded, with `wanted` rounded to `s.quantiser`.
    pub fn coded(&mut self, s: &Seen, wanted: f64) {
        let k = usize::from(s.kind) - 1;
        self.carry[k] = (self.carry[k] + wanted - s.quantiser).clamp(-0.5, 0.5);
        if let Some(&i) = self.place.get(s.number as usize) {
            let before = &self.seen[i];
            let guess = self.cost[i] * fall(s.kind, s.quantiser);
            if before.kind == s.kind && guess > 0.0 {
                let ratio = (s.texture / guess).clamp(0.25, 4.0);
                self.count[k] += 1.0;
                self.truth[k] += (ratio - self.truth[k]) * (1.0 / self.count[k]).max(0.1);
            }
        }
        self.done += 1;
        self.used += s.bits;
        self.since += s.bits;
        let left = self.seen.len().saturating_sub(self.done);
        if left > 0 && (left < 16 || self.done.is_power_of_two() || self.done % (self.seen.len() / 32).max(8) == 0) {
            self.solve();
        }
    }
}

/// The quantisers in proportion: finer where it takes few bits.
fn shape(seen: &[Seen], place: &[usize], even: f64) -> Vec<f64> {
    let cost = |s: &Seen| s.cost().max(1.0);
    let (mut sum, mut count) = ([0.0; 3], [0.0; 3]);
    for s in seen {
        let k = usize::from(s.kind) - 1;
        sum[k] += cost(s);
        count[k] += 1.0;
    }
    // every picture compared with its kind, in the order they are shown
    let costs: Vec<f64> = place
        .iter()
        .map(|&p| {
            let k = usize::from(seen[p].kind) - 1;
            cost(&seen[p]) / (sum[k] / count[k])
        })
        .collect();
    let weights: Vec<f64> = (0..=NEAR).map(|d| (-0.5 * (d as f64 / (NEAR as f64 / 3.0)).powi(2)).exp()).collect();
    let mut shape = vec![0.0; seen.len()];
    let mut near: VecDeque<f64> = costs.iter().take(NEAR).copied().collect();
    for (n, &p) in place.iter().enumerate() {
        // (`near` are the costs from `n - NEAR` to `n + NEAR`)
        if let Some(&c) = costs.get(n + NEAR) {
            near.push_back(c);
        }
        if n > NEAR {
            near.pop_front();
        }
        let first = n.saturating_sub(NEAR);
        let (mut total, mut weight) = (0.0, 0.0);
        for (i, c) in near.iter().enumerate() {
            let w = weights[(first + i).abs_diff(n)];
            total += w * c;
            weight += w;
        }
        shape[p] = (total / weight).powf(1.0 - even) * SHARE[usize::from(seen[p].kind) - 1];
    }
    shape
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A film with an easy and a hard part, as the first pass saw it with quantiser 4.
    fn film(n: u64) -> Vec<Seen> {
        let one = |number: u64| {
            let kind = [1, 3, 3, 2, 3, 3, 2, 3, 3, 2, 3, 3][(number % 12) as usize];
            let kind = if number + 1 == n && kind == 3 { 2 } else { kind };
            let hard = if number * 2 < n { 1.0 } else { 6.0 };
            let texture = hard * 1e6 * fall(kind, 4.0) * [1.5, 1.0, 0.8][usize::from(kind) - 1];
            Seen { number, kind, quantiser: 4.0, bits: texture.round() + 9000.0, texture: texture.round() }
        };
        // (every B picture behind the reference that is shown after it)
        let mut order: Vec<Seen> = (0..n).map(one).collect();
        let mut at = 0;
        while at < order.len() {
            let b = order[at..].iter().take_while(|s| s.kind == 3).count();
            if b > 0 && at + b < order.len() {
                order[at..=at + b].rotate_right(1);
            }
            at += b + 1;
        }
        order
    }

    fn file(seen: &[Seen]) -> String {
        title() + &seen.iter().map(line).collect::<String>()
    }

    const LIMITS: Limits = Limits { each: 60_000.0, qmin: 2.0, qmax: 31.0, even: 0.5 };

    #[test]
    fn the_film_gets_the_bits_it_may_have() {
        for n in [1, 2, 5, 40, 700] {
            let seen = film(n);
            assert_eq!(parse(&file(&seen)).as_ref(), Some(&seen));
            // the second time everything costs a fifth more than expected
            let each = if n < 40 { 1e6 } else { 2.5 * LIMITS.each };
            for (more, limits) in [(1.0, LIMITS), (1.2, LIMITS), (1.2, Limits { even: 1.0, ..LIMITS })] {
                let limits = Limits { each, ..limits };
                let mut plan = Plan::new(&file(&seen), limits).unwrap();
                let (mut sum, mut parts) = (0.0, [0.0; 2]);
                for s in &seen {
                    assert_eq!(plan.kind(s.number), Some(s.kind));
                    let wanted = plan.quantiser(s.number);
                    let q = plan.whole(s.kind, wanted);
                    assert!((2.0..=31.0).contains(&q) && q.fract() == 0.0);
                    let texture = more * s.cost() * fall(s.kind, q);
                    let now = Seen { quantiser: q, texture, bits: texture + 9000.0, ..*s };
                    plan.coded(&now, wanted);
                    sum += now.bits;
                    parts[usize::from(s.number * 2 >= n)] += q;
                }
                assert_eq!(plan.kind(n), None);
                if n >= 40 {
                    let miss = sum / (limits.each * n as f64) - 1.0;
                    assert!(miss.abs() < if n > 100 { 0.01 } else { 0.12 }, "{n} pictures, {more}: {miss}");
                    assert!(n < 100 || limits.even == 1.0 || parts[1] > parts[0] * 1.3, "{parts:?}");
                }
            }
        }
    }

    #[test]
    fn files_that_do_not_fit_are_refused() {
        let good = file(&film(30));
        let refused = |text: &str| Plan::new(text, LIMITS).is_err();
        assert!(!refused(&good));
        assert!(refused("") && refused(&title()) && refused("in:0 out:0 type:1 q:433;\n"));
        for (a, b) in [
            ("in:3 ", "in:4 "),
            ("in:3 ", "in:99999999999999 "),
            ("type:2", "type:7"),
            ("type:1", "type:2"),
            ("q:4", "q:0"),
            ("q:4", "q:NaN"),
            ("bits:", "bits:-"),
            ("bits:", ""),
        ] {
            assert!(refused(&good.replace(a, b)), "{a} {b}");
        }
        let mut long = film(30);
        long[1..].iter_mut().for_each(|s| s.kind = 3);
        assert!(refused(&file(&long)));
        assert!(Plan::new(&good, Limits { each: 9000.0, ..LIMITS }).is_err());
    }
}
