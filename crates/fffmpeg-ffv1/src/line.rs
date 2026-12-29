//! What encoder and decoder share: slice geometry, sample rows with their borders,
//! prediction and contexts (RFC 9043, 3.1–3.5).
use crate::config::{Config, QuantSet};
use crate::golomb::{self, VlcState};
use crate::range::{self, Context, Transitions, CUSTOM_ONE, DEFAULT_ONE};
use fffmpeg_core::pixconv::rgb8_layout;
use fffmpeg_core::{PixelFormat, PixelKind};

/// A rectangle in pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Rect {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
}

impl Rect {
    /// The samples of a plane subsampled by `(hshift, vshift)`.
    pub fn sub(&self, hshift: u32, vshift: u32) -> Rect {
        Rect {
            x: self.x >> hshift,
            y: self.y >> vshift,
            w: self.w.div_ceil(1 << hshift),
            h: self.h.div_ceil(1 << vshift),
        }
    }
}

/// Position of a slice on the raster.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cell {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

impl Cell {
    pub fn rect(&self, c: &Config, width: usize, height: usize) -> Rect {
        let px = |i: u32| (i as u64 * width as u64 / c.h_slices as u64) as usize;
        let py = |i: u32| (i as u64 * height as u64 / c.v_slices as u64) as usize;
        let (x, y) = (px(self.x), py(self.y));
        Rect { x, y, w: px(self.x + self.w) - x, h: py(self.y + self.h) - y }
    }
}

/// Everything fixed for a stream.
pub struct Stream {
    pub config: Config,
    pub format: PixelFormat,
    pub width: usize,
    pub height: usize,
    /// For the key frame flag and the parameters inside frames.
    pub plain: Transitions,
    /// For slices.
    pub custom: Transitions,
}

impl Stream {
    pub fn new(config: Config, format: PixelFormat, width: usize, height: usize) -> Stream {
        let custom = Transitions::new(&config.one_state);
        Stream { config, format, width, height, plain: Transitions::new(&DEFAULT_ONE), custom }
    }

    /// Bits of a coded sample difference.
    pub fn coded_bits(&self) -> u32 {
        self.config.bits + self.config.rgb as u32
    }

    /// Do samples and predictions fit in 16 bits?
    pub fn narrow(&self) -> bool {
        self.coded_bits() <= 13
    }

    /// The coded planes of YCbCr and gray pictures: where to find them (plane of the
    /// frame, offset and distance of the samples in it), their area, their contexts.
    pub fn planes(&self, r: &Rect) -> Vec<PlaneAt> {
        let c = &self.config;
        if self.format == PixelFormat::Ya8 {
            return (0..2).map(|i| PlaneAt { plane: 0, offset: i, step: 2, area: *r, contexts: 2 * i }).collect();
        }
        let mut planes = vec![PlaneAt { plane: 0, offset: 0, step: 1, area: *r, contexts: 0 }];
        if c.chroma {
            let area = r.sub(c.hshift, c.vshift);
            planes.extend([1, 2].map(|plane| PlaneAt { plane, offset: 0, step: 1, area, contexts: 1 }));
        }
        if c.alpha {
            planes.push(PlaneAt { plane: 3, offset: 0, step: 1, area: *r, contexts: 2 });
        }
        planes
    }

    /// The planes of green, blue, red and alpha in the order in which the colour transform takes
    /// them, for planar RGB.
    pub fn rgb_planes(&self) -> Option<[usize; 4]> {
        if self.format.desc().kind != PixelKind::PlanarRgb {
            return None;
        }
        // With 9 to 15 bits and without alpha green and blue change places (3.7.2.1).
        let swapped = (9..16).contains(&self.config.bits) && !self.config.alpha;
        Some(if swapped { [1, 0, 2, 3] } else { [0, 1, 2, 3] })
    }

    /// Byte offsets of green, blue, red and alpha in a packed pixel, and its size.
    pub fn rgb_layout(&self) -> ([usize; 4], usize) {
        match rgb8_layout(self.format) {
            Some((r, g, b, a, size)) => ([g, b, r, a.unwrap_or(3)], size),
            None if self.format == PixelFormat::Rgba64le => ([2, 4, 0, 6], 8),
            None => ([2, 4, 0, 6], 6),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PlaneAt {
    pub plane: usize,
    pub offset: usize,
    pub step: usize,
    pub area: Rect,
    pub contexts: usize,
}

/// The adaptive state of one set of contexts.
pub enum States {
    Range(Vec<Context>),
    Golomb(Vec<VlcState>),
}

impl States {
    pub fn fresh(c: &Config, set: usize) -> States {
        let n = c.sets[set].contexts;
        match (&c.initial[set], c.coder) {
            (_, 0) => States::Golomb(vec![golomb::FRESH; n]),
            (Some(s), _) => States::Range(s.clone()),
            _ => States::Range(vec![range::FRESH; n]),
        }
    }
}

/// Integers wide enough for the samples of a stream.
pub trait Sample: Copy + Default + Send + Sync + 'static {
    fn of(v: i32) -> Self;
    fn int(self) -> i32;
}

impl Sample for i16 {
    #[inline(always)]
    fn of(v: i32) -> i16 {
        v as i16
    }
    #[inline(always)]
    fn int(self) -> i32 {
        self as i32
    }
}

impl Sample for i32 {
    #[inline(always)]
    fn of(v: i32) -> i32 {
        v
    }
    #[inline(always)]
    fn int(self) -> i32 {
        self
    }
}

/// Samples in front of a row: `L` and `l` of its first sample.
pub const LEFT: usize = 2;

/// Three rows of one plane, with borders.
pub struct Rows<S> {
    data: Vec<S>,
    width: usize,
    current: usize,
}

impl<S: Sample> Rows<S> {
    pub fn new(width: usize) -> Rows<S> {
        Rows { data: vec![S::default(); 3 * (width + LEFT + 1)], width, current: 0 }
    }

    /// Forget the rows, for a new slice.
    pub fn clear(&mut self) {
        self.data.fill(S::default());
    }

    /// Start a row; returns it with the two rows above it (nearest first). The caller
    /// fills in `row[LEFT..LEFT + width]` and the copy of the last sample behind it.
    pub fn next(&mut self) -> (&mut [S], &[S], &[S]) {
        self.current = (self.current + 1) % 3;
        let n = self.width + LEFT + 1;
        let (a, rest) = self.data.split_at_mut(n);
        let (b, c) = rest.split_at_mut(n);
        let (row, above, second) = match self.current {
            0 => (a, c, b),
            1 => (b, a, c),
            _ => (c, b, a),
        };
        row[0] = S::default();
        row[1] = above[LEFT];
        (row, above, second)
    }

    /// The row started last, finished, and the two above it.
    pub fn current(&self) -> (&[S], &[S], &[S]) {
        let n = self.width + LEFT + 1;
        let row = |i: usize| &self.data[(self.current + i) % 3 * n..][..n];
        (row(0), row(2), row(1))
    }
}

/// The portable form of the kernels that the compiler vectorises, and the same code with
/// more to choose from.
pub mod kernels {
    use super::*;

    /// See [`analyse_row`].
    pub fn analyse<S: Sample>(
        rows: (&[S], &[S], &[S]),
        q: &QuantSet,
        bits: u32,
        context: &mut [i16],
        residual: &mut [S],
        level: &mut Vec<i8>,
    ) {
        crate::simd::with_avx2!(analyse_row<S>(
            rows: (&[S], &[S], &[S]),
            q: &QuantSet,
            bits: u32,
            context: &mut [i16],
            residual: &mut [S],
            level: &mut Vec<i8>
        ))
    }

    /// See [`contexts_above`].
    pub fn above<S: Sample>(above: &[S], second: &[S], q: &QuantSet, context: &mut [i16], level: &mut Vec<i8>) {
        crate::simd::with_avx2!(contexts_above<S>(
            above: &[S],
            second: &[S],
            q: &QuantSet,
            context: &mut [i16],
            level: &mut Vec<i8>
        ))
    }
}

/// The median of `l`, `t` and `l + t - tl`.
#[inline(always)]
pub fn predict(l: i32, t: i32, tl: i32) -> i32 {
    let (lo, hi) = if l < t { (l, t) } else { (t, l) };
    (l + t - tl).max(lo).min(hi)
}

/// The quantised differences `a - b`. Counting the steps passed on both sides instead of
/// looking them up lets the compiler vectorise this.
#[inline(always)]
fn count_steps<S: Sample, const N: usize>(steps: &[u8], a: &[S], b: &[S], out: &mut [i8]) {
    let steps: &[u8; N] = steps.try_into().expect("caller matched the length");
    let steps = steps.map(|s| s as i8);
    for ((&a, &b), out) in a.iter().zip(b).zip(out) {
        let d = a.int().wrapping_sub(b.int()) as i8;
        let mut v = 0i8;
        for s in steps {
            v += (d >= s) as i8 - (d <= -s) as i8;
        }
        *out = v;
    }
}

/// Can [`quantise`] do these tables?
pub fn few_steps(q: &QuantSet) -> bool {
    q.steps.iter().all(|s| matches!(s.len(), 0 | 2 | 4 | 5) && s.iter().all(|&s| (1..128).contains(&s)))
}

#[inline(always)]
fn quantise<S: Sample>(steps: &[u8], a: &[S], b: &[S], out: &mut [i8]) {
    match steps.len() {
        2 => count_steps::<S, 2>(steps, a, b, out),
        4 => count_steps::<S, 4>(steps, a, b, out),
        5 => count_steps::<S, 5>(steps, a, b, out),
        _ => unreachable!("ruled out by few_steps"),
    }
}

/// The part of the contexts of a row that depends on the rows above it only. The sets of
/// tables must be such that [`few_steps`] is true.
#[inline(always)]
fn contexts_above<S: Sample>(above: &[S], second: &[S], q: &QuantSet, context: &mut [i16], level: &mut Vec<i8>) {
    let n = context.len();
    level.resize(level.len().max(n + 1), 0);
    let add = |level: &[i8], scale: i32, context: &mut [i16]| {
        context.iter_mut().zip(level).for_each(|(c, &v)| *c += v as i16 * scale as i16);
    };
    context.fill(0);
    let (tl, t, tr) = (&above[1..][..n + 1], &above[2..][..n + 1], &above[3..][..n]);
    if q.steps[1] == q.steps[2] && !q.steps[1].is_empty() {
        // the same differences, one sample apart
        let level = &mut level[..n + 1];
        quantise(&q.steps[1], tl, t, level);
        let (s1, s2) = (q.scale[1] as i16, q.scale[2] as i16);
        for ((c, &a), &b) in context.iter_mut().zip(&level[..n]).zip(&level[1..]) {
            *c = a as i16 * s1 + b as i16 * s2;
        }
    } else {
        for (i, (a, b)) in [(1, (tl, t)), (2, (t, tr))] {
            if !q.steps[i].is_empty() {
                quantise(&q.steps[i], &a[..n], &b[..n], &mut level[..n]);
                add(level, q.scale[i], context);
            }
        }
    }
    if !q.steps[4].is_empty() {
        quantise(&q.steps[4], &second[2..][..n], &t[..n], &mut level[..n]);
        add(level, q.scale[4], context);
    }
}

/// Contexts and residuals of a row, for the encoder. `bits` is the size to which the
/// residuals are reduced.
#[inline(always)]
fn analyse_row<S: Sample>(
    rows: (&[S], &[S], &[S]),
    q: &QuantSet,
    bits: u32,
    context: &mut [i16],
    residual: &mut [S],
    level: &mut Vec<i8>,
) {
    let n = context.len();
    let (row, above, second) = rows;
    contexts_above(above, second, q, context, level);
    let (far_left, left, x) = (&row[..n], &row[1..][..n], &row[2..][..n]);
    let (tl, t) = (&above[1..][..n], &above[2..][..n]);
    for (i, a, b) in [(0, left, tl), (3, far_left, left)] {
        if !q.steps[i].is_empty() {
            quantise(&q.steps[i], a, b, &mut level[..n]);
            let scale = q.scale[i] as i16;
            context.iter_mut().zip(&*level).for_each(|(c, &v)| *c += v as i16 * scale);
        }
    }
    let shift = 32 - bits;
    let residual = &mut residual[..n];
    for i in 0..n {
        let d = x[i].int() - predict(left[i].int(), t[i].int(), tl[i].int());
        let sign = context[i] as i32 >> 15;
        residual[i] = S::of(((d ^ sign) - sign) << shift >> shift);
    }
    for c in context {
        *c = c.wrapping_abs();
    }
}

/// `coder_type` 2 with the transitions that suit video better than the default ones.
pub fn use_custom_table(c: &mut Config) {
    c.coder = 2;
    c.one_state = CUSTOM_ONE;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::standard_sets;

    /// The kernels, whatever they use, against the definition.
    #[test]
    fn contexts_and_residuals() {
        let mut v = 1u32;
        for bits in [8, 10, 13] {
            for q in standard_sets(0).iter().chain(&standard_sets(1)) {
                assert!(few_steps(q));
                for n in [1, 2, 7, 31, 32, 33, 64, 100, 257] {
                    let mut row = || -> Vec<i16> {
                        let sample = |i: usize| {
                            v = v.wrapping_mul(1664525).wrapping_add(1013904223);
                            ((i as u32 * 3 + (v >> 16) % if v >> 28 == 0 { 1 << bits } else { 9 }) % (1 << bits)) as i16
                        };
                        (0..n + LEFT + 1).map(sample).collect()
                    };
                    let (x, a, b) = (row(), row(), row());
                    let (mut context, mut residual, mut level) = (vec![0; n], vec![0i16; n], Vec::new());
                    let mut part = vec![0; n];
                    kernels::analyse((&x, &a, &b), q, bits, &mut context, &mut residual, &mut level);
                    kernels::above(&a, &b, q, &mut part, &mut level);
                    for i in 0..n {
                        let d = |i: usize, a: i16, b: i16| q.table[i][(a.wrapping_sub(b) & 255) as usize] as i32;
                        let j = i + LEFT;
                        let above = d(1, a[j - 1], a[j]) + d(2, a[j], a[j + 1]) + d(4, b[j], a[j]);
                        assert_eq!(part[i] as i32, above);
                        let c = above + d(0, x[j - 1], a[j - 1]) + d(3, x[j - 2], x[j - 1]);
                        let v = x[j] as i32 - predict(x[j - 1] as i32, a[j] as i32, a[j - 1] as i32);
                        let v = golomb::fold(if c < 0 { -v } else { v }, bits);
                        assert_eq!((context[i] as i32, residual[i] as i32), (c.abs(), v), "{bits} {n} {i}");
                    }
                }
            }
        }
    }
}
