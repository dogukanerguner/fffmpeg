//! What encoder and decoder share: slice geometry, sample rows with their borders,
//! prediction and contexts (RFC 9043, 3.1–3.5).
use crate::config::{Config, QuantSet};
use crate::golomb::{self, VlcState};
use crate::range::{self, Context, Transitions, CUSTOM_ONE, DEFAULT_ONE};
use fffmpeg_core::pixconv::rgb8_layout;
use fffmpeg_core::PixelFormat;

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

/// The median of `l`, `t` and `l + t - tl`.
#[inline(always)]
pub fn predict(l: i32, t: i32, tl: i32) -> i32 {
    let (lo, hi) = if l < t { (l, t) } else { (t, l) };
    (l + t - tl).max(lo).min(hi)
}

/// Add up the quantised differences `a - b`. Counting the steps passed on both sides
/// instead of looking them up lets the compiler vectorise this.
#[inline(always)]
fn add_steps<S: Sample, const N: usize>(steps: &[u8], scale: i32, a: &[S], b: &[S], sum: &mut [i16]) {
    let steps: &[u8; N] = steps.try_into().expect("caller matched the length");
    let steps = steps.map(|s| s as i8);
    for ((&a, &b), sum) in a.iter().zip(b).zip(sum) {
        let d = a.int().wrapping_sub(b.int()) as i8;
        let mut v = 0i8;
        for s in steps {
            v += (d >= s) as i8 - (d <= -s) as i8;
        }
        *sum += v as i16 * scale as i16;
    }
}

/// Contexts and residuals of a row, for the encoder. `bits` is the size to which the
/// residuals are reduced.
pub fn analyse<S: Sample>(rows: (&[S], &[S], &[S]), q: &QuantSet, bits: u32, context: &mut [i16], residual: &mut [S]) {
    let n = context.len();
    let (row, above, second) = rows;
    let (far_left, left, x) = (&row[..n], &row[1..][..n], &row[2..][..n]);
    let (tl, t, tr) = (&above[1..][..n], &above[2..][..n], &above[3..][..n]);
    let tt = &second[2..][..n];
    context.fill(0);
    let inputs = [(left, tl), (tl, t), (t, tr), (far_left, left), (tt, t)];
    for (((a, b), steps), &scale) in inputs.into_iter().zip(&q.steps).zip(&q.scale) {
        match steps.len() {
            0 => {}
            2 => add_steps::<S, 2>(steps, scale, a, b, context),
            4 => add_steps::<S, 4>(steps, scale, a, b, context),
            5 => add_steps::<S, 5>(steps, scale, a, b, context),
            _ => unreachable!("not one of the encoder's tables"),
        }
    }
    let shift = 32 - bits;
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
