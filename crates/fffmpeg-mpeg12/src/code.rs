//! Coding one frame: the choice of the prediction, and the slices.
use crate::bits::Writer;
use crate::dct;
use crate::header::{Picture, Scan, Sequence, FRAME};
use crate::motion::{Block16, Search};
use crate::simd::{sad, Cpu, Native};
use crate::slice::{bands, saturate, shifts, Band, Job, Mode, Planes};
use crate::tables::*;
use rayon::prelude::*;
use std::sync::LazyLock;

/// Codes by run and level, with a place for the sign: `code << 8 | length`, 0 if there is none.
struct Codes([[u32; 64]; 32]);

static CODES: LazyLock<[Codes; 2]> = LazyLock::new(|| {
    [&COEFFICIENTS_ZERO, &COEFFICIENTS_ONE].map(|list| {
        let mut t = Codes([[0; 64]; 32]);
        for &(code, len, run, level) in list {
            t.0[usize::from(run)][usize::from(level)] = u32::from(code) << 9 | u32::from(len + 1);
        }
        t
    })
});

/// How a macroblock is predicted.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Choice {
    pub intra: bool,
    /// Luma alone has nothing to do with the reference.
    pub strange: bool,
    pub mode: Mode,
    /// [`FORWARD`], [`BACKWARD`] or both.
    pub dirs: u8,
    /// `[first or second][forward or backward]`
    pub mv: [[[i32; 2]; 2]; 2],
    pub select: [[usize; 2]; 2],
}

/// What another picture found, and how many pictures it is behind its references (a negative
/// number if it comes before).
#[derive(Default)]
pub(crate) struct Found {
    pub choices: Vec<Choice>,
    pub apart: [i64; 2],
}

/// A vector for `now` pictures from one for `then`, in 256ths.
fn stretch(now: i64, then: i64) -> i32 {
    if then == 0 {
        0
    } else {
        (now * 256 / then).clamp(-2048, 2048) as i32
    }
}

const INTRA_CHOICE: Choice =
    Choice { intra: true, strange: true, mode: Mode::Whole, dirs: 0, mv: [[[0; 2]; 2]; 2], select: [[0; 2]; 2] };

/// What the coding of a frame needs besides [`Job`].
#[derive(Clone, Copy)]
pub(crate) struct Settings {
    /// quantiser_scale_code.
    pub quantiser: u8,
    /// What is added before a level is cut off: in intra blocks and in others.
    pub rounding: [f32; 2],
    /// Search field vectors and choose the field DCT where they are better.
    pub fields: bool,
    /// The farthest vectors in half samples.
    pub reach: [i32; 2],
    /// Whether anybody wants to know the variance that [`plan`] finds.
    pub variance: bool,
    pub parallel: bool,
}

pub(crate) struct Coded {
    /// The slices, and how many of their bits are for coefficients.
    pub data: Vec<u8>,
    pub texture: u64,
    pub picture: Picture,
    pub choices: Vec<Choice>,
    pub recon: Planes,
}

/// The prediction of every macroblock of `source`, coded as `pic`, and what is left of the
/// luma after it: the sum of the variances of the macroblocks. `before` are the last picture
/// of its kind and the last reference picture, whose vectors are a good place to begin the
/// search; `apart` is how far this one is from its references. (The variance is 0
/// if [`Settings::variance`] does not ask for it.)
pub(crate) fn plan(
    seq: &Sequence,
    pic: &Picture,
    matrices: &Scan,
    source: &Planes,
    refs: [Option<&Planes>; 2],
    before: [&Found; 2],
    apart: [i64; 2],
    set: &Settings,
) -> (Vec<Choice>, f64) {
    let (across, down) = seq.blocks();
    let job = Job { seq, pic, scan: matrices, refs, partner: None, across, down };
    let by = before.map(|f| [0, 1].map(|s| f.apart.map(|then| stretch(apart[s], then))));
    let rows = |row| {
        let c = Chooser { job: &job, source, before, by, set, row };
        if pic.kind == 1 {
            let left = match set.variance {
                true => (0..across).map(|x| c.left_over(x, &INTRA_CHOICE)).sum::<f64>(),
                false => 0.0,
            };
            (vec![INTRA_CHOICE; across], left)
        } else {
            c.run()
        }
    };
    let rows: Vec<(Vec<Choice>, f64)> =
        if set.parallel { (0..down).into_par_iter().map(rows).collect() } else { (0..down).map(rows).collect() };
    let left = rows.iter().map(|r| r.1).sum();
    (rows.into_iter().flat_map(|r| r.0).collect(), left)
}

/// Code `source` as the picture `pic` says, predicted as [`plan`] found; `recon` is room for
/// what a decoder makes of it.
#[allow(clippy::too_many_arguments)]
pub(crate) fn frame(
    seq: &Sequence,
    pic: &Picture,
    matrices: &Scan,
    source: &Planes,
    refs: [Option<&Planes>; 2],
    choices: Vec<Choice>,
    set: &Settings,
    mut recon: Planes,
) -> Coded {
    let (across, down) = seq.blocks();
    let mut pic = *pic;
    let codes = f_codes(seq.mpeg2, pic.kind, &choices);
    pic.f_code = codes;
    let job = Job { seq, pic: &pic, scan: matrices, refs, partner: None, across, down };
    let mut done = vec![false; across * down];
    let coder = Coder::new(&job, source, set);
    let one = |mut band: Band| {
        let at = band.first * across;
        coder.row(&mut band, &choices[at..at + across])
    };
    let work = bands(&mut recon, &mut done, across, 1, seq.chroma, FRAME);
    let slices: Vec<(Vec<u8>, u64)> =
        if set.parallel { work.into_par_iter().map(one).collect() } else { work.into_iter().map(one).collect() };
    let texture = slices.iter().map(|s| s.1).sum();
    let mut data = Vec::with_capacity(slices.iter().map(|s| s.0.len()).sum());
    slices.iter().for_each(|s| data.extend_from_slice(&s.0));
    Coded { data, texture, picture: pic, choices, recon }
}

/// The smallest f_code that reaches every vector.
fn f_codes(mpeg2: bool, kind: u8, choices: &[Choice]) -> [[u8; 2]; 2] {
    let mut far = [[1i32; 2]; 2];
    for c in choices.iter().filter(|c| !c.intra) {
        for (s, flag) in [(0, FORWARD), (1, BACKWARD)] {
            if c.dirs & flag == 0 {
                continue;
            }
            for r in 0..1 + usize::from(c.mode == Mode::Two) {
                for t in 0..2 {
                    // (the predictor of a field vector is kept with twice its height)
                    let v = c.mv[r][s][t] * if c.mode == Mode::Two && t == 1 { 2 } else { 1 };
                    far[s][t] = far[s][t].max(if v < 0 { -v } else { v + 1 });
                }
            }
        }
    }
    let code = |far: i32| (1..9).find(|f| far <= 16 << (f - 1)).unwrap_or(9) as u8;
    let mut codes = far.map(|f| f.map(code));
    if !mpeg2 {
        codes = codes.map(|c| [c[0].max(c[1]); 2]);
    }
    for (s, c) in codes.iter_mut().enumerate() {
        if usize::from(kind) < s + 2 {
            *c = [15; 2];
        }
    }
    codes
}

struct Chooser<'a> {
    job: &'a Job<'a>,
    source: &'a Planes,
    before: [&'a Found; 2],
    /// `[which of these][for forward or backward][from its forward or backward one]`: what to
    /// multiply its vectors with, in 256ths.
    by: [[[i32; 2]; 2]; 2],
    set: &'a Settings,
    row: usize,
}

impl Chooser<'_> {
    fn run(&self) -> (Vec<Choice>, f64) {
        #[cfg(target_arch = "x86_64")]
        if crate::wide() {
            #[allow(unsafe_code)]
            // SAFETY: the processor has what `run_wide` is compiled for.
            return unsafe { self.run_wide() };
        }
        self.run_on::<false>()
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    fn run_wide(&self) -> (Vec<Choice>, f64) {
        self.run_on::<true>()
    }

    /// `WIDE` promises what `run_wide` is compiled for. (Whatever is called from here has to be
    /// inlined or to have a wide form of its own: a function or closure that is not inlined is
    /// compiled for any processor.)
    #[inline(always)]
    fn run_on<const WIDE: bool>(&self) -> (Vec<Choice>, f64) {
        let across = self.job.across;
        let mut out: Vec<Choice> = Vec::with_capacity(across);
        let mut left = [[0; 2]; 2];
        let mut variance = 0.0;
        for x in 0..across {
            let c = self.choose::<WIDE>(x, left, out.last());
            for (s, flag) in [(0, FORWARD), (1, BACKWARD)] {
                if c.intra {
                    left[s] = [0, 0];
                } else if c.dirs & flag != 0 {
                    left[s] = c.mv[0][s];
                    if c.mode == Mode::Two {
                        left[s][1] *= 2;
                    }
                }
            }
            if self.set.variance {
                variance += self.left_over(x, &c);
            }
            out.push(c);
        }
        (out, variance)
    }

    /// The variance of the macroblock, less its prediction.
    #[inline(always)]
    fn left_over(&self, x: usize, c: &Choice) -> f64 {
        let pitch = self.source.stride[0];
        let block = &self.source.data[0][self.row * 16 * pitch + x * 16..];
        let mut patch: Block16 = [0; 256];
        if !c.intra {
            let (px, py) = (x as i32 * 32, self.row as i32 * 32);
            let mut second = false;
            for s in (0..2).filter(|s| c.dirs & [FORWARD, BACKWARD][*s] != 0) {
                let Some(r) = self.job.refs[s] else { continue };
                if c.mode == Mode::Two {
                    for f in 0..2 {
                        let v = c.mv[f][s];
                        let from = r.source(0).field(c.select[f][s]);
                        crate::mc::predict(from, px + v[0], py / 2 + v[1], 16, 8, &mut patch[f * 16..], 32, second);
                    }
                } else {
                    let v = c.mv[0][s];
                    crate::mc::predict(r.source(0), px + v[0], py + v[1], 16, 16, &mut patch, 16, second);
                }
                second = true;
            }
        }
        let (sum, squares) = crate::simd::sum_and_squares(block, pitch, &patch, 16);
        let mean = f64::from(sum) / 256.0;
        // (the mean of a prediction's error has to be coded as well)
        f64::from(squares) / 256.0 - if c.intra { mean * mean } else { 0.0 }
    }

    #[inline(always)]
    fn choose<const WIDE: bool>(&self, x: usize, left: [[i32; 2]; 2], last: Option<&Choice>) -> Choice {
        let (across, down) = (self.job.across, self.job.down);
        let pitch = self.source.stride[0];
        let block = &self.source.data[0][self.row * 16 * pitch + x * 16..];
        let price = u32::from(self.set.quantiser) * if self.job.pic.coarse { 10 } else { 20 };
        // what was found here and around in the picture before
        let mut near: [[[i32; 2]; 7]; 2] = [[[0; 2]; 7]; 2];
        let around = [(0, 0i32, 0i32), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0, -1, 0), (0, 0, -1)];
        for (s, near) in near.iter_mut().enumerate() {
            near[0] = left[s];
            for (n, (which, dx, dy)) in near[1..].iter_mut().zip(around) {
                let (a, b) = (x as i32 + dx, self.row as i32 + dy);
                if a >= 0 && b >= 0 && (a as usize) < across && (b as usize) < down {
                    if let Some(c) = self.before[which].choices.get(b as usize * across + a as usize) {
                        // (from the other direction if it has none in this one)
                        let own = if c.dirs & [FORWARD, BACKWARD][s] != 0 { s } else { 1 - s };
                        let by = self.by[which][s][own];
                        *n = c.mv[0][own].map(|v| (v * by + 128) >> 8);
                        if c.mode == Mode::Two {
                            n[1] *= 2;
                        }
                    }
                }
            }
        }
        let search = |s: usize, field: Option<(usize, usize)>, more: &[[i32; 2]]| {
            let from = self.job.refs[s].map(|r| r.source(0))?;
            // `field`: which one is coded, and from which
            let (from, block, pitch, h, y) = match field {
                None => (from, block, pitch, 16, self.row * 16),
                Some((mine, other)) => (from.field(other), &block[mine * pitch..], pitch * 2, 8, self.row * 8),
            };
            let mut near = left[s];
            let mut reach = self.set.reach;
            if field.is_some() {
                near[1] /= 2;
                reach[1] /= 2;
            }
            let search = Search { from, block, pitch, x: x as i32 * 16, y: y as i32, h, reach, price, near };
            let (v, cost) = search.best::<WIDE>(more);
            Some((v, cost, search.rate(v)))
        };
        let mut best = Choice { intra: true, ..Default::default() };
        let mut cost = u32::MAX;
        let bidirectional = self.job.pic.kind == 3;
        // (a macroblock that goes on like the last one may cost nothing)
        let extra = |dirs: u8| match (bidirectional, last) {
            (true, Some(l)) if !l.intra && l.dirs == dirs => 0,
            (true, _) => (2 * price) >> 4,
            _ => 0,
        };
        let mut found = [None, None];
        for s in 0..1 + usize::from(bidirectional) {
            found[s] = search(s, None, &near[s]);
            if let Some((v, c, _)) = found[s] {
                let dirs = [FORWARD, BACKWARD][s];
                let c = c + extra(dirs);
                if c < cost {
                    let mut mv = [[[0; 2]; 2]; 2];
                    mv[0][s] = v;
                    (best, cost) = (Choice { intra: false, dirs, mv, ..Default::default() }, c);
                }
            }
        }
        // the vectors come from luma alone, but the choice is between all samples
        let mut colour = 0;
        if let [Some((f, cf, rf)), Some((b, cb, rb))] = found {
            let v = [f, b];
            let (cf, cb) = (cf + extra(FORWARD), cb + extra(BACKWARD));
            let one = |s: usize| {
                let mut mv = [[[0; 2]; 2]; 2];
                mv[0][s] = v[s];
                Choice { intra: false, dirs: [FORWARD, BACKWARD][s], mv, ..Default::default() }
            };
            // the likelier one first: chroma is looked at only where it can make a difference
            let first = usize::from(cb < cf);
            let mut patches = [[0; 256]; 2];
            patches[first] = self.chroma_patch(x, first, v[first]);
            (best, cost, colour) = (one(first), cf.min(cb), self.chroma(x, &patches[first]));
            let second = 1 - first;
            let mut known = false;
            let c = cf.max(cb);
            if c < cost + colour {
                patches[second] = self.chroma_patch(x, second, v[second]);
                known = true;
                let k = self.chroma(x, &patches[second]);
                if c + k < cost + colour {
                    (best, cost, colour) = (one(second), c, k);
                }
            }
            let mut patch: Block16 = [0; 256];
            let (px, py) = (x as i32 * 32, self.row as i32 * 32);
            for (s, v, average) in [(0, f, false), (1, b, true)] {
                if let Some(r) = self.job.refs[s] {
                    crate::mc::predict(r.source(0), px + v[0], py + v[1], 16, 16, &mut patch, 16, average);
                }
            }
            // the vectors cost what they cost alone
            let dirs = FORWARD | BACKWARD;
            let rates = rf + rb + extra(dirs);
            let most = (cost + colour).saturating_sub(rates);
            let c = rates + sad::<false, false>(block, pitch, &patch, 16, 16, most);
            if c < cost + colour {
                if !known {
                    patches[second] = self.chroma_patch(x, second, v[second]);
                }
                let [mut p, q] = patches;
                crate::simd::average(&mut p, &q);
                let k = self.chroma(x, &p);
                if c + k < cost + colour {
                    (best, cost, colour) = (Choice { intra: false, dirs, mv: [v; 2], ..Default::default() }, c, k);
                }
            }
        } else if !best.intra {
            let s = usize::from(best.dirs == BACKWARD);
            colour = self.chroma(x, &self.chroma_patch(x, s, best.mv[0][s]));
        }
        if self.set.fields {
            for s in 0..1 + usize::from(bidirectional) {
                let whole = found[s].map_or([0, 0], |f| f.0);
                let mut c = Choice { mode: Mode::Two, dirs: [FORWARD, BACKWARD][s], ..Default::default() };
                let mut sum = extra(0) + ((4 * price) >> 4);
                for mine in 0..2 {
                    let hint = [[whole[0], whole[1] / 2]];
                    let tries =
                        [0, 1].map(|other| search(s, Some((mine, other)), &hint).map(|(v, c, _)| (c, v, other)));
                    if let Some((cost, v, other)) = tries.into_iter().flatten().min() {
                        sum += cost;
                        c.mv[mine][s] = v;
                        c.select[mine][s] = other;
                    }
                }
                if sum < cost {
                    (best, cost) = (c, sum);
                }
            }
        }
        let own = (40 * price) >> 4;
        let (luma, cost) = (cost, cost.saturating_add(colour));
        if cost >= own {
            let flat = flatness(block, pitch) + own;
            best.strange = flat <= luma;
            if flat <= cost && flat + self.chroma_flatness(x) <= cost {
                best = Choice { intra: true, strange: best.strange, ..Default::default() };
            }
        }
        best
    }

    /// Both blocks of chroma as [`Choice::mv`] `v` takes them from reference `s`, side by side.
    #[inline(always)]
    fn chroma_patch(&self, x: usize, s: usize, v: [i32; 2]) -> Block16 {
        let mut patch: Block16 = [0; 256];
        let (sx, sy) = shifts(self.job.seq.chroma);
        let v = [v[0] / (1 << sx), v[1] / (1 << sy)];
        let (px, py) = ((x as i32 * 32) >> sx, (self.row as i32 * 32) >> sy);
        if let Some(r) = self.job.refs[s] {
            crate::mc::chroma_lines(r, (px + v[0], py + v[1]), 8 >> sy, &mut patch);
        }
        patch
    }

    /// The planes of chroma from the macroblock on, the distance of their lines and its height.
    #[inline(always)]
    fn chroma_source(&self, x: usize) -> (&[u8], &[u8], usize, usize) {
        let (_, sy) = shifts(self.job.seq.chroma);
        let (pitch, h) = (self.source.stride[1], 16 >> sy);
        let at = self.row * h * pitch + x * 8;
        (&self.source.data[1][at..], &self.source.data[2][at..], pitch, h)
    }

    /// The differences of chroma from what [`Self::chroma_patch`] gave.
    #[inline(always)]
    fn chroma(&self, x: usize, patch: &Block16) -> u32 {
        let (u, v, pitch, h) = self.chroma_source(x);
        // (every other line will do)
        crate::simd::sad_beside(u, v, pitch * 2, patch, h / 2) * 2
    }

    /// As [`flatness`], for chroma.
    #[inline(always)]
    fn chroma_flatness(&self, x: usize) -> u32 {
        let (u, v, pitch, h) = self.chroma_source(x);
        let mut total = 0;
        for y in (0..h).step_by(8) {
            let [u, v] = [&u[y * pitch..], &v[y * pitch..]];
            let (a, b) = crate::simd::sums_beside(u, v, pitch);
            let mean = |sum: u32| ((sum + 32) >> 6) as u8;
            let mut patch: Block16 = [mean(b); 256];
            patch.chunks_exact_mut(16).for_each(|l| l[..8].fill(mean(a)));
            total += crate::simd::sad_beside(u, v, pitch, &patch, 8);
        }
        total
    }
}

/// The differences from the mean of each 8x8 block: what an intra macroblock has to code.
#[inline(always)]
fn flatness(block: &[u8], pitch: usize) -> u32 {
    let mut total = 0;
    for half in [block, &block[pitch * 8..]] {
        let (left, right) = crate::simd::sums_from(half, pitch, 0, 0);
        let mean = |sum: u32| ((sum + 32) >> 6) as u8;
        let (left, right) = crate::simd::sums_from(half, pitch, mean(left), mean(right));
        total += left + right;
    }
    total
}

/// A block after the quantisation.
struct Levels {
    /// The coefficients as [`dct::fdct`] gives them.
    coef: [[f32; 8]; 8],
    /// By the place in the block; what [`Levels::set`] does not name is not valid.
    level: [[i16; 8]; 8],
    /// A bit for each level that is not zero, that of the first one in the scan lowest.
    set: u64,
}

struct Coder<'a> {
    job: &'a Job<'a>,
    source: &'a Planes,
    set: &'a Settings,
    /// quantiser_scale.
    scale: i32,
    /// Levels per unit of a coefficient, by its place in a block.
    recip: [[[f32; 8]; 8]; 4],
    most: f32,
    /// Squared differences of a predicted block, luma and chroma, below which every level is
    /// zero: no coefficient is larger than the root of their sum.
    empty: [u32; 2],
    /// The place in the scan by the place in a block.
    order: [u8; 64],
}

struct Memory {
    pmv: [[[i32; 2]; 2]; 2],
    dc: [i32; 3],
    /// Macroblocks that were skipped.
    skipped: usize,
    last: Option<Choice>,
    /// Bits for coefficients.
    texture: u64,
}

impl<'a> Coder<'a> {
    fn new(job: &'a Job<'a>, source: &'a Planes, set: &'a Settings) -> Coder<'a> {
        let code = usize::from(set.quantiser) & 31;
        let scale = if job.pic.coarse { i32::from(COARSE_SCALE[code]) } else { code as i32 * 2 };
        let mut recip = [[[0f32; 8]; 8]; 4];
        let mut order = [0; 64];
        for (w, r) in recip.iter_mut().enumerate() {
            for n in 0..64 {
                let place = usize::from(job.scan.place[n]);
                r[place >> 3][place & 7] = 16.0 * dct::scale(place) / (f32::from(job.scan.weight[w][n]) * scale as f32);
                order[place] = n as u8;
            }
        }
        let empty = [1, 3].map(|w| {
            let least = job.scan.weight[w].iter().min().map_or(0.0, |&w| f32::from(w));
            let first = (1.0 - set.rounding[1]).max(0.0) * least * scale as f32 / 16.0;
            // (a little less, for what the transform's arithmetic adds)
            (first * first * 0.999) as u32
        });
        Coder { job, source, set, scale, empty, recip, most: if job.seq.mpeg2 { 2047.0 } else { 255.0 }, order }
    }

    /// A slice, and how many of its bits are for coefficients.
    fn row(&self, band: &mut Band, choices: &[Choice]) -> (Vec<u8>, u64) {
        #[cfg(target_arch = "x86_64")]
        if crate::wide() {
            #[allow(unsafe_code)]
            // SAFETY: the processor has what `row_wide` is compiled for.
            return unsafe { self.row_wide(band, choices) };
        }
        self.row_on::<Native, false>(band, choices)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    fn row_wide(&self, band: &mut Band, choices: &[Choice]) -> (Vec<u8>, u64) {
        self.row_on::<crate::simd::Avx2, true>(band, choices)
    }

    /// (`WIDE` goes with [`crate::simd::Avx2`].)
    #[inline(always)]
    fn row_on<C: Cpu, const WIDE: bool>(&self, band: &mut Band, choices: &[Choice]) -> (Vec<u8>, u64) {
        let row = band.first;
        let mut w = Writer::default();
        if self.job.seq.tall() {
            w.start_code((row as u8 & 127) + 1);
            w.put((row >> 7) as u32, 3);
        } else {
            w.start_code(row as u8 + 1);
        }
        w.put(u32::from(self.set.quantiser), 5);
        w.put(0, 1);
        let mut m = Memory { pmv: Default::default(), dc: [0; 3], skipped: 0, last: None, texture: 0 };
        self.reset_dc(&mut m);
        let mut levels = [const { Levels { coef: [[0.0; 8]; 8], level: [[0; 8]; 8], set: 0 } }; 12];
        for (x, c) in choices.iter().enumerate() {
            let edge = x == 0 || x + 1 == choices.len();
            self.macroblock::<C, WIDE>(&mut w, &mut m, band, x, c, edge, &mut levels);
        }
        (w.finish(), m.texture)
    }

    fn reset_dc(&self, m: &mut Memory) {
        m.dc = [128 << self.job.pic.dc_precision; 3];
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn macroblock<C: Cpu, const WIDE: bool>(
        &self,
        w: &mut Writer,
        m: &mut Memory,
        band: &mut Band,
        x: usize,
        c: &Choice,
        edge: bool,
        levels: &mut [Levels; 12],
    ) {
        let job = self.job;
        if !c.intra {
            // the prediction goes where the reconstruction will be
            let _ = job.predict::<WIDE>(band, (x, band.first), c.dirs, c.mode, &c.mv, &c.select, [0; 2]);
        }
        let blocks = [6, 8, 12][usize::from(job.seq.chroma) - 1];
        let split = !job.pic.plain && self.field_lines(band, x, c.intra);
        let mut pattern = 0u32;
        for (i, l) in levels.iter_mut().enumerate().take(blocks) {
            let (source, step, pred, pitch) = self.lines(band, x, i, split, c.intra);
            let chroma = usize::from(i >= 4 && job.seq.chroma > 1);
            if !c.intra && crate::simd::squares(source, step, pred, pitch) < self.empty[chroma] {
                l.set = 0;
                continue;
            }
            let rows = Self::residual::<C>(source, step, pred, pitch);
            self.quantise::<C>(dct::fdct::<C>(rows), i, c.intra, l);
            if c.intra || l.set != 0 {
                pattern |= 0x800 >> i;
            }
        }
        // may it be left out?
        if !c.intra && pattern == 0 && !edge {
            let same = if job.pic.kind == 2 {
                c.mode == Mode::Whole && c.mv[0][0] == [0, 0]
            } else {
                m.last.is_some_and(|l| !l.intra && l.dirs == c.dirs)
                    && c.mode == Mode::Whole
                    && [(0, FORWARD), (1, BACKWARD)].iter().all(|&(s, f)| c.dirs & f == 0 || c.mv[0][s] == m.pmv[0][s])
            };
            if same {
                m.skipped += 1;
                self.reset_dc(m);
                if job.pic.kind == 2 {
                    m.pmv = Default::default();
                }
                return;
            }
        }
        let mut n = m.skipped + 1;
        while n > 33 {
            w.put(0b00000001000, 11);
            n -= 33;
        }
        put(w, ADDRESS_INCREMENT[n - 1]);
        m.skipped = 0;
        // a P macroblock without a vector has to have coefficients
        let still = job.pic.kind == 2 && c.mode == Mode::Whole && c.mv[0][0] == [0, 0] && pattern != 0;
        let flags =
            if c.intra { INTRA } else { (if still { 0 } else { c.dirs }) | if pattern != 0 { PATTERN } else { 0 } };
        let types: &[(u16, u8, u8)] = match job.pic.kind {
            1 => &TYPE_I,
            2 => &TYPE_P,
            _ => &TYPE_B,
        };
        if let Some(t) = types.iter().find(|t| t.2 == flags) {
            put(w, (t.0, t.1));
        }
        let moves = flags & (FORWARD | BACKWARD) != 0;
        if !job.pic.plain {
            if moves {
                w.put(if c.mode == Mode::Two { 1 } else { 2 }, 2);
            }
            if flags & (INTRA | PATTERN) != 0 {
                w.put(u32::from(split), 1);
            }
        }
        if moves {
            for (s, flag) in [(0, FORWARD), (1, BACKWARD)] {
                if flags & flag == 0 {
                    continue;
                }
                let two = c.mode == Mode::Two;
                for r in 0..1 + usize::from(two) {
                    if two {
                        w.put(c.select[r][s] as u32, 1);
                    }
                    self.vector(w, m, r, s, c.mv[r][s], two);
                }
                if !two {
                    m.pmv[1][s] = m.pmv[0][s];
                }
            }
        } else {
            m.pmv = Default::default();
        }
        if !c.intra {
            self.reset_dc(m);
            if pattern != 0 {
                put(w, BLOCK_PATTERN[(pattern >> 6) as usize & 63]);
                match blocks {
                    8 => w.put((pattern >> 4) & 3, 2),
                    12 => w.put(pattern & 63, 6),
                    _ => {}
                }
            }
        }
        for (i, l) in levels.iter().enumerate().take(blocks) {
            if pattern & (0x800 >> i) != 0 {
                self.block(w, m, i, l, c.intra);
                self.rebuild::<C>(band, x, i, split, l, c.intra);
            }
        }
        m.last = Some(*c);
    }

    /// Where block `i` lies in the planes of a band, and the distance of its lines.
    #[inline(always)]
    fn place(&self, stride: [usize; 3], x: usize, i: usize, split: bool) -> (usize, usize, usize) {
        let (p, bx, lower) = match i {
            0..=3 => (0, (i & 1) * 8, i >> 1),
            _ => (1 + (i & 1), ((i - 4) >> 2) * 8, ((i - 4) >> 1) & 1),
        };
        let (sx, sy) = if p == 0 { (0, 0) } else { shifts(self.job.seq.chroma) };
        let split = split && sy == 0;
        let line = if split { lower } else { lower * 8 };
        (p, line * stride[p] + ((x * 16) >> sx) + bx, if split { stride[p] * 2 } else { stride[p] })
    }

    /// Block `i` in the source and its prediction, with the distances of their lines.
    #[inline(always)]
    fn lines<'b>(
        &'b self,
        band: &'b Band,
        x: usize,
        i: usize,
        split: bool,
        intra: bool,
    ) -> (&'b [u8], usize, &'b [u8], usize) {
        let (p, from, step) = self.place(band.stride, x, i, split);
        let (_, sy) = if p == 0 { (0, 0) } else { shifts(self.job.seq.chroma) };
        let base = ((band.first * 16) >> sy) * band.stride[p];
        let source = &self.source.data[p][base + from..];
        let (pred, pitch) = if intra { (&[0; 8][..], 0) } else { (&band.planes[p][from..], step) };
        (source, step, pred, pitch)
    }

    /// The rows of a block less their prediction.
    #[inline(always)]
    fn residual<C: Cpu>(source: &[u8], step: usize, pred: &[u8], pitch: usize) -> [C::F; 8] {
        assert!(step < 1 << 24 && source.len() >= step * 7 + 8 && pred.len() >= pitch * 7 + 8);
        let (source, pred) = (source.as_ptr(), pred.as_ptr());
        let mut rows = [C::splat(0.0); 8];
        for (y, row) in rows.iter_mut().enumerate() {
            #[allow(unsafe_code)]
            // SAFETY: `y` is up to 7: the lengths are checked above.
            unsafe {
                *row = C::difference(source.add(y * step), pred.add(y * pitch));
            }
        }
        rows
    }

    /// Are the lines of a field more alike than those of the frame?
    fn field_lines(&self, band: &Band, x: usize, intra: bool) -> bool {
        let stride = band.stride[0];
        let source = &self.source.data[0][band.first * 16 * stride + x * 16..];
        let pred = &band.planes[0][x * 16..];
        let mut d = [[0i16; 16]; 16];
        for (y, row) in d.iter_mut().enumerate() {
            for (i, o) in row.iter_mut().enumerate() {
                let at = y * stride + i;
                *o = i16::from(source[at]) - if intra { 0 } else { i16::from(pred[at]) };
            }
        }
        let change = |step: usize| -> u32 {
            let pairs = (0..16 - step).filter(|y| step == 2 || y % 8 != 7);
            pairs.map(|y| d[y].iter().zip(&d[y + step]).map(|(a, b)| u32::from(a.abs_diff(*b))).sum::<u32>()).sum()
        };
        change(2) < change(1)
    }

    #[inline(always)]
    fn quantise<C: Cpu>(&self, coef: [C::F; 8], i: usize, intra: bool, out: &mut Levels) {
        let chroma = i >= 4 && self.job.seq.chroma > 1;
        let recip = &self.recip[usize::from(!intra) + if chroma { 2 } else { 0 }];
        let bias = C::splat(self.set.rounding[usize::from(!intra)]);
        let most = C::splat(self.most);
        let mut q = [C::quantise(coef[0], C::load(&recip[0]), bias, most); 8];
        for k in 1..8 {
            q[k] = C::quantise(coef[k], C::load(&recip[k]), bias, most);
        }
        let mut left = C::occupied(q);
        out.set = 0;
        if left != 0 {
            for k in 0..8 {
                out.level[k] = C::levels(q[k]);
            }
            while left != 0 {
                let place = left.trailing_zeros() as usize;
                left &= left - 1;
                out.set |= 1 << (self.order[place] & 63);
            }
            if !intra {
                for k in 0..8 {
                    out.coef[k] = C::store(coef[k]);
                }
                self.thin(out, recip);
            }
        }
        if intra {
            let precision = self.job.pic.dc_precision;
            let step = (8 >> precision) as f32;
            let dc = C::store(coef[0])[0] * dct::scale(0);
            out.level[0][0] = (dc / step + 0.5).clamp(0.0, ((256 << precision) - 1) as f32) as i16;
            out.set |= 1;
        }
    }

    /// Leave out the coefficients at the end that cost more than they gain.
    #[inline(always)]
    fn thin(&self, l: &mut Levels, recip: &[[f32; 8]; 8]) {
        let codes = &CODES[0].0;
        // the price of a bit in squared differences
        let price = (self.scale * self.scale) as f32 * 0.12;
        while l.set != 0 {
            let last = l.set.ilog2() as usize;
            let rest = l.set & !(1 << last);
            let first = rest == 0;
            let run = if first { last } else { last - 1 - rest.ilog2() as usize };
            let place = usize::from(self.job.scan.place[last]) & 63;
            let level = usize::from(l.level[place >> 3][place & 7].unsigned_abs());
            if level > 2 {
                return;
            }
            let bits = match codes[run.min(31)][level] & 255 {
                _ if first && run == 0 && level == 1 => 2,
                0 => 24,
                n => n,
            };
            let (coef, recip) = (l.coef[place >> 3][place & 7], recip[place >> 3][place & 7]);
            let scale = dct::scale(place);
            let (coef, error) = (coef * scale, (coef.abs() - (level as f32 + 0.5) / recip) * scale);
            // (a block that stays empty also saves its end and a part of the pattern)
            if coef * coef - error * error > price * (bits + if first { 4 } else { 0 }) as f32 {
                return;
            }
            l.set = rest;
        }
    }

    #[inline(always)]
    fn block(&self, w: &mut Writer, m: &mut Memory, i: usize, l: &Levels, intra: bool) {
        let one = intra && self.job.pic.intra_vlc;
        let codes = &CODES[usize::from(one)].0;
        // the levels that are left, from the first one that can come
        let (mut left, mut next) = (l.set, 0);
        if intra {
            let plane = if i < 4 { 0 } else { 1 + (i & 1) };
            let d = i32::from(l.level[0][0]) - m.dc[plane];
            m.dc[plane] = i32::from(l.level[0][0]);
            let size = 32 - d.unsigned_abs().leading_zeros();
            put(w, if plane == 0 { DC_SIZE_LUMA } else { DC_SIZE_CHROMA }[size as usize]);
            if size > 0 {
                w.put(if d > 0 { d } else { d + (1 << size) - 1 } as u32, size);
            }
            (left, next) = (left & !1, 1);
        } else if left & 1 != 0 && l.level[0][0].unsigned_abs() == 1 {
            // the first coefficient of a block has a code of its own
            w.put(0b10 | u32::from(l.level[0][0] < 0), 2);
            (left, next) = (left & !1, 1);
        }
        // (64 of the longest codes, 28 bits, and the end)
        let before = w.len();
        let (mut pen, out, mut at) = w.lend(240);
        let mpeg2 = self.job.seq.mpeg2;
        while left != 0 {
            let n = left.trailing_zeros() as usize;
            left &= left - 1;
            let place = usize::from(self.job.scan.place[n]) & 63;
            let (run, v) = (n - next, l.level[place >> 3][place & 7]);
            next = n + 1;
            let (size, sign) = (usize::from(v.unsigned_abs()), u32::from(v < 0));
            let code = if run < 32 && size < 64 { codes[run][size] } else { 0 };
            if code == 0 {
                let escape = (u32::from(ESCAPE.0) << 6 | run as u32, u32::from(ESCAPE.1) + 6);
                pen.put(out, &mut at, escape.0, escape.1);
                let (bits, count) = match mpeg2 {
                    true => (v as u32 & 0xfff, 12),
                    false if size < 128 => (v as u32 & 0xff, 8),
                    false => (sign << 15 | (v as u32 & 0xff), 16),
                };
                pen.put(out, &mut at, bits, count);
                continue;
            }
            pen.put(out, &mut at, code >> 8 | sign, code & 255);
        }
        let end = END[usize::from(one)];
        pen.put(out, &mut at, u32::from(end.0), u32::from(end.1));
        w.back(pen, at);
        m.texture += w.len() - before;
    }

    fn vector(&self, w: &mut Writer, m: &mut Memory, r: usize, s: usize, v: [i32; 2], two: bool) {
        for t in 0..2 {
            let size = u32::from(self.job.pic.f_code[s][t]) - 1;
            let halve = two && t == 1;
            let before = if halve { m.pmv[r][s][t] >> 1 } else { m.pmv[r][s][t] };
            m.pmv[r][s][t] = if halve { v[t] * 2 } else { v[t] };
            let unused = 32 - (5 + size);
            let d = (v[t] - before) << unused >> unused;
            if d == 0 || size == 0 {
                put(w, MOTION_CODE[(d + 16) as usize]);
                continue;
            }
            let rest = d.unsigned_abs() - 1;
            let code = (rest >> size) as i32 + 1;
            put(w, MOTION_CODE[(16 + if d < 0 { -code } else { code }) as usize]);
            w.put(rest & ((1 << size) - 1), size);
        }
    }

    /// What a decoder makes of the block.
    #[inline(always)]
    fn rebuild<C: Cpu>(&self, band: &mut Band, x: usize, i: usize, split: bool, l: &Levels, intra: bool) {
        let mpeg2 = self.job.seq.mpeg2;
        let chroma = i >= 4 && self.job.seq.chroma > 1;
        let weight = &self.job.scan.weight[usize::from(!intra) + if chroma { 2 } else { 0 }];
        let mut block = [0i16; 64];
        let (mut sum, mut left, mut places) = (0, l.set, 0);
        if intra {
            sum = i32::from(l.level[0][0]) << (3 - self.job.pic.dc_precision);
            block[0] = sum as i16;
            left &= !1;
        }
        while left != 0 {
            let n = left.trailing_zeros() as usize;
            left &= left - 1;
            let place = usize::from(self.job.scan.place[n]) & 63;
            let v = i32::from(l.level[place >> 3][place & 7]);
            let twice = v.abs() * 2 + i32::from(!intra);
            let r = saturate(mpeg2, (twice * i32::from(weight[n]) * self.scale) >> 5, v >> 31);
            block[place] = r as i16;
            places |= place as u32;
            sum ^= r;
        }
        if mpeg2 && sum & 1 == 0 {
            block[63] ^= 1;
        }
        let (p, from, step) = self.place(band.stride, x, i, split);
        let out = &mut band.planes[p][from..];
        if intra {
            C::reconstruct::<false>(&block, places, out, step);
        } else {
            C::reconstruct::<true>(&block, places, out, step);
        }
    }
}

#[inline(always)]
fn put(w: &mut Writer, code: (u16, u8)) {
    w.put(u32::from(code.0), u32::from(code.1));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vectors_go_with_the_distance() {
        // the second of two B pictures, from the first one and from the picture shown next
        assert_eq!((stretch(2, 1), stretch(-1, 3), stretch(5, 0)), (512, -85, 0));
        let to = |v: i32, by: i32| (v * by + 128) >> 8;
        assert_eq!((to(-34, stretch(2, 1)), to(-102, stretch(-1, 3))), (-68, 34));
    }

    #[test]
    fn chroma_is_seen() {
        let mut s = 1u32;
        let mut next = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 24) as u8
        };
        let (u, v): (Vec<u8>, Vec<u8>) = (0..19 * 16).map(|_| (next(), next())).unzip();
        let mut patch = [0u8; 256];
        patch.iter_mut().for_each(|p| *p = next());
        for h in [8, 16] {
            let right = (0..h).flat_map(|y| (0..8).map(move |x| (y, x))).map(|(y, x)| {
                let at = |a: &[u8], i: usize| u32::from(a[y * 19 + x].abs_diff(patch[y * 16 + i]));
                at(&u, x) + at(&v, x + 8)
            });
            assert_eq!(crate::simd::sad_beside(&u, &v, 19, &patch, h), right.sum::<u32>());
        }
        let sum = |a: &[u8]| (0..64).map(|i| u32::from(a[i / 8 * 19 + i % 8])).sum::<u32>();
        assert_eq!(crate::simd::sums_beside(&u, &v, 19), (sum(&u), sum(&v)));
        let (mut mean, old) = (patch, patch);
        let other = std::array::from_fn(|i| old[255 - i]);
        crate::simd::average(&mut mean, &other);
        assert!((0..256).all(|i| mean[i] == ((u32::from(old[i]) + u32::from(other[i])).div_ceil(2)) as u8));
    }
}
