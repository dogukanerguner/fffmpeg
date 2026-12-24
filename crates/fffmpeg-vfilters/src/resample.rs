//! Separable polyphase image resampler.
//!
//! For every axis a table of integer (14-bit) coefficients is precomputed; when
//! downscaling the kernel is widened by the scale ratio (proper anti-aliasing).
//!
//! Common ratios (2/3, 3/2, 1/2, 2, 3/4, 4/3 ...) of 8-bit planes take the periodic
//! SIMD path of [`crate::fast`]; what follows describes the generic path.
//!
//! All planes of a picture are cut into small row bands that are scaled in parallel.
//! The cheap vertical pass runs in 16-bit lanes; the horizontal pass (a per-pixel dot
//! product) is the expensive one, so the pass order is chosen to run it on as few rows
//! as possible: vertical first when shrinking (each output row is then independent and
//! its intermediate row stays in L1), horizontal first in bands when enlarging.
use crate::fast::PeriodicH;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

/// Coefficient precision of the integer path.
const COEF_BITS: u32 = 14;
const COEF_ONE: i32 = 1 << COEF_BITS;

/// Resampling kernels (ffmpeg `flags=` names).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kernel {
    Nearest,
    Bilinear,
    /// Mitchell–Netravali family with parameters (B, C); ffmpeg's default is (0, 0.6).
    Bicubic(f64, f64),
    Area,
    /// Lanczos with `a` lobes (ffmpeg default 3).
    Lanczos(f64),
    Spline,
    Gauss,
    Sinc,
}

impl Kernel {
    pub fn from_name(name: &str) -> Option<Kernel> {
        Some(match name {
            "fast_bilinear" | "bilinear" => Kernel::Bilinear,
            "bicubic" => Kernel::Bicubic(0.0, 0.6),
            "neighbor" | "point" | "nearest" => Kernel::Nearest,
            "area" | "experimental" => Kernel::Area,
            "lanczos" => Kernel::Lanczos(3.0),
            "spline" => Kernel::Spline,
            "gauss" => Kernel::Gauss,
            "sinc" => Kernel::Sinc,
            _ => return None,
        })
    }

    fn radius(self) -> f64 {
        match self {
            Kernel::Nearest | Kernel::Area => 0.5,
            Kernel::Bilinear => 1.0,
            Kernel::Bicubic(..) => 2.0,
            Kernel::Lanczos(a) => a,
            Kernel::Spline => 3.0,
            Kernel::Gauss => 3.0,
            Kernel::Sinc => 8.0,
        }
    }

    fn weight(self, x: f64) -> f64 {
        let x = x.abs();
        let sinc = |v: f64| {
            if v.abs() < 1e-9 {
                1.0
            } else {
                let p = std::f64::consts::PI * v;
                p.sin() / p
            }
        };
        match self {
            Kernel::Nearest | Kernel::Area => (x <= 0.5) as u8 as f64,
            Kernel::Bilinear => (1.0 - x).max(0.0),
            Kernel::Bicubic(b, c) => {
                if x < 1.0 {
                    ((12.0 - 9.0 * b - 6.0 * c) * x * x * x + (-18.0 + 12.0 * b + 6.0 * c) * x * x + (6.0 - 2.0 * b))
                        / 6.0
                } else if x < 2.0 {
                    ((-b - 6.0 * c) * x * x * x
                        + (6.0 * b + 30.0 * c) * x * x
                        + (-12.0 * b - 48.0 * c) * x
                        + (8.0 * b + 24.0 * c))
                        / 6.0
                } else {
                    0.0
                }
            }
            Kernel::Lanczos(a) => {
                if x < a {
                    sinc(x) * sinc(x / a)
                } else {
                    0.0
                }
            }
            Kernel::Spline => {
                // spline36
                if x < 1.0 {
                    ((13.0 / 11.0 * x - 453.0 / 209.0) * x - 3.0 / 209.0) * x + 1.0
                } else if x < 2.0 {
                    let t = x - 1.0;
                    ((-6.0 / 11.0 * t + 270.0 / 209.0) * t - 156.0 / 209.0) * t
                } else if x < 3.0 {
                    let t = x - 2.0;
                    ((1.0 / 11.0 * t - 45.0 / 209.0) * t + 26.0 / 209.0) * t
                } else {
                    0.0
                }
            }
            Kernel::Gauss => (2.0f64).powf(-3.0 * x * x),
            Kernel::Sinc => {
                if x < 8.0 {
                    sinc(x)
                } else {
                    0.0
                }
            }
        }
    }
}

/// Precomputed taps for one axis: output sample `i` is
/// `sum(src[offs[i] + k] * coefs[i * taps + k])`.
#[derive(Clone, Debug)]
pub struct AxisFilter {
    pub taps: usize,
    pub offs: Vec<u32>,
    /// 14-bit fixed point, every row sums to exactly `1 << 14`.
    pub coefs: Vec<i16>,
    /// The same taps as floats (rows sum to 1).
    pub fcoefs: Vec<f32>,
    /// The filter copies samples 1:1.
    pub identity: bool,
}

const PADDED_TAPS: [usize; 9] = [4, 8, 12, 16, 20, 24, 32, 48, 64];

/// Build the taps mapping `src` samples onto `dst` samples.
///
/// `src_pos` / `dst_pos` give the position of the sample centres inside a sample
/// (0.5 = centred, the normal case for both luma and — following swscale's default —
/// chroma planes). `pad` rounds the tap count up to a size with a specialised loop.
pub fn build_axis(src: usize, dst: usize, kernel: Kernel, src_pos: f64, dst_pos: f64, pad: bool) -> AxisFilter {
    let src = src.max(1);
    let dst = dst.max(1);
    let ratio = src as f64 / dst as f64;
    let fs = ratio.max(1.0);
    let last = src as i64 - 1;
    let mut rows: Vec<(usize, Vec<i16>, Vec<f32>)> = Vec::with_capacity(dst);
    let mut max_taps = 1usize;
    let mut identity = src == dst;
    let mut w: Vec<f64> = Vec::new();
    for i in 0..dst {
        let center = (i as f64 + dst_pos) * ratio - src_pos;
        // First tap index and raw weights.
        let (left, n) = match kernel {
            Kernel::Nearest => {
                w.clear();
                w.push(1.0);
                ((center + 0.5).floor() as i64, 1usize)
            }
            Kernel::Area => {
                let lo = center + 0.5 - ratio * 0.5;
                let hi = center + 0.5 + ratio * 0.5;
                let l = lo.floor() as i64;
                let r = (hi - 1e-9).floor() as i64;
                w.clear();
                for j in l..=r.max(l) {
                    let a = (j as f64).max(lo);
                    let b = (j as f64 + 1.0).min(hi);
                    w.push((b - a).max(0.0));
                }
                (l, w.len())
            }
            _ => {
                let rad = kernel.radius() * fs;
                let l = (center - rad).ceil() as i64;
                let r = (center + rad).floor() as i64;
                w.clear();
                for j in l..=r.max(l) {
                    w.push(kernel.weight((j as f64 - center) / fs));
                }
                (l, w.len())
            }
        };
        // Fold taps outside the picture onto the edge samples.
        let lo = left.clamp(0, last);
        let hi = (left + n as i64 - 1).clamp(0, last);
        let mut folded = vec![0f64; (hi - lo + 1) as usize];
        for (k, &wk) in w.iter().enumerate() {
            let j = (left + k as i64).clamp(lo, hi);
            folded[(j - lo) as usize] += wk;
        }
        let mut sum: f64 = folded.iter().sum();
        if sum.abs() < 1e-9 {
            folded.iter_mut().for_each(|v| *v = 0.0);
            let j = ((center + 0.5).floor() as i64).clamp(lo, hi);
            folded[(j - lo) as usize] = 1.0;
            sum = 1.0;
        }
        let mut q: Vec<i32> = folded.iter().map(|v| (*v / sum * COEF_ONE as f64).round() as i32).collect();
        // Make the row sum exact by correcting the largest tap.
        let err = COEF_ONE - q.iter().sum::<i32>();
        if err != 0 {
            let (imax, _) = q.iter().enumerate().max_by_key(|(_, v)| v.abs()).unwrap();
            q[imax] += err;
        }
        // Trim zero taps at both ends.
        let first_nz = q.iter().position(|v| *v != 0).unwrap_or(0);
        let last_nz = q.iter().rposition(|v| *v != 0).unwrap_or(0);
        let qi: Vec<i16> = q[first_nz..=last_nz].iter().map(|v| (*v).clamp(-32768, 32767) as i16).collect();
        // Renormalise the float taps after trimming (in f64, then correct the largest tap).
        let fsum: f64 = folded[first_nz..=last_nz].iter().sum();
        let mut fi: Vec<f32> = folded[first_nz..=last_nz].iter().map(|v| (*v / fsum) as f32).collect();
        let ferr = 1.0 - fi.iter().map(|v| *v as f64).sum::<f64>();
        if let Some(m) = fi.iter_mut().max_by(|a, b| a.abs().total_cmp(&b.abs())) {
            *m = (*m as f64 + ferr) as f32;
        }
        let off = lo as usize + first_nz;
        if !(qi.len() == 1 && off == i) {
            identity = false;
        }
        max_taps = max_taps.max(qi.len());
        rows.push((off, qi, fi));
    }
    let mut taps = max_taps;
    if pad {
        if let Some(&p) = PADDED_TAPS.iter().find(|&&p| p >= max_taps) {
            if p <= src {
                taps = p;
            }
        }
    }
    let taps = taps.min(src).max(1);
    let mut offs = Vec::with_capacity(dst);
    let mut coefs = vec![0i16; dst * taps];
    let mut fcoefs = vec![0f32; dst * taps];
    for (i, (off, qi, fi)) in rows.into_iter().enumerate() {
        let o = off.min(src - taps);
        let shift = off - o;
        coefs[i * taps + shift..i * taps + shift + qi.len()].copy_from_slice(&qi);
        fcoefs[i * taps + shift..i * taps + shift + fi.len()].copy_from_slice(&fi);
        offs.push(o as u32);
    }
    AxisFilter { taps, offs, coefs, fcoefs, identity }
}

/// Input sample of a horizontal pass.
trait Px: Copy + Send + Sync {
    fn w(self) -> i32;
}
impl Px for u8 {
    #[inline(always)]
    fn w(self) -> i32 {
        self as i32
    }
}
impl Px for i16 {
    #[inline(always)]
    fn w(self) -> i32 {
        self as i32
    }
}
/// Output sample of a horizontal pass (saturating store).
trait Clamp: Copy + Send + Sync {
    fn from_i32(v: i32) -> Self;
}
impl Clamp for u8 {
    #[inline(always)]
    fn from_i32(v: i32) -> u8 {
        v.clamp(0, 255) as u8
    }
}
impl Clamp for i16 {
    #[inline(always)]
    fn from_i32(v: i32) -> i16 {
        v.clamp(-32768, 32767) as i16
    }
}

/// Four-lane partial sums of an `N`-tap dot product (`N` a multiple of 4); written so
/// that it compiles to widening SIMD multiplies.
#[inline(always)]
fn lanes<S: Px, const N: usize>(s: &[S], c: &[i16]) -> [i32; 4] {
    let s: &[S; N] = s.try_into().unwrap();
    let c: &[i16; N] = c.try_into().unwrap();
    let mut acc = [0i32; 4];
    let mut k = 0;
    while k < N {
        for j in 0..4 {
            acc[j] += s[k + j].w() * c[k + j] as i32;
        }
        k += 4;
    }
    acc
}

/// Single-channel horizontal pass with `N` taps (`N` a multiple of 4). Four output
/// samples are produced per iteration so the horizontal reductions, rounding and
/// saturation are done as vector operations too.
#[inline(always)]
fn hrow<S: Px, D: Clamp, const N: usize, const SH: u32>(src: &[S], offs: &[u32], coefs: &[i16], dst: &mut [D]) {
    let round = 1i32 << (SH - 1);
    let n = dst.len().min(offs.len());
    let quads = n / 4;
    for ((d, o), c) in dst.chunks_exact_mut(4).zip(offs.chunks_exact(4)).zip(coefs.chunks_exact(4 * N)).take(quads) {
        let o: &[u32; 4] = o.try_into().unwrap();
        let (Some(s0), Some(s1), Some(s2), Some(s3)) = (
            src.get(o[0] as usize..o[0] as usize + N),
            src.get(o[1] as usize..o[1] as usize + N),
            src.get(o[2] as usize..o[2] as usize + N),
            src.get(o[3] as usize..o[3] as usize + N),
        ) else {
            continue;
        };
        let p0 = lanes::<S, N>(s0, &c[0..N]);
        let p1 = lanes::<S, N>(s1, &c[N..2 * N]);
        let p2 = lanes::<S, N>(s2, &c[2 * N..3 * N]);
        let p3 = lanes::<S, N>(s3, &c[3 * N..4 * N]);
        let s01 = [p0[0] + p0[1], p0[2] + p0[3], p1[0] + p1[1], p1[2] + p1[3]];
        let s23 = [p2[0] + p2[1], p2[2] + p2[3], p3[0] + p3[1], p3[2] + p3[3]];
        let r = [s01[0] + s01[1], s01[2] + s01[3], s23[0] + s23[1], s23[2] + s23[3]];
        let mut out = [D::from_i32(0); 4];
        for j in 0..4 {
            out[j] = D::from_i32((r[j] + round) >> SH);
        }
        d.copy_from_slice(&out);
    }
    let done = quads * 4;
    for ((d, &o), c) in dst[done..n].iter_mut().zip(&offs[done..n]).zip(coefs[done * N..].chunks_exact(N)) {
        let Some(s) = src.get(o as usize..o as usize + N) else { continue };
        let a = lanes::<S, N>(s, c);
        *d = D::from_i32(((a[0] + a[1]) + (a[2] + a[3]) + round) >> SH);
    }
}

/// Horizontal pass over `C` interleaved channels.
#[inline(always)]
fn hrowc<S: Px, D: Clamp, const N: usize, const C: usize, const SH: u32>(
    src: &[S],
    offs: &[u32],
    coefs: &[i16],
    dst: &mut [D],
) {
    let round = 1i32 << (SH - 1);
    for ((d, &o), c) in dst.chunks_exact_mut(C).zip(offs).zip(coefs.chunks_exact(N)) {
        let o = o as usize * C;
        let Some(s) = src.get(o..o + N * C) else { continue };
        let c: &[i16; N] = c.try_into().unwrap();
        let mut acc = [round; C];
        for (px, &ck) in s.chunks_exact(C).zip(c.iter()) {
            let px: &[S; C] = px.try_into().unwrap();
            for j in 0..C {
                acc[j] += px[j].w() * ck as i32;
            }
        }
        for j in 0..C {
            d[j] = D::from_i32(acc[j] >> SH);
        }
    }
}

fn hrow_any<S: Px, D: Clamp, const SH: u32>(
    src: &[S],
    ch: usize,
    taps: usize,
    offs: &[u32],
    coefs: &[i16],
    dst: &mut [D],
) {
    let round = 1i32 << (SH - 1);
    for ((d, &o), c) in dst.chunks_exact_mut(ch).zip(offs).zip(coefs.chunks_exact(taps)) {
        let o = o as usize * ch;
        let Some(s) = src.get(o..o + taps * ch) else { continue };
        for (j, dj) in d.iter_mut().enumerate() {
            let mut sum = round;
            for (px, &ck) in s.chunks_exact(ch).zip(c.iter()) {
                sum += px[j].w() * ck as i32;
            }
            *dj = D::from_i32(sum >> SH);
        }
    }
}

/// Horizontal pass dispatcher. `SH` is the right shift applied to the Q14 dot product.
#[inline]
fn hpass<S: Px, D: Clamp, const SH: u32>(f: &AxisFilter, ch: usize, src: &[S], dst: &mut [D]) {
    macro_rules! dispatch {
        ($($n:literal),*) => {
            match (ch, f.taps) {
                $((1, $n) => hrow::<S, D, $n, SH>(src, &f.offs, &f.coefs, dst),)*
                $((3, $n) => hrowc::<S, D, $n, 3, SH>(src, &f.offs, &f.coefs, dst),)*
                $((4, $n) => hrowc::<S, D, $n, 4, SH>(src, &f.offs, &f.coefs, dst),)*
                _ => hrow_any::<S, D, SH>(src, ch, f.taps, &f.offs, &f.coefs, dst),
            }
        };
    }
    dispatch!(4, 8, 12, 16, 20, 24, 32, 48, 64)
}

#[inline(always)]
fn cen(s: u8) -> i16 {
    ((s as i16) - 128) << 8
}
/// High half of a 16x16 multiply (compiles to 8 lanes per SIMD register).
#[inline(always)]
fn mulh(a: i16, c: i16) -> i16 {
    ((a as i32 * c as i32) >> 16) as i16
}
#[inline(always)]
fn mulhrs(a: i16, c: i16) -> i16 {
    ((a as i32 * c as i32 + (1 << 14)) >> 15) as i16
}

/// Vertical pass from 8-bit rows into a Q6 16-bit row:
/// `acc[x] = 64 * sum(src[row0 + k][x] * c[k] / 2^14)`. Runs entirely in 16-bit lanes.
#[inline]
fn v_u8_q6(src: &[u8], sstride: usize, row0: usize, c: &[i16], acc: &mut [i16]) {
    let n = acc.len();
    // Each truncating product loses half a unit on average; compensate up front.
    let nz = c.iter().filter(|v| **v != 0 && **v != COEF_ONE as i16).count() as i16;
    let init = 128 * 64 + nz / 2;
    let row = |k: usize| &src[(row0 + k) * sstride..(row0 + k) * sstride + n];
    let mut first = true;
    let mut k = 0;
    while k + 2 <= c.len() {
        let (c0, c1) = (c[k], c[k + 1]);
        if c0 != 0 || c1 != 0 {
            let (r0, r1) = (row(k), row(k + 1));
            if first {
                for ((a, &s0), &s1) in acc.iter_mut().zip(r0).zip(r1) {
                    *a = init.wrapping_add(mulh(cen(s0), c0)).wrapping_add(mulh(cen(s1), c1));
                }
            } else {
                for ((a, &s0), &s1) in acc.iter_mut().zip(r0).zip(r1) {
                    *a = a.wrapping_add(mulh(cen(s0), c0)).wrapping_add(mulh(cen(s1), c1));
                }
            }
            first = false;
        }
        k += 2;
    }
    if k < c.len() && c[k] != 0 {
        let c0 = c[k];
        let r0 = row(k);
        if first {
            for (a, &s0) in acc.iter_mut().zip(r0) {
                *a = init.wrapping_add(mulh(cen(s0), c0));
            }
        } else {
            for (a, &s0) in acc.iter_mut().zip(r0) {
                *a = a.wrapping_add(mulh(cen(s0), c0));
            }
        }
        first = false;
    }
    if first {
        acc.fill(init);
    }
}

/// Vertical pass from Q6 intermediate rows (`rw` samples each) to 8-bit.
#[inline]
fn v_q6_u8(rows: &[i16], rw: usize, c: &[i16], acc: &mut [i16], dst: &mut [u8]) {
    let acc = &mut acc[..rw];
    let init = 16i16;
    let mut first = true;
    let mut k = 0;
    while k + 2 <= c.len() {
        let (c0, c1) = (c[k], c[k + 1]);
        if c0 != 0 || c1 != 0 {
            let r0 = &rows[k * rw..(k + 1) * rw];
            let r1 = &rows[(k + 1) * rw..(k + 2) * rw];
            if first {
                for ((a, &s0), &s1) in acc.iter_mut().zip(r0).zip(r1) {
                    *a = init.wrapping_add(mulhrs(s0, c0)).wrapping_add(mulhrs(s1, c1));
                }
            } else {
                for ((a, &s0), &s1) in acc.iter_mut().zip(r0).zip(r1) {
                    *a = a.wrapping_add(mulhrs(s0, c0)).wrapping_add(mulhrs(s1, c1));
                }
            }
            first = false;
        }
        k += 2;
    }
    if k < c.len() && c[k] != 0 {
        let c0 = c[k];
        let r0 = &rows[k * rw..(k + 1) * rw];
        if first {
            for (a, &s0) in acc.iter_mut().zip(r0) {
                *a = init.wrapping_add(mulhrs(s0, c0));
            }
        } else {
            for (a, &s0) in acc.iter_mut().zip(r0) {
                *a = a.wrapping_add(mulhrs(s0, c0));
            }
        }
        first = false;
    }
    if first {
        acc.fill(init);
    }
    for (d, &a) in dst.iter_mut().zip(acc.iter()) {
        *d = (a >> 5).clamp(0, 255) as u8;
    }
}

/// Order of the two passes for the 8-bit path.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Copy,
    HOnly,
    VOnly,
    /// Vertical first: every output row is independent (best when shrinking vertically).
    VH,
    /// Horizontal first, in bands (best when enlarging vertically).
    HV,
}

/// Per-thread scratch buffers.
#[derive(Default)]
pub struct Scratch {
    pub(crate) tmp: Vec<i16>,
    /// De-interleaved source row of the periodic horizontal pass.
    pub(crate) split: Vec<i16>,
    /// Taps of the current output row of the fast vertical pass.
    pub(crate) vtaps: Vec<(usize, i16)>,
    /// Plane job whose horizontally filtered rows `ring_start.max(ring_next - taps)..
    /// ring_next` are in `tmp` (0 = none): the next band of the same job continues there.
    pub(crate) ring_owner: u64,
    pub(crate) ring_start: usize,
    pub(crate) ring_next: usize,
    acc: Vec<i16>,
    line: Vec<f32>,
    ftmp: Vec<f32>,
    facc: Vec<f32>,
}

/// Scales one plane (or one packed plane with `ch` interleaved channels).
#[derive(Clone, Debug)]
pub struct PlaneScaler {
    pub sw: usize,
    pub sh: usize,
    pub dw: usize,
    pub dh: usize,
    pub ch: usize,
    h: AxisFilter,
    v: AxisFilter,
    mode: Mode,
    /// Periodic structure of `h` (8-bit single-channel fast path, see [`crate::fast`]).
    fast: Option<PeriodicH>,
}

/// Sample positions for both axes: (src_h, dst_h, src_v, dst_v), 0.5 = centred.
pub type Positions = (f64, f64, f64, f64);
pub const CENTERED: Positions = (0.5, 0.5, 0.5, 0.5);

/// Output rows per task for the banded (horizontal first) path.
const HV_BAND: usize = 48;
/// Output rows per task when rows are independent.
const ROW_BAND: usize = 8;
/// Output rows per task of the periodic fast path. Small, so the work spreads evenly
/// over fast and slow cores; a worker that takes consecutive bands keeps its ring of
/// filtered rows, so only the first band of a run re-filters `v.taps` source rows.
const FAST_BAND: usize = 16;

/// One plane to scale: 8-bit when `maxv == 0`, else 16-bit LE samples with that maximum.
pub struct Job<'a> {
    pub scaler: &'a PlaneScaler,
    pub src: &'a [u8],
    pub sstride: usize,
    pub dst: &'a mut [u8],
    pub dstride: usize,
    pub maxv: u32,
}

thread_local! {
    /// Scratch buffers of this thread, kept between frames.
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch::default());
}

fn with_scratch<R>(f: impl FnOnce(&mut Scratch) -> R) -> R {
    SCRATCH.with(|cell| match cell.try_borrow_mut() {
        Ok(mut sc) => f(&mut sc),
        Err(_) => f(&mut Scratch::default()),
    })
}

impl Job<'_> {
    /// The job is well formed and writes every byte of `dst` (a tightly packed plane).
    pub fn covers_plane(&self) -> bool {
        let s = self.scaler;
        let bytes = if self.maxv != 0 { 2 } else { 1 };
        let rw = s.dw * s.ch * bytes;
        let srw = s.sw * s.ch * bytes;
        rw != 0
            && s.dh != 0
            && s.sh != 0
            && self.dstride == rw
            && self.dst.len() == rw * s.dh
            && self.sstride >= srw
            && self.src.len() >= self.sstride * (s.sh - 1) + srw
    }
}

/// Run several plane jobs as one pool of row-band tasks (all planes share the thread pool).
pub fn run_jobs(jobs: Vec<Job<'_>>) {
    struct Task<'a> {
        /// Identifies the plane job among all jobs ever run (see [`Scratch::ring_owner`]).
        uid: u64,
        scaler: &'a PlaneScaler,
        src: &'a [u8],
        sstride: usize,
        dstride: usize,
        maxv: u32,
        y0: usize,
        chunk: &'a mut [u8],
    }
    static NEXT_UID: AtomicU64 = AtomicU64::new(1);
    let uid0 = NEXT_UID.fetch_add(jobs.len() as u64, AtomicOrdering::Relaxed);
    let mut tasks: Vec<Task<'_>> = Vec::new();
    let mut work = 0usize;
    for (ji, j) in jobs.into_iter().enumerate() {
        let s = j.scaler;
        let bytes = if j.maxv != 0 { 2 } else { 1 };
        let rw = s.dw * s.ch * bytes;
        let srw = s.sw * s.ch * bytes;
        if rw == 0 || s.dh == 0 || j.dstride < rw || j.sstride < srw {
            continue;
        }
        if j.src.len() < j.sstride * (s.sh - 1) + srw || j.dst.len() < j.dstride * (s.dh - 1) + rw {
            continue;
        }
        work += s.dw * s.dh * s.ch;
        let band = s.band(j.maxv != 0);
        let nbands = s.dh.div_ceil(band);
        for (bi, chunk) in j.dst.chunks_mut(j.dstride * band).take(nbands).enumerate() {
            tasks.push(Task {
                uid: uid0 + ji as u64,
                scaler: s,
                src: j.src,
                sstride: j.sstride,
                dstride: j.dstride,
                maxv: j.maxv,
                y0: bi * band,
                chunk,
            });
        }
    }
    let run = |sc: &mut Scratch, t: Task<'_>| {
        if t.maxv != 0 {
            sc.ring_owner = 0;
            t.scaler.band_u16(t.src, t.sstride, t.y0, t.chunk, t.dstride, t.maxv, sc);
        } else {
            t.scaler.band_u8(t.src, t.sstride, t.y0, t.chunk, t.dstride, t.uid, sc);
        }
    };
    if work < 96 * 96 || tasks.len() < 2 {
        with_scratch(|sc| {
            for t in tasks {
                run(sc, t);
            }
        });
    } else {
        // Small bands, handed out so that a worker takes neighbouring ones in order:
        // consecutive bands of a plane continue from the worker's ring of filtered rows.
        crate::util::run_tasks(tasks, |t| with_scratch(|sc| run(sc, t)));
    }
}

impl PlaneScaler {
    pub fn new(sw: usize, sh: usize, dw: usize, dh: usize, ch: usize, kernel: Kernel, pos: Positions) -> PlaneScaler {
        let ch = ch.max(1);
        let mut h = build_axis(sw, dw, kernel, pos.0, pos.1, true);
        let v = build_axis(sh, dh, kernel, pos.2, pos.3, false);
        // The periodic path pays off through its NEON and SSSE3 / AVX2 kernels; its
        // portable form (kept as the bit-exact reference in the tests) is slower than
        // the generic code below, so other targets stay on the generic path. On x86-64
        // the choice does not depend on the CPU: one without SSSE3 runs the portable
        // form, so that every tier produces the same picture.
        let fast = if ch == 1 && cfg!(any(target_arch = "aarch64", target_arch = "x86_64")) {
            PeriodicH::detect(&mut h, sw, dw)
        } else {
            None
        };
        let mode = if h.identity && v.identity {
            Mode::Copy
        } else if h.identity {
            Mode::VOnly
        } else if v.identity {
            Mode::HOnly
        } else {
            // Rough per-sample costs (ns) of the two orders; the horizontal pass is the
            // expensive one, so run it on as few rows as possible.
            let (swf, shf, dwf, dhf, vt) = (sw as f64, sh as f64, dw as f64, dh as f64, v.taps as f64);
            let hcost = 0.5 + 0.01 * h.taps as f64;
            let vh = dhf * swf * (0.055 * vt + 0.06) + dhf * dwf * hcost;
            let overlap = (dhf / HV_BAND as f64).ceil() * vt;
            let hv = (shf + overlap).min(dhf * vt) * dwf * hcost + dhf * dwf * (0.05 * vt + 0.05);
            if vh <= hv {
                Mode::VH
            } else {
                Mode::HV
            }
        };
        PlaneScaler { sw, sh, dw, dh, ch, h, v, mode, fast }
    }

    fn band(&self, wide: bool) -> usize {
        if !wide && self.fast.is_some() {
            FAST_BAND
        } else if wide || self.mode == Mode::HV {
            HV_BAND
        } else {
            ROW_BAND
        }
    }

    /// Scale the output rows starting at `y0` that fit in `chunk` (8-bit samples).
    #[allow(clippy::too_many_arguments)]
    fn band_u8(
        &self,
        src: &[u8],
        sstride: usize,
        y0: usize,
        chunk: &mut [u8],
        dstride: usize,
        uid: u64,
        sc: &mut Scratch,
    ) {
        if let Some(per) = &self.fast {
            crate::fast::band(per, &self.h, &self.v, src, sstride, self.sw, y0, chunk, dstride, uid, sc);
            return;
        }
        sc.ring_owner = 0;
        let rw = self.dw * self.ch;
        let srw = self.sw * self.ch;
        let vt = self.v.taps;
        let y1 = (y0 + chunk.len().div_ceil(dstride)).min(self.dh);
        let rows = (y0..y1).zip(chunk.chunks_mut(dstride));
        match self.mode {
            Mode::Copy => {
                for (y, drow) in rows {
                    drow[..rw].copy_from_slice(&src[y * sstride..y * sstride + rw]);
                }
            }
            Mode::HOnly => {
                for (y, drow) in rows {
                    hpass::<u8, u8, COEF_BITS>(&self.h, self.ch, &src[y * sstride..y * sstride + srw], &mut drow[..rw]);
                }
            }
            Mode::VOnly => {
                sc.acc.resize(rw, 0);
                for (y, drow) in rows {
                    let c = &self.v.coefs[y * vt..(y + 1) * vt];
                    v_u8_q6(src, sstride, self.v.offs[y] as usize, c, &mut sc.acc[..rw]);
                    for (d, &a) in drow[..rw].iter_mut().zip(sc.acc.iter()) {
                        *d = (a.wrapping_add(32) >> 6).clamp(0, 255) as u8;
                    }
                }
            }
            Mode::VH => {
                sc.tmp.resize(srw, 0);
                for (y, drow) in rows {
                    let c = &self.v.coefs[y * vt..(y + 1) * vt];
                    v_u8_q6(src, sstride, self.v.offs[y] as usize, c, &mut sc.tmp[..srw]);
                    hpass::<i16, u8, { COEF_BITS + 6 }>(&self.h, self.ch, &sc.tmp[..srw], &mut drow[..rw]);
                }
            }
            Mode::HV => {
                if y1 <= y0 {
                    return;
                }
                let s0 = self.v.offs[y0] as usize;
                let s1 = self.v.offs[y1 - 1] as usize + vt;
                sc.tmp.resize((s1 - s0) * rw, 0);
                sc.acc.resize(rw, 0);
                for (sy, trow) in (s0..s1).zip(sc.tmp.chunks_exact_mut(rw)) {
                    hpass::<u8, i16, { COEF_BITS - 6 }>(&self.h, self.ch, &src[sy * sstride..sy * sstride + srw], trow);
                }
                for (y, drow) in rows {
                    let o = self.v.offs[y] as usize - s0;
                    let c = &self.v.coefs[y * vt..(y + 1) * vt];
                    v_q6_u8(&sc.tmp[o * rw..(o + vt) * rw], rw, c, &mut sc.acc, &mut drow[..rw]);
                }
            }
        }
    }

    /// Same for 16-bit little-endian samples, in floating point (horizontal first).
    #[allow(clippy::too_many_arguments)]
    fn band_u16(
        &self,
        src: &[u8],
        sstride: usize,
        y0: usize,
        chunk: &mut [u8],
        dstride: usize,
        maxv: u32,
        sc: &mut Scratch,
    ) {
        let ch = self.ch;
        let rw = self.dw * ch;
        let srw = self.sw * ch;
        let (vt, ht) = (self.v.taps, self.h.taps);
        let y1 = (y0 + chunk.len().div_ceil(dstride)).min(self.dh);
        if y1 <= y0 {
            return;
        }
        if self.mode == Mode::Copy {
            for (y, drow) in (y0..y1).zip(chunk.chunks_mut(dstride)) {
                drow[..rw * 2].copy_from_slice(&src[y * sstride..y * sstride + rw * 2]);
            }
            return;
        }
        let maxf = maxv as f32;
        let (line, tmp, acc) = (&mut sc.line, &mut sc.ftmp, &mut sc.facc);
        let s0 = self.v.offs[y0] as usize;
        let s1 = self.v.offs[y1 - 1] as usize + vt;
        tmp.resize((s1 - s0) * rw, 0.0);
        acc.resize(rw, 0.0);
        line.resize(srw, 0.0);
        for (sy, trow) in (s0..s1).zip(tmp.chunks_exact_mut(rw)) {
            let srow = &src[sy * sstride..sy * sstride + srw * 2];
            for (l, b) in line.iter_mut().zip(srow.chunks_exact(2)) {
                *l = u16::from_le_bytes([b[0], b[1]]) as f32;
            }
            if self.h.identity {
                trow.copy_from_slice(line);
                continue;
            }
            for ((d, &o), c) in trow.chunks_exact_mut(ch).zip(&self.h.offs).zip(self.h.fcoefs.chunks_exact(ht)) {
                let s = &line[o as usize * ch..(o as usize + ht) * ch];
                if ch == 1 {
                    let mut lanes = [0f32; 4];
                    let mut it = s.chunks_exact(4).zip(c.chunks_exact(4));
                    for (p, q) in &mut it {
                        for j in 0..4 {
                            lanes[j] += p[j] * q[j];
                        }
                    }
                    let mut sum = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
                    let done = ht / 4 * 4;
                    for (p, &ck) in s[done..].iter().zip(&c[done..]) {
                        sum += *p * ck;
                    }
                    d[0] = sum;
                } else {
                    for (j, dj) in d.iter_mut().enumerate() {
                        let mut sum = 0f32;
                        for (px, &ck) in s.chunks_exact(ch).zip(c) {
                            sum += px[j] * ck;
                        }
                        *dj = sum;
                    }
                }
            }
        }
        for (y, drow) in (y0..y1).zip(chunk.chunks_mut(dstride)) {
            let o = self.v.offs[y] as usize - s0;
            let c = &self.v.fcoefs[y * vt..(y + 1) * vt];
            acc.fill(0.5);
            for (k, &ck) in c.iter().enumerate() {
                if ck == 0.0 {
                    continue;
                }
                let r = &tmp[(o + k) * rw..(o + k + 1) * rw];
                for (a, &p) in acc.iter_mut().zip(r) {
                    *a += p * ck;
                }
            }
            for (d, &a) in drow.chunks_exact_mut(2).zip(acc.iter()) {
                let v = a.clamp(0.0, maxf) as u16;
                d.copy_from_slice(&v.to_le_bytes());
            }
        }
    }

    /// Scale 8-bit samples. `src` has `sh` rows of `sw * ch` bytes, `sstride` apart.
    pub fn run_u8(&self, src: &[u8], sstride: usize, dst: &mut [u8], dstride: usize) {
        run_jobs(vec![Job { scaler: self, src, sstride, dst, dstride, maxv: 0 }]);
    }

    /// Scale 16-bit little-endian samples (9..16 significant bits, `maxv` = largest value).
    pub fn run_u16(&self, src: &[u8], sstride: usize, dst: &mut [u8], dstride: usize, maxv: u32) {
        run_jobs(vec![Job { scaler: self, src, sstride, dst, dstride, maxv: maxv.max(1) }]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_sum_to_one() {
        for k in [
            Kernel::Nearest,
            Kernel::Bilinear,
            Kernel::Bicubic(0.0, 0.6),
            Kernel::Area,
            Kernel::Lanczos(3.0),
            Kernel::Spline,
            Kernel::Gauss,
            Kernel::Sinc,
        ] {
            for (s, d) in [(100, 37), (37, 100), (64, 64), (1, 9), (9, 1), (1920, 1280), (3, 2)] {
                let f = build_axis(s, d, k, 0.5, 0.5, true);
                assert_eq!(f.offs.len(), d);
                for i in 0..d {
                    let sum: i32 = f.coefs[i * f.taps..(i + 1) * f.taps].iter().map(|v| *v as i32).sum();
                    assert_eq!(sum, COEF_ONE, "{k:?} {s}->{d} row {i}");
                    assert!(f.offs[i] as usize + f.taps <= s);
                }
            }
        }
    }

    #[test]
    fn identity_is_exact() {
        let f = build_axis(50, 50, Kernel::Lanczos(3.0), 0.5, 0.5, true);
        assert!(f.identity);
        let src: Vec<u8> = (0..50 * 20).map(|i| (i * 7 % 256) as u8).collect();
        let mut dst = vec![0u8; 50 * 20];
        PlaneScaler::new(50, 20, 50, 20, 1, Kernel::Bicubic(0.0, 0.6), CENTERED).run_u8(&src, 50, &mut dst, 50);
        assert_eq!(src, dst);
    }

    #[test]
    fn flat_stays_flat() {
        for k in [Kernel::Bilinear, Kernel::Bicubic(0.0, 0.6), Kernel::Lanczos(3.0), Kernel::Area, Kernel::Nearest] {
            for ch in [1usize, 2, 3, 4] {
                let (sw, sh, dw, dh) = (33, 21, 50, 13);
                let src = vec![177u8; sw * sh * ch];
                let mut dst = vec![0u8; dw * dh * ch];
                PlaneScaler::new(sw, sh, dw, dh, ch, k, CENTERED).run_u8(&src, sw * ch, &mut dst, dw * ch);
                assert!(dst.iter().all(|v| *v == 177), "{k:?} ch {ch}");
            }
        }
        let (sw, sh, dw, dh) = (40, 30, 17, 55);
        let src: Vec<u8> = std::iter::repeat(700u16.to_le_bytes()).take(sw * sh).flatten().collect();
        let mut dst = vec![0u8; dw * dh * 2];
        PlaneScaler::new(sw, sh, dw, dh, 1, Kernel::Lanczos(3.0), CENTERED).run_u16(
            &src,
            sw * 2,
            &mut dst,
            dw * 2,
            1023,
        );
        assert!(dst.chunks_exact(2).all(|c| u16::from_le_bytes([c[0], c[1]]) == 700));
    }

    #[test]
    fn nearest_2x_replicates() {
        let src = [10u8, 20, 30, 40];
        let mut dst = [0u8; 16];
        PlaneScaler::new(2, 2, 4, 4, 1, Kernel::Nearest, CENTERED).run_u8(&src, 2, &mut dst, 4);
        assert_eq!(dst, [10, 10, 20, 20, 10, 10, 20, 20, 30, 30, 40, 40, 30, 30, 40, 40]);
    }

    #[test]
    fn area_halving_averages() {
        let src = [10u8, 20, 30, 40, 50, 60, 70, 80];
        let mut dst = [0u8; 2];
        PlaneScaler::new(4, 2, 2, 1, 1, Kernel::Area, CENTERED).run_u8(&src, 4, &mut dst, 2);
        assert_eq!(dst, [35, 55]);
    }

    #[test]
    fn bilinear_gradient_monotonic() {
        let (sw, dw) = (16usize, 64usize);
        let src: Vec<u8> = (0..sw).map(|x| (x * 16) as u8).collect();
        let mut dst = vec![0u8; dw];
        PlaneScaler::new(sw, 1, dw, 1, 1, Kernel::Bilinear, CENTERED).run_u8(&src, sw, &mut dst, dw);
        assert!(dst.windows(2).all(|w| w[1] >= w[0]));
        assert_eq!(dst[0], 0);
        assert_eq!(dst[dw - 1], 240);
    }
    /// Mismatches (count, largest) of a scaled plane against the same taps evaluated in
    /// floating point and rounded once at the end.
    fn errors(s: &PlaneScaler, src: &[u8]) -> (usize, i32) {
        let mut out = vec![0u8; s.dw * s.dh];
        s.run_u8(src, s.sw, &mut out, s.dw);
        let (ht, vt) = (s.h.taps, s.v.taps);
        let mut tmp = vec![0f64; s.dw * s.sh];
        for y in 0..s.sh {
            for x in 0..s.dw {
                let o = s.h.offs[x] as usize;
                tmp[y * s.dw + x] =
                    (0..ht).map(|k| src[y * s.sw + o + k] as f64 * s.h.coefs[x * ht + k] as f64).sum::<f64>() / 16384.0;
            }
        }
        let (mut bad, mut worst) = (0usize, 0i32);
        for y in 0..s.dh {
            let o = s.v.offs[y] as usize;
            for x in 0..s.dw {
                let e: f64 =
                    (0..vt).map(|k| tmp[(o + k) * s.dw + x] * s.v.coefs[y * vt + k] as f64).sum::<f64>() / 16384.0;
                let d = (out[y * s.dw + x] as i32 - e.round().clamp(0.0, 255.0) as i32).abs();
                bad += (d != 0) as usize;
                worst = worst.max(d);
            }
        }
        (bad, worst)
    }

    /// The periodic fast path rounds at least as well as the generic integer path: at
    /// most one level off, and only where the exact value is next to a rounding tie.
    #[test]
    fn fast_path_accuracy() {
        let mut seed = 99u32;
        let mut noise = |n: usize| -> Vec<u8> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 24) as u8
                })
                .collect()
        };
        for k in [Kernel::Bicubic(0.0, 0.6), Kernel::Lanczos(3.0), Kernel::Bilinear, Kernel::Spline] {
            for (sw, sh, dw, dh) in
                [(384, 216, 256, 144), (256, 144, 384, 216), (384, 216, 192, 108), (192, 108, 384, 216)]
            {
                let src = noise(sw * sh);
                let fast = PlaneScaler::new(sw, sh, dw, dh, 1, k, CENTERED);
                assert!(fast.fast.is_some(), "{k:?} {sw}x{sh} -> {dw}x{dh} should take the fast path");
                let mut slow = fast.clone();
                slow.fast = None;
                let (fbad, fworst) = errors(&fast, &src);
                let (sbad, sworst) = errors(&slow, &src);
                let n = dw * dh;
                eprintln!(
                    "{k:?} {sw}x{sh}->{dw}x{dh}: fast {:.3}% off by <= {fworst}, generic {:.3}% off by <= {sworst}",
                    fbad as f64 * 100.0 / n as f64,
                    sbad as f64 * 100.0 / n as f64
                );
                assert!(fworst <= 1, "{k:?} {sw}->{dw}: off by {fworst}");
                // Bilinear enlargement is full of exact ties, hence the 3%.
                assert!(fbad * 100 <= n * 3, "{k:?} {sw}->{dw}: {fbad} of {n} samples differ");
                assert!(fbad <= sbad + n / 200, "{k:?} {sw}->{dw}: fast {fbad} vs generic {sbad}");
            }
        }
    }
    /// However the bands are spread over the workers (and whether a band continues from
    /// a ring left by the previous one or starts afresh), the result is the same.
    #[test]
    fn parallel_bands_equal_one_band() {
        let mut seed = 7u32;
        for (sw, sh, dw, dh) in [(640usize, 360usize, 960usize, 540usize), (960, 540, 640, 360), (640, 360, 320, 180)] {
            let src: Vec<u8> = (0..sw * sh)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 24) as u8
                })
                .collect();
            let s = PlaneScaler::new(sw, sh, dw, dh, 1, Kernel::Lanczos(3.0), CENTERED);
            assert!(s.fast.is_some());
            let mut whole = vec![0u8; dw * dh];
            s.band_u8(&src, sw, 0, &mut whole, dw, 0, &mut Scratch::default());
            for _ in 0..4 {
                let mut out = vec![0u8; dw * dh];
                s.run_u8(&src, sw, &mut out, dw);
                assert!(out == whole, "{sw}x{sh} -> {dw}x{dh}");
            }
            // Bands taken out of order on one thread, sharing its scratch.
            let mut out = vec![0u8; dw * dh];
            let mut sc = Scratch::default();
            let mut bands: Vec<(usize, &mut [u8])> = out.chunks_mut(dw * 16).enumerate().collect();
            bands.reverse();
            bands.swap(0, 3);
            for (b, chunk) in bands {
                s.band_u8(&src, sw, b * 16, chunk, dw, 5, &mut sc);
            }
            assert!(out == whole, "{sw}x{sh} -> {dw}x{dh} out of order");
        }
    }
}
