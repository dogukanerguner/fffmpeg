//! `gblur`: Gaussian blur.
//!
//! Implementation: the recursive (IIR) Gaussian approximation of Alvarez & Mazorra
//! ("Signal and image restoration using shock filters and anisotropic diffusion", 1994;
//! see also Getreuer, "A Survey of Gaussian Convolution Algorithms", IPOL 2013): `steps`
//! causal + anti-causal first-order passes per direction on a float plane. Cost is
//! independent of sigma. Rows run in parallel for the horizontal pass, column strips
//! (vectorised across the columns) for the vertical one.
//!
//! The recursion is a serial dependency chain along its direction, so the only way to
//! vectorise it is across the other one. The vertical pass does that naturally (a row
//! of a strip is one `axpy`). The x86-64 kernels of the horizontal pass work on blocks
//! of [`HB`] rows that they transpose into a scratch buffer (one column of the block =
//! sixteen adjacent floats), run the recursion over whole columns and transpose back.
//! Every kernel performs exactly the operations of the portable code on every sample
//! (single precision multiply, then add; no FMA), so all tiers give the same bytes. Only on
//! Apple's processors, where Clang fuses the two in ffmpeg's code, are they fused here too.
use super::{col_strips, map_planes, strip_width, Pool};
use crate::common::{self, madd, VideoFilter};
use fffmpeg_core::cpu::{self, Tier};
use fffmpeg_core::{Filter, Options, PixelFormat, Plane, Registry, Result, VideoFrame};
use rayon::prelude::*;
use std::cell::RefCell;

pub fn register(reg: &mut Registry) {
    common::add(reg, "gblur", "Apply a Gaussian blur.", &["sigma", "steps", "planes", "sigmaV"], make);
}

struct GBlur {
    pool: Pool,
    /// Float work planes, kept between frames.
    bufs: [Vec<f32>; 4],
    sigma: f64,
    sigma_v: f64,
    steps: usize,
    planes: u32,
}

fn make(o: &Options) -> Result<Box<dyn Filter>> {
    common::check_known("gblur", o, &["sigma", "steps", "planes", "sigmaV"])?;
    let sigma = common::opt_f64_range(o, &["sigma"], 0.5, 0.0, 1024.0)?;
    let sigma_v = common::opt_f64_range(o, &["sigmaV"], -1.0, -1.0, 1024.0)?;
    let steps = common::opt_i64_range(o, &["steps"], 1, 1, 6)? as usize;
    let planes = common::opt_i64_range(o, &["planes"], 15, 0, 15)? as u32;
    Ok(common::wrap(GBlur {
        pool: Pool::default(),
        bufs: Default::default(),
        sigma,
        sigma_v: if sigma_v < 0.0 { sigma } else { sigma_v },
        steps,
        planes,
    }))
}

/// Recursion coefficients for one direction.
#[derive(Clone, Copy)]
struct Coef {
    nu: f32,
    bscale: f32,
    postscale: f32,
}

fn coef(sigma: f64, steps: usize) -> Option<Coef> {
    if sigma <= 0.0 {
        return None;
    }
    let lambda = sigma * sigma / (2.0 * steps as f64);
    let dnu = (1.0 + 2.0 * lambda - (1.0 + 4.0 * lambda).sqrt()) / (2.0 * lambda);
    Some(Coef {
        nu: dnu as f32,
        bscale: (1.0 / (1.0 - dnu)) as f32,
        postscale: (dnu / lambda).powi(steps as i32) as f32,
    })
}

impl VideoFilter for GBlur {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(common::fmts(&[&common::planar(), common::DEEPEST]))
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let ch = coef(self.sigma, self.steps);
        let cv = coef(self.sigma_v, self.steps);
        if ch.is_some() || cv.is_some() {
            let steps = self.steps;
            let bufs = &mut self.bufs;
            let kern = Kern::for_tier(cpu::tier());
            let max = common::peak(frame.format);
            if max > 255 {
                super::map_deep(&mut frame, self.planes, |p, w, h, src| {
                    gblur_deep(kern, src, &mut bufs[p & 3], w, h, (ch, cv), steps, max as f32)
                });
                out.push(frame);
                return Ok(());
            }
            map_planes(&mut frame, self.planes, &mut self.pool, |p, w, h, src, dst| {
                gblur_plane(kern, src, dst, &mut bufs[p & 3], w, h, ch, cv, steps)
            });
        }
        out.push(frame);
        Ok(())
    }
}

fn iir_line(row: &mut [f32], c: Coef, steps: usize) {
    let n = row.len();
    for _ in 0..steps {
        row[0] *= c.bscale;
        let mut prev = row[0];
        for v in row[1..].iter_mut() {
            prev = madd(c.nu, prev, *v);
            *v = prev;
        }
        row[n - 1] *= c.bscale;
        let mut next = row[n - 1];
        for v in row[..n - 1].iter_mut().rev() {
            next = madd(c.nu, next, *v);
            *v = next;
        }
    }
}

/// [`iir_line`] on four rows at once: the recursion is a serial dependency chain, so
/// interleaving independent rows lets the CPU overlap them.
fn iir_rows4(chunk: &mut [f32], w: usize, c: Coef, steps: usize) {
    let (r0, rest) = chunk.split_at_mut(w);
    let (r1, rest) = rest.split_at_mut(w);
    let (r2, r3) = rest.split_at_mut(w);
    let r3 = &mut r3[..w];
    let (nu, b) = (c.nu, c.bscale);
    for _ in 0..steps {
        r0[0] *= b;
        r1[0] *= b;
        r2[0] *= b;
        r3[0] *= b;
        let (mut p0, mut p1, mut p2, mut p3) = (r0[0], r1[0], r2[0], r3[0]);
        for x in 1..w {
            p0 = madd(nu, p0, r0[x]);
            p1 = madd(nu, p1, r1[x]);
            p2 = madd(nu, p2, r2[x]);
            p3 = madd(nu, p3, r3[x]);
            r0[x] = p0;
            r1[x] = p1;
            r2[x] = p2;
            r3[x] = p3;
        }
        r0[w - 1] *= b;
        r1[w - 1] *= b;
        r2[w - 1] *= b;
        r3[w - 1] *= b;
        let (mut p0, mut p1, mut p2, mut p3) = (r0[w - 1], r1[w - 1], r2[w - 1], r3[w - 1]);
        for x in (0..w - 1).rev() {
            p0 = madd(nu, p0, r0[x]);
            p1 = madd(nu, p1, r1[x]);
            p2 = madd(nu, p2, r2[x]);
            p3 = madd(nu, p3, r3[x]);
            r0[x] = p0;
            r1[x] = p1;
            r2[x] = p2;
            r3[x] = p3;
        }
    }
}

/// Rows per block of the transposed horizontal kernels: one column of a block is
/// sixteen floats (two AVX or four SSE vectors, which is also what hides the latency
/// of the recursion: the vectors of a column are independent chains).
const HB: usize = 16;
/// The same for the AVX2 kernel: four vectors.
const HB8: usize = 32;

/// Kernel family of a plane. Only [`Kern::for_tier`] makes one, which is what lets
/// the dispatchers call the `#[target_feature]` kernels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kern {
    /// Portable code (auto-vectorised for the baseline of the target).
    Portable,
    /// Explicit SSE2 (x86-64 only).
    Sse2,
    /// Explicit AVX2 (x86-64 only).
    Avx2,
}

impl Kern {
    /// The kernels for `tier`, never beyond what the running CPU supports:
    /// [`Kern::Avx2`] is only returned when [`cpu::detected`] reports AVX2, and both
    /// SIMD kinds only on x86-64 (elsewhere `detected` is [`Tier::Scalar`]).
    fn for_tier(tier: Tier) -> Kern {
        let tier = tier.min(cpu::detected());
        if tier >= Tier::Avx2 {
            Kern::Avx2
        } else if tier >= Tier::Sse2 {
            Kern::Sse2
        } else {
            Kern::Portable
        }
    }

    /// Rows of a block of the horizontal pass.
    fn rows(self) -> usize {
        match self {
            // (the portable recursion interleaves four rows)
            Kern::Portable => 4,
            Kern::Sse2 => HB,
            Kern::Avx2 => HB8,
        }
    }
}

thread_local! {
    /// Transposed block of the horizontal kernels (up to `HB8 * w` floats), one per worker.
    static SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Clamp to the 8-bit range and round to nearest, ties to even (like `lrintf`).
///
/// Adding and subtracting 2^23 rounds any float in `0.0..=255.0` to an integer in the
/// current (nearest-even) mode; unlike `f32::round_ties_even` it needs no SSE4.1, so it
/// is not a library call per sample on baseline x86-64 and the loop vectorises. A NaN
/// gives 0.
#[inline(always)]
fn quant1(v: f32) -> u8 {
    const MAGIC: f32 = 8_388_608.0;
    ((v.clamp(0.0, 255.0) + MAGIC) - MAGIC) as u8
}

/// `dst[i] = quant1(src[i] * post)`.
fn quant_portable(src: &[f32], dst: &mut [u8], post: f32) {
    for (d, v) in dst.iter_mut().zip(src) {
        *d = quant1(*v * post);
    }
}

/// `dst[i] += nu * src[i]`.
fn axpy_portable(dst: &mut [f32], src: &[f32], nu: f32) {
    for (d, s) in dst.iter_mut().zip(src) {
        *d = madd(nu, *s, *d);
    }
}

/// `dst[i] += nu * src[i]` over the common length.
#[inline]
fn axpy(kern: Kern, dst: &mut [f32], src: &[f32], nu: f32) {
    #[cfg(target_arch = "x86_64")]
    match kern {
        // SAFETY: `Kern::Avx2` only exists when the CPU supports AVX2 (`Kern::for_tier`).
        Kern::Avx2 => return unsafe { x86::axpy_avx2(dst, src, nu) },
        // SAFETY: SSE2 is part of the x86-64 baseline (`cpu::detected` relies on it too).
        Kern::Sse2 => return unsafe { x86::axpy_sse2(dst, src, nu) },
        Kern::Portable => {}
    }
    let _ = kern;
    axpy_portable(dst, src, nu)
}

/// `dst[i] = quant1(src[i] * post)` over the common length.
#[inline]
fn quant(kern: Kern, src: &[f32], dst: &mut [u8], post: f32) {
    #[cfg(target_arch = "x86_64")]
    match kern {
        // SAFETY: `Kern::Avx2` only exists when the CPU supports AVX2 (`Kern::for_tier`).
        Kern::Avx2 => return unsafe { x86::quant_avx2(src, dst, post) },
        // SAFETY: SSE2 is part of the x86-64 baseline (`cpu::detected` relies on it too).
        Kern::Sse2 => return unsafe { x86::quant_sse2(src, dst, post) },
        Kern::Portable => {}
    }
    let _ = kern;
    quant_portable(src, dst, post)
}

/// Portable horizontal pass of some rows: `chunk` (rows of `w` floats) receives the
/// rows of `src` (stride `ss`, starting at the first row of the chunk), filtered when
/// `c` is given.
fn hrows_portable(src: &[u8], ss: usize, chunk: &mut [f32], w: usize, c: Option<Coef>, steps: usize) {
    for (j, row) in chunk.chunks_mut(w).enumerate() {
        for (d, s) in row.iter_mut().zip(&src[j * ss..j * ss + w]) {
            *d = *s as f32;
        }
    }
    if let Some(c) = c {
        let mut quads = chunk.chunks_exact_mut(4 * w);
        for q in &mut quads {
            iir_rows4(q, w, c, steps);
        }
        for row in quads.into_remainder().chunks_mut(w) {
            iir_line(row, c, steps);
        }
    }
}

/// Horizontal pass of up to [`Kern::rows`] rows (see [`hrows_portable`]) with the kernels of
/// `kern`.
fn hrows(kern: Kern, src: &[u8], ss: usize, chunk: &mut [f32], w: usize, c: Option<Coef>, steps: usize) {
    #[cfg(target_arch = "x86_64")]
    if let (Some(c), true, true) = (c, kern != Kern::Portable, w >= HB && chunk.len() <= kern.rows() * w) {
        return SCRATCH.with_borrow_mut(|t| {
            if t.len() < kern.rows() * w {
                t.resize(kern.rows() * w, 0.0);
            }
            // SAFETY: `Kern::Avx2` only exists when the CPU supports AVX2
            // (`Kern::for_tier`); SSE2 is part of the x86-64 baseline.
            unsafe {
                if kern == Kern::Avx2 {
                    x86::hblock_avx2(src, ss, chunk, w, c, steps, t)
                } else {
                    x86::hblock_sse2(src, ss, chunk, w, c, steps, t)
                }
            }
        });
    }
    let _ = kern;
    hrows_portable(src, ss, chunk, w, c, steps)
}

/// [`gblur_plane`] for samples of up to `max`.
#[allow(clippy::too_many_arguments)]
fn gblur_deep(
    kern: Kern,
    src: &[u16],
    buf: &mut Vec<f32>,
    w: usize,
    h: usize,
    (ch, cv): (Option<Coef>, Option<Coef>),
    steps: usize,
    max: f32,
) -> Vec<u16> {
    buf.resize(w * h, 0.0);
    buf.par_chunks_mut(4 * w).zip(src.par_chunks(4 * w)).for_each(|(chunk, src)| {
        for (d, s) in chunk.iter_mut().zip(src) {
            *d = *s as f32;
        }
        let Some(c) = ch else { return };
        if chunk.len() == 4 * w {
            iir_rows4(chunk, w, c, steps);
        } else {
            chunk.chunks_mut(w).for_each(|row| iir_line(row, c, steps));
        }
    });
    if let Some(c) = cv {
        col_strips(buf, w, w, h, strip_width(w)).into_par_iter().for_each(|(_, mut rows)| {
            for _ in 0..steps {
                rows[0].iter_mut().for_each(|v| *v *= c.bscale);
                for y in 1..h {
                    let (a, b) = rows.split_at_mut(y);
                    axpy(kern, b[0], a[y - 1], c.nu);
                }
                rows[h - 1].iter_mut().for_each(|v| *v *= c.bscale);
                for y in (1..h).rev() {
                    let (a, b) = rows.split_at_mut(y);
                    axpy(kern, a[y - 1], b[0], c.nu);
                }
            }
        });
    }
    let post = ch.map_or(1.0, |c| c.postscale) * cv.map_or(1.0, |c| c.postscale);
    buf.par_iter().map(|v| (v * post).clamp(0.0, max).round_ties_even() as u16).collect()
}

#[allow(clippy::too_many_arguments)]
fn gblur_plane(
    kern: Kern,
    src: &Plane,
    dst: &mut Plane,
    buf: &mut Vec<f32>,
    w: usize,
    h: usize,
    ch: Option<Coef>,
    cv: Option<Coef>,
    steps: usize,
) {
    let (ss, sdata) = (src.stride, &src.data);
    buf.resize(w * h, 0.0);
    let hb = kern.rows();
    buf.par_chunks_mut(hb * w).enumerate().for_each(|(i, chunk)| {
        hrows(kern, &sdata[i * hb * ss..], ss, chunk, w, ch, steps);
    });
    let post = ch.map_or(1.0, |c| c.postscale) * cv.map_or(1.0, |c| c.postscale);
    let sw = strip_width(w);
    let fstrips = col_strips(buf, w, w, h, sw);
    let dstrips = col_strips(&mut dst.data, w, w, h, sw);
    fstrips.into_par_iter().zip(dstrips).for_each(|((_, mut rows), (_, mut drows))| {
        let Some(c) = cv else {
            for (frow, drow) in rows.iter().zip(drows.iter_mut()) {
                quant(kern, frow, drow, post);
            }
            return;
        };
        #[cfg(target_arch = "x86_64")]
        if kern == Kern::Avx2 {
            // SAFETY: `Kern::Avx2` only exists when the CPU supports AVX2 (`Kern::for_tier`).
            return unsafe { x86::vstrip_avx2(&mut rows, &mut drows, c, steps, post) };
        }
        for step in 0..steps {
            // The last anti-causal sweep leaves each row final: convert it while it is
            // still in the cache instead of in another pass over the strip.
            let last = step + 1 == steps;
            for v in rows[0].iter_mut() {
                *v *= c.bscale;
            }
            for y in 1..h {
                let (a, b) = rows.split_at_mut(y);
                axpy(kern, b[0], a[y - 1], c.nu);
            }
            for v in rows[h - 1].iter_mut() {
                *v *= c.bscale;
            }
            if last {
                quant(kern, rows[h - 1], drows[h - 1], post);
            }
            for y in (1..h).rev() {
                let (a, b) = rows.split_at_mut(y);
                axpy(kern, a[y - 1], b[0], c.nu);
                if last {
                    quant(kern, a[y - 1], drows[y - 1], post);
                }
            }
        }
    });
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    //! SSE2 and AVX2 kernels. Each one is the portable code with the same single
    //! precision operations in the same order per sample, so the results are identical.
    //! The one requirement of an entry point is that the CPU supports its instruction
    //! set (always true for SSE2, the x86-64 baseline). Inside, the only unsafe
    //! operations are unaligned loads and stores through slices whose length was
    //! checked by the slice expression next to them.
    use super::{quant1, Coef, HB, HB8};
    use core::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    fn ld8(s: &[f32]) -> __m256 {
        let s = &s[..8];
        // SAFETY: `s` holds eight floats.
        unsafe { _mm256_loadu_ps(s.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn st8(s: &mut [f32], v: __m256) {
        let s = &mut s[..8];
        // SAFETY: `s` holds eight floats.
        unsafe { _mm256_storeu_ps(s.as_mut_ptr(), v) }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    fn ld4(s: &[f32]) -> __m128 {
        let s = &s[..4];
        // SAFETY: `s` holds four floats.
        unsafe { _mm_loadu_ps(s.as_ptr()) }
    }

    #[inline]
    #[target_feature(enable = "sse2")]
    fn st4(s: &mut [f32], v: __m128) {
        let s = &mut s[..4];
        // SAFETY: `s` holds four floats.
        unsafe { _mm_storeu_ps(s.as_mut_ptr(), v) }
    }

    /// Transpose an 8x8 block: lane `i` of output `j` is lane `j` of input `i`.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn transpose8(r: [__m256; 8]) -> [__m256; 8] {
        let t0 = _mm256_unpacklo_ps(r[0], r[1]);
        let t1 = _mm256_unpackhi_ps(r[0], r[1]);
        let t2 = _mm256_unpacklo_ps(r[2], r[3]);
        let t3 = _mm256_unpackhi_ps(r[2], r[3]);
        let t4 = _mm256_unpacklo_ps(r[4], r[5]);
        let t5 = _mm256_unpackhi_ps(r[4], r[5]);
        let t6 = _mm256_unpacklo_ps(r[6], r[7]);
        let t7 = _mm256_unpackhi_ps(r[6], r[7]);
        let u0 = _mm256_shuffle_ps::<0x44>(t0, t2);
        let u1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
        let u2 = _mm256_shuffle_ps::<0x44>(t1, t3);
        let u3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
        let u4 = _mm256_shuffle_ps::<0x44>(t4, t6);
        let u5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
        let u6 = _mm256_shuffle_ps::<0x44>(t5, t7);
        let u7 = _mm256_shuffle_ps::<0xEE>(t5, t7);
        [
            _mm256_permute2f128_ps::<0x20>(u0, u4),
            _mm256_permute2f128_ps::<0x20>(u1, u5),
            _mm256_permute2f128_ps::<0x20>(u2, u6),
            _mm256_permute2f128_ps::<0x20>(u3, u7),
            _mm256_permute2f128_ps::<0x31>(u0, u4),
            _mm256_permute2f128_ps::<0x31>(u1, u5),
            _mm256_permute2f128_ps::<0x31>(u2, u6),
            _mm256_permute2f128_ps::<0x31>(u3, u7),
        ]
    }

    /// Transpose a 4x4 block.
    #[inline]
    #[target_feature(enable = "sse2")]
    fn transpose4(r: [__m128; 4]) -> [__m128; 4] {
        let t0 = _mm_unpacklo_ps(r[0], r[1]);
        let t1 = _mm_unpacklo_ps(r[2], r[3]);
        let t2 = _mm_unpackhi_ps(r[0], r[1]);
        let t3 = _mm_unpackhi_ps(r[2], r[3]);
        [_mm_movelh_ps(t0, t1), _mm_movehl_ps(t1, t0), _mm_movelh_ps(t2, t3), _mm_movehl_ps(t3, t2)]
    }

    /// The up to `N` source rows of a block; missing rows repeat the last one (they
    /// are computed and thrown away).
    #[inline(always)]
    fn block_rows<const N: usize>(src: &[u8], ss: usize, n: usize, w: usize) -> [&[u8]; N] {
        let mut rows = [&src[..w]; N];
        for (r, row) in rows.iter_mut().enumerate() {
            let r = r.min(n - 1);
            *row = &src[r * ss..r * ss + w];
        }
        rows
    }

    /// Horizontal pass of a block of `chunk.len() / w` rows (1 to [`HB8`]), see
    /// `hrows_portable`. `t` is scratch of at least `HB8 * w` floats. Rows are turned on
    /// their side eight columns at a time, on the way into the first and out of the last
    /// recursion.
    ///
    /// # Safety
    /// The CPU supports AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn hblock_avx2(
        src: &[u8],
        ss: usize,
        chunk: &mut [f32],
        w: usize,
        c: Coef,
        steps: usize,
        t: &mut [f32],
    ) {
        const G: usize = HB8 / 8;
        let n = chunk.len() / w;
        assert!((1..=HB8).contains(&n) && w >= 1 && steps >= 1);
        let t = &mut t[..HB8 * w];
        let rows: [&[u8]; HB8] = block_rows(src, ss, n, w);
        let wv = w & !7;
        let (nu, b) = (_mm256_set1_ps(c.nu), _mm256_set1_ps(c.bscale));
        let zero = _mm256_setzero_ps();
        // Column `x` of the block goes to `t[x * HB8..][..HB8]`, row `r` in lane `r`.
        let mut p = [zero; G];
        for x in (0..wv).step_by(8) {
            let mut cols = [[zero; 8]; G];
            for (g, cols) in cols.iter_mut().enumerate() {
                let mut v = [zero; 8];
                for (v, row) in v.iter_mut().zip(&rows[g * 8..]) {
                    let s: [u8; 8] = row[x..x + 8].try_into().unwrap();
                    let s = _mm_cvtsi64_si128(i64::from_le_bytes(s));
                    *v = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(s));
                }
                *cols = transpose8(v);
            }
            for (j, out) in t[x * HB8..][..8 * HB8].as_chunks_mut::<HB8>().0.iter_mut().enumerate() {
                for g in 0..G {
                    let v = cols[g][j];
                    p[g] = if x + j == 0 { _mm256_mul_ps(v, b) } else { _mm256_add_ps(v, _mm256_mul_ps(nu, p[g])) };
                    st8(&mut out[g * 8..], p[g]);
                }
            }
        }
        for x in wv..w {
            for g in 0..G {
                let v: [f32; 8] = std::array::from_fn(|i| rows[g * 8 + i][x] as f32);
                p[g] = if x == 0 { _mm256_mul_ps(ld8(&v), b) } else { _mm256_add_ps(ld8(&v), _mm256_mul_ps(nu, p[g])) };
                st8(&mut t[x * HB8 + g * 8..], p[g]);
            }
        }
        for step in 0..steps {
            if step > 0 {
                for (x, col) in t.as_chunks_mut::<HB8>().0.iter_mut().enumerate() {
                    for (g, p) in p.iter_mut().enumerate() {
                        let v = ld8(&col[g * 8..]);
                        *p = if x == 0 { _mm256_mul_ps(v, b) } else { _mm256_add_ps(v, _mm256_mul_ps(nu, *p)) };
                        st8(&mut col[g * 8..], *p);
                    }
                }
            }
            if step + 1 < steps {
                for (x, col) in t.as_chunks_mut::<HB8>().0.iter_mut().enumerate().rev() {
                    for (g, p) in p.iter_mut().enumerate() {
                        let v = ld8(&col[g * 8..]);
                        *p = if x == w - 1 { _mm256_mul_ps(v, b) } else { _mm256_add_ps(v, _mm256_mul_ps(nu, *p)) };
                        st8(&mut col[g * 8..], *p);
                    }
                }
            }
        }
        // The way back of the last step.
        for x in (wv..w).rev() {
            for g in 0..G {
                let v = ld8(&t[x * HB8 + g * 8..]);
                p[g] = if x == w - 1 { _mm256_mul_ps(v, b) } else { _mm256_add_ps(v, _mm256_mul_ps(nu, p[g])) };
                let mut lanes = [0f32; 8];
                st8(&mut lanes, p[g]);
                for r in g * 8..n.min(g * 8 + 8) {
                    chunk[r * w + x] = lanes[r - g * 8];
                }
            }
        }
        for x in (0..wv).step_by(8).rev() {
            let mut cols = [[zero; 8]; G];
            for (j, col) in t[x * HB8..][..8 * HB8].as_chunks::<HB8>().0.iter().enumerate().rev() {
                for g in 0..G {
                    let v = ld8(&col[g * 8..]);
                    p[g] = if x + j == w - 1 { _mm256_mul_ps(v, b) } else { _mm256_add_ps(v, _mm256_mul_ps(nu, p[g])) };
                    cols[g][j] = p[g];
                }
            }
            for (g, cols) in cols.into_iter().enumerate() {
                for (r, row) in (g * 8..n).zip(transpose8(cols)) {
                    st8(&mut chunk[r * w + x..], row);
                }
            }
        }
    }

    /// Vertical pass of a strip, and its samples as bytes. 64 columns at a time: their eight
    /// vectors stay in registers from row to row, and hide the latency of the recursion.
    ///
    /// # Safety
    /// The CPU supports AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn vstrip_avx2(rows: &mut [&mut [f32]], out: &mut [&mut [u8]], c: Coef, steps: usize, post: f32) {
        let w = rows[0].len();
        let mut x = 0;
        while x + 64 <= w {
            vcols::<8>(rows, out, x, c, steps, post);
            x += 64;
        }
        while x + 8 <= w {
            vcols::<1>(rows, out, x, c, steps, post);
            x += 8;
        }
        for x in x..w {
            let mut col: Vec<f32> = rows.iter().map(|r| r[x]).collect();
            super::iir_line(&mut col, c, steps);
            for (out, v) in out.iter_mut().zip(col) {
                out[x] = quant1(v * post);
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    fn vcols<const V: usize>(
        rows: &mut [&mut [f32]],
        out: &mut [&mut [u8]],
        x: usize,
        c: Coef,
        steps: usize,
        post: f32,
    ) {
        let (nu, b) = (_mm256_set1_ps(c.nu), _mm256_set1_ps(c.bscale));
        let (k, lo, hi) = (_mm256_set1_ps(post), _mm256_setzero_ps(), _mm256_set1_ps(255.0));
        let mut p = [lo; V];
        for step in 0..steps {
            for (y, row) in rows.iter_mut().enumerate() {
                let row = &mut row[x..x + 8 * V];
                for (p, row) in p.iter_mut().zip(row.as_chunks_mut::<8>().0) {
                    let v = ld8(row);
                    *p = if y == 0 { _mm256_mul_ps(v, b) } else { _mm256_add_ps(v, _mm256_mul_ps(nu, *p)) };
                    st8(row, *p);
                }
            }
            let end = rows.len() - 1;
            for (y, (row, out)) in rows.iter_mut().zip(out.iter_mut()).enumerate().rev() {
                let (row, out) = (&mut row[x..x + 8 * V], &mut out[x..x + 8 * V]);
                for ((p, row), out) in p.iter_mut().zip(row.as_chunks_mut::<8>().0).zip(out.as_chunks_mut::<8>().0) {
                    let v = ld8(row);
                    *p = if y == end { _mm256_mul_ps(v, b) } else { _mm256_add_ps(v, _mm256_mul_ps(nu, *p)) };
                    if step + 1 < steps {
                        st8(row, *p);
                    } else {
                        // (see `quant_avx2`)
                        let v = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(*p, k), lo), hi);
                        let i = _mm256_cvtps_epi32(v);
                        let i = _mm_packs_epi32(_mm256_castsi256_si128(i), _mm256_extracti128_si256::<1>(i));
                        *out = _mm_cvtsi128_si64(_mm_packus_epi16(i, i)).to_le_bytes();
                    }
                }
            }
        }
    }

    /// [`hblock_avx2`] with four SSE vectors per column.
    #[target_feature(enable = "sse2")]
    #[allow(clippy::too_many_arguments)]
    pub fn hblock_sse2(src: &[u8], ss: usize, chunk: &mut [f32], w: usize, c: Coef, steps: usize, t: &mut [f32]) {
        let n = chunk.len() / w;
        assert!((1..=HB).contains(&n) && w >= 1);
        let t = &mut t[..HB * w];
        let rows: [&[u8]; HB] = block_rows(src, ss, n, w);
        let wv = w & !3;
        let zero = _mm_setzero_si128();
        for x in (0..wv).step_by(4) {
            for g in 0..4 {
                let mut v = [_mm_setzero_ps(); 4];
                for (i, v) in v.iter_mut().enumerate() {
                    let s: [u8; 4] = rows[g * 4 + i][x..x + 4].try_into().unwrap();
                    let b = _mm_cvtsi32_si128(i32::from_le_bytes(s));
                    *v = _mm_cvtepi32_ps(_mm_unpacklo_epi16(_mm_unpacklo_epi8(b, zero), zero));
                }
                for (j, col) in transpose4(v).into_iter().enumerate() {
                    st4(&mut t[(x + j) * HB + g * 4..], col);
                }
            }
        }
        for x in wv..w {
            for (r, row) in rows.iter().enumerate() {
                t[x * HB + r] = row[x] as f32;
            }
        }

        let (nu, b) = (_mm_set1_ps(c.nu), _mm_set1_ps(c.bscale));
        let last = (w - 1) * HB;
        for _ in 0..steps {
            let mut p = [_mm_setzero_ps(); 4];
            for (g, p) in p.iter_mut().enumerate() {
                *p = _mm_mul_ps(ld4(&t[g * 4..]), b);
                st4(&mut t[g * 4..], *p);
            }
            for col in t[HB..].chunks_exact_mut(HB) {
                for (g, p) in p.iter_mut().enumerate() {
                    *p = _mm_add_ps(ld4(&col[g * 4..]), _mm_mul_ps(nu, *p));
                    st4(&mut col[g * 4..], *p);
                }
            }
            for (g, p) in p.iter_mut().enumerate() {
                *p = _mm_mul_ps(*p, b);
                st4(&mut t[last + g * 4..], *p);
            }
            for col in t[..last].chunks_exact_mut(HB).rev() {
                for (g, p) in p.iter_mut().enumerate() {
                    *p = _mm_add_ps(ld4(&col[g * 4..]), _mm_mul_ps(nu, *p));
                    st4(&mut col[g * 4..], *p);
                }
            }
        }

        for x in (0..wv).step_by(4) {
            for g in 0..4 {
                let mut v = [_mm_setzero_ps(); 4];
                for (j, v) in v.iter_mut().enumerate() {
                    *v = ld4(&t[(x + j) * HB + g * 4..]);
                }
                for (i, row) in transpose4(v).into_iter().enumerate() {
                    let r = g * 4 + i;
                    if r < n {
                        st4(&mut chunk[r * w + x..], row);
                    }
                }
            }
        }
        for x in wv..w {
            for r in 0..n {
                chunk[r * w + x] = t[x * HB + r];
            }
        }
    }

    /// `dst[i] += nu * src[i]` over the common length.
    ///
    /// # Safety
    /// The CPU supports AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn axpy_avx2(dst: &mut [f32], src: &[f32], nu: f32) {
        let k = _mm256_set1_ps(nu);
        let mut d = dst.chunks_exact_mut(8);
        let mut s = src.chunks_exact(8);
        for (d, s) in (&mut d).zip(&mut s) {
            st8(d, _mm256_add_ps(ld8(d), _mm256_mul_ps(k, ld8(s))));
        }
        for (d, s) in d.into_remainder().iter_mut().zip(s.remainder()) {
            *d += nu * *s;
        }
    }

    /// `dst[i] += nu * src[i]` over the common length.
    #[target_feature(enable = "sse2")]
    pub fn axpy_sse2(dst: &mut [f32], src: &[f32], nu: f32) {
        let k = _mm_set1_ps(nu);
        let mut d = dst.chunks_exact_mut(4);
        let mut s = src.chunks_exact(4);
        for (d, s) in (&mut d).zip(&mut s) {
            st4(d, _mm_add_ps(ld4(d), _mm_mul_ps(k, ld4(s))));
        }
        for (d, s) in d.into_remainder().iter_mut().zip(s.remainder()) {
            *d += nu * *s;
        }
    }

    /// `dst[i] = quant1(src[i] * post)` over the common length. `cvtps2dq` rounds to
    /// nearest even (the default MXCSR mode, which Rust code never changes) and
    /// `maxps` returns its second operand for a NaN, which gives 0 as in `quant1`.
    ///
    /// # Safety
    /// The CPU supports AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn quant_avx2(src: &[f32], dst: &mut [u8], post: f32) {
        let (k, lo, hi) = (_mm256_set1_ps(post), _mm256_setzero_ps(), _mm256_set1_ps(255.0));
        let mut d = dst.chunks_exact_mut(8);
        let mut s = src.chunks_exact(8);
        for (d, s) in (&mut d).zip(&mut s) {
            let v = _mm256_min_ps(_mm256_max_ps(_mm256_mul_ps(ld8(s), k), lo), hi);
            let i = _mm256_cvtps_epi32(v);
            let w = _mm_packs_epi32(_mm256_castsi256_si128(i), _mm256_extracti128_si256::<1>(i));
            let b = _mm_cvtsi128_si64(_mm_packus_epi16(w, w));
            d.copy_from_slice(&b.to_le_bytes());
        }
        for (d, s) in d.into_remainder().iter_mut().zip(s.remainder()) {
            *d = quant1(*s * post);
        }
    }

    /// `dst[i] = quant1(src[i] * post)` over the common length (see [`quant_avx2`]).
    #[target_feature(enable = "sse2")]
    pub fn quant_sse2(src: &[f32], dst: &mut [u8], post: f32) {
        let (k, lo, hi) = (_mm_set1_ps(post), _mm_setzero_ps(), _mm_set1_ps(255.0));
        let mut d = dst.chunks_exact_mut(8);
        let mut s = src.chunks_exact(8);
        for (d, s) in (&mut d).zip(&mut s) {
            let a = _mm_min_ps(_mm_max_ps(_mm_mul_ps(ld4(&s[0..]), k), lo), hi);
            let c = _mm_min_ps(_mm_max_ps(_mm_mul_ps(ld4(&s[4..]), k), lo), hi);
            let w = _mm_packs_epi32(_mm_cvtps_epi32(a), _mm_cvtps_epi32(c));
            let b = _mm_cvtsi128_si64(_mm_packus_epi16(w, w));
            d.copy_from_slice(&b.to_le_bytes());
        }
        for (d, s) in d.into_remainder().iter_mut().zip(s.remainder()) {
            *d = quant1(*s * post);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    /// The filter written out sample by sample, with the library rounding.
    #[allow(clippy::too_many_arguments)]
    fn reference(src: &Plane, w: usize, h: usize, ch: Option<Coef>, cv: Option<Coef>, steps: usize) -> Vec<u8> {
        let mut f: Vec<f32> = (0..w * h).map(|i| src.data[i / w * src.stride + i % w] as f32).collect();
        if let Some(c) = ch {
            for row in f.chunks_mut(w) {
                iir_line(row, c, steps);
            }
        }
        if let Some(c) = cv {
            for x in 0..w {
                let mut col: Vec<f32> = (0..h).map(|y| f[y * w + x]).collect();
                iir_line(&mut col, c, steps);
                for (y, v) in col.into_iter().enumerate() {
                    f[y * w + x] = v;
                }
            }
        }
        let post = ch.map_or(1.0, |c| c.postscale) * cv.map_or(1.0, |c| c.postscale);
        f.iter().map(|v| (*v * post).clamp(0.0, 255.0).round_ties_even() as u8).collect()
    }

    #[test]
    fn rounding_matches_round_ties_even() {
        for k in -2000..=(256 * 256 + 2000) {
            let v = k as f32 / 256.0;
            for v in [v, f32::from_bits(v.to_bits() + 1), f32::from_bits(v.to_bits().wrapping_sub(1))] {
                assert_eq!(quant1(v), v.clamp(0.0, 255.0).round_ties_even() as u8, "{v}");
            }
        }
        for v in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0, 1e30, -1e30, f32::MIN_POSITIVE] {
            assert_eq!(quant1(v), v.clamp(0.0, 255.0).round_ties_even() as u8, "{v}");
        }
    }

    /// Every kernel family the CPU can run gives the bytes of the sample-by-sample
    /// reference: block and strip remainders, padded strides, every step count.
    #[test]
    fn every_tier_matches_the_reference() {
        let mut seed = 0x2545_F491u32;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let mut kerns = vec![Kern::Portable];
        for t in cpu::available() {
            let k = Kern::for_tier(t);
            if !kerns.contains(&k) {
                kerns.push(k);
            }
        }
        #[cfg(target_arch = "x86_64")]
        assert!(kerns.contains(&Kern::Sse2));
        let sizes =
            [(1, 1), (1, 9), (3, 7), (15, 16), (16, 16), (17, 33), (31, 5), (64, 48), (67, 50), (130, 37), (203, 19)];
        let params = [(3.0, 3.0, 1), (0.7, 5.0, 2), (4.0, 0.0, 3), (0.0, 2.0, 1), (20.0, 0.3, 6), (1.5, 1.5, 4)];
        for (w, h) in sizes {
            for (i, (sh, sv, steps)) in params.into_iter().enumerate() {
                let ss = w + (rnd() % 5) as usize;
                let mut data: Vec<u8> = (0..ss * h).map(|_| (rnd() >> 24) as u8).collect();
                if i % 3 == 2 {
                    // Hard edges between the extremes.
                    for v in data.iter_mut() {
                        *v = if *v & 0x30 == 0 { 0 } else { 255 };
                    }
                }
                let src = Plane { data: data.into(), stride: ss };
                let (ch, cv) = (coef(sh, steps), coef(sv, steps));
                let want = reference(&src, w, h, ch, cv, steps);
                for k in &kerns {
                    let mut dst = Plane { data: vec![0xAA; w * h].into(), stride: w };
                    let mut buf = Vec::new();
                    gblur_plane(*k, &src, &mut dst, &mut buf, w, h, ch, cv, steps);
                    assert_eq!(dst.data, want, "{k:?} {w}x{h} sigma {sh}/{sv} steps {steps}");
                }
            }
        }
    }

    /// The row kernels on their own, at every length around the vector sizes.
    #[test]
    fn row_kernels_match_portable() {
        let kerns: Vec<Kern> = cpu::available().map(Kern::for_tier).collect();
        let src: Vec<f32> = (0..41).map(|i| (i * 37 % 1021) as f32 * 0.37 - 40.0).collect();
        for n in 0..=40 {
            for k in &kerns {
                let (mut a, mut b) = (src[1..1 + n].to_vec(), src[1..1 + n].to_vec());
                axpy(*k, &mut a, &src[..n], 0.71);
                axpy_portable(&mut b, &src[..n], 0.71);
                assert_eq!(a, b, "{k:?} axpy {n}");
                let (mut qa, mut qb) = (vec![7u8; n], vec![9u8; n]);
                quant(*k, &src[..n], &mut qa, 0.93);
                quant_portable(&src[..n], &mut qb, 0.93);
                assert_eq!(qa, qb, "{k:?} quant {n}");
            }
        }
    }

    #[test]
    fn identity_and_flat() {
        assert_identity("gblur", "sigma=0", PixelFormat::Yuv420p);
        assert_identity("gblur", "sigma=3:planes=0", PixelFormat::Yuv444p);
        assert_timestamps("gblur", "sigma=2", PixelFormat::Yuv420p);
        // A flat picture is a fixed point of the (normalised) filter.
        let f = solid(PixelFormat::Yuv420p, 48, 32, &[90, 60, 200]);
        let o = &run_ok("gblur", "sigma=4:steps=3", vec![f.clone()])[0];
        assert!(max_diff(o, &f) <= 1);
        assert!(run("gblur", "sigma=-1", vec![f.clone()]).is_err());
        assert!(run("gblur", "steps=7", vec![f]).is_err());
        let _ = run_ok("gblur", "sigma=10", clip(PixelFormat::Yuv420p, 2, 2, 1));
        let _ = run_ok("gblur", "sigma=10", clip(PixelFormat::Gray8, 1, 1, 1));
    }

    #[test]
    fn impulse_response_is_gaussian_like() {
        let mut f = solid(PixelFormat::Gray8, 33, 33, &[0]);
        f.planes[0].data[16 * 33 + 16] = 255;
        let o = &run_ok("gblur", "sigma=2:steps=4", vec![f])[0];
        let d = &o.planes[0].data;
        let at = |x: usize, y: usize| d[y * 33 + x] as i32;
        // Symmetric, monotonically decreasing, energy preserving (within rounding).
        assert_eq!(at(14, 16), at(18, 16));
        assert_eq!(at(16, 13), at(16, 19));
        assert!((at(15, 16) - at(16, 15)).abs() <= 1);
        assert!(at(16, 16) > at(17, 16) && at(17, 16) > at(19, 16));
        let sum: i32 = d.iter().map(|v| *v as i32).sum();
        assert!((sum - 255).abs() < 40, "sum {sum}");
        // Peak of a true 2-D Gaussian with sigma 2 is 255 / (2*pi*4) = 10.1; the recursive
        // approximation is a little more peaked.
        assert!((8..=15).contains(&at(16, 16)), "peak {}", at(16, 16));
    }

    #[test]
    fn sigma_v_only_blurs_vertically() {
        let mut f = solid(PixelFormat::Gray8, 16, 16, &[0]);
        for y in 0..16 {
            f.planes[0].data[y * 16 + 8] = 200;
        }
        // A vertical line is invariant under a purely vertical blur.
        let o = &run_ok("gblur", "sigma=0:sigmaV=3", vec![f.clone()])[0];
        assert!(max_diff(o, &f) <= 1);
        let o = &run_ok("gblur", "sigma=3:sigmaV=0", vec![f.clone()])[0];
        assert!(o.planes[0].data[8] < 100 && o.planes[0].data[7] > 10);
    }

    #[test]
    fn matches_ffmpeg() {
        let frames = clip(PixelFormat::Yuv420p, 160, 120, 2);
        for args in
            ["sigma=0.5", "sigma=5", "sigma=2:steps=3", "sigma=8:steps=2:sigmaV=1.5:planes=1", "sigma=0:sigmaV=4"]
        {
            assert_matches_ffmpeg("gblur", args, &format!("gblur={args}"), &frames, 55.0);
        }
    }
}
