//! Fast path of the 8-bit single-channel scaler for "rational" ratios.
//!
//! When `dst / src` reduces to `p / q` with small `p` and `q` (2/3 for 1080p → 720p,
//! 3/2 the other way, 1/2, 2/1, 3/4, 4/3, 1/3 ...) the horizontal filter repeats every
//! `p` output samples while the source advances by `q` samples. The source row is then
//! split into `q` de-interleaved rows of centred 16-bit samples and every output phase
//! becomes a plain sum of scaled, shifted rows: no per-pixel gather, eight outputs of
//! every phase per SIMD step. The vertical pass reads a small ring of horizontally
//! scaled rows (it stays in L1) and is a multiply-accumulate over whole rows as well.
//!
//! Arithmetic (identical in the NEON and the portable code, see the tests):
//!
//! * samples are centred and scaled to Q8: `(s - 128) << 8`;
//! * a tap is `sqrdmulh(sample, coef)` = `(sample * coef + 2^14) >> 15` with Q14
//!   coefficients, summed with wrapping 16-bit adds; the horizontal pass therefore
//!   yields Q7. The vertical pass doubles its coefficients when they all fit (every
//!   `|coef| < 1.0`, i.e. always but for pass-through rows), which keeps Q7; otherwise
//!   it yields Q6;
//! * the result is `(acc + half) >> 7` (or `>> 6`) saturated to `-128..=127`, plus 128.
//!
//! On CPUs with the RDM extension (every Apple Silicon core) the multiply and the add
//! are one instruction, `sqrdmlah`. That one accumulates with saturation, so it is only
//! used when the sum of the absolute coefficients proves that no partial sum can leave
//! the 16-bit range — then saturating and wrapping adds are the same thing.
//!
//! On x86-64 the same passes exist for SSSE3 (`pmulhrsw`, eight samples per step) and
//! AVX2 (sixteen), selected per row from [`fffmpeg_core::cpu::tier`]. `pmulhrsw` is
//! `sqrdmulh` without the saturation, which only matters for `-32768 * -32768`; a
//! filter with a coefficient of -32768 (not something a real kernel produces) is
//! therefore left to the portable code. CPUs without SSSE3 run the portable form of
//! the same arithmetic, so the output does not depend on the tier.
use crate::resample::{AxisFilter, Scratch};
use fffmpeg_core::cpu::Tier;

/// Rounding doubling multiply returning the high half (the NEON `sqrdmulh`).
#[inline(always)]
fn qrdmulh(a: i16, c: i16) -> i16 {
    ((a as i32 * c as i32 + (1 << 14)) >> 15).clamp(-32768, 32767) as i16
}

/// Centre an 8-bit sample and scale it to Q8.
#[inline(always)]
fn cen(s: u8) -> i16 {
    (((s ^ 0x80) as i8) as i16) << 8
}

/// Final rounding of a Q`SH` accumulator.
#[inline(always)]
fn finish<const SH: u32>(acc: i16) -> u8 {
    (((acc as i32 + (1 << (SH - 1))) >> SH).clamp(-128, 127) + 128) as u8
}

/// One tap of a phase: `d[base + j] * c`, `d` being the de-interleaved source row.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(any(target_arch = "aarch64", target_arch = "x86_64")), allow(dead_code))]
struct Tap {
    base: isize,
    c: i16,
}

/// A horizontal filter that repeats every `p` outputs / `q` inputs.
#[derive(Clone, Debug)]
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
pub struct PeriodicH {
    p: usize,
    q: usize,
    /// Source row length.
    sw: usize,
    /// Length of one de-interleaved row (`ceil(sw / q)`).
    dl: usize,
    /// Periods `j0..j1` (outputs `p * j0 .. p * j1`) follow the pattern exactly.
    j0: usize,
    j1: usize,
    /// Taps per phase (phases with fewer taps are padded with zero coefficients).
    n: usize,
    /// `n` taps for each of the `p` phases.
    taps: Vec<Tap>,
    /// Largest magnitude a horizontally filtered sample can have (any row of the filter).
    bound: i32,
    /// Use the fused multiply-accumulate instruction in the horizontal pass.
    rdm_h: bool,
    /// The CPU has it.
    rdm_cpu: bool,
    /// Tier of the x86-64 kernels for this filter ([`Tier::Scalar`]: portable code).
    #[cfg(target_arch = "x86_64")]
    tier: Tier,
    /// Tier of the vertical pass (the process tier).
    #[cfg(target_arch = "x86_64")]
    vtier: Tier,
}

/// The tier the x86-64 kernels may use for a filter with these coefficients: they
/// multiply without saturation, which differs from `qrdmulh` for a coefficient of
/// -32768 only.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
fn simd_tier(coefs: &[i16], tier: Tier) -> Tier {
    if tier >= Tier::Ssse3 && coefs.iter().all(|c| *c != i16::MIN) {
        tier
    } else {
        Tier::Scalar
    }
}

/// Partial sums below this magnitude cannot saturate (leaves room for the rounding of
/// every tap).
const SAT_LIMIT: i64 = 32700;

#[cfg(target_arch = "aarch64")]
fn cpu_has_rdm() -> bool {
    std::arch::is_aarch64_feature_detected!("rdm")
}
#[cfg(not(target_arch = "aarch64"))]
fn cpu_has_rdm() -> bool {
    false
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

impl PeriodicH {
    /// Find the periodic structure of `f` (mapping `sw` onto `dw` samples). The rows of
    /// the periodic range are rewritten to the reference period (they may differ from
    /// it by one unit of the last place), so the generic per-row evaluation and the
    /// periodic one use the very same numbers.
    pub fn detect(f: &mut AxisFilter, sw: usize, dw: usize) -> Option<PeriodicH> {
        if f.identity || sw == 0 || dw == 0 || f.offs.len() != dw || f.coefs.len() != dw * f.taps {
            return None;
        }
        let g = gcd(sw, dw);
        let (p, q) = (dw / g, sw / g);
        if p > 4 || q > 4 || g < 16 {
            return None;
        }
        let taps = f.taps;
        let jr = g / 2;
        // Non-zero taps of the reference period, positions relative to `q * jr`.
        let refs: Vec<Vec<(i64, i16)>> = (0..p)
            .map(|ph| {
                let i = p * jr + ph;
                (0..taps)
                    .filter(|&k| f.coefs[i * taps + k] != 0)
                    .map(|k| (f.offs[i] as i64 + k as i64 - (q * jr) as i64, f.coefs[i * taps + k]))
                    .collect()
            })
            .collect();
        let matches = |f: &AxisFilter, j: usize| -> bool {
            (0..p).all(|ph| {
                let i = p * j + ph;
                let o = f.offs[i] as i64;
                let r = &refs[ph];
                let row_ok = (0..taps).all(|k| {
                    let m = o + k as i64 - (q * j) as i64;
                    let rc = r.iter().find(|t| t.0 == m).map_or(0, |t| t.1 as i32);
                    (f.coefs[i * taps + k] as i32 - rc).abs() <= 1
                });
                row_ok
                    && r.iter().all(|t| {
                        let a = (q * j) as i64 + t.0;
                        a >= o && a < o + taps as i64
                    })
            })
        };
        let (mut j0, mut j1) = (jr, jr + 1);
        while j0 > 0 && matches(f, j0 - 1) {
            j0 -= 1;
        }
        while j1 < g && matches(f, j1) {
            j1 += 1;
        }
        if j1 - j0 < 8 {
            return None;
        }
        for j in j0..j1 {
            for (ph, r) in refs.iter().enumerate() {
                let i = p * j + ph;
                let row = &mut f.coefs[i * taps..(i + 1) * taps];
                row.fill(0);
                for t in r {
                    row[((q * j) as i64 + t.0 - f.offs[i] as i64) as usize] = t.1;
                }
            }
        }
        let dl = sw.div_ceil(q);
        let n = refs.iter().map(|r| r.len()).max().unwrap_or(0);
        if n == 0 || refs.iter().any(|r| r.is_empty()) {
            return None;
        }
        let mut all = Vec::with_capacity(p * n);
        for r in &refs {
            let start = all.len();
            for &(m, c) in r {
                // Source sample `q * j + m` is sample `j + a` of de-interleaved row `row`.
                let (a, row) = (m.div_euclid(q as i64), m.rem_euclid(q as i64) as usize);
                // Every period in range must read inside the row (`matches` implies it).
                let (lo, hi) = (j0 as i64 + a, j1 as i64 - 1 + a);
                if lo < 0 || hi as usize >= dl || hi as usize * q + row >= sw {
                    return None;
                }
                all.push(Tap { base: (row * dl) as isize + a as isize, c });
            }
            // Pad with taps that read a valid sample and contribute nothing.
            let first = all[start];
            all.resize(start + n, Tap { base: first.base, c: 0 });
        }
        // A Q8 sample times a Q14 tap is at most `|tap|` in Q7, so a row of the filter
        // yields at most the sum of its absolute taps (plus half a unit per tap).
        let bound =
            f.coefs.chunks_exact(taps).map(|r| r.iter().map(|c| (*c as i32).abs()).sum::<i32>()).max().unwrap_or(0)
                + taps as i32;
        let rdm_cpu = cpu_has_rdm();
        let rdm_h = rdm_cpu && (bound as i64) < SAT_LIMIT;
        Some(PeriodicH {
            p,
            q,
            sw,
            dl,
            j0,
            j1,
            n,
            taps: all,
            bound,
            rdm_h,
            rdm_cpu,
            #[cfg(target_arch = "x86_64")]
            tier: simd_tier(&f.coefs, fffmpeg_core::cpu::tier()),
            #[cfg(target_arch = "x86_64")]
            vtier: fffmpeg_core::cpu::tier(),
        })
    }

    /// Tier of the vertical pass that goes with this filter.
    #[inline(always)]
    fn vertical_tier(&self) -> Tier {
        #[cfg(target_arch = "x86_64")]
        {
            // Not `self.tier`: that one is lowered when the horizontal coefficients
            // rule the kernels out, which says nothing about the vertical ones.
            self.vtier
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Tier::Scalar
        }
    }

    /// Scratch samples needed by [`PeriodicH::row`]: the de-interleaved source row
    /// and (for the portable code) one accumulator per period.
    pub fn split_len(&self) -> usize {
        self.q * self.dl + (self.j1 - self.j0)
    }

    /// Horizontal pass of one row: `src` (8-bit) to `out` (Q7, centred).
    #[inline]
    pub fn row(&self, f: &AxisFilter, src: &[u8], d: &mut [i16], out: &mut [i16]) {
        let dw = f.offs.len();
        let Some(src) = src.get(..self.sw) else { return };
        #[cfg(target_arch = "aarch64")]
        if d.len() >= self.split_len()
            && out.len() >= dw
            && self.p * self.j1 <= dw
            && self.taps.len() == self.p * self.n
        {
            // SAFETY: `src` is exactly the `sw` samples the filter was detected for and
            // `d` holds `q * ceil(sw / q)` samples, so the split stays in bounds;
            // `detect` checked that every tap of the periods `j0..j1` reads inside its
            // de-interleaved row, and `out` holds `dw >= p * j1` samples.
            unsafe {
                neon::split(src, self.q, self.dl, d);
                neon::h_periodic(self, d, out);
            }
            h_edges(f, src, out, 0, self.p * self.j0);
            h_edges(f, src, out, self.p * self.j1, dw);
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if self.tier >= Tier::Ssse3
            && d.len() >= self.split_len()
            && out.len() >= dw
            && self.p * self.j1 <= dw
            && self.taps.len() == self.p * self.n
            && self.n > 0
            && self.j1 - self.j0 >= 8
        {
            // SAFETY: as for the NEON path above: `src` is exactly the `sw` samples the
            // filter was detected for, `d` holds the split row, every tap of the
            // periods `j0..j1` (at least eight) reads inside its de-interleaved row and
            // `out` holds `dw >= p * j1` samples. `tier` never exceeds what the CPU
            // supports (`detect` takes it from `cpu::tier`; the tests only force tiers
            // of `cpu::available`).
            unsafe {
                if self.tier >= Tier::Avx2 {
                    x86::row_avx2(self, f, src, d, out)
                } else {
                    x86::row_ssse3(self, f, src, d, out)
                }
            }
            return;
        }
        if d.len() >= self.split_len() && out.len() >= dw {
            self.row_portable(src, d, out);
            h_generic(f, src, out, 0, self.p * self.j0);
            h_generic(f, src, out, self.p * self.j1, dw);
        } else {
            h_generic(f, src, out, 0, dw);
        }
    }

    /// The periodic outputs of a row without intrinsics, in the same arithmetic: the
    /// same split, then one whole-row multiply-accumulate per tap (loops a compiler
    /// vectorises on any target).
    #[cfg_attr(target_arch = "aarch64", allow(dead_code))]
    fn row_portable(&self, src: &[u8], d: &mut [i16], out: &mut [i16]) {
        let (p, q, dl, n) = (self.p, self.q, self.dl, self.n);
        let (j0, m) = (self.j0, self.j1 - self.j0);
        let (rows, acc) = d.split_at_mut(q * dl);
        for (r, row) in rows.chunks_exact_mut(dl).enumerate() {
            for (dv, &sv) in row.iter_mut().zip(src.iter().skip(r).step_by(q)) {
                *dv = cen(sv);
            }
        }
        let acc = &mut acc[..m];
        for (ph, taps) in self.taps.chunks_exact(n).enumerate().take(p) {
            for (k, t) in taps.iter().enumerate() {
                let Some(row) = rows.get((t.base + j0 as isize) as usize..).and_then(|r| r.get(..m)) else { return };
                if k == 0 {
                    for (a, &sv) in acc.iter_mut().zip(row) {
                        *a = qrdmulh(sv, t.c);
                    }
                } else {
                    for (a, &sv) in acc.iter_mut().zip(row) {
                        *a = a.wrapping_add(qrdmulh(sv, t.c));
                    }
                }
            }
            for (o, &a) in out[p * j0 + ph..].iter_mut().step_by(p).zip(acc.iter()) {
                *o = a;
            }
        }
    }
}

/// Outputs `i0..i1` of a horizontal pass (the few at both ends of a row that do not
/// follow the periodic pattern), eight taps per SIMD step.
#[cfg(target_arch = "aarch64")]
#[inline]
fn h_edges(f: &AxisFilter, src: &[u8], out: &mut [i16], i0: usize, i1: usize) {
    let taps = f.taps;
    for i in i0..i1.min(out.len()) {
        let o = f.offs[i] as usize;
        let (Some(s), Some(c)) = (src.get(o..o + taps), f.coefs.get(i * taps..(i + 1) * taps)) else { continue };
        // SAFETY: both slices hold `taps` elements.
        out[i] = unsafe { neon::dot(s, c) };
    }
}

/// Outputs `i0..i1` of a horizontal pass, one dot product per output.
#[inline]
fn h_generic(f: &AxisFilter, src: &[u8], out: &mut [i16], i0: usize, i1: usize) {
    let taps = f.taps;
    for i in i0..i1.min(out.len()) {
        let o = f.offs[i] as usize;
        let (Some(s), Some(c)) = (src.get(o..o + taps), f.coefs.get(i * taps..(i + 1) * taps)) else { continue };
        let mut acc = 0i16;
        for (&sv, &cv) in s.iter().zip(c) {
            acc = acc.wrapping_add(qrdmulh(cen(sv), cv));
        }
        out[i] = acc;
    }
}

/// Vertical pass of one output row. Every tap is `(offset of its row in ring, coef)`;
/// the rows hold at least `dst.len()` Q7 samples. `q15` tells that the coefficients
/// were doubled (see [`vtaps`]), `rdm` that the fused multiply-accumulate may be used
/// (no partial sum can saturate).
#[cfg_attr(not(test), allow(dead_code))]
#[inline]
fn v_row(ring: &[i16], taps: &[(usize, i16)], q15: bool, rdm: bool, dst: &mut [u8]) {
    v_row_tier(fffmpeg_core::cpu::tier(), ring, taps, q15, rdm, dst)
}

/// [`v_row`] on a given tier of the x86-64 kernels (ignored on other targets). `tier`
/// must not exceed what the CPU supports.
#[inline]
fn v_row_tier(tier: Tier, ring: &[i16], taps: &[(usize, i16)], q15: bool, rdm: bool, dst: &mut [u8]) {
    let dw = dst.len();
    if taps.iter().any(|t| t.0 + dw > ring.len()) {
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if dw >= 16 {
        // SAFETY: every tap row holds `dw` samples inside `ring` (checked above) and
        // `dst` holds `dw >= 16` bytes; `rdm` is only set when the CPU has the extension.
        unsafe {
            if q15 {
                neon::v_row::<7>(ring, taps, rdm, dst)
            } else {
                neon::v_row::<6>(ring, taps, rdm, dst)
            }
        };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if dw >= 16 && tier >= Tier::Ssse3 && taps.iter().all(|t| t.1 != i16::MIN) {
        let sh = if q15 { 7 } else { 6 };
        // SAFETY: every tap row holds `dw` samples inside `ring` (checked above), `dst`
        // holds `dw >= 16` bytes and the CPU supports `tier` (see the contract).
        unsafe {
            if tier >= Tier::Avx2 {
                x86::v_avx2(ring, taps, sh, dst)
            } else {
                x86::v_ssse3(ring, taps, sh, dst)
            }
        }
        return;
    }
    let _ = (rdm, tier);
    if q15 {
        v_row_scalar::<7>(ring, taps, dst);
    } else {
        v_row_scalar::<6>(ring, taps, dst);
    }
}

#[inline]
fn v_row_scalar<const SH: u32>(ring: &[i16], taps: &[(usize, i16)], dst: &mut [u8]) {
    let dw = dst.len();
    let Some(&(o0, c0)) = taps.first() else { return };
    // 64 samples at a time through a small accumulator block (vectorises well).
    let mut acc = [0i16; 64];
    let mut x = 0;
    while x < dw {
        let n = (dw - x).min(64);
        for (a, &s) in acc[..n].iter_mut().zip(&ring[o0 + x..o0 + x + n]) {
            *a = qrdmulh(s, c0);
        }
        for &(o, c) in &taps[1..] {
            for (a, &s) in acc[..n].iter_mut().zip(&ring[o + x..o + x + n]) {
                *a = a.wrapping_add(qrdmulh(s, c));
            }
        }
        for (d, &a) in dst[x..x + n].iter_mut().zip(&acc[..n]) {
            *d = finish::<SH>(a);
        }
        x += n;
    }
}

/// Collect the non-zero taps of one output row as `(ring offset, coef)`. Returns
/// whether the coefficients were doubled to Q15 (possible when every one is below 1.0),
/// which halves the rounding error of the pass, and the sum of their magnitudes.
#[inline]
fn vtaps(coefs: &[i16], lo: usize, cap: usize, dw: usize, out: &mut Vec<(usize, i16)>) -> (bool, i64) {
    let q15 = coefs.iter().all(|c| (-16383..=16383).contains(c));
    out.clear();
    let mut sum = 0i64;
    for (k, &c) in coefs.iter().enumerate() {
        if c != 0 {
            let c = if q15 { c * 2 } else { c };
            sum += (c as i64).abs();
            out.push((((lo + k) % cap) * dw, c));
        }
    }
    (q15, sum)
}

/// Scale the output rows `y0..` that fit in `chunk`: horizontal pass into a ring of
/// `v.taps` rows, vertical pass from the ring. `uid` identifies the plane job (0 = do
/// not keep the ring for the next band).
#[allow(clippy::too_many_arguments)]
pub fn band(
    per: &PeriodicH,
    h: &AxisFilter,
    v: &AxisFilter,
    src: &[u8],
    sstride: usize,
    sw: usize,
    y0: usize,
    chunk: &mut [u8],
    dstride: usize,
    uid: u64,
    sc: &mut Scratch,
) {
    let dw = h.offs.len();
    let dh = v.offs.len();
    let cap = v.taps.max(1);
    if dstride == 0 || dw == 0 {
        return;
    }
    let y1 = (y0 + chunk.len().div_ceil(dstride)).min(dh);
    if sc.tmp.len() < cap * dw {
        sc.tmp.resize(cap * dw, 0);
    }
    if sc.split.len() < per.split_len() {
        sc.split.resize(per.split_len(), 0);
    }
    // Source rows `max(start, next - cap)..next` are in the ring (row `r` in slot
    // `r % cap`); a previous band of the same plane job may have left them there.
    let mut valid = uid != 0 && sc.ring_owner == uid;
    let (mut start, mut next) = (sc.ring_start, sc.ring_next);
    sc.ring_owner = 0;
    for (y, drow) in (y0..y1).zip(chunk.chunks_mut(dstride)) {
        let lo = v.offs[y] as usize;
        let hi = lo + cap;
        if !valid || lo > next || lo < start.max(next.saturating_sub(cap)) {
            start = lo;
            next = lo;
            valid = true;
        }
        while next < hi {
            let slot = next % cap;
            let Some(srow) = src.get(next * sstride..next * sstride + sw) else { return };
            per.row(h, srow, &mut sc.split, &mut sc.tmp[slot * dw..(slot + 1) * dw]);
            next += 1;
        }
        let (q15, sum) = vtaps(&v.coefs[y * cap..(y + 1) * cap], lo, cap, dw, &mut sc.vtaps);
        // A tap contributes at most `|sample| * |coef| / 2^15` (plus half a unit).
        let rdm = per.rdm_cpu && (per.bound as i64 * sum / 32768 + cap as i64) < SAT_LIMIT;
        let Some(drow) = drow.get_mut(..dw) else { return };
        v_row_tier(per.vertical_tier(), &sc.tmp, &sc.vtaps, q15, rdm, drow);
    }
    if valid {
        sc.ring_owner = uid;
        sc.ring_start = start;
        sc.ring_next = next;
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{cen, PeriodicH, Tap};
    use core::arch::aarch64::*;

    /// Centre 16 samples and scale them to Q8.
    #[inline(always)]
    unsafe fn store16(v: uint8x16_t, dst: *mut i16) {
        // Flipping the top bit turns the unsigned sample into `s - 128`.
        let v = veorq_u8(v, vdupq_n_u8(0x80));
        vst1q_s16(dst, vreinterpretq_s16_u16(vshll_n_u8::<8>(vget_low_u8(v))));
        vst1q_s16(dst.add(8), vreinterpretq_s16_u16(vshll_high_n_u8::<8>(v)));
    }

    /// `acc + sqrdmulh(x, c)`: one instruction with RDM (saturating, which the caller
    /// has proven equal to wrapping), two without.
    #[inline(always)]
    unsafe fn mla<const RDM: bool>(acc: int16x8_t, x: int16x8_t, c: int16x8_t) -> int16x8_t {
        if RDM {
            vqrdmlahq_s16(acc, x, c)
        } else {
            vaddq_s16(acc, vqrdmulhq_s16(x, c))
        }
    }

    /// Wrapping dot product of centred samples and coefficients (`sqrdmulh` per tap).
    ///
    /// # Safety
    /// `s` and `c` must have the same length.
    #[inline]
    pub unsafe fn dot(s: &[u8], c: &[i16]) -> i16 {
        let n = s.len();
        let (sp, cp) = (s.as_ptr(), c.as_ptr());
        let mut acc = vdupq_n_s16(0);
        let mut k = 0;
        while k + 8 <= n {
            let x = vshll_n_u8::<8>(veor_u8(vld1_u8(sp.add(k)), vdup_n_u8(0x80)));
            acc = vaddq_s16(acc, vqrdmulhq_s16(vreinterpretq_s16_u16(x), vld1q_s16(cp.add(k))));
            k += 8;
        }
        // The lanes are added modulo 2^16, like the scalar wrapping adds.
        let mut sum = vaddvq_s16(acc);
        while k < n {
            sum = sum.wrapping_add(super::qrdmulh(cen(*sp.add(k)), *cp.add(k)));
            k += 1;
        }
        sum
    }

    /// De-interleave `src` into `q` rows of `dl` centred Q8 samples: `d[r * dl + n] =
    /// cen(src[q * n + r])`.
    ///
    /// # Safety
    /// `d` must hold `q * dl` samples and `dl >= ceil(src.len() / q)`.
    #[inline]
    pub unsafe fn split(src: &[u8], q: usize, dl: usize, d: &mut [i16]) {
        let sw = src.len();
        let (s, dp) = (src.as_ptr(), d.as_mut_ptr());
        let blocks = sw / (16 * q);
        match q {
            1 => {
                for b in 0..blocks {
                    store16(vld1q_u8(s.add(16 * b)), dp.add(16 * b));
                }
            }
            2 => {
                for b in 0..blocks {
                    let v = vld2q_u8(s.add(32 * b));
                    store16(v.0, dp.add(16 * b));
                    store16(v.1, dp.add(dl + 16 * b));
                }
            }
            3 => {
                for b in 0..blocks {
                    let v = vld3q_u8(s.add(48 * b));
                    store16(v.0, dp.add(16 * b));
                    store16(v.1, dp.add(dl + 16 * b));
                    store16(v.2, dp.add(2 * dl + 16 * b));
                }
            }
            _ => {
                for b in 0..blocks {
                    let v = vld4q_u8(s.add(64 * b));
                    store16(v.0, dp.add(16 * b));
                    store16(v.1, dp.add(dl + 16 * b));
                    store16(v.2, dp.add(2 * dl + 16 * b));
                    store16(v.3, dp.add(3 * dl + 16 * b));
                }
            }
        }
        for i in blocks * 16 * q..sw {
            *dp.add((i % q) * dl + i / q) = cen(*s.add(i));
        }
    }

    /// Store one block of every phase, interleaved.
    #[inline(always)]
    unsafe fn store_phases<const P: usize>(out: *mut i16, acc: [int16x8_t; P]) {
        match P {
            1 => vst1q_s16(out, acc[0]),
            2 => vst2q_s16(out, int16x8x2_t(acc[0], acc[1])),
            3 => vst3q_s16(out, int16x8x3_t(acc[0], acc[1], acc[2])),
            _ => vst4q_s16(out, int16x8x4_t(acc[0], acc[1], acc[2], acc[3])),
        }
    }

    /// The periodic part of a row for `P` phases of `N` taps: straight-line code per
    /// block of eight periods, coefficients and row pointers hoisted.
    #[inline(always)]
    unsafe fn h_fixed<const P: usize, const N: usize, const RDM: bool>(per: &PeriodicH, d: *const i16, out: *mut i16) {
        let taps: &[Tap] = &per.taps;
        let rows: [[*const i16; N]; P] =
            core::array::from_fn(|ph| core::array::from_fn(|k| d.offset(taps[ph * N + k].base)));
        let cs: [[int16x8_t; N]; P] =
            core::array::from_fn(|ph| core::array::from_fn(|k| vdupq_n_s16(taps[ph * N + k].c)));
        let (j0, j1) = (per.j0, per.j1);
        let mut j = j0;
        loop {
            if j + 8 > j1 {
                if j >= j1 {
                    break;
                }
                j = j1 - 8;
            }
            let acc: [int16x8_t; P] = core::array::from_fn(|ph| {
                let mut a = vqrdmulhq_s16(vld1q_s16(rows[ph][0].add(j)), cs[ph][0]);
                for k in 1..N {
                    a = mla::<RDM>(a, vld1q_s16(rows[ph][k].add(j)), cs[ph][k]);
                }
                a
            });
            store_phases::<P>(out.add(P * j), acc);
            j += 8;
        }
    }

    /// Any number of phases and taps.
    #[inline(never)]
    unsafe fn h_any(per: &PeriodicH, d: *const i16, out: *mut i16) {
        let (p, n) = (per.p, per.n);
        let (j0, j1) = (per.j0, per.j1);
        let mut j = j0;
        loop {
            if j + 8 > j1 {
                if j >= j1 {
                    break;
                }
                j = j1 - 8;
            }
            let mut acc = [vdupq_n_s16(0); 4];
            for (a, taps) in acc.iter_mut().zip(per.taps.chunks_exact(n)).take(p) {
                for t in taps {
                    let v = vld1q_s16(d.offset(t.base + j as isize));
                    *a = vaddq_s16(*a, vqrdmulhq_s16(v, vld1q_dup_s16(&t.c)));
                }
            }
            match p {
                1 => store_phases::<1>(out.add(j), [acc[0]]),
                2 => store_phases::<2>(out.add(2 * j), [acc[0], acc[1]]),
                3 => store_phases::<3>(out.add(3 * j), [acc[0], acc[1], acc[2]]),
                _ => store_phases::<4>(out.add(4 * j), acc),
            }
            j += 8;
        }
    }

    macro_rules! h_dispatch {
        ($per:ident, $dp:ident, $op:ident, $rdm:literal; $($n:literal),*) => {
            match ($per.p, $per.n) {
                $((1, $n) => h_fixed::<1, $n, $rdm>($per, $dp, $op),)*
                $((2, $n) => h_fixed::<2, $n, $rdm>($per, $dp, $op),)*
                $((3, $n) => h_fixed::<3, $n, $rdm>($per, $dp, $op),)*
                $((4, $n) => h_fixed::<4, $n, $rdm>($per, $dp, $op),)*
                _ => h_any($per, $dp, $op),
            }
        };
    }

    #[target_feature(enable = "rdm")]
    unsafe fn h_rdm(per: &PeriodicH, dp: *const i16, op: *mut i16) {
        h_dispatch!(per, dp, op, true; 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
    }

    unsafe fn h_base(per: &PeriodicH, dp: *const i16, op: *mut i16) {
        h_dispatch!(per, dp, op, false; 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
    }

    /// The periodic part of a horizontal pass (outputs `p * j0 .. p * j1`).
    ///
    /// # Safety
    /// `d` is the split source row the filter was detected for and `out` holds
    /// `p * j1` samples; `j1 - j0 >= 8`; `per.taps` holds `p * n` taps; `per.rdm_h` is
    /// only set when the CPU has the RDM extension.
    #[inline]
    pub unsafe fn h_periodic(per: &PeriodicH, d: &[i16], out: &mut [i16]) {
        if per.rdm_h {
            h_rdm(per, d.as_ptr(), out.as_mut_ptr())
        } else {
            h_base(per, d.as_ptr(), out.as_mut_ptr())
        }
    }

    #[inline(always)]
    unsafe fn v_fixed<const N: usize, const SH: i32, const RDM: bool>(
        ring: *const i16,
        taps: &[(usize, i16)],
        dst: &mut [u8],
    ) {
        let dw = dst.len();
        let dp = dst.as_mut_ptr();
        let rows: [*const i16; N] = core::array::from_fn(|k| ring.add(taps[k].0));
        let cs: [int16x8_t; N] = core::array::from_fn(|k| vdupq_n_s16(taps[k].1));
        let bias = vdupq_n_u8(0x80);
        let mut x = 0;
        loop {
            if x + 16 > dw {
                if x >= dw {
                    break;
                }
                x = dw - 16;
            }
            let mut a0 = vqrdmulhq_s16(vld1q_s16(rows[0].add(x)), cs[0]);
            let mut a1 = vqrdmulhq_s16(vld1q_s16(rows[0].add(x + 8)), cs[0]);
            for k in 1..N {
                a0 = mla::<RDM>(a0, vld1q_s16(rows[k].add(x)), cs[k]);
                a1 = mla::<RDM>(a1, vld1q_s16(rows[k].add(x + 8)), cs[k]);
            }
            let r = vcombine_s8(vqrshrn_n_s16::<SH>(a0), vqrshrn_n_s16::<SH>(a1));
            vst1q_u8(dp.add(x), veorq_u8(vreinterpretq_u8_s8(r), bias));
            x += 16;
        }
    }

    /// Any number of taps.
    #[inline(never)]
    unsafe fn v_any<const SH: i32>(rp: *const i16, taps: &[(usize, i16)], dst: &mut [u8]) {
        let dw = dst.len();
        let dp = dst.as_mut_ptr();
        let bias = vdupq_n_u8(0x80);
        let mut x = 0;
        loop {
            if x + 16 > dw {
                if x >= dw {
                    break;
                }
                x = dw - 16;
            }
            let mut a0 = vdupq_n_s16(0);
            let mut a1 = vdupq_n_s16(0);
            for t in taps {
                let c = vld1q_dup_s16(&t.1);
                a0 = vaddq_s16(a0, vqrdmulhq_s16(vld1q_s16(rp.add(t.0 + x)), c));
                a1 = vaddq_s16(a1, vqrdmulhq_s16(vld1q_s16(rp.add(t.0 + x + 8)), c));
            }
            let r = vcombine_s8(vqrshrn_n_s16::<SH>(a0), vqrshrn_n_s16::<SH>(a1));
            vst1q_u8(dp.add(x), veorq_u8(vreinterpretq_u8_s8(r), bias));
            x += 16;
        }
    }

    macro_rules! v_dispatch {
        ($rp:ident, $taps:ident, $dst:ident, $rdm:literal; $($n:literal),*) => {
            match $taps.len() {
                0 => {}
                $($n => v_fixed::<$n, SH, $rdm>($rp, $taps, $dst),)*
                _ => v_any::<SH>($rp, $taps, $dst),
            }
        };
    }

    #[target_feature(enable = "rdm")]
    unsafe fn v_rdm<const SH: i32>(rp: *const i16, taps: &[(usize, i16)], dst: &mut [u8]) {
        v_dispatch!(rp, taps, dst, true; 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
    }

    unsafe fn v_base<const SH: i32>(rp: *const i16, taps: &[(usize, i16)], dst: &mut [u8]) {
        v_dispatch!(rp, taps, dst, false; 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
    }

    /// Vertical pass of one row.
    ///
    /// # Safety
    /// `dst.len() >= 16` and every tap row holds `dst.len()` samples inside `ring`;
    /// `rdm` is only set when the CPU has the RDM extension.
    #[inline]
    pub unsafe fn v_row<const SH: i32>(ring: &[i16], taps: &[(usize, i16)], rdm: bool, dst: &mut [u8]) {
        if rdm {
            v_rdm::<SH>(ring.as_ptr(), taps, dst)
        } else {
            v_base::<SH>(ring.as_ptr(), taps, dst)
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    //! SSSE3 and AVX2 forms of the two passes. The kernels are written once over
    //! [`Lanes`] (eight or sixteen 16-bit lanes) as `#[inline(always)]` code without a
    //! target feature of its own; the four `#[target_feature]` entry points at the end
    //! instantiate them, so everything is compiled for the tier of its entry point.
    //!
    //! `pmulhrsw` does not saturate: the callers keep coefficients of -32768 away.
    use super::{cen, qrdmulh, PeriodicH, Tap};
    use crate::resample::AxisFilter;
    use core::arch::x86_64::*;

    const fn interleave3_masks() -> [[[u8; 16]; 3]; 3] {
        // Output word `g` of 24 is element `g / 3` of phase `g % 3`.
        let mut m = [[[0x80u8; 16]; 3]; 3];
        let mut g = 0;
        while g < 24 {
            let (block, i) = (g / 8, g % 8);
            let (ph, e) = (g % 3, g / 3);
            m[block][ph][2 * i] = (2 * e) as u8;
            m[block][ph][2 * i + 1] = (2 * e + 1) as u8;
            g += 1;
        }
        m
    }
    /// `pshufb` masks `[output block][phase]` that interleave three vectors of words.
    static INTERLEAVE3: [[[u8; 16]; 3]; 3] = interleave3_masks();

    const fn split3_masks() -> [[[u8; 16]; 3]; 3] {
        // Sample `n` of row `r` is source byte `3 * n + r` of 48.
        let mut m = [[[0x80u8; 16]; 3]; 3];
        let mut r = 0;
        while r < 3 {
            let mut n = 0;
            while n < 16 {
                let g = 3 * n + r;
                m[r][g / 16][n] = (g % 16) as u8;
                n += 1;
            }
            r += 1;
        }
        m
    }
    /// `pshufb` masks `[row][source block]` that de-interleave 48 bytes into three rows.
    static SPLIT3: [[[u8; 16]; 3]; 3] = split3_masks();

    #[inline(always)]
    unsafe fn mask(m: &[u8; 16]) -> __m128i {
        _mm_loadu_si128(m.as_ptr() as *const __m128i)
    }

    /// A vector of 16-bit lanes.
    trait Lanes: Copy {
        /// Lanes per vector.
        const N: usize;
        unsafe fn zero() -> Self;
        unsafe fn load(p: *const i16) -> Self;
        unsafe fn splat(c: i16) -> Self;
        /// `(a * c + 2^14) >> 15` per lane.
        unsafe fn mulhrs(self, c: Self) -> Self;
        unsafe fn add(self, o: Self) -> Self;
        /// Store `N` periods of `P` phases, interleaved (`P * N` words).
        unsafe fn store_phases<const P: usize>(out: *mut i16, acc: [Self; P]);
        /// Round two accumulators (`sh1` holds the shift minus one), saturate to 8 bits
        /// and store the `2 * N` samples.
        unsafe fn finish(a0: Self, a1: Self, sh1: __m128i, dp: *mut u8);
    }

    impl Lanes for __m128i {
        const N: usize = 8;
        #[inline(always)]
        unsafe fn zero() -> Self {
            _mm_setzero_si128()
        }
        #[inline(always)]
        unsafe fn load(p: *const i16) -> Self {
            _mm_loadu_si128(p as *const __m128i)
        }
        #[inline(always)]
        unsafe fn splat(c: i16) -> Self {
            _mm_set1_epi16(c)
        }
        #[inline(always)]
        unsafe fn mulhrs(self, c: Self) -> Self {
            _mm_mulhrs_epi16(self, c)
        }
        #[inline(always)]
        unsafe fn add(self, o: Self) -> Self {
            _mm_add_epi16(self, o)
        }
        #[inline(always)]
        unsafe fn store_phases<const P: usize>(out: *mut i16, acc: [Self; P]) {
            let o = out as *mut __m128i;
            match P {
                1 => _mm_storeu_si128(o, acc[0]),
                2 => {
                    _mm_storeu_si128(o, _mm_unpacklo_epi16(acc[0], acc[1]));
                    _mm_storeu_si128(o.add(1), _mm_unpackhi_epi16(acc[0], acc[1]));
                }
                3 => {
                    for (b, m) in INTERLEAVE3.iter().enumerate() {
                        let v = _mm_or_si128(
                            _mm_or_si128(_mm_shuffle_epi8(acc[0], mask(&m[0])), _mm_shuffle_epi8(acc[1], mask(&m[1]))),
                            _mm_shuffle_epi8(acc[2], mask(&m[2])),
                        );
                        _mm_storeu_si128(o.add(b), v);
                    }
                }
                _ => {
                    let (a, b) = (_mm_unpacklo_epi16(acc[0], acc[1]), _mm_unpackhi_epi16(acc[0], acc[1]));
                    let (c, d) = (_mm_unpacklo_epi16(acc[2], acc[3]), _mm_unpackhi_epi16(acc[2], acc[3]));
                    _mm_storeu_si128(o, _mm_unpacklo_epi32(a, c));
                    _mm_storeu_si128(o.add(1), _mm_unpackhi_epi32(a, c));
                    _mm_storeu_si128(o.add(2), _mm_unpacklo_epi32(b, d));
                    _mm_storeu_si128(o.add(3), _mm_unpackhi_epi32(b, d));
                }
            }
        }
        #[inline(always)]
        unsafe fn finish(a0: Self, a1: Self, sh1: __m128i, dp: *mut u8) {
            // `(acc + half) >> sh` without leaving 16 bits: shift by one less, add one,
            // shift once more (the first shift leaves ample headroom for the add).
            let one = _mm_set1_epi16(1);
            let r0 = _mm_srai_epi16::<1>(_mm_add_epi16(_mm_sra_epi16(a0, sh1), one));
            let r1 = _mm_srai_epi16::<1>(_mm_add_epi16(_mm_sra_epi16(a1, sh1), one));
            let r = _mm_xor_si128(_mm_packs_epi16(r0, r1), _mm_set1_epi8(-128));
            _mm_storeu_si128(dp as *mut __m128i, r);
        }
    }

    impl Lanes for __m256i {
        const N: usize = 16;
        #[inline(always)]
        unsafe fn zero() -> Self {
            _mm256_setzero_si256()
        }
        #[inline(always)]
        unsafe fn load(p: *const i16) -> Self {
            _mm256_loadu_si256(p as *const __m256i)
        }
        #[inline(always)]
        unsafe fn splat(c: i16) -> Self {
            _mm256_set1_epi16(c)
        }
        #[inline(always)]
        unsafe fn mulhrs(self, c: Self) -> Self {
            _mm256_mulhrs_epi16(self, c)
        }
        #[inline(always)]
        unsafe fn add(self, o: Self) -> Self {
            _mm256_add_epi16(self, o)
        }
        #[inline(always)]
        unsafe fn store_phases<const P: usize>(out: *mut i16, acc: [Self; P]) {
            // The interleave is done per 128-bit half: periods 0..8, then 8..16.
            let mut lo = [_mm_setzero_si128(); P];
            let mut hi = [_mm_setzero_si128(); P];
            for ph in 0..P {
                lo[ph] = _mm256_castsi256_si128(acc[ph]);
                hi[ph] = _mm256_extracti128_si256::<1>(acc[ph]);
            }
            <__m128i as Lanes>::store_phases::<P>(out, lo);
            <__m128i as Lanes>::store_phases::<P>(out.add(P * 8), hi);
        }
        #[inline(always)]
        unsafe fn finish(a0: Self, a1: Self, sh1: __m128i, dp: *mut u8) {
            let one = _mm256_set1_epi16(1);
            let r0 = _mm256_srai_epi16::<1>(_mm256_add_epi16(_mm256_sra_epi16(a0, sh1), one));
            let r1 = _mm256_srai_epi16::<1>(_mm256_add_epi16(_mm256_sra_epi16(a1, sh1), one));
            // The pack works per 128-bit half: put the quarters back in order.
            let r = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi16(r0, r1));
            _mm256_storeu_si256(dp as *mut __m256i, _mm256_xor_si256(r, _mm256_set1_epi8(-128)));
        }
    }

    /// Centre 16 samples and scale them to Q8.
    #[inline(always)]
    unsafe fn store16(v: __m128i, dst: *mut i16) {
        // Flipping the top bit turns the unsigned sample into `s - 128`; as the high
        // byte of a word over a zero low byte it is scaled by 256.
        let v = _mm_xor_si128(v, _mm_set1_epi8(-128));
        let z = _mm_setzero_si128();
        _mm_storeu_si128(dst as *mut __m128i, _mm_unpacklo_epi8(z, v));
        _mm_storeu_si128(dst.add(8) as *mut __m128i, _mm_unpackhi_epi8(z, v));
    }

    /// Wrapping dot product of centred samples and coefficients.
    ///
    /// # Safety
    /// `s` and `c` must have the same length; no coefficient is -32768.
    #[inline(always)]
    unsafe fn dot(s: &[u8], c: &[i16]) -> i16 {
        let n = s.len();
        let (sp, cp) = (s.as_ptr(), c.as_ptr());
        let z = _mm_setzero_si128();
        let flip = _mm_set1_epi8(-128);
        let mut acc = z;
        let mut k = 0;
        while k + 8 <= n {
            let x = _mm_unpacklo_epi8(z, _mm_xor_si128(_mm_loadl_epi64(sp.add(k) as *const __m128i), flip));
            acc = _mm_add_epi16(acc, _mm_mulhrs_epi16(x, _mm_loadu_si128(cp.add(k) as *const __m128i)));
            k += 8;
        }
        // The lanes are added modulo 2^16, like the scalar wrapping adds.
        let a = _mm_add_epi16(acc, _mm_srli_si128::<8>(acc));
        let a = _mm_add_epi16(a, _mm_srli_si128::<4>(a));
        let a = _mm_add_epi16(a, _mm_srli_si128::<2>(a));
        let mut sum = _mm_cvtsi128_si32(a) as i16;
        while k < n {
            sum = sum.wrapping_add(qrdmulh(cen(*sp.add(k)), *cp.add(k)));
            k += 1;
        }
        sum
    }

    /// Outputs `i0..i1` of a horizontal pass (the few at both ends of a row that do not
    /// follow the periodic pattern).
    #[inline(always)]
    unsafe fn edges(f: &AxisFilter, src: &[u8], out: &mut [i16], i0: usize, i1: usize) {
        let taps = f.taps;
        for i in i0..i1.min(out.len()) {
            let o = f.offs[i] as usize;
            let (Some(s), Some(c)) = (src.get(o..o + taps), f.coefs.get(i * taps..(i + 1) * taps)) else { continue };
            out[i] = dot(s, c);
        }
    }

    /// De-interleave `src` into `q` rows of `dl` centred Q8 samples: `d[r * dl + n] =
    /// cen(src[q * n + r])`.
    ///
    /// # Safety
    /// `d` must hold `q * dl` samples and `dl >= ceil(src.len() / q)`.
    #[inline(always)]
    unsafe fn split(src: &[u8], q: usize, dl: usize, d: &mut [i16]) {
        let sw = src.len();
        let (s, dp) = (src.as_ptr(), d.as_mut_ptr());
        let blocks = sw / (16 * q);
        let ld = |p: *const u8| _mm_loadu_si128(p as *const __m128i);
        match q {
            1 => {
                for b in 0..blocks {
                    store16(ld(s.add(16 * b)), dp.add(16 * b));
                }
            }
            2 => {
                let low = _mm_set1_epi16(0x00ff);
                for b in 0..blocks {
                    let (v0, v1) = (ld(s.add(32 * b)), ld(s.add(32 * b + 16)));
                    let even = _mm_packus_epi16(_mm_and_si128(v0, low), _mm_and_si128(v1, low));
                    let odd = _mm_packus_epi16(_mm_srli_epi16::<8>(v0), _mm_srli_epi16::<8>(v1));
                    store16(even, dp.add(16 * b));
                    store16(odd, dp.add(dl + 16 * b));
                }
            }
            3 => {
                for b in 0..blocks {
                    let v = [ld(s.add(48 * b)), ld(s.add(48 * b + 16)), ld(s.add(48 * b + 32))];
                    for (r, m) in SPLIT3.iter().enumerate() {
                        let row = _mm_or_si128(
                            _mm_or_si128(_mm_shuffle_epi8(v[0], mask(&m[0])), _mm_shuffle_epi8(v[1], mask(&m[1]))),
                            _mm_shuffle_epi8(v[2], mask(&m[2])),
                        );
                        store16(row, dp.add(r * dl + 16 * b));
                    }
                }
            }
            _ => {
                // Bytes `r, r + 4, r + 8, r + 12` of every block to its low four bytes.
                let pick =
                    _mm_setr_epi8(0, 4, 8, 12, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128, -128);
                for b in 0..blocks {
                    let v = [ld(s.add(64 * b)), ld(s.add(64 * b + 16)), ld(s.add(64 * b + 32)), ld(s.add(64 * b + 48))];
                    for r in 0..4 {
                        let m = _mm_add_epi8(pick, _mm_set1_epi8(r as i8));
                        let lo = _mm_unpacklo_epi32(_mm_shuffle_epi8(v[0], m), _mm_shuffle_epi8(v[1], m));
                        let hi = _mm_unpacklo_epi32(_mm_shuffle_epi8(v[2], m), _mm_shuffle_epi8(v[3], m));
                        store16(_mm_unpacklo_epi64(lo, hi), dp.add(r * dl + 16 * b));
                    }
                }
            }
        }
        for i in blocks * 16 * q..sw {
            *dp.add((i % q) * dl + i / q) = cen(*s.add(i));
        }
    }

    /// The periodic part of a row for `P` phases of `N` taps: straight-line code per
    /// block of periods, coefficients and row pointers hoisted. Needs `j1 - j0 >= V::N`.
    #[inline(always)]
    unsafe fn h_fixed<V: Lanes, const P: usize, const N: usize>(per: &PeriodicH, d: *const i16, out: *mut i16) {
        let taps: &[Tap] = &per.taps;
        let mut rows = [[d; N]; P];
        let mut cs = [[V::zero(); N]; P];
        for ph in 0..P {
            for k in 0..N {
                rows[ph][k] = d.offset(taps[ph * N + k].base);
                cs[ph][k] = V::splat(taps[ph * N + k].c);
            }
        }
        let (j0, j1) = (per.j0, per.j1);
        let mut j = j0;
        loop {
            if j + V::N > j1 {
                if j >= j1 {
                    break;
                }
                j = j1 - V::N;
            }
            let mut acc = [V::zero(); P];
            for ph in 0..P {
                let mut a = V::load(rows[ph][0].add(j)).mulhrs(cs[ph][0]);
                for k in 1..N {
                    a = a.add(V::load(rows[ph][k].add(j)).mulhrs(cs[ph][k]));
                }
                acc[ph] = a;
            }
            V::store_phases::<P>(out.add(P * j), acc);
            j += V::N;
        }
    }

    /// Any number of phases and taps. Needs `j1 - j0 >= V::N`.
    #[inline(always)]
    unsafe fn h_any<V: Lanes>(per: &PeriodicH, d: *const i16, out: *mut i16) {
        let (p, n) = (per.p, per.n);
        let (j0, j1) = (per.j0, per.j1);
        let mut j = j0;
        loop {
            if j + V::N > j1 {
                if j >= j1 {
                    break;
                }
                j = j1 - V::N;
            }
            let mut acc = [V::zero(); 4];
            for (a, taps) in acc.iter_mut().zip(per.taps.chunks_exact(n)).take(p) {
                for t in taps {
                    *a = a.add(V::load(d.offset(t.base + j as isize)).mulhrs(V::splat(t.c)));
                }
            }
            match p {
                1 => V::store_phases::<1>(out.add(j), [acc[0]]),
                2 => V::store_phases::<2>(out.add(2 * j), [acc[0], acc[1]]),
                3 => V::store_phases::<3>(out.add(3 * j), [acc[0], acc[1], acc[2]]),
                _ => V::store_phases::<4>(out.add(4 * j), acc),
            }
            j += V::N;
        }
    }

    macro_rules! h_dispatch {
        ($v:ty, $per:ident, $dp:ident, $op:ident; $($n:literal),*) => {
            match ($per.p, $per.n) {
                $((1, $n) => h_fixed::<$v, 1, $n>($per, $dp, $op),)*
                $((2, $n) => h_fixed::<$v, 2, $n>($per, $dp, $op),)*
                $((3, $n) => h_fixed::<$v, 3, $n>($per, $dp, $op),)*
                $((4, $n) => h_fixed::<$v, 4, $n>($per, $dp, $op),)*
                _ => h_any::<$v>($per, $dp, $op),
            }
        };
    }

    /// Vertical pass for `N` taps, `2 * V::N` samples per step. Needs
    /// `dst.len() >= 2 * V::N`.
    #[inline(always)]
    unsafe fn v_fixed<V: Lanes, const N: usize>(ring: *const i16, taps: &[(usize, i16)], sh: i32, dst: &mut [u8]) {
        let dw = dst.len();
        let dp = dst.as_mut_ptr();
        let mut rows = [ring; N];
        let mut cs = [V::zero(); N];
        for k in 0..N {
            rows[k] = ring.add(taps[k].0);
            cs[k] = V::splat(taps[k].1);
        }
        let sh1 = _mm_cvtsi32_si128(sh - 1);
        let step = 2 * V::N;
        let mut x = 0;
        loop {
            if x + step > dw {
                if x >= dw {
                    break;
                }
                x = dw - step;
            }
            let mut a0 = V::load(rows[0].add(x)).mulhrs(cs[0]);
            let mut a1 = V::load(rows[0].add(x + V::N)).mulhrs(cs[0]);
            for k in 1..N {
                a0 = a0.add(V::load(rows[k].add(x)).mulhrs(cs[k]));
                a1 = a1.add(V::load(rows[k].add(x + V::N)).mulhrs(cs[k]));
            }
            V::finish(a0, a1, sh1, dp.add(x));
            x += step;
        }
    }

    /// Any number of taps. Needs `dst.len() >= 2 * V::N`.
    #[inline(always)]
    unsafe fn v_any<V: Lanes>(rp: *const i16, taps: &[(usize, i16)], sh: i32, dst: &mut [u8]) {
        let dw = dst.len();
        let dp = dst.as_mut_ptr();
        let sh1 = _mm_cvtsi32_si128(sh - 1);
        let step = 2 * V::N;
        let mut x = 0;
        loop {
            if x + step > dw {
                if x >= dw {
                    break;
                }
                x = dw - step;
            }
            let mut a0 = V::zero();
            let mut a1 = V::zero();
            for t in taps {
                let c = V::splat(t.1);
                a0 = a0.add(V::load(rp.add(t.0 + x)).mulhrs(c));
                a1 = a1.add(V::load(rp.add(t.0 + x + V::N)).mulhrs(c));
            }
            V::finish(a0, a1, sh1, dp.add(x));
            x += step;
        }
    }

    macro_rules! v_dispatch {
        ($v:ty, $rp:ident, $taps:ident, $sh:ident, $dst:ident; $($n:literal),*) => {
            match $taps.len() {
                0 => {}
                $($n => v_fixed::<$v, $n>($rp, $taps, $sh, $dst),)*
                _ => v_any::<$v>($rp, $taps, $sh, $dst),
            }
        };
    }

    /// Horizontal pass of one row: split, periodic part, edges.
    ///
    /// # Safety
    /// The CPU supports SSSE3. `src` is the row the filter was detected for, `d` holds
    /// `per.split_len()` samples, `out` holds `f.offs.len() >= p * j1` samples,
    /// `j1 - j0 >= 8`, `per.taps` holds `p * n` taps with `n > 0` and no coefficient
    /// of `f` is -32768.
    #[target_feature(enable = "ssse3")]
    pub unsafe fn row_ssse3(per: &PeriodicH, f: &AxisFilter, src: &[u8], d: &mut [i16], out: &mut [i16]) {
        split(src, per.q, per.dl, d);
        let (dp, op) = (d.as_ptr(), out.as_mut_ptr());
        h_dispatch!(__m128i, per, dp, op; 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12);
        edges(f, src, out, 0, per.p * per.j0);
        edges(f, src, out, per.p * per.j1, f.offs.len());
    }

    /// [`row_ssse3`] with sixteen periods per step.
    ///
    /// # Safety
    /// As [`row_ssse3`], and the CPU supports AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn row_avx2(per: &PeriodicH, f: &AxisFilter, src: &[u8], d: &mut [i16], out: &mut [i16]) {
        split(src, per.q, per.dl, d);
        let (dp, op) = (d.as_ptr(), out.as_mut_ptr());
        if per.j1 - per.j0 >= 16 {
            h_dispatch!(__m256i, per, dp, op; 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12);
        } else {
            h_any::<__m128i>(per, dp, op);
        }
        edges(f, src, out, 0, per.p * per.j0);
        edges(f, src, out, per.p * per.j1, f.offs.len());
    }

    /// Vertical pass of one row, rounding shift `sh` (6 or 7).
    ///
    /// # Safety
    /// The CPU supports SSSE3, `dst.len() >= 16`, every tap row holds `dst.len()`
    /// samples inside `ring` and no coefficient is -32768.
    #[target_feature(enable = "ssse3")]
    pub unsafe fn v_ssse3(ring: &[i16], taps: &[(usize, i16)], sh: i32, dst: &mut [u8]) {
        let rp = ring.as_ptr();
        v_dispatch!(__m128i, rp, taps, sh, dst; 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
    }

    /// [`v_ssse3`] with 32 samples per step.
    ///
    /// # Safety
    /// As [`v_ssse3`], and the CPU supports AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn v_avx2(ring: &[i16], taps: &[(usize, i16)], sh: i32, dst: &mut [u8]) {
        let rp = ring.as_ptr();
        if dst.len() >= 32 {
            v_dispatch!(__m256i, rp, taps, sh, dst; 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
        } else if !taps.is_empty() {
            v_any::<__m128i>(rp, taps, sh, dst)
        }
    }

    /// One `pmulhrsw` and one rounding shift, for the tests of the scalar helpers.
    #[cfg(test)]
    #[target_feature(enable = "ssse3")]
    pub unsafe fn probe(a: i16, c: i16, acc: i16, sh: i32) -> (i16, u8) {
        let m = _mm_cvtsi128_si32(_mm_mulhrs_epi16(_mm_set1_epi16(a), _mm_set1_epi16(c))) as i16;
        let mut out = [0u8; 16];
        <__m128i as Lanes>::finish(
            _mm_set1_epi16(acc),
            _mm_set1_epi16(acc),
            _mm_cvtsi32_si128(sh - 1),
            out.as_mut_ptr(),
        );
        (m, out[0])
    }

    /// [`probe`]'s rounding shift on the 256-bit lanes.
    #[cfg(test)]
    #[target_feature(enable = "avx2")]
    pub unsafe fn probe_avx2(acc: i16, sh: i32) -> [u8; 32] {
        let mut out = [0u8; 32];
        let v = _mm256_set1_epi16(acc);
        <__m256i as Lanes>::finish(v, v, _mm_cvtsi32_si128(sh - 1), out.as_mut_ptr());
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resample::{build_axis, Kernel};

    fn noise(n: usize, seed: u32) -> Vec<u8> {
        let mut s = seed.wrapping_mul(2654435761).wrapping_add(12345);
        (0..n)
            .map(|i| {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                // Mix flat runs, extremes and noise.
                match (i / 37) % 4 {
                    0 => (s >> 24) as u8,
                    1 => 255,
                    2 => 0,
                    _ => ((s >> 24) as u8) | 0xf0,
                }
            })
            .collect()
    }

    const KERNELS: [Kernel; 6] = [
        Kernel::Bicubic(0.0, 0.6),
        Kernel::Lanczos(3.0),
        Kernel::Bilinear,
        Kernel::Area,
        Kernel::Spline,
        Kernel::Nearest,
    ];
    const SIZES: [(usize, usize); 12] = [
        (1920, 1280),
        (1280, 1920),
        (960, 640),
        (640, 320),
        (320, 640),
        (300, 100),
        (100, 300),
        (400, 300),
        (300, 400),
        (97 * 3, 97 * 2),
        (64, 16),
        (48, 64),
    ];

    #[test]
    fn common_ratios_are_periodic() {
        for k in KERNELS {
            for (sw, dw) in SIZES {
                let mut f = build_axis(sw, dw, k, 0.5, 0.5, true);
                let per = PeriodicH::detect(&mut f, sw, dw);
                let per = per.unwrap_or_else(|| panic!("{k:?} {sw}->{dw} is not periodic"));
                // Nearly the whole row follows the pattern.
                assert!((per.j1 - per.j0) * per.p + 16 * per.p >= dw, "{k:?} {sw}->{dw}: {}..{}", per.j0, per.j1);
                for i in 0..dw {
                    let sum: i32 = f.coefs[i * f.taps..(i + 1) * f.taps].iter().map(|v| *v as i32).sum();
                    assert_eq!(sum, 1 << 14);
                }
            }
        }
        let mut f = build_axis(1920, 854, Kernel::Bicubic(0.0, 0.6), 0.5, 0.5, true);
        assert!(PeriodicH::detect(&mut f, 1920, 854).is_none());
        let mut f = build_axis(640, 640, Kernel::Bicubic(0.0, 0.6), 0.5, 0.5, true);
        assert!(PeriodicH::detect(&mut f, 640, 640).is_none());
    }

    /// Run the horizontal pass of `per` on tier `t` of the x86-64 kernels (a no-op on
    /// other targets, whose kernels are selected at compile time).
    fn force(per: &mut PeriodicH, t: Tier) {
        #[cfg(target_arch = "x86_64")]
        {
            per.tier = t;
        }
        let _ = (per, t);
    }

    /// The SIMD horizontal pass equals the portable per-output dot product bit for bit.
    #[test]
    fn horizontal_matches_portable() {
        for (n, k) in KERNELS.into_iter().enumerate() {
            for (sw, dw) in SIZES {
                let mut f = build_axis(sw, dw, k, 0.5, 0.5, true);
                let mut per = PeriodicH::detect(&mut f, sw, dw).unwrap();
                let src = noise(sw, (sw * 31 + dw + n) as u32);
                let mut d = vec![0i16; per.split_len()];
                let mut fast = vec![0i16; dw];
                let mut slow = vec![0i16; dw];
                h_generic(&f, &src, &mut slow, 0, dw);
                for t in fffmpeg_core::cpu::available() {
                    force(&mut per, t);
                    fast.fill(0);
                    per.row(&f, &src, &mut d, &mut fast);
                    assert_eq!(fast, slow, "{k:?} {sw}->{dw} {t:?}");
                }
                // The code other targets run for the periodic part.
                let mut portable = slow.clone();
                portable[per.p * per.j0..per.p * per.j1].fill(0);
                per.row_portable(&src, &mut d, &mut portable);
                assert_eq!(portable, slow, "{k:?} {sw}->{dw} portable");
                // Rows built to drive single outputs to the largest possible magnitude
                // (0 under positive taps, 255 under negative ones, and the reverse).
                for i in [0, 1, dw / 2, dw / 2 + 1, dw / 2 + 2, dw / 2 + 3, dw - 2, dw - 1] {
                    for flip in [false, true] {
                        let mut src = vec![if flip { 255u8 } else { 0 }; sw];
                        for t in 0..f.taps {
                            let neg = f.coefs[i * f.taps + t] < 0;
                            src[f.offs[i] as usize + t] = if neg != flip { 255 } else { 0 };
                        }
                        h_generic(&f, &src, &mut slow, 0, dw);
                        for t in fffmpeg_core::cpu::available() {
                            force(&mut per, t);
                            fast.fill(0);
                            per.row(&f, &src, &mut d, &mut fast);
                            assert_eq!(fast, slow, "{k:?} {sw}->{dw} extreme output {i} {t:?}");
                        }
                    }
                }
            }
        }
    }

    /// Same for the vertical pass, for every tap count with its own loop and widths
    /// that exercise the overlapping tail.
    #[test]
    fn vertical_matches_portable() {
        for ntaps in 1..=14usize {
            for dw in [16usize, 17, 31, 32, 33, 100, 257] {
                let ring: Vec<i16> = noise(ntaps * dw * 2, (ntaps * 1000 + dw) as u32)
                    .chunks_exact(2)
                    .map(|c| i16::from_le_bytes([c[0], c[1]]))
                    .collect();
                // Coefficients with negative lobes that sum to one.
                let mut cs: Vec<i16> = (0..ntaps).map(|k| if k % 2 == 0 { 3000 } else { -1700 }).collect();
                cs[ntaps / 2] += (16384 - cs.iter().map(|v| *v as i32).sum::<i32>()) as i16;
                let taps: Vec<(usize, i16)> = cs.iter().enumerate().map(|(k, &c)| (k * dw, c)).collect();
                let mut fast = vec![0u8; dw];
                let mut slow = vec![0u8; dw];
                v_row(&ring, &taps, false, false, &mut fast);
                v_row_scalar::<6>(&ring, &taps, &mut slow);
                assert_eq!(fast, slow, "{ntaps} taps, width {dw}");
                v_row(&ring, &taps, true, false, &mut fast);
                v_row_scalar::<7>(&ring, &taps, &mut slow);
                assert_eq!(fast, slow, "{ntaps} taps, width {dw}, Q15");
                // Every tier of the x86-64 kernels, also on the extremes of the sample
                // range and with a coefficient of -32768 (which they must hand to the
                // portable code: `-32768 * -32768` saturates).
                let mut edge = ring.clone();
                for (i, v) in edge.iter_mut().enumerate() {
                    if i % 3 != 0 {
                        *v = if i % 2 == 0 { i16::MIN } else { i16::MAX };
                    }
                }
                let mut min_taps = taps.clone();
                min_taps[ntaps / 2].1 = i16::MIN;
                for t in fffmpeg_core::cpu::available() {
                    for (r, tp) in [(&ring, &taps), (&edge, &taps), (&edge, &min_taps), (&ring, &min_taps)] {
                        for q15 in [false, true] {
                            fast.fill(0);
                            v_row_tier(t, r, tp, q15, false, &mut fast);
                            if q15 {
                                v_row_scalar::<7>(r, tp, &mut slow);
                            } else {
                                v_row_scalar::<6>(r, tp, &mut slow);
                            }
                            assert_eq!(fast, slow, "{ntaps} taps, width {dw}, {t:?}, Q15 {q15}");
                        }
                    }
                }
                if !cpu_has_rdm() {
                    continue;
                }
                // The fused instruction, on samples small enough that the sums cannot
                // saturate (what `band` guarantees before it selects that path).
                let sum: i64 = cs.iter().map(|c| (*c as i64).abs()).sum();
                let lim = (SAT_LIMIT - ntaps as i64) * 32768 / sum;
                let small: Vec<i16> = ring.iter().map(|v| (*v as i64).clamp(-lim, lim) as i16).collect();
                v_row(&small, &taps, false, true, &mut fast);
                v_row_scalar::<6>(&small, &taps, &mut slow);
                assert_eq!(fast, slow, "{ntaps} taps, width {dw}, fused");
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn scalar_helpers_match_the_instructions() {
        use core::arch::aarch64::*;
        for (a, c) in [(-32768i16, -32768i16), (-32768, 16384), (32767, 32767), (12345, -4321), (-1, 1), (255, 16384)] {
            // SAFETY: NEON is always available on aarch64.
            let simd = unsafe { vgetq_lane_s16::<0>(vqrdmulhq_s16(vdupq_n_s16(a), vdupq_n_s16(c))) };
            assert_eq!(qrdmulh(a, c), simd, "{a} * {c}");
        }
        for acc in [
            -32768i16, -16448, -16384, -8224, -8192, -65, -64, -33, -32, -31, 0, 31, 32, 63, 64, 8095, 8096, 8160,
            16191, 16192, 32767,
        ] {
            // SAFETY: as above.
            let (q6, q7) = unsafe {
                (
                    vget_lane_s8::<0>(vqrshrn_n_s16::<6>(vdupq_n_s16(acc))),
                    vget_lane_s8::<0>(vqrshrn_n_s16::<7>(vdupq_n_s16(acc))),
                )
            };
            assert_eq!(finish::<6>(acc), (q6 as u8) ^ 0x80, "{acc}");
            assert_eq!(finish::<7>(acc), (q7 as u8) ^ 0x80, "{acc}");
        }
    }

    /// A coefficient of -32768 keeps a filter off the x86-64 kernels, whose multiply
    /// does not saturate.
    #[test]
    fn unsaturated_multiply_is_ruled_out() {
        for t in Tier::ALL {
            assert_eq!(simd_tier(&[1, -32768, 5], t), Tier::Scalar);
            assert_eq!(simd_tier(&[1, -32767, 32767], t), if t >= Tier::Ssse3 { t } else { Tier::Scalar });
        }
        assert_eq!(qrdmulh(-32768, -32768), 32767);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn scalar_helpers_match_the_instructions() {
        let accs = [
            -32768i16, -16448, -16384, -8224, -8192, -65, -64, -33, -32, -31, 0, 31, 32, 63, 64, 8095, 8096, 8160,
            16191, 16192, 32767,
        ];
        if fffmpeg_core::cpu::detected() >= Tier::Ssse3 {
            for (a, c) in
                [(-32768i16, 16384i16), (32767, 32767), (12345, -4321), (-1, 1), (255, 16384), (-32768, 32767)]
            {
                // SAFETY: the CPU supports SSSE3 (checked above).
                let (m, _) = unsafe { x86::probe(a, c, 0, 6) };
                assert_eq!(qrdmulh(a, c), m, "{a} * {c}");
            }
            // The one product the instruction does not saturate.
            // SAFETY: as above.
            assert_eq!(unsafe { x86::probe(-32768, -32768, 0, 6) }.0, -32768);
            for acc in accs.into_iter().chain((-32768..=32767).step_by(7)) {
                // SAFETY: as above.
                let (q6, q7) = unsafe { (x86::probe(0, 0, acc, 6).1, x86::probe(0, 0, acc, 7).1) };
                assert_eq!(finish::<6>(acc), q6, "{acc}");
                assert_eq!(finish::<7>(acc), q7, "{acc}");
            }
        }
        if fffmpeg_core::cpu::detected() >= Tier::Avx2 {
            for acc in accs.into_iter().chain((-32768..=32767).step_by(7)) {
                // SAFETY: the CPU supports AVX2 (checked above).
                let (q6, q7) = unsafe { (x86::probe_avx2(acc, 6), x86::probe_avx2(acc, 7)) };
                assert_eq!(q6, [finish::<6>(acc); 32], "{acc}");
                assert_eq!(q7, [finish::<7>(acc); 32], "{acc}");
            }
        }
    }
}
