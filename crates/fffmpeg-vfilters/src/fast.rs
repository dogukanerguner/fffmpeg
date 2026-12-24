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
use crate::resample::{AxisFilter, Scratch};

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
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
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
        Some(PeriodicH { p, q, sw, dl, j0, j1, n, taps: all, bound, rdm_h, rdm_cpu })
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
#[inline]
fn v_row(ring: &[i16], taps: &[(usize, i16)], q15: bool, rdm: bool, dst: &mut [u8]) {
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
    let _ = rdm;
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
        v_row(&sc.tmp, &sc.vtaps, q15, rdm, drow);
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

    /// The SIMD horizontal pass equals the portable per-output dot product bit for bit.
    #[test]
    fn horizontal_matches_portable() {
        for (n, k) in KERNELS.into_iter().enumerate() {
            for (sw, dw) in SIZES {
                let mut f = build_axis(sw, dw, k, 0.5, 0.5, true);
                let per = PeriodicH::detect(&mut f, sw, dw).unwrap();
                let src = noise(sw, (sw * 31 + dw + n) as u32);
                let mut d = vec![0i16; per.split_len()];
                let mut fast = vec![0i16; dw];
                let mut slow = vec![0i16; dw];
                per.row(&f, &src, &mut d, &mut fast);
                h_generic(&f, &src, &mut slow, 0, dw);
                assert_eq!(fast, slow, "{k:?} {sw}->{dw}");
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
                        per.row(&f, &src, &mut d, &mut fast);
                        h_generic(&f, &src, &mut slow, 0, dw);
                        assert_eq!(fast, slow, "{k:?} {sw}->{dw} extreme output {i}");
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
}
