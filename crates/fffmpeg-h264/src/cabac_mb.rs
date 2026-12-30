//! CABAC syntax element binarisation and context selection (ITU-T H.264 clause 9.3).
use crate::cabac::{Cabac, State, NUM_CTX, PLANE_CTX};
use crate::cavlc::put_coef;
use crate::ctx::planes;
use crate::ctx::{Ctx, MB_DIRECT, MB_I16, MB_I_NXN, MB_SKIP, MB_T8X8, R, SLICE_B};
use crate::tables::LAST_CTX_8X8;

/// Context offsets by block category: 0 Intra16x16 DC, 1 Intra16x16 AC, 2 luma 4x4,
/// 3 chroma DC, 4 chroma AC, 5 luma 8x8. Those of the significance map depend on
/// whether the macroblock is a frame or a field macroblock (`Ctx::sig_base`).
static CBF_BASE: [u16; 14] = {
    let mut t = planes([85, 89, 93, 97, 101, 0]);
    let mut p = 0;
    while p < 3 {
        t[5 + 4 * p] = (3 * PLANE_CTX + 4 * p) as u16;
        p += 1;
    }
    t
};
static ABS_BASE: [u16; 14] = planes([227, 237, 247, 257, 266, 426]);

/// The arithmetic decoder while one syntax element is read: a copy of the engine in
/// locals, so that its fields stay in registers from bin to bin, and the context
/// states. `BMI`: the CPU has BMI2 and LZCNT (x86-64).
struct Bins<const BMI: bool> {
    eng: Cabac,
    st: *mut State,
}

/// Evaluates `$body` with `$e` a [`Bins`] on the engine of `$self`, compiled for both
/// kinds of CPU, and stores the engine back. `$body` must not return early.
macro_rules! with_bins {
    ($self:ident, $e:ident, $body:expr) => {{
        let st = $self.cabac_state.as_mut_ptr();
        if cfg!(target_arch = "x86_64") && $self.dsp.bmi {
            let mut $e = Bins::<true> { eng: $self.cabac.local(), st };
            let r = $body;
            $self.cabac = $e.eng;
            r
        } else {
            let mut $e = Bins::<false> { eng: $self.cabac.local(), st };
            let r = $body;
            $self.cabac = $e.eng;
            r
        }
    }};
}

impl<const BMI: bool> Bins<BMI> {
    #[inline(always)]
    fn bin(&mut self, ctx: usize) -> u32 {
        debug_assert!(ctx < NUM_CTX);
        // SAFETY: every context index used by this module is below NUM_CTX, and `st`
        // points to that many states, which nothing else uses while `self` lives.
        unsafe {
            let mut state = *self.st.add(ctx);
            let bin = self.eng.decode_reg_x::<BMI>(&mut state);
            *self.st.add(ctx) = state;
            bin
        }
    }

    /// A bin whose context is `a` or, when `second` is set, `b`, where `second` comes
    /// from the bin just before: both states are loaded while that bin is still being
    /// decoded and one is selected, instead of loading from an address that is only
    /// known afterwards.
    #[inline(always)]
    fn bin_either(&mut self, a: usize, b: usize, second: bool) -> u32 {
        debug_assert!(a < NUM_CTX && b < NUM_CTX);
        // SAFETY: as in `bin`. The reads are volatile only so that the compiler keeps
        // them as two loads (it would merge them into one from the selected address).
        unsafe {
            let (sa, sb) = (std::ptr::read_volatile(self.st.add(a)), std::ptr::read_volatile(self.st.add(b)));
            let mut state = if second { sb } else { sa };
            let bin = self.eng.decode_reg_x::<BMI>(&mut state);
            *self.st.add(if second { b } else { a }) = state;
            bin
        }
    }

    /// Up to `max` bins with context `ctx`, stopping after the first 0; returns the
    /// number of 1 bins. The state stays in a register for the whole run.
    #[inline(always)]
    fn bin_run(&mut self, ctx: usize, max: u32) -> u32 {
        debug_assert!(ctx < NUM_CTX);
        // SAFETY: as in `bin`.
        unsafe {
            let mut state = *self.st.add(ctx);
            let mut n = 0;
            while n < max && self.eng.decode_reg_x::<BMI>(&mut state) != 0 {
                n += 1;
            }
            *self.st.add(ctx) = state;
            n
        }
    }

    /// `n` bins with context `ctx`, first bin in the lowest bit if `lsb_first`, else
    /// in the highest. The state stays in a register.
    #[inline(always)]
    fn bins(&mut self, ctx: usize, n: u32, lsb_first: bool) -> u32 {
        debug_assert!(ctx < NUM_CTX);
        // SAFETY: as in `bin`.
        unsafe {
            let mut state = *self.st.add(ctx);
            let mut v = 0;
            for i in 0..n {
                let bin = self.eng.decode_reg_x::<BMI>(&mut state);
                v |= bin << if lsb_first { i } else { n - 1 - i };
            }
            *self.st.add(ctx) = state;
            v
        }
    }

    /// The part of `mb_type` shared by all slice types once the macroblock is known to
    /// be intra; `inc`: context increment of its first bin (0 outside of I slices). Returns 0 for I_NxN, 1..=24 for Intra16x16, 25 for I_PCM.
    fn intra_mb_type(&mut self, base: usize, intra_slice: bool, inc: usize) -> u32 {
        if self.bin(base + inc) == 0 {
            return 0;
        }
        if self.eng.terminate() != 0 {
            return 25;
        }
        let s = if intra_slice { base + 2 } else { base };
        let mut t = 1 + 12 * self.bin(s + 1);
        if self.bin(s + 2) != 0 {
            t += 4 + 4 * self.bin(s + 2 + intra_slice as usize);
        }
        t += 2 * self.bin(s + 3 + intra_slice as usize);
        t += self.bin(s + 3 + 2 * intra_slice as usize);
        t
    }

    /// P slice: 0..=3 inter types, 5.. intra (`5 + intra type`).
    fn mb_type_p(&mut self) -> u32 {
        if self.bin(14) == 0 {
            if self.bin(15) == 0 {
                // P_L0_16x16 or P_8x8
                3 * self.bin(16)
            } else {
                // P_L0_L0_8x16 or P_L0_L0_16x8
                2 - self.bin(17)
            }
        } else {
            5 + self.intra_mb_type(17, false, 0)
        }
    }

    /// B slice: 0..=22 inter types, 23.. intra.
    fn mb_type_b(&mut self, inc: usize) -> u32 {
        if self.bin(27 + inc) == 0 {
            return 0;
        }
        if self.bin(27 + 3) == 0 {
            return 1 + self.bin(27 + 5);
        }
        let mut bits = self.bin(27 + 4) << 3;
        bits |= self.bins(27 + 5, 3, false);
        if bits < 8 {
            return bits + 3;
        }
        match bits {
            13 => 23 + self.intra_mb_type(32, false, 0),
            14 => 11,
            15 => 22,
            _ => {
                bits = (bits << 1) | self.bin(27 + 5);
                bits - 4
            }
        }
    }

    fn sub_type_p(&mut self) -> u32 {
        if self.bin(21) != 0 {
            0
        } else if self.bin(22) == 0 {
            1
        } else if self.bin(23) != 0 {
            2
        } else {
            3
        }
    }

    fn sub_type_b(&mut self) -> u32 {
        if self.bin(36) == 0 {
            return 0;
        }
        if self.bin(37) == 0 {
            return 1 + self.bin(39);
        }
        let mut t = 3;
        if self.bin(38) != 0 {
            if self.bin(39) != 0 {
                return 11 + self.bin(39);
            }
            t += 4;
        }
        t += self.bins(39, 2, false);
        t
    }

    /// `prev_intra_pred_mode_flag` and `rem_intra_pred_mode`; `None` = use the prediction.
    fn intra_mode(&mut self) -> Option<i8> {
        if self.bin(68) != 0 {
            return None;
        }
        Some(self.bins(69, 3, true) as i8)
    }

    /// `coded_block_pattern`; `left_cbp` / `top_cbp` are the neighbours' patterns with
    /// unavailable neighbours passed as 0x0f.
    #[inline(always)]
    fn cbp<const CHROMA: bool>(&mut self, left_cbp: u32, top_cbp: u32, left_pcm: bool, top_pcm: bool) -> u32 {
        // Luma: one bin per 8x8 block; a neighbouring block without coefficients raises the context.
        let la = |b: u32, bit: u32| ((b >> bit) & 1) ^ 1;
        let (l, t) = (if left_pcm { 0x0f } else { left_cbp }, if top_pcm { 0x0f } else { top_cbp });
        let mut cbp = 0u32;
        let inc = la(l, 1) + 2 * la(t, 2);
        cbp |= self.bin(73 + inc as usize);
        // From here on the context depends on the bins before.
        let c = 73 + 2 * la(t, 3) as usize;
        cbp |= self.bin_either(c + 1, c, cbp & 1 != 0) << 1;
        let c = 73 + la(l, 3) as usize;
        cbp |= self.bin_either(c + 2, c, cbp & 1 != 0) << 2;
        let c = 73 + 2 * la(cbp, 1) as usize;
        cbp |= self.bin_either(c + 1, c, cbp & 4 != 0) << 3;

        if !CHROMA {
            return cbp;
        }
        let ca = if left_pcm { 2 } else { (left_cbp >> 4) & 3 };
        let cb = if top_pcm { 2 } else { (top_cbp >> 4) & 3 };
        let inc = (ca != 0) as usize + 2 * (cb != 0) as usize;
        if self.bin(77 + inc) != 0 {
            let inc = 4 + (ca == 2) as usize + 2 * (cb == 2) as usize;
            cbp |= (1 + self.bin(77 + inc)) << 4;
        }
        cbp
    }

    fn qp_delta(&mut self, inc: usize) -> R<i32> {
        if self.bin(60 + inc) == 0 {
            return Ok(0);
        }
        let mut val = 1;
        let mut ctx = 62;
        while self.bin(ctx) != 0 {
            ctx = 63;
            val += 1;
            if val > 104 {
                return Err("mb_qp_delta out of range");
            }
        }
        Ok(if val & 1 != 0 { (val + 1) >> 1 } else { -((val + 1) >> 1) })
    }

    fn ref_idx(&mut self, inc: usize) -> R<i8> {
        let mut r = 0;
        let mut ctx = 54 + inc;
        while self.bin(ctx) != 0 {
            r += 1;
            ctx = if r == 1 { 58 } else { 59 };
            if r >= 32 {
                return Err("ref_idx out of range");
            }
        }
        Ok(r)
    }

    /// One motion vector difference component. `sum` is the sum of the neighbours'
    /// absolute differences. Returns the signed difference.
    #[inline(always)]
    fn mvd_comp(&mut self, base: usize, sum: u32) -> R<i32> {
        let inc = if sum < 3 {
            0
        } else if sum > 32 {
            2
        } else {
            1
        };
        if self.bin(base + inc) == 0 {
            return Ok(0);
        }
        // Prefix: contexts base + 3, 4, 5, then base + 6 for all further bins.
        let mut v = 1i32;
        while v < 4 && self.bin(base + 2 + v as usize) != 0 {
            v += 1;
        }
        if v == 4 {
            v += self.bin_run(base + 6, 5) as i32;
        }
        if v >= 9 {
            let mut k = 3;
            while self.eng.bypass() != 0 {
                v += 1 << k;
                k += 1;
                if k > 24 {
                    return Err("mvd out of range");
                }
            }
            while k > 0 {
                k -= 1;
                v += (self.eng.bypass() as i32) << k;
            }
        }
        Ok(self.eng.bypass_sign(v))
    }
}

impl Ctx {
    #[inline(always)]
    fn bin(&mut self, ctx: usize) -> u32 {
        with_bins!(self, e, e.bin(ctx))
    }

    /// `mb_field_decoding_flag` of a macroblock pair; `left` / `above`: the neighbouring
    /// pair in the same slice is a field pair.
    pub fn cabac_field_flag(&mut self, left: bool, above: bool) -> bool {
        self.bin(70 + left as usize + above as usize) != 0
    }

    pub fn cabac_skip_flag(&mut self) -> bool {
        let mut inc = 0;
        if self.left_type != 0 && self.left_type & MB_SKIP == 0 {
            inc += 1;
        }
        if self.top_type != 0 && self.top_type & MB_SKIP == 0 {
            inc += 1;
        }
        let base = if self.slice_type == SLICE_B { 24 } else { 11 };
        self.bin(base + inc) != 0
    }

    /// `mb_skip_flag` with a known context.
    #[inline(always)]
    pub fn cabac_skip_bin(&mut self, ctx: usize) -> bool {
        self.bin(ctx) != 0
    }

    pub fn cabac_mb_type_i(&mut self) -> u32 {
        let other = |t: u16| (t != 0 && t & MB_I_NXN == 0) as usize;
        let inc = other(self.left_type) + other(self.top_type);
        with_bins!(self, e, e.intra_mb_type(3, true, inc))
    }

    /// P slice: 0..=3 inter types, 5.. intra (`5 + intra type`).
    pub fn cabac_mb_type_p(&mut self) -> u32 {
        with_bins!(self, e, e.mb_type_p())
    }

    /// B slice: 0..=22 inter types, 23.. intra.
    pub fn cabac_mb_type_b(&mut self) -> u32 {
        let other = |t: u16| (t != 0 && t & MB_DIRECT == 0) as usize;
        let inc = other(self.left_type) + other(self.top_type);
        with_bins!(self, e, e.mb_type_b(inc))
    }

    pub fn cabac_sub_type_p(&mut self) -> u32 {
        with_bins!(self, e, e.sub_type_p())
    }

    pub fn cabac_sub_type_b(&mut self) -> u32 {
        with_bins!(self, e, e.sub_type_b())
    }

    pub fn cabac_transform_8x8_flag(&mut self) -> bool {
        let inc = (self.left_type & MB_T8X8 != 0) as usize + (self.top_type & MB_T8X8 != 0) as usize;
        self.bin(399 + inc) != 0
    }

    /// `prev_intra_pred_mode_flag` and `rem_intra_pred_mode`; `None` = use the prediction.
    pub fn cabac_intra_mode(&mut self) -> Option<i8> {
        with_bins!(self, e, e.intra_mode())
    }

    pub fn cabac_chroma_pred_mode(&mut self) -> u8 {
        let mut inc = 0;
        if self.left_type & (MB_I_NXN | MB_I16) != 0 && self.chroma_mode_tab[self.left_xy[0]] != 0 {
            inc += 1;
        }
        if self.top_type & (MB_I_NXN | MB_I16) != 0 && self.chroma_mode_tab[self.top_xy] != 0 {
            inc += 1;
        }
        if self.bin(64 + inc) == 0 {
            0
        } else if self.bin(64 + 3) == 0 {
            1
        } else {
            2 + self.bin(64 + 3) as u8
        }
    }

    /// `coded_block_pattern`; `left_cbp` / `top_cbp` are the neighbours' patterns with
    /// unavailable neighbours passed as 0x0f.
    ///
    /// `CHROMA`: the pattern has a chroma part (not in monochrome and 4:4:4 video).
    pub fn cabac_cbp<const CHROMA: bool>(&mut self, left_cbp: u32, top_cbp: u32, left_pcm: bool, top_pcm: bool) -> u32 {
        with_bins!(self, e, e.cbp::<CHROMA>(left_cbp, top_cbp, left_pcm, top_pcm))
    }

    pub fn cabac_qp_delta(&mut self) -> R<i32> {
        let inc = (self.last_qp_delta != 0) as usize;
        with_bins!(self, e, e.qp_delta(inc))
    }

    /// `ref_idx_lX` for the block at cache index `idx`.
    pub fn cabac_ref_idx(&mut self, list: usize, idx: usize) -> R<i8> {
        let rc = &self.ref_cache[list];
        let mut inc = 0;
        if rc[idx - 1] > 0 && self.direct_cache[idx - 1] == 0 {
            inc += 1;
        }
        if rc[idx - 8] > 0 && self.direct_cache[idx - 8] == 0 {
            inc += 2;
        }
        with_bins!(self, e, e.ref_idx(inc))
    }

    /// Both components of `mvd_lX` for the block at cache index `idx`.
    ///
    /// Not inlined: there is a call for every shape of partition.
    #[inline(never)]
    pub fn cabac_mvd(&mut self, list: usize, idx: usize) -> R<(i32, i32)> {
        let c = &self.mvd_cache[list];
        let (a, b) = (c[idx - 1], c[idx - 8]);
        let sum = [a[0] as u32 + b[0] as u32, a[1] as u32 + b[1] as u32];
        let (x, y) = with_bins!(self, e, (e.mvd_comp(40, sum[0]), e.mvd_comp(47, sum[1])));
        Ok((x?, y?))
    }

    /// Decode `coded_block_flag` for a block of category `cat` with context increment `inc`.
    #[inline(always)]
    pub fn cabac_cbf<const BMI: bool>(&mut self, cabac: &mut Cabac, cat: usize, inc: usize) -> bool {
        // SAFETY: the base plus an increment of at most 3 is below NUM_CTX.
        let st = unsafe { self.cabac_state.get_unchecked_mut(CBF_BASE[cat] as usize + inc) };
        cabac.decode_x::<BMI>(st) != 0
    }

    /// Parse the significance map and levels of one residual block (the
    /// `coded_block_flag`, where there is one, is already known to be 1).
    ///
    /// Returns the number of non-zero coefficients.
    ///
    /// # Safety
    /// `scan` must hold `max_coeff` positions that are valid offsets into `out` (and
    /// `qmul` when not null). With `BMI` the CPU must have BMI2. With `X` `out` points to
    /// `i32` values.
    ///
    /// Not inlined: on its own the function has the registers for its loops, which
    /// inside the parser of a macroblock it has to share with everything that parser
    /// keeps alive.
    #[inline(never)]
    pub unsafe fn cabac_residual<const BMI: bool, const X: bool>(
        &mut self,
        cabac: &mut Cabac,
        cat: usize,
        out: *mut i16,
        scan: *const u8,
        qmul: *const i32,
        max_coeff: usize,
    ) -> R<usize> {
        // The engine in a local: `cabac` points to memory the compiler would keep
        // up to date around every decision.
        let mut eng = cabac.local();
        // SAFETY: the caller's guarantees are passed on.
        let r = unsafe { self.cabac_residual_inner::<BMI, X>(&mut eng, cat, out, scan, qmul, max_coeff) };
        *cabac = eng;
        r
    }

    /// [`Ctx::cabac_residual`] on an engine that is a local of the caller.
    #[inline(always)]
    unsafe fn cabac_residual_inner<const BMI: bool, const X: bool>(
        &mut self,
        cabac: &mut Cabac,
        cat: usize,
        out: *mut i16,
        scan: *const u8,
        qmul: *const i32,
        max_coeff: usize,
    ) -> R<usize> {
        let map = self.map_base[cat] as usize;
        let (sig, last) = (self.sig_base[cat] as usize, self.last_base[cat] as usize);
        let sig8 = self.sig8;
        let st = &mut self.cabac_state;
        let abs = ABS_BASE[cat] as usize;
        let mut index = std::mem::MaybeUninit::<[u8; 64]>::uninit();
        let index = index.as_mut_ptr() as *mut u8;
        let mut n = 0usize;
        // SAFETY: all context indices are below NUM_CTX: the largest are
        // 436 + 14, 451 + 8 and 426 + 9 for 8x8 blocks of field macroblocks, or those of the
        // other planes, `PLANE_CTX` and twice that further on.
        unsafe {
            let last_pos = max_coeff - 1;
            let i = 0usize;
            let mut ended = false;
            if max_coeff == 64 {
                // As below, with the contexts looked up per position. Here neighbouring
                // positions can share a significance context: the state loaded ahead
                // is then older than the one just updated, which is taken instead.
                let (sig_st, last_st) = (st.as_mut_ptr().add(sig), st.as_mut_ptr().add(last));
                let sig_at = |p: usize| sig_st.add(*sig8.get_unchecked(p.min(62)) as usize);
                let last_at = |p: usize| last_st.add(*LAST_CTX_8X8.get_unchecked(p) as usize);
                let mut p = i;
                let mut ctx = sig_at(0);
                let mut state = *ctx;
                let mut is_last = 0u32;
                loop {
                    let (ctx_last, ctx_sig) = (last_at(p), sig_at(p + 1));
                    let next_last = std::ptr::read_volatile(ctx_last);
                    let next_sig = std::ptr::read_volatile(ctx_sig);
                    let bin = cabac.decode_reg_x::<BMI>(&mut state);
                    *ctx = state;
                    if bin & is_last != 0 {
                        ended = true;
                        break;
                    }
                    let take = bin & !is_last & 1;
                    *index.add(n) = 2 * p as u8;
                    n += take as usize;
                    let take = take != 0;
                    let same = ctx_sig == ctx;
                    ctx = if take { ctx_last } else { ctx_sig };
                    state = if take {
                        next_last
                    } else if same {
                        state
                    } else {
                        next_sig
                    };
                    is_last = take as u32;
                    p += !take as usize;
                    if p == last_pos {
                        break;
                    }
                }
            } else if X && cat == 3 && max_coeff == 8 {
                // Chroma DC of 4:2:2: two positions share a context.
                let slots = st.as_mut_ptr().add(map);
                let mut p = 0;
                while p < last_pos {
                    let c = 2 * (p / 2).min(2);
                    if cabac.decode_x::<BMI>(&mut *slots.add(c)) != 0 {
                        *index.add(n) = 2 * p as u8;
                        n += 1;
                        if cabac.decode_x::<BMI>(&mut *slots.add(c + 1)) != 0 {
                            ended = true;
                            break;
                        }
                    }
                    p += 1;
                }
            } else {
                // Whether a coefficient is significant is close to a coin toss, so the
                // loop does not branch on it. The bins are numbered `q = 2 * p` for
                // the significance flag of position `p` and `2 * p + 1` for its last
                // flag, which is also where their contexts are stored (see
                // `cabac::slot`). After a significance bin of 0 the next bin is
                // `q + 2`, after a 1 it is `q + 1`, and after a last flag of 0 again
                // `q + 1`. The states of both are loaded while the current bin is
                // decoded and one is selected. (Each of these contexts is used once
                // per block, so a state loaded early is never stale.) The only
                // branches left are the two ways out.
                let t = st.as_mut_ptr().add(map);
                #[cfg(all(target_arch = "x86_64", not(h264_cabac_portable)))]
                let done = if BMI {
                    // The same loop, written out for the registers of x86-64.
                    n = cabac.sig_map_bmi(t, last_pos, index);
                    true
                } else {
                    false
                };
                #[cfg(not(all(target_arch = "x86_64", not(h264_cabac_portable))))]
                let done = false;
                ended = done;
                if !done {
                    let limit = 2 * last_pos;
                    let mut q = 0usize;
                    let mut state = *t;
                    loop {
                        // Volatile only so that the two loads are not merged into one
                        // load from the selected address. `q + 2 <= limit + 1`: still
                        // a context of this or the next category.
                        let next_1 = std::ptr::read_volatile(t.add(q + 1));
                        let next_2 = std::ptr::read_volatile(t.add(q + 2));
                        let bin = cabac.decode_reg_x::<BMI>(&mut state);
                        *t.add(q) = state;
                        let is_last = q as u32 & 1;
                        if bin & is_last != 0 {
                            ended = true;
                            break;
                        }
                        // A 1 significance bin: record the position.
                        *index.add(n) = q as u8;
                        n += bin as usize;
                        let near = bin | is_last;
                        state = if near != 0 { next_1 } else { next_2 };
                        q += 2 - near as usize;
                        if q == limit {
                            break;
                        }
                    }
                }
            }
            if !ended {
                *index.add(n) = 2 * last_pos as u8;
                n += 1;
            }

            // Levels, last coefficient first. The context of the first bin of a level
            // is `abs + min(eq1, 4)` (eq1 = 1 + number of levels equal to 1 so far)
            // until the first level above 1, and `abs` from then on. Its state is
            // kept in a local while the context stays the same: selecting a state in
            // memory by the outcome of the previous level would put that load, and
            // the forwarding of the store before it, between one level and the next.
            let gt1_max = if cat == 3 { 3 } else { 4 };
            // Bins after the first one of a level above 1 (`$gt1` such levels before it).
            macro_rules! above_one {
                ($gt1:expr) => {{
                    // One context for the whole run of bins.
                    let ctx = st.get_unchecked_mut(abs + 5 + $gt1.min(gt1_max));
                    let mut state = *ctx;
                    let mut level = 2i32;
                    while level < 15 && cabac.decode_reg_x::<BMI>(&mut state) != 0 {
                        level += 1;
                    }
                    *ctx = state;
                    if level >= 15 {
                        let mut e = 0;
                        while cabac.bypass() != 0 {
                            level += 1 << e;
                            e += 1;
                            if e > 22 {
                                return Err("coefficient level out of range");
                            }
                        }
                        while e > 0 {
                            e -= 1;
                            level += (cabac.bypass() as i32) << e;
                        }
                    }
                    level
                }};
            }
            // Sign, dequantisation and store of coefficient `$k` of the significance map.
            macro_rules! put {
                ($k:expr, $level:expr) => {{
                    let level = cabac.bypass_sign($level);
                    let pos = *scan.add(*index.add($k) as usize >> 1) as usize;
                    let v =
                        if qmul.is_null() { level } else { level.wrapping_mul(*qmul.add(pos)).wrapping_add(32) >> 6 };
                    put_coef::<X>(out, pos, v);
                }};
            }
            let mut k = n;
            let mut gt1 = 0usize;
            // Up to and including the first level above 1.
            let mut idx = 1usize;
            let mut cur = *st.get_unchecked(abs + 1);
            while k > 0 {
                k -= 1;
                // (The sign refills for both bins, as does the first bin after this one.)
                if cabac.decode_ahead::<BMI>(&mut cur) != 0 {
                    let level = above_one!(0usize);
                    gt1 = 1;
                    put!(k, level);
                    break;
                }
                if idx < 4 {
                    *st.get_unchecked_mut(abs + idx) = cur;
                    idx += 1;
                    cur = *st.get_unchecked(abs + idx);
                }
                put!(k, 1);
            }
            *st.get_unchecked_mut(abs + idx) = cur;
            // The rest: one context for all first bins.
            if k > 0 {
                let mut first = *st.get_unchecked(abs);
                while k > 0 {
                    k -= 1;
                    let level = if cabac.decode_ahead::<BMI>(&mut first) != 0 {
                        let level = above_one!(gt1);
                        gt1 += 1;
                        level
                    } else {
                        1
                    };
                    put!(k, level);
                }
                *st.get_unchecked_mut(abs) = first;
            }
        }
        Ok(n)
    }
}
