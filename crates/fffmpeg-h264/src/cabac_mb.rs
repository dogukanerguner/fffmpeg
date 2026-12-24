//! CABAC syntax element binarisation and context selection (ITU-T H.264 clause 9.3).
use crate::cabac::Cabac;
use crate::ctx::{Ctx, MB_DIRECT, MB_I16, MB_I_NXN, MB_SKIP, MB_T8X8, R, SLICE_B};
use crate::tables::LAST_CTX_8X8;

/// Context offsets by block category: 0 Intra16x16 DC, 1 Intra16x16 AC, 2 luma 4x4,
/// 3 chroma DC, 4 chroma AC, 5 luma 8x8. Those of the significance map depend on
/// whether the macroblock is a frame or a field macroblock (`Ctx::sig_base`).
static CBF_BASE: [u16; 5] = [85, 89, 93, 97, 101];
static ABS_BASE: [u16; 6] = [227, 237, 247, 257, 266, 426];

impl Ctx {
    #[inline(always)]
    fn bin(&mut self, ctx: usize) -> u32 {
        debug_assert!(ctx < self.cabac_state.len());
        // SAFETY: every context index used by this module is below NUM_CTX.
        let st = unsafe { self.cabac_state.get_unchecked_mut(ctx) };
        self.cabac.decode(st)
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

    /// The part of `mb_type` shared by all slice types once the macroblock is known to
    /// be intra. Returns 0 for I_NxN, 1..=24 for Intra16x16, 25 for I_PCM.
    fn cabac_intra_mb_type(&mut self, base: usize, intra_slice: bool) -> u32 {
        if intra_slice {
            let mut inc = 0;
            if self.left_type != 0 && self.left_type & MB_I_NXN == 0 {
                inc += 1;
            }
            if self.top_type != 0 && self.top_type & MB_I_NXN == 0 {
                inc += 1;
            }
            if self.bin(base + inc) == 0 {
                return 0;
            }
        } else if self.bin(base) == 0 {
            return 0;
        }
        if self.cabac.terminate() != 0 {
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

    pub fn cabac_mb_type_i(&mut self) -> u32 {
        self.cabac_intra_mb_type(3, true)
    }

    /// P slice: 0..=3 inter types, 5.. intra (`5 + intra type`).
    pub fn cabac_mb_type_p(&mut self) -> u32 {
        if self.bin(14) == 0 {
            if self.bin(15) == 0 {
                // P_L0_16x16 or P_8x8
                3 * self.bin(16)
            } else {
                // P_L0_L0_8x16 or P_L0_L0_16x8
                2 - self.bin(17)
            }
        } else {
            5 + self.cabac_intra_mb_type(17, false)
        }
    }

    /// B slice: 0..=22 inter types, 23.. intra.
    pub fn cabac_mb_type_b(&mut self) -> u32 {
        let mut inc = 0;
        if self.left_type != 0 && self.left_type & MB_DIRECT == 0 {
            inc += 1;
        }
        if self.top_type != 0 && self.top_type & MB_DIRECT == 0 {
            inc += 1;
        }
        if self.bin(27 + inc) == 0 {
            return 0;
        }
        if self.bin(27 + 3) == 0 {
            return 1 + self.bin(27 + 5);
        }
        let mut bits = self.bin(27 + 4) << 3;
        bits |= self.bin(27 + 5) << 2;
        bits |= self.bin(27 + 5) << 1;
        bits |= self.bin(27 + 5);
        if bits < 8 {
            return bits + 3;
        }
        match bits {
            13 => 23 + self.cabac_intra_mb_type(32, false),
            14 => 11,
            15 => 22,
            _ => {
                bits = (bits << 1) | self.bin(27 + 5);
                bits - 4
            }
        }
    }

    pub fn cabac_sub_type_p(&mut self) -> u32 {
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

    pub fn cabac_sub_type_b(&mut self) -> u32 {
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
        t += 2 * self.bin(39);
        t += self.bin(39);
        t
    }

    pub fn cabac_transform_8x8_flag(&mut self) -> bool {
        let inc = (self.left_type & MB_T8X8 != 0) as usize + (self.top_type & MB_T8X8 != 0) as usize;
        self.bin(399 + inc) != 0
    }

    /// `prev_intra_pred_mode_flag` and `rem_intra_pred_mode`; `None` = use the prediction.
    pub fn cabac_intra_mode(&mut self) -> Option<i8> {
        if self.bin(68) != 0 {
            return None;
        }
        let mut m = self.bin(69);
        m |= self.bin(69) << 1;
        m |= self.bin(69) << 2;
        Some(m as i8)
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
    pub fn cabac_cbp(&mut self, left_cbp: u32, top_cbp: u32, left_pcm: bool, top_pcm: bool) -> u32 {
        // Luma: one bin per 8x8 block; a neighbouring block without coefficients raises the context.
        let la = |b: u32, bit: u32| ((b >> bit) & 1) ^ 1;
        let (l, t) = (if left_pcm { 0x0f } else { left_cbp }, if top_pcm { 0x0f } else { top_cbp });
        let mut cbp = 0u32;
        let inc = la(l, 1) + 2 * la(t, 2);
        cbp |= self.bin(73 + inc as usize);
        let inc = la(cbp, 0) + 2 * la(t, 3);
        cbp |= self.bin(73 + inc as usize) << 1;
        let inc = la(l, 3) + 2 * la(cbp, 0);
        cbp |= self.bin(73 + inc as usize) << 2;
        let inc = la(cbp, 2) + 2 * la(cbp, 1);
        cbp |= self.bin(73 + inc as usize) << 3;

        // Chroma.
        let ca = if left_pcm { 2 } else { (left_cbp >> 4) & 3 };
        let cb = if top_pcm { 2 } else { (top_cbp >> 4) & 3 };
        let inc = (ca != 0) as usize + 2 * (cb != 0) as usize;
        if self.bin(77 + inc) != 0 {
            let inc = 4 + (ca == 2) as usize + 2 * (cb == 2) as usize;
            cbp |= (1 + self.bin(77 + inc)) << 4;
        }
        cbp
    }

    pub fn cabac_qp_delta(&mut self) -> R<i32> {
        if self.bin(60 + (self.last_qp_delta != 0) as usize) == 0 {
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
    fn cabac_mvd_comp(&mut self, base: usize, sum: u32) -> R<i32> {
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
        let mut v = 1i32;
        let mut ctx = base + 3;
        while v < 9 && self.bin(ctx) != 0 {
            if ctx < base + 6 {
                ctx += 1;
            }
            v += 1;
        }
        if v >= 9 {
            let mut k = 3;
            while self.cabac.bypass() != 0 {
                v += 1 << k;
                k += 1;
                if k > 24 {
                    return Err("mvd out of range");
                }
            }
            while k > 0 {
                k -= 1;
                v += (self.cabac.bypass() as i32) << k;
            }
        }
        Ok(self.cabac.bypass_sign(v))
    }

    /// Both components of `mvd_lX` for the block at cache index `idx`.
    #[inline(always)]
    pub fn cabac_mvd(&mut self, list: usize, idx: usize) -> R<(i32, i32)> {
        let c = &self.mvd_cache[list];
        let (a, b) = (c[idx - 1], c[idx - 8]);
        let x = self.cabac_mvd_comp(40, a[0] as u32 + b[0] as u32)?;
        let y = self.cabac_mvd_comp(47, a[1] as u32 + b[1] as u32)?;
        Ok((x, y))
    }

    /// Decode `coded_block_flag` for a block of category `cat` with context increment `inc`.
    #[inline(always)]
    pub fn cabac_cbf(&mut self, cabac: &mut Cabac, cat: usize, inc: usize) -> bool {
        // SAFETY: the base plus an increment of at most 3 is below NUM_CTX.
        let st = unsafe { self.cabac_state.get_unchecked_mut(CBF_BASE[cat] as usize + inc) };
        cabac.decode(st) != 0
    }

    /// Parse the significance map and levels of one residual block (the
    /// `coded_block_flag`, where there is one, is already known to be 1).
    ///
    /// Returns the number of non-zero coefficients.
    ///
    /// # Safety
    /// `scan` must hold `max_coeff` positions that are valid offsets into `out` (and
    /// `qmul` when not null).
    #[inline(always)]
    pub unsafe fn cabac_residual(
        &mut self,
        cabac: &mut Cabac,
        cat: usize,
        out: *mut i16,
        scan: *const u8,
        qmul: *const i32,
        max_coeff: usize,
    ) -> R<usize> {
        let sig = self.sig_base[cat] as usize;
        let last = self.last_base[cat] as usize;
        let sig8 = self.sig8;
        let st = &mut self.cabac_state;
        let abs = ABS_BASE[cat] as usize;
        let mut index = std::mem::MaybeUninit::<[u8; 64]>::uninit();
        let index = index.as_mut_ptr() as *mut u8;
        let mut n = 0usize;
        // SAFETY: all context indices are below NUM_CTX: the largest are
        // 436 + 14, 451 + 8 and 426 + 9 for 8x8 blocks of field macroblocks.
        unsafe {
            let last_pos = max_coeff - 1;
            let mut i = 0;
            let mut ended = false;
            if cat == 5 {
                while i < last_pos {
                    if cabac.decode(st.get_unchecked_mut(sig + *sig8.get_unchecked(i) as usize)) != 0 {
                        *index.add(n) = i as u8;
                        n += 1;
                        if cabac.decode(st.get_unchecked_mut(last + *LAST_CTX_8X8.get_unchecked(i) as usize)) != 0 {
                            ended = true;
                            break;
                        }
                    }
                    i += 1;
                }
            } else {
                while i < last_pos {
                    if cabac.decode(st.get_unchecked_mut(sig + i)) != 0 {
                        *index.add(n) = i as u8;
                        n += 1;
                        if cabac.decode(st.get_unchecked_mut(last + i)) != 0 {
                            ended = true;
                            break;
                        }
                    }
                    i += 1;
                }
            }
            if !ended {
                *index.add(n) = last_pos as u8;
                n += 1;
            }

            let gt1_max = if cat == 3 { 3 } else { 4 };
            let mut eq1 = 1usize;
            let mut gt1 = 0usize;
            let mut k = n;
            while k > 0 {
                k -= 1;
                let ctx0 = abs + if gt1 != 0 { 0 } else { eq1.min(4) };
                let mut level;
                if cabac.decode(st.get_unchecked_mut(ctx0)) == 0 {
                    level = 1i32;
                    eq1 += 1;
                } else {
                    let ctx = abs + 5 + gt1.min(gt1_max);
                    level = 2;
                    while level < 15 && cabac.decode(st.get_unchecked_mut(ctx)) != 0 {
                        level += 1;
                    }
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
                    gt1 += 1;
                }
                let level = cabac.bypass_sign(level);
                let pos = *scan.add(*index.add(k) as usize) as usize;
                *out.add(pos) = if qmul.is_null() {
                    level as i16
                } else {
                    (level.wrapping_mul(*qmul.add(pos)).wrapping_add(32) >> 6) as i16
                };
            }
        }
        Ok(n)
    }
}
