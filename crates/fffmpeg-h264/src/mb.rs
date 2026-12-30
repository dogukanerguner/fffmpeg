//! Macroblock layer parsing (ITU-T H.264 clause 7.3.5), shared by both entropy coders
//! through the `CABAC` const parameter.
use crate::cabac::Cabac;
use crate::cavlc::Nc;
use crate::ctx::*;
use crate::pic::Mv;
use crate::tables::{CHROMA422_DC_SCAN, GOLOMB_CBP_INTER, GOLOMB_CBP_INTRA, GOLOMB_CBP_LUMA, SCAN8};

static P_TYPES: [u16; 5] = [
    MB_16X16 | MB_P0L0,
    MB_16X8 | MB_P0L0 | MB_P1L0,
    MB_8X16 | MB_P0L0 | MB_P1L0,
    MB_8X8 | MB_P0L0 | MB_P1L0,
    MB_8X8 | MB_P0L0 | MB_P1L0,
];

const L0L0: u16 = MB_P0L0 | MB_P1L0;
const L1L1: u16 = MB_P0L1 | MB_P1L1;
const L0L1: u16 = MB_P0L0 | MB_P1L1;
const L1L0: u16 = MB_P0L1 | MB_P1L0;
const L0BI: u16 = MB_P0L0 | MB_P1L0 | MB_P1L1;
const L1BI: u16 = MB_P0L1 | MB_P1L0 | MB_P1L1;
const BIL0: u16 = MB_P0L0 | MB_P0L1 | MB_P1L0;
const BIL1: u16 = MB_P0L0 | MB_P0L1 | MB_P1L1;
const BIBI: u16 = MB_P0L0 | MB_P0L1 | MB_P1L0 | MB_P1L1;

static B_TYPES: [u16; 23] = [
    MB_DIRECT,
    MB_16X16 | MB_P0L0,
    MB_16X16 | MB_P0L1,
    MB_16X16 | MB_P0L0 | MB_P0L1,
    MB_16X8 | L0L0,
    MB_8X16 | L0L0,
    MB_16X8 | L1L1,
    MB_8X16 | L1L1,
    MB_16X8 | L0L1,
    MB_8X16 | L0L1,
    MB_16X8 | L1L0,
    MB_8X16 | L1L0,
    MB_16X8 | L0BI,
    MB_8X16 | L0BI,
    MB_16X8 | L1BI,
    MB_8X16 | L1BI,
    MB_16X8 | BIL0,
    MB_8X16 | BIL0,
    MB_16X8 | BIL1,
    MB_8X16 | BIL1,
    MB_16X8 | BIBI,
    MB_8X16 | BIBI,
    MB_8X8,
];

static P_SUB: [u8; 4] = [SUB_8X8 | SUB_L0, SUB_8X4 | SUB_L0, SUB_4X8 | SUB_L0, SUB_4X4 | SUB_L0];

static B_SUB: [u8; 13] = [
    SUB_DIRECT,
    SUB_8X8 | SUB_L0,
    SUB_8X8 | SUB_L1,
    SUB_8X8 | SUB_L0 | SUB_L1,
    SUB_8X4 | SUB_L0,
    SUB_4X8 | SUB_L0,
    SUB_8X4 | SUB_L1,
    SUB_4X8 | SUB_L1,
    SUB_8X4 | SUB_L0 | SUB_L1,
    SUB_4X8 | SUB_L0 | SUB_L1,
    SUB_4X4 | SUB_L0,
    SUB_4X4 | SUB_L1,
    SUB_4X4 | SUB_L0 | SUB_L1,
];

static IDENTITY4: [u8; 4] = [0, 1, 2, 3];

#[inline(always)]
fn median3(a: i16, b: i16, c: i16) -> i16 {
    a.max(b).min(a.min(b).max(c))
}

impl Ctx {
    #[inline(always)]
    fn mvd_abs(v: i32) -> u8 {
        v.unsigned_abs().min(127) as u8
    }

    /// Parse and reconstruct one non-skipped macroblock. `find_neighbours` must have run.
    ///
    /// `IL`: the picture is a field or a macroblock-adaptive frame. `X`: see `Ctx::ext`.
    pub fn decode_mb<const CABAC: bool, const IL: bool, const X: bool>(&mut self) -> R<()> {
        if !X {
            self.prefetch_ahead();
        }
        let st = self.slice_type;
        let t = if CABAC {
            match st {
                SLICE_I => self.cabac_mb_type_i(),
                SLICE_P => self.cabac_mb_type_p(),
                _ => self.cabac_mb_type_b(),
            }
        } else {
            self.br.ue()
        };
        self.nnz8 = [0; 4];
        self.luma_dc_nz = false;
        self.chroma_dc_nz = [false; 2];
        if X {
            self.nnzc8 = [[0; 4]; 2];
        }
        let r = match st {
            SLICE_I => self.decode_intra::<CABAC, IL, X>(t),
            SLICE_P if t >= 5 => self.decode_intra::<CABAC, IL, X>(t - 5),
            SLICE_B if t >= 23 => self.decode_intra::<CABAC, IL, X>(t - 23),
            _ => self.decode_inter::<CABAC, IL, X>(t),
        };
        if r.is_err() {
            // Kernels rely on the coefficient buffer being all zero between macroblocks.
            self.coef.0.fill(0);
            self.luma_dc = [0; 16];
            self.chroma_dc = [[0; 4]; 2];
            self.luma_dc32 = [0; 16];
            self.chroma_dc32 = [[0; 8]; 2];
            self.plane_dc32 = [[0; 16]; 2];
        }
        r
    }

    /// Is the macroblock lossless (`TransformBypassModeFlag`)?
    #[inline(always)]
    pub(crate) fn lossless<const X: bool>(&self) -> bool {
        // (`qp` includes the offset of the bit depth.)
        X && self.format.bypass && self.qp == 0
    }

    fn read_qp_delta<const CABAC: bool, const X: bool>(&mut self) -> R<()> {
        let delta = if CABAC { self.cabac_qp_delta()? } else { self.br.se() };
        self.last_qp_delta = delta;
        if delta != 0 {
            let off = if X { self.qp_off } else { 0 };
            if !(-26 - off / 2..=25 + off / 2).contains(&delta) {
                return Err("mb_qp_delta out of range");
            }
            // `qp` includes the offset, which makes its lowest value 0.
            let mut qp = self.qp + delta;
            if qp < 0 {
                qp += 52 + off;
            } else if qp > 51 + off {
                qp -= 52 + off;
            }
            self.set_qp::<X>(qp - off);
        }
        Ok(())
    }

    fn decode_pcm<const CABAC: bool, const X: bool>(&mut self) -> R<()> {
        // Samples of a chroma block, and bytes of all samples (packed without gaps).
        let nc = if !X || self.format.chroma != 0 { self.mb_cw * self.mb_ch } else { 0 };
        let bytes = if X { (256 + 2 * nc) * self.format.depth as usize / 8 } else { 384 };
        let src;
        if CABAC {
            let off = self.cabac.byte_pos();
            if off + bytes > self.cabac_len {
                return Err("I_PCM samples beyond the end of the slice");
            }
            // SAFETY: `off + bytes <= cabac_len`, inside the padded RBSP buffer.
            unsafe {
                src = self.cabac_base.add(off);
                self.cabac_base = src.add(bytes);
                self.cabac_len -= off + bytes;
                self.cabac.init(self.cabac_base, self.cabac_len);
            }
        } else {
            self.br.align();
            if self.br.bits_left() < 8 * bytes {
                return Err("I_PCM samples beyond the end of the slice");
            }
            src = self.br.byte_ptr();
            self.br.skip(8 * bytes as u32);
        }
        // SAFETY: `bytes` readable bytes at `src` (with padding behind them); the
        // destination is the current macroblock.
        unsafe {
            if X {
                self.store_pcm(src, nc);
                self.mb_type = MB_PCM;
                self.cbp = 0x72f;
                self.last_qp_delta = 0;
                self.write_back_common();
                let xy = self.mb_xy;
                // The deblocking filter takes the QP to be 0.
                self.qp_tab[xy] = self.qp_off as u8;
                self.nnz_tab[xy] = [16; 24];
                if self.format.chroma >= 2 {
                    self.nnzc_tab[xy] = [[16; 16]; 2];
                }
                self.nz_mask[xy] = 0xffff;
                return Ok(());
            }
            let y = self.cur_planes[0].offset((self.mb_y * 16) as isize * self.ls + (self.mb_x * 16) as isize);
            for r in 0..16 {
                std::ptr::copy_nonoverlapping(src.add(r * 16), y.offset(r as isize * self.ls), 16);
            }
            for c in 0..2 {
                let d = self.cur_planes[1 + c].offset((self.mb_y * 8) as isize * self.cs + (self.mb_x * 8) as isize);
                for r in 0..8 {
                    std::ptr::copy_nonoverlapping(src.add(256 + c * 64 + r * 8), d.offset(r as isize * self.cs), 8);
                }
            }
        }
        self.mb_type = MB_PCM;
        self.cbp = 0x72f;
        self.last_qp_delta = 0;
        self.write_back_common();
        let xy = self.mb_xy;
        self.qp_tab[xy] = 0;
        self.nnz_tab[xy] = [16; 24];
        self.nz_mask[xy] = 0xffff;
        Ok(())
    }

    /// The samples of an I_PCM macroblock: 256 of luma and `nc` of each chroma plane.
    ///
    /// # Safety
    /// They must be readable at `src`, with four bytes behind the last one.
    unsafe fn store_pcm(&mut self, src: *const u8, nc: usize) {
        let depth = self.format.depth as usize;
        let mut n = 0;
        for p in 0..3 {
            let (w, h, stride) = if p == 0 { (16, 16, self.ls) } else { (self.mb_cw, self.mb_ch, self.cs) };
            let at = (self.mb_y * h) as isize * stride + ((self.mb_x * w) << self.px) as isize;
            for y in 0..h {
                for x in 0..w {
                    // SAFETY: as required of the caller; the destination lies in the
                    // current macroblock.
                    unsafe {
                        let v = if p > 0 && nc == 0 {
                            1 << (depth - 1)
                        } else {
                            let bit = n * depth;
                            let word = u32::from_be_bytes(*(src.add(bit / 8) as *const [u8; 4]));
                            n += 1;
                            (word << (bit % 8)) >> (32 - depth)
                        };
                        let row = self.cur_planes[p].offset(at + y as isize * stride);
                        if self.px == 0 {
                            *row.add(x) = v as u8;
                        } else {
                            *(row as *mut u16).add(x) = v as u16;
                        }
                    }
                }
            }
        }
    }

    fn decode_intra<const CABAC: bool, const IL: bool, const X: bool>(&mut self, it: u32) -> R<()> {
        if it > 25 {
            return Err("invalid intra mb_type");
        }
        let st = self.slice_type;
        let xy = self.mb_xy;
        self.write_back_no_motion(0, st != SLICE_I);
        self.write_back_no_motion(1, st == SLICE_B);
        if st == SLICE_B {
            self.direct_tab[xy] = 0;
        }
        if CABAC {
            self.chroma_mode_tab[xy] = 0;
        }
        if it == 25 {
            return self.decode_pcm::<CABAC, X>();
        }
        if IL && self.mbaff {
            self.fill_nnz_cache_aff(if CABAC { 1 } else { 64 });
        } else {
            self.fill_nnz_cache(if CABAC { 1 } else { 64 });
        }
        if X && self.format.chroma >= 2 {
            self.fill_nnzc_cache(if CABAC { 1 } else { 64 });
        }
        self.clear_nnz();
        if it == 0 {
            self.mb_type = MB_I_NXN;
            if self.transform_8x8_mode {
                let f = if CABAC { self.cabac_transform_8x8_flag() } else { self.br.read1() != 0 };
                if f {
                    self.mb_type |= MB_T8X8;
                }
            }
            if IL && self.mbaff {
                self.fill_ipred_cache_aff();
            } else {
                self.fill_ipred_cache();
            }
            let t8 = self.mb_type & MB_T8X8 != 0;
            let n = if t8 { 4 } else { 16 };
            for i in 0..n {
                let idx = SCAN8[if t8 { 4 * i } else { i }] as usize;
                let (a, b) = (self.ipred_cache[idx - 1], self.ipred_cache[idx - 8]);
                let pred = if a < 0 || b < 0 { 2 } else { a.min(b) };
                let rem = if CABAC {
                    self.cabac_intra_mode()
                } else if self.br.read1() != 0 {
                    None
                } else {
                    Some(self.br.read(3) as i8)
                };
                let mode = match rem {
                    None => pred,
                    Some(r) if r < pred => r,
                    Some(r) => r + 1,
                };
                self.ipred_cache[idx] = mode;
                if t8 {
                    self.ipred_cache[idx + 1] = mode;
                    self.ipred_cache[idx + 8] = mode;
                    self.ipred_cache[idx + 9] = mode;
                }
            }
        } else {
            self.mb_type = MB_I16;
            self.intra16_mode = ((it - 1) & 3) as u8;
            self.cbp = [0, 0x10, 0x20][(((it - 1) >> 2) % 3) as usize] | if it >= 13 { 15 } else { 0 };
        }
        let cm = if X && matches!(self.format.chroma, 0 | 3) {
            self.cbp &= 15;
            0
        } else if CABAC {
            self.cabac_chroma_pred_mode() as u32
        } else {
            self.br.ue()
        };
        if cm > 3 {
            return Err("invalid intra chroma prediction mode");
        }
        self.chroma_pred_mode = cm as u8;
        if CABAC {
            self.chroma_mode_tab[xy] = cm as u8;
        }
        if it == 0 {
            self.cbp = self.read_cbp::<CABAC, IL, X>(true)?;
        }
        if self.cbp != 0 || it != 0 {
            self.read_qp_delta::<CABAC, X>()?;
        } else {
            self.last_qp_delta = 0;
        }
        self.residual::<CABAC, X>(true)?;
        self.recon_intra::<IL, X>()?;
        self.write_back_common();
        self.write_back_nnz();
        if X && self.format.chroma >= 2 {
            self.write_back_nnzc();
        }
        if it == 0 {
            self.write_back_ipred();
        }
        Ok(())
    }

    fn read_cbp<const CABAC: bool, const IL: bool, const X: bool>(&mut self, intra: bool) -> R<u32> {
        // Whether the pattern has a chroma part.
        let chroma = !X || matches!(self.format.chroma, 1 | 2);
        if CABAC {
            let mut left_pcm = self.left_type & MB_PCM != 0;
            let l = if self.left_type == 0 {
                0x0f
            } else if IL && self.left_mix != 0 {
                // Each half may face another macroblock: I_PCM is folded into the value.
                left_pcm = false;
                self.left_cbp_aff()
            } else {
                self.cbp_tab[self.left_xy[0]] as u32
            };
            let t = if self.top_type != 0 { self.cbp_tab[self.top_xy] as u32 } else { 0x0f };
            let top_pcm = self.top_type & MB_PCM != 0;
            Ok(if chroma {
                self.cabac_cbp::<true>(l, t, left_pcm, top_pcm)
            } else {
                self.cabac_cbp::<false>(l, t, left_pcm, top_pcm)
            })
        } else {
            let v = self.br.ue() as usize;
            if !chroma {
                let table = &GOLOMB_CBP_LUMA[!intra as usize];
                return table.get(v).map(|&c| c as u32).ok_or("invalid coded_block_pattern");
            }
            if v >= 48 {
                return Err("invalid coded_block_pattern");
            }
            Ok(if intra { GOLOMB_CBP_INTRA[v] } else { GOLOMB_CBP_INTER[v] } as u32)
        }
    }

    #[inline(always)]
    fn read_ref<const CABAC: bool>(&mut self, list: usize, idx: usize) -> R<i8> {
        let n = self.ref_count[list];
        if n <= 1 {
            return Ok(0);
        }
        let r = if CABAC { self.cabac_ref_idx(list, idx)? as u32 } else { self.br.te(n as u32 - 1) };
        if r as usize >= n {
            return Err("reference index out of range");
        }
        Ok(r as i8)
    }

    /// Read one motion vector difference, add the prediction and store the vector for a
    /// `w`x`h` block rectangle at cache index `idx`.
    #[inline(always)]
    fn read_mv<const CABAC: bool>(&mut self, list: usize, idx: usize, w: usize, h: usize, pred: Mv) -> R<()> {
        let (dx, dy) = if CABAC {
            let d = self.cabac_mvd(list, idx)?;
            self.fill_mvd(list, idx, w, h, [Self::mvd_abs(d.0), Self::mvd_abs(d.1)]);
            d
        } else {
            let dx = self.br.se();
            (dx, self.br.se())
        };
        let mv = Mv { x: (pred.x as i32).wrapping_add(dx) as i16, y: (pred.y as i32).wrapping_add(dy) as i16 };
        fill_rect(&mut self.mv_cache[list], idx, w, h, mv);
        Ok(())
    }

    fn decode_inter<const CABAC: bool, const IL: bool, const X: bool>(&mut self, t: u32) -> R<()> {
        let b_slice = self.slice_type == SLICE_B;
        let nl = if b_slice { 2 } else { 1 };
        let flags = if b_slice {
            *B_TYPES.get(t as usize).ok_or("invalid mb_type")?
        } else {
            *P_TYPES.get(t as usize).ok_or("invalid mb_type")?
        };
        self.mb_type = flags;
        if IL && self.mbaff {
            for l in 0..nl {
                self.fill_mv_cache_aff(l);
                if CABAC {
                    self.fill_mvd_cache_aff(l);
                }
            }
            if b_slice && CABAC {
                self.fill_direct_cache_aff();
            }
        } else if flags & (MB_DIRECT | MB_16X16) != 0 {
            // One partition: the neighbours of its corners are enough.
            for l in 0..nl {
                self.fill_mv_cache_corners(l);
            }
            if CABAC && flags & MB_DIRECT == 0 {
                self.fill_mvd_cache_corners(nl);
            }
        } else {
            for l in 0..nl {
                self.fill_mv_cache(l);
                if CABAC {
                    self.fill_mvd_cache(l);
                }
            }
            if b_slice && CABAC {
                self.fill_direct_cache();
            }
        }
        let mut direct_bits = 0u8;
        let mut no_sub8x8 = true;

        if flags & MB_DIRECT != 0 {
            self.pred_direct::<IL>(15);
            direct_bits = 15;
            no_sub8x8 = self.direct_8x8_inference;
        } else if flags & MB_16X16 != 0 && !(IL && self.mbaff) {
            // Everything later on reads the motion of a 16x16 partition from its first
            // block (index 12).
            for l in 0..nl {
                let used = flags & (MB_P0L0 << (2 * l)) != 0;
                self.ref_cache[l][12] = if used { self.read_ref::<CABAC>(l, 12)? } else { REF_NOT_USED };
            }
            for l in 0..nl {
                let mut mvd = [0u8; 2];
                self.mv_cache[l][12] = if flags & (MB_P0L0 << (2 * l)) != 0 {
                    let p = self.pred_mv::<IL>(l, 12, 4, self.ref_cache[l][12]);
                    let (dx, dy) = if CABAC {
                        let d = self.cabac_mvd(l, 12)?;
                        mvd = [Self::mvd_abs(d.0), Self::mvd_abs(d.1)];
                        d
                    } else {
                        let dx = self.br.se();
                        (dx, self.br.se())
                    };
                    Mv { x: (p.x as i32).wrapping_add(dx) as i16, y: (p.y as i32).wrapping_add(dy) as i16 }
                } else {
                    Mv::ZERO
                };
                if CABAC {
                    self.mvd_tab[l][self.mb_xy] = [mvd; 8];
                }
            }
        } else if flags & MB_8X8 != 0 {
            for i in 0..4 {
                let s = if CABAC {
                    if b_slice {
                        self.cabac_sub_type_b()
                    } else {
                        self.cabac_sub_type_p()
                    }
                } else {
                    self.br.ue()
                } as usize;
                let st = if b_slice {
                    *B_SUB.get(s).ok_or("invalid sub_mb_type")?
                } else {
                    *P_SUB.get(s).ok_or("invalid sub_mb_type")?
                };
                self.sub_type[i] = st;
                if st & SUB_DIRECT != 0 {
                    direct_bits |= 1 << i;
                    no_sub8x8 &= self.direct_8x8_inference;
                } else if st & SUB_8X8 == 0 {
                    no_sub8x8 = false;
                }
            }
            if direct_bits != 0 {
                self.pred_direct::<IL>(direct_bits as u32);
                for l in 0..2 {
                    self.ref_cache[l][14] = REF_UNAVAILABLE;
                    self.ref_cache[l][30] = REF_UNAVAILABLE;
                }
                if CABAC {
                    for i in 0..4 {
                        if direct_bits & (1 << i) != 0 {
                            let idx = SCAN8[4 * i] as usize;
                            self.direct_cache[idx] = 1;
                            self.direct_cache[idx + 1] = 1;
                            self.direct_cache[idx + 8] = 1;
                            self.direct_cache[idx + 9] = 1;
                        }
                    }
                }
            }
            let ref0_only = !b_slice && t == 4;
            for l in 0..nl {
                for i in 0..4 {
                    let st = self.sub_type[i];
                    if st & SUB_DIRECT != 0 {
                        continue;
                    }
                    let idx = SCAN8[4 * i] as usize;
                    let r = if st & (SUB_L0 << l) != 0 {
                        if ref0_only {
                            0
                        } else {
                            self.read_ref::<CABAC>(l, idx)?
                        }
                    } else {
                        REF_NOT_USED
                    };
                    // The top-left entry stays "unavailable" until the block's vectors are read.
                    let rc = &mut self.ref_cache[l];
                    rc[idx + 1] = r;
                    rc[idx + 8] = r;
                    rc[idx + 9] = r;
                }
            }
            for l in 0..nl {
                for i in 0..4 {
                    let idx = SCAN8[4 * i] as usize;
                    let r = self.ref_cache[l][idx + 1];
                    self.ref_cache[l][idx] = r;
                    let st = self.sub_type[i];
                    if st & SUB_DIRECT != 0 {
                        if CABAC {
                            self.fill_mvd(l, idx, 2, 2, [0; 2]);
                        }
                        continue;
                    }
                    if st & (SUB_L0 << l) == 0 {
                        fill_rect(&mut self.mv_cache[l], idx, 2, 2, Mv::ZERO);
                        if CABAC {
                            self.fill_mvd(l, idx, 2, 2, [0; 2]);
                        }
                        continue;
                    }
                    if st & SUB_8X8 != 0 {
                        let p = self.pred_mv::<IL>(l, idx, 2, r);
                        self.read_mv::<CABAC>(l, idx, 2, 2, p)?;
                    } else if st & SUB_8X4 != 0 {
                        for k in 0..2 {
                            let p = self.pred_mv::<IL>(l, idx + 8 * k, 2, r);
                            self.read_mv::<CABAC>(l, idx + 8 * k, 2, 1, p)?;
                        }
                    } else if st & SUB_4X8 != 0 {
                        for k in 0..2 {
                            let p = self.pred_mv::<IL>(l, idx + k, 1, r);
                            self.read_mv::<CABAC>(l, idx + k, 1, 2, p)?;
                        }
                    } else {
                        for k in 0..4 {
                            let o = idx + (k & 1) + 8 * (k >> 1);
                            let p = self.pred_mv::<IL>(l, o, 1, r);
                            self.read_mv::<CABAC>(l, o, 1, 1, p)?;
                        }
                    }
                }
            }
        } else {
            // 16x16, 16x8 or 8x16: (cache index, width, height) of each partition.
            let parts: &[(usize, usize, usize)] = if flags & MB_16X16 != 0 {
                &[(12, 4, 4)]
            } else if flags & MB_16X8 != 0 {
                &[(12, 4, 2), (28, 4, 2)]
            } else {
                &[(12, 2, 4), (14, 2, 4)]
            };
            for l in 0..nl {
                for (p, &(idx, w, h)) in parts.iter().enumerate() {
                    let used = flags & (MB_P0L0 << (p + 2 * l)) != 0;
                    let r = if used { self.read_ref::<CABAC>(l, idx)? } else { REF_NOT_USED };
                    fill_rect(&mut self.ref_cache[l], idx, w, h, r);
                }
            }
            for l in 0..nl {
                for (p, &(idx, w, h)) in parts.iter().enumerate() {
                    let used = flags & (MB_P0L0 << (p + 2 * l)) != 0;
                    if !used {
                        fill_rect(&mut self.mv_cache[l], idx, w, h, Mv::ZERO);
                        if CABAC {
                            self.fill_mvd(l, idx, w, h, [0; 2]);
                        }
                        continue;
                    }
                    let r = self.ref_cache[l][idx];
                    let pred = if flags & MB_16X16 != 0 {
                        self.pred_mv::<IL>(l, 12, 4, r)
                    } else if flags & MB_16X8 != 0 {
                        self.pred_mv_16x8::<IL>(l, p, r)
                    } else {
                        self.pred_mv_8x16::<IL>(l, p, r)
                    };
                    self.read_mv::<CABAC>(l, idx, w, h, pred)?;
                }
            }
        }

        if !X {
            self.prefetch_ref::<IL>(12);
        }
        self.cbp = self.read_cbp::<CABAC, IL, X>(false)?;
        if self.cbp & 15 != 0 && self.transform_8x8_mode && no_sub8x8 {
            let f = if CABAC { self.cabac_transform_8x8_flag() } else { self.br.read1() != 0 };
            if f {
                self.mb_type |= MB_T8X8;
            }
        }
        if IL && self.mbaff {
            self.fill_nnz_cache_aff(if CABAC { 0 } else { 64 });
        } else {
            self.fill_nnz_cache(if CABAC { 0 } else { 64 });
        }
        if X && self.format.chroma >= 2 {
            self.fill_nnzc_cache(if CABAC { 0 } else { 64 });
        }
        self.clear_nnz();
        if self.cbp != 0 {
            self.read_qp_delta::<CABAC, X>()?;
            self.residual::<CABAC, X>(false)?;
        } else {
            self.last_qp_delta = 0;
        }
        self.recon_inter::<IL, X>();
        self.write_back_inter::<CABAC, IL, X>(direct_bits);
        Ok(())
    }

    #[inline(always)]
    fn write_back_inter<const CABAC: bool, const IL: bool, const X: bool>(&mut self, direct_bits: u8) {
        let b_slice = self.slice_type == SLICE_B;
        self.write_back_common();
        self.write_back_nnz();
        if X && self.format.chroma >= 2 {
            self.write_back_nnzc();
        }
        self.write_back_motion::<IL>(0);
        if b_slice {
            self.write_back_motion::<IL>(1);
            self.direct_tab[self.mb_xy] = direct_bits;
        } else {
            self.write_back_no_motion(1, true);
        }
        // (A 16x16 partition has stored its differences already.)
        let stored = self.mb_type & MB_16X16 != 0 && !(IL && self.mbaff);
        if CABAC && self.mb_type & (MB_DIRECT | MB_SKIP) == 0 && !stored {
            self.write_back_mvd(0);
            if b_slice {
                self.write_back_mvd(1);
            }
        }
    }

    /// Motion vector of a P_Skip macroblock, read straight from the picture tables
    /// (clause 8.4.1.1). Relies on unused / intra blocks being stored with zero vectors.
    #[inline(always)]
    fn pskip_mv(&self) -> Mv {
        if self.left_type == 0 || self.top_type == 0 {
            return Mv::ZERO;
        }
        let (xy, w) = (self.mb_xy, self.row_step);
        // SAFETY: the neighbours tested above (and below) are inside the picture.
        unsafe {
            let (ra, a) = (*self.ref_idx_ptr(0, xy - 1).add(1), *self.mv_ptr(0, xy - 1).add(3));
            let (rb, b) = (*self.ref_idx_ptr(0, xy - w).add(2), *self.mv_ptr(0, xy - w).add(12));
            if (ra == 0 && a.as_u32() == 0) || (rb == 0 && b.as_u32() == 0) {
                return Mv::ZERO;
            }
            let (rc, c) = if self.topright_type != 0 {
                (*self.ref_idx_ptr(0, xy - w + 1).add(2), *self.mv_ptr(0, xy - w + 1).add(12))
            } else if self.topleft_type != 0 {
                (*self.ref_idx_ptr(0, xy - w - 1).add(3), *self.mv_ptr(0, xy - w - 1).add(15))
            } else {
                (REF_UNAVAILABLE, Mv::ZERO)
            };
            match (ra == 0, rb == 0, rc == 0) {
                (true, false, false) => a,
                (false, true, false) => b,
                (false, false, true) => c,
                _ => Mv { x: median3(a.x, b.x, c.x), y: median3(a.y, b.y, c.y) },
            }
        }
    }

    /// Decode a skipped macroblock (P_Skip or B_Skip). `find_neighbours` must have run.
    pub fn decode_skip<const IL: bool, const X: bool>(&mut self) {
        if !X {
            self.prefetch_ahead();
        }
        let xy = self.mb_xy;
        if X && self.format.chroma >= 2 {
            self.nnzc_tab[xy] = [[0; 16]; 2];
        }
        let aff = IL && self.mbaff;
        self.cbp = 0;
        self.last_qp_delta = 0;
        if self.slice_type == SLICE_B {
            if aff {
                self.fill_mv_cache_aff(0);
                self.fill_mv_cache_aff(1);
            } else {
                self.fill_mv_cache_corners(0);
                self.fill_mv_cache_corners(1);
            }
            self.mb_type = MB_DIRECT | MB_SKIP;
            self.pred_direct::<IL>(15);
            if !X {
                self.prefetch_ref::<IL>(12);
            }
            self.recon_inter::<IL, X>();
            self.write_back_common();
            self.nnz_tab[xy] = [0; 24];
            self.nz_mask[xy] = 0;
            self.write_back_motion::<IL>(0);
            self.write_back_motion::<IL>(1);
            self.direct_tab[xy] = 15;
        } else {
            self.mb_type = MB_16X16 | MB_P0L0 | MB_SKIP | MB_UNIFORM;
            let mv = if aff {
                // Neighbours of the other kind (frame / field) enter with scaled vectors.
                self.fill_mv_cache_aff(0);
                let (rc, mc) = (&self.ref_cache[0], &self.mv_cache[0]);
                if self.left_type == 0
                    || self.top_type == 0
                    || (rc[11] == 0 && mc[11].as_u32() == 0)
                    || (rc[4] == 0 && mc[4].as_u32() == 0)
                {
                    Mv::ZERO
                } else {
                    self.pred_mv::<IL>(0, 12, 4, 0)
                }
            } else {
                self.pskip_mv()
            };
            let rs = if IL { self.rs } else { 0 };
            self.mv_cache[0][12] = mv;
            self.ref_cache[0][12] = 0;
            if !X {
                self.prefetch_ref::<IL>(12);
            }
            // SAFETY: reference 0 exists in every P slice; `xy` is inside the picture.
            unsafe {
                self.mc_part::<IL, X>(12, 0, 0, 4, 4);
                *(self.mv_ptr(0, xy) as *mut [Mv; 16]) = [mv; 16];
                *(self.ref_idx_ptr(0, xy) as *mut [i8; 4]) = [0; 4];
                *(self.ref_id_ptr(0, xy) as *mut [i32; 4]) = [self.refs[rs][0][0].id; 4];
            }
            self.write_back_common();
            self.nnz_tab[xy] = [0; 24];
            self.nz_mask[xy] = 0;
            self.write_back_no_motion(1, true);
        }
        if !IL && !X {
            self.still_tab[xy] = self.still_key();
        }
    }

    /// Parse the residual of the current macroblock into the coefficient buffers.
    #[inline(always)]
    fn residual<const CABAC: bool, const X: bool>(&mut self, intra: bool) -> R<()> {
        // The arithmetic decoder works on a local copy for the whole macroblock so that
        // it lives in registers: stores into the coefficient buffers and context
        // states cannot alias a local.
        // With BMI2 and LZCNT the decisions are coded with them (the instructions are
        // in assembly blocks; the rest of the function is compiled as always).
        let (r, engine) = if CABAC && self.dsp.bmi {
            self.residual_blocks::<CABAC, true, X>(intra, self.cabac)
        } else {
            self.residual_blocks::<CABAC, false, X>(intra, self.cabac)
        };
        if CABAC {
            self.cabac = engine;
        }
        r
    }

    /// The engine is passed and returned by value: a reference to it would force its
    /// fields into memory after every bin. `BMI`: the CPU has BMI2 and LZCNT.
    fn residual_blocks<const CABAC: bool, const BMI: bool, const X: bool>(
        &mut self,
        intra: bool,
        eng: Cabac,
    ) -> (R<()>, Cabac) {
        let mut eng = eng.local();
        let r = self.residual_parse::<CABAC, BMI, X>(intra, &mut eng);
        (r, eng)
    }

    #[inline(always)]
    fn residual_parse<const CABAC: bool, const BMI: bool, const X: bool>(
        &mut self,
        intra: bool,
        eng: &mut Cabac,
    ) -> R<()> {
        // SAFETY: the parameter set is kept alive by `self.pps` for the whole slice; the
        // reference is detached only to allow calling `&mut self` parsers below.
        let pps: &crate::ps::Pps = unsafe { &*std::sync::Arc::as_ptr(self.pps.as_ref().ok_or("no active PPS")?) };
        let qp = self.qp as usize;
        let cbp = self.cbp;
        let coef = self.coef.0.as_mut_ptr();
        let (scan4, scan4_dc, scan8, scan8_cavlc) = (self.scan4, self.scan4_dc, self.scan8, self.scan8_cavlc);
        // The levels of lossless macroblocks stay what they are.
        let raw = self.lossless::<X>();
        let factors = |t: *const i32| if raw { std::ptr::null() } else { t };
        let full = X && self.format.chroma == 3;
        if full && CABAC && self.mb_type & MB_T8X8 != 0 {
            self.only_8x8_neighbours();
        }
        // DC coded flags of the neighbours for the CABAC coded_block_flag contexts.
        let (ldc, tdc) = if CABAC {
            let un = if intra { 7 } else { 0 };
            (
                if self.left_type != 0 { (self.cbp_tab[self.left_xy[0]] >> 8) as usize } else { un },
                if self.top_type != 0 { (self.cbp_tab[self.top_xy] >> 8) as usize } else { un },
            )
        } else {
            (0, 0)
        };
        // SAFETY: all block pointers stay inside `coef` (24 blocks of 16) and the scan
        // tables only hold positions below the block size.
        unsafe {
            let ac_scan = &scan4[1..];
            if self.mb_type & MB_I16 != 0 {
                let dc = if X { self.luma_dc32.as_mut_ptr() as *mut i16 } else { self.luma_dc.as_mut_ptr() };
                let n = if CABAC {
                    if self.cabac_cbf::<BMI>(eng, 0, (ldc & 1) + 2 * (tdc & 1)) {
                        self.cbp |= 0x100;
                        self.cabac_residual::<BMI, X>(eng, 0, dc, scan4_dc.as_ptr(), std::ptr::null(), 16)?
                    } else {
                        0
                    }
                } else {
                    self.cavlc_residual::<X>(Nc::Near(12), dc, scan4_dc, std::ptr::null(), 16)?
                };
                self.luma_dc_nz = n != 0;
                if cbp & 15 != 0 {
                    let qmul = factors(pps.dequant4[0][qp].as_ptr());
                    for blk in 0..16 {
                        let idx = SCAN8[blk] as usize;
                        let out = coef.add((16 * blk) << X as usize);
                        let n = if CABAC {
                            let inc =
                                (self.nnz_cache[idx - 1] != 0) as usize + 2 * (self.nnz_cache[idx - 8] != 0) as usize;
                            if self.cabac_cbf::<BMI>(eng, 1, inc) {
                                self.cabac_residual::<BMI, X>(eng, 1, out, ac_scan.as_ptr(), qmul, 15)?
                            } else {
                                0
                            }
                        } else {
                            self.cavlc_residual::<X>(Nc::Near(idx), out, ac_scan, qmul, 15)?
                        };
                        self.nnz_cache[idx] = n as u8;
                    }
                }
            } else {
                let t8 = self.mb_type & MB_T8X8 != 0;
                for b8 in 0..4 {
                    if cbp & (1 << b8) == 0 {
                        continue;
                    }
                    if t8 {
                        let qmul = factors(pps.dequant8[if intra { 0 } else { 1 }][qp].as_ptr());
                        let out = coef.add((64 * b8) << X as usize);
                        let idx = SCAN8[4 * b8] as usize;
                        if CABAC {
                            if full {
                                // (Only there the flag is in the stream.)
                                let nc = &self.nnz_cache;
                                let inc = (nc[idx - 1] != 0) as usize + 2 * (nc[idx - 8] != 0) as usize;
                                if !self.cabac_cbf::<BMI>(eng, 5, inc) {
                                    continue;
                                }
                            }
                            let n = self.cabac_residual::<BMI, X>(eng, 5, out, scan8.as_ptr(), qmul, 64)?;
                            let n8 = n.min(255) as u8;
                            self.nnz_cache[idx] = n8;
                            self.nnz_cache[idx + 1] = n8;
                            self.nnz_cache[idx + 8] = n8;
                            self.nnz_cache[idx + 9] = n8;
                            self.nnz8[b8] = n8;
                        } else {
                            let mut total = 0;
                            for (i4, scan) in scan8_cavlc.iter().enumerate() {
                                let idx = SCAN8[4 * b8 + i4] as usize;
                                let n = self.cavlc_residual::<X>(Nc::Near(idx), out, scan, qmul, 16)?;
                                self.nnz_cache[idx] = n as u8;
                                total += n;
                            }
                            self.nnz8[b8] = total as u8;
                        }
                    } else {
                        let qmul = factors(pps.dequant4[if intra { 0 } else { 3 }][qp].as_ptr());
                        for i4 in 0..4 {
                            let blk = 4 * b8 + i4;
                            let idx = SCAN8[blk] as usize;
                            let out = coef.add((16 * blk) << X as usize);
                            let n = if CABAC {
                                let inc = (self.nnz_cache[idx - 1] != 0) as usize
                                    + 2 * (self.nnz_cache[idx - 8] != 0) as usize;
                                if self.cabac_cbf::<BMI>(eng, 2, inc) {
                                    self.cabac_residual::<BMI, X>(eng, 2, out, scan4.as_ptr(), qmul, 16)?
                                } else {
                                    0
                                }
                            } else {
                                self.cavlc_residual::<X>(Nc::Near(idx), out, scan4, qmul, 16)?
                            };
                            self.nnz_cache[idx] = n as u8;
                        }
                    }
                }
            }

            if full {
                self.residual_plane::<CABAC, BMI>(0, intra, eng, pps, ldc, tdc)?;
                return self.residual_plane::<CABAC, BMI>(1, intra, eng, pps, ldc, tdc);
            }
            if X && self.format.chroma == 2 {
                return self.residual_chroma422::<CABAC, BMI>(intra, eng, pps, ldc, tdc);
            }
            if cbp & 0x30 != 0 {
                for c in 0..2 {
                    let dc =
                        if X { self.chroma_dc32[c].as_mut_ptr() as *mut i16 } else { self.chroma_dc[c].as_mut_ptr() };
                    let n = if CABAC {
                        if self.cabac_cbf::<BMI>(eng, 3, ((ldc >> (1 + c)) & 1) + 2 * ((tdc >> (1 + c)) & 1)) {
                            self.cbp |= 0x200 << c;
                            self.cabac_residual::<BMI, X>(eng, 3, dc, IDENTITY4.as_ptr(), std::ptr::null(), 4)?
                        } else {
                            0
                        }
                    } else {
                        self.cavlc_residual::<X>(Nc::Dc420, dc, &IDENTITY4, std::ptr::null(), 4)?
                    };
                    self.chroma_dc_nz[c] = n != 0;
                }
                if cbp & 0x20 != 0 {
                    for c in 0..2 {
                        let qmul = factors(pps.dequant4[if intra { 1 } else { 4 } + c][self.qpc[c] as usize].as_ptr());
                        for k in 0..4 {
                            let blk = 16 + 4 * c + k;
                            let idx = NNZ_IDX[blk] as usize;
                            let out = coef.add((16 * blk) << X as usize);
                            let n = if CABAC {
                                let inc = (self.nnz_cache[idx - 1] != 0) as usize
                                    + 2 * (self.nnz_cache[idx - 8] != 0) as usize;
                                if self.cabac_cbf::<BMI>(eng, 4, inc) {
                                    self.cabac_residual::<BMI, X>(eng, 4, out, ac_scan.as_ptr(), qmul, 15)?
                                } else {
                                    0
                                }
                            } else {
                                self.cavlc_residual::<X>(Nc::Near(idx), out, ac_scan, qmul, 15)?
                            };
                            self.nnz_cache[idx] = n as u8;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// The residual of Cb (`c` 0) or Cr of 4:4:4 video, which is coded like that of luma
    /// (`ldc`, `tdc`: the DC flags of the neighbours).
    ///
    /// # Safety
    /// With `BMI` the CPU must have BMI2 and LZCNT.
    unsafe fn residual_plane<const CABAC: bool, const BMI: bool>(
        &mut self,
        c: usize,
        intra: bool,
        eng: &mut Cabac,
        pps: &crate::ps::Pps,
        ldc: usize,
        tdc: usize,
    ) -> R<()> {
        let (cbp, qp, cat) = (self.cbp, self.qpc[c] as usize, 6 + 4 * c);
        let raw = self.lossless::<true>();
        let factors = |t: *const i32| if raw { std::ptr::null() } else { t };
        let none = std::ptr::null();
        let inc = |s: &Ctx, idx: usize| {
            let nc = &s.nnzc_cache[c];
            (nc[idx - 1] != 0) as usize + 2 * (nc[idx - 8] != 0) as usize
        };
        // SAFETY: `coef` holds 48 blocks of 16, 16 for each plane, and the scans only have
        // positions inside a block.
        unsafe {
            let coef = (self.coef.0.as_mut_ptr() as *mut i32).add(256 * (1 + c));
            let i16_mb = self.mb_type & MB_I16 != 0;
            if i16_mb {
                let dc = self.plane_dc32[c].as_mut_ptr() as *mut i16;
                let n = if CABAC {
                    if self.cabac_cbf::<BMI>(eng, cat, ((ldc >> (1 + c)) & 1) + 2 * ((tdc >> (1 + c)) & 1)) {
                        self.cbp |= 0x200 << c;
                        self.cabac_residual::<BMI, true>(eng, cat, dc, self.scan4_dc.as_ptr(), none, 16)?
                    } else {
                        0
                    }
                } else {
                    self.cavlc_residual::<true>(Nc::NearC(c, 12), dc, self.scan4_dc, none, 16)?
                };
                self.chroma_dc_nz[c] = n != 0;
            }
            for b8 in 0..4 {
                if cbp & (1 << b8) == 0 {
                    continue;
                }
                if self.mb_type & MB_T8X8 != 0 {
                    let qmul = factors(pps.dequant8[2 + 2 * c + !intra as usize][qp].as_ptr());
                    let out = coef.add(64 * b8) as *mut i16;
                    let idx = SCAN8[4 * b8] as usize;
                    if CABAC {
                        if !self.cabac_cbf::<BMI>(eng, cat + 3, inc(self, idx)) {
                            continue;
                        }
                        let n = self.cabac_residual::<BMI, true>(eng, cat + 3, out, self.scan8.as_ptr(), qmul, 64)?;
                        let n8 = n.min(255) as u8;
                        for i in [0, 1, 8, 9] {
                            self.nnzc_cache[c][idx + i] = n8;
                        }
                        self.nnzc8[c][b8] = n8;
                    } else {
                        let mut total = 0;
                        for (i4, scan) in self.scan8_cavlc.iter().enumerate() {
                            let idx = SCAN8[4 * b8 + i4] as usize;
                            let n = self.cavlc_residual::<true>(Nc::NearC(c, idx), out, scan, qmul, 16)?;
                            self.nnzc_cache[c][idx] = n as u8;
                            total += n;
                        }
                        self.nnzc8[c][b8] = total as u8;
                    }
                    continue;
                }
                let qmul = factors(pps.dequant4[if intra { 1 } else { 4 } + c][qp].as_ptr());
                // (The DC levels of Intra16x16 blocks have been read.)
                let first = i16_mb as usize;
                let scan = &self.scan4[first..];
                for blk in 4 * b8..4 * b8 + 4 {
                    let idx = SCAN8[blk] as usize;
                    let out = coef.add(16 * blk) as *mut i16;
                    let n = if CABAC {
                        let cat = cat + 2 - first;
                        if self.cabac_cbf::<BMI>(eng, cat, inc(self, idx)) {
                            self.cabac_residual::<BMI, true>(eng, cat, out, scan.as_ptr(), qmul, 16 - first)?
                        } else {
                            0
                        }
                    } else {
                        self.cavlc_residual::<true>(Nc::NearC(c, idx), out, scan, qmul, 16 - first)?
                    };
                    self.nnzc_cache[c][idx] = n as u8;
                }
            }
        }
        Ok(())
    }

    /// The chroma part of [`Ctx::residual_parse`] for 4:2:2 (`ldc`, `tdc`: the DC flags of
    /// the neighbours).
    ///
    /// # Safety
    /// With `BMI` the CPU must have BMI2 and LZCNT.
    unsafe fn residual_chroma422<const CABAC: bool, const BMI: bool>(
        &mut self,
        intra: bool,
        eng: &mut Cabac,
        pps: &crate::ps::Pps,
        ldc: usize,
        tdc: usize,
    ) -> R<()> {
        let cbp = self.cbp;
        if cbp & 0x30 == 0 {
            return Ok(());
        }
        let none = std::ptr::null();
        let raw = self.lossless::<true>();
        let factors = |t: *const i32| if raw { none } else { t };
        let scan = &self.scan4[1..];
        // SAFETY: the DC arrays hold eight coefficients and `coef` 48 blocks of 16; the
        // scans only have positions inside a block.
        unsafe {
            for c in 0..2 {
                let dc = self.chroma_dc32[c].as_mut_ptr() as *mut i16;
                let n = if CABAC {
                    if self.cabac_cbf::<BMI>(eng, 3, ((ldc >> (1 + c)) & 1) + 2 * ((tdc >> (1 + c)) & 1)) {
                        self.cbp |= 0x200 << c;
                        self.cabac_residual::<BMI, true>(eng, 3, dc, CHROMA422_DC_SCAN.as_ptr(), none, 8)?
                    } else {
                        0
                    }
                } else {
                    self.cavlc_residual::<true>(Nc::Dc422, dc, &CHROMA422_DC_SCAN, none, 8)?
                };
                self.chroma_dc_nz[c] = n != 0;
            }
            if cbp & 0x20 == 0 {
                return Ok(());
            }
            for c in 0..2 {
                let qmul = factors(pps.dequant4[if intra { 1 } else { 4 } + c][self.qpc[c] as usize].as_ptr());
                for k in 0..8 {
                    let idx = 12 + (k & 1) + 8 * (k >> 1);
                    let out = (self.coef.0.as_mut_ptr() as *mut i32).add(16 * (16 + 8 * c + k)) as *mut i16;
                    let n = if CABAC {
                        let nc = &self.nnzc_cache[c];
                        let inc = (nc[idx - 1] != 0) as usize + 2 * (nc[idx - 8] != 0) as usize;
                        if self.cabac_cbf::<BMI>(eng, 4, inc) {
                            self.cabac_residual::<BMI, true>(eng, 4, out, scan.as_ptr(), qmul, 15)?
                        } else {
                            0
                        }
                    } else {
                        self.cavlc_residual::<true>(Nc::NearC(c, idx), out, scan, qmul, 15)?
                    };
                    self.nnzc_cache[c][idx] = n as u8;
                }
            }
        }
        Ok(())
    }
}
