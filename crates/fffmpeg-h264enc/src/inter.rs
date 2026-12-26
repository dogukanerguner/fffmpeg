//! Inter macroblocks: motion vector prediction, motion compensation, mode decision
//! for P and B pictures, and residual coding with coefficient decimation.
use crate::bits::ue_len;
use crate::cabac::CabacCost;
use crate::frame::{mc_luma, ref_ptr, Recon};
use crate::mbenc::*;
use crate::me::{mv_limits, MeBlock};
use crate::pixel;
use crate::state::*;
use crate::syntax::{part_geom, write_mb_cabac, CabacMbState};
use crate::transform::*;
use fffmpeg_h264::tables::{ZIGZAG4, ZIGZAG8};

type Mv = [i16; 2];

/// The motion of one macroblock candidate.
#[derive(Clone, Copy, Default)]
pub(crate) struct Motion {
    pub part: u8,
    pub pred: [u8; 4],
    pub refi: [[i8; 4]; 2],
    pub mv: [[Mv; 4]; 2],
    pub mvp: [[Mv; 4]; 2],
    pub cost: u32,
}

#[inline(always)]
fn median(a: i16, b: i16, c: i16) -> i16 {
    a.max(b).min(a.min(b).max(c))
}

#[inline(always)]
fn ref_bits(r: usize, nref: usize) -> u32 {
    match nref {
        0 | 1 => 0,
        2 => 1,
        _ => ue_len(r as u32),
    }
}

impl<'a> MbEnc<'a> {
    /// Reference index and motion vector of the neighbours A (left), B (above) and C
    /// (above right, or above left when that is unavailable) of the partition whose
    /// top-left 4x4 block is (`x4`, `y4`) within the macroblock and which is `w4`
    /// blocks wide. Unavailable neighbours have reference -2.
    #[inline(always)]
    fn neighbours(&self, list: usize, x4: usize, y4: usize, w4: usize) -> ([i8; 3], [Mv; 3]) {
        let st = self.f.st;
        let g = st.g;
        // Bordered position (row / column 0 are the border).
        let (col, row) = (self.mbx * 4 + x4 + 1, self.mby * 4 + y4 + 1);
        let rd = |c: usize, r: usize| {
            (st.refi[list].get(r.div_ceil(2) * g.s8 + c.div_ceil(2)), st.mv[list].get(r * g.s4 + c))
        };
        let a = rd(col - 1, row);
        let b = rd(col, row - 1);
        // Above right: in another macroblock row everything that exists is coded;
        // inside this macroblock only blocks earlier in coding order are.
        let mut c = if y4 == 0 || x4 + w4 < 4 { rd(col + w4, row - 1) } else { (-2, [0; 2]) };
        if c.0 == -2 {
            c = rd(col - 1, row - 1);
        }
        ([a.0, b.0, c.0], [a.1, b.1, c.1])
    }

    /// Median motion vector prediction (clause 8.4.1.3.1).
    #[inline(always)]
    fn mvp_median(&self, refs: [i8; 3], mvs: [Mv; 3], r: i8) -> Mv {
        if refs[1] == -2 && refs[2] == -2 && refs[0] != -2 {
            return mvs[0];
        }
        let m = [refs[0] == r, refs[1] == r, refs[2] == r];
        match (m[0], m[1], m[2]) {
            (true, false, false) => mvs[0],
            (false, true, false) => mvs[1],
            (false, false, true) => mvs[2],
            _ => [median(mvs[0][0], mvs[1][0], mvs[2][0]), median(mvs[0][1], mvs[1][1], mvs[2][1])],
        }
    }

    /// Motion vector predictor of partition `i` of shape `part` for reference `r`.
    /// The motion of earlier partitions must already be in the neighbour arrays.
    pub(crate) fn part_mvp(&self, list: usize, part: u8, i: usize, r: i8) -> Mv {
        let (x4, y4, w4, _) = part_geom(part, i);
        let (refs, mvs) = self.neighbours(list, x4, y4, w4);
        match (part, i) {
            (PART_16X8, 0) if refs[1] == r => mvs[1],
            (PART_16X8, 1) if refs[0] == r => mvs[0],
            (PART_8X16, 0) if refs[0] == r => mvs[0],
            (PART_8X16, 1) if refs[2] == r => mvs[2],
            _ => self.mvp_median(refs, mvs, r),
        }
    }

    /// The motion vector of P_Skip.
    fn pskip_mv(&self) -> Mv {
        let (refs, mvs) = self.neighbours(0, 0, 0, 4);
        if refs[0] == -2 || refs[1] == -2 || (refs[0] == 0 && mvs[0] == [0; 2]) || (refs[1] == 0 && mvs[1] == [0; 2]) {
            return [0; 2];
        }
        self.mvp_median(refs, mvs, 0)
    }

    /// Write the motion of a block (`x4`, `y4`, `w4`x`h4` in 4x4 units) into the neighbour arrays.
    #[inline(always)]
    pub(crate) fn set_motion(&self, list: usize, x4: usize, y4: usize, w4: usize, h4: usize, r: i8, mv: Mv) {
        let st = self.f.st;
        let g = st.g;
        for y in y4..y4 + h4 {
            let idx = g.b4(self.mbx * 4 + x4, self.mby * 4 + y);
            if w4 == 4 {
                st.mv[list].set_run::<4>(idx, mv);
            } else {
                st.mv[list].set_run::<2>(idx, mv);
            }
        }
        for y in y4 / 2..(y4 + h4) / 2 {
            let idx = g.b8(self.mbx * 2 + x4 / 2, self.mby * 2 + y);
            for x in 0..w4 / 2 {
                st.refi[list].set(idx + x, r);
            }
        }
    }

    /// Write all of a candidate's motion into the neighbour arrays.
    pub(crate) fn set_motion_all(&self, m: &Motion) {
        let np = match m.part {
            PART_16X16 => 1,
            PART_8X8 => 4,
            _ => 2,
        };
        for i in 0..np {
            let (x4, y4, w4, h4) = part_geom(m.part, i);
            for list in 0..2 {
                let used = m.pred[i] == PRED_BI || m.pred[i] as usize == list;
                if used {
                    self.set_motion(list, x4, y4, w4, h4, m.refi[list][i], m.mv[list][i]);
                } else {
                    self.set_motion(list, x4, y4, w4, h4, -1, [0; 2]);
                }
            }
        }
    }

    /// Motion compensated prediction of one block into the reconstruction planes
    /// (luma and both chroma planes). `x`, `y`, `w`, `h` in luma samples within the
    /// macroblock; `r1` adds a second reference for bi-prediction.
    pub(crate) fn mc_block(
        &mut self,
        x: usize,
        y: usize,
        w: usize,
        h: usize,
        r0: (&Recon, Mv),
        r1: Option<(&Recon, Mv)>,
    ) {
        let f = self.f;
        let (px, py) = ((self.mbx * 16 + x) as i32, (self.mby * 16 + y) as i32);
        // SAFETY: the block is inside the macroblock; reference positions respect the
        // motion vector limits, so they are inside the padded planes; `tmp` holds two
        // 16x16 blocks.
        unsafe {
            let dst = self.rec[0].add(y * self.rs + x);
            let (mv, r) = (r0.1, r0.0);
            match r1 {
                None => mc_luma(r, px * 4 + mv[0] as i32, py * 4 + mv[1] as i32, w, h, dst, self.rs),
                Some((rb, mvb)) => {
                    // Straight from the planes where the positions are full or half
                    // sample ones.
                    let t = self.tmp.0.as_mut_ptr();
                    let (a, sa) = ref_ptr(r, px * 4 + mv[0] as i32, py * 4 + mv[1] as i32, w, h, t);
                    let (b, sb) = ref_ptr(rb, px * 4 + mvb[0] as i32, py * 4 + mvb[1] as i32, w, h, t.add(256));
                    pixel::avg2(dst, self.rs, a, sa, b, sb, w, h);
                }
            }
            // Chroma: eighth-sample bilinear interpolation.
            let (cx, cy, cw, ch) = ((px / 2) as isize, (py / 2) as isize, w / 2, h / 2);
            let wi = match cw {
                8 => 0,
                4 => 1,
                _ => 2,
            };
            let cs = self.rsc as isize;
            for pl in 0..2 {
                let dst = self.rec[1 + pl].add(y / 2 * self.rsc + x / 2);
                let src =
                    (if pl == 0 { &r.u } else { &r.v }).at(cx + (mv[0] >> 3) as isize, cy + (mv[1] >> 3) as isize);
                (f.dsp.put_chroma[wi])(dst, src, cs, ch as i32, (mv[0] & 7) as i32, (mv[1] & 7) as i32);
                if let Some((rb, mvb)) = r1 {
                    let src = (if pl == 0 { &rb.u } else { &rb.v })
                        .at(cx + (mvb[0] >> 3) as isize, cy + (mvb[1] >> 3) as isize);
                    (f.dsp.avg_chroma[wi])(dst, src, cs, ch as i32, (mvb[0] & 7) as i32, (mvb[1] & 7) as i32);
                }
            }
        }
    }

    /// Motion compensate a whole candidate into the reconstruction planes.
    pub(crate) fn mc_motion(&mut self, m: &Motion) {
        let f = self.f;
        let np = match m.part {
            PART_16X16 => 1,
            PART_8X8 => 4,
            _ => 2,
        };
        for i in 0..np {
            let (x4, y4, w4, h4) = part_geom(m.part, i);
            let get = |l: usize| (f.refs[l][m.refi[l][i] as usize], m.mv[l][i]);
            match m.pred[i] {
                PRED_L0 => self.mc_block(x4 * 4, y4 * 4, w4 * 4, h4 * 4, get(0), None),
                PRED_L1 => self.mc_block(x4 * 4, y4 * 4, w4 * 4, h4 * 4, get(1), None),
                _ => self.mc_block(x4 * 4, y4 * 4, w4 * 4, h4 * 4, get(0), Some(get(1))),
            }
        }
    }

    /// Transform and quantise the luma residual of an inter macroblock (prediction in
    /// the reconstruction plane), drop blocks that are not worth their bits, and
    /// (unless `dry`) reconstruct. Returns the luma coded block pattern.
    pub(crate) fn enc_luma_inter(&mut self, md: &mut MbData, t8: bool, dry: bool) -> u8 {
        let f = self.f;
        let st = f.st;
        let q = qparams(self.qp, false);
        let mut cbp = 0u8;
        let mut nzmask = 0u16;
        let mut total = 0u32;
        let mut score8 = [0u32; 4];
        let (zs4, zs8) = (f.qt.zsad4[self.qp as usize], f.qt.zsad8[self.qp as usize]);
        // For the skip test it is enough that they very likely do.
        let zq = if dry { zs4 * 3 } else { zs4 };
        // SAD of the four 8x8 quadrants: small ones are known to quantise to nothing.
        let mut sad8 = [0u32; 4];
        for (b, s) in sad8.iter_mut().enumerate() {
            let (x, y) = (b & 1, b >> 1);
            // SAFETY: the 8x8 block is inside both planes.
            *s = unsafe {
                pixel::sad(
                    self.src[0].add(y * 8 * self.ss + x * 8),
                    self.ss,
                    self.rec[0].add(y * 8 * self.rs + x * 8),
                    self.rs,
                    8,
                    8,
                )
            };
        }
        if t8 {
            for b in 0..4 {
                let (x, y) = (b & 1, b >> 1);
                if sad8[b] <= zs8 {
                    md.luma[64 * b..64 * b + 64].fill(0);
                    continue;
                }
                let mut c = Al([0i16; 64]);
                // SAFETY: the 8x8 block is inside both planes.
                unsafe {
                    pixel::diff::<8>(
                        self.src[0].add(y * 8 * self.ss + x * 8),
                        self.ss,
                        self.rec[0].add(y * 8 * self.rs + x * 8),
                        self.rs,
                        c.0.as_mut_ptr(),
                    );
                }
                fdct8(&mut c.0);
                let nz = if dry {
                    quant(&mut c.0, &f.qt.mf8[q.m], q.bias << 1, q.shift + 1)
                } else {
                    self.quant8(&mut c.0, &q)
                };
                let lv = &mut md.luma[64 * b..64 * b + 64];
                if nz == 0 {
                    lv.fill(0);
                    continue;
                }
                for k in 0..64 {
                    lv[k] = c.0[ZIGZAG8[k] as usize];
                }
                score8[b] = decimate_score(lv, &DECIMATE8);
                if score8[b] < 4 {
                    lv.fill(0);
                    score8[b] = 0;
                } else {
                    cbp |= 1 << b;
                    total += score8[b];
                }
            }
        } else {
            for b in 0..4 {
                let mut score = 0;
                let mut any = false;
                if sad8[b] <= zq {
                    md.luma[64 * b..64 * b + 64].fill(0);
                    continue;
                }
                for k in 0..4 {
                    let z = 4 * b + k;
                    let (x, y) = (2 * (b & 1) + (k & 1), 2 * (b >> 1) + (k >> 1));
                    // SAFETY: the 4x4 block is inside both planes.
                    let s4 = unsafe {
                        pixel::sad(
                            self.src[0].add(y * 4 * self.ss + x * 4),
                            self.ss,
                            self.rec[0].add(y * 4 * self.rs + x * 4),
                            self.rs,
                            4,
                            4,
                        )
                    };
                    if s4 <= zs4 {
                        md.luma[16 * z..16 * z + 16].fill(0);
                        continue;
                    }
                    let mut c = Al([0i16; 16]);
                    // SAFETY: the 4x4 block is inside both planes.
                    unsafe {
                        pixel::sub_dct4(
                            self.src[0].add(y * 4 * self.ss + x * 4),
                            self.ss,
                            self.rec[0].add(y * 4 * self.rs + x * 4),
                            self.rs,
                            c.0.as_mut_ptr(),
                        );
                    }
                    let nz = if dry {
                        pixel::quant16(&mut c.0, &f.qt.mf4[q.m], q.bias, q.shift)
                    } else {
                        self.quant4(&mut c.0, &q, 0, 2)
                    };
                    let lv = &mut md.luma[16 * z..16 * z + 16];
                    if nz == 0 {
                        lv.fill(0);
                        continue;
                    }
                    any = true;
                    for i in 0..16 {
                        lv[i] = c.0[ZIGZAG4[i] as usize];
                    }
                    score += decimate_score(lv, &DECIMATE4);
                }
                if any {
                    if score < 4 {
                        md.luma[64 * b..64 * b + 64].fill(0);
                    } else {
                        cbp |= 1 << b;
                        total += score;
                    }
                }
            }
        }
        if cbp != 0 && total < 6 {
            md.luma.fill(0);
            cbp = 0;
        }
        if dry {
            return cbp;
        }
        // ---- reconstruction and neighbour state
        for b in 0..4 {
            let (bx, by) = (b & 1, b >> 1);
            if t8 {
                let lv = &md.luma[64 * b..64 * b + 64];
                let nz = if cbp & (1 << b) != 0 { lv.iter().filter(|&&l| l != 0).count() as u32 } else { 0 };
                self.set_nnz8(b, lv, nz);
                if nz != 0 {
                    nzmask |= 0x33 << (bx * 2 + by * 8);
                    let mut c = Al([0i16; 64]);
                    for k in 0..64 {
                        c.0[ZIGZAG8[k] as usize] = lv[k];
                    }
                    dequant8(&mut c.0, &f.qt.v8[q.m], q.div6);
                    // SAFETY: the 8x8 block is inside the plane.
                    unsafe {
                        (f.dsp.idct8_add)(
                            self.rec[0].add(by * 8 * self.rs + bx * 8),
                            self.rs as isize,
                            c.0.as_mut_ptr(),
                        )
                    };
                }
            } else {
                for k in 0..4 {
                    let z = 4 * b + k;
                    let (x, y) = (2 * bx + (k & 1), 2 * by + (k >> 1));
                    let lv = &md.luma[16 * z..16 * z + 16];
                    let nz = if cbp & (1 << b) != 0 { lv.iter().filter(|&&l| l != 0).count() as u32 } else { 0 };
                    st.nnz.set(st.g.b4(self.mbx * 4 + x, self.mby * 4 + y), nz as u8);
                    if nz != 0 {
                        nzmask |= 1 << (y * 4 + x);
                        let mut c = Al([0i16; 16]);
                        for i in 0..16 {
                            c.0[ZIGZAG4[i] as usize] = lv[i];
                        }
                        dequant4(&mut c.0, &f.qt.v4[q.m], q.div6, false);
                        // SAFETY: the 4x4 block is inside the plane.
                        unsafe {
                            (f.dsp.idct4_add)(
                                self.rec[0].add(y * 4 * self.rs + x * 4),
                                self.rs as isize,
                                c.0.as_mut_ptr(),
                            )
                        };
                    }
                }
            }
        }
        st.nzmask.set(st.g.mb(self.mbx, self.mby), nzmask);
        cbp
    }

    /// Choose between the 4x4 and the 8x8 transform for the inter prediction that is
    /// in the reconstruction plane.
    fn choose_t8(&self) -> bool {
        if !self.f.p.t8x8 {
            return false;
        }
        // SAFETY: the macroblock is inside both planes.
        unsafe {
            let a = pixel::satd(self.src[0], self.ss, self.rec[0], self.rs, 16, 16);
            let b = pixel::sa8d(self.src[0], self.ss, self.rec[0], self.rs, 16, 16);
            b < a
        }
    }

    /// Write the neighbour arrays of an inter macroblock (motion is already there).
    pub(crate) fn finish_inter(&mut self, md: &mut MbData, m: &Motion) {
        let st = self.f.st;
        let g = st.g;
        let mbi = g.mb(self.mbx, self.mby);
        st.class.set(mbi, md.class);
        st.cbp.set(mbi, md.cbp);
        st.qp.set(mbi, md.qp);
        st.chroma_mode.set(mbi, 0);
        st.t8x8.set(mbi, md.t8x8 as u8);
        st.uni.set(mbi, (m.part == PART_16X16) as u8);
        if md.class == SKIP {
            st.dcf.set(mbi, 0);
            st.nzmask.set(mbi, 0);
            md.cbp = 0;
        } else {
            st.dcf.set(mbi, st.dcf.get(mbi) & !1);
        }
        let direct = (self.f.slice_type == SLICE_B && (md.class == SKIP || md.class == DIRECT)) as u8;
        let skip = md.class == SKIP;
        for y in 0..4 {
            let idx = g.b4(self.mbx * 4, self.mby * 4 + y);
            st.i4mode.set_run::<4>(idx, 2);
            st.mvd[0].set_run::<4>(idx, [0; 2]);
            st.mvd[1].set_run::<4>(idx, [0; 2]);
            if skip {
                st.nnz.set_run::<4>(idx, 0);
            }
        }
        for y in 0..2 {
            let idx = g.b8(self.mbx * 2, self.mby * 2 + y);
            st.direct8.set_run::<2>(idx, direct);
            if skip {
                st.nnzc[0].set_run::<2>(idx, 0);
                st.nnzc[1].set_run::<2>(idx, 0);
            }
        }
        md.part = m.part;
        md.pred = m.pred;
        md.ref_idx = m.refi;
        if md.class == INTER {
            let np = match m.part {
                PART_16X16 => 1,
                PART_8X8 => 4,
                _ => 2,
            };
            for i in 0..np {
                let (x4, y4, w4, h4) = part_geom(m.part, i);
                for list in 0..2 {
                    if m.pred[i] == PRED_DIRECT || !(m.pred[i] == PRED_BI || m.pred[i] as usize == list) {
                        md.mvd[list][i] = [0; 2];
                        continue;
                    }
                    let d = [m.mv[list][i][0] - m.mvp[list][i][0], m.mv[list][i][1] - m.mvp[list][i][1]];
                    md.mvd[list][i] = d;
                    let a = [d[0].unsigned_abs().min(66) as u8, d[1].unsigned_abs().min(66) as u8];
                    for y in y4..y4 + h4 {
                        let idx = g.b4(self.mbx * 4 + x4, self.mby * 4 + y);
                        for x in 0..w4 {
                            st.mvd[list].set(idx + x, a);
                        }
                    }
                }
            }
        }
    }

    /// Residual coding of an inter candidate whose prediction is in the
    /// reconstruction planes. Sets `cbp` and `t8x8` in `md`.
    pub(crate) fn enc_inter_residual(&mut self, md: &mut MbData) {
        let t8 = self.choose_t8();
        let cl = self.enc_luma_inter(md, t8, false);
        let cc = self.enc_chroma(md, false);
        md.cbp = cl | (cc << 4);
        md.t8x8 = t8 && cl != 0;
    }

    /// The look-ahead's vector for this macroblock (quarter samples), scaled to
    /// reference `r` of `list` by display distance.
    fn hint_mv(&self, list: usize, r: usize) -> Mv {
        let f = self.f;
        let Some(h) = f.hint[list] else { return [0; 2] };
        let mv = h[self.mby * f.st.g.mb_w + self.mbx];
        let k = 4 * f.hint_scale[list];
        let (x, y) = (mv[0] as i32 * k, mv[1] as i32 * k);
        if r == 0 {
            return [x.clamp(-8000, 8000) as i16, y.clamp(-8000, 8000) as i16];
        }
        let d0 = (f.rec.display - f.refs[list][0].display) as i32;
        let d = (f.rec.display - f.refs[list][r].display) as i32;
        if d0 == 0 {
            return [0; 2];
        }
        [(x * d / d0).clamp(-8000, 8000) as i16, (y * d / d0).clamp(-8000, 8000) as i16]
    }

    /// The vector the co-located macroblock of the newest reference used, scaled to
    /// reference `r` of `list` by display distance.
    fn col_mv(&self, list: usize, r: usize) -> Mv {
        let f = self.f;
        let c = f.refs[list][0];
        let g = f.st.g;
        let cref = c.col.ref_idx[(self.mby * 2) * g.mb_w * 2 + self.mbx * 2];
        if cref < 0 || c.col.dist == 0 {
            return [0; 2];
        }
        let mv = c.col.mv[(self.mby * 4 + 1) * g.mb_w * 4 + self.mbx * 4 + 1];
        let d = (f.rec.display - f.refs[list][r].display) as i32;
        let d0 = c.col.dist as i32 * (cref as i32 + 1);
        [(mv[0] as i32 * d / d0).clamp(-8000, 8000) as i16, (mv[1] as i32 * d / d0).clamp(-8000, 8000) as i16]
    }

    /// Search one partition in one reference picture of `list`.
    fn search_part(&mut self, list: usize, part: u8, i: usize, r: usize, mvp: Mv, cands: &[Mv]) -> (Mv, u32) {
        let f = self.f;
        let p = f.p;
        let (x4, y4, w4, h4) = part_geom(part, i);
        let (x, y) = ((self.mbx * 16 + x4 * 4) as i32, (self.mby * 16 + y4 * 4) as i32);
        let (lo, hi) = mv_limits(x, y, w4 * 4, h4 * 4, p.mb_w * 16, p.mb_h * 16, p.mv_range_v());
        let me = MeBlock {
            // SAFETY: the partition is inside the source macroblock.
            src: unsafe { self.src[0].add(y4 * 4 * self.ss + x4 * 4) },
            ss: self.ss,
            r: f.refs[list][r],
            x,
            y,
            w: w4 * 4,
            h: h4 * 4,
            mvp,
            lambda: self.lambda,
            lo,
            hi,
        };
        me.search(p.me, p.me_range, cands, p.subme, self.tmp.0.as_mut_ptr())
    }

    pub(crate) fn encode_p(&mut self, md: &mut MbData) {
        let f = self.f;
        let p = f.p;
        let st = f.st;
        let g = st.g;
        let lambda = self.lambda;
        let nref = f.refs[0].len();
        let pskip = self.pskip_mv();
        let (plo, phi) =
            mv_limits((self.mbx * 16) as i32, (self.mby * 16) as i32, 16, 16, p.mb_w * 16, p.mb_h * 16, p.mv_range_v());
        let pskip_ok = (0..2).all(|k| (pskip[k] as i32) >= plo[k] && (pskip[k] as i32) <= phi[k]);
        let skip_motion = Motion {
            part: PART_16X16,
            pred: [PRED_L0; 4],
            refi: [[0; 4], [-1; 4]],
            mv: [[pskip; 4], [[0; 2]; 4]],
            mvp: [[pskip; 4], [[0; 2]; 4]],
            cost: 0,
        };

        // ---- early skip: the prediction at the skip vector leaves no residual
        if p.fast_pskip && pskip_ok {
            self.mc_block(0, 0, 16, 16, (f.refs[0][0], pskip), None);
            if self.enc_luma_inter(md, false, true) == 0 && self.chroma_is_zero() {
                self.set_motion_all(&skip_motion);
                md.class = SKIP;
                md.t8x8 = false;
                self.finish_inter(md, &skip_motion);
                self.n_skip += 1;
                return;
            }
        }

        // ---- 16x16
        let idx = g.b4(self.mbx * 4, self.mby * 4);
        let mut best = Motion { cost: u32::MAX, ..skip_motion };
        for r in 0..nref {
            let mvp = self.part_mvp(0, PART_16X16, 0, r as i8);
            let cands = [
                [0, 0],
                st.mv[0].get(idx - 1),
                st.mv[0].get(idx - g.s4),
                st.mv[0].get(idx - g.s4 + 4),
                if r == 0 { pskip } else { mvp },
                self.hint_mv(0, r),
                self.col_mv(0, r),
                st.mv[0].get(idx - g.s4 - 1),
            ];
            let (mv, c) = self.search_part(0, PART_16X16, 0, r, mvp, &cands);
            let cost = c + lambda * (1 + ref_bits(r, nref));
            if cost < best.cost {
                best.cost = cost;
                best.refi[0] = [r as i8; 4];
                best.mv[0] = [mv; 4];
                best.mvp[0] = [mvp; 4];
            }
        }
        // ---- smaller partitions, with the reference of the 16x16 winner
        if p.p8x8 {
            let r = best.refi[0][0];
            let rb = ref_bits(r as usize, nref);
            let mv16 = best.mv[0][0];
            let mut m8 = Motion { part: PART_8X8, cost: lambda * (5 + 4), ..best };
            for i in 0..4 {
                let (x4, y4, w4, h4) = part_geom(PART_8X8, i);
                let mvp = self.part_mvp(0, PART_8X8, i, r);
                let (mv, c) = self.search_part(0, PART_8X8, i, r as usize, mvp, &[mv16]);
                m8.mv[0][i] = mv;
                m8.mvp[0][i] = mvp;
                m8.cost += c + lambda * rb;
                self.set_motion(0, x4, y4, w4, h4, r, mv);
            }
            let mv8 = m8.mv[0];
            if m8.cost < best.cost {
                best = m8;
            }
            // Rectangles are only worth trying when splitting helped at all.
            if m8.cost < best.cost + best.cost / 8 {
                for part in [PART_16X8, PART_8X16] {
                    let mut m = Motion { part, cost: lambda * 3, ..best };
                    for i in 0..2 {
                        let (x4, y4, w4, h4) = part_geom(part, i);
                        let mvp = self.part_mvp(0, part, i, r);
                        let cands = if part == PART_16X8 {
                            [mv8[2 * i], mv8[2 * i + 1], mv16]
                        } else {
                            [mv8[i], mv8[i + 2], mv16]
                        };
                        let (mv, c) = self.search_part(0, part, i, r as usize, mvp, &cands);
                        m.mv[0][i] = mv;
                        m.mvp[0][i] = mvp;
                        m.cost += c + lambda * rb;
                        self.set_motion(0, x4, y4, w4, h4, r, mv);
                    }
                    if m.cost < best.cost {
                        best = m;
                    }
                }
            }
        }
        if self.rd {
            self.cost_sum += best.cost as u64;
            self.decide_rd(md, &best, INTER, pskip_ok.then_some(&skip_motion), pskip);
            return;
        }
        // ---- intra
        let (_, c16) = self.i16_decide();
        if c16 < best.cost + best.cost / 4 {
            if let Some(c) = self.encode_intra(md, best.cost) {
                self.cost_sum += c as u64;
                self.n_intra += 1;
                return;
            }
        }
        // ---- encode the inter winner
        self.cost_sum += best.cost as u64;
        self.enc_inter(md, &best, INTER, pskip);
        if md.class == SKIP {
            self.n_skip += 1;
        }
    }

    /// Code the macroblock as skipped with motion `m`.
    fn enc_skip(&mut self, md: &mut MbData, m: &Motion) {
        self.set_motion_all(m);
        self.mc_motion(m);
        md.class = SKIP;
        md.t8x8 = false;
        md.cbp = 0;
        self.finish_inter(md, m);
    }

    /// Code the macroblock with motion `m` and its residual. `class` is `INTER` or
    /// `DIRECT`; a macroblock that ends up without residual and with the predicted
    /// motion (`pskip` in P pictures) becomes a skip.
    fn enc_inter(&mut self, md: &mut MbData, m: &Motion, class: u8, pskip: Mv) {
        self.set_motion_all(m);
        self.mc_motion(m);
        self.enc_inter_residual(md);
        md.class = class;
        if md.cbp == 0 {
            let skip = if self.f.slice_type == SLICE_B {
                class == DIRECT
            } else {
                m.part == PART_16X16 && m.refi[0][0] == 0 && m.mv[0][0] == pskip
            };
            if skip {
                md.class = SKIP;
            }
        }
        self.finish_inter(md, m);
    }

    /// Rate-distortion cost of the macroblock as it is coded now: squared error plus
    /// lambda times the bits of its syntax elements (estimated with the context
    /// states the picture started with).
    fn rd_cost(&mut self, md: &MbData) -> u64 {
        let f = self.f;
        // SAFETY: the macroblock is inside all planes.
        let d = unsafe {
            pixel::ssd(self.src[0], self.ss, self.rec[0], self.rs, 16, 16)
                + pixel::ssd(self.src[1], self.ssc, self.rec[1], self.rsc, 8, 8)
                + pixel::ssd(self.src[2], self.ssc, self.rec[2], self.rsc, 8, 8)
        };
        let mut c = CabacCost::new(f.ctx);
        let mut cs = CabacMbState::default();
        write_mb_cabac(&mut c, f.st, md, self.mbx, self.mby, &f.env, 0, &mut cs);
        ((d as u64) << 8) + ((self.lambda2 as u64 * c.bits as u64) >> 4)
    }

    /// Choose between skip, intra and the best inter candidate by rate-distortion
    /// cost, and leave the macroblock coded as the winner.
    fn decide_rd(&mut self, md: &mut MbData, best: &Motion, class: u8, skip: Option<&Motion>, pskip: Mv) {
        let mut win = (u64::MAX, 2u8);
        if let Some(sm) = skip {
            self.enc_skip(md, sm);
            win = (self.rd_cost(md), 0);
        }
        let limit = best.cost.saturating_add(best.cost / 2);
        let (_, c16) = self.i16_decide();
        if c16 < limit && self.encode_intra(md, limit).is_some() {
            let j = self.rd_cost(md);
            if j < win.0 {
                win = (j, 1);
            }
        }
        self.enc_inter(md, best, class, pskip);
        if self.rd_cost(md) > win.0 {
            if win.1 == 0 {
                self.enc_skip(md, skip.unwrap());
            } else {
                self.i16_decide();
                let _ = self.encode_intra(md, limit);
            }
        }
        if md.class == SKIP {
            self.n_skip += 1;
        } else if is_intra(md.class) {
            self.n_intra += 1;
        }
    }

    /// Would the chroma residual of the prediction in the reconstruction planes
    /// quantise to nothing?
    fn chroma_is_zero(&mut self) -> bool {
        let f = self.f;
        let q = qparams(self.qpc(), false);
        let mf = &f.qt.mf4[q.m];
        let zs4 = f.qt.zsad4[self.qpc() as usize];
        for pl in 0..2 {
            // SAFETY: the 8x8 chroma block is inside both planes.
            let s8 = unsafe { pixel::sad(self.src[1 + pl], self.ssc, self.rec[1 + pl], self.rsc, 8, 8) };
            // Every DC value is at most the SAD; AC coefficients of blocks within twice
            // `zsad4` hardly ever survive.
            if s8 <= zs4 * 2 && (s8 as u64 * mf[0] as u64 + 2 * q.bias as u64) < (1u64 << (q.shift + 1)) {
                continue;
            }
            let mut dc = [0i32; 4];
            let mut score = 0;
            for b in 0..4 {
                let (x, y) = (b & 1, b >> 1);
                let mut c = Al([0i16; 16]);
                // SAFETY: the 4x4 chroma block is inside both planes.
                unsafe {
                    pixel::sub_dct4(
                        self.src[1 + pl].add(y * 4 * self.ssc + x * 4),
                        self.ssc,
                        self.rec[1 + pl].add(y * 4 * self.rsc + x * 4),
                        self.rsc,
                        c.0.as_mut_ptr(),
                    );
                }
                dc[b] = c.0[0] as i32;
                c.0[0] = 0;
                if pixel::quant16(&mut c.0, mf, q.bias, q.shift) != 0 {
                    let mut lv = [0i16; 15];
                    for k in 1..16 {
                        lv[k - 1] = c.0[ZIGZAG4[k] as usize];
                    }
                    score += decimate_score(&lv, &DECIMATE4);
                }
            }
            if score >= 7 {
                return false;
            }
            let h = hadamard2(dc);
            if h.iter().any(|&v| quant_dc(v, mf[0] as u32, q.bias, q.shift) != 0) {
                return false;
            }
        }
        true
    }

    /// Spatial direct prediction of the macroblock (clause 8.4.1.2.2): one pair of
    /// reference indices and a motion vector pair per 8x8 block.
    fn direct_motion(&self) -> Motion {
        let f = self.f;
        let g = f.st.g;
        let n = [self.neighbours(0, 0, 0, 4), self.neighbours(1, 0, 0, 4)];
        let minpos = |a: i8, b: i8| if a >= 0 && b >= 0 { a.min(b) } else { a.max(b) };
        let mut r = [0i8; 2];
        let mut mvp = [[0i16; 2]; 2];
        for l in 0..2 {
            let refs = n[l].0;
            r[l] = minpos(refs[0], minpos(refs[1], refs[2]));
        }
        if r[0] < 0 && r[1] < 0 {
            r = [0, 0];
        } else {
            for l in 0..2 {
                if r[l] >= 0 {
                    mvp[l] = self.mvp_median(n[l].0, n[l].1, r[l]);
                } else {
                    r[l] = -1;
                }
            }
        }
        let col = &f.refs[1][0].col;
        let mut m = Motion { part: PART_8X8, ..Default::default() };
        let pred = match (r[0] >= 0, r[1] >= 0) {
            (true, true) => PRED_BI,
            (true, false) => PRED_L0,
            _ => PRED_L1,
        };
        for b in 0..4 {
            let (cx, cy) = (3 * (b & 1), 3 * (b >> 1));
            let cmv = col.mv[(self.mby * 4 + cy) * g.mb_w * 4 + self.mbx * 4 + cx];
            let cref = col.ref_idx[(self.mby * 2 + (b >> 1)) * g.mb_w * 2 + self.mbx * 2 + (b & 1)];
            let col_zero = cref == 0 && cmv[0].abs() <= 1 && cmv[1].abs() <= 1;
            m.pred[b] = pred;
            for l in 0..2 {
                m.refi[l][b] = r[l];
                m.mv[l][b] = if r[l] < 0 || (r[l] == 0 && col_zero) { [0; 2] } else { mvp[l] };
                m.mvp[l][b] = m.mv[l][b];
            }
        }
        // One motion for all four blocks is predicted (and filtered) in one piece.
        if (1..4).all(|b| m.mv[0][b] == m.mv[0][0] && m.mv[1][b] == m.mv[1][0]) {
            m.part = PART_16X16;
        }
        m
    }

    /// Are all vectors of a candidate inside the limits of their blocks?
    fn motion_in_range(&self, m: &Motion) -> bool {
        let p = self.f.p;
        let np = match m.part {
            PART_16X16 => 1,
            PART_8X8 => 4,
            _ => 2,
        };
        (0..np).all(|i| {
            let (x4, y4, w4, h4) = part_geom(m.part, i);
            let (lo, hi) = mv_limits(
                (self.mbx * 16 + x4 * 4) as i32,
                (self.mby * 16 + y4 * 4) as i32,
                w4 * 4,
                h4 * 4,
                p.mb_w * 16,
                p.mb_h * 16,
                p.mv_range_v(),
            );
            (0..2).all(|l| {
                m.refi[l][i] < 0 || (0..2).all(|k| (m.mv[l][i][k] as i32) >= lo[k] && (m.mv[l][i][k] as i32) <= hi[k])
            })
        })
    }

    pub(crate) fn encode_b(&mut self, md: &mut MbData) {
        let f = self.f;
        let st = f.st;
        let g = st.g;
        let lambda = self.lambda;
        let direct = self.direct_motion();
        let direct_ok = self.motion_in_range(&direct);
        let mut best = Motion { cost: u32::MAX, ..direct };
        let mut best_class = DIRECT;
        if direct_ok {
            self.mc_motion(&direct);
            if f.p.fast_pskip && self.enc_luma_inter(md, false, true) == 0 && self.chroma_is_zero() {
                self.set_motion_all(&direct);
                md.class = SKIP;
                md.t8x8 = false;
                self.finish_inter(md, &direct);
                self.n_skip += 1;
                return;
            }
            // SAFETY: the macroblock is inside both planes.
            best.cost = unsafe { pixel::satd(self.src[0], self.ss, self.rec[0], self.rs, 16, 16) } + lambda;
        }
        // ---- 16x16 from each list
        let idx = g.b4(self.mbx * 4, self.mby * 4);
        let mut lbest = [(0i8, [0i16; 2], [0i16; 2], u32::MAX); 2];
        for l in 0..2 {
            let nref = f.refs[l].len();
            for r in 0..nref {
                let mvp = self.part_mvp(l, PART_16X16, 0, r as i8);
                let cands = [
                    [0, 0],
                    st.mv[l].get(idx - 1),
                    st.mv[l].get(idx - g.s4),
                    st.mv[l].get(idx - g.s4 + 4),
                    direct.mv[l][0],
                    self.hint_mv(l, r),
                ];
                let (mv, c) = self.search_part(l, PART_16X16, 0, r, mvp, &cands);
                let cost = c + lambda * ref_bits(r, nref);
                if cost < lbest[l].3 {
                    lbest[l] = (r as i8, mv, mvp, cost);
                }
            }
            let cost = lbest[l].3 + lambda * 3;
            if cost < best.cost {
                best = Motion { part: PART_16X16, pred: [l as u8; 4], cost, ..Default::default() };
                best.refi = [[-1; 4]; 2];
                best.refi[l] = [lbest[l].0; 4];
                best.mv[l] = [lbest[l].1; 4];
                best.mvp[l] = [lbest[l].2; 4];
                best_class = INTER;
            }
        }
        // ---- bi-prediction from the two winners
        {
            let mut bi = Motion { part: PART_16X16, pred: [PRED_BI; 4], ..Default::default() };
            for l in 0..2 {
                bi.refi[l] = [lbest[l].0; 4];
                bi.mv[l] = [lbest[l].1; 4];
                bi.mvp[l] = [lbest[l].2; 4];
            }
            self.mc_block(
                0,
                0,
                16,
                16,
                (f.refs[0][lbest[0].0 as usize], lbest[0].1),
                Some((f.refs[1][lbest[1].0 as usize], lbest[1].1)),
            );
            let mvbits = |l: usize| {
                crate::bits::se_len(lbest[l].1[0] as i32 - lbest[l].2[0] as i32)
                    + crate::bits::se_len(lbest[l].1[1] as i32 - lbest[l].2[1] as i32)
                    + ref_bits(lbest[l].0 as usize, f.refs[l].len())
            };
            // SAFETY: the macroblock is inside both planes.
            bi.cost = unsafe { pixel::satd(self.src[0], self.ss, self.rec[0], self.rs, 16, 16) }
                + lambda * (6 + mvbits(0) + mvbits(1));
            if bi.cost < best.cost {
                best = bi;
                best_class = INTER;
            }
        }
        if self.rd {
            self.cost_sum += best.cost.min(u32::MAX / 2) as u64;
            self.decide_rd(md, &best, best_class, direct_ok.then_some(&direct), [0; 2]);
            return;
        }
        // ---- intra
        let (_, c16) = self.i16_decide();
        if c16 < best.cost {
            if let Some(c) = self.encode_intra(md, best.cost) {
                self.cost_sum += c as u64;
                self.n_intra += 1;
                return;
            }
        }
        self.cost_sum += best.cost as u64;
        self.enc_inter(md, &best, best_class, [0; 2]);
        if md.class == SKIP {
            self.n_skip += 1;
        }
    }
}
