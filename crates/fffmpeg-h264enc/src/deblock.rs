//! In-loop deblocking filter (ITU-T H.264 clause 8.7) for frame macroblocks.
use super::frame::Recon;
use super::px::*;
use crate::state::*;
use fffmpeg_h264::tables::{ALPHA, BETA, TC0};

pub struct Deblock<'a> {
    pub st: &'a MbState,
    pub rec: &'a Recon,
    pub dsp: Dsp,
    /// `slice_alpha_c0_offset_div2 * 2` and `slice_beta_offset_div2 * 2`.
    pub alpha_off: i32,
    pub beta_off: i32,
    pub chroma_qp_offset: i32,
    /// Rows of a macroblock's chroma blocks.
    pub mb_c: [usize; 2],
    /// Picture identity of every reference index, per list.
    pub ref_ids: [Vec<i32>; 2],
}

#[inline(always)]
fn far(a: [i16; 2], b: [i16; 2]) -> bool {
    (a[0] as i32 - b[0] as i32).abs() >= 4 || (a[1] as i32 - b[1] as i32).abs() >= 4
}

impl Deblock<'_> {
    #[inline(always)]
    fn ref_id(&self, list: usize, i8: usize) -> i32 {
        let r = self.st.refi[list].get(i8);
        if r < 0 {
            -1
        } else {
            self.ref_ids[list][r as usize]
        }
    }

    /// Boundary strength from motion alone between 4x4 blocks `p` and `q` (indices into
    /// the 4x4 arrays).
    #[inline(always)]
    fn motion_bs(&self, p: usize, q: usize) -> u8 {
        let st = self.st;
        let (p8, q8) = (st.g.b4_to_b8(p), st.g.b4_to_b8(q));
        let (pr0, pr1) = (self.ref_id(0, p8), self.ref_id(1, p8));
        let (qr0, qr1) = (self.ref_id(0, q8), self.ref_id(1, q8));
        if !((pr0 == qr0 && pr1 == qr1) || (pr0 == qr1 && pr1 == qr0)) {
            return 1;
        }
        let (p0, p1, q0, q1) = (st.mv[0].get(p), st.mv[1].get(p), st.mv[0].get(q), st.mv[1].get(q));
        let diff = if pr0 != pr1 {
            if pr0 == qr0 {
                far(p0, q0) || far(p1, q1)
            } else {
                far(p0, q1) || far(p1, q0)
            }
        } else {
            (far(p0, q0) || far(p1, q1)) && (far(p0, q1) || far(p1, q0))
        };
        diff as u8
    }

    /// Filter edge `edge` across the columns (`dir` 0) or rows of a macroblock at `at` in luma, or a
    /// plane that is coded like it; `qp` is the average of both sides.
    #[inline(always)]
    fn luma_edge(&self, at: *mut Px, stride: isize, dir: usize, edge: usize, qp: i32, bs: &[u8; 4]) {
        let ia = (qp + self.alpha_off).clamp(0, 51) as usize;
        let ib = (qp + self.beta_off).clamp(0, 51) as usize;
        let (alpha, beta) = (ALPHA[ia] as i32, BETA[ib] as i32);
        if alpha == 0 || beta == 0 {
            return;
        }
        let d = &self.dsp.all;
        // SAFETY: the edge and the samples on both sides of it are inside the padded plane; `tc` has
        // four entries.
        unsafe {
            let pix = if dir == 0 { at.add(4 * edge) } else { at.offset(4 * edge as isize * stride) } as *mut u8;
            if bs[0] == 4 {
                (if dir == 0 { d.loop_luma_intra_h } else { d.loop_luma_intra_v })(pix, bytes(stride), alpha, beta);
            } else {
                let tc = bs.map(|b| TC0[ia][b as usize]);
                (if dir == 0 { d.loop_luma_h } else { d.loop_luma_v })(pix, bytes(stride), alpha, beta, tc.as_ptr());
            }
        }
    }

    tuned!(pub fn filter_mb = filter_mb_body, filter_mb_avx2, filter_mb_base(&.self, mbx: usize, mby: usize));

    /// Filter all edges of one macroblock. Macroblocks must be filtered in raster order
    /// (or any order in which the left, above and above-right neighbours come first).
    #[inline(always)]
    fn filter_mb_body(&self, mbx: usize, mby: usize) {
        let st = self.st;
        let g = st.g;
        let mbi = g.mb(mbx, mby);
        let class = st.class.get(mbi);
        let intra = is_intra(class);
        let qp = st.qp.get(mbi) as i32;
        let t8 = st.t8x8.get(mbi) != 0;
        let nz = st.nzmask.get(mbi);
        let (px, py) = ((mbx * 16) as isize, (mby * 16) as isize);
        let y = self.rec.luma[0].at(px, py);
        let ys = self.rec.luma[0].stride as isize;
        // The planes of 4:4:4 video are all filtered as luma is.
        let full = self.mb_c[0] == 16;
        let tall = self.mb_c[1] == 16 && !full;
        let (cx, cy) = ((mbx * self.mb_c[0]) as isize, (mby * self.mb_c[1]) as isize);
        let c = [self.rec.u.at(cx, cy), self.rec.v.at(cx, cy)];
        let cs = self.rec.u.stride as isize;
        let cqp = |q: i32| chroma_qp(q, self.chroma_qp_offset) - QP_BD;
        // Inter macroblocks without coefficients and with one motion vector have no
        // internal edges to filter.
        let uni = st.uni.get(mbi) != 0;
        let uniform = !intra
            && nz == 0
            && (uni || {
                let i8 = g.b8(mbx * 2, mby * 2);
                let i4 = g.b4(mbx * 4, mby * 4);
                let same = |l: usize| {
                    let r = st.refi[l].get(i8);
                    let m = st.mv[l].get(i4);
                    (0..4).all(|k| st.refi[l].get(i8 + (k & 1) + (k >> 1) * g.s8) == r)
                        && (0..16).all(|k| st.mv[l].get(i4 + (k & 3) + (k >> 2) * g.s4) == m)
                };
                same(0) && same(1)
            });
        for dir in 0..2usize {
            let n_mbi = if dir == 0 { mbi - 1 } else { mbi - g.smb };
            for edge in 0..4usize {
                // Across the rows of 4:2:2 every edge of luma has one of chroma at the same height,
                // also where the luma transform is 8x8.
                let every = tall && dir == 1;
                let luma = !(t8 && edge & 1 == 1);
                if edge > 0 && (uniform || !luma && !every) {
                    continue;
                }
                let mut bs = [0u8; 4];
                let qp_p;
                if edge == 0 {
                    let nclass = st.class.get(n_mbi);
                    if nclass == UNAVAIL {
                        continue;
                    }
                    qp_p = st.qp.get(n_mbi) as i32;
                    if intra || is_intra(nclass) {
                        bs = [4; 4];
                    }
                } else {
                    qp_p = qp;
                    if intra {
                        bs = [3; 4];
                    }
                }
                if bs[0] == 0 {
                    let nnz = if edge == 0 { st.nzmask.get(n_mbi) } else { nz };
                    // One bit in every fourth for each block along the edge that has
                    // coefficients on either side.
                    let coded = if dir == 0 {
                        ((nz >> edge) | (nnz >> ((edge + 3) & 3))) & 0x1111
                    } else {
                        let row = ((nz >> (4 * edge)) | (nnz >> (4 * ((edge + 3) & 3)))) & 15;
                        (row & 1) | (row & 2) << 3 | (row & 4) << 6 | (row & 8) << 9
                    };
                    // Motion is constant within 8x8 blocks: it matters on the edges between
                    // them only, and there is one decision for each half of an edge.
                    let one = if edge == 0 { uni && st.uni.get(n_mbi) != 0 } else { uni };
                    if coded != 0x1111 && edge & 1 == 0 && (edge == 0 || !uni) {
                        let q = g.b4(mbx * 4, mby * 4);
                        let (across, along) = if dir == 0 { (1, g.s4) } else { (g.s4, 1) };
                        let q = q + edge * across;
                        let v = self.motion_bs(q - across, q);
                        let w = if one { v } else { self.motion_bs(q + 2 * along - across, q + 2 * along) };
                        bs = [v, v, w, w];
                    }
                    for (i, b) in bs.iter_mut().enumerate() {
                        if coded >> (4 * i) & 1 != 0 {
                            *b = 2;
                        }
                    }
                    if bs == [0; 4] {
                        continue;
                    }
                }
                // ---- luma
                if luma {
                    self.luma_edge(y, ys, dir, edge, ((qp_p + qp + 1) >> 1) - QP_BD, &bs);
                    if full {
                        for plane in c {
                            self.luma_edge(plane, cs, dir, edge, (cqp(qp_p) + cqp(qp) + 1) >> 1, &bs);
                        }
                    }
                }
                // ---- chroma
                if (edge & 1 == 0 || every) && !full {
                    let qpav = (cqp(qp_p) + cqp(qp) + 1) >> 1;
                    let ia = (qpav + self.alpha_off).clamp(0, 51) as usize;
                    let ib = (qpav + self.beta_off).clamp(0, 51) as usize;
                    let (alpha, beta) = (ALPHA[ia] as i32, BETA[ib] as i32);
                    if alpha != 0 && beta != 0 {
                        for plane in c {
                            // SAFETY: as for luma.
                            unsafe {
                                let pix = if dir == 0 {
                                    plane.add(2 * edge)
                                } else {
                                    plane.offset(if every { 4 } else { 2 } * edge as isize * cs)
                                };
                                if bs[0] == 4 {
                                    if dir == 0 {
                                        (self.dsp.all.loop_chroma_intra_h)(pix as *mut u8, bytes(cs), alpha, beta);
                                    } else {
                                        (self.dsp.all.loop_chroma_intra_v)(pix as *mut u8, bytes(cs), alpha, beta);
                                    }
                                } else {
                                    let tc = [
                                        TC0[ia][bs[0] as usize],
                                        TC0[ia][bs[1] as usize],
                                        TC0[ia][bs[2] as usize],
                                        TC0[ia][bs[3] as usize],
                                    ];
                                    if dir == 0 {
                                        (self.dsp.all.loop_chroma_h)(
                                            pix as *mut u8,
                                            bytes(cs),
                                            alpha,
                                            beta,
                                            tc.as_ptr(),
                                        );
                                    } else {
                                        (self.dsp.all.loop_chroma_v)(
                                            pix as *mut u8,
                                            bytes(cs),
                                            alpha,
                                            beta,
                                            tc.as_ptr(),
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
