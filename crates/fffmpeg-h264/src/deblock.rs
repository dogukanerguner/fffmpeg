//! Deblocking filter control: boundary strengths and edge dispatch (ITU-T H.264 clause 8.7).
use crate::ctx::*;
use crate::deep::Px;
use crate::pic::Mv;
use crate::tables::{ALPHA, BETA, CHROMA_QP, TC0};

#[inline(always)]
fn mv_far(a: Mv, b: Mv, ylim: i32) -> bool {
    (a.x as i32 - b.x as i32).abs() >= 4 || (a.y as i32 - b.y as i32).abs() >= ylim
}

/// Transpose a 4x4 bit matrix: bit `4 * r + c` becomes bit `4 * c + r`.
#[inline(always)]
fn transpose4(x: u32) -> u32 {
    let t = (x ^ (x >> 3)) & 0x0a0a;
    let x = x ^ t ^ (t << 3);
    let t = (x ^ (x >> 6)) & 0x00cc;
    x ^ t ^ (t << 6)
}

/// Byte `i` is 1 when bit `i` of the index is set.
const SPREAD: [u32; 16] = {
    let mut t = [0u32; 16];
    let mut n = 0;
    while n < 16 {
        t[n] = (n as u32 & 1) | (n as u32 & 2) << 7 | (n as u32 & 4) << 14 | (n as u32 & 8) << 21;
        n += 1;
    }
    t
};

/// Strengths of the four blocks along an edge.
#[derive(Clone, Copy)]
enum Strength {
    /// 4: the strong filter.
    Strong,
    /// 3 for all blocks.
    Intra,
    /// 4-bit sets: the blocks in the first get 2, the other blocks in the second 1,
    /// the rest 0.
    Sets(u32, u32),
}

/// The clipping values tC0 of the four blocks, block 0 in the lowest byte (-1: the
/// block is not filtered), for a strength below 4.
#[inline(always)]
fn clip_word(bs: Strength, tc: &[i8; 4]) -> u32 {
    match bs {
        Strength::Sets(two, one) => {
            let (two, one) = (two as usize & 15, one as usize & 15);
            let none = !(two | one) & 15;
            SPREAD[two] * tc[2] as u8 as u32 + SPREAD[one & !two] * tc[1] as u8 as u32 + SPREAD[none] * 0xff
        }
        _ => 0x0101_0101 * tc[3] as u8 as u32,
    }
}

/// For the 16 blocks of a macroblock and the block before each of them across a
/// vertical (`dir` 0) or horizontal (`dir` 1) edge: whether the vectors differ by 4 or
/// more quarter samples horizontally or by `ylim` or more vertically. `q[l]` points to
/// the 16 vectors of list `l` of the macroblock, `p[l]` to those of the macroblock
/// across the macroblock edge (null: the blocks at that edge are compared with
/// themselves). Returns two sets with bit `4 * edge + i` for block `i` along edge
/// `edge`: `.0` for the vectors of the same list on both sides (list 0 or list 1
/// differ), `.1` for the vectors of opposite lists. With `ONE` only list 0 is looked
/// at, and `.1` is not meaningful.
///
/// # Safety
/// `q[l]`, and `p[l]` when not null, must be valid for reads of 16 vectors.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn far_sets<const ONE: bool>(q: [*const Mv; 2], p: [*const Mv; 2], dir: usize, ylim: i32) -> (u32, u32) {
    use std::arch::x86_64::*;
    // SAFETY: SSE2 is part of x86-64; the loads are inside the 16 vectors (4 bytes
    // each, x before y) the caller vouches for.
    unsafe {
        let lim = _mm_set1_epi32(((ylim - 1) << 16) | 3);
        let zero = _mm_setzero_si128();
        let row = |m: *const Mv, r: usize| _mm_loadu_si128(m.add(4 * r) as *const __m128i);
        let far = |a: __m128i, b: __m128i| {
            // |a - b|, saturated, compared per component.
            _mm_cmpgt_epi16(_mm_max_epi16(_mm_subs_epi16(a, b), _mm_subs_epi16(b, a)), lim)
        };
        let (mut same, mut cross) = (0u32, 0u32);
        for r in 0..4 {
            let qr = [row(q[0], r), if ONE { zero } else { row(q[1], r) }];
            let mut pr = [zero; 2];
            for l in 0..2 - ONE as usize {
                pr[l] = if dir == 0 {
                    // The block to the left: the row moved up one vector, with the
                    // last vector of the neighbour's row in front.
                    let first = if p[l].is_null() { q[l].add(4 * r) } else { p[l].add(4 * r + 3) };
                    let first = _mm_cvtsi32_si128(std::ptr::read_unaligned(first as *const i32));
                    _mm_or_si128(_mm_slli_si128::<4>(qr[l]), first)
                } else if r > 0 {
                    row(q[l], r - 1)
                } else if p[l].is_null() {
                    qr[l]
                } else {
                    row(p[l], 3)
                };
            }
            let bits = |v: __m128i| _mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(v, zero))) as u32 ^ 15;
            if ONE {
                same |= bits(far(pr[0], qr[0])) << (4 * r);
            } else {
                same |= bits(_mm_or_si128(far(pr[0], qr[0]), far(pr[1], qr[1]))) << (4 * r);
                cross |= bits(_mm_or_si128(far(pr[0], qr[1]), far(pr[1], qr[0]))) << (4 * r);
            }
        }
        if dir == 0 {
            (transpose4(same), transpose4(cross))
        } else {
            (same, cross)
        }
    }
}

/// See the x86-64 version.
///
/// # Safety
/// `q[l]`, and `p[l]` when not null, must be valid for reads of 16 vectors.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn far_sets<const ONE: bool>(q: [*const Mv; 2], p: [*const Mv; 2], dir: usize, ylim: i32) -> (u32, u32) {
    use std::arch::aarch64::*;
    // SAFETY: NEON is part of AArch64; the loads are inside the 16 vectors (4 bytes
    // each, x before y) the caller vouches for.
    unsafe {
        let lim = vreinterpretq_u16_u32(vdupq_n_u32(((ylim as u32) << 16) | 4));
        let weights = vld1q_u32([1u32, 2, 4, 8].as_ptr());
        let row = |m: *const Mv, r: usize| vld1q_s16(m.add(4 * r) as *const i16);
        // The absolute difference of two 16-bit values fits 16 unsigned bits.
        let far = |a: int16x8_t, b: int16x8_t| vcgeq_u16(vreinterpretq_u16_s16(vabdq_s16(a, b)), lim);
        let (mut same, mut cross) = (0u32, 0u32);
        for r in 0..4 {
            let q0 = row(q[0], r);
            let qr = [q0, if ONE { q0 } else { row(q[1], r) }];
            let mut pr = qr;
            for l in 0..2 - ONE as usize {
                pr[l] = if dir == 0 {
                    let first = if p[l].is_null() { q[l].add(4 * r) } else { p[l].add(4 * r + 3) };
                    let first = vdupq_n_s32(std::ptr::read_unaligned(first as *const i32));
                    vreinterpretq_s16_s32(vextq_s32::<3>(first, vreinterpretq_s32_s16(qr[l])))
                } else if r > 0 {
                    row(q[l], r - 1)
                } else if p[l].is_null() {
                    qr[l]
                } else {
                    row(p[l], 3)
                };
            }
            let bits = |v: uint16x8_t| {
                let v = vreinterpretq_u32_u16(v);
                vaddvq_u32(vandq_u32(vtstq_u32(v, v), weights))
            };
            if ONE {
                same |= bits(far(pr[0], qr[0])) << (4 * r);
            } else {
                same |= bits(vorrq_u16(far(pr[0], qr[0]), far(pr[1], qr[1]))) << (4 * r);
                cross |= bits(vorrq_u16(far(pr[0], qr[1]), far(pr[1], qr[0]))) << (4 * r);
            }
        }
        if dir == 0 {
            (transpose4(same), transpose4(cross))
        } else {
            (same, cross)
        }
    }
}

/// See the x86-64 version.
///
/// # Safety
/// `q[l]`, and `p[l]` when not null, must be valid for reads of 16 vectors.
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline(always)]
unsafe fn far_sets<const ONE: bool>(q: [*const Mv; 2], p: [*const Mv; 2], dir: usize, ylim: i32) -> (u32, u32) {
    let (mut same, mut cross) = (0u32, 0u32);
    let (across, along) = if dir == 0 { (1usize, 4usize) } else { (4, 1) };
    // SAFETY: all indices are below 16.
    unsafe {
        for edge in 0..4 {
            for i in 0..4 {
                let bq = i * along + edge * across;
                let at = |l: usize| {
                    if edge > 0 {
                        *q[l].add(bq - across)
                    } else if p[l].is_null() {
                        *q[l].add(bq)
                    } else {
                        *p[l].add(bq + 3 * across)
                    }
                };
                let (pa, pb, qa, qb) = (at(0), at(1), *q[0].add(bq), *q[1].add(bq));
                same |= ((mv_far(pa, qa, ylim) || (!ONE && mv_far(pb, qb, ylim))) as u32) << (4 * edge + i);
                cross |= ((mv_far(pa, qb, ylim) || mv_far(pb, qa, ylim)) as u32) << (4 * edge + i);
            }
        }
    }
    (same, cross)
}

/// One macroblock as the filter sees it.
#[derive(Clone, Copy)]
struct DbMb {
    /// Table index.
    xy: usize,
    /// Top-left luma sample and the row distance of the macroblock (two frame rows for
    /// a field macroblock).
    y: *mut u8,
    c: [*mut u8; 2],
    ls: isize,
    cs: isize,
    /// Table index of the macroblock across the left edge; `usize::MAX`: no edge (or
    /// filtered separately).
    left: usize,
    /// The same for the top edge.
    top: usize,
    /// Vertical vector difference (quarter samples) from which an edge is filtered:
    /// 4, or 2 for field macroblocks.
    ylim: i32,
    /// Strength of the top edge next to an intra macroblock: 4, or 3 when a field
    /// macroblock is involved.
    top_intra: u8,
    /// Top edge: 0 = between macroblocks of the same kind, 1 = field macroblock below a
    /// frame macroblock, 2 = frame macroblock below a field pair (`top` is the top
    /// field macroblock of that pair).
    top_mode: u8,
}

impl Ctx {
    /// Deblock every decoded macroblock of row `mb_y` of the current picture (a frame of
    /// frame macroblocks or a field). Rows must be processed in order.
    pub fn deblock_row(&mut self, mb_y: usize) {
        if self.ext {
            self.deblock_row_ext(mb_y);
        } else if self.structure == PICT_FRAME {
            for mb_x in 0..self.mb_w {
                if self.quiet_tab[mb_y * self.mb_w + mb_x] || self.below_filter_qp(mb_x, mb_y) {
                    continue;
                }
                self.deblock_mb(mb_x, mb_y);
            }
        } else {
            self.deblock_field_row(mb_y);
        }
    }

    /// [`Ctx::deblock_row`] for formats other than 8-bit 4:2:0.
    #[inline(never)]
    fn deblock_row_ext(&mut self, mb_y: usize) {
        let field = self.structure != PICT_FRAME;
        for mb_x in 0..self.mb_w {
            let xy = self.xy_of(mb_x, mb_y);
            // SAFETY: the macroblock lies inside the current picture.
            unsafe {
                let [y, cb, cr] = self.mb_planes(self.cur_planes, mb_x, (mb_y * 16) as isize * self.ls, mb_y, self.cs);
                let m = DbMb {
                    xy,
                    y,
                    c: [cb, cr],
                    ls: self.ls,
                    cs: self.cs,
                    left: if mb_x > 0 { xy - 1 } else { usize::MAX },
                    top: if mb_y > 0 { xy - self.row_step } else { usize::MAX },
                    ylim: if field { 2 } else { 4 },
                    top_intra: if field { 3 } else { 4 },
                    top_mode: 0,
                };
                self.deblock_mb_impl::<true>(&m);
            }
        }
    }

    /// Pointers to the samples of a macroblock in `planes`: column `mb_x`, `luma` bytes
    /// down the luma plane and macroblock row `row` at stride `cs` in the chroma planes.
    ///
    /// # Safety
    /// The macroblock must lie inside the picture.
    unsafe fn mb_planes(&self, planes: [*mut u8; 3], mb_x: usize, luma: isize, row: usize, cs: isize) -> [*mut u8; 3] {
        let chroma = (row * self.mb_ch) as isize * cs + ((mb_x * self.mb_cw) << self.px) as isize;
        // SAFETY: guaranteed by the caller.
        unsafe {
            [
                planes[0].offset(luma + ((mb_x * 16) << self.px) as isize),
                planes[1].offset(chroma),
                planes[2].offset(chroma),
            ]
        }
    }

    /// QP of macroblock `mb` for the filter: without the offset of the bit depth.
    #[inline(always)]
    fn qp_of<const X: bool>(&self, mb: usize) -> i32 {
        self.qp_tab[mb] as i32 - if X { self.qp_off } else { 0 }
    }

    /// The chroma QP for luma QP `qp`.
    #[inline(always)]
    fn chroma_qp<const X: bool>(&self, qp: i32, offset: i8) -> i32 {
        if X {
            chroma_qp_deep(qp, offset as i32, self.qp_off)
        } else {
            chroma_qp(qp, offset)
        }
    }

    /// Whether the quantisers of the macroblock and of its neighbours to the left and
    /// above are so low that no edge of it is filtered: alpha is 0 below index 16, and
    /// so is beta. The index of an edge is at most the larger QP of its two sides plus
    /// the offset of the slice, and a chroma QP at most the luma QP plus its offset.
    #[inline(always)]
    fn below_filter_qp(&self, mb_x: usize, mb_y: usize) -> bool {
        let xy = mb_y * self.mb_w + mb_x;
        // No offset is below -12: above this no slice header changes the answer.
        if self.qp_tab[xy] >= 16 + 12 {
            return false;
        }
        let left = if mb_x > 0 { xy - 1 } else { xy };
        let top = if mb_y > 0 { xy - self.mb_w } else { xy };
        let sn = self.slice_table[xy];
        // (Another slice may have other chroma offsets.)
        if sn == u32::MAX || self.slice_table[left] != sn || self.slice_table[top] != sn {
            return false;
        }
        let sd = &self.slices[sn as usize];
        let qp = self.qp_tab[xy].max(self.qp_tab[left]).max(self.qp_tab[top]) as i32;
        let chroma = sd.chroma_qp_offset[0].max(sd.chroma_qp_offset[1]).max(0) as i32;
        qp + chroma + (sd.alpha_offset as i32).min(sd.beta_offset as i32) < 16
    }

    #[inline(always)]
    fn deblock_mb(&mut self, mb_x: usize, mb_y: usize) {
        let xy = mb_y * self.mb_w + mb_x;
        let (ls, cs) = (self.ls, self.cs);
        // SAFETY: the macroblock lies inside the current picture.
        unsafe {
            let m = DbMb {
                xy,
                y: self.cur_planes[0].offset((mb_y * 16) as isize * ls + (mb_x * 16) as isize),
                c: [
                    self.cur_planes[1].offset((mb_y * 8) as isize * cs + (mb_x * 8) as isize),
                    self.cur_planes[2].offset((mb_y * 8) as isize * cs + (mb_x * 8) as isize),
                ],
                ls,
                cs,
                left: if mb_x > 0 { xy - 1 } else { usize::MAX },
                top: if mb_y > 0 { xy - self.mb_w } else { usize::MAX },
                ylim: 4,
                top_intra: 4,
                top_mode: 0,
            };
            self.deblock_mb_impl::<false>(&m);
        }
    }

    #[inline(never)]
    fn deblock_field_row(&mut self, mb_y: usize) {
        let (ls, cs) = (self.ls, self.cs);
        for mb_x in 0..self.mb_w {
            let xy = self.xy_of(mb_x, mb_y);
            // SAFETY: the macroblock lies inside the current field.
            unsafe {
                let m = DbMb {
                    xy,
                    y: self.cur_planes[0].offset((mb_y * 16) as isize * ls + (mb_x * 16) as isize),
                    c: [
                        self.cur_planes[1].offset((mb_y * 8) as isize * cs + (mb_x * 8) as isize),
                        self.cur_planes[2].offset((mb_y * 8) as isize * cs + (mb_x * 8) as isize),
                    ],
                    ls,
                    cs,
                    left: if mb_x > 0 { xy - 1 } else { usize::MAX },
                    top: if mb_y > 0 { xy - self.row_step } else { usize::MAX },
                    ylim: 2,
                    top_intra: 3,
                    top_mode: 0,
                };
                self.deblock_mb_impl::<false>(&m);
            }
        }
    }

    /// Deblock macroblock pair row `k` of a macroblock-adaptive frame.
    pub fn deblock_pair_row(&mut self, k: usize) {
        let w = self.mb_w;
        let (fls, fcs) = (self.frame_ls, self.frame_cs);
        for mb_x in 0..w {
            for b in 0..2usize {
                let xy = (2 * k + b) * w + mb_x;
                let sn = self.slice_table[xy];
                if sn == u32::MAX {
                    continue;
                }
                let field = self.type_of(xy) & MB_FIELD != 0;
                // SAFETY: the macroblock pair lies inside the current picture.
                unsafe {
                    let row = if field { k * 32 + b } else { k * 32 + b * 16 } as isize;
                    let ch = self.mb_ch;
                    let crow = if field { k * 2 * ch + b } else { k * 2 * ch + b * ch } as isize;
                    let cx = ((mb_x * self.mb_cw) << self.px) as isize;
                    let mut m = DbMb {
                        xy,
                        y: self.frame_planes[0].offset(row * fls + ((mb_x * 16) << self.px) as isize),
                        c: [self.frame_planes[1].offset(crow * fcs + cx), self.frame_planes[2].offset(crow * fcs + cx)],
                        ls: if field { 2 * fls } else { fls },
                        cs: if field { 2 * fcs } else { fcs },
                        left: usize::MAX,
                        top: usize::MAX,
                        ylim: if field { 2 } else { 4 },
                        top_intra: if field { 3 } else { 4 },
                        top_mode: 0,
                    };
                    if mb_x > 0 {
                        let lt = 2 * k * w + mb_x - 1;
                        if self.slice_table[lt] != u32::MAX {
                            if (self.type_of(lt) & MB_FIELD != 0) == field {
                                m.left = lt + b * w;
                            } else {
                                self.deblock_left_mixed(&m, field, b, lt);
                            }
                        }
                    }
                    if b == 1 && !field {
                        m.top = xy - w;
                    } else if k > 0 {
                        let at = (2 * k - 2) * w + mb_x;
                        let above_field = self.type_of(at) & MB_FIELD != 0;
                        if field {
                            m.top = if b == 0 && above_field { at } else { at + w };
                            m.top_mode = !above_field as u8;
                        } else if above_field {
                            m.top = at;
                            m.top_mode = 2;
                        } else {
                            m.top = at + w;
                        }
                    }
                    if self.ext {
                        self.deblock_mb_impl::<true>(&m);
                    } else {
                        self.deblock_mb_impl::<false>(&m);
                    }
                }
            }
        }
    }

    /// Motion based boundary strength (0 or 1) between 4x4 block `bp` of macroblock
    /// `xp` and block `bq` of macroblock `xq` (raster block indices).
    #[inline(always)]
    fn motion_bs(&self, xp: usize, bp: usize, xq: usize, bq: usize, ylim: i32) -> u8 {
        let n = self.list_mbs;
        let b8 = |b: usize| (b >> 3) * 2 + ((b & 3) >> 1);
        // SAFETY: macroblock and block indices are inside the picture tables.
        unsafe {
            let (p8, q8) = (b8(bp), b8(bq));
            let pa = *self.cur_ref_id.wrapping_add(xp * 4 + p8);
            let pb = *self.cur_ref_id.wrapping_add((n + xp) * 4 + p8);
            let qa = *self.cur_ref_id.wrapping_add(xq * 4 + q8);
            let qb = *self.cur_ref_id.wrapping_add((n + xq) * 4 + q8);
            let mpa = *self.cur_mv.wrapping_add(xp * 16 + bp);
            let mpb = *self.cur_mv.wrapping_add((n + xp) * 16 + bp);
            let mqa = *self.cur_mv.wrapping_add(xq * 16 + bq);
            let mqb = *self.cur_mv.wrapping_add((n + xq) * 16 + bq);
            if pa == qa && pb == qb {
                let straight = mv_far(mpa, mqa, ylim) || mv_far(mpb, mqb, ylim);
                if pa == pb {
                    (straight && (mv_far(mpa, mqb, ylim) || mv_far(mpb, mqa, ylim))) as u8
                } else {
                    straight as u8
                }
            } else if pa == qb && pb == qa {
                (mv_far(mpa, mqb, ylim) || mv_far(mpb, mqa, ylim)) as u8
            } else {
                1
            }
        }
    }

    /// [`Ctx::motion_bs`] for all blocks of macroblock `xy` at once: bit `4 * edge + i`
    /// is the motion based strength between block `i` along edge `edge` (0 = the
    /// macroblock edge) of direction `dir` and the block before it across that edge.
    /// `nxy` is the macroblock across the macroblock edge, or `usize::MAX` when the
    /// bits of edge 0 are not needed (they are then meaningless).
    ///
    /// The reference pictures are the same for the blocks of an 8x8 quarter, so they
    /// are compared per pair of quarters; the vectors are compared 4 blocks at a time.
    ///
    /// # Safety
    /// `xy`, and `nxy` when given, must be macroblocks of the current picture.
    #[inline(always)]
    unsafe fn motion_mask(&self, xy: usize, nxy: usize, dir: usize, ylim: i32) -> u32 {
        let n = self.list_mbs;
        // SAFETY: the tables hold 4 reference ids and 16 vectors per macroblock and list.
        unsafe {
            let id = |mb: usize, l: usize, b8: usize| *self.cur_ref_id.wrapping_add((l * n + mb) * 4 + b8);
            // Quarter `j` along the edge, `c` across it.
            let b8 = |j: usize, c: usize| if dir == 0 { 2 * j + c } else { 2 * c + j };
            let q = [self.cur_mv.wrapping_add(xy * 16) as *const Mv, self.cur_mv.add((n + xy) * 16) as *const Mv];
            let p = if nxy != usize::MAX {
                [self.cur_mv.wrapping_add(nxy * 16) as *const Mv, self.cur_mv.add((n + nxy) * 16) as *const Mv]
            } else {
                [std::ptr::null(); 2]
            };
            // Whether a macroblock does not use list 1 at all (id -1).
            let single =
                |mb: usize| (self.cur_ref_id.wrapping_add((n + mb) * 4) as *const u128).read_unaligned() == u128::MAX;
            if single(xy) && (nxy == usize::MAX || single(nxy)) {
                // One picture of list 0 per block (P pictures, mostly): opposite lists
                // never refer to the same picture, and the unused vectors are zero.
                let (mut ne, mut ids) = (0u32, 0i32);
                for j in 0..2 {
                    let (a0, a1) = (id(xy, 0, b8(j, 0)), id(xy, 0, b8(j, 1)));
                    ids |= a0 | a1;
                    ne |= ((a0 != a1) as u32 * 3) << (8 + 2 * j);
                    if nxy != usize::MAX {
                        let pa = id(nxy, 0, b8(j, 1));
                        ids |= pa;
                        ne |= ((pa != a0) as u32 * 3) << (2 * j);
                    }
                }
                if ids >= 0 {
                    return ne | far_sets::<true>(q, p, dir, ylim).0;
                }
            }
            // Bits of the blocks where the pictures differ: list by list / crosswise.
            let (mut ne_same, mut ne_cross) = (0u32, 0u32);
            for j in 0..2 {
                let (a0, b0) = (id(xy, 0, b8(j, 0)), id(xy, 1, b8(j, 0)));
                let (a1, b1) = (id(xy, 0, b8(j, 1)), id(xy, 1, b8(j, 1)));
                // Edges 1 and 3 lie inside a quarter, edge 2 between the two.
                ne_cross |= ((a0 != b0) as u32 * 3) << (4 + 2 * j);
                ne_cross |= ((a1 != b1) as u32 * 3) << (12 + 2 * j);
                ne_same |= ((a0 != a1 || b0 != b1) as u32 * 3) << (8 + 2 * j);
                ne_cross |= ((a0 != b1 || b0 != a1) as u32 * 3) << (8 + 2 * j);
                if nxy != usize::MAX {
                    let (pa, pb) = (id(nxy, 0, b8(j, 1)), id(nxy, 1, b8(j, 1)));
                    ne_same |= ((pa != a0 || pb != b0) as u32 * 3) << (2 * j);
                    ne_cross |= ((pa != b0 || pb != a0) as u32 * 3) << (2 * j);
                }
            }
            let (far_same, far_cross) = far_sets::<false>(q, p, dir, ylim);
            // Same pictures list by list: the vectors of the same lists decide. Same
            // pictures crosswise: those of opposite lists. Both: both must differ.
            // Neither: the edge is filtered.
            (ne_same | far_same) & (ne_cross | far_cross)
        }
    }

    /// Filter one edge of one plane. `dir` 0 = vertical edge, 1 = horizontal edge.
    #[inline(always)]
    unsafe fn filter(&self, pix: *mut u8, stride: isize, chroma: bool, dir: usize, bs: [u8; 4], th: &Thresh) {
        if th.alpha == 0 || th.beta == 0 {
            return;
        }
        let dsp = &self.dsp;
        // SAFETY: the caller passes an edge whose both sides lie inside the picture.
        unsafe {
            if bs[0] == 4 {
                let f = match (chroma, dir) {
                    (false, 0) => dsp.loop_luma_intra_h,
                    (false, _) => dsp.loop_luma_intra_v,
                    (true, 0) => dsp.loop_chroma_intra_h,
                    (true, _) => dsp.loop_chroma_intra_v,
                };
                f(pix, stride, th.alpha, th.beta);
            } else {
                // The four clipping values, put together in a register and stored as
                // one word (volatile only for that): the kernels load them as a word,
                // and a load that spans four stores of a byte each has to wait until
                // all of them have left the store buffer.
                let t = u32::from_le_bytes(th.tc.map(|v| v as u8));
                let pick = |i: usize| (t >> (8 * (bs[i] as u32 & 3))) & 0xff;
                let word = pick(0) | pick(1) << 8 | pick(2) << 16 | pick(3) << 24;
                let mut tc = std::mem::MaybeUninit::<u32>::uninit();
                std::ptr::write_volatile(tc.as_mut_ptr(), word.to_le());
                let f = match (chroma, dir) {
                    (false, 0) => dsp.loop_luma_h,
                    (false, _) => dsp.loop_luma_v,
                    (true, 0) => dsp.loop_chroma_h,
                    (true, _) => dsp.loop_chroma_v,
                };
                f(pix, stride, th.alpha, th.beta, tc.as_ptr() as *const i8);
            }
        }
    }

    /// Filter the same edge of all three planes (`chroma`: not only of luma). `c_same`:
    /// the thresholds of Cr are those of Cb.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    unsafe fn filter_edge(
        &self,
        y: *mut u8,
        c: [*mut u8; 2],
        ls: isize,
        cs: isize,
        chroma: bool,
        dir: usize,
        bs: Strength,
        th: &[Thresh; 3],
        c_same: bool,
    ) {
        let dsp = &self.dsp;
        // The four clipping values go to the kernels in memory, which load them as a
        // word: stored as one, too, a load that spans several stores would have to wait
        // until these have left the store buffer. (Volatile only for that.)
        let word = |th: &Thresh| {
            let mut tc = std::mem::MaybeUninit::<u32>::uninit();
            // SAFETY: a plain store.
            unsafe { std::ptr::write_volatile(tc.as_mut_ptr(), clip_word(bs, &th.tc).to_le()) };
            tc
        };
        let on = |th: &Thresh| th.alpha != 0 && th.beta != 0;
        // SAFETY: the caller passes an edge whose both sides lie inside the picture.
        unsafe {
            if let Strength::Strong = bs {
                let (l, f) = if dir == 0 {
                    (dsp.loop_luma_intra_h, dsp.loop_chroma_intra_h)
                } else {
                    (dsp.loop_luma_intra_v, dsp.loop_chroma_intra_v)
                };
                if on(&th[0]) {
                    l(y, ls, th[0].alpha, th[0].beta);
                }
                for i in 0..2 {
                    if chroma && on(&th[1 + i]) {
                        f(c[i], cs, th[1 + i].alpha, th[1 + i].beta);
                    }
                }
                return;
            }
            if on(&th[0]) {
                let tc = word(&th[0]);
                let f = if dir == 0 { dsp.loop_luma_h } else { dsp.loop_luma_v };
                f(y, ls, th[0].alpha, th[0].beta, tc.as_ptr() as *const i8);
            }
            if !chroma {
                return;
            }
            if c_same {
                if on(&th[1]) {
                    let tc = word(&th[1]);
                    let f = if dir == 0 { dsp.loop_chroma_pair_h } else { dsp.loop_chroma_pair_v };
                    f(c[0], c[1], cs, th[1].alpha, th[1].beta, tc.as_ptr() as *const i8);
                }
                return;
            }
            let f = if dir == 0 { dsp.loop_chroma_h } else { dsp.loop_chroma_v };
            for i in 0..2 {
                if on(&th[1 + i]) {
                    let tc = word(&th[1 + i]);
                    f(c[i], cs, th[1 + i].alpha, th[1 + i].beta, tc.as_ptr() as *const i8);
                }
            }
        }
    }

    /// [`Ctx::filter_edge`] for a horizontal edge inside a macroblock of 4:2:2 video, where
    /// luma is optional and chroma is always filtered.
    #[allow(clippy::too_many_arguments)]
    unsafe fn filter_tall(
        &self,
        y: *mut u8,
        c: [*mut u8; 2],
        ls: isize,
        cs: isize,
        luma: bool,
        bs: Strength,
        th: &[Thresh; 3],
        c_same: bool,
    ) {
        let off = Thresh { alpha: 0, ..th[0] };
        let th = [if luma { th[0] } else { off }, th[1], th[2]];
        // SAFETY: forwarded.
        unsafe { self.filter_edge(y, c, ls, cs, true, 1, bs, &th, c_same) }
    }

    /// [`Ctx::filter_edge`] for 4:4:4 video: the filter of luma for all planes.
    unsafe fn filter_full(&self, y: *mut u8, c: [*mut u8; 2], ls: isize, dir: usize, bs: Strength, th: &[Thresh; 3]) {
        for (p, th) in [y, c[0], c[1]].into_iter().zip(th) {
            // SAFETY: forwarded.
            unsafe { self.filter_edge(p, c, ls, ls, false, dir, bs, &[*th; 3], false) };
        }
    }

    /// Thresholds (luma, Cb, Cr) for the edge between the macroblock with `qp` /
    /// chroma QPs `qpc` in slice `sd` and macroblock `n`.
    #[inline(always)]
    fn edge_thresh<const X: bool>(&self, sd: &SliceDeblock, sn: u32, qp: i32, qpc: [i32; 2], n: usize) -> [Thresh; 3] {
        let (a_off, b_off) = (sd.alpha_offset as i32, sd.beta_offset as i32);
        let nqp = self.qp_of::<X>(n);
        let nsn = self.slice_table[n];
        let noff = if nsn == sn { sd.chroma_qp_offset } else { self.slices[nsn as usize].chroma_qp_offset };
        [
            thresh((qp + nqp + 1) >> 1, a_off, b_off),
            thresh((qpc[0] + self.chroma_qp::<X>(nqp, noff[0]) + 1) >> 1, a_off, b_off),
            thresh((qpc[1] + self.chroma_qp::<X>(nqp, noff[1]) + 1) >> 1, a_off, b_off),
        ]
    }

    /// The left edge of a macroblock whose left neighbour pair is of the other kind
    /// (frame / field): every sample row meets the row of the pair that lies next to
    /// it in the frame, so the rows of one macroblock face two macroblocks.
    #[cold]
    #[inline(never)]
    unsafe fn deblock_left_mixed(&self, m: &DbMb, field: bool, b: usize, lt: usize) {
        let xy = m.xy;
        let sn = self.slice_table[xy];
        let sd = self.slices[sn as usize];
        let nsn = self.slice_table[lt];
        let w = self.mb_w;
        // (The second macroblock of the left pair is missing in a damaged stream.)
        if sd.idc == 1 || (sd.idc == 2 && nsn != sn) || self.slice_table[lt + w] == u32::MAX {
            return;
        }
        let t = self.type_of(xy);
        // (With `X` for all formats: the offset is 0 where it does not apply.)
        let qp = self.qp_of::<true>(xy);
        let qpc = sd.chroma_qp_offset.map(|o| self.chroma_qp::<true>(qp, o));
        let nz = self.nz_mask[xy] as u32;
        let left = [lt, lt + w];
        // Eight strengths, each for two luma rows of the macroblock.
        let mut bs = [0u8; 8];
        for (i, v) in bs.iter_mut().enumerate() {
            // Field macroblock: its upper half faces the top frame macroblock. Frame
            // macroblock: its even rows face the top field macroblock.
            let (j, lrow) = if field { (i >> 2, i & 3) } else { (i & 1, 2 * b + (i >> 2)) };
            let ln = left[j];
            *v = if (t | self.type_of(ln)) & MB_INTRA != 0 {
                4
            } else if (nz >> (4 * (i >> 1))) & 1 != 0 || (self.nz_mask[ln] as u32 >> (4 * lrow + 3)) & 1 != 0 {
                2
            } else {
                1
            };
        }
        let th =
            [self.edge_thresh::<true>(&sd, sn, qp, qpc, left[0]), self.edge_thresh::<true>(&sd, sn, qp, qpc, left[1])];
        // SAFETY: the rows are those of the current macroblock; the caller vouches for
        // the pointers in `m`.
        unsafe {
            // Chroma rows for a half of the macroblock.
            let crows = (self.mb_ch / 2) as isize;
            for (g, th) in th.iter().enumerate() {
                let (g_bs, y, c, ls, cs) = if field {
                    let h = g as isize;
                    (
                        [bs[4 * g], bs[4 * g + 1], bs[4 * g + 2], bs[4 * g + 3]],
                        m.y.offset(8 * h * m.ls),
                        [m.c[0].offset(crows * h * m.cs), m.c[1].offset(crows * h * m.cs)],
                        m.ls,
                        m.cs,
                    )
                } else {
                    let h = g as isize;
                    (
                        [bs[g], bs[2 + g], bs[4 + g], bs[6 + g]],
                        m.y.offset(h * m.ls),
                        [m.c[0].offset(h * m.cs), m.c[1].offset(h * m.cs)],
                        2 * m.ls,
                        2 * m.cs,
                    )
                };
                let depth = self.format.depth as u32;
                let half = self.mb_cw == 8;
                if self.px == 0 {
                    edge_rows::<u8>(y, ls, 2, false, g_bs, &th[0], depth);
                    edge_rows::<u8>(c[0], cs, crows as usize / 4, half, g_bs, &th[1], depth);
                    edge_rows::<u8>(c[1], cs, crows as usize / 4, half, g_bs, &th[2], depth);
                } else {
                    edge_rows::<u16>(y, ls, 2, false, g_bs, &th[0], depth);
                    edge_rows::<u16>(c[0], cs, crows as usize / 4, half, g_bs, &th[1], depth);
                    edge_rows::<u16>(c[1], cs, crows as usize / 4, half, g_bs, &th[2], depth);
                }
            }
        }
    }

    /// The top edge of a frame macroblock below a field macroblock pair: the even rows
    /// are filtered against the top field macroblock and the odd rows against the
    /// bottom field macroblock.
    #[cold]
    #[inline(never)]
    unsafe fn deblock_top_field_pair<const X: bool>(
        &self,
        m: &DbMb,
        sd: &SliceDeblock,
        sn: u32,
        qp: i32,
        qpc: [i32; 2],
    ) {
        let t = self.type_of(m.xy);
        let nz = self.nz_mask[m.xy] as u32;
        // (The other planes of 4:4:4 video get the filter of luma.)
        let half = self.mb_cw == 8;
        for j in 0..2usize {
            let n = m.top + j * self.mb_w;
            if self.slice_table[n] == u32::MAX {
                continue;
            }
            let bs = if (t | self.type_of(n)) & MB_INTRA != 0 {
                [3; 4]
            } else {
                let nnz = self.nz_mask[n] as u32;
                let mut bs = [1u8; 4];
                for (i, v) in bs.iter_mut().enumerate() {
                    if (nz >> i) & 1 != 0 || (nnz >> (12 + i)) & 1 != 0 {
                        *v = 2;
                    }
                }
                bs
            };
            let th = self.edge_thresh::<X>(sd, sn, qp, qpc, n);
            let j = j as isize;
            // SAFETY: rows of the current macroblock and of the pair above it.
            unsafe {
                self.filter(m.y.offset(j * m.ls), 2 * m.ls, false, 1, bs, &th[0]);
                self.filter(m.c[0].offset(j * m.cs), 2 * m.cs, half, 1, bs, &th[1]);
                self.filter(m.c[1].offset(j * m.cs), 2 * m.cs, half, 1, bs, &th[2]);
            }
        }
    }

    #[inline(always)]
    unsafe fn deblock_mb_impl<const X: bool>(&self, m: &DbMb) {
        let xy = m.xy;
        let sn = self.slice_table[xy];
        if sn == u32::MAX {
            return;
        }
        let sd = self.slices[sn as usize];
        if sd.idc == 1 {
            return;
        }
        let (ls, cs) = (m.ls, m.cs);
        // 4:4:4: the other planes are filtered like luma.
        let full = X && self.mb_cw == 16;
        let ylim = m.ylim;
        let (a_off, b_off) = (sd.alpha_offset as i32, sd.beta_offset as i32);
        // SAFETY: `xy` and its checked neighbours are inside the picture.
        unsafe {
            let t = *self.cur_mb_type.add(xy);
            let intra = t & MB_INTRA != 0;
            let qp = self.qp_of::<X>(xy);
            let nz = self.nz_mask[xy] as u32;
            let t8 = t & MB_T8X8 != 0;
            let y = m.y;
            let c = m.c;
            // The chroma QPs and the thresholds of the internal edges (luma, Cb, Cr): most
            // macroblocks of a P or B picture have no edge to filter and need neither.
            let mut known = None;
            macro_rules! inner {
                () => {
                    *known.get_or_insert_with(|| {
                        let qpc = sd.chroma_qp_offset.map(|o| self.chroma_qp::<X>(qp, o));
                        (qpc, [thresh(qp, a_off, b_off), thresh(qpc[0], a_off, b_off), thresh(qpc[1], a_off, b_off)])
                    })
                };
            }
            // Which internal edges can have differing motion.
            let uniform = t & MB_UNIFORM != 0;
            let (mv_v, mv_h): (u8, u8) = if intra || uniform {
                (0, 0)
            } else if t & MB_16X8 != 0 {
                (0, 0b100)
            } else if t & MB_8X16 != 0 {
                (0b100, 0)
            } else if t8 || (t & MB_DIRECT != 0 && self.direct_8x8_inference) {
                (0b100, 0b100)
            } else {
                (0b1110, 0b1110)
            };

            for dir in 0..2usize {
                let nxy = if dir == 0 { m.left } else { m.top };
                // The coefficient flags with bit `4 * edge + i` for block `i` along
                // edge `edge`, and the flags of that block or the one before it.
                let nzd = if dir == 0 { transpose4(nz) } else { nz };
                let nz_edges = nzd | nzd << 4;
                // The motion based strengths in the same order, computed when first needed.
                let mut motion = u32::MAX;
                macro_rules! motion {
                    () => {{
                        if motion == u32::MAX {
                            let other = if dir == 1 && m.top_mode != 0 { usize::MAX } else { nxy };
                            motion = self.motion_mask(xy, other, dir, ylim);
                        }
                        motion
                    }};
                }
                'mb_edge: {
                    if nxy == usize::MAX {
                        break 'mb_edge;
                    }
                    let nsn = self.slice_table[nxy];
                    if nsn == u32::MAX || (sd.idc == 2 && nsn != sn) {
                        break 'mb_edge;
                    }
                    if dir == 1 && m.top_mode == 2 {
                        self.deblock_top_field_pair::<X>(m, &sd, sn, qp, inner!().0);
                        break 'mb_edge;
                    }
                    let nt = *self.cur_mb_type.add(nxy);
                    let bs = if intra || nt & MB_INTRA != 0 {
                        if dir == 0 || m.top_intra == 4 {
                            Strength::Strong
                        } else {
                            Strength::Intra
                        }
                    } else {
                        let nnz = self.nz_mask[nxy] as u32;
                        let mixed = dir == 1 && m.top_mode == 1;
                        // With one motion per macroblock on both sides a single
                        // comparison covers the whole edge.
                        let whole = if mixed {
                            Some(1)
                        } else if uniform && nt & MB_UNIFORM != 0 {
                            Some(self.motion_bs(nxy, 0, xy, 0, ylim))
                        } else {
                            None
                        };
                        let nnzd = if dir == 0 { transpose4(nnz) } else { nnz };
                        let two = (nzd | nnzd >> 12) & 15;
                        let one = if let Some(m) = whole {
                            m as u32 * 15
                        } else if two != 15 {
                            motion!() & 15
                        } else {
                            0
                        };
                        if two | one == 0 {
                            break 'mb_edge;
                        }
                        Strength::Sets(two, one)
                    };
                    let (qpc, inner) = inner!();
                    let nqp = self.qp_of::<X>(nxy);
                    let noff = if nsn == sn { sd.chroma_qp_offset } else { self.slices[nsn as usize].chroma_qp_offset };
                    let th = if nqp == qp && noff == sd.chroma_qp_offset {
                        inner
                    } else {
                        [
                            thresh((qp + nqp + 1) >> 1, a_off, b_off),
                            thresh((qpc[0] + self.chroma_qp::<X>(nqp, noff[0]) + 1) >> 1, a_off, b_off),
                            thresh((qpc[1] + self.chroma_qp::<X>(nqp, noff[1]) + 1) >> 1, a_off, b_off),
                        ]
                    };
                    let c_same = same_offsets(&sd.chroma_qp_offset) && same_offsets(&noff);
                    if full {
                        self.filter_full(y, c, ls, dir, bs, &th);
                    } else {
                        self.filter_edge(y, c, ls, cs, true, dir, bs, &th, c_same);
                    }
                }
                let mv_edges = if dir == 0 { mv_v } else { mv_h };
                if !intra && nz == 0 && mv_edges == 0 {
                    continue;
                }
                // Across the rows of 4:2:2 every edge of luma has one of chroma at the same
                // height, also where the luma transform is 8x8.
                let tall = X && !full && dir == 1 && self.mb_ch == 16;
                for edge in 1..4usize {
                    let luma = !(t8 && edge != 2);
                    if !luma && !tall {
                        continue;
                    }
                    let bs = if intra {
                        Strength::Intra
                    } else {
                        let check_mv = mv_edges & (1 << edge) != 0;
                        let two = (nz_edges >> (4 * edge)) & 15;
                        let one = if check_mv && two != 15 { (motion!() >> (4 * edge)) & 15 } else { 0 };
                        if two | one == 0 {
                            continue;
                        }
                        Strength::Sets(two, one)
                    };
                    let inner = inner!().1;
                    let step = 4 * edge as isize;
                    let y = if dir == 1 {
                        y.offset(step * ls)
                    } else if X {
                        y.offset(step << self.px)
                    } else {
                        y.offset(step)
                    };
                    let c_same = same_offsets(&sd.chroma_qp_offset);
                    if full {
                        let by = if dir == 1 { step * ls } else { step << self.px };
                        self.filter_full(y, c.map(|p| p.wrapping_offset(by)), ls, dir, bs, &inner);
                        continue;
                    }
                    if tall {
                        let c = c.map(|p| p.wrapping_offset(step * cs));
                        self.filter_tall(y, c, ls, cs, luma, bs, &inner, c_same);
                        continue;
                    }
                    let half = if dir == 1 {
                        4 * cs
                    } else if X {
                        4 << self.px
                    } else {
                        4
                    };
                    // (Edge 2 of luma is edge 1 of the two of chroma.)
                    let c = c.map(|p| p.wrapping_offset(half));
                    self.filter_edge(y, c, ls, cs, edge == 2, dir, bs, &inner, c_same);
                }
            }
        }
    }
}

/// Filter a vertical edge over four groups of `rows` sample rows, group `i` with
/// strength `bs[i]` (all 4, or all below 4). `pix` is the first sample right of the edge.
///
/// # Safety
/// `4 * rows` rows at `stride`, three samples (chroma: two) to either side of the edge,
/// must be writable.
unsafe fn edge_rows<P: Px>(
    pix: *mut u8,
    stride: isize,
    rows: usize,
    chroma: bool,
    bs: [u8; 4],
    th: &Thresh,
    depth: u32,
) {
    if th.alpha == 0 || th.beta == 0 {
        return;
    }
    let up = depth - 8;
    let (alpha, beta) = (th.alpha << up, th.beta << up);
    let clip = |v: i32| P::of(v.max(0).min((1 << depth) - 1));
    for (g, &b) in bs.iter().enumerate() {
        let tc0 = th.tc[b as usize & 3] as i32;
        if b < 4 && tc0 < 0 {
            continue;
        }
        let tc0 = tc0 << up;
        for r in 0..rows {
            // SAFETY: guaranteed by the caller.
            unsafe {
                let p = pix.offset((g * rows + r) as isize * stride) as *mut P;
                let at = |o: isize| (*p.offset(o)).v();
                let (p0, p1, q0, q1) = (at(-1), at(-2), at(0), at(1));
                if (p0 - q0).abs() >= alpha || (p1 - p0).abs() >= beta || (q1 - q0).abs() >= beta {
                    continue;
                }
                if chroma {
                    if b == 4 {
                        *p.offset(-1) = P::of((2 * p1 + p0 + q1 + 2) >> 2);
                        *p = P::of((2 * q1 + q0 + p1 + 2) >> 2);
                    } else {
                        let tc = tc0 + 1;
                        let d = ((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
                        *p.offset(-1) = clip(p0 + d);
                        *p = clip(q0 - d);
                    }
                    continue;
                }
                let (p2, q2) = (at(-3), at(2));
                if b == 4 {
                    if (p0 - q0).abs() < (alpha >> 2) + 2 {
                        if (p2 - p0).abs() < beta {
                            let p3 = at(-4);
                            *p.offset(-1) = P::of((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3);
                            *p.offset(-2) = P::of((p2 + p1 + p0 + q0 + 2) >> 2);
                            *p.offset(-3) = P::of((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3);
                        } else {
                            *p.offset(-1) = P::of((2 * p1 + p0 + q1 + 2) >> 2);
                        }
                        if (q2 - q0).abs() < beta {
                            let q3 = at(3);
                            *p = P::of((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3);
                            *p.offset(1) = P::of((p0 + q0 + q1 + q2 + 2) >> 2);
                            *p.offset(2) = P::of((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3);
                        } else {
                            *p = P::of((2 * q1 + q0 + p1 + 2) >> 2);
                        }
                    } else {
                        *p.offset(-1) = P::of((2 * p1 + p0 + q1 + 2) >> 2);
                        *p = P::of((2 * q1 + q0 + p1 + 2) >> 2);
                    }
                } else {
                    let mut tc = tc0;
                    if (p2 - p0).abs() < beta {
                        if tc0 != 0 {
                            *p.offset(-2) = P::of(p1 + ((p2 + ((p0 + q0 + 1) >> 1) - 2 * p1) >> 1).clamp(-tc0, tc0));
                        }
                        tc += 1;
                    }
                    if (q2 - q0).abs() < beta {
                        if tc0 != 0 {
                            *p.offset(1) = P::of(q1 + ((q2 + ((p0 + q0 + 1) >> 1) - 2 * q1) >> 1).clamp(-tc0, tc0));
                        }
                        tc += 1;
                    }
                    let d = ((((q0 - p0) << 2) + (p1 - q1) + 4) >> 3).clamp(-tc, tc);
                    *p.offset(-1) = clip(p0 + d);
                    *p = clip(q0 - d);
                }
            }
        }
    }
}

/// Filter thresholds for one average QP: alpha, beta and the tC0 row (indexed by bS).
#[derive(Clone, Copy)]
struct Thresh {
    alpha: i32,
    beta: i32,
    tc: [i8; 4],
}

#[inline(always)]
fn thresh(qp: i32, a_off: i32, b_off: i32) -> Thresh {
    let ia = (qp + a_off).max(0).min(51) as usize;
    let ib = (qp + b_off).max(0).min(51) as usize;
    Thresh { alpha: ALPHA[ia] as i32, beta: BETA[ib] as i32, tc: TC0[ia] }
}

/// Cb and Cr have the same quantiser offset, and with it the same thresholds.
#[inline(always)]
fn same_offsets(o: &[i8; 2]) -> bool {
    o[0] == o[1]
}

#[inline(always)]
fn chroma_qp(qp: i32, offset: i8) -> i32 {
    CHROMA_QP[(qp + offset as i32).max(0).min(51) as usize] as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transpose4_swaps_rows_and_columns() {
        for r in 0..4 {
            for c in 0..4 {
                assert_eq!(transpose4(1 << (4 * r + c)), 1 << (4 * c + r));
            }
        }
        assert_eq!(transpose4(0xffff), 0xffff);
    }

    #[test]
    fn clip_values_from_strengths() {
        let tc = [-1i8, 5, 7, 11];
        for two in 0..16u32 {
            for one in 0..16u32 {
                let want: [i8; 4] =
                    std::array::from_fn(|i| tc[if two >> i & 1 != 0 { 2 } else { (one >> i & 1) as usize }]);
                assert_eq!(clip_word(Strength::Sets(two, one), &tc).to_le_bytes().map(|b| b as i8), want);
            }
        }
        assert_eq!(clip_word(Strength::Intra, &tc).to_le_bytes(), [11; 4]);
    }

    /// `far_sets` against the comparison written out block by block.
    #[test]
    fn far_sets_match_scalar() {
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for round in 0..2000 {
            let mut mv = [[Mv::ZERO; 16]; 4];
            for m in mv.iter_mut().flatten() {
                let v = next();
                // Mostly small differences around the thresholds, sometimes extremes.
                *m = if round % 50 == 0 {
                    Mv { x: v as i16, y: (v >> 16) as i16 }
                } else {
                    Mv { x: (v % 9) as i16 - 4, y: ((v >> 8) % 9) as i16 - 4 }
                };
            }
            let q = [mv[0].as_ptr(), mv[1].as_ptr()];
            for with_p in [false, true] {
                let p = if with_p { [mv[2].as_ptr(), mv[3].as_ptr()] } else { [std::ptr::null(); 2] };
                for dir in 0..2usize {
                    for ylim in [2, 4] {
                        // SAFETY: the pointers are to arrays of 16 vectors.
                        let (same, cross) = unsafe { far_sets::<false>(q, p, dir, ylim) };
                        // SAFETY: as above.
                        let (one, _) = unsafe { far_sets::<true>(q, p, dir, ylim) };
                        let (across, along) = if dir == 0 { (1usize, 4usize) } else { (4, 1) };
                        for edge in 0..4 {
                            for i in 0..4 {
                                let bq = i * along + edge * across;
                                let at = |l: usize| {
                                    if edge > 0 {
                                        mv[l][bq - across]
                                    } else if with_p {
                                        mv[2 + l][bq + 3 * across]
                                    } else {
                                        mv[l][bq]
                                    }
                                };
                                let (pa, pb, qa, qb) = (at(0), at(1), mv[0][bq], mv[1][bq]);
                                let bit = 4 * edge + i;
                                let s = mv_far(pa, qa, ylim) || mv_far(pb, qb, ylim);
                                assert_eq!(
                                    (one >> bit) & 1,
                                    mv_far(pa, qa, ylim) as u32,
                                    "list 0, dir {dir} edge {edge} block {i}"
                                );
                                let x = mv_far(pa, qb, ylim) || mv_far(pb, qa, ylim);
                                assert_eq!((same >> bit) & 1, s as u32, "same, dir {dir} edge {edge} block {i}");
                                assert_eq!((cross >> bit) & 1, x as u32, "cross, dir {dir} edge {edge} block {i}");
                            }
                        }
                    }
                }
            }
        }
    }
}
