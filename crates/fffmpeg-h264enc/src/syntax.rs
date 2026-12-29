//! Macroblock layer syntax (ITU-T H.264 clause 7.3.5) for both entropy coders.
use crate::bits::BitWriter;
use crate::cabac::BinSink;
use crate::mbenc::{SLICE_B, SLICE_I, SLICE_P};
use crate::state::*;
use fffmpeg_h264::tables::{BLK_XY, GOLOMB_CBP_INTER, GOLOMB_CBP_INTRA, LAST_CTX_8X8, SIG_CTX_8X8};
use fffmpeg_h264::vlc::{
    CHROMA422_DC_TOKEN_BITS, CHROMA422_DC_TOKEN_LEN, CHROMA422_DC_TOTAL_ZEROS_BITS, CHROMA422_DC_TOTAL_ZEROS_LEN,
    CHROMA_DC_TOKEN_BITS, CHROMA_DC_TOKEN_LEN, CHROMA_DC_TOTAL_ZEROS_BITS, CHROMA_DC_TOTAL_ZEROS_LEN, COEFF_TOKEN_BITS,
    COEFF_TOKEN_LEN, RUN_BITS, RUN_LEN, TOTAL_ZEROS_BITS, TOTAL_ZEROS_LEN,
};

/// Slice-level facts the macroblock syntax depends on.
#[derive(Clone, Copy)]
pub struct SliceEnv {
    pub slice_type: u8,
    /// `num_ref_idx_active` per list.
    pub num_ref: [u32; 2],
    /// `transform_8x8_mode_flag` of the PPS.
    pub t8x8: bool,
}

/// `mb_type` of B macroblocks with two partitions, by `pred0 * 3 + pred1` (16x8; 8x16 is one more).
static B_TYPE_2PART: [u8; 9] = [4, 8, 12, 10, 6, 14, 16, 18, 20];

fn cbp_codes() -> &'static [[u8; 48]; 2] {
    static T: std::sync::OnceLock<[[u8; 48]; 2]> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let mut t = [[0u8; 48]; 2];
        for i in 0..48 {
            t[0][GOLOMB_CBP_INTRA[i] as usize] = i as u8;
            t[1][GOLOMB_CBP_INTER[i] as usize] = i as u8;
        }
        t
    })
}

/// `mb_type` value of a non-skipped macroblock as the bitstream numbers it within its
/// own slice type table (without the intra offset of P / B slices).
fn i16_type(md: &MbData) -> u32 {
    1 + md.i16_mode as u32 + 4 * (md.cbp >> 4) as u32 + if md.cbp & 15 != 0 { 12 } else { 0 }
}

fn b_mb_type(md: &MbData) -> u32 {
    match (md.class, md.part) {
        (DIRECT, _) => 0,
        (_, PART_16X16) => 1 + md.pred[0] as u32,
        (_, PART_8X8) => 22,
        (_, part) => B_TYPE_2PART[(md.pred[0] * 3 + md.pred[1]) as usize] as u32 + (part == PART_8X16) as u32,
    }
}

/// Number of partitions carrying motion syntax.
#[inline(always)]
fn num_parts(part: u8) -> usize {
    match part {
        PART_16X16 => 1,
        PART_8X8 => 4,
        _ => 2,
    }
}

#[inline(always)]
fn uses_list(pred: u8, list: usize) -> bool {
    pred == PRED_BI || pred as usize == list
}

/// Top-left 4x4 block (x, y within the macroblock) and width in 4x4 blocks of a partition.
#[inline(always)]
pub fn part_geom(part: u8, i: usize) -> (usize, usize, usize, usize) {
    match part {
        PART_16X16 => (0, 0, 4, 4),
        PART_16X8 => (0, 2 * i, 4, 2),
        PART_8X16 => (2 * i, 0, 2, 4),
        _ => (2 * (i & 1), 2 * (i >> 1), 2, 2),
    }
}

// ----------------------------------------------------------------------------------
// CAVLC
// ----------------------------------------------------------------------------------

#[inline(always)]
fn nc_of(a: u8, b: u8) -> i32 {
    match (a & 0x80 == 0, b & 0x80 == 0) {
        (true, true) => (a as i32 + b as i32 + 1) >> 1,
        (true, false) => a as i32,
        (false, true) => b as i32,
        _ => 0,
    }
}

/// `level_prefix` 15 and more: what is left of a level code after the shorter ones.
#[inline(always)]
fn escape(w: &mut BitWriter, rest: u32) {
    if rest < 1 << 12 {
        return w.put(28, 1 << 12 | rest);
    }
    // Every more bit of the prefix is one more of the suffix (High 10 and above only).
    let (mut len, mut from) = (13, 1 << 12);
    while rest - from >= 1 << len {
        from += 1 << len;
        len += 1;
    }
    w.put(len, 0);
    w.put(4 + len, 1 << len | (rest - from));
}

/// Write one residual block: the levels from `first` on, of `max`, in scan order (those
/// before and after are ignored). `nc` selects the coefficient token table; -1 = chroma DC
/// (`max` is 4, or 8 with 4:2:2).
pub fn cavlc_block(w: &mut BitWriter, levels: &[i16; 16], first: usize, max: usize, nc: i32) {
    debug_assert!(first + max <= 16);
    let mut mask = (crate::pixel::nonzero16(levels) >> first) & ((1 << max) - 1);
    let n = mask.count_ones() as usize;
    // The levels from the highest frequency down, and the zeros before each of them.
    let mut lv = [0i32; 16];
    let mut runs = [0u8; 16];
    let mut last = 31 - (mask | 1).leading_zeros();
    let tz = last as usize + 1 - n.max(1);
    for i in 0..n {
        lv[i & 15] = levels[(first + last as usize) & 15] as i32;
        mask &= !(1 << last);
        let next = 31 - (mask | 1).leading_zeros();
        runs[i & 15] = (last - next).wrapping_sub(1) as u8;
        last = next;
    }
    let mut t1 = 0usize;
    let mut signs = 0;
    while t1 < n.min(3) && lv[t1].abs() == 1 {
        signs = signs << 1 | (lv[t1] < 0) as u32;
        t1 += 1;
    }
    let ti = 4 * n + t1;
    let (len, bits) = if nc < 0 && max == 8 {
        (CHROMA422_DC_TOKEN_LEN[ti], CHROMA422_DC_TOKEN_BITS[ti])
    } else if nc < 0 {
        (CHROMA_DC_TOKEN_LEN[ti], CHROMA_DC_TOKEN_BITS[ti])
    } else {
        let tab = match nc {
            0..=1 => 0,
            2..=3 => 1,
            4..=7 => 2,
            _ => 3,
        };
        (COEFF_TOKEN_LEN[tab][ti], COEFF_TOKEN_BITS[tab][ti])
    };
    w.put(len as u32 + t1 as u32, (bits as u32) << t1 | signs);
    if n == 0 {
        return;
    }
    let mut suffix_len = if n > 10 && t1 < 3 { 1u32 } else { 0 };
    for (i, &l) in lv[..n].iter().enumerate().skip(t1) {
        let mut code = if l > 0 { 2 * l - 2 } else { -2 * l - 1 } as u32;
        if i == t1 && t1 < 3 {
            code -= 2;
        }
        if suffix_len == 0 {
            if code < 14 {
                w.put(code + 1, 1);
            } else if code < 30 {
                w.put(19, 1 << 4 | (code - 14));
            } else {
                escape(w, code - 30);
            }
            suffix_len = 1;
        } else if (code >> suffix_len) < 15 {
            w.put((code >> suffix_len) + 1 + suffix_len, 1 << suffix_len | (code & ((1 << suffix_len) - 1)));
        } else {
            escape(w, code - (15 << suffix_len));
        }
        if l.unsigned_abs() > (3 << (suffix_len - 1)) && suffix_len < 6 {
            suffix_len += 1;
        }
    }
    // All the zeros fit: at most 9 bits for their number, 3 for each run, and 8 more for
    // long ones.
    let (mut len, mut bits) = (0u32, 0u64);
    let mut add = |n: u8, v: u8| {
        len += n as u32;
        bits = bits << n | v as u64;
    };
    if n < max {
        if nc < 0 && max == 8 {
            add(CHROMA422_DC_TOTAL_ZEROS_LEN[n - 1][tz], CHROMA422_DC_TOTAL_ZEROS_BITS[n - 1][tz]);
        } else if nc < 0 {
            add(CHROMA_DC_TOTAL_ZEROS_LEN[n - 1][tz], CHROMA_DC_TOTAL_ZEROS_BITS[n - 1][tz]);
        } else {
            add(TOTAL_ZEROS_LEN[n - 1][tz], TOTAL_ZEROS_BITS[n - 1][tz]);
        }
    }
    let mut left = tz;
    for &run in &runs[..n - 1] {
        if left == 0 {
            break;
        }
        let (t, run) = (left.min(7) - 1, run as usize);
        add(RUN_LEN[t][run], RUN_BITS[t][run]);
        left -= run;
    }
    if len > 32 {
        w.put(len - 32, (bits >> 32) as u32);
        len = 32;
    }
    w.put(len, bits as u32);
}

/// Write the macroblock layer of a non-skipped macroblock with CAVLC.
/// `qp_delta` is only written when the macroblock carries it.
pub fn write_mb_cavlc(
    w: &mut BitWriter,
    st: &MbState,
    md: &MbData,
    mbx: usize,
    mby: usize,
    env: &SliceEnv,
    qp_delta: i32,
) {
    let g = st.g;
    let intra_off = match env.slice_type {
        SLICE_I => 0,
        SLICE_P => 5,
        _ => 23,
    };
    match md.class {
        I4X4 | I8X8 => {
            w.ue(intra_off);
            if env.t8x8 {
                w.put1(md.t8x8);
            }
            let n = if md.class == I8X8 { 4 } else { 16 };
            for &m in &md.imode[..n] {
                if m < 0 {
                    w.put(1, 1);
                } else {
                    w.put(4, m as u32);
                }
            }
            w.ue(md.chroma_mode as u32);
        }
        I16X16 => {
            w.ue(intra_off + i16_type(md));
            w.ue(md.chroma_mode as u32);
        }
        _ => {
            if env.slice_type == SLICE_P {
                w.ue(md.part as u32);
            } else {
                w.ue(b_mb_type(md));
            }
            if md.class == INTER {
                let np = num_parts(md.part);
                if md.part == PART_8X8 {
                    for i in 0..4 {
                        // 8x8 sub-macroblocks only: P_L0_8x8, B_Direct_8x8, or the list(s).
                        w.ue(if env.slice_type == SLICE_P || md.pred[i] == PRED_DIRECT {
                            0
                        } else {
                            1 + md.pred[i] as u32
                        });
                    }
                }
                for list in 0..2 {
                    if env.num_ref[list] > 1 {
                        for i in 0..np {
                            if md.pred[i] != PRED_DIRECT && uses_list(md.pred[i], list) {
                                w.te(env.num_ref[list] - 1, md.ref_idx[list][i] as u32);
                            }
                        }
                    }
                }
                for list in 0..2 {
                    for i in 0..np {
                        if md.pred[i] != PRED_DIRECT && uses_list(md.pred[i], list) {
                            w.se(md.mvd[list][i][0] as i32);
                            w.se(md.mvd[list][i][1] as i32);
                        }
                    }
                }
            }
        }
    }
    if md.class != I16X16 {
        w.ue(cbp_codes()[!is_intra(md.class) as usize][md.cbp as usize] as u32);
        if md.cbp & 15 != 0 && env.t8x8 && !is_intra(md.class) {
            w.put1(md.t8x8);
        }
    }
    if !md.has_qp_delta() {
        return;
    }
    w.se(qp_delta);

    let (bx0, by0) = (mbx * 4, mby * 4);
    let nc_luma = |x: usize, y: usize| {
        let idx = g.b4(bx0 + x, by0 + y);
        nc_of(st.nnz.get(idx - 1), st.nnz.get(idx - g.s4))
    };
    if md.class == I16X16 {
        cavlc_block(w, &md.luma_dc, 0, 16, nc_luma(0, 0));
    }
    let luma = md.luma.as_chunks::<16>().0;
    for b8 in 0..4 {
        if md.cbp & (1 << b8) == 0 {
            continue;
        }
        for k in 0..4 {
            let z = 4 * b8 + k;
            let nc = nc_luma(BLK_XY[z].0 as usize, BLK_XY[z].1 as usize);
            if md.class == I16X16 {
                cavlc_block(w, &luma[z], 1, 15, nc);
            } else if md.t8x8 {
                let mut t = [0i16; 16];
                for (i, v) in t.iter_mut().enumerate() {
                    *v = md.luma[64 * b8 + 4 * i + k];
                }
                cavlc_block(w, &t, 0, 16, nc);
            } else {
                cavlc_block(w, &luma[z], 0, 16, nc);
            }
        }
    }
    let cc = md.cbp >> 4;
    if cc != 0 {
        for pl in 0..2 {
            let mut t = [0; 16];
            t[..8].copy_from_slice(&md.chroma_dc[pl]);
            cavlc_block(w, &t, 0, 2 * g.c4, -1);
        }
        if cc == 2 {
            for pl in 0..2 {
                for b in 0..2 * g.c4 {
                    let idx = g.chroma(mbx, mby, b);
                    let nc = nc_of(st.nnzc[pl].get(idx - 1), st.nnzc[pl].get(idx - g.s8));
                    cavlc_block(w, &md.chroma_ac[pl][b], 1, 15, nc);
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------------
// CABAC
// ----------------------------------------------------------------------------------

static CBF_BASE: [usize; 5] = [85, 89, 93, 97, 101];
pub(crate) static SIG_BASE: [usize; 6] = [105, 120, 134, 149, 152, 402];
pub(crate) static LAST_BASE: [usize; 6] = [166, 181, 195, 210, 213, 417];
pub(crate) static ABS_BASE: [usize; 6] = [227, 237, 247, 257, 266, 426];

/// Significance map and levels of one block (levels in scan order; at least one is non-zero).
/// Categories: 0 Intra16x16 DC, 1 Intra16x16 AC, 2 luma 4x4, 3 chroma DC, 4 chroma AC, 5 luma 8x8.
pub fn cabac_block<S: BinSink>(s: &mut S, cat: usize, levels: &[i16]) {
    if levels.len() <= 16 {
        cabac_block_n::<S, 16>(s, cat, levels)
    } else {
        cabac_block_n::<S, 64>(s, cat, levels)
    }
}

/// [`cabac_block`] for blocks of at most `N` levels.
#[inline(always)]
fn cabac_block_n<S: BinSink, const N: usize>(s: &mut S, cat: usize, levels: &[i16]) {
    let max = levels.len();
    let mut last = max - 1;
    while levels[last] == 0 {
        last -= 1;
    }
    let (sig, lastb) = (SIG_BASE[cat], LAST_BASE[cat]);
    // The contexts of a chroma DC position: those of 4:2:2 share them in pairs.
    let dc8 = |i: usize| if cat == 3 && max == 8 { (i / 2).min(2) } else { i };
    // The non-zero levels, in scan order.
    let mut nzl = [0i16; N];
    let mut n = 0;
    for (i, &l) in levels[..last].iter().enumerate() {
        let (cs, cl) = if cat == 5 {
            (sig + SIG_CTX_8X8[i] as usize, lastb + LAST_CTX_8X8[i] as usize)
        } else {
            (sig + dc8(i), lastb + dc8(i))
        };
        let nz = l != 0;
        s.bin(cs, nz as u32);
        if nz {
            nzl[n] = l;
            n += 1;
            s.bin(cl, 0);
        }
    }
    nzl[n] = levels[last];
    n += 1;
    // The last position of the block is implied.
    if last != max - 1 {
        let (cs, cl) = if cat == 5 {
            (sig + SIG_CTX_8X8[last] as usize, lastb + LAST_CTX_8X8[last] as usize)
        } else {
            (sig + dc8(last), lastb + dc8(last))
        };
        s.bin(cs, 1);
        s.bin(cl, 1);
    }
    let abs = ABS_BASE[cat];
    let gt1_max = if cat == 3 { 3 } else { 4 };
    let (mut eq1, mut gt1) = (0usize, 0usize);
    for &l in nzl[..n].iter().rev() {
        let a = l.unsigned_abs() as u32;
        let c1 = abs + if gt1 != 0 { 0 } else { (1 + eq1).min(4) };
        if a == 1 {
            s.bin(c1, 0);
            eq1 += 1;
        } else {
            s.bin(c1, 1);
            let c2 = abs + 5 + gt1.min(gt1_max);
            let ones = (a - 2).min(13);
            for _ in 0..ones {
                s.bin(c2, 1);
            }
            if a < 15 {
                s.bin(c2, 0);
            } else {
                s.bypass_eg(a - 15, 0);
            }
            gt1 += 1;
        }
        s.bypass((l < 0) as u32);
    }
}

fn cabac_intra_type<S: BinSink>(s: &mut S, md: &MbData, base: usize, intra_slice: bool, first_ctx: usize) {
    if md.class != I16X16 {
        s.bin(first_ctx, 0);
        return;
    }
    s.bin(first_ctx, 1);
    s.terminate(0);
    let o = if intra_slice { base + 2 } else { base };
    let i = intra_slice as usize;
    s.bin(o + 1, (md.cbp & 15 != 0) as u32);
    let cc = md.cbp >> 4;
    s.bin(o + 2, (cc != 0) as u32);
    if cc != 0 {
        s.bin(o + 2 + i, (cc == 2) as u32);
    }
    s.bin(o + 3 + i, (md.i16_mode >> 1) as u32);
    s.bin(o + 3 + 2 * i, (md.i16_mode & 1) as u32);
}

fn cabac_mvd_comp<S: BinSink>(s: &mut S, base: usize, sum: u32, v: i32) {
    let inc = if sum < 3 {
        0
    } else if sum > 32 {
        2
    } else {
        1
    };
    let a = v.unsigned_abs();
    if a == 0 {
        s.bin(base + inc, 0);
        return;
    }
    s.bin(base + inc, 1);
    // Bins 1..8 of the unary prefix (cut off at 9).
    const CTX: [usize; 9] = [0, 3, 4, 5, 6, 6, 6, 6, 6];
    for i in 1..a.min(9) as usize {
        s.bin(base + CTX[i], 1);
    }
    if a < 9 {
        s.bin(base + CTX[a as usize], 0);
    } else {
        s.bypass_eg(a - 9, 3);
    }
    s.bypass((v < 0) as u32);
}

/// State the CABAC macroblock writer carries from one macroblock to the next.
#[derive(Clone, Copy, Default)]
pub struct CabacMbState {
    /// The previous macroblock in decoding order had a non-zero `mb_qp_delta`.
    pub last_dqp: bool,
}

/// Write one macroblock with CABAC, starting with `mb_skip_flag` in P / B slices.
/// The end-of-slice bin is the caller's.
pub fn write_mb_cabac<S: BinSink>(
    s: &mut S,
    st: &MbState,
    md: &MbData,
    mbx: usize,
    mby: usize,
    env: &SliceEnv,
    qp_delta: i32,
    cs: &mut CabacMbState,
) {
    let g = st.g;
    let mbi = g.mb(mbx, mby);
    let (lc, tc) = (st.class.get(mbi - 1), st.class.get(mbi - g.smb));
    let avail = |c: u8| c != UNAVAIL;
    if env.slice_type != SLICE_I {
        let inc = (avail(lc) && lc != SKIP) as usize + (avail(tc) && tc != SKIP) as usize;
        let base = if env.slice_type == SLICE_B { 24 } else { 11 };
        s.bin(base + inc, (md.class == SKIP) as u32);
        if md.class == SKIP {
            cs.last_dqp = false;
            return;
        }
    }
    let intra = is_intra(md.class);
    // ---- mb_type
    match env.slice_type {
        SLICE_I => {
            let nxn = |c: u8| c == I4X4 || c == I8X8;
            let inc = (avail(lc) && !nxn(lc)) as usize + (avail(tc) && !nxn(tc)) as usize;
            cabac_intra_type(s, md, 3, true, 3 + inc);
        }
        SLICE_P => {
            if intra {
                s.bin(14, 1);
                cabac_intra_type(s, md, 17, false, 17);
            } else {
                s.bin(14, 0);
                match md.part {
                    PART_16X16 => {
                        s.bin(15, 0);
                        s.bin(16, 0);
                    }
                    PART_8X8 => {
                        s.bin(15, 0);
                        s.bin(16, 1);
                    }
                    PART_16X8 => {
                        s.bin(15, 1);
                        s.bin(17, 1);
                    }
                    _ => {
                        s.bin(15, 1);
                        s.bin(17, 0);
                    }
                }
            }
        }
        _ => {
            let nd = |c: u8| avail(c) && c != SKIP && c != DIRECT;
            let inc = nd(lc) as usize + nd(tc) as usize;
            let t = if intra { 99 } else { b_mb_type(md) };
            if t == 0 {
                s.bin(27 + inc, 0);
            } else {
                s.bin(27 + inc, 1);
                if t <= 2 {
                    s.bin(30, 0);
                    s.bin(32, t - 1);
                } else {
                    s.bin(30, 1);
                    // Four bits (first with its own context), for some types a fifth.
                    let (bits, extra) = match t {
                        3..=10 => (t - 3, None),
                        11 => (14, None),
                        22 => (15, None),
                        99 => (13, None),
                        _ => ((t + 4) >> 1, Some((t + 4) & 1)),
                    };
                    s.bin(31, (bits >> 3) & 1);
                    s.bin(32, (bits >> 2) & 1);
                    s.bin(32, (bits >> 1) & 1);
                    s.bin(32, bits & 1);
                    if let Some(e) = extra {
                        s.bin(32, e);
                    }
                    if intra {
                        cabac_intra_type(s, md, 32, false, 32);
                    }
                }
            }
        }
    }
    // ---- prediction
    if intra {
        if md.class != I16X16 {
            if env.t8x8 {
                let inc = st.t8x8.get(mbi - 1) as usize + st.t8x8.get(mbi - g.smb) as usize;
                s.bin(399 + inc, md.t8x8 as u32);
            }
            let n = if md.class == I8X8 { 4 } else { 16 };
            for &m in &md.imode[..n] {
                if m < 0 {
                    s.bin(68, 1);
                } else {
                    s.bin(68, 0);
                    s.bin(69, (m & 1) as u32);
                    s.bin(69, ((m >> 1) & 1) as u32);
                    s.bin(69, ((m >> 2) & 1) as u32);
                }
            }
        }
        let inc = (avail(lc) && is_intra(lc) && st.chroma_mode.get(mbi - 1) != 0) as usize
            + (avail(tc) && is_intra(tc) && st.chroma_mode.get(mbi - g.smb) != 0) as usize;
        let m = md.chroma_mode;
        s.bin(64 + inc, (m != 0) as u32);
        if m != 0 {
            s.bin(67, (m != 1) as u32);
            if m != 1 {
                s.bin(67, (m != 2) as u32);
            }
        }
    } else if md.class == INTER {
        let np = num_parts(md.part);
        if md.part == PART_8X8 {
            for i in 0..4 {
                if env.slice_type == SLICE_P {
                    s.bin(21, 1);
                } else {
                    match md.pred[i] {
                        PRED_DIRECT => s.bin(36, 0),
                        PRED_BI => {
                            s.bin(36, 1);
                            s.bin(37, 1);
                            s.bin(38, 0);
                            s.bin(39, 0);
                            s.bin(39, 0);
                        }
                        p => {
                            s.bin(36, 1);
                            s.bin(37, 0);
                            s.bin(39, p as u32);
                        }
                    }
                }
            }
        }
        for list in 0..2 {
            if env.num_ref[list] > 1 {
                for i in 0..np {
                    if md.pred[i] == PRED_DIRECT || !uses_list(md.pred[i], list) {
                        continue;
                    }
                    let (x, y, _, _) = part_geom(md.part, i);
                    let i8 = g.b8(mbx * 2 + x / 2, mby * 2 + y / 2);
                    let ra = st.refi[list].get(i8 - 1) > 0 && st.direct8.get(i8 - 1) == 0;
                    let rb = st.refi[list].get(i8 - g.s8) > 0 && st.direct8.get(i8 - g.s8) == 0;
                    let r = md.ref_idx[list][i];
                    let mut ctx = 54 + ra as usize + 2 * rb as usize;
                    for k in 0..r {
                        s.bin(ctx, 1);
                        ctx = if k == 0 { 58 } else { 59 };
                    }
                    s.bin(ctx, 0);
                }
            }
        }
        for list in 0..2 {
            for i in 0..np {
                if md.pred[i] == PRED_DIRECT || !uses_list(md.pred[i], list) {
                    continue;
                }
                let (x, y, _, _) = part_geom(md.part, i);
                let i4 = g.b4(mbx * 4 + x, mby * 4 + y);
                let (a, b) = (st.mvd[list].get(i4 - 1), st.mvd[list].get(i4 - g.s4));
                cabac_mvd_comp(s, 40, a[0] as u32 + b[0] as u32, md.mvd[list][i][0] as i32);
                cabac_mvd_comp(s, 47, a[1] as u32 + b[1] as u32, md.mvd[list][i][1] as i32);
            }
        }
    }
    // ---- coded block pattern
    if md.class != I16X16 {
        let (lcbp, tcbp) = (st.cbp.get(mbi - 1) as u32, st.cbp.get(mbi - g.smb) as u32);
        let cbp = md.cbp as u32;
        let zero = |c: u32, bit: u32| ((c >> bit) & 1) ^ 1;
        s.bin(73 + (zero(lcbp, 1) + 2 * zero(tcbp, 2)) as usize, cbp & 1);
        s.bin(73 + (zero(cbp, 0) + 2 * zero(tcbp, 3)) as usize, (cbp >> 1) & 1);
        s.bin(73 + (zero(lcbp, 3) + 2 * zero(cbp, 0)) as usize, (cbp >> 2) & 1);
        s.bin(73 + (zero(cbp, 2) + 2 * zero(cbp, 1)) as usize, (cbp >> 3) & 1);
        let ca = if avail(lc) { (lcbp >> 4) & 3 } else { 0 };
        let cb = if avail(tc) { (tcbp >> 4) & 3 } else { 0 };
        let cc = cbp >> 4;
        s.bin(77 + (ca != 0) as usize + 2 * (cb != 0) as usize, (cc != 0) as u32);
        if cc != 0 {
            s.bin(77 + 4 + (ca == 2) as usize + 2 * (cb == 2) as usize, (cc == 2) as u32);
        }
        if md.cbp & 15 != 0 && env.t8x8 && !intra {
            let inc = st.t8x8.get(mbi - 1) as usize + st.t8x8.get(mbi - g.smb) as usize;
            s.bin(399 + inc, md.t8x8 as u32);
        }
    }
    if !md.has_qp_delta() {
        cs.last_dqp = false;
        return;
    }
    // ---- mb_qp_delta
    {
        let val = if qp_delta > 0 { 2 * qp_delta - 1 } else { -2 * qp_delta } as u32;
        let mut ctx = 60 + cs.last_dqp as usize;
        for k in 0..val {
            s.bin(ctx, 1);
            ctx = if k == 0 { 62 } else { 63 };
        }
        s.bin(ctx, 0);
        cs.last_dqp = qp_delta != 0;
    }
    // ---- residual
    let una = intra as u32;
    let (ldc, tdc) = (
        if avail(lc) { st.dcf.get(mbi - 1) as u32 } else { 7 * una },
        if avail(tc) { st.dcf.get(mbi - g.smb) as u32 } else { 7 * una },
    );
    let flag = |n: u8| if n & 0x80 != 0 { una } else { (n != 0) as u32 };
    if md.class == I16X16 {
        let coded = md.luma_dc.iter().any(|&l| l != 0);
        s.bin(CBF_BASE[0] + ((ldc & 1) + 2 * (tdc & 1)) as usize, coded as u32);
        if coded {
            cabac_block(s, 0, &md.luma_dc);
        }
    }
    for b8 in 0..4 {
        if md.cbp & (1 << b8) == 0 {
            continue;
        }
        if md.t8x8 {
            cabac_block(s, 5, &md.luma[64 * b8..64 * b8 + 64]);
            continue;
        }
        for k in 0..4 {
            let z = 4 * b8 + k;
            let idx = g.b4(mbx * 4 + BLK_XY[z].0 as usize, mby * 4 + BLK_XY[z].1 as usize);
            let inc = (flag(st.nnz.get(idx - 1)) + 2 * flag(st.nnz.get(idx - g.s4))) as usize;
            let (cat, lv) = if md.class == I16X16 {
                (1, &md.luma[16 * z + 1..16 * z + 16])
            } else {
                (2, &md.luma[16 * z..16 * z + 16])
            };
            let coded = st.nnz.get(idx) != 0;
            s.bin(CBF_BASE[cat] + inc, coded as u32);
            if coded {
                cabac_block(s, cat, lv);
            }
        }
    }
    let cc = md.cbp >> 4;
    if cc != 0 {
        for pl in 0..2 {
            let coded = md.chroma_dc[pl] != [0; 8];
            let inc = ((ldc >> (1 + pl)) & 1) + 2 * ((tdc >> (1 + pl)) & 1);
            s.bin(CBF_BASE[3] + inc as usize, coded as u32);
            if coded {
                cabac_block(s, 3, &md.chroma_dc[pl][..2 * g.c4]);
            }
        }
        if cc == 2 {
            for pl in 0..2 {
                for b in 0..2 * g.c4 {
                    let idx = g.chroma(mbx, mby, b);
                    let inc = (flag(st.nnzc[pl].get(idx - 1)) + 2 * flag(st.nnzc[pl].get(idx - g.s8))) as usize;
                    let coded = st.nnzc[pl].get(idx) != 0;
                    s.bin(CBF_BASE[4] + inc, coded as u32);
                    if coded {
                        cabac_block(s, 4, &md.chroma_ac[pl][b][1..16]);
                    }
                }
            }
        }
    }
}
