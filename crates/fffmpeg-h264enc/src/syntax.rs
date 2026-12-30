//! Macroblock layer syntax (ITU-T H.264 clause 7.3.5) for both entropy coders.
use crate::bits::BitWriter;
use crate::cabac::BinSink;
use crate::cabac::{FULL_CTX, FULL_MAP, LUMA8_CBF, PLANE_CTX};
use crate::mbenc::{SLICE_B, SLICE_I, SLICE_P};
use crate::state::*;
use fffmpeg_h264::tables::{BLK_XY, GOLOMB_CBP_INTER, GOLOMB_CBP_INTRA, GOLOMB_CBP_LUMA, LAST_CTX_8X8, SIG_CTX_8X8};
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
    /// 4:4:4: Cb and Cr are coded like luma.
    pub full: bool,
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

/// As [`cbp_codes`] for 4:4:4 video.
fn cbp_codes_full(inter: bool, cbp: u8) -> u32 {
    GOLOMB_CBP_LUMA[inter as usize].iter().position(|&c| c == cbp).unwrap_or(0) as u32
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

/// Up to 64 bits of a block, on their way to the writer.
struct Codes<'a> {
    w: &'a mut BitWriter,
    v: u64,
    n: u32,
}

impl Codes<'_> {
    #[inline(always)]
    fn put(&mut self, n: u32, v: u32) {
        if self.n + n > 64 {
            self.w.put_long(self.n, self.v);
            (self.n, self.v) = (0, 0);
        }
        self.v = self.v << n | v as u64;
        self.n += n;
    }
}

/// `level_prefix` 15 and more: what is left of a level code after the shorter ones.
#[cold]
fn escape(w: &mut Codes, rest: u32) {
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

/// Tables of lengths and codes as one, with rows of the same length.
const fn joined<const N: usize>(len: &[&[u8]], bits: &[&[u8]], first: usize) -> [[(u8, u8); 16]; N] {
    let mut t = [[(0, 0); 16]; N];
    let mut i = 0;
    while i < len.len() {
        let mut k = 0;
        while k < len[i].len() {
            t[i + first][k] = (len[i][k], bits[i][k]);
            k += 1;
        }
        i += 1;
    }
    t
}

/// `run_before` by the zeros that are left, 7 for more; nothing is written when there are none.
static RUNS: [[(u8, u8); 16]; 8] = joined(&RUN_LEN, &RUN_BITS, 1);
/// `total_zeros` by the number of coefficients.
static ZEROS: [[(u8, u8); 16]; 16] = joined(&TOTAL_ZEROS_LEN, &TOTAL_ZEROS_BITS, 1);

/// Write one residual block: the levels from `first` on, of `max`, in scan order (those
/// before and after are ignored). `nc` selects the coefficient token table; -1 = chroma DC
/// (`max` is 4, or 8 with 4:2:2).
#[inline(always)]
fn cavlc_block_any(w: &mut BitWriter, levels: &[i16; 16], first: usize, max: usize, nc: i32) {
    debug_assert!(first + max <= 16);
    static TAB: [u8; 9] = [0, 0, 1, 1, 2, 2, 2, 2, 3];
    let mut mask = (crate::pixel::nonzero16(levels) >> first) & ((1 << max) - 1);
    let n = mask.count_ones() as usize;
    let tab = TAB[nc.clamp(0, 8) as usize] as usize;
    if n == 0 && nc >= 0 {
        return w.put(COEFF_TOKEN_LEN[tab][0] as u32, COEFF_TOKEN_BITS[tab][0] as u32);
    }
    // The levels from the highest frequency down, and the codes of the zeros before each of them.
    let mut lv = [0i32; 16];
    let mut last = 31 - (mask | 1).leading_zeros();
    let tz = last as usize + 1 - n.max(1);
    let mut left = tz;
    let (mut run_len, mut run_bits) = (0u32, 0u64);
    for l in &mut lv[..n] {
        *l = levels[(first + last as usize) & 15] as i32;
        mask &= !(1 << last);
        // (No zeros are left before the last one, or they need no code.)
        let next = 31 - (mask | 1).leading_zeros();
        let run = last.wrapping_sub(next + 1) as usize;
        let (len, bits) = if mask == 0 { (0, 0) } else { RUNS[left.min(7)][run & 15] };
        run_len += len as u32;
        run_bits = run_bits << len | bits as u64;
        left = left.wrapping_sub(run);
        last = next;
    }
    // Ones at the end, up to three, and their signs.
    let one = |i: usize| (lv[i].unsigned_abs() == 1) as usize;
    let (a, b, c) = (one(0), one(0) & one(1), one(0) & one(1) & one(2));
    let t1 = a + b + c;
    let minus = |i: usize| (lv[i] as u32) >> 31;
    let signs = (minus(0) << 2 | minus(1) << 1 | minus(2)) >> (3 - t1);
    let ti = 4 * n + t1;
    let (len, bits) = if nc >= 0 {
        (COEFF_TOKEN_LEN[tab][ti], COEFF_TOKEN_BITS[tab][ti])
    } else if max == 8 {
        (CHROMA422_DC_TOKEN_LEN[ti], CHROMA422_DC_TOKEN_BITS[ti])
    } else {
        (CHROMA_DC_TOKEN_LEN[ti], CHROMA_DC_TOKEN_BITS[ti])
    };
    let mut w = Codes { w, v: (bits as u64) << t1 | signs as u64, n: len as u32 + t1 as u32 };
    if n > t1 {
        let mut suffix_len = (n > 10 && t1 < 3) as u32;
        // The first cannot be a one unless there are three before it.
        let mut less = if t1 < 3 { 2 } else { 0 };
        for &l in &lv[t1..n] {
            let code = 2 * l.unsigned_abs() - 2 + (l < 0) as u32 - less;
            less = 0;
            if suffix_len == 0 {
                if code < 14 {
                    w.put(code + 1, 1);
                } else if code < 30 {
                    w.put(19, 1 << 4 | (code - 14));
                } else {
                    escape(&mut w, code - 30);
                }
                suffix_len = 1;
            } else if (code >> suffix_len) < 15 {
                w.put((code >> suffix_len) + 1 + suffix_len, 1 << suffix_len | (code & ((1 << suffix_len) - 1)));
            } else {
                escape(&mut w, code - (15 << suffix_len));
            }
            suffix_len += (l.unsigned_abs() > (3 << (suffix_len - 1)) && suffix_len < 6) as u32;
        }
    }
    if n < max && n > 0 {
        let (len, bits) = if nc >= 0 {
            ZEROS[n][tz]
        } else if max == 8 {
            (CHROMA422_DC_TOTAL_ZEROS_LEN[n - 1][tz], CHROMA422_DC_TOTAL_ZEROS_BITS[n - 1][tz])
        } else {
            (CHROMA_DC_TOTAL_ZEROS_LEN[n - 1][tz], CHROMA_DC_TOTAL_ZEROS_BITS[n - 1][tz])
        };
        run_len += len as u32;
        // (All the zeros fit: at most 9 bits for their number, 3 for each run, and 8 more for long ones.)
        run_bits |= (bits as u64) << (run_len - len as u32);
    }
    if w.n + run_len > 64 {
        w.w.put_long(w.n, w.v);
        return w.w.put_long(run_len, run_bits);
    }
    // (There is a token at least.)
    w.w.put_long(w.n + run_len, w.v << (run_len & 63) | run_bits);
}

/// [`cavlc_block_any`] for every processor.
#[inline(never)]
fn cavlc_block_base(w: &mut BitWriter, levels: &[i16; 16], first: usize, max: usize, nc: i32) {
    cavlc_block_any(w, levels, first, max, nc)
}

/// [`cavlc_block_any`] with the bit manipulation instructions.
///
/// # Safety
/// `pixel_avx2::available` must hold.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
unsafe fn cavlc_block_fast(w: &mut BitWriter, levels: &[i16; 16], first: usize, max: usize, nc: i32) {
    cavlc_block_any(w, levels, first, max, nc)
}

/// [`cavlc_block_any`]; with `FAST`, `pixel_avx2::available` must hold.
#[inline(always)]
fn cavlc_block<const FAST: bool>(w: &mut BitWriter, levels: &[i16; 16], first: usize, max: usize, nc: i32) {
    #[cfg(target_arch = "x86_64")]
    if FAST {
        // SAFETY: only `write_mb_cavlc` sets `FAST`, and it has asked.
        return unsafe { cavlc_block_fast(w, levels, first, max, nc) };
    }
    cavlc_block_base(w, levels, first, max, nc)
}

/// The residual of a plane that is coded like luma, with the levels `luma` and `dc`; `nnz` are its
/// coefficient counts.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn cavlc_plane<const FAST: bool>(
    w: &mut BitWriter,
    st: &MbState,
    md: &MbData,
    mbx: usize,
    mby: usize,
    nnz: &crate::frame::Shared<u8>,
    luma: &[i16; 256],
    dc: &[i16; 16],
) {
    let g = st.g;
    let (bx0, by0) = (mbx * 4, mby * 4);
    let nc_luma = |x: usize, y: usize| {
        let idx = g.b4(bx0 + x, by0 + y);
        nc_of(nnz.get(idx - 1), nnz.get(idx - g.s4))
    };
    if md.class == I16X16 {
        cavlc_block::<FAST>(w, dc, 0, 16, nc_luma(0, 0));
    }
    let blocks = luma.as_chunks::<16>().0;
    for b8 in 0..4 {
        if md.cbp & (1 << b8) == 0 {
            continue;
        }
        for k in 0..4 {
            let z = 4 * b8 + k;
            let nc = nc_luma(BLK_XY[z].0 as usize, BLK_XY[z].1 as usize);
            if md.class == I16X16 {
                cavlc_block::<FAST>(w, &blocks[z], 1, 15, nc);
            } else if md.t8x8 {
                let mut t = [0i16; 16];
                for (i, v) in t.iter_mut().enumerate() {
                    *v = luma[64 * b8 + 4 * i + k];
                }
                cavlc_block::<FAST>(w, &t, 0, 16, nc);
            } else {
                cavlc_block::<FAST>(w, &blocks[z], 0, 16, nc);
            }
        }
    }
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
    /// # Safety
    /// `pixel_avx2::available` must hold.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    unsafe fn fast(w: &mut BitWriter, st: &MbState, md: &MbData, at: (usize, usize), env: &SliceEnv, qp_delta: i32) {
        write_mb_cavlc_any::<true>(w, st, md, at, env, qp_delta);
    }
    #[cfg(target_arch = "x86_64")]
    if crate::pixel_avx2::available() {
        // SAFETY: the processor has the features.
        return unsafe { fast(w, st, md, (mbx, mby), env, qp_delta) };
    }
    write_mb_cavlc_any::<false>(w, st, md, (mbx, mby), env, qp_delta);
}

/// [`write_mb_cavlc`]; with `FAST`, `pixel_avx2::available` must hold.
#[inline(always)]
fn write_mb_cavlc_any<const FAST: bool>(
    w: &mut BitWriter,
    st: &MbState,
    md: &MbData,
    (mbx, mby): (usize, usize),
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
            if !env.full {
                w.ue(md.chroma_mode as u32);
            }
        }
        I16X16 => {
            w.ue(intra_off + i16_type(md));
            if !env.full {
                w.ue(md.chroma_mode as u32);
            }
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
        let inter = !is_intra(md.class);
        w.ue(if env.full {
            cbp_codes_full(inter, md.cbp)
        } else {
            cbp_codes()[inter as usize][md.cbp as usize] as u32
        });
        if md.cbp & 15 != 0 && env.t8x8 && !is_intra(md.class) {
            w.put1(md.t8x8);
        }
    }
    if !md.has_qp_delta() {
        return;
    }
    w.se(qp_delta);

    cavlc_plane::<FAST>(w, st, md, mbx, mby, &st.nnz, &md.luma, &md.luma_dc);
    if env.full {
        for (nnz, l) in st.nnzc.iter().zip(st.full.at(mby * g.mb_w + mbx)) {
            cavlc_plane::<FAST>(w, st, md, mbx, mby, nnz, &l.luma, &l.dc);
        }
        return;
    }
    let cc = md.cbp >> 4;
    if cc != 0 {
        for pl in 0..2 {
            let mut t = [0; 16];
            t[..8].copy_from_slice(&md.chroma_dc[pl]);
            cavlc_block::<FAST>(w, &t, 0, 2 * g.c4, -1);
        }
        if cc == 2 {
            for pl in 0..2 {
                for b in 0..2 * g.c4 {
                    let idx = g.chroma(mbx, mby, b);
                    let nc = nc_of(st.nnzc[pl].get(idx - 1), st.nnzc[pl].get(idx - g.s8));
                    cavlc_block::<FAST>(w, &md.chroma_ac[pl][b], 1, 15, nc);
                }
            }
        }
    }
}

// ----------------------------------------------------------------------------------
// CABAC
// ----------------------------------------------------------------------------------

/// The first contexts of kind `k` of [`FULL_MAP`] by residual block category.
const fn bases(k: usize, few: [usize; 6]) -> [usize; 14] {
    let mut t = [0; 14];
    let mut i = 0;
    while i < 6 {
        t[i] = few[i];
        i += 1;
    }
    while i < 14 {
        t[i] = FULL_CTX + (i - 6) / 4 * PLANE_CTX + FULL_MAP[k][(i - 6) % 4].2;
        i += 1;
    }
    t
}

pub(crate) static CBF_BASE: [usize; 14] = bases(0, [85, 89, 93, 97, 101, LUMA8_CBF]);
pub(crate) static SIG_BASE: [usize; 14] = bases(1, [105, 120, 134, 149, 152, 402]);
pub(crate) static LAST_BASE: [usize; 14] = bases(2, [166, 181, 195, 210, 213, 417]);
pub(crate) static ABS_BASE: [usize; 14] = bases(3, [227, 237, 247, 257, 266, 426]);

/// The categories of the blocks of plane `pl` that are coded like luma: Intra16x16 DC and AC, 4x4
/// and 8x8 blocks.
#[inline(always)]
pub(crate) fn categories(pl: usize) -> [usize; 4] {
    [[0, 1, 2, 5], [6, 7, 8, 9], [10, 11, 12, 13]][pl]
}

/// Significance map and levels of one block (levels in scan order; at least one is non-zero).
/// Categories: 0 Intra16x16 DC, 1 Intra16x16 AC, 2 luma 4x4, 3 chroma DC, 4 chroma AC, 5 luma 8x8,
/// and for 4:4:4 video 6 to 9 and 10 to 13 as 0, 1, 2 and 5 for Cb and Cr.
pub fn cabac_block<S: BinSink>(s: &mut S, cat: usize, levels: &[i16]) {
    /// # Safety
    /// `pixel_avx2::available` must hold.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    unsafe fn fast<S: BinSink>(s: &mut S, cat: usize, levels: &[i16]) {
        cabac_block_any(s, cat, levels);
    }
    #[cfg(target_arch = "x86_64")]
    if crate::pixel_avx2::available() {
        // SAFETY: the processor has the features.
        return unsafe { fast(s, cat, levels) };
    }
    cabac_block_any(s, cat, levels);
}

#[inline(always)]
fn cabac_block_any<S: BinSink>(s: &mut S, cat: usize, levels: &[i16]) {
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
    // Bit `i` is set when level `i` is not zero.
    let (whole, rest) = levels.as_chunks::<16>();
    let mut mask = whole.iter().rev().fold(0u64, |m, c| m << 16 | crate::pixel::nonzero16(c) as u64);
    if !rest.is_empty() {
        // (then there are fewer than 16)
        let mut c = [0; 16];
        c[..rest.len()].copy_from_slice(rest);
        mask = crate::pixel::nonzero16(&c) as u64;
    }
    if mask == 0 {
        return;
    }
    let last = mask.ilog2() as usize;
    let (sig, lastb) = (SIG_BASE[cat], LAST_BASE[cat]);
    // The contexts of a chroma DC position: those of 4:2:2 share them in pairs.
    let dc8 = |i: usize| if cat == 3 && max == 8 { (i / 2).min(2) } else { i };
    for i in 0..last {
        let (cs, cl) = if N == 64 {
            (sig + SIG_CTX_8X8[i] as usize, lastb + LAST_CTX_8X8[i] as usize)
        } else {
            (sig + dc8(i), lastb + dc8(i))
        };
        let nz = mask >> i & 1;
        s.bin(cs, nz as u32);
        if nz != 0 {
            s.bin(cl, 0);
        }
    }
    // The last position of the block is implied.
    if last != max - 1 {
        let (cs, cl) = if N == 64 {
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
    while mask != 0 {
        let i = mask.ilog2() as usize;
        mask ^= 1 << i;
        let l = levels[i];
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

/// The residual of plane `pl`, which is coded like luma, with the levels `luma` and `dc`; `nnz` are its
/// coefficient counts, `ldc` and `tdc` the flags of the DC blocks to the left and above.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn cabac_plane<const FULL: bool, S: BinSink>(
    s: &mut S,
    st: &MbState,
    md: &MbData,
    mbx: usize,
    mby: usize,
    pl: usize,
    [ldc, tdc]: [u32; 2],
    nnz: &crate::frame::Shared<u8>,
    luma: &[i16; 256],
    dc: &[i16; 16],
) {
    let g = st.g;
    let mbi = g.mb(mbx, mby);
    let una = is_intra(md.class) as u32;
    let cats = categories(pl);
    let flag = |n: u8| if n & 0x80 != 0 { una } else { (n != 0) as u32 };
    if md.class == I16X16 {
        let coded = dc.iter().any(|&l| l != 0);
        s.bin(CBF_BASE[cats[0]] + (((ldc >> pl) & 1) + 2 * ((tdc >> pl) & 1)) as usize, coded as u32);
        if coded {
            cabac_block(s, cats[0], dc);
        }
    }
    for b8 in 0..4 {
        if md.cbp & (1 << b8) == 0 {
            continue;
        }
        if md.t8x8 {
            // The flag of an 8x8 block is only coded in 4:4:4 video, and blocks of the 4x4 transform
            // around it count as empty for it.
            let mut coded = true;
            if FULL {
                let idx = g.b4(mbx * 4 + (b8 & 1) * 2, mby * 4 + (b8 >> 1) * 2);
                let near = |inside: bool, mb: usize, at: usize| {
                    let small = !inside && st.class.get(mb) != UNAVAIL && st.t8x8.get(mb) == 0;
                    if small {
                        0
                    } else {
                        flag(nnz.get(at))
                    }
                };
                let inc = near(b8 & 1 != 0, mbi - 1, idx - 1) + 2 * near(b8 >> 1 != 0, mbi - g.smb, idx - g.s4);
                coded = nnz.get(idx) != 0;
                s.bin(CBF_BASE[cats[3]] + inc as usize, coded as u32);
            }
            if coded {
                cabac_block(s, cats[3], &luma[64 * b8..64 * b8 + 64]);
            }
            continue;
        }
        for k in 0..4 {
            let z = 4 * b8 + k;
            let idx = g.b4(mbx * 4 + BLK_XY[z].0 as usize, mby * 4 + BLK_XY[z].1 as usize);
            let inc = (flag(nnz.get(idx - 1)) + 2 * flag(nnz.get(idx - g.s4))) as usize;
            let (cat, lv) = if md.class == I16X16 {
                (cats[1], &luma[16 * z + 1..16 * z + 16])
            } else {
                (cats[2], &luma[16 * z..16 * z + 16])
            };
            let coded = nnz.get(idx) != 0;
            s.bin(CBF_BASE[cat] + inc, coded as u32);
            if coded {
                cabac_block(s, cat, lv);
            }
        }
    }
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
    /// # Safety
    /// `pixel_avx2::available` must hold.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    unsafe fn fast<S: BinSink>(
        s: &mut S,
        st: &MbState,
        md: &MbData,
        mbx: usize,
        mby: usize,
        env: &SliceEnv,
        qp_delta: i32,
        cs: &mut CabacMbState,
    ) {
        write_mb_cabac_any(s, st, md, mbx, mby, env, qp_delta, cs);
    }
    #[cfg(target_arch = "x86_64")]
    if crate::pixel_avx2::available() {
        // SAFETY: the processor has the features.
        return unsafe { fast(s, st, md, mbx, mby, env, qp_delta, cs) };
    }
    write_mb_cabac_any(s, st, md, mbx, mby, env, qp_delta, cs);
}

#[inline(always)]
fn write_mb_cabac_any<S: BinSink>(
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
        if !env.full {
            s.bin(64 + inc, (m != 0) as u32);
            if m != 0 {
                s.bin(67, (m != 1) as u32);
                if m != 1 {
                    s.bin(67, (m != 2) as u32);
                }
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
        if !env.full {
            s.bin(77 + (ca != 0) as usize + 2 * (cb != 0) as usize, (cc != 0) as u32);
        }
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
    if !env.full {
        cabac_plane::<false, S>(s, st, md, mbx, mby, 0, [ldc, tdc], &st.nnz, &md.luma, &md.luma_dc);
    } else {
        cabac_plane::<true, S>(s, st, md, mbx, mby, 0, [ldc, tdc], &st.nnz, &md.luma, &md.luma_dc);
        for (pl, l) in st.full.at(mby * g.mb_w + mbx).iter().enumerate() {
            cabac_plane::<true, S>(s, st, md, mbx, mby, 1 + pl, [ldc, tdc], &st.nnzc[pl], &l.luma, &l.dc);
        }
        return;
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
