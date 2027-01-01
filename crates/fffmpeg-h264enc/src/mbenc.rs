//! Macroblock analysis and encoding: prediction, mode decision, transform,
//! quantisation and reconstruction. The result of a macroblock is its `MbData`
//! record, its reconstructed samples and its entries in the neighbour arrays.
use super::frame::{Picture, Recon};
use super::pixel::{self, Edge};
use super::px::*;
use super::transform::*;
use crate::cabac::{Live, States};
use crate::config::Params;
use crate::state::*;
use crate::syntax::{categories, write_mb_cabac, CabacMbState};
use fffmpeg_h264::intra::{edge4, edge8};
use fffmpeg_h264::tables::{ALPHA, BETA, BLK_XY, CHROMA422_DC_SCAN, ZIGZAG4, ZIGZAG8};
use std::sync::Mutex;

pub const SLICE_P: u8 = 0;
pub const SLICE_B: u8 = 1;
pub const SLICE_I: u8 = 2;

/// Aligned scratch storage (the inverse transform kernels may use aligned loads).
#[derive(Clone, Copy)]
#[repr(C, align(32))]
pub struct Al<T>(pub T);

/// Lagrange multiplier for SATD / SAD costs by QP.
pub fn lambda_tab() -> &'static [u32; QPS] {
    static T: std::sync::OnceLock<[u32; QPS]> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let mut t = [0u32; QPS];
        for (qp, v) in t.iter_mut().enumerate() {
            *v = (0.92 * crate::fmath::exp2((qp as f64 - 12.0) / 6.0)).round().max(1.0) as u32;
        }
        t
    })
}

/// Context states for the rate estimates. Every row carries on from the second macroblock of
/// the row above it, so they do not depend on the number of threads.
pub struct Contexts {
    /// What the picture starts with.
    start: States,
    /// By row, after its last macroblock so far and after its second (none: they stay as they
    /// are at the start).
    now: Vec<Mutex<States>>,
    second: Vec<Mutex<States>>,
}

impl Contexts {
    pub fn new(start: States, rows: usize) -> Contexts {
        let states = || (0..rows).map(|_| Mutex::new(start)).collect();
        Contexts { start, now: states(), second: states() }
    }
}

/// A picture of an intra refresh.
#[derive(Clone)]
pub struct Refresh {
    /// The macroblock columns that are intra coded in it. Those to the left are refreshed.
    pub cols: std::ops::Range<usize>,
    /// By list 0 reference, how many of its columns refreshed columns may depend on: those
    /// that this refresh has been through.
    pub fresh: Vec<usize>,
    /// The same for the other columns: they must be right after the refresh before.
    pub before: Vec<usize>,
}

/// Everything shared by the macroblocks of one picture.
pub struct FrameEnc<'a> {
    pub p: &'a Params,
    pub st: &'a MbState,
    pub slice_type: u8,
    pub src: &'a Picture,
    pub rec: &'a Recon,
    pub refs: [Vec<&'a Recon>; 2],
    /// Explicit weights of the list 0 references (empty: none), and weighted copies of their
    /// luma planes to search in. Between two of their samples these are off by a rounding, so
    /// the prediction itself is weighted after interpolation.
    pub wp: Vec<crate::weight::Planes>,
    pub weighted: Vec<Option<&'a [super::frame::Plane; 4]>>,
    pub refresh: Option<Refresh>,
    /// The quantiser follows the size of the picture while it is coded.
    pub rows: Option<&'a crate::ratecontrol::Rows>,
    /// Not 0: only the DC levels of Intra16x16 macroblocks and of chroma are coded, and the
    /// higher, the more macroblocks of a P picture are skipped.
    pub bare: u8,
    /// Quantiser of every macroblock (picture QP plus adaptive offsets).
    pub qp_mb: &'a [u8],
    /// See [`crate::lookahead::LowRes::gradient`].
    pub gradient: f32,
    /// Adaptive quantisation offsets at strength 1.
    pub aq: Option<&'a [f32]>,
    pub dsp: Dsp,
    pub qt: &'static QuantTables,
    /// Look-ahead motion vectors (whole samples) per macroblock towards the first
    /// reference of each list, when known.
    pub hint: [Option<&'a [[i16; 2]]>; 2],
    /// What the look-ahead vectors are multiplied by (1 when they were estimated
    /// towards the reference itself, else the display distance, signed).
    pub hint_scale: [i32; 2],
    /// The decisions of the source stream for this picture, if they are to guide.
    pub guide: Option<Guide<'a>>,
    /// The look-ahead's costs per macroblock: as `hint` predicts it, and intra coded.
    pub look: Option<(&'a [u16], &'a [u16])>,
    pub contexts: &'a Contexts,
    /// How many macroblock rows below its own a macroblock may look at in the references.
    pub reach: usize,
    pub env: crate::syntax::SliceEnv,
    /// Implicit weights of the list 1 reference in bi-prediction, in 64ths,
    /// `[list 0 index][list 1 index]`; empty: always 32.
    pub weights: Vec<Vec<i32>>,
}

/// How the source stream coded a picture, and where its pictures are here.
#[derive(Clone, Copy)]
pub struct Guide<'a> {
    pub h: &'a fffmpeg_core::hints::MbHints,
    /// See `H264Encoder::guide_ids`.
    pub ids: &'a [(i32, i64)],
    /// The `GUIDE_*` flags of [`crate::config`].
    pub stages: u32,
    /// The picture here in 8x8 blocks. The source's may be larger (it was scaled down).
    pub size8: [usize; 2],
}

impl Guide<'_> {
    /// Are the pictures here those of the source in another size?
    #[inline(always)]
    pub fn scaled(&self) -> bool {
        self.size8 != [self.h.mb_w * 2, self.h.mb_h * 2]
    }

    /// The source's 8x8 block (index into its vectors) under the centre of 8x8 block (`x8`, `y8`) here.
    #[inline(always)]
    pub fn block(&self, x8: usize, y8: usize) -> usize {
        let (sw, sh) = (self.h.mb_w * 2, self.h.mb_h * 2);
        if !self.scaled() {
            return y8 * sw + x8;
        }
        let x = ((2 * x8 + 1) * sw / (2 * self.size8[0])).min(sw - 1);
        let y = ((2 * y8 + 1) * sh / (2 * self.size8[1])).min(sh - 1);
        y * sw + x
    }

    /// The source's type of the macroblock that its 8x8 block `block` is in.
    #[inline(always)]
    pub fn type_at(&self, block: usize) -> u16 {
        let sw = self.h.mb_w * 2;
        self.h.mb_type[(block / sw / 2) * self.h.mb_w + block % sw / 2]
    }

    /// The display index here of the picture with number `id` in the source's hints.
    #[inline(always)]
    pub fn display(&self, id: i32) -> Option<i64> {
        if id < 0 {
            return None;
        }
        let (k, d) = self.ids[id as usize % self.ids.len()];
        (k == id).then_some(d)
    }
}

impl FrameEnc<'_> {
    /// Weight of the list 1 prediction in 64ths when references `r0` and `r1` are combined.
    #[inline(always)]
    pub fn bipred_weight(&self, r0: i8, r1: i8) -> i32 {
        if self.weights.is_empty() {
            32
        } else {
            self.weights[r0 as usize][r1 as usize]
        }
    }
}

/// About how many bits a macroblock takes. Only the proportions matter.
fn rough_size(md: &MbData, more: Option<&[Levels; 2]>) -> u32 {
    if md.class == SKIP {
        return 1;
    }
    let levels = |l: &[i16]| l.iter().map(|&v| 3 * (v != 0) as u32 + 2 * v.unsigned_abs().min(16) as u32).sum::<u32>();
    let mut n = 8;
    if md.class == INTER {
        n += md.mvd.iter().flatten().flatten().map(|&d| 16 - d.unsigned_abs().leading_zeros()).sum::<u32>();
    } else if md.class != I16X16 {
        n += 24;
    } else {
        n += levels(&md.luma_dc);
        n += more.iter().flat_map(|l| l.iter()).map(|l| levels(&l.dc)).sum::<u32>();
    }
    for b in (0..4).filter(|b| md.cbp >> b & 1 != 0) {
        n += levels(&md.luma[b * 64..][..64]);
        n += more.iter().flat_map(|l| l.iter()).map(|l| levels(&l.luma[b * 64..][..64])).sum::<u32>();
    }
    if md.cbp >> 4 != 0 {
        n += md.chroma_dc.iter().map(|l| levels(l)).sum::<u32>();
    }
    if md.cbp >> 4 == 2 {
        n += md.chroma_ac.iter().flatten().map(|l| levels(&l[1..])).sum::<u32>();
    }
    n
}

/// Lagrange multiplier for squared error against bits, times 16, by QP.
pub fn lambda2_tab() -> &'static [u32; QPS] {
    static T: std::sync::OnceLock<[u32; QPS]> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let mut t = [0u32; QPS];
        for (qp, v) in t.iter_mut().enumerate() {
            *v = (16.0 * 0.68 * crate::fmath::exp2((qp as f64 - 12.0) / 3.0)).round().max(1.0) as u32;
        }
        t
    })
}

/// Quantiser parameters of one QP.
#[derive(Clone, Copy)]
pub struct Qp {
    pub m: usize,
    pub div6: u32,
    pub shift: u32,
    pub bias: u32,
}

#[inline(always)]
pub fn qparams(qp: u8, intra: bool) -> Qp {
    let div6 = qp as u32 / 6;
    let shift = 15 + div6;
    Qp { m: (qp % 6) as usize, div6, shift, bias: (1u32 << shift) / if intra { 3 } else { 4 } }
}

/// Saved luma state of a macroblock, to return to an earlier candidate.
struct LumaSnap {
    px: [Px; 256],
    luma: [i16; 256],
    imode: [i8; 16],
    nnz: [u8; 16],
    i4mode: [i8; 16],
    cbp: u8,
}

/// Decimation score of a block of levels in scan order: small isolated coefficients
/// are cheap to drop. Returns 9 or more when the block must be kept.
#[inline(always)]
pub(crate) fn decimate_score(levels: &[i16], nonzero: u64, tab: &[u8]) -> u32 {
    if levels.iter().fold(0, |m, l| m | l.unsigned_abs().saturating_sub(1)) != 0 {
        return 9;
    }
    let (mut score, mut left) = (0, nonzero);
    while left != 0 {
        // The zeros before the next level, and the level itself.
        let run = left.trailing_zeros() as usize;
        score += tab[run.min(tab.len() - 1)] as u32;
        left = left >> run >> 1;
    }
    score
}

/// [`decimate_score`] of a 4x4 block whose non-zero levels are the bits of `nonzero`, and `big` those
/// beyond 1.
#[inline(always)]
pub(crate) fn decimate4(nonzero: u32, big: u32) -> u32 {
    if big != 0 {
        return 9;
    }
    let (mut score, mut left) = (0, nonzero);
    while left != 0 {
        let run = left.trailing_zeros();
        score += DECIMATE4[run as usize & 15] as u32;
        left = left >> run >> 1;
    }
    score
}

/// The sum of [`decimate_score`] over four 4x4 blocks of chroma levels, of which the DC ones are 0 and do not count.
#[inline(always)]
pub(crate) fn decimate_ac(c: &[Coef; 64]) -> u32 {
    let (nonzero, big) = pixel::scan4x4(c, &mut [0; 64]);
    debug_assert!(nonzero & 0x0001_0001_0001_0001 == 0);
    decimate4x4(nonzero >> 1, big)
}

/// The sum of [`decimate_score`] over four 4x4 blocks with the masks of `pixel::scan4x4`.
#[inline(always)]
pub(crate) fn decimate4x4(nonzero: u64, big: u64) -> u32 {
    (0..4).map(|k| decimate4((nonzero >> (16 * k)) as u16 as u32, (big >> (16 * k)) as u16 as u32)).sum()
}

/// Position in the zigzag scan of every coefficient of an 8x8 block in raster order.
static SCAN8: [u8; 64] = {
    let mut t = [0; 64];
    let mut k = 0;
    while k < 64 {
        t[ZIGZAG8[k] as usize] = k as u8;
        k += 1;
    }
    t
};

/// Write the levels of an 8x8 block (raster order, `nonzero` is their mask) to `lv` in scan order. Returns the mask
/// of the non-zero ones in scan order.
#[inline]
pub(crate) fn scan8(c: &[Coef; 64], nonzero: u64, lv: &mut [i16; 64]) -> u64 {
    *lv = [0; 64];
    let (mut scan, mut left) = (0, nonzero);
    while left != 0 {
        let i = left.trailing_zeros() as usize;
        let k = SCAN8[i] as usize & 63;
        lv[k] = c[i] as i16;
        scan |= 1 << k;
        left &= left - 1;
    }
    scan
}

pub(crate) static DECIMATE4: [u8; 16] = [3, 2, 2, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
pub(crate) static DECIMATE8: [u8; 33] =
    [3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0];

/// SATD of the first three modes of an `N`x`N` block (vertical, horizontal, DC) from the
/// edge samples `e` (as `intra::pred_nxn` takes them).
///
/// # Safety
/// `src` must be valid for `N` rows of `N` samples.
#[inline(always)]
unsafe fn first_modes<const N: usize>(src: *const Px, ss: usize, e: &[Px; 32], top: bool, left: bool) -> [u32; 3] {
    let mut edge = Edge { top: [MID; 16], left: [MID; 16], corner: MID, dc: MID };
    edge.top[..N].copy_from_slice(&e[N + 1..2 * N + 1]);
    for (d, s) in edge.left[..N].iter_mut().zip(e[..N].iter().rev()) {
        *d = *s;
    }
    let sum = |v: &[Px; 16]| v[..N].iter().map(|&v| v as u32).sum::<u32>();
    let n = N as u32;
    edge.dc = match (top, left) {
        (true, true) => (sum(&edge.top) + sum(&edge.left) + n) / (2 * n),
        (true, false) => (sum(&edge.top) + n / 2) / n,
        (false, true) => (sum(&edge.left) + n / 2) / n,
        _ => MID as u32,
    } as Px;
    // SAFETY: guaranteed by the caller.
    let [dc, v, h, _] = unsafe { pixel::satd_intra::<N>(src, ss, &edge) };
    [v, h, dc]
}

/// The directional intra modes worth trying after the best mode so far (the fast
/// presets try the vertical, horizontal and DC mode first).
static NEAR: [[bool; 9]; 9] = {
    let mut t = [[false; 9]; 9];
    // Vertical: vertical-right, vertical-left; from there the diagonals.
    t[0][5] = true;
    t[0][7] = true;
    t[0][3] = true;
    // Horizontal: horizontal-down, horizontal-up.
    t[1][6] = true;
    t[1][8] = true;
    t[1][4] = true;
    t[3][7] = true;
    t[4][5] = true;
    t[4][6] = true;
    t[5][7] = true;
    t[6][8] = true;
    t
};

/// How the residual of a lossless block is coded: as it is, or as differences to the row above or the
/// column to the left, after vertical and horizontal prediction (clause 8.5.15).
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Along {
    No,
    Down,
    Right,
}

/// By prediction mode of luma blocks.
fn along(mode: u8) -> Along {
    match mode {
        0 => Along::Down,
        1 => Along::Right,
        _ => Along::No,
    }
}

/// What a block of `w`x`h` samples costs without loss: the sum of its levels.
///
/// # Safety
/// Both pointers must be valid for `h` rows of `w` samples.
unsafe fn raw_cost(src: *const Px, ss: usize, pred: *const Px, ps: usize, w: usize, h: usize, along: Along) -> u32 {
    let mut sum = 0;
    let mut above = [0i32; 16];
    for y in 0..h {
        let mut left = 0;
        for (x, above) in above[..w].iter_mut().enumerate() {
            // SAFETY: guaranteed by the caller.
            let d = unsafe { *src.add(y * ss + x) as i32 - *pred.add(y * ps + x) as i32 };
            sum += match along {
                Along::No => d,
                Along::Down => d - *above,
                Along::Right => d - left,
            }
            .unsigned_abs();
            (*above, left) = (d, d);
        }
    }
    sum
}

/// Per-thread macroblock encoder.
pub struct MbEnc<'a> {
    pub f: &'a FrameEnc<'a>,
    pub mbx: usize,
    pub mby: usize,
    pub(crate) src: [*const Px; 3],
    pub(crate) rec: [*mut Px; 3],
    pub(crate) ss: usize,
    pub(crate) ssc: usize,
    pub(crate) rs: usize,
    pub(crate) rsc: usize,
    pub qp: u8,
    pub lambda: u32,
    pub(crate) lambda2: u32,
    /// Decide between skip, intra and inter by rate-distortion cost.
    pub(crate) rd: bool,
    /// Rate-distortion optimised quantisation.
    pub(crate) rdoq: bool,
    /// Faint texture that no other picture predicts: noise.
    pub(crate) noise: bool,
    /// Faint texture or none in a P or B picture, and not even dither.
    pub(crate) soft: bool,
    pub(crate) smooth: bool,
    /// Errors of the mean in it can show as blocks and steps.
    pub(crate) steps: bool,
    /// A macroblock that would be skipped but for small errors: only whole ones are worth a try.
    pub(crate) light: bool,
    /// High contrast: hard edges, most often.
    pub(crate) edges: bool,
    /// What [`Self::deblock_harm`] has found for the macroblock.
    harm: Option<u32>,
    pub(crate) tmp: Al<[Px; 1024]>,
    /// The last column of a refresh: nothing may depend on the one to the right of it.
    last_fresh: bool,
    /// Contexts as they are before the macroblock `at` (column, row), for rate estimates.
    pub(crate) live: Box<Live>,
    /// Context states for [`Self::rd_cost`] to work with.
    pub(crate) states: Box<States>,
    at: (usize, usize),
    snap: Box<LumaSnap>,
    /// The way of intra coding to take, and the one that was best when all were tried.
    pub(crate) only: Option<u8>,
    pub(crate) found: Option<u8>,
    /// A rate-distortion cost above this need not be exact.
    pub(crate) enough: u64,
    /// SAD cost of the whole-sample vector the last motion search went on from.
    pub(crate) last_sad: u32,
    /// Approximate cost (SATD + header bits) accumulated over the row, for statistics.
    pub cost_sum: u64,
    pub n_intra: u32,
    pub n_skip: u32,
}

impl<'a> MbEnc<'a> {
    pub fn new(f: &'a FrameEnc<'a>) -> MbEnc<'a> {
        MbEnc {
            f,
            mbx: 0,
            mby: 0,
            src: [std::ptr::null(); 3],
            rec: [std::ptr::null_mut(); 3],
            ss: f.src.y.stride,
            ssc: f.src.u.stride,
            rs: f.rec.luma[0].stride,
            rsc: f.rec.u.stride,
            qp: 26,
            lambda: 1,
            lambda2: 1,
            rd: f.p.rd,
            noise: false,
            soft: false,
            smooth: false,
            steps: false,
            light: false,
            edges: false,
            harm: None,
            rdoq: f.p.trellis > 1 || (f.p.trellis == 1 && f.p.rd_level < 2),
            tmp: Al([0; 1024]),
            last_fresh: false,
            live: Box::new(Live::new(&f.contexts.start)),
            states: Box::new(f.contexts.start),
            at: (0, 0),
            snap: Box::new(LumaSnap {
                px: [0; 256],
                luma: [0; 256],
                imode: [0; 16],
                nnz: [0; 16],
                i4mode: [0; 16],
                cbp: 0,
            }),
            only: None,
            found: None,
            enough: u64::MAX,
            last_sad: 0,
            cost_sum: 0,
            n_intra: 0,
            n_skip: 0,
        }
    }

    /// The squared error that the deblocking filter adds if the macroblock is intra coded. The filter
    /// for the boundary of such a macroblock takes the third sample from the boundary for part of
    /// what is smoothed if the first three are alike, whatever the fourth is: of a hard edge
    /// just there an eighth or more of the contrast is lost. (Estimated from the source, at every fourth
    /// sample of the boundary.)
    pub(crate) fn deblock_harm(&mut self) -> u32 {
        if let Some(h) = self.harm {
            return h;
        }
        let (f, mb_w) = (self.f, self.f.st.g.mb_w);
        let mut sum = 0;
        let sides = [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)];
        for (dx, dy) in sides {
            let (x, y) = (self.mbx as isize + dx, self.mby as isize + dy);
            if !f.p.deblock || x < 0 || y < 0 || x >= mb_w as isize || y >= f.st.g.mb_h as isize {
                continue;
            }
            let qp = (self.qp as i32 + f.qp_mb[y as usize * mb_w + x as usize] as i32 + 1) / 2 - QP_BD;
            let alpha = (ALPHA[(qp + f.p.deblock_alpha * 2).clamp(0, 51) as usize] as i32) << MORE;
            let beta = (BETA[(qp + f.p.deblock_beta * 2).clamp(0, 51) as usize] as i32) << MORE;
            if alpha == 0 || beta == 0 {
                continue;
            }
            let ss = self.ss as isize;
            let (out, along) = (dx + dy * ss, if dx != 0 { ss } else { 1 });
            // The sample next to the boundary on this side of it.
            let first = if dx + dy > 0 { 15 * out } else { 0 };
            for k in [2, 6, 10, 14] {
                // SAFETY: four samples to either side of a boundary between macroblocks of the picture.
                let at = |n: isize| unsafe { *self.src[0].offset(first + k * along + n * out) as i32 };
                // (Hardly ever is there anything to see.)
                if (at(-3) - at(-2)).abs().max((at(4) - at(3)).abs()) < 16 << MORE {
                    continue;
                }
                // (`p`: outwards from the boundary, which is between 0 and 1.)
                for (p0, step) in [(0, -1), (1, 1)] {
                    let [p0, p1, p2, p3, q0] = [p0, p0 + step, p0 + 2 * step, p0 + 3 * step, p0 - step].map(at);
                    let strong = (p0 - q0).abs() < (alpha >> 2) + (2 << MORE)
                        && (p1 - p0).abs() < beta
                        && (p2 - p0).abs() < beta;
                    let e = (2 * (p3 - p2) + p1 + p0 + q0 - 3 * p2 + 4) >> 3;
                    if strong && e.abs() >= 4 << MORE {
                        sum += 4 * (e * e) as u32;
                    }
                }
            }
        }
        self.harm = Some(sum);
        sum
    }

    #[inline(always)]
    pub(crate) fn md(&self) -> &'a mut MbData {
        self.f.st.mb.at(self.mby * self.f.st.g.mb_w + self.mbx)
    }

    /// The levels of Cb and Cr of 4:4:4 video.
    #[inline(always)]
    pub(crate) fn more(&self) -> &'a mut [Levels; 2] {
        self.f.st.full.at(self.mby * self.f.st.g.mb_w + self.mbx)
    }

    /// The coefficient counts of plane `pl`, which is luma or coded like it.
    #[inline(always)]
    pub(crate) fn counts(&self, pl: usize) -> &'a crate::frame::Shared<u8> {
        if pl == 0 {
            &self.f.st.nnz
        } else {
            &self.f.st.nnzc[pl - 1]
        }
    }

    /// The quantiser of plane `pl`.
    #[inline(always)]
    pub(crate) fn qp_of(&self, pl: usize) -> u8 {
        if pl == 0 {
            self.qp
        } else {
            self.qpc()
        }
    }

    /// Quantise the coefficients from scan position `first` on of a 4x4 block (raster
    /// order) of residual category `cat`. Returns the number of non-zero levels.
    #[inline(always)]
    pub(crate) fn quant4(&self, c: &mut [Coef; 16], q: &Qp, first: usize, cat: usize) -> u32 {
        let mf = &self.f.qt.mf4[q.m];
        if self.rdoq {
            super::rdoq::quant_rdo(c, mf, q.shift, &ZIGZAG4, first, cat, &self.live.costs)
        } else {
            if first == 0 {
                pixel::quant16(c, mf, q.bias, q.shift)
            } else {
                // The DC coefficient travels separately: keep it out of the count.
                let dc = std::mem::take(&mut c[0]);
                let nz = pixel::quant16(c, mf, q.bias, q.shift);
                c[0] = dc;
                nz
            }
        }
    }

    /// Lossless coding of the `N` samples of plane `pl` in rows of `w` from column `x`, row `y` of the
    /// macroblock on, whose prediction is in the reconstruction plane: returns the residual, and the samples
    /// become those of the source.
    pub(crate) fn raw<const N: usize>(&self, pl: usize, x: usize, y: usize, w: usize, along: Along) -> [i16; N] {
        let (ss, rs) = if pl == 0 { (self.ss, self.rs) } else { (self.ssc, self.rsc) };
        let mut r = [0i16; N];
        // SAFETY: callers name blocks inside the macroblock, which is inside both planes.
        unsafe {
            let (src, rec) = (self.src[pl].add(y * ss + x), self.rec[pl].add(y * rs + x));
            for (j, r) in r.chunks_exact_mut(w).enumerate() {
                for (i, r) in r.iter_mut().enumerate() {
                    *r = *src.add(j * ss + i) as i16 - *rec.add(j * rs + i) as i16;
                }
            }
            pixel::copy(rec, rs, src, ss, w, N / w);
        }
        match along {
            Along::No => {}
            Along::Down => (w..N).rev().for_each(|i| r[i] -= r[i - w]),
            Along::Right => (0..N).rev().filter(|i| i % w != 0).for_each(|i| r[i] -= r[i - 1]),
        }
        r
    }

    /// The levels in scan order of the 4x4 block at column `x`, row `y` of the residual `r` with rows of
    /// `w`, and the number of those that are not 0; `first` 1 leaves the DC level out.
    pub(crate) fn raw_levels(r: &[i16], w: usize, x: usize, y: usize, first: usize) -> ([i16; 16], u8) {
        let mut lv = [0; 16];
        for (l, &at) in lv.iter_mut().zip(&ZIGZAG4).skip(first) {
            *l = r[(y + at as usize / 4) * w + x + at as usize % 4];
        }
        (lv, lv.iter().filter(|&&l| l != 0).count() as u8)
    }

    /// Levels (raster order) of the residual of an 8x8 luma block, and the mask of the
    /// non-zero ones; with rate-distortion optimised quantisation if `rdo`.
    ///
    /// # Safety
    /// `src` must be 8x8 samples of the source plane, `pred` of the reconstruction plane.
    #[inline(always)]
    pub(crate) unsafe fn tq8(
        &self,
        src: *const Px,
        pred: *const Px,
        c: &mut [Coef; 64],
        q: &Qp,
        rdo: bool,
        cat: usize,
    ) -> u64 {
        let (mf, shift) = (&self.f.qt.mf8[q.m], q.shift + 1);
        if !rdo {
            // SAFETY: same contract.
            return unsafe {
                pixel::residual8(src, self.ss, pred, self.rs, c, pixel::Quant { mf, bias: q.bias << 1, shift })
            };
        }
        // SAFETY: same contract; `c` holds 64 values.
        unsafe { pixel::diff::<8>(src, self.ss, pred, self.rs, c.as_mut_ptr()) };
        fdct8(c);
        if super::rdoq::quant_rdo(c, mf, shift, &ZIGZAG8, 0, cat, &self.live.costs) == 0 {
            return 0;
        }
        pixel::nonzero64(c)
    }

    /// Levels of the residual of the four 4x4 blocks of an 8x8 block (coding order), and
    /// the mask of the non-zero ones; with rate-distortion optimised quantisation if
    /// `rdo`. With `DC` the DC coefficients are taken out and returned instead.
    ///
    /// # Safety
    /// `src` and `pred` must be valid for 8 rows of 8 samples, `ss` and `ps` apart.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn tq4<const DC: bool>(
        &self,
        (src, ss): (*const Px, usize),
        (pred, ps): (*const Px, usize),
        c: &mut [Coef; 64],
        q: &Qp,
        rdo: bool,
        cat: usize,
    ) -> ([Coef; 4], u64) {
        let mf = &self.f.qt.mf4[q.m];
        if !rdo {
            // SAFETY: same contract.
            return unsafe {
                pixel::residual4::<DC>(src, ss, pred, ps, c, pixel::Quant { mf, bias: q.bias, shift: q.shift })
            };
        }
        // SAFETY: same contract; `c` holds 64 values.
        unsafe { pixel::sub_dct4x4(src, ss, pred, ps, c.as_mut_ptr()) };
        let (mut dc, mut mask) = ([0; 4], 0);
        for (b, c) in c.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            if DC {
                dc[b] = std::mem::take(&mut c[0]);
            }
            if super::rdoq::quant_rdo(c, mf, q.shift, &ZIGZAG4, DC as usize, cat, &self.live.costs) != 0 {
                mask |= (pixel::nonzero16(c) as u64) << (16 * b);
            }
        }
        (dc, mask)
    }

    #[inline(always)]
    pub(crate) fn qpc(&self) -> u8 {
        chroma_qp(self.qp as i32, self.f.p.chroma_qp_offset) as u8
    }

    /// Encode the macroblock at (`mbx`, `mby`). All macroblocks to the left and in the
    /// rows above (up to one past the above-right neighbour) must be finished.
    pub fn encode_mb(&mut self, mbx: usize, mby: usize) {
        let (cx, w) = (self.f.contexts, self.f.st.g.mb_w);
        let adapt = !cx.now.is_empty();
        if adapt && self.at != (mbx, mby) {
            // A row starts, or another worker coded what is to the left.
            let from = if mbx > 0 { &cx.now[mby] } else { &cx.second[mby - 1] };
            *self.live = Live::new(&from.lock().unwrap_or_else(|e| e.into_inner()));
        }
        self.decide_mb(mbx, mby);
        if adapt {
            let st = self.f.st;
            let md = st.mb.at(mby * w + mbx);
            write_mb_cabac(&mut *self.live, st, md, mbx, mby, &self.f.env, 0, &mut CabacMbState::default());
            let to = |v: &[Mutex<States>]| *v[mby].lock().unwrap_or_else(|e| e.into_inner()) = self.live.states;
            if mbx == 1.min(w - 1) {
                to(&cx.second);
            }
            to(&cx.now);
            self.at = (mbx + 1, mby);
        }
        if let Some(rows) = self.f.rows {
            rows.add(mby, rough_size(self.md(), self.f.p.full().then(|| &*self.more())));
        }
    }

    tuned!(fn decide_mb = decide_mb_body, decide_mb_avx2, decide_mb_base(&mut .self, mbx: usize, mby: usize));

    #[inline(always)]
    fn decide_mb_body(&mut self, mbx: usize, mby: usize) {
        let _prof = crate::prof::guard(crate::prof::MB);
        let f = self.f;
        self.mbx = mbx;
        self.mby = mby;
        f.st.wide.set(f.st.g.mb(mbx, mby), 0);
        let (px, py) = ((mbx * 16) as isize, (mby * 16) as isize);
        let (cx, cy) = ((mbx * f.p.mb_cw) as isize, (mby * f.p.mb_ch) as isize);
        self.src = [f.src.y.at(px, py), f.src.u.at(cx, cy), f.src.v.at(cx, cy)];
        self.rec = [f.rec.luma[0].at(px, py), f.rec.u.at(cx, cy), f.rec.v.at(cx, cy)];
        self.qp = f.qp_mb[mby * f.st.g.mb_w + mbx];
        if let Some(rows) = f.rows {
            if mbx == 0 {
                rows.start(mby);
            }
            self.qp = (self.qp as i32 + rows.step(mby)).clamp(f.p.qmin + QP_BD, f.p.qmax + QP_BD) as u8;
        }
        self.lambda = lambda_tab()[self.qp as usize];
        self.lambda2 = lambda2_tab()[self.qp as usize];
        let mbi = mby * f.st.g.mb_w + mbx;
        // (all values measured)
        self.noise = f.slice_type != SLICE_I
            && f.aq.is_some_and(|a| a[mbi] < -1.4)
            && f.look.is_some_and(|(inter, intra)| inter[mbi] as u32 * 100 > intra[mbi] as u32 * 88);
        self.soft = f.slice_type != SLICE_I && f.aq.is_some_and(|a| a[mbi] < -1.4);
        self.smooth = self.soft && f.aq.is_some_and(|a| crate::lookahead::smooth(a[mbi]) > 0.0);
        self.edges = f.slice_type == SLICE_I && f.aq.is_some_and(|a| a[mbi] > 0.5);
        if f.p.trellis_noise {
            self.rdoq = self.noise;
        }
        // (A macroblock without any difference shows no steps, unless it is part of a gradient.)
        self.steps =
            self.smooth && (f.gradient > 0.0 || f.aq.is_some_and(|a| crate::lookahead::smooth(a[mbi]) < 0.998));
        self.harm = None;
        self.light = false;
        let md = self.md();
        md.qp = self.qp;
        md.t8x8 = false;
        md.cbp = 0;
        match f.slice_type {
            SLICE_I => {
                self.rdoq = f.p.trellis > 0;
                let i16 = self.i16_decide();
                self.only = self.guide_intra();
                let cost = self.encode_intra(md, i16, u32::MAX).unwrap_or(0);
                self.only = None;
                self.cost_sum += cost as u64;
                self.n_intra += 1;
            }
            SLICE_P => {
                self.last_fresh = false;
                if let Some(Refresh { cols, .. }) = &f.refresh {
                    if cols.contains(&mbx) {
                        self.last_fresh = mbx + 1 == cols.end && cols.end < f.st.g.mb_w;
                        let rdoq = std::mem::replace(&mut self.rdoq, f.p.trellis > 0);
                        let i16 = self.i16_decide();
                        let cost = self.encode_intra(md, i16, u32::MAX).unwrap_or(0);
                        self.rdoq = rdoq;
                        self.cost_sum += cost as u64;
                        self.n_intra += 1;
                        return;
                    }
                }
                self.encode_p(md)
            }
            _ => self.encode_b(md),
        }
    }

    // ------------------------------------------------------------------------------
    // Intra
    // ------------------------------------------------------------------------------

    tuned!(pub(crate) fn encode_intra = encode_intra_body, encode_intra_avx2, encode_intra_base(&mut .self, md: &mut MbData, m: (u8, u32), limit: u32) -> Option<u32>);

    /// Choose and encode the best intra mode if its cost is below `limit`.
    /// Returns the cost, or `None` when nothing was encoded.
    #[inline(always)]
    fn encode_intra_body(&mut self, md: &mut MbData, (m16, c16): (u8, u32), limit: u32) -> Option<u32> {
        let _prof = crate::prof::guard(crate::prof::INTRA);
        let p = self.f.p;
        if self.rd && p.rd_level >= 2 {
            return self.encode_intra_rd(md, (m16, c16));
        }
        if c16 >= limit && !(p.i4x4 || p.i8x8) {
            return None;
        }
        let mut best = (I16X16, c16.min(limit));
        let whole = self.f.slice_type != SLICE_I && (!p.i4_inter || p.quick_intra && c16 <= self.lambda * 300);
        let first = if p.i4_min.is_some() && p.i8x8 { I8X8 } else { I4X4 };
        for class in [first, if first == I8X8 { I4X4 } else { I8X8 }] {
            if self.f.bare > 0 || self.light {
                break;
            }
            if class == I8X8 {
                if !p.i8x8 || self.last_fresh || (self.f.slice_type != SLICE_I && c16 <= self.lambda * p.i8_min) {
                    continue;
                }
            } else if !p.i4x4
                || whole
                || (first == I8X8
                    && best.1 <= self.lambda * p.i4_min.map_or(0, |m| if self.edges { m.min(100) } else { m }))
            {
                continue;
            }
            // The second of them works where the first one's result is.
            let kept = best.0 != I16X16;
            if kept {
                self.snapshot(md);
            }
            let cost = if class == I8X8 { self.enc_i8x8(md, best.1) } else { self.enc_i4x4(md, best.1) };
            if let Some(c) = cost {
                best = (class, c);
            } else if kept {
                self.restore(md);
            }
        }
        if best.0 == I16X16 {
            if c16 >= limit {
                return None;
            }
            self.enc_i16(md, m16);
        }
        md.class = best.0;
        md.t8x8 = best.0 == I8X8;
        if self.f.p.full() {
            md.cbp |= self.enc_full_intra(md);
            self.finish_intra(md);
            return Some(best.1);
        }
        let cmode = self.chroma_decide();
        md.chroma_mode = cmode;
        let (has_top, has_left) = (self.mby > 0, self.mbx > 0);
        // SAFETY: the macroblock's chroma blocks and their available neighbours are inside the planes.
        unsafe {
            pred_chroma(self.rec[1], self.rsc as isize, self.f.p.mb_ch, cmode, has_top, has_left);
            pred_chroma(self.rec[2], self.rsc as isize, self.f.p.mb_ch, cmode, has_top, has_left);
        }
        let cc = self.enc_chroma(md, true);
        md.cbp = (md.cbp & 15) | (cc << 4);
        self.finish_intra(md);
        Some(best.1)
    }

    tuned!(fn encode_intra_rd = encode_intra_rd_body, encode_intra_rd_avx2, encode_intra_rd_base(&mut .self, md: &mut MbData, m: (u8, u32)) -> Option<u32>);

    /// As [`Self::encode_intra`], but the three ways compete by rate-distortion cost.
    #[inline(always)]
    fn encode_intra_rd_body(&mut self, md: &mut MbData, (m16, c16): (u8, u32)) -> Option<u32> {
        let p = self.f.p;
        self.enc_i16(md, m16);
        (md.class, md.t8x8) = (I16X16, false);
        // The way the other planes of 4:4:4 video are coded now, and their part of the pattern.
        let full = p.full();
        let mut others = (I16X16, 0);
        let mut cc = 0;
        if full {
            others.1 = self.enc_full_intra(md);
        } else {
            let cmode = self.chroma_decide();
            md.chroma_mode = cmode;
            let (has_top, has_left) = (self.mby > 0, self.mbx > 0);
            // SAFETY: the macroblock's chroma blocks and their available neighbours are inside the planes.
            unsafe {
                pred_chroma(self.rec[1], self.rsc as isize, self.f.p.mb_ch, cmode, has_top, has_left);
                pred_chroma(self.rec[2], self.rsc as isize, self.f.p.mb_ch, cmode, has_top, has_left);
            }
            cc = self.enc_chroma(md, true) << 4;
        }
        let mbi = self.f.st.g.mb(self.mbx, self.mby);
        let dcf = self.f.st.dcf.get(mbi);
        md.cbp = (md.cbp & 15) | cc | others.1;
        self.finish_intra(md);
        let (only, enough) = (self.only, self.enough);
        let first = match only {
            None => self.rd_cost(md),
            Some(I16X16) => 0,
            _ => u64::MAX,
        };
        let mut best = (I16X16, c16, first);
        for class in [I8X8, I4X4] {
            let has = if class == I8X8 { p.i8x8 && !self.last_fresh } else { p.i4x4 };
            if !has || self.f.bare > 0 || self.light || only.is_some_and(|o| o != class) {
                continue;
            }
            let kept = best.0 != I16X16;
            if kept {
                self.snapshot(md);
            }
            // Far worse by SATD is worse.
            let limit = if only.is_some() { u32::MAX } else { best.1 + best.1 / 4 };
            self.enough = enough.min(best.2);
            let cost = if class == I8X8 { self.enc_i8x8(md, limit) } else { self.enc_i4x4(md, limit) };
            self.enough = enough;
            if let Some(c) = cost {
                md.cbp = (md.cbp & 15) | cc;
                (md.class, md.t8x8) = (class, class == I8X8);
                if full {
                    others = (class, self.enc_full_intra(md));
                    md.cbp |= others.1;
                }
                self.finish_intra(md);
                let j = if only.is_some() { 0 } else { self.rd_cost(md) };
                if j < best.2 {
                    best = (class, c, j);
                    continue;
                }
            }
            if kept {
                self.restore(md);
            }
        }
        self.found = Some(best.0);
        if best.2 > enough {
            return None;
        }
        if best.0 == I16X16 {
            self.enc_i16(md, m16);
            self.f.st.dcf.set(mbi, dcf);
        }
        md.cbp = (md.cbp & 15) | cc;
        (md.class, md.t8x8) = (best.0, best.0 == I8X8);
        if full {
            if others.0 != best.0 {
                others.1 = self.enc_full_intra(md);
            }
            md.cbp |= others.1;
        }
        self.finish_intra(md);
        Some(best.1)
    }

    /// The rate-distortion cost of an intra block with levels `lv`, `mode_bits` (in 1/256 bit)
    /// for its mode, and its reconstruction in place.
    ///
    /// # Safety
    /// `x`, `y` in units of `N` samples must be inside the macroblock.
    unsafe fn rd_block<const N: usize>(&self, x: usize, y: usize, lv: &[i16], nz: u32, mode_bits: u32) -> u64 {
        // SAFETY: guaranteed by the caller.
        let d = unsafe {
            pixel::ssd(
                self.src[0].add(y * N * self.ss + x * N),
                self.ss,
                self.rec[0].add(y * N * self.rs + x * N),
                self.rs,
                N,
                N,
            )
        };
        let costs = &self.live.costs;
        let mut c = crate::cabac::StaticCost { costs, bits: mode_bits };
        if nz != 0 {
            crate::syntax::cabac_block(&mut c, if N == 4 { 2 } else { 5 }, lv);
        }
        if N == 4 {
            // Whether the block is coded: the middle of its contexts.
            let k = (nz != 0) as usize;
            c.bits += (costs[94][k] + costs[95][k]) / 2;
        }
        ((d as u64) << 8) + ((self.lambda2 as u64 * c.bits as u64) >> 4)
    }

    /// Do the modes of an intra block compete by rate-distortion cost? What a key picture
    /// gains lasts for the pictures after it.
    fn modes_rd(&self) -> bool {
        self.rd && self.f.p.modes_rd > (self.f.slice_type != SLICE_I) as u8
    }

    /// The mode of an intra block with the least rate-distortion cost among the three with the
    /// lowest `costs` (SATD), and that cost; its prediction is left in place. `pm` is the mode
    /// the neighbours predict, `predict(to, mode)` makes a prediction.
    ///
    /// # Safety
    /// The block at `x`, `y` (in units of `N` samples) must be inside the macroblock.
    unsafe fn best_mode<const N: usize, P: Fn(*mut Px, i8)>(
        &self,
        (x, y): (usize, usize),
        mut costs: [u32; 9],
        pm: i8,
        q: Qp,
        predict: P,
    ) -> (i8, u32) {
        // SAFETY: guaranteed by the caller.
        let dst = unsafe { self.rec[0].add(y * N * self.rs + x * N) };
        let least = costs.iter().copied().min().unwrap_or(0);
        let mut win = (u64::MAX, (2, u32::MAX));
        let mut lv = [0i16; 64];
        for _ in 0..3 {
            let m = (0..9).min_by_key(|&m| costs[m]).unwrap_or(2);
            let c = std::mem::replace(&mut costs[m], u32::MAX);
            if c > least + least / 4 {
                break;
            }
            predict(dst, m as i8);
            let nz = if N == 4 {
                self.tq_rec4(0, x, y, q, m as u8, &mut lv[..16])
            } else {
                self.tq_rec8(0, x, y, q, m as u8, &mut lv)
            };
            let flag = self.live.costs[68];
            let mode_bits = if m as i8 == pm { flag[1] } else { flag[0] + 3 * 256 };
            // SAFETY: guaranteed by the caller.
            let j = unsafe { self.rd_block::<N>(x, y, &lv[..N * N], nz, mode_bits) };
            if j < win.0 {
                win = (j, (m as i8, c));
            }
        }
        predict(dst, win.1 .0);
        win.1
    }

    /// Squared error of 8x8 luma block `b`, in the unit of [`Self::rd_cost`].
    fn ssd8(&self, b: usize) -> u64 {
        let (x, y) = ((b & 1) * 8, (b >> 1) * 8);
        // SAFETY: the block is inside the macroblock.
        let d = unsafe {
            pixel::ssd(self.src[0].add(y * self.ss + x), self.ss, self.rec[0].add(y * self.rs + x), self.rs, 8, 8)
        };
        (d as u64) << 8
    }

    fn snapshot(&mut self, md: &MbData) {
        let st = self.f.st;
        let s = &mut *self.snap;
        // SAFETY: the macroblock's luma samples are inside the plane.
        unsafe { pixel::copy(s.px.as_mut_ptr(), 16, self.rec[0], self.rs, 16, 16) };
        s.luma = md.luma;
        s.imode = md.imode;
        s.cbp = md.cbp;
        for i in 0..16 {
            let idx = st.g.b4(self.mbx * 4 + (i & 3), self.mby * 4 + (i >> 2));
            s.nnz[i] = st.nnz.get(idx);
            s.i4mode[i] = st.i4mode.get(idx);
        }
    }

    fn restore(&mut self, md: &mut MbData) {
        let st = self.f.st;
        let s = &*self.snap;
        // SAFETY: the macroblock's luma samples are inside the plane.
        unsafe { pixel::copy(self.rec[0], self.rs, s.px.as_ptr(), 16, 16, 16) };
        md.luma = s.luma;
        md.imode = s.imode;
        md.cbp = s.cbp;
        for i in 0..16 {
            let idx = st.g.b4(self.mbx * 4 + (i & 3), self.mby * 4 + (i >> 2));
            st.nnz.set(idx, s.nnz[i]);
            st.i4mode.set(idx, s.i4mode[i]);
        }
    }

    /// Best Intra16x16 mode by SATD.
    pub(crate) fn i16_decide(&mut self) -> (u8, u32) {
        let _prof = crate::prof::guard(crate::prof::INTRA);
        let (top, left) = (self.mby > 0, self.mbx > 0);
        if self.f.p.lossless {
            let modes = [(2, true, 5), (0, top, 7), (1, left, 7), (3, top && left, 7)];
            let cost = |(mode, ok, bits): (u8, bool, u32)| {
                // SAFETY: the macroblock and its available neighbours are inside the planes.
                ok.then(|| unsafe {
                    pred16(self.rec[0], self.rs as isize, mode, top, left);
                    let c = raw_cost(self.src[0], self.ss, self.rec[0], self.rs, 16, 16, along(mode));
                    (mode, c + self.lambda * bits)
                })
            };
            return modes.into_iter().filter_map(cost).min_by_key(|m| m.1).unwrap_or((2, 0));
        }
        let mut e = Edge { top: [MID; 16], left: [MID; 16], corner: MID, dc: MID };
        // SAFETY: the macroblock and its available neighbours are inside the planes.
        let [dc, v, h, _] = unsafe {
            if top {
                e.top = *(self.rec[0].sub(self.rs) as *const [Px; 16]);
            }
            if left {
                for (y, v) in e.left.iter_mut().enumerate() {
                    *v = *self.rec[0].add(y * self.rs).sub(1);
                }
            }
            let sum = |v: &[Px; 16]| v.iter().map(|&v| v as u32).sum::<u32>();
            e.dc = match (top, left) {
                (true, true) => (sum(&e.top) + sum(&e.left) + 16) >> 5,
                (true, false) => (sum(&e.top) + 8) >> 4,
                (false, true) => (sum(&e.left) + 8) >> 4,
                _ => MID as u32,
            } as Px;
            pixel::satd_intra::<16>(self.src[0], self.ss, &e)
        };
        let mut best = (2u8, dc + self.lambda * 5);
        for (mode, c, ok) in [(0, v, top), (1, h, left)] {
            if ok && c + self.lambda * 7 < best.1 {
                best = (mode, c + self.lambda * 7);
            }
        }
        if top && left && !self.f.p.quick_intra {
            // SAFETY: as above.
            let c = unsafe {
                pred16(self.rec[0], self.rs as isize, 3, top, left);
                pixel::satd(self.src[0], self.ss, self.rec[0], self.rs, 16, 16)
            } + self.lambda * 7;
            if c < best.1 {
                best = (3, c);
            }
        }
        best
    }

    /// Best chroma prediction mode by SATD over both planes.
    fn chroma_decide(&mut self) -> u8 {
        let (top, left) = (self.mby > 0, self.mbx > 0);
        let mut best = (0u8, u32::MAX);
        for mode in 0u8..if self.f.p.quick_intra { 3 } else { 4 } {
            let ok = match mode {
                1 => left,
                2 => top,
                3 => top && left,
                _ => true,
            };
            if !ok {
                continue;
            }
            // SAFETY: the chroma blocks and their available neighbours are inside the planes.
            let c = unsafe {
                pred_chroma(self.rec[1], self.rsc as isize, self.f.p.mb_ch, mode, top, left);
                pred_chroma(self.rec[2], self.rsc as isize, self.f.p.mb_ch, mode, top, left);
                let cost = |k: usize| {
                    let (src, rec, h) = (self.src[k], self.rec[k], self.f.p.mb_ch);
                    if self.f.p.lossless {
                        let along = [Along::No, Along::Right, Along::Down, Along::No][mode as usize];
                        raw_cost(src, self.ssc, rec, self.rsc, 8, h, along)
                    } else {
                        pixel::satd(src, self.ssc, rec, self.rsc, 8, h)
                    }
                };
                cost(1) + cost(2)
            } + self.lambda * crate::bits::ue_len(mode as u32);
            if c < best.1 {
                best = (mode, c);
            }
        }
        best.0
    }

    tuned!(fn enc_i16 = enc_i16_body, enc_i16_avx2, enc_i16_base(&mut .self, md: &mut MbData, mode: u8));

    /// Encode the luma of an Intra16x16 macroblock with prediction `mode`.
    #[inline(always)]
    fn enc_i16_body(&mut self, md: &mut MbData, mode: u8) {
        md.i16_mode = mode;
        let (ac, dc) = self.enc_i16_plane(0, &mut md.luma, &mut md.luma_dc, mode);
        md.cbp = if ac { 15 } else { 0 };
        self.f.st.dcf.set(self.f.st.g.mb(self.mbx, self.mby), dc as u8);
    }

    /// Encode plane `pl` of an Intra16x16 macroblock. Are there AC levels, and DC levels?
    #[inline(always)]
    fn enc_i16_plane(&self, pl: usize, luma: &mut [i16; 256], luma_dc: &mut [i16; 16], mode: u8) -> (bool, bool) {
        let f = self.f;
        let st = f.st;
        let (nnz, cat) = (self.counts(pl), categories(pl)[1]);
        let q = qparams(self.qp_of(pl), true);
        let (mf, v) = (&f.qt.mf4[q.m], &f.qt.v4[q.m]);
        let (top, left) = (self.mby > 0, self.mbx > 0);
        if f.p.lossless {
            // SAFETY: as below.
            unsafe { pred16(self.rec[pl], self.rs as isize, mode, top, left) };
            let r = self.raw::<256>(pl, 0, 0, 16, along(mode));
            for (l, &at) in luma_dc.iter_mut().zip(&ZIGZAG4) {
                *l = r[at as usize / 4 * 64 + at as usize % 4 * 4];
            }
            let mut any = false;
            for (z, lv) in luma.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                let (x, y) = (BLK_XY[z].0 as usize, BLK_XY[z].1 as usize);
                let nz;
                (*lv, nz) = Self::raw_levels(&r, 16, 4 * x, 4 * y, 1);
                nnz.set(st.g.b4(self.mbx * 4 + x, self.mby * 4 + y), nz);
                any |= nz != 0;
            }
            return (any, *luma_dc != [0; 16]);
        }
        let mut coef = [Al([0 as Coef; 16]); 16];
        let mut dc = [0i32; 16];
        let mut nz = [0u8; 16];
        let mut any_ac = false;
        // SAFETY: the macroblock and its available neighbours are inside the planes;
        // coefficient blocks hold 16 values.
        unsafe {
            pred16(self.rec[pl], self.rs as isize, mode, top, left);
            for i in 0..16 {
                let (x, y) = (i & 3, i >> 2);
                let c = &mut coef[i].0;
                pixel::sub_dct4(
                    self.src[pl].add(y * 4 * self.ss + x * 4),
                    self.ss,
                    self.rec[pl].add(y * 4 * self.rs + x * 4),
                    self.rs,
                    c.as_mut_ptr(),
                );
                dc[i] = c[0] as i32;
                c[0] = 0;
                if f.bare > 0 {
                    *c = [0; 16];
                    continue;
                }
                nz[i] = self.quant4(c, &q, 1, cat) as u8;
                any_ac |= nz[i] != 0;
            }
        }
        hadamard4(&mut dc);
        let mut dcl = [0i16; 16];
        let mut any_dc = false;
        for i in 0..16 {
            dcl[i] = quant_dc(dc[i], mf[0] as u32, 2 * q.bias, q.shift + 1) as i16;
            any_dc |= dcl[i] != 0;
        }
        for i in 0..16 {
            luma_dc[i] = dcl[ZIGZAG4[i] as usize];
        }
        let dcq = if any_dc { idct_dequant_luma_dc(&dcl, v[0], q.div6) } else { [0; 16] };
        for z in 0..16 {
            let (x, y) = (BLK_XY[z].0 as usize, BLK_XY[z].1 as usize);
            let i = y * 4 + x;
            let c = &mut coef[i].0;
            let lv = &mut luma[16 * z..16 * z + 16];
            for k in 1..16 {
                lv[k] = c[ZIGZAG4[k] as usize] as i16;
            }
            lv[0] = 0;
            nnz.set(st.g.b4(self.mbx * 4 + x, self.mby * 4 + y), nz[i]);
            // SAFETY: the 4x4 block is inside the plane; `c` holds 16 coefficients.
            unsafe {
                let dst = self.rec[pl].add(y * 4 * self.rs + x * 4);
                if nz[i] != 0 {
                    dequant4(c, v, q.div6, true);
                    c[0] = dcq[i];
                    f.dsp.idct4_add(dst, self.rs, c.as_mut_ptr());
                } else if dcq[i] != 0 {
                    c[0] = dcq[i];
                    f.dsp.idct4_dc_add(dst, self.rs, c.as_mut_ptr());
                }
            }
        }
        (any_ac, any_dc)
    }

    tuned!(fn enc_full_intra = enc_full_intra_body, enc_full_intra_avx2, enc_full_intra_base(&mut .self, md: &MbData) -> u8);

    /// Encode Cb and Cr of an intra macroblock of 4:4:4 video like its luma, which has just been coded: in the
    /// same way, with its prediction modes. Returns their part of the coded block pattern.
    #[inline(always)]
    fn enc_full_intra_body(&mut self, md: &MbData) -> u8 {
        let st = self.f.st;
        let g = st.g;
        let q = qparams(self.qpc(), true);
        let mbi = g.mb(self.mbx, self.mby);
        let (mut cbp, mut dcf) = (0, 0);
        for (pl, to) in (1..3).zip(self.more()) {
            match md.class {
                I16X16 => {
                    let (ac, dc) = self.enc_i16_plane(pl, &mut to.luma, &mut to.dc, md.i16_mode);
                    cbp |= if ac { 15 } else { 0 };
                    dcf |= (dc as u8) << pl;
                }
                I8X8 => {
                    for b in 0..4 {
                        let (x, y) = (b & 1, b >> 1);
                        let (fx, fy) = (self.mbx * 2 + x, self.mby * 2 + y);
                        let (top, left) = (fy > 0, fx > 0);
                        let topright = [top, top && self.mbx + 1 < g.mb_w, true, false][b];
                        let mode = st.i4mode.get(g.b4(2 * fx, 2 * fy)) as u8;
                        let lv = &mut to.luma[64 * b..64 * b + 64];
                        // SAFETY: the block and its available neighbours are inside the plane.
                        unsafe {
                            let dst = self.rec[pl].add(y * 8 * self.rs + x * 8);
                            let e = edge8(dst, self.rs as isize, top, left, top && left, topright);
                            pred_nxn::<8>(dst, self.rs as isize, mode, &e, top, left);
                        }
                        let nz = self.tq_rec8(pl, x, y, q, mode, lv);
                        self.set_nnz8(pl, b, lv, nz);
                        cbp |= ((nz != 0) as u8) << b;
                    }
                }
                _ => {
                    for z in 0..16 {
                        let (x, y) = (BLK_XY[z].0 as usize, BLK_XY[z].1 as usize);
                        let (fx, fy) = (self.mbx * 4 + x, self.mby * 4 + y);
                        let (top, left) = (fy > 0, fx > 0);
                        let topright =
                            top && if y == 0 { fx + 1 < g.mb_w * 4 } else { x < 3 && !(x == 1 && (y == 1 || y == 3)) };
                        let idx = g.b4(fx, fy);
                        let mode = st.i4mode.get(idx) as u8;
                        // SAFETY: as above.
                        unsafe {
                            let dst = self.rec[pl].add(y * 4 * self.rs + x * 4);
                            let e = edge4(dst, self.rs as isize, top, left, top && left, topright);
                            pred_nxn::<4>(dst, self.rs as isize, mode, &e, top, left);
                        }
                        let nz = self.tq_rec4(pl, x, y, q, mode, &mut to.luma[16 * z..16 * z + 16]);
                        self.counts(pl).set(idx, nz as u8);
                        cbp |= ((nz != 0) as u8) << (z >> 2);
                    }
                }
            }
        }
        st.dcf.set(mbi, if md.class == I16X16 { st.dcf.get(mbi) & 1 } else { 0 } | dcf);
        cbp
    }

    /// Transform, quantise and reconstruct one 4x4 block of plane `pl` whose prediction is in
    /// the reconstruction plane, made with `mode`. Levels go to `lv` in scan order. Returns the number
    /// of non-zero levels.
    #[inline(always)]
    fn tq_rec4(&self, pl: usize, x: usize, y: usize, q: Qp, mode: u8, lv: &mut [i16]) -> u32 {
        let f = self.f;
        if f.p.lossless {
            let (l, nz) = Self::raw_levels(&self.raw::<16>(pl, 4 * x, 4 * y, 4, along(mode)), 4, 0, 0, 0);
            lv[..16].copy_from_slice(&l);
            return nz as u32;
        }
        let mut c = Al([0 as Coef; 16]);
        // SAFETY: the 4x4 block is inside both planes; `c` holds 16 coefficients.
        unsafe {
            let dst = self.rec[pl].add(y * 4 * self.rs + x * 4);
            pixel::sub_dct4(self.src[pl].add(y * 4 * self.ss + x * 4), self.ss, dst, self.rs, c.0.as_mut_ptr());
            let nz = self.quant4(&mut c.0, &q, 0, categories(pl)[2]);
            if nz == 0 {
                lv[..16].fill(0);
                return 0;
            }
            lv[..16].copy_from_slice(&zigzag4(&c.0));
            dequant4(&mut c.0, &f.qt.v4[q.m], q.div6, false);
            f.dsp.idct4_add(dst, self.rs, c.0.as_mut_ptr());
            nz
        }
    }

    /// As [`Self::tq_rec4`] for an 8x8 block (`x`, `y` in 8x8 units).
    #[inline(always)]
    fn tq_rec8(&self, pl: usize, x: usize, y: usize, q: Qp, mode: u8, lv: &mut [i16]) -> u32 {
        let f = self.f;
        if f.p.lossless {
            let r = self.raw::<64>(pl, 8 * x, 8 * y, 8, along(mode));
            for (l, &at) in lv.iter_mut().zip(&ZIGZAG8) {
                *l = r[at as usize];
            }
            return r.iter().filter(|&&l| l != 0).count() as u32;
        }
        let mut c = Al([0 as Coef; 64]);
        // SAFETY: the 8x8 block is inside both planes; `c` holds 64 coefficients.
        unsafe {
            let dst = self.rec[pl].add(y * 8 * self.rs + x * 8);
            let src = self.src[pl].add(y * 8 * self.ss + x * 8);
            let mask = self.tq8(src, dst, &mut c.0, &q, self.rdoq, categories(pl)[3]);
            if mask == 0 {
                lv[..64].fill(0);
                return 0;
            }
            scan8(&c.0, mask, (&mut lv[..64]).try_into().unwrap());
            dequant8(&mut c.0, &f.qt.v8[q.m], q.div6);
            f.dsp.idct8_add(dst, self.rs, c.0.as_mut_ptr());
            mask.count_ones()
        }
    }

    /// Store the coefficient counts of 8x8 transform block `b8` in the 4x4 array the
    /// way the entropy coder in use counts them.
    #[inline(always)]
    pub(crate) fn set_nnz8(&self, pl: usize, b8: usize, lv: &[i16], nz: u32) {
        let (st, nnz) = (self.f.st, self.counts(pl));
        let (x, y) = (self.mbx * 4 + (b8 & 1) * 2, self.mby * 4 + (b8 >> 1) * 2);
        let idx = st.g.b4(x, y);
        let s4 = st.g.s4;
        if self.f.p.cabac || nz == 0 {
            let n = nz.min(64) as u8;
            for o in [0, 1, s4, s4 + 1] {
                nnz.set(idx + o, n);
            }
        } else {
            for (k, o) in [0, 1, s4, s4 + 1].into_iter().enumerate() {
                let n = (0..16).filter(|i| lv[4 * i + k] != 0).count();
                nnz.set(idx + o, n as u8);
            }
        }
    }

    tuned!(fn enc_i4x4 = enc_i4x4_body, enc_i4x4_avx2, enc_i4x4_base(&mut .self, md: &mut MbData, limit: u32) -> Option<u32>);

    /// Intra 4x4: choose a mode per block by SATD and encode it. Gives up (returning
    /// `None`) as soon as the cost reaches `limit`.
    #[inline(always)]
    fn enc_i4x4_body(&mut self, md: &mut MbData, limit: u32) -> Option<u32> {
        let f = self.f;
        let st = f.st;
        let g = st.g;
        let q = qparams(self.qp, true);
        let lambda = self.lambda;
        let fast = f.p.subme <= 1;
        let modes_rd = self.modes_rd();
        let mut cost = lambda * 4;
        let mut dist = 0u64;
        let mut cbp = 0u8;
        let w4 = g.mb_w * 4;
        for z in 0..16 {
            let (x, y) = (BLK_XY[z].0 as usize, BLK_XY[z].1 as usize);
            let (fx, fy) = (self.mbx * 4 + x, self.mby * 4 + y);
            let idx = g.b4(fx, fy);
            let (top, left) = (fy > 0, fx > 0);
            let topright = top && if y == 0 { fx + 1 < w4 } else { x < 3 && !(x == 1 && (y == 1 || y == 3)) };
            // The macroblock above on the right is not refreshed yet.
            let stale = self.last_fresh && x == 3 && y == 0;
            let (ma, mb) = (st.i4mode.get(idx - 1), st.i4mode.get(idx - g.s4));
            let pm = if ma < 0 || mb < 0 { 2 } else { ma.min(mb) };
            let mut best = (2i8, u32::MAX);
            let mut best_px = [0 as Px; 16];
            let mut all = [u32::MAX; 9];
            // SAFETY: the block and its available neighbours are inside the planes; the
            // scratch buffer holds a 4x4 block.
            unsafe {
                let dst = self.rec[0].add(y * 4 * self.rs + x * 4);
                let src = self.src[0].add(y * 4 * self.ss + x * 4);
                let e = edge4(dst, self.rs as isize, top, left, top && left, topright);
                let tmp = self.tmp.0.as_mut_ptr();
                let first = if f.p.lossless {
                    [0, 1, 2].map(|m| {
                        pred_nxn::<4>(tmp, 4, m, &e, top, left);
                        raw_cost(src, self.ss, tmp, 4, 4, 4, along(m))
                    })
                } else {
                    first_modes::<4>(src, self.ss, &e, top, left)
                };
                for mode in 0i8..9 {
                    let ok = match mode {
                        0 | 3 | 7 => top,
                        1 | 8 => left,
                        2 => true,
                        _ => top && left,
                    };
                    if !ok
                        || (stale && (mode == 3 || mode == 7))
                        || (mode > 2 && mode != pm && fast && !NEAR[best.0 as usize][mode as usize])
                    {
                        continue;
                    }
                    let c = if mode < 3 {
                        first[mode as usize]
                    } else {
                        pred_nxn::<4>(tmp, 4, mode as u8, &e, top, left);
                        if f.p.lossless {
                            raw_cost(src, self.ss, tmp, 4, 4, 4, Along::No)
                        } else {
                            pixel::satd4(src, self.ss, tmp, 4)
                        }
                    } + lambda * if mode == pm { 1 } else { 4 };
                    all[mode as usize] = c;
                    if c < best.1 {
                        best = (mode, c);
                        if mode >= 3 {
                            std::ptr::copy_nonoverlapping(tmp, best_px.as_mut_ptr(), 16);
                        }
                    }
                }
                if modes_rd {
                    best = self.best_mode::<4, _>((x, y), all, pm, q, |to, m| {
                        pred_nxn::<4>(to, self.rs as isize, m as u8, &e, top, left)
                    });
                } else if best.0 < 3 {
                    pred_nxn::<4>(dst, self.rs as isize, best.0 as u8, &e, top, left);
                } else {
                    pixel::copy(dst, self.rs, best_px.as_ptr(), 4, 4, 4);
                }
            }
            cost += best.1;
            // Where nothing better is tried (`ultrafast`): give up when a quarter takes more than its share.
            if cost >= limit || (fast && !f.p.i8x8 && z == 3 && cost as u64 * 7 > limit as u64 * 2) {
                return None;
            }
            st.i4mode.set(idx, best.0);
            md.imode[z] = if best.0 == pm {
                -1
            } else if best.0 < pm {
                best.0
            } else {
                best.0 - 1
            };
            let nz = self.tq_rec4(0, x, y, q, best.0 as u8, &mut md.luma[16 * z..16 * z + 16]);
            st.nnz.set(idx, nz as u8);
            if self.enough != u64::MAX && z & 3 == 3 {
                dist += self.ssd8(z >> 2);
                if dist > self.enough {
                    return None;
                }
            }
            if nz != 0 {
                cbp |= 1 << (z >> 2);
            }
        }
        md.cbp = cbp;
        Some(cost)
    }

    tuned!(fn enc_i8x8 = enc_i8x8_body, enc_i8x8_avx2, enc_i8x8_base(&mut .self, md: &mut MbData, limit: u32) -> Option<u32>);

    /// Intra 8x8, as [`Self::enc_i4x4`].
    #[inline(always)]
    fn enc_i8x8_body(&mut self, md: &mut MbData, limit: u32) -> Option<u32> {
        let f = self.f;
        let st = f.st;
        let g = st.g;
        let q = qparams(self.qp, true);
        let lambda = self.lambda;
        let fast = f.p.subme <= 1;
        let modes_rd = self.modes_rd();
        let mut cost = lambda * 4;
        let mut dist = 0u64;
        let mut cbp = 0u8;
        for b in 0..4 {
            let (x, y) = (b & 1, b >> 1);
            let (fx, fy) = (self.mbx * 4 + 2 * x, self.mby * 4 + 2 * y);
            let idx = g.b4(fx, fy);
            let (top, left) = (fy > 0, fx > 0);
            let topright = match b {
                0 => top,
                1 => top && self.mbx + 1 < g.mb_w,
                2 => true,
                _ => false,
            };
            let (ma, mb) = (st.i4mode.get(idx - 1), st.i4mode.get(idx - g.s4));
            let pm = if ma < 0 || mb < 0 { 2 } else { ma.min(mb) };
            let mut best = (2i8, u32::MAX);
            let mut best_px = [0 as Px; 64];
            let mut all = [u32::MAX; 9];
            // SAFETY: the block and its available neighbours are inside the planes; the
            // scratch buffer holds an 8x8 block.
            unsafe {
                let dst = self.rec[0].add(y * 8 * self.rs + x * 8);
                let src = self.src[0].add(y * 8 * self.ss + x * 8);
                let e = edge8(dst, self.rs as isize, top, left, top && left, topright);
                let tmp = self.tmp.0.as_mut_ptr();
                let first = if f.p.lossless {
                    [0, 1, 2].map(|m| {
                        pred_nxn::<8>(tmp, 8, m, &e, top, left);
                        raw_cost(src, self.ss, tmp, 8, 8, 8, along(m))
                    })
                } else {
                    first_modes::<8>(src, self.ss, &e, top, left)
                };
                for mode in 0i8..9 {
                    let ok = match mode {
                        0 | 3 | 7 => top,
                        1 | 8 => left,
                        2 => true,
                        _ => top && left,
                    };
                    if !ok || (mode > 2 && mode != pm && fast && !NEAR[best.0 as usize][mode as usize]) {
                        continue;
                    }
                    let c = if mode < 3 {
                        first[mode as usize]
                    } else {
                        pred_nxn::<8>(tmp, 8, mode as u8, &e, top, left);
                        if f.p.lossless {
                            raw_cost(src, self.ss, tmp, 8, 8, 8, Along::No)
                        } else {
                            pixel::satd(src, self.ss, tmp, 8, 8, 8)
                        }
                    } + lambda * if mode == pm { 1 } else { 4 };
                    all[mode as usize] = c;
                    if c < best.1 {
                        best = (mode, c);
                        if mode >= 3 {
                            std::ptr::copy_nonoverlapping(tmp, best_px.as_mut_ptr(), 64);
                        }
                    }
                }
                if modes_rd {
                    best = self.best_mode::<8, _>((x, y), all, pm, q, |to, m| {
                        pred_nxn::<8>(to, self.rs as isize, m as u8, &e, top, left)
                    });
                } else if best.0 < 3 {
                    pred_nxn::<8>(dst, self.rs as isize, best.0 as u8, &e, top, left);
                } else {
                    pixel::copy(dst, self.rs, best_px.as_ptr(), 8, 8, 8);
                }
            }
            cost += best.1;
            if cost >= limit {
                return None;
            }
            for o in [0, 1, g.s4, g.s4 + 1] {
                st.i4mode.set(idx + o, best.0);
            }
            md.imode[b] = if best.0 == pm {
                -1
            } else if best.0 < pm {
                best.0
            } else {
                best.0 - 1
            };
            let lv = &mut md.luma[64 * b..64 * b + 64];
            let nz = self.tq_rec8(0, x, y, q, best.0 as u8, lv);
            self.set_nnz8(0, b, lv, nz);
            if self.enough != u64::MAX {
                dist += self.ssd8(b);
                if dist > self.enough {
                    return None;
                }
            }
            if nz != 0 {
                cbp |= 1 << b;
            }
        }
        md.cbp = cbp;
        Some(cost)
    }

    tuned!(pub(crate) fn enc_chroma = enc_chroma_body, enc_chroma_avx2, enc_chroma_base(&mut .self, md: &mut MbData, intra: bool) -> u8);

    /// Transform, quantise and reconstruct both chroma planes (prediction in the
    /// reconstruction planes). Returns the chroma coded block pattern and updates the
    /// chroma neighbour arrays.
    #[inline(always)]
    fn enc_chroma_body(&mut self, md: &mut MbData, intra: bool) -> u8 {
        if self.f.p.lossless {
            self.enc_chroma_raw(md, intra)
        } else if self.f.p.mb_ch == 16 {
            self.enc_chroma_n::<16, 128>(md, intra)
        } else {
            self.enc_chroma_n::<8, 64>(md, intra)
        }
    }

    /// [`Self::enc_chroma`] without loss.
    fn enc_chroma_raw(&mut self, md: &mut MbData, intra: bool) -> u8 {
        let st = self.f.st;
        let blocks = self.f.p.mb_ch / 2;
        let along = match md.chroma_mode {
            1 if intra => Along::Right,
            2 if intra => Along::Down,
            _ => Along::No,
        };
        let (mut any_ac, mut any_dc) = (false, 0u8);
        for pl in 0..2 {
            let mut r = [0; 128];
            if blocks == 8 {
                r = self.raw::<128>(1 + pl, 0, 0, 8, along);
            } else {
                r[..64].copy_from_slice(&self.raw::<64>(1 + pl, 0, 0, 8, along));
            }
            let mut dc = [0; 8];
            for b in 0..blocks {
                let at = if blocks == 8 { CHROMA422_DC_SCAN[b] as usize } else { b };
                dc[b] = r[(at >> 1) * 32 + (at & 1) * 4];
                let nz;
                (md.chroma_ac[pl][b], nz) = Self::raw_levels(&r, 8, 4 * (b & 1), 4 * (b >> 1), 1);
                st.nnzc[pl].set(st.g.chroma(self.mbx, self.mby, b), nz);
                any_ac |= nz != 0;
            }
            md.chroma_dc[pl] = dc;
            any_dc |= ((dc != [0; 8]) as u8) << (1 + pl);
        }
        let mbi = st.g.mb(self.mbx, self.mby);
        st.dcf.set(mbi, (st.dcf.get(mbi) & 1) | any_dc);
        match (any_ac, any_dc) {
            (true, _) => 2,
            (_, 0) => 0,
            _ => 1,
        }
    }

    /// The quantiser of the chroma DC levels.
    #[inline(always)]
    pub(crate) fn chroma_dc_q(&self, intra: bool) -> Qp {
        qparams(self.qpc() + if self.f.p.mb_ch == 16 { 3 } else { 0 }, intra)
    }

    /// Chroma DC levels in scan order from the DC coefficients of the `n` blocks (the other
    /// levels are 0).
    #[inline(always)]
    pub(crate) fn chroma_dc_levels(&self, dc: &[Coef; 8], n: usize, q: &Qp) -> [i16; 8] {
        let mf = self.f.qt.mf4[q.m][0] as u32;
        let mut out = [0i16; 8];
        if n == 4 {
            let h = hadamard2(std::array::from_fn(|i| dc[i] as i32));
            for (o, h) in out.iter_mut().zip(h) {
                *o = quant_dc(h, mf, q.bias, q.shift) as i16;
            }
        } else {
            let h = hadamard2x4(dc.map(|v| v as i32));
            for (o, &at) in out.iter_mut().zip(&CHROMA422_DC_SCAN) {
                *o = quant_dc(h[at as usize], mf, q.bias, q.shift) as i16;
            }
        }
        out
    }

    /// [`Self::enc_chroma`] for chroma blocks of `H` rows, `N` samples.
    #[inline(always)]
    fn enc_chroma_n<const H: usize, const N: usize>(&mut self, md: &mut MbData, intra: bool) -> u8 {
        let f = self.f;
        let st = f.st;
        let blocks = H / 2;
        let qd = self.chroma_dc_q(intra);
        let q = qparams(self.qpc(), intra);
        let v = &f.qt.v4[q.m];
        let mut coef = Al([[0 as Coef; N]; 2]);
        let mut dcl = [[0i16; 8]; 2];
        let mut nz = [[0u8; 8]; 2];
        let mut any_ac = false;
        let mut any_dc = 0u8;
        for pl in 0..2 {
            if !intra && !self.rdoq {
                // SAFETY: the chroma block is inside both planes.
                let sad = unsafe { pixel::sad(self.src[1 + pl], self.ssc, self.rec[1 + pl], self.rsc, 8, H) };
                // No AC coefficient survives below `zsad4`; the DC values are at most the SAD.
                if sad <= f.qt.zsad4[self.qpc() as usize]
                    && (sad as u64 * f.qt.mf4[qd.m][0] as u64 + 2 * qd.bias as u64) < (1u64 << (qd.shift + 1))
                {
                    continue;
                }
            }
            let mut dc = [0 as Coef; 8];
            let mut mask = 0;
            for (k, c) in coef.0[pl].as_chunks_mut::<64>().0.iter_mut().enumerate() {
                // SAFETY: the chroma block, one or two of 8x8 samples, is inside both planes.
                let (d, m) = unsafe {
                    let src = (self.src[1 + pl].add(8 * k * self.ssc), self.ssc);
                    let rec = (self.rec[1 + pl].add(8 * k * self.rsc) as *const Px, self.rsc);
                    self.tq4::<true>(src, rec, c, &q, self.rdoq, 4)
                };
                dc[4 * k..][..4].copy_from_slice(&d);
                for (b, nz) in nz[pl][4 * k..][..4].iter_mut().enumerate() {
                    *nz = ((m >> (16 * b)) as u16).count_ones() as u8;
                }
                mask |= m;
            }
            if f.bare > 0 {
                coef.0[pl] = [0; N];
                nz[pl] = [0; 8];
            }
            if !intra && mask != 0 {
                // Drop a plane's AC coefficients when they are few and small.
                if coef.0[pl].as_chunks::<64>().0.iter().map(decimate_ac).sum::<u32>() < 7 {
                    coef.0[pl] = [0; N];
                    nz[pl] = [0; 8];
                }
            }
            any_ac |= nz[pl].iter().any(|&n| n != 0);
            dcl[pl] = self.chroma_dc_levels(&dc, blocks, &qd);
            if dcl[pl] != [0; 8] {
                any_dc |= 2 << pl;
            }
        }
        let cbp = if any_ac {
            2
        } else if any_dc != 0 {
            1
        } else {
            0
        };
        md.chroma_dc = dcl;
        let mbi = st.g.mb(self.mbx, self.mby);
        st.dcf.set(mbi, (st.dcf.get(mbi) & 1) | any_dc);
        for pl in 0..2 {
            let mut dcq = [0 as Coef; 8];
            if any_dc & (2 << pl) != 0 {
                let v0 = f.qt.v4[qd.m][0];
                if H == 16 {
                    let mut raster = [0; 8];
                    for (l, &at) in dcl[pl].iter().zip(&CHROMA422_DC_SCAN) {
                        raster[at as usize] = *l;
                    }
                    dcq = idct_dequant_chroma_dc422(raster, v0, qd.div6);
                } else {
                    let d = idct_dequant_chroma_dc(*dcl[pl].first_chunk().unwrap(), v0, qd.div6);
                    dcq[..4].copy_from_slice(&d);
                }
            }
            for b in 0..blocks {
                st.nnzc[pl].set(st.g.chroma(self.mbx, self.mby, b), nz[pl][b]);
            }
            for (k, c) in coef.0[pl].as_chunks_mut::<64>().0.iter_mut().enumerate() {
                // (Nobody reads the AC levels of a macroblock that has none.)
                if any_ac {
                    let mut lv = [0; 64];
                    pixel::scan4x4(c, &mut lv);
                    md.chroma_ac[pl][4 * k..4 * k + 4].copy_from_slice(lv.as_chunks::<16>().0);
                }
                let dc = dcq.as_chunks::<4>().0[k];
                if dc != [0; 4] || nz[pl][4 * k..4 * k + 4] != [0; 4] {
                    // SAFETY: the 8x8 block is inside the plane.
                    unsafe {
                        let dst = self.rec[1 + pl].add(8 * k * self.rsc);
                        pixel::add_residual4(&f.dsp, dst, self.rsc, c, v, q.div6, Some(&dc));
                    }
                }
            }
        }
        cbp
    }

    /// Write the neighbour arrays of an intra macroblock.
    fn finish_intra(&mut self, md: &mut MbData) {
        let st = self.f.st;
        let g = st.g;
        let mbi = g.mb(self.mbx, self.mby);
        st.class.set(mbi, md.class);
        st.cbp.set(mbi, md.cbp);
        st.qp.set(mbi, md.qp);
        st.chroma_mode.set(mbi, md.chroma_mode);
        st.t8x8.set(mbi, md.t8x8 as u8);
        st.nzmask.set(mbi, 0xffff);
        st.uni.set(mbi, 0);
        if md.class != I16X16 {
            st.dcf.set(mbi, st.dcf.get(mbi) & !1);
        }
        for y in 0..4 {
            for x in 0..4 {
                let idx = g.b4(self.mbx * 4 + x, self.mby * 4 + y);
                if md.class == I16X16 {
                    st.i4mode.set(idx, 2);
                }
                for l in 0..2 {
                    st.mv[l].set(idx, [0; 2]);
                    st.mvd[l].set(idx, [0; 2]);
                }
            }
        }
        for y in 0..2 {
            for x in 0..2 {
                let idx = g.b8(self.mbx * 2 + x, self.mby * 2 + y);
                st.refi[0].set(idx, -1);
                st.refi[1].set(idx, -1);
                st.direct8.set(idx, 0);
            }
        }
    }
}
