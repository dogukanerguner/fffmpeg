//! Per-picture macroblock state: what the entropy coder writes for each macroblock
//! and the neighbour information every stage reads (prediction, context selection,
//! deblocking).
use crate::frame::Shared;

pub const I4X4: u8 = 0;
pub const I8X8: u8 = 1;
pub const I16X16: u8 = 2;
/// P or B macroblock with explicit motion.
pub const INTER: u8 = 3;
/// P_Skip or B_Skip.
pub const SKIP: u8 = 4;
/// B_Direct_16x16 (direct prediction with a residual).
pub const DIRECT: u8 = 5;
/// Outside the picture.
pub const UNAVAIL: u8 = 0xff;

#[inline(always)]
pub fn is_intra(class: u8) -> bool {
    class <= I16X16
}

/// Partition shapes of inter macroblocks.
pub const PART_16X16: u8 = 0;
pub const PART_16X8: u8 = 1;
pub const PART_8X16: u8 = 2;
pub const PART_8X8: u8 = 3;

/// Prediction direction of a partition.
pub const PRED_L0: u8 = 0;
pub const PRED_L1: u8 = 1;
pub const PRED_BI: u8 = 2;
/// Direct prediction of an 8x8 sub-macroblock of B_8x8.
pub const PRED_DIRECT: u8 = 3;

/// The levels of a chroma plane of 4:4:4 video, which is coded like luma: as `luma` and
/// `luma_dc` of [`MbData`].
#[derive(Clone)]
#[repr(C, align(32))]
pub struct Levels {
    pub luma: [i16; 256],
    pub dc: [i16; 16],
}

/// Everything the entropy coder needs to write one macroblock.
#[derive(Clone)]
#[repr(C, align(32))]
pub struct MbData {
    /// Luma levels in scan order: 16 per 4x4 block in decoding order, or 64 per 8x8 block.
    pub luma: [i16; 256],
    /// Intra16x16 luma DC levels in scan order.
    pub luma_dc: [i16; 16],
    /// Chroma DC levels in scan order `[plane][position]`: four, eight with 4:2:2.
    pub chroma_dc: [[i16; 8]; 2],
    /// Chroma levels `[plane][block][scan position]`; position 0 is unused.
    pub chroma_ac: [[[i16; 16]; 8]; 2],
    /// Motion vector differences `[list][partition]` (per 8x8 block for `PART_8X8`).
    pub mvd: [[[i16; 2]; 4]; 2],
    /// Reference indices `[list][partition]`.
    pub ref_idx: [[i8; 4]; 2],
    /// Prediction direction per partition.
    pub pred: [u8; 4],
    /// Intra 4x4 / 8x8 modes as coded: -1 = the predicted mode, else `rem_intra_pred_mode`.
    pub imode: [i8; 16],
    pub class: u8,
    pub part: u8,
    pub i16_mode: u8,
    pub chroma_mode: u8,
    pub t8x8: bool,
    /// Coded block pattern: luma in bits 0..4, chroma (0..=2) in bits 4..6.
    pub cbp: u8,
    /// The QP the residual was quantised with.
    pub qp: u8,
}

impl MbData {
    pub fn new() -> MbData {
        MbData {
            luma: [0; 256],
            luma_dc: [0; 16],
            chroma_dc: [[0; 8]; 2],
            chroma_ac: [[[0; 16]; 8]; 2],
            mvd: [[[0; 2]; 4]; 2],
            ref_idx: [[-1; 4]; 2],
            pred: [0; 4],
            imode: [-1; 16],
            class: SKIP,
            part: 0,
            i16_mode: 0,
            chroma_mode: 0,
            t8x8: false,
            cbp: 0,
            qp: 26,
        }
    }

    /// Does the macroblock carry `mb_qp_delta`?
    #[inline(always)]
    pub fn has_qp_delta(&self) -> bool {
        self.class == I16X16 || (self.cbp != 0 && self.class != SKIP)
    }
}

impl Default for MbData {
    fn default() -> Self {
        Self::new()
    }
}

/// Index helpers for the bordered neighbour arrays: one extra row on top and one
/// extra column on each side, so that `index - 1`, `index - stride` and
/// `index - stride + n` are always valid and name an "unavailable" entry outside the
/// picture.
#[derive(Clone, Copy)]
pub struct Geom {
    pub mb_w: usize,
    pub mb_h: usize,
    /// Stride of the 4x4 block arrays.
    pub s4: usize,
    /// Stride of the 8x8 block arrays.
    pub s8: usize,
    /// Stride of the macroblock arrays.
    pub smb: usize,
    /// Rows of 4x4 chroma blocks in a macroblock.
    pub c4: usize,
}

impl Geom {
    /// `mb_ch`: rows of a macroblock's chroma blocks.
    pub fn new(mb_w: usize, mb_h: usize, mb_ch: usize) -> Geom {
        Geom { mb_w, mb_h, s4: mb_w * 4 + 2, s8: mb_w * 2 + 2, smb: mb_w + 2, c4: mb_ch / 4 }
    }
    /// Index of 4x4 chroma block `b` (raster order) of a macroblock; the neighbours are 1 and
    /// `s8` before it.
    #[inline(always)]
    pub fn chroma(&self, mbx: usize, mby: usize, b: usize) -> usize {
        self.b8(mbx * 2 + (b & 1), mby * self.c4 + (b >> 1))
    }
    /// Index of 4x4 block (`x`, `y`) (picture coordinates in 4x4 units).
    #[inline(always)]
    pub fn b4(&self, x: usize, y: usize) -> usize {
        (y + 1) * self.s4 + x + 1
    }
    #[inline(always)]
    pub fn b8(&self, x: usize, y: usize) -> usize {
        (y + 1) * self.s8 + x + 1
    }
    #[inline(always)]
    pub fn mb(&self, x: usize, y: usize) -> usize {
        (y + 1) * self.smb + x + 1
    }
    /// Index into the 8x8 arrays of the 8x8 block containing 4x4 block index `i4`.
    #[inline(always)]
    pub fn b4_to_b8(&self, i4: usize) -> usize {
        let (row, col) = (i4 / self.s4, i4 % self.s4);
        // Row 0 / column 0 are the border; (col + 1) / 2 maps border and blocks alike.
        row.div_ceil(2) * self.s8 + col.div_ceil(2)
    }
}

/// Neighbour state of the picture being coded.
pub struct MbState {
    pub g: Geom,
    // ---- per macroblock (bordered)
    pub class: Shared<u8>,
    pub cbp: Shared<u8>,
    /// Effective QP (the QP the decoder associates with the macroblock).
    pub qp: Shared<u8>,
    pub chroma_mode: Shared<u8>,
    pub t8x8: Shared<u8>,
    /// Coded block flags of the DC blocks: bit 0 luma DC, bit 1 Cb DC, bit 2 Cr DC.
    pub dcf: Shared<u8>,
    /// Per 4x4 luma block (raster order within the macroblock): has coefficients, for
    /// deblocking (all four bits of an 8x8 transform block are equal).
    pub nzmask: Shared<u16>,
    /// The macroblock is inter predicted with one motion for all of it.
    pub uni: Shared<u8>,
    /// What a wide motion search has brought: 0 there was none, 1 nothing, 2 a better vector.
    pub wide: Shared<u8>,
    // ---- per 4x4 block (bordered)
    /// Number of coefficients as the entropy coder counts them; 0x80 outside the picture.
    pub nnz: Shared<u8>,
    pub i4mode: Shared<i8>,
    pub mv: [Shared<[i16; 2]>; 2],
    /// Absolute motion vector differences, saturated.
    pub mvd: [Shared<[u8; 2]>; 2],
    // ---- per 8x8 block (bordered)
    /// Reference index: -1 unused / intra, -2 outside the picture.
    pub refi: [Shared<i8>; 2],
    /// The block is direct predicted (B_Skip, B_Direct_16x16, direct sub-macroblock).
    pub direct8: Shared<u8>,
    /// Chroma coefficient counts per 4x4 chroma block, `[plane]`, see [`Geom::chroma`]; with 4:4:4
    /// as `nnz`.
    pub nnzc: [Shared<u8>; 2],
    // ---- unbordered, per macroblock
    pub mb: Shared<MbData>,
    /// The levels of Cb and Cr (only with 4:4:4).
    pub full: Shared<[Levels; 2]>,
}

impl MbState {
    /// `mb_c`: columns and rows of a macroblock's chroma blocks.
    pub fn new(mb_w: usize, mb_h: usize, mb_c: [usize; 2]) -> MbState {
        let g = Geom::new(mb_w, mb_h, mb_c[1]);
        let n4 = g.s4 * (mb_h * 4 + 1);
        let full = mb_c[0] == 16;
        let nc = if full { n4 } else { g.s8 * (mb_h * g.c4 + 1) };
        let n8 = g.s8 * (mb_h * 2 + 1);
        let nmb = g.smb * (mb_h + 1);
        MbState {
            g,
            class: Shared::new(nmb, UNAVAIL),
            cbp: Shared::new(nmb, 0x0f),
            qp: Shared::new(nmb, 0),
            chroma_mode: Shared::new(nmb, 0),
            t8x8: Shared::new(nmb, 0),
            dcf: Shared::new(nmb, 0),
            nzmask: Shared::new(nmb, 0),
            uni: Shared::new(nmb, 0),
            wide: Shared::new(nmb, 0),
            nnz: Shared::new(n4, 0x80),
            i4mode: Shared::new(n4, -1),
            mv: [Shared::new(n4, [0; 2]), Shared::new(n4, [0; 2])],
            mvd: [Shared::new(n4, [0; 2]), Shared::new(n4, [0; 2])],
            refi: [Shared::new(n8, -2), Shared::new(n8, -2)],
            direct8: Shared::new(n8, 0),
            nnzc: [Shared::new(nc, 0x80), Shared::new(nc, 0x80)],
            mb: Shared::new(mb_w * mb_h, MbData::new()),
            full: Shared::new(
                if full { mb_w * mb_h } else { 0 },
                [(); 2].map(|_| Levels { luma: [0; 256], dc: [0; 16] }),
            ),
        }
    }
}
