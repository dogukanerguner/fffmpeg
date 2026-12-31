//! What a decoder knows about how a picture was coded, for an encoder that codes the same
//! picture again (`-guided` of `libfffh264`): the decisions of the source stream per
//! macroblock. They are predictions, never facts: the references of the source are its own
//! reconstructed pictures, and whoever uses a hint has to measure it against its own.
//!
//! A frame only carries hints when its decoder was asked for them, and loses them in every
//! filter that builds a new frame.

/// The macroblock is intra coded with 4x4 or 8x8 blocks ([`T8X8`] tells which).
pub const INTRA_NXN: u16 = 1 << 0;
/// The macroblock is intra coded in one piece.
pub const INTRA_16: u16 = 1 << 1;
pub const PCM: u16 = 1 << 2;
pub const INTRA: u16 = INTRA_NXN | INTRA_16 | PCM;
pub const P16X16: u16 = 1 << 3;
pub const P16X8: u16 = 1 << 4;
pub const P8X16: u16 = 1 << 5;
pub const P8X8: u16 = 1 << 6;
/// Nothing was coded for the macroblock (P skip, B skip).
pub const SKIP: u16 = 1 << 7;
/// Its motion was derived, not coded (B direct, B skip).
pub const DIRECT: u16 = 1 << 8;
/// The 8x8 transform.
pub const T8X8: u16 = 1 << 9;

/// The decisions of the source stream for one picture.
#[derive(Clone, Debug, Default)]
pub struct MbHints {
    pub mb_w: usize,
    pub mb_h: usize,
    /// A number that names this picture among those of its decoder; `ref_id` uses the same.
    pub id: i32,
    /// 1 I, 2 P, 3 B; 0 unknown.
    pub pict_type: u8,
    /// Size of the coded picture in bits (0: unknown).
    pub bits: u32,
    /// Flags per macroblock, see the constants of this module.
    pub mb_type: Vec<u16>,
    /// Quantiser per macroblock (empty: unknown).
    pub qp: Vec<u8>,
    /// Per list, the motion vector (quarter samples) of every 8x8 block, four per macroblock
    /// in raster order of the picture's 8x8 blocks (`2 * mb_w` per row). Of blocks that are
    /// split further it is the vector of the top left 4x4 block.
    pub mv: [Vec<[i16; 2]>; 2],
    /// Per list and 8x8 block in the same order, the `id` of the picture the vector points
    /// into; -1: the list is not used.
    pub ref_id: [Vec<i32>; 2],
}
