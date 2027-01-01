//! Orders of coefficients, and which earlier ones each takes its context from (sections 9.3.2, 10.1).
use crate::tables::*;

/// One coefficient in the order of coding.
#[derive(Clone, Copy)]
pub struct Entry {
    pub pos: u16,
    /// Positions of the two neighbours.
    pub near: [u16; 2],
    /// Six times the band, where its contexts begin.
    pub band: u16,
}

const fn build<const N: usize>(scan: &[u16; N], n: usize, kind: usize) -> [Entry; N] {
    let mut out = [Entry { pos: 0, near: [0, 0], band: 0 }; N];
    let mut c = 0;
    while c < N {
        let pos = scan[c] as usize;
        let (i, j) = (pos / n, pos % n);
        let near = if c == 0 {
            [0, 0]
        } else if i > 0 && j > 0 {
            let above = ((i - 1) * n + j) as u16;
            let left = (i * n + j - 1) as u16;
            match kind {
                2 => [above, above],
                1 => [left, left],
                _ => [above, left],
            }
        } else if i > 0 {
            [((i - 1) * n + j) as u16; 2]
        } else {
            [(i * n + j - 1) as u16; 2]
        };
        out[c] = Entry { pos: pos as u16, near, band: 6 * band(if n == 4 { 0 } else { 1 }, c) as u16 };
        c += 1;
    }
    out
}

static D4: [Entry; 16] = build(&DEFAULT_SCAN_4X4, 4, 0);
static R4: [Entry; 16] = build(&ROW_SCAN_4X4, 4, 1);
static C4: [Entry; 16] = build(&COL_SCAN_4X4, 4, 2);
static D8: [Entry; 64] = build(&DEFAULT_SCAN_8X8, 8, 0);
static R8: [Entry; 64] = build(&ROW_SCAN_8X8, 8, 1);
static C8: [Entry; 64] = build(&COL_SCAN_8X8, 8, 2);
static D16: [Entry; 256] = build(&DEFAULT_SCAN_16X16, 16, 0);
static R16: [Entry; 256] = build(&ROW_SCAN_16X16, 16, 1);
static C16: [Entry; 256] = build(&COL_SCAN_16X16, 16, 2);
static D32: [Entry; 1024] = build(&DEFAULT_SCAN_32X32, 32, 0);

/// By size and type of the transform (0 DCT, 1 ADST in columns, 2 in rows, 3 both).
pub static SCANS: [[&[Entry]; 4]; 4] =
    [[&D4, &R4, &C4, &D4], [&D8, &R8, &C8, &D8], [&D16, &R16, &C16, &D16], [&D32; 4]];

/// The band of a coefficient by its place in the order; those from 21 on are in band 5.
pub static BAND_4X4: [u8; 16] = [0, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 5, 5, 5];
pub static BAND_LARGE: [u8; 21] = [0, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4];

#[inline(always)]
pub const fn band(tx: usize, c: usize) -> usize {
    if tx == 0 {
        BAND_4X4[c & 15] as usize
    } else if c < 21 {
        BAND_LARGE[c] as usize
    } else {
        5
    }
}
