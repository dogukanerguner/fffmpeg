//! Constant tables of ITU-T H.264 that are not specific to one entropy coder.

/// Frame zig-zag scan for 4x4 blocks: scan position -> raster index.
pub static ZIGZAG4: [u8; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

/// Frame zig-zag scan for 8x8 blocks: scan position -> raster index.
#[rustfmt::skip]
pub static ZIGZAG8: [u8; 64] = [
     0,  1,  8, 16,  9,  2,  3, 10, 17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

pub static DEFAULT_SCALING4: [[u8; 16]; 2] = [
    [6, 13, 13, 20, 20, 20, 28, 28, 28, 28, 32, 32, 32, 37, 37, 42],
    [10, 14, 14, 20, 20, 20, 24, 24, 24, 24, 27, 27, 27, 30, 30, 34],
];

#[rustfmt::skip]
pub static DEFAULT_SCALING8: [[u8; 64]; 2] = [
    [
         6, 10, 10, 13, 11, 13, 16, 16, 16, 16, 18, 18, 18, 18, 18, 23,
        23, 23, 23, 23, 23, 25, 25, 25, 25, 25, 25, 25, 27, 27, 27, 27,
        27, 27, 27, 27, 29, 29, 29, 29, 29, 29, 29, 31, 31, 31, 31, 31,
        31, 33, 33, 33, 33, 33, 36, 36, 36, 36, 38, 38, 38, 40, 40, 42,
    ],
    [
         9, 13, 13, 15, 13, 15, 17, 17, 17, 17, 19, 19, 19, 19, 19, 21,
        21, 21, 21, 21, 21, 22, 22, 22, 22, 22, 22, 22, 24, 24, 24, 24,
        24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 27, 27, 27, 27, 27,
        27, 28, 28, 28, 28, 28, 30, 30, 30, 30, 32, 32, 32, 33, 33, 35,
    ],
];

/// `normAdjust4x4(m, i, j)` classes: [both even, both odd, other].
pub static NORM_ADJUST4: [[u8; 3]; 6] =
    [[10, 16, 13], [11, 18, 14], [13, 20, 16], [14, 23, 18], [16, 25, 20], [18, 29, 23]];

/// `normAdjust8x8(m, i, j)` by position class (see `norm8_class`).
pub static NORM_ADJUST8: [[u8; 6]; 6] = [
    [20, 18, 32, 19, 25, 24],
    [22, 19, 35, 21, 28, 26],
    [26, 23, 42, 24, 33, 31],
    [28, 25, 45, 26, 35, 33],
    [32, 28, 51, 30, 40, 38],
    [36, 32, 58, 34, 46, 43],
];

pub const fn norm8_class(i: usize, j: usize) -> usize {
    if i & 3 == 0 && j & 3 == 0 {
        0
    } else if i & 1 == 1 && j & 1 == 1 {
        1
    } else if i & 3 == 2 && j & 3 == 2 {
        2
    } else if (i & 3 == 0 && j & 1 == 1) || (i & 1 == 1 && j & 3 == 0) {
        3
    } else if (i & 3 == 0 && j & 3 == 2) || (i & 3 == 2 && j & 3 == 0) {
        4
    } else {
        5
    }
}

/// Chroma QP as a function of `qPI` (Table 8-15).
#[rustfmt::skip]
pub static CHROMA_QP: [u8; 52] = [
     0,  1,  2,  3,  4,  5,  6,  7,  8,  9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 29, 30, 31, 32, 32, 33, 34, 34, 35, 35, 36, 36, 37, 37, 37, 38, 38, 38, 39, 39, 39, 39,
];

/// Deblocking `alpha'` (Table 8-16).
#[rustfmt::skip]
pub static ALPHA: [u8; 52] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 5, 6, 7, 8, 9, 10, 12, 13,
    15, 17, 20, 22, 25, 28, 32, 36, 40, 45, 50, 56, 63, 71, 80, 90, 101, 113, 127, 144, 162, 182, 203, 226, 255, 255,
];

/// Deblocking `beta'` (Table 8-16).
#[rustfmt::skip]
pub static BETA: [u8; 52] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4,
    6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16, 17, 17, 18, 18,
];

/// Deblocking `tC0'` for bS 1, 2, 3 (Table 8-17); index 0 is unused (-1 = no filtering).
#[rustfmt::skip]
pub static TC0: [[i8; 4]; 52] = [
    [-1, 0, 0, 0], [-1, 0, 0, 0], [-1, 0, 0, 0], [-1, 0, 0, 0], [-1, 0, 0, 0], [-1, 0, 0, 0], [-1, 0, 0, 0],
    [-1, 0, 0, 0], [-1, 0, 0, 0], [-1, 0, 0, 0], [-1, 0, 0, 0], [-1, 0, 0, 0], [-1, 0, 0, 0], [-1, 0, 0, 0],
    [-1, 0, 0, 0], [-1, 0, 0, 0], [-1, 0, 0, 0], [-1, 0, 0, 1], [-1, 0, 0, 1], [-1, 0, 0, 1], [-1, 0, 0, 1],
    [-1, 0, 1, 1], [-1, 0, 1, 1], [-1, 1, 1, 1], [-1, 1, 1, 1], [-1, 1, 1, 1], [-1, 1, 1, 1], [-1, 1, 1, 2],
    [-1, 1, 1, 2], [-1, 1, 1, 2], [-1, 1, 1, 2], [-1, 1, 2, 3], [-1, 1, 2, 3], [-1, 2, 2, 3], [-1, 2, 2, 4],
    [-1, 2, 3, 4], [-1, 2, 3, 4], [-1, 3, 3, 5], [-1, 3, 4, 6], [-1, 3, 4, 6], [-1, 4, 5, 7], [-1, 4, 5, 8],
    [-1, 4, 6, 9], [-1, 5, 7, 10], [-1, 6, 8, 11], [-1, 6, 8, 13], [-1, 7, 10, 14], [-1, 8, 11, 16],
    [-1, 9, 12, 18], [-1, 10, 13, 20], [-1, 11, 15, 23], [-1, 13, 17, 25],
];

/// `coded_block_pattern` mapping for `me(v)`, Intra_4x4 / Intra_8x8 macroblocks (4:2:0).
#[rustfmt::skip]
pub static GOLOMB_CBP_INTRA: [u8; 48] = [
    47, 31, 15, 0, 23, 27, 29, 30, 7, 11, 13, 14, 39, 43, 45, 46, 16, 3, 5, 10, 12, 19, 21, 26,
    28, 35, 37, 42, 44, 1, 2, 4, 8, 17, 18, 20, 24, 6, 9, 22, 25, 32, 33, 34, 36, 40, 38, 41,
];

/// `coded_block_pattern` mapping for `me(v)`, inter macroblocks (4:2:0).
#[rustfmt::skip]
pub static GOLOMB_CBP_INTER: [u8; 48] = [
    0, 16, 1, 2, 4, 8, 32, 3, 5, 10, 12, 15, 47, 7, 11, 13, 14, 6, 9, 31, 35, 37, 42, 44,
    33, 34, 36, 40, 39, 43, 45, 46, 17, 18, 20, 24, 19, 21, 26, 28, 23, 27, 29, 30, 22, 25, 38, 41,
];

/// 4x4 block index (decoding order, 8x8-wise z-scan) -> (x, y) in 4x4 units.
pub static BLK_XY: [(u8, u8); 16] = [
    (0, 0),
    (1, 0),
    (0, 1),
    (1, 1),
    (2, 0),
    (3, 0),
    (2, 1),
    (3, 1),
    (0, 2),
    (1, 2),
    (0, 3),
    (1, 3),
    (2, 2),
    (3, 2),
    (2, 3),
    (3, 3),
];

/// Index into the 8-wide neighbour caches for 4x4 block `n` (decoding order).
/// Cache position of block (x, y) is `12 + x + 8 * y`; left is `-1`, top is `-8`.
pub static SCAN8: [u8; 16] = [12, 13, 20, 21, 14, 15, 22, 23, 28, 29, 36, 37, 30, 31, 38, 39];

/// 4x4 block index (decoding order) -> raster index within the macroblock.
pub static BLK_RASTER: [u8; 16] = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15];

/// CABAC `significant_coeff_flag` context increments for 8x8 blocks, frame coding (Table 9-43).
#[rustfmt::skip]
pub static SIG_CTX_8X8: [u8; 63] = [
    0, 1, 2, 3, 4, 5, 5, 4, 4, 3, 3, 4, 4, 4, 5, 5,
    4, 4, 4, 4, 3, 3, 6, 7, 7, 7, 8, 9, 10, 9, 8, 7,
    7, 6, 11, 12, 13, 11, 6, 7, 8, 9, 14, 10, 9, 8, 6, 11,
    12, 13, 11, 6, 9, 14, 10, 9, 11, 12, 13, 11, 14, 10, 12,
];

/// CABAC `last_significant_coeff_flag` context increments for 8x8 blocks (Table 9-43).
#[rustfmt::skip]
pub static LAST_CTX_8X8: [u8; 63] = [
    0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4,
    5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8,
];

/// Maximum decoded picture buffer size in macroblocks per level (Table A-1), as
/// `(level_idc, MaxDpbMbs)`.
pub static LEVEL_MAX_DPB_MBS: [(u8, u32); 20] = [
    (9, 396),
    (10, 396),
    (11, 900),
    (12, 2376),
    (13, 2376),
    (20, 2376),
    (21, 4752),
    (22, 8100),
    (30, 8100),
    (31, 18000),
    (32, 20480),
    (40, 32768),
    (41, 32768),
    (42, 34816),
    (50, 110400),
    (51, 184320),
    (52, 184320),
    (60, 696320),
    (61, 696320),
    (62, 696320),
];

const fn transpose_scan<const N: usize>(scan: &[u8; N], w: usize) -> [u8; N] {
    let mut t = [0u8; N];
    let mut i = 0;
    while i < N {
        let p = scan[i] as usize;
        t[i] = ((p % w) * w + p / w) as u8;
        i += 1;
    }
    t
}

/// [`ZIGZAG4`] for coefficient blocks stored transposed (`block[x * 4 + y]`), the
/// layout the `*_tr` inverse transforms take.
pub static ZIGZAG4_T: [u8; 16] = transpose_scan(&ZIGZAG4, 4);
/// [`ZIGZAG8`] for transposed storage.
pub static ZIGZAG8_T: [u8; 64] = transpose_scan(&ZIGZAG8, 8);

/// Field scan for 4x4 blocks: scan position -> raster index.
pub static FIELD4: [u8; 16] = [0, 4, 1, 8, 12, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15];

/// Field scan for 8x8 blocks: scan position -> raster index.
#[rustfmt::skip]
pub static FIELD8: [u8; 64] = [
     0,  8, 16,  1,  9, 24, 32, 17,  2, 25, 40, 48, 56, 33, 10,  3,
    18, 41, 49, 57, 26, 11,  4, 19, 34, 42, 50, 58, 27, 12,  5, 20,
    35, 43, 51, 59, 28, 13,  6, 21, 36, 44, 52, 60, 29, 14, 22, 37,
    45, 53, 61, 30,  7, 15, 38, 46, 54, 62, 23, 31, 39, 47, 55, 63,
];

/// [`FIELD4`] for transposed storage.
pub static FIELD4_T: [u8; 16] = transpose_scan(&FIELD4, 4);
/// [`FIELD8`] for transposed storage.
pub static FIELD8_T: [u8; 64] = transpose_scan(&FIELD8, 8);

/// CABAC `significant_coeff_flag` context increments for 8x8 blocks, field coding (Table 9-43).
#[rustfmt::skip]
pub static SIG_CTX_8X8_FIELD: [u8; 63] = [
    0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 7, 7, 7, 8, 4, 5,
    6, 9, 10, 10, 8, 11, 12, 11, 9, 9, 10, 10, 8, 11, 12, 11,
    9, 9, 10, 10, 8, 11, 12, 11, 9, 9, 10, 10, 8, 13, 13, 9,
    9, 10, 10, 8, 13, 13, 9, 9, 10, 10, 14, 14, 14, 14, 14,
];

const fn split_scan8(scan: &[u8; 64]) -> [[u8; 16]; 4] {
    let mut t = [[0u8; 16]; 4];
    let mut i = 0;
    while i < 4 {
        let mut k = 0;
        while k < 16 {
            t[i][k] = scan[4 * k + i];
            k += 1;
        }
        i += 1;
    }
    t
}

/// The 8x8 scans split into the four interleaved 4x4 "blocks" CAVLC transmits.
pub static ZIGZAG8_CAVLC: [[u8; 16]; 4] = split_scan8(&ZIGZAG8_T);
pub static FIELD8_CAVLC: [[u8; 16]; 4] = split_scan8(&FIELD8_T);

/// `coded_block_pattern` by code number for video without a chroma part in it
/// (monochrome and 4:4:4): intra, inter.
pub static GOLOMB_CBP_LUMA: [[u8; 16]; 2] =
    [[15, 0, 7, 11, 13, 14, 3, 5, 10, 12, 1, 2, 4, 8, 6, 9], [0, 1, 2, 4, 8, 3, 5, 10, 12, 15, 7, 11, 13, 14, 6, 9]];

/// Positions (two to a row) of the eight chroma DC coefficients of 4:2:2.
pub static CHROMA422_DC_SCAN: [u8; 8] = [0, 2, 1, 4, 6, 3, 5, 7];
