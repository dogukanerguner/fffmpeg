//! CABAC: arithmetic decoder and context tables (H.265 clause 9.3).

// Offsets of the syntax elements in the context array.
pub const SAO_MERGE: usize = 0;
pub const SAO_TYPE: usize = 1;
pub const SPLIT_CU: usize = 2;
pub const TRANSQUANT_BYPASS: usize = 5;
pub const CU_SKIP: usize = 6;
pub const PRED_MODE: usize = 9;
pub const PART_MODE: usize = 10;
pub const PREV_INTRA_LUMA: usize = 14;
pub const INTRA_CHROMA: usize = 15;
pub const RQT_ROOT_CBF: usize = 16;
pub const MERGE_FLAG: usize = 17;
pub const MERGE_IDX: usize = 18;
pub const INTER_PRED_IDC: usize = 19;
pub const REF_IDX: usize = 24;
pub const MVP_FLAG: usize = 26;
pub const SPLIT_TRANSFORM: usize = 27;
pub const CBF_LUMA: usize = 30;
pub const CBF_CHROMA: usize = 32;
pub const MVD_GREATER0: usize = 36;
pub const MVD_GREATER1: usize = 37;
pub const CU_QP_DELTA: usize = 38;
pub const TRANSFORM_SKIP: usize = 40;
pub const LAST_X: usize = 42;
pub const LAST_Y: usize = 60;
pub const CODED_SUB_BLOCK: usize = 78;
pub const SIG_COEFF: usize = 82;
pub const GREATER1: usize = 124;
pub const GREATER2: usize = 148;
pub const CONTEXTS: usize = 154;

/// Initial values by initType (tables 9-5 to 9-37); 154 where a type has no such element.
#[rustfmt::skip]
const INIT: [[u8; CONTEXTS]; 3] = [
    [
        153, 200, 139, 141, 157, 154, 154, 154, 154, 154,
        184, 154, 154, 154, 184, 63, 154, 154, 154,
        154, 154, 154, 154, 154, 154, 154, 154, 153, 138, 138, 111, 141, 94, 138, 182, 154,
        154, 154, 154, 154, 139, 139,
        110, 110, 124, 125, 140, 153, 125, 127, 140, 109, 111, 143, 127, 111, 79, 108, 123, 63,
        110, 110, 124, 125, 140, 153, 125, 127, 140, 109, 111, 143, 127, 111, 79, 108, 123, 63,
        91, 171, 134, 141,
        111, 111, 125, 110, 110, 94, 124, 108, 124, 107, 125, 141, 179, 153, 125, 107, 125, 141, 179, 153, 125,
        107, 125, 141, 179, 153, 125, 140, 139, 182, 182, 152, 136, 152, 136, 153, 136, 139, 111, 136, 139, 111,
        140, 92, 137, 138, 140, 152, 138, 139, 153, 74, 149, 92, 139, 107, 122, 152, 140, 179, 166, 182, 140, 227, 122, 197,
        138, 153, 136, 167, 152, 152,
    ],
    [
        153, 185, 107, 139, 126, 154, 197, 185, 201, 149,
        154, 139, 154, 154, 154, 152, 79, 110, 122,
        95, 79, 63, 31, 31, 153, 153, 168, 124, 138, 94, 153, 111, 149, 107, 167, 154,
        140, 198, 154, 154, 139, 139,
        125, 110, 94, 110, 95, 79, 125, 111, 110, 78, 110, 111, 111, 95, 94, 108, 123, 108,
        125, 110, 94, 110, 95, 79, 125, 111, 110, 78, 110, 111, 111, 95, 94, 108, 123, 108,
        121, 140, 61, 154,
        155, 154, 139, 153, 139, 123, 123, 63, 153, 166, 183, 140, 136, 153, 154, 166, 183, 140, 136, 153, 154,
        166, 183, 140, 136, 153, 154, 170, 153, 123, 123, 107, 121, 107, 121, 167, 151, 183, 140, 151, 183, 140,
        154, 196, 196, 167, 154, 152, 167, 182, 182, 134, 149, 136, 153, 121, 136, 137, 169, 194, 166, 167, 154, 167, 137, 182,
        107, 167, 91, 122, 107, 167,
    ],
    [
        153, 160, 107, 139, 126, 154, 197, 185, 201, 134,
        154, 139, 154, 154, 183, 152, 79, 154, 137,
        95, 79, 63, 31, 31, 153, 153, 168, 224, 167, 122, 153, 111, 149, 92, 167, 154,
        169, 198, 154, 154, 139, 139,
        125, 110, 124, 110, 95, 94, 125, 111, 111, 79, 125, 126, 111, 111, 79, 108, 123, 93,
        125, 110, 124, 110, 95, 94, 125, 111, 111, 79, 125, 126, 111, 111, 79, 108, 123, 93,
        121, 140, 61, 154,
        170, 154, 139, 153, 139, 123, 123, 63, 124, 166, 183, 140, 136, 153, 154, 166, 183, 140, 136, 153, 154,
        166, 183, 140, 136, 153, 154, 170, 153, 138, 138, 122, 121, 122, 121, 167, 151, 183, 140, 151, 183, 140,
        154, 196, 167, 167, 154, 152, 167, 182, 182, 134, 149, 136, 153, 121, 136, 122, 169, 208, 166, 167, 154, 152, 167, 182,
        107, 167, 91, 107, 107, 167,
    ],
];

/// `rangeTabLPS[pStateIdx][qCodIRangeIdx]`.
#[rustfmt::skip]
static RANGE_LPS: [[u8; 4]; 64] = [
    [128, 176, 208, 240],
    [128, 167, 197, 227],
    [128, 158, 187, 216],
    [123, 150, 178, 205],
    [116, 142, 169, 195],
    [111, 135, 160, 185],
    [105, 128, 152, 175],
    [100, 122, 144, 166],
    [95, 116, 137, 158],
    [90, 110, 130, 150],
    [85, 104, 123, 142],
    [81, 99, 117, 135],
    [77, 94, 111, 128],
    [73, 89, 105, 122],
    [69, 85, 100, 116],
    [66, 80, 95, 110],
    [62, 76, 90, 104],
    [59, 72, 86, 99],
    [56, 69, 81, 94],
    [53, 65, 77, 89],
    [51, 62, 73, 85],
    [48, 59, 69, 80],
    [46, 56, 66, 76],
    [43, 53, 63, 72],
    [41, 50, 59, 69],
    [39, 48, 56, 65],
    [37, 45, 54, 62],
    [35, 43, 51, 59],
    [33, 41, 48, 56],
    [32, 39, 46, 53],
    [30, 37, 43, 50],
    [29, 35, 41, 48],
    [27, 33, 39, 45],
    [26, 31, 37, 43],
    [24, 30, 35, 41],
    [23, 28, 33, 39],
    [22, 27, 32, 37],
    [21, 26, 30, 35],
    [20, 24, 29, 33],
    [19, 23, 27, 31],
    [18, 22, 26, 30],
    [17, 21, 25, 28],
    [16, 20, 23, 27],
    [15, 19, 22, 25],
    [14, 18, 21, 24],
    [14, 17, 20, 23],
    [13, 16, 19, 22],
    [12, 15, 18, 21],
    [12, 14, 17, 20],
    [11, 14, 16, 19],
    [11, 13, 15, 18],
    [10, 12, 15, 17],
    [10, 12, 14, 16],
    [9, 11, 13, 15],
    [9, 11, 12, 14],
    [8, 10, 12, 14],
    [8, 9, 11, 13],
    [7, 9, 11, 12],
    [7, 9, 10, 12],
    [7, 8, 10, 11],
    [6, 8, 9, 11],
    [6, 7, 9, 10],
    [6, 7, 8, 9],
    [2, 2, 2, 2],
];

/// The next state (`pStateIdx << 1 | valMps`) after the more and the less probable symbol.
static NEXT: [[u8; 128]; 2] = {
    const LPS: [u8; 64] = [
        0, 0, 1, 2, 2, 4, 4, 5, 6, 7, 8, 9, 9, 11, 11, 12, 13, 13, 15, 15, 16, 16, 18, 18, 19, 19, 21, 21, 22, 22, 23,
        24, 24, 25, 26, 26, 27, 27, 28, 29, 29, 30, 30, 30, 31, 32, 32, 33, 33, 33, 34, 34, 35, 35, 35, 36, 36, 36, 37,
        37, 37, 38, 38, 63,
    ];
    let mut t = [[0; 128]; 2];
    let mut s = 0;
    while s < 128 {
        let (p, mps) = (s >> 1, s & 1);
        t[0][s] = ((if p < 62 { p + 1 } else { p }) << 1 | mps) as u8;
        t[1][s] = LPS[p] << 1 | (if p == 0 { mps ^ 1 } else { mps }) as u8;
        s += 1;
    }
    t
};

pub type Contexts = [u8; CONTEXTS];

/// Contexts for a slice of `init_type` with this quantiser (9.3.2.2).
pub fn init_contexts(init_type: usize, qp: i32) -> Contexts {
    let qp = qp.clamp(0, 51);
    INIT[init_type].map(|v| {
        let slope = (v >> 4) as i32 * 5 - 45;
        let offset = (((v & 15) as i32) << 3) - 16;
        let pre = (((slope * qp) >> 4) + offset).clamp(1, 126);
        if pre <= 63 {
            ((63 - pre) << 1) as u8
        } else {
            ((pre - 64) << 1 | 1) as u8
        }
    })
}

/// The arithmetic decoder. `value` holds the offset with `avail` further bits behind it.
#[derive(Clone)]
pub struct Cabac<'a> {
    data: &'a [u8],
    pos: usize,
    value: u64,
    avail: i32,
    range: u32,
    pub ctx: Contexts,
}

impl<'a> Cabac<'a> {
    pub fn new(data: &'a [u8], at: usize, ctx: Contexts) -> Cabac<'a> {
        let mut c = Cabac { data, pos: at, value: 0, avail: 0, range: 510, ctx };
        c.start(at);
        c
    }

    /// Begin anew at a byte position.
    pub fn start(&mut self, at: usize) {
        (self.pos, self.value, self.avail, self.range) = (at, 0, -9, 510);
        self.refill();
    }

    /// More data than there is was used.
    pub fn overrun(&self) -> bool {
        self.position() > self.data.len() + 2
    }

    /// The first byte that was not touched yet: where a terminating bin leaves the reader.
    pub fn position(&self) -> usize {
        (self.pos * 8 - self.avail.max(0) as usize).div_ceil(8)
    }

    pub fn data(&self) -> &'a [u8] {
        self.data
    }

    #[inline]
    fn refill(&mut self) {
        // six bytes leave room for the nine bits of the offset
        while self.avail <= 40 {
            self.value = self.value << 8 | self.data.get(self.pos).copied().unwrap_or(0) as u64;
            self.pos += 1;
            self.avail += 8;
        }
    }

    #[inline]
    pub fn bin(&mut self, ctx: usize) -> bool {
        let state = self.ctx[ctx];
        let lps = RANGE_LPS[(state >> 1) as usize][(self.range >> 6 & 3) as usize] as u32;
        self.range -= lps;
        let scaled = (self.range as u64) << self.avail;
        let bit = if self.value < scaled {
            self.ctx[ctx] = NEXT[0][state as usize];
            let shift = (self.range < 256) as u32;
            self.range <<= shift;
            self.avail -= shift as i32;
            state & 1
        } else {
            self.value -= scaled;
            self.ctx[ctx] = NEXT[1][state as usize];
            let shift = lps.leading_zeros() - 23;
            self.range = lps << shift;
            self.avail -= shift as i32;
            state & 1 ^ 1
        };
        if self.avail < 8 {
            self.refill();
        }
        bit != 0
    }

    #[inline]
    pub fn bypass(&mut self) -> bool {
        self.avail -= 1;
        let scaled = (self.range as u64) << self.avail;
        let bit = self.value >= scaled;
        if bit {
            self.value -= scaled;
        }
        if self.avail < 8 {
            self.refill();
        }
        bit
    }

    #[inline]
    pub fn bypass_bits(&mut self, n: u32) -> u32 {
        (0..n).fold(0, |v, _| v << 1 | self.bypass() as u32)
    }

    pub fn terminate(&mut self) -> bool {
        self.range -= 2;
        let scaled = (self.range as u64) << self.avail;
        if self.value >= scaled {
            return true;
        }
        if self.range < 256 {
            self.range <<= 1;
            self.avail -= 1;
            if self.avail < 8 {
                self.refill();
            }
        }
        false
    }

    /// k-th order Exp-Golomb code of bypass bins.
    pub fn exp_golomb(&mut self, mut k: u32) -> u32 {
        let mut v = 0u32;
        while k < 31 && self.bypass() {
            v += 1 << k;
            k += 1;
        }
        v + self.bypass_bits(k)
    }
}
