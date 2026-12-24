//! Constant tables of ATSC A/52 / ETSI TS 102 366 (clause and table numbers refer to the
//! latter) and tables computed from the formulas given there.
use std::sync::OnceLock;

/// Nominal bit rates in kbit/s, indexed by `frmsizecod >> 1` (Table 4.13).
pub const BITRATES: [u16; 19] =
    [32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640];
pub const SAMPLE_RATES: [u32; 3] = [48000, 44100, 32000];
/// Full bandwidth channels per `acmod` (Table 4.3).
pub const FBW_CHANNELS: [u8; 8] = [2, 1, 2, 3, 3, 4, 4, 5];

/// Tables 6.6 – 6.11.
pub const SLOW_DECAY: [i32; 4] = [0x0f, 0x11, 0x13, 0x15];
pub const FAST_DECAY: [i32; 4] = [0x3f, 0x53, 0x67, 0x7b];
pub const SLOW_GAIN: [i32; 4] = [0x540, 0x4d8, 0x478, 0x410];
pub const DB_PER_BIT: [i32; 4] = [0x000, 0x700, 0x900, 0xb00];
pub const FLOOR: [i32; 8] = [0x2f0, 0x2b0, 0x270, 0x230, 0x1f0, 0x170, 0x0f0, -2048];
pub const FAST_GAIN: [i32; 8] = [0x080, 0x100, 0x180, 0x200, 0x280, 0x300, 0x380, 0x400];

/// Number of bit allocation bands (Table 6.12).
pub const BANDS: usize = 50;
/// First bin of every bit allocation band, plus the end of the last one (Table 6.12).
pub const BAND_START: [u8; BANDS + 1] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 31, 34,
    37, 40, 43, 46, 49, 55, 61, 67, 73, 79, 85, 97, 109, 121, 133, 157, 181, 205, 229, 253,
];

/// Bin to band (Table 6.13), derived from [`BAND_START`].
pub const BIN_TO_BAND: [u8; 256] = {
    let mut t = [49u8; 256];
    let mut band = 0;
    while band < BANDS {
        let mut bin = BAND_START[band] as usize;
        while bin < BAND_START[band + 1] as usize {
            t[bin] = band as u8;
            bin += 1;
        }
        band += 1;
    }
    t
};

/// Log-addition table (Table 6.14).
pub const LOG_ADD: [u8; 260] = [
    64, 63, 62, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 52, 51, 50, 49, 48, 47, 47, 46, 45, 44, 44, 43, 42, 41, 41, 40,
    39, 38, 38, 37, 36, 36, 35, 35, 34, 33, 33, 32, 32, 31, 30, 30, 29, 29, 28, 28, 27, 27, 26, 26, 25, 25, 24, 24, 23,
    23, 22, 22, 21, 21, 21, 20, 20, 19, 19, 19, 18, 18, 18, 17, 17, 17, 16, 16, 16, 15, 15, 15, 14, 14, 14, 13, 13, 13,
    13, 12, 12, 12, 12, 11, 11, 11, 11, 10, 10, 10, 10, 10, 9, 9, 9, 9, 9, 8, 8, 8, 8, 8, 8, 7, 7, 7, 7, 7, 7, 6, 6, 6,
    6, 6, 6, 6, 6, 5, 5, 5, 5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

/// Hearing threshold per sample rate code and band (Table 6.15).
pub const HEARING_THRESHOLD: [[i16; BANDS]; 3] = [
    [
        1232, 1232, 1088, 1024, 992, 960, 944, 944, 928, 928, 928, 928, 928, 912, 912, 912, 896, 896, 880, 880, 864,
        864, 848, 848, 832, 832, 816, 800, 784, 768, 752, 752, 752, 752, 768, 784, 832, 912, 992, 1056, 1120, 1168,
        1184, 1120, 1088, 1088, 1312, 2048, 2112, 2112,
    ],
    [
        1264, 1264, 1120, 1040, 992, 976, 960, 944, 944, 928, 928, 928, 928, 928, 912, 912, 912, 896, 896, 896, 880,
        880, 864, 864, 848, 848, 832, 832, 800, 784, 768, 752, 752, 752, 752, 768, 800, 848, 912, 992, 1056, 1104,
        1184, 1168, 1120, 1088, 1152, 1584, 2112, 2112,
    ],
    [
        1408, 1408, 1200, 1104, 1056, 1008, 992, 976, 960, 944, 944, 944, 928, 928, 928, 928, 928, 928, 928, 928, 912,
        912, 912, 912, 896, 896, 896, 880, 864, 848, 832, 816, 800, 784, 768, 752, 752, 752, 768, 784, 816, 848, 960,
        1040, 1136, 1184, 1120, 1088, 1104, 1248,
    ],
];

/// Bit allocation pointers (Table 6.16).
pub const BAP_TAB: [u8; 64] = [
    0, 1, 1, 1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11,
    11, 11, 11, 12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15, 15,
];

/// High efficiency bit allocation pointers (Table E.2.1).
pub const HEBAP_TAB: [u8; 64] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 8, 8, 8, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 13, 13, 13, 13, 14,
    14, 14, 14, 15, 15, 15, 15, 16, 16, 16, 16, 17, 17, 17, 17, 18, 18, 18, 18, 18, 18, 18, 18, 19, 19, 19, 19, 19, 19,
    19, 19, 19,
];

/// Mantissa bits per bap for the ungrouped quantizers (Table 6.17); 0 for bap 0, 1, 2 and 4.
pub const BAP_BITS: [u8; 16] = [0, 0, 0, 3, 0, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16];

/// Bits per mantissa (GAQ) or per vector of six (VQ) for every hebap (Table E.2.2).
pub const HEBAP_BITS: [u8; 20] = [0, 2, 3, 4, 5, 7, 8, 9, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14, 16];

/// Remapping constant `a` for gain 1, hebap 8..=19 (Table E.2.6).
pub const GAQ_REMAP_1: [i16; 12] =
    [0x1249, 0x0889, 0x0421, 0x0208, 0x0102, 0x0081, 0x0040, 0x0020, 0x0010, 0x0008, 0x0002, 0x0000];
/// Remapping constants `(a, b for x < 0)` for gains 2 and 4, hebap 8..=16 (Table E.2.6);
/// `b` for `x >= 0` is 0x4000 (gain 2) or 0x2000 (gain 4).
pub const GAQ_REMAP_2_4: [[(i16, i16); 2]; 9] = [
    [(0xd555u16 as i16, 0xeaabu16 as i16), (0xedb7u16 as i16, 0xfb6eu16 as i16)],
    [(0xc925u16 as i16, 0xd249u16 as i16), (0xe666u16 as i16, 0xeccdu16 as i16)],
    [(0xc444u16 as i16, 0xc889u16 as i16), (0xe319u16 as i16, 0xe632u16 as i16)],
    [(0xc211u16 as i16, 0xc421u16 as i16), (0xe186u16 as i16, 0xe30cu16 as i16)],
    [(0xc104u16 as i16, 0xc208u16 as i16), (0xe0c2u16 as i16, 0xe183u16 as i16)],
    [(0xc081u16 as i16, 0xc102u16 as i16), (0xe060u16 as i16, 0xe0c1u16 as i16)],
    [(0xc040u16 as i16, 0xc081u16 as i16), (0xe030u16 as i16, 0xe060u16 as i16)],
    [(0xc020u16 as i16, 0xc040u16 as i16), (0xe018u16 as i16, 0xe030u16 as i16)],
    [(0xc010u16 as i16, 0xc020u16 as i16), (0xe00cu16 as i16, 0xe018u16 as i16)],
];

/// First bin of the rematrixing bands (Tables 6.25 – 6.28).
pub const REMATRIX_BANDS: [usize; 5] = [13, 25, 37, 61, 253];

/// Default coupling band structure, by absolute coupling sub-band (Table E.1.12).
pub const DEFAULT_CPL_BAND_STRUCT: [u8; 18] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 1, 1];
/// Default spectral extension band structure, by absolute sub-band (Table E.1.10).
pub const DEFAULT_SPX_BAND_STRUCT: [u8; 17] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1];

/// Exponent strategies of the six blocks for every frame exponent strategy code
/// (Table E.1.9): 0 = reuse, 1 = D15, 2 = D25, 3 = D45.
pub const FRAME_EXP_STRATEGY: [[u8; 6]; 32] = [
    [1, 0, 0, 0, 0, 0],
    [1, 0, 0, 0, 0, 3],
    [1, 0, 0, 0, 2, 0],
    [1, 0, 0, 0, 3, 3],
    [2, 0, 0, 2, 0, 0],
    [2, 0, 0, 2, 0, 3],
    [2, 0, 0, 3, 2, 0],
    [2, 0, 0, 3, 3, 3],
    [2, 0, 1, 0, 0, 0],
    [2, 0, 2, 0, 0, 3],
    [2, 0, 2, 0, 2, 0],
    [2, 0, 2, 0, 3, 3],
    [2, 0, 3, 2, 0, 0],
    [2, 0, 3, 2, 0, 3],
    [2, 0, 3, 3, 2, 0],
    [2, 0, 3, 3, 3, 3],
    [3, 1, 0, 0, 0, 0],
    [3, 1, 0, 0, 0, 3],
    [3, 2, 0, 0, 2, 0],
    [3, 2, 0, 0, 3, 3],
    [3, 2, 0, 2, 0, 0],
    [3, 2, 0, 2, 0, 3],
    [3, 2, 0, 3, 2, 0],
    [3, 2, 0, 3, 3, 3],
    [3, 3, 1, 0, 0, 0],
    [3, 3, 2, 0, 0, 3],
    [3, 3, 2, 0, 2, 0],
    [3, 3, 2, 0, 3, 3],
    [3, 3, 3, 2, 0, 0],
    [3, 3, 3, 2, 0, 3],
    [3, 3, 3, 3, 2, 0],
    [3, 3, 3, 3, 3, 3],
];

/// Tables computed once at start-up.
pub struct Tabs {
    /// Grouped 3-level mantissas: 5-bit code → three values (Table 6.19).
    pub b1: [[i32; 3]; 32],
    /// Grouped 5-level mantissas: 7-bit code → three values (Table 6.20).
    pub b2: [[i32; 3]; 128],
    /// 7-level mantissas (Table 6.21).
    pub b3: [i32; 8],
    /// Grouped 11-level mantissas: 7-bit code → two values (Table 6.22).
    pub b4: [[i32; 2]; 128],
    /// 15-level mantissas (Table 6.23).
    pub b5: [i32; 16],
    /// `b3` and `b5` in one table, indexed by the low four bits of the code.
    pub b35: [[i32; 16]; 2],
    /// Gain of every `dynrng` word (clause 6.7.1.2).
    pub dynrng: [f32; 256],
    /// Rising half of the 512 point Kaiser-Bessel derived window (Table 6.33).
    pub window: [f32; 256],
    /// Spectral extension attenuation (Table E.2.12).
    pub spx_atten: [[f32; 3]; 32],
}

/// A symmetric quantizer level as a fraction of 2^23: `(2 * code - (levels - 1)) / levels`.
fn symmetric(code: i32, levels: i32) -> i32 {
    ((code - (levels >> 1)) * (1 << 24)) / levels
}

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    let q = x * x / 4.0;
    for k in 1..60 {
        term *= q / (k * k) as f64;
        sum += term;
        if term < sum * 1e-18 {
            break;
        }
    }
    sum
}

/// Rising half of a Kaiser-Bessel derived window of `2 * n` points.
pub fn kbd_window(n: usize, alpha: f64) -> Vec<f64> {
    let kernel: Vec<f64> = (0..=n)
        .map(|j| {
            let r = 2.0 * j as f64 / n as f64 - 1.0;
            bessel_i0(std::f64::consts::PI * alpha * (1.0 - r * r).max(0.0).sqrt())
        })
        .collect();
    let total: f64 = kernel.iter().sum();
    let mut acc = 0.0;
    (0..n)
        .map(|j| {
            acc += kernel[j];
            (acc / total).sqrt()
        })
        .collect()
}

pub fn tabs() -> &'static Tabs {
    static TABS: OnceLock<Box<Tabs>> = OnceLock::new();
    TABS.get_or_init(|| {
        let mut t = Box::new(Tabs {
            b1: [[0; 3]; 32],
            b2: [[0; 3]; 128],
            b3: [0; 8],
            b4: [[0; 2]; 128],
            b5: [0; 16],
            b35: [[0; 16]; 2],
            dynrng: [0.0; 256],
            window: [0.0; 256],
            spx_atten: [[0.0; 3]; 32],
        });
        for i in 0..32i32 {
            t.b1[i as usize] = [symmetric(i / 9, 3), symmetric((i % 9) / 3, 3), symmetric(i % 3, 3)];
        }
        for i in 0..128i32 {
            t.b2[i as usize] = [symmetric(i / 25, 5), symmetric((i % 25) / 5, 5), symmetric(i % 5, 5)];
            t.b4[i as usize] = [symmetric(i / 11, 11), symmetric(i % 11, 11)];
        }
        for i in 0..8 {
            t.b3[i as usize] = symmetric(i, 7);
        }
        for i in 0..16 {
            t.b5[i as usize] = symmetric(i, 15);
        }
        for i in 0..16 {
            // a 3-bit code read as a signed number keeps its value in the low three bits
            t.b35[0][i] = t.b3[i & 7];
            t.b35[1][i] = t.b5[i];
        }
        for i in 0..256usize {
            // 3 MSB: signed multiple of 6.02 dB, 5 LSB: linear fraction 0.1YYYYY.
            let x = ((i >> 5) as i32) - (((i >> 7) as i32) << 3) - 5;
            t.dynrng[i] = (2.0f64.powi(x) * ((i & 0x1f) | 0x20) as f64) as f32;
        }
        for (dst, w) in t.window.iter_mut().zip(kbd_window(256, 5.0)) {
            *dst = w as f32;
        }
        for i in 0..32 {
            for j in 0..3 {
                t.spx_atten[i][j] = 2.0f64.powf(-(((i + 1) * (j + 1)) as f64) / 15.0) as f32;
            }
        }
        t
    })
}
