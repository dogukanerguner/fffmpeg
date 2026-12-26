//! Constants of ISO/IEC 11172-3 and 13818-3 for layer II.

/// Bit rates in kbit/s by `bitrate_index` - 1.
pub const BITRATES: [u16; 14] = [32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384];
/// The same for the half sample rates of MPEG-2.
pub const BITRATES_LSF: [u16; 14] = [8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160];

/// By `sampling_frequency`.
pub const SAMPLE_RATES: [u32; 3] = [44100, 48000, 32000];
pub const SAMPLE_RATES_LSF: [u32; 3] = [22050, 24000, 16000];

/// How samples of a sub-band are quantised.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quantiser {
    pub levels: u32,
    /// Bits for three successive samples.
    pub bits: u32,
    /// Do the three samples share one code word?
    pub grouped: bool,
}

const fn grouped(levels: u32, bits: u32) -> Quantiser {
    Quantiser { levels, bits, grouped: true }
}

const fn plain(bits: u32) -> Quantiser {
    Quantiser { levels: (1 << bits) - 1, bits: 3 * bits, grouped: false }
}

/// Table B.4: all quantisers by number of levels.
pub const QUANTISERS: [Quantiser; 17] = [
    grouped(3, 5),
    grouped(5, 7),
    plain(3),
    grouped(9, 10),
    plain(4),
    plain(5),
    plain(6),
    plain(7),
    plain(8),
    plain(9),
    plain(10),
    plain(11),
    plain(12),
    plain(13),
    plain(14),
    plain(15),
    plain(16),
];

/// What the bit allocation of a sub-band can say.
#[derive(Debug, PartialEq)]
pub struct Choices {
    /// Size of the allocation code.
    pub code_bits: u32,
    /// Indices into [`QUANTISERS`] of the codes from 1.
    pub quantisers: &'static [u8],
}

/// Bit allocation table: choices from each sub-band on, and the number of sub-bands.
pub struct Allocation {
    rows: &'static [(usize, Choices)],
    pub subbands: usize,
}

impl Allocation {
    pub fn choices(&self, subband: usize) -> &'static Choices {
        &self.rows.iter().rfind(|r| r.0 <= subband).unwrap_or(&self.rows[0]).1
    }
}

const fn choices(code_bits: u32, quantisers: &'static [u8]) -> Choices {
    Choices { code_bits, quantisers }
}

/// Tables B.2a and B.2b.
const HIGH: &[(usize, Choices)] = &[
    (0, choices(4, &[0, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16])),
    (3, choices(4, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16])),
    (11, choices(3, &[0, 1, 2, 3, 4, 5, 16])),
    (23, choices(2, &[0, 1, 16])),
];
/// Tables B.2c and B.2d.
const LOW: &[(usize, Choices)] =
    &[(0, choices(4, &[0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15])), (2, choices(3, &[0, 1, 3, 4, 5, 6, 7]))];
/// ISO/IEC 13818-3 table B.1.
const LSF: &[(usize, Choices)] = &[
    (0, choices(4, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14])),
    (4, choices(3, &[0, 1, 3, 4, 5, 6, 7])),
    (11, choices(2, &[0, 1, 3])),
];

/// The allocation table for a sample rate and a bit rate (kbit/s) per channel.
pub fn allocation(sample_rate: u32, kbps: u32) -> Allocation {
    let (rows, subbands) = match (sample_rate, kbps) {
        (..32000, _) => (LSF, 30),
        (32000, ..56) => (LOW, 12),
        (_, ..56) => (LOW, 8),
        (48000, _) | (_, ..96) => (HIGH, 27),
        _ => (HIGH, 30),
    };
    Allocation { rows, subbands }
}

/// First half and middle of the analysis window (table C.1) in units of 2^-21, with the
/// sign changes every 64 values that the standard has in it. The other half mirrors it.
pub const WINDOW: [i32; 257] = [
    0, -1, -1, -1, -1, -1, -1, -2, -2, -2, -2, -3, -3, -4, -4, -5, //
    -5, -6, -7, -7, -8, -9, -10, -11, -13, -14, -16, -17, -19, -21, -24, -26, //
    -29, -31, -35, -38, -41, -45, -49, -53, -58, -63, -68, -73, -79, -85, -91, -97, //
    -104, -111, -117, -125, -132, -139, -147, -154, -161, -169, -176, -183, -190, -196, -202, -208, //
    213, 218, 222, 225, 227, 228, 228, 227, 224, 221, 215, 208, 200, 189, 177, 163, //
    146, 127, 106, 83, 57, 29, -2, -36, -72, -111, -153, -197, -244, -294, -347, -401, //
    -459, -519, -581, -645, -711, -779, -848, -919, -991, -1064, -1137, -1210, -1283, -1356, -1428, -1498, //
    -1567, -1634, -1698, -1759, -1817, -1870, -1919, -1962, -2001, -2032, -2057, -2075, -2085, -2087, -2080,
    -2063, //
    2037, 2000, 1952, 1893, 1822, 1739, 1644, 1535, 1414, 1280, 1131, 970, 794, 605, 402, 185, //
    -45, -288, -545, -814, -1095, -1388, -1692, -2006, -2330, -2663, -3004, -3351, -3705, -4063, -4425, -4788, //
    -5153, -5517, -5879, -6237, -6589, -6935, -7271, -7597, -7910, -8209, -8491, -8755, -8998, -9219, -9416,
    -9585, //
    -9727, -9838, -9916, -9959, -9966, -9935, -9863, -9750, -9592, -9389, -9139, -8840, -8492, -8092, -7640,
    -7134, //
    6574, 5959, 5288, 4561, 3776, 2935, 2037, 1082, 70, -998, -2122, -3300, -4533, -5818, -7154, -8540, //
    -9975, -11455, -12980, -14548, -16155, -17799, -19478, -21189, -22929, -24694, -26482, -28289, -30112, -31947,
    -33791, -35640, //
    -37489, -39336, -41176, -43006, -44821, -46617, -48390, -50137, -51853, -53534, -55178, -56778, -58333, -59838,
    -61289, -62684, //
    -64019, -65290, -66494, -67629, -68692, -69679, -70590, -71420, -72169, -72835, -73415, -73908, -74313, -74630,
    -74856, -74992, //
    75038,
];

/// Value of a scale factor index (table B.1).
pub fn scale_factor(index: u8) -> f32 {
    2f32.powf(1.0 - index as f32 / 3.0)
}
