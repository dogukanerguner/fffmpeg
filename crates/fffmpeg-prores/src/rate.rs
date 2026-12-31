//! How large a picture gets, and which quantiser each slice takes.
//!
//! ffmpeg's encoders give every slice about the same number of bytes, whatever is in it. Here
//! a *picture* gets the bytes that theirs would take (as measured on their output), and the
//! slices share them so that the error is spread evenly: one quantiser for the picture, a
//! little finer in smooth slices, where errors are seen first.

/// The matrices of the profiles, as ffmpeg's encoders write them into the frame header.
pub mod matrices {
    use crate::header::Matrix;

    /// 422 Proxy: next to nothing is left of the high frequencies. Its chroma differs in the
    /// last weights before them.
    pub static PROXY: Matrix = [
        4, 7, 9, 11, 13, 14, 15, 63, 7, 7, 11, 12, 14, 15, 63, 63, 9, 11, 13, 14, 15, 63, 63, 63, 11, 11, 13, 14, 63,
        63, 63, 63, 11, 13, 14, 63, 63, 63, 63, 63, 13, 14, 63, 63, 63, 63, 63, 63, 13, 63, 63, 63, 63, 63, 63, 63, 63,
        63, 63, 63, 63, 63, 63, 63,
    ];
    pub static PROXY_CHROMA: Matrix = [
        4, 7, 9, 11, 13, 14, 63, 63, 7, 7, 11, 12, 14, 63, 63, 63, 9, 11, 13, 14, 63, 63, 63, 63, 11, 11, 13, 14, 63,
        63, 63, 63, 11, 13, 14, 63, 63, 63, 63, 63, 13, 14, 63, 63, 63, 63, 63, 63, 13, 63, 63, 63, 63, 63, 63, 63, 63,
        63, 63, 63, 63, 63, 63, 63,
    ];
    pub static LT: Matrix = [
        4, 5, 6, 7, 9, 11, 13, 15, 5, 5, 7, 8, 11, 13, 15, 17, 6, 7, 9, 11, 13, 15, 15, 17, 7, 7, 9, 11, 13, 15, 17,
        19, 7, 9, 11, 13, 14, 16, 19, 23, 9, 11, 13, 14, 16, 19, 23, 29, 9, 11, 13, 15, 17, 21, 28, 35, 11, 13, 16, 17,
        21, 28, 35, 41,
    ];
    pub static STANDARD: Matrix = [
        4, 4, 5, 5, 6, 7, 7, 9, 4, 4, 5, 6, 7, 7, 9, 9, 5, 5, 6, 7, 7, 9, 9, 10, 5, 5, 6, 7, 7, 9, 9, 10, 5, 6, 7, 7,
        8, 9, 10, 12, 6, 7, 7, 8, 9, 10, 12, 15, 6, 7, 7, 9, 10, 11, 14, 17, 7, 7, 9, 10, 11, 14, 17, 21,
    ];
    pub static HQ: Matrix = [
        4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 4, 4, 4, 4, 4,
        4, 5, 5, 4, 4, 4, 4, 4, 5, 5, 6, 4, 4, 4, 4, 5, 5, 6, 7, 4, 4, 4, 4, 5, 6, 7, 7,
    ];
    /// Luma of 4444 XQ in `prores` and `prores_aw`.
    pub static XQ: Matrix = [
        2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 2, 2, 2, 2,
        2, 3, 3, 2, 2, 2, 2, 2, 3, 3, 3, 2, 2, 2, 2, 3, 3, 3, 4, 2, 2, 2, 2, 3, 3, 4, 4,
    ];
}

/// Those encoders cut the fraction of a level off, where ours rounds. For the same error
/// they need smaller steps, by this factor.
pub const ROUNDED: f32 = 1.5;

/// No slice is quantised by more (as a `quantization_index`).
pub const COARSEST: f32 = 144.0;

/// Bits for a macroblock in `prores_ks`, by the number of macroblocks of the frame.
pub fn bits_ks(profile: u8, mbs: usize) -> f32 {
    let sizes: [f32; 6] = match mbs {
        0..=1620 => [309.0, 726.0, 1055.0, 1569.0, 2346.0, 3509.0],
        1621..=2700 => [250.0, 566.0, 814.0, 1221.0, 1828.0, 2731.0],
        2701..=6030 => [227.0, 495.0, 715.0, 1076.0, 1601.0, 2394.0],
        _ => [202.0, 445.0, 641.0, 986.0, 1427.0, 2133.0],
    };
    sizes[usize::from(profile.min(5))]
}

/// The same for `prores_aw`: what lies in the middle of the sizes it leaves alone.
pub fn bits_aw(profile: u8) -> f32 {
    [255.0, 531.0, 880.0, 1356.0, 1754.0, 2505.0][usize::from(profile.min(5))]
}

/// The quantisers `prores_aw` stays between.
pub fn range_aw(profile: u8) -> (f32, f32) {
    [(8.0, 13.0), (3.0, 9.0), (2.0, 6.0), (1.0, 6.0), (1.0, 5.0), (1.0, 4.0)][usize::from(profile.min(5))]
}

/// How the size of a picture is found.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Size {
    /// This quantiser for all slices.
    Fixed(f32),
    /// Never more than `bits` for a macroblock, and never more than a slice takes in ffmpeg's
    /// encoder with its finest quantiser, `finest`. `coarsest` goes before the size.
    Limit { bits: f32, finest: f32, coarsest: f32 },
}

/// Of the size measured on noise, what ffmpeg's encoder takes for camera pictures.
pub const USED: f32 = 0.975;
