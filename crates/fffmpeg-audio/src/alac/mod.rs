//! ALAC (Apple Lossless Audio Codec) encoder, from Apple's published format description
//! (the ALAC project's "ALACMagicCookieDescription" and the bitstream it documents).
//!
//! | module | contents |
//! |---|---|
//! | [`encoder`] | framing, stereo decorrelation, predictor search, the [`fffmpeg_core::Encoder`] |
//! | `predict` | the adaptive (sign-LMS) predictor, scalar and SIMD |
//! | `rice` | the adaptive Golomb-Rice coder |
pub mod encoder;
mod predict;
mod rice;
#[cfg(test)]
mod tests;
