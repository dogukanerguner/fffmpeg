//! # fffmpeg-ffv1
//!
//! FFV1, the lossless intra video codec of RFC 9043, as an encoder and a decoder:
//! versions 0, 1 and 3, Golomb-Rice and range coding, 8 to 16 bits.
//!
//! Both work on *chains*. A slice depends only on the slice at the same place in the
//! frame before it, up to the last key frame, so a batch of frames falls apart into one
//! independent job for each slice of the raster and each group of pictures.
#![deny(unsafe_code)]
use fffmpeg_core::{CodecDesc, CodecId, Registry};

pub mod config;
mod decoder;
mod encoder;
mod golomb;
mod line;
mod range;
mod simd;
#[cfg(test)]
mod tests;

pub use decoder::{describe, Description, Ffv1Decoder};
pub use encoder::Ffv1Encoder;

pub fn register(reg: &mut Registry) {
    reg.add_codec(CodecDesc {
        decoder: Some(decoder::make_decoder),
        encoder: Some(encoder::make_encoder),
        pix_fmts: config::FORMATS,
        ..CodecDesc::new(CodecId::Ffv1, "ffv1", "FFmpeg video codec #1")
    });
}
