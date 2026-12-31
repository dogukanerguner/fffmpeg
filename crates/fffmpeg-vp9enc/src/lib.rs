//! # fffmpeg-vp9enc
//!
//! A native VP9 video encoder, written from the "VP9 Bitstream & Decoding Process Specification" and
//! the published literature; no code of another encoder is in it.
#![deny(unsafe_op_in_unsafe_fn)]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments, clippy::type_complexity)]
#![allow(clippy::precedence, clippy::missing_safety_doc)]
pub mod bits;
pub mod config;
pub mod cost;
mod encoder;
pub mod engine;
pub mod frame;
pub mod header;
pub mod kernels;
pub mod look;
#[cfg(target_arch = "aarch64")]
mod neon;
pub mod pic;
pub mod quant;
pub mod rate;
pub mod search;
pub mod syntax;

pub use encoder::{make_encoder, Vp9Encoder};
use fffmpeg_core::{CodecDesc, CodecId, PixelFormat, Registry};

pub fn register(reg: &mut Registry) {
    reg.add_codec(CodecDesc {
        encoder: Some(make_encoder),
        pix_fmts: &[PixelFormat::Yuv420p, PixelFormat::Yuva420p, PixelFormat::Yuv420p10le],
        priority: 5,
        ..CodecDesc::new(CodecId::Vp9, "libfffvp9", "FFFmpeg native VP9 encoder")
    });
}
