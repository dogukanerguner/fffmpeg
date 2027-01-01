//! # fffmpeg-hevcenc
//!
//! A native H.265 / HEVC video encoder, written from the standard (ITU-T H.265) and the published
//! literature; no code of another encoder is in it.
#![deny(unsafe_op_in_unsafe_fn)]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments, clippy::type_complexity)]
#![allow(clippy::precedence, clippy::missing_safety_doc, clippy::manual_clamp, clippy::manual_is_multiple_of)]
pub mod bits;
pub mod cabac;
pub mod code;
pub mod config;
pub mod dsp;
mod encoder;
pub mod engine;
pub mod filter;
pub mod fmath;
pub mod frame;
pub mod gop;
pub mod guess;
pub mod hash;
pub mod headers;
pub mod look;
pub mod motion;
pub mod mvpred;
// (weights that were learned, and no constants)
#[allow(clippy::approx_constant)]
mod nets;
pub mod options;
mod par;
pub mod pic;
pub mod plan;
pub mod planner;
pub mod quant;
pub mod rate;
pub mod search;
pub mod steady;
pub mod syntax;

pub use encoder::{make_encoder, H265Encoder};
use fffmpeg_core::{CodecDesc, CodecId, PixelFormat, Registry};

pub fn register(reg: &mut Registry) {
    reg.add_codec(CodecDesc {
        encoder: Some(make_encoder),
        pix_fmts: &[
            PixelFormat::Yuv420p,
            PixelFormat::Yuv422p,
            PixelFormat::Yuv444p,
            PixelFormat::Gray8,
            PixelFormat::Yuv420p10le,
            PixelFormat::Yuv422p10le,
            PixelFormat::Yuv444p10le,
            PixelFormat::Gray10le,
            PixelFormat::Yuv420p12le,
            PixelFormat::Yuv422p12le,
            PixelFormat::Yuv444p12le,
            PixelFormat::Gray12le,
        ],
        priority: PRIORITY,
        ..CodecDesc::new(CodecId::Hevc, "libfffh265", "FFFmpeg native H.265 / HEVC encoder")
    });
}

/// Above the encoders of the hardware (10), which are used when they are named, as with H.264.
pub const PRIORITY: i32 = 15;
