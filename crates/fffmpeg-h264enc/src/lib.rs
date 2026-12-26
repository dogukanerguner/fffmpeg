//! # fffmpeg-h264enc
//!
//! A native H.264 / AVC video encoder (8-bit 4:2:0, progressive), registered as
//! `libfffh264`.
#![deny(unsafe_op_in_unsafe_fn)]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments, clippy::manual_clamp)]
pub mod bits;
pub mod cabac;
pub mod config;
pub mod deblock;
pub mod encoder;
pub mod frame;
pub mod headers;
pub mod inter;
pub mod lookahead;
pub mod mbenc;
pub mod me;
pub mod par;
pub mod pixel;
#[cfg(target_arch = "aarch64")]
pub mod pixel_neon;
#[cfg(target_arch = "x86_64")]
pub mod pixel_sse2;
pub mod ratecontrol;
pub mod rdoq;
pub mod slice;
pub mod state;
pub mod syntax;
pub mod transform;

pub use encoder::{make_encoder, H264Encoder};
use fffmpeg_core::{CodecDesc, CodecId, PixelFormat, Registry};

/// Priority among the H.264 encoders: below `libx264` (20), above the hardware
/// encoder (10) and `libopenh264` (0).
pub const PRIORITY: i32 = 5;

pub fn register(reg: &mut Registry) {
    reg.add_codec(CodecDesc {
        encoder: Some(make_encoder),
        pix_fmts: &[PixelFormat::Yuv420p],
        priority: PRIORITY,
        ..CodecDesc::new(
            CodecId::H264,
            "libfffh264",
            "FFFmpeg native H.264 / AVC / MPEG-4 AVC / MPEG-4 part 10 encoder",
        )
    });
}
