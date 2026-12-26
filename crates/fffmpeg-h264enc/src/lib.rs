//! # fffmpeg-h264enc
//!
//! A native H.264 / AVC video encoder, registered as `libfffh264`. It was written
//! from the standard (ITU-T H.264) and the published literature; no code of another
//! encoder is in it.
//!
//! ## What it does
//!
//! * 8-bit 4:2:0 progressive video, Constrained Baseline, Main and High profile,
//!   Annex B or length-prefixed output with `avcC` extradata, VUI with timing,
//!   sample aspect ratio and colour description.
//! * I, P and B pictures; CABAC and CAVLC; the 4x4 and the 8x8 transform; every intra
//!   prediction mode (16x16, 8x8, 4x4, chroma); inter partitions down to 8x8 in P
//!   pictures; quarter-sample motion (diamond, hexagon or uneven multi-hexagon search
//!   and sub-sample refinement); several reference pictures; P skip and spatial direct
//!   prediction; the in-loop deblocking filter.
//! * Constant quantiser (`qp`), constant rate factor (`crf`), average bitrate (`b`)
//!   and a VBV-constrained mode (`maxrate` + `bufsize`); rate-distortion mode decision;
//!   variance adaptive quantisation; a half-resolution look-ahead with scene-cut
//!   detection, adaptive B picture placement and macroblock-tree quantiser
//!   propagation; `g`, `keyint_min`, `sc_threshold`.
//! * Presets `ultrafast` … `veryslow`, `profile`, `level`, `tune=zerolatency`.
//! * Threads: macroblock rows of a picture are analysed as a wavefront, entropy coding
//!   runs beside deblocking and reference interpolation. The stream is the same for
//!   every thread count.
//!
//! ## What it does not do
//!
//! Interlaced coding, 4:2:2 / 4:4:4 / high bit depth, B pictures as references
//! (pyramid), weighted prediction, partitions inside B macroblocks (16x16 only),
//! temporal direct prediction, several slices per picture, two-pass rate control.
//! `trellis=1` (rate-distortion optimised quantisation) exists but is off in every
//! preset: it does not beat the plain quantiser yet. The presets above `faster`
//! mostly search more and gain little.
//!
//! ## `unsafe`
//!
//! Pixels are reached through raw pointers into padded planes: the SIMD kernels in
//! [`pixel_neon`] / `pixel_sse2` and their scalar references in [`pixel`] take
//! pointers, and so do their callers in the macroblock code. Planes and the
//! per-picture state are shared between the wavefront's threads through `UnsafeCell`
//! wrappers in [`frame`] (every element is written by one thread, in an order the
//! wavefront guarantees), and [`par`] erases a closure's lifetime to hand it to its
//! worker threads. Each of these states its invariant where it happens; the kernels
//! are tested against their scalar references, the encoder against the decoder.
#![deny(unsafe_op_in_unsafe_fn)]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments, clippy::manual_clamp)]
pub mod bits;
pub mod cabac;
pub mod config;
pub mod deblock;
pub mod encoder;
pub mod fmath;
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

/// Priority among the H.264 encoders: below `libx264` (20), the hardware encoder (10)
/// and `libopenh264` (0), so the encoder is chosen by name (`-c:v libfffh264`) unless
/// it is the only one in the build, as in a pure-Rust build.
///
/// It stays behind OpenH264 because it is not ahead on both axes yet: at OpenH264's
/// processor time (`ultrafast`) it only matches OpenH264's bitrate, and where it needs
/// 15 to 45 % fewer bits (`superfast` and up) it takes 1.4 to 2.4 times the processor
/// time. Raise this above 0 to make it the default software encoder.
pub const PRIORITY: i32 = -1;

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
