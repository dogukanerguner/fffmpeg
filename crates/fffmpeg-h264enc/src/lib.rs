//! # fffmpeg-h264enc
//!
//! A native H.264 / AVC video encoder, registered as `libfffh264`. It was written
//! from the standard (ITU-T H.264) and the published literature; no code of another
//! encoder is in it.
//!
//! ## What it does
//!
//! * 4:2:0, 4:2:2 and 4:4:4 progressive video with 8 or 10 bits, Constrained Baseline, Main,
//!   High, High 10, High 4:2:2 and High 4:4:4 Predictive profile, lossless with `qp` 0,
//!   Annex B or length-prefixed output with `avcC` extradata, VUI with timing,
//!   sample aspect ratio and colour description.
//! * I, P and B pictures, the middle one of two or more B pictures as a reference
//!   (pyramid); CABAC and CAVLC; the 4x4 and the 8x8 transform; every intra prediction
//!   mode (16x16, 8x8, 4x4, chroma); inter partitions down to 8x8 in P and B pictures;
//!   quarter-sample motion (diamond, hexagon or uneven multi-hexagon search and
//!   sub-sample refinement); several reference pictures; P skip and spatial direct
//!   prediction; implicit weighted biprediction and explicit weights in P pictures (fades); the in-loop deblocking filter.
//! * Constant quantiser (`qp`), constant rate factor (`crf`, on libx264's scale), average
//!   bitrate (`b`) in one pass or two (`pass`, `stats`), and a buffer that is never
//!   violated (`maxrate` + `bufsize`): every coded picture is measured against the buffer
//!   and coded again if it does not fit. Rate-distortion mode decision and quantisation;
//!   variance adaptive quantisation; a half-resolution look-ahead with scene-cut
//!   detection, adaptive B picture placement and macroblock-tree quantiser
//!   propagation; `g`, `keyint_min`, `sc_threshold`.
//! * Presets `ultrafast` … `veryslow`, `medium` by default as with libx264; `profile`,
//!   `level`, `tune=zerolatency`, `force_key_frames`, `x264-params` / `x264opts` for the
//!   parameters that exist here. `ultrafast` writes a Constrained Baseline stream.
//! * Threads: macroblock rows of a picture are analysed as a wavefront. At a constant quality
//!   several pictures are under way at a time, each some rows behind its references ([`par::Flow`]);
//!   motion vectors point no further down than that allows. With a bitrate or a buffer to keep to,
//!   entropy coding runs beside deblocking and reference interpolation of one picture. The
//!   stream is the same for every thread count and on every platform.
//!
//! ## What it does not do
//!
//! Interlaced coding, partitions below 8x8 in inter macroblocks,
//! temporal direct prediction, several slices per picture, HRD signalling and filler data
//! (`nal-hrd`).
//!
//! ## Two bit depths
//!
//! What touches samples or coefficients is compiled twice from the same files: at the root
//! of the crate for `u8` samples, and in [`deep`] for `u16` samples of 10 bits. Those files
//! name their types and limits through `depth` and [`px`] and reach each other through
//! `super`; everything else exists once.
//!
//! ## `unsafe`
//!
//! Pixels are reached through raw pointers into padded planes: the SIMD kernels in
//! `pixel_neon` / `pixel_sse2` / `pixel_avx2` / `simd16` and their scalar references in [`pixel`] take
//! pointers, and so do their callers in the macroblock code. Planes and the
//! per-picture state are shared between the wavefront's threads through `UnsafeCell`
//! wrappers in [`frame`] (every element is written by one thread, in an order the
//! wavefront guarantees; other pictures read only the rows that [`frame::Recon::ready`] counts), and [`par`] erases a closure's lifetime to hand it to its
//! worker threads. Each of these states its invariant where it happens; the kernels
//! are tested against their scalar references, the encoder against the decoder.
#![deny(unsafe_op_in_unsafe_fn)]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments, clippy::manual_clamp)]
// Sample and coefficient types are aliases that stand for others in `deep`.
#![allow(clippy::unnecessary_cast, clippy::modulo_one)]
// The guards of `prof` are nothing without its feature.
#![allow(clippy::let_unit_value)]

/// Defines the function `$name` for a `$body` that is `#[inline(always)]`: on x86-64 the body is compiled
/// twice, and processors with AVX2 run the version that may use it and the bit manipulation
/// instructions. The kernels of `pixel_avx2` can be inlined there.
macro_rules! tuned {
    ($(#[$m:meta])* $v:vis fn $name:ident $([$($g:tt)*][$($p:tt)*])? = $body:ident, $fast:ident, $base:ident
     (&$($mu:ident)? . $s:ident $(, $a:ident: $t:ty)* $(,)?) $(-> $r:ty)?) => {
        $(#[$m])*
        #[cfg_attr(target_arch = "x86_64", inline(always))]
        $v fn $name $(<$($g)*>)? (&$($mu)? $s $(, $a: $t)*) $(-> $r)? {
            #[cfg(target_arch = "x86_64")]
            {
                if super::pixel_avx2::available() {
                    // SAFETY: the processor has the features.
                    unsafe { $s.$fast $(::<$($p)*>)? ($($a),*) }
                } else {
                    $s.$base $(::<$($p)*>)? ($($a),*)
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            $s.$body $(::<$($p)*>)? ($($a),*)
        }

        /// # Safety
        /// `pixel_avx2::available` must hold.
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
        unsafe fn $fast $(<$($g)*>)? (&$($mu)? $s $(, $a: $t)*) $(-> $r)? {
            $s.$body $(::<$($p)*>)? ($($a),*)
        }

        #[cfg(target_arch = "x86_64")]
        #[inline(never)]
        fn $base $(<$($g)*>)? (&$($mu)? $s $(, $a: $t)*) $(-> $r)? {
            $s.$body $(::<$($p)*>)? ($($a),*)
        }
    };
}

pub mod bits;
pub mod cabac;
pub mod config;
pub mod deblock;
mod decide;
pub mod deep;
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
#[cfg(target_arch = "x86_64")]
pub mod pixel_avx2;
#[cfg(target_arch = "aarch64")]
pub mod pixel_neon;
#[cfg(target_arch = "x86_64")]
pub mod pixel_sse2;
pub mod prof;
pub mod px;
pub mod ratecontrol;
pub mod rdoq;
#[cfg(target_arch = "x86_64")]
mod rdoq_avx2;
pub mod slice;
pub mod state;
pub mod syntax;
pub mod transform;
mod weight;

/// The sample format of the modules here, see [`px`].
pub mod depth {
    /// A sample.
    pub type Px = u8;
    /// A transform coefficient.
    pub type Coef = i16;
    pub const DEPTH: u32 = 8;
}
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
use pixel::scalar as simd;
#[cfg(target_arch = "aarch64")]
use pixel_neon as simd;
#[cfg(target_arch = "x86_64")]
use pixel_sse2 as simd;

pub use encoder::H264Encoder;
use fffmpeg_core::{CodecDesc, CodecId, Encoder, EncoderConfig, PixelFormat, Registry, Result};

/// An encoder for the sample format of the input.
pub fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    Ok(match config::depth(cfg.params.pix_fmt) {
        10 => Box::new(deep::H264Encoder::new(cfg)?),
        _ => Box::new(H264Encoder::new(cfg)?),
    })
}

/// Priority among the H.264 encoders: below `libx264` (20), above the hardware encoders (10)
/// and `libopenh264` (0). An output without `-c:v` gets what it gets from ffmpeg, a software
/// encoder at CRF 23, on every platform; hardware encoders are used when they are named.
pub const PRIORITY: i32 = 15;

pub fn register(reg: &mut Registry) {
    reg.add_codec(CodecDesc {
        encoder: Some(make_encoder),
        pix_fmts: &[
            PixelFormat::Yuv420p,
            PixelFormat::Yuv422p,
            PixelFormat::Yuv444p,
            PixelFormat::Yuv420p10le,
            PixelFormat::Yuv422p10le,
            PixelFormat::Yuv444p10le,
            PixelFormat::Gray8,
            PixelFormat::Gray10le,
        ],
        priority: PRIORITY,
        ..CodecDesc::new(
            CodecId::H264,
            "libfffh264",
            "FFFmpeg native H.264 / AVC / MPEG-4 AVC / MPEG-4 part 10 encoder",
        )
    });
}
