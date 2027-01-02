//! # fffmpeg-hevcenc
//!
//! A native H.265 / HEVC video encoder, written from the standard (ITU-T H.265) and the published
//! literature; no code of another encoder is in it.
//!
//! # The way of a picture
//!
//! 1. [`options`] turns the options of ffmpeg's `libx265` into [`config::Params`] (look-ahead and rate) and
//!    [`search::Effort`] (how hard to look). `encoder` takes frames and hands out packets with their times.
//! 2. [`look`] halves the picture, and finds out what blocks of 16x16 cost by intra prediction and from the
//!    pictures around. [`gop`] makes of that changes of scene, groups of up to 8 pictures (16 on request) with
//!    their pyramid, and what each block is worth to later pictures, which lowers its quantiser. [`rate`] has
//!    the quantiser of the picture. All three come together in [`planner`], which hands out a [`plan::Plan`]
//!    for each picture in coding order.
//! 3. [`engine`] keeps the references, writes the headers, and lets several pictures be coded at once.
//!    Anchors and key pictures first lose some of their noise ([`steady`]), since all others pay for it.
//! 4. [`frame`] codes one picture. Tree blocks are searched in a wavefront, which waits for the block above
//!    to the right, and for the rows of references that vectors can reach. A row behind it is deblocked and
//!    gets its offsets ([`filter`]), and is then written by the arithmetic coder ([`cabac`], [`syntax`]).
//!    The stream itself has no wavefront: a picture is one slice. So a row is searched with contexts that begin
//!    as they are after the second block of the row above, which is an estimate; only the last pass, one row
//!    after the other, has the true ones.
//!
//! # How a tree block is decided
//!
//! [`search`] compares costs in bits: the squared error over lambda, plus the bits that [`syntax`] counts with
//! the same code that writes them. For a unit it ranks the merge candidates by their Hadamard sums, codes the
//! best without and with a residual, searches for motion ([`motion`], with the predictions of [`mvpred`]),
//! tries two parts, intra prediction, and four smaller units. Levels are chosen by what they cost and what they
//! are worth ([`quant`]).
//!
//! Before each of these steps a small network says how likely it is to win ([`guess`]); below the threshold of
//! the preset it is left out. That is where most of the speed comes from. Units with much to code are
//! searched less (`Effort::heavy`), pictures with little to code more (`Effort::calm`), and where errors are
//! larger than the networks have seen they are not asked at all (`Effort::sure`).
//!
//! Texture counts besides the errors: units pay for a difference of busyness between source and result, and
//! levels of texture are worth a little more than their error (`frame::Tune::psy`). Edges, flat areas and pure
//! noise are left out of that, and `-tune psnr` and `ssim` turn it off.
//!
//! # What holds everywhere
//!
//! - The stream does not depend on the number of threads. What one thread has found out may only be used by
//!   another where the order of work guarantees that it is there.
//! - It does not depend on the processor either: kernels ([`dsp`]) agree bit for bit with the plain code, and
//!   logarithms and powers come from [`fmath`].
//! - The reconstruction is that of a decoder. With `-x265-params hash=1` the stream carries the proof.
//!
//! # Training
//!
//! With the feature `trace` nothing is left out, and every question goes to the standard error output with what
//! came of it. The weights in `nets` were fitted to such lines.
#![deny(unsafe_op_in_unsafe_fn)]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments, clippy::type_complexity)]
#![allow(clippy::precedence, clippy::missing_safety_doc, clippy::manual_clamp, clippy::manual_is_multiple_of)]
pub mod bits;
pub mod cabac;
pub mod code;
pub mod config;
mod copies;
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
