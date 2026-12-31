//! # fffmpeg-h264
//!
//! A native H.264 / AVC video decoder: Baseline, Main, High, High 10, High 4:2:2 and High 4:4:4
//! Predictive profile (4:0:0 to 4:4:4, also RGB, with 8, 10 or 12 bits, and lossless macroblocks), CAVLC and CABAC, progressive and interlaced coding (field pictures, macroblock-
//! adaptive frames, and both in one stream). Streams outside that scope (separately coded colour planes,
//! 9 and 14 bits, FMO / ASO, SP / SI slices, data partitioning) are
//! rejected with `Error::Unsupported`, at construction when the parameter sets are in
//! the extradata.
//!
//! The two fields of an interlaced frame come out as one frame with the lines of both
//! woven together, whether they were coded as one picture or as two; a field without a
//! partner is completed by repeating its lines. `VideoFrame` has no interlaced or
//! field order flag, so that information is not passed on.
//!
//! Pictures are decoded on several threads (frame threading): the `threads` option, or
//! [`H264Decoder::with_threads`]; 0 = one per CPU, 1 = no worker threads. The output
//! is the same for every thread count. Up to `threads` pictures are queued inside the
//! decoder, so frames come out that many packets later.
//!
//! All pixel kernels live behind the [`dsp::Dsp`] function table so that optimised
//! versions can be swapped in with [`dsp::install_default`] or
//! [`H264Decoder::set_dsp`].
#![deny(unsafe_op_in_unsafe_fn)]
// Block and cache indices are computed, not iterated: index loops are the clearer form here.
#![allow(clippy::needless_range_loop, clippy::too_many_arguments, clippy::type_complexity, clippy::manual_clamp)]
pub mod bits;
pub mod cabac;
mod cabac_mb;
pub mod cabac_tables;
mod cavlc;
mod ctx;
mod deblock;
mod decoder;
pub mod deep;
#[cfg(target_arch = "x86_64")]
mod deep_avx2;
pub mod dsp;
pub mod intra;
mod mb;
mod mbaff;
mod mvpred;
mod pic;
pub mod probe;
pub mod ps;
mod recon;
pub mod renumber;
#[cfg(test)]
mod rewrite_tests;
mod skiprun;
mod slice;
pub mod tables;
mod thread;
pub mod vlc;

pub use decoder::{make_decoder, H264Decoder};
use fffmpeg_core::{CodecDesc, CodecId, Registry};

/// Register the native decoder under the name `h264`.
pub fn register(reg: &mut Registry) {
    reg.add_codec(CodecDesc {
        decoder: Some(make_decoder),
        priority: 12,
        ..CodecDesc::new(CodecId::H264, "h264", "H.264 / AVC / MPEG-4 AVC / MPEG-4 part 10 (native)")
    });
}
