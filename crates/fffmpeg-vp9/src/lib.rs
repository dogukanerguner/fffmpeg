//! # fffmpeg-vp9
//!
//! A native VP9 video decoder, written from the "VP9 Bitstream & Decoding Process Specification"
//! (version 0.7): profiles 0 to 3, that is 4:2:0, 4:2:2, 4:4:0 and 4:4:4 with 8, 10 or 12 bits, all
//! transforms, compound prediction, reference pictures of other sizes, tiles, segmentation, and
//! superframes with hidden frames.
//!
//! The blocks of a row of superblocks are read ([`parse`]), then predicted and filtered ([`recon`]).
//! Worker threads do that for several columns of tiles and several pictures at a time ([`thread`]); a
//! picture whose successor needs to know how often which value was coded is read whole first. Which thread may
//! touch what, and what orders that, is written down in [`watch`].
#![deny(unsafe_op_in_unsafe_fn)]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments, clippy::type_complexity)]
#![allow(clippy::precedence, clippy::manual_clamp)]
pub mod block;
pub mod boolcoder;
pub mod decoder;
pub mod header;
pub mod inter;
pub mod intra;
pub mod loopfilter;
pub mod mvpred;
#[cfg(target_arch = "aarch64")]
mod neon;
pub mod parse;
pub mod picture;
pub mod pixel;
pub mod probs;
pub mod recon;
pub mod scan;
pub mod shared;
pub mod tables;
mod thread;
pub mod txfm;
mod txfm_gen;
pub mod watch;

pub use decoder::{make_decoder, make_library_decoder, FrameDecoder, Output, Vp9Decoder};
use fffmpeg_core::{CodecDesc, CodecId, Registry};

/// Register the native decoder under the name `vp9`, and once more as `libfffvp9`, which answers to
/// `libvpx-vp9` and like that decoder gives the alpha of WebM files.
pub fn register(reg: &mut Registry) {
    reg.add_codec(CodecDesc {
        decoder: Some(make_decoder),
        priority: 12,
        ..CodecDesc::new(CodecId::Vp9, "vp9", "Google VP9 (native)")
    });
    reg.add_codec(CodecDesc {
        decoder: Some(make_library_decoder),
        priority: 5,
        ..CodecDesc::new(CodecId::Vp9, "libfffvp9", "FFFmpeg VP9, with alpha")
    });
}
