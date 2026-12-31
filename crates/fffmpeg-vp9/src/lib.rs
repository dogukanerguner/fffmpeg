//! # fffmpeg-vp9
//!
//! A native VP9 video decoder, written from the "VP9 Bitstream & Decoding Process Specification"
//! (version 0.7): profiles 0 to 3, that is 4:2:0, 4:2:2, 4:4:0 and 4:4:4 with 8, 10 or 12 bits, all
//! transforms, compound prediction, reference pictures of other sizes, tiles, segmentation, and
//! superframes with hidden frames.
//!
//! A frame is parsed whole ([`parse`]) before it is predicted and filtered ([`recon`]); while the
//! next one is parsed, worker threads do the latter for several pictures at a time ([`thread`]).
#![deny(unsafe_op_in_unsafe_fn)]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments, clippy::type_complexity)]
#![allow(clippy::precedence, clippy::manual_clamp)]
pub mod block;
pub mod boolcoder;
mod decoder;
pub mod header;
pub mod inter;
pub mod intra;
pub mod loopfilter;
pub mod mvpred;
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

pub use decoder::{make_decoder, FrameDecoder, Output, Vp9Decoder};
use fffmpeg_core::{CodecDesc, CodecId, Registry};

/// Register the native decoder under the name `vp9`.
pub fn register(reg: &mut Registry) {
    reg.add_codec(CodecDesc {
        decoder: Some(make_decoder),
        priority: 12,
        ..CodecDesc::new(CodecId::Vp9, "vp9", "Google VP9 (native)")
    });
}
