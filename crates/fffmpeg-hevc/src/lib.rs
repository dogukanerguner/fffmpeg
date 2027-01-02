//! # fffmpeg-hevc
//!
//! A native H.265 / HEVC video decoder: the Main profiles and those of the range extensions
//! up to 12 bits (4:0:0, 4:2:0, 4:2:2 and 4:4:4), with all their intra and inter tools, tiles,
//! wavefronts and the in-loop filters. Streams outside that scope (more than 12 bits, extended
//! precision, screen content coding) are refused with `Error::Unsupported`.
#![allow(clippy::needless_range_loop)]
#[cfg(target_arch = "aarch64")]
mod arm;
mod cabac;
mod ctu;
mod decoder;
mod filter;
// (the plain interpolation is for processors without kernels of their own)
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
mod inter;
mod intra;
pub mod kernels;
mod mvpred;
mod pic;
pub mod ps;
pub mod sets;
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
mod simd;
pub mod slice;
mod thread;
mod transform;
mod v8;
#[cfg(target_arch = "x86_64")]
mod x86;

pub use decoder::{make_decoder, HevcDecoder};
use fffmpeg_core::{CodecDesc, CodecId, Registry};

/// Register the native decoder under the name `hevc`.
pub fn register(reg: &mut Registry) {
    reg.add_codec(CodecDesc {
        decoder: Some(make_decoder),
        // (below the hardware decoder, where there is one)
        priority: 8,
        ..CodecDesc::new(CodecId::Hevc, "hevc", "HEVC (High Efficiency Video Coding) (native)")
    });
}
