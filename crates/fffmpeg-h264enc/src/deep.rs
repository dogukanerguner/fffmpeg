//! The encoder for 10-bit samples: the modules that touch samples, compiled for 16-bit
//! words and 32-bit coefficients (see [`crate::px`]). What does not depend on the samples is
//! shared with the 8-bit encoder: the look-ahead (which sees 8 bits), rate control, headers
//! and entropy coding.
// The same files on purpose; not everything in them is used twice.
#![allow(clippy::duplicate_mod, dead_code)]
/// The sample format of the modules here, see [`crate::px`].
pub mod depth {
    /// A sample.
    pub type Px = u16;
    /// A transform coefficient.
    pub type Coef = i32;
    pub const DEPTH: u32 = 10;
}
#[path = "deblock.rs"]
pub mod deblock;
#[path = "decide.rs"]
mod decide;
#[path = "encoder.rs"]
pub mod encoder;
#[path = "frame.rs"]
pub mod frame;
#[path = "inter.rs"]
pub mod inter;
#[path = "mbenc.rs"]
pub mod mbenc;
#[path = "me.rs"]
pub mod me;
#[path = "pixel.rs"]
pub mod pixel;
#[path = "px.rs"]
pub mod px;
#[path = "rdoq.rs"]
pub mod rdoq;
#[cfg(target_arch = "x86_64")]
#[path = "rdoq_avx2.rs"]
mod rdoq_avx2;
#[path = "simd16.rs"]
pub mod simd;
#[path = "transform.rs"]
pub mod transform;

#[cfg(target_arch = "x86_64")]
use simd as pixel_avx2;

pub use encoder::H264Encoder;
