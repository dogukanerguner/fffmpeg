//! # fffmpeg-prores
//!
//! Apple ProRes, written from its public description, SMPTE RDD 36:2022 ("Apple ProRes
//! Bitstream Syntax and Decoding Process"): all profiles from 422 Proxy to 4444 XQ,
//! progressive and interlaced, with an alpha channel of 8 or 16 bits. What that document
//! leaves to the implementation (the arithmetic of the inverse transform, the matrices an
//! encoder uses and the data rates of the profiles) comes from measurements of streams made
//! and decoded with ffmpeg and with VideoToolbox.
#![deny(unsafe_code)]
use fffmpeg_core::{CodecDesc, CodecId, Registry};

mod bits;
mod decoder;
mod header;
mod idct;
mod simd;
mod slice;
mod vlc;

pub use decoder::ProResDecoder;

pub fn register(reg: &mut Registry) {
    reg.add_codec(CodecDesc {
        decoder: Some(decoder::make_decoder),
        ..CodecDesc::new(CodecId::ProRes, "prores", "Apple ProRes")
    });
}
