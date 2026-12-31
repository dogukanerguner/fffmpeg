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
mod code;
mod decoder;
mod encoder;
mod fdct;
mod header;
mod idct;
mod rate;
mod simd;
mod slice;
mod vlc;

pub use decoder::ProResDecoder;
pub use encoder::{Kind, ProResEncoder};

pub fn register(reg: &mut Registry) {
    reg.add_codec(CodecDesc {
        decoder: Some(decoder::make_decoder),
        encoder: Some(encoder::make_prores),
        pix_fmts: encoder::FORMATS,
        ..CodecDesc::new(CodecId::ProRes, "prores", "Apple ProRes")
    });
    reg.add_codec(CodecDesc {
        encoder: Some(encoder::make_aw),
        pix_fmts: encoder::FORMATS,
        ..CodecDesc::new(CodecId::ProRes, "prores_aw", "Apple ProRes")
    });
    reg.add_codec(CodecDesc {
        encoder: Some(encoder::make_ks),
        pix_fmts: encoder::FORMATS,
        ..CodecDesc::new(CodecId::ProRes, "prores_ks", "Apple ProRes (iCodec Pro)")
    });
}
