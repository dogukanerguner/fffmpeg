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
        // before `prores_videotoolbox`: ffmpeg's pictures to the bit, and the alpha channel
        priority: 20,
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

/// What the first frame and the tag of a stream say of it.
pub struct Description {
    pub pix_fmt: fffmpeg_core::PixelFormat,
    pub bits: u8,
    /// ffprobe's name of the profile, which goes by the tag.
    pub profile: Option<&'static str>,
}

pub fn describe(tag: u32, frame: &[u8]) -> Option<Description> {
    let h = header::FrameHeader::parse(header::strip(frame)).ok()?;
    let profile = match &tag.to_le_bytes() {
        b"apco" => Some("Proxy"),
        b"apcs" => Some("LT"),
        b"apcn" => Some("Standard"),
        b"apch" => Some("HQ"),
        b"ap4h" => Some("4444"),
        b"ap4x" => Some("XQ"),
        _ => None,
    };
    let bits = if matches!(&tag.to_le_bytes(), b"ap4h" | b"ap4x") { 12 } else { 10 };
    Some(Description { pix_fmt: decoder::pixel_format(&h, tag), bits, profile })
}
