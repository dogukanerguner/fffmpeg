//! # fffmpeg-mpeg12
//!
//! MPEG-1 video (ISO/IEC 11172-2) and MPEG-2 video (ISO/IEC 13818-2, ITU-T H.262), written
//! from the text of H.262 (02/2000): the codes, the matrices and the decoding process are
//! those of its clauses 6 and 7 and annex B, what MPEG-1 does otherwise is in D.9.
#![deny(unsafe_code)]
use fffmpeg_core::{CodecDesc, CodecId, Registry};

mod bits;
mod code;
mod dct;
mod decoder;
mod encoder;
mod header;
mod mc;
mod motion;
mod passes;
mod rate;
mod simd;
mod slice;
mod tables;
mod vlc;

/// Whether the code for AVX2 (with BMI2) is used.
#[cfg(target_arch = "x86_64")]
fn wide() -> bool {
    fffmpeg_core::cpu::tier() >= fffmpeg_core::cpu::Tier::Avx2
        && std::arch::is_x86_feature_detected!("bmi1")
        && std::arch::is_x86_feature_detected!("lzcnt")
}

pub use decoder::Mpeg12Decoder;
pub use encoder::Mpeg12Encoder;

pub fn register(reg: &mut Registry) {
    for (id, name, about, pix_fmts, frame_rates) in [
        (CodecId::Mpeg1Video, "mpeg1video", "MPEG-1 video", encoder::FORMATS_1, encoder::RATES_1),
        (CodecId::Mpeg2Video, "mpeg2video", "MPEG-2 video", encoder::FORMATS, encoder::RATES),
    ] {
        reg.add_codec(CodecDesc {
            decoder: Some(decoder::make_decoder),
            encoder: Some(encoder::make_encoder),
            pix_fmts,
            frame_rates,
            ..CodecDesc::new(id, name, about)
        });
    }
}
