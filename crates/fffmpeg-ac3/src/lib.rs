//! Native, pure-Rust AC-3 and E-AC-3 (Dolby Digital / Dolby Digital Plus) decoders and an
//! AC-3 / E-AC-3 encoder for FFFmpeg, written from ATSC A/52 / ETSI TS 102 366.
//!
//! * decoder `ac3`: bsid ≤ 10 (incl. the half and quarter sample rate variants), all
//!   channel modes with LFE, coupling with phase flags, rematrixing, D15/D25/D45
//!   exponents, the parametric bit allocation with delta bit allocation, all
//!   quantizers with dither, block switching, dynamic range control (`dynrng`).
//! * decoder `eac3`: bsid 11 – 16, 1/2/3/6 blocks per frame, frame based exponent
//!   strategies, the adaptive hybrid transform (GAQ and VQ), spectral extension, one
//!   dependent substream per programme (7.1 and other custom channel maps). Enhanced
//!   coupling is reported as an error (frame concealed); transient pre-noise
//!   processing and object audio (JOC) side data are parsed and skipped.
//!
//! * encoders `ac3` and `eac3`: see [`encoder`].
//!
//! Decoder output is planar `f32` with the channels in the order of the matching ffmpeg
//! channel layout; no downmixing is done in the decoder.
// Index loops follow the pseudo code of the specification.
#![allow(clippy::needless_range_loop)]
use fffmpeg_core::{CodecDesc, CodecId, Registry, SampleFormat};

mod bitalloc;
mod bits;
pub mod decoder;
pub mod encoder;
pub mod header;
mod mdct;
mod simd;
pub mod substream;
mod tables;
#[cfg(test)]
mod tests;
#[doc(hidden)]
pub mod verify;
mod vq;

/// Register everything this crate provides.
pub fn register(reg: &mut Registry) {
    reg.add_codec(CodecDesc {
        decoder: Some(decoder::make_decoder),
        priority: 6,
        ..CodecDesc::new(CodecId::Ac3, "ac3", "ATSC A/52A (AC-3), native")
    });
    reg.add_codec(CodecDesc {
        decoder: Some(decoder::make_decoder),
        priority: 6,
        ..CodecDesc::new(CodecId::Eac3, "eac3", "ATSC A/52B (AC-3, E-AC-3), native")
    });
    reg.add_codec(CodecDesc {
        encoder: Some(encoder::make_encoder),
        sample_fmts: &[SampleFormat::F32],
        sample_rates: &tables::SAMPLE_RATES,
        max_channels: 6,
        priority: 6,
        ..CodecDesc::new(CodecId::Ac3, "ac3", "ATSC A/52A (AC-3), native")
    });
    reg.add_codec(CodecDesc {
        encoder: Some(encoder::make_encoder),
        sample_fmts: &[SampleFormat::F32],
        sample_rates: &tables::SAMPLE_RATES,
        max_channels: 6,
        priority: 6,
        ..CodecDesc::new(CodecId::Eac3, "eac3", "ATSC A/52B (AC-3, E-AC-3), native")
    });
}
