//! Native, pure-Rust AAC codec for FFFmpeg.
//!
//! * encoder `aac`: AAC-LC, 1–6 channels, 8–96 kHz, CBR/ABR with bit reservoir or
//!   constant-quality VBR (`q`), block switching, M/S stereo.
//! * decoder `aac`: AAC-LC, up to 8 channels, with M/S, intensity stereo, PNS, TNS,
//!   pulse data and both window shapes; HE-AAC (spectral band replication, per
//!   element, also multichannel) and HE-AAC v2 (parametric stereo). Raw frames with an
//!   AudioSpecificConfig, ADTS and LOAS / LATM.
use fffmpeg_core::{CodecDesc, CodecId, Registry, SampleFormat};

pub mod adts;
mod bits;
pub mod decoder;
pub mod encoder;
mod huff;
mod latm;
/// The transforms, also used by the Vorbis decoder.
#[doc(hidden)]
pub mod mdct;
mod ps;
mod psy;
mod sbr;
mod sbr_dsp;
mod sbr_tables;
mod tables;
#[cfg(test)]
mod tests;
mod tns;
mod vlc;

/// Sample rates of the MPEG-4 sampling frequency table.
pub const SAMPLE_RATES: [u32; 13] =
    [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350];

/// Register everything this crate provides.
pub fn register(reg: &mut Registry) {
    reg.add_codec(CodecDesc {
        encoder: Some(encoder::make_encoder),
        sample_fmts: &[SampleFormat::F32],
        sample_rates: &SAMPLE_RATES,
        max_channels: 6,
        priority: 0,
        ..CodecDesc::new(CodecId::Aac, "aac", "AAC (Advanced Audio Coding), native AAC-LC")
    });
    reg.add_codec(CodecDesc {
        decoder: Some(decoder::make_decoder),
        // Above `aac_at` (5): measured about three times faster end to end. Streams this
        // decoder reports as unsupported fall through to the next candidate.
        priority: 6,
        ..CodecDesc::new(CodecId::Aac, "aac", "AAC (Advanced Audio Coding), native AAC-LC")
    });
}
