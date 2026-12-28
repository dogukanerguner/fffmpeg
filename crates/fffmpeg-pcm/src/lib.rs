//! PCM, G.711 and ADPCM codecs; WAV, AIFF, AU, W64, CAF and raw PCM containers.
//!
//! | kind | names |
//! |---|---|
//! | codecs (decoder + encoder) | `pcm_u8`, `pcm_s8`, `pcm_s16le/be`, `pcm_u16le/be`, `pcm_s24le/be`, `pcm_s32le/be`, `pcm_f32le/be`, `pcm_f64le/be`, `pcm_alaw`, `pcm_mulaw`, `adpcm_ima_wav`, `adpcm_ms` |
//! | containers (demuxer + muxer) | `wav`, `w64`, `aiff`, `au`, `caf` |
//! | raw streams (demuxer + muxer) | `u8`, `s8`, `s16le/be`, `u16le/be`, `s24le/be`, `s32le/be`, `f32le/be`, `f64le/be`, `alaw`, `mulaw` |
use fffmpeg_core::{CodecDesc, CodecId, FormatDesc, Registry, SampleFormat};

pub mod adpcm;
pub mod aiff;
pub mod au;
pub mod caf;
mod common;
pub mod g722;
pub mod pcm;
pub mod raw;
pub mod voc;
pub mod wav;

const PCM_CODECS: &[CodecId] = &[
    CodecId::PcmU8,
    CodecId::PcmS8,
    CodecId::PcmS16le,
    CodecId::PcmS16be,
    CodecId::PcmU16le,
    CodecId::PcmU16be,
    CodecId::PcmU24le,
    CodecId::PcmU24be,
    CodecId::PcmU32le,
    CodecId::PcmU32be,
    CodecId::PcmS24le,
    CodecId::PcmS24be,
    CodecId::PcmS32le,
    CodecId::PcmS32be,
    CodecId::PcmF32le,
    CodecId::PcmF32be,
    CodecId::PcmF64le,
    CodecId::PcmF64be,
    CodecId::PcmAlaw,
    CodecId::PcmMulaw,
];

fn sample_fmts(f: SampleFormat) -> &'static [SampleFormat] {
    match f {
        SampleFormat::U8 => &[SampleFormat::U8],
        SampleFormat::S16 => &[SampleFormat::S16],
        SampleFormat::S32 => &[SampleFormat::S32],
        SampleFormat::F32 => &[SampleFormat::F32],
        SampleFormat::F64 => &[SampleFormat::F64],
    }
}

const WAV_CODECS: &[CodecId] = &[
    CodecId::PcmS16le,
    CodecId::PcmU8,
    CodecId::PcmS24le,
    CodecId::PcmS32le,
    CodecId::PcmF32le,
    CodecId::PcmF64le,
    CodecId::PcmAlaw,
    CodecId::PcmMulaw,
    CodecId::AdpcmImaWav,
    CodecId::AdpcmMs,
    CodecId::AdpcmG722,
    CodecId::Mp3,
    CodecId::Mp2,
    CodecId::Aac,
    CodecId::Ac3,
    CodecId::Flac,
];

/// Register everything this crate provides.
pub fn register(reg: &mut Registry) {
    for &id in PCM_CODECS {
        let (_, fmt) = pcm::pcm_layout(id).expect("PCM codec");
        reg.add_codec(CodecDesc {
            decoder: Some(pcm::make_decoder),
            encoder: Some(pcm::make_encoder),
            sample_fmts: sample_fmts(fmt),
            ..CodecDesc::new(id, id.name(), id.long_name())
        });
    }
    for id in [CodecId::AdpcmImaWav, CodecId::AdpcmMs] {
        reg.add_codec(CodecDesc {
            decoder: Some(adpcm::make_decoder),
            encoder: Some(adpcm::make_encoder),
            sample_fmts: &[SampleFormat::S16],
            // The IMA block layout generalises to any channel count (and the codec here
            // handles it), but other decoders, ffmpeg included, stop at stereo.
            max_channels: 2,
            ..CodecDesc::new(id, id.name(), id.long_name())
        });
    }
    reg.add_codec(CodecDesc {
        decoder: Some(g722::make_decoder),
        encoder: Some(g722::make_encoder),
        sample_fmts: &[SampleFormat::S16],
        max_channels: 1,
        ..CodecDesc::new(CodecId::AdpcmG722, "g722", "G.722 ADPCM")
    });
    reg.add_format(FormatDesc {
        extensions: &["g722", "722"],
        demuxer: Some(g722::open),
        muxer: Some(g722::create),
        default_audio: CodecId::AdpcmG722,
        codecs: &[CodecId::AdpcmG722],
        ..FormatDesc::new("g722", "raw G.722")
    });

    reg.add_format(FormatDesc {
        extensions: &["wav", "wave", "bwf", "rf64"],
        probe: Some(wav::probe),
        demuxer: Some(wav::open),
        muxer: Some(wav::create),
        default_audio: CodecId::PcmS16le,
        codecs: WAV_CODECS,
        ..FormatDesc::new("wav", "WAV / WAVE (Waveform Audio)")
    });
    reg.add_format(FormatDesc {
        extensions: &["w64"],
        probe: Some(wav::probe_w64),
        demuxer: Some(wav::open_w64),
        muxer: Some(wav::create_w64),
        default_audio: CodecId::PcmS16le,
        codecs: WAV_CODECS,
        ..FormatDesc::new("w64", "Sony Wave64")
    });
    reg.add_format(FormatDesc {
        extensions: &["aiff", "aif", "aifc", "afc"],
        probe: Some(aiff::probe),
        demuxer: Some(aiff::open),
        muxer: Some(aiff::create),
        default_audio: CodecId::PcmS16be,
        codecs: &[
            CodecId::PcmS16be,
            CodecId::PcmS8,
            CodecId::PcmS24be,
            CodecId::PcmS32be,
            CodecId::PcmU8,
            CodecId::PcmS16le,
            CodecId::PcmF32be,
            CodecId::PcmF64be,
            CodecId::PcmAlaw,
            CodecId::PcmMulaw,
        ],
        ..FormatDesc::new("aiff", "Audio IFF")
    });
    reg.add_format(FormatDesc {
        extensions: &["au", "snd"],
        probe: Some(au::probe),
        demuxer: Some(au::open),
        muxer: Some(au::create),
        default_audio: CodecId::PcmS16be,
        codecs: &[
            CodecId::PcmS16be,
            CodecId::PcmS8,
            CodecId::PcmS24be,
            CodecId::PcmS32be,
            CodecId::PcmF32be,
            CodecId::PcmF64be,
            CodecId::PcmAlaw,
            CodecId::PcmMulaw,
            CodecId::AdpcmG722,
        ],
        ..FormatDesc::new("au", "Sun AU")
    });
    reg.add_format(FormatDesc {
        extensions: &["voc"],
        probe: Some(voc::probe),
        demuxer: Some(voc::open),
        muxer: Some(voc::create),
        default_audio: CodecId::PcmS16le,
        codecs: &[CodecId::PcmS16le, CodecId::PcmU8, CodecId::PcmAlaw, CodecId::PcmMulaw],
        ..FormatDesc::new("voc", "Creative Voice")
    });
    reg.add_format(FormatDesc {
        extensions: &["caf"],
        probe: Some(caf::probe),
        demuxer: Some(caf::open),
        muxer: Some(caf::create),
        default_audio: CodecId::PcmS16be,
        codecs: &[
            CodecId::PcmS16be,
            CodecId::PcmS16le,
            CodecId::PcmS8,
            CodecId::PcmS24be,
            CodecId::PcmS24le,
            CodecId::PcmS32be,
            CodecId::PcmS32le,
            CodecId::PcmF32be,
            CodecId::PcmF32le,
            CodecId::PcmF64be,
            CodecId::PcmF64le,
            CodecId::PcmAlaw,
            CodecId::PcmMulaw,
            CodecId::Alac,
        ],
        ..FormatDesc::new("caf", "Apple CAF (Core Audio Format)")
    });

    for &(name, long_name, id, extensions) in raw::FORMATS {
        let (open, create) = raw::entry_points(id).expect("raw PCM format");
        reg.add_format(FormatDesc {
            extensions,
            demuxer: Some(open),
            muxer: Some(create),
            default_audio: id,
            codecs: raw_codecs(id),
            ..FormatDesc::new(name, long_name)
        });
    }
}

/// A one-element static slice holding `id` (the only codec a raw PCM muxer stores).
fn raw_codecs(id: CodecId) -> &'static [CodecId] {
    let i = PCM_CODECS.iter().position(|&c| c == id).expect("PCM codec");
    &PCM_CODECS[i..=i]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registers_everything() {
        let mut reg = Registry::new();
        register(&mut reg);
        for &id in PCM_CODECS.iter().chain(&[CodecId::AdpcmImaWav, CodecId::AdpcmMs]) {
            assert!(reg.decoder(id).is_some() && reg.encoder(id).is_some(), "{id}");
            assert_eq!(reg.encoder_by_name(id.name()).unwrap().id, id);
        }
        assert_eq!(reg.encoder(CodecId::AdpcmImaWav).unwrap().max_channels, 2);
        assert_eq!(reg.encoder(CodecId::PcmS16le).unwrap().sample_fmts, &[SampleFormat::S16]);
        assert_eq!(reg.encoder(CodecId::PcmS24be).unwrap().sample_fmts, &[SampleFormat::S32]);
        assert_eq!(reg.encoder(CodecId::PcmS8).unwrap().sample_fmts, &[SampleFormat::U8]);
        for name in [
            "wav", "w64", "aiff", "au", "voc", "caf", "s16le", "s16be", "u8", "s8", "s24le", "s24be", "s32le", "s32be",
            "f32le", "f32be", "f64le", "f64be", "alaw", "mulaw", "u16le", "u16be",
        ] {
            assert!(reg.demuxer_by_name(name).is_some(), "demuxer {name}");
            assert!(reg.muxer_by_name(name).is_some(), "muxer {name}");
        }
        assert_eq!(reg.muxer_for_filename("x.wav").unwrap().name, "wav");
        assert_eq!(reg.muxer_for_filename("x.aif").unwrap().name, "aiff");
        assert_eq!(reg.muxer_by_name("s24be").unwrap().codecs, &[CodecId::PcmS24be]);
    }
}
