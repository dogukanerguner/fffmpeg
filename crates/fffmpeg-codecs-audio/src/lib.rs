//! Audio codec bridges for FFFmpeg.
//!
//! Unlike its sibling crates, this crate does not implement codecs itself: it adapts
//! existing pure-Rust codec libraries to FFFmpeg's [`Decoder`](fffmpeg_core::Decoder) /
//! [`Encoder`](fffmpeg_core::Encoder) traits, so real-world files work from day one.
//!
//! | cargo feature | default | registers | backend (licence) |
//! |---|---|---|---|
//! | `symphonia` | yes | decoders `mp3`, `mp2`, `mp1`, `aac`, `vorbis` (1–2 ch), `alac`; at priority −10 `flac_symphonia`, `pcm_*_symphonia`, `adpcm_*_symphonia` | Symphonia codec crates (MPL-2.0) |
//! | `lewton` | yes | decoder `vorbis` for more than two channels (all streams without `symphonia`) | `lewton` (MIT / Apache-2.0) |
//! | `opus` | yes | decoder `opus`, encoder `libopus` | `opus-pure` (BSD-3-Clause) |
//! | `mp3-encoder` | yes | encoder `rusty_mp3` | `rusty_mp3` (Apache-2.0) |
//! | `vorbis-encoder` | yes | encoder `libvorbis` | `vorbis-enc` (BSD-3-Clause) |
//! | `lame` | **no** | encoder `libmp3lame` (priority 10) | LAME, compiled from C (**LGPL**) |
//! | `symphonia-simd` | no | – (faster transforms in the Symphonia decoders) | `rustfft` (MIT / Apache-2.0) |
//!
//! Everything in the default set is pure Rust; nothing links a C library.
//!
//! # Conventions
//!
//! * Decoders output planar audio in the codec's natural sample type (`f32` for the
//!   lossy codecs, `S16` / left-justified `S32` for lossless ones) and stamp frames
//!   with the packet's pts and time base; packets without a pts continue the timeline.
//! * Encoder delay: a decoder drops `CodecParameters::initial_padding` samples from
//!   the start of the stream — and nothing else — moving the pts forward accordingly.
//!   Demuxers copy the container's notion of priming there (Opus pre-skip, the LAME
//!   tag's delay, an MP4 edit list).
//! * A corrupt packet yields `Error::InvalidData` from `send_packet`; the decoder
//!   stays usable and the next packet is decoded normally.
//! * Encoders take planar frames of any length, emit packets in the configured time
//!   base starting at `first_pts − initial_padding`, and shorten the last packet's
//!   duration so the stream ends exactly with the input.
//!
//! # Known limits of the backends
//!
//! * `aac`: AAC-LC only, up to two channels. HE-AAC streams decode their LC core
//!   (half the bandwidth, no parametric stereo); Main / LTP / ER profiles are refused.
//! * `adpcm_ima_*_symphonia`: within a few LSB of libavcodec (about 50 dB), not bit
//!   exact; `adpcm_ms_symphonia`, `flac_symphonia`, `alac` and the PCM family are.
//! * `vorbis` with only the `symphonia` feature is limited to mono / stereo.
//! * `rusty_mp3` has a single speed setting (`compression_level` is accepted and
//!   ignored) and no ABR mode.
use fffmpeg_core::Registry;

mod util;

#[cfg(any(feature = "symphonia", feature = "mp3-encoder", feature = "lame"))]
mod mpa;

#[cfg(feature = "symphonia")]
mod sym;

#[cfg(feature = "symphonia")]
pub mod aac;
#[cfg(feature = "symphonia")]
pub mod alac;
#[cfg(feature = "symphonia")]
pub mod flac;
#[cfg(feature = "symphonia")]
pub mod mp3;
#[cfg(feature = "symphonia")]
pub mod pcm;
#[cfg(any(feature = "symphonia", feature = "lewton", feature = "native-vorbis"))]
pub mod vorbis;

#[cfg(feature = "opus")]
pub mod opus;
#[cfg(feature = "opus")]
mod opusdec;

#[cfg(feature = "mp3-encoder")]
pub mod mp3enc;

#[cfg(feature = "vorbis-encoder")]
pub mod vorbisenc;

#[cfg(feature = "lame")]
pub mod lame;

/// Priority of the fallback decoders that duplicate native FFFmpeg implementations.
pub const FALLBACK_PRIORITY: i32 = -10;

/// Register everything this crate was compiled with.
#[allow(unused_variables)]
pub fn register(reg: &mut Registry) {
    #[cfg(feature = "symphonia")]
    register_symphonia(reg);

    #[cfg(any(feature = "symphonia", feature = "lewton", feature = "native-vorbis"))]
    {
        use fffmpeg_core::{CodecDesc, CodecId};
        reg.add_codec(CodecDesc {
            decoder: Some(vorbis::make_decoder),
            ..CodecDesc::new(CodecId::Vorbis, "vorbis", "Vorbis")
        });
    }

    #[cfg(feature = "opus")]
    {
        use fffmpeg_core::{CodecDesc, CodecId, SampleFormat};
        reg.add_codec(CodecDesc {
            decoder: Some(opus::make_decoder),
            ..CodecDesc::new(CodecId::Opus, "opus", "Opus (opus-pure)")
        });
        reg.add_codec(CodecDesc {
            encoder: Some(opus::make_encoder),
            sample_fmts: &[SampleFormat::F32, SampleFormat::S16],
            sample_rates: &[48000, 24000, 16000, 12000, 8000],
            max_channels: 8,
            ..CodecDesc::new(CodecId::Opus, "libopus", "Opus (opus-pure, pure Rust)")
        });
    }

    #[cfg(feature = "mp3-encoder")]
    {
        use fffmpeg_core::{CodecDesc, CodecId, SampleFormat};
        reg.add_codec(CodecDesc {
            encoder: Some(mp3enc::make_encoder),
            sample_fmts: &[SampleFormat::F32, SampleFormat::S16],
            sample_rates: mp3enc::SAMPLE_RATES,
            max_channels: 2,
            ..CodecDesc::new(CodecId::Mp3, "rusty_mp3", "MP3 (MPEG audio layer 3) (rusty_mp3, pure Rust)")
        });
    }

    #[cfg(feature = "lame")]
    {
        use fffmpeg_core::{CodecDesc, CodecId, SampleFormat};
        reg.add_codec(CodecDesc {
            encoder: Some(lame::make_encoder),
            sample_fmts: &[SampleFormat::F32, SampleFormat::S16],
            sample_rates: lame::SAMPLE_RATES,
            max_channels: 2,
            priority: 10,
            ..CodecDesc::new(CodecId::Mp3, "libmp3lame", "libmp3lame MP3 (MPEG audio layer 3)")
        });
    }

    #[cfg(feature = "vorbis-encoder")]
    {
        use fffmpeg_core::{CodecDesc, CodecId, SampleFormat};
        reg.add_codec(CodecDesc {
            encoder: Some(vorbisenc::make_encoder),
            sample_fmts: &[SampleFormat::F32],
            max_channels: 8,
            ..CodecDesc::new(CodecId::Vorbis, "libvorbis", "Vorbis (vorbis-enc, pure-Rust aoTuV)")
        });
    }
}

#[cfg(feature = "symphonia")]
fn register_symphonia(reg: &mut Registry) {
    use fffmpeg_core::{CodecDesc, CodecId};

    let dec = |id: CodecId, name: &'static str, long: &'static str, f: fffmpeg_core::registry::MakeDecoderFn| {
        CodecDesc { decoder: Some(f), ..CodecDesc::new(id, name, long) }
    };
    reg.add_codec(dec(CodecId::Mp3, "mp3", "MP3 (MPEG audio layer 3) (Symphonia)", mp3::make_decoder));
    reg.add_codec(dec(CodecId::Mp2, "mp2", "MP2 (MPEG audio layer 2) (Symphonia)", mp3::make_decoder));
    reg.add_codec(dec(CodecId::Mp1, "mp1", "MP1 (MPEG audio layer 1) (Symphonia)", mp3::make_decoder));
    reg.add_codec(dec(CodecId::Aac, "aac", "AAC (Advanced Audio Coding) LC (Symphonia)", aac::make_decoder));
    reg.add_codec(dec(CodecId::Alac, "alac", "ALAC (Apple Lossless Audio Codec) (Symphonia)", alac::make_decoder));

    // Fallbacks behind the native implementations of sibling crates.
    let fallback = |id: CodecId, name: &'static str, f: fffmpeg_core::registry::MakeDecoderFn| CodecDesc {
        decoder: Some(f),
        priority: FALLBACK_PRIORITY,
        ..CodecDesc::new(id, name, "Symphonia fallback decoder")
    };
    reg.add_codec(fallback(CodecId::Flac, "flac_symphonia", flac::make_decoder));
    for &id in pcm::PCM_IDS {
        reg.add_codec(fallback(id, fallback_name(id), pcm::make_pcm_decoder));
    }
    for &id in pcm::ADPCM_IDS {
        reg.add_codec(fallback(id, fallback_name(id), pcm::make_adpcm_decoder));
    }
}

/// `<codec>_symphonia` for the fallback decoders.
#[cfg(feature = "symphonia")]
fn fallback_name(id: fffmpeg_core::CodecId) -> &'static str {
    use fffmpeg_core::CodecId::*;
    match id {
        PcmU8 => "pcm_u8_symphonia",
        PcmS8 => "pcm_s8_symphonia",
        PcmS16le => "pcm_s16le_symphonia",
        PcmS16be => "pcm_s16be_symphonia",
        PcmU16le => "pcm_u16le_symphonia",
        PcmU16be => "pcm_u16be_symphonia",
        PcmS24le => "pcm_s24le_symphonia",
        PcmS24be => "pcm_s24be_symphonia",
        PcmS32le => "pcm_s32le_symphonia",
        PcmS32be => "pcm_s32be_symphonia",
        PcmF32le => "pcm_f32le_symphonia",
        PcmF32be => "pcm_f32be_symphonia",
        PcmF64le => "pcm_f64le_symphonia",
        PcmF64be => "pcm_f64be_symphonia",
        PcmAlaw => "pcm_alaw_symphonia",
        PcmMulaw => "pcm_mulaw_symphonia",
        AdpcmMs => "adpcm_ms_symphonia",
        AdpcmImaWav => "adpcm_ima_wav_symphonia",
        AdpcmImaQt => "adpcm_ima_qt_symphonia",
        _ => "symphonia",
    }
}
