//! FLAC codec and container, ALAC encoder, Ogg, MP3 and ADTS containers.
use fffmpeg_core::{CodecDesc, CodecId, FormatDesc, Registry, SampleFormat};

pub mod ac3;
pub mod adts;
pub mod alac;
mod ape;
pub mod chunkdec;
pub mod flac;
pub mod id3;
pub mod mp2;
pub mod mp3;
pub mod ogg;
mod rawaudio;
pub mod sbc;
pub mod tta;
pub mod util;
pub mod wavpack;

/// Register everything this crate provides.
pub fn register(reg: &mut Registry) {
    reg.add_codec(CodecDesc {
        decoder: Some(flac::decoder::make_decoder),
        encoder: Some(flac::encoder::make_encoder),
        sample_fmts: &[SampleFormat::S16, SampleFormat::S32],
        max_channels: 8,
        ..CodecDesc::new(CodecId::Flac, "flac", "FLAC (Free Lossless Audio Codec)")
    });
    reg.add_format(FormatDesc {
        extensions: &["flac"],
        probe: Some(flac::format::probe),
        demuxer: Some(flac::format::open),
        muxer: Some(flac::format::create),
        default_audio: CodecId::Flac,
        // (the image codecs are attached pictures: PICTURE blocks)
        codecs: &[CodecId::Flac, CodecId::Mjpeg, CodecId::Png, CodecId::Gif, CodecId::Bmp],
        ..FormatDesc::new("flac", "raw FLAC")
    });
    reg.add_codec(CodecDesc {
        encoder: Some(alac::encoder::make_encoder),
        sample_fmts: &[SampleFormat::S32, SampleFormat::S16],
        max_channels: 8,
        ..CodecDesc::new(CodecId::Alac, "alac", "ALAC (Apple Lossless Audio Codec)")
    });

    reg.add_codec(CodecDesc {
        decoder: Some(tta::make_decoder),
        encoder: Some(tta::make_encoder),
        sample_fmts: &[SampleFormat::U8, SampleFormat::S16, SampleFormat::S32],
        max_channels: 16,
        ..CodecDesc::new(CodecId::Tta, "tta", "TTA (True Audio)")
    });
    reg.add_format(FormatDesc {
        extensions: &["tta"],
        probe: Some(tta::probe),
        demuxer: Some(tta::open),
        muxer: Some(tta::create),
        default_audio: CodecId::Tta,
        codecs: &[CodecId::Tta],
        ..FormatDesc::new("tta", "TTA (True Audio)")
    });

    reg.add_codec(CodecDesc {
        decoder: Some(wavpack::make_decoder),
        encoder: Some(wavpack::make_encoder),
        sample_fmts: &[SampleFormat::U8, SampleFormat::S16, SampleFormat::S32, SampleFormat::F32],
        ..CodecDesc::new(CodecId::WavPack, "wavpack", "WavPack")
    });
    reg.add_format(FormatDesc {
        extensions: &["wv"],
        probe: Some(wavpack::probe),
        demuxer: Some(wavpack::open),
        muxer: Some(wavpack::create),
        default_audio: CodecId::WavPack,
        codecs: &[CodecId::WavPack],
        ..FormatDesc::new("wv", "WavPack")
    });
    reg.add_codec(CodecDesc {
        decoder: Some(sbc::make_decoder),
        encoder: Some(sbc::make_encoder),
        sample_fmts: &[SampleFormat::S16],
        sample_rates: &[16000, 32000, 44100, 48000],
        max_channels: 2,
        ..CodecDesc::new(CodecId::Sbc, "sbc", "SBC (low-complexity subband codec)")
    });
    reg.add_format(FormatDesc {
        extensions: &["sbc", "msbc"],
        probe: Some(sbc::probe),
        demuxer: Some(sbc::open),
        muxer: Some(sbc::create),
        default_audio: CodecId::Sbc,
        codecs: &[CodecId::Sbc],
        ..FormatDesc::new("sbc", "raw SBC (low-complexity subband codec)")
    });

    reg.add_codec(CodecDesc {
        encoder: Some(mp2::encoder::make_encoder),
        // (like ffmpeg's; float would do, but is mixed down at another level)
        sample_fmts: &[SampleFormat::S16],
        sample_rates: &[44100, 48000, 32000, 22050, 24000, 16000],
        max_channels: 2,
        ..CodecDesc::new(CodecId::Mp2, "mp2", "MP2 (MPEG audio layer 2)")
    });

    // Ogg. The codec specific muxer names come first so that their extensions pick
    // their default codecs; the `ogg` entry lists every extension for probing.
    const OGG_CODECS: &[CodecId] = &[CodecId::Vorbis, CodecId::Opus, CodecId::Flac, CodecId::Theora, CodecId::Speex];
    reg.add_format(FormatDesc {
        extensions: &["opus"],
        muxer: Some(ogg::create),
        default_audio: CodecId::Opus,
        codecs: &[CodecId::Opus],
        ..FormatDesc::new("opus", "Ogg Opus")
    });
    reg.add_format(FormatDesc {
        extensions: &["oga"],
        muxer: Some(ogg::create),
        default_audio: CodecId::Flac,
        codecs: &[CodecId::Vorbis, CodecId::Opus, CodecId::Flac, CodecId::Speex],
        ..FormatDesc::new("oga", "Ogg Audio")
    });
    reg.add_format(FormatDesc {
        extensions: &["ogv"],
        muxer: Some(ogg::create),
        default_video: CodecId::Theora,
        default_audio: CodecId::Vorbis,
        codecs: OGG_CODECS,
        ..FormatDesc::new("ogv", "Ogg Video")
    });
    reg.add_format(FormatDesc {
        extensions: &["spx"],
        muxer: Some(ogg::create),
        default_audio: CodecId::Speex,
        codecs: &[CodecId::Speex],
        ..FormatDesc::new("spx", "Ogg Speex")
    });
    reg.add_format(FormatDesc {
        extensions: &["ogg", "oga", "ogv", "opus", "spx"],
        probe: Some(ogg::probe),
        demuxer: Some(ogg::open),
        muxer: Some(ogg::create),
        default_video: CodecId::Theora,
        default_audio: CodecId::Vorbis,
        codecs: OGG_CODECS,
        ..FormatDesc::new("ogg", "Ogg")
    });

    // MPEG audio. `mp2` comes first so that its extensions select the plain muxer.
    reg.add_format(FormatDesc {
        extensions: &["mp2", "m2a", "mpa"],
        muxer: Some(mp3::create_mp2),
        default_audio: CodecId::Mp2,
        codecs: &[CodecId::Mp1, CodecId::Mp2, CodecId::Mp3],
        ..FormatDesc::new("mp2", "MP2 (MPEG audio layer 2)")
    });
    reg.add_format(FormatDesc {
        extensions: &["mp3", "mp2", "mp1", "m2a", "mpa"],
        probe: Some(mp3::probe),
        demuxer: Some(mp3::open),
        muxer: Some(mp3::create),
        default_audio: CodecId::Mp3,
        // (the image codecs are attached pictures: ID3v2 APIC frames)
        codecs: &[CodecId::Mp1, CodecId::Mp2, CodecId::Mp3, CodecId::Mjpeg, CodecId::Png, CodecId::Gif, CodecId::Bmp],
        ..FormatDesc::new("mp3", "MP2/3 (MPEG audio layer 2/3)")
    });

    // AAC in ADTS: demuxer `aac`, muxer `adts` (as in ffmpeg).
    reg.add_format(FormatDesc {
        extensions: &["aac", "adts"],
        probe: Some(adts::probe),
        demuxer: Some(adts::open),
        ..FormatDesc::new("aac", "raw ADTS AAC (Advanced Audio Coding)")
    });
    reg.add_format(FormatDesc {
        extensions: &["aac", "adts"],
        muxer: Some(adts::create),
        default_audio: CodecId::Aac,
        codecs: &[CodecId::Aac],
        ..FormatDesc::new("adts", "ADTS AAC (Advanced Audio Coding)")
    });

    // Raw AC-3 / E-AC-3.
    reg.add_format(FormatDesc {
        extensions: &["ac3"],
        probe: Some(ac3::probe),
        demuxer: Some(ac3::open),
        muxer: Some(ac3::create),
        default_audio: CodecId::Ac3,
        codecs: &[CodecId::Ac3],
        ..FormatDesc::new("ac3", "raw AC-3")
    });
    reg.add_format(FormatDesc {
        extensions: &["eac3", "ec3"],
        probe: Some(ac3::probe_eac3),
        demuxer: Some(ac3::open),
        muxer: Some(ac3::create_eac3),
        default_audio: CodecId::Eac3,
        codecs: &[CodecId::Eac3],
        ..FormatDesc::new("eac3", "raw E-AC-3")
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use fffmpeg_core::ProbeData;

    #[test]
    fn registry_names_and_extensions() {
        let mut reg = Registry::default();
        register(&mut reg);
        for name in ["flac", "ogg", "mp3", "aac", "ac3", "eac3"] {
            assert!(reg.demuxer_by_name(name).is_some(), "demuxer {name}");
        }
        for name in ["flac", "ogg", "oga", "ogv", "opus", "spx", "mp3", "mp2", "adts", "ac3", "eac3"] {
            assert!(reg.muxer_by_name(name).is_some(), "muxer {name}");
        }
        assert!(reg.demuxer_by_name("adts").is_none() && reg.muxer_by_name("aac").is_none());
        for (file, format, codec) in [
            ("a.flac", "flac", CodecId::Flac),
            ("a.ogg", "ogg", CodecId::Vorbis),
            ("a.oga", "oga", CodecId::Flac),
            ("a.opus", "opus", CodecId::Opus),
            ("a.spx", "spx", CodecId::Speex),
            ("a.ogv", "ogv", CodecId::Vorbis),
            ("a.mp3", "mp3", CodecId::Mp3),
            ("a.mp2", "mp2", CodecId::Mp2),
            ("a.aac", "adts", CodecId::Aac),
            ("a.ac3", "ac3", CodecId::Ac3),
            ("a.eac3", "eac3", CodecId::Eac3),
        ] {
            let f = reg.muxer_for_filename(file).unwrap_or_else(|| panic!("no muxer for {file}"));
            assert_eq!(f.name, format, "{file}");
            assert_eq!(f.default_audio, codec, "{file}");
        }
        // Content beats the extension.
        let mut flac = b"fLaC\x80\x00\x00\x22".to_vec();
        flac.extend_from_slice(&[0x10, 0, 0x10, 0, 0, 0, 0, 0, 0, 0, 0x0a, 0xc4, 0x42, 0xf0, 0, 0, 0, 0]);
        flac.extend_from_slice(&[0; 16]);
        assert_eq!(reg.probe(&ProbeData { buf: &flac, filename: "wrong.mp3" }).unwrap().0.name, "flac");
        let mut ogg = b"OggS\x00\x02".to_vec();
        ogg.extend_from_slice(&[0; 22]);
        assert_eq!(reg.probe(&ProbeData { buf: &ogg, filename: "x.bin" }).unwrap().0.name, "ogg");
        let adts: Vec<u8> = (0..10).flat_map(|_| [0xff, 0xf1, 0x50, 0x80, 0x01, 0x1f, 0xfc, 0x00]).collect();
        assert_eq!(reg.probe(&ProbeData { buf: &adts, filename: "x.bin" }).unwrap().0.name, "aac");
        let mp3: Vec<u8> = (0..12)
            .flat_map(|_| {
                let mut f = vec![0u8; 417];
                f[..4].copy_from_slice(&[0xff, 0xfb, 0x90, 0x64]);
                f
            })
            .collect();
        assert_eq!(reg.probe(&ProbeData { buf: &mp3, filename: "x.bin" }).unwrap().0.name, "mp3");
        let codec = reg.codecs.iter().find(|c| c.name == "flac").expect("flac codec");
        assert!(codec.decoder.is_some() && codec.encoder.is_some());
    }
}
