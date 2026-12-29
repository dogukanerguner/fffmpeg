//! MP4 / MOV / M4A (ISO base media file format, QuickTime) demuxer and muxer.
//!
//! * Demuxer: progressive and fragmented files, edit lists, iTunes / QuickTime
//!   metadata, chapters, cover art, seeking; still pictures (HEIC, AVIF).
//! * Muxer: progressive (`moov` at the end), `movflags=+faststart`, and fragmented
//!   output (`movflags=frag_keyframe+empty_moov...`, `frag_duration`) that also works
//!   on pipes.
use fffmpeg_core::{CodecId, FormatDesc, Registry};

pub mod boxes;
pub mod codec;
pub mod demux;
mod heif;
pub mod mux;
pub mod remux;

pub use demux::Mp4Demuxer;
pub use mux::Mp4Muxer;
pub use remux::{remux, RemuxStats};

/// Codecs the muxer can store (the union over the mp4 / mov flavours).
const CODECS: &[CodecId] = &[
    CodecId::H264,
    CodecId::Hevc,
    CodecId::Av1,
    CodecId::Vp9,
    CodecId::Vp8,
    CodecId::Mpeg4,
    CodecId::Mpeg2Video,
    CodecId::Mpeg1Video,
    CodecId::Mjpeg,
    CodecId::Png,
    CodecId::ProRes,
    CodecId::Ffv1,
    CodecId::Aac,
    CodecId::Mp3,
    CodecId::Mp2,
    CodecId::Alac,
    CodecId::Flac,
    CodecId::Opus,
    CodecId::Ac3,
    CodecId::Eac3,
    CodecId::AmrNb,
    CodecId::AmrWb,
    CodecId::PcmS16le,
    CodecId::PcmS16be,
    CodecId::PcmS24le,
    CodecId::PcmS24be,
    CodecId::PcmS32le,
    CodecId::PcmS32be,
    CodecId::PcmF32le,
    CodecId::PcmF32be,
    CodecId::PcmF64le,
    CodecId::PcmF64be,
    CodecId::PcmU8,
    CodecId::PcmS8,
    CodecId::PcmAlaw,
    CodecId::PcmMulaw,
    CodecId::MovText,
    CodecId::WebVtt,
    CodecId::Subrip,
    CodecId::Text,
    CodecId::BinData,
];

/// Register everything this crate provides.
///
/// One demuxer reads the whole family. The muxers are registered under the names ffmpeg
/// uses (`mov`, `ipod`, `3gp`, ...), because each flavour writes different brands, sample
/// entries and tags; the flavour entries come first so that `-f mov` and `out.m4a` find
/// them before the `mp4` entry, whose aliases only name the demuxer.
pub fn register(reg: &mut Registry) {
    let flavour = |name: &'static str,
                   long_name: &'static str,
                   extensions: &'static [&'static str],
                   muxer: fffmpeg_core::registry::CreateMuxerFn| FormatDesc {
        extensions,
        muxer: Some(muxer),
        default_video: CodecId::H264,
        default_audio: CodecId::Aac,
        codecs: CODECS,
        global_header: true,
        ..FormatDesc::new(name, long_name)
    };
    reg.add_format(flavour("mov", "QuickTime / MOV", &["mov", "qt"], mux::create_mov));
    reg.add_format(flavour("ipod", "iPod H.264 MP4 (MPEG-4 Part 14)", &["m4a", "m4v", "m4b"], mux::create_ipod));
    reg.add_format(flavour("3gp", "3GP (3GPP file format)", &["3gp"], mux::create_3gp));
    reg.add_format(flavour("3g2", "3GP2 (3GPP2 file format)", &["3g2"], mux::create_3g2));
    reg.add_format(flavour("psp", "PSP MP4 (MPEG-4 Part 14)", &[], mux::create_psp));
    reg.add_format(flavour("f4v", "F4V Adobe Flash Video", &["f4v"], mux::create_f4v));
    reg.add_format(flavour("ismv", "ISMV/ISMA (Smooth Streaming)", &["ismv", "isma"], mux::create_ismv));
    reg.add_format(FormatDesc {
        // (`-f m4v` is ffmpeg's raw MPEG-4 video format, not this one)
        aliases: &["mov", "m4a", "3gp", "3g2", "ipod", "ismv", "mj2", "psp", "f4v"],
        extensions: &[
            "mp4", "m4a", "m4v", "mov", "3gp", "3g2", "m4b", "f4v", "qt", "ismv", "isma", "mj2", "heic", "heif", "avif",
        ],
        probe: Some(demux::probe),
        demuxer: Some(demux::open),
        muxer: Some(mux::create),
        default_video: CodecId::H264,
        default_audio: CodecId::Aac,
        // (no default subtitle codec, as in ffmpeg: subtitles go in when asked for)
        codecs: CODECS,
        global_header: true,
        ..FormatDesc::new("mp4", "MP4 (MPEG-4 Part 14) / QuickTime MOV")
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use fffmpeg_core::ProbeData;

    #[test]
    fn registration() {
        let mut reg = Registry::new();
        register(&mut reg);
        // `-f m4v` is ffmpeg's raw MPEG-4 video format: not a name of this crate
        assert!(reg.muxer_by_name("m4v").is_none() && reg.demuxer_by_name("m4v").is_none());
        for name in ["mp4", "mov", "m4a", "3gp", "3g2", "ipod", "ismv"] {
            assert!(reg.demuxer_by_name(name).is_some(), "{name}");
            assert!(reg.muxer_by_name(name).is_some(), "{name}");
        }
        // The muxer flavour follows the file name the way ffmpeg's does.
        for (file, name) in [
            ("a.mp4", "mp4"),
            ("A.MP4", "mp4"),
            ("a.m4a", "ipod"),
            ("a.m4v", "ipod"),
            ("a.m4b", "ipod"),
            ("a.mov", "mov"),
            ("a.3gp", "3gp"),
            ("a.3g2", "3g2"),
            ("a.f4v", "f4v"),
        ] {
            assert_eq!(reg.muxer_for_filename(file).map(|f| f.name), Some(name), "{file}");
        }
        assert_eq!(reg.muxer_by_name("mov").map(|f| f.name), Some("mov"));
        assert_eq!(reg.muxer_by_name("ipod").map(|f| f.name), Some("ipod"));
        assert_eq!(reg.demuxer_by_name("mov").map(|f| f.name), Some("mp4"));
        let f = reg.muxer_by_name("mp4").unwrap();
        assert!(f.global_header);
        assert_eq!(
            (f.default_video, f.default_audio, f.default_subtitle),
            (CodecId::H264, CodecId::Aac, CodecId::Unknown)
        );
        assert!(f.supports_codec(CodecId::Hevc) && !f.supports_codec(CodecId::Vorbis));
        let head = b"\0\0\0\x1cftypisom\0\0\x02\0isomiso2mp41\0\0\0\x08free";
        let (fmt, score) = reg.probe(&ProbeData { buf: head, filename: "clip.bin" }).unwrap();
        assert_eq!((fmt.name, score), ("mp4", 100));
    }
}
