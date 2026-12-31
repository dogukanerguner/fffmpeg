//! AVI, FLV, IVF, raw H.264 / HEVC / AV1 / MPEG video elementary streams, subtitle
//! files (SubRip, WebVTT, ASS) and the checksum muxers (`framemd5`, `framecrc`, ...).
use fffmpeg_core::{CodecId, FormatDesc, Registry};

pub mod asf;
mod asfdemux;
pub mod ass;
pub mod av1;
pub mod avi;
pub mod data;
pub mod es;
pub mod ffmeta;
pub mod flv;
pub mod hash;
pub mod hashes;
pub mod ivf;
pub mod lrc;
pub mod mpa;
pub mod mxf;
pub mod nalu;
pub mod nut;
pub mod srt;
pub mod subtitles;
#[cfg(test)]
mod tests;
pub mod util;
pub mod webvtt;

/// Register everything this crate provides.
pub fn register(reg: &mut Registry) {
    reg.add_format(FormatDesc {
        extensions: &["avi"],
        probe: Some(avi::probe),
        demuxer: Some(avi::open),
        muxer: Some(avi::create),
        default_video: CodecId::Mpeg4,
        default_audio: CodecId::Mp3,
        codecs: &[
            CodecId::Mpeg4,
            CodecId::H264,
            CodecId::Hevc,
            CodecId::Mjpeg,
            CodecId::RawVideo,
            CodecId::Png,
            CodecId::ProRes,
            CodecId::Mpeg1Video,
            CodecId::Mpeg2Video,
            CodecId::Vp8,
            CodecId::Vp9,
            CodecId::Av1,
            CodecId::DvVideo,
            CodecId::HuffYuv,
            CodecId::FfvHuff,
            CodecId::Ffv1,
            CodecId::UtVideo,
            CodecId::Fffv,
            CodecId::Mp3,
            CodecId::Mp2,
            CodecId::Aac,
            CodecId::Ac3,
            CodecId::Dts,
            CodecId::Flac,
            CodecId::Vorbis,
            CodecId::PcmS16le,
            CodecId::PcmU8,
            CodecId::PcmS24le,
            CodecId::PcmS32le,
            CodecId::PcmF32le,
            CodecId::PcmF64le,
            CodecId::PcmAlaw,
            CodecId::PcmMulaw,
            CodecId::AdpcmMs,
            CodecId::AdpcmImaWav,
        ],
        ..FormatDesc::new("avi", "AVI (Audio Video Interleaved)")
    });
    reg.add_format(FormatDesc {
        extensions: &["flv"],
        probe: Some(flv::probe),
        demuxer: Some(flv::open),
        muxer: Some(flv::create),
        default_video: CodecId::Flv1,
        default_audio: CodecId::Mp3,
        codecs: &[
            CodecId::H264,
            CodecId::Hevc,
            CodecId::Av1,
            CodecId::Vp9,
            CodecId::Vp8,
            CodecId::Flv1,
            CodecId::Aac,
            CodecId::Mp3,
            CodecId::PcmS16le,
            CodecId::PcmU8,
            CodecId::PcmAlaw,
            CodecId::PcmMulaw,
            CodecId::Speex,
            CodecId::Opus,
            CodecId::Flac,
            CodecId::Ac3,
            CodecId::Eac3,
        ],
        global_header: true,
        ..FormatDesc::new("flv", "FLV (Flash Video)")
    });
    for (name, extensions, muxer) in [
        ("asf", &["asf", "wmv", "wma"][..], asf::create as fffmpeg_core::registry::CreateMuxerFn),
        ("asf_stream", &[], asf::create_stream),
    ] {
        let reads = name == "asf";
        reg.add_format(FormatDesc {
            extensions,
            probe: reads.then_some(asfdemux::probe),
            demuxer: reads.then_some(asfdemux::open),
            muxer: Some(muxer),
            default_video: CodecId::Msmpeg4v3,
            default_audio: CodecId::Wmav2,
            codecs: asf::CODECS,
            global_header: true,
            ..FormatDesc::new(name, "ASF (Advanced / Active Streaming Format)")
        });
    }
    reg.add_format(FormatDesc {
        extensions: &["nut"],
        probe: Some(nut::probe),
        demuxer: Some(nut::open),
        muxer: Some(nut::create),
        default_video: CodecId::Mpeg4,
        default_audio: CodecId::Mp3,
        codecs: nut::CODECS,
        ..FormatDesc::new("nut", "NUT")
    });
    reg.add_format(FormatDesc {
        extensions: &["mxf"],
        probe: Some(mxf::probe),
        demuxer: Some(mxf::open),
        muxer: Some(mxf::create),
        default_video: CodecId::Mpeg2Video,
        default_audio: CodecId::PcmS16le,
        codecs: &[CodecId::Mpeg2Video, CodecId::H264, CodecId::PcmS16le, CodecId::PcmS24le],
        ..FormatDesc::new("mxf", "MXF (Material eXchange Format)")
    });
    reg.add_format(FormatDesc {
        extensions: &["ivf"],
        probe: Some(ivf::probe),
        demuxer: Some(ivf::open),
        muxer: Some(ivf::create),
        default_video: CodecId::Vp9,
        codecs: &[CodecId::Vp8, CodecId::Vp9, CodecId::Av1],
        ..FormatDesc::new("ivf", "On2 IVF")
    });
    reg.add_format(FormatDesc {
        extensions: &["obu"],
        probe: Some(av1::probe),
        demuxer: Some(av1::open),
        muxer: Some(av1::create),
        default_video: CodecId::Av1,
        codecs: &[CodecId::Av1],
        ..FormatDesc::new("obu", "AV1 low overhead OBU")
    });

    // Raw elementary video streams.
    reg.add_format(FormatDesc {
        extensions: &["h264", "264", "avc"],
        probe: Some(es::probe_h264),
        demuxer: Some(es::open_h264),
        muxer: Some(es::create_h264),
        default_video: CodecId::H264,
        codecs: &[CodecId::H264],
        ..FormatDesc::new("h264", "raw H.264 video")
    });
    reg.add_format(FormatDesc {
        extensions: &["hevc", "h265", "265"],
        probe: Some(es::probe_hevc),
        demuxer: Some(es::open_hevc),
        muxer: Some(es::create_hevc),
        default_video: CodecId::Hevc,
        codecs: &[CodecId::Hevc],
        ..FormatDesc::new("hevc", "raw HEVC video")
    });
    reg.add_format(FormatDesc {
        extensions: &["m4v"],
        probe: Some(es::probe_m4v),
        demuxer: Some(es::open_m4v),
        ..FormatDesc::new("m4v", "raw MPEG-4 video")
    });
    // Like ffmpeg, a `.m4v` output file name means MP4; the raw muxer needs `-f m4v`.
    reg.add_format(FormatDesc {
        muxer: Some(es::create_m4v),
        default_video: CodecId::Mpeg4,
        codecs: &[CodecId::Mpeg4],
        ..FormatDesc::new("m4v", "raw MPEG-4 video")
    });
    reg.add_format(FormatDesc {
        extensions: &["m1v", "m2v", "mpv"],
        probe: Some(es::probe_mpegvideo),
        demuxer: Some(es::open_mpegvideo),
        ..FormatDesc::new("mpegvideo", "raw MPEG video")
    });
    reg.add_format(FormatDesc {
        extensions: &["m1v"],
        muxer: Some(es::create_mpeg1video),
        default_video: CodecId::Mpeg1Video,
        codecs: &[CodecId::Mpeg1Video],
        ..FormatDesc::new("mpeg1video", "raw MPEG-1 video")
    });
    reg.add_format(FormatDesc {
        extensions: &["m2v"],
        muxer: Some(es::create_mpeg2video),
        default_video: CodecId::Mpeg2Video,
        codecs: &[CodecId::Mpeg2Video],
        ..FormatDesc::new("mpeg2video", "raw MPEG-2 video")
    });

    // Subtitle files.
    const TEXT_SUBS: &[CodecId] = &[CodecId::Subrip, CodecId::WebVtt, CodecId::Ass, CodecId::MovText, CodecId::Text];
    reg.add_format(FormatDesc {
        aliases: &["subrip"],
        extensions: &["srt"],
        probe: Some(srt::probe),
        demuxer: Some(srt::open),
        muxer: Some(srt::create),
        default_subtitle: CodecId::Subrip,
        codecs: TEXT_SUBS,
        ..FormatDesc::new("srt", "SubRip subtitle")
    });
    reg.add_format(FormatDesc {
        extensions: &["lrc"],
        probe: Some(lrc::probe),
        demuxer: Some(lrc::open),
        muxer: Some(lrc::create),
        default_subtitle: CodecId::Subrip,
        codecs: TEXT_SUBS,
        ..FormatDesc::new("lrc", "LRC lyrics")
    });
    reg.add_format(FormatDesc {
        aliases: &["vtt"],
        extensions: &["vtt"],
        probe: Some(webvtt::probe),
        demuxer: Some(webvtt::open),
        muxer: Some(webvtt::create),
        default_subtitle: CodecId::WebVtt,
        codecs: TEXT_SUBS,
        ..FormatDesc::new("webvtt", "WebVTT subtitle")
    });
    reg.add_format(FormatDesc {
        aliases: &["ssa"],
        extensions: &["ass", "ssa"],
        probe: Some(ass::probe),
        demuxer: Some(ass::open),
        muxer: Some(ass::create),
        default_subtitle: CodecId::Ass,
        codecs: TEXT_SUBS,
        ..FormatDesc::new("ass", "SSA (SubStation Alpha) subtitle")
    });
    reg.add_format(FormatDesc { muxer: Some(data::create), ..FormatDesc::new("data", "raw data") });

    // Checksum and discard muxers.
    // Tags and chapters as text. No default codecs: without `-map` nothing but the
    // metadata is written, as with ffmpeg.
    reg.add_format(FormatDesc {
        extensions: &["ffmeta"],
        probe: Some(ffmeta::probe),
        demuxer: Some(ffmeta::open),
        muxer: Some(ffmeta::create),
        ..FormatDesc::new("ffmetadata", "FFmpeg metadata in text")
    });
    let hashers: [(&'static str, &'static str, fffmpeg_core::registry::CreateMuxerFn); 8] = [
        ("streamhash", "Per-stream hash testing", hash::create_streamhash),
        ("framemd5", "Per-frame MD5 testing", hash::create_framemd5),
        ("framecrc", "framecrc testing", hash::create_framecrc),
        ("framehash", "Per-frame hash testing", hash::create_framehash),
        ("md5", "MD5 testing", hash::create_md5),
        ("crc", "CRC testing", hash::create_crc),
        ("hash", "Hash testing", hash::create_hash),
        ("null", "raw null video", hash::create_null),
    ];
    for (name, long_name, create) in hashers {
        reg.add_format(FormatDesc {
            muxer: Some(create),
            default_video: CodecId::RawVideo,
            default_audio: CodecId::PcmS16le,
            // `-f null` never touches its output name (`-`, `/dev/null`, `NUL`, anything).
            no_file: name == "null",
            ..FormatDesc::new(name, long_name)
        });
    }
}
