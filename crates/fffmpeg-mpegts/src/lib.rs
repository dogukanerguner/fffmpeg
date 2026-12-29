//! MPEG-2 transport streams for FFFmpeg.
//!
//! * `mpegts` — demuxer and muxer (ISO/IEC 13818-1; 188, 192 (M2TS) and 204 byte packets)
//! * `hls` — HTTP Live Streaming muxer (MPEG-TS segments + `.m3u8` playlist) and a
//!   demuxer for local playlists
//! * `mpeg`, `vob`, `dvd`, `svcd`, `vcd` — program streams (ISO/IEC 11172-1 and 13818-1): a
//!   demuxer and muxers
//! * `segment` — generic segmenting muxer for MPEG-TS segments
use fffmpeg_core::{CodecId, FormatDesc, Registry};

mod crc;
pub mod demux;
pub mod es;
pub mod hls;
pub mod mux;
pub mod ps;
pub mod psi;
pub mod psmux;

pub use demux::TsDemuxer;
pub use mux::TsWriter;

/// Register everything this crate provides.
pub fn register(reg: &mut Registry) {
    reg.add_format(FormatDesc {
        extensions: &["ts", "m2ts", "mts", "m2t"],
        probe: Some(demux::probe),
        demuxer: Some(demux::open),
        muxer: Some(mux::create),
        default_video: CodecId::H264,
        default_audio: CodecId::Aac,
        // (no list: what has no stream type goes in as private data)
        ..FormatDesc::new("mpegts", "MPEG-TS (MPEG-2 Transport Stream)")
    });
    let program = FormatDesc { default_audio: CodecId::Mp2, ..FormatDesc::new("", "") };
    reg.add_format(FormatDesc {
        name: "mpeg",
        long_name: "MPEG-1 Systems / MPEG program stream",
        extensions: &["mpg", "mpeg"],
        probe: Some(ps::probe),
        demuxer: Some(ps::open),
        muxer: Some(psmux::mpeg),
        default_video: CodecId::Mpeg1Video,
        ..program
    });
    reg.add_format(FormatDesc {
        name: "vcd",
        long_name: "MPEG-1 Systems / MPEG program stream (VCD)",
        muxer: Some(psmux::vcd),
        default_video: CodecId::Mpeg1Video,
        ..program
    });
    for (name, long_name, extensions, muxer) in [
        ("vob", "MPEG-2 PS (VOB)", &["vob"][..], psmux::vob as fffmpeg_core::registry::CreateMuxerFn),
        ("svcd", "MPEG-2 PS (SVCD)", &[][..], psmux::svcd),
        ("dvd", "MPEG-2 PS (DVD VOB)", &["dvd"][..], psmux::dvd),
    ] {
        let default_video = CodecId::Mpeg2Video;
        reg.add_format(FormatDesc { name, long_name, extensions, muxer: Some(muxer), default_video, ..program });
    }
    reg.add_format(FormatDesc {
        aliases: &["applehttp"],
        extensions: &["m3u8"],
        probe: Some(hls::probe),
        demuxer: Some(hls::open),
        muxer: Some(hls::create),
        default_video: CodecId::H264,
        default_audio: CodecId::Aac,
        codecs: mux::CODECS,
        no_file: true,
        ..FormatDesc::new("hls", "Apple HTTP Live Streaming")
    });
    reg.add_format(FormatDesc {
        aliases: &["stream_segment", "ssegment"],
        muxer: Some(hls::create_segment),
        default_video: CodecId::H264,
        default_audio: CodecId::Aac,
        codecs: mux::CODECS,
        no_file: true,
        ..FormatDesc::new("segment", "segment (MPEG-TS segments)")
    });
}
