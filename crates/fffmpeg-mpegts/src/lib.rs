//! MPEG-2 transport streams for FFFmpeg.
//!
//! * `mpegts` — demuxer and muxer (ISO/IEC 13818-1; 188, 192 (M2TS) and 204 byte packets)
//! * `hls` — HTTP Live Streaming muxer (MPEG-TS segments + `.m3u8` playlist) and a
//!   demuxer for local playlists
//! * `segment` — generic segmenting muxer for MPEG-TS segments
use fffmpeg_core::{CodecId, FormatDesc, Registry};

mod crc;
pub mod demux;
pub mod es;
pub mod hls;
pub mod mux;
pub mod psi;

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
