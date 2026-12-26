//! Matroska / WebM (RFC 8794 EBML + RFC 9559 Matroska) demuxer and muxer.
//!
//! Registered formats:
//!
//! * `matroska` (aliases `mkv`, `mka`, `mks`, and `webm` for the demuxer) — demuxer
//!   and muxer; the demuxer handles both document types.
//! * `webm` — muxer restricted to VP8 / VP9 / AV1, Vorbis / Opus and WebVTT.
//!
//! Muxer options: `cluster_time_limit` (ms), `cluster_size_limit` (bytes),
//! `reserve_index_space` (bytes kept free after the header for the Cues), `live`
//! (force streaming layout), `timestamp_scale` (ns per tick, default 1000000).
use fffmpeg_core::{CodecId, Demuxer, FormatDesc, Input, Muxer, Options, Output, Registry, Result};

pub mod codec;
pub mod demux;
pub mod ebml;
pub mod mux;

pub use demux::{probe_doc_type, MatroskaDemuxer};
pub use mux::MatroskaMuxer;

/// Codecs a WebM file may carry.
const WEBM_CODECS: &[CodecId] =
    &[CodecId::Vp8, CodecId::Vp9, CodecId::Av1, CodecId::Vorbis, CodecId::Opus, CodecId::WebVtt];

/// Register everything this crate provides.
pub fn register(reg: &mut Registry) {
    // `webm` first: `-f webm` must select the restricted muxer, while the demuxer
    // lookup falls through to `matroska` (which lists `webm` as an alias).
    reg.add_format(FormatDesc {
        extensions: &["webm"],
        muxer: Some(mux::create_webm),
        default_video: CodecId::Vp9,
        default_audio: CodecId::Opus,
        default_subtitle: CodecId::WebVtt,
        codecs: WEBM_CODECS,
        global_header: true,
        ..FormatDesc::new("webm", "WebM")
    });
    reg.add_format(FormatDesc {
        aliases: &["mkv", "mka", "mks", "webm"],
        extensions: &["mkv", "mks", "mk3d"],
        probe: Some(demux::probe),
        demuxer: Some(demux::open),
        muxer: Some(mux::create_matroska),
        default_video: CodecId::H264,
        // ffmpeg's choice when it is built with libvorbis (AC-3 otherwise, which has no encoder here)
        default_audio: CodecId::Vorbis,
        default_subtitle: CodecId::Ass,
        global_header: true,
        ..FormatDesc::new("matroska", "Matroska / WebM")
    });
    // `x.mka` holds audio only unless streams are mapped (found by the file name: see
    // `Registry::muxer_for_filename`)
    reg.add_format(FormatDesc {
        extensions: &["mka"],
        muxer: Some(mux::create_matroska),
        default_audio: CodecId::Vorbis,
        global_header: true,
        ..FormatDesc::new("matroska", "Matroska / WebM")
    });
}

/// What [`remux`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RemuxStats {
    pub streams: usize,
    pub packets: u64,
    pub bytes: u64,
}

/// Stream-copy a Matroska / WebM input into a new Matroska (or WebM) file: every
/// stream, the container and stream metadata and the chapters are carried over.
pub fn remux(input: Input, output: Output, webm: bool, mux_options: &Options) -> Result<RemuxStats> {
    let mut demuxer = MatroskaDemuxer::open(input, &Options::new())?;
    let mut muxer = MatroskaMuxer::new(output, mux_options, webm)?;
    muxer.set_chapters(demuxer.chapters());
    muxer.write_header(demuxer.streams(), demuxer.metadata())?;
    let mut stats = RemuxStats { streams: demuxer.streams().len(), ..Default::default() };
    loop {
        match demuxer.read_packet() {
            Ok(p) => {
                stats.packets += 1;
                stats.bytes += p.data.len() as u64;
                muxer.write_packet(&p)?;
            }
            Err(e) if e.is_eof() => break,
            Err(e) => return Err(e),
        }
    }
    muxer.write_trailer()?;
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registration() {
        let mut reg = Registry::new();
        register(&mut reg);
        assert_eq!(reg.muxer_by_name("webm").unwrap().name, "webm");
        assert_eq!(reg.muxer_by_name("matroska").unwrap().name, "matroska");
        assert_eq!(reg.muxer_by_name("mkv").unwrap().name, "matroska");
        assert_eq!(reg.demuxer_by_name("webm").unwrap().name, "matroska");
        assert_eq!(reg.demuxer_by_name("mka").unwrap().name, "matroska");
        assert_eq!(reg.muxer_for_filename("a.webm").unwrap().name, "webm");
        assert_eq!(reg.muxer_for_filename("a.mk3d").unwrap().name, "matroska");
        assert!(reg.muxer_by_name("webm").unwrap().global_header);
        assert!(!reg.muxer_by_name("webm").unwrap().supports_codec(CodecId::H264));
    }
}
