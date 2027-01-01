//! # FFFmpeg — Fast, Forward, Fearless
//!
//! A media toolkit written in Rust with an ffmpeg-compatible command line.
//! This crate is the engine: it gathers every format, codec and filter into one
//! [`Registry`] and runs the threaded transcoding pipeline.
mod balance;
#[cfg(target_os = "macos")]
pub mod blocks;
pub mod bsf;
pub mod chunked;
pub mod cli;
pub mod concat;
pub mod debug_ts;
pub mod discont;
pub mod fail;
pub mod gfilters;
pub mod gopdec;
pub mod graph;
pub mod keys;
pub mod lavfi;
pub mod log;
pub mod pace;
pub mod pardec;
pub mod pipeline;
pub mod probe;
mod sampfmt;
pub mod segmux;
#[cfg(all(feature = "h264", feature = "h264enc"))]
pub mod smart;
#[cfg(not(all(feature = "h264", feature = "h264enc")))]
#[path = "smart_stub.rs"]
pub mod smart;
#[cfg(feature = "vfx")]
pub mod subs;
pub mod target;
pub mod timing;
pub mod vsync;

pub use fffmpeg_core as core;
use fffmpeg_core::traits::{Filter, FilterOutput, LinkInfo};
use fffmpeg_core::{CodecId, FilterDesc, FormatDesc, Frame, MediaType, Options, Registry, Result};
use std::sync::OnceLock;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// The ffmpeg release whose command line, messages and exit statuses FFFmpeg follows.
/// It is what the version line shows when the program is started under the name `ffmpeg`.
pub const FFMPEG_COMPAT: &str = "8.1";

/// The string written as `encoder` metadata.
pub fn ident() -> String {
    format!("FFFmpeg {VERSION}")
}

struct Passthrough(MediaType);

impl Filter for Passthrough {
    fn inputs(&self) -> Vec<MediaType> {
        vec![self.0]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![self.0]
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        Ok(inputs.to_vec())
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        out.push((0, frame));
        Ok(())
    }
}

fn make_null(_o: &Options) -> Result<Box<dyn Filter>> {
    Ok(Box::new(Passthrough(MediaType::Video)))
}
fn make_anull(_o: &Options) -> Result<Box<dyn Filter>> {
    Ok(Box::new(Passthrough(MediaType::Audio)))
}

/// Demuxer for the concatenated segments of an HLS playlist: chosen by content.
#[cfg(feature = "hls")]
fn hls_segments_open(mut input: fffmpeg_core::Input, opts: &Options) -> Result<Box<dyn fffmpeg_core::Demuxer>> {
    use fffmpeg_core::{Error, ProbeData};
    let name = input.name().to_string();
    let reg = registry();
    let mut found = None;
    // Small probes first: a low bit rate live stream delivers data slowly.
    for size in [4 * 1024, 64 * 1024, 256 * 1024] {
        let head = input.peek(size)?;
        let short = head.len() < size;
        let candidates = Registry {
            formats: reg.formats.iter().filter(|f| !f.no_file && f.demuxer.is_some()).cloned().collect(),
            ..Registry::new()
        };
        if let Some((d, score)) = candidates.probe(&ProbeData { buf: head, filename: &name }) {
            if score > fffmpeg_core::PROBE_EXTENSION || short || size == 256 * 1024 {
                found = reg.formats.iter().find(|f| f.name == d.name);
                break;
            }
        }
        if short {
            break;
        }
    }
    let desc =
        found.ok_or_else(|| Error::invalid(format!("{name}: could not detect the format of the HLS segments")))?;
    log_verbose!("hls: segments are '{}'", desc.name);
    (desc.demuxer.unwrap())(input, opts)
}

#[cfg(all(feature = "network", feature = "mpegts"))]
fn rtsp_open(input: fffmpeg_core::Input, opts: &Options) -> Result<Box<dyn fffmpeg_core::Demuxer>> {
    fffmpeg_net::rtsp::open(input, opts, fffmpeg_mpegts::demux::describe_video)
}

#[cfg(all(feature = "network", feature = "mpegts"))]
fn whep_open(input: fffmpeg_core::Input, opts: &Options) -> Result<Box<dyn fffmpeg_core::Demuxer>> {
    fffmpeg_net::whip::demuxer(input, opts, fffmpeg_mpegts::demux::describe_video)
}

#[cfg(all(feature = "network", feature = "mpegts"))]
fn sdp_open(input: fffmpeg_core::Input, opts: &Options) -> Result<Box<dyn fffmpeg_core::Demuxer>> {
    fffmpeg_net::rtsp::open_sdp(input, opts, fffmpeg_mpegts::demux::describe_video)
}

#[cfg(all(feature = "network", feature = "mpegts"))]
fn rtp_open(input: fffmpeg_core::Input, opts: &Options) -> Result<Box<dyn fffmpeg_core::Demuxer>> {
    fffmpeg_net::rtsp::open_rtp(input, opts, fffmpeg_mpegts::demux::describe_video, fffmpeg_mpegts::demux::open)
}

#[cfg(all(feature = "network", feature = "mpegts"))]
fn rtp_mpegts_create(out: fffmpeg_core::Output, opts: &Options) -> Result<Box<dyn fffmpeg_core::Muxer>> {
    fffmpeg_mpegts::mux::create(fffmpeg_net::rtsp::open_ts_output(out.name(), opts)?, opts)
}

#[cfg(feature = "hls")]
fn hls_open(input: fffmpeg_core::Input, opts: &Options) -> Result<Box<dyn fffmpeg_core::Demuxer>> {
    fffmpeg_net::hls::open(input, opts, hls_segments_open)
}

#[cfg(feature = "hls")]
fn net_log(level: u8, msg: &str) {
    if log::enabled(level) {
        log::raw(level, &format!("{msg}\n"));
    }
}

fn build_registry() -> Registry {
    let mut reg = Registry::new();
    fffmpeg_raw::register(&mut reg);
    #[cfg(feature = "pcm")]
    fffmpeg_pcm::register(&mut reg);
    #[cfg(feature = "audio")]
    fffmpeg_audio::register(&mut reg);
    #[cfg(feature = "jpeg")]
    fffmpeg_jpeg::register(&mut reg);
    #[cfg(feature = "image")]
    fffmpeg_image::register(&mut reg);
    #[cfg(feature = "mp4")]
    fffmpeg_mp4::register(&mut reg);
    #[cfg(feature = "matroska")]
    fffmpeg_matroska::register(&mut reg);
    #[cfg(feature = "formats")]
    fffmpeg_formats::register(&mut reg);
    #[cfg(feature = "mpegts")]
    fffmpeg_mpegts::register(&mut reg);
    #[cfg(feature = "vfilters")]
    fffmpeg_vfilters::register(&mut reg);
    #[cfg(feature = "vfx")]
    fffmpeg_vfx::register(&mut reg);
    #[cfg(feature = "vfx")]
    fffmpeg_vfx::subtitles::set_container_loader(subs::load);
    #[cfg(feature = "afilters")]
    fffmpeg_afilters::register(&mut reg);
    #[cfg(feature = "aac")]
    fffmpeg_aac::register(&mut reg);
    #[cfg(feature = "ac3")]
    fffmpeg_ac3::register(&mut reg);
    #[cfg(feature = "mpeg12")]
    fffmpeg_mpeg12::register(&mut reg);
    #[cfg(feature = "ffv1")]
    fffmpeg_ffv1::register(&mut reg);
    #[cfg(feature = "prores")]
    fffmpeg_prores::register(&mut reg);
    #[cfg(feature = "h264")]
    fffmpeg_h264::register(&mut reg);
    #[cfg(feature = "h264enc")]
    fffmpeg_h264enc::register(&mut reg);
    #[cfg(feature = "hevc")]
    fffmpeg_hevc::register(&mut reg);
    #[cfg(feature = "hevcenc")]
    fffmpeg_hevcenc::register(&mut reg);
    #[cfg(feature = "vp9")]
    fffmpeg_vp9::register(&mut reg);
    #[cfg(feature = "vp9enc")]
    fffmpeg_vp9enc::register(&mut reg);
    #[cfg(feature = "codecs-audio")]
    fffmpeg_codecs_audio::register(&mut reg);
    #[cfg(feature = "codecs-video")]
    fffmpeg_codecs_video::register(&mut reg);
    #[cfg(feature = "svtav1")]
    fffmpeg_svtav1::register(&mut reg);
    #[cfg(feature = "x264")]
    fffmpeg_x264::register(&mut reg);
    #[cfg(feature = "videotoolbox")]
    fffmpeg_videotoolbox::register(&mut reg);

    #[cfg(all(feature = "network", feature = "mpegts"))]
    reg.add_format(FormatDesc {
        probe: Some(fffmpeg_net::rtsp::probe),
        demuxer: Some(rtsp_open),
        muxer: Some(fffmpeg_net::rtsp::rtsp_muxer),
        default_video: CodecId::H264,
        default_audio: CodecId::Aac,
        no_file: true,
        ..FormatDesc::new("rtsp", "RTSP")
    });
    #[cfg(all(feature = "network", feature = "mpegts"))]
    reg.add_format(FormatDesc {
        probe: Some(fffmpeg_net::rtsp::probe_rtp),
        demuxer: Some(rtp_open),
        muxer: Some(fffmpeg_net::rtsp::rtp_muxer),
        default_video: CodecId::H264,
        default_audio: CodecId::PcmMulaw,
        no_file: true,
        ..FormatDesc::new("rtp", "RTP")
    });
    #[cfg(feature = "network")]
    reg.add_format(FormatDesc {
        muxer: Some(fffmpeg_net::whip::muxer),
        default_video: CodecId::H264,
        default_audio: CodecId::Opus,
        no_file: true,
        ..FormatDesc::new("whip", "WebRTC-HTTP ingestion protocol")
    });
    #[cfg(all(feature = "network", feature = "mpegts"))]
    reg.add_format(FormatDesc {
        demuxer: Some(whep_open),
        no_file: true,
        ..FormatDesc::new("whep", "WebRTC-HTTP egress protocol")
    });
    #[cfg(all(feature = "network", feature = "mpegts"))]
    reg.add_format(FormatDesc {
        extensions: &["sdp"],
        probe: Some(fffmpeg_net::rtsp::probe_sdp),
        demuxer: Some(sdp_open),
        ..FormatDesc::new("sdp", "SDP")
    });
    #[cfg(all(feature = "network", feature = "mpegts"))]
    reg.add_format(FormatDesc {
        muxer: Some(rtp_mpegts_create),
        default_video: CodecId::H264,
        default_audio: CodecId::Aac,
        no_file: true,
        ..FormatDesc::new("rtp_mpegts", "RTP/MPEG-TS")
    });
    #[cfg(feature = "hls")]
    {
        // http:// and https:// (when built with `network`) and the full HLS demuxer, which
        // replaces the local-only one of the mpegts crate.
        fffmpeg_net::register_protocols();
        fffmpeg_net::log::set_logger(net_log);
        match reg.formats.iter_mut().find(|f| f.name == "hls") {
            Some(f) => {
                f.probe = Some(fffmpeg_net::hls::probe);
                f.demuxer = Some(hls_open);
            }
            None => reg.add_format(FormatDesc {
                aliases: &["applehttp"],
                extensions: &["m3u8"],
                probe: Some(fffmpeg_net::hls::probe),
                demuxer: Some(hls_open),
                no_file: true,
                ..FormatDesc::new("hls", "Apple HTTP Live Streaming")
            }),
        }
    }
    reg.add_format(FormatDesc {
        probe: Some(concat::probe),
        demuxer: Some(concat::open),
        no_file: true,
        extensions: &["ffconcat"],
        ..FormatDesc::new("concat", "Virtual concatenation script")
    });
    reg.add_format(FormatDesc {
        demuxer: Some(lavfi::open),
        no_file: true,
        ..FormatDesc::new("lavfi", "Libavfilter-style virtual input (filtergraph of sources)")
    });
    segmux::register(&mut reg);
    gfilters::register(&mut reg);
    // Built-in pass-through filters so the engine works even without the filter crates.
    if reg.filter("null").is_none() {
        reg.add_filter(FilterDesc {
            name: "null",
            description: "Pass the source unchanged to the output.",
            positional: &[],
            make: make_null,
            signature: "V->V",
        });
    }
    if reg.filter("anull").is_none() {
        reg.add_filter(FilterDesc {
            name: "anull",
            description: "Pass the source unchanged to the output.",
            positional: &[],
            make: make_anull,
            signature: "A->A",
        });
    }
    reg
}

/// The global registry with everything compiled into this build.
pub fn registry() -> &'static Registry {
    static REG: OnceLock<Registry> = OnceLock::new();
    REG.get_or_init(build_registry)
}
