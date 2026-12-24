//! # FFFmpeg — Fast, Forward, Fearless
//!
//! A media toolkit written in Rust with an ffmpeg-compatible command line.
//! This crate is the engine: it gathers every format, codec and filter into one
//! [`Registry`] and runs the threaded transcoding pipeline.
pub mod chunked;
pub mod cli;
pub mod concat;
pub mod gopdec;
pub mod graph;
pub mod lavfi;
pub mod log;
pub mod pardec;
pub mod pipeline;
pub mod probe;

pub use fffmpeg_core as core;
use fffmpeg_core::traits::{Filter, FilterOutput, LinkInfo};
use fffmpeg_core::{FilterDesc, FormatDesc, Frame, MediaType, Options, Registry, Result};
use std::sync::OnceLock;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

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
    #[cfg(feature = "afilters")]
    fffmpeg_afilters::register(&mut reg);
    #[cfg(feature = "aac")]
    fffmpeg_aac::register(&mut reg);
    #[cfg(feature = "codecs-audio")]
    fffmpeg_codecs_audio::register(&mut reg);
    #[cfg(feature = "codecs-video")]
    fffmpeg_codecs_video::register(&mut reg);
    #[cfg(feature = "svtav1")]
    fffmpeg_svtav1::register(&mut reg);
    #[cfg(feature = "videotoolbox")]
    fffmpeg_videotoolbox::register(&mut reg);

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
