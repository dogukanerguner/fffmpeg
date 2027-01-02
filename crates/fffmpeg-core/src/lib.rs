//! # fffmpeg-core
//!
//! The foundation of FFFmpeg: media types, timestamps, byte/bit I/O, the plug-in
//! traits ([`Demuxer`], [`Muxer`], [`Decoder`], [`Encoder`], [`Filter`]) and the
//! [`Registry`] that ties implementations together.
pub mod bits;
pub mod codec_id;
pub mod colors;
pub mod cpu;
pub mod error;
pub mod expr;
pub mod flog;
pub mod force_key;
pub mod frame;
pub mod h26x;
pub mod hints;
pub mod io;
pub mod mpeg;
pub mod options;
pub mod orientation;
pub mod packet;
pub mod par;
pub mod pixconv;
pub mod pixfmt;
pub mod planepool;
pub mod rate;
pub mod rate_wish;
pub mod rational;
pub mod redact;
pub mod registry;
pub mod sample;
pub mod samples;
pub mod sws;
pub mod timefmt;
pub mod traits;

pub use codec_id::{CodecId, MediaType};
pub use error::{Error, Result};
pub use frame::{AlphaMode, AudioFrame, Frame, PictureType, Plane, VideoFrame};
pub use io::{Input, Output};
pub use options::{Metadata, Options};
pub use orientation::Orientation;
pub use packet::{Attached, CodecParameters, Disposition, Hdr, Mastering, Packet, PaddingSource, Stream, TileGrid};
pub use pixfmt::{ColorInfo, ColorMatrix, ColorRange, PixelDesc, PixelFormat, PixelKind};
pub use rational::{rescale, Rational};
pub use registry::{CodecDesc, FilterDesc, FormatDesc, ProbeData, Registry, PROBE_EXTENSION, PROBE_MAX};
pub use sample::{AudioData, SampleFormat};
pub use samples::Samples;
pub use traits::{
    AudioFormatPref, Chapter, Decoder, Demuxer, Encoder, EncoderConfig, Filter, FilterOutput, LinkInfo, Muxer,
};

/// Make a little-endian FourCC from 4 ASCII bytes.
pub const fn fourcc(tag: &[u8; 4]) -> u32 {
    u32::from_le_bytes(*tag)
}
