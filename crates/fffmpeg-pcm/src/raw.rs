//! Headerless PCM streams (`-f s16le`, `-f f32be`, `-f mulaw`, ...).
use crate::common::{audio_stream, pcm_params, single_audio, Chunker};
use fffmpeg_core::sample::parse_channel_layout;
use fffmpeg_core::{CodecId, Demuxer, Error, Input, Metadata, Muxer, Options, Output, Packet, Result, Stream};

pub const DEFAULT_SAMPLE_RATE: u32 = 44100;
pub const DEFAULT_CHANNELS: u16 = 1;

pub struct RawPcmDemuxer {
    streams: Vec<Stream>,
    metadata: Metadata,
    ck: Chunker,
}

fn option<'a>(opts: &'a Options, names: &[&str]) -> Option<(&'a str, String)> {
    names.iter().find_map(|n| opts.get(n).map(|v| (v, n.to_string())))
}

/// Open a raw PCM stream of codec `id`. Options: `sample_rate` / `ar` (default 44100),
/// `channels` / `ac` (default 1) or `ch_layout` / `channel_layout`.
pub fn open(input: Input, opts: &Options, id: CodecId) -> Result<Box<dyn Demuxer>> {
    let sample_rate = match option(opts, &["sample_rate", "ar"]) {
        Some((v, name)) => match v.trim().parse::<u32>() {
            Ok(n) if n > 0 => n,
            _ => return Err(Error::arg(format!("invalid value '{v}' for option '{name}'"))),
        },
        None => DEFAULT_SAMPLE_RATE,
    };
    let channels = match option(opts, &["channels", "ac"]) {
        Some((v, name)) => match v.trim().parse::<u16>() {
            Ok(n) if n > 0 => n,
            _ => return Err(Error::arg(format!("invalid value '{v}' for option '{name}'"))),
        },
        None => match option(opts, &["ch_layout", "channel_layout"]) {
            Some((v, name)) => parse_channel_layout(v.trim())
                .ok_or_else(|| Error::arg(format!("invalid value '{v}' for option '{name}'")))?,
            None => DEFAULT_CHANNELS,
        },
    };
    let params = pcm_params(id, sample_rate, channels)?;
    let start = input.tell();
    let end = input.size();
    let ck = Chunker::new(input, start, end, &params);
    let stream = audio_stream(params, ck.total_samples());
    Ok(Box::new(RawPcmDemuxer { streams: vec![stream], metadata: Metadata::new(), ck }))
}

impl Demuxer for RawPcmDemuxer {
    fn streams(&self) -> &[Stream] {
        &self.streams
    }
    fn metadata(&self) -> &Metadata {
        &self.metadata
    }
    fn read_packet(&mut self) -> Result<Packet> {
        self.ck.read_packet()
    }
    fn seek(&mut self, ts_us: i64) -> Result<()> {
        if !self.ck.input.is_seekable() {
            return Err(Error::unsupported("raw PCM: input is not seekable"));
        }
        self.ck.seek(ts_us)
    }
}

pub struct RawPcmMuxer {
    out: Output,
    id: CodecId,
    started: bool,
}

pub fn create(out: Output, _opts: &Options, id: CodecId) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(RawPcmMuxer { out, id, started: false }))
}

impl Muxer for RawPcmMuxer {
    fn write_header(&mut self, streams: &[Stream], _metadata: &Metadata) -> Result<()> {
        let name = self.id.name().trim_start_matches("pcm_");
        let s = single_audio(streams, name)?;
        if s.params.codec_id != self.id {
            return Err(Error::arg(format!(
                "{name} muxer: stream codec is '{}', expected '{}'",
                s.params.codec_id, self.id
            )));
        }
        self.started = true;
        Ok(())
    }
    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        if !self.started {
            return Err(Error::invalid("muxer: write_header was not called"));
        }
        self.out.write(&packet.data)
    }
    fn write_trailer(&mut self) -> Result<()> {
        self.out.flush()
    }
}

/// `(format name, long name, codec, file extensions)`
pub(crate) const FORMATS: &[(&str, &str, CodecId, &[&str])] = &[
    ("u8", "PCM unsigned 8-bit", CodecId::PcmU8, &["ub"]),
    ("s8", "PCM signed 8-bit", CodecId::PcmS8, &["sb"]),
    ("s16le", "PCM signed 16-bit little-endian", CodecId::PcmS16le, &["sw"]),
    ("s16be", "PCM signed 16-bit big-endian", CodecId::PcmS16be, &[]),
    ("u16le", "PCM unsigned 16-bit little-endian", CodecId::PcmU16le, &["uw"]),
    ("u16be", "PCM unsigned 16-bit big-endian", CodecId::PcmU16be, &[]),
    ("s24le", "PCM signed 24-bit little-endian", CodecId::PcmS24le, &[]),
    ("s24be", "PCM signed 24-bit big-endian", CodecId::PcmS24be, &[]),
    ("u24le", "PCM unsigned 24-bit little-endian", CodecId::PcmU24le, &[]),
    ("u24be", "PCM unsigned 24-bit big-endian", CodecId::PcmU24be, &[]),
    ("u32le", "PCM unsigned 32-bit little-endian", CodecId::PcmU32le, &[]),
    ("u32be", "PCM unsigned 32-bit big-endian", CodecId::PcmU32be, &[]),
    ("s32le", "PCM signed 32-bit little-endian", CodecId::PcmS32le, &[]),
    ("s32be", "PCM signed 32-bit big-endian", CodecId::PcmS32be, &[]),
    ("f32le", "PCM 32-bit floating-point little-endian", CodecId::PcmF32le, &[]),
    ("f32be", "PCM 32-bit floating-point big-endian", CodecId::PcmF32be, &[]),
    ("f64le", "PCM 64-bit floating-point little-endian", CodecId::PcmF64le, &[]),
    ("f64be", "PCM 64-bit floating-point big-endian", CodecId::PcmF64be, &[]),
    ("alaw", "PCM A-law", CodecId::PcmAlaw, &["al"]),
    ("mulaw", "PCM mu-law", CodecId::PcmMulaw, &["ul"]),
];

macro_rules! raw_fns {
    ($( $module:ident => $id:ident; )*) => {
        $(
            pub(crate) mod $module {
                use super::*;
                pub fn open(input: Input, opts: &Options) -> Result<Box<dyn Demuxer>> {
                    super::open(input, opts, CodecId::$id)
                }
                pub fn create(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
                    super::create(out, opts, CodecId::$id)
                }
            }
        )*
        /// The demuxer / muxer entry points of the raw format for `id`.
        pub(crate) fn entry_points(id: CodecId) -> Option<(fffmpeg_core::registry::OpenDemuxerFn, fffmpeg_core::registry::CreateMuxerFn)> {
            match id {
                $( CodecId::$id => Some(($module::open, $module::create)), )*
                _ => None,
            }
        }
    };
}

raw_fns! {
    raw_u8 => PcmU8;
    raw_s8 => PcmS8;
    raw_s16le => PcmS16le;
    raw_s16be => PcmS16be;
    raw_u16le => PcmU16le;
    raw_u16be => PcmU16be;
    raw_u24le => PcmU24le;
    raw_u24be => PcmU24be;
    raw_u32le => PcmU32le;
    raw_u32be => PcmU32be;
    raw_s24le => PcmS24le;
    raw_s24be => PcmS24be;
    raw_s32le => PcmS32le;
    raw_s32be => PcmS32be;
    raw_f32le => PcmF32le;
    raw_f32be => PcmF32be;
    raw_f64le => PcmF64le;
    raw_f64be => PcmF64be;
    raw_alaw => PcmAlaw;
    raw_mulaw => PcmMulaw;
}
