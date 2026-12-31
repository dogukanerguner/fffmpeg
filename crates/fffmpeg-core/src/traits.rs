//! The plug-in interfaces: demuxers, muxers, decoders, encoders and filters.
use crate::codec_id::MediaType;
use crate::error::{Error, Result};
use crate::frame::Frame;
use crate::options::{Metadata, Options};
use crate::packet::{CodecParameters, Packet, Stream};
use crate::pixfmt::{ColorInfo, PixelFormat};
use crate::rational::Rational;

/// Splits a container into packets.
pub trait Demuxer: Send {
    /// The streams found in the container. Stable after construction.
    fn streams(&self) -> &[Stream];
    /// Container level tags.
    fn metadata(&self) -> &Metadata;
    /// Total duration in microseconds, when known.
    fn duration(&self) -> Option<i64> {
        self.streams()
            .iter()
            .filter_map(|s| s.duration.map(|d| crate::rational::rescale(d, s.time_base, Rational::MICROS)))
            .max()
    }
    /// Read the next packet. `Err(Error::Eof)` at the end.
    /// `packet.time_base` must be set to the stream's time base.
    fn read_packet(&mut self) -> Result<Packet>;
    /// All packets go to the raw video decoder and nowhere else: a demuxer of raw pictures
    /// may read every plane into a buffer of its own ([`Packet::rest`]).
    fn split_planes(&mut self) {}
    /// Seek so that the next packets are at or before `ts_us` (microseconds), on keyframes
    /// where possible.
    fn seek(&mut self, _ts_us: i64) -> Result<()> {
        Err(Error::unsupported("seeking is not supported by this demuxer"))
    }
    /// `-seek2any`: seek to the packet at `ts_us` itself, keyframe or not. Formats that make no
    /// difference seek as usual.
    fn seek_any(&mut self, ts_us: i64) -> Result<()> {
        self.seek(ts_us)
    }
    /// After a `seek` in a format that can be entered at any packet: the byte position of
    /// the packet at the target. `seek` itself goes back to the keyframe a decoder needs;
    /// a stream copy starts here, as ffmpeg's does. `None`: no difference.
    fn seek_landing(&self) -> Option<u64> {
        None
    }
    /// An input that plays several files in a row goes over to exact cuts and starts again:
    /// video packets then keep the clock of their file, all that decoding needs is there, and
    /// packets of other streams that belong to what is cut away are left out. Returns the
    /// entries; none for every other input, which stays as it is.
    fn parts(&mut self) -> Result<Vec<Part>> {
        Ok(Vec::new())
    }
    /// Of the packet read last, after [`Demuxer::parts`]: the entry it is from, and what was
    /// added to its times (microseconds, rounded to the packet's clock).
    fn part(&self) -> (usize, i64) {
        (0, 0)
    }
    /// Chapters, if the container has any.
    fn chapters(&self) -> &[Chapter] {
        &[]
    }
    /// Pictures that are cut into tiles, each of them a stream.
    fn tile_grids(&self) -> &[crate::TileGrid] {
        &[]
    }
    /// Tags of the programs of the container (MPEG-TS services: `service_name`,
    /// `service_provider`) as `(program number, tags)`. They are not container tags:
    /// like ffmpeg, a remux does not carry them into the output file's metadata.
    fn program_metadata(&self) -> &[(u32, Metadata)] {
        &[]
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Chapter {
    /// Start / end in microseconds.
    pub start_us: i64,
    pub end_us: i64,
    pub title: String,
}

/// One entry of an input that plays several files in a row, for a cut that is exact to the
/// picture ([`Demuxer::parts`]). Times are microseconds on the file's own time line.
#[derive(Clone, Debug)]
pub struct Part {
    pub name: String,
    /// The streams of the file.
    pub streams: Vec<Stream>,
    /// What is shown before this goes.
    pub from_us: Option<i64>,
    /// What is shown from here on goes.
    pub until_us: Option<i64>,
    /// How long the first keyframe is decoded before it is shown, where the file says it.
    pub delay_us: Option<i64>,
}

/// Writes packets into a container.
pub trait Muxer: Send {
    /// Declare the streams and write the header. Called exactly once, first.
    /// Muxers may pick their own packet time base per stream; they must rescale
    /// incoming packets themselves using `packet.time_base`.
    fn write_header(&mut self, streams: &[Stream], metadata: &Metadata) -> Result<()>;
    /// Write one packet. Packets arrive roughly interleaved by dts.
    fn write_packet(&mut self, packet: &Packet) -> Result<()>;
    /// Finish the file (indexes, sizes, ...). Called exactly once, last.
    fn write_trailer(&mut self) -> Result<()>;
    /// No packet is there for now: readers at the other end should get what is buffered.
    fn idle(&mut self) -> Result<()> {
        Ok(())
    }
    /// Optional chapters, set before `write_header`.
    fn set_chapters(&mut self, _chapters: &[Chapter]) {}
    /// For muxers that place the start of the file themselves (the caller does not shift
    /// negative timestamps for them): the timestamp of the first packet of every stream
    /// that has one queued, as (stream index, microseconds), announced once before the
    /// first packet is written.
    fn first_timestamps(&mut self, _firsts: &[(usize, i64)]) {}
    /// The clock a stream is stored with, once the header is written. The caller then
    /// converts the timestamps itself, which it can do better: it knows how long the
    /// packets are and evens out what a coarse source clock has rounded.
    fn time_base(&self, _stream: usize) -> Option<Rational> {
        None
    }
    /// For streams that say nothing about themselves (RTP): the session description (SDP) a
    /// receiver needs, once the header is written.
    fn description(&self) -> Option<String> {
        None
    }
}

/// Turns packets into frames.
///
/// Protocol: `send_packet`, then call `receive_frame` until it returns `Err(Error::Again)`.
/// At end of stream call `flush` once, then drain `receive_frame` until `Err(Error::Eof)`.
pub trait Decoder: Send {
    fn send_packet(&mut self, packet: &Packet) -> Result<()>;
    /// Same as [`Decoder::send_packet`] for callers that no longer need the packet; decoders
    /// that can reuse the payload buffer (raw video) override it to avoid a copy.
    fn send_packet_owned(&mut self, packet: Packet) -> Result<()> {
        self.send_packet(&packet)
    }
    /// Returned frames must carry `pts` and `time_base` (normally copied from the packet).
    fn receive_frame(&mut self) -> Result<Frame>;
    /// Signal end of stream.
    fn flush(&mut self) -> Result<()> {
        Ok(())
    }
    /// Whether whoever takes the frames still has some waiting. A decoder that works ahead on
    /// several threads can do with less of a lead then, and with less memory.
    fn supplied(&mut self, _supplied: bool) {}
    /// Drop all buffered state after a seek.
    fn reset(&mut self) {}
}

/// Configuration handed to an encoder factory.
#[derive(Clone, Debug)]
pub struct EncoderConfig {
    /// Desired output: dimensions, pixel format, frame rate, sample rate, channels,
    /// sample format and `bit_rate` (0 = encoder default).
    pub params: CodecParameters,
    /// Time base of the frames that will be sent (and of the packets to produce).
    pub time_base: Rational,
    /// Codec private options: `crf`, `preset`, `q` (quality scale), `g` (GOP size),
    /// `compression_level`, ...
    pub options: Options,
    /// The container wants codec headers in `extradata` instead of in-band.
    pub global_header: bool,
    /// Worker thread budget (0 = auto).
    pub threads: usize,
}

impl EncoderConfig {
    pub fn new(params: CodecParameters, time_base: Rational) -> EncoderConfig {
        EncoderConfig { params, time_base, options: Options::new(), global_header: false, threads: 0 }
    }
}

/// Turns frames into packets.
///
/// Protocol mirrors [`Decoder`]: `send_frame`, drain `receive_packet` until `Again`;
/// at the end `flush`, then drain until `Eof`.
///
/// Audio encoders accept frames of *any* length and do their own buffering into
/// codec frames.
pub trait Encoder: Send {
    /// The parameters of the produced stream (including `extradata`). Valid right after
    /// construction.
    fn params(&self) -> &CodecParameters;
    fn send_frame(&mut self, frame: &Frame) -> Result<()>;
    /// Same as [`Encoder::send_frame`] for callers that no longer need the frame; encoders
    /// that can reuse its buffers (raw video) override it to avoid a copy.
    fn send_frame_owned(&mut self, frame: Frame) -> Result<()> {
        self.send_frame(&frame)?;
        crate::planepool::give(frame);
        Ok(())
    }
    /// Returned packets must have `pts`, `dts`, `duration`, `key` and `time_base` set.
    /// `stream_index` is assigned by the caller.
    fn receive_packet(&mut self) -> Result<Packet>;
    fn flush(&mut self) -> Result<()> {
        Ok(())
    }
}

/// Format of the data travelling over one filter link.
#[derive(Clone, Debug, PartialEq)]
pub struct LinkInfo {
    pub media: MediaType,
    pub time_base: Rational,
    // video
    pub width: usize,
    pub height: usize,
    pub pix_fmt: PixelFormat,
    /// 0/1 when unknown / variable.
    pub frame_rate: Rational,
    pub sar: Rational,
    pub color: ColorInfo,
    // audio (sample format on links is always F32)
    pub sample_rate: u32,
    pub channels: u16,
}

impl LinkInfo {
    pub fn video(
        width: usize,
        height: usize,
        pix_fmt: PixelFormat,
        frame_rate: Rational,
        time_base: Rational,
    ) -> LinkInfo {
        LinkInfo {
            media: MediaType::Video,
            time_base,
            width,
            height,
            pix_fmt,
            frame_rate,
            sar: Rational::new(1, 1),
            color: ColorInfo::UNSPECIFIED,
            sample_rate: 0,
            channels: 0,
        }
    }
    pub fn audio(sample_rate: u32, channels: u16) -> LinkInfo {
        LinkInfo {
            media: MediaType::Audio,
            time_base: Rational::new(1, sample_rate.max(1) as i64),
            width: 0,
            height: 0,
            pix_fmt: PixelFormat::Yuv420p,
            frame_rate: Rational::ZERO,
            sar: Rational::new(1, 1),
            color: ColorInfo::UNSPECIFIED,
            sample_rate,
            channels,
        }
    }
}

/// Frames emitted by a filter: `(output pad, frame)`.
pub type FilterOutput = Vec<(usize, Frame)>;

/// See [`Filter::audio_format_pref`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AudioFormatPref {
    /// Packed floating point (`amix`).
    Float,
    /// The (packed) format of the input (`amerge`, `concat`, `acrossfade`).
    Input,
    /// The planar variant of the input's format (`join`).
    InputPlanar,
}

/// A node of a filter graph.
///
/// Life cycle: construct (from options) → [`Filter::configure`] once → `push` / `pull`
/// → `input_eof` per pad → `flush`.
///
/// Conventions:
/// * Audio frames on links are always `SampleFormat::F32` (planar storage); the graph
///   converts at its edges.
/// * Video frames arrive in one of [`Filter::accepted_pix_fmts`] (the graph inserts a
///   conversion otherwise).
/// * Each frame carries its own `pts` / `time_base`; filters should preserve them
///   unless changing timing is their job.
pub trait Filter: Send {
    /// Media type of every input pad. Empty for sources.
    fn inputs(&self) -> Vec<MediaType>;
    /// Media type of every output pad. Empty for sinks.
    fn outputs(&self) -> Vec<MediaType>;
    /// Pixel formats accepted on video input `pad`. `None` = anything.
    fn accepted_pix_fmts(&self, _pad: usize) -> Option<Vec<PixelFormat>> {
        None
    }
    /// Audio frames reach a filter as planar `f32` unless it says here that it takes
    /// them in whatever sample format they are in (a resampler works in the format of
    /// its input, as ffmpeg's does).
    fn takes_any_sample_format(&self) -> bool {
        false
    }
    /// Nobody takes the filter's output any more (`-frames:v` was reached): the input it
    /// holds back is to be dropped at the end, not worked off.
    fn abandon(&mut self) {}
    /// Told before `configure` to the audio filter that feeds a graph output: the
    /// sample format its frames will be converted to (by an encoder). A converter
    /// uses it the way libswresample uses its output format; most filters ignore it.
    fn set_output_sample_format(&mut self, _fmt: crate::sample::SampleFormat) {}
    /// The pixel formats a video source can draw in, the preferred one first. The graph
    /// picks the first that the filters behind it take (`negotiate_output_pix_fmt` tells
    /// the source which), so `color=red,format=rgba` never goes through YUV.
    fn source_pix_fmts(&self) -> Option<Vec<PixelFormat>> {
        None
    }
    /// Asked before `configure` of a video filter with one input whose frames would be
    /// converted from `input` to `want` further down the chain: can the filter deliver
    /// `want` itself? A scaler answers yes (ffmpeg's `scale` scales and converts in one
    /// pass, which gives the chroma planes their final size directly) and then reports
    /// `want` as its output format; everything else leaves the conversion to the graph.
    fn negotiate_output_pix_fmt(&mut self, _input: PixelFormat, _want: PixelFormat) -> bool {
        false
    }
    /// Asked together with [`Filter::negotiate_output_pix_fmt`] when the frames are wanted
    /// in full range (`-pix_fmt yuvj420p`); a filter that can convert does it in the same
    /// pass, the others leave it to the graph.
    fn negotiate_full_range(&mut self) {}
    /// Given the format of each input, set up and return the format of each output.
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>>;
    /// Consume one frame on input `pad`; append any produced frames to `out`.
    fn push(&mut self, pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()>;
    /// Input `pad` will receive no more frames.
    fn input_eof(&mut self, _pad: usize, _out: &mut FilterOutput) -> Result<()> {
        Ok(())
    }
    /// All inputs are finished: emit whatever is still buffered.
    fn flush(&mut self, _out: &mut FilterOutput) -> Result<()> {
        Ok(())
    }
    /// Source filters (no inputs): produce the next frame(s). `Err(Error::Eof)` when finished.
    fn pull(&mut self, _out: &mut FilterOutput) -> Result<()> {
        Err(Error::Eof)
    }
    /// The filter will never produce more output (e.g. `trim` past its end); upstream
    /// may stop early.
    fn is_done(&self) -> bool {
        false
    }
    /// Runtime command (`volume`, ...). Optional.
    /// Timeline editing (`enable=`): the graph tells the filter before every frame
    /// whether it is enabled. A filter that handles the disabled state itself (one
    /// with several inputs, such as `overlay`) returns true; for the others the
    /// graph passes the frames of a disabled filter through untouched.
    fn set_enabled(&mut self, _enabled: bool) -> bool {
        false
    }
    /// The sample rate and channel count that this filter works with and no other (a
    /// stereo effect, coefficients made for 44100 Hz): the graph puts an `aresample` in
    /// front of every audio input that differs.
    fn fixed_audio_input(&self) -> (Option<u32>, Option<u16>) {
        (None, None)
    }
    /// For a filter with several audio inputs: the input pad whose sample rate (and,
    /// when the flag is true, channel count) input `pad` must share, like ffmpeg's
    /// format negotiation; the graph inserts `aresample` where they differ. `None`
    /// for a pad that is free. By default every audio input follows the first one.
    fn audio_input_ref(&self, pad: usize) -> Option<(usize, bool)> {
        let first = self.inputs().iter().position(|m| *m == MediaType::Audio)?;
        (pad != first).then_some((first, true))
    }
    /// The sample format ffmpeg negotiates on this filter's audio inputs; decides
    /// what an inserted `aresample` converts to. Filters that take the frames as they
    /// are keep the input's format by default, the others want floating point.
    fn audio_format_pref(&self) -> AudioFormatPref {
        if self.takes_any_sample_format() {
            AudioFormatPref::Input
        } else {
            AudioFormatPref::Float
        }
    }
    /// True when what the filter does depends on where ffmpeg's audio frames begin
    /// and end (per-frame metadata, per-frame log lines, statistics that are reset
    /// every frame): the graph then takes a frame that carries several of ffmpeg's
    /// (see [`crate::AudioFrame::blocks`]) apart before it pushes it.
    fn wants_source_frames(&self) -> bool {
        false
    }
    /// True when the filter keeps producing frames after its inputs have ended and
    /// must then be drained with [`Filter::pull`] until that returns `Eof` (an
    /// endless `apad`, `loop=-1` ...), instead of a single `flush`.
    fn has_tail(&self) -> bool {
        false
    }
    /// For a source: true when it ends by itself (a `movie`, a generator with a
    /// duration). Such a source is played to its end even after the inputs of the
    /// graph are over; an endless one is stopped there.
    fn is_finite_source(&self) -> bool {
        false
    }
    fn command(&mut self, _name: &str, _arg: &str) -> Result<()> {
        Err(Error::unsupported("filter does not accept commands"))
    }
}
