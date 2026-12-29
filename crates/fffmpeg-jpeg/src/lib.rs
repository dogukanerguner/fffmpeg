//! # fffmpeg-jpeg
//!
//! A native JPEG / Motion-JPEG codec written from ITU T.81 and JFIF.
//!
//! * **Decoder** (`mjpeg`): baseline, extended sequential and progressive DCT (8-bit),
//!   restart intervals, 1 / 3 / 4 components, any sampling factors, Adobe RGB / CMYK /
//!   YCCK, MJPEG without Huffman tables. Produces full range planar YUV (`ColorRange::Full`)
//!   without chroma upsampling.
//! * **Encoder** (`mjpeg`): baseline with optional per-picture optimal Huffman tables,
//!   row-parallel inside a picture and frame-parallel across pictures.
//! * **Formats**: `mjpeg` (raw concatenated pictures, demuxer + muxer) and `mpjpeg`
//!   (multipart muxer).
//!
//! ```no_run
//! let bytes = std::fs::read("in.jpg").unwrap();
//! let frame = fffmpeg_jpeg::decode(&bytes).unwrap();
//! let again = fffmpeg_jpeg::encode(&frame, 90).unwrap();
//! ```
use std::collections::VecDeque;
use std::sync::mpsc;
use std::sync::Arc;

use fffmpeg_core::{
    CodecDesc, CodecId, CodecParameters, ColorInfo, ColorMatrix, ColorRange, Decoder, Encoder, EncoderConfig, Error,
    FormatDesc, Frame, Options, Packet, PixelFormat, Rational, Registry, Result, VideoFrame,
};

#[doc(hidden)]
pub mod dct;
mod decoder;
mod encoder;
mod formats;
mod huff;
#[doc(hidden)]
pub mod kernel;
mod rate;
mod tables;

pub use decoder::{probe_info, ImageInfo};
pub use encoder::{EncodeOptions, Quantizer};

/// Decode one JPEG picture. Large pictures use the rayon thread pool.
pub fn decode(data: &[u8]) -> Result<VideoFrame> {
    decoder::decode_image(data, &decoder::Tables::standard(), true)
}

/// Encode a picture as baseline JFIF with libjpeg style `quality` (1..=100) and
/// optimised Huffman tables. Any pixel format is accepted (converted when necessary).
pub fn encode(frame: &VideoFrame, quality: u8) -> Result<Vec<u8>> {
    encode_with(frame, &EncodeOptions::from_quality(quality as f32))
}

/// Encode a picture with explicit options.
pub fn encode_with(frame: &VideoFrame, options: &EncodeOptions) -> Result<Vec<u8>> {
    let settings = encoder::EncSettings::new(options.clone());
    let frame = encoder::prepare_frame(frame)?;
    encoder::encode_frame(&frame, &settings, true)
}

// ---------------------------------------------------------------------------------------
// Thread budget handling

#[derive(Clone)]
enum Par {
    Serial,
    Global,
    Pool(Arc<rayon::ThreadPool>),
}

impl Par {
    fn new(threads: usize) -> Par {
        match threads {
            1 => Par::Serial,
            0 => Par::Global,
            n => match rayon::ThreadPoolBuilder::new().num_threads(n).build() {
                Ok(p) => Par::Pool(Arc::new(p)),
                Err(_) => Par::Global,
            },
        }
    }
    fn threads(&self) -> usize {
        match self {
            Par::Serial => 1,
            Par::Global => rayon::current_num_threads(),
            Par::Pool(p) => p.current_num_threads(),
        }
    }
    /// Run `f(parallel)` inside the pool.
    fn run<R: Send>(&self, f: impl FnOnce(bool) -> R + Send) -> R {
        match self {
            Par::Serial => f(false),
            Par::Global => f(true),
            Par::Pool(p) => p.install(|| f(true)),
        }
    }
    fn spawn(&self, f: impl FnOnce() + Send + 'static) {
        match self {
            Par::Serial => f(),
            Par::Global => rayon::spawn(f),
            Par::Pool(p) => p.spawn(f),
        }
    }
    /// Is there more than one thread to run background jobs on?
    fn can_queue(&self) -> bool {
        !matches!(self, Par::Serial) && self.threads() > 1
    }
}

/// A unit of work that is finished or still running on the pool.
enum Job<T> {
    Ready(Result<T>),
    Waiting(mpsc::Receiver<Result<T>>),
}

impl<T> Job<T> {
    fn poll(&mut self) -> bool {
        if let Job::Waiting(rx) = self {
            match rx.try_recv() {
                Ok(r) => *self = Job::Ready(r),
                Err(mpsc::TryRecvError::Empty) => return false,
                Err(mpsc::TryRecvError::Disconnected) => {
                    *self = Job::Ready(Err(Error::invalid("mjpeg: worker failed")))
                }
            }
        }
        true
    }
    fn wait(self) -> Result<T> {
        match self {
            Job::Ready(r) => r,
            Job::Waiting(rx) => rx.recv().unwrap_or_else(|_| Err(Error::invalid("mjpeg: worker failed"))),
        }
    }
}

struct Stamp {
    pts: Option<i64>,
    duration: i64,
    time_base: Rational,
}

fn parse_thread_type(opts: &Options, default_frame: bool) -> Result<bool> {
    match opts.get("thread_type") {
        None => Ok(default_frame),
        Some("frame") => Ok(true),
        Some("slice") => Ok(false),
        Some(o) => Err(Error::arg(format!("mjpeg: unknown thread_type '{o}' (frame, slice)"))),
    }
}

// ---------------------------------------------------------------------------------------
// Decoder

/// The `mjpeg` decoder.
///
/// Options: `threads` (0 = auto) and `thread_type`: `slice` (default; no delay, large
/// pictures are decoded with several threads) or `frame` (pictures are decoded
/// concurrently; output is delayed by up to `threads - 1` packets and must be drained
/// with `flush`).
pub struct MjpegDecoder {
    tables: Arc<decoder::Tables>,
    par: Par,
    frame_threads: bool,
    depth: usize,
    queue: VecDeque<(Job<VideoFrame>, Stamp)>,
    flushed: bool,
}

fn make_decoder(params: &CodecParameters, opts: &Options) -> Result<Box<dyn Decoder>> {
    let mut tables = decoder::Tables::standard();
    if !params.extradata.is_empty() {
        tables.absorb_extradata(&params.extradata);
    }
    let par = Par::new(opts.get_parsed::<usize>("threads")?.unwrap_or(0));
    let frame_threads = parse_thread_type(opts, false)? && par.can_queue();
    let depth = par.threads().max(1);
    Ok(Box::new(MjpegDecoder {
        tables: Arc::new(tables),
        par,
        frame_threads,
        depth,
        queue: VecDeque::new(),
        flushed: false,
    }))
}

impl Decoder for MjpegDecoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        if packet.data.is_empty() {
            return Ok(());
        }
        let stamp = Stamp { pts: packet.pts.or(packet.dts), duration: packet.duration, time_base: packet.time_base };
        // Waiting for a background job from inside a pool thread could starve the pool.
        if self.frame_threads && rayon::current_thread_index().is_none() {
            let (tx, rx) = mpsc::channel();
            let data = packet.data.clone();
            let tables = self.tables.clone();
            self.par.spawn(move || {
                let _ = tx.send(decoder::decode_image(&data, &tables, true));
            });
            self.queue.push_back((Job::Waiting(rx), stamp));
        } else {
            let tables = &self.tables;
            let frame = self.par.run(|parallel| decoder::decode_image(&packet.data, tables, parallel))?;
            self.queue.push_back((Job::Ready(Ok(frame)), stamp));
        }
        Ok(())
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        let full = self.queue.len() >= self.depth;
        let ready = match self.queue.front_mut() {
            None => return Err(if self.flushed { Error::Eof } else { Error::Again }),
            Some((job, _)) => self.flushed || full || job.poll(),
        };
        if !ready {
            return Err(Error::Again);
        }
        let (job, stamp) = self.queue.pop_front().ok_or(Error::Again)?;
        let mut frame = job.wait()?;
        frame.pts = stamp.pts;
        frame.duration = stamp.duration;
        frame.time_base = stamp.time_base;
        Ok(Frame::Video(frame))
    }

    fn flush(&mut self) -> Result<()> {
        self.flushed = true;
        Ok(())
    }

    fn reset(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }
}

// ---------------------------------------------------------------------------------------
// Encoder

/// The `mjpeg` encoder.
///
/// Options: `q` (ffmpeg `-q:v`, 1..31), `quality` (libjpeg scale, 1..100); without either the
/// quantiser follows ffmpeg's rate control (200 kbit/s or `b`, within `qmin` and `qmax`), and
/// pictures are coded one after the other, each in parallel rows. Further
/// `huffman` (`optimal` | `default`), `restart_rows` (restart marker every N MCU rows,
/// default 0 = none), `thread_type` (`frame` (default): pictures are encoded concurrently
/// with a delay of up to `threads - 1` frames; `slice`: no delay).
pub struct MjpegEncoder {
    params: CodecParameters,
    settings: Arc<encoder::EncSettings>,
    /// Chooses the quantiser when none was asked for.
    rate: Option<rate::RateControl>,
    /// The settings for every quantiser the rate control has chosen so far.
    by_q: Vec<Option<encoder::EncSettings>>,
    time_base: Rational,
    par: Par,
    frame_threads: bool,
    depth: usize,
    queue: VecDeque<(Job<Vec<u8>>, Stamp)>,
    flushed: bool,
    next_pts: i64,
    frame_pool: Arc<std::sync::Mutex<Vec<VideoFrame>>>,
}

fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    let options = EncodeOptions::from_options(&cfg.options)?;
    let mut params = cfg.params.clone();
    params.codec_id = CodecId::Mjpeg;
    params.media_type = fffmpeg_core::MediaType::Video;
    params.extradata.clear();
    if params.width > 65535 || params.height > 65535 {
        return Err(Error::arg("mjpeg: pictures larger than 65535x65535 cannot be stored"));
    }
    let fmt = params.pix_fmt.unwrap_or(PixelFormat::Yuv420p);
    let fmt = if PIX_FMTS.contains(&fmt) || matches!(fmt, PixelFormat::Yuv440p | PixelFormat::Yuv411p) {
        fmt
    } else {
        PixelFormat::Yuv420p
    };
    params.pix_fmt = Some(fmt);
    params.color = ColorInfo {
        range: ColorRange::Full,
        matrix: if fmt == PixelFormat::Gray8 { params.color.matrix } else { ColorMatrix::Bt601 },
        ..params.color
    };
    let rate = if EncodeOptions::is_fixed(&cfg.options) {
        None
    } else {
        let bit_rate = match cfg.params.bit_rate {
            0 => cfg.options.get_parsed::<f64>("b")?.unwrap_or(0.0).max(0.0) as u64,
            b => b,
        };
        Some(rate::RateControl::new(bit_rate, params.frame_rate, &cfg.options)?)
    };
    let par = Par::new(cfg.threads);
    let frame_threads = parse_thread_type(&cfg.options, true)? && par.can_queue() && rate.is_none();
    let depth = if rate.is_some() { 1 } else { par.threads().max(1) };
    let time_base = if cfg.time_base.num > 0 && cfg.time_base.den > 0 { cfg.time_base } else { Rational::new(1, 25) };
    Ok(Box::new(MjpegEncoder {
        params,
        settings: Arc::new(encoder::EncSettings::new(options)),
        rate,
        by_q: Vec::new(),
        time_base,
        par,
        frame_threads,
        depth,
        queue: VecDeque::new(),
        flushed: false,
        next_pts: 0,
        frame_pool: Arc::new(std::sync::Mutex::new(Vec::new())),
    }))
}

impl Encoder for MjpegEncoder {
    fn params(&self) -> &CodecParameters {
        &self.params
    }

    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        let vf = match frame {
            Frame::Video(v) => v,
            Frame::Audio(_) => return Err(Error::arg("mjpeg: expected a video frame")),
        };
        if self.params.width == 0 || self.params.height == 0 {
            self.params.width = vf.width;
            self.params.height = vf.height;
        }
        let tb = self.time_base;
        let pts = match vf.pts {
            Some(p) => fffmpeg_core::rescale(p, vf.time_base, tb),
            None => self.next_pts,
        };
        let mut duration = if vf.duration > 0 { fffmpeg_core::rescale(vf.duration, vf.time_base, tb) } else { 0 };
        if duration <= 0 && self.params.frame_rate.num > 0 && self.params.frame_rate.den > 0 {
            duration = fffmpeg_core::rescale(1, self.params.frame_rate.inv(), tb);
        }
        self.next_pts = pts + duration.max(1);
        let stamp = Stamp { pts: Some(pts), duration: duration.max(0), time_base: tb };
        if self.frame_threads && rayon::current_thread_index().is_none() {
            let (tx, rx) = mpsc::channel();
            // The job needs its own copy of the picture; recycle the copies.
            let owned = match encoder::prepare_frame(vf)? {
                std::borrow::Cow::Owned(f) => f,
                std::borrow::Cow::Borrowed(f) => {
                    let mut copy = self
                        .frame_pool
                        .lock()
                        .ok()
                        .and_then(|mut p| p.pop())
                        .unwrap_or_else(|| VideoFrame::new(PixelFormat::Gray8, 0, 0));
                    encoder::copy_frame_into(&mut copy, f);
                    copy
                }
            };
            let settings = self.settings.clone();
            let pool = self.frame_pool.clone();
            self.par.spawn(move || {
                // One picture per worker: nested row parallelism would let a worker that waits
                // for its rows pick up a newer picture and delay the oldest one.
                let _ = tx.send(encoder::encode_frame(&owned, &settings, false));
                if let Ok(mut p) = pool.lock() {
                    if p.len() < 64 {
                        p.push(owned);
                    }
                }
            });
            self.queue.push_back((Job::Waiting(rx), stamp));
        } else {
            let prepared = encoder::prepare_frame(vf)?;
            let mut settings: &encoder::EncSettings = &self.settings;
            let mut chosen = 0;
            if let Some(rate) = &mut self.rate {
                chosen = rate.quantiser(rate::luma_variance(&prepared));
                let slot = usize::from(chosen);
                if self.by_q.len() <= slot {
                    self.by_q.resize_with(slot + 1, || None);
                }
                settings = self.by_q[slot].get_or_insert_with(|| {
                    let quantizer = Quantizer::Qscale(f32::from(chosen));
                    encoder::EncSettings::new(EncodeOptions { quantizer, ..self.settings.opts.clone() })
                });
            }
            let data = self.par.run(|parallel| encoder::encode_frame(&prepared, settings, parallel))?;
            if let Some(rate) = &mut self.rate {
                rate.coded(chosen, data.len());
            }
            self.queue.push_back((Job::Ready(Ok(data)), stamp));
        }
        Ok(())
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        let depth = self.depth;
        let len = self.queue.len();
        let ready = match self.queue.front_mut() {
            None => return Err(if self.flushed { Error::Eof } else { Error::Again }),
            Some((job, _)) => self.flushed || len >= depth || job.poll(),
        };
        if !ready {
            return Err(Error::Again);
        }
        let (job, stamp) = self.queue.pop_front().ok_or(Error::Again)?;
        let mut pkt = Packet::new(0, job.wait()?);
        pkt.pts = stamp.pts;
        pkt.dts = stamp.pts;
        pkt.duration = stamp.duration;
        pkt.time_base = stamp.time_base;
        pkt.key = true;
        Ok(pkt)
    }

    fn flush(&mut self) -> Result<()> {
        self.flushed = true;
        Ok(())
    }
}

const PIX_FMTS: &[PixelFormat] =
    &[PixelFormat::Yuv420p, PixelFormat::Yuv422p, PixelFormat::Yuv444p, PixelFormat::Gray8];

/// Register the `mjpeg` codec and the `mjpeg` / `mpjpeg` formats.
pub fn register(reg: &mut Registry) {
    reg.add_codec(CodecDesc {
        decoder: Some(make_decoder),
        encoder: Some(make_encoder),
        pix_fmts: PIX_FMTS,
        ..CodecDesc::new(CodecId::Mjpeg, "mjpeg", "Motion JPEG")
    });
    reg.add_format(FormatDesc {
        extensions: &["mjpg", "mjpeg"],
        probe: Some(formats::probe_mjpeg),
        demuxer: Some(formats::open_mjpeg),
        muxer: Some(formats::create_mjpeg),
        default_video: CodecId::Mjpeg,
        codecs: &[CodecId::Mjpeg],
        ..FormatDesc::new("mjpeg", "raw MJPEG video")
    });
    reg.add_format(FormatDesc {
        muxer: Some(formats::create_mpjpeg),
        default_video: CodecId::Mjpeg,
        codecs: &[CodecId::Mjpeg],
        ..FormatDesc::new("mpjpeg", "MIME multipart JPEG")
    });
}
