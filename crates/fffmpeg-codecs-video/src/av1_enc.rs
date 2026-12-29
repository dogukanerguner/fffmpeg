//! AV1 encoder: rav1e behind the FFFmpeg [`Encoder`] trait (registered as `librav1e`).
//!
//! ## Options
//!
//! | option | meaning |
//! |---|---|
//! | `speed` / `preset` | 0 (slowest, best) … 10 (fastest). Default 6 |
//! | `qp` | rav1e quantizer 0–255 (constant quality). Default 100 |
//! | `crf` | ffmpeg-style 0–63, mapped to `qp = crf * 4` |
//! | `bit_rate` (`-b:v`) | target bits/s: switches to one-pass rate control (`qp`/`crf` then act as the maximum quantizer) |
//! | `qmin` / `qmax` | quantizer limits (0–255) in bitrate mode |
//! | `g` / `keyint` | maximum keyframe interval (default 240) |
//! | `keyint_min` | minimum keyframe interval (default 12, at most `g`) |
//! | `tiles` | total number of tiles; default: chosen from the picture size and thread count (`tiles=1` disables) |
//! | `tile-columns`, `tile-rows` | explicit tile grid (counts, like ffmpeg's librav1e) |
//! | `threads` | rayon worker threads (0 = all cores) |
//! | `low_latency` | no frame reordering / lookahead-light mode (default off) |
//! | `tune` | `psychovisual` (default) or `psnr` |
//! | `rdo_lookahead_frames`, `reservoir_frame_delay`, `switch_frame_interval`, `error_resilient`, `still_picture` | passed to rav1e |
//!
//! Frame reordering is internal to AV1 (hidden frames inside a temporal unit), so each
//! packet is one temporal unit in presentation order and `dts == pts`.
//!
//! With `global_header` the stream parameters go into an `av1C` record (extradata)
//! and temporal delimiters are stripped from the packets, which is the form MP4 and
//! Matroska store. Otherwise packets are complete temporal units starting with a
//! temporal delimiter (the form IVF and raw `.obu` files store).
use crate::obu;
use crate::util::{check_planes, frame_rate_of, opt, opt_num, thread_budget, time_base_of, Clock};
use fffmpeg_core::{
    CodecId, CodecParameters, ColorMatrix, ColorRange, Encoder, EncoderConfig, Error, Frame, Packet, PixelFormat,
    Result, VideoFrame,
};
use rav1e::color::{
    ChromaSamplePosition, ChromaSampling, ColorDescription, ColorPrimaries, MatrixCoefficients, PixelRange,
    TransferCharacteristics,
};
use rav1e::config::SpeedSettings;
use rav1e::data::{FrameType, Rational as RRational};
use rav1e::prelude::Tune;
use rav1e::{Config, Context, EncoderStatus, Pixel};
use std::collections::VecDeque;

pub const PIX_FMTS: &[PixelFormat] = &[
    PixelFormat::Yuv420p,
    PixelFormat::Yuv420p10le,
    PixelFormat::Yuv422p,
    PixelFormat::Yuv444p,
    PixelFormat::Yuv422p10le,
    PixelFormat::Yuv444p10le,
    PixelFormat::Yuv420p12le,
    PixelFormat::Yuv422p12le,
    PixelFormat::Yuv444p12le,
];

fn layout(fmt: PixelFormat) -> Option<(ChromaSampling, usize)> {
    Some(match fmt {
        PixelFormat::Yuv420p => (ChromaSampling::Cs420, 8),
        PixelFormat::Yuv422p => (ChromaSampling::Cs422, 8),
        PixelFormat::Yuv444p => (ChromaSampling::Cs444, 8),
        PixelFormat::Yuv420p10le => (ChromaSampling::Cs420, 10),
        PixelFormat::Yuv422p10le => (ChromaSampling::Cs422, 10),
        PixelFormat::Yuv444p10le => (ChromaSampling::Cs444, 10),
        PixelFormat::Yuv420p12le => (ChromaSampling::Cs420, 12),
        PixelFormat::Yuv422p12le => (ChromaSampling::Cs422, 12),
        PixelFormat::Yuv444p12le => (ChromaSampling::Cs444, 12),
        _ => return None,
    })
}

fn primaries(code: u8) -> ColorPrimaries {
    use ColorPrimaries::*;
    match code {
        1 => BT709,
        4 => BT470M,
        5 => BT470BG,
        6 => BT601,
        7 => SMPTE240,
        8 => GenericFilm,
        9 => BT2020,
        10 => XYZ,
        11 => SMPTE431,
        12 => SMPTE432,
        22 => EBU3213,
        _ => Unspecified,
    }
}

fn transfer(code: u8) -> TransferCharacteristics {
    use TransferCharacteristics::*;
    match code {
        1 => BT709,
        4 => BT470M,
        5 => BT470BG,
        6 => BT601,
        7 => SMPTE240,
        8 => Linear,
        9 => Log100,
        10 => Log100Sqrt10,
        11 => IEC61966,
        12 => BT1361,
        13 => SRGB,
        14 => BT2020_10Bit,
        15 => BT2020_12Bit,
        16 => SMPTE2084,
        17 => SMPTE428,
        18 => HLG,
        _ => Unspecified,
    }
}

fn matrix(m: ColorMatrix) -> MatrixCoefficients {
    match m {
        ColorMatrix::Bt709 => MatrixCoefficients::BT709,
        ColorMatrix::Bt601 => MatrixCoefficients::BT470BG,
        ColorMatrix::Smpte170m => MatrixCoefficients::BT601,
        ColorMatrix::Bt2020 => MatrixCoefficients::BT2020NCL,
        ColorMatrix::Unspecified => MatrixCoefficients::Unspecified,
    }
}

/// Default tile count: enough tiles for rav1e's tile threading to have work for the
/// thread budget, but never tiles smaller than about 640x360 (keeps the compression
/// cost of tile boundaries below ~1 %).
fn auto_tiles(width: usize, height: usize, threads: usize) -> usize {
    let by_area = (width * height) / (640 * 360);
    let t = by_area.min(threads).max(1);
    // rav1e rounds tile counts to powers of two per dimension.
    if t.is_power_of_two() {
        t
    } else {
        t.next_power_of_two() / 2
    }
}

struct Built {
    config: Config,
    bit_depth: usize,
}

fn build_config(cfg: &EncoderConfig, fmt: PixelFormat) -> Result<Built> {
    let o = &cfg.options;
    let (width, height) = (cfg.params.width, cfg.params.height);
    let (sampling, bit_depth) =
        layout(fmt).ok_or_else(|| Error::unsupported(format!("librav1e: pixel format {fmt} is not supported")))?;
    if !(16..=65535).contains(&width) || !(16..=65535).contains(&height) {
        return Err(Error::arg(format!("librav1e: picture size {width}x{height} is out of range (16..65535)")));
    }
    let speed = match opt_num::<i64>(o, &["speed"])? {
        Some(s) => s,
        None => match opt(o, &["preset"]) {
            None => 6,
            Some(p) => match p.to_ascii_lowercase().as_str() {
                // x264 style names for people who type them out of habit.
                "placebo" => 0,
                "veryslow" => 1,
                "slower" => 2,
                "slow" => 4,
                "medium" => 6,
                "fast" => 7,
                "faster" => 8,
                "veryfast" => 9,
                "superfast" | "ultrafast" => 10,
                n => n.parse::<i64>().map_err(|_| Error::arg(format!("librav1e: invalid preset '{p}' (0..10)")))?,
            },
        },
    };
    if !(0..=10).contains(&speed) {
        return Err(Error::arg(format!("librav1e: speed must be within 0..10 (got {speed})")));
    }
    let fps = frame_rate_of(cfg);
    let threads = thread_budget(cfg)?;

    let mut enc = rav1e::EncoderConfig::with_speed_preset(speed as u8);
    enc.speed_settings = SpeedSettings::from_preset(speed as u8);
    enc.width = width;
    enc.height = height;
    enc.bit_depth = bit_depth;
    enc.chroma_sampling = sampling;
    enc.chroma_sample_position = ChromaSamplePosition::Unknown;
    // rav1e's time base is "seconds per frame": it drives rate control.
    enc.time_base = RRational::new(fps.den as u64, fps.num as u64);
    let sar = cfg.params.sar;
    if sar.num > 0 && sar.den > 0 {
        enc.sample_aspect_ratio = RRational::new(sar.num as u64, sar.den as u64);
    }
    let color = cfg.params.color;
    enc.pixel_range = if color.range == ColorRange::Full { PixelRange::Full } else { PixelRange::Limited };
    if color.matrix != ColorMatrix::Unspecified || !matches!(color.primaries, 0 | 2) || !matches!(color.transfer, 0 | 2)
    {
        enc.color_description = Some(ColorDescription {
            color_primaries: primaries(color.primaries),
            transfer_characteristics: transfer(color.transfer),
            matrix_coefficients: matrix(color.matrix),
        });
    }

    // ---- quality / rate ----
    let qp = match opt_num::<f64>(o, &["qp"])? {
        Some(q) => {
            if !(0.0..=255.0).contains(&q) {
                return Err(Error::arg(format!("librav1e: qp must be within 0..255 (got {q})")));
            }
            Some(q.round() as usize)
        }
        None => match opt_num::<f64>(o, &["crf"])? {
            Some(c) => {
                if !(0.0..=63.0).contains(&c) {
                    return Err(Error::arg(format!("librav1e: crf must be within 0..63 (got {c})")));
                }
                Some(((c * 4.0).round() as usize).min(255))
            }
            None => None,
        },
    };
    if cfg.params.bit_rate > 0 {
        enc.bitrate = cfg.params.bit_rate.min(i32::MAX as u64) as i32;
        // In bitrate mode `quantizer` is the upper limit.
        enc.quantizer = match opt_num::<usize>(o, &["qmax"])? {
            Some(q) => q.min(255),
            None => qp.unwrap_or(255),
        };
        enc.min_quantizer = opt_num::<u16>(o, &["qmin"])?.unwrap_or(0).min(255) as u8;
    } else {
        enc.bitrate = 0;
        enc.quantizer = qp.unwrap_or(100);
    }

    // ---- GOP ----
    let g = opt_num::<u64>(o, &["g", "keyint"])?.unwrap_or(240).max(1);
    enc.max_key_frame_interval = g;
    enc.min_key_frame_interval = opt_num::<u64>(o, &["keyint_min", "min-keyint"])?.unwrap_or(12).clamp(1, g).min(g);
    if g == 1 {
        enc.min_key_frame_interval = 1;
    }
    enc.low_latency = o.get_bool("low_latency", false) || o.get_bool("low-latency", false);
    if let Some(n) = opt_num::<u64>(o, &["switch_frame_interval"])? {
        enc.switch_frame_interval = n;
    }
    if let Some(n) = opt_num::<i32>(o, &["reservoir_frame_delay"])? {
        enc.reservoir_frame_delay = Some(n.clamp(12, 131_072));
    }
    if let Some(n) = opt_num::<usize>(o, &["rdo_lookahead_frames", "rdo-lookahead-frames"])? {
        enc.speed_settings.rdo_lookahead_frames = n.clamp(1, 40);
    }
    enc.error_resilient = o.get_bool("error_resilient", false);
    enc.still_picture = o.get_bool("still_picture", false);
    enc.tune = match opt(o, &["tune"]).map(|s| s.to_ascii_lowercase()).as_deref() {
        None | Some("psychovisual") => Tune::Psychovisual,
        Some("psnr") => Tune::Psnr,
        Some(other) => return Err(Error::arg(format!("librav1e: unknown tune '{other}' (psychovisual, psnr)"))),
    };

    // ---- tiles ----
    let cols = opt_num::<usize>(o, &["tile-columns", "tile_columns", "tile-cols", "tile_cols"])?;
    let rows = opt_num::<usize>(o, &["tile-rows", "tile_rows"])?;
    let tiles = opt_num::<usize>(o, &["tiles"])?;
    if cols.is_some() || rows.is_some() {
        enc.tile_cols = cols.unwrap_or(1).max(1);
        enc.tile_rows = rows.unwrap_or(1).max(1);
        enc.tiles = 0;
    } else {
        let n = match tiles {
            Some(n) if n > 0 => n,
            _ => auto_tiles(width, height, threads),
        };
        enc.tile_cols = 0;
        enc.tile_rows = 0;
        enc.tiles = if n > 1 { n } else { 0 };
    }

    let config = Config::new().with_encoder_config(enc).with_threads(threads);
    config.validate().map_err(|e| Error::arg(format!("librav1e: {e}")))?;
    Ok(Built { config, bit_depth })
}

struct Stamp {
    pts: i64,
    duration: i64,
}

pub struct Rav1eEncoder<T: Pixel> {
    ctx: Context<T>,
    params: CodecParameters,
    format: PixelFormat,
    width: usize,
    height: usize,
    clock: Clock,
    /// Timestamps of the frames sent so far, indexed by `input_frameno - base`.
    stamps: VecDeque<Stamp>,
    base: u64,
    /// MP4 / Matroska packet form (no temporal delimiters).
    container_form: bool,
    out: VecDeque<Packet>,
    flushing: bool,
    done: bool,
}

/// Copy `frame` into a rav1e frame.
fn fill<T: Pixel>(dst: &mut rav1e::Frame<T>, frame: &VideoFrame) {
    let bytes = frame.format.bytes_per_sample();
    for (i, (plane, src)) in dst.planes.iter_mut().zip(frame.planes.iter()).enumerate() {
        let rows = frame.format.plane_height(i, frame.height);
        if src.data.len() >= src.stride * rows {
            plane.copy_from_raw_u8(&src.data, src.stride, bytes);
        } else {
            // The last row is shorter than the stride (allowed by `Plane`): rav1e copies
            // whole strides only, so give it a padded copy.
            let mut padded = src.data.to_vec();
            padded.resize(src.stride * rows, 0);
            plane.copy_from_raw_u8(&padded, src.stride, bytes);
        }
    }
}

/// Encode one black frame with exactly the real configuration to learn the sequence
/// header: rav1e only reveals it inside the first temporal unit, but containers need
/// the `av1C` record before any packet is written.
fn probe_sequence_header<T: Pixel>(config: &Config) -> Result<Vec<u8>> {
    let mut ctx: Context<T> = config.new_context().map_err(|e| Error::arg(format!("librav1e: {e}")))?;
    let frame = ctx.new_frame();
    ctx.send_frame(frame).map_err(|e| Error::invalid(format!("librav1e: {e}")))?;
    ctx.flush();
    loop {
        match ctx.receive_packet() {
            Ok(pkt) => {
                let seq = obu::find_sequence_header(&pkt.data)
                    .ok_or_else(|| Error::invalid("librav1e: first temporal unit has no sequence header"))?;
                return obu::build_av1c(&seq);
            }
            Err(EncoderStatus::Encoded) => continue,
            Err(e) => return Err(Error::invalid(format!("librav1e: cannot produce a sequence header: {e}"))),
        }
    }
}

fn make<T: Pixel>(cfg: &EncoderConfig, built: Built, fmt: PixelFormat) -> Result<Box<dyn Encoder>> {
    let fps = frame_rate_of(cfg);
    let time_base = time_base_of(cfg, fps);
    let ctx: Context<T> = built.config.new_context().map_err(|e| Error::arg(format!("librav1e: {e}")))?;
    let mut params = CodecParameters::video(CodecId::Av1, cfg.params.width, cfg.params.height, fmt);
    params.frame_rate = fps;
    params.sar = cfg.params.sar;
    params.color = cfg.params.color;
    params.bit_rate = cfg.params.bit_rate;
    params.profile = Some(match (fmt.desc().log2_cw, fmt.desc().log2_ch, built.bit_depth) {
        (_, _, 12) => 2,
        (1, 1, _) => 0,
        (0, 0, _) => 1,
        _ => 2,
    });
    if cfg.global_header {
        params.extradata = probe_sequence_header::<T>(&built.config)?;
    }
    Ok(Box::new(Rav1eEncoder::<T> {
        ctx,
        params,
        format: fmt,
        width: cfg.params.width,
        height: cfg.params.height,
        clock: Clock::new(time_base, fps),
        stamps: VecDeque::new(),
        base: 0,
        container_form: cfg.global_header,
        out: VecDeque::new(),
        flushing: false,
        done: false,
    }))
}

pub fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    let fmt = cfg.params.pix_fmt.unwrap_or(PixelFormat::Yuv420p);
    let built = build_config(cfg, fmt)?;
    if built.bit_depth == 8 {
        make::<u8>(cfg, built, fmt)
    } else {
        make::<u16>(cfg, built, fmt)
    }
}

impl<T: Pixel> Rav1eEncoder<T> {
    /// Pull every packet rav1e can produce right now.
    fn drain(&mut self) -> Result<()> {
        loop {
            match self.ctx.receive_packet() {
                Ok(pkt) => {
                    let idx = pkt.input_frameno.checked_sub(self.base).map(|i| i as usize);
                    let stamp = idx
                        .and_then(|i| self.stamps.get(i))
                        .ok_or_else(|| Error::invalid("librav1e: packet refers to a frame that was never sent"))?;
                    let (pts, duration) = (stamp.pts, stamp.duration);
                    // Packets arrive in presentation order: older stamps are finished.
                    if let Some(i) = idx {
                        self.stamps.drain(..=i);
                        self.base = pkt.input_frameno + 1;
                    }
                    let data = if self.container_form { obu::strip_temporal_delimiters(&pkt.data)? } else { pkt.data };
                    let mut p = Packet::new(0, data);
                    p.pts = Some(pts);
                    p.dts = Some(pts);
                    p.duration = duration;
                    p.time_base = self.clock.time_base;
                    p.key = pkt.frame_type == FrameType::KEY;
                    self.out.push_back(p);
                }
                Err(EncoderStatus::Encoded) => continue,
                Err(EncoderStatus::NeedMoreData) => return Ok(()),
                Err(EncoderStatus::LimitReached) => {
                    self.done = true;
                    return Ok(());
                }
                Err(e) => return Err(Error::invalid(format!("librav1e: encoding failed: {e}"))),
            }
        }
    }
}

impl<T: Pixel> Encoder for Rav1eEncoder<T> {
    fn params(&self) -> &CodecParameters {
        &self.params
    }

    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        let Frame::Video(v) = frame else {
            return Err(Error::arg("librav1e: expected a video frame"));
        };
        if self.flushing {
            return Err(Error::arg("librav1e: frame sent after flush"));
        }
        if v.format != self.format {
            return Err(Error::unsupported(format!(
                "librav1e: frame is {}, encoder was opened for {}",
                v.format, self.format
            )));
        }
        check_planes(v, self.width, self.height)?;
        let (pts, duration) = self.clock.stamp(v);
        let mut f = self.ctx.new_frame();
        fill(&mut f, v);
        self.ctx.send_frame(f).map_err(|e| Error::invalid(format!("librav1e: cannot queue frame: {e}")))?;
        self.stamps.push_back(Stamp { pts, duration });
        self.drain()
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        if let Some(p) = self.out.pop_front() {
            return Ok(p);
        }
        if self.flushing && !self.done {
            self.drain()?;
            if let Some(p) = self.out.pop_front() {
                return Ok(p);
            }
        }
        if self.flushing {
            Err(Error::Eof)
        } else {
            Err(Error::Again)
        }
    }

    fn flush(&mut self) -> Result<()> {
        if !self.flushing {
            self.flushing = true;
            self.ctx.flush();
        }
        Ok(())
    }
}
