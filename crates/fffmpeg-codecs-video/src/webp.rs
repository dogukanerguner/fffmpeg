//! WebP still images and animations through the pure-Rust `image-webp` crate.
//!
//! Decoder (`webp`): lossy (VP8), lossless (VP8L), alpha and animated files. Output is
//! `rgb24`, or `rgba` when the file has an alpha channel. An animated file yields one
//! (fully composited) frame per animation frame, timed from the packet's pts.
//!
//! Encoder (`webp`): one complete `.webp` file per frame from `rgba`, `rgb24`,
//! `gray8` or `ya8` input. Lossless by default; `lossless=0` or an explicit
//! `quality` / `q` (0–100) selects image-webp's lossy (VP8) encoder.
use crate::util::{check_planes, frame_rate_of, opt_num, time_base_of, Clock};
use fffmpeg_core::{
    rescale, CodecId, CodecParameters, ColorInfo, Decoder, Encoder, EncoderConfig, Error, Frame, Options, Packet,
    PictureType, PixelFormat, Plane, Rational, Result, VideoFrame,
};
use image_webp::{ColorType, EncoderParams, WebPDecoder, WebPEncoder};
use std::collections::VecDeque;
use std::io::Cursor;

pub const ENC_PIX_FMTS: &[PixelFormat] = &[PixelFormat::Rgba, PixelFormat::Rgb24, PixelFormat::Gray8, PixelFormat::Ya8];

/// Refuse to allocate more than this for one decoded picture (bytes).
const MEMORY_LIMIT: usize = 1 << 30;

pub struct WebpDecoder {
    out: VecDeque<VideoFrame>,
    eof: bool,
}

pub fn make_decoder(_params: &CodecParameters, _opts: &Options) -> Result<Box<dyn Decoder>> {
    Ok(Box::new(WebpDecoder { out: VecDeque::new(), eof: false }))
}

fn dec_err(e: image_webp::DecodingError) -> Error {
    Error::invalid(format!("webp: {e}"))
}

impl Decoder for WebpDecoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        if packet.data.is_empty() {
            return Ok(());
        }
        self.eof = false;
        let mut dec = WebPDecoder::new(Cursor::new(&packet.data[..])).map_err(dec_err)?;
        dec.set_memory_limit(MEMORY_LIMIT);
        let (w, h) = dec.dimensions();
        let (w, h) = (w as usize, h as usize);
        let format = if dec.has_alpha() { PixelFormat::Rgba } else { PixelFormat::Rgb24 };
        let size = dec
            .output_buffer_size()
            .filter(|&s| s <= MEMORY_LIMIT)
            .ok_or_else(|| Error::invalid("webp: picture too large"))?;
        if w == 0 || h == 0 || size != format.image_size(w, h) {
            return Err(Error::invalid("webp: inconsistent picture size"));
        }
        let time_base =
            if packet.time_base.num > 0 && packet.time_base.den > 0 { packet.time_base } else { Rational::MILLIS };
        let make = |data: Vec<u8>, pts: Option<i64>, duration: i64| {
            let mut f = VideoFrame::new(PixelFormat::Gray8, 0, 0);
            f.format = format;
            f.width = w;
            f.height = h;
            f.planes = vec![Plane { data: data.into(), stride: size / h }];
            f.pts = pts;
            f.duration = duration;
            f.time_base = time_base;
            f.key = true;
            f.pict_type = PictureType::I;
            f.color = ColorInfo::full_range();
            f
        };
        if dec.is_animated() {
            let frames = dec.num_frames();
            let mut elapsed_ms = 0i64;
            for _ in 0..frames {
                let mut buf = vec![0u8; size];
                let ms = dec.read_frame(&mut buf).map_err(dec_err)? as i64;
                let pts = packet.pts.map(|p| p + rescale(elapsed_ms, Rational::MILLIS, time_base));
                self.out.push_back(make(buf, pts, rescale(ms, Rational::MILLIS, time_base)));
                elapsed_ms += ms;
            }
        } else {
            let mut buf = vec![0u8; size];
            dec.read_image(&mut buf).map_err(dec_err)?;
            self.out.push_back(make(buf, packet.pts, packet.duration));
        }
        Ok(())
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        match self.out.pop_front() {
            Some(f) => Ok(Frame::Video(f)),
            None if self.eof => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }

    fn flush(&mut self) -> Result<()> {
        self.eof = true;
        Ok(())
    }

    fn reset(&mut self) {
        self.out.clear();
        self.eof = false;
    }
}

pub struct WebpEncoder {
    params: CodecParameters,
    format: PixelFormat,
    width: usize,
    height: usize,
    enc_params: EncoderParams,
    clock: Clock,
    out: VecDeque<Packet>,
    eof: bool,
}

pub fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    let (width, height) = (cfg.params.width, cfg.params.height);
    if width == 0 || height == 0 || width > 16383 || height > 16383 {
        return Err(Error::arg(format!("webp: picture size {width}x{height} is out of range (1..16383)")));
    }
    let format = cfg.params.pix_fmt.unwrap_or(PixelFormat::Rgba);
    if !ENC_PIX_FMTS.contains(&format) {
        return Err(Error::unsupported(format!(
            "webp: pixel format {format} is not supported (rgba, rgb24, gray8, ya8)"
        )));
    }
    let o = &cfg.options;
    let quality = match opt_num::<f64>(o, &["quality"])? {
        Some(q) => Some(q),
        None => opt_num::<f64>(o, &["q", "qscale"])?,
    };
    let lossless = o.get_bool("lossless", quality.is_none());
    let mut enc_params = EncoderParams::default();
    enc_params.use_lossy = !lossless;
    if let Some(q) = quality {
        if !(0.0..=100.0).contains(&q) {
            return Err(Error::arg(format!("webp: quality must be within 0..100 (got {q})")));
        }
        enc_params.lossy_quality = q.round() as u8;
    } else if !lossless {
        enc_params.lossy_quality = 75;
    }
    let fps = frame_rate_of(cfg);
    let time_base = time_base_of(cfg, fps);
    let mut params = CodecParameters::video(CodecId::WebP, width, height, format);
    params.frame_rate = cfg.params.frame_rate;
    params.sar = cfg.params.sar;
    params.color = ColorInfo::full_range();
    Ok(Box::new(WebpEncoder {
        params,
        format,
        width,
        height,
        enc_params,
        clock: Clock::new(time_base, fps),
        out: VecDeque::new(),
        eof: false,
    }))
}

impl Encoder for WebpEncoder {
    fn params(&self) -> &CodecParameters {
        &self.params
    }

    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        let Frame::Video(v) = frame else {
            return Err(Error::arg("webp: expected a video frame"));
        };
        if v.format != self.format {
            return Err(Error::unsupported(format!(
                "webp: frame is {}, encoder was opened for {}",
                v.format, self.format
            )));
        }
        check_planes(v, self.width, self.height)?;
        let color = match self.format {
            PixelFormat::Rgba => ColorType::Rgba8,
            PixelFormat::Rgb24 => ColorType::Rgb8,
            PixelFormat::Gray8 => ColorType::L8,
            _ => ColorType::La8,
        };
        let row = self.format.plane_row_bytes(0, self.width);
        let plane = &v.planes[0];
        let packed;
        let pixels: &[u8] = if plane.stride == row {
            &plane.data[..row * self.height]
        } else {
            packed = v.to_packed_bytes();
            &packed
        };
        let mut data = Vec::new();
        let mut enc = WebPEncoder::new(&mut data);
        enc.set_params(self.enc_params.clone());
        enc.encode(pixels, self.width as u32, self.height as u32, color)
            .map_err(|e| Error::invalid(format!("webp: encoding failed: {e}")))?;
        let (pts, duration) = self.clock.stamp(v);
        let mut pkt = Packet::new(0, data);
        pkt.pts = Some(pts);
        pkt.dts = Some(pts);
        pkt.duration = duration;
        pkt.time_base = self.clock.time_base;
        pkt.key = true;
        self.out.push_back(pkt);
        Ok(())
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        match self.out.pop_front() {
            Some(p) => Ok(p),
            None if self.eof => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }

    fn flush(&mut self) -> Result<()> {
        self.eof = true;
        Ok(())
    }
}
