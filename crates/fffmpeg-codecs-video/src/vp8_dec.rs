//! VP8 decoder: the pure-Rust `vp8-decoder` crate (RFC 6386) behind the FFFmpeg
//! [`Decoder`] trait.
//!
//! One packet is one VP8 frame, as stored in WebM / IVF. Output is `yuv420p` at the
//! coded size. Hidden frames (alt-ref updates) produce no picture, exactly like in
//! ffmpeg. Frames that arrive before the first keyframe (after a seek) are dropped.
//!
//! Option: `max_pixels` (frame size limit).
use crate::util::{copy_rows, opt_num};
use fffmpeg_core::{
    CodecParameters, ColorInfo, Decoder, Error, Frame, Options, Packet, PictureType, PixelFormat, Rational, Result,
    VideoFrame,
};
use std::collections::VecDeque;
use vp8_decoder::{DecodeError, Decoder as Vp8, Picture};

/// Largest picture accepted by default: VP8's own limit is 16383x16383.
const DEFAULT_MAX_PIXELS: u64 = 1 << 28;

pub struct Vp8Decoder {
    dec: Vp8,
    max_pixels: u64,
    color: ColorInfo,
    sar: Rational,
    out: VecDeque<VideoFrame>,
    eof: bool,
}

pub fn make_decoder(params: &CodecParameters, opts: &Options) -> Result<Box<dyn Decoder>> {
    let max_pixels = opt_num::<u64>(opts, &["max_pixels"])?.unwrap_or(DEFAULT_MAX_PIXELS).max(1);
    let mut dec = Vp8::new();
    dec.set_max_pixels(max_pixels);
    Ok(Box::new(Vp8Decoder { dec, max_pixels, color: params.color, sar: params.sar, out: VecDeque::new(), eof: false }))
}

fn convert(pic: &Picture<'_>) -> Result<VideoFrame> {
    let (w, h) = (pic.width as usize, pic.height as usize);
    if w == 0 || h == 0 {
        return Err(Error::invalid("vp8: empty picture"));
    }
    let mut f = VideoFrame::new(PixelFormat::Yuv420p, w, h);
    for (i, (src, stride)) in
        [(pic.y, pic.y_stride), (pic.u, pic.uv_stride), (pic.v, pic.uv_stride)].into_iter().enumerate()
    {
        let rows = PixelFormat::Yuv420p.plane_height(i, h);
        let row_bytes = PixelFormat::Yuv420p.plane_row_bytes(i, w);
        copy_rows(&mut f.planes[i], src, stride, rows, row_bytes)?;
    }
    Ok(f)
}

impl Decoder for Vp8Decoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        if packet.data.is_empty() {
            return Ok(());
        }
        self.eof = false;
        let key = vp8_decoder::frame_info(&packet.data).map(|i| i.keyframe).unwrap_or(false);
        let frame = match self.dec.decode(&packet.data) {
            Ok(Some(pic)) => convert(&pic)?,
            // A hidden frame: references were updated, nothing is shown.
            Ok(None) => return Ok(()),
            // Decoding has not reached a keyframe yet (start of stream / after a seek).
            Err(DecodeError::NeedKeyframe) => return Ok(()),
            Err(DecodeError::Unsupported(what)) => return Err(Error::unsupported(format!("vp8: {what}"))),
            Err(e) => return Err(Error::invalid(format!("vp8: {e}"))),
        };
        let mut frame = frame;
        frame.pts = packet.pts.or(packet.dts);
        frame.duration = packet.duration;
        if packet.time_base.num != 0 && packet.time_base.den != 0 {
            frame.time_base = packet.time_base;
        }
        frame.key = key;
        frame.pict_type = if key { PictureType::I } else { PictureType::P };
        frame.color = self.color;
        frame.sar = self.sar;
        self.out.push_back(frame);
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
        self.dec = Vp8::new();
        self.dec.set_max_pixels(self.max_pixels);
        self.out.clear();
        self.eof = false;
    }
}
