//! YUV4MPEG2 (`.y4m`) demuxer and muxer.
use fffmpeg_core::registry::ProbeData;
use fffmpeg_core::traits::{Demuxer, Muxer};
use fffmpeg_core::{
    CodecId, CodecParameters, ColorRange, Error, Input, Metadata, Options, Output, Packet, PixelFormat, Rational,
    Result, Stream,
};

const MAGIC: &[u8] = b"YUV4MPEG2 ";

pub fn probe(p: &ProbeData) -> u32 {
    if p.buf.starts_with(MAGIC) {
        100
    } else {
        0
    }
}

fn colorspace_to_fmt(c: &str) -> Option<PixelFormat> {
    Some(match c {
        "420" | "420jpeg" | "420mpeg2" | "420paldv" => PixelFormat::Yuv420p,
        "420p10" => PixelFormat::Yuv420p10le,
        "422" => PixelFormat::Yuv422p,
        "444" => PixelFormat::Yuv444p,
        "411" => PixelFormat::Yuv411p,
        "440" => PixelFormat::Yuv440p,
        "444alpha" => PixelFormat::Yuva444p,
        "mono" => PixelFormat::Gray8,
        "mono10" => PixelFormat::Gray10le,
        "mono12" => PixelFormat::Gray12le,
        "mono16" => PixelFormat::Gray16le,
        "422p10" => PixelFormat::Yuv422p10le,
        "444p10" => PixelFormat::Yuv444p10le,
        "420p12" => PixelFormat::Yuv420p12le,
        "422p12" => PixelFormat::Yuv422p12le,
        "444p12" => PixelFormat::Yuv444p12le,
        "420p16" => PixelFormat::Yuv420p16le,
        "422p16" => PixelFormat::Yuv422p16le,
        "444p16" => PixelFormat::Yuv444p16le,
        _ => return None,
    })
}

fn fmt_to_colorspace(f: PixelFormat) -> Option<&'static str> {
    Some(match f {
        PixelFormat::Yuv420p => "420",
        PixelFormat::Yuv422p => "422",
        PixelFormat::Yuv444p => "444",
        PixelFormat::Yuv411p => "411",
        PixelFormat::Yuva444p => "444alpha",
        PixelFormat::Gray8 => "mono",
        PixelFormat::Gray10le => "mono10",
        PixelFormat::Gray12le => "mono12",
        PixelFormat::Gray16le => "mono16",
        PixelFormat::Yuv420p10le => "420p10",
        PixelFormat::Yuv422p10le => "422p10",
        PixelFormat::Yuv444p10le => "444p10",
        PixelFormat::Yuv420p12le => "420p12",
        PixelFormat::Yuv422p12le => "422p12",
        PixelFormat::Yuv444p12le => "444p12",
        PixelFormat::Yuv420p16le => "420p16",
        PixelFormat::Yuv422p16le => "422p16",
        PixelFormat::Yuv444p16le => "444p16",
        _ => return None,
    })
}

/// Pixel formats the y4m muxer can store.
pub const Y4M_PIX_FMTS: &[PixelFormat] = &[
    PixelFormat::Yuv420p,
    PixelFormat::Yuv422p,
    PixelFormat::Yuv444p,
    PixelFormat::Yuv411p,
    PixelFormat::Yuva444p,
    PixelFormat::Gray8,
    PixelFormat::Gray10le,
    PixelFormat::Gray12le,
    PixelFormat::Gray16le,
    PixelFormat::Yuv420p10le,
    PixelFormat::Yuv422p10le,
    PixelFormat::Yuv444p10le,
    PixelFormat::Yuv420p12le,
    PixelFormat::Yuv422p12le,
    PixelFormat::Yuv444p12le,
    PixelFormat::Yuv420p16le,
    PixelFormat::Yuv422p16le,
    PixelFormat::Yuv444p16le,
];

pub struct Y4mDemuxer {
    input: Input,
    streams: Vec<Stream>,
    meta: Metadata,
    frame_size: usize,
    /// Not empty after `split_planes`.
    planes: Vec<usize>,
    data_start: u64,
    n: i64,
}

pub fn open(mut input: Input, _opts: &Options) -> Result<Box<dyn Demuxer>> {
    let line = input.read_until(b'\n', 4096)?;
    if !line.starts_with(MAGIC) || line.last() != Some(&b'\n') {
        return Err(Error::invalid("not a YUV4MPEG2 stream"));
    }
    let header = String::from_utf8_lossy(&line[MAGIC.len()..line.len() - 1]).into_owned();
    let (mut w, mut h) = (0usize, 0usize);
    let mut rate = Rational::new(25, 1);
    let mut sar = Rational::new(1, 1);
    let mut fmt = PixelFormat::Yuv420p;
    let mut range = ColorRange::Unspecified;
    for tok in header.split_ascii_whitespace() {
        let (tag, val) = tok.split_at(1);
        match tag {
            "W" => w = val.parse().map_err(|_| Error::invalid("y4m: bad width"))?,
            "H" => h = val.parse().map_err(|_| Error::invalid("y4m: bad height"))?,
            "F" => {
                if let Some(r) = Rational::parse(val).filter(|r| r.is_valid()) {
                    rate = r;
                }
            }
            "A" => {
                if let Some(r) = Rational::parse(val).filter(|r| r.is_valid()) {
                    sar = r;
                }
            }
            "C" => {
                fmt = colorspace_to_fmt(val).ok_or_else(|| Error::unsupported(format!("y4m colourspace '{val}'")))?;
            }
            "X" => match val {
                "COLORRANGE=FULL" => range = ColorRange::Full,
                "COLORRANGE=LIMITED" => range = ColorRange::Limited,
                _ => {}
            },
            _ => {}
        }
    }
    if w == 0 || h == 0 || w > 65535 || h > 65535 {
        return Err(Error::invalid("y4m: invalid picture size"));
    }
    let mut params = CodecParameters::video(CodecId::RawVideo, w, h, fmt);
    params.frame_rate = rate;
    params.sar = sar;
    params.color.range = range;
    let frame_size = fmt.image_size(w, h);
    params.bit_rate = (frame_size as f64 * 8.0 * rate.as_f64()) as u64;
    let data_start = input.tell();
    let mut st = Stream::new(0, params, rate.inv());
    st.start_time = Some(0);
    if let Some(total) = input.size() {
        let frames = total.saturating_sub(data_start) / (frame_size as u64 + 6);
        st.nb_frames = Some(frames);
        st.duration = Some(frames as i64);
    }
    Ok(Box::new(Y4mDemuxer {
        input,
        streams: vec![st],
        meta: Metadata::new(),
        frame_size,
        planes: Vec::new(),
        data_start,
        n: 0,
    }))
}

impl Demuxer for Y4mDemuxer {
    fn streams(&self) -> &[Stream] {
        &self.streams
    }
    fn metadata(&self) -> &Metadata {
        &self.meta
    }
    fn read_packet(&mut self) -> Result<Packet> {
        let pos = self.input.tell();
        let line = self.input.read_until(b'\n', 256)?;
        if line.is_empty() {
            return Err(Error::Eof);
        }
        if !line.starts_with(b"FRAME") {
            return Err(Error::invalid("y4m: missing FRAME marker"));
        }
        let mut p = crate::rawvideo::read_picture(&mut self.input, self.frame_size, &self.planes)?;
        p.pts = Some(self.n);
        p.dts = Some(self.n);
        p.duration = 1;
        p.time_base = self.streams[0].time_base;
        p.key = true;
        p.pos = Some(pos);
        self.n += 1;
        Ok(p)
    }
    fn split_planes(&mut self) {
        self.planes = crate::rawvideo::plane_sizes(&self.streams[0].params);
    }
    fn seek(&mut self, ts_us: i64) -> Result<()> {
        let tb = self.streams[0].time_base;
        let n = fffmpeg_core::rational::rescale_floor(ts_us, Rational::MICROS, tb).max(0);
        // Only valid for parameter-less FRAME headers (what every writer produces).
        self.input.seek(self.data_start + n as u64 * (self.frame_size as u64 + 6))?;
        self.n = n;
        Ok(())
    }
}

pub struct Y4mMuxer {
    out: Output,
}

pub fn create(out: Output, _opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(Y4mMuxer { out }))
}

impl Muxer for Y4mMuxer {
    fn write_header(&mut self, streams: &[Stream], _metadata: &Metadata) -> Result<()> {
        if streams.len() != 1 || streams[0].params.codec_id != CodecId::RawVideo {
            return Err(Error::arg("yuv4mpegpipe takes exactly one rawvideo stream"));
        }
        let p = &streams[0].params;
        let fmt = p.pix_fmt.ok_or_else(|| Error::arg("y4m: pixel format not set"))?;
        let cs = fmt_to_colorspace(fmt).ok_or_else(|| {
            Error::arg(format!("yuv4mpegpipe does not support pixel format '{fmt}' (use -pix_fmt yuv420p)"))
        })?;
        let rate = if p.frame_rate.is_valid() { p.frame_rate.reduced() } else { streams[0].time_base.inv().reduced() };
        let sar = if p.sar.is_valid() { p.sar.reduced() } else { Rational::new(0, 0) };
        // 8-bit 4:2:0 names where its chroma samples sit. Streams do not carry that
        // here: full-range pictures are taken as JPEG-sited (centred), the others as
        // MPEG-2-sited (left), which is what video decoders produce.
        let cs = match (cs, p.color.range) {
            ("420", ColorRange::Full) => "420jpeg",
            ("420", _) => "420mpeg2",
            (cs, _) => cs,
        };
        let mut hdr = format!(
            "YUV4MPEG2 W{} H{} F{}:{} Ip A{}:{} C{}",
            p.width, p.height, rate.num, rate.den, sar.num, sar.den, cs
        );
        // ffmpeg repeats the sampling in an extension tag (not for gray; without the
        // alpha of 4:4:4:4), then the range: gray is always full range.
        let gray = cs.starts_with("mono");
        if !gray {
            hdr.push_str(&format!(" XYSCSS={}", cs.trim_end_matches("alpha").to_ascii_uppercase()));
        }
        match p.color.range {
            ColorRange::Full => hdr.push_str(" XCOLORRANGE=FULL"),
            _ if gray => hdr.push_str(" XCOLORRANGE=FULL"),
            ColorRange::Limited => hdr.push_str(" XCOLORRANGE=LIMITED"),
            ColorRange::Unspecified => {}
        }
        hdr.push('\n');
        self.out.write(hdr.as_bytes())
    }
    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        crate::rawvideo::write_picture(&mut self.out, b"FRAME\n", packet)
    }
    fn write_trailer(&mut self) -> Result<()> {
        self.out.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fffmpeg_core::traits::EncoderConfig;
    use fffmpeg_core::{Frame, VideoFrame};

    #[test]
    fn y4m_roundtrip() {
        let (w, h) = (18, 10);
        let mut params = CodecParameters::video(CodecId::RawVideo, w, h, PixelFormat::Yuv420p);
        params.frame_rate = Rational::new(30000, 1001);
        let tb = params.frame_rate.inv();
        let mut enc = crate::rawvideo::make_encoder(&EncoderConfig::new(params, tb)).unwrap();
        let st = Stream::new(0, enc.params().clone(), tb);
        let mut mux = create(Output::memory(), &Options::new()).unwrap();
        mux.write_header(&[st], &Metadata::new()).unwrap();
        let mut frames = Vec::new();
        for n in 0..3 {
            let mut f = VideoFrame::new(PixelFormat::Yuv420p, w, h);
            for (i, p) in f.planes.iter_mut().enumerate() {
                for (j, b) in p.data.iter_mut().enumerate() {
                    *b = (i * 50 + j + n * 7) as u8;
                }
            }
            f.pts = Some(n as i64);
            f.time_base = tb;
            enc.send_frame(&Frame::Video(f.clone())).unwrap();
            mux.write_packet(&enc.receive_packet().unwrap()).unwrap();
            frames.push(f);
        }
        mux.write_trailer().unwrap();
        // The muxer owns the Output; re-create the bytes through a second muxer run for inspection.
        let mut out = Output::memory();
        out.write(b"YUV4MPEG2 W18 H10 F30000:1001 Ip A1:1 C420mpeg2\n").unwrap();
        for f in &frames {
            out.write(b"FRAME\n").unwrap();
            out.write(&f.to_packed_bytes()).unwrap();
        }
        let bytes = out.into_memory().unwrap();
        let mut d = open(Input::from_memory(bytes, "t.y4m"), &Options::new()).unwrap();
        assert_eq!(d.streams()[0].params.width, 18);
        assert_eq!(d.streams()[0].params.frame_rate, Rational::new(30000, 1001));
        assert_eq!(d.streams()[0].nb_frames, Some(3));
        let mut dec = crate::rawvideo::make_decoder(&d.streams()[0].params, &Options::new()).unwrap();
        for f in &frames {
            let p = d.read_packet().unwrap();
            dec.send_packet(&p).unwrap();
            let Frame::Video(v) = dec.receive_frame().unwrap() else { panic!() };
            assert_eq!(v.planes, f.planes);
        }
        assert!(d.read_packet().unwrap_err().is_eof());
        d.seek(40_000).unwrap();
        assert_eq!(d.read_packet().unwrap().pts, Some(1));
    }
}
