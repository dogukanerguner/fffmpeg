//! The encoder as the rest of the program sees it: frames in, packets out.
use crate::config::Rate;
use crate::dsp::Px;
use crate::engine::{Config, Engine};
use crate::frame::Tune;
use crate::headers::sei;
use crate::options::{parse, samples, Asked};
use crate::plan::View;
use crate::planner::Look;
use crate::rate::First;
use fffmpeg_core::force_key::ForcedKeys;
use fffmpeg_core::rational::rescale;
use fffmpeg_core::{
    CodecId, CodecParameters, Encoder, EncoderConfig, Error, Frame, Packet, PixelFormat, Plane, Rational, Result,
    VideoFrame,
};
use std::collections::VecDeque;
use std::io::Write;

/// An encoder for one kind of samples.
pub struct H265Encoder<P: Px> {
    engine: Engine<P>,
    depth: u32,
    params: CodecParameters,
    format: PixelFormat,
    time_base: Rational,
    /// Time stamps and durations by display number, from that of the first of them on.
    times: VecDeque<(i64, i64)>,
    first: i64,
    /// The time stamps in order, for the packets to come: packet n is decoded at that of picture n,
    /// so much earlier as pictures overtake others.
    decode: VecDeque<i64>,
    /// Packets that are decoded before the first picture is shown.
    early: usize,
    /// How many pictures overtake others at most.
    reorder: usize,
    start: i64,
    next_pts: i64,
    frame_duration: i64,
    forced: ForcedKeys,
    /// Statistics for a second pass.
    log: Option<std::io::BufWriter<std::fs::File>>,
    /// A copy of the samples, as they have to be in memory.
    samples: [Vec<P>; 3],
    out: VecDeque<Packet>,
    eof: bool,
}

pub fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    let asked = parse(cfg)?;
    Ok(if asked.stream.depth > 8 {
        Box::new(H265Encoder::<u16>::new(cfg, asked)?)
    } else {
        Box::new(H265Encoder::<u8>::new(cfg, asked)?)
    })
}

impl<P: Px> H265Encoder<P> {
    fn new(cfg: &EncoderConfig, asked: Asked) -> Result<H265Encoder<P>> {
        let noise = if asked.keep_noise { [1.0, 2.0] } else { Tune::default().noise };
        let psy = if asked.lossless { [0.0; 2] } else { asked.texture() };
        let Asked { params: p, stream, effort, threads, .. } = asked;
        let format = cfg.params.pix_fmt.unwrap_or(PixelFormat::Yuv420p);
        let mut params = cfg.params.clone();
        params.codec_id = CodecId::Hevc;
        params.codec_tag = 0;
        params.pix_fmt = Some(format);
        params.profile = Some(match (stream.format, stream.depth) {
            (1, 8) => 1,
            (1, 9 | 10) => 2,
            _ => 4,
        });
        params.bit_rate = match p.rate {
            Rate::Average(b) => b as u64,
            _ => 0,
        };
        let mut messages = Vec::new();
        let hdr = &cfg.params.hdr;
        messages.extend(asked.mastering.or(hdr.mastering).as_ref().map(sei::mastering));
        messages.extend(asked.light.or(hdr.light).map(|(most, mean)| sei::content_light(most, mean)));
        messages.extend(asked.preferred_transfer.map(sei::preferred_transfer));
        let time_base = if cfg.time_base.num > 0 && cfg.time_base.den > 0 {
            cfg.time_base
        } else {
            Rational::new(1000, (p.fps * 1000.0).round() as i64)
        };
        let frame_duration = ((time_base.den as f64 / time_base.num as f64 / p.fps).round() as i64).max(1);

        let name = &asked.stats;
        let refused = |what: String| Error::invalid(format!("libfffh265: {what}"));
        let first = if asked.pass & 2 != 0 {
            let text = std::fs::read_to_string(name)
                .map_err(|e| refused(format!("cannot read the statistics of the first pass ({name}): {e}")))?;
            Some(First::parse(&text, &p).map_err(refused)?)
        } else {
            None
        };
        // (the third pass reads the statistics and writes better ones)
        let log = if asked.pass & 1 != 0 {
            let file = std::fs::File::create(name)
                .map_err(|e| refused(format!("cannot write the statistics file {name}: {e}")))?;
            let mut file = std::io::BufWriter::new(file);
            file.write_all(First::header(&p).as_bytes())?;
            Some(file)
        } else {
            None
        };
        let depth = stream.depth;
        let fill = p.buffer.map_or(0.0, |b| b.size * b.start.max((b.rate / p.fps / b.size).min(1.0)));
        let config = Config {
            stream,
            hash: asked.hash,
            fill,
            effort,
            tune: Tune { psy, noise, ..Tune::default() },
            annexb: asked.annexb,
            repeat: asked.repeat,
            delimiters: asked.aud,
            messages,
            keep_output: false,
            threads: match threads {
                0 => std::thread::available_parallelism().map_or(1, |n| n.get()).min(16),
                n => n.min(64),
            },
        };
        let alone = config.threads <= 1;
        let look = if alone { Look::new(p, first.as_ref()) } else { Look::beside(p, first.as_ref()) };
        let engine = Engine::<P>::new(config, Box::new(look));
        let s = &engine.cfg.stream;
        let reorder = s.reorder;
        params.extradata = if cfg.global_header { s.hvcc() } else { Vec::new() };
        params.b_pictures = reorder > 0;
        Ok(H265Encoder {
            engine,
            depth,
            params,
            format,
            time_base,
            times: VecDeque::new(),
            first: 0,
            decode: VecDeque::new(),
            early: 0,
            reorder,
            start: 0,
            next_pts: 0,
            frame_duration,
            forced: ForcedKeys::parse(&cfg.options, "libfffh265")?,
            log,
            samples: Default::default(),
            out: VecDeque::new(),
            eof: false,
        })
    }

    fn push(&mut self, v: &VideoFrame, key: bool) -> Result<()> {
        let (w, h) = (self.params.width, self.params.height);
        if v.format != self.format {
            return Err(Error::unsupported(format!("libfffh265: frame is {}, expected {}", v.format, self.format)));
        }
        if v.width != w || v.height != h {
            return Err(Error::arg(format!(
                "libfffh265: encoder was opened for {w}x{h} but received a {}x{} frame",
                v.width, v.height
            )));
        }
        let (format, _, shift) = samples(Some(self.format))?;
        let count = if format == 0 { 1 } else { 3 };
        if v.planes.len() < count {
            return Err(Error::invalid("libfffh265: video frame has too few planes"));
        }
        for (i, (p, to)) in v.planes.iter().zip(&mut self.samples).take(count).enumerate() {
            let (sx, sy) = if i > 0 { shift } else { (0, 0) };
            load(p, w.div_ceil(1 << sx), h.div_ceil(1 << sy), to, self.depth)?;
        }
        let cw = w.div_ceil(1 << shift.0);
        let [y, cb, cr] = &self.samples;
        let view = View {
            planes: [&y[..], &cb[..], &cr[..]],
            stride: [w, cw, cw],
            width: w,
            height: h,
            shift,
            count,
            depth: self.depth,
        };
        self.engine.push(view, key);
        Ok(())
    }

    /// Takes over what the engine has finished.
    fn collect(&mut self) -> Result<()> {
        while let Some(p) = self.engine.out.pop_front() {
            if let Some(log) = &mut self.log {
                log.write_all(First::line(p.kind, p.layer, p.display, p.data.len() as u64 * 8, p.qp).as_bytes())?;
            }
            let (pts, duration) = self.times.get((p.display - self.first) as usize).copied().unwrap_or_default();
            let dts = if self.early < self.reorder {
                self.early += 1;
                self.start - (self.reorder + 1 - self.early) as i64 * self.frame_duration
            } else {
                self.decode.pop_front().unwrap_or(pts)
            };
            self.out.push_back(Packet {
                data: p.data,
                pts: Some(pts),
                dts: Some(dts.min(pts)),
                duration,
                time_base: self.time_base,
                key: p.key,
                ..Default::default()
            });
        }
        // (a picture that is shown this much later than the last one cannot still be to come)
        while self.times.len() > 1024 {
            self.times.pop_front();
            self.first += 1;
        }
        Ok(())
    }
}

/// Samples from bytes in the order of the machine's pixel formats (little endian), without gaps.
fn load<P: Px>(p: &Plane, width: usize, height: usize, to: &mut Vec<P>, depth: u32) -> Result<()> {
    let n = width * std::mem::size_of::<P>();
    if p.stride < n || p.data.len() < p.stride * (height - 1) + n {
        return Err(Error::invalid("libfffh265: a plane is smaller than the picture"));
    }
    to.clear();
    to.reserve(width * height);
    let most = (1 << depth) - 1;
    for row in p.data.chunks(p.stride).take(height) {
        if P::EIGHT {
            to.extend(row[..n].iter().map(|v| P::new(*v as i32)));
        } else {
            to.extend(row[..n].as_chunks().0.iter().map(|b| P::new((u16::from_le_bytes(*b) as i32).min(most))));
        }
    }
    Ok(())
}

impl<P: Px> Encoder for H265Encoder<P> {
    fn params(&self) -> &CodecParameters {
        &self.params
    }

    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        let Frame::Video(v) = frame else {
            return Err(Error::arg("libfffh265: expected a video frame"));
        };
        let valid = v.time_base.num > 0 && v.time_base.den > 0;
        let pts = match v.pts {
            Some(p) if valid => rescale(p, v.time_base, self.time_base),
            Some(p) => p,
            None => self.next_pts,
        };
        let duration = if v.duration > 0 && valid {
            rescale(v.duration, v.time_base, self.time_base).max(1)
        } else {
            self.frame_duration
        };
        if self.first == 0 && self.times.is_empty() {
            self.start = pts;
        }
        self.next_pts = pts.saturating_add(duration);
        let key = self.forced.wants_key(pts, self.time_base);
        self.push(v, key)?;
        self.times.push_back((pts, duration));
        self.decode.push_back(pts);
        self.collect()
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        match self.out.pop_front() {
            Some(p) => Ok(p),
            None if self.eof => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }

    fn flush(&mut self) -> Result<()> {
        if !self.eof {
            self.engine.finish();
            self.collect()?;
            if let Some(log) = &mut self.log {
                log.flush()?;
            }
            self.eof = true;
        }
        Ok(())
    }
}
