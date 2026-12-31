//! The encoder as the rest of the program sees it: frames in, packets out.
use crate::config::{parse, warn_once};
use crate::engine::{Engine, RateControl};
use crate::pic::Pic;
use crate::rate::Cost;
use fffmpeg_core::force_key::ForcedKeys;
use fffmpeg_core::rational::rescale;
use fffmpeg_core::{
    CodecId, CodecParameters, Encoder, EncoderConfig, Error, Frame, Packet, PixelFormat, Plane, Rational, Result,
    VideoFrame,
};
use fffmpeg_vp9::pixel::Pixel;
use std::collections::VecDeque;
use std::io::Write;

/// An encoder for one kind of samples.
pub struct Vp9Encoder<P: Pixel> {
    engine: Engine<P>,
    /// A second stream has the transparency, as its luma.
    alpha: Option<Engine<P>>,
    /// The transparency of pictures whose colours are not coded yet.
    planes: VecDeque<Plane>,
    /// Packets of the colours that wait for theirs.
    waiting: VecDeque<Packet>,
    params: CodecParameters,
    format: PixelFormat,
    time_base: Rational,
    /// Of the pictures not coded yet.
    times: VecDeque<(i64, i64)>,
    next_pts: i64,
    frame_duration: i64,
    forced: ForcedKeys,
    out: VecDeque<Packet>,
    eof: bool,
}

pub fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    Ok(match cfg.params.pix_fmt {
        Some(PixelFormat::Yuv420p10le) => Box::new(Vp9Encoder::<u16>::new(cfg)?),
        _ => Box::new(Vp9Encoder::<u8>::new(cfg)?),
    })
}

/// The level a decoder needs for a size and rate (annex A), as the MP4 container counts them. What the
/// bitrate asks for is not known in advance.
fn level(width: usize, height: usize, fps: f64) -> i32 {
    const LEVELS: [(i32, u64, u64); 14] = [
        (10, 829_440, 36_864),
        (11, 2_764_800, 73_728),
        (20, 4_608_000, 122_880),
        (21, 9_216_000, 245_760),
        (30, 20_736_000, 552_960),
        (31, 36_864_000, 983_040),
        (40, 83_558_400, 2_228_224),
        (41, 160_432_128, 2_228_224),
        (50, 311_951_360, 8_912_896),
        (51, 588_251_136, 8_912_896),
        (52, 1_176_502_272, 8_912_896),
        (60, 1_176_502_272, 35_651_584),
        (61, 2_353_004_544, 35_651_584),
        (62, 4_706_009_088, 35_651_584),
    ];
    let size = (width.next_multiple_of(8) * height.next_multiple_of(8)) as u64;
    let rate = (size as f64 * fps) as u64;
    LEVELS.iter().find(|l| rate <= l.1 && size <= l.2).map_or(62, |l| l.0)
}

/// The rows of a plane, each with at least `width` samples of `bytes`.
fn rows(p: &Plane, width: usize, height: usize, bytes: usize) -> Result<impl Iterator<Item = &[u8]>> {
    let n = width * bytes;
    if p.stride < n || p.data.len() < p.stride * (height - 1) + n {
        return Err(Error::invalid("libfffvp9: a plane is smaller than the picture"));
    }
    Ok((0..height).map(move |y| &p.data[y * p.stride..][..n]))
}

impl<P: Pixel> Vp9Encoder<P> {
    pub fn new(cfg: &EncoderConfig) -> Result<Vp9Encoder<P>> {
        let asked = parse(cfg)?;
        let c = asked.config;
        let format = cfg.params.pix_fmt.unwrap_or(PixelFormat::Yuv420p);
        let mut params = cfg.params.clone();
        params.codec_id = CodecId::Vp9;
        params.codec_tag = 0;
        params.pix_fmt = Some(format);
        params.profile = Some(if c.bit_depth > 8 { 2 } else { 0 });
        params.level = Some(level(c.width, c.height, c.fps));
        params.extradata.clear();
        if let RateControl::Quality(_) | RateControl::Lossless = c.rate {
            params.bit_rate = 0;
        }
        let time_base = if cfg.time_base.num > 0 && cfg.time_base.den > 0 {
            cfg.time_base
        } else {
            Rational::new(1000, (c.fps * 1000.0).round() as i64)
        };
        let frame_duration = ((time_base.den as f64 / time_base.num as f64 / c.fps).round() as i64).max(1);
        let alpha = asked.alpha.then(|| {
            // it begins anew where the colours do
            Engine::new(crate::engine::Config { scene_cuts: false, gop: usize::MAX, color: (0, true), ..c.clone() })
        });
        let mut engine = Engine::new(c);
        if let Some((pass, name)) = asked.pass {
            if pass & 1 != 0 {
                let file = std::fs::File::create(&name)
                    .map_err(|e| Error::arg(format!("libfffvp9: cannot write the statistics file {name}: {e}")))?;
                let mut file = std::io::BufWriter::new(file);
                writeln!(file, "# fffmpeg libfffvp9 first pass: cost from itself, cost predicted, key")?;
                engine.collect = Some(file);
            } else if matches!(engine.rate_control(), RateControl::Bitrate { .. }) {
                engine.set_first_pass(read_costs(&name)?);
            }
        }
        Ok(Vp9Encoder {
            engine,
            alpha,
            planes: VecDeque::new(),
            waiting: VecDeque::new(),
            params,
            format,
            time_base,
            times: VecDeque::new(),
            next_pts: 0,
            frame_duration,
            forced: ForcedKeys::parse(&cfg.options, "libfffvp9")?,
            out: VecDeque::new(),
            eof: false,
        })
    }

    fn push(&mut self, v: &VideoFrame, key: bool) -> Result<()> {
        let (w, h) = (self.params.width, self.params.height);
        if v.format != self.format {
            return Err(Error::unsupported(format!("libfffvp9: frame is {}, expected {}", v.format, self.format)));
        }
        if v.width != w || v.height != h {
            return Err(Error::arg(format!(
                "libfffvp9: encoder was opened for {w}x{h} but received a {}x{} frame",
                v.width, v.height
            )));
        }
        let bytes = std::mem::size_of::<P>();
        if v.planes.len() < if self.alpha.is_some() { 4 } else { 3 } {
            return Err(Error::invalid("libfffvp9: video frame has too few planes"));
        }
        let mut from = Vec::with_capacity(3);
        for (i, p) in v.planes[..3].iter().enumerate() {
            let c = (i > 0) as usize;
            from.push(rows(p, (w + c) >> c, (h + c) >> c, bytes)?);
        }
        if self.alpha.is_some() {
            let _ = rows(&v.planes[3], w, h, bytes)?;
            self.planes.push_back(v.planes[3].clone());
        }
        self.engine.push(key, |pic: &mut Pic<P>| {
            for (rows, to) in from.into_iter().zip(&mut pic.planes) {
                for (y, row) in rows.enumerate() {
                    fill(to.row_mut(y), row);
                }
            }
        });
        Ok(())
    }

    /// Takes over what the engines have finished.
    fn collect(&mut self) -> Result<()> {
        while let Some(p) = self.engine.out.pop_front() {
            let (pts, duration) = self.times.pop_front().unwrap_or((self.next_pts, self.frame_duration));
            let packet = Packet {
                data: p.data,
                pts: Some(pts),
                dts: Some(pts),
                duration,
                time_base: self.time_base,
                key: p.key,
                ..Default::default()
            };
            let Some(alpha) = &mut self.alpha else {
                self.out.push_back(packet);
                continue;
            };
            let (w, h) = (self.params.width, self.params.height);
            let plane = self.planes.pop_front().ok_or_else(|| Error::invalid("libfffvp9: no transparency"))?;
            let rows = rows(&plane, w, h, std::mem::size_of::<P>())?;
            alpha.push(packet.key, |pic: &mut Pic<P>| {
                rows.enumerate().for_each(|(y, row)| fill(pic.planes[0].row_mut(y), row));
                for c in &mut pic.planes[1..] {
                    for y in 0..c.height {
                        c.row_mut(y).fill(P::new(128));
                    }
                }
            });
            self.waiting.push_back(packet);
        }
        self.join();
        Ok(())
    }

    fn join(&mut self) {
        let Some(alpha) = &mut self.alpha else { return };
        while let Some(a) = alpha.out.pop_front() {
            if let Some(mut p) = self.waiting.pop_front() {
                p.alpha = Some(a.data);
                self.out.push_back(p);
            }
        }
    }
}

/// Samples from bytes in the order of the machine's pixel formats (little endian).
fn fill<P: Pixel>(to: &mut [P], from: &[u8]) {
    if std::mem::size_of::<P>() == 1 {
        to.iter_mut().zip(from).for_each(|(t, f)| *t = P::new(*f as i32));
    } else {
        let max = 1023;
        for (t, f) in to.iter_mut().zip(from.chunks_exact(2)) {
            *t = P::new((u16::from_le_bytes([f[0], f[1]]) as i32).min(max));
        }
    }
}

fn read_costs(name: &str) -> Result<Vec<Cost>> {
    let text = std::fs::read_to_string(name)
        .map_err(|e| Error::arg(format!("libfffvp9: cannot read the statistics of the first pass ({name}): {e}")))?;
    let wrong = || Error::arg(format!("libfffvp9: {name} is not from a first pass of this encoder"));
    if !text.starts_with("# fffmpeg libfffvp9") {
        return Err(wrong());
    }
    let mut out = Vec::new();
    for line in text.lines().skip(1) {
        let mut f = line.split_whitespace();
        let mut next = || f.next().and_then(|v| v.parse::<f64>().ok()).filter(|v| v.is_finite() && *v >= 0.0);
        let (Some(number), Some(intra), Some(inter), Some(key)) = (next(), next(), next(), next()) else {
            return Err(wrong());
        };
        out.push((number as u64, Cost { intra, inter, key: key > 0.0 }));
    }
    if out.is_empty() {
        warn_once(format!("[libfffvp9] The statistics in {name} are empty: coded as in one pass."));
    }
    Ok(out.into_iter().map(|c| c.1).collect())
}

impl<P: Pixel> Encoder for Vp9Encoder<P> {
    fn params(&self) -> &CodecParameters {
        &self.params
    }

    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        let Frame::Video(v) = frame else {
            return Err(Error::arg("libfffvp9: expected a video frame"));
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
        self.next_pts = pts.saturating_add(duration);
        let key = self.forced.wants_key(pts, self.time_base);
        self.times.push_back((pts, duration));
        self.push(v, key)?;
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
            if let Some(a) = &mut self.alpha {
                a.finish();
                self.join();
            }
            if let Some(f) = &mut self.engine.collect {
                f.flush()?;
            }
            self.eof = true;
        }
        Ok(())
    }
}
