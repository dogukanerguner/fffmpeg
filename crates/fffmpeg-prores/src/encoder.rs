//! The encoder.
//!
//! | option | values | default |
//! |---|---|---|
//! | `profile` | `prores_ks`: -1-5, `auto`, `proxy`, `lt`, `standard`, `hq`, `4444`, `4444xq`; the others 0-5 | by the pixel format |
//! | `vendor` | four characters | `Lavc`, in the others `fmpg` |
//! | `bits_per_mb` | 0, 128-8192: size of a macroblock | 0, by profile and picture size |
//! | `mbs_per_slice` | 1, 2, 4, 8 | 8 |
//! | `quant_mat` | `auto`, `proxy`, `lt`, `standard`, `hq`, `default` | `auto`, that of the profile |
//! | `alpha_bits` | 0, 8, 16 | 16 |
//! | `qscale` | up to 64: the same quantiser everywhere | off |
//! | `flags` | `+ildct`: two fields | |
use crate::bits::BitWriter;
use crate::code::{self, Quantiser};
use crate::fdct;
use crate::header::{slices_of_row, FrameHeader, Matrix, FLAT, SCANS};
use crate::rate::{self, matrices, Size};
use fffmpeg_core::rational::rescale;
use fffmpeg_core::{
    fourcc, CodecId, CodecParameters, ColorInfo, ColorMatrix, ColorRange, Encoder, EncoderConfig, Error, Frame,
    Options, Packet, PixelFormat, Rational, Result, VideoFrame,
};
use rayon::prelude::*;
use std::collections::VecDeque;
use std::sync::mpsc::{sync_channel, Receiver};
use std::sync::{Arc, Mutex};

pub static FORMATS: &[PixelFormat] = &[PixelFormat::Yuv422p10le, PixelFormat::Yuv444p10le, PixelFormat::Yuva444p10le];

/// Which of ffmpeg's encoders is asked for.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind {
    Ks,
    Prores,
    Aw,
}

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Kind::Ks => "prores_ks",
            Kind::Prores => "prores",
            Kind::Aw => "prores_aw",
        }
    }
}

pub fn make_ks(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    Ok(Box::new(ProResEncoder::new(Kind::Ks, cfg)?))
}
pub fn make_prores(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    Ok(Box::new(ProResEncoder::new(Kind::Prores, cfg)?))
}
pub fn make_aw(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    Ok(Box::new(ProResEncoder::new(Kind::Aw, cfg)?))
}

/// The matrices of a profile.
fn matrices_of(kind: Kind, profile: u8) -> (&'static Matrix, &'static Matrix) {
    match profile {
        0 => (&matrices::PROXY, &matrices::PROXY_CHROMA),
        1 => (&matrices::LT, &matrices::LT),
        2 => (&matrices::STANDARD, &matrices::STANDARD),
        5 if kind != Kind::Ks => (&matrices::XQ, &matrices::HQ),
        _ => (&matrices::HQ, &matrices::HQ),
    }
}

/// An integer or one of the names of an option of ffmpeg.
fn choice(
    kind: Kind,
    o: &Options,
    key: &str,
    names: &[(&str, i64)],
    range: std::ops::RangeInclusive<i64>,
) -> Result<Option<i64>> {
    let Some(text) = o.get(key).map(str::trim) else { return Ok(None) };
    if let Some(&(_, v)) = names.iter().find(|(n, _)| *n == text) {
        return Ok(Some(v));
    }
    let name = kind.name();
    let v: f64 =
        text.parse().map_err(|_| Error::arg(format!("{name}: Undefined constant or missing '(' in '{text}'")))?;
    if v < *range.start() as f64 || v > *range.end() as f64 {
        return Err(Error::arg(format!(
            "{name}: Value {v:.6} for parameter '{key}' out of range [{} - {}]",
            range.start(),
            range.end()
        )));
    }
    Ok(Some(v as i64))
}

/// What all frames have in common.
struct Settings {
    kind: Kind,
    width: usize,
    height: usize,
    format: PixelFormat,
    vendor: [u8; 4],
    luma: Matrix,
    chroma: Matrix,
    /// Bits of the alpha samples, 0 for none.
    alpha_bits: u8,
    log2_slice: u32,
    interlaced: bool,
    size: Size,
    color: ColorInfo,
    /// Buffers of frames that are done.
    spare: Mutex<Vec<Vec<i16>>>,
}

pub struct ProResEncoder {
    params: CodecParameters,
    time_base: Rational,
    settings: Arc<Settings>,
    /// Frames encoded at the same time; one: on the thread of the caller.
    at_once: usize,
    pool: Option<rayon::ThreadPool>,
    running: VecDeque<Receiver<std::thread::Result<Packet>>>,
    queue: VecDeque<Packet>,
    flushed: bool,
}

impl ProResEncoder {
    pub fn new(kind: Kind, cfg: &EncoderConfig) -> Result<ProResEncoder> {
        let (p, o) = (&cfg.params, &cfg.options);
        let name = kind.name();
        let bad = |what: String| Error::arg(format!("{name}: {what}"));
        let format = p.pix_fmt.unwrap_or(PixelFormat::Yuv422p10le);
        if !FORMATS.contains(&format) {
            return Err(bad(format!("pixel format {} is not supported", format.name())));
        }
        if p.width == 0 || p.height == 0 || p.width > 65535 || p.height > 65535 {
            return Err(bad(format!("invalid picture size {}x{}", p.width, p.height)));
        }
        let ks = kind == Kind::Ks;
        let full_chroma = format != PixelFormat::Yuv422p10le;
        let profile = if ks {
            let names = [("auto", -1), ("proxy", 0), ("lt", 1), ("standard", 2), ("hq", 3), ("4444", 4), ("4444xq", 5)];
            choice(kind, o, "profile", &names, -1..=5)?.filter(|v| *v >= 0)
        } else {
            let v = choice(kind, o, "profile", &[], i64::from(i32::MIN)..=i64::from(i32::MAX))?.filter(|v| *v != -99);
            if let Some(v) = v.filter(|v| !(0..=5).contains(v)) {
                return Err(bad(format!(
                    "unknown profile {v}, use [0 - apco, 1 - apcs, 2 - apcn (default), 3 - apch, 4 - ap4h, 5 - ap4x]"
                )));
            }
            v
        };
        let profile = match profile {
            Some(v) => v as u8,
            None if full_chroma => 4,
            None if ks => 3,
            None => 2,
        };
        if !ks && profile >= 4 && !full_chroma {
            return Err(bad("encoding with ProRes 444/Xq (ap4h/ap4x) profile, need YUV444P10 input".into()));
        }
        if !ks && profile < 4 && full_chroma {
            return Err(bad(
                "encoding with ProRes Proxy/LT/422/422 HQ (apco, apcs, apcn, ap4h) profile, need YUV422P10 input"
                    .into(),
            ));
        }
        let vendor = o.get("vendor").unwrap_or(if ks { "Lavc" } else { "fmpg" }).as_bytes();
        let vendor: [u8; 4] = vendor.try_into().map_err(|_| bad("vendor ID should be 4 bytes".into()))?;

        let (mut luma, mut chroma) = matrices_of(kind, profile);
        let mut alpha_bits = if format.has_alpha() { 16 } else { 0 };
        let mut log2_slice = 3;
        let mbs = p.width.div_ceil(16) * p.height.div_ceil(16);
        let mut size = Size::Limit { bits: 0.0, finest: 1.0, coarsest: rate::COARSEST };
        if ks {
            let n = choice(kind, o, "mbs_per_slice", &[], 1..=8)?.unwrap_or(8) as u32;
            if !n.is_power_of_two() {
                return Err(bad("there should be an integer power of two MBs per slice".into()));
            }
            log2_slice = n.trailing_zeros();
            let names = [("auto", -1), ("proxy", 0), ("lt", 2), ("standard", 3), ("hq", 4), ("default", 6)];
            let m = match choice(kind, o, "quant_mat", &names, -1..=6)? {
                None | Some(-1) => None,
                Some(0) => Some(&matrices::PROXY),
                Some(1) => Some(&matrices::PROXY_CHROMA),
                Some(2) => Some(&matrices::LT),
                Some(3) => Some(&matrices::STANDARD),
                Some(4) => Some(&matrices::HQ),
                Some(5) => Some(&matrices::XQ),
                _ => Some(&FLAT),
            };
            if let Some(m) = m {
                (luma, chroma) = (m, m);
            }
            let wanted = choice(kind, o, "alpha_bits", &[], 0..=16)?.unwrap_or(16);
            if format.has_alpha() {
                if profile < 4 {
                    fffmpeg_core::flog::warning(
                        name,
                        "Profile selected will not encode alpha. Override with -profile if needed.",
                    );
                    alpha_bits = 0;
                } else if !matches!(wanted, 0 | 8 | 16) {
                    return Err(bad("alpha bits should be 0, 8 or 16".into()));
                } else {
                    alpha_bits = wanted as u8;
                }
            }
            let bits = choice(kind, o, "bits_per_mb", &[], 0..=8192)?.unwrap_or(0);
            if (1..128).contains(&bits) {
                return Err(bad("too few bits per MB, please set at least 128".into()));
            }
            let finest = if profile == 0 { 4.0 } else { 1.0 };
            // (with an alpha plane ffmpeg's encoder always takes the finest quantiser)
            let bits = match bits {
                _ if alpha_bits != 0 => f32::INFINITY,
                0 if profile == 0 => rate::bits_ks(profile, mbs) * rate::USED * 0.98,
                0 => rate::bits_ks(profile, mbs) * rate::USED,
                b => b as f32 * rate::USED,
            };
            size = Size::Limit { bits, finest, coarsest: rate::COARSEST };
            if let Some(q) = quality(o)?.filter(|q| *q > 0.0) {
                if q > 64.0 {
                    return Err(bad("too large quantiser, maximum is 64".into()));
                }
                size = Size::Fixed(q.max(1.0) as f32 * rate::ROUNDED);
            }
        } else {
            let (finest, coarsest) = rate::range_aw(profile);
            size = match size {
                Size::Limit { .. } => {
                    Size::Limit { bits: rate::bits_aw(profile), finest, coarsest: (coarsest * rate::ROUNDED).round() }
                }
                s => s,
            };
        }

        let mut params = CodecParameters::video(CodecId::ProRes, p.width, p.height, format);
        params.frame_rate = p.frame_rate;
        params.sar = p.sar;
        params.color = p.color;
        if params.color.range == ColorRange::Unspecified {
            params.color.range = ColorRange::Limited;
        }
        params.field_order = p.field_order;
        params.profile = Some(i32::from(profile));
        params.codec_tag = fourcc([b"apco", b"apcs", b"apcn", b"apch", b"ap4h", b"ap4x"][usize::from(profile)]);
        let flags = o.get("flags").unwrap_or("");
        let interlaced = flags.contains("ildct") && !flags.contains("-ildct");
        let time_base =
            if cfg.time_base.num > 0 && cfg.time_base.den > 0 { cfg.time_base } else { Rational::new(1, 25) };
        let threads = match cfg.threads {
            0 => rayon::current_num_threads(),
            n => n,
        };
        // Two frames keep a thread pool busy between the parts of a frame that one thread does;
        // small ones do not have enough work for many threads.
        let at_once = match threads {
            1 => 1,
            _ => (threads * 1500).div_ceil(mbs).clamp(3, threads.max(3) + 1),
        };
        Ok(ProResEncoder {
            params,
            time_base,
            settings: Arc::new(Settings {
                kind,
                width: p.width,
                height: p.height,
                format,
                vendor,
                luma: *luma,
                chroma: *chroma,
                alpha_bits,
                log2_slice,
                interlaced,
                size,
                color: p.color,
                spare: Mutex::new(Vec::new()),
            }),
            at_once,
            pool: (cfg.threads > 1)
                .then(|| rayon::ThreadPoolBuilder::new().num_threads(cfg.threads).build().ok())
                .flatten(),
            running: VecDeque::new(),
            queue: VecDeque::new(),
            flushed: false,
        })
    }

    /// Wait until at most `most` frames are being encoded.
    fn finish(&mut self, most: usize) {
        while let Some(r) = self.running.front() {
            let done = if self.running.len() > most { r.recv().ok() } else { r.try_recv().ok() };
            let Some(done) = done else { break };
            self.running.pop_front();
            match done {
                Ok(p) => self.queue.push_back(p),
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
    }
}

/// `-q` or `-qscale`.
fn quality(o: &Options) -> Result<Option<f64>> {
    for key in ["q", "qscale"] {
        if let Some(v) = o.get_parsed::<f64>(key)? {
            return Ok(Some(v));
        }
    }
    Ok(None)
}

impl Encoder for ProResEncoder {
    fn params(&self) -> &CodecParameters {
        &self.params
    }

    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        self.send_frame_owned(frame.clone())
    }

    fn send_frame_owned(&mut self, frame: Frame) -> Result<()> {
        let name = self.settings.kind.name();
        let Frame::Video(f) = frame else {
            return Err(Error::arg(format!("{name}: expected a video frame")));
        };
        if self.flushed {
            return Err(Error::arg(format!("{name}: frame sent after flush")));
        }
        let s = self.settings.clone();
        if (f.format, f.width, f.height) != (s.format, s.width, s.height) {
            return Err(Error::arg(format!(
                "{name}: got a {} {}x{} frame, expected {} {}x{}",
                f.format, f.width, f.height, s.format, s.width, s.height
            )));
        }
        let at = |t: i64| rescale(t, f.time_base, self.time_base);
        let pts = f.pts.map(at);
        let end = f.pts.map(|t| at(t + f.duration));
        let mut packet = Packet {
            pts,
            dts: pts,
            duration: pts.zip(end).map_or(0, |(a, b)| b - a),
            time_base: self.time_base,
            key: true,
            ..Default::default()
        };
        if self.at_once == 1 {
            packet.data = s.encode(&f, false);
            fffmpeg_core::planepool::give(Frame::Video(f));
            self.queue.push_back(packet);
            return Ok(());
        }
        self.finish(self.at_once - 1);
        let (send, receive) = sync_channel(1);
        let job = move || {
            // A panic must reach the caller; here it would end the process.
            let work = std::panic::AssertUnwindSafe(|| {
                packet.data = s.encode(&f, true);
                packet
            });
            let done = std::panic::catch_unwind(work);
            fffmpeg_core::planepool::give(Frame::Video(f));
            let _ = send.send(done);
        };
        match &self.pool {
            Some(pool) => pool.spawn(job),
            // A thread of the pool must not wait for others.
            None if rayon::current_thread_index().is_some() => job(),
            None => rayon::spawn(job),
        }
        self.running.push_back(receive);
        Ok(())
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        self.finish(if self.flushed { 0 } else { usize::MAX });
        match self.queue.pop_front() {
            Some(p) => Ok(p),
            None if self.flushed => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }

    fn flush(&mut self) -> Result<()> {
        self.finish(0);
        self.flushed = true;
        Ok(())
    }
}

/// A slice of the frame.
struct Slice {
    picture: usize,
    /// Row of macroblocks, first macroblock and their number.
    row: usize,
    at: usize,
    mbs: usize,
    /// Its coefficients: Y, Cb, Cr.
    from: usize,
    /// How much finer or coarser its quantiser is than that of the picture.
    factor: f32,
    /// Sizes (bits) by quantiser, estimated.
    known: Vec<(u8, f32)>,
    /// What it takes whatever the quantiser is: header and alpha, in bytes.
    fixed: usize,
    alpha: Vec<u8>,
    quantiser: u8,
    data: Vec<u8>,
}

/// Rows of a picture of a frame.
struct Rows<'a> {
    data: &'a [u8],
    stride: usize,
    width: usize,
    height: usize,
}

impl Rows<'_> {
    /// Eight samples from `x`, `y` on, repeated beyond the edges, less the middle value.
    #[inline(always)]
    fn eight(&self, x: usize, y: usize) -> [i16; 8] {
        let row = &self.data[y.min(self.height - 1) * self.stride..];
        let sample = |x: usize| i16::from_le_bytes([row[2 * x], row[2 * x + 1]]) - 512;
        if x + 8 <= self.width {
            let row = &row[2 * x..2 * x + 16];
            std::array::from_fn(|i| i16::from_le_bytes([row[2 * i], row[2 * i + 1]]) - 512)
        } else {
            std::array::from_fn(|i| sample((x + i).min(self.width - 1)))
        }
    }
}

/// Rounding of the AC coefficients: a level is raised to the next from this fraction on
/// (less than half a step more: small levels cost more bits than they are worth).
const ROUND: f32 = 0.40;
/// Quantiser 1 has levels between it and 2, for pictures that are nearly lossless: more
/// coefficients are left out. (Numbers behind the last `quantization_index`, with their rounding.)
const BETWEEN: [(u8, f32); 2] = [(225, 0.2), (226, 0.05)];

/// The number of the quantiser next to `q`.
fn nearest(q: f32) -> u8 {
    match q {
        q if q < 0.9 => 1,
        q if q < 1.15 => BETWEEN[0].0,
        q if q < 1.5 => BETWEEN[1].0,
        q => q.round() as u8,
    }
}

/// How strongly the quantiser follows the activity of a slice.
const FOLLOW: f32 = 0.12;

impl Settings {
    fn header(&self, f: &VideoFrame) -> FrameHeader {
        let color = |v: u8, w: u8| if v == 0 || v == 2 { w } else { v };
        let matrix = if f.color.matrix == ColorMatrix::Unspecified { self.color.matrix } else { f.color.matrix };
        FrameHeader {
            len: 0,
            version: u16::from(self.format != PixelFormat::Yuv422p10le),
            vendor: self.vendor,
            width: self.width,
            height: self.height,
            full_chroma: self.format != PixelFormat::Yuv422p10le,
            // (as in ffmpeg's encoders, which do not agree on frames that say nothing)
            interlace: match (self.interlaced, self.kind, f.field) {
                (false, ..) => 0,
                (_, _, 1) => 1,
                (_, _, 2) => 2,
                (_, Kind::Ks, _) => 2,
                _ => 1,
            },
            aspect: 0,
            rate: 0,
            primaries: color(f.color.primaries, self.color.primaries),
            transfer: color(f.color.transfer, self.color.transfer),
            matrix: match matrix {
                ColorMatrix::Unspecified => 2,
                ColorMatrix::Bt601 => 5,
                ColorMatrix::Smpte170m => 6,
                ColorMatrix::Bt709 => 1,
                ColorMatrix::Bt2020 => 9,
            },
            alpha_bits: self.alpha_bits,
            luma: self.luma,
            chroma: self.chroma,
        }
    }

    /// Encode a frame.
    fn encode(&self, f: &VideoFrame, parallel: bool) -> Vec<u8> {
        let h = self.header(f);
        let scan = &SCANS[usize::from(h.interlace != 0)];
        let ordered = |m: &Matrix| scan.map(|at| m[usize::from(at)]);
        let weights = [ordered(&self.luma), ordered(&self.chroma)];
        // coefficients of a macroblock
        let (luma, chroma) = (256, if h.full_chroma { 256 } else { 128 });
        let per_mb = luma + 2 * chroma;
        let row = slices_of_row(h.width_in_mb(), self.log2_slice);

        let mut slices = Vec::new();
        for picture in 0..h.pictures() {
            for r in 0..h.picture_height(picture).div_ceil(16) {
                for &(at, mbs) in &row {
                    let from = slices.last().map_or(0, |s: &Slice| s.from + s.mbs * per_mb);
                    slices.push(Slice {
                        picture,
                        row: r,
                        at,
                        mbs,
                        from,
                        factor: 1.0,
                        known: Vec::new(),
                        fixed: if self.alpha_bits != 0 { 8 } else { 6 },
                        alpha: Vec::new(),
                        quantiser: 0,
                        data: Vec::new(),
                    });
                }
            }
        }
        let all: usize = slices.iter().map(|s| s.mbs).sum();
        let mut coeffs = self.spare.lock().unwrap_or_else(|e| e.into_inner()).pop().unwrap_or_default();
        coeffs.resize(all * per_mb, 0);

        // the transform
        let planes: Vec<Vec<Rows>> = (0..h.pictures())
            .map(|n| {
                let bottom = usize::from(h.bottom(n));
                f.planes
                    .iter()
                    .enumerate()
                    .map(|(i, p)| Rows {
                        data: p.data.get(bottom * p.stride..).unwrap_or(&[]),
                        stride: p.stride * h.pictures(),
                        width: f.format.plane_width(i, f.width),
                        height: h.picture_height(n),
                    })
                    .collect()
            })
            .collect();
        let mut jobs: Vec<(&mut [Slice], &mut [i16])> = Vec::new();
        let mut rest = &mut coeffs[..];
        for part in slices.chunks_mut(row.len()) {
            let n = part.iter().map(|s| s.mbs).sum::<usize>() * per_mb;
            let (a, b) = std::mem::take(&mut rest).split_at_mut(n);
            rest = b;
            jobs.push((part, a));
        }
        each(jobs, parallel, |(part, coeffs)| {
            let mut at = 0;
            for s in part {
                let n = s.mbs * per_mb;
                self.transform(&planes[s.picture], s, scan, &mut coeffs[at..at + n]);
                at += n;
            }
        });

        // the quantisers
        let mut books: Vec<Option<Box<[Quantiser; 2]>>> = Vec::new();
        books.resize_with(227, || None);
        let book =
            |round: f32, q: u8| Box::new(weights.each_ref().map(|w| Quantiser::new(w, code::scale_of(q), round)));
        let quantisers = |q: u8| match BETWEEN.iter().find(|b| b.0 == q) {
            Some(&(_, round)) => book(round, 1),
            None => book(ROUND, q),
        };
        let parts = |s: &Slice| {
            let c = &coeffs[s.from..][..s.mbs * per_mb];
            let (y, rest) = c.split_at(s.mbs * luma);
            let (cb, cr) = rest.split_at(s.mbs * chroma);
            [(0, y), (1, cb), (1, cr)]
        };
        let index = |q: f32| (q.round() as u32).clamp(1, rate::COARSEST as u32) as u8;
        let (budget, coarsest) = match self.size {
            Size::Fixed(q) => {
                let q = index(q);
                slices.iter_mut().for_each(|s| s.quantiser = q);
                (f32::INFINITY, 0.0)
            }
            Size::Limit { bits, finest, coarsest } => {
                // as many bits as ffmpeg's encoder takes, which looks at a row of slices
                let cut = book(0.0, finest as u8);
                let most = |s: &Slice| parts(s).iter().map(|&(i, c)| code::estimate(c, &cut[i])).sum::<f32>();
                let share = |s: &Slice| (bits * s.mbs as f32 - 8.0 * s.fixed as f32).max(0.0);
                let sum = slices
                    .chunks(row.len())
                    .map(|r| r.iter().map(most).sum::<f32>().min(r.iter().map(share).sum()))
                    .sum::<f32>();
                (if bits.is_finite() { sum } else { sum * 0.98 }, coarsest)
            }
        };
        let code_all = |slices: &mut [Slice], books: &[Option<Box<[Quantiser; 2]>>]| {
            let part = slices.len().div_ceil(if parallel { 64 } else { 1 }).max(1);
            each(slices.chunks_mut(part).collect(), parallel, |part| {
                for s in part {
                    let Some(q) = &books[usize::from(s.quantiser)] else { continue };
                    if !s.data.is_empty() {
                        continue;
                    }
                    self.code(s, parts(s), q);
                }
            });
        };
        if budget.is_infinite() {
            let q = slices[0].quantiser;
            books[usize::from(q)] = Some(quantisers(q));
            code_all(&mut slices, &books);
        } else {
            let mut q = 4.0f32;
            // what the estimates have to add up to
            // (with the weights of Proxy the estimate is a little high)
            let mut goal = budget * if self.luma[63] == 63 { 1.045 } else { 0.985 };
            for _ in 0..5 {
                q = self.solve(&mut slices, goal, coarsest, q, |s, i| {
                    let book = books[usize::from(i)].get_or_insert_with(|| quantisers(i));
                    parts(s).iter().map(|&(k, c)| code::estimate(c, &book[k])).sum()
                });
                for s in &slices {
                    books[usize::from(s.quantiser)].get_or_insert_with(|| quantisers(s.quantiser));
                }
                code_all(&mut slices, &books);
                let size: f32 = slices.iter().map(|s| 8.0 * (s.data.len() - s.fixed - s.alpha.len()) as f32).sum();
                let ends = |q: u8| slices.iter().all(|s| s.quantiser == q);
                if size <= budget && (size >= budget * 0.975 || ends(1)) || size > budget && ends(coarsest as u8) {
                    break;
                }
                goal *= (budget * 0.99 / size).clamp(0.5, 2.0);
            }
        }
        drop(planes);
        let mut spare = self.spare.lock().unwrap_or_else(|e| e.into_inner());
        spare.push(coeffs);
        drop(spare);

        // put it together
        let mut out = Vec::with_capacity(slices.iter().map(|s| s.data.len() + 2).sum::<usize>() + 256);
        out.extend_from_slice(b"\0\0\0\0icpf");
        h.write(&mut out);
        for picture in 0..h.pictures() {
            let slices = || slices.iter().filter(|s| s.picture == picture);
            let n = slices().count();
            if n == 0 {
                continue;
            }
            let size = 8 + 2 * n + slices().map(|s| s.data.len()).sum::<usize>();
            out.push(8 << 3);
            out.extend_from_slice(&(size as u32).to_be_bytes());
            out.extend_from_slice(&u16::try_from(n).unwrap_or(0).to_be_bytes());
            out.push((self.log2_slice as u8) << 4);
            slices().for_each(|s| out.extend_from_slice(&(s.data.len() as u16).to_be_bytes()));
            slices().for_each(|s| out.extend_from_slice(&s.data));
        }
        let size = out.len() as u32;
        out[..4].copy_from_slice(&size.to_be_bytes());
        out
    }

    /// Choose the quantiser of every slice: the finest one for the picture with which the
    /// slices are not expected to take more than `budget` bits. Slices with another quantiser
    /// than before lose their data. Returns the quantiser of the picture.
    fn solve(
        &self,
        slices: &mut [Slice],
        budget: f32,
        coarsest: f32,
        start: f32,
        mut estimate: impl FnMut(&Slice, u8) -> f32,
    ) -> f32 {
        let index = |s: &Slice, q: f32| nearest((q * s.factor).min(coarsest));
        let mut size = |q: f32| -> f32 {
            let mut sum = 0.0;
            for s in slices.iter_mut() {
                let i = index(s, q);
                let bits = match s.known.iter().find(|k| k.0 == i) {
                    Some(k) => k.1,
                    None => {
                        let bits = estimate(s, i);
                        s.known.push((i, bits));
                        bits
                    }
                };
                sum += bits;
            }
            sum
        };
        // `low` is too fine; `high` is not, or the coarsest there is
        let (mut low, mut high) = (0.0f32, coarsest * 4.0);
        let mut q = start;
        for round in 0..16 {
            let bits = size(q);
            if bits > budget {
                low = q;
            } else {
                high = q;
            }
            if high < low * 1.004 || high <= 0.3 || bits <= budget && bits > budget * 0.996 {
                break;
            }
            // the size goes about with the power -0.7 of the step; the later steps halve
            let guess = q * (bits / budget).clamp(0.05, 20.0).powf(1.4);
            q = if round < 5 && guess > low * 1.002 && guess < high * 0.998 {
                guess
            } else if low == 0.0 {
                high * 0.5
            } else if high > coarsest * 2.0 {
                low * 1.5
            } else {
                (low * high).sqrt()
            };
            q = q.min(coarsest * 4.0);
        }
        for s in slices.iter_mut() {
            let i = index(s, high);
            if s.quantiser != i {
                s.quantiser = i;
                s.data.clear();
            }
        }
        high
    }

    /// Transform a slice and code its alpha plane.
    #[inline(always)]
    fn transform(&self, planes: &[Rows], s: &mut Slice, scan: &[u8; 64], out: &mut [i16]) {
        let full = self.format != PixelFormat::Yuv422p10le;
        let y0 = s.row * 16;
        let mut done = 0;
        let mut energy = 0.0;
        for (i, plane) in planes.iter().enumerate().take(3) {
            let halved = i > 0 && !full;
            let per_mb = if halved { 2 } else { 4 };
            let blocks = s.mbs * per_mb;
            let out = &mut out[done..done + blocks * 64];
            done += blocks * 64;
            for first in (0..blocks).step_by(8) {
                let n = (blocks - first).min(8);
                let mut rows = [[0i16; 8]; 64];
                for b in 0..n {
                    let k = first + b;
                    let (mb, bx, by) = match (i, halved) {
                        (0, _) => (k / 4, k % 2, k / 2 % 2),
                        (_, true) => (k / 2, 0, k % 2),
                        (_, false) => (k / 4, k / 2 % 2, k % 2),
                    };
                    let x = (s.at + mb) * if halved { 8 } else { 16 } + bx * 8;
                    for y in 0..8 {
                        rows[b * 8 + y] = plane.eight(x, y0 + by * 8 + y);
                    }
                }
                let c = fdct::eight_blocks(&rows);
                for (place, &from) in scan.iter().enumerate() {
                    out[place * blocks + first..][..n].copy_from_slice(&c[usize::from(from & 63)][..n]);
                }
            }
            if i == 0 {
                let sum: f32 = out[blocks..].iter().map(|&c| f32::from(c) * f32::from(c)).sum();
                energy = sum / (blocks * 64) as f32;
            }
        }
        // (coefficients are in eighths)
        s.factor = (energy / 64.0 + 1.0).powf(FOLLOW / 2.0);
        if self.alpha_bits != 0 {
            s.alpha = self.alpha(&planes[3], s);
        }
    }

    /// The alpha plane of a slice (7.1.2).
    fn alpha(&self, plane: &Rows, s: &Slice) -> Vec<u8> {
        let mut w = BitWriter::default();
        let deep = self.alpha_bits == 16;
        let sample = |x: usize, y: usize| -> i32 {
            let row = &plane.data[y * plane.stride..];
            let v = i32::from(u16::from_le_bytes([row[2 * x], row[2 * x + 1]])) & 1023;
            if deep {
                v << 6 | v >> 4
            } else {
                v >> 2
            }
        };
        let (small, small_bits, bits) = if deep { (64, 7, 16) } else { (8, 4, 8) };
        let mut last = -1;
        let mut put = |v: i32, mut run: u32| {
            let mut d = v - last;
            last = v;
            while run > 0 {
                let part = run.min(2048);
                run -= part;
                if d != 0 && d.abs() <= small {
                    w.put((d.unsigned_abs() - 1) << 1 | u32::from(d < 0), small_bits + 1);
                } else {
                    w.put(1 << bits | (d & ((1 << bits) - 1)) as u32, bits + 1);
                }
                match part {
                    1 => w.put(1, 1),
                    2..=16 => w.put(part - 1, 5),
                    _ => w.put(part - 1, 16),
                }
                d = 0;
            }
        };
        let (mut value, mut run) = (0, 0);
        for y in s.row * 16..((s.row + 1) * 16).min(plane.height) {
            for x in s.at * 16..(s.at + s.mbs) * 16 {
                let v = sample(x.min(plane.width - 1), y);
                if run > 0 && v != value {
                    put(value, run);
                    run = 0;
                }
                value = v;
                run += 1;
            }
        }
        put(value, run);
        w.align();
        w.data
    }

    /// Code a slice.
    #[inline(always)]
    fn code(&self, s: &mut Slice, parts: [(usize, &[i16]); 3], q: &[Quantiser; 2]) {
        let mut w = BitWriter::default();
        w.data = std::mem::take(&mut s.data);
        w.data.reserve(s.mbs * 256);
        w.data.push((s.fixed << 3) as u8);
        w.data.push(if BETWEEN.iter().any(|b| b.0 == s.quantiser) { 1 } else { s.quantiser });
        w.data.resize(s.fixed, 0);
        for (i, (k, c)) in parts.into_iter().enumerate() {
            let n = code::write(c, &q[k], &mut w);
            if 4 + 2 * i <= s.fixed {
                w.data[2 + 2 * i..4 + 2 * i].copy_from_slice(&(n as u16).to_be_bytes());
            }
        }
        w.data.extend_from_slice(&s.alpha);
        s.data = w.data;
    }
}

/// Do every job, shared with the thread pool or not.
fn each<T: Send>(jobs: Vec<T>, parallel: bool, f: impl Fn(T) + Sync + Send) {
    if parallel {
        jobs.into_par_iter().with_max_len(1).for_each(f);
    } else {
        jobs.into_iter().for_each(f);
    }
}
