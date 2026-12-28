//! `psnr`, `ssim` and `identity`: two inputs (main, reference); main frames pass through untouched
//! while per-frame statistics are collected. The summary line is printed at the end.
use crate::common::{check_frame, check_known, normalize_planes, opt, planar};
use crate::metrics;
use fffmpeg_core::frame::meta_set;
use fffmpeg_core::{
    Error, Filter, FilterOutput, Frame, LinkInfo, MediaType, Options, PixelFormat, PixelKind, Rational, Result,
    VideoFrame,
};
use std::collections::VecDeque;
use std::io::Write;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    Psnr,
    Ssim,
    /// Share of the samples that are the same.
    Identity,
}

impl Metric {
    fn name(self) -> &'static str {
        match self {
            Metric::Psnr => "psnr",
            Metric::Ssim => "ssim",
            Metric::Identity => "identity",
        }
    }
}

/// (label, plane index) of every component in ffmpeg's print order.
fn components(fmt: PixelFormat, upper: bool) -> Vec<(char, usize)> {
    let d = fmt.desc();
    let v: Vec<(char, usize)> = match d.kind {
        PixelKind::PlanarRgb => {
            let mut v = vec![('r', 2), ('g', 0), ('b', 1)];
            if d.alpha {
                v.push(('a', 3));
            }
            v
        }
        _ => ['y', 'u', 'v', 'a'].iter().take(d.planes as usize).enumerate().map(|(i, c)| (*c, i)).collect(),
    };
    if upper {
        v.into_iter().map(|(c, p)| (c.to_ascii_uppercase(), p)).collect()
    } else {
        v
    }
}

/// The share of samples of a plane that are the same in both pictures.
fn same_samples(a: &VideoFrame, b: &VideoFrame, plane: usize) -> f64 {
    let (w, h) = crate::common::plane_dims(a.format, plane, a.width, a.height);
    let (Some(p), Some(q)) = (a.planes.get(plane), b.planes.get(plane)) else { return 0.0 };
    let unit = a.format.bytes_per_sample();
    let same: usize = (0..h)
        .map(|y| {
            let (r, s) = (&p.data[y * p.stride..][..w * unit], &q.data[y * q.stride..][..w * unit]);
            if unit == 1 {
                r.iter().zip(s).filter(|(x, y)| x == y).count()
            } else {
                r.chunks_exact(unit).zip(s.chunks_exact(unit)).filter(|(x, y)| x == y).count()
            }
        })
        .sum();
    same as f64 / (w * h).max(1) as f64
}

/// Accumulated results of a `psnr` / `ssim` run.
#[derive(Clone, Debug, Default)]
pub struct CompareStats {
    /// Number of compared frame pairs.
    pub frames: u64,
    /// psnr: Σ MSE per plane. ssim: Σ SSIM per plane.
    pub sum: [f64; 4],
    /// psnr: Σ of the per-frame average MSE. ssim: Σ of the per-frame "All".
    pub sum_all: f64,
    /// Lowest / highest per-frame average MSE (psnr) or share (identity).
    pub min_mse: f64,
    pub max_mse: f64,
}

/// The time base ffmpeg's frame synchroniser selects for two inputs: the largest one
/// that both time bases are whole multiples of (1/10 and 1/25 give 1/50).
fn common_time_base(a: Rational, b: Rational) -> Rational {
    fn gcd(mut a: i128, mut b: i128) -> i128 {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a.abs()
    }
    if a.num <= 0 || a.den <= 0 || b.num <= 0 || b.den <= 0 {
        return a;
    }
    let num = gcd(a.num as i128 * b.den as i128, b.num as i128 * a.den as i128);
    let den = a.den as i128 * b.den as i128;
    let g = gcd(num, den).max(1);
    match (i64::try_from(num / g), i64::try_from(den / g)) {
        (Ok(n), Ok(d)) if n > 0 && d > 0 => Rational::new(n, d),
        _ => a,
    }
}

/// The `psnr` / `ssim` filter.
pub struct Compare {
    metric: Metric,
    /// The highest sample value.
    peak: i32,
    comps: Vec<(char, usize)>,
    main: VecDeque<VideoFrame>,
    refs: VecDeque<VideoFrame>,
    cur_ref: Option<VideoFrame>,
    eof: [bool; 2],
    finished: bool,
    /// The last main frame goes on with later reference frames once the main input has
    /// ended (ffmpeg's default `eof_action=repeat`).
    tail: bool,
    last_main: Option<VideoFrame>,
    /// The time base both inputs fit in; the output runs on it.
    out_tb: Rational,
    stats_path: Option<String>,
    stats_file: Option<Box<dyn Write + Send>>,
    /// Results so far.
    pub stats: CompareStats,
    /// The per-frame stats line of the most recent pair (also written to `stats_file`).
    pub last_line: String,
}

impl Compare {
    pub fn new(metric: Metric, o: &Options) -> Result<Compare> {
        let name = metric.name();
        let known =
            ["stats_file", "f", "stats_version", "output_max", "eof_action", "shortest", "repeatlast", "ts_sync_mode"];
        check_known(name, o, if metric == Metric::Identity { &known[4..] } else { &known })?;
        Ok(Compare {
            metric,
            peak: 255,
            comps: Vec::new(),
            main: VecDeque::new(),
            refs: VecDeque::new(),
            cur_ref: None,
            eof: [false; 2],
            finished: false,
            tail: matches!(opt(o, &["eof_action"]), None | Some("repeat") | Some("0"))
                && !matches!(opt(o, &["shortest"]), Some("1") | Some("true"))
                && !matches!(opt(o, &["repeatlast"]), Some("0") | Some("false")),
            last_main: None,
            out_tb: Rational::new(0, 1),
            stats_path: opt(o, &["stats_file", "f"]).map(|s| s.to_string()),
            stats_file: None,
            stats: CompareStats { min_mse: f64::INFINITY, ..CompareStats::default() },
            last_line: String::new(),
        })
    }

    /// Is `a` at or before `b` on the common timeline? Frames without pts always match.
    fn not_after(a: &VideoFrame, b: &VideoFrame) -> bool {
        match (a.pts, b.pts) {
            (Some(pa), Some(pb)) => {
                let l = pa as i128 * a.time_base.num as i128 * b.time_base.den as i128;
                let r = pb as i128 * b.time_base.num as i128 * a.time_base.den as i128;
                let flip = (a.time_base.den < 0) != (b.time_base.den < 0);
                if flip {
                    l >= r
                } else {
                    l <= r
                }
            }
            _ => true,
        }
    }

    /// The per-frame metadata values: ffmpeg formats them with `%f` from a `float`.
    fn meta_num(v: f64) -> String {
        let v = v as f32 as f64;
        if v.is_infinite() {
            return if v > 0.0 { "inf".into() } else { "-inf".into() };
        }
        if v.is_nan() {
            return "nan".into();
        }
        format!("{v:.6}")
    }

    fn compare(&mut self, main: &mut VideoFrame, reference: &VideoFrame) -> Result<()> {
        let n = self.stats.frames + 1;
        let mut line = format!("n:{n} ");
        match self.metric {
            Metric::Psnr => {
                let p = metrics::psnr(main, reference)?;
                line.push_str(&format!("mse_avg:{:.2} ", p.mse_avg));
                for &(c, pl) in &self.comps {
                    line.push_str(&format!("mse_{c}:{:.2} ", p.mse[pl]));
                    self.stats.sum[pl] += p.mse[pl];
                    meta_set(&mut main.metadata, &format!("lavfi.psnr.mse.{c}"), Self::meta_num(p.mse[pl]));
                    meta_set(&mut main.metadata, &format!("lavfi.psnr.psnr.{c}"), Self::meta_num(p.psnr[pl]));
                }
                meta_set(&mut main.metadata, "lavfi.psnr.mse_avg", Self::meta_num(p.mse_avg));
                meta_set(&mut main.metadata, "lavfi.psnr.psnr_avg", Self::meta_num(p.psnr_avg));
                line.push_str(&format!("psnr_avg:{:.2} ", p.psnr_avg));
                for &(c, pl) in &self.comps {
                    line.push_str(&format!("psnr_{c}:{:.2} ", p.psnr[pl]));
                }
                self.stats.sum_all += p.mse_avg;
                self.stats.min_mse = self.stats.min_mse.min(p.mse_avg);
                self.stats.max_mse = self.stats.max_mse.max(p.mse_avg);
            }
            Metric::Ssim => {
                let s = metrics::ssim(main, reference)?;
                for &(c, pl) in &self.comps {
                    line.push_str(&format!("{c}:{:.6} ", s.ssim[pl]));
                    self.stats.sum[pl] += s.ssim[pl];
                    meta_set(&mut main.metadata, &format!("lavfi.ssim.{c}"), Self::meta_num(s.ssim[pl]));
                }
                meta_set(&mut main.metadata, "lavfi.ssim.All", Self::meta_num(s.all));
                meta_set(&mut main.metadata, "lavfi.ssim.dB", Self::meta_num(s.all_db()));
                line.push_str(&format!("All:{:.6} ({:.6})", s.all, s.all_db()));
                self.stats.sum_all += s.all;
            }
            Metric::Identity => {
                let mut all = 0.0;
                for &(c, pl) in &self.comps {
                    let v = same_samples(main, reference, pl);
                    all += v;
                    self.stats.sum[pl] += v;
                    meta_set(&mut main.metadata, &format!("lavfi.identity.identity.{c}"), Self::meta_num(v));
                }
                all /= self.comps.len().max(1) as f64;
                meta_set(&mut main.metadata, "lavfi.identity.identity_avg", Self::meta_num(all));
                self.stats.sum_all += all;
                self.stats.min_mse = self.stats.min_mse.min(all);
                self.stats.max_mse = self.stats.max_mse.max(all);
            }
        }
        self.stats.frames = n;
        if let Some(f) = &mut self.stats_file {
            writeln!(f, "{line}")?;
        }
        self.last_line = line;
        Ok(())
    }

    fn process(&mut self, out: &mut FilterOutput) -> Result<()> {
        while let Some(m) = self.main.front() {
            // Advance to the latest reference frame that is not after the main frame.
            while self.refs.front().is_some_and(|r| Self::not_after(r, m)) {
                self.cur_ref = self.refs.pop_front();
            }
            if self.refs.is_empty() && !self.eof[1] {
                break; // a closer reference frame may still arrive
            }
            let mut m = self.main.pop_front().unwrap();
            // (frames of the main input from before the reference starts go through uncompared)
            if self.tail && self.main.is_empty() && !(self.eof[1] && self.refs.is_empty()) {
                self.last_main = Some(m.clone());
            }
            if let Some(r) = self.cur_ref.take() {
                let res = self.compare(&mut m, &r);
                self.cur_ref = Some(r);
                res?;
            }
            out.push((0, Frame::Video(self.retime(m))));
        }
        if self.eof[0] {
            // The main input is over: its last frame is compared with every later
            // reference frame.
            while let Some(r) = self.refs.pop_front() {
                let Some(last) = self.last_main.as_ref().filter(|_| self.tail) else {
                    self.refs.clear();
                    break;
                };
                if Self::not_after(&r, last) {
                    continue;
                }
                let mut m = last.clone();
                m.metadata = None;
                let tb = if self.out_tb.num > 0 { self.out_tb } else { m.time_base };
                m.pts = r.pts.map(|p| fffmpeg_core::rational::rescale(p, r.time_base, tb));
                m.time_base = tb;
                self.compare(&mut m, &r)?;
                out.push((0, Frame::Video(m)));
            }
        }
        Ok(())
    }

    fn retime(&self, mut m: VideoFrame) -> VideoFrame {
        if self.out_tb.num > 0 && self.out_tb != m.time_base {
            m.pts = m.pts.map(|p| fffmpeg_core::rational::rescale(p, m.time_base, self.out_tb));
            m.duration = 1;
            m.time_base = self.out_tb;
        }
        m
    }

    /// The summary line (without the `[name @ ...]` prefix); `None` before any pair was compared.
    pub fn summary(&self) -> Option<String> {
        let s = &self.stats;
        if s.frames == 0 {
            return None;
        }
        let n = s.frames as f64;
        let mut line = String::new();
        match self.metric {
            Metric::Psnr => {
                line.push_str("PSNR ");
                for &(c, pl) in &self.comps {
                    line.push_str(&format!("{c}:{:.6} ", metrics::mse_to_psnr(s.sum[pl] / n, self.peak)));
                }
                line.push_str(&format!(
                    "average:{:.6} min:{:.6} max:{:.6}",
                    metrics::mse_to_psnr(s.sum_all / n, self.peak),
                    metrics::mse_to_psnr(s.max_mse, self.peak),
                    metrics::mse_to_psnr(s.min_mse, self.peak)
                ));
            }
            Metric::Ssim => {
                line.push_str("SSIM ");
                for &(c, pl) in &self.comps {
                    line.push_str(&format!("{c}:{:.6} ({:.6}) ", s.sum[pl] / n, metrics::ssim_db(s.sum[pl], n)));
                }
                line.push_str(&format!("All:{:.6} ({:.6})", s.sum_all / n, metrics::ssim_db(s.sum_all, n)));
            }
            Metric::Identity => {
                line.push_str("identity ");
                for &(c, pl) in &self.comps {
                    line.push_str(&format!("{c}:{:.6} ", s.sum[pl] / n));
                }
                line.push_str(&format!("average:{:.6} min:{:.6} max:{:.6}", s.sum_all / n, s.min_mse, s.max_mse));
            }
        }
        Some(line)
    }

    fn finish(&mut self, out: &mut FilterOutput) -> Result<()> {
        self.eof = [true; 2];
        self.process(out)?;
        if !self.finished {
            self.finished = true;
            if let Some(f) = &mut self.stats_file {
                f.flush()?;
            }
            self.stats_file = None;
            if let Some(s) = self.summary() {
                let name = self.metric.name();
                fffmpeg_core::flog::info(name, &s);
            }
        }
        Ok(())
    }
}

impl Filter for Compare {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video, MediaType::Video]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video]
    }
    fn accepted_pix_fmts(&self, _pad: usize) -> Option<Vec<PixelFormat>> {
        let mut formats = planar();
        // (ffmpeg's `ssim` leaves the alpha channel out)
        formats.retain(|f| self.metric != Metric::Ssim || !f.desc().alpha);
        Some(formats)
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        if inputs.len() != 2 || inputs.iter().any(|l| l.media != MediaType::Video) {
            return Err(Error::arg("psnr/ssim need two video inputs (main, reference)"));
        }
        let (a, b) = (&inputs[0], &inputs[1]);
        if a.width != b.width || a.height != b.height {
            return Err(Error::arg("Width and height of input videos must be same"));
        }
        if a.pix_fmt != b.pix_fmt {
            return Err(Error::arg("Inputs must be of same pixel format"));
        }
        if !metrics::supported(a.pix_fmt) || a.width == 0 || a.height == 0 {
            return Err(Error::arg(format!("pixel format {} is not supported by this filter", a.pix_fmt)));
        }
        if self.metric == Metric::Ssim {
            let n = a.pix_fmt.desc().planes as usize;
            if (0..n).any(|p| a.pix_fmt.plane_width(p, a.width) < 8 || a.pix_fmt.plane_height(p, a.height) < 8) {
                return Err(Error::arg("ssim: every plane must be at least 8x8 samples"));
            }
        }
        if a.time_base != b.time_base {
            let name = self.metric.name();
            fffmpeg_core::flog::warning(
                name,
                &format!(
                    "not matching timebases found between first input: {}/{} and second input {}/{}, results may be incorrect!",
                    a.time_base.num, a.time_base.den, b.time_base.num, b.time_base.den
                ),
            );
        }
        self.peak = crate::common::peak(a.pix_fmt);
        self.comps = components(a.pix_fmt, self.metric != Metric::Psnr);
        if let Some(path) = &self.stats_path {
            self.stats_file = Some(if path == "-" {
                Box::new(std::io::stdout())
            } else {
                Box::new(std::io::BufWriter::new(std::fs::File::create(path)?))
            });
        }
        let mut l = a.clone();
        l.time_base = common_time_base(a.time_base, b.time_base);
        self.out_tb = l.time_base;
        self.last_main = None;
        Ok(vec![l])
    }
    fn push(&mut self, pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        if pad > 1 {
            return Err(Error::arg("psnr/ssim have two inputs"));
        }
        let mut f = frame.into_video()?;
        check_frame(&f, Some(&planar()))?;
        normalize_planes(&mut f);
        if self.comps.is_empty() {
            self.comps = components(f.format, self.metric != Metric::Psnr);
        }
        if pad == 0 {
            self.main.push_back(f);
        } else if !self.eof[0] || !self.main.is_empty() || (self.tail && self.last_main.is_some()) {
            self.refs.push_back(f);
        }
        self.process(out)
    }
    fn abandon(&mut self) {
        self.main.clear();
        self.refs.clear();
    }
    fn input_eof(&mut self, pad: usize, out: &mut FilterOutput) -> Result<()> {
        if pad < 2 {
            self.eof[pad] = true;
        }
        if self.eof[0] && self.eof[1] {
            return self.finish(out);
        }
        self.process(out)
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        self.finish(out)
    }
}

pub fn make_psnr(o: &Options) -> Result<Box<dyn Filter>> {
    Ok(Box::new(Compare::new(Metric::Psnr, o)?))
}

pub fn make_identity(o: &Options) -> Result<Box<dyn Filter>> {
    Ok(Box::new(Compare::new(Metric::Identity, o)?))
}

pub fn make_ssim(o: &Options) -> Result<Box<dyn Filter>> {
    Ok(Box::new(Compare::new(Metric::Ssim, o)?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;
    use std::process::{Command, Stdio};

    fn drive(metric: Metric, args: &str, a: &[VideoFrame], b: &[VideoFrame]) -> (Compare, Vec<VideoFrame>) {
        let o = fffmpeg_core::registry::parse_filter_args(args, &["stats_file"]);
        let mut c = Compare::new(metric, &o).unwrap();
        c.configure(&[link_for(&a[0]), link_for(&b[0])]).unwrap();
        let mut out = Vec::new();
        for i in 0..a.len().max(b.len()) {
            if let Some(f) = a.get(i) {
                c.push(0, Frame::Video(f.clone()), &mut out).unwrap();
            }
            if let Some(f) = b.get(i) {
                c.push(1, Frame::Video(f.clone()), &mut out).unwrap();
            }
        }
        c.input_eof(0, &mut out).unwrap();
        c.input_eof(1, &mut out).unwrap();
        c.flush(&mut out).unwrap();
        (c, out.into_iter().map(|(_, f)| f.into_video().unwrap()).collect())
    }

    fn distorted(src: &[VideoFrame]) -> Vec<VideoFrame> {
        src.iter()
            .enumerate()
            .map(|(i, f)| {
                let mut g = f.clone();
                for p in g.planes.iter_mut() {
                    for (k, v) in p.data.iter_mut().enumerate() {
                        if (k * 7 + i * 3) % 5 == 0 {
                            *v = v.saturating_add(((k + i) % 9) as u8);
                        } else if k % 11 == 0 {
                            *v = v.saturating_sub(4 + i as u8);
                        }
                    }
                }
                g
            })
            .collect()
    }

    #[test]
    fn passes_main_through_and_reports() {
        let a = clip(PixelFormat::Yuv420p, 64, 48, 4);
        let b = distorted(&a);
        for (name, metric) in [("psnr", Metric::Psnr), ("ssim", Metric::Ssim)] {
            let out = run2(name, "", a.clone(), b.clone()).unwrap();
            assert_eq!(out.len(), 4);
            for (x, y) in a.iter().zip(&out) {
                assert!(same_pixels(x, y));
                assert_eq!(x.pts, y.pts);
            }
            let (c, out) = drive(metric, "", &a, &b);
            assert_eq!(out.len(), 4);
            assert_eq!(c.stats.frames, 4);
            let s = c.summary().unwrap();
            assert!(s.starts_with(if metric == Metric::Psnr { "PSNR y:" } else { "SSIM Y:" }), "{s}");
        }
        let (c, _) = drive(Metric::Psnr, "", &a, &a);
        assert_eq!(c.summary().unwrap(), "PSNR y:inf u:inf v:inf average:inf min:inf max:inf");
        let (c, _) = drive(Metric::Ssim, "", &a, &a);
        assert_eq!(c.summary().unwrap(), "SSIM Y:1.000000 (inf) U:1.000000 (inf) V:1.000000 (inf) All:1.000000 (inf)");
    }

    #[test]
    fn identity_counts_equal_samples() {
        let a = clip(PixelFormat::Yuv420p, 32, 32, 2);
        let mut b = a.clone();
        // a quarter of the luma samples of the first picture changes
        let stride = b[0].planes[0].stride;
        for y in 0..8 {
            b[0].planes[0].data[y * stride..][..32].iter_mut().for_each(|v| *v ^= 1);
        }
        let (c, _) = drive(Metric::Identity, "", &a, &b);
        assert_eq!(
            c.summary().unwrap(),
            "identity Y:0.875000 U:1.000000 V:1.000000 average:0.958333 min:0.916667 max:1.000000"
        );
        assert!(registry().make_filter("identity", "stats_file=x").is_err());
    }

    #[test]
    fn inputs_of_different_length() {
        let a = clip(PixelFormat::Yuv420p, 32, 32, 5);
        let b = distorted(&a);
        // Reference ends early: the last reference frame is repeated.
        let (c, out) = drive(Metric::Psnr, "", &a, &b[..2]);
        assert_eq!((out.len(), c.stats.frames), (5, 5));
        // Main ends early: like ffmpeg, its last frame is compared with every later
        // reference frame, unless shortest / another eof_action says otherwise.
        let (c, out) = drive(Metric::Ssim, "", &a[..2], &b);
        assert_eq!((out.len(), c.stats.frames), (5, 5));
        assert_eq!(out.iter().map(|f| f.pts).collect::<Vec<_>>(), b.iter().map(|f| f.pts).collect::<Vec<_>>());
        for args in ["shortest=1", "eof_action=endall", "repeatlast=0"] {
            let (c, out) = drive(Metric::Ssim, args, &a[..2], &b);
            assert_eq!((out.len(), c.stats.frames), (2, 2), "{args}");
        }
        // Reference arrives completely before main, and the other way round.
        for main_first in [true, false] {
            let mut c = Compare::new(Metric::Psnr, &Options::new()).unwrap();
            c.configure(&[link_for(&a[0]), link_for(&b[0])]).unwrap();
            let mut out = Vec::new();
            let order: [(usize, &[VideoFrame]); 2] = if main_first { [(0, &a), (1, &b)] } else { [(1, &b), (0, &a)] };
            for (pad, frames) in order {
                for f in frames {
                    c.push(pad, Frame::Video(f.clone()), &mut out).unwrap();
                }
                c.input_eof(pad, &mut out).unwrap();
            }
            c.flush(&mut out).unwrap();
            assert_eq!((out.len(), c.stats.frames), (5, 5));
            let (seq, _) = drive(Metric::Psnr, "", &a, &b);
            assert_eq!(c.summary(), seq.summary());
        }
    }

    #[test]
    fn configure_errors() {
        let a = pattern(PixelFormat::Yuv420p, 32, 32, 0);
        let b = pattern(PixelFormat::Yuv420p, 32, 16, 0);
        assert!(Harness::new("psnr", "", &[&a, &b]).is_err());
        let t = pattern(PixelFormat::Yuv420p, 8, 8, 0);
        assert!(Harness::new("ssim", "", &[&t, &t]).is_err());
        assert!(Harness::new("psnr", "", &[&t, &t]).is_ok());
        assert!(registry().make_filter("psnr", "nosuch=1").is_err());
    }

    #[test]
    fn stats_file_lines() {
        let a = clip(PixelFormat::Yuv420p, 32, 32, 2);
        let b = distorted(&a);
        let dir = TempDir::new("cmp");
        let path = dir.path("psnr.log");
        let (c, _) = drive(Metric::Psnr, &format!("stats_file={}", crate::testutil::arg_path(&path)), &a, &b);
        let text = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<&str> = text.lines().collect();
        assert_eq!(lines.len(), 2);
        assert!(lines[0].starts_with("n:1 mse_avg:") && lines[1].starts_with("n:2 mse_avg:"));
        assert!(lines[0].contains(" psnr_avg:") && lines[0].contains(" psnr_v:"));
        assert_eq!(lines[1], c.last_line);
    }

    /// Run ffmpeg's psnr/ssim on the same raw clips and return (summary, stats lines).
    fn ffmpeg_metric(name: &str, a: &[VideoFrame], b: &[VideoFrame]) -> Option<(String, Vec<String>)> {
        let ff = ffmpeg_path()?;
        let dir = TempDir::new("cmpff");
        let (pa, pb, log) = (dir.path("a.raw"), dir.path("b.raw"), dir.path("stats.log"));
        for (p, frames) in [(&pa, a), (&pb, b)] {
            let mut raw = Vec::new();
            for f in frames {
                f.write_packed(&mut raw);
            }
            std::fs::write(p, raw).unwrap();
        }
        let size = format!("{}x{}", a[0].width, a[0].height);
        let fmt = a[0].format.name();
        let res = Command::new(ff)
            .args(["-v", "info", "-f", "rawvideo", "-pix_fmt", fmt, "-s", &size, "-r", "25", "-i"])
            .arg(&pa)
            .args(["-f", "rawvideo", "-pix_fmt", fmt, "-s", &size, "-r", "25", "-i"])
            .arg(&pb)
            .args(["-lavfi", &format!("{name}=stats_file={}", log.display()), "-f", "null", "-"])
            .stdin(Stdio::null())
            .output()
            .unwrap();
        assert!(res.status.success());
        let err = String::from_utf8_lossy(&res.stderr).to_string();
        let tag = name.to_ascii_uppercase() + " ";
        let line = err.lines().find(|l| l.contains(&tag) && l.contains("Parsed_"))?;
        let summary = line[line.find(&tag).unwrap()..].trim().to_string();
        let stats = std::fs::read_to_string(&log).unwrap().lines().map(|l| l.trim_end().to_string()).collect();
        Some((summary, stats))
    }

    /// All numbers of two log lines agree within `tol` and the text around them is identical.
    fn lines_agree(ours: &str, theirs: &str, tol: f64) {
        let split = |s: &str| -> (String, Vec<f64>) {
            let mut text = String::new();
            let mut nums = Vec::new();
            for tok in s.split([':', ' ', '(', ')']) {
                match tok.parse::<f64>() {
                    Ok(v) => nums.push(v),
                    Err(_) => {
                        text.push_str(tok);
                        text.push(' ');
                    }
                }
            }
            (text, nums)
        };
        let (ta, na) = split(ours);
        let (tb, nb) = split(theirs);
        assert_eq!(ta, tb, "\nours:   {ours}\nffmpeg: {theirs}");
        assert_eq!(na.len(), nb.len());
        for (x, y) in na.iter().zip(&nb) {
            assert!((x - y).abs() <= tol || x == y, "\nours:   {ours}\nffmpeg: {theirs}");
        }
    }

    #[test]
    fn numbers_match_ffmpeg() {
        for fmt in [PixelFormat::Yuv420p, PixelFormat::Yuv444p, PixelFormat::Gray8, PixelFormat::Gbrp] {
            let a = clip(fmt, 96, 64, 3);
            let b = distorted(&a);
            for (name, metric, tol) in [("psnr", Metric::Psnr, 2e-6), ("ssim", Metric::Ssim, 1e-4)] {
                let Some((summary, stats)) = ffmpeg_metric(name, &a, &b) else {
                    eprintln!("skipping: ffmpeg not found");
                    return;
                };
                let dir = TempDir::new("cmpours");
                let path = dir.path("ours.log");
                let (c, _) = drive(metric, &format!("stats_file={}", crate::testutil::arg_path(&path)), &a, &b);
                let ours = c.summary().unwrap();
                eprintln!("{fmt} ours:   {ours}\n{fmt} ffmpeg: {summary}");
                lines_agree(&ours, &summary, tol);
                let text = std::fs::read_to_string(&path).unwrap();
                let ours_stats: Vec<&str> = text.lines().collect();
                assert_eq!(ours_stats.len(), stats.len());
                for (x, y) in ours_stats.iter().zip(&stats) {
                    lines_agree(x.trim_end(), y, if metric == Metric::Psnr { 0.011 } else { 1e-4 });
                }
            }
        }
    }
}
