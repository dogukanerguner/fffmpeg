//! Pass-through analysis filters that report through log lines and per-frame metadata:
//! `freezedetect`, `idet`, `signalstats`, `blackframe`, `scdet`, `vfrdet`, `bbox`.
//!
//! The lines (after the `[Parsed_x_n @ 0x…]` prefix) and the metadata keys, their order
//! and number formatting are the reference's, so scripts that parse them keep working.
use crate::color::Rgba;
use crate::common::{
    check_known, fmts, opt, opt_bool, opt_enum, opt_f64_range, opt_flags, opt_i64_range, opt_time, wrap, yuv8_gray,
    VideoFilter, RGB8, YUV8,
};
use fffmpeg_core::frame::meta_set;
use fffmpeg_core::rational::ts_to_secs;
use fffmpeg_core::{flog, Error, Filter, LinkInfo, Options, PictureType, PixelFormat, Rational, Result, VideoFrame};
use rayon::prelude::*;

// ---------------------------------------------------------------------------------------
// Number formatting
// ---------------------------------------------------------------------------------------

/// C's `%g` (six significant digits).
pub fn fmt_g(v: f64) -> String {
    if v == 0.0 {
        return "0".into();
    }
    if v.is_nan() {
        return "nan".into();
    }
    if v.is_infinite() {
        return if v > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let sci = format!("{v:.5e}");
    let (mant, exp) = sci.split_once('e').unwrap_or((&sci, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    let strip = |s: &str| -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_string()
        } else {
            s.to_string()
        }
    };
    if !(-4..6).contains(&exp) {
        format!("{}e{}{:02}", strip(mant), if exp < 0 { '-' } else { '+' }, exp.abs())
    } else {
        strip(&format!("{:.*}", (5 - exp) as usize, v))
    }
}

/// A time in seconds the way ffmpeg 8 prints timestamps: six decimals (more for values
/// below one, so that five significant digits remain), trailing zeros removed.
pub fn fmt_secs(val: f64) -> String {
    if val.is_nan() {
        return "nan".into();
    }
    let log = if val == 0.0 { f64::NEG_INFINITY } else { val.abs().log10().floor() };
    let precision = if log.is_finite() && log < 0.0 { (-log) as usize + 5 } else { 6 };
    let s = format!("{val:.precision$}");
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    }
}

/// `pts * time_base` formatted with [`fmt_secs`], `NOPTS` without a timestamp.
pub fn ts_str(pts: Option<i64>, tb: Rational) -> String {
    match pts {
        Some(p) => fmt_secs(ts_to_secs(p, tb)),
        None => "NOPTS".into(),
    }
}

fn pts_str(pts: Option<i64>) -> String {
    match pts {
        Some(p) => p.to_string(),
        None => "NOPTS".into(),
    }
}

/// Sum of absolute differences over the visible samples of plane `p` (8 or 16 bit).
fn plane_sad(a: &VideoFrame, b: &VideoFrame, p: usize) -> u64 {
    let rb = a.format.plane_row_bytes(p, a.width);
    let h = a.format.plane_height(p, a.height);
    let (pa, pb) = (&a.planes[p], &b.planes[p]);
    let wide = a.format.bytes_per_sample() == 2;
    (0..h)
        .into_par_iter()
        .map(|y| {
            let ra = &pa.data[y * pa.stride..y * pa.stride + rb];
            let rb_ = &pb.data[y * pb.stride..y * pb.stride + rb];
            if wide {
                ra.chunks_exact(2)
                    .zip(rb_.chunks_exact(2))
                    .map(|(u, v)| u16::from_le_bytes([u[0], u[1]]).abs_diff(u16::from_le_bytes([v[0], v[1]])) as u64)
                    .sum::<u64>()
            } else {
                ra.iter().zip(rb_.iter()).map(|(u, v)| u.abs_diff(*v) as u64).sum::<u64>()
            }
        })
        .sum()
}

/// Number of samples in the visible part of plane `p`.
fn plane_samples(f: &VideoFrame, p: usize) -> u64 {
    let rb = f.format.plane_row_bytes(p, f.width);
    (rb / f.format.bytes_per_sample().max(1) * f.format.plane_height(p, f.height)) as u64
}

fn same_shape(a: &VideoFrame, b: &VideoFrame) -> bool {
    a.format == b.format && a.width == b.width && a.height == b.height
}

// ---------------------------------------------------------------------------------------
// freezedetect
// ---------------------------------------------------------------------------------------

pub struct FreezeDetect {
    noise: f64,
    duration_us: i64,
    reference: Option<VideoFrame>,
    frozen: bool,
}

/// `0.001`, `-60dB`.
fn parse_noise(s: &str) -> Result<f64> {
    let t = s.trim();
    let lower = t.to_ascii_lowercase();
    if let Some(db) = lower.strip_suffix("db") {
        let v: f64 = db.trim().parse().map_err(|_| Error::arg(format!("freezedetect: invalid noise '{s}'")))?;
        return Ok(10f64.powf(v / 20.0));
    }
    crate::common::parse_num(t).map_err(|_| Error::arg(format!("freezedetect: invalid noise '{s}'")))
}

impl FreezeDetect {
    pub fn new(o: &Options) -> Result<FreezeDetect> {
        check_known("freezedetect", o, &["n", "noise", "d", "duration"])?;
        let noise = match opt(o, &["n", "noise"]) {
            Some(s) => parse_noise(s)?,
            None => 0.001,
        };
        if !(0.0..=1.0).contains(&noise) {
            return Err(Error::arg(format!("freezedetect: value {noise} for option 'noise' is out of range [0 - 1]")));
        }
        let d = opt_time(o, &["d", "duration"], 2.0)?;
        Ok(FreezeDetect { noise, duration_us: (d * 1e6).round() as i64, reference: None, frozen: false })
    }
}

impl VideoFilter for FreezeDetect {
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let comparable = self.reference.as_ref().is_some_and(|r| same_shape(r, &frame));
        let mut changed = true;
        if let (true, Some(r)) = (comparable, self.reference.as_ref()) {
            let n = frame.format.desc().planes as usize;
            let sad: u64 = (0..n).map(|p| plane_sad(r, &frame, p)).sum();
            let count: u64 = (0..n).map(|p| plane_samples(&frame, p)).sum();
            let mafd = sad as f64 / count.max(1) as f64 / (1u64 << frame.format.desc().depth) as f64;
            changed = mafd > self.noise;
            if let (Some(p), Some(rp)) = (frame.pts, r.pts) {
                // The time since the reference frame counts up to this frame, whether it
                // still matches or not: a freeze can start and end on the same frame.
                let elapsed = fffmpeg_core::rescale(p - rp, frame.time_base, Rational::MICROS);
                if !self.frozen && elapsed >= self.duration_us {
                    self.frozen = true;
                    let start = ts_str(Some(rp), frame.time_base);
                    flog::info("freezedetect", &format!("lavfi.freezedetect.freeze_start: {start}"));
                    meta_set(&mut frame.metadata, "lavfi.freezedetect.freeze_start", start);
                }
                if changed && self.frozen {
                    self.frozen = false;
                    let dur = ts_str(Some(p - rp), frame.time_base);
                    let end = ts_str(Some(p), frame.time_base);
                    flog::info("freezedetect", &format!("lavfi.freezedetect.freeze_duration: {dur}"));
                    flog::info("freezedetect", &format!("lavfi.freezedetect.freeze_end: {end}"));
                    meta_set(&mut frame.metadata, "lavfi.freezedetect.freeze_duration", dur);
                    meta_set(&mut frame.metadata, "lavfi.freezedetect.freeze_end", end);
                }
            }
        }
        if changed {
            self.frozen = false;
            self.reference = Some(VideoFrame { metadata: None, ..frame.clone() });
        }
        out.push(frame);
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// blackframe
// ---------------------------------------------------------------------------------------

pub struct BlackFrame {
    amount: i64,
    threshold: u8,
    frame: u64,
    last_keyframe: u64,
}

impl BlackFrame {
    pub fn new(o: &Options) -> Result<BlackFrame> {
        check_known("blackframe", o, &["amount", "threshold", "thresh"])?;
        Ok(BlackFrame {
            amount: opt_i64_range(o, &["amount"], 98, 0, 100)?,
            threshold: opt_i64_range(o, &["threshold", "thresh"], 32, 0, 255)? as u8,
            frame: 0,
            last_keyframe: 0,
        })
    }
}

pub fn pict_char(t: PictureType) -> char {
    match t {
        PictureType::I => 'I',
        PictureType::P => 'P',
        PictureType::B => 'B',
        PictureType::Unknown => '?',
    }
}

impl VideoFilter for BlackFrame {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(yuv8_gray())
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let (w, h) = (frame.width, frame.height);
        let p = &frame.planes[0];
        let th = self.threshold;
        let nblack: u64 = (0..h)
            .into_par_iter()
            .map(|y| p.data[y * p.stride..y * p.stride + w].iter().filter(|v| **v < th).count() as u64)
            .sum();
        if frame.key {
            self.last_keyframe = self.frame;
        }
        let pblack = (nblack * 100 / (w * h).max(1) as u64) as i64;
        if pblack >= self.amount {
            let t = frame.pts.map_or(-1.0, |p| ts_to_secs(p, frame.time_base));
            flog::info(
                "blackframe",
                &format!(
                    "frame:{} pblack:{} pts:{} t:{:.6} type:{} last_keyframe:{}",
                    self.frame,
                    pblack,
                    frame.pts.unwrap_or(-1),
                    t,
                    pict_char(frame.pict_type),
                    self.last_keyframe
                ),
            );
            meta_set(&mut frame.metadata, "lavfi.blackframe.pblack", pblack.to_string());
        }
        self.frame += 1;
        out.push(frame);
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// scdet
// ---------------------------------------------------------------------------------------

pub struct ScDet {
    threshold: f64,
    sc_pass: bool,
    prev: Option<VideoFrame>,
    prev_mafd: f64,
}

impl ScDet {
    pub fn new(o: &Options) -> Result<ScDet> {
        check_known("scdet", o, &["threshold", "t", "sc_pass", "s"])?;
        Ok(ScDet {
            threshold: opt_f64_range(o, &["threshold", "t"], 10.0, 0.0, 100.0)?,
            sc_pass: opt_bool(o, &["sc_pass", "s"], false)?,
            prev: None,
            prev_mafd: 0.0,
        })
    }
}

impl VideoFilter for ScDet {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(fmts(&[
            YUV8,
            &[PixelFormat::Gray8, PixelFormat::Rgb24, PixelFormat::Bgr24, PixelFormat::Rgba, PixelFormat::Bgra],
            &[PixelFormat::Yuv420p10le, PixelFormat::Yuv422p10le, PixelFormat::Yuv444p10le],
        ]))
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        // Planar YUV is judged by its luma, packed RGB by all its bytes.
        let mut score = 0.0;
        let mut mafd = 0.0;
        if let Some(prev) = self.prev.as_ref().filter(|p| same_shape(p, &frame)) {
            let sad = plane_sad(prev, &frame, 0);
            let count = plane_samples(&frame, 0);
            mafd = sad as f64 * 100.0 / count.max(1) as f64 / (1u64 << frame.format.desc().depth) as f64;
            let diff = (mafd - self.prev_mafd).abs();
            score = mafd.min(diff).clamp(0.0, 100.0);
            self.prev_mafd = mafd;
        }
        meta_set(&mut frame.metadata, "lavfi.scd.mafd", format!("{mafd:.3}"));
        meta_set(&mut frame.metadata, "lavfi.scd.score", format!("{score:.3}"));
        let hit = score >= self.threshold;
        if hit {
            let t = ts_str(frame.pts, frame.time_base);
            flog::info("scdet", &format!("lavfi.scd.score: {score:.3}, lavfi.scd.time: {t}"));
            meta_set(&mut frame.metadata, "lavfi.scd.time", t);
        }
        self.prev = Some(frame.clone());
        if hit || !self.sc_pass {
            out.push(frame);
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// vfrdet
// ---------------------------------------------------------------------------------------

#[derive(Default)]
pub struct VfrDet {
    prev_pts: Option<i64>,
    delta: Option<i64>,
    min_delta: i64,
    max_delta: i64,
    avg_delta: i64,
    vfr: u64,
    cfr: u64,
    configured: bool,
}

impl VfrDet {
    fn report(&self) -> String {
        let total = self.vfr + self.cfr;
        let mut s = format!("VFR:{:.6} ({}/{})", self.vfr as f64 / total as f64, self.vfr, self.cfr);
        if self.vfr > 0 {
            s.push_str(&format!(
                " min: {} max: {} avg: {}",
                self.min_delta,
                self.max_delta,
                self.avg_delta / self.vfr as i64
            ));
        }
        s
    }
}

impl VideoFilter for VfrDet {
    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        if !self.configured {
            // The reference reports once for the instance it creates while probing the
            // graph and once for the real one; keep both lines.
            flog::info("vfrdet", "VFR:nan (0/0)");
        }
        self.configured = true;
        Ok(input.clone())
    }
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        if let (Some(p), Some(prev)) = (frame.pts, self.prev_pts) {
            let delta = p - prev;
            let cur = *self.delta.get_or_insert(delta);
            if cur != delta {
                self.vfr += 1;
                self.delta = Some(delta);
                self.min_delta = if self.vfr == 1 { delta.min(cur) } else { self.min_delta.min(delta) };
                self.max_delta = if self.vfr == 1 { delta.max(cur) } else { self.max_delta.max(delta) };
                self.avg_delta += delta;
            } else {
                self.cfr += 1;
            }
        }
        self.prev_pts = frame.pts.or(self.prev_pts);
        out.push(frame);
        Ok(())
    }
}

impl Drop for VfrDet {
    fn drop(&mut self) {
        if self.configured {
            flog::info("vfrdet", &self.report());
        }
    }
}

// ---------------------------------------------------------------------------------------
// bbox
// ---------------------------------------------------------------------------------------

pub struct BBox {
    min_val: u32,
    n: u64,
}

impl BBox {
    pub fn new(o: &Options) -> Result<BBox> {
        check_known("bbox", o, &["min_val"])?;
        Ok(BBox { min_val: opt_i64_range(o, &["min_val"], 16, 0, 65535)? as u32, n: 0 })
    }
}

impl VideoFilter for BBox {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(yuv8_gray())
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let (w, h) = (frame.width, frame.height);
        let p = &frame.planes[0];
        let mv = self.min_val;
        // Per row: first and last column above the threshold.
        let rows: Vec<Option<(usize, usize)>> = (0..h)
            .into_par_iter()
            .map(|y| {
                let r = &p.data[y * p.stride..y * p.stride + w];
                let first = r.iter().position(|v| *v as u32 > mv)?;
                let last = r.iter().rposition(|v| *v as u32 > mv)?;
                Some((first, last))
            })
            .collect();
        let mut line =
            format!("n:{} pts:{} pts_time:{}", self.n, pts_str(frame.pts), ts_str(frame.pts, frame.time_base));
        let y1 = rows.iter().position(|r| r.is_some());
        let y2 = rows.iter().rposition(|r| r.is_some());
        if let (Some(y1), Some(y2)) = (y1, y2) {
            let x1 = rows.iter().flatten().map(|r| r.0).min().unwrap_or(0);
            let x2 = rows.iter().flatten().map(|r| r.1).max().unwrap_or(0);
            let (bw, bh) = (x2 - x1 + 1, y2 - y1 + 1);
            for (k, v) in [("x1", x1), ("x2", x2), ("y1", y1), ("y2", y2), ("w", bw), ("h", bh)] {
                meta_set(&mut frame.metadata, &format!("lavfi.bbox.{k}"), v.to_string());
            }
            line.push_str(&format!(
                " x1:{x1} x2:{x2} y1:{y1} y2:{y2} w:{bw} h:{bh} crop={bw}:{bh}:{x1}:{y1} drawbox={x1}:{y1}:{bw}:{bh}"
            ));
        }
        flog::info("bbox", &line);
        self.n += 1;
        out.push(frame);
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// idet
// ---------------------------------------------------------------------------------------

const PRECISION: u64 = 1 << 20;
const HIST_SIZE: usize = 4;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FieldType {
    Tff = 0,
    Bff = 1,
    Progressive = 2,
    Undetermined = 3,
}

impl FieldType {
    fn name(self) -> &'static str {
        match self {
            FieldType::Tff => "tff",
            FieldType::Bff => "bff",
            FieldType::Progressive => "progressive",
            FieldType::Undetermined => "undetermined",
        }
    }
}

pub struct Idet {
    intl_thres: f32,
    prog_thres: f32,
    rep_thres: f32,
    decay: u64,
    prev: Option<VideoFrame>,
    cur: Option<VideoFrame>,
    last_type: FieldType,
    history: [FieldType; HIST_SIZE],
    repeats: [u64; 3],
    prestat: [u64; 4],
    poststat: [u64; 4],
    total_repeats: [u64; 3],
    total_prestat: [u64; 4],
    total_poststat: [u64; 4],
    configured: bool,
}

/// `sum |a + c - 2 b|` over a row.
#[inline]
fn idet_line(a: &[u8], b: &[u8], c: &[u8]) -> u64 {
    let mut s = 0u64;
    for ((x, y), z) in a.iter().zip(b.iter()).zip(c.iter()) {
        s += (*x as i32 + *z as i32 - 2 * *y as i32).unsigned_abs() as u64;
    }
    s
}

/// A fixed-point statistic with two decimals, rounded.
fn fixed2(v: u64) -> String {
    let hundredths = (v * 100 + PRECISION / 2) / PRECISION;
    format!("{}.{:02}", hundredths / 100, hundredths % 100)
}

fn rescale_rnd(a: u64, b: u64, c: u64) -> u64 {
    ((a as u128 * b as u128 + c as u128 / 2) / c as u128) as u64
}

impl Idet {
    pub fn new(o: &Options) -> Result<Idet> {
        check_known("idet", o, &["intl_thres", "prog_thres", "rep_thres", "half_life", "analyze_interlaced_flag"])?;
        let half_life = opt_f64_range(o, &["half_life"], 0.0, -1.0, i32::MAX as f64)?;
        if opt_i64_range(o, &["analyze_interlaced_flag"], 0, 0, i32::MAX as i64)? != 0 {
            return Err(Error::unsupported(
                "idet: analyze_interlaced_flag needs the decoder's interlaced flag, which frames do not carry here",
            ));
        }
        let decay =
            if half_life > 0.0 { (PRECISION as f64 * (-1.0 / half_life).exp2()).round() as u64 } else { PRECISION };
        Ok(Idet {
            intl_thres: opt_f64_range(o, &["intl_thres"], 1.04, -1.0, f32::MAX as f64)? as f32,
            prog_thres: opt_f64_range(o, &["prog_thres"], 1.5, -1.0, f32::MAX as f64)? as f32,
            rep_thres: opt_f64_range(o, &["rep_thres"], 3.0, -1.0, f32::MAX as f64)? as f32,
            decay,
            prev: None,
            cur: None,
            last_type: FieldType::Undetermined,
            history: [FieldType::Undetermined; HIST_SIZE],
            repeats: [0; 3],
            prestat: [0; 4],
            poststat: [0; 4],
            total_repeats: [0; 3],
            total_prestat: [0; 4],
            total_poststat: [0; 4],
            configured: false,
        })
    }

    fn summary(&self) -> String {
        format!(
            "Repeated Fields: Neither:{:6} Top:{:6} Bottom:{:6}\nSingle frame detection: TFF:{:6} BFF:{:6} Progressive:{:6} Undetermined:{:6}\nMulti frame detection: TFF:{:6} BFF:{:6} Progressive:{:6} Undetermined:{:6}",
            self.total_repeats[0],
            self.total_repeats[1],
            self.total_repeats[2],
            self.total_prestat[0],
            self.total_prestat[1],
            self.total_prestat[2],
            self.total_prestat[3],
            self.total_poststat[0],
            self.total_poststat[1],
            self.total_poststat[2],
            self.total_poststat[3],
        )
    }

    /// Classify `cur` from its neighbours and attach the metadata.
    fn analyse(&mut self, prev: &VideoFrame, cur: &mut VideoFrame, next: &VideoFrame) {
        let fmt = cur.format;
        let n = fmt.desc().planes as usize;
        let mut alpha = [0u64; 2];
        let mut gamma = [0u64; 2];
        let mut delta = 0u64;
        for p in 0..n.min(3) {
            let w = fmt.plane_width(p, cur.width);
            let h = fmt.plane_height(p, cur.height);
            if h < 5 {
                continue;
            }
            let (pp, cp, np) = (&prev.planes[p], &cur.planes[p], &next.planes[p]);
            fn row(pl: &fffmpeg_core::Plane, y: usize, w: usize) -> &[u8] {
                &pl.data[y * pl.stride..y * pl.stride + w]
            }
            let sums: Vec<[u64; 5]> = (2..h - 2)
                .into_par_iter()
                .map(|y| {
                    let (above, below) = (row(cp, y - 1, w), row(cp, y + 1, w));
                    let mut s = [0u64; 5];
                    s[y & 1] = idet_line(above, row(pp, y, w), below);
                    s[(y ^ 1) & 1] += idet_line(above, row(np, y, w), below);
                    s[2] = idet_line(above, row(cp, y, w), below);
                    s[3 + ((y ^ 1) & 1)] = idet_line(row(cp, y, w), row(pp, y, w), row(cp, y, w));
                    s
                })
                .collect();
            for s in sums {
                alpha[0] += s[0];
                alpha[1] += s[1];
                delta += s[2];
                gamma[0] += s[3];
                gamma[1] += s[4];
            }
        }
        let (a0, a1, d) = (alpha[0] as f32, alpha[1] as f32, delta as f32);
        let ty = if a0 > self.intl_thres * a1 {
            FieldType::Tff
        } else if a1 > self.intl_thres * a0 {
            FieldType::Bff
        } else if a1 > self.prog_thres * d {
            FieldType::Progressive
        } else {
            FieldType::Undetermined
        };
        let (g0, g1) = (gamma[0] as f32, gamma[1] as f32);
        let repeat = if g0 > self.rep_thres * g1 {
            1
        } else if g1 > self.rep_thres * g0 {
            2
        } else {
            0
        };
        self.history.copy_within(0..HIST_SIZE - 1, 1);
        self.history[0] = ty;
        let mut best = FieldType::Undetermined;
        let mut matches = 0;
        for h in self.history {
            if h != FieldType::Undetermined {
                if best == FieldType::Undetermined {
                    best = h;
                }
                if h == best {
                    matches += 1;
                } else {
                    matches = 0;
                    break;
                }
            }
        }
        if self.last_type == FieldType::Undetermined {
            if matches > 0 {
                self.last_type = best;
            }
        } else if matches > 2 {
            self.last_type = best;
        }
        for v in self.repeats.iter_mut() {
            *v = rescale_rnd(*v, self.decay, PRECISION);
        }
        for v in self.prestat.iter_mut().chain(self.poststat.iter_mut()) {
            *v = rescale_rnd(*v, self.decay, PRECISION);
        }
        self.total_repeats[repeat] += 1;
        self.repeats[repeat] += PRECISION;
        self.total_prestat[ty as usize] += 1;
        self.prestat[ty as usize] += PRECISION;
        self.total_poststat[self.last_type as usize] += 1;
        self.poststat[self.last_type as usize] += PRECISION;

        let m = &mut cur.metadata;
        meta_set(m, "lavfi.idet.repeated.current_frame", ["neither", "top", "bottom"][repeat]);
        meta_set(m, "lavfi.idet.repeated.neither", fixed2(self.repeats[0]));
        meta_set(m, "lavfi.idet.repeated.top", fixed2(self.repeats[1]));
        meta_set(m, "lavfi.idet.repeated.bottom", fixed2(self.repeats[2]));
        meta_set(m, "lavfi.idet.single.current_frame", ty.name());
        for (i, k) in ["tff", "bff", "progressive", "undetermined"].iter().enumerate() {
            meta_set(m, &format!("lavfi.idet.single.{k}"), fixed2(self.prestat[i]));
        }
        meta_set(m, "lavfi.idet.multiple.current_frame", self.last_type.name());
        for (i, k) in ["tff", "bff", "progressive", "undetermined"].iter().enumerate() {
            meta_set(m, &format!("lavfi.idet.multiple.{k}"), fixed2(self.poststat[i]));
        }
    }

    fn step(&mut self, next: Option<VideoFrame>, out: &mut Vec<VideoFrame>) {
        let Some(mut cur) = self.cur.take() else {
            self.cur = next;
            return;
        };
        let prev = self.prev.take().filter(|p| same_shape(p, &cur)).unwrap_or_else(|| cur.clone());
        match &next {
            Some(n) if same_shape(n, &cur) => {
                let n = n.clone();
                self.analyse(&prev, &mut cur, &n)
            }
            _ => {
                let n = cur.clone();
                self.analyse(&prev, &mut cur, &n)
            }
        }
        out.push(cur.clone());
        cur.metadata = None;
        self.prev = Some(cur);
        self.cur = next;
    }
}

impl VideoFilter for Idet {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(yuv8_gray())
    }
    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        if !self.configured {
            // As with `vfrdet`: the reference prints an all-zero summary first.
            flog::info("idet", &self.summary());
        }
        self.configured = true;
        Ok(input.clone())
    }
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        self.step(Some(frame), out);
        Ok(())
    }
    fn flush(&mut self, out: &mut Vec<VideoFrame>) -> Result<()> {
        self.step(None, out);
        Ok(())
    }
}

impl Drop for Idet {
    fn drop(&mut self) {
        if self.configured {
            flog::info("idet", &self.summary());
        }
    }
}

// ---------------------------------------------------------------------------------------
// signalstats
// ---------------------------------------------------------------------------------------

const STAT_TOUT: i64 = 1;
const STAT_VREP: i64 = 2;
const STAT_BRNG: i64 = 4;

pub struct SignalStats {
    stat: i64,
    out: i64,
    color: Rgba,
    prev: Option<VideoFrame>,
}

impl SignalStats {
    pub fn new(o: &Options) -> Result<SignalStats> {
        check_known("signalstats", o, &["stat", "out", "c", "color"])?;
        let names = [("tout", STAT_TOUT), ("vrep", STAT_VREP), ("brng", STAT_BRNG)];
        let mut stat = opt_flags(o, &["stat"], &names, 0)?;
        let out = opt_enum(o, &["out"], &[("tout", 0), ("vrep", 1), ("brng", 2)], -1).or_else(|e| {
            if opt(o, &["out"]).map(str::trim) == Some("-1") {
                Ok(-1)
            } else {
                Err(e)
            }
        })?;
        if out >= 0 {
            stat |= 1 << out;
        }
        let color = Rgba::parse(opt(o, &["c", "color"]).unwrap_or("yellow"))?;
        Ok(SignalStats { stat, out, color, prev: None })
    }
}

struct Hist {
    min: i64,
    low: i64,
    high: i64,
    max: i64,
    total: u64,
}

fn hist_stats(h: &[u64], count: u64) -> Hist {
    let lowp = (count as f64 * 10.0 / 100.0).round_ties_even() as u64;
    let highp = (count as f64 * 90.0 / 100.0).round_ties_even() as u64;
    let mut r = Hist { min: -1, low: -1, high: -1, max: -1, total: 0 };
    let mut acc = 0u64;
    for (v, &c) in h.iter().enumerate() {
        if r.min < 0 && c > 0 {
            r.min = v as i64;
        }
        if c > 0 {
            r.max = v as i64;
        }
        r.total += c * v as u64;
        acc += c;
        if r.low == -1 && acc >= lowp {
            r.low = v as i64;
        }
        if r.high == -1 && acc >= highp {
            r.high = v as i64;
        }
    }
    r
}

#[inline]
fn tout_outlier(x: i32, y: i32, z: i32) -> bool {
    ((x - y).abs() + (z - y).abs()) / 2 - (z - x).abs() > 4
}

impl VideoFilter for SignalStats {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(YUV8.to_vec())
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let fmt = frame.format;
        let (w, h) = (frame.width, frame.height);
        let (cw, ch) = (fmt.plane_width(1, w), fmt.plane_height(1, h));
        let (hs, vs) = (fmt.desc().log2_cw as usize, fmt.desc().log2_ch as usize);
        let (fs, cfs) = ((w * h) as u64, (cw * ch) as u64);
        let prev = self.prev.take().filter(|p| same_shape(p, &frame));
        let (py, pu, pv) = (&frame.planes[0], &frame.planes[1], &frame.planes[2]);

        let mut hy = [0u64; 256];
        let mut masky = 0u8;
        for y in 0..h {
            for v in &py.data[y * py.stride..y * py.stride + w] {
                hy[*v as usize] += 1;
                masky |= *v;
            }
        }
        let mut hu = [0u64; 256];
        let mut hv = [0u64; 256];
        let mut hsat = vec![0u64; 256];
        let mut hhue = vec![0u64; 360];
        let (mut masku, mut maskv) = (0u8, 0u8);
        let (mut totsat, mut tothue) = (0u64, 0u64);
        for y in 0..ch {
            let ru = &pu.data[y * pu.stride..y * pu.stride + cw];
            let rv = &pv.data[y * pv.stride..y * pv.stride + cw];
            for (u, v) in ru.iter().zip(rv.iter()) {
                hu[*u as usize] += 1;
                hv[*v as usize] += 1;
                masku |= *u;
                maskv |= *v;
                let (du, dv) = (*u as f32 - 128.0, *v as f32 - 128.0);
                let sat = du.hypot(dv) as usize;
                let hue = ((du as f64).atan2(dv as f64) * (180.0 / std::f64::consts::PI) + 180.0).floor() as i64;
                // 360 degrees wraps to 0.
                let hue = hue.rem_euclid(360) as usize;
                hsat[sat.min(255)] += 1;
                hhue[hue] += 1;
                totsat += sat as u64;
                tothue += hue as u64;
            }
        }
        let sy = hist_stats(&hy, fs);
        let su = hist_stats(&hu, cfs);
        let sv = hist_stats(&hv, cfs);
        let ssat = hist_stats(&hsat, cfs);
        let mut medhue = -1i64;
        let mut acc = 0u64;
        for (v, &c) in hhue.iter().enumerate() {
            acc += c;
            if medhue == -1 && acc > cfs / 2 {
                medhue = v as i64;
            }
        }
        let dif = |p: usize, n: u64| -> f64 {
            match &prev {
                Some(pf) => plane_sad(pf, &frame, p) as f64 / n.max(1) as f64,
                None => 0.0,
            }
        };
        let (dy, du, dv) = (dif(0, fs), dif(1, cfs), dif(2, cfs));

        // Optional per-pixel tests; each yields a mask of luma positions.
        let mut tout_mask: Vec<(usize, usize)> = Vec::new();
        let mut vrep_rows: Vec<usize> = Vec::new();
        let mut brng_mask: Vec<(usize, usize)> = Vec::new();
        let lum = |x: usize, y: usize| py.data[y * py.stride + x] as i32;
        if self.stat & STAT_TOUT != 0 {
            for y in 1..h.saturating_sub(1) {
                for x in 1..w.saturating_sub(1) {
                    let f3 = |j: usize| {
                        (0..3).all(|i| tout_outlier(lum(x + i - 1, y - j), lum(x + i - 1, y), lum(x + i - 1, y + j)))
                    };
                    let hit = if y >= 2 && y + 2 < h { f3(2) && f3(1) } else { f3(1) };
                    if hit {
                        tout_mask.push((x, y));
                    }
                }
            }
        }
        if self.stat & STAT_VREP != 0 {
            for y in 4..h {
                let a = &py.data[(y - 4) * py.stride..(y - 4) * py.stride + w];
                let b = &py.data[y * py.stride..y * py.stride + w];
                let tot: u64 = a.iter().zip(b.iter()).map(|(p, q)| p.abs_diff(*q) as u64).sum();
                if tot < w as u64 {
                    vrep_rows.push(y);
                }
            }
        }
        if self.stat & STAT_BRNG != 0 {
            for y in 0..h {
                for x in 0..w {
                    let l = lum(x, y);
                    let u = pu.data[(y >> vs) * pu.stride + (x >> hs)];
                    let v = pv.data[(y >> vs) * pv.stride + (x >> hs)];
                    if !(16..=235).contains(&l) || !(16..=240).contains(&u) || !(16..=240).contains(&v) {
                        brng_mask.push((x, y));
                    }
                }
            }
        }
        let tout = tout_mask.len() as f64 / fs as f64;
        let vrep = (vrep_rows.len() * w) as f64 / fs as f64;
        let brng = brng_mask.len() as f64 / fs as f64;

        let m = &mut frame.metadata;
        let mut set = |k: &str, v: String| meta_set(m, &format!("lavfi.signalstats.{k}"), v);
        for (c, s, n) in [("Y", &sy, fs), ("U", &su, cfs), ("V", &sv, cfs)] {
            set(&format!("{c}MIN"), s.min.to_string());
            set(&format!("{c}LOW"), s.low.to_string());
            set(&format!("{c}AVG"), fmt_g(s.total as f64 / n.max(1) as f64));
            set(&format!("{c}HIGH"), s.high.to_string());
            set(&format!("{c}MAX"), s.max.to_string());
        }
        set("SATMIN", ssat.min.to_string());
        set("SATLOW", ssat.low.to_string());
        set("SATAVG", fmt_g(totsat as f64 / cfs.max(1) as f64));
        set("SATHIGH", ssat.high.to_string());
        set("SATMAX", ssat.max.to_string());
        set("HUEMED", medhue.to_string());
        set("HUEAVG", fmt_g(tothue as f64 / cfs.max(1) as f64));
        set("YDIF", fmt_g(dy));
        set("UDIF", fmt_g(du));
        set("VDIF", fmt_g(dv));
        set("YBITDEPTH", masky.count_ones().to_string());
        set("UBITDEPTH", masku.count_ones().to_string());
        set("VBITDEPTH", maskv.count_ones().to_string());
        if self.stat & STAT_TOUT != 0 {
            set("TOUT", fmt_g(tout));
        }
        if self.stat & STAT_VREP != 0 {
            set("VREP", fmt_g(vrep));
        }
        if self.stat & STAT_BRNG != 0 {
            set("BRNG", fmt_g(brng));
        }

        // The statistics describe the frame as it came in: keep it for the next
        // difference before any highlighting.
        self.prev = Some(VideoFrame { metadata: None, ..frame.clone() });
        if self.out >= 0 {
            // The highlight colour is converted with the classic 8-bit integer matrix.
            let (r, g, b) = (self.color.r as i32, self.color.g as i32, self.color.b as i32);
            let yuv = [
                (((66 * r + 129 * g + 25 * b + 128) >> 8) + 16) as u8,
                (((-38 * r - 74 * g + 112 * b + 128) >> 8) + 128) as u8,
                (((112 * r - 94 * g - 18 * b + 128) >> 8) + 128) as u8,
            ];
            let mut burn = |x: usize, y: usize| {
                let (sy, su, sv) = (frame.planes[0].stride, frame.planes[1].stride, frame.planes[2].stride);
                frame.planes[0].data[y * sy + x] = yuv[0];
                frame.planes[1].data[(y >> vs) * su + (x >> hs)] = yuv[1];
                frame.planes[2].data[(y >> vs) * sv + (x >> hs)] = yuv[2];
            };
            match self.out {
                0 => tout_mask.iter().for_each(|&(x, y)| burn(x, y)),
                1 => vrep_rows.iter().for_each(|&y| (0..w).for_each(|x| burn(x, y))),
                _ => brng_mask.iter().for_each(|&(x, y)| burn(x, y)),
            }
        }
        out.push(frame);
        Ok(())
    }
}

pub fn register(reg: &mut fffmpeg_core::Registry) {
    use crate::common::add;
    fn mk<T: VideoFilter + 'static>(r: Result<T>) -> Result<Box<dyn Filter>> {
        Ok(wrap(r?))
    }
    add(reg, "freezedetect", "Detects frozen video input.", &["n", "d"], |o| mk(FreezeDetect::new(o)));
    add(reg, "blackframe", "Detect frames that are (almost) black.", &["amount", "threshold"], |o| {
        mk(BlackFrame::new(o))
    });
    add(reg, "scdet", "Detect video scene change", &["threshold", "sc_pass"], |o| mk(ScDet::new(o)));
    add(reg, "vfrdet", "Variable frame rate detect filter.", &[], |o| {
        check_known("vfrdet", o, &[])?;
        Ok(wrap(VfrDet::default()))
    });
    add(reg, "bbox", "Compute bounding box for each frame.", &["min_val"], |o| mk(BBox::new(o)));
    add(
        reg,
        "idet",
        "Interlace detect Filter.",
        &["intl_thres", "prog_thres", "rep_thres", "half_life", "analyze_interlaced_flag"],
        |o| mk(Idet::new(o)),
    );
    add(reg, "signalstats", "Generate statistics from video analysis.", &["stat", "out", "c"], |o| {
        mk(SignalStats::new(o))
    });
    let _ = RGB8;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    fn meta<'a>(f: &'a VideoFrame, key: &str) -> Option<&'a str> {
        f.metadata.as_ref().and_then(|m| m.get(key))
    }

    fn timed(mut f: VideoFrame, i: i64, tb: Rational) -> VideoFrame {
        f.pts = Some(i);
        f.time_base = tb;
        f
    }

    #[test]
    fn number_formats() {
        assert_eq!(fmt_secs(1.0), "1");
        assert_eq!(fmt_secs(2.1), "2.1");
        assert_eq!(fmt_secs(4.023203125), "4.023203");
        assert_eq!(fmt_secs(0.04), "0.04");
        assert_eq!(fmt_secs(0.0), "0");
        assert_eq!(fmt_g(125.0742), "125.074");
        assert_eq!(fmt_g(4.77431e-05), "4.77431e-05");
        assert_eq!(fixed2(PRECISION * 4 + PRECISION / 8), "4.13");
        assert_eq!(fixed2(PRECISION * 2 - 1), "2.00");
    }

    #[test]
    fn freezedetect_reports_start_and_end() {
        // Frames 10..=30 are identical: start 1, reported at 2 s; end at 3.1 s.
        let tb = Rational::new(1, 10);
        let frames: Vec<VideoFrame> = (0..40)
            .map(|i| {
                let v = if (10..=30).contains(&i) { 100 } else { (i * 37 % 200) as u8 };
                timed(solid(PixelFormat::Yuv420p, 32, 16, &[v, 128, 128]), i, tb)
            })
            .collect();
        let out = run_ok("freezedetect", "n=-60dB:d=1", frames);
        assert_eq!(out.len(), 40);
        assert_eq!(meta(&out[20], "lavfi.freezedetect.freeze_start"), Some("1"));
        assert_eq!(meta(&out[31], "lavfi.freezedetect.freeze_duration"), Some("2.1"));
        assert_eq!(meta(&out[31], "lavfi.freezedetect.freeze_end"), Some("3.1"));
        assert!(out.iter().enumerate().all(|(i, f)| i == 20 || i == 31 || f.metadata.is_none()));
    }

    #[test]
    fn freezedetect_start_and_end_on_the_changing_frame() {
        // 13 equal frames at 25 fps and d=0.5: the 0.5 s are reached only by the frame
        // that ends the freeze, which then carries all three keys.
        let tb = Rational::new(1, 25);
        let frames: Vec<VideoFrame> = (0..20)
            .map(|i| {
                timed(solid(PixelFormat::Yuv420p, 32, 16, &[if i < 13 { 50 } else { 60 + i as u8 }, 128, 128]), i, tb)
            })
            .collect();
        let out = run_ok("freezedetect", "d=0.5", frames);
        assert_eq!(meta(&out[13], "lavfi.freezedetect.freeze_start"), Some("0"));
        assert_eq!(meta(&out[13], "lavfi.freezedetect.freeze_duration"), Some("0.52"));
        assert_eq!(meta(&out[13], "lavfi.freezedetect.freeze_end"), Some("0.52"));
        assert_eq!(out.iter().filter(|f| f.metadata.is_some()).count(), 1);
    }

    #[test]
    fn freezedetect_noise_is_relative_to_all_planes() {
        // One level on every luma sample of 4:2:0 is 1/1.5/256 = 0.002604.
        let tb = Rational::new(1, 10);
        let mk = || -> Vec<VideoFrame> {
            (0..30)
                .map(|i| timed(solid(PixelFormat::Yuv420p, 32, 16, &[100 + (i % 2) as u8, 128, 128]), i, tb))
                .collect()
        };
        let hits = |args: &str| run_ok("freezedetect", args, mk()).iter().filter(|f| f.metadata.is_some()).count();
        assert_eq!(hits("n=0.0026:d=1"), 0);
        assert_eq!(hits("n=0.00261:d=1"), 1);
    }

    #[test]
    fn blackframe_and_bbox() {
        let mut f = solid(PixelFormat::Yuv420p, 64, 48, &[16, 128, 128]);
        let out = run_ok("blackframe", "", vec![f.clone()]);
        assert_eq!(meta(&out[0], "lavfi.blackframe.pblack"), Some("100"));
        for y in 10..20 {
            for x in 8..40 {
                f.planes[0].data[y * 64 + x] = 200;
            }
        }
        let out = run_ok("blackframe", "", vec![f.clone()]);
        assert!(out[0].metadata.is_none());
        let out = run_ok("blackframe", "amount=80", vec![f.clone()]);
        assert_eq!(meta(&out[0], "lavfi.blackframe.pblack"), Some("89"));
        let out = run_ok("bbox", "", vec![f]);
        for (k, v) in [("x1", "8"), ("x2", "39"), ("y1", "10"), ("y2", "19"), ("w", "32"), ("h", "10")] {
            assert_eq!(meta(&out[0], &format!("lavfi.bbox.{k}")), Some(v));
        }
    }

    #[test]
    fn scdet_scores() {
        let tb = Rational::new(1, 25);
        let vals = [50u8, 50, 50, 150, 150, 150];
        let frames: Vec<VideoFrame> = vals
            .iter()
            .enumerate()
            .map(|(i, v)| timed(solid(PixelFormat::Yuv420p, 32, 16, &[*v, 128, 128]), i as i64, tb))
            .collect();
        let out = run_ok("scdet", "", frames.clone());
        assert_eq!(meta(&out[0], "lavfi.scd.score"), Some("0.000"));
        assert_eq!(meta(&out[3], "lavfi.scd.mafd"), Some("39.062"));
        assert_eq!(meta(&out[3], "lavfi.scd.score"), Some("39.062"));
        assert_eq!(meta(&out[3], "lavfi.scd.time"), Some("0.12"));
        assert_eq!(meta(&out[4], "lavfi.scd.time"), None);
        assert_eq!(run_ok("scdet", "s=1", frames).len(), 1);
    }

    #[test]
    fn vfrdet_counts() {
        let mut v = VfrDet::default();
        let mut out = Vec::new();
        for p in [0, 1, 2, 4, 5, 6] {
            let mut f = solid(PixelFormat::Yuv420p, 8, 8, &[0, 0, 0]);
            f.pts = Some(p);
            v.filter(f, &mut out).unwrap();
        }
        assert_eq!(v.report(), "VFR:0.400000 (2/3) min: 1 max: 2 avg: 1");
    }

    #[test]
    fn idet_detects_combing() {
        // Fields from two different moments woven together: strong combing with the top
        // field first in time.
        let tb = Rational::new(1, 25);
        let frames: Vec<VideoFrame> = (0..8)
            .map(|i| {
                let mut f = VideoFrame::new(PixelFormat::Gray8, 64, 48);
                for y in 0..48 {
                    let t = 2 * i + (y & 1);
                    for x in 0..64 {
                        f.planes[0].data[y * 64 + x] = if (x + 3 * t) % 16 < 8 { 40 } else { 200 };
                    }
                }
                timed(f, i as i64, tb)
            })
            .collect();
        let out = run_ok("idet", "", frames);
        assert_eq!(out.len(), 8);
        assert_eq!(meta(&out[4], "lavfi.idet.single.current_frame"), Some("tff"));
        assert_eq!(meta(&out[7], "lavfi.idet.multiple.current_frame"), Some("tff"));
        assert_eq!(meta(&out[7], "lavfi.idet.repeated.neither").map(|s| s.ends_with(".00")), Some(true));
        // Flat frames: undetermined.
        let flat: Vec<VideoFrame> =
            (0..3).map(|i| timed(solid(PixelFormat::Yuv420p, 32, 16, &[80, 128, 128]), i, tb)).collect();
        let out = run_ok("idet", "half_life=5", flat);
        assert_eq!(meta(&out[2], "lavfi.idet.single.current_frame"), Some("undetermined"));
        assert_eq!(meta(&out[2], "lavfi.idet.single.undetermined"), Some("2.63"));
    }

    #[test]
    fn signalstats_hue_wraps_at_360_degrees() {
        // U = 128 with V below 128 is exactly 360 degrees, which ffmpeg reports as 0.
        let f = solid(PixelFormat::Yuv444p, 16, 16, &[128, 128, 100]);
        let out = run_ok("signalstats", "", vec![f]);
        assert_eq!(meta(&out[0], "lavfi.signalstats.HUEMED"), Some("0"));
        assert_eq!(meta(&out[0], "lavfi.signalstats.HUEAVG"), Some("0"));
    }

    #[test]
    fn signalstats_keys_and_values() {
        // color=0x102030 in ffmpeg: Y 41, U 137, V 120.
        let f = solid(PixelFormat::Yuv420p, 16, 16, &[41, 137, 120]);
        let out = run_ok("signalstats", "", vec![f.clone(), f]);
        let m = out[1].metadata.as_ref().unwrap();
        let keys: Vec<&str> = m.iter().map(|(k, _)| k).collect();
        assert_eq!(keys.len(), 28);
        assert_eq!(keys[0], "lavfi.signalstats.YMIN");
        assert_eq!(keys[27], "lavfi.signalstats.VBITDEPTH");
        for (k, v) in [
            ("YMIN", "41"),
            ("YAVG", "41"),
            ("UMAX", "137"),
            ("SATAVG", "12"),
            ("HUEMED", "311"),
            ("HUEAVG", "311"),
            ("YDIF", "0"),
            ("YBITDEPTH", "3"),
            ("UBITDEPTH", "3"),
            ("VBITDEPTH", "4"),
        ] {
            assert_eq!(meta(&out[1], &format!("lavfi.signalstats.{k}")), Some(v), "{k}");
        }
        let f = solid(PixelFormat::Yuv420p, 16, 16, &[250, 128, 128]);
        let out = run_ok("signalstats", "stat=brng+vrep", vec![f]);
        assert_eq!(meta(&out[0], "lavfi.signalstats.BRNG"), Some("1"));
        assert_eq!(meta(&out[0], "lavfi.signalstats.VREP"), Some("0.75"));
    }
}
