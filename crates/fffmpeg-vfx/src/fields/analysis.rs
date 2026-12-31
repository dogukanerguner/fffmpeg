//! Pass-through analysis filters: `showinfo`, `blackdetect`, `cropdetect`.
//!
//! Each filter builds its log line with a plain function / method (unit-testable) and
//! prints it through `fffmpeg_core::flog` (`[Parsed_<name>_<n> @ 0x…]` prefix, `-loglevel`).
use crate::common::{
    by_depth, check_known, fmts, opt_bool, opt_f64_range, opt_i64_range, peak, yuv8_gray, Sample, VideoFilter,
    GRAY_DEEP, YUV10, YUV12, YUVA10, YUVA12,
};
use fffmpeg_core::flog;
use fffmpeg_core::frame::meta_set;
use fffmpeg_core::rational::ts_to_secs;
use fffmpeg_core::{ColorRange, LinkInfo, Options, PictureType, PixelFormat, PixelKind, Rational, Result, VideoFrame};
use rayon::prelude::*;

/// C's `%.6g`.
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

/// Seconds as ffmpeg 8 prints timestamps (`pts_time:`, `lavfi.black_start`, ...): six
/// decimals — five more than the leading zeros for values below one — with trailing zeros
/// removed: `0`, `0.04`, `4.023203`, `0.0333667`, `12345.712279`.
pub fn time_str(v: f64) -> String {
    if v.is_nan() {
        return "nan".into();
    }
    if v.is_infinite() {
        return if v > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let precision = if v != 0.0 {
        let log = v.abs().log10().floor();
        if log < 0.0 {
            ((-log) as usize + 5).min(60)
        } else {
            6
        }
    } else {
        6
    };
    let s = format!("{v:.precision$}");
    let s = if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.') } else { &s };
    if s == "-0" {
        "0".into()
    } else {
        s.to_string()
    }
}

/// ffmpeg's `av_ts2timestr`: seconds, or `NOPTS`.
fn ts_time(ts: Option<i64>, tb: Rational) -> String {
    match ts {
        Some(t) => time_str(ts_to_secs(t, tb)),
        None => "NOPTS".into(),
    }
}

/// Adler-32 running update (ffmpeg's `av_adler32_update`; showinfo starts from 0).
pub fn adler32_update(adler: u32, data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let (mut s1, mut s2) = (adler & 0xffff, adler >> 16);
    for chunk in data.chunks(5552) {
        for &b in chunk {
            s1 += b as u32;
            s2 += s1;
        }
        s1 %= MOD;
        s2 %= MOD;
    }
    (s2 << 16) | s1
}

// ---------------------------------------------------------------------------------------
// showinfo
// ---------------------------------------------------------------------------------------

fn primaries_name(c: u8) -> &'static str {
    match c {
        1 => "bt709",
        4 => "bt470m",
        5 => "bt470bg",
        6 => "smpte170m",
        7 => "smpte240m",
        9 => "bt2020",
        12 => "smpte432",
        _ => "unknown",
    }
}

fn transfer_name(c: u8) -> &'static str {
    match c {
        1 => "bt709",
        4 => "gamma22",
        5 => "gamma28",
        6 => "smpte170m",
        8 => "linear",
        13 => "iec61966-2-1",
        14 => "bt2020-10",
        15 => "bt2020-12",
        16 => "smpte2084",
        18 => "arib-std-b67",
        _ => "unknown",
    }
}

/// Everything `showinfo` reports about one frame.
#[derive(Clone, Debug, PartialEq)]
pub struct FrameInfo {
    /// Adler-32 over the visible bytes of all planes.
    pub checksum: u32,
    pub plane_checksum: Vec<u32>,
    pub mean: Vec<i64>,
    pub stdev: Vec<f64>,
}

/// Compute checksums and per-plane statistics of a frame.
pub fn frame_info(f: &VideoFrame) -> FrameInfo {
    let n = (f.format.desc().planes as usize).min(f.planes.len());
    let wide = f.format.bytes_per_sample() == 2;
    let mut info = FrameInfo { checksum: 0, plane_checksum: vec![], mean: vec![], stdev: vec![] };
    for p in 0..n {
        let rb = f.format.plane_row_bytes(p, f.width);
        let h = f.format.plane_height(p, f.height);
        let pl = &f.planes[p];
        let rows = || (0..h).filter_map(move |y| pl.data.get(y * pl.stride..y * pl.stride + rb));
        let mut pc = 0u32;
        for r in rows() {
            pc = adler32_update(pc, r);
            info.checksum = adler32_update(info.checksum, r);
        }
        let stats = |r: &[u8]| -> (u64, u64) {
            if wide {
                r.chunks_exact(2).fold((0u64, 0u64), |(s, s2), c| {
                    let v = u16::from_le_bytes([c[0], c[1]]) as u64;
                    (s + v, s2 + v * v)
                })
            } else {
                let (mut s, mut s2) = (0u64, 0u64);
                for c in r.chunks(4096) {
                    let (a, b) = c.iter().fold((0u32, 0u32), |(s, s2), &v| (s + v as u32, s2 + v as u32 * v as u32));
                    s += a as u64;
                    s2 += b as u64;
                }
                (s, s2)
            }
        };
        let (sum, sum2) = if rb * h >= crate::common::PAR_THRESHOLD {
            let v: Vec<&[u8]> = rows().collect();
            v.par_iter().map(|r| stats(r)).reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
        } else {
            rows().map(stats).fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
        };
        let count = ((rb / if wide { 2 } else { 1 }) * h).max(1) as u64;
        info.plane_checksum.push(pc);
        info.mean.push(((sum + count / 2) / count) as i64);
        let var = (sum2 as f64 - sum as f64 * sum as f64 / count as f64) / count as f64;
        info.stdev.push(var.max(0.0).sqrt());
    }
    info
}

/// The two lines ffmpeg's showinfo prints for frame number `n` (without the log prefix).
pub fn showinfo_lines(f: &VideoFrame, n: u64, checksum: bool) -> (String, String) {
    let pts = f.pts.map(|p| p.to_string()).unwrap_or_else(|| "NOPTS".into());
    let mut line = format!(
        "n:{:4} pts:{:>7} pts_time:{:<7} duration:{:7} duration_time:{:<7} fmt:{} cl:{} sar:{}/{} s:{}x{} i:P iskey:{} type:{} ",
        n,
        pts,
        ts_time(f.pts, f.time_base),
        f.duration,
        ts_time(Some(f.duration), f.time_base),
        f.format.name(),
        ["unspecified", "left", "center"].get(f.chroma_loc as usize).unwrap_or(&"unspecified"),
        f.sar.num,
        f.sar.den,
        f.width,
        f.height,
        f.key as u8,
        match f.pict_type {
            PictureType::I => 'I',
            PictureType::P => 'P',
            PictureType::B => 'B',
            PictureType::S => 'S',
            // Intra-only decoders and sources do not label their frames; ffmpeg's do (`I`).
            PictureType::Unknown if f.key => 'I',
            PictureType::Unknown => '?',
        }
    );
    if checksum {
        let info = frame_info(f);
        let join = |v: Vec<String>| v.join(" ");
        line.push_str(&format!(
            "checksum:{:08X} plane_checksum:[{}] mean:[{}] stdev:[{}]",
            info.checksum,
            join(info.plane_checksum.iter().map(|c| format!("{c:08X}")).collect()),
            join(info.mean.iter().map(|m| m.to_string()).collect()),
            join(info.stdev.iter().map(|s| format!("{s:.1}")).collect()),
        ));
    }
    // ffmpeg tags every RGB frame full range / GBR and every grey frame full range.
    let d = f.format.desc();
    let rgb = matches!(d.kind, PixelKind::PackedRgb | PixelKind::PlanarRgb | PixelKind::Palette);
    let gray = matches!(d.kind, PixelKind::Gray | PixelKind::Mono);
    let range = if (rgb || gray) && f.color.range == ColorRange::Unspecified { "pc" } else { f.color.range.name() };
    let space = if rgb { "gbr" } else { f.color.matrix.name() };
    let color = format!(
        "color_range:{} color_space:{} color_primaries:{} color_trc:{}",
        range,
        space,
        primaries_name(f.color.primaries),
        transfer_name(f.color.transfer)
    );
    (line, color)
}

pub struct ShowInfo {
    checksum: bool,
    n: u64,
    /// The lines printed for the most recent frame.
    pub last: Option<(String, String)>,
    quiet: bool,
}

impl ShowInfo {
    pub fn new(o: &Options) -> Result<ShowInfo> {
        check_known("showinfo", o, &["checksum", "udu_sei_as_ascii"])?;
        Ok(ShowInfo { checksum: opt_bool(o, &["checksum"], true)?, n: 0, last: None, quiet: false })
    }
}

impl VideoFilter for ShowInfo {
    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        if !self.quiet {
            // ffmpeg prints both links while the output one is still unset (0/0).
            flog::info(
                "showinfo",
                &format!(
                    "config in time_base: {}/{}, frame_rate: {}/{}\nconfig out time_base: 0/0, frame_rate: 0/0",
                    input.time_base.num, input.time_base.den, input.frame_rate.num, input.frame_rate.den
                ),
            );
        }
        Ok(input.clone())
    }
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let (a, b) = showinfo_lines(&frame, self.n, self.checksum);
        if !self.quiet {
            flog::info("showinfo", &format!("{a}\n{b}"));
        }
        self.last = Some((a, b));
        self.n += 1;
        out.push(frame);
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// blackdetect
// ---------------------------------------------------------------------------------------

pub struct BlackDetect {
    min_duration: f64,
    pic_th: f64,
    pix_th: f64,
    started: bool,
    start: i64,
    last_pts: i64,
    tb: Rational,
    n: i64,
    quiet: bool,
    /// Detected black intervals as (start, end) in seconds.
    pub events: Vec<(f64, f64)>,
    /// The log lines for `events` (without the log prefix).
    pub lines: Vec<String>,
    /// Black pixel ratio of the most recent frame.
    pub last_ratio: f64,
}

impl BlackDetect {
    pub fn new(o: &Options) -> Result<BlackDetect> {
        check_known(
            "blackdetect",
            o,
            &["black_min_duration", "d", "picture_black_ratio_th", "pic_th", "pixel_black_th", "pix_th", "alpha"],
        )?;
        Ok(BlackDetect {
            min_duration: opt_f64_range(o, &["black_min_duration", "d"], 2.0, 0.0, f64::MAX)?,
            pic_th: opt_f64_range(o, &["picture_black_ratio_th", "pic_th"], 0.98, 0.0, 1.0)?,
            pix_th: opt_f64_range(o, &["pixel_black_th", "pix_th"], 0.10, 0.0, 1.0)?,
            started: false,
            start: 0,
            last_pts: 0,
            tb: Rational::new(1, 25),
            n: 0,
            quiet: false,
            events: Vec::new(),
            lines: Vec::new(),
            last_ratio: 0.0,
        })
    }

    /// Luma threshold for a frame (limited range scales into 16..235 like ffmpeg).
    fn threshold(&self, f: &VideoFrame) -> i32 {
        let full = f.color.range == ColorRange::Full;
        let (max, unit) = (peak(f.format) as f64, (1 << (f.format.desc().depth - 8)) as f64);
        let t = if full { self.pix_th * max } else { 16.0 * unit + self.pix_th * (235.0 - 16.0) * unit };
        t.clamp(0.0, max) as i32
    }

    fn end_interval(&mut self, end: i64) {
        let dur_ts = end - self.start;
        if ts_to_secs(dur_ts, self.tb) >= self.min_duration {
            let (s, e) = (ts_to_secs(self.start, self.tb), ts_to_secs(end, self.tb));
            let line = format!(
                "black_start:{} black_end:{} black_duration:{}",
                time_str(s),
                time_str(e),
                time_str(ts_to_secs(dur_ts, self.tb))
            );
            if !self.quiet {
                flog::info("blackdetect", &line);
            }
            // Bound the memory of very long runs: the lines were already printed.
            if self.lines.len() < 65536 {
                self.events.push((s, e));
                self.lines.push(line);
            }
        }
    }
}

/// Number of samples `<= th` in the visible part of plane 0.
fn count_black(f: &VideoFrame, th: i32) -> u64 {
    by_depth!(f.format, T => count_dark::<T>(f, T::put(th)))
}

fn count_dark<T: Sample>(f: &VideoFrame, th: T) -> u64 {
    let (w, h, pl) = (f.width, f.height, &f.planes[0]);
    let one = |y: usize| -> u64 {
        T::line(pl, y, w)
            .chunks(1 << 16)
            .map(|c| c.iter().map(|&v| (v.get() <= th.get()) as u32).sum::<u32>() as u64)
            .sum()
    };
    if w * h >= crate::common::PAR_THRESHOLD {
        (0..h).into_par_iter().map(one).sum()
    } else {
        (0..h).map(one).sum()
    }
}

impl VideoFilter for BlackDetect {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(fmts(&[&yuv8_gray(), YUV10, YUV12, YUVA10, YUVA12, GRAY_DEEP]))
    }
    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        self.tb = input.time_base;
        Ok(input.clone())
    }
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let pts = frame.pts.unwrap_or(self.n);
        self.n += 1;
        self.tb = frame.time_base;
        let black = count_black(&frame, self.threshold(&frame));
        self.last_ratio = black as f64 / (frame.width * frame.height) as f64;
        let mut frame = frame;
        if self.last_ratio >= self.pic_th {
            if !self.started {
                self.started = true;
                self.start = pts;
                meta_set(&mut frame.metadata, "lavfi.black_start", time_str(ts_to_secs(pts, self.tb)));
            }
        } else if self.started {
            self.started = false;
            self.end_interval(pts);
            meta_set(&mut frame.metadata, "lavfi.black_end", time_str(ts_to_secs(pts, self.tb)));
        }
        self.last_pts = pts;
        out.push(frame);
        Ok(())
    }
    fn flush(&mut self, _out: &mut Vec<VideoFrame>) -> Result<()> {
        if self.started {
            self.started = false;
            self.end_interval(self.last_pts);
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// cropdetect
// ---------------------------------------------------------------------------------------

/// The crop rectangle `cropdetect` suggests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CropArea {
    pub x1: i64,
    pub x2: i64,
    pub y1: i64,
    pub y2: i64,
    pub w: i64,
    pub h: i64,
    pub x: i64,
    pub y: i64,
}

pub struct CropDetect {
    limit: f32,
    limit_upscaled: f32,
    round: i64,
    reset: i64,
    max_outliers: i64,
    frame_nb: i64,
    x1: i64,
    y1: i64,
    x2: i64,
    y2: i64,
    n: i64,
    quiet: bool,
    /// Result for the most recent analysed frame.
    pub last: Option<CropArea>,
    /// Its log line (without the log prefix).
    pub last_line: Option<String>,
}

impl CropDetect {
    pub fn new(o: &Options) -> Result<CropDetect> {
        check_known(
            "cropdetect",
            o,
            &["limit", "round", "reset", "reset_count", "skip", "max_outliers", "mode", "high", "low", "mv_threshold"],
        )?;
        if let Some(m) = crate::common::opt(o, &["mode"]) {
            if m != "black" && m != "0" {
                return Err(fffmpeg_core::Error::unsupported("cropdetect: only mode=black is implemented"));
            }
        }
        let limit = opt_f64_range(o, &["limit"], 24.0 / 255.0, 0.0, 65535.0)? as f32;
        Ok(CropDetect {
            limit,
            limit_upscaled: 0.0,
            round: opt_i64_range(o, &["round"], 16, 0, i32::MAX as i64)?,
            reset: opt_i64_range(o, &["reset", "reset_count"], 0, 0, i32::MAX as i64)?,
            max_outliers: opt_i64_range(o, &["max_outliers"], 0, 0, i32::MAX as i64)?,
            frame_nb: -opt_i64_range(o, &["skip"], 2, 0, i32::MAX as i64)?,
            x1: 0,
            y1: 0,
            x2: 0,
            y2: 0,
            n: 0,
            quiet: false,
            last: None,
            last_line: None,
        })
    }

    fn analyse(&mut self, f: &VideoFrame) -> CropArea {
        let (w, h) = (f.width as i64, f.height as i64);
        let pl = &f.planes[0];
        // (a limit of one or more is a sample value of the format)
        self.limit_upscaled = if self.limit < 1.0 { self.limit * peak(f.format) as f32 } else { self.limit };
        let (limit, max_out) = (self.limit_upscaled, self.max_outliers);
        let row_mean = |y: i64| -> i64 {
            let (y, n) = (y as usize, w as usize);
            let s: u64 = by_depth!(f.format, T => T::line(pl, y, n).iter().map(|v| v.get() as u64).sum());
            (s / w as u64) as i64
        };
        let col_mean = |x: i64| -> i64 {
            let (x, n) = (x as usize, w as usize);
            let s: u64 = by_depth!(f.format, T => (0..h as usize).map(|y| T::line(pl, y, n)[x].get() as u64).sum());
            (s / h as u64) as i64
        };
        // Walk from `from` in direction `dir` while `go(pos)`; the new bound is the last
        // line before more than `max_outliers` lines exceeded the limit.
        let find = |from: i64, dir: i64, go: &dyn Fn(i64) -> bool, mean: &dyn Fn(i64) -> i64, old: i64| -> i64 {
            let mut outliers = 0;
            let mut last = from;
            let mut pos = from;
            while go(pos) {
                if mean(pos) as f32 > limit {
                    outliers += 1;
                    if outliers > max_out {
                        return last;
                    }
                } else {
                    last = pos + dir;
                }
                pos += dir;
            }
            old
        };
        let (x1, y1, x2, y2) = (self.x1, self.y1, self.x2, self.y2);
        let y1 = find(0, 1, &|y| y < y1, &row_mean, y1);
        let y2 = find(h - 1, -1, &|y| y > y2.max(y1), &row_mean, y2);
        let x1 = find(0, 1, &|x| x < x1, &col_mean, x1);
        let x2 = find(w - 1, -1, &|x| x > x2.max(x1), &col_mean, x2);
        (self.x1, self.y1, self.x2, self.y2) = (x1, y1, x2, y2);

        // Round x and y up to even, then shrink w/h to a multiple of `round`.
        let mut x = (x1 + 1) & !1;
        let mut y = (y1 + 1) & !1;
        let mut cw = x2 - x + 1;
        let mut ch = y2 - y + 1;
        if self.round <= 1 {
            self.round = 16;
        }
        if self.round % 2 != 0 {
            self.round *= 2;
        }
        let shrink = cw % self.round;
        cw -= shrink;
        x += (shrink / 2 + 1) & !1;
        let shrink = ch % self.round;
        ch -= shrink;
        y += (shrink / 2 + 1) & !1;
        CropArea { x1, x2, y1, y2, w: cw, h: ch, x, y }
    }
}

impl VideoFilter for CropDetect {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(fmts(&[&yuv8_gray(), YUV10, YUV12]))
    }
    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        self.x1 = input.width as i64 - 1;
        self.y1 = input.height as i64 - 1;
        self.x2 = 0;
        self.y2 = 0;
        Ok(input.clone())
    }
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let pts = frame.pts.unwrap_or(self.n);
        self.n += 1;
        self.frame_nb += 1;
        if self.frame_nb > 0 {
            if self.reset > 0 && self.frame_nb > self.reset {
                self.x1 = frame.width as i64 - 1;
                self.y1 = frame.height as i64 - 1;
                self.x2 = 0;
                self.y2 = 0;
                self.frame_nb = 1;
            }
            let a = self.analyse(&frame);
            let line = format!(
                "x1:{} x2:{} y1:{} y2:{} w:{} h:{} x:{} y:{} pts:{} t:{:.6} limit:{:.6} crop={}:{}:{}:{}",
                a.x1,
                a.x2,
                a.y1,
                a.y2,
                a.w,
                a.h,
                a.x,
                a.y,
                pts,
                ts_to_secs(pts, frame.time_base),
                self.limit,
                a.w,
                a.h,
                a.x,
                a.y
            );
            if !self.quiet {
                flog::info("cropdetect", &line);
            }
            let mut frame = frame;
            for (k, v) in
                [("x1", a.x1), ("x2", a.x2), ("y1", a.y1), ("y2", a.y2), ("w", a.w), ("h", a.h), ("x", a.x), ("y", a.y)]
            {
                meta_set(&mut frame.metadata, &format!("lavfi.cropdetect.{k}"), v.to_string());
            }
            meta_set(&mut frame.metadata, "lavfi.cropdetect.limit", format!("{:.6}", self.limit));
            self.last = Some(a);
            self.last_line = Some(line);
            out.push(frame);
            return Ok(());
        }
        out.push(frame);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;
    use std::process::{Command, Stdio};

    fn opts(args: &str, positional: &[&str]) -> Options {
        fffmpeg_core::registry::parse_filter_args(args, positional)
    }

    /// Run ffmpeg with `-vf vf` on raw frames and return the log lines of filter `name`
    /// (text after the `[Parsed_name_N @ 0x..] ` prefix).
    fn ffmpeg_log(name: &str, vf: &str, frames: &[VideoFrame]) -> Option<Vec<String>> {
        let ff = ffmpeg_path()?;
        let dir = TempDir::new("log");
        let inp = dir.path("in.raw");
        let mut raw = Vec::new();
        for f in frames {
            f.write_packed(&mut raw);
        }
        std::fs::write(&inp, raw).unwrap();
        let res = Command::new(ff)
            .args(["-v", "info", "-f", "rawvideo", "-pix_fmt", frames[0].format.name()])
            .args(["-s", &format!("{}x{}", frames[0].width, frames[0].height), "-r", "25", "-i"])
            .arg(&inp)
            .args(["-vf", vf, "-f", "null", "-"])
            .stdin(Stdio::null())
            .output()
            .unwrap();
        assert!(res.status.success(), "{}", String::from_utf8_lossy(&res.stderr));
        // The lines carry the filter instance name, `[Parsed_blackdetect_0 @ 0x...]`; ffmpeg
        // 8.0 logs some of them (blackdetect) with the bare filter name, `[blackdetect @ 0x...]`.
        let tags = [format!("[Parsed_{name}_"), format!("[{name} @ ")];
        Some(
            String::from_utf8_lossy(&res.stderr)
                .lines()
                .filter(|l| tags.iter().any(|t| l.starts_with(t)))
                .filter_map(|l| l.split_once("] ").map(|x| x.1.trim_end().to_string()))
                .collect(),
        )
    }

    #[test]
    fn g_format() {
        assert_eq!(fmt_g(0.0), "0");
        assert_eq!(fmt_g(0.04), "0.04");
        assert_eq!(fmt_g(1.96), "1.96");
        assert_eq!(fmt_g(100.0), "100");
        assert_eq!(fmt_g(1234567.0), "1.23457e+06");
        assert_eq!(fmt_g(0.00001234), "1.234e-05");
        assert_eq!(fmt_g(1.0 / 3.0), "0.333333");
        assert_eq!(fmt_g(-2.5), "-2.5");
        // ffmpeg 8 time strings (observed on showinfo / blackdetect / metadata).
        for (v, want) in [
            (0.0, "0"),
            (0.04, "0.04"),
            (4.023203, "4.023203"),
            (1001.0 / 30000.0, "0.0333667"),
            (0.000003, "0.000003"),
            (12345.712279, "12345.712279"),
            (100000000.0, "100000000"),
            (-1.466633, "-1.466633"),
            (10.343667, "10.343667"),
        ] {
            assert_eq!(time_str(v), want);
        }
    }

    #[test]
    fn adler() {
        // Standard Adler-32 starts at 1: "Wikipedia" → 0x11E60398.
        assert_eq!(adler32_update(1, b"Wikipedia"), 0x11E6_0398);
        assert_eq!(adler32_update(adler32_update(1, b"Wiki"), b"pedia"), 0x11E6_0398);
        assert_eq!(adler32_update(0, &[]), 0);
        let big = vec![255u8; 100_000];
        assert_eq!(adler32_update(1, &big), adler32_update(adler32_update(1, &big[..33_333]), &big[33_333..]));
    }

    #[test]
    fn analysis_filters_pass_frames_through() {
        for name in ["showinfo", "blackdetect", "cropdetect"] {
            assert_identity(name, "", PixelFormat::Yuv420p);
            assert_identity(name, "", PixelFormat::Gray8);
        }
        assert_identity("showinfo", "checksum=0", PixelFormat::Rgb24);
        assert!(registry().make_filter("showinfo", "bogus=1").is_err());
        assert!(registry().make_filter("blackdetect", "pic_th=3").is_err());
        assert!(registry().make_filter("cropdetect", "mode=mvedges").is_err());
    }

    #[test]
    fn showinfo_known_values() {
        let f = solid(PixelFormat::Yuv420p, 4, 2, &[10, 20, 30]);
        let info = frame_info(&f);
        assert_eq!(info.mean, vec![10, 20, 30]);
        assert_eq!(info.stdev, vec![0.0, 0.0, 0.0]);
        // Adler from 0 over n equal bytes v: s1 = n*v, s2 = v*n(n+1)/2.
        assert_eq!(info.plane_checksum[0], ((10 * 36) << 16) | 80);
        assert_eq!(info.plane_checksum[1], ((20 * 3) << 16) | 40);
        let (line, color) = showinfo_lines(&f, 3, true);
        assert!(
            line.starts_with("n:   3 pts:      0 pts_time:0       duration:      1 duration_time:0.04    fmt:yuv420p ")
        );
        assert!(line.contains(" s:4x2 i:P iskey:1 type:I checksum:"));
        assert!(line.ends_with("mean:[10 20 30] stdev:[0.0 0.0 0.0]"));
        assert_eq!(color, "color_range:unknown color_space:unknown color_primaries:unknown color_trc:unknown");
        let (line, _) = showinfo_lines(&f, 0, false);
        assert!(line.ends_with("type:I "));
        let mut np = f.clone();
        np.pts = None;
        assert!(showinfo_lines(&np, 0, false).0.contains("pts:  NOPTS pts_time:NOPTS  "));
    }

    #[test]
    fn showinfo_matches_ffmpeg() {
        if crate::testutil::differs_before_8("the log of showinfo") {
            return;
        }
        for fmt in [PixelFormat::Yuv420p, PixelFormat::Yuv444p, PixelFormat::Gray8] {
            let frames = clip(fmt, 66, 50, 3);
            let Some(lines) = ffmpeg_log("showinfo", "showinfo", &frames) else {
                eprintln!("skipping: ffmpeg not found");
                return;
            };
            let theirs: Vec<&String> = lines.iter().filter(|l| l.starts_with("n:")).collect();
            assert_eq!(theirs.len(), 3);
            let mut s = ShowInfo::new(&Options::new()).unwrap();
            s.quiet = true;
            for (f, t) in frames.iter().zip(theirs) {
                s.filter(f.clone(), &mut Vec::new()).unwrap();
                let ours = s.last.clone().unwrap().0;
                let tail = |l: &str| l[l.find("checksum:").unwrap()..].to_string();
                assert_eq!(tail(&ours), tail(t), "{fmt}");
                // Everything up to the picture type too, bar the fields raw video cannot carry.
                let head = |l: &str| l[..l.find(" fmt:").unwrap()].to_string();
                assert_eq!(head(&ours), head(t));
            }
        }
    }

    fn black_clip() -> Vec<VideoFrame> {
        // 0..10 pattern, 10..25 black, 25..30 pattern, 30..40 black (runs to the end).
        (0..40)
            .map(|i| {
                let mut f = if (10..25).contains(&i) || i >= 30 {
                    solid(PixelFormat::Yuv420p, 64, 48, &[16, 128, 128])
                } else {
                    pattern(PixelFormat::Yuv420p, 64, 48, i)
                };
                f.pts = Some(i as i64);
                f
            })
            .collect()
    }

    fn run_black(args: &str, frames: &[VideoFrame]) -> BlackDetect {
        let mut b = BlackDetect::new(&opts(args, &[])).unwrap();
        b.quiet = true;
        b.configure(&link_for(&frames[0])).unwrap();
        for f in frames {
            b.filter(f.clone(), &mut Vec::new()).unwrap();
        }
        b.flush(&mut Vec::new()).unwrap();
        b
    }

    #[test]
    fn blackdetect_intervals() {
        let frames = black_clip();
        let b = run_black("d=0.2", &frames);
        assert_eq!(
            b.lines,
            vec![
                "black_start:0.4 black_end:1 black_duration:0.6",
                "black_start:1.2 black_end:1.56 black_duration:0.36"
            ]
        );
        // Default minimum duration (2 s) filters both out.
        assert!(run_black("", &frames).lines.is_empty());
        // A threshold of 0 on limited range content means "<= 16".
        assert_eq!(run_black("d=0.2:pix_th=0", &frames).lines.len(), 2);
        // Nearly black frame with some bright pixels: depends on pic_th.
        let mut f = solid(PixelFormat::Yuv420p, 10, 10, &[16, 128, 128]);
        f.planes[0].data[..5].fill(200);
        let clip: Vec<VideoFrame> = (0..10)
            .map(|i| {
                let mut g = f.clone();
                g.pts = Some(i);
                g
            })
            .collect();
        let b = run_black("d=0.1:pic_th=0.95", &clip);
        assert_eq!(b.last_ratio, 0.95);
        assert_eq!(b.lines.len(), 1);
        assert!(run_black("d=0.1:pic_th=0.96", &clip).lines.is_empty());
    }

    #[test]
    fn blackdetect_matches_ffmpeg() {
        if crate::testutil::differs_before_8("the log of blackdetect") {
            return;
        }
        let frames = black_clip();
        for args in ["d=0.2", "d=0.5:pix_th=0.2", "d=0.1:pic_th=0.5:pix_th=0.3"] {
            let Some(theirs) = ffmpeg_log("blackdetect", &format!("blackdetect={args}"), &frames) else {
                eprintln!("skipping: ffmpeg not found");
                return;
            };
            assert_eq!(run_black(args, &frames).lines, theirs, "{args}");
        }
    }

    /// Letterboxed + pillarboxed content with a slightly noisy border.
    fn boxed_clip(n: usize) -> Vec<VideoFrame> {
        (0..n)
            .map(|i| {
                let mut f = pattern(PixelFormat::Yuv420p, 128, 96, i);
                let stride = f.planes[0].stride;
                for y in 0..96 {
                    for x in 0..128 {
                        if y < 11 || y >= 96 - 13 || x < 7 || x >= 128 - 18 {
                            f.planes[0].data[y * stride + x] = 16 + ((x + y + i) % 3) as u8;
                        } else {
                            let v = &mut f.planes[0].data[y * stride + x];
                            *v = (*v).max(60);
                        }
                    }
                }
                f
            })
            .collect()
    }

    fn run_crop(args: &str, frames: &[VideoFrame]) -> Vec<String> {
        let mut c = CropDetect::new(&opts(args, &["limit", "round", "reset"])).unwrap();
        c.quiet = true;
        c.configure(&link_for(&frames[0])).unwrap();
        let mut lines = Vec::new();
        for f in frames {
            c.last_line = None;
            c.filter(f.clone(), &mut Vec::new()).unwrap();
            lines.extend(c.last_line.clone());
        }
        lines
    }

    #[test]
    fn cropdetect_finds_the_box() {
        let frames = boxed_clip(4);
        let lines = run_crop("round=2", &frames);
        assert_eq!(lines.len(), 2, "the first two frames are skipped");
        assert_eq!(
            lines[0],
            "x1:7 x2:109 y1:11 y2:82 w:102 h:70 x:8 y:12 pts:2 t:0.080000 limit:0.094118 crop=102:70:8:12"
        );
        let lines = run_crop("skip=0", &frames);
        assert_eq!(lines.len(), 4);
        assert!(lines[0].ends_with("crop=96:64:12:16"), "{}", lines[0]);
        // An all-black picture never finds content.
        let black = vec![solid(PixelFormat::Yuv420p, 64, 48, &[16, 128, 128]); 3];
        assert!(run_crop("", &black)[0].starts_with("x1:63 x2:0 y1:47 y2:0 w:-48 h:-32 x:58 y:42 "));
    }

    #[test]
    fn cropdetect_matches_ffmpeg() {
        if crate::testutil::differs_before_8("the log of cropdetect") {
            return;
        }
        let mut frames = boxed_clip(8);
        // A stray bright line inside the top border in frame 5 (exercises max_outliers / reset).
        let stride = frames[5].planes[0].stride;
        frames[5].planes[0].data[4 * stride..4 * stride + 128].fill(200);
        for args in ["", "limit=40:round=2", "24:8:3", "skip=0:max_outliers=1", "limit=0.2:round=3:reset=2"] {
            let Some(theirs) = ffmpeg_log("cropdetect", &format!("cropdetect={args}"), &frames) else {
                eprintln!("skipping: ffmpeg not found");
                return;
            };
            let ours = run_crop(args, &frames);
            assert_eq!(ours.len(), theirs.len(), "{args}");
            for (o, t) in ours.iter().zip(&theirs) {
                // ffmpeg's rawvideo demuxer uses the same 1/25 time base here.
                assert_eq!(o, t, "{args}");
            }
        }
    }
}
