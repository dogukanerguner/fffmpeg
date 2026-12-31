//! `bbox` (bounding box of the non-black pixels of every frame) and `vfrdet` (variable
//! frame rate detection). Both pass the frames through and report in the log.
use super::analysis::time_str;
use crate::common::{
    by_depth, check_known, fmts, opt_i64_range, yuv8_gray, Sample, VideoFilter, GRAY_DEEP, YUV10, YUV12, YUVA10, YUVA12,
};
use fffmpeg_core::flog;
use fffmpeg_core::frame::meta_set;
use fffmpeg_core::rational::ts_to_secs;
use fffmpeg_core::{Options, PixelFormat, Result, VideoFrame};

/// The smallest rectangle holding every luma sample above `min_val`:
/// `(x1, y1, x2, y2)` inclusive, `None` when no sample is.
pub fn bounding_box(f: &VideoFrame, min_val: i32) -> Option<(usize, usize, usize, usize)> {
    by_depth!(f.format, T => lit_box::<T>(f, min_val))
}

fn lit_box<T: Sample>(f: &VideoFrame, min_val: i32) -> Option<(usize, usize, usize, usize)> {
    let (w, h) = (f.width, f.height);
    let pl = f.planes.first()?;
    let row = |y: usize| T::line(pl, y, w);
    let lit = |v: &T| v.get() > min_val;
    let y1 = (0..h).find(|&y| row(y).iter().any(lit))?;
    let y2 = (y1..h).rev().find(|&y| row(y).iter().any(lit))?;
    let mut x1 = w;
    let mut x2 = 0;
    for y in y1..=y2 {
        let r = row(y);
        if let Some(a) = r.iter().take(x1).position(lit) {
            x1 = a;
        }
        if let Some(b) = r.iter().rposition(lit) {
            x2 = x2.max(b);
        }
    }
    Some((x1, y1, x2, y2))
}

pub struct BBox {
    min_val: i32,
    n: i64,
    /// The log line of the most recent frame (without the log prefix).
    pub last_line: String,
}

impl BBox {
    pub fn new(o: &Options) -> Result<BBox> {
        check_known("bbox", o, &["min_val"])?;
        Ok(BBox { min_val: opt_i64_range(o, &["min_val"], 16, 0, 65535)? as i32, n: 0, last_line: String::new() })
    }
}

impl VideoFilter for BBox {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(fmts(&[&yuv8_gray(), YUV10, YUV12, YUVA10, YUVA12, GRAY_DEEP]))
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let pts = frame.pts.unwrap_or(self.n);
        let mut line = format!("n:{} pts:{} pts_time:{}", self.n, pts, time_str(ts_to_secs(pts, frame.time_base)));
        if let Some((x1, y1, x2, y2)) = bounding_box(&frame, self.min_val) {
            let (w, h) = (x2 - x1 + 1, y2 - y1 + 1);
            for (k, v) in [("x1", x1), ("x2", x2), ("y1", y1), ("y2", y2), ("w", w), ("h", h)] {
                meta_set(&mut frame.metadata, &format!("lavfi.bbox.{k}"), v.to_string());
            }
            line.push_str(&format!(
                " x1:{x1} x2:{x2} y1:{y1} y2:{y2} w:{w} h:{h} crop={w}:{h}:{x1}:{y1} drawbox={x1}:{y1}:{w}:{h}"
            ));
        }
        flog::info("bbox", &line);
        self.last_line = line;
        self.n += 1;
        out.push(frame);
        Ok(())
    }
}

/// `vfrdet`: a frame whose distance to its predecessor differs from the previous distance
/// counts as variable.
#[derive(Default)]
pub struct VfrDet {
    prev_pts: Option<i64>,
    prev_delta: Option<i64>,
    vfr: u64,
    cfr: u64,
    min: i64,
    max: i64,
    sum: i64,
}

impl VfrDet {
    pub fn new(o: &Options) -> Result<VfrDet> {
        check_known("vfrdet", o, &[])?;
        Ok(VfrDet::default())
    }

    /// The line printed at the end of the stream (without the log prefix).
    pub fn summary(&self) -> String {
        let total = self.vfr + self.cfr;
        let ratio = if total == 0 { f64::NAN } else { self.vfr as f64 / total as f64 };
        let ratio = if ratio.is_nan() { "nan".to_string() } else { format!("{ratio:.6}") };
        let mut s = format!("VFR:{ratio} ({}/{})", self.vfr, self.cfr);
        if self.vfr > 0 {
            s.push_str(&format!(" min: {} max: {} avg: {}", self.min, self.max, self.sum / self.vfr as i64));
        }
        s
    }
}

impl VideoFilter for VfrDet {
    fn configure(&mut self, input: &fffmpeg_core::LinkInfo) -> Result<fffmpeg_core::LinkInfo> {
        // The reference prints the summary of an unused instance first.
        flog::info("vfrdet", &self.summary());
        Ok(input.clone())
    }
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        if let Some(pts) = frame.pts {
            if let Some(prev) = self.prev_pts {
                let delta = pts - prev;
                match self.prev_delta {
                    Some(d) if d != delta => {
                        if self.vfr == 0 {
                            (self.min, self.max) = (delta, delta);
                        }
                        self.vfr += 1;
                        self.min = self.min.min(delta);
                        self.max = self.max.max(delta);
                        self.sum = self.sum.saturating_add(delta);
                    }
                    _ => self.cfr += 1,
                }
                self.prev_delta = Some(delta);
            }
            self.prev_pts = Some(pts);
        }
        out.push(frame);
        Ok(())
    }
    fn flush(&mut self, _out: &mut Vec<VideoFrame>) -> Result<()> {
        flog::info("vfrdet", &self.summary());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    #[test]
    fn bbox_finds_the_lit_rectangle() {
        let mut f = solid(PixelFormat::Yuv420p, 32, 16, &[16, 128, 128]);
        assert_eq!(bounding_box(&f, 16), None);
        f.planes[0].data[3 * 32 + 5] = 17;
        f.planes[0].data[9 * 32 + 20] = 200;
        assert_eq!(bounding_box(&f, 16), Some((5, 3, 20, 9)));
        assert_eq!(bounding_box(&f, 17), Some((20, 9, 20, 9)));
        f.pts = Some(3);
        f.time_base = fffmpeg_core::Rational::new(1, 25);
        let mut b = BBox::new(&Options::new()).unwrap();
        let mut out = Vec::new();
        b.filter(f, &mut out).unwrap();
        assert_eq!(b.last_line, "n:0 pts:3 pts_time:0.12 x1:5 x2:20 y1:3 y2:9 w:16 h:7 crop=16:7:5:3 drawbox=5:3:16:7");
        let m = out[0].metadata.as_ref().unwrap();
        assert_eq!(m.get("lavfi.bbox.w"), Some("16"));
        let mut out = Vec::new();
        b.filter(solid(PixelFormat::Gray8, 8, 8, &[0]), &mut out).unwrap();
        assert!(b.last_line.starts_with("n:1 pts:") && !b.last_line.contains("x1"), "{}", b.last_line);
    }

    #[test]
    fn vfrdet_counts_changes_of_distance() {
        let mut v = VfrDet::default();
        assert_eq!(v.summary(), "VFR:nan (0/0)");
        let mut out = Vec::new();
        // The stream of the comparison with ffmpeg: frames 5, 6 and 50 of 100 missing.
        for n in (0..100i64).filter(|n| ![5, 6, 50].contains(n)) {
            let mut f = solid(PixelFormat::Gray8, 8, 8, &[0]);
            f.pts = Some(n * 512);
            v.filter(f, &mut out).unwrap();
        }
        assert_eq!(v.summary(), "VFR:0.041667 (4/92) min: 512 max: 1536 avg: 896");
        let mut v = VfrDet::default();
        for n in 0..100i64 {
            let mut f = solid(PixelFormat::Gray8, 8, 8, &[0]);
            f.pts = Some(n * 512);
            v.filter(f, &mut out).unwrap();
        }
        assert_eq!(v.summary(), "VFR:0.000000 (0/99)");
    }
}
