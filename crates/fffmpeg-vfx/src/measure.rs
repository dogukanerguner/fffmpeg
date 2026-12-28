//! Pass-through measurements that report as frame metadata: `entropy`, `siti` and
//! `bitplanenoise`. Keys, their order and the number formats are the reference's.
use crate::common::{add, check_known, fmts, opt_bool, opt_enum, opt_i64_range, plane_dims, wrap, VideoFilter};
use crate::common::{GBR8, YUV8, YUVA8};
use fffmpeg_core::frame::meta_set;
use fffmpeg_core::{flog, Filter, Options, PixelFormat, PixelKind, Plane, Result, VideoFrame};
use rayon::prelude::*;

const DEEP: &[PixelFormat] = &[PixelFormat::Yuv420p10le, PixelFormat::Yuv422p10le, PixelFormat::Yuv444p10le];

/// Row `y` of a plane as integers, whatever the sample size.
fn row(p: &Plane, y: usize, w: usize, deep: bool) -> Vec<u16> {
    let line = &p.data[y * p.stride..];
    if deep {
        line[..2 * w].chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect()
    } else {
        line[..w].iter().map(|v| *v as u16).collect()
    }
}

/// Component letters in plane order. (For planar RGB, stored as G, B, R, these are the wrong
/// names; they are what the reference prints.)
fn letters(f: PixelFormat) -> &'static [char] {
    match f.desc().kind {
        PixelKind::PlanarRgb => &['B', 'R', 'G'],
        _ => &['Y', 'U', 'V'],
    }
}

// ---------------------------------------------------------------------------------------
// entropy
// ---------------------------------------------------------------------------------------

/// Entropy of the sample values (`normal`) or of the steps between neighbouring histogram
/// bins (`diff`), per component.
struct Entropy {
    diff: bool,
}

impl Entropy {
    fn new(o: &Options) -> Result<Entropy> {
        check_known("entropy", o, &["mode"])?;
        Ok(Entropy { diff: opt_enum(o, &["mode"], &[("normal", 0), ("diff", 1)], 0)? == 1 })
    }
}

/// The entropy in bits, summed up in single precision like the reference.
fn entropy(histogram: &[u32], samples: usize, diff: bool) -> f32 {
    let term = |sum: f32, n: u32| {
        if n == 0 {
            return sum;
        }
        let p = n as f32 / samples.max(1) as f32;
        (sum as f64 - (p as f64).log2() * p as f64) as f32
    };
    if diff {
        histogram.windows(2).map(|w| w[1].abs_diff(w[0])).fold(0.0, term)
    } else {
        histogram.iter().copied().fold(0.0, term)
    }
}

impl VideoFilter for Entropy {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(fmts(&[YUV8, YUVA8, &[PixelFormat::Gray8], GBR8, DEEP]))
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let depth = frame.format.desc().depth as usize;
        let mode = if self.diff { "diff" } else { "normal" };
        let mut found = Vec::new();
        for (p, plane) in frame.planes.iter().enumerate().take(3) {
            let (w, h) = plane_dims(frame.format, p, frame.width, frame.height);
            let mut histogram = vec![0u32; 1 << depth];
            for y in 0..h {
                for v in row(plane, y, w, depth > 8) {
                    if let Some(n) = histogram.get_mut(v as usize) {
                        *n += 1;
                    }
                }
            }
            found.push((letters(frame.format)[p], entropy(&histogram, w * h, self.diff)));
        }
        for (c, e) in found {
            meta_set(&mut frame.metadata, &format!("lavfi.entropy.entropy.{mode}.{c}"), format!("{e:.6}"));
            let share = e / depth as f32;
            meta_set(
                &mut frame.metadata,
                &format!("lavfi.entropy.normalized_entropy.{mode}.{c}"),
                format!("{share:.6}"),
            );
        }
        out.push(frame);
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// siti
// ---------------------------------------------------------------------------------------

/// Spatial and temporal information (ITU-T P.910): the standard deviation of the Sobel
/// magnitude and of the difference to the frame before, on full range luma.
struct Siti {
    print: bool,
    before: Vec<u16>,
    frames: u64,
    /// Sum, highest and lowest value of SI and of TI.
    si: [f32; 3],
    ti: [f32; 3],
}

fn deviation(v: &[f32]) -> f32 {
    let n = v.len().max(1) as f64;
    // (the mean and the squares in single precision, as the reference has them)
    let mean = (v.iter().map(|x| *x as f64).sum::<f64>() / n) as f32;
    (v.iter().map(|x| ((x - mean) * (x - mean)) as f64).sum::<f64>() / n).sqrt() as f32
}

impl Siti {
    fn new(o: &Options) -> Result<Siti> {
        check_known("siti", o, &["print_summary"])?;
        Ok(Siti {
            print: opt_bool(o, &["print_summary"], false)?,
            before: Vec::new(),
            frames: 0,
            si: [0.0; 3],
            ti: [0.0; 3],
        })
    }
}

impl VideoFilter for Siti {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(fmts(&[&[PixelFormat::Yuv420p, PixelFormat::Yuv422p], &DEEP[..2]]))
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let (w, h) = (frame.width, frame.height);
        let depth = frame.format.desc().depth as u32;
        let full = frame.color.is_full();
        let up = depth.saturating_sub(8);
        let (black, span, top) = (16i32 << up, 219i32 << up, (1i32 << depth) - 1);
        let luma: Vec<u16> = (0..h)
            .into_par_iter()
            .flat_map_iter(|y| {
                row(&frame.planes[0], y, w, depth > 8).into_iter().map(move |v| {
                    if full {
                        v
                    } else {
                        ((v as i32 - black) * top / span).clamp(0, u16::MAX as i32) as u16
                    }
                })
            })
            .collect();
        let edges: Vec<f32> = (1..h.saturating_sub(1))
            .into_par_iter()
            .flat_map_iter(|y| {
                let luma = &luma;
                let at = move |x: usize, y: usize| luma[y * w + x] as i32;
                (1..w.saturating_sub(1)).map(move |x| {
                    let gx = at(x + 1, y - 1) + 2 * at(x + 1, y) + at(x + 1, y + 1)
                        - at(x - 1, y - 1)
                        - 2 * at(x - 1, y)
                        - at(x - 1, y + 1);
                    let gy = at(x - 1, y + 1) + 2 * at(x, y + 1) + at(x + 1, y + 1)
                        - at(x - 1, y - 1)
                        - 2 * at(x, y - 1)
                        - at(x + 1, y - 1);
                    ((gx as f64).powi(2) + (gy as f64).powi(2)).sqrt() as f32
                })
            })
            .collect();
        let si = deviation(&edges);
        let ti = if self.before.len() == luma.len() {
            let steps: Vec<f32> = luma.iter().zip(&self.before).map(|(a, b)| *a as f32 - *b as f32).collect();
            deviation(&steps)
        } else {
            0.0
        };
        self.before = luma;
        for (all, v) in [(&mut self.si, si), (&mut self.ti, ti)] {
            all[0] += v;
            all[1] = if self.frames == 0 { v } else { all[1].max(v) };
            all[2] = if self.frames == 0 { v } else { all[2].min(v) };
        }
        self.frames += 1;
        meta_set(&mut frame.metadata, "lavfi.siti.si", format!("{si:.2}"));
        meta_set(&mut frame.metadata, "lavfi.siti.ti", format!("{ti:.2}"));
        out.push(frame);
        Ok(())
    }
    fn flush(&mut self, _out: &mut Vec<VideoFrame>) -> Result<()> {
        if std::mem::take(&mut self.print) && self.frames > 0 {
            let block = |name: &str, v: &[f32; 3]| {
                format!(
                    "{name} Information:\nAverage: {:.6}\nMax: {:.6}\nMin: {:.6}",
                    v[0] / self.frames as f32,
                    v[1],
                    v[2]
                )
            };
            flog::info_block(
                "siti",
                &format!(
                    "SITI Summary:\nTotal frames: {}\n\n{}\n\n{}",
                    self.frames,
                    block("Spatial", &self.si),
                    block("Temporal", &self.ti)
                ),
            );
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// bitplanenoise
// ---------------------------------------------------------------------------------------

/// How noisy one bit plane is: a bit counts when it differs from two of its neighbours to the
/// left, to the right and below. The share is taken of half the samples.
struct BitPlaneNoise {
    bit: u32,
    show: bool,
}

impl BitPlaneNoise {
    fn new(o: &Options) -> Result<BitPlaneNoise> {
        check_known("bitplanenoise", o, &["bitplane", "filter"])?;
        Ok(BitPlaneNoise {
            bit: opt_i64_range(o, &["bitplane"], 1, 1, 16)? as u32,
            show: opt_bool(o, &["filter"], false)?,
        })
    }
}

impl VideoFilter for BitPlaneNoise {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(fmts(&[YUV8, YUVA8, &[PixelFormat::Gray8], GBR8, DEEP]))
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let depth = frame.format.desc().depth as u32;
        let deep = depth > 8;
        let (bit, show) = (self.bit.min(depth) - 1, self.show);
        for p in 0..frame.planes.len().min(3) {
            let (w, h) = plane_dims(frame.format, p, frame.width, frame.height);
            let bits: Vec<bool> =
                (0..h).flat_map(|y| row(&frame.planes[p], y, w, deep)).map(|v| v >> bit & 1 != 0).collect();
            let noisy = |x: usize, y: usize| {
                let i = y * w + x;
                let other = |there: bool, j: usize| there && bits.get(j).is_some_and(|b| *b != bits[i]);
                let (l, r) = (other(x > 0, i.wrapping_sub(1)), other(x + 1 < w, i + 1));
                let below = other(y + 1 < h, i + w);
                l && r || below && (l || r)
            };
            let mut count = 0u64;
            let stride = frame.planes[p].stride;
            for y in 0..h {
                for x in 0..w {
                    let n = noisy(x, y);
                    count += n as u64;
                    if show {
                        let v = if n { 0u16 } else { ((1u32 << depth) - 1) as u16 };
                        let d = &mut frame.planes[p].data;
                        if deep {
                            d[y * stride + 2 * x..][..2].copy_from_slice(&v.to_le_bytes());
                        } else {
                            d[y * stride + x] = v as u8;
                        }
                    }
                }
            }
            let share = count as f32 / ((w * h) as f32 / 2.0).max(1.0);
            meta_set(&mut frame.metadata, &format!("lavfi.bitplanenoise.{p}.{}", self.bit), format!("{share:.6}"));
        }
        out.push(frame);
        Ok(())
    }
}

pub fn register(reg: &mut fffmpeg_core::Registry) {
    fn mk<T: VideoFilter + 'static>(r: Result<T>) -> Result<Box<dyn Filter>> {
        Ok(wrap(r?))
    }
    add(reg, "entropy", "Measure video frames entropy.", &["mode"], |o| mk(Entropy::new(o)));
    add(reg, "siti", "Calculate spatial information (SI) and temporal information (TI).", &["print_summary"], |o| {
        mk(Siti::new(o))
    });
    add(reg, "bitplanenoise", "Measure bit plane noise.", &["bitplane", "filter"], |o| mk(BitPlaneNoise::new(o)));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    #[test]
    fn entropy_of_histograms() {
        assert_eq!(entropy(&[4, 0, 4, 0], 8, false), 1.0);
        assert_eq!(entropy(&[8], 8, false), 0.0);
        // the step into the first bin does not count: 0, 1280, 1536, 1536 of 4096 (from ffmpeg)
        let mut h = vec![0u32; 256];
        (h[0], h[1], h[5]) = (1280, 1280, 1536);
        assert_eq!(format!("{:.6}", entropy(&h, 4096, true)), "1.585676");
        assert_eq!(entropy(&[0; 4], 0, false), 0.0);
    }

    #[test]
    fn measures_do_not_change_the_picture() {
        for name in ["entropy", "siti", "bitplanenoise"] {
            for f in [PixelFormat::Yuv420p, PixelFormat::Yuv422p] {
                let src = clip(f, 32, 18, 3);
                let got = run_ok(name, "", src.clone());
                assert_eq!(got.len(), 3, "{name}");
                assert!(src.iter().zip(&got).all(|(a, b)| same_pixels(a, b)), "{name}");
                assert!(got[2].metadata.as_ref().is_some_and(|m| m.iter().count() >= 2), "{name}");
            }
        }
        // pictures too small for an edge
        for (w, h) in [(1, 1), (2, 2), (1, 9)] {
            let src = clip(PixelFormat::Yuv420p, w, h, 2);
            for name in ["entropy", "siti", "bitplanenoise"] {
                assert_eq!(run_ok(name, "", src.clone()).len(), 2);
            }
        }
    }
}
