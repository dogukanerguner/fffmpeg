//! `fillborders`: overwrite the borders of the picture (smear, mirror, fixed, reflect,
//! wrap, fade). Works plane by plane on planar formats.
use super::drawbox::rgb_to_yuv_ccir;
use crate::color::Rgba;
use crate::common::{self, by_depth, Sample, VideoFilter};
use fffmpeg_core::{Error, Filter, LinkInfo, Options, PixelFormat, PixelKind, Plane, Registry, Result, VideoFrame};

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Smear,
    Mirror,
    Fixed,
    Reflect,
    Wrap,
    Fade,
}

struct FillBorders {
    left: usize,
    right: usize,
    top: usize,
    bottom: usize,
    mode: Mode,
    color: Rgba,
}

/// Geometry of one plane: size and border widths.
#[derive(Clone, Copy)]
struct Geo {
    w: usize,
    h: usize,
    l: usize,
    r: usize,
    t: usize,
    b: usize,
}

/// Fill the left and right borders of one row from pixels of the same row.
fn fill_row<T: Sample>(row: &mut [T], g: Geo, mode: Mode) {
    let (w, l, r) = (g.w, g.l, g.r);
    let last = w - 1;
    match mode {
        Mode::Smear => {
            let v = row[l.min(last)];
            row[..l].fill(v);
            let v = row[w - r - 1];
            row[w - r..w].fill(v);
        }
        Mode::Mirror => {
            for x in 0..l {
                row[x] = row[(2 * l - 1 - x).min(last)];
            }
            for x in 0..r {
                row[w - r + x] = row[(w - r).saturating_sub(1 + x)];
            }
        }
        Mode::Reflect => {
            for x in 0..l {
                row[x] = row[(2 * l - x).min(last)];
            }
            for x in 0..r {
                row[w - r + x] = row[(w - r).saturating_sub(2 + x)];
            }
        }
        Mode::Wrap => {
            for x in 0..l {
                row[x] = row[(w - r - l + x).min(last)];
            }
            for x in 0..r {
                row[w - r + x] = row[(l + x).min(last)];
            }
        }
        Mode::Fixed | Mode::Fade => {}
    }
}

fn copy_row(p: &mut Plane, w: usize, dst: usize, src: usize) {
    if dst == src {
        return;
    }
    let s = p.stride;
    p.data.copy_within(src * s..src * s + w, dst * s);
}

/// ffmpeg's fade interpolation, as observed from its output: both weighted terms are
/// divided separately in 8.8 fixed point, then added and shifted.
#[inline]
fn fade_in<T: Sample>(fill: T, src: T, pos: usize, len: usize) -> T {
    let (fill, src) = (fill.get() as usize, src.get() as usize);
    // Fully `fill` at pos 0, approaching `src` towards the picture.
    T::put(((fill * 256 * (len - pos) / len + src * 256 * pos / len) >> 8) as i32)
}

#[inline]
fn fade_out<T: Sample>(fill: T, src: T, pos: usize, len: usize) -> T {
    let (fill, src) = (fill.get() as usize, src.get() as usize);
    // `src` at pos 0, approaching `fill` towards the edge.
    T::put(((fill * 256 * pos / len + src * 256 * (len - pos) / len) >> 8) as i32)
}

fn fill_plane<T: Sample>(p: &mut Plane, g: Geo, mode: Mode, fill: T) {
    let Geo { w, h, l, r, t, b } = g;
    if w == 0 || h == 0 {
        return;
    }
    let s = p.stride;
    match mode {
        Mode::Fixed => {
            for y in 0..h {
                let row = &mut T::row_mut(&mut p.data[y * s..])[..w];
                if y < t || y >= h - b {
                    row.fill(fill);
                } else {
                    row[..l].fill(fill);
                    row[w - r..].fill(fill);
                }
            }
        }
        Mode::Fade => {
            for y in 0..t {
                for v in &mut T::row_mut(&mut p.data[y * s..])[..w] {
                    *v = fade_in(fill, *v, y, t);
                }
            }
            for i in 0..b {
                let y = h - b + i;
                for v in &mut T::row_mut(&mut p.data[y * s..])[..w] {
                    *v = fade_out(fill, *v, i, b);
                }
            }
            for y in 0..h {
                let row = &mut T::row_mut(&mut p.data[y * s..])[..w];
                for x in 0..l {
                    row[x] = fade_in(fill, row[x], x, l);
                }
                for i in 0..r {
                    row[w - r + i] = fade_out(fill, row[w - r + i], i, r);
                }
            }
        }
        _ => {
            for y in t..h - b {
                fill_row(&mut T::row_mut(&mut p.data[y * s..])[..w], g, mode);
            }
            let last = h - 1;
            for y in 0..t {
                let src = match mode {
                    Mode::Smear => t,
                    Mode::Mirror => 2 * t - 1 - y,
                    Mode::Reflect => 2 * t - y,
                    _ => h - b - t + y,
                };
                copy_row(p, w * size_of::<T>(), y, src.min(last));
            }
            for y in 0..b {
                let base = h - b;
                let src = match mode {
                    Mode::Smear => base.saturating_sub(1),
                    Mode::Mirror => base.saturating_sub(1 + y),
                    Mode::Reflect => base.saturating_sub(2 + y),
                    _ => t + y,
                };
                copy_row(p, w * size_of::<T>(), base + y, src.min(last));
            }
        }
    }
}

impl VideoFilter for FillBorders {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(common::planar())
    }

    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        let (w, h) = (input.width, input.height);
        if self.left + self.right > w
            || self.top + self.bottom > h
            || self.left >= w
            || self.right >= w
            || self.top >= h
            || self.bottom >= h
        {
            return Err(Error::arg("fillborders: borders are bigger than the input frame size"));
        }
        if matches!(self.mode, Mode::Mirror | Mode::Reflect)
            && (self.left.max(self.right) > w / 2 || self.top.max(self.bottom) > h / 2)
        {
            return Err(Error::arg("fillborders: borders are bigger than half of the input frame size"));
        }
        Ok(input.clone())
    }

    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        if self.left + self.right + self.top + self.bottom == 0 {
            out.push(frame);
            return Ok(());
        }
        let fmt = frame.format;
        let d = fmt.desc();
        let yuv = rgb_to_yuv_ccir(self.color);
        let c = self.color;
        let fills: [u8; 4] = match d.kind {
            PixelKind::PlanarRgb => [c.g, c.b, c.r, c.a],
            _ => [yuv[0], yuv[1], yuv[2], c.a],
        };
        let (fw, fh) = (frame.width, frame.height);
        for p in 0..(d.planes as usize).min(frame.planes.len()) {
            let chroma = common::is_chroma_plane(fmt, p);
            let (hs, vs) = if chroma { (d.log2_cw as usize, d.log2_ch as usize) } else { (0, 0) };
            let (w, h) = common::plane_dims(fmt, p, fw, fh);
            let g = Geo { w, h, l: self.left >> hs, r: self.right >> hs, t: self.top >> vs, b: self.bottom >> vs };
            if g.l + g.r > w || g.t + g.b > h {
                continue;
            }
            let fill = (fills[p.min(3)] as i32) << (d.depth - 8);
            by_depth!(fmt, T => fill_plane(&mut frame.planes[p], g, self.mode, T::put(fill)));
        }
        out.push(frame);
        Ok(())
    }
}

fn make(o: &Options) -> Result<Box<dyn Filter>> {
    common::check_known("fillborders", o, &["left", "right", "top", "bottom", "mode", "color"])?;
    let max = i32::MAX as i64;
    let mode = common::opt_enum(
        o,
        &["mode"],
        &[("smear", 0), ("mirror", 1), ("fixed", 2), ("reflect", 3), ("wrap", 4), ("fade", 5), ("margins", 6)],
        0,
    )?;
    let mode = match mode {
        0 => Mode::Smear,
        1 => Mode::Mirror,
        2 => Mode::Fixed,
        3 => Mode::Reflect,
        4 => Mode::Wrap,
        5 => Mode::Fade,
        _ => return Err(Error::unsupported("fillborders: mode 'margins' is not implemented")),
    };
    Ok(common::wrap(FillBorders {
        left: common::opt_i64_range(o, &["left"], 0, 0, max)? as usize,
        right: common::opt_i64_range(o, &["right"], 0, 0, max)? as usize,
        top: common::opt_i64_range(o, &["top"], 0, 0, max)? as usize,
        bottom: common::opt_i64_range(o, &["bottom"], 0, 0, max)? as usize,
        mode,
        color: Rgba::parse(common::opt_str(o, &["color"], "black"))?,
    }))
}

pub fn register(reg: &mut Registry) {
    common::add(
        reg,
        "fillborders",
        "Fill borders of the input video.",
        &["left", "right", "top", "bottom", "mode", "color"],
        make,
    );
}

#[cfg(test)]
mod tests {
    use crate::testutil::*;
    use fffmpeg_core::PixelFormat;

    #[test]
    fn identity_and_errors() {
        assert_identity("fillborders", "", PixelFormat::Yuv420p);
        assert_identity("fillborders", "0:0:0:0:mirror", PixelFormat::Gbrp);
        assert_timestamps("fillborders", "4:4:4:4:fixed:red", PixelFormat::Yuv420p);
        let f = pattern(PixelFormat::Yuv420p, 32, 32, 0);
        assert!(run("fillborders", "left=40", vec![f.clone()]).is_err());
        assert!(run("fillborders", "left=20:mode=mirror", vec![f.clone()]).is_err());
        assert!(run("fillborders", "mode=margins", vec![f.clone()]).is_err());
        assert!(run("fillborders", "left=-1", vec![f]).is_err());
    }

    #[test]
    fn smear_and_fixed_known_values() {
        let mut f = solid(PixelFormat::Gray8, 6, 4, &[0]);
        for y in 0..4 {
            for x in 0..6 {
                f.planes[0].data[y * 6 + x] = (10 * y + x) as u8;
            }
        }
        let o = &run_ok("fillborders", "left=2:right=1:top=1:bottom=1:mode=smear", vec![f.clone()])[0];
        assert_eq!(o.planes[0].row(0), &[12, 12, 12, 13, 14, 14]);
        assert_eq!(o.planes[0].row(1), &[12, 12, 12, 13, 14, 14]);
        assert_eq!(o.planes[0].row(3), &[22, 22, 22, 23, 24, 24]);
        let o = &run_ok("fillborders", "2:1:1:1:fixed:white", vec![f.clone()])[0];
        assert_eq!(o.planes[0].row(0), &[235; 6]);
        assert_eq!(o.planes[0].row(2), &[235, 235, 22, 23, 24, 235]);
        let o = &run_ok("fillborders", "2:1:1:1:wrap", vec![f.clone()])[0];
        assert_eq!(o.planes[0].row(1), &[13, 14, 12, 13, 14, 12]);
        let o = &run_ok("fillborders", "2:1:1:1:reflect", vec![f])[0];
        assert_eq!(o.planes[0].row(1), &[14, 13, 12, 13, 14, 13]);
    }

    #[test]
    fn exact_vs_ffmpeg() {
        use PixelFormat::*;
        for mode in ["smear", "mirror", "fixed", "reflect", "wrap", "fade"] {
            for (fmt, geo) in [
                (Yuv420p, "left=6:right=4:top=4:bottom=6"),
                (Yuv420p, "left=5:right=3:top=3:bottom=7"),
                (Yuv444p, "left=7:right=1:top=0:bottom=9"),
                (Yuv422p, "left=0:right=9:top=5:bottom=0"),
                (Gray8, "left=3:right=3:top=3:bottom=3"),
                (Gbrp, "left=9:right=2:top=1:bottom=8"),
                (Yuva420p, "left=6:right=4:top=4:bottom=6"),
            ] {
                let args = format!("{geo}:mode={mode}:color=0x30a0f0@0.6");
                let frames = clip(fmt, 64, 48, 1);
                let vf = format!("fillborders={args}");
                let Some(theirs) = ffmpeg_vf(&vf, &frames) else {
                    eprintln!("skipping: ffmpeg not found");
                    return;
                };
                let ours = run_ok("fillborders", &args, frames);
                assert!(
                    same_pixels(&ours[0], &theirs[0]),
                    "{vf} on {fmt}: max diff {}",
                    max_diff(&ours[0], &theirs[0])
                );
            }
        }
    }
}
