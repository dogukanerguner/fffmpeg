//! `fade`: fade the picture in from / out to a colour (or fade the alpha channel).
use crate::color::Rgba;
use crate::common::{self, by_depth, Sample, VideoFilter};
use fffmpeg_core::pixconv::rgb8_layout;
use fffmpeg_core::{
    rescale, Filter, LinkInfo, Options, PixelFormat, PixelKind, Rational, Registry, Result, VideoFrame,
};

const FULL: i32 = 65535;

#[derive(Clone, Copy, PartialEq)]
enum State {
    Waiting,
    Fading,
    Done,
}

struct Fade {
    out: bool,
    start_frame: i64,
    nb_frames: i64,
    alpha: bool,
    start_time: f64,
    duration: f64,
    color: Rgba,
    black: bool,
    // runtime
    state: State,
    n: i64,
}

pub fn register(reg: &mut Registry) {
    common::add(
        reg,
        "fade",
        "Fade in/out input video.",
        &["type", "start_frame", "nb_frames", "alpha", "start_time", "duration", "color"],
        make,
    );
}

fn make(o: &Options) -> Result<Box<dyn Filter>> {
    common::check_known(
        "fade",
        o,
        &[
            "type",
            "t",
            "start_frame",
            "s",
            "nb_frames",
            "n",
            "alpha",
            "start_time",
            "st",
            "duration",
            "d",
            "color",
            "c",
        ],
    )?;
    let out = common::opt_enum(o, &["type", "t"], &[("in", 0), ("out", 1)], 0)? == 1;
    let start_frame = common::opt_i64_range(o, &["start_frame", "s"], 0, 0, i32::MAX as i64)?;
    let nb_frames = common::opt_i64_range(o, &["nb_frames", "n"], 25, 1, i32::MAX as i64)?;
    let alpha = common::opt_bool(o, &["alpha"], false)?;
    let start_time = common::opt_time(o, &["start_time", "st"], 0.0)?;
    let duration = common::opt_time(o, &["duration", "d"], 0.0)?.max(0.0);
    let color = Rgba::parse(common::opt_str(o, &["color", "c"], "black"))?;
    let black = color.r == 0 && color.g == 0 && color.b == 0;
    Ok(common::wrap(Fade {
        out,
        start_frame,
        nb_frames,
        alpha,
        start_time,
        duration,
        color,
        black,
        state: State::Waiting,
        n: 0,
    }))
}

const RGB_ALPHA: &[PixelFormat] = &[PixelFormat::Rgba, PixelFormat::Bgra, PixelFormat::Argb, PixelFormat::Abgr];

impl Fade {
    /// Fade factor (0 = fully faded, 65535 = untouched) for the next frame.
    ///
    /// A fade given by frame count advances by `65536 / nb_frames` per frame; a fade
    /// given by `duration` is linear in the timestamp, with start and duration rounded to
    /// the frame's time base (both exactly as ffmpeg does).
    fn factor(&mut self, f: &VideoFrame) -> i32 {
        let n = self.n;
        self.n += 1;
        let to_ticks = |secs: f64| rescale((secs * 1e6).round() as i64, Rational::MICROS, f.time_base);
        let pts = f.pts.unwrap_or(-1);
        let start_pts = to_ticks(self.start_time);
        let mut factor: i64 = 0;
        if self.state == State::Waiting && pts >= start_pts && n >= self.start_frame {
            self.state = State::Fading;
            if self.start_time != 0.0 && self.start_frame == 0 {
                self.start_frame = n;
            }
        }
        if self.state == State::Fading {
            if self.duration > 0.0 {
                let dur = to_ticks(self.duration);
                if dur <= 0 || pts >= start_pts.saturating_add(dur) {
                    self.state = State::Done;
                } else {
                    factor = ((pts - start_pts) as i128 * FULL as i128 / dur as i128) as i64;
                }
            } else {
                factor = (n - self.start_frame).saturating_mul(65536 / self.nb_frames);
                if n >= self.start_frame + self.nb_frames {
                    self.state = State::Done;
                }
            }
        }
        if self.state == State::Done {
            factor = FULL as i64;
        }
        let f = factor.clamp(0, FULL as i64) as i32;
        if self.out {
            FULL - f
        } else {
            f
        }
    }
}

/// `((v - level) * factor + (level << 16) + 32768) >> 16` over a whole plane.
fn fade_plane(f: &mut VideoFrame, p: usize, factor: i32, level: i32, round: i32) {
    let (w, h) = (
        f.format.plane_row_bytes(p, f.width) / f.format.desc().depth.div_ceil(8) as usize,
        f.format.plane_height(p, f.height),
    );
    let add = ((level as i64) << 16) + round as i64;
    by_depth!(f.format, T => common::par_rows(&mut f.planes[p], h, |_, row| {
        for v in &mut T::row_mut(row)[..w] {
            *v = T::put((((v.get() - level) as i64 * factor as i64 + add) >> 16) as i32);
        }
    }));
}

fn lut_to(c: u8, factor: i32) -> [u8; 256] {
    let mut l = [0u8; 256];
    let c = c as i32;
    for (i, v) in l.iter_mut().enumerate() {
        *v = (((c << 16) + (i as i32 - c) * factor + (1 << 15)) >> 16).clamp(0, 255) as u8;
    }
    l
}

impl VideoFilter for Fade {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(if self.alpha {
            common::fmts(&[common::YUVA8, RGB_ALPHA, &[PixelFormat::Gbrap], common::YUVA10, common::YUVA12])
        } else if self.black {
            common::fmts(&[
                common::YUV8,
                common::YUVA8,
                &[PixelFormat::Gray8],
                common::RGB8,
                common::GBR8,
                common::YUV10,
                common::YUV12,
                common::YUVA10,
                common::YUVA12,
            ])
        } else {
            common::fmts(&[common::RGB8, common::GBR8])
        })
    }

    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        self.state = State::Waiting;
        self.n = 0;
        Ok(input.clone())
    }

    fn filter(&mut self, mut f: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let factor = self.factor(&f);
        if factor >= FULL {
            out.push(f);
            return Ok(());
        }
        let fmt = f.format;
        let d = fmt.desc();
        if self.alpha {
            match d.kind {
                PixelKind::PackedRgb => {
                    let (_, _, _, a, step) = rgb8_layout(fmt).unwrap_or((0, 1, 2, Some(3), 4));
                    let a = a.unwrap_or(3);
                    let (w, h) = (f.width, f.height);
                    common::par_rows(&mut f.planes[0], h, |_, row| {
                        for px in row[..w * step].chunks_exact_mut(step) {
                            px[a] = ((px[a] as i32 * factor + 32768) >> 16) as u8;
                        }
                    });
                }
                _ => fade_plane(&mut f, 3, factor, 0, 32768),
            }
        } else {
            match d.kind {
                PixelKind::PackedRgb if self.black => fade_plane(&mut f, 0, factor, 0, 32768),
                PixelKind::PackedRgb => {
                    let (r, g, b, _, step) = rgb8_layout(fmt).unwrap_or((0, 1, 2, None, 3));
                    let (lr, lg, lb) =
                        (lut_to(self.color.r, factor), lut_to(self.color.g, factor), lut_to(self.color.b, factor));
                    let (w, h) = (f.width, f.height);
                    common::par_rows(&mut f.planes[0], h, |_, row| {
                        for px in row[..w * step].chunks_exact_mut(step) {
                            px[r] = lr[px[r] as usize];
                            px[g] = lg[px[g] as usize];
                            px[b] = lb[px[b] as usize];
                        }
                    });
                }
                PixelKind::PlanarRgb => {
                    let cols = [self.color.g, self.color.b, self.color.r];
                    let (w, h) = (f.width, f.height);
                    for (p, c) in cols.iter().enumerate() {
                        if self.black {
                            fade_plane(&mut f, p, factor, 0, 32768);
                        } else {
                            common::apply_lut(&mut f.planes[p], w, h, &lut_to(*c, factor));
                        }
                    }
                }
                _ => {
                    // Like ffmpeg, only limited-range YUV without alpha fades to luma 16;
                    // gray, YUVA and full-range pictures fade to 0.
                    let unit = 1 << (d.depth - 8);
                    let chroma_round = if d.depth > 8 { 32768 } else { 32759 };
                    let level =
                        if (common::YUV8.contains(&fmt) || d.depth > 8) && !f.color.is_full() { 16 * unit } else { 0 };
                    fade_plane(&mut f, 0, factor, level, 32768);
                    if d.kind == PixelKind::PlanarYuv {
                        fade_plane(&mut f, 1, factor, 128 * unit, chroma_round);
                        fade_plane(&mut f, 2, factor, 128 * unit, chroma_round);
                    }
                }
            }
        }
        out.push(f);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::testutil::*;
    use fffmpeg_core::PixelFormat;

    #[test]
    fn identity_outside_range() {
        // Fade-in that ended before the clip begins / fade-out that starts after it.
        assert_identity("fade", "out:100:10", PixelFormat::Yuv420p);
        assert_identity("fade", "out:st=50:d=1", PixelFormat::Yuv444p);
        assert_identity("fade", "t=out:s=100:n=5:alpha=1", PixelFormat::Yuva420p);
    }

    #[test]
    fn timestamps() {
        assert_timestamps("fade", "in:0:10", PixelFormat::Yuv420p);
        assert_timestamps("fade", "in:0:10:color=red", PixelFormat::Rgb24);
    }

    #[test]
    fn black_at_start_and_full_at_end() {
        let out = run_ok("fade", "in:0:4", clip(PixelFormat::Yuv420p, 32, 16, 6));
        assert!(out[0].planes[0].data.iter().all(|v| *v == 16));
        assert!(out[0].planes[1].data.iter().all(|v| *v == 128));
        assert!(same_pixels(&out[5], &pattern(PixelFormat::Yuv420p, 32, 16, 5)));
        let out = run_ok("fade", "out:1:4", clip(PixelFormat::Yuv420p, 32, 16, 7));
        assert!(same_pixels(&out[0], &pattern(PixelFormat::Yuv420p, 32, 16, 0)));
        assert!(out[6].planes[0].data.iter().all(|v| *v == 16));
        // known value: factor = 2 * 16384
        let out = run_ok("fade", "in:0:4", vec![solid(PixelFormat::Yuv444p, 4, 4, &[200, 200, 60]); 3]);
        assert_eq!((out[2].planes[0].data[0], out[2].planes[1].data[0], out[2].planes[2].data[0]), (108, 164, 94));
    }

    #[test]
    fn colour_and_alpha() {
        let src = vec![solid(PixelFormat::Rgba, 4, 1, &[10, 100, 200, 250]); 5];
        let out = run_ok("fade", "in:0:4:color=red", src.clone());
        assert_eq!(&out[0].planes[0].data[..4], &[255, 0, 0, 250]);
        assert_eq!(&out[1].planes[0].data[..4], &[194, 25, 50, 250]);
        let out = run_ok("fade", "in:0:4:alpha=1", src.clone());
        assert_eq!(&out[1].planes[0].data[..4], &[10, 100, 200, 63]);
        let out = run_ok("fade", "in:0:4", src);
        assert_eq!(&out[1].planes[0].data[..4], &[3, 25, 50, 63]);
    }

    #[test]
    fn bad_options() {
        assert!(run("fade", "sideways", clip(PixelFormat::Yuv420p, 8, 8, 1)).is_err());
        assert!(run("fade", "in:0:0", clip(PixelFormat::Yuv420p, 8, 8, 1)).is_err());
        assert!(run("fade", "bogus=1", clip(PixelFormat::Yuv420p, 8, 8, 1)).is_err());
    }

    #[test]
    fn matches_ffmpeg() {
        let frames = clip(PixelFormat::Yuv420p, 96, 64, 12);
        for (args, min) in [
            ("in:2:5", 100.0),
            ("out:2:5", 100.0),
            ("t=in:st=0.1:d=0.22", 100.0),
            ("t=out:st=0.1:d=0.2", 100.0),
            ("in:st=0.12:n=4", 100.0),
            ("out:s=3:n=6", 100.0),
        ] {
            assert_matches_ffmpeg("fade", args, &format!("fade={args}"), &frames, min);
        }
        let y444 = clip(PixelFormat::Yuva444p, 64, 48, 8);
        assert_matches_ffmpeg("fade", "in:1:5:alpha=1", "fade=in:1:5:alpha=1", &y444, 100.0);
        assert_matches_ffmpeg("fade", "out:1:5", "fade=out:1:5", &y444, 100.0);
        let rgb = clip(PixelFormat::Rgb24, 64, 48, 8);
        assert_matches_ffmpeg("fade", "in:1:5:color=orange", "fade=in:1:5:color=orange", &rgb, 100.0);
        assert_matches_ffmpeg("fade", "out:1:5", "fade=out:1:5", &rgb, 100.0);
        let rgba = clip(PixelFormat::Bgra, 64, 48, 8);
        assert_matches_ffmpeg("fade", "out:1:5:color=white", "fade=out:1:5:color=white", &rgba, 100.0);
        assert_matches_ffmpeg("fade", "out:1:5:alpha=1", "fade=out:1:5:alpha=1", &rgba, 100.0);
        let gbr = clip(PixelFormat::Gbrp, 64, 48, 8);
        assert_matches_ffmpeg("fade", "in:1:5", "fade=in:1:5", &gbr, 100.0);
        let gray = clip(PixelFormat::Gray8, 64, 48, 8);
        assert_matches_ffmpeg("fade", "in:1:5", "fade=in:1:5", &gray, 100.0);
    }
}
