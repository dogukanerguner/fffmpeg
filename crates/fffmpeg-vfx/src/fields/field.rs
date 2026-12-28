//! Field shuffling without interpolation: `field` (extract one field) and `il`
//! (interleave / deinterleave the fields of each plane).
use crate::common::{check_known, like, opt_bool, opt_enum, par_rows, planar, VideoFilter};
use fffmpeg_core::{LinkInfo, Options, PixelFormat, Result, VideoFrame};

/// `field=type=top|bottom`: keep every second line, halving the height.
pub struct Field {
    bottom: usize,
}

impl Field {
    pub fn new(o: &Options) -> Result<Field> {
        check_known("field", o, &["type"])?;
        Ok(Field { bottom: opt_enum(o, &["type"], &[("top", 0), ("bottom", 1)], 0)? as usize })
    }
    fn out_height(&self, h: usize) -> usize {
        ((h + 1 - self.bottom) / 2).max(1)
    }
}

impl VideoFilter for Field {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(planar())
    }
    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        let mut o = input.clone();
        o.height = self.out_height(input.height);
        Ok(o)
    }
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let fmt = frame.format;
        let oh = self.out_height(frame.height);
        let mut o = VideoFrame::new(fmt, frame.width, oh);
        o.copy_props(&frame);
        for p in 0..fmt.desc().planes as usize {
            let w = fmt.plane_row_bytes(p, frame.width);
            let (sh, dh) = (fmt.plane_height(p, frame.height), fmt.plane_height(p, oh));
            let src = &frame.planes[p];
            let bottom = self.bottom;
            par_rows(&mut o.planes[p], dh, |y, row| {
                let sy = (2 * y + bottom).min(sh - 1);
                row[..w].copy_from_slice(&src.data[sy * src.stride..sy * src.stride + w]);
            });
        }
        out.push(o);
        Ok(())
    }
}

const NONE: i64 = 0;
const INTERLEAVE: i64 = 1;
const DEINTERLEAVE: i64 = 2;
const MODES: &[(&str, i64)] = &[
    ("none", NONE),
    ("interleave", INTERLEAVE),
    ("i", INTERLEAVE),
    ("deinterleave", DEINTERLEAVE),
    ("d", DEINTERLEAVE),
];

/// `il`: move the two fields of a plane between "woven" and "stacked" layouts.
pub struct Il {
    /// (mode, swap) for luma, chroma, alpha.
    cfg: [(i64, bool); 3],
}

impl Il {
    pub fn new(o: &Options) -> Result<Il> {
        check_known(
            "il",
            o,
            &[
                "luma_mode",
                "l",
                "chroma_mode",
                "c",
                "alpha_mode",
                "a",
                "luma_swap",
                "ls",
                "chroma_swap",
                "cs",
                "alpha_swap",
                "as",
            ],
        )?;
        Ok(Il {
            cfg: [
                (opt_enum(o, &["luma_mode", "l"], MODES, NONE)?, opt_bool(o, &["luma_swap", "ls"], false)?),
                (opt_enum(o, &["chroma_mode", "c"], MODES, NONE)?, opt_bool(o, &["chroma_swap", "cs"], false)?),
                (opt_enum(o, &["alpha_mode", "a"], MODES, NONE)?, opt_bool(o, &["alpha_swap", "as"], false)?),
            ],
        })
    }
    fn is_identity(&self) -> bool {
        self.cfg.iter().all(|c| *c == (NONE, false))
    }
}

impl VideoFilter for Il {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(planar())
    }
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        if self.is_identity() {
            out.push(frame);
            return Ok(());
        }
        let fmt = frame.format;
        let mut o = like(&frame);
        for p in 0..fmt.desc().planes as usize {
            let (w, h) = (fmt.plane_row_bytes(p, frame.width), fmt.plane_height(p, frame.height));
            // GBR planes are all treated as "luma", like ffmpeg does for RGB.
            let (mode, swap) = match p {
                3 => self.cfg[2],
                1 | 2 if fmt.is_yuv() => self.cfg[1],
                _ => self.cfg[0],
            };
            let (a, b) = (swap as usize, 1 - swap as usize);
            let m = h / 2;
            let src = &frame.planes[p];
            par_rows(&mut o.planes[p], h, |y, row| {
                // Source row for output row y (the last row of an odd plane stays put).
                let sy = if y >= 2 * m {
                    y
                } else {
                    match mode {
                        DEINTERLEAVE => {
                            if y < m {
                                y * 2 + a
                            } else {
                                (y - m) * 2 + b
                            }
                        }
                        INTERLEAVE => {
                            if y & 1 == a {
                                y / 2
                            } else {
                                y / 2 + m
                            }
                        }
                        _ => (y & !1) + if y & 1 == 0 { a } else { b },
                    }
                };
                row[..w].copy_from_slice(&src.data[sy * src.stride..sy * src.stride + w]);
            });
        }
        out.push(o);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::testutil::*;
    use fffmpeg_core::PixelFormat;

    #[test]
    fn field_extracts_lines() {
        let f = pattern(PixelFormat::Yuv444p, 16, 9, 0);
        let top = run_ok("field", "", vec![f.clone()]);
        let bot = run_ok("field", "type=bottom", vec![f.clone()]);
        assert_eq!((top[0].width, top[0].height), (16, 5));
        assert_eq!((bot[0].width, bot[0].height), (16, 4));
        for p in 0..3 {
            for y in 0..5 {
                assert_eq!(top[0].planes[p].row(y), f.planes[p].row(2 * y));
            }
            for y in 0..4 {
                assert_eq!(bot[0].planes[p].row(y), f.planes[p].row(2 * y + 1));
            }
        }
        assert_eq!(top[0].pts, f.pts);
        let h = Harness::new("field", "bottom", &[&f]).unwrap();
        assert_eq!(h.out_links[0].height, 4);
        assert!(registry().make_filter("field", "type=middle").is_err());
        // Tiny and subsampled pictures.
        for (w, hh) in [(1, 1), (2, 3), (6, 6), (5, 7)] {
            for t in ["top", "bottom"] {
                let o = run_ok("field", t, clip(PixelFormat::Yuv420p, w, hh, 1));
                assert_eq!(o.len(), 1);
            }
        }
    }

    #[test]
    fn field_matches_ffmpeg() {
        let frames = clip(PixelFormat::Yuv420p, 64, 48, 2);
        for t in ["top", "bottom"] {
            let Some(theirs) = ffmpeg_vf_ex(&format!("field={t}"), &frames, PixelFormat::Yuv420p, 64, 24, &[]) else {
                eprintln!("skipping: ffmpeg not found");
                return;
            };
            let ours = run_ok("field", t, frames.clone());
            assert!(ours.iter().zip(&theirs).all(|(a, b)| same_pixels(a, b)), "field={t}");
        }
    }

    #[test]
    fn il_identity_and_roundtrip() {
        assert_identity("il", "", PixelFormat::Yuv420p);
        assert_identity("il", "l=none:c=none", PixelFormat::Gbrp);
        assert_timestamps("il", "l=d:c=d", PixelFormat::Yuv420p);
        for fmt in [PixelFormat::Yuv420p, PixelFormat::Yuva444p, PixelFormat::Gray8] {
            for (w, h) in [(16, 12), (7, 9), (1, 1)] {
                let src = clip(fmt, w, h, 2);
                let d = run_ok("il", "l=d:c=d:a=d", src.clone());
                let back = run_ok("il", "l=i:c=i:a=i", d.clone());
                for (a, b) in src.iter().zip(&back) {
                    assert!(same_pixels(a, b), "{fmt} {w}x{h}");
                }
                // Swapping twice is the identity too.
                let s = run_ok("il", "ls=1:cs=1:as=1", run_ok("il", "ls=1:cs=1:as=1", src.clone()));
                assert!(src.iter().zip(&s).all(|(a, b)| same_pixels(a, b)));
            }
        }
        // Deinterleave puts even lines on top.
        let f = pattern(PixelFormat::Gray8, 8, 8, 0);
        let d = run_ok("il", "l=d", vec![f.clone()]);
        assert_eq!(d[0].planes[0].row(1), f.planes[0].row(2));
        assert_eq!(d[0].planes[0].row(4), f.planes[0].row(1));
    }

    #[test]
    fn il_matches_ffmpeg() {
        let frames = clip(PixelFormat::Yuv420p, 64, 48, 2);
        for args in ["l=d:c=d", "l=i:c=d:ls=1", "luma_swap=1", "c=i:cs=1"] {
            let Some(theirs) = ffmpeg_vf(&format!("il={args}"), &frames) else {
                eprintln!("skipping: ffmpeg not found");
                return;
            };
            let ours = run_ok("il", args, frames.clone());
            assert!(ours.iter().zip(&theirs).all(|(a, b)| same_pixels(a, b)), "il={args}");
        }
    }
}
