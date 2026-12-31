//! `negate`: invert the selected components.
use super::map_rgb;
use crate::common::{self, Sample, VideoFilter};
use fffmpeg_core::{Filter, Options, PixelFormat, Registry, Result, VideoFrame};

pub fn register(reg: &mut Registry) {
    common::add(reg, "negate", "Negate input video.", &["components", "negate_alpha"], make);
}

const Y: i64 = 0x10;
const U: i64 = 0x20;
const V: i64 = 0x40;
const R: i64 = 0x01;
const G: i64 = 0x02;
const B: i64 = 0x04;
const A: i64 = 0x08;

fn make(o: &Options) -> Result<Box<dyn Filter>> {
    common::check_known("negate", o, &["components", "negate_alpha"])?;
    let flags = [("y", Y), ("u", U), ("v", V), ("r", R), ("g", G), ("b", B), ("a", A)];
    let comps = common::opt_flags(o, &["components"], &flags, Y | U | V | R | G | B)?;
    let negate_alpha = common::opt_bool(o, &["negate_alpha"], false)?;
    Ok(common::wrap(Negate { comps, negate_alpha }))
}

struct Negate {
    comps: i64,
    /// `negate_alpha`: ffmpeg applies it to planar formats only; in packed RGB with alpha
    /// the alpha bytes are inverted through `components=a` alone.
    negate_alpha: bool,
}

impl VideoFilter for Negate {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(common::fmts(&[
            common::YUV8,
            common::YUVA8,
            &[PixelFormat::Gray8],
            common::RGB8,
            common::GBR8,
            common::YUV10,
            common::YUV12,
            common::YUVA10,
            common::YUVA12,
            common::GRAY_DEEP,
            common::GBR_DEEP,
        ]))
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let fmt = frame.format;
        let (w, h) = (frame.width, frame.height);
        let planar_alpha = if self.negate_alpha { A } else { 0 };
        if fmt.is_rgb() && frame.planes.len() == 1 {
            let c = self.comps;
            let m = [
                if c & R != 0 { 255u8 } else { 0 },
                if c & G != 0 { 255 } else { 0 },
                if c & B != 0 { 255 } else { 0 },
                if c & A != 0 { 255 } else { 0 },
            ];
            if m != [0; 4] {
                map_rgb(&mut frame, |p| [p[0] ^ m[0], p[1] ^ m[1], p[2] ^ m[2], p[3] ^ m[3]]);
            }
        } else {
            // Planes of planar RGB are stored G, B, R(, A).
            let flags = if fmt.is_rgb() { [G, B, R, A] } else { [Y, U, V, A] };
            let comps = self.comps | planar_alpha;
            for p in 0..frame.planes.len().min(4) {
                if comps & flags[p] == 0 {
                    continue;
                }
                let (pw, ph) = common::plane_dims(fmt, p, w, h);
                if fmt.desc().depth > 8 {
                    let max = common::peak(fmt);
                    common::par_rows(&mut frame.planes[p], ph, |_, row| {
                        for v in &mut <[u8; 2]>::row_mut(row)[..pw] {
                            *v = Sample::put(max - v.get());
                        }
                    });
                    continue;
                }
                super::simple_rows(&mut frame.planes[p], pw, ph, |row| {
                    for v in row {
                        *v = !*v;
                    }
                });
            }
        }
        out.push(frame);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::testutil::*;
    use fffmpeg_core::PixelFormat;

    #[test]
    fn inverts() {
        let out = run_ok("negate", "", vec![solid(PixelFormat::Yuva420p, 8, 8, &[10, 20, 30, 40])]);
        let f = &out[0];
        assert!(f.planes[0].data.iter().all(|v| *v == 245));
        assert!(f.planes[1].data.iter().all(|v| *v == 235));
        assert!(f.planes[2].data.iter().all(|v| *v == 225));
        assert!(f.planes[3].data.iter().all(|v| *v == 40));
        // Like ffmpeg: negate_alpha does nothing in packed RGB with alpha, components=a does.
        let out = run_ok("negate", "negate_alpha=1", vec![solid(PixelFormat::Rgba, 8, 8, &[10, 20, 30, 40])]);
        assert_eq!(&out[0].planes[0].data[..4], &[245, 235, 225, 40]);
        let out = run_ok("negate", "components=r+g+b+a", vec![solid(PixelFormat::Rgba, 8, 8, &[10, 20, 30, 40])]);
        assert_eq!(&out[0].planes[0].data[..4], &[245, 235, 225, 215]);
        let out = run_ok("negate", "negate_alpha=1", vec![solid(PixelFormat::Yuva420p, 8, 8, &[10, 20, 30, 40])]);
        assert!(out[0].planes[3].data.iter().all(|v| *v == 215));
        let out = run_ok("negate", "components=g", vec![solid(PixelFormat::Bgr24, 8, 8, &[10, 20, 30])]);
        assert_eq!(&out[0].planes[0].data[..3], &[10, 235, 30]);
        let out = run_ok("negate", "components=r+a", vec![solid(PixelFormat::Gbrap, 8, 8, &[10, 20, 30, 40])]);
        assert_eq!(
            [out[0].planes[0].data[0], out[0].planes[1].data[0], out[0].planes[2].data[0], out[0].planes[3].data[0]],
            [10, 20, 225, 215]
        );
    }

    #[test]
    fn twice_is_identity_and_timestamps() {
        let input = clip(PixelFormat::Yuv420p, 64, 48, 2);
        let once = run_ok("negate", "", input.clone());
        let twice = run_ok("negate", "", once);
        assert!(same_pixels(&twice[0], &input[0]) && same_pixels(&twice[1], &input[1]));
        assert_identity("negate", "components=0", PixelFormat::Yuv420p);
        assert_timestamps("negate", "", PixelFormat::Rgb24);
    }

    #[test]
    fn matches_ffmpeg_exactly() {
        for fmt in [PixelFormat::Yuv420p, PixelFormat::Rgb24, PixelFormat::Yuva420p] {
            let frames = clip(fmt, 96, 64, 2);
            if let Some(db) = assert_matches_ffmpeg("negate", "", "negate", &frames, 99.0) {
                assert!(db.is_infinite());
            }
        }
        let frames = clip(PixelFormat::Rgba, 96, 64, 2);
        for args in ["negate_alpha=1", "components=r+g+b+a"] {
            if let Some(db) = assert_matches_ffmpeg("negate", args, &format!("negate={args}"), &frames, 99.0) {
                assert!(db.is_infinite());
            }
        }
    }
}
