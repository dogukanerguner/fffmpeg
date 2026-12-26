//! `colormatrix`: convert YUV between colour matrices (BT.709, FCC, BT.601, SMPTE-240M,
//! BT.2020) directly in YUV with 16-bit fixed point coefficients.
use crate::common::{self, VideoFilter};
use fffmpeg_core::{ColorMatrix, Error, Filter, LinkInfo, Options, PixelFormat, Registry, Result, VideoFrame};
use rayon::prelude::*;

const MODES: &[(&str, i64)] = &[
    ("bt709", 0),
    ("fcc", 1),
    ("bt601", 2),
    ("bt470", 2),
    ("bt470bg", 2),
    ("smpte170m", 2),
    ("smpte240m", 3),
    ("bt2020", 4),
];

/// (Kr, Kg, Kb) per mode.
const COEFFS: [(f64, f64, f64); 5] = [
    (0.2126, 0.7152, 0.0722),
    (0.30, 0.59, 0.11),
    (0.299, 0.587, 0.114),
    (0.212, 0.701, 0.087),
    (0.2627, 0.6780, 0.0593),
];

struct ColorMatrixFilter {
    src: i64,
    dst: i64,
}

pub fn register(reg: &mut Registry) {
    common::add(reg, "colormatrix", "Convert color matrix.", &["src", "dst"], make);
}

fn make(o: &Options) -> Result<Box<dyn Filter>> {
    common::check_known("colormatrix", o, &["src", "dst"])?;
    let src = common::opt_enum(o, &["src"], MODES, -1)?;
    let dst = common::opt_enum(o, &["dst"], MODES, -1)?;
    if dst == -1 {
        return Err(Error::arg("colormatrix: unspecified destination color space"));
    }
    if src == dst {
        return Err(Error::arg("colormatrix: source and destination color space must not be identical"));
    }
    Ok(common::wrap(ColorMatrixFilter { src, dst }))
}

type M3 = [[f64; 3]; 3];
/// Per-thread row buffers of the luma pass.
type Scratch = (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>);

fn rgb_to_yuv((kr, kg, kb): (f64, f64, f64)) -> M3 {
    let (bs, rs) = (0.5 / (1.0 - kb), 0.5 / (1.0 - kr));
    [[kr, kg, kb], [-kr * bs, -kg * bs, (1.0 - kb) * bs], [(1.0 - kr) * rs, -kg * rs, -kb * rs]]
}

fn yuv_to_rgb((kr, kg, kb): (f64, f64, f64)) -> M3 {
    [
        [1.0, 0.0, 2.0 * (1.0 - kr)],
        [1.0, -2.0 * kb * (1.0 - kb) / kg, -2.0 * kr * (1.0 - kr) / kg],
        [1.0, 2.0 * (1.0 - kb), 0.0],
    ]
}

/// The six chroma-dependent coefficients (c2..c7) of the `src` → `dst` conversion, ×65536.
fn coefficients(src: usize, dst: usize) -> [i32; 6] {
    let (a, b) = (rgb_to_yuv(COEFFS[dst]), yuv_to_rgb(COEFFS[src]));
    let mut m = [[0f64; 3]; 3];
    for (i, row) in m.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    let q = |x: f64| (65536.0 * x + 0.5).floor() as i32;
    [q(m[0][1]), q(m[0][2]), q(m[1][1]), q(m[1][2]), q(m[2][1]), q(m[2][2])]
}

fn mode_of(m: ColorMatrix) -> Option<i64> {
    match m {
        ColorMatrix::Bt709 => Some(0),
        ColorMatrix::Bt601 | ColorMatrix::Smpte170m => Some(2),
        ColorMatrix::Bt2020 => Some(4),
        ColorMatrix::Unspecified => None,
    }
}

fn matrix_of(mode: i64) -> ColorMatrix {
    match mode {
        0 => ColorMatrix::Bt709,
        2 => ColorMatrix::Bt601,
        4 => ColorMatrix::Bt2020,
        _ => ColorMatrix::Unspecified,
    }
}

impl VideoFilter for ColorMatrixFilter {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(common::fmts(&[common::YUV8, common::YUVA8]))
    }

    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        let mut out = input.clone();
        out.color.matrix = matrix_of(self.dst);
        Ok(out)
    }

    fn filter(&mut self, mut f: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let src = if self.src >= 0 {
            self.src
        } else {
            mode_of(f.color.matrix).ok_or_else(|| {
                Error::arg("colormatrix: input frame does not specify a supported colorspace, and none has been specified as source either")
            })?
        };
        if src == self.dst {
            // Nothing to convert (only reachable when the source comes from the frame).
            out.push(f);
            return Ok(());
        }
        let [c2, c3, c4, c5, c6, c7] = coefficients(src as usize, self.dst as usize);
        let d = f.format.desc();
        let (hs, vs) = (d.log2_cw as usize, d.log2_ch as usize);
        let (w, h) = (f.width, f.height);
        let (cw, ch) = common::plane_dims(f.format, 1, w, h);
        let mut yp = super::take_plane(&mut f, 0);
        let mut up = super::take_plane(&mut f, 1);
        let mut vp = super::take_plane(&mut f, 2);
        {
            // (65536·(Y−16) + uv) >> 16 = Y + ((uv >> 16) − 16): a per-chroma-sample offset.
            let (u, v) = (&up, &vp);
            let ys = yp.stride.max(1);
            // The offset is split into an unsigned "add" and "subtract" byte per luma sample
            // so that the luma loop is two saturating byte operations.
            let work = |(y, row): (usize, &mut [u8]), (add, sub, ca, cs): &mut Scratch| {
                let cy = (y >> vs).min(ch - 1);
                let (ur, vr) = (&u.row(cy)[..cw], &v.row(cy)[..cw]);
                // Offsets at chroma resolution ...
                ca.resize(cw, 0);
                cs.resize(cw, 0);
                for (((a, s), &uu), &vv) in ca.iter_mut().zip(cs.iter_mut()).zip(ur).zip(vr) {
                    let o = ((c2 * (uu as i32 - 128) + c3 * (vv as i32 - 128) + 1081344) >> 16) - 16;
                    *a = o.clamp(0, 255) as u8;
                    *s = (-o).clamp(0, 255) as u8;
                }
                // ... applied at luma resolution.
                let row = &mut row[..w];
                let (add, sub): (&[u8], &[u8]) = match hs {
                    0 => (ca, cs),
                    1 => {
                        add.resize(2 * cw, 0);
                        sub.resize(2 * cw, 0);
                        for (d, &s) in add.chunks_exact_mut(2).zip(ca.iter()) {
                            d[0] = s;
                            d[1] = s;
                        }
                        for (d, &s) in sub.chunks_exact_mut(2).zip(cs.iter()) {
                            d[0] = s;
                            d[1] = s;
                        }
                        (add, sub)
                    }
                    _ => {
                        add.resize(w, 0);
                        sub.resize(w, 0);
                        for (x, (a, s)) in add.iter_mut().zip(sub.iter_mut()).enumerate() {
                            let cx = (x >> hs).min(cw - 1);
                            *a = ca[cx];
                            *s = cs[cx];
                        }
                        (add, sub)
                    }
                };
                for ((yv, &a), &s) in row.iter_mut().zip(add).zip(sub) {
                    *yv = yv.saturating_add(a).saturating_sub(s);
                }
            };
            let init = || (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            if ys * h >= common::PAR_THRESHOLD {
                yp.data.par_chunks_mut(ys).take(h).enumerate().for_each_init(init, |st, item| work(item, st));
            } else {
                let mut st = init();
                yp.data.chunks_mut(ys).take(h).enumerate().for_each(|item| work(item, &mut st));
            }
        }
        let (us, vstride) = (up.stride.max(1), vp.stride.max(1));
        let rows = |(ur, vr): (&mut [u8], &mut [u8])| {
            for (uu, vv) in ur[..cw].iter_mut().zip(&mut vr[..cw]) {
                let (u, v) = (*uu as i32 - 128, *vv as i32 - 128);
                *uu = ((c4 * u + c5 * v + 8421376) >> 16).clamp(0, 255) as u8;
                *vv = ((c6 * u + c7 * v + 8421376) >> 16).clamp(0, 255) as u8;
            }
        };
        if cw * ch >= common::PAR_THRESHOLD {
            up.data.par_chunks_mut(us).zip(vp.data.par_chunks_mut(vstride)).take(ch).for_each(rows);
        } else {
            up.data.chunks_mut(us).zip(vp.data.chunks_mut(vstride)).take(ch).for_each(rows);
        }
        f.planes[0] = yp;
        f.planes[1] = up;
        f.planes[2] = vp;
        f.color.matrix = matrix_of(self.dst);
        out.push(f);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::testutil::*;
    use fffmpeg_core::{ColorMatrix, PixelFormat};

    #[test]
    fn option_errors() {
        let f = clip(PixelFormat::Yuv420p, 16, 16, 1);
        assert!(run("colormatrix", "bt601:bt601", f.clone()).is_err());
        assert!(run("colormatrix", "src=bt601", f.clone()).is_err());
        assert!(run("colormatrix", "bt601:nonsense", f.clone()).is_err());
        // unknown source and untagged frames
        assert!(run("colormatrix", "dst=bt709", f).is_err());
    }

    #[test]
    fn grey_is_preserved_and_tagged() {
        let f = solid(PixelFormat::Yuv420p, 16, 16, &[90, 128, 128]);
        let out = run_ok("colormatrix", "bt601:bt709", vec![f.clone()]);
        assert!(same_pixels(&out[0], &f));
        assert_eq!(out[0].color.matrix, ColorMatrix::Bt709);
        assert_timestamps("colormatrix", "bt709:bt2020", PixelFormat::Yuv422p);
    }

    #[test]
    fn source_from_frame_and_roundtrip() {
        let mut frames = clip(PixelFormat::Yuv444p, 64, 48, 2);
        for f in &mut frames {
            f.color.matrix = ColorMatrix::Bt709;
        }
        let a = run_ok("colormatrix", "dst=bt601", frames.clone());
        let b = run_ok("colormatrix", "bt709:bt601", frames.clone());
        assert!(same_pixels(&a[0], &b[0]));
        // tagged source equal to the destination passes through
        let c = run_ok("colormatrix", "dst=bt709", frames.clone());
        assert!(same_pixels(&c[0], &frames[0]));
        // there and back again is close to the original
        let back = run_ok("colormatrix", "bt601:bt709", b);
        assert!(min_psnr(&back, &frames) > 44.0);
        assert!(!same_pixels(&a[0], &frames[0]));
    }

    #[test]
    fn matches_ffmpeg() {
        for fmt in [PixelFormat::Yuv420p, PixelFormat::Yuv422p, PixelFormat::Yuv444p] {
            let frames = clip(fmt, 96, 64, 2);
            for (s, d) in [
                ("bt601", "bt709"),
                ("bt709", "bt601"),
                ("bt709", "bt2020"),
                ("smpte240m", "fcc"),
                ("bt2020", "smpte170m"),
            ] {
                let a = format!("{s}:{d}");
                assert_matches_ffmpeg("colormatrix", &a, &format!("colormatrix={a}"), &frames, 100.0);
            }
        }
    }
}
