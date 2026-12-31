//! Alpha blending of solid colours through a coverage mask onto 8-bit frames:
//! planar YUV(A) with any chroma subsampling, gray, planar GBR(A) and packed RGB(A).
//!
//! Chroma planes are blended with the mask averaged over each chroma sample's luma
//! footprint, so text edges stay clean on 4:2:0 material without an RGB round-trip.
use crate::color::Rgba;
use crate::common;
use fffmpeg_core::pixconv::rgb8_layout;
use fffmpeg_core::{ColorInfo, PixelFormat, PixelKind, VideoFrame};

/// Formats the blender can draw on.
pub fn supported_formats() -> Vec<PixelFormat> {
    common::fmts(&[common::YUV8, common::YUVA8, &[PixelFormat::Gray8], common::RGB8, common::GBR8])
}

/// A colour prepared for one frame: component values in the frame's own colour space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Paint {
    /// Planar formats: value for plane 0, 1, 2. Packed RGB: R, G, B.
    pub v: [u8; 3],
    /// Opacity 0..=255.
    pub a: u8,
}

impl Paint {
    /// Convert `c` for drawing on `frame` (YUV uses the frame's matrix and range).
    pub fn new(frame: &VideoFrame, c: Rgba) -> Paint {
        let v = match frame.format.desc().kind {
            PixelKind::PlanarRgb => [c.g, c.b, c.r],
            PixelKind::PackedRgb => [c.r, c.g, c.b],
            // (full range, with the luma of BT.601)
            PixelKind::Gray => c.to_yuv_for(&ColorInfo::full_range()),
            _ => c.to_yuv_for(&frame.color),
        };
        Paint { v, a: c.a }
    }

    /// The same colour with its opacity scaled by `alpha` (0..=1).
    pub fn faded(self, alpha: f64) -> Paint {
        Paint { v: self.v, a: (self.a as f64 * alpha.clamp(0.0, 1.0)).round() as u8 }
    }
}

/// `round(d + (s - d) * al / 255)`.
#[inline(always)]
pub fn mix(d: u8, s: u8, al: u32) -> u8 {
    let t = d as u32 * (255 - al) + s as u32 * al + 128;
    ((t + (t >> 8)) >> 8) as u8
}

/// `round(a * b / 255)`.
#[inline(always)]
pub fn mul255(a: u32, b: u32) -> u32 {
    let t = a * b + 128;
    (t + (t >> 8)) >> 8
}

/// Blend `paint` over the rectangle `(x, y, w, h)` of `frame`. `alpha(mx, my)` gives the
/// opacity (0..=255, already including the paint's own alpha) of the mask pixel
/// `(mx, my)` relative to the rectangle's origin. Everything is clipped to the frame.
pub fn blit<F>(frame: &mut VideoFrame, paint: &Paint, x: i64, y: i64, w: usize, h: usize, alpha: F)
where
    F: Fn(usize, usize) -> u32,
{
    let (fw, fh) = (frame.width as i64, frame.height as i64);
    let x0 = x.max(0);
    let y0 = y.max(0);
    let x1 = x.saturating_add(w as i64).min(fw);
    let y1 = y.saturating_add(h as i64).min(fh);
    if x1 <= x0 || y1 <= y0 {
        return;
    }
    // Everything below is in frame coordinates; mask coordinate = frame coordinate - (x, y).
    let (x0, y0, x1, y1) = (x0 as usize, y0 as usize, x1 as usize, y1 as usize);
    let (ox, oy) = (x, y);
    let m = |px: usize, py: usize| -> u32 { alpha((px as i64 - ox) as usize, (py as i64 - oy) as usize) };
    let fmt = frame.format;
    let d = fmt.desc();
    match d.kind {
        PixelKind::PackedRgb => {
            let Some((r, g, b, a, step)) = rgb8_layout(fmt) else { return };
            let plane = &mut frame.planes[0];
            let stride = plane.stride;
            for py in y0..y1 {
                let row = &mut plane.data[py * stride..py * stride + fw as usize * step];
                for px in x0..x1 {
                    let al = m(px, py);
                    if al == 0 {
                        continue;
                    }
                    let p = &mut row[px * step..px * step + step];
                    p[r] = mix(p[r], paint.v[0], al);
                    p[g] = mix(p[g], paint.v[1], al);
                    p[b] = mix(p[b], paint.v[2], al);
                    if let Some(a) = a {
                        p[a] = mix(p[a], 255, al);
                    }
                }
            }
        }
        PixelKind::PlanarYuv | PixelKind::PlanarRgb | PixelKind::Gray => {
            let nplanes = (d.planes as usize).min(frame.planes.len());
            let is_yuv = d.kind == PixelKind::PlanarYuv;
            let (hs, vs) = if is_yuv { (d.log2_cw as usize, d.log2_ch as usize) } else { (0, 0) };
            for p in 0..nplanes {
                let value = if p == 3 { 255 } else { paint.v[p] };
                let sub = is_yuv && (p == 1 || p == 2) && (hs > 0 || vs > 0);
                let plane = &mut frame.planes[p];
                let stride = plane.stride;
                if !sub {
                    for py in y0..y1 {
                        let row = &mut plane.data[py * stride + x0..py * stride + x1];
                        for (i, v) in row.iter_mut().enumerate() {
                            let al = m(x0 + i, py);
                            if al != 0 {
                                *v = mix(*v, value, al);
                            }
                        }
                    }
                } else {
                    let shift = (hs + vs) as u32;
                    let round = (1u32 << shift) >> 1;
                    for cy in (y0 >> vs)..=((y1 - 1) >> vs) {
                        let (ly0, ly1) = ((cy << vs).max(y0), ((cy + 1) << vs).min(y1));
                        let row = &mut plane.data[cy * stride..];
                        for cx in (x0 >> hs)..=((x1 - 1) >> hs) {
                            let (lx0, lx1) = ((cx << hs).max(x0), ((cx + 1) << hs).min(x1));
                            let mut sum = 0u32;
                            for py in ly0..ly1 {
                                for px in lx0..lx1 {
                                    sum += m(px, py);
                                }
                            }
                            if sum != 0 {
                                let al = (sum + round) >> shift;
                                row[cx] = mix(row[cx], value, al);
                            }
                        }
                    }
                }
            }
        }
        _ => {}
    }
}

/// Blend a solid rectangle.
pub fn fill_rect(frame: &mut VideoFrame, paint: &Paint, x: i64, y: i64, w: usize, h: usize) {
    let a = paint.a as u32;
    if a == 0 {
        return;
    }
    blit(frame, paint, x, y, w, h, |_, _| a);
}

/// Blend `paint` through an 8-bit coverage mask (`mw`×`mh`, tightly packed rows).
pub fn blit_mask(frame: &mut VideoFrame, paint: &Paint, x: i64, y: i64, mask: &[u8], mw: usize, mh: usize) {
    let a = paint.a as u32;
    if a == 0 || mw == 0 || mh == 0 || mask.len() < mw * mh {
        return;
    }
    if a == 255 {
        blit(frame, paint, x, y, mw, mh, |mx, my| mask[my * mw + mx] as u32);
    } else {
        blit(frame, paint, x, y, mw, mh, |mx, my| mul255(mask[my * mw + mx] as u32, a));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::solid;

    #[test]
    fn mix_is_exact_rounding() {
        for d in 0..=255u32 {
            for s in [0u32, 1, 127, 128, 254, 255] {
                for al in 0..=255u32 {
                    let exact = ((d * (255 - al) + s * al) as f64 / 255.0).round() as u8;
                    assert_eq!(mix(d as u8, s as u8, al), exact);
                }
            }
        }
        assert_eq!(mul255(255, 255), 255);
        assert_eq!(mul255(128, 255), 128);
        assert_eq!(mul255(0, 200), 0);
    }

    #[test]
    fn rect_on_yuv420_with_clipping() {
        let mut f = solid(PixelFormat::Yuv420p, 8, 8, &[100, 100, 100]);
        let p = Paint { v: [200, 50, 250], a: 255 };
        fill_rect(&mut f, &p, -2, -2, 5, 4);
        // Covers luma x 0..3, y 0..2.
        assert_eq!(f.planes[0].row(0), &[200, 200, 200, 100, 100, 100, 100, 100]);
        assert_eq!(f.planes[0].row(2), &[100; 8]);
        // Chroma sample (0,0) fully covered, (1,0) half covered.
        assert_eq!(f.planes[1].row(0), &[50, 75, 100, 100]);
        assert_eq!(f.planes[2].row(0), &[250, 175, 100, 100]);
        assert_eq!(f.planes[1].row(1), &[100; 4]);
        // Entirely outside: no change, no panic.
        let before = f.clone();
        fill_rect(&mut f, &p, 100, 100, 5, 5);
        fill_rect(&mut f, &p, -100, -100, 5, 5);
        fill_rect(&mut f, &p, i64::MAX - 2, 0, 5, 5);
        assert_eq!(before.planes, f.planes);
    }

    #[test]
    fn mask_on_rgba_and_gbrp() {
        let mut f = solid(PixelFormat::Rgba, 4, 2, &[10, 20, 30, 0]);
        let p = Paint::new(&f, Rgba::new(255, 0, 0, 255));
        blit_mask(&mut f, &p, 1, 0, &[255, 128], 2, 1);
        assert_eq!(&f.planes[0].data[4..8], &[255, 0, 0, 255]);
        assert_eq!(&f.planes[0].data[8..12], &[133, 10, 15, 128]);
        assert_eq!(&f.planes[0].data[0..4], &[10, 20, 30, 0]);
        let mut f = solid(PixelFormat::Gbrp, 4, 2, &[1, 2, 3]);
        let p = Paint::new(&f, Rgba::new(255, 128, 0, 255));
        assert_eq!(p.v, [128, 0, 255]);
        fill_rect(&mut f, &p, 0, 0, 1, 1);
        assert_eq!((f.planes[0].data[0], f.planes[1].data[0], f.planes[2].data[0]), (128, 0, 255));
        assert_eq!(f.planes[0].data[1], 1);
    }
}
