//! Keying: `colorkey` (RGB distance), `chromakey` (UV distance), `lumakey` and `despill`.
use crate::color::Rgba;
use crate::common::{self, Sample, VideoFilter};
use fffmpeg_core::pixconv::rgb8_layout;
use fffmpeg_core::{Filter, LinkInfo, Options, PixelFormat, Plane, Registry, Result, VideoFrame};
use rayon::prelude::*;

pub fn register(reg: &mut Registry) {
    common::add(
        reg,
        "colorkey",
        "Turns a certain color into transparency. Operates on RGB colors.",
        &["color", "similarity", "blend"],
        make_colorkey,
    );
    common::add(
        reg,
        "chromakey",
        "Turns a certain color into transparency. Operates on YUV colors.",
        &["color", "similarity", "blend", "yuv"],
        make_chromakey,
    );
    common::add(
        reg,
        "lumakey",
        "Turns a certain luma into transparency.",
        &["threshold", "tolerance", "softness"],
        make_lumakey,
    );
    common::add(
        reg,
        "despill",
        "Despill video.",
        &["type", "mix", "expand", "red", "green", "blue", "brightness", "alpha"],
        make_despill,
    );
}

const RGB_ALPHA: &[PixelFormat] = &[PixelFormat::Rgba, PixelFormat::Bgra, PixelFormat::Argb, PixelFormat::Abgr];

/// Alpha for a normalised colour distance (shared by colorkey and chromakey).
#[inline(always)]
fn key_alpha(diff: f64, similarity: f64, blend: f64) -> u8 {
    key_level(diff, similarity, blend, 255) as u8
}

/// [`key_alpha`] with `max` for opaque.
#[inline(always)]
fn key_level(diff: f64, similarity: f64, blend: f64, max: i32) -> i32 {
    if blend > 0.0001 {
        (((diff - similarity) / blend).clamp(0.0, 1.0) * max as f64) as i32
    } else if diff > similarity {
        max
    } else {
        0
    }
}

// ---------------------------------------------------------------------------------------
// colorkey
// ---------------------------------------------------------------------------------------

struct ColorKey {
    key: Rgba,
    similarity: f64,
    blend: f64,
    /// Alpha indexed by the squared RGB distance (0 ..= 3·255²).
    lut: Vec<u8>,
}

fn make_colorkey(o: &Options) -> Result<Box<dyn Filter>> {
    common::check_known("colorkey", o, &["color", "similarity", "blend"])?;
    let key = Rgba::parse(common::opt_str(o, &["color"], "black"))?;
    let similarity = common::opt_f64_range(o, &["similarity"], 0.01, 0.00001, 1.0)? as f32 as f64;
    let blend = common::opt_f64_range(o, &["blend"], 0.0, 0.0, 1.0)? as f32 as f64;
    let lut = (0..=3 * 255 * 255)
        .map(|d2| key_alpha((d2 as f64 / (255.0 * 255.0 * 3.0)).sqrt(), similarity, blend))
        .collect();
    Ok(common::wrap(ColorKey { key, similarity, blend, lut }))
}

impl VideoFilter for ColorKey {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(RGB_ALPHA.iter().copied().chain([PixelFormat::Rgba64le]).collect())
    }
    fn filter(&mut self, mut f: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        if f.format == PixelFormat::Rgba64le {
            let key = [self.key.r, self.key.g, self.key.b].map(|v| v as f64 * 257.0);
            let (similarity, blend, w, h) = (self.similarity, self.blend, f.width, f.height);
            common::par_rows(&mut f.planes[0], h, |_, row| {
                for px in row[..w * 8].as_chunks_mut::<8>().0 {
                    let sample = |i: usize| u16::from_le_bytes([px[2 * i], px[2 * i + 1]]) as f64;
                    let d2: f64 = (0..3).map(|i| (sample(i) - key[i]).powi(2)).sum();
                    let level = key_level((d2 / (65535.0 * 65535.0 * 3.0)).sqrt(), similarity, blend, 65535);
                    px[6..].copy_from_slice(&(level as u16).to_le_bytes());
                }
            });
            out.push(f);
            return Ok(());
        }
        let (r, g, b, a, _) = rgb8_layout(f.format).unwrap_or((0, 1, 2, Some(3), 4));
        let a = a.unwrap_or(3);
        let (kr, kg, kb) = (self.key.r as i32, self.key.g as i32, self.key.b as i32);
        let lut = &self.lut[..];
        let (w, h) = (f.width, f.height);
        common::par_rows(&mut f.planes[0], h, |_, row| {
            for px in row[..w * 4].chunks_exact_mut(4) {
                let (dr, dg, db) = (px[r] as i32 - kr, px[g] as i32 - kg, px[b] as i32 - kb);
                px[a] = lut[(dr * dr + dg * dg + db * db) as usize];
            }
        });
        out.push(f);
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// chromakey
// ---------------------------------------------------------------------------------------

struct ChromaKey {
    ku: i32,
    kv: i32,
    similarity: f64,
    blend: f64,
    /// Scratch: horizontal distance sums, one row per chroma row (reused between frames).
    hsum: Vec<f64>,
}

fn fix(x: f64) -> i32 {
    (x * 1024.0 + 0.5) as i32
}

/// Chroma of an RGB key colour: BT.601 coefficients without range compression,
/// 10-bit fixed point (this is the conversion ffmpeg's chromakey uses).
fn rgb_to_uv(c: Rgba) -> (i32, i32) {
    let (r, g, b) = (c.r as i32, c.g as i32, c.b as i32);
    let u = ((-fix(0.16874) * r - fix(0.33126) * g + fix(0.5) * b + 511) >> 10) + 128;
    let v = ((fix(0.5) * r - fix(0.41869) * g - fix(0.08131) * b + 511) >> 10) + 128;
    (u.clamp(0, 255), v.clamp(0, 255))
}

fn make_chromakey(o: &Options) -> Result<Box<dyn Filter>> {
    common::check_known("chromakey", o, &["color", "similarity", "blend", "yuv"])?;
    let key = Rgba::parse(common::opt_str(o, &["color"], "black"))?;
    let similarity = common::opt_f64_range(o, &["similarity"], 0.01, 0.00001, 1.0)? as f32 as f64;
    let blend = common::opt_f64_range(o, &["blend"], 0.0, 0.0, 1.0)? as f32 as f64;
    let (ku, kv) = if common::opt_bool(o, &["yuv"], false)? { (key.g as i32, key.b as i32) } else { rgb_to_uv(key) };
    Ok(common::wrap(ChromaKey { ku, kv, similarity, blend, hsum: Vec::new() }))
}

impl VideoFilter for ChromaKey {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(common::fmts(&[common::YUVA8, common::YUVA10]))
    }
    fn filter(&mut self, mut f: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        common::by_depth!(f.format, T => self.run::<T>(&mut f));
        out.push(f);
        Ok(())
    }
}

impl ChromaKey {
    fn run<T: Sample>(&mut self, f: &mut VideoFrame) {
        let d = f.format.desc();
        let (hs, vs) = (d.log2_cw as usize, d.log2_ch as usize);
        let (w, h) = (f.width, f.height);
        let (cw, ch) = common::plane_dims(f.format, 1, w, h);
        let (ku, kv, sim, blend) = (self.ku << (d.depth - 8), self.kv << (d.depth - 8), self.similarity, self.blend);
        let max = common::peak(f.format);
        let mut alpha = super::take_plane(f, 3);
        let (up, vp): (&Plane, &Plane) = (&f.planes[1], &f.planes[2]);
        // Horizontal pass: for every chroma row, the sum of the three horizontal
        // neighbours' distances at luma resolution.
        let scale = 1.0 / (max as f64 * max as f64 * 2.0);
        self.hsum.resize(w * ch, 0.0);
        let hsum = &mut self.hsum;
        hsum.par_chunks_mut(w).enumerate().for_each_init(
            || vec![0f64; cw],
            |dist, (cy, hrow)| {
                let (ur, vr) = (T::line(up, cy, cw), T::line(vp, cy, cw));
                for ((d, u), v) in dist.iter_mut().zip(ur).zip(vr) {
                    let (du, dv) = (u.get() - ku, v.get() - kv);
                    *d = ((du * du + dv * dv) as f64 * scale).sqrt();
                }
                // Neighbours outside the picture repeat the edge sample. (ffmpeg leaves them
                // undefined: its border pixels depend on stale state and on the slice layout.)
                for (x, o) in hrow.iter_mut().enumerate() {
                    let xl = x.saturating_sub(1) >> hs;
                    let xr = (x + 1).min(w - 1) >> hs;
                    *o = dist[xl] + dist[x >> hs] + dist[xr];
                }
            },
        );
        let hsum = &self.hsum;
        common::par_rows(&mut alpha, h, |y, row| {
            let r0 = y.saturating_sub(1) >> vs;
            let r1 = y >> vs;
            let r2 = (y + 1).min(h - 1) >> vs;
            let (a0, a1, a2) = (&hsum[r0 * w..r0 * w + w], &hsum[r1 * w..r1 * w + w], &hsum[r2 * w..r2 * w + w]);
            for (((o, &p), &q), &r) in T::row_mut(row)[..w].iter_mut().zip(a0).zip(a1).zip(a2) {
                *o = T::put(key_level((p + q + r) / 9.0, sim, blend, max));
            }
        });
        f.planes[3] = alpha;
    }
}

// ---------------------------------------------------------------------------------------
// lumakey
// ---------------------------------------------------------------------------------------

struct LumaKey {
    /// `alpha = (alpha & keep[luma]) | set[luma]`: keyed luma values replace the alpha.
    keep: [u8; 256],
    set: [u8; 256],
}

fn make_lumakey(o: &Options) -> Result<Box<dyn Filter>> {
    common::check_known("lumakey", o, &["threshold", "tolerance", "softness"])?;
    let threshold = common::opt_f64_range(o, &["threshold"], 0.0, 0.0, 1.0)?;
    let tolerance = common::opt_f64_range(o, &["tolerance"], 0.01, 0.0, 1.0)?;
    let softness = common::opt_f64_range(o, &["softness"], 0.0, 0.0, 1.0)?;
    let max = 255.0;
    let b = ((threshold - tolerance) * max).clamp(0.0, 255.0) as i32;
    let w = ((threshold + tolerance) * max).clamp(0.0, 255.0) as i32;
    let so = (softness * max).clamp(0.0, 255.0) as i32;
    let (mut keep, mut set) = ([0xFFu8; 256], [0u8; 256]);
    for luma in 0..256i32 {
        let alpha = if luma >= b && luma <= w {
            Some(0)
        } else if so > 0 && luma > b - so && luma < w + so {
            Some(if luma < b { 255 - (luma - b + so) * 255 / so } else { (luma - w) * 255 / so } as u8)
        } else {
            None
        };
        if let Some(a) = alpha {
            keep[luma as usize] = 0;
            set[luma as usize] = a;
        }
    }
    Ok(common::wrap(LumaKey { keep, set }))
}

impl VideoFilter for LumaKey {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(common::YUVA8.to_vec())
    }
    fn filter(&mut self, mut f: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let (w, h) = (f.width, f.height);
        let mut alpha = super::take_plane(&mut f, 3);
        let (keep, set) = (&self.keep, &self.set);
        common::par_rows2(&f.planes[0], &mut alpha, h, |_, luma, a| {
            for (a, &l) in a[..w].iter_mut().zip(&luma[..w]) {
                *a = (*a & keep[l as usize]) | set[l as usize];
            }
        });
        f.planes[3] = alpha;
        out.push(f);
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// despill
// ---------------------------------------------------------------------------------------

struct Despill {
    blue: bool,
    mix: f32,
    expand: f32,
    rscale: f32,
    gscale: f32,
    bscale: f32,
    brightness: f32,
    alpha: bool,
}

fn make_despill(o: &Options) -> Result<Box<dyn Filter>> {
    common::check_known("despill", o, &["type", "mix", "expand", "red", "green", "blue", "brightness", "alpha"])?;
    Ok(common::wrap(Despill {
        blue: common::opt_enum(o, &["type"], &[("green", 0), ("blue", 1)], 0)? == 1,
        mix: common::opt_f64_range(o, &["mix"], 0.5, 0.0, 1.0)? as f32,
        expand: common::opt_f64_range(o, &["expand"], 0.0, 0.0, 1.0)? as f32,
        rscale: common::opt_f64_range(o, &["red"], 0.0, -100.0, 100.0)? as f32,
        gscale: common::opt_f64_range(o, &["green"], -1.0, -100.0, 100.0)? as f32,
        bscale: common::opt_f64_range(o, &["blue"], 0.0, -100.0, 100.0)? as f32,
        brightness: common::opt_f64_range(o, &["brightness"], 0.0, -10.0, 10.0)? as f32,
        alpha: common::opt_bool(o, &["alpha"], false)?,
    }))
}

impl VideoFilter for Despill {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(if self.alpha { RGB_ALPHA.to_vec() } else { common::RGB8.to_vec() })
    }
    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        Ok(input.clone())
    }
    fn filter(&mut self, mut f: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let (ro, go, bo, ao, step) = rgb8_layout(f.format).unwrap_or((0, 1, 2, None, 3));
        let ao = if self.alpha { ao } else { None };
        let (w, h) = (f.width, f.height);
        let factor = (1.0 - self.mix) * (1.0 - self.expand);
        let (mix, blue_screen) = (self.mix, self.blue);
        let (rs, gs, bs, br) = (self.rscale, self.gscale, self.bscale, self.brightness);
        common::par_rows(&mut f.planes[0], h, |_, row| {
            for px in row[..w * step].chunks_exact_mut(step) {
                let red = px[ro] as f32 / 255.0;
                let green = px[go] as f32 / 255.0;
                let blue = px[bo] as f32 / 255.0;
                let spill = if blue_screen {
                    (blue - (red * mix + green * factor)).max(0.0)
                } else {
                    (green - (red * mix + blue * factor)).max(0.0)
                };
                let r = (red + spill * rs + br * spill).max(0.0);
                let g = (green + spill * gs + br * spill).max(0.0);
                let b = (blue + spill * bs + br * spill).max(0.0);
                px[ro] = (r * 255.0) as u8;
                px[go] = (g * 255.0) as u8;
                px[bo] = (b * 255.0) as u8;
                if let Some(a) = ao {
                    px[a] = (255.0 * (1.0 - spill)) as u8;
                }
            }
        });
        out.push(f);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::testutil::*;
    use fffmpeg_core::{PixelFormat, VideoFrame};

    fn green_screen(fmt: PixelFormat, n: usize) -> Vec<VideoFrame> {
        // pattern + a pure green rectangle, converted to the wanted format
        (0..n)
            .map(|t| {
                let mut f = pattern(PixelFormat::Rgba, 96, 64, t);
                for y in 8..40 {
                    for x in 16..64 {
                        let g = 200 + ((x + y) % 40) as u8;
                        f.planes[0].row_mut(y)[x * 4..x * 4 + 4].copy_from_slice(&[10 + (x % 30) as u8, g, 20, 255]);
                    }
                }
                if fmt == PixelFormat::Rgba {
                    f
                } else {
                    let mut c = fffmpeg_core::pixconv::convert(&f, fmt).unwrap();
                    c.copy_props(&f);
                    c
                }
            })
            .collect()
    }

    #[test]
    fn colorkey_basics() {
        let f = solid(PixelFormat::Rgba, 4, 2, &[0, 255, 0, 255]);
        let out = run_ok("colorkey", "green:0.1:0", vec![f.clone()]);
        // "green" is 0,128,0: distance of pure green = 127/441 = 0.288 > 0.1 → opaque
        assert!(out[0].planes[0].data.chunks(4).all(|p| p == [0, 255, 0, 255]));
        let out = run_ok("colorkey", "0x00FF00:0.1:0", vec![f.clone()]);
        assert!(out[0].planes[0].data.chunks(4).all(|p| p == [0, 255, 0, 0]));
        let g = solid(PixelFormat::Rgba, 4, 2, &[51, 255, 0, 255]);
        // distance = 51/(255*sqrt(3)) = 0.11547; (0.11547-0.1)/0.1*255 = 39.4
        let out = run_ok("colorkey", "0x00FF00:0.1:0.1", vec![g]);
        assert_eq!(out[0].planes[0].data[3], 39);
        // rgb24 input gains an alpha channel
        let out = run_ok("colorkey", "0x00FF00:0.1", vec![solid(PixelFormat::Rgb24, 4, 2, &[0, 255, 0])]);
        assert!(out[0].format.has_alpha());
        assert_timestamps("colorkey", "red", PixelFormat::Rgba);
        assert!(run("colorkey", "red:2", vec![f]).is_err());
    }

    #[test]
    fn colorkey_matches_ffmpeg() {
        for fmt in [PixelFormat::Rgba, PixelFormat::Bgra, PixelFormat::Argb] {
            let frames = green_screen(fmt, 2);
            assert_matches_ffmpeg("colorkey", "0x0AD214:0.2:0.1", "colorkey=0x0AD214:0.2:0.1", &frames, 100.0);
            assert_matches_ffmpeg("colorkey", "green:0.3", "colorkey=green:0.3", &frames, 100.0);
        }
    }

    #[test]
    fn chromakey_basics() {
        // key colour given directly in YUV; picture has exactly that chroma → transparent
        let f = solid(PixelFormat::Yuva420p, 8, 8, &[100, 60, 70, 255]);
        let out = run_ok("chromakey", "color=0x003C46:similarity=0.05:yuv=1", vec![f.clone()]);
        assert!(out[0].planes[3].data.iter().all(|a| *a == 0));
        assert!(same_pixels(&out[0], &{
            let mut g = f.clone();
            g.planes[3].data.fill(0);
            g
        }));
        let out = run_ok("chromakey", "color=0x00C8C8:similarity=0.05:yuv=1", vec![f.clone()]);
        assert!(out[0].planes[3].data.iter().all(|a| *a == 255));
        // yuv420p input is promoted to an alpha format
        let out = run_ok("chromakey", "green", clip(PixelFormat::Yuv420p, 32, 16, 2));
        assert_eq!(out[0].format, PixelFormat::Yuva420p);
        assert_eq!(super::rgb_to_uv(crate::color::Rgba::new(0, 255, 0, 255)), (44, 21));
        assert_timestamps("chromakey", "green:0.2:0.1", PixelFormat::Yuva444p);
    }

    #[test]
    fn chromakey_matches_ffmpeg() {
        // ffmpeg's result on the one pixel wide picture border is not well defined (it
        // reads neighbours it never fetched, so it changes with the thread count), hence
        // the comparison covers the interior, where the match must be exact.
        for fmt in [PixelFormat::Yuva420p, PixelFormat::Yuva422p, PixelFormat::Yuva444p] {
            let frames = green_screen(fmt, 2);
            for args in ["0x0AD214:0.12:0.08", "0x0AD214:0.15", "0x503C46:0.1:0.2:1", "green:0.3:0.3"] {
                let Some(theirs) = ffmpeg_vf(&format!("chromakey={args}"), &frames) else {
                    eprintln!("skipping chromakey comparison: ffmpeg not found");
                    return;
                };
                let ours = run_ok("chromakey", args, frames.clone());
                assert_eq!(ours.len(), theirs.len());
                let mut keyed = 0;
                for (a, b) in ours.iter().zip(&theirs) {
                    for p in 0..3 {
                        assert_eq!(
                            a.planes[p].data, b.planes[p].data,
                            "chromakey={args}: colour planes must be untouched"
                        );
                    }
                    for y in 1..a.height - 1 {
                        let (ra, rb) = (&a.planes[3].row(y)[1..a.width - 1], &b.planes[3].row(y)[1..a.width - 1]);
                        assert_eq!(ra, rb, "chromakey={args} {fmt}: alpha row {y}");
                        keyed += ra.iter().filter(|v| **v < 255).count();
                    }
                }
                assert!(keyed > 500, "chromakey={args}: test content was not keyed at all");
            }
        }
    }

    #[test]
    fn lumakey_basics() {
        let mut f = solid(PixelFormat::Yuva444p, 256, 1, &[0, 128, 128, 200]);
        for (i, v) in f.planes[0].data.iter_mut().enumerate() {
            *v = i as u8;
        }
        let out = run_ok("lumakey", "0.5:0.1:0.1", vec![f.clone()]);
        let a = &out[0].planes[3].data;
        // b = 102, w = 153, so = 25
        assert_eq!((a[102], a[127], a[153]), (0, 0, 0));
        assert_eq!((a[50], a[250]), (200, 200));
        assert_eq!(a[90], (255 - (90 - 102 + 25) * 255 / 25) as u8);
        assert_eq!(a[160], ((160 - 153) * 255 / 25) as u8);
        assert_timestamps("lumakey", "", PixelFormat::Yuva420p);
    }

    #[test]
    fn lumakey_matches_ffmpeg() {
        let frames = clip(PixelFormat::Yuva420p, 96, 64, 2);
        assert_matches_ffmpeg("lumakey", "0.5:0.1:0.1", "lumakey=0.5:0.1:0.1", &frames, 100.0);
        assert_matches_ffmpeg("lumakey", "0.2:0.15", "lumakey=0.2:0.15", &frames, 100.0);
        assert_matches_ffmpeg("lumakey", "0.9:0.2:0.3", "lumakey=0.9:0.2:0.3", &frames, 100.0);
        assert_matches_ffmpeg("lumakey", "", "lumakey", &clip(PixelFormat::Yuva444p, 96, 64, 2), 100.0);
    }

    #[test]
    fn despill_basics() {
        // no spill (green not dominant) → untouched
        let f = solid(PixelFormat::Rgb24, 4, 2, &[200, 100, 150]);
        let out = run_ok("despill", "", vec![f.clone()]);
        assert!(same_pixels(&out[0], &f));
        // green spill is removed: spill = g - (r*0.5 + b*0.5)
        let g = solid(PixelFormat::Rgb24, 4, 2, &[100, 200, 50]);
        let out = run_ok("despill", "", vec![g]);
        assert_eq!(&out[0].planes[0].data[..3], &[100, 75, 50]);
        assert_timestamps("despill", "type=blue", PixelFormat::Rgba);
    }

    #[test]
    fn despill_matches_ffmpeg() {
        let frames = green_screen(PixelFormat::Rgba, 2);
        assert_matches_ffmpeg("despill", "", "despill", &frames, 60.0);
        assert_matches_ffmpeg(
            "despill",
            "green:0.3:0.2:0.1:-0.8:0.2:0.1:1",
            "despill=green:0.3:0.2:0.1:-0.8:0.2:0.1:1",
            &frames,
            60.0,
        );
        assert_matches_ffmpeg("despill", "type=blue:brightness=0.5", "despill=type=blue:brightness=0.5", &frames, 60.0);
        let rgb = clip(PixelFormat::Bgr24, 64, 48, 2);
        assert_matches_ffmpeg("despill", "", "despill", &rgb, 60.0);
    }
}
