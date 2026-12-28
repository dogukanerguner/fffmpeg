//! RGB-domain colour grading: `colorbalance`, `colorchannelmixer`, `colorlevels`,
//! `colortemperature`.
use super::{apply_rgb_luts, apply_rgb_tables, lrint, map_rgb, map_rgb_deep, non_identity, rgb_formats};
use crate::common::{self, VideoFilter};
use fffmpeg_core::{Filter, Options, PixelFormat, Registry, Result, VideoFrame};

pub fn register(reg: &mut Registry) {
    common::add(reg, "colorbalance", "Adjust the color balance.", CB_NAMES, make_balance);
    common::add(reg, "colorchannelmixer", "Adjust colors by mixing color channels.", CCM_NAMES, make_mixer);
    common::add(reg, "colorlevels", "Adjust the color levels.", CL_NAMES, make_levels);
    common::add(
        reg,
        "colortemperature",
        "Adjust color temperature of video.",
        &["temperature", "mix", "pl"],
        make_temp,
    );
}

#[inline(always)]
fn max3(a: f32, b: f32, c: f32) -> f32 {
    a.max(b).max(c)
}
#[inline(always)]
fn min3(a: f32, b: f32, c: f32) -> f32 {
    a.min(b).min(c)
}
#[inline(always)]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}
#[inline(always)]
fn round_u8(v: f32) -> u8 {
    v.round_ties_even().clamp(0.0, 255.0) as u8
}
#[inline(always)]
fn round_to(v: f32, max: f32) -> i32 {
    v.round_ties_even().clamp(0.0, max) as i32
}

/// "Preserve colour" measures shared by `colorchannelmixer` and `colorlevels`.
const PRESERVE: &[(&str, i64)] = &[("none", 0), ("lum", 1), ("max", 2), ("avg", 3), ("sum", 4), ("nrm", 5), ("pwr", 6)];

/// The colour measure of a pixel for a preserve mode (components in 0..=`max`).
#[inline(always)]
fn measure(mode: i64, r: f32, g: f32, b: f32, max: f32) -> f32 {
    match mode {
        1 => max3(r, g, b) + min3(r, g, b),
        2 => max3(r, g, b),
        3 => (r + g + b + 1.0) / 3.0,
        4 => r + g + b,
        5 => {
            let (r, g, b) = (r / max, g / max, b / max);
            (r * r + g * g + b * b).sqrt()
        }
        6 => {
            let (r, g, b) = (r / max, g / max, b / max);
            (r * r * r + g * g * g + b * b * b).cbrt()
        }
        _ => 0.0,
    }
}

// ---------------------------------------------------------------------------------------
// colorbalance
// ---------------------------------------------------------------------------------------

const CB_NAMES: &[&str] = &["rs", "gs", "bs", "rm", "gm", "bm", "rh", "gh", "bh", "pl"];

fn make_balance(o: &Options) -> Result<Box<dyn Filter>> {
    common::check_known("colorbalance", o, CB_NAMES)?;
    let mut v = [0f32; 9];
    for (i, n) in CB_NAMES.iter().take(9).enumerate() {
        v[i] = common::opt_f64_range(o, &[n], 0.0, -1.0, 1.0)? as f32;
    }
    let pl = common::opt_bool(o, &["pl"], false)?;
    Ok(common::wrap(ColorBalance {
        shadows: [v[0], v[1], v[2]],
        mid: [v[3], v[4], v[5]],
        high: [v[6], v[7], v[8]],
        pl,
    }))
}

struct ColorBalance {
    shadows: [f32; 3],
    mid: [f32; 3],
    high: [f32; 3],
    pl: bool,
}

/// One channel of the HSL → RGB conversion (`n` = 0 red, 8 green, 4 blue).
#[inline(always)]
fn hsl_channel(n: f32, h: f32, s: f32, l: f32) -> f32 {
    let a = s * l.min(1.0 - l);
    let k = (n + h / 30.0) % 12.0;
    (l - a * (k - 3.0).min(9.0 - k).min(1.0).max(-1.0)).clamp(0.0, 1.0)
}

/// Rebuild the colour with its hue and saturation but lightness `l2 / 2`.
#[inline(always)]
fn preserve_lightness(r: f32, g: f32, b: f32, l2: f32) -> (f32, f32, f32) {
    let max = max3(r, g, b);
    let min = min3(r, g, b);
    let l = l2 * 0.5;
    let mut h = if r == g && g == b {
        0.0
    } else if max == r {
        60.0 * ((g - b) / (max - min))
    } else if max == g {
        60.0 * (2.0 + (b - r) / (max - min))
    } else {
        60.0 * (4.0 + (r - g) / (max - min))
    };
    if h < 0.0 {
        h += 360.0;
    }
    let s = if max == 1.0 || min == 0.0 { 0.0 } else { (max - min) / (1.0 - (2.0 * l - 1.0).abs()) };
    (hsl_channel(0.0, h, s, l), hsl_channel(8.0, h, s, l), hsl_channel(4.0, h, s, l))
}

impl VideoFilter for ColorBalance {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(rgb_formats())
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let (sh, mi, hi, pl) = (self.shadows, self.mid, self.high, self.pl);
        if sh == [0.0; 3] && mi == [0.0; 3] && hi == [0.0; 3] && !pl {
            out.push(frame);
            return Ok(());
        }
        let max = common::peak(frame.format) as f32;
        let grade = |p: [i32; 4]| {
            let r = p[0] as f32 / max;
            let g = p[1] as f32 / max;
            let b = p[2] as f32 / max;
            let l = max3(r, g, b) + min3(r, g, b);
            // Tonal range weights: shadows fade out and highlights fade in around 1/3 and 2/3.
            const A: f32 = 4.0;
            const B: f32 = 0.333;
            const SCALE: f32 = 0.7;
            let ws = ((B - l) * A + 0.5).clamp(0.0, 1.0) * SCALE;
            let wm = ((l - B) * A + 0.5).clamp(0.0, 1.0) * ((1.0 - l - B) * A + 0.5).clamp(0.0, 1.0) * SCALE;
            let wh = ((l + B - 1.0) * A + 0.5).clamp(0.0, 1.0) * SCALE;
            let comp = |v: f32, c: usize| (v + sh[c] * ws + mi[c] * wm + hi[c] * wh).clamp(0.0, 1.0);
            let (mut r, mut g, mut b) = (comp(r, 0), comp(g, 1), comp(b, 2));
            if pl {
                (r, g, b) = preserve_lightness(r, g, b, l);
            }
            [round_to(r * max, max), round_to(g * max, max), round_to(b * max, max), p[3]]
        };
        if max > 255.0 {
            map_rgb_deep(&mut frame, grade);
        } else {
            map_rgb(&mut frame, |p| grade(p.map(i32::from)).map(|v| v as u8));
        }
        out.push(frame);
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// colorchannelmixer
// ---------------------------------------------------------------------------------------

const CCM_NAMES: &[&str] =
    &["rr", "rg", "rb", "ra", "gr", "gg", "gb", "ga", "br", "bg", "bb", "ba", "ar", "ag", "ab", "aa", "pc", "pa"];

fn make_mixer(o: &Options) -> Result<Box<dyn Filter>> {
    common::check_known("colorchannelmixer", o, CCM_NAMES)?;
    let mut m = [[0f64; 4]; 4];
    for (i, n) in CCM_NAMES.iter().take(16).enumerate() {
        let def = if i / 4 == i % 4 { 1.0 } else { 0.0 };
        m[i / 4][i % 4] = common::opt_f64_range(o, &[n], def, -2.0, 2.0)?;
    }
    let pc = common::opt_enum(o, &["pc"], PRESERVE, 0)?;
    let pa = common::opt_f64_range(o, &["pa"], 0.0, 0.0, 1.0)? as f32;
    Ok(common::wrap(Mixer { m, pc, pa }))
}

struct Mixer {
    /// `m[out][in]` gains, channel order R, G, B, A.
    m: [[f64; 4]; 4],
    pc: i64,
    pa: f32,
}

impl VideoFilter for Mixer {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(rgb_formats())
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let alpha = frame.format.has_alpha();
        let nin = if alpha { 4 } else { 3 };
        let identity = (0..nin).all(|o| (0..nin).all(|i| self.m[o][i] == if o == i { 1.0 } else { 0.0 }));
        if identity {
            out.push(frame);
            return Ok(());
        }
        let max = common::peak(frame.format);
        if max > 255 {
            let gains = self.m;
            let (pc, pa, top) = (self.pc, self.pa, max as f32);
            map_rgb_deep(&mut frame, |p| {
                let mix = |o: usize| (0..nin).map(|i| lrint(p[i] as f64 * gains[o][i]) as i32).sum::<i32>();
                let v = [mix(0), mix(1), mix(2)];
                let a = if alpha { mix(3).clamp(0, max) } else { p[3] };
                if pc == 0 || pa <= 0.0 {
                    return [v[0].clamp(0, max), v[1].clamp(0, max), v[2].clamp(0, max), a];
                }
                let c = v.map(|v| v.clamp(0, max) as f32);
                let lin = measure(pc, p[0] as f32, p[1] as f32, p[2] as f32, top);
                let lout = measure(pc, c[0], c[1], c[2], top);
                let ratio = if lout > 0.0 { lin / lout } else { 0.0 };
                let o = |i: usize| round_to(lerp(v[i] as f32, c[i] * ratio, pa), top);
                [o(0), o(1), o(2), a]
            });
            out.push(frame);
            return Ok(());
        }
        // One table of rounded products per matrix entry: the mix is three or four adds.
        let mut lut = vec![[[0i32; 256]; 4]; 4];
        for o in 0..4 {
            for i in 0..4 {
                let gain = if i == 3 && !alpha { 0.0 } else { self.m[o][i] };
                for v in 0..256 {
                    lut[o][i][v] = lrint(v as f64 * gain) as i32;
                }
            }
        }
        let lut = &lut;
        let mix = |o: usize, p: &[u8; 4]| -> i32 {
            lut[o][0][p[0] as usize] + lut[o][1][p[1] as usize] + lut[o][2][p[2] as usize] + lut[o][3][p[3] as usize]
        };
        let (pc, pa) = (self.pc, self.pa);
        if pc != 0 && pa > 0.0 {
            map_rgb(&mut frame, |p| {
                let (ro, go, bo) = (mix(0, &p), mix(1, &p), mix(2, &p));
                let (fr, fg, fb) = (ro.clamp(0, 255) as f32, go.clamp(0, 255) as f32, bo.clamp(0, 255) as f32);
                let lin = measure(pc, p[0] as f32, p[1] as f32, p[2] as f32, 255.0);
                let lout = measure(pc, fr, fg, fb, 255.0);
                let ratio = if lout > 0.0 { lin / lout } else { 0.0 };
                let a = if alpha { mix(3, &p).clamp(0, 255) as u8 } else { p[3] };
                [
                    round_u8(lerp(ro as f32, fr * ratio, pa)),
                    round_u8(lerp(go as f32, fg * ratio, pa)),
                    round_u8(lerp(bo as f32, fb * ratio, pa)),
                    a,
                ]
            });
        } else if alpha {
            map_rgb(&mut frame, |p| {
                [
                    mix(0, &p).clamp(0, 255) as u8,
                    mix(1, &p).clamp(0, 255) as u8,
                    mix(2, &p).clamp(0, 255) as u8,
                    mix(3, &p).clamp(0, 255) as u8,
                ]
            });
        } else {
            let l3 = |o: usize, p: &[u8; 4]| -> u8 {
                (lut[o][0][p[0] as usize] + lut[o][1][p[1] as usize] + lut[o][2][p[2] as usize]).clamp(0, 255) as u8
            };
            map_rgb(&mut frame, |p| [l3(0, &p), l3(1, &p), l3(2, &p), 255]);
        }
        out.push(frame);
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// colorlevels
// ---------------------------------------------------------------------------------------

const CL_NAMES: &[&str] = &[
    "rimin", "gimin", "bimin", "aimin", "rimax", "gimax", "bimax", "aimax", "romin", "gomin", "bomin", "aomin",
    "romax", "gomax", "bomax", "aomax", "preserve",
];

fn make_levels(o: &Options) -> Result<Box<dyn Filter>> {
    common::check_known("colorlevels", o, CL_NAMES)?;
    let mut v = [[0f64; 4]; 4];
    for (i, n) in CL_NAMES.iter().take(16).enumerate() {
        let (group, c) = (i / 4, i % 4);
        let (def, lo) = match group {
            0 => (0.0, -1.0),
            1 => (1.0, -1.0),
            2 => (0.0, 0.0),
            _ => (1.0, 0.0),
        };
        v[group][c] = common::opt_f64_range(o, &[n], def, lo, 1.0)?;
    }
    let preserve = common::opt_enum(o, &["preserve"], PRESERVE, 0)?;
    Ok(common::wrap(Levels { imin: v[0], imax: v[1], omin: v[2], omax: v[3], preserve }))
}

struct Levels {
    imin: [f64; 4],
    imax: [f64; 4],
    omin: [f64; 4],
    omax: [f64; 4],
    preserve: i64,
}

/// Per-channel (min, max) of the frame (R, G, B, A order).
fn channel_ranges(frame: &mut VideoFrame) -> [(i32, i32); 4] {
    use std::sync::atomic::{AtomicU8, Ordering};
    let max = common::peak(frame.format);
    if max > 255 {
        // (planes G, B, R, A)
        let mut out = [(0, max); 4];
        for (p, c) in [(0usize, 1usize), (1, 2), (2, 0), (3, 3)] {
            let Some(pl) = frame.planes.get(p) else { continue };
            let row = 2 * frame.width;
            let v = (0..frame.height).flat_map(|y| pl.data[y * pl.stride..][..row].as_chunks::<2>().0.iter());
            let v = v.map(|b| u16::from_le_bytes([b[0], b[1]]) as i32);
            out[c] = v.fold((max, 0), |(lo, hi), v| (lo.min(v), hi.max(v)));
        }
        return out;
    }
    let mins = [const { AtomicU8::new(255) }; 4];
    let maxs = [const { AtomicU8::new(0) }; 4];
    // Rows are visited in parallel; fold per-pixel extrema through atomics per row batch.
    map_rgb(frame, |p| {
        for c in 0..4 {
            if p[c] < mins[c].load(Ordering::Relaxed) {
                mins[c].fetch_min(p[c], Ordering::Relaxed);
            }
            if p[c] > maxs[c].load(Ordering::Relaxed) {
                maxs[c].fetch_max(p[c], Ordering::Relaxed);
            }
        }
        p
    });
    let mut out = [(0, 255); 4];
    for c in 0..4 {
        out[c] = (mins[c].load(Ordering::Relaxed) as i32, maxs[c].load(Ordering::Relaxed) as i32);
    }
    out
}

impl VideoFilter for Levels {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(rgb_formats())
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let alpha = frame.format.has_alpha();
        let nch = if alpha { 4 } else { 3 };
        let auto = (0..nch).any(|c| self.imin[c] < 0.0 || self.imax[c] < 0.0);
        let ranges = if auto { channel_ranges(&mut frame) } else { [(0, 0); 4] };
        let max = common::peak(frame.format);
        let top = max as f64;
        // out = (in - imin) * coeff + omin, truncated.
        let mut imin = [0f32; 4];
        let mut omin = [0f32; 4];
        let mut coeff = [1f32; 4];
        for c in 0..nch {
            let lo = if self.imin[c] < 0.0 { ranges[c].0 as i64 } else { lrint(self.imin[c] * top) };
            let hi = if self.imax[c] < 0.0 { ranges[c].1 as i64 } else { lrint(self.imax[c] * top) };
            let (olo, ohi) = (lrint(self.omin[c] * top), lrint(self.omax[c] * top));
            let span = if hi == lo { 1 } else { hi - lo };
            imin[c] = lo as f32;
            omin[c] = olo as f32;
            coeff[c] = ((ohi - olo) as f64 / span as f64) as f32;
        }
        let level = |c: usize, v: i32| -> f32 { (v as f32 - imin[c]) * coeff[c] + omin[c] };
        if max > 255 {
            let (mode, topf) = (self.preserve, max as f32);
            map_rgb_deep(&mut frame, |p| {
                let a = if alpha { level(3, p[3]).clamp(0.0, topf) as i32 } else { p[3] };
                let v: [f32; 3] = std::array::from_fn(|c| level(c, p[c]));
                if mode == 0 {
                    let v = v.map(|v| v.clamp(0.0, topf) as i32);
                    return [v[0], v[1], v[2], a];
                }
                let v = v.map(f32::trunc);
                let lin = measure(mode, p[0] as f32, p[1] as f32, p[2] as f32, topf);
                let lout = measure(mode, v[0], v[1], v[2], topf);
                let ratio = if lout > 0.0 { lin / lout } else { 1.0 };
                let v = v.map(|v| (v * ratio).clamp(0.0, topf) as i32);
                [v[0], v[1], v[2], a]
            });
        } else if self.preserve == 0 {
            let mut luts = [None; 4];
            for (c, slot) in luts.iter_mut().enumerate().take(nch) {
                let mut l = [0u8; 256];
                for (i, v) in l.iter_mut().enumerate() {
                    *v = level(c, i as i32).clamp(0.0, 255.0) as u8;
                }
                *slot = non_identity(l);
            }
            apply_rgb_luts(&mut frame, &luts);
        } else {
            let mode = self.preserve;
            map_rgb(&mut frame, |p| {
                // The levelled values are truncated to integers (unclipped) before measuring.
                let (r, g, b) = (level(0, p[0] as i32), level(1, p[1] as i32), level(2, p[2] as i32));
                let (r, g, b) = (r.trunc(), g.trunc(), b.trunc());
                let lin = measure(mode, p[0] as f32, p[1] as f32, p[2] as f32, 255.0);
                let lout = measure(mode, r, g, b, 255.0);
                let ratio = if lout > 0.0 { lin / lout } else { 1.0 };
                let a = if alpha { level(3, p[3] as i32).clamp(0.0, 255.0) as u8 } else { p[3] };
                [
                    (r * ratio).clamp(0.0, 255.0) as u8,
                    (g * ratio).clamp(0.0, 255.0) as u8,
                    (b * ratio).clamp(0.0, 255.0) as u8,
                    a,
                ]
            });
        }
        out.push(frame);
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// colortemperature
// ---------------------------------------------------------------------------------------

fn make_temp(o: &Options) -> Result<Box<dyn Filter>> {
    common::check_known("colortemperature", o, &["temperature", "mix", "pl"])?;
    let k = common::opt_f64_range(o, &["temperature"], 6500.0, 1000.0, 40000.0)? as f32;
    let mix = common::opt_f64_range(o, &["mix"], 1.0, 0.0, 1.0)? as f32;
    let pl = common::opt_f64_range(o, &["pl"], 0.0, 0.0, 1.0)? as f32;
    Ok(common::wrap(Temperature { gains: kelvin_to_rgb(k), mix, pl }))
}

/// Black-body white point approximation (Tanner Helland's curve fit) as RGB gains.
fn kelvin_to_rgb(k: f32) -> [f32; 3] {
    let kelvin = k / 100.0;
    if kelvin <= 66.0 {
        let g = (0.390_081_58 * kelvin.ln() - 0.631_841_44).clamp(0.0, 1.0);
        let b = if kelvin <= 19.0 { 0.0 } else { (0.543_206_8 * (kelvin - 10.0).ln() - 1.196_254_1).clamp(0.0, 1.0) };
        [1.0, g, b]
    } else {
        let t = (kelvin - 60.0).max(0.0);
        [
            (1.292_936_2 * t.powf(-0.133_204_76)).clamp(0.0, 1.0),
            (1.129_890_9 * t.powf(-0.075_514_85)).clamp(0.0, 1.0),
            1.0,
        ]
    }
}

struct Temperature {
    gains: [f32; 3],
    mix: f32,
    pl: f32,
}

impl VideoFilter for Temperature {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(rgb_formats())
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let (gains, mix, pl) = (self.gains, self.mix, self.pl);
        if mix == 0.0 {
            out.push(frame);
            return Ok(());
        }
        let max = common::peak(frame.format);
        if max > 255 && pl == 0.0 {
            let mut tables: [Option<Vec<u16>>; 4] = Default::default();
            for c in 0..3 {
                let one = |x: f32| lerp(x, x * gains[c], mix).clamp(0.0, max as f32) as u16;
                tables[c] = Some((0..=max).map(|i| one(i as f32)).collect());
            }
            apply_rgb_tables(&mut frame, &tables);
        } else if pl == 0.0 {
            let mut luts = [None; 4];
            for c in 0..3 {
                let mut l = [0u8; 256];
                for (i, v) in l.iter_mut().enumerate() {
                    let x = i as f32;
                    *v = lerp(x, x * gains[c], mix).clamp(0.0, 255.0) as u8;
                }
                luts[c] = non_identity(l);
            }
            apply_rgb_luts(&mut frame, &luts);
        } else {
            let top = max as f32;
            let shift = |p: [i32; 4]| {
                let (r, g, b) = (p[0] as f32, p[1] as f32, p[2] as f32);
                // Mix first, then pull the result back towards the source lightness.
                let mut nr = lerp(r, r * gains[0], mix);
                let mut ng = lerp(g, g * gains[1], mix);
                let mut nb = lerp(b, b * gains[2], mix);
                let l0 = max3(r, g, b) + min3(r, g, b) + f32::EPSILON;
                let l1 = max3(nr, ng, nb) + min3(nr, ng, nb) + f32::EPSILON;
                let l = l0 / l1;
                nr = lerp(nr, nr * l, pl);
                ng = lerp(ng, ng * l, pl);
                nb = lerp(nb, nb * l, pl);
                [nr.clamp(0.0, top) as i32, ng.clamp(0.0, top) as i32, nb.clamp(0.0, top) as i32, p[3]]
            };
            if max > 255 {
                map_rgb_deep(&mut frame, shift);
            } else {
                map_rgb(&mut frame, |p| shift(p.map(i32::from)).map(|v| v as u8));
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
    fn identities() {
        for fmt in [PixelFormat::Rgb24, PixelFormat::Bgra, PixelFormat::Gbrp] {
            assert_identity("colorbalance", "", fmt);
            assert_identity("colorchannelmixer", "", fmt);
            assert_identity("colorlevels", "", fmt);
            assert_identity("colortemperature", "mix=0", fmt);
        }
        assert_identity("colorchannelmixer", "rr=1:gg=1:bb=1:aa=1", PixelFormat::Rgba);
        assert_identity("colorlevels", "rimin=0:rimax=1:romin=0:romax=1", PixelFormat::Rgb24);
        // Auto levels on a frame that already spans the full range.
        let mut f = pattern(PixelFormat::Rgb24, 32, 32, 0);
        f.planes[0].data[..3].fill(0);
        f.planes[0].data[3..6].fill(255);
        let out = run_ok("colorlevels", "rimin=-1:rimax=-1:gimin=-1:gimax=-1:bimin=-1:bimax=-1", vec![f.clone()]);
        assert!(same_pixels(&out[0], &f));
    }

    #[test]
    fn timestamps_and_ranges() {
        assert_timestamps("colorbalance", "rs=0.3:bh=-0.2", PixelFormat::Rgb24);
        assert_timestamps("colorchannelmixer", "rr=0.5:rg=0.5", PixelFormat::Rgba);
        assert_timestamps("colorlevels", "rimin=0.1", PixelFormat::Rgb24);
        assert_timestamps("colortemperature", "3000", PixelFormat::Rgb24);
        let f = clip(PixelFormat::Rgb24, 8, 8, 1);
        assert!(run("colorbalance", "rs=2", f.clone()).is_err());
        assert!(run("colorchannelmixer", "rr=3", f.clone()).is_err());
        assert!(run("colorlevels", "romin=-0.5", f.clone()).is_err());
        assert!(run("colortemperature", "temperature=500", f).is_err());
    }

    #[test]
    fn mixer_values() {
        // Sepia row on a grey pixel: lrint(100*.393)+lrint(100*.769)+lrint(100*.189) = 39+77+19.
        let out = run_ok(
            "colorchannelmixer",
            ".393:.769:.189:0:.349:.686:.168:0:.272:.534:.131",
            vec![solid(PixelFormat::Rgb24, 8, 8, &[100, 100, 100])],
        );
        assert_eq!(&out[0].planes[0].data[..3], &[135, 121, 93]);
        // Swap red and blue; alpha from red.
        let out = run_ok(
            "colorchannelmixer",
            "rr=0:rb=1:br=1:bb=0:aa=0:ar=1",
            vec![solid(PixelFormat::Bgra, 8, 8, &[10, 20, 30, 40])],
        );
        assert_eq!(&out[0].planes[0].data[..4], &[30, 20, 10, 30]);
        let out = run_ok("colorchannelmixer", "rr=2:gg=-1", vec![solid(PixelFormat::Gbrp, 8, 8, &[50, 60, 200])]);
        assert_eq!((out[0].planes[2].data[0], out[0].planes[0].data[0], out[0].planes[1].data[0]), (255, 0, 60));
    }

    #[test]
    fn levels_values() {
        // imin 0.1 → 26, imax 0.9 → 230 (round half to even), truncating output.
        let out = run_ok(
            "colorlevels",
            "rimin=0.1:rimax=0.9:gomin=0.2:gomax=0.7",
            vec![solid(PixelFormat::Rgb24, 8, 8, &[30, 3, 77])],
        );
        assert_eq!(&out[0].planes[0].data[..3], &[5, 52, 77]);
        // Auto black/white point stretches the frame's own range.
        let mut f = solid(PixelFormat::Rgb24, 8, 8, &[100, 50, 50]);
        f.planes[0].data[0] = 200;
        let out = run_ok("colorlevels", "rimin=-1:rimax=-1", vec![f]);
        assert_eq!(&out[0].planes[0].data[..6], &[255, 50, 50, 0, 50, 50]);
    }

    #[test]
    fn balance_and_temperature_values() {
        // Shadows shift affects dark pixels much more than bright ones.
        let dark = run_ok("colorbalance", "rs=0.5", vec![solid(PixelFormat::Rgb24, 8, 8, &[20, 20, 20])]);
        let bright = run_ok("colorbalance", "rs=0.5", vec![solid(PixelFormat::Rgb24, 8, 8, &[230, 230, 230])]);
        assert!(dark[0].planes[0].data[0] > 80 && dark[0].planes[0].data[1] == 20);
        assert_eq!(&bright[0].planes[0].data[..3], &[230, 230, 230]);
        // Warm light: red kept, blue reduced the most.
        let out =
            run_ok("colortemperature", "temperature=4000", vec![solid(PixelFormat::Rgb24, 8, 8, &[200, 200, 200])]);
        let p = &out[0].planes[0].data[..3];
        assert!(p[0] == 200 && p[1] < 200 && p[2] < p[1]);
        // Cold light: blue kept.
        let out =
            run_ok("colortemperature", "temperature=12000", vec![solid(PixelFormat::Rgb24, 8, 8, &[200, 200, 200])]);
        let p = &out[0].planes[0].data[..3];
        assert!(p[2] == 200 && p[0] < p[1] && p[1] < 200);
    }

    #[test]
    fn matches_ffmpeg() {
        let rgb = clip(PixelFormat::Rgb24, 96, 64, 2);
        let cases: &[(&str, &str, f64)] = &[
            ("colorbalance", "rs=0.3:gm=-0.2:bh=0.4", 80.0),
            ("colorbalance", "rs=-0.5:gs=0.2:bm=0.6:rh=-0.3", 80.0),
            ("colorbalance", "rs=0.3:gm=-0.2:bh=0.4:pl=1", 80.0),
            ("colorchannelmixer", ".393:.769:.189:0:.349:.686:.168:0:.272:.534:.131", 99.0),
            ("colorchannelmixer", "rr=1.5:rg=-0.5:gb=0.3:bb=0.7:br=0.4", 99.0),
            ("colorchannelmixer", "rr=0.3:rg=0.4:rb=0.3:gg=0.5:pc=lum:pa=1", 80.0),
            ("colorchannelmixer", "rr=0.3:rg=0.4:rb=0.3:gg=0.5:pc=max:pa=0.5", 80.0),
            ("colorchannelmixer", "rr=0.3:rg=0.4:rb=0.3:gg=0.5:pc=avg:pa=0.7", 80.0),
            ("colorchannelmixer", "rr=0.3:rg=0.4:rb=0.3:gg=0.5:pc=sum:pa=1", 80.0),
            ("colorchannelmixer", "rr=0.3:rg=0.4:rb=0.3:gg=0.5:pc=nrm:pa=1", 80.0),
            ("colorchannelmixer", "rr=0.3:rg=0.4:rb=0.3:gg=0.5:pc=pwr:pa=1", 80.0),
            ("colorlevels", "rimin=0.1:rimax=0.9:gomin=0.2:gomax=0.7:bimin=0.3:bomax=0.8", 99.0),
            ("colorlevels", "rimin=-1:rimax=-1:gimin=-1:gimax=-1:bimin=-1:bimax=-1", 99.0),
            ("colorlevels", "rimin=0.2:gimax=0.8:preserve=lum", 80.0),
            ("colorlevels", "rimin=0.2:gimax=0.8:preserve=max", 80.0),
            ("colorlevels", "rimin=0.2:gimax=0.8:preserve=avg", 80.0),
            ("colorlevels", "rimin=0.2:gimax=0.8:preserve=nrm", 80.0),
            ("colorlevels", "rimin=0.2:gimax=0.8:preserve=sum", 80.0),
            ("colorlevels", "rimin=0.2:gimax=0.8:preserve=pwr", 80.0),
            ("colortemperature", "temperature=4000", 99.0),
            ("colortemperature", "temperature=9000:mix=0.6", 80.0),
            ("colortemperature", "temperature=3000:pl=1", 80.0),
            ("colortemperature", "temperature=15000:pl=0.5:mix=0.8", 80.0),
            ("colortemperature", "temperature=15000:pl=0.5", 80.0),
            ("colortemperature", "temperature=15000:pl=1:mix=0.8", 80.0),
            ("colortemperature", "temperature=15000:pl=1", 80.0),
        ];
        let mut failed = Vec::new();
        for (name, args, min) in cases {
            if let Some(db) = compare_with_ffmpeg(name, args, &format!("{name}={args}"), &rgb) {
                eprintln!("{name}={args}: {db:.2} dB");
                if db < *min {
                    failed.push(format!("{name}={args}: {db:.2} dB < {min}"));
                }
            }
        }
        assert!(failed.is_empty(), "{failed:#?}");
        let rgba = clip(PixelFormat::Rgba, 96, 64, 1);
        assert_matches_ffmpeg(
            "colorchannelmixer",
            "ra=0.5:aa=0.5:ab=0.5",
            "colorchannelmixer=ra=0.5:aa=0.5:ab=0.5",
            &rgba,
            99.0,
        );
    }
}
