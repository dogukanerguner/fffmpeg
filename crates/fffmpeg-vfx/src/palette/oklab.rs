//! sRGB ⇄ OkLab (Björn Ottosson's perceptual colour space; public domain definition).
use std::sync::OnceLock;

fn linear_table() -> &'static [f32; 256] {
    static T: OnceLock<[f32; 256]> = OnceLock::new();
    T.get_or_init(|| {
        let mut t = [0f32; 256];
        for (i, v) in t.iter_mut().enumerate() {
            let c = i as f64 / 255.0;
            *v = (if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }) as f32;
        }
        t
    })
}

/// Converter holding the linearisation table (avoids the `OnceLock` check per pixel).
#[derive(Clone, Copy)]
pub struct Lab {
    lin: &'static [f32; 256],
}

impl Lab {
    pub fn new() -> Lab {
        Lab { lin: linear_table() }
    }

    /// sRGB bytes → OkLab (L in 0..1, a/b roughly ±0.4).
    #[inline]
    pub fn from_rgb(&self, r: u8, g: u8, b: u8) -> [f32; 3] {
        let (r, g, b) = (self.lin[r as usize], self.lin[g as usize], self.lin[b as usize]);
        let l = (0.412_221_46 * r + 0.536_332_55 * g + 0.051_445_995 * b).cbrt();
        let m = (0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b).cbrt();
        let s = (0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b).cbrt();
        [
            0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
            1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
            0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
        ]
    }

    #[inline]
    pub fn from_packed(&self, rgb: u32) -> [f32; 3] {
        self.from_rgb((rgb >> 16) as u8, (rgb >> 8) as u8, rgb as u8)
    }
}

/// The curve from linear light to sRGB bytes in 512 points; ffmpeg draws straight lines
/// between them (found by measuring where its averages change from one byte to the next).
fn srgb_table() -> &'static [f64; 513] {
    static T: OnceLock<[f64; 513]> = OnceLock::new();
    T.get_or_init(|| {
        std::array::from_fn(|i| {
            let c = (i as f64 / 511.0).min(1.0);
            let v = if c <= 0.003_130_8 { c * 12.92 } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
            (v * 255.0).round()
        })
    })
}

/// OkLab → sRGB bytes (clipped to gamut per channel).
pub fn to_rgb(lab: [f64; 3]) -> [u8; 3] {
    let l = lab[0] + 0.396_337_777_4 * lab[1] + 0.215_803_757_3 * lab[2];
    let m = lab[0] - 0.105_561_345_8 * lab[1] - 0.063_854_172_8 * lab[2];
    let s = lab[0] - 0.089_484_177_5 * lab[1] - 1.291_485_548_0 * lab[2];
    let (l, m, s) = (l * l * l, m * m * m, s * s * s);
    let lin = [
        4.076_741_662_1 * l - 3.307_711_591_3 * m + 0.230_969_929_2 * s,
        -1.268_438_004_6 * l + 2.609_757_401_1 * m - 0.341_319_396_5 * s,
        -0.004_196_086_3 * l - 0.703_418_614_7 * m + 1.707_614_701_0 * s,
    ];
    let table = srgb_table();
    lin.map(|c| {
        let at = c.clamp(0.0, 1.0) * 511.0;
        let i = at as usize;
        (table[i] + (table[i + 1] - table[i]) * at.fract()).round() as u8
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        let lab = Lab::new();
        for &(r, g, b) in &[(0u8, 0u8, 0u8), (255, 255, 255), (255, 0, 0), (12, 200, 77), (1, 2, 3), (128, 128, 128)] {
            let c = lab.from_rgb(r, g, b);
            let back = to_rgb([c[0] as f64, c[1] as f64, c[2] as f64]);
            assert!(back.iter().zip([r, g, b]).all(|(a, b)| a.abs_diff(b) <= 1), "{back:?}");
        }
        let w = lab.from_rgb(255, 255, 255);
        assert!((w[0] - 1.0).abs() < 1e-3 && w[1].abs() < 1e-3 && w[2].abs() < 1e-3);
    }
}
