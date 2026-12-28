//! How a picture is to be shown: turned, and possibly mirrored.
//!
//! Demuxers report it as the `rotate` entry of a stream's metadata, muxers that can say it
//! read it from there: degrees clockwise, with an `f` behind them for a picture that is
//! mirrored left to right (`90`, `180f`).

use crate::Metadata;

const KEY: &str = "rotate";
const ONE: f64 = 65536.0;

/// The turn of a picture in degrees clockwise, and whether it is mirrored.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Orientation {
    pub degrees: f64,
    pub mirrored: bool,
}

impl Orientation {
    pub fn new(degrees: f64, mirrored: bool) -> Orientation {
        let d = if degrees.is_finite() { degrees.rem_euclid(360.0) } else { 0.0 };
        Orientation { degrees: if d >= 360.0 { 0.0 } else { d }, mirrored }
    }

    pub fn is_upright(&self) -> bool {
        self.degrees == 0.0 && !self.mirrored
    }

    /// What a stream's metadata say (upright without an entry, or with one that is no number).
    pub fn of(md: &Metadata) -> Orientation {
        let v = md.get(KEY).unwrap_or("0").trim();
        let (v, mirrored) = match v.strip_suffix('f') {
            Some(v) => (v, true),
            None => (v, false),
        };
        v.parse().map_or(Orientation::new(0.0, false), |d| Orientation::new(d, mirrored))
    }

    pub fn store(&self, md: &mut Metadata) {
        if self.is_upright() {
            md.remove(KEY);
        } else {
            md.set(KEY, format!("{}{}", self.degrees, if self.mirrored { "f" } else { "" }));
        }
    }

    /// The display matrix of an MP4 track header, without its translation.
    pub fn matrix(&self) -> [i32; 9] {
        // (quarter turns are exact)
        // (the shorter way round: what the rounding does depends on it)
        let d = if self.degrees > 180.0 { self.degrees - 360.0 } else { self.degrees };
        let (s, c) = match d {
            0.0 => (0.0, 1.0),
            90.0 => (1.0, 0.0),
            180.0 => (0.0, -1.0),
            -90.0 => (-1.0, 0.0),
            d => d.to_radians().sin_cos(),
        };
        let x = if self.mirrored { -ONE } else { ONE };
        [(c * x) as i32, (s * ONE) as i32, 0, (-s * x) as i32, (c * ONE) as i32, 0, 0, 0, 1 << 30]
    }

    /// What a display matrix says, in whole degrees where that is what it was made from.
    pub fn from_matrix(m: &[i32; 9]) -> Orientation {
        let [a, b, _, c, d, ..] = m.map(f64::from);
        let mirrored = a * d - b * c < 0.0;
        let a = if mirrored { -a } else { a };
        if a == 0.0 && b == 0.0 {
            return Orientation::new(0.0, false);
        }
        let degrees = b.atan2(a).to_degrees();
        let whole = Orientation::new(degrees.round(), mirrored);
        if whole.matrix().iter().zip(m).take(5).all(|(x, y)| x.abs_diff(*y) <= 1) {
            return whole;
        }
        Orientation::new((degrees * 1000.0).round() / 1000.0, mirrored)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn there_and_back() {
        for mirrored in [false, true] {
            for d in [0.0, 30.0, 45.0, 90.0, 100.4, 180.0, 270.0, 359.0] {
                let o = Orientation::new(d, mirrored);
                assert_eq!(Orientation::from_matrix(&o.matrix()), o);
                let mut md = Metadata::new();
                o.store(&mut md);
                assert_eq!(Orientation::of(&md), o);
                assert_eq!(md.get("rotate").is_none(), o.is_upright());
            }
        }
        let bad = Orientation::from_matrix(&[0; 9]);
        assert!(bad.is_upright());
        assert!(Orientation::new(f64::NAN, false).is_upright());
    }

    /// The matrices ffmpeg writes for `-display_rotation`, `-display_hflip` and `-display_vflip`.
    #[test]
    fn matrices_of_ffmpeg() {
        let m = |d: f64, f| {
            let m = Orientation::new(d, f).matrix();
            [m[0], m[1], m[3], m[4]]
        };
        assert_eq!(m(-30.0, false), [56755, -32767, 32767, 56755]);
        assert_eq!(m(-100.0, false), [-11380, -64540, 64540, -11380]);
        assert_eq!(m(-30.0, true), [-56755, -32767, -32767, 56755]);
        assert_eq!(m(180.0, true), [65536, 0, 0, -65536]);
        assert_eq!(m(270.0, true), [0, -65536, -65536, 0]);
    }
}
