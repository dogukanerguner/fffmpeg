//! `colorspace`: conversion between matrices, primaries, transfer curves and ranges.
//!
//! The way of a sample: Y'CbCr → R'G'B' → linear RGB → linear RGB in the other primaries →
//! R'G'B' → Y'CbCr. All stages hold 16-bit integers with 1.0 = 28672; curves are tables from
//! -2048 to 30719. If primaries and curve stay the same, one matrix does it all. Matrices and
//! curves are those of the ITU-R, SMPTE and IEC documents.
use crate::common::*;
use fffmpeg_core::{
    ColorMatrix, ColorRange, Error, Filter, LinkInfo, Options, PixelFormat, Registry, Result, VideoFrame,
};
use rayon::prelude::*;

type Mat = [[f64; 3]; 3];
type IMat = [[i32; 3]; 3];

const ONE: f64 = 28672.0;
const TABLE: usize = 32768;
const TABLE_ZERO: i32 = 2048;

// codes of ISO/IEC 23091-2
const SPACES: &[(&str, i64)] = &[
    ("bt709", 1),
    ("fcc", 4),
    ("bt470bg", 5),
    ("smpte170m", 6),
    ("smpte240m", 7),
    ("ycgco", 8),
    ("bt2020nc", 9),
    ("bt2020ncl", 9),
];
const RANGES: &[(&str, i64)] = &[("tv", 1), ("mpeg", 1), ("pc", 2), ("jpeg", 2)];
const PRIMARIES: &[(&str, i64)] = &[
    ("bt709", 1),
    ("bt470m", 4),
    ("bt470bg", 5),
    ("smpte170m", 6),
    ("smpte240m", 7),
    ("film", 8),
    ("bt2020", 9),
    ("smpte428", 10),
    ("smpte431", 11),
    ("smpte432", 12),
    ("jedec-p22", 22),
    ("ebu3213", 22),
];
const CURVES: &[(&str, i64)] = &[
    ("bt709", 1),
    ("bt470m", 4),
    ("gamma22", 4),
    ("bt470bg", 5),
    ("gamma28", 5),
    ("smpte170m", 6),
    ("smpte240m", 7),
    ("linear", 8),
    ("xvycc", 11),
    ("iec61966-2-4", 11),
    ("srgb", 13),
    ("iec61966-2-1", 13),
    ("bt2020-10", 14),
    ("bt2020-12", 15),
];
const SETS: &[(&str, i64)] = &[
    ("bt470m", 1),
    ("bt470bg", 2),
    ("bt601-6-525", 3),
    ("bt601-6-625", 4),
    ("bt709", 5),
    ("smpte170m", 6),
    ("smpte240m", 7),
    ("bt2020", 8),
];
/// Matrix, primaries and curve of each of [`SETS`].
const SET_CODES: [[u8; 3]; 8] =
    [[6, 4, 4], [5, 5, 5], [6, 6, 6], [5, 5, 6], [1, 1, 1], [6, 6, 6], [7, 7, 7], [9, 9, 14]];
const FORMATS: &[(&str, PixelFormat)] = &[
    ("yuv420p", PixelFormat::Yuv420p),
    ("yuv420p10", PixelFormat::Yuv420p10le),
    ("yuv420p12", PixelFormat::Yuv420p12le),
    ("yuv422p", PixelFormat::Yuv422p),
    ("yuv422p10", PixelFormat::Yuv422p10le),
    ("yuv422p12", PixelFormat::Yuv422p12le),
    ("yuv444p", PixelFormat::Yuv444p),
    ("yuv444p10", PixelFormat::Yuv444p10le),
    ("yuv444p12", PixelFormat::Yuv444p12le),
];

// ---------------------------------------------------------------------------------------
// Colorimetry
// ---------------------------------------------------------------------------------------

fn mul(a: &Mat, b: &Mat) -> Mat {
    std::array::from_fn(|i| std::array::from_fn(|j| (0..3).map(|k| a[i][k] * b[k][j]).sum()))
}

fn apply(m: &Mat, v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|i| (0..3).map(|k| m[i][k] * v[k]).sum())
}

fn inverse(m: &Mat) -> Mat {
    let c = |i: usize, j: usize| {
        let (a, b) = ((i + 1) % 3, (i + 2) % 3);
        let (p, q) = ((j + 1) % 3, (j + 2) % 3);
        m[a][p] * m[b][q] - m[a][q] * m[b][p]
    };
    let det: f64 = (0..3).map(|j| m[0][j] * c(0, j)).sum();
    std::array::from_fn(|i| std::array::from_fn(|j| c(j, i) / det))
}

/// Chromaticities of red, green, blue and white.
fn chromaticities(code: u8) -> Option<[(f64, f64); 4]> {
    const D65: (f64, f64) = (0.3127, 0.3290);
    const C: (f64, f64) = (0.310, 0.316);
    Some(match code {
        1 => [(0.640, 0.330), (0.300, 0.600), (0.150, 0.060), D65],
        4 => [(0.670, 0.330), (0.210, 0.710), (0.140, 0.080), C],
        5 => [(0.640, 0.330), (0.290, 0.600), (0.150, 0.060), D65],
        6 | 7 => [(0.630, 0.340), (0.310, 0.595), (0.155, 0.070), D65],
        8 => [(0.681, 0.319), (0.243, 0.692), (0.145, 0.049), C],
        9 => [(0.708, 0.292), (0.170, 0.797), (0.131, 0.046), D65],
        10 => [(0.735, 0.265), (0.274, 0.718), (0.167, 0.009), (1.0 / 3.0, 1.0 / 3.0)],
        11 => [(0.680, 0.320), (0.265, 0.690), (0.150, 0.060), (0.314, 0.351)],
        12 => [(0.680, 0.320), (0.265, 0.690), (0.150, 0.060), D65],
        22 => [(0.630, 0.340), (0.295, 0.605), (0.155, 0.077), D65],
        _ => return None,
    })
}

fn xyz((x, y): (f64, f64)) -> [f64; 3] {
    [x / y, 1.0, (1.0 - x - y) / y]
}

fn rgb_to_xyz(c: &[(f64, f64); 4]) -> Mat {
    let p = [xyz(c[0]), xyz(c[1]), xyz(c[2])];
    let m: Mat = std::array::from_fn(|i| std::array::from_fn(|j| p[j][i]));
    let s = apply(&inverse(&m), xyz(c[3]));
    std::array::from_fn(|i| std::array::from_fn(|j| m[i][j] * s[j]))
}

/// Linear RGB of one set of primaries to that of another. `adapt`: 0 Bradford, 1 von Kries,
/// 2 no adaptation of the white point.
fn primaries_matrix(from: &[(f64, f64); 4], to: &[(f64, f64); 4], adapt: i64) -> Mat {
    let (a, back) = (rgb_to_xyz(from), inverse(&rgb_to_xyz(to)));
    if from[3] == to[3] {
        return mul(&back, &a);
    }
    if adapt == 2 {
        // (the reference relates the whites by x, y, z that sum up to one)
        let k = from[3].1 / to[3].1;
        return mul(&back, &a).map(|r| r.map(|v| v * k));
    }
    let cone: Mat = if adapt == 0 {
        [[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]]
    } else {
        [[0.40024, 0.70760, -0.08081], [-0.22630, 1.16532, 0.04570], [0.0, 0.0, 0.91822]]
    };
    let (s, d) = (apply(&cone, xyz(from[3])), apply(&cone, xyz(to[3])));
    let scaled: Mat = std::array::from_fn(|i| cone[i].map(|v| v * d[i] / s[i]));
    mul(&back, &mul(&mul(&inverse(&cone), &scaled), &a))
}

/// A curve `a * v^g - (a - 1)` with a linear part `d * v` below `b`.
#[derive(Clone, Copy, PartialEq)]
struct Curve {
    a: f64,
    b: f64,
    g: f64,
    d: f64,
    /// Decoding gives nothing below `-b` (what the reference does with sRGB only).
    positive: bool,
}

impl Curve {
    fn of(code: u8) -> Option<Curve> {
        let c = |a, b, g, d| Some(Curve { a, b, g, d, positive: code == 13 });
        match code {
            1 | 6 | 11 | 14 => c(1.099, 0.018, 0.45, 4.5),
            4 => c(1.0, 0.0, 1.0 / 2.2, 0.0),
            5 => c(1.0, 0.0, 1.0 / 2.8, 0.0),
            7 => c(1.1115, 0.0228, 0.45, 4.0),
            8 => c(1.0, 0.0, 1.0, 0.0),
            13 => c(1.055, 0.0031308, 1.0 / 2.4, 12.92),
            15 => c(1.0993, 0.0181, 0.45, 4.5),
            _ => None,
        }
    }
    fn encode(&self, v: f64) -> f64 {
        if v <= -self.b {
            -self.a * (-v).powf(self.g) + (self.a - 1.0)
        } else if v < self.b {
            self.d * v
        } else {
            self.a * v.powf(self.g) - (self.a - 1.0)
        }
    }
    fn decode(&self, v: f64) -> f64 {
        let knee = self.b * self.d;
        if v <= -knee && self.positive {
            0.0
        } else if v <= -knee {
            -((-v + self.a - 1.0) / self.a).powf(1.0 / self.g)
        } else if v < knee {
            v / self.d
        } else {
            ((v + self.a - 1.0) / self.a).powf(1.0 / self.g)
        }
    }
}

fn table(f: impl Fn(f64) -> f64) -> Vec<i16> {
    (0..TABLE).map(|i| (f((i as i32 - TABLE_ZERO) as f64 / ONE) * ONE).round_ties_even() as i16).collect()
}

/// R'G'B' to Y'CbCr, all of them in 0..1 or -0.5..0.5.
fn luma_matrix(code: u8) -> Option<Mat> {
    let (kr, kb) = match code {
        1 => (0.2126, 0.0722),
        4 => (0.30, 0.11),
        5 | 6 => (0.299, 0.114),
        7 => (0.212, 0.087),
        8 => return Some([[0.25, 0.5, 0.25], [-0.25, 0.5, -0.25], [0.5, 0.0, -0.5]]),
        9 => (0.2627, 0.0593),
        _ => return None,
    };
    let kg = 1.0 - kr - kb;
    let (u, v) = (0.5 / (1.0 - kb), 0.5 / (1.0 - kr));
    Some([[kr, kg, kb], [-kr * u, -kg * u, 0.5], [0.5, -kg * v, -kb * v]])
}

/// How a picture stores Y'CbCr.
#[derive(Clone, Copy, PartialEq, Debug)]
struct Coding {
    space: u8,
    primaries: u8,
    curve: u8,
    full: bool,
    depth: u32,
}

impl Coding {
    /// Scale of luma and chroma, and the code of black.
    fn scale(&self) -> [f64; 3] {
        let k = (1 << (self.depth - 8)) as f64;
        if self.full {
            let peak = ((1 << self.depth) - 1) as f64;
            [peak, peak, 0.0]
        } else {
            [219.0 * k, 224.0 * k, 16.0 * k]
        }
    }
    fn offsets(&self) -> [i32; 3] {
        let mid = 1 << (self.depth - 1);
        [self.scale()[2] as i32, mid, mid]
    }
}

/// What a pair of codings needs.
struct Plan {
    from: Coding,
    to: Coding,
    /// One matrix from Y'CbCr to Y'CbCr; the others are unused then. Only for pictures
    /// with the same number of chroma samples.
    direct: Option<IMat>,
    decode: IMat,
    encode: IMat,
    primaries: Option<IMat>,
    /// Decoding and encoding curve; `None`: the way ends at R'G'B' and goes back.
    curves: Option<(Vec<i16>, Vec<i16>)>,
    clip: bool,
}

fn fixed(m: &Mat, k: impl Fn(usize, usize) -> f64) -> IMat {
    std::array::from_fn(|i| std::array::from_fn(|j| (m[i][j] * k(i, j)).round_ties_even() as i32))
}

impl Plan {
    fn new(from: Coding, to: Coding, resample: bool, fast: bool, adapt: i64, clip: bool) -> Result<Plan> {
        let bad = |what: &str, side: &str, code: u8| {
            Error::arg(format!("colorspace: unsupported or unknown {side} {what} ({code}); set it with an option"))
        };
        let prim =
            |c: &Coding, side: &str| chromaticities(c.primaries).ok_or_else(|| bad("primaries", side, c.primaries));
        let curve = |c: &Coding, side: &str| Curve::of(c.curve).ok_or_else(|| bad("transfer curve", side, c.curve));
        let matrix = |c: &Coding, side: &str| luma_matrix(c.space).ok_or_else(|| bad("colour space", side, c.space));
        let (pi, po) = (prim(&from, "input")?, prim(&to, "output")?);
        let (ci, co) = (curve(&from, "input")?, curve(&to, "output")?);
        let (mi, mo) = (inverse(&matrix(&from, "input")?), matrix(&to, "output")?);
        let (si, so) = (from.scale(), to.scale());
        let row = |i: usize| if i == 0 { 0 } else { 1 };
        let short = fast || (pi == po && ci == co);
        let shift = (1i64 << (14 + from.depth - to.depth)) as f64;
        let direct = (short && !resample).then(|| fixed(&mul(&mo, &mi), |i, j| so[row(i)] / si[row(j)] * shift));
        Ok(Plan {
            from,
            to,
            direct,
            decode: fixed(&mi, |_, j| ONE * (1 << (from.depth - 1)) as f64 / si[row(j)]),
            encode: fixed(&mo, |i, _| so[row(i)] * (1 << (29 - to.depth)) as f64 / ONE),
            primaries: (pi != po).then(|| fixed(&primaries_matrix(&pi, &po, adapt), |_, _| 16384.0)),
            curves: (!short).then(|| (table(|v| ci.decode(v)), table(|v| co.encode(v)))),
            clip,
        })
    }

    /// Coded R'G'B' of the output for a sample whose offsets are gone.
    #[inline(always)]
    fn rgb(&self, v: [i32; 3]) -> [i32; 3] {
        let sat = |v: i32| v.clamp(i16::MIN as i32, i16::MAX as i32);
        let shift = self.from.depth - 1;
        let look = |t: &[i16], v: i32| t[(v + TABLE_ZERO).clamp(0, TABLE as i32 - 1) as usize] as i32;
        let gamut = |c: [i32; 3]| if self.clip { c.map(|v| v.clamp(0, ONE as i32)) } else { c };
        let c = self.decode.map(|m| sat((dot(&m, v) + (1 << (shift - 1))) >> shift));
        let Some((linear, curved)) = &self.curves else { return c };
        let mut c = gamut(c).map(|v| look(linear, v));
        if let Some(p) = &self.primaries {
            c = gamut(p.map(|m| sat((dot(&m, c) + 8192) >> 14)));
        }
        c.map(|v| look(curved, v))
    }
}

#[inline(always)]
fn dot(m: &[i32; 3], v: [i32; 3]) -> i32 {
    m[0].wrapping_mul(v[0]).wrapping_add(m[1].wrapping_mul(v[1])).wrapping_add(m[2].wrapping_mul(v[2]))
}

/// Bring sums with `shift` extra bits to samples.
fn round_off(raw: &[i32], shift: u32, offset: i32, peak: i32) -> Vec<u16> {
    let half = 1i32 << (shift - 1);
    raw.par_iter().map(|v| ((v.wrapping_add(half) >> shift) + offset).clamp(0, peak) as u16).collect()
}

/// The same with the rounding error going to the neighbours (Floyd and Steinberg; not used
/// where one matrix does it all, as in the reference). The
/// samples are visited in blocks of `bw` x `bh`, so some errors come too early or too late:
/// two lines of errors take turns, and the samples of a block share them.
fn dither(raw: &[i32], w: usize, (bw, bh): (usize, usize), shift: u32, offset: i32, peak: i32) -> Vec<u16> {
    let half = 1i32 << (shift - 1);
    let mut errors = [vec![0i32; w + 2], vec![0i32; w + 2]];
    let mut out = vec![0u16; raw.len()];
    let h = raw.len() / w;
    for top in (0..h).step_by(bh) {
        for left in (0..w).step_by(bw) {
            for y in top..(top + bh).min(h) {
                for x in left..(left + bw).min(w) {
                    let i = y * w + x;
                    let t = raw[i].wrapping_add(half + std::mem::take(&mut errors[y & 1][x + 1]));
                    let e = (t & ((1 << shift) - 1)) - half;
                    out[i] = ((t >> shift) + offset).clamp(0, peak) as u16;
                    if x + 1 < w {
                        errors[y & 1][x + 2] += (e * 7 + 8) >> 4;
                    }
                    let next = &mut errors[!y & 1];
                    next[x] += (e * 3 + 8) >> 4;
                    next[x + 1] += (e * 5 + 8) >> 4;
                    if x + 1 < w {
                        next[x + 2] += (e + 8) >> 4;
                    }
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------------------
// Filter
// ---------------------------------------------------------------------------------------

const OPTIONS: &[&str] = &[
    "all",
    "space",
    "range",
    "primaries",
    "trc",
    "format",
    "fast",
    "dither",
    "wpadapt",
    "clipgamut",
    "iall",
    "ispace",
    "irange",
    "iprimaries",
    "itrc",
];

struct ColorSpace {
    out: [u8; 3],
    range: ColorRange,
    /// Values that replace those of the frames.
    given: [Option<u8>; 3],
    irange: ColorRange,
    format: Option<PixelFormat>,
    /// The curves of input and output come from a set: BT.2020 has one for 12 bits.
    set_curve: [bool; 2],
    fast: bool,
    dither: bool,
    adapt: i64,
    clip: bool,
    plan: Option<Plan>,
}

/// The matrix codes that a frame can carry here.
fn tag(code: u8) -> Option<ColorMatrix> {
    Some(match code {
        1 => ColorMatrix::Bt709,
        5 => ColorMatrix::Bt601,
        6 => ColorMatrix::Smpte170m,
        9 => ColorMatrix::Bt2020,
        _ => return None,
    })
}

fn code_of(m: ColorMatrix) -> u8 {
    match m {
        ColorMatrix::Unspecified => 2,
        ColorMatrix::Bt709 => 1,
        ColorMatrix::Bt601 => 5,
        ColorMatrix::Smpte170m => 6,
        ColorMatrix::Bt2020 => 9,
    }
}

impl ColorSpace {
    fn new(o: &Options) -> Result<ColorSpace> {
        check_known("colorspace", o, OPTIONS)?;
        let triple = |all: &str, names: [&str; 3]| -> Result<[Option<u8>; 3]> {
            let set = opt_enum(o, &[all], SETS, 0)?;
            let base = usize::try_from(set - 1).ok().map(|i| SET_CODES[i]);
            let mut v = [None; 3];
            for (i, table) in [SPACES, PRIMARIES, CURVES].into_iter().enumerate() {
                let own = opt_enum(o, &[names[i]], table, 2)?;
                v[i] = if own != 2 { Some(own as u8) } else { base.map(|b| b[i]) };
            }
            Ok(v)
        };
        let given = triple("iall", ["ispace", "iprimaries", "itrc"])?;
        let out = triple("all", ["space", "primaries", "trc"])?;
        let need =
            |i: usize, what: &str| out[i].ok_or_else(|| Error::arg(format!("colorspace: no output {what} given")));
        let out = [need(0, "colour space")?, need(1, "primaries")?, need(2, "transfer curve")?];
        if tag(out[0]).is_none() {
            return Err(Error::unsupported("colorspace: smpte240m, fcc and ycgco are read but not written"));
        }
        let range = |name: &str| -> Result<ColorRange> {
            Ok(match opt_enum(o, &[name], RANGES, 0)? {
                1 => ColorRange::Limited,
                2 => ColorRange::Full,
                _ => ColorRange::Unspecified,
            })
        };
        let format = match opt(o, &["format"]) {
            None => None,
            Some(v) => Some(
                FORMATS
                    .iter()
                    .find(|f| f.0 == v)
                    .ok_or_else(|| Error::arg(format!("colorspace: invalid value '{v}' for option 'format'")))?
                    .1,
            ),
        };
        Ok(ColorSpace {
            out,
            range: range("range")?,
            given,
            irange: range("irange")?,
            format,
            set_curve: ["itrc", "trc"].map(|n| opt(o, &[n]).is_none()),
            fast: opt_bool(o, &["fast"], false)?,
            dither: opt_enum(o, &["dither"], &[("none", 0), ("fsb", 1)], 0)? == 1,
            adapt: opt_enum(o, &["wpadapt"], &[("bradford", 0), ("vonkries", 1), ("identity", 2)], 0)?,
            clip: opt_enum(o, &["clipgamut"], &[("none", 0), ("rgb", 1)], 0)? == 1,
            plan: None,
        })
    }
}

impl VideoFilter for ColorSpace {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(FORMATS.iter().map(|f| f.1).collect())
    }
    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        let mut o = input.clone();
        o.pix_fmt = self.format.unwrap_or(input.pix_fmt);
        o.color.matrix = tag(self.out[0]).unwrap_or_default();
        (o.color.primaries, o.color.transfer) = (self.out[1], self.out[2]);
        if self.range != ColorRange::Unspecified {
            o.color.range = self.range;
        }
        Ok(o)
    }
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let format = self.format.unwrap_or(frame.format);
        let (di, dn) = (frame.format.desc(), format.desc());
        let irange = if self.irange == ColorRange::Unspecified { frame.color.range } else { self.irange };
        let orange = if self.range == ColorRange::Unspecified { frame.color.range } else { self.range };
        let curve = |code: u8, by_set: bool, depth: u8| if code == 14 && by_set && depth == 12 { 15 } else { code };
        let from = Coding {
            space: self.given[0].unwrap_or(code_of(frame.color.matrix)),
            primaries: self.given[1].unwrap_or(frame.color.primaries),
            curve: self.given[2].map_or(frame.color.transfer, |c| curve(c, self.set_curve[0], di.depth)),
            full: irange == ColorRange::Full,
            depth: di.depth as u32,
        };
        let to = Coding {
            space: self.out[0],
            primaries: self.out[1],
            curve: curve(self.out[2], self.set_curve[1], dn.depth),
            full: orange == ColorRange::Full,
            depth: dn.depth as u32,
        };
        let resample = (di.log2_cw, di.log2_ch) != (dn.log2_cw, dn.log2_ch);
        if !self.plan.as_ref().is_some_and(|p| p.from == from && p.to == to) {
            self.plan = Some(Plan::new(from, to, resample, self.fast, self.adapt, self.clip)?);
        }
        let Some(plan) = &self.plan else { return Err(Error::invalid("colorspace: not set up")) };
        let mut dst = like_fmt(&frame, format);
        dst.color.matrix = tag(to.space).unwrap_or_default();
        (dst.color.primaries, dst.color.transfer, dst.color.range) = (to.primaries, to.curve, orange);

        let (w, h) = (frame.width, frame.height);
        let src: Vec<Vec<u16>> = (0..3)
            .map(|p| {
                let (pw, ph) = plane_dims(frame.format, p, w, h);
                samples(&frame.planes[p], pw, ph, di.depth > 8)
            })
            .collect();
        let (iw, off) = (frame.format.plane_width(1, w), from.offsets());
        let read = |x: usize, y: usize| {
            let c = (y >> di.log2_ch) * iw + (x >> di.log2_cw);
            [src[0][y * w + x] as i32 - off[0], src[1][c] as i32 - off[1], src[2][c] as i32 - off[2]]
        };
        let (cw, ch) = plane_dims(format, 1, w, h);
        let (sx, sy) = (1usize << dn.log2_cw, 1usize << dn.log2_ch);
        let mut raw = [vec![0i32; w * h], vec![0i32; cw * ch], vec![0i32; cw * ch]];
        let [ry, ru, rv] = &mut raw;
        let bands = ry.par_chunks_mut(w * sy).zip(ru.par_chunks_mut(cw)).zip(rv.par_chunks_mut(cw)).enumerate();
        let shift = if let Some(m) = &plan.direct {
            bands.for_each(|(b, ((yy, uu), vv))| {
                for (i, d) in yy.iter_mut().enumerate() {
                    *d = dot(&m[0], read(i % w, b * sy + i / w));
                }
                for (x, (u, v)) in uu.iter_mut().zip(vv).enumerate() {
                    let c = read((x * sx).min(w - 1), (b * sy).min(h - 1));
                    (*u, *v) = (dot(&m[1], c), dot(&m[2], c));
                }
            });
            14 + from.depth - to.depth
        } else {
            let e = &plan.encode;
            bands.for_each(|(b, ((yy, uu), vv))| {
                let rows = yy.len() / w;
                let mut rgb = vec![[0i32; 3]; yy.len()];
                for (i, (d, c)) in yy.iter_mut().zip(&mut rgb).enumerate() {
                    *c = plan.rgb(read(i % w, b * sy + i / w));
                    *d = dot(&e[0], *c);
                }
                for (x, (u, v)) in uu.iter_mut().zip(vv).enumerate() {
                    let mut sum = [0i32; 3];
                    for j in 0..sy {
                        for i in 0..sx {
                            let c = rgb[j.min(rows - 1) * w + (x * sx + i).min(w - 1)];
                            sum = [sum[0] + c[0], sum[1] + c[1], sum[2] + c[2]];
                        }
                    }
                    let k = dn.log2_cw + dn.log2_ch;
                    let c = sum.map(|v| (v + ((1 << k) >> 1)) >> k);
                    (*u, *v) = (dot(&e[1], c), dot(&e[2], c));
                }
            });
            29 - to.depth
        };
        let peak = (1i32 << to.depth) - 1;
        for (p, (r, offset)) in raw.iter().zip(to.offsets()).enumerate() {
            let (pw, ph) = plane_dims(format, p, w, h);
            let block = if p == 0 { (sx, sy) } else { (1, 1) };
            let v = if self.dither && plan.direct.is_none() {
                dither(r, pw, block, shift, offset, peak)
            } else {
                round_off(r, shift, offset, peak)
            };
            store(&mut dst.planes[p], pw, ph, to.depth > 8, &v);
        }
        out.push(dst);
        Ok(())
    }
}

pub fn register(reg: &mut Registry) {
    fn make(o: &Options) -> Result<Box<dyn Filter>> {
        Ok(wrap(ColorSpace::new(o)?))
    }
    add(reg, "colorspace", "Convert between colorspaces.", OPTIONS, make);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    #[test]
    fn curves_and_matrices_invert() {
        for code in [1, 4, 5, 7, 8, 13, 15] {
            let c = Curve::of(code).unwrap();
            for i in if c.positive { 0 } else { -20 }..=110 {
                let v = i as f64 / 100.0;
                assert!((c.encode(c.decode(v)) - v).abs() < 2e-3, "curve {code} at {v}");
            }
        }
        for code in [1, 4, 5, 7, 8, 9] {
            let m = luma_matrix(code).unwrap();
            let id = mul(&m, &inverse(&m));
            for (i, r) in id.iter().enumerate() {
                assert!(r.iter().enumerate().all(|(j, v)| (v - (i == j) as i32 as f64).abs() < 1e-12), "{code}");
            }
        }
        // white stays white
        for adapt in [0, 1] {
            let m = primaries_matrix(&chromaticities(1).unwrap(), &chromaticities(11).unwrap(), adapt);
            assert!(m.iter().all(|r| (r.iter().sum::<f64>() - 1.0).abs() < 1e-3));
        }
    }

    #[test]
    fn grey_stays_and_tags_change() {
        let src = solid(PixelFormat::Yuv420p, 6, 5, &[126, 128, 128]);
        let got = run_ok("colorspace", "all=bt2020:iall=bt601-6-625:format=yuv422p10", vec![src]);
        let f = &got[0];
        assert_eq!((f.format, f.color.matrix, f.color.primaries), (PixelFormat::Yuv422p10le, ColorMatrix::Bt2020, 9));
        assert!(samples(&f.planes[0], 6, 5, true).iter().all(|v| (503..=505).contains(v)));
        assert!(samples(&f.planes[1], 3, 5, true).iter().all(|v| (511..=513).contains(v)));
    }

    #[test]
    fn unknown_input_is_an_error() {
        let src = || clip(PixelFormat::Yuv420p, 8, 8, 1);
        assert!(run("colorspace", "bt709", src()).is_err());
        assert!(run("colorspace", "iall=bt709", src()).is_err());
        assert!(run("colorspace", "all=bt709:space=fcc:iall=bt709", src()).is_err());
        assert!(run("colorspace", "all=bt709:iall=bt709:ispace=ycgco:dither=fsb", src()).is_ok());
    }
}
