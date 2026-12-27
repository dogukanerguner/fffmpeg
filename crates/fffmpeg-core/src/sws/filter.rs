//! Filter tables of the scaler: which source samples an output sample is made of.
//!
//! The tables are built in integer arithmetic (positions in 1/2^17 of a sample, weights
//! with up to 54 fractional bits), because every rounding step shows in the output:
//! where a tap is dropped, how the rest is brought to 14 or 12 bits, and how the
//! rounding error of one tap is carried to the next.

/// Interpolation kernels (the `flags=` of the `scale` filter).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kernel {
    /// Nearest sample (`neighbor`).
    Point,
    Bilinear,
    /// `fast_bilinear`: two taps horizontally at any ratio, with 7 bit weights.
    FastBilinear,
    /// Cubic with the parameters B and C; the default is (0, 0.6).
    Bicubic(f64, f64),
    Area,
    /// Lanczos window of the given width (default 3).
    Lanczos(f64),
    /// Natural cubic spline over ten samples to each side.
    Spline,
    /// `2^(-p x^2)`, default p = 3.
    Gauss(f64),
    Sinc,
    /// One period of a raised cosine (`experimental`).
    Cosine,
}

impl Kernel {
    /// The default of the `scale` filter and of automatic conversions.
    pub const DEFAULT: Kernel = Kernel::Bicubic(0.0, 0.6);

    pub fn from_name(name: &str) -> Option<Kernel> {
        Some(match name {
            "fast_bilinear" => Kernel::FastBilinear,
            "bilinear" => Kernel::Bilinear,
            "bicubic" => Kernel::DEFAULT,
            "neighbor" | "point" | "nearest" => Kernel::Point,
            "area" => Kernel::Area,
            "lanczos" => Kernel::Lanczos(3.0),
            "spline" => Kernel::Spline,
            "gauss" => Kernel::Gauss(3.0),
            "sinc" => Kernel::Sinc,
            "experimental" => Kernel::Cosine,
            _ => return None,
        })
    }

    /// How many source samples the kernel covers when it is not widened.
    fn support(self) -> i64 {
        match self {
            Kernel::Point | Kernel::Area => 1,
            Kernel::Bilinear | Kernel::FastBilinear => 2,
            Kernel::Bicubic(..) => 4,
            Kernel::Lanczos(p) => (2.0 * p).ceil() as i64,
            Kernel::Gauss(_) | Kernel::Cosine => 8,
            Kernel::Spline | Kernel::Sinc => 20,
        }
    }

    /// Weight at distance `d` (30 fractional bits); `one` is the weight 1.0 and
    /// `inc` the size of an output sample in source samples (16 fractional bits).
    fn weight(self, d: i64, inc: i64, one: i64) -> i64 {
        use std::f64::consts::PI;
        let x = d as f64 * (1.0 / (1u64 << 30) as f64);
        let float = |w: f64| (w * one as f64) as i64;
        match self {
            Kernel::Bicubic(b, c) => {
                let (b, c) = ((b * (1 << 24) as f64) as i64, (c * (1 << 24) as f64) as i64);
                if d >= 1 << 31 {
                    return 0;
                }
                let d2 = (d * d) >> 30;
                let d3 = (d2 * d) >> 30;
                let w = if d < 1 << 30 {
                    (12 * (1 << 24) - 9 * b - 6 * c) * d3
                        + (-18 * (1 << 24) + 12 * b + 6 * c) * d2
                        + (6 * (1 << 24) - 2 * b) * (1 << 30)
                } else {
                    (-b - 6 * c) * d3 + (6 * b + 30 * c) * d2 + (-12 * b - 48 * c) * d + (8 * b + 24 * c) * (1 << 30)
                };
                w / ((1i64 << 54) / one)
            }
            Kernel::Area => {
                let e = (d - (1 << 29)) * inc;
                let half = 1i64 << 45;
                let w = if e < -half {
                    1i64 << 46
                } else if e < half {
                    half - e
                } else {
                    0
                };
                w * (one >> 46)
            }
            Kernel::Bilinear => ((1i64 << 30) - d).max(0) * (one >> 30),
            Kernel::Lanczos(p) if x > p => 0,
            Kernel::Lanczos(p) if d != 0 => float((x * PI).sin() * (x * PI / p).sin() / (x * x * PI * PI / p)),
            Kernel::Sinc if d != 0 => float((x * PI).sin() / (x * PI)),
            Kernel::Gauss(p) => float((-p * x * x).exp2()),
            Kernel::Spline => float(natural_spline(x)),
            Kernel::Cosine => float(if x < 1.0 { (x * PI).cos() * 0.5 + 0.5 } else { 0.0 }),
            // the centre of `lanczos` and `sinc`; the others never ask for a weight
            _ => one,
        }
    }
}

/// The natural cubic spline through a unit impulse, evaluated piece by piece.
fn natural_spline(mut x: f64) -> f64 {
    const P: f64 = -2.196152422706632;
    let (mut a, mut b, mut c, mut d) = (1.0, 0.0, P, -P - 1.0);
    while x > 1.0 {
        let next = (0.0, b + 2.0 * c + 3.0 * d, c + 3.0 * d, -b - 3.0 * c - 6.0 * d);
        (a, b, c, d) = next;
        x -= 1.0;
    }
    ((d * x + c) * x + b) * x + a
}

/// Taps of one axis: output sample `i` is the sum of `src[pos[i] + k] * coef[i * taps + k]`.
#[derive(Clone, Debug)]
pub struct Axis {
    pub taps: usize,
    pub pos: Vec<u32>,
    pub coef: Vec<i16>,
    /// Every output sample is the source sample of the same index.
    pub identity: bool,
    /// Every output sample is some source sample: the one at its position.
    pub copies: bool,
}

/// Geometry of one axis.
#[derive(Clone, Copy, Debug)]
pub struct Geometry {
    pub src: usize,
    pub dst: usize,
    /// Position of a sample inside its cell, in 1/256 (128 = centred).
    pub src_pos: i64,
    pub dst_pos: i64,
}

impl Geometry {
    /// Size of an output sample in source samples, 16 fractional bits.
    pub fn step(&self) -> i64 {
        (((self.src as i64) << 16) + (self.dst as i64 >> 1)) / self.dst as i64
    }
}

/// Weights with a magnitude below this share of 1.0 are dropped at both ends.
const CUTOFF: f64 = 0.002;

/// Largest number of taps a table may have (enormous reductions take another route).
const MAX_TAPS: usize = 1024;

/// Build the table of one axis. The taps of a sample add up to `unity`; their number is
/// rounded up to a multiple of `align`, which keeps a few weights that would otherwise
/// have been cut off. `None`: the geometry is outside what the tables can express.
pub fn build(g: Geometry, kernel: Kernel, unity: i64, align: usize) -> Option<Axis> {
    let (src, dst, inc) = (g.src as i64, g.dst as i64, g.step());
    if src < 1 || dst < 1 || src > 1 << 20 || dst > 1 << 20 {
        return None;
    }
    let n = g.dst;
    let shrink = (src / dst).max(1);
    let one: i64 = 1 << (54 - (63 - shrink.leading_zeros() as i64).min(8));
    let mut pos: Vec<i64> = Vec::with_capacity(n);
    let mut w: Vec<i64> = Vec::new();
    let size: usize;
    if (inc - 0x10000).abs() < 10 && g.src_pos == g.dst_pos {
        size = 1;
        pos.extend(0..dst);
        w.resize(n, one);
    } else if kernel == Kernel::Point {
        size = 1;
        let mut x = ((g.dst_pos * inc) >> 8) - ((g.src_pos * 0x8000) >> 7);
        for _ in 0..n {
            pos.push((x + (1 << 15)) >> 16);
            x += inc;
        }
        w.resize(n, one);
    } else if (inc <= 1 << 16 && kernel == Kernel::Area) || kernel == Kernel::FastBilinear {
        // enlarging by area is bilinear between the two nearest samples
        size = 2;
        let mut x = ((g.dst_pos * inc) >> 8) - ((g.src_pos * 0x8000) >> 7);
        for _ in 0..n {
            let first = x >> 16;
            pos.push(first);
            for s in [first, first + 1] {
                w.push((one - ((s << 16) - x).abs() * (one >> 16)).max(0));
            }
            x += inc;
        }
    } else {
        let sup = kernel.support();
        let taps = if inc <= 1 << 16 { 1 + sup } else { 1 + (sup * src + dst - 1) / dst };
        let taps = taps.min(src - 2).max(1);
        size = taps as usize;
        if size > MAX_TAPS {
            return None;
        }
        w.reserve(n * size);
        let mut x = ((g.dst_pos * inc) >> 7) - ((g.src_pos * 0x10000) >> 7);
        for _ in 0..n {
            // (rounds towards zero, also left of the first sample)
            let first = (x - (taps - 2) * (1 << 16)) / (1 << 17);
            pos.push(first);
            for s in first..first + taps {
                let mut d = ((s << 17) - x).abs() << 13;
                if inc > 1 << 16 {
                    // the kernel is as wide as an output sample
                    d = d * dst / src;
                }
                w.push(kernel.weight(d, inc, one));
            }
            x += 2 * inc;
        }
    }

    // Drop what hardly counts: shift every row left over its negligible first taps, and
    // find how many taps the longest row needs.
    let limit = CUTOFF * one as f64;
    let mut need = 0usize;
    for i in (0..n).rev() {
        let next = pos.get(i + 1).copied();
        let row = &mut w[i * size..(i + 1) * size];
        let mut lost = 0i64;
        for _ in 0..size {
            lost += row[0].abs();
            // positions must not run ahead of the next sample's
            if lost as f64 > limit || next.is_some_and(|p| pos[i] >= p) {
                break;
            }
            row.copy_within(1.., 0);
            row[size - 1] = 0;
            pos[i] += 1;
        }
        let mut used = size;
        lost = 0;
        for j in (1..size).rev() {
            lost += row[j].abs();
            if lost as f64 > limit {
                break;
            }
            used -= 1;
        }
        need = need.max(used);
    }
    // (a table of single samples is not padded: there is nothing to keep)
    let align = if size == 1 || (need == 1 && align == 2) { 1 } else { align.max(1) };
    let taps = need.next_multiple_of(align);

    let mut coef = vec![0i16; n * taps];
    let mut row = vec![0i64; taps];
    for i in 0..n {
        for (k, r) in row.iter_mut().enumerate() {
            *r = if k < size { w[i * size + k] } else { 0 };
        }
        // Taps outside the picture count for the sample at its edge.
        if pos[i] < 0 {
            for k in 1..taps {
                let to = (k as i64 + pos[i]).max(0) as usize;
                if to != k {
                    row[to] += row[k];
                    row[k] = 0;
                }
            }
            pos[i] = 0;
        }
        if pos[i] + taps as i64 > src {
            let shift = pos[i] + (taps as i64 - src).min(0);
            let mut beyond = 0i64;
            for k in (0..taps).rev() {
                if pos[i] + k as i64 >= src {
                    beyond += row[k];
                    row[k] = 0;
                }
            }
            for k in (0..taps).rev() {
                row[k] = if (k as i64) < shift { 0 } else { row[(k as i64 - shift) as usize] };
            }
            pos[i] -= shift;
            let last = usize::try_from(src - 1 - pos[i]).ok().filter(|l| *l < taps)?;
            row[last] += beyond;
        }
        // To the output precision, carrying the rounding error along.
        let sum: i64 = row.iter().sum();
        let sum = match (sum + unity / 2) / unity {
            0 => 1,
            s => s,
        };
        let mut err = 0i64;
        for (k, r) in row.iter().enumerate() {
            let v = r + err;
            let q = if v >= 0 { (v + (sum >> 1)) / sum } else { (v - (sum >> 1)) / sum };
            coef[i * taps + k] = q as i16;
            err = v - q * sum;
        }
    }
    // A picture smaller than the filter: the taps behind its end are all zero.
    let taps_in = taps.min(g.src);
    if taps_in < taps {
        let mut small = Vec::with_capacity(n * taps_in);
        for r in coef.chunks_exact(taps) {
            if r[taps_in..].iter().any(|c| *c != 0) {
                return None;
            }
            small.extend_from_slice(&r[..taps_in]);
        }
        coef = small;
    }
    let taps = taps_in;
    let mut out = Vec::with_capacity(n);
    for (p, _) in pos.iter().zip(0..n) {
        let p = u32::try_from(*p).ok()?;
        if p as usize + taps > g.src {
            return None;
        }
        out.push(p);
    }
    let identity = taps == 1 && g.src == g.dst && out.iter().enumerate().all(|(i, p)| *p as usize == i);
    let copies = kernel == Kernel::Point || identity;
    Some(Axis { taps, pos: out, coef, identity, copies })
}

/// Where a chroma sample lies inside its cell, in 1/256: `pos` is its offset from the
/// first luma sample it belongs to, in 1/256 of a luma sample (-513: centred).
pub fn chroma_position(pos: i64, log2_sub: u32) -> i64 {
    let pos = if pos == -1 || pos <= -513 { (128 << log2_sub) - 128 } else { pos };
    (pos + 128) >> log2_sub
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_add_up_and_stay_inside() {
        let kernels = [
            Kernel::Point,
            Kernel::Bilinear,
            Kernel::FastBilinear,
            Kernel::DEFAULT,
            Kernel::Area,
            Kernel::Lanczos(3.0),
            Kernel::Spline,
            Kernel::Gauss(3.0),
            Kernel::Sinc,
            Kernel::Cosine,
        ];
        for k in kernels {
            for (src, dst) in [(100, 37), (37, 100), (64, 64), (1, 9), (9, 1), (2, 5), (1920, 1280), (3, 2), (5, 3)] {
                for (unity, align) in [(1 << 14, 4), (1 << 12, 2)] {
                    let g = Geometry { src, dst, src_pos: 128, dst_pos: 128 };
                    let Some(a) = build(g, k, unity, align) else { panic!("{k:?} {src}->{dst}") };
                    assert_eq!((a.pos.len(), a.coef.len()), (dst, dst * a.taps));
                    for (p, r) in a.pos.iter().zip(a.coef.chunks_exact(a.taps)) {
                        assert!(*p as usize + a.taps <= src);
                        let sum: i64 = r.iter().map(|c| *c as i64).sum();
                        assert!((sum - unity).abs() <= 1, "{k:?} {src}->{dst}: {sum}");
                    }
                }
            }
        }
    }

    #[test]
    fn same_size_is_a_copy() {
        let g = Geometry { src: 50, dst: 50, src_pos: 128, dst_pos: 128 };
        assert!(build(g, Kernel::DEFAULT, 1 << 14, 4).unwrap().identity);
        // same size, other sample position: an interpolation
        let g = Geometry { src: 50, dst: 50, src_pos: 64, dst_pos: 128 };
        assert!(!build(g, Kernel::DEFAULT, 1 << 14, 4).unwrap().identity);
    }

    #[test]
    fn chroma_positions() {
        assert_eq!(chroma_position(-513, 1), 128);
        assert_eq!(chroma_position(0, 1), 64);
        assert_eq!(chroma_position(128, 1), 128);
        assert_eq!(chroma_position(-513, 0), 128);
    }
}
