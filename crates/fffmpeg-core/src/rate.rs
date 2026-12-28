//! The base frame rate of a stream: the slowest one that has a tick for every frame.
//!
//! A container's average rate drops as soon as a frame is missing or a splice leaves a
//! gap, but the frames still lie on the grid they were made on. ffmpeg calls that rate
//! `r_frame_rate` and clocks its filter graphs and encoders with it. The limits below
//! were found by feeding ffmpeg files with chosen timestamps.
use crate::rational::Rational;

/// Decode timestamps looked at: ffmpeg does not notice a gap behind them.
const WINDOW: usize = 99;
/// It makes a first guess after this many of them, and keeps it when nothing fits in the end.
/// (More with a clock below [`COARSE`] ticks per second.)
const FIRST: usize = 22;
const FIRST_COARSE: usize = 42;
const COARSE: i128 = 2000;
/// Faster grids are taken for jitter.
const FASTEST: i128 = 500;
/// The largest spread (see [`nearest_common_rate`]) that is still a grid.
const FITS: f64 = 0.1915;
const FITS_FIRST: f64 = 0.2176;

fn gcd(mut a: i64, mut b: i64) -> i64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a.abs()
}

/// The base rate of frames decoded at `dts` (in units of `tb`), if they have one.
pub fn base_rate(dts: impl Iterator<Item = i64>, tb: Rational) -> Option<Rational> {
    let dts: Vec<i64> = dts.take(WINDOW).collect();
    if dts.len() < 2 || !tb.is_valid() {
        return None;
    }
    let step = dts.windows(2).fold(0, |g, w| gcd(g, w[1].wrapping_sub(w[0])));
    let (ticks, per) = (tb.den as i128, tb.num as i128 * step as i128);
    if step > 0 && ticks < FASTEST * per {
        return Some(Rational::new(tb.den, tb.num.checked_mul(step)?).reduced());
    }
    nearest_common_rate(&dts, tb, FITS).or_else(|| {
        let first = if ticks < COARSE * tb.num as i128 { FIRST_COARSE } else { FIRST };
        dts.get(..first).and_then(|dts| nearest_common_rate(dts, tb, FITS_FIRST))
    })
}

/// The usual rate whose grid the timestamps are closest to, when they are close to one.
fn nearest_common_rate(dts: &[i64], tb: Rational, limit: f64) -> Option<Rational> {
    // twelfths up to 30, then whole rates
    let slow = (12..30 * 12).map(|n| Rational::new(n, 12));
    let whole = (30..=60).chain([80, 120, 240]).map(|n| Rational::new(n, 1));
    let ntsc = [24, 30, 48, 60, 120, 240].map(|n| Rational::new(n * 1000, 1001));
    // no grid is coarser than the frames on it
    let span = (dts[dts.len() - 1] - dts[0]) as f64 * tb.as_f64();
    let slowest = 0.98 * (dts.len() - 1) as f64 / span;
    // how far the positions between two ticks are spread, wherever the grid begins
    let spread = |r: Rational| {
        let k = tb.as_f64() * r.as_f64();
        let (mut re, mut im) = (0.0, 0.0);
        for t in dts {
            let a = ((t - dts[0]) as f64 * k).fract() * std::f64::consts::TAU;
            re += a.cos();
            im += a.sin();
        }
        1.0 - f64::hypot(re, im) / dts.len() as f64
    };
    let mut best = (limit, None);
    for r in slow.chain(whole).chain(ntsc).filter(|r| r.as_f64() >= slowest) {
        // (the multiples of a rate fit as well as the rate itself)
        let s = spread(r);
        if s < best.0 - if best.1.is_some() { 5e-4 } else { 0.0 } {
            best = (s, Some(r.reduced()));
        }
    }
    best.1
}

/// The rate that clocks what is made of a stream: the base rate, unless it is a fine grid
/// (above 210) for a slow stream (below 70 frames per second on average).
pub fn clock_rate(base: Rational, average: Rational) -> Rational {
    let known = |r: Rational| r.is_valid() && r.num > 0;
    match (known(base), known(average)) {
        (false, _) => average,
        (true, true) if base.as_f64() > 210.0 && average.as_f64() < 70.0 => average,
        _ => base,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rate(f: impl Fn(i64) -> i64) -> Option<(i64, i64)> {
        base_rate((0..240).map(f), Rational::new(1, 90000)).map(|r| (r.num, r.den))
    }

    /// The expected values are ffprobe's `r_frame_rate` of files with these timestamps.
    #[test]
    fn base_rates_match_ffprobe() {
        let gap = |at: i64, d: i64| rate(move |n| n * 3000 + (n > at) as i64 * d);
        assert_eq!(rate(|n| n * 3000), Some((30, 1)));
        assert_eq!(gap(8, 1500), Some((60, 1)));
        assert_eq!(gap(97, 1500), Some((60, 1)));
        assert_eq!(gap(98, 1500), Some((30, 1)));
        for (d, want) in [(500, 180), (750, 120), (900, 300), (1000, 90), (1100, 240), (1200, 150), (1300, 60)] {
            assert_eq!(gap(8, d), Some((want, 1)), "{d}");
        }
        for (step, want) in [
            (1500, (60, 1)),
            (1800, (50, 1)),
            (2000, (45, 1)),
            (2500, (36, 1)),
            (3003, (30000, 1001)),
            (3500, (103, 4)),
            (4000, (45, 2)),
        ] {
            assert_eq!(rate(|n| n * step + (n > 8) as i64 * 17), Some(want), "{step}");
        }
        assert_eq!(rate(|n| n * 1250 + (n > 8) as i64 * 17), None);
        assert_eq!(rate(|n| n * 9000 + n % 2 * 777), Some((55, 1)));
        assert_eq!(rate(|n| n * 3750 + (n > 30) as i64 * 1111), Some((240, 1)));
        assert_eq!(rate(|n| n * 3000 + n * 37 % 11 * 40), Some((30, 1)));
        assert_eq!(rate(|n| n * 3003 + n * 37 % 11 * 400), Some((38, 1)));
    }

    #[test]
    fn fine_grids_do_not_clock_slow_streams() {
        let r = |n, d| Rational::new(n, d);
        assert_eq!(clock_rate(r(30, 1), r(791040, 26419)), r(30, 1));
        assert_eq!(clock_rate(r(240, 1), r(30, 1)), r(30, 1));
        assert_eq!(clock_rate(r(9000, 43), r(26, 1)), r(9000, 43));
        assert_eq!(clock_rate(r(300, 1), r(72000, 967)), r(300, 1));
        assert_eq!(clock_rate(Rational::ZERO, r(25, 1)), r(25, 1));
        assert_eq!(clock_rate(r(25, 1), Rational::ZERO), r(25, 1));
    }
}
