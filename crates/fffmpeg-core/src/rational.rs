//! Exact rational numbers and timestamp rescaling.
use std::cmp::Ordering;
use std::fmt;

#[derive(Clone, Copy, Debug, Default)]
pub struct Rational {
    pub num: i64,
    pub den: i64,
}

pub const fn gcd(mut a: i64, mut b: i64) -> i64 {
    if a < 0 {
        a = -a;
    }
    if b < 0 {
        b = -b;
    }
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

impl Rational {
    pub const ZERO: Rational = Rational { num: 0, den: 1 };
    pub const ONE: Rational = Rational { num: 1, den: 1 };
    /// Microsecond time base (the "global" time base, like AV_TIME_BASE_Q).
    pub const MICROS: Rational = Rational { num: 1, den: 1_000_000 };
    pub const MILLIS: Rational = Rational { num: 1, den: 1000 };

    pub const fn new(num: i64, den: i64) -> Self {
        Rational { num, den }
    }

    pub fn reduced(self) -> Self {
        let g = gcd(self.num, self.den);
        if g == 0 {
            return self;
        }
        let (mut n, mut d) = (self.num / g, self.den / g);
        if d < 0 {
            n = -n;
            d = -d;
        }
        Rational { num: n, den: d }
    }

    pub fn is_valid(self) -> bool {
        self.den != 0 && self.num != 0
    }

    pub fn inv(self) -> Self {
        Rational { num: self.den, den: self.num }
    }

    pub fn as_f64(self) -> f64 {
        if self.den == 0 {
            0.0
        } else {
            self.num as f64 / self.den as f64
        }
    }

    pub fn mul(self, o: Rational) -> Rational {
        Rational::new(self.num * o.num, self.den * o.den).reduced()
    }

    pub fn div(self, o: Rational) -> Rational {
        Rational::new(self.num * o.den, self.den * o.num).reduced()
    }

    /// Best rational approximation of `v` with denominator <= `max_den`.
    pub fn from_f64(v: f64, max_den: i64) -> Rational {
        if !v.is_finite() {
            return Rational::ZERO;
        }
        let neg = v < 0.0;
        let mut x = v.abs();
        let (mut p0, mut q0, mut p1, mut q1) = (0i64, 1i64, 1i64, 0i64);
        for _ in 0..64 {
            let a = x.floor();
            if a > 1e15 {
                break;
            }
            let ai = a as i64;
            let p2 = ai.saturating_mul(p1).saturating_add(p0);
            let q2 = ai.saturating_mul(q1).saturating_add(q0);
            if q2 > max_den || q2 <= 0 {
                break;
            }
            p0 = p1;
            q0 = q1;
            p1 = p2;
            q1 = q2;
            let frac = x - a;
            if frac < 1e-12 {
                break;
            }
            x = 1.0 / frac;
        }
        if q1 == 0 {
            return Rational::ZERO;
        }
        Rational::new(if neg { -p1 } else { p1 }, q1)
    }

    /// Parse "30", "30000/1001", "29.97", "1:25" and the ffmpeg frame-rate names.
    pub fn parse(s: &str) -> Option<Rational> {
        let s = s.trim();
        match s {
            "ntsc" => return Some(Rational::new(30000, 1001)),
            "pal" => return Some(Rational::new(25, 1)),
            "film" => return Some(Rational::new(24, 1)),
            "ntsc-film" => return Some(Rational::new(24000, 1001)),
            _ => {}
        }
        if let Some((a, b)) = s.split_once('/').or_else(|| s.split_once(':')) {
            let n: f64 = a.trim().parse().ok()?;
            let d: f64 = b.trim().parse().ok()?;
            if d == 0.0 {
                return None;
            }
            if n.fract() == 0.0 && d.fract() == 0.0 {
                return Some(Rational::new(n as i64, d as i64).reduced());
            }
            return Some(Rational::from_f64(n / d, 1_000_000));
        }
        if let Ok(i) = s.parse::<i64>() {
            return Some(Rational::new(i, 1));
        }
        let f: f64 = s.parse().ok()?;
        // Recognise the NTSC family exactly.
        for base in [24000i64, 30000, 60000, 120000] {
            let r = Rational::new(base, 1001);
            if (r.as_f64() - f).abs() < 0.006 {
                return Some(r);
            }
        }
        Some(Rational::from_f64(f, 1_000_000))
    }
}

impl PartialEq for Rational {
    fn eq(&self, o: &Self) -> bool {
        (self.num as i128) * (o.den as i128) == (o.num as i128) * (self.den as i128)
    }
}
impl Eq for Rational {}

impl PartialOrd for Rational {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        let l = (self.num as i128) * (o.den as i128);
        let r = (o.num as i128) * (self.den as i128);
        let flip = (self.den < 0) ^ (o.den < 0);
        Some(if flip { r.cmp(&l) } else { l.cmp(&r) })
    }
}

impl fmt::Display for Rational {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.num, self.den)
    }
}

/// Rescale `ts` from time base `from` to time base `to`, rounding to nearest.
pub fn rescale(ts: i64, from: Rational, to: Rational) -> i64 {
    if from.den == 0 || to.num == 0 || to.den == 0 {
        return ts;
    }
    if from.num == to.num && from.den == to.den {
        return ts;
    }
    let num = (ts as i128) * (from.num as i128) * (to.den as i128);
    let den = (from.den as i128) * (to.num as i128);
    div_round(num, den) as i64
}

/// Rescale rounding toward negative infinity.
pub fn rescale_floor(ts: i64, from: Rational, to: Rational) -> i64 {
    if from.den == 0 || to.num == 0 || to.den == 0 {
        return ts;
    }
    let num = (ts as i128) * (from.num as i128) * (to.den as i128);
    let den = (from.den as i128) * (to.num as i128);
    num.div_euclid(den) as i64
}

/// `a * b / c` with rounding to nearest, without overflow.
pub fn mul_div(a: i64, b: i64, c: i64) -> i64 {
    if c == 0 {
        return 0;
    }
    div_round((a as i128) * (b as i128), c as i128) as i64
}

fn div_round(num: i128, den: i128) -> i128 {
    let (num, den) = if den < 0 { (-num, -den) } else { (num, den) };
    if num >= 0 {
        (num + den / 2) / den
    } else {
        -((-num + den / 2) / den)
    }
}

/// Convert a timestamp to seconds.
pub fn ts_to_secs(ts: i64, tb: Rational) -> f64 {
    ts as f64 * tb.as_f64()
}

/// Parse a duration the way ffmpeg does (`av_parse_time` for durations): `[-]HH:MM:SS[.m...]`,
/// `[-]MM:SS[.m...]` or `[-]S+[.m...]` with an optional `s`, `ms` or `us` after the
/// seconds form. Returns microseconds.
///
/// The fraction is cut after the sixth digit, not rounded: `0.1234567` is 123456 µs
/// and `1.9999999` is 1999999 µs. With `ms` the digits after the point count
/// thousandths of a millisecond (`1.5ms` is 1500 µs); with `us` they are dropped.
///
/// Forms ffmpeg rejects but earlier versions of this function took (`.5`, `1e-3`,
/// `90:00`) are still read, as a decimal number of seconds or minutes, rounded to the
/// microsecond.
pub fn parse_time(s: &str) -> Option<i64> {
    let s = s.trim();
    let (neg, body) = match s.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, s),
    };
    let us = parse_time_strict(body).or_else(|| parse_time_lenient(body))?;
    Some(if neg { -us } else { us })
}

/// Up to `max` leading digits of `s` as a number and the rest; `None` without a digit.
fn leading_number(s: &str, max: usize) -> Option<(i64, &str)> {
    let n = s.bytes().take(max).take_while(u8::is_ascii_digit).count();
    if n == 0 {
        return None;
    }
    Some((s[..n].parse().ok()?, &s[n..]))
}

/// `HH:MM:SS` (any number of hours) or `MM:SS`, minutes and seconds of one or two
/// digits up to 59: the seconds and what follows.
fn clock(s: &str) -> Option<(i64, &str)> {
    let field = |s| leading_number(s, 2).filter(|(v, _)| *v <= 59);
    let hms = || {
        let (h, r) = leading_number(s, 18)?;
        let (m, r) = field(r.strip_prefix(':')?)?;
        let (sec, r) = field(r.strip_prefix(':')?)?;
        Some((h.checked_mul(3600)? + m * 60 + sec, r))
    };
    let ms = || {
        let (m, r) = field(s)?;
        let (sec, r) = field(r.strip_prefix(':')?)?;
        Some((m * 60 + sec, r))
    };
    hms().or_else(ms)
}

fn parse_time_strict(s: &str) -> Option<i64> {
    let (seconds, rest) = match clock(s) {
        Some(v) => v,
        None => leading_number(s.strip_prefix('+').unwrap_or(s), 18)?,
    };
    // six digits of the fraction count, further ones are skipped
    let mut micros = 0i64;
    let mut rest = rest;
    if let Some(frac) = rest.strip_prefix('.') {
        let digits = frac.bytes().take_while(u8::is_ascii_digit).count();
        let mut unit = 100_000;
        for d in frac.bytes().take(digits.min(6)) {
            micros += unit * (d - b'0') as i64;
            unit /= 10;
        }
        rest = &frac[digits..];
    }
    let (scale, micros) = match rest {
        "" | "s" => (1_000_000, micros),
        "ms" => (1000, micros / 1000),
        "us" => (1, 0),
        _ => return None,
    };
    seconds.checked_mul(scale)?.checked_add(micros)
}

fn parse_time_lenient(s: &str) -> Option<i64> {
    let v: f64 = if let Some(r) = s.strip_suffix("ms") {
        r.parse::<f64>().ok()? / 1e3
    } else if let Some(r) = s.strip_suffix("us") {
        r.parse::<f64>().ok()? / 1e6
    } else if let Some(r) = s.strip_suffix('s') {
        r.parse::<f64>().ok()?
    } else if s.contains(':') {
        let parts: Vec<&str> = s.split(':').collect();
        if parts.len() > 3 {
            return None;
        }
        let mut total = 0.0;
        for p in &parts {
            total = total * 60.0 + p.parse::<f64>().ok()?;
        }
        total
    } else {
        s.parse::<f64>().ok()?
    };
    if !v.is_finite() || v.abs() > 9.0e12 {
        return None;
    }
    Some((v * 1e6).round() as i64)
}

/// Format microseconds as `HH:MM:SS.cc`.
pub fn format_time(us: i64) -> String {
    let neg = us < 0;
    let us = us.unsigned_abs();
    let cs = (us + 5000) / 10_000;
    let (h, m, s, c) = (cs / 360_000, (cs / 6000) % 60, (cs / 100) % 60, cs % 100);
    format!("{}{:02}:{:02}:{:02}.{:02}", if neg { "-" } else { "" }, h, m, s, c)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rescale_basic() {
        assert_eq!(rescale(90000, Rational::new(1, 90000), Rational::new(1, 1000)), 1000);
        assert_eq!(rescale(1, Rational::new(1001, 30000), Rational::MICROS), 33367);
        assert_eq!(rescale(-3, Rational::new(1, 2), Rational::new(1, 1)), -2);
    }
    #[test]
    fn parse() {
        assert_eq!(Rational::parse("30000/1001"), Some(Rational::new(30000, 1001)));
        assert_eq!(Rational::parse("29.97"), Some(Rational::new(30000, 1001)));
        assert_eq!(Rational::parse("25"), Some(Rational::new(25, 1)));
        assert_eq!(parse_time("01:02:03.5"), Some(3_723_500_000));
        assert_eq!(parse_time("90"), Some(90_000_000));
        assert_eq!(parse_time("250ms"), Some(250_000));
        assert_eq!(format_time(3_723_500_000), "01:02:03.50");
    }
    #[test]
    fn times_are_cut_at_the_microsecond_like_ffmpeg() {
        // every value here is what ffmpeg 8.1 makes of the string (seen through the
        // number of samples `-t` lets through)
        for (text, us) in [
            ("0.1234567", 123_456),
            ("1.9999999", 1_999_999),
            ("0.0000005", 0),
            ("0.0000319", 31),
            ("1.0000115", 1_000_011),
            ("2.00001", 2_000_010),
            ("-1.9999999", -1_999_999),
            ("-0.5", -500_000),
            ("00:00:01.2345678", 1_234_567),
            ("0:1.5", 1_500_000),
            ("00:01", 1_000_000),
            ("1:2:3", 3_723_000_000),
            ("100:00:00.25", 360_000_250_000),
            ("1234567us", 1_234_567),
            ("1.5us", 1),
            ("1234.5678ms", 1_234_567),
            ("1.5ms", 1500),
            ("0.0009999ms", 0),
            ("1.5s", 1_500_000),
            ("+1", 1_000_000),
            ("3.", 3_000_000),
            ("  7 ", 7_000_000),
        ] {
            assert_eq!(parse_time(text), Some(us), "{text}");
        }
        // not ffmpeg's forms, kept from before
        assert_eq!(parse_time(".5"), Some(500_000));
        assert_eq!(parse_time("1e-1"), Some(100_000));
        assert_eq!(parse_time("90:00"), Some(5_400_000_000));
        for bad in ["", "abc", "1:2:3:4", "1.5x", "1 5", "-", "1.5msx", "nan", "inf"] {
            assert_eq!(parse_time(bad), None, "{bad}");
        }
    }
}
