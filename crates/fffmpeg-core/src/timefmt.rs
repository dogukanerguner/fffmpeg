//! Local calendar time and the `strftime` conversions file names use (`-strftime 1`).
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

/// Offset of local time from UTC in seconds. std has no time zone support: the system's
/// `date +%z` is asked once; UTC when that is unavailable.
fn local_offset() -> i64 {
    static OFF: OnceLock<i64> = OnceLock::new();
    *OFF.get_or_init(|| {
        let out = std::process::Command::new("date").arg("+%z").stdin(std::process::Stdio::null()).output();
        let Ok(out) = out else { return 0 };
        parse_utc_offset(String::from_utf8_lossy(&out.stdout).trim()).unwrap_or(0)
    })
}

/// Parse `+HHMM` / `-HHMM`.
fn parse_utc_offset(s: &str) -> Option<i64> {
    let b = s.as_bytes();
    if b.len() != 5 || !(b[0] == b'+' || b[0] == b'-') || !b[1..].iter().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let v = s[1..3].parse::<i64>().ok()? * 3600 + s[3..5].parse::<i64>().ok()? * 60;
    Some(if b[0] == b'-' { -v } else { v })
}

const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
];
const DAYS: [&str; 7] = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];

/// Expand `fmt` for `unix_secs` shifted by `utc_offset` seconds (C locale). Conversions:
/// `%Y %y %C %m %d %e %H %I %M %S %p %b %h %B %a %A %j %u %w %T %R %D %F %z %s %n %t %%`;
/// anything else is kept as written.
pub fn strftime_at(fmt: &str, unix_secs: i64, utc_offset: i64) -> String {
    let total = unix_secs.saturating_add(utc_offset).clamp(-62_000_000_000_000, 62_000_000_000_000);
    let days = total.div_euclid(86400);
    let rem = total.rem_euclid(86400);
    let (hour, min, sec) = (rem / 3600, rem % 3600 / 60, rem % 60);
    // Days since 1970-01-01 to year / month / day (proleptic Gregorian calendar).
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    let leap = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
    const CUM: [i64; 12] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
    let yday = CUM[(month - 1) as usize] + day + i64::from(leap && month > 2);
    let weekday = (days + 4).rem_euclid(7);
    let h12 = if hour % 12 == 0 { 12 } else { hour % 12 };

    let mut out = String::with_capacity(fmt.len() + 16);
    let mut it = fmt.chars();
    while let Some(ch) = it.next() {
        if ch != '%' {
            out.push(ch);
            continue;
        }
        let Some(f) = it.next() else {
            out.push('%');
            break;
        };
        match f {
            'Y' => out.push_str(&year.to_string()),
            'y' => out.push_str(&format!("{:02}", year.rem_euclid(100))),
            'C' => out.push_str(&format!("{:02}", year.div_euclid(100))),
            'm' => out.push_str(&format!("{month:02}")),
            'd' => out.push_str(&format!("{day:02}")),
            'e' => out.push_str(&format!("{day:2}")),
            'H' => out.push_str(&format!("{hour:02}")),
            'I' => out.push_str(&format!("{h12:02}")),
            'M' => out.push_str(&format!("{min:02}")),
            'S' => out.push_str(&format!("{sec:02}")),
            'p' => out.push_str(if hour < 12 { "AM" } else { "PM" }),
            'b' | 'h' => out.push_str(&MONTHS[(month - 1) as usize][..3]),
            'B' => out.push_str(MONTHS[(month - 1) as usize]),
            'a' => out.push_str(&DAYS[weekday as usize][..3]),
            'A' => out.push_str(DAYS[weekday as usize]),
            'j' => out.push_str(&format!("{yday:03}")),
            'u' => out.push_str(&(if weekday == 0 { 7 } else { weekday }).to_string()),
            'w' => out.push_str(&weekday.to_string()),
            'T' => out.push_str(&format!("{hour:02}:{min:02}:{sec:02}")),
            'R' => out.push_str(&format!("{hour:02}:{min:02}")),
            'D' => out.push_str(&format!("{month:02}/{day:02}/{:02}", year.rem_euclid(100))),
            'F' => out.push_str(&format!("{year}-{month:02}-{day:02}")),
            'z' => {
                let o = utc_offset.abs();
                out.push_str(&format!("{}{:02}{:02}", if utc_offset < 0 { '-' } else { '+' }, o / 3600, o % 3600 / 60));
            }
            's' => out.push_str(&unix_secs.to_string()),
            'n' => out.push('\n'),
            't' => out.push('\t'),
            '%' => out.push('%'),
            other => {
                out.push('%');
                out.push(other);
            }
        }
    }
    out
}

/// Expand `fmt` with the current local time.
pub fn strftime_now(fmt: &str) -> String {
    let now = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
    strftime_at(fmt, now, local_offset())
}

/// `2020-01-02T03:04:05Z` (or with a space, fractions, no zone) → seconds since 1970.
pub fn parse_date(s: &str) -> Option<i64> {
    let s = s.trim();
    let b = s.as_bytes();
    if b.len() < 10 || b[4] != b'-' || b[7] != b'-' {
        return None;
    }
    let num = |r: std::ops::Range<usize>| s.get(r)?.parse::<i64>().ok();
    let (y, m, d) = (num(0..4)?, num(5..7)?, num(8..10)?);
    let (mut hh, mut mm, mut ss) = (0, 0, 0);
    if b.len() >= 19 && (b[10] == b'T' || b[10] == b' ') {
        hh = num(11..13)?;
        mm = num(14..16)?;
        ss = num(17..19)?;
    }
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    // days from civil (Howard Hinnant's algorithm)
    let yy = if m <= 2 { y - 1 } else { y };
    let era = yy.div_euclid(400);
    let yoe = yy.rem_euclid(400);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    Some(days * 86400 + hh * 3600 + mm * 60 + ss)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conversions() {
        // 2024-02-29 13:05:09 UTC, a Thursday
        let t = 1_709_211_909;
        assert_eq!(strftime_at("%Y-%m-%d_%H-%M-%S", t, 0), "2024-02-29_13-05-09");
        assert_eq!(strftime_at("%F %T %a %b %j %u %p %I", t, 0), "2024-02-29 13:05:09 Thu Feb 060 4 PM 01");
        assert_eq!(strftime_at("shot_%Y_%%d.png", t, 0), "shot_2024_%d.png");
        assert_eq!(strftime_at("%s %z %q %", t, 3600 * 3), "1709211909 +0300 %q %");
        assert_eq!(strftime_at("%H", t, -3600 * 14), "23");
        assert_eq!(strftime_at("%F", 0, 0), "1970-01-01");
        assert_eq!(strftime_at("%F", -1, 0), "1969-12-31");
        assert_eq!(parse_utc_offset("-0530"), Some(-19800));
        assert_eq!(parse_utc_offset("0530"), None);
    }

    #[test]
    fn dates() {
        assert_eq!(parse_date("1970-01-02T00:00:00Z"), Some(86400));
        assert_eq!(parse_date("2020-01-02 03:04:05"), Some(1_577_934_245));
        assert_eq!(parse_date("yesterday"), None);
    }
}
