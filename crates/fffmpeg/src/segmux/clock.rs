//! Local wall-clock time for `-strftime 1` file names, `EXT-X-PROGRAM-DATE-TIME` and
//! `-segment_atclocktime`: the UTC offset comes from the system's time zone file (TZif,
//! RFC 8536) or a POSIX `TZ` rule, without any platform call. Where no zone information
//! is found (Windows) the time is UTC.
use std::time::{SystemTime, UNIX_EPOCH};

/// A broken-down local time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalTime {
    pub year: i64,
    pub month: u32,
    pub day: u32,
    pub hour: u32,
    pub min: u32,
    pub sec: u32,
    pub micros: u32,
    /// Day of the week, 0 = Sunday.
    pub wday: u32,
    /// Day of the year, 0 based.
    pub yday: u32,
    /// Seconds east of UTC.
    pub utc_offset: i32,
    pub unix: i64,
}

fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let mp = (m as i64 + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719468;
    let era = z.div_euclid(146097);
    let doe = z.rem_euclid(146097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (yoe + era * 400 + if m <= 2 { 1 } else { 0 }, m, d)
}

/// Break `unix` seconds (+ `micros`) down with a fixed UTC offset.
pub fn broken_down(unix: i64, micros: u32, utc_offset: i32) -> LocalTime {
    let t = unix + utc_offset as i64;
    let days = t.div_euclid(86400);
    let secs = t.rem_euclid(86400) as u32;
    let (year, month, day) = civil_from_days(days);
    LocalTime {
        year,
        month,
        day,
        hour: secs / 3600,
        min: secs / 60 % 60,
        sec: secs % 60,
        micros,
        wday: (days + 4).rem_euclid(7) as u32,
        yday: (days - days_from_civil(year, 1, 1)) as u32,
        utc_offset,
        unix,
    }
}

fn be32(b: &[u8], at: usize) -> Option<u32> {
    b.get(at..at + 4).map(|s| u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

/// UTC offset at `unix` from the contents of a TZif file.
fn tzif_offset(data: &[u8], unix: i64) -> Option<i32> {
    if data.get(..4)? != b"TZif" {
        return None;
    }
    let version = data[4];
    let counts = |at: usize| -> Option<[usize; 6]> {
        let mut c = [0usize; 6];
        for (i, v) in c.iter_mut().enumerate() {
            *v = be32(data, at + 20 + i * 4)? as usize;
        }
        Some(c)
    };
    let mut at = 0usize;
    let mut c = counts(0)?;
    let mut tsize = 4usize;
    if version >= b'2' {
        // skip the 32 bit block
        at = 44 + c[3] * 5 + c[4] * 6 + c[5] + c[2] * 8 + c[1] + c[0];
        if data.get(at..at + 4)? != b"TZif" {
            return None;
        }
        c = counts(at)?;
        tsize = 8;
    }
    let [isut, isstd, leap, timecnt, typecnt, charcnt] = c;
    if typecnt == 0 || timecnt > 100_000 || typecnt > 256 {
        return None;
    }
    let times = at + 44;
    let idxs = times + timecnt * tsize;
    let types = idxs + timecnt;
    let end = types + typecnt * 6 + charcnt + leap * (tsize + 4) + isstd + isut;
    let ttype = |i: usize| -> Option<i32> { be32(data, types + i * 6).map(|v| v as i32) };
    let time_at = |i: usize| -> Option<i64> {
        let p = times + i * tsize;
        if tsize == 8 {
            data.get(p..p + 8).map(|s| i64::from_be_bytes(s.try_into().unwrap()))
        } else {
            be32(data, p).map(|v| v as i32 as i64)
        }
    };
    let mut found: Option<usize> = None;
    for i in 0..timecnt {
        if time_at(i)? <= unix {
            found = Some(i);
        } else {
            break;
        }
    }
    // After the last transition the footer rule decides (slim files end early).
    if version >= b'2' && found.map_or(timecnt == 0, |i| i + 1 == timecnt) {
        if let Some(footer) = data.get(end..) {
            let text = String::from_utf8_lossy(footer);
            let rule = text.trim_matches(|c: char| c == '\n' || c == '\0' || c.is_whitespace());
            if !rule.is_empty() {
                if let Some(o) = posix_tz_offset(rule, unix) {
                    return Some(o);
                }
            }
        }
    }
    match found {
        Some(i) => ttype(*data.get(idxs + i)? as usize),
        None => ttype(0),
    }
}

/// `[+-]hh[:mm[:ss]]` as seconds; returns the rest of the string.
fn parse_hms(s: &str) -> Option<(i32, &str)> {
    let (neg, mut rest) = match s.as_bytes().first()? {
        b'-' => (true, &s[1..]),
        b'+' => (false, &s[1..]),
        _ => (false, s),
    };
    let mut total = 0i32;
    for (i, unit) in [3600, 60, 1].iter().enumerate() {
        let n = rest.bytes().take_while(|b| b.is_ascii_digit()).count();
        if n == 0 {
            if i == 0 {
                return None;
            }
            break;
        }
        total += rest[..n].parse::<i32>().ok()?.min(1000) * unit;
        rest = &rest[n..];
        match rest.strip_prefix(':') {
            Some(r) if i < 2 => rest = r,
            _ => break,
        }
    }
    Some((if neg { -total } else { total }, rest))
}

fn tz_name(s: &str) -> Option<&str> {
    if let Some(r) = s.strip_prefix('<') {
        return r.find('>').map(|i| &r[i + 1..]);
    }
    let n = s.bytes().take_while(|b| b.is_ascii_alphabetic()).count();
    (n >= 3).then(|| &s[n..])
}

/// Seconds since the start of `year` (local standard/daylight time) at which a `Mm.w.d`,
/// `Jn` or `n` rule fires.
fn rule_seconds(rule: &str, year: i64) -> Option<i64> {
    let (date, time) = match rule.split_once('/') {
        Some((d, t)) => (d, parse_hms(t)?.0),
        None => (rule, 7200),
    };
    let leap = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
    let day = if let Some(m) = date.strip_prefix('M') {
        let mut it = m.split('.');
        let month: u32 = it.next()?.parse().ok()?;
        let week: i64 = it.next()?.parse().ok()?;
        let wday: i64 = it.next()?.parse().ok()?;
        if !(1..=12).contains(&month) || !(1..=5).contains(&week) || !(0..=6).contains(&wday) {
            return None;
        }
        let first = days_from_civil(year, month, 1);
        let first_wday = (first + 4).rem_euclid(7);
        let mut d = first + (wday - first_wday).rem_euclid(7) + (week - 1) * 7;
        let next_month =
            if month == 12 { days_from_civil(year + 1, 1, 1) } else { days_from_civil(year, month + 1, 1) };
        while d >= next_month {
            d -= 7;
        }
        d - days_from_civil(year, 1, 1)
    } else if let Some(j) = date.strip_prefix('J') {
        let n: i64 = j.parse().ok()?;
        n - 1 + if leap && n >= 60 { 1 } else { 0 }
    } else {
        date.parse::<i64>().ok()?
    };
    Some(day * 86400 + time as i64)
}

/// UTC offset at `unix` for a POSIX `TZ` rule such as `CET-1CEST,M3.5.0,M10.5.0/3`.
pub fn posix_tz_offset(tz: &str, unix: i64) -> Option<i32> {
    let rest = tz_name(tz)?;
    let (std_west, rest) = parse_hms(rest)?;
    let std_off = -std_west;
    if rest.is_empty() {
        return Some(std_off);
    }
    let rest = tz_name(rest)?;
    let (dst_off, rest) = match parse_hms(rest) {
        Some((w, r)) => (-w, r),
        None => (std_off + 3600, rest),
    };
    let rules = rest.strip_prefix(',').unwrap_or("M3.2.0,M11.1.0");
    let (start, end) = rules.split_once(',')?;
    let year = broken_down(unix, 0, std_off).year;
    let jan1 = days_from_civil(year, 1, 1) * 86400;
    let dst_start = jan1 + rule_seconds(start, year)? - std_off as i64;
    let dst_end = jan1 + rule_seconds(end, year)? - dst_off as i64;
    let in_dst =
        if dst_start <= dst_end { unix >= dst_start && unix < dst_end } else { !(unix >= dst_end && unix < dst_start) };
    Some(if in_dst { dst_off } else { std_off })
}

/// The UTC offset of the local time zone at `unix`.
pub fn local_offset(unix: i64) -> i32 {
    let from_file = |path: &str| std::fs::read(path).ok().and_then(|d| tzif_offset(&d, unix));
    match std::env::var("TZ") {
        Ok(tz) if !tz.is_empty() => {
            let name = tz.strip_prefix(':').unwrap_or(&tz);
            if name.starts_with('/') {
                return from_file(name).unwrap_or(0);
            }
            if name == "UTC" || name == "UTC0" || name == "GMT" {
                return 0;
            }
            if !name.contains("..") {
                for dir in ["/usr/share/zoneinfo", "/var/db/timezone/zoneinfo", "/usr/lib/zoneinfo"] {
                    if let Some(o) = from_file(&format!("{dir}/{name}")) {
                        return o;
                    }
                }
            }
            posix_tz_offset(name, unix).unwrap_or(0)
        }
        _ => from_file("/etc/localtime").unwrap_or(0),
    }
}

pub fn now() -> LocalTime {
    let d = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
    let unix = d.as_secs() as i64;
    broken_down(unix, d.subsec_micros(), local_offset(unix))
}

/// Microseconds since local midnight.
pub fn local_micros_of_day() -> i64 {
    let t = now();
    (t.hour as i64 * 3600 + t.min as i64 * 60 + t.sec as i64) * 1_000_000 + t.micros as i64
}

const WDAYS: [&str; 7] = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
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

/// `strftime` in the C locale. `None` for a conversion that is not supported.
pub fn strftime(fmt: &str, t: &LocalTime) -> Option<String> {
    let mut o = String::with_capacity(fmt.len() + 16);
    let mut it = fmt.chars();
    while let Some(c) = it.next() {
        if c != '%' {
            o.push(c);
            continue;
        }
        let h12 = if t.hour % 12 == 0 { 12 } else { t.hour % 12 };
        match it.next()? {
            '%' => o.push('%'),
            'Y' => o.push_str(&t.year.to_string()),
            'C' => o.push_str(&format!("{:02}", t.year.div_euclid(100))),
            'y' => o.push_str(&format!("{:02}", t.year.rem_euclid(100))),
            'm' => o.push_str(&format!("{:02}", t.month)),
            'd' => o.push_str(&format!("{:02}", t.day)),
            'e' => o.push_str(&format!("{:2}", t.day)),
            'H' => o.push_str(&format!("{:02}", t.hour)),
            'I' => o.push_str(&format!("{h12:02}")),
            'M' => o.push_str(&format!("{:02}", t.min)),
            'S' => o.push_str(&format!("{:02}", t.sec)),
            'j' => o.push_str(&format!("{:03}", t.yday + 1)),
            'p' => o.push_str(if t.hour < 12 { "AM" } else { "PM" }),
            'a' => o.push_str(&WDAYS[t.wday as usize % 7][..3]),
            'A' => o.push_str(WDAYS[t.wday as usize % 7]),
            'b' | 'h' => o.push_str(&MONTHS[(t.month as usize + 11) % 12][..3]),
            'B' => o.push_str(MONTHS[(t.month as usize + 11) % 12]),
            'u' => o.push_str(&(if t.wday == 0 { 7 } else { t.wday }).to_string()),
            'w' => o.push_str(&t.wday.to_string()),
            's' => o.push_str(&t.unix.to_string()),
            'n' => o.push('\n'),
            't' => o.push('\t'),
            'F' => o.push_str(&format!("{}-{:02}-{:02}", t.year, t.month, t.day)),
            'T' => o.push_str(&format!("{:02}:{:02}:{:02}", t.hour, t.min, t.sec)),
            'R' => o.push_str(&format!("{:02}:{:02}", t.hour, t.min)),
            'D' => o.push_str(&format!("{:02}/{:02}/{:02}", t.month, t.day, t.year.rem_euclid(100))),
            'r' => o.push_str(&format!("{h12:02}:{:02}:{:02} {}", t.min, t.sec, if t.hour < 12 { "AM" } else { "PM" })),
            'c' => o.push_str(&format!(
                "{} {} {:2} {:02}:{:02}:{:02} {}",
                &WDAYS[t.wday as usize % 7][..3],
                &MONTHS[(t.month as usize + 11) % 12][..3],
                t.day,
                t.hour,
                t.min,
                t.sec,
                t.year
            )),
            'z' => {
                let a = t.utc_offset.unsigned_abs();
                o.push_str(&format!("{}{:02}{:02}", if t.utc_offset < 0 { '-' } else { '+' }, a / 3600, a / 60 % 60));
            }
            _ => return None,
        }
    }
    Some(o)
}

pub fn strftime_now(fmt: &str) -> Option<String> {
    strftime(fmt, &now())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calendar() {
        let t = broken_down(1_700_000_000, 0, 0);
        assert_eq!((t.year, t.month, t.day, t.hour, t.min, t.sec), (2023, 11, 14, 22, 13, 20));
        assert_eq!((t.wday, t.yday), (2, 317));
        assert_eq!(strftime("%Y%m%d-%H%M%S_%j %a %b %%", &t).as_deref(), Some("20231114-221320_318 Tue Nov %"));
        assert_eq!(strftime("%Q", &t), None);
        let t = broken_down(-1, 0, 0);
        assert_eq!((t.year, t.month, t.day, t.hour), (1969, 12, 31, 23));
        let t = broken_down(1_700_000_000, 0, 3 * 3600);
        assert_eq!(strftime("%F %T %z", &t).as_deref(), Some("2023-11-15 01:13:20 +0300"));
    }

    #[test]
    fn posix_rules() {
        assert_eq!(posix_tz_offset("<+03>-3", 1_700_000_000), Some(3 * 3600));
        assert_eq!(posix_tz_offset("UTC0", 0), Some(0));
        // Central Europe: winter in November 2023, summer in July 2023
        let cet = "CET-1CEST,M3.5.0,M10.5.0/3";
        assert_eq!(posix_tz_offset(cet, 1_700_000_000), Some(3600));
        assert_eq!(posix_tz_offset(cet, 1_689_000_000), Some(7200));
        // New York
        let est = "EST5EDT,M3.2.0,M11.1.0";
        assert_eq!(posix_tz_offset(est, 1_700_000_000), Some(-5 * 3600));
        assert_eq!(posix_tz_offset(est, 1_689_000_000), Some(-4 * 3600));
        // Southern hemisphere (Sydney): summer over the new year
        let aest = "AEST-10AEDT,M10.1.0,M4.1.0/3";
        assert_eq!(posix_tz_offset(aest, 1_700_000_000), Some(11 * 3600));
        assert_eq!(posix_tz_offset(aest, 1_689_000_000), Some(10 * 3600));
        assert_eq!(posix_tz_offset("garbage", 0), None);
    }

    #[test]
    fn tzif_is_robust() {
        assert_eq!(tzif_offset(b"", 0), None);
        assert_eq!(tzif_offset(b"TZif2\0\0\0", 0), None);
        let mut junk = b"TZif2".to_vec();
        junk.extend(std::iter::repeat(0xFF).take(200));
        assert_eq!(tzif_offset(&junk, 0), None);
    }
}
