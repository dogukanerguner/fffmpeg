//! ffmpeg-compatible colour specifications: X11 / CSS colour names, `#RRGGBB[AA]`,
//! `0xRRGGBB[AA]`, bare hex, each optionally followed by `@alpha` (`0xNN` or `0.0–1.0`).
use fffmpeg_core::{Error, Result};

use fffmpeg_core::colors::NAMED_COLORS;

fn random_u32() -> u32 {
    use std::time::{SystemTime, UNIX_EPOCH};
    let t = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0x1234_5678);
    let mut x = t ^ 0x9E37_79B9_7F4A_7C15;
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    (x >> 16) as u32
}

/// Parse a colour specification into `[R, G, B, A]`.
///
/// Accepted forms (as in ffmpeg): a colour name (case-insensitive), `random`,
/// `#RRGGBB`, `#RRGGBBAA`, `0xRRGGBB`, `0xRRGGBBAA`, `RRGGBB[AA]`, each optionally
/// followed by `@alpha` where alpha is `0xNN` or a number in `0.0..=1.0`.
pub fn parse_color(spec: &str) -> Result<[u8; 4]> {
    let bad = || Error::arg(format!("cannot parse color '{spec}'"));
    let s = spec.trim();
    if s.is_empty() {
        return Err(bad());
    }
    let (body, alpha) = match s.split_once('@') {
        Some((b, a)) => (b.trim(), Some(a.trim())),
        None => (s, None),
    };
    let mut rgba;
    let hex = body.strip_prefix('#').or_else(|| body.strip_prefix("0x")).or_else(|| body.strip_prefix("0X"));
    let parse_hex = |h: &str| -> Option<[u8; 4]> {
        if !(h.len() == 6 || h.len() == 8) || !h.bytes().all(|c| c.is_ascii_hexdigit()) {
            return None;
        }
        let v = u32::from_str_radix(h, 16).ok()?;
        Some(if h.len() == 6 {
            [(v >> 16) as u8, (v >> 8) as u8, v as u8, 255]
        } else {
            [(v >> 24) as u8, (v >> 16) as u8, (v >> 8) as u8, v as u8]
        })
    };
    if body.eq_ignore_ascii_case("random") || body.eq_ignore_ascii_case("bikeshed") {
        let v = random_u32();
        rgba = [(v >> 16) as u8, (v >> 8) as u8, v as u8, 255];
    } else if let Some(h) = hex {
        rgba = parse_hex(h).ok_or_else(bad)?;
    } else if let Some(&(_, v)) = NAMED_COLORS.iter().find(|e| e.0.eq_ignore_ascii_case(body)) {
        rgba = [(v >> 16) as u8, (v >> 8) as u8, v as u8, 255];
    } else if let Some(c) = parse_hex(body) {
        rgba = c;
    } else {
        return Err(bad());
    }
    if let Some(a) = alpha {
        let v = if let Some(h) = a.strip_prefix("0x").or_else(|| a.strip_prefix("0X")) {
            let v = u32::from_str_radix(h, 16).map_err(|_| bad())?;
            if v > 255 {
                return Err(bad());
            }
            v as u8
        } else {
            let f: f64 = a.parse().map_err(|_| bad())?;
            if !(0.0..=1.0).contains(&f) {
                return Err(bad());
            }
            // truncated, as in ffmpeg: `@0.5` is 127
            (f * 255.0) as u8
        };
        rgba[3] = v;
    }
    Ok(rgba)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn names_and_hex() {
        assert_eq!(parse_color("red").unwrap(), [255, 0, 0, 255]);
        assert_eq!(parse_color("RED").unwrap(), [255, 0, 0, 255]);
        assert_eq!(parse_color("DarkOliveGreen").unwrap(), [0x55, 0x6B, 0x2F, 255]);
        assert_eq!(parse_color("#102030").unwrap(), [0x10, 0x20, 0x30, 255]);
        assert_eq!(parse_color("#10203040").unwrap(), [0x10, 0x20, 0x30, 0x40]);
        assert_eq!(parse_color("0xFF8000").unwrap(), [255, 128, 0, 255]);
        assert_eq!(parse_color("ff8000").unwrap(), [255, 128, 0, 255]);
        assert_eq!(parse_color("black@0.5").unwrap(), [0, 0, 0, 128]);
        assert_eq!(parse_color("white@0x40").unwrap(), [255, 255, 255, 0x40]);
        assert_eq!(parse_color("0x11223344@1").unwrap(), [0x11, 0x22, 0x33, 255]);
        assert!(parse_color("notacolor").is_err());
        assert!(parse_color("#12345").is_err());
        assert!(parse_color("red@2").is_err());
        assert!(parse_color("").is_err());
        assert!(parse_color("random").is_ok());
        assert!(NAMED_COLORS.len() >= 140);
    }
}
