//! ffmpeg-compatible colour specifications: X11 / CSS colour names, `#RRGGBB[AA]`,
//! `0xRRGGBB[AA]`, bare hex, each optionally followed by `@alpha` (`0xNN` or `0.0–1.0`).
use fffmpeg_core::{Error, Result};

/// The named colours understood by ffmpeg (the X11 / CSS set), as `0xRRGGBB`.
pub const NAMED_COLORS: &[(&str, u32)] = &[
    ("AliceBlue", 0xF0F8FF),
    ("AntiqueWhite", 0xFAEBD7),
    ("Aqua", 0x00FFFF),
    ("Aquamarine", 0x7FFFD4),
    ("Azure", 0xF0FFFF),
    ("Beige", 0xF5F5DC),
    ("Bisque", 0xFFE4C4),
    ("Black", 0x000000),
    ("BlanchedAlmond", 0xFFEBCD),
    ("Blue", 0x0000FF),
    ("BlueViolet", 0x8A2BE2),
    ("Brown", 0xA52A2A),
    ("BurlyWood", 0xDEB887),
    ("CadetBlue", 0x5F9EA0),
    ("Chartreuse", 0x7FFF00),
    ("Chocolate", 0xD2691E),
    ("Coral", 0xFF7F50),
    ("CornflowerBlue", 0x6495ED),
    ("Cornsilk", 0xFFF8DC),
    ("Crimson", 0xDC143C),
    ("Cyan", 0x00FFFF),
    ("DarkBlue", 0x00008B),
    ("DarkCyan", 0x008B8B),
    ("DarkGoldenRod", 0xB8860B),
    ("DarkGray", 0xA9A9A9),
    ("DarkGreen", 0x006400),
    ("DarkKhaki", 0xBDB76B),
    ("DarkMagenta", 0x8B008B),
    ("DarkOliveGreen", 0x556B2F),
    ("Darkorange", 0xFF8C00),
    ("DarkOrchid", 0x9932CC),
    ("DarkRed", 0x8B0000),
    ("DarkSalmon", 0xE9967A),
    ("DarkSeaGreen", 0x8FBC8F),
    ("DarkSlateBlue", 0x483D8B),
    ("DarkSlateGray", 0x2F4F4F),
    ("DarkTurquoise", 0x00CED1),
    ("DarkViolet", 0x9400D3),
    ("DeepPink", 0xFF1493),
    ("DeepSkyBlue", 0x00BFFF),
    ("DimGray", 0x696969),
    ("DodgerBlue", 0x1E90FF),
    ("FireBrick", 0xB22222),
    ("FloralWhite", 0xFFFAF0),
    ("ForestGreen", 0x228B22),
    ("Fuchsia", 0xFF00FF),
    ("Gainsboro", 0xDCDCDC),
    ("GhostWhite", 0xF8F8FF),
    ("Gold", 0xFFD700),
    ("GoldenRod", 0xDAA520),
    ("Gray", 0x808080),
    ("Green", 0x008000),
    ("GreenYellow", 0xADFF2F),
    ("HoneyDew", 0xF0FFF0),
    ("HotPink", 0xFF69B4),
    ("IndianRed", 0xCD5C5C),
    ("Indigo", 0x4B0082),
    ("Ivory", 0xFFFFF0),
    ("Khaki", 0xF0E68C),
    ("Lavender", 0xE6E6FA),
    ("LavenderBlush", 0xFFF0F5),
    ("LawnGreen", 0x7CFC00),
    ("LemonChiffon", 0xFFFACD),
    ("LightBlue", 0xADD8E6),
    ("LightCoral", 0xF08080),
    ("LightCyan", 0xE0FFFF),
    ("LightGoldenRodYellow", 0xFAFAD2),
    ("LightGreen", 0x90EE90),
    ("LightGrey", 0xD3D3D3),
    ("LightPink", 0xFFB6C1),
    ("LightSalmon", 0xFFA07A),
    ("LightSeaGreen", 0x20B2AA),
    ("LightSkyBlue", 0x87CEFA),
    ("LightSlateGray", 0x778899),
    ("LightSteelBlue", 0xB0C4DE),
    ("LightYellow", 0xFFFFE0),
    ("Lime", 0x00FF00),
    ("LimeGreen", 0x32CD32),
    ("Linen", 0xFAF0E6),
    ("Magenta", 0xFF00FF),
    ("Maroon", 0x800000),
    ("MediumAquaMarine", 0x66CDAA),
    ("MediumBlue", 0x0000CD),
    ("MediumOrchid", 0xBA55D3),
    ("MediumPurple", 0x9370D8),
    ("MediumSeaGreen", 0x3CB371),
    ("MediumSlateBlue", 0x7B68EE),
    ("MediumSpringGreen", 0x00FA9A),
    ("MediumTurquoise", 0x48D1CC),
    ("MediumVioletRed", 0xC71585),
    ("MidnightBlue", 0x191970),
    ("MintCream", 0xF5FFFA),
    ("MistyRose", 0xFFE4E1),
    ("Moccasin", 0xFFE4B5),
    ("NavajoWhite", 0xFFDEAD),
    ("Navy", 0x000080),
    ("OldLace", 0xFDF5E6),
    ("Olive", 0x808000),
    ("OliveDrab", 0x6B8E23),
    ("Orange", 0xFFA500),
    ("OrangeRed", 0xFF4500),
    ("Orchid", 0xDA70D6),
    ("PaleGoldenRod", 0xEEE8AA),
    ("PaleGreen", 0x98FB98),
    ("PaleTurquoise", 0xAFEEEE),
    ("PaleVioletRed", 0xD87093),
    ("PapayaWhip", 0xFFEFD5),
    ("PeachPuff", 0xFFDAB9),
    ("Peru", 0xCD853F),
    ("Pink", 0xFFC0CB),
    ("Plum", 0xDDA0DD),
    ("PowderBlue", 0xB0E0E6),
    ("Purple", 0x800080),
    ("Red", 0xFF0000),
    ("RosyBrown", 0xBC8F8F),
    ("RoyalBlue", 0x4169E1),
    ("SaddleBrown", 0x8B4513),
    ("Salmon", 0xFA8072),
    ("SandyBrown", 0xF4A460),
    ("SeaGreen", 0x2E8B57),
    ("SeaShell", 0xFFF5EE),
    ("Sienna", 0xA0522D),
    ("Silver", 0xC0C0C0),
    ("SkyBlue", 0x87CEEB),
    ("SlateBlue", 0x6A5ACD),
    ("SlateGray", 0x708090),
    ("Snow", 0xFFFAFA),
    ("SpringGreen", 0x00FF7F),
    ("SteelBlue", 0x4682B4),
    ("Tan", 0xD2B48C),
    ("Teal", 0x008080),
    ("Thistle", 0xD8BFD8),
    ("Tomato", 0xFF6347),
    ("Turquoise", 0x40E0D0),
    ("Violet", 0xEE82EE),
    ("Wheat", 0xF5DEB3),
    ("White", 0xFFFFFF),
    ("WhiteSmoke", 0xF5F5F5),
    ("Yellow", 0xFFFF00),
    ("YellowGreen", 0x9ACD32),
    // Common alternative spellings accepted for convenience.
    ("Grey", 0x808080),
    ("DarkGrey", 0xA9A9A9),
    ("DimGrey", 0x696969),
    ("LightGray", 0xD3D3D3),
    ("SlateGrey", 0x708090),
    ("DarkSlateGrey", 0x2F4F4F),
    ("LightSlateGrey", 0x778899),
    ("DarkOrange", 0xFF8C00),
    ("RebeccaPurple", 0x663399),
];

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
