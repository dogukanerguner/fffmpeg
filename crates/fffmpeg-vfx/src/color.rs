//! Colour string parser compatible with ffmpeg's `av_parse_color`:
//! `name`, `#RRGGBB[AA]`, `0xRRGGBB[AA]`, `RRGGBB[AA]`, each optionally followed by
//! `@alpha` (`0.5` or `0x80`), plus `random`.
use fffmpeg_core::{ColorInfo, ColorMatrix, Error, Result};

/// A non-premultiplied 8-bit RGBA colour.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Rgba {
    pub r: u8,
    pub g: u8,
    pub b: u8,
    pub a: u8,
}

impl Rgba {
    pub const BLACK: Rgba = Rgba { r: 0, g: 0, b: 0, a: 255 };
    pub const WHITE: Rgba = Rgba { r: 255, g: 255, b: 255, a: 255 };

    pub const fn new(r: u8, g: u8, b: u8, a: u8) -> Rgba {
        Rgba { r, g, b, a }
    }

    /// Parse an ffmpeg colour specification.
    pub fn parse(spec: &str) -> Result<Rgba> {
        parse_color(spec)
    }

    /// Convert to 8-bit Y, U, V with the given matrix and range (float maths, rounded —
    /// the same values ffmpeg's drawing utilities produce).
    pub fn to_yuv(self, matrix: ColorMatrix, full_range: bool) -> [u8; 3] {
        let (kr, kb) = matrix.coefficients();
        let kg = 1.0 - kr - kb;
        let (r, g, b) = (self.r as f64 / 255.0, self.g as f64 / 255.0, self.b as f64 / 255.0);
        let y = kr * r + kg * g + kb * b;
        let u = (b - y) / (2.0 * (1.0 - kb));
        let v = (r - y) / (2.0 * (1.0 - kr));
        let (ys, yo, cs) = if full_range { (255.0, 0.0, 255.0) } else { (219.0, 16.0, 224.0) };
        let q = |x: f64| x.round().clamp(0.0, 255.0) as u8;
        [q(y * ys + yo), q(u * cs + 128.0), q(v * cs + 128.0)]
    }

    /// [`Rgba::to_yuv`] using a frame's colour description (unspecified = BT.601 limited).
    pub fn to_yuv_for(self, color: &ColorInfo) -> [u8; 3] {
        self.to_yuv(color.matrix, color.is_full())
    }
}

fn hex_val(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    }
}

fn parse_hex(body: &str) -> Option<Rgba> {
    let b = body.as_bytes();
    if b.len() != 6 && b.len() != 8 {
        return None;
    }
    let mut v = [0u8; 4];
    v[3] = 255;
    for i in 0..b.len() / 2 {
        v[i] = hex_val(b[2 * i])? * 16 + hex_val(b[2 * i + 1])?;
    }
    Some(Rgba::new(v[0], v[1], v[2], v[3]))
}

/// Parse an ffmpeg colour specification (see the module docs).
pub fn parse_color(spec: &str) -> Result<Rgba> {
    let spec = spec.trim();
    let bad = || Error::arg(format!("cannot parse colour '{spec}'"));
    let (body, alpha) = match spec.split_once('@') {
        Some((b, a)) => (b.trim(), Some(a.trim())),
        None => (spec, None),
    };
    if body.is_empty() {
        return Err(bad());
    }
    let mut c = if body.eq_ignore_ascii_case("random") {
        // Deterministic per call site would be surprising; use the clock like ffmpeg uses its RNG.
        let t = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x1234_5678);
        let x = t.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 24;
        Rgba::new(x as u8, (x >> 8) as u8, (x >> 16) as u8, 255)
    } else if let Some(h) = body.strip_prefix('#') {
        parse_hex(h).ok_or_else(bad)?
    } else if let Some(h) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
        parse_hex(h).ok_or_else(bad)?
    } else if let Some(c) = named(body) {
        c
    } else {
        parse_hex(body).ok_or_else(bad)?
    };
    if let Some(a) = alpha {
        let a = if let Some(h) = a.strip_prefix("0x").or_else(|| a.strip_prefix("0X")) {
            u32::from_str_radix(h, 16).map_err(|_| bad())?.min(255) as f64
        } else {
            let f: f64 = a.parse().map_err(|_| bad())?;
            if !(0.0..=1.0).contains(&f) {
                return Err(bad());
            }
            // ffmpeg: alpha = 255 * value, truncated.
            (255.0 * f).floor()
        };
        c.a = a as u8;
    }
    Ok(c)
}

/// Look up one of the standard (X11 / CSS) colour names, case-insensitively.
pub fn named(name: &str) -> Option<Rgba> {
    let lower = name.to_ascii_lowercase();
    if lower == "none" {
        return Some(Rgba::new(0, 0, 0, 0));
    }
    NAMES
        .binary_search_by(|(n, _)| n.cmp(&lower.as_str()))
        .ok()
        .map(|i| NAMES[i].1)
        .map(|v| Rgba::new((v >> 16) as u8, (v >> 8) as u8, v as u8, 255))
}

/// Sorted by name (binary searched).
static NAMES: &[(&str, u32)] = &[
    ("aliceblue", 0xF0F8FF),
    ("antiquewhite", 0xFAEBD7),
    ("aqua", 0x00FFFF),
    ("aquamarine", 0x7FFFD4),
    ("azure", 0xF0FFFF),
    ("beige", 0xF5F5DC),
    ("bisque", 0xFFE4C4),
    ("black", 0x000000),
    ("blanchedalmond", 0xFFEBCD),
    ("blue", 0x0000FF),
    ("blueviolet", 0x8A2BE2),
    ("brown", 0xA52A2A),
    ("burlywood", 0xDEB887),
    ("cadetblue", 0x5F9EA0),
    ("chartreuse", 0x7FFF00),
    ("chocolate", 0xD2691E),
    ("coral", 0xFF7F50),
    ("cornflowerblue", 0x6495ED),
    ("cornsilk", 0xFFF8DC),
    ("crimson", 0xDC143C),
    ("cyan", 0x00FFFF),
    ("darkblue", 0x00008B),
    ("darkcyan", 0x008B8B),
    ("darkgoldenrod", 0xB8860B),
    ("darkgray", 0xA9A9A9),
    ("darkgreen", 0x006400),
    ("darkkhaki", 0xBDB76B),
    ("darkmagenta", 0x8B008B),
    ("darkolivegreen", 0x556B2F),
    ("darkorange", 0xFF8C00),
    ("darkorchid", 0x9932CC),
    ("darkred", 0x8B0000),
    ("darksalmon", 0xE9967A),
    ("darkseagreen", 0x8FBC8F),
    ("darkslateblue", 0x483D8B),
    ("darkslategray", 0x2F4F4F),
    ("darkturquoise", 0x00CED1),
    ("darkviolet", 0x9400D3),
    ("deeppink", 0xFF1493),
    ("deepskyblue", 0x00BFFF),
    ("dimgray", 0x696969),
    ("dodgerblue", 0x1E90FF),
    ("firebrick", 0xB22222),
    ("floralwhite", 0xFFFAF0),
    ("forestgreen", 0x228B22),
    ("fuchsia", 0xFF00FF),
    ("gainsboro", 0xDCDCDC),
    ("ghostwhite", 0xF8F8FF),
    ("gold", 0xFFD700),
    ("goldenrod", 0xDAA520),
    ("gray", 0x808080),
    ("green", 0x008000),
    ("greenyellow", 0xADFF2F),
    ("honeydew", 0xF0FFF0),
    ("hotpink", 0xFF69B4),
    ("indianred", 0xCD5C5C),
    ("indigo", 0x4B0082),
    ("ivory", 0xFFFFF0),
    ("khaki", 0xF0E68C),
    ("lavender", 0xE6E6FA),
    ("lavenderblush", 0xFFF0F5),
    ("lawngreen", 0x7CFC00),
    ("lemonchiffon", 0xFFFACD),
    ("lightblue", 0xADD8E6),
    ("lightcoral", 0xF08080),
    ("lightcyan", 0xE0FFFF),
    ("lightgoldenrodyellow", 0xFAFAD2),
    ("lightgreen", 0x90EE90),
    ("lightgrey", 0xD3D3D3),
    ("lightpink", 0xFFB6C1),
    ("lightsalmon", 0xFFA07A),
    ("lightseagreen", 0x20B2AA),
    ("lightskyblue", 0x87CEFA),
    ("lightslategray", 0x778899),
    ("lightsteelblue", 0xB0C4DE),
    ("lightyellow", 0xFFFFE0),
    ("lime", 0x00FF00),
    ("limegreen", 0x32CD32),
    ("linen", 0xFAF0E6),
    ("magenta", 0xFF00FF),
    ("maroon", 0x800000),
    ("mediumaquamarine", 0x66CDAA),
    ("mediumblue", 0x0000CD),
    ("mediumorchid", 0xBA55D3),
    ("mediumpurple", 0x9370D8),
    ("mediumseagreen", 0x3CB371),
    ("mediumslateblue", 0x7B68EE),
    ("mediumspringgreen", 0x00FA9A),
    ("mediumturquoise", 0x48D1CC),
    ("mediumvioletred", 0xC71585),
    ("midnightblue", 0x191970),
    ("mintcream", 0xF5FFFA),
    ("mistyrose", 0xFFE4E1),
    ("moccasin", 0xFFE4B5),
    ("navajowhite", 0xFFDEAD),
    ("navy", 0x000080),
    ("oldlace", 0xFDF5E6),
    ("olive", 0x808000),
    ("olivedrab", 0x6B8E23),
    ("orange", 0xFFA500),
    ("orangered", 0xFF4500),
    ("orchid", 0xDA70D6),
    ("palegoldenrod", 0xEEE8AA),
    ("palegreen", 0x98FB98),
    ("paleturquoise", 0xAFEEEE),
    ("palevioletred", 0xD87093),
    ("papayawhip", 0xFFEFD5),
    ("peachpuff", 0xFFDAB9),
    ("peru", 0xCD853F),
    ("pink", 0xFFC0CB),
    ("plum", 0xDDA0DD),
    ("powderblue", 0xB0E0E6),
    ("purple", 0x800080),
    ("red", 0xFF0000),
    ("rosybrown", 0xBC8F8F),
    ("royalblue", 0x4169E1),
    ("saddlebrown", 0x8B4513),
    ("salmon", 0xFA8072),
    ("sandybrown", 0xF4A460),
    ("seagreen", 0x2E8B57),
    ("seashell", 0xFFF5EE),
    ("sienna", 0xA0522D),
    ("silver", 0xC0C0C0),
    ("skyblue", 0x87CEEB),
    ("slateblue", 0x6A5ACD),
    ("slategray", 0x708090),
    ("snow", 0xFFFAFA),
    ("springgreen", 0x00FF7F),
    ("steelblue", 0x4682B4),
    ("tan", 0xD2B48C),
    ("teal", 0x008080),
    ("thistle", 0xD8BFD8),
    ("tomato", 0xFF6347),
    ("turquoise", 0x40E0D0),
    ("violet", 0xEE82EE),
    ("wheat", 0xF5DEB3),
    ("white", 0xFFFFFF),
    ("whitesmoke", 0xF5F5F5),
    ("yellow", 0xFFFF00),
    ("yellowgreen", 0x9ACD32),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_sorted() {
        for w in NAMES.windows(2) {
            assert!(w[0].0 < w[1].0, "{} !< {}", w[0].0, w[1].0);
        }
    }

    #[test]
    fn parses() {
        assert_eq!(parse_color("red").unwrap(), Rgba::new(255, 0, 0, 255));
        assert_eq!(parse_color("Red@0.5").unwrap(), Rgba::new(255, 0, 0, 127));
        assert_eq!(parse_color("#10203040").unwrap(), Rgba::new(0x10, 0x20, 0x30, 0x40));
        assert_eq!(parse_color("0x102030").unwrap(), Rgba::new(0x10, 0x20, 0x30, 255));
        assert_eq!(parse_color("102030@0x80").unwrap(), Rgba::new(0x10, 0x20, 0x30, 0x80));
        assert_eq!(parse_color("black@1").unwrap(), Rgba::BLACK);
        assert!(parse_color("nosuchcolour").is_err());
        assert!(parse_color("#12345").is_err());
        assert!(parse_color("red@2").is_err());
        assert!(parse_color("random").is_ok());
    }

    #[test]
    fn yuv() {
        assert_eq!(Rgba::BLACK.to_yuv(ColorMatrix::Bt601, false), [16, 128, 128]);
        assert_eq!(Rgba::WHITE.to_yuv(ColorMatrix::Bt601, false), [235, 128, 128]);
        assert_eq!(Rgba::new(255, 0, 0, 255).to_yuv(ColorMatrix::Bt601, false), [81, 90, 240]);
        assert_eq!(Rgba::WHITE.to_yuv(ColorMatrix::Bt709, true), [255, 128, 128]);
    }
}
