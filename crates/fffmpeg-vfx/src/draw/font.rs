//! Fonts for `drawtext`: the built-in stroke font (see `font_data.rs`) rasterised with
//! antialiasing at any size, and TrueType/OpenType files through `fontdue`.
//! Rasterised glyphs (and their dilated "border" versions) are cached.
use super::font_data as fd;
use fffmpeg_core::{Error, Result};
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

/// A rasterised glyph: 8-bit coverage, positioned relative to the pen on the baseline.
#[derive(Debug, Default, PartialEq)]
pub struct Glyph {
    pub w: usize,
    pub h: usize,
    /// Offset of the bitmap's left edge from the pen position.
    pub left: i32,
    /// Offset of the bitmap's top edge above the baseline (row 0 is at `baseline - top`).
    pub top: i32,
    /// Pen advance in pixels.
    pub advance: f32,
    pub cov: Vec<u8>,
}

impl Glyph {
    /// Rows below the baseline.
    pub fn descent(&self) -> i32 {
        self.h as i32 - self.top
    }
    pub fn is_blank(&self) -> bool {
        self.cov.iter().all(|c| *c == 0)
    }
}

/// Vertical metrics of a font at some size, in pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LineMetrics {
    pub ascent: f32,
    /// Positive, below the baseline.
    pub descent: f32,
    /// Baseline to baseline distance.
    pub line_height: f32,
}

// ---------------------------------------------------------------------------------------
// Built-in stroke font
// ---------------------------------------------------------------------------------------

/// A glyph of the built-in font in design units: line segments `[x0, y0, x1, y1]`.
#[derive(Clone, Debug, Default)]
pub struct StrokeGlyph {
    pub width: f32,
    pub segs: Vec<[f32; 4]>,
}

fn parse_strokes(spec: &str, dx: f32, dy: f32, out: &mut Vec<[f32; 4]>) {
    for stroke in spec.split('|') {
        let mut pts: Vec<(f32, f32)> = Vec::new();
        for item in stroke.split_whitespace() {
            if let Some(arc) = item.strip_prefix('@') {
                let v: Vec<f32> = arc.split(',').filter_map(|s| s.parse().ok()).collect();
                if v.len() != 6 {
                    continue;
                }
                let (cx, cy, rx, ry, a0, a1) = (v[0], v[1], v[2], v[3], v[4], v[5]);
                let steps = ((a1 - a0).abs() / 9.0).ceil().max(1.0) as usize;
                for i in 0..=steps {
                    let a = (a0 + (a1 - a0) * i as f32 / steps as f32).to_radians();
                    pts.push((cx + rx * a.cos() + dx, cy + ry * a.sin() + dy));
                }
            } else if let Some((x, y)) = item.split_once(',') {
                if let (Ok(x), Ok(y)) = (x.parse::<f32>(), y.parse::<f32>()) {
                    pts.push((x + dx, y + dy));
                }
            }
        }
        if pts.len() == 1 {
            out.push([pts[0].0, pts[0].1, pts[0].0, pts[0].1]);
        }
        for w in pts.windows(2) {
            out.push([w[0].0, w[0].1, w[1].0, w[1].1]);
        }
    }
}

fn build_table() -> HashMap<char, StrokeGlyph> {
    let mut t: HashMap<char, StrokeGlyph> = HashMap::new();
    for &(ch, width, spec) in fd::GLYPHS {
        let mut g = StrokeGlyph { width, segs: Vec::new() };
        parse_strokes(spec, 0.0, 0.0, &mut g.segs);
        t.insert(ch, g);
    }
    for &(ch, base, accent) in fd::COMPOSED {
        let Some(mut g) = t.get(&base).cloned() else { continue };
        let Some(&(_, spec)) = fd::ACCENTS.iter().find(|a| a.0 == accent) else { continue };
        // Narrow bases (ı, I) get room for the accent.
        if g.width < 2.0 {
            let shift = (2.0 - g.width) / 2.0;
            for s in &mut g.segs {
                s[0] += shift;
                s[2] += shift;
            }
            g.width = 2.0;
        }
        let top = if accent == ',' {
            0.0
        } else if base.is_uppercase() {
            7.0
        } else {
            5.0
        };
        parse_strokes(spec, g.width / 2.0, top, &mut g.segs);
        t.insert(ch, g);
    }
    // Slashed o.
    for (ch, base) in [('ø', 'o'), ('Ø', 'O')] {
        if let Some(mut g) = t.get(&base).cloned() {
            let top = if base == 'O' { 7.0 } else { 5.0 };
            g.segs.push([-0.2, -0.5, g.width + 0.2, top + 0.5]);
            t.insert(ch, g);
        }
    }
    // Inverted punctuation: rotate by 180° inside the x-height / descender band.
    for (ch, base) in [('¡', '!'), ('¿', '?')] {
        if let Some(mut g) = t.get(&base).cloned() {
            let w = g.width;
            for s in &mut g.segs {
                *s = [w - s[0], 5.0 - s[1], w - s[2], 5.0 - s[3]];
            }
            t.insert(ch, g);
        }
    }
    for &(ch, target) in fd::ALIASES {
        if let Some(g) = t.get(&target).cloned() {
            t.insert(ch, g);
        }
    }
    t
}

fn table() -> &'static HashMap<char, StrokeGlyph> {
    static T: OnceLock<HashMap<char, StrokeGlyph>> = OnceLock::new();
    T.get_or_init(build_table)
}

/// Does the built-in font have its own drawing for `ch`?
pub fn builtin_has(ch: char) -> bool {
    ch == ' ' || ch == '\u{a0}' || table().contains_key(&ch)
}

/// Every character the built-in font can draw (excluding the blank ones).
pub fn builtin_chars() -> Vec<char> {
    let mut v: Vec<char> = table().keys().copied().collect();
    v.sort_unstable();
    v
}

/// Rasterise a glyph of the built-in font at `size` pixels per em.
fn raster_builtin(ch: char, size: f32) -> Glyph {
    let scale = size / fd::UNITS_PER_EM;
    if ch == ' ' || ch == '\u{a0}' {
        return Glyph { advance: fd::SPACE_ADVANCE * scale, ..Glyph::default() };
    }
    let t = table();
    let g = t.get(&ch).or_else(|| t.get(&'\u{FFFD}')).expect("missing glyph box");
    // Hairline glyphs (I, l, i, punctuation) get a little extra room.
    let bearing = if g.width < 0.7 { fd::SIDE_BEARING + 0.3 } else { fd::SIDE_BEARING };
    let advance = (g.width + 2.0 * bearing) * scale;
    // Pen half-width. Thin pens are grid-fitted ("hinted"): the width becomes a whole
    // number of pixels and straight stems / bars are moved onto the pixel grid, which
    // keeps small text crisp instead of smearing every stem over two columns. Curves and
    // diagonals cannot be fitted; they get a slightly heavier pen to match optically.
    let mut hw = fd::STROKE * scale * 0.5;
    let hinted = hw < 1.75;
    if hinted {
        hw = (hw * 2.0).round().max(1.0) * 0.5;
    }
    let snap = |c: f32| (c - hw + 0.5).floor() + hw;
    // Segments in pixels (y up), shifted by the side bearing: [x0, y0, x1, y1, half-width].
    let segs: Vec<[f32; 5]> = g
        .segs
        .iter()
        .map(|s| {
            let mut p = [(s[0] + bearing) * scale, s[1] * scale, (s[2] + bearing) * scale, s[3] * scale, hw];
            if hinted {
                let (dx, dy) = ((s[2] - s[0]).abs(), (s[3] - s[1]).abs());
                let mut fitted = false;
                if dx < 1e-3 {
                    // Vertical stem (or a dot).
                    p[0] = snap(p[0]);
                    p[2] = p[0];
                    fitted = true;
                }
                if dy < 0.2 && (dx > 0.5 || dx < 1e-3) {
                    // Horizontal bar (or a dot).
                    let d = p[3] - p[1];
                    p[1] = snap(p[1]);
                    p[3] = p[1] + d;
                    fitted = true;
                }
                if !fitted {
                    p[4] = hw + 0.13;
                }
            }
            p
        })
        .collect();
    let (mut x0, mut x1, mut y0, mut y1) = (f32::MAX, f32::MIN, f32::MAX, f32::MIN);
    for s in &segs {
        x0 = x0.min(s[0]).min(s[2]);
        x1 = x1.max(s[0]).max(s[2]);
        y0 = y0.min(s[1]).min(s[3]);
        y1 = y1.max(s[1]).max(s[3]);
    }
    if segs.is_empty() {
        return Glyph { advance, ..Glyph::default() };
    }
    let pad = hw + 0.13 + 0.5;
    let left = (x0 - pad).floor() as i32;
    let right = (x1 + pad).ceil() as i32;
    let top = (y1 + pad).ceil() as i32;
    let bottom = (y0 - pad).floor() as i32;
    let w = (right - left).max(1) as usize;
    let h = (top - bottom).max(1) as usize;
    let mut cov = vec![0u8; w * h];
    for s in &segs {
        let (ax, ay, bx, by, hw) = (s[0], s[1], s[2], s[3], s[4]);
        let (vx, vy) = (bx - ax, by - ay);
        let len2 = vx * vx + vy * vy;
        // Pixels that the segment can reach.
        let px0 = ((ax.min(bx) - pad).floor() as i32 - left).max(0) as usize;
        let px1 = (((ax.max(bx) + pad).ceil() as i32 - left).max(0) as usize).min(w);
        let py0 = ((top - (ay.max(by) + pad).ceil() as i32).max(0)) as usize;
        let py1 = (((top - (ay.min(by) - pad).floor() as i32).max(0)) as usize).min(h);
        for j in py0..py1 {
            let py = top as f32 - j as f32 - 0.5;
            let row = &mut cov[j * w..(j + 1) * w];
            for (i, c) in row.iter_mut().enumerate().take(px1).skip(px0) {
                let px = left as f32 + i as f32 + 0.5;
                let (wx, wy) = (px - ax, py - ay);
                let t = if len2 > 0.0 { ((wx * vx + wy * vy) / len2).clamp(0.0, 1.0) } else { 0.0 };
                let (ex, ey) = (wx - t * vx, wy - t * vy);
                let d = (ex * ex + ey * ey).sqrt();
                let a = (hw - d + 0.5).clamp(0.0, 1.0);
                let v = (a * 255.0 + 0.5) as u8;
                if v > *c {
                    *c = v;
                }
            }
        }
    }
    Glyph { w, h, left, top, advance, cov }
}

/// Grow a glyph's coverage by `radius` pixels (round pen) — the text border.
pub fn dilate(g: &Glyph, radius: u32) -> Glyph {
    let r = radius as i32;
    if r == 0 || g.w == 0 || g.h == 0 {
        return Glyph { w: g.w, h: g.h, left: g.left, top: g.top, advance: g.advance, cov: g.cov.clone() };
    }
    let (w, h) = (g.w + 2 * r as usize, g.h + 2 * r as usize);
    // Horizontal reach of the disc on every row offset.
    let reach: Vec<i32> = (-r..=r).map(|dy| (((r * r - dy * dy) as f32).sqrt() + 0.3).floor() as i32).collect();
    let mut cov = vec![0u8; w * h];
    for sy in 0..g.h {
        let srow = &g.cov[sy * g.w..(sy + 1) * g.w];
        for (sx, &c) in srow.iter().enumerate() {
            if c == 0 {
                continue;
            }
            for (k, &rx) in reach.iter().enumerate() {
                let y = sy + k; // sy + r + dy with dy = k - r
                let x0 = (sx as i32 + r - rx) as usize;
                let x1 = (sx as i32 + r + rx) as usize;
                for v in &mut cov[y * w + x0..=y * w + x1] {
                    if c > *v {
                        *v = c;
                    }
                }
            }
        }
    }
    Glyph { w, h, left: g.left - r, top: g.top + r, advance: g.advance, cov }
}

// ---------------------------------------------------------------------------------------
// Font front end
// ---------------------------------------------------------------------------------------

enum Face {
    Builtin,
    Ttf(Box<fontdue::Font>),
}

/// A font plus its glyph cache.
pub struct Font {
    face: Face,
    cache: HashMap<(char, u32, u32), Arc<Glyph>>,
}

/// Largest size (pixels per em) that will be rasterised.
pub const MAX_SIZE: f32 = 2048.0;
/// Largest border radius.
pub const MAX_BORDER: u32 = 96;

/// Clamp a requested size to what can be rasterised (NaN → 16).
pub fn sane_size(size: f32) -> f32 {
    if size.is_nan() {
        16.0
    } else {
        size.clamp(1.0, MAX_SIZE)
    }
}

fn size_key(size: f32) -> u32 {
    (sane_size(size) * 16.0).round() as u32
}

impl Font {
    /// The built-in stroke font.
    pub fn builtin() -> Font {
        Font { face: Face::Builtin, cache: HashMap::new() }
    }

    /// Load a TrueType / OpenType font (or the first face of a collection).
    pub fn from_file(path: &str) -> Result<Font> {
        let data = std::fs::read(path).map_err(|e| Error::arg(format!("cannot read font file '{path}': {e}")))?;
        Font::from_bytes(&data).map_err(|e| Error::arg(format!("cannot load font file '{path}': {e}")))
    }

    pub fn from_bytes(data: &[u8]) -> std::result::Result<Font, String> {
        // fontdue indexes into the data while parsing; refuse obviously broken input first.
        if data.len() < 12 {
            return Err("file too small to be a font".into());
        }
        let settings = fontdue::FontSettings { collection_index: 0, scale: 40.0, ..fontdue::FontSettings::default() };
        let parsed = std::panic::catch_unwind(|| fontdue::Font::from_bytes(data, settings));
        match parsed {
            Ok(Ok(f)) => Ok(Font { face: Face::Ttf(Box::new(f)), cache: HashMap::new() }),
            Ok(Err(e)) => Err(e.to_string()),
            Err(_) => Err("malformed font data".into()),
        }
    }

    pub fn is_builtin(&self) -> bool {
        matches!(self.face, Face::Builtin)
    }

    pub fn metrics(&self, size: f32) -> LineMetrics {
        let size = sane_size(size);
        match &self.face {
            Face::Builtin => {
                let s = size / fd::UNITS_PER_EM;
                LineMetrics { ascent: fd::ASCENT * s, descent: fd::DESCENT * s, line_height: fd::LINE_HEIGHT * s }
            }
            Face::Ttf(f) => match f.horizontal_line_metrics(size) {
                Some(m) => LineMetrics { ascent: m.ascent, descent: -m.descent, line_height: m.new_line_size },
                None => LineMetrics { ascent: size * 0.8, descent: size * 0.2, line_height: size * 1.2 },
            },
        }
    }

    /// Kerning adjustment between two characters, in pixels.
    pub fn kern(&self, a: char, b: char, size: f32) -> f32 {
        match &self.face {
            Face::Builtin => 0.0,
            Face::Ttf(f) => f.horizontal_kern(a, b, sane_size(size)).unwrap_or(0.0),
        }
    }

    /// The rasterised glyph for `ch` at `size`, grown by `border` pixels.
    pub fn glyph(&mut self, ch: char, size: f32, border: u32) -> Arc<Glyph> {
        let size = sane_size(size);
        let border = border.min(MAX_BORDER);
        let key = (ch, size_key(size), border);
        if let Some(g) = self.cache.get(&key) {
            return g.clone();
        }
        // Keep the cache bounded when the size is animated.
        if self.cache.len() > 4096 {
            self.cache.clear();
        }
        let g = if border > 0 {
            let base = self.glyph(ch, size, 0);
            dilate(&base, border)
        } else {
            match &self.face {
                Face::Builtin => raster_builtin(ch, size),
                Face::Ttf(f) => {
                    let (m, cov) = f.rasterize(ch, size);
                    Glyph {
                        w: m.width,
                        h: m.height,
                        left: m.xmin,
                        top: m.ymin + m.height as i32,
                        advance: m.advance_width,
                        cov,
                    }
                }
            }
        };
        let g = Arc::new(g);
        self.cache.insert(key, g.clone());
        g
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_glyph_parses_and_renders() {
        let t = table();
        // Printable ASCII is complete.
        for c in 0x21u8..=0x7e {
            assert!(t.contains_key(&(c as char)), "missing ASCII glyph {:?}", c as char);
        }
        for ch in "ğüşıöçĞÜŞİÖÇéèáàâêîôûñäßÄÖÜøØåÅ¡¿€°±×÷«»–—…•".chars()
        {
            assert!(t.contains_key(&ch), "missing glyph {ch:?}");
        }
        let mut f = Font::builtin();
        for ch in builtin_chars() {
            for size in [8.0, 16.0, 48.0] {
                let g = f.glyph(ch, size, 0);
                assert!(g.w > 0 && g.h > 0 && g.cov.len() == g.w * g.h, "{ch:?}");
                assert!(!g.is_blank(), "glyph {ch:?} is blank at {size}");
                let solid = if size < 12.0 { 100 } else { 200 };
                assert!(g.cov.iter().any(|c| *c > solid), "glyph {ch:?} has no solid pixel at {size}");
                assert!(g.advance > 0.0);
                // Stays inside the line box (accents on capitals may touch the ascent).
                let m = f.metrics(size);
                assert!(g.top as f32 <= m.ascent + 2.0, "{ch:?} too tall: {} > {}", g.top, m.ascent);
                assert!(g.descent() as f32 <= m.descent + 2.0, "{ch:?} too deep");
            }
        }
        assert!(f.glyph(' ', 16.0, 0).is_blank());
        assert!(f.glyph(' ', 16.0, 0).advance > 3.0);
    }

    fn signature(f: &mut Font, ch: char) -> (usize, usize, i32, i32, Vec<u8>) {
        let g = f.glyph(ch, 32.0, 0);
        (g.w, g.h, g.left, g.top, g.cov.clone())
    }

    #[test]
    fn glyphs_are_distinct() {
        let mut f = Font::builtin();
        let chars = builtin_chars();
        let alias: Vec<char> = fd::ALIASES.iter().map(|a| a.0).collect();
        let sigs: Vec<_> = chars.iter().map(|c| signature(&mut f, *c)).collect();
        for i in 0..chars.len() {
            for j in i + 1..chars.len() {
                if alias.contains(&chars[i]) || alias.contains(&chars[j]) {
                    continue;
                }
                assert!(sigs[i] != sigs[j], "glyphs {:?} and {:?} are identical", chars[i], chars[j]);
            }
        }
        // The pairs that matter for Turkish.
        for (a, b) in [('ı', 'i'), ('İ', 'I'), ('ğ', 'g'), ('ş', 's'), ('ç', 'c'), ('ö', 'o'), ('ü', 'u'), ('Ğ', 'G')]
        {
            assert!(signature(&mut f, a) != signature(&mut f, b), "{a} vs {b}");
        }
        // Dotted glyphs are taller than their dotless counterparts.
        assert!(f.glyph('i', 32.0, 0).top > f.glyph('ı', 32.0, 0).top);
        assert!(f.glyph('İ', 32.0, 0).top > f.glyph('I', 32.0, 0).top);
        // The cedilla hangs below the baseline.
        assert!(f.glyph('ş', 32.0, 0).descent() > f.glyph('s', 32.0, 0).descent());
        // Unknown characters draw the box glyph.
        assert_eq!(signature(&mut f, '\u{4e2d}'), signature(&mut f, '\u{FFFD}'));
    }

    #[test]
    fn metrics_scale_and_digits_are_tabular() {
        let mut f = Font::builtin();
        let m16 = f.metrics(16.0);
        let m32 = f.metrics(32.0);
        assert!((m32.ascent - 2.0 * m16.ascent).abs() < 1e-4);
        assert!(m16.line_height >= m16.ascent + m16.descent);
        let adv: Vec<f32> = ('0'..='9').map(|c| f.glyph(c, 24.0, 0).advance).collect();
        assert!(adv.iter().all(|a| *a == adv[0]));
        // Capital height ~ 0.7 em.
        let h = f.glyph('H', 100.0, 0);
        assert!((66..=78).contains(&h.top), "cap height {}", h.top);
        assert!(h.descent() <= 6);
        // Extreme sizes do not panic.
        let _ = f.glyph('A', 0.0, 0);
        let _ = f.glyph('A', 1e9, 0);
        let _ = f.glyph('A', f32::NAN, 0);
    }

    #[test]
    fn dilation_grows_the_glyph() {
        let mut f = Font::builtin();
        let g = f.glyph('o', 24.0, 0);
        let b = f.glyph('o', 24.0, 3);
        assert_eq!((b.w, b.h), (g.w + 6, g.h + 6));
        assert_eq!((b.left, b.top), (g.left - 3, g.top + 3));
        let sum = |g: &Glyph| g.cov.iter().map(|c| *c as u64).sum::<u64>();
        assert!(sum(&b) > sum(&g));
        // Every covered pixel stays covered.
        for y in 0..g.h {
            for x in 0..g.w {
                assert!(b.cov[(y + 3) * b.w + x + 3] >= g.cov[y * g.w + x]);
            }
        }
        // Cached.
        assert!(Arc::ptr_eq(&b, &f.glyph('o', 24.0, 3)));
    }

    #[test]
    fn bad_font_files_are_errors() {
        assert!(Font::from_file("/nonexistent/font.ttf").is_err());
        assert!(Font::from_bytes(b"").is_err());
        assert!(Font::from_bytes(b"this is not a font file at all, sorry").is_err());
        assert!(Font::from_bytes(&[0u8; 4096]).is_err());
    }
}
