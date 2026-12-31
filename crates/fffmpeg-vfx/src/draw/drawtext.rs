//! `drawtext`: render text (with ffmpeg's `%{...}` expansions) onto video.
//!
//! Glyphs come from the built-in stroke font or, with `fontfile`, from a TrueType /
//! OpenType file. They are blended natively onto YUV / RGB frames; only the pixels under
//! the text are touched. Drawing order: box → shadow → border → text.
use super::blend::{self, Paint};
use super::font::{Font, Glyph, MAX_BORDER};
use super::text_expand::{self, ExpandCtx, Timecode};
use crate::color::Rgba;
use crate::common::{self, VideoFilter};
use fffmpeg_core::expr::Expr;
use fffmpeg_core::{Error, Filter, LinkInfo, Options, PictureType, PixelFormat, Registry, Result, VideoFrame};
use std::sync::Arc;

const VARS: &[&str] = &[
    "dar",
    "hsub",
    "vsub",
    "line_h",
    "lh",
    "main_h",
    "h",
    "H",
    "main_w",
    "w",
    "W",
    "max_glyph_a",
    "ascent",
    "max_glyph_d",
    "descent",
    "max_glyph_h",
    "max_glyph_w",
    "font_a",
    "font_d",
    "top_a",
    "bottom_d",
    "n",
    "frame_num",
    "sar",
    "t",
    "text_h",
    "th",
    "text_w",
    "tw",
    "x",
    "y",
    "pict_type",
    "pkt_pos",
    "pkt_size",
    "duration",
];

fn set(vals: &mut [f64], names: &[&str], v: f64) {
    for (i, n) in VARS.iter().enumerate() {
        if names.contains(n) {
            vals[i] = v;
        }
    }
}

struct Placed {
    glyph: Arc<Glyph>,
    border: Option<Arc<Glyph>>,
    /// Pen position relative to the text block's left edge.
    pen_x: i32,
    /// Baseline relative to the text block's top edge.
    base_y: i32,
}

#[derive(Default)]
struct Layout {
    glyphs: Vec<Placed>,
    tw: i32,
    th: i32,
    max_a: i32,
    max_d: i32,
    max_w: i32,
    top_a: i32,
    bottom_d: i32,
    font_a: f32,
    font_d: f32,
    line_h: i32,
    /// Baseline of the first line below the block's top edge.
    first_base: i32,
}

#[derive(Clone, Copy, PartialEq)]
enum YAlign {
    Text,
    Baseline,
    Font,
}

struct TextStyle {
    border: u32,
    line_spacing: i64,
    tabsize: i64,
    /// 0 left, 1 centre, 2 right.
    halign: u8,
    y_align: YAlign,
}

fn layout(font: &mut Font, text: &str, size: f32, st: &TextStyle) -> Layout {
    let m = font.metrics(size);
    let line_h = m.line_height.round().max(1.0) as i32;
    let step = (line_h as i64 + st.line_spacing).clamp(-100_000, 100_000) as i32;
    let space = font.glyph(' ', size, 0).advance.max(1.0);
    let tab = space * st.tabsize.clamp(1, 1000) as f32;
    let mut lo = Layout { font_a: m.ascent, font_d: m.descent, line_h, ..Layout::default() };
    // (first glyph index, width, ascent, descent) per line.
    let mut lines: Vec<(usize, i32, i32, i32)> = Vec::new();
    for (li, line) in text.split('\n').enumerate() {
        let start = lo.glyphs.len();
        let mut pen = 0.0f32;
        let (mut asc, mut desc) = (0i32, 0i32);
        let mut prev: Option<char> = None;
        for ch in line.chars() {
            if ch == '\t' {
                pen = ((pen / tab).floor() + 1.0) * tab;
                prev = None;
                continue;
            }
            if ch.is_control() {
                continue;
            }
            if let Some(p) = prev {
                pen += font.kern(p, ch, size);
            }
            let g = font.glyph(ch, size, 0);
            if g.w > 0 && g.h > 0 {
                asc = asc.max(g.top);
                desc = desc.max(g.descent());
                lo.max_w = lo.max_w.max(g.w as i32);
                let border = if st.border > 0 { Some(font.glyph(ch, size, st.border)) } else { None };
                lo.glyphs.push(Placed {
                    glyph: g.clone(),
                    border,
                    pen_x: pen.round() as i32,
                    base_y: (li as i64 * step as i64).clamp(-1_000_000, 1_000_000) as i32,
                });
            }
            pen += g.advance;
            prev = Some(ch);
            if pen > 1.0e6 {
                break;
            }
        }
        lines.push((start, pen.ceil() as i32, asc, desc));
    }
    lo.tw = lines.iter().map(|l| l.1).max().unwrap_or(0);
    lo.max_a = lines.iter().map(|l| l.2).max().unwrap_or(0);
    lo.max_d = lines.iter().map(|l| l.3).max().unwrap_or(0);
    lo.top_a = lines.first().map_or(0, |l| l.2);
    lo.bottom_d = lines.last().map_or(0, |l| l.3);
    let nl = lines.len() as i32;
    lo.first_base = match st.y_align {
        YAlign::Text => lo.top_a,
        YAlign::Baseline => 0,
        YAlign::Font => m.ascent.round() as i32,
    };
    lo.th = if lo.glyphs.is_empty() { 0 } else { (lo.top_a + (nl - 1).saturating_mul(step) + lo.bottom_d).max(0) };
    // Horizontal alignment of the lines inside the block.
    if st.halign != 0 {
        for (i, l) in lines.iter().enumerate() {
            let end = lines.get(i + 1).map_or(lo.glyphs.len(), |n| n.0);
            let free = lo.tw - l.1;
            let off = if st.halign == 1 { free / 2 } else { free };
            for g in &mut lo.glyphs[l.0..end] {
                g.pen_x += off;
            }
        }
    }
    for g in &mut lo.glyphs {
        g.base_y += lo.first_base;
    }
    lo
}

struct DrawText {
    text: String,
    textfile: Option<String>,
    reload: i64,
    expansion: bool,
    font: Font,
    fontsize: Expr,
    fontcolor: Rgba,
    fontcolor_expr: Option<String>,
    draw_box: bool,
    boxcolor: Rgba,
    /// top, right, bottom, left
    boxborder: [i64; 4],
    bordercolor: Rgba,
    shadowx: i64,
    shadowy: i64,
    shadowcolor: Rgba,
    alpha: Expr,
    x: Expr,
    y: Expr,
    fix_bounds: bool,
    start_number: i64,
    timecode: Option<Timecode>,
    style: TextStyle,
    // state
    count: i64,
    vals: Vec<f64>,
    cache: Option<(String, u32, Layout)>,
}

fn read_textfile(path: &str) -> Result<String> {
    let data = std::fs::read(path).map_err(|e| Error::arg(format!("drawtext: cannot read textfile '{path}': {e}")))?;
    let mut s = String::from_utf8_lossy(&data).into_owned();
    // Like most editors' trailing newline: do not draw an empty last line.
    if s.ends_with('\n') {
        s.pop();
        if s.ends_with('\r') {
            s.pop();
        }
    }
    Ok(s)
}

impl VideoFilter for DrawText {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(blend::supported_formats())
    }

    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        let d = input.pix_fmt.desc();
        let (hs, vs) = if input.pix_fmt.is_yuv() { (d.log2_cw, d.log2_ch) } else { (0, 0) };
        let sar = if input.sar.num > 0 && input.sar.den > 0 { input.sar.as_f64() } else { 1.0 };
        let (w, h) = (input.width as f64, input.height as f64);
        let v = &mut self.vals;
        v.iter_mut().for_each(|x| *x = f64::NAN);
        set(v, &["w", "W", "main_w"], w);
        set(v, &["h", "H", "main_h"], h);
        set(v, &["sar"], sar);
        set(v, &["dar"], w / h * sar);
        set(v, &["hsub"], (1u32 << hs) as f64);
        set(v, &["vsub"], (1u32 << vs) as f64);
        set(v, &["n", "frame_num"], self.start_number as f64);
        set(v, &["t"], 0.0);
        self.count = 0;
        self.cache = None;
        Ok(input.clone())
    }

    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let index = self.count;
        self.count += 1;
        let n = self.start_number.saturating_add(index);
        let t = common::frame_time(&frame);
        let pict = match frame.pict_type {
            PictureType::I => 'I',
            PictureType::P => 'P',
            PictureType::B => 'B',
            PictureType::S => 'S',
            PictureType::Unknown => '?',
        };
        set(&mut self.vals, &["w", "W", "main_w"], frame.width as f64);
        set(&mut self.vals, &["h", "H", "main_h"], frame.height as f64);
        set(&mut self.vals, &["n", "frame_num"], n as f64);
        set(&mut self.vals, &["t"], t);
        set(&mut self.vals, &["pict_type"], pict as u32 as f64);
        set(&mut self.vals, &["duration"], fffmpeg_core::rational::ts_to_secs(frame.duration, frame.time_base));

        if let Some(path) = &self.textfile {
            if self.reload > 0 && index > 0 && index % self.reload == 0 {
                // A failed reload keeps the previous text (the file may be mid-rewrite).
                if let Ok(s) = read_textfile(path) {
                    self.text = s;
                }
            }
        }

        // --- text ----------------------------------------------------------------------
        let vals = &self.vals;
        let eval = |s: &str| -> Result<f64> { Ok(Expr::parse(s, VARS)?.eval(vals)) };
        let ctx = ExpandCtx { n, t, pict_type: pict, now: text_expand::wall_clock(), eval: &eval };
        let mut text =
            if self.expansion { text_expand::expand(&self.text, &ctx)? } else { text_expand::plain(&self.text) };
        if let Some(tc) = &self.timecode {
            text.push_str(&tc.format(index));
        }
        let fontcolor = match &self.fontcolor_expr {
            Some(e) => Rgba::parse(&text_expand::expand(e, &ctx)?)?,
            None => self.fontcolor,
        };

        // --- layout (cached while text and size stay the same) -----------------------------
        let mut size = self.fontsize.eval(&self.vals);
        if !(size > 0.0) {
            size = 16.0;
        }
        let size = super::font::sane_size(size as f32);
        let size_key = (size * 16.0).round() as u32;
        let hit = matches!(&self.cache, Some((s, k, _)) if *s == text && *k == size_key);
        if !hit {
            let lo = layout(&mut self.font, &text, size, &self.style);
            self.cache = Some((text, size_key, lo));
        }
        let lo = &self.cache.as_ref().unwrap().2;

        // --- position ------------------------------------------------------------------
        let v = &mut self.vals;
        set(v, &["text_w", "tw"], lo.tw as f64);
        set(v, &["text_h", "th"], lo.th as f64);
        set(v, &["max_glyph_a", "ascent"], lo.max_a as f64);
        set(v, &["max_glyph_d", "descent"], -(lo.max_d as f64));
        set(v, &["max_glyph_h"], (lo.max_a + lo.max_d) as f64);
        set(v, &["max_glyph_w"], lo.max_w as f64);
        set(v, &["font_a"], lo.font_a as f64);
        set(v, &["font_d"], -(lo.font_d as f64));
        set(v, &["top_a"], lo.top_a as f64);
        set(v, &["bottom_d"], -(lo.bottom_d as f64));
        set(v, &["line_h", "lh"], lo.line_h as f64);
        // x may refer to y and the other way round: evaluate x, y, then x again.
        let xv = self.x.eval(v);
        set(v, &["x"], xv);
        let yv = self.y.eval(v);
        set(v, &["y"], yv);
        let xv = self.x.eval(v);
        set(v, &["x"], xv);
        let alpha = self.alpha.eval(v);
        let alpha = if alpha.is_nan() { 1.0 } else { alpha.clamp(0.0, 1.0) };
        let to_px = |f: f64| if f.is_nan() { 0 } else { f.clamp(-1.0e9, 1.0e9) as i64 };
        let (mut x, mut y) = (to_px(xv), to_px(yv));
        let [bt, br, bb, bl] = self.boxborder;
        let (fw, fh) = (frame.width as i64, frame.height as i64);
        let (tw, th) = (lo.tw as i64, lo.th as i64);
        if self.fix_bounds {
            let (pl, pr, pt, pb) = if self.draw_box { (bl, br, bt, bb) } else { (0, 0, 0, 0) };
            x = x.min(fw - tw - pr).max(pl);
            y = y.min(fh - th - pb).max(pt);
        }
        if alpha <= 0.0 {
            out.push(frame);
            return Ok(());
        }

        // --- draw ----------------------------------------------------------------------
        if self.draw_box {
            let p = Paint::new(&frame, self.boxcolor).faded(alpha);
            let (bw, bh) = ((tw + bl + br).max(0) as usize, (th + bt + bb).max(0) as usize);
            blend::fill_rect(&mut frame, &p, x - bl, y - bt, bw, bh);
        }
        // Glyph baselines are stored relative to the block's top edge (see `layout`).
        let top = y;
        if self.shadowx != 0 || self.shadowy != 0 {
            let p = Paint::new(&frame, self.shadowcolor).faded(alpha);
            for g in &lo.glyphs {
                let gl = &g.glyph;
                let gx = x + g.pen_x as i64 + gl.left as i64 + self.shadowx;
                let gy = top + g.base_y as i64 - gl.top as i64 + self.shadowy;
                blend::blit_mask(&mut frame, &p, gx, gy, &gl.cov, gl.w, gl.h);
            }
        }
        if self.style.border > 0 {
            let p = Paint::new(&frame, self.bordercolor).faded(alpha);
            for g in &lo.glyphs {
                if let Some(gl) = &g.border {
                    let gx = x + g.pen_x as i64 + gl.left as i64;
                    let gy = top + g.base_y as i64 - gl.top as i64;
                    blend::blit_mask(&mut frame, &p, gx, gy, &gl.cov, gl.w, gl.h);
                }
            }
        }
        let p = Paint::new(&frame, fontcolor).faded(alpha);
        for g in &lo.glyphs {
            let gl = &g.glyph;
            let gx = x + g.pen_x as i64 + gl.left as i64;
            let gy = top + g.base_y as i64 - gl.top as i64;
            blend::blit_mask(&mut frame, &p, gx, gy, &gl.cov, gl.w, gl.h);
        }
        out.push(frame);
        Ok(())
    }
}

/// `5` or `top|right|bottom|left` (1 to 4 values, CSS order).
fn parse_boxborder(s: &str) -> Result<[i64; 4]> {
    let bad = || Error::arg(format!("drawtext: invalid boxborderw '{s}'"));
    let v: Vec<i64> = s
        .split('|')
        .map(|p| common::parse_num(p).map(|x| x.clamp(-100_000.0, 100_000.0) as i64))
        .collect::<Result<_>>()
        .map_err(|_| bad())?;
    Ok(match v.len() {
        1 => [v[0]; 4],
        2 => [v[0], v[1], v[0], v[1]],
        3 => [v[0], v[1], v[2], v[1]],
        4 => [v[0], v[1], v[2], v[3]],
        _ => return Err(bad()),
    })
}

fn make(o: &Options) -> Result<Box<dyn Filter>> {
    common::check_known(
        "drawtext",
        o,
        &[
            "text",
            "textfile",
            "fontfile",
            "font",
            "fontsize",
            "fontcolor",
            "fontcolor_expr",
            "box",
            "boxcolor",
            "boxborderw",
            "borderw",
            "bordercolor",
            "shadowx",
            "shadowy",
            "shadowcolor",
            "line_spacing",
            "alpha",
            "x",
            "y",
            "fix_bounds",
            "start_number",
            "expansion",
            "text_align",
            "tabsize",
            "y_align",
            "reload",
            "timecode",
            "timecode_rate",
            "rate",
            "r",
            "tc24hmax",
            "basetime",
            "text_shaping",
            "ft_load_flags",
        ],
    )?;
    let textfile = common::opt(o, &["textfile"]).map(str::to_string);
    let timecode = match common::opt(o, &["timecode"]) {
        Some(tc) => {
            let rate = common::opt_f64(o, &["timecode_rate", "rate", "r"], 0.0)?;
            Some(Timecode::parse(&tc.replace('\\', ""), rate, common::opt_bool(o, &["tc24hmax"], false)?)?)
        }
        None => None,
    };
    let text = match (&textfile, common::opt(o, &["text"])) {
        (Some(_), Some(_)) => {
            return Err(Error::arg("drawtext: both text and textfile provided, please provide only one"))
        }
        (Some(path), None) => read_textfile(path)?,
        (None, Some(t)) => t.to_string(),
        (None, None) if timecode.is_some() => String::new(),
        (None, None) => {
            return Err(Error::arg("drawtext: either text, a valid textfile or a timecode must be provided"))
        }
    };
    let font = match common::opt(o, &["fontfile"]) {
        Some(path) if !path.is_empty() => Font::from_file(path)?,
        _ => Font::builtin(),
    };
    let expansion = common::opt_enum(o, &["expansion"], &[("none", 0), ("normal", 1), ("strftime", 2)], 1)?;
    if expansion == 2 {
        return Err(Error::unsupported("drawtext: expansion=strftime is deprecated; use %{localtime\\:FORMAT}"));
    }
    // text_align: flags L/C/R (horizontal) and T/M/B (vertical, only meaningful with a
    // fixed-size box, which is not implemented).
    let mut halign = 0u8;
    if let Some(a) = common::opt(o, &["text_align"]) {
        for part in a.split(['+', '|']) {
            match part.trim() {
                "L" | "left" => halign = 0,
                "C" | "center" => halign = 1,
                "R" | "right" => halign = 2,
                "T" | "top" | "M" | "middle" | "B" | "bottom" | "" => {}
                other => return Err(Error::arg(format!("drawtext: invalid text_align flag '{other}'"))),
            }
        }
    }
    let y_align = match common::opt_enum(o, &["y_align"], &[("text", 0), ("baseline", 1), ("font", 2)], 0)? {
        0 => YAlign::Text,
        1 => YAlign::Baseline,
        _ => YAlign::Font,
    };
    Ok(common::wrap(DrawText {
        text,
        textfile,
        reload: common::opt_i64_range(o, &["reload"], 0, 0, i32::MAX as i64)?,
        expansion: expansion == 1,
        font,
        fontsize: common::opt_expr(o, &["fontsize"], "16", VARS)?,
        fontcolor: Rgba::parse(common::opt_str(o, &["fontcolor"], "black"))?,
        fontcolor_expr: common::opt(o, &["fontcolor_expr"]).filter(|s| !s.is_empty()).map(str::to_string),
        draw_box: common::opt_bool(o, &["box"], false)?,
        boxcolor: Rgba::parse(common::opt_str(o, &["boxcolor"], "white"))?,
        boxborder: parse_boxborder(common::opt_str(o, &["boxborderw"], "0"))?,
        bordercolor: Rgba::parse(common::opt_str(o, &["bordercolor"], "black"))?,
        shadowx: common::opt_i64_range(o, &["shadowx"], 0, i32::MIN as i64, i32::MAX as i64)?,
        shadowy: common::opt_i64_range(o, &["shadowy"], 0, i32::MIN as i64, i32::MAX as i64)?,
        shadowcolor: Rgba::parse(common::opt_str(o, &["shadowcolor"], "black"))?,
        alpha: common::opt_expr(o, &["alpha"], "1", VARS)?,
        x: common::opt_expr(o, &["x"], "0", VARS)?,
        y: common::opt_expr(o, &["y"], "0", VARS)?,
        fix_bounds: common::opt_bool(o, &["fix_bounds"], false)?,
        start_number: common::opt_i64_range(o, &["start_number"], 0, 0, i32::MAX as i64)?,
        timecode,
        style: TextStyle {
            border: common::opt_i64_range(o, &["borderw"], 0, 0, i32::MAX as i64)?.min(MAX_BORDER as i64) as u32,
            line_spacing: common::opt_i64_range(o, &["line_spacing"], 0, i32::MIN as i64, i32::MAX as i64)?,
            tabsize: common::opt_i64_range(o, &["tabsize"], 4, 0, i32::MAX as i64)?,
            halign,
            y_align,
        },
        count: 0,
        vals: vec![f64::NAN; VARS.len()],
        cache: None,
    }))
}

pub fn register(reg: &mut Registry) {
    common::add(reg, "drawtext", "Draw text on top of video frames.", &[], make);
}

#[cfg(test)]
mod tests {
    use crate::testutil::*;
    use fffmpeg_core::{PixelFormat, VideoFrame};

    /// Bounding box `(x0, y0, x1, y1)` (inclusive) of the luma / first-plane samples that differ.
    fn bbox(a: &VideoFrame, b: &VideoFrame) -> Option<(i32, i32, i32, i32)> {
        let step = a.format.plane_row_bytes(0, a.width) / a.width;
        let mut r: Option<(i32, i32, i32, i32)> = None;
        for y in 0..a.height {
            let (ra, rb) = (a.planes[0].row(y), b.planes[0].row(y));
            for x in 0..a.width {
                if ra[x * step..(x + 1) * step] != rb[x * step..(x + 1) * step] {
                    let (x, y) = (x as i32, y as i32);
                    r = Some(match r {
                        None => (x, y, x, y),
                        Some((x0, y0, x1, y1)) => (x0.min(x), y0.min(y), x1.max(x), y1.max(y)),
                    });
                }
            }
        }
        r
    }

    fn flat(fmt: PixelFormat, w: usize, h: usize) -> VideoFrame {
        if fmt.desc().planes == 1 {
            let n = fmt.plane_row_bytes(0, 1);
            solid(fmt, w, h, &vec![60u8; n])
        } else if fmt.is_rgb() {
            solid(fmt, w, h, &[60, 60, 60, 255])
        } else {
            solid(fmt, w, h, &[60, 128, 128, 255])
        }
    }

    fn flat_clip(fmt: PixelFormat, w: usize, h: usize, n: usize) -> Vec<VideoFrame> {
        (0..n)
            .map(|i| {
                let mut f = flat(fmt, w, h);
                f.pts = Some(i as i64);
                f
            })
            .collect()
    }

    fn draw(fmt: PixelFormat, w: usize, h: usize, args: &str) -> (VideoFrame, VideoFrame) {
        let f = flat(fmt, w, h);
        let o = run_ok("drawtext", args, vec![f.clone()]).remove(0);
        (f, o)
    }

    fn changed(fmt: PixelFormat, w: usize, h: usize, args: &str) -> (i32, i32, i32, i32) {
        let (f, o) = draw(fmt, w, h, args);
        bbox(&f, &o).unwrap_or_else(|| panic!("drawtext={args} drew nothing"))
    }

    #[test]
    fn identity_cases() {
        assert_identity("drawtext", "text=", PixelFormat::Yuv420p);
        assert_identity("drawtext", "text=Hello:fontcolor=white@0", PixelFormat::Yuv420p);
        assert_identity("drawtext", "text=Hello:alpha=0:box=1", PixelFormat::Rgb24);
        assert_identity("drawtext", "text=Hello:x=5000:y=5000:box=1:borderw=2", PixelFormat::Yuv444p);
        assert_identity("drawtext", "text=Hello:x=-5000:y=-5000:shadowx=3", PixelFormat::Gbrp);
        assert_identity("drawtext", "text='   '", PixelFormat::Yuv420p);
        assert_timestamps("drawtext", "text=Hello %{n}:fontsize=20:fontcolor=white:box=1", PixelFormat::Yuv420p);
    }

    #[test]
    fn centred_and_anchored_positions() {
        let (w, h) = (320i32, 120i32);
        let (x0, y0, x1, y1) =
            changed(PixelFormat::Yuv444p, 320, 120, "text=Hello:fontsize=40:fontcolor=white:x=(w-tw)/2:y=(h-th)/2");
        assert!(((x0 + x1 + 1) - w).abs() <= 4, "not centred horizontally: {x0}..{x1}");
        assert!(((y0 + y1 + 1) - h).abs() <= 3, "not centred vertically: {y0}..{y1}");
        assert!(x1 - x0 > 60 && x1 - x0 < 140, "implausible text width {}", x1 - x0);
        assert!(y1 - y0 >= 28 && y1 - y0 <= 36, "implausible text height {}", y1 - y0);
        // Bottom-right anchor with a margin of 10.
        let (_, _, x1, y1) =
            changed(PixelFormat::Yuv444p, 320, 120, "text=Hello:fontsize=40:fontcolor=white:x=w-tw-10:y=h-th-10");
        assert!((w - 10 - 6..=w - 10).contains(&(x1 + 1)), "right edge {x1}");
        assert!((h - 10 - 1..=h - 10).contains(&(y1 + 1)), "bottom edge {y1}");
        // Top-left at (7, 9); main_w/main_h/text_w/text_h/line_h aliases parse.
        let (x0, y0, _, _) = changed(PixelFormat::Yuv444p, 320, 120, "text=Hello:fontsize=40:fontcolor=white:x=7:y=9");
        assert!((7..=11).contains(&x0) && (9..=10).contains(&y0), "top-left at {x0},{y0}");
        let a = changed(PixelFormat::Yuv444p, 320, 120, "text=Hello:fontsize=40:x=(W-text_w)/2:y=(H-text_h)/2");
        let b = changed(PixelFormat::Yuv444p, 320, 120, "text=Hello:fontsize=40:x=(main_w-tw)/2:y=(main_h-th)/2+0*lh");
        assert_eq!(a, b);
    }

    #[test]
    fn box_border_and_shadow_regions() {
        let base = "text=Hey:fontsize=32:fontcolor=white:x=60:y=40";
        let t = changed(PixelFormat::Yuv444p, 240, 120, base);
        // The box covers exactly the text block; boxborderw grows it by that much.
        let b0 = changed(PixelFormat::Yuv444p, 240, 120, &format!("{base}:box=1:boxcolor=red"));
        let b5 = changed(PixelFormat::Yuv444p, 240, 120, &format!("{base}:box=1:boxcolor=red:boxborderw=5"));
        assert_eq!((b0.0, b0.1), (60, 40));
        assert!(b0.0 <= t.0 && b0.1 <= t.1 && b0.2 >= t.2 && b0.3 >= t.3, "box {b0:?} does not contain text {t:?}");
        assert_eq!(b5, (b0.0 - 5, b0.1 - 5, b0.2 + 5, b0.3 + 5));
        let b4 = changed(PixelFormat::Yuv444p, 240, 120, &format!("{base}:box=1:boxcolor=red:boxborderw=1|2|3|4"));
        assert_eq!(b4, (b0.0 - 4, b0.1 - 1, b0.2 + 2, b0.3 + 3));
        // Border: grows the glyphs by borderw on every side.
        let bd = changed(PixelFormat::Yuv444p, 240, 120, &format!("{base}:borderw=3:bordercolor=white"));
        assert_eq!(bd, (t.0 - 3, t.1 - 3, t.2 + 3, t.3 + 3));
        // Shadow: extends the changed area by the offset.
        let sh = changed(PixelFormat::Yuv444p, 240, 120, &format!("{base}:shadowx=4:shadowy=3:shadowcolor=white"));
        assert_eq!(sh, (t.0, t.1, t.2 + 4, t.3 + 3));
        let sh = changed(PixelFormat::Yuv444p, 240, 120, &format!("{base}:shadowx=-4:shadowy=-3:shadowcolor=white"));
        assert_eq!(sh, (t.0 - 4, t.1 - 3, t.2, t.3));
    }

    #[test]
    fn colours_on_every_format() {
        // A huge "I" is a solid vertical bar; a box gives a solid chroma area.
        let args = "text=I:fontsize=200:fontcolor=red:x=40:y=20:box=1:boxcolor=blue:boxborderw=20";
        for fmt in [
            PixelFormat::Yuv420p,
            PixelFormat::Yuv422p,
            PixelFormat::Yuv444p,
            PixelFormat::Yuv410p,
            PixelFormat::Yuva420p,
            PixelFormat::Gray8,
            PixelFormat::Rgb24,
            PixelFormat::Bgra,
            PixelFormat::Argb,
            PixelFormat::Gbrp,
            PixelFormat::Gbrap,
        ] {
            let (f, o) = draw(fmt, 160, 240, args);
            let (x0, y0, x1, y1) = bbox(&f, &o).unwrap();
            let (cx, cy) = (((x0 + x1) / 2) as usize, ((y0 + y1) / 2) as usize);
            let rgb = fffmpeg_core::pixconv::convert(&o, PixelFormat::Rgb24).unwrap();
            let px = |x: usize, y: usize| {
                let p = &rgb.planes[0].data[y * rgb.planes[0].stride + x * 3..][..3];
                (p[0] as i32, p[1] as i32, p[2] as i32)
            };
            let near = |a: (i32, i32, i32), b: (i32, i32, i32)| {
                (a.0 - b.0).abs() <= 6 && (a.1 - b.1).abs() <= 6 && (a.2 - b.2).abs() <= 6
            };
            if fmt == PixelFormat::Gray8 {
                // Full-range luma of red (76) on the bar, of blue (29) in the box: what ffmpeg's `pad`,
                // `tpad`, `rotate` and `tile` fill gray with (not measured with its `drawtext`).
                assert_eq!(o.planes[0].row(cy)[cx], 76, "{fmt}");
                assert_eq!(o.planes[0].row(y0 as usize + 4)[x0 as usize + 4], 29, "{fmt}");
            } else {
                assert!(near(px(cx, cy), (255, 0, 0)), "{fmt}: bar centre is {:?}", px(cx, cy));
                let c = px(x0 as usize + 6, y0 as usize + 6);
                assert!(near(c, (0, 0, 255)), "{fmt}: box corner is {c:?}");
            }
            // Outside the box nothing changed.
            assert_eq!(o.planes[0].row(239), f.planes[0].row(239), "{fmt}");
            if fmt.has_alpha() && fmt.is_yuv() {
                assert!(o.planes[3].data.iter().all(|a| *a == 255));
            }
        }
        // Exact values on YUV: white text = Y 235, neutral chroma.
        let (_, o) = draw(PixelFormat::Yuv420p, 160, 200, "text=I:fontsize=200:fontcolor=white:x=40:y=20");
        let f = flat(PixelFormat::Yuv420p, 160, 200);
        let (x0, y0, x1, y1) = bbox(&f, &o).unwrap();
        let (cx, cy) = (((x0 + x1) / 2) as usize, ((y0 + y1) / 2) as usize);
        assert_eq!(o.planes[0].row(cy)[cx], 235);
        // Semi-transparent colours blend half way.
        let (_, o) = draw(PixelFormat::Yuv444p, 160, 200, "text=I:fontsize=200:fontcolor=white@0.5:x=40:y=20");
        let v = o.planes[0].row(cy)[cx] as i32;
        assert!((v - (60 + 235) / 2).abs() <= 2, "half transparent white over 60 gave {v}");
        let (_, o) = draw(PixelFormat::Yuv444p, 160, 200, "text=I:fontsize=200:fontcolor=white:alpha=0.5:x=40:y=20");
        assert!((o.planes[0].row(cy)[cx] as i32 - v).abs() <= 1);
    }

    #[test]
    fn multiline_alignment_and_spacing() {
        let one = changed(PixelFormat::Yuv444p, 300, 200, "text=Hxg:fontsize=30:x=20:y=20:fontcolor=white");
        let two = changed(PixelFormat::Yuv444p, 300, 200, "text='Hxg\nHxg':fontsize=30:x=20:y=20:fontcolor=white");
        let h1 = one.3 - one.1;
        let h2 = two.3 - two.1;
        // Second line sits one line height (1.22 em ≈ 37 px) lower.
        assert!((h2 - h1 - 37).abs() <= 1, "line advance {}", h2 - h1);
        let sp = changed(
            PixelFormat::Yuv444p,
            300,
            200,
            "text='Hxg\nHxg':fontsize=30:x=20:y=20:fontcolor=white:line_spacing=10",
        );
        assert_eq!(sp.3 - two.3, 10);
        // Real newline characters and "\n" escapes are the same thing.
        let f = flat(PixelFormat::Yuv444p, 300, 200);
        let a = run_ok("drawtext", "text='ab\\ncd':fontsize=30:fontcolor=white", vec![f.clone()]);
        let b = run_ok("drawtext", "text='ab\ncd':fontsize=30:fontcolor=white", vec![f.clone()]);
        assert!(same_pixels(&a[0], &b[0]));
        // Right alignment moves the short line to the right edge of the block.
        let l = changed(PixelFormat::Yuv444p, 300, 200, "text='WWWWWW\ni':fontsize=30:x=20:y=20:box=0");
        let args_r = "text='i\ni':fontsize=30:x=20:y=20";
        let narrow = changed(PixelFormat::Yuv444p, 300, 200, args_r);
        assert!(narrow.2 < l.2 - 100);
        let f0 = flat(PixelFormat::Yuv444p, 300, 200);
        let left = run_ok("drawtext", "text='WWWWWW\ni':fontsize=30:x=20:y=20", vec![f0.clone()]);
        let right = run_ok("drawtext", "text='WWWWWW\ni':fontsize=30:x=20:y=20:text_align=R", vec![f0.clone()]);
        let centre = run_ok("drawtext", "text='WWWWWW\ni':fontsize=30:x=20:y=20:text_align=C", vec![f0]);
        // Compare where the lone "i" of the second line ended up (rows below the first line).
        let col_of_i = |fr: &VideoFrame| -> usize {
            let y = 20 + 37 + 12;
            fr.planes[0].row(y).iter().position(|v| *v != 60).expect("i not found")
        };
        let (cl, cc, cr) = (col_of_i(&left[0]), col_of_i(&centre[0]), col_of_i(&right[0]));
        assert!(cl < cc && cc < cr, "alignment columns {cl} {cc} {cr}");
        assert!((cc as i32 - (cl + cr) as i32 / 2).abs() <= 1);
    }

    #[test]
    fn per_frame_expansion_and_expressions() {
        let frames = flat_clip(PixelFormat::Yuv420p, 200, 80, 4);
        // The frame number is drawn: frames 0 and 1 get different glyphs at the same place.
        let o = run_ok("drawtext", "text=%{n}:fontsize=40:fontcolor=white:x=10:y=10", frames.clone());
        let d0 = bbox(&frames[0], &o[0]).unwrap();
        let d1 = bbox(&frames[1], &o[1]).unwrap();
        assert_eq!(d0.1, d1.1);
        let glyph = |f: &VideoFrame| -> Vec<bool> {
            (10..60).flat_map(|y| f.planes[0].row(y)[10..40].iter().map(|v| *v == 235).collect::<Vec<_>>()).collect()
        };
        assert_ne!(glyph(&o[0]), glyph(&o[1]));
        // start_number shifts %{n}: frame 0 with start_number=1 looks like frame 1 without.
        let s = run_ok("drawtext", "text=%{n}:fontsize=40:fontcolor=white:x=10:y=10:start_number=1", frames.clone());
        assert_eq!(glyph(&s[0]), glyph(&o[1]));
        // x follows n and t (25 fps: t = n / 25).
        let o = run_ok("drawtext", "text=A:fontsize=30:fontcolor=white:x=10+20*n:y=10", frames.clone());
        let xs: Vec<i32> = (0..4).map(|i| bbox(&frames[i], &o[i]).unwrap().0).collect();
        assert_eq!((xs[1] - xs[0], xs[2] - xs[1], xs[3] - xs[2]), (20, 20, 20));
        let o2 = run_ok("drawtext", "text=A:fontsize=30:fontcolor=white:x=10+500*t:y=10", frames.clone());
        for i in 0..4 {
            assert!(same_pixels(&o[i], &o2[i]), "frame {i}");
        }
        // pts based text: same as the literal text for that frame.
        let a = run_ok("drawtext", "text='%{pts\\:hms}':fontsize=20:fontcolor=white", frames[2..3].to_vec());
        let b = run_ok("drawtext", "text='00\\:00\\:00.080':fontsize=20:fontcolor=white", frames[2..3].to_vec());
        assert!(same_pixels(&a[0], &b[0]));
        let a = run_ok("drawtext", "text=%{eif\\:n*3+6\\:d\\:4} %%:fontsize=20:fontcolor=white", frames[2..3].to_vec());
        let b = run_ok("drawtext", "text=0006 %:fontsize=20:fontcolor=white:expansion=none", frames[2..3].to_vec());
        assert!(same_pixels(&a[0], &b[0]));
        // Timecode is appended to the text and advances every frame.
        let a = run_ok("drawtext", "timecode='00\\:00\\:59\\:23':rate=25:fontsize=20:fontcolor=white", frames.clone());
        let b = run_ok("drawtext", "text='00\\:01\\:00\\:01':fontsize=20:fontcolor=white", frames[3..4].to_vec());
        assert!(same_pixels(&a[3], &b[0]));
        // fontcolor_expr and animated fontsize.
        let a = run_ok("drawtext", "text=A:fontsize=20+10*n:fontcolor=white:x=5:y=5", frames.clone());
        let h: Vec<i32> = (0..3).map(|i| bbox(&frames[i], &a[i]).map(|b| b.3 - b.1).unwrap()).collect();
        assert!(h[0] < h[1] && h[1] < h[2], "{h:?}");
        let a = run_ok("drawtext", "text=A:fontsize=30:fontcolor_expr=ff%{eif\\:n*60\\:X\\:2}00", frames.clone());
        assert!(!same_pixels(&a[0], &a[1]));
    }

    #[test]
    fn fix_bounds_textfile_and_tabs() {
        let f = flat(PixelFormat::Yuv444p, 200, 80);
        let (x0, y0, x1, y1) = {
            let o =
                run_ok("drawtext", "text=Hello:fontsize=30:fontcolor=white:x=180:y=-20:fix_bounds=1", vec![f.clone()]);
            bbox(&f, &o[0]).unwrap()
        };
        assert!(x0 >= 0 && y0 >= 0 && x1 < 200 && y1 < 80 && x1 >= 190, "{x0},{y0},{x1},{y1}");
        // textfile
        let dir = TempDir::new("drawtext");
        let path = dir.path("text.txt");
        std::fs::write(&path, "Merhaba dünya\nİkinci satır\n").unwrap();
        let arg = format!("textfile={}:fontsize=20:fontcolor=white", crate::testutil::arg_path(&path));
        let a = run_ok("drawtext", &arg, vec![f.clone()]);
        let b = run_ok("drawtext", "text='Merhaba dünya\nİkinci satır':fontsize=20:fontcolor=white", vec![f.clone()]);
        assert!(same_pixels(&a[0], &b[0]));
        assert!(bbox(&f, &a[0]).is_some());
        assert!(run("drawtext", "textfile=/nonexistent/file.txt", vec![f.clone()]).is_err());
        // A tab advances to the next tab stop.
        let a = run_ok("drawtext", "text='a\tb':fontsize=20:fontcolor=white", vec![f.clone()]);
        let b = run_ok("drawtext", "text='ab':fontsize=20:fontcolor=white", vec![f.clone()]);
        assert!(bbox(&f, &a[0]).unwrap().2 > bbox(&f, &b[0]).unwrap().2 + 10);
    }

    #[test]
    fn extreme_parameters_do_not_panic() {
        let f = pattern(PixelFormat::Yuv420p, 64, 48, 0);
        for args in [
            "text=Hello:fontsize=5000",
            "text=Hello:fontsize=0.001",
            "text=Hello:fontsize=-5",
            "text=Hello:fontsize=1e30:x=-1e30:y=1e30",
            "text=Hello:x=0/0:y=0/0",
            "text=Hello:borderw=5000:box=1:boxborderw=100000",
            "text=Hello:shadowx=-2000000000:shadowy=2000000000",
            "text=Hello:line_spacing=-2000000000",
            "text='a\n\n\n\nb':line_spacing=2000000000",
            "text=Hello:box=1:boxborderw=-50",
            "text=%{pts}%{n}%{pict_type}%{localtime}%{gmtime}:fontsize=8",
            "text=中文 кириллица ☃:fontsize=12",
            "text='\t\t\t':tabsize=0",
            "text=Hello:alpha=5:fontcolor=red@0.5",
        ] {
            let o = run("drawtext", args, vec![f.clone()]);
            assert!(o.is_ok(), "drawtext={args}: {:?}", o.err().map(|e| e.to_string()));
        }
        let wide = pattern(PixelFormat::Rgba, 3, 2, 0);
        assert!(run("drawtext", "text=Hi:fontsize=40:box=1:borderw=2:shadowx=1", vec![wide]).is_ok());
    }

    #[test]
    fn errors() {
        let f = pattern(PixelFormat::Yuv420p, 64, 48, 0);
        for args in [
            "",
            "fontsize=20",
            "text=a:fontfile=/nonexistent/font.ttf",
            "text=a:bogus=1",
            "text=a:x=foo+",
            "text=a:fontcolor=notacolour",
            "text=a:boxborderw=1|2|3|4|5",
            "text=a:textfile=/tmp/x",
            "text=a:expansion=weird",
            "text=a:text_align=Q",
            "text=a:timecode=nonsense:rate=25",
            "text=a:timecode='00\\:00\\:00\\:00'",
        ] {
            assert!(run("drawtext", args, vec![f.clone()]).is_err(), "drawtext={args} should fail");
        }
        // Expansion errors surface when the frame is processed.
        assert!(run("drawtext", "text=%{nosuchfunction}", vec![f.clone()]).is_err());
        assert!(run("drawtext", "text=%{nosuchfunction}:expansion=none", vec![f]).is_ok());
    }

    /// A system TrueType font, written as a filter option value (see `arg_path`).
    fn system_font() -> Option<String> {
        [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/Library/Fonts/Arial Unicode.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
            "/usr/share/fonts/dejavu/DejaVuSans.ttf",
            "C:\\Windows\\Fonts\\arial.ttf",
        ]
        .into_iter()
        .find(|p| std::path::Path::new(p).exists())
        .map(crate::testutil::arg_path)
    }

    #[test]
    fn truetype_rendering() {
        let Some(font) = system_font() else {
            eprintln!("skipping: no system TrueType font found");
            return;
        };
        let args = format!("fontfile={font}:text=Hello ğüşıöç:fontsize=40:fontcolor=white:x=(w-tw)/2:y=(h-th)/2");
        let (x0, y0, x1, y1) = changed(PixelFormat::Yuv444p, 480, 120, &args);
        assert!(((x0 + x1 + 1) - 480).abs() <= 8, "not centred: {x0}..{x1}");
        assert!(((y0 + y1 + 1) - 120).abs() <= 3, "not centred: {y0}..{y1}");
        assert!((180..=330).contains(&(x1 - x0)), "implausible width {}", x1 - x0);
        assert!((30..=50).contains(&(y1 - y0)), "implausible height {}", y1 - y0);
        // Different from the built-in font, and proportional to the size.
        let (_, ttf) = draw(PixelFormat::Yuv444p, 480, 120, &args);
        let (_, builtin) =
            draw(PixelFormat::Yuv444p, 480, 120, "text=Hello ğüşıöç:fontsize=40:fontcolor=white:x=(w-tw)/2:y=(h-th)/2");
        assert!(!same_pixels(&ttf, &builtin));
        let small = changed(PixelFormat::Yuv444p, 480, 120, &format!("fontfile={font}:text=Hello:fontsize=20"));
        let big = changed(PixelFormat::Yuv444p, 480, 120, &format!("fontfile={font}:text=Hello:fontsize=40"));
        let ratio = (big.2 - big.0) as f64 / (small.2 - small.0) as f64;
        assert!((1.8..=2.2).contains(&ratio), "width ratio {ratio}");
        // Border, shadow and box work with outline fonts too.
        let args = format!("fontfile={font}:text=Hello:fontsize=40:x=50:y=30:borderw=2:shadowx=3:shadowy=3:box=1");
        assert!(run("drawtext", &args, vec![pattern(PixelFormat::Yuv420p, 480, 120, 0)]).is_ok());
    }

    /// Layout sanity against ffmpeg's own drawtext with the same font file. Only runs when
    /// the installed ffmpeg was built with drawtext (libfreetype).
    #[test]
    fn layout_vs_ffmpeg() {
        let (Some(ff), Some(font)) = (ffmpeg_path(), system_font()) else {
            eprintln!("skipping: ffmpeg or a system font is missing");
            return;
        };
        let has = std::process::Command::new(ff)
            .args(["-hide_banner", "-filters"])
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).contains(" drawtext "))
            .unwrap_or(false);
        if !has {
            eprintln!("skipping: this ffmpeg has no drawtext filter");
            return;
        }
        let f = flat(PixelFormat::Yuv444p, 480, 120);
        let args = format!("fontfile={font}:text=Hello World 0123:fontsize=40:fontcolor=white:x=30:y=40");
        let theirs = ffmpeg_vf(&format!("drawtext={args}"), std::slice::from_ref(&f)).unwrap();
        let ours = run_ok("drawtext", &args, vec![f.clone()]);
        let (a, b) = (bbox(&f, &ours[0]).unwrap(), bbox(&f, &theirs[0]).unwrap());
        eprintln!("drawtext bbox ours {a:?} ffmpeg {b:?}, PSNR {:.2} dB", psnr(&ours[0], &theirs[0]));
        for (x, y) in [(a.0, b.0), (a.1, b.1), (a.2, b.2), (a.3, b.3)] {
            assert!((x - y).abs() <= 8, "bounding boxes differ: ours {a:?}, ffmpeg {b:?}");
        }
    }

    #[test]
    #[ignore]
    fn bench_draw() {
        let (w, h, n) = (1920, 1080, 120);
        for (name, args) in [
            ("drawbox", "x=200:y=150:w=1200:h=700:color=red@0.5:t=fill"),
            ("drawbox", "x=200:y=150:w=1200:h=700:color=red:t=8"),
            ("drawgrid", "w=64:h=64:t=2:color=white@0.6"),
            (
                "drawtext",
                "text='FFFmpeg %{pts\\:hms}\nframe %{n} ğüşıöç':fontsize=48:fontcolor=white:box=1:boxcolor=black@0.5:boxborderw=10:x=(w-tw)/2:y=h-th-40",
            ),
            ("drawtext", "text='Static title':fontsize=96:fontcolor=yellow:borderw=3:x=100:y=100"),
            ("fillborders", "left=64:right=64:top=36:bottom=36:mode=mirror"),
        ] {
            // The machine may be busy: keep the best of a few runs.
            let ours = (0..4).map(|_| bench_fps(name, args, w, h, n)).fold(0.0, f64::max);
            let vf = format!("{name}={args}");
            let theirs = if name == "drawtext" { None } else { ffmpeg_fps(&vf, w, h, n) };
            match theirs {
                Some(t) => eprintln!("BENCH {vf}: ours {ours:.0} fps, ffmpeg {t:.0} fps ({:.1}x)", ours / t),
                None => eprintln!("BENCH {vf}: ours {ours:.0} fps (ffmpeg n/a)"),
            }
        }
    }
}

#[cfg(test)]
mod preview {
    use crate::testutil::*;
    use fffmpeg_core::PixelFormat;

    /// Writes specimen sheets of the built-in font as raw gray frames when
    /// `FFFMPEG_FONT_PREVIEW` names a directory (for eyeballing the glyph designs).
    #[test]
    fn font_specimen() {
        let Ok(dir) = std::env::var("FFFMPEG_FONT_PREVIEW") else { return };
        let lines = [
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
            "abcdefghijklmnopqrstuvwxyz",
            "0123456789 .,;:!?'\"()[]{}<>",
            "+-*/=_#$%&@^~`|\\ ",
            "ğüşıöç ĞÜŞİÖÇ éèáàâêîôûñäß",
            "ÄÖÜ ÅåøØ ¡¿ €°±×÷«»–—…•",
            "The quick brown fox jumps over the lazy dog 00:01:23.456",
        ];
        let txt = format!("{dir}/specimen.txt");
        std::fs::write(&txt, lines.join("\n")).unwrap();
        for size in [14, 24, 48] {
            let (w, h) = (size * 32, size * 10);
            let f = solid(PixelFormat::Gray8, w, h, &[20]);
            let args = format!("textfile={txt}:expansion=none:fontsize={size}:fontcolor=white:x=10:y=10");
            let o = run_ok("drawtext", &args, vec![f]);
            std::fs::write(format!("{dir}/specimen_{size}_{w}x{h}.gray"), o[0].to_packed_bytes()).unwrap();
        }
    }
}
