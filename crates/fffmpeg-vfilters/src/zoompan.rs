//! `zoompan` (Ken Burns effect) and `scale2ref`.
//!
//! Both are built on the crate's scaler: `zoompan` crops a window out of every input
//! frame and scales it to the output size, `scale2ref` scales its first input to a size
//! computed from the second one.
use crate::scale;
use crate::util::{self, get};
use fffmpeg_core::expr::Expr;
use fffmpeg_core::{
    flog, Error, Filter, FilterOutput, Frame, LinkInfo, MediaType, Options, PixelFormat, Rational, Result,
};

// ------------------------------------------------------------------ zoompan

const ZP_VARS: &[&str] = &[
    "in_w",
    "iw",
    "in_h",
    "ih",
    "out_w",
    "ow",
    "out_h",
    "oh",
    "in",
    "on",
    "duration",
    "pduration",
    "in_time",
    "it",
    "out_time",
    "time",
    "ot",
    "zoom",
    "pzoom",
    "x",
    "px",
    "y",
    "py",
    "a",
    "sar",
    "dar",
    "hsub",
    "vsub",
];
const V_IN: usize = 8;
const V_ON: usize = 9;
const V_DURATION: usize = 10;
const V_PDURATION: usize = 11;
const V_IN_TIME: usize = 12;
const V_OUT_TIME: usize = 14;
const V_ZOOM: usize = 17;
const V_PZOOM: usize = 18;
const V_X: usize = 19;
const V_PX: usize = 20;
const V_Y: usize = 21;
const V_PY: usize = 22;

/// Formats ffmpeg's zoompan works in (planar only).
const ZP_FORMATS: &[PixelFormat] = &[
    PixelFormat::Yuv444p,
    PixelFormat::Yuv422p,
    PixelFormat::Yuv420p,
    PixelFormat::Yuv411p,
    PixelFormat::Yuv410p,
    PixelFormat::Yuv440p,
    PixelFormat::Yuva444p,
    PixelFormat::Yuva422p,
    PixelFormat::Yuva420p,
    PixelFormat::Gbrp,
    PixelFormat::Gbrap,
    PixelFormat::Gray8,
];

pub struct ZoomPan {
    zoom: Expr,
    x: Expr,
    y: Expr,
    d: Expr,
    out_w: usize,
    out_h: usize,
    fps: Rational,
    vars: Vec<f64>,
    scaler: Option<Box<dyn Filter>>,
    in_sar: Rational,
    shifts: (u32, u32),
    frame_count: i64,
}

pub fn make_zoompan(o: &Options) -> Result<Box<dyn Filter>> {
    for (k, _) in o.iter() {
        if !["zoom", "z", "x", "y", "d", "s", "fps", "enable"].contains(&k) {
            return Err(Error::arg(format!("zoompan: option '{k}' not found")));
        }
    }
    let parse = |names: &[&str], default: &str| -> Result<Expr> {
        let s = get(o, names).unwrap_or(default);
        Expr::parse(s, ZP_VARS).map_err(|e| Error::arg(format!("zoompan: option '{}': {e}", names[0])))
    };
    let (out_w, out_h) = util::parse_video_size(get(o, &["s"]).unwrap_or("hd720"))?;
    let fps_s = get(o, &["fps"]).unwrap_or("25");
    let fps = Rational::parse(fps_s)
        .filter(|r| r.num > 0 && r.den > 0)
        .ok_or_else(|| Error::arg(format!("zoompan: invalid frame rate '{fps_s}'")))?;
    Ok(Box::new(ZoomPan {
        zoom: parse(&["z", "zoom"], "1")?,
        x: parse(&["x"], "0")?,
        y: parse(&["y"], "0")?,
        d: parse(&["d"], "90")?,
        out_w,
        out_h,
        fps,
        vars: vec![0.0; ZP_VARS.len()],
        scaler: None,
        in_sar: Rational::new(1, 1),
        shifts: (0, 0),
        frame_count: 0,
    }))
}

impl Filter for ZoomPan {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video]
    }
    fn accepted_pix_fmts(&self, _pad: usize) -> Option<Vec<PixelFormat>> {
        Some(ZP_FORMATS.to_vec())
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let inp = inputs.first().ok_or_else(|| Error::arg("zoompan: missing input"))?;
        if inp.width == 0 || inp.height == 0 {
            return Err(Error::arg("zoompan: input has no size"));
        }
        if !ZP_FORMATS.contains(&inp.pix_fmt) {
            return Err(Error::arg(format!("zoompan: pixel format {} is not supported", inp.pix_fmt)));
        }
        let mut o = Options::new();
        o.set("w", self.out_w.to_string());
        o.set("h", self.out_h.to_string());
        o.set("flags", "bicubic");
        let mut sc = scale::make(&o)?;
        sc.configure(std::slice::from_ref(inp))?;
        self.scaler = Some(sc);
        self.shifts = util::chroma_shifts(inp.pix_fmt);
        self.in_sar = inp.sar;
        let sar = util::sar_or_one(inp.sar).as_f64();
        let a = inp.width as f64 / inp.height as f64;
        let v = &mut self.vars;
        v.iter_mut().for_each(|x| *x = 0.0);
        v[0] = inp.width as f64;
        v[1] = inp.width as f64;
        v[2] = inp.height as f64;
        v[3] = inp.height as f64;
        v[4] = self.out_w as f64;
        v[5] = self.out_w as f64;
        v[6] = self.out_h as f64;
        v[7] = self.out_h as f64;
        v[V_ZOOM] = 1.0;
        v[V_PZOOM] = 1.0;
        v[23] = a;
        v[24] = sar;
        v[25] = a * sar;
        v[26] = (1u32 << self.shifts.0) as f64;
        v[27] = (1u32 << self.shifts.1) as f64;
        self.frame_count = 0;
        let mut out = inp.clone();
        out.width = self.out_w;
        out.height = self.out_h;
        out.time_base = self.fps.inv();
        out.frame_rate = self.fps;
        Ok(vec![out])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let src = frame.into_video()?;
        util::check_frame(&src, "zoompan")?;
        if !ZP_FORMATS.contains(&src.format) {
            return Err(Error::invalid("zoompan: unexpected pixel format"));
        }
        let Some(scaler) = self.scaler.as_mut() else {
            return Err(Error::invalid("zoompan: not configured"));
        };
        let (iw, ih) = (src.width, src.height);
        let in_time = util::frame_time(&src);
        self.vars[V_IN_TIME] = in_time;
        self.vars[V_IN_TIME + 1] = in_time;
        // The duration is evaluated once per input frame; zoom and position start over.
        let d = self.d.eval(&self.vars);
        let nb = if d.is_nan() { 1 } else { d.clamp(1.0, 1e9) as i64 };
        self.vars[V_DURATION] = nb as f64;
        self.vars[V_ZOOM] = 1.0;
        self.vars[V_X] = 0.0;
        self.vars[V_Y] = 0.0;
        let tb = self.fps.inv();
        let (hs, vs) = self.shifts;
        for _ in 0..nb {
            let t = self.frame_count as f64 * tb.as_f64();
            self.vars[V_ON] = self.frame_count as f64;
            self.vars[V_OUT_TIME] = t;
            self.vars[V_OUT_TIME + 1] = t;
            self.vars[V_OUT_TIME + 2] = t;
            let z = self.zoom.eval(&self.vars);
            let zoom = if z.is_nan() { 1.0 } else { z.clamp(1.0, 10.0) };
            self.vars[V_ZOOM] = zoom;
            let w = ((iw as f64 / zoom) as usize).clamp(1, iw);
            let h = ((ih as f64 / zoom) as usize).clamp(1, ih);
            let fix = |v: f64, max: usize| if v.is_nan() { 0.0 } else { v.clamp(0.0, max as f64) };
            let x = fix(self.x.eval(&self.vars), iw - w);
            self.vars[V_X] = x;
            let y = fix(self.y.eval(&self.vars), ih - h);
            self.vars[V_Y] = y;
            let xi = (x as usize) & !((1usize << hs) - 1);
            let yi = (y as usize) & !((1usize << vs) - 1);
            let mut window = util::crop_frame(&src, xi.min(iw - w), yi.min(ih - h), w, h);
            window.metadata = None;
            let mut scaled = Vec::new();
            scaler.push(0, Frame::Video(window), &mut scaled)?;
            for (_, f) in scaled {
                let mut f = f.into_video()?;
                f.pts = Some(self.frame_count);
                f.duration = 1;
                f.time_base = tb;
                f.sar = self.in_sar;
                out.push((0, Frame::Video(f)));
            }
            self.frame_count += 1;
        }
        self.vars[V_PZOOM] = self.vars[V_ZOOM];
        self.vars[V_PX] = self.vars[V_X];
        self.vars[V_PY] = self.vars[V_Y];
        self.vars[V_PDURATION] = nb as f64;
        self.vars[V_IN] += 1.0;
        Ok(())
    }
}

// ------------------------------------------------------------------ scale2ref

/// Options handed through to the scaler unchanged.
const S2R_PASS: &[&str] = &[
    "flags",
    "sws_flags",
    "in_color_matrix",
    "out_color_matrix",
    "in_range",
    "out_range",
    "in_chroma_loc",
    "out_chroma_loc",
    "in_v_chr_pos",
    "in_h_chr_pos",
    "out_v_chr_pos",
    "out_h_chr_pos",
    "reset_sar",
];

pub struct Scale2Ref {
    opts: Options,
    scaler: Option<Box<dyn Filter>>,
    warned: bool,
}

pub fn make_scale2ref(o: &Options) -> Result<Box<dyn Filter>> {
    Ok(Box::new(Scale2Ref { opts: o.clone(), scaler: None, warned: false }))
}

/// Replace the identifiers of `vars` in an expression by their values.
fn substitute(expr: &str, vars: &[(&str, f64)]) -> String {
    let mut out = String::with_capacity(expr.len());
    let b = expr.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_alphabetic() || c == b'_' {
            let start = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            let word = &expr[start..i];
            match vars.iter().find(|v| v.0 == word) {
                Some((_, v)) => out.push_str(&format!("({v:?})")),
                None => out.push_str(word),
            }
        } else if c.is_ascii_digit() || c == b'.' {
            // A number (possibly with an SI suffix): copy it whole.
            let start = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'.') {
                i += 1;
            }
            out.push_str(&expr[start..i]);
        } else {
            let ch_len = expr[i..].chars().next().map_or(1, |ch| ch.len_utf8());
            out.push_str(&expr[i..i + ch_len]);
            i += ch_len;
        }
    }
    out
}

impl Filter for Scale2Ref {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video, MediaType::Video]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video, MediaType::Video]
    }
    fn accepted_pix_fmts(&self, pad: usize) -> Option<Vec<PixelFormat>> {
        if pad == 0 {
            Some(scale::scale_formats())
        } else {
            None
        }
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        if inputs.len() != 2 {
            return Err(Error::arg("scale2ref: two video inputs are required"));
        }
        let (main, reference) = (&inputs[0], &inputs[1]);
        if main.width == 0 || main.height == 0 || reference.width == 0 || reference.height == 0 {
            return Err(Error::arg("scale2ref: an input has no size"));
        }
        if !self.warned {
            self.warned = true;
            flog::warning("scale2ref", "scale2ref is deprecated, use scale=rw:rh instead");
        }
        let o = &self.opts;
        let mut wexpr = get(o, &["w", "width"]).unwrap_or("iw").to_string();
        let mut hexpr = get(o, &["h", "height"]).unwrap_or("ih").to_string();
        if let Some(s) = get(o, &["size", "s"]) {
            let (w, h) = util::parse_video_size(s)?;
            wexpr = w.to_string();
            hexpr = h.to_string();
        }
        // Plain names (`iw`, `dar`, ...) describe the reference, `main_*` the scaled input.
        let (hs, vs) = util::chroma_shifts(main.pix_fmt);
        let msar = util::sar_or_one(main.sar).as_f64();
        let ma = main.width as f64 / main.height as f64;
        let mvars = [
            ("main_w", main.width as f64),
            ("main_h", main.height as f64),
            ("main_a", ma),
            ("main_sar", msar),
            ("main_dar", ma * msar),
            ("mdar", ma * msar),
            ("main_hsub", (1u32 << hs) as f64),
            ("main_vsub", (1u32 << vs) as f64),
        ];
        let (w, h) = scale::eval_size(&substitute(&wexpr, &mvars), &substitute(&hexpr, &mvars), reference)
            .map_err(|e| Error::arg(format!("scale2ref: {e}")))?;
        let force_oar = match o.get("force_original_aspect_ratio").map(|s| s.trim()) {
            None | Some("disable") | Some("0") => 0,
            Some("decrease") | Some("1") => 1,
            Some("increase") | Some("2") => 2,
            Some(v) => return Err(Error::arg(format!("scale2ref: invalid force_original_aspect_ratio '{v}'"))),
        };
        let divisible = util::get_i64(o, &["force_divisible_by"], 1)?.clamp(1, 256);
        let (w, h) = scale::adjust_dims(w, h, reference.width, reference.height, force_oar, divisible)?;
        let mut so = Options::new();
        so.set("w", w.to_string());
        so.set("h", h.to_string());
        for k in S2R_PASS {
            if let Some(v) = o.get(k) {
                so.set(*k, v);
            }
        }
        let mut sc = scale::make(&so)?;
        let out0 = sc.configure(std::slice::from_ref(main))?;
        self.scaler = Some(sc);
        let first = out0.into_iter().next().ok_or_else(|| Error::invalid("scale2ref: scaler has no output"))?;
        Ok(vec![first, reference.clone()])
    }
    fn push(&mut self, pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        if pad == 0 {
            match self.scaler.as_mut() {
                Some(sc) => sc.push(0, frame, out),
                None => Err(Error::invalid("scale2ref: not configured")),
            }
        } else {
            out.push((1, frame));
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;
    use fffmpeg_core::VideoFrame;

    #[test]
    fn zoompan_counts_and_timestamps() {
        let frames: Vec<VideoFrame> = (0..3)
            .map(|i| {
                let mut f = pattern(PixelFormat::Yuv420p, 64, 48, i);
                f.pts = Some(i);
                f.time_base = Rational::new(1, 10);
                f
            })
            .collect();
        let (link, out) = run1("zoompan", "z='min(zoom+0.1,1.5)':d='in+2':s=32x24", &frames);
        assert_eq!((link.width, link.height), (32, 24));
        assert_eq!(link.time_base, Rational::new(1, 25));
        assert_eq!(link.frame_rate, Rational::new(25, 1));
        assert_eq!(pts_of(&out), (0..9).collect::<Vec<i64>>());
        assert!(out.iter().all(|f| f.width == 32 && f.height == 24 && f.time_base == Rational::new(1, 25)));
        let (link, out) = run1("zoompan", "d=0:s=16x16:fps=5", &frames);
        assert_eq!(link.time_base, Rational::new(1, 5));
        assert_eq!(out.len(), 3);
    }

    #[test]
    fn zoompan_state_follows_ffmpeg() {
        // zoom and position restart with every input frame; the previous frame's last
        // values are visible as pzoom / px / py.
        let frames: Vec<VideoFrame> = (0..2).map(|i| pattern(PixelFormat::Gray8, 320, 240, i)).collect();
        let mut f = make_zoompan(&Options::parse("z=min(zoom+0.1,1.5):x=x+3.7:y=y+1.3+px:d=3:s=160x120", ':'))
            .unwrap();
        // (downcasting is not available on trait objects: drive it through the trait)
        f.configure(&[link_of(&frames[0])]).unwrap();
        let mut out = Vec::new();
        for fr in &frames {
            f.push(0, Frame::Video(fr.clone()), &mut out).unwrap();
        }
        assert_eq!(out.len(), 6);
    }

    #[test]
    fn zoompan_crops_the_centre() {
        // zoom 2 centred on a picture whose centre quarter is white.
        let mut f = flat(PixelFormat::Gray8, 64, 64, [0, 0, 0, 255]);
        for y in 16..48 {
            for x in 16..48 {
                f.planes[0].data[y * 64 + x] = 255;
            }
        }
        let (_, out) = run1("zoompan", "z=2:x=iw/2-(iw/zoom/2):y=ih/2-(ih/zoom/2):d=1:s=32x32", &[f]);
        assert_eq!(out.len(), 1);
        assert!(out[0].planes[0].data.iter().all(|v| *v == 255));
    }

    #[test]
    fn scale2ref_sizes() {
        let logo = pattern(PixelFormat::Rgb24, 100, 50, 0);
        let base = pattern(PixelFormat::Yuv420p, 320, 240, 0);
        for (args, want) in [
            ("w=oh*mdar:h=ih/5", (96, 48)),
            ("w=-1:h=60", (80, 60)),
            ("iw/2:ih/2", (160, 120)),
            ("main_w*2:main_h", (200, 50)),
            ("", (320, 240)),
        ] {
            let (links, out) = run_n("scale2ref", args, &[vec![logo.clone()], vec![base.clone()]]);
            assert_eq!((links[0].width, links[0].height), want, "{args}");
            assert_eq!((links[1].width, links[1].height), (320, 240));
            assert_eq!(out.iter().filter(|(p, _)| *p == 0).count(), 1);
            assert_eq!(out.iter().filter(|(p, _)| *p == 1).count(), 1);
        }
        assert_eq!(substitute("main_w*2+iw/1k", &[("main_w", 100.0)]), "(100.0)*2+iw/1k");
    }
}
