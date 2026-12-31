//! The `scale` filter.
use crate::resample::{PlaneScaler, Positions};
use crate::util::{self, get};
use fffmpeg_core::expr::Expr;
use fffmpeg_core::rational::mul_div;
use fffmpeg_core::sws::{self, Kernel};
use fffmpeg_core::{
    ColorInfo, ColorMatrix, ColorRange, Error, Filter, FilterOutput, Frame, LinkInfo, MediaType, Options, PixelFormat,
    PixelKind, Rational, Result, VideoFrame,
};

const VARS: &[&str] = &[
    "in_w", "iw", "in_h", "ih", "out_w", "ow", "out_h", "oh", "a", "sar", "dar", "hsub", "vsub", "ohsub", "ovsub", "n",
    "t", "pos", "ref_w", "rw", "ref_h", "rh", "ref_a", "ref_sar", "rsar", "ref_dar", "rdar",
];

/// Does an expression ask for the size of a second input (`scale=rw:rh`)?
fn names_reference(expr: &str) -> bool {
    expr.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .any(|w| w.starts_with("ref_") || matches!(w, "rw" | "rh" | "rsar" | "rdar"))
}

/// Formats the scaler handles natively.
pub fn scale_formats() -> Vec<PixelFormat> {
    PixelFormat::ALL
        .iter()
        .copied()
        .filter(|f| {
            matches!(
                f.desc().kind,
                PixelKind::PlanarYuv | PixelKind::Gray | PixelKind::PackedRgb | PixelKind::PlanarRgb
            ) && !matches!(f, PixelFormat::Rgb8 | PixelFormat::Bgr8)
        })
        .collect()
}

/// Evaluate the `w` / `h` expressions for an input link (ffmpeg semantics; the results
/// may still be zero or negative — see [`adjust_dims`]).
pub fn eval_size(wexpr: &str, hexpr: &str, inp: &LinkInfo, reference: Option<&LinkInfo>) -> Result<(i64, i64)> {
    let (hs, vs) = util::chroma_shifts(inp.pix_fmt);
    let sar = util::sar_or_one(inp.sar).as_f64();
    let a = inp.width as f64 / inp.height.max(1) as f64;
    let (rw, rh, rsar) = reference.map_or((f64::NAN, f64::NAN, f64::NAN), |r| {
        (r.width as f64, r.height as f64, util::sar_or_one(r.sar).as_f64())
    });
    let mut v = [
        inp.width as f64,
        inp.width as f64,
        inp.height as f64,
        inp.height as f64,
        f64::NAN,
        f64::NAN,
        f64::NAN,
        f64::NAN,
        a,
        sar,
        a * sar,
        (1u32 << hs) as f64,
        (1u32 << vs) as f64,
        (1u32 << hs) as f64,
        (1u32 << vs) as f64,
        0.0,
        0.0,
        f64::NAN,
        rw,
        rw,
        rh,
        rh,
        rw / rh,
        rsar,
        rsar,
        rw / rh * rsar,
        rw / rh * rsar,
    ];
    let we = Expr::parse(wexpr, VARS)?;
    let he = Expr::parse(hexpr, VARS)?;
    let w0 = we.eval(&v);
    let to_dim = |r: f64, input: usize| -> i64 {
        if r.is_nan() || r.trunc() == 0.0 {
            input as i64
        } else {
            r.trunc().clamp(-1e9, 1e9) as i64
        }
    };
    let w_first = to_dim(w0, inp.width);
    v[4] = w_first as f64;
    v[5] = w_first as f64;
    let h0 = he.eval(&v);
    if h0.is_nan() {
        return Err(Error::arg(format!("scale: cannot evaluate height expression '{hexpr}'")));
    }
    let h = to_dim(h0, inp.height);
    v[6] = h as f64;
    v[7] = h as f64;
    let w1 = we.eval(&v);
    if w1.is_nan() {
        return Err(Error::arg(format!("scale: cannot evaluate width expression '{wexpr}'")));
    }
    Ok((to_dim(w1, inp.width), h))
}

/// Resolve `-1` / `-n` (keep aspect, divisible by n) and `force_original_aspect_ratio`.
pub fn adjust_dims(
    mut w: i64,
    mut h: i64,
    iw: usize,
    ih: usize,
    force_oar: u8,
    divisible: i64,
) -> Result<(usize, usize)> {
    let (iw, ih) = (iw.max(1) as i64, ih.max(1) as i64);
    let fw = if w < -1 { -w } else { 1 };
    let fh = if h < -1 { -h } else { 1 };
    if w < 0 && h < 0 {
        w = iw;
        h = ih;
    }
    if w < 0 {
        w = mul_div(h, iw, ih * fw) * fw;
    }
    if h < 0 {
        h = mul_div(w, ih, iw * fh) * fh;
    }
    if force_oar != 0 {
        let tmp_w = mul_div(h, iw, ih);
        let tmp_h = mul_div(w, ih, iw);
        let d = divisible.max(1);
        if force_oar == 1 {
            w = w.min(tmp_w);
            h = h.min(tmp_h);
            if d > 1 {
                w = w / d * d;
                h = h / d * d;
            }
        } else {
            w = w.max(tmp_w);
            h = h.max(tmp_h);
            if d > 1 {
                w = (w + d - 1) / d * d;
                h = (h + d - 1) / d * d;
            }
        }
    }
    util::check_dims(w, h, "scale")
}

fn parse_flags(s: &str) -> Result<(Kernel, Option<Kernel>)> {
    let mut kernel = None;
    let mut chroma = None;
    for f in s.split(['+', '|']).map(|f| f.trim()).filter(|f| !f.is_empty()) {
        match f {
            "bicublin" => {
                kernel = Some(Kernel::DEFAULT);
                chroma = Some(Kernel::Bilinear);
            }
            // Quality modifiers: this scaler is always "accurate".
            "accurate_rnd" | "full_chroma_int" | "full_chroma_inp" | "bitexact" | "print_info" | "error_diffusion" => {}
            _ => match Kernel::from_name(f) {
                Some(k) => kernel = Some(k),
                None => return Err(Error::arg(format!("scale: unknown flag '{f}'"))),
            },
        }
    }
    Ok((kernel.unwrap_or(Kernel::DEFAULT), chroma))
}

fn parse_range(o: &Options, key: &str) -> Result<ColorRange> {
    match o.get(key) {
        None => Ok(ColorRange::Unspecified),
        Some("auto") => Ok(ColorRange::Unspecified),
        Some(v) => ColorRange::parse(v).ok_or_else(|| Error::arg(format!("scale: invalid {key} '{v}'"))),
    }
}

fn parse_matrix(o: &Options, key: &str) -> Result<ColorMatrix> {
    match o.get(key) {
        None => Ok(ColorMatrix::Unspecified),
        Some("auto") => Ok(ColorMatrix::Unspecified),
        Some(v) => ColorMatrix::parse(v).ok_or_else(|| Error::arg(format!("scale: invalid {key} '{v}'"))),
    }
}

/// Chroma location (in 1/256 luma pixel units, ffmpeg's `*_chr_pos` convention); -513 = unset.
fn parse_chroma_loc(o: &Options, loc_key: &str, h_key: &str, v_key: &str) -> Result<(i64, i64)> {
    let mut h = util::get_i64(o, &[h_key], -513)?;
    let mut v = util::get_i64(o, &[v_key], -513)?;
    if let Some(l) = o.get(loc_key) {
        let (lh, lv) = match l {
            "auto" | "unknown" | "unspecified" => (-513, -513),
            "left" => (0, 128),
            "center" => (128, 128),
            "topleft" => (0, 0),
            "top" => (128, 0),
            "bottomleft" => (0, 256),
            "bottom" => (128, 256),
            _ => return Err(Error::arg(format!("scale: invalid {loc_key} '{l}'"))),
        };
        if lh != -513 {
            h = lh;
            v = lv;
        }
    }
    Ok((h, v))
}

/// Position of a chroma sample centre inside a chroma sample, for subsampling `sub`.
fn local_pos(pos: i64, sub: u32) -> f64 {
    let mut p = pos;
    if p == -1 || p <= -513 {
        p = (128 << sub) - 128;
    }
    p += 128;
    (p >> sub) as f64 / 256.0
}

/// Input format, size and colorimetry, and the output's colorimetry.
type SwsKey = (PixelFormat, usize, usize, ColorInfo, ColorInfo);

pub struct Scale {
    /// The size expressions name a second input.
    reference: bool,
    /// The first input is over.
    over: bool,
    wexpr: String,
    hexpr: String,
    kernel: Kernel,
    chroma_kernel: Option<Kernel>,
    force_oar: u8,
    divisible: i64,
    reset_sar: bool,
    in_range: ColorRange,
    out_range: ColorRange,
    in_matrix: ColorMatrix,
    out_matrix: ColorMatrix,
    in_chr: (i64, i64),
    out_chr: (i64, i64),
    out_w: usize,
    out_h: usize,
    out_sar: Rational,
    /// Output format negotiated with the graph (`None`: the input's).
    want_fmt: Option<PixelFormat>,
    /// The planar format the planes are scaled into, when it is not the input's.
    mid: Option<PixelFormat>,
    /// `accurate_rnd`: YUV becomes RGB in the scaler even where there is a direct way.
    accurate: bool,
    /// Neither `accurate_rnd` nor `bitexact`: 8-bit planes are rounded as in ffmpeg on this
    /// architecture ([`sws::Params::usual`]).
    usual_rounding: bool,
    /// Every pixel of an RGB output gets a chroma value of its own (`full_chroma_int`).
    full_chroma: bool,
    /// The scaler for 8-bit pictures and what it was built for.
    sws: Option<(SwsKey, sws::Scaler)>,
    /// Scalers for the (format, width, height) they were built for.
    key: Option<(PixelFormat, usize, usize)>,
    scalers: Vec<PlaneScaler>,
    /// Plane buffers of consumed input frames, reused for output frames (no fresh
    /// pages to fault in when shrinking).
    pool: Vec<Vec<u8>>,
}

pub fn make(o: &Options) -> Result<Box<dyn Filter>> {
    let mut wexpr = get(o, &["w", "width"]).unwrap_or("iw").to_string();
    let mut hexpr = get(o, &["h", "height"]).unwrap_or("ih").to_string();
    if let Some(s) = get(o, &["size", "s"]) {
        let (w, h) = util::parse_video_size(s)?;
        wexpr = w.to_string();
        hexpr = h.to_string();
    } else if get(o, &["h", "height"]).is_none() {
        // `scale=hd720` / `scale=640x480`: a size given as the first positional argument.
        if let Ok((w, h)) = util::parse_video_size(&wexpr) {
            wexpr = w.to_string();
            hexpr = h.to_string();
        }
    }
    let flags_text = get(o, &["flags", "sws_flags"]).unwrap_or("bicubic");
    let (kernel, chroma_kernel) = parse_flags(flags_text)?;
    let force_oar = match o.get("force_original_aspect_ratio").map(|s| s.trim()) {
        None | Some("disable") | Some("0") => 0,
        Some("decrease") | Some("1") => 1,
        Some("increase") | Some("2") => 2,
        Some(v) => return Err(Error::arg(format!("scale: invalid force_original_aspect_ratio '{v}'"))),
    };
    let divisible = util::get_i64(o, &["force_divisible_by"], 1)?;
    if !(1..=256).contains(&divisible) {
        return Err(Error::arg("scale: force_divisible_by must be in 1..256"));
    }
    // Validate the expressions early.
    Expr::parse(&wexpr, VARS)?;
    Expr::parse(&hexpr, VARS)?;
    Ok(Box::new(Scale {
        reference: names_reference(&wexpr) || names_reference(&hexpr),
        over: false,
        wexpr,
        hexpr,
        kernel,
        chroma_kernel,
        force_oar,
        divisible,
        reset_sar: util::get_bool(o, &["reset_sar"], false),
        in_range: parse_range(o, "in_range")?,
        out_range: parse_range(o, "out_range")?,
        in_matrix: parse_matrix(o, "in_color_matrix")?,
        out_matrix: parse_matrix(o, "out_color_matrix")?,
        in_chr: parse_chroma_loc(o, "in_chroma_loc", "in_h_chr_pos", "in_v_chr_pos")?,
        out_chr: parse_chroma_loc(o, "out_chroma_loc", "out_h_chr_pos", "out_v_chr_pos")?,
        out_w: 0,
        out_h: 0,
        out_sar: Rational::new(1, 1),
        want_fmt: None,
        mid: None,
        accurate: flags_text.split(['+', '|']).any(|f| f.trim() == "accurate_rnd"),
        usual_rounding: !flags_text.split(['+', '|']).any(|f| matches!(f.trim(), "accurate_rnd" | "bitexact")),
        full_chroma: flags_text.split(['+', '|']).any(|f| f.trim() == "full_chroma_int"),
        sws: None,
        key: None,
        scalers: Vec::new(),
        pool: Vec::new(),
    }))
}

/// The planar YUV format of `like`'s family (depth, alpha, full-range `yuvj`) with the
/// given chroma subsampling.
fn yuv_sibling(like: PixelFormat, log2_cw: u8, log2_ch: u8) -> Option<PixelFormat> {
    let d = like.desc();
    let j = like.name().starts_with("yuvj");
    PixelFormat::ALL.iter().copied().find(|f| {
        let e = f.desc();
        e.kind == PixelKind::PlanarYuv
            && e.depth == d.depth
            && e.alpha == d.alpha
            && e.planes == d.planes
            && e.log2_cw == log2_cw
            && e.log2_ch == log2_ch
            && f.name().starts_with("yuvj") == j
    })
}

/// The format a picture is scaled into on its way to `want`: `want` itself where the
/// 8-bit scaler converts in the same pass, or where both are planar YUV of one family.
fn mid_format(input: PixelFormat, want: PixelFormat) -> Option<PixelFormat> {
    // a palette is made of RGB with one byte per pixel, in a last step
    let want = if want == PixelFormat::Pal8 { PixelFormat::Bgr8 } else { want };
    let (i, w) = (input.desc(), want.desc());
    if input != want && sws::Scaler::supports(input, want) {
        return Some(want);
    }
    if i.kind != PixelKind::PlanarYuv || input == want {
        return None;
    }
    match w.kind {
        PixelKind::PlanarYuv => (yuv_sibling(input, w.log2_cw, w.log2_ch) == Some(want)).then_some(want),
        _ => None,
    }
}

impl Scale {
    /// The colour that the samples of the input are taken to have. (What RGB and gray remember of
    /// the YUV before is not for the options to change.)
    fn in_color(&self, fmt: PixelFormat, own: ColorInfo) -> ColorInfo {
        let mut c = own;
        if fmt.is_yuv() {
            if self.in_range != ColorRange::Unspecified {
                c.range = self.in_range;
            }
            if self.in_matrix != ColorMatrix::Unspecified {
                c.matrix = self.in_matrix;
            }
        }
        c
    }

    /// The colour of the samples made of an input that says `own`: in the range that the input
    /// is taken to have, but in the matrix that it says.
    fn out_color(&self, fmt: PixelFormat, own: ColorInfo) -> ColorInfo {
        self.tag(ColorInfo { range: self.in_color(fmt, own).range, ..own })
    }

    /// What the output says of its colour: the options for the input do not count.
    fn tag(&self, own: ColorInfo) -> ColorInfo {
        let mut c = own;
        if self.out_range != ColorRange::Unspecified {
            c.range = self.out_range;
        }
        if self.out_matrix != ColorMatrix::Unspecified {
            c.matrix = self.out_matrix;
        }
        c
    }

    fn build(&mut self, fmt: PixelFormat, sw: usize, sh: usize) {
        let d = fmt.desc();
        let (dw, dh) = (self.out_w, self.out_h);
        let out_fmt = self.mid.unwrap_or(fmt);
        let od = out_fmt.desc();
        self.scalers.clear();
        match d.kind {
            PixelKind::PlanarYuv | PixelKind::PlanarRgb => {
                for p in 0..d.planes as usize {
                    let chroma = d.kind == PixelKind::PlanarYuv && (p == 1 || p == 2);
                    let kernel = if chroma { self.chroma_kernel.unwrap_or(self.kernel) } else { self.kernel };
                    let pos: Positions = if chroma {
                        (
                            local_pos(self.in_chr.0, d.log2_cw as u32),
                            local_pos(self.out_chr.0, od.log2_cw as u32),
                            local_pos(self.in_chr.1, d.log2_ch as u32),
                            local_pos(self.out_chr.1, od.log2_ch as u32),
                        )
                    } else {
                        crate::resample::CENTERED
                    };
                    self.scalers.push(PlaneScaler::new(
                        fmt.plane_width(p, sw),
                        fmt.plane_height(p, sh),
                        out_fmt.plane_width(p, dw),
                        out_fmt.plane_height(p, dh),
                        1,
                        kernel.into(),
                        pos,
                    ));
                }
            }
            _ => {
                self.scalers.push(PlaneScaler::new(
                    sw,
                    sh,
                    dw,
                    dh,
                    // samples per pixel, with the unused one of bgr0
                    (d.bpp as usize).div_ceil(8) / fmt.bytes_per_sample(),
                    self.kernel.into(),
                    crate::resample::CENTERED,
                ));
            }
        }
        self.key = Some((fmt, sw, sh));
    }

    /// Whether the options ask for another conversion than the usual one of the same size.
    fn own_filter(&self) -> bool {
        let usual = sws::Params::default();
        (self.kernel, self.chroma_kernel, self.full_chroma) != (usual.kernel, usual.chroma_kernel, usual.full_chroma)
            || self.accurate
            || !self.usual_rounding
            || (self.in_chr, self.out_chr) != (usual.src_chroma, usual.dst_chroma)
    }

    /// Scale (and convert) an 8-bit picture the way swscale does. `None`: the formats or
    /// the geometry are outside of what [`sws`] covers.
    fn scale_exact(&mut self, src: &VideoFrame, target: ColorInfo) -> Option<VideoFrame> {
        let fmt = self.mid.unwrap_or(src.format);
        if !sws::Scaler::supports(src.format, fmt) {
            return None;
        }
        // another matrix is applied afterwards, in floating point
        let mut color = target;
        if src.format.is_yuv() {
            color.matrix = src.color.matrix;
        }
        let key = (src.format, src.width, src.height, src.color, color);
        if self.sws.as_ref().is_none_or(|(k, _)| *k != key) {
            let params = sws::Params {
                kernel: self.kernel,
                chroma_kernel: self.chroma_kernel,
                src_chroma: self.in_chr,
                dst_chroma: self.out_chr,
                full_chroma: self.full_chroma,
                high_halves: self.usual_rounding && sws::Params::usual().high_halves,
            };
            let from = (src.format, src.width, src.height, src.color);
            self.sws = Some((key, sws::Scaler::new(from, (fmt, self.out_w, self.out_h, color), &params)?));
        }
        let (_, scaler) = self.sws.as_ref()?;
        let mut dst = util::frame_for_overwrite(fmt, self.out_w, self.out_h, &mut self.pool);
        dst.copy_props(src);
        dst.color = color;
        scaler.run(src, &mut dst).then_some(dst)
    }

    /// One step of a change of matrix: `src` in another format, size and colour.
    fn step(&mut self, src: &VideoFrame, fmt: PixelFormat, w: usize, h: usize, to: ColorInfo) -> Result<VideoFrame> {
        if (src.width, src.height) == (w, h) {
            return fffmpeg_core::pixconv::convert_with(src, fmt, to);
        }
        let params = sws::Params {
            kernel: self.kernel,
            chroma_kernel: self.chroma_kernel,
            src_chroma: self.in_chr,
            dst_chroma: self.out_chr,
            full_chroma: self.full_chroma,
            high_halves: self.usual_rounding && sws::Params::usual().high_halves,
        };
        let scaler = sws::Scaler::new((src.format, src.width, src.height, src.color), (fmt, w, h, to), &params)
            .ok_or_else(|| Error::unsupported("scale: this change of colour matrix"))?;
        let mut dst = util::frame_for_overwrite(fmt, w, h, &mut self.pool);
        dst.copy_props(src);
        dst.color = to;
        if !scaler.run(src, &mut dst) {
            return Err(Error::invalid("scale: frame does not match the configured scaler"));
        }
        Ok(dst)
    }

    /// Another YCbCr matrix: through RGB, at the smaller of the two sizes, as swscale does.
    fn change_matrix(&mut self, src: &VideoFrame, fmt: PixelFormat, target: ColorInfo) -> Result<VideoFrame> {
        let (w, h) = (self.out_w, self.out_h);
        let (tw, th) = if src.width * src.height > w * h { (w, h) } else { (src.width, src.height) };
        let mut rgb = self.step(src, PixelFormat::Bgr24, tw, th, src.color)?;
        // (or it would remember the matrix that it came from)
        rgb.color = target;
        self.step(&rgb, fmt, w, h, target)
    }

    fn scale_frame(&mut self, src: &VideoFrame, target: ColorInfo) -> Result<VideoFrame> {
        util::check_frame(src, "scale")?;
        if let Some(dst) = self.scale_exact(src, target) {
            return Ok(dst);
        }
        if !scale_formats().contains(&src.format) {
            return Err(Error::unsupported(format!("scale: pixel format {} must be converted first", src.format)));
        }
        if self.key != Some((src.format, src.width, src.height)) {
            self.build(src.format, src.width, src.height);
        }
        // Every scaler writes all rows of its plane (checked below), so the output
        // needs no initialisation.
        let mut dst = util::frame_for_overwrite(self.mid.unwrap_or(src.format), self.out_w, self.out_h, &mut self.pool);
        dst.copy_props(src);
        dst.color = src.color;
        let dst_planes = dst.planes.len();
        let wide = src.format.bytes_per_sample() == 2;
        let maxv = (1u32 << src.format.desc().depth) - 1;
        let jobs: Vec<crate::resample::Job<'_>> = self
            .scalers
            .iter()
            .zip(src.planes.iter())
            .zip(dst.planes.iter_mut())
            .map(|((scaler, sp), dp)| crate::resample::Job {
                scaler,
                src: &sp.data,
                sstride: sp.stride,
                dst: &mut dp.data,
                dstride: dp.stride,
                maxv: if wide { maxv } else { 0 },
            })
            .collect();
        if jobs.len() != dst_planes || !jobs.iter().all(|j| j.covers_plane()) {
            return Err(Error::invalid("scale: frame does not match the configured scalers"));
        }
        crate::resample::run_jobs(jobs);
        Ok(dst)
    }
}

impl Filter for Scale {
    fn inputs(&self) -> Vec<MediaType> {
        // the second input, if there is one, only says how large it is
        vec![MediaType::Video; 1 + self.reference as usize]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video]
    }
    fn accepted_pix_fmts(&self, pad: usize) -> Option<Vec<PixelFormat>> {
        (pad == 0).then(scale_formats)
    }
    fn negotiate_output_pix_fmt(&mut self, input: PixelFormat, want: PixelFormat) -> bool {
        self.want_fmt = mid_format(input, want).map(|_| want);
        self.want_fmt.is_some()
    }
    fn negotiate_full_range(&mut self) {
        if self.out_range == ColorRange::Unspecified {
            self.out_range = ColorRange::Full;
        }
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let inp = inputs.first().ok_or_else(|| Error::arg("scale: missing input"))?;
        if inp.width == 0 || inp.height == 0 {
            return Err(Error::arg("scale: input has no size"));
        }
        let (w, h) = eval_size(&self.wexpr, &self.hexpr, inp, inputs.get(1))?;
        let (w, h) = adjust_dims(w, h, inp.width, inp.height, self.force_oar, self.divisible)?;
        self.out_w = w;
        self.out_h = h;
        self.out_sar = if self.reset_sar {
            Rational::new(1, 1)
        } else if inp.sar.num > 0 && inp.sar.den > 0 {
            util::reduce_rational(
                Rational::new((h * inp.width) as i64, (w * inp.height) as i64).reduced().mul(inp.sar.reduced()),
            )
        } else {
            inp.sar
        };
        self.key = None;
        let mut out = inp.clone();
        // one pass to the format wanted further down, when the picture is resized at all
        self.mid = None;
        if let Some(want) = self.want_fmt {
            // (a change of the range alone runs through the scaler, too)
            let from = self.in_color(inp.pix_fmt, inp.color);
            let to = self.out_color(inp.pix_fmt, inp.color);
            let range = (inp.pix_fmt.is_yuv()
                && (to.is_full() != from.is_full() || to.matrix.coefficients() != from.matrix.coefficients()))
                || (inp.pix_fmt.is_gray() && want.is_yuv() && self.out_range == ColorRange::Full)
                || (inp.pix_fmt.is_rgb()
                    && want.is_yuv()
                    && (self.out_range, self.out_matrix) != (ColorRange::Unspecified, ColorMatrix::Unspecified));
            if (w, h) != (inp.width, inp.height) || range || self.own_filter() {
                self.mid = mid_format(inp.pix_fmt, want);
                if self.mid.is_some() {
                    out.pix_fmt = want;
                }
            }
        }
        out.width = w;
        out.height = h;
        out.sar = self.out_sar;
        out.color = self.tag(inp.color);
        Ok(vec![out])
    }
    fn input_eof(&mut self, pad: usize, _out: &mut FilterOutput) -> Result<()> {
        self.over |= pad == 0;
        Ok(())
    }
    fn is_done(&self) -> bool {
        self.reference && self.over
    }
    fn push(&mut self, pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        if pad > 0 {
            return Ok(());
        }
        let mut src = frame.into_video()?;
        if self.out_w == 0 {
            return Err(Error::invalid("scale: not configured"));
        }
        let tag = self.tag(src.color);
        let target = self.out_color(src.format, src.color);
        src.color = self.in_color(src.format, src.color);
        let same_size = src.width == self.out_w && src.height == self.out_h;
        let fmt = self.mid.unwrap_or(src.format);
        // (gray has the luma of BT.601)
        let to = if fmt.is_gray() { ColorMatrix::Unspecified } else { target.matrix };
        let mut dst = if !fmt.is_rgb()
            && src.format.is_yuv()
            && to.coefficients() != src.color.matrix.coefficients()
            && sws::Scaler::supports(src.format, fmt)
        {
            self.change_matrix(&src, fmt, target)?
        } else if same_size {
            match self.mid {
                Some(want) if want != src.format => {
                    let filtered = self.accurate && src.format.is_yuv() && want.is_rgb()
                        || fffmpeg_core::pixconv::takes_scaler(&src, want, &target);
                    // (error diffusion goes on from picture to picture)
                    let small = matches!(want, PixelFormat::Rgb8 | PixelFormat::Bgr8);
                    let own = if small {
                        let doubled = if self.accurate { None } else { fffmpeg_core::pixconv::for_small_rgb(&src) };
                        self.scale_exact(doubled.as_ref().unwrap_or(&src), target)
                    } else if filtered && self.own_filter() {
                        self.scale_exact(&src, target)
                    } else {
                        None
                    };
                    match own {
                        Some(dst) => dst,
                        None => fffmpeg_core::pixconv::convert_with(&src, want, target)?,
                    }
                }
                _ => src,
            }
        } else {
            let dst = self.scale_frame(&src, target)?;
            // Input planes that are large enough serve as output planes of the next frame.
            let wanted: Vec<usize> = dst.planes.iter().map(|p| p.data.len()).collect();
            util::recycle_frame(src, &mut self.pool, &wanted);
            dst
        };
        if target != dst.color {
            let needs_convert = dst.format.is_yuv()
                && (target.is_full() != dst.color.is_full()
                    || target.matrix.coefficients() != dst.color.matrix.coefficients());
            if needs_convert {
                dst = fffmpeg_core::pixconv::convert_with(&dst, dst.format, target)?;
            }
            dst.color = target;
        }
        dst.color = tag;
        if let Some(want) = self.want_fmt {
            if self.mid.is_some() && dst.format != want {
                let mut conv = fffmpeg_core::pixconv::convert(&dst, want)?;
                conv.copy_props(&dst);
                dst = conv;
            }
        }
        if !same_size {
            dst.chroma_loc = 0;
        }
        dst.sar = self.out_sar;
        out.push((0, Frame::Video(dst)));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    fn link(w: usize, h: usize) -> LinkInfo {
        LinkInfo::video(w, h, PixelFormat::Yuv420p, Rational::new(25, 1), Rational::new(1, 25))
    }

    fn out_size(args: &str, w: usize, h: usize) -> (usize, usize) {
        let mut f = reg().make_filter("scale", args).unwrap();
        let o = f.configure(&[link(w, h)]).unwrap();
        (o[0].width, o[0].height)
    }

    #[test]
    fn size_expressions() {
        assert_eq!(out_size("640:480", 1920, 1080), (640, 480));
        assert_eq!(out_size("iw/2:ih/2", 1920, 1080), (960, 540));
        assert_eq!(out_size("w=iw/2:h=-1", 1920, 1080), (960, 540));
        assert_eq!(out_size("-1:720", 1920, 1080), (1280, 720));
        assert_eq!(out_size("1280:-2", 1920, 1080), (1280, 720));
        assert_eq!(out_size("853:-2", 1920, 1080), (853, 480));
        assert_eq!(out_size("-2:481", 1920, 1080), (856, 481));
        assert_eq!(out_size("-16:480", 1920, 1080), (848, 480));
        assert_eq!(out_size("0:0", 1920, 1080), (1920, 1080));
        assert_eq!(out_size("-1:-1", 1920, 1080), (1920, 1080));
        assert_eq!(out_size("hd720", 1920, 1080), (1280, 720));
        assert_eq!(out_size("s=vga", 1920, 1080), (640, 480));
        assert_eq!(out_size("size=320x200", 1920, 1080), (320, 200));
        assert_eq!(out_size("4k", 1920, 1080), (4096, 2160));
        assert_eq!(out_size("w=oh*a:h=360", 1920, 1080), (640, 360));
        assert_eq!(out_size("ih*dar:ih", 1920, 1080), (1920, 1080));
        assert_eq!(out_size("1280:1280:force_original_aspect_ratio=decrease", 1920, 1080), (1280, 720));
        assert_eq!(out_size("1280:1280:force_original_aspect_ratio=increase", 1920, 1080), (2276, 1280));
        assert_eq!(
            out_size("1000:1000:force_original_aspect_ratio=decrease:force_divisible_by=16", 1920, 1080),
            (992, 560)
        );
        assert_eq!(out_size("trunc(iw/3/2)*2:trunc(ih/3/2)*2", 1000, 700), (332, 232));
        assert!(reg().make_filter("scale", "iw*:10").is_err());
        assert!(reg().make_filter("scale", "10:10:flags=bogus").is_err());
    }

    #[test]
    fn sar_follows_ffmpeg() {
        let mut f = reg().make_filter("scale", "640:640").unwrap();
        let o = f.configure(&[link(1920, 1080)]).unwrap();
        assert_eq!(o[0].sar, Rational::new(16, 9));
        let mut f = reg().make_filter("scale", "640:640:reset_sar=1").unwrap();
        let o = f.configure(&[link(1920, 1080)]).unwrap();
        assert_eq!(o[0].sar, Rational::new(1, 1));
    }

    #[test]
    fn identity_passes_frames_untouched() {
        let src = pattern(PixelFormat::Yuv420p, 64, 48, 3);
        let (_, out) = run1("scale", "iw:ih", &[src.clone()]);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].to_packed_bytes(), src.to_packed_bytes());
        assert_eq!(out[0].pts, src.pts);
    }

    #[test]
    fn every_format_and_kernel_scales() {
        for fmt in scale_formats() {
            for flags in ["neighbor", "bilinear", "bicubic", "area", "lanczos", "spline", "gauss", "sinc", "bicublin"] {
                let src = flat(fmt, 34, 26, [200, 100, 50, 255]);
                let (li, out) = run1("scale", &format!("50:18:flags={flags}+bitexact"), &[src.clone()]);
                assert_eq!((li.width, li.height), (50, 18));
                let o = &out[0];
                assert_eq!((o.width, o.height, o.format), (50, 18, fmt));
                // A flat picture stays flat: compare with a flat picture of the new size.
                let want = flat(fmt, 50, 18, [200, 100, 50, 255]);
                if fmt.is_rgb() && fmt.desc().depth == 16 {
                    // through YUV, as in swscale: these are its values, not the exact ones
                    let px: Vec<u16> = [51393u16, 25706, 12836, 65535][..3 + fmt.desc().alpha as usize].to_vec();
                    let want: Vec<u8> = px.iter().flat_map(|v| v.to_le_bytes()).collect();
                    assert!(o.to_packed_bytes().chunks_exact(want.len()).all(|p| p == want), "{fmt} {flags}");
                    continue;
                }
                if matches!(fmt, PixelFormat::Gbrp12le | PixelFormat::Gbrap12le) {
                    // the same: ffmpeg 8.1.2 makes 802 of a blue of 803, whatever the kernel
                    let px = [1606u16, 802, 3212, 4095];
                    for (plane, v) in o.planes.iter().zip(px) {
                        let row = &plane.data[..2 * 50];
                        assert!(row.as_chunks::<2>().0.iter().all(|p| *p == v.to_le_bytes()), "{fmt} {flags} {v}");
                    }
                    continue;
                }
                assert!(o.to_packed_bytes() == want.to_packed_bytes(), "{fmt} {flags}");
                if fmt.desc().depth == 8 {
                    // (ffmpeg's rounding on x86 loses one here and there with many taps)
                    let (_, out) = run1("scale", &format!("50:18:flags={flags}"), &[src]);
                    let near = |(a, b): (&u8, &u8)| a.abs_diff(*b) <= 1;
                    let (o, want) = (out[0].to_packed_bytes(), want.to_packed_bytes());
                    assert!(o.iter().zip(&want).all(near), "{fmt} {flags}, usual rounding");
                }
            }
        }
    }

    #[test]
    fn downscale_preserves_mean() {
        let src = pattern(PixelFormat::Yuv444p, 256, 256, 0);
        let (_, out) = run1("scale", "64:64:flags=area", &[src.clone()]);
        let mean =
            |f: &VideoFrame| f.planes[0].data.iter().map(|v| *v as f64).sum::<f64>() / f.planes[0].data.len() as f64;
        assert!((mean(&src) - mean(&out[0])).abs() < 0.6);
    }

    #[test]
    fn range_conversion() {
        let mut src = flat(PixelFormat::Yuv420p, 16, 16, [0, 0, 0, 255]);
        src.color.range = ColorRange::Limited;
        let (li, out) = run1("scale", "8:8:out_range=pc", &[src]);
        assert_eq!(li.color.range, ColorRange::Full);
        assert_eq!(out[0].color.range, ColorRange::Full);
        assert_eq!(out[0].planes[0].data[0], 0);
        assert_eq!(out[0].planes[1].data[0], 128);
    }

    #[test]
    fn converts_in_one_pass_when_asked() {
        // a picture whose chroma has detail at the output's resolution: left half one
        // colour, right half another, in 4:2:0 at 64x32, scaled to 32x16
        let mut src = VideoFrame::new(PixelFormat::Yuv420p, 64, 32);
        src.planes[0].data.fill(128);
        let stride = src.planes[1].stride;
        for y in 0..16 {
            for x in 0..32 {
                src.planes[1].data[y * stride + x] = if x < 16 { 60 } else { 200 };
            }
        }
        src.planes[2].data.fill(128);
        let run = |want: Option<PixelFormat>| {
            let mut f = make(&fffmpeg_core::registry::parse_filter_args("32:16", &["w", "h"])).unwrap();
            let accepted = want.map(|w| f.negotiate_output_pix_fmt(PixelFormat::Yuv420p, w));
            let out = f.configure(&[link(64, 32)]).unwrap();
            let mut o = Vec::new();
            f.push(0, Frame::Video(src.clone()), &mut o).unwrap();
            let Some((_, Frame::Video(v))) = o.pop() else { panic!("no frame") };
            assert_eq!(v.format, out[0].pix_fmt);
            (accepted, v)
        };
        let (_, plain) = run(None);
        assert_eq!(plain.format, PixelFormat::Yuv420p);
        let (ok, full) = run(Some(PixelFormat::Yuv444p));
        assert_eq!(ok, Some(true));
        assert_eq!(full.format, PixelFormat::Yuv444p);
        // full-size chroma: 32 samples a row, with the edge between samples 15 and 16
        let row = full.planes[1].row(8);
        assert!(row[13] < 70 && row[18] > 190, "{:?}", &row[..32]);
        let (ok, rgb) = run(Some(PixelFormat::Rgb24));
        assert_eq!(ok, Some(true));
        assert_eq!((rgb.format, rgb.width, rgb.height), (PixelFormat::Rgb24, 32, 16));
        // nothing to negotiate for formats the scaler cannot reach in one pass
        let (ok, v) = run(Some(PixelFormat::MonoBlack));
        assert_eq!(ok, Some(false));
        assert_eq!(v.format, PixelFormat::Yuv420p);
        // and no conversion when the size stays
        let mut f = make(&fffmpeg_core::registry::parse_filter_args("64:32", &["w", "h"])).unwrap();
        assert!(f.negotiate_output_pix_fmt(PixelFormat::Yuv420p, PixelFormat::Rgb24));
        assert_eq!(f.configure(&[link(64, 32)]).unwrap()[0].pix_fmt, PixelFormat::Yuv420p);
    }

    #[test]
    fn timestamps_preserved() {
        let frames: Vec<VideoFrame> = (0..5).map(|i| pattern(PixelFormat::Rgb24, 20, 10, i)).collect();
        let (_, out) = run1("scale", "40:20", &frames);
        assert_eq!(out.iter().map(|f| f.pts.unwrap()).collect::<Vec<_>>(), vec![0, 1, 2, 3, 4]);
    }
    /// Output frames built in recycled input buffers (or in memory that was never
    /// zeroed) are complete: a stream gives the same pictures as single frames.
    #[test]
    fn recycled_buffers_are_fully_overwritten() {
        for fmt in [PixelFormat::Yuv420p, PixelFormat::Yuv444p, PixelFormat::Rgb24, PixelFormat::Yuv420p10le] {
            for args in ["128:72", "96:54:flags=lanczos", "384:216", "100:75"] {
                let frames: Vec<VideoFrame> = (0..4).map(|i| pattern(fmt, 192, 108, i * 3)).collect();
                let (_, stream) = run1("scale", args, &frames);
                assert_eq!(stream.len(), frames.len());
                for (f, got) in frames.iter().zip(&stream) {
                    let (_, alone) = run1("scale", args, std::slice::from_ref(f));
                    assert!(got.to_packed_bytes() == alone[0].to_packed_bytes(), "{fmt} {args}");
                    for (p, pl) in got.planes.iter().enumerate() {
                        assert_eq!(pl.stride, fmt.plane_row_bytes(p, got.width));
                        assert_eq!(pl.data.len(), pl.stride * fmt.plane_height(p, got.height));
                    }
                }
            }
        }
    }
}
