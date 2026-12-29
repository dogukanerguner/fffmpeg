//! Geometry and format filters: crop, pad, hflip, vflip, transpose, rotate, setsar,
//! setdar, format, noformat, null, copy.
use crate::color::parse_color;
use crate::util::{self, get, plane_infos, Fill};
use fffmpeg_core::expr::Expr;
use fffmpeg_core::{
    ColorInfo, ColorRange, Error, Filter, FilterOutput, Frame, LinkInfo, MediaType, Options, PixelFormat, PixelKind,
    Rational, Result, VideoFrame,
};
use rayon::prelude::*;

/// Planes smaller than this are processed on the calling thread.
const PAR_BYTES: usize = 128 * 1024;

macro_rules! one_in_one_out {
    () => {
        fn inputs(&self) -> Vec<MediaType> {
            vec![MediaType::Video]
        }
        fn outputs(&self) -> Vec<MediaType> {
            vec![MediaType::Video]
        }
    };
}
pub(crate) use one_in_one_out;

fn first_input<'a>(inputs: &'a [LinkInfo], what: &str) -> Result<&'a LinkInfo> {
    let l = inputs.first().ok_or_else(|| Error::arg(format!("{what}: missing input")))?;
    if l.width == 0 || l.height == 0 {
        return Err(Error::arg(format!("{what}: input has no size")));
    }
    Ok(l)
}

fn to_int(v: f64) -> i64 {
    if v.is_nan() {
        0
    } else {
        v.trunc().clamp(-1e9, 1e9) as i64
    }
}

// ------------------------------------------------------------------ crop

const CROP_VARS: &[&str] = &[
    "in_w", "iw", "in_h", "ih", "out_w", "ow", "out_h", "oh", "a", "sar", "dar", "hsub", "vsub", "x", "y", "n", "pos",
    "t",
];

pub struct Crop {
    wexpr: Expr,
    hexpr: Expr,
    xexpr: Expr,
    yexpr: Expr,
    keep_aspect: bool,
    exact: bool,
    vars: [f64; 18],
    w: usize,
    h: usize,
    in_w: usize,
    in_h: usize,
    hmask: i64,
    vmask: i64,
    out_sar: Rational,
    n: u64,
}

pub fn make_crop(o: &Options) -> Result<Box<dyn Filter>> {
    let p = |names: &[&str], def: &str| Expr::parse(get(o, names).unwrap_or(def), CROP_VARS);
    Ok(Box::new(Crop {
        wexpr: p(&["w", "out_w"], "iw")?,
        hexpr: p(&["h", "out_h"], "ih")?,
        xexpr: p(&["x"], "(in_w-out_w)/2")?,
        yexpr: p(&["y"], "(in_h-out_h)/2")?,
        keep_aspect: util::get_bool(o, &["keep_aspect"], false),
        exact: util::get_bool(o, &["exact"], false),
        vars: [f64::NAN; 18],
        w: 0,
        h: 0,
        in_w: 0,
        in_h: 0,
        hmask: 0,
        vmask: 0,
        out_sar: Rational::new(1, 1),
        n: 0,
    }))
}

impl Filter for Crop {
    one_in_one_out!();
    fn accepted_pix_fmts(&self, _pad: usize) -> Option<Vec<PixelFormat>> {
        Some(util::byte_formats())
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let inp = first_input(inputs, "crop")?;
        let (hs, vs) = util::chroma_shifts(inp.pix_fmt);
        let sar = util::sar_or_one(inp.sar);
        let a = inp.width as f64 / inp.height as f64;
        let v = &mut self.vars;
        *v = [f64::NAN; 18];
        v[0] = inp.width as f64;
        v[1] = v[0];
        v[2] = inp.height as f64;
        v[3] = v[2];
        v[8] = a;
        v[9] = sar.as_f64();
        v[10] = a * sar.as_f64();
        v[11] = (1u32 << hs) as f64;
        v[12] = (1u32 << vs) as f64;
        v[15] = 0.0;
        v[17] = 0.0;
        let w0 = self.wexpr.eval(v);
        v[4] = w0;
        v[5] = w0;
        let h0 = self.hexpr.eval(v);
        v[6] = h0;
        v[7] = h0;
        let w1 = self.wexpr.eval(v);
        if !w1.is_finite() || !h0.is_finite() {
            return Err(Error::arg("crop: cannot evaluate the output size"));
        }
        let (mut w, mut h) = (to_int(w1), to_int(h0));
        // Packed 4:2:2 can only be cut on pixel pairs.
        let packed = inp.pix_fmt.desc().kind == PixelKind::PackedYuv;
        self.hmask = if self.exact && !packed { !0 } else { !((1i64 << hs) - 1) };
        self.vmask = if self.exact { !0 } else { !((1i64 << vs) - 1) };
        w &= self.hmask;
        h &= self.vmask;
        if w <= 0 || h <= 0 || w > inp.width as i64 || h > inp.height as i64 {
            return Err(Error::arg(format!(
                "crop: invalid too big or non positive size for width '{w}' or height '{h}' (input {}x{})",
                inp.width, inp.height
            )));
        }
        self.w = w as usize;
        self.h = h as usize;
        self.in_w = inp.width;
        self.in_h = inp.height;
        v[4] = w as f64;
        v[5] = w as f64;
        v[6] = h as f64;
        v[7] = h as f64;
        self.out_sar = if self.keep_aspect {
            let dar = Rational::new(inp.width as i64, inp.height as i64).reduced().mul(sar.reduced());
            util::reduce_rational(Rational::new(dar.num * h, dar.den * w))
        } else {
            inp.sar
        };
        self.n = 0;
        let mut out = inp.clone();
        out.width = self.w;
        out.height = self.h;
        out.sar = self.out_sar;
        Ok(vec![out])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let f = frame.into_video()?;
        util::check_frame(&f, "crop")?;
        if f.width != self.in_w || f.height != self.in_h || self.w == 0 {
            return Err(Error::invalid("crop: frame size differs from the configured input"));
        }
        if !util::byte_formats().contains(&f.format) {
            return Err(Error::unsupported(format!("crop: unsupported pixel format {}", f.format)));
        }
        let v = &mut self.vars;
        v[15] = self.n as f64;
        v[17] = util::frame_time(&f);
        v[13] = f64::NAN;
        v[14] = f64::NAN;
        v[13] = self.xexpr.eval(v);
        v[14] = self.yexpr.eval(v);
        v[13] = self.xexpr.eval(v);
        self.n += 1;
        // The position is rounded to the nearest integer, ties to even (measured:
        // y=0.5 -> 0, 1.5 -> 2, 2.5 -> 2), before the chroma alignment mask.
        let x = (to_int(v[13].round_ties_even()).clamp(0, (self.in_w - self.w) as i64)) & self.hmask;
        let y = (to_int(v[14].round_ties_even()).clamp(0, (self.in_h - self.h) as i64)) & self.vmask;
        let mut f = f;
        let (x, y) = (x as usize, y as usize);
        // Cropping in place avoids a fresh picture (and its page faults); a copy is
        // only made when the result is so small that keeping the big buffers alive
        // downstream would waste memory.
        let keep = self.w * self.h * 4 >= f.width * f.height;
        let mut o = if self.w == f.width && self.h == f.height {
            f
        } else if keep && util::crop_in_place(&mut f, x, y, self.w, self.h) {
            f
        } else {
            util::crop_frame(&f, x, y, self.w, self.h)
        };
        o.sar = self.out_sar;
        out.push((0, Frame::Video(o)));
        Ok(())
    }
}

// ------------------------------------------------------------------ pad

const PAD_VARS: &[&str] =
    &["in_w", "iw", "in_h", "ih", "out_w", "ow", "out_h", "oh", "x", "y", "a", "sar", "dar", "hsub", "vsub"];

pub struct Pad {
    wexpr: Expr,
    hexpr: Expr,
    xexpr: Expr,
    yexpr: Expr,
    rgba: [u8; 4],
    aspect: Option<Rational>,
    w: usize,
    h: usize,
    x: usize,
    y: usize,
    in_w: usize,
    in_h: usize,
    fill: Option<Fill>,
}

fn parse_ratio(s: &str, vars: &[(&str, f64)]) -> Result<Rational> {
    let t = s.trim();
    if let Some((a, b)) = t.split_once(':') {
        if let (Ok(n), Ok(d)) = (a.trim().parse::<f64>(), b.trim().parse::<f64>()) {
            if d != 0.0 {
                return Ok(Rational::from_f64(n / d, 1_000_000));
            }
        }
    }
    if let Some((a, b)) = t.split_once('/') {
        if let (Ok(n), Ok(d)) = (a.trim().parse::<i64>(), b.trim().parse::<i64>()) {
            if d != 0 {
                return Ok(Rational::new(n, d).reduced());
            }
        }
    }
    let v = fffmpeg_core::expr::eval_str(t, vars)?;
    if !v.is_finite() || v < 0.0 {
        return Err(Error::arg(format!("invalid ratio '{s}'")));
    }
    Ok(Rational::from_f64(v, 1_000_000))
}

pub fn make_pad(o: &Options) -> Result<Box<dyn Filter>> {
    let p = |names: &[&str], def: &str| Expr::parse(get(o, names).unwrap_or(def), PAD_VARS);
    let aspect = match o.get("aspect") {
        None => None,
        Some(a) => Some(parse_ratio(a, &[])?).filter(|r| r.num > 0),
    };
    Ok(Box::new(Pad {
        wexpr: p(&["w", "width"], "iw")?,
        hexpr: p(&["h", "height"], "ih")?,
        xexpr: p(&["x"], "0")?,
        yexpr: p(&["y"], "0")?,
        rgba: parse_color(get(o, &["color"]).unwrap_or("black"))?,
        aspect,
        w: 0,
        h: 0,
        x: 0,
        y: 0,
        in_w: 0,
        in_h: 0,
        fill: None,
    }))
}

impl Filter for Pad {
    one_in_one_out!();
    fn accepted_pix_fmts(&self, _pad: usize) -> Option<Vec<PixelFormat>> {
        Some(util::byte_formats())
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let inp = first_input(inputs, "pad")?;
        let (hs, vs) = util::chroma_shifts(inp.pix_fmt);
        let sar = util::sar_or_one(inp.sar).as_f64();
        let a = inp.width as f64 / inp.height as f64;
        let (iw, ih) = (inp.width as i64, inp.height as i64);
        let mut v = [f64::NAN; 15];
        v[0] = iw as f64;
        v[1] = v[0];
        v[2] = ih as f64;
        v[3] = v[2];
        v[10] = a;
        v[11] = sar;
        v[12] = a * sar;
        v[13] = (1u32 << hs) as f64;
        v[14] = (1u32 << vs) as f64;
        let dim = |r: f64, input: i64| if to_int(r) == 0 { input } else { to_int(r) };
        let mut w = dim(self.wexpr.eval(&v), iw);
        v[4] = w as f64;
        v[5] = w as f64;
        let mut h = dim(self.hexpr.eval(&v), ih);
        v[6] = h as f64;
        v[7] = h as f64;
        w = dim(self.wexpr.eval(&v), iw);
        if let Some(asp) = self.aspect {
            let adjusted = asp.as_f64() / sar;
            if (w as f64) / (h as f64) < adjusted {
                w = (h as f64 * adjusted).round() as i64;
            } else {
                h = (w as f64 / adjusted).round() as i64;
            }
        }
        v[4] = w as f64;
        v[5] = w as f64;
        v[6] = h as f64;
        v[7] = h as f64;
        let mut x = to_int(self.xexpr.eval(&v));
        v[8] = x as f64;
        let mut y = to_int(self.yexpr.eval(&v));
        v[9] = y as f64;
        x = to_int(self.xexpr.eval(&v));
        if x < 0 || x + iw > w {
            x = (w - iw) / 2;
        }
        if y < 0 || y + ih > h {
            y = (h - ih) / 2;
        }
        let hmask = !((1i64 << hs) - 1);
        let vmask = !((1i64 << vs) - 1);
        w &= hmask;
        h &= vmask;
        x &= hmask;
        y &= vmask;
        if w < iw || h < ih || x < 0 || y < 0 || x + iw > w || y + ih > h {
            return Err(Error::arg(format!(
                "pad: input area {x}:{y}:{}:{} not within the padded area 0:0:{w}:{h} or zero-sized",
                x + iw,
                y + ih
            )));
        }
        let (w, h) = util::check_dims(w, h, "pad")?;
        self.w = w;
        self.h = h;
        self.x = x as usize;
        self.y = y as usize;
        self.in_w = inp.width;
        self.in_h = inp.height;
        self.fill = Some(util::fill_color(inp.pix_fmt, &inp.color, self.rgba));
        let mut out = inp.clone();
        out.width = w;
        out.height = h;
        Ok(vec![out])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let f = frame.into_video()?;
        util::check_frame(&f, "pad")?;
        if f.width != self.in_w || f.height != self.in_h {
            return Err(Error::invalid("pad: frame size differs from the configured input"));
        }
        if f.width == self.w && f.height == self.h {
            out.push((0, Frame::Video(f)));
            return Ok(());
        }
        if self.fill.as_ref().map(|c| c.format) != Some(f.format) {
            if !util::byte_formats().contains(&f.format) {
                return Err(Error::unsupported(format!("pad: unsupported pixel format {}", f.format)));
            }
            self.fill = Some(util::fill_color(f.format, &f.color, self.rgba));
        }
        let fill = self.fill.as_ref().unwrap();
        let mut o = VideoFrame::new(f.format, self.w, self.h);
        o.copy_props(&f);
        o.color = f.color;
        // Only the borders need the fill colour.
        let (x, y, w, h) = (self.x, self.y, self.w, self.h);
        util::fill_rect(&mut o, fill, 0, 0, w, y);
        util::fill_rect(&mut o, fill, 0, y + f.height, w, h - y - f.height);
        util::fill_rect(&mut o, fill, 0, y, x, f.height);
        util::fill_rect(&mut o, fill, x + f.width, y, w - x - f.width, f.height);
        util::blit(&mut o, &f, x, y);
        out.push((0, Frame::Video(o)));
        Ok(())
    }
}

// ------------------------------------------------------------------ hflip / vflip

fn flip_formats() -> Vec<PixelFormat> {
    util::byte_formats().into_iter().filter(|f| f.desc().kind != PixelKind::PackedYuv).collect()
}

/// Reverse a row of bytes: 16 bytes from each end are swapped per step.
#[cfg(target_arch = "aarch64")]
fn reverse_bytes(row: &mut [u8]) {
    use core::arch::aarch64::{vextq_u8, vld1q_u8, vrev64q_u8, vst1q_u8};
    let (mut i, mut j) = (0usize, row.len());
    let p = row.as_mut_ptr();
    while j - i >= 32 {
        // SAFETY: `i + 16 <= j - 16` and `j <= row.len()`, so both 16 byte blocks are
        // inside the row and do not overlap; both are loaded before either is stored.
        unsafe {
            let a = vrev64q_u8(vld1q_u8(p.add(i)));
            let b = vrev64q_u8(vld1q_u8(p.add(j - 16)));
            vst1q_u8(p.add(i), vextq_u8::<8>(b, b));
            vst1q_u8(p.add(j - 16), vextq_u8::<8>(a, a));
        }
        i += 16;
        j -= 16;
    }
    row[i..j].reverse();
}

/// Reverse a row of bytes with the best kernel of the running CPU.
#[cfg(target_arch = "x86_64")]
fn reverse_bytes(row: &mut [u8]) {
    reverse_bytes_tier(fffmpeg_core::cpu::tier(), row)
}

/// [`reverse_bytes`] on a given tier, which must not exceed what the CPU supports.
#[cfg(target_arch = "x86_64")]
fn reverse_bytes_tier(tier: fffmpeg_core::cpu::Tier, row: &mut [u8]) {
    use fffmpeg_core::cpu::Tier;
    if row.len() < 32 || tier < Tier::Ssse3 {
        row.reverse();
    } else if tier >= Tier::Avx2 {
        // SAFETY: the CPU supports AVX2 (the caller's contract).
        unsafe { x86_reverse::avx2(row) }
    } else {
        // SAFETY: the CPU supports SSSE3 (the caller's contract).
        unsafe { x86_reverse::ssse3(row) }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86_reverse {
    use core::arch::x86_64::*;

    /// Swap reversed 16 byte blocks from both ends of `row[i..j]`, then reverse the
    /// middle.
    #[inline(always)]
    unsafe fn tail(row: &mut [u8], mut i: usize, mut j: usize) {
        let p = row.as_mut_ptr();
        let rev = _mm_setr_epi8(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
        while j - i >= 32 {
            // SAFETY: `i + 16 <= j - 16` and `j <= row.len()`, so both 16 byte blocks
            // are inside the row and do not overlap; both are loaded before either is
            // stored.
            let a = _mm_shuffle_epi8(_mm_loadu_si128(p.add(i) as *const __m128i), rev);
            let b = _mm_shuffle_epi8(_mm_loadu_si128(p.add(j - 16) as *const __m128i), rev);
            _mm_storeu_si128(p.add(i) as *mut __m128i, b);
            _mm_storeu_si128(p.add(j - 16) as *mut __m128i, a);
            i += 16;
            j -= 16;
        }
        row[i..j].reverse();
    }

    /// # Safety
    /// The CPU supports SSSE3.
    #[target_feature(enable = "ssse3")]
    pub unsafe fn ssse3(row: &mut [u8]) {
        tail(row, 0, row.len());
    }

    /// # Safety
    /// The CPU supports AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn avx2(row: &mut [u8]) {
        let (mut i, mut j) = (0usize, row.len());
        let p = row.as_mut_ptr();
        let rev = _mm256_setr_epi8(
            15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0,
        );
        while j - i >= 64 {
            // SAFETY: `i + 32 <= j - 32` and `j <= row.len()`: two disjoint 32 byte
            // blocks inside the row, both loaded before either is stored. The shuffle
            // reverses each 128-bit half, the permute swaps the halves.
            let a = _mm256_shuffle_epi8(_mm256_loadu_si256(p.add(i) as *const __m256i), rev);
            let b = _mm256_shuffle_epi8(_mm256_loadu_si256(p.add(j - 32) as *const __m256i), rev);
            _mm256_storeu_si256(p.add(i) as *mut __m256i, _mm256_permute4x64_epi64::<0b01_00_11_10>(b));
            _mm256_storeu_si256(p.add(j - 32) as *mut __m256i, _mm256_permute4x64_epi64::<0b01_00_11_10>(a));
            i += 32;
            j -= 32;
        }
        tail(row, i, j);
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
fn reverse_bytes(row: &mut [u8]) {
    row.reverse();
}

fn hflip_row(row: &mut [u8], px: usize) {
    if px == 1 {
        reverse_bytes(row);
        return;
    }
    let n = row.len() / px;
    let (a, b) = row.split_at_mut(n / 2 * px);
    let b_off = b.len() - n / 2 * px;
    for (l, r) in a.chunks_exact_mut(px).zip(b[b_off..].chunks_exact_mut(px).rev()) {
        l.swap_with_slice(r);
    }
}

/// Mirror a frame horizontally, in place.
pub fn hflip_frame(f: &mut VideoFrame) {
    let infos = plane_infos(f.format);
    for (p, info) in infos.iter().enumerate() {
        let Some(plane) = f.planes.get_mut(p) else { break };
        let rb = f.format.plane_row_bytes(p, f.width);
        let rows = f.format.plane_height(p, f.height);
        let stride = plane.stride;
        let px = info.px;
        if rb == 0 || stride == 0 {
            continue;
        }
        // Byte rows are reversed at memory speed; threads only pay off for big planes.
        let par = if px == 1 { 4 * 1024 * 1024 } else { PAR_BYTES };
        if rb * rows >= par {
            plane.data.par_chunks_mut(stride).take(rows).for_each(|r| hflip_row(&mut r[..rb], px));
        } else {
            plane.data.chunks_mut(stride).take(rows).for_each(|r| hflip_row(&mut r[..rb], px));
        }
    }
}

/// Mirror a frame vertically, in place.
pub fn vflip_frame(f: &mut VideoFrame) {
    let n = f.format.desc().planes as usize;
    for p in 0..n.min(f.planes.len()) {
        let rows = f.format.plane_height(p, f.height);
        let plane = &mut f.planes[p];
        let stride = plane.stride;
        if stride == 0 || rows < 2 || (f.format == PixelFormat::Pal8 && p == 1) {
            continue;
        }
        let rb = f.format.plane_row_bytes(p, f.width).min(stride);
        for y in 0..rows / 2 {
            let (a, b) = plane.data.split_at_mut((rows - 1 - y) * stride);
            a[y * stride..y * stride + rb].swap_with_slice(&mut b[..rb]);
        }
    }
}

pub struct Flip {
    vertical: bool,
}

pub fn make_hflip(_o: &Options) -> Result<Box<dyn Filter>> {
    Ok(Box::new(Flip { vertical: false }))
}
pub fn make_vflip(_o: &Options) -> Result<Box<dyn Filter>> {
    Ok(Box::new(Flip { vertical: true }))
}

impl Filter for Flip {
    one_in_one_out!();
    fn accepted_pix_fmts(&self, _pad: usize) -> Option<Vec<PixelFormat>> {
        if self.vertical {
            Some(PixelFormat::ALL.to_vec())
        } else {
            Some(flip_formats())
        }
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        Ok(vec![first_input(inputs, "flip")?.clone()])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let mut f = frame.into_video()?;
        util::check_frame(&f, "flip")?;
        if self.vertical {
            vflip_frame(&mut f);
        } else {
            if !flip_formats().contains(&f.format) {
                return Err(Error::unsupported(format!("hflip: unsupported pixel format {}", f.format)));
            }
            hflip_frame(&mut f);
        }
        out.push((0, Frame::Video(f)));
        Ok(())
    }
}

// ------------------------------------------------------------------ transpose

fn transpose_formats() -> Vec<PixelFormat> {
    util::byte_formats()
        .into_iter()
        .filter(|f| {
            let d = f.desc();
            d.kind != PixelKind::PackedYuv && d.log2_cw == d.log2_ch
        })
        .collect()
}

/// Transpose a frame. `dir`: 0 = 90° counter-clockwise + vertical flip, 1 = 90° clockwise,
/// 2 = 90° counter-clockwise, 3 = 90° clockwise + vertical flip.
pub fn transpose_frame(src: &VideoFrame, dir: u8) -> VideoFrame {
    let mut dst = VideoFrame::new(src.format, src.height, src.width);
    dst.copy_props(src);
    dst.color = src.color;
    dst.sar = if src.sar.num > 0 && src.sar.den > 0 { src.sar.inv() } else { src.sar };
    let infos = plane_infos(src.format);
    const BLOCK: usize = 16;
    for (p, info) in infos.iter().enumerate() {
        let (Some(sp), Some(dp)) = (src.planes.get(p), dst.planes.get_mut(p)) else { break };
        let px = info.px;
        let sw = src.format.plane_row_bytes(p, src.width) / px;
        let sh = src.format.plane_height(p, src.height);
        let (dw, dh) = (sh, sw);
        let dstride = dp.stride;
        if dstride == 0 || dw == 0 || dh == 0 {
            continue;
        }
        let sstride = sp.stride;
        let sdata = &sp.data;
        let flip_x = dir == 2 || dir == 3; // source column runs right to left
        let flip_y = dir == 1 || dir == 3; // source row runs bottom to top
        let work = |(bi, chunk): (usize, &mut [u8])| {
            let y0 = bi * BLOCK;
            let rows = chunk.len().div_ceil(dstride).min(dh - y0);
            // The `rows` destination rows read `rows` adjacent source columns.
            for x in 0..dw {
                let sy = if flip_y { sh - 1 - x } else { x };
                let srow = &sdata[sy * sstride..sy * sstride + sw * px];
                if px == 1 {
                    if flip_x {
                        let seg = &srow[sw - y0 - rows..sw - y0];
                        for (r, &v) in seg.iter().rev().enumerate() {
                            chunk[r * dstride + x] = v;
                        }
                    } else {
                        let seg = &srow[y0..y0 + rows];
                        for (r, &v) in seg.iter().enumerate() {
                            chunk[r * dstride + x] = v;
                        }
                    }
                } else {
                    for r in 0..rows {
                        let sx = if flip_x { sw - 1 - (y0 + r) } else { y0 + r };
                        let o = r * dstride + x * px;
                        chunk[o..o + px].copy_from_slice(&srow[sx * px..sx * px + px]);
                    }
                }
            }
        };
        if dw * dh * px >= PAR_BYTES {
            dp.data.par_chunks_mut(dstride * BLOCK).enumerate().for_each(work);
        } else {
            dp.data.chunks_mut(dstride * BLOCK).enumerate().for_each(work);
        }
    }
    dst
}

pub struct Transpose {
    dir: u8,
    /// 0 none, 1 portrait, 2 landscape
    passthrough: u8,
    pass: bool,
}

pub fn make_transpose(o: &Options) -> Result<Box<dyn Filter>> {
    let dir = match o.get("dir").map(|s| s.trim()).unwrap_or("0") {
        "0" | "cclock_flip" => 0,
        "1" | "clock" => 1,
        "2" | "cclock" => 2,
        "3" | "clock_flip" => 3,
        // Legacy values 4..7 mean "the same, keeping portrait geometry".
        v @ ("4" | "5" | "6" | "7") => v.parse::<u8>().unwrap() - 4,
        v => return Err(Error::arg(format!("transpose: invalid dir '{v}'"))),
    };
    let legacy_portrait = matches!(o.get("dir").map(|s| s.trim()), Some("4" | "5" | "6" | "7"));
    let passthrough = match o.get("passthrough").map(|s| s.trim()).unwrap_or("none") {
        "none" | "0" => {
            if legacy_portrait {
                1
            } else {
                0
            }
        }
        "portrait" | "1" => 1,
        "landscape" | "2" => 2,
        v => return Err(Error::arg(format!("transpose: invalid passthrough '{v}'"))),
    };
    Ok(Box::new(Transpose { dir, passthrough, pass: false }))
}

impl Filter for Transpose {
    one_in_one_out!();
    fn accepted_pix_fmts(&self, _pad: usize) -> Option<Vec<PixelFormat>> {
        Some(transpose_formats())
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let inp = first_input(inputs, "transpose")?;
        self.pass =
            (self.passthrough == 1 && inp.height >= inp.width) || (self.passthrough == 2 && inp.width >= inp.height);
        let mut out = inp.clone();
        if !self.pass {
            out.width = inp.height;
            out.height = inp.width;
            if inp.sar.num > 0 && inp.sar.den > 0 {
                out.sar = inp.sar.inv();
            }
        }
        Ok(vec![out])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let f = frame.into_video()?;
        if self.pass {
            out.push((0, Frame::Video(f)));
            return Ok(());
        }
        util::check_frame(&f, "transpose")?;
        if !transpose_formats().contains(&f.format) {
            return Err(Error::unsupported(format!("transpose: unsupported pixel format {}", f.format)));
        }
        out.push((0, Frame::Video(transpose_frame(&f, self.dir))));
        Ok(())
    }
}

// ------------------------------------------------------------------ rotate

const ROT_VARS: &[&str] = &["in_w", "iw", "in_h", "ih", "out_w", "ow", "out_h", "oh", "hsub", "vsub", "n", "t", "a"];

/// Expand ffmpeg's `rotw(x)` / `roth(x)` helper functions into plain expressions.
fn expand_rot_funcs(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let b = s.as_bytes();
    let mut i = 0;
    while i < b.len() {
        let rest = &s[i..];
        let is_start = i == 0 || !(b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_');
        if is_start && (rest.starts_with("rotw(") || rest.starts_with("roth(")) {
            let width = rest.starts_with("rotw(");
            // Find the matching parenthesis.
            let mut depth = 0;
            let mut end = None;
            for (j, c) in rest.char_indices().skip(4) {
                match c {
                    '(' => depth += 1,
                    ')' => {
                        depth -= 1;
                        if depth == 0 {
                            end = Some(j);
                            break;
                        }
                    }
                    _ => {}
                }
            }
            if let Some(e) = end {
                let arg = expand_rot_funcs(&rest[5..e]);
                if width {
                    out.push_str(&format!("(abs(in_w*cos({arg}))+abs(in_h*sin({arg})))"));
                } else {
                    out.push_str(&format!("(abs(in_w*sin({arg}))+abs(in_h*cos({arg})))"));
                }
                i += e + 1;
                continue;
            }
        }
        let c = rest.chars().next().unwrap();
        out.push(c);
        i += c.len_utf8();
    }
    out
}

fn rotate_formats() -> Vec<PixelFormat> {
    PixelFormat::ALL
        .iter()
        .copied()
        .filter(|f| {
            let d = f.desc();
            match d.kind {
                // (as in ffmpeg: no 4:2:2, planar RGB or gray with more than eight bits)
                PixelKind::PlanarYuv => d.depth == 8 || (d.depth <= 12 && d.log2_cw == d.log2_ch),
                PixelKind::PlanarRgb | PixelKind::Gray => d.depth == 8,
                PixelKind::PackedRgb => d.depth == 8,
                _ => false,
            }
        })
        .collect()
}

pub struct Rotate {
    angle: Expr,
    ow_expr: Expr,
    oh_expr: Expr,
    rgba: Option<[u8; 4]>,
    bilinear: bool,
    vars: [f64; 13],
    ow: usize,
    oh: usize,
    fill: Option<Fill>,
    n: u64,
}

pub fn make_rotate(o: &Options) -> Result<Box<dyn Filter>> {
    let p = |names: &[&str], def: &str| Expr::parse(&expand_rot_funcs(get(o, names).unwrap_or(def)), ROT_VARS);
    let rgba = match get(o, &["fillcolor", "c"]).unwrap_or("black") {
        "none" => None,
        c => Some(parse_color(c)?),
    };
    Ok(Box::new(Rotate {
        angle: p(&["angle", "a"], "0")?,
        ow_expr: p(&["out_w", "ow"], "iw")?,
        oh_expr: p(&["out_h", "oh"], "ih")?,
        rgba,
        bilinear: util::get_bool(o, &["bilinear"], true),
        vars: [f64::NAN; 13],
        ow: 0,
        oh: 0,
        fill: None,
        n: 0,
    }))
}

/// Rotate one plane by the inverse mapping, 16.16 fixed point.
#[allow(clippy::too_many_arguments)]
fn rotate_plane(
    src: &[u8],
    sstride: usize,
    sw: usize,
    sh: usize,
    dst: &mut [u8],
    dstride: usize,
    dw: usize,
    dh: usize,
    px: usize,
    cos: f64,
    sin: f64,
    bilinear: bool,
    // two bytes per sample (`px` is 2 then)
    deep: bool,
    fill: Option<&[u8]>,
) {
    // Reconstructed from ffmpeg's output on coordinate ramps: 16.16 fixed point,
    // sin/cos rounded to nearest, the three origin terms halved separately with
    // truncation, source coordinates floored. A pixel is inside when its integer
    // coordinates lie in -1..=w / -1..=h (clamped to the picture); bilinear mode
    // keeps the fraction of the unclamped coordinate and uses full 32 bit weights
    // without rounding.
    const FP: i64 = 1 << 16;
    let c = (cos * FP as f64).round() as i64;
    let s = (sin * FP as f64).round() as i64;
    let (swi, shi) = (sw as i64, sh as i64);
    let x_org = -(dw as i64 - 1) * c / 2 - (dh as i64 - 1) * s / 2 + (swi - 1) * FP / 2;
    let y_org = (dw as i64 - 1) * s / 2 - (dh as i64 - 1) * c / 2 + (shi - 1) * FP / 2;
    let work = |(j, drow): (usize, &mut [u8])| {
        let mut sx = x_org + j as i64 * s;
        let mut sy = y_org + j as i64 * c;
        for d in drow[..dw * px].chunks_exact_mut(px) {
            let (xi, yi) = (sx >> 16, sy >> 16);
            if xi >= -1 && yi >= -1 && xi <= swi && yi <= shi {
                let x0 = xi.clamp(0, swi - 1) as usize;
                let y0 = yi.clamp(0, shi - 1) as usize;
                if bilinear {
                    let (fx, fy) = (sx & 0xffff, sy & 0xffff);
                    let x1 = (x0 + 1).min(sw - 1);
                    let y1 = (y0 + 1).min(sh - 1);
                    let (r0, r1) = (y0 * sstride, y1 * sstride);
                    let (w00, w01) = ((FP - fx) * (FP - fy), fx * (FP - fy));
                    let (w10, w11) = ((FP - fx) * fy, fx * fy);
                    if deep {
                        let at = |o: usize| u16::from_le_bytes([src[o], src[o + 1]]) as i64;
                        let v = at(r0 + x0 * 2) * w00
                            + at(r0 + x1 * 2) * w01
                            + at(r1 + x0 * 2) * w10
                            + at(r1 + x1 * 2) * w11;
                        d.copy_from_slice(&((v >> 32) as u16).to_le_bytes());
                    } else {
                        for (k, dk) in d.iter_mut().enumerate() {
                            let p00 = src[r0 + x0 * px + k] as i64;
                            let p01 = src[r0 + x1 * px + k] as i64;
                            let p10 = src[r1 + x0 * px + k] as i64;
                            let p11 = src[r1 + x1 * px + k] as i64;
                            *dk = ((p00 * w00 + p01 * w01 + p10 * w10 + p11 * w11) >> 32) as u8;
                        }
                    }
                } else {
                    let o = y0 * sstride + x0 * px;
                    d.copy_from_slice(&src[o..o + px]);
                }
            } else if let Some(f) = fill {
                d.copy_from_slice(f);
            }
            sx += c;
            sy -= s;
        }
    };
    if dw * dh * px >= 64 * 64 {
        dst.par_chunks_mut(dstride).take(dh).enumerate().for_each(work);
    } else {
        dst.chunks_mut(dstride).take(dh).enumerate().for_each(work);
    }
}

impl Filter for Rotate {
    one_in_one_out!();
    fn accepted_pix_fmts(&self, _pad: usize) -> Option<Vec<PixelFormat>> {
        Some(rotate_formats())
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let inp = first_input(inputs, "rotate")?;
        let (hs, vs) = util::chroma_shifts(inp.pix_fmt);
        let v = &mut self.vars;
        *v = [f64::NAN; 13];
        v[0] = inp.width as f64;
        v[1] = v[0];
        v[2] = inp.height as f64;
        v[3] = v[2];
        v[8] = (1u32 << hs) as f64;
        v[9] = (1u32 << vs) as f64;
        v[10] = 0.0;
        v[11] = 0.0;
        v[12] = 0.0;
        let a0 = self.angle.eval(v);
        v[12] = if a0.is_finite() { a0 } else { 0.0 };
        let w0 = self.ow_expr.eval(v);
        v[4] = w0;
        v[5] = w0;
        let h0 = self.oh_expr.eval(v);
        v[6] = h0;
        v[7] = h0;
        let w1 = self.ow_expr.eval(v);
        if !w1.is_finite() || !h0.is_finite() {
            return Err(Error::arg("rotate: cannot evaluate the output size"));
        }
        // (odd sizes stay odd, whatever the chroma grid)
        let w = (w1 + 0.5).floor() as i64;
        let h = (h0 + 0.5).floor() as i64;
        let (w, h) = util::check_dims(w, h, "rotate")?;
        self.ow = w;
        self.oh = h;
        v[4] = w as f64;
        v[5] = w as f64;
        v[6] = h as f64;
        v[7] = h as f64;
        self.fill = self.rgba.map(|c| util::fill_color(inp.pix_fmt, &inp.color, c));
        self.n = 0;
        let mut out = inp.clone();
        out.width = w;
        out.height = h;
        Ok(vec![out])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let f = frame.into_video()?;
        util::check_frame(&f, "rotate")?;
        if !rotate_formats().contains(&f.format) || self.ow == 0 {
            return Err(Error::unsupported(format!("rotate: unsupported pixel format {}", f.format)));
        }
        self.vars[10] = self.n as f64;
        self.vars[11] = util::frame_time(&f);
        self.n += 1;
        let a = self.angle.eval(&self.vars);
        let a = if a.is_finite() { a } else { 0.0 };
        if a == 0.0 && f.width == self.ow && f.height == self.oh {
            out.push((0, Frame::Video(f)));
            return Ok(());
        }
        if self.fill.as_ref().map_or(false, |c| c.format != f.format) {
            self.fill = self.rgba.map(|c| util::fill_color(f.format, &f.color, c));
        }
        let (sin, cos) = a.sin_cos();
        let mut o = VideoFrame::new(f.format, self.ow, self.oh);
        o.copy_props(&f);
        o.color = f.color;
        // c=none: ffmpeg leaves the uncovered area of its fresh buffer untouched,
        // which reads as zero samples in every plane (not video black).
        let infos = plane_infos(f.format);
        for (p, info) in infos.iter().enumerate() {
            let px = info.px;
            let sw = f.format.plane_row_bytes(p, f.width) / px;
            let sh = f.format.plane_height(p, f.height);
            let dw = o.format.plane_row_bytes(p, o.width) / px;
            let dh = o.format.plane_height(p, o.height);
            let fill = self.fill.as_ref().map(|c| c.px[p].as_slice());
            let dp = &mut o.planes[p];
            rotate_plane(
                &f.planes[p].data,
                f.planes[p].stride,
                sw,
                sh,
                &mut dp.data,
                dp.stride,
                dw,
                dh,
                px,
                cos,
                sin,
                self.bilinear,
                f.format.desc().depth > 8,
                fill,
            );
        }
        out.push((0, Frame::Video(o)));
        Ok(())
    }
}

// ------------------------------------------------------------------ setsar / setdar

pub struct SetAspect {
    dar: bool,
    expr: String,
    max: i64,
    sar: Rational,
}

/// Best approximation of `num/den` (both positive) with numerator and denominator
/// at most `max`: continued-fraction convergents plus the last admissible
/// semiconvergent (1.777 with max 10 is 9/5, not 7/4).
fn best_ratio(num: i64, den: i64, max: i64) -> Rational {
    if num <= 0 || den <= 0 {
        return Rational::new(0, 1);
    }
    let (mut n, mut d) = (num as i128, den as i128);
    let max = max.max(1) as i128;
    let (mut a0, mut a1) = ((0i128, 1i128), (1i128, 0i128));
    while d != 0 {
        let x = n / d;
        let next_d = n - d * x;
        let a2 = (x * a1.0 + a0.0, x * a1.1 + a0.1);
        if a2.0 > max || a2.1 > max {
            let mut k = x;
            if a1.0 != 0 {
                k = k.min((max - a0.0) / a1.0);
            }
            if a1.1 != 0 {
                k = k.min((max - a0.1) / a1.1);
            }
            if d * (2 * k * a1.1 + a0.1) > n * a1.1 {
                a1 = (k * a1.0 + a0.0, k * a1.1 + a0.1);
            }
            break;
        }
        a0 = a1;
        a1 = a2;
        n = d;
        d = next_d;
    }
    Rational::new(a1.0 as i64, a1.1.max(1) as i64)
}

fn make_aspect(o: &Options, dar: bool) -> Result<Box<dyn Filter>> {
    let expr = get(o, &[if dar { "dar" } else { "sar" }, "ratio", "r"]).unwrap_or("0").to_string();
    let max = util::get_i64(o, &["max"], 100)?.clamp(1, i32::MAX as i64);
    Ok(Box::new(SetAspect { dar, expr, max, sar: Rational::new(1, 1) }))
}
pub fn make_setsar(o: &Options) -> Result<Box<dyn Filter>> {
    make_aspect(o, false)
}
pub fn make_setdar(o: &Options) -> Result<Box<dyn Filter>> {
    make_aspect(o, true)
}

impl Filter for SetAspect {
    one_in_one_out!();
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let inp = first_input(inputs, if self.dar { "setdar" } else { "setsar" })?;
        let (hs, vs) = util::chroma_shifts(inp.pix_fmt);
        let sar = util::sar_or_one(inp.sar).as_f64();
        let a = inp.width as f64 / inp.height as f64;
        let vars = [
            ("w", inp.width as f64),
            ("h", inp.height as f64),
            ("a", a),
            ("sar", sar),
            ("dar", a * sar),
            ("hsub", (1u32 << hs) as f64),
            ("vsub", (1u32 << vs) as f64),
        ];
        let mut r = parse_ratio(&self.expr, &vars)?;
        if r.num.abs() > self.max || r.den.abs() > self.max {
            r = best_ratio(r.num, r.den, self.max);
        }
        self.sar = if self.dar {
            if r.num <= 0 {
                Rational::new(0, 1)
            } else {
                util::reduce_rational(Rational::new(r.num * inp.height as i64, r.den * inp.width as i64))
            }
        } else if r.num <= 0 {
            Rational::new(0, 1)
        } else {
            r.reduced()
        };
        let mut out = inp.clone();
        out.sar = self.sar;
        Ok(vec![out])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let mut f = frame.into_video()?;
        f.sar = self.sar;
        out.push((0, Frame::Video(f)));
        Ok(())
    }
}

// ------------------------------------------------------------------ format / noformat / null / copy

pub struct Format {
    list: Vec<(PixelFormat, bool)>,
    negate: bool,
    range: ColorRange,
}

fn make_format_impl(o: &Options, negate: bool) -> Result<Box<dyn Filter>> {
    let spec = get(o, &["pix_fmts", "pix_fmt"]).unwrap_or("");
    let mut list = Vec::new();
    for name in spec.split('|').map(|s| s.trim()).filter(|s| !s.is_empty()) {
        let f = PixelFormat::parse(name).ok_or_else(|| Error::arg(format!("format: unknown pixel format '{name}'")))?;
        if !list.contains(&f) {
            list.push(f);
        }
    }
    let range = match get(o, &["color_ranges"]) {
        None => ColorRange::Unspecified,
        Some(r) => {
            let first = r.split('|').next().unwrap_or("").trim();
            ColorRange::parse(first).ok_or_else(|| Error::arg(format!("format: unknown color range '{first}'")))?
        }
    };
    if list.is_empty() && range == ColorRange::Unspecified && negate {
        return Err(Error::arg("noformat: no pixel formats given"));
    }
    Ok(Box::new(Format { list, negate, range }))
}
pub fn make_format(o: &Options) -> Result<Box<dyn Filter>> {
    make_format_impl(o, false)
}
pub fn make_noformat(o: &Options) -> Result<Box<dyn Filter>> {
    make_format_impl(o, true)
}

/// Is there a `yuvj` name for the full range variant of `f`?
fn has_full(f: PixelFormat) -> bool {
    matches!(f, PixelFormat::Yuv420p | PixelFormat::Yuv422p | PixelFormat::Yuv444p)
}

impl Format {
    fn allowed(&self) -> Vec<PixelFormat> {
        if self.negate {
            // (`noformat=yuv420p` leaves the full range variant, which ffmpeg then takes)
            let gone = |f: &PixelFormat| {
                self.list.contains(&(*f, false)) && (!has_full(*f) || self.list.contains(&(*f, true)))
            };
            PixelFormat::ALL.iter().copied().filter(|f| !gone(f)).collect()
        } else if self.list.is_empty() {
            PixelFormat::ALL.to_vec()
        } else {
            self.list.iter().map(|l| l.0).collect()
        }
    }
    /// Target format and colour description for an input.
    fn target(&self, fmt: PixelFormat, color: ColorInfo) -> (PixelFormat, ColorInfo) {
        let allowed = self.allowed();
        let out_fmt = if allowed.contains(&fmt) { fmt } else { allowed.first().copied().unwrap_or(fmt) };
        let mut c = ColorInfo::UNSPECIFIED;
        if out_fmt.is_yuv() || out_fmt.is_gray() {
            let wants_full = !self.negate && self.list.iter().any(|l| l.0 == out_fmt && l.1);
            let wants_full = wants_full || (self.negate && has_full(out_fmt) && self.list.contains(&(out_fmt, false)));
            let plain_listed = !self.negate && self.list.iter().any(|l| l.0 == out_fmt && !l.1);
            if self.range != ColorRange::Unspecified {
                c.range = self.range;
            } else if wants_full && !(plain_listed && !color.is_full()) {
                c.range = ColorRange::Full;
            }
        }
        (out_fmt, c)
    }
}

impl Filter for Format {
    one_in_one_out!();
    fn accepted_pix_fmts(&self, _pad: usize) -> Option<Vec<PixelFormat>> {
        Some(self.allowed())
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let inp = first_input(inputs, "format")?;
        let (fmt, c) = self.target(inp.pix_fmt, inp.color);
        let mut out = inp.clone();
        out.pix_fmt = fmt;
        if c.range != ColorRange::Unspecified {
            out.color.range = c.range;
        } else if fmt.is_yuv() != inp.pix_fmt.is_yuv() {
            out.color.range = if fmt.is_yuv() { ColorRange::Limited } else { ColorRange::Unspecified };
        }
        Ok(vec![out])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let f = frame.into_video()?;
        let (fmt, c) = self.target(f.format, f.color);
        let range_change = c.range != ColorRange::Unspecified && f.format.is_yuv() && c.is_full() != f.color.is_full();
        let o = if fmt != f.format || range_change { fffmpeg_core::pixconv::convert_with(&f, fmt, c)? } else { f };
        out.push((0, Frame::Video(o)));
        Ok(())
    }
}

pub struct Null;

pub fn make_null(_o: &Options) -> Result<Box<dyn Filter>> {
    Ok(Box::new(Null))
}

impl Filter for Null {
    one_in_one_out!();
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        Ok(vec![inputs.first().ok_or_else(|| Error::arg("null: missing input"))?.clone()])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        out.push((0, frame));
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    #[test]
    fn best_ratio_like_ffmpeg() {
        // Observed: setsar=1.777:max=10 -> 9:5, setdar=2.35:max=20 -> 7/3,
        // setsar=0.9091:max=11 -> 10:11, setdar=1.777 (max 100) -> 16/9.
        assert_eq!(best_ratio(1777, 1000, 10), Rational::new(9, 5));
        assert_eq!(best_ratio(235, 100, 20), Rational::new(7, 3));
        assert_eq!(best_ratio(9091, 10000, 11), Rational::new(10, 11));
        assert_eq!(best_ratio(1777, 1000, 100), Rational::new(16, 9));
        assert_eq!(best_ratio(0, 5, 10), Rational::new(0, 1));
        assert_eq!(best_ratio(1000, 1, 10), Rational::new(10, 1));
    }

    #[test]
    fn crop_centre_and_offsets() {
        let src = gray(&[&[1, 2, 3, 4], &[5, 6, 7, 8], &[9, 10, 11, 12], &[13, 14, 15, 16]], 7);
        let (li, out) = run1("crop", "2:2", &[src.clone()]);
        assert_eq!((li.width, li.height), (2, 2));
        assert_eq!(out[0].planes[0].data, vec![6, 7, 10, 11]);
        assert_eq!(out[0].pts, Some(7));
        let (_, out) = run1("crop", "w=3:h=1:x=1:y=3", &[src.clone()]);
        assert_eq!(out[0].planes[0].data, vec![14, 15, 16]);
        let (_, out) = run1("crop", "in_w/2:in_h:in_w/2:0", &[src.clone()]);
        assert_eq!(out[0].planes[0].data, vec![3, 4, 7, 8, 11, 12, 15, 16]);
        // Out of range offsets are clamped.
        let (_, out) = run1("crop", "2:2:100:100", &[src.clone()]);
        assert_eq!(out[0].planes[0].data, vec![11, 12, 15, 16]);
        // Identity.
        let (_, out) = run1("crop", "", &[src.clone()]);
        assert_eq!(out[0].planes[0].data, src.planes[0].data);
        assert!(reg().make_filter("crop", "8:8").unwrap().configure(&[link_of(&src)]).is_err());
    }

    #[test]
    fn crop_moves_with_n_and_aligns_chroma() {
        let frames: Vec<VideoFrame> = (0..3)
            .map(|i| {
                let mut f = gray(&[&[0, 1, 2, 3, 4, 5]], i);
                f.pts = Some(i);
                f
            })
            .collect();
        let (_, out) = run1("crop", "2:1:n:0", &frames);
        assert_eq!(
            out.iter().map(|f| f.planes[0].data.clone()).collect::<Vec<_>>(),
            vec![vec![0, 1], vec![1, 2], vec![2, 3]]
        );
        let (_, out) = run1("crop", "2:1:t*25*2:0", &frames);
        assert_eq!(out[2].planes[0].data, vec![4, 5]);
        // 4:2:0: odd sizes / offsets snap down to the chroma grid unless exact=1.
        let src = pattern(PixelFormat::Yuv420p, 16, 16, 1);
        let (li, out) = run1("crop", "7:5:3:3", &[src.clone()]);
        assert_eq!((li.width, li.height), (6, 4));
        assert_eq!(out[0].planes[0].data[0], src.planes[0].data[2 * 16 + 2]);
        assert_eq!(out[0].planes[1].data[0], src.planes[1].data[8 + 1]);
        let (li, _) = run1("crop", "7:5:3:3:exact=1", &[src]);
        assert_eq!((li.width, li.height), (7, 5));
    }

    #[test]
    fn crop_all_formats() {
        for fmt in util::byte_formats() {
            let src = pattern(fmt, 16, 12, 5);
            let (_, out) = run1("crop", "8:4:4:2", &[src.clone()]);
            assert_eq!((out[0].width, out[0].height), (8, 4));
            let (_, back) = run1("pad", "16:12:4:2", &[out[0].clone()]);
            // The padded-back picture agrees with the source inside the crop window.
            let (_, again) = run1("crop", "8:4:4:2", &[back[0].clone()]);
            assert!(again[0].to_packed_bytes() == out[0].to_packed_bytes(), "{fmt}");
        }
    }

    #[test]
    fn pad_places_picture_and_fills() {
        let src = gray(&[&[9, 9], &[9, 9]], 0);
        let (li, out) = run1("pad", "4:3:1:1:white", &[src.clone()]);
        assert_eq!((li.width, li.height), (4, 3));
        assert_eq!(out[0].planes[0].data, vec![255, 255, 255, 255, 255, 9, 9, 255, 255, 9, 9, 255]);
        // Negative offsets centre the picture.
        let (_, out) = run1("pad", "w=6:h=2:x=-1:y=-1:color=black", &[src.clone()]);
        assert_eq!(out[0].planes[0].data, vec![0, 0, 9, 9, 0, 0, 0, 0, 9, 9, 0, 0]);
        let (_, out) = run1("pad", "iw*2:ih:(ow-iw)/2:(oh-ih)/2:0x808080", &[src.clone()]);
        assert_eq!(out[0].planes[0].data, vec![128, 9, 9, 128, 128, 9, 9, 128]);
        let (_, out) = run1("pad", "", &[src.clone()]);
        assert_eq!(out[0].planes[0].data, src.planes[0].data);
        assert!(reg().make_filter("pad", "1:1").unwrap().configure(&[link_of(&src)]).is_err());
        // YUV: red in BT.601 limited range.
        let y = flat(PixelFormat::Yuv420p, 4, 4, [0, 0, 0, 255]);
        let (_, out) = run1("pad", "8:8:2:2:red", &[y]);
        assert_eq!((out[0].planes[0].data[0], out[0].planes[1].data[0], out[0].planes[2].data[0]), (81, 90, 240));
        assert_eq!(out[0].planes[0].data[2 * 8 + 2], 16);
        // Aspect option.
        let (li, _) = run1("pad", "aspect=2", &[gray(&[&[1, 2], &[3, 4]], 0)]);
        assert_eq!((li.width, li.height), (4, 2));
    }

    #[test]
    fn flips() {
        let src = gray(&[&[1, 2, 3], &[4, 5, 6]], 3);
        let (_, out) = run1("hflip", "", &[src.clone()]);
        assert_eq!(out[0].planes[0].data, vec![3, 2, 1, 6, 5, 4]);
        let (_, out) = run1("vflip", "", &[src.clone()]);
        assert_eq!(out[0].planes[0].data, vec![4, 5, 6, 1, 2, 3]);
        assert_eq!(out[0].pts, Some(3));
        let mut rgb = VideoFrame::new(PixelFormat::Rgb24, 3, 1);
        rgb.planes[0].data = vec![1, 2, 3, 4, 5, 6, 7, 8, 9].into();
        rgb.pts = Some(0);
        let (_, out) = run1("hflip", "", &[rgb]);
        assert_eq!(out[0].planes[0].data, vec![7, 8, 9, 4, 5, 6, 1, 2, 3]);
        for fmt in flip_formats() {
            for (w, h) in [(16, 12), (7, 5), (700, 300)] {
                let src = pattern(fmt, w, h, 9);
                let (_, once) = run1("hflip", "", &[src.clone()]);
                assert!(once[0].to_packed_bytes() != src.to_packed_bytes());
                let (_, twice) = run1("hflip", "", &[once[0].clone()]);
                assert!(twice[0].to_packed_bytes() == src.to_packed_bytes(), "hflip {fmt}");
                let (_, v1) = run1("vflip", "", &[src.clone()]);
                let (_, v2) = run1("vflip", "", &[v1[0].clone()]);
                assert!(v2[0].to_packed_bytes() == src.to_packed_bytes(), "vflip {fmt}");
                if h > 1 {
                    assert!(v1[0].to_packed_bytes() != src.to_packed_bytes());
                }
            }
        }
    }

    #[test]
    fn transpose_directions() {
        let src = gray(&[&[1, 2, 3], &[4, 5, 6]], 0);
        let t = |args: &str| {
            let (li, out) = run1("transpose", args, &[src.clone()]);
            assert_eq!((li.width, li.height), (2, 3));
            out[0].planes[0].data.clone()
        };
        assert_eq!(t("0"), vec![1, 4, 2, 5, 3, 6]);
        assert_eq!(t("cclock_flip"), vec![1, 4, 2, 5, 3, 6]);
        assert_eq!(t("1"), vec![4, 1, 5, 2, 6, 3]);
        assert_eq!(t("clock"), vec![4, 1, 5, 2, 6, 3]);
        assert_eq!(t("dir=2"), vec![3, 6, 2, 5, 1, 4]);
        assert_eq!(t("cclock"), vec![3, 6, 2, 5, 1, 4]);
        assert_eq!(t("3"), vec![6, 3, 5, 2, 4, 1]);
        assert_eq!(t("clock_flip"), vec![6, 3, 5, 2, 4, 1]);
        // passthrough keeps landscape input untouched.
        let (li, out) = run1("transpose", "1:landscape", &[src.clone()]);
        assert_eq!((li.width, li.height), (3, 2));
        assert_eq!(out[0].planes[0].data, src.planes[0].data);
        let (li, _) = run1("transpose", "dir=1:passthrough=portrait", &[src.clone()]);
        assert_eq!((li.width, li.height), (2, 3));
    }

    #[test]
    fn transpose_four_times_is_identity() {
        for fmt in transpose_formats() {
            for (w, h) in [(24, 10), (350, 410)] {
                let src = pattern(fmt, w, h, 2);
                let mut cur = src.clone();
                for _ in 0..4 {
                    cur = run1("transpose", "clock", &[cur]).1.remove(0);
                }
                assert!(cur.to_packed_bytes() == src.to_packed_bytes(), "{fmt}");
                let (_, a) = run1("transpose", "clock", &[src.clone()]);
                let (_, b) = run1("transpose", "cclock", &[a[0].clone()]);
                assert!(b[0].to_packed_bytes() == src.to_packed_bytes(), "{fmt}");
            }
        }
    }

    #[test]
    fn rotate_quarter_turn_matches_transpose() {
        let src = pattern(PixelFormat::Gray8, 16, 16, 4);
        let (_, r) = run1("rotate", "PI/2", &[src.clone()]);
        let (_, t) = run1("transpose", "clock", &[src.clone()]);
        assert_eq!(r[0].planes[0].data, t[0].planes[0].data);
        let (_, r) = run1("rotate", "angle=-PI/2:bilinear=0", &[src.clone()]);
        let (_, t) = run1("transpose", "cclock", &[src.clone()]);
        assert_eq!(r[0].planes[0].data, t[0].planes[0].data);
        let (_, r) = run1("rotate", "0", &[src.clone()]);
        assert_eq!(r[0].planes[0].data, src.planes[0].data);
        let (_, r) = run1("rotate", "PI", &[src.clone()]);
        let mut want = src.planes[0].data.clone();
        want.reverse();
        assert_eq!(r[0].planes[0].data, want);
    }

    #[test]
    fn rotate_output_size_and_fill() {
        let src = flat(PixelFormat::Rgb24, 40, 20, [255, 255, 255, 255]);
        let (li, out) = run1("rotate", "PI/4:ow=rotw(PI/4):oh=roth(PI/4):c=red", &[src.clone()]);
        assert_eq!((li.width, li.height), (42, 42));
        let px = |f: &VideoFrame, x: usize, y: usize| {
            let o = (y * f.width + x) * 3;
            [f.planes[0].data[o], f.planes[0].data[o + 1], f.planes[0].data[o + 2]]
        };
        assert_eq!(px(&out[0], 0, 0), [255, 0, 0]);
        assert_eq!(px(&out[0], 21, 21), [255, 255, 255]);
        let (li, _) = run1("rotate", "a=PI/2:ow=ih:oh=iw", &[src.clone()]);
        assert_eq!((li.width, li.height), (20, 40));
        // Angle expressions may use n and t.
        let (_, out) =
            run1("rotate", "n*PI", &[pattern(PixelFormat::Gray8, 8, 8, 0), pattern(PixelFormat::Gray8, 8, 8, 0)]);
        assert_ne!(out[0].planes[0].data, out[1].planes[0].data);
        for fmt in rotate_formats() {
            let f = flat(fmt, 20, 12, [10, 200, 90, 255]);
            let (_, out) = run1("rotate", "0.3:c=0x0AC85A", &[f.clone()]);
            assert!(out[0].to_packed_bytes() == f.to_packed_bytes(), "{fmt}");
        }
    }

    #[test]
    fn aspect_filters() {
        let src = pattern(PixelFormat::Yuv420p, 720, 576, 0);
        let (li, out) = run1("setsar", "16/15", &[src.clone()]);
        assert_eq!(li.sar, Rational::new(16, 15));
        assert_eq!(out[0].sar, Rational::new(16, 15));
        let (li, _) = run1("setsar", "sar=1", &[src.clone()]);
        assert_eq!(li.sar, Rational::new(1, 1));
        let (li, _) = run1("setsar", "16:15", &[src.clone()]);
        assert_eq!(li.sar, Rational::new(16, 15));
        let (li, _) = run1("setdar", "16/9", &[src.clone()]);
        assert_eq!(li.sar, Rational::new(64, 45));
        let (li, _) = run1("setdar", "dar=4/3", &[src.clone()]);
        assert_eq!(li.sar, Rational::new(16, 15));
        let (li, _) = run1("setdar", "16:9", &[src.clone()]);
        assert_eq!(li.sar, Rational::new(64, 45));
        let (li, _) = run1("setdar", "r=1.77777:max=1000", &[src]);
        assert!((li.sar.as_f64() - 64.0 / 45.0).abs() < 1e-3);
    }

    #[test]
    fn format_and_null() {
        let src = pattern(PixelFormat::Rgb24, 8, 8, 1);
        let (li, out) = run1("format", "yuv420p", &[src.clone()]);
        assert_eq!(li.pix_fmt, PixelFormat::Yuv420p);
        assert_eq!(out[0].format, PixelFormat::Yuv420p);
        let (li, out) = run1("format", "pix_fmts=yuv420p|rgb24", &[src.clone()]);
        assert_eq!(li.pix_fmt, PixelFormat::Rgb24);
        assert_eq!(out[0].to_packed_bytes(), src.to_packed_bytes());
        let (li, out) = run1("format", "yuvj420p", &[src.clone()]);
        assert_eq!(li.color.range, ColorRange::Full);
        assert!(out[0].color.is_full());
        let f = reg().make_filter("format", "gray|bgra").unwrap();
        assert_eq!(f.accepted_pix_fmts(0), Some(vec![PixelFormat::Gray8, PixelFormat::Bgra]));
        assert!(reg().make_filter("format", "nonsense").is_err());
        let (li, out) = run1("noformat", "rgb24", &[src.clone()]);
        assert_ne!(li.pix_fmt, PixelFormat::Rgb24);
        assert_eq!(out[0].format, li.pix_fmt);
        for name in ["null", "copy"] {
            let (li, out) = run1(name, "", &[src.clone()]);
            assert_eq!(li, link_of(&src));
            assert_eq!(out[0].to_packed_bytes(), src.to_packed_bytes());
        }
    }
    #[test]
    fn reverse_bytes_matches_plain_reverse() {
        for n in [0usize, 1, 2, 15, 16, 31, 32, 33, 47, 48, 63, 64, 65, 100, 641, 1280] {
            let src: Vec<u8> = (0..n).map(|i| (i * 7 + 3) as u8).collect();
            let mut a = src.clone();
            let mut b = src.clone();
            reverse_bytes(&mut a);
            b.reverse();
            assert_eq!(a, b, "length {n}");
        }
        // Every tier of the x86-64 kernels, every length around their block sizes.
        #[cfg(target_arch = "x86_64")]
        for t in fffmpeg_core::cpu::available() {
            for n in (0usize..200).chain([255, 256, 257, 641, 1280]) {
                let src: Vec<u8> = (0..n).map(|i| (i * 7 + 3) as u8).collect();
                let mut a = src.clone();
                let mut b = src.clone();
                reverse_bytes_tier(t, &mut a);
                b.reverse();
                assert_eq!(a, b, "length {n} {t:?}");
            }
        }
    }

    #[test]
    fn crop_in_place_equals_copy() {
        for fmt in [PixelFormat::Yuv420p, PixelFormat::Yuv444p, PixelFormat::Rgb24, PixelFormat::Gray8] {
            for (x, y, w, h) in [(0usize, 0usize, 64usize, 48usize), (16, 8, 32, 24), (0, 4, 62, 30), (2, 0, 40, 48)] {
                let src = crate::testutil::pattern(fmt, 64, 48, 5);
                let want = util::crop_frame(&src, x, y, w, h);
                let mut got = src.clone();
                assert!(util::crop_in_place(&mut got, x, y, w, h));
                assert_eq!((got.width, got.height), (w, h));
                assert_eq!(got.to_packed_bytes(), want.to_packed_bytes(), "{fmt} {x},{y} {w}x{h}");
                for (p, pl) in got.planes.iter().enumerate() {
                    assert_eq!(pl.stride, fmt.plane_row_bytes(p, w));
                    assert_eq!(pl.data.len(), pl.stride * fmt.plane_height(p, h));
                }
            }
        }
        // A rectangle outside the picture is refused and the frame left alone.
        let src = crate::testutil::pattern(PixelFormat::Yuv420p, 64, 48, 1);
        let mut f = src.clone();
        assert!(!util::crop_in_place(&mut f, 40, 0, 64, 48));
        assert_eq!(f.to_packed_bytes(), src.to_packed_bytes());
    }
}
