//! `xfade`: cross fade from one video to another.
//!
//! Timing follows ffmpeg: the first input passes through until `offset`, the transition
//! takes `duration` (its first frame is still the pure first input, its last frame the
//! pure second input), then the second input continues with shifted timestamps. Frames
//! of the two inputs are paired in arrival order during the transition.
//!
//! Like ffmpeg the filter works on 4:4:4 planar formats only (the graph converts), and
//! the arithmetic is done in single precision with truncation, which is what makes the
//! output identical to the reference for the plain transitions.
use crate::common::{check_frame, check_known, madd, normalize_planes, opt, opt_time};
use fffmpeg_core::cpu::{self, Tier};
use fffmpeg_core::expr::Expr;
use fffmpeg_core::{
    flog, rescale, Error, Filter, FilterOutput, Frame, LinkInfo, MediaType, Options, PixelFormat, Plane, Rational,
    Result, VideoFrame,
};
use rayon::prelude::*;
use std::collections::VecDeque;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Transition {
    Custom,
    Fade,
    WipeLeft,
    WipeRight,
    WipeUp,
    WipeDown,
    SlideLeft,
    SlideRight,
    SlideUp,
    SlideDown,
    CircleCrop,
    RectCrop,
    Distance,
    FadeBlack,
    FadeWhite,
    Radial,
    SmoothLeft,
    SmoothRight,
    SmoothUp,
    SmoothDown,
    CircleOpen,
    CircleClose,
    VertOpen,
    VertClose,
    HorzOpen,
    HorzClose,
    Dissolve,
    Pixelize,
    DiagTl,
    DiagTr,
    DiagBl,
    DiagBr,
    HlSlice,
    HrSlice,
    VuSlice,
    VdSlice,
    HBlur,
    FadeGrays,
    WipeTl,
    WipeTr,
    WipeBl,
    WipeBr,
    SqueezeH,
    SqueezeV,
    ZoomIn,
    FadeFast,
    FadeSlow,
    HlWind,
    HrWind,
    VuWind,
    VdWind,
    CoverLeft,
    CoverRight,
    CoverUp,
    CoverDown,
    RevealLeft,
    RevealRight,
    RevealUp,
    RevealDown,
}

/// Names in ffmpeg's numbering (`custom` is -1, `fade` 0, ...).
pub const TRANSITIONS: &[(&str, Transition)] = {
    use Transition::*;
    &[
        ("custom", Custom),
        ("fade", Fade),
        ("wipeleft", WipeLeft),
        ("wiperight", WipeRight),
        ("wipeup", WipeUp),
        ("wipedown", WipeDown),
        ("slideleft", SlideLeft),
        ("slideright", SlideRight),
        ("slideup", SlideUp),
        ("slidedown", SlideDown),
        ("circlecrop", CircleCrop),
        ("rectcrop", RectCrop),
        ("distance", Distance),
        ("fadeblack", FadeBlack),
        ("fadewhite", FadeWhite),
        ("radial", Radial),
        ("smoothleft", SmoothLeft),
        ("smoothright", SmoothRight),
        ("smoothup", SmoothUp),
        ("smoothdown", SmoothDown),
        ("circleopen", CircleOpen),
        ("circleclose", CircleClose),
        ("vertopen", VertOpen),
        ("vertclose", VertClose),
        ("horzopen", HorzOpen),
        ("horzclose", HorzClose),
        ("dissolve", Dissolve),
        ("pixelize", Pixelize),
        ("diagtl", DiagTl),
        ("diagtr", DiagTr),
        ("diagbl", DiagBl),
        ("diagbr", DiagBr),
        ("hlslice", HlSlice),
        ("hrslice", HrSlice),
        ("vuslice", VuSlice),
        ("vdslice", VdSlice),
        ("hblur", HBlur),
        ("fadegrays", FadeGrays),
        ("wipetl", WipeTl),
        ("wipetr", WipeTr),
        ("wipebl", WipeBl),
        ("wipebr", WipeBr),
        ("squeezeh", SqueezeH),
        ("squeezev", SqueezeV),
        ("zoomin", ZoomIn),
        ("fadefast", FadeFast),
        ("fadeslow", FadeSlow),
        ("hlwind", HlWind),
        ("hrwind", HrWind),
        ("vuwind", VuWind),
        ("vdwind", VdWind),
        ("coverleft", CoverLeft),
        ("coverright", CoverRight),
        ("coverup", CoverUp),
        ("coverdown", CoverDown),
        ("revealleft", RevealLeft),
        ("revealright", RevealRight),
        ("revealup", RevealUp),
        ("revealdown", RevealDown),
    ]
};

fn parse_transition(s: &str) -> Result<Transition> {
    let s = s.trim();
    if let Some((_, t)) = TRANSITIONS.iter().find(|(n, _)| *n == s) {
        return Ok(*t);
    }
    if let Ok(n) = s.parse::<i64>() {
        if (-1..=57).contains(&n) {
            return Ok(TRANSITIONS[(n + 1) as usize].1);
        }
    }
    Err(Error::arg(format!("xfade: unknown transition '{s}'")))
}

/// One sample of a plane: 8 bit, or 9..16 bit stored in `u16`.
pub trait Sample: Copy + Send + Sync + Default + PartialEq {
    fn f(self) -> f32;
    /// C's float → integer conversion: truncate (saturating instead of undefined).
    fn from_f(v: f32) -> Self;
    /// The same for what lies between two samples: one conversion for whole vectors, without the
    /// checks that each number needs otherwise.
    fn from_mix(v: f32) -> Self;
}

/// `v` without its fraction, from 0 to 65535.
#[allow(clippy::manual_clamp)]
#[inline(always)]
fn whole(v: f32) -> i32 {
    // (`max` makes a number even of a NaN)
    let v = v.max(0.0).min(65535.0);
    // SAFETY: finite and within `i32`, see above.
    unsafe { v.to_int_unchecked::<i32>() }
}
impl Sample for u8 {
    #[inline(always)]
    fn f(self) -> f32 {
        self as f32
    }
    #[inline(always)]
    fn from_f(v: f32) -> u8 {
        v as u8
    }
    #[inline(always)]
    fn from_mix(v: f32) -> u8 {
        whole(v).min(255) as u8
    }
}
impl Sample for u16 {
    #[inline(always)]
    fn f(self) -> f32 {
        self as f32
    }
    #[inline(always)]
    fn from_f(v: f32) -> u16 {
        v as u16
    }
    #[inline(always)]
    fn from_mix(v: f32) -> u16 {
        whole(v) as u16
    }
}

/// `a * m + b * (1 - m)`. The reference build for arm64 contracts the first product
/// into a fused multiply-add (C's default there), which decides the last bit before the
/// truncation; other targets have no fused operation to contract to.
#[inline(always)]
fn mix(a: f32, b: f32, m: f32) -> f32 {
    madd(a, m, b * (1.0 - m))
}

#[inline(always)]
fn fract(a: f32) -> f32 {
    a - a.floor()
}

#[inline(always)]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline(always)]
fn frand(x: i32, y: i32) -> f32 {
    let r = madd(x as f32, 12.9898, y as f32 * 78.233).sin() * 43758.545;
    r - r.floor()
}

/// The two pictures of one transition step, one tightly packed slice per plane.
pub struct Pair<'a, T: Sample> {
    pub a: Vec<&'a [T]>,
    pub b: Vec<&'a [T]>,
    pub astride: usize,
    pub bstride: usize,
    pub w: usize,
    pub h: usize,
    /// Largest sample value.
    pub max: f32,
    pub black: [f32; 4],
    pub white: [f32; 4],
    pub is_rgb: bool,
}

impl<T: Sample> Pair<'_, T> {
    #[inline(always)]
    fn a(&self, p: usize, x: usize, y: usize) -> T {
        self.a[p][y * self.astride + x]
    }
    #[inline(always)]
    fn b(&self, p: usize, x: usize, y: usize) -> T {
        self.b[p][y * self.bstride + x]
    }
    fn planes(&self) -> usize {
        self.a.len()
    }
}

/// Fill every output plane with `f(plane, x, y)`.
fn fill<T: Sample, F>(dst: &mut [Vec<T>], w: usize, f: F)
where
    F: Fn(usize, usize, usize) -> T + Sync,
{
    fill_rows(dst, w, |p, y, r| {
        for (x, o) in r.iter_mut().enumerate() {
            *o = f(p, x, y);
        }
    });
}

/// Call `f(plane, y, row)` for every row of every output plane, on several threads: all planes
/// in one go, since waking the others takes its time, too.
fn fill_rows<T: Sample, F>(dst: &mut [Vec<T>], w: usize, f: F)
where
    F: Fn(usize, usize, &mut [T]) + Sync,
{
    let samples: usize = dst.iter().map(|p| p.len()).sum();
    let n = ((8 << 10) / w.max(1)).max(1);
    let band = |(p, i, rows): (usize, usize, &mut [T])| {
        for (dy, r) in rows.chunks_mut(w).enumerate() {
            f(p, i * n + dy, r);
        }
    };
    let bands =
        dst.iter_mut().enumerate().flat_map(|(p, d)| d.chunks_mut(w * n).enumerate().map(move |(i, r)| (p, i, r)));
    if samples >= 64 * 64 {
        bands.collect::<Vec<_>>().into_par_iter().for_each(band);
    } else {
        bands.for_each(band);
    }
}

/// One row of `fade`: `a * m + b * (1 - m)`.
fn fade_row<T: Sample>(tier: Tier, out: &mut [T], a: &[T], b: &[T], m: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        #[target_feature(enable = "avx2")]
        fn avx2<T: Sample>(out: &mut [T], a: &[T], b: &[T], m: f32) {
            fade_row_portable(out, a, b, m)
        }
        if tier.min(cpu::detected()) >= Tier::Avx2 {
            // SAFETY: the running CPU supports AVX2 (`cpu::detected` says so).
            return unsafe { avx2(out, a, b, m) };
        }
    }
    let _ = tier;
    fade_row_portable(out, a, b, m)
}

#[inline(always)]
fn fade_row_portable<T: Sample>(out: &mut [T], a: &[T], b: &[T], m: f32) {
    for ((o, &a), &b) in out.iter_mut().zip(a).zip(b) {
        *o = T::from_mix(mix(a.f(), b.f(), m));
    }
}

/// Position in a row / column for the sliding transitions: `(index, from_second)`.
#[inline(always)]
fn slide_pos(z: i32, x: usize, n: usize) -> (usize, bool) {
    let zx = z + x as i32;
    let n = n as i32;
    let zz = zx.rem_euclid(n);
    (zz as usize, zx >= 0 && zx < n)
}

/// Render one transition step. `progress` runs from 1 (first input) to 0 (second).
pub fn render<T: Sample>(tr: Transition, s: &Pair<'_, T>, dst: &mut [Vec<T>], progress: f32, custom: Option<&Expr>) {
    use Transition::*;
    let (w, h) = (s.w, s.h);
    let (wf, hf) = (w as f32, h as f32);
    let pr = progress;
    // `width / 2` is an integer division in the reference.
    let (w2, h2) = ((w / 2) as f32, (h / 2) as f32);
    let nb = s.planes();
    match tr {
        Custom => {
            if let Some(e) = custom {
                // a0..a3 / b0..b3: a plane of the first / second input at (x, y), bilinear
                // between samples, coordinates held inside the picture.
                let pix = |second: bool, plane: usize, fx: f64, fy: f64| -> f64 {
                    if plane >= nb || !fx.is_finite() || !fy.is_finite() {
                        return 0.0;
                    }
                    let at = |x: usize, y: usize| -> f64 {
                        (if second { s.b(plane, x, y) } else { s.a(plane, x, y) }).f() as f64
                    };
                    let x0 = (fx.floor().max(0.0) as usize).min(w.saturating_sub(2));
                    let y0 = (fy.floor().max(0.0) as usize).min(h.saturating_sub(2));
                    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
                    let (tx, ty) = ((fx - x0 as f64).clamp(0.0, 1.0), (fy - y0 as f64).clamp(0.0, 1.0));
                    (1.0 - ty) * ((1.0 - tx) * at(x0, y0) + tx * at(x1, y0))
                        + ty * ((1.0 - tx) * at(x0, y1) + tx * at(x1, y1))
                };
                fill(dst, w, |p, x, y| {
                    let mut st = fffmpeg_core::expr::ExprState::new();
                    let v = e.eval_full(
                        &[
                            x as f64,
                            y as f64,
                            w as f64,
                            h as f64,
                            s.a(p, x, y).f() as f64,
                            s.b(p, x, y).f() as f64,
                            p as f64,
                            pr as f64,
                        ],
                        &mut st,
                        &mut |f, args| pix(f >= 4, f % 4, args[0], args[1]),
                    );
                    // The double is truncated directly (not rounded to float first).
                    T::from_f(v.trunc() as f32)
                });
            } else {
                fill(dst, w, |p, x, y| s.b(p, x, y));
            }
        }
        Fade => fill_rows(dst, w, |p, y, r| {
            let (a, b) = (&s.a[p][y * s.astride..][..r.len()], &s.b[p][y * s.bstride..][..r.len()]);
            fade_row(cpu::tier(), r, a, b, pr);
        }),
        WipeLeft | WipeRight => {
            // (up to and including column `z` one picture, then the other)
            let z = (wf * if tr == WipeLeft { pr } else { 1.0 - pr }) as i32;
            let n = (z + 1).clamp(0, w as i32) as usize;
            fill_rows(dst, w, |p, y, r| {
                let (a, b) = (&s.a[p][y * s.astride..][..w], &s.b[p][y * s.bstride..][..w]);
                let (first, second) = if tr == WipeLeft { (a, b) } else { (b, a) };
                r[..n].copy_from_slice(&first[..n]);
                r[n..].copy_from_slice(&second[n..]);
            });
        }
        WipeUp | WipeDown => {
            let z = (hf * if tr == WipeUp { pr } else { 1.0 - pr }) as i32;
            fill_rows(dst, w, |p, y, r| {
                let (a, b) = (&s.a[p][y * s.astride..][..w], &s.b[p][y * s.bstride..][..w]);
                r.copy_from_slice(if (y as i32 > z) == (tr == WipeUp) { b } else { a });
            });
        }
        SlideLeft | SlideRight => {
            let z = if tr == SlideLeft { (-pr * wf) as i32 } else { (pr * wf) as i32 };
            fill(dst, w, |p, x, y| {
                let (zz, second) = slide_pos(z, x, w);
                if second {
                    s.b(p, zz, y)
                } else {
                    s.a(p, zz, y)
                }
            });
        }
        SlideUp | SlideDown => {
            let z = if tr == SlideUp { (-pr * hf) as i32 } else { (pr * hf) as i32 };
            fill(dst, w, |p, x, y| {
                let (zz, second) = slide_pos(z, y, h);
                if second {
                    s.b(p, x, zz)
                } else {
                    s.a(p, x, zz)
                }
            });
        }
        CoverLeft | CoverRight => {
            let z = if tr == CoverLeft { (-pr * wf) as i32 } else { (pr * wf) as i32 };
            fill(dst, w, |p, x, y| {
                let (zz, second) = slide_pos(z, x, w);
                if second {
                    s.b(p, zz, y)
                } else {
                    s.a(p, x, y)
                }
            });
        }
        CoverUp | CoverDown => {
            let z = if tr == CoverUp { (-pr * hf) as i32 } else { (pr * hf) as i32 };
            fill(dst, w, |p, x, y| {
                let (zz, second) = slide_pos(z, y, h);
                if second {
                    s.b(p, x, zz)
                } else {
                    s.a(p, x, y)
                }
            });
        }
        RevealLeft | RevealRight => {
            let z = if tr == RevealLeft { (-pr * wf) as i32 } else { (pr * wf) as i32 };
            fill(dst, w, |p, x, y| {
                let (zz, second) = slide_pos(z, x, w);
                if second {
                    s.b(p, x, y)
                } else {
                    s.a(p, zz, y)
                }
            });
        }
        RevealUp | RevealDown => {
            let z = if tr == RevealUp { (-pr * hf) as i32 } else { (pr * hf) as i32 };
            fill(dst, w, |p, x, y| {
                let (zz, second) = slide_pos(z, y, h);
                if second {
                    s.b(p, x, y)
                } else {
                    s.a(p, x, zz)
                }
            });
        }
        CircleCrop => {
            let z = (2.0 * (pr - 0.5).abs()).powf(3.0) * w2.hypot(h2);
            fill(dst, w, |p, x, y| {
                let dist = (x as f32 - w2).hypot(y as f32 - h2);
                if z < dist {
                    T::from_f(s.black[p])
                } else if pr < 0.5 {
                    s.b(p, x, y)
                } else {
                    s.a(p, x, y)
                }
            });
        }
        RectCrop => {
            let zh = ((pr - 0.5).abs() * hf) as i32;
            let zw = ((pr - 0.5).abs() * wf) as i32;
            fill(dst, w, |p, x, y| {
                let inside = (x as i32 - (w / 2) as i32).abs() < zw && (y as i32 - (h / 2) as i32).abs() < zh;
                if !inside {
                    T::from_f(s.black[p])
                } else if pr < 0.5 {
                    s.b(p, x, y)
                } else {
                    s.a(p, x, y)
                }
            });
        }
        Distance => {
            fill(dst, w, |p, x, y| {
                let mut dist = 0.0f32;
                for q in 0..nb {
                    let d = s.a(q, x, y).f() / s.max - s.b(q, x, y).f() / s.max;
                    dist += d * d;
                }
                let dist = if dist.sqrt() <= pr { 1.0 } else { 0.0 };
                let (a, b) = (s.a(p, x, y).f(), s.b(p, x, y).f());
                T::from_f(mix(mix(a, b, dist), b, pr))
            });
        }
        FadeBlack | FadeWhite => {
            let phase = 0.2f32;
            let bg = if tr == FadeBlack { s.black } else { s.white };
            let s0 = smoothstep(1.0 - phase, 1.0, pr);
            let s1 = smoothstep(phase, 1.0, pr);
            fill(dst, w, |p, x, y| {
                let (a, b) = (s.a(p, x, y).f(), s.b(p, x, y).f());
                T::from_f(mix(mix(a, bg[p], s0), mix(bg[p], b, s1), pr))
            });
        }
        Radial => {
            fill(dst, w, |p, x, y| {
                let smooth = ((x as f32 - w2).atan2(y as f32 - h2) as f64
                    - (pr - 0.5) as f64 * (std::f64::consts::PI * 2.5)) as f32;
                T::from_f(mix(s.b(p, x, y).f(), s.a(p, x, y).f(), smoothstep(0.0, 1.0, smooth)))
            });
        }
        SmoothLeft | SmoothRight | SmoothUp | SmoothDown => {
            fill(dst, w, |p, x, y| {
                let smooth = match tr {
                    SmoothLeft => 1.0 + x as f32 / wf - pr * 2.0,
                    SmoothRight => 1.0 + (w - 1 - x) as f32 / wf - pr * 2.0,
                    SmoothUp => 1.0 + y as f32 / hf - pr * 2.0,
                    _ => 1.0 + (h - 1 - y) as f32 / hf - pr * 2.0,
                };
                T::from_f(mix(s.b(p, x, y).f(), s.a(p, x, y).f(), smoothstep(0.0, 1.0, smooth)))
            });
        }
        CircleOpen | CircleClose => {
            let z = w2.hypot(h2);
            let pp = if tr == CircleOpen { (pr - 0.5) * 3.0 } else { (1.0 - pr - 0.5) * 3.0 };
            fill(dst, w, |p, x, y| {
                let smooth = (x as f32 - w2).hypot(y as f32 - h2) / z + pp;
                let m = smoothstep(0.0, 1.0, smooth);
                let (a, b) = (s.a(p, x, y).f(), s.b(p, x, y).f());
                T::from_f(if tr == CircleOpen { mix(a, b, m) } else { mix(b, a, m) })
            });
        }
        VertOpen | VertClose | HorzOpen | HorzClose => {
            let (wh, hh) = (wf / 2.0, hf / 2.0);
            fill(dst, w, |p, x, y| {
                let smooth = match tr {
                    VertOpen => 2.0 - ((x as f32 - wh) / wh).abs() - pr * 2.0,
                    VertClose => 1.0 + ((x as f32 - wh) / wh).abs() - pr * 2.0,
                    HorzOpen => 2.0 - ((y as f32 - hh) / hh).abs() - pr * 2.0,
                    _ => 1.0 + ((y as f32 - hh) / hh).abs() - pr * 2.0,
                };
                T::from_f(mix(s.b(p, x, y).f(), s.a(p, x, y).f(), smoothstep(0.0, 1.0, smooth)))
            });
        }
        Dissolve => {
            fill(dst, w, |p, x, y| {
                let smooth = frand(x as i32, y as i32) * 2.0 + pr * 2.0 - 1.5;
                if smooth >= 0.5 {
                    s.a(p, x, y)
                } else {
                    s.b(p, x, y)
                }
            });
        }
        Pixelize => {
            let dist = pr.min(1.0 - pr);
            let dist = (dist * 50.0).ceil() / 50.0;
            let sqx = 2.0 * dist * w.min(h) as f32 / 20.0;
            let sqy = sqx;
            fill(dst, w, |p, x, y| {
                let sx = if dist > 0.0 { (((x as f32 / sqx).floor() + 0.5) * sqx).min(wf - 1.0) as usize } else { x };
                let sy = if dist > 0.0 { (((y as f32 / sqy).floor() + 0.5) * sqy).min(hf - 1.0) as usize } else { y };
                let (sx, sy) = (sx.min(w - 1), sy.min(h - 1));
                T::from_f(mix(s.a(p, sx, sy).f(), s.b(p, sx, sy).f(), pr))
            });
        }
        DiagTl | DiagTr | DiagBl | DiagBr => {
            fill(dst, w, |p, x, y| {
                let fx = match tr {
                    DiagTl | DiagBl => x as f32 / wf,
                    _ => (w - 1 - x) as f32 / wf,
                };
                let ny = match tr {
                    DiagTl | DiagTr => y as f32,
                    _ => (h - 1 - y) as f32,
                };
                // `x / w * y / h` associates to the left.
                let smooth = 1.0 + fx * ny / hf - pr * 2.0;
                T::from_f(mix(s.b(p, x, y).f(), s.a(p, x, y).f(), smoothstep(0.0, 1.0, smooth)))
            });
        }
        HlSlice | HrSlice | VuSlice | VdSlice => {
            fill(dst, w, |p, x, y| {
                let xx = match tr {
                    HlSlice => x as f32 / wf,
                    HrSlice => (w - 1 - x) as f32 / wf,
                    VuSlice => y as f32 / hf,
                    _ => (h - 1 - y) as f32 / hf,
                };
                let smooth = smoothstep(-0.5, 0.0, xx - pr * 1.5);
                let ss = if smooth <= fract(10.0 * xx) { 0.0 } else { 1.0 };
                T::from_f(mix(s.b(p, x, y).f(), s.a(p, x, y).f(), ss))
            });
        }
        HBlur => hblur(s, dst, pr),
        FadeGrays => {
            let phase = 0.2f32;
            let s0 = smoothstep(1.0 - phase, 1.0, pr);
            let s1 = smoothstep(phase, 1.0, pr);
            let mid = (s.max + 1.0) / 2.0;
            fill(dst, w, |p, x, y| {
                let (a, b) = (s.a(p, x, y).f(), s.b(p, x, y).f());
                let (ga, gb) = if s.is_rgb {
                    if p < 3 {
                        let mut sa = 0.0f32;
                        let mut sb = 0.0f32;
                        for q in 0..nb.min(3) {
                            sa += s.a(q, x, y).f();
                            sb += s.b(q, x, y).f();
                        }
                        ((sa / 3.0).trunc(), (sb / 3.0).trunc())
                    } else {
                        (a, b)
                    }
                } else if p == 1 || p == 2 {
                    (mid, mid)
                } else {
                    (a, b)
                };
                T::from_f(mix(mix(a, ga, s0), mix(gb, b, s1), pr))
            });
        }
        WipeTl | WipeTr | WipeBl | WipeBr => {
            let (zw, zh) = match tr {
                WipeTl => ((wf * pr) as i32, (hf * pr) as i32),
                WipeTr => ((wf * (1.0 - pr)) as i32, (hf * pr) as i32),
                WipeBl => ((wf * pr) as i32, (hf * (1.0 - pr)) as i32),
                _ => ((wf * (1.0 - pr)) as i32, (hf * (1.0 - pr)) as i32),
            };
            fill(dst, w, |p, x, y| {
                let (x_, y_) = (x as i32, y as i32);
                let first = match tr {
                    WipeTl => y_ <= zh && x_ <= zw,
                    WipeTr => y_ <= zh && x_ > zw,
                    WipeBl => y_ > zh && x_ <= zw,
                    _ => y_ > zh && x_ > zw,
                };
                if first {
                    s.a(p, x, y)
                } else {
                    s.b(p, x, y)
                }
            });
        }
        SqueezeH => {
            fill(dst, w, |p, x, y| {
                let z = 0.5 + (y as f32 / hf - 0.5) / pr;
                if z < 0.0 || z > 1.0 {
                    s.b(p, x, y)
                } else {
                    // NaN (the centre line at the very end) converts to 0, as on arm64.
                    let yy = ((z * (hf - 1.0)).round_ties_even() as usize).min(h - 1);
                    s.a(p, x, yy)
                }
            });
        }
        SqueezeV => {
            fill(dst, w, |p, x, y| {
                let z = 0.5 + (x as f32 / wf - 0.5) / pr;
                if z < 0.0 || z > 1.0 {
                    s.b(p, x, y)
                } else {
                    let xx = ((z * (wf - 1.0)).round_ties_even() as usize).min(w - 1);
                    s.a(p, xx, y)
                }
            });
        }
        ZoomIn => {
            let zf = smoothstep(0.5, 1.0, pr);
            let m = smoothstep(0.0, 0.5, pr);
            fill(dst, w, |p, x, y| {
                let zv = (y as f32 / hf - 0.5) * zf + 0.5;
                let zu = (x as f32 / wf - 0.5) * zf + 0.5;
                let iz = ((zv * (hf - 1.0)).ceil() as usize).min(h - 1);
                let iu = ((zu * (wf - 1.0)).ceil() as usize).min(w - 1);
                T::from_f(mix(s.a(p, iu, iz).f(), s.b(p, x, y).f(), m))
            });
        }
        FadeFast | FadeSlow => {
            let imax = 1.0 / s.max;
            fill(dst, w, |p, x, y| {
                let (a, b) = (s.a(p, x, y).f(), s.b(p, x, y).f());
                let d = (a - b).abs() * imax;
                let e = if tr == FadeFast { 1.0 + (1.0 + d).ln() } else { 1.0 + (2.0 - d).ln() };
                T::from_f(mix(a, b, pr.powf(e)))
            });
        }
        HlWind | HrWind | VuWind | VdWind => {
            fill(dst, w, |p, x, y| {
                let (r, f) = match tr {
                    HlWind => (frand(0, y as i32), 1.0 - x as f32 / wf),
                    HrWind => (frand(0, y as i32), x as f32 / wf),
                    VuWind => (frand(x as i32, 0), 1.0 - y as f32 / hf),
                    _ => (frand(x as i32, 0), y as f32 / hf),
                };
                let m = smoothstep(0.0, -0.2, madd(-(1.0 - pr), 1.0 + 0.2, madd(f, 1.0 - 0.2, 0.2 * r)));
                T::from_f(mix(s.b(p, x, y).f(), s.a(p, x, y).f(), m))
            });
        }
    }
}

/// `hblur`: both pictures are box-blurred horizontally with a radius that grows to
/// half the width in the middle of the transition, then mixed.
fn hblur<T: Sample>(s: &Pair<'_, T>, dst: &mut [Vec<T>], pr: f32) {
    let (w, h) = (s.w, s.h);
    let prog = if pr <= 0.5 { pr * 2.0 } else { (1.0 - pr) * 2.0 };
    let size = (1.0 + (w / 2) as f32 * prog) as usize;
    let size = size.clamp(1, w.max(1));
    for (p, plane) in dst.iter_mut().enumerate() {
        plane.par_chunks_mut(w).enumerate().take(h).for_each(|(y, row)| {
            let mut sum0 = 0.0f32;
            let mut sum1 = 0.0f32;
            let mut cnt = size as f32;
            for x in 0..size {
                sum0 += s.a(p, x, y).f();
                sum1 += s.b(p, x, y).f();
            }
            for (x, o) in row.iter_mut().enumerate() {
                *o = T::from_f(mix(sum0 / cnt, sum1 / cnt, pr));
                if x + size < w {
                    sum0 += s.a(p, x + size, y).f() - s.a(p, x, y).f();
                    sum1 += s.b(p, x + size, y).f() - s.b(p, x, y).f();
                } else {
                    sum0 -= s.a(p, x, y).f();
                    sum1 -= s.b(p, x, y).f();
                    cnt -= 1.0;
                }
            }
        });
    }
}

// ---------------------------------------------------------------------------------------
// The filter
// ---------------------------------------------------------------------------------------

const FORMATS: &[PixelFormat] = &[
    PixelFormat::Yuva444p,
    PixelFormat::Yuv444p,
    PixelFormat::Gbrap,
    PixelFormat::Gbrp,
    PixelFormat::Gray8,
    PixelFormat::Yuv444p10le,
    PixelFormat::Yuv444p12le,
    PixelFormat::Yuv444p16le,
    PixelFormat::Gray16le,
    PixelFormat::Yuva444p10le,
    PixelFormat::Gray10le,
    PixelFormat::Gray12le,
    PixelFormat::Gbrp10le,
    PixelFormat::Gbrap10le,
    PixelFormat::Gbrp12le,
    PixelFormat::Gbrap12le,
];

const CUSTOM_VARS: &[&str] = &["X", "Y", "W", "H", "A", "B", "PLANE", "P"];

#[derive(PartialEq)]
enum Phase {
    /// First input passes through.
    Before,
    /// Frames of both inputs are mixed.
    Mixing,
    /// Second input passes through with shifted timestamps.
    After,
    Done,
}

pub struct XFade {
    transition: Transition,
    duration_us: i64,
    offset_us: i64,
    expr: Option<Expr>,
    queues: [VecDeque<VideoFrame>; 2],
    eof: [bool; 2],
    phase: Phase,
    first_pts: Option<i64>,
    start_pts: i64,
    duration_pts: i64,
    offset_pts: i64,
    pts_offset: i64,
    last_pts: Option<i64>,
    frame_dur: i64,
    format: PixelFormat,
}

/// Pixel access functions of `expr`, in the order the evaluator reports them.
const CUSTOM_FUNCS: &[(&str, usize)] =
    &[("a0", 2), ("a1", 2), ("a2", 2), ("a3", 2), ("b0", 2), ("b1", 2), ("b2", 2), ("b3", 2)];

pub fn make(o: &Options) -> Result<Box<dyn Filter>> {
    check_known("xfade", o, &["transition", "duration", "offset", "expr"])?;
    let transition = parse_transition(opt(o, &["transition"]).unwrap_or("fade"))?;
    let duration = opt_time(o, &["duration"], 1.0)?;
    let offset = opt_time(o, &["offset"], 0.0)?;
    if !(0.0..=60.0).contains(&duration) {
        return Err(Error::arg(format!("xfade: value {duration} for option 'duration' is out of range [0 - 60]")));
    }
    let expr = match (transition, opt(o, &["expr"])) {
        (Transition::Custom, None) => return Err(Error::arg("xfade: the custom transition needs 'expr'")),
        (Transition::Custom, Some(e)) => {
            Some(Expr::parse_with(e, CUSTOM_VARS, CUSTOM_FUNCS).map_err(|e| Error::arg(format!("xfade: expr: {e}")))?)
        }
        _ => None,
    };
    Ok(Box::new(XFade {
        transition,
        duration_us: (duration * 1e6).round() as i64,
        offset_us: (offset * 1e6).round() as i64,
        expr,
        queues: [VecDeque::new(), VecDeque::new()],
        eof: [false; 2],
        phase: Phase::Before,
        first_pts: None,
        start_pts: 0,
        duration_pts: 0,
        offset_pts: 0,
        pts_offset: 0,
        last_pts: None,
        frame_dur: 1,
        format: PixelFormat::Yuv444p,
    }))
}

fn u16_plane(p: &Plane, w: usize, h: usize) -> Vec<u16> {
    let mut v = Vec::with_capacity(w * h);
    for y in 0..h {
        let row = &p.data[y * p.stride..y * p.stride + w * 2];
        v.extend(row.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])));
    }
    v
}

/// Background values of a format: `(black, white)` per plane.
fn backgrounds(fmt: PixelFormat) -> ([f32; 4], [f32; 4]) {
    let max = ((1u32 << fmt.desc().depth) - 1) as f32;
    let mid = (((1u32 << fmt.desc().depth) - 1) / 2) as f32;
    if fmt.is_yuv() {
        ([0.0, mid, mid, max], [max, mid, mid, max])
    } else {
        ([0.0, 0.0, 0.0, max], [max, max, max, max])
    }
}

impl XFade {
    fn blend(&self, a: &VideoFrame, b: &VideoFrame, progress: f32) -> Result<VideoFrame> {
        let fmt = a.format;
        let (w, h) = (a.width, a.height);
        if b.format != fmt || b.width != w || b.height != h {
            return Err(Error::invalid("xfade: the inputs changed their format or size"));
        }
        let n = fmt.desc().planes as usize;
        let (black, white) = backgrounds(fmt);
        let max = ((1u32 << fmt.desc().depth) - 1) as f32;
        let is_rgb = !fmt.is_yuv() && !fmt.is_gray();
        let mut out = VideoFrame { planes: Vec::with_capacity(n), ..crate::common::like(a) };
        out.planes.clear();
        if fmt.bytes_per_sample() == 1 {
            let pair = Pair::<u8> {
                a: a.planes.iter().map(|p| &p.data[..]).collect(),
                b: b.planes.iter().map(|p| &p.data[..]).collect(),
                astride: a.planes[0].stride,
                bstride: b.planes[0].stride,
                w,
                h,
                max,
                black,
                white,
                is_rgb,
            };
            if a.planes.iter().any(|p| p.stride != pair.astride) || b.planes.iter().any(|p| p.stride != pair.bstride) {
                return Err(Error::invalid("xfade: planes with different strides"));
            }
            let mut dst: Vec<Vec<u8>> = (0..n).map(|_| vec![0u8; w * h]).collect();
            render(self.transition, &pair, &mut dst, progress, self.expr.as_ref());
            out.planes = dst.into_iter().map(|data| Plane { data: data.into(), stride: w }).collect();
        } else {
            let av: Vec<Vec<u16>> = a.planes.iter().map(|p| u16_plane(p, w, h)).collect();
            let bv: Vec<Vec<u16>> = b.planes.iter().map(|p| u16_plane(p, w, h)).collect();
            let pair = Pair::<u16> {
                a: av.iter().map(|v| &v[..]).collect(),
                b: bv.iter().map(|v| &v[..]).collect(),
                astride: w,
                bstride: w,
                w,
                h,
                max,
                black,
                white,
                is_rgb,
            };
            let mut dst: Vec<Vec<u16>> = (0..n).map(|_| vec![0u16; w * h]).collect();
            render(self.transition, &pair, &mut dst, progress, self.expr.as_ref());
            out.planes = dst
                .into_iter()
                .map(|v| Plane { data: v.iter().flat_map(|s| s.to_le_bytes()).collect(), stride: w * 2 })
                .collect();
        }
        Ok(out)
    }

    fn run(&mut self, out: &mut FilterOutput) -> Result<()> {
        loop {
            match self.phase {
                Phase::Done => {
                    self.queues[0].clear();
                    self.queues[1].clear();
                    return Ok(());
                }
                Phase::Before => {
                    let Some(front) = self.queues[0].front() else {
                        if self.eof[0] {
                            // The first input ended before the transition: the second one
                            // follows as it is.
                            self.phase = Phase::After;
                            continue;
                        }
                        return Ok(());
                    };
                    let pts = front.pts.unwrap_or(0);
                    let first = *self.first_pts.get_or_insert(pts);
                    self.start_pts = first + self.offset_pts;
                    if pts < self.start_pts {
                        if let Some(f) = self.queues[0].pop_front() {
                            self.last_pts = f.pts;
                            out.push((0, Frame::Video(f)));
                        }
                    } else {
                        self.phase = Phase::Mixing;
                    }
                }
                Phase::Mixing => {
                    if self.queues[0].is_empty() {
                        if self.eof[0] {
                            self.phase = Phase::After;
                            continue;
                        }
                        return Ok(());
                    }
                    if self.queues[1].is_empty() {
                        if self.eof[1] {
                            self.phase = Phase::Done;
                            continue;
                        }
                        return Ok(());
                    }
                    let (Some(a), Some(b)) = (self.queues[0].pop_front(), self.queues[1].pop_front()) else {
                        return Ok(());
                    };
                    let pts = a.pts.unwrap_or(0);
                    let progress = if self.duration_pts > 0 {
                        (1.0f32 - (pts - self.start_pts) as f32 / self.duration_pts as f32).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let mut f = self.blend(&a, &b, progress)?;
                    f.pts = Some(pts);
                    self.pts_offset = pts - b.pts.unwrap_or(0);
                    self.last_pts = Some(pts);
                    out.push((0, Frame::Video(f)));
                    if pts - self.start_pts > self.duration_pts {
                        self.phase = Phase::After;
                    }
                }
                Phase::After => {
                    self.queues[0].clear();
                    let Some(mut f) = self.queues[1].pop_front() else {
                        if self.eof[1] {
                            self.phase = Phase::Done;
                            continue;
                        }
                        return Ok(());
                    };
                    f.pts = Some(f.pts.unwrap_or(0) + self.pts_offset);
                    self.last_pts = f.pts;
                    out.push((0, Frame::Video(f)));
                }
            }
        }
    }
}

impl Filter for XFade {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video, MediaType::Video]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video]
    }
    fn accepted_pix_fmts(&self, _pad: usize) -> Option<Vec<PixelFormat>> {
        Some(FORMATS.to_vec())
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        if inputs.len() != 2 {
            return Err(Error::arg("xfade: two video inputs are required"));
        }
        let (a, b) = (&inputs[0], &inputs[1]);
        let fail = |text: String| {
            flog::log(flog::ERROR, "xfade", &text);
            Err(Error::arg("xfade: failed to configure the inputs (see the message above)"))
        };
        if (a.width, a.height) != (b.width, b.height) {
            return fail(format!(
                "First input link main parameters (size {}x{}) do not match the corresponding second input link xfade parameters (size {}x{})",
                a.width, a.height, b.width, b.height
            ));
        }
        if a.time_base.reduced() != b.time_base.reduced() {
            return fail(format!(
                "First input link main timebase ({}/{}) do not match the corresponding second input link xfade timebase ({}/{})",
                a.time_base.num, a.time_base.den, b.time_base.num, b.time_base.den
            ));
        }
        if a.frame_rate.num <= 0 || a.frame_rate.den <= 0 {
            return fail("The inputs needs to be a constant frame rate; current rate of 0/0 is invalid".to_string());
        }
        if a.frame_rate.reduced() != b.frame_rate.reduced() {
            return fail(format!(
                "First input link main frame rate ({}/{}) do not match the corresponding second input link xfade frame rate ({}/{})",
                a.frame_rate.num, a.frame_rate.den, b.frame_rate.num, b.frame_rate.den
            ));
        }
        if !FORMATS.contains(&a.pix_fmt) {
            return Err(Error::arg(format!("xfade: pixel format {} is not supported", a.pix_fmt)));
        }
        self.format = a.pix_fmt;
        self.duration_pts = rescale(self.duration_us, Rational::MICROS, a.time_base);
        self.offset_pts = rescale(self.offset_us, Rational::MICROS, a.time_base);
        self.frame_dur = rescale(1, a.frame_rate.inv(), a.time_base).max(1);
        self.phase = Phase::Before;
        self.first_pts = None;
        self.pts_offset = 0;
        self.last_pts = None;
        self.eof = [false; 2];
        self.queues.iter_mut().for_each(|q| q.clear());
        Ok(vec![a.clone()])
    }
    fn push(&mut self, pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        if pad > 1 {
            return Err(Error::arg("xfade: no such input"));
        }
        if self.phase == Phase::Done {
            return Ok(());
        }
        let mut f = frame.into_video()?;
        check_frame(&f, Some(FORMATS))?;
        if f.format != self.format {
            // The inputs may arrive in two different accepted formats.
            let mut c = fffmpeg_core::pixconv::convert(&f, self.format)?;
            c.copy_props(&f);
            f = c;
        }
        normalize_planes(&mut f);
        self.queues[pad].push_back(f);
        self.run(out)
    }
    fn input_eof(&mut self, pad: usize, out: &mut FilterOutput) -> Result<()> {
        if pad < 2 {
            self.eof[pad] = true;
        }
        self.run(out)
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        self.eof = [true; 2];
        self.run(out)
    }
    fn is_done(&self) -> bool {
        self.phase == Phase::Done
    }
}

pub fn register(reg: &mut fffmpeg_core::Registry) {
    crate::common::add_sig(
        reg,
        "xfade",
        "Cross fade one video with another video.",
        &["transition", "duration", "offset", "expr"],
        "VV->V",
        make,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;
    use std::process::{Command, Stdio};

    #[test]
    fn fade_on_every_tier() {
        fn check<T: Sample + std::fmt::Debug>(from: fn(usize) -> T) {
            let a: Vec<T> = (0..65_537).map(|i| from(i * 40_503)).collect();
            let b: Vec<T> = (0..65_537).map(from).collect();
            let mut out = vec![T::default(); a.len()];
            for m in [0.0, 1.0, 0.5, 1.0 / 3.0, 0.983_333_3, 0.016_666_7, 0.7] {
                let want: Vec<T> = a.iter().zip(&b).map(|(a, b)| T::from_f(mix(a.f(), b.f(), m))).collect();
                for tier in Tier::ALL {
                    fade_row(tier, &mut out, &a, &b, m);
                    assert!(out == want, "{tier:?} {m}");
                }
            }
        }
        check(|i| i as u8);
        check(|i| i as u16);
    }

    fn clip_at(fmt: PixelFormat, w: usize, h: usize, n: usize, seed: usize) -> Vec<VideoFrame> {
        (0..n)
            .map(|i| {
                let mut f = pattern(fmt, w, h, i * 3 + seed);
                f.pts = Some(i as i64);
                f.time_base = Rational::new(1, 25);
                f
            })
            .collect()
    }

    fn ours(args: &str, a: &[VideoFrame], b: &[VideoFrame]) -> Vec<VideoFrame> {
        let mut h = Harness::new("xfade", args, &[&a[0], &b[0]]).unwrap();
        let mut out = Vec::new();
        for f in a {
            out.extend(h.push(0, f.clone()).unwrap());
        }
        for f in b {
            out.extend(h.push(1, f.clone()).unwrap());
        }
        out.extend(h.finish().unwrap());
        out
    }

    /// The system ffmpeg's xfade over the same two clips.
    fn oracle(args: &str, a: &[VideoFrame], b: &[VideoFrame]) -> Option<Vec<VideoFrame>> {
        let ff = ffmpeg_path()?;
        let dir = TempDir::new("xfade");
        let fmt = a[0].format;
        let (w, h) = (a[0].width, a[0].height);
        let mut cmd = Command::new(ff);
        cmd.args(["-v", "error", "-y"]);
        for (name, clip) in [("a.raw", a), ("b.raw", b)] {
            let mut raw = Vec::new();
            for f in clip {
                f.write_packed(&mut raw);
            }
            std::fs::write(dir.path(name), &raw).unwrap();
            cmd.args(["-f", "rawvideo", "-pix_fmt", fmt.name(), "-s", &format!("{w}x{h}"), "-r", "25", "-i"])
                .arg(dir.path(name));
        }
        let outp = dir.path("out.raw");
        cmd.args(["-filter_complex", &format!("[0:v][1:v]xfade={args}"), "-fps_mode", "passthrough"])
            .args(["-f", "rawvideo", "-pix_fmt", fmt.name()])
            .arg(&outp);
        let res = cmd.stdin(Stdio::null()).output().unwrap();
        assert!(res.status.success(), "ffmpeg xfade={args} failed: {}", String::from_utf8_lossy(&res.stderr));
        let data = std::fs::read(&outp).unwrap();
        let size = fmt.image_size(w, h);
        Some(data.chunks_exact(size).map(|c| VideoFrame::from_packed_bytes(fmt, w, h, c).unwrap()).collect())
    }

    /// `(differing frames, largest difference)` against ffmpeg, `None` without ffmpeg.
    fn against_oracle(tr: &str, fmt: PixelFormat, w: usize, h: usize) -> Option<(usize, u8)> {
        let a = clip_at(fmt, w, h, 14, 0);
        let b = clip_at(fmt, w, h, 16, 40);
        let args = format!("transition={tr}:duration=0.4:offset=0.08");
        let theirs = oracle(&args, &a, &b)?;
        let mine = ours(&args, &a, &b);
        assert_eq!(mine.len(), theirs.len(), "{tr}: frame count");
        let mut bad = 0;
        let mut worst = 0u8;
        for (i, (m, t)) in mine.iter().zip(theirs.iter()).enumerate() {
            let d = max_diff(m, t);
            if d > 0 {
                bad += 1;
                if std::env::var("XFADE_VERBOSE").is_ok() && bad <= 2 {
                    let (mb, tb) = (m.to_packed_bytes(), t.to_packed_bytes());
                    let n = mb.iter().zip(tb.iter()).filter(|(x, y)| x != y).count();
                    let j = mb.iter().zip(tb.iter()).position(|(x, y)| x != y).unwrap();
                    let (pl, off) = (j / (w * h), j % (w * h));
                    eprintln!(
                        "  {tr} {fmt} frame {i}: {n} differ, max {d}; first plane {pl} x={} y={} ours={} ffmpeg={}",
                        off % w,
                        off / w,
                        mb[j],
                        tb[j]
                    );
                }
            }
            worst = worst.max(d);
        }
        Some((bad, worst))
    }

    /// Transitions whose first frame reads one sample past a row in the reference: that
    /// one frame cannot be reproduced; every other frame, and every other transition,
    /// is identical to ffmpeg's.
    const FIRST_FRAME_DIFFERS: &[&str] = &["slideleft", "slideup", "revealleft", "revealup"];

    #[test]
    fn survey_against_ffmpeg() {
        // Development aid: XFADE_SURVEY=1 prints how every transition compares.
        if std::env::var("XFADE_SURVEY").is_err() {
            return;
        }
        for (name, _) in TRANSITIONS.iter().skip(1) {
            for fmt in [PixelFormat::Gbrp, PixelFormat::Yuv444p] {
                for (w, h) in [(48, 36), (37, 50)] {
                    match against_oracle(name, fmt, w, h) {
                        None => return,
                        Some((bad, worst)) => {
                            eprintln!("{name:12} {fmt} {w}x{h}: {bad} frames differ, max {worst}")
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn transitions_match_ffmpeg() {
        if differs_before_8("the xfade transitions") {
            return;
        }
        // 8.1.4 squeezes with another formula at the very end (whichever compiler built it)
        let new = ffmpeg_release().is_some_and(|v| v >= (8, 1, 4));
        for (name, _) in TRANSITIONS.iter().skip(1) {
            if new && name.starts_with("squeeze") {
                eprintln!("skipping {name}: it changed in ffmpeg 8.1.4");
                continue;
            }
            for (fmt, w, h) in [(PixelFormat::Gbrp, 48, 36), (PixelFormat::Yuv444p, 37, 50)] {
                match against_oracle(name, fmt, w, h) {
                    None => {
                        eprintln!("skipping: ffmpeg not found");
                        return;
                    }
                    Some((bad, worst)) => {
                        if FIRST_FRAME_DIFFERS.contains(name) {
                            assert!(bad <= 1, "{name} {fmt}: {bad} frames differ from ffmpeg (max {worst})");
                        } else {
                            assert_eq!((bad, worst), (0, 0), "{name} {fmt} differs from ffmpeg");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn custom_expressions_match_ffmpeg() {
        for expr in [
            "if(gt(X/W,P),A,B)",
            "A*P+B*(1-P)",
            "if(eq(PLANE,0),b0(W-1-X,Y),if(eq(PLANE,1),b1(W-1-X,Y),b2(W-1-X,Y)))*(1-P)+A*P",
            "if(lt(Y,H*P),a0(X,H-1-Y),B)",
        ] {
            let fmt = PixelFormat::Yuv444p;
            let a = clip_at(fmt, 48, 36, 14, 0);
            let b = clip_at(fmt, 48, 36, 16, 40);
            let args = format!("transition=custom:expr='{expr}':duration=0.4:offset=0.08");
            let Some(theirs) = oracle(&args, &a, &b) else { return };
            let mine = ours(&args, &a, &b);
            assert_eq!(mine.len(), theirs.len());
            for (i, (m, t)) in mine.iter().zip(theirs.iter()).enumerate() {
                assert_eq!(max_diff(m, t), 0, "custom '{expr}': frame {i} differs from ffmpeg");
            }
        }
        assert!(make(&fffmpeg_core::registry::parse_filter_args("transition=custom:expr=zz(1)", &[])).is_err());
    }
}
