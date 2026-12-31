//! Multi-stream filters: split, overlay, hstack, vstack, xstack, blend, concat,
//! interleave, tile, alphamerge, alphaextract, extractplanes.
use crate::color::parse_color;
use crate::util::{self, get, plane_infos};
use fffmpeg_core::cpu::{self, Tier};
use fffmpeg_core::expr::Expr;
use fffmpeg_core::pixconv;
use fffmpeg_core::{
    rescale, AudioFrame, ColorInfo, ColorRange, Error, Filter, FilterOutput, Frame, LinkInfo, MediaType, Options,
    PixelFormat, PixelKind, Rational, Result, VideoFrame,
};
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::VecDeque;

const PAR_PIXELS: usize = 256 * 256;

/// Compare the presentation times of two timestamps in different time bases.
fn cmp_ts(a: i64, atb: Rational, b: i64, btb: Rational) -> Ordering {
    let l = a as i128 * atb.num as i128 * btb.den as i128;
    let r = b as i128 * btb.num as i128 * atb.den as i128;
    l.cmp(&r)
}
fn cmp_frames(a: &VideoFrame, b: &VideoFrame) -> Ordering {
    cmp_ts(a.pts.unwrap_or(0), a.time_base, b.pts.unwrap_or(0), b.time_base)
}

// ------------------------------------------------------------------ split

pub struct Split {
    n: usize,
}

pub fn make_split(o: &Options) -> Result<Box<dyn Filter>> {
    let n = util::get_i64(o, &["outputs"], 2)?;
    if !(1..=1024).contains(&n) {
        return Err(Error::arg("split: outputs must be in 1..1024"));
    }
    Ok(Box::new(Split { n: n as usize }))
}

impl Filter for Split {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video; self.n]
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let inp = inputs.first().ok_or_else(|| Error::arg("split: missing input"))?;
        Ok(vec![inp.clone(); self.n])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        for i in 0..self.n - 1 {
            out.push((i, frame.clone()));
        }
        out.push((self.n - 1, frame));
        Ok(())
    }
}

// ------------------------------------------------------------------ two-input frame sync

#[derive(Clone, Copy, PartialEq, Debug)]
enum EofAction {
    Repeat,
    EndAll,
    Pass,
}

fn parse_eof_action(o: &Options) -> Result<(EofAction, bool)> {
    let mut action = match get(o, &["eof_action"]).unwrap_or("repeat") {
        "repeat" | "0" => EofAction::Repeat,
        "endall" | "1" => EofAction::EndAll,
        "pass" | "2" => EofAction::Pass,
        v => return Err(Error::arg(format!("invalid eof_action '{v}'"))),
    };
    if !util::get_bool(o, &["repeatlast"], true) && action == EofAction::Repeat {
        action = EofAction::Pass;
    }
    Ok((action, util::get_bool(o, &["shortest"], false)))
}

/// The time base ffmpeg's frame synchroniser selects for two inputs: the largest one
/// that both time bases are whole multiples of (1/10 and 1/25 give 1/50).
pub(crate) fn common_time_base(a: Rational, b: Rational) -> Rational {
    fn gcd(mut a: i128, mut b: i128) -> i128 {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a.abs()
    }
    if a.num <= 0 || a.den <= 0 || b.num <= 0 || b.den <= 0 {
        return a;
    }
    let num = gcd(a.num as i128 * b.den as i128, b.num as i128 * a.den as i128);
    let den = a.den as i128 * b.den as i128;
    let g = gcd(num, den).max(1);
    match (i64::try_from(num / g), i64::try_from(den / g)) {
        (Ok(n), Ok(d)) if n > 0 && d > 0 => Rational::new(n, d),
        _ => a,
    }
}

/// Pairs every frame of the main input with the latest frame of the secondary input
/// whose timestamp is not later (ffmpeg's "framesync" for two inputs). When the main
/// input ends first and the action is `repeat`, its last frame goes on with every
/// further frame of the secondary input.
struct DualSync {
    main: VecDeque<VideoFrame>,
    sec: VecDeque<VideoFrame>,
    /// The secondary frame currently in effect.
    cur: Option<VideoFrame>,
    eof: [bool; 2],
    action: EofAction,
    shortest: bool,
    done: bool,
    /// The last frame of the main input (kept once the input has ended).
    last_main: Option<VideoFrame>,
    /// Time base of the frames handed out, when it is not the main input's.
    out_tb: Option<Rational>,
}

impl DualSync {
    fn new(action: EofAction, shortest: bool) -> DualSync {
        DualSync {
            main: VecDeque::new(),
            sec: VecDeque::new(),
            cur: None,
            eof: [false; 2],
            action,
            shortest,
            done: false,
            last_main: None,
            out_tb: None,
        }
    }
    fn reset(&mut self) {
        self.main.clear();
        self.sec.clear();
        self.cur = None;
        self.eof = [false; 2];
        self.done = false;
        self.last_main = None;
    }
    fn push(&mut self, pad: usize, f: VideoFrame) {
        if self.done {
            return;
        }
        if pad == 0 {
            self.main.push_back(f);
        } else {
            self.sec.push_back(f);
        }
    }
    /// Does the last main frame go on after the end of the main input?
    fn has_tail(&self) -> bool {
        self.action == EofAction::Repeat && !self.shortest
    }
    fn retime(&self, mut m: VideoFrame) -> VideoFrame {
        if let Some(tb) = self.out_tb {
            if tb != m.time_base {
                m.pts = m.pts.map(|p| fffmpeg_core::rational::rescale(p, m.time_base, tb));
                m.duration = 1;
                m.time_base = tb;
            }
        }
        m
    }
    /// Next frame that can be processed, and whether `cur` applies to it.
    fn pop(&mut self) -> Option<(VideoFrame, bool)> {
        if self.done {
            return None;
        }
        let Some(m) = self.main.front() else {
            return if self.eof[0] { self.pop_tail() } else { None };
        };
        while self.sec.front().is_some_and(|s| cmp_frames(s, m) != Ordering::Greater) {
            self.cur = self.sec.pop_front();
        }
        let sec_over = self.eof[1] && self.sec.is_empty();
        if self.sec.is_empty() {
            if !self.eof[1] {
                return None; // the next secondary frame decides
            }
            // The secondary stream is over: is the main frame past its last frame?
            let past = self.cur.as_ref().is_none_or(|c| cmp_frames(c, m) == Ordering::Less);
            if past {
                if self.shortest || self.action == EofAction::EndAll {
                    self.done = true;
                    self.main.clear();
                    return None;
                }
                if self.action == EofAction::Pass {
                    self.cur = None;
                }
            }
        }
        // The last main frame is needed again when the secondary input outlives the main
        // one: hold a lone frame back until its successor or the end of the input is known.
        if self.has_tail() && !sec_over && self.main.len() == 1 {
            if !self.eof[0] {
                return None;
            }
            self.last_main = self.main.front().cloned();
        }
        let m = self.main.pop_front()?;
        Some((self.retime(m), self.cur.is_some()))
    }
    /// After the end of the main input: its last frame with every later secondary frame.
    fn pop_tail(&mut self) -> Option<(VideoFrame, bool)> {
        let Some(last) = self.last_main.as_ref().filter(|_| self.has_tail()) else {
            self.done = true;
            return None;
        };
        loop {
            let Some(s) = self.sec.pop_front() else {
                if self.eof[1] {
                    self.done = true;
                }
                return None;
            };
            let later = cmp_frames(&s, last) == Ordering::Greater;
            if later {
                let mut m = last.clone();
                let tb = self.out_tb.unwrap_or(m.time_base);
                m.pts = s.pts.map(|p| fffmpeg_core::rational::rescale(p, s.time_base, tb));
                m.time_base = tb;
                self.cur = Some(s);
                return Some((m, true));
            }
            self.cur = Some(s);
        }
    }
    fn is_done(&self) -> bool {
        if self.done {
            return true;
        }
        if !(self.eof[0] && self.main.is_empty()) {
            return false;
        }
        // The tail goes on while the secondary input has frames.
        !(self.has_tail() && self.last_main.is_some() && !(self.eof[1] && self.sec.is_empty()))
    }
}

// ------------------------------------------------------------------ overlay

const OVERLAY_VARS: &[&str] =
    &["main_w", "W", "main_h", "H", "overlay_w", "w", "overlay_h", "h", "x", "y", "hsub", "vsub", "n", "pos", "t"];

#[derive(Clone, Copy, PartialEq)]
enum OvFormat {
    Yuv420,
    Yuv422,
    Yuv444,
    Yuv420p10,
    Yuv422p10,
    Yuv444p10,
    Rgb,
    Gbrp,
    Auto,
}

pub struct Overlay {
    xexpr: Expr,
    yexpr: Expr,
    eval_frame: bool,
    format: OvFormat,
    sync: DualSync,
    vars: [f64; 15],
    n: u64,
    main_fmt: PixelFormat,
    pos: (i64, i64),
    /// Timeline editing: whether the main frame being pushed is to be composed.
    enabled: bool,
}

/// Marks a main frame that arrived while the filter was disabled (`enable=`).
const OVERLAY_OFF: &str = "\u{0}overlay.disabled";

pub fn make_overlay(o: &Options) -> Result<Box<dyn Filter>> {
    let format = match get(o, &["format"]).unwrap_or("yuv420") {
        "yuv420" => OvFormat::Yuv420,
        "yuv420p10" => OvFormat::Yuv420p10,
        "yuv422" => OvFormat::Yuv422,
        "yuv422p10" => OvFormat::Yuv422p10,
        "yuv444" => OvFormat::Yuv444,
        "yuv444p10" => OvFormat::Yuv444p10,
        "rgb" => OvFormat::Rgb,
        "gbrp" => OvFormat::Gbrp,
        "auto" => OvFormat::Auto,
        v => return Err(Error::arg(format!("overlay: invalid format '{v}'"))),
    };
    let eval_frame = match get(o, &["eval"]).unwrap_or("frame") {
        "frame" | "1" => true,
        "init" | "0" => false,
        v => return Err(Error::arg(format!("overlay: invalid eval '{v}'"))),
    };
    let (action, shortest) = parse_eof_action(o)?;
    Ok(Box::new(Overlay {
        xexpr: Expr::parse(get(o, &["x"]).unwrap_or("0"), OVERLAY_VARS)?,
        yexpr: Expr::parse(get(o, &["y"]).unwrap_or("0"), OVERLAY_VARS)?,
        eval_frame,
        format,
        sync: DualSync::new(action, shortest),
        vars: [f64::NAN; 15],
        n: 0,
        main_fmt: PixelFormat::Yuv420p,
        pos: (0, 0),
        enabled: true,
    }))
}

fn overlay_main_formats(f: OvFormat) -> Vec<PixelFormat> {
    use PixelFormat::*;
    match f {
        OvFormat::Yuv420 => vec![Yuv420p, Yuva420p],
        OvFormat::Yuv422 => vec![Yuv422p, Yuva422p],
        OvFormat::Yuv444 => vec![Yuv444p, Yuva444p],
        OvFormat::Yuv420p10 => vec![Yuv420p10le, Yuva420p10le],
        OvFormat::Yuv422p10 => vec![Yuv422p10le, Yuva422p10le],
        OvFormat::Yuv444p10 => vec![Yuv444p10le, Yuva444p10le],
        OvFormat::Rgb => vec![Rgb24, Bgr24, Rgba, Bgra, Argb, Abgr],
        OvFormat::Gbrp => vec![Gbrp, Gbrap],
        OvFormat::Auto => {
            vec![
                Yuv420p,
                Yuva420p,
                Yuv422p,
                Yuva422p,
                Yuv444p,
                Yuva444p,
                Rgb24,
                Bgr24,
                Rgba,
                Bgra,
                Argb,
                Abgr,
                Gbrp,
                Gbrap,
                Yuv420p10le,
                Yuva420p10le,
                Yuv422p10le,
                Yuva422p10le,
                Yuv444p10le,
                Yuva444p10le,
            ]
        }
    }
}

/// The alpha-carrying format an overlay picture must have for a given main format.
fn overlay_format_for(main: PixelFormat) -> PixelFormat {
    use PixelFormat::*;
    match main {
        Yuv420p | Yuva420p => Yuva420p,
        Yuv422p | Yuva422p => Yuva422p,
        Yuv444p | Yuva444p => Yuva444p,
        Yuv420p10le | Yuva420p10le => Yuva420p10le,
        Yuv422p10le | Yuva422p10le => Yuva422p10le,
        Yuv444p10le | Yuva444p10le => Yuva444p10le,
        Gbrp | Gbrap => Gbrap,
        _ => Rgba,
    }
}

#[inline(always)]
fn blend8(d: u8, s: u8, a: u8) -> u8 {
    let t = d as u32 * (255 - a as u32) + s as u32 * a as u32 + 128;
    ((t + (t >> 8)) >> 8) as u8
}

/// The weight of a picture with opacity `sa` on one with opacity `da`, whose colours are not
/// premultiplied: `sa / (sa + da - sa * da)`.
#[inline(always)]
fn weight8(sa: u8, da: u8) -> u8 {
    if sa == 0 || sa == 255 || da == 255 {
        return sa;
    }
    let (sa, da) = (sa as u32, da as u32);
    (sa * 255 * 255 / ((sa + da) * 255 - sa * da)) as u8
}

/// A sample of planar video.
trait Px: Copy + Default + Sync {
    fn of(bytes: &[u8]) -> &[Self];
    fn of_mut(bytes: &mut [u8]) -> &mut [Self];
    fn get(self) -> u32;
    fn put(v: u32) -> Self;
    /// `s` with opacity `a` on `d`.
    fn blend(d: Self, s: Self, a: i32) -> Self;
    /// The weight of a picture with opacity `sa` on one with opacity `da`.
    fn weight(sa: Self, da: Self) -> i32;
    const OPAQUE: u32;
}

/// Are all samples `v`? (Whole blocks at a time, which compiles to vector instructions.)
fn all_are<T: Px>(row: &[T], v: u32) -> bool {
    row.chunks(256).all(|c| c.iter().fold(0, |d, s| d | (s.get() ^ v)) == 0)
}

impl Px for u8 {
    fn of(b: &[u8]) -> &[u8] {
        b
    }
    fn of_mut(b: &mut [u8]) -> &mut [u8] {
        b
    }
    #[inline(always)]
    fn get(self) -> u32 {
        self as u32
    }
    #[inline(always)]
    fn put(v: u32) -> u8 {
        v as u8
    }
    #[inline(always)]
    fn blend(d: u8, s: u8, a: i32) -> u8 {
        blend8(d, s, a as u8)
    }
    #[inline(always)]
    fn weight(sa: u8, da: u8) -> i32 {
        weight8(sa, da) as i32
    }
    const OPAQUE: u32 = 255;
}

/// Ten bits.
impl Px for [u8; 2] {
    fn of(b: &[u8]) -> &[[u8; 2]] {
        b.as_chunks().0
    }
    fn of_mut(b: &mut [u8]) -> &mut [[u8; 2]] {
        b.as_chunks_mut().0
    }
    #[inline(always)]
    fn get(self) -> u32 {
        u16::from_le_bytes(self) as u32
    }
    #[inline(always)]
    fn put(v: u32) -> [u8; 2] {
        (v as u16).to_le_bytes()
    }
    #[inline(always)]
    fn blend(d: [u8; 2], s: [u8; 2], a: i32) -> [u8; 2] {
        let v = (d.get() as i32).wrapping_mul(1023 - a).wrapping_add((s.get() as i32).wrapping_mul(a)) / 1023;
        (v as u16).to_le_bytes()
    }
    /// (ffmpeg takes the low byte of the lower picture's opacity and the constants of eight
    /// bits; the result can lie outside 0..=1023.)
    #[inline(always)]
    fn weight(sa: [u8; 2], da: [u8; 2]) -> i32 {
        let (sa, da) = (sa.get() as i32, da[0] as i32);
        if sa == 0 || sa == 1023 {
            return sa;
        }
        let below = (sa + da) * 255 - sa * da;
        if below == 0 {
            return sa;
        }
        (sa.wrapping_mul(255 * 255)) / below
    }
    const OPAQUE: u32 = 1023;
}

/// The alpha plane of a picture, read for its subsampled chroma planes.
struct ChromaAlpha<'a> {
    data: &'a [u8],
    stride: usize,
    /// Size of the picture.
    size: (usize, usize),
    /// log2 of the chroma subsampling.
    sub: (usize, usize),
}

impl ChromaAlpha<'_> {
    /// The one opacity, none or full, that the chroma samples of row `y` all have.
    fn even<T: Px>(&self, y: usize) -> Option<u32> {
        let (w, h) = self.size;
        let y = (y << self.sub.1).min(h - 1);
        let row = |y: usize| self.data.get(y * self.stride..).and_then(|l| T::of(l).get(..w));
        let v = row(y)?.first()?.get();
        let rows = y..(y + (1 << self.sub.1)).min(h);
        ((v == 0 || v == T::OPAQUE) && rows.into_iter().all(|y| row(y).is_some_and(|r| all_are(r, v)))).then_some(v)
    }

    /// Opacity of the chroma samples from `(x, y)` on, as ffmpeg averages it: the four pixels
    /// of a 2x2 block; elsewhere the mean of the horizontal and the vertical average, where
    /// a direction without a neighbour counts with the pixel itself. `last` is the number of
    /// samples in front of the column that has no right neighbour, `bottom` tells the same
    /// of the row below.
    fn row<T: Px>(&self, out: &mut [T], x: usize, y: usize, last: usize, bottom: bool) {
        let (hs, vs) = self.sub;
        let (w, h) = self.size;
        let y = (y << vs).min(h - 1);
        let line = |y: usize| self.data.get(y * self.stride..).and_then(|l| T::of(l).get(..w)).unwrap_or(&[]);
        let top = line(y);
        let below = if vs > 0 && !bottom && y + 1 < h { Some(line(y + 1)) } else { None };
        // (whole pairs of pixels in front of the edge)
        let pairs = if hs > 0 { last.min((w >> 1).saturating_sub(x)).min(out.len()) } else { 0 };
        let (inner, edge) = out.split_at_mut(pairs);
        if pairs > 0 {
            let t = top[2 * x..].chunks_exact(2);
            match below {
                Some(b) => {
                    for ((o, t), b) in inner.iter_mut().zip(t).zip(b[2 * x..].chunks_exact(2)) {
                        *o = T::put((t[0].get() + t[1].get() + b[0].get() + b[1].get()) >> 2);
                    }
                }
                None => {
                    for (o, t) in inner.iter_mut().zip(t) {
                        *o = T::put((t[0].get() + ((t[0].get() + t[1].get()) >> 1)) >> 1);
                    }
                }
            }
        }
        for (i, o) in edge.iter_mut().enumerate() {
            let at = (x + pairs + i) << hs;
            let a = top.get(at).map_or(0, |a| a.get());
            let b = below.and_then(|b| b.get(at)).map_or(a, |b| b.get());
            *o = T::put((a + ((a + b) >> 1)) >> 1);
        }
    }
}

/// [`overlay_frame`] for planar formats: the corner in the main picture, the one in the
/// other and the size of the area the two share.
#[allow(clippy::type_complexity)]
fn overlay_planes<T: Px>(
    main: &mut VideoFrame,
    ov: &VideoFrame,
    ((x0, y0), (ox, oy), (w, h)): ((usize, usize), (usize, usize), (usize, usize)),
) {
    let par = w * h >= PAR_PIXELS;
    let md = main.format.desc();
    let (hs, vs) = if md.kind == PixelKind::PlanarYuv { (md.log2_cw as usize, md.log2_ch as usize) } else { (0, 0) };
    if ov.planes.len() < 4 || main.planes.len() < 3 {
        return;
    }
    let (ow, oh) = (ov.width, ov.height);
    let (mw, mh) = (main.width, main.height);
    let alpha = &ov.planes[3];
    let of_ov = ChromaAlpha { data: &alpha.data, stride: alpha.stride, size: (ow, oh), sub: (hs, vs) };
    let (colour, main_alpha) = main.planes.split_at_mut(3);
    // (the colours need the opacity of the main picture from before)
    for (p, dp) in colour.iter_mut().enumerate() {
        let main_alpha = main_alpha.first().map(|a| (&a.data[..], a.stride));
        let sub = (hs, vs) != (0, 0) && p > 0;
        let (phs, pvs) = if sub { (hs, vs) } else { (0, 0) };
        // Plane rectangle.
        let px0 = x0 >> phs;
        let py0 = y0 >> pvs;
        let pw = ((x0 + w + (1 << phs) - 1) >> phs) - px0;
        let ph = ((y0 + h + (1 << pvs) - 1) >> pvs) - py0;
        let (sox, soy) = (ox >> phs, oy >> pvs);
        // The last column and row of the overlay picture's plane.
        let last = (ow.div_ceil(1 << phs) - 1).saturating_sub(sox);
        let bottom = oh.div_ceil(1 << pvs) - 1;
        let src = &ov.planes[p];
        let dstride = dp.stride;
        let row = |(r, drow): (usize, &mut [u8])| {
            let Some(d) = T::of_mut(drow).get_mut(px0..px0 + pw) else { return };
            let Some(s) = src.data.get((soy + r) * src.stride..).and_then(|s| T::of(s).get(sox..)) else { return };
            // Most rows of most pictures are opaque or empty from end to end.
            let even = if sub {
                of_ov.even::<T>(soy + r)
            } else {
                let a = alpha.data.get((soy + r) * alpha.stride..).and_then(|a| T::of(a).get(sox..sox + pw));
                a.and_then(|a| [0, T::OPAQUE].into_iter().find(|&v| a[0].get() == v && all_are(a, v)))
            };
            match even {
                Some(0) => return,
                Some(_) if s.len() >= pw => return d.copy_from_slice(&s[..pw]),
                _ => {}
            }
            let mut own = Vec::new();
            let a: &[T] = if sub {
                own.resize(pw, T::default());
                of_ov.row(&mut own, sox, soy + r, last, soy + r >= bottom);
                &own
            } else {
                let a = alpha.data.get((soy + r) * alpha.stride..).and_then(|a| T::of(a).get(sox..sox + pw));
                let Some(a) = a else { return };
                a
            };
            match main_alpha {
                None => {
                    for ((dv, &sv), &a) in d.iter_mut().zip(s).zip(a) {
                        *dv = T::blend(*dv, sv, a.get() as i32);
                    }
                }
                Some((data, stride)) => {
                    let mut below = Vec::new();
                    let da: &[T] = if sub {
                        below.resize(pw, T::default());
                        let m = ChromaAlpha { data, stride, size: (mw, mh), sub: (hs, vs) };
                        m.row(&mut below, px0, py0 + r, last, soy + r >= bottom);
                        &below
                    } else {
                        let a = data.get((py0 + r) * stride..).and_then(|a| T::of(a).get(px0..px0 + pw));
                        let Some(a) = a else { return };
                        a
                    };
                    for (((dv, &sv), &a), &da) in d.iter_mut().zip(s).zip(a).zip(da) {
                        *dv = T::blend(*dv, sv, T::weight(a, da));
                    }
                }
            }
        };
        if par {
            dp.data[py0 * dstride..].par_chunks_mut(dstride).take(ph).enumerate().for_each(row);
        } else {
            dp.data[py0 * dstride..].chunks_mut(dstride).take(ph).enumerate().for_each(row);
        }
    }
    if let Some(dp) = main_alpha.first_mut() {
        // Alpha of both: a + da * (1 - a).
        for (r, drow) in dp.data.chunks_mut(dp.stride).skip(y0).take(h).enumerate() {
            let a = alpha.data.get((oy + r) * alpha.stride..).and_then(|a| T::of(a).get(ox..ox + w));
            let (Some(d), Some(a)) = (T::of_mut(drow).get_mut(x0..x0 + w), a) else { return };
            for (dv, &a) in d.iter_mut().zip(a) {
                *dv = T::blend(*dv, T::put(T::OPAQUE), a.get() as i32);
            }
        }
    }
}

/// Blend `ov` (which carries alpha) onto `main` with its top-left corner at `(x, y)`.
pub fn overlay_frame(main: &mut VideoFrame, ov: &VideoFrame, x: i64, y: i64) {
    if ov.width == 0 || ov.height == 0 {
        return;
    }
    // Intersection in main picture coordinates.
    let (mw, mh) = (main.width as i64, main.height as i64);
    let x0 = x.max(0);
    let y0 = y.max(0);
    let x1 = (x + ov.width as i64).min(mw);
    let y1 = (y + ov.height as i64).min(mh);
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let (ox, oy) = ((x0 - x) as usize, (y0 - y) as usize); // first overlay pixel used
    let (x0, y0, w, h) = (x0 as usize, y0 as usize, (x1 - x0) as usize, (y1 - y0) as usize);
    let par = w * h >= PAR_PIXELS;
    let md = main.format.desc();
    if matches!(md.kind, PixelKind::PlanarYuv | PixelKind::PlanarRgb) {
        if (md.depth > 8) != (ov.format.desc().depth > 8) {
            return;
        }
        let area = ((x0, y0), (ox, oy), (w, h));
        return if md.depth > 8 {
            overlay_planes::<[u8; 2]>(main, ov, area)
        } else {
            overlay_planes::<u8>(main, ov, area)
        };
    }
    // Packed RGB.
    let (Some(ml), Some(ol)) = (pixconv::rgb8_layout(main.format), pixconv::rgb8_layout(ov.format)) else { return };
    let Some(oa) = ol.3 else { return };
    let (mpx, opx) = (ml.4, ol.4);
    let dp = &mut main.planes[0];
    let dstride = dp.stride;
    let sp = &ov.planes[0];
    let row = |(r, drow): (usize, &mut [u8])| {
        let d = &mut drow[x0 * mpx..(x0 + w) * mpx];
        let s = &sp.data[(oy + r) * sp.stride + ox * opx..];
        for (dpx, spx) in d.chunks_exact_mut(mpx).zip(s.chunks_exact(opx)) {
            let a = spx[oa];
            let over = a;
            let a = ml.3.map_or(a, |ma| weight8(a, dpx[ma]));
            dpx[ml.0] = blend8(dpx[ml.0], spx[ol.0], a);
            dpx[ml.1] = blend8(dpx[ml.1], spx[ol.1], a);
            dpx[ml.2] = blend8(dpx[ml.2], spx[ol.2], a);
            if let Some(ma) = ml.3 {
                dpx[ma] = blend8(dpx[ma], 255, over);
            }
        }
    };
    if par {
        dp.data[y0 * dstride..].par_chunks_mut(dstride).take(h).enumerate().for_each(row);
    } else {
        dp.data[y0 * dstride..].chunks_mut(dstride).take(h).enumerate().for_each(row);
    }
}

impl Overlay {
    fn eval_pos(&mut self, t: f64) {
        let v = &mut self.vars;
        // Measured on ffmpeg 8.1: with eval=frame the first frame already sees n = 1
        // (`y=n*2` puts the first picture at 2), with eval=init n is 0.
        v[12] = if self.eval_frame { self.n as f64 + 1.0 } else { self.n as f64 };
        v[14] = t;
        v[8] = f64::NAN;
        v[9] = f64::NAN;
        v[8] = self.xexpr.eval(v);
        v[9] = self.yexpr.eval(v);
        v[8] = self.xexpr.eval(v);
        let d = self.main_fmt.desc();
        let (hs, vs) = if d.kind == PixelKind::PlanarYuv { (d.log2_cw as u32, d.log2_ch as u32) } else { (0, 0) };
        let fix = |f: f64, s: u32| -> i64 {
            // (`x='if(cond,10,NAN)'` hides the picture)
            let i = if f.is_nan() { 1_000_000_000 } else { f.clamp(-1e9, 1e9) as i64 };
            (i >> s) << s
        };
        self.pos = (fix(v[8], hs), fix(v[9], vs));
    }

    fn process(&mut self, out: &mut FilterOutput) -> Result<()> {
        while let Some((mut m, with)) = self.sync.pop() {
            util::check_frame(&m, "overlay")?;
            if m.format != self.main_fmt && !overlay_main_formats(OvFormat::Auto).contains(&m.format) {
                return Err(Error::unsupported(format!("overlay: unsupported main pixel format {}", m.format)));
            }
            let mut with = with;
            if m.metadata.as_ref().is_some_and(|md| md.0.iter().any(|(k, _)| k == OVERLAY_OFF)) {
                let slot = &mut m.metadata;
                if let Some(md) = slot {
                    md.0.retain(|(k, _)| k != OVERLAY_OFF);
                    if md.0.is_empty() {
                        *slot = None;
                    }
                }
                with = false;
            }
            if with {
                let ov = self.sync.cur.as_ref().unwrap();
                if self.eval_frame || self.n == 0 {
                    let v = &mut self.vars;
                    v[4] = ov.width as f64;
                    v[5] = v[4];
                    v[6] = ov.height as f64;
                    v[7] = v[6];
                    let t = util::frame_time(&m);
                    self.eval_pos(t);
                }
                let ov = self.sync.cur.as_ref().unwrap();
                if ov.format == overlay_format_for(m.format)
                    || (pixconv::rgb8_layout(m.format).is_some() && ov.format.has_alpha())
                {
                    overlay_frame(&mut m, ov, self.pos.0, self.pos.1);
                }
            }
            self.n += 1;
            out.push((0, Frame::Video(m)));
        }
        Ok(())
    }
}

impl Filter for Overlay {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video, MediaType::Video]
    }
    fn set_enabled(&mut self, enabled: bool) -> bool {
        self.enabled = enabled;
        true
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video]
    }
    fn accepted_pix_fmts(&self, pad: usize) -> Option<Vec<PixelFormat>> {
        use PixelFormat::*;
        if pad == 0 {
            return Some(overlay_main_formats(self.format));
        }
        Some(match self.format {
            OvFormat::Yuv420 => vec![Yuva420p],
            OvFormat::Yuv422 => vec![Yuva422p],
            OvFormat::Yuv444 => vec![Yuva444p],
            OvFormat::Yuv420p10 => vec![Yuva420p10le],
            OvFormat::Yuv422p10 => vec![Yuva422p10le],
            OvFormat::Yuv444p10 => vec![Yuva444p10le],
            OvFormat::Rgb => vec![Rgba, Bgra, Argb, Abgr],
            OvFormat::Gbrp => vec![Gbrap],
            OvFormat::Auto => vec![
                Yuva420p,
                Yuva422p,
                Yuva444p,
                Rgba,
                Bgra,
                Argb,
                Abgr,
                Gbrap,
                Yuva420p10le,
                Yuva422p10le,
                Yuva444p10le,
            ],
        })
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        if inputs.len() != 2 {
            return Err(Error::arg("overlay: needs a main and an overlay input"));
        }
        let (m, o) = (&inputs[0], &inputs[1]);
        if m.width == 0 || m.height == 0 || o.width == 0 || o.height == 0 {
            return Err(Error::arg("overlay: inputs have no size"));
        }
        self.main_fmt = m.pix_fmt;
        let d = m.pix_fmt.desc();
        let v = &mut self.vars;
        *v = [f64::NAN; 15];
        v[0] = m.width as f64;
        v[1] = v[0];
        v[2] = m.height as f64;
        v[3] = v[2];
        v[4] = o.width as f64;
        v[5] = v[4];
        v[6] = o.height as f64;
        v[7] = v[6];
        v[10] = (1u32 << d.log2_cw) as f64;
        v[11] = (1u32 << d.log2_ch) as f64;
        self.n = 0;
        self.sync.reset();
        self.eval_pos(0.0);
        Ok(vec![m.clone()])
    }
    fn push(&mut self, pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let mut f = frame.into_video()?;
        if pad == 1 {
            util::check_frame(&f, "overlay")?;
            // Whatever arrives, bring it to the alpha format matching the main picture.
            let want = overlay_format_for(self.main_fmt);
            let ok = f.format == want
                || (want == PixelFormat::Rgba && pixconv::rgb8_layout(f.format).is_some_and(|l| l.3.is_some()));
            if !ok {
                f = pixconv::convert_owned(f, want)?;
            }
            f = util::tight(f);
        } else if !self.enabled {
            fffmpeg_core::frame::meta_set(&mut f.metadata, OVERLAY_OFF, "1");
        }
        self.sync.push(pad.min(1), f);
        self.process(out)
    }
    fn input_eof(&mut self, pad: usize, out: &mut FilterOutput) -> Result<()> {
        self.sync.eof[pad.min(1)] = true;
        self.process(out)
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        self.sync.eof = [true, true];
        self.process(out)
    }
    fn is_done(&self) -> bool {
        self.sync.is_done()
    }
}

// ------------------------------------------------------------------ hstack / vstack / xstack

#[derive(Clone, Copy, PartialEq)]
enum StackKind {
    H,
    V,
    X,
}

/// Bytes copied per task when stacking in parallel.
const STACK_BAND_BYTES: usize = 256 * 1024;

pub struct Stack {
    kind: StackKind,
    n: usize,
    shortest: bool,
    layout: Option<String>,
    grid: Option<(usize, usize)>,
    fill: Option<[u8; 4]>,
    pos: Vec<(usize, usize)>,
    out_w: usize,
    out_h: usize,
    format: PixelFormat,
    queues: Vec<VecDeque<VideoFrame>>,
    last: Vec<Option<VideoFrame>>,
    eof: Vec<bool>,
    done: bool,
}

fn make_stack(o: &Options, kind: StackKind) -> Result<Box<dyn Filter>> {
    let mut n = util::get_i64(o, &["inputs"], 2)?;
    let grid = match o.get("grid") {
        None => None,
        Some(g) => {
            let (c, r) = g
                .split_once('x')
                .and_then(|(c, r)| Some((c.trim().parse::<usize>().ok()?, r.trim().parse::<usize>().ok()?)))
                .filter(|(c, r)| *c > 0 && *r > 0 && c * r <= 1024)
                .ok_or_else(|| Error::arg(format!("xstack: invalid grid '{g}'")))?;
            if !o.contains("inputs") {
                n = (c * r) as i64;
            }
            Some((c, r))
        }
    };
    if !(2..=1024).contains(&n) && !(n == 1 && kind == StackKind::X) {
        return Err(Error::arg("stack: inputs must be at least 2"));
    }
    let fill = match o.get("fill") {
        None | Some("none") => None,
        Some(c) => Some(parse_color(c)?),
    };
    let n = n as usize;
    Ok(Box::new(Stack {
        kind,
        n,
        shortest: util::get_bool(o, &["shortest"], false),
        layout: o.get("layout").map(|s| s.to_string()),
        grid,
        fill,
        pos: Vec::new(),
        out_w: 0,
        out_h: 0,
        format: PixelFormat::Yuv420p,
        queues: vec![VecDeque::new(); n],
        last: vec![None; n],
        eof: vec![false; n],
        done: false,
    }))
}
pub fn make_hstack(o: &Options) -> Result<Box<dyn Filter>> {
    make_stack(o, StackKind::H)
}
pub fn make_vstack(o: &Options) -> Result<Box<dyn Filter>> {
    make_stack(o, StackKind::V)
}
pub fn make_xstack(o: &Options) -> Result<Box<dyn Filter>> {
    make_stack(o, StackKind::X)
}

/// Parse one xstack coordinate: `0`, `w0`, `w0+w1`, `h0+120`, ...
fn xstack_coord(s: &str, inputs: &[LinkInfo]) -> Result<usize> {
    let mut total = 0usize;
    for term in s.split('+') {
        let t = term.trim();
        let bad = || Error::arg(format!("xstack: invalid layout term '{t}'"));
        let v = if let Some(i) = t.strip_prefix('w') {
            inputs.get(i.parse::<usize>().map_err(|_| bad())?).ok_or_else(bad)?.width
        } else if let Some(i) = t.strip_prefix('h') {
            inputs.get(i.parse::<usize>().map_err(|_| bad())?).ok_or_else(bad)?.height
        } else {
            t.parse::<usize>().map_err(|_| bad())?
        };
        total = total.checked_add(v).ok_or_else(bad)?;
    }
    Ok(total)
}

impl Stack {
    fn name(&self) -> &'static str {
        match self.kind {
            StackKind::H => "hstack",
            StackKind::V => "vstack",
            StackKind::X => "xstack",
        }
    }

    /// The inputs cover the output exactly once (no gaps, no overlaps) and sit on the
    /// chroma grid, so every output byte is a copy of exactly one input byte.
    fn tiles_exactly(&self, frames: &[VideoFrame]) -> bool {
        let (hs, vs) = util::chroma_shifts(self.format);
        let (mx, my) = ((1usize << hs) - 1, (1usize << vs) - 1);
        if frames.len() != self.pos.len() || util::plane_infos(self.format).len() != self.format.desc().planes as usize
        {
            return false;
        }
        let mut area = 0usize;
        for (i, (f, &(x, y))) in frames.iter().zip(&self.pos).enumerate() {
            if f.format != self.format
                || (x | f.width) & mx != 0
                || (y | f.height) & my != 0
                || x + f.width > self.out_w
                || y + f.height > self.out_h
            {
                return false;
            }
            for (g, &(gx, gy)) in frames[..i].iter().zip(&self.pos) {
                if x < gx + g.width && gx < x + f.width && y < gy + g.height && gy < y + f.height {
                    return false;
                }
            }
            area += f.width * f.height;
        }
        area == self.out_w * self.out_h
    }

    /// Stack inputs that tile the output: plain row copies, in parallel row bands, into
    /// a frame that is never zero-filled.
    fn compose_tiled(&self, frames: &[VideoFrame]) -> VideoFrame {
        // `tiles_exactly` holds, so the bands below write every byte of every plane.
        let mut o = util::frame_for_overwrite(self.format, self.out_w, self.out_h, &mut Vec::new());
        let infos = util::plane_infos(self.format);
        struct Band<'a> {
            plane: usize,
            row0: usize,
            stride: usize,
            data: &'a mut [u8],
        }
        let mut bands = Vec::new();
        let mut total = 0usize;
        for (p, pl) in o.planes.iter_mut().enumerate() {
            let stride = pl.stride;
            if stride == 0 {
                continue;
            }
            total += pl.data.len();
            let rows = (STACK_BAND_BYTES / stride).max(1);
            for (b, data) in pl.data.chunks_mut(stride * rows).enumerate() {
                bands.push(Band { plane: p, row0: b * rows, stride, data });
            }
        }
        let copy = |b: Band<'_>| {
            let info = &infos[b.plane];
            let row1 = b.row0 + b.data.len() / b.stride;
            for (f, &(x, y)) in frames.iter().zip(&self.pos) {
                let sp = &f.planes[b.plane];
                let dx = (x >> info.hs) * info.px;
                let dy = y >> info.vs;
                let rb = self.format.plane_row_bytes(b.plane, f.width);
                let rows = self.format.plane_height(b.plane, f.height);
                for r in b.row0.max(dy)..row1.min(dy + rows) {
                    let s = (r - dy) * sp.stride;
                    let d = (r - b.row0) * b.stride + dx;
                    b.data[d..d + rb].copy_from_slice(&sp.data[s..s + rb]);
                }
            }
        };
        if total < 2 * STACK_BAND_BYTES {
            bands.into_iter().for_each(copy);
        } else {
            util::run_tasks(bands, copy);
        }
        o
    }

    fn compose(&self, frames: &[VideoFrame]) -> Result<VideoFrame> {
        if self.tiles_exactly(frames) {
            let mut o = self.compose_tiled(frames);
            o.copy_props(&frames[0]);
            o.color = frames[0].color;
            return Ok(o);
        }
        let mut o = VideoFrame::new(self.format, self.out_w, self.out_h);
        o.copy_props(&frames[0]);
        o.color = frames[0].color;
        if self.kind == StackKind::X {
            match self.fill {
                Some(c) => {
                    let fill = util::fill_color(self.format, &o.color, c);
                    util::fill_frame(&mut o, &fill);
                }
                None => o.fill_black(),
            }
        }
        for (f, &(x, y)) in frames.iter().zip(&self.pos) {
            if f.format == self.format {
                util::blit(&mut o, f, x, y);
            } else {
                let c = pixconv::convert(f, self.format)?;
                util::blit(&mut o, &c, x, y);
            }
        }
        Ok(o)
    }

    fn process(&mut self, out: &mut FilterOutput) -> Result<()> {
        loop {
            if self.done {
                return Ok(());
            }
            let ended: Vec<bool> = (0..self.n).map(|i| self.eof[i] && self.queues[i].is_empty()).collect();
            if ended.iter().all(|e| *e) || (self.shortest && ended.iter().any(|e| *e)) {
                self.done = true;
                self.queues.iter_mut().for_each(|q| q.clear());
                return Ok(());
            }
            // Every input needs a frame: a fresh one, or its last one once it has ended.
            let ready = (0..self.n).all(|i| !self.queues[i].is_empty() || (ended[i] && self.last[i].is_some()));
            if !ready {
                // An input that ended without ever producing a frame can never be shown.
                if (0..self.n).any(|i| ended[i] && self.last[i].is_none()) {
                    self.done = true;
                }
                return Ok(());
            }
            let mut frames = Vec::with_capacity(self.n);
            // Timing follows the first input that still delivers frames.
            let mut lead = None;
            for i in 0..self.n {
                match self.queues[i].pop_front() {
                    Some(f) => {
                        lead.get_or_insert(i);
                        frames.push(f);
                    }
                    None => frames.push(self.last[i].take().unwrap()),
                }
            }
            let lead = lead.unwrap_or(0);
            let mut o = self.compose(&frames)?;
            // (as in ffmpeg: a new picture, which says nothing of its primaries and transfer)
            (o.color.primaries, o.color.transfer) = (2, 2);
            o.pts = frames[lead].pts;
            o.time_base = frames[lead].time_base;
            o.duration = frames[lead].duration;
            for (i, f) in frames.into_iter().enumerate() {
                self.last[i] = Some(f);
            }
            out.push((0, Frame::Video(o)));
        }
    }
}

impl Filter for Stack {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video; self.n]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video]
    }
    fn accepted_pix_fmts(&self, _pad: usize) -> Option<Vec<PixelFormat>> {
        Some(util::byte_formats())
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let name = self.name();
        if inputs.len() != self.n {
            return Err(Error::arg(format!("{name}: expected {} inputs, got {}", self.n, inputs.len())));
        }
        if inputs.iter().any(|l| l.width == 0 || l.height == 0) {
            return Err(Error::arg(format!("{name}: inputs have no size")));
        }
        self.format = inputs[0].pix_fmt;
        if !util::byte_formats().contains(&self.format) {
            return Err(Error::unsupported(format!("{name}: unsupported pixel format {}", self.format)));
        }
        let mut pos = Vec::with_capacity(self.n);
        match self.kind {
            StackKind::H => {
                let mut x = 0;
                for l in inputs {
                    if l.height != inputs[0].height {
                        return Err(Error::arg(format!(
                            "hstack: input heights differ ({} vs {})",
                            l.height, inputs[0].height
                        )));
                    }
                    pos.push((x, 0));
                    x += l.width;
                }
            }
            StackKind::V => {
                let mut y = 0;
                for l in inputs {
                    if l.width != inputs[0].width {
                        return Err(Error::arg(format!(
                            "vstack: input widths differ ({} vs {})",
                            l.width, inputs[0].width
                        )));
                    }
                    pos.push((0, y));
                    y += l.height;
                }
            }
            StackKind::X => {
                if let Some((cols, rows)) = self.grid {
                    if cols * rows != self.n {
                        return Err(Error::arg("xstack: grid size does not match the number of inputs"));
                    }
                    let mut y = 0;
                    for r in 0..rows {
                        let mut x = 0;
                        for c in 0..cols {
                            let l = &inputs[r * cols + c];
                            pos.push((x, y));
                            x += l.width;
                        }
                        y += inputs[r * cols].height;
                    }
                } else {
                    let layout = match &self.layout {
                        Some(l) => l.clone(),
                        None if self.n == 2 => "0_0|w0_0".to_string(),
                        None => return Err(Error::arg("xstack: a layout or grid is required for more than 2 inputs")),
                    };
                    let cells: Vec<&str> = layout.split('|').collect();
                    if cells.len() != self.n {
                        return Err(Error::arg("xstack: layout does not describe every input"));
                    }
                    for cell in cells {
                        let (xs, ys) = cell
                            .split_once('_')
                            .ok_or_else(|| Error::arg(format!("xstack: invalid layout cell '{cell}'")))?;
                        pos.push((xstack_coord(xs, inputs)?, xstack_coord(ys, inputs)?));
                    }
                }
            }
        }
        // Keep positions on the chroma grid.
        let (hs, vs) = util::chroma_shifts(self.format);
        for p in pos.iter_mut() {
            p.0 = (p.0 >> hs) << hs;
            p.1 = (p.1 >> vs) << vs;
        }
        let w = pos.iter().zip(inputs).map(|(p, l)| p.0 + l.width).max().unwrap_or(0);
        let h = pos.iter().zip(inputs).map(|(p, l)| p.1 + l.height).max().unwrap_or(0);
        let (w, h) = util::check_dims(w as i64, h as i64, name)?;
        self.out_w = w;
        self.out_h = h;
        self.pos = pos;
        self.queues.iter_mut().for_each(|q| q.clear());
        self.last.iter_mut().for_each(|l| *l = None);
        self.eof.iter_mut().for_each(|e| *e = false);
        self.done = false;
        let mut out = inputs[0].clone();
        out.width = w;
        out.height = h;
        Ok(vec![out])
    }
    fn push(&mut self, pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let f = frame.into_video()?;
        util::check_frame(&f, self.name())?;
        if pad >= self.n {
            return Err(Error::arg("stack: no such input"));
        }
        if !self.done {
            self.queues[pad].push_back(f);
        }
        self.process(out)
    }
    fn input_eof(&mut self, pad: usize, out: &mut FilterOutput) -> Result<()> {
        if pad < self.n {
            self.eof[pad] = true;
        }
        self.process(out)
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        self.eof.iter_mut().for_each(|e| *e = true);
        self.process(out)
    }
    fn is_done(&self) -> bool {
        self.done
    }
}

// ------------------------------------------------------------------ blend

const BLEND_MODES: &[&str] = &[
    "normal",
    "addition",
    "grainmerge",
    "and",
    "average",
    "burn",
    "darken",
    "difference",
    "grainextract",
    "divide",
    "dodge",
    "exclusion",
    "freeze",
    "glow",
    "hardlight",
    "hardmix",
    "heat",
    "lighten",
    "linearlight",
    "multiply",
    "multiply128",
    "negation",
    "or",
    "overlay",
    "phoenix",
    "pinlight",
    "reflect",
    "screen",
    "softlight",
    "subtract",
    "vividlight",
    "xor",
    "extremity",
    "softdifference",
    "geometric",
    "harmonic",
    "bleach",
    "stain",
    "interpolate",
    "hardoverlay",
];

/// The blend function `f(top, bottom)` of a mode, on samples of `depth` bits.
fn blend_fn(mode: &str, a: i32, b: i32, depth: u32) -> i32 {
    let max = (1i32 << depth) - 1;
    let half = 1i32 << (depth - 1);
    let (maxf, halff) = (max as f64, half as f64);
    let (af, bf) = (a as f64, b as f64);
    let burn = |a: i32, b: i32| if a == 0 { a } else { (max - ((max - b) << depth) / a).max(0) };
    let dodge = |a: i32, b: i32| if a == max { a } else { ((b << depth) / (max - a)).min(max) };
    let v = match mode {
        "normal" => a,
        "addition" => a + b,
        "grainmerge" => a + b - half,
        "and" => a & b,
        "average" => (a + b) / 2,
        "burn" => burn(a, b),
        "darken" => a.min(b),
        "difference" => (a - b).abs(),
        "grainextract" => half + a - b,
        "divide" => {
            if b == 0 {
                max
            } else {
                max * a / b
            }
        }
        "dodge" => dodge(a, b),
        "exclusion" => a + b - 2 * a * b / max,
        "freeze" => {
            if b == 0 {
                0
            } else {
                max - (max - a) * (max - a) / b
            }
        }
        "glow" => {
            if a == max {
                a
            } else {
                b * b / (max - a)
            }
        }
        "hardlight" => {
            if b < half {
                2 * (a * b / max)
            } else {
                max - 2 * ((max - a) * (max - b) / max)
            }
        }
        "hardmix" => {
            if a < max - b {
                0
            } else {
                max
            }
        }
        "heat" => {
            if a == 0 {
                0
            } else {
                max - (max - b) * (max - b) / a
            }
        }
        "lighten" => a.max(b),
        "linearlight" => {
            if b < half {
                b + 2 * a - max
            } else {
                b + 2 * (a - half)
            }
        }
        "multiply" => a * b / max,
        "multiply128" => ((af - halff) * bf / (halff / 4.0) + halff).clamp(0.0, maxf) as i32,
        "negation" => max - (max - a - b).abs(),
        "or" => a | b,
        "overlay" => {
            if a < half {
                2 * (a * b / max)
            } else {
                max - 2 * ((max - a) * (max - b) / max)
            }
        }
        "phoenix" => a.min(b) - a.max(b) + max,
        "pinlight" => {
            if b < half {
                a.min(2 * b)
            } else {
                a.max(2 * (b - half))
            }
        }
        "reflect" => {
            if b == max {
                b
            } else {
                a * a / (max - b)
            }
        }
        "screen" => max - (max - a) * (max - b) / max,
        "softlight" => a * a / max + 2 * (b * (a * (max - a) / max) / max),
        "subtract" => a - b,
        "vividlight" => {
            if a < half {
                burn(2 * a, b)
            } else {
                dodge(2 * (a - half), b)
            }
        }
        "xor" => a ^ b,
        "extremity" => (max - a - b).abs(),
        "softdifference" => {
            if a > b {
                if b == max {
                    0
                } else {
                    (a - b) * max / (max - b)
                }
            } else if b == 0 {
                0
            } else {
                (b - a) * max / b
            }
        }
        "geometric" => (af * bf).sqrt().round() as i32,
        "harmonic" => {
            if a == 0 && b == 0 {
                0
            } else {
                2 * a * b / (a + b)
            }
        }
        "bleach" => ((max - b) + (max - a) - max) & max,
        "stain" => (2 * max - a - b) & max,
        "interpolate" => {
            let pi = std::f64::consts::PI;
            (maxf * (2.0 - (af * pi / maxf).cos() - (bf * pi / maxf).cos()) * 0.25).round() as i32
        }
        "hardoverlay" => {
            if a == max {
                max
            } else if a > half {
                max * b / (2 * max - 2 * a)
            } else {
                2 * a * b / max
            }
        }
        _ => a,
    };
    v.clamp(0, max)
}

/// Blend table for one plane: `lut[(top << 8) | bottom]`, or `None` for "keep top".
fn blend_lut(mode: &str, opacity: f64) -> Option<Vec<u8>> {
    if mode == "normal" && opacity >= 1.0 {
        return None;
    }
    let mut lut = vec![0u8; 65536];
    for a in 0..256i32 {
        for b in 0..256i32 {
            // The fraction is cut off. Two modes leave the range of a byte and wrap, but only
            // after the opacity was applied.
            let v = match mode {
                "normal" => b as f64 + (a - b) as f64 * opacity,
                "bleach" => a as f64 + (255 - a - b - a) as f64 * opacity,
                "stain" => a as f64 + (2 * 255 - a - b - a) as f64 * opacity,
                _ => a as f64 + (blend_fn(mode, a, b, 8) - a) as f64 * opacity,
            };
            lut[((a << 8) | b) as usize] = v as i32 as u8;
        }
    }
    Some(lut)
}

/// One sample of `depth` > 8 bits.
fn blend_deep(mode: &str, opacity: f64, a: u16, b: u16, depth: u32) -> u16 {
    let (a, b, max) = (a as i32, b as i32, (1i32 << depth) - 1);
    let v = match mode {
        "normal" => b as f64 + (a - b) as f64 * opacity,
        "bleach" => a as f64 + (max - a - b - a) as f64 * opacity,
        "stain" => a as f64 + (2 * max - a - b - a) as f64 * opacity,
        _ => a as f64 + (blend_fn(mode, a, b, depth) - a) as f64 * opacity,
    };
    v as i32 as u16
}

const BLEND_VARS: &[&str] = &["X", "Y", "W", "H", "SW", "SH", "T", "N", "A", "B", "TOP", "BOTTOM"];

/// Mode, opacity and expression of the four components.
struct BlendParams {
    modes: [String; 4],
    opacity: [f64; 4],
    /// `cN_expr` / `all_expr`: replaces mode and opacity of its component.
    exprs: [Option<Expr>; 4],
    luts: Vec<Option<Vec<u8>>>,
    /// Per plane: the same without a table.
    fast: Vec<Option<BlendRow>>,
}

impl BlendParams {
    /// Packed pixels only where all components are treated alike; the others are blended in
    /// planar formats, as everything is in ffmpeg.
    fn formats(&self) -> Vec<PixelFormat> {
        let alike = self.exprs.iter().all(|e| e.is_none())
            && self.modes.windows(2).all(|m| m[0] == m[1])
            && self.opacity.windows(2).all(|o| o[0] == o[1]);
        let mut formats = blend_formats();
        formats.retain(|f| alike || !matches!(f.desc().kind, PixelKind::PackedRgb | PixelKind::PackedYuv));
        formats
    }

    fn configure(&mut self, fmt: PixelFormat, name: &str) -> Result<()> {
        let planes = fmt.desc().planes as usize;
        if self.exprs.iter().any(|e| e.is_some()) && planes == 1 && !fmt.is_gray() {
            return Err(Error::unsupported(format!("{name}: expressions need a planar pixel format (got {fmt})")));
        }
        // Packed formats have one plane holding every component: one mode for all.
        // (more than eight bits: computed as needed)
        self.fast = (0..if fmt.desc().depth > 8 { 0 } else { planes })
            .map(|p| fast_blend(&self.modes[p.min(3)], cpu::tier()).filter(|_| self.opacity[p.min(3)] >= 1.0))
            .collect();
        self.luts = (0..if fmt.desc().depth > 8 { 0 } else { planes })
            .map(|p| blend_lut(&self.modes[p.min(3)], self.opacity[p.min(3)]))
            .collect();
        Ok(())
    }

    /// `top = f(top, bottom)` plane by plane; `n` counts the output frames from 0.
    fn apply(&self, top: &mut VideoFrame, bottom: &VideoFrame, n: i64) {
        let planes = top.format.desc().planes as usize;
        let t = top.pts.map_or(f64::NAN, |p| p as f64 * top.time_base.as_f64());
        if top.format.desc().depth > 8 {
            return self.apply_deep(top, bottom, n, t);
        }
        for p in 0..planes.min(top.planes.len()).min(bottom.planes.len()) {
            let rb = top.format.plane_row_bytes(p, top.width);
            let rows = top.format.plane_height(p, top.height);
            let (sw, sh) = (rb as f64 / top.width.max(1) as f64, rows as f64 / top.height.max(1) as f64);
            let (tp, bp) = (&mut top.planes[p], &bottom.planes[p]);
            let (ts, bs) = (tp.stride, bp.stride);
            if let Some(e) = &self.exprs[p.min(3)] {
                // ffmpeg numbers the frames from 1 here and stores the value like a C cast to
                // uint8 (truncated, wrapping). st()/ld() start afresh on every row; ffmpeg
                // keeps them per thread slice, which depends on the number of threads.
                let row = |(y, trow): (usize, &mut [u8])| {
                    let Some(brow) = bp.data.get(y * bs..y * bs + rb) else { return };
                    let mut st = fffmpeg_core::expr::ExprState::new();
                    let mut v = [0.0, y as f64, rb as f64, rows as f64, sw, sh, t, (n + 1) as f64, 0.0, 0.0, 0.0, 0.0];
                    for (x, (tv, &b)) in trow[..rb].iter_mut().zip(brow).enumerate() {
                        v[0] = x as f64;
                        v[8] = *tv as f64;
                        v[9] = b as f64;
                        v[10] = v[8];
                        v[11] = v[9];
                        let r = e.eval_state(&v, &mut st);
                        *tv = if r.is_finite() { r as i64 as u8 } else { 0 };
                    }
                };
                tp.data.par_chunks_mut(ts).take(rows).enumerate().for_each(row);
                continue;
            }
            // (the rest is done below, all planes in one go)
        }
        // A thread pool that has to be woken for every plane costs more than small planes take.
        let mut bands = Vec::new();
        let mut cost = 0;
        for (p, tp) in top.planes.iter_mut().enumerate().take(planes) {
            let Some(bp) = bottom.planes.get(p) else { break };
            let how = match (self.fast.get(p), self.luts.get(p)) {
                _ if self.exprs[p.min(3)].is_some() => continue,
                (Some(Some(f)), _) => Blender::Fast(*f),
                (_, Some(Some(lut))) => Blender::Table(lut),
                _ => continue,
            };
            let (rb, rows, stride) =
                (top.format.plane_row_bytes(p, top.width), top.format.plane_height(p, top.height), tp.stride);
            cost += rb * rows * if matches!(how, Blender::Fast(_)) { 1 } else { 8 };
            let n = (BLEND_BAND / rb.max(1)).max(1);
            let parts = tp.data.chunks_mut(stride * n).take(rows.div_ceil(n)).enumerate();
            bands.extend(parts.map(|(i, part)| (part, i * n, rows, rb, stride, bp, how)));
        }
        let band = |(part, y0, rows, rb, stride, bp, how): (
            &mut [u8],
            usize,
            usize,
            usize,
            usize,
            &fffmpeg_core::frame::Plane,
            Blender,
        )| {
            for (y, trow) in (y0..rows).zip(part.chunks_mut(stride)) {
                let Some(brow) = bp.data.get(y * bp.stride..y * bp.stride + rb) else { return };
                match how {
                    Blender::Fast(f) => f(&mut trow[..rb], brow),
                    Blender::Table(lut) => {
                        for (t, &b) in trow[..rb].iter_mut().zip(brow) {
                            *t = lut[((*t as usize) << 8) | b as usize];
                        }
                    }
                }
            }
        };
        if cost >= 1 << 20 {
            bands.into_par_iter().for_each(band);
        } else {
            bands.into_iter().for_each(band);
        }
    }
}

/// Blends the second row into the first.
type BlendRow = fn(&mut [u8], &[u8]);

/// How one plane is blended.
#[derive(Clone, Copy)]
enum Blender<'a> {
    Fast(BlendRow),
    Table(&'a [u8]),
}

/// Bytes that one task blends.
const BLEND_BAND: usize = 16 << 10;

/// The modes that need no division but by 255, at full opacity, as loops that compile to
/// vector instructions. The others go through a table.
fn fast_blend(mode: &str, tier: Tier) -> Option<BlendRow> {
    let _ = tier; // (other targets have one tier only)
    /// `v / 255`, up to 255 * 255, without leaving 16 bits: twice as many fit in a vector.
    #[inline(always)]
    fn per(v: i32) -> i32 {
        let v = v as u16;
        (v.wrapping_add(1).wrapping_add(v >> 8) >> 8) as i32
    }
    macro_rules! row {
        (|$a:ident, $b:ident| $f:expr) => {{
            #[inline(always)]
            fn portable(top: &mut [u8], bottom: &[u8]) {
                for (t, &b) in top.iter_mut().zip(bottom) {
                    let ($a, $b) = (*t as i32, b as i32);
                    let v: i32 = $f;
                    *t = v.clamp(0, 255) as u8;
                }
            }
            #[cfg(target_arch = "x86_64")]
            fn avx2(top: &mut [u8], bottom: &[u8]) {
                #[target_feature(enable = "avx2")]
                fn row(top: &mut [u8], bottom: &[u8]) {
                    portable(top, bottom)
                }
                debug_assert!(cpu::detected() >= Tier::Avx2);
                // SAFETY: only chosen (below) if the running CPU supports AVX2.
                unsafe { row(top, bottom) }
            }
            #[cfg(target_arch = "x86_64")]
            let row: BlendRow = if tier.min(cpu::detected()) >= Tier::Avx2 { avx2 } else { portable };
            #[cfg(not(target_arch = "x86_64"))]
            let row: BlendRow = portable;
            row
        }};
    }
    Some(match mode {
        "addition" => row!(|a, b| a + b),
        "grainmerge" => row!(|a, b| a + b - 128),
        "grainextract" => row!(|a, b| 128 + a - b),
        "and" => row!(|a, b| a & b),
        "or" => row!(|a, b| a | b),
        "xor" => row!(|a, b| a ^ b),
        "average" => row!(|a, b| (a + b) >> 1),
        "darken" => row!(|a, b| a.min(b)),
        "lighten" => row!(|a, b| a.max(b)),
        "difference" => row!(|a, b| (a - b).abs()),
        "subtract" => row!(|a, b| a - b),
        "negation" => row!(|a, b| 255 - (255 - a - b).abs()),
        "extremity" => row!(|a, b| (255 - a - b).abs()),
        "phoenix" => row!(|a, b| a.min(b) - a.max(b) + 255),
        "multiply" => row!(|a, b| per(a * b)),
        "screen" => row!(|a, b| 255 - per((255 - a) * (255 - b))),
        "exclusion" => row!(|a, b| {
            let q = per(a * b);
            let rest = a * b - 255 * q;
            a + b - 2 * q - (2 * rest >= 255) as i32
        }),
        "hardlight" => row!(|a, b| if b < 128 { 2 * per(a * b) } else { 255 - 2 * per((255 - a) * (255 - b)) }),
        "overlay" => row!(|a, b| if a < 128 { 2 * per(a * b) } else { 255 - 2 * per((255 - a) * (255 - b)) }),
        _ => return None,
    })
}

impl BlendParams {
    /// [`BlendParams::apply`] for planar formats with more than eight bits.
    fn apply_deep(&self, top: &mut VideoFrame, bottom: &VideoFrame, n: i64, t: f64) {
        let fmt = top.format;
        let depth = fmt.desc().depth as u32;
        let get = |s: &[u8]| u16::from_le_bytes([s[0], s[1]]);
        for p in 0..(fmt.desc().planes as usize).min(top.planes.len()).min(bottom.planes.len()) {
            let (w, rows) = (fmt.plane_width(p, top.width), fmt.plane_height(p, top.height));
            let (sw, sh) = (w as f64 / top.width.max(1) as f64, rows as f64 / top.height.max(1) as f64);
            let (mode, opacity, expr) = (self.modes[p.min(3)].as_str(), self.opacity[p.min(3)], &self.exprs[p.min(3)]);
            if expr.is_none() && mode == "normal" && opacity >= 1.0 {
                continue;
            }
            let (tp, bp) = (&mut top.planes[p], &bottom.planes[p]);
            tp.data.par_chunks_mut(tp.stride).take(rows).enumerate().for_each(|(y, trow)| {
                let pairs = trow[..2 * w]
                    .as_chunks_mut::<2>()
                    .0
                    .iter_mut()
                    .zip(bp.data[y * bp.stride..].as_chunks::<2>().0.iter());
                if let Some(e) = expr {
                    let mut st = fffmpeg_core::expr::ExprState::new();
                    let mut v = [0.0, y as f64, w as f64, rows as f64, sw, sh, t, (n + 1) as f64, 0.0, 0.0, 0.0, 0.0];
                    for (x, (o, b)) in pairs.enumerate() {
                        let (a, b) = (get(o) as f64, get(b) as f64);
                        v[0] = x as f64;
                        (v[8], v[9], v[10], v[11]) = (a, b, a, b);
                        let r = e.eval_state(&v, &mut st);
                        o.copy_from_slice(&(if r.is_finite() { r as i64 as u16 } else { 0 }).to_le_bytes());
                    }
                } else {
                    for (o, b) in pairs {
                        let r = blend_deep(mode, opacity, get(o), get(b), depth);
                        o.copy_from_slice(&r.to_le_bytes());
                    }
                }
            });
        }
    }
}

/// The `cN_mode` / `all_mode` and `cN_opacity` / `all_opacity` options of blend and tblend.
fn parse_blend_modes(o: &Options, name: &str) -> Result<BlendParams> {
    // Two modes have a second name.
    let canonical = |m: &str| match m {
        "addition128" => "grainmerge".to_string(),
        "difference128" => "grainextract".to_string(),
        m => m.to_string(),
    };
    let all_mode = canonical(get(o, &["all_mode"]).unwrap_or("normal"));
    let all_opacity = util::get_f64(o, &["all_opacity"], 1.0)?;
    let all_expr = get(o, &["all_expr"]);
    let mut modes: [String; 4] = Default::default();
    let mut opacity = [1.0; 4];
    let mut exprs: [Option<Expr>; 4] = Default::default();
    for i in 0..4 {
        let m = o.get(&format!("c{i}_mode")).map(canonical).unwrap_or_else(|| all_mode.clone());
        if !BLEND_MODES.contains(&m.as_str()) {
            return Err(Error::arg(format!("{name}: unknown mode '{m}'")));
        }
        modes[i] = m;
        opacity[i] = util::get_f64(o, &[&format!("c{i}_opacity")], all_opacity)?.clamp(0.0, 1.0);
        if let Some(e) = o.get(&format!("c{i}_expr")).or(all_expr) {
            exprs[i] = Some(Expr::parse(e, BLEND_VARS)?);
        }
    }
    Ok(BlendParams { modes, opacity, exprs, luts: Vec::new(), fast: Vec::new() })
}

/// `tblend`: every frame blended with its predecessor (the first frame is dropped).
pub struct TBlend {
    params: BlendParams,
    prev: Option<VideoFrame>,
    n: i64,
}

pub fn make_tblend(o: &Options) -> Result<Box<dyn Filter>> {
    Ok(Box::new(TBlend { params: parse_blend_modes(o, "tblend")?, prev: None, n: 0 }))
}

impl Filter for TBlend {
    crate::geom::one_in_one_out!();
    fn accepted_pix_fmts(&self, _pad: usize) -> Option<Vec<PixelFormat>> {
        Some(self.params.formats())
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let a = inputs.first().ok_or_else(|| Error::arg("tblend: needs an input"))?;
        if !self.params.formats().contains(&a.pix_fmt) {
            return Err(Error::unsupported(format!("tblend: unsupported pixel format {}", a.pix_fmt)));
        }
        self.params.configure(a.pix_fmt, "tblend")?;
        self.prev = None;
        self.n = 0;
        Ok(vec![a.clone()])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let f = frame.into_video()?;
        util::check_frame(&f, "tblend")?;
        if let Some(prev) = self.prev.take() {
            if prev.format == f.format && (prev.width, prev.height) == (f.width, f.height) {
                // The current frame is the top layer, its predecessor the bottom one.
                let mut top = f.clone();
                self.params.apply(&mut top, &prev, self.n);
                self.n += 1;
                out.push((0, Frame::Video(top)));
            }
        }
        self.prev = Some(f);
        Ok(())
    }
}

pub struct Blend {
    params: BlendParams,
    n: i64,
    sync: DualSync,
    format: PixelFormat,
    size: (usize, usize),
}

fn blend_formats() -> Vec<PixelFormat> {
    util::byte_formats()
        .into_iter()
        .filter(|f| {
            let d = f.desc();
            d.depth == 8
                || (matches!(d.kind, PixelKind::PlanarYuv | PixelKind::PlanarRgb | PixelKind::Gray) && d.depth <= 12)
        })
        .collect()
}

pub fn make_blend(o: &Options) -> Result<Box<dyn Filter>> {
    let params = parse_blend_modes(o, "blend")?;
    let (action, shortest) = parse_eof_action(o)?;
    Ok(Box::new(Blend {
        params,
        n: 0,
        sync: DualSync::new(action, shortest),
        format: PixelFormat::Yuv420p,
        size: (0, 0),
    }))
}

impl Blend {
    fn process(&mut self, out: &mut FilterOutput) -> Result<()> {
        while let Some((mut top, with)) = self.sync.pop() {
            if with {
                let bottom = self.sync.cur.as_ref().unwrap();
                if top.format != bottom.format || (top.width, top.height) != (bottom.width, bottom.height) {
                    return Err(Error::invalid("blend: the two inputs must have the same size and pixel format"));
                }
                self.params.apply(&mut top, bottom, self.n);
            }
            self.n += 1;
            out.push((0, Frame::Video(top)));
        }
        Ok(())
    }
}

impl Filter for Blend {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video, MediaType::Video]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video]
    }
    fn accepted_pix_fmts(&self, _pad: usize) -> Option<Vec<PixelFormat>> {
        Some(self.params.formats())
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        if inputs.len() != 2 {
            return Err(Error::arg("blend: needs two inputs"));
        }
        let (a, b) = (&inputs[0], &inputs[1]);
        if (a.width, a.height) != (b.width, b.height) || a.width == 0 || a.height == 0 {
            return Err(Error::arg(format!(
                "blend: input sizes differ ({}x{} vs {}x{})",
                a.width, a.height, b.width, b.height
            )));
        }
        if !self.params.formats().contains(&a.pix_fmt) {
            return Err(Error::unsupported(format!("blend: unsupported pixel format {}", a.pix_fmt)));
        }
        self.format = a.pix_fmt;
        self.size = (a.width, a.height);
        self.params.configure(a.pix_fmt, "blend")?;
        self.n = 0;
        self.sync.reset();
        // The output runs on the time base both inputs fit in.
        let mut l = a.clone();
        l.time_base = common_time_base(a.time_base, b.time_base);
        self.sync.out_tb = Some(l.time_base);
        Ok(vec![l])
    }
    fn push(&mut self, pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let mut f = frame.into_video()?;
        util::check_frame(&f, "blend")?;
        if f.format != self.format {
            f = pixconv::convert(&f, self.format)?;
        }
        if (f.width, f.height) != self.size {
            return Err(Error::invalid("blend: frame size differs from the configured input"));
        }
        self.sync.push(pad.min(1), f);
        self.process(out)
    }
    fn input_eof(&mut self, pad: usize, out: &mut FilterOutput) -> Result<()> {
        self.sync.eof[pad.min(1)] = true;
        self.process(out)
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        self.sync.eof = [true, true];
        self.process(out)
    }
    fn is_done(&self) -> bool {
        self.sync.is_done()
    }
}

// ------------------------------------------------------------------ concat

pub struct Concat {
    n: usize,
    v: usize,
    a: usize,
    cur: usize,
    /// Start of the current segment in the output, microseconds.
    offset_us: i64,
    /// Latest end time seen in the current segment, microseconds.
    seg_end_us: i64,
    pending: Vec<VecDeque<Frame>>,
    eof: Vec<bool>,
    /// Default frame duration per video input pad (microseconds).
    default_dur_us: Vec<i64>,
    out_rates: Vec<u32>,
}

pub fn make_concat(o: &Options) -> Result<Box<dyn Filter>> {
    let n = util::get_i64(o, &["n"], 2)?;
    let v = util::get_i64(o, &["v"], 1)?;
    let a = util::get_i64(o, &["a"], 0)?;
    if !(1..=1024).contains(&n) || !(0..=64).contains(&v) || !(0..=64).contains(&a) || v + a == 0 {
        return Err(Error::arg("concat: invalid n / v / a"));
    }
    let (n, v, a) = (n as usize, v as usize, a as usize);
    let pads = n * (v + a);
    Ok(Box::new(Concat {
        n,
        v,
        a,
        cur: 0,
        offset_us: 0,
        seg_end_us: 0,
        pending: vec![VecDeque::new(); pads],
        eof: vec![false; pads],
        default_dur_us: vec![40_000; pads],
        out_rates: Vec::new(),
    }))
}

impl Concat {
    fn per_seg(&self) -> usize {
        self.v + self.a
    }

    fn emit(&mut self, idx: usize, pad: usize, frame: Frame, out: &mut FilterOutput) {
        match frame {
            Frame::Video(mut f) => {
                let start = f.pts.map(|p| rescale(p, f.time_base, Rational::MICROS)).unwrap_or(self.seg_end_us);
                let dur = if f.duration > 0 {
                    rescale(f.duration, f.time_base, Rational::MICROS)
                } else {
                    self.default_dur_us[pad]
                };
                self.seg_end_us = self.seg_end_us.max(start + dur);
                f.pts = Some(start + self.offset_us);
                f.duration = dur;
                f.time_base = Rational::MICROS;
                out.push((idx, Frame::Video(f)));
            }
            Frame::Audio(mut f) => {
                let sr = f.sample_rate.max(1);
                let tb = Rational::new(1, sr as i64);
                let start = f.pts.map(|p| rescale(p, f.time_base, Rational::MICROS)).unwrap_or(self.seg_end_us);
                let dur = rescale(f.samples() as i64, tb, Rational::MICROS);
                self.seg_end_us = self.seg_end_us.max(start + dur);
                let out_tb = Rational::new(1, self.out_rates.get(idx - self.v).copied().unwrap_or(sr).max(1) as i64);
                let base = f
                    .pts
                    .map(|p| rescale(p, f.time_base, out_tb))
                    .unwrap_or_else(|| rescale(start, Rational::MICROS, out_tb));
                f.pts = Some(base + rescale(self.offset_us, Rational::MICROS, out_tb));
                f.time_base = out_tb;
                out.push((idx, Frame::Audio(f)));
            }
        }
    }

    /// Move on while every pad of the current segment has ended.
    fn advance(&mut self, out: &mut FilterOutput) {
        let per = self.per_seg();
        while self.cur < self.n && (0..per).all(|i| self.eof[self.cur * per + i]) {
            self.offset_us += self.seg_end_us;
            self.seg_end_us = 0;
            self.cur += 1;
            if self.cur < self.n {
                for i in 0..per {
                    let pad = self.cur * per + i;
                    while let Some(f) = self.pending[pad].pop_front() {
                        self.emit(i, pad, f, out);
                    }
                }
            }
        }
    }
}

impl Filter for Concat {
    /// Every segment's audio stream `k` takes the format of the first segment's.
    fn audio_input_ref(&self, pad: usize) -> Option<(usize, bool)> {
        let per = self.per_seg().max(1);
        (pad >= per).then_some((pad % per, true))
    }
    fn audio_format_pref(&self) -> fffmpeg_core::AudioFormatPref {
        fffmpeg_core::AudioFormatPref::Input
    }
    fn inputs(&self) -> Vec<MediaType> {
        let mut v = Vec::with_capacity(self.n * self.per_seg());
        for _ in 0..self.n {
            v.extend(std::iter::repeat(MediaType::Video).take(self.v));
            v.extend(std::iter::repeat(MediaType::Audio).take(self.a));
        }
        v
    }
    fn outputs(&self) -> Vec<MediaType> {
        let mut v = vec![MediaType::Video; self.v];
        v.extend(std::iter::repeat(MediaType::Audio).take(self.a));
        v
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let per = self.per_seg();
        if inputs.len() != self.n * per {
            return Err(Error::arg(format!("concat: expected {} inputs, got {}", self.n * per, inputs.len())));
        }
        let mut outs = Vec::with_capacity(per);
        self.out_rates.clear();
        for i in 0..per {
            let first = &inputs[i];
            let want = if i < self.v { MediaType::Video } else { MediaType::Audio };
            for s in 0..self.n {
                let l = &inputs[s * per + i];
                if l.media != want {
                    return Err(Error::arg(format!("concat: input {} has the wrong media type", s * per + i)));
                }
                if i < self.v {
                    if (l.width, l.height) != (first.width, first.height) {
                        return Err(Error::arg(format!(
                            "concat: segment {s} video size {}x{} differs from {}x{} (scale the inputs first)",
                            l.width, l.height, first.width, first.height
                        )));
                    }
                    let fr =
                        if l.frame_rate.num > 0 && l.frame_rate.den > 0 { l.frame_rate } else { Rational::new(25, 1) };
                    self.default_dur_us[s * per + i] = rescale(1, fr.inv(), Rational::MICROS).max(1);
                } else if (l.sample_rate, l.channels) != (first.sample_rate, first.channels) {
                    return Err(Error::arg(format!(
                        "concat: segment {s} audio format differs from the first segment (resample the inputs first)"
                    )));
                }
            }
            let mut o = first.clone();
            if i < self.v {
                o.time_base = Rational::MICROS;
            } else {
                o.time_base = Rational::new(1, first.sample_rate.max(1) as i64);
                self.out_rates.push(first.sample_rate.max(1));
            }
            outs.push(o);
        }
        self.cur = 0;
        self.offset_us = 0;
        self.seg_end_us = 0;
        self.pending.iter_mut().for_each(|q| q.clear());
        self.eof.iter_mut().for_each(|e| *e = false);
        Ok(outs)
    }
    fn push(&mut self, pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let per = self.per_seg();
        if pad >= self.n * per {
            return Err(Error::arg("concat: no such input"));
        }
        let (seg, idx) = (pad / per, pad % per);
        if (idx < self.v) != frame.is_video() {
            return Err(Error::invalid("concat: frame of the wrong media type"));
        }
        match seg.cmp(&self.cur) {
            Ordering::Less => {} // its segment is already over
            Ordering::Equal => self.emit(idx, pad, frame, out),
            Ordering::Greater => self.pending[pad].push_back(frame),
        }
        Ok(())
    }
    fn input_eof(&mut self, pad: usize, out: &mut FilterOutput) -> Result<()> {
        if pad < self.eof.len() {
            self.eof[pad] = true;
        }
        self.advance(out);
        Ok(())
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        self.eof.iter_mut().for_each(|e| *e = true);
        self.advance(out);
        Ok(())
    }
    fn is_done(&self) -> bool {
        self.cur >= self.n
    }
}

// ------------------------------------------------------------------ interleave

pub struct Interleave {
    n: usize,
    queues: Vec<VecDeque<VideoFrame>>,
    eof: Vec<bool>,
}

pub fn make_interleave(o: &Options) -> Result<Box<dyn Filter>> {
    let n = util::get_i64(o, &["nb_inputs", "n"], 2)?;
    if !(1..=1024).contains(&n) {
        return Err(Error::arg("interleave: invalid number of inputs"));
    }
    let n = n as usize;
    Ok(Box::new(Interleave { n, queues: vec![VecDeque::new(); n], eof: vec![false; n] }))
}

impl Interleave {
    fn process(&mut self, out: &mut FilterOutput) {
        loop {
            // A frame can go out once every input that is still running has one queued.
            if (0..self.n).any(|i| self.queues[i].is_empty() && !self.eof[i]) {
                return;
            }
            let mut best: Option<usize> = None;
            for i in 0..self.n {
                let Some(f) = self.queues[i].front() else { continue };
                if best.is_none_or(|b| cmp_frames(f, self.queues[b].front().unwrap()) == Ordering::Less) {
                    best = Some(i);
                }
            }
            match best {
                Some(i) => {
                    let Some(mut f) = self.queues[i].pop_front() else { return };
                    if self.n > 1 {
                        f.pts = f.pts.map(|p| rescale(p, f.time_base, Rational::MICROS));
                        f.duration = rescale(f.duration, f.time_base, Rational::MICROS);
                        f.time_base = Rational::MICROS;
                    }
                    out.push((0, Frame::Video(f)))
                }
                None => return,
            }
        }
    }
}

impl Filter for Interleave {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video; self.n]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video]
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        if inputs.len() != self.n {
            return Err(Error::arg(format!("interleave: expected {} inputs, got {}", self.n, inputs.len())));
        }
        self.queues.iter_mut().for_each(|q| q.clear());
        self.eof.iter_mut().for_each(|e| *e = false);
        let mut out = inputs[0].clone();
        if self.n > 1 {
            // frames come as they come
            out.frame_rate = Rational::ZERO;
            out.time_base = Rational::MICROS;
        }
        Ok(vec![out])
    }
    fn push(&mut self, pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        if pad >= self.n {
            return Err(Error::arg("interleave: no such input"));
        }
        self.queues[pad].push_back(frame.into_video()?);
        self.process(out);
        Ok(())
    }
    fn input_eof(&mut self, pad: usize, out: &mut FilterOutput) -> Result<()> {
        if pad < self.n {
            self.eof[pad] = true;
        }
        self.process(out);
        Ok(())
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        self.eof.iter_mut().for_each(|e| *e = true);
        self.process(out);
        Ok(())
    }
}

// ------------------------------------------------------------------ tile

pub struct Tile {
    cols: usize,
    rows: usize,
    nb_frames: usize,
    margin: usize,
    padding: usize,
    rgba: [u8; 4],
    cell: (usize, usize),
    out: (usize, usize),
    canvas: Option<VideoFrame>,
    count: usize,
    /// The last frames of a picture that are shown again as the first of the next one.
    overlap: usize,
    again: VecDeque<VideoFrame>,
    /// Cells left empty at the start of the first picture.
    init_padding: usize,
    /// Something new was put on the canvas.
    fresh: bool,
}

pub fn make_tile(o: &Options) -> Result<Box<dyn Filter>> {
    let layout = get(o, &["layout"]).unwrap_or("6x5");
    let (cols, rows) =
        util::parse_video_size(layout).map_err(|_| Error::arg(format!("tile: invalid layout '{layout}'")))?;
    if cols * rows > 65536 {
        return Err(Error::arg("tile: layout is too large"));
    }
    let nb = util::get_i64(o, &["nb_frames"], 0)?;
    if nb < 0 || nb as usize > cols * rows {
        return Err(Error::arg("tile: nb_frames must not exceed the layout size"));
    }
    let nb = if nb == 0 { cols * rows } else { nb as usize };
    let part = |name: &str| -> Result<usize> {
        let v = util::get_i64(o, &[name], 0)?;
        usize::try_from(v)
            .ok()
            .filter(|v| *v < nb)
            .ok_or_else(|| Error::arg(format!("tile: {name} must be less than {nb}, the number of frames")))
    };
    let (overlap, init_padding) = (part("overlap")?, part("init_padding")?);
    let margin = util::get_i64(o, &["margin"], 0)?;
    let padding = util::get_i64(o, &["padding"], 0)?;
    if !(0..=1024).contains(&margin) || !(0..=1024).contains(&padding) {
        return Err(Error::arg("tile: margin / padding must be in 0..1024"));
    }
    Ok(Box::new(Tile {
        cols,
        rows,
        nb_frames: nb,
        margin: margin as usize,
        padding: padding as usize,
        rgba: parse_color(get(o, &["color"]).unwrap_or("black"))?,
        cell: (0, 0),
        out: (0, 0),
        canvas: None,
        count: init_padding,
        overlap,
        again: VecDeque::new(),
        init_padding,
        fresh: false,
    }))
}

impl Tile {
    fn finish(&mut self, out: &mut FilterOutput) {
        if let Some(c) = self.canvas.take().filter(|_| self.fresh) {
            out.push((0, Frame::Video(c)));
        }
        self.fresh = false;
        self.count = 0;
    }
    fn put(&mut self, f: &VideoFrame) {
        if self.canvas.is_none() {
            let mut c = VideoFrame::new(f.format, self.out.0, self.out.1);
            c.copy_props(f);
            c.color = f.color;
            // one tick of the output rate
            c.duration = f.duration.saturating_mul((self.nb_frames - self.overlap) as i64);
            let fill = util::fill_color(f.format, &f.color, self.rgba);
            util::fill_frame(&mut c, &fill);
            self.canvas = Some(c);
        }
        let (col, row) = (self.count % self.cols, self.count / self.cols);
        let x = self.margin + col * self.cell.0;
        let y = self.margin + row * self.cell.1;
        if let Some(c) = &mut self.canvas {
            util::blit(c, f, x, y);
        }
        self.count += 1;
    }
}

impl Filter for Tile {
    crate::geom::one_in_one_out!();
    fn accepted_pix_fmts(&self, _pad: usize) -> Option<Vec<PixelFormat>> {
        Some(util::byte_formats())
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let inp = inputs.first().ok_or_else(|| Error::arg("tile: missing input"))?;
        if inp.width == 0 || inp.height == 0 {
            return Err(Error::arg("tile: input has no size"));
        }
        // (nothing is rounded to the chroma grid: the picture is as large as was asked for)
        self.cell = (inp.width + self.padding, inp.height + self.padding);
        let w = 2 * self.margin + self.cols * inp.width + (self.cols - 1) * self.padding;
        let h = 2 * self.margin + self.rows * inp.height + (self.rows - 1) * self.padding;
        let (w, h) = util::check_dims(w as i64, h as i64, "tile")?;
        self.out = (w, h);
        self.canvas = None;
        self.count = self.init_padding;
        self.again.clear();
        let mut out = inp.clone();
        out.width = w;
        out.height = h;
        if inp.frame_rate.num > 0 {
            out.frame_rate =
                Rational::new(inp.frame_rate.num, inp.frame_rate.den * (self.nb_frames - self.overlap) as i64)
                    .reduced();
        }
        Ok(vec![out])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let f = frame.into_video()?;
        util::check_frame(&f, "tile")?;
        if !util::byte_formats().contains(&f.format) || self.out.0 == 0 {
            return Err(Error::unsupported(format!("tile: unsupported pixel format {}", f.format)));
        }
        if self.canvas.as_ref().is_some_and(|c| c.format != f.format) {
            self.finish(out);
        }
        if self.count == 0 && self.overlap > 0 {
            for old in std::mem::take(&mut self.again) {
                self.put(&old);
            }
        }
        self.put(&f);
        if !self.fresh {
            // the picture has the time of the first frame that is new in it
            if let Some(c) = &mut self.canvas {
                (c.pts, c.duration) = (f.pts, f.duration.saturating_mul((self.nb_frames - self.overlap) as i64));
            }
        }
        self.fresh = true;
        if self.overlap > 0 {
            if self.again.len() == self.overlap {
                self.again.pop_front();
            }
            self.again.push_back(f);
        }
        if self.count >= self.nb_frames {
            self.finish(out);
        }
        Ok(())
    }
    fn input_eof(&mut self, _pad: usize, out: &mut FilterOutput) -> Result<()> {
        self.finish(out);
        Ok(())
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        self.finish(out);
        Ok(())
    }
}

// ------------------------------------------------------------------ alphaextract / alphamerge

fn alpha_formats() -> Vec<PixelFormat> {
    use PixelFormat::*;
    vec![
        Yuva420p,
        Yuva422p,
        Yuva444p,
        Rgba,
        Bgra,
        Argb,
        Abgr,
        Gbrap,
        Ya8,
        Yuva420p10le,
        Yuva422p10le,
        Yuva444p10le,
        Yuva422p12le,
        Yuva444p12le,
        Gbrap10le,
        Gbrap12le,
    ]
}

/// Byte offset of the alpha sample inside a packed pixel and the pixel size.
fn packed_alpha(fmt: PixelFormat) -> Option<(usize, usize)> {
    if fmt == PixelFormat::Ya8 {
        return Some((1, 2));
    }
    pixconv::rgb8_layout(fmt).and_then(|l| l.3.map(|a| (a, l.4)))
}

pub struct AlphaExtract;

pub fn make_alphaextract(_o: &Options) -> Result<Box<dyn Filter>> {
    Ok(Box::new(AlphaExtract))
}

impl Filter for AlphaExtract {
    crate::geom::one_in_one_out!();
    fn accepted_pix_fmts(&self, _pad: usize) -> Option<Vec<PixelFormat>> {
        Some(alpha_formats())
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let inp = inputs.first().ok_or_else(|| Error::arg("alphaextract: missing input"))?;
        let mut out = inp.clone();
        out.pix_fmt = ExtractPlanes::out_format(inp.pix_fmt);
        out.color = ColorInfo { range: ColorRange::Full, ..inp.color };
        Ok(vec![out])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let f = frame.into_video()?;
        util::check_frame(&f, "alphaextract")?;
        let mut g = VideoFrame::new(ExtractPlanes::out_format(f.format), f.width, f.height);
        g.copy_props(&f);
        g.color = ColorInfo { range: ColorRange::Full, ..f.color };
        let w = f.width * f.format.bytes_per_sample();
        if let Some((ao, px)) = packed_alpha(f.format) {
            let sp = &f.planes[0];
            for (y, drow) in g.planes[0].data.chunks_exact_mut(w).enumerate() {
                let srow = &sp.data[y * sp.stride..y * sp.stride + w * px];
                for (d, s) in drow.iter_mut().zip(srow.chunks_exact(px)) {
                    *d = s[ao];
                }
            }
        } else if f.format.has_alpha() && f.planes.len() >= 4 {
            let sp = &f.planes[3];
            for (y, drow) in g.planes[0].data.chunks_exact_mut(w).enumerate() {
                drow.copy_from_slice(&sp.data[y * sp.stride..y * sp.stride + w]);
            }
        } else {
            return Err(Error::unsupported(format!("alphaextract: pixel format {} has no alpha", f.format)));
        }
        out.push((0, Frame::Video(g)));
        Ok(())
    }
}

pub struct AlphaMerge {
    sync: DualSync,
    format: PixelFormat,
}

fn alphamerge_formats() -> Vec<PixelFormat> {
    use PixelFormat::*;
    vec![Yuva420p, Yuva422p, Yuva444p, Rgba, Bgra, Argb, Abgr, Gbrap]
}

/// The alpha-capable format closest to `fmt`.
fn with_alpha(fmt: PixelFormat) -> PixelFormat {
    use PixelFormat::*;
    match fmt {
        f if alphamerge_formats().contains(&f) => f,
        Yuv420p | Nv12 | Nv21 | Yuv410p | Yuv411p => Yuva420p,
        Yuv422p | Yuyv422 | Uyvy422 => Yuva422p,
        Yuv444p | Yuv440p => Yuva444p,
        Bgr24 => Bgra,
        Gbrp => Gbrap,
        f if f.is_yuv() => Yuva444p,
        _ => Rgba,
    }
}

pub fn make_alphamerge(o: &Options) -> Result<Box<dyn Filter>> {
    let (action, shortest) = parse_eof_action(o)?;
    Ok(Box::new(AlphaMerge { sync: DualSync::new(action, shortest), format: PixelFormat::Yuva420p }))
}

impl AlphaMerge {
    fn process(&mut self, out: &mut FilterOutput) -> Result<()> {
        while let Some((mut m, with)) = self.sync.pop() {
            if with {
                let a = self.sync.cur.as_ref().unwrap();
                if (a.width, a.height) != (m.width, m.height) {
                    return Err(Error::invalid("alphamerge: the alpha input must have the size of the main input"));
                }
                let w = m.width;
                let ap = &a.planes[0];
                if let Some((ao, px)) = packed_alpha(m.format) {
                    let mp = &mut m.planes[0];
                    let ms = mp.stride;
                    for (y, drow) in mp.data.chunks_mut(ms).take(a.height).enumerate() {
                        let arow = &ap.data[y * ap.stride..y * ap.stride + w];
                        for (d, &s) in drow.chunks_exact_mut(px).zip(arow) {
                            d[ao] = s;
                        }
                    }
                } else if m.planes.len() >= 4 {
                    let mp = &mut m.planes[3];
                    let ms = mp.stride;
                    for (y, drow) in mp.data.chunks_mut(ms).take(a.height).enumerate() {
                        drow[..w].copy_from_slice(&ap.data[y * ap.stride..y * ap.stride + w]);
                    }
                }
            }
            out.push((0, Frame::Video(m)));
        }
        Ok(())
    }
}

impl Filter for AlphaMerge {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video, MediaType::Video]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video]
    }
    fn accepted_pix_fmts(&self, pad: usize) -> Option<Vec<PixelFormat>> {
        if pad == 0 {
            Some(alphamerge_formats())
        } else {
            Some(vec![PixelFormat::Gray8])
        }
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        if inputs.len() != 2 {
            return Err(Error::arg("alphamerge: needs a main and an alpha input"));
        }
        let (m, a) = (&inputs[0], &inputs[1]);
        if (m.width, m.height) != (a.width, a.height) || m.width == 0 || m.height == 0 {
            return Err(Error::arg(format!(
                "alphamerge: input frame sizes do not match ({}x{} vs {}x{})",
                m.width, m.height, a.width, a.height
            )));
        }
        self.format = with_alpha(m.pix_fmt);
        self.sync.reset();
        let mut out = m.clone();
        out.pix_fmt = self.format;
        Ok(vec![out])
    }
    fn push(&mut self, pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let mut f = frame.into_video()?;
        util::check_frame(&f, "alphamerge")?;
        if pad == 0 {
            if f.format != self.format {
                f = pixconv::convert(&f, self.format)?;
            }
        } else if f.format != PixelFormat::Gray8 {
            let full = ColorInfo { range: ColorRange::Full, ..ColorInfo::UNSPECIFIED };
            f = pixconv::convert_with(&f, PixelFormat::Gray8, full)?;
        }
        self.sync.push(pad.min(1), f);
        self.process(out)
    }
    fn input_eof(&mut self, pad: usize, out: &mut FilterOutput) -> Result<()> {
        self.sync.eof[pad.min(1)] = true;
        self.process(out)
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        self.sync.eof = [true, true];
        self.process(out)
    }
    fn is_done(&self) -> bool {
        self.sync.is_done()
    }
}

// ------------------------------------------------------------------ extractplanes

pub struct ExtractPlanes {
    /// Requested planes as letters (y u v a r g b), in output order.
    planes: Vec<char>,
}

pub fn make_extractplanes(o: &Options) -> Result<Box<dyn Filter>> {
    let spec = get(o, &["planes"]).unwrap_or("r");
    let mut planes = Vec::new();
    for p in spec.split('+').map(|s| s.trim()).filter(|s| !s.is_empty()) {
        match p {
            "y" | "u" | "v" | "a" | "r" | "g" | "b" => planes.push(p.chars().next().unwrap()),
            _ => return Err(Error::arg(format!("extractplanes: unknown plane '{p}'"))),
        }
    }
    let yuv = planes.iter().any(|c| "yuv".contains(*c));
    let rgb = planes.iter().any(|c| "rgb".contains(*c));
    if planes.is_empty() || (yuv && rgb) {
        return Err(Error::arg("extractplanes: select planes of one colour family (y+u+v+a or r+g+b+a)"));
    }
    Ok(Box::new(ExtractPlanes { planes }))
}

impl ExtractPlanes {
    fn plane_index(fmt: PixelFormat, c: char) -> Option<usize> {
        let d = fmt.desc();
        match (d.kind, c) {
            (PixelKind::PlanarYuv, 'y') | (PixelKind::Gray, 'y') => Some(0),
            (PixelKind::PlanarYuv, 'u') => Some(1),
            (PixelKind::PlanarYuv, 'v') => Some(2),
            (PixelKind::PlanarYuv, 'a') | (PixelKind::PlanarRgb, 'a') if d.alpha => Some(3),
            (PixelKind::PlanarRgb, 'g') => Some(0),
            (PixelKind::PlanarRgb, 'b') => Some(1),
            (PixelKind::PlanarRgb, 'r') => Some(2),
            _ => None,
        }
    }
    fn out_format(fmt: PixelFormat) -> PixelFormat {
        match fmt.desc().depth {
            10 => PixelFormat::Gray10le,
            12 => PixelFormat::Gray12le,
            8 => PixelFormat::Gray8,
            _ => PixelFormat::Gray16le,
        }
    }
}

impl Filter for ExtractPlanes {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video; self.planes.len()]
    }
    fn accepted_pix_fmts(&self, _pad: usize) -> Option<Vec<PixelFormat>> {
        Some(
            PixelFormat::ALL
                .iter()
                .copied()
                .filter(|f| f.desc().planes > 1 || (f.desc().kind == PixelKind::Gray && !f.desc().alpha))
                .filter(|f| self.planes.iter().all(|c| Self::plane_index(*f, *c).is_some()))
                .collect(),
        )
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let inp = inputs.first().ok_or_else(|| Error::arg("extractplanes: missing input"))?;
        let mut outs = Vec::new();
        for &c in &self.planes {
            let p = Self::plane_index(inp.pix_fmt, c)
                .ok_or_else(|| Error::arg(format!("extractplanes: pixel format {} has no '{c}' plane", inp.pix_fmt)))?;
            let mut o = inp.clone();
            o.pix_fmt = Self::out_format(inp.pix_fmt);
            o.width = inp.pix_fmt.plane_width(p, inp.width);
            o.height = inp.pix_fmt.plane_height(p, inp.height);
            outs.push(o);
        }
        Ok(outs)
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let f = frame.into_video()?;
        util::check_frame(&f, "extractplanes")?;
        let infos = plane_infos(f.format);
        for (i, &c) in self.planes.iter().enumerate() {
            let p = Self::plane_index(f.format, c).ok_or_else(|| {
                Error::unsupported(format!("extractplanes: pixel format {} has no '{c}' plane", f.format))
            })?;
            let (w, h) = (f.format.plane_width(p, f.width), f.format.plane_height(p, f.height));
            let mut g = VideoFrame::new(Self::out_format(f.format), w, h);
            g.copy_props(&f);
            g.color = f.color;
            let rb = w * infos[p].px;
            let sp = &f.planes[p];
            if rb > 0 {
                for (y, drow) in g.planes[0].data.chunks_exact_mut(rb).enumerate() {
                    drow.copy_from_slice(&sp.data[y * sp.stride..y * sp.stride + rb]);
                }
            }
            out.push((i, Frame::Video(g)));
        }
        Ok(())
    }
}

/// Build an F32 audio frame (used by tests and callers that feed `concat`).
pub fn audio_frame_f32(channels: Vec<Vec<f32>>, sample_rate: u32, pts: i64) -> AudioFrame {
    let mut f = AudioFrame::new(fffmpeg_core::AudioData::F32(channels), sample_rate);
    f.pts = Some(pts);
    f
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    fn g(v: u8, pts: i64) -> VideoFrame {
        gray(&[&[v, v], &[v, v]], pts)
    }
    fn vals(frames: &[(usize, VideoFrame)]) -> Vec<u8> {
        frames.iter().map(|(_, f)| f.planes[0].data[0]).collect()
    }

    #[test]
    fn split_duplicates() {
        let frames = vec![g(1, 0), g(2, 1)];
        let (links, out) = run_n("split", "", &[frames.clone()]);
        assert_eq!(links.len(), 2);
        assert_eq!(
            out.iter().map(|(p, f)| (*p, f.planes[0].data[0])).collect::<Vec<_>>(),
            vec![(0, 1), (1, 1), (0, 2), (1, 2)]
        );
        let f = reg().make_filter("split", "5").unwrap();
        assert_eq!(f.outputs().len(), 5);
        let (links, out) = run_n("split", "outputs=3", &[frames]);
        assert_eq!((links.len(), out.len()), (3, 6));
    }

    #[test]
    fn blending_without_a_table() {
        let mut n = 0;
        for (mode, tier) in BLEND_MODES.iter().flat_map(|m| Tier::ALL.map(|t| (m, t))) {
            let Some(f) = fast_blend(mode, tier) else { continue };
            n += 1;
            let lut = blend_lut(mode, 1.0).unwrap();
            let bottom: Vec<u8> = (0..=255).collect();
            for a in 0..=255usize {
                let mut top = vec![a as u8; 256];
                f(&mut top, &bottom);
                assert!(top == lut[a << 8..(a + 1) << 8], "{mode} {tier:?} {a}");
            }
        }
        assert_eq!(n, 19 * Tier::ALL.len());
    }

    #[test]
    fn overlay_alpha_blends() {
        let main = flat(PixelFormat::Rgb24, 4, 4, [0, 0, 0, 255]);
        let mut ov = flat(PixelFormat::Rgba, 2, 2, [200, 100, 50, 255]);
        // Second column half transparent, bottom row fully transparent.
        for px in ov.planes[0].data.chunks_exact_mut(4).enumerate() {
            let (i, p) = px;
            p[3] = if i >= 2 {
                0
            } else if i == 1 {
                128
            } else {
                255
            };
        }
        let (li, out) = run_n("overlay", "x=1:y=2:format=rgb", &[vec![main.clone()], vec![ov.clone()]]);
        assert_eq!(li[0].pix_fmt, PixelFormat::Rgb24);
        let o = &out[0].1;
        let px = |x: usize, y: usize| o.planes[0].data[(y * 4 + x) * 3..(y * 4 + x) * 3 + 3].to_vec();
        assert_eq!(px(0, 0), vec![0, 0, 0]);
        assert_eq!(px(1, 2), vec![200, 100, 50]);
        assert_eq!(px(2, 2), vec![100, 50, 25]);
        assert_eq!(px(1, 3), vec![0, 0, 0]);
        // Expressions and clipping: bottom-right corner, partly outside.
        let (_, out) = run_n("overlay", "main_w-overlay_w+1:H-h:format=rgb", &[vec![main.clone()], vec![ov.clone()]]);
        let o = &out[0].1;
        assert_eq!(o.planes[0].data[(2 * 4 + 3) * 3], 200);
        // Negative offsets.
        let (_, out) = run_n("overlay", "-1:0:format=rgb", &[vec![main.clone()], vec![ov]]);
        assert_eq!(out[0].1.planes[0].data[0], 100);
    }

    #[test]
    fn overlay_yuv420_opaque_and_transparent() {
        let main = flat(PixelFormat::Yuv420p, 8, 8, [0, 0, 0, 255]);
        let ov = flat(PixelFormat::Yuva420p, 4, 4, [255, 0, 0, 255]);
        let (_, out) = run_n("overlay", "2:2", &[vec![main.clone()], vec![ov.clone()]]);
        let o = &out[0].1;
        assert_eq!(o.format, PixelFormat::Yuv420p);
        assert_eq!(o.planes[0].data[2 * 8 + 2], 81);
        assert_eq!(o.planes[0].data[0], 16);
        assert_eq!((o.planes[1].data[4 + 1], o.planes[2].data[4 + 1]), (90, 240));
        assert_eq!(o.planes[1].data[0], 128);
        // A fully transparent overlay changes nothing.
        let mut clear = ov.clone();
        clear.planes[3].data.fill(0);
        let (_, out) = run_n("overlay", "2:2", &[vec![main.clone()], vec![clear]]);
        assert_eq!(out[0].1.to_packed_bytes(), main.to_packed_bytes());
        // An RGBA overlay is converted on the fly.
        let rgba = flat(PixelFormat::Rgba, 4, 4, [255, 0, 0, 255]);
        let (_, out) = run_n("overlay", "x=2:y=2:format=auto", &[vec![main.clone()], vec![rgba]]);
        assert!((out[0].1.planes[0].data[2 * 8 + 2] as i32 - 81).abs() <= 2);
        // Positions snap to the chroma grid.
        let (_, out) = run_n("overlay", "3:3", &[vec![main], vec![ov]]);
        assert_eq!(out[0].1.planes[0].data[2 * 8 + 2], 81);
    }

    #[test]
    fn overlay_sync_and_eof_actions() {
        let main: Vec<VideoFrame> = (0..6)
            .map(|i| {
                let mut f = flat(PixelFormat::Rgb24, 2, 2, [0, 0, 0, 255]);
                f.pts = Some(i);
                f
            })
            .collect();
        // Overlay frames at pts 2 and 4 with different colours.
        let mk = |v: u8, pts: i64| {
            let mut f = flat(PixelFormat::Rgba, 2, 2, [v, v, v, 255]);
            f.pts = Some(pts);
            f
        };
        let ov = vec![mk(50, 2), mk(90, 4)];
        let reds = |out: &[(usize, VideoFrame)]| out.iter().map(|(_, f)| f.planes[0].data[0]).collect::<Vec<_>>();
        let (_, out) = run_n("overlay", "format=rgb", &[main.clone(), ov.clone()]);
        // Before the first overlay frame the main picture passes untouched; the last one repeats.
        assert_eq!(reds(&out), vec![0, 0, 50, 50, 90, 90]);
        assert_eq!(out.iter().map(|(_, f)| f.pts.unwrap()).collect::<Vec<_>>(), vec![0, 1, 2, 3, 4, 5]);
        let (_, out) = run_n("overlay", "format=rgb:eof_action=pass", &[main.clone(), ov.clone()]);
        assert_eq!(reds(&out), vec![0, 0, 50, 50, 90, 0]);
        let (_, out) = run_n("overlay", "format=rgb:eof_action=endall", &[main.clone(), ov.clone()]);
        assert_eq!(reds(&out), vec![0, 0, 50, 50, 90]);
        let (_, out) = run_n("overlay", "format=rgb:shortest=1", &[main.clone(), ov.clone()]);
        assert_eq!(reds(&out), vec![0, 0, 50, 50, 90]);
        // The secondary input outlives the main one: the last main frame goes on with every
        // later overlay frame (timestamps rounded into the main time base); not with shortest.
        let tb = |mut f: VideoFrame, pts: i64, den: i64| {
            f.pts = Some(pts);
            f.time_base = Rational::new(1, den);
            f
        };
        let short: Vec<VideoFrame> =
            (0..2).map(|i| tb(flat(PixelFormat::Rgb24, 2, 2, [0, 0, 0, 255]), i, 10)).collect();
        let long: Vec<VideoFrame> =
            (0..10).map(|i| tb(flat(PixelFormat::Rgba, 2, 2, [10 * i as u8 + 5, 0, 0, 255]), i, 25)).collect();
        let (_, out) = run_n("overlay", "format=rgb", &[short.clone(), long.clone()]);
        assert_eq!(reds(&out), vec![5, 25, 35, 45, 55, 65, 75, 85, 95]);
        assert_eq!(out.iter().map(|(_, f)| f.pts.unwrap()).collect::<Vec<_>>(), vec![0, 1, 1, 2, 2, 2, 3, 3, 4]);
        for args in ["format=rgb:shortest=1", "format=rgb:eof_action=endall", "format=rgb:eof_action=pass"] {
            let (_, out) = run_n("overlay", args, &[short.clone(), long.clone()]);
            assert_eq!(reds(&out), vec![5, 25], "{args}");
        }
        // blend runs on the common time base of its inputs.
        assert_eq!(common_time_base(Rational::new(1, 10), Rational::new(1, 25)), Rational::new(1, 50));
        assert_eq!(common_time_base(Rational::new(1, 12800), Rational::new(1, 25)), Rational::new(1, 12800));
        assert_eq!(common_time_base(Rational::new(1001, 30000), Rational::new(1, 25)), Rational::new(1, 30000));
        // x can follow n.
        let wide: Vec<VideoFrame> = (0..3)
            .map(|i| {
                let mut f = flat(PixelFormat::Rgb24, 4, 1, [0, 0, 0, 255]);
                f.pts = Some(i);
                f
            })
            .collect();
        let dot: Vec<VideoFrame> = (0..3)
            .map(|i| {
                let mut f = flat(PixelFormat::Rgba, 1, 1, [255, 255, 255, 255]);
                f.pts = Some(i);
                f
            })
            .collect();
        let (_, out) = run_n("overlay", "x=n:format=rgb", &[wide, dot]);
        for (i, (_, f)) in out.iter().enumerate() {
            let lit: Vec<usize> = (0..4).filter(|x| f.planes[0].data[x * 3] == 255).collect();
            // n counts from 1 with eval=frame (as ffmpeg does).
            assert_eq!(lit, vec![i + 1]);
        }
    }

    #[test]
    fn stacks() {
        let a = gray(&[&[1, 2], &[3, 4]], 0);
        let b = gray(&[&[5, 6], &[7, 8]], 0);
        let (li, out) = run_n("hstack", "", &[vec![a.clone()], vec![b.clone()]]);
        assert_eq!((li[0].width, li[0].height), (4, 2));
        assert_eq!(out[0].1.planes[0].data, vec![1, 2, 5, 6, 3, 4, 7, 8]);
        let (li, out) = run_n("vstack", "inputs=2", &[vec![a.clone()], vec![b.clone()]]);
        assert_eq!((li[0].width, li[0].height), (2, 4));
        assert_eq!(out[0].1.planes[0].data, vec![1, 2, 3, 4, 5, 6, 7, 8]);
        let (li, out) = run_n("hstack", "inputs=3", &[vec![a.clone()], vec![b.clone()], vec![a.clone()]]);
        assert_eq!(li[0].width, 6);
        assert_eq!(out[0].1.planes[0].data[..6], [1, 2, 5, 6, 1, 2]);
        let (li, out) = run_n(
            "xstack",
            "inputs=4:layout=0_0|w0_0|0_h0|w0_h0",
            &[vec![a.clone()], vec![b.clone()], vec![b.clone()], vec![a.clone()]],
        );
        assert_eq!((li[0].width, li[0].height), (4, 4));
        assert_eq!(out[0].1.planes[0].data, vec![1, 2, 5, 6, 3, 4, 7, 8, 5, 6, 1, 2, 7, 8, 3, 4]);
        let (_, grid) =
            run_n("xstack", "grid=2x2", &[vec![a.clone()], vec![b.clone()], vec![b.clone()], vec![a.clone()]]);
        assert_eq!(grid[0].1.planes[0].data, out[0].1.planes[0].data);
        // Gaps are filled.
        let (li, out) = run_n("xstack", "layout=0_0|w0+2_0:fill=white", &[vec![a.clone()], vec![b.clone()]]);
        assert_eq!(li[0].width, 6);
        assert_eq!(out[0].1.planes[0].data[..6], [1, 2, 255, 255, 5, 6]);
        // Mismatched sizes are rejected.
        let tall = gray(&[&[1, 2], &[3, 4], &[5, 6]], 0);
        let mut f = reg().make_filter("hstack", "").unwrap();
        assert!(f.configure(&[link_of(&a), link_of(&tall)]).is_err());
    }

    #[test]
    fn stack_lengths() {
        let long: Vec<VideoFrame> = (0..4).map(|i| g(10 + i as u8, i)).collect();
        let short: Vec<VideoFrame> = (0..2).map(|i| g(50 + i as u8, i)).collect();
        // Without `shortest` the ended input repeats its last frame.
        let (_, out) = run_n("hstack", "", &[long.clone(), short.clone()]);
        assert_eq!(out.len(), 4);
        assert_eq!(out.iter().map(|(_, f)| f.planes[0].data[2]).collect::<Vec<_>>(), vec![50, 51, 51, 51]);
        assert_eq!(out.iter().map(|(_, f)| f.pts.unwrap()).collect::<Vec<_>>(), vec![0, 1, 2, 3]);
        let (_, out) = run_n("hstack", "shortest=1", &[long, short]);
        assert_eq!(out.len(), 2);
    }

    #[test]
    fn blend_modes() {
        let top = gray(&[&[100, 200], &[0, 255]], 0);
        let bottom = gray(&[&[50, 100], &[30, 10]], 0);
        let run =
            |args: &str| run_n("blend", args, &[vec![top.clone()], vec![bottom.clone()]]).1[0].1.planes[0].data.clone();
        assert_eq!(run(""), vec![100, 200, 0, 255]);
        assert_eq!(run("all_mode=normal:all_opacity=0.5"), vec![75, 150, 15, 132]);
        assert_eq!(run("all_mode=addition"), vec![150, 255, 30, 255]);
        assert_eq!(run("all_mode=average"), vec![75, 150, 15, 132]);
        assert_eq!(run("all_mode=multiply"), vec![19, 78, 0, 10]);
        assert_eq!(run("all_mode=screen"), vec![131, 222, 30, 255]);
        assert_eq!(run("all_mode=difference"), vec![50, 100, 30, 245]);
        assert_eq!(run("all_mode=darken"), vec![50, 100, 0, 10]);
        assert_eq!(run("all_mode=lighten"), vec![100, 200, 30, 255]);
        assert_eq!(run("all_mode=subtract"), vec![50, 100, 0, 245]);
        assert_eq!(run("all_mode=overlay"), vec![38, 189, 0, 255]);
        assert_eq!(run("all_mode=xor"), vec![100 ^ 50, 200 ^ 100, 30, 255 ^ 10]);
        assert_eq!(run("all_mode=addition:all_opacity=0.5"), vec![125, 227, 15, 255]);
        for m in BLEND_MODES {
            let v = run(&format!("all_mode={m}"));
            assert_eq!(v.len(), 4, "{m}");
        }
        assert!(reg().make_filter("blend", "all_mode=bogus").is_err());
        assert!(reg().make_filter("blend", "all_expr=A+").is_err());
        // Expressions: stored like a C cast (truncated, wrapping), N counts from 1, X/Y/W/H
        // are those of the plane.
        let mut t = VideoFrame::new(PixelFormat::Yuv420p, 8, 4);
        t.planes[0].data.fill(200);
        t.planes[2].data.fill(77);
        let mut b = t.clone();
        b.planes[0].data.fill(100);
        let (_, out) = run_n("blend", "c0_expr=A+B+N+X/2:c1_expr=W+SW*100", &[vec![t.clone()], vec![b]]);
        let f = &out[0].1;
        // 200 + 100 + 1 + 3/2 = 302.5 -> 302 -> 46 as a byte.
        assert_eq!(f.planes[0].data[3], 46);
        assert_eq!(f.planes[1].data[0], 4 + 50);
        assert_eq!(f.planes[2].data, t.planes[2].data);
        assert!(reg().make_filter("blend", "all_mode=difference128").is_ok());
        // tblend: frame n over frame n-1, the first frame is dropped.
        let frames: Vec<VideoFrame> = (0..3u8)
            .map(|i| {
                let mut f = VideoFrame::new(PixelFormat::Gray8, 4, 4);
                f.planes[0].data.fill(10 + 20 * i);
                f.pts = Some(i as i64);
                f
            })
            .collect();
        let (_, out) = run_n("tblend", "all_mode=subtract", &[frames]);
        assert_eq!(out.len(), 2);
        // subtract is max(top - bottom, 0) with the current frame on top.
        assert_eq!((out[0].1.pts, out[0].1.planes[0].data[0]), (Some(1), 20));
        assert!(reg().make_filter("tblend", "all_mode=bogus").is_err());
        // Per-plane modes.
        let t = flat(PixelFormat::Yuv444p, 2, 2, [255, 255, 255, 255]);
        let b = flat(PixelFormat::Yuv444p, 2, 2, [0, 0, 0, 255]);
        let (_, out) = run_n("blend", "c0_mode=darken:c1_mode=normal", &[vec![t], vec![b]]);
        assert_eq!(out[0].1.planes[0].data[0], 16);
        assert_eq!(out[0].1.planes[1].data[0], 128);
    }

    #[test]
    fn concat_video_rewrites_timestamps() {
        let seg = |base: u8| -> Vec<VideoFrame> { (0..3).map(|i| g(base + i as u8, i)).collect() };
        let (links, out) = run_n("concat", "n=3", &[seg(0), seg(10), seg(20)]);
        assert_eq!(links[0].time_base, Rational::MICROS);
        assert_eq!(vals(&out), vec![0, 1, 2, 10, 11, 12, 20, 21, 22]);
        let pts: Vec<i64> = out.iter().map(|(_, f)| f.pts.unwrap()).collect();
        assert_eq!(pts, (0..9).map(|i| i * 40_000).collect::<Vec<_>>());
        assert!(out.iter().all(|(_, f)| f.time_base == Rational::MICROS));
        // Segments of different size are refused.
        let mut f = reg().make_filter("concat", "").unwrap();
        let big = gray(&[&[1, 2, 3]], 0);
        assert!(f.configure(&[link_of(&seg(0)[0]), link_of(&big)]).is_err());
    }

    #[test]
    fn concat_video_and_audio() {
        let mut f = reg().make_filter("concat", "n=2:v=1:a=1").unwrap();
        assert_eq!(f.inputs(), vec![MediaType::Video, MediaType::Audio, MediaType::Video, MediaType::Audio]);
        assert_eq!(f.outputs(), vec![MediaType::Video, MediaType::Audio]);
        let v = link_of(&g(0, 0));
        let a = LinkInfo::audio(1000, 2);
        let outs = f.configure(&[v.clone(), a.clone(), v, a]).unwrap();
        assert_eq!(outs[1].time_base, Rational::new(1, 1000));
        let audio = |val: f32, pts: i64| Frame::Audio(audio_frame_f32(vec![vec![val; 40], vec![val; 40]], 1000, pts));
        let mut out = Vec::new();
        // Segment 1 frames arrive before segment 0 has finished: they must wait.
        f.push(2, Frame::Video(g(9, 0)), &mut out).unwrap();
        f.push(3, audio(0.9, 0), &mut out).unwrap();
        assert!(out.is_empty());
        f.push(0, Frame::Video(g(1, 0)), &mut out).unwrap();
        f.push(1, audio(0.1, 0), &mut out).unwrap();
        f.push(0, Frame::Video(g(2, 1)), &mut out).unwrap();
        f.push(1, audio(0.2, 40), &mut out).unwrap();
        f.push(1, audio(0.3, 80), &mut out).unwrap();
        assert_eq!(out.len(), 5);
        f.input_eof(0, &mut out).unwrap();
        assert_eq!(out.len(), 5);
        f.input_eof(1, &mut out).unwrap();
        // Segment 0 lasted 120 ms (the audio is longer than the 80 ms of video).
        assert_eq!(out.len(), 7);
        let (pad, fr) = &out[5];
        assert_eq!((*pad, fr.pts(), fr.time_base()), (0, Some(120_000), Rational::MICROS));
        let (pad, fr) = &out[6];
        assert_eq!((*pad, fr.pts(), fr.time_base()), (1, Some(120), Rational::new(1, 1000)));
        f.push(3, audio(0.8, 40), &mut out).unwrap();
        assert_eq!(out[7].1.pts(), Some(160));
        assert!(!f.is_done());
        f.input_eof(2, &mut out).unwrap();
        f.input_eof(3, &mut out).unwrap();
        assert!(f.is_done());
        // Audio samples pass through untouched.
        match &out[1].1 {
            Frame::Audio(a) => assert_eq!(a.data, fffmpeg_core::AudioData::F32(vec![vec![0.1; 40], vec![0.1; 40]])),
            _ => panic!("expected audio"),
        }
    }

    #[test]
    fn interleave_orders_by_time() {
        let a: Vec<VideoFrame> = [0, 2, 4].iter().map(|&p| g(p as u8, p)).collect();
        let b: Vec<VideoFrame> = [1, 3, 5, 6].iter().map(|&p| g(p as u8, p)).collect();
        let (_, out) = run_n("interleave", "", &[a, b]);
        assert_eq!(vals(&out), vec![0, 1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn tile_layouts() {
        let frames: Vec<VideoFrame> = (1..=5).map(|i| g(i as u8, i)).collect();
        let (li, out) = run1("tile", "2x2", &frames);
        assert_eq!((li.width, li.height), (4, 4));
        assert_eq!(li.frame_rate, Rational::new(25, 4));
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].planes[0].data, vec![1, 1, 2, 2, 1, 1, 2, 2, 3, 3, 4, 4, 3, 3, 4, 4]);
        assert_eq!(out[0].pts, Some(1));
        // The last, incomplete tile is padded with the background colour.
        assert_eq!(out[1].planes[0].data, vec![5, 5, 0, 0, 5, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        let (li, out) = run1("tile", "layout=2x1:margin=1:padding=2:color=white", &frames[..2]);
        assert_eq!((li.width, li.height), (8, 4));
        assert_eq!(out[0].planes[0].data[8..16], [255, 1, 1, 255, 255, 2, 2, 255]);
        assert_eq!(out[0].planes[0].data[..8], [255; 8]);
        let (_, out) = run1("tile", "3x1:nb_frames=2", &frames[..4]);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].planes[0].data[..6], [1, 1, 2, 2, 0, 0]);
    }

    #[test]
    fn alpha_round_trip() {
        let mut rgba = pattern(PixelFormat::Rgba, 4, 4, 3);
        rgba.pts = Some(0);
        let (li, a) = run1("alphaextract", "", &[rgba.clone()]);
        assert_eq!(li.pix_fmt, PixelFormat::Gray8);
        let want: Vec<u8> = rgba.planes[0].data.chunks_exact(4).map(|p| p[3]).collect();
        assert_eq!(a[0].planes[0].data, want);
        // Wipe the alpha, then merge it back.
        let mut opaque = rgba.clone();
        opaque.planes[0].data.chunks_exact_mut(4).for_each(|p| p[3] = 255);
        let (li, out) = run_n("alphamerge", "", &[vec![opaque], vec![a[0].clone()]]);
        assert_eq!(li[0].pix_fmt, PixelFormat::Rgba);
        assert_eq!(out[0].1.planes[0].data, rgba.planes[0].data);
        // Planar: yuv420p main gets an alpha plane.
        let yuv = pattern(PixelFormat::Yuv420p, 4, 4, 0);
        let mask = gray(&[&[1, 2, 3, 4], &[5, 6, 7, 8], &[9, 10, 11, 12], &[13, 14, 15, 16]], 0);
        let (li, out) = run_n("alphamerge", "", &[vec![yuv.clone()], vec![mask.clone()]]);
        assert_eq!(li[0].pix_fmt, PixelFormat::Yuva420p);
        assert_eq!(out[0].1.planes[3].data, mask.planes[0].data);
        assert_eq!(out[0].1.planes[0].data, yuv.planes[0].data);
        let (_, back) = run1("alphaextract", "", &[out[0].1.clone()]);
        assert_eq!(back[0].planes[0].data, mask.planes[0].data);
    }

    #[test]
    fn extractplanes_outputs() {
        let yuv = pattern(PixelFormat::Yuv420p, 8, 4, 1);
        let (links, out) = run_n("extractplanes", "y+u+v", &[vec![yuv.clone()]]);
        assert_eq!(links.len(), 3);
        assert_eq!((links[1].width, links[1].height, links[1].pix_fmt), (4, 2, PixelFormat::Gray8));
        for (pad, f) in &out {
            assert_eq!(f.planes[0].data, yuv.planes[*pad].data);
        }
        let gbr = pattern(PixelFormat::Gbrp, 4, 4, 2);
        let (_, out) = run_n("extractplanes", "planes=r", &[vec![gbr.clone()]]);
        assert_eq!(out[0].1.planes[0].data, gbr.planes[2].data);
        assert!(reg().make_filter("extractplanes", "y+r").is_err());
        let f = reg().make_filter("extractplanes", "a").unwrap();
        assert!(f.accepted_pix_fmts(0).unwrap().contains(&PixelFormat::Yuva420p));
        assert!(!f.accepted_pix_fmts(0).unwrap().contains(&PixelFormat::Yuv420p));
    }
    /// The tiled fast path and the generic blit agree, also above the parallel threshold.
    #[test]
    fn tiled_stack_equals_blit() {
        for fmt in [PixelFormat::Yuv420p, PixelFormat::Yuv444p, PixelFormat::Rgb24] {
            for name in ["hstack", "vstack"] {
                let a = pattern(fmt, 640, 360, 1);
                let b = pattern(fmt, 640, 360, 2);
                let (li, out) = run_n(name, "", &[vec![a.clone()], vec![b.clone()]]);
                let (w, h) = if name == "hstack" { (1280, 360) } else { (640, 720) };
                assert_eq!((li[0].width, li[0].height), (w, h));
                let mut want = VideoFrame::new(fmt, w, h);
                util::blit(&mut want, &a, 0, 0);
                util::blit(&mut want, &b, w - 640, h - 360);
                assert!(out[0].1.to_packed_bytes() == want.to_packed_bytes(), "{name} {fmt}");
            }
        }
    }
}
