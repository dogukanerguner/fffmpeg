//! Audio visualisation: audio in, RGBA video out.
//!
//! * streaming scopes ([`Scope`]): `showwaves`, `showspectrum`, `showvolume`,
//!   `showfreqs`, `avectorscope` — one video frame per block of `rate / fps` samples,
//! * single pictures rendered at end of stream ([`Picture`]): `showwavespic`,
//!   `showspectrumpic`.
//!
//! Video frames count in the `1/fps` time base and are anchored at the first audio pts.
use crate::fft::{Fft, Window};
use crate::util::{audio_inputs, desc, into_f32, parse_num, planes, pts_secs, Fifo, O};
use fffmpeg_core::expr::Expr;
use fffmpeg_core::{
    Error, Filter, FilterOutput, Frame, LinkInfo, MediaType, Options, PixelFormat, Rational, Registry, Result,
    VideoFrame,
};
use std::f64::consts::PI;

pub fn register(reg: &mut Registry) {
    reg.add_filter(desc(
        "showwaves",
        "Convert input audio to a video output.",
        "A->V",
        &["size", "mode", "n", "rate", "split_channels", "colors", "scale", "draw"],
        make_showwaves,
    ));
    reg.add_filter(desc(
        "showwavespic",
        "Convert input audio to a video output single picture.",
        "A->V",
        &["size", "split_channels", "colors", "scale", "draw", "filter"],
        make_showwavespic,
    ));
    reg.add_filter(desc(
        "showspectrum",
        "Convert input audio to a spectrum video output.",
        "A->V",
        &[
            "size",
            "slide",
            "mode",
            "color",
            "scale",
            "fscale",
            "saturation",
            "win_func",
            "orientation",
            "overlap",
            "gain",
        ],
        make_showspectrum,
    ));
    reg.add_filter(desc(
        "showspectrumpic",
        "Convert input audio to a spectrum video output single picture.",
        "A->V",
        &["size", "mode", "color", "scale", "fscale", "saturation", "win_func", "orientation", "gain"],
        make_showspectrumpic,
    ));
    reg.add_filter(desc(
        "showvolume",
        "Convert input audio volume to video output.",
        "A->V",
        &["rate", "b", "w", "h", "f", "c", "t", "v", "dm", "dmc", "o", "s", "p", "m", "ds"],
        make_showvolume,
    ));
    reg.add_filter(desc(
        "showfreqs",
        "Convert input audio to a frequencies video output.",
        "A->V",
        &["size", "rate", "mode", "ascale", "fscale", "win_size", "win_func", "overlap", "averaging", "colors"],
        make_showfreqs,
    ));
    reg.add_filter(desc(
        "avectorscope",
        "Convert input audio to vectorscope video output.",
        "A->V",
        &["mode", "rate", "size", "rc", "gc", "bc", "ac", "rf", "gf", "bf", "af", "zoom", "draw", "scale"],
        make_avectorscope,
    ));
}

// ---------------------------------------------------------------------------------------
// option helpers
// ---------------------------------------------------------------------------------------

/// Parse a video size: `WxH` or one of ffmpeg's size abbreviations.
pub fn parse_size(s: &str) -> Result<(usize, usize)> {
    let t = s.trim().to_ascii_lowercase();
    let named = match t.as_str() {
        "sqcif" => Some((128, 96)),
        "qcif" => Some((176, 144)),
        "cif" => Some((352, 288)),
        "4cif" => Some((704, 576)),
        "qqvga" => Some((160, 120)),
        "qvga" => Some((320, 240)),
        "vga" => Some((640, 480)),
        "svga" => Some((800, 600)),
        "xga" => Some((1024, 768)),
        "sxga" => Some((1280, 1024)),
        "uxga" => Some((1600, 1200)),
        "wvga" => Some((852, 480)),
        "wxga" => Some((1366, 768)),
        "hd480" => Some((852, 480)),
        "hd720" => Some((1280, 720)),
        "hd1080" => Some((1920, 1080)),
        "qhd" => Some((960, 540)),
        "nhd" => Some((640, 360)),
        "hqvga" => Some((240, 160)),
        "wqvga" => Some((400, 240)),
        "2k" => Some((2048, 1080)),
        "4k" => Some((4096, 2160)),
        "uhd2160" => Some((3840, 2160)),
        "ntsc" => Some((720, 480)),
        "pal" => Some((720, 576)),
        "qntsc" => Some((352, 240)),
        "qpal" => Some((352, 288)),
        _ => None,
    };
    let (w, h) = match named {
        Some(v) => v,
        None => {
            let (a, b) = t.split_once('x').ok_or_else(|| Error::arg(format!("invalid video size '{s}'")))?;
            let w: usize = a.trim().parse().map_err(|_| Error::arg(format!("invalid video size '{s}'")))?;
            let h: usize = b.trim().parse().map_err(|_| Error::arg(format!("invalid video size '{s}'")))?;
            (w, h)
        }
    };
    if w == 0 || h == 0 || w > 16384 || h > 16384 {
        return Err(Error::arg(format!("video size '{s}' is out of range")));
    }
    Ok((w, h))
}

/// Parse a colour: a name, `0xRRGGBB[AA]` or `#RRGGBB[AA]`, optionally `@alpha`.
pub fn parse_color(s: &str) -> Result<[u8; 4]> {
    let t = s.trim();
    let (base, alpha) = match t.split_once('@') {
        Some((b, a)) => (b.trim(), Some(a.trim())),
        None => (t, None),
    };
    let lower = base.to_ascii_lowercase();
    let hex = lower.strip_prefix("0x").or_else(|| lower.strip_prefix('#'));
    let mut c = if let Some(h) = hex {
        if (h.len() != 6 && h.len() != 8) || !h.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(Error::arg(format!("invalid colour '{s}'")));
        }
        let v = u32::from_str_radix(h, 16).map_err(|_| Error::arg(format!("invalid colour '{s}'")))?;
        if h.len() == 6 {
            [(v >> 16) as u8, (v >> 8) as u8, v as u8, 255]
        } else {
            [(v >> 24) as u8, (v >> 16) as u8, (v >> 8) as u8, v as u8]
        }
    } else {
        let rgb: u32 = match lower.as_str() {
            "black" => 0x000000,
            "white" => 0xFFFFFF,
            "red" => 0xFF0000,
            "green" => 0x008000,
            "lime" => 0x00FF00,
            "blue" => 0x0000FF,
            "yellow" => 0xFFFF00,
            "orange" => 0xFFA500,
            "pink" => 0xFFC0CB,
            "magenta" | "fuchsia" => 0xFF00FF,
            "cyan" | "aqua" => 0x00FFFF,
            "brown" => 0xA52A2A,
            "gray" | "grey" => 0x808080,
            "silver" => 0xC0C0C0,
            "purple" => 0x800080,
            "violet" => 0xEE82EE,
            "navy" => 0x000080,
            "teal" => 0x008080,
            "olive" => 0x808000,
            "maroon" => 0x800000,
            "gold" => 0xFFD700,
            "indigo" => 0x4B0082,
            "turquoise" => 0x40E0D0,
            "salmon" => 0xFA8072,
            "khaki" => 0xF0E68C,
            "coral" => 0xFF7F50,
            "crimson" => 0xDC143C,
            "skyblue" => 0x87CEEB,
            "darkgreen" => 0x006400,
            "darkblue" => 0x00008B,
            "darkred" => 0x8B0000,
            "lightgray" | "lightgrey" => 0xD3D3D3,
            "darkgray" | "darkgrey" => 0xA9A9A9,
            _ => return Err(Error::arg(format!("unknown colour '{s}'"))),
        };
        [(rgb >> 16) as u8, (rgb >> 8) as u8, rgb as u8, 255]
    };
    if let Some(a) = alpha {
        let v = if let Some(h) = a.strip_prefix("0x") {
            u8::from_str_radix(h, 16).map_err(|_| Error::arg(format!("invalid alpha in '{s}'")))? as f64
        } else {
            a.parse::<f64>().map_err(|_| Error::arg(format!("invalid alpha in '{s}'")))? * 255.0
        };
        c[3] = v.round().clamp(0.0, 255.0) as u8;
    }
    Ok(c)
}

fn parse_colors(s: &str) -> Result<Vec<[u8; 4]>> {
    let v: Result<Vec<[u8; 4]>> = s.split('|').filter(|p| !p.trim().is_empty()).map(parse_color).collect();
    let v = v?;
    if v.is_empty() {
        return Err(Error::arg("empty colour list"));
    }
    Ok(v)
}

const DEFAULT_COLORS: &str = "red|green|blue|yellow|orange|lime|pink|magenta|brown";

fn fps_opt(o: &O, names: &[&str], default: i64) -> Result<Rational> {
    match o.raw(names) {
        None => Ok(Rational::new(default, 1)),
        Some(v) => {
            let named = match v.trim().to_ascii_lowercase().as_str() {
                "ntsc" => Some(Rational::new(30000, 1001)),
                "pal" => Some(Rational::new(25, 1)),
                "film" => Some(Rational::new(24, 1)),
                "ntsc-film" | "ntsc_film" => Some(Rational::new(24000, 1001)),
                _ => None,
            };
            let r = named
                .or_else(|| Rational::parse(v.trim()))
                .ok_or_else(|| Error::arg(format!("invalid frame rate '{v}'")))?;
            if r.num <= 0 || r.den <= 0 || r.as_f64() > 1000.0 {
                return Err(Error::arg(format!("invalid frame rate '{v}'")));
            }
            Ok(r.reduced())
        }
    }
}

/// Amplitude scales shared by the waveform displays.
#[derive(Clone, Copy, PartialEq)]
enum AmpScale {
    Lin,
    Log,
    Sqrt,
    Cbrt,
}

impl AmpScale {
    fn parse(o: &O, names: &[&str]) -> Result<AmpScale> {
        Ok(match o.choice(names, &["lin", "log", "sqrt", "cbrt"], 0)? {
            0 => AmpScale::Lin,
            1 => AmpScale::Log,
            2 => AmpScale::Sqrt,
            _ => AmpScale::Cbrt,
        })
    }
    /// Map a sample in `[-1, 1]` to a display deflection in `[-1, 1]` (sign preserved).
    #[inline]
    fn apply(self, v: f32) -> f32 {
        let a = v.abs().min(1.0);
        let m = match self {
            AmpScale::Lin => a,
            AmpScale::Log => (1.0 + a * 32767.0).log10() / 32768f32.log10(),
            AmpScale::Sqrt => a.sqrt(),
            AmpScale::Cbrt => a.cbrt(),
        };
        m.copysign(v)
    }
}

// ---------------------------------------------------------------------------------------
// canvas helpers (RGBA, tight stride)
// ---------------------------------------------------------------------------------------

fn new_canvas(w: usize, h: usize) -> VideoFrame {
    let mut f = VideoFrame::new(PixelFormat::Rgba, w, h);
    clear(&mut f);
    f
}

/// Opaque black.
fn clear(f: &mut VideoFrame) {
    for px in f.planes[0].data.chunks_exact_mut(4) {
        px.copy_from_slice(&[0, 0, 0, 255]);
    }
}

#[inline]
fn px_mut(f: &mut VideoFrame, x: usize, y: usize) -> &mut [u8] {
    let s = f.planes[0].stride;
    &mut f.planes[0].data[y * s + x * 4..y * s + x * 4 + 4]
}

/// Saturating add of an RGB triple.
#[inline]
fn add_px(f: &mut VideoFrame, x: usize, y: usize, c: [u8; 3]) {
    let p = px_mut(f, x, y);
    p[0] = p[0].saturating_add(c[0]);
    p[1] = p[1].saturating_add(c[1]);
    p[2] = p[2].saturating_add(c[2]);
}

#[inline]
fn set_px(f: &mut VideoFrame, x: usize, y: usize, c: [u8; 4]) {
    px_mut(f, x, y).copy_from_slice(&c);
}

/// Additive vertical line, `y0..=y1` in any order.
#[inline]
fn add_vline(f: &mut VideoFrame, x: usize, y0: usize, y1: usize, c: [u8; 3]) {
    let (a, b) = if y0 <= y1 { (y0, y1) } else { (y1, y0) };
    for y in a..=b {
        add_px(f, x, y, c);
    }
}

fn hsv(h: f64, s: f64, v: f64) -> [u8; 3] {
    let h = h.rem_euclid(360.0) / 60.0;
    let i = h.floor();
    let f = h - i;
    let (p, q, t) = (v * (1.0 - s), v * (1.0 - s * f), v * (1.0 - s * (1.0 - f)));
    let (r, g, b) = match i as i32 {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    };
    [(r * 255.0).round() as u8, (g * 255.0).round() as u8, (b * 255.0).round() as u8]
}

// ---------------------------------------------------------------------------------------
// streaming scopes
// ---------------------------------------------------------------------------------------

struct Geometry {
    w: usize,
    h: usize,
    fps: Rational,
}

/// A visualiser that turns blocks of audio into pictures on a persistent canvas.
trait Scope: Send + 'static {
    /// The only number of channels it works with, if there is one (see [`Filter::fixed_audio_input`]).
    fn channels(&self) -> Option<u16> {
        None
    }
    /// Called once; returns the picture size and frame rate.
    fn setup(&mut self, rate: u32, channels: usize) -> Result<Geometry>;
    /// Number (in frames) of the first picture relative to the first audio pts.
    fn first_pts(&self) -> i64 {
        0
    }
    /// Draw one block (`rate / fps` samples; the last block of a stream may be shorter).
    /// Return `true` to emit the canvas as a video frame.
    fn draw(&mut self, block: &[Vec<f32>], canvas: &mut VideoFrame) -> bool;
    /// End of stream: return `true` to emit one more frame.
    fn finish(&mut self, _canvas: &mut VideoFrame) -> bool {
        false
    }
    fn command(&mut self, _name: &str, _arg: &str) -> Result<()> {
        Err(Error::unsupported("filter does not accept commands"))
    }
}

struct Vis<S: Scope> {
    scope: S,
    rate: u32,
    fps: Rational,
    fifo: Fifo,
    canvas: VideoFrame,
    /// Index of the next block / video frame.
    index: i64,
    /// Samples consumed so far.
    consumed: i64,
    /// pts of the first frame in `1/fps` units.
    start: Option<i64>,
    done: bool,
}

fn vis<S: Scope>(scope: S) -> Result<Box<dyn Filter>> {
    Ok(Box::new(Vis {
        scope,
        rate: 0,
        fps: Rational::new(25, 1),
        fifo: Fifo::new(0),
        canvas: VideoFrame::new(PixelFormat::Rgba, 1, 1),
        index: 0,
        consumed: 0,
        start: None,
        done: false,
    }))
}

impl<S: Scope> Vis<S> {
    /// Sample position where block `k` starts.
    fn block_start(&self, k: i64) -> i64 {
        ((k as i128 * self.rate as i128 * self.fps.den as i128) / self.fps.num as i128) as i64
    }
    fn emit(&mut self, out: &mut FilterOutput) {
        let mut v = self.canvas.clone();
        v.pts = Some(self.start.unwrap_or(0) + self.index);
        v.duration = 1;
        v.time_base = self.fps.inv();
        out.push((0, Frame::Video(v)));
    }
}

impl<S: Scope> Filter for Vis<S> {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video]
    }
    fn fixed_audio_input(&self) -> (Option<u32>, Option<u16>) {
        (None, self.scope.channels())
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let i = audio_inputs(inputs, 1, "audio visualisation")?;
        let g = self.scope.setup(i.sample_rate, i.channels as usize)?;
        if g.fps.num <= 0 || g.fps.den <= 0 || g.w == 0 || g.h == 0 {
            return Err(Error::arg("invalid video size / rate"));
        }
        self.rate = i.sample_rate;
        self.fps = g.fps.reduced();
        self.fifo = Fifo::new(i.channels as usize);
        self.canvas = new_canvas(g.w, g.h);
        Ok(vec![LinkInfo::video(g.w, g.h, PixelFormat::Rgba, self.fps, self.fps.inv())])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let a = into_f32(frame)?;
        if self.start.is_none() {
            let t = pts_secs(&a).unwrap_or(0.0);
            self.start = Some((t * self.fps.as_f64()).round() as i64 + self.scope.first_pts());
        }
        let p = planes(&a);
        if p.len() != self.fifo.channels() {
            return Err(Error::invalid("channel count changed"));
        }
        self.fifo.push(p);
        loop {
            let need = (self.block_start(self.index + 1) - self.consumed).max(1) as usize;
            if self.fifo.len() < need {
                break;
            }
            let block = self.fifo.pop(need);
            self.consumed += need as i64;
            if self.scope.draw(&block, &mut self.canvas) {
                self.emit(out);
            }
            self.index += 1;
        }
        Ok(())
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        if self.done {
            return Ok(());
        }
        self.done = true;
        if !self.fifo.is_empty() {
            let n = self.fifo.len();
            let block = self.fifo.pop(n);
            self.consumed += n as i64;
            if self.scope.draw(&block, &mut self.canvas) {
                self.emit(out);
            }
            self.index += 1;
        }
        if self.scope.finish(&mut self.canvas) {
            self.emit(out);
        }
        Ok(())
    }
    fn command(&mut self, name: &str, arg: &str) -> Result<()> {
        self.scope.command(name, arg)
    }
}

// ---------------------------------------------------------------------------------------
// pictures rendered at EOF
// ---------------------------------------------------------------------------------------

trait Picture: Send + 'static {
    fn size(&self) -> (usize, usize);
    fn render(&mut self, audio: &[Vec<f32>], rate: u32) -> VideoFrame;
}

struct Pic<P: Picture> {
    pic: P,
    rate: u32,
    audio: Vec<Vec<f32>>,
    done: bool,
}

fn pic<P: Picture>(p: P) -> Result<Box<dyn Filter>> {
    Ok(Box::new(Pic { pic: p, rate: 0, audio: Vec::new(), done: false }))
}

impl<P: Picture> Filter for Pic<P> {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video]
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let i = audio_inputs(inputs, 1, "audio visualisation")?;
        self.rate = i.sample_rate;
        self.audio = vec![Vec::new(); i.channels as usize];
        let (w, h) = self.pic.size();
        Ok(vec![LinkInfo::video(w, h, PixelFormat::Rgba, Rational::new(1, 1), Rational::new(1, 1))])
    }
    fn push(&mut self, _pad: usize, frame: Frame, _out: &mut FilterOutput) -> Result<()> {
        let a = into_f32(frame)?;
        let p = planes(&a);
        if p.len() != self.audio.len() {
            return Err(Error::invalid("channel count changed"));
        }
        for (d, s) in self.audio.iter_mut().zip(p) {
            d.extend_from_slice(s);
        }
        Ok(())
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        if self.done {
            return Ok(());
        }
        self.done = true;
        let mut v = self.pic.render(&self.audio, self.rate);
        v.pts = Some(0);
        v.duration = 1;
        v.time_base = Rational::new(1, 1);
        self.audio = Vec::new();
        out.push((0, Frame::Video(v)));
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// showwaves / showwavespic
// ---------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum WaveMode {
    Point,
    Line,
    P2p,
    Cline,
}

struct ShowWaves {
    w: usize,
    h: usize,
    mode: WaveMode,
    n: Option<Rational>,
    fps: Rational,
    split: bool,
    colors: Vec<[u8; 4]>,
    scale: AmpScale,
    draw_full: bool,
    /// Nominal samples per video frame.
    nb: usize,
    /// Per channel: colour to add per hit.
    ink: Vec<[u8; 3]>,
    /// Previous y per channel (p2p).
    prev: Vec<Option<usize>>,
}

fn make_showwaves(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let (w, h) = parse_size(&o.string(&["size", "s"], "600x240"))?;
    let mode = match o.choice(&["mode"], &["point", "line", "p2p", "cline"], 0)? {
        0 => WaveMode::Point,
        1 => WaveMode::Line,
        2 => WaveMode::P2p,
        _ => WaveMode::Cline,
    };
    let n = match o.raw(&["n"]) {
        None => None,
        Some(v) => {
            let r = Rational::parse(v.trim()).ok_or_else(|| Error::arg(format!("showwaves: invalid n '{v}'")))?;
            if r.num < 0 || r.den <= 0 {
                return Err(Error::arg("showwaves: n must not be negative"));
            }
            if r.num == 0 {
                None
            } else {
                Some(r)
            }
        }
    };
    vis(ShowWaves {
        w,
        h,
        mode,
        n,
        fps: fps_opt(&o, &["rate", "r"], 25)?,
        split: o.flag(&["split_channels"], false),
        colors: parse_colors(&o.string(&["colors"], DEFAULT_COLORS))?,
        scale: AmpScale::parse(&o, &["scale"])?,
        draw_full: o.choice(&["draw"], &["scale", "full"], 0)? == 1,
        nb: 1,
        ink: Vec::new(),
        prev: Vec::new(),
    })
}

/// Vertical band `(top, height)` of channel `c`.
fn band(h: usize, channels: usize, split: bool, c: usize) -> (usize, usize) {
    if split && channels > 0 {
        let bh = (h / channels).max(1);
        ((c * bh).min(h - 1), bh.min(h - (c * bh).min(h - 1)))
    } else {
        (0, h)
    }
}

/// Row of a deflection `v` in `[-1, 1]` inside a band (positive = up).
#[inline]
fn wave_y(top: usize, bh: usize, v: f32) -> usize {
    let mid = (bh / 2) as i64;
    let y = mid - (v as f64 * (bh / 2) as f64).round() as i64;
    top + y.clamp(0, bh as i64 - 1) as usize
}

impl Scope for ShowWaves {
    /// ffmpeg's showwaves numbers its first picture 3, whatever the rate or the
    /// size of the audio frames is (observed; the other scopes start at 0).
    fn first_pts(&self) -> i64 {
        3
    }
    fn setup(&mut self, rate: u32, channels: usize) -> Result<Geometry> {
        let fps = match self.n {
            // `n` samples per column: a frame spans n * w samples.
            Some(n) => Rational::new(rate as i64 * n.den, n.num * self.w as i64).reduced(),
            None => self.fps,
        };
        if fps.num <= 0 || fps.as_f64() > rate as f64 {
            return Err(Error::arg("showwaves: invalid combination of n / rate"));
        }
        self.nb = ((rate as f64 / fps.as_f64()).round() as usize).max(1);
        let per_col = (self.nb as f64 / self.w as f64).max(1.0);
        let k =
            if self.draw_full { 1.0 } else { 1.0 / (per_col * if self.split { 1.0 } else { channels.max(1) as f64 }) };
        self.ink = (0..channels)
            .map(|c| {
                let col = self.colors[c % self.colors.len()];
                let f = |v: u8| if v == 0 { 0 } else { ((v as f64 * k).round() as u8).max(1) };
                [f(col[0]), f(col[1]), f(col[2])]
            })
            .collect();
        self.prev = vec![None; channels];
        Ok(Geometry { w: self.w, h: self.h, fps })
    }
    fn draw(&mut self, block: &[Vec<f32>], canvas: &mut VideoFrame) -> bool {
        clear(canvas);
        let nch = block.len();
        for (c, x) in block.iter().enumerate() {
            let (top, bh) = band(self.h, nch, self.split, c);
            let mid = top + bh / 2;
            let ink = self.ink[c];
            for (i, s) in x.iter().enumerate() {
                let col = (i * self.w / self.nb).min(self.w - 1);
                let v = self.scale.apply(*s);
                let y = wave_y(top, bh, v);
                match self.mode {
                    WaveMode::Point => add_px(canvas, col, y, ink),
                    WaveMode::Line => add_vline(canvas, col, mid.min(top + bh - 1), y, ink),
                    WaveMode::P2p => {
                        add_px(canvas, col, y, ink);
                        if let Some(p) = self.prev[c] {
                            if p + 1 < y {
                                add_vline(canvas, col, p + 1, y - 1, ink);
                            } else if y + 1 < p {
                                add_vline(canvas, col, y + 1, p - 1, ink);
                            }
                        }
                        self.prev[c] = Some(y);
                    }
                    WaveMode::Cline => {
                        let y2 = wave_y(top, bh, -v);
                        add_vline(canvas, col, y, y2, ink);
                    }
                }
            }
        }
        true
    }
}

struct ShowWavesPic {
    w: usize,
    h: usize,
    split: bool,
    colors: Vec<[u8; 4]>,
    scale: AmpScale,
    draw_full: bool,
    peak: bool,
}

fn make_showwavespic(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let (w, h) = parse_size(&o.string(&["size", "s"], "600x240"))?;
    pic(ShowWavesPic {
        w,
        h,
        split: o.flag(&["split_channels"], false),
        colors: parse_colors(&o.string(&["colors"], DEFAULT_COLORS))?,
        scale: AmpScale::parse(&o, &["scale"])?,
        draw_full: o.choice(&["draw"], &["scale", "full"], 0)? == 1,
        peak: o.choice(&["filter"], &["average", "peak"], 0)? == 1,
    })
}

impl Picture for ShowWavesPic {
    fn size(&self) -> (usize, usize) {
        (self.w, self.h)
    }
    fn render(&mut self, audio: &[Vec<f32>], _rate: u32) -> VideoFrame {
        let mut canvas = new_canvas(self.w, self.h);
        let nch = audio.len();
        let total = audio.first().map_or(0, |c| c.len());
        if total == 0 {
            return canvas;
        }
        let k = if self.draw_full || self.split { 1.0 } else { 1.0 / nch.max(1) as f64 };
        for (c, x) in audio.iter().enumerate() {
            let (top, bh) = band(self.h, nch, self.split, c);
            let col = self.colors[c % self.colors.len()];
            let f = |v: u8| if v == 0 { 0 } else { ((v as f64 * k).round() as u8).max(1) };
            let ink = [f(col[0]), f(col[1]), f(col[2])];
            for px in 0..self.w {
                let lo = (px as u128 * total as u128 / self.w as u128) as usize;
                let hi = ((px as u128 + 1) * total as u128 / self.w as u128) as usize;
                let lo = lo.min(total - 1);
                let hi = hi.clamp(lo + 1, total);
                let seg = &x[lo..hi];
                let v = if self.peak {
                    seg.iter().fold(0.0f32, |m, s| m.max(s.abs()))
                } else {
                    seg.iter().map(|s| s.abs()).sum::<f32>() / seg.len() as f32
                };
                let v = self.scale.apply(v);
                add_vline(&mut canvas, px, wave_y(top, bh, v), wave_y(top, bh, -v), ink);
            }
        }
        canvas
    }
}

// ---------------------------------------------------------------------------------------
// spectrum core (showspectrum, showspectrumpic)
// ---------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum SpecScale {
    Lin,
    Sqrt,
    Cbrt,
    Log,
    Rt4,
    Rt5,
}

const COLOR_MODES: &[&str] = &[
    "channel",
    "intensity",
    "rainbow",
    "moreland",
    "nebulae",
    "fire",
    "fiery",
    "fruit",
    "cool",
    "magma",
    "green",
    "viridis",
    "plasma",
    "cividis",
    "terrain",
];

/// Gradient stops (evenly spaced, RGB) of the named colour schemes.
fn gradient(mode: usize) -> &'static [[u8; 3]] {
    match mode {
        2 => &[[0, 0, 0], [0, 0, 160], [0, 80, 255], [0, 255, 255], [0, 255, 0], [255, 255, 0], [255, 0, 0]],
        3 => &[[0, 0, 0], [59, 76, 192], [141, 176, 254], [221, 221, 221], [245, 156, 125], [180, 4, 38]],
        4 => &[[0, 0, 0], [30, 0, 80], [100, 20, 160], [200, 60, 200], [255, 160, 230], [255, 255, 255]],
        5 => &[[0, 0, 0], [128, 0, 0], [255, 64, 0], [255, 200, 0], [255, 255, 255]],
        6 => &[[0, 0, 0], [80, 0, 60], [200, 30, 30], [255, 150, 0], [255, 255, 200]],
        7 => &[[0, 0, 0], [90, 20, 90], [220, 40, 100], [255, 140, 40], [255, 240, 120]],
        8 => &[[0, 0, 0], [0, 40, 120], [0, 140, 200], [80, 220, 255], [255, 255, 255]],
        9 => &[
            [0, 0, 4],
            [28, 16, 68],
            [79, 18, 123],
            [129, 37, 129],
            [181, 54, 122],
            [229, 80, 100],
            [251, 135, 97],
            [254, 194, 135],
            [252, 253, 191],
        ],
        10 => &[[0, 0, 0], [0, 128, 0], [0, 255, 0], [200, 255, 200]],
        11 => &[
            [0, 0, 0],
            [68, 1, 84],
            [72, 40, 120],
            [62, 74, 137],
            [49, 104, 142],
            [38, 130, 142],
            [31, 158, 137],
            [53, 183, 121],
            [109, 205, 89],
            [180, 222, 44],
            [253, 231, 37],
        ],
        12 => &[
            [0, 0, 0],
            [13, 8, 135],
            [84, 2, 163],
            [139, 10, 165],
            [185, 50, 137],
            [219, 92, 104],
            [244, 136, 73],
            [254, 188, 43],
            [240, 249, 33],
        ],
        13 => &[
            [0, 0, 0],
            [0, 32, 77],
            [0, 67, 110],
            [66, 78, 108],
            [124, 123, 120],
            [166, 157, 117],
            [211, 193, 100],
            [255, 234, 70],
        ],
        14 => {
            &[[0, 0, 0], [30, 60, 160], [0, 160, 200], [40, 180, 80], [230, 220, 130], [140, 100, 80], [255, 255, 255]]
        }
        _ => &[[0, 0, 0], [20, 0, 120], [160, 0, 150], [230, 40, 40], [255, 160, 0], [255, 255, 130], [255, 255, 255]],
    }
}

/// Apply saturation and hue rotation (in turns) to an RGB colour.
fn adjust(c: [f64; 3], saturation: f64, rotation: f64) -> [u8; 3] {
    let y = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
    let (cb, cr) = (c[2] - y, c[0] - y);
    let a = rotation * PI;
    let (cb2, cr2) = ((cb * a.cos() - cr * a.sin()) * saturation, (cb * a.sin() + cr * a.cos()) * saturation);
    let r = y + cr2;
    let b = y + cb2;
    let g = (y - 0.299 * r - 0.114 * b) / 0.587;
    [r.round().clamp(0.0, 255.0) as u8, g.round().clamp(0.0, 255.0) as u8, b.round().clamp(0.0, 255.0) as u8]
}

struct SpecOpts {
    w: usize,
    h: usize,
    separate: bool,
    color: usize,
    scale: SpecScale,
    log_freq: bool,
    saturation: f64,
    rotation: f64,
    window: Window,
    horizontal: bool,
    gain: f32,
    start: f64,
    stop: f64,
    drange: f32,
    limit: f32,
}

fn spec_opts(o: &O, size: &str, color: usize, scale: usize) -> Result<SpecOpts> {
    let (w, h) = parse_size(&o.string(&["size", "s"], size))?;
    let scale = match o.choice(&["scale"], &["lin", "sqrt", "cbrt", "log", "4thrt", "5thrt"], scale)? {
        0 => SpecScale::Lin,
        1 => SpecScale::Sqrt,
        2 => SpecScale::Cbrt,
        3 => SpecScale::Log,
        4 => SpecScale::Rt4,
        _ => SpecScale::Rt5,
    };
    let wf = o.string(&["win_func"], "hann");
    let window = Window::from_name(&wf).ok_or_else(|| Error::arg(format!("unknown window function '{wf}'")))?;
    let start = o.num_in(&["start"], 0.0, 0.0, 1e9)?;
    let stop = o.num_in(&["stop"], 0.0, 0.0, 1e9)?;
    if stop != 0.0 && stop <= start {
        return Err(Error::arg("stop frequency must be greater than start frequency"));
    }
    let _ = o.choice(&["data"], &["magnitude", "phase", "uphase"], 0)?;
    let _ = o.num_in(&["opacity"], 1.0, 0.0, 10.0)?;
    Ok(SpecOpts {
        w,
        h,
        separate: o.choice(&["mode"], &["combined", "separate"], 0)? == 1,
        color: o.choice(&["color"], COLOR_MODES, color)?,
        scale,
        log_freq: o.choice(&["fscale"], &["lin", "log"], 0)? == 1,
        saturation: o.num_in(&["saturation"], 1.0, -10.0, 10.0)?,
        rotation: o.num_in(&["rotation"], 0.0, -1.0, 1.0)?,
        window,
        horizontal: o.choice(&["orientation"], &["vertical", "horizontal"], 0)? == 1,
        gain: o.num_in(&["gain"], 1.0, 0.0, 128.0)? as f32,
        start,
        stop,
        drange: o.num_in(&["drange"], 120.0, 10.0, 200.0)? as f32,
        limit: o.num_in(&["limit"], 0.0, -100.0, 100.0)? as f32,
    })
}

struct SpecCore {
    o: SpecOpts,
    nch: usize,
    win: usize,
    fft: Fft,
    window: Vec<f32>,
    norm: f32,
    re: Vec<f32>,
    im: Vec<f32>,
    /// Per channel: scaled magnitude (0..1) per bin.
    mag: Vec<Vec<f32>>,
    /// Per channel colour table.
    lut: Vec<Vec<[u8; 3]>>,
    /// Length of the frequency axis per channel and fractional bin per position.
    axis: usize,
    bin_of: Vec<f32>,
}

impl SpecCore {
    fn new(o: SpecOpts, rate: u32, nch: usize) -> SpecCore {
        let freq_len = if o.horizontal { o.w } else { o.h };
        let axis = if o.separate { (freq_len / nch.max(1)).max(1) } else { freq_len };
        let win = (2 * axis).next_power_of_two().clamp(16, 1 << 17);
        let window = o.window.coefficients(win);
        let norm = 2.0 / window.iter().sum::<f32>().max(1e-9);
        let nyq = rate as f64 / 2.0;
        let stop = if o.stop > 0.0 { o.stop.min(nyq) } else { nyq };
        let start = o.start.min(stop);
        let bins = win / 2;
        let bin_of = (0..axis)
            .map(|p| {
                let f = if o.log_freq {
                    let lo = start.max(20.0).min(stop);
                    lo * (stop / lo).powf(p as f64 / axis as f64)
                } else {
                    start + (stop - start) * p as f64 / axis as f64
                };
                ((f / nyq) * bins as f64).clamp(0.0, bins as f64) as f32
            })
            .collect();
        let lut = (0..nch)
            .map(|c| {
                (0..256)
                    .map(|i| {
                        let t = i as f64 / 255.0;
                        let rgb = if o.color == 0 {
                            let base =
                                if nch <= 1 { [255, 255, 255] } else { hsv(360.0 * c as f64 / nch as f64, 1.0, 1.0) };
                            [base[0] as f64 * t, base[1] as f64 * t, base[2] as f64 * t]
                        } else {
                            let g = gradient(o.color);
                            let x = t * (g.len() - 1) as f64;
                            let k = (x.floor() as usize).min(g.len() - 2);
                            let f = x - k as f64;
                            let m = |j: usize| g[k][j] as f64 + (g[k + 1][j] as f64 - g[k][j] as f64) * f;
                            [m(0), m(1), m(2)]
                        };
                        adjust(rgb, o.saturation, o.rotation)
                    })
                    .collect()
            })
            .collect();
        SpecCore {
            nch,
            win,
            fft: Fft::new(win),
            window,
            norm,
            re: vec![0.0; win],
            im: vec![0.0; win],
            mag: vec![vec![0.0; win / 2 + 1]; nch],
            lut,
            axis,
            bin_of,
            o,
        }
    }

    #[inline]
    fn scale(&self, a: f32) -> f32 {
        let a = a * self.o.gain;
        let v = match self.o.scale {
            SpecScale::Lin => a,
            SpecScale::Sqrt => a.sqrt(),
            SpecScale::Cbrt => a.cbrt(),
            SpecScale::Rt4 => a.sqrt().sqrt(),
            SpecScale::Rt5 => a.powf(0.2),
            SpecScale::Log => {
                let db = 20.0 * a.max(1e-20).log10();
                (db - (self.o.limit - self.o.drange)) / self.o.drange
            }
        };
        v.clamp(0.0, 1.0)
    }

    /// Analyse `win` samples of channel `c`; when `accumulate` add to the stored
    /// (unscaled) magnitudes instead of replacing them.
    fn analyse(&mut self, c: usize, samples: &[f32], accumulate: bool) {
        let n = samples.len().min(self.win);
        for i in 0..n {
            self.re[i] = samples[i] * self.window[i];
        }
        self.re[n..].fill(0.0);
        self.im.fill(0.0);
        self.fft.forward(&mut self.re, &mut self.im);
        let m = &mut self.mag[c];
        for k in 0..=self.win / 2 {
            let a = (self.re[k] * self.re[k] + self.im[k] * self.im[k]).sqrt() * self.norm;
            if accumulate {
                m[k] += a;
            } else {
                m[k] = a;
            }
        }
    }

    /// Scaled display value (0..1) of channel `c` at axis position `p`.
    #[inline]
    fn value(&self, c: usize, p: usize, div: f32) -> f32 {
        let b = self.bin_of[p];
        let k = b as usize;
        let m = &self.mag[c];
        let a = if k + 1 < m.len() { m[k] + (m[k + 1] - m[k]) * (b - k as f32) } else { m[m.len() - 1] };
        self.scale(a / div)
    }

    /// Draw the current spectra as the line at time index `t`.
    fn draw_line(&self, canvas: &mut VideoFrame, t: usize, div: f32) {
        let freq_len = if self.o.horizontal { self.o.w } else { self.o.h };
        for q in 0..freq_len {
            // q runs along the frequency axis in picture order (top to bottom / left to right)
            let rgb = if self.o.separate {
                let c = (q / self.axis).min(self.nch.saturating_sub(1));
                let r = q - c * self.axis;
                if r >= self.axis || self.nch == 0 {
                    [0, 0, 0]
                } else {
                    let p = if self.o.horizontal { r } else { self.axis - 1 - r };
                    self.lut[c][(self.value(c, p, div) * 255.0) as usize]
                }
            } else {
                let p = if self.o.horizontal { q } else { self.axis - 1 - q };
                if self.o.color == 0 {
                    let mut acc = [0u8; 3];
                    for c in 0..self.nch {
                        let l = self.lut[c][(self.value(c, p, div) * 255.0) as usize];
                        for j in 0..3 {
                            acc[j] = acc[j].saturating_add(l[j]);
                        }
                    }
                    acc
                } else if self.nch == 0 {
                    [0, 0, 0]
                } else {
                    let v: f32 = (0..self.nch).map(|c| self.value(c, p, div)).sum::<f32>() / self.nch as f32;
                    self.lut[0][(v * 255.0) as usize]
                }
            };
            let (x, y) = if self.o.horizontal { (q, t) } else { (t, q) };
            set_px(canvas, x, y, [rgb[0], rgb[1], rgb[2], 255]);
        }
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Slide {
    Replace,
    Scroll,
    FullFrame,
    RScroll,
    LReplace,
}

struct ShowSpectrum {
    opts: Option<SpecOpts>,
    slide: Slide,
    overlap: f64,
    fps: Option<Rational>,
    core: Option<SpecCore>,
    hist: Vec<Vec<f32>>,
    pos: usize,
    filled: usize,
}

fn make_showspectrum(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let opts = spec_opts(&o, "640x512", 0, 1)?;
    let slide = match o.choice(&["slide"], &["replace", "scroll", "fullframe", "rscroll", "lreplace"], 0)? {
        0 => Slide::Replace,
        1 => Slide::Scroll,
        2 => Slide::FullFrame,
        3 => Slide::RScroll,
        _ => Slide::LReplace,
    };
    let fps = match o.raw(&["fps", "rate", "r"]) {
        None => None,
        Some(v) if v.trim() == "auto" => None,
        Some(_) => Some(fps_opt(&o, &["fps", "rate", "r"], 25)?),
    };
    let _ = o.flag(&["legend"], false);
    vis(ShowSpectrum {
        opts: Some(opts),
        slide,
        overlap: o.num_in(&["overlap"], 0.0, 0.0, 1.0)?,
        fps,
        core: None,
        hist: Vec::new(),
        pos: 0,
        filled: 0,
    })
}

impl Scope for ShowSpectrum {
    fn setup(&mut self, rate: u32, channels: usize) -> Result<Geometry> {
        let opts = self.opts.take().ok_or_else(|| Error::arg("showspectrum: configured twice"))?;
        let (w, h) = (opts.w, opts.h);
        let core = SpecCore::new(opts, rate, channels);
        let hop = ((core.win as f64 * (1.0 - self.overlap)).round() as i64).clamp(1, core.win as i64);
        let fps = self.fps.unwrap_or_else(|| Rational::new(rate as i64, hop).reduced());
        self.hist = vec![vec![0.0; core.win]; channels];
        let time_len = if core.o.horizontal { h } else { w };
        self.pos = if self.slide == Slide::LReplace { time_len - 1 } else { 0 };
        self.core = Some(core);
        Ok(Geometry { w, h, fps })
    }
    fn draw(&mut self, block: &[Vec<f32>], canvas: &mut VideoFrame) -> bool {
        let Some(core) = self.core.as_mut() else { return false };
        let win = core.win;
        for (c, (h, b)) in self.hist.iter_mut().zip(block).enumerate() {
            if b.len() >= win {
                h.copy_from_slice(&b[b.len() - win..]);
            } else {
                h.copy_within(b.len().., 0);
                h[win - b.len()..].copy_from_slice(b);
            }
            core.analyse(c, h, false);
        }
        let horizontal = core.o.horizontal;
        let time_len = if horizontal { core.o.h } else { core.o.w };
        let stride = canvas.planes[0].stride;
        let data = &mut canvas.planes[0].data;
        let step = if horizontal { stride } else { 4 };
        let t = match self.slide {
            Slide::Scroll => {
                data.copy_within(step.., 0);
                time_len - 1
            }
            Slide::RScroll => {
                let l = data.len();
                data.copy_within(..l - step, step);
                0
            }
            _ => self.pos,
        };
        core.draw_line(canvas, t, 1.0);
        self.filled += 1;
        match self.slide {
            Slide::Replace | Slide::FullFrame => self.pos = (self.pos + 1) % time_len,
            Slide::LReplace => self.pos = if self.pos == 0 { time_len - 1 } else { self.pos - 1 },
            _ => {}
        }
        if self.slide == Slide::FullFrame {
            if self.pos == 0 {
                self.filled = 0;
                return true;
            }
            return false;
        }
        true
    }
    fn finish(&mut self, _canvas: &mut VideoFrame) -> bool {
        // A partially filled picture in fullframe mode is still shown.
        self.slide == Slide::FullFrame && self.filled > 0
    }
}

struct ShowSpectrumPic {
    opts: Option<SpecOpts>,
    w: usize,
    h: usize,
}

fn make_showspectrumpic(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let opts = spec_opts(&o, "4096x2048", 1, 3)?;
    // The legend (axes and text around the picture) is not drawn.
    let _ = o.flag(&["legend"], true);
    let (w, h) = (opts.w, opts.h);
    pic(ShowSpectrumPic { opts: Some(opts), w, h })
}

impl Picture for ShowSpectrumPic {
    fn size(&self) -> (usize, usize) {
        (self.w, self.h)
    }
    fn render(&mut self, audio: &[Vec<f32>], rate: u32) -> VideoFrame {
        let mut canvas = new_canvas(self.w, self.h);
        let Some(opts) = self.opts.take() else { return canvas };
        let total = audio.first().map_or(0, |c| c.len());
        if total == 0 || audio.is_empty() {
            return canvas;
        }
        let mut core = SpecCore::new(opts, rate, audio.len());
        let win = core.win;
        let time_len = if core.o.horizontal { self.h } else { self.w };
        let mut buf = vec![0.0f32; win];
        for t in 0..time_len {
            // Average the windows (half overlapped) that fall into this column's time span.
            let lo = (t as u128 * total as u128 / time_len as u128) as usize;
            let hi = (((t as u128 + 1) * total as u128 / time_len as u128) as usize).max(lo + 1);
            let span = hi - lo;
            let count = span.div_ceil((win / 2).max(1)).clamp(1, 64);
            for c in 0..audio.len() {
                core.mag[c].fill(0.0);
                for j in 0..count {
                    let centre = lo + (2 * j + 1) * span / (2 * count);
                    let begin = centre as i64 - (win / 2) as i64;
                    for (i, b) in buf.iter_mut().enumerate() {
                        let idx = begin + i as i64;
                        *b = if idx >= 0 && (idx as usize) < total { audio[c][idx as usize] } else { 0.0 };
                    }
                    core.analyse(c, &buf, true);
                }
            }
            core.draw_line(&mut canvas, t, count as f32);
        }
        canvas
    }
}

// ---------------------------------------------------------------------------------------
// showvolume
// ---------------------------------------------------------------------------------------

struct ShowVolume {
    fps: Rational,
    b: usize,
    w: usize,
    h: usize,
    fade: f32,
    color_expr: String,
    vertical: bool,
    step: usize,
    bg_alpha: u8,
    rms: bool,
    log: bool,
    max_hold: f64,
    max_color: [u8; 4],
    nch: usize,
    /// Colour per channel per position along the bar.
    lut: Vec<Vec<[u8; 4]>>,
    /// Held maximum (position, frames left) per channel.
    held: Vec<(usize, i64)>,
    hold_frames: i64,
}

/// Replace `0x...` literals by decimal numbers (the expression parser only knows decimal).
fn dehex(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < b.len() {
        let prev_ident = i > 0 && (b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_');
        if !prev_ident && b[i] == b'0' && i + 1 < b.len() && (b[i + 1] == b'x' || b[i + 1] == b'X') {
            let mut j = i + 2;
            while j < b.len() && b[j].is_ascii_hexdigit() {
                j += 1;
            }
            if j > i + 2 {
                if let Ok(v) = u64::from_str_radix(&s[i + 2..j], 16) {
                    out.push_str(&v.to_string());
                    i = j;
                    continue;
                }
            }
        }
        out.push(b[i] as char);
        i += 1;
    }
    out
}

fn make_showvolume(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let color_expr = dehex(&o.string(&["c"], "PEAK*255+floor((1-PEAK)*255)*256+0xff000000"));
    Expr::parse(&color_expr, &["VOLUME", "CHANNEL", "PEAK"])?;
    // Text overlays (channel names, volume value) are not drawn.
    let _ = (o.flag(&["t"], true), o.flag(&["v"], true));
    vis(ShowVolume {
        fps: fps_opt(&o, &["rate", "r"], 25)?,
        b: o.int_in(&["b"], 1, 0, 5)? as usize,
        w: o.int_in(&["w"], 400, 80, 8192)? as usize,
        h: o.int_in(&["h"], 20, 1, 900)? as usize,
        fade: o.num_in(&["f"], 0.95, 0.0, 1.0)? as f32,
        color_expr,
        vertical: o.choice(&["o"], &["h", "v"], 0)? == 1,
        step: o.int_in(&["s"], 0, 0, 5)? as usize,
        bg_alpha: (o.num_in(&["p"], 0.0, 0.0, 1.0)? * 255.0).round() as u8,
        rms: o.choice(&["m"], &["p", "r"], 0)? == 1,
        log: o.choice(&["ds"], &["lin", "log"], 0)? == 1,
        max_hold: o.num_in(&["dm"], 0.0, 0.0, 9000.0)?,
        max_color: parse_color(&o.string(&["dmc"], "orange"))?,
        nch: 0,
        lut: Vec::new(),
        held: Vec::new(),
        hold_frames: 0,
    })
}

impl Scope for ShowVolume {
    fn setup(&mut self, _rate: u32, channels: usize) -> Result<Geometry> {
        self.nch = channels;
        let e = Expr::parse(&self.color_expr, &["VOLUME", "CHANNEL", "PEAK"])?;
        self.lut = (0..channels)
            .map(|c| {
                (0..self.w)
                    .map(|i| {
                        let peak = if self.w > 1 { i as f64 / (self.w - 1) as f64 } else { 1.0 };
                        let v = e.eval(&[20.0 * peak.max(1e-10).log10(), c as f64, peak]);
                        // The expression yields 0xAABBGGRR.
                        let v = if v.is_finite() { v.clamp(0.0, u32::MAX as f64) as u32 } else { 0xff00_0000 };
                        [v as u8, (v >> 8) as u8, (v >> 16) as u8, (v >> 24) as u8]
                    })
                    .collect()
            })
            .collect();
        self.held = vec![(0, 0); channels];
        self.hold_frames = (self.max_hold * self.fps.as_f64()).round() as i64;
        let thick = (self.h + self.b) * channels.max(1);
        let (w, h) = if self.vertical { (thick, self.w) } else { (self.w, thick) };
        if w > 16384 || h > 16384 {
            return Err(Error::arg("showvolume: picture too large"));
        }
        Ok(Geometry { w, h, fps: self.fps })
    }
    fn draw(&mut self, block: &[Vec<f32>], canvas: &mut VideoFrame) -> bool {
        // Fade what is on screen, then draw the new bars on top.
        let f = self.fade;
        let bg = self.bg_alpha;
        for px in canvas.planes[0].data.chunks_exact_mut(4) {
            px[0] = (px[0] as f32 * f) as u8;
            px[1] = (px[1] as f32 * f) as u8;
            px[2] = (px[2] as f32 * f) as u8;
            px[3] = ((px[3] as f32 * f) as u8).max(bg);
        }
        for (c, x) in block.iter().enumerate().take(self.nch) {
            let mut vol = if self.rms {
                if x.is_empty() {
                    0.0
                } else {
                    (x.iter().map(|s| (*s as f64).powi(2)).sum::<f64>() / x.len() as f64).sqrt()
                }
            } else {
                x.iter().fold(0.0f64, |m, s| m.max(s.abs() as f64))
            };
            if self.log {
                vol = if vol > 0.0 { 0.21 * vol.log10() + 1.0 } else { 0.0 };
            }
            let len = ((vol.clamp(0.0, 1.0) * self.w as f64) as usize).min(self.w);
            let off = c * (self.h + self.b);
            for i in 0..len {
                if self.step > 0 && (i / self.step) % 2 == 1 {
                    continue;
                }
                let col = self.lut[c][i];
                for j in 0..self.h {
                    if self.vertical {
                        set_px(canvas, off + j, self.w - 1 - i, col);
                    } else {
                        set_px(canvas, i, off + j, col);
                    }
                }
            }
            if self.hold_frames > 0 {
                let (pos, left) = &mut self.held[c];
                if len >= *pos || *left <= 0 {
                    *pos = len;
                    *left = self.hold_frames;
                } else {
                    *left -= 1;
                }
                let i = (*pos).min(self.w - 1);
                for j in 0..self.h {
                    if self.vertical {
                        set_px(canvas, off + j, self.w - 1 - i, self.max_color);
                    } else {
                        set_px(canvas, i, off + j, self.max_color);
                    }
                }
            }
        }
        true
    }
}

// ---------------------------------------------------------------------------------------
// showfreqs
// ---------------------------------------------------------------------------------------

struct ShowFreqs {
    w: usize,
    h: usize,
    fps: Rational,
    mode: usize,
    ascale: usize,
    fscale: usize,
    win_size: usize,
    window: Window,
    averaging: u32,
    colors: Vec<[u8; 4]>,
    separate: bool,
    minamp: f64,
    fft: Fft,
    win: Vec<f32>,
    norm: f32,
    hist: Vec<Vec<f32>>,
    avg: Vec<Vec<f32>>,
    re: Vec<f32>,
    im: Vec<f32>,
    frames: u32,
}

fn make_showfreqs(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let (w, h) = parse_size(&o.string(&["size", "s"], "1024x512"))?;
    let wf = o.string(&["win_func"], "hann");
    let window = Window::from_name(&wf).ok_or_else(|| Error::arg(format!("unknown window function '{wf}'")))?;
    let _ = o.num_in(&["overlap"], 1.0, 0.0, 1.0)?;
    let _ = o.choice(&["data"], &["magnitude", "phase", "delay"], 0)?;
    let _ = o.string(&["channels"], "all");
    vis(ShowFreqs {
        w,
        h,
        fps: fps_opt(&o, &["rate", "r"], 25)?,
        mode: o.choice(&["mode"], &["line", "bar", "dot"], 1)?,
        ascale: o.choice(&["ascale"], &["lin", "sqrt", "cbrt", "log"], 3)?,
        fscale: o.choice(&["fscale"], &["lin", "log", "rlog"], 0)?,
        win_size: o.int_in(&["win_size"], 2048, 16, 65536)? as usize,
        window,
        averaging: o.int_in(&["averaging"], 1, 0, i32::MAX as i64)? as u32,
        colors: parse_colors(&o.string(&["colors"], DEFAULT_COLORS))?,
        separate: o.choice(&["cmode"], &["combined", "separate"], 0)? == 1,
        minamp: o.num(&["minamp"], 1e-6)?.clamp(1e-30, 1e-6),
        fft: Fft::new(1),
        win: Vec::new(),
        norm: 1.0,
        hist: Vec::new(),
        avg: Vec::new(),
        re: Vec::new(),
        im: Vec::new(),
        frames: 0,
    })
}

impl ShowFreqs {
    /// Column of bin `k` (of `bins`).
    fn column(&self, k: usize, bins: usize) -> usize {
        let f = k as f64 / bins as f64;
        let x = match self.fscale {
            1 => (1.0 + f * (bins as f64 - 1.0)).ln() / (bins as f64).ln(),
            2 => 1.0 - (1.0 + (1.0 - f) * (bins as f64 - 1.0)).ln() / (bins as f64).ln(),
            _ => f,
        };
        ((x * self.w as f64) as usize).min(self.w - 1)
    }
    /// Bar height fraction (0..1) of an amplitude.
    fn height(&self, a: f64) -> f64 {
        let a = a.clamp(0.0, 1.0);
        match self.ascale {
            0 => a,
            1 => a.sqrt(),
            2 => a.cbrt(),
            _ => {
                let lo = self.minamp.log10();
                (1.0 - a.max(self.minamp).log10() / lo).clamp(0.0, 1.0)
            }
        }
    }
}

impl Scope for ShowFreqs {
    fn setup(&mut self, _rate: u32, channels: usize) -> Result<Geometry> {
        let n = self.win_size;
        self.fft = Fft::new(n);
        self.win = self.window.coefficients(n);
        self.norm = 2.0 / self.win.iter().sum::<f32>().max(1e-9);
        self.hist = vec![vec![0.0; n]; channels];
        self.avg = vec![vec![0.0; n / 2 + 1]; channels];
        self.re = vec![0.0; n];
        self.im = vec![0.0; n];
        Ok(Geometry { w: self.w, h: self.h, fps: self.fps })
    }
    fn draw(&mut self, block: &[Vec<f32>], canvas: &mut VideoFrame) -> bool {
        clear(canvas);
        let n = self.win_size;
        let bins = n / 2;
        let nch = block.len();
        self.frames = self.frames.saturating_add(1);
        for (c, b) in block.iter().enumerate() {
            let h = &mut self.hist[c];
            if b.len() >= n {
                h.copy_from_slice(&b[b.len() - n..]);
            } else {
                h.copy_within(b.len().., 0);
                h[n - b.len()..].copy_from_slice(b);
            }
            for i in 0..n {
                self.re[i] = h[i] * self.win[i];
            }
            self.im.fill(0.0);
            self.fft.forward(&mut self.re, &mut self.im);
            let avg = &mut self.avg[c];
            for k in 0..=bins {
                let a = (self.re[k] * self.re[k] + self.im[k] * self.im[k]).sqrt() * self.norm;
                avg[k] = match self.averaging {
                    0 => avg[k].max(a),
                    1 => a,
                    m => {
                        let m = m.min(self.frames) as f32;
                        avg[k] + (a - avg[k]) / m
                    }
                };
            }
            let (top, bh) = band(self.h, nch, self.separate, c);
            let col = self.colors[c % self.colors.len()];
            let ink = [col[0], col[1], col[2]];
            let bottom = top + bh - 1;
            let mut prev: Option<(usize, usize)> = None;
            for k in 0..bins {
                let x = self.column(k, bins);
                let y = bottom - ((self.height(self.avg[c][k] as f64) * (bh - 1) as f64).round() as usize).min(bh - 1);
                match self.mode {
                    1 => {
                        // bar: fill from the bottom; later bins in the same column keep the tallest
                        for yy in y..=bottom {
                            let p = px_mut(canvas, x, yy);
                            p[0] = p[0].max(ink[0]);
                            p[1] = p[1].max(ink[1]);
                            p[2] = p[2].max(ink[2]);
                        }
                    }
                    2 => set_px(canvas, x, y, [ink[0], ink[1], ink[2], 255]),
                    _ => {
                        if let Some((px, py)) = prev {
                            draw_line(canvas, px, py, x, y, [ink[0], ink[1], ink[2], 255]);
                        } else {
                            set_px(canvas, x, y, [ink[0], ink[1], ink[2], 255]);
                        }
                        prev = Some((x, y));
                    }
                }
            }
        }
        true
    }
}

/// Bresenham line (end points inclusive, must be inside the canvas).
fn draw_line(f: &mut VideoFrame, x0: usize, y0: usize, x1: usize, y1: usize, c: [u8; 4]) {
    let (mut x, mut y) = (x0 as i64, y0 as i64);
    let (x1, y1) = (x1 as i64, y1 as i64);
    let dx = (x1 - x).abs();
    let dy = -(y1 - y).abs();
    let sx = if x < x1 { 1 } else { -1 };
    let sy = if y < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    loop {
        set_px(f, x as usize, y as usize, c);
        if x == x1 && y == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x += sx;
        }
        if e2 <= dx {
            err += dx;
            y += sy;
        }
    }
}

// ---------------------------------------------------------------------------------------
// avectorscope
// ---------------------------------------------------------------------------------------

struct AVectorScope {
    mode: usize,
    fps: Rational,
    w: usize,
    h: usize,
    contrast: [u8; 4],
    fade: [u8; 4],
    zoom: f64,
    line: bool,
    scale: AmpScale,
    swap: bool,
    mirror: usize,
    prev: Option<(usize, usize)>,
}

fn make_avectorscope(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let (w, h) = parse_size(&o.string(&["size", "s"], "400x400"))?;
    let b = |n: &str, d: i64| -> Result<u8> { Ok(o.int_in(&[n], d, 0, 255)? as u8) };
    vis(AVectorScope {
        mode: o.choice(&["mode", "m"], &["lissajous", "lissajous_xy", "polar"], 0)?,
        fps: fps_opt(&o, &["rate", "r"], 25)?,
        w,
        h,
        contrast: [b("rc", 40)?, b("gc", 160)?, b("bc", 80)?, b("ac", 255)?],
        fade: [b("rf", 15)?, b("gf", 10)?, b("bf", 5)?, b("af", 5)?],
        zoom: o.num_in(&["zoom"], 1.0, 0.0, 10.0)?,
        line: o.choice(&["draw"], &["dot", "line", "aaline"], 0)? != 0,
        scale: AmpScale::parse_vs(&o)?,
        swap: o.flag(&["swap"], true),
        mirror: o.choice(&["mirror"], &["none", "x", "y", "xy"], 0)?,
        prev: None,
    })
}

impl AmpScale {
    /// avectorscope orders its scales differently: lin, sqrt, cbrt, log.
    fn parse_vs(o: &O) -> Result<AmpScale> {
        Ok(match o.choice(&["scale"], &["lin", "sqrt", "cbrt", "log"], 0)? {
            0 => AmpScale::Lin,
            1 => AmpScale::Sqrt,
            2 => AmpScale::Cbrt,
            _ => AmpScale::Log,
        })
    }
}

impl AVectorScope {
    /// Screen position of one stereo sample.
    fn locate(&self, l: f32, r: f32) -> (usize, usize) {
        let (mut a, mut b) = (self.scale.apply(l) as f64 * self.zoom, self.scale.apply(r) as f64 * self.zoom);
        if !self.swap {
            std::mem::swap(&mut a, &mut b);
        }
        if self.mirror & 1 != 0 {
            b = -b;
        }
        if self.mirror & 2 != 0 {
            a = -a;
        }
        let (hw, hh) = (self.w as f64 / 2.0, self.h as f64 / 2.0);
        let (x, y) = match self.mode {
            // 45 degree rotated: mono (L == R) is a vertical line through the centre.
            0 => (((b - a) / 2.0 + 1.0) * hw, (1.0 - (a + b) / 2.0) * hh),
            1 => ((b + 1.0) * hw, (1.0 - a) * hh),
            _ => {
                let (sx, sy) = (b.clamp(-1.0, 1.0), a.clamp(-1.0, 1.0));
                let cx = sx * (1.0 - 0.5 * sy * sy).sqrt();
                let cy = sy * (1.0 - 0.5 * sx * sx).sqrt();
                let s = cx + cy;
                (hw + hw * s.signum() * (cx - cy) * 0.7, self.h as f64 - self.h as f64 * s.abs() * 0.7)
            }
        };
        ((x.max(0.0) as usize).min(self.w - 1), (y.max(0.0) as usize).min(self.h - 1))
    }
}

impl Scope for AVectorScope {
    fn channels(&self) -> Option<u16> {
        Some(2)
    }
    fn setup(&mut self, _rate: u32, channels: usize) -> Result<Geometry> {
        if channels != 2 {
            return Err(Error::arg(format!("avectorscope: input must be stereo (got {channels} channel(s))")));
        }
        Ok(Geometry { w: self.w, h: self.h, fps: self.fps })
    }
    fn draw(&mut self, block: &[Vec<f32>], canvas: &mut VideoFrame) -> bool {
        let fade = self.fade;
        for px in canvas.planes[0].data.chunks_exact_mut(4) {
            px[0] = px[0].saturating_sub(fade[0]);
            px[1] = px[1].saturating_sub(fade[1]);
            px[2] = px[2].saturating_sub(fade[2]);
            // the canvas stays opaque: the alpha fade only matters for overlaying
            px[3] = 255;
        }
        let (Some(l), Some(r)) = (block.first(), block.get(1)) else { return true };
        let c = self.contrast;
        let k = c[3] as u16;
        let ink = [(c[0] as u16 * k / 255) as u8, (c[1] as u16 * k / 255) as u8, (c[2] as u16 * k / 255) as u8];
        for (l, r) in l.iter().zip(r) {
            let (x, y) = self.locate(*l, *r);
            if self.line {
                if let Some((px, py)) = self.prev {
                    add_line(canvas, px, py, x, y, ink);
                } else {
                    add_px(canvas, x, y, ink);
                }
                self.prev = Some((x, y));
            } else {
                add_px(canvas, x, y, ink);
            }
        }
        true
    }
    fn command(&mut self, name: &str, arg: &str) -> Result<()> {
        let v = parse_num(arg)?;
        let byte = v.round().clamp(0.0, 255.0) as u8;
        match name {
            "zoom" => self.zoom = v.clamp(0.0, 10.0),
            "rc" => self.contrast[0] = byte,
            "gc" => self.contrast[1] = byte,
            "bc" => self.contrast[2] = byte,
            "ac" => self.contrast[3] = byte,
            "rf" => self.fade[0] = byte,
            "gf" => self.fade[1] = byte,
            "bf" => self.fade[2] = byte,
            "af" => self.fade[3] = byte,
            _ => return Err(Error::arg(format!("avectorscope: unknown command '{name}'"))),
        }
        Ok(())
    }
}

/// Additive Bresenham line that skips its first point (already drawn by the previous segment).
fn add_line(f: &mut VideoFrame, x0: usize, y0: usize, x1: usize, y1: usize, c: [u8; 3]) {
    let (mut x, mut y) = (x0 as i64, y0 as i64);
    let (x1, y1) = (x1 as i64, y1 as i64);
    let dx = (x1 - x).abs();
    let dy = -(y1 - y).abs();
    let sx = if x < x1 { 1 } else { -1 };
    let sy = if y < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    if x == x1 && y == y1 {
        add_px(f, x as usize, y as usize, c);
        return;
    }
    loop {
        if x == x1 && y == y1 {
            add_px(f, x as usize, y as usize, c);
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x += sx;
        }
        if e2 <= dx {
            err += dx;
            y += sy;
        }
        if !(x == x1 && y == y1) {
            add_px(f, x as usize, y as usize, c);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    const R: u32 = 44100;

    fn video(name: &str, args: &str, rate: u32, input: &[Vec<f32>], chunk: Chunk) -> Run {
        let r = run(name, args, rate, input, chunk);
        assert_eq!(r.samples(), 0, "{name} must not output audio");
        r
    }

    fn px(f: &VideoFrame, x: usize, y: usize) -> [u8; 4] {
        let s = f.planes[0].stride;
        let d = &f.planes[0].data[y * s + x * 4..y * s + x * 4 + 4];
        [d[0], d[1], d[2], d[3]]
    }

    fn lit(f: &VideoFrame, x: usize, y: usize) -> bool {
        let p = px(f, x, y);
        p[0] as u32 + p[1] as u32 + p[2] as u32 > 0
    }

    /// Rows that contain at least one lit pixel.
    fn lit_rows(f: &VideoFrame) -> Vec<usize> {
        (0..f.height).filter(|&y| (0..f.width).any(|x| lit(f, x, y))).collect()
    }

    fn check_frames(r: &Run, w: usize, h: usize, fps: Rational, count: usize) {
        let l = r.link.as_ref().unwrap();
        assert_eq!((l.media, l.width, l.height, l.pix_fmt), (MediaType::Video, w, h, PixelFormat::Rgba));
        assert_eq!((l.frame_rate.num, l.frame_rate.den), (fps.num, fps.den));
        assert_eq!(r.video.len(), count, "frame count");
        for (i, v) in r.video.iter().enumerate() {
            assert_eq!((v.width, v.height, v.format), (w, h, PixelFormat::Rgba));
            assert_eq!(v.planes[0].data.len(), w * h * 4);
            assert_eq!(v.pts.map(|p| p - r.video[0].pts.unwrap_or(0)), Some(i as i64), "pts of frame {i}");
            assert_eq!((v.time_base.num, v.time_base.den), (fps.den, fps.num));
        }
    }

    #[test]
    fn sizes_and_colors() {
        assert_eq!(parse_size("640x480").unwrap(), (640, 480));
        assert_eq!(parse_size("hd720").unwrap(), (1280, 720));
        assert_eq!(parse_size("VGA").unwrap(), (640, 480));
        assert!(parse_size("0x10").is_err() && parse_size("bogus").is_err() && parse_size("99999x9").is_err());
        assert_eq!(parse_color("red").unwrap(), [255, 0, 0, 255]);
        assert_eq!(parse_color("0x102030").unwrap(), [16, 32, 48, 255]);
        assert_eq!(parse_color("#10203040").unwrap(), [16, 32, 48, 64]);
        assert_eq!(parse_color("white@0.5").unwrap(), [255, 255, 255, 128]);
        assert!(parse_color("nocolor").is_err() && parse_color("0x12").is_err());
        assert_eq!(dehex("a+0xff*0x10"), "a+255*16");
        assert_eq!(hsv(0.0, 1.0, 1.0), [255, 0, 0]);
        assert_eq!(hsv(120.0, 1.0, 1.0), [0, 255, 0]);
    }

    #[test]
    fn showwaves_frames_and_pixels() {
        // 1 s of silence, mono: 25 frames, only the centre row is lit
        let x = vec![vec![0.0f32; R as usize]];
        for chunk in [Chunk::Whole, Chunk::Random(3), Chunk::Fixed(1000)] {
            let r = video("showwaves", "", R, &x, chunk);
            check_frames(&r, 600, 240, Rational::new(25, 1), 25);
            for v in &r.video {
                assert_eq!(lit_rows(v), vec![120]);
                assert!((0..600).all(|c| lit(v, c, 120)));
                assert_eq!(px(v, 0, 0), [0, 0, 0, 255]);
            }
        }
        // a full-scale sine reaches the top and the bottom rows
        let x = vec![sine(440.0, R, R as usize, 1.0)];
        for mode in ["point", "line", "p2p", "cline"] {
            let r = video("showwaves", &format!("s=320x200:mode={mode}:r=10"), R, &x, Chunk::Random(9));
            check_frames(&r, 320, 200, Rational::new(10, 1), 10);
            let rows = lit_rows(&r.video[3]);
            assert_eq!(rows[0], 0, "{mode}: top row");
            assert!(*rows.last().unwrap() >= 198, "{mode}: bottom row");
            if mode != "point" {
                assert_eq!(rows.len(), 200, "{mode} fills every row");
            }
        }
        // half scale stays inside the middle half
        let x = vec![sine(440.0, R, R as usize, 0.5)];
        let r = video("showwaves", "s=320x200:mode=line", R, &x, Chunk::Whole);
        let rows = lit_rows(&r.video[2]);
        assert!(rows[0] >= 49 && rows[0] <= 51 && *rows.last().unwrap() <= 151, "{:?}", (rows[0], rows.last()));
        // sqrt scale deflects further
        let r = video("showwaves", "s=320x200:mode=line:scale=sqrt", R, &x, Chunk::Whole);
        assert!(lit_rows(&r.video[2])[0] < 35);
    }

    #[test]
    fn showwaves_channels_colors_and_timing() {
        let x = vec![vec![0.0f32; 20000], sine(300.0, R, 20000, 1.0)];
        // split: left (red) is a flat line in the upper band, right (green) fills the lower band
        let r = video(
            "showwaves",
            "s=200x100:split_channels=1:mode=line:draw=full:rate=30000/1001",
            R,
            &x,
            Chunk::Random(1),
        );
        let fps = Rational::new(30000, 1001);
        // 20000 samples at 29.97 fps -> 13 full frames + 1 partial
        check_frames(&r, 200, 100, fps, 14);
        let v = &r.video[1];
        assert_eq!(px(v, 10, 25), [255, 0, 0, 255]);
        assert!(!(0..200).any(|c| lit(v, c, 5)));
        assert!((0..200).any(|c| px(v, c, 55)[1] > 0 && px(v, c, 55)[0] == 0));
        // custom colours and the n option (n samples per column -> fps = rate / (n*w))
        let r = video("showwaves", "s=100x50:n=5:colors=white|blue:draw=full", 10000, &x, Chunk::Whole);
        check_frames(&r, 100, 50, Rational::new(20, 1), 40);
        assert_eq!(px(&r.video[0], 3, 25)[0], 255);
        // the first pts anchors the video timeline
        let o =
            run_graph("showwaves", "r=25", &[In { rate: R, planes: &x, start: 2 * R as i64 }], Chunk::Whole).unwrap();
        assert_eq!(o[0].video[0].pts, Some(53));
        assert_eq!(o[0].video[1].pts, Some(54));
        assert!(registry().make_filter("showwaves", "mode=bogus").is_err());
        assert!(registry().make_filter("showwaves", "s=0x0").is_err());
    }

    #[test]
    fn showwavespic_single_image() {
        // first half silent, second half full scale
        let mut x = vec![0.0f32; 10000];
        x.extend(sine(1000.0, R, 10000, 1.0));
        for chunk in [Chunk::Whole, Chunk::Random(5)] {
            let r = video("showwavespic", "s=200x100:filter=peak", R, &[x.clone()], chunk);
            check_frames(&r, 200, 100, Rational::new(1, 1), 1);
            let v = &r.video[0];
            // silent half: only the centre row; loud half: the full height
            assert!(lit(v, 20, 50) && !lit(v, 20, 40) && !lit(v, 20, 60));
            assert!(lit(v, 150, 1) && lit(v, 150, 98) && lit(v, 150, 50));
            assert_eq!(px(v, 150, 30), [255, 0, 0, 255]);
        }
        // average filter of a sine is 2/pi of the peak
        let r = video("showwavespic", "s=200x100", R, &[x.clone()], Chunk::Whole);
        let v = &r.video[0];
        let top = (0..100).find(|&y| lit(v, 150, y)).unwrap();
        assert!((17..=20).contains(&top), "average sine top row {top}");
        // split channels, empty input
        let st = vec![x.clone(), vec![0.0; 20000]];
        let r = video("showwavespic", "s=64x64:split_channels=1:filter=peak", R, &st, Chunk::Whole);
        assert!(lit(&r.video[0], 50, 2) && !lit(&r.video[0], 50, 40) && lit(&r.video[0], 50, 48));
        let r = video("showwavespic", "s=64x64", R, &[Vec::new()], Chunk::Whole);
        assert_eq!(r.video.len(), 1);
        assert!(lit_rows(&r.video[0]).is_empty());
    }

    #[test]
    fn showspectrum_tone_position() {
        // h = 512 -> 1024 point FFT; 1 kHz is bin 23.2 -> row 511 - 23
        let x = vec![sine(1000.0, R, R as usize, 0.8)];
        let r = video("showspectrum", "s=64x512:color=intensity", R, &x, Chunk::Random(2));
        let fps = Rational::new(R as i64, 1024).reduced();
        // 44100 / 1024 = 43.07 -> 43 full blocks + a partial one
        check_frames(&r, 64, 512, fps, 44);
        let v = &r.video[10];
        let bright = |y: usize| {
            let p = px(v, 5, y);
            p[0] as u32 + p[1] as u32 + p[2] as u32
        };
        let best = (0..512).max_by_key(|&y| bright(y)).unwrap();
        assert!((487..=489).contains(&best), "peak row {best}");
        assert!(bright(100) < 40 && bright(300) < 40, "far bins are dark");
        // replace mode: column 20 is still black after 11 frames, drawn after 21
        assert!(!lit(v, 20, best));
        assert!(lit(&r.video[20], 20, best));
        // scroll mode draws at the right edge and moves left
        let r = video("showspectrum", "s=64x512:slide=scroll:color=fire", R, &x, Chunk::Whole);
        assert!(lit(&r.video[0], 63, best) && !lit(&r.video[0], 62, best));
        assert!(lit(&r.video[5], 58, best) && !lit(&r.video[5], 57, best));
        let r = video("showspectrum", "s=64x512:slide=rscroll", R, &x, Chunk::Whole);
        assert!(lit(&r.video[5], 0, best) && lit(&r.video[5], 5, best) && !lit(&r.video[5], 6, best));
        let r = video("showspectrum", "s=64x512:slide=lreplace", R, &x, Chunk::Whole);
        assert!(lit(&r.video[1], 63, best) && lit(&r.video[1], 62, best) && !lit(&r.video[1], 61, best));
        // fullframe only emits complete pictures (plus the partial one at the end)
        let r = video("showspectrum", "s=16x512:slide=fullframe", R, &x, Chunk::Whole);
        assert_eq!(r.video.len(), 3);
        assert_eq!(r.video[0].pts, Some(15));
        assert!(lit(&r.video[0], 15, best));
    }

    #[test]
    fn showspectrum_options() {
        let x = vec![sine(2000.0, 48000, 48000, 0.5), sine(6000.0, 48000, 48000, 0.5)];
        // separate: two bands of 128 rows (256 point FFT): 2 kHz -> bin 10.7 (top band), 6 kHz -> bin 32 (bottom band)
        let r = video("showspectrum", "s=32x256:mode=separate:overlap=0.5:fps=50", 48000, &x, Chunk::Random(6));
        check_frames(&r, 32, 256, Rational::new(50, 1), 50);
        let v = &r.video[20];
        let bright = |y: usize| px(v, 3, y).iter().take(3).map(|b| *b as u32).sum::<u32>();
        let top = (0..128).max_by_key(|&y| bright(y)).unwrap();
        let bot = (128..256).max_by_key(|&y| bright(y)).unwrap();
        assert!((116..=118).contains(&top), "top band peak {top}");
        assert!((222..=224).contains(&bot), "bottom band peak {bot}");
        // horizontal: frequency along x, time along y
        let m = vec![sine(6000.0, 48000, 48000, 0.5)];
        let r = video("showspectrum", "s=256x40:orientation=horizontal:color=green", 48000, &m, Chunk::Whole);
        let v = &r.video[10];
        let bx = (0..256).max_by_key(|&c| px(v, c, 3)[1] as u32).unwrap();
        assert!((63..=65).contains(&bx), "horizontal peak column {bx}");
        assert!(!lit(v, bx, 30));
        // log frequency axis, log amplitude, every colour scheme and window parse
        for c in COLOR_MODES {
            let r = video(
                "showspectrum",
                &format!("s=32x64:color={c}:scale=log:fscale=log:win_func=blackman:saturation=0.5:rotation=0.2:gain=2"),
                48000,
                &m,
                Chunk::Whole,
            );
            assert!(r.video.len() > 10, "{c}");
        }
        for s in ["lin", "sqrt", "cbrt", "log", "4thrt", "5thrt"] {
            video("showspectrum", &format!("s=32x64:scale={s}:start=1000:stop=10000"), 48000, &m, Chunk::Whole);
        }
        assert!(registry().make_filter("showspectrum", "win_func=bogus").is_err());
        assert!(registry().make_filter("showspectrum", "start=5000:stop=100").is_err());
        // silence is black
        let z = vec![vec![0.0f32; 48000]];
        let r = video("showspectrum", "s=32x64", 48000, &z, Chunk::Whole);
        assert!(lit_rows(&r.video[5]).is_empty());
    }

    #[test]
    fn showspectrumpic_picture() {
        // a tone that switches from 1 kHz to 4 kHz half way
        let mut x = sine(1000.0, R, 30000, 0.7);
        x.extend(sine(4000.0, R, 30000, 0.7));
        let r = video("showspectrumpic", "s=100x256", R, &[x.clone()], Chunk::Random(4));
        check_frames(&r, 100, 256, Rational::new(1, 1), 1);
        let v = &r.video[0];
        let peak = |col: usize| {
            (0..256).max_by_key(|&y| px(v, col, y).iter().take(3).map(|b| *b as u32).sum::<u32>()).unwrap()
        };
        // 512 point FFT: 1 kHz -> bin 11.6, 4 kHz -> bin 46.4
        assert!((243..=245).contains(&peak(20)), "{}", peak(20));
        assert!((208..=210).contains(&peak(80)), "{}", peak(80));
        let r =
            video("showspectrumpic", "s=64x64:legend=0:mode=separate:color=viridis", R, &[x.clone(), x], Chunk::Whole);
        assert_eq!(r.video.len(), 1);
        let r = video("showspectrumpic", "s=64x64", R, &[Vec::new()], Chunk::Whole);
        assert_eq!(r.video.len(), 1);
    }

    #[test]
    fn showvolume_bars() {
        let x = vec![vec![0.5f32; R as usize], vec![0.0f32; R as usize]];
        let r = video("showvolume", "", R, &x, Chunk::Random(2));
        // two channels: (20 + 1) * 2 rows
        check_frames(&r, 400, 42, Rational::new(25, 1), 25);
        let v = &r.video[3];
        // the left bar reaches 0.5 * 400 = 200 px; the right channel is silent
        assert!(lit(v, 0, 5) && lit(v, 199, 5) && !lit(v, 200, 5) && !lit(v, 399, 5));
        assert!(!lit(v, 10, 30));
        // default colour: green at the quiet end moving to red
        let a = px(v, 0, 5);
        let b = px(v, 199, 5);
        assert!(a[1] == 255 && a[0] == 0 && b[0] > 120 && b[1] < 135 && a[3] == 255, "{a:?} {b:?}");
        // the bar fades after the sound stops
        let mut y = vec![0.5f32; 8820];
        y.extend(vec![0.0f32; 8820]);
        let r = video("showvolume", "f=0.5:w=100:h=10:b=0:c=0xffffffff", R, &[y], Chunk::Whole);
        check_frames(&r, 100, 10, Rational::new(25, 1), 10);
        assert_eq!(px(&r.video[4], 10, 3)[0], 255);
        assert_eq!(px(&r.video[5], 10, 3)[0], 127);
        assert_eq!(px(&r.video[6], 10, 3)[0], 63);
        // vertical orientation, rms mode, log scale, step, hold line
        let s = vec![sine(1000.0, R, R as usize, 1.0)];
        let r = video("showvolume", "o=v:m=r:w=200:h=30:b=2", R, &s, Chunk::Whole);
        check_frames(&r, 32, 200, Rational::new(25, 1), 25);
        let v = &r.video[2];
        // rms of a sine = 0.707 -> 141 px from the bottom
        assert!(lit(v, 5, 199) && lit(v, 5, 60) && !lit(v, 5, 57));
        video("showvolume", "ds=log:s=2:dm=1:dmc=white:p=0.5:t=0:v=0", R, &s, Chunk::Whole);
        assert!(registry().make_filter("showvolume", "c=bogus(1)").is_err());
        assert!(registry().make_filter("showvolume", "w=10").is_err());
    }

    #[test]
    fn showfreqs_peak_column() {
        // 2048 point FFT, 1024 columns: bin k -> column k; 5 kHz at 48 kHz = bin 213.3
        let x = vec![sine(5000.0, 48000, 48000, 1.0)];
        for mode in ["bar", "line", "dot"] {
            let r = video("showfreqs", &format!("mode={mode}:ascale=lin"), 48000, &x, Chunk::Random(7));
            check_frames(&r, 1024, 512, Rational::new(25, 1), 25);
            let v = &r.video[10];
            let top = |c: usize| (0..512).find(|&y| lit(v, c, y)).unwrap_or(512);
            let best = (0..1024).min_by_key(|&c| top(c)).unwrap();
            assert!((212..=214).contains(&best), "{mode}: peak column {best}");
            assert!(top(best) < 60, "{mode}: full-scale tone is near the top ({})", top(best));
            assert!(top(600) >= 510, "{mode}: far columns are empty");
        }
        // log amplitude: -60 dB tone sits half way up (range is 120 dB)
        let q = vec![sine(5000.0, 48000, 48000, 0.001)];
        let r = video("showfreqs", "s=1024x512", 48000, &q, Chunk::Whole);
        let v = &r.video[10];
        let top = (0..512).find(|&y| lit(v, 213, y)).unwrap();
        assert!((250..=262).contains(&top), "-60 dB at row {top}");
        // other options run
        let st = vec![x[0].clone(), q[0].clone()];
        for a in [
            "cmode=separate:fscale=log:ascale=sqrt:averaging=4",
            "fscale=rlog:ascale=cbrt:averaging=0:win_size=512:win_func=hamming:colors=white|red",
        ] {
            let r = video("showfreqs", a, 48000, &st, Chunk::Whole);
            assert_eq!(r.video.len(), 25);
        }
    }

    #[test]
    fn avectorscope_shapes() {
        let s = sine(500.0, R, R as usize, 0.8);
        let neg: Vec<f32> = s.iter().map(|v| -v).collect();
        // in phase: a vertical line through the centre
        let r = video("avectorscope", "s=200x200", R, &[s.clone(), s.clone()], Chunk::Random(8));
        check_frames(&r, 200, 200, Rational::new(25, 1), 25);
        let v = &r.video[3];
        let cols: Vec<usize> = (0..200).filter(|&x| (0..200).any(|y| lit(v, x, y))).collect();
        assert_eq!(cols, vec![100]);
        let rows = lit_rows(v);
        assert!(rows[0] <= 21 && *rows.last().unwrap() >= 179, "{:?}", (rows[0], rows.last()));
        // out of phase: a horizontal line
        let r = video("avectorscope", "s=200x200", R, &[s.clone(), neg], Chunk::Whole);
        assert_eq!(lit_rows(&r.video[3]), vec![100]);
        // only left: lissajous_xy draws a vertical line (left = y axis)
        let z = vec![0.0f32; R as usize];
        let r = video("avectorscope", "s=200x200:m=lissajous_xy", R, &[s.clone(), z.clone()], Chunk::Whole);
        let v = &r.video[3];
        let cols: Vec<usize> = (0..200).filter(|&x| (0..200).any(|y| lit(v, x, y))).collect();
        assert_eq!(cols, vec![100]);
        // the trace fades away once the input goes silent... to the centre dot
        let mut l = s[..8820].to_vec();
        l.extend(vec![0.0; 3 * 8820]);
        let r = video("avectorscope", "s=100x100:rf=255:gf=255:bf=255", R, &[l.clone(), l], Chunk::Whole);
        assert_eq!(lit_rows(&r.video[12]), vec![50]);
        for a in ["m=polar:draw=line:zoom=2:scale=sqrt", "draw=line:swap=0:mirror=xy:scale=log", "scale=cbrt:mirror=x"]
        {
            let r = video("avectorscope", a, R, &[s.clone(), z.clone()], Chunk::Random(1));
            assert_eq!(r.video.len(), 25);
        }
        // stereo only
        assert!(run_graph("avectorscope", "", &[In { rate: R, planes: &[s], start: 0 }], Chunk::Whole).is_err());
    }

    #[test]
    fn frame_counts_match_ffmpeg() {
        let Some(ff) = ffmpeg_path() else {
            eprintln!("ffmpeg not found: skipping");
            return;
        };
        let x = vec![sine(440.0, R, 2 * R as usize, 0.5), sine(660.0, R, 2 * R as usize, 0.5)];
        let dir = std::env::temp_dir().join(format!("fffmpeg-afilters-vis-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let input = dir.join("in.f32");
        let mut bytes = Vec::new();
        for v in fffmpeg_core::sample::interleave(&x) {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(&input, bytes).unwrap();
        for (name, args) in [
            ("showwaves", "s=64x32:r=25"),
            ("showvolume", "r=10"),
            ("avectorscope", "s=32x32:r=30"),
            ("showfreqs", "s=64x32:r=20"),
        ] {
            let out = std::process::Command::new(&ff)
                .args(["-hide_banner", "-nostdin", "-v", "error", "-f", "f32le", "-ar", "44100", "-ac", "2", "-i"])
                .arg(&input)
                .args(["-filter_complex", &format!("[0:a]{name}={args}[v]"), "-map", "[v]", "-f", "framecrc", "-"])
                .output()
                .unwrap();
            assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
            let theirs = String::from_utf8_lossy(&out.stdout).lines().filter(|l| !l.starts_with('#')).count();
            let ours = video(name, args, R, &x, Chunk::Fixed(1024)).video.len();
            eprintln!("{name}={args}: {ours} frames, ffmpeg {theirs}");
            assert!(ours.abs_diff(theirs) <= 1, "{name}: {ours} frames vs ffmpeg {theirs}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
