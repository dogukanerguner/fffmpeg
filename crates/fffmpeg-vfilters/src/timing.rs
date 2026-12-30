//! Timing filters: fps, setpts, settb, trim, select, framestep, loop, reverse, tpad, thumbnail.
use crate::color::parse_color;
use crate::geom::one_in_one_out;
use crate::util::{self, get};
use fffmpeg_core::expr::Expr;
use fffmpeg_core::{
    rescale, Error, Filter, FilterOutput, Frame, LinkInfo, MediaType, Options, PictureType, PixelFormat, Rational,
    Result, VideoFrame,
};
use rayon::prelude::*;

fn first_input<'a>(inputs: &'a [LinkInfo], what: &str) -> Result<&'a LinkInfo> {
    inputs.first().ok_or_else(|| Error::arg(format!("{what}: missing input")))
}

/// Duration of one frame in `tb` units for a link (at least 1).
fn frame_duration(rate: Rational, tb: Rational) -> i64 {
    let rate = if rate.num > 0 && rate.den > 0 { rate } else { Rational::new(25, 1) };
    if tb.num <= 0 || tb.den <= 0 {
        return 1;
    }
    rescale(1, rate.inv(), tb).max(1)
}

// ------------------------------------------------------------------ fps

#[derive(Clone, Copy, PartialEq, Debug)]
enum Round {
    Zero,
    Inf,
    Down,
    Up,
    Near,
}

fn rescale_rnd(ts: i64, from: Rational, to: Rational, mode: Round) -> i64 {
    if from.den == 0 || to.num == 0 || to.den == 0 || from.num == 0 {
        return ts;
    }
    let mut num = ts as i128 * from.num as i128 * to.den as i128;
    let mut den = from.den as i128 * to.num as i128;
    if den < 0 {
        num = -num;
        den = -den;
    }
    let floor = num.div_euclid(den);
    let exact = num.rem_euclid(den) == 0;
    let r = match mode {
        Round::Down => floor,
        Round::Up => floor + (!exact) as i128,
        Round::Zero => {
            if num >= 0 {
                floor
            } else {
                floor + (!exact) as i128
            }
        }
        Round::Inf => {
            if num >= 0 {
                floor + (!exact) as i128
            } else {
                floor
            }
        }
        Round::Near => {
            // Half away from zero.
            if num >= 0 {
                (num + den / 2).div_euclid(den)
            } else {
                -((-num + den / 2).div_euclid(den))
            }
        }
    };
    r.clamp(i64::MIN as i128, i64::MAX as i128) as i64
}

pub struct Fps {
    rate: Rational,
    round: Round,
    start_us: Option<i64>,
    eof_pass: bool,
    out_tb: Rational,
    prev: Option<(VideoFrame, i64)>,
    next_out: i64,
    started: bool,
    done: bool,
}

pub fn make_fps(o: &Options) -> Result<Box<dyn Filter>> {
    let spec = get(o, &["fps"]).unwrap_or("25");
    let rate = match spec.trim() {
        "source_fps" => Rational::ZERO,
        "ntsc_film" => Rational::new(24000, 1001),
        s => Rational::parse(s)
            .filter(|r| r.num > 0 && r.den > 0)
            .ok_or_else(|| Error::arg(format!("fps: invalid frame rate '{spec}'")))?,
    };
    let round = match get(o, &["round"]).unwrap_or("near") {
        "zero" => Round::Zero,
        "inf" => Round::Inf,
        "down" => Round::Down,
        "up" => Round::Up,
        "near" => Round::Near,
        v => return Err(Error::arg(format!("fps: invalid round '{v}'"))),
    };
    let eof_pass = match get(o, &["eof_action"]).unwrap_or("round") {
        "round" => false,
        "pass" => true,
        v => return Err(Error::arg(format!("fps: invalid eof_action '{v}'"))),
    };
    Ok(Box::new(Fps {
        rate,
        round,
        start_us: util::get_time_us(o, &["start_time"])?,
        eof_pass,
        out_tb: Rational::new(1, 25),
        prev: None,
        next_out: 0,
        started: false,
        done: false,
    }))
}

impl Fps {
    /// The output tick of a timestamp. `start_time` is rounded on both sides, on its own.
    fn tick(&self, pts: i64, tb: Rational, mode: Round) -> i64 {
        let (from, to) = match self.start_us {
            Some(us) => (
                rescale_rnd(us, Rational::MICROS, tb, self.round),
                rescale_rnd(us, Rational::MICROS, self.out_tb, self.round),
            ),
            None => (0, 0),
        };
        rescale_rnd(pts - from, tb, self.out_tb, mode) + to
    }
    /// Output the pending frame for every tick in `next_out..upto` (consumes it).
    fn emit(&mut self, upto: i64, out: &mut FilterOutput) {
        let Some((f, _)) = self.prev.take() else { return };
        // Guard against absurd gaps (broken timestamps) flooding the output.
        let upto = upto.min(self.next_out.saturating_add(100_000));
        let n = (upto - self.next_out).max(0);
        let stamp = |mut c: VideoFrame, pts: i64, tb: Rational| {
            c.pts = Some(pts);
            c.duration = 1;
            c.time_base = tb;
            Frame::Video(c)
        };
        for i in 0..n - 1 {
            out.push((0, stamp(f.clone(), self.next_out + i, self.out_tb)));
        }
        if n > 0 {
            out.push((0, stamp(f, self.next_out + n - 1, self.out_tb)));
        }
        self.next_out += n;
    }
    fn finish(&mut self, out: &mut FilterOutput) {
        if self.done {
            return;
        }
        self.done = true;
        let Some((f, p)) = &self.prev else { return };
        let end = match f.pts {
            Some(pts) if f.duration > 0 => {
                let mode = if self.eof_pass { Round::Up } else { self.round };
                let hold = rescale_rnd(f.hold_us, Rational::MICROS, f.time_base, Round::Near);
                rescale_rnd(pts + f.duration.max(hold), f.time_base, self.out_tb, mode)
            }
            _ => (*p).max(self.next_out) + 1,
        };
        self.emit(end, out);
    }
}

impl Filter for Fps {
    one_in_one_out!();
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let inp = first_input(inputs, "fps")?;
        if self.rate.num == 0 {
            self.rate =
                if inp.frame_rate.num > 0 && inp.frame_rate.den > 0 { inp.frame_rate } else { Rational::new(25, 1) };
        }
        self.out_tb = self.rate.inv();
        self.prev = None;
        self.done = false;
        self.started = false;
        self.next_out = 0;
        let mut out = inp.clone();
        out.frame_rate = self.rate;
        out.time_base = self.out_tb;
        Ok(vec![out])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let f = frame.into_video()?;
        let p = match f.pts {
            Some(pts) => self.tick(pts, f.time_base, self.round),
            None => self.prev.as_ref().map_or(0, |(_, p)| p + 1),
        };
        if !self.started {
            self.started = true;
            // First frame: output starts at its timestamp, or at `start_time`.
            self.next_out = match self.start_us {
                Some(us) => rescale_rnd(us, Rational::MICROS, self.out_tb, self.round),
                None => p,
            };
        } else {
            self.emit(p, out);
        }
        self.prev = Some((f, p));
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

// ------------------------------------------------------------------ setpts

const SETPTS_VARS: &[&str] = &[
    "PTS",
    "N",
    "T",
    "TB",
    "STARTPTS",
    "STARTT",
    "PREV_INPTS",
    "PREV_INT",
    "PREV_OUTPTS",
    "PREV_OUTT",
    "FRAME_RATE",
    "FR",
    "INTERLACED",
    "POS",
    "RTCTIME",
    "RTCSTART",
    "S",
    "SR",
    "NB_CONSUMED_SAMPLES",
    "NB_SAMPLES",
    "T_CHANGE",
];

pub struct SetPts {
    expr: Expr,
    vars: [f64; 21],
    n: u64,
    started: bool,
}

fn now_us() -> f64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_micros() as f64).unwrap_or(0.0)
}

pub fn make_setpts(o: &Options) -> Result<Box<dyn Filter>> {
    let expr = Expr::parse(get(o, &["expr"]).unwrap_or("PTS"), SETPTS_VARS)?;
    Ok(Box::new(SetPts { expr, vars: [f64::NAN; 21], n: 0, started: false }))
}

impl Filter for SetPts {
    one_in_one_out!();
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let inp = first_input(inputs, "setpts")?;
        self.vars = [f64::NAN; 21];
        self.vars[3] = inp.time_base.as_f64();
        let fr = if inp.frame_rate.num > 0 && inp.frame_rate.den > 0 { inp.frame_rate.as_f64() } else { f64::NAN };
        self.vars[10] = fr;
        self.vars[11] = fr;
        self.vars[12] = 0.0;
        self.vars[15] = now_us();
        self.vars[20] = 0.0;
        self.n = 0;
        self.started = false;
        Ok(vec![inp.clone()])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let mut f = frame.into_video()?;
        let tb = f.time_base.as_f64();
        let pts = f.pts.map_or(f64::NAN, |p| p as f64);
        let v = &mut self.vars;
        v[3] = tb;
        if !self.started && f.pts.is_some() {
            v[4] = pts;
            v[5] = pts * tb;
            self.started = true;
        }
        v[0] = pts;
        v[1] = self.n as f64;
        v[2] = pts * tb;
        v[14] = now_us();
        let d = self.expr.eval(v);
        let out_pts = if d.is_nan() { None } else { Some(d.clamp(-9.2e18, 9.2e18) as i64) };
        v[6] = pts;
        v[7] = pts * tb;
        v[8] = out_pts.map_or(f64::NAN, |p| p as f64);
        v[9] = v[8] * tb;
        self.n += 1;
        f.pts = out_pts;
        out.push((0, Frame::Video(f)));
        Ok(())
    }
}

// ------------------------------------------------------------------ settb

pub struct SetTb {
    expr: String,
    tb: Rational,
}

pub fn make_settb(o: &Options) -> Result<Box<dyn Filter>> {
    Ok(Box::new(SetTb { expr: get(o, &["expr", "tb"]).unwrap_or("intb").to_string(), tb: Rational::new(1, 25) }))
}

impl Filter for SetTb {
    one_in_one_out!();
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let inp = first_input(inputs, "settb")?;
        let e = self.expr.trim();
        let simple =
            e.split_once('/').and_then(|(a, b)| Some(Rational::new(a.trim().parse().ok()?, b.trim().parse().ok()?)));
        let tb = match (e, simple) {
            ("AVTB", _) => Rational::MICROS,
            ("intb", _) => inp.time_base,
            (_, Some(r)) => r.reduced(),
            _ => {
                let v = fffmpeg_core::expr::eval_str(
                    e,
                    &[("AVTB", 1e-6), ("intb", inp.time_base.as_f64()), ("sr", inp.sample_rate as f64)],
                )?;
                Rational::from_f64(v, i32::MAX as i64)
            }
        };
        if tb.num <= 0 || tb.den <= 0 {
            return Err(Error::arg(format!("settb: invalid time base '{}'", self.expr)));
        }
        self.tb = tb;
        let mut out = inp.clone();
        out.time_base = tb;
        Ok(vec![out])
    }
    fn push(&mut self, _pad: usize, mut frame: Frame, out: &mut FilterOutput) -> Result<()> {
        frame.rescale_ts(self.tb);
        out.push((0, frame));
        Ok(())
    }
}

// ------------------------------------------------------------------ trim

pub struct Trim {
    start_us: Option<i64>,
    end_us: Option<i64>,
    duration_us: Option<i64>,
    start_pts: Option<i64>,
    end_pts: Option<i64>,
    start_frame: Option<i64>,
    end_frame: Option<i64>,
    nb_frames: i64,
    first_pts_us: Option<i64>,
    eof: bool,
}

pub fn make_trim(o: &Options) -> Result<Box<dyn Filter>> {
    let int = |names: &[&str]| -> Result<Option<i64>> {
        match get(o, names) {
            None => Ok(None),
            Some(_) => Ok(Some(util::get_i64(o, names, 0)?)),
        }
    };
    Ok(Box::new(Trim {
        start_us: util::get_time_us(o, &["start", "starti"])?,
        end_us: util::get_time_us(o, &["end", "endi"])?,
        duration_us: util::get_time_us(o, &["duration", "durationi"])?.filter(|d| *d > 0),
        start_pts: int(&["start_pts"])?,
        end_pts: int(&["end_pts"])?,
        start_frame: int(&["start_frame"])?.filter(|v| *v >= 0),
        end_frame: int(&["end_frame"])?,
        nb_frames: 0,
        first_pts_us: None,
        eof: false,
    }))
}

impl Filter for Trim {
    one_in_one_out!();
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        self.nb_frames = 0;
        self.first_pts_us = None;
        self.eof = false;
        Ok(vec![first_input(inputs, "trim")?.clone()])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        if self.eof {
            return Ok(());
        }
        let f = frame.into_video()?;
        let n = self.nb_frames;
        self.nb_frames += 1;
        let pts = f.pts;
        let us = pts.map(|p| rescale(p, f.time_base, Rational::MICROS));
        if self.start_frame.is_some() || self.start_pts.is_some() || self.start_us.is_some() {
            let mut drop = true;
            if self.start_frame.is_some_and(|s| n >= s) {
                drop = false;
            }
            if let (Some(s), Some(p)) = (self.start_pts, pts) {
                if p >= s {
                    drop = false;
                }
            }
            if let (Some(s), Some(t)) = (self.start_us, us) {
                if t >= s {
                    drop = false;
                }
            }
            if drop {
                return Ok(());
            }
        }
        if self.first_pts_us.is_none() {
            self.first_pts_us = us;
        }
        if self.end_frame.is_some() || self.end_pts.is_some() || self.end_us.is_some() || self.duration_us.is_some() {
            let mut drop = true;
            if self.end_frame.is_some_and(|e| n < e) {
                drop = false;
            }
            if let (Some(e), Some(p)) = (self.end_pts, pts) {
                if p < e {
                    drop = false;
                }
            }
            if let (Some(e), Some(t)) = (self.end_us, us) {
                if t < e {
                    drop = false;
                }
            }
            if let (Some(d), Some(t), Some(first)) = (self.duration_us, us, self.first_pts_us) {
                if t - first < d {
                    drop = false;
                }
            }
            if drop {
                self.eof = true;
                return Ok(());
            }
        }
        out.push((0, Frame::Video(f)));
        Ok(())
    }
    fn is_done(&self) -> bool {
        self.eof
    }
}

// ------------------------------------------------------------------ select

const SELECT_VARS: &[&str] = &[
    "TB",
    "pts",
    "start_pts",
    "prev_pts",
    "prev_selected_pts",
    "t",
    "start_t",
    "prev_t",
    "prev_selected_t",
    "pict_type",
    "I",
    "P",
    "B",
    "S",
    "SI",
    "SP",
    "BI",
    "PICT_TYPE_I",
    "PICT_TYPE_P",
    "PICT_TYPE_B",
    "PICT_TYPE_S",
    "PICT_TYPE_SI",
    "PICT_TYPE_SP",
    "PICT_TYPE_BI",
    "interlace_type",
    "PROGRESSIVE",
    "TOPFIRST",
    "BOTTOMFIRST",
    "n",
    "selected_n",
    "prev_selected_n",
    "key",
    "pos",
    "scene",
    "concatdec_select",
    "ih",
    "iw",
    "consumed_samples_n",
    "samples_n",
    "sample_rate",
];

pub struct Select {
    /// `aselect`: whole audio frames are kept or left out.
    audio: bool,
    expr: Expr,
    outputs: usize,
    uses_scene: bool,
    vars: [f64; 40],
    prev_luma: Vec<u8>,
    prev_dims: (usize, usize),
    prev_mafd: f64,
}

/// Mean absolute difference between two equally sized byte planes.
fn mean_abs_diff(a: &[u8], b: &[u8]) -> f64 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let sad_chunk = |(x, y): (&[u8], &[u8])| -> u64 {
        // Small inner blocks keep the sums in 32 bits and vectorise well.
        x.chunks(4096)
            .zip(y.chunks(4096))
            .map(|(p, q)| p.iter().zip(q).map(|(u, v)| u.abs_diff(*v) as u32).sum::<u32>() as u64)
            .sum()
    };
    let sad: u64 = if n >= 256 * 256 {
        a[..n].par_chunks(64 * 1024).zip(b[..n].par_chunks(64 * 1024)).map(sad_chunk).sum()
    } else {
        sad_chunk((&a[..n], &b[..n]))
    };
    sad as f64 / n as f64
}

/// The visible bytes of plane 0 (for 16-bit formats: the high byte of every sample).
fn luma_bytes(f: &VideoFrame, out: &mut Vec<u8>) {
    out.clear();
    let rb = f.format.plane_row_bytes(0, f.width);
    let rows = f.format.plane_height(0, f.height);
    let Some(p) = f.planes.first() else { return };
    let wide = f.format.bytes_per_sample() == 2;
    for y in 0..rows {
        let Some(row) = p.data.get(y * p.stride..y * p.stride + rb) else { break };
        if wide {
            out.extend(row.chunks_exact(2).map(|c| c[1]));
        } else {
            out.extend_from_slice(row);
        }
    }
}

pub fn make_select(o: &Options) -> Result<Box<dyn Filter>> {
    select(o, false)
}

pub fn make_aselect(o: &Options) -> Result<Box<dyn Filter>> {
    select(o, true)
}

fn select(o: &Options, audio: bool) -> Result<Box<dyn Filter>> {
    let text = get(o, &["expr", "e"]).unwrap_or("1");
    let outputs = util::get_i64(o, &["outputs", "n"], 1)?;
    if !(1..=64).contains(&outputs) {
        return Err(Error::arg("select: outputs must be in 1..64"));
    }
    Ok(Box::new(Select {
        audio,
        expr: Expr::parse(text, SELECT_VARS)?,
        outputs: outputs as usize,
        uses_scene: text.contains("scene"),
        vars: [f64::NAN; 40],
        prev_luma: Vec::new(),
        prev_dims: (0, 0),
        prev_mafd: 0.0,
    }))
}

impl Select {
    fn media(&self) -> MediaType {
        if self.audio {
            MediaType::Audio
        } else {
            MediaType::Video
        }
    }

    /// The output the frame at `pts` goes to, `None` for none of them.
    fn choose(&mut self, pts: Option<i64>, tb: f64) -> Option<usize> {
        let pts = pts.map_or(f64::NAN, |p| p as f64);
        let v = &mut self.vars;
        v[0] = tb;
        v[1] = pts;
        v[5] = pts * tb;
        if v[2].is_nan() {
            v[2] = pts;
            v[6] = pts * tb;
        }
        let res = self.expr.eval(v);
        let selected = if res == 0.0 {
            None
        } else if res.is_nan() || res < 0.0 {
            Some(0)
        } else {
            Some(((res.ceil() as usize).saturating_sub(1)).min(self.outputs - 1))
        };
        v[3] = pts;
        v[7] = pts * tb;
        if selected.is_some() {
            v[4] = pts;
            v[8] = pts * tb;
            v[30] = v[28];
            v[29] += 1.0;
        }
        v[28] += 1.0;
        selected
    }

    /// The expression is asked for every frame ffmpeg would have seen; several of them
    /// may travel in one block here.
    fn push_audio(&mut self, a: fffmpeg_core::AudioFrame, out: &mut FilterOutput) {
        let whole = [a.samples() as u32];
        let known = a.blocks.iter().map(|b| *b as usize).sum::<usize>() == a.samples();
        let blocks = if known { a.blocks.clone() } else { whole.to_vec() };
        let per_sample = Rational::new(1, a.sample_rate.max(1) as i64);
        let mut at = 0usize;
        for n in blocks.into_iter().map(|n| n as usize).filter(|n| *n > 0) {
            let pts = a.pts.map(|t| t + rescale(at as i64, per_sample, a.time_base));
            self.vars[31] = 1.0;
            self.vars[38] = n as f64;
            if let Some(pad) = self.choose(pts, a.time_base.as_f64()) {
                self.vars[37] += n as f64;
                let mut part = fffmpeg_core::AudioFrame::new(a.data.slice(at, n), a.sample_rate);
                part.pts = pts;
                part.time_base = a.time_base;
                part.channel_mask = a.channel_mask;
                part.downmix = a.downmix;
                part.int_gain = a.int_gain;
                part.planar_float = a.planar_float;
                part.metadata = a.metadata.clone();
                out.push((pad, Frame::Audio(part)));
            }
            at += n;
        }
    }

    fn scene_score(&mut self, f: &VideoFrame) -> f64 {
        let mut cur = Vec::with_capacity(self.prev_luma.len());
        luma_bytes(f, &mut cur);
        let mut score = 0.0;
        if self.prev_dims == (f.width, f.height) && self.prev_luma.len() == cur.len() && !cur.is_empty() {
            let mafd = mean_abs_diff(&cur, &self.prev_luma);
            let diff = (mafd - self.prev_mafd).abs();
            score = (mafd.min(diff) / 100.0).clamp(0.0, 1.0);
            self.prev_mafd = mafd;
        }
        self.prev_luma = cur;
        self.prev_dims = (f.width, f.height);
        score
    }
}

impl Filter for Select {
    fn inputs(&self) -> Vec<MediaType> {
        vec![self.media()]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![self.media(); self.outputs]
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let inp = first_input(inputs, "select")?;
        let v = &mut self.vars;
        *v = [f64::NAN; 40];
        v[0] = inp.time_base.as_f64();
        for (i, val) in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0].into_iter().enumerate() {
            v[10 + i] = val;
            v[17 + i] = val;
        }
        v[24] = 0.0;
        v[25] = 0.0;
        v[26] = 1.0;
        v[27] = 2.0;
        v[28] = 0.0;
        v[29] = 0.0;
        v[33] = 0.0;
        v[34] = f64::NAN;
        v[35] = inp.height as f64;
        v[36] = inp.width as f64;
        if self.audio {
            v[37] = 0.0;
            v[39] = inp.sample_rate as f64;
        }
        self.prev_luma.clear();
        self.prev_mafd = 0.0;
        Ok(vec![inp.clone(); self.outputs])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        if let Frame::Audio(a) = frame {
            self.push_audio(a, out);
            return Ok(());
        }
        let mut f = frame.into_video()?;
        let scene = if self.uses_scene { self.scene_score(&f) } else { 0.0 };
        if self.uses_scene {
            fffmpeg_core::frame::meta_set(&mut f.metadata, "lavfi.scene_score", format!("{scene:.6}"));
        }
        let v = &mut self.vars;
        v[9] = match f.pict_type {
            PictureType::I => 1.0,
            PictureType::P => 2.0,
            PictureType::B => 3.0,
            PictureType::S => 4.0,
            PictureType::Unknown => 0.0,
        };
        v[31] = f.key as u8 as f64;
        v[33] = scene;
        let selected = self.choose(f.pts, f.time_base.as_f64());
        if let Some(pad) = selected {
            out.push((pad, Frame::Video(f)));
        }
        Ok(())
    }
}

// ------------------------------------------------------------------ framestep

pub struct FrameStep {
    step: u64,
    n: u64,
}

pub fn make_framestep(o: &Options) -> Result<Box<dyn Filter>> {
    let step = util::get_i64(o, &["step"], 1)?;
    if step < 1 {
        return Err(Error::arg("framestep: step must be at least 1"));
    }
    Ok(Box::new(FrameStep { step: step as u64, n: 0 }))
}

impl Filter for FrameStep {
    one_in_one_out!();
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let inp = first_input(inputs, "framestep")?;
        self.n = 0;
        let mut out = inp.clone();
        if inp.frame_rate.num > 0 {
            out.frame_rate = Rational::new(inp.frame_rate.num, inp.frame_rate.den * self.step as i64).reduced();
        }
        Ok(vec![out])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        if self.n % self.step == 0 {
            out.push((0, frame));
        }
        self.n += 1;
        Ok(())
    }
}

// ------------------------------------------------------------------ loop

/// Upper bound on buffered frames (protects against absurd `size` values).
const MAX_LOOP_FRAMES: i64 = 32767;

pub struct Loop {
    loops: i64,
    size: i64,
    start: i64,
    n: i64,
    frame_dur: i64,
    buf: Vec<VideoFrame>,
    /// Duration of one pass over the buffer, in the frames' time base.
    span: i64,
    /// Offset added to frames after the looped section.
    shift: i64,
    looped: bool,
    /// Infinite looping state for `pull`: (completed passes, next index).
    cursor: (i64, usize),
}

pub fn make_loop(o: &Options) -> Result<Box<dyn Filter>> {
    let loops = util::get_i64(o, &["loop"], 0)?;
    let size = util::get_i64(o, &["size"], 0)?;
    let start = util::get_i64(o, &["start"], 0)?;
    if !(0..=MAX_LOOP_FRAMES).contains(&size) {
        return Err(Error::arg(format!("loop: size must be in 0..{MAX_LOOP_FRAMES}")));
    }
    if start < 0 || loops < -1 {
        return Err(Error::arg("loop: invalid start or loop count"));
    }
    // Measured on ffmpeg 8.1: for start > 0 the looped section begins one frame
    // before `start` (start=2,size=4 repeats source frames 1..=4; start=1 equals
    // start=0).
    let start = (start - 1).max(0);
    Ok(Box::new(Loop {
        loops,
        size,
        start,
        n: 0,
        frame_dur: 1,
        buf: Vec::new(),
        span: 0,
        shift: 0,
        looped: false,
        cursor: (1, 0),
    }))
}

impl Loop {
    fn replay(&self, pass: i64, i: usize) -> VideoFrame {
        let mut c = self.buf[i].clone();
        c.pts = c.pts.map(|p| p + pass * self.span);
        c
    }
    /// The buffer is complete: emit every finite repetition.
    fn run_loops(&mut self, out: &mut FilterOutput) {
        if self.looped || self.buf.is_empty() {
            self.looped = true;
            return;
        }
        self.looped = true;
        let first = self.buf[0].pts.unwrap_or(0);
        let last = self.buf.last().unwrap();
        let last_dur = if last.duration > 0 {
            last.duration
        } else if self.buf.len() >= 2 {
            (last.pts.unwrap_or(0) - self.buf[self.buf.len() - 2].pts.unwrap_or(0)).max(1)
        } else {
            self.frame_dur
        };
        self.span = (last.pts.unwrap_or(0) + last_dur - first).max(1);
        if self.loops > 0 {
            for pass in 1..=self.loops {
                for i in 0..self.buf.len() {
                    out.push((0, Frame::Video(self.replay(pass, i))));
                }
            }
            self.shift = self.loops * self.span;
            self.buf.clear();
        }
    }
}

impl Filter for Loop {
    one_in_one_out!();
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let inp = first_input(inputs, "loop")?;
        self.frame_dur = frame_duration(inp.frame_rate, inp.time_base);
        self.n = 0;
        self.buf.clear();
        self.shift = 0;
        self.looped = false;
        self.cursor = (1, 0);
        Ok(vec![inp.clone()])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let mut f = frame.into_video()?;
        let n = self.n;
        self.n += 1;
        if self.loops == 0 || self.size == 0 || n < self.start {
            out.push((0, Frame::Video(f)));
            return Ok(());
        }
        if n < self.start + self.size {
            self.buf.push(f.clone());
            out.push((0, Frame::Video(f)));
            if n + 1 == self.start + self.size {
                self.run_loops(out);
            }
            return Ok(());
        }
        if self.loops < 0 {
            // Infinite loop: the rest of the input is never reached.
            return Ok(());
        }
        f.pts = f.pts.map(|p| p + self.shift);
        out.push((0, Frame::Video(f)));
        Ok(())
    }
    fn input_eof(&mut self, _pad: usize, out: &mut FilterOutput) -> Result<()> {
        // Fewer than `size` frames arrived: loop what there is.
        self.run_loops(out);
        Ok(())
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        self.run_loops(out);
        Ok(())
    }
    fn has_tail(&self) -> bool {
        self.loops < 0 && self.looped && !self.buf.is_empty()
    }
    /// Infinite loops (`loop=-1`) cannot be emitted from `push`; once the looped section
    /// is buffered the pipeline can keep pulling repetitions from here.
    fn pull(&mut self, out: &mut FilterOutput) -> Result<()> {
        if self.loops >= 0 || !self.looped || self.buf.is_empty() {
            return Err(Error::Eof);
        }
        let (pass, i) = self.cursor;
        out.push((0, Frame::Video(self.replay(pass, i))));
        self.cursor = if i + 1 == self.buf.len() { (pass + 1, 0) } else { (pass, i + 1) };
        Ok(())
    }
}

// ------------------------------------------------------------------ reverse

pub struct Reverse {
    buf: Vec<VideoFrame>,
}

pub fn make_reverse(_o: &Options) -> Result<Box<dyn Filter>> {
    Ok(Box::new(Reverse { buf: Vec::new() }))
}

impl Reverse {
    fn drain(&mut self, out: &mut FilterOutput) {
        let n = self.buf.len();
        if n == 0 {
            return;
        }
        // Frames come out in reverse order but keep the original (ascending) timestamps.
        let times: Vec<(Option<i64>, i64)> = self.buf.iter().map(|f| (f.pts, f.duration)).collect();
        for (i, mut f) in std::mem::take(&mut self.buf).into_iter().rev().enumerate() {
            f.pts = times[i].0;
            f.duration = times[i].1;
            out.push((0, Frame::Video(f)));
        }
    }
}

impl Filter for Reverse {
    one_in_one_out!();
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        self.buf.clear();
        Ok(vec![first_input(inputs, "reverse")?.clone()])
    }
    fn push(&mut self, _pad: usize, frame: Frame, _out: &mut FilterOutput) -> Result<()> {
        self.buf.push(frame.into_video()?);
        Ok(())
    }
    fn input_eof(&mut self, _pad: usize, out: &mut FilterOutput) -> Result<()> {
        self.drain(out);
        Ok(())
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        self.drain(out);
        Ok(())
    }
}

// ------------------------------------------------------------------ tpad

pub struct Tpad {
    start: i64,
    stop: i64,
    start_clone: bool,
    stop_clone: bool,
    start_dur_us: Option<i64>,
    stop_dur_us: Option<i64>,
    rgba: [u8; 4],
    frame_dur: i64,
    started: bool,
    finished: bool,
    shift: i64,
    /// Last frame seen (pixels kept only when needed for cloning).
    last: Option<VideoFrame>,
    /// Infinite stop padding: next index for `pull`.
    stop_idx: i64,
}

pub fn make_tpad(o: &Options) -> Result<Box<dyn Filter>> {
    let mode = |key: &str| -> Result<bool> {
        match get(o, &[key]).unwrap_or("add") {
            "add" | "0" => Ok(false),
            "clone" | "1" => Ok(true),
            v => Err(Error::arg(format!("tpad: invalid {key} '{v}'"))),
        }
    };
    let start = util::get_i64(o, &["start"], 0)?;
    let stop = util::get_i64(o, &["stop"], 0)?;
    if start < 0 || stop < -1 || start > 1_000_000 || stop > 1_000_000 {
        return Err(Error::arg("tpad: invalid start/stop frame count"));
    }
    Ok(Box::new(Tpad {
        start,
        stop,
        start_clone: mode("start_mode")?,
        stop_clone: mode("stop_mode")?,
        start_dur_us: util::get_time_us(o, &["start_duration"])?,
        stop_dur_us: util::get_time_us(o, &["stop_duration"])?,
        rgba: parse_color(get(o, &["color"]).unwrap_or("black"))?,
        frame_dur: 1,
        started: false,
        finished: false,
        shift: 0,
        last: None,
        stop_idx: 0,
    }))
}

impl Tpad {
    fn pad_frame(&self, template: &VideoFrame, clone: bool) -> VideoFrame {
        if clone {
            return template.clone();
        }
        let mut f = VideoFrame::new(template.format, template.width, template.height);
        f.copy_props(template);
        f.color = template.color;
        if util::byte_formats().contains(&f.format) {
            let fill = util::fill_color(f.format, &f.color, self.rgba);
            util::fill_frame(&mut f, &fill);
        } else {
            f.fill_black();
        }
        f
    }
    fn stop_frame(&self, i: i64) -> Option<VideoFrame> {
        let last = self.last.as_ref()?;
        let mut f = self.pad_frame(last, self.stop_clone);
        f.pts = Some(last.pts.unwrap_or(0) + (i + 1) * self.frame_dur);
        f.duration = self.frame_dur;
        Some(f)
    }
    fn finish(&mut self, out: &mut FilterOutput) {
        if self.finished {
            return;
        }
        self.finished = true;
        for i in 0..self.stop.max(0) {
            if let Some(f) = self.stop_frame(i) {
                out.push((0, Frame::Video(f)));
            }
        }
        self.stop_idx = self.stop.max(0);
    }
}

impl Filter for Tpad {
    one_in_one_out!();
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let inp = first_input(inputs, "tpad")?;
        self.frame_dur = frame_duration(inp.frame_rate, inp.time_base);
        let per_us = |us: i64| -> i64 {
            let d = rescale(self.frame_dur, inp.time_base, Rational::MICROS).max(1);
            (us + d - 1) / d
        };
        if let Some(us) = self.start_dur_us.filter(|u| *u > 0) {
            self.start = per_us(us);
        }
        if let Some(us) = self.stop_dur_us.filter(|u| *u > 0) {
            self.stop = per_us(us);
        }
        self.started = false;
        self.finished = false;
        self.shift = self.start * self.frame_dur;
        self.last = None;
        Ok(vec![inp.clone()])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let mut f = frame.into_video()?;
        if !self.started {
            self.started = true;
            let base = f.pts.unwrap_or(0);
            if self.start > 0 {
                let template = self.pad_frame(&f, self.start_clone);
                for i in 0..self.start {
                    let mut p = template.clone();
                    p.pts = Some(base + i * self.frame_dur);
                    p.duration = self.frame_dur;
                    out.push((0, Frame::Video(p)));
                }
            }
        }
        f.pts = f.pts.map(|p| p + self.shift);
        if self.stop != 0 {
            if self.stop_clone {
                self.last = Some(f.clone());
            } else {
                // Only the properties are needed to build colour frames.
                let mut props = VideoFrame::new(f.format, 0, 0);
                props.copy_props(&f);
                props.color = f.color;
                props.width = f.width;
                props.height = f.height;
                self.last = Some(props);
            }
        }
        out.push((0, Frame::Video(f)));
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
    /// `stop=-1` pads forever: after the input ended, repetitions are available here.
    fn pull(&mut self, out: &mut FilterOutput) -> Result<()> {
        if self.stop >= 0 || !self.finished {
            return Err(Error::Eof);
        }
        let f = self.stop_frame(self.stop_idx).ok_or(Error::Eof)?;
        self.stop_idx += 1;
        out.push((0, Frame::Video(f)));
        Ok(())
    }
}

// ------------------------------------------------------------------ thumbnail

pub struct Thumbnail {
    n: usize,
    batch: Vec<(VideoFrame, Vec<u32>)>,
}

pub fn make_thumbnail(o: &Options) -> Result<Box<dyn Filter>> {
    let n = util::get_i64(o, &["n"], 100)?;
    if !(2..=100_000).contains(&n) {
        return Err(Error::arg("thumbnail: n must be at least 2"));
    }
    fffmpeg_core::flog::verbose("thumbnail", &format!("batch size: {n} frames"));
    Ok(Box::new(Thumbnail { n: n as usize, batch: Vec::new() }))
}

/// Histogram of a frame the way ffmpeg's thumbnail builds it: one set of bins per colour
/// component (R, G, B of packed RGB; every plane of planar formats, alpha included), with
/// 256 bins each: of deeper samples the highest eight bits count.
fn histogram(f: &VideoFrame) -> Vec<u32> {
    let d = f.format.desc();
    let down = (d.depth as u32).clamp(8, 16) - 8;
    let nbins = 256;
    if d.kind == fffmpeg_core::PixelKind::PackedRgb && d.depth == 8 {
        let bpp = f.format.plane_row_bytes(0, 1).max(3);
        // Byte offsets of R, G, B inside a pixel.
        let off: [usize; 3] = match f.format {
            PixelFormat::Bgr24 | PixelFormat::Bgra => [2, 1, 0],
            PixelFormat::Argb => [1, 2, 3],
            PixelFormat::Abgr => [3, 2, 1],
            _ => [0, 1, 2],
        };
        let mut h = vec![0u32; 256 * 3];
        let Some(pl) = f.planes.first() else { return h };
        let rb = f.width * bpp;
        for y in 0..f.height {
            let Some(row) = pl.data.get(y * pl.stride..y * pl.stride + rb) else { break };
            for px in row.chunks_exact(bpp) {
                h[px[off[0]] as usize] += 1;
                h[256 + px[off[1]] as usize] += 1;
                h[512 + px[off[2]] as usize] += 1;
            }
        }
        return h;
    }
    let planes = if f.format == PixelFormat::Pal8 { 1 } else { (d.planes as usize).min(f.planes.len()) };
    let wide = f.format.bytes_per_sample() == 2;
    let mut h = vec![0u32; nbins * planes.max(1)];
    for p in 0..planes {
        let rb = f.format.plane_row_bytes(p, f.width);
        let rows = f.format.plane_height(p, f.height);
        let pl = &f.planes[p];
        let bins = &mut h[p * nbins..(p + 1) * nbins];
        for y in 0..rows {
            let Some(row) = pl.data.get(y * pl.stride..y * pl.stride + rb) else { break };
            if wide {
                for c in row.chunks_exact(2) {
                    bins[(u16::from_le_bytes([c[0], c[1]]) >> down) as usize & (nbins - 1)] += 1;
                }
            } else {
                for &b in row {
                    bins[b as usize] += 1;
                }
            }
        }
    }
    h
}

impl Thumbnail {
    fn pick(&mut self, out: &mut FilterOutput) {
        if self.batch.is_empty() {
            return;
        }
        let bins = self.batch[0].1.len();
        let mut avg = vec![0f64; bins];
        for (_, h) in &self.batch {
            for (a, &v) in avg.iter_mut().zip(h) {
                *a += v as f64;
            }
        }
        let n = self.batch.len() as f64;
        avg.iter_mut().for_each(|a| *a /= n);
        let mut best = (0usize, f64::INFINITY);
        for (i, (_, h)) in self.batch.iter().enumerate() {
            let err: f64 = h.iter().zip(&avg).map(|(&v, a)| (v as f64 - a) * (v as f64 - a)).sum();
            if err < best.1 {
                best = (i, err);
            }
        }
        let set = self.batch.len();
        let (f, _) = self.batch.swap_remove(best.0);
        self.batch.clear();
        let t = f.pts.map_or(f64::NAN, |p| p as f64 * f.time_base.as_f64());
        fffmpeg_core::flog::info(
            "thumbnail",
            &format!("frame id #{} (pts_time={t:.6}) selected from a set of {set} images", best.0),
        );
        out.push((0, Frame::Video(f)));
    }
}

impl Filter for Thumbnail {
    one_in_one_out!();
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let inp = first_input(inputs, "thumbnail")?;
        self.batch.clear();
        // Like ffmpeg, the output link keeps the input frame rate (the selected frames
        // keep their timestamps).
        Ok(vec![inp.clone()])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let f = frame.into_video()?;
        let h = histogram(&f);
        if self.batch.first().is_some_and(|(_, h0)| h0.len() != h.len()) {
            self.pick(out);
        }
        self.batch.push((f, h));
        if self.batch.len() >= self.n {
            self.pick(out);
        }
        Ok(())
    }
    fn input_eof(&mut self, _pad: usize, out: &mut FilterOutput) -> Result<()> {
        self.pick(out);
        Ok(())
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        self.pick(out);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    fn seq(n: i64) -> Vec<VideoFrame> {
        (0..n).map(|i| gray(&[&[i as u8, 0], &[0, 0]], i)).collect()
    }
    fn ids(frames: &[VideoFrame]) -> Vec<u8> {
        frames.iter().map(|f| f.planes[0].data[0]).collect()
    }

    #[test]
    fn fps_duplicates_and_drops() {
        // 25 -> 50: every frame twice.
        let (li, out) = run1("fps", "50", &seq(4));
        assert_eq!(li.frame_rate, Rational::new(50, 1));
        assert_eq!(li.time_base, Rational::new(1, 50));
        assert_eq!(ids(&out), vec![0, 0, 1, 1, 2, 2, 3, 3]);
        assert_eq!(pts_of(&out), (0..8).collect::<Vec<_>>());
        assert!(out.iter().all(|f| f.time_base == Rational::new(1, 50)));
        // 25 -> 12.5: every other frame.
        let (_, out) = run1("fps", "fps=25/2", &seq(8));
        assert_eq!(out.len(), 4);
        assert_eq!(pts_of(&out), vec![0, 1, 2, 3]);
        // Same rate: identity.
        let (_, out) = run1("fps", "25", &seq(5));
        assert_eq!(ids(&out), vec![0, 1, 2, 3, 4]);
        assert_eq!(pts_of(&out), vec![0, 1, 2, 3, 4]);
        // NTSC name and a gap in the input are filled with duplicates.
        let mut frames = seq(3);
        frames[2].pts = Some(5);
        let (_, out) = run1("fps", "25", &frames);
        assert_eq!(ids(&out), vec![0, 1, 1, 1, 1, 2]);
        let (li, _) = run1("fps", "ntsc", &seq(2));
        assert_eq!(li.frame_rate, Rational::new(30000, 1001));
        assert!(reg().make_filter("fps", "0").is_err());
    }

    #[test]
    fn fps_rounding_and_start_time() {
        // 25 fps input at pts 0,1,2 -> 10 fps: times 0, 0.04, 0.08 -> 0, 0.4, 0.8 ticks.
        let (_, near) = run1("fps", "10:round=near", &seq(3));
        assert_eq!(pts_of(&near), vec![0]);
        let (_, down) = run1("fps", "10:round=down", &seq(3));
        assert_eq!(pts_of(&down), vec![0]);
        let (_, up) = run1("fps", "fps=10:round=up", &seq(3));
        assert_eq!(pts_of(&up), vec![0, 1]);
        // start_time pads the beginning with the first frame.
        let mut frames = seq(3);
        for f in frames.iter_mut() {
            f.pts = Some(f.pts.unwrap() + 2);
        }
        let (_, out) = run1("fps", "25:start_time=0", &frames);
        assert_eq!(ids(&out), vec![0, 0, 0, 1, 2]);
        assert_eq!(pts_of(&out), vec![0, 1, 2, 3, 4]);
        assert_eq!(rescale_rnd(-3, Rational::new(1, 2), Rational::new(1, 1), Round::Zero), -1);
        assert_eq!(rescale_rnd(-3, Rational::new(1, 2), Rational::new(1, 1), Round::Inf), -2);
        assert_eq!(rescale_rnd(-3, Rational::new(1, 2), Rational::new(1, 1), Round::Down), -2);
        assert_eq!(rescale_rnd(-3, Rational::new(1, 2), Rational::new(1, 1), Round::Up), -1);
        assert_eq!(rescale_rnd(3, Rational::new(1, 2), Rational::new(1, 1), Round::Near), 2);
    }

    #[test]
    fn setpts_expressions() {
        let frames = seq(4);
        let (_, out) = run1("setpts", "PTS*2", &frames);
        assert_eq!(pts_of(&out), vec![0, 2, 4, 6]);
        let (_, out) = run1("setpts", "expr=PTS-STARTPTS+100", &frames[1..]);
        assert_eq!(pts_of(&out), vec![100, 101, 102]);
        let (_, out) = run1("setpts", "N/(25*TB)", &frames);
        assert_eq!(pts_of(&out), vec![0, 1, 2, 3]);
        let (_, out) = run1("setpts", "N/(FRAME_RATE*TB)+T*0", &frames);
        assert_eq!(pts_of(&out), vec![0, 1, 2, 3]);
        let (_, out) = run1("setpts", "if(isnan(PREV_INPTS),0,PREV_OUTPTS+3)", &frames);
        assert_eq!(pts_of(&out), vec![0, 3, 6, 9]);
        let (_, out) = run1("setpts", "0.5*PTS", &frames);
        assert_eq!(pts_of(&out), vec![0, 0, 1, 1]);
        let (_, out) = run1("setpts", "", &frames);
        assert_eq!(pts_of(&out), vec![0, 1, 2, 3]);
        assert!(reg().make_filter("setpts", "BOGUS+1").is_err());
    }

    #[test]
    fn settb_rescales() {
        let (li, out) = run1("settb", "1/1000", &seq(3));
        assert_eq!(li.time_base, Rational::new(1, 1000));
        assert_eq!(pts_of(&out), vec![0, 40, 80]);
        assert_eq!(out[0].time_base, Rational::new(1, 1000));
        assert_eq!(out[0].duration, 40);
        let (li, _) = run1("settb", "AVTB", &seq(1));
        assert_eq!(li.time_base, Rational::MICROS);
        let (li, _) = run1("settb", "expr=intb/2", &seq(1));
        assert_eq!(li.time_base, Rational::new(1, 50));
        let (li, out) = run1("settb", "", &seq(2));
        assert_eq!(li.time_base, Rational::new(1, 25));
        assert_eq!(pts_of(&out), vec![0, 1]);
    }

    #[test]
    fn trim_variants() {
        let frames = seq(10);
        let (_, out) = run1("trim", "start_frame=2:end_frame=5", &frames);
        assert_eq!(ids(&out), vec![2, 3, 4]);
        let (_, out) = run1("trim", "start=0.2:end=0.32", &frames);
        assert_eq!(ids(&out), vec![5, 6, 7]);
        let (_, out) = run1("trim", "0.2:0.32", &frames);
        assert_eq!(ids(&out), vec![5, 6, 7]);
        let (_, out) = run1("trim", "duration=0.1", &frames);
        assert_eq!(ids(&out), vec![0, 1, 2]);
        let (_, out) = run1("trim", "start=0.2:duration=0.08", &frames);
        assert_eq!(ids(&out), vec![5, 6]);
        let (_, out) = run1("trim", "start_pts=7", &frames);
        assert_eq!(ids(&out), vec![7, 8, 9]);
        let (_, out) = run1("trim", "end_pts=2", &frames);
        assert_eq!(ids(&out), vec![0, 1]);
        let (_, out) = run1("trim", "", &frames);
        assert_eq!(out.len(), 10);
        // Timestamps are untouched (use setpts=PTS-STARTPTS to rebase).
        let (_, out) = run1("trim", "start_frame=4", &frames);
        assert_eq!(pts_of(&out), vec![4, 5, 6, 7, 8, 9]);
        // is_done turns true once the end is passed.
        let mut f = reg().make_filter("trim", "end_frame=2").unwrap();
        f.configure(&[link_of(&frames[0])]).unwrap();
        let mut o = Vec::new();
        for fr in &frames[..2] {
            f.push(0, Frame::Video(fr.clone()), &mut o).unwrap();
            assert!(!f.is_done());
        }
        f.push(0, Frame::Video(frames[2].clone()), &mut o).unwrap();
        assert!(f.is_done());
        assert_eq!(o.len(), 2);
    }

    #[test]
    fn select_expressions() {
        let mut frames = seq(10);
        for (i, f) in frames.iter_mut().enumerate() {
            f.key = i % 5 == 0;
            f.pict_type = if i % 5 == 0 { PictureType::I } else { PictureType::P };
        }
        let (_, out) = run1("select", "not(mod(n,3))", &frames);
        assert_eq!(ids(&out), vec![0, 3, 6, 9]);
        let (_, out) = run1("select", "eq(pict_type,I)", &frames);
        assert_eq!(ids(&out), vec![0, 5]);
        let (_, out) = run1("select", "eq(pict_type,PICT_TYPE_P)*key+key", &frames);
        assert_eq!(ids(&out), vec![0, 5]);
        let (_, out) = run1("select", "gte(t,0.2)*lt(pts,8)", &frames);
        assert_eq!(ids(&out), vec![5, 6, 7]);
        let (_, out) = run1("select", "expr=between(n,2,4)", &frames);
        assert_eq!(ids(&out), vec![2, 3, 4]);
        // selected_n counts the frames selected so far; prev_selected_n the index of the last one.
        let (_, out) = run1("select", "lt(selected_n,3)", &frames);
        assert_eq!(ids(&out), vec![0, 1, 2]);
        let (_, out) = run1("select", "isnan(prev_selected_n)+gte(n-prev_selected_n,4)", &frames);
        assert_eq!(ids(&out), vec![0, 4, 8]);
        let (_, out) = run1("select", "", &frames);
        assert_eq!(out.len(), 10);
        // Several outputs: the value picks the pad.
        let mut f = reg().make_filter("select", "mod(n,2)+1:outputs=2").unwrap();
        assert_eq!(f.outputs().len(), 2);
        let (links, out) =
            run_filter(&mut f, &[link_of(&frames[0])], vec![frames.iter().cloned().map(Frame::Video).collect()]);
        assert_eq!(links.len(), 2);
        assert_eq!(out.iter().map(|(p, _)| *p).collect::<Vec<_>>(), vec![0, 1, 0, 1, 0, 1, 0, 1, 0, 1]);
    }

    #[test]
    fn select_scene_detection() {
        // Three dark frames, then a cut to bright frames.
        let mk = |v: u8, pts: i64| {
            let mut f = flat(PixelFormat::Yuv420p, 64, 64, [0, 0, 0, 255]);
            f.planes[0].data.fill(v);
            f.pts = Some(pts);
            f
        };
        let frames = vec![mk(20, 0), mk(21, 1), mk(20, 2), mk(200, 3), mk(201, 4), mk(200, 5)];
        let (_, out) = run1("select", "gt(scene,0.4)", &frames);
        assert_eq!(pts_of(&out), vec![3]);
        assert!((mean_abs_diff(&[0, 10, 20], &[10, 0, 25]) - 25.0 / 3.0).abs() < 1e-9);
        let a = vec![7u8; 300_000];
        let b = vec![9u8; 300_000];
        assert_eq!(mean_abs_diff(&a, &b), 2.0);
    }

    #[test]
    fn framestep_keeps_every_nth() {
        let (li, out) = run1("framestep", "3", &seq(10));
        assert_eq!(ids(&out), vec![0, 3, 6, 9]);
        assert_eq!(li.frame_rate, Rational::new(25, 3));
        let (_, out) = run1("framestep", "", &seq(3));
        assert_eq!(out.len(), 3);
        assert!(reg().make_filter("framestep", "0").is_err());
    }

    #[test]
    fn loop_repeats_segment() {
        // ffmpeg starts the looped section one frame before `start` (start > 0).
        let (_, out) = run1("loop", "loop=2:size=2:start=2", &seq(5));
        assert_eq!(ids(&out), vec![0, 1, 2, 1, 2, 1, 2, 3, 4]);
        assert_eq!(pts_of(&out), vec![0, 1, 2, 3, 4, 5, 6, 7, 8]);
        let (_, out) = run1("loop", "loop=1:size=2:start=1", &seq(4));
        assert_eq!(ids(&out), vec![0, 1, 0, 1, 2, 3]);
        let (_, out) = run1("loop", "1:3", &seq(3));
        assert_eq!(ids(&out), vec![0, 1, 2, 0, 1, 2]);
        assert_eq!(pts_of(&out), vec![0, 1, 2, 3, 4, 5]);
        // Input shorter than `size`: loop what arrived.
        let (_, out) = run1("loop", "loop=1:size=10", &seq(2));
        assert_eq!(ids(&out), vec![0, 1, 0, 1]);
        let (_, out) = run1("loop", "", &seq(3));
        assert_eq!(ids(&out), vec![0, 1, 2]);
        // Infinite loop: repetitions are pulled.
        let mut f = reg().make_filter("loop", "loop=-1:size=1").unwrap();
        let frames = seq(2);
        f.configure(&[link_of(&frames[0])]).unwrap();
        let mut o = Vec::new();
        f.push(0, Frame::Video(frames[0].clone()), &mut o).unwrap();
        for _ in 0..3 {
            f.pull(&mut o).unwrap();
        }
        assert_eq!(o.iter().map(|(_, f)| f.pts().unwrap()).collect::<Vec<_>>(), vec![0, 1, 2, 3]);
    }

    #[test]
    fn reverse_keeps_timestamps_ascending() {
        let (_, out) = run1("reverse", "", &seq(4));
        assert_eq!(ids(&out), vec![3, 2, 1, 0]);
        assert_eq!(pts_of(&out), vec![0, 1, 2, 3]);
    }

    #[test]
    fn tpad_adds_frames() {
        let frames: Vec<VideoFrame> = (0..2).map(|i| gray(&[&[100 + i as u8, 100]], i)).collect();
        let (_, out) = run1("tpad", "start=2:stop=1:color=white", &frames);
        assert_eq!(ids(&out), vec![255, 255, 100, 101, 255]);
        assert_eq!(pts_of(&out), vec![0, 1, 2, 3, 4]);
        let (_, out) = run1("tpad", "start=1:stop=2:start_mode=clone:stop_mode=clone", &frames);
        assert_eq!(ids(&out), vec![100, 100, 101, 101, 101]);
        assert_eq!(pts_of(&out), vec![0, 1, 2, 3, 4]);
        let (_, out) = run1("tpad", "start_duration=0.1:stop_duration=0.04", &frames);
        assert_eq!(ids(&out), vec![0, 0, 0, 100, 101, 0]);
        let (_, out) = run1("tpad", "", &frames);
        assert_eq!(ids(&out), vec![100, 101]);
        let mut f = reg().make_filter("tpad", "stop=-1:stop_mode=clone").unwrap();
        f.configure(&[link_of(&frames[0])]).unwrap();
        let mut o = Vec::new();
        f.push(0, Frame::Video(frames[0].clone()), &mut o).unwrap();
        assert!(f.pull(&mut o).is_err());
        f.input_eof(0, &mut o).unwrap();
        f.pull(&mut o).unwrap();
        f.pull(&mut o).unwrap();
        assert_eq!(o.iter().map(|(_, f)| f.pts().unwrap()).collect::<Vec<_>>(), vec![0, 1, 2]);
    }

    #[test]
    fn thumbnail_picks_most_representative() {
        // Frames 0, 1, 3 are alike; frame 2 is an outlier. The pick is one of the typical ones.
        let mk = |v: u8, pts: i64| {
            let mut f = VideoFrame::new(PixelFormat::Gray8, 8, 8);
            f.planes[0].data.fill(v);
            f.pts = Some(pts);
            f
        };
        let frames = vec![mk(50, 0), mk(50, 1), mk(250, 2), mk(50, 3), mk(7, 4), mk(7, 5)];
        let (_, out) = run1("thumbnail", "4", &frames);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].planes[0].data[0], 50);
        assert_eq!(out[1].planes[0].data[0], 7);
        assert!(reg().make_filter("thumbnail", "1").is_err());
    }
}
