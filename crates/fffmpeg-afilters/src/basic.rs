//! Plumbing and timing filters: `anull`, `acopy`, `asplit`, `volume`, `atrim`, `asetpts`,
//! `asetrate`, `asettb`, `apad`, `adelay`, `aloop`, `areverse`, `asetnsamples`.
use crate::util::{
    audio_frame, audio_inputs, db_to_lin, desc, into_f32, planes, planes_mut, pts_in_samples, split_list, take_planes,
    Ctx, Dsp, Fifo, FrameDsp, O,
};
use fffmpeg_core::expr::Expr;
use fffmpeg_core::{
    rescale, AudioData, AudioFrame, Error, Filter, FilterOutput, Frame, LinkInfo, MediaType, Options, Rational,
    Registry, Result, SampleFormat,
};

/// Emit `data` as frames of at most `max` samples starting at `pts` (in samples).
fn emit_chunked(mut data: Vec<Vec<f32>>, rate: u32, pts: i64, max: usize, out: &mut FilterOutput) {
    let n = data.first().map_or(0, |c| c.len());
    if n == 0 {
        return;
    }
    if n <= max {
        out.push((0, audio_frame(data, rate, Some(pts))));
        return;
    }
    let mut pos = 0;
    while pos < n {
        let len = max.min(n - pos);
        let ch: Vec<Vec<f32>> = data.iter_mut().map(|c| c[pos..pos + len].to_vec()).collect();
        out.push((0, audio_frame(ch, rate, Some(pts + pos as i64))));
        pos += len;
    }
}

// ---------------------------------------------------------------------------------------
// anull / acopy / asplit
// ---------------------------------------------------------------------------------------

/// `anull` / `acopy`: the frames pass as they are, in whatever sample format they
/// have (ffmpeg does not convert there either).
struct ANull;

impl Filter for ANull {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn takes_any_sample_format(&self) -> bool {
        true
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        Ok(vec![audio_inputs(inputs, 1, "anull")?])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        out.push((0, frame));
        Ok(())
    }
}

struct ASplit {
    n: usize,
}

impl Filter for ASplit {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio; self.n]
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let i = audio_inputs(inputs, 1, "asplit")?;
        Ok(vec![i; self.n])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        for pad in 0..self.n.saturating_sub(1) {
            out.push((pad, frame.clone()));
        }
        if self.n > 0 {
            out.push((self.n - 1, frame));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// volume
// ---------------------------------------------------------------------------------------

/// Replace ffmpeg's `<number>dB` literals (`-6dB`, `3.5dB`) by plain linear numbers so
/// that the core expression parser can evaluate the rest.
pub fn expand_db_literals(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = String::with_capacity(s.len() + 16);
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        let starts_number = c.is_ascii_digit() || (c == b'.' && b.get(i + 1).map_or(false, |d| d.is_ascii_digit()));
        let prev_ident = i > 0 && (b[i - 1].is_ascii_alphanumeric() || b[i - 1] == b'_' || b[i - 1] == b'.');
        if starts_number && !prev_ident {
            let mut j = i;
            while j < b.len() && (b[j].is_ascii_digit() || b[j] == b'.') {
                j += 1;
            }
            if j < b.len() && (b[j] == b'e' || b[j] == b'E') {
                let mut k = j + 1;
                if k < b.len() && (b[k] == b'+' || b[k] == b'-') {
                    k += 1;
                }
                if k < b.len() && b[k].is_ascii_digit() {
                    while k < b.len() && b[k].is_ascii_digit() {
                        k += 1;
                    }
                    j = k;
                }
            }
            let is_db = b.get(j) == Some(&b'd')
                && b.get(j + 1) == Some(&b'B')
                && !b.get(j + 2).map_or(false, |x| x.is_ascii_alphanumeric() || *x == b'_');
            if is_db {
                if let Ok(v) = s[i..j].parse::<f64>() {
                    // A sign directly in front belongs to the dB value unless it is a
                    // binary operator (i.e. follows an operand).
                    let trimmed = out.trim_end();
                    let mut neg = false;
                    if trimmed.ends_with('-') {
                        let before = trimmed[..trimmed.len() - 1].trim_end();
                        let binary = before
                            .chars()
                            .last()
                            .map_or(false, |p| p.is_ascii_alphanumeric() || p == ')' || p == '_' || p == '.');
                        if !binary {
                            neg = true;
                            let keep = trimmed.len() - 1;
                            out.truncate(keep);
                        }
                    }
                    let lin = db_to_lin(if neg { -v } else { v });
                    out.push_str(&format!("{lin:e}"));
                    i = j + 2;
                    continue;
                }
            }
            out.push_str(&s[i..j]);
            i = j;
            continue;
        }
        out.push(c as char);
        i += 1;
    }
    out
}

const VOLUME_VARS: [&str; 12] = [
    "n",
    "nb_channels",
    "nb_consumed_samples",
    "nb_samples",
    "pos",
    "pts",
    "sample_rate",
    "startpts",
    "startt",
    "t",
    "tb",
    "volume",
];

struct Volume {
    expr: Expr,
    per_frame: bool,
    gain: f64,
    channels: usize,
    frames: f64,
    start: Option<(f64, f64)>,
    precision: Precision,
}

/// `volume=precision=`: 8-bit fixed point on integer samples, `f32` or `f64`.
#[derive(Clone, Copy, PartialEq)]
enum Precision {
    Fixed,
    Float,
    Double,
}

fn parse_volume_expr(s: &str) -> Result<Expr> {
    Expr::parse(&expand_db_literals(s), &VOLUME_VARS)
}

fn make_volume(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let e = parse_volume_expr(&o.string(&["volume"], "1.0"))?;
    let per_frame = o.choice(&["eval"], &["once", "frame"], 0)? == 1;
    let precision = match o.choice(&["precision"], &["fixed", "float", "double"], 1)? {
        0 => Precision::Fixed,
        2 => Precision::Double,
        _ => Precision::Float,
    };
    crate::util::native(Volume { expr: e, per_frame, gain: 1.0, channels: 0, frames: 0.0, start: None, precision })
}

impl Volume {
    fn eval(&self, vals: &[f64; 12]) -> f64 {
        self.expr.eval(vals)
    }
}

impl FrameDsp for Volume {
    fn setup(&mut self, rate: u32, channels: usize) -> Result<()> {
        self.channels = channels;
        let nan = f64::NAN;
        let v =
            self.eval(&[nan, channels as f64, 0.0, nan, nan, nan, rate as f64, nan, nan, nan, 1.0 / rate as f64, nan]);
        if v.is_nan() {
            if !self.per_frame {
                return Err(Error::arg("volume: the expression is not constant; use eval=frame"));
            }
            self.gain = 0.0;
        } else {
            self.gain = v;
        }
        Ok(())
    }
    fn run(&mut self, a: &mut AudioFrame, ctx: &Ctx) {
        let n = a.samples();
        if self.per_frame {
            let pts = ctx.pts.map_or(f64::NAN, |p| p as f64);
            let t = if ctx.pts.is_some() { ctx.t } else { f64::NAN };
            let (sp, st) = *self.start.get_or_insert((pts, t));
            let v = self.eval(&[
                self.frames,
                self.channels as f64,
                ctx.pos as f64,
                n as f64,
                f64::NAN,
                pts,
                ctx.rate as f64,
                sp,
                st,
                t,
                ctx.tb.as_f64(),
                self.gain,
            ]);
            self.gain = if v.is_nan() { 0.0 } else { v };
        }
        self.frames += 1.0;
        // the sample format ffmpeg negotiates for the chosen precision
        let want = match (self.precision, a.data.format()) {
            (Precision::Float, _) => SampleFormat::F32,
            (Precision::Double, _) => SampleFormat::F64,
            (Precision::Fixed, SampleFormat::S32) => SampleFormat::S32,
            (Precision::Fixed, _) => SampleFormat::S16,
        };
        if a.data.format() != want {
            a.data = a.data.convert_swr_blocks(want, &a.blocks, a.planar_float);
        }
        match &mut a.data {
            AudioData::F32(ch) => {
                if self.gain != 1.0 {
                    let g = self.gain as f32;
                    for c in ch.iter_mut() {
                        for v in c.iter_mut() {
                            *v *= g;
                        }
                    }
                }
            }
            AudioData::F64(ch) => {
                if self.gain != 1.0 {
                    let g = self.gain;
                    for c in ch.iter_mut() {
                        for v in c.iter_mut() {
                            *v *= g;
                        }
                    }
                }
            }
            // fixed point: the gain in 1/256 steps, rounded half up, saturated
            AudioData::S16(ch) => {
                let g = (self.gain * 256.0 + 0.5) as i64;
                if g != 256 {
                    for c in ch.iter_mut() {
                        for v in c.iter_mut() {
                            *v = ((*v as i64 * g + 128) >> 8).clamp(i16::MIN as i64, i16::MAX as i64) as i16;
                        }
                    }
                }
            }
            AudioData::S32(ch) => {
                let g = (self.gain * 256.0 + 0.5) as i64;
                if g != 256 {
                    for c in ch.iter_mut() {
                        for v in c.iter_mut() {
                            *v = ((*v as i64 * g + 128) >> 8).clamp(i32::MIN as i64, i32::MAX as i64) as i32;
                        }
                    }
                }
            }
            AudioData::U8(_) => {}
        }
    }
    fn command(&mut self, name: &str, arg: &str) -> Result<()> {
        if name != "volume" {
            return Err(Error::unsupported(format!("volume: unknown command '{name}'")));
        }
        let e = parse_volume_expr(arg)?;
        let nan = f64::NAN;
        let v = e.eval(&[self.frames, self.channels as f64, nan, nan, nan, nan, nan, nan, nan, nan, nan, self.gain]);
        if v.is_nan() && !self.per_frame {
            return Err(Error::arg("volume: the expression is not constant; use eval=frame"));
        }
        if !v.is_nan() {
            self.gain = v;
        }
        self.expr = e;
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// atrim
// ---------------------------------------------------------------------------------------

struct ATrim {
    start_us: Option<i64>,
    end_us: Option<i64>,
    duration_us: Option<i64>,
    start_pts: Option<i64>,
    end_pts: Option<i64>,
    start_sample: Option<i64>,
    end_sample: Option<i64>,
    rate: u32,
    /// Conditions in samples, resolved at configure time.
    s_pts: Option<i64>,
    e_pts: Option<i64>,
    dur: Option<i64>,
    seen: i64,
    next_pts: i64,
    first_kept: Option<i64>,
    done: bool,
}

fn make_atrim(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let opt_i = |names: &[&str]| -> Result<Option<i64>> {
        match o.raw(names) {
            Some(_) => Ok(Some(o.int(names, 0)?)),
            None => Ok(None),
        }
    };
    let t = ATrim {
        start_us: o.micros(&["start", "starti"])?,
        end_us: o.micros(&["end", "endi"])?,
        duration_us: o.micros(&["duration", "durationi"])?.filter(|d| *d > 0),
        start_pts: opt_i(&["start_pts"])?,
        end_pts: opt_i(&["end_pts"])?,
        start_sample: opt_i(&["start_sample"])?.filter(|v| *v >= 0),
        end_sample: opt_i(&["end_sample"])?,
        rate: 0,
        s_pts: None,
        e_pts: None,
        dur: None,
        seen: 0,
        next_pts: 0,
        first_kept: None,
        done: false,
    };
    Ok(Box::new(t))
}

impl Filter for ATrim {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let i = audio_inputs(inputs, 1, "atrim")?;
        self.rate = i.sample_rate;
        let tb = Rational::new(1, self.rate as i64);
        let us = |v: i64| rescale(v, Rational::MICROS, tb);
        // start / start_pts: the earlier one wins; end / end_pts: the later one wins.
        self.s_pts = [self.start_us.map(us), self.start_pts].into_iter().flatten().min();
        self.e_pts = [self.end_us.map(us), self.end_pts].into_iter().flatten().max();
        self.dur = self.duration_us.map(us);
        Ok(vec![i])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let mut a = into_f32(frame)?;
        let n = a.samples() as i64;
        let pts = pts_in_samples(&a).unwrap_or(self.next_pts);
        self.next_pts = pts + n;
        let seen = self.seen;
        self.seen += n;
        if self.done || n == 0 {
            return Ok(());
        }
        // First kept index: earliest of the start conditions.
        let start = if self.start_sample.is_none() && self.s_pts.is_none() {
            0
        } else {
            let a1 = self.start_sample.map(|s| s - seen);
            let a2 = self.s_pts.map(|s| s - pts);
            [a1, a2].into_iter().flatten().min().unwrap_or(0).max(0)
        };
        if start >= n {
            return Ok(());
        }
        if self.first_kept.is_none() {
            self.first_kept = Some(pts + start);
        }
        // End (exclusive): latest of the end conditions.
        let has_end = self.end_sample.is_some() || self.e_pts.is_some() || self.dur.is_some();
        let end = if !has_end {
            n
        } else {
            let e1 = self.end_sample.map(|e| e - seen);
            let e2 = self.e_pts.map(|e| e - pts);
            let e3 = self.dur.map(|d| self.first_kept.unwrap_or(pts) + d - pts);
            [e1, e2, e3].into_iter().flatten().max().unwrap_or(n).min(n)
        };
        if end < n {
            self.done = true;
        }
        if end <= start {
            return Ok(());
        }
        if start > 0 || end < n {
            let (s, e) = (start as usize, end as usize);
            for c in planes_mut(&mut a).iter_mut() {
                c.truncate(e);
                c.drain(..s);
            }
            if let Some(p) = a.pts {
                a.pts = Some(p + rescale(start, Rational::new(1, self.rate as i64), a.time_base));
            }
        }
        out.push((0, Frame::Audio(a)));
        Ok(())
    }
    fn is_done(&self) -> bool {
        self.done
    }
}

// ---------------------------------------------------------------------------------------
// asetpts / asetrate / asettb
// ---------------------------------------------------------------------------------------

const SETPTS_VARS: [&str; 21] = [
    "N",
    "NB_CONSUMED_SAMPLES",
    "NB_SAMPLES",
    "S",
    "SAMPLE_RATE",
    "SR",
    "STARTPTS",
    "STARTT",
    "PTS",
    "T",
    "TB",
    "PREV_INPTS",
    "PREV_INT",
    "PREV_OUTPTS",
    "PREV_OUTT",
    "POS",
    "RTCTIME",
    "RTCSTART",
    "FRAME_RATE",
    "FR",
    "T_CHANGE",
];

struct ASetPts {
    expr: Expr,
    rate: u32,
    consumed: i64,
    start: Option<(f64, f64)>,
    prev_in: (f64, f64),
    prev_out: (f64, f64),
    rtc_start: f64,
}

fn rtc_now() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_micros() as f64)
}

fn make_asetpts(o: &Options) -> Result<Box<dyn Filter>> {
    let e = Expr::parse(&O(o).string(&["expr"], "PTS"), &SETPTS_VARS)?;
    Ok(Box::new(ASetPts {
        expr: e,
        rate: 0,
        consumed: 0,
        start: None,
        prev_in: (f64::NAN, f64::NAN),
        prev_out: (f64::NAN, f64::NAN),
        rtc_start: rtc_now(),
    }))
}

impl Filter for ASetPts {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let i = audio_inputs(inputs, 1, "asetpts")?;
        self.rate = i.sample_rate;
        Ok(vec![i])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let mut a = into_f32(frame)?;
        let n = a.samples();
        let tb = a.time_base.as_f64();
        let pts = a.pts.map_or(f64::NAN, |p| p as f64);
        let t = pts * tb;
        let (sp, st) = *self.start.get_or_insert((pts, t));
        let vals = [
            self.consumed as f64,
            self.consumed as f64,
            n as f64,
            n as f64,
            self.rate as f64,
            self.rate as f64,
            sp,
            st,
            pts,
            t,
            tb,
            self.prev_in.0,
            self.prev_in.1,
            self.prev_out.0,
            self.prev_out.1,
            f64::NAN,
            rtc_now(),
            self.rtc_start,
            f64::NAN,
            f64::NAN,
            st,
        ];
        let v = self.expr.eval(&vals);
        self.prev_in = (pts, t);
        a.pts = if v.is_finite() { Some(v.round_ties_even() as i64) } else { None };
        self.prev_out = (a.pts.map_or(f64::NAN, |p| p as f64), a.pts.map_or(f64::NAN, |p| p as f64 * tb));
        self.consumed += n as i64;
        out.push((0, Frame::Audio(a)));
        Ok(())
    }
}

struct ASetRate {
    rate: u32,
    counter: i64,
}

impl Filter for ASetRate {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let i = audio_inputs(inputs, 1, "asetrate")?;
        Ok(vec![LinkInfo::audio(self.rate, i.channels)])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let mut a = into_f32(frame)?;
        // The sample index stays the same; only the clock it is counted against changes.
        let idx = pts_in_samples(&a).unwrap_or(self.counter);
        self.counter = idx + a.samples() as i64;
        a.sample_rate = self.rate;
        a.time_base = Rational::new(1, self.rate as i64);
        a.pts = Some(idx);
        out.push((0, Frame::Audio(a)));
        Ok(())
    }
}

struct ASetTb {
    expr: Expr,
    tb: Rational,
}

impl Filter for ASetTb {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let i = audio_inputs(inputs, 1, "asettb")?;
        let v = self.expr.eval(&[1e-6, i.time_base.as_f64(), i.sample_rate as f64]);
        if !(v.is_finite() && v > 0.0) {
            return Err(Error::arg(format!("asettb: invalid time base {v}")));
        }
        let tb = Rational::from_f64(v, i32::MAX as i64);
        if !tb.is_valid() {
            return Err(Error::arg(format!("asettb: invalid time base {v}")));
        }
        self.tb = tb;
        let mut o = i;
        o.time_base = tb;
        Ok(vec![o])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let mut f = Frame::Audio(into_f32(frame)?);
        f.rescale_ts(self.tb);
        out.push((0, f));
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// apad
// ---------------------------------------------------------------------------------------

/// `apad`: appends silence at the end of the stream.
///
/// With neither `pad_len`/`pad_dur` nor `whole_len`/`whole_dur` the padding is endless
/// (to be cut by `-shortest` or `-t`): the filter then reports a tail and the graph
/// pulls silence from it for as long as something consumes it.
struct APad {
    packet: usize,
    pad_len: Option<i64>,
    whole_len: Option<i64>,
    pad_dur: Option<f64>,
    whole_dur: Option<f64>,
    rate: u32,
    channels: usize,
    total: i64,
    next: i64,
    done: bool,
}

impl Filter for APad {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let i = audio_inputs(inputs, 1, "apad")?;
        self.rate = i.sample_rate;
        self.channels = i.channels as usize;
        if let Some(d) = self.pad_dur.filter(|d| *d >= 0.0) {
            self.pad_len = Some((d * self.rate as f64).round() as i64);
        }
        if let Some(d) = self.whole_dur.filter(|d| *d >= 0.0) {
            self.whole_len = Some((d * self.rate as f64).round() as i64);
        }
        Ok(vec![i])
    }
    /// Without a length the padding never ends (`-shortest` or `-t` stops it).
    fn has_tail(&self) -> bool {
        self.pad_len.is_none() && self.whole_len.is_none()
    }
    fn pull(&mut self, out: &mut FilterOutput) -> Result<()> {
        if !self.has_tail() {
            return Err(Error::Eof);
        }
        let n = self.packet.max(1);
        out.push((0, audio_frame(vec![vec![0.0; n]; self.channels], self.rate, Some(self.next))));
        self.next += n as i64;
        Ok(())
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let a = into_f32(frame)?;
        let n = a.samples() as i64;
        self.total += n;
        self.next = pts_in_samples(&a).unwrap_or(self.next) + n;
        out.push((0, Frame::Audio(a)));
        Ok(())
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        if self.done {
            return Ok(());
        }
        self.done = true;
        let mut left = match (self.pad_len, self.whole_len) {
            (Some(p), _) => p,
            (None, Some(w)) => (w - self.total).max(0),
            (None, None) => 0,
        };
        // Refuse absurd requests instead of exhausting memory frame by frame.
        left = left.min(self.rate as i64 * 86_400 * 7);
        let packet = self.packet.max(1) as i64;
        while left > 0 {
            let n = left.min(packet);
            out.push((0, audio_frame(vec![vec![0.0; n as usize]; self.channels], self.rate, Some(self.next))));
            self.next += n;
            left -= n;
        }
        Ok(())
    }
}

fn make_apad(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let opt = |names: &[&str]| -> Result<Option<i64>> {
        Ok(match o.raw(names) {
            Some(_) => Some(o.int(names, -1)?).filter(|v| *v >= 0),
            None => None,
        })
    };
    Ok(Box::new(APad {
        packet: o.int_in(&["packet_size"], 4096, 0, i32::MAX as i64)? as usize,
        pad_len: opt(&["pad_len"])?,
        whole_len: opt(&["whole_len"])?,
        pad_dur: o.secs(&["pad_dur"])?,
        whole_dur: o.secs(&["whole_dur"])?,
        rate: 0,
        channels: 0,
        total: 0,
        next: 0,
        done: false,
    }))
}

// ---------------------------------------------------------------------------------------
// adelay
// ---------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
enum DelaySpec {
    Ms(f64),
    Samples(i64),
    Secs(f64),
}

struct ADelay {
    specs: Vec<DelaySpec>,
    all: bool,
    delays: Vec<usize>,
    /// Leading zeros not yet emitted, per channel.
    lead: Vec<usize>,
    /// Real samples waiting behind the leading zeros, per channel.
    queue: Vec<Vec<f32>>,
    max: usize,
}

fn make_adelay(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let mut specs = Vec::new();
    for d in split_list(&o.string(&["delays"], ""), ',') {
        let bad = || Error::arg(format!("adelay: invalid delay '{d}'"));
        let s = if let Some(v) = d.strip_suffix('S') {
            DelaySpec::Samples(v.trim().parse::<f64>().map_err(|_| bad())?.round() as i64)
        } else if let Some(v) = d.strip_suffix('s') {
            DelaySpec::Secs(v.trim().parse().map_err(|_| bad())?)
        } else {
            DelaySpec::Ms(d.parse().map_err(|_| bad())?)
        };
        let neg = match s {
            DelaySpec::Ms(v) | DelaySpec::Secs(v) => v < 0.0 || !v.is_finite(),
            DelaySpec::Samples(v) => v < 0,
        };
        if neg {
            return Err(bad());
        }
        specs.push(s);
    }
    crate::util::simple(ADelay {
        specs,
        all: o.flag(&["all"], false),
        delays: Vec::new(),
        lead: Vec::new(),
        queue: Vec::new(),
        max: 0,
    })
}

impl Dsp for ADelay {
    fn setup(&mut self, rate: u32, channels: usize) -> Result<()> {
        let conv = |s: DelaySpec| -> usize {
            let v = match s {
                DelaySpec::Ms(ms) => (ms * rate as f64 / 1000.0).floor(),
                DelaySpec::Secs(sec) => (sec * rate as f64).floor(),
                DelaySpec::Samples(n) => n as f64,
            };
            v.clamp(0.0, 4e9) as usize
        };
        self.delays = (0..channels)
            .map(|c| match self.specs.get(c) {
                Some(s) => conv(*s),
                None if self.all => self.specs.last().map_or(0, |s| conv(*s)),
                None => 0,
            })
            .collect();
        self.max = self.delays.iter().copied().max().unwrap_or(0);
        self.lead = self.delays.clone();
        self.queue = vec![Vec::new(); channels];
        Ok(())
    }
    fn run(&mut self, ch: &mut [Vec<f32>], _ctx: &Ctx) {
        for (c, x) in ch.iter_mut().enumerate() {
            if self.delays[c] == 0 {
                continue;
            }
            let n = x.len();
            let q = &mut self.queue[c];
            // out = zeros(lead) ++ queue ++ x, truncated to n; the rest stays queued.
            let z = self.lead[c].min(n);
            self.lead[c] -= z;
            if z == n {
                q.extend_from_slice(x);
                x.fill(0.0);
                continue;
            }
            q.extend_from_slice(x);
            x[..z].fill(0.0);
            let take = n - z;
            x[z..].copy_from_slice(&q[..take]);
            q.drain(..take);
        }
    }
    fn tail(&mut self) -> Vec<Vec<f32>> {
        if self.max == 0 {
            return Vec::new();
        }
        let max = self.max;
        (0..self.delays.len())
            .map(|c| {
                let mut v = vec![0.0f32; self.lead[c].min(max)];
                v.extend_from_slice(&self.queue[c]);
                v.resize(max, 0.0);
                v
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------------------
// aloop
// ---------------------------------------------------------------------------------------

/// `aloop`: repeats the samples `[start, start+size)` `loop` more times.
///
/// `loop=-1` (infinite): the loop region replaces the remainder of the stream, and
/// after the input has ended the graph keeps pulling repetitions (see `has_tail`).
struct ALoop {
    loops: i64,
    size: usize,
    start: i64,
    time: Option<f64>,
    rate: u32,
    channels: usize,
    seen: i64,
    buf: Fifo,
    looped: bool,
    cursor: usize,
    first_pts: Option<i64>,
    emitted: i64,
}

impl ALoop {
    fn emit(&mut self, data: Vec<Vec<f32>>, out: &mut FilterOutput) {
        let n = data.first().map_or(0, |c| c.len()) as i64;
        let pts = self.first_pts.unwrap_or(0) + self.emitted;
        self.emitted += n;
        emit_chunked(data, self.rate, pts, 1 << 16, out);
    }
    fn play_loops(&mut self, out: &mut FilterOutput) {
        if self.looped {
            return;
        }
        self.looped = true;
        let n = self.buf.len();
        if n == 0 {
            return;
        }
        for _ in 0..self.loops.max(0) {
            let data: Vec<Vec<f32>> = (0..self.channels).map(|c| self.buf.chan(c).to_vec()).collect();
            self.emit(data, out);
        }
    }
}

impl Filter for ALoop {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let i = audio_inputs(inputs, 1, "aloop")?;
        self.rate = i.sample_rate;
        self.channels = i.channels as usize;
        if let Some(t) = self.time {
            self.start = (t * self.rate as f64).round() as i64;
        }
        self.start = self.start.max(0);
        self.buf = Fifo::new(self.channels);
        Ok(vec![i])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let a = into_f32(frame)?;
        if self.first_pts.is_none() {
            self.first_pts = Some(pts_in_samples(&a).unwrap_or(0));
        }
        let n = a.samples();
        if self.loops == 0 || self.size == 0 {
            let data = take_planes(a);
            self.emit(data, out);
            return Ok(());
        }
        let p = planes(&a);
        let begin = self.seen;
        self.seen += n as i64;
        let (ls, le) = (self.start, self.start + self.size as i64);
        // part before / inside the loop region: passes through (and is recorded)
        let pre_end = ((le - begin).clamp(0, n as i64)) as usize;
        if pre_end > 0 {
            let rec_from = ((ls - begin).clamp(0, pre_end as i64)) as usize;
            if rec_from < pre_end {
                let rec: Vec<Vec<f32>> = p.iter().map(|c| c[rec_from..pre_end].to_vec()).collect();
                self.buf.push(&rec);
            }
            self.emit(p.iter().map(|c| c[..pre_end].to_vec()).collect(), out);
        }
        if self.seen >= le {
            self.play_loops(out);
            let rest = n - pre_end;
            if rest > 0 {
                if self.loops < 0 {
                    // infinite: keep cycling the loop instead of the remaining input
                    let len = self.buf.len();
                    if len > 0 {
                        let cur = self.cursor;
                        let data: Vec<Vec<f32>> = (0..self.channels)
                            .map(|c| (0..rest).map(|k| self.buf.chan(c)[(cur + k) % len]).collect())
                            .collect();
                        self.cursor = (cur + rest) % len;
                        self.emit(data, out);
                    }
                } else {
                    self.emit(p.iter().map(|c| c[pre_end..].to_vec()).collect(), out);
                }
            }
        }
        Ok(())
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        // Stream ended inside the loop region: loop what we have.
        if self.loops != 0 && self.size != 0 {
            self.play_loops(out);
        }
        Ok(())
    }
    fn has_tail(&self) -> bool {
        self.loops < 0 && self.size > 0 && self.buf.len() > 0
    }
    fn pull(&mut self, out: &mut FilterOutput) -> Result<()> {
        let len = self.buf.len();
        if !self.has_tail() || len == 0 {
            return Err(Error::Eof);
        }
        let n = 4096;
        let cur = self.cursor;
        let data: Vec<Vec<f32>> =
            (0..self.channels).map(|c| (0..n).map(|k| self.buf.chan(c)[(cur + k) % len]).collect()).collect();
        self.cursor = (cur + n) % len;
        self.emit(data, out);
        Ok(())
    }
}

fn make_aloop(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    Ok(Box::new(ALoop {
        loops: o.int_in(&["loop"], 0, -1, i32::MAX as i64)?,
        size: o.int_in(&["size"], 0, 0, i32::MAX as i64)? as usize,
        start: o.int_in(&["start"], 0, -1, i64::MAX)?,
        time: o.secs(&["time"])?,
        rate: 0,
        channels: 0,
        seen: 0,
        buf: Fifo::new(0),
        looped: false,
        cursor: 0,
        first_pts: None,
        emitted: 0,
    }))
}

// ---------------------------------------------------------------------------------------
// areverse
// ---------------------------------------------------------------------------------------

struct AReverse {
    rate: u32,
    data: Vec<Vec<f32>>,
    first_pts: Option<i64>,
    done: bool,
}

impl Filter for AReverse {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let i = audio_inputs(inputs, 1, "areverse")?;
        self.rate = i.sample_rate;
        self.data = vec![Vec::new(); i.channels as usize];
        Ok(vec![i])
    }
    fn push(&mut self, _pad: usize, frame: Frame, _out: &mut FilterOutput) -> Result<()> {
        let a = into_f32(frame)?;
        if self.first_pts.is_none() {
            self.first_pts = Some(pts_in_samples(&a).unwrap_or(0));
        }
        for (d, s) in self.data.iter_mut().zip(planes(&a)) {
            d.extend_from_slice(s);
        }
        Ok(())
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        if self.done {
            return Ok(());
        }
        self.done = true;
        let mut data = std::mem::take(&mut self.data);
        for c in &mut data {
            c.reverse();
        }
        emit_chunked(data, self.rate, self.first_pts.unwrap_or(0), 1 << 16, out);
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// asetnsamples
// ---------------------------------------------------------------------------------------

struct ASetNSamples {
    n: usize,
    pad: bool,
    rate: u32,
    fifo: Fifo,
    first_pts: Option<i64>,
    emitted: i64,
    done: bool,
}

impl Filter for ASetNSamples {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let i = audio_inputs(inputs, 1, "asetnsamples")?;
        self.rate = i.sample_rate;
        self.fifo = Fifo::new(i.channels as usize);
        Ok(vec![i])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let a = into_f32(frame)?;
        if self.first_pts.is_none() {
            self.first_pts = Some(pts_in_samples(&a).unwrap_or(0));
        }
        self.fifo.push(planes(&a));
        while self.fifo.len() >= self.n {
            let d = self.fifo.pop(self.n);
            out.push((0, audio_frame(d, self.rate, Some(self.first_pts.unwrap_or(0) + self.emitted))));
            self.emitted += self.n as i64;
        }
        Ok(())
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        if self.done {
            return Ok(());
        }
        self.done = true;
        let left = self.fifo.len();
        if left > 0 {
            let mut d = self.fifo.pop(left);
            if self.pad {
                for c in &mut d {
                    c.resize(self.n, 0.0);
                }
            }
            out.push((0, audio_frame(d, self.rate, Some(self.first_pts.unwrap_or(0) + self.emitted))));
        }
        Ok(())
    }
}

pub fn register(reg: &mut Registry) {
    reg.add_filter(desc("anull", "Pass the source unchanged to the output.", "A->A", &[], |_| Ok(Box::new(ANull))));
    reg.add_filter(desc("acopy", "Copy the input audio unchanged to the output.", "A->A", &[], |_| {
        Ok(Box::new(ANull))
    }));
    reg.add_filter(desc("asplit", "Pass on the audio input to N audio outputs.", "A->N", &["outputs"], |o| {
        Ok(Box::new(ASplit { n: O(o).int_in(&["outputs"], 2, 1, 1024)? as usize }))
    }));
    reg.add_filter(desc("volume", "Change input volume.", "A->A", &["volume", "precision"], make_volume));
    reg.add_filter(desc(
        "atrim",
        "Pick one continuous section from the input, drop the rest.",
        "A->A",
        &["start", "end", "start_pts", "end_pts", "duration", "start_sample", "end_sample"],
        make_atrim,
    ));
    reg.add_filter(desc("asetpts", "Set PTS for the output audio frame.", "A->A", &["expr"], make_asetpts));
    reg.add_filter(desc(
        "asetrate",
        "Change the sample rate without altering the data.",
        "A->A",
        &["sample_rate"],
        |o| Ok(Box::new(ASetRate { rate: O(o).rate(&["sample_rate", "r"], 44100)?, counter: 0 })),
    ));
    reg.add_filter(desc("asettb", "Set timebase for the audio output link.", "A->A", &["expr"], |o| {
        Ok(Box::new(ASetTb {
            expr: Expr::parse(&O(o).string(&["expr", "tb"], "intb"), &["AVTB", "intb", "sr"])?,
            tb: Rational::new(1, 1),
        }))
    }));
    reg.add_filter(desc(
        "apad",
        "Pad audio with silence.",
        "A->A",
        &["packet_size", "pad_len", "whole_len", "pad_dur", "whole_dur"],
        make_apad,
    ));
    reg.add_filter(desc("adelay", "Delay one or more audio channels.", "A->A", &["delays", "all"], make_adelay));
    reg.add_filter(desc("aloop", "Loop audio samples.", "A->A", &["loop", "size", "start", "time"], make_aloop));
    reg.add_filter(desc("areverse", "Reverse an audio clip.", "A->A", &[], |_| {
        Ok(Box::new(AReverse { rate: 0, data: Vec::new(), first_pts: None, done: false }))
    }));
    reg.add_filter(desc(
        "asetnsamples",
        "Set the number of samples for each output audio frame.",
        "A->A",
        &["nb_out_samples", "pad"],
        |o| {
            let o = O(o);
            Ok(Box::new(ASetNSamples {
                n: o.int_in(&["nb_out_samples", "n"], 1024, 1, i32::MAX as i64)? as usize,
                pad: o.flag(&["pad", "p"], true),
                rate: 0,
                fifo: Fifo::new(0),
                first_pts: None,
                emitted: 0,
                done: false,
            }))
        },
    ));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    fn stereo(n: usize) -> Vec<Vec<f32>> {
        vec![noise(1, n, 0.7), noise(2, n, 0.7)]
    }

    #[test]
    fn identities_are_bit_exact() {
        let x = stereo(9000);
        for (name, args) in [
            ("anull", ""),
            ("acopy", ""),
            ("volume", "1.0"),
            ("volume", "0dB"),
            ("atrim", ""),
            ("asetpts", "PTS"),
            ("apad", "pad_len=0"),
            ("adelay", "0|0"),
            ("aloop", "loop=0:size=100"),
            ("asettb", "intb"),
            ("asetrate", "48000"),
        ] {
            let r = run_chunk_invariant(name, args, 48000, &x);
            assert_eq!(r.planes, x, "{name}={args}");
        }
        let outs = run_graph("asplit", "3", &[In { rate: 48000, planes: &x, start: 5 }], Chunk::Random(1)).unwrap();
        assert_eq!(outs.len(), 3);
        for o in &outs {
            assert_eq!(o.planes, x);
            assert_eq!(o.frames[0].0, Some(5));
        }
    }

    #[test]
    fn volume_forms() {
        let x = stereo(4000);
        let r = run_chunk_invariant("volume", "0.5", 44100, &x);
        assert!(r.planes[0].iter().zip(&x[0]).all(|(a, b)| *a == b * 0.5));
        let r = run("volume", "-6dB", 44100, &x, Chunk::Whole);
        let g = 10f32.powf(-6.0 / 20.0);
        assert!(max_abs_diff(&r.planes[1], &x[1].iter().map(|v| v * g).collect::<Vec<_>>()) < 1e-7);
        let r = run("volume", "volume=6dB:precision=fixed", 44100, &x, Chunk::Whole);
        assert!((r.planes[0][7] / x[0][7] - 1.9952623).abs() < 1e-5);
        assert_eq!(expand_db_literals("2*-3dB"), format!("2*{:e}", db_to_lin(-3.0)));
        assert!(expand_db_literals("1-6dB").starts_with("1-"));
        assert_eq!(expand_db_literals("0.5*sin(t)"), "0.5*sin(t)");
        // per-frame expression of t: gain = t (frames of 1000 samples at 1 kHz = 1 s each)
        let ones = vec![vec![1.0f32; 5000]];
        let r = run("volume", "volume=t:eval=frame", 1000, &ones, Chunk::Fixed(1000));
        assert_eq!(r.planes[0][0], 0.0);
        assert_eq!(r.planes[0][1500], 1.0);
        assert_eq!(r.planes[0][4999], 4.0);
        // non-constant expression needs eval=frame
        assert!(registry().make_filter("volume", "t").unwrap().configure(&[LinkInfo::audio(1000, 1)]).is_err());
        // command
        let mut f = registry().make_filter("volume", "1").unwrap();
        f.configure(&[LinkInfo::audio(1000, 1)]).unwrap();
        f.command("volume", "0.25").unwrap();
        let mut out = Vec::new();
        f.push(0, audio_frame(vec![vec![1.0; 4]], 1000, Some(0)), &mut out).unwrap();
        assert_eq!(planes(&out.remove(0).1.into_audio().unwrap())[0], vec![0.25; 4]);
        assert!(f.command("bogus", "1").is_err());
    }

    #[test]
    fn volume_vs_ffmpeg() {
        let x = stereo(5000);
        assert_matches_ffmpeg("volume", "0.3", 44100, &x, 1e-6, 0);
        assert_matches_ffmpeg("volume", "-4.5dB", 44100, &x, 1e-6, 0);
        assert_matches_ffmpeg("volume", "volume=2*0.3+0.1", 44100, &x, 1e-6, 0);
    }

    #[test]
    fn atrim_sample_accurate() {
        let x = vec![(0..10000).map(|i| i as f32).collect::<Vec<f32>>()];
        let r = run_chunk_invariant("atrim", "start_sample=1234:end_sample=5678", 1000, &x);
        assert_eq!(r.samples(), 5678 - 1234);
        assert_eq!(r.planes[0][0], 1234.0);
        assert_eq!(*r.planes[0].last().unwrap(), 5677.0);
        assert_eq!(r.frames[0].0, Some(1234), "timestamps are preserved");
        let r = run_chunk_invariant("atrim", "start=2.5:end=4", 1000, &x);
        assert_eq!((r.planes[0][0], r.samples()), (2500.0, 1500));
        let r = run_chunk_invariant("atrim", "1:duration=0.25", 1000, &x);
        assert_eq!((r.planes[0][0], r.samples()), (1000.0, 250));
        let r = run_chunk_invariant("atrim", "duration=0.3", 1000, &x);
        assert_eq!((r.planes[0][0], r.samples()), (0.0, 300));
        let r = run_chunk_invariant("atrim", "start_pts=9000", 1000, &x);
        assert_eq!((r.planes[0][0], r.samples()), (9000.0, 1000));
        let r = run_chunk_invariant("atrim", "end=0.5", 1000, &x);
        assert_eq!(r.samples(), 500);
        // is_done lets upstream stop early
        let mut f = registry().make_filter("atrim", "end_sample=10").unwrap();
        f.configure(&[LinkInfo::audio(1000, 1)]).unwrap();
        let mut out = Vec::new();
        assert!(!f.is_done());
        f.push(0, audio_frame(vec![vec![0.0; 100]], 1000, Some(0)), &mut out).unwrap();
        assert!(f.is_done());
        assert_eq!(out[0].1.clone().into_audio().unwrap().samples(), 10);
    }

    #[test]
    fn atrim_vs_ffmpeg() {
        let x = stereo(20000);
        for args in ["start=0.1:end=0.3", "start_sample=777:end_sample=12345", "0.2:duration=0.1", "end=0.25"] {
            let Some(t) = ffmpeg_af(&format!("atrim={args}"), 44100, &x) else { return };
            let r = run("atrim", args, 44100, &x, Chunk::Random(4));
            assert_eq!(r.planes, t, "atrim={args}");
        }
    }

    #[test]
    fn setpts_rate_tb() {
        let x = stereo(4000);
        let r = run_graph("asetpts", "PTS-STARTPTS", &[In { rate: 8000, planes: &x, start: 500 }], Chunk::Fixed(1000))
            .unwrap()
            .remove(0);
        assert_eq!(r.frames.iter().map(|f| f.0.unwrap()).collect::<Vec<_>>(), vec![0, 1000, 2000, 3000]);
        let r = run("asetpts", "N/SR/TB+100", 8000, &x, Chunk::Fixed(1000));
        assert_eq!(r.frames[2].0, Some(2100));
        let r = run("asetpts", "expr=NB_CONSUMED_SAMPLES*2+NB_SAMPLES", 8000, &x, Chunk::Fixed(1000));
        assert_eq!(r.frames[1].0, Some(3000));
        // asetrate: same samples, new clock
        let r = run("asetrate", "16000", 8000, &x, Chunk::Fixed(1000));
        assert_eq!(r.rate, 16000);
        assert_eq!(r.planes, x);
        assert_eq!(r.frames[1], (Some(1000), Rational::new(1, 16000), 1000));
        r.assert_contiguous();
        assert_eq!(r.link.as_ref().unwrap().sample_rate, 16000);
        // asettb
        let r = run("asettb", "1/1000", 8000, &x, Chunk::Fixed(1000));
        assert_eq!(r.frames[1], (Some(125), Rational::new(1, 1000), 1000));
        assert_eq!(r.link.as_ref().unwrap().time_base, Rational::new(1, 1000));
        let r = run("asettb", "expr=1/sr", 8000, &x, Chunk::Fixed(1000));
        assert_eq!(r.frames[1].1, Rational::new(1, 8000));
    }

    #[test]
    fn pad_delay_loop_reverse_nsamples() {
        let x = stereo(3000);
        let r = run_chunk_invariant("apad", "pad_len=500", 8000, &x);
        assert_eq!(r.samples(), 3500);
        assert_eq!(&r.planes[0][..3000], &x[0][..]);
        assert!(r.planes[0][3000..].iter().all(|v| *v == 0.0));
        assert_eq!(run_chunk_invariant("apad", "whole_len=4000", 8000, &x).samples(), 4000);
        assert_eq!(run_chunk_invariant("apad", "whole_len=100", 8000, &x).samples(), 3000);
        assert_eq!(run_chunk_invariant("apad", "pad_dur=0.25", 8000, &x).samples(), 5000);
        assert_eq!(run_chunk_invariant("apad", "whole_dur=1", 8000, &x).samples(), 8000);
        assert_eq!(run_chunk_invariant("apad", "", 8000, &x).samples(), 3000);

        // adelay: 100 ms on the left, 250 samples on the right
        let r = run_chunk_invariant("adelay", "100|250S", 8000, &x);
        assert_eq!(r.samples(), 3800);
        assert!(r.planes[0][..800].iter().all(|v| *v == 0.0));
        assert_eq!(&r.planes[0][800..3800], &x[0][..]);
        assert!(r.planes[1][..250].iter().all(|v| *v == 0.0));
        assert_eq!(&r.planes[1][250..3250], &x[1][..]);
        assert!(r.planes[1][3250..].iter().all(|v| *v == 0.0));
        let r = run_chunk_invariant("adelay", "delays=0.5s:all=1", 8000, &x);
        assert_eq!(r.samples(), 7000);
        assert_eq!(&r.planes[1][4000..], &x[1][..]);
        // delay longer than the stream
        let r = run_chunk_invariant("adelay", "5000S|0", 8000, &x);
        assert_eq!(r.samples(), 8000);
        assert_eq!(&r.planes[0][5000..], &x[0][..]);
        assert_eq!(&r.planes[1][..3000], &x[1][..]);

        // aloop
        let ramp = vec![(0..1000).map(|i| i as f32).collect::<Vec<f32>>()];
        let r = run_chunk_invariant("aloop", "loop=2:size=100:start=200", 8000, &ramp);
        assert_eq!(r.samples(), 1200);
        assert_eq!(r.planes[0][299], 299.0);
        assert_eq!(r.planes[0][300], 200.0);
        assert_eq!(r.planes[0][400], 200.0);
        assert_eq!(r.planes[0][499], 299.0);
        assert_eq!(r.planes[0][500], 300.0);
        assert_eq!(*r.planes[0].last().unwrap(), 999.0);
        // loop region reaching past the end loops what exists
        let r = run_chunk_invariant("aloop", "loop=1:size=5000:start=900", 8000, &ramp);
        assert_eq!(r.samples(), 1100);
        assert_eq!(r.planes[0][1000], 900.0);

        let r = run_chunk_invariant("areverse", "", 8000, &x);
        let rev: Vec<f32> = x[0].iter().rev().copied().collect();
        assert_eq!(r.planes[0], rev);

        let r = run("asetnsamples", "n=1024", 8000, &x, Chunk::Random(3));
        assert!(r.frames.iter().all(|f| f.2 == 1024));
        assert_eq!(r.samples(), 3072);
        assert_eq!(&r.planes[0][..3000], &x[0][..]);
        r.assert_contiguous();
        let r = run("asetnsamples", "n=1024:p=0", 8000, &x, Chunk::Random(3));
        assert_eq!(r.frames.last().unwrap().2, 3000 - 2048);
        assert_eq!(r.planes, x);
    }

    #[test]
    fn delay_loop_vs_ffmpeg() {
        let x = stereo(12000);
        for (name, args) in [
            ("adelay", "120|40"),
            ("adelay", "delays=10S:all=1"),
            // (ffmpeg 8.1 loses samples when the loop start is not on a frame boundary,
            // so only start=0 is comparable)
            ("aloop", "loop=3:size=2000:start=0"),
            ("areverse", ""),
            ("apad", "pad_len=777"),
            ("apad", "whole_len=20000"),
        ] {
            let af = if args.is_empty() { name.to_string() } else { format!("{name}={args}") };
            let Some(t) = ffmpeg_af(&af, 44100, &x) else { return };
            let r = run(name, args, 44100, &x, Chunk::Random(2));
            assert_same(&r.planes, &t, &af);
        }
    }
}
