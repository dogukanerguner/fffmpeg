//! Helpers shared by all audio filters: option parsing, frame plumbing, a sample
//! FIFO and the [`Dsp`] adapter for simple one-in / one-out processors.
use fffmpeg_core::expr;
use fffmpeg_core::rational::{parse_time, rescale};
use fffmpeg_core::registry::MakeFilterFn;
use fffmpeg_core::{
    AudioData, AudioFrame, Error, Filter, FilterDesc, FilterOutput, Frame, LinkInfo, MediaType, Options, Rational,
    Result, SampleFormat,
};

// ---------------------------------------------------------------------------------------
// options
// ---------------------------------------------------------------------------------------

/// Typed, alias-aware view of a filter's option dictionary.
pub struct O<'a>(pub &'a Options);

impl<'a> O<'a> {
    /// The raw value of the first of `names` that is present.
    pub fn raw(&self, names: &[&str]) -> Option<&'a str> {
        names.iter().find_map(|n| self.0.get(n))
    }
    pub fn has(&self, names: &[&str]) -> bool {
        self.raw(names).is_some()
    }
    /// A number (ffmpeg expression syntax, so `44.1k` or `2*3` work).
    pub fn num(&self, names: &[&str], default: f64) -> Result<f64> {
        match self.raw(names) {
            None => Ok(default),
            Some(v) => parse_num(v).map_err(|_| Error::arg(format!("invalid value '{v}' for option '{}'", names[0]))),
        }
    }
    /// A number that must lie in `[min, max]`.
    pub fn num_in(&self, names: &[&str], default: f64, min: f64, max: f64) -> Result<f64> {
        let v = self.num(names, default)?;
        if !(v >= min && v <= max) {
            return Err(Error::arg(format!("value {v} for option '{}' is out of range [{min}, {max}]", names[0])));
        }
        Ok(v)
    }
    pub fn int(&self, names: &[&str], default: i64) -> Result<i64> {
        Ok(self.num(names, default as f64)?.round() as i64)
    }
    pub fn int_in(&self, names: &[&str], default: i64, min: i64, max: i64) -> Result<i64> {
        Ok(self.num_in(names, default as f64, min as f64, max as f64)?.round() as i64)
    }
    pub fn flag(&self, names: &[&str], default: bool) -> bool {
        match self.raw(names) {
            None => default,
            Some(v) => matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on" | "y" | "enable" | "enabled"
            ),
        }
    }
    /// A duration in seconds (`1.5`, `00:01:02.5`, `250ms`).
    pub fn secs(&self, names: &[&str]) -> Result<Option<f64>> {
        match self.raw(names) {
            None => Ok(None),
            Some(v) => parse_time(v)
                .map(|us| Some(us as f64 / 1e6))
                .ok_or_else(|| Error::arg(format!("invalid duration '{v}' for option '{}'", names[0]))),
        }
    }
    /// A duration as exact microseconds.
    pub fn micros(&self, names: &[&str]) -> Result<Option<i64>> {
        match self.raw(names) {
            None => Ok(None),
            Some(v) => parse_time(v)
                .map(Some)
                .ok_or_else(|| Error::arg(format!("invalid duration '{v}' for option '{}'", names[0]))),
        }
    }
    pub fn string(&self, names: &[&str], default: &str) -> String {
        self.raw(names).unwrap_or(default).trim().to_string()
    }
    /// One of a fixed set of words (or its numeric index). Returns the index.
    pub fn choice(&self, names: &[&str], words: &[&str], default: usize) -> Result<usize> {
        match self.raw(names) {
            None => Ok(default),
            Some(v) => {
                let v = v.trim();
                if let Some(i) = words.iter().position(|w| w.eq_ignore_ascii_case(v)) {
                    return Ok(i);
                }
                if let Ok(i) = v.parse::<usize>() {
                    if i < words.len() {
                        return Ok(i);
                    }
                }
                Err(Error::arg(format!(
                    "invalid value '{v}' for option '{}' (expected one of: {})",
                    names[0],
                    words.join(", ")
                )))
            }
        }
    }
    /// A sample rate (`44100`, `48k`).
    pub fn rate(&self, names: &[&str], default: u32) -> Result<u32> {
        let v = self.num(names, default as f64)?;
        if !(1.0..=768_000.0 * 4.0).contains(&v) {
            return Err(Error::arg(format!("invalid sample rate {v}")));
        }
        Ok(v.round() as u32)
    }
}

/// Parse a number in ffmpeg expression syntax.
pub fn parse_num(s: &str) -> Result<f64> {
    let v = expr::eval_str(s.trim(), &[])?;
    if v.is_nan() {
        return Err(Error::arg(format!("'{s}' is not a number")));
    }
    Ok(v)
}

/// Parse a gain: plain number, or with a `dB` suffix (`-6dB`).
pub fn parse_gain(s: &str) -> Result<f64> {
    let t = s.trim();
    let lower = t.to_ascii_lowercase();
    if let Some(r) = lower.strip_suffix("db") {
        Ok(db_to_lin(parse_num(r)?))
    } else {
        parse_num(t)
    }
}

#[inline]
pub fn db_to_lin(db: f64) -> f64 {
    10f64.powf(db / 20.0)
}
#[inline]
pub fn lin_to_db(v: f64) -> f64 {
    20.0 * v.log10()
}

/// Split a list on `|` (the usual ffmpeg list separator), also accepting `sep2`.
pub fn split_list(s: &str, sep2: char) -> Vec<String> {
    s.split(|c| c == '|' || c == sep2).map(|p| p.trim().to_string()).filter(|p| !p.is_empty()).collect()
}

/// Channel names of ffmpeg's default layout for a channel count.
pub fn default_layout(channels: usize) -> Vec<&'static str> {
    match channels {
        1 => vec!["FC"],
        2 => vec!["FL", "FR"],
        3 => vec!["FL", "FR", "LFE"],
        4 => vec!["FL", "FR", "FC", "BC"],
        5 => vec!["FL", "FR", "FC", "BL", "BR"],
        6 => vec!["FL", "FR", "FC", "LFE", "BL", "BR"],
        7 => vec!["FL", "FR", "FC", "LFE", "BC", "SL", "SR"],
        8 => vec!["FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR"],
        _ => Vec::new(),
    }
}

/// Channel names of a frame: those of its layout when it has one, else the default
/// layout of its channel count (`c0`, `c1`, ... when there is none).
pub fn frame_channel_names(channels: usize, mask: u64) -> Vec<String> {
    let named = fffmpeg_core::sample::channel_mask_names(mask);
    if mask != 0 && named.len() == channels && !named.contains(&"?") {
        return named.iter().map(|s| s.to_string()).collect();
    }
    let d = default_layout(channels);
    if d.is_empty() {
        (0..channels).map(|k| format!("c{k}")).collect()
    } else {
        d.iter().map(|s| s.to_string()).collect()
    }
}

/// Channel names of a named layout (`stereo`, `5.1`, `FL+FR+LFE`, `6c`...).
pub fn layout_channels(name: &str) -> Option<Vec<String>> {
    let s = |v: &[&str]| Some(v.iter().map(|x| x.to_string()).collect::<Vec<_>>());
    let name = name.trim();
    match name {
        "mono" => s(&["FC"]),
        "stereo" => s(&["FL", "FR"]),
        "2.1" => s(&["FL", "FR", "LFE"]),
        "3.0" | "surround" => s(&["FL", "FR", "FC"]),
        "3.0(back)" => s(&["FL", "FR", "BC"]),
        "4.0" => s(&["FL", "FR", "FC", "BC"]),
        "quad" => s(&["FL", "FR", "BL", "BR"]),
        "quad(side)" => s(&["FL", "FR", "SL", "SR"]),
        "3.1" => s(&["FL", "FR", "FC", "LFE"]),
        "5.0" => s(&["FL", "FR", "FC", "BL", "BR"]),
        "5.0(side)" => s(&["FL", "FR", "FC", "SL", "SR"]),
        "4.1" => s(&["FL", "FR", "FC", "LFE", "BC"]),
        "5.1" => s(&["FL", "FR", "FC", "LFE", "BL", "BR"]),
        "5.1(side)" => s(&["FL", "FR", "FC", "LFE", "SL", "SR"]),
        "6.0" => s(&["FL", "FR", "FC", "BC", "SL", "SR"]),
        "hexagonal" => s(&["FL", "FR", "FC", "BL", "BR", "BC"]),
        "6.1" => s(&["FL", "FR", "FC", "LFE", "BC", "SL", "SR"]),
        "7.0" => s(&["FL", "FR", "FC", "BL", "BR", "SL", "SR"]),
        "7.1" => s(&["FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR"]),
        "7.1(wide)" => s(&["FL", "FR", "FC", "LFE", "BL", "BR", "FLC", "FRC"]),
        "octagonal" => s(&["FL", "FR", "FC", "BL", "BR", "BC", "SL", "SR"]),
        _ => {
            if name.contains('+') || is_channel_name(name) {
                let v: Vec<String> = name.split('+').map(|x| x.trim().to_string()).collect();
                if v.iter().all(|c| is_channel_name(c)) {
                    return Some(v);
                }
                return None;
            }
            let n = fffmpeg_core::sample::parse_channel_layout(name)? as usize;
            let d = default_layout(n);
            if d.is_empty() {
                Some((0..n).map(|i| format!("c{i}")).collect())
            } else {
                Some(d.iter().map(|x| x.to_string()).collect())
            }
        }
    }
}

pub fn is_channel_name(s: &str) -> bool {
    matches!(
        s,
        "FL" | "FR"
            | "FC"
            | "LFE"
            | "BL"
            | "BR"
            | "FLC"
            | "FRC"
            | "BC"
            | "SL"
            | "SR"
            | "TC"
            | "TFL"
            | "TFC"
            | "TFR"
            | "TBL"
            | "TBC"
            | "TBR"
            | "DL"
            | "DR"
            | "WL"
            | "WR"
            | "LFE2"
    )
}

// ---------------------------------------------------------------------------------------
// frames
// ---------------------------------------------------------------------------------------

/// Unwrap an audio frame and make sure it holds planar `f32` samples.
pub fn into_f32(frame: Frame) -> Result<AudioFrame> {
    let mut a = frame.into_audio()?;
    if a.data.format() != SampleFormat::F32 {
        a.data = AudioData::F32(a.data.to_f32());
    }
    Ok(a)
}

/// The channel buffers of an `F32` frame (empty for other formats; use [`into_f32`] first).
#[inline]
pub fn planes(a: &AudioFrame) -> &[Vec<f32>] {
    match &a.data {
        AudioData::F32(v) => v,
        _ => &[],
    }
}

/// Mutable channel buffers; converts the frame to `F32` when needed.
#[inline]
pub fn planes_mut(a: &mut AudioFrame) -> &mut Vec<Vec<f32>> {
    if a.data.format() != SampleFormat::F32 {
        a.data = AudioData::F32(a.data.to_f32());
    }
    match &mut a.data {
        AudioData::F32(v) => v,
        _ => unreachable!("converted above"),
    }
}

/// Take the channel buffers out of a frame.
pub fn take_planes(a: AudioFrame) -> Vec<Vec<f32>> {
    match a.data {
        AudioData::F32(v) => v,
        other => other.to_f32(),
    }
}

/// Build an audio frame in the `1/rate` time base; `pts` counts samples.
pub fn audio_frame(ch: Vec<Vec<f32>>, rate: u32, pts: Option<i64>) -> Frame {
    let mut a = AudioFrame::new(AudioData::F32(ch), rate);
    a.pts = pts;
    Frame::Audio(a)
}

/// The frame's pts expressed in samples (`1/sample_rate` units).
#[inline]
pub fn pts_in_samples(a: &AudioFrame) -> Option<i64> {
    a.pts.map(|p| rescale(p, a.time_base, Rational::new(1, a.sample_rate.max(1) as i64)))
}

/// The frame's pts in seconds.
#[inline]
pub fn pts_secs(a: &AudioFrame) -> Option<f64> {
    a.pts.map(|p| p as f64 * a.time_base.as_f64())
}

/// Check that a filter got exactly `n` audio inputs and return the first.
pub fn audio_inputs(inputs: &[LinkInfo], n: usize, who: &str) -> Result<LinkInfo> {
    if inputs.len() != n {
        return Err(Error::arg(format!("{who}: expected {n} input(s), got {}", inputs.len())));
    }
    for i in inputs {
        if i.media != MediaType::Audio {
            return Err(Error::arg(format!("{who}: inputs must be audio")));
        }
        if i.sample_rate == 0 || i.channels == 0 {
            return Err(Error::arg(format!("{who}: input has no sample rate / channels")));
        }
    }
    inputs.first().cloned().ok_or_else(|| Error::arg(format!("{who}: no input")))
}

/// Shorthand for a [`FilterDesc`].
pub fn desc(
    name: &'static str,
    description: &'static str,
    signature: &'static str,
    positional: &'static [&'static str],
    make: MakeFilterFn,
) -> FilterDesc {
    FilterDesc { name, description, positional, make, signature }
}

// ---------------------------------------------------------------------------------------
// FIFO
// ---------------------------------------------------------------------------------------

/// A multi-channel sample FIFO with amortised O(1) front removal.
#[derive(Clone, Debug, Default)]
pub struct FifoT<T> {
    ch: Vec<Vec<T>>,
    start: usize,
}

impl<T: Copy + Default> FifoT<T> {
    pub fn new(channels: usize) -> FifoT<T> {
        FifoT { ch: vec![Vec::new(); channels], start: 0 }
    }
    pub fn channels(&self) -> usize {
        self.ch.len()
    }
    /// Buffered samples per channel.
    pub fn len(&self) -> usize {
        self.ch.first().map_or(0, |c| c.len() - self.start)
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn push(&mut self, data: &[Vec<T>]) {
        for (dst, src) in self.ch.iter_mut().zip(data) {
            dst.extend_from_slice(src);
        }
    }
    /// Append `n` zero samples.
    pub fn push_silence(&mut self, n: usize) {
        for c in &mut self.ch {
            let l = c.len();
            c.resize(l + n, T::default());
        }
    }
    /// The buffered samples of channel `c`.
    #[inline]
    pub fn chan(&self, c: usize) -> &[T] {
        &self.ch[c][self.start..]
    }
    #[inline]
    pub fn chan_mut(&mut self, c: usize) -> &mut [T] {
        let s = self.start;
        &mut self.ch[c][s..]
    }
    /// Drop the first `n` samples.
    pub fn discard(&mut self, n: usize) {
        let n = n.min(self.len());
        self.start += n;
        let total = self.ch.first().map_or(0, |c| c.len());
        if self.start == total {
            for c in &mut self.ch {
                c.clear();
            }
            self.start = 0;
        } else if self.start >= 8192 && self.start * 2 >= total {
            let s = self.start;
            for c in &mut self.ch {
                c.drain(..s);
            }
            self.start = 0;
        }
    }
    /// Remove and return the first `n` samples (fewer when less is buffered).
    pub fn pop(&mut self, n: usize) -> Vec<Vec<T>> {
        let n = n.min(self.len());
        let s = self.start;
        let out = self.ch.iter().map(|c| c[s..s + n].to_vec()).collect();
        self.discard(n);
        out
    }
    pub fn clear(&mut self) {
        for c in &mut self.ch {
            c.clear();
        }
        self.start = 0;
    }
}

/// The FIFO of planar `f32` audio most filters use.
pub type Fifo = FifoT<f32>;

// ---------------------------------------------------------------------------------------
// simple one-in / one-out processors
// ---------------------------------------------------------------------------------------

/// What a [`Dsp`] knows about the block it is processing.
#[derive(Clone, Copy, Debug)]
pub struct Ctx {
    pub rate: u32,
    /// Samples consumed before this block.
    pub pos: i64,
    /// Time of the first sample of the block in seconds (from the pts, falling back to
    /// the sample counter).
    pub t: f64,
    /// pts of the block and its time base (`None` when the frame had no pts).
    pub pts: Option<i64>,
    pub tb: Rational,
}

/// An in-place sample processor (same rate, same channel count, same block length).
/// Wrap it with [`simple`] to get a [`Filter`].
pub trait Dsp: Send + 'static {
    /// The only number of channels it works with, if there is one (see [`Filter::fixed_audio_input`]).
    fn channels(&self) -> Option<u16> {
        None
    }
    /// Called once with the stream parameters.
    fn setup(&mut self, _rate: u32, _channels: usize) -> Result<()> {
        Ok(())
    }
    /// Process one block in place. All channels have the same length (maybe 0).
    fn run(&mut self, ch: &mut [Vec<f32>], ctx: &Ctx);
    /// Samples to append after the last input (echo tails, look-ahead delay lines).
    fn tail(&mut self) -> Vec<Vec<f32>> {
        Vec::new()
    }
    /// Called once at the end of the stream (after `tail`): print reports here.
    fn finish(&mut self) {}
    fn command(&mut self, _name: &str, _arg: &str) -> Result<()> {
        Err(Error::unsupported("filter does not accept commands"))
    }
}

struct Simple<D: Dsp> {
    dsp: D,
    rate: u32,
    pos: i64,
    /// pts (in samples) right after the last emitted sample.
    next: Option<i64>,
    done: bool,
}

impl<D: Dsp> Filter for Simple<D> {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn fixed_audio_input(&self) -> (Option<u32>, Option<u16>) {
        (None, self.dsp.channels())
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let i = audio_inputs(inputs, 1, "audio filter")?;
        self.rate = i.sample_rate;
        self.dsp.setup(i.sample_rate, i.channels as usize)?;
        Ok(vec![i])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let mut a = into_f32(frame)?;
        let n = a.samples() as i64;
        let ps = pts_in_samples(&a);
        let ctx = Ctx {
            rate: self.rate,
            pos: self.pos,
            t: pts_secs(&a).unwrap_or(self.pos as f64 / self.rate.max(1) as f64),
            pts: a.pts,
            tb: a.time_base,
        };
        self.dsp.run(planes_mut(&mut a), &ctx);
        self.pos += n;
        self.next = Some(ps.unwrap_or(self.next.unwrap_or(0)) + n);
        out.push((0, Frame::Audio(a)));
        Ok(())
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        if self.done {
            return Ok(());
        }
        self.done = true;
        let tail = self.dsp.tail();
        if tail.first().map_or(0, |c| c.len()) > 0 {
            out.push((0, audio_frame(tail, self.rate, Some(self.next.unwrap_or(0)))));
        }
        self.dsp.finish();
        Ok(())
    }
    fn command(&mut self, name: &str, arg: &str) -> Result<()> {
        self.dsp.command(name, arg)
    }
}

/// Wrap a [`Dsp`] into a boxed [`Filter`].
pub fn simple<D: Dsp>(dsp: D) -> Result<Box<dyn Filter>> {
    Ok(Box::new(Simple { dsp, rate: 0, pos: 0, next: None, done: false }))
}

// ---------------------------------------------------------------------------------------
// one-in / one-out processors in double precision
// ---------------------------------------------------------------------------------------

/// [`Dsp`] for the filters that ffmpeg runs on double precision samples (`dbl` /
/// `dblp`: the dynamics processors, most modulation effects ...). Integer input is
/// widened without loss and the result leaves as `f64`, so that the rounding to the
/// output format happens once, on the same value as in ffmpeg. Wrap with [`double`].
pub trait Dsp64: Send + 'static {
    /// The only number of channels it works with, if there is one (see [`Filter::fixed_audio_input`]).
    fn channels(&self) -> Option<u16> {
        None
    }
    fn setup(&mut self, _rate: u32, _channels: usize) -> Result<()> {
        Ok(())
    }
    fn run(&mut self, ch: &mut [Vec<f64>], ctx: &Ctx);
    fn tail(&mut self) -> Vec<Vec<f64>> {
        Vec::new()
    }
    fn finish(&mut self) {}
    fn command(&mut self, _name: &str, _arg: &str) -> Result<()> {
        Err(Error::unsupported("filter does not accept commands"))
    }
}

struct Double<D: Dsp64> {
    dsp: D,
    rate: u32,
    pos: i64,
    next: Option<i64>,
    mask: u64,
    done: bool,
}

/// An audio frame of double precision planes.
pub fn audio_frame64(ch: Vec<Vec<f64>>, rate: u32, pts: Option<i64>) -> Frame {
    let mut a = AudioFrame::new(AudioData::F64(ch), rate);
    a.pts = pts;
    Frame::Audio(a)
}

/// The planes of a frame in double precision (lossless for every sample format).
pub fn into_f64(frame: Frame) -> Result<(AudioFrame, Vec<Vec<f64>>)> {
    let mut a = frame.into_audio()?;
    let data = match std::mem::replace(&mut a.data, AudioData::F64(Vec::new())) {
        AudioData::F64(v) => v,
        other => other.to_f64(),
    };
    a.blocks.clear();
    Ok((a, data))
}

impl<D: Dsp64> Filter for Double<D> {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn takes_any_sample_format(&self) -> bool {
        true
    }
    fn fixed_audio_input(&self) -> (Option<u32>, Option<u16>) {
        (None, self.dsp.channels())
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let i = audio_inputs(inputs, 1, "audio filter")?;
        self.rate = i.sample_rate;
        self.dsp.setup(i.sample_rate, i.channels as usize)?;
        Ok(vec![i])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let (mut a, mut data) = into_f64(frame)?;
        let n = data.first().map_or(0, |c| c.len()) as i64;
        self.mask = a.channel_mask;
        a.data = AudioData::F64(Vec::new());
        let ps = match a.pts {
            Some(_) => {
                // (pts_in_samples only looks at the time stamp)
                pts_in_samples(&a)
            }
            None => None,
        };
        let ctx = Ctx {
            rate: self.rate,
            pos: self.pos,
            t: pts_secs(&a).unwrap_or(self.pos as f64 / self.rate.max(1) as f64),
            pts: a.pts,
            tb: a.time_base,
        };
        self.dsp.run(&mut data, &ctx);
        a.data = AudioData::F64(data);
        self.pos += n;
        self.next = Some(ps.unwrap_or(self.next.unwrap_or(0)) + n);
        out.push((0, Frame::Audio(a)));
        Ok(())
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        if self.done {
            return Ok(());
        }
        self.done = true;
        let tail = self.dsp.tail();
        if tail.first().map_or(0, |c| c.len()) > 0 {
            let mut a = AudioFrame::new(AudioData::F64(tail), self.rate);
            a.pts = Some(self.next.unwrap_or(0));
            a.channel_mask = self.mask;
            out.push((0, Frame::Audio(a)));
        }
        self.dsp.finish();
        Ok(())
    }
    fn command(&mut self, name: &str, arg: &str) -> Result<()> {
        self.dsp.command(name, arg)
    }
}

/// Wrap a [`Dsp64`] into a boxed [`Filter`].
pub fn double<D: Dsp64>(dsp: D) -> Result<Box<dyn Filter>> {
    Ok(Box::new(Double { dsp, rate: 0, pos: 0, next: None, mask: 0, done: false }))
}

// ---------------------------------------------------------------------------------------
// one-in / one-out processors that work in the stream's own sample format
// ---------------------------------------------------------------------------------------

/// Like [`Dsp`], for the filters that ffmpeg runs in the sample format of their input
/// (16 or 32-bit integers, `f32`, `f64`) with arithmetic that differs per format: the
/// frame arrives as it is (8-bit audio as 16-bit) and is processed in place.
pub trait FrameDsp: Send + 'static {
    fn setup(&mut self, _rate: u32, _channels: usize) -> Result<()> {
        Ok(())
    }
    /// Process one frame in place. `a.data` is `S16`, `S32`, `F32` or `F64`.
    fn run(&mut self, a: &mut AudioFrame, ctx: &Ctx);
    /// Samples to append after the last input, in the format `fmt` of the stream.
    fn tail(&mut self, _fmt: SampleFormat) -> Option<AudioData> {
        None
    }
    fn finish(&mut self) {}
    fn command(&mut self, _name: &str, _arg: &str) -> Result<()> {
        Err(Error::unsupported("filter does not accept commands"))
    }
    /// See [`Filter::wants_source_frames`].
    fn wants_source_frames(&self) -> bool {
        false
    }
    /// See [`Filter::set_output_sample_format`].
    fn set_output_sample_format(&mut self, _fmt: SampleFormat) {}
}

struct Native<D: FrameDsp> {
    dsp: D,
    rate: u32,
    pos: i64,
    next: Option<i64>,
    fmt: SampleFormat,
    mask: u64,
    done: bool,
}

impl<D: FrameDsp> Filter for Native<D> {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn takes_any_sample_format(&self) -> bool {
        true
    }
    fn wants_source_frames(&self) -> bool {
        self.dsp.wants_source_frames()
    }
    fn set_output_sample_format(&mut self, fmt: SampleFormat) {
        self.dsp.set_output_sample_format(fmt);
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let i = audio_inputs(inputs, 1, "audio filter")?;
        self.rate = i.sample_rate;
        self.dsp.setup(i.sample_rate, i.channels as usize)?;
        Ok(vec![i])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let mut a = frame.into_audio()?;
        if a.data.format() == SampleFormat::U8 {
            a.data = AudioData::S16(a.data.to_s16());
        }
        self.fmt = a.data.format();
        self.mask = a.channel_mask;
        let n = a.samples() as i64;
        let ps = pts_in_samples(&a);
        let ctx = Ctx {
            rate: self.rate,
            pos: self.pos,
            t: pts_secs(&a).unwrap_or(self.pos as f64 / self.rate.max(1) as f64),
            pts: a.pts,
            tb: a.time_base,
        };
        self.dsp.run(&mut a, &ctx);
        self.pos += n;
        self.next = Some(ps.unwrap_or(self.next.unwrap_or(0)) + n);
        out.push((0, Frame::Audio(a)));
        Ok(())
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        if self.done {
            return Ok(());
        }
        self.done = true;
        if let Some(tail) = self.dsp.tail(self.fmt) {
            if tail.samples() > 0 {
                let mut a = AudioFrame::new(tail, self.rate);
                a.pts = Some(self.next.unwrap_or(0));
                a.channel_mask = self.mask;
                out.push((0, Frame::Audio(a)));
            }
        }
        self.dsp.finish();
        Ok(())
    }
    fn command(&mut self, name: &str, arg: &str) -> Result<()> {
        self.dsp.command(name, arg)
    }
}

/// Wrap a [`FrameDsp`] into a boxed [`Filter`].
pub fn native<D: FrameDsp>(dsp: D) -> Result<Box<dyn Filter>> {
    Ok(Box::new(Native { dsp, rate: 0, pos: 0, next: None, fmt: SampleFormat::F32, mask: 0, done: false }))
}

/// `a * b + c` the way the reference build of ffmpeg evaluates it inside one C
/// expression: fused on Apple's AArch64 (Clang contracts the expression into one
/// multiply-add), separate operations elsewhere (also on AArch64 Linux, where GCC
/// builds it).
#[inline(always)]
pub fn fma64(a: f64, b: f64, c: f64) -> f64 {
    #[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(all(target_arch = "aarch64", target_vendor = "apple")))]
    {
        a * b + c
    }
}
/// [`fma64`] in single precision.
#[inline(always)]
pub fn fma32(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(all(target_arch = "aarch64", target_vendor = "apple")))]
    {
        a * b + c
    }
}

/// The samples of a frame as `f64` *in the units of their format* (16-bit samples
/// as −32768..32767, floats as they are): lossless for every format, so a filter
/// can buffer any stream in one type and still do the arithmetic of the format.
pub fn to_carrier(data: &AudioData) -> Vec<Vec<f64>> {
    fn m<T: Copy + Into<f64>>(v: &[Vec<T>]) -> Vec<Vec<f64>> {
        v.iter().map(|c| c.iter().map(|&s| s.into()).collect()).collect()
    }
    match data {
        AudioData::U8(v) => m(v),
        AudioData::S16(v) => m(v),
        AudioData::S32(v) => m(v),
        AudioData::F32(v) => m(v),
        AudioData::F64(v) => v.clone(),
    }
}

/// Back from [`to_carrier`] values to format `fmt` (integers are truncated towards
/// zero and saturated, like a C cast after clipping).
pub fn from_carrier(ch: Vec<Vec<f64>>, fmt: SampleFormat) -> AudioData {
    fn m<T: Copy>(v: Vec<Vec<f64>>, f: impl Fn(f64) -> T) -> Vec<Vec<T>> {
        v.into_iter().map(|c| c.into_iter().map(&f).collect()).collect()
    }
    match fmt {
        SampleFormat::U8 => AudioData::U8(m(ch, |s| s as u8)),
        SampleFormat::S16 => AudioData::S16(m(ch, |s| s as i16)),
        SampleFormat::S32 => AudioData::S32(m(ch, |s| s as i32)),
        SampleFormat::F32 => AudioData::F32(m(ch, |s| s as f32)),
        SampleFormat::F64 => AudioData::F64(ch),
    }
}

/// Linear cross-mix used by the many filters with a `mix` option:
/// `out = dry*(1-mix) + wet*mix`.
#[inline]
pub fn mix_wet(dry: f32, wet: f32, mix: f32) -> f32 {
    dry + (wet - dry) * mix
}

/// A tiny deterministic PRNG (xorshift64*), used for noise sources and dithering.
#[derive(Clone, Debug)]
pub struct Rng(pub u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Uniform in `[0, 1)`.
    #[inline]
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// Uniform in `[-1, 1)`.
    #[inline]
    pub fn bipolar(&mut self) -> f64 {
        self.unit() * 2.0 - 1.0
    }
    /// Uniform integer in `[lo, hi]`.
    pub fn range(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next_u64() % (hi - lo + 1) as u64) as usize
    }
}
