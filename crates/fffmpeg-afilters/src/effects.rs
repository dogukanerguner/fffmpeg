//! Time-domain effects: echo, modulation effects (chorus, flanger, phaser, tremolo,
//! vibrato), stereo tools and simple wave shapers.
use crate::util::{desc, double, from_carrier, parse_num, simple, to_carrier, Ctx, Dsp, Dsp64, FrameDsp, O};
use fffmpeg_core::{AudioData, AudioFrame, Error, Filter, Options, Registry, Result, SampleFormat};
use std::f64::consts::PI;

pub fn register(reg: &mut Registry) {
    reg.add_filter(desc(
        "aecho",
        "Add echoing to the audio.",
        "A->A",
        &["in_gain", "out_gain", "delays", "decays"],
        make_aecho,
    ));
    reg.add_filter(desc(
        "chorus",
        "Add a chorus effect to the audio.",
        "A->A",
        &["in_gain", "out_gain", "delays", "decays", "speeds", "depths"],
        make_chorus,
    ));
    reg.add_filter(desc(
        "flanger",
        "Apply a flanging effect to the audio.",
        "A->A",
        &["delay", "depth", "regen", "width", "speed", "shape", "phase", "interp"],
        make_flanger,
    ));
    reg.add_filter(desc(
        "aphaser",
        "Add a phasing effect to the audio.",
        "A->A",
        &["in_gain", "out_gain", "delay", "decay", "speed", "type"],
        make_aphaser,
    ));
    reg.add_filter(desc("tremolo", "Apply tremolo effect.", "A->A", &["f", "d"], make_tremolo));
    reg.add_filter(desc("vibrato", "Apply vibrato effect.", "A->A", &["f", "d"], make_vibrato));
    reg.add_filter(desc(
        "stereowiden",
        "Apply stereo widening effect.",
        "A->A",
        &["delay", "feedback", "crossfeed", "drymix"],
        make_stereowiden,
    ));
    reg.add_filter(desc(
        "extrastereo",
        "Increase difference between stereo audio channels.",
        "A->A",
        &["m", "c"],
        make_extrastereo,
    ));
    reg.add_filter(desc(
        "stereotools",
        "Apply various stereo tools.",
        "A->A",
        &[
            "level_in",
            "level_out",
            "balance_in",
            "balance_out",
            "softclip",
            "mutel",
            "muter",
            "phasel",
            "phaser",
            "mode",
            "slev",
            "sbal",
            "mlev",
            "mpan",
            "base",
            "delay",
            "sclevel",
            "phase",
            "bmode_in",
            "bmode_out",
        ],
        make_stereotools,
    ));
    reg.add_filter(desc("crystalizer", "Simple audio noise sharpening filter.", "A->A", &["i", "c"], make_crystalizer));
    reg.add_filter(desc("dcshift", "Apply a DC shift to the audio.", "A->A", &["shift", "limitergain"], make_dcshift));
    reg.add_filter(desc(
        "asoftclip",
        "Audio Soft Clipper.",
        "A->A",
        &["type", "threshold", "output", "param", "oversample"],
        make_asoftclip,
    ));
    reg.add_filter(desc(
        "haas",
        "Apply Haas Stereo Enhancer.",
        "A->A",
        &[
            "level_in",
            "level_out",
            "side_gain",
            "middle_source",
            "middle_phase",
            "left_delay",
            "left_balance",
            "left_gain",
            "left_phase",
            "right_delay",
            "right_balance",
            "right_gain",
            "right_phase",
        ],
        make_haas,
    ));
}

// ---------------------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------------------

/// Parse a `|` separated list of numbers.
fn num_list(s: &str, what: &str) -> Result<Vec<f64>> {
    let v: Result<Vec<f64>> = s.split('|').map(|p| p.trim()).filter(|p| !p.is_empty()).map(parse_num).collect();
    let v = v.map_err(|_| Error::arg(format!("invalid list '{s}' for option '{what}'")))?;
    if v.is_empty() {
        return Err(Error::arg(format!("option '{what}' needs at least one value")));
    }
    Ok(v)
}

/// Round half to even (what C's `lrint` does in the default rounding mode).
fn lrint(x: f64) -> i64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 && (r as i64) % 2 != 0 {
        (r - x.signum()) as i64
    } else {
        r as i64
    }
}

/// One period of an LFO, scaled to `[min, max]`. `phase` is the start phase in radians.
fn wave_table(triangle: bool, len: usize, min: f64, max: f64, phase: f64) -> Vec<f64> {
    let len = len.max(1);
    let offset = (phase / (2.0 * PI) * len as f64 + 0.5) as usize;
    (0..len)
        .map(|i| {
            let point = (i + offset) % len;
            let d = if triangle {
                let d = point as f64 * 2.0 / len as f64;
                match 4 * point / len {
                    0 => d + 0.5,
                    1 | 2 => 1.5 - d,
                    _ => d - 1.5,
                }
            } else {
                ((point as f64 / len as f64 * 2.0 * PI).sin() + 1.0) / 2.0
            };
            d * (max - min) + min
        })
        .collect()
}

/// The integer flavour of [`wave_table`] (values rounded to nearest).
fn wave_table_int(triangle: bool, len: usize, min: f64, max: f64, phase: f64) -> Vec<usize> {
    wave_table(triangle, len, min, max, phase)
        .into_iter()
        .map(|d| (d + if d < 0.0 { -0.5 } else { 0.5 }) as i64)
        .map(|v| v.max(0) as usize)
        .collect()
}

fn need_stereo(channels: usize, who: &str) -> Result<()> {
    if channels != 2 {
        return Err(Error::arg(format!("{who}: input must be stereo (got {channels} channel(s))")));
    }
    Ok(())
}

/// Borrow the two channels of a stereo block.
#[inline]
fn stereo<T>(ch: &mut [Vec<T>]) -> Option<(&mut [T], &mut [T])> {
    let (a, b) = ch.split_at_mut(1);
    match (a.first_mut(), b.first_mut()) {
        (Some(l), Some(r)) => {
            let n = l.len().min(r.len());
            Some((&mut l[..n], &mut r[..n]))
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------------------
// aecho
// ---------------------------------------------------------------------------------------

/// ffmpeg's `aecho` works in the sample format of its input. The sum is formed in
/// double precision from the input and each delayed sample times its decay, where
/// that product has the precision C gives it (a 16/32-bit or `f32` sample times a
/// `float` decay is a `float`); integer output is clipped and truncated.
struct Aecho {
    in_gain: f32,
    out_gain: f32,
    delays_ms: Vec<f64>,
    decays: Vec<f32>,
    delays: Vec<usize>,
    max: usize,
    /// Delay lines, one per channel, in the units of the sample format.
    buf: Vec<Vec<f64>>,
    pos: usize,
}

fn make_aecho(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let delays_ms = num_list(&o.string(&["delays"], "1000"), "delays")?;
    let decays = num_list(&o.string(&["decays"], "0.5"), "decays")?;
    if delays_ms.len() != decays.len() {
        return Err(Error::arg("aecho: number of delays does not match number of decays"));
    }
    for d in &delays_ms {
        if !(*d > 0.0 && *d <= 90000.0) {
            return Err(Error::arg(format!("aecho: delay {d} is out of range (0, 90000] ms")));
        }
    }
    for d in &decays {
        if !(*d > 0.0 && *d <= 1.0) {
            return Err(Error::arg(format!("aecho: decay {d} is out of range (0, 1]")));
        }
    }
    crate::util::native(Aecho {
        in_gain: o.num_in(&["in_gain"], 0.6, 0.0, 1.0)? as f32,
        out_gain: o.num_in(&["out_gain"], 0.3, 0.0, 1.0)? as f32,
        delays_ms,
        decays: decays.iter().map(|d| *d as f32).collect(),
        delays: Vec::new(),
        max: 0,
        buf: Vec::new(),
        pos: 0,
    })
}

impl Aecho {
    fn process(&mut self, ch: &mut [Vec<f64>], fmt: SampleFormat) {
        let max = self.max;
        let mut end = self.pos;
        let (in_gain, out_gain) = (self.in_gain as f64, self.out_gain as f64);
        let single = fmt != SampleFormat::F64;
        for (x, buf) in ch.iter_mut().zip(self.buf.iter_mut()) {
            let mut pos = self.pos;
            for s in x.iter_mut() {
                let input = *s;
                let mut out = input * in_gain;
                for (d, g) in self.delays.iter().zip(&self.decays) {
                    let mut i = pos + max - d;
                    if i >= max {
                        i -= max;
                    }
                    out += if single { (buf[i] as f32 * g) as f64 } else { buf[i] * *g as f64 };
                }
                *s = out * out_gain;
                buf[pos] = input;
                pos += 1;
                if pos == max {
                    pos = 0;
                }
            }
            end = pos;
        }
        self.pos = end;
    }
}

impl FrameDsp for Aecho {
    fn setup(&mut self, rate: u32, channels: usize) -> Result<()> {
        self.delays = self.delays_ms.iter().map(|d| ((d * rate as f64 / 1000.0) as usize).max(1)).collect();
        self.max = self.delays.iter().copied().max().unwrap_or(1);
        self.buf = vec![vec![0.0; self.max]; channels];
        Ok(())
    }
    fn run(&mut self, a: &mut AudioFrame, _ctx: &Ctx) {
        let fmt = a.data.format();
        let mut ch = to_carrier(&a.data);
        self.process(&mut ch, fmt);
        a.data = from_carrier(ch, fmt);
    }
    fn tail(&mut self, fmt: SampleFormat) -> Option<AudioData> {
        let mut t = vec![vec![0.0f64; self.max]; self.buf.len()];
        self.process(&mut t, fmt);
        Some(from_carrier(t, fmt))
    }
}

// ---------------------------------------------------------------------------------------
// chorus
// ---------------------------------------------------------------------------------------

struct Chorus {
    in_gain: f32,
    out_gain: f32,
    delays: Vec<f64>,
    decays: Vec<f32>,
    speeds: Vec<f64>,
    depths: Vec<f64>,
    tables: Vec<Vec<usize>>,
    phase: Vec<usize>,
    max: usize,
    buf: Vec<Vec<f32>>,
    pos: usize,
}

fn make_chorus(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let get = |n: &str| -> Result<Vec<f64>> {
        match o.raw(&[n]) {
            Some(v) => num_list(v, n),
            None => Err(Error::arg(format!("chorus: option '{n}' is required"))),
        }
    };
    let (delays, decays, speeds, depths) = (get("delays")?, get("decays")?, get("speeds")?, get("depths")?);
    if delays.len() != decays.len() || delays.len() != speeds.len() || delays.len() != depths.len() {
        return Err(Error::arg("chorus: delays, decays, speeds and depths need the same number of entries"));
    }
    for i in 0..delays.len() {
        if !(delays[i] >= 0.0 && delays[i] <= 10000.0) || !(depths[i] >= 0.0 && depths[i] <= 1000.0) {
            return Err(Error::arg("chorus: delay / depth out of range"));
        }
        if !(speeds[i] > 0.0) {
            return Err(Error::arg("chorus: speeds must be positive"));
        }
    }
    simple(Chorus {
        in_gain: o.num_in(&["in_gain"], 0.4, 0.0, 1.0)? as f32,
        out_gain: o.num_in(&["out_gain"], 0.4, 0.0, 1.0)? as f32,
        delays,
        decays: decays.iter().map(|d| *d as f32).collect(),
        speeds,
        depths,
        tables: Vec::new(),
        phase: Vec::new(),
        max: 1,
        buf: Vec::new(),
        pos: 0,
    })
}

impl Chorus {
    fn process(&mut self, ch: &mut [Vec<f32>]) {
        let max = self.max;
        let n = ch.first().map_or(0, |c| c.len());
        let start_phase = self.phase.clone();
        for (x, buf) in ch.iter_mut().zip(self.buf.iter_mut()) {
            let mut pos = self.pos;
            self.phase.copy_from_slice(&start_phase);
            for s in x.iter_mut() {
                let input = *s;
                let mut out = input * self.in_gain;
                for ((tab, ph), g) in self.tables.iter().zip(self.phase.iter_mut()).zip(&self.decays) {
                    out += buf[(max + pos - tab[*ph]) % max] * g;
                    *ph += 1;
                    if *ph == tab.len() {
                        *ph = 0;
                    }
                }
                *s = out * self.out_gain;
                buf[pos] = input;
                pos += 1;
                if pos == max {
                    pos = 0;
                }
            }
        }
        if ch.is_empty() {
            return;
        }
        self.pos = (self.pos + n) % max;
        for (ph, (st, tab)) in self.phase.iter_mut().zip(start_phase.iter().zip(&self.tables)) {
            *ph = (st + n) % tab.len();
        }
    }
}

impl Dsp for Chorus {
    fn setup(&mut self, rate: u32, channels: usize) -> Result<()> {
        let r = rate as f64;
        self.max = 1;
        self.tables.clear();
        for i in 0..self.delays.len() {
            let samples = ((self.delays[i] + self.depths[i]) * r / 1000.0) as usize;
            let depth_samples = (self.depths[i] * r / 1000.0) as usize;
            let len = ((r / self.speeds[i]) as usize).clamp(1, 1 << 26);
            self.tables.push(wave_table_int(false, len, 0.0, depth_samples as f64, 0.0));
            self.max = self.max.max(samples).max(depth_samples + 1);
        }
        self.phase = vec![0; self.tables.len()];
        self.buf = vec![vec![0.0; self.max]; channels];
        Ok(())
    }
    fn run(&mut self, ch: &mut [Vec<f32>], _ctx: &Ctx) {
        self.process(ch);
    }
    fn tail(&mut self) -> Vec<Vec<f32>> {
        let mut t = vec![vec![0.0f32; self.max]; self.buf.len()];
        self.process(&mut t);
        t
    }
}

// ---------------------------------------------------------------------------------------
// flanger
// ---------------------------------------------------------------------------------------

struct Flanger {
    delay_min: f64,
    delay_depth: f64,
    feedback_gain: f64,
    delay_gain: f64,
    in_gain: f64,
    speed: f64,
    triangle: bool,
    channel_phase: f64,
    quadratic: bool,
    lfo: Vec<f32>,
    lfo_pos: usize,
    max: usize,
    buf: Vec<Vec<f64>>,
    last: Vec<f64>,
    pos: usize,
}

fn make_flanger(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let feedback_gain = o.num_in(&["regen"], 0.0, -95.0, 95.0)? / 100.0;
    let mut delay_gain = o.num_in(&["width"], 71.0, 0.0, 100.0)? / 100.0;
    let in_gain = 1.0 / (1.0 + delay_gain);
    delay_gain /= 1.0 + delay_gain;
    // The wet path is attenuated to balance the feedback.
    delay_gain *= 1.0 - feedback_gain.abs();
    double(Flanger {
        delay_min: o.num_in(&["delay"], 0.0, 0.0, 30.0)? / 1000.0,
        delay_depth: o.num_in(&["depth"], 2.0, 0.0, 10.0)? / 1000.0,
        feedback_gain,
        delay_gain,
        in_gain,
        speed: o.num_in(&["speed"], 0.5, 0.1, 10.0)?,
        triangle: o.choice(&["shape"], &["sinusoidal", "triangular", "s", "t"], 0)? % 2 == 1,
        channel_phase: o.num_in(&["phase"], 25.0, 0.0, 100.0)? / 100.0,
        quadratic: o.choice(&["interp"], &["linear", "quadratic"], 0)? == 1,
        lfo: Vec::new(),
        lfo_pos: 0,
        max: 1,
        buf: Vec::new(),
        last: Vec::new(),
        pos: 0,
    })
}

impl Dsp64 for Flanger {
    fn setup(&mut self, rate: u32, channels: usize) -> Result<()> {
        let r = rate as f64;
        self.max = ((self.delay_min + self.delay_depth) * r + 2.5) as usize;
        self.max = self.max.max(3);
        let len = ((r / self.speed) as usize).max(1);
        self.lfo =
            wave_table(self.triangle, len, lrint(self.delay_min * r) as f64, self.max as f64 - 2.0, 3.0 * PI / 2.0)
                .into_iter()
                .map(|v| v as f32)
                .collect();
        self.buf = vec![vec![0.0; self.max]; channels];
        self.last = vec![0.0; channels];
        Ok(())
    }
    fn run(&mut self, ch: &mut [Vec<f64>], _ctx: &Ctx) {
        let n = ch.first().map_or(0, |c| c.len());
        let max = self.max;
        let llen = self.lfo.len();
        for (c, (x, buf)) in ch.iter_mut().zip(self.buf.iter_mut()).enumerate() {
            let mut pos = self.pos;
            let mut lfo_pos = self.lfo_pos;
            let shift = (c as f64 * llen as f64 * self.channel_phase + 0.5) as usize % llen;
            let mut last = self.last[c];
            // an index below twice the length, brought back into the buffer (a
            // division for every one of them costs more than the rest of the sample)
            let wrap = |i: usize, len: usize| if i >= len { i - len } else { i };
            for s in x.iter_mut() {
                pos = if pos == 0 { max - 1 } else { pos - 1 };
                let input = *s as f64;
                let delay = self.lfo[wrap(lfo_pos + shift, llen)] as f64;
                // the delay is not negative and at most `max - 2`: cutting the
                // fraction off is `floor`
                let id = (delay as usize).min(max - 2);
                let int_delay = id as f64;
                let frac = delay - int_delay;
                buf[pos] = input + last * self.feedback_gain;
                let d0 = buf[wrap(pos + id, max)];
                let d1 = buf[wrap(pos + id + 1, max)];
                let delayed = if self.quadratic {
                    let d2 = buf[wrap(pos + id + 2, max)] - d0;
                    let d1 = d1 - d0;
                    let a = d2 * 0.5 - d1;
                    let b = d1 * 2.0 - d2 * 0.5;
                    d0 + (a * frac + b) * frac
                } else {
                    d0 + (d1 - d0) * frac
                };
                last = delayed;
                *s = input * self.in_gain + delayed * self.delay_gain;
                lfo_pos += 1;
                if lfo_pos == llen {
                    lfo_pos = 0;
                }
            }
            self.last[c] = last;
        }
        if !ch.is_empty() {
            self.pos = (self.pos + max - n % max) % max;
            self.lfo_pos = (self.lfo_pos + n) % llen;
        }
    }
}

// ---------------------------------------------------------------------------------------
// aphaser
// ---------------------------------------------------------------------------------------

struct Aphaser {
    in_gain: f64,
    out_gain: f64,
    delay: f64,
    decay: f64,
    speed: f64,
    triangle: bool,
    table: Vec<usize>,
    mod_pos: usize,
    buf: Vec<Vec<f64>>,
    pos: usize,
}

fn make_aphaser(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    simple(Aphaser {
        in_gain: o.num_in(&["in_gain"], 0.4, 0.0, 1.0)?,
        out_gain: o.num_in(&["out_gain"], 0.74, 0.0, 1e9)?,
        delay: o.num_in(&["delay"], 3.0, 0.0, 5.0)?,
        decay: o.num_in(&["decay"], 0.4, 0.0, 0.99)?,
        speed: o.num_in(&["speed"], 0.5, 0.1, 2.0)?,
        triangle: o.choice(&["type"], &["sinusoidal", "triangular", "s", "t"], 1)? % 2 == 1,
        table: Vec::new(),
        mod_pos: 0,
        buf: Vec::new(),
        pos: 0,
    })
}

impl Dsp for Aphaser {
    fn setup(&mut self, rate: u32, channels: usize) -> Result<()> {
        let r = rate as f64;
        let dlen = ((self.delay * 0.001 * r + 0.5) as usize).max(1);
        let mlen = ((r / self.speed + 0.5) as usize).max(1);
        self.table = wave_table_int(self.triangle, mlen, 1.0, dlen as f64, PI / 2.0);
        self.buf = vec![vec![0.0; dlen]; channels];
        Ok(())
    }
    fn run(&mut self, ch: &mut [Vec<f32>], _ctx: &Ctx) {
        let n = ch.first().map_or(0, |c| c.len());
        let mlen = self.table.len();
        let dlen = self.buf.first().map_or(1, |b| b.len());
        for (x, buf) in ch.iter_mut().zip(self.buf.iter_mut()) {
            let mut pos = self.pos;
            let mut mp = self.mod_pos;
            for s in x.iter_mut() {
                // The output is written in the stream's sample type (f32) before it is
                // fed back, which keeps the recursion identical to a float pipeline.
                let v = *s as f64 * self.in_gain + buf[(pos + self.table[mp]) % dlen] * self.decay;
                mp += 1;
                if mp == mlen {
                    mp = 0;
                }
                pos += 1;
                if pos == dlen {
                    pos = 0;
                }
                buf[pos] = v;
                *s = (v * self.out_gain) as f32;
            }
        }
        if !ch.is_empty() {
            self.pos = (self.pos + n) % dlen;
            self.mod_pos = (self.mod_pos + n) % mlen;
        }
    }
}

// ---------------------------------------------------------------------------------------
// tremolo / vibrato
// ---------------------------------------------------------------------------------------

struct Tremolo {
    freq: f64,
    depth: f64,
    table: Vec<f64>,
    index: usize,
}

fn make_tremolo(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    double(Tremolo {
        freq: o.num_in(&["f"], 5.0, 0.1, 20000.0)?,
        depth: o.num_in(&["d"], 0.5, 0.0, 1.0)?,
        table: Vec::new(),
        index: 0,
    })
}

impl Dsp64 for Tremolo {
    fn setup(&mut self, rate: u32, _channels: usize) -> Result<()> {
        let r = rate as f64;
        let size = lrint(r / self.freq + 0.5).max(1) as usize;
        let offset = 1.0 - self.depth / 2.0;
        self.table =
            (0..size).map(|i| (2.0 * PI * i as f64 * self.freq / r).cos() * (1.0 - offset.abs()) + offset).collect();
        Ok(())
    }
    fn run(&mut self, ch: &mut [Vec<f64>], _ctx: &Ctx) {
        let n = ch.first().map_or(0, |c| c.len());
        let size = self.table.len();
        for x in ch.iter_mut() {
            let mut idx = self.index;
            for s in x.iter_mut() {
                *s *= self.table[idx];
                idx += 1;
                if idx == size {
                    idx = 0;
                }
            }
        }
        if !ch.is_empty() {
            self.index = (self.index + n) % size;
        }
    }
}

struct Vibrato {
    freq: f64,
    depth: f64,
    table: Vec<f64>,
    index: usize,
    buf: Vec<Vec<f64>>,
    pos: usize,
}

fn make_vibrato(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    double(Vibrato {
        freq: o.num_in(&["f"], 5.0, 0.1, 20000.0)?,
        depth: o.num_in(&["d"], 0.5, 0.0, 1.0)?,
        table: Vec::new(),
        index: 0,
        buf: Vec::new(),
        pos: 0,
    })
}

impl Dsp64 for Vibrato {
    fn setup(&mut self, rate: u32, channels: usize) -> Result<()> {
        let r = rate as f64;
        let size = lrint(r * 0.005 + 0.5).max(1) as usize;
        let tlen = lrint(r / self.freq + 0.5).max(1) as usize;
        self.table = wave_table(false, tlen, 0.0, self.depth * (size as f64 - 1.0), 3.0 * PI / 2.0);
        self.buf = vec![vec![0.0; size]; channels];
        Ok(())
    }
    fn run(&mut self, ch: &mut [Vec<f64>], _ctx: &Ctx) {
        let n = ch.first().map_or(0, |c| c.len());
        let size = self.buf.first().map_or(1, |b| b.len());
        let tlen = self.table.len();
        for (x, buf) in ch.iter_mut().zip(self.buf.iter_mut()) {
            let mut pos = self.pos;
            let mut idx = self.index;
            for s in x.iter_mut() {
                let d = self.table[idx];
                let int = d.floor();
                let frac = d - int;
                let mut i1 = pos + int as usize;
                if i1 >= size {
                    i1 -= size;
                }
                let mut i2 = i1 + 1;
                if i2 >= size {
                    i2 -= size;
                }
                let input = *s as f64;
                *s = buf[i1] + frac * (buf[i2] - buf[i1]);
                buf[pos] = input;
                pos += 1;
                if pos == size {
                    pos = 0;
                }
                idx += 1;
                if idx == tlen {
                    idx = 0;
                }
            }
        }
        if !ch.is_empty() {
            self.pos = (self.pos + n) % size;
            self.index = (self.index + n) % tlen;
        }
    }
}

// ---------------------------------------------------------------------------------------
// stereowiden / extrastereo
// ---------------------------------------------------------------------------------------

struct StereoWiden {
    delay_ms: f32,
    feedback: f32,
    crossfeed: f32,
    drymix: f32,
    buf: Vec<[f32; 2]>,
    pos: usize,
}

fn make_stereowiden(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    simple(StereoWiden {
        delay_ms: o.num_in(&["delay"], 20.0, 1.0, 100.0)? as f32,
        feedback: o.num_in(&["feedback"], 0.3, 0.0, 0.9)? as f32,
        crossfeed: o.num_in(&["crossfeed"], 0.3, 0.0, 0.8)? as f32,
        drymix: o.num_in(&["drymix"], 0.8, 0.0, 1.0)? as f32,
        buf: Vec::new(),
        pos: 0,
    })
}

impl Dsp for StereoWiden {
    fn channels(&self) -> Option<u16> {
        Some(2)
    }
    fn setup(&mut self, rate: u32, channels: usize) -> Result<()> {
        need_stereo(channels, "stereowiden")?;
        let len = ((self.delay_ms * rate as f32 / 1000.0) as usize).max(1);
        self.buf = vec![[0.0; 2]; len];
        Ok(())
    }
    fn run(&mut self, ch: &mut [Vec<f32>], _ctx: &Ctx) {
        let Some((l, r)) = stereo(ch) else { return };
        let len = self.buf.len();
        let mut pos = self.pos;
        for (l, r) in l.iter_mut().zip(r.iter_mut()) {
            let (left, right) = (*l, *r);
            let [dl, dr] = self.buf[pos];
            *l = self.drymix * left - self.crossfeed * right - self.feedback * dr;
            *r = self.drymix * right - self.crossfeed * left - self.feedback * dl;
            self.buf[pos] = [left, right];
            pos += 1;
            if pos == len {
                pos = 0;
            }
        }
        self.pos = pos;
    }
    fn command(&mut self, name: &str, arg: &str) -> Result<()> {
        let v = parse_num(arg)? as f32;
        match name {
            "feedback" => self.feedback = v.clamp(0.0, 0.9),
            "crossfeed" => self.crossfeed = v.clamp(0.0, 0.8),
            "drymix" => self.drymix = v.clamp(0.0, 1.0),
            _ => return Err(Error::arg(format!("stereowiden: unknown command '{name}'"))),
        }
        Ok(())
    }
}

struct ExtraStereo {
    m: f32,
    clip: bool,
}

fn make_extrastereo(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    simple(ExtraStereo { m: o.num_in(&["m"], 2.5, -10.0, 10.0)? as f32, clip: o.flag(&["c"], true) })
}

impl Dsp for ExtraStereo {
    fn channels(&self) -> Option<u16> {
        Some(2)
    }
    fn setup(&mut self, _rate: u32, channels: usize) -> Result<()> {
        need_stereo(channels, "extrastereo")
    }
    fn run(&mut self, ch: &mut [Vec<f32>], _ctx: &Ctx) {
        let Some((l, r)) = stereo(ch) else { return };
        let m = self.m;
        for (l, r) in l.iter_mut().zip(r.iter_mut()) {
            let avg = (*l + *r) / 2.0;
            *l = avg + m * (*l - avg);
            *r = avg + m * (*r - avg);
        }
        if self.clip {
            for v in l.iter_mut().chain(r.iter_mut()) {
                *v = v.clamp(-1.0, 1.0);
            }
        }
    }
    fn command(&mut self, name: &str, arg: &str) -> Result<()> {
        match name {
            "m" => self.m = (parse_num(arg)? as f32).clamp(-10.0, 10.0),
            "c" => self.clip = parse_num(arg)? != 0.0,
            _ => return Err(Error::arg(format!("extrastereo: unknown command '{name}'"))),
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// stereotools
// ---------------------------------------------------------------------------------------

struct StereoTools {
    level_in: f64,
    level_out: f64,
    balance_in: f64,
    balance_out: f64,
    softclip: bool,
    mutel: bool,
    muter: bool,
    phasel: bool,
    phaser: bool,
    mode: usize,
    slev: f64,
    sbal: f64,
    mlev: f64,
    mpan: f64,
    base: f64,
    delay: f64,
    sc_level: f64,
    phase: f64,
    bmode_in: usize,
    bmode_out: usize,
    rate: f64,
    buf: Vec<f64>,
    pos: usize,
}

fn make_stereotools(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    const MODES: &[&str] =
        &["lr>lr", "lr>ms", "ms>lr", "lr>ll", "lr>rr", "lr>l+r", "lr>rl", "ms>ll", "ms>rr", "ms>rl", "lr>l-r"];
    const BM: &[&str] = &["balance", "amplitude", "power"];
    let lv = |n: &str| o.num_in(&[n], 1.0, 0.015625, 64.0);
    let bal = |n: &str| o.num_in(&[n], 0.0, -1.0, 1.0);
    double(StereoTools {
        level_in: lv("level_in")?,
        level_out: lv("level_out")?,
        balance_in: bal("balance_in")?,
        balance_out: bal("balance_out")?,
        softclip: o.flag(&["softclip"], false),
        mutel: o.flag(&["mutel"], false),
        muter: o.flag(&["muter"], false),
        phasel: o.flag(&["phasel"], false),
        phaser: o.flag(&["phaser"], false),
        mode: o.choice(&["mode"], MODES, 0)?,
        slev: lv("slev")?,
        sbal: bal("sbal")?,
        mlev: lv("mlev")?,
        mpan: bal("mpan")?,
        base: bal("base")?,
        delay: o.num_in(&["delay"], 0.0, -20.0, 20.0)?,
        sc_level: o.num_in(&["sclevel"], 1.0, 1.0, 100.0)?,
        phase: o.num_in(&["phase"], 0.0, 0.0, 360.0)?,
        bmode_in: o.choice(&["bmode_in"], BM, 0)?,
        bmode_out: o.choice(&["bmode_out"], BM, 0)?,
        rate: 0.0,
        buf: Vec::new(),
        pos: 0,
    })
}

/// Per-channel gains of a balance control in one of the three laws.
fn balance_gains(mode: usize, bal: f64) -> (f64, f64) {
    match mode {
        1 => {
            // amplitude: constant amplitude sum, 2x at the extremes
            ((1.0 - bal).min(2.0), (1.0 + bal).min(2.0))
        }
        2 => {
            // power: one side is attenuated, the other boosted by the reciprocal
            if bal < 0.0 {
                let r = (1.0 + bal).max(0.5);
                (1.0 / r, r)
            } else {
                let l = (1.0 - bal).max(0.5);
                (l, 1.0 / l)
            }
        }
        _ => (1.0 - bal.max(0.0), 1.0 + bal.min(0.0)),
    }
}

impl Dsp64 for StereoTools {
    fn channels(&self) -> Option<u16> {
        Some(2)
    }
    fn setup(&mut self, rate: u32, channels: usize) -> Result<()> {
        need_stereo(channels, "stereotools")?;
        self.rate = rate as f64;
        // 20 ms of interleaved history, rounded up to an even length.
        let len = 2 * (rate as usize / 10).max(2);
        self.buf = vec![0.0; len];
        Ok(())
    }
    fn run(&mut self, ch: &mut [Vec<f64>], _ctx: &Ctx) {
        let Some((cl, cr)) = stereo(ch) else { return };
        let sb = if self.base < 0.0 { self.base * 0.5 } else { self.base };
        let sbal = 1.0 + self.sbal;
        let mpan = 1.0 + self.mpan;
        let (slev, mlev) = (self.slev, self.mlev);
        let ph = self.phase / 180.0 * PI;
        let (pc, ps) = (ph.cos(), ph.sin());
        let (bil, bir) = balance_gains(self.bmode_in, self.balance_in);
        let (bol, bor) = balance_gains(self.bmode_out, self.balance_out);
        let sc = self.sc_level;
        let inv_atan = 1.0 / sc.atan();
        let len = self.buf.len();
        let mut nbuf = (self.rate * (self.delay.abs() / 1000.0)) as usize;
        nbuf -= nbuf % 2;
        let nbuf = nbuf.min(len - 2);
        let ml = if self.mutel { 0.0 } else { 1.0 } * if self.phasel { -1.0 } else { 1.0 };
        let mr = if self.muter { 0.0 } else { 1.0 } * if self.phaser { -1.0 } else { 1.0 };
        let mut pos = self.pos;
        for (xl, xr) in cl.iter_mut().zip(cr.iter_mut()) {
            let mut l = *xl as f64 * self.level_in * bil;
            let mut r = *xr as f64 * self.level_in * bir;
            if self.softclip {
                l = inv_atan * (l * sc).atan();
                r = inv_atan * (r * sc).atan();
            }
            match self.mode {
                0 => {
                    let m = (l + r) * 0.5;
                    let s = (l - r) * 0.5;
                    l = m * mlev * (2.0 - mpan).min(1.0) + s * slev * (2.0 - sbal).min(1.0);
                    r = m * mlev * mpan.min(1.0) - s * slev * sbal.min(1.0);
                }
                1 => {
                    let a = l * (2.0 - sbal).min(1.0);
                    let b = r * sbal.min(1.0);
                    l = 0.5 * (a + b) * mlev;
                    r = 0.5 * (a - b) * slev;
                }
                2 => {
                    let a = l * mlev * (2.0 - mpan).min(1.0) + r * slev * (2.0 - sbal).min(1.0);
                    let b = l * mlev * mpan.min(1.0) - r * slev * sbal.min(1.0);
                    l = a;
                    r = b;
                }
                3 => r = l,
                4 => l = r,
                5 => {
                    l = (l + r) * 0.5;
                    r = l;
                }
                6 => {
                    let a = l;
                    l = r;
                    r = a;
                    let m = (l + r) * 0.5;
                    let s = (l - r) * 0.5;
                    l = m * mlev * (2.0 - mpan).min(1.0) + s * slev * (2.0 - sbal).min(1.0);
                    r = m * mlev * mpan.min(1.0) - s * slev * sbal.min(1.0);
                }
                7 => {
                    l = l * mlev * (2.0 - mpan).min(1.0) + r * slev * (2.0 - sbal).min(1.0);
                    r = l;
                }
                8 => {
                    r = l * mlev * mpan.min(1.0) - r * slev * sbal.min(1.0);
                    l = r;
                }
                9 => {
                    let a = l * mlev * (2.0 - mpan).min(1.0) + r * slev * (2.0 - sbal).min(1.0);
                    let b = l * mlev * mpan.min(1.0) - r * slev * sbal.min(1.0);
                    l = b;
                    r = a;
                }
                _ => {
                    l = (l - r) * 0.5;
                    r = l;
                }
            }
            l *= ml;
            r *= mr;
            self.buf[pos] = l;
            self.buf[pos + 1] = r;
            if self.delay > 0.0 {
                r = self.buf[(pos + len - nbuf + 1) % len];
            } else if self.delay < 0.0 {
                l = self.buf[(pos + len - nbuf) % len];
            }
            let a = l + sb * l - sb * r;
            let b = r + sb * r - sb * l;
            l = a * pc - b * ps;
            r = a * ps + b * pc;
            pos = (pos + 2) % len;
            *xl = l * self.level_out * bol;
            *xr = r * self.level_out * bor;
        }
        self.pos = pos;
    }
}

// ---------------------------------------------------------------------------------------
// crystalizer
// ---------------------------------------------------------------------------------------

struct Crystalizer {
    mult: f32,
    clip: bool,
    prev: Vec<f32>,
}

fn make_crystalizer(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    simple(Crystalizer {
        mult: o.num_in(&["i"], 2.0, -10.0, 10.0)? as f32,
        clip: o.flag(&["c"], true),
        prev: Vec::new(),
    })
}

impl Dsp for Crystalizer {
    fn setup(&mut self, _rate: u32, channels: usize) -> Result<()> {
        self.prev = vec![0.0; channels];
        Ok(())
    }
    fn run(&mut self, ch: &mut [Vec<f32>], _ctx: &Ctx) {
        let m = self.mult.abs();
        let inverse = self.mult < 0.0;
        for (x, prev) in ch.iter_mut().zip(self.prev.iter_mut()) {
            let mut p = *prev;
            if inverse {
                // Undo `y = x + (x - x[-1]) * m`.
                let scale = 1.0 / (1.0 + m);
                for s in x.iter_mut() {
                    let v = (*s + p * m) * scale;
                    p = v;
                    *s = v;
                }
            } else {
                for s in x.iter_mut() {
                    let cur = *s;
                    *s = cur + (cur - p) * m;
                    p = cur;
                }
            }
            *prev = p;
            if self.clip {
                for s in x.iter_mut() {
                    *s = s.clamp(-1.0, 1.0);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// dcshift
// ---------------------------------------------------------------------------------------

struct DcShift {
    shift: f64,
    limiter_gain: f64,
}

fn make_dcshift(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    simple(DcShift {
        shift: o.num_in(&["shift"], 0.0, -1.0, 1.0)?,
        limiter_gain: o.num_in(&["limitergain"], 0.0, 0.0, 1.0)?,
    })
}

impl Dsp for DcShift {
    fn run(&mut self, ch: &mut [Vec<f32>], _ctx: &Ctx) {
        let shift = self.shift;
        if self.limiter_gain > 0.0 {
            // With the limiter engaged, peaks that would clip are held at the threshold
            // `1 - (|shift| - limitergain)` (this is what ffmpeg's dcshift produces).
            let thr = 1.0 - (shift.abs() - self.limiter_gain);
            for x in ch.iter_mut() {
                for s in x.iter_mut() {
                    let d = *s as f64;
                    let v = if shift > 0.0 && d > thr {
                        thr
                    } else if shift < 0.0 && d < -thr {
                        -thr
                    } else {
                        d + shift
                    };
                    *s = v.clamp(-1.0, 1.0) as f32;
                }
            }
        } else {
            for x in ch.iter_mut() {
                for s in x.iter_mut() {
                    *s = ((*s as f64 + shift).clamp(-1.0, 1.0)) as f32;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// asoftclip
// ---------------------------------------------------------------------------------------

struct SoftClip {
    kind: usize,
    threshold: f64,
    output: f64,
    param: f64,
}

fn make_asoftclip(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    const TYPES: &[&str] = &["tanh", "atan", "cubic", "exp", "alg", "quintic", "sin", "erf", "hard"];
    let kind = match o.raw(&["type"]).map(|s| s.trim()) {
        Some("-1") => 8,
        _ => o.choice(&["type"], TYPES, 0)?,
    };
    let _ = o.int_in(&["oversample"], 1, 1, 64)?;
    simple(SoftClip {
        kind,
        threshold: o.num_in(&["threshold"], 1.0, 0.000001, 1.0)?,
        output: o.num_in(&["output"], 1.0, 0.000001, 16.0)?,
        param: o.num_in(&["param"], 1.0, 0.01, 3.0)?,
    })
}

/// Error function (Abramowitz & Stegun 7.1.26 refined with a series / continued
/// fraction: accurate to ~1e-15).
fn erf(x: f64) -> f64 {
    let a = x.abs();
    if a < 2.5 {
        // Maclaurin series
        let mut sum = a;
        let mut term = a;
        let mut n = 0.0;
        loop {
            n += 1.0;
            term *= -a * a / n;
            let add = term / (2.0 * n + 1.0);
            sum += add;
            if add.abs() < 1e-17 * sum.abs() || n > 200.0 {
                break;
            }
        }
        (2.0 / PI.sqrt() * sum).copysign(x)
    } else {
        // continued fraction for erfc
        let mut f = 0.0;
        for k in (1..=60).rev() {
            f = k as f64 / 2.0 / (a + f);
        }
        let erfc = (-a * a).exp() / (PI.sqrt() * (a + f));
        (1.0 - erfc).copysign(x)
    }
}

impl Dsp for SoftClip {
    fn run(&mut self, ch: &mut [Vec<f32>], _ctx: &Ctx) {
        let factor = 1.0 / self.threshold;
        let gain = self.output * self.threshold;
        let p = self.param;
        let kind = self.kind;
        for x in ch.iter_mut() {
            for s in x.iter_mut() {
                let v = *s as f64 * factor;
                let y = match kind {
                    0 => (v * p).tanh(),
                    1 => 2.0 / PI * (v * p).atan(),
                    2 => {
                        if v.abs() >= 1.5 {
                            v.signum()
                        } else {
                            v - 0.1481 * v.powi(3)
                        }
                    }
                    3 => 2.0 / (1.0 + (-2.0 * v).exp()) - 1.0,
                    4 => v / (p + v * v).sqrt(),
                    5 => {
                        if v.abs() >= 1.25 {
                            v.signum()
                        } else {
                            v - 0.08192 * v.powi(5)
                        }
                    }
                    6 => {
                        if v.abs() >= PI / 2.0 {
                            v.signum()
                        } else {
                            v.sin()
                        }
                    }
                    7 => erf(v),
                    _ => v.clamp(-1.0, 1.0),
                };
                *s = (y * gain) as f32;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// haas
// ---------------------------------------------------------------------------------------

struct Haas {
    level_in: f64,
    level_out: f64,
    side_gain: f64,
    middle_source: usize,
    middle_phase: bool,
    delay_ms: [f64; 2],
    balance: [f64; 2],
    gain: [f64; 2],
    phase: [bool; 2],
    delay: [usize; 2],
    buf: Vec<f64>,
    pos: usize,
}

fn make_haas(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let lv = |n: &str| o.num_in(&[n], 1.0, 0.015625, 64.0);
    double(Haas {
        level_in: lv("level_in")?,
        level_out: lv("level_out")?,
        side_gain: lv("side_gain")?,
        middle_source: o.choice(&["middle_source"], &["left", "right", "mid", "side"], 2)?,
        middle_phase: o.flag(&["middle_phase"], false),
        delay_ms: [o.num_in(&["left_delay"], 2.05, 0.0, 40.0)?, o.num_in(&["right_delay"], 2.12, 0.0, 40.0)?],
        balance: [o.num_in(&["left_balance"], -1.0, -1.0, 1.0)?, o.num_in(&["right_balance"], 1.0, -1.0, 1.0)?],
        gain: [lv("left_gain")?, lv("right_gain")?],
        phase: [o.flag(&["left_phase"], false), o.flag(&["right_phase"], true)],
        delay: [0; 2],
        buf: Vec::new(),
        pos: 0,
    })
}

impl Dsp64 for Haas {
    fn channels(&self) -> Option<u16> {
        Some(2)
    }
    fn setup(&mut self, rate: u32, channels: usize) -> Result<()> {
        need_stereo(channels, "haas")?;
        let min = (rate as f64 * 0.051) as usize;
        self.buf = vec![0.0; min.max(2).next_power_of_two()];
        for i in 0..2 {
            self.delay[i] = (self.delay_ms[i] * 0.001 * rate as f64) as usize;
        }
        Ok(())
    }
    fn run(&mut self, ch: &mut [Vec<f64>], _ctx: &Ctx) {
        let Some((cl, cr)) = stereo(ch) else { return };
        let mask = self.buf.len() - 1;
        let sign = |p: bool| if p { -1.0 } else { 1.0 };
        // Each delayed copy of the middle signal is panned by its balance and added
        // with opposite polarity to the two channels (a pure side signal).
        let b0 = (self.balance[0] + 1.0) * 0.5;
        let b1 = (self.balance[1] + 1.0) * 0.5;
        let g0 = self.gain[0] * sign(self.phase[0]) * self.side_gain;
        let g1 = self.gain[1] * sign(self.phase[1]) * self.side_gain;
        let mp = sign(self.middle_phase);
        let mut pos = self.pos;
        for (xl, xr) in cl.iter_mut().zip(cr.iter_mut()) {
            let (l, r) = (*xl as f64, *xr as f64);
            let mid = match self.middle_source {
                0 => l,
                1 => r,
                2 => (l + r) * 0.5,
                _ => (l - r) * 0.5,
            } * self.level_in;
            self.buf[pos] = mid;
            let mid_out = mid * mp;
            let s0 = self.buf[(pos + mask + 1 - self.delay[0]) & mask] * g0;
            let s1 = self.buf[(pos + mask + 1 - self.delay[1]) & mask] * g1;
            let side_l = s1 * b1 - s0 * b0;
            let side_r = s0 * (1.0 - b0) - s1 * (1.0 - b1);
            *xl = (mid_out + side_l) * self.level_out;
            *xr = (mid_out + side_r) * self.level_out;
            pos = (pos + 1) & mask;
        }
        self.pos = pos;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    const R: u32 = 44100;

    fn stereo_prog(n: usize) -> Vec<Vec<f32>> {
        vec![program(1, R, n), program(2, R, n)]
    }

    /// Compare with ffmpeg; returns the worst-channel SNR in dB (None without ffmpeg).
    fn ffmpeg_snr(name: &str, args: &str, rate: u32, input: &[Vec<f32>]) -> Option<f64> {
        let af = if args.is_empty() { name.to_string() } else { format!("{name}={args}") };
        let theirs = ffmpeg_af(&af, rate, input)?;
        let ours = run(name, args, rate, input, Chunk::Random(5));
        assert_eq!(ours.samples(), theirs[0].len(), "{af}: output length");
        let mut worst = f64::INFINITY;
        let mut maxd = 0.0f64;
        for (x, y) in ours.planes.iter().zip(&theirs) {
            worst = worst.min(snr_db(y, x));
            maxd = maxd.max(max_abs_diff(x, y));
        }
        eprintln!("{af}: SNR vs ffmpeg {worst:.1} dB, max abs diff {maxd:.3e}");
        Some(worst)
    }

    #[test]
    fn wave_tables() {
        let t = wave_table(false, 8, 0.0, 2.0, 0.0);
        assert!((t[0] - 1.0).abs() < 1e-12 && (t[2] - 2.0).abs() < 1e-12 && t[6].abs() < 1e-12);
        let t = wave_table(true, 8, 0.0, 1.0, 0.0);
        assert_eq!(t, vec![0.5, 0.75, 1.0, 0.75, 0.5, 0.25, 0.0, 0.25]);
        let t = wave_table(false, 100, 3.0, 9.0, 3.0 * PI / 2.0);
        assert!((t[0] - 3.0).abs() < 1e-9 && (t[50] - 9.0).abs() < 1e-9);
        assert_eq!(lrint(240.5), 240);
        assert_eq!(lrint(221.5), 222);
        assert_eq!(lrint(8820.7), 8821);
        assert!((erf(0.5) - 0.5204998778130465).abs() < 1e-14);
        assert!((erf(-3.0) + 0.9999779095030014).abs() < 1e-14);
    }

    #[test]
    fn aecho_impulse_and_tail() {
        let mut x = vec![0.0f32; 3000];
        x[0] = 0.5;
        let r = run_chunk_invariant("aecho", "0.8:0.9:10|20:0.3|0.25", R, &[x]);
        assert_eq!(r.samples(), 3000 + 882);
        let y = &r.planes[0];
        assert!((y[0] - 0.36).abs() < 1e-7 && (y[441] - 0.135).abs() < 1e-7 && (y[882] - 0.1125).abs() < 1e-7);
        assert_eq!(y.iter().filter(|v| v.abs() > 1e-9).count(), 3);
        // the tail carries the echo of the last samples
        let x = vec![vec![0.25f32; 100]];
        let r = run("aecho", "1:1:10:0.5", R, &x, Chunk::Whole);
        assert_eq!(r.samples(), 100 + 441);
        assert!((r.planes[0][500] - 0.125).abs() < 1e-7 && r.planes[0][99] == 0.25);
        assert!(registry().make_filter("aecho", "0.8:0.9:10|20:0.3").is_err());
    }

    #[test]
    fn aecho_vs_ffmpeg() {
        let x = stereo_prog(30000);
        assert_matches_ffmpeg("aecho", "0.8:0.88:60:0.4", R, &x, 2e-6, 0);
        assert_matches_ffmpeg("aecho", "0.6:0.3:25|180.5:0.5|0.3", 48000, &x, 2e-6, 0);
    }

    #[test]
    fn chorus_vs_ffmpeg() {
        let x = stereo_prog(40000);
        run_chunk_invariant("chorus", "0.5:0.9:50|60|40:0.4|0.32|0.3:0.25|0.4|0.3:2|2.3|1.3", R, &x);
        assert_matches_ffmpeg("chorus", "0.7:0.9:55:0.4:0.25:2", R, &x, 2e-6, 0);
        assert_matches_ffmpeg("chorus", "0.5:0.9:50|60|40:0.4|0.32|0.3:0.25|0.4|0.3:2|2.3|1.3", R, &x, 2e-6, 0);
        assert!(registry().make_filter("chorus", "0.5:0.9:50|60:0.4:0.25:2").is_err());
        assert!(registry().make_filter("chorus", "").is_err());
    }

    #[test]
    fn flanger_vs_ffmpeg() {
        let x = stereo_prog(60000);
        run_chunk_invariant("flanger", "", R, &x);
        for args in [
            "",
            "delay=5",
            "delay=5:depth=4:regen=40:width=60:speed=2:shape=triangular:phase=50:interp=quadratic",
            "regen=-70:speed=7",
        ] {
            if let Some(snr) = ffmpeg_snr("flanger", args, R, &x) {
                assert!(snr > 100.0, "flanger={args}: {snr} dB");
            }
        }
    }

    #[test]
    fn aphaser_vs_ffmpeg() {
        let x = stereo_prog(60000);
        run_chunk_invariant("aphaser", "", R, &x);
        for args in ["", "in_gain=0.6:out_gain=0.8:delay=2:decay=0.6:speed=1.5:type=s"] {
            if let Some(snr) = ffmpeg_snr("aphaser", args, R, &x) {
                assert!(snr > 100.0, "aphaser={args}: {snr} dB");
            }
        }
    }

    #[test]
    fn tremolo_shape_and_ffmpeg() {
        let x = vec![vec![1.0f32; 20000]];
        let r = run_chunk_invariant("tremolo", "", R, &x);
        let y = &r.planes[0];
        assert!((y[0] - 1.0).abs() < 1e-7 && (y[2205] - 0.75).abs() < 1e-6 && (y[4410] - 0.5).abs() < 1e-6);
        assert!((y[8820] - 1.0).abs() < 1e-7);
        let x = stereo_prog(30000);
        assert_matches_ffmpeg("tremolo", "", R, &x, 1e-6, 0);
        assert_matches_ffmpeg("tremolo", "f=7.3:d=0.9", 48000, &x, 1e-6, 0);
        // depth 0 is the identity
        let r = run("tremolo", "d=0", R, &x, Chunk::Random(1));
        assert_eq!(r.planes, x);
    }

    #[test]
    fn vibrato_vs_ffmpeg() {
        let x = stereo_prog(40000);
        run_chunk_invariant("vibrato", "", R, &x);
        for (args, rate) in [("", R), ("f=100:d=1", 48000), ("f=3.3:d=0.2", 22050)] {
            if let Some(snr) = ffmpeg_snr("vibrato", args, rate, &x) {
                assert!(snr > 100.0, "vibrato={args}: {snr} dB");
            }
        }
        // the pitch really wobbles: a steady tone gets side bands
        let x = vec![sine(1000.0, R, 44100, 0.5)];
        let r = run("vibrato", "f=5:d=1", R, &x, Chunk::Whole);
        let a = tone_amplitude(&r.planes[0][2000..], 1000.0, R as f64);
        assert!(a < 0.45, "carrier should lose energy to side bands: {a}");
    }

    #[test]
    fn stereowiden_and_extrastereo() {
        let x = stereo_prog(30000);
        run_chunk_invariant("stereowiden", "", R, &x);
        assert_matches_ffmpeg("stereowiden", "", R, &x, 1e-6, 0);
        assert_matches_ffmpeg("stereowiden", "delay=7.5:feedback=0.6:crossfeed=0.1:drymix=1", 48000, &x, 1e-6, 0);
        run_chunk_invariant("extrastereo", "", R, &x);
        assert_matches_ffmpeg("extrastereo", "", R, &x, 1e-6, 0);
        assert_matches_ffmpeg("extrastereo", "m=-1.5:c=0", R, &x, 1e-6, 0);
        // m=1 is the identity
        let r = run("extrastereo", "m=1", R, &x, Chunk::Random(9));
        assert!(max_abs_diff(&r.planes[0], &x[0]) < 1e-7);
        // stereo only
        let mono = vec![x[0].clone()];
        for f in ["stereowiden", "extrastereo", "stereotools", "haas"] {
            assert!(run_graph(f, "", &[In { rate: R, planes: &mono, start: 0 }], Chunk::Whole).is_err(), "{f} mono");
        }
    }

    #[test]
    fn stereotools_vs_ffmpeg() {
        let x = stereo_prog(20000);
        let r = run_chunk_invariant("stereotools", "", R, &x);
        assert!(max_abs_diff(&r.planes[0], &x[0]) < 1e-7 && max_abs_diff(&r.planes[1], &x[1]) < 1e-7);
        for args in [
            "",
            "level_in=1.5:level_out=0.7:balance_in=0.3:balance_out=-0.4",
            "mode=lr>ms:slev=1.3:mlev=0.8:sbal=0.2",
            "mode=ms>lr:mpan=-0.3:sbal=0.5",
            "mode=lr>ll",
            "mode=lr>rr",
            "mode=lr>l+r",
            "mode=lr>rl:mlev=0.9:slev=1.2",
            "mode=ms>ll:mlev=0.7",
            "mode=ms>rr:slev=0.6",
            "mode=ms>rl",
            "mode=lr>l-r",
            "softclip=1:sclevel=4:level_in=3",
            "mutel=1:phaser=1",
            "muter=1:phasel=1",
            "base=0.5:phase=90",
            "base=-0.7:phase=215",
            "delay=7",
            "delay=-11.3",
            "slev=2:sbal=-0.6:mlev=0.5:mpan=0.4",
            "bmode_in=amplitude:balance_in=0.4:bmode_out=power:balance_out=-0.3",
            "bmode_in=power:balance_in=-0.8:bmode_out=amplitude:balance_out=0.6",
        ] {
            if let Some(snr) = ffmpeg_snr("stereotools", args, R, &x) {
                assert!(snr > 110.0, "stereotools={args}: {snr} dB");
            }
        }
    }

    #[test]
    fn crystalizer_vs_ffmpeg() {
        let x = vec![vec![0.1f32, 0.3, 0.2, -0.4, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0]];
        let r = run("crystalizer", "", R, &x, Chunk::Fixed(3));
        let want = [0.3, 0.7, 0.0, -1.0, 1.0, 0.5, 0.5, -1.0, 0.0, 0.0];
        for (a, b) in r.planes[0].iter().zip(want) {
            assert!((a - b).abs() < 1e-6);
        }
        let x = stereo_prog(20000);
        run_chunk_invariant("crystalizer", "i=3", R, &x);
        assert_matches_ffmpeg("crystalizer", "", R, &x, 1e-6, 0);
        assert_matches_ffmpeg("crystalizer", "i=-2", R, &x, 1e-6, 0);
        assert_matches_ffmpeg("crystalizer", "i=5.5:c=0", R, &x, 2e-6, 0);
        // the negative intensity undoes the positive one
        let a = run("crystalizer", "i=1.5:c=0", R, &x, Chunk::Whole);
        let b = run("crystalizer", "i=-1.5:c=0", R, &a.planes, Chunk::Whole);
        assert!(max_abs_diff(&b.planes[0], &x[0]) < 1e-5);
    }

    #[test]
    fn dcshift_vs_ffmpeg() {
        let x = vec![noise(3, 20000, 1.0), noise(4, 20000, 0.3)];
        let r = run_chunk_invariant("dcshift", "", R, &x);
        assert_eq!(r.planes, x);
        assert_matches_ffmpeg("dcshift", "0.25", R, &x, 1e-6, 0);
        assert_matches_ffmpeg("dcshift", "-0.6", R, &x, 1e-6, 0);
        assert_matches_ffmpeg("dcshift", "0.5:0.1", R, &x, 1e-6, 0);
        assert_matches_ffmpeg("dcshift", "-0.4:0.05", R, &x, 1e-6, 0);
    }

    #[test]
    fn asoftclip_vs_ffmpeg() {
        let x = vec![noise(5, 20000, 1.0), program(6, R, 20000)];
        run_chunk_invariant("asoftclip", "", R, &x);
        for t in ["hard", "tanh", "atan", "cubic", "exp", "alg", "quintic", "sin", "erf"] {
            assert_matches_ffmpeg("asoftclip", &format!("type={t}"), R, &x, 1e-6, 0);
            assert_matches_ffmpeg("asoftclip", &format!("type={t}:threshold=0.3:output=1.7:param=2.2"), R, &x, 2e-6, 0);
        }
        let r = run("asoftclip", "type=hard:threshold=0.5", R, &x, Chunk::Whole);
        assert!(peak(&r.planes[0]) <= 0.5 + 1e-7);
    }

    #[test]
    fn haas_basic() {
        let x = stereo_prog(20000);
        let r = run_chunk_invariant("haas", "", R, &x);
        assert_eq!(r.samples(), 20000);
        if let Some(snr) = ffmpeg_snr("haas", "", R, &x) {
            assert!(snr > 100.0, "haas: {snr} dB");
        }
        if let Some(snr) = ffmpeg_snr(
            "haas",
            "level_in=1.2:level_out=0.8:side_gain=0.7:middle_source=left:middle_phase=1:left_delay=5:left_balance=-0.5:left_gain=1.3:left_phase=1:right_delay=9:right_balance=0.3:right_gain=0.6:right_phase=0",
            R,
            &x,
        ) {
            assert!(snr > 100.0, "haas custom: {snr} dB");
        }
    }

    #[test]
    fn empty_frames_are_harmless() {
        let x = stereo_prog(100);
        let empty: Vec<Vec<f32>> = vec![Vec::new(), Vec::new()];
        for (f, a) in [
            ("aecho", ""),
            ("chorus", "0.5:0.9:50:0.4:0.25:2"),
            ("flanger", ""),
            ("aphaser", ""),
            ("tremolo", ""),
            ("vibrato", ""),
            ("stereowiden", ""),
            ("extrastereo", ""),
            ("stereotools", ""),
            ("crystalizer", ""),
            ("dcshift", "0.1"),
            ("asoftclip", ""),
            ("haas", ""),
        ] {
            let r = run(f, a, R, &empty, Chunk::Whole);
            assert_eq!(r.planes.iter().map(|c| c.len()).sum::<usize>(), r.samples() * r.planes.len());
            let r = run(f, a, R, &x, Chunk::Fixed(1));
            assert!(r.samples() >= 100, "{f}");
            r.assert_contiguous();
        }
    }
}
