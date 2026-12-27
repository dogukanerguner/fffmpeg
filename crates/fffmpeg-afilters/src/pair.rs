//! Filters that take two streams sample by sample (`sidechaincompress`, `sidechaingate`,
//! `amultiply`) and the expression filter `aeval`.
use crate::dynamics::{compressor, gate, Keyed, COMPRESSOR_ARGS, GATE_ARGS};
use crate::util::{audio_inputs, desc, into_f64, layout_channels, pts_in_samples, pts_secs, FifoT, O};
use fffmpeg_core::expr::{Expr, ExprState};
use fffmpeg_core::{
    AudioData, AudioFormatPref, AudioFrame, Error, Filter, FilterOutput, Frame, LinkInfo, MediaType, Options, Registry,
    Result,
};

/// Works on a block of the first stream with the samples of the second at the same place.
trait Two: Send + 'static {
    const NAME: &'static str;
    /// Must both streams have the same channels?
    const SAME_LAYOUT: bool;
    fn start(&mut self, rate: u32);
    fn run(&mut self, main: &mut [Vec<f64>], other: &[Vec<f64>]);
}

/// Joins the streams by their sample position; the output ends with the shorter one.
struct Paired<T: Two> {
    inner: T,
    fifo: [FifoT<f64>; 2],
    eof: [bool; 2],
    /// Position of the next output sample and the layout of the first stream.
    next: i64,
    started: bool,
    mask: u64,
    rate: u32,
    done: bool,
}

fn paired<T: Two>(inner: T) -> Result<Box<dyn Filter>> {
    Ok(Box::new(Paired {
        inner,
        fifo: [FifoT::new(0), FifoT::new(0)],
        eof: [false; 2],
        next: 0,
        started: false,
        mask: 0,
        rate: 0,
        done: false,
    }))
}

impl<T: Two> Paired<T> {
    fn pump(&mut self, out: &mut FilterOutput) {
        let n = self.fifo[0].len().min(self.fifo[1].len());
        if n > 0 && !self.done {
            let take = |f: &mut FifoT<f64>| -> Vec<Vec<f64>> {
                let v = (0..f.channels()).map(|c| f.chan(c)[..n].to_vec()).collect();
                f.discard(n);
                v
            };
            let mut main = take(&mut self.fifo[0]);
            let other = take(&mut self.fifo[1]);
            self.inner.run(&mut main, &other);
            let mut a = AudioFrame::new(AudioData::F64(main), self.rate);
            a.pts = Some(self.next);
            a.channel_mask = self.mask;
            self.next += n as i64;
            out.push((0, Frame::Audio(a)));
        }
        if (0..2).any(|i| self.eof[i] && self.fifo[i].is_empty()) {
            self.done = true;
        }
    }
}

impl<T: Two> Filter for Paired<T> {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio; 2]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn takes_any_sample_format(&self) -> bool {
        true
    }
    fn audio_format_pref(&self) -> AudioFormatPref {
        AudioFormatPref::Float
    }
    fn audio_input_ref(&self, pad: usize) -> Option<(usize, bool)> {
        (pad != 0).then_some((0, T::SAME_LAYOUT))
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let first = audio_inputs(inputs, 2, T::NAME)?;
        if inputs[1].sample_rate != first.sample_rate || (T::SAME_LAYOUT && inputs[1].channels != first.channels) {
            return Err(Error::arg(format!("{}: the inputs differ in rate or layout", T::NAME)));
        }
        self.rate = first.sample_rate;
        for (f, i) in self.fifo.iter_mut().zip(inputs) {
            *f = FifoT::new(i.channels as usize);
        }
        self.inner.start(self.rate);
        Ok(vec![first])
    }
    fn push(&mut self, pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let (a, data) = into_f64(frame)?;
        let fifo = self.fifo.get_mut(pad).ok_or_else(|| Error::arg("filter has two inputs"))?;
        if data.len() != fifo.channels() {
            return Err(Error::invalid(format!("{}: the channel count changed", T::NAME)));
        }
        if pad == 0 {
            self.mask = a.channel_mask;
            if !self.started {
                self.started = true;
                self.next = pts_in_samples(&a).unwrap_or(0);
            }
        }
        if !self.done {
            fifo.push(&data);
        }
        self.pump(out);
        Ok(())
    }
    fn input_eof(&mut self, pad: usize, out: &mut FilterOutput) -> Result<()> {
        if let Some(e) = self.eof.get_mut(pad) {
            *e = true;
        }
        self.pump(out);
        Ok(())
    }
    fn is_done(&self) -> bool {
        self.done
    }
}

struct SideCompress(crate::dynamics::Compressor);
struct SideGate(crate::dynamics::Gate);
struct Multiply;

impl Two for SideCompress {
    const NAME: &'static str = "sidechaincompress";
    const SAME_LAYOUT: bool = false;
    fn start(&mut self, rate: u32) {
        self.0.start(rate);
    }
    fn run(&mut self, main: &mut [Vec<f64>], other: &[Vec<f64>]) {
        let level = self.0.level_sc();
        self.0.run_keyed(main, Some(other), level);
    }
}

impl Two for SideGate {
    const NAME: &'static str = "sidechaingate";
    const SAME_LAYOUT: bool = false;
    fn start(&mut self, rate: u32) {
        self.0.start(rate);
    }
    fn run(&mut self, main: &mut [Vec<f64>], other: &[Vec<f64>]) {
        let level = self.0.level_sc();
        self.0.run_keyed(main, Some(other), level);
    }
}

impl Two for Multiply {
    const NAME: &'static str = "amultiply";
    const SAME_LAYOUT: bool = true;
    fn start(&mut self, _rate: u32) {}
    fn run(&mut self, main: &mut [Vec<f64>], other: &[Vec<f64>]) {
        for (m, o) in main.iter_mut().zip(other) {
            for (a, b) in m.iter_mut().zip(o) {
                *a *= b;
            }
        }
    }
}

// ---------------------------------------------------------------------------------------
// aeval
// ---------------------------------------------------------------------------------------

/// Every output channel is an expression of the input samples at the same time.
struct AEval {
    exprs: Vec<Expr>,
    states: Vec<ExprState>,
    /// Channels of the output: as many as the input has (`c=same`), as the layout given
    /// has, or one per expression.
    want: Want,
    n: i64,
}

enum Want {
    Same,
    Channels(usize),
}

const AEVAL_VARS: &[&str] = &["ch", "n", "nb_in_channels", "nb_out_channels", "t", "s"];

fn make_aeval(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let src = o.raw(&["exprs"]).ok_or_else(|| Error::arg("aeval: missing expressions"))?;
    let exprs = src
        .split('|')
        .filter(|e| !e.trim().is_empty())
        .map(|e| Expr::parse_with(e.trim(), AEVAL_VARS, &[("val", 1)]))
        .collect::<Result<Vec<_>>>()?;
    if exprs.is_empty() || exprs.len() > 64 {
        return Err(Error::arg("aeval: need between 1 and 64 channel expressions"));
    }
    let want = match o.raw(&["channel_layout", "c"]) {
        None => Want::Channels(exprs.len()),
        Some("same") => Want::Same,
        Some(l) => Want::Channels(
            layout_channels(l).ok_or_else(|| Error::arg(format!("aeval: Invalid channel layout '{l}'")))?.len(),
        ),
    };
    Ok(Box::new(AEval { exprs, states: Vec::new(), want, n: 0 }))
}

impl Filter for AEval {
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
        let mut i = audio_inputs(inputs, 1, "aeval")?;
        let n = match self.want {
            Want::Same => i.channels as usize,
            Want::Channels(n) => n,
        };
        if self.exprs.len() > n {
            return Err(Error::arg(
                "aeval: Mismatch between the specified number of channel expressions and the number of channels",
            ));
        }
        // the last expression serves the channels that are left
        while self.exprs.len() < n {
            let last = self.exprs[self.exprs.len() - 1].clone();
            self.exprs.push(last);
        }
        self.states = (0..n).map(|_| ExprState::new()).collect();
        i.channels = n as u16;
        Ok(vec![i])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let (mut a, data) = into_f64(frame)?;
        let n = data.first().map_or(0, |c| c.len());
        let rate = a.sample_rate.max(1) as f64;
        let t0 = pts_secs(&a).unwrap_or(f64::NAN);
        let (nin, nout) = (data.len(), self.exprs.len());
        let mut res = vec![vec![0f64; n]; nout];
        for i in 0..n {
            for (c, (e, st)) in self.exprs.iter().zip(&mut self.states).enumerate() {
                let vars = [c as f64, (self.n + i as i64) as f64, nin as f64, nout as f64, t0 + i as f64 / rate, rate];
                res[c][i] = e.eval_full(&vars, st, &mut |_, args| {
                    let k = args.first().copied().unwrap_or(0.0) as i64;
                    if k < 0 || nin == 0 {
                        return 0.0;
                    }
                    data[(k as usize).min(nin - 1)][i]
                });
            }
        }
        self.n += n as i64;
        if nout != nin {
            a.channel_mask = 0;
            a.downmix = None;
        }
        a.data = AudioData::F64(res);
        out.push((0, Frame::Audio(a)));
        Ok(())
    }
}

pub fn register(reg: &mut Registry) {
    reg.add_filter(desc("sidechaincompress", "Sidechain compressor.", "AA->A", COMPRESSOR_ARGS, |o| {
        paired(SideCompress(compressor(o)?))
    }));
    reg.add_filter(desc("sidechaingate", "Audio sidechain gate.", "AA->A", GATE_ARGS, |o| paired(SideGate(gate(o)?))));
    reg.add_filter(desc("amultiply", "Multiply two audio streams.", "AA->A", &[], |_| paired(Multiply)));
    reg.add_filter(desc(
        "aeval",
        "Filter audio signal according to a specified expression.",
        "A->A",
        &["exprs", "channel_layout"],
        make_aeval,
    ));
}

#[cfg(test)]
mod tests {
    use crate::testutil::*;

    #[test]
    fn two_streams_match_ffmpeg() {
        let a = vec![noise(1, 9000, 0.7), noise(3, 9000, 0.7)];
        let b = vec![noise(2, 7000, 0.6), noise(4, 7000, 0.6)];
        for (name, args) in [
            ("sidechaincompress", ""),
            ("sidechaincompress", "threshold=0.05:ratio=8:level_sc=0.5:level_in=1.5:mix=0.8:attack=2"),
            ("sidechaincompress", "detection=peak:link=maximum:mode=upward"),
            ("sidechaingate", ""),
            ("sidechaingate", "threshold=0.4:level_sc=0.5:level_in=2:release=20"),
            ("amultiply", ""),
        ] {
            let ins = [In { rate: 44100, planes: &a, start: 0 }, In { rate: 44100, planes: &b, start: 0 }];
            let r = run_graph(name, args, &ins, Chunk::Random(4)).unwrap().remove(0);
            assert_eq!(r.samples(), 7000);
            r.assert_contiguous();
            let whole = run_graph(name, args, &ins, Chunk::Whole).unwrap().remove(0);
            assert_eq!(r.planes, whole.planes);
            let spec = if args.is_empty() { name.to_string() } else { format!("{name}={args}") };
            let Some(t) = ffmpeg_filter(&format!("[0:a][1:a]{spec}"), &[(44100, &a), (44100, &b)], 2, &[]) else {
                return;
            };
            // on a loaded machine ffmpeg now and then leaves out the last frame of two inputs
            let n = t.planes[0].len();
            assert!(n == 7000 || n % 1024 == 0 && (4096..7000).contains(&n), "{spec}: {n}");
            for ch in 0..2 {
                let d = max_abs_diff(&r.planes[ch][..n], &t.planes[ch]);
                assert!(d < 2e-6, "{spec} differs from ffmpeg by {d}");
            }
        }
    }

    #[test]
    fn expressions_match_ffmpeg() {
        let x = vec![noise(5, 3000, 0.8), noise(6, 3000, 0.8)];
        for args in [
            "val(0)/2|val(1)*0.3",
            "-val(ch):c=same",
            "exprs=val(0)*sin(2*PI*t*5)|val(7)",
            "val(ch)*lt(n\\,1000):c=same",
        ] {
            assert_matches_ffmpeg("aeval", args, 44100, &x, 2e-6, 0);
        }
        assert!(run_graph("aeval", "0|0|0:c=stereo", &[In { rate: 8000, planes: &x, start: 0 }], Chunk::Whole).is_err());
    }
}
