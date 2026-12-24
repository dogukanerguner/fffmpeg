//! Channel manipulation: `pan`, `channelmap`, `channelsplit`, `join`, `amerge` and the
//! FFFmpeg-specific `achannels` up/down-mixer (the engine behind `-ac`).
use crate::mix::Aligner;
use crate::util::{
    audio_frame, audio_inputs, default_layout, desc, into_f32, layout_channels, parse_num, planes, split_list,
    take_planes, O,
};
use fffmpeg_core::{Error, Filter, FilterOutput, Frame, LinkInfo, MediaType, Options, Registry, Result};
use std::f64::consts::FRAC_1_SQRT_2;

// ---------------------------------------------------------------------------------------
// remix matrix
// ---------------------------------------------------------------------------------------

/// A channel mixing matrix: `out[o] = sum_i matrix[o][i] * in[i]`.
#[derive(Clone, Debug, PartialEq)]
pub struct Remix {
    /// `matrix[out][in]`.
    pub matrix: Vec<Vec<f32>>,
    inputs: usize,
}

impl Remix {
    pub fn new(matrix: Vec<Vec<f64>>, inputs: usize) -> Remix {
        Remix {
            matrix: matrix
                .into_iter()
                .map(|row| (0..inputs).map(|i| row.get(i).copied().unwrap_or(0.0) as f32).collect())
                .collect(),
            inputs,
        }
    }
    /// The standard matrix between two default layouts (see [`default_matrix`]).
    pub fn between(inputs: usize, outputs: usize, normalize: bool) -> Remix {
        let name = |n: usize| -> Vec<String> {
            let d = default_layout(n);
            if d.is_empty() {
                (0..n).map(|i| format!("c{i}")).collect()
            } else {
                d.iter().map(|s| s.to_string()).collect()
            }
        };
        Remix::new(default_matrix(&name(inputs), &name(outputs), &MixLevels::default(), normalize), inputs)
    }
    pub fn inputs(&self) -> usize {
        self.inputs
    }
    pub fn outputs(&self) -> usize {
        self.matrix.len()
    }
    /// True when the matrix passes every channel through unchanged.
    pub fn is_identity(&self) -> bool {
        self.matrix.len() == self.inputs
            && self
                .matrix
                .iter()
                .enumerate()
                .all(|(o, r)| r.iter().enumerate().all(|(i, &g)| g == if i == o { 1.0 } else { 0.0 }))
    }
    /// Mix one block. Missing input channels count as silence.
    pub fn apply(&self, input: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let n = input.first().map_or(0, |c| c.len());
        self.matrix
            .iter()
            .map(|row| {
                let mut terms = row.iter().enumerate().filter(|(i, g)| **g != 0.0 && *i < input.len());
                let Some((i0, &g0)) = terms.next() else {
                    return vec![0.0; n];
                };
                let mut out: Vec<f32> =
                    if g0 == 1.0 { input[i0].clone() } else { input[i0].iter().map(|v| v * g0).collect() };
                for (i, &g) in terms {
                    for (o, s) in out.iter_mut().zip(&input[i]) {
                        *o += s * g;
                    }
                }
                out
            })
            .collect()
    }
}

/// Mix levels used when a channel has to be folded into others.
#[derive(Clone, Copy, Debug)]
pub struct MixLevels {
    /// Centre into left/right (default −3 dB).
    pub center: f64,
    /// Surround into front (default −3 dB).
    pub surround: f64,
    /// LFE into front (default 0 = dropped, as ITU-R BS.775 recommends).
    pub lfe: f64,
}

impl Default for MixLevels {
    fn default() -> Self {
        MixLevels { center: FRAC_1_SQRT_2, surround: FRAC_1_SQRT_2, lfe: 0.0 }
    }
}

/// Build the up/down-mix matrix between two layouts given as channel names, following
/// ITU-R BS.775 (the same conventions as ffmpeg's `-ac`): channels present on both
/// sides pass through; a missing centre is split into left/right at −3 dB, missing
/// surrounds fold into the nearest surround pair or the fronts at −3 dB, the LFE is
/// dropped. With `normalize` the matrix is scaled so that no output can clip
/// (largest row sum ≤ 1), which is what ffmpeg does for integer sample formats.
pub fn default_matrix(inl: &[String], outl: &[String], lv: &MixLevels, normalize: bool) -> Vec<Vec<f64>> {
    let ni = inl.len();
    let no = outl.len();
    let mut m = vec![vec![0.0f64; ni]; no];
    let known = |l: &[String]| !l.is_empty() && l.iter().all(|c| crate::util::is_channel_name(c));
    if !known(inl) || !known(outl) {
        for i in 0..ni.min(no) {
            m[i][i] = 1.0;
        }
        return m;
    }
    let pi = |n: &str| inl.iter().position(|c| c == n);
    let po = |n: &str| outl.iter().position(|c| c == n);
    let has_i = |n: &str| pi(n).is_some();
    let has_o = |n: &str| po(n).is_some();
    // Straight copies.
    for (i, c) in inl.iter().enumerate() {
        if let Some(o) = po(c) {
            m[o][i] = 1.0;
        }
    }
    let s2 = FRAC_1_SQRT_2;
    let mut add = |o: &str, i: &str, g: f64| {
        if let (Some(o), Some(i)) = (po(o), pi(i)) {
            m[o][i] += g;
        }
    };
    let pair = |a: &str, b: &str, l: &[String]| l.iter().any(|c| c == a) && l.iter().any(|c| c == b);
    // Front centre.
    if has_i("FC") && !has_o("FC") {
        if pair("FL", "FR", outl) {
            let g = if pair("FL", "FR", inl) { lv.center } else { s2 };
            add("FL", "FC", g);
            add("FR", "FC", g);
        }
    }
    // Front left/right.
    if pair("FL", "FR", inl) && !pair("FL", "FR", outl) && has_o("FC") {
        add("FC", "FL", s2);
        add("FC", "FR", s2);
        if has_i("FC") {
            // keep the centre dominant relative to the folded sides
            if let (Some(o), Some(i)) = (po("FC"), pi("FC")) {
                m[o][i] = lv.center * std::f64::consts::SQRT_2;
            }
        }
    }
    let mut add = |o: &str, i: &str, g: f64| {
        if let (Some(o), Some(i)) = (po(o), pi(i)) {
            m[o][i] += g;
        }
    };
    // Back centre.
    if has_i("BC") && !has_o("BC") {
        if pair("BL", "BR", outl) {
            add("BL", "BC", s2);
            add("BR", "BC", s2);
        } else if pair("SL", "SR", outl) {
            add("SL", "BC", s2);
            add("SR", "BC", s2);
        } else if pair("FL", "FR", outl) {
            add("FL", "BC", lv.surround * s2);
            add("FR", "BC", lv.surround * s2);
        } else if has_o("FC") {
            add("FC", "BC", lv.surround * s2);
        }
    }
    // Back left/right.
    if pair("BL", "BR", inl) && !pair("BL", "BR", outl) {
        if has_o("BC") {
            add("BC", "BL", s2);
            add("BC", "BR", s2);
        } else if pair("SL", "SR", outl) {
            let g = if pair("SL", "SR", inl) { s2 } else { 1.0 };
            add("SL", "BL", g);
            add("SR", "BR", g);
        } else if pair("FL", "FR", outl) {
            add("FL", "BL", lv.surround);
            add("FR", "BR", lv.surround);
        } else if has_o("FC") {
            add("FC", "BL", lv.surround * s2);
            add("FC", "BR", lv.surround * s2);
        }
    }
    // Side left/right.
    if pair("SL", "SR", inl) && !pair("SL", "SR", outl) {
        if pair("BL", "BR", outl) {
            let g = if pair("BL", "BR", inl) { s2 } else { 1.0 };
            add("BL", "SL", g);
            add("BR", "SR", g);
        } else if has_o("BC") {
            add("BC", "SL", s2);
            add("BC", "SR", s2);
        } else if pair("FL", "FR", outl) {
            add("FL", "SL", lv.surround);
            add("FR", "SR", lv.surround);
        } else if has_o("FC") {
            add("FC", "SL", lv.surround * s2);
            add("FC", "SR", lv.surround * s2);
        }
    }
    // Front left/right of centre.
    if pair("FLC", "FRC", inl) && !pair("FLC", "FRC", outl) {
        if pair("FL", "FR", outl) {
            add("FL", "FLC", 1.0);
            add("FR", "FRC", 1.0);
        } else if has_o("FC") {
            add("FC", "FLC", s2);
            add("FC", "FRC", s2);
        }
    }
    // LFE.
    if has_i("LFE") && !has_o("LFE") && lv.lfe != 0.0 {
        if has_o("FC") {
            add("FC", "LFE", lv.lfe);
        } else if pair("FL", "FR", outl) {
            add("FL", "LFE", lv.lfe * s2);
            add("FR", "LFE", lv.lfe * s2);
        }
    }
    if normalize {
        let max = m.iter().map(|r| r.iter().map(|g| g.abs()).sum::<f64>()).fold(0.0, f64::max);
        if max > 1.0 {
            for r in &mut m {
                for g in r {
                    *g /= max;
                }
            }
        }
    }
    m
}

/// A one-in / one-out filter that applies a fixed [`Remix`].
struct RemixFilter {
    make: Box<dyn Fn(usize) -> Result<Remix> + Send>,
    remix: Option<Remix>,
    who: &'static str,
}

impl Filter for RemixFilter {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let i = audio_inputs(inputs, 1, self.who)?;
        let r = (self.make)(i.channels as usize)?;
        let mut o = i.clone();
        o.channels = r.outputs() as u16;
        self.remix = Some(r);
        Ok(vec![o])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let mut a = into_f32(frame)?;
        let r = self.remix.as_ref().ok_or_else(|| Error::invalid("filter not configured"))?;
        if !r.is_identity() || a.channels() != r.outputs() {
            let mixed = r.apply(planes(&a));
            a.data = fffmpeg_core::AudioData::F32(mixed);
        }
        out.push((0, Frame::Audio(a)));
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// achannels
// ---------------------------------------------------------------------------------------

fn make_achannels(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let target = o.string(&["channels", "channel_layout", "cl", "ac"], "stereo");
    let out_names =
        layout_channels(&target).ok_or_else(|| Error::arg(format!("achannels: unknown channel layout '{target}'")))?;
    let normalize = o.flag(&["normalize"], true);
    let lv = MixLevels {
        center: o.num_in(&["clev", "center_mix_level"], FRAC_1_SQRT_2, -32.0, 32.0)?,
        surround: o.num_in(&["slev", "surround_mix_level"], FRAC_1_SQRT_2, -32.0, 32.0)?,
        lfe: o.num_in(&["lfe", "lfe_mix_level"], 0.0, -32.0, 32.0)?,
    };
    let in_layout = o.raw(&["in_channel_layout", "icl"]).map(|s| s.to_string());
    Ok(Box::new(RemixFilter {
        who: "achannels",
        remix: None,
        make: Box::new(move |nin| {
            let inl = input_names(nin, in_layout.as_deref())?;
            Ok(Remix::new(default_matrix(&inl, &out_names, &lv, normalize), nin))
        }),
    }))
}

/// Names of the input channels: an explicit layout when given (must match the count),
/// else ffmpeg's default layout for the count.
fn input_names(nin: usize, explicit: Option<&str>) -> Result<Vec<String>> {
    if let Some(l) = explicit {
        let v = layout_channels(l).ok_or_else(|| Error::arg(format!("unknown channel layout '{l}'")))?;
        if v.len() != nin {
            return Err(Error::arg(format!("layout '{l}' has {} channels but the input has {nin}", v.len())));
        }
        return Ok(v);
    }
    let d = default_layout(nin);
    Ok(if d.is_empty() {
        (0..nin).map(|i| format!("c{i}")).collect()
    } else {
        d.iter().map(|s| s.to_string()).collect()
    })
}

/// Resolve `cN`, a plain index or a channel name against a layout.
fn channel_index(tok: &str, names: &[String]) -> Option<usize> {
    let t = tok.trim();
    if let Some(i) = names.iter().position(|n| n == t) {
        return Some(i);
    }
    let digits = t.strip_prefix('c').unwrap_or(t);
    let i: usize = digits.parse().ok()?;
    (i < names.len()).then_some(i)
}

// ---------------------------------------------------------------------------------------
// pan
// ---------------------------------------------------------------------------------------

/// Parsed `pan` specification: output layout plus one gain row per output channel
/// with terms `(input token, gain)`.
#[derive(Clone, Debug)]
struct PanSpec {
    out: Vec<String>,
    rows: Vec<Option<(Vec<(String, f64)>, bool)>>,
}

fn parse_pan(spec: &str) -> Result<PanSpec> {
    let mut parts = spec.split('|').map(|s| s.trim()).filter(|s| !s.is_empty());
    let layout = parts.next().ok_or_else(|| Error::arg("pan: missing output layout"))?;
    let out = layout_channels(layout).ok_or_else(|| Error::arg(format!("pan: unknown channel layout '{layout}'")))?;
    let mut rows: Vec<Option<(Vec<(String, f64)>, bool)>> = vec![None; out.len()];
    for p in parts {
        let pos = p.find(['=', '<']).ok_or_else(|| Error::arg(format!("pan: expected '=' or '<' in '{p}'")))?;
        let renorm = p.as_bytes()[pos] == b'<';
        let oc = p[..pos].trim();
        let oi = channel_index(oc, &out).ok_or_else(|| Error::arg(format!("pan: unknown output channel '{oc}'")))?;
        let mut terms = Vec::new();
        // split on + and - (keeping the sign), but not inside numbers like 1e-3
        let rhs = &p[pos + 1..];
        let mut cur = String::new();
        let mut sign = 1.0;
        let bytes: Vec<char> = rhs.chars().collect();
        let mut flush = |cur: &mut String, sign: f64| -> Result<()> {
            let t = cur.trim();
            if t.is_empty() {
                return Err(Error::arg(format!("pan: empty term in '{p}'")));
            }
            let (g, ch) = match t.split_once('*') {
                Some((g, ch)) => (parse_num(g)?, ch.trim()),
                None => (1.0, t),
            };
            terms.push((ch.to_string(), g * sign));
            cur.clear();
            Ok(())
        };
        for (k, &c) in bytes.iter().enumerate() {
            let exp = k > 0
                && matches!(bytes[k - 1], 'e' | 'E')
                && cur.trim().chars().next().map_or(false, |f| f.is_ascii_digit() || f == '.')
                && !cur.contains('*');
            if (c == '+' || c == '-') && !exp {
                if cur.trim().is_empty() {
                    if c == '-' {
                        sign = -sign;
                    }
                    continue;
                }
                flush(&mut cur, sign)?;
                sign = if c == '-' { -1.0 } else { 1.0 };
            } else {
                cur.push(c);
            }
        }
        flush(&mut cur, sign)?;
        rows[oi] = Some((terms, renorm));
    }
    Ok(PanSpec { out, rows })
}

fn make_pan(o: &Options) -> Result<Box<dyn Filter>> {
    // The argument string may have been split on ':' (old syntax) – glue it back.
    let mut spec = String::new();
    for (k, v) in o.iter() {
        if !spec.is_empty() {
            spec.push('|');
        }
        if k == "args" {
            spec.push_str(&v.replace(':', "|"));
        } else if v.is_empty() {
            spec.push_str(k);
        } else {
            spec.push_str(&format!("{k}={v}"));
        }
    }
    let spec = parse_pan(&spec)?;
    Ok(Box::new(RemixFilter {
        who: "pan",
        remix: None,
        make: Box::new(move |nin| {
            let inl = input_names(nin, None)?;
            let mut m = vec![vec![0.0f64; nin]; spec.out.len()];
            for (oi, row) in spec.rows.iter().enumerate() {
                let Some((terms, renorm)) = row else { continue };
                for (tok, g) in terms {
                    let ii = channel_index(tok, &inl).ok_or_else(|| {
                        Error::arg(format!("pan: input channel '{tok}' does not exist (input has {nin} channels)"))
                    })?;
                    m[oi][ii] += g;
                }
                if *renorm {
                    let t: f64 = m[oi].iter().map(|g| g.abs()).sum();
                    if t > 0.0 {
                        for g in &mut m[oi] {
                            *g /= t;
                        }
                    }
                }
            }
            Ok(Remix::new(m, nin))
        }),
    }))
}

// ---------------------------------------------------------------------------------------
// channelmap
// ---------------------------------------------------------------------------------------

fn make_channelmap(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let map = o.raw(&["map"]).map(|s| split_list(s, ','));
    let layout = o.raw(&["channel_layout"]).map(|s| s.to_string());
    Ok(Box::new(RemixFilter {
        who: "channelmap",
        remix: None,
        make: Box::new(move |nin| {
            let inl = input_names(nin, None)?;
            let outl: Vec<String> = match (&layout, &map) {
                (Some(l), _) => {
                    layout_channels(l).ok_or_else(|| Error::arg(format!("channelmap: unknown channel layout '{l}'")))?
                }
                (None, Some(m)) => input_names(m.len(), None)?,
                (None, None) => inl.clone(),
            };
            let mut m = vec![vec![0.0f64; nin]; outl.len()];
            match &map {
                None => {
                    for i in 0..nin.min(outl.len()) {
                        m[i][i] = 1.0;
                    }
                }
                Some(items) => {
                    if items.len() > outl.len() {
                        return Err(Error::arg("channelmap: more mappings than output channels"));
                    }
                    for (k, it) in items.iter().enumerate() {
                        let (src, dst) = match it.split_once('-') {
                            Some((s, d)) => (s, Some(d)),
                            None => (it.as_str(), None),
                        };
                        let si = channel_index(src, &inl)
                            .ok_or_else(|| Error::arg(format!("channelmap: input channel '{src}' does not exist")))?;
                        let di = match dst {
                            Some(d) => channel_index(d, &outl).ok_or_else(|| {
                                Error::arg(format!("channelmap: output channel '{d}' does not exist"))
                            })?,
                            None => k,
                        };
                        m[di] = vec![0.0; nin];
                        m[di][si] = 1.0;
                    }
                }
            }
            Ok(Remix::new(m, nin))
        }),
    }))
}

// ---------------------------------------------------------------------------------------
// channelsplit
// ---------------------------------------------------------------------------------------

struct ChannelSplit {
    layout: Vec<String>,
    /// Indices (into the layout) of the channels to emit, one output pad each.
    pick: Vec<usize>,
}

fn make_channelsplit(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let l = o.string(&["channel_layout"], "stereo");
    let layout =
        layout_channels(&l).ok_or_else(|| Error::arg(format!("channelsplit: unknown channel layout '{l}'")))?;
    let sel = o.string(&["channels"], "all");
    let pick = if sel == "all" {
        (0..layout.len()).collect()
    } else {
        let mut v = Vec::new();
        for tok in sel.split(['+', '|']) {
            v.push(
                channel_index(tok, &layout)
                    .ok_or_else(|| Error::arg(format!("channelsplit: channel '{tok}' is not in layout '{l}'")))?,
            );
        }
        v
    };
    Ok(Box::new(ChannelSplit { layout, pick }))
}

impl Filter for ChannelSplit {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio; self.pick.len()]
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let i = audio_inputs(inputs, 1, "channelsplit")?;
        if i.channels as usize != self.layout.len() {
            return Err(Error::arg(format!(
                "channelsplit: the input has {} channels but channel_layout has {}",
                i.channels,
                self.layout.len()
            )));
        }
        let mut o = i.clone();
        o.channels = 1;
        Ok(vec![o; self.pick.len()])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let a = into_f32(frame)?;
        let (pts, tb, rate) = (a.pts, a.time_base, a.sample_rate);
        let mut ch: Vec<Option<Vec<f32>>> = take_planes(a).into_iter().map(Some).collect();
        let n = self.pick.len();
        for (pad, &c) in self.pick.iter().enumerate() {
            let later = self.pick[pad + 1..n].contains(&c);
            let data = match ch.get_mut(c) {
                Some(slot) if later => slot.clone().unwrap_or_default(),
                Some(slot) => slot.take().unwrap_or_default(),
                None => return Err(Error::invalid("channelsplit: frame has fewer channels than configured")),
            };
            let mut f = fffmpeg_core::AudioFrame::new(fffmpeg_core::AudioData::F32(vec![data]), rate);
            f.pts = pts;
            f.time_base = tb;
            out.push((pad, Frame::Audio(f)));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------
// join / amerge
// ---------------------------------------------------------------------------------------

/// Merges several streams channel-wise. `routes[out] = (input, channel)`.
struct Join {
    n_inputs: usize,
    /// `join`: explicit maps `(input, input channel token, output channel token)`.
    maps: Vec<(usize, String, String)>,
    out_layout: Option<Vec<String>>,
    routes: Vec<Option<(usize, usize)>>,
    al: Option<Aligner>,
    rate: u32,
    done: bool,
    who: &'static str,
}

fn make_amerge(o: &Options) -> Result<Box<dyn Filter>> {
    let n = O(o).int_in(&["inputs"], 2, 1, 64)? as usize;
    Ok(Box::new(Join {
        n_inputs: n,
        maps: Vec::new(),
        out_layout: None,
        routes: Vec::new(),
        al: None,
        rate: 0,
        done: false,
        who: "amerge",
    }))
}

fn make_join(o: &Options) -> Result<Box<dyn Filter>> {
    let o = O(o);
    let n = o.int_in(&["inputs"], 2, 1, 1024)? as usize;
    let l = o.string(&["channel_layout"], "stereo");
    let layout = layout_channels(&l).ok_or_else(|| Error::arg(format!("join: unknown channel layout '{l}'")))?;
    let mut maps = Vec::new();
    if let Some(m) = o.raw(&["map"]) {
        for it in split_list(m, ',') {
            let (src, dst) =
                it.split_once('-').ok_or_else(|| Error::arg(format!("join: bad map '{it}' (expected in.ch-out)")))?;
            let (idx, ch) = src.split_once('.').ok_or_else(|| Error::arg(format!("join: bad map source '{src}'")))?;
            let idx: usize = idx.trim().parse().map_err(|_| Error::arg(format!("join: bad input index in '{it}'")))?;
            if idx >= n {
                return Err(Error::arg(format!("join: input {idx} does not exist")));
            }
            maps.push((idx, ch.trim().to_string(), dst.trim().to_string()));
        }
    }
    Ok(Box::new(Join {
        n_inputs: n,
        maps,
        out_layout: Some(layout),
        routes: Vec::new(),
        al: None,
        rate: 0,
        done: false,
        who: "join",
    }))
}

impl Join {
    fn drain(&mut self, out: &mut FilterOutput) {
        let Some(al) = self.al.as_mut() else { return };
        if self.done || !al.ready() {
            return;
        }
        let n = (0..self.n_inputs).map(|i| al.avail(i)).min().unwrap_or(0);
        if n > 0 {
            let pts = al.pts();
            let mut taken: Vec<Vec<Option<Vec<f32>>>> =
                (0..self.n_inputs).map(|i| al.take(i, n).into_iter().map(Some).collect()).collect();
            al.advance(n);
            let mut ch = Vec::with_capacity(self.routes.len());
            for (k, r) in self.routes.iter().enumerate() {
                ch.push(match r {
                    None => vec![0.0; n],
                    Some((i, c)) => {
                        let reused = self.routes[k + 1..].contains(r);
                        if reused {
                            taken[*i][*c].clone().unwrap_or_default()
                        } else {
                            taken[*i][*c].take().unwrap_or_default()
                        }
                    }
                });
            }
            out.push((0, audio_frame(ch, self.rate, pts)));
        }
        // The merged stream ends with its shortest input.
        if (0..self.n_inputs).any(|i| al.finished(i)) {
            self.done = true;
        }
    }
}

impl Filter for Join {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio; self.n_inputs]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let first = audio_inputs(inputs, self.n_inputs, self.who)?;
        if inputs.iter().any(|i| i.sample_rate != first.sample_rate) {
            return Err(Error::arg(format!(
                "{}: all inputs must have the same sample rate (insert aresample)",
                self.who
            )));
        }
        self.rate = first.sample_rate;
        let counts: Vec<usize> = inputs.iter().map(|i| i.channels as usize).collect();
        self.routes.clear();
        match &self.out_layout {
            None => {
                for (i, &c) in counts.iter().enumerate() {
                    for k in 0..c {
                        self.routes.push(Some((i, k)));
                    }
                }
            }
            Some(layout) => {
                let names: Vec<Vec<String>> = counts.iter().map(|&c| input_names(c, None)).collect::<Result<_>>()?;
                let mut routes: Vec<Option<(usize, usize)>> = vec![None; layout.len()];
                let mut used: Vec<Vec<bool>> = counts.iter().map(|&c| vec![false; c]).collect();
                for (idx, ch, dst) in &self.maps {
                    let ci = channel_index(ch, &names[*idx])
                        .ok_or_else(|| Error::arg(format!("join: input {idx} has no channel '{ch}'")))?;
                    let di = channel_index(dst, layout)
                        .ok_or_else(|| Error::arg(format!("join: output has no channel '{dst}'")))?;
                    routes[di] = Some((*idx, ci));
                    used[*idx][ci] = true;
                }
                // Unmapped outputs: first an unused input channel of the same name, then
                // any unused input channel.
                for (di, name) in layout.iter().enumerate() {
                    if routes[di].is_some() {
                        continue;
                    }
                    let mut found = None;
                    'a: for (i, n) in names.iter().enumerate() {
                        for (c, nm) in n.iter().enumerate() {
                            if !used[i][c] && nm == name {
                                found = Some((i, c));
                                break 'a;
                            }
                        }
                    }
                    if found.is_none() {
                        'b: for (i, u) in used.iter().enumerate() {
                            for (c, &taken) in u.iter().enumerate() {
                                if !taken {
                                    found = Some((i, c));
                                    break 'b;
                                }
                            }
                        }
                    }
                    if let Some((i, c)) = found {
                        used[i][c] = true;
                        routes[di] = Some((i, c));
                    }
                }
                self.routes = routes;
            }
        }
        if self.routes.is_empty() || self.routes.len() > 64 {
            return Err(Error::arg(format!("{}: unsupported output channel count {}", self.who, self.routes.len())));
        }
        self.al = Some(Aligner::new(&counts, self.rate));
        let mut o = first;
        o.channels = self.routes.len() as u16;
        Ok(vec![o])
    }
    fn push(&mut self, pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let a = into_f32(frame)?;
        let al = self.al.as_mut().ok_or_else(|| Error::invalid("filter not configured"))?;
        if !self.done {
            al.push(pad, &a)?;
        }
        self.drain(out);
        Ok(())
    }
    fn input_eof(&mut self, pad: usize, out: &mut FilterOutput) -> Result<()> {
        if let Some(al) = self.al.as_mut() {
            al.set_eof(pad);
        }
        self.drain(out);
        Ok(())
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        if let Some(al) = self.al.as_mut() {
            for i in 0..self.n_inputs {
                al.set_eof(i);
            }
        }
        self.drain(out);
        Ok(())
    }
    fn is_done(&self) -> bool {
        self.done
    }
}

pub fn register(reg: &mut Registry) {
    reg.add_filter(desc("pan", "Remix channels with coefficients (panning).", "A->A", &["args"], make_pan));
    reg.add_filter(desc("channelmap", "Remap audio channels.", "A->A", &["map", "channel_layout"], make_channelmap));
    reg.add_filter(desc(
        "channelsplit",
        "Split audio into per-channel streams.",
        "A->N",
        &["channel_layout", "channels"],
        make_channelsplit,
    ));
    reg.add_filter(desc(
        "join",
        "Join multiple audio streams into a multi-channel output.",
        "N->A",
        &["inputs", "channel_layout", "map"],
        make_join,
    ));
    reg.add_filter(desc(
        "amerge",
        "Merge two or more audio streams into a single multi-channel stream.",
        "N->A",
        &["inputs"],
        make_amerge,
    ));
    reg.add_filter(desc(
        "achannels",
        "Convert the channel count / layout with ITU down/up-mix coefficients (FFFmpeg).",
        "A->A",
        &["channels"],
        make_achannels,
    ));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    fn chans(n: usize, len: usize) -> Vec<Vec<f32>> {
        (0..n).map(|c| noise(100 + c as u64, len, 0.5)).collect()
    }

    #[test]
    fn pan_basic_and_ffmpeg() {
        let x = chans(3, 5000);
        let r = run_chunk_invariant("pan", "stereo|c0=0.5*c0+0.5*c2|c1=c1", 48000, &x);
        assert_eq!(r.planes.len(), 2);
        for i in 0..5000 {
            assert_eq!(r.planes[0][i], x[0][i] * 0.5 + x[2][i] * 0.5);
            assert_eq!(r.planes[1][i], x[1][i]);
        }
        // names, '<' renormalisation, subtraction
        let x6 = chans(6, 3000);
        let r = run("pan", "stereo|FL<FL+0.5*FC+0.6*BL|FR=FR-0.25*LFE", 48000, &x6, Chunk::Random(1));
        for i in 0..3000 {
            let e = (x6[0][i] as f64 + 0.5 * x6[2][i] as f64 + 0.6 * x6[4][i] as f64) / 2.1;
            assert!((r.planes[0][i] as f64 - e).abs() < 1e-6);
            assert!((r.planes[1][i] - (x6[1][i] - 0.25 * x6[3][i])).abs() < 1e-6);
        }
        assert!(registry()
            .make_filter("pan", "stereo|c0=c9")
            .unwrap()
            .configure(&[LinkInfo::audio(48000, 2)])
            .is_err());
        for (args, nin, nout) in [
            ("stereo|c0=0.5*c0+0.5*c2|c1=c1", 3usize, 2usize),
            ("stereo|FL<FL+0.5*FC+0.6*BL+0.6*SL|FR<FR+0.5*FC+0.6*BR+0.6*SR", 8, 2),
            ("mono|c0=0.5*c0+0.5*c1", 2, 1),
            ("5.1|c0=c1|c1=c0|c2=c2|c3=c3|c4=c4|c5=c5", 6, 6),
        ] {
            let x = chans(nin, 4000);
            let Some(theirs) = ffmpeg_filter(&format!("pan={args}"), &[(48000, &x)], nout, &[]) else { return };
            let ours = run("pan", args, 48000, &x, Chunk::Random(5));
            assert_eq!(ours.planes.len(), nout);
            for c in 0..nout {
                assert!(max_abs_diff(&ours.planes[c], &theirs.planes[c]) < 2e-6, "pan={args} ch {c}");
            }
        }
    }

    #[test]
    fn achannels_matrices() {
        // stereo -> mono
        let r = Remix::between(2, 1, true);
        assert!((r.matrix[0][0] - 0.5).abs() < 1e-6 && (r.matrix[0][1] - 0.5).abs() < 1e-6);
        // mono -> stereo: -3 dB each
        let r = Remix::between(1, 2, true);
        assert!((r.matrix[0][0] - 0.70710677).abs() < 1e-6 && (r.matrix[1][0] - 0.70710677).abs() < 1e-6);
        // 5.1 -> stereo, raw ITU
        let r = Remix::between(6, 2, false);
        assert_eq!(r.matrix[0], vec![1.0, 0.0, 0.70710677, 0.0, 0.70710677, 0.0]);
        assert_eq!(r.matrix[1], vec![0.0, 1.0, 0.70710677, 0.0, 0.0, 0.70710677]);
        // 7.1 -> 5.1: sides fold into the backs at -3 dB
        let r = Remix::between(8, 6, false);
        assert_eq!(r.matrix[4], vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.70710677, 0.0]);
        assert_eq!(r.matrix[2][2], 1.0);
        assert_eq!(r.matrix[3][3], 1.0);
        // identity
        assert!(Remix::between(2, 2, true).is_identity());
        let x = chans(2, 1000);
        let y = run_chunk_invariant("achannels", "2", 44100, &x);
        assert_eq!(y.planes, x);
        // stereo -> 5.1 keeps fronts, silences the rest
        let y = run("achannels", "5.1", 44100, &x, Chunk::Fixed(100));
        assert_eq!(y.planes.len(), 6);
        assert_eq!(y.planes[0], x[0]);
        assert!(y.planes[2].iter().all(|v| *v == 0.0));
        assert_eq!(y.link.unwrap().channels, 6);
    }

    #[test]
    fn achannels_vs_ffmpeg_ac() {
        // ffmpeg normalises its matrix for integer output; compare through s16-free float
        // path by asking for the same normalisation explicitly.
        for (nin, nout) in [(6usize, 2usize), (2, 1), (1, 2), (8, 6), (8, 2), (6, 1), (2, 6)] {
            let x = chans(nin, 4000);
            let Some(theirs) = ffmpeg_filter("anull", &[(48000, &x)], nout, &["-ac", &nout.to_string()]) else {
                return;
            };
            // float in / float out: ffmpeg does not normalise.
            let ours = run("achannels", &format!("{nout}:normalize=0"), 48000, &x, Chunk::Random(9));
            for c in 0..nout {
                let d = max_abs_diff(&ours.planes[c], &theirs.planes[c]);
                assert!(d < 3e-6, "{nin}->{nout} ch {c}: {d}");
            }
        }
    }

    #[test]
    fn channelmap_and_split() {
        let x = chans(2, 2000);
        let r = run_chunk_invariant("channelmap", "map=FL-FR|FR-FL", 48000, &x);
        assert_eq!(r.planes[0], x[1]);
        assert_eq!(r.planes[1], x[0]);
        let r = run("channelmap", "1|0|1:2.1", 48000, &x, Chunk::Whole);
        assert_eq!(r.planes, vec![x[1].clone(), x[0].clone(), x[1].clone()]);
        let r = run("channelmap", "map=0:channel_layout=mono", 48000, &x, Chunk::Whole);
        assert_eq!(r.planes, vec![x[0].clone()]);

        let x6 = chans(6, 3000);
        let outs = run_graph(
            "channelsplit",
            "channel_layout=5.1",
            &[In { rate: 48000, planes: &x6, start: 77 }],
            Chunk::Random(4),
        )
        .unwrap();
        assert_eq!(outs.len(), 6);
        for (c, o) in outs.iter().enumerate() {
            assert_eq!(o.planes, vec![x6[c].clone()]);
            assert_eq!(o.frames[0].0, Some(77));
            o.assert_contiguous();
        }
        let outs = run_graph(
            "channelsplit",
            "channel_layout=5.1:channels=LFE|FC",
            &[In { rate: 48000, planes: &x6, start: 0 }],
            Chunk::Whole,
        )
        .unwrap();
        assert_eq!(outs.len(), 2);
        assert_eq!(outs[0].planes[0], x6[3]);
        assert_eq!(outs[1].planes[0], x6[2]);
        assert!(run_graph("channelsplit", "", &[In { rate: 48000, planes: &x6, start: 0 }], Chunk::Whole).is_err());
    }

    #[test]
    fn merge_and_join() {
        let a = chans(2, 5000);
        let b = vec![noise(9, 4000, 0.3)];
        let ins = [In { rate: 48000, planes: &a, start: 0 }, In { rate: 48000, planes: &b, start: 0 }];
        for chunk in [Chunk::Whole, Chunk::Random(3), Chunk::Fixed(333)] {
            let r = run_graph("amerge", "inputs=2", &ins, chunk).unwrap().remove(0);
            assert_eq!(r.planes.len(), 3);
            assert_eq!(r.samples(), 4000, "ends with the shortest input");
            assert_eq!(r.planes[0], a[0][..4000]);
            assert_eq!(r.planes[1], a[1][..4000]);
            assert_eq!(r.planes[2], b[0]);
            r.assert_contiguous();
        }
        let l = vec![noise(1, 3000, 0.3)];
        let rr = vec![noise(2, 3000, 0.3)];
        let ins = [In { rate: 44100, planes: &l, start: 10 }, In { rate: 44100, planes: &rr, start: 10 }];
        let r = run_graph("join", "inputs=2:channel_layout=stereo", &ins, Chunk::Random(8)).unwrap().remove(0);
        assert_eq!(r.planes, vec![l[0].clone(), rr[0].clone()]);
        assert_eq!(r.frames[0].0, Some(10));
        let r = run_graph("join", "inputs=2:channel_layout=stereo:map=0.0-FR|1.0-FL", &ins, Chunk::Random(8))
            .unwrap()
            .remove(0);
        assert_eq!(r.planes, vec![rr[0].clone(), l[0].clone()]);
        // mismatching rates are rejected
        let bad = [In { rate: 44100, planes: &l, start: 0 }, In { rate: 48000, planes: &rr, start: 0 }];
        assert!(run_graph("amerge", "", &bad, Chunk::Whole).is_err());
    }
}
