//! Filter graph: parsing of ffmpeg filtergraph descriptions and a push based executor.
use fffmpeg_core::flog;
use fffmpeg_core::pixconv;
use fffmpeg_core::traits::{Filter, FilterOutput, LinkInfo};
use fffmpeg_core::{AudioData, Error, Frame, MediaType, PixelFormat, Registry, Result, SampleFormat};
use std::collections::VecDeque;
use std::sync::Arc;

/// One filter instance in a parsed description.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedFilter {
    pub name: String,
    pub args: String,
    pub in_labels: Vec<String>,
    pub out_labels: Vec<String>,
}

/// Parse a filtergraph description into chains of filters.
pub fn parse_graph(desc: &str) -> Result<Vec<Vec<ParsedFilter>>> {
    let s: Vec<char> = desc.chars().collect();
    let mut i = 0;
    let mut chains = Vec::new();
    let mut chain: Vec<ParsedFilter> = Vec::new();
    let skip_ws = |i: &mut usize| {
        while *i < s.len() && s[*i].is_whitespace() {
            *i += 1;
        }
    };
    let read_labels = |i: &mut usize| -> Result<Vec<String>> {
        let mut labels = Vec::new();
        loop {
            while *i < s.len() && s[*i].is_whitespace() {
                *i += 1;
            }
            if *i < s.len() && s[*i] == '[' {
                let start = *i + 1;
                let Some(end) = s[start..].iter().position(|&c| c == ']') else {
                    return Err(Error::arg(format!("unterminated '[' in filtergraph '{desc}'")));
                };
                labels.push(s[start..start + end].iter().collect::<String>().trim().to_string());
                *i = start + end + 1;
            } else {
                return Ok(labels);
            }
        }
    };
    loop {
        skip_ws(&mut i);
        if i >= s.len() {
            break;
        }
        let in_labels = read_labels(&mut i)?;
        skip_ws(&mut i);
        // name
        let start = i;
        while i < s.len() && !matches!(s[i], '=' | ',' | ';' | '[') && !s[i].is_whitespace() {
            i += 1;
        }
        let mut name: String = s[start..i].iter().collect();
        if let Some(at) = name.find('@') {
            name.truncate(at);
        }
        if name.is_empty() {
            return Err(Error::arg(format!("missing filter name in filtergraph '{desc}'")));
        }
        skip_ws(&mut i);
        let mut args = String::new();
        if i < s.len() && s[i] == '=' {
            i += 1;
            let mut quoted = false;
            while i < s.len() {
                let c = s[i];
                if c == '\\' && i + 1 < s.len() {
                    args.push(c);
                    args.push(s[i + 1]);
                    i += 2;
                    continue;
                }
                if c == '\'' {
                    quoted = !quoted;
                    args.push(c);
                    i += 1;
                    continue;
                }
                if !quoted && matches!(c, ',' | ';' | '[') {
                    break;
                }
                args.push(c);
                i += 1;
            }
        }
        let out_labels = read_labels(&mut i)?;
        chain.push(ParsedFilter { name, args: args.trim().to_string(), in_labels, out_labels });
        skip_ws(&mut i);
        if i >= s.len() {
            break;
        }
        match s[i] {
            ',' => i += 1,
            ';' => {
                i += 1;
                chains.push(std::mem::take(&mut chain));
            }
            c => return Err(Error::arg(format!("unexpected '{c}' in filtergraph '{desc}'"))),
        }
    }
    if !chain.is_empty() {
        chains.push(chain);
    }
    if chains.is_empty() {
        return Err(Error::arg("empty filtergraph"));
    }
    Ok(chains)
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Target {
    None,
    Node(usize, usize),
    Output(usize),
}

struct Node {
    name: String,
    filter: Box<dyn Filter>,
    in_media: Vec<MediaType>,
    out_media: Vec<MediaType>,
    in_info: Vec<Option<LinkInfo>>,
    in_connected: Vec<bool>,
    in_eof: Vec<bool>,
    out_links: Vec<Target>,
    out_info: Vec<LinkInfo>,
    configured: bool,
    finished: bool,
    /// Presentation time (seconds) of the last frame a source produced.
    source_time: f64,
    /// Log prefix of this instance (`Parsed_scale_0 @ 0x…`).
    log_ctx: Arc<str>,
}

/// Run `f` with the log prefix of a filter instance installed (see `fffmpeg_core::flog`).
#[inline]
fn in_ctx<R>(ctx: &Arc<str>, f: impl FnOnce() -> R) -> R {
    let prev = flog::set_context(Some(ctx.clone()));
    let r = f();
    flog::set_context(prev);
    r
}

/// An unconnected input pad of the graph.
pub struct GraphInput {
    pub label: Option<String>,
    pub media: MediaType,
    target: Target,
    info: Option<LinkInfo>,
    eof: bool,
}

/// An unconnected output pad of the graph.
pub struct GraphOutput {
    pub label: Option<String>,
    pub media: MediaType,
    /// Format of the frames delivered on this output; valid after `configure`.
    pub info: Option<LinkInfo>,
    /// Restrict the pixel format of this output (encoder constraint).
    pub accept: Option<Vec<PixelFormat>>,
    pub eof: bool,
    /// Set by the consumer when it wants no more frames.
    pub closed: bool,
}

enum Item {
    Frame(Target, Frame),
    Eof(Target),
}

pub struct Graph {
    nodes: Vec<Node>,
    pub inputs: Vec<GraphInput>,
    pub outputs: Vec<GraphOutput>,
    queue: VecDeque<Item>,
    ready: Vec<(usize, Frame)>,
    configured: bool,
    scratch: FilterOutput,
}

/// Pick the accepted pixel format that loses the least information.
pub fn choose_pix_fmt(src: PixelFormat, accepted: &[PixelFormat]) -> PixelFormat {
    if accepted.is_empty() || accepted.contains(&src) {
        return src;
    }
    let s = src.desc();
    let mut best = accepted[0];
    let mut best_score = i32::MAX;
    for &a in accepted {
        let d = a.desc();
        let mut score = 0;
        if a.is_gray() && !src.is_gray() {
            score += 400;
        }
        if s.alpha && !d.alpha {
            score += 150;
        }
        if !s.alpha && d.alpha {
            score += 6;
        }
        if d.depth < s.depth {
            score += 60 + (s.depth - d.depth) as i32;
        } else if d.depth > s.depth {
            score += 8;
        }
        if !src.is_gray() && !a.is_gray() && a.is_rgb() != src.is_rgb() {
            score += 25;
        }
        if a == PixelFormat::Pal8 || matches!(a, PixelFormat::MonoBlack | PixelFormat::MonoWhite) {
            score += 300;
        }
        let (sw, sh) = (s.log2_cw as i32, s.log2_ch as i32);
        let (dw, dh) = (d.log2_cw as i32, d.log2_ch as i32);
        score += (dw - sw).max(0) * 30 + (dh - sh).max(0) * 30;
        score += (sw - dw).max(0) * 3 + (sh - dh).max(0) * 3;
        if d.kind != s.kind {
            score += 1;
        }
        if score < best_score {
            best_score = score;
            best = a;
        }
    }
    best
}

fn frame_secs(f: &Frame) -> Option<f64> {
    f.pts().map(|p| p as f64 * f.time_base().as_f64())
}

impl Graph {
    /// Build an (unconfigured) graph from a description.
    pub fn parse(desc: &str, reg: &Registry) -> Result<Graph> {
        let chains = parse_graph(desc)?;
        let mut g = Graph {
            nodes: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            queue: VecDeque::new(),
            ready: Vec::new(),
            configured: false,
            scratch: Vec::new(),
        };
        // (label, node, out pad)
        let mut open_outs: Vec<(String, usize, usize)> = Vec::new();
        // (label, node, in pad)
        let mut open_ins: Vec<(String, usize, usize)> = Vec::new();
        let mut unlabeled_ins: Vec<(usize, usize)> = Vec::new();
        let mut unlabeled_outs: Vec<(usize, usize)> = Vec::new();

        for chain in &chains {
            // output pads of the previous filter in this chain that are still free
            let mut prev_free: Vec<(usize, usize)> = Vec::new();
            for (ci, pf) in chain.iter().enumerate() {
                let filter = reg.make_filter(&pf.name, &pf.args).map_err(|e| match e {
                    Error::NotFound(m) => Error::NotFound(m),
                    other => Error::arg(format!("filter '{}': {}", pf.name, other)),
                })?;
                let in_media = filter.inputs();
                let out_media = filter.outputs();
                let idx = g.nodes.len();
                if pf.in_labels.len() > in_media.len() {
                    return Err(Error::arg(format!(
                        "filter '{}' has {} input(s) but {} label(s) were given",
                        pf.name,
                        in_media.len(),
                        pf.in_labels.len()
                    )));
                }
                if pf.out_labels.len() > out_media.len() {
                    return Err(Error::arg(format!(
                        "filter '{}' has {} output(s) but {} label(s) were given",
                        pf.name,
                        out_media.len(),
                        pf.out_labels.len()
                    )));
                }
                g.nodes.push(Node {
                    name: pf.name.clone(),
                    filter,
                    in_info: vec![None; in_media.len()],
                    in_connected: vec![false; in_media.len()],
                    in_eof: vec![false; in_media.len()],
                    out_links: vec![Target::None; out_media.len()],
                    out_info: Vec::new(),
                    in_media,
                    out_media,
                    configured: false,
                    finished: false,
                    source_time: f64::NEG_INFINITY,
                    log_ctx: flog::instance_prefix(&pf.name, idx, true),
                });
                for (pad, l) in pf.in_labels.iter().enumerate() {
                    open_ins.push((l.clone(), idx, pad));
                }
                // remaining input pads take the previous filter's free outputs
                let mut free_iter = std::mem::take(&mut prev_free).into_iter();
                for pad in pf.in_labels.len()..g.nodes[idx].in_media.len() {
                    match free_iter.next() {
                        Some((pn, pp)) => g.link(pn, pp, idx, pad)?,
                        None => unlabeled_ins.push((idx, pad)),
                    }
                }
                unlabeled_outs.extend(free_iter);
                for (pad, l) in pf.out_labels.iter().enumerate() {
                    open_outs.push((l.clone(), idx, pad));
                }
                let free: Vec<(usize, usize)> =
                    (pf.out_labels.len()..g.nodes[idx].out_media.len()).map(|p| (idx, p)).collect();
                if ci + 1 == chain.len() {
                    unlabeled_outs.extend(free);
                } else {
                    prev_free = free;
                }
            }
        }
        // connect labels
        let mut remaining_ins = Vec::new();
        for (label, node, pad) in open_ins {
            if let Some(pos) = open_outs.iter().position(|(l, _, _)| *l == label) {
                let (_, on, op) = open_outs.remove(pos);
                g.link(on, op, node, pad)?;
            } else {
                remaining_ins.push((label, node, pad));
            }
        }
        for (label, node, pad) in remaining_ins {
            g.nodes[node].in_connected[pad] = true;
            g.inputs.push(GraphInput {
                label: Some(label),
                media: g.nodes[node].in_media[pad],
                target: Target::Node(node, pad),
                info: None,
                eof: false,
            });
        }
        for (node, pad) in unlabeled_ins {
            g.nodes[node].in_connected[pad] = true;
            g.inputs.push(GraphInput {
                label: None,
                media: g.nodes[node].in_media[pad],
                target: Target::Node(node, pad),
                info: None,
                eof: false,
            });
        }
        for (label, node, pad) in open_outs {
            let oi = g.outputs.len();
            g.nodes[node].out_links[pad] = Target::Output(oi);
            g.outputs.push(GraphOutput {
                label: Some(label),
                media: g.nodes[node].out_media[pad],
                info: None,
                accept: None,
                eof: false,
                closed: false,
            });
        }
        for (node, pad) in unlabeled_outs {
            let oi = g.outputs.len();
            g.nodes[node].out_links[pad] = Target::Output(oi);
            g.outputs.push(GraphOutput {
                label: None,
                media: g.nodes[node].out_media[pad],
                info: None,
                accept: None,
                eof: false,
                closed: false,
            });
        }
        Ok(g)
    }

    fn link(&mut self, from: usize, from_pad: usize, to: usize, to_pad: usize) -> Result<()> {
        if self.nodes[from].out_media[from_pad] != self.nodes[to].in_media[to_pad] {
            return Err(Error::arg(format!(
                "cannot link {} output of '{}' to {} input of '{}'",
                self.nodes[from].out_media[from_pad].name(),
                self.nodes[from].name,
                self.nodes[to].in_media[to_pad].name(),
                self.nodes[to].name
            )));
        }
        self.nodes[from].out_links[from_pad] = Target::Node(to, to_pad);
        self.nodes[to].in_connected[to_pad] = true;
        Ok(())
    }

    /// Tell the filter that feeds audio output `o` which sample format its frames
    /// will be converted to. Call before [`Graph::configure`].
    pub fn set_output_sample_format(&mut self, o: usize, fmt: SampleFormat) {
        for n in &mut self.nodes {
            if n.out_links.iter().any(|t| matches!(t, Target::Output(x) if *x == o)) {
                n.filter.set_output_sample_format(fmt);
            }
        }
    }

    pub fn is_configured(&self) -> bool {
        self.configured
    }

    /// Number of source filters (nodes without inputs).
    pub fn has_sources(&self) -> bool {
        self.nodes.iter().any(|n| n.in_media.is_empty())
    }

    /// Adapt `info` to what `target` accepts and record it.
    fn set_link_info(&mut self, target: Target, mut info: LinkInfo) -> Result<()> {
        match target {
            Target::None => {}
            Target::Node(n, pad) => {
                if info.media == MediaType::Video {
                    if let Some(acc) = self.nodes[n].filter.accepted_pix_fmts(pad) {
                        info.pix_fmt = choose_pix_fmt(info.pix_fmt, &acc);
                    }
                }
                self.nodes[n].in_info[pad] = Some(info);
            }
            Target::Output(o) => {
                if info.media == MediaType::Video {
                    if let Some(acc) = &self.outputs[o].accept {
                        info.pix_fmt = choose_pix_fmt(info.pix_fmt, acc);
                    }
                }
                self.outputs[o].info = Some(info);
            }
        }
        Ok(())
    }

    /// Configure every filter. `input_infos[i]` describes graph input `i`.
    pub fn configure(&mut self, input_infos: &[LinkInfo]) -> Result<()> {
        if input_infos.len() != self.inputs.len() {
            return Err(Error::arg(format!(
                "filtergraph has {} input(s) but {} stream(s) were supplied",
                self.inputs.len(),
                input_infos.len()
            )));
        }
        for (i, info) in input_infos.iter().enumerate() {
            if info.media != self.inputs[i].media {
                return Err(Error::arg(format!(
                    "filtergraph input {} expects {} but got {}",
                    self.inputs[i].label.clone().unwrap_or_else(|| i.to_string()),
                    self.inputs[i].media.name(),
                    info.media.name()
                )));
            }
            let t = self.inputs[i].target;
            self.set_link_info(t, info.clone())?;
            // remember the (possibly converted) format the first node expects
            if let Target::Node(n, pad) = t {
                self.inputs[i].info = self.nodes[n].in_info[pad].clone();
            }
        }
        for n in &self.nodes {
            if let Some(p) = n.in_connected.iter().position(|c| !c) {
                return Err(Error::arg(format!("input pad {} of filter '{}' is not connected", p, n.name)));
            }
        }
        loop {
            let mut progress = false;
            for i in 0..self.nodes.len() {
                if self.nodes[i].configured || self.nodes[i].in_info.iter().any(|x| x.is_none()) {
                    continue;
                }
                let infos: Vec<LinkInfo> = self.nodes[i].in_info.iter().map(|x| x.clone().unwrap()).collect();
                let name = self.nodes[i].name.clone();
                let node = &mut self.nodes[i];
                let outs = in_ctx(&node.log_ctx, || node.filter.configure(&infos))
                    .map_err(|e| Error::arg(format!("filter '{name}': {e}")))?;
                if outs.len() != self.nodes[i].out_media.len() {
                    return Err(Error::invalid(format!("filter '{name}' returned a wrong number of outputs")));
                }
                self.nodes[i].out_info = outs.clone();
                self.nodes[i].configured = true;
                progress = true;
                for (pad, info) in outs.into_iter().enumerate() {
                    let t = self.nodes[i].out_links[pad];
                    self.set_link_info(t, info)?;
                }
            }
            if !progress {
                break;
            }
        }
        if let Some(n) = self.nodes.iter().find(|n| !n.configured) {
            return Err(Error::arg(format!("filter '{}' could not be configured (cycle in the graph?)", n.name)));
        }
        self.configured = true;
        Ok(())
    }

    fn expected(&self, t: Target) -> Option<&LinkInfo> {
        match t {
            Target::None => None,
            Target::Node(n, pad) => self.nodes[n].in_info[pad].as_ref(),
            Target::Output(o) => self.outputs[o].info.as_ref(),
        }
    }

    /// Convert a frame to what the link expects.
    fn adapt(&self, t: Target, frame: Frame) -> Result<Frame> {
        let Some(exp) = self.expected(t) else { return Ok(frame) };
        match frame {
            Frame::Video(v) => {
                if v.width != exp.width || v.height != exp.height {
                    return Err(Error::unsupported(format!(
                        "video size changed mid-stream ({}x{} -> {}x{}); insert a scale filter",
                        exp.width, exp.height, v.width, v.height
                    )));
                }
                if v.format != exp.pix_fmt {
                    Ok(Frame::Video(pixconv::convert(&v, exp.pix_fmt)?))
                } else {
                    Ok(Frame::Video(v))
                }
            }
            Frame::Audio(mut a) => {
                // Filters work on planar f32 unless they ask for the frames as they are;
                // what leaves the graph keeps its format (the encoder converts it).
                let keep = match t {
                    Target::Node(n, _) => self.nodes[n].filter.takes_any_sample_format(),
                    _ => true,
                };
                if !keep && a.format() != SampleFormat::F32 {
                    a.data = AudioData::F32(a.data.to_f32());
                }
                Ok(Frame::Audio(a))
            }
        }
    }

    fn node_done(&self, n: usize, depth: usize) -> bool {
        let node = &self.nodes[n];
        if node.finished || node.filter.is_done() {
            return true;
        }
        if depth > 64 || node.out_links.is_empty() {
            return false;
        }
        node.out_links.iter().all(|t| match *t {
            Target::None => true,
            Target::Node(m, _) => self.node_done(m, depth + 1),
            Target::Output(o) => self.outputs[o].closed,
        })
    }

    /// True when frames pushed into graph input `i` can no longer influence any output.
    pub fn input_done(&self, i: usize) -> bool {
        match self.inputs[i].target {
            Target::Node(n, _) => self.node_done(n, 0),
            Target::Output(o) => self.outputs[o].closed,
            Target::None => true,
        }
    }

    /// True when every output is finished or closed.
    pub fn all_outputs_done(&self) -> bool {
        self.outputs.iter().all(|o| o.eof || o.closed)
    }

    fn run(&mut self) -> Result<()> {
        while let Some(item) = self.queue.pop_front() {
            match item {
                Item::Frame(t, frame) => match t {
                    Target::None => {}
                    Target::Output(o) => {
                        if !self.outputs[o].closed {
                            let f = self.adapt(t, frame)?;
                            self.ready.push((o, f));
                        }
                    }
                    Target::Node(n, pad) => {
                        if self.nodes[n].finished {
                            continue;
                        }
                        let f = self.adapt(t, frame)?;
                        let mut out = std::mem::take(&mut self.scratch);
                        let node = &mut self.nodes[n];
                        let r = in_ctx(&node.log_ctx, || node.filter.push(pad, f, &mut out));
                        if let Err(e) = r {
                            let name = self.nodes[n].name.clone();
                            return Err(match e {
                                Error::Eof | Error::Again => Error::invalid(format!("filter '{name}' failed")),
                                other => Error::InvalidData(format!("filter '{name}': {other}")),
                            });
                        }
                        self.emit(n, &mut out);
                        self.scratch = out;
                    }
                },
                Item::Eof(t) => match t {
                    Target::None => {}
                    Target::Output(o) => self.outputs[o].eof = true,
                    Target::Node(n, pad) => {
                        if self.nodes[n].in_eof[pad] {
                            continue;
                        }
                        self.nodes[n].in_eof[pad] = true;
                        let mut out = std::mem::take(&mut self.scratch);
                        let node = &mut self.nodes[n];
                        in_ctx(&node.log_ctx, || node.filter.input_eof(pad, &mut out))?;
                        self.emit(n, &mut out);
                        if self.nodes[n].in_eof.iter().all(|e| *e) {
                            self.finish_node(n, &mut out)?;
                        }
                        self.scratch = out;
                    }
                },
            }
        }
        Ok(())
    }

    fn emit(&mut self, n: usize, out: &mut FilterOutput) {
        for (pad, f) in out.drain(..) {
            if let Some(&t) = self.nodes[n].out_links.get(pad) {
                self.queue.push_back(Item::Frame(t, f));
            }
        }
    }

    fn finish_node(&mut self, n: usize, out: &mut FilterOutput) -> Result<()> {
        if self.nodes[n].finished {
            return Ok(());
        }
        let node = &mut self.nodes[n];
        in_ctx(&node.log_ctx, || node.filter.flush(out))?;
        self.emit(n, out);
        self.nodes[n].finished = true;
        for i in 0..self.nodes[n].out_links.len() {
            let t = self.nodes[n].out_links[i];
            self.queue.push_back(Item::Eof(t));
        }
        Ok(())
    }

    /// Feed one frame into graph input `i`.
    pub fn push(&mut self, i: usize, frame: Frame) -> Result<()> {
        if self.inputs[i].eof {
            return Ok(());
        }
        let t = self.inputs[i].target;
        self.queue.push_back(Item::Frame(t, frame));
        self.run()
    }

    /// Signal the end of graph input `i`.
    pub fn input_eof(&mut self, i: usize) -> Result<()> {
        if self.inputs[i].eof {
            return Ok(());
        }
        self.inputs[i].eof = true;
        let t = self.inputs[i].target;
        self.queue.push_back(Item::Eof(t));
        self.run()
    }

    /// Run every active source filter once. Returns false when no source is active any more.
    /// With `until`, sources that already produced frames up to that time (seconds) are skipped.
    pub fn pull_sources(&mut self, until: Option<f64>) -> Result<bool> {
        let mut active = false;
        for n in 0..self.nodes.len() {
            if !self.nodes[n].in_media.is_empty() || self.nodes[n].finished {
                continue;
            }
            if self.node_done(n, 0) {
                let mut out = std::mem::take(&mut self.scratch);
                self.finish_node(n, &mut out)?;
                self.scratch = out;
                self.run()?;
                continue;
            }
            if let Some(t) = until {
                if self.nodes[n].source_time >= t {
                    active = true;
                    continue;
                }
            }
            let mut out = std::mem::take(&mut self.scratch);
            let node = &mut self.nodes[n];
            match in_ctx(&node.log_ctx, || node.filter.pull(&mut out)) {
                Ok(()) => {
                    if let Some(ts) = out.iter().filter_map(|(_, f)| frame_secs(f)).reduce(f64::max) {
                        self.nodes[n].source_time = ts;
                    }
                    self.emit(n, &mut out);
                    active = true;
                }
                Err(Error::Eof) => {
                    self.emit(n, &mut out);
                    self.finish_node(n, &mut out)?;
                }
                Err(e) => return Err(e),
            }
            self.scratch = out;
            self.run()?;
        }
        Ok(active)
    }

    /// Pull sources until each has produced frames up to `t` seconds (or ended).
    pub fn pull_sources_until(&mut self, t: f64) -> Result<()> {
        let mut guard = 0;
        loop {
            let pending = self
                .nodes
                .iter()
                .enumerate()
                .any(|(i, n)| n.in_media.is_empty() && !n.finished && n.source_time < t && !self.node_done(i, 0));
            if !pending || guard > 100_000 {
                return Ok(());
            }
            self.pull_sources(Some(t))?;
            guard += 1;
        }
    }

    /// Terminate every source filter (used when all real inputs have ended).
    pub fn finish_sources(&mut self) -> Result<()> {
        for n in 0..self.nodes.len() {
            if self.nodes[n].in_media.is_empty() && !self.nodes[n].finished {
                let mut out = std::mem::take(&mut self.scratch);
                self.finish_node(n, &mut out)?;
                self.scratch = out;
            }
        }
        self.run()
    }

    /// Frames produced so far: `(output index, frame)`.
    pub fn take_outputs(&mut self) -> Vec<(usize, Frame)> {
        std::mem::take(&mut self.ready)
    }

    pub fn has_output(&self) -> bool {
        !self.ready.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_simple_chain() {
        let c = parse_graph("scale=640:480,format=yuv420p").unwrap();
        assert_eq!(c.len(), 1);
        assert_eq!(c[0][0].name, "scale");
        assert_eq!(c[0][0].args, "640:480");
        assert_eq!(c[0][1].args, "yuv420p");
    }

    #[test]
    fn parse_complex() {
        let c = parse_graph("[0:v]scale=320:-1[a];[a][1:v]overlay=x='if(gt(t,1),10,0)':y=5[out]").unwrap();
        assert_eq!(c.len(), 2);
        assert_eq!(c[0][0].in_labels, vec!["0:v"]);
        assert_eq!(c[0][0].out_labels, vec!["a"]);
        assert_eq!(c[1][0].in_labels, vec!["a", "1:v"]);
        assert_eq!(c[1][0].args, "x='if(gt(t,1),10,0)':y=5");
        assert_eq!(c[1][0].out_labels, vec!["out"]);
        assert!(parse_graph("[a").is_err());
        assert!(parse_graph("").is_err());
    }

    // ---- executor tests with tiny fake filters ----
    use fffmpeg_core::{FilterDesc, Options, Rational, VideoFrame};

    struct Dup;
    impl Filter for Dup {
        fn inputs(&self) -> Vec<MediaType> {
            vec![MediaType::Video]
        }
        fn outputs(&self) -> Vec<MediaType> {
            vec![MediaType::Video]
        }
        fn accepted_pix_fmts(&self, _pad: usize) -> Option<Vec<PixelFormat>> {
            Some(vec![PixelFormat::Gray8])
        }
        fn configure(&mut self, i: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
            assert_eq!(i[0].pix_fmt, PixelFormat::Gray8);
            Ok(i.to_vec())
        }
        fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
            out.push((0, frame.clone()));
            out.push((0, frame));
            Ok(())
        }
    }
    struct Split2;
    impl Filter for Split2 {
        fn inputs(&self) -> Vec<MediaType> {
            vec![MediaType::Video]
        }
        fn outputs(&self) -> Vec<MediaType> {
            vec![MediaType::Video, MediaType::Video]
        }
        fn configure(&mut self, i: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
            Ok(vec![i[0].clone(), i[0].clone()])
        }
        fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
            out.push((0, frame.clone()));
            out.push((1, frame));
            Ok(())
        }
    }
    /// Emits one frame per pair of inputs; holds unmatched frames until flush.
    struct Pair {
        a: VecDeque<Frame>,
        b: VecDeque<Frame>,
    }
    impl Filter for Pair {
        fn inputs(&self) -> Vec<MediaType> {
            vec![MediaType::Video, MediaType::Video]
        }
        fn outputs(&self) -> Vec<MediaType> {
            vec![MediaType::Video]
        }
        fn configure(&mut self, i: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
            Ok(vec![i[0].clone()])
        }
        fn push(&mut self, pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
            if pad == 0 {
                self.a.push_back(frame)
            } else {
                self.b.push_back(frame)
            }
            while !self.a.is_empty() && !self.b.is_empty() {
                self.b.pop_front();
                out.push((0, self.a.pop_front().unwrap()));
            }
            Ok(())
        }
        fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
            for f in self.a.drain(..) {
                out.push((0, f));
            }
            Ok(())
        }
    }
    struct Counter {
        n: i64,
        max: i64,
    }
    impl Filter for Counter {
        fn inputs(&self) -> Vec<MediaType> {
            vec![]
        }
        fn outputs(&self) -> Vec<MediaType> {
            vec![MediaType::Video]
        }
        fn configure(&mut self, _i: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
            Ok(vec![LinkInfo::video(4, 4, PixelFormat::Rgb24, Rational::new(10, 1), Rational::new(1, 10))])
        }
        fn push(&mut self, _pad: usize, _frame: Frame, _out: &mut FilterOutput) -> Result<()> {
            unreachable!()
        }
        fn pull(&mut self, out: &mut FilterOutput) -> Result<()> {
            if self.n >= self.max {
                return Err(Error::Eof);
            }
            out.push((0, frame(self.n)));
            self.n += 1;
            Ok(())
        }
    }

    fn frame(pts: i64) -> Frame {
        let mut f = VideoFrame::new(PixelFormat::Rgb24, 4, 4);
        f.pts = Some(pts);
        f.time_base = Rational::new(1, 10);
        Frame::Video(f)
    }

    fn test_registry() -> Registry {
        let mut r = Registry::new();
        let mut add = |name: &'static str, make: fn(&Options) -> Result<Box<dyn Filter>>| {
            r.add_filter(FilterDesc { name, description: "", positional: &["n"], make, signature: "" });
        };
        add("dup", |_| Ok(Box::new(Dup)));
        add("split2", |_| Ok(Box::new(Split2)));
        add("pair", |_| Ok(Box::new(Pair { a: VecDeque::new(), b: VecDeque::new() })));
        add("counter", |o| Ok(Box::new(Counter { n: 0, max: o.get_or("n", 3) })));
        r
    }

    fn info() -> LinkInfo {
        LinkInfo::video(4, 4, PixelFormat::Rgb24, Rational::new(10, 1), Rational::new(1, 10))
    }

    #[test]
    fn chain_with_auto_conversion() {
        let reg = test_registry();
        let mut g = Graph::parse("dup,dup", &reg).unwrap();
        assert_eq!((g.inputs.len(), g.outputs.len()), (1, 1));
        g.outputs[0].accept = Some(vec![PixelFormat::Yuv420p]);
        g.configure(&[info()]).unwrap();
        assert_eq!(g.outputs[0].info.as_ref().unwrap().pix_fmt, PixelFormat::Yuv420p);
        g.push(0, frame(0)).unwrap();
        let out = g.take_outputs();
        assert_eq!(out.len(), 4);
        for (_, f) in &out {
            let Frame::Video(v) = f else { panic!() };
            assert_eq!(v.format, PixelFormat::Yuv420p);
        }
        g.input_eof(0).unwrap();
        assert!(g.outputs[0].eof && g.all_outputs_done());
    }

    #[test]
    fn labels_split_and_join() {
        let reg = test_registry();
        let mut g = Graph::parse("[in]split2[a][b];[a]dup[c];[c][b]pair[out]", &reg).unwrap();
        assert_eq!(g.inputs[0].label.as_deref(), Some("in"));
        assert_eq!(g.outputs[0].label.as_deref(), Some("out"));
        g.configure(&[info()]).unwrap();
        for i in 0..3 {
            g.push(0, frame(i)).unwrap();
        }
        // dup doubles branch a (6 frames), branch b has 3 → 3 pairs so far
        assert_eq!(g.take_outputs().len(), 3);
        g.input_eof(0).unwrap();
        // flush releases the 3 unmatched frames of branch a
        assert_eq!(g.take_outputs().len(), 3);
        assert!(g.outputs[0].eof);
    }

    #[test]
    fn sources_and_early_close() {
        let reg = test_registry();
        let mut g = Graph::parse("counter=5", &reg).unwrap();
        assert!(g.inputs.is_empty() && g.has_sources());
        g.configure(&[]).unwrap();
        let mut n = 0;
        while g.pull_sources(None).unwrap() {
            n += g.take_outputs().len();
        }
        n += g.take_outputs().len();
        assert_eq!(n, 5);
        assert!(g.outputs[0].eof);

        // a source mixed with a real input is pulled up to the input's timestamps
        let mut g = Graph::parse("counter=100[s];[s][0:v]pair", &reg).unwrap();
        g.configure(&[info()]).unwrap();
        g.pull_sources_until(0.25).unwrap();
        g.push(0, frame(2)).unwrap();
        assert_eq!(g.take_outputs().len(), 1);
        // closing the output makes the input "done" so upstream can stop
        assert!(!g.input_done(0));
        g.outputs[0].closed = true;
        assert!(g.input_done(0));
    }

    #[test]
    fn errors() {
        let reg = test_registry();
        assert!(matches!(Graph::parse("nope", &reg), Err(Error::NotFound(_))));
        assert!(Graph::parse("[a][b][c]dup", &reg).is_err());
        let mut g = Graph::parse("dup", &reg).unwrap();
        assert!(g.configure(&[]).is_err());
    }

    #[test]
    fn pix_fmt_choice() {
        use PixelFormat::*;
        assert_eq!(choose_pix_fmt(Rgba, &[Yuv420p, Yuva420p, Rgb24]), Yuva420p);
        assert_eq!(choose_pix_fmt(Yuv444p, &[Yuv420p, Yuv422p, Yuv444p]), Yuv444p);
        assert_eq!(choose_pix_fmt(Nv12, &[Yuv444p, Yuv420p, Rgb24]), Yuv420p);
        assert_eq!(choose_pix_fmt(Yuv420p10le, &[Yuv420p, Yuv444p16le]), Yuv444p16le);
        assert_eq!(choose_pix_fmt(Gray8, &[Rgb24, Yuv420p]), Rgb24);
    }
}
