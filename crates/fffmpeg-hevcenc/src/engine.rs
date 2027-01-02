//! Pictures in, packets out: the order of coding, the references that are kept, and the headers.
use crate::bits::{append, filler, nal};
use crate::dsp::Px;
use crate::frame::{Job, Picture, Tune, Workshop};
use crate::hash;
use crate::headers::{sei, Slice, SliceType, Stream, Weights};
use crate::par::{Flow, Task};
use crate::pic::Planes;
use crate::plan::{Done, Kind, Plan, Planner, View};
use crate::search::Effort;
use crate::steady::{self, steady};
use std::collections::{HashMap, HashSet, VecDeque};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct Config {
    pub stream: Stream,
    pub effort: Effort,
    pub tune: Tune,
    /// Start codes, or sizes.
    pub annexb: bool,
    /// Parameter sets before every key picture.
    pub repeat: bool,
    /// Access unit delimiters.
    pub delimiters: bool,
    /// NAL units to go before key pictures, behind the parameter sets.
    pub messages: Vec<Vec<u8>>,
    /// How decoders can check their pictures.
    pub hash: Option<hash::Kind>,
    /// How full the buffer of `stream.vui.hrd` is at the beginning, in bits.
    pub fill: f64,
    /// Keep what decoders will have, for checks.
    pub keep_output: bool,
    /// The stream does not depend on it.
    pub threads: usize,
}

/// An access unit.
#[derive(Clone, Debug)]
pub struct Packet {
    pub data: Vec<u8>,
    /// Number in display order and in coding order.
    pub display: i64,
    pub coding: u64,
    pub key: bool,
    pub kind: Kind,
    pub layer: u8,
    pub qp: f32,
    pub sse: [u64; 3],
}

pub struct Engine<P: Px> {
    pub cfg: Config,
    planner: Box<dyn Planner<P>>,
    /// Source pictures that are not begun yet, by number, and those shortly before them.
    waiting: HashMap<i64, Arc<Planes<P>>>,
    /// Pictures from this one on are not all begun; those that are.
    open: i64,
    started: HashSet<i64>,
    pushed: i64,
    kept: Vec<Arc<Picture<P>>>,
    /// Pictures under way in coding order, with what comes before their slices.
    jobs: VecDeque<(Arc<Job<P>>, Vec<u8>)>,
    flow: Option<Flow>,
    stream: Arc<Stream>,
    shops: Vec<Workshop<P>>,
    /// Pictures that nothing needs any more, or soon.
    old: Vec<Arc<Picture<P>>>,
    old_sources: Vec<Arc<Planes<P>>>,
    /// The display number of the last picture where decoding can start.
    last_key: i64,
    /// What is in the buffer of decoders before the next packet is taken out, and when that began to count.
    fill: f64,
    period: u64,
    pub out: VecDeque<Packet>,
    /// The pictures of decoders by display number, if they are wanted.
    pub output: Vec<(i64, Arc<Picture<P>>)>,
}

impl<P: Px> Engine<P> {
    pub fn new(mut cfg: Config, planner: Box<dyn Planner<P>>) -> Engine<P> {
        let limits = planner.limits();
        let room = cfg.stream.room;
        (cfg.stream.pictures, cfg.stream.reorder) = (limits.pictures.max(room.0), limits.reorder.max(room.1));
        cfg.stream.sets = planner.sets();
        // (without threads one does all the work)
        let flow = (cfg.threads > 1).then(|| Flow::new(cfg.threads).ok()).flatten();
        let stream = Arc::new(cfg.stream.clone());
        Engine {
            fill: cfg.fill,
            period: 0,
            cfg,
            planner,
            waiting: HashMap::new(),
            open: 0,
            started: HashSet::new(),
            pushed: 0,
            kept: Vec::new(),
            jobs: VecDeque::new(),
            flow,
            stream,
            shops: Vec::new(),
            old: Vec::new(),
            old_sources: Vec::new(),
            last_key: 0,
            out: VecDeque::new(),
            output: Vec::new(),
        }
    }

    pub fn push(&mut self, view: View<P>, key: bool) {
        let s = &self.cfg.stream;
        let (w, h) = s.coded();
        let old = free(&mut self.old_sources, |_| true);
        let mut p = old.unwrap_or_else(|| Planes::new(w, h, s.planes(), s.sub(1), steady::ROOM));
        p.load(&view);
        let p = Arc::new(p);
        self.waiting.insert(self.pushed, p.clone());
        self.pushed += 1;
        self.planner.push_kept(&p, view, key);
        self.run();
    }

    pub fn finish(&mut self) {
        self.planner.finish();
        self.run();
        while !self.jobs.is_empty() {
            self.retire();
        }
    }

    fn run(&mut self) {
        // (an anchor can begin before all pictures of the group before it are done; more gain nothing, and
        // large ones have enough rows for all threads and take memory)
        let more = if self.stream.width * self.stream.height > 1920 * 1088 { 0 } else { 6 };
        let most = self.flow.as_ref().map_or(1, |f| f.threads() + more);
        loop {
            while self.jobs.front().is_some_and(|j| j.0.finished()) {
                self.retire();
            }
            let needed = self.planner.needs();
            while self.jobs.len() >= most
                || self.jobs.front().is_some_and(|j| needed.is_some_and(|n| j.0.plan.coding <= n))
            {
                self.retire();
            }
            let Some(plan) = self.planner.next() else { return };
            self.start(plan);
        }
    }

    fn start(&mut self, plan: Plan) {
        // (what is waiting here does not depend on threads: plans are made in the order of coding)
        let seen = self.waiting.get(&plan.display).expect("a picture that was pushed").clone();
        let near = (-steady::SIDE..=steady::SIDE).filter(|d| *d != 0 && plan.steady > 0.0);
        let near: Vec<_> = near.filter_map(|d| Some((d, self.waiting.get(&(plan.display + d))?.clone()))).collect();
        self.started.insert(plan.display);
        while self.started.remove(&self.open) {
            self.old_sources.extend(self.waiting.remove(&(self.open - steady::SIDE)));
            self.open += 1;
        }
        let slice = self.slice(&plan);
        let find = |poc: &i32| {
            let display = *poc as i64 + plan.base;
            self.kept.iter().find(|p| p.display == display).expect("a reference that was kept").clone()
        };
        let refs = [0, 1].map(|l| slice.refs[l].iter().map(find).collect::<Vec<_>>());
        let annexb = self.cfg.annexb;
        let mut data = Vec::new();
        if self.cfg.delimiters {
            append(&mut data, &crate::headers::delimiter(slice.kind), annexb);
        }
        if plan.kind.key() {
            let sets = self.cfg.repeat.then(|| self.stream.parameter_sets());
            for s in sets.iter().flatten().chain(&self.cfg.messages) {
                append(&mut data, s, annexb);
            }
            self.last_key = plan.display;
        }
        let shop = self.shops.pop().unwrap_or_else(|| Workshop::new(&self.stream));
        let kept: Vec<i64> = slice.kept.iter().map(|k| k.0 as i64 + plan.base).collect();
        // (only references need planes of halves: such pictures are used for others only if there is no other)
        let of_kind = |p: &Arc<Picture<P>>| p.halves.is_empty() != plan.reference;
        let out = free(&mut self.old, of_kind).or_else(|| free(&mut self.old, |_| true));
        let out = out.unwrap_or_else(|| Picture::new(&self.stream));
        let (effort, tune) = (self.cfg.effort, self.cfg.tune);
        let job =
            Job::new(self.stream.clone(), slice, plan, seen.clone(), refs, (shop, out), effort, tune, self.cfg.hash);
        let (still, gone) = self.kept.drain(..).partition(|p| kept.contains(&p.display));
        self.kept = still;
        self.old.extend::<Vec<_>>(gone);
        if job.plan.reference {
            self.kept.push(job.out.clone());
        }
        let job = Arc::new(job);
        let (qp, strength, depth) = (job.plan.qp, job.plan.steady, self.stream.depth);
        let filter = move |seen: &Planes<P>, near: &[(i64, Arc<Planes<P>>)]| {
            let near: Vec<_> = near.iter().map(|(d, p)| (*d, &**p)).collect();
            let (less, noisy) = steady(seen, &near, qp, strength, depth);
            (Arc::new(less), noisy)
        };
        match &self.flow {
            _ if near.is_empty() => job.provide(seen, 0.0),
            // (pictures before this one go on meanwhile, and others can begin)
            Some(_) => {
                let job = job.clone();
                crate::par::spawn(move || {
                    let less = catch_unwind(AssertUnwindSafe(|| filter(&seen, &near)));
                    let (less, noisy) = less.unwrap_or((seen, 0.0));
                    job.provide(less, noisy);
                });
            }
            None => {
                let (less, noisy) = filter(&seen, &near);
                job.provide(less, noisy);
            }
        }
        match &self.flow {
            Some(f) => f.add(job.clone(), rank(&job.plan)),
            None => job.work(true, &|| ()),
        }
        self.jobs.push_back((job, data));
    }

    /// Waits for the oldest picture under way, and hands it out.
    fn retire(&mut self) {
        let Some((mut job, mut data)) = self.jobs.pop_front() else { return };
        if let Some(f) = &self.flow {
            f.wait(&|| job.finished());
            f.retire(rank(&job.plan));
        }
        // (a thread that looked for work may still hold it for a moment)
        let job = loop {
            match Arc::try_unwrap(job) {
                Ok(j) => break j,
                Err(j) => job = j,
            }
            std::thread::yield_now();
        };
        let annexb = self.cfg.annexb;
        let (coded, plan, out, shop) = job.take();
        self.shops.push(shop);
        let (hrd, fields) = (self.stream.vui.hrd, self.stream.vui.fields);
        if let Some(h) = hrd.filter(|_| plan.kind.key()) {
            let of = |bits: f64| 90000.0 * bits / h.rate();
            let now = of(self.fill).clamp(1.0, of(h.size()).max(1.0)).floor();
            append(
                &mut data,
                &sei::buffering(self.stream.ids[1], [now as u32, (of(h.size()) - now).max(0.0) as u32]),
                annexb,
            );
        }
        if hrd.is_some() || fields.is_some() {
            let shown = (plan.display + self.stream.reorder as i64 - plan.coding as i64).max(0) as u32;
            let times = hrd.map(|_| ((plan.coding - self.period) as u32, shown));
            let top = fields.map(|top| top == ((plan.display - plan.base) % 2 == 0));
            append(&mut data, &sei::timing(top, times), annexb);
        }
        if plan.kind.key() {
            self.period = plan.coding;
        }
        append(&mut data, &coded.unit, annexb);
        if let Some(h) = coded.hash {
            append(&mut data, &h, annexb);
        }
        if self.cfg.keep_output {
            self.output.push((plan.display, out));
        } else if !plan.reference {
            self.old.push(out);
        }
        let bits = data.len() as u64 * 8;
        let fill = self.planner.done(Done { coding: plan.coding, bits, sse: coded.sse, qp: coded.qp });
        if fill > 0 {
            append(&mut data, &filler(fill), annexb);
        }
        if let Some(h) = hrd {
            let each = h.rate() / self.stream.rate.max(1.0);
            self.fill = (self.fill - data.len() as f64 * 8.0 + each).clamp(0.0, h.size());
        }
        self.out.push_back(Packet {
            data,
            display: plan.display,
            coding: plan.coding,
            key: plan.kind.key(),
            kind: plan.kind,
            layer: plan.layer,
            qp: coded.qp,
            sse: coded.sse,
        });
    }

    fn slice(&self, plan: &Plan) -> Slice {
        let stream = &self.cfg.stream;
        let poc = (plan.display - plan.base) as i32;
        let kept = kept_by(plan);
        let kind = match plan.kind {
            k if k.intra() => SliceType::I,
            Kind::P => SliceType::P,
            _ => SliceType::B,
        };
        let sizes = [plan.refs[0].len(), if kind == SliceType::B { plan.refs[1].len() } else { 0 }];
        let refs = if kind == SliceType::I { Default::default() } else { Slice::plain_lists(poc, &kept, sizes) };
        // motion is predicted from a picture that has some
        let has_motion = |l: usize| {
            let first = refs[l].first().map(|p| *p as i64 + plan.base);
            first.is_some_and(|d| self.kept.iter().any(|p| p.display == d && !p.intra))
        };
        let from = [1, 0].into_iter().find(|l| has_motion(*l));
        let leading = plan.display < self.last_key;
        let mut weight_shift = [0; 2];
        let weights = [0, 1].map(|l: usize| {
            let of = |p: &i32| {
                let display = *p as i64 + plan.base;
                let w = plan.refs.iter().flatten().find(|r| r.display == display)?.weight?;
                weight_shift = w.shift;
                Some(Weights { scale: w.scale, offset: w.offset })
            };
            refs[l].iter().map(of).collect::<Vec<_>>()
        });
        let offset = 6 * (stream.depth as i32 - 8);
        Slice {
            nal: match plan.kind {
                Kind::Idr => nal::IDR_N_LP,
                Kind::Cra => nal::CRA,
                _ if leading => nal::RASL_N + plan.reference as u8,
                _ => nal::TRAIL_N + plan.reference as u8,
            },
            kind,
            poc,
            kept: if plan.kind == Kind::Idr { Vec::new() } else { kept },
            refs,
            temporal_mvp: stream.temporal_mvp && from.is_some(),
            collocated: (from.unwrap_or(0), 0),
            mvd_l1_zero: false,
            other_contexts: false,
            max_merge: self.cfg.effort.max_merge,
            sao: [stream.sao, stream.sao && stream.format != 0],
            qp: ((plan.qp + 0.5).floor() as i32).clamp(-offset, 51),
            chroma_qp: [0, 0],
            weight_shift,
            weights,
        }
    }
}

/// Which picture is the most urgent: the lowest number. Each has its own. Anchors go before older pictures
/// that nothing waits for, as they are the longest chain of pictures that need each other.
fn rank(p: &Plan) -> i64 {
    let ahead = [8, 4, 2].get(p.layer as usize).copied().unwrap_or(0);
    ((p.coding as i64 - ahead) << 32) + p.coding as i64
}

/// Takes something out that nobody else has.
fn free<T>(from: &mut Vec<Arc<T>>, fits: impl Fn(&Arc<T>) -> bool) -> Option<T> {
    let i = from.iter().position(|p| Arc::strong_count(p) == 1 && fits(p))?;
    Arc::into_inner(from.swap_remove(i))
}

/// The numbers of the pictures that are kept while this one is coded, and whether it refers to them.
pub(crate) fn kept_by(plan: &Plan) -> Vec<(i32, bool)> {
    let of = |d: i64| (d - plan.base) as i32;
    let mut kept: Vec<(i32, bool)> = Vec::new();
    for r in plan.refs.iter().flatten() {
        if !kept.iter().any(|k| k.0 == of(r.display)) {
            kept.push((of(r.display), true));
        }
    }
    for d in &plan.keep {
        if !kept.iter().any(|k| k.0 == of(*d)) && *d != plan.display {
            kept.push((of(*d), false));
        }
    }
    kept
}

/// A plan without any knowledge of the pictures: groups of a fixed size with a pyramid, and fixed
/// quantisers by layer.
pub struct Fixed {
    pub qp: f32,
    /// Pictures from anchor to anchor: a power of two.
    pub group: i64,
    /// Key pictures are at most this far apart.
    pub interval: i64,
    /// What layers add to the quantiser, from that of anchors on, and what intra pictures add.
    pub layers: [f32; 6],
    pub intra: f32,
    /// References of list 0 and 1 at most.
    pub refs: [usize; 2],
    state: State,
}

#[derive(Default)]
struct State {
    pushed: i64,
    coding: u64,
    done: bool,
    /// The last anchor, and the base of the POCs.
    anchor: i64,
    base: i64,
    anchors: VecDeque<i64>,
    ready: VecDeque<Plan>,
}

impl Fixed {
    pub fn new(qp: f32, group: i64, interval: i64) -> Fixed {
        Fixed {
            qp,
            group,
            interval,
            layers: [0.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            intra: -3.0,
            refs: [2, 2],
            state: State { anchor: -1, ..State::default() },
        }
    }

    fn add(&mut self, display: i64, kind: Kind, layer: u8, refs: [Vec<i64>; 2], keep: Vec<i64>, reference: bool) {
        let of = |d: &i64| crate::plan::Ref { display: *d, weight: None, vectors: Arc::default() };
        let layer_qp = self.layers[layer as usize];
        let plan = Plan {
            display,
            coding: self.state.coding,
            kind,
            base: self.state.base,
            layer,
            depth: self.group.ilog2() as u8,
            reference,
            refs: refs.map(|l| l.iter().map(of).collect()),
            keep,
            qp: (self.qp + if kind.intra() { self.intra } else { layer_qp }).clamp(0.0, 51.0),
            layer_qp,
            offsets: Arc::default(),
            intra_cost: Arc::default(),
            inter_cost: Arc::default(),
            gradient: 0.0,
            noise: 0.0,
            rows: None,
            steady: 0.0,
        };
        self.state.coding += 1;
        self.state.ready.push_back(plan);
    }

    /// The pictures between two that are coded. `kept`: what later ones of the pyramid may need.
    fn between(&mut self, a: i64, b: i64, layer: u8, kept: &[i64]) {
        if b - a < 2 {
            return;
        }
        let mid = (a + b) / 2;
        let mut all: Vec<i64> = kept.to_vec();
        all.extend(self.state.anchors.iter().copied());
        all.sort();
        all.dedup();
        all.retain(|d| *d >= self.state.base);
        let before: Vec<i64> = all.iter().rev().copied().filter(|d| *d < mid).collect();
        let after: Vec<i64> = all.iter().copied().filter(|d| *d > mid).collect();
        let list = |x: &[i64], n: usize| x.iter().take(n).copied().collect::<Vec<_>>();
        let refs = [list(&before, self.refs[0]), list(&after, self.refs[1])];
        let inner = b - a > 2;
        self.add(mid, Kind::B, layer, refs, all.clone(), inner);
        if inner {
            let mut with = kept.to_vec();
            with.push(mid);
            self.between(a, mid, layer + 1, &with);
            self.between(mid, b, layer + 1, &with);
        }
    }

    fn group_to(&mut self, next: i64) {
        let s = &mut self.state;
        if s.anchor < 0 || next - s.base >= self.interval {
            // (what lies before it ends with an anchor of its own)
            if s.anchor >= 0 && next - 1 > s.anchor {
                let before = next - 1;
                self.anchor(before);
            }
            self.state.base = next;
            self.state.anchors = [next].into();
            self.state.anchor = next;
            self.add(next, Kind::Idr, 0, Default::default(), Vec::new(), true);
            return;
        }
        self.anchor(next);
    }

    fn anchor(&mut self, next: i64) {
        let keep: Vec<i64> = self.state.anchors.iter().copied().collect();
        let list: Vec<i64> = keep.iter().rev().take(self.refs[0].max(2)).copied().collect();
        self.add(next, Kind::B, 0, [list.clone(), list], keep, true);
        let last = self.state.anchor;
        self.state.anchors.push_back(next);
        while self.state.anchors.len() > 2 {
            self.state.anchors.pop_front();
        }
        self.state.anchor = next;
        self.between(last, next, 1, &[last, next]);
    }
}

impl<P: Px> Planner<P> for Fixed {
    fn push(&mut self, _: View<P>, _: bool) {
        self.state.pushed += 1;
        let next = if self.state.anchor < 0 { 0 } else { self.state.anchor + self.group };
        if self.state.pushed > next {
            self.group_to(next);
        }
    }

    fn finish(&mut self) {
        while self.state.anchor + 1 < self.state.pushed {
            let next = (self.state.anchor + self.group).min(self.state.pushed - 1);
            self.group_to(next);
        }
        self.state.done = true;
    }

    fn needs(&self) -> Option<u64> {
        None
    }

    fn next(&mut self) -> Option<Plan> {
        self.state.ready.pop_front()
    }

    fn done(&mut self, _: Done) -> usize {
        0
    }

    fn limits(&self) -> crate::plan::Limits {
        let layers = self.group.ilog2() as usize;
        crate::plan::Limits { pictures: 4 + layers, reorder: layers.max(1) }
    }
}
