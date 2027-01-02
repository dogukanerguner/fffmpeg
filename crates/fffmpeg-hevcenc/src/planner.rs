//! Look-ahead and rate control as a [`Planner`].
use crate::config::{Params, Rate};
use crate::dsp::Px;
use crate::gop::{Decider, Placed};
use crate::look::{self, Small};
use crate::pic::Planes;
use crate::plan::{Done, Kind, Limits, Plan, Planner, Ref, View};
use crate::rate::{Control, First};
use std::collections::{HashMap, VecDeque};
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;

/// Raises the QP of smooth blocks in B pictures, whose errors nobody takes over (measured with libfffh264).
const SMOOTH_B: f32 = 2.0;

/// What makes a picture of the look-ahead, and whether it has to be a key picture.
type Coming = (Box<dyn FnOnce() -> Small + Send>, bool);

/// Decides what comes of each picture that is pushed, in their order.
struct Ahead {
    decider: Decider,
}

impl Ahead {
    /// The next picture; none after the last one.
    fn step(&mut self, coming: Option<(Small, bool)>) -> Vec<Placed> {
        let end = coming.is_none();
        if let Some((small, key)) = coming {
            self.decider.push(small, key);
        }
        let mut all = Vec::new();
        loop {
            let some = self.decider.next(end);
            if some.is_empty() {
                return all;
            }
            all.extend(some);
        }
    }
}

/// Where that is done.
enum Place {
    Here(Box<Ahead>, VecDeque<Vec<Placed>>),
    /// On a thread of its own.
    There(Option<Sender<Option<Coming>>>, Receiver<Vec<Placed>>, Option<JoinHandle<()>>),
}

impl Place {
    fn there(mut ahead: Ahead) -> std::io::Result<Place> {
        let (to, coming) = channel::<Option<Coming>>();
        let (out, from) = channel();
        let all = move || {
            for c in coming {
                // (waited for here: a thread of those could come to wait for what it has begun itself)
                let c = c.map(|(small, key)| (small(), key));
                let done = crate::par::beside(|| ahead.step(c));
                if out.send(done).is_err() {
                    return;
                }
            }
        };
        let thread = std::thread::Builder::new().name("fffh265-look".into()).spawn(all)?;
        Ok(Place::There(Some(to), from, Some(thread)))
    }

    fn push(&mut self, coming: Option<Coming>) {
        match self {
            Place::Here(a, done) => done.push_back(a.step(coming.map(|(small, key)| (small(), key)))),
            // (if the thread has failed, that is seen where its results are taken)
            Place::There(to, ..) => drop(to.as_ref().map(|to| to.send(coming))),
        }
    }

    /// What came of the oldest picture that was pushed and not yet taken.
    fn take(&mut self) -> Vec<Placed> {
        match self {
            Place::Here(_, done) => done.pop_front().unwrap_or_default(),
            Place::There(_, from, thread) => match from.recv() {
                Ok(p) => p,
                Err(_) => match thread.take().map(|t| t.join()) {
                    Some(Err(e)) => resume_unwind(e),
                    _ => panic!("the look-ahead has ended"),
                },
            },
        }
    }
}

impl Drop for Place {
    fn drop(&mut self) {
        if let Place::There(to, _, thread) = self {
            drop(to.take());
            let _ = thread.take().map(|t| t.join());
        }
    }
}

pub struct Look {
    p: Arc<Params>,
    place: Place,
    /// Pictures pushed, and the end, of which nothing was taken yet.
    under_way: usize,
    control: Control,
    ready: VecDeque<Placed>,
    /// Mean and variance of pictures that can be referred to.
    stats: HashMap<i64, look::Stats>,
    done: VecDeque<Done>,
    pushed: i64,
    coding: u64,
    end: bool,
    /// Bits in the buffer of a decoder before the next picture is taken out, for [`Params::filler`].
    fill: f64,
}

impl Look {
    pub fn new(p: Params, first: Option<&First>) -> Look {
        let p = Arc::new(p);
        Look {
            place: Place::Here(Box::new(Ahead { decider: Decider::new(p.clone()) }), VecDeque::new()),
            under_way: 0,
            control: Control::new(p.clone(), first),
            ready: VecDeque::new(),
            stats: HashMap::new(),
            done: VecDeque::new(),
            pushed: 0,
            coding: 0,
            end: false,
            fill: p.buffer.map_or(0.0, |b| b.size * b.start),
            p,
        }
    }

    /// The same with a thread of its own for what does not depend on coding.
    pub fn beside(p: Params, first: Option<&First>) -> Look {
        let mut look = Look::new(p, first);
        if look.p.behind > 0 {
            if let Ok(there) = Place::there(Ahead { decider: Decider::new(look.p.clone()) }) {
                look.place = there;
            }
        }
        look
    }

    fn push_small(&mut self, small: Box<dyn FnOnce() -> Small + Send>, key: bool) {
        self.place.push(Some((small, key)));
        self.pushed += 1;
        self.under_way += 1;
    }

    pub fn control(&self) -> &Control {
        &self.control
    }

    /// Adaptive quantisation, and what later pictures take from blocks.
    fn offsets(&self, d: &Placed) -> Vec<f32> {
        let s = &*d.small;
        if matches!(self.p.rate, Rate::Qp(_)) || !self.p.aq && d.tree.is_empty() {
            return Vec::new();
        }
        let b = d.layer > 0;
        let of = |i: usize| {
            let mut q = 0.0;
            if self.p.aq {
                let e = s.energy[i];
                // in a picture that is a gradient its errors are seen, and there is little else to
                // spend bits on
                let finer = match self.p.calm_qp {
                    Some([least, more]) if s.gradient > 0.0 => {
                        s.gradient * s.calm[i] * (look::finer(e, b).max(least) + more)
                    }
                    _ => 0.0,
                };
                let smooth = if b { look::smooth(e) * SMOOTH_B } else { 0.0 };
                let a = look::adapted(e);
                let a = a * self.p.aq_sides[(a > 0.0) as usize];
                // (there steps of errors are seen that a later picture would only repeat)
                let flat = if b { 0.0 } else { ((3.5 - e) / 1.5).clamp(0.0, 1.0) * self.p.flat_qp };
                q = (a + smooth - finer.max(flat)) * self.p.aq_strength;
            }
            q + d.tree.get(i).copied().unwrap_or(0.0)
        };
        (0..s.energy.len()).map(of).collect()
    }

    fn plan(&mut self, d: Placed) -> Plan {
        let s = d.small.clone();
        if let Some(cost) = d.scene {
            self.control.start_scene(cost);
        }
        let coding = self.coding;
        self.coding += 1;
        self.control.noise = d.noise;
        let qp = self.control.decide((coding, s.display), d.kind, d.layer, d.cost, d.ahead.as_ref()) as f32;
        let layer_qp =
            if d.layer > 0 { self.p.layer_qp[d.layer as usize - 1] * crate::rate::closer(d.noise) } else { 0.0 };
        let weighted = d.est.as_ref().is_some_and(|e| e.weighted) && self.p.weights;
        let stats: Vec<_> = d.refs.iter().flatten().map(|r| self.stats.get(r).filter(|_| weighted)).collect();
        let weights = s.stats.weights(&stats);
        let refs = [0, 1].map(|l: usize| {
            let of = |(i, r): (usize, &i64)| Ref {
                display: *r,
                weight: weights[l * d.refs[0].len() + i],
                vectors: match &d.est {
                    // (an anchor that is a B picture has the same references in both lists)
                    Some(e) if i == 0 => {
                        let l = if d.layer == 0 { 0 } else { l };
                        Arc::new(e.blocks.iter().map(|b| b.mv[l].map(|v| 4 * v)).collect())
                    }
                    _ => Arc::default(),
                },
            };
            d.refs[l].iter().enumerate().map(of).collect::<Vec<_>>()
        });
        let of_rows = |p: &Params| {
            let rows = p.height.div_ceil(p.ctb);
            let mut costs = vec![0u64; rows];
            for i in 0..s.intra.len() {
                costs[i / s.bw / (p.ctb / 16)] += d.est.as_ref().map_or(s.intra[i], |e| e.blocks[i].cost) as u64;
            }
            costs
        };
        let rows = self.p.buffer.and_then(|_| self.control.rows(&of_rows(&self.p))).map(Arc::new);
        if d.kind == Kind::Idr {
            self.stats.clear();
        }
        self.stats.retain(|k, _| d.keep.contains(k) || d.refs.iter().flatten().any(|r| r == k));
        if d.reference {
            self.stats.insert(s.display, s.stats);
        }
        Plan {
            display: s.display,
            coding,
            kind: d.kind,
            base: d.base,
            layer: d.layer,
            depth: d.depth,
            reference: d.reference,
            refs,
            qp,
            layer_qp,
            offsets: Arc::new(self.offsets(&d)),
            intra_cost: Arc::new(s.intra.iter().map(|c| *c as u32).collect()),
            inter_cost: Arc::new(
                d.est.as_ref().map_or(Vec::new(), |e| e.blocks.iter().map(|b| b.cost as u32).collect()),
            ),
            gradient: s.gradient,
            noise: d.noise,
            rows,
            // (pays only where several are predicted from it)
            steady: if d.reference && self.p.keyint > 1 && self.p.group > 1 {
                self.p.steady.get(d.layer as usize).copied().unwrap_or(0.0)
            } else {
                0.0
            },
            keep: d.keep,
        }
    }

    /// Pictures that may be under way when the next one is decided: the same for any number of threads.
    fn late(&self) -> u64 {
        self.p.under_way as u64
    }
}

impl<P: Px> Planner<P> for Look {
    fn sets(&self) -> Vec<Vec<(i32, bool)>> {
        // a rehearsal with pictures of nothing, for groups of all sizes
        let mut sets: Vec<(usize, Vec<(i32, bool)>)> = Vec::new();
        let (luma, chroma) = (vec![0u8; 64 * 64], vec![0u8; 32 * 32]);
        let view = View {
            planes: [&luma[..], &chroma, &chroma],
            stride: [64, 32, 32],
            width: 64,
            height: 64,
            shift: (1, 1),
            count: 3,
            depth: 8,
        };
        let mut group = self.p.group.max(1);
        loop {
            let p = Params {
                width: 64,
                height: 64,
                depth: 8,
                group,
                rate: Rate::Qp(30),
                buffer: None,
                adapt: false,
                aq: false,
                tree: false,
                weights: false,
                scenecut: 0.0,
                keyint: 1000,
                lookahead: self.p.lookahead.clamp(1, 32),
                behind: 0,
                ..(*self.p).clone()
            };
            let mut look = Look::new(p, None);
            for _ in 0..6 * group + 2 {
                Planner::<u8>::push(&mut look, view, false);
                while let Some(plan) = Planner::<u8>::next(&mut look) {
                    if plan.kind.key() {
                        continue;
                    }
                    let set =
                        crate::headers::relative((plan.display - plan.base) as i32, &crate::engine::kept_by(&plan));
                    match sets.iter_mut().find(|s| s.1 == set) {
                        Some(s) => s.0 += 1,
                        None => sets.push((1, set)),
                    }
                }
            }
            if group == 1 {
                break;
            }
            group /= 2;
        }
        sets.sort_by_key(|s| std::cmp::Reverse(s.0));
        sets.truncate(32);
        sets.into_iter().map(|s| s.1).collect()
    }

    fn push(&mut self, picture: View<P>, key: bool) {
        let small = Small::new(&picture, self.pushed, self.p.sparse);
        self.push_small(Box::new(move || small), key);
    }

    fn push_kept(&mut self, kept: &Arc<Planes<P>>, picture: View<P>, key: bool) {
        let (kept, display, sparse) = (kept.clone(), self.pushed, self.p.sparse);
        let like = View { planes: [&[]; 3], ..picture };
        let small = move || Small::new(&kept.view(&like), display, sparse);
        if let Place::Here(..) = self.place {
            return self.push_small(Box::new(small), key);
        }
        // (several pictures at the same time: only what comes after this goes from one to the next)
        let (to, made) = channel();
        crate::par::spawn(move || drop(to.send(catch_unwind(AssertUnwindSafe(small)))));
        let small = move || match made.recv() {
            Ok(Ok(s)) => s,
            Ok(Err(e)) => resume_unwind(e),
            Err(_) => panic!("a picture of the look-ahead is lost"),
        };
        self.push_small(Box::new(small), key);
    }

    fn finish(&mut self) {
        if !self.end {
            self.end = true;
            self.place.push(None);
            self.under_way += 1;
        }
    }

    fn needs(&self) -> Option<u64> {
        if !self.control.needs_sizes() {
            return None;
        }
        (self.coding as i64 - 1 - self.late() as i64).try_into().ok()
    }

    fn next(&mut self) -> Option<Plan> {
        while self.ready.is_empty() && self.under_way > if self.end { 0 } else { self.p.behind } {
            self.ready.extend(self.place.take());
            self.under_way -= 1;
        }
        let next = self.ready.pop_front()?;
        // what is known by chance is not used
        while self.done.front().is_some_and(|d| d.coding + self.late() < self.coding) {
            let d = self.done.pop_front().unwrap();
            self.control.learn(&d);
        }
        Some(self.plan(next))
    }

    fn done(&mut self, done: Done) -> usize {
        self.done.push_back(done);
        let (Some(b), true) = (self.p.buffer, self.p.filler) else { return 0 };
        // (here sizes come as soon as they are known)
        let after = self.fill - done.bits as f64 + b.rate / self.p.fps;
        self.fill = after.min(b.size);
        ((after - b.size) / 8.0).max(0.0).ceil() as usize
    }

    fn limits(&self) -> Limits {
        Limits { pictures: self.p.pictures, reorder: self.p.reorder() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The plans are the same whether sizes are told at once or as late as is allowed, and whether the
    /// look-ahead has a thread of its own.
    #[test]
    fn plans_do_not_depend_on_when_sizes_are_known() {
        let run = |hold: bool, beside: bool| {
            let p = Params { rate: Rate::Average(3e5), under_way: 4, lookahead: 10, behind: 3, ..Params::new(96, 80) };
            let mut l = if beside { Look::beside(p, None) } else { Look::new(p, None) };
            let (mut plans, mut told) = (Vec::new(), VecDeque::new());
            for t in 0..60i64 {
                let y: Vec<u8> = (0..96 * 80i64).map(|i| (i * 7919 % 97 + (i % 96 + t) * 2 % 120) as u8).collect();
                let c = vec![128u8; 48 * 40];
                let v = View {
                    planes: [&y, &c, &c],
                    stride: [96, 48, 48],
                    width: 96,
                    height: 80,
                    shift: (1, 1),
                    count: 3,
                    depth: 8,
                };
                let mut kept = Planes::new(96, 80, 3, (1, 1), 0);
                kept.load(&v);
                l.push_kept(&Arc::new(kept), v, false);
                if t == 59 {
                    Planner::<u8>::finish(&mut l);
                }
                loop {
                    let needs = Planner::<u8>::needs(&l);
                    while told.front().is_some_and(|d: &Done| !hold || needs.is_some_and(|n| d.coding <= n)) {
                        Planner::<u8>::done(&mut l, told.pop_front().unwrap());
                    }
                    let Some(p) = Planner::<u8>::next(&mut l) else { break };
                    told.push_back(Done { coding: p.coding, bits: 3000 + p.coding * 977 % 9000, ..Done::default() });
                    plans.push((p.display, p.kind, p.qp, p.offsets));
                }
            }
            plans
        };
        let all = run(false, false);
        assert_eq!(all.len(), 60);
        assert!(all == run(true, false));
        assert!(all == run(false, true) && all == run(true, true));
    }
}
