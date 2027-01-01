//! Look-ahead and rate control as a [`Planner`].
use crate::config::{Params, Rate};
use crate::dsp::Px;
use crate::gop::{Decider, Placed};
use crate::look::{self, Small};
use crate::plan::{Done, Kind, Limits, Plan, Planner, Ref, View};
use crate::rate::{Control, First};
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

/// Raises the QP of smooth blocks in B pictures, whose errors nobody takes over (measured with libfffh264).
const SMOOTH_B: f32 = 2.0;

pub struct Look {
    p: Arc<Params>,
    decider: Decider,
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
            decider: Decider::new(p.clone()),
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
                q = (a + smooth - finer) * self.p.aq_strength;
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
        let qp = self.control.decide((coding, s.display), d.kind, d.layer, d.cost, d.ahead.as_ref()) as f32;
        let layer_qp = if d.layer > 0 { self.p.layer_qp[d.layer as usize - 1] } else { 0.0 };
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
            noise: 0.0,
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
        self.pushed += 1;
        self.decider.push(small, key);
    }

    fn finish(&mut self) {
        self.end = true;
    }

    fn needs(&self) -> Option<u64> {
        if !self.control.needs_sizes() {
            return None;
        }
        (self.coding as i64 - 1 - self.late() as i64).try_into().ok()
    }

    fn next(&mut self) -> Option<Plan> {
        if self.ready.is_empty() {
            self.ready.extend(self.decider.next(self.end));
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

    /// The plans are the same whether sizes are told at once or as late as is allowed.
    #[test]
    fn plans_do_not_depend_on_when_sizes_are_known() {
        let run = |hold: bool| {
            let p = Params { rate: Rate::Average(3e5), under_way: 4, lookahead: 10, ..Params::new(96, 80) };
            let mut l = Look::new(p, None);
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
                l.push(v, false);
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
        let (a, b) = (run(false), run(true));
        assert_eq!(a.len(), 60);
        assert!(a == b);
    }
}
