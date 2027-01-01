//! The decisions about pictures as a whole that only need the look-ahead: scene cuts and
//! key pictures, runs of B pictures, and the macroblock tree. They do not depend on how
//! earlier pictures were coded, so they can be made beside the encoding.
use super::frame::Picture;
use super::mbenc::{SLICE_B, SLICE_I, SLICE_P};
use crate::config::{Params, RateControl};
use crate::lookahead::{self, Est, LowRes};
use crate::par::Pool;
use crate::ratecontrol::Planned;
use std::collections::VecDeque;
use std::sync::Arc;

/// A picture waiting to be coded.
pub(crate) struct InFrame {
    pub pic: Picture,
    pub low: Option<Arc<LowRes>>,
    /// Cost estimate against the picture displayed just before this one.
    pub adj: Option<Arc<Est>>,
    /// Other cost estimates, by the display indices of their references.
    pub ests: Vec<((i64, i64), Arc<Est>)>,
    pub display: i64,
    pub pts: i64,
    pub duration: i64,
    /// The caller wants a key picture here.
    pub force_key: bool,
    /// How the source stream coded this picture, if it is to guide.
    pub guide: Option<Arc<fffmpeg_core::hints::MbHints>>,
}

/// An anchor picture and the B pictures displayed before it, decided and ready to be coded.
pub(crate) struct Group {
    pub anchor: InFrame,
    pub slice_type: u8,
    pub idr: bool,
    /// Look-ahead cost of the anchor.
    pub cost: u64,
    /// Macroblock tree QP offsets of the anchor and of the referenced B picture.
    pub tree: Option<Vec<f32>>,
    pub mid_tree: Option<Vec<f32>>,
    /// The B pictures with their look-ahead costs, in display order.
    pub between: Vec<(InFrame, u64)>,
    /// Of the first picture of a scene: what the pictures of the scene will cost.
    pub start: Option<u64>,
    /// What rate control should expect from here on, and the pictures up to the next key.
    pub plan: Option<(VecDeque<Planned>, usize)>,
}

/// Weight of the look-ahead cost of a B picture against that of a P picture: B
/// pictures are coded coarser and their residual is mostly dropped (measured).
const B_COST: f64 = 0.5;

/// Strength of the macroblock tree at `qcomp` 0 (measured).
const TREE_STRENGTH: f32 = 4.0;

/// Lowers the QP of faint texture that later pictures predict from (measured).
const FAINT: f32 = 3.3;

/// Pictures in display order that wait for a decision.
/// How much finer than here the source's quantiser may be for its picture types to be taken
/// where they cost nothing extra.
const FIT_MARGIN: f64 = 3.0;

pub(crate) struct Decider {
    p: Arc<Params>,
    queue: VecDeque<InFrame>,
    last_idr_display: i64,
    /// Length of the last run of B pictures.
    last_run: usize,
    /// Low resolution version and display index of the last anchor.
    anchor_low: Option<Arc<LowRes>>,
    anchor: Option<i64>,
    /// The look-ahead has cost estimates.
    use_est: bool,
    /// Rate control wants to know what comes next.
    want_plan: bool,
    /// Mean of the quantiser offsets the macroblock tree gave the last P picture (at first: the I picture).
    tree_mean: f64,
}

impl Decider {
    pub fn new(p: Arc<Params>, use_est: bool, want_plan: bool) -> Decider {
        Decider {
            queue: VecDeque::new(),
            last_idr_display: 0,
            last_run: p.bframes,
            anchor_low: None,
            anchor: None,
            use_est,
            want_plan,
            tree_mean: 0.0,
            p,
        }
    }

    pub fn push(&mut self, frame: InFrame) {
        self.queue.push_back(frame);
    }

    fn key_due(&self, k: usize) -> bool {
        self.queue[k].force_key || self.queue[k].display - self.last_idr_display >= self.p.keyint as i64
    }

    /// Is picture `k` of the queue the first of a new scene?
    fn scenecut(&self, k: usize) -> bool {
        let f = &self.queue[k];
        let (Some(low), Some(adj)) = (&f.low, &f.adj) else { return false };
        if self.p.scenecut <= 0 {
            return false;
        }
        let gop = (f.display - self.last_idr_display) as f64;
        let (min_k, max_k) = (self.p.min_keyint as f64, self.p.keyint as f64);
        let t_max = self.p.scenecut as f64 / 100.0;
        let t_min = t_max * 0.25;
        let bias = if gop <= min_k / 4.0 {
            t_min / 4.0
        } else if gop <= min_k {
            t_min * gop / min_k
        } else {
            t_min + (t_max - t_min) * (gop - min_k) / (max_k - min_k).max(1.0)
        };
        adj.other && adj.cost as f64 >= (1.0 - bias) * low.intra_sum as f64
    }

    /// Cost estimate of queue entry `k` predicted from `r0` (and `r1`), cached.
    fn est(&mut self, pool: Option<&Pool>, k: usize, r0: &Arc<LowRes>, r1: Option<&Arc<LowRes>>) -> Arc<Est> {
        let f = &self.queue[k];
        if r1.is_none() && r0.display == f.display - 1 {
            if let Some(a) = &f.adj {
                return a.clone();
            }
        }
        let key = (r0.display, r1.map_or(-1, |r| r.display));
        if let Some((_, e)) = f.ests.iter().find(|(k, _)| *k == key) {
            return e.clone();
        }
        let low = f.low.as_ref().expect("look-ahead data");
        // Start from the motion towards the previous picture, scaled by distance.
        let scale = [(f.display - r0.display) as i32, r1.map_or(0, |r| (f.display - r.display) as i32)];
        let hint = f.adj.as_ref().map(|a| (&**a, scale));
        let e = Arc::new(match r1 {
            Some(r1) => lookahead::estimate(pool, low, &r0.plane, Some(&r1.plane), hint),
            None => lookahead::estimate_p(pool, low, r0, hint),
        });
        self.queue[k].ests.push((key, e.clone()));
        e
    }

    /// Look-ahead cost of coding queue entries `0..n` as B pictures and `n` as P.
    fn structure_cost(&mut self, pool: Option<&Pool>, anchor: &Arc<LowRes>, n: usize) -> u64 {
        let mut cost = self.est(pool, n, anchor, None).cost;
        let r1 = self.queue[n].low.clone().unwrap();
        for k in 0..n {
            cost += (self.est(pool, k, anchor, Some(&r1)).cost as f64 * B_COST) as u64;
        }
        cost
    }

    /// Macroblock tree QP offsets of queue entry `a`, the anchor after `a` B pictures,
    /// and of the B picture between that serves as a reference.
    ///
    /// Information flows along the references the pictures will really have: anchors
    /// predict from the anchor before, B pictures from the anchors (or the referenced B
    /// picture) around them. Later runs of B pictures are taken to be as long as this one.
    fn tree_offsets(&mut self, pool: Option<&Pool>, a: usize) -> [Option<Vec<f32>>; 2] {
        if !self.p.mbtree || matches!(self.p.rc, RateControl::Cqp(_)) {
            return [None, None];
        }
        let mut last = (self.queue.len() - 1).min(a + self.p.lookahead);
        for k in a + 1..=last {
            if self.key_due(k) || self.scenecut(k) || self.queue[k].adj.is_none() {
                last = k - 1;
                break;
            }
        }
        if a > 0 {
            self.last_run = a;
        }
        let run = if a > 0 { a } else { self.last_run };
        let n = self.p.mb_w * self.p.mb_h;
        let mut anchors = vec![a];
        while *anchors.last().unwrap() < last {
            anchors.push((anchors.last().unwrap() + run + 1).min(last));
        }
        let mut prop = vec![0f32; n];
        for w in anchors.windows(2).rev() {
            let r0 = self.queue[w[0]].low.clone().unwrap();
            let mut to = vec![0f32; n];
            self.flow_b(&r0, w[0] + 1, w[1], [&mut to, &mut prop]);
            let e = self.est(pool, w[1], &r0, None);
            self.flow(w[1], &e, Some(&prop), None, [Some(&mut to), None]);
            prop = to;
        }
        let mut mid = None;
        if a > 0 {
            if let Some(r0) = self.anchor_low.clone() {
                mid = self.flow_b(&r0, 0, a, [&mut vec![0f32; n], &mut prop]);
            }
        }
        [Some(self.offsets(a, &prop)), mid.map(|(k, p)| self.offsets(k, &p))]
    }

    fn offsets(&self, k: usize, prop: &[f32]) -> Vec<f32> {
        let strength = TREE_STRENGTH * self.p.tree_strength * (1.0 - self.p.qcomp);
        let low = self.queue[k].low.as_ref().unwrap();
        let weight = self.weight_of(low);
        prop.iter()
            .zip(&low.intra)
            .enumerate()
            .map(|(i, (&p, &ic))| {
                let ic = ic.max(1) as f32 * weight.map_or(1.0, |w| w[i]);
                let kept = crate::fmath::log2(((ic + p) / ic) as f64) as f32;
                // Faint texture is worth its bits where later pictures take it over.
                let faint = if self.p.aq_strength > 0.0 { lookahead::faint(low.aq[i]) } else { 0.0 };
                -strength * kept - FAINT * self.p.aq_strength * faint * (kept / 3.0).min(1.0)
            })
            .collect()
    }

    fn weight_of<'a>(&self, low: &'a LowRes) -> Option<&'a [f32]> {
        (self.p.aq_strength > 0.0).then_some(&low.weight[..])
    }

    fn flow(
        &self,
        k: usize,
        est: &Est,
        prop_in: Option<&[f32]>,
        scaled: Option<[i32; 2]>,
        out: [Option<&mut [f32]>; 2],
    ) {
        let low = self.queue[k].low.as_ref().unwrap();
        let f = lookahead::Flow { est, intra: &low.intra, weight: self.weight_of(low), prop_in, scaled };
        lookahead::propagate(&f, out, self.p.mb_w, self.p.mb_h);
    }

    /// The flow from the B pictures `from..to` of the queue to the anchors around them:
    /// `r0` before and entry `to` after. Returns what the referenced one passes on.
    fn flow_b(
        &mut self,
        r0: &Arc<LowRes>,
        from: usize,
        to: usize,
        out: [&mut Vec<f32>; 2],
    ) -> Option<(usize, Vec<f32>)> {
        let [o0, o1] = out;
        let r1 = self.queue[to].low.clone().unwrap();
        let mut mid = (self.p.b_pyramid && to - from >= 2).then(|| (from + (to - from) / 2, vec![0f32; o0.len()]));
        let mk = mid.as_ref().map(|m| m.0);
        let one =
            |s: &mut Self, k: usize, l0: &Arc<LowRes>, l1: &Arc<LowRes>, p: Option<&[f32]>, o: [&mut [f32]; 2]| {
                let [a, b] = o;
                let d = s.queue[k].display;
                // The motion between neighbours, scaled, instead of a search per pair.
                if let Some(e) = s.queue[k].adj.clone() {
                    let scale = [(d - l0.display) as i32, (d - l1.display) as i32];
                    s.flow(k, &e, p, Some(scale), [Some(a), Some(b)]);
                }
            };
        for k in from..to {
            match (&mut mid, mk) {
                (Some(_), Some(m)) if k == m => {}
                (Some((_, mp)), Some(m)) => {
                    let ml = self.queue[m].low.clone().unwrap();
                    if k < m {
                        one(self, k, r0, &ml, None, [o0, mp]);
                    } else {
                        one(self, k, &ml, &r1, None, [mp, o1]);
                    }
                }
                _ => one(self, k, r0, &r1, None, [o0, o1]),
            }
        }
        if let Some((m, mp)) = &mid {
            one(self, *m, r0, &r1, Some(mp), [o0, o1]);
        }
        mid
    }

    /// The next pictures that are ready to be coded; with `flush`, no more will be pushed.
    pub fn next(&mut self, pool: Option<&Pool>, flush: bool) -> Option<Group> {
        if self.queue.is_empty() {
            return None;
        }
        let need = if self.p.zerolatency { 1 } else { self.p.lookahead.max(self.p.bframes + 1) };
        if !flush && self.queue.len() < need {
            return None;
        }
        if self.anchor.is_none() || self.key_due(0) {
            return Some(self.group(pool, 0, SLICE_I, true));
        }
        let mut next = None;
        if self.p.guided & crate::config::GUIDE_TYPES != 0 {
            next = self.source_types(0);
            if self.p.guided & crate::config::GUIDE_FIT != 0 {
                next = next.and_then(|source| self.if_it_fits(pool, source));
            }
        }
        let (a, slice_type) = next.unwrap_or_else(|| self.own_types(pool));
        let idr = slice_type == SLICE_I && self.queue[a].display - self.last_idr_display >= self.p.min_keyint as i64;
        Some(self.group(pool, a, slice_type, idr))
    }

    /// The next anchor and its type by the estimates of the look-ahead.
    fn own_types(&mut self, pool: Option<&Pool>) -> (usize, u8) {
        if self.scenecut(0) {
            return (0, SLICE_I);
        }
        // A run of B pictures followed by a P picture; the run does not cross a
        // key picture or a scene cut.
        let mut max_b = self.p.bframes.min(self.queue.len() - 1);
        for k in 1..=max_b {
            if self.key_due(k) || self.scenecut(k) {
                max_b = k - 1;
                break;
            }
        }
        // (Measured: the steps of a gradient move on, and pictures far apart predict it badly.)
        if self.p.calm_qp.is_some() && self.queue[0].low.as_ref().is_some_and(|l| l.gradient > 0.5) {
            max_b = max_b.min(2);
        }
        let mut nb = max_b;
        if self.p.b_adapt && max_b > 0 {
            if let Some(anchor) = self.anchor_low.clone() {
                // In a fade the weights of P pictures predict better than B pictures, which
                // have none: shorter runs, if the estimates agree.
                if max_b > 1 && self.est(pool, max_b, &anchor, None).weight.is_some() {
                    let long = self.structure_cost(pool, &anchor, max_b) as f64 / (max_b + 1) as f64;
                    let short = self.structure_cost(pool, &anchor, 1) as f64 / 2.0;
                    if short < 0.97 * long {
                        max_b = 1;
                    }
                }
                // Compare against coding the same pictures as a chain of P pictures.
                let chain = |s: &Self, n: usize| -> u64 {
                    (0..=n).map(|k| s.queue[k].adj.as_ref().map_or(0, |e| e.cost)).sum()
                };
                nb = 0;
                if self.structure_cost(pool, &anchor, max_b) < chain(self, max_b) {
                    nb = max_b;
                } else if max_b > 1 && self.structure_cost(pool, &anchor, 1) < chain(self, 1) {
                    nb = 1;
                }
            }
        }
        (nb, SLICE_P)
    }

    /// The next anchor and its type as the source stream had them (`source`), if that is
    /// worth it here, see [`crate::config::GUIDE_FIT`].
    ///
    /// What there is to gain depends on how much coarser the source's quantiser is than the
    /// one here: so much of its pictures is what their references predict. Against that
    /// stands what the look-ahead expects its structure to cost more than ours, with fewer B
    /// pictures for one. `r` times the bits are what a quantiser finer by 6 log2(r) costs.
    fn if_it_fits(&mut self, pool: Option<&Pool>, source: (usize, u8)) -> Option<(usize, u8)> {
        let coarser = self.source_coarser()?;
        if coarser < -FIT_MARGIN {
            return None;
        }
        let own = self.own_types(pool);
        if own == source {
            return Some(source);
        }
        let last = own.0.max(source.0);
        let ours = self.pattern_cost(pool, last, |_, k| Some((k + own.0, if k == 0 { own.1 } else { SLICE_P })))?;
        let theirs = self.pattern_cost(pool, last, |s, k| s.source_types(k))?;
        // The estimates are good to some 3 %.
        let finer = 6.0 * crate::fmath::log2(0.97 * theirs / ours);
        (finer <= coarser.max(0.0)).then_some(source)
    }

    /// Estimated cost of queue entries `0..=last` with anchors and types from `next` (for the
    /// entry after an anchor: the next anchor). In terms that the bits are proportional to.
    fn pattern_cost(
        &mut self,
        pool: Option<&Pool>,
        last: usize,
        next: impl Fn(&Self, usize) -> Option<(usize, u8)>,
    ) -> Option<f64> {
        // As in rate control, for headers and skips.
        let still = (8 * self.p.mb_w * self.p.mb_h) as f64;
        let (mut r0, mut from, mut sum) = (self.anchor_low.clone()?, 0, 0.0);
        while from <= last {
            let (a, slice_type) = next(self, from)?;
            let a = a.min(last);
            let r1 = self.queue[a].low.clone()?;
            sum += still + if slice_type == SLICE_I { r1.intra_sum } else { self.est(pool, a, &r0, None).cost } as f64;
            for k in from..a {
                sum += (still + self.est(pool, k, &r0, Some(&r1)).cost as f64) * B_COST;
            }
            (r0, from) = (r1, a + 1);
        }
        Some(sum)
    }

    /// By how much the source's quantiser is coarser than the one here will be, as far as the
    /// queue tells.
    fn source_coarser(&self) -> Option<f64> {
        let RateControl::Crf(crf) = self.p.rc else { return None };
        if !self.p.mbtree {
            return None;
        }
        let (mut source, mut here, mut n) = (0f64, 0f64, 0u32);
        for f in &self.queue {
            let (Some(g), Some(low)) = (&f.guide, &f.low) else { continue };
            if let (2, Some(qp)) = (g.pict_type, g.qp) {
                source += qp as f64;
                here += low.aq.iter().map(|&a| a as f64).sum::<f64>() / low.aq.len().max(1) as f64;
                n += 1;
            }
        }
        if n == 0 {
            return None;
        }
        // As `RateControl` has it for P pictures.
        let rate =
            6.0 * (1.0 - self.p.qcomp as f64) * crate::fmath::log2(self.p.fps.as_f64().clamp(10.0, 100.0) / 25.0);
        let here = crf as f64 + rate + self.p.crf_offset + here / n as f64 * self.p.aq_strength as f64 + self.tree_mean;
        Some(source / n as f64 - here)
    }

    /// The next anchor and its type as the source stream had them, from queue entry `from`,
    /// which follows an anchor: the first picture that was no B picture there, as far as
    /// runs of B pictures go here. `None` when a picture in question has no hints.
    fn source_types(&self, from: usize) -> Option<(usize, u8)> {
        let ty = |k: usize| self.queue[k].guide.as_ref().map(|g| g.pict_type).filter(|&t| t != 0);
        if ty(from)? == 1 {
            return Some((from, SLICE_I));
        }
        let last = (from + self.p.bframes).min(self.queue.len() - 1);
        for k in from..=last {
            if k > from && self.key_due(k) {
                return Some((k - 1, SLICE_P));
            }
            match ty(k)? {
                3 => {}
                // The B pictures before an I picture of the source would predict from it.
                1 if k > from => return Some((k - 1, SLICE_P)),
                _ => return Some((k, SLICE_P)),
            }
        }
        Some((last, SLICE_P))
    }

    /// Take queue entry `a` as an anchor (I or P) and the `a` pictures before it as B.
    fn group(&mut self, pool: Option<&Pool>, a: usize, slice_type: u8, idr: bool) -> Group {
        let [tree, mid_tree] = self.tree_offsets(pool, a);
        if let Some(t) = tree.as_ref().filter(|_| slice_type == SLICE_P || self.tree_mean == 0.0) {
            self.tree_mean = t.iter().map(|&v| v as f64).sum::<f64>() / t.len().max(1) as f64;
        }
        let prev_anchor = self.anchor_low.clone();
        let mut costs = vec![0u64; a + 1];
        if self.use_est {
            let low = self.queue[a].low.clone().unwrap();
            costs[a] = match (&prev_anchor, slice_type) {
                (Some(r0), SLICE_P) => self.est(pool, a, r0, None).cost,
                _ => low.intra_sum,
            };
            if let Some(r0) = &prev_anchor {
                // The fast presets do without estimates of their B pictures: the cost
                // towards the previous picture stands in, and so does its motion.
                let light = !self.p.b_adapt;
                for (k, c) in costs.iter_mut().enumerate().take(a) {
                    *c = match &self.queue[k].adj {
                        Some(adj) if light => adj.cost,
                        _ => self.est(pool, k, r0, Some(&low)).cost,
                    };
                }
            }
        }
        let start = (slice_type == SLICE_I && (self.anchor.is_none() || self.scenecut(a))).then(|| self.scene_cost(a));
        let plan = self.want_plan.then(|| self.plan(a, slice_type, idr, &costs));
        let anchor = self.queue.remove(a).unwrap();
        self.anchor_low = anchor.low.clone();
        self.anchor = Some(anchor.display);
        if idr {
            self.last_idr_display = anchor.display;
        }
        let cost = costs[a];
        let between = costs.iter().take(a).map(|&c| (self.queue.pop_front().unwrap(), c)).collect();
        Group { anchor, slice_type, idr, cost, tree, mid_tree, between, plan, start }
    }

    /// What a picture of the scene that starts with queue entry `a` will cost: the mean
    /// of those the look-ahead holds, or a guess from the first picture.
    fn scene_cost(&self, a: usize) -> u64 {
        let costs = (a + 1..self.queue.len())
            .take_while(|&k| !self.scenecut(k))
            .filter_map(|k| self.queue[k].adj.as_ref().map(|e| e.cost));
        let (sum, n) = costs.fold((0, 0), |(sum, n), c| (sum + c, n + 1));
        match n {
            0 => self.queue[a].low.as_ref().map_or(0, |l| l.intra_sum) * 3 / 20,
            _ => sum / n,
        }
    }

    /// What rate control is told is coded next: anchor `a` of the queue, the B pictures
    /// before it, and what the look-ahead holds beyond.
    fn plan(&self, a: usize, slice_type: u8, idr: bool, costs: &[u64]) -> (VecDeque<Planned>, usize) {
        let mut plan = VecDeque::new();
        plan.push_back(Planned { slice_type, cost: costs[a] });
        plan.extend(costs.iter().take(a).map(|&cost| Planned { slice_type: SLICE_B, cost }));
        let last_key = if idr { self.queue[a].display } else { self.last_idr_display };
        let to_key = self.p.keyint as i64 - 1 - (self.queue[a].display - last_key);
        let run = if a > 0 { a } else { self.last_run };
        let cuts = (a + 1..self.queue.len()).map(|k| self.queue[k].force_key || self.scenecut(k));
        let (types, to_key) = planned_types(to_key, self.p.keyint as i64, run, cuts);
        plan.extend(types.into_iter().zip(self.queue.iter().skip(a + 1)).map(|(slice_type, f)| {
            let cost = match slice_type {
                SLICE_I => f.low.as_ref().map_or(0, |l| l.intra_sum),
                _ => f.adj.as_ref().map_or(0, |e| e.cost),
            };
            Planned { slice_type, cost }
        }));
        (plan, to_key)
    }
}

/// The types of the pictures after an anchor, as far as they can be told: `to_key` pictures
/// before the next key picture is due, one every `keyint`, and `run` B pictures between two
/// anchors. `cuts` tells which begin something new. Also returns how far the next key picture
/// is from the last of them.
fn planned_types(mut to_key: i64, keyint: i64, run: usize, cuts: impl Iterator<Item = bool>) -> (Vec<u8>, usize) {
    let (mut types, mut since) = (Vec::new(), 0);
    for cut in cuts {
        since += 1;
        types.push(if cut || to_key <= 0 {
            (to_key, since) = (keyint, 0);
            SLICE_I
        } else if since > run {
            since = 0;
            SLICE_P
        } else {
            SLICE_B
        });
        to_key -= 1;
    }
    (types, to_key.max(0) as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Only one key picture is expected where one is due, not one after the other.
    #[test]
    fn one_key_picture_at_a_time_is_planned() {
        let text = |t: Vec<u8>| t.iter().map(|&t| ['P', 'B', 'I'][t as usize]).collect::<String>();
        let (t, to_key) = planned_types(2, 8, 2, std::iter::repeat_n(false, 14));
        assert_eq!((text(t).as_str(), to_key), ("BBIBBPBBPBIBBP", 4));
        let (t, to_key) = planned_types(5, 100, 1, [false, false, true, false, false].into_iter());
        assert_eq!((text(t).as_str(), to_key), ("BPIBP", 97));
        let (t, to_key) = planned_types(0, 1, 0, std::iter::repeat_n(false, 3));
        assert_eq!((text(t).as_str(), to_key), ("III", 0));
    }
}
