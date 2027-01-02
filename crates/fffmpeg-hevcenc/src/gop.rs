//! Which picture is coded how: key pictures and changes of scene, the length of the groups of B pictures,
//! their pyramid, references, and what blocks are worth to later pictures. All of this only depends on the
//! source, not on how earlier pictures were coded.
use crate::config::{Params, Rate};
use crate::fmath;
use crate::look::{self, Est, Small};
use crate::plan::Kind;
use rayon::prelude::*;
use std::collections::VecDeque;
use std::sync::Arc;

/// Strength of what later pictures take, at `qcomp` 0.
const TREE: f32 = 4.0;
/// What a block costs beside its look-ahead cost: headers and skips.
pub const STILL: f64 = 8.0;
/// Lowers the QP of faint texture that later pictures predict from.
const FAINT: f32 = 3.3;

/// A picture that waits for its turn.
pub struct Waiting {
    pub small: Arc<Small>,
    /// Predicted from the picture before.
    pub next: Option<Arc<Est>>,
    /// Predicted from others, by their display numbers (-1: none).
    ests: Vec<([i64; 2], Arc<Est>)>,
    /// The same, but nobody has asked for them yet: that they are known must not change anything.
    spare: Vec<([i64; 2], Arc<Est>)>,
    /// Somebody wants a key picture here.
    pub key: bool,
}

/// A picture whose place in the stream is decided.
pub struct Placed {
    pub small: Arc<Small>,
    pub kind: Kind,
    pub base: i64,
    pub layer: u8,
    pub depth: u8,
    pub reference: bool,
    /// Display numbers by list.
    pub refs: [Vec<i64>; 2],
    pub keep: Vec<i64>,
    /// Predicted from the first of each list.
    pub est: Option<Arc<Est>>,
    /// What the blocks are worth to later pictures, as a QP offset. Empty if nothing.
    pub tree: Vec<f32>,
    /// Look-ahead cost in its kind.
    pub cost: u64,
    /// Of the first picture of a scene: what its pictures will cost.
    pub scene: Option<u64>,
    /// See [`Est::noise`], of this picture or the ones around it.
    pub noise: f32,
    /// The pictures after this one that are known, with the number of pictures from the last of them to the
    /// next key picture. Only if rate control wants it.
    pub ahead: Option<(Vec<Expected>, usize)>,
}

/// What rate control is told about pictures to come.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Expected {
    pub kind: Kind,
    pub layer: u8,
    pub cost: u64,
}

/// A place in a group: number in the queue, the two pictures around it (-1: the last anchor), layer.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Place {
    at: i32,
    left: i32,
    right: i32,
    layer: u8,
    reference: bool,
}

/// The pictures strictly between two others in coding order, each in the middle of what is left.
fn pyramid(left: i32, right: i32, layer: u8, out: &mut Vec<Place>) {
    if right - left < 2 {
        return;
    }
    let at = (left + right) / 2;
    out.push(Place { at, left, right, layer, reference: right - left > 2 });
    pyramid(left, at, layer + 1, out);
    pyramid(at, right, layer + 1, out);
}

/// Layers below 0 of a group of `n` pictures.
fn depth_of(n: usize) -> u8 {
    (usize::BITS - (n.max(1) - 1).leading_zeros()) as u8
}

pub struct Decider {
    p: Arc<Params>,
    queue: VecDeque<Waiting>,
    /// The last one pushed, for the prediction of the next.
    last: Option<(Arc<Small>, Option<Arc<Est>>)>,
    last_key: i64,
    base: i64,
    anchor: Option<Arc<Small>>,
    /// Length of the last group.
    run: usize,
    /// Display numbers and layers of the pictures that can be referred to, in coding order.
    held: Vec<(i64, u8)>,
}

impl Decider {
    pub fn new(p: Arc<Params>) -> Decider {
        Decider {
            queue: VecDeque::new(),
            last: None,
            last_key: 0,
            base: 0,
            anchor: None,
            run: p.group,
            held: Vec::new(),
            p,
        }
    }

    pub fn push(&mut self, small: Small, key: bool) {
        let small = Arc::new(small);
        let next = self.last.take().map(|(prev, est)| Arc::new(look::predict_next(&small, &prev, est.as_deref())));
        self.last = Some((small.clone(), next.clone()));
        self.queue.push_back(Waiting { small, next, ests: Vec::new(), spare: Vec::new(), key });
    }

    fn display(&self, k: i32) -> i64 {
        if k < 0 {
            return self.anchor.as_ref().map_or(0, |a| a.display);
        }
        self.queue[k as usize].small.display
    }

    fn small(&self, k: i32) -> Arc<Small> {
        if k < 0 {
            return self.anchor.clone().expect("an anchor before");
        }
        self.queue[k as usize].small.clone()
    }

    fn key_due(&self, k: usize) -> bool {
        self.queue[k].key || self.display(k as i32) - self.last_key >= self.p.keyint as i64
    }

    /// Is this the first picture of a new scene?
    fn cut(&self, k: usize) -> bool {
        let w = &self.queue[k];
        let Some(next) = &w.next else { return false };
        if self.p.scenecut <= 0.0 {
            return false;
        }
        let since = (self.display(k as i32) - self.last_key) as f64;
        let (min, max) = (self.p.min_keyint as f64, self.p.keyint as f64);
        let most = self.p.scenecut as f64 / 100.0;
        let least = most * 0.25;
        let bias = if since <= min / 4.0 {
            least / 4.0
        } else if since <= min {
            least * since / min
        } else {
            least + (most - least) * ((since - min) / (max - min).max(1.0)).min(1.0)
        };
        next.other && next.cost as f64 >= (1.0 - bias) * w.small.intra_sum as f64
    }

    fn key_of(&self, l: i32, r: Option<i32>) -> [i64; 2] {
        [self.display(l), r.map_or(-1, |r| self.display(r))]
    }

    /// [`Decider::est`], if it was asked for before.
    fn known(&self, k: i32, l: i32, r: Option<i32>) -> Option<&Arc<Est>> {
        let w = &self.queue[k as usize];
        let next = w.next.as_ref().filter(|_| r.is_none() && l == k - 1);
        let key = self.key_of(l, r);
        next.or_else(|| w.ests.iter().find(|(k, _)| *k == key).map(|(_, e)| e))
    }

    fn make(&self, k: i32, l: i32, r: Option<i32>) -> Arc<Est> {
        let w = &self.queue[k as usize];
        let key = self.key_of(l, r);
        if let Some((_, e)) = w.spare.iter().find(|(k, _)| *k == key) {
            return e.clone();
        }
        let hint = w.next.as_ref().map(|n| (&**n, [k - l, r.map_or(0, |r| k - r)]));
        let (r0, r1) = (self.small(l), r.map(|r| self.small(r)));
        Arc::new(look::predict(&w.small, &r0, r1.as_deref(), hint))
    }

    /// Makes several at the same time that will be asked for, or may be.
    fn prepare(&mut self, wanted: &[(i32, i32, Option<i32>)]) {
        let new: Vec<_> = wanted.iter().filter(|w| self.known(w.0, w.1, w.2).is_none()).collect();
        let made = new.into_par_iter().map(|w| (w.0, self.key_of(w.1, w.2), self.make(w.0, w.1, w.2)));
        for (k, key, e) in made.collect::<Vec<_>>() {
            self.queue[k as usize].spare.push((key, e));
        }
    }

    /// What [`Decider::joined`] asks for.
    fn asked(l: i32, n: i32, out: &mut Vec<(i32, i32, Option<i32>)>) {
        if n < 2 {
            return;
        }
        let (mid, end) = (l + n / 2, l + n);
        Self::asked(l, n / 2, out);
        Self::asked(mid, n / 2, out);
        out.extend([(mid, l, None), (end, mid, None), (end, l, None), (mid, l, Some(end))]);
    }

    /// Picture `k` predicted from `l` and, if there is one, `r`.
    fn est(&mut self, k: i32, l: i32, r: Option<i32>) -> Arc<Est> {
        if let Some(e) = self.known(k, l, r) {
            return e.clone();
        }
        let (key, e) = (self.key_of(l, r), self.make(k, l, r));
        self.queue[k as usize].ests.push((key, e.clone()));
        e
    }

    /// Is it worth while to code the pictures after `l` up to `l + n` as one group?
    fn joined(&mut self, l: i32, n: i32) -> bool {
        if n == 1 {
            return true;
        }
        let half = n / 2;
        if !self.joined(l, half) || !self.joined(l + half, half) {
            return false;
        }
        let (mid, end) = (l + half, l + n);
        // The pictures between stay where they are, a layer lower; the one in the middle becomes a B
        // picture, and the last one has its reference twice as far away.
        let apart = self.est(mid, l, None).cost + self.est(end, mid, None).cost;
        let (far, both) = (self.est(end, l, None).cost, self.est(mid, l, Some(end)).cost);
        // (and what blocks without a residual cost)
        let still = STILL * self.queue[0].small.intra.len() as f64;
        let joined = far as f64 + still + self.p.mid_cost as f64 * (both as f64 + still);
        joined <= self.p.join_cost as f64 * (apart as f64 + 2.0 * still)
    }

    /// The number of pictures of the next group, its anchor included, of `most` at the most.
    fn group(&mut self, most: usize) -> usize {
        let most = if self.queue[0].small.gradient > 0.5 && self.p.aq {
            // (the steps of a gradient move on, and pictures far apart predict it badly)
            most.min(4)
        } else {
            most
        };
        if !self.p.adapt || most == 1 {
            return most;
        }
        let whole = 1 << most.ilog2();
        let mut n = whole;
        // (most often a group is as long as the one before)
        let mut asked = Vec::new();
        Self::asked(-1, 1 << self.run.clamp(1, whole).ilog2(), &mut asked);
        asked.sort_unstable();
        asked.dedup();
        self.prepare(&asked);
        while n > 1 && !self.joined(-1, n as i32) {
            n /= 2;
        }
        // what is left before a key picture is no power of two
        if n == whole {
            most
        } else {
            n
        }
    }

    /// The next pictures in coding order, if enough are known. `end`: no more will come.
    pub fn next(&mut self, end: bool) -> Vec<Placed> {
        let need = self.p.lookahead.max(self.p.group).max(1);
        if self.queue.is_empty() || !end && self.queue.len() < need {
            return Vec::new();
        }
        if self.anchor.is_none() || self.queue[0].key || self.cut(0) || self.key_due(0) {
            let idr = self.anchor.is_none()
                || self.queue[0].key
                || self.key_due(0)
                || self.display(0) - self.last_key >= self.p.min_keyint as i64;
            return self.place(1, if idr { Kind::Idr } else { Kind::I });
        }
        let enough = self.p.group.min(self.queue.len());
        let (mut most, mut last) = (enough, Kind::P);
        for k in 0..enough {
            if k > 0 && (self.queue[k].key || self.cut(k)) {
                most = k;
                break;
            }
            if self.key_due(k) {
                // (k > 0: with an open group the pictures before it may refer to it)
                (most, last) = if self.p.open_gop { (k + 1, Kind::Cra) } else { (k, Kind::P) };
                break;
            }
        }
        let n = self.group(most);
        self.place(n, if n == most { last } else { Kind::P })
    }

    fn between(&self, left: i32, right: i32, out: &mut Vec<Place>) {
        if self.p.pyramid {
            pyramid(left, right, 1, out);
        } else {
            out.extend((left + 1..right).map(|at| Place { at, left, right, layer: 1, reference: false }));
        }
    }

    /// Takes `n` pictures from the queue as a group whose last one is of this kind.
    fn place(&mut self, n: usize, kind: Kind) -> Vec<Placed> {
        let last = n as i32 - 1;
        let mut places = vec![Place { at: last, left: -1, right: -1, layer: 0, reference: true }];
        self.between(-1, last, &mut places);
        if n > 1 {
            self.run = n;
        }
        let scene = (kind.intra() && (self.anchor.is_none() || self.cut(n - 1))).then(|| self.scene_cost(n - 1));
        let display = self.display(last);
        if kind == Kind::Idr {
            (self.base, self.last_key) = (display, display);
        } else if kind == Kind::Cra {
            self.last_key = display;
        }
        let trees = self.trees(&places, kind);
        let ahead = self.p.wants_ahead().then(|| self.ahead(&places, kind));

        let first = if kind.intra() { None } else { Some((last, -1, None)) };
        let wanted: Vec<_> =
            first.into_iter().chain(places[1..].iter().map(|p| (p.at, p.left, Some(p.right)))).collect();
        self.prepare(&wanted);

        let noise = {
            // (the picture after it says it for one that begins a scene)
            let known = (0..self.queue.len().min(n + 1)).filter(|k| !self.queue[*k].key && !self.cut(*k));
            let of = known.filter_map(|k| self.queue[k].next.as_ref().map(|e| e.noise));
            let (sum, count) = of.fold((0.0, 0), |(s, c), e| (s + e, c + 1));
            sum / count.max(1) as f32
        };
        let depth = depth_of(n);
        let mut out = Vec::new();
        for (i, (p, tree)) in places.iter().zip(trees).enumerate() {
            let kind = match i {
                0 if kind == Kind::P && self.p.past_b => Kind::B,
                0 => kind,
                _ => Kind::B,
            };
            let est = match (kind.intra(), i) {
                (true, _) => None,
                (_, 0) => Some(self.est(p.at, -1, None)),
                _ => Some(self.est(p.at, p.left, Some(p.right))),
            };
            let small = self.small(p.at);
            let refs = self.references(&places, i, kind);
            let mut keep: Vec<i64> = self.held.iter().map(|h| h.0).collect();
            keep.retain(|d| !refs.iter().flatten().any(|r| r == d));
            out.push(Placed {
                kind,
                base: self.base,
                layer: p.layer,
                depth,
                reference: p.reference,
                refs,
                keep,
                cost: est.as_ref().map_or(small.intra_sum, |e| e.cost),
                est,
                tree,
                scene: scene.filter(|_| i == 0),
                noise,
                ahead: None,
                small,
            });
            if p.reference {
                self.held.push((self.display(p.at), p.layer));
            }
        }
        if let Some((all, to_key)) = ahead {
            for (i, o) in out.iter_mut().enumerate() {
                o.ahead = Some((all[i + 1..].to_vec(), to_key));
            }
        }
        self.anchor = Some(self.small(last));
        self.queue.drain(..n);
        out
    }

    /// The references of picture `i` of a group. Drops from those held what it and later ones do not need.
    fn references(&mut self, places: &[Place], i: usize, kind: Kind) -> [Vec<i64>; 2] {
        let now = self.display(places[i].at);
        if kind == Kind::Idr {
            self.held.clear();
            return [Vec::new(), Vec::new()];
        }
        // after a key picture nothing before it is there any more
        let last_key = self.last_key;
        if now > last_key {
            self.held.retain(|h| h.0 >= last_key);
        }
        // those around pictures that are still to come must stay; then the nearest, anchors first
        let ends: Vec<i64> = places[i..].iter().flat_map(|p| [self.display(p.left), self.display(p.right)]).collect();
        let first = self.display(places[0].at);
        let worth = |h: &(i64, u8)| {
            let far = (h.0 - if i == 0 { now } else { first }).abs();
            (!ends.contains(&h.0), far + 4 * h.1 as i64 * (i == 0) as i64)
        };
        while self.held.len() >= self.p.pictures {
            let (k, _) = self.held.iter().enumerate().max_by_key(|(_, h)| worth(h)).unwrap();
            self.held.remove(k);
        }
        if kind.intra() {
            return [Vec::new(), Vec::new()];
        }
        let (mut past, mut future): (Vec<i64>, Vec<i64>) = self.held.iter().map(|h| h.0).partition(|d| *d < now);
        past.sort_by_key(|d| now - d);
        future.sort_by_key(|d| d - now);
        if i == 0 {
            // the last anchor comes first: it is coded best
            let anchor = self.display(-1);
            past.sort_by_key(|d| *d != anchor);
            // (pictures between are nearer, but would have to be done first: anchors need only anchors, so that
            // threads have several groups to work on)
            past.retain(|d| *d == anchor || self.held.iter().any(|h| h.0 == *d && h.1 == 0));
            past.truncate(self.p.refs);
            return if kind == Kind::B { [past.clone(), past] } else { [past, Vec::new()] };
        }
        past.truncate(self.p.b_refs[0]);
        future.truncate(self.p.b_refs[1]);
        if past.is_empty() {
            past = future.clone();
        }
        [past, future]
    }

    /// What the blocks of the pictures of a group are worth to later ones, as QP offsets.
    ///
    /// Later groups are taken to be as long as this one or the last. What is known of pictures between is
    /// used, and else the motion from picture to picture.
    fn trees(&mut self, places: &[Place], kind: Kind) -> Vec<Vec<f32>> {
        let none = vec![Vec::new(); places.len()];
        if !self.p.tree || matches!(self.p.rate, Rate::Qp(_)) {
            return none;
        }
        let first = places[0].at as usize;
        let mut end = (self.queue.len() - 1).min(first + self.p.lookahead);
        for k in first + 1..=end {
            if self.key_due(k) || self.cut(k) || self.queue[k].next.is_none() {
                end = k - 1;
                break;
            }
        }
        let n = self.queue[0].small.intra.len();
        let run = if places.len() > 1 { places.len() } else { self.run.max(1) };
        let mut anchors = vec![first];
        while anchors[anchors.len() - 1] < end {
            anchors.push((anchors[anchors.len() - 1] + run).min(end));
        }
        let steps: Vec<_> = anchors.windows(2).map(|w| (w[1] as i32, w[0] as i32, None)).collect();
        self.prepare(&steps);
        // from the last group to this one
        let mut taken = vec![0f32; n];
        for w in anchors.windows(2).rev() {
            let (l, r) = (w[0] as i32, w[1] as i32);
            let mut group = vec![Place { at: r, left: l, right: l, layer: 0, reference: true }];
            self.between(l, r, &mut group);
            let all = self.flow(&group, taken, false);
            taken = all.1;
        }
        let (mut all, _) = self.flow(places, taken, kind.intra());
        for (p, t) in places.iter().zip(&mut all) {
            *t = if p.reference { self.offsets(p.at, t) } else { Vec::new() };
        }
        all
    }

    /// What is taken from each picture of a group, and from the anchor before it. `taken`: from its own
    /// anchor by later ones.
    fn flow(&mut self, group: &[Place], taken: Vec<f32>, intra: bool) -> (Vec<Vec<f32>>, Vec<f32>) {
        let n = taken.len();
        let mut from = vec![Vec::new(); group.len()];
        for (f, p) in from.iter_mut().zip(group).filter(|(_, p)| p.reference) {
            *f = vec![0f32; if p.layer == 0 { 0 } else { n }];
        }
        from[0] = taken;
        let mut before = vec![0f32; n];
        let start = group[0].left;
        for i in (0..group.len()).rev() {
            let p = group[i];
            if i == 0 && intra {
                break;
            }
            let small = self.small(p.at);
            let own = std::mem::take(&mut from[i]);
            let weighted = self.p.aq;
            let worth = self.p.worth[(p.layer as usize).min(4)];
            let key = [self.display(p.left), self.display(p.right)];
            let known = self.queue[p.at as usize].ests.iter().find(|(k, _)| *k == key).map(|(_, e)| e.clone());
            let taken = (!own.is_empty()).then_some(&own[..]);
            if i == 0 {
                let e = self.est(p.at, start, None);
                look::propagate(&small, &e, weighted, taken, None, worth, [Some(&mut before), None]);
            } else {
                let mut ends = [p.left, p.right].map(|e| {
                    if e == start {
                        std::mem::take(&mut before)
                    } else {
                        let k = group.iter().position(|q| q.at == e).expect("in the group");
                        std::mem::take(&mut from[k])
                    }
                });
                let (est, scaled) = match known {
                    Some(e) => (Some(e), None),
                    None => (self.queue[p.at as usize].next.clone(), Some([p.at - p.left, p.at - p.right])),
                };
                if let Some(est) = est {
                    let [l, r] = &mut ends;
                    look::propagate(&small, &est, weighted, taken, scaled, worth, [Some(l), Some(r)]);
                }
                for (e, v) in [p.left, p.right].into_iter().zip(ends) {
                    if e == start {
                        before = v;
                    } else {
                        let k = group.iter().position(|q| q.at == e).expect("in the group");
                        from[k] = v;
                    }
                }
            }
            from[i] = own;
        }
        (from, before)
    }

    fn offsets(&self, k: i32, taken: &[f32]) -> Vec<f32> {
        let strength = TREE * self.p.tree_strength * (1.0 - self.p.qcomp);
        let small = self.small(k);
        let of = |(i, t): (usize, &f32)| {
            let own = small.intra[i].max(1) as f32 * if self.p.aq { small.weight[i] } else { 1.0 };
            let kept = fmath::log2(((own + t) / own) as f64) as f32;
            // faint texture is worth its bits where later pictures take it over
            let faint = if self.p.aq { look::faint(small.energy[i]) } else { 0.0 };
            -strength * kept - FAINT * self.p.aq_strength * faint * (kept / 3.0).min(1.0)
        };
        taken.iter().enumerate().map(of).collect()
    }

    /// What a picture of the scene that begins with `k` will cost: the mean of those that are known, or a
    /// guess from the first.
    fn scene_cost(&self, k: usize) -> u64 {
        let known = (k + 1..self.queue.len())
            .take_while(|k| !self.cut(*k))
            .filter_map(|k| self.queue[k].next.as_ref().map(|e| e.cost));
        let (sum, n) = known.fold((0, 0), |(s, n), c| (s + c, n + 1));
        match n {
            0 => self.queue[k].small.intra_sum * 3 / 20,
            _ => sum / n,
        }
    }

    /// The pictures of a group and those after it, as far as they are known, in coding order.
    fn ahead(&mut self, places: &[Place], kind: Kind) -> (Vec<Expected>, usize) {
        let mut all = Vec::new();
        for (i, p) in places.iter().enumerate() {
            let (kind, cost) = match i {
                0 if kind.intra() => (kind, self.small(p.at).intra_sum),
                0 => (kind, self.est(p.at, -1, None).cost),
                _ => (Kind::B, self.est(p.at, p.left, Some(p.right)).cost),
            };
            all.push(Expected { kind, layer: p.layer, cost });
        }
        let run = if places.len() > 1 { places.len() } else { self.run.max(1) };
        let first = places[0].at as usize;
        let mut to_key = self.p.keyint as i64 - 1 - (self.display(first as i32) - self.last_key);
        let mut since = 0;
        for k in first + 1..self.queue.len() {
            since += 1;
            let w = &self.queue[k];
            let cost = w.next.as_ref().map_or(0, |e| e.cost);
            let e = if w.key || self.cut(k) || to_key <= 0 {
                (to_key, since) = (self.p.keyint as i64, 0);
                Expected { kind: Kind::I, layer: 0, cost: w.small.intra_sum }
            } else if since % run == 0 {
                Expected { kind: Kind::P, layer: 0, cost }
            } else {
                // (halfway is the first layer, every other picture the last one)
                let layer = depth_of(run).saturating_sub((since % run).trailing_zeros() as u8).max(1);
                Expected { kind: Kind::B, layer, cost }
            };
            all.push(e);
            to_key -= 1;
        }
        (all, to_key.max(0) as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::View;

    /// A picture of a scene that moves with `t`, but for number 9.
    fn picture(scene: usize, t: usize) -> Small {
        let (w, h) = (192, 128);
        let y: Vec<u8> = (0..w * h)
            .map(|i| {
                let (x, y) = (((i % w + if scene == 9 { 0 } else { 2 * t }) / 6) as u32, (i / w / 5) as u32);
                let v = x.wrapping_mul(0x9e3779b1)
                    ^ y.wrapping_mul(0x85ebca77)
                    ^ (scene as u32 + 1).wrapping_mul(0x27d4eb2f);
                (v.wrapping_mul(0xc2b2ae3d) >> 24) as u8 / 2 + 30 * (scene as u8 % 4)
            })
            .collect();
        let c = vec![128u8; w * h / 4];
        let v = View {
            planes: [&y, &c, &c],
            stride: [w, w / 2, w / 2],
            width: w,
            height: h,
            shift: (1, 1),
            count: 3,
            depth: 8,
        };
        Small::new(&v, t as i64, false)
    }

    /// Runs a decider; checks that all pictures come once and that references are there when they are
    /// needed and when a decoder keeps no more than the limits.
    fn run(p: Params, n: usize, scene: impl Fn(usize) -> usize, keys: &[usize]) -> Vec<Placed> {
        let p = Arc::new(p);
        let mut d = Decider::new(p.clone());
        let mut out = Vec::new();
        for t in 0..n {
            d.push(picture(scene(t), t), keys.contains(&t));
            out.extend(d.next(false));
        }
        loop {
            let more = d.next(true);
            if more.is_empty() {
                break;
            }
            out.extend(more);
        }
        let mut shown: Vec<i64> = out.iter().map(|o| o.small.display).collect();
        shown.sort_unstable();
        assert_eq!(shown, (0..n as i64).collect::<Vec<_>>());
        let (mut held, mut key): (Vec<(i64, u8)>, i64) = (Vec::new(), 0);
        for (i, o) in out.iter().enumerate() {
            let now = o.small.display;
            let all: Vec<i64> = o.refs.iter().flatten().chain(&o.keep).copied().collect();
            for r in &all {
                assert!(held.iter().any(|h| h.0 == *r), "{now}: {r} is gone");
                assert!(now < key || *r >= key, "{now} refers to {r} before {key}");
            }
            held.retain(|h| all.contains(&h.0));
            assert!(held.len() < p.pictures, "{} held", held.len());
            for r in o.refs.iter().flatten() {
                let layer = held.iter().find(|h| h.0 == *r).unwrap().1;
                assert!(o.kind == Kind::P || o.layer == 0 || layer < o.layer || *r < now);
            }
            assert_eq!(o.kind.intra(), o.refs[0].is_empty());
            assert_eq!(o.kind == Kind::B, !o.refs[1].is_empty());
            if o.kind.key() {
                key = now;
            }
            let waiting = out[..i].iter().filter(|b| b.small.display > now).count();
            assert!(waiting <= p.reorder(), "{waiting} before {now}");
            if o.reference {
                held.push((now, o.layer));
            }
        }
        out
    }

    fn text(out: &[Placed]) -> String {
        let name = |k: Kind| match k {
            Kind::Idr => 'K',
            Kind::Cra => 'C',
            Kind::I => 'I',
            Kind::P => 'P',
            Kind::B => 'b',
        };
        let mut v: Vec<_> = out.iter().map(|o| (o.small.display, name(o.kind))).collect();
        v.sort_unstable();
        v.into_iter().map(|v| v.1).collect()
    }

    fn params(group: usize) -> Params {
        Params { group, adapt: false, past_b: false, ..Params::new(192, 128) }
    }

    #[test]
    fn a_pyramid() {
        let out = run(params(8), 18, |_| 0, &[]);
        assert_eq!(text(&out), "KbbbbbbbPbbbbbbbPP");
        let order: Vec<_> = out.iter().take(9).map(|o| (o.small.display, o.layer)).collect();
        assert_eq!(order, [(0, 0), (8, 0), (4, 1), (2, 2), (1, 3), (3, 3), (6, 2), (5, 3), (7, 3)]);
        assert_eq!(out.iter().filter(|o| o.reference).count(), 2 * 4 + 2);
        // what is predicted from is worth more
        let mean = |o: &Placed| o.tree.iter().sum::<f32>() / o.tree.len().max(1) as f32;
        assert!(mean(&out[0]) < mean(&out[2]) && mean(&out[2]) < -0.5 && out[4].tree.is_empty());
    }

    #[test]
    fn keys_cuts_and_any_group() {
        for group in [1, 2, 3, 5, 8, 16] {
            for open_gop in [false, true] {
                for adapt in [false, true] {
                    for past_b in [false, true] {
                        let p = Params {
                            keyint: 20,
                            min_keyint: 5,
                            scenecut: 90.0,
                            open_gop,
                            adapt,
                            past_b,
                            ..params(group)
                        };
                        let out = run(p, 61, |t| (t >= 27) as usize + (t >= 29) as usize, &[50]);
                        let t = text(&out);
                        assert_eq!((&t[..1], &t[27..28], &t[29..30], &t[50..51]), ("K", "K", "I", "K"), "{t}");
                        let c = t.find('C').map(|c| c as i32).unwrap_or(-1);
                        // (a group of one has nothing before its key picture)
                        assert!(c == if open_gop { 20 } else { -1 } || !open_gop || group == 1, "{t}");
                    }
                }
            }
        }
    }

    #[test]
    fn still_pictures_have_long_groups() {
        let p = Params { adapt: true, ..params(8) };
        let out = run(p, 33, |_| 9, &[]);
        assert!(out.iter().filter(|o| o.layer == 3).count() == 16, "{}", text(&out));
    }

    #[test]
    fn what_comes_is_told() {
        let p = Params { rate: Rate::Average(1e6), keyint: 20, open_gop: false, ..params(4) };
        let out = run(p, 41, |_| 0, &[]);
        let (all, to_key) = out[1].ahead.as_ref().unwrap();
        let layers: Vec<u8> = all[..11].iter().map(|e| e.layer).collect();
        assert_eq!(layers, [1, 2, 2, 2, 1, 2, 0, 2, 1, 2, 0]);
        assert_eq!(all.iter().position(|e| e.kind == Kind::I), Some(3 + 20 - 5));
        assert!(*to_key < 20);
    }
}
