//! From pictures in the order of display to packets: which pictures are coded when, from what others
//! and how well.
//!
//! Pictures are coded in groups. The last of a group comes first, without being shown; those before
//! it follow from the middle outwards, each predicted from both sides. A picture that was coded
//! ahead of its time is shown later by a frame of one byte.
use crate::frame::{Coder, Plan};
use crate::look::{Link, Look, Small};
use crate::pic::Pic;
use crate::rate::Rate;
use crate::search::Effort;
use fffmpeg_vp9::pixel::Pixel;
use fffmpeg_vp9::tables::AC_QLOOKUP;
use std::collections::{HashMap, VecDeque};
use std::io::Write;
use std::sync::Arc;

/// What decides about the quantizer.
#[derive(Clone, Debug)]
pub enum RateControl {
    Lossless,
    /// A quality: the step of the quantizer for a picture nobody is predicted from.
    Quality(f64),
    /// So many bits per picture on average, but never finer than a step.
    Bitrate {
        bits: f64,
        finest: f64,
    },
}

#[derive(Clone, Debug)]
pub struct Config {
    pub width: usize,
    pub height: usize,
    pub bit_depth: u8,
    pub threads: usize,
    pub rate: RateControl,
    /// Distance of pictures without references at most; 0: all are.
    pub gop: usize,
    /// Pictures looked at ahead.
    pub lag: usize,
    /// Whether pictures may be coded before those shown earlier.
    pub reorder: bool,
    pub color: (u8, bool),
    pub effort: Effort,
    pub tile_cols_log2: u8,
    pub tile_rows_log2: u8,
    pub error_resilient: bool,
    pub sharpness: u8,
    /// Pictures without references where a scene begins.
    pub scene_cuts: bool,
    pub fps: f64,
    pub tune: Tune,
}

/// Numbers that were found by trying.
#[derive(Clone, Debug)]
pub struct Tune {
    /// The worth of a bit in squared steps of the quantizer.
    pub lambda: f64,
    /// Steps of the quantizer relative to the base: key pictures, the ends of groups, and the
    /// levels between.
    pub levels: [f64; 6],
    pub group: usize,
    /// How much finer pictures are coded that others are predicted from: the power of the step.
    pub worth: f64,
    /// The same for the differences within a picture.
    pub local: f64,
    /// Steps without pictures coded ahead: keys, every eighth picture, fourth, second, the others.
    pub flat: [f64; 5],
    /// And `worth` without them.
    pub flat_worth: f64,
    /// The steps differ less if the pictures change by more than this; how fast, and the least power.
    pub flat_change: [f64; 3],
    /// Whether such pictures may be predicted from the average of two.
    pub pairs: bool,
    /// What an error of the chroma counts against one of the luma, and how much finer its quantizer is
    /// (as a difference of the index).
    pub chroma: f64,
    pub finer_chroma: u8,
    /// For transparency: the part of the bits of the colours from which on it is coded as well as they
    /// are, the power of the step for less, and the least factor.
    pub share: [f64; 3],
}

impl Default for Tune {
    fn default() -> Tune {
        Tune {
            lambda: 0.1,
            levels: [0.6, 0.85, 1.0, 1.0, 1.05, 1.1],
            group: 16,
            worth: 0.4,
            local: 0.4,
            flat: [0.33, 0.6, 0.85, 1.0, 1.2],
            flat_worth: 0.2,
            flat_change: [0.25, 5.0, 0.45],
            pairs: true,
            chroma: 1.5,
            finer_chroma: 0,
            share: [0.25, 0.25, 0.25],
        }
    }
}

/// A picture in the order of display.
struct Source<P> {
    pic: Arc<Pic<P>>,
    force_key: bool,
    /// Bytes of the colours that this is the transparency of; 0: it is not.
    beside: usize,
}

/// A coded packet, which shows one picture.
pub struct Packet {
    pub data: Vec<u8>,
    /// Number of the picture shown.
    pub shown: u64,
    pub key: bool,
}

/// What the slots of the decoder have.
type Slots = [Option<u64>; 8];

/// One frame of the stream.
#[derive(Clone, Copy, Debug)]
enum Act {
    Code(Step),
    /// Shows a picture coded before.
    Show {
        number: u64,
        slot: u8,
    },
}

/// How a picture is coded. `level`: 0 key, 1 end of a group, from 2 on those between.
#[derive(Clone, Copy, Debug)]
struct Step {
    number: u64,
    level: usize,
    show: bool,
    refresh: u8,
    refs: [u8; 3],
    usable: [bool; 3],
    future: bool,
    link: Link,
}

pub struct Engine<P: Pixel> {
    cfg: Config,
    coder: Coder<P>,
    queue: VecDeque<Source<P>>,
    /// The number of the first in the queue.
    first: u64,
    /// Since the last key picture.
    since_key: usize,
    slots: Slots,
    look: Look,
    pub rate: Rate,
    /// Where the costs of a first pass go.
    pub collect: Option<std::io::BufWriter<std::fs::File>>,
    /// Frames for the next packet.
    pending: Vec<Vec<u8>>,
    pub out: VecDeque<Packet>,
    /// (number, kind, quantizer index, bytes, filter level), for reports.
    pub log: Vec<(u64, usize, u8, usize, u8)>,
}

/// The quantizer index for a step size on the scale of 8 bits.
pub fn index_of(step: f64) -> u8 {
    let t = &AC_QLOOKUP[0];
    let i = t.iter().position(|s| *s as f64 >= step).unwrap_or(255);
    // the nearer of the two
    if i > 0 && step - (t[i - 1] as f64) < t[i] as f64 - step {
        i as u8 - 1
    } else {
        i as u8
    }
}

/// The step libvpx has in mind for a quality of 0..=63.
pub fn step_of(crf: f64) -> f64 {
    let i = (crf * 4.0).clamp(1.0, 255.0);
    let (a, b) = (AC_QLOOKUP[0][i as usize] as f64, AC_QLOOKUP[0][(i as usize + 1).min(255)] as f64);
    a + (b - a) * i.fract()
}

/// The slot of the best picture among those that `f` accepts: the latest, or the earliest.
fn find(slots: &Slots, latest: bool, f: impl Fn(u64) -> bool) -> Option<usize> {
    let i = (0..8).filter(|i| slots[*i].is_some_and(&f));
    if latest {
        i.max_by_key(|i| (slots[*i], 8 - *i))
    } else {
        i.min_by_key(|i| (slots[*i], *i))
    }
}

/// Plans a picture and brings the slots up to date.
fn plan(slots: &mut Slots, number: u64, level: usize, show: bool, keep: bool) -> Step {
    let key = level == 0;
    let (mut refs, mut usable, mut future) = ([0u8; 3], [false; 3], false);
    let mut link = Link { number, from: [None; 2], both: true };
    if let (false, Some(last)) = (key, find(slots, true, |n| n < number)) {
        let before = slots[last].unwrap();
        let second = find(slots, true, |n| n < before);
        refs = [last as u8; 3];
        usable[0] = true;
        link.from[0] = Some(before);
        if let Some(s) = second {
            refs[1] = s as u8;
            usable[1] = true;
        }
        if let Some(a) = find(slots, false, |n| n > number) {
            refs[2] = a as u8;
            usable[2] = true;
            future = true;
            link.from[1] = slots[a];
        } else if let Some(t) = second.and_then(|s| find(slots, true, |n| Some(n) < slots[s])) {
            refs[2] = t as u8;
            usable[2] = true;
        }
    }
    let mut refresh = if key { 0xff } else { 0 };
    if keep && !key {
        // a slot whose picture is in another one too, or the oldest
        let slot = (0..8)
            .find(|i| slots[*i].is_none() || (0..*i).any(|j| slots[j] == slots[*i]))
            .or_else(|| (0..8).filter(|i| slots[*i] < Some(number)).min_by_key(|i| slots[*i]))
            .unwrap_or(0);
        refresh = 1 << slot;
    }
    for (i, s) in slots.iter_mut().enumerate() {
        if refresh >> i & 1 == 1 {
            *s = Some(number);
        }
    }
    Step { number, level, show, refresh, refs, usable, future, link }
}

/// Plans the pictures from `a` to before `b`, which is coded.
fn between(slots: &mut Slots, a: u64, b: u64, level: usize, acts: &mut Vec<Act>) {
    if a >= b {
        return;
    }
    let m = (a + b) / 2;
    let now = m == a;
    // kept if others are predicted from it
    let step = plan(slots, m, level, now, b - a > 1);
    acts.push(Act::Code(step));
    between(slots, a, m, level + 1, acts);
    if !now {
        show(slots, m, acts);
    }
    between(slots, m + 1, b, level + 1, acts);
}

fn show(slots: &Slots, number: u64, acts: &mut Vec<Act>) {
    let slot = slots.iter().position(|s| *s == Some(number)).expect("hidden pictures are kept") as u8;
    acts.push(Act::Show { number, slot });
}

/// Plans the `n` pictures from `start` on.
fn group(slots: &mut Slots, start: u64, n: usize) -> Vec<Act> {
    let end = start + n as u64 - 1;
    let mut acts = vec![Act::Code(plan(slots, end, 1, n == 1, true))];
    if n > 1 {
        between(slots, start, end, 2, &mut acts);
        show(slots, end, &mut acts);
    }
    acts
}

/// The level of a picture so many behind the last key picture, where none is coded ahead.
fn level_of(since: usize) -> usize {
    match since {
        0 => 0,
        _ => 4 - since.trailing_zeros().min(3) as usize,
    }
}

/// Plans a picture predicted from those before it only: the last, the last that is better than
/// that, and the last of the best.
fn forward(slots: &mut Slots, number: u64, since: usize, pairs: bool) -> Step {
    let key = number - since as u64;
    let level = level_of(since);
    let of = |n: u64| if n < key { usize::MAX } else { level_of((n - key) as usize) };
    let last = find(slots, true, |n| n >= key).unwrap_or(0);
    let before = slots[last].unwrap_or(0);
    let mut refs = [last as u8; 3];
    let mut usable = [true, false, false];
    let mut link = Link { number, from: [Some(before), None], both: pairs };
    let best = find(slots, true, |n| n >= key && n < before && of(n) < 2);
    let better =
        find(slots, true, |n| n >= key && n < before && of(n) < of(before) && Some(n) != best.and_then(|b| slots[b]))
            .or_else(|| find(slots, true, |n| n >= key && n < before && Some(n) != best.and_then(|b| slots[b])));
    for (i, r) in [(1, better), (2, best)] {
        if let Some(r) = r {
            (refs[i], usable[i]) = (r as u8, true);
        }
    }
    link.from[1] = best.or(better).and_then(|b| slots[b]);
    // the newest goes where nothing of use is: the two best are kept, and then the later ones
    let second = best.and_then(|b| find(slots, true, |n| n >= key && Some(n) < slots[b] && of(n) < 2));
    let slot = (0..8)
        .find(|i| slots[*i].is_none() || (0..*i).any(|j| slots[j] == slots[*i]))
        .or_else(|| (0..8).filter(|i| Some(*i) != best && Some(*i) != second).min_by_key(|i| slots[*i]))
        .unwrap_or(0);
    slots[slot] = Some(number);
    Step { number, level, show: true, refresh: 1 << slot, refs, usable, future: pairs && usable[2], link }
}

fn links(acts: &[Act]) -> impl Iterator<Item = Link> + '_ {
    acts.iter().filter_map(|a| match a {
        Act::Code(s) => Some(s.link),
        _ => None,
    })
}

impl<P: Pixel> Engine<P> {
    pub fn new(cfg: Config) -> Engine<P> {
        let mut coder = Coder::new(cfg.width, cfg.height, cfg.bit_depth, cfg.threads, cfg.effort);
        coder.tile_cols_log2 = cfg.tile_cols_log2;
        coder.tile_rows_log2 = cfg.tile_rows_log2;
        coder.error_resilient = cfg.error_resilient;
        coder.sharpness = cfg.sharpness;
        Engine {
            rate: Rate::new(&cfg),
            cfg,
            coder,
            queue: VecDeque::new(),
            first: 0,
            since_key: 0,
            slots: [None; 8],
            look: Look::default(),
            collect: None,
            pending: Vec::new(),
            out: VecDeque::new(),
            log: Vec::new(),
        }
    }

    pub fn rate_control(&self) -> &RateControl {
        &self.cfg.rate
    }

    /// What a first pass found.
    pub fn set_first_pass(&mut self, bits: Vec<(f64, bool)>) {
        self.rate.set_first_pass(bits);
    }

    /// The next picture in the order of display, filled by `fill`.
    pub fn push(&mut self, force_key: bool, fill: impl FnOnce(&mut Pic<P>)) {
        self.push_beside(force_key, 0, fill);
    }

    /// The same for the transparency of a picture whose colours took so many bytes.
    pub fn push_beside(&mut self, force_key: bool, beside: usize, fill: impl FnOnce(&mut Pic<P>)) {
        let pic = self.coder.picture(fill);
        // SAFETY: nobody uses the picture yet.
        unsafe { pic.extend() };
        let number = self.first + self.queue.len() as u64;
        self.look.add(number, Arc::new(Small::new(&pic, self.cfg.bit_depth)));
        self.queue.push_back(Source { pic, force_key, beside });
        while self.queue.len() > self.cfg.lag.max(1) {
            self.next();
        }
    }

    /// Codes all that is left.
    pub fn finish(&mut self) {
        while !self.queue.is_empty() {
            self.next();
        }
    }

    /// Whether a picture that waits starts anew.
    fn is_key(&mut self, i: usize, since: usize) -> bool {
        let number = self.first + i as u64;
        number == 0
            || self.queue[i].force_key
            || since >= self.cfg.gop
            || self.cfg.scene_cuts && self.look.is_cut(number)
    }

    /// The pictures from `i` on that are coded as a group.
    fn length(&mut self, i: usize, since: usize) -> usize {
        let most = if self.cfg.reorder { self.cfg.tune.group.min(self.cfg.lag.max(1)) } else { 1 };
        let left = self.queue.len() - i;
        (1..most.min(left)).find(|n| self.is_key(i + n, since + n)).unwrap_or(most.min(left)).max(1)
    }

    /// Codes the next group.
    fn next(&mut self) {
        let start = self.first;
        let key = self.is_key(0, self.since_key);
        let mut slots = self.slots;
        let acts = if key {
            let s = plan(&mut slots, start, 0, true, true);
            vec![Act::Code(s)]
        } else if self.cfg.reorder {
            let n = self.length(0, self.since_key);
            group(&mut slots, start, n)
        } else {
            vec![Act::Code(forward(&mut slots, start, self.since_key, self.cfg.tune.pairs))]
        };
        let n = acts.iter().filter(|a| matches!(a, Act::Code(_))).count();
        let since = if key { 1 } else { self.since_key + n };
        // and what is likely to follow, as far as it can be seen
        let mut all: Vec<Link> = links(&acts).collect();
        let (mut then, mut i, mut s) = (slots, n, since);
        while i < self.queue.len() && !self.is_key(i, s) {
            let m = self.length(i, s);
            let number = start + i as u64;
            if self.cfg.reorder {
                all.extend(links(&group(&mut then, number, m)));
            } else {
                all.push(forward(&mut then, number, s, self.cfg.tune.pairs).link);
            }
            (i, s) = (i + m, s + m);
        }
        let lossless = matches!(self.cfg.rate, RateControl::Lossless);
        let worth = if lossless { HashMap::new() } else { self.look.worth(&all, self.cfg.threads) };
        let base = self.rate.start(&mut self.look, &all, n, key);
        let base = base * self.share(base, all.len());
        let mut acts = &acts[..];
        while let [act, rest @ ..] = acts {
            match (act, rest) {
                // two pictures that nothing is predicted from, with another shown between them
                (Act::Code(s), [Act::Show { number, slot }, Act::Code(t), behind @ ..])
                    if s.show && t.show && s.refresh | t.refresh == 0 && context(s.level) == context(t.level) =>
                {
                    self.code(&[s, t], &worth, base, Some((*number, *slot)));
                    acts = behind;
                }
                (Act::Code(s), _) => {
                    self.code(&[s], &worth, base, None);
                    acts = rest;
                }
                (Act::Show { number, slot }, _) => {
                    self.show(*number, *slot);
                    acts = rest;
                }
            }
        }
        self.slots = slots;
        self.queue.drain(..n);
        self.first += n as u64;
        self.since_key = since;
        let first = self.first;
        // (the one before the next is compared with it)
        self.look.keep(|n| n + 1 >= first || slots.contains(&Some(n)));
    }

    /// How much finer transparency is coded: it often takes next to nothing beside the colours, and
    /// then its errors can be made small for next to nothing too. The factor for the step.
    fn share(&self, base: f64, pictures: usize) -> f64 {
        let beside: usize = self.queue.iter().take(pictures).map(|s| s.beside).sum();
        if beside == 0 || !matches!(self.cfg.rate, RateControl::Quality(_)) {
            return 1.0;
        }
        let t = &self.cfg.tune;
        let share = self.rate.expected(base) / (beside as f64 * 8.0);
        (share / t.share[0]).powf(t.share[1]).clamp(t.share[2], 1.0)
    }

    fn packet(&mut self, shown: u64, key: bool) {
        let frames = std::mem::take(&mut self.pending);
        self.out.push_back(Packet { data: superframe(frames), shown, key });
    }

    fn show(&mut self, number: u64, slot: u8) {
        // marker, profile, show_existing_frame, slot
        let byte = if self.cfg.bit_depth > 8 { 0x98 } else { 0x88 } | slot;
        self.pending.push(vec![byte]);
        self.packet(number, false);
    }

    /// Codes a picture, or two; `between` is shown behind the first.
    fn code(&mut self, steps: &[&Step], worth: &HashMap<u64, Vec<f32>>, base: f64, mut between: Option<(u64, u8)>) {
        let t = &self.cfg.tune;
        let lossless = matches!(self.cfg.rate, RateControl::Lossless);
        let mut plans = Vec::with_capacity(2);
        for s in steps {
            let worth = worth.get(&s.number).map(|w| &w[..]);
            let mean = worth.map_or(0.0, |w| w.iter().sum::<f32>() as f64 / w.len() as f64);
            let step = if self.cfg.reorder {
                t.levels[s.level.min(5)] * (-t.worth * mean).exp2()
            } else {
                // where much changes from picture to picture good ones are of use for a shorter time
                let steep =
                    (1.0 - (self.rate.change - t.flat_change[0]) * t.flat_change[1]).clamp(t.flat_change[2], 1.0);
                t.flat[s.level.min(4)].powf(steep) * (-t.flat_worth * mean).exp2()
            };
            let step = base * step;
            let plan = Plan {
                key: s.level == 0,
                show: s.show,
                refresh: s.refresh,
                refs: s.refs,
                usable: s.usable,
                future: s.future,
                context: context(s.level),
                q_index: if lossless { 0 } else { index_of(step).max(1) },
                lambda: t.lambda,
                chroma: t.chroma,
                finer_chroma: t.finer_chroma,
                color: self.cfg.color,
                finer: worth
                    .filter(|_| t.local > 0.0 && !lossless)
                    .map(|w| w.iter().map(|v| (t.local * (*v as f64 - mean)) as f32).collect()),
            };
            plans.push((plan, &*self.queue[(s.number - self.first) as usize].pic));
        }
        let q_index: Vec<u8> = plans.iter().map(|p| p.0.q_index).collect();
        for ((c, s), q_index) in self.coder.encode(&plans).into_iter().zip(steps).zip(q_index) {
            let key = s.level == 0;
            self.rate.coded(s.number, key, c.data.len());
            self.log.push((s.number, s.level, q_index, c.data.len(), c.filter_level));
            if let Some(f) = &mut self.collect {
                // (a full disk shows at the end)
                let _ = writeln!(f, "{} {:.0} {}", s.number, Rate::at_one(c.data.len(), base, key), key as u8);
            }
            self.pending.push(c.data);
            if s.show {
                self.packet(s.number, key);
            }
            if let Some((number, slot)) = between.take() {
                self.show(number, slot);
            }
        }
    }
}

/// The probabilities a picture starts from, by its level.
fn context(level: usize) -> u8 {
    level.saturating_sub(1).min(3) as u8
}

/// Several frames in one packet (annex B).
fn superframe(frames: Vec<Vec<u8>>) -> Vec<u8> {
    if frames.len() == 1 {
        return frames.into_iter().next().unwrap();
    }
    let largest = frames.iter().map(|f| f.len()).max().unwrap_or(0) as u32;
    let bytes = (32 - largest.leading_zeros()).div_ceil(8).max(1) as usize;
    let marker = 0xc0 | (bytes as u8 - 1) << 3 | (frames.len() as u8 - 1);
    let mut out = frames.concat();
    out.push(marker);
    for f in &frames {
        out.extend_from_slice(&(f.len() as u32).to_le_bytes()[..bytes]);
    }
    out.push(marker);
    out
}
