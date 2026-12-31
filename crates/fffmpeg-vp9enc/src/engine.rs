//! From pictures in the order of display to packets: which pictures are coded when, from what others
//! and how well.
//!
//! Pictures are coded in groups. The last of a group comes first, without being shown; those before
//! it follow from the middle outwards, each predicted from both sides. A picture that was coded
//! ahead of its time is shown later by a frame of one byte.
use crate::frame::{Coder, Plan};
use crate::pic::Pic;
use crate::search::Effort;
use fffmpeg_vp9::pixel::Pixel;
use fffmpeg_vp9::tables::AC_QLOOKUP;
use std::collections::VecDeque;
use std::sync::Arc;

#[derive(Clone, Debug)]
pub struct Config {
    pub width: usize,
    pub height: usize,
    pub bit_depth: u8,
    pub threads: usize,
    /// Quality, 0..=63 as libvpx counts it; 0 with `lossless`.
    pub crf: f64,
    pub lossless: bool,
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
}

impl Default for Tune {
    fn default() -> Tune {
        Tune { lambda: 0.13, levels: [0.55, 0.7, 0.9, 1.0, 1.1, 1.15], group: 16 }
    }
}

/// A picture with its number in the order of display.
pub struct Source<P> {
    pub pic: Arc<Pic<P>>,
    pub force_key: bool,
}

/// A coded packet, which shows one picture.
pub struct Packet {
    pub data: Vec<u8>,
    /// Number of the picture shown.
    pub shown: u64,
    pub key: bool,
}

pub struct Engine<P: Pixel> {
    cfg: Config,
    coder: Coder<P>,
    queue: VecDeque<Source<P>>,
    /// The number of the first in the queue.
    first: u64,
    /// Since the last key picture.
    since_key: usize,
    /// What the slots have.
    slots: [Option<u64>; 8],
    /// Frames for the next packet.
    pending: Vec<Vec<u8>>,
    pub out: VecDeque<Packet>,
    /// (number, kind, quantizer index, bytes, filter level), for reports.
    pub log: Vec<(u64, usize, u8, usize, u8)>,
}

/// The quantizer index for a step size (that of 8 bits).
pub fn index_of(step: f64) -> u8 {
    AC_QLOOKUP[0].iter().position(|s| *s as f64 >= step).unwrap_or(255) as u8
}

/// The step the pictures of a quality have on average.
pub fn step_of(crf: f64) -> f64 {
    // the scale of libvpx: 0..=63 for 0..=255
    let i = (crf * 4.0).clamp(1.0, 255.0);
    let (a, b) = (AC_QLOOKUP[0][i as usize] as f64, AC_QLOOKUP[0][(i as usize + 1).min(255)] as f64);
    a + (b - a) * i.fract()
}

impl<P: Pixel> Engine<P> {
    pub fn new(cfg: Config) -> Engine<P> {
        let mut coder = Coder::new(cfg.width, cfg.height, cfg.bit_depth, cfg.threads, cfg.effort);
        coder.tile_cols_log2 = cfg.tile_cols_log2;
        coder.tile_rows_log2 = cfg.tile_rows_log2;
        coder.error_resilient = cfg.error_resilient;
        coder.sharpness = cfg.sharpness;
        Engine {
            cfg,
            coder,
            queue: VecDeque::new(),
            first: 0,
            since_key: 0,
            slots: [None; 8],
            pending: Vec::new(),
            out: VecDeque::new(),
            log: Vec::new(),
        }
    }

    /// A picture to fill and give to [`Engine::push`].
    pub fn picture(&mut self) -> Arc<Pic<P>> {
        self.coder.picture()
    }

    /// The next picture in the order of display. Its border need not be filled.
    pub fn push(&mut self, s: Source<P>) {
        // SAFETY: nobody uses the picture yet.
        unsafe { s.pic.extend() };
        self.queue.push_back(s);
        while self.queue.len() > self.cfg.lag.max(1) {
            self.group();
        }
    }

    /// Codes all that is left.
    pub fn finish(&mut self) {
        while !self.queue.is_empty() {
            self.group();
        }
    }

    /// Codes the next group.
    fn group(&mut self) {
        let start = self.first;
        if start == 0 || self.queue[0].force_key || self.since_key >= self.cfg.gop {
            self.code(start, 0, true);
            self.take(1);
            self.since_key = 1;
            return;
        }
        let most = if self.cfg.reorder { self.cfg.tune.group.min(self.cfg.lag.max(1)) } else { 1 };
        let mut n = most.min(self.queue.len()).min(self.cfg.gop - self.since_key).max(1);
        if let Some(k) = self.queue.iter().take(n).skip(1).position(|s| s.force_key) {
            n = k + 1;
        }
        let end = start + n as u64 - 1;
        self.code(end, 1, n == 1);
        if n > 1 {
            self.between(start, end, 2);
            self.show(end);
        }
        self.take(n);
        self.since_key += n;
    }

    /// Codes and shows the pictures from `a` to before `b`, which is coded.
    fn between(&mut self, a: u64, b: u64, level: usize) {
        if a >= b {
            return;
        }
        let m = (a + b) / 2;
        let now = m == a;
        self.code(m, level, now);
        self.between(a, m, level + 1);
        if !now {
            self.show(m);
        }
        self.between(m + 1, b, level + 1);
    }

    fn take(&mut self, n: usize) {
        self.queue.drain(..n);
        self.first += n as u64;
    }

    /// Shows a picture coded before.
    fn show(&mut self, number: u64) {
        let slot = self.slots.iter().position(|s| *s == Some(number)).expect("hidden pictures are kept");
        // marker, profile, show_existing_frame, slot
        let byte = if self.cfg.bit_depth > 8 { 0x98 } else { 0x88 } | slot as u8;
        self.pending.push(vec![byte]);
        self.packet(number, false);
    }

    fn packet(&mut self, shown: u64, key: bool) {
        let frames = std::mem::take(&mut self.pending);
        self.out.push_back(Packet { data: superframe(frames), shown, key });
    }

    /// Codes a picture. `level`: 0 key, 1 end of a group, from 2 on those between.
    fn code(&mut self, number: u64, level: usize, show: bool) {
        let source = self.queue[(number - self.first) as usize].pic.clone();
        let key = level == 0;
        // references: the nearest before, the nearest behind, and the next best
        let known = |s: &Self, f: &dyn Fn(u64) -> bool, near: bool| {
            let i = (0..8).filter(|i| s.slots[*i].is_some_and(f));
            if near {
                i.max_by_key(|i| (s.slots[*i], 8 - *i))
            } else {
                i.min_by_key(|i| (s.slots[*i], *i))
            }
        };
        let mut refs = [0u8; 3];
        let mut usable = [false; 3];
        let mut future = false;
        if !key {
            let last = known(self, &|n| n < number, true).expect("a picture before");
            let after = known(self, &|n| n > number, false);
            let before = self.slots[last];
            let second = known(self, &|n| Some(n) < before, true);
            refs = [last as u8; 3];
            usable[0] = true;
            if let Some(s) = second {
                refs[1] = s as u8;
                usable[1] = true;
            }
            if let Some(a) = after {
                refs[2] = a as u8;
                usable[2] = true;
                future = true;
            } else if let Some(s) = second {
                // a third from the past
                let third = known(self, &|n| Some(n) < self.slots[s], true);
                if let Some(t) = third {
                    refs[2] = t as u8;
                    usable[2] = true;
                }
            }
        }
        // kept if others are predicted from it or it is to be shown later
        let keep = level <= 1 || !show || !self.cfg.reorder;
        let mut refresh = 0;
        if keep && !key {
            // the oldest that is not one of the last two ends of groups
            let slot = (0..8)
                .find(|i| self.slots[*i].is_none() || (0..*i).any(|j| self.slots[j] == self.slots[*i]))
                .or_else(|| (0..8).filter(|i| self.slots[*i] < Some(number)).min_by_key(|i| self.slots[*i]))
                .unwrap();
            refresh = 1 << slot;
        }
        let t = &self.cfg.tune;
        let step = step_of(self.cfg.crf) * t.levels[level.min(5)];
        let q_index = if self.cfg.lossless { 0 } else { index_of(step).max(1) };
        let plan = Plan {
            key,
            show,
            refresh,
            refs,
            usable,
            future,
            context: if level <= 1 { 0 } else { (level - 1).min(3) as u8 },
            q_index,
            lambda: t.lambda,
            color: self.cfg.color,
        };
        let c = self.coder.encode(&plan, &source);
        for i in 0..8 {
            if key || refresh >> i & 1 == 1 {
                self.slots[i] = Some(number);
            }
        }
        self.log.push((number, level, q_index, c.data.len(), c.filter_level));
        self.pending.push(c.data);
        if show {
            self.packet(number, key);
        }
    }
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
