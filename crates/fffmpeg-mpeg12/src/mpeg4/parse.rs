//! From the bits of a picture to macroblocks: vectors, and coefficients that are ready for the
//! inverse transform. This needs no samples, so pictures can be read side by side.
use super::header::{signed, Kind, Layer, Picture};
use super::tables::HORIZONTAL;
use super::vlc::{Coefficients, Tables, CODES, ESCAPE, STUFFING};
use super::warp::Warp;
use crate::bits::Bits;
use crate::tables::{ALTERNATE, ZIGZAG};
use std::sync::LazyLock;

pub(super) type Vector = [i16; 2];

/// Not a block of it is coded: a copy of the reference.
pub(super) const SKIPPED: u16 = 1;
pub(super) const INTRA: u16 = 2;
/// Predicted from the reference before, from the one behind.
pub(super) const DIRECTION: [u16; 2] = [4, 8];
/// Four vectors, one for each luma block.
pub(super) const FOUR: u16 = 16;
/// Each field has its own vector (`mv[_][0]` is that of the top field).
pub(super) const FIELD: u16 = 32;
/// Global motion.
pub(super) const GLOBAL: u16 = 64;
/// The luma blocks have the lines of one field each.
pub(super) const FIELD_BLOCKS: u16 = 128;
/// It was in the stream.
pub(super) const THERE: u16 = 256;

#[derive(Clone, Copy, Default)]
pub(super) struct Macroblock {
    pub flags: u16,
    pub quant: u8,
    /// The blocks that have coefficients, the first one lowest.
    pub blocks: u8,
    /// Which field of the reference is taken: a bit for the top and one for the bottom field,
    /// forward and then backward.
    pub select: u8,
    /// Where its coefficients begin.
    pub at: u32,
    /// In P pictures with [`FIELD`], `mv[0]` are the means and `mv[1]` begins with the fields'.
    pub mv: [[Vector; 4]; 2],
}

/// A picture that was read.
#[derive(Default)]
pub(super) struct Parsed {
    pub blocks: Vec<Macroblock>,
    /// The place (`column * 8 + row`) in the low six bits, 64 for the last one of a block, and
    /// from bit 16 on the coefficient.
    pub coefficients: Vec<u32>,
    /// Some of it is missing.
    pub damaged: bool,
}

/// What an intra macroblock leaves for the ones to its right and below.
#[derive(Clone, Copy, Default)]
struct Edge {
    dc: [i16; 6],
    /// The levels of the first column and then those of the first row.
    ac: [[i16; 16]; 6],
}

/// Scans to places stored by columns.
static SCANS: LazyLock<[[u8; 64]; 3]> =
    LazyLock::new(|| [ZIGZAG, HORIZONTAL, ALTERNATE].map(|s| s.map(|p| p >> 3 | (p & 7) << 3)));

const LAST: u32 = 64;

#[derive(Default)]
pub(super) struct Room {
    edges: Vec<Edge>,
}

pub(super) struct Parser<'a> {
    layer: &'a Layer,
    pic: Picture,
    codes: &'static Tables,
    scans: &'static [[u8; 64]; 3],
    /// The weights by places.
    weights: [[i32; 64]; 2],
    /// The macroblocks of the reference behind (B pictures).
    behind: Option<&'a [Macroblock]>,
    warp: Option<Warp>,
    across: usize,
    down: usize,
    /// The first macroblock of the video packet.
    start: usize,
    quant: u32,
    /// The last vectors in this row (B pictures): forward and backward, of both fields.
    last: [[Vector; 2]; 2],
    out: &'a mut Parsed,
    edges: &'a mut [Edge],
}

struct Damaged;
type Halt<T> = Result<T, Damaged>;

/// The middle one.
#[inline(always)]
fn median(a: i16, b: i16, c: i16) -> i16 {
    a.max(b).min(a.min(b).max(c))
}

/// Half of the sum of two vectors of fields; halves between are kept as such.
#[inline(always)]
fn halved(v: i32) -> i32 {
    v >> 1 | v & 1
}

#[inline(always)]
fn clipped(v: i32) -> i32 {
    v.clamp(-2048, 2047)
}

#[inline(always)]
fn push(to: &mut Vec<u32>, place: usize, v: i32, last: bool) {
    to.push(place as u32 | if last { LAST } else { 0 } | (v as u32) << 16);
}

impl<'a> Parser<'a> {
    pub fn new(
        layer: &'a Layer,
        pic: &Picture,
        behind: Option<&'a [Macroblock]>,
        out: &'a mut Parsed,
        room: &'a mut Room,
    ) -> Parser<'a> {
        let (across, down) = (layer.across(), layer.down());
        out.blocks.clear();
        out.blocks.resize(across * down, Macroblock::default());
        out.coefficients.clear();
        out.damaged = false;
        room.edges.resize(across * down, Edge::default());
        let weights = layer.weights.unwrap_or([[0; 64]; 2]);
        Parser {
            layer,
            codes: &CODES,
            scans: &SCANS,
            weights: weights.map(|w| std::array::from_fn(|i| i32::from(w[i >> 3 | (i & 7) << 3]))),
            behind: behind.filter(|b| b.len() == across * down),
            warp: Warp::new(layer, pic),
            across,
            down,
            start: 0,
            quant: pic.quant,
            last: Default::default(),
            pic: pic.clone(),
            out,
            edges: &mut room.edges,
        }
    }

    pub fn run(self, b: Bits) {
        #[cfg(target_arch = "x86_64")]
        if crate::wide() {
            #[allow(unsafe_code)]
            // SAFETY: the processor has what `run_wide` is compiled for.
            return unsafe { self.run_wide(b) };
        }
        self.run_on(b)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    fn run_wide(self, b: Bits) {
        self.run_on(b)
    }

    #[inline(always)]
    fn run_on(mut self, mut b: Bits) {
        let all = self.across * self.down;
        let mut at = 0;
        loop {
            let (reached, good) = if self.layer.weights.is_some() {
                self.packet::<true>(&mut b, at)
            } else {
                self.packet::<false>(&mut b, at)
            };
            if !good {
                self.out.damaged = true;
            }
            if reached >= all {
                break;
            }
            // go on at the next marker
            match self.next_packet(&mut b, reached) {
                Some(next) => {
                    // (what the picture behind has skipped is not in the stream, not even as such)
                    if let (Kind::B, Some(behind)) = (self.pic.kind, self.behind) {
                        for i in reached..next {
                            if behind[i].flags & (SKIPPED | GLOBAL) == SKIPPED {
                                self.out.blocks[i].flags = DIRECTION[0] | SKIPPED | THERE;
                            }
                        }
                    }
                    at = next;
                }
                None => break,
            }
        }
        if self.out.blocks.iter().any(|m| m.flags & THERE == 0) {
            self.out.damaged = true;
        }
    }

    /// The zeros in front of the 1 that begins a video packet.
    fn zeros(&self) -> u32 {
        match self.pic.kind {
            Kind::I => 16,
            Kind::P | Kind::S => 15 + self.pic.range[0],
            Kind::B => (15 + self.pic.range[0].max(self.pic.range[1])).max(17),
        }
    }

    /// Whether a video packet begins behind the stuffing.
    #[inline(always)]
    fn at_marker(&self, b: &Bits) -> bool {
        let n = 8 - (b.position() & 7) as u32;
        if b.peek(n) != (1 << (n - 1)) - 1 {
            return false;
        }
        let mut b = *b;
        b.skip(n);
        b.peek(self.zeros() + 1) == 1
    }

    /// Look for the next video packet and read its header; which macroblock it begins with.
    fn next_packet(&mut self, b: &mut Bits, reached: usize) -> Option<usize> {
        if !self.layer.resync {
            return None;
        }
        let n = 8 - (b.position() & 7) as u32;
        b.skip(n);
        let (all, zeros) = (self.across * self.down, self.zeros());
        while !b.overrun() {
            if b.peek(zeros + 1) != 1 {
                b.skip(8);
                continue;
            }
            let mut c = *b;
            c.skip(zeros + 1);
            let next = c.get(usize::BITS - (all - 1).leading_zeros()) as usize;
            let quant = c.get(5);
            if next < reached.max(1) || next >= all || quant == 0 {
                b.skip(8);
                continue;
            }
            if c.flag() {
                self.repeated(&mut c);
            }
            *b = c;
            self.quant = quant;
            return Some(next);
        }
        None
    }

    /// The header of the picture once more; nothing in it can be new.
    fn repeated(&mut self, b: &mut Bits) {
        while b.flag() && !b.overrun() {}
        b.skip(1);
        b.skip(self.layer.tick_bits);
        b.skip(1);
        let kind = b.get(2);
        b.skip(3);
        if let (3, Some((points, _))) = (kind, self.layer.sprite) {
            let _ = super::header::trail(b, points);
        }
        if kind != 0 {
            b.skip(3);
        }
        if kind == 2 {
            b.skip(3);
        }
    }

    /// Read a video packet from the macroblock `at` on; the first one that is not in it, and
    /// whether it was read to its end.
    #[inline(always)]
    fn packet<const WEIGHTS: bool>(&mut self, b: &mut Bits, at: usize) -> (usize, bool) {
        self.start = at;
        self.last = Default::default();
        for at in at..self.across * self.down {
            if at % self.across == 0 {
                self.last = Default::default();
            }
            if self.layer.resync && at > self.start && self.at_marker(b) {
                return (at, true);
            }
            self.out.blocks[at].at = self.out.coefficients.len() as u32;
            let done = match self.pic.kind {
                Kind::B => self.block_b::<WEIGHTS>(b, at),
                _ => self.block_p::<WEIGHTS>(b, at),
            };
            if done.is_err() || b.overrun() {
                self.out.coefficients.truncate(self.out.blocks[at].at as usize);
                self.out.blocks[at] = Macroblock::default();
                return (at, false);
            }
            self.out.blocks[at].flags |= THERE;
        }
        (self.across * self.down, true)
    }

    #[inline(always)]
    fn change_quant(&mut self, b: &mut Bits) {
        self.quant = (self.quant as i32 + [-1, -2, 1, 2][b.get(2) as usize]).clamp(1, 31) as u32;
    }

    /// Macroblocks of I, P and S pictures.
    #[inline(always)]
    fn block_p<const WEIGHTS: bool>(&mut self, b: &mut Bits, at: usize) -> Halt<()> {
        let (kind, chroma) = loop {
            let code = if self.pic.kind == Kind::I {
                self.codes.kind_i.read(b).map(|c| if c == STUFFING { c } else { c + 12 })
            } else {
                if b.flag() {
                    self.skipped(at);
                    return Ok(());
                }
                self.codes.kind_p.read(b)
            };
            match code {
                Some(STUFFING) if !b.overrun() => {}
                Some(c) if c != STUFFING => break (c >> 2, c & 3),
                _ => return Err(Damaged),
            }
        };
        if kind >= 3 {
            let predicted = b.flag();
            let luma = self.codes.luma.read(b).ok_or(Damaged)?;
            // (it is the quantiser before the change that counts for this)
            let separate = self.quant < self.pic.dc_limit;
            if kind == 4 {
                self.change_quant(b);
            }
            let fields = self.layer.interlaced && b.flag();
            return self.intra::<WEIGHTS>(b, at, luma << 2 | chroma, predicted, fields, separate);
        }
        let global = self.pic.kind == Kind::S && kind < 2 && b.flag();
        let pattern = (15 - self.codes.luma.read(b).ok_or(Damaged)?) << 2 | chroma;
        if kind == 1 {
            self.change_quant(b);
        }
        let mut m = Macroblock { flags: DIRECTION[0], at: self.out.blocks[at].at, ..Default::default() };
        if self.layer.interlaced {
            if pattern != 0 && b.flag() {
                m.flags |= FIELD_BLOCKS;
            }
            if kind < 2 && !global && b.flag() {
                m.flags |= FIELD;
                m.select = b.flag() as u8 | (b.flag() as u8) << 1;
            }
        }
        if global {
            m.flags |= GLOBAL;
            m.mv[0] = [self.global(at); 4];
        } else if kind == 2 {
            m.flags |= FOUR;
            for i in 0..4 {
                m.mv[0][i] = self.vector(b, self.expected(at, &m, i), 0)?;
            }
        } else {
            let [x, y] = self.expected(at, &m, 0);
            if m.flags & FIELD != 0 {
                for i in 0..2 {
                    m.mv[1][i] = self.vector(b, [x, y / 2], 0)?;
                }
                let sum = |i: usize| i32::from(m.mv[1][0][i]) + i32::from(m.mv[1][1][i]);
                m.mv[0] = [[halved(sum(0)) as i16, sum(1) as i16]; 4];
            } else {
                m.mv[0] = [self.vector(b, [x, y], 0)?; 4];
            }
        }
        self.others::<WEIGHTS>(b, &mut m, pattern)?;
        self.out.blocks[at] = m;
        Ok(())
    }

    #[inline(always)]
    fn skipped(&mut self, at: usize) {
        let m = &mut self.out.blocks[at];
        (m.flags, m.quant) = (DIRECTION[0] | SKIPPED, self.quant as u8);
        if self.warp.is_some() {
            let v = self.global(at);
            let m = &mut self.out.blocks[at];
            m.flags |= GLOBAL;
            m.mv[0] = [v; 4];
        }
    }

    /// The vector that stands for global motion.
    #[inline(always)]
    fn global(&self, at: usize) -> Vector {
        // (kept in the range that the vectors of the picture have)
        let most = 16i16 << self.pic.range[0];
        self.warp
            .as_ref()
            .map_or([0; 2], |w| w.mean(at % self.across, at / self.across))
            .map(|v| v.clamp(-most, most - 1))
    }

    /// What the vector of a luma block is expected to be (the whole macroblock: `i` is 0).
    #[inline(always)]
    fn expected(&self, at: usize, m: &Macroblock, i: usize) -> Vector {
        let x = at % self.across;
        let of = |back: usize, there: bool, i: usize| {
            (there && at >= self.start + back).then(|| self.out.blocks[at - back].mv[0][i])
        };
        let left = |i| of(1, x > 0, i);
        let above = |i| of(self.across, true, i);
        let beside = |i| of(self.across - 1, x + 1 < self.across, i);
        let own = |i: usize| Some(m.mv[0][i]);
        let (a, b, c) = match i {
            0 => (left(1), above(2), beside(2)),
            1 => (own(0), above(3), beside(2)),
            2 => (left(3), own(0), own(1)),
            _ => (own(2), own(0), own(1)),
        };
        match (a, b, c) {
            (Some(a), Some(b), Some(c)) => [median(a[0], b[0], c[0]), median(a[1], b[1], c[1])],
            (Some(v), None, None) | (None, Some(v), None) | (None, None, Some(v)) => v,
            _ => {
                let [a, b, c] = [a, b, c].map(|v| v.unwrap_or_default());
                [median(a[0], b[0], c[0]), median(a[1], b[1], c[1])]
            }
        }
    }

    /// Read a vector.
    #[inline(always)]
    fn vector(&self, b: &mut Bits, expected: Vector, direction: usize) -> Halt<Vector> {
        let shift = self.pic.range[direction] - 1;
        let mut v = [0; 2];
        for (v, e) in v.iter_mut().zip(expected) {
            let code = self.codes.vector.read(b).ok_or(Damaged)? as i32 - 32;
            if code == 0 {
                // (even if it is not in the range: twice the vector of a field)
                *v = e;
                continue;
            }
            let mut d = code;
            if shift > 0 {
                d = ((code.abs() - 1) << shift) + b.get(shift) as i32 + 1;
                if code < 0 {
                    d = -d;
                }
            }
            // (within the range, around the corner)
            let bits = 32 - 6 - shift;
            *v = ((i32::from(e) + d) << bits >> bits) as i16;
        }
        Ok(v)
    }

    /// The coded blocks of a macroblock that is not intra.
    #[inline(always)]
    fn others<const WEIGHTS: bool>(&mut self, b: &mut Bits, m: &mut Macroblock, pattern: u32) -> Halt<()> {
        m.quant = self.quant as u8;
        for i in 0..6 {
            if pattern >> (5 - i) & 1 != 0 {
                m.blocks |= 1 << i;
                self.other::<WEIGHTS>(b)?;
            }
        }
        Ok(())
    }

    /// The next coefficient: how far to go on in the scan, the level, and whether it is the last.
    #[inline(always)]
    fn coefficient(b: &mut Bits, t: &Coefficients) -> Halt<(usize, i32, bool)> {
        b.fill();
        let code = t.codes[b.peek(12) as usize];
        if code != 0 {
            let len = code >> 24;
            let negative = b.peek(len) & 1 != 0;
            b.drop(len);
            let level = (code >> 8 & 0xff) as i32;
            return Ok(((code & 0xff) as usize, if negative { -level } else { level }, code >> 16 & 1 != 0));
        }
        Self::escaped(b, t)
    }

    #[inline(never)]
    fn escaped(b: &mut Bits, t: &Coefficients) -> Halt<(usize, i32, bool)> {
        if b.peek(ESCAPE.1) != ESCAPE.0 {
            return Err(Damaged);
        }
        b.drop(ESCAPE.1);
        let kind = b.peek(2);
        if kind == 3 {
            let v = b.peek(23);
            b.skip(23);
            let level = ((v >> 1 & 0xfff) as i32) << 20 >> 20;
            if v & 1 == 0 || v >> 13 & 1 == 0 || level == 0 {
                return Err(Damaged);
            }
            return Ok(((v >> 14 & 63) as usize + 1, level, v >> 20 & 1 != 0));
        }
        b.drop(if kind == 2 { 2 } else { 1 });
        let code = t.codes[b.peek(12) as usize];
        if code == 0 {
            return Err(Damaged);
        }
        let len = code >> 24;
        let negative = b.peek(len) & 1 != 0;
        b.skip(len);
        let (mut go, mut level, last) = ((code & 0xff) as usize, (code >> 8 & 0xff) as i32, code >> 16 & 1 != 0);
        if kind == 2 {
            go += usize::from(t.most_run[usize::from(last)][level as usize & 63]) + 1;
        } else {
            level += i32::from(t.most_level[usize::from(last)][(go - 1) & 63]);
        }
        Ok((go, if negative { -level } else { level }, last))
    }

    /// A block that is not intra.
    #[inline(always)]
    fn other<const WEIGHTS: bool>(&mut self, b: &mut Bits) -> Halt<()> {
        let scan = &self.scans[if self.pic.vertical { 2 } else { 0 }];
        let t = &self.codes.coefficients[1];
        let (twice, odd) = (self.quant as i32 * 2, (self.quant as i32 - 1) | 1);
        let mut at = usize::MAX;
        let mut sum = 0;
        loop {
            let (go, level, last) = Self::coefficient(b, t)?;
            at = at.wrapping_add(go);
            let place = usize::from(*scan.get(at).ok_or(Damaged)?);
            let v = if WEIGHTS {
                let v = (2 * level.abs() + 1) * self.weights[1][place] * self.quant as i32 >> 4;
                clipped(if level < 0 { -v } else { v })
            } else {
                clipped(level * twice + if level < 0 { -odd } else { odd })
            };
            sum ^= v;
            self.push(place, v, last && !WEIGHTS);
            if last {
                break;
            }
        }
        if WEIGHTS {
            self.matched(sum);
        }
        Ok(())
    }

    #[inline(always)]
    fn push(&mut self, place: usize, v: i32, last: bool) {
        push(&mut self.out.coefficients, place, v, last);
    }

    /// The sum of the coefficients has to be odd, which the last one takes care of.
    #[inline(always)]
    fn matched(&mut self, sum: i32) {
        let Some(end) = self.out.coefficients.last_mut() else { return };
        if sum & 1 == 0 {
            if *end & 63 == 63 {
                *end ^= 1 << 16;
            } else {
                *end &= !LAST;
                self.push(63, 1, true);
                return;
            }
        }
        *end |= LAST;
    }

    /// An intra macroblock; `pattern` has a bit for every block with more than a DC coefficient.
    #[inline(always)]
    fn intra<const WEIGHTS: bool>(
        &mut self,
        b: &mut Bits,
        at: usize,
        pattern: u32,
        predicted: bool,
        fields: bool,
        separate: bool,
    ) -> Halt<()> {
        let m = &mut self.out.blocks[at];
        m.flags = INTRA | if fields { FIELD_BLOCKS } else { 0 };
        (m.quant, m.blocks) = (self.quant as u8, 63);
        let q = self.quant as i32;
        let scales = [
            match q {
                0..=4 => 8,
                5..=8 => 2 * q,
                9..=24 => q + 8,
                _ => 2 * q - 16,
            },
            match q {
                0..=4 => 8,
                5..=24 => (q + 13) / 2,
                _ => q - 6,
            },
        ];
        self.edges[at] = Edge::default();
        for i in 0..6 {
            self.intra_block::<WEIGHTS>(
                b,
                at,
                i,
                pattern >> (5 - i) & 1 != 0,
                predicted,
                scales[usize::from(i > 3)],
                separate,
            )?;
        }
        Ok(())
    }

    /// The block `i` of the macroblock `back` before this one, if it is intra and in the packet.
    #[inline(always)]
    fn neighbour(&self, at: usize, back: usize, there: bool) -> Option<usize> {
        (there && at >= self.start + back && self.out.blocks[at - back].flags & INTRA != 0).then(|| at - back)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn intra_block<const WEIGHTS: bool>(
        &mut self,
        b: &mut Bits,
        at: usize,
        i: usize,
        coded: bool,
        predicted: bool,
        scale: i32,
        separate: bool,
    ) -> Halt<()> {
        let inner = at % self.across > 0;
        // the macroblock and the block to the left, above that one, and above this one
        let around = {
            let left = || self.neighbour(at, 1, inner);
            let corner = || self.neighbour(at, self.across + 1, inner);
            let above = || self.neighbour(at, self.across, true);
            match i {
                0 => [(left(), 1), (corner(), 3), (above(), 2)],
                1 => [(Some(at), 0), (above(), 2), (above(), 3)],
                2 => [(left(), 3), (left(), 1), (Some(at), 0)],
                3 => [(Some(at), 2), (Some(at), 0), (Some(at), 1)],
                _ => [(left(), i), (corner(), i), (above(), i)],
            }
        };
        let [a, c, d] = around.map(|(m, i)| m.map_or(1024, |m| i32::from(self.edges[m].dc[i])));
        let vertical = (a - c).abs() < (c - d).abs();
        let (from, expected) = if vertical { (around[2], d) } else { (around[0], a) };
        let mut dc = (expected + scale / 2) / scale;
        let mut place = 0usize;
        if separate {
            let len = self.codes.dc[usize::from(i > 3)].read(b).ok_or(Damaged)?;
            if len > 0 {
                dc += signed(b, len);
                if len > 8 && !b.flag() {
                    return Err(Damaged);
                }
            }
            place = 1;
        }
        let q = self.quant as i32;
        let (twice, odd) = (q * 2, (q - 1) | 1);
        let weights = &self.weights[0];
        let coefficient = |level: i32, place: usize| {
            if WEIGHTS {
                let v = 2 * level.abs() * weights[place] * q >> 4;
                clipped(if level < 0 { -v } else { v })
            } else if level == 0 {
                0
            } else {
                clipped(level * twice + if level < 0 { -odd } else { odd })
            }
        };
        // the DC coefficient comes first, but it may be known last
        let first = self.out.coefficients.len();
        push(&mut self.out.coefficients, 0, 0, false);
        let mut edge = [0i16; 16];
        if coded {
            let scan = match (self.pic.vertical, predicted, vertical) {
                (true, ..) | (_, true, false) => 2,
                (_, true, true) => 1,
                _ => 0,
            };
            let (scan, t) = (&self.scans[scan], &self.codes.coefficients[0]);
            let mut at = place.wrapping_sub(1);
            loop {
                let (go, level, last) = Self::coefficient(b, t)?;
                at = at.wrapping_add(go);
                let place = usize::from(*scan.get(at).ok_or(Damaged)?);
                if place == 0 {
                    dc += level;
                } else if place < 8 {
                    edge[place] = level as i16;
                } else if place & 7 == 0 {
                    edge[8 + (place >> 3)] = level as i16;
                } else {
                    let v = coefficient(level, place);
                    push(&mut self.out.coefficients, place, v, false);
                }
                if last {
                    break;
                }
            }
        }
        if predicted {
            if let (Some(m), i) = from {
                let (theirs, half) = (i32::from(self.out.blocks[m].quant), q / 2);
                let part = if vertical { 8..16 } else { 0..8 };
                for (e, p) in edge[part.clone()].iter_mut().zip(self.edges[m].ac[i][part].iter()).skip(1) {
                    let v = i32::from(*p) * theirs;
                    let v = if theirs == q { i32::from(*p) } else { (v + if v < 0 { -half } else { half }) / q };
                    *e = clipped(i32::from(*e) + v) as i16;
                }
            }
        }
        if coded || predicted {
            for (k, &level) in edge.iter().enumerate().filter(|e| *e.1 != 0) {
                let place = if k < 8 { k } else { (k - 8) << 3 };
                let v = coefficient(level.into(), place);
                push(&mut self.out.coefficients, place, v, false);
            }
        }
        let dc = (dc * scale).clamp(0, 2047);
        self.out.coefficients[first] |= (dc as u32) << 16;
        self.edges[at].dc[i] = dc as i16;
        self.edges[at].ac[i] = edge;
        // (ISO has the sum made odd here, too; ffmpeg does not do so)
        if let Some(end) = self.out.coefficients.last_mut() {
            *end |= LAST;
        }
        Ok(())
    }

    /// Macroblocks of B pictures.
    #[inline(always)]
    fn block_b<const WEIGHTS: bool>(&mut self, b: &mut Bits, at: usize) -> Halt<()> {
        let theirs = self.behind.map_or(Macroblock::default(), |m| m[at]);
        let mut m = Macroblock { at: self.out.blocks[at].at, quant: self.quant as u8, ..Default::default() };
        if theirs.flags & (SKIPPED | GLOBAL) == SKIPPED {
            m.flags = DIRECTION[0] | SKIPPED;
            self.out.blocks[at] = m;
            return Ok(());
        }
        // direct, both, backward, forward
        let (mut mode, mut pattern) = (0, 0);
        let empty = b.flag();
        if !empty {
            let bare = b.flag();
            while !b.flag() {
                mode += 1;
                if mode > 3 {
                    return Err(Damaged);
                }
            }
            if !bare {
                pattern = b.get(6);
            }
            if mode > 0 && pattern != 0 && b.flag() {
                let less = !b.flag();
                self.quant = (self.quant as i32 + if less { -2 } else { 2 }).clamp(1, 31) as u32;
            }
            if self.layer.interlaced {
                if pattern != 0 && b.flag() {
                    m.flags |= FIELD_BLOCKS;
                }
                if mode > 0 && b.flag() {
                    m.flags |= FIELD;
                    if mode != 2 {
                        m.select = b.flag() as u8 | (b.flag() as u8) << 1;
                    }
                    if mode != 3 {
                        m.select |= (b.flag() as u8) << 2 | (b.flag() as u8) << 3;
                    }
                }
            }
        }
        if mode == 0 {
            // (with a range of its own: the smallest one)
            let range = std::mem::replace(&mut self.pic.range[0], 1);
            let d = if empty { Ok([0; 2]) } else { self.vector(b, [0; 2], 0) };
            self.pic.range[0] = range;
            self.direct(&mut m, &theirs, d?);
        } else {
            for s in 0..2 {
                if mode == 1 || mode == 3 - s {
                    m.flags |= DIRECTION[s];
                    if m.flags & FIELD != 0 {
                        for f in 0..2 {
                            let [x, y] = self.last[s][f];
                            m.mv[s][f] = self.vector(b, [x, y / 2], s)?;
                            self.last[s][f] = [m.mv[s][f][0], m.mv[s][f][1] * 2];
                        }
                    } else {
                        m.mv[s] = [self.vector(b, self.last[s][0], s)?; 4];
                        self.last[s] = [m.mv[s][0]; 2];
                    }
                }
            }
        }
        self.others::<WEIGHTS>(b, &mut m, pattern)?;
        self.out.blocks[at] = m;
        Ok(())
    }

    /// Vectors from those of the same macroblock in the reference behind.
    #[inline(always)]
    fn direct(&self, m: &mut Macroblock, theirs: &Macroblock, d: Vector) {
        let [before, whole] = self.pic.distance;
        m.flags |= DIRECTION[0] | DIRECTION[1];
        let split = |v: i16, d: i16, before: i32, whole: i32| {
            let v = i32::from(v);
            let whole = if whole == 0 { 1 } else { whole };
            let forward = v.wrapping_mul(before) / whole + i32::from(d);
            let backward = if d != 0 { forward - v } else { v.wrapping_mul(before - whole) / whole };
            [forward as i16, backward as i16]
        };
        if theirs.flags & FIELD != 0 {
            m.flags |= FIELD;
            m.select = theirs.select & 3 | 0b1000;
            for f in 0..2 {
                // the fields are half a picture apart
                let first = self.pic.top_first;
                let their = usize::from(theirs.select >> f & 1);
                let shift = if f == their {
                    0
                } else if (f == 1) == first {
                    1
                } else {
                    -1
                };
                let (before, whole) = (self.pic.fields[0] + shift, self.pic.fields[1] + shift);
                for i in 0..2 {
                    let v = split(theirs.mv[1][f][i], d[i], before, whole);
                    (m.mv[0][f][i], m.mv[1][f][i]) = (v[0], v[1]);
                }
            }
            return;
        }
        // (always blocks of 8x8, which only shows between quarters)
        m.flags |= if self.layer.quarter { FOUR } else { theirs.flags & FOUR };
        for k in 0..4 {
            for i in 0..2 {
                let v = split(theirs.mv[0][k][i], d[i], before, whole);
                (m.mv[0][k][i], m.mv[1][k][i]) = (v[0], v[1]);
            }
        }
    }
}
