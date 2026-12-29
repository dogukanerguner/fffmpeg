//! Slices: the macroblock layer and the reconstruction (6.2.4 to 6.2.6, clause 7).
use crate::bits::Bits;
use crate::dct;
use crate::header::{Picture, Scan, Sequence, FRAME};
use crate::mc::{self, predict, Source};
use crate::tables::{BACKWARD, COARSE_SCALE, FORWARD, INTRA, PATTERN, QUANT};
use crate::vlc::{Pair, Tables, NOWHERE, RUN_END, RUN_ESCAPE, TABLES};

/// A reconstructed frame. The planes have whole macroblocks.
#[derive(Clone, Default)]
pub(crate) struct Planes {
    pub data: [Vec<u8>; 3],
    pub stride: [usize; 3],
    pub lines: [usize; 3],
}

impl Planes {
    /// `across * down` macroblocks; chroma as in [`Sequence::chroma`].
    pub fn new(across: usize, down: usize, chroma: u8) -> Planes {
        let (sx, sy) = shifts(chroma);
        let stride = [across * 16, across * 16 >> sx, across * 16 >> sx];
        let lines = [down * 16, down * 16 >> sy, down * 16 >> sy];
        let data = std::array::from_fn(|p| {
            let mut v = fffmpeg_core::planepool::take(stride[p] * lines[p]);
            v.resize(stride[p] * lines[p], 128);
            v
        });
        Planes { data, stride, lines }
    }

    /// Whether they are what [`Planes::new`] makes of this.
    pub fn fits(&self, across: usize, down: usize, chroma: u8) -> bool {
        let (sx, sy) = shifts(chroma);
        self.stride == [across * 16, across * 16 >> sx, across * 16 >> sx]
            && self.lines == [down * 16, down * 16 >> sy, down * 16 >> sy]
    }

    pub fn source(&self, p: usize) -> Source<'_> {
        Source { data: &self.data[p], stride: self.stride[p], width: self.stride[p], height: self.lines[p] }
    }
}

/// Log2 of the horizontal and the vertical subsampling of the chroma.
pub(crate) fn shifts(chroma: u8) -> (usize, usize) {
    (usize::from(chroma < 3), usize::from(chroma < 2))
}

/// What the slices of a picture have in common.
pub(crate) struct Job<'a> {
    pub seq: &'a Sequence,
    pub pic: &'a Picture,
    pub scan: &'a Scan,
    /// Forward and backward reference.
    pub refs: [Option<&'a Planes>; 2],
    /// The second field of a P frame: the frame it is in, with the first field.
    pub partner: Option<&'a Planes>,
    pub across: usize,
    /// Macroblocks down (of a field in a field picture).
    pub down: usize,
}

/// Some rows of macroblocks of the picture in work.
pub(crate) struct Band<'a> {
    pub planes: [&'a mut [u8]; 3],
    pub stride: [usize; 3],
    pub first: usize,
    pub rows: usize,
    /// The macroblocks that were decoded.
    pub done: &'a mut [bool],
}

pub(crate) enum Stop {
    Damaged,
    /// An MPEG-1 slice goes on in rows that are not in the band.
    Outside,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) enum Mode {
    /// One vector for the whole macroblock (of the frame or of the field).
    #[default]
    Whole,
    /// Two field vectors: one for each field of a frame picture, or the 16x8 halves.
    Two,
    DualPrime,
}

/// By the place in the scan: the weight times the scale, and the place in the block. Behind the
/// 64 there are places that do not count, with a weight of 0, as far as [`crate::vlc::Pair`]
/// can tell one.
struct Steps {
    weight: [i32; 320],
    place: [u8; 320],
    /// No level of a pair is so large that it has to be limited.
    tame: bool,
}

/// A block, and behind it room for what does not count.
type Room = [i16; 256];

struct State {
    tables: &'static Tables,
    /// For each matrix.
    steps: [Steps; 4],
    /// Where the blocks lie in a macroblock: the distance from its first sample and that of the
    /// lines; the second list is for the field DCT.
    places: [[(usize, usize); 12]; 2],
    /// `[first or second][forward or backward][x or y]`
    pmv: [[[i32; 2]; 2]; 2],
    dc: [i32; 3],
    scale: i32,
    /// The directions of the last macroblock, for skipped ones in B pictures.
    dirs: u8,
}

/// The place of a prediction in the frame: lines of a field or a frame.
#[derive(Clone, Copy)]
struct Target {
    /// Column in macroblocks; the first line and their number.
    x: usize,
    y: usize,
    h: usize,
    /// Where in the picture in work: every line, or those of one parity.
    step: usize,
    parity: usize,
}

pub(crate) type Halt<T> = Result<T, Stop>;

impl Job<'_> {
    /// Decode a slice; `row` is the macroblock row its start code gives.
    pub fn slice(&self, band: &mut Band, row: usize, data: &[u8]) -> Halt<()> {
        #[cfg(target_arch = "x86_64")]
        if crate::wide() {
            #[allow(unsafe_code)]
            // SAFETY: the processor has what `slice_wide` is compiled for.
            return unsafe { self.slice_wide(band, row, data) };
        }
        self.slice_on::<false>(band, row, data)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    fn slice_wide(&self, band: &mut Band, row: usize, data: &[u8]) -> Halt<()> {
        self.slice_on::<true>(band, row, data)
    }

    #[inline(always)]
    fn slice_on<const WIDE: bool>(&self, band: &mut Band, row: usize, data: &[u8]) -> Halt<()> {
        let mut b = Bits::new(data);
        let b = &mut b;
        let mut st = State {
            tables: &TABLES,
            steps: [const { Steps { weight: [0; 320], place: [NOWHERE; 320], tame: false } }; 4],
            places: self.places(band.stride),
            pmv: Default::default(),
            dc: [0; 3],
            scale: 0,
            dirs: 0,
        };
        // (all zero between the blocks)
        let mut block: Room = [0; 256];
        self.reset_dc(&mut st);
        if self.seq.tall() {
            b.skip(3);
        }
        self.set_scale(&mut st, b.get(5));
        while b.flag() {
            // slice extension and extra information
            b.skip(8);
            if b.overrun() {
                return Err(Stop::Damaged);
            }
        }
        let bad = Stop::Damaged;
        let mut at = row * self.across + st.tables.increment(b, self.seq.mpeg2).ok_or(bad)? - 1;
        loop {
            let place = self.within(band, row, at)?;
            self.macroblock::<WIDE>(b, &mut st, band, place, &mut block)?;
            if b.overrun() {
                return Err(Stop::Damaged);
            }
            band.done[at - band.first * self.across] = true;
            if b.at_end() {
                return Ok(());
            }
            let n = st.tables.increment(b, self.seq.mpeg2).ok_or(Stop::Damaged)?;
            if n > 1 {
                if self.pic.kind == 1 {
                    return Err(Stop::Damaged);
                }
                self.reset_dc(&mut st);
                if self.pic.kind == 2 {
                    st.pmv = Default::default();
                    st.dirs = FORWARD;
                }
                for skipped in at + 1..at + n {
                    let place = self.within(band, row, skipped)?;
                    self.skipped::<WIDE>(&st, band, place)?;
                    band.done[skipped - band.first * self.across] = true;
                }
            }
            at += n;
        }
    }

    /// The column and the row of macroblock `at`, if it is in the band.
    #[inline(always)]
    fn within(&self, band: &Band, first: usize, at: usize) -> Halt<(usize, usize)> {
        // (in 32 bits, which some processors divide much faster)
        let (at, across) = (at as u32, self.across as u32);
        let row = (at / across) as usize;
        // (a slice of MPEG-2 does not leave its row, 6.1.2)
        if row >= self.down || row < band.first || self.seq.mpeg2 && row != first {
            Err(Stop::Damaged)
        } else if row >= band.first + band.rows {
            Err(Stop::Outside)
        } else {
            Ok(((at % across) as usize, row))
        }
    }

    fn places(&self, stride: [usize; 3]) -> [[(usize, usize); 12]; 2] {
        let step = if self.pic.structure == FRAME { 1 } else { 2 };
        [false, true].map(|fields| {
            std::array::from_fn(|i| {
                // the plane, the column, and whether the block is in the lower half
                let (p, x, lower) = match i {
                    0..=3 => (0, (i & 1) * 8, i >> 1),
                    _ => (1 + (i & 1), ((i - 4) >> 2) * 8, ((i - 4) >> 1) & 1),
                };
                // field DCT: the blocks above and below hold the lines of the fields
                let split = fields && (p == 0 || shifts(self.seq.chroma).1 == 0);
                let line = if split { lower } else { lower * 8 * step };
                (line * stride[p] + x, stride[p] * if split { 2 } else { step })
            })
        })
    }

    fn set_scale(&self, st: &mut State, code: u32) {
        let scale = self.scale(code);
        if scale == st.scale {
            return;
        }
        st.scale = scale;
        let tables = if self.seq.chroma > 1 { 4 } else { 2 };
        for (steps, weights) in st.steps.iter_mut().zip(&self.scan.weight).take(tables) {
            let mut most = 0;
            for (n, (w, p)) in weights.iter().zip(&self.scan.place).enumerate() {
                (steps.weight[n], steps.place[n]) = (i32::from(*w) * scale, *p & 63);
                most = most.max(steps.weight[n]);
            }
            steps.tame = (most * (2 * Pair::MOST + 1)) >> 5 < 2048;
        }
    }

    fn reset_dc(&self, st: &mut State) {
        st.dc = [128 << self.pic.dc_precision; 3];
    }

    fn scale(&self, code: u32) -> i32 {
        if self.pic.coarse {
            i32::from(COARSE_SCALE[code as usize & 31])
        } else {
            code as i32 * 2
        }
    }

    #[inline(always)]
    fn macroblock<const WIDE: bool>(
        &self,
        b: &mut Bits,
        st: &mut State,
        band: &mut Band,
        (x, row): (usize, usize),
        block: &mut Room,
    ) -> Halt<()> {
        let frame = self.pic.structure == FRAME;
        let kind = st.tables.kind(b, self.pic.kind).ok_or(Stop::Damaged)?;
        let has = |flag: u8| kind & flag != 0;
        let moves = has(FORWARD | BACKWARD);
        let mut mode = Mode::Whole;
        if moves && !(frame && self.pic.plain) {
            mode = match (b.get(2), frame) {
                (1, true) | (2, false) => Mode::Two,
                (2, true) | (1, false) => Mode::Whole,
                (3, _) if self.pic.kind == 2 => Mode::DualPrime,
                _ => return Err(Stop::Damaged),
            };
        }
        let fields = frame && !self.pic.plain && has(INTRA | PATTERN) && b.flag();
        if has(QUANT) {
            self.set_scale(st, b.get(5));
        }
        let mut select = [[self.parity(); 2]; 2];
        let mut mv = [[[0i32; 2]; 2]; 2];
        let mut dmv = [0i32; 2];
        if has(INTRA) {
            if self.pic.concealment {
                if !frame {
                    b.skip(1);
                }
                self.vector(b, st, 0, 0, false, &mut dmv, false)?;
                st.pmv[1][0] = st.pmv[0][0];
                b.skip(1);
            } else {
                st.pmv = Default::default();
            }
        } else {
            self.reset_dc(st);
            if moves {
                for (s, flag) in [(0, FORWARD), (1, BACKWARD)] {
                    if !has(flag) {
                        continue;
                    }
                    let halves = frame && mode != Mode::Whole;
                    for r in 0..1 + usize::from(mode == Mode::Two) {
                        if mode == Mode::Two || (!frame && mode == Mode::Whole) {
                            select[r][s] = usize::from(b.flag());
                        }
                        mv[r][s] = self.vector(b, st, r, s, halves, &mut dmv, mode == Mode::DualPrime)?;
                    }
                    if mode != Mode::Two {
                        st.pmv[1][s] = st.pmv[0][s];
                    }
                }
            } else {
                st.pmv = Default::default();
            }
            st.dirs = if moves { kind & (FORWARD | BACKWARD) } else { FORWARD };
            self.predict::<WIDE>(band, (x, row), st.dirs, mode, &mv, &select, dmv)?;
        }
        let blocks = [6, 8, 12][usize::from(self.seq.chroma) - 1];
        let pattern = if has(INTRA) {
            0xfff
        } else if has(PATTERN) {
            let low = st.tables.pattern(b).ok_or(Stop::Damaged)? << 6;
            match blocks {
                8 => low | b.get(2) << 4,
                12 => low | b.get(6),
                _ => low,
            }
        } else {
            0
        };
        if pattern == 0 {
            return Ok(());
        }
        let (sx, sy) = shifts(self.seq.chroma);
        let (step, parity) = if frame { (1, 0) } else { (2, self.parity()) };
        // the first sample of the macroblock in luma and in chroma
        let first = |sx: usize, sy: usize, pitch: usize| {
            (((row - band.first) * 16 >> sy) * step + parity) * pitch + (x * 16 >> sx)
        };
        let first = [first(0, 0, band.stride[0]), first(sx, sy, band.stride[1])];
        let places = &st.places[usize::from(fields)];
        let places: [(usize, usize); 12] = *places;
        for i in 0..blocks {
            if pattern & (0x800 >> i) == 0 {
                continue;
            }
            let coefs =
                if has(INTRA) { self.intra::<WIDE>(b, st, i, block)? } else { self.other::<WIDE>(b, st, i, block)? };
            let Some(block) = block.first_chunk_mut::<64>() else { continue };
            let (p, first) = if i < 4 { (0, first[0]) } else { (1 + (i & 1), first[1]) };
            let (place, pitch) = places[i];
            let out = &mut band.planes[p][first + place..];
            if has(INTRA) {
                dct::reconstruct_known::<WIDE, false>(block, coefs, out, pitch);
            } else {
                dct::reconstruct_known::<WIDE, true>(block, coefs, out, pitch);
            }
            *block = [0; 64];
        }
        Ok(())
    }

    /// The parity of the field in work (0 in a frame picture).
    fn parity(&self) -> usize {
        usize::from(self.pic.structure == crate::header::BOTTOM)
    }

    fn skipped<const WIDE: bool>(&self, st: &State, band: &mut Band, place: (usize, usize)) -> Halt<()> {
        let select = [[self.parity(); 2]; 2];
        self.predict::<WIDE>(band, place, st.dirs, Mode::Whole, &st.pmv, &select, [0; 2])
    }

    /// Decode vector `r`, `s` (7.6.3.1).
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn vector(
        &self,
        b: &mut Bits,
        st: &mut State,
        r: usize,
        s: usize,
        halves: bool,
        dmv: &mut [i32; 2],
        dual: bool,
    ) -> Halt<[i32; 2]> {
        let mut v = [0; 2];
        for t in 0..2 {
            let size = u32::from(self.pic.f_code[s][t]) - 1;
            let code = st.tables.motion(b).ok_or(Stop::Damaged)?;
            let mut delta = code;
            if size > 0 && code != 0 {
                delta = ((code.abs() - 1) << size) + b.get(size) as i32 + 1;
                if code < 0 {
                    delta = -delta;
                }
            }
            if dual {
                dmv[t] = match b.peek(2) {
                    0b10 => 1,
                    0b11 => -1,
                    _ => 0,
                };
                b.skip(if dmv[t] == 0 { 1 } else { 2 });
            }
            let halve = halves && t == 1;
            let before = if halve { st.pmv[r][s][t] >> 1 } else { st.pmv[r][s][t] };
            // into the range of the code, which is a power of two
            let unused = 32 - (5 + size);
            v[t] = (before + delta) << unused >> unused;
            st.pmv[r][s][t] = if halve { v[t] * 2 } else { v[t] };
        }
        Ok(v)
    }

    /// `WIDE` promises AVX2.
    #[allow(clippy::too_many_arguments)]
    pub fn predict<const WIDE: bool>(
        &self,
        band: &mut Band,
        (x, row): (usize, usize),
        dirs: u8,
        mode: Mode,
        mv: &[[[i32; 2]; 2]; 2],
        select: &[[usize; 2]; 2],
        dmv: [i32; 2],
    ) -> Halt<()> {
        let frame = self.pic.structure == FRAME;
        if frame && mode == Mode::Whole && self.seq.chroma == 1 && self.whole::<WIDE>(band, (x, row), dirs, mv) {
            return Ok(());
        }
        let mine = self.parity();
        let mut average = false;
        for (s, flag) in [(0, FORWARD), (1, BACKWARD)] {
            if dirs & flag == 0 {
                continue;
            }
            let full = i32::from(self.pic.full_pel[s]);
            let mv = [mv[0][s], mv[1][s]].map(|v| v.map(|v| v << full));
            match (frame, mode) {
                (true, Mode::Whole) => {
                    let t = Target { x, y: row * 16, h: 16, step: 1, parity: 0 };
                    self.block::<WIDE>(band, self.refs[s], None, mv[0], t, average)?;
                }
                (true, Mode::Two) => {
                    for parity in 0..2 {
                        let t = Target { x, y: row * 8, h: 8, step: 2, parity };
                        self.block::<WIDE>(band, self.refs[s], Some(select[parity][s]), mv[parity], t, average)?;
                    }
                }
                (true, Mode::DualPrime) => {
                    for parity in 0..2 {
                        let t = Target { x, y: row * 8, h: 8, step: 2, parity };
                        // the distance of the other field (table 7-11)
                        let far = if (parity == 0) == self.pic.top_first { 1 } else { 3 };
                        self.block::<WIDE>(band, self.refs[s], Some(parity), mv[0], t, false)?;
                        self.block::<WIDE>(
                            band,
                            self.refs[s],
                            Some(1 - parity),
                            dual(mv[0], far, parity, dmv),
                            t,
                            true,
                        )?;
                    }
                }
                (false, Mode::Whole) => {
                    let t = Target { x, y: row * 16, h: 16, step: 2, parity: mine };
                    self.block::<WIDE>(band, self.field(s, select[0][s]), Some(select[0][s]), mv[0], t, average)?;
                }
                (false, Mode::Two) => {
                    for r in 0..2 {
                        let t = Target { x, y: row * 16 + r * 8, h: 8, step: 2, parity: mine };
                        self.block::<WIDE>(band, self.field(s, select[r][s]), Some(select[r][s]), mv[r], t, average)?;
                    }
                }
                (false, Mode::DualPrime) => {
                    let t = Target { x, y: row * 16, h: 16, step: 2, parity: mine };
                    self.block::<WIDE>(band, self.field(s, mine), Some(mine), mv[0], t, false)?;
                    let other = dual(mv[0], 1, mine, dmv);
                    self.block::<WIDE>(band, self.field(s, 1 - mine), Some(1 - mine), other, t, true)?;
                }
            }
            average = true;
        }
        Ok(())
    }

    /// [`Job::predict`] for what is by far the most: frame vectors in 4:2:0. False if this
    /// was not done (or in part, so that all has to be done again).
    #[inline(always)]
    fn whole<const WIDE: bool>(
        &self,
        band: &mut Band,
        place: (usize, usize),
        dirs: u8,
        mv: &[[[i32; 2]; 2]; 2],
    ) -> bool {
        #[cfg(target_arch = "x86_64")]
        if WIDE {
            #[allow(unsafe_code)]
            // SAFETY: the caller of `predict` promises AVX2.
            return unsafe { self.whole_wide(band, place, dirs, mv) };
        }
        self.whole_on(band, place, dirs, mv)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    fn whole_wide(&self, band: &mut Band, place: (usize, usize), dirs: u8, mv: &[[[i32; 2]; 2]; 2]) -> bool {
        self.whole_on(band, place, dirs, mv)
    }

    #[inline(always)]
    fn whole_on(&self, band: &mut Band, (x, row): (usize, usize), dirs: u8, mv: &[[[i32; 2]; 2]; 2]) -> bool {
        let to = (x * 16, (row - band.first) * 16);
        let mut average = false;
        for (s, flag) in [(0, FORWARD), (1, BACKWARD)] {
            if dirs & flag == 0 {
                continue;
            }
            let Some(from) = self.refs[s] else { return false };
            let full = i32::from(self.pic.full_pel[s]);
            let v = mv[0][s].map(|v| v << full);
            let (px, py) = (x as i32 * 32, row as i32 * 32);
            let luma = (px + v[0], py + v[1]);
            let chroma = (px / 2 + v[0] / 2, py / 2 + v[1] / 2);
            let done = if average {
                mc::macroblock::<true>(from, luma, chroma, &mut band.planes, band.stride, to)
            } else {
                mc::macroblock::<false>(from, luma, chroma, &mut band.planes, band.stride, to)
            };
            if !done {
                return false;
            }
            average = true;
        }
        true
    }

    /// The frame that holds the reference field of a field picture (7.6.2.1).
    fn field(&self, s: usize, parity: usize) -> Option<&Planes> {
        match self.partner {
            Some(p) if s == 0 && parity != self.parity() => Some(p),
            _ => self.refs[s],
        }
    }

    fn block<const WIDE: bool>(
        &self,
        band: &mut Band,
        from: Option<&Planes>,
        parity: Option<usize>,
        mv: [i32; 2],
        t: Target,
        average: bool,
    ) -> Halt<()> {
        let from = from.ok_or(Stop::Damaged)?;
        #[cfg(target_arch = "x86_64")]
        if WIDE {
            #[allow(unsafe_code)]
            // SAFETY: the caller promises AVX2.
            unsafe {
                self.block_wide(band, from, parity, mv, t, average)
            };
            return Ok(());
        }
        self.block_on(band, from, parity, mv, t, average);
        Ok(())
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn block_wide(
        &self,
        band: &mut Band,
        from: &Planes,
        parity: Option<usize>,
        mv: [i32; 2],
        t: Target,
        average: bool,
    ) {
        self.block_on(band, from, parity, mv, t, average);
    }

    #[inline(always)]
    fn block_on(&self, band: &mut Band, from: &Planes, parity: Option<usize>, mv: [i32; 2], t: Target, average: bool) {
        for p in 0..3 {
            let (sx, sy) = if p == 0 { (0, 0) } else { shifts(self.seq.chroma) };
            let v = [if sx > 0 { mv[0] / 2 } else { mv[0] }, if sy > 0 { mv[1] / 2 } else { mv[1] }];
            let mut src = from.source(p);
            if let Some(parity) = parity {
                src = src.field(parity);
            }
            let y = t.y >> sy;
            let base = ((band.first * 16) >> sy) * if self.pic.structure == FRAME { 1 } else { 2 };
            let pitch = band.stride[p];
            let line = y * t.step + t.parity - base;
            let out = &mut band.planes[p][line * pitch + ((t.x * 16) >> sx)..];
            predict(
                src,
                ((t.x * 32) >> sx) as i32 + v[0],
                y as i32 * 2 + v[1],
                16 >> sx,
                t.h >> sy,
                out,
                pitch * t.step,
                average,
            );
        }
    }

    #[inline(always)]
    fn intra<const WIDE: bool>(&self, b: &mut Bits, st: &mut State, i: usize, block: &mut Room) -> Halt<u32> {
        let plane = if i < 4 { 0 } else { 1 + (i & 1) };
        st.dc[plane] += st.tables.dc(b, plane > 0).ok_or(Stop::Damaged)?;
        let dc = st.dc[plane] << (3 - self.pic.dc_precision);
        block[0] = dc.clamp(-2048, 2047) as i16;
        let steps = &st.steps[if plane > 0 && self.seq.chroma > 1 { 2 } else { 0 }];
        let table = &st.tables.coefficients[usize::from(self.pic.intra_vlc)];
        let sum = i32::from(block[0]);
        match (self.seq.mpeg2, steps.tame) {
            (true, true) => Self::coefficients::<WIDE, false, true, true>(b, table, steps, 1, sum, block),
            (true, false) => Self::coefficients::<WIDE, false, true, false>(b, table, steps, 1, sum, block),
            (false, _) => Self::coefficients::<WIDE, false, false, false>(b, table, steps, 1, sum, block),
        }
    }

    #[inline(always)]
    fn other<const WIDE: bool>(&self, b: &mut Bits, st: &State, i: usize, block: &mut Room) -> Halt<u32> {
        let steps = &st.steps[if i >= 4 && self.seq.chroma > 1 { 3 } else { 1 }];
        let table = &st.tables.coefficients[0];
        let (mut n, mut sum) = (0, 0);
        if b.peek(1) == 1 {
            // the first coefficient has a shorter code for 1, as the block cannot end here
            let v = (3 * steps.weight[0]) >> 5;
            let v = saturate(self.seq.mpeg2, v, -(b.peek(2) as i32 & 1));
            b.skip(2);
            block[0] = v as i16;
            sum = v;
            n = 1;
        }
        match (self.seq.mpeg2, steps.tame) {
            (true, true) => Self::coefficients::<WIDE, true, true, true>(b, table, steps, n, sum, block),
            (true, false) => Self::coefficients::<WIDE, true, true, false>(b, table, steps, n, sum, block),
            (false, _) => Self::coefficients::<WIDE, true, false, false>(b, table, steps, n, sum, block),
        }
    }

    /// The coefficients of a block from the one at `n` in the scan on; gives their places,
    /// or-ed (see [`dct::reconstruct_known`]).
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn coefficients<const WIDE: bool, const OTHER: bool, const MPEG2: bool, const TAME: bool>(
        b: &mut Bits,
        table: &crate::vlc::Coefficients,
        steps: &Steps,
        n: usize,
        sum: i32,
        block: &mut Room,
    ) -> Halt<u32> {
        #[cfg(target_arch = "x86_64")]
        if WIDE {
            #[allow(unsafe_code)]
            // SAFETY: `WIDE` promises what the function is compiled for.
            return unsafe { Self::coefficients_wide::<OTHER, MPEG2, TAME>(b, table, steps, n, sum, block) };
        }
        Self::coefficients_on::<OTHER, MPEG2, TAME>(b, table, steps, n, sum, block)
    }

    /// (By itself: with the few registers of the processor much of the loop would otherwise
    /// live on the stack.)
    #[cfg(target_arch = "x86_64")]
    #[inline(never)]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    fn coefficients_wide<const OTHER: bool, const MPEG2: bool, const TAME: bool>(
        b: &mut Bits,
        table: &crate::vlc::Coefficients,
        steps: &Steps,
        n: usize,
        sum: i32,
        block: &mut Room,
    ) -> Halt<u32> {
        Self::coefficients_on::<OTHER, MPEG2, TAME>(b, table, steps, n, sum, block)
    }

    #[inline(always)]
    fn coefficients_on<const OTHER: bool, const MPEG2: bool, const TAME: bool>(
        b: &mut Bits,
        table: &crate::vlc::Coefficients,
        steps: &Steps,
        mut n: usize,
        mut sum: i32,
        block: &mut Room,
    ) -> Halt<u32> {
        // (a copy stays in registers)
        let mut r = *b;
        let mut places = 0u8;
        r.fill();
        let mut fresh = true;
        // (the weights behind the 64 are zero)
        let mut put = |n: usize, twice: i32, tame: bool| {
            let p = twice * steps.weight[n];
            // towards zero
            let mut v = (p + (p >> 31 & 31)) >> 5;
            if !MPEG2 {
                // odd, towards zero
                v -= (v & 1 ^ 1) * v.signum();
            }
            if !tame {
                v = v.clamp(-2048, 2047);
            }
            let place = steps.place[n];
            block[usize::from(place)] = v as i16;
            places |= place;
            sum ^= v;
        };
        loop {
            let two = table.two::<OTHER>(&r);
            if !two.is_other() {
                r.drop(two.len());
                // (one that is not there goes where it does not count)
                let ((a, twice), (b, twice2)) = (two.coefficient::<0>(), two.coefficient::<1>());
                put(n + a, twice, TAME);
                put(n + b, twice2, TAME);
                n += two.moves();
                if n > 64 {
                    return Err(Stop::Damaged);
                }
                if two.ends() {
                    break;
                }
                // two times these bits and an escape (28) are there after filling up
                if !fresh {
                    r.fill();
                }
                fresh = !fresh;
                continue;
            }
            let e = table.peek(&r);
            n += e.run();
            let (level, sign);
            if n < 64 {
                r.drop(e.len());
                (level, sign) = (e.level(), e.sign());
            } else if e.run() == usize::from(RUN_END) {
                r.drop(e.len());
                break;
            } else if e.run() == usize::from(RUN_ESCAPE) {
                r.drop(e.len());
                n = n - usize::from(RUN_ESCAPE) + r.get(6) as usize;
                let v = if MPEG2 {
                    (r.get(12) as i32) << 20 >> 20
                } else {
                    match r.get(8) as i8 {
                        0 => r.get(8) as i32,
                        -128 => r.get(8) as i32 - 256,
                        v => i32::from(v),
                    }
                };
                (level, sign) = (v.abs(), v >> 31);
                if n > 63 {
                    return Err(Stop::Damaged);
                }
            } else {
                return Err(Stop::Damaged);
            }
            let twice = level * 2 + i32::from(OTHER);
            put(n & 63, (twice ^ sign) - sign, false);
            n += 1;
            r.fill();
            fresh = true;
        }
        r.fill();
        *b = r;
        if MPEG2 && sum & 1 == 0 {
            block[63] ^= 1;
        }
        Ok(u32::from(places))
    }
}

/// Saturation, the sign (0 or -1), and the mismatch control of MPEG-1.
#[inline(always)]
pub(crate) fn saturate(mpeg2: bool, mut v: i32, sign: i32) -> i32 {
    if !mpeg2 && v > 0 {
        v = (v - 1) | 1;
    }
    (v.min(2047 - sign) ^ sign) - sign
}

/// Cut planes into bands of `rows` rows of macroblocks, `across` in each.
pub(crate) fn bands<'a>(
    planes: &'a mut Planes,
    done: &'a mut [bool],
    across: usize,
    rows: usize,
    chroma: u8,
    structure: u8,
) -> Vec<Band<'a>> {
    let (_, sy) = shifts(chroma);
    let fields = if structure == FRAME { 1 } else { 2 };
    let stride = planes.stride;
    let [a, b, c] = &mut planes.data;
    let size = |p: usize| stride[p] * (rows * fields * 16 >> if p == 0 { 0 } else { sy });
    a.chunks_mut(size(0))
        .zip(b.chunks_mut(size(1)))
        .zip(c.chunks_mut(size(2)))
        .zip(done.chunks_mut(rows * across))
        .enumerate()
        .map(|(i, (((a, b), c), done))| Band {
            planes: [a, b, c],
            stride,
            first: i * rows,
            rows: done.len() / across,
            done,
        })
        .collect()
}

/// The vector to the field of the other parity (7.6.3.6).
fn dual(mv: [i32; 2], distance: i32, parity: usize, dmv: [i32; 2]) -> [i32; 2] {
    // divided by two, halves away from zero
    let scaled = |v: i32| {
        let v = v * distance;
        (v + i32::from(v > 0)) >> 1
    };
    let shift = if parity == 0 { -1 } else { 1 };
    [scaled(mv[0]) + dmv[0], scaled(mv[1]) + shift + dmv[1]]
}
