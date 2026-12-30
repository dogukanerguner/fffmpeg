//! From macroblocks to samples: prediction (7.6) and residuals. Nothing here needs what is beside
//! it in the same picture, so every row can be done on its own.
use super::header::{Habits, Layer};
use super::parse::{Macroblock, Parsed, Vector, DIRECTION, FIELD, FIELD_BLOCKS, FOUR, GLOBAL, INTRA, THERE};
use super::warp::Warp;
use super::xvid;
use crate::dct;
use crate::simd::{across_wide, between, load, mean, mean4, not, pair, store, sums, upright_wide, windows, Row};
use crate::slice::Planes;

pub(super) struct Job<'a> {
    pub layer: &'a Layer,
    pub habits: Habits,
    pub parsed: &'a Parsed,
    pub warp: Option<Warp>,
    /// Means are rounded down.
    pub down: bool,
    /// The references: the one before and the one behind.
    pub refs: [Option<&'a Planes>; 2],
}

/// A row of macroblocks of the picture in work.
pub(super) struct Band<'a> {
    pub planes: [&'a mut [u8]; 3],
    pub stride: [usize; 3],
    pub row: usize,
    pub room: Room,
}

/// Where parts of references lie while a block is predicted. It is kept, as clearing it for each
/// block takes a tenth of the time.
pub(super) struct Room {
    /// What is partly beyond the edges.
    patch: [u8; 24 * 24],
}

impl Default for Room {
    fn default() -> Room {
        Room { patch: [0; 24 * 24] }
    }
}

/// A plane of a reference, or one field of it.
#[derive(Clone, Copy)]
struct Source<'a> {
    data: &'a [u8],
    stride: usize,
    width: usize,
    height: usize,
    /// All the lines of the plane; of a field these are the frame's.
    whole: &'a [u8],
    field: Option<usize>,
}

impl<'a> Source<'a> {
    fn of(from: &'a Planes, p: usize, (width, height): (usize, usize), field: Option<usize>) -> Source<'a> {
        let stride = from.stride[p];
        match field {
            None => Source { data: &from.data[p], stride, width, height, whole: &from.data[p], field },
            Some(f) => Source {
                data: from.data[p].get(stride * f..).unwrap_or(&[]),
                stride: stride * 2,
                width,
                height: height / 2,
                whole: &from.data[p],
                field,
            },
        }
    }

    /// `w * h` samples from `(x, y)` on; beyond the edges the outermost ones go on. `patch` is
    /// for those.
    #[inline(always)]
    fn window<'b>(&self, x: i32, y: i32, w: usize, h: usize, patch: &'b mut [u8; 24 * 24]) -> (&'b [u8], usize)
    where
        'a: 'b,
    {
        let inside = x >= 0 && y >= 0 && x as usize + w <= self.width && y as usize + h <= self.height;
        if inside {
            if let Some(s) = self.data.get(y as usize * self.stride + x as usize..) {
                if s.len() >= (h - 1) * self.stride + w {
                    return (s, self.stride);
                }
            }
        }
        self.beyond(x, y, w, h, patch);
        (patch, 24)
    }

    #[inline(never)]
    fn beyond(&self, x: i32, y: i32, w: usize, h: usize, patch: &mut [u8; 24 * 24]) {
        let (stride, height) = match self.field {
            Some(_) => (self.stride / 2, self.height * 2),
            None => (self.stride, self.height),
        };
        if self.width == 0 || height == 0 || self.whole.len() < (height - 1) * stride + self.width {
            patch.fill(0);
            return;
        }
        for (j, line) in patch.chunks_exact_mut(24).enumerate().take(h) {
            // (beyond the first and the last line of the frame that one goes on for both fields)
            let y = y + j as i32;
            let y = self.field.map_or(y, |f| y * 2 + f as i32);
            let from = y.clamp(0, height as i32 - 1) as usize * stride;
            let from = &self.whole[from..from + self.width];
            for (i, p) in line.iter_mut().enumerate().take(w) {
                *p = from[(x + i as i32).clamp(0, self.width as i32 - 1) as usize];
            }
        }
    }
}

/// Where a block goes to: from `at` on in `out`.
struct Target<'a> {
    out: &'a mut [u8],
    at: usize,
    stride: usize,
}

/// `N` columns and `h` rows with half samples between them (`half`); `AVERAGE` with what is there,
/// `DOWN` for means that are rounded down.
#[allow(unsafe_code)]
#[inline(always)]
fn halves<const N: usize, const AVERAGE: bool, const DOWN: bool>(
    from: &[u8],
    pitch: usize,
    half: (usize, usize),
    h: usize,
    to: &mut Target,
) {
    let (out, stride) = (&mut to.out[to.at..], to.stride);
    assert!((1..=16).contains(&h) && pitch.max(stride) < 1 << 24);
    assert!(from.len() >= (h - 1 + half.1) * pitch + N + half.0 && out.len() >= (h - 1) * stride + N);
    let turn = |v: Row| if DOWN { not(v) } else { v };
    // SAFETY: `y` is below h + half.1 and `x` up to half.0, for which the length was checked.
    let at = |x: usize, y: usize| turn(unsafe { load::<N>(from.as_ptr().add(y * pitch + x)) });
    let out = out.as_mut_ptr();
    // SAFETY: `y` is below h, for which the length was checked.
    let put = |y: usize, v: Row| unsafe {
        let (to, v) = (out.add(y * stride), turn(v));
        store::<N>(to, if AVERAGE { mean(load::<N>(to), v) } else { v });
    };
    match half {
        (0, 0) => (0..h).for_each(|y| put(y, at(0, y))),
        (_, 0) => (0..h).for_each(|y| put(y, mean(at(0, y), at(1, y)))),
        (0, _) => {
            let mut above = at(0, 0);
            for y in 0..h {
                let below = at(0, y + 1);
                put(y, mean(above, below));
                above = below;
            }
        }
        _ => {
            let mut above = sums(at(0, 0), at(1, 0));
            for y in 0..h {
                let below = sums(at(0, y + 1), at(1, y + 1));
                put(y, mean4(above, below));
                above = below;
            }
        }
    }
}

/// The place that stands for one up to three before the first or behind the last of `n + 1`.
const fn mirrored(i: isize, n: usize) -> usize {
    if i < 0 {
        (-1 - i) as usize
    } else if i as usize > n {
        2 * n + 1 - i as usize
    } else {
        i as usize
    }
}

/// `N` columns and `h` rows with quarter samples between them.
#[allow(unsafe_code)]
#[inline(always)]
fn quarters<const N: usize, const AVERAGE: bool, const DOWN: bool, const WIDE: bool>(
    from: &[u8],
    pitch: usize,
    (qx, qy): (usize, usize),
    h: usize,
    to: &mut Target,
) {
    let (out, stride) = (&mut to.out[to.at..], to.stride);
    let lines = h + usize::from(qy > 0);
    assert!((1..=16).contains(&h) && pitch.max(stride) < 1 << 24);
    assert!(from.len() >= (lines - 1) * pitch + N + usize::from(qx > 0) && out.len() >= (h - 1) * stride + N);
    let middle = |a: Row, b: Row| if DOWN { not(mean(not(a), not(b))) } else { mean(a, b) };
    // Of the half sample and the whole ones on both sides of it: what is a quarter from the
    // first one, the half, or a quarter from the second.
    let part = |half: Row, near: [Row; 2], quarter: usize| match quarter {
        1 => middle(half, near[0]),
        3 => middle(half, near[1]),
        _ => half,
    };
    let mut rows = [pair(0, 0); 17];
    for (y, row) in rows.iter_mut().enumerate().take(lines) {
        // SAFETY: `y` is below `lines`, for which the length was checked, and one more column
        // is read only if `qx` is not 0. `WIDE` is only asked for where there is AVX2.
        *row = unsafe {
            let from = from.as_ptr().add(y * pitch);
            if qx == 0 {
                load::<N>(from)
            } else {
                let half =
                    if WIDE { across_wide::<N, DOWN>(from) } else { between::<false, DOWN>(windows::<N, false>(from)) };
                part(half, [load::<N>(from), load::<N>(from.add(1))], qx)
            }
        };
    }
    let mut halves = [pair(0, 0); 16];
    if WIDE && qy > 0 {
        // SAFETY: `WIDE` is only asked for where there is AVX2.
        halves = unsafe { upright_wide::<DOWN>(&rows, h) };
    }
    for y in 0..h {
        let v = if qy == 0 {
            rows[y]
        } else {
            if !WIDE {
                let r = std::array::from_fn(|k| rows[mirrored(y as isize + k as isize - 3, h)]);
                // SAFETY: nothing more is asked of the processor.
                halves[y] = unsafe { between::<false, DOWN>(r) };
            }
            part(halves[y], [rows[y], rows[y + 1]], qy)
        };
        // SAFETY: `y` is below `h`, for which the length was checked.
        unsafe {
            let to = out.as_mut_ptr().add(y * stride);
            store::<N>(to, if AVERAGE { mean(load::<N>(to), v) } else { v });
        }
    }
}

impl Job<'_> {
    /// Build a row of macroblocks.
    pub fn row(&self, band: &mut Band) {
        #[cfg(target_arch = "x86_64")]
        if crate::wide() {
            #[allow(unsafe_code)]
            // SAFETY: the processor has what `row_wide` is compiled for.
            return unsafe { self.row_wide(band) };
        }
        self.row_on::<false>(band)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi1,bmi2,lzcnt")]
    fn row_wide(&self, band: &mut Band) {
        self.row_on::<true>(band)
    }

    #[inline(always)]
    fn row_on<const WIDE: bool>(&self, band: &mut Band) {
        let across = self.layer.across();
        let mut block = [0i16; 64];
        for (x, m) in self.parsed.blocks[band.row * across..][..across].iter().enumerate() {
            let missing = Macroblock { flags: DIRECTION[0], ..Macroblock::default() };
            let m = if m.flags & THERE == 0 { &missing } else { m };
            if m.flags & INTRA == 0 {
                if self.down {
                    self.predict::<true, WIDE>(band, x, m);
                } else {
                    self.predict::<false, WIDE>(band, x, m);
                }
            }
            if m.blocks != 0 {
                self.residuals::<WIDE>(band, x, m, &mut block);
            }
        }
    }

    #[inline(always)]
    fn residuals<const WIDE: bool>(&self, band: &mut Band, x: usize, m: &Macroblock, block: &mut [i16; 64]) {
        let mut rest = self.parsed.coefficients.get(m.at as usize..).unwrap_or(&[]).iter();
        let fields = m.flags & FIELD_BLOCKS != 0;
        for i in 0..6 {
            if m.blocks >> i & 1 == 0 {
                continue;
            }
            let (mut places, mut end) = (0, 0);
            for &c in rest.by_ref() {
                block[(c & 63) as usize] = (c >> 16) as i16;
                places |= end;
                end = c;
                if c & 64 != 0 {
                    break;
                }
            }
            // (1 as the last one is what the transform reckons with)
            if end >> 16 != 1 || end & 63 != 63 || self.habits.xvid {
                places |= end;
            }
            let places = places & 63;
            let (p, at, stride) = if i > 3 {
                (i - 3, x * 8, band.stride[1])
            } else {
                let s = band.stride[0];
                if fields {
                    (0, x * 16 + (i & 1) * 8 + (i >> 1) * s, s * 2)
                } else {
                    (0, x * 16 + (i & 1) * 8 + (i >> 1) * s * 8, s)
                }
            };
            let out = &mut band.planes[p][at..];
            if self.habits.xvid {
                if m.flags & INTRA != 0 {
                    xvid::reconstruct::<WIDE, false>(block, places, out, stride);
                } else {
                    xvid::reconstruct::<WIDE, true>(block, places, out, stride);
                }
            } else if m.flags & INTRA != 0 {
                dct::reconstruct_known::<WIDE, false>(block, places, out, stride);
            } else {
                dct::reconstruct_known::<WIDE, true>(block, places, out, stride);
            }
            *block = [0; 64];
        }
    }

    #[inline(always)]
    fn predict<const DOWN: bool, const WIDE: bool>(&self, band: &mut Band, x: usize, m: &Macroblock) {
        if let (true, Some(warp), Some(from)) = (m.flags & GLOBAL != 0, &self.warp, self.refs[0]) {
            return self.global::<DOWN>(warp, from, band, x);
        }
        let mut average = false;
        for s in 0..2 {
            if m.flags & DIRECTION[s] == 0 {
                continue;
            }
            // (without a reference the picture stays what it was)
            let Some(from) = self.refs[s] else { continue };
            if average {
                self.toward::<true, DOWN, WIDE>(from, band, x, m, s);
            } else {
                self.toward::<false, DOWN, WIDE>(from, band, x, m, s);
            }
            average = true;
        }
    }

    /// The prediction from one reference.
    #[inline(always)]
    fn toward<const AVERAGE: bool, const DOWN: bool, const WIDE: bool>(
        &self,
        from: &Planes,
        band: &mut Band,
        x: usize,
        m: &Macroblock,
        s: usize,
    ) {
        let (px, py) = (x as i32 * 16, band.row as i32 * 16);
        let quarter = self.layer.quarter;
        let stride = band.stride;
        // a vector of the chroma from one of the luma
        let chroma = |v: i16| {
            let v = i32::from(v);
            let v = if quarter { v / 2 } else { v };
            v >> 1 | v & 1
        };
        if m.flags & FIELD != 0 {
            // (in P pictures the first four are the means)
            let mv = if m.flags & DIRECTION[1] == 0 && s == 0 && !self.both() { &m.mv[1] } else { &m.mv[s] };
            for f in 0..2 {
                let field = Some(usize::from(m.select >> (s * 2 + f) & 1));
                let (at, wide) = (f * stride[0] + x * 16, stride[0] * 2);
                if quarter {
                    // (blocks of 8x8, whose edges the filter sees)
                    for i in [0, 8] {
                        let to = Target { out: band.planes[0], at: at + i, stride: wide };
                        let place = (px + i as i32, py / 2);
                        self.luma::<8, AVERAGE, DOWN, WIDE>(
                            self.source(from, 0, field),
                            place,
                            mv[f],
                            8,
                            to,
                            &mut band.room,
                        );
                    }
                } else {
                    let to = Target { out: band.planes[0], at, stride: wide };
                    self.luma::<16, AVERAGE, DOWN, WIDE>(
                        self.source(from, 0, field),
                        (px, py / 2),
                        mv[f],
                        8,
                        to,
                        &mut band.room,
                    );
                }
                let mut c = mv[f].map(chroma);
                if quarter {
                    // (rounded down here, not towards zero)
                    let v = i32::from(mv[f][1]) >> 1;
                    c[1] = v >> 1 | v & 1;
                } else if self.habits.fields {
                    c[1] = i32::from(mv[f][1]) >> 1;
                }
                for p in 1..3 {
                    let to = Target { out: band.planes[p], at: f * stride[p] + x * 8, stride: stride[p] * 2 };
                    half_block::<8, AVERAGE, DOWN>(
                        self.source(from, p, field),
                        (px / 2, py / 4),
                        c,
                        4,
                        to,
                        &mut band.room,
                    );
                }
            }
            return;
        }
        let c = if m.flags & FOUR != 0 {
            let mut sum = [0i32; 2];
            for (k, v) in m.mv[s].iter().enumerate() {
                let (ox, oy) = (k & 1, k >> 1);
                let at = oy * 8 * stride[0] + x * 16 + ox * 8;
                let to = Target { out: band.planes[0], at, stride: stride[0] };
                let place = (px + ox as i32 * 8, py + oy as i32 * 8);
                let parts = if quarter { 4 } else { 2 };
                let near = kept(place, v.map(i32::from), parts, (self.layer.width, self.layer.height));
                self.luma::<8, AVERAGE, DOWN, WIDE>(
                    self.source(from, 0, None),
                    place,
                    near.map(|v| v as i16),
                    8,
                    to,
                    &mut band.room,
                );
                for i in 0..2 {
                    sum[i] += if quarter { i32::from(v[i]) / 2 } else { i32::from(v[i]) };
                }
            }
            let mean = sum.map(|v| {
                let n = v.abs();
                let n = (n >> 4) * 2 + i32::from(n & 15 > 2) + i32::from(n & 15 > 13);
                if v < 0 {
                    -n
                } else {
                    n
                }
            });
            kept((px / 2, py / 2), mean, 2, (self.layer.width / 2, self.layer.height / 2))
        } else {
            let to = Target { out: band.planes[0], at: x * 16, stride: stride[0] };
            self.luma::<16, AVERAGE, DOWN, WIDE>(
                self.source(from, 0, None),
                (px, py),
                m.mv[s][0],
                16,
                to,
                &mut band.room,
            );
            match self.habits.chroma {
                1 if quarter => m.mv[s][0].map(|v| {
                    let v = i32::from(v) >> 1 | i32::from(v) & 1;
                    v >> 1 | v & 1
                }),
                2 if quarter => m.mv[s][0].map(|v| {
                    let v = i32::from(v);
                    (v >> 3) * 2 + [0, 0, 1, 1, 1, 1, 1, 2][(v & 7) as usize]
                }),
                _ => m.mv[s][0].map(chroma),
            }
        };
        for p in 1..3 {
            let to = Target { out: band.planes[p], at: x * 8, stride: stride[p] };
            half_block::<8, AVERAGE, DOWN>(self.source(from, p, None), (px / 2, py / 2), c, 8, to, &mut band.room);
        }
    }

    /// The plane `p` of a reference.
    #[inline(always)]
    fn source<'b>(&self, from: &'b Planes, p: usize, field: Option<usize>) -> Source<'b> {
        let size = if self.habits.edge {
            let (w, h) = (self.layer.width, self.layer.height);
            if p == 0 {
                (w, h)
            } else {
                (w / 2, h / 2)
            }
        } else {
            (from.stride[p], from.lines[p])
        };
        Source::of(from, p, size, field)
    }

    /// Whether the picture has two references (a B picture).
    #[inline(always)]
    fn both(&self) -> bool {
        self.refs[1].is_some()
    }

    #[inline(always)]
    fn luma<const N: usize, const AVERAGE: bool, const DOWN: bool, const WIDE: bool>(
        &self,
        from: Source,
        (x, y): (i32, i32),
        mv: Vector,
        h: usize,
        mut to: Target,
        room: &mut Room,
    ) {
        let [mx, my] = mv.map(i32::from);
        if !self.layer.quarter {
            return half_block::<N, AVERAGE, DOWN>(from, (x, y), [mx, my], h, to, room);
        }
        let (qx, qy) = ((mx & 3) as usize, (my & 3) as usize);
        let (more_x, more_y) = (usize::from(qx > 0), usize::from(qy > 0));
        let (w, h_all) = (N + more_x, h + more_y);
        let (s, pitch) = from.window(x + (mx >> 2), y + (my >> 2), w, h_all, &mut room.patch);
        if qx | qy == 0 {
            return halves::<N, AVERAGE, DOWN>(s, pitch, (0, 0), h, &mut to);
        }
        quarters::<N, AVERAGE, DOWN, WIDE>(s, pitch, (qx, qy), h, &mut to)
    }

    #[inline(never)]
    fn global<const DOWN: bool>(&self, warp: &Warp, from: &Planes, band: &mut Band, x: usize) {
        for p in 0..3 {
            let (mut way, n) = if p == 0 { (warp.luma, 16) } else { (warp.chroma, 8) };
            if way.shift == 0 {
                // (a mere shift, for which the same holds as for one of four blocks)
                let shown = (self.layer.width * n / 16, self.layer.height * n / 16);
                let place = ((x * n) as i32, (band.row * n) as i32);
                way.base = kept(place, way.base.map(|v| v as i32), warp.parts, shown).map(i64::from);
            }
            let s = self.source(from, p, None);
            if s.data.len() < s.stride * s.height || s.width == 0 || s.height == 0 {
                return;
            }
            let (parts, bits) = (i64::from(warp.parts), warp.parts.trailing_zeros());
            let sample = |x: i64, y: i64| {
                let (x, y) = (x.clamp(0, s.width as i64 - 1), y.clamp(0, s.height as i64 - 1));
                i64::from(s.data[y as usize * s.stride + x as usize])
            };
            for j in 0..n {
                let line = &mut band.planes[p][j * band.stride[p] + x * n..][..n];
                for (i, out) in line.iter_mut().enumerate() {
                    let [a, b] = way.at((x * n + i) as i64, (band.row * n + j) as i64);
                    let (fx, fy) = (a & (parts - 1), b & (parts - 1));
                    let (a, b) = (a >> bits, b >> bits);
                    let above = (parts - fx) * sample(a, b) + fx * sample(a + 1, b);
                    let below = (parts - fx) * sample(a, b + 1) + fx * sample(a + 1, b + 1);
                    let v = (parts - fy) * above + fy * below + parts * parts / 2 - i64::from(DOWN);
                    *out = (v >> (2 * bits)) as u8;
                }
            }
        }
    }
}

/// The vector, in `parts` of a sample, of one of four blocks at `(x, y)`: ffmpeg does not let these
/// begin beyond the right and the lower edge of what is shown.
#[inline(always)]
fn kept((x, y): (i32, i32), mv: [i32; 2], parts: i32, (w, h): (usize, usize)) -> [i32; 2] {
    [mv[0].min((w as i32 - x) * parts), mv[1].min((h as i32 - y) * parts)]
}

/// A block at `(x, y)`, moved by `mv` in half samples.
#[inline(always)]
fn half_block<const N: usize, const AVERAGE: bool, const DOWN: bool>(
    from: Source,
    (x, y): (i32, i32),
    [mx, my]: [i32; 2],
    h: usize,
    mut to: Target,
    room: &mut Room,
) {
    let half = ((mx & 1) as usize, (my & 1) as usize);
    let (s, pitch) = from.window(x + (mx >> 1), y + (my >> 1), N + half.0, h + half.1, &mut room.patch);
    halves::<N, AVERAGE, DOWN>(s, pitch, half, h, &mut to)
}
