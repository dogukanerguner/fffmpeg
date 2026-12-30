//! Row kernels of the scaler.
//!
//! The portable functions define the results; the NEON, SSSE3 and AVX2 versions compute
//! the same integers. Intermediate samples have 15 bits (an 8-bit sample times 128),
//! horizontal weights 14 and vertical weights 12 fractional bits.
//!
//! The horizontal pass over 8-bit samples works on four outputs at a time: their taps
//! lie within 16 source bytes for reductions up to 4:1, so one table lookup collects
//! four taps of all four. On AArch64 every weight is split into two signed bytes,
//! `c = 256 h + l`, for the byte dot product instruction; `(256 H + L) >> 7` equals
//! `2 H + (L >> 7)` exactly. Samples enter it as `s - 128`, which `bias` makes up for.
use super::filter::Axis;
use crate::cpu::Tier;

/// Bytes that must be readable behind the last source sample of a row.
pub const PADDING: usize = 32;

/// A horizontal filter prepared for 8-bit samples.
#[derive(Clone, Debug)]
pub struct HFilter8 {
    /// Outputs of the filter; the tables cover the next multiple of eight.
    dw: usize,
    /// Groups of four taps.
    quads: usize,
    /// First source sample of every block of four outputs (or of every output, see `wide`).
    base: Vec<u32>,
    /// Which of the 16 bytes behind the base belong to each output.
    pick: Vec<[u8; 16]>,
    /// Weights: per block, per group of taps, four taps of each of the four outputs.
    coef: Vec<i16>,
    /// The weights split into bytes: 16 high ones, then 16 low ones, per group of taps.
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    split: Vec<[i8; 32]>,
    /// Sum of the weights of every output (what the offset of 128 contributes).
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    bias: Vec<i32>,
    /// `split`, `bias` and `duos` hold twice the weights: the sums then have 8 surplus bits
    /// instead of 7 and whole bytes can be moved around. Only where the doubled weights and
    /// the sums have the room, and where shuffles are cheaper than shifts (not on Apple's
    /// cores, which do both at the same rate).
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    doubled: bool,
    /// The four outputs of a block span more than 16 samples: every output has a base
    /// of its own.
    wide: bool,
    /// Samples from the first to the last tap of a block.
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    span: usize,
    /// Samples a row must have, [`PADDING`] included.
    reach: usize,
    /// The source sample of every output, when all outputs are copies.
    picks: Option<Picks>,
    /// The same filter for AVX2, where the ratio allows it.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pairs: Option<Pairs>,
    /// The same filter for the byte matrix product of AArch64, where that takes fewer
    /// steps.
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    duos: Option<Duos>,
    lerp: Option<Lerp>,
}

/// A horizontal filter for two rows and two outputs at a time: one matrix product takes
/// eight neighbouring samples of both rows by the weights of both outputs.
#[derive(Clone, Debug)]
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
struct Duos {
    /// Groups of eight samples that cover the taps of two outputs.
    n: usize,
    /// First sample of every pair of outputs.
    base: Vec<u32>,
    /// Per pair and group: eight weights of each output, high bytes first, then low ones.
    coef: Vec<[i8; 32]>,
}

/// Whether twice the weights fit two signed bytes, and the results 16 bits after 16384 is
/// taken off.
fn has_room(a: &Axis) -> bool {
    a.coef.chunks_exact(a.taps).all(|row| {
        let part = |sign: i32| row.iter().map(|c| (*c as i32 * sign).max(0)).sum::<i32>() * 255 >> 7;
        row.iter().all(|c| (-16384..=16319).contains(c)) && part(1) < 49152 && part(-1) <= 16384
    })
}

impl Duos {
    fn new(a: &Axis, scale: i32) -> Option<Duos> {
        let pairs = a.pos.len().next_multiple_of(8) / 2;
        // outputs behind the last one repeat it
        let taps = |i: usize| {
            let i = i.min(a.pos.len() - 1);
            let row = &a.coef[i * a.taps..][..a.taps];
            (0..a.taps).filter(|k| row[*k] != 0).map(move |k| (a.pos[i] + k as u32, row[k]))
        };
        let ends = |b: usize| {
            let at = || taps(2 * b).chain(taps(2 * b + 1)).map(|t| t.0);
            Some((at().min()?, at().max()?))
        };
        let ends: Vec<(u32, u32)> = (0..pairs).map(ends).collect::<Option<_>>()?;
        let n = (ends.iter().map(|(lo, hi)| (hi - lo) as usize).max()? + 1).div_ceil(8);
        if n >= a.taps.div_ceil(4) || n > 3 {
            return None;
        }
        let mut coef = vec![[0i8; 32]; pairs * n];
        for (b, (lo, _)) in ends.iter().enumerate() {
            for o in 0..2 {
                for (p, c) in taps(2 * b + o) {
                    let at = (p - lo) as usize;
                    let part = &mut coef[b * n + at / 8];
                    let c = c as i32 * scale;
                    let l = c as i8;
                    part[8 * o + at % 8] = ((c - l as i32) >> 8) as i8;
                    part[16 + 8 * o + at % 8] = l;
                }
            }
        }
        Some(Duos { n, base: ends.iter().map(|e| e.0).collect(), coef })
    }

    /// Samples a row must have.
    fn reach(&self) -> usize {
        self.base.iter().max().map_or(0, |b| *b as usize) + 8 * self.n
    }
}

/// A horizontal filter that mixes two samples. With weights that add up to one,
/// `a (1 - w) + b w = a + (b - a) w`: a single product, whose high half has all that is
/// left of the result, and a shift.
#[derive(Clone, Debug)]
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
struct Lerp {
    /// Per eight outputs: the first sample, which of the 16 bytes behind it are the ones
    /// with more and with less weight, and the smaller weights.
    blocks: Vec<LerpBlock>,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
struct LerpBlock {
    /// Shuffles that give the samples as 16-bit numbers (`near`: times 256).
    near: [u8; 16],
    far: [u8; 16],
    weight: [i16; 8],
    first: u32,
}

impl Lerp {
    fn new(a: &Axis) -> Option<Lerp> {
        let dw = a.pos.len();
        let mix = |i: usize| -> Option<(u32, u32, i16)> {
            // outputs behind the last one repeat it
            let i = i.min(dw - 1);
            let row = &a.coef[i * a.taps..][..a.taps];
            let mut used = (0..a.taps).filter(|t| row[*t] != 0);
            let (p, q) = (used.next()?, used.next());
            if used.next().is_some()
                || row.iter().any(|c| *c < 0)
                || row.iter().map(|c| *c as i32).sum::<i32>() != 16384
            {
                return None;
            }
            let q = q.unwrap_or(p);
            let (n, f) = if row[p] >= row[q] { (p, q) } else { (q, p) };
            Some((a.pos[i] + n as u32, a.pos[i] + f as u32, if n == f { 0 } else { row[f] }))
        };
        let block = |b: usize| -> Option<LerpBlock> {
            let mut m = [(0, 0, 0); 8];
            for (k, m) in m.iter_mut().enumerate() {
                *m = mix(8 * b + k)?;
            }
            let first = m.iter().map(|m| m.0.min(m.1)).min()?;
            let mut o = LerpBlock { near: [255; 16], far: [255; 16], weight: [0; 8], first };
            for (k, m) in m.iter().enumerate() {
                (o.near[2 * k + 1], o.far[2 * k + 1]) = ((m.0 - first) as u8, (m.1 - first) as u8);
                o.weight[k] = m.2;
            }
            m.iter().all(|m| m.0.max(m.1) - first < 16).then_some(o)
        };
        Some(Lerp { blocks: (0..dw.div_ceil(8)).map(block).collect::<Option<_>>()? })
    }

    /// Samples a row must have.
    fn reach(&self) -> usize {
        self.blocks.iter().map(|b| b.first as usize + 16).max().unwrap_or(0)
    }
}

/// A horizontal filter for eight outputs at a time, whose taps are taken in pairs: the
/// `n`th pairs of four outputs lie within 16 bytes (reductions up to more than 4:1), so
/// one lookup collects them, and the same lookup works for every pair.
#[derive(Clone, Debug)]
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
struct Pairs {
    /// Pairs per output.
    n: usize,
    /// The pairs of all eight lie within 16 bytes (reductions up to about 2:1).
    near: bool,
    /// Per block: the first samples of its halves, and the bytes behind them (zero
    /// extended) of the pairs.
    blocks: Vec<([u32; 2], [u8; 32])>,
    /// Weights: per block, per pair, two taps of each of the eight outputs.
    coef: Vec<[i16; 16]>,
}

/// The filters are padded to multiples of four taps, and not all outputs have the zeros at
/// the same end: how many taps in a row hold all weights of any output, and the first of
/// them for every output.
fn windows(a: &Axis) -> (usize, Vec<usize>) {
    let ends = |row: &[i16]| {
        let first = row.iter().position(|c| *c != 0).unwrap_or(0);
        (first, row.iter().rposition(|c| *c != 0).map_or(first + 1, |l| l + 1))
    };
    let ends: Vec<_> = a.coef.chunks_exact(a.taps).map(ends).collect();
    let used = ends.iter().map(|(a, b)| b - a).max().unwrap_or(1);
    // (never beyond the last tap there is)
    (used, ends.iter().map(|(first, _)| *first.min(&(a.taps - used))).collect())
}

impl Pairs {
    fn new(a: &Axis) -> Option<Pairs> {
        let (used, skip) = windows(a);
        let n = used.div_ceil(2);
        // outputs behind the last one repeat it
        let at = |i: usize| i.min(a.pos.len() - 1);
        let first_of = |i: usize| a.pos[i] + skip[i] as u32;
        let blocks: Vec<[u32; 8]> =
            (0..a.pos.len().div_ceil(8)).map(|b| std::array::from_fn(|j| first_of(at(8 * b + j)))).collect();
        let span = |c: &[u32]| c.iter().max().unwrap_or(&0) - c.iter().min().unwrap_or(&0);
        let near = blocks.iter().all(|c| span(c) <= 14);
        let count = blocks.len();
        let mut p = Pairs { n, near, blocks: Vec::with_capacity(count), coef: Vec::with_capacity(count * n) };
        for (b, pos) in blocks.iter().enumerate() {
            let (lo, hi) = pos.split_at(4);
            let mut first = [*lo.iter().min()?, *hi.iter().min()?];
            if near {
                first = [first[0].min(first[1]); 2];
            } else if span(lo).max(span(hi)) > 14 {
                return None;
            }
            let mut pick = [0x80u8; 32];
            for (j, (o, v)) in pick.chunks_exact_mut(4).zip(pos).enumerate() {
                let at = (v - first[j / 4]) as u8;
                (o[0], o[2]) = (at, at + 1);
            }
            p.blocks.push((first, pick));
            for q in 0..n {
                p.coef.push(std::array::from_fn(|j| {
                    let i = at(8 * b + j / 2);
                    a.coef[i * a.taps..][..a.taps].get(skip[i] + 2 * q + j % 2).copied().unwrap_or(0)
                }));
            }
        }
        Some(p)
    }

    /// Samples a row must have.
    fn reach(&self) -> usize {
        self.blocks.iter().map(|b| b.0[0].max(b.0[1]) as usize).max().map_or(0, |b| b + 2 * (self.n - 1) + 16)
    }
}

/// Outputs that are copies of source samples (`neighbor`).
#[derive(Clone, Debug)]
pub struct Picks {
    columns: Vec<u32>,
    /// Per 16 outputs: a base and the offsets from it, where these stay below 64.
    #[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
    blocks: Vec<(u32, [u8; 16])>,
    /// Per 16 outputs, `parts` bases and the bytes to take from the 16 behind each (the
    /// top bit set where another part supplies the output).
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    shuffles: Vec<(u32, [u8; 16])>,
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    parts: usize,
}

impl Picks {
    fn new(columns: Vec<u32>) -> Picks {
        let near = |c: &[u32]| c.iter().all(|v| (c[0]..c[0] + 64).contains(v));
        let blocks = if columns.chunks_exact(16).all(near) {
            columns.chunks_exact(16).map(|c| (c[0], std::array::from_fn(|k| (c[k] - c[0]) as u8))).collect()
        } else {
            Vec::new()
        };
        let fits = |n: &usize| columns.chunks_exact(16 / n).all(|c| c.iter().all(|v| (c[0]..c[0] + 16).contains(v)));
        let parts = [1, 2, 4].into_iter().find(fits).unwrap_or(0);
        let mut shuffles = Vec::new();
        if parts > 0 && cfg!(target_arch = "x86_64") {
            let each = 16 / parts;
            for (i, c) in columns.chunks_exact(each).enumerate() {
                let mut pick = [0x80u8; 16];
                for (o, v) in pick[i % parts * each..].iter_mut().zip(c) {
                    *o = (v - c[0]) as u8;
                }
                shuffles.push((c[0], pick));
            }
        }
        Picks { columns, blocks, shuffles, parts }
    }

    /// `out[x] = row[column of x]`
    pub fn run(&self, tier: Tier, row: &[u8], out: &mut [u8]) {
        let _ = tier;
        #[allow(unused_mut)]
        let mut done = 0;
        #[cfg(target_arch = "aarch64")]
        for ((base, idx), o) in self.blocks.iter().zip(out.chunks_exact_mut(16)) {
            use core::arch::aarch64::*;
            let Some(s) = row.get(*base as usize..).and_then(|s| s.first_chunk::<64>()) else { break };
            // SAFETY: loads of 64 and 16 bytes from arrays of that size, a store of 16
            // bytes to a slice of that size.
            unsafe { vst1q_u8(o.as_mut_ptr(), vqtbl4q_u8(vld1q_u8_x4(s.as_ptr()), vld1q_u8(idx.as_ptr()))) };
            done += 16;
        }
        #[cfg(target_arch = "x86_64")]
        if tier >= Tier::Ssse3 && self.parts > 0 {
            // SAFETY: the CPU has SSSE3 (the function checks its loads itself).
            done = unsafe { x86::shuffles(&self.shuffles, self.parts, row, out) };
        }
        for (o, c) in out[done..].iter_mut().zip(&self.columns[done..]) {
            *o = row[*c as usize];
        }
    }
}

impl HFilter8 {
    pub fn new(a: &Axis) -> HFilter8 {
        let dw = a.pos.len();
        let quads = a.taps.div_ceil(4);
        let blocks = dw.next_multiple_of(8) / 4;
        // outputs behind the last one repeat it
        let at = |i: usize| i.min(dw - 1);
        let wide = (0..blocks).any(|b| {
            let p: [u32; 4] = std::array::from_fn(|k| a.pos[at(4 * b + k)]);
            let lo = p.iter().min().unwrap();
            p.iter().max().unwrap() - lo + 4 > 16
        });
        let doubled = cfg!(target_arch = "aarch64") && !cfg!(target_vendor = "apple") && has_room(a);
        let scale = 1 + doubled as i32;
        let mut f = HFilter8 {
            dw,
            quads,
            doubled,
            base: Vec::new(),
            pick: Vec::new(),
            coef: Vec::with_capacity(blocks * quads * 16),
            split: Vec::with_capacity(blocks * quads),
            bias: Vec::with_capacity(blocks * 4),
            wide,
            span: 0,
            reach: 0,
            picks: a.copies.then(|| Picks::new(a.pos.clone())),
            pairs: if cfg!(target_arch = "x86_64") { Pairs::new(a) } else { None },
            duos: if cfg!(target_arch = "aarch64") { Duos::new(a, scale) } else { None },
            lerp: if cfg!(target_arch = "aarch64") { Lerp::new(a) } else { None },
        };
        for b in 0..blocks {
            let p: [u32; 4] = std::array::from_fn(|k| a.pos[at(4 * b + k)]);
            let first = *p.iter().min().unwrap();
            if wide {
                f.base.extend(p);
            } else {
                f.base.push(first);
                f.pick.push(std::array::from_fn(|j| (p[j / 4] - first) as u8 + (j % 4) as u8));
            }
            for q in 0..quads {
                let mut split = [0i8; 32];
                for k in 0..4 {
                    let row = &a.coef[at(4 * b + k) * a.taps..][..a.taps];
                    for t in 0..4 {
                        let c = row.get(4 * q + t).copied().unwrap_or(0);
                        f.coef.push(c);
                        let c = c as i32 * scale;
                        let l = c as i8;
                        split[16 + 4 * k + t] = l;
                        split[4 * k + t] = ((c - l as i32) >> 8) as i8;
                    }
                }
                f.split.push(split);
            }
            for k in 0..4 {
                f.bias.push(a.coef[at(4 * b + k) * a.taps..][..a.taps].iter().map(|c| *c as i32 * scale).sum());
            }
        }
        let spread = |p: &[u8; 16]| p.iter().max().map_or(0, |m| *m as usize + 1);
        f.span = f.pick.iter().map(spread).max().unwrap_or(0) + 4 * (quads - 1);
        f.reach = f.base.iter().max().map_or(0, |b| *b as usize) + 4 * (quads - 1) + 16;
        f.reach = f.reach.max(f.pairs.as_ref().map_or(0, Pairs::reach));
        f.reach = f.reach.max(f.duos.as_ref().map_or(0, Duos::reach));
        f.reach = f.reach.max(f.lerp.as_ref().map_or(0, Lerp::reach));
        f
    }

    /// The source samples of the outputs, when all of them are copies.
    pub fn picks(&self) -> Option<&Picks> {
        self.picks.as_ref()
    }

    /// Whether no weight is negative.
    pub fn positive(&self) -> bool {
        self.coef.iter().all(|c| *c >= 0)
    }

    /// Samples the kernels write (the output width rounded up to a multiple of eight).
    pub fn out_len(&self) -> usize {
        self.dw.next_multiple_of(8)
    }

    /// Filter `src` (which must be followed by [`PADDING`] readable bytes in the slice).
    pub fn run(&self, tier: Tier, src: &[u8], out: &mut [i16]) {
        assert!(out.len() >= self.out_len() && src.len() >= self.reach);
        let _ = tier;
        #[cfg(target_arch = "aarch64")]
        // SAFETY: the assertion above bounds every load and store: a block reads 16 bytes
        // from `base + 4 q` and writes four samples of `out`; `Lerp` reads 16 and writes
        // eight.
        unsafe {
            if let Some(l) = &self.lerp {
                neon::h8_lerp(l, [src], [out])
            } else if std::arch::is_aarch64_feature_detected!("i8mm") {
                neon::h8_dot::<true, 1>(self, [src], [out])
            } else if std::arch::is_aarch64_feature_detected!("dotprod") {
                neon::h8_dot::<false, 1>(self, [src], [out])
            } else {
                neon::h8_mul(self, src, out)
            }
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if tier >= Tier::Ssse3 {
            // SAFETY: as above, and the CPU supports `tier`.
            unsafe {
                if tier >= Tier::Avx2 {
                    x86::h8_avx2(self, src, out)
                } else {
                    x86::h8_ssse3(self, src, out)
                }
            }
            return;
        }
        #[allow(unreachable_code)]
        self.run_portable(src, out)
    }

    /// [`HFilter8::run`] for two rows.
    pub fn run2(&self, tier: Tier, src: [&[u8]; 2], out: [&mut [i16]; 2]) {
        let [s0, s1] = src;
        let [o0, o1] = out;
        assert!(s0.len().min(s1.len()) >= self.reach && o0.len().min(o1.len()) >= self.out_len());
        #[cfg(target_arch = "aarch64")]
        if let Some(l) = &self.lerp {
            // SAFETY: as in `run`.
            unsafe { neon::h8_lerp(l, [s0, s1], [o0, o1]) };
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            // SAFETY: as in `run`.
            unsafe {
                if std::arch::is_aarch64_feature_detected!("i8mm") {
                    match (&self.duos, self.doubled) {
                        (Some(d), true) => neon::h8_duo::<true>(d, [s0, s1], [o0, o1]),
                        (Some(d), false) => neon::h8_duo::<false>(d, [s0, s1], [o0, o1]),
                        _ => neon::h8_dot::<true, 2>(self, [s0, s1], [o0, o1]),
                    }
                } else {
                    neon::h8_dot::<false, 2>(self, [s0, s1], [o0, o1])
                }
            }
            return;
        }
        self.run(tier, s0, o0);
        self.run(tier, s1, o1);
    }

    /// Whether [`HFilter8::run_woven`] is the way to go on this CPU.
    pub fn weaves(&self, tier: Tier) -> bool {
        cfg!(target_arch = "x86_64") && tier >= Tier::Avx2 && self.pairs.is_some()
    }

    /// [`HFilter8::run`] for two rows whose results alternate in `out`, sample by sample,
    /// for [`v8_woven`] and [`v16_woven`]. Only where [`HFilter8::weaves`].
    pub fn run_woven(&self, tier: Tier, src: [&[u8]; 2], out: &mut [i16]) {
        let _ = tier;
        assert!(src[0].len().min(src[1].len()) >= self.reach && out.len() >= 2 * self.out_len());
        #[cfg(target_arch = "x86_64")]
        if let (Some(p), true) = (&self.pairs, tier >= Tier::Avx2) {
            // SAFETY: the assertion bounds the loads (`reach` covers them) and the stores,
            // 16 samples for every eight outputs; the CPU has AVX2.
            unsafe {
                match (p.n, p.near) {
                    (1, true) => x86::h8_woven::<1, true>(p, src, out),
                    (2, true) => x86::h8_woven::<2, true>(p, src, out),
                    (3, true) => x86::h8_woven::<3, true>(p, src, out),
                    (4, true) => x86::h8_woven::<4, true>(p, src, out),
                    (5, true) => x86::h8_woven::<5, true>(p, src, out),
                    (6, true) => x86::h8_woven::<6, true>(p, src, out),
                    (2, false) => x86::h8_woven::<2, false>(p, src, out),
                    (3, false) => x86::h8_woven::<3, false>(p, src, out),
                    (4, false) => x86::h8_woven::<4, false>(p, src, out),
                    (5, false) => x86::h8_woven::<5, false>(p, src, out),
                    (6, false) => x86::h8_woven::<6, false>(p, src, out),
                    _ => x86::h8_woven::<0, false>(p, src, out),
                }
            }
            return;
        }
        let mut rows = [vec![0i16; self.out_len()], vec![0i16; self.out_len()]];
        for (s, r) in src.iter().zip(&mut rows) {
            self.run(tier, s, r);
        }
        for ((o, a), b) in out.chunks_exact_mut(2).zip(&rows[0]).zip(&rows[1]) {
            (o[0], o[1]) = (*a, *b);
        }
    }

    fn run_portable(&self, src: &[u8], out: &mut [i16]) {
        let q = self.quads;
        for (b, (o, c)) in out.chunks_exact_mut(4).zip(self.coef.chunks_exact(16 * q)).enumerate() {
            let mut acc = [0i32; 4];
            for (qi, c) in c.chunks_exact(16).enumerate() {
                for (j, &cv) in c.iter().enumerate() {
                    let at = if self.wide {
                        self.base[4 * b + j / 4] as usize + j % 4
                    } else {
                        self.base[b] as usize + self.pick[b][j] as usize
                    };
                    acc[j / 4] += src[at + 4 * qi] as i32 * cv as i32;
                }
            }
            for (o, a) in o.iter_mut().zip(acc) {
                *o = (a >> 7).min(32767) as i16;
            }
        }
    }
}

/// Tables of [`h16`] for eight outputs at a time.
#[derive(Clone, Debug)]
pub struct HFilter16 {
    pub axis: Axis,
    /// Taps without the zeros all outputs have around them.
    used: usize,
    /// Per eight outputs: the first sample, and where the first of every output is from
    /// there (as indices of bytes).
    blocks: Vec<(u32, [u8; 16])>,
    /// Per eight outputs and tap: the weights.
    coef: Vec<[i16; 8]>,
    /// The same filter for AVX2, where the ratio allows it.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pairs: Option<Pairs16>,
}

/// [`Pairs`] for samples of 16 bits: the `n`th pairs of four outputs lie within eight
/// samples (reductions up to 2:1).
#[derive(Clone, Debug)]
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
struct Pairs16 {
    /// Pairs per output.
    n: usize,
    /// Per eight outputs: the first samples of its halves, and the bytes behind them of the
    /// first pairs.
    blocks: Vec<([u32; 2], [u8; 32])>,
    /// Weights: per block, per pair, two taps of each of the eight outputs.
    coef: Vec<[i16; 16]>,
}

impl Pairs16 {
    /// `None` where the ratio is too large. Covers whole groups of eight outputs only.
    fn new(a: &Axis) -> Option<Pairs16> {
        let (used, skip) = windows(a);
        let n = used.div_ceil(2);
        let mut p = Pairs16 { n, blocks: Vec::new(), coef: Vec::new() };
        let blocks = a.pos.chunks_exact(8).zip(a.coef.chunks_exact(8 * a.taps)).zip(skip.chunks_exact(8));
        for ((pos, coef), skip) in blocks {
            let row = |j: usize| &coef[j * a.taps..][..a.taps];
            let at: [u32; 8] = std::array::from_fn(|j| pos[j] + skip[j] as u32);
            let (lo, hi) = at.split_at(4);
            let first = [*lo.iter().min()?, *hi.iter().min()?];
            let mut pick = [0u8; 32];
            for (j, (o, v)) in pick.chunks_exact_mut(4).zip(at).enumerate() {
                let from = v - first[j / 4];
                if from > 6 {
                    return None;
                }
                o.iter_mut().zip(2 * from as u8..).for_each(|(o, b)| *o = b);
            }
            p.blocks.push((first, pick));
            for q in 0..n {
                let weight = |j: usize| row(j / 2).get(skip[j / 2] + 2 * q + j % 2).copied().unwrap_or(0);
                p.coef.push(std::array::from_fn(weight));
            }
        }
        Some(p)
    }
}

impl HFilter16 {
    pub fn new(axis: Axis) -> HFilter16 {
        let mut f = HFilter16 { used: 0, blocks: Vec::new(), coef: Vec::new(), pairs: None, axis };
        if cfg!(target_arch = "x86_64") && !f.axis.identity {
            f.pairs = Pairs16::new(&f.axis);
        }
        if !cfg!(target_arch = "aarch64") || f.axis.identity {
            return f;
        }
        let a = &f.axis;
        let (used, skip) = windows(a);
        let blocks = a.pos.chunks_exact(8).zip(a.coef.chunks_exact(8 * a.taps)).zip(skip.chunks_exact(8));
        for ((pos, coef), from) in blocks {
            // (first tap that counts, in the picture and among the weights)
            let at: [usize; 8] = std::array::from_fn(|i| pos[i] as usize + from[i]);
            let base = at.iter().copied().min().unwrap_or(0);
            if at.iter().any(|p| p - base > 7 + 8) {
                f.blocks.clear();
                return f;
            }
            f.blocks.push((base as u32, std::array::from_fn(|i| (2 * (at[i / 2] - base) + i % 2) as u8)));
            f.coef.extend((0..used).map(|k| std::array::from_fn(|i| coef[i * a.taps + from[i] + k])));
        }
        f.used = used;
        f
    }

    /// See [`h16`].
    pub fn run(&self, tier: Tier, src: &[i16], add: i32, shift: u32, out: &mut [i16]) {
        #[allow(unused_mut)]
        let mut done = 0;
        #[cfg(target_arch = "aarch64")]
        if !self.blocks.is_empty() {
            let whole = self.blocks.iter().take_while(|b| b.0 as usize + self.used + 15 <= src.len()).count();
            done = whole.min(out.len() / 8);
            // SAFETY: the samples of these blocks lie inside `src`, their outputs in `out`.
            unsafe { neon::h16_blocks(&self.blocks[..done], &self.coef, self.used, src, add, shift, out) };
            done *= 8;
        }
        #[cfg(target_arch = "x86_64")]
        if let (Some(p), true) = (&self.pairs, tier >= Tier::Avx2) {
            let inside = |b: &&([u32; 2], _)| b.0[0].max(b.0[1]) as usize + 2 * p.n + 6 <= src.len();
            done = p.blocks.iter().take_while(inside).count().min(out.len() / 8);
            // SAFETY: the samples of these blocks lie inside `src`, their outputs in `out`;
            // the CPU supports AVX2.
            unsafe {
                match p.n {
                    1 => x86::h16_pairs::<1>(p, done, src, add, shift, out),
                    2 => x86::h16_pairs::<2>(p, done, src, add, shift, out),
                    3 => x86::h16_pairs::<3>(p, done, src, add, shift, out),
                    4 => x86::h16_pairs::<4>(p, done, src, add, shift, out),
                    _ => x86::h16_pairs::<0>(p, done, src, add, shift, out),
                }
            }
            done *= 8;
        }
        h16(tier, &self.axis, done, src, add, shift, &mut out[done..]);
    }
}

/// Horizontal pass over samples of more than 8 bits (or RGB brought to luma and chroma):
/// the sums (and `add`) are shifted down by `shift`. `out` receives one sample per output of `a`
/// from number `from` on.
pub fn h16(tier: Tier, a: &Axis, from: usize, src: &[i16], add: i32, shift: u32, out: &mut [i16]) {
    let _ = tier;
    let a = (&a.pos[from..], &a.coef[from * a.taps..], a.taps);
    #[cfg(target_arch = "x86_64")]
    if tier >= Tier::Avx2 && a.2 % 4 == 0 && a.0.iter().all(|p| *p as usize + a.2 <= src.len()) {
        // SAFETY: the CPU supports AVX2; the taps of every output lie inside `src`.
        unsafe { x86::h16_avx2(a, src, add, shift, out) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if a.2 % 4 == 0 && a.0.iter().all(|p| *p as usize + a.2 <= src.len()) {
        // SAFETY: the taps of every output lie inside `src`.
        unsafe { neon::h16(a, src, add, shift, out) };
        return;
    }
    h16_portable(a, src, add, shift, out)
}

/// First samples, weights and their number per output.
type HTaps<'a> = (&'a [u32], &'a [i16], usize);

#[inline(always)]
fn h16_portable(a: HTaps<'_>, src: &[i16], add: i32, shift: u32, out: &mut [i16]) {
    #[inline(always)]
    fn fixed<const N: usize>(a: HTaps<'_>, src: &[i16], add: i32, shift: u32, out: &mut [i16]) {
        for ((o, &p), c) in out.iter_mut().zip(a.0).zip(a.1.chunks_exact(N)) {
            let c: &[i16; N] = c.try_into().unwrap();
            let s: &[i16; N] = src[p as usize..p as usize + N].try_into().unwrap();
            let mut v = add;
            for k in 0..N {
                v = v.wrapping_add(s[k] as i32 * c[k] as i32);
            }
            *o = (v >> shift).min(32767) as i16;
        }
    }
    match a.2 {
        1 => fixed::<1>(a, src, add, shift, out),
        4 => fixed::<4>(a, src, add, shift, out),
        8 => fixed::<8>(a, src, add, shift, out),
        12 => fixed::<12>(a, src, add, shift, out),
        16 => fixed::<16>(a, src, add, shift, out),
        n => {
            for ((o, &p), c) in out.iter_mut().zip(a.0).zip(a.1.chunks_exact(n)) {
                let s = &src[p as usize..p as usize + n];
                let v = s.iter().zip(c).fold(add, |v, (s, c)| v.wrapping_add(*s as i32 * *c as i32));
                *o = (v >> shift).min(32767) as i16;
            }
        }
    }
}

/// One tap of a vertical filter: a row of intermediate samples and its weight.
pub type VTap<'a> = (&'a [i16], i16);

/// A few entries without an allocation.
#[derive(Clone, Debug)]
pub struct List<T> {
    few: [T; 8],
    /// How many.
    n: usize,
    /// All of them, when they are more than eight.
    many: Vec<T>,
}

impl<T: Copy> List<T> {
    #[inline(always)]
    pub fn new(blank: T) -> List<T> {
        List { few: [blank; 8], n: 0, many: Vec::new() }
    }

    #[inline(always)]
    pub fn push(&mut self, v: T) {
        if let Some(o) = self.few.get_mut(self.n) {
            *o = v;
        } else {
            if self.n == self.few.len() {
                self.many.extend_from_slice(&self.few);
            }
            self.many.push(v);
        }
        self.n += 1;
    }

    #[inline(always)]
    fn collect(blank: T, items: impl Iterator<Item = T>) -> List<T> {
        let mut l = List::new(blank);
        items.for_each(|v| l.push(v));
        l
    }

    #[inline(always)]
    fn as_slice(&self) -> &[T] {
        if self.many.is_empty() {
            &self.few[..self.n]
        } else {
            &self.many
        }
    }
}

/// How many taps of a vertical filter are worth summing up as [`Rows::around`]. Two rows
/// need only the high halves of the products; more of them trade one product per sample
/// for a subtraction per tap. (x86 sums up pairs of rows at once, which is faster still.)
pub const MOST_AROUND: usize = match () {
    _ if !cfg!(target_arch = "aarch64") => 0,
    _ if cfg!(target_vendor = "apple") => 2,
    _ => 4,
};

/// The rows a row of output is made of, with their weights.
#[derive(Clone, Debug)]
pub enum Rows<'a> {
    Plain(List<VTap<'a>>),
    Woven(List<VPair<'a>>),
    /// Symmetric filters over samples of 14 bits: two rows that have the same weight.
    Folded(List<VFold<'a>>),
    /// One row and the weights (15 fractional bits) of the differences to it.
    Around(&'a [i16], List<VTap<'a>>),
}

impl<'a> Rows<'a> {
    #[inline(always)]
    pub fn plain(items: impl Iterator<Item = VTap<'a>>) -> Rows<'a> {
        Rows::Plain(List::collect((&[][..], 0), items))
    }

    #[inline(always)]
    pub fn woven(items: impl Iterator<Item = VPair<'a>>) -> Rows<'a> {
        Rows::Woven(List::collect((&[][..], [0; 2]), items))
    }

    pub fn folded(items: impl Iterator<Item = VFold<'a>>) -> Rows<'a> {
        Rows::Folded(List::collect((&[][..], &[][..], 0), items))
    }

    /// Rows with weights that add up to 4096, as what the others add to the one with most
    /// weight. No two rows may differ by more than 32767 anywhere, and the other weights
    /// must add up to less than one, whatever their signs; `None` if they do not.
    ///
    /// `sum (c_k s_k) >> 12 = s_0 + (sum (c_k (s_k - s_0)) >> 12)`, so one tap needs no
    /// product, and the high halves of the sums are all that is needed of them.
    pub fn around(rows: &List<VTap<'a>>) -> Option<Rows<'a>> {
        let rows = rows.as_slice();
        let mut at = 0;
        for (k, r) in rows.iter().enumerate() {
            if r.1 > rows[at].1 {
                at = k;
            }
        }
        let mut others = List::new((&[][..], 0));
        let mut total = 0;
        for (k, (r, c)) in rows.iter().enumerate() {
            if k != at {
                others.push((*r, c.wrapping_shl(3)));
                total += c.unsigned_abs() as u32;
            }
        }
        // (so twice the products add up to less than 2^31)
        Some(Rows::Around(rows.get(at)?.0, others)).filter(|_| total < 4096)
    }

    /// The same as plain rows.
    fn spread(center: &'a [i16], others: &List<VTap<'a>>) -> List<VTap<'a>> {
        let rest: i16 = others.as_slice().iter().map(|(_, c)| c >> 3).sum();
        let all = std::iter::once((center, 4096 - rest)).chain(others.as_slice().iter().map(|(r, c)| (*r, c >> 3)));
        List::collect((&[][..], 0), all)
    }

    /// The rows from sample `x` on.
    #[inline(always)]
    pub fn from(&self, x: usize) -> Rows<'a> {
        match self {
            Rows::Plain(l) => Rows::plain(l.as_slice().iter().map(|(r, c)| (&r[x..], *c))),
            Rows::Woven(l) => Rows::woven(l.as_slice().iter().map(|(r, c)| (&r[2 * x..], *c))),
            Rows::Folded(l) => Rows::folded(l.as_slice().iter().map(|(a, b, c)| (&a[x..], &b[x..], *c))),
            Rows::Around(r, l) => {
                Rows::Around(&r[x..], List::collect((&[][..], 0), l.as_slice().iter().map(|(r, c)| (&r[x..], *c))))
            }
        }
    }

    pub fn v8(&self, tier: Tier, dither: &[u8; 8], out: &mut [u8]) {
        match self {
            Rows::Plain(l) => v8(tier, l.as_slice(), dither, out),
            Rows::Woven(l) => v8_woven(tier, l.as_slice(), dither, out),
            Rows::Folded(l) => v8_folded(tier, l.as_slice(), dither, out),
            Rows::Around(r, l) => v8_around(tier, r, l.as_slice(), dither, out),
        }
    }

    /// [`v8_high`] or [`v8_high_woven`].
    pub fn v8_high(&self, tier: Tier, add: &[i16; 8], out: &mut [u8]) {
        match self {
            Rows::Plain(l) => v8_high(tier, l.as_slice(), add, out),
            Rows::Woven(l) => v8_high_woven(tier, l.as_slice(), add, out),
            Rows::Folded(l) => {
                let both = l.as_slice().iter().flat_map(|(a, b, c)| [(*a, *c), (*b, *c)]);
                v8_high(tier, List::collect((&[][..], 0), both).as_slice(), add, out)
            }
            Rows::Around(r, l) => v8_high(tier, Rows::spread(r, l).as_slice(), add, out),
        }
    }

    pub fn v16(&self, tier: Tier, round: i32, out: &mut [i16]) {
        match self {
            Rows::Plain(l) => v16(tier, l.as_slice(), round, out),
            Rows::Woven(l) => v16_woven(tier, l.as_slice(), round, out),
            Rows::Folded(l) => {
                let both: Vec<VTap<'_>> = l.as_slice().iter().flat_map(|(a, b, c)| [(*a, *c), (*b, *c)]).collect();
                v16(tier, &both, round, out)
            }
            Rows::Around(r, l) => v16(tier, Rows::spread(r, l).as_slice(), round, out),
        }
    }

    /// [`v_deep`]; only for rows as they are.
    pub fn v_deep(&self, tier: Tier, bits: u32, out: &mut [u16]) {
        let (many, few);
        let taps = match self {
            Rows::Plain(l) => l.as_slice(),
            Rows::Folded(l) => {
                many = l.as_slice().iter().flat_map(|(a, b, c)| [(*a, *c), (*b, *c)]).collect::<Vec<_>>();
                &many[..]
            }
            Rows::Around(r, l) => {
                few = Rows::spread(r, l);
                few.as_slice()
            }
            Rows::Woven(_) => {
                let mut v = [0i32; 256];
                for (x, out) in out.chunks_mut(256).enumerate() {
                    self.from(256 * x).v32(tier, 1 << (26 - bits), 27 - bits, &mut v[..out.len()]);
                    out.iter_mut().zip(&v).for_each(|(o, v)| *o = (*v).clamp(0, (1 << bits) - 1) as u16);
                }
                return;
            }
        };
        v_deep(tier, taps, bits, out)
    }

    pub fn v32(&self, tier: Tier, round: i32, shift: u32, out: &mut [i32]) {
        match self {
            Rows::Plain(l) => v32(tier, l.as_slice(), round, shift, out),
            Rows::Woven(l) => v32_woven(tier, l.as_slice(), round, shift, out),
            Rows::Folded(l) => {
                let both: Vec<VTap<'_>> = l.as_slice().iter().flat_map(|(a, b, c)| [(*a, *c), (*b, *c)]).collect();
                v32(tier, &both, round, shift, out)
            }
            Rows::Around(r, l) => v32(tier, Rows::spread(r, l).as_slice(), round, shift, out),
        }
    }
}

/// Vertical pass to 8 bits: `(sum + (dither[x & 7] << 12)) >> 19`, clipped. The plain
/// rounding is a dither of 64 everywhere.
pub fn v8(tier: Tier, taps: &[VTap<'_>], dither: &[u8; 8], out: &mut [u8]) {
    let n = out.len();
    assert!(!taps.is_empty() && taps.iter().all(|t| t.0.len() >= n));
    let _ = tier;
    #[cfg(target_arch = "aarch64")]
    if n >= 16 {
        // SAFETY: every row holds the `n >= 16` samples that are read (checked above).
        unsafe { neon::v8(taps, dither, out) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if n >= 16 && tier >= Tier::Ssse3 {
        // SAFETY: every row holds `n >= 16` samples and the CPU supports `tier`.
        unsafe {
            if tier >= Tier::Avx2 && n >= 32 {
                x86::v8_avx2(taps, dither, out)
            } else {
                x86::v8_ssse3(taps, dither, out)
            }
        }
        return;
    }
    v8_portable(taps, dither, out)
}

fn v8_portable(taps: &[VTap<'_>], dither: &[u8; 8], out: &mut [u8]) {
    for (x, o) in out.iter_mut().enumerate() {
        let mut v = (dither[x & 7] as i32) << 12;
        for (r, c) in taps {
            v += r[x] as i32 * *c as i32;
        }
        *o = (v >> 19).clamp(0, 255) as u8;
    }
}

/// Vertical pass to 8 bits as swscale's x86 kernels do it: only the high halves of the
/// products are summed up, `(sum ((row * weight) >> 16) + add[x & 7]) >> 3`, clipped.
pub fn v8_high(tier: Tier, taps: &[VTap<'_>], add: &[i16; 8], out: &mut [u8]) {
    let n = out.len();
    assert!(!taps.is_empty() && taps.iter().all(|t| t.0.len() >= n));
    let _ = tier;
    #[cfg(target_arch = "x86_64")]
    let done = match tier {
        // SAFETY: every row holds `n` samples (checked above) and the CPU supports `tier`.
        Tier::Avx2 => unsafe { x86::v8_high_avx2(taps, add, out) },
        Tier::Scalar => 0,
        // SAFETY: as above; SSE2 is part of the x86-64 baseline.
        _ => unsafe { x86::v8_high_sse2(taps, add, out) },
    };
    #[cfg(not(target_arch = "x86_64"))]
    let done = 0;
    for (x, o) in out.iter_mut().enumerate().skip(done) {
        let v = taps.iter().fold(add[x & 7] as i32, |v, (r, c)| v + ((r[x] as i32 * *c as i32) >> 16));
        *o = (v >> 3).clamp(0, 255) as u8;
    }
}

/// [`v8_high`] for rows that come in pairs. The rows hold samples for a multiple of 32
/// outputs.
pub fn v8_high_woven(tier: Tier, taps: &[VPair<'_>], add: &[i16; 8], out: &mut [u8]) {
    let n = out.len();
    assert!(!taps.is_empty() && taps.iter().all(|t| t.0.len() >= 2 * n.next_multiple_of(32)));
    let _ = tier;
    #[cfg(target_arch = "x86_64")]
    if tier >= Tier::Avx2 {
        // SAFETY: the rows hold what is read (checked above) and the CPU has AVX2.
        unsafe { x86::v8_high_woven(taps, add, out) };
        return;
    }
    for (x, o) in out.iter_mut().enumerate() {
        let v = taps.iter().fold(add[x & 7] as i32, |v, (r, c)| {
            v + ((r[2 * x] as i32 * c[0] as i32) >> 16) + ((r[2 * x + 1] as i32 * c[1] as i32) >> 16)
        });
        *o = (v >> 3).clamp(0, 255) as u8;
    }
}

/// [`v8`] for [`Rows::Around`].
fn v8_around(tier: Tier, center: &[i16], others: &[VTap<'_>], dither: &[u8; 8], out: &mut [u8]) {
    let n = out.len();
    assert!(center.len() >= n && others.iter().all(|t| t.0.len() >= n));
    let _ = tier;
    #[cfg(target_arch = "aarch64")]
    // SAFETY: every row holds the samples that are read (checked above).
    let done = unsafe { neon::v8_around(center, others, dither, out) };
    #[cfg(not(target_arch = "aarch64"))]
    let done = 0;
    for (x, o) in out.iter_mut().enumerate().skip(done) {
        let c = center[x] as i32;
        let more = others.iter().fold(0, |v, (r, w)| v + (r[x] as i32 - c) * *w as i32);
        *o = ((c + (more >> 15) + dither[x & 7] as i32) >> 7).clamp(0, 255) as u8;
    }
}

/// Two taps of a vertical filter with one weight. The samples have 14 bits, so that the
/// sum of two fits 16.
pub type VFold<'a> = (&'a [i16], &'a [i16], i16);

/// [`v8`] for a symmetric filter.
pub fn v8_folded(tier: Tier, taps: &[VFold<'_>], dither: &[u8; 8], out: &mut [u8]) {
    let n = out.len();
    assert!(!taps.is_empty() && taps.iter().all(|t| t.0.len().min(t.1.len()) >= n));
    let _ = tier;
    #[cfg(target_arch = "aarch64")]
    // SAFETY: every row holds the samples that are read (checked above).
    let done = unsafe { neon::v8_folded(taps, dither, out) };
    #[cfg(target_arch = "x86_64")]
    let done = if tier >= Tier::Avx2 {
        // SAFETY: as above, and the CPU has AVX2.
        unsafe { x86::v8_folded(taps, dither, out) }
    } else {
        0
    };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let done = 0;
    for (x, o) in out.iter_mut().enumerate().skip(done) {
        let v =
            taps.iter().fold((dither[x & 7] as i32) << 12, |v, (a, b, c)| v + (a[x] as i32 + b[x] as i32) * *c as i32);
        *o = (v >> 19).clamp(0, 255) as u8;
    }
}

/// Two taps of a vertical filter: two rows whose samples alternate, and their weights.
pub type VPair<'a> = (&'a [i16], [i16; 2]);

/// [`v8`] for rows that come in pairs. The rows hold samples for a multiple of 32 outputs.
pub fn v8_woven(tier: Tier, taps: &[VPair<'_>], dither: &[u8; 8], out: &mut [u8]) {
    let n = out.len();
    assert!(!taps.is_empty() && taps.iter().all(|t| t.0.len() >= 2 * n.next_multiple_of(32)));
    let _ = tier;
    #[cfg(target_arch = "x86_64")]
    if tier >= Tier::Avx2 {
        // SAFETY: the rows hold what is read (checked above) and the CPU has AVX2.
        unsafe { x86::v8_woven(taps, dither, out) };
        return;
    }
    for (x, o) in out.iter_mut().enumerate() {
        let v = taps.iter().fold((dither[x & 7] as i32) << 12, |v, (r, c)| {
            v + r[2 * x] as i32 * c[0] as i32 + r[2 * x + 1] as i32 * c[1] as i32
        });
        *o = (v >> 19).clamp(0, 255) as u8;
    }
}

/// [`v16`] for rows that come in pairs. The rows hold samples for a multiple of 16 outputs.
pub fn v16_woven(tier: Tier, taps: &[VPair<'_>], round: i32, out: &mut [i16]) {
    let n = out.len();
    assert!(!taps.is_empty() && taps.iter().all(|t| t.0.len() >= 2 * n.next_multiple_of(16)));
    let _ = tier;
    #[cfg(target_arch = "x86_64")]
    if tier >= Tier::Avx2 {
        // SAFETY: the rows hold what is read (checked above) and the CPU has AVX2.
        unsafe { x86::v16_woven(taps, round, out) };
        return;
    }
    for (x, o) in out.iter_mut().enumerate() {
        let v =
            taps.iter().fold(round, |v, (r, c)| v + r[2 * x] as i32 * c[0] as i32 + r[2 * x + 1] as i32 * c[1] as i32);
        *o = (v >> 19) as i16;
    }
}

/// [`v32`] for rows that come in pairs. The rows hold samples for a multiple of 8 outputs.
pub fn v32_woven(tier: Tier, taps: &[VPair<'_>], round: i32, shift: u32, out: &mut [i32]) {
    let n = out.len();
    assert!(!taps.is_empty() && taps.iter().all(|t| t.0.len() >= 2 * n.next_multiple_of(8)));
    let _ = tier;
    #[cfg(target_arch = "x86_64")]
    if tier >= Tier::Avx2 {
        // SAFETY: the rows hold what is read (checked above) and the CPU has AVX2.
        unsafe { x86::v32_woven(taps, round, shift, out) };
        return;
    }
    for (x, o) in out.iter_mut().enumerate() {
        let v =
            taps.iter().fold(round, |v, (r, c)| v + r[2 * x] as i32 * c[0] as i32 + r[2 * x + 1] as i32 * c[1] as i32);
        *o = v >> shift;
    }
}

/// Vertical pass to 16 bits: `(sum + round) >> 19`, which fits without clipping.
pub fn v16(tier: Tier, taps: &[VTap<'_>], round: i32, out: &mut [i16]) {
    let n = out.len();
    assert!(!taps.is_empty() && taps.iter().all(|t| t.0.len() >= n));
    let _ = tier;
    #[cfg(target_arch = "aarch64")]
    // SAFETY: every row holds the samples that are read (checked above).
    let done = unsafe { neon::v16(taps, round, out) };
    #[cfg(target_arch = "x86_64")]
    let done = if tier >= Tier::Avx2 {
        // SAFETY: as above, and the CPU supports AVX2.
        unsafe { x86::v16_avx2(taps, round, out) }
    } else {
        0
    };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let done = 0;
    v16_portable(taps, round, out, done)
}

#[inline(always)]
fn v16_portable(taps: &[VTap<'_>], round: i32, out: &mut [i16], from: usize) {
    let n = out.len();
    let mut acc = [0i32; 64];
    let mut x = from;
    while x < n {
        let len = (n - x).min(64);
        acc[..len].fill(round);
        for (r, c) in taps {
            for (a, s) in acc[..len].iter_mut().zip(&r[x..x + len]) {
                *a += *s as i32 * *c as i32;
            }
        }
        for (o, a) in out[x..x + len].iter_mut().zip(&acc) {
            *o = (a >> 19) as i16;
        }
        x += len;
    }
}

/// Vertical pass to 32-bit values: `(sum + round) >> shift`, not clipped.
pub fn v32(tier: Tier, taps: &[VTap<'_>], round: i32, shift: u32, out: &mut [i32]) {
    let _ = tier;
    #[cfg(target_arch = "x86_64")]
    if tier >= Tier::Avx2 {
        // SAFETY: the CPU supports AVX2; the code is the portable one.
        unsafe { x86::v32_avx2(taps, round, shift, out) };
        return;
    }
    v32_portable(taps, round, shift, out)
}

#[inline(always)]
fn v32_portable(taps: &[VTap<'_>], round: i32, shift: u32, out: &mut [i32]) {
    let n = out.len();
    // blocks that stay in registers or the first level cache
    let mut x = 0;
    while x < n {
        let len = (n - x).min(256);
        let o = &mut out[x..x + len];
        o.fill(round);
        let mut k = 0;
        while k + 2 <= taps.len() {
            let ((r0, c0), (r1, c1)) = (taps[k], taps[k + 1]);
            for ((o, a), b) in o.iter_mut().zip(&r0[x..x + len]).zip(&r1[x..x + len]) {
                *o += *a as i32 * c0 as i32 + *b as i32 * c1 as i32;
            }
            k += 2;
        }
        if let Some((r, c)) = taps.get(k) {
            for (o, a) in o.iter_mut().zip(&r[x..x + len]) {
                *o += *a as i32 * *c as i32;
            }
        }
        for o in o.iter_mut() {
            *o >>= shift;
        }
        x += len;
    }
}

/// Vertical pass to samples of 10 or 12 (or any number from 9 to 14) bits, rounded.
pub fn v_deep(tier: Tier, taps: &[VTap<'_>], bits: u32, out: &mut [u16]) {
    let _ = tier;
    let n = out.len();
    assert!(taps.iter().all(|(r, _)| r.len() >= n));
    #[allow(unused_mut)] // (it stays on processors without an implementation of its own)
    let mut done = 0;
    #[cfg(target_arch = "x86_64")]
    if tier >= Tier::Avx2 {
        // SAFETY: the CPU supports AVX2, every row has as many samples as `out`.
        done = unsafe { x86::v_deep_avx2(taps, bits, out) };
    }
    #[cfg(target_arch = "aarch64")]
    if bits == 10 || bits == 12 {
        // SAFETY: every row has as many samples as `out`.
        done = unsafe {
            match bits {
                10 => neon::v_deep::<17, 5>(taps, 1023, out),
                _ => neon::v_deep::<15, 3>(taps, 4095, out),
            }
        };
    }
    for (x, o) in out.iter_mut().enumerate().skip(done) {
        let sum = taps.iter().fold(1i32 << (26 - bits), |s, (r, c)| s + r[x] as i32 * *c as i32);
        *o = (sum >> (27 - bits)).clamp(0, (1 << bits) - 1) as u16;
    }
}

/// Constants of a conversion of pixels that share their chroma in pairs to RGB: a ramp
/// `i + ((i * frac + add) >> 16)` entered at the luma plus an offset for the chroma.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(not(any(target_arch = "aarch64", target_arch = "x86_64")), allow(dead_code))]
pub struct Ramp {
    /// Fraction of the step (its whole part is 1).
    frac: i16,
    add: i32,
    /// Offsets per chroma code (V→R, U→G, V→G, U→B), 16.16.
    shift: [i32; 4],
    /// `shift` as a whole number and the rest (at most one half), and the constant part of
    /// the offsets, times 128.
    whole: [i16; 4],
    rest: [i16; 4],
    base: [i16; 4],
    /// Weight and addend of a ramp with a single 16-bit product and 6 fraction bits that
    /// gives the same results after clipping, for any `i`.
    quick: Option<(i16, i16)>,
}

impl Ramp {
    pub fn new(frac: i16, add: i32, shift: [i32; 4]) -> Ramp {
        let whole = shift.map(|s| (s + 32768) >> 16);
        Ramp {
            frac,
            add,
            shift,
            whole: whole.map(|w| w as i16),
            rest: std::array::from_fn(|i| (shift[i] - (whole[i] << 16)).min(32767) as i16),
            base: shift.map(|s| (-(s >> 9) * 128) as i16),
            quick: Ramp::find(frac as i32, add).filter(|_| whole.iter().all(|w| (-2..=2).contains(w))),
        }
    }

    /// The ramp that is exactly 0 at `black`, as swscale has it for one byte per pixel.
    pub fn unshifted(&self, black: i32) -> Ramp {
        Ramp::new(self.frac, 32768 - black * (65536 + self.frac as i32), self.shift)
    }

    /// The result of the ramp at `i`.
    #[inline(always)]
    fn at(i: i32, frac: i32, add: i32) -> i32 {
        (i + ((i * frac + add) >> 16)).clamp(0, 255)
    }

    /// `i * 128`, saturated, times `mul`: the rounded high half.
    #[inline(always)]
    fn product(i: i32, mul: i32) -> i32 {
        ((i * 128).clamp(-32768, 32767) * mul + (1 << 14)) >> 15
    }

    fn find(frac: i32, add: i32) -> Option<(i16, i16)> {
        let exact = (65536 + frac) / 4;
        (exact - 2..=exact + 3).filter(|m| (1..32768).contains(m)).find_map(|m| {
            // (the product does not change any more from 256 on in either direction)
            let (mut lo, mut hi) = (i16::MIN as i32, i16::MAX as i32 - 32767 * m / 32768 - 1);
            for i in -300..=300 {
                let (v, want) = (Ramp::product(i, m), Ramp::at(i, frac, add));
                if want > 0 {
                    lo = lo.max(64 * want - v);
                }
                if want < 255 {
                    hi = hi.min(64 * want + 63 - v);
                }
            }
            // both ends stay clipped for the values not looked at
            let ends = Ramp::at(-300, frac, add) == 0 && Ramp::at(300, frac, add) == 255;
            (lo <= hi && ends && lo > -10000).then_some((m as i16, lo as i16))
        })
    }
}

/// `y.len()` pixels to R, G and B; `u` and `v` hold one sample per two pixels.
pub fn ramp(k: &Ramp, y: &[i16], u: &[u8], v: &[u8], rgb: [&mut [u8]; 3]) {
    let [r, g, b] = rgb;
    let n = y.len();
    assert!(r.len() >= n && g.len() >= n && b.len() >= n && u.len() >= n.div_ceil(2) && v.len() >= n.div_ceil(2));
    #[cfg(target_arch = "aarch64")]
    // SAFETY: all slices hold the samples of the whole groups of 16 pixels.
    let done = match k.quick {
        Some(q) => unsafe { neon::ramp(k, q, y, u, v, [r.as_mut_ptr(), g.as_mut_ptr(), b.as_mut_ptr()]) },
        None => 0,
    };
    #[cfg(target_arch = "x86_64")]
    let done = match k.quick {
        // SAFETY: as above, and the CPU supports AVX2.
        Some(q) if crate::cpu::tier() >= Tier::Avx2 => unsafe {
            x86::ramp(k, q, y, u, v, [r.as_mut_ptr(), g.as_mut_ptr(), b.as_mut_ptr()])
        },
        _ => 0,
    };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let done = 0;
    let offset = |c: u8, i: usize| (((c as i32 * k.shift[i]) >> 16) - (k.shift[i] >> 9)) as i16;
    let at = |l: i16, o: i16| Ramp::at((l + o) as i32, k.frac as i32, k.add) as u8;
    for x in done..n {
        let (u, v) = (u[x / 2], v[x / 2]);
        r[x] = at(y[x], offset(v, 0));
        g[x] = at(y[x], offset(u, 1) + offset(v, 2));
        b[x] = at(y[x], offset(u, 3));
    }
}

/// Weights of R, G and B, and what is added before the sum is shifted.
#[derive(Clone, Copy, Debug)]
pub struct Weights {
    pub w: [i16; 3],
    pub add: i32,
}

/// Luma or chroma of packed pixels of `N` bytes, `at` the offsets of R, G and B:
/// `(sum + add) >> 9`, or with `half` for two pixels at a time
/// `(sums + 2 add) >> 10`.
pub fn weigh<const N: usize>(px: &[u8], at: [usize; 3], k: Weights, half: bool, out: &mut [i16]) {
    let pixels = px.len() / N;
    assert!(out.len() <= if half { pixels.div_ceil(2) } else { pixels });
    let at = at.map(|a| a.min(N - 1));
    #[cfg(target_arch = "aarch64")]
    // SAFETY: groups of 16 pixels that lie inside `px`, whose results lie inside `out`.
    let done = unsafe { neon::weigh::<N>(px, at, k, half, out) };
    #[cfg(target_arch = "x86_64")]
    let done = if (N == 3 || N == 4) && crate::cpu::tier() >= Tier::Avx2 {
        // SAFETY: the CPU supports AVX2; `px` and `out` bound the loop.
        unsafe { x86::weigh::<N>(px, at, k, half, out) }
    } else {
        0
    };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let done = 0;
    let [r, g, b] = at;
    let w = k.w.map(|w| w as i32);
    if !half {
        for (o, p) in out[done..].iter_mut().zip(px[done * N..].chunks_exact(N)) {
            *o = ((p[r] as i32 * w[0] + p[g] as i32 * w[1] + p[b] as i32 * w[2] + k.add) >> 9) as i16;
        }
        return;
    }
    for (o, p) in out[done..].iter_mut().zip(px[2 * done * N..].chunks(2 * N)) {
        let q = &p[p.len() - N..];
        let c = |i: usize| p[i] as i32 + q[i] as i32;
        *o = ((c(r) * w[0] + c(g) * w[1] + c(b) * w[2] + 2 * k.add) >> 10) as i16;
    }
}

/// [`weigh`] and the rounding to 8 bits at once, for components that are neither scaled
/// nor halved: `((sum + add >> 9) + 32) >> 6`, clipped.
pub fn weigh8<const N: usize>(tier: Tier, px: &[u8], at: [usize; 3], k: Weights, out: &mut [u8]) {
    let n = out.len();
    assert!(px.len() >= n * N && at.iter().all(|a| *a < N));
    let add = k.add + (32 << 9);
    let _ = tier;
    #[allow(unused_mut)]
    let mut done = 0;
    #[cfg(target_arch = "aarch64")]
    if N == 3 || N == 4 {
        // SAFETY: `px` holds `n` pixels (checked above).
        done = unsafe { neon::weigh8::<N>(px, at, k.w, add, out) };
    }
    #[cfg(target_arch = "x86_64")]
    if (N == 3 || N == 4) && tier >= Tier::Avx2 {
        // SAFETY: as above, and the CPU has AVX2.
        done = unsafe { x86::weigh8::<N>(px, at, k.w, add, out) };
    }
    let w = k.w.map(|w| w as i32);
    for (o, p) in out[done..].iter_mut().zip(px[done * N..].chunks_exact(N)) {
        let s = p[at[0]] as i32 * w[0] + p[at[1]] as i32 * w[1] + p[at[2]] as i32 * w[2];
        *o = ((s + add) >> 15).clamp(0, 255) as u8;
    }
}

/// [`weigh`] for two components (with the same `add`) of pairs of pixels.
pub fn weigh_pair<const N: usize>(tier: Tier, px: &[u8], at: [usize; 3], k: [Weights; 2], out: [&mut [i16]; 2]) {
    let [u, v] = out;
    let n = u.len().min(v.len());
    assert!(px.len() / N >= 2 * n && at.iter().all(|a| *a < N));
    let _ = tier;
    #[allow(unused_mut)]
    let mut done = 0;
    #[cfg(target_arch = "aarch64")]
    if N == 3 || N == 4 {
        // SAFETY: `px` holds `2 n` pixels (checked above).
        done = unsafe { neon::weigh_pair::<N>(px, at, &k, [&mut u[..n], &mut v[..n]]) };
    }
    #[cfg(target_arch = "x86_64")]
    if (N == 3 || N == 4) && tier >= Tier::Avx2 {
        // SAFETY: as above, and the CPU has AVX2.
        done = unsafe { x86::weigh_pair::<N>(px, at, &k, [&mut u[..n], &mut v[..n]]) };
    }
    for (o, k) in [u, v].into_iter().zip(k) {
        weigh::<N>(&px[2 * done * N..2 * n * N], at, k, true, &mut o[done..n]);
    }
}

/// Interleave rows of components into pixels of 3 or 4 bytes.
pub fn interleave<const N: usize>(parts: [&[u8]; N], out: &mut [u8]) {
    let n = parts.iter().map(|p| p.len()).min().unwrap_or(0).min(out.len() / N);
    #[cfg(target_arch = "aarch64")]
    // SAFETY: groups of 16 pixels that lie inside every part and inside `out`.
    let done = unsafe { neon::interleave::<N>(&parts, n, out.as_mut_ptr()) };
    #[cfg(target_arch = "x86_64")]
    let done = match crate::cpu::tier() {
        _ if N != 3 && N != 4 => 0,
        // SAFETY: as above, and the CPU supports AVX2.
        Tier::Avx2 if n >= 32 => unsafe { x86::interleave_avx2::<N>(&parts, n, out.as_mut_ptr()) },
        // SAFETY: as above, and the CPU supports SSSE3.
        t if t >= Tier::Ssse3 => unsafe { x86::interleave::<N>(&parts, n, out.as_mut_ptr()) },
        _ => 0,
    };
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let done = 0;
    for (x, o) in out.chunks_exact_mut(N).enumerate().take(n).skip(done) {
        for (o, p) in o.iter_mut().zip(&parts) {
            *o = p[x];
        }
    }
}

/// `min((v * mul + add) >> 14, 32767)`: from one sample range to the other.
pub fn change_range(row: &mut [i16], mul: i32, add: i32) {
    for v in row {
        *v = ((*v as i32 * mul + add) >> 14).min(32767) as i16;
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::{Duos, HFilter8, Lerp, Ramp, VFold, VTap, Weights};
    use core::arch::aarch64::*;
    use core::arch::asm;

    /// `acc + dot(a, b)` over groups of four bytes, `b` signed: `USDOT` with `a` unsigned
    /// (`MIXED`), else `SDOT` with `a` signed.
    #[inline(always)]
    unsafe fn dot<const MIXED: bool>(mut acc: int32x4_t, a: uint8x16_t, b: int8x16_t) -> int32x4_t {
        if MIXED {
            asm!(
                ".arch_extension i8mm",
                "usdot {0:v}.4s, {1:v}.16b, {2:v}.16b",
                inout(vreg) acc, in(vreg) a, in(vreg) b,
                options(pure, nomem, nostack, preserves_flags)
            );
        } else {
            asm!(
                ".arch_extension dotprod",
                "sdot {0:v}.4s, {1:v}.16b, {2:v}.16b",
                inout(vreg) acc, in(vreg) a, in(vreg) b,
                options(pure, nomem, nostack, preserves_flags)
            );
        }
        acc
    }

    /// `acc` plus the matrix product of `a` (two rows of eight unsigned bytes) and `b` (two
    /// columns of eight signed ones).
    #[inline(always)]
    unsafe fn matrix(mut acc: int32x4_t, a: uint8x16_t, b: int8x16_t) -> int32x4_t {
        asm!(
            ".arch_extension i8mm",
            "usmmla {0:v}.4s, {1:v}.16b, {2:v}.16b",
            inout(vreg) acc, in(vreg) a, in(vreg) b,
            options(pure, nomem, nostack, preserves_flags)
        );
        acc
    }

    /// `v * 256`. (With `TWICE`, see `doubled`, by shuffles.)
    #[inline(always)]
    unsafe fn shift_up<const TWICE: bool>(v: int32x4_t) -> int32x4_t {
        if TWICE {
            const UP: [u8; 16] = [255, 0, 1, 2, 255, 4, 5, 6, 255, 8, 9, 10, 255, 12, 13, 14];
            vreinterpretq_s32_u8(vqtbl1q_u8(vreinterpretq_u8_s32(v), vld1q_u8(UP.as_ptr())))
        } else {
            vshlq_n_s32::<8>(v)
        }
    }

    /// The sums without their surplus bits, saturated to 32767 (they cannot fall below
    /// -32768).
    #[inline(always)]
    unsafe fn settle<const TWICE: bool>(a: int32x4_t, b: int32x4_t) -> int16x8_t {
        if TWICE {
            const MIDDLE: [u8; 16] = [1, 2, 5, 6, 9, 10, 13, 14, 17, 18, 21, 22, 25, 26, 29, 30];
            let v = uint8x16x2_t(vreinterpretq_u8_s32(a), vreinterpretq_u8_s32(b));
            let v = vreinterpretq_s16_u8(vqtbl2q_u8(v, vld1q_u8(MIDDLE.as_ptr())));
            let off = vdupq_n_s16(1 << 14);
            vqaddq_s16(vsubq_s16(v, off), off)
        } else {
            vqshrn_high_n_s32::<7>(vqshrn_n_s32::<7>(a), b)
        }
    }

    /// See [`HFilter8::doubled`] for `TWICE`.
    ///
    /// # Safety
    /// The rows hold `f.reach()` samples, `out` a sample per output of the tables; the CPU
    /// must have the matrix extension (i8mm).
    pub unsafe fn h8_duo<const TWICE: bool>(f: &Duos, src: [&[u8]; 2], out: [&mut [i16]; 2]) {
        let (src, out) = (src.map(|s| s.as_ptr()), out.map(|o| o.as_mut_ptr()));
        match f.n {
            1 => duo::<1, TWICE>(f, src, out),
            2 => duo::<2, TWICE>(f, src, out),
            _ => duo::<3, TWICE>(f, src, out),
        }
    }

    #[inline(always)]
    unsafe fn duo<const N: usize, const TWICE: bool>(f: &Duos, [s0, s1]: [*const u8; 2], [o0, o1]: [*mut i16; 2]) {
        let mut cp = f.coef.as_ptr() as *const i8;
        for (i, base) in f.base.chunks_exact(4).enumerate() {
            let mut v = [vdupq_n_s32(0); 4];
            for (v, base) in v.iter_mut().zip(base) {
                let at = |k: usize| *base as usize + 8 * k;
                let mut s = [vdupq_n_u8(0); N];
                for k in (0..N - N % 2).step_by(2) {
                    let (a, b) = (vld1q_u8(s0.add(at(k))), vld1q_u8(s1.add(at(k))));
                    let (a, b) = (vreinterpretq_u64_u8(a), vreinterpretq_u64_u8(b));
                    s[k] = vreinterpretq_u8_u64(vzip1q_u64(a, b));
                    s[k + 1] = vreinterpretq_u8_u64(vzip2q_u64(a, b));
                }
                if N % 2 == 1 {
                    s[N - 1] = vcombine_u8(vld1_u8(s0.add(at(N - 1))), vld1_u8(s1.add(at(N - 1))));
                }
                for (k, s) in s.iter().enumerate() {
                    *v = matrix(*v, *s, vld1q_s8(cp.add(32 * k)));
                }
                *v = shift_up::<TWICE>(*v);
                for (k, s) in s.iter().enumerate() {
                    *v = matrix(*v, *s, vld1q_s8(cp.add(32 * k + 16)));
                }
                cp = cp.add(32 * N);
            }
            // both outputs of the first row, then of the second
            let a = vreinterpretq_s32_s16(settle::<TWICE>(v[0], v[1]));
            let b = vreinterpretq_s32_s16(settle::<TWICE>(v[2], v[3]));
            vst1q_s16(o0.add(8 * i), vreinterpretq_s16_s32(vuzp1q_s32(a, b)));
            vst1q_s16(o1.add(8 * i), vreinterpretq_s16_s32(vuzp2q_s32(a, b)));
        }
    }

    /// What is added to the high sums before the low ones: without mixed-sign products the
    /// samples enter as `s - 128`.
    #[inline(always)]
    unsafe fn carry<const MIXED: bool, const TWICE: bool>(hi: int32x4_t, bias: *const i32) -> int32x4_t {
        if MIXED {
            shift_up::<TWICE>(hi)
        } else {
            vshlq_n_s32::<7>(vaddq_s32(vaddq_s32(hi, hi), vld1q_s32(bias)))
        }
    }

    #[inline(always)]
    unsafe fn signed<const MIXED: bool>(v: uint8x16_t) -> uint8x16_t {
        if MIXED {
            v
        } else {
            veorq_u8(v, vdupq_n_u8(0x80))
        }
    }

    /// The loop for a number of taps known at compile time, over `R` rows at once (which
    /// share the loads of the tables). `ONCE`: 16 source bytes hold all taps of a block.
    #[inline(always)]
    unsafe fn near<const Q: usize, const ONCE: bool, const MIXED: bool, const TWICE: bool, const R: usize>(
        f: &HFilter8,
        src: [*const u8; R],
        out: [*mut i16; R],
    ) {
        let cp = f.split.as_ptr() as *const i8;
        let four = vdupq_n_u8(4);
        let block = |b: usize| -> [int32x4_t; R] {
            let at = *f.base.as_ptr().add(b) as usize;
            let cp = cp.add(32 * Q * b);
            let mut idx = [vld1q_u8(f.pick.as_ptr().add(b) as *const u8); Q];
            if ONCE {
                for q in 1..Q {
                    idx[q] = vaddq_u8(idx[q - 1], four);
                }
            }
            let bias = f.bias.as_ptr().add(4 * b);
            let mut sums = [vdupq_n_s32(0); R];
            for r in 0..R {
                let mut v = signed::<MIXED>(vld1q_u8(src[r].add(at)));
                let mut t = [v; Q];
                for q in 0..Q {
                    if q > 0 && !ONCE {
                        v = signed::<MIXED>(vld1q_u8(src[r].add(at + 4 * q)));
                    }
                    t[q] = vqtbl1q_u8(v, idx[q]);
                    sums[r] = dot::<MIXED>(sums[r], t[q], vld1q_s8(cp.add(32 * q)));
                }
                sums[r] = carry::<MIXED, TWICE>(sums[r], bias);
                for (q, t) in t.iter().enumerate() {
                    sums[r] = dot::<MIXED>(sums[r], *t, vld1q_s8(cp.add(32 * q + 16)));
                }
            }
            sums
        };
        // (the number of blocks is even)
        for b in (0..f.base.len()).step_by(2) {
            let (lo, hi) = (block(b), block(b + 1));
            for r in 0..R {
                vst1q_s16(out[r].add(4 * b), settle::<TWICE>(lo[r], hi[r]));
            }
        }
    }

    unsafe fn any<const MIXED: bool, const TWICE: bool>(f: &HFilter8, src: *const u8, out: *mut i16) {
        let block = |b: usize| -> int32x4_t {
            let mut hi = vdupq_n_s32(0);
            let mut lo = vdupq_n_s32(0);
            for (q, c) in f.split[b * f.quads..][..f.quads].iter().enumerate() {
                let v = if f.wide {
                    gather(src, f.base.as_ptr().add(4 * b), q)
                } else {
                    vqtbl1q_u8(vld1q_u8(src.add(f.base[b] as usize + 4 * q)), vld1q_u8(f.pick[b].as_ptr()))
                };
                let v = signed::<MIXED>(v);
                hi = dot::<MIXED>(hi, v, vld1q_s8(c.as_ptr()));
                lo = dot::<MIXED>(lo, v, vld1q_s8(c.as_ptr().add(16)));
            }
            vaddq_s32(carry::<MIXED, TWICE>(hi, f.bias.as_ptr().add(4 * b)), lo)
        };
        for b in (0..f.split.len() / f.quads).step_by(2) {
            vst1q_s16(out.add(4 * b), settle::<TWICE>(block(b), block(b + 1)));
        }
    }

    /// # Safety
    /// The rows hold `f.reach()` samples, `out` eight samples per block.
    pub unsafe fn h8_lerp<const R: usize>(f: &Lerp, src: [&[u8]; R], out: [&mut [i16]; R]) {
        let (src, out) = (src.map(|s| s.as_ptr()), out.map(|o| o.as_mut_ptr()));
        for (i, b) in f.blocks.iter().enumerate() {
            let (near, far) = (vld1q_u8(b.near.as_ptr()), vld1q_u8(b.far.as_ptr()));
            let w = vld1q_s16(b.weight.as_ptr());
            let w = vaddq_s16(w, w);
            for r in 0..R {
                let v = vld1q_u8(src[r].add(b.first as usize));
                let (n, f) = (vreinterpretq_u16_u8(vqtbl1q_u8(v, near)), vreinterpretq_u16_u8(vqtbl1q_u8(v, far)));
                // `(f - n) 128`, times `w 2`, times 2, over 65536
                let d = vreinterpretq_s16_u16(vhsubq_u16(f, n));
                let p = vreinterpretq_u16_s16(vqdmulhq_s16(d, w));
                vst1q_s16(out[r].add(8 * i), vreinterpretq_s16_u16(vsraq_n_u16::<1>(p, n)));
            }
        }
    }

    /// Four consecutive source bytes of each output, from four places.
    #[inline(always)]
    unsafe fn gather(src: *const u8, base: *const u32, q: usize) -> uint8x16_t {
        let at = |k: usize| (src.add(*base.add(k) as usize + 4 * q) as *const u32).read_unaligned();
        let mut v = vdupq_n_u32(at(0));
        v = vsetq_lane_u32::<1>(at(1), v);
        v = vsetq_lane_u32::<2>(at(2), v);
        v = vsetq_lane_u32::<3>(at(3), v);
        vreinterpretq_u8_u32(v)
    }

    /// # Safety
    /// See [`HFilter8::run`]; the CPU must have the dot product extension, and the one
    /// with mixed signs (i8mm) for `MIXED`.
    pub unsafe fn h8_dot<const MIXED: bool, const R: usize>(f: &HFilter8, src: [&[u8]; R], out: [&mut [i16]; R]) {
        let (src, out) = (src.map(|s| s.as_ptr()), out.map(|o| o.as_mut_ptr()));
        if f.doubled {
            h8_kind::<MIXED, true, R>(f, src, out)
        } else {
            h8_kind::<MIXED, false, R>(f, src, out)
        }
    }

    #[inline(always)]
    unsafe fn h8_kind<const MIXED: bool, const TWICE: bool, const R: usize>(
        f: &HFilter8,
        sp: [*const u8; R],
        op: [*mut i16; R],
    ) {
        match (f.wide, f.quads, f.span <= 16) {
            (false, 1, _) => near::<1, true, MIXED, TWICE, R>(f, sp, op),
            (false, 2, true) => near::<2, true, MIXED, TWICE, R>(f, sp, op),
            (false, 2, false) => near::<2, false, MIXED, TWICE, R>(f, sp, op),
            (false, 3, true) => near::<3, true, MIXED, TWICE, R>(f, sp, op),
            (false, 3, false) => near::<3, false, MIXED, TWICE, R>(f, sp, op),
            _ => (0..R).for_each(|r| any::<MIXED, TWICE>(f, sp[r], op[r])),
        }
    }

    /// # Safety
    /// Every row has as many samples as `out`.
    #[target_feature(enable = "neon")]
    pub unsafe fn v_deep<const DOWN: i32, const ONE: i32>(taps: &[VTap<'_>], max: u16, out: &mut [u16]) -> usize {
        let max = vdupq_n_u16(max);
        let round = vdupq_n_s32(1 << (DOWN - 1));
        let mut x = 0;
        if let [(r, 4096)] = taps {
            while x + 8 <= out.len() {
                let v = vrshrq_n_s16::<ONE>(vld1q_s16(r.as_ptr().add(x)));
                let v = vreinterpretq_u16_s16(vmaxq_s16(v, vdupq_n_s16(0)));
                vst1q_u16(out.as_mut_ptr().add(x), vminq_u16(v, max));
                x += 8;
            }
            return x;
        }
        while x + 16 <= out.len() {
            let mut s = [round; 4];
            for (r, c) in taps {
                let (a, b) = (vld1q_s16(r.as_ptr().add(x)), vld1q_s16(r.as_ptr().add(x + 8)));
                let c = vdupq_n_s16(*c);
                s[0] = vmlal_s16(s[0], vget_low_s16(a), vget_low_s16(c));
                s[1] = vmlal_high_s16(s[1], a, c);
                s[2] = vmlal_s16(s[2], vget_low_s16(b), vget_low_s16(c));
                s[3] = vmlal_high_s16(s[3], b, c);
            }
            for (k, s) in s.chunks_exact(2).enumerate() {
                let v = vqmovun_high_s32(vqmovun_s32(vshrq_n_s32::<DOWN>(s[0])), vshrq_n_s32::<DOWN>(s[1]));
                vst1q_u16(out.as_mut_ptr().add(x + 8 * k), vminq_u16(v, max));
            }
            x += 16;
        }
        x
    }

    /// # Safety
    /// For every block, `used + 15` samples from its first on lie inside `src`; `coef` has
    /// `used` entries and `out` eight samples per block.
    #[target_feature(enable = "neon")]
    pub unsafe fn h16_blocks(
        blocks: &[(u32, [u8; 16])],
        coef: &[[i16; 8]],
        used: usize,
        src: &[i16],
        add: i32,
        shift: u32,
        out: &mut [i16],
    ) {
        let add = vdupq_n_s32(add);
        let down = vdupq_n_s32(-(shift as i32));
        for ((o, (base, at)), c) in out.chunks_exact_mut(8).zip(blocks).zip(coef.chunks_exact(used)) {
            let s = src.as_ptr().add(*base as usize);
            let at = vld1q_u8(at.as_ptr());
            let (mut lo, mut hi) = (add, add);
            for (k, c) in c.iter().enumerate() {
                let v = vqtbl2q_u8(vld1q_u8_x2(s.add(k).cast()), at);
                let (v, c) = (vreinterpretq_s16_u8(v), vld1q_s16(c.as_ptr()));
                lo = vmlal_s16(lo, vget_low_s16(v), vget_low_s16(c));
                hi = vmlal_high_s16(hi, v, c);
            }
            let v = vqmovn_high_s32(vqmovn_s32(vshlq_s32(lo, down)), vshlq_s32(hi, down));
            vst1q_s16(o.as_mut_ptr(), v);
        }
    }

    /// # Safety
    /// The number of taps is a multiple of four and they all lie inside `src`.
    #[target_feature(enable = "neon")]
    pub unsafe fn h16(a: super::HTaps<'_>, src: &[i16], add: i32, shift: u32, out: &mut [i16]) {
        let add = vdupq_n_s32(add);
        let down = vdupq_n_s32(-(shift as i32));
        let sp = src.as_ptr();
        let one = |p: u32, c: &[i16]| {
            let s = sp.add(p as usize);
            let mut v = vmull_s16(vld1_s16(s), vld1_s16(c.as_ptr()));
            for k in (4..a.2).step_by(4) {
                v = vmlal_s16(v, vld1_s16(s.add(k)), vld1_s16(c.as_ptr().add(k)));
            }
            v
        };
        let mut c = a.1.chunks_exact(a.2);
        let mut next = |p: u32| c.next().map_or(vdupq_n_s32(0), |c| one(p, c));
        for (o, p) in out.chunks_mut(4).zip(a.0.chunks(4)) {
            let at = |k: usize| p[k.min(p.len() - 1)];
            let (v0, v1) = (next(at(0)), next(at(1)));
            let (v2, v3) = (next(at(2)), next(at(3)));
            let v = vaddq_s32(vpaddq_s32(vpaddq_s32(v0, v1), vpaddq_s32(v2, v3)), add);
            let v = vqmovn_s32(vshlq_s32(v, down));
            if o.len() == 4 {
                vst1_s16(o.as_mut_ptr(), v);
            } else {
                let mut last = [0i16; 4];
                vst1_s16(last.as_mut_ptr(), v);
                o.copy_from_slice(&last[..o.len()]);
            }
        }
    }

    /// Whole groups of 16 pixels; returns how many pixels.
    ///
    /// # Safety
    /// The slices and pointers hold `y.len()` pixels (`u` and `v` one sample per two).
    pub unsafe fn ramp(k: &Ramp, quick: (i16, i16), y: &[i16], u: &[u8], v: &[u8], out: [*mut u8; 3]) -> usize {
        let n = y.len() / 16 * 16;
        let (mul, add) = (vdupq_n_s16(quick.0), vdupq_n_s16(quick.1));
        let part = |i: usize| [k.whole[i], k.rest[i], k.base[i]].map(|v| vdupq_n_s16(v));
        let parts = [part(0), part(1), part(2), part(3)];
        // (sums of 16 bits wrap around on the way, never the result)
        let offset = |c: int16x8_t, i: usize| {
            let [whole, rest, base] = parts[i];
            vshrq_n_s16::<7>(vaddq_s16(vqdmulhq_s16(vshrq_n_s16::<1>(c), rest), vmlaq_s16(base, c, whole)))
        };
        let at = |l: int16x8_t, o: int16x8_t| vaddq_s16(vqrdmulhq_s16(vqshlq_n_s16::<7>(vaddq_s16(l, o)), mul), add);
        for x in (0..n).step_by(16) {
            let (l0, l1) = (vld1q_s16(y.as_ptr().add(x)), vld1q_s16(y.as_ptr().add(x + 8)));
            let wide = |c: *const u8| vreinterpretq_s16_u16(vshll_n_u8::<7>(vld1_u8(c.add(x / 2))));
            let (cu, cv) = (wide(u.as_ptr()), wide(v.as_ptr()));
            let offsets = [offset(cv, 0), vaddq_s16(offset(cu, 1), offset(cv, 2)), offset(cu, 3)];
            for (o, d) in offsets.into_iter().zip(out) {
                let lo = vqshrun_n_s16::<6>(at(l0, vzip1q_s16(o, o)));
                vst1q_u8(d.add(x), vqshrun_high_n_s16::<6>(lo, at(l1, vzip2q_s16(o, o))));
            }
        }
        n
    }

    /// Whole groups of 16 pixels; returns how many results were written.
    ///
    /// # Safety
    /// `px` holds a pixel for every entry of `out` (two with `half`), `at` is below `N`.
    pub unsafe fn weigh<const N: usize>(px: &[u8], at: [usize; 3], k: Weights, half: bool, out: &mut [i16]) -> usize {
        let pixels = if half { (out.len() * 2).min(px.len() / N) } else { out.len() } / 16 * 16;
        let op = out.as_mut_ptr();
        let sum = |c: [uint16x8_t; 3], add: int32x4_t| {
            let c = c.map(|c| vreinterpretq_s16_u16(c));
            let lo = vmlal_n_s16(add, vget_low_s16(c[0]), k.w[0]);
            let lo = vmlal_n_s16(lo, vget_low_s16(c[1]), k.w[1]);
            let lo = vmlal_n_s16(lo, vget_low_s16(c[2]), k.w[2]);
            let hi = vmlal_high_n_s16(add, c[0], k.w[0]);
            let hi = vmlal_high_n_s16(hi, c[1], k.w[1]);
            (lo, vmlal_high_n_s16(hi, c[2], k.w[2]))
        };
        let add = vdupq_n_s32(if half { 2 * k.add } else { k.add });
        for x in (0..pixels).step_by(16) {
            let s = px.as_ptr().add(x * N);
            let c: [uint8x16_t; 3] = if N == 3 {
                let v = vld3q_u8(s);
                at.map(|a| [v.0, v.1, v.2][a])
            } else {
                let v = vld4q_u8(s);
                at.map(|a| [v.0, v.1, v.2, v.3][a])
            };
            if half {
                let (lo, hi) = sum(c.map(|c| vpaddlq_u8(c)), add);
                vst1q_s16(op.add(x / 2), vshrn_high_n_s32::<10>(vshrn_n_s32::<10>(lo), hi));
            } else {
                let (lo, hi) = sum(c.map(|c| vmovl_u8(vget_low_u8(c))), add);
                vst1q_s16(op.add(x), vshrn_high_n_s32::<9>(vshrn_n_s32::<9>(lo), hi));
                let (lo, hi) = sum(c.map(|c| vmovl_high_u8(c)), add);
                vst1q_s16(op.add(x + 8), vshrn_high_n_s32::<9>(vshrn_n_s32::<9>(lo), hi));
            }
        }
        if half {
            pixels / 2
        } else {
            pixels
        }
    }

    #[inline(always)]
    unsafe fn components<const N: usize>(s: *const u8, at: [usize; 3]) -> [uint8x16_t; 3] {
        if N == 3 {
            let v = vld3q_u8(s);
            at.map(|a| [v.0, v.1, v.2][a])
        } else {
            let v = vld4q_u8(s);
            at.map(|a| [v.0, v.1, v.2, v.3][a])
        }
    }

    /// The weighted sums of eight pixels.
    #[inline(always)]
    unsafe fn weighted(c: [int16x8_t; 3], w: int16x4_t, add: int32x4_t) -> [int32x4_t; 2] {
        let lo = vmlal_lane_s16::<0>(add, vget_low_s16(c[0]), w);
        let lo = vmlal_lane_s16::<1>(lo, vget_low_s16(c[1]), w);
        let lo = vmlal_lane_s16::<2>(lo, vget_low_s16(c[2]), w);
        let hi = vmlal_high_lane_s16::<0>(add, c[0], w);
        let hi = vmlal_high_lane_s16::<1>(hi, c[1], w);
        [lo, vmlal_high_lane_s16::<2>(hi, c[2], w)]
    }

    /// Whole groups of 16 pixels of [`super::weigh8`]; returns how many pixels.
    ///
    /// # Safety
    /// `px` holds a pixel of `N` (3 or 4) bytes for every byte of `out`.
    pub unsafe fn weigh8<const N: usize>(px: &[u8], at: [usize; 3], w: [i16; 3], add: i32, out: &mut [u8]) -> usize {
        let whole = out.len() / 16 * 16;
        let (w, add) = (vld1_s16([w[0], w[1], w[2], 0].as_ptr()), vdupq_n_s32(add));
        for x in (0..whole).step_by(16) {
            let c = components::<N>(px.as_ptr().add(x * N), at);
            let part = |c: [uint16x8_t; 3]| {
                let [lo, hi] = weighted(c.map(|c| vreinterpretq_s16_u16(c)), w, add);
                vqshrun_high_n_s32::<15>(vqshrun_n_s32::<15>(lo), hi)
            };
            let (lo, hi) = (part(c.map(|c| vmovl_u8(vget_low_u8(c)))), part(c.map(|c| vmovl_high_u8(c))));
            vst1q_u8(out.as_mut_ptr().add(x), vqmovn_high_u16(vqmovn_u16(lo), hi));
        }
        whole
    }

    /// Whole groups of 16 pixels of [`super::weigh_pair`]; returns how many samples each
    /// component got.
    ///
    /// # Safety
    /// `px` holds two pixels of `N` (3 or 4) bytes for every sample of both outputs.
    pub unsafe fn weigh_pair<const N: usize>(
        px: &[u8],
        at: [usize; 3],
        k: &[Weights; 2],
        out: [&mut [i16]; 2],
    ) -> usize {
        let whole = out[0].len().min(out[1].len()) / 8 * 8;
        let w = [k[0].w, k[1].w].map(|w| vld1_s16([w[0], w[1], w[2], 0].as_ptr()));
        let add = [k[0].add, k[1].add].map(|a| vdupq_n_s32(2 * a));
        let op = out.map(|o| o.as_mut_ptr());
        for x in (0..whole).step_by(8) {
            let c = components::<N>(px.as_ptr().add(2 * x * N), at).map(|c| vreinterpretq_s16_u16(vpaddlq_u8(c)));
            for i in 0..2 {
                let [lo, hi] = weighted(c, w[i], add[i]);
                vst1q_s16(op[i].add(x), vshrn_high_n_s32::<10>(vshrn_n_s32::<10>(lo), hi));
            }
        }
        whole
    }

    /// Whole groups of 16 samples of [`super::v8_folded`]; returns how many samples.
    ///
    /// # Safety
    /// The rows hold `out.len()` samples.
    pub unsafe fn v8_folded(taps: &[VFold<'_>], dither: &[u8; 8], out: &mut [u8]) -> usize {
        let whole = out.len() / 16 * 16;
        let d = start(dither);
        for x in (0..whole).step_by(16) {
            let mut acc = [d[0], d[1], d[0], d[1]];
            for (a, b, c) in taps {
                let at = |r: &[i16], x: usize| vld1q_s16(r.as_ptr().add(x));
                let (s, t) = (vaddq_s16(at(a, x), at(b, x)), vaddq_s16(at(a, x + 8), at(b, x + 8)));
                acc[0] = vmlal_n_s16(acc[0], vget_low_s16(s), *c);
                acc[1] = vmlal_high_n_s16(acc[1], s, *c);
                acc[2] = vmlal_n_s16(acc[2], vget_low_s16(t), *c);
                acc[3] = vmlal_high_n_s16(acc[3], t, *c);
            }
            vst1q_u8(out.as_mut_ptr().add(x), narrow(acc));
        }
        whole
    }

    /// Whole groups of 16 pixels; returns how many pixels.
    ///
    /// # Safety
    /// Every part holds `n` samples and `out` `n * N` bytes.
    pub unsafe fn interleave<const N: usize>(parts: &[&[u8]; N], n: usize, out: *mut u8) -> usize {
        if N != 3 && N != 4 {
            return 0;
        }
        for x in (0..n / 16 * 16).step_by(16) {
            let v = parts.map(|p| vld1q_u8(p.as_ptr().add(x)));
            if N == 3 {
                vst3q_u8(out.add(3 * x), uint8x16x3_t(v[0], v[1], v[2]));
            } else {
                vst4q_u8(out.add(4 * x), uint8x16x4_t(v[0], v[1], v[2], v[3]));
            }
        }
        n / 16 * 16
    }

    /// The same with 16-bit multiplies, for CPUs without the dot product extension.
    ///
    /// # Safety
    /// See [`HFilter8::run`].
    pub unsafe fn h8_mul(f: &HFilter8, src: &[u8], out: &mut [i16]) {
        let (sp, op) = (src.as_ptr(), out.as_mut_ptr());
        let n = f.quads;
        for b in 0..out.len().min(f.out_len()) / 4 {
            let mut acc = [vdupq_n_s32(0); 4];
            for q in 0..n {
                let v = if f.wide {
                    gather(sp, f.base.as_ptr().add(4 * b), q)
                } else {
                    vqtbl1q_u8(vld1q_u8(sp.add(f.base[b] as usize + 4 * q)), vld1q_u8(f.pick[b].as_ptr()))
                };
                let c = f.coef.as_ptr().add(16 * (b * n + q));
                let (s0, s1) = (vmovl_u8(vget_low_u8(v)), vmovl_high_u8(v));
                let (s0, s1) = (vreinterpretq_s16_u16(s0), vreinterpretq_s16_u16(s1));
                let (c0, c1) = (vld1q_s16(c), vld1q_s16(c.add(8)));
                acc[0] = vmlal_s16(acc[0], vget_low_s16(s0), vget_low_s16(c0));
                acc[1] = vmlal_high_s16(acc[1], s0, c0);
                acc[2] = vmlal_s16(acc[2], vget_low_s16(s1), vget_low_s16(c1));
                acc[3] = vmlal_high_s16(acc[3], s1, c1);
            }
            let v = vpaddq_s32(vpaddq_s32(acc[0], acc[1]), vpaddq_s32(acc[2], acc[3]));
            vst1_s16(op.add(4 * b), vqshrn_n_s32::<7>(v));
        }
    }

    #[inline(always)]
    unsafe fn v8_block<const N: usize>(
        rows: &[*const i16; N],
        cs: &[int16x4_t; N],
        d: [int32x4_t; 2],
        x: usize,
        dp: *mut u8,
    ) {
        let mut acc = [d[0], d[1], d[0], d[1]];
        for k in 0..N {
            let (a, b) = (vld1q_s16(rows[k].add(x)), vld1q_s16(rows[k].add(x + 8)));
            acc[0] = vmlal_lane_s16::<0>(acc[0], vget_low_s16(a), cs[k]);
            acc[1] = vmlal_high_lane_s16::<0>(acc[1], a, cs[k]);
            acc[2] = vmlal_lane_s16::<0>(acc[2], vget_low_s16(b), cs[k]);
            acc[3] = vmlal_high_lane_s16::<0>(acc[3], b, cs[k]);
        }
        vst1q_u8(dp.add(x), narrow(acc));
    }

    /// `>> 19` in two steps, both truncating: the high halves, then with saturation.
    #[inline(always)]
    unsafe fn narrow(acc: [int32x4_t; 4]) -> uint8x16_t {
        let high = |a: int32x4_t, b: int32x4_t| vuzp2q_s16(vreinterpretq_s16_s32(a), vreinterpretq_s16_s32(b));
        let lo = vqshrun_n_s16::<3>(high(acc[0], acc[1]));
        vqshrun_high_n_s16::<3>(lo, high(acc[2], acc[3]))
    }

    /// What the sums of eight neighbouring samples start with.
    #[inline(always)]
    unsafe fn start(dither: &[u8; 8]) -> [int32x4_t; 2] {
        let w = vmovl_u8(vld1_u8(dither.as_ptr()));
        [vreinterpretq_s32_u32(vshll_n_u16::<12>(vget_low_u16(w))), vreinterpretq_s32_u32(vshll_high_n_u16::<12>(w))]
    }

    #[inline(always)]
    unsafe fn v8_fixed<const N: usize>(taps: &[VTap<'_>], d: [int32x4_t; 2], out: &mut [u8]) {
        let rows: [*const i16; N] = core::array::from_fn(|k| taps[k].0.as_ptr());
        let cs: [int16x4_t; N] = core::array::from_fn(|k| vdup_n_s16(taps[k].1));
        let n = out.len();
        let dp = out.as_mut_ptr();
        let mut x = 0;
        while x + 16 <= n {
            v8_block::<N>(&rows, &cs, d, x, dp);
            x += 16;
        }
        // the rest, overlapping what is done (the dither repeats every eight samples)
        if x < n {
            let back = (x + 16 - n).next_multiple_of(8);
            if x >= back && x - back + 16 >= n {
                v8_block::<N>(&rows, &cs, d, x - back, dp);
                x = x - back + 16;
            }
            for x in x..n {
                let mut v = [0i32; 8];
                vst1q_s32(v.as_mut_ptr(), d[0]);
                vst1q_s32(v.as_mut_ptr().add(4), d[1]);
                let mut a = v[x & 7];
                for (r, c) in taps {
                    a += *r.as_ptr().add(x) as i32 * *c as i32;
                }
                *dp.add(x) = (a >> 19).clamp(0, 255) as u8;
            }
        }
    }

    /// The samples in whole groups of 16; returns how many.
    ///
    /// # Safety
    /// Every row of `taps` holds at least `out.len()` samples.
    pub unsafe fn v16(taps: &[VTap<'_>], round: i32, out: &mut [i16]) -> usize {
        let n = out.len() / 16 * 16;
        for x in (0..n).step_by(16) {
            let mut acc = [vdupq_n_s32(round); 4];
            for (r, c) in taps {
                let (a, b) = (vld1q_s16(r.as_ptr().add(x)), vld1q_s16(r.as_ptr().add(x + 8)));
                acc[0] = vmlal_n_s16(acc[0], vget_low_s16(a), *c);
                acc[1] = vmlal_high_n_s16(acc[1], a, *c);
                acc[2] = vmlal_n_s16(acc[2], vget_low_s16(b), *c);
                acc[3] = vmlal_high_n_s16(acc[3], b, *c);
            }
            // (the upper halves, then what is left of the 19 bits)
            let high = |a, b| vshrq_n_s16::<3>(vuzp2q_s16(vreinterpretq_s16_s32(a), vreinterpretq_s16_s32(b)));
            let (lo, hi) = (high(acc[0], acc[1]), high(acc[2], acc[3]));
            vst1q_s16(out.as_mut_ptr().add(x), lo);
            vst1q_s16(out.as_mut_ptr().add(x + 8), hi);
        }
        n
    }

    #[inline(never)]
    unsafe fn v8_any(taps: &[VTap<'_>], d: [int32x4_t; 2], out: &mut [u8]) {
        let n = out.len();
        let mut acc = [0i32; 64];
        let mut x = 0;
        while x < n {
            let len = (n - x).min(64);
            for j in (0..len.next_multiple_of(8)).step_by(8) {
                vst1q_s32(acc.as_mut_ptr().add(j), d[0]);
                vst1q_s32(acc.as_mut_ptr().add(j + 4), d[1]);
            }
            for (r, c) in taps {
                for (a, s) in acc[..len].iter_mut().zip(&r[x..x + len]) {
                    *a += *s as i32 * *c as i32;
                }
            }
            for (o, a) in out[x..x + len].iter_mut().zip(&acc) {
                *o = (a >> 19).clamp(0, 255) as u8;
            }
            x += len;
        }
    }

    /// Whole groups of 16 samples; returns how many.
    ///
    /// # Safety
    /// Every row holds at least `out.len()` samples.
    pub unsafe fn v8_around(center: &[i16], others: &[VTap<'_>], dither: &[u8; 8], out: &mut [u8]) -> usize {
        macro_rules! go {
            ($($n:literal)*) => {
                match others.len() {
                    $($n if *dither == [64; 8] => around::<$n, true>(center, others, dither, out),)*
                    $($n => around::<$n, false>(center, others, dither, out),)*
                    _ => 0,
                }
            };
        }
        go!(0 1 2 3 4 5)
    }

    /// `ROUND`: the dither is 64 everywhere.
    #[inline(always)]
    unsafe fn around<const N: usize, const ROUND: bool>(
        center: &[i16],
        others: &[VTap<'_>],
        dither: &[u8; 8],
        out: &mut [u8],
    ) -> usize {
        let n = out.len() / 16 * 16;
        let c = center.as_ptr();
        let rows: [*const i16; N] = core::array::from_fn(|k| others[k].0.as_ptr());
        let w: [int16x4_t; N] = core::array::from_fn(|k| vdup_n_s16(others[k].1));
        let d = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(dither.as_ptr())));
        let eight = |x: usize| {
            let c = vld1q_s16(c.add(x));
            let more = |k: usize| vsubq_s16(vld1q_s16(rows[k].add(x)), c);
            let sum = match N {
                0 => c,
                1 => vqaddq_s16(c, vqdmulhq_lane_s16::<0>(more(0), w[0])),
                _ => {
                    let a = more(0);
                    let mut lo = vqdmull_lane_s16::<0>(vget_low_s16(a), w[0]);
                    let mut hi = vqdmull_high_lane_s16::<0>(a, w[0]);
                    for k in 1..N {
                        let a = more(k);
                        lo = vqdmlal_lane_s16::<0>(lo, vget_low_s16(a), w[k]);
                        hi = vqdmlal_high_lane_s16::<0>(hi, a, w[k]);
                    }
                    vqaddq_s16(c, vuzp2q_s16(vreinterpretq_s16_s32(lo), vreinterpretq_s16_s32(hi)))
                }
            };
            if ROUND {
                sum
            } else {
                vqaddq_s16(sum, d)
            }
        };
        for x in (0..n).step_by(16) {
            let (a, b) = (eight(x), eight(x + 8));
            let v = if ROUND {
                vqrshrun_high_n_s16::<7>(vqrshrun_n_s16::<7>(a), b)
            } else {
                vqshrun_high_n_s16::<7>(vqshrun_n_s16::<7>(a), b)
            };
            vst1q_u8(out.as_mut_ptr().add(x), v);
        }
        n
    }

    /// # Safety
    /// Every row of `taps` holds at least `out.len() >= 16` samples.
    pub unsafe fn v8(taps: &[VTap<'_>], dither: &[u8; 8], out: &mut [u8]) {
        let d = start(dither);
        macro_rules! go {
            ($($n:literal)*) => {
                match taps.len() {
                    $($n => v8_fixed::<$n>(taps, d, out),)*
                    _ => v8_any(taps, d, out),
                }
            };
        }
        go!(1 2 3 4 5 6 7 8 9 10 11 12)
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{h16_portable, v32_portable, HFilter8, Pairs, Pairs16, Ramp, VFold, VPair, VTap, Weights};
    use core::arch::x86_64::*;

    /// The first `blocks` groups of eight outputs; `N`: the number of pairs, 0 for any.
    ///
    /// # Safety
    /// For each of the blocks, `2 n + 6` samples from both of its first ones on lie inside
    /// `src`; `out` has eight samples per block.
    #[target_feature(enable = "avx2")]
    pub unsafe fn h16_pairs<const N: usize>(
        p: &Pairs16,
        blocks: usize,
        src: &[i16],
        add: i32,
        shift: u32,
        out: &mut [i16],
    ) {
        let n = if N == 0 { p.n } else { N };
        let (add, down) = (_mm256_set1_epi32(add), _mm_cvtsi32_si128(shift as i32));
        let sp = src.as_ptr();
        for (b, (first, pick)) in p.blocks.iter().enumerate().take(blocks) {
            let (lo, hi) = (sp.add(first[0] as usize), sp.add(first[1] as usize));
            let pick = _mm256_loadu_si256(pick.as_ptr().cast());
            let c = p.coef.as_ptr().add(b * n);
            let mut v = add;
            for k in 0..n {
                let s = _mm256_castsi128_si256(_mm_loadu_si128(lo.add(2 * k).cast()));
                let s = _mm256_inserti128_si256::<1>(s, _mm_loadu_si128(hi.add(2 * k).cast()));
                let c = _mm256_loadu_si256(c.add(k).cast());
                v = _mm256_add_epi32(v, _mm256_madd_epi16(_mm256_shuffle_epi8(s, pick), c));
            }
            let v = _mm256_sra_epi32(v, down);
            let v = _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
            _mm_storeu_si128(out.as_mut_ptr().add(8 * b).cast(), v);
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn h16_avx2(a: super::HTaps<'_>, src: &[i16], add: i32, shift: u32, out: &mut [i16]) {
        let (pos, coef, taps) = a;
        let sp = src.as_ptr();
        // four sums of pairs per output
        let one = |i: usize| {
            let (s, c) = (sp.add(pos[i] as usize), coef.as_ptr().add(i * taps));
            let mut v = _mm_setzero_si128();
            let mut k = 0;
            while k + 8 <= taps {
                let (s, c) = (_mm_loadu_si128(s.add(k).cast()), _mm_loadu_si128(c.add(k).cast()));
                v = _mm_add_epi32(v, _mm_madd_epi16(s, c));
                k += 8;
            }
            if k < taps {
                let (s, c) = (_mm_loadl_epi64(s.add(k).cast()), _mm_loadl_epi64(c.add(k).cast()));
                v = _mm_add_epi32(v, _mm_madd_epi16(s, c));
            }
            v
        };
        let two = |i: usize| _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(one(i)), one(i + 4));
        let (add256, down) = (_mm256_set1_epi32(add), _mm_cvtsi32_si128(shift as i32));
        let whole = out.len().min(pos.len()) / 8 * 8;
        for x in (0..whole).step_by(8) {
            let v = _mm256_hadd_epi32(_mm256_hadd_epi32(two(x), two(x + 1)), _mm256_hadd_epi32(two(x + 2), two(x + 3)));
            let v = _mm256_sra_epi32(_mm256_add_epi32(v, add256), down);
            let v = _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
            _mm_storeu_si128(out.as_mut_ptr().add(x).cast(), v);
        }
        h16_portable((&pos[whole..], &coef[whole * taps..], taps), src, add, shift, &mut out[whole..])
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn v_deep_avx2(taps: &[VTap<'_>], bits: u32, out: &mut [u16]) -> usize {
        let round = _mm256_set1_epi32(1 << (26 - bits));
        let down = _mm_cvtsi32_si128(27 - bits as i32);
        let (zero, max) = (_mm256_setzero_si256(), _mm256_set1_epi16((1 << bits) - 1));
        let mut x = 0;
        while x + 16 <= out.len() {
            let (mut lo, mut hi) = (round, round);
            for t in taps.chunks(2) {
                let a = _mm256_loadu_si256(t[0].0.as_ptr().add(x).cast());
                let (b, c1) = match t.get(1) {
                    Some((r, c)) => (_mm256_loadu_si256(r.as_ptr().add(x).cast()), *c),
                    None => (zero, 0),
                };
                let c = _mm256_set1_epi32((c1 as i32) << 16 | t[0].1 as u16 as i32);
                lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), c));
                hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), c));
            }
            let v = _mm256_packs_epi32(_mm256_sra_epi32(lo, down), _mm256_sra_epi32(hi, down));
            let v = _mm256_min_epi16(_mm256_max_epi16(v, zero), max);
            _mm256_storeu_si256(out.as_mut_ptr().add(x).cast(), v);
            x += 16;
        }
        x
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn v32_avx2(taps: &[VTap<'_>], round: i32, shift: u32, out: &mut [i32]) {
        v32_portable(taps, round, shift, out)
    }

    /// Outputs taken from `row` as [`super::Picks`] tells; returns how many.
    #[target_feature(enable = "ssse3")]
    pub fn shuffles(blocks: &[(u32, [u8; 16])], parts: usize, row: &[u8], out: &mut [u8]) -> usize {
        let mut done = 0;
        for (b, o) in blocks.chunks_exact(parts).zip(out.chunks_exact_mut(16)) {
            let mut v = _mm_setzero_si128();
            for (base, pick) in b {
                let Some(s) = row.get(*base as usize..).and_then(|s| s.first_chunk::<16>()) else { return done };
                // SAFETY: loads of 16 bytes from arrays of that size.
                let (s, p) = unsafe {
                    (_mm_loadu_si128(s.as_ptr() as *const __m128i), _mm_loadu_si128(pick.as_ptr() as *const __m128i))
                };
                v = _mm_or_si128(v, _mm_shuffle_epi8(s, p));
            }
            // SAFETY: a store of 16 bytes to a slice of that size.
            unsafe { _mm_storeu_si128(o.as_mut_ptr() as *mut __m128i, v) };
            done += 16;
        }
        done
    }

    /// Whole groups of 16 samples of [`super::v16`]; returns how many samples that makes.
    ///
    /// # Safety
    /// Every row of `taps` holds `out.len()` samples; the CPU must have AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn v16_avx2(taps: &[VTap<'_>], round: i32, out: &mut [i16]) -> usize {
        let whole = out.len() / 16 * 16;
        let round = _mm256_set1_epi32(round);
        for x in (0..whole).step_by(16) {
            let (mut lo, mut hi) = (round, round);
            for t in taps.chunks(2) {
                let (r0, c0) = t[0];
                let (r1, c1) = t.get(1).copied().unwrap_or((r0, 0));
                let c = _mm256_set1_epi32((c0 as u16 as u32 | (c1 as u16 as u32) << 16) as i32);
                let a = _mm256_loadu_si256(r0.as_ptr().add(x) as *const __m256i);
                let b = _mm256_loadu_si256(r1.as_ptr().add(x) as *const __m256i);
                lo = _mm256_add_epi32(lo, _mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), c));
                hi = _mm256_add_epi32(hi, _mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), c));
            }
            let v = _mm256_packs_epi32(_mm256_srai_epi32::<19>(lo), _mm256_srai_epi32::<19>(hi));
            _mm256_storeu_si256(out.as_mut_ptr().add(x) as *mut __m256i, v);
        }
        whole
    }

    /// Whole groups of 16 pixels of [`super::ramp`]; returns how many pixels that makes.
    ///
    /// # Safety
    /// `rgb` and `y` hold `y.len()` samples, `u` and `v` half as many; the CPU must have
    /// AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn ramp(k: &Ramp, quick: (i16, i16), y: &[i16], u: &[u8], v: &[u8], rgb: [*mut u8; 3]) -> usize {
        let whole = y.len() / 16 * 16;
        let (mul, add) = (_mm256_set1_epi16(quick.0), _mm256_set1_epi16(quick.1));
        let (least, most) = (_mm256_set1_epi16(-256), _mm256_set1_epi16(255));
        let part = |i: usize| [k.whole[i], k.rest[i], k.base[i]].map(|v| _mm_set1_epi16(v));
        let parts = [part(0), part(1), part(2), part(3)];
        // the offsets of eight chroma samples (sums of 16 bits wrap around on the way,
        // never the result)
        let offset = |c: __m128i, i: usize| {
            let [whole, rest, base] = parts[i];
            let v = _mm_add_epi16(_mm_mulhi_epi16(c, rest), _mm_mullo_epi16(c, whole));
            _mm_srai_epi16::<7>(_mm_add_epi16(v, base))
        };
        for x in (0..whole).step_by(16) {
            let l = _mm256_loadu_si256(y.as_ptr().add(x) as *const __m256i);
            let wide =
                |c: *const u8| _mm_slli_epi16::<7>(_mm_cvtepu8_epi16(_mm_loadl_epi64(c.add(x / 2) as *const __m128i)));
            let (u, v) = (wide(u.as_ptr()), wide(v.as_ptr()));
            let green = _mm_add_epi16(offset(u, 1), offset(v, 2));
            for (o, p) in [offset(v, 0), green, offset(u, 3)].into_iter().zip(rgb) {
                // every chroma sample serves two pixels
                let o = _mm256_set_m128i(_mm_unpackhi_epi16(o, o), _mm_unpacklo_epi16(o, o));
                // (255 and -256 are as good as anything beyond)
                let i = _mm256_max_epi16(_mm256_min_epi16(_mm256_add_epi16(l, o), most), least);
                let i = _mm256_add_epi16(_mm256_mulhrs_epi16(_mm256_slli_epi16::<7>(i), mul), add);
                let i = _mm256_srai_epi16::<6>(i);
                let b = _mm_packus_epi16(_mm256_castsi256_si128(i), _mm256_extracti128_si256::<1>(i));
                _mm_storeu_si128(p.add(x) as *mut __m128i, b);
            }
        }
        whole
    }

    /// Whole groups of 16 pixels of [`super::interleave`]; returns how many pixels that
    /// makes.
    ///
    /// # Safety
    /// `N` is 3 or 4, the parts hold `n` bytes and `out` `N * n`; the CPU must have SSSE3.
    #[target_feature(enable = "ssse3")]
    pub unsafe fn interleave<const N: usize>(parts: &[&[u8]; N], n: usize, out: *mut u8) -> usize {
        let whole = n / 16 * 16;
        let picks: [[__m128i; N]; N] =
            std::array::from_fn(|o| std::array::from_fn(|c| _mm_loadu_si128(Spread::<N>::TO[o][c].as_ptr().cast())));
        for x in (0..whole).step_by(16) {
            let v: [__m128i; N] = std::array::from_fn(|c| _mm_loadu_si128(parts[c].as_ptr().add(x) as *const __m128i));
            for (o, picks) in picks.iter().enumerate() {
                let mut r = _mm_setzero_si128();
                for (v, p) in v.iter().zip(picks) {
                    r = _mm_or_si128(r, _mm_shuffle_epi8(*v, *p));
                }
                _mm_storeu_si128(out.add(N * x + 16 * o) as *mut __m128i, r);
            }
        }
        whole
    }

    /// Which byte of part `c` goes where in the `o`th register of `N` interleaved parts.
    struct Spread<const N: usize>;

    impl<const N: usize> Spread<N> {
        const TO: [[[u8; 16]; N]; N] = {
            let mut to = [[[0x80; 16]; N]; N];
            let mut at = 0;
            while at < 16 * N {
                to[at / 16][at % N][at % 16] = (at / N) as u8;
                at += 1;
            }
            to
        };
    }

    /// Whole groups of 32 pixels of [`super::interleave`]; returns how many pixels that
    /// makes.
    ///
    /// # Safety
    /// As for [`interleave`]; the CPU must have AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn interleave_avx2<const N: usize>(parts: &[&[u8]; N], n: usize, out: *mut u8) -> usize {
        let whole = n / 32 * 32;
        let load = |c: usize, x: usize| _mm256_loadu_si256(parts[c].as_ptr().add(x).cast());
        if N == 4 {
            for x in (0..whole).step_by(32) {
                let (a, b, c, d) = (load(0, x), load(1, x), load(2, x), load(3, x));
                let (ab, cd) = (_mm256_unpacklo_epi8(a, b), _mm256_unpacklo_epi8(c, d));
                let (ef, gh) = (_mm256_unpackhi_epi8(a, b), _mm256_unpackhi_epi8(c, d));
                // (pixels 0 to 3 and 16 to 19, and so on)
                let (p, q) = (_mm256_unpacklo_epi16(ab, cd), _mm256_unpackhi_epi16(ab, cd));
                let (r, s) = (_mm256_unpacklo_epi16(ef, gh), _mm256_unpackhi_epi16(ef, gh));
                let halves = [
                    _mm256_permute2x128_si256::<0x20>(p, q),
                    _mm256_permute2x128_si256::<0x20>(r, s),
                    _mm256_permute2x128_si256::<0x31>(p, q),
                    _mm256_permute2x128_si256::<0x31>(r, s),
                ];
                for (i, v) in halves.into_iter().enumerate() {
                    _mm256_storeu_si256(out.add(4 * x + 32 * i).cast(), v);
                }
            }
            return whole;
        }
        let picks: [[__m256i; 3]; 3] = std::array::from_fn(|o| {
            std::array::from_fn(|c| _mm256_broadcastsi128_si256(_mm_loadu_si128(Spread::<3>::TO[o][c].as_ptr().cast())))
        });
        for x in (0..whole).step_by(32) {
            let v = [load(0, x), load(1, x), load(2, x)];
            // registers `o` and `o + 3` of the six
            let mix = |o: usize| {
                let [a, b, c] = picks[o];
                let ab = _mm256_or_si256(_mm256_shuffle_epi8(v[0], a), _mm256_shuffle_epi8(v[1], b));
                _mm256_or_si256(ab, _mm256_shuffle_epi8(v[2], c))
            };
            let (p, q, r) = (mix(0), mix(1), mix(2));
            _mm256_storeu_si256(out.add(3 * x).cast(), _mm256_permute2x128_si256::<0x20>(p, q));
            _mm256_storeu_si256(out.add(3 * x + 32).cast(), _mm256_permute2x128_si256::<0x30>(r, p));
            _mm256_storeu_si256(out.add(3 * x + 64).cast(), _mm256_permute2x128_si256::<0x31>(q, r));
        }
        whole
    }

    /// [`super::weigh`] for as many samples as whole groups of eight pixels give; returns
    /// their number.
    ///
    /// # Safety
    /// `N` is 3 or 4 and `at` below `N`, `out` is not longer than `weigh` allows; the CPU
    /// must have AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn weigh<const N: usize>(px: &[u8], at: [usize; 3], k: Weights, half: bool, out: &mut [i16]) -> usize {
        // Four pixels per lane; the components as zero extended words: R and G of every
        // pixel for one multiplication, B (and nothing) for the other.
        let mut rg = [0x80u8; 32];
        let mut b0 = [0x80u8; 32];
        for i in 0..8 {
            let p = (i % 4) * N;
            rg[4 * i] = (p + at[0]) as u8;
            rg[4 * i + 2] = (p + at[1]) as u8;
            b0[4 * i] = (p + at[2]) as u8;
        }
        let rg = _mm256_loadu_si256(rg.as_ptr() as *const __m256i);
        let b0 = _mm256_loadu_si256(b0.as_ptr() as *const __m256i);
        let w_rg = _mm256_set1_epi32((k.w[0] as u16 as u32 | (k.w[1] as u16 as u32) << 16) as i32);
        let w_b = _mm256_set1_epi32(k.w[2] as u16 as i32);
        let add = _mm256_set1_epi32(if half { 2 * k.add } else { k.add });
        let sums = |p: *const u8| {
            let lo = _mm_loadu_si128(p as *const __m128i);
            let hi = _mm_loadu_si128(p.add(4 * N) as *const __m128i);
            let v = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
            let a = _mm256_madd_epi16(_mm256_shuffle_epi8(v, rg), w_rg);
            _mm256_add_epi32(a, _mm256_madd_epi16(_mm256_shuffle_epi8(v, b0), w_b))
        };
        // every step makes eight samples of `step` pixels
        let step = if half { 16 } else { 8 };
        let mut done = 0;
        let mut p = 0;
        // (the last load ends 4 N + 16 bytes behind the start of its eight pixels)
        while done + 8 <= out.len() && (p + step - 8) * N + 4 * N + 16 <= px.len() {
            let s = px.as_ptr().add(p * N);
            let v = if half {
                // sums of neighbours, in the order 0 1 4 5 2 3 6 7
                let v = _mm256_hadd_epi32(sums(s), sums(s.add(8 * N)));
                let v = _mm256_permute4x64_epi64::<0b11_01_10_00>(v);
                _mm256_srai_epi32::<10>(_mm256_add_epi32(v, add))
            } else {
                _mm256_srai_epi32::<9>(_mm256_add_epi32(sums(s), add))
            };
            let v = _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
            _mm_storeu_si128(out.as_mut_ptr().add(done) as *mut __m128i, v);
            done += 8;
            p += step;
        }
        done
    }

    #[inline(always)]
    unsafe fn collect(f: &HFilter8, src: *const u8, b: usize, q: usize) -> __m128i {
        if f.wide {
            let at =
                |k: usize| (src.add(*f.base.get_unchecked(4 * b + k) as usize + 4 * q) as *const i32).read_unaligned();
            _mm_set_epi32(at(3), at(2), at(1), at(0))
        } else {
            let v = _mm_loadu_si128(src.add(*f.base.get_unchecked(b) as usize + 4 * q) as *const __m128i);
            _mm_shuffle_epi8(v, _mm_loadu_si128(f.pick.get_unchecked(b).as_ptr() as *const __m128i))
        }
    }

    /// # Safety
    /// See [`HFilter8::run`]; the CPU must have AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn h8_avx2(f: &HFilter8, src: &[u8], out: &mut [i16]) {
        let (sp, op) = (src.as_ptr(), out.as_mut_ptr());
        let n = f.quads;
        let mut from = 0;
        if let Some(p) = &f.pairs {
            for ((base, pick), c) in p.blocks.iter().zip(p.coef.chunks_exact(p.n)) {
                let pick = _mm256_loadu_si256(pick.as_ptr() as *const __m256i);
                let (lo, hi) = (sp.add(base[0] as usize), sp.add(base[1] as usize));
                let mut acc = _mm256_setzero_si256();
                for (q, c) in c.iter().enumerate() {
                    let v = _mm_loadu_si128(lo.add(2 * q) as *const __m128i);
                    let v = if p.near {
                        _mm256_broadcastsi128_si256(v)
                    } else {
                        let hi = _mm_loadu_si128(hi.add(2 * q) as *const __m128i);
                        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(v), hi)
                    };
                    let v = _mm256_shuffle_epi8(v, pick);
                    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(v, _mm256_loadu_si256(c.as_ptr() as *const __m256i)));
                }
                let v = _mm256_srai_epi32::<7>(acc);
                let v = _mm_packs_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256::<1>(v));
                _mm_storeu_si128(op.add(4 * from) as *mut __m128i, v);
                from += 2;
            }
        }
        let mut c = f.coef.as_ptr().add(16 * n * from);
        for b in from..f.out_len() / 4 {
            let mut acc = _mm256_setzero_si256();
            for q in 0..n {
                let s = _mm256_cvtepu8_epi16(collect(f, sp, b, q));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(s, _mm256_loadu_si256(c as *const __m256i)));
                c = c.add(16);
            }
            let v = _mm_hadd_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256::<1>(acc));
            let v = _mm_srai_epi32::<7>(v);
            _mm_storel_epi64(op.add(4 * b) as *mut __m128i, _mm_packs_epi32(v, v));
        }
    }

    /// Whole groups of 32 pixels of [`super::weigh8`]; returns how many pixels.
    ///
    /// # Safety
    /// `N` is 3 or 4, `px` holds a pixel for every byte of `out`; the CPU must have AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn weigh8<const N: usize>(px: &[u8], at: [usize; 3], w: [i16; 3], add: i32, out: &mut [u8]) -> usize {
        // (see `weigh`)
        let mut rg = [0x80u8; 32];
        let mut b0 = [0x80u8; 32];
        for i in 0..8 {
            let p = (i % 4) * N;
            rg[4 * i] = (p + at[0]) as u8;
            rg[4 * i + 2] = (p + at[1]) as u8;
            b0[4 * i] = (p + at[2]) as u8;
        }
        let rg = _mm256_loadu_si256(rg.as_ptr() as *const __m256i);
        let b0 = _mm256_loadu_si256(b0.as_ptr() as *const __m256i);
        let (w_rg, w_b) = (both([w[0], w[1]]), both([w[2], 0]));
        let add = _mm256_set1_epi32(add);
        let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let mut done = 0;
        // (the last load ends 28 N + 16 bytes behind the start of its 32 pixels)
        while done + 32 <= out.len() && (done + 28) * N + 16 <= px.len() {
            let mut s = [add; 4];
            for (i, s) in s.iter_mut().enumerate() {
                let p = px.as_ptr().add((done + 8 * i) * N);
                let lo = _mm_loadu_si128(p as *const __m128i);
                let hi = _mm_loadu_si128(p.add(4 * N) as *const __m128i);
                let v = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
                let a = _mm256_madd_epi16(_mm256_shuffle_epi8(v, rg), w_rg);
                let b = _mm256_madd_epi16(_mm256_shuffle_epi8(v, b0), w_b);
                *s = _mm256_srai_epi32::<15>(_mm256_add_epi32(_mm256_add_epi32(a, b), add));
            }
            let v = _mm256_packus_epi16(_mm256_packs_epi32(s[0], s[1]), _mm256_packs_epi32(s[2], s[3]));
            let v = _mm256_permutevar8x32_epi32(v, order);
            _mm256_storeu_si256(out.as_mut_ptr().add(done) as *mut __m256i, v);
            done += 32;
        }
        done
    }

    /// Whole groups of 16 pixels of [`super::weigh_pair`]; returns how many samples each
    /// component got.
    ///
    /// # Safety
    /// `N` is 3 or 4, `px` holds two pixels for every sample of both outputs; the CPU must
    /// have AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn weigh_pair<const N: usize>(
        px: &[u8],
        at: [usize; 3],
        k: &[Weights; 2],
        out: [&mut [i16]; 2],
    ) -> usize {
        // per lane two pairs of pixels: R R G G B B - - R R G G B B - -
        let mut pick = [0x80u8; 32];
        for (j, o) in pick.iter_mut().enumerate() {
            let (pair, j) = ((j % 16) / 8, j % 8);
            if j < 6 {
                *o = ((2 * pair + j % 2) * N + at[j / 2]) as u8;
            }
        }
        let pick = _mm256_loadu_si256(pick.as_ptr() as *const __m256i);
        let ones = _mm256_set1_epi8(1);
        let w = [k[0].w, k[1].w].map(|w| {
            let v = _mm_setr_epi16(w[0], w[1], w[2], 0, w[0], w[1], w[2], 0);
            _mm256_broadcastsi128_si256(v)
        });
        let add = [_mm256_set1_epi32(2 * k[0].add), _mm256_set1_epi32(2 * k[1].add)];
        let n = out[0].len().min(out[1].len());
        let op = out.map(|o| o.as_mut_ptr());
        let sums = |p: *const u8| {
            let lo = _mm_loadu_si128(p as *const __m128i);
            let hi = _mm_loadu_si128(p.add(4 * N) as *const __m128i);
            let v = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi);
            _mm256_maddubs_epi16(_mm256_shuffle_epi8(v, pick), ones)
        };
        let mut done = 0;
        // (the last load ends 12 N + 16 bytes behind the start of its 16 pixels)
        while done + 8 <= n && (2 * done + 12) * N + 16 <= px.len() {
            let p = px.as_ptr().add(2 * done * N);
            let (a, b) = (sums(p), sums(p.add(8 * N)));
            let mut s = [ones; 2];
            for i in 0..2 {
                let v = _mm256_hadd_epi32(_mm256_madd_epi16(a, w[i]), _mm256_madd_epi16(b, w[i]));
                s[i] = _mm256_srai_epi32::<10>(_mm256_add_epi32(v, add[i]));
            }
            // samples 0 1 4 5 of both and 2 3 6 7 of both, to one component per lane
            let v = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packs_epi32(s[0], s[1]));
            let v = _mm256_shuffle_epi32::<0b11_01_10_00>(v);
            _mm_storeu_si128(op[0].add(done) as *mut __m128i, _mm256_castsi256_si128(v));
            _mm_storeu_si128(op[1].add(done) as *mut __m128i, _mm256_extracti128_si256::<1>(v));
            done += 8;
        }
        done
    }

    /// Whole groups of 32 samples of [`super::v8_folded`]; returns how many samples.
    ///
    /// # Safety
    /// The rows hold `out.len()` samples; the CPU must have AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn v8_folded(taps: &[VFold<'_>], dither: &[u8; 8], out: &mut [u8]) -> usize {
        let whole = out.len() / 32 * 32;
        let (d_lo, d_hi) = dither_avx(dither);
        for x in (0..whole).step_by(32) {
            let mut acc = [d_lo, d_hi, d_lo, d_hi];
            for t in taps.chunks(2) {
                let c = both([t[0].2, t.get(1).map_or(0, |t| t.2)]);
                for h in 0..2 {
                    let at = |r: &[i16]| _mm256_loadu_si256(r.as_ptr().add(x + 16 * h) as *const __m256i);
                    let a = _mm256_add_epi16(at(t[0].0), at(t[0].1));
                    let b = t.get(1).map_or(a, |t| _mm256_add_epi16(at(t.0), at(t.1)));
                    acc[2 * h] = _mm256_add_epi32(acc[2 * h], _mm256_madd_epi16(_mm256_unpacklo_epi16(a, b), c));
                    acc[2 * h + 1] =
                        _mm256_add_epi32(acc[2 * h + 1], _mm256_madd_epi16(_mm256_unpackhi_epi16(a, b), c));
                }
            }
            let a = _mm256_packs_epi32(_mm256_srai_epi32::<19>(acc[0]), _mm256_srai_epi32::<19>(acc[1]));
            let b = _mm256_packs_epi32(_mm256_srai_epi32::<19>(acc[2]), _mm256_srai_epi32::<19>(acc[3]));
            let v = _mm256_permute4x64_epi64::<0b11_01_10_00>(_mm256_packus_epi16(a, b));
            _mm256_storeu_si256(out.as_mut_ptr().add(x) as *mut __m256i, v);
        }
        whole
    }

    /// Two rows through a filter of `N` pairs of taps (0: of any number), their results
    /// alternating.
    ///
    /// # Safety
    /// The rows hold `p.reach()` samples, `out` 16 per block; the CPU must have AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn h8_woven<const N: usize, const NEAR: bool>(p: &Pairs, src: [&[u8]; 2], out: &mut [i16]) {
        let src = src.map(|s| s.as_ptr());
        let mut op = out.as_mut_ptr() as *mut __m256i;
        let n = if N == 0 { p.n } else { N };
        let near = p.near && (NEAR || N == 0);
        let mut c = p.coef.as_ptr() as *const __m256i;
        // samples 0 to 3 of both rows, in turn
        let weave = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15));
        for (base, pick) in &p.blocks {
            let pick = _mm256_loadu_si256(pick.as_ptr() as *const __m256i);
            let mut acc = [_mm256_setzero_si256(); 2];
            for q in 0..n {
                let w = _mm256_loadu_si256(c.add(q));
                for (acc, src) in acc.iter_mut().zip(src) {
                    let v = _mm_loadu_si128(src.add(base[0] as usize + 2 * q) as *const __m128i);
                    let v = if near {
                        _mm256_broadcastsi128_si256(v)
                    } else {
                        let hi = _mm_loadu_si128(src.add(base[1] as usize + 2 * q) as *const __m128i);
                        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(v), hi)
                    };
                    let v = _mm256_madd_epi16(_mm256_shuffle_epi8(v, pick), w);
                    *acc = if q == 0 { v } else { _mm256_add_epi32(*acc, v) };
                }
            }
            c = c.add(n);
            let v = _mm256_packs_epi32(_mm256_srai_epi32::<7>(acc[0]), _mm256_srai_epi32::<7>(acc[1]));
            _mm256_storeu_si256(op, _mm256_shuffle_epi8(v, weave));
            op = op.add(1);
        }
    }

    /// The sums of eight outputs starting with the `x`th.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn woven_sum<const N: usize>(
        rows: &[*const i16; N],
        cs: &[__m256i; N],
        start: __m256i,
        x: usize,
    ) -> __m256i {
        let mut acc = start;
        for k in 0..N {
            let v = _mm256_loadu_si256(rows[k].add(2 * x) as *const __m256i);
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(v, cs[k]));
        }
        acc
    }

    #[target_feature(enable = "avx2")]
    unsafe fn v8_woven_fixed<const N: usize>(taps: &[VPair<'_>], dither: &[u8; 8], out: &mut [u8]) {
        let rows: [*const i16; N] = core::array::from_fn(|k| taps[k].0.as_ptr());
        let mut cs = [_mm256_setzero_si256(); N];
        for (c, t) in cs.iter_mut().zip(taps) {
            *c = both(t.1);
        }
        let d = _mm256_slli_epi32::<12>(_mm256_cvtepu8_epi32(_mm_loadl_epi64(dither.as_ptr() as *const __m128i)));
        let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let block = |x: usize| {
            let mut s = [d; 4];
            for (i, s) in s.iter_mut().enumerate() {
                *s = _mm256_srai_epi32::<19>(woven_sum(&rows, &cs, d, x + 8 * i));
            }
            let v = _mm256_packus_epi16(_mm256_packs_epi32(s[0], s[1]), _mm256_packs_epi32(s[2], s[3]));
            _mm256_permutevar8x32_epi32(v, order)
        };
        let whole = out.len() / 32 * 32;
        for x in (0..whole).step_by(32) {
            _mm256_storeu_si256(out.as_mut_ptr().add(x) as *mut __m256i, block(x));
        }
        let rest = &mut out[whole..];
        if !rest.is_empty() {
            let mut last = [0u8; 32];
            _mm256_storeu_si256(last.as_mut_ptr() as *mut __m256i, block(whole));
            rest.copy_from_slice(&last[..rest.len()]);
        }
    }

    /// The two weights of a pair, everywhere.
    #[inline]
    #[target_feature(enable = "avx2")]
    fn both(c: [i16; 2]) -> __m256i {
        _mm256_set1_epi32((c[0] as u16 as u32 | (c[1] as u16 as u32) << 16) as i32)
    }

    /// # Safety
    /// See [`super::v8_woven`]; the CPU must have AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn v8_woven(taps: &[VPair<'_>], dither: &[u8; 8], out: &mut [u8]) {
        macro_rules! go {
            ($($n:literal)*) => {
                match taps.len() {
                    $($n => v8_woven_fixed::<$n>(taps, dither, out),)*
                    _ => {
                        for (x, o) in out.iter_mut().enumerate() {
                            let mut v = (dither[x & 7] as i32) << 12;
                            for (r, c) in taps {
                                v += r[2 * x] as i32 * c[0] as i32 + r[2 * x + 1] as i32 * c[1] as i32;
                            }
                            *o = (v >> 19).clamp(0, 255) as u8;
                        }
                    }
                }
            };
        }
        go!(1 2 3 4 5 6 7 8 9 10 11 12)
    }

    /// # Safety
    /// See [`super::v32_woven`]; the CPU must have AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn v32_woven(taps: &[VPair<'_>], round: i32, shift: u32, out: &mut [i32]) {
        let (round, shift) = (_mm256_set1_epi32(round), _mm_cvtsi32_si128(shift as i32));
        for (i, o) in out.chunks_mut(8).enumerate() {
            let mut a = round;
            for (r, c) in taps {
                let v = _mm256_loadu_si256(r.as_ptr().add(16 * i) as *const __m256i);
                a = _mm256_add_epi32(a, _mm256_madd_epi16(v, both(*c)));
            }
            let v = _mm256_sra_epi32(a, shift);
            if o.len() == 8 {
                _mm256_storeu_si256(o.as_mut_ptr() as *mut __m256i, v);
            } else {
                let mut last = [0i32; 8];
                _mm256_storeu_si256(last.as_mut_ptr() as *mut __m256i, v);
                o.copy_from_slice(&last[..o.len()]);
            }
        }
    }

    /// # Safety
    /// See [`super::v16_woven`]; the CPU must have AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn v16_woven(taps: &[VPair<'_>], round: i32, out: &mut [i16]) {
        let round = _mm256_set1_epi32(round);
        for (i, o) in out.chunks_mut(16).enumerate() {
            let (mut a, mut b) = (round, round);
            for (r, c) in taps {
                let (c, r) = (both(*c), r.as_ptr().add(32 * i) as *const __m256i);
                a = _mm256_add_epi32(a, _mm256_madd_epi16(_mm256_loadu_si256(r), c));
                b = _mm256_add_epi32(b, _mm256_madd_epi16(_mm256_loadu_si256(r.add(1)), c));
            }
            let v = _mm256_packs_epi32(_mm256_srai_epi32::<19>(a), _mm256_srai_epi32::<19>(b));
            let v = _mm256_permute4x64_epi64::<0b11_01_10_00>(v);
            if o.len() == 16 {
                _mm256_storeu_si256(o.as_mut_ptr() as *mut __m256i, v);
            } else {
                let mut last = [0i16; 16];
                _mm256_storeu_si256(last.as_mut_ptr() as *mut __m256i, v);
                o.copy_from_slice(&last[..o.len()]);
            }
        }
    }

    /// # Safety
    /// See [`HFilter8::run`]; the CPU must have SSSE3.
    #[target_feature(enable = "ssse3")]
    pub unsafe fn h8_ssse3(f: &HFilter8, src: &[u8], out: &mut [i16]) {
        let (sp, op) = (src.as_ptr(), out.as_mut_ptr());
        let n = f.quads;
        let zero = _mm_setzero_si128();
        let mut c = f.coef.as_ptr();
        for b in 0..f.out_len() / 4 {
            let (mut a0, mut a1) = (zero, zero);
            for q in 0..n {
                let s = collect(f, sp, b, q);
                let (s0, s1) = (_mm_unpacklo_epi8(s, zero), _mm_unpackhi_epi8(s, zero));
                a0 = _mm_add_epi32(a0, _mm_madd_epi16(s0, _mm_loadu_si128(c as *const __m128i)));
                a1 = _mm_add_epi32(a1, _mm_madd_epi16(s1, _mm_loadu_si128(c.add(8) as *const __m128i)));
                c = c.add(16);
            }
            let v = _mm_srai_epi32::<7>(_mm_hadd_epi32(a0, a1));
            _mm_storel_epi64(op.add(4 * b) as *mut __m128i, _mm_packs_epi32(v, v));
        }
    }

    macro_rules! vertical {
        ($name:ident, $feature:literal, $step:literal, $reg:ty, $load:ident, $zero:ident, $set:ident, $lo:ident,
         $hi:ident, $madd:ident, $add:ident, $sra:ident, $packs:ident, $packus:ident, $store:ident, $dither:ident,
         $fix:expr) => {
            /// # Safety
            /// Every row of `taps` holds `out.len()` samples, at least one full step; the
            /// CPU must have the feature.
            #[target_feature(enable = $feature)]
            pub unsafe fn $name(taps: &[VTap<'_>], dither: &[u8; 8], out: &mut [u8]) {
                let n = out.len();
                let dp = out.as_mut_ptr();
                let half = $step / 2;
                // the dither in the order the interleaved halves come out
                let (d_lo, d_hi) = $dither(dither);
                let mut x = 0;
                loop {
                    if x + $step > n {
                        break;
                    }
                    let mut acc = [d_lo, d_hi, d_lo, d_hi];
                    let mut k = 0;
                    while k < taps.len() {
                        let (r0, c0) = taps[k];
                        let (r1, c1) = if k + 1 < taps.len() { taps[k + 1] } else { (r0, 0) };
                        let c = $set((c0 as u16 as u32 | (c1 as u16 as u32) << 16) as i32);
                        for h in 0..2 {
                            let a = $load(r0.as_ptr().add(x + h * half) as *const $reg);
                            let b = $load(r1.as_ptr().add(x + h * half) as *const $reg);
                            acc[2 * h] = $add(acc[2 * h], $madd($lo(a, b), c));
                            acc[2 * h + 1] = $add(acc[2 * h + 1], $madd($hi(a, b), c));
                        }
                        k += 2;
                    }
                    let a = $packs($sra::<19>(acc[0]), $sra::<19>(acc[1]));
                    let b = $packs($sra::<19>(acc[2]), $sra::<19>(acc[3]));
                    $store(dp.add(x) as *mut $reg, $fix($packus(a, b)));
                    x += $step;
                }
                for x in x..n {
                    let mut v = (dither[x & 7] as i32) << 12;
                    for (r, c) in taps {
                        v += *r.get_unchecked(x) as i32 * *c as i32;
                    }
                    *dp.add(x) = (v >> 19).clamp(0, 255) as u8;
                }
            }
        };
    }

    macro_rules! vertical_high {
        ($name:ident, $feature:literal, $step:literal, $reg:ty, $load:ident, $set:ident, $mulhi:ident, $add:ident,
         $sra:ident, $packus:ident, $store:ident, $lanes:expr, $fix:expr) => {
            /// Whole steps of [`super::v8_high`]; returns the samples done.
            ///
            /// # Safety
            /// Every row of `taps` holds `out.len()` samples; the CPU must have the feature.
            #[target_feature(enable = $feature)]
            pub unsafe fn $name(taps: &[VTap<'_>], add: &[i16; 8], out: &mut [u8]) -> usize {
                let whole = out.len() / $step * $step;
                let add: $reg = $lanes(_mm_loadu_si128(add.as_ptr() as *const __m128i));
                for x in (0..whole).step_by($step) {
                    let mut acc = [add; 2];
                    for (r, c) in taps {
                        let c = $set(*c);
                        for (h, acc) in acc.iter_mut().enumerate() {
                            let v = $load(r.as_ptr().add(x + h * ($step / 2)) as *const $reg);
                            *acc = $add(*acc, $mulhi(v, c));
                        }
                    }
                    let v = $packus($sra::<3>(acc[0]), $sra::<3>(acc[1]));
                    $store(out.as_mut_ptr().add(x) as *mut $reg, $fix(v));
                }
                whole
            }
        };
    }
    vertical_high!(
        v8_high_sse2,
        "sse2",
        16,
        __m128i,
        _mm_loadu_si128,
        _mm_set1_epi16,
        _mm_mulhi_epi16,
        _mm_add_epi16,
        _mm_srai_epi16,
        _mm_packus_epi16,
        _mm_storeu_si128,
        |v| v,
        |v| v
    );
    vertical_high!(
        v8_high_avx2,
        "avx2",
        32,
        __m256i,
        _mm256_loadu_si256,
        _mm256_set1_epi16,
        _mm256_mulhi_epi16,
        _mm256_add_epi16,
        _mm256_srai_epi16,
        _mm256_packus_epi16,
        _mm256_storeu_si256,
        |v| _mm256_broadcastsi128_si256(v),
        |v| _mm256_permute4x64_epi64::<0b11_01_10_00>(v)
    );

    /// `N`: the number of pairs, 0 for any.
    #[target_feature(enable = "avx2")]
    unsafe fn v8_high_woven_fixed<const N: usize>(taps: &[VPair<'_>], add: &[i16; 8], out: &mut [u8]) {
        let taps = if N == 0 { taps } else { &taps[..N] };
        // the weights beside each other, so that the loop below reads nothing else
        let mut few = [(core::ptr::null(), _mm256_setzero_si256()); N];
        for (f, (r, c)) in few.iter_mut().zip(taps) {
            *f = (r.as_ptr(), both(*c));
        }
        // (into the sums of the first rows of the pairs, which meet those of the second in the end)
        let add = _mm256_and_si256(
            _mm256_cvtepi16_epi32(_mm_loadu_si128(add.as_ptr() as *const __m128i)),
            _mm256_set1_epi32(0xffff),
        );
        let order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let sum = |x: usize| {
            let mut s = add;
            let mut more = |r: *const i16, c: __m256i| {
                s = _mm256_add_epi16(s, _mm256_mulhi_epi16(_mm256_loadu_si256(r.add(2 * x) as *const __m256i), c));
            };
            if N == 0 {
                taps.iter().for_each(|(r, c)| more(r.as_ptr(), both(*c)));
            } else {
                few.iter().for_each(|(r, c)| more(*r, *c));
            }
            s
        };
        let block = |x: usize| {
            let (a, b) = (_mm256_hadd_epi16(sum(x), sum(x + 8)), _mm256_hadd_epi16(sum(x + 16), sum(x + 24)));
            let v = _mm256_packus_epi16(_mm256_srai_epi16::<3>(a), _mm256_srai_epi16::<3>(b));
            _mm256_permutevar8x32_epi32(v, order)
        };
        let whole = out.len() / 32 * 32;
        for x in (0..whole).step_by(32) {
            _mm256_storeu_si256(out.as_mut_ptr().add(x) as *mut __m256i, block(x));
        }
        let rest = &mut out[whole..];
        if !rest.is_empty() {
            let mut last = [0u8; 32];
            _mm256_storeu_si256(last.as_mut_ptr() as *mut __m256i, block(whole));
            rest.copy_from_slice(&last[..rest.len()]);
        }
    }

    /// # Safety
    /// See [`super::v8_high_woven`]; the CPU must have AVX2.
    #[target_feature(enable = "avx2")]
    pub unsafe fn v8_high_woven(taps: &[VPair<'_>], add: &[i16; 8], out: &mut [u8]) {
        match taps.len() {
            1 => v8_high_woven_fixed::<1>(taps, add, out),
            2 => v8_high_woven_fixed::<2>(taps, add, out),
            3 => v8_high_woven_fixed::<3>(taps, add, out),
            4 => v8_high_woven_fixed::<4>(taps, add, out),
            5 => v8_high_woven_fixed::<5>(taps, add, out),
            6 => v8_high_woven_fixed::<6>(taps, add, out),
            _ => v8_high_woven_fixed::<0>(taps, add, out),
        }
    }

    #[inline(always)]
    unsafe fn dither_sse(d: &[u8; 8]) -> (__m128i, __m128i) {
        let v = |k: usize| (d[k] as i32) << 12;
        (_mm_set_epi32(v(3), v(2), v(1), v(0)), _mm_set_epi32(v(7), v(6), v(5), v(4)))
    }

    #[inline(always)]
    unsafe fn dither_avx(d: &[u8; 8]) -> (__m256i, __m256i) {
        // each 128-bit lane holds eight samples: both lanes start at a multiple of eight
        let v = |k: usize| (d[k] as i32) << 12;
        (
            _mm256_set_epi32(v(3), v(2), v(1), v(0), v(3), v(2), v(1), v(0)),
            _mm256_set_epi32(v(7), v(6), v(5), v(4), v(7), v(6), v(5), v(4)),
        )
    }

    vertical!(
        v8_ssse3,
        "ssse3",
        16,
        __m128i,
        _mm_loadu_si128,
        _mm_setzero_si128,
        _mm_set1_epi32,
        _mm_unpacklo_epi16,
        _mm_unpackhi_epi16,
        _mm_madd_epi16,
        _mm_add_epi32,
        _mm_srai_epi32,
        _mm_packs_epi32,
        _mm_packus_epi16,
        _mm_storeu_si128,
        dither_sse,
        |v| v
    );
    vertical!(
        v8_avx2,
        "avx2",
        32,
        __m256i,
        _mm256_loadu_si256,
        _mm256_setzero_si256,
        _mm256_set1_epi32,
        _mm256_unpacklo_epi16,
        _mm256_unpackhi_epi16,
        _mm256_madd_epi16,
        _mm256_add_epi32,
        _mm256_srai_epi32,
        _mm256_packs_epi32,
        _mm256_packus_epi16,
        _mm256_storeu_si256,
        dither_avx,
        |v| _mm256_permute4x64_epi64::<0b11_01_10_00>(v)
    );
}

#[cfg(test)]
mod tests {
    use super::super::filter::{build, Geometry, Kernel};
    use super::*;
    use crate::cpu;

    struct Rng(u32);
    impl Rng {
        fn next(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
            self.0 >> 8
        }
    }

    /// The vector forms of the horizontal pass against the definition.
    #[test]
    fn horizontal_kernels_agree() {
        let mut r = Rng(5);
        for k in [Kernel::DEFAULT, Kernel::Lanczos(3.0), Kernel::Bilinear, Kernel::Point, Kernel::Spline, Kernel::Area]
        {
            for (sw, dw) in [(64, 43), (43, 64), (100, 100), (333, 50), (7, 30), (640, 41), (200, 100), (3, 9)] {
                let a = build(Geometry { src: sw, dst: dw, src_pos: 64, dst_pos: 128 }, k, 1 << 14, 4).unwrap();
                let f = HFilter8::new(&a);
                for extreme in [false, true] {
                    let mut src: Vec<u8> =
                        (0..sw).map(|_| if extreme { (r.next() & 1) as u8 * 255 } else { r.next() as u8 }).collect();
                    let want: Vec<i16> = (0..dw)
                        .map(|i| {
                            let v: i32 = (0..a.taps)
                                .map(|t| src[a.pos[i] as usize + t] as i32 * a.coef[i * a.taps + t] as i32)
                                .sum();
                            (v >> 7).min(32767) as i16
                        })
                        .collect();
                    src.resize(sw + PADDING, 77);
                    let mut out = vec![0i16; f.out_len()];
                    f.run_portable(&src, &mut out);
                    assert_eq!(out[..dw], want[..], "{k:?} {sw}->{dw} portable");
                    for t in cpu::available() {
                        out.fill(0);
                        f.run(t, &src, &mut out);
                        assert_eq!(out[..dw], want[..], "{k:?} {sw}->{dw} {t:?}");
                        let (mut a, mut b) = (vec![0; f.out_len()], vec![0; f.out_len()]);
                        let blank = vec![0u8; src.len()];
                        f.run2(t, [&blank, &src], [&mut a, &mut b]);
                        assert!(a.iter().all(|v| *v == 0) && b[..dw] == want[..], "{k:?} {sw}->{dw} {t:?} pair");
                        let mut both = vec![0; 2 * f.out_len()];
                        f.run_woven(t, [&src, &blank], &mut both);
                        let ok = |x: usize| both[2 * x] == want[x] && both[2 * x + 1] == 0;
                        assert!((0..dw).all(ok), "{k:?} {sw}->{dw} {t:?} woven");
                    }
                    #[cfg(target_arch = "aarch64")]
                    {
                        out.fill(0);
                        unsafe { neon::h8_mul(&f, &src, &mut out) };
                        assert_eq!(out[..dw], want[..], "{k:?} {sw}->{dw} mul");
                        if std::arch::is_aarch64_feature_detected!("dotprod") {
                            out.fill(0);
                            unsafe { neon::h8_dot::<false, 1>(&f, [&src], [&mut out]) };
                            assert_eq!(out[..dw], want[..], "{k:?} {sw}->{dw} dot");
                        }
                    }
                    // the 16-bit pass with the same samples and shift gives the same
                    let wide: Vec<i16> = src.iter().map(|v| *v as i16).collect();
                    for t in cpu::available() {
                        h16(t, &a, 0, &wide, 0, 7, &mut out[..dw]);
                        assert_eq!(out[..dw], want[..], "{k:?} {sw}->{dw} 16 bit {t:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn wide_samples_agree() {
        let mut r = Rng(5);
        for (dw, taps, step, most) in
            [(64, 4, 0.7, 4), (61, 8, 1.5, 6), (40, 8, 2.0, 8), (33, 12, 1.9, 9), (24, 12, 3.1, 12)]
        {
            let sw = (dw as f64 * step) as usize + taps;
            let pos: Vec<u32> = (0..dw).map(|i| (i as f64 * step) as u32).collect();
            let mut coef = vec![0i16; dw * taps];
            for row in coef.chunks_exact_mut(taps) {
                let from = r.next() as usize % (taps - most + 1);
                row[from..from + most].fill_with(|| (r.next() % 2000) as i16 - 300);
            }
            let f = HFilter16::new(Axis { taps, pos, coef, identity: false, copies: false });
            let src: Vec<i16> = (0..sw).map(|_| r.next() as i16).collect();
            for (add, shift) in [(0, 15), (1 << 29, 15)] {
                let mut want = vec![0; dw];
                h16_portable((&f.axis.pos, &f.axis.coef, taps), &src, add, shift, &mut want);
                for t in cpu::available() {
                    let mut got = vec![0; dw];
                    f.run(t, &src, add, shift, &mut got);
                    assert_eq!(got, want, "{dw} {taps} {step} {t:?}");
                }
            }
        }
    }

    #[test]
    fn sums_around_a_row() {
        let mut r = Rng(3);
        for extreme in [false, true] {
            let rows: Vec<Vec<i16>> = (0..6)
                .map(|_| {
                    let top =
                        |r: &mut Rng| if extreme { (r.next() & 1) as i16 * 32767 } else { (r.next() % 32768) as i16 };
                    (0..100).map(|_| top(&mut r)).collect()
                })
                .collect();
            for weights in [
                &[4096][..],
                &[2048, 2048],
                &[2047, 2049],
                &[4095, 1],
                &[1000, 2000, 1096],
                &[-300, 2348, 2300, -252],
                &[-300, 2000, 2047, 349],
                &[10, 700, 1338, 1338, 700, 10],
                &[-200, 1900, 1900, -200, 696],
                &[-900, 2200, 2200, -900, 1496],
                &[-1000, 5096],
            ] {
                let taps: Vec<VTap<'_>> = rows.iter().map(|r| &r[..]).zip(weights.iter().copied()).collect();
                let around = Rows::around(&List::collect((&[][..], 0), taps.iter().copied()));
                assert_eq!(around.is_some(), *weights != [-900, 2200, 2200, -900, 1496], "{weights:?}");
                let Some(around) = around else { continue };
                for n in [3, 16, 47, 64, 99] {
                    for dither in [[64u8; 8], [0; 8], [0, 9, 127, 3, 64, 1, 77, 100]] {
                        let (mut want, mut got) = (vec![0; n], vec![0; n]);
                        v8_portable(&taps, &dither, &mut want);
                        for t in cpu::available() {
                            around.v8(t, &dither, &mut got);
                            assert_eq!(got, want, "{weights:?} {n} {t:?}");
                        }
                    }
                    let (mut want, mut got) = (vec![0; n], vec![0; n]);
                    v32(Tier::Scalar, &taps, 5, 3, &mut want);
                    around.v32(Tier::Scalar, 5, 3, &mut got);
                    assert_eq!(got, want, "{weights:?}");
                }
            }
        }
    }

    #[test]
    fn ramps_and_interleaving() {
        let mut r = Rng(11);
        let k = Ramp::new(10773, -1304482, [89831, -22049, -45756, 113538]);
        assert!(k.quick.is_some());
        for n in [1usize, 2, 15, 16, 17, 32, 47, 200] {
            let y: Vec<i16> = (0..n).map(|_| (r.next() % 300) as i16 - 20).collect();
            let half = n.div_ceil(2);
            let (u, v): (Vec<u8>, Vec<u8>) = (0..half).map(|_| (r.next() as u8, r.next() as u8)).unzip();
            let (mut a, mut b, mut c) = (vec![0u8; n], vec![0u8; n], vec![0u8; n]);
            ramp(&k, &y, &u, &v, [&mut a, &mut b, &mut c]);
            let off = |c: u8, i: usize| ((c as i32 * k.shift[i]) >> 16) - (k.shift[i] >> 9);
            for x in 0..n {
                let (u, v) = (u[x / 2], v[x / 2]);
                for (got, o) in [(a[x], off(v, 0)), (b[x], off(u, 1) + off(v, 2)), (c[x], off(u, 3))] {
                    let i = y[x] as i32 + o;
                    assert_eq!(got as i32, (i + ((i * k.frac as i32 + k.add) >> 16)).clamp(0, 255), "{x} of {n}");
                }
            }
            let mut px = vec![0u8; 3 * n];
            interleave([&a[..], &b[..], &c[..]], &mut px);
            assert!((0..n).all(|x| px[3 * x..][..3] == [a[x], b[x], c[x]]), "{n}");
            let mut px = vec![0u8; 4 * n];
            interleave([&a[..], &b[..], &c[..], &a[..]], &mut px);
            assert!((0..n).all(|x| px[4 * x..][..4] == [a[x], b[x], c[x], a[x]]), "{n}");
        }
    }

    /// Every luma against every chroma code, for the constants of all colour matrices.
    #[test]
    fn ramps_of_all_matrices() {
        for (frac, add, shifts) in [
            (
                10773,
                -1304482,
                [
                    [100902, -12002, -29994, 118894],
                    [89830, -22050, -45757, 113537],
                    [94482, -10544, -36608, 120547],
                    [100980, -14520, -30539, 116998],
                    [89702, -21264, -45611, 114050],
                ],
            ),
            (
                0,
                32768,
                [
                    [103206, -12276, -30679, 121608],
                    [91881, -22553, -46801, 116129],
                    [96638, -10784, -37444, 123299],
                    [103285, -14851, -31236, 119668],
                    [91750, -21749, -46652, 116653],
                ],
            ),
        ] {
            for shift in shifts {
                let k = Ramp::new(frac, add, shift);
                assert!(k.quick.is_some());
                let slow = Ramp { quick: None, ..k };
                let y: Vec<i16> = (-300..=596).flat_map(|l| [l; 2]).collect();
                let y = &y[..y.len() / 16 * 16];
                for c in 0..=255u8 {
                    let (u, v) = (vec![c; y.len() / 2], vec![c.wrapping_mul(77); y.len() / 2]);
                    let run = |k: &Ramp| {
                        let mut o = [(); 3].map(|_| vec![0u8; y.len()]);
                        let [r, g, b] = &mut o;
                        ramp(k, y, &u, &v, [r, g, b]);
                        o
                    };
                    assert!(run(&k) == run(&slow), "{shift:?} {c}");
                }
            }
        }
    }

    #[test]
    fn weighted_pixels() {
        fn check<const N: usize>(r: &mut Rng) {
            let k = Weights { w: [8414, -16519, 3208], add: (16 << 15) + (1 << 8) };
            for n in [1usize, 2, 7, 8, 9, 16, 17, 31, 32, 33, 100, 129] {
                let px: Vec<u8> = (0..n * N).map(|_| r.next() as u8).collect();
                for at in [[0, 1, 2], [2, 1, 0], [N - 1, N - 2, N - 3]] {
                    let sum = |x: usize| (0..3).map(|c| px[x * N + at[c]] as i32 * k.w[c] as i32).sum::<i32>();
                    let mut out = vec![0i16; n];
                    weigh::<N>(&px, at, k, false, &mut out);
                    let want: Vec<i16> = (0..n).map(|x| ((sum(x) + k.add) >> 9) as i16).collect();
                    assert_eq!(out, want, "{n} pixels of {N} bytes {at:?}");
                    let mut out = vec![0i16; n.div_ceil(2)];
                    weigh::<N>(&px, at, k, true, &mut out);
                    let pair = |x: usize| sum(2 * x) + sum((2 * x + 1).min(n - 1));
                    let want: Vec<i16> = (0..n.div_ceil(2)).map(|x| ((pair(x) + 2 * k.add) >> 10) as i16).collect();
                    assert_eq!(out, want, "{n} pixels of {N} bytes {at:?} halved");
                    let j = Weights { w: [k.w[0], 3 - k.w[1], -k.w[2]], add: k.add };
                    let mut other = vec![0i16; n / 2];
                    weigh::<N>(&px[..n / 2 * 2 * N], at, j, true, &mut other);
                    for t in cpu::available() {
                        let (mut u, mut v) = (vec![0i16; n / 2], vec![0i16; n / 2]);
                        weigh_pair::<N>(t, &px, at, [k, j], [&mut u, &mut v]);
                        assert!(u[..] == want[..n / 2] && v == other, "{n} pixels of {N} bytes {at:?} {t:?} both");
                        let mut bytes = vec![0u8; n];
                        weigh8::<N>(t, &px, at, k, &mut bytes);
                        let ok = |x: usize| bytes[x] as i32 == ((((sum(x) + k.add) >> 9) + 32) >> 6).clamp(0, 255);
                        assert!((0..n).all(ok), "{n} pixels of {N} bytes {at:?} {t:?} at once");
                    }
                }
            }
        }
        let mut r = Rng(3);
        check::<3>(&mut r);
        check::<4>(&mut r);
    }

    #[test]
    fn picked_samples() {
        for (sw, dw) in [(640, 427), (640, 100), (64, 640), (1000, 90), (33, 21), (5, 40)] {
            let g = Geometry { src: sw, dst: dw, src_pos: 128, dst_pos: 128 };
            let a = build(g, Kernel::Point, 1 << 14, 4).unwrap();
            let row: Vec<u8> = (0..sw).map(|x| (x * 7 + x / 256) as u8).collect();
            let mut out = vec![0u8; dw];
            let want: Vec<u8> = a.pos.iter().map(|c| row[*c as usize]).collect();
            for t in cpu::available() {
                out.fill(0);
                HFilter8::new(&a).picks().unwrap().run(t, &row, &mut out);
                assert_eq!(out, want, "{sw}->{dw} {t:?}");
            }
        }
    }

    #[test]
    fn folded_rows() {
        let mut r = Rng(19);
        let dither = [36, 68, 60, 92, 34, 66, 58, 90];
        for pairs in 1..=6usize {
            for n in [1usize, 15, 16, 33, 64, 101] {
                let rows: Vec<Vec<i16>> =
                    (0..2 * pairs).map(|_| (0..n).map(|_| (r.next() % 16384) as i16).collect()).collect();
                let taps: Vec<VFold<'_>> =
                    rows.chunks(2).map(|p| (&p[0][..], &p[1][..], (r.next() % 6000) as i16 - 2400)).collect();
                let plain: Vec<VTap<'_>> = taps.iter().flat_map(|(a, b, c)| [(*a, *c), (*b, *c)]).collect();
                let mut want = vec![0u8; n];
                v8_portable(&plain, &dither, &mut want);
                for tier in cpu::available() {
                    let mut out = vec![0u8; n];
                    v8_folded(tier, &taps, &dither, &mut out);
                    assert_eq!(out, want, "{pairs} pairs, {n} samples, {tier:?}");
                }
            }
        }
    }

    #[test]
    fn vertical_kernels_agree() {
        let mut r = Rng(9);
        let dither = [36, 68, 60, 92, 34, 66, 58, 90];
        for taps in 1..=18usize {
            for n in [1usize, 7, 16, 17, 31, 40, 63, 64, 100, 171] {
                let rows: Vec<Vec<i16>> =
                    (0..taps).map(|_| (0..n).map(|_| (r.next() % 32768) as i16).collect()).collect();
                let cs: Vec<i16> = (0..taps).map(|_| (r.next() % 3000) as i16 - 1200).collect();
                let t: Vec<VTap<'_>> = rows.iter().map(|v| &v[..]).zip(cs.iter().copied()).collect();
                let mut want = vec![0u8; n];
                v8_portable(&t, &dither, &mut want);
                for tier in cpu::available() {
                    let mut out = vec![0u8; n];
                    v8(tier, &t, &dither, &mut out);
                    assert_eq!(out, want, "{taps} taps, {n} samples, {tier:?}");
                    let mut short = vec![0i16; n];
                    v16(tier, &t, 1 << 18, &mut short);
                    let blank = vec![0i16; n];
                    let woven: Vec<Vec<i16>> = rows
                        .chunks(2)
                        .map(|r| {
                            let mut v: Vec<i16> =
                                r[0].iter().zip(r.get(1).unwrap_or(&blank)).flat_map(|(a, b)| [*a, *b]).collect();
                            v.resize(2 * n.next_multiple_of(32), 99);
                            v
                        })
                        .collect();
                    let weights = cs.chunks(2).map(|c| [c[0], c.get(1).copied().unwrap_or(5)]);
                    let pairs: Vec<VPair<'_>> = woven.iter().map(|v| &v[..]).zip(weights).collect();
                    out.fill(0);
                    v8_woven(tier, &pairs, &dither, &mut out);
                    assert_eq!(out, want, "{taps} taps, {n} samples, {tier:?} woven");
                    let add = [4, 6, 5, 3, 0, 9, 7, 1];
                    let high = |x: usize| t.iter().map(|(r, c)| (r[x] as i32 * *c as i32) >> 16).sum::<i32>();
                    let high: Vec<u8> = (0..n).map(|x| ((high(x) + add[x & 7]) >> 3).clamp(0, 255) as u8).collect();
                    out.fill(0);
                    v8_high(tier, &t, &add.map(|v| v as i16), &mut out);
                    assert_eq!(out, high, "{taps} taps, {n} samples, {tier:?} high halves");
                    out.fill(0);
                    v8_high_woven(tier, &pairs, &add.map(|v| v as i16), &mut out);
                    assert_eq!(out, high, "{taps} taps, {n} samples, {tier:?} high halves, woven");
                    let mut other = vec![0i16; n];
                    v16_woven(tier, &pairs, 1 << 18, &mut other);
                    assert_eq!(other, short, "{taps} taps, {n} samples, {tier:?} woven");
                    let mut wide = vec![0i32; n];
                    v32_woven(tier, &pairs, 1 << 18, 19, &mut wide);
                    assert!(wide.iter().zip(&short).all(|(a, b)| *a == *b as i32));
                    v32(tier, &t, 1 << 18, 19, &mut wide);
                    for (x, v) in wide.iter().enumerate() {
                        let e: i32 = t.iter().map(|(r, c)| r[x] as i32 * *c as i32).sum();
                        assert_eq!(*v, (e + (1 << 18)) >> 19);
                        assert_eq!(short[x], *v as i16);
                    }
                }
            }
        }
    }
}
