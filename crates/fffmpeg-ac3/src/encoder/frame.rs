//! One AC-3 or E-AC-3 syncframe: transform, coupling, rematrixing, exponent strategies, bit
//! allocation and packing. A frame depends on nothing but its samples, so that frames
//! can be encoded in parallel.
use super::bitwriter::{BitWriter, Sink};
use crate::bitalloc::{calc_mask, calc_psd, BitAllocParams, Dba};
use crate::header::crc16;
use crate::mdct::Mdct;
use crate::tables::*;
use fffmpeg_core::{Error, Result};

/// Samples per channel of a syncframe.
pub const FRAME_SIZE: usize = 1536;
/// Samples before the frame that the first transform overlaps with: the encoder delay.
pub const OVERLAP: usize = 256;
const BLOCKS: usize = 6;
/// Channel 0 is the coupling channel, then the full bandwidth channels, then the LFE.
const MAX_CH: usize = 7;
const CPL: usize = 0;
const MAX_CPL_BANDS: usize = 18;
const REUSE: u8 = 0;
const SNR_MAX: i32 = 1023;

/// Bit stream information that is the same in every frame.
#[derive(Clone, Copy, Debug, Default)]
pub struct Metadata {
    pub center_mix: u8,
    pub surround_mix: u8,
    pub dsur_mode: u8,
    pub dialnorm: u8,
    /// `mixlevel`, `roomtyp`.
    pub production: Option<(u8, u8)>,
    pub copyright: bool,
    pub original: bool,
    /// `dmixmod`, `ltrtcmixlev`, `ltrtsurmixlev`, `lorocmixlev`, `lorosurmixlev`.
    pub xbsi1: Option<[u8; 5]>,
    /// `dsurexmod`, `dheadphonmod`, `adconvtyp`.
    pub xbsi2: Option<[u8; 3]>,
    /// E-AC-3: whether the informational metadata is sent at all.
    pub info: bool,
}

pub struct FrameConfig {
    pub acmod: u8,
    pub fbw: usize,
    pub lfe: bool,
    /// Index of the input channel of every coded channel (full bandwidth, then LFE).
    pub order: Vec<usize>,
    pub sr_code: usize,
    /// Index into [`BITRATES`].
    pub rate_index: usize,
    pub bandwidth_code: usize,
    pub rematrix: bool,
    /// `(cplbegf, cplendf)`.
    pub coupling: Option<(usize, usize)>,
    pub meta: Metadata,
    /// Bit rate in bit/s of an E-AC-3 stream; `None` for AC-3.
    pub eac3: Option<u64>,
}

impl FrameConfig {
    pub fn channels(&self) -> usize {
        self.fbw + self.lfe as usize
    }

    /// Size in 16-bit words of frame number `index`. At 44.1 kHz it varies between two
    /// values so that the average rate is exact.
    pub fn frame_words(&self, index: u64) -> usize {
        if let Some(rate) = self.eac3 {
            // rate * 96 / sample rate words on average: rounded down in the first frame,
            // then up whenever the stream is behind
            let (num, den) = (rate * 96, SAMPLE_RATES[self.sr_code] as u64);
            let total = |n: u64| if n == 0 { 0 } else { (n * num - num % den).div_ceil(den) };
            return (total(index + 1) - total(index)) as usize;
        }
        let kbps = BITRATES[self.rate_index] as u64;
        match self.sr_code {
            0 => 2 * kbps as usize,
            1 => {
                // kbps * 320 / 147 words on average: whole after 147 frames
                let i = index % 147;
                ((i + 1) * kbps * 320 / 147 - i * kbps * 320 / 147) as usize
            }
            _ => 3 * kbps as usize,
        }
    }
}

/// Exponents shared by a run of blocks of one channel, and what follows from them.
#[derive(Clone)]
struct Run {
    first: usize,
    end: usize,
    strategy: u8,
    exps: [u8; 256],
    psd: [i16; 256],
    mask: [i16; BANDS],
    bap: [u8; 256],
    /// Mantissas per quantizer.
    count: [u16; 16],
}

impl Default for Run {
    fn default() -> Run {
        Run {
            first: 0,
            end: 0,
            strategy: 1,
            exps: [0; 256],
            psd: [0; 256],
            mask: [0; BANDS],
            bap: [0; 256],
            count: [0; 16],
        }
    }
}

/// Work space of a thread.
pub struct FrameEncoder {
    mdct: Mdct,
    coeffs: Box<[[[f32; 256]; BLOCKS]; MAX_CH]>,
    /// Exponents of the coefficients themselves.
    raw: Box<[[[u8; 256]; BLOCKS]; MAX_CH]>,
    /// The same grouped.
    grouped: Vec<[Groups3; BLOCKS]>,
    short: [[bool; BLOCKS]; MAX_CH],
    runs: Vec<Vec<Run>>,
    /// Bin range of every channel.
    start: [usize; MAX_CH],
    end: [usize; MAX_CH],
    bandwidth_code: usize,
    rematrix_bands: usize,
    rematrix: [[bool; 4]; BLOCKS],
    cpl: Coupling,
    ba_codes: BaCodes,
    ba: BitAllocParams,
    snr: i32,
    /// Codes of the mantissas of a block and their widths.
    mantissas: Vec<(u16, u8)>,
}

#[derive(Default, Clone)]
struct Coupling {
    on: bool,
    begin: usize,
    sub_bands: usize,
    /// Structure bit of every sub-band after the first.
    structure: [bool; MAX_CPL_BANDS],
    bands: usize,
    /// First bin of every band and the end of the last.
    edges: [usize; MAX_CPL_BANDS + 1],
    /// Blocks in which new coordinates are sent.
    fresh: [bool; BLOCKS],
    /// `(cplcoexp, cplcomant)` per block, channel and band, and `mstrcplco`.
    coords: [[[(u8, u8); MAX_CPL_BANDS]; 6]; BLOCKS],
    master: [[u8; 6]; BLOCKS],
    /// 2/0 mode: the second channel has the opposite sign.
    phase: [bool; MAX_CPL_BANDS],
}

/// Codes of the bit allocation parameters.
#[derive(Clone, Copy)]
struct BaCodes {
    slow_decay: usize,
    fast_decay: usize,
    slow_gain: usize,
    db_per_bit: usize,
    floor: usize,
    fast_gain: usize,
}

const BA: BaCodes = BaCodes { slow_decay: 2, fast_decay: 1, slow_gain: 2, db_per_bit: 3, floor: 4, fast_gain: 4 };

/// `log2` steps of the exponent of `x` (0 for magnitudes of a half and above, at most 24).
#[inline(always)]
fn exponent(x: f32) -> u8 {
    let e = (x.to_bits() >> 23) as i32 & 0xff;
    (126 - e).clamp(0, 24) as u8
}

fn group_size(strategy: u8) -> usize {
    1 << (strategy - 1)
}

fn exp_groups(end: usize, strategy: u8) -> usize {
    let group = 3 * group_size(strategy);
    (end + group - 4) / group
}

/// Exponents of one block or run at the three resolutions: the exponent of the first bin
/// followed by those of the groups (the coupling channel has groups only). The arrays
/// have [`PAD`] entries of [`HIGH`] around them.
#[derive(Clone, Copy)]
struct Groups3 {
    one: [u8; 256 + 2 * PAD],
    two: [u8; 128 + 2 * PAD],
    four: [u8; 64 + 2 * PAD],
}

const PAD: usize = 8;
/// More than any exponent.
const HIGH: u8 = 64;

impl Groups3 {
    fn new(e: &[u8; 256], start: usize, end: usize, coupling: bool) -> Groups3 {
        let mut g = Groups3 { one: [HIGH; 256 + 2 * PAD], two: [HIGH; 128 + 2 * PAD], four: [HIGH; 64 + 2 * PAD] };
        let (mut to, mut from) = (PAD, start);
        if !coupling {
            // sent as a number of four bits
            let first = e[0].min(15);
            (g.one[PAD], g.two[PAD], g.four[PAD]) = (first, first, first);
            (to, from) = (PAD + 1, 1);
        }
        let e = &e[from..end];
        g.one[to..to + e.len()].copy_from_slice(e);
        for (o, c) in g.two[to..].iter_mut().zip(e.chunks(2)) {
            *o = c[0].min(c[c.len() - 1]);
        }
        let pairs = e.len().div_ceil(2);
        let (two, four) = (&g.two[to..to + pairs], &mut g.four[to..]);
        for (o, c) in four.iter_mut().zip(two.chunks(2)) {
            *o = c[0].min(c[c.len() - 1]);
        }
        g
    }

    fn min(&mut self, o: &Groups3) {
        fn min<const N: usize>(a: &mut [u8; N], b: &[u8; N]) {
            for (a, &b) in a.iter_mut().zip(b) {
                *a = (*a).min(b);
            }
        }
        min(&mut self.one, &o.one);
        min(&mut self.two, &o.two);
        min(&mut self.four, &o.four);
    }
}

/// Lower exponents until neighbours differ by at most two. An exponent `e` limits those
/// at a distance `d` to `e + 2 d`; distances up to 15 are the sums of 1, 2, 4 and 8, and
/// farther ones do not matter for exponents up to 24.
fn limit_slope<const N: usize>(g: &mut [u8; N]) {
    for d in [1, 2, 4, 8] {
        let old = *g;
        let (left, mid, right) = (&old[..N - 2 * PAD], &old[PAD..N - PAD], &old[PAD + d..]);
        let left = &old[PAD - d..][..left.len()];
        let step = 2 * d as u8;
        for (((o, &m), &l), &r) in g[PAD..N - PAD].iter_mut().zip(mid).zip(left).zip(right) {
            *o = m.min(l.min(r) + step);
        }
    }
}

/// `sum(min(a, b))`
fn sum_min(a: &[u8], b: &[u8]) -> u32 {
    // at most 256 values up to 24
    a.iter().zip(b).fold(0u16, |s, (&a, &b)| s + a.min(b) as u16) as u32
}

/// The reference value of the coupling channel's exponents is even: `absexp << 1`.
fn coupling_reference(first: u8) -> u8 {
    first.div_ceil(2).min(12)
}

fn exponent_bits(start: usize, end: usize, strategy: u8, coupling: bool, lfe: bool) -> u32 {
    let groups = if coupling { (end - start) / (3 * group_size(strategy)) } else { exp_groups(end, strategy) } as u32;
    4 + 7 * groups + if coupling || lfe { 0 } else { 2 + 6 }
}

impl FrameEncoder {
    pub fn new() -> FrameEncoder {
        FrameEncoder {
            mdct: Mdct::new(&tabs().window),
            coeffs: Box::new([[[0.0; 256]; BLOCKS]; MAX_CH]),
            raw: Box::new([[[24; 256]; BLOCKS]; MAX_CH]),
            grouped: vec![[Groups3::new(&[24; 256], 0, 256, false); BLOCKS]; MAX_CH],
            short: [[false; BLOCKS]; MAX_CH],
            runs: vec![Vec::new(); MAX_CH],
            start: [0; MAX_CH],
            end: [0; MAX_CH],
            bandwidth_code: 0,
            rematrix_bands: 4,
            rematrix: [[false; 4]; BLOCKS],
            cpl: Coupling::default(),
            ba_codes: BA,
            ba: BitAllocParams::default(),
            snr: 0,
            mantissas: Vec::with_capacity(256 * 6),
        }
    }

    /// Encode frame number `index`. `x` holds the channels of the input, each with
    /// [`OVERLAP`] samples of the past and [`FRAME_SIZE`] new ones.
    pub fn encode(&mut self, cfg: &FrameConfig, x: &[&[f32]], index: u64) -> Result<Vec<u8>> {
        let words = cfg.frame_words(index);
        self.ba_codes = BA;
        self.ba = BitAllocParams {
            slow_decay: SLOW_DECAY[BA.slow_decay],
            fast_decay: FAST_DECAY[BA.fast_decay],
            slow_gain: SLOW_GAIN[BA.slow_gain],
            db_per_bit: DB_PER_BIT[BA.db_per_bit],
            floor: FLOOR[BA.floor],
            sr_code: cfg.sr_code,
        };
        let channels = cfg.channels();
        for ch in 1..=channels {
            self.start[ch] = 0;
            self.end[ch] = if ch > cfg.fbw { 7 } else { cfg.bandwidth_code * 3 + 73 };
        }
        self.bandwidth_code = cfg.bandwidth_code;
        self.analyse(cfg, x, index == 0);
        self.couple(cfg);
        self.choose_rematrix(cfg);
        let first = !self.cpl.on as usize;
        for ch in first..=channels {
            for (c, r) in self.coeffs[ch].iter().zip(self.raw[ch].iter_mut()) {
                for (r, &c) in r.iter_mut().zip(c) {
                    *r = exponent(c);
                }
            }
            self.group(ch);
        }
        // A first allocation with one set of exponents per channel tells which
        // coefficients get bits at all; the exponent strategies are chosen from that.
        for ch in first..=channels {
            self.set_runs(cfg, ch, &[(0, BLOCKS, 1)]);
        }
        let budget = words * 16 - 18;
        self.allocate(cfg, budget, true);
        for ch in first..=channels {
            let plan = self.plan_exponents(cfg, ch);
            self.set_runs(cfg, ch, &plan);
        }
        if self.side_bits(cfg) > budget {
            self.economize(cfg, budget);
            if self.side_bits(cfg) > budget {
                return Err(Error::arg("bit allocation failed, try increasing the bit rate"));
            }
        }
        self.allocate(cfg, budget, false);
        let mut out = vec![0u8; words * 2];
        loop {
            match self.write(cfg, words, &mut out) {
                true => return Ok(out),
                // The first two blocks have to end within the first 5/8 of the frame.
                false => {
                    self.snr = (self.snr - 8).max(0);
                    self.update_bap(cfg);
                }
            }
        }
    }

    fn group(&mut self, ch: usize) {
        let (start, end) = (self.start[ch], self.end[ch]);
        for (r, g) in self.raw[ch].iter().zip(&mut self.grouped[ch]) {
            *g = Groups3::new(r, start, end, ch == CPL);
        }
    }

    /// Everything but the mantissas, in bits.
    fn side_bits(&self, cfg: &FrameConfig) -> usize {
        let mut count = BitCounter::default();
        self.write_side_info(cfg, 0, &mut count);
        count.0
    }

    /// Exponents alone overflow the frame (many channels at a very low rate): use the
    /// coarsest ones, and if that is not enough the smallest bandwidth.
    fn economize(&mut self, cfg: &FrameConfig, budget: usize) {
        let coarse = |ch: usize| [(0, BLOCKS, if ch > cfg.fbw { 1 } else { 3 })];
        for ch in !self.cpl.on as usize..=cfg.channels() {
            self.set_runs(cfg, ch, &coarse(ch));
        }
        if self.side_bits(cfg) > budget {
            self.cpl.on = false;
            self.rematrix_bands = 4;
            self.bandwidth_code = 0;
            for ch in 1..=cfg.fbw {
                self.end[ch] = 73;
                self.group(ch);
                self.set_runs(cfg, ch, &coarse(ch));
            }
        }
    }

    /// Block switching decisions and transforms.
    fn analyse(&mut self, cfg: &FrameConfig, x: &[&[f32]], start: bool) {
        // ffmpeg's decoder (as of 8.1) mixes up its overlap buffers in the first block of
        // a stream in which not all channels have the same transform length. The buffers
        // are empty before the very first block, so have that be the one.
        let harmless = start && cfg.fbw > 1;
        for ch in 1..=cfg.channels() {
            let x = &x[cfg.order[ch - 1]][..OVERLAP + FRAME_SIZE];
            let attack = if ch <= cfg.fbw { transients(x) } else { [-1.0; BLOCKS] };
            for blk in 0..BLOCKS {
                let c = &mut self.coeffs[ch][blk];
                let part = &x[blk * 256..blk * 256 + 512];
                self.mdct.run(part, false, c);
                self.short[ch][blk] = if harmless && blk == 0 { ch == 1 } else { attack[blk] >= 0.0 };
                if self.short[ch][blk] {
                    // Short transforms spread tones: only for spectra that do not suffer.
                    let mut s = [0.0; 256];
                    self.mdct.run(part, true, &mut s);
                    self.short[ch][blk] =
                        (harmless && blk == 0) || size_of(&s) < size_of(c) + (0.2 * attack[blk] - 0.3) * 256.0;
                    if self.short[ch][blk] {
                        *c = s;
                    }
                }
                for v in c.iter_mut() {
                    *v = (*v * 2.0).clamp(-0.999_999_9, 0.999_999_9);
                }
            }
        }
    }

    /// Replace the top of the channels by one coupling channel and its coordinates.
    fn couple(&mut self, cfg: &FrameConfig) {
        self.cpl.on = false;
        let Some((begin, end)) = cfg.coupling else { return };
        // Blocks of different kinds have different spectra: leave those frames alone.
        if (1..=cfg.fbw).any(|ch| self.short[ch].contains(&true)) {
            return;
        }
        let c = &mut self.cpl;
        c.on = true;
        c.begin = begin;
        c.sub_bands = end + 3 - begin;
        c.bands = 0;
        for sb in 0..c.sub_bands {
            let join = sb > 0 && DEFAULT_CPL_BAND_STRUCT[begin + sb] != 0;
            c.structure[sb] = join;
            if !join {
                c.edges[c.bands] = 37 + 12 * (begin + sb);
                c.bands += 1;
            }
        }
        let (lo, hi) = (37 + 12 * begin, 37 + 12 * (end + 3));
        c.edges[c.bands] = hi;
        self.start[CPL] = lo;
        self.end[CPL] = hi;
        let fbw = cfg.fbw;
        let (cpl, chans) = self.coeffs.split_at_mut(1);
        let cpl = &mut cpl[0];
        c.phase = [false; MAX_CPL_BANDS];
        if cfg.acmod == 2 {
            for band in 0..c.bands {
                let r = c.edges[band]..c.edges[band + 1];
                let dot: f32 = (0..BLOCKS)
                    .map(|b| {
                        chans[0][b][r.clone()].iter().zip(&chans[1][b][r.clone()]).map(|(a, b)| a * b).sum::<f32>()
                    })
                    .sum();
                c.phase[band] = dot < 0.0;
            }
        }
        let mut power = [[[0f32; MAX_CPL_BANDS]; 6]; BLOCKS];
        let mut cpl_power = [[0f32; MAX_CPL_BANDS]; BLOCKS];
        for blk in 0..BLOCKS {
            for band in 0..c.bands {
                let r = c.edges[band]..c.edges[band + 1];
                let sum = &mut cpl[blk][r.clone()];
                sum.fill(0.0);
                for ch in 0..fbw {
                    let sign = if ch == 1 && c.phase[band] { -1.0 } else { 1.0 };
                    let src = &chans[ch][blk][r.clone()];
                    let mut e = 0.0;
                    for (s, &v) in sum.iter_mut().zip(src) {
                        *s += sign * v;
                        e += v * v;
                    }
                    power[blk][ch][band] = e;
                }
                let scale = 1.0 / fbw as f32;
                cpl_power[blk][band] = sum
                    .iter_mut()
                    .map(|s| {
                        *s *= scale;
                        *s * *s
                    })
                    .sum();
            }
        }
        // Coordinates are kept while they stay within about 1 dB of the right ones.
        let ideal = |p: &[[[f32; MAX_CPL_BANDS]; 6]; BLOCKS],
                     q: &[[f32; MAX_CPL_BANDS]; BLOCKS],
                     a: usize,
                     b: usize,
                     ch: usize,
                     band: usize| {
            let (mut n, mut d) = (0f32, 0f32);
            for blk in a..b {
                n += p[blk][ch][band];
                d += q[blk][band];
            }
            if d <= 1e-20 {
                0.0
            } else {
                (n / d).sqrt()
            }
        };
        c.fresh = [false; BLOCKS];
        let mut a = 0;
        while a < BLOCKS {
            let mut b = a + 1;
            while b < BLOCKS {
                let mut change = 0.0;
                for ch in 0..fbw {
                    for band in 0..c.bands {
                        let (u, v) =
                            (ideal(&power, &cpl_power, a, b, ch, band), ideal(&power, &cpl_power, b, b + 1, ch, band));
                        change += ((u + 1e-6) / (v + 1e-6)).log2().abs();
                    }
                }
                if change > 0.35 * (fbw * c.bands) as f32 {
                    break;
                }
                b += 1;
            }
            c.fresh[a] = true;
            for ch in 0..fbw {
                let mut want = [0f32; MAX_CPL_BANDS];
                for band in 0..c.bands {
                    want[band] = ideal(&power, &cpl_power, a, b, ch, band);
                }
                let (master, coords) = quantize_coordinates(&want[..c.bands]);
                c.master[a][ch] = master;
                c.coords[a][ch] = coords;
            }
            a = b;
        }
        for ch in 1..=fbw {
            self.end[ch] = lo;
        }
    }

    /// Sum and difference instead of left and right where that takes fewer bits.
    fn choose_rematrix(&mut self, cfg: &FrameConfig) {
        if cfg.acmod != 2 {
            return;
        }
        self.rematrix_bands = match (self.cpl.on, self.cpl.begin) {
            (true, 0) => 2,
            (true, 1 | 2) => 3,
            _ => 4,
        };
        self.rematrix = [[false; 4]; BLOCKS];
        if !cfg.rematrix {
            return;
        }
        let end = self.end[1].min(self.end[2]);
        let (l, r) = self.coeffs.split_at_mut(2);
        let (l, r) = (&mut l[1], &mut r[0]);
        let mixed = |b: usize| self.short[1][b] != self.short[2][b];
        for band in 0..self.rematrix_bands {
            let bins = REMATRIX_BANDS[band]..REMATRIX_BANDS[band + 1].min(end);
            let mut gain = [0f32; BLOCKS];
            for b in 0..BLOCKS {
                let (mut ll, mut rr, mut lr) = (0f32, 0f32, 0f32);
                for (&x, &y) in l[b][bins.clone()].iter().zip(&r[b][bins.clone()]) {
                    ll += x * x;
                    rr += y * y;
                    lr += x * y;
                }
                let (mm, ss) = ((ll + rr + 2.0 * lr).max(0.0), (ll + rr - 2.0 * lr).max(0.0));
                let floor = 1e-10;
                gain[b] =
                    ((ll + floor) * (rr + floor)).log2() - ((mm * 0.25 + floor) * (ss * 0.25 + floor)).log2() - 2.0;
                if mixed(b) {
                    gain[b] = 0.0;
                }
            }
            let use_it = gain.iter().sum::<f32>() > 0.0;
            for b in 0..BLOCKS {
                self.rematrix[b][band] = use_it && !mixed(b);
                if self.rematrix[b][band] {
                    for (x, y) in l[b][bins.clone()].iter_mut().zip(&mut r[b][bins.clone()]) {
                        (*x, *y) = ((*x + *y) * 0.5, (*x - *y) * 0.5);
                    }
                }
            }
        }
    }

    /// Fill in the exponents, spectral densities and masking curves of a channel for the
    /// `(first block, end, strategy)` of `plan`.
    fn set_runs(&mut self, cfg: &FrameConfig, ch: usize, plan: &[(usize, usize, u8)]) {
        let (start, end) = (self.start[ch], self.end[ch]);
        let runs = &mut self.runs[ch];
        runs.resize(plan.len(), Run::default());
        for (run, &(first, stop, strategy)) in runs.iter_mut().zip(plan) {
            (run.first, run.end, run.strategy) = (first, stop, strategy);
            let mut low = self.grouped[ch][first];
            for g in &self.grouped[ch][first + 1..stop] {
                low.min(g);
            }
            let size = group_size(strategy);
            let groups: &mut [u8] = match size {
                1 => {
                    limit_slope(&mut low.one);
                    &mut low.one
                }
                2 => {
                    limit_slope(&mut low.two);
                    &mut low.two
                }
                _ => {
                    limit_slope(&mut low.four);
                    &mut low.four
                }
            };
            let (mut at, mut bin) = (PAD, start);
            if ch != CPL {
                run.exps[0] = groups[PAD];
                (at, bin) = (PAD + 1, 1);
            }
            // the last codes may be for groups after the last bin: repeat what is there
            let known = (end - bin).div_ceil(size);
            let last = groups[at + known - 1];
            groups[at + known..].fill(last);
            for (c, &v) in run.exps[bin..].chunks_mut(size).zip(&groups[at..]) {
                c.fill(v);
            }
            let mut band_psd = [0i16; BANDS];
            calc_psd(&run.exps, start, end, &mut run.psd, &mut band_psd);
            let leak = if ch == CPL { LEAK * 256 + 768 } else { 0 };
            calc_mask(
                &self.ba,
                &band_psd,
                start,
                end,
                FAST_GAIN[self.ba_codes.fast_gain],
                ch > cfg.fbw,
                &Dba { mode: 2, ..Dba::default() },
                leak,
                leak,
                &mut run.mask,
            );
        }
    }

    /// Which blocks get new exponents, and at which resolution: the cheapest sum of
    /// exponent bits and of the mantissa bits lost to exponents that are too small.
    fn plan_exponents(&mut self, cfg: &FrameConfig, ch: usize) -> Vec<(usize, usize, u8)> {
        let (start, end) = (self.start[ch], self.end[ch]);
        let lfe = ch > cfg.fbw;
        // exponent from which on a mantissa gets no bits
        let run = &self.runs[ch][0];
        let floor = self.ba.floor;
        let offset = snr_offset(self.snr);
        let mut top = [0u8; 256];
        for band in BIN_TO_BAND[start] as usize..=BIN_TO_BAND[end - 1] as usize {
            let m = ((run.mask[band] as i32 - offset - floor).max(0) & 0x1fe0) + floor;
            let t = ((3072 - m) >> 7).clamp(0, 24) as u8;
            top[BAND_START[band] as usize..BAND_START[band + 1] as usize].fill(t);
        }
        let top = Groups3::new(&top, start, end, ch == CPL);
        // values in the arrays at each resolution, with the first bin
        let first_bin = (ch != CPL) as usize;
        let bins = end - start - first_bin;
        let used: [_; 3] = [1, 2, 4].map(|size| PAD..PAD + first_bin + bins.div_ceil(size));
        let grouped = &self.grouped[ch];
        let kept: [u32; BLOCKS] =
            std::array::from_fn(|b| sum_min(&grouped[b].one[used[0].clone()], &top.one[used[0].clone()]));
        // Level of every block in groups of eight bins: a quiet block that shares the
        // exponents of a loud one gets the noise of the loud one.
        let mut level = [[0u8; 32]; BLOCKS];
        for (l, raw) in level.iter_mut().zip(&self.raw[ch]) {
            for (l, r) in l.iter_mut().zip(raw.as_chunks::<8>().0) {
                *l = r.iter().copied().min().unwrap_or(24).min(20);
            }
        }
        let groups = start / 8..end.div_ceil(8);
        // best[b]: cost of the blocks before b, where its last run starts and with what
        let mut best = [(f32::INFINITY, 0usize, 0u8); BLOCKS + 1];
        best[0].0 = 0.0;
        let strategies: &[u8] = if lfe { &[1] } else { &[3, 2, 1] };
        for first in 0..BLOCKS {
            let mut low = grouped[first];
            let mut sum = 0;
            for stop in first + 1..=BLOCKS {
                if stop > first + 1 {
                    low.min(&grouped[stop - 1]);
                }
                sum += kept[stop - 1];
                let mut loudest = level[first];
                for l in &level[first + 1..stop] {
                    for (a, &b) in loudest.iter_mut().zip(l) {
                        *a = (*a).min(b);
                    }
                }
                let mut masked = 0u32;
                for l in &level[first..stop] {
                    for (&a, &b) in loudest[groups.clone()].iter().zip(&l[groups.clone()]) {
                        masked += b.saturating_sub(a + 2) as u32;
                    }
                }
                let blocks = (stop - first) as u32;
                // sum over the bins, not the groups: the first bin and an incomplete last
                // group count less
                let bins_of = |e: &[u8], top: &[u8], size: usize| {
                    let used = &used[size.trailing_zeros() as usize];
                    let at = |i: usize| e[i].min(top[i]) as u32;
                    let missing = (size - bins % size) % size;
                    size as u32 * sum_min(&e[used.clone()], &top[used.clone()])
                        - (first_bin * (size - 1)) as u32 * at(PAD)
                        - missing as u32 * at(used.end - 1)
                };
                for &s in strategies {
                    let bits = exponent_bits(start, end, s, ch == CPL, lfe) as f32;
                    let known = best[first].0 + bits + MASKED * masked as f32;
                    let waste = |used: u32| WASTE * (sum as f32 - (used * blocks) as f32).max(0.0);
                    // cost without and, if that is promising, with the limited slopes
                    macro_rules! cost {
                        ($e:expr, $top:expr, $size:expr) => {{
                            if known + waste(bins_of(&$e, &$top, $size)) >= best[stop].0 {
                                continue;
                            }
                            let mut e = $e;
                            limit_slope(&mut e);
                            known + waste(bins_of(&e, &$top, $size))
                        }};
                    }
                    let cost = match s {
                        1 => cost!(low.one, top.one, 1),
                        2 => cost!(low.two, top.two, 2),
                        _ => cost!(low.four, top.four, 4),
                    };
                    if cost < best[stop].0 {
                        best[stop] = (cost, first, s);
                    }
                }
            }
        }
        let mut plan = Vec::with_capacity(BLOCKS);
        let mut b = BLOCKS;
        while b > 0 {
            let (_, first, s) = best[b];
            plan.push((first, b, s));
            b = first;
        }
        plan.reverse();
        plan
    }

    fn update_bap(&mut self, cfg: &FrameConfig) {
        let offset = snr_offset(self.snr);
        for ch in !self.cpl.on as usize..=cfg.channels() {
            let (start, end) = (self.start[ch], self.end[ch]);
            for run in &mut self.runs[ch] {
                count_bap(run, start, end, offset, self.ba.floor);
            }
        }
    }

    fn mantissa_bits(&self, cfg: &FrameConfig) -> usize {
        let mut bits = 0;
        for blk in 0..BLOCKS {
            let mut n = [0usize; 16];
            for ch in !self.cpl.on as usize..=cfg.channels() {
                let run = self.runs[ch].iter().find(|r| blk < r.end).expect("runs cover the frame");
                for (n, &c) in n.iter_mut().zip(&run.count) {
                    *n += c as usize;
                }
            }
            bits += n[1].div_ceil(3) * 5 + n[2].div_ceil(3) * 7 + n[4].div_ceil(2) * 7;
            bits += n.iter().zip(&BAP_BITS).map(|(n, &b)| n * b as usize).sum::<usize>();
        }
        bits
    }

    /// Mantissa bits (in sixths, without the rounding of groups) and the number of
    /// mantissas that get bits, for the whole frame.
    fn estimate(&self, cfg: &FrameConfig, snr: i32) -> (usize, usize) {
        let offset = snr_offset(snr);
        let (mut sixths, mut active) = (0, 0);
        for ch in !self.cpl.on as usize..=cfg.channels() {
            for run in &self.runs[ch] {
                let (s, a) = estimate_run(run, self.start[ch], self.end[ch], offset, self.ba.floor);
                sixths += s * (run.end - run.first);
                active += a * (run.end - run.first);
            }
        }
        (sixths, active)
    }

    /// Find an SNR offset whose frame just fits into `budget` bits; when `rough`, only
    /// about, and without setting the bit allocation pointers.
    fn allocate(&mut self, cfg: &FrameConfig, budget: usize, rough: bool) {
        let room = budget.saturating_sub(self.side_bits(cfg));
        // incomplete groups take about this much
        let target = 6 * room.saturating_sub(BLOCKS * 5);
        let near = if rough { target / 32 } else { target / 400 };
        let (mut lo, mut hi) = (0, SNR_MAX + 1);
        let mut at = if rough { 260 } else { self.snr };
        for round in 0.. {
            let (bits, active) = self.estimate(cfg, at);
            if bits <= target {
                lo = at;
                if target - bits <= near {
                    break;
                }
            } else {
                hi = at;
            }
            if hi - lo <= 1 {
                break;
            }
            // a bit per mantissa is 32 steps
            let step = (target as f32 - bits as f32) * 32.0 / (6 * active + 60) as f32;
            at = if round < 5 { at + step as i32 } else { (lo + hi) / 2 };
            at = at.clamp(lo + 1, hi - 1);
        }
        self.snr = lo;
        if rough {
            return;
        }
        self.update_bap(cfg);
        while self.mantissa_bits(cfg) > room && self.snr > 0 {
            self.snr -= 1;
            self.update_bap(cfg);
        }
    }

    fn write_header(&self, cfg: &FrameConfig, w: &mut impl Sink, words: usize) {
        let m = &cfg.meta;
        if cfg.eac3.is_some() {
            return self.write_eac3_header(cfg, w, words);
        }
        w.put(16, 0x0b77);
        w.put(16, 0);
        w.put(2, cfg.sr_code as u32);
        let odd = cfg.sr_code == 1 && words > BITRATES[cfg.rate_index] as usize * 320 / 147;
        w.put(6, (2 * cfg.rate_index + odd as usize) as u32);
        let alternate = m.xbsi1.is_some() || m.xbsi2.is_some();
        w.put(5, if alternate { 6 } else { 8 });
        w.put(3, 0); // bsmod: complete main
        w.put(3, cfg.acmod as u32);
        if cfg.acmod & 1 != 0 && cfg.acmod != 1 {
            w.put(2, m.center_mix as u32);
        }
        if cfg.acmod & 4 != 0 {
            w.put(2, m.surround_mix as u32);
        }
        if cfg.acmod == 2 {
            w.put(2, m.dsur_mode as u32);
        }
        w.flag(cfg.lfe);
        w.put(5, m.dialnorm as u32);
        w.flag(false); // compre
        w.flag(false); // langcode
        w.flag(m.production.is_some());
        if let Some((level, room)) = m.production {
            w.put(5, level as u32);
            w.put(2, room as u32);
        }
        w.flag(m.copyright);
        w.flag(m.original);
        w.flag(m.xbsi1.is_some());
        if let Some(x) = m.xbsi1 {
            w.put(2, x[0] as u32);
            for &level in &x[1..] {
                w.put(3, level as u32);
            }
        }
        w.flag(m.xbsi2.is_some());
        if let Some(x) = m.xbsi2 {
            w.put(2, x[0] as u32);
            w.put(2, x[1] as u32);
            w.put(1, x[2] as u32);
            w.put(9, 0);
        }
        w.flag(false); // addbsie
    }

    /// `syncinfo`, `bsi` and `audfrm` of an independent substream with six blocks.
    fn write_eac3_header(&self, cfg: &FrameConfig, w: &mut impl Sink, words: usize) {
        let m = &cfg.meta;
        w.put(16, 0x0b77);
        w.put(2, 0); // strmtyp: independent
        w.put(3, 0); // substreamid
        w.put(11, words.saturating_sub(1) as u32);
        w.put(2, cfg.sr_code as u32);
        w.put(2, 3); // numblkscod: six
        w.put(3, cfg.acmod as u32);
        w.flag(cfg.lfe);
        w.put(5, 16); // bsid
        w.put(5, m.dialnorm as u32);
        w.flag(false); // compre
        let (center, surround) = (cfg.acmod & 1 != 0 && cfg.acmod > 2, cfg.acmod & 4 != 0);
        w.flag(m.xbsi1.is_some());
        if let Some([mode, ltrt_center, ltrt_surround, loro_center, loro_surround]) = m.xbsi1 {
            if cfg.acmod > 2 {
                w.put(2, mode as u32);
            }
            if center {
                w.put(3, ltrt_center as u32);
                w.put(3, loro_center as u32);
            }
            if surround {
                w.put(3, ltrt_surround as u32);
                w.put(3, loro_surround as u32);
            }
            if cfg.lfe {
                w.flag(false); // lfemixlevcode
            }
            w.flag(false); // pgmscle
            w.flag(false); // extpgmscle
            w.put(2, 0); // mixdef
            if cfg.acmod < 2 {
                w.flag(false); // paninfoe
            }
            w.flag(false); // frmmixcfginfoe
        }
        w.flag(m.info);
        if m.info {
            w.put(3, 0); // bsmod: complete main
            w.flag(m.copyright);
            w.flag(m.original);
            let [ex, headphone, adc] = m.xbsi2.unwrap_or_default();
            if cfg.acmod == 2 {
                w.put(2, m.dsur_mode as u32);
                w.put(2, headphone as u32);
            }
            if cfg.acmod >= 6 {
                w.put(2, ex as u32);
            }
            w.flag(m.production.is_some());
            if let Some((level, room)) = m.production {
                w.put(5, level as u32);
                w.put(2, room as u32);
                w.flag(adc != 0);
            }
            w.flag(false); // sourcefscod
        }
        w.flag(false); // addbsie

        // audfrm
        let c = &self.cpl;
        let first = !c.on as usize;
        let strategies = |ch: usize| {
            let mut s = [REUSE; BLOCKS];
            for r in &self.runs[ch] {
                s[r.first] = r.strategy;
            }
            s
        };
        let frame_code = |ch: usize| FRAME_EXP_STRATEGY.iter().position(|f| *f == strategies(ch));
        let per_block = (first..=cfg.fbw).any(|ch| frame_code(ch).is_none());
        w.flag(per_block); // expstre
        w.flag(false); // ahte
        w.put(2, 0); // snroffststr: one offset per frame
        w.flag(false); // transproce
        w.flag(self.any_short(cfg)); // blkswe
        w.flag(self.any_short(cfg)); // dithflage
        w.flag(true); // bamode
        w.flag(false); // frmfgaincode
        w.flag(false); // dbaflde
        w.flag(false); // skipflde
        w.flag(false); // spxattene
        if cfg.acmod > 1 {
            w.flag(c.on);
            for _ in 1..BLOCKS {
                w.flag(false); // cplstre
            }
        }
        if per_block {
            for blk in 0..BLOCKS {
                for ch in first..=cfg.fbw {
                    w.put(2, strategies(ch)[blk] as u32);
                }
            }
        } else {
            for ch in first..=cfg.fbw {
                w.put(5, frame_code(ch).unwrap_or(0) as u32);
            }
        }
        if cfg.lfe {
            for s in strategies(cfg.channels()) {
                w.flag(s != REUSE);
            }
        }
        // The strategies for a conversion to AC-3: the nearest there is.
        for ch in 1..=cfg.fbw {
            let s = strategies(ch);
            let distance = |f: &[u8; BLOCKS]| f.iter().zip(&s).map(|(&a, &b)| a.abs_diff(b) as u32).sum::<u32>();
            let code = (0..32).min_by_key(|&i| distance(&FRAME_EXP_STRATEGY[i])).unwrap_or(0);
            w.put(5, code as u32);
        }
        w.put(6, self.snr as u32 >> 4);
        w.put(4, self.snr as u32 & 15);
        w.flag(false); // blkstrtinfoe
    }

    fn any_short(&self, cfg: &FrameConfig) -> bool {
        self.short[1..=cfg.fbw].iter().any(|s| s.contains(&true))
    }

    /// Everything but the mantissas.
    fn write_side_info(&self, cfg: &FrameConfig, words: usize, w: &mut impl Sink) {
        self.write_header(cfg, w, words);
        for blk in 0..BLOCKS {
            self.write_block_info(cfg, blk, w);
        }
    }

    fn write_block_info(&self, cfg: &FrameConfig, blk: usize, w: &mut impl Sink) {
        let (fbw, channels) = (cfg.fbw, cfg.channels());
        let c = &self.cpl;
        let eac3 = cfg.eac3.is_some();
        if !eac3 || self.any_short(cfg) {
            for ch in 1..=fbw {
                w.flag(self.short[ch][blk]);
            }
            for ch in 1..=fbw {
                // no noise where it would spread over a transient
                w.flag(!self.short[ch][blk]);
            }
        }
        w.flag(false); // dynrnge
        if eac3 {
            w.flag(false); // spxinu in the first block, spxstre in the others
        } else {
            w.flag(blk == 0); // cplstre
        }
        if blk == 0 {
            if !eac3 {
                w.flag(c.on);
            }
            if c.on {
                if eac3 {
                    w.flag(false); // ecplinu
                }
                if !eac3 || cfg.acmod != 2 {
                    for _ in 0..fbw {
                        w.flag(true);
                    }
                }
                if cfg.acmod == 2 {
                    w.flag(c.phase[..c.bands].contains(&true));
                }
                w.put(4, c.begin as u32);
                w.put(4, (c.begin + c.sub_bands - 3) as u32);
                if eac3 {
                    w.flag(false); // cplbndstrce: the default structure
                } else {
                    for sb in 1..c.sub_bands {
                        w.flag(c.structure[sb]);
                    }
                }
            }
        }
        if c.on {
            for ch in 0..fbw {
                if !eac3 || blk > 0 {
                    w.flag(c.fresh[blk]);
                }
                if c.fresh[blk] {
                    w.put(2, c.master[blk][ch] as u32);
                    for &(e, m) in &c.coords[blk][ch][..c.bands] {
                        w.put(4, e as u32);
                        w.put(4, m as u32);
                    }
                }
            }
            if cfg.acmod == 2 && c.fresh[blk] && c.phase[..c.bands].contains(&true) {
                for &p in &c.phase[..c.bands] {
                    w.flag(p);
                }
            }
        }
        if cfg.acmod == 2 {
            let fresh = blk == 0 || self.rematrix[blk] != self.rematrix[blk - 1];
            if !eac3 || blk > 0 {
                w.flag(fresh);
            }
            if fresh {
                for &f in &self.rematrix[blk][..self.rematrix_bands] {
                    w.flag(f);
                }
            }
        }
        let first = !c.on as usize;
        let new = |ch: usize| self.runs[ch].iter().find(|r| r.first == blk);
        if !eac3 {
            for ch in first..=fbw {
                w.put(2, new(ch).map_or(REUSE, |r| r.strategy) as u32);
            }
            if cfg.lfe {
                w.flag(new(channels).is_some());
            }
        }
        if !c.on {
            for ch in 1..=fbw {
                if new(ch).is_some() {
                    w.put(6, self.bandwidth_code as u32);
                }
            }
        }
        for ch in first..=channels {
            let Some(run) = new(ch) else { continue };
            let size = group_size(run.strategy);
            let (mut last, bins, groups) = if ch == CPL {
                let reference = coupling_reference(run.exps[self.start[CPL]]);
                w.put(4, reference as u32);
                (2 * reference as i32, &run.exps[self.start[CPL]..], (self.end[CPL] - self.start[CPL]) / (3 * size))
            } else {
                w.put(4, run.exps[0] as u32);
                (run.exps[0] as i32, &run.exps[1..], exp_groups(self.end[ch], run.strategy))
            };
            for g in 0..groups {
                let mut code = 0;
                for k in 0..3 {
                    let e = bins[(3 * g + k) * size] as i32;
                    debug_assert!((-2..=2).contains(&(e - last)), "exponent step {last} {e}");
                    code = code * 5 + (e - last + 2);
                    last = e;
                }
                w.put(7, code as u32);
            }
            if ch != CPL && ch <= fbw {
                w.put(2, 0); // gainrng
            }
        }
        w.flag(blk == 0); // baie
        if blk == 0 {
            let b = &self.ba_codes;
            w.put(2, b.slow_decay as u32);
            w.put(2, b.fast_decay as u32);
            w.put(2, b.slow_gain as u32);
            w.put(2, b.db_per_bit as u32);
            w.put(3, b.floor as u32);
        }
        if eac3 {
            w.flag(false); // convsnroffste
        } else {
            w.flag(blk == 0); // snroffste
        }
        if blk == 0 && !eac3 {
            w.put(6, self.snr as u32 >> 4);
            for _ in first..=channels {
                w.put(4, self.snr as u32 & 15);
                w.put(3, self.ba_codes.fast_gain as u32);
            }
        }
        if c.on {
            if !eac3 || blk > 0 {
                w.flag(blk == 0); // cplleake
            }
            if blk == 0 {
                w.put(3, LEAK as u32);
                w.put(3, LEAK as u32);
            }
        }
        if !eac3 {
            w.flag(false); // deltbaie
            w.flag(false); // skiple
        }
    }

    /// Quantize and write the mantissas of a block.
    fn write_mantissas(&mut self, cfg: &FrameConfig, blk: usize, w: &mut BitWriter) {
        self.mantissas.clear();
        let mut groups = Groups::default();
        for ch in 1..=cfg.channels() {
            self.quantize(ch, blk, &mut groups);
            if ch == 1 && self.cpl.on {
                self.quantize(CPL, blk, &mut groups);
            }
        }
        for &(code, bits) in &self.mantissas {
            w.put(bits as u32, code as u32);
        }
    }

    fn quantize(&mut self, ch: usize, blk: usize, g: &mut Groups) {
        let run = self.runs[ch].iter().find(|r| blk < r.end).expect("runs cover the frame");
        let (start, end) = (self.start[ch], self.end[ch]);
        let mut codes = [0u16; 256];
        let coeffs = &self.coeffs[ch][blk][start..end];
        for (((q, &c), &e), &bap) in codes.iter_mut().zip(coeffs).zip(&run.exps[start..end]).zip(&run.bap[start..end]) {
            let z = &QUANTIZERS[bap as usize & 15];
            let v = c * f32::from_bits((127 + e as u32) << 23) * z.scale + z.offset;
            // truncation is rounding down: the offset makes everything positive
            *q = ((v as i32).clamp(0, z.top) - z.bias) as u16 & z.mask;
        }
        let out = &mut self.mantissas;
        for (&q, &bap) in codes.iter().zip(&run.bap[start..end]) {
            // values of a group are collected in the code of its first member
            let (slot, size, base) = match bap {
                0 => continue,
                1 => (0, 3, 3),
                2 => (1, 3, 5),
                4 => (2, 2, 11),
                _ => {
                    out.push((q, BAP_BITS[bap as usize & 15]));
                    continue;
                }
            };
            let (at, left) = &mut g.0[slot];
            if *left == 0 {
                *at = out.len();
                *left = size;
                out.push((0, if slot == 0 { 5 } else { 7 }));
            }
            *left -= 1;
            out[*at].0 += q * [1, base, base * base][*left as usize];
        }
    }

    /// Write the frame; false if its first two blocks are too long.
    fn write(&mut self, cfg: &FrameConfig, words: usize, out: &mut Vec<u8>) -> bool {
        let mut w = BitWriter::new(std::mem::take(out), words * 2);
        self.write_header(cfg, &mut w, words);
        let part = (words >> 1) + (words >> 3);
        for blk in 0..BLOCKS {
            self.write_block_info(cfg, blk, &mut w);
            self.write_mantissas(cfg, blk, &mut w);
            if cfg.eac3.is_none() && blk == 1 && w.len() > part * 16 && self.snr > 0 {
                *out = w.finish();
                return false;
            }
        }
        debug_assert!(w.len() <= words * 16 - 18, "frame overrun: {} of {}", w.len(), words * 16 - 18);
        *out = w.finish();
        out.resize(words * 2, 0);
        // the first check word makes the CRC of the first 5/8 zero, the second that of
        // everything after the sync word
        if cfg.eac3.is_none() {
            let crc = divide_by_x(crc16(&out[4..part * 2]), part * 16 - 16);
            out[2..4].copy_from_slice(&crc.to_be_bytes());
        }
        let n = words * 2;
        let mut crc = crc16(&out[2..n - 2]);
        if crc == 0x0b77 {
            // must not look like a sync word: flip the reserved bit in front of it
            out[n - 3] ^= 1;
            crc = crc16(&out[2..n - 2]);
        }
        out[n - 2..].copy_from_slice(&crc.to_be_bytes());
        true
    }
}

/// Measure of the bits a spectrum takes at a fixed noise level.
fn size_of(c: &[f32; 256]) -> f32 {
    let loudest = c.iter().fold(0f32, |m, v| m.max(v.abs()));
    c.iter().map(|v| (v.abs() + loudest * 1e-3 + 1e-6).log2()).sum()
}

/// Leak initialization of the coupling channel's masking curve.
const LEAK: i32 = 2;
/// Weight of a step (6 dB) of a group of eight coefficients above their own level.
const MASKED: f32 = 8.0;
/// Weight of a mantissa bit lost to a too small exponent, against a bit of exponents.
const WASTE: f32 = 1.2;

/// `code = (floor(mantissa * scale + offset) limited to 0..=top - bias) & mask`.
struct Quantizer {
    scale: f32,
    offset: f32,
    top: i32,
    bias: i32,
    mask: u16,
}

static QUANTIZERS: [Quantizer; 16] = {
    let mut t = [const { Quantizer { scale: 0.0, offset: 0.0, top: 0, bias: 0, mask: 0 } }; 16];
    let levels = [0, 3, 5, 7, 11, 15];
    let mut bap = 1;
    while bap < 16 {
        t[bap] = if bap < 6 {
            let n = levels[bap];
            Quantizer { scale: n as f32 / 2.0, offset: n as f32 / 2.0, top: n - 1, bias: 0, mask: 0xffff }
        } else {
            // two's complement
            let half = 1i32 << (BAP_BITS[bap] - 1);
            Quantizer {
                scale: half as f32,
                offset: half as f32 + 0.5,
                top: 2 * half - 1,
                bias: half,
                mask: ((1u32 << BAP_BITS[bap]) - 1) as u16,
            }
        };
        bap += 1;
    }
    t
};

/// Open groups of mantissas: index of the code and values still missing.
#[derive(Default)]
struct Groups([(usize, u8); 3]);

#[derive(Default)]
struct BitCounter(usize);

impl Sink for BitCounter {
    #[inline]
    fn put(&mut self, bits: u32, _: u32) {
        self.0 += bits as usize;
    }
}

/// `csnroffst` and `fsnroffst` as one number to the decoder's offset.
fn snr_offset(snr: i32) -> i32 {
    (snr - 240) << 2
}

/// Bits per mantissa in sixths, and 1 << 16 for those with any, by bit allocation address.
static COST: [u32; 64] = {
    let mut t = [0; 64];
    let mut i = 0;
    while i < 64 {
        t[i] = match BAP_TAB[i] {
            0 => 0,
            1 => 10,
            2 => 14,
            4 => 21,
            b => 6 * BAP_BITS[b as usize] as u32,
        };
        if t[i] > 0 {
            t[i] += 1 << 16;
        }
        i += 1;
    }
    t
};

fn estimate_run(run: &Run, start: usize, end: usize, offset: i32, floor: i32) -> (usize, usize) {
    if offset == -960 {
        return (0, 0);
    }
    let mut sum = 0;
    let mut bin = start;
    for band in BIN_TO_BAND[start] as usize..BANDS {
        let last = (BAND_START[band + 1] as usize).min(end);
        let m = ((run.mask[band] as i32 - offset - floor).max(0) & 0x1fe0) + floor;
        for &p in &run.psd[bin..last] {
            sum += COST[((p as i32 - m) >> 5).clamp(0, 63) as usize];
        }
        bin = last;
        if bin == end {
            break;
        }
    }
    ((sum & 0xffff) as usize, (sum >> 16) as usize)
}

fn count_bap(run: &mut Run, start: usize, end: usize, offset: i32, floor: i32) {
    run.count = [0; 16];
    if offset == -960 {
        run.bap[start..end].fill(0);
        return;
    }
    let mut bin = start;
    let mut band = BIN_TO_BAND[start] as usize;
    while bin < end {
        let last = (BAND_START[band + 1] as usize).min(end);
        let m = ((run.mask[band] as i32 - offset - floor).max(0) & 0x1fe0) + floor;
        for b in bin..last {
            let bap = BAP_TAB[((run.psd[b] as i32 - m) >> 5).clamp(0, 63) as usize];
            run.bap[b] = bap;
            run.count[bap as usize & 15] += 1;
        }
        bin = last;
        band += 1;
    }
}

/// `v / x^n` modulo the CRC polynomial.
fn divide_by_x(v: u16, n: usize) -> u16 {
    let mul = |mut a: u32, mut b: u32| {
        let mut r = 0;
        while b != 0 {
            if b & 1 != 0 {
                r ^= a;
            }
            a <<= 1;
            if a & 0x10000 != 0 {
                a ^= 0x18005;
            }
            b >>= 1;
        }
        r
    };
    // 1 / x, as x * (x^14 + x^... ) = 1 modulo x^16 + x^15 + x^2 + 1
    let mut base = 0x18005u32 >> 1;
    let (mut r, mut n) = (v as u32, n);
    while n != 0 {
        if n & 1 != 0 {
            r = mul(r, base);
        }
        base = mul(base, base);
        n >>= 1;
    }
    r as u16
}

/// Common scale and coordinates for one channel. A decoder multiplies the coupling
/// channel by eight times the coordinate.
fn quantize_coordinates(want: &[f32]) -> (u8, [(u8, u8); MAX_CPL_BANDS]) {
    let largest = want.iter().fold(0f32, |m, &v| m.max(v)) / 8.0;
    // each step of the master coordinate is a factor of eight
    let mut master = 0u8;
    while master < 3 && largest < 0.5 * 0.125f32.powi(master as i32 + 1) * 1.9 {
        master += 1;
    }
    let scale = 8f32.powi(master as i32) / 8.0;
    let mut out = [(15u8, 0u8); MAX_CPL_BANDS];
    for (o, &v) in out.iter_mut().zip(want) {
        let v = v * scale;
        let mut e = 0;
        let mut m = v;
        while e < 15 && m < 0.5 {
            m *= 2.0;
            e += 1;
        }
        *o = if e == 15 {
            (15, ((v * 32768.0 * 16.0).round() as i32).clamp(0, 15) as u8)
        } else {
            match (m * 32.0).round() as i32 {
                32.. if e > 0 => (e - 1, 0),
                q => (e, (q - 16).clamp(0, 15) as u8),
            }
        };
    }
    (master, out)
}

/// For blocks with an attack in their second half, where the quantization noise of one
/// long transform would be heard before it: how strong it is, in powers of two above the
/// threshold. Negative for the other blocks.
fn transients(x: &[f32]) -> [f32; BLOCKS] {
    const SEG: usize = 64;
    const N: usize = (OVERLAP + FRAME_SIZE) / SEG;
    let mut energy = [0f32; N];
    // second difference: a cheap high-pass filter
    let mut e = 0.0;
    for n in 2..SEG {
        let d = x[n] - 2.0 * x[n - 1] + x[n - 2];
        e += d * d;
    }
    energy[0] = e;
    for (s, en) in energy.iter_mut().enumerate().skip(1) {
        let at = s * SEG;
        let w: &[f32] = &x[at - 2..at + SEG];
        *en = w.windows(3).map(|w| (w[2] - 2.0 * w[1] + w[0]).powi(2)).sum();
    }
    std::array::from_fn(|b| {
        let first = (b + 1) * 256 / SEG;
        let rise = (first..first + 4).fold(0f32, |most, s| {
            let past = energy[s - 4..s].iter().fold(0f32, |m, &v| m.max(v));
            if energy[s] > 1e-5 {
                most.max(energy[s] / (past + 1e-9))
            } else {
                most
            }
        });
        if rise > ATTACK {
            (rise / ATTACK).log2()
        } else {
            -1.0
        }
    })
}

/// Rise in high-pass energy between 64-sample segments that makes a block short.
const ATTACK: f32 = 5.0;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slopes() {
        let mut seed = 1u32;
        for _ in 0..200 {
            let mut g = [HIGH; 64 + 2 * PAD];
            for v in &mut g[PAD..PAD + 50] {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *v = (seed >> 24) as u8 % 25;
            }
            let want: Vec<u8> = (PAD..PAD + 50)
                .map(|i| (PAD..PAD + 50).map(|j| g[j] as usize + 2 * i.abs_diff(j)).min().unwrap() as u8)
                .collect();
            limit_slope(&mut g);
            assert_eq!(g[PAD..PAD + 50], want[..]);
        }
    }

    #[test]
    fn division_by_x() {
        // crc16(m) is m x^16: dividing by x^(16 + 8 k) undoes k zero bytes
        for v in [[1u8, 0], [0x80, 0x05], [0xab, 0xcd]] {
            let mut m = v.to_vec();
            m.extend([0; 23]);
            assert_eq!(divide_by_x(crc16(&m), 16 + 8 * 23), u16::from_be_bytes(v));
        }
    }

    /// Codes are the nearest quantizer levels of the decoder's tables.
    #[test]
    fn quantizers_are_nearest() {
        let t = tabs();
        for bap in 1..16 {
            let z = &QUANTIZERS[bap];
            for i in -1000..=1000 {
                let v = i as f32 / 1000.1;
                let code = (((v * z.scale + z.offset) as i32).clamp(0, z.top) - z.bias) as u16 & z.mask;
                let (levels, bits) = ([0, 3, 5, 7, 11, 15].get(bap).copied().unwrap_or(0), BAP_BITS[bap] as u32);
                let back = match bap {
                    3 => t.b3[code as usize] as f32 / (1 << 23) as f32,
                    5 => t.b5[code as usize] as f32 / (1 << 23) as f32,
                    1 | 2 | 4 => (2 * code as i32 - (levels - 1)) as f32 / levels as f32,
                    _ => ((code as i32) << (32 - bits) >> (32 - bits)) as f32 / (1u32 << (bits - 1)) as f32,
                };
                let step = if bap < 6 { 2.0 / levels as f32 } else { 2.0 / (1u32 << bits) as f32 };
                let limit = if bap >= 6 && v > 1.0 - step { step } else { step / 2.0 };
                assert!((back - v).abs() <= limit * 1.001, "bap {bap}: {v} -> {code} -> {back}");
            }
        }
    }
}
