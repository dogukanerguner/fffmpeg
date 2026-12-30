//! AAC-LC encoder (ISO/IEC 14496-3 / 13818-7), raw_data_block output.
//!
//! Signal path per 1024-sample frame and channel:
//! transient detection on a one-frame look-ahead → window sequence (long / start /
//! eight-short / stop, sine shape) → MDCT → psychoacoustic thresholds →
//! temporal noise shaping (long blocks) → optional
//! M/S per band → rate-distortion loop → Huffman coding.
//!
//! Rate-distortion loop ("two loops"): the inner part allocates noise per
//! scalefactor band — for every band the coarsest scalefactor whose *measured*
//! quantisation noise stays below the (scaled) masking threshold is searched; the
//! outer part scales all thresholds with one frame-wide parameter until the frame
//! meets its bit budget, which a bit reservoir derives from the target bit rate
//! and the perceptual entropy of the frame.
//!
//! Delay: the first packet carries the block that overlaps 1024 samples of
//! silence with the first 1024 input samples, so a decoder emits 1024 priming
//! samples first (`initial_padding = 1024`). The look-ahead frame only delays
//! packets, not the signal.

use crate::decoder::TNS_MAX_BANDS_LONG;
use crate::huff::{self, band_costs, choose_sections, cost_tables, CostTables, MAX_QUANT};
use crate::mdct::{sine_window, Mdct};
use crate::psy::{limit_by_next, psy_long, psy_short, PsyState, PsyTable, MAX_SFB};
use crate::tables::{SWB_LONG, SWB_SHORT};
use crate::tns;
use fffmpeg_core::bits::BitWriter;
use fffmpeg_core::h26x::{aac_make_asc, AAC_SAMPLE_RATES};
use fffmpeg_core::{
    rescale, CodecId, CodecParameters, Encoder, EncoderConfig, Error, Frame, Packet, Rational, Result, SampleFormat,
};
use std::collections::VecDeque;
use std::sync::OnceLock;

pub const FRAME: usize = 1024;
const MAX_BANDS: usize = 128;
/// Scalefactor that corresponds to a quantiser step of 1.
const SF_OFFSET: i32 = 100;
/// Rounding offset of the quantiser.
const ROUNDING: f32 = 0.4054;
/// Entries of the per-band noise cache.
const NC: usize = 40;

pub const SEQ_LONG: u8 = 0;
pub const SEQ_START: u8 = 1;
pub const SEQ_SHORT: u8 = 2;
pub const SEQ_STOP: u8 = 3;

/// Threshold-scaling parameter range (1 unit ≈ 1.5 dB of noise).
const U_MIN: f32 = -80.0;
const U_MAX: f32 = 48.0;
/// Down to this value all thresholds are lowered together (12 dB of safety margin).
const U_MARGIN: f32 = -8.0;
/// While thresholds are relaxed, a band whose relaxed threshold lands between
/// `AVOID_HOLE`·energy and `HOLE_LIMIT`·energy is still coded with ≈1 dB SNR instead
/// of being dropped, which keeps bands from flickering on and off; beyond that the
/// band is zeroed (the bits are worth more elsewhere).
const HOLE_LIMIT: f32 = 1.4;
const AVOID_HOLE: f32 = 0.79;

/// Below this sample rate a block lasts so long (128 ms at 16 kHz, 256 ms at 8 kHz) that its noise is
/// heard before and after the sound that hides it. The bits usually suffice for all bands there.
/// So other settings apply.
const LOW_RATE: u32 = 22050;

/// What depends on how long a block lasts.
#[derive(Clone, Copy)]
struct Tuning {
    /// A sub-block with this many times the energy of those before is an attack.
    attack: f32,
    /// The most and the memory of a frame's demand for bits: its perceptual entropy over the average.
    demand_max: f32,
    entropy_memory: f32,
    /// The rate loop is done within this part of the target, or this near to the finest thresholds
    /// that fit it.
    accept: u32,
    close: f32,
    /// The hearing threshold is taken to be this at most (dB SPL). Its formula explodes towards
    /// 20 kHz, where sounds are to be coded if the bit rate allows, and noise in the lowest bands
    /// that only this threshold would hide costs few bits to avoid. Much less would be the level
    /// of 16-bit rounding noise.
    ath_cap: f32,
}

const LOW_RATE_TUNING: Tuning =
    Tuning { attack: 4.0, demand_max: 2.5, entropy_memory: 0.9, accept: 50, close: 0.1, ath_cap: 0.0 };
const TUNING: Tuning =
    Tuning { attack: 10.0, demand_max: 10.0, entropy_memory: 0.98, accept: 14, close: 0.3, ath_cap: 5.0 };

/// The reservoir is never left fuller than this: what does not fit is lost. A stream begins with it.
const RESERVOIR_FILL: f64 = 0.85;

/// A block with more than this part of its energy above the bandwidth for the bit rate is coded
/// with all its bands.
const WIDE: f32 = 0.02;

/// Where nobody asked for a bit rate, frames are planned to take this much of their limit at most.
const DEFAULT_FILL: f64 = 0.85;

struct QuantTables {
    /// `q^(4/3)`
    pow43: Vec<f32>,
    /// `2^(-3/16·(sf-100))`: multiplier for `|x|^(3/4)`.
    c34: [f32; 256],
    /// `2^((sf-100)/4)`: inverse quantiser step.
    step: [f32; 256],
}

fn quant_tables() -> &'static QuantTables {
    static T: OnceLock<QuantTables> = OnceLock::new();
    T.get_or_init(|| {
        let pow43 = (0..=MAX_QUANT as usize + 1).map(|q| (q as f64).powf(4.0 / 3.0) as f32).collect();
        let mut c34 = [0.0; 256];
        let mut step = [0.0; 256];
        for sf in 0..256 {
            let d = (sf as i32 - SF_OFFSET) as f64;
            c34[sf] = 2f64.powf(-0.1875 * d) as f32;
            step[sf] = 2f64.powf(0.25 * d) as f32;
        }
        QuantTables { pow43, c34, step }
    })
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ElemKind {
    Sce,
    Cpe,
    Lfe,
}

#[derive(Clone, Copy, Debug)]
struct Element {
    kind: ElemKind,
    tag: u32,
    ch: [usize; 2],
}

impl Element {
    fn nch(&self) -> usize {
        if self.kind == ElemKind::Cpe {
            2
        } else {
            1
        }
    }
}

/// Elements in bitstream order for channel configurations 1..=6, with the index of
/// the input channel (FFmpeg native order: FL FR FC LFE BL BR) feeding each.
fn element_layout(channels: usize) -> Vec<Element> {
    let sce = |tag, c| Element { kind: ElemKind::Sce, tag, ch: [c, c] };
    let cpe = |tag, a, b| Element { kind: ElemKind::Cpe, tag, ch: [a, b] };
    match channels {
        1 => vec![sce(0, 0)],
        2 => vec![cpe(0, 0, 1)],
        3 => vec![sce(0, 2), cpe(0, 0, 1)],
        4 => vec![sce(0, 2), cpe(0, 0, 1), sce(1, 3)],
        5 => vec![sce(0, 2), cpe(0, 0, 1), cpe(1, 3, 4)],
        _ => vec![sce(0, 2), cpe(0, 0, 1), cpe(1, 4, 5), Element { kind: ElemKind::Lfe, tag: 0, ch: [3, 3] }],
    }
}

/// Window / band layout shared by the channels of one element.
#[derive(Clone)]
struct Layout {
    win_seq: u8,
    num_groups: usize,
    group_len: [u8; 8],
    max_sfb: usize,
    /// Coded bands: `num_groups * max_sfb`.
    nb: usize,
    /// Band offsets in coded coefficient order.
    off: [u16; MAX_BANDS + 1],
    group_start: [bool; MAX_BANDS],
    ms_used: [bool; MAX_BANDS],
    /// Per-band factor on the threshold relaxation: below 1 for the short windows
    /// that precede a much louder one, so that relaxing never produces pre-echo.
    relax_scale: [f32; MAX_BANDS],
    /// 0 = none, 1 = per band mask, 2 = all bands.
    ms_mode: u32,
}

impl Layout {
    fn new() -> Layout {
        Layout {
            win_seq: SEQ_LONG,
            num_groups: 1,
            group_len: [1, 0, 0, 0, 0, 0, 0, 0],
            max_sfb: 0,
            nb: 0,
            off: [0; MAX_BANDS + 1],
            group_start: [false; MAX_BANDS],
            ms_used: [false; MAX_BANDS],
            relax_scale: [1.0; MAX_BANDS],
            ms_mode: 0,
        }
    }
}

/// Attack detector working on 128-sample sub-blocks (offset by 64 samples so that
/// they line up with the short-window positions).
struct Transient {
    x1: f32,
    y1: f32,
    acc: f32,
    hist: [f32; 8],
    hist_pos: usize,
    smooth: f32,
    /// A sub-block with this many times the energy of those before is an attack.
    ratio: f32,
    prev: [bool; 8],
    cur: [bool; 8],
    /// Block `k` (ending with the newest frame) needs short windows.
    short_next: bool,
    /// Same for the block before.
    short_cur: bool,
}

impl Transient {
    fn new(ratio: f32) -> Transient {
        Transient {
            x1: 0.0,
            y1: 0.0,
            acc: 0.0,
            hist: [0.0; 8],
            hist_pos: 0,
            smooth: 0.0,
            ratio,
            prev: [false; 8],
            cur: [false; 8],
            short_next: false,
            short_cur: false,
        }
    }

    fn sub_block_done(&mut self) -> bool {
        // -66 dBFS high-passed RMS over the sub-block
        const MIN_ENERGY: f32 = 128.0 * 16.0 * 16.0;
        let e = self.acc;
        self.acc = 0.0;
        let mean = self.hist.iter().sum::<f32>() * 0.125;
        let reference = self.smooth.max(0.5 * mean);
        let attack = e > self.ratio * reference && e > MIN_ENERGY;
        self.smooth = 0.7 * self.smooth + 0.3 * e;
        self.hist[self.hist_pos] = e;
        self.hist_pos = (self.hist_pos + 1) & 7;
        attack
    }

    /// Feed the newest frame (1024 samples, 16-bit scale).
    fn process(&mut self, x: &[f32]) {
        self.prev = self.cur;
        self.cur = [false; 8];
        let (mut x1, mut y1) = (self.x1, self.y1);
        let mut hp = |s: &[f32], acc: &mut f32| {
            let mut a = *acc;
            for &v in s {
                let y = 0.7548 * (v - x1) + 0.5095 * y1;
                x1 = v;
                y1 = y;
                a += y * y;
            }
            *acc = a;
        };
        let mut acc = self.acc;
        hp(&x[..64], &mut acc);
        self.acc = acc;
        self.prev[7] = self.sub_block_done();
        for s in 0..7 {
            let mut acc = 0.0;
            hp(&x[64 + 128 * s..192 + 128 * s], &mut acc);
            self.acc = acc;
            self.cur[s] = self.sub_block_done();
        }
        let mut acc = 0.0;
        hp(&x[960..1024], &mut acc);
        self.acc = acc;
        self.x1 = x1;
        self.y1 = y1;
        self.short_cur = self.short_next;
        self.short_next = self.prev[3..8].iter().any(|&a| a) || self.cur[0..4].iter().any(|&a| a);
    }
}

/// Everything belonging to one channel.
struct Chan {
    /// previous | current | look-ahead frame, 16-bit scale.
    hist: Vec<f32>,
    trans: Transient,
    psy: PsyState,
    /// MDCT output in natural order.
    spec: Vec<f32>,
    /// Coefficients in coded order (after M/S).
    coef: Vec<f32>,
    absx: Vec<f32>,
    a34: Vec<f32>,
    en: [f32; MAX_BANDS],
    thr: [f32; MAX_BANDS],
    ff: [f32; MAX_BANDS],
    sf_min: [i16; MAX_BANDS],
    /// Scalefactor each band is currently quantised with (-1: zeroed, -2: unknown).
    sf_cur: [i16; MAX_BANDS],
    sf_want: [i16; MAX_BANDS],
    maxabs: [i32; MAX_BANDS],
    costs: Vec<[u32; 12]>,
    trace: Vec<[u8; 12]>,
    q: Vec<i16>,
    books: [u8; MAX_BANDS],
    cache: Vec<[f32; NC]>,
    cache_base: [i16; MAX_BANDS],
    /// Temporal noise shaping of this block.
    tns: tns::Filter,
    // short block analysis scratch
    en_w: [[f32; 16]; 8],
    thr_w: [[f32; 16]; 8],
}

impl Chan {
    fn new(attack: f32) -> Chan {
        Chan {
            hist: vec![0.0; 3 * FRAME],
            trans: Transient::new(attack),
            psy: PsyState::default(),
            spec: vec![0.0; FRAME],
            coef: vec![0.0; FRAME],
            absx: vec![0.0; FRAME],
            a34: vec![0.0; FRAME],
            en: [0.0; MAX_BANDS],
            thr: [0.0; MAX_BANDS],
            ff: [0.0; MAX_BANDS],
            sf_min: [0; MAX_BANDS],
            sf_cur: [-2; MAX_BANDS],
            sf_want: [-1; MAX_BANDS],
            maxabs: [0; MAX_BANDS],
            costs: vec![[0; 12]; MAX_BANDS],
            trace: vec![[0; 12]; MAX_BANDS],
            q: vec![0; FRAME],
            books: [0; MAX_BANDS],
            cache: vec![[-1.0; NC]; MAX_BANDS],
            cache_base: [i16::MIN; MAX_BANDS],
            tns: tns::Filter::default(),
            en_w: [[0.0; 16]; 8],
            thr_w: [[0.0; 16]; 8],
        }
    }

    /// Derive the per-band helpers of the rate loop from `coef`.
    fn prepare(&mut self, lay: &Layout) {
        let n = lay.off[lay.nb] as usize;
        for i in 0..n {
            let a = self.coef[i].abs();
            let s = a.sqrt();
            self.absx[i] = a;
            self.a34[i] = (a * s).sqrt();
        }
        for b in 0..lay.nb {
            let (lo, hi) = (lay.off[b] as usize, lay.off[b + 1] as usize);
            let mut ff = 0.0f32;
            let mut mx = 0.0f32;
            for i in lo..hi {
                ff += self.absx[i].sqrt();
                mx = mx.max(self.a34[i]);
            }
            self.ff[b] = ff;
            // smallest scalefactor keeping every quantised value <= MAX_QUANT
            self.sf_min[b] = if mx > 0.0 {
                let k = (MAX_QUANT as f32 - 1.0) / mx;
                ((SF_OFFSET as f32 - (16.0 / 3.0) * k.log2()).floor() as i32 + 1).clamp(0, 255) as i16
            } else {
                0
            };
            self.sf_cur[b] = -2;
            self.cache_base[b] = i16::MIN;
        }
    }

    /// Quantisation noise energy of band `b` at scalefactor `sf`.
    fn noise(&mut self, qt: &QuantTables, lay: &Layout, b: usize, sf: i32) -> f32 {
        let mut slot = usize::MAX;
        if self.cache_base[b] == i16::MIN {
            self.cache_base[b] = (sf - NC as i32 / 2) as i16;
            self.cache[b] = [-1.0; NC];
        }
        let rel = sf - self.cache_base[b] as i32;
        if rel >= 0 && (rel as usize) < NC {
            slot = rel as usize;
            let v = self.cache[b][slot];
            if v >= 0.0 {
                return v;
            }
        }
        let (lo, hi) = (lay.off[b] as usize, lay.off[b + 1] as usize);
        let c = qt.c34[sf as usize];
        let st = qt.step[sf as usize];
        let mut sum = 0.0f32;
        for (&a34, &ax) in self.a34[lo..hi].iter().zip(&self.absx[lo..hi]) {
            let q = ((a34 * c + ROUNDING) as usize).min(MAX_QUANT as usize);
            let d = ax - qt.pow43[q] * st;
            sum += d * d;
        }
        if slot != usize::MAX {
            self.cache[b][slot] = sum;
        }
        sum
    }

    /// One pass of the rate loop for this channel: choose scalefactors for the
    /// thresholds scaled by `u`, quantise, pick codebooks. Returns the bits of
    /// section data, scalefactors and spectral data.
    #[allow(clippy::too_many_arguments)]
    fn eval(
        &mut self,
        qt: &QuantTables,
        ct: &CostTables,
        lay: &Layout,
        scale_neg: f32,
        floor: f32,
        r: f32,
        relax: bool,
        gshift: i32,
    ) -> u32 {
        let nb = lay.nb;
        let mut max_sf = -1i32;
        for b in 0..nb {
            let en = self.en[b];
            let thr = self.thr[b];
            let mut want = -1i32;
            if en > 0.0 {
                let thr_a = if !relax {
                    (thr * scale_neg).min((lay.off[b + 1] - lay.off[b]) as f32 * floor)
                } else {
                    let w = (lay.off[b + 1] - lay.off[b]) as f32;
                    let t = (thr / w).sqrt().sqrt() + r * lay.relax_scale[b];
                    let t2 = t * t;
                    let mut ta = w * t2 * t2;
                    if en > thr && ta > en * AVOID_HOLE && ta < en * HOLE_LIMIT {
                        ta = (en * AVOID_HOLE).max(thr);
                    }
                    ta
                };
                if thr_a < en {
                    let sf_min = self.sf_min[b] as i32;
                    let est = SF_OFFSET as f32 + (8.0 / 3.0) * (6.75 * thr_a / self.ff[b]).log2();
                    let mut sf = (est.floor() as i32).clamp(sf_min, 255);
                    if self.noise(qt, lay, b, sf) > thr_a {
                        let mut steps = 0;
                        while sf > sf_min && steps < 24 {
                            sf -= 1;
                            steps += 1;
                            if self.noise(qt, lay, b, sf) <= thr_a {
                                break;
                            }
                        }
                    } else {
                        let mut steps = 0;
                        while sf < 255 && steps < 24 {
                            if self.noise(qt, lay, b, sf + 1) > thr_a {
                                break;
                            }
                            sf += 1;
                            steps += 1;
                        }
                    }
                    want = (sf + gshift).min(255);
                    max_sf = max_sf.max(want);
                }
            }
            self.sf_want[b] = want as i16;
        }
        // keep scalefactor deltas codable (|delta| <= 60)
        let floor = max_sf - 60;
        for b in 0..nb {
            let mut want = self.sf_want[b] as i32;
            if want >= 0 && want < floor {
                want = floor;
            }
            if want as i16 == self.sf_cur[b] {
                continue;
            }
            let (lo, hi) = (lay.off[b] as usize, lay.off[b + 1] as usize);
            let q = &mut self.q[lo..hi];
            let mut mx = 0i32;
            if want < 0 {
                q.fill(0);
            } else {
                let c = qt.c34[want as usize];
                for ((q, &a34), &x) in q.iter_mut().zip(&self.a34[lo..hi]).zip(&self.coef[lo..hi]) {
                    let v = ((a34 * c + ROUNDING) as i32).min(MAX_QUANT);
                    mx = mx.max(v);
                    *q = if x < 0.0 { -v as i16 } else { v as i16 };
                }
            }
            self.maxabs[b] = mx;
            self.sf_cur[b] = want as i16;
            band_costs(ct, &self.q[lo..hi], mx, &mut self.costs[b]);
        }
        let len_bits = if lay.win_seq == SEQ_SHORT { 3 } else { 5 };
        let mut bits = choose_sections(
            &self.costs[..nb],
            &lay.group_start[..nb],
            len_bits,
            &mut self.books[..nb],
            &mut self.trace[..nb],
        );
        // The section search priced every zero band inside a coded section with one
        // scalefactor bit; add the real scalefactor deltas of the other bands.
        let mut last = -1i32;
        for b in 0..nb {
            if self.books[b] != 0 && self.maxabs[b] > 0 {
                let sf = self.sf_cur[b] as i32;
                bits += if last < 0 { 1 } else { huff::sf_bits(sf - last) };
                last = sf;
            }
        }
        bits
    }
}

fn two_mut<T>(v: &mut [T], a: usize, b: usize) -> (&mut T, &mut T) {
    debug_assert!(a != b);
    if a < b {
        let (x, y) = v.split_at_mut(b);
        (&mut x[a], &mut y[0])
    } else {
        let (x, y) = v.split_at_mut(a);
        (&mut y[0], &mut x[b])
    }
}

/// Audio bandwidth (Hz) for a bit rate per full-band channel.
fn cutoff_for_rate(bps_per_channel: f64) -> f64 {
    const TABLE: [(f64, f64); 9] = [
        (4000.0, 2500.0),
        (8000.0, 3500.0),
        (16000.0, 6000.0),
        (24000.0, 8500.0),
        (32000.0, 11000.0),
        (48000.0, 14000.0),
        (64000.0, 16000.0),
        (80000.0, 17500.0),
        (95999.0, 19500.0),
    ];
    if bps_per_channel <= TABLE[0].0 {
        return TABLE[0].1;
    }
    for w in TABLE.windows(2) {
        if bps_per_channel <= w[1].0 {
            let t = (bps_per_channel - w[0].0) / (w[1].0 - w[0].0);
            return w[0].1 + t * (w[1].1 - w[0].1);
        }
    }
    // 96 kb/s per channel and above: full band
    f64::MAX
}

fn sfb_count_for(off: &[u16], lines: f64) -> usize {
    let nb = off.len() - 1;
    for n in 1..=nb {
        if off[n] as f64 >= lines {
            return n;
        }
    }
    nb
}

/// Default bit rate for a channel count, the sums ffmpeg's encoder uses at every sample rate:
/// 69 kb/s for a single channel, 128 kb/s for a pair, 16 kb/s for the LFE channel.
pub fn default_bit_rate(channels: usize) -> u64 {
    match channels {
        1 => 69_000,
        2 => 128_000,
        3 => 197_000,
        4 => 266_000,
        5 => 325_000,
        _ => 341_000,
    }
}

pub struct AacEncoder {
    params: CodecParameters,
    time_base: Rational,
    sample_rate: u32,
    channels: usize,
    elements: Vec<Element>,
    layouts: Vec<Layout>,
    prev_seq: Vec<u8>,
    chans: Vec<Chan>,
    mdct_long: Mdct,
    mdct_short: Mdct,
    win_long: Vec<f32>,
    win_short: Vec<f32>,
    psy_long: PsyTable,
    psy_short: PsyTable,
    swb_long: &'static [u16],
    swb_short: &'static [u16],
    max_sfb_long: usize,
    max_sfb_short: usize,
    max_sfb_lfe: usize,
    tuning: Tuning,
    /// Per element: the block before was coded with all its bands; whether blocks may be at all.
    wide: Vec<bool>,
    all_bands: bool,
    /// Bands with temporal noise shaping.
    tns_bands: usize,
    z: Vec<f32>,
    // rate control
    vbr_u: Option<f32>,
    /// The lowest threshold scaling: more bits than it takes are not spent.
    u_min: f32,
    avg_bits: f64,
    max_frame_bits: u32,
    reservoir: f64,
    reservoir_max: f64,
    u_prev: f32,
    pe_avg: f32,
    /// Highest per-line threshold of the frame at the full safety margin.
    dref: f32,
    // framing
    fifo: Vec<Vec<f32>>,
    frames_in: u64,
    blocks_out: u64,
    samples_in: u64,
    first_pts: Option<i64>,
    out: VecDeque<Packet>,
    flushed: bool,
    /// Statistics: number of blocks coded with short windows.
    pub short_blocks: u64,
}

impl AacEncoder {
    pub fn new(cfg: &EncoderConfig) -> Result<AacEncoder> {
        let sample_rate = cfg.params.sample_rate;
        let channels = cfg.params.channels as usize;
        let sr_idx = AAC_SAMPLE_RATES
            .iter()
            .position(|&r| r == sample_rate)
            .ok_or_else(|| Error::arg(format!("aac: unsupported sample rate {sample_rate}")))?;
        if !(1..=6).contains(&channels) {
            return Err(Error::arg(format!("aac: unsupported channel count {channels} (1-6 supported)")));
        }
        let elements = element_layout(channels);
        let low_rate = sample_rate < LOW_RATE;
        let tuning = if low_rate { LOW_RATE_TUNING } else { TUNING };
        let max_frame_bits = 6144 * channels as u32;
        let max_rate = (max_frame_bits as f64 * sample_rate as f64 / FRAME as f64).floor();
        let vbr_q: Option<f32> =
            cfg.options.get_parsed::<f32>("q")?.or(cfg.options.get_parsed::<f32>("global_quality")?);
        let mut bit_rate = cfg.params.bit_rate as f64;
        let mut u_min = U_MIN;
        if bit_rate <= 0.0 {
            bit_rate = default_bit_rate(channels) as f64;
            if low_rate {
                // the noise is far below the masking thresholds before the bits are used up
                bit_rate = bit_rate.min(DEFAULT_FILL * max_rate);
                u_min = U_MARGIN;
            }
        }
        bit_rate = bit_rate.clamp(1000.0 * channels as f64, max_rate * 0.98);
        let vbr_u = match vbr_q {
            Some(q) if q > 0.0 => Some((-8.0 * q.clamp(0.05, 20.0).log2()).clamp(U_MIN, U_MAX)),
            Some(_) => return Err(Error::arg("aac: q must be positive")),
            None => None,
        };
        // bandwidth
        let full_channels = channels as f64 - if channels == 6 { 0.8 } else { 0.0 };
        let nyquist = sample_rate as f64 / 2.0;
        let mut cutoff = match cfg.options.get_parsed::<f64>("cutoff")? {
            Some(c) if c > 0.0 => c,
            _ => {
                if let Some(q) = vbr_q {
                    cutoff_for_rate(64000.0 * q as f64)
                } else {
                    cutoff_for_rate(bit_rate / full_channels)
                }
            }
        };
        cutoff = cutoff.clamp(1000.0f64.min(nyquist), nyquist);
        let swb_long = SWB_LONG[sr_idx];
        let swb_short = SWB_SHORT[sr_idx];
        let max_sfb_long = sfb_count_for(swb_long, (cutoff / nyquist * 1024.0).ceil()).min(MAX_SFB - 1);
        let max_sfb_short = sfb_count_for(swb_short, (cutoff / nyquist * 128.0).ceil()).min(15);
        let max_sfb_lfe = sfb_count_for(swb_long, (1000.0f64.min(nyquist) / nyquist * 1024.0).ceil());

        let mut params = CodecParameters::audio(CodecId::Aac, sample_rate, channels as u16, SampleFormat::F32);
        params.extradata = aac_make_asc(2, sample_rate, channels as u8);
        params.bit_rate = if vbr_u.is_some() { 0 } else { bit_rate as u64 };
        params.frame_size = FRAME as u32;
        params.initial_padding = FRAME as u32;
        params.profile = Some(1);

        let avg_bits = bit_rate * FRAME as f64 / sample_rate as f64;
        let reservoir_max = (max_frame_bits as f64 - avg_bits).max(0.0);
        let n_el = elements.len();
        let ath_cap = tuning.ath_cap;
        Ok(AacEncoder {
            params,
            time_base: cfg.time_base,
            sample_rate,
            channels,
            elements,
            layouts: vec![Layout::new(); n_el],
            prev_seq: vec![SEQ_LONG; n_el],
            chans: (0..channels).map(|_| Chan::new(tuning.attack)).collect(),
            mdct_long: Mdct::new(1024),
            mdct_short: Mdct::new(128),
            win_long: sine_window(1024),
            win_short: sine_window(128),
            psy_long: PsyTable::new(swb_long, sample_rate, 1024, ath_cap),
            psy_short: PsyTable::new(swb_short, sample_rate, 128, ath_cap),
            swb_long,
            swb_short,
            max_sfb_long,
            max_sfb_short,
            max_sfb_lfe,
            tuning,
            wide: vec![false; n_el],
            all_bands: !low_rate,
            tns_bands: max_sfb_long.min(TNS_MAX_BANDS_LONG[sr_idx]),
            z: vec![0.0; 2 * FRAME],
            vbr_u,
            u_min,
            avg_bits,
            max_frame_bits,
            reservoir: RESERVOIR_FILL * reservoir_max,
            reservoir_max,
            u_prev: 0.0,
            pe_avg: 0.0,
            dref: 0.0,
            fifo: vec![Vec::with_capacity(4 * FRAME); channels],
            frames_in: 0,
            blocks_out: 0,
            samples_in: 0,
            first_pts: None,
            out: VecDeque::new(),
            flushed: false,
            short_blocks: 0,
        })
    }

    /// Consume one frame of 1024 samples from the FIFO front.
    fn push_frame(&mut self) {
        for (c, ch) in self.chans.iter_mut().enumerate() {
            ch.hist.copy_within(FRAME.., 0);
            for (d, &s) in ch.hist[2 * FRAME..].iter_mut().zip(&self.fifo[c][..FRAME]) {
                // non-finite samples become silence; absurd levels are limited
                *d = if s.is_finite() { s.clamp(-16.0, 16.0) * 32768.0 } else { 0.0 };
            }
            let (_, look) = ch.hist.split_at(2 * FRAME);
            ch.trans.process(look);
        }
        for f in self.fifo.iter_mut() {
            f.drain(..FRAME);
        }
        if self.frames_in >= 1 {
            let data = self.encode_block();
            let k = self.blocks_out as i64;
            let tb_in = Rational::new(1, self.sample_rate as i64);
            let base = self.first_pts.unwrap_or(0);
            let pts = base + rescale((k - 1) * FRAME as i64, tb_in, self.time_base);
            let next = base + rescale(k * FRAME as i64, tb_in, self.time_base);
            let mut p = Packet::new(0, data);
            p.pts = Some(pts);
            p.dts = Some(pts);
            p.duration = next - pts;
            p.time_base = self.time_base;
            p.key = true;
            // The last block plays up to the end of the input only: the padding that fills
            // it is not part of the sound, and containers store the shorter length.
            if self.flushed {
                let left = self.samples_in as i64 - (k - 1) * FRAME as i64;
                p.duration =
                    (base + rescale((k - 1) * FRAME as i64 + left.min(FRAME as i64), tb_in, self.time_base)) - pts;
            }
            self.out.push_back(p);
            self.blocks_out += 1;
        }
        self.frames_in += 1;
    }

    /// Windowing + MDCT of the block spanning `hist[0..2048]` of channel `c`.
    fn transform(&mut self, c: usize, seq: u8) {
        let ch = &mut self.chans[c];
        let x = &ch.hist[..2 * FRAME];
        let wl = &self.win_long;
        let ws = &self.win_short;
        let z = &mut self.z;
        match seq {
            SEQ_SHORT => {
                for w in 0..8 {
                    let seg = &x[448 + 128 * w..448 + 128 * w + 256];
                    for n in 0..128 {
                        z[n] = seg[n] * ws[n];
                        z[128 + n] = seg[128 + n] * ws[127 - n];
                    }
                    self.mdct_short.forward(&z[..256], &mut ch.spec[w * 128..(w + 1) * 128]);
                }
                return;
            }
            SEQ_STOP => {
                z[..448].fill(0.0);
                for n in 0..128 {
                    z[448 + n] = x[448 + n] * ws[n];
                }
                z[576..1024].copy_from_slice(&x[576..1024]);
            }
            _ => {
                for n in 0..1024 {
                    z[n] = x[n] * wl[n];
                }
            }
        }
        if seq == SEQ_START {
            z[1024..1472].copy_from_slice(&x[1024..1472]);
            for n in 0..128 {
                z[1472 + n] = x[1472 + n] * ws[127 - n];
            }
            z[1600..].fill(0.0);
        } else {
            for n in 0..1024 {
                z[1024 + n] = x[1024 + n] * wl[1023 - n];
            }
        }
        self.mdct_long.forward(z, &mut ch.spec);
    }

    /// Whether the block has a sound above the bandwidth for the bit rate.
    fn is_wide(&self, el: &Element, seq: u8) -> bool {
        let (window, cut) = if seq == SEQ_SHORT {
            (FRAME / 8, self.swb_short[self.max_sfb_short])
        } else {
            (FRAME, self.swb_long[self.max_sfb_long])
        };
        let energy = |x: &[f32]| x.iter().map(|x| x * x).sum::<f32>();
        let (mut above, mut all) = (0.0, 0.0);
        for i in 0..el.nch() {
            for w in self.chans[el.ch[i]].spec.chunks_exact(window) {
                above += energy(&w[cut as usize..]);
                all += energy(w);
            }
        }
        above > WIDE * all
    }

    /// The channels of pairs that need no bits, as the other one has all there is to hear.
    fn idle_channels(&self) -> usize {
        let idle = |c: usize, nb: usize| (0..nb).all(|b| self.chans[c].en[b] <= self.chans[c].thr[b]);
        let pairs = self.elements.iter().zip(&self.layouts).filter(|(el, _)| el.kind == ElemKind::Cpe);
        pairs.filter(|(el, lay)| lay.ms_mode == 2 && el.ch.iter().any(|&c| idle(c, lay.nb))).count()
    }

    /// Analysis of one element: window decision, transform, thresholds, M/S.
    fn analyse_element(&mut self, ei: usize) {
        let el = self.elements[ei];
        let nch = el.nch();
        let prev = self.prev_seq[ei];
        let (mut s_cur, mut s_next) = (false, false);
        if el.kind != ElemKind::Lfe {
            for i in 0..nch {
                s_cur |= self.chans[el.ch[i]].trans.short_cur;
                s_next |= self.chans[el.ch[i]].trans.short_next;
            }
        }
        let seq = if s_cur {
            SEQ_SHORT
        } else if s_next {
            if prev == SEQ_SHORT {
                SEQ_SHORT
            } else {
                SEQ_START
            }
        } else if prev == SEQ_SHORT {
            SEQ_STOP
        } else {
            SEQ_LONG
        };
        self.prev_seq[ei] = seq;
        for i in 0..nch {
            self.chans[el.ch[i]].tns = tns::Filter::default();
            self.transform(el.ch[i], seq);
        }
        let wide = self.all_bands && el.kind != ElemKind::Lfe && self.is_wide(&el, seq);
        if wide && !self.wide[ei] {
            for i in 0..nch {
                self.chans[el.ch[i]].psy.widen(self.max_sfb_long, self.max_sfb_short);
            }
        }
        self.wide[ei] = wide;
        let lay = &mut self.layouts[ei];
        lay.win_seq = seq;
        lay.ms_mode = 0;
        if seq == SEQ_SHORT {
            self.short_blocks += 1;
            let max_sfb = if wide { (self.swb_short.len() - 1).min(15) } else { self.max_sfb_short };
            let swb = self.swb_short;
            // window energies decide the grouping
            let mut e_w = [0.0f32; 8];
            for i in 0..nch {
                let ch = &mut self.chans[el.ch[i]];
                psy_short(&self.psy_short, &mut ch.psy, &ch.spec, max_sfb, &mut ch.en_w, &mut ch.thr_w);
                for w in 0..8 {
                    e_w[w] += ch.en_w[w][..max_sfb].iter().sum::<f32>();
                }
            }
            let mut group_len = [0u8; 8];
            let mut ng = 0;
            group_len[0] = 1;
            for w in 1..8 {
                let (a, b) = (e_w[w - 1], e_w[w]);
                let split = b > 2.5 * a || b < 0.2 * a;
                if split {
                    ng += 1;
                }
                group_len[ng] += 1;
            }
            let ng = ng + 1;
            lay.num_groups = ng;
            lay.group_len = group_len;
            lay.max_sfb = max_sfb;
            lay.nb = ng * max_sfb;
            // mean window energy per group, and the loudest group that follows
            let mut level = [0.0f32; 8];
            let mut w0 = 0;
            for g in 0..ng {
                let gl = group_len[g] as usize;
                level[g] = e_w[w0..w0 + gl].iter().sum::<f32>() / gl as f32;
                w0 += gl;
            }
            let mut pos = 0u16;
            let mut b = 0;
            for g in 0..ng {
                let later = level[g + 1..ng].iter().fold(0.0f32, |a, &v| a.max(v));
                let scale = if later > level[g] && later > 0.0 { (level[g] / later).sqrt().sqrt() } else { 1.0 };
                for sfb in 0..max_sfb {
                    lay.off[b] = pos;
                    lay.group_start[b] = sfb == 0;
                    lay.relax_scale[b] = scale;
                    pos += (swb[sfb + 1] - swb[sfb]) * group_len[g] as u16;
                    b += 1;
                }
            }
            lay.off[b] = pos;
            for i in 0..nch {
                let ch = &mut self.chans[el.ch[i]];
                let mut b = 0;
                let mut pos = 0;
                let mut w0 = 0;
                for g in 0..ng {
                    let gl = group_len[g] as usize;
                    for sfb in 0..max_sfb {
                        let (lo, hi) = (swb[sfb] as usize, swb[sfb + 1] as usize);
                        let mut en = 0.0;
                        let mut thr_min = f32::MAX;
                        for w in w0..w0 + gl {
                            ch.coef[pos..pos + hi - lo].copy_from_slice(&ch.spec[w * 128 + lo..w * 128 + hi]);
                            pos += hi - lo;
                            en += ch.en_w[w][sfb];
                            thr_min = thr_min.min(ch.thr_w[w][sfb]);
                        }
                        ch.en[b] = en;
                        ch.thr[b] = thr_min * gl as f32;
                        b += 1;
                    }
                    w0 += gl;
                }
            }
        } else {
            let max_sfb = if el.kind == ElemKind::Lfe {
                self.max_sfb_lfe
            } else if wide {
                (self.swb_long.len() - 1).min(MAX_SFB - 1)
            } else {
                self.max_sfb_long
            };
            let swb = self.swb_long;
            lay.num_groups = 1;
            lay.group_len = [1, 0, 0, 0, 0, 0, 0, 0];
            lay.max_sfb = max_sfb;
            lay.nb = max_sfb;
            for b in 0..=max_sfb {
                lay.off[b] = swb[b];
                if b < max_sfb {
                    lay.relax_scale[b] = 1.0;
                    lay.group_start[b] = b == 0;
                }
            }
            for i in 0..nch {
                let ch = &mut self.chans[el.ch[i]];
                psy_long(&self.psy_long, &mut ch.psy, &ch.spec, max_sfb, &mut ch.en, &mut ch.thr);
                if el.kind != ElemKind::Lfe {
                    let (win, z) = (&self.win_long, &mut self.z);
                    for n in 0..FRAME {
                        z[n] = ch.hist[FRAME + n] * win[n];
                        z[FRAME + n] = ch.hist[2 * FRAME + n] * win[FRAME - 1 - n];
                    }
                    let mut next = [0.0; FRAME];
                    self.mdct_long.forward(z, &mut next);
                    limit_by_next(&self.psy_long, &next, max_sfb, &mut ch.thr);
                    let end = self.tns_bands;
                    ch.tns = tns::find(&ch.spec, swb, &ch.en, 0, end);
                    if ch.tns.order > 0 {
                        ch.tns.apply(&mut ch.spec[..swb[end] as usize]);
                        let gain = ch.tns.noise_gain();
                        for b in 0..end {
                            let band = &ch.spec[swb[b] as usize..swb[b + 1] as usize];
                            ch.en[b] = band.iter().map(|x| x * x).sum();
                            ch.thr[b] /= gain;
                        }
                    }
                }
                let n = swb[max_sfb] as usize;
                ch.coef[..n].copy_from_slice(&ch.spec[..n]);
            }
        }
        if el.kind == ElemKind::Cpe {
            let (l, r) = two_mut(&mut self.chans, el.ch[0], el.ch[1]);
            let mut used = 0;
            for b in 0..lay.nb {
                let (lo, hi) = (lay.off[b] as usize, lay.off[b + 1] as usize);
                let mut en_m = 0.0f32;
                let mut en_s = 0.0f32;
                for (&a, &c) in l.coef[lo..hi].iter().zip(&r.coef[lo..hi]) {
                    let m = 0.5 * (a + c);
                    let s = 0.5 * (a - c);
                    en_m += m * m;
                    en_s += s * s;
                }
                // Noise n_M, n_S in mid/side appears as n_M ± n_S in left/right, so
                // each of the two may only take half of the smaller threshold.
                let t = 0.5 * l.thr[b].min(r.thr[b]);
                let lr = (l.thr[b] / l.en[b].max(l.thr[b])) * (r.thr[b] / r.en[b].max(r.thr[b]));
                let ms = (t / en_m.max(t)) * (t / en_s.max(t));
                let use_ms = ms > lr && (l.en[b] > 0.0 || r.en[b] > 0.0);
                lay.ms_used[b] = use_ms;
                if use_ms {
                    used += 1;
                    for (a, c) in l.coef[lo..hi].iter_mut().zip(r.coef[lo..hi].iter_mut()) {
                        let m = 0.5 * (*a + *c);
                        let s = 0.5 * (*a - *c);
                        *a = m;
                        *c = s;
                    }
                    l.en[b] = en_m;
                    r.en[b] = en_s;
                    l.thr[b] = t;
                    r.thr[b] = t;
                    if self.u_min == U_MARGIN {
                        // A channel that stays empty adds no more noise than its own energy. (At a
                        // given bit rate this gains nothing.)
                        if en_s <= t {
                            l.thr[b] = 2.0 * t - en_s;
                        } else if en_m <= t {
                            r.thr[b] = 2.0 * t - en_m;
                        }
                    }
                }
            }
            lay.ms_mode = if used == 0 {
                0
            } else if used == lay.nb {
                2
            } else {
                1
            };
        }
        for i in 0..nch {
            self.chans[el.ch[i]].prepare(&self.layouts[ei]);
        }
    }

    /// Bits of everything except section, scalefactor and spectral data.
    fn side_bits(&self) -> u32 {
        let mut bits = 3; // ID_END
        for (ei, el) in self.elements.iter().enumerate() {
            let lay = &self.layouts[ei];
            let info = if lay.win_seq == SEQ_SHORT { 4 + 4 + 7 } else { 4 + 6 + 1 };
            bits += 3 + 4 + (0..el.nch()).map(|i| self.chans[el.ch[i]].tns.bits()).sum::<u32>();
            match el.kind {
                ElemKind::Cpe => {
                    bits += 1 + info + 2 + if lay.ms_mode == 1 { lay.nb as u32 } else { 0 };
                    bits += 2 * (8 + 3);
                }
                _ => bits += 8 + info + 3,
            }
        }
        bits
    }

    fn eval_frame(&mut self, u: f32, rref: f32, gshift: i32) -> u32 {
        let qt = quant_tables();
        let ct = cost_tables();
        let relax = u > 0.0;
        // Below the masking thresholds: first a uniform safety margin of up to 12 dB,
        // then a noise floor (per spectral line) that sinks below the highest
        // threshold, which spends further bits where they reduce the error most.
        let scale_neg = 2f32.powf(0.5 * u.clamp(U_MARGIN, 0.0));
        let floor = if u < U_MARGIN { self.dref * 2f32.powf(0.5 * (u - U_MARGIN)) } else { f32::INFINITY };
        let r = (2f32.powf(u.max(0.0) / 8.0) - 1.0) * rref;
        let mut bits = self.side_bits();
        for (ei, el) in self.elements.iter().enumerate() {
            for i in 0..el.nch() {
                bits += self.chans[el.ch[i]].eval(qt, ct, &self.layouts[ei], scale_neg, floor, r, relax, gshift);
            }
        }
        bits
    }

    /// Encode the block made of the previous and current frame of every channel.
    fn encode_block(&mut self) -> Vec<u8> {
        for ei in 0..self.elements.len() {
            self.analyse_element(ei);
        }
        // frame statistics: perceptual entropy and the reference for threshold relaxing
        let mut pe = 0.0f32;
        let mut rsum = 0.0f32;
        let mut wsum = 0.0f32;
        let mut dref = 0.0f32;
        for (ei, el) in self.elements.iter().enumerate() {
            let lay = &self.layouts[ei];
            for i in 0..el.nch() {
                let ch = &self.chans[el.ch[i]];
                for b in 0..lay.nb {
                    let w = (lay.off[b + 1] - lay.off[b]) as f32;
                    // the largest noise density any band can end up with
                    dref = dref.max(ch.thr[b].min(ch.en[b]) / w);
                    if ch.en[b] > ch.thr[b] && ch.thr[b] > 0.0 {
                        pe += w * (ch.en[b] / ch.thr[b]).log2();
                        rsum += w * (ch.thr[b] / w).sqrt().sqrt();
                        wsum += w;
                    }
                }
            }
        }
        let rref = if wsum > 0.0 { rsum / wsum } else { 0.0 };
        self.dref = dref * 2f32.powf(0.5 * U_MARGIN);

        let hard_max = self.max_frame_bits;
        let (u, g) = if let Some(u) = self.vbr_u {
            let mut g = 0;
            let mut bits = self.eval_frame(u, rref, 0);
            while bits > hard_max && g < 240 {
                g += 2;
                bits = self.eval_frame(u, rref, g);
            }
            (u, g)
        } else {
            // bit budget from the reservoir
            if self.pe_avg <= 0.0 {
                self.pe_avg = pe;
            }
            let demand =
                if self.pe_avg > 0.0 { (pe / self.pe_avg).clamp(0.5, self.tuning.demand_max).powf(0.6) } else { 1.0 };
            let memory = self.tuning.entropy_memory;
            self.pe_avg = memory * self.pe_avg + (1.0 - memory) * pe;
            let limit = (self.avg_bits + self.reservoir).min(hard_max as f64).floor();
            let base = self.avg_bits + 0.2 * (self.reservoir - 0.7 * self.reservoir_max);
            let least = self.avg_bits + self.reservoir - RESERVOIR_FILL * self.reservoir_max;
            let least = least.max(0.5 * self.avg_bits).min(limit);
            let mut target = (base * demand as f64).clamp(least, limit);
            if self.u_min == U_MARGIN {
                // nobody asked for these bits: a channel that is the same as another gets none
                target =
                    target.min(self.avg_bits * (self.channels - self.idle_channels()) as f64 / self.channels as f64);
            }
            let target = (target.max(64.0) as u32) & !7;
            self.search(target, rref)
        };
        let _ = (u, g);
        let data = self.write_frame();
        if self.vbr_u.is_none() {
            self.reservoir = (self.reservoir + self.avg_bits - (data.len() * 8) as f64).clamp(0.0, self.reservoir_max);
        }
        data
    }

    /// Find the threshold scaling that meets `target` bits; leaves the channels
    /// quantised accordingly.
    fn search(&mut self, target: u32, rref: f32) -> (f32, i32) {
        let (accept, close) = (target - target / self.tuning.accept, self.tuning.close);
        let mut evals = 1;
        let u0 = self.u_prev.clamp(self.u_min, U_MAX);
        let mut last = u0;
        let b0 = self.eval_frame(u0, rref, 0);
        let (mut lo, mut hi, mut b_hi);
        if b0 > target {
            lo = u0;
            let mut step = 1.0f32;
            loop {
                hi = (lo + step).min(U_MAX);
                b_hi = self.eval_frame(hi, rref, 0);
                last = hi;
                evals += 1;
                if b_hi <= target || hi >= U_MAX {
                    break;
                }
                lo = hi;
                step *= 2.0;
            }
            if b_hi > target {
                // even with every threshold fully relaxed: coarsen all bands
                let mut g = 0;
                let mut bits = b_hi;
                while bits > target && g < 250 {
                    g += if bits > target + target / 2 { 4 } else { 1 };
                    bits = self.eval_frame(U_MAX, rref, g);
                }
                self.u_prev = U_MAX;
                return (U_MAX, g);
            }
        } else {
            hi = u0;
            b_hi = b0;
            lo = u0;
            if b_hi < accept {
                let mut step = 1.0f32;
                loop {
                    if hi <= self.u_min {
                        break;
                    }
                    lo = (hi - step).max(self.u_min);
                    let b = self.eval_frame(lo, rref, 0);
                    last = lo;
                    evals += 1;
                    if b > target {
                        break;
                    }
                    hi = lo;
                    b_hi = b;
                    if b_hi >= accept {
                        break;
                    }
                    step *= 2.0;
                }
            }
        }
        // bisect: bits(lo) > target >= bits(hi)
        while b_hi < accept && hi - lo > close && evals < 14 {
            let mid = 0.5 * (lo + hi);
            let b = self.eval_frame(mid, rref, 0);
            last = mid;
            evals += 1;
            if b > target {
                lo = mid;
            } else {
                hi = mid;
                b_hi = b;
            }
        }
        if last != hi {
            self.eval_frame(hi, rref, 0);
        }
        self.u_prev = hi;
        (hi, 0)
    }

    /// Number of bands per window group that actually carry data in any of the
    /// given channels; bands above are dropped by transmitting a smaller `max_sfb`.
    fn used_sfb(chans: &[&Chan], lay: &Layout) -> usize {
        let mut used = 0;
        for ch in chans {
            for g in 0..lay.num_groups {
                for sfb in (used..lay.max_sfb).rev() {
                    if ch.books[g * lay.max_sfb + sfb] != 0 {
                        used = sfb + 1;
                        break;
                    }
                }
            }
        }
        used
    }

    fn write_ics_info(w: &mut BitWriter, lay: &Layout, used_sfb: usize) {
        w.put(1, 0); // ics_reserved_bit
        w.put(2, lay.win_seq as u32);
        w.put(1, 0); // window_shape: sine
        if lay.win_seq == SEQ_SHORT {
            w.put(4, used_sfb as u32);
            let mut grouping = 0u32;
            let mut bit = 6i32;
            for g in 0..lay.num_groups {
                for i in 0..lay.group_len[g] {
                    if g == 0 && i == 0 {
                        continue;
                    }
                    if i != 0 {
                        grouping |= 1 << bit;
                    }
                    bit -= 1;
                }
            }
            w.put(7, grouping);
        } else {
            w.put(6, used_sfb as u32);
            w.put(1, 0); // predictor_data_present
        }
    }

    /// `bands`: the number of bands of a long block at this sample rate.
    fn write_ics(w: &mut BitWriter, ch: &Chan, lay: &Layout, common_window: bool, used_sfb: usize, bands: usize) {
        let nb = lay.nb;
        let max_sfb = lay.max_sfb.max(1);
        let coded = |b: usize| b % max_sfb < used_sfb;
        // effective scalefactors: zero bands inside coded sections repeat a neighbour
        let mut first = 0i32;
        for b in 0..nb {
            if ch.books[b] != 0 && ch.maxabs[b] > 0 {
                first = ch.sf_cur[b] as i32;
                break;
            }
        }
        w.put(8, first as u32);
        if !common_window {
            Self::write_ics_info(w, lay, used_sfb);
        }
        // section data
        let (len_bits, esc) = if lay.win_seq == SEQ_SHORT { (3, 7) } else { (5, 31) };
        let mut b = 0;
        while b < nb {
            if !coded(b) {
                b += 1;
                continue;
            }
            let cb = ch.books[b];
            let mut e = b + 1;
            while e < nb && coded(e) && ch.books[e] == cb && !lay.group_start[e] {
                e += 1;
            }
            w.put(4, cb as u32);
            let mut len = (e - b) as u32;
            while len >= esc {
                w.put(len_bits, esc);
                len -= esc;
            }
            w.put(len_bits, len);
            b = e;
        }
        // scalefactors
        let mut last = first;
        for b in 0..nb {
            if ch.books[b] != 0 {
                let sf = if ch.maxabs[b] > 0 { ch.sf_cur[b] as i32 } else { last };
                huff::put_sf(w, sf - last);
                last = sf;
            }
        }
        w.put(1, 0); // pulse_data_present
        w.put(1, (ch.tns.order > 0) as u32);
        if ch.tns.order > 0 {
            ch.tns.write(w, bands);
        }
        w.put(1, 0); // gain_control_data_present
        for b in 0..nb {
            if ch.books[b] != 0 {
                huff::put_spectrum(w, ch.books[b], &ch.q[lay.off[b] as usize..lay.off[b + 1] as usize]);
            }
        }
    }

    fn write_frame(&self) -> Vec<u8> {
        let mut w = BitWriter::with_capacity(self.max_frame_bits as usize / 8 + 8);
        let bands = self.swb_long.len() - 1;
        for (ei, el) in self.elements.iter().enumerate() {
            let lay = &self.layouts[ei];
            match el.kind {
                ElemKind::Sce | ElemKind::Lfe => {
                    w.put(3, if el.kind == ElemKind::Sce { 0 } else { 3 });
                    w.put(4, el.tag);
                    let ch = &self.chans[el.ch[0]];
                    Self::write_ics(&mut w, ch, lay, false, Self::used_sfb(&[ch], lay), bands);
                }
                ElemKind::Cpe => {
                    w.put(3, 1);
                    w.put(4, el.tag);
                    w.put(1, 1); // common_window
                    let (l, r) = (&self.chans[el.ch[0]], &self.chans[el.ch[1]]);
                    let used = Self::used_sfb(&[l, r], lay);
                    Self::write_ics_info(&mut w, lay, used);
                    // "all bands" would also cover bands that are not transmitted
                    let ms_mode = if lay.ms_mode == 2 && used < lay.max_sfb { 1 } else { lay.ms_mode };
                    w.put(2, if used == 0 { 0 } else { ms_mode });
                    if ms_mode == 1 && used > 0 {
                        for b in 0..lay.nb {
                            if b % lay.max_sfb < used {
                                w.put(1, lay.ms_used[b] as u32);
                            }
                        }
                    }
                    Self::write_ics(&mut w, l, lay, true, used, bands);
                    Self::write_ics(&mut w, r, lay, true, used, bands);
                }
            }
        }
        w.put(3, 7); // ID_END
        w.finish()
    }
}

impl Encoder for AacEncoder {
    fn params(&self) -> &CodecParameters {
        &self.params
    }

    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        let af = match frame {
            Frame::Audio(a) => a,
            _ => return Err(Error::arg("aac: expected an audio frame")),
        };
        if self.flushed {
            return Err(Error::arg("aac: frame sent after flush"));
        }
        if af.channels() != self.channels {
            return Err(Error::arg(format!(
                "aac: frame has {} channels, encoder expects {}",
                af.channels(),
                self.channels
            )));
        }
        if self.first_pts.is_none() {
            self.first_pts = Some(af.pts.map_or(0, |p| rescale(p, af.time_base, self.time_base)));
        }
        match &af.data {
            fffmpeg_core::AudioData::F32(planes) => {
                for (f, p) in self.fifo.iter_mut().zip(planes) {
                    f.extend_from_slice(p);
                }
            }
            other => {
                for (f, p) in self.fifo.iter_mut().zip(other.to_f32()) {
                    f.extend_from_slice(&p);
                }
            }
        }
        self.samples_in += af.samples() as u64;
        while self.fifo[0].len() >= FRAME {
            self.push_frame();
        }
        Ok(())
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        match self.out.pop_front() {
            Some(p) => Ok(p),
            None if self.flushed => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }

    fn flush(&mut self) -> Result<()> {
        if self.flushed {
            return Ok(());
        }
        self.flushed = true;
        if self.samples_in == 0 {
            return Ok(());
        }
        // Zero-pad the last partial frame, then push the two frames of silence that
        // flush the look-ahead and the MDCT overlap.
        let rem = self.fifo[0].len();
        let pad = if rem > 0 { FRAME - rem } else { 0 } + 2 * FRAME;
        for f in self.fifo.iter_mut() {
            f.resize(rem + pad, 0.0);
        }
        while self.fifo[0].len() >= FRAME {
            self.push_frame();
        }
        Ok(())
    }
}

pub fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    Ok(Box::new(AacEncoder::new(cfg)?))
}
