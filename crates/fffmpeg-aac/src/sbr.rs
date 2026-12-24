//! Spectral band replication (ISO/IEC 14496-3, 4.6.18), bitstream side: the SBR
//! header, the frequency band tables derived from it, the envelope / noise floor data
//! of every frame and their dequantisation.
//!
//! Everything in this module depends on the bitstream alone, never on the decoded
//! signal. [`SbrBits`] is the state that runs through the stream (the last header, the
//! previous frame's envelopes for time-direction delta coding, the chirp factors, the
//! noise and sine phase counters, ...); feeding it one frame's extension payload gives
//! a self-contained [`SbrFrame`] that the signal processing in `sbr_dsp` renders. This
//! split is what lets chunks of a stream be synthesised on several cores: the cheap
//! bitstream pass stays sequential, the filterbanks do not have to.
//!
//! Choices the standard leaves open (error handling, when exactly state is reset)
//! follow FFmpeg's decoder so that the output can be compared with it.

use crate::bits::BitReader;
use crate::ps::{PsBits, PsFrame};
use crate::sbr_tables::*;
use crate::vlc::Vlc;
use fffmpeg_core::{Error, Result};
use std::sync::{Arc, OnceLock};

/// Largest number of envelopes in a frame.
pub(crate) const MAX_ENV: usize = 5;
/// Largest number of QMF bands the high band may cover.
pub(crate) const MAX_M: usize = 48;
/// Largest number of noise floor bands.
pub(crate) const MAX_NQ: usize = 5;

/// Syntactic element types as numbered in the bitstream.
pub(crate) const ID_SCE: i8 = 0;
pub(crate) const ID_CPE: i8 = 1;
pub(crate) const ID_LFE: i8 = 3;

const FIXFIX: u8 = 0;
const VARFIX: u8 = 2;

const EXTENSION_ID_PS: u32 = 2;
const NOISE_FLOOR_OFFSET: i32 = 6;

/// A Huffman codebook of deltas centred on zero.
pub(crate) struct DeltaVlc {
    vlc: Vlc,
    lav: i32,
}

impl DeltaVlc {
    pub(crate) fn new(book: &[(u32, u8)]) -> DeltaVlc {
        let packed: Vec<u32> = book.iter().map(|&(code, len)| code << 5 | len as u32).collect();
        DeltaVlc { vlc: Vlc::new(&packed), lav: (book.len() as i32 - 1) / 2 }
    }

    /// The symbol index (0-based position in the table).
    #[inline]
    pub(crate) fn symbol(&self, r: &mut BitReader) -> i32 {
        self.vlc.decode(r) as i32
    }

    /// The decoded delta.
    #[inline]
    pub(crate) fn delta(&self, r: &mut BitReader) -> i32 {
        self.vlc.decode(r) as i32 - self.lav
    }
}

struct Books {
    t_env_15: DeltaVlc,
    f_env_15: DeltaVlc,
    t_bal_15: DeltaVlc,
    f_bal_15: DeltaVlc,
    t_env_30: DeltaVlc,
    f_env_30: DeltaVlc,
    t_bal_30: DeltaVlc,
    f_bal_30: DeltaVlc,
    t_noise_30: DeltaVlc,
    t_noise_bal_30: DeltaVlc,
}

fn books() -> &'static Books {
    static B: OnceLock<Books> = OnceLock::new();
    B.get_or_init(|| Books {
        t_env_15: DeltaVlc::new(&T_HUFFMAN_ENV_1_5DB),
        f_env_15: DeltaVlc::new(&F_HUFFMAN_ENV_1_5DB),
        t_bal_15: DeltaVlc::new(&T_HUFFMAN_ENV_BAL_1_5DB),
        f_bal_15: DeltaVlc::new(&F_HUFFMAN_ENV_BAL_1_5DB),
        t_env_30: DeltaVlc::new(&T_HUFFMAN_ENV_3_0DB),
        f_env_30: DeltaVlc::new(&F_HUFFMAN_ENV_3_0DB),
        t_bal_30: DeltaVlc::new(&T_HUFFMAN_ENV_BAL_3_0DB),
        f_bal_30: DeltaVlc::new(&F_HUFFMAN_ENV_BAL_3_0DB),
        t_noise_30: DeltaVlc::new(&T_HUFFMAN_NOISE_3_0DB),
        t_noise_bal_30: DeltaVlc::new(&T_HUFFMAN_NOISE_BAL_3_0DB),
    })
}

fn bad(msg: &'static str) -> Error {
    Error::invalid(format!("aac sbr: {msg}"))
}

// ------------------------------------------------------------------ frequency tables

/// The header fields the frequency tables are built from; a change resets the tool.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Spectrum {
    start_freq: i8,
    stop_freq: i8,
    xover_band: i8,
    freq_scale: i8,
    alter_scale: i8,
    noise_bands: i8,
}

const NO_SPECTRUM: Spectrum =
    Spectrum { start_freq: -1, stop_freq: -1, xover_band: -1, freq_scale: -1, alter_scale: -1, noise_bands: -1 };

/// Frequency band tables (4.6.18.3.2). All borders are QMF band numbers.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct FreqTables {
    /// First band of the master table.
    pub k0: usize,
    /// One past the last band of the master table.
    pub k2: usize,
    pub n_master: usize,
    pub f_master: [u8; 50],
    /// Number of envelope bands at low and high frequency resolution.
    pub n: [usize; 2],
    pub f_low: [u8; 26],
    pub f_high: [u8; 50],
    /// First band of the high band and its width.
    pub kx: usize,
    pub m: usize,
    pub n_q: usize,
    pub f_noise: [u8; 6],
    pub n_lim: usize,
    pub f_lim: [u8; 32],
    pub num_patches: usize,
    pub patch_num: [u8; 6],
    pub patch_start: [u8; 6],
}

impl Default for FreqTables {
    /// The tables of pure upsampling: the whole core band, no high band.
    fn default() -> FreqTables {
        FreqTables {
            k0: 0,
            k2: 0,
            n_master: 0,
            f_master: [0; 50],
            n: [0; 2],
            f_low: [0; 26],
            f_high: [0; 50],
            kx: 32,
            m: 0,
            n_q: 0,
            f_noise: [0; 6],
            n_lim: 0,
            f_lim: [0; 32],
            num_patches: 0,
            patch_num: [0; 6],
            patch_start: [0; 6],
        }
    }
}

impl FreqTables {
    /// Borders of the envelope bands at frequency resolution `res` (0 = low).
    #[inline]
    pub fn env_table(&self, res: u8) -> &[u8] {
        if res != 0 {
            &self.f_high[..=self.n[1]]
        } else {
            &self.f_low[..=self.n[0]]
        }
    }
}

/// `num` band widths that grow geometrically from `start` to `stop`.
fn make_bands(bands: &mut [i32], start: usize, stop: usize, num: usize) {
    let base = (stop as f32 / start as f32).powf(1.0 / num as f32);
    let mut prod = start as f32;
    let mut previous = start as i32;
    for band in bands.iter_mut().take(num - 1) {
        prod *= base;
        let present = prod.round_ties_even() as i32;
        *band = present - previous;
        previous = present;
    }
    bands[num - 1] = stop as i32 - previous;
}

const SBR_OFFSET: [[i8; 16]; 6] = [
    [-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7],
    [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13],
    [-5, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16],
    [-6, -4, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16],
    [-4, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16, 20],
    [-2, -1, 0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 13, 16, 20, 24],
];

/// Master frequency band table (4.6.18.3.2.1).
fn make_f_master(t: &mut FreqTables, rate: u32, sp: &Spectrum) -> Result<()> {
    let offsets = match rate {
        16000 => &SBR_OFFSET[0],
        22050 => &SBR_OFFSET[1],
        24000 => &SBR_OFFSET[2],
        32000 => &SBR_OFFSET[3],
        44100 | 48000 | 64000 => &SBR_OFFSET[4],
        88200 | 96000 | 128000 | 176400 | 192000 => &SBR_OFFSET[5],
        _ => return Err(bad("unsupported sample rate")),
    };
    let temp: u32 = if rate < 32000 {
        3000
    } else if rate < 64000 {
        4000
    } else {
        5000
    };
    let start_min = ((temp << 7) + (rate >> 1)) / rate;
    let stop_min = ((temp << 8) + (rate >> 1)) / rate;
    let k0 = start_min as i32 + offsets[sp.start_freq as usize] as i32;
    if k0 <= 0 {
        return Err(bad("invalid start frequency"));
    }
    let k0 = k0 as usize;
    let mut k2 = match sp.stop_freq {
        0..=13 => {
            let mut stop_dk = [0i32; 13];
            make_bands(&mut stop_dk, stop_min as usize, 64, 13);
            stop_dk.sort_unstable();
            stop_min as i32 + stop_dk[..sp.stop_freq as usize].iter().sum::<i32>()
        }
        14 => 2 * k0 as i32,
        15 => 3 * k0 as i32,
        _ => return Err(bad("invalid stop frequency")),
    };
    k2 = k2.min(64);
    let max_qmf_subbands = if rate <= 32000 {
        48
    } else if rate == 44100 {
        35
    } else {
        32
    };
    if k2 - k0 as i32 > max_qmf_subbands || k2 <= k0 as i32 {
        return Err(bad("invalid number of QMF subbands"));
    }
    let k2 = k2 as usize;
    t.k0 = k0;
    t.k2 = k2;
    let check_n_master = |n_master: i32| -> Result<()> {
        if n_master <= 0 || n_master > 49 {
            return Err(bad("invalid master table size"));
        }
        if sp.xover_band as i32 >= n_master {
            return Err(bad("crossover band beyond the master table"));
        }
        Ok(())
    };
    let mut f = [0i32; 50];
    if sp.freq_scale == 0 {
        let dk = sp.alter_scale as i32 + 1;
        let n_master = (((k2 - k0) as i32 + (dk & 2)) >> dk) << 1;
        check_n_master(n_master)?;
        let n_master = n_master as usize;
        for v in f[1..=n_master].iter_mut() {
            *v = dk;
        }
        let k2diff = (k2 - k0) as i32 - n_master as i32 * dk;
        if k2diff < 0 {
            f[1] -= 1;
            if n_master >= 2 {
                f[2] -= (k2diff < -1) as i32;
            }
        } else if k2diff != 0 {
            f[n_master] += 1;
        }
        f[0] = k0 as i32;
        for k in 1..=n_master {
            f[k] += f[k - 1];
        }
        t.n_master = n_master;
    } else {
        let half_bands = 7 - sp.freq_scale as i32;
        let (two_regions, k1) = if 49 * k2 > 110 * k0 { (true, 2 * k0) } else { (false, k2) };
        let num_bands_0 = ((half_bands as f32 * (k1 as f32 / k0 as f32).log2()).round_ties_even() as i32) * 2;
        if num_bands_0 <= 0 || num_bands_0 > 48 {
            return Err(bad("invalid number of bands"));
        }
        let num_bands_0 = num_bands_0 as usize;
        let mut vk0 = [0i32; 50];
        make_bands(&mut vk0[1..], k0, k1, num_bands_0);
        vk0[1..=num_bands_0].sort_unstable();
        let vdk0_max = vk0[num_bands_0];
        vk0[0] = k0 as i32;
        for k in 1..=num_bands_0 {
            if vk0[k] <= 0 {
                return Err(bad("invalid band width"));
            }
            vk0[k] += vk0[k - 1];
        }
        if two_regions {
            let invwarp: f32 = if sp.alter_scale != 0 { (10.0f64 / 13.0) as f32 } else { 1.0 };
            let num_bands_1 =
                ((half_bands as f32 * invwarp * (k2 as f32 / k1 as f32).log2()).round_ties_even() as i32) * 2;
            if num_bands_1 <= 0 || num_bands_0 as i32 + num_bands_1 > 49 {
                return Err(bad("invalid number of bands"));
            }
            let num_bands_1 = num_bands_1 as usize;
            let mut vk1 = [0i32; 50];
            make_bands(&mut vk1[1..], k1, k2, num_bands_1);
            let vdk1_min = *vk1[1..=num_bands_1].iter().min().unwrap();
            if vdk1_min < vdk0_max {
                vk1[1..=num_bands_1].sort_unstable();
                let change = (vdk0_max - vk1[1]).min((vk1[num_bands_1] - vk1[1]) >> 1);
                vk1[1] += change;
                vk1[num_bands_1] -= change;
            }
            vk1[1..=num_bands_1].sort_unstable();
            vk1[0] = k1 as i32;
            for k in 1..=num_bands_1 {
                if vk1[k] <= 0 {
                    return Err(bad("invalid band width"));
                }
                vk1[k] += vk1[k - 1];
            }
            let n_master = num_bands_0 + num_bands_1;
            check_n_master(n_master as i32)?;
            f[..=num_bands_0].copy_from_slice(&vk0[..=num_bands_0]);
            f[num_bands_0 + 1..=n_master].copy_from_slice(&vk1[1..=num_bands_1]);
            t.n_master = n_master;
        } else {
            check_n_master(num_bands_0 as i32)?;
            f[..=num_bands_0].copy_from_slice(&vk0[..=num_bands_0]);
            t.n_master = num_bands_0;
        }
    }
    for k in 0..=t.n_master {
        if !(0..=64).contains(&f[k]) {
            return Err(bad("master table out of range"));
        }
        t.f_master[k] = f[k] as u8;
    }
    Ok(())
}

/// The patches the high band is built from (4.6.18.6.3).
fn calc_patches(t: &mut FreqTables, rate: u32) -> Result<()> {
    let k0 = t.k0 as i32;
    let (mut last_k, mut last_msb) = (-1i32, -1i32);
    let mut sb = 0i32;
    let mut msb = k0;
    let mut usb = t.kx as i32;
    let goal_sb = (((1000u32 << 11) + (rate >> 1)) / rate) as i32;
    let top = (t.kx + t.m) as i32;
    t.num_patches = 0;
    let mut k = if goal_sb < top {
        let mut k = 0;
        while (t.f_master[k] as i32) < goal_sb {
            k += 1;
        }
        k as i32
    } else {
        t.n_master as i32
    };
    loop {
        let mut odd = 0;
        if k == last_k && msb == last_msb {
            return Err(bad("patch construction failed"));
        }
        last_k = k;
        last_msb = msb;
        let mut i = k;
        while i == k || sb > (k0 - 1 + msb - odd) {
            if i < 0 {
                return Err(bad("patch construction failed"));
            }
            sb = t.f_master[i as usize] as i32;
            odd = (sb + k0) & 1;
            i -= 1;
        }
        if t.num_patches > 5 {
            return Err(bad("too many patches"));
        }
        let num = (sb - usb).max(0);
        let start = k0 - odd - num;
        if start < 0 {
            return Err(bad("patch construction failed"));
        }
        t.patch_num[t.num_patches] = num as u8;
        t.patch_start[t.num_patches] = start as u8;
        if num > 0 {
            usb = sb;
            msb = sb;
            t.num_patches += 1;
        } else {
            msb = t.kx as i32;
        }
        if t.f_master[k as usize] as i32 - sb < 3 {
            k = t.n_master as i32;
        }
        if sb == top {
            break;
        }
    }
    if t.num_patches > 1 && t.patch_num[t.num_patches - 1] < 3 {
        t.num_patches -= 1;
    }
    Ok(())
}

/// Limiter band table (4.6.18.3.2.3).
fn make_f_lim(t: &mut FreqTables, limiter_bands: u8) {
    if limiter_bands == 0 || t.num_patches == 0 {
        t.f_lim[0] = t.f_low[0];
        t.f_lim[1] = t.f_low[t.n[0]];
        t.n_lim = 1;
        return;
    }
    // 2^(0.49 / bands per octave) for 1.2, 2 and 3 bands per octave
    const BANDS_WARPED: [f64; 3] = [1.327_151_742_338_568, 1.185_092_770_941_582, 1.119_871_604_046_759];
    let warped = BANDS_WARPED[limiter_bands as usize - 1] as f32;
    let mut patch_borders = [0u8; 7];
    patch_borders[0] = t.kx as u8;
    for k in 1..=t.num_patches {
        patch_borders[k] = patch_borders[k - 1] + t.patch_num[k - 1];
    }
    let is_patch_border = |v: u8| patch_borders[..=t.num_patches].contains(&v);
    let mut lim = [0u8; 32];
    lim[..=t.n[0]].copy_from_slice(&t.f_low[..=t.n[0]]);
    let total = t.n[0] + t.num_patches;
    if t.num_patches > 1 {
        lim[t.n[0] + 1..total].copy_from_slice(&patch_borders[1..t.num_patches]);
    }
    lim[..total].sort_unstable();
    let mut n_lim = t.n[0] + t.num_patches - 1;
    let (mut out, mut inp) = (0usize, 1usize);
    while out < n_lim {
        if lim[inp] as f32 >= lim[out] as f32 * warped {
            out += 1;
            lim[out] = lim[inp];
            inp += 1;
        } else if lim[inp] == lim[out] || !is_patch_border(lim[inp]) {
            inp += 1;
            n_lim -= 1;
        } else if !is_patch_border(lim[out]) {
            lim[out] = lim[inp];
            inp += 1;
            n_lim -= 1;
        } else {
            out += 1;
            lim[out] = lim[inp];
            inp += 1;
        }
    }
    t.f_lim = lim;
    t.n_lim = n_lim;
}

/// The tables derived from the master table (4.6.18.3.2.2).
fn make_f_derived(t: &mut FreqTables, rate: u32, sp: &Spectrum, limiter_bands: u8) -> Result<()> {
    let xover = sp.xover_band as usize;
    t.n[1] = t.n_master - xover;
    t.n[0] = (t.n[1] + 1) >> 1;
    t.f_high[..=t.n[1]].copy_from_slice(&t.f_master[xover..=t.n_master]);
    t.m = (t.f_high[t.n[1]] - t.f_high[0]) as usize;
    t.kx = t.f_high[0] as usize;
    if t.kx + t.m > 64 {
        return Err(bad("stop frequency border too high"));
    }
    if t.kx > 32 {
        return Err(bad("start frequency border too high"));
    }
    if t.m > MAX_M {
        return Err(bad("high band too wide"));
    }
    t.f_low[0] = t.f_high[0];
    let odd = t.n[1] & 1;
    for k in 1..=t.n[0] {
        t.f_low[k] = t.f_high[2 * k - odd];
    }
    let n_q = (sp.noise_bands as f32 * (t.k2 as f32 / t.kx as f32).log2()).round_ties_even() as i32;
    let n_q = n_q.max(1) as usize;
    if n_q > MAX_NQ {
        return Err(bad("too many noise floor bands"));
    }
    t.n_q = n_q;
    t.f_noise[0] = t.f_low[0];
    let mut temp = 0usize;
    for k in 1..=n_q {
        temp += (t.n[0] - temp) / (n_q + 1 - k);
        t.f_noise[k] = t.f_low[temp];
    }
    calc_patches(t, rate)?;
    make_f_lim(t, limiter_bands);
    Ok(())
}

// ------------------------------------------------------------------ stream state

/// Bitstream state of one channel of an SBR element.
#[derive(Clone)]
struct ChanBits {
    frame_class: u8,
    num_env: usize,
    amp_res: bool,
    /// Frequency resolution per envelope; `[0]` is the last one of the previous frame.
    freq_res: [u8; MAX_ENV + 1],
    /// Envelope time borders in time slots.
    t_env: [u8; MAX_ENV + 1],
    /// Stop border of the previous frame.
    t_env_num_env_old: u8,
    num_noise: usize,
    t_q: [u8; 3],
    df_env: [bool; MAX_ENV],
    df_noise: [bool; 2],
    /// Inverse filtering mode per noise band: `[0]` current, `[1]` previous frame.
    invf_mode: [[u8; MAX_NQ]; 2],
    /// Quantised envelope scalefactors; `[0]` is the last envelope of the previous frame.
    env_facs_q: [[u8; MAX_M]; MAX_ENV + 1],
    noise_facs_q: [[u8; MAX_NQ]; 3],
    env_facs: [[f32; MAX_M]; MAX_ENV],
    noise_facs: [[f32; MAX_NQ]; 2],
    add_harmonic_flag: bool,
    add_harmonic: [bool; MAX_M],
    /// Envelope a transient starts in: `[1]` this frame, `[0]` carried over from the
    /// previous one (-1 = none).
    e_a: [i8; 2],
    /// Chirp factors of the inverse filter.
    bw_array: [f32; MAX_NQ],
    /// Bands that carried a sinusoid in the last envelope of the previous frame.
    s_index_prev: [bool; MAX_M],
    f_indexnoise: u16,
    f_indexsine: u8,
}

impl ChanBits {
    fn new() -> ChanBits {
        ChanBits {
            frame_class: 0,
            num_env: 0,
            amp_res: false,
            freq_res: [0; MAX_ENV + 1],
            t_env: [0; MAX_ENV + 1],
            t_env_num_env_old: 0,
            num_noise: 0,
            t_q: [0; 3],
            df_env: [false; MAX_ENV],
            df_noise: [false; 2],
            invf_mode: [[0; MAX_NQ]; 2],
            env_facs_q: [[0; MAX_M]; MAX_ENV + 1],
            noise_facs_q: [[0; MAX_NQ]; 3],
            env_facs: [[0.0; MAX_M]; MAX_ENV],
            noise_facs: [[0.0; MAX_NQ]; 2],
            add_harmonic_flag: false,
            add_harmonic: [false; MAX_M],
            e_a: [0, -1],
            bw_array: [0.0; MAX_NQ],
            s_index_prev: [false; MAX_M],
            f_indexnoise: 0,
            f_indexsine: 0,
        }
    }
}

/// What one channel needs to render a frame.
#[derive(Clone)]
pub(crate) struct ChanFrame {
    pub num_env: usize,
    pub t_env: [u8; MAX_ENV + 1],
    pub t_env_num_env_old: u8,
    /// Frequency resolution of envelope `e`.
    pub freq_res: [u8; MAX_ENV],
    pub num_noise: usize,
    pub t_q: [u8; 3],
    pub e_a: [i8; 2],
    /// Dequantised envelope scalefactors per envelope and envelope band.
    pub env_facs: [[f32; MAX_M]; MAX_ENV],
    /// Dequantised noise floor scalefactors per noise envelope and noise band.
    pub noise_facs: [[f32; MAX_NQ]; 2],
    pub bw_array: [f32; MAX_NQ],
    pub add_harmonic_flag: bool,
    pub add_harmonic: [bool; MAX_M],
    pub s_index_prev: [bool; MAX_M],
    /// Phase counters at the start of the frame.
    pub indexnoise: usize,
    pub indexsine: usize,
}

/// One frame of one SBR element, ready to be rendered.
#[derive(Clone)]
pub(crate) struct SbrFrame {
    /// High frequency reconstruction is active (otherwise the element is only upsampled).
    pub start: bool,
    /// The header changed the frequency tables in this frame.
    pub reset: bool,
    /// First band of the high band: `[0]` previous frame, `[1]` this frame.
    pub kx: [usize; 2],
    pub m: [usize; 2],
    pub tabs: Arc<FreqTables>,
    pub limiter_gains: u8,
    pub interpol_freq: bool,
    pub smoothing_mode: bool,
    pub ch: [ChanFrame; 2],
    /// Parametric stereo parameters; `None` plays the mono signal on both channels.
    pub ps: Option<Box<PsFrame>>,
    /// The stream has carried parametric stereo data (in this frame or before).
    pub ps_data: bool,
}

/// Bitstream state of one SBR element (one per SCE / CPE / LFE of the stream).
#[derive(Clone)]
pub(crate) struct SbrBits {
    /// Output rate of the tool: twice the rate of the core coder.
    sample_rate: u32,
    start: bool,
    ready_for_dequant: bool,
    id_aac: i8,
    reset: bool,
    spectrum: Spectrum,
    amp_res_header: bool,
    limiter_bands: u8,
    limiter_gains: u8,
    interpol_freq: bool,
    smoothing_mode: bool,
    coupling: bool,
    kx: [usize; 2],
    m: [usize; 2],
    kx_and_m_pushed: bool,
    tabs: Arc<FreqTables>,
    data: [ChanBits; 2],
    ps: PsBits,
    /// Parametric stereo data was seen at least once.
    pub(crate) ps_seen: bool,
}

/// The extension payload of one element: the bits after the 4 bit extension type.
#[derive(Clone)]
pub(crate) struct SbrPayload {
    pub data: Vec<u8>,
    /// Payload size in bits (`8 * count - 4`).
    pub bits: usize,
    pub crc: bool,
}

impl SbrBits {
    pub(crate) fn new(sample_rate: u32) -> SbrBits {
        SbrBits {
            sample_rate,
            start: false,
            ready_for_dequant: false,
            id_aac: -1,
            reset: false,
            spectrum: NO_SPECTRUM,
            amp_res_header: false,
            limiter_bands: 0,
            limiter_gains: 0,
            interpol_freq: false,
            smoothing_mode: false,
            coupling: false,
            kx: [32, 32],
            m: [0, 0],
            kx_and_m_pushed: false,
            tabs: Arc::new(FreqTables::default()),
            data: [ChanBits::new(), ChanBits::new()],
            ps: PsBits::new(),
            ps_seen: false,
        }
    }

    pub(crate) fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Fall back to pure upsampling until the next header.
    fn turnoff(&mut self) {
        self.start = false;
        self.ready_for_dequant = false;
        self.kx[1] = 32;
        self.m[1] = 0;
        self.data[0].e_a[1] = -1;
        self.data[1].e_a[1] = -1;
        self.spectrum = NO_SPECTRUM;
    }

    fn read_header(&mut self, r: &mut BitReader) -> Result<()> {
        let old_limiter_bands = self.limiter_bands;
        let old_spectrum = self.spectrum;
        self.start = true;
        self.ready_for_dequant = false;
        self.amp_res_header = r.read(1)? != 0;
        self.spectrum.start_freq = r.read(4)? as i8;
        self.spectrum.stop_freq = r.read(4)? as i8;
        self.spectrum.xover_band = r.read(3)? as i8;
        r.read(2)?; // bs_reserved
        let extra_1 = r.read(1)? != 0;
        let extra_2 = r.read(1)? != 0;
        if extra_1 {
            self.spectrum.freq_scale = r.read(2)? as i8;
            self.spectrum.alter_scale = r.read(1)? as i8;
            self.spectrum.noise_bands = r.read(2)? as i8;
        } else {
            self.spectrum.freq_scale = 2;
            self.spectrum.alter_scale = 1;
            self.spectrum.noise_bands = 2;
        }
        if self.spectrum != old_spectrum {
            self.reset = true;
        }
        if extra_2 {
            self.limiter_bands = r.read(2)? as u8;
            self.limiter_gains = r.read(2)? as u8;
            self.interpol_freq = r.read(1)? != 0;
            self.smoothing_mode = r.read(1)? != 0;
        } else {
            self.limiter_bands = 2;
            self.limiter_gains = 2;
            self.interpol_freq = true;
            self.smoothing_mode = true;
        }
        if self.limiter_bands != old_limiter_bands && !self.reset {
            let mut t = (*self.tabs).clone();
            make_f_lim(&mut t, self.limiter_bands);
            self.tabs = Arc::new(t);
        }
        Ok(())
    }

    /// Rebuild the frequency tables after a header that changed them.
    fn do_reset(&mut self) {
        let mut t = FreqTables::default();
        let made = make_f_master(&mut t, self.sample_rate, &self.spectrum)
            .and_then(|()| make_f_derived(&mut t, self.sample_rate, &self.spectrum, self.limiter_bands));
        match made {
            Ok(()) => {
                self.kx[1] = t.kx;
                self.m[1] = t.m;
                self.tabs = Arc::new(t);
                self.data[0].f_indexnoise = 0;
                self.data[1].f_indexnoise = 0;
            }
            Err(_) => self.turnoff(),
        }
    }

    /// sbr_grid(): the time / frequency grid of a frame.
    fn read_grid(&mut self, r: &mut BitReader, ch: usize) -> Result<()> {
        const CEIL_LOG2: [u32; 6] = [0, 1, 2, 2, 3, 3];
        let amp_res_header = self.amp_res_header;
        let d = &mut self.data[ch];
        let num_env_old = d.num_env;
        let mut abs_bord_trail = 16i32;
        let mut pointer = 0usize;
        d.freq_res[0] = d.freq_res[d.num_env];
        d.amp_res = amp_res_header;
        d.t_env_num_env_old = d.t_env[num_env_old];
        let frame_class = r.read(2)? as u8;
        let mut t_env = [0i32; MAX_ENV + 1];
        let num_env;
        match frame_class {
            FIXFIX => {
                num_env = 1usize << r.read(2)?;
                if num_env > 4 {
                    return Err(bad("too many envelopes"));
                }
                t_env[0] = 0;
                t_env[num_env] = abs_bord_trail;
                let step = (abs_bord_trail + (num_env as i32 >> 1)) / num_env as i32;
                for i in 1..num_env {
                    t_env[i] = t_env[i - 1] + step;
                }
                let res = r.read(1)? as u8;
                for i in 1..=num_env {
                    d.freq_res[i] = res;
                }
                if num_env == 1 {
                    d.amp_res = false;
                }
            }
            1 => {
                // FIXVAR
                abs_bord_trail += r.read(2)? as i32;
                let num_rel_trail = r.read(2)? as usize;
                num_env = num_rel_trail + 1;
                t_env[0] = 0;
                t_env[num_env] = abs_bord_trail;
                for i in 0..num_rel_trail {
                    t_env[num_env - 1 - i] = t_env[num_env - i] - 2 * r.read(2)? as i32 - 2;
                }
                pointer = r.read(CEIL_LOG2[num_env])? as usize;
                for i in 0..num_env {
                    d.freq_res[num_env - i] = r.read(1)? as u8;
                }
            }
            VARFIX => {
                t_env[0] = r.read(2)? as i32;
                let num_rel_lead = r.read(2)? as usize;
                num_env = num_rel_lead + 1;
                t_env[num_env] = abs_bord_trail;
                for i in 0..num_rel_lead {
                    t_env[i + 1] = t_env[i] + 2 * r.read(2)? as i32 + 2;
                }
                pointer = r.read(CEIL_LOG2[num_env])? as usize;
                for i in 1..=num_env {
                    d.freq_res[i] = r.read(1)? as u8;
                }
            }
            _ => {
                // VARVAR
                t_env[0] = r.read(2)? as i32;
                abs_bord_trail += r.read(2)? as i32;
                let num_rel_lead = r.read(2)? as usize;
                let num_rel_trail = r.read(2)? as usize;
                num_env = num_rel_lead + num_rel_trail + 1;
                if num_env > MAX_ENV {
                    return Err(bad("too many envelopes"));
                }
                t_env[num_env] = abs_bord_trail;
                for i in 0..num_rel_lead {
                    t_env[i + 1] = t_env[i] + 2 * r.read(2)? as i32 + 2;
                }
                for i in 0..num_rel_trail {
                    t_env[num_env - 1 - i] = t_env[num_env - i] - 2 * r.read(2)? as i32 - 2;
                }
                pointer = r.read(CEIL_LOG2[num_env])? as usize;
                for i in 1..=num_env {
                    d.freq_res[i] = r.read(1)? as u8;
                }
            }
        }
        d.frame_class = frame_class;
        d.num_env = num_env;
        for (dst, &src) in d.t_env.iter_mut().zip(&t_env) {
            *dst = src.clamp(0, 255) as u8;
        }
        if pointer > num_env + 1 {
            return Err(bad("transient pointer outside the envelopes"));
        }
        for i in 1..=num_env {
            if t_env[i - 1] >= t_env[i] || t_env[i - 1] < 0 {
                return Err(bad("time borders are not strictly monotone"));
            }
        }
        d.num_noise = (num_env > 1) as usize + 1;
        d.t_q[0] = d.t_env[0];
        d.t_q[d.num_noise] = d.t_env[num_env];
        if d.num_noise > 1 {
            let idx = if frame_class == FIXFIX {
                num_env >> 1
            } else if frame_class & 1 != 0 {
                num_env - (pointer.max(2) - 1)
            } else if pointer == 0 {
                1
            } else if pointer == 1 {
                num_env - 1
            } else {
                pointer - 1
            };
            d.t_q[1] = d.t_env[idx];
        }
        d.e_a[0] = -((d.e_a[1] as i32 != num_env_old as i32) as i8);
        d.e_a[1] = -1;
        if frame_class & 1 != 0 && pointer != 0 {
            d.e_a[1] = (num_env + 1 - pointer) as i8;
        } else if frame_class == VARFIX && pointer > 1 {
            d.e_a[1] = pointer as i8 - 1;
        }
        Ok(())
    }

    /// The second channel of a coupled pair shares the grid of the first.
    fn copy_grid(&mut self) {
        let (a, b) = self.data.split_at_mut(1);
        let (src, dst) = (&a[0], &mut b[0]);
        dst.freq_res[0] = dst.freq_res[dst.num_env];
        dst.t_env_num_env_old = dst.t_env[dst.num_env];
        dst.e_a[0] = -((dst.e_a[1] as i32 != dst.num_env as i32) as i8);
        dst.freq_res[1..].copy_from_slice(&src.freq_res[1..]);
        dst.t_env = src.t_env;
        dst.t_q = src.t_q;
        dst.num_env = src.num_env;
        dst.amp_res = src.amp_res;
        dst.num_noise = src.num_noise;
        dst.frame_class = src.frame_class;
        dst.e_a[1] = src.e_a[1];
    }

    fn read_dtdf(&mut self, r: &mut BitReader, ch: usize) -> Result<()> {
        let d = &mut self.data[ch];
        for i in 0..d.num_env {
            d.df_env[i] = r.read(1)? != 0;
        }
        for i in 0..d.num_noise {
            d.df_noise[i] = r.read(1)? != 0;
        }
        Ok(())
    }

    fn read_invf(&mut self, r: &mut BitReader, ch: usize) -> Result<()> {
        let n_q = self.tabs.n_q;
        let d = &mut self.data[ch];
        d.invf_mode[1] = d.invf_mode[0];
        for i in 0..n_q {
            d.invf_mode[0][i] = r.read(2)? as u8;
        }
        Ok(())
    }

    fn read_envelope(&mut self, r: &mut BitReader, ch: usize) -> Result<()> {
        let b = books();
        let balance = self.coupling && ch == 1;
        let delta = balance as i32 + 1;
        let n = self.tabs.n;
        let odd = n[1] & 1;
        let d = &mut self.data[ch];
        let (bits, t_huff, f_huff) = match (balance, d.amp_res) {
            (true, true) => (5, &b.t_bal_30, &b.f_bal_30),
            (true, false) => (6, &b.t_bal_15, &b.f_bal_15),
            (false, true) => (6, &b.t_env_30, &b.f_env_30),
            (false, false) => (7, &b.t_env_15, &b.f_env_15),
        };
        let store = |v: i32| -> Result<u8> {
            if (0..=127).contains(&v) {
                Ok(v as u8)
            } else {
                Err(bad("envelope scalefactor out of range"))
            }
        };
        for i in 0..d.num_env {
            let bands = n[d.freq_res[i + 1] as usize];
            if d.df_env[i] {
                let (prev, cur) = d.env_facs_q.split_at_mut(i + 1);
                let (prev, cur) = (&prev[i], &mut cur[0]);
                if d.freq_res[i + 1] == d.freq_res[i] {
                    for j in 0..bands {
                        cur[j] = store(prev[j] as i32 + delta * t_huff.delta(r))?;
                    }
                } else if d.freq_res[i + 1] != 0 {
                    for j in 0..bands {
                        // the low resolution band that contains high resolution band j
                        let k = (j + odd) >> 1;
                        cur[j] = store(prev[k] as i32 + delta * t_huff.delta(r))?;
                    }
                } else {
                    for j in 0..bands {
                        // the high resolution band that starts low resolution band j
                        let k = if j > 0 { 2 * j - odd } else { 0 };
                        cur[j] = store(prev[k] as i32 + delta * t_huff.delta(r))?;
                    }
                }
            } else {
                let cur = &mut d.env_facs_q[i + 1];
                cur[0] = store(delta * r.read(bits)? as i32)?;
                for j in 1..bands {
                    cur[j] = store(cur[j - 1] as i32 + delta * f_huff.delta(r))?;
                }
            }
        }
        d.env_facs_q[0] = d.env_facs_q[d.num_env];
        Ok(())
    }

    fn read_noise(&mut self, r: &mut BitReader, ch: usize) -> Result<()> {
        let b = books();
        let balance = self.coupling && ch == 1;
        let delta = balance as i32 + 1;
        let n_q = self.tabs.n_q;
        let d = &mut self.data[ch];
        let (t_huff, f_huff) = if balance { (&b.t_noise_bal_30, &b.f_bal_30) } else { (&b.t_noise_30, &b.f_env_30) };
        let store = |v: i32| -> Result<u8> {
            if (0..=30).contains(&v) {
                Ok(v as u8)
            } else {
                Err(bad("noise floor scalefactor out of range"))
            }
        };
        for i in 0..d.num_noise {
            if d.df_noise[i] {
                for j in 0..n_q {
                    d.noise_facs_q[i + 1][j] = store(d.noise_facs_q[i][j] as i32 + delta * t_huff.delta(r))?;
                }
            } else {
                d.noise_facs_q[i + 1][0] = store(delta * r.read(5)? as i32)?;
                for j in 1..n_q {
                    d.noise_facs_q[i + 1][j] = store(d.noise_facs_q[i + 1][j - 1] as i32 + delta * f_huff.delta(r))?;
                }
            }
        }
        d.noise_facs_q[0] = d.noise_facs_q[d.num_noise];
        Ok(())
    }

    fn read_harmonics(&mut self, r: &mut BitReader, ch: usize) -> Result<()> {
        let n_high = self.tabs.n[1];
        let d = &mut self.data[ch];
        d.add_harmonic_flag = r.read(1)? != 0;
        if d.add_harmonic_flag {
            for i in 0..n_high {
                d.add_harmonic[i] = r.read(1)? != 0;
            }
        }
        Ok(())
    }

    fn read_single_channel_element(&mut self, r: &mut BitReader) -> Result<()> {
        if r.read(1)? != 0 {
            r.read(4)?; // bs_reserved
        }
        self.read_grid(r, 0)?;
        self.read_dtdf(r, 0)?;
        self.read_invf(r, 0)?;
        self.read_envelope(r, 0)?;
        self.read_noise(r, 0)?;
        self.read_harmonics(r, 0)
    }

    fn read_channel_pair_element(&mut self, r: &mut BitReader) -> Result<()> {
        if r.read(1)? != 0 {
            r.read(8)?; // bs_reserved
        }
        self.coupling = r.read(1)? != 0;
        if self.coupling {
            self.read_grid(r, 0)?;
            self.copy_grid();
            self.read_dtdf(r, 0)?;
            self.read_dtdf(r, 1)?;
            self.read_invf(r, 0)?;
            self.data[1].invf_mode[1] = self.data[1].invf_mode[0];
            self.data[1].invf_mode[0] = self.data[0].invf_mode[0];
            self.read_envelope(r, 0)?;
            self.read_noise(r, 0)?;
            self.read_envelope(r, 1)?;
            self.read_noise(r, 1)?;
        } else {
            self.read_grid(r, 0)?;
            self.read_grid(r, 1)?;
            self.read_dtdf(r, 0)?;
            self.read_dtdf(r, 1)?;
            self.read_invf(r, 0)?;
            self.read_invf(r, 1)?;
            self.read_envelope(r, 0)?;
            self.read_envelope(r, 1)?;
            self.read_noise(r, 0)?;
            self.read_noise(r, 1)?;
        }
        self.read_harmonics(r, 0)?;
        self.read_harmonics(r, 1)
    }

    /// sbr_data() and the extended data after it. `ps_allowed`: the stream may carry
    /// parametric stereo.
    fn read_data(&mut self, r: &mut BitReader, id_aac: i8, ps_allowed: bool) -> Result<()> {
        self.id_aac = id_aac;
        self.ready_for_dequant = true;
        match id_aac {
            ID_SCE => self.read_single_channel_element(r)?,
            ID_CPE => self.read_channel_pair_element(r)?,
            _ => return Err(bad("SBR data for an element that cannot carry it")),
        }
        if r.read(1)? != 0 {
            // bs_extended_data
            let mut left = r.read(4)? as i64;
            if left == 15 {
                left += r.read(8)? as i64;
            }
            left <<= 3;
            while left > 7 {
                left -= 2;
                let id = r.read(2)?;
                if id == EXTENSION_ID_PS && ps_allowed {
                    left -= self.ps.read(r, left) as i64;
                    self.ps_seen = true;
                } else {
                    r.skip(left as usize);
                    left = 0;
                }
            }
            if left > 0 {
                r.skip(left as usize);
            }
        }
        Ok(())
    }

    /// sbr_extension_data(): one extension payload of the element `id_aac`.
    pub(crate) fn extension(&mut self, payload: &SbrPayload, id_aac: i8, ps_allowed: bool) {
        let data = &payload.data[..payload.data.len().min(payload.bits.div_ceil(8))];
        let mut r = BitReader::new(data);
        self.reset = false;
        // Save some state of the previous frame.
        self.kx[0] = self.kx[1];
        self.m[0] = self.m[1];
        self.kx_and_m_pushed = true;
        let mut ok = (|| -> Result<()> {
            if payload.crc {
                r.read(10)?; // bs_sbr_crc_bits (not verified)
            }
            if r.read(1)? != 0 {
                self.read_header(&mut r)?;
            }
            Ok(())
        })()
        .is_ok();
        if ok && self.reset {
            self.do_reset();
        }
        if ok && self.start {
            ok = self.read_data(&mut r, id_aac, ps_allowed).is_ok();
        }
        if !ok || r.position() > payload.bits {
            self.turnoff();
        }
    }

    /// Inverse quantisation of the envelope and noise floor scalefactors (4.6.18.3.5).
    fn dequant(&mut self, id_aac: i8) {
        let exp2 = |e: i32| -> f32 { 2f32.powi(e) };
        // 2^(q/2) for a 1.5 dB step
        let half_step = |q: i32| -> f32 { exp2(q >> 1) * if q & 1 != 0 { std::f32::consts::SQRT_2 } else { 1.0 } };
        let n = self.tabs.n;
        let n_q = self.tabs.n_q;
        if id_aac == ID_CPE && self.coupling {
            let (a, b) = self.data.split_at_mut(1);
            let (l, r) = (&mut a[0], &mut b[0]);
            let pan_offset = if l.amp_res { 12 } else { 24 };
            for e in 1..=l.num_env {
                for k in 0..n[l.freq_res[e] as usize] {
                    let (q0, q1) = (l.env_facs_q[e][k] as i32, pan_offset - r.env_facs_q[e][k] as i32);
                    let (mut temp1, temp2) =
                        if l.amp_res { (exp2(q0 + 7), exp2(q1)) } else { (half_step(q0) * 128.0, half_step(q1)) };
                    if temp1 > 1e20 {
                        temp1 = 1.0;
                    }
                    let fac = temp1 / (1.0 + temp2);
                    l.env_facs[e - 1][k] = fac;
                    r.env_facs[e - 1][k] = fac * temp2;
                }
            }
            for e in 1..=l.num_noise {
                for k in 0..n_q {
                    let temp1 = exp2(NOISE_FLOOR_OFFSET - l.noise_facs_q[e][k] as i32 + 1);
                    let temp2 = exp2(12 - r.noise_facs_q[e][k] as i32);
                    let fac = temp1 / (1.0 + temp2);
                    l.noise_facs[e - 1][k] = fac;
                    r.noise_facs[e - 1][k] = fac * temp2;
                }
            }
        } else {
            for d in self.data.iter_mut().take((id_aac == ID_CPE) as usize + 1) {
                for e in 1..=d.num_env {
                    for k in 0..n[d.freq_res[e] as usize] {
                        let q = d.env_facs_q[e][k] as i32;
                        let mut v = if d.amp_res { exp2(q + 6) } else { half_step(q) * 64.0 };
                        if v > 1e20 {
                            v = 1.0;
                        }
                        d.env_facs[e - 1][k] = v;
                    }
                }
                for e in 1..=d.num_noise {
                    for k in 0..n_q {
                        d.noise_facs[e - 1][k] = exp2(NOISE_FLOOR_OFFSET - d.noise_facs_q[e][k] as i32);
                    }
                }
            }
        }
    }

    /// Chirp factors of the inverse filter (4.6.18.6.2).
    fn chirp(&mut self, ch: usize) {
        const BW_TAB: [f32; 4] = [0.0, 0.75, 0.9, 0.98];
        let n_q = self.tabs.n_q;
        let d = &mut self.data[ch];
        for i in 0..n_q {
            let mut new_bw =
                if d.invf_mode[0][i] + d.invf_mode[1][i] == 1 { 0.6 } else { BW_TAB[d.invf_mode[0][i] as usize] };
            if new_bw < d.bw_array[i] {
                new_bw = 0.75 * new_bw + 0.25 * d.bw_array[i];
            } else {
                new_bw = 0.90625 * new_bw + 0.09375 * d.bw_array[i];
            }
            d.bw_array[i] = if new_bw < 0.015625 { 0.0 } else { new_bw };
        }
    }

    /// Finish the frame of element `id_aac` (after its extension payload, if it had
    /// one) and return what the signal processing needs. `ps_mode`: the element is the
    /// mono channel of a stream that is played as parametric stereo.
    pub(crate) fn frame(&mut self, id_aac: i8, ps_mode: bool) -> SbrFrame {
        if id_aac != self.id_aac {
            self.turnoff();
        }
        if self.start && !self.ready_for_dequant {
            // no data for this frame
            self.turnoff();
        }
        if !self.kx_and_m_pushed {
            self.kx[0] = self.kx[1];
            self.m[0] = self.m[1];
        } else {
            self.kx_and_m_pushed = false;
        }
        if self.start {
            self.dequant(id_aac);
            self.ready_for_dequant = false;
        }
        let nch = (id_aac == ID_CPE) as usize + 1;
        let tabs = self.tabs.clone();
        let m = self.m[1];
        let kx = self.kx[1];
        let start = self.start;
        let ch: [ChanFrame; 2] = std::array::from_fn(|c| {
            if c < nch && start {
                self.chirp(c);
            }
            let d = &mut self.data[c];
            let mut f = ChanFrame {
                num_env: d.num_env,
                t_env: d.t_env,
                t_env_num_env_old: d.t_env_num_env_old,
                freq_res: std::array::from_fn(|e| d.freq_res[e + 1]),
                num_noise: d.num_noise,
                t_q: d.t_q,
                e_a: d.e_a,
                env_facs: d.env_facs,
                noise_facs: d.noise_facs,
                bw_array: d.bw_array,
                add_harmonic_flag: d.add_harmonic_flag,
                add_harmonic: d.add_harmonic,
                s_index_prev: d.s_index_prev,
                indexnoise: d.f_indexnoise as usize,
                indexsine: d.f_indexsine as usize,
            };
            if c < nch && start && d.num_env > 0 {
                // the sinusoids of the last envelope carry over to the next frame
                let mut last = [false; MAX_M];
                if d.add_harmonic_flag {
                    let e = d.num_env as i32 - 1;
                    for i in 0..tabs.n[1] {
                        let mid = (tabs.f_high[i] as usize + tabs.f_high[i + 1] as usize) >> 1;
                        let j = mid - kx;
                        last[j] = d.add_harmonic[i] && (e >= d.e_a[1] as i32 || d.s_index_prev[j]);
                    }
                }
                d.s_index_prev = last;
                let slots = 2 * (d.t_env[d.num_env] as usize - d.t_env[0] as usize);
                d.f_indexnoise = ((d.f_indexnoise as usize + slots * m) & 0x1ff) as u16;
                d.f_indexsine = ((d.f_indexsine as usize + slots) & 3) as u8;
            } else {
                f.num_env = if start { f.num_env } else { 0 };
            }
            f
        });
        let ps = if ps_mode && id_aac == ID_SCE && self.ps.start { Some(Box::new(self.ps.frame())) } else { None };
        SbrFrame {
            start: self.start,
            reset: self.reset,
            kx: self.kx,
            m: self.m,
            tabs,
            limiter_gains: self.limiter_gains,
            interpol_freq: self.interpol_freq,
            smoothing_mode: self.smoothing_mode,
            ch,
            ps,
            ps_data: self.ps_seen,
        }
    }
}

/// The frequency tables of a header, for building test streams.
#[cfg(test)]
pub(crate) fn test_tables(rate: u32, header: [i8; 6], limiter_bands: u8) -> Option<FreqTables> {
    let sp = Spectrum {
        start_freq: header[0],
        stop_freq: header[1],
        xover_band: header[2],
        freq_scale: header[3],
        alter_scale: header[4],
        noise_bands: header[5],
    };
    let mut t = FreqTables::default();
    make_f_master(&mut t, rate, &sp).ok()?;
    make_f_derived(&mut t, rate, &sp, limiter_bands).ok()?;
    Some(t)
}

/// The frame of an element that is only upsampled.
pub(crate) fn off_frame() -> &'static SbrFrame {
    static F: OnceLock<SbrFrame> = OnceLock::new();
    F.get_or_init(|| SbrBits::new(0).frame(ID_SCE, false))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tables(rate: u32, sp: Spectrum, limiter_bands: u8) -> FreqTables {
        let mut t = FreqTables::default();
        make_f_master(&mut t, rate, &sp).unwrap();
        make_f_derived(&mut t, rate, &sp, limiter_bands).unwrap();
        t
    }

    #[test]
    fn frequency_tables_are_consistent_for_every_header() {
        let mut built = 0;
        for rate in [16000u32, 22050, 24000, 32000, 44100, 48000, 64000, 88200, 96000] {
            for start in 0..16 {
                for stop in 0..16 {
                    for scale in 0..4 {
                        for alter in 0..2 {
                            for xover in [0, 1, 3] {
                                for noise_bands in 0..4 {
                                    let sp = Spectrum {
                                        start_freq: start,
                                        stop_freq: stop,
                                        xover_band: xover,
                                        freq_scale: scale,
                                        alter_scale: alter,
                                        noise_bands,
                                    };
                                    let mut t = FreqTables::default();
                                    if make_f_master(&mut t, rate, &sp).is_err() {
                                        continue;
                                    }
                                    // the master table rises strictly from k0 to k2
                                    assert_eq!(t.f_master[0] as usize, t.k0);
                                    assert_eq!(t.f_master[t.n_master] as usize, t.k2);
                                    assert!(t.f_master[..=t.n_master].windows(2).all(|w| w[0] < w[1]));
                                    for lim in 0..4 {
                                        let mut t = t.clone();
                                        if make_f_derived(&mut t, rate, &sp, lim).is_err() {
                                            continue;
                                        }
                                        built += 1;
                                        assert!(t.kx + t.m <= 64 && t.kx <= 32 && t.m <= MAX_M);
                                        assert_eq!(t.f_low[t.n[0]], t.f_high[t.n[1]]);
                                        assert_eq!(t.f_noise[t.n_q], t.f_high[t.n[1]]);
                                        assert!(t.f_noise[..=t.n_q].windows(2).all(|w| w[0] <= w[1]));
                                        assert_eq!(t.f_lim[0] as usize, t.kx);
                                        // (a dropped last patch can leave the top bands outside the limiter table)
                                        assert!(t.f_lim[t.n_lim] as usize <= t.kx + t.m);
                                        assert!(t.f_lim[..=t.n_lim].windows(2).all(|w| w[0] < w[1]));
                                        // the patches tile the high band from bands below k0
                                        let mut k = t.kx;
                                        for p in 0..t.num_patches {
                                            assert!(t.patch_start[p] as usize + t.patch_num[p] as usize <= t.k0);
                                            k += t.patch_num[p] as usize;
                                        }
                                        assert!(k <= t.kx + t.m);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        assert!(built > 10_000, "{built}");
    }

    #[test]
    fn default_header_at_44100() {
        // bs_start_freq 5, bs_stop_freq 9, default scale: a common HE-AAC setup
        let sp = Spectrum { start_freq: 5, stop_freq: 9, xover_band: 0, freq_scale: 2, alter_scale: 1, noise_bands: 2 };
        let t = tables(44100, sp, 2);
        assert_eq!(t.k0, 14);
        assert_eq!(t.kx, 14);
        assert!(t.n_q >= 1 && t.num_patches >= 1);
        assert_eq!(t.f_high[t.n[1]] as usize, t.k2);
    }

    #[test]
    fn huffman_books_decode_every_symbol() {
        use fffmpeg_core::bits::BitWriter;
        let all: [(&[(u32, u8)], &DeltaVlc); 10] = {
            let b = books();
            [
                (&T_HUFFMAN_ENV_1_5DB, &b.t_env_15),
                (&F_HUFFMAN_ENV_1_5DB, &b.f_env_15),
                (&T_HUFFMAN_ENV_BAL_1_5DB, &b.t_bal_15),
                (&F_HUFFMAN_ENV_BAL_1_5DB, &b.f_bal_15),
                (&T_HUFFMAN_ENV_3_0DB, &b.t_env_30),
                (&F_HUFFMAN_ENV_3_0DB, &b.f_env_30),
                (&T_HUFFMAN_ENV_BAL_3_0DB, &b.t_bal_30),
                (&F_HUFFMAN_ENV_BAL_3_0DB, &b.f_bal_30),
                (&T_HUFFMAN_NOISE_3_0DB, &b.t_noise_30),
                (&T_HUFFMAN_NOISE_BAL_3_0DB, &b.t_noise_bal_30),
            ]
        };
        for (book, vlc) in all {
            let mut w = BitWriter::new();
            for &(code, len) in book {
                w.put(len as u32, code);
            }
            let data = w.finish();
            let mut r = BitReader::new(&data);
            for sym in 0..book.len() as i32 {
                assert_eq!(vlc.symbol(&mut r), sym);
            }
        }
    }
}
