//! Parametric stereo (ISO/IEC 14496-3 subpart 8, 8.6.4): the tool that turns the mono
//! signal of an HE-AAC v2 stream into stereo.
//!
//! [`PsBits`] reads `ps_data()` (IID, ICC and the IPD / OPD extension, 10 / 20 / 34
//! bands) and keeps the parameters between frames; [`PsSynth`] works in the QMF domain
//! of the SBR tool: hybrid analysis of the lowest bands, the decorrelator (all-pass
//! chain with transient reduction), the interpolated mixing matrices and the hybrid
//! synthesis.
//!
//! Like FFmpeg's decoder this is an unrestricted (not baseline) implementation: the
//! 34 band configuration, mixing procedure Rb and IPD / OPD are all applied.

use crate::bits::BitReader;
use crate::sbr::DeltaVlc;
use crate::sbr_tables::*;
use std::f64::consts::PI;
use std::sync::OnceLock;

const MAX_NUM_ENV: usize = 5;
const MAX_PAR: usize = 34;
/// QMF time slots per frame.
const SLOTS: usize = 32;
const MAX_DELAY: usize = 14;
const MAX_AP_DELAY: usize = 5;
const AP_LINKS: usize = 3;
/// Hybrid analysis look-ahead (and history) in time slots.
const HYBRID_DELAY: usize = 6;

/// Sub-subbands plus QMF bands, by configuration (20 / 34 parameter bands).
const NR_BANDS: [usize; 2] = [71, 91];
const NR_PAR_BANDS: [usize; 2] = [20, 34];
const NR_ALLPASS_BANDS: [usize; 2] = [30, 50];
const DECAY_CUTOFF: [i32; 2] = [10, 32];
/// QMF bands that are split by the hybrid filterbank.
const HYBRID_QMF_BANDS: [usize; 2] = [3, 5];
/// Sub-subbands the lowest QMF bands are split into.
const NR_HYBRID: [usize; 2] = [10, 32];
const MAX_HYBRID: usize = 32;
const DECAY_SLOPE: f32 = 0.05;

const NR_IIDICC_PAR: [u8; 6] = [10, 20, 34, 10, 20, 34];
const NR_IPDOPD_PAR: [u8; 6] = [5, 11, 17, 5, 11, 17];
const NUM_ENV_TAB: [[u8; 4]; 2] = [[0, 1, 2, 4], [1, 2, 3, 4]];

/// Parameter band of every hybrid band, 20 band configuration.
#[rustfmt::skip]
const K_TO_I_20: [u8; 71] = [
    1, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 14, 15, 15, 15, 16, 16, 16, 16,
    17, 17, 17, 17, 17, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18, 18,
    19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19, 19,
    19, 19, 19, 19, 19, 19,
];

/// Parameter band of every hybrid band, 34 band configuration.
#[rustfmt::skip]
const K_TO_I_34: [u8; 91] = [
    0, 1, 2, 3, 4, 5, 6, 6, 7, 2, 1, 0, 10, 10, 4, 5, 6, 7, 8, 9, 10, 11, 12, 9, 14, 11, 12, 13,
    14, 15, 16, 13, 16, 17, 18, 19, 20, 21, 22, 22, 23, 23, 24, 24, 25, 25, 26, 26, 27, 27, 27,
    28, 28, 28, 29, 29, 29, 30, 30, 30, 31, 31, 31, 31, 32, 32, 32, 32,
    33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33, 33,
];

struct Books {
    /// Indexed by `2 * dt + fine`.
    iid: [DeltaVlc; 4],
    /// Indexed by `dt`.
    icc: [DeltaVlc; 2],
    ipd: [DeltaVlc; 2],
    opd: [DeltaVlc; 2],
}

fn books() -> &'static Books {
    static B: OnceLock<Books> = OnceLock::new();
    B.get_or_init(|| Books {
        iid: [
            DeltaVlc::new(&PS_HUFF_IID_DF),
            DeltaVlc::new(&PS_HUFF_IID_DF_FINE),
            DeltaVlc::new(&PS_HUFF_IID_DT),
            DeltaVlc::new(&PS_HUFF_IID_DT_FINE),
        ],
        icc: [DeltaVlc::new(&PS_HUFF_ICC_DF), DeltaVlc::new(&PS_HUFF_ICC_DT)],
        ipd: [DeltaVlc::new(&PS_HUFF_IPD_DF), DeltaVlc::new(&PS_HUFF_IPD_DT)],
        opd: [DeltaVlc::new(&PS_HUFF_OPD_DF), DeltaVlc::new(&PS_HUFF_OPD_DT)],
    })
}

/// Bitstream state of the tool: the parameters as last transmitted.
#[derive(Clone)]
pub(crate) struct PsBits {
    /// A header was read and nothing went wrong since.
    pub start: bool,
    enable_iid: bool,
    iid_quant: bool,
    nr_iid_par: usize,
    nr_ipdopd_par: usize,
    enable_icc: bool,
    icc_mode: u8,
    nr_icc_par: usize,
    enable_ext: bool,
    frame_class: bool,
    num_env_old: usize,
    num_env: usize,
    enable_ipdopd: bool,
    border_position: [i8; MAX_NUM_ENV + 1],
    iid_par: [[i8; MAX_PAR]; MAX_NUM_ENV],
    icc_par: [[i8; MAX_PAR]; MAX_NUM_ENV],
    ipd_par: [[i8; MAX_PAR]; MAX_NUM_ENV],
    opd_par: [[i8; MAX_PAR]; MAX_NUM_ENV],
    is34bands: bool,
    is34bands_old: bool,
}

/// The parameters of one frame.
#[derive(Clone)]
pub(crate) struct PsFrame {
    iid_quant: bool,
    nr_iid_par: usize,
    nr_ipdopd_par: usize,
    icc_mode: u8,
    nr_icc_par: usize,
    num_env_old: usize,
    num_env: usize,
    enable_ipdopd: bool,
    border_position: [i8; MAX_NUM_ENV + 1],
    iid_par: [[i8; MAX_PAR]; MAX_NUM_ENV],
    icc_par: [[i8; MAX_PAR]; MAX_NUM_ENV],
    ipd_par: [[i8; MAX_PAR]; MAX_NUM_ENV],
    opd_par: [[i8; MAX_PAR]; MAX_NUM_ENV],
    is34bands: bool,
    is34bands_old: bool,
}

struct ParseError;

impl PsBits {
    pub(crate) fn new() -> PsBits {
        PsBits {
            start: false,
            enable_iid: false,
            iid_quant: false,
            nr_iid_par: 0,
            nr_ipdopd_par: 0,
            enable_icc: false,
            icc_mode: 0,
            nr_icc_par: 0,
            enable_ext: false,
            frame_class: false,
            num_env_old: 0,
            num_env: 0,
            enable_ipdopd: false,
            border_position: [0; MAX_NUM_ENV + 1],
            iid_par: [[0; MAX_PAR]; MAX_NUM_ENV],
            icc_par: [[0; MAX_PAR]; MAX_NUM_ENV],
            ipd_par: [[0; MAX_PAR]; MAX_NUM_ENV],
            opd_par: [[0; MAX_PAR]; MAX_NUM_ENV],
            is34bands: false,
            is34bands_old: false,
        }
    }

    pub(crate) fn frame(&self) -> PsFrame {
        PsFrame {
            iid_quant: self.iid_quant,
            nr_iid_par: self.nr_iid_par,
            nr_ipdopd_par: self.nr_ipdopd_par,
            icc_mode: self.icc_mode,
            nr_icc_par: self.nr_icc_par,
            num_env_old: self.num_env_old,
            num_env: self.num_env,
            enable_ipdopd: self.enable_ipdopd,
            border_position: self.border_position,
            iid_par: self.iid_par,
            icc_par: self.icc_par,
            ipd_par: self.ipd_par,
            opd_par: self.opd_par,
            is34bands: self.is34bands,
            is34bands_old: self.is34bands_old,
        }
    }

    /// Envelope a time-direction delta refers to.
    fn previous_env(&self, e: usize) -> usize {
        if e > 0 {
            e - 1
        } else {
            self.num_env_old.saturating_sub(1)
        }
    }

    fn read_iid(&mut self, r: &mut BitReader, e: usize, dt: bool) -> Result<(), ParseError> {
        let vlc = &books().iid[2 * dt as usize + self.iid_quant as usize];
        let limit = 7 + 8 * self.iid_quant as i32;
        let e_prev = self.previous_env(e);
        let mut val = 0i32;
        for b in 0..self.nr_iid_par {
            if dt {
                val = self.iid_par[e_prev][b] as i32 + vlc.delta(r);
            } else {
                val += vlc.delta(r);
            }
            if val.abs() > limit {
                return Err(ParseError);
            }
            self.iid_par[e][b] = val as i8;
        }
        Ok(())
    }

    fn read_icc(&mut self, r: &mut BitReader, e: usize, dt: bool) -> Result<(), ParseError> {
        let vlc = &books().icc[dt as usize];
        let e_prev = self.previous_env(e);
        let mut val = 0i32;
        for b in 0..self.nr_icc_par {
            if dt {
                val = self.icc_par[e_prev][b] as i32 + vlc.delta(r);
            } else {
                val += vlc.delta(r);
            }
            if !(0..=7).contains(&val) {
                return Err(ParseError);
            }
            self.icc_par[e][b] = val as i8;
        }
        Ok(())
    }

    fn read_ipdopd(&mut self, r: &mut BitReader, e: usize, dt: bool, opd: bool) {
        let b = books();
        let vlc = if opd { &b.opd[dt as usize] } else { &b.ipd[dt as usize] };
        let e_prev = self.previous_env(e);
        let num = self.nr_ipdopd_par;
        let par = if opd { &mut self.opd_par } else { &mut self.ipd_par };
        let mut val = 0i32;
        for b in 0..num {
            if dt {
                val = par[e_prev][b] as i32 + vlc.symbol(r);
            } else {
                val += vlc.symbol(r);
            }
            val &= 7;
            par[e][b] = val as i8;
        }
    }

    fn read_inner(&mut self, r: &mut BitReader) -> Result<bool, ParseError> {
        let bit = |r: &mut BitReader, n: u32| r.read(n).map_err(|_| ParseError);
        let header = bit(r, 1)? != 0;
        if header {
            self.enable_iid = bit(r, 1)? != 0;
            if self.enable_iid {
                let iid_mode = bit(r, 3)? as usize;
                if iid_mode > 5 {
                    return Err(ParseError);
                }
                self.nr_iid_par = NR_IIDICC_PAR[iid_mode] as usize;
                self.iid_quant = iid_mode > 2;
                self.nr_ipdopd_par = NR_IPDOPD_PAR[iid_mode] as usize;
            }
            self.enable_icc = bit(r, 1)? != 0;
            if self.enable_icc {
                self.icc_mode = bit(r, 3)? as u8;
                if self.icc_mode > 5 {
                    return Err(ParseError);
                }
                self.nr_icc_par = NR_IIDICC_PAR[self.icc_mode as usize] as usize;
            }
            self.enable_ext = bit(r, 1)? != 0;
        }
        self.frame_class = bit(r, 1)? != 0;
        self.num_env_old = self.num_env;
        self.num_env = NUM_ENV_TAB[self.frame_class as usize][bit(r, 2)? as usize] as usize;
        self.border_position[0] = -1;
        if self.frame_class {
            for e in 1..=self.num_env {
                self.border_position[e] = bit(r, 5)? as i8;
                if self.border_position[e] < self.border_position[e - 1] {
                    return Err(ParseError);
                }
            }
        } else {
            for e in 1..=self.num_env {
                self.border_position[e] = ((e * SLOTS) >> self.num_env.trailing_zeros()) as i8 - 1;
            }
        }
        if self.enable_iid {
            for e in 0..self.num_env {
                let dt = bit(r, 1)? != 0;
                self.read_iid(r, e, dt)?;
            }
        } else {
            self.iid_par = [[0; MAX_PAR]; MAX_NUM_ENV];
        }
        if self.enable_icc {
            for e in 0..self.num_env {
                let dt = bit(r, 1)? != 0;
                self.read_icc(r, e, dt)?;
            }
        } else {
            self.icc_par = [[0; MAX_PAR]; MAX_NUM_ENV];
        }
        if self.enable_ext {
            let mut cnt = bit(r, 4)? as i64;
            if cnt == 15 {
                cnt += bit(r, 8)? as i64;
            }
            cnt *= 8;
            while cnt > 7 {
                let id = bit(r, 2)?;
                let begin = r.position();
                if id == 0 {
                    self.enable_ipdopd = bit(r, 1)? != 0;
                    if self.enable_ipdopd {
                        for e in 0..self.num_env {
                            let dt = bit(r, 1)? != 0;
                            self.read_ipdopd(r, e, dt, false);
                            let dt = bit(r, 1)? != 0;
                            self.read_ipdopd(r, e, dt, true);
                        }
                    }
                    bit(r, 1)?; // reserved_ps
                }
                cnt -= 2 + (r.position() - begin) as i64;
            }
            if cnt < 0 {
                return Err(ParseError);
            }
            if r.bits_left() < cnt as usize {
                return Err(ParseError);
            }
            r.skip(cnt as usize);
        }
        // Fix up the envelopes: the last one always ends at the end of the frame.
        if self.num_env == 0 || (self.border_position[self.num_env] as usize) < SLOTS - 1 {
            let source = if self.num_env > 0 { self.num_env as i32 - 1 } else { self.num_env_old as i32 - 1 };
            let dst = self.num_env;
            if source >= 0 && source as usize != dst {
                let source = source as usize;
                if self.enable_iid {
                    self.iid_par[dst] = self.iid_par[source];
                }
                if self.enable_icc {
                    self.icc_par[dst] = self.icc_par[source];
                }
                if self.enable_ipdopd {
                    self.ipd_par[dst] = self.ipd_par[source];
                    self.opd_par[dst] = self.opd_par[source];
                }
            }
            if self.enable_iid
                && self.iid_par[dst][..self.nr_iid_par].iter().any(|&v| v.abs() as i32 > 7 + 8 * self.iid_quant as i32)
            {
                return Err(ParseError);
            }
            if self.enable_icc && self.icc_par[dst][..self.nr_iid_par].iter().any(|&v| !(0..=7).contains(&v)) {
                return Err(ParseError);
            }
            self.num_env += 1;
            self.border_position[self.num_env] = SLOTS as i8 - 1;
        }
        self.is34bands_old = self.is34bands;
        if self.enable_iid || self.enable_icc {
            self.is34bands = (self.enable_iid && self.nr_iid_par == 34) || (self.enable_icc && self.nr_icc_par == 34);
        }
        if !self.enable_ipdopd {
            self.ipd_par = [[0; MAX_PAR]; MAX_NUM_ENV];
            self.opd_par = [[0; MAX_PAR]; MAX_NUM_ENV];
        }
        Ok(header)
    }

    /// Read `ps_data()`, which may use up to `bits_left` bits. Returns the number of
    /// bits consumed.
    pub(crate) fn read(&mut self, r: &mut BitReader, bits_left: i64) -> usize {
        let begin = r.position();
        let bits_left = bits_left.max(0) as usize;
        match self.read_inner(r) {
            Ok(header) if r.position() - begin <= bits_left => {
                if header {
                    self.start = true;
                }
                r.position() - begin
            }
            _ => {
                self.start = false;
                self.iid_par = [[0; MAX_PAR]; MAX_NUM_ENV];
                self.icc_par = [[0; MAX_PAR]; MAX_NUM_ENV];
                self.ipd_par = [[0; MAX_PAR]; MAX_NUM_ENV];
                self.opd_par = [[0; MAX_PAR]; MAX_NUM_ENV];
                r.seek(begin + bits_left);
                bits_left
            }
        }
    }
}

// ------------------------------------------------------------------ tables

struct Tables {
    /// Mixing matrix entries (h11, h12, h21, h22) by IID and ICC index, procedure Ra.
    ha: [[[f32; 4]; 8]; 46],
    /// Procedure Rb.
    hb: [[[f32; 4]; 8]; 46],
    /// Smoothed unit phasors by the last three phase indices.
    pd_re_smooth: [f32; 512],
    pd_im_smooth: [f32; 512],
    /// Fractional delay phase of the decorrelator per band (by configuration).
    phi_fract: [[[f32; 2]; 50]; 2],
    q_fract_allpass: [[[[f32; 2]; AP_LINKS]; 50]; 2],
    /// Hybrid analysis filters: 13 complex taps per sub-subband.
    f20_0_8: [[[f32; 2]; 13]; 8],
    f34_0_12: [[[f32; 2]; 13]; 12],
    f34_1_8: [[[f32; 2]; 13]; 8],
    f34_2_4: [[[f32; 2]; 13]; 4],
}

/// Prototype of the two band real filter of QMF bands 1 and 2 (20 band configuration).
const G1_Q2: [f32; 7] = [0.0, 0.018_994_875, 0.0, -0.072_931_39, 0.0, 0.305_966_3, 0.5];

fn make_filters<const N: usize>(proto: &[f64; 7]) -> [[[f32; 2]; 13]; N] {
    std::array::from_fn(|q| {
        std::array::from_fn(|n| {
            let theta = 2.0 * PI * (q as f64 + 0.5) * (n as f64 - 6.0) / N as f64;
            let g = proto[if n <= 6 { n } else { 12 - n }];
            [(g * theta.cos()) as f32, (g * -theta.sin()) as f32]
        })
    })
}

fn tables() -> &'static Tables {
    static T: OnceLock<Box<Tables>> = OnceLock::new();
    T.get_or_init(|| {
        const G0_Q8: [f64; 7] = [
            0.00746082949812,
            0.02270420949825,
            0.04546865930473,
            0.07266113929591,
            0.09885108575264,
            0.11793710567217,
            0.125,
        ];
        const G0_Q12: [f64; 7] = [
            0.04081179924692,
            0.03812810994926,
            0.05144908135699,
            0.06399831151592,
            0.07428313801106,
            0.08100347892914,
            0.08333333333333,
        ];
        const G1_Q8: [f64; 7] = [
            0.01565675600122,
            0.03752716391991,
            0.05417891378782,
            0.08417044116767,
            0.10307344158036,
            0.12222452249753,
            0.125,
        ];
        const G2_Q4: [f64; 7] =
            [-0.05908211155639, -0.04871498374946, 0.0, 0.07778723915851, 0.16486303567403, 0.23279856662996, 0.25];
        const IID_DB: [i32; 15] = [-25, -18, -14, -10, -7, -4, -2, 0, 2, 4, 7, 10, 14, 18, 25];
        const IID_DB_FINE: [i32; 31] = [
            -50, -45, -40, -35, -30, -25, -22, -19, -16, -13, -10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10, 13, 16, 19, 22,
            25, 30, 35, 40, 45, 50,
        ];
        const ICC_INVQ: [f32; 8] = [1.0, 0.937, 0.84118, 0.60092, 0.36764, 0.0, -0.589, -1.0];
        const ACOS_ICC_INVQ: [f32; 8] = [
            0.0,
            0.356_855_27,
            0.571_334_66,
            0.926_144_7,
            1.194_326_3,
            std::f32::consts::FRAC_PI_2,
            2.200_617,
            std::f32::consts::PI,
        ];
        const F_CENTER_20: [i32; 10] = [-3, -1, 1, 3, 5, 7, 10, 14, 18, 22];
        const F_CENTER_34: [i32; 32] = [
            2, 6, 10, 14, 18, 22, 26, 30, 34, -10, -6, -2, 51, 57, 15, 21, 27, 33, 39, 45, 54, 66, 78, 42, 102, 66, 78,
            90, 102, 114, 126, 90,
        ];
        const FRACTIONAL_DELAY_LINKS: [f32; AP_LINKS] = [0.43, 0.75, 0.347];
        const FRACTIONAL_DELAY_GAIN: f32 = 0.39;

        let mut t = Box::new(Tables {
            ha: [[[0.0; 4]; 8]; 46],
            hb: [[[0.0; 4]; 8]; 46],
            pd_re_smooth: [0.0; 512],
            pd_im_smooth: [0.0; 512],
            phi_fract: [[[0.0; 2]; 50]; 2],
            q_fract_allpass: [[[[0.0; 2]; AP_LINKS]; 50]; 2],
            f20_0_8: make_filters(&G0_Q8),
            f34_0_12: make_filters(&G0_Q12),
            f34_1_8: make_filters(&G1_Q8),
            f34_2_4: make_filters(&G2_Q4),
        });
        let unit: [(f32, f32); 8] = std::array::from_fn(|i| {
            let a = i as f64 * PI / 4.0;
            let clean = |v: f64| if v.abs() < 1e-9 { 0.0 } else { v as f32 };
            (clean(a.cos()), clean(a.sin()))
        });
        for pd0 in 0..8 {
            for pd1 in 0..8 {
                for pd2 in 0..8 {
                    let re = 0.25 * unit[pd0].0 + 0.5 * unit[pd1].0 + unit[pd2].0;
                    let im = 0.25 * unit[pd0].1 + 0.5 * unit[pd1].1 + unit[pd2].1;
                    let mag = 1.0 / (im as f64).hypot(re as f64) as f32;
                    t.pd_re_smooth[pd0 * 64 + pd1 * 8 + pd2] = re * mag;
                    t.pd_im_smooth[pd0 * 64 + pd1 * 8 + pd2] = im * mag;
                }
            }
        }
        for iid in 0..46 {
            let db = if iid < 15 { IID_DB[iid] } else { IID_DB_FINE[iid - 15] };
            let c = 10f64.powf(db as f64 / 20.0) as f32;
            let c1 = std::f32::consts::SQRT_2 / (1.0 + c * c).sqrt();
            let c2 = c * c1;
            for icc in 0..8 {
                let alpha = 0.5 * ACOS_ICC_INVQ[icc];
                let beta = alpha * (c1 - c2) * std::f32::consts::FRAC_1_SQRT_2;
                t.ha[iid][icc] = [
                    c2 * (beta + alpha).cos(),
                    c1 * (beta - alpha).cos(),
                    c2 * (beta + alpha).sin(),
                    c1 * (beta - alpha).sin(),
                ];
                let rho = ICC_INVQ[icc].max(0.05);
                let mut alpha = 0.5 * (2.0 * c * rho).atan2(c * c - 1.0);
                let mut mu = c + 1.0 / c;
                mu = (1.0 + (4.0 * rho * rho - 4.0) / (mu * mu)).sqrt();
                let gamma = ((1.0 - mu) / (1.0 + mu)).sqrt().atan();
                if alpha < 0.0 {
                    alpha += std::f32::consts::FRAC_PI_2;
                }
                let (alpha_s, alpha_c) = alpha.sin_cos();
                let (gamma_s, gamma_c) = gamma.sin_cos();
                let s2 = std::f32::consts::SQRT_2;
                t.hb[iid][icc] =
                    [s2 * alpha_c * gamma_c, s2 * alpha_s * gamma_c, -s2 * alpha_s * gamma_s, s2 * alpha_c * gamma_s];
            }
        }
        for is34 in 0..2 {
            for k in 0..NR_ALLPASS_BANDS[is34] {
                let f_center: f64 = if is34 == 0 {
                    if k < F_CENTER_20.len() {
                        F_CENTER_20[k] as f64 * 0.125
                    } else {
                        k as f64 - 6.5
                    }
                } else if k < F_CENTER_34.len() {
                    F_CENTER_34[k] as f64 / 24.0
                } else {
                    k as f64 - 26.5
                };
                for m in 0..AP_LINKS {
                    let theta = -PI * FRACTIONAL_DELAY_LINKS[m] as f64 * f_center;
                    t.q_fract_allpass[is34][k][m] = [theta.cos() as f32, theta.sin() as f32];
                }
                let theta = -PI * FRACTIONAL_DELAY_GAIN as f64 * f_center;
                t.phi_fract[is34][k] = [theta.cos() as f32, theta.sin() as f32];
            }
        }
        t
    })
}

// ------------------------------------------------------------------ parameter mapping

fn map_idx_10_to_20(dst: &mut [i8; MAX_PAR], par: &[i8; MAX_PAR], full: bool) {
    let top = if full {
        9
    } else {
        dst[10] = 0;
        4
    };
    for b in (0..=top).rev() {
        dst[2 * b + 1] = par[b];
        dst[2 * b] = par[b];
    }
}

fn map_idx_34_to_20(dst: &mut [i8; MAX_PAR], par: &[i8; MAX_PAR], full: bool) {
    let p = |i: usize| par[i] as i32;
    dst[0] = ((2 * p(0) + p(1)) / 3) as i8;
    dst[1] = ((p(1) + 2 * p(2)) / 3) as i8;
    dst[2] = ((2 * p(3) + p(4)) / 3) as i8;
    dst[3] = ((p(4) + 2 * p(5)) / 3) as i8;
    dst[4] = ((p(6) + p(7)) / 2) as i8;
    dst[5] = ((p(8) + p(9)) / 2) as i8;
    dst[6] = par[10];
    dst[7] = par[11];
    dst[8] = ((p(12) + p(13)) / 2) as i8;
    dst[9] = ((p(14) + p(15)) / 2) as i8;
    dst[10] = par[16];
    if full {
        dst[11] = par[17];
        dst[12] = par[18];
        dst[13] = par[19];
        dst[14] = ((p(20) + p(21)) / 2) as i8;
        dst[15] = ((p(22) + p(23)) / 2) as i8;
        dst[16] = ((p(24) + p(25)) / 2) as i8;
        dst[17] = ((p(26) + p(27)) / 2) as i8;
        dst[18] = ((p(28) + p(29) + p(30) + p(31)) / 4) as i8;
        dst[19] = ((p(32) + p(33)) / 2) as i8;
    }
}

fn map_idx_20_to_34(dst: &mut [i8; MAX_PAR], par: &[i8; MAX_PAR], full: bool) {
    let avg = |a: usize, b: usize| ((par[a] as i32 + par[b] as i32) / 2) as i8;
    if full {
        dst[33] = par[19];
        dst[32] = par[19];
        dst[31] = par[18];
        dst[30] = par[18];
        dst[29] = par[18];
        dst[28] = par[18];
        dst[27] = par[17];
        dst[26] = par[17];
        dst[25] = par[16];
        dst[24] = par[16];
        dst[23] = par[15];
        dst[22] = par[15];
        dst[21] = par[14];
        dst[20] = par[14];
        dst[19] = par[13];
        dst[18] = par[12];
        dst[17] = par[11];
    }
    dst[16] = par[10];
    dst[15] = par[9];
    dst[14] = par[9];
    dst[13] = par[8];
    dst[12] = par[8];
    dst[11] = par[7];
    dst[10] = par[6];
    dst[9] = par[5];
    dst[8] = par[5];
    dst[7] = par[4];
    dst[6] = par[4];
    dst[5] = par[3];
    dst[4] = avg(2, 3);
    dst[3] = par[2];
    dst[2] = par[1];
    dst[1] = avg(0, 1);
    dst[0] = par[0];
}

fn map_idx_10_to_34(dst: &mut [i8; MAX_PAR], par: &[i8; MAX_PAR], full: bool) {
    let mut twenty = [0i8; MAX_PAR];
    map_idx_10_to_20(&mut twenty, par, full);
    map_idx_20_to_34(dst, &twenty, full);
}

/// Bring the parameters of every envelope to the resolution of the configuration.
fn remap(
    par: &[[i8; MAX_PAR]; MAX_NUM_ENV],
    num_par: usize,
    num_env: usize,
    is34: bool,
    full: bool,
) -> [[i8; MAX_PAR]; MAX_NUM_ENV] {
    let mut out = *par;
    for e in 0..num_env.min(MAX_NUM_ENV) {
        match (is34, num_par) {
            (true, 20 | 11) => map_idx_20_to_34(&mut out[e], &par[e], full),
            (true, 10 | 5) => map_idx_10_to_34(&mut out[e], &par[e], full),
            (false, 34 | 17) => map_idx_34_to_20(&mut out[e], &par[e], full),
            (false, 10 | 5) => map_idx_10_to_20(&mut out[e], &par[e], full),
            _ => {}
        }
    }
    out
}

fn map_val_34_to_20(par: &mut [f32; MAX_PAR]) {
    par[0] = (2.0 * par[0] + par[1]) * 0.333_333_33;
    par[1] = (par[1] + 2.0 * par[2]) * 0.333_333_33;
    par[2] = (2.0 * par[3] + par[4]) * 0.333_333_33;
    par[3] = (par[4] + 2.0 * par[5]) * 0.333_333_33;
    par[4] = (par[6] + par[7]) * 0.5;
    par[5] = (par[8] + par[9]) * 0.5;
    par[6] = par[10];
    par[7] = par[11];
    par[8] = (par[12] + par[13]) * 0.5;
    par[9] = (par[14] + par[15]) * 0.5;
    par[10] = par[16];
    par[11] = par[17];
    par[12] = par[18];
    par[13] = par[19];
    par[14] = (par[20] + par[21]) * 0.5;
    par[15] = (par[22] + par[23]) * 0.5;
    par[16] = (par[24] + par[25]) * 0.5;
    par[17] = (par[26] + par[27]) * 0.5;
    par[18] = (par[28] + par[29] + par[30] + par[31]) * 0.25;
    par[19] = (par[32] + par[33]) * 0.5;
}

fn map_val_20_to_34(par: &mut [f32; MAX_PAR]) {
    par[33] = par[19];
    par[32] = par[19];
    par[31] = par[18];
    par[30] = par[18];
    par[29] = par[18];
    par[28] = par[18];
    par[27] = par[17];
    par[26] = par[17];
    par[25] = par[16];
    par[24] = par[16];
    par[23] = par[15];
    par[22] = par[15];
    par[21] = par[14];
    par[20] = par[14];
    par[19] = par[13];
    par[18] = par[12];
    par[17] = par[11];
    par[16] = par[10];
    par[15] = par[9];
    par[14] = par[9];
    par[13] = par[8];
    par[12] = par[8];
    par[11] = par[7];
    par[10] = par[6];
    par[9] = par[5];
    par[8] = par[5];
    par[7] = par[4];
    par[6] = par[4];
    par[5] = par[3];
    par[4] = (par[2] + par[3]) * 0.5;
    par[3] = par[2];
    par[2] = par[1];
    par[1] = (par[0] + par[1]) * 0.5;
}

// ------------------------------------------------------------------ signal processing

/// One complex time series per sub-subband (the hybrid analysis output).
type Bands = Vec<[[f32; 2]; SLOTS]>;

/// Row width of the hybrid domain buffers: `NR_BANDS` rounded up.
const KW: usize = 96;
/// Row width of the all-pass state: `NR_ALLPASS_BANDS` rounded up.
const APW: usize = 56;
/// Bands from this one on are delayed by one slot instead of 14.
const SHORT_DELAY_BAND: [usize; 2] = [42, 62];

/// Signal state of the tool.
///
/// The hybrid domain has 71 or 91 bands: the sub-subbands of the lowest QMF bands,
/// then the other QMF bands. All buffers are `[time slot][band]` with the real and the
/// imaginary parts apart, so that a slot is processed for all bands at once. State is
/// kept by band index whatever the configuration, also across a change of
/// configuration that does not reset it.
pub(crate) struct PsSynth {
    /// Hybrid analysis input of the lowest QMF bands: 6 slots of history, then the frame.
    in_buf: [[[f32; 2]; SLOTS + 2 * HYBRID_DELAY]; 5],
    /// Hybrid analysis output.
    s: Bands,
    /// The mono signal: 14 slots of history, then the frame.
    dl_re: Vec<[f32; KW]>,
    dl_im: Vec<[f32; KW]>,
    /// All-pass delay lines by link: 5 slots of history, then the frame.
    ap_re: [Vec<[f32; APW]>; AP_LINKS],
    ap_im: [Vec<[f32; APW]>; AP_LINKS],
    /// Left output of the frame.
    l_re: Vec<[f32; KW]>,
    l_im: Vec<[f32; KW]>,
    /// Decorrelated signal, then right output of the frame.
    d_re: Vec<[f32; KW]>,
    d_im: Vec<[f32; KW]>,
    peak_decay_nrg: [f32; MAX_PAR],
    power_smooth: [f32; MAX_PAR],
    peak_decay_diff_smooth: [f32; MAX_PAR],
    /// Mixing matrices: `[real, imaginary][envelope border][parameter band]`.
    h11: [[[f32; MAX_PAR]; MAX_NUM_ENV + 1]; 2],
    h12: [[[f32; MAX_PAR]; MAX_NUM_ENV + 1]; 2],
    h21: [[[f32; MAX_PAR]; MAX_NUM_ENV + 1]; 2],
    h22: [[[f32; MAX_PAR]; MAX_NUM_ENV + 1]; 2],
    opd_hist: [u8; MAX_PAR],
    ipd_hist: [u8; MAX_PAR],
}

/// QMF domain signal of one channel: 32 time slots of 64 bands, real and imaginary.
pub(crate) struct QmfFrame {
    pub re: [[f32; 64]; SLOTS],
    pub im: [[f32; 64]; SLOTS],
}

impl QmfFrame {
    pub(crate) fn new() -> Box<QmfFrame> {
        Box::new(QmfFrame { re: [[0.0; 64]; SLOTS], im: [[0.0; 64]; SLOTS] })
    }
}

impl PsSynth {
    pub(crate) fn new() -> PsSynth {
        PsSynth {
            in_buf: [[[0.0; 2]; SLOTS + 2 * HYBRID_DELAY]; 5],
            s: vec![[[0.0; 2]; SLOTS]; MAX_HYBRID],
            dl_re: vec![[0.0; KW]; SLOTS + MAX_DELAY],
            dl_im: vec![[0.0; KW]; SLOTS + MAX_DELAY],
            ap_re: std::array::from_fn(|_| vec![[0.0; APW]; SLOTS + MAX_AP_DELAY]),
            ap_im: std::array::from_fn(|_| vec![[0.0; APW]; SLOTS + MAX_AP_DELAY]),
            l_re: vec![[0.0; KW]; SLOTS],
            l_im: vec![[0.0; KW]; SLOTS],
            d_re: vec![[0.0; KW]; SLOTS],
            d_im: vec![[0.0; KW]; SLOTS],
            peak_decay_nrg: [0.0; MAX_PAR],
            power_smooth: [0.0; MAX_PAR],
            peak_decay_diff_smooth: [0.0; MAX_PAR],
            h11: [[[0.0; MAX_PAR]; MAX_NUM_ENV + 1]; 2],
            h12: [[[0.0; MAX_PAR]; MAX_NUM_ENV + 1]; 2],
            h21: [[[0.0; MAX_PAR]; MAX_NUM_ENV + 1]; 2],
            h22: [[[0.0; MAX_PAR]; MAX_NUM_ENV + 1]; 2],
            opd_hist: [0; MAX_PAR],
            ipd_hist: [0; MAX_PAR],
        }
    }

    /// Turn the mono signal `l` into the stereo pair `(l, r)`. `low[k][n]` is QMF band
    /// `k < 5` of the mono signal for the 32 slots of the frame and the 6 after it;
    /// `top` is the first QMF band above the SBR range.
    pub(crate) fn apply(
        &mut self,
        f: &PsFrame,
        low: &[[[f32; 2]; SLOTS + HYBRID_DELAY]; 5],
        l: &mut QmfFrame,
        r: &mut QmfFrame,
        top: usize,
    ) {
        let is34 = f.is34bands as usize;
        let nb = NR_BANDS[is34];
        let nh = NR_HYBRID[is34];
        let first = HYBRID_QMF_BANDS[is34];
        if f.is34bands != f.is34bands_old {
            self.peak_decay_nrg = [0.0; MAX_PAR];
            self.power_smooth = [0.0; MAX_PAR];
            self.peak_decay_diff_smooth = [0.0; MAX_PAR];
            for row in self.dl_re.iter_mut().chain(self.dl_im.iter_mut()) {
                *row = [0.0; KW];
            }
            for row in self.ap_re.iter_mut().chain(self.ap_im.iter_mut()).flat_map(|l| l.iter_mut()) {
                *row = [0.0; APW];
            }
        }
        // The history moves to the front; the bands above the SBR range start from
        // silence.
        self.dl_re.copy_within(SLOTS.., 0);
        self.dl_im.copy_within(SLOTS.., 0);
        for link in self.ap_re.iter_mut().chain(self.ap_im.iter_mut()) {
            link.copy_within(SLOTS.., 0);
        }
        let top = (top + nb).saturating_sub(64).min(nb);
        for row in self.dl_re[..MAX_DELAY].iter_mut().chain(self.dl_im[..MAX_DELAY].iter_mut()) {
            row[top..nb].fill(0.0);
        }
        let nap = NR_ALLPASS_BANDS[is34];
        if top < nap {
            for link in self.ap_re.iter_mut().chain(self.ap_im.iter_mut()) {
                for row in link[..MAX_AP_DELAY].iter_mut() {
                    row[top..nap].fill(0.0);
                }
            }
        }
        // the frame in the hybrid domain
        self.hybrid_analysis(low, is34);
        for (k, band) in self.s[..nh].iter().enumerate() {
            for (n, v) in band.iter().enumerate() {
                self.dl_re[MAX_DELAY + n][k] = v[0];
                self.dl_im[MAX_DELAY + n][k] = v[1];
            }
        }
        for n in 0..SLOTS {
            self.dl_re[MAX_DELAY + n][nh..nb].copy_from_slice(&l.re[n][first..]);
            self.dl_im[MAX_DELAY + n][nh..nb].copy_from_slice(&l.im[n][first..]);
        }
        self.decorrelation(is34);
        // the left output starts as the mono signal
        self.l_re.copy_from_slice(&self.dl_re[MAX_DELAY..]);
        self.l_im.copy_from_slice(&self.dl_im[MAX_DELAY..]);
        self.stereo_processing(f, is34);
        // back to the QMF domain: the sub-subbands of a QMF band add up to it
        const GROUPS_20: [(usize, usize); 3] = [(0, 6), (6, 8), (8, 10)];
        const GROUPS_34: [(usize, usize); 5] = [(0, 12), (12, 20), (20, 24), (24, 28), (28, 32)];
        let groups: &[(usize, usize)] = if is34 == 1 { &GROUPS_34 } else { &GROUPS_20 };
        let outputs = [(&mut *l, &self.l_re, &self.l_im), (&mut *r, &self.d_re, &self.d_im)];
        for (out, re, im) in outputs {
            for n in 0..SLOTS {
                for (q, &(from, to)) in groups.iter().enumerate() {
                    out.re[n][q] = re[n][from..to].iter().fold(0.0, |a, v| a + v);
                    out.im[n][q] = im[n][from..to].iter().fold(0.0, |a, v| a + v);
                }
                out.re[n][first..].copy_from_slice(&re[n][nh..nb]);
                out.im[n][first..].copy_from_slice(&im[n][nh..nb]);
            }
        }
    }

    /// Split the lowest QMF bands of the frame into `self.s`.
    fn hybrid_analysis(&mut self, low: &[[[f32; 2]; SLOTS + HYBRID_DELAY]; 5], is34: usize) {
        let t = tables();
        for (buf, src) in self.in_buf.iter_mut().zip(low) {
            buf[HYBRID_DELAY..].copy_from_slice(src);
        }
        let s = &mut self.s;
        if is34 == 1 {
            hybrid_cx(&self.in_buf[0], &mut s[0..12], &t.f34_0_12);
            hybrid_cx(&self.in_buf[1], &mut s[12..20], &t.f34_1_8);
            hybrid_cx(&self.in_buf[2], &mut s[20..24], &t.f34_2_4);
            hybrid_cx(&self.in_buf[3], &mut s[24..28], &t.f34_2_4);
            hybrid_cx(&self.in_buf[4], &mut s[28..32], &t.f34_2_4);
        } else {
            // 8 sub-subbands of QMF band 0, reordered and partly merged into 6
            let mut temp = vec![[[0.0f32; 2]; SLOTS]; 8];
            hybrid_cx(&self.in_buf[0], &mut temp, &t.f20_0_8);
            for n in 0..SLOTS {
                s[0][n] = temp[6][n];
                s[1][n] = temp[7][n];
                s[2][n] = temp[0][n];
                s[3][n] = temp[1][n];
                s[4][n] = [temp[2][n][0] + temp[5][n][0], temp[2][n][1] + temp[5][n][1]];
                s[5][n] = [temp[3][n][0] + temp[4][n][0], temp[3][n][1] + temp[4][n][1]];
            }
            hybrid2_re(&self.in_buf[1], &mut s[6..8], true);
            hybrid2_re(&self.in_buf[2], &mut s[8..10], false);
        }
        for buf in self.in_buf.iter_mut() {
            buf.copy_within(SLOTS..SLOTS + HYBRID_DELAY, 0);
        }
    }

    /// The decorrelated signal of the frame, into `d_re` / `d_im`.
    fn decorrelation(&mut self, is34: usize) {
        const TRANSIENT_IMPACT: f32 = 1.5;
        const A_SMOOTH: f32 = 0.25;
        const PEAK_DECAY_FACTOR: f32 = 0.765_928_3;
        const AP_COEFF: [f32; AP_LINKS] = [0.651_439_1, 0.564_718_1, 0.489_541_65];
        let t = tables();
        let k_to_i: &[u8] = if is34 == 1 { &K_TO_I_34 } else { &K_TO_I_20 };
        let nb = NR_BANDS[is34];
        let nh = NR_HYBRID[is34];
        let nap = NR_ALLPASS_BANDS[is34];
        let short = SHORT_DELAY_BAND[is34];
        // Power of the parameter bands, `[slot][parameter band]`, each summed in the
        // order of its bands. Above the sub-subbands, runs of bands share a parameter
        // band: those are summed in a register.
        let mut runs = [(0usize, 0usize, 0usize); 64];
        let mut num_runs = 0;
        for k in nh..nb {
            let i = k_to_i[k] as usize;
            if num_runs > 0 && runs[num_runs - 1].0 == i {
                runs[num_runs - 1].2 = k + 1;
            } else {
                runs[num_runs] = (i, k, k + 1);
                num_runs += 1;
            }
        }
        let mut power = [[0.0f32; MAX_PAR]; SLOTS];
        for (n, p) in power.iter_mut().enumerate() {
            let (re, im) = (&self.dl_re[MAX_DELAY + n], &self.dl_im[MAX_DELAY + n]);
            for k in 0..nh {
                p[k_to_i[k] as usize] += re[k] * re[k] + im[k] * im[k];
            }
            for &(i, from, to) in &runs[..num_runs] {
                let mut sum = p[i];
                for k in from..to {
                    sum += re[k] * re[k] + im[k] * im[k];
                }
                p[i] = sum;
            }
        }
        // Transient detection. The smoothing runs along time; the bands of a slot are
        // advanced together.
        let num_par = NR_PAR_BANDS[is34];
        let mut transient_gain = [[0.0f32; MAX_PAR]; SLOTS];
        let (peak, smooth, diff) = (&mut self.peak_decay_nrg, &mut self.power_smooth, &mut self.peak_decay_diff_smooth);
        for (gain, power) in transient_gain.iter_mut().zip(&power) {
            for i in 0..num_par {
                let decayed_peak = PEAK_DECAY_FACTOR * peak[i];
                peak[i] = if decayed_peak > power[i] { decayed_peak } else { power[i] };
                smooth[i] += A_SMOOTH * (power[i] - smooth[i]);
                diff[i] += A_SMOOTH * (peak[i] - power[i] - diff[i]);
                let denom = TRANSIENT_IMPACT * diff[i];
                gain[i] = if denom > smooth[i] { smooth[i] / denom } else { 1.0 };
            }
        }
        let mut gains = [[0.0f32; KW]; SLOTS];
        for (gain, by_par) in gains.iter_mut().zip(&transient_gain) {
            for k in 0..nb {
                gain[k] = by_par[k_to_i[k] as usize];
            }
        }
        // Decorrelation: a fractional delay followed by three all-pass links in the
        // lower bands, a plain delay in the others; the transient gain on top.
        let mut phi_re = [0.0f32; APW];
        let mut phi_im = [0.0f32; APW];
        let mut ag = [[0.0f32; APW]; AP_LINKS];
        let mut q_re = [[0.0f32; APW]; AP_LINKS];
        let mut q_im = [[0.0f32; APW]; AP_LINKS];
        for k in 0..nap {
            let g_decay_slope = (1.0 - DECAY_SLOPE * (k as i32 - DECAY_CUTOFF[is34]) as f32).clamp(0.0, 1.0);
            [phi_re[k], phi_im[k]] = t.phi_fract[is34][k];
            for m in 0..AP_LINKS {
                ag[m][k] = AP_COEFF[m] * g_decay_slope;
                [q_re[m][k], q_im[m][k]] = t.q_fract_allpass[is34][k][m];
            }
        }
        for n in 0..SLOTS {
            let gain = &gains[n];
            let (out_re, out_im) = (&mut self.d_re[n], &mut self.d_im[n]);
            let (x_re, x_im) = (&self.dl_re[n + MAX_DELAY - 2], &self.dl_im[n + MAX_DELAY - 2]);
            let mut in_re = [0.0f32; APW];
            let mut in_im = [0.0f32; APW];
            for k in 0..nap {
                in_re[k] = x_re[k] * phi_re[k] - x_im[k] * phi_im[k];
                in_im[k] = x_re[k] * phi_im[k] + x_im[k] * phi_re[k];
            }
            for m in 0..AP_LINKS {
                let (link_re, link_im) = (self.ap_re[m][n + 2 - m], self.ap_im[m][n + 2 - m]);
                let (store_re, store_im) = (&mut self.ap_re[m][n + 5], &mut self.ap_im[m][n + 5]);
                for k in 0..nap {
                    let a_re = ag[m][k] * in_re[k];
                    let a_im = ag[m][k] * in_im[k];
                    let (apd_re, apd_im) = (in_re[k], in_im[k]);
                    in_re[k] = link_re[k] * q_re[m][k] - link_im[k] * q_im[m][k] - a_re;
                    in_im[k] = link_re[k] * q_im[m][k] + link_im[k] * q_re[m][k] - a_im;
                    store_re[k] = apd_re + ag[m][k] * in_re[k];
                    store_im[k] = apd_im + ag[m][k] * in_im[k];
                }
            }
            for k in 0..nap {
                out_re[k] = gain[k] * in_re[k];
                out_im[k] = gain[k] * in_im[k];
            }
            // a plain delay of 14 slots, or of 1 slot in the highest bands
            let (x_re, x_im) = (&self.dl_re[n], &self.dl_im[n]);
            for k in nap..short {
                out_re[k] = x_re[k] * gain[k];
                out_im[k] = x_im[k] * gain[k];
            }
            let (x_re, x_im) = (&self.dl_re[n + MAX_DELAY - 1], &self.dl_im[n + MAX_DELAY - 1]);
            for k in short..nb {
                out_re[k] = x_re[k] * gain[k];
                out_im[k] = x_im[k] * gain[k];
            }
        }
    }

    /// Mix the mono and the decorrelated signal into left (`l_re` / `l_im`) and right
    /// (in place of the decorrelated signal).
    fn stereo_processing(&mut self, f: &PsFrame, is34: usize) {
        let t = tables();
        let k_to_i: &[u8] = if is34 == 1 { &K_TO_I_34 } else { &K_TO_I_20 };
        let h_lut = if f.icc_mode < 3 { &t.ha } else { &t.hb };
        let num_env = f.num_env.min(MAX_NUM_ENV);
        let old = f.num_env_old.min(MAX_NUM_ENV);
        if old != 0 {
            for h in [&mut self.h11, &mut self.h12, &mut self.h21, &mut self.h22] {
                h[0][0] = h[0][old];
                h[1][0] = h[1][old];
            }
        }
        let is34b = is34 == 1;
        let iid = remap(&f.iid_par, f.nr_iid_par, num_env, is34b, true);
        let icc = remap(&f.icc_par, f.nr_icc_par, num_env, is34b, true);
        let (ipd, opd) = if f.enable_ipdopd {
            (
                remap(&f.ipd_par, f.nr_ipdopd_par, num_env, is34b, false),
                remap(&f.opd_par, f.nr_ipdopd_par, num_env, is34b, false),
            )
        } else {
            ([[0; MAX_PAR]; MAX_NUM_ENV], [[0; MAX_PAR]; MAX_NUM_ENV])
        };
        if f.is34bands != f.is34bands_old {
            for h in [&mut self.h11, &mut self.h12, &mut self.h21, &mut self.h22] {
                for part in h.iter_mut() {
                    if is34b {
                        map_val_20_to_34(&mut part[0]);
                    } else {
                        map_val_34_to_20(&mut part[0]);
                    }
                }
            }
            self.opd_hist = [0; MAX_PAR];
            self.ipd_hist = [0; MAX_PAR];
        }
        for e in 0..num_env {
            for b in 0..NR_PAR_BANDS[is34] {
                let iid_idx = (iid[e][b] as i32 + 7 + 23 * f.iid_quant as i32).clamp(0, 45) as usize;
                let icc_idx = (icc[e][b] as usize).min(7);
                let [mut h11, mut h12, mut h21, mut h22] = h_lut[iid_idx][icc_idx];
                if f.enable_ipdopd && 2 * b <= NR_PAR_BANDS[is34] {
                    let opd_idx = self.opd_hist[b] as usize * 8 + (opd[e][b] & 7) as usize;
                    let ipd_idx = self.ipd_hist[b] as usize * 8 + (ipd[e][b] & 7) as usize;
                    let (opd_re, opd_im) = (t.pd_re_smooth[opd_idx], t.pd_im_smooth[opd_idx]);
                    let (ipd_re, ipd_im) = (t.pd_re_smooth[ipd_idx], t.pd_im_smooth[ipd_idx]);
                    self.opd_hist[b] = (opd_idx & 0x3f) as u8;
                    self.ipd_hist[b] = (ipd_idx & 0x3f) as u8;
                    let ipd_adjust_re = opd_re * ipd_re + opd_im * ipd_im;
                    let ipd_adjust_im = opd_im * ipd_re - opd_re * ipd_im;
                    self.h11[1][e + 1][b] = h11 * opd_im;
                    self.h12[1][e + 1][b] = h12 * ipd_adjust_im;
                    self.h21[1][e + 1][b] = h21 * opd_im;
                    self.h22[1][e + 1][b] = h22 * ipd_adjust_im;
                    h11 *= opd_re;
                    h12 *= ipd_adjust_re;
                    h21 *= opd_re;
                    h22 *= ipd_adjust_re;
                }
                self.h11[0][e + 1][b] = h11;
                self.h12[0][e + 1][b] = h12;
                self.h21[0][e + 1][b] = h21;
                self.h22[0][e + 1][b] = h22;
            }
            let start = f.border_position[e] as i32;
            let stop = f.border_position[e + 1] as i32;
            let len = (stop - start).max(0) as usize;
            if len == 0 || start + 1 < 0 || (start + 1) as usize + len > SLOTS {
                continue;
            }
            let first = (start + 1) as usize;
            let width = 1.0 / len as f32;
            // matrices and their steps per band; the columns past the last band stay zero
            let nb = NR_BANDS[is34];
            let mut h = [[0.0f32; KW]; 4];
            let mut step = [[0.0f32; KW]; 4];
            let mut hi = [[0.0f32; KW]; 4];
            let mut step_i = [[0.0f32; KW]; 4];
            for k in 0..nb {
                let b = k_to_i[k] as usize;
                // sub-subbands of negative frequency take the conjugate phase
                let sign = if (is34b && (9..=13).contains(&k)) || (!is34b && k <= 1) { -1.0 } else { 1.0 };
                for (i, m) in [&self.h11, &self.h12, &self.h21, &self.h22].into_iter().enumerate() {
                    h[i][k] = m[0][e][b];
                    step[i][k] = (m[0][e + 1][b] - m[0][e][b]) * width;
                    hi[i][k] = sign * m[1][e][b];
                    step_i[i][k] = (m[1][e + 1][b] - hi[i][k]) * width;
                }
            }
            for n in first..first + len {
                let (l_re, l_im) = (&mut self.l_re[n], &mut self.l_im[n]);
                let (r_re, r_im) = (&mut self.d_re[n], &mut self.d_im[n]);
                for i in 0..4 {
                    for k in 0..KW {
                        h[i][k] += step[i][k];
                    }
                }
                if f.enable_ipdopd {
                    for i in 0..4 {
                        for k in 0..KW {
                            hi[i][k] += step_i[i][k];
                        }
                    }
                    for k in 0..KW {
                        let (lr, li, rr, ri) = (l_re[k], l_im[k], r_re[k], r_im[k]);
                        l_re[k] = h[0][k] * lr + h[2][k] * rr - hi[0][k] * li - hi[2][k] * ri;
                        l_im[k] = h[0][k] * li + h[2][k] * ri + hi[0][k] * lr + hi[2][k] * rr;
                        r_re[k] = h[1][k] * lr + h[3][k] * rr - hi[1][k] * li - hi[3][k] * ri;
                        r_im[k] = h[1][k] * li + h[3][k] * ri + hi[1][k] * lr + hi[3][k] * rr;
                    }
                } else {
                    for k in 0..KW {
                        let (lr, li, rr, ri) = (l_re[k], l_im[k], r_re[k], r_im[k]);
                        l_re[k] = h[0][k] * lr + h[2][k] * rr;
                        l_im[k] = h[0][k] * li + h[2][k] * ri;
                        r_re[k] = h[1][k] * lr + h[3][k] * rr;
                        r_im[k] = h[1][k] * li + h[3][k] * ri;
                    }
                }
            }
        }
    }
}

/// Complex hybrid analysis: `out[q][n] = Σ filter[q][j] · input[n + j]`.
fn hybrid_cx<const N: usize>(
    input: &[[f32; 2]; SLOTS + 2 * HYBRID_DELAY],
    out: &mut [[[f32; 2]; SLOTS]],
    filter: &[[[f32; 2]; 13]; N],
) {
    for (out, filter) in out.iter_mut().zip(filter) {
        for (n, o) in out.iter_mut().enumerate() {
            let x = &input[n..n + 13];
            let (mut re, mut im) = (filter[6][0] * x[6][0], filter[6][0] * x[6][1]);
            for j in 0..6 {
                // taps j and 12 - j are complex conjugates
                let (f_re, f_im) = (filter[j][0], filter[j][1]);
                re += f_re * (x[j][0] + x[12 - j][0]) - f_im * (x[j][1] - x[12 - j][1]);
                im += f_re * (x[j][1] + x[12 - j][1]) + f_im * (x[j][0] - x[12 - j][0]);
            }
            *o = [re, im];
        }
    }
}

/// Real two band hybrid analysis of QMF bands 1 and 2 (20 band configuration).
fn hybrid2_re(input: &[[f32; 2]; SLOTS + 2 * HYBRID_DELAY], out: &mut [[[f32; 2]; SLOTS]], reverse: bool) {
    let (sum_band, diff_band) = if reverse { (1, 0) } else { (0, 1) };
    for n in 0..SLOTS {
        let x = &input[n..n + 13];
        let in_phase = [G1_Q2[6] * x[6][0], G1_Q2[6] * x[6][1]];
        let mut out_of_phase = [0.0f32; 2];
        for j in [1, 3, 5] {
            out_of_phase[0] += G1_Q2[j] * (x[j][0] + x[12 - j][0]);
            out_of_phase[1] += G1_Q2[j] * (x[j][1] + x[12 - j][1]);
        }
        out[sum_band][n] = [in_phase[0] + out_of_phase[0], in_phase[1] + out_of_phase[1]];
        out[diff_band][n] = [in_phase[0] - out_of_phase[0], in_phase[1] - out_of_phase[1]];
    }
}

/// Hybrid synthesis: the sub-subbands of a QMF band add up to it.
#[cfg(test)]
fn hybrid_synthesis(bands: &Bands, out: &mut QmfFrame, is34: usize) {
    const GROUPS_20: [(usize, usize); 3] = [(0, 6), (6, 8), (8, 10)];
    const GROUPS_34: [(usize, usize); 5] = [(0, 12), (12, 20), (20, 24), (24, 28), (28, 32)];
    let groups: &[(usize, usize)] = if is34 == 1 { &GROUPS_34 } else { &GROUPS_20 };
    for (k, &(from, to)) in groups.iter().enumerate() {
        for n in 0..SLOTS {
            let (mut re, mut im) = (0.0f32, 0.0f32);
            for band in &bands[from..to] {
                re += band[n][0];
                im += band[n][1];
            }
            out.re[n][k] = re;
            out.im[n][k] = im;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fffmpeg_core::bits::BitWriter;

    #[test]
    fn huffman_books_decode_every_symbol() {
        let b = books();
        let all: [(&[(u32, u8)], &DeltaVlc); 10] = [
            (&PS_HUFF_IID_DF, &b.iid[0]),
            (&PS_HUFF_IID_DF_FINE, &b.iid[1]),
            (&PS_HUFF_IID_DT, &b.iid[2]),
            (&PS_HUFF_IID_DT_FINE, &b.iid[3]),
            (&PS_HUFF_ICC_DF, &b.icc[0]),
            (&PS_HUFF_ICC_DT, &b.icc[1]),
            (&PS_HUFF_IPD_DF, &b.ipd[0]),
            (&PS_HUFF_IPD_DT, &b.ipd[1]),
            (&PS_HUFF_OPD_DF, &b.opd[0]),
            (&PS_HUFF_OPD_DT, &b.opd[1]),
        ];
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

    #[test]
    fn hybrid_filterbank_reconstructs_its_input() {
        // analysis followed by synthesis is the identity delayed by the filter delay,
        // which the 6 slots of look-ahead compensate
        for is34 in 0..2 {
            let mut ps = PsSynth::new();
            let mut seed = 12345u32;
            let mut rnd = move || {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 8) as f32 / (1 << 24) as f32 - 0.5
            };
            let mut stream = vec![[[0.0f32; 2]; 5]; 3 * SLOTS + HYBRID_DELAY];
            for slot in stream.iter_mut() {
                for v in slot.iter_mut() {
                    *v = [rnd(), rnd()];
                }
            }
            for frame in 0..3 {
                let mut low = [[[0.0f32; 2]; SLOTS + HYBRID_DELAY]; 5];
                let mut l = QmfFrame::new();
                for n in 0..SLOTS + HYBRID_DELAY {
                    for k in 0..5 {
                        low[k][n] = stream[frame * SLOTS + n][k];
                    }
                }
                for n in 0..SLOTS {
                    for k in 0..64 {
                        l.re[n][k] = if k < 5 { low[k][n][0] } else { (n * 64 + k) as f32 };
                        l.im[n][k] = if k < 5 { low[k][n][1] } else { -((n * 64 + k) as f32) };
                    }
                }
                ps.hybrid_analysis(&low, is34);
                // the bands that are not split stay where they are
                let mut out = QmfFrame::new();
                out.re = l.re;
                out.im = l.im;
                for n in 0..SLOTS {
                    out.re[n][..HYBRID_QMF_BANDS[is34]].fill(0.0);
                    out.im[n][..HYBRID_QMF_BANDS[is34]].fill(0.0);
                }
                hybrid_synthesis(&ps.s, &mut out, is34);
                if frame == 0 {
                    continue; // the history was empty
                }
                for n in 0..SLOTS {
                    for k in 0..64 {
                        assert!((out.re[n][k] - l.re[n][k]).abs() < 2e-3, "is34 {is34} n {n} k {k}");
                        assert!((out.im[n][k] - l.im[n][k]).abs() < 2e-3, "is34 {is34} n {n} k {k}");
                    }
                }
            }
        }
    }

    #[test]
    fn mixing_tables_keep_the_energy() {
        // h11² + h21² + h12² + h22² = 2 for both procedures
        let t = tables();
        for lut in [&t.ha, &t.hb] {
            for iid in lut.iter() {
                for h in iid.iter() {
                    let e: f32 = h.iter().map(|v| v * v).sum();
                    assert!((e - 2.0).abs() < 1e-4, "{h:?}");
                }
            }
        }
    }
}
