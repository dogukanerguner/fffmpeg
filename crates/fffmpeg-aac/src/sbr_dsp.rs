//! Spectral band replication, signal side (ISO/IEC 14496-3, 4.6.18.4 - 4.6.18.7): the
//! 32 band analysis QMF on the core decoder's output, high frequency generation by
//! linear prediction in the subbands, the envelope adjustment (gains, limiter, noise
//! floor, sinusoids) and the 64 band synthesis QMF.
//!
//! Everything is stored per time slot with separate real and imaginary rows, so the
//! loops run across the bands of a slot and compile to vector code. Both filterbanks
//! are computed with 32 point complex FFTs: one per slot for the analysis, two (a
//! DCT-IV and a DST-IV of 64 points) for the synthesis.
//!
//! The memory of this stage is short: the filterbank histories, the previous frame's
//! subband samples and gains. A decoder that has rendered four frames is in exactly
//! the state of one that has rendered the whole stream.

use crate::mdct::{Fft, Mdct};
use crate::ps::{PsFrame, PsSynth, QmfFrame};
use crate::sbr::{ChanFrame, SbrFrame, MAX_ENV, MAX_M};
use crate::sbr_tables::{NOISE_TABLE, QMF_WINDOW};
use std::f64::consts::PI;
use std::sync::OnceLock;

/// Core coder samples per frame.
const CORE: usize = 1024;
/// QMF time slots per frame.
const SLOTS: usize = 32;
/// Slots of low band kept in front of a frame (t_HFGen).
const T_HFGEN: usize = 8;
/// Offset of the envelope adjuster in slots (t_HFAdj).
const T_HFADJ: usize = 2;
/// Analysis filter history in samples.
const ANA_HIST: usize = 288;
/// Synthesis filter state: 1280 samples, kept twice so that it can slide.
const SYN_BUF: usize = (1280 - 128) * 2;
/// The subband samples are in 16 bit sample units, as the standard has them.
const PCM_SCALE: f32 = 32768.0;

struct QmfTables {
    /// Analysis window, reversed per polyphase branch.
    ana_win: [[f32; 64]; 5],
    ana_pre_cos: [f32; 32],
    ana_pre_sin: [f32; 32],
    ana_post_re: [f32; 32],
    ana_post_im: [f32; 32],
    /// Synthesis window per polyphase branch.
    syn_win: [[f32; 64]; 10],
}

fn qmf_tables() -> &'static QmfTables {
    static T: OnceLock<QmfTables> = OnceLock::new();
    T.get_or_init(|| {
        let c = &QMF_WINDOW;
        QmfTables {
            ana_win: std::array::from_fn(|j| std::array::from_fn(|p| c[126 - 2 * p + 128 * j])),
            ana_pre_cos: std::array::from_fn(|n| (PI * n as f64 / 64.0).cos() as f32),
            ana_pre_sin: std::array::from_fn(|n| (PI * n as f64 / 64.0).sin() as f32),
            ana_post_re: std::array::from_fn(|k| {
                (2.0 * PCM_SCALE as f64 * (PI * (2 * k + 1) as f64 / 256.0).cos()) as f32
            }),
            ana_post_im: std::array::from_fn(|k| {
                (-2.0 * PCM_SCALE as f64 * (PI * (2 * k + 1) as f64 / 256.0).sin()) as f32
            }),
            syn_win: std::array::from_fn(|j| std::array::from_fn(|k| c[64 * j + k])),
        }
    })
}

/// Transforms and scratch shared by the channels of an element.
struct Dsp {
    fft: Fft,
    dct: Mdct,
    work: [[f32; 64]; 6],
}

impl Dsp {
    fn new() -> Dsp {
        Dsp { fft: Fft::new(32), dct: Mdct::new(64), work: [[0.0; 64]; 6] }
    }
}

/// The 64 band synthesis QMF of one channel. A time slot depends on itself and on the
/// `SYN_SLOTS - 1` slots before it, on nothing else.
struct Synthesis {
    v: Vec<f32>,
    v_off: usize,
}

/// Time slots the window of the synthesis filterbank spans.
const SYN_SLOTS: usize = 10;

impl Synthesis {
    fn new() -> Synthesis {
        Synthesis { v: vec![0.0; SYN_BUF], v_off: SYN_BUF - (1280 - 128) }
    }

    /// Take in one time slot.
    #[inline(always)]
    fn feed(&mut self, x: &QmfFrame, slot: usize, dsp: &mut Dsp) {
        const SCALE: f32 = 1.0 / (64.0 * PCM_SCALE);
        let [alt, c, d, ..] = &mut dsp.work;
        if self.v_off < 128 {
            self.v.copy_within(0..1280 - 128, SYN_BUF - (1280 - 128));
            self.v_off = SYN_BUF - (1280 - 128) - 128;
        } else {
            self.v_off -= 128;
        }
        let (x_re, x_im) = (&x.re[slot], &x.im[slot]);
        for k in (0..64).step_by(2) {
            alt[k] = x_im[k];
            alt[k + 1] = -x_im[k + 1];
        }
        // C = DCT-IV(Re X), S[n] = DCT-IV(alternated Im X)[63 - n]
        dsp.dct.dct4(x_re, c, SCALE);
        dsp.dct.dct4(alt, d, SCALE);
        let (lo, hi) = self.v[self.v_off..self.v_off + 128].split_at_mut(64);
        for n in 0..64 {
            let s = d[63 - n];
            lo[n] = s - c[n];
            hi[63 - n] = s + c[n];
        }
    }

    /// Bring the filter into the state it has after the frame `x`.
    fn prime(&mut self, x: &QmfFrame, dsp: &mut Dsp) {
        for slot in SLOTS - (SYN_SLOTS - 1)..SLOTS {
            self.feed(x, slot, dsp);
        }
    }

    /// 2048 samples from one frame.
    fn run(&mut self, x: &QmfFrame, out: &mut [f32], dsp: &mut Dsp) {
        let t = qmf_tables();
        for slot in 0..SLOTS {
            self.feed(x, slot, dsp);
            let v = &self.v[self.v_off..self.v_off + 1280];
            let o: &mut [f32; 64] = (&mut out[64 * slot..64 * slot + 64]).try_into().unwrap();
            let mut acc = [0.0f32; 64];
            for n in 0..5 {
                let a: &[f32; 64] = v[256 * n..256 * n + 64].try_into().unwrap();
                let b: &[f32; 64] = v[256 * n + 192..256 * n + 256].try_into().unwrap();
                let (wa, wb) = (&t.syn_win[2 * n], &t.syn_win[2 * n + 1]);
                for k in 0..64 {
                    acc[k] += a[k] * wa[k] + b[k] * wb[k];
                }
            }
            *o = acc;
        }
    }
}

/// Signal state of one channel.
struct Channel {
    /// Input delay line: the last 288 samples, then the frame.
    input: Vec<f32>,
    /// Analysis output (the low band): 8 slots of the previous frame, then the frame.
    w_re: Vec<[f32; 32]>,
    w_im: Vec<[f32; 32]>,
    /// Adjusted high band of the frame, by slot and QMF band.
    y_re: Vec<[f32; 64]>,
    y_im: Vec<[f32; 64]>,
    /// The slots of the previous frame's high band that reach into this one.
    y_tail_re: [[f32; 64]; 6],
    y_tail_im: [[f32; 64]; 6],
    /// Gain and noise level history for the smoothing filter.
    g_temp: Vec<[f32; MAX_M]>,
    q_temp: Vec<[f32; MAX_M]>,
    syn: Synthesis,
    x: Box<QmfFrame>,
}

impl Channel {
    fn new() -> Channel {
        Channel {
            input: vec![0.0; ANA_HIST + CORE],
            w_re: vec![[0.0; 32]; T_HFGEN + SLOTS],
            w_im: vec![[0.0; 32]; T_HFGEN + SLOTS],
            y_re: vec![[0.0; 64]; 38],
            y_im: vec![[0.0; 64]; 38],
            y_tail_re: [[0.0; 64]; 6],
            y_tail_im: [[0.0; 64]; 6],
            g_temp: vec![[0.0; MAX_M]; 42],
            q_temp: vec![[0.0; MAX_M]; 42],
            syn: Synthesis::new(),
            x: QmfFrame::new(),
        }
    }

    /// 32 band analysis QMF of one core frame into `w[8..40]`.
    fn analysis(&mut self, core: &[f32], dsp: &mut Dsp) {
        let t = qmf_tables();
        self.w_re.copy_within(SLOTS.., 0);
        self.w_im.copy_within(SLOTS.., 0);
        self.input.copy_within(CORE.., 0);
        self.input[ANA_HIST..].copy_from_slice(&core[..CORE]);
        let [u, in_re, in_im, z_re, z_im, _] = &mut dsp.work;
        for slot in 0..SLOTS {
            // u_rev[p] = Σ_j x[p - 64 j] · c[..]: the windowed input folded to 64 samples
            let base = 32 * slot;
            let x = &self.input[base..base + 320];
            for p in 0..64 {
                u[p] = x[256 + p] * t.ana_win[0][p]
                    + x[192 + p] * t.ana_win[1][p]
                    + x[128 + p] * t.ana_win[2][p]
                    + x[64 + p] * t.ana_win[3][p]
                    + x[p] * t.ana_win[4][p];
            }
            // conj((u[n] + i·u[n + 32]) · exp(iπn/64)) with u[n] = u_rev[63 - n]
            for n in 0..32 {
                let (a, b) = (u[63 - n], u[31 - n]);
                let (c, s) = (t.ana_pre_cos[n], t.ana_pre_sin[n]);
                in_re[n] = a * c - b * s;
                in_im[n] = -(a * s + b * c);
            }
            dsp.fft.process(&in_re[..32], &in_im[..32], &mut z_re[..32], &mut z_im[..32]);
            let (w_re, w_im) = (&mut self.w_re[T_HFGEN + slot], &mut self.w_im[T_HFGEN + slot]);
            for h in 0..16 {
                // even band 2h from conj(Z[h]), odd band 2h + 1 from Z[31 - h]
                let (k0, k1) = (2 * h, 2 * h + 1);
                let (tr, ti) = (t.ana_post_re[k0], t.ana_post_im[k0]);
                let (zr, zi) = (z_re[h], z_im[h]);
                w_re[k0] = tr * zr + ti * zi;
                w_im[k0] = ti * zr - tr * zi;
                let (tr, ti) = (t.ana_post_re[k1], t.ana_post_im[k1]);
                let (zr, zi) = (z_re[31 - h], z_im[31 - h]);
                w_re[k1] = tr * zr - ti * zi;
                w_im[k1] = tr * zi + ti * zr;
            }
        }
    }

    /// 64 band synthesis QMF of `self.x` into 2048 samples.
    fn synthesis(&mut self, out: &mut [f32], dsp: &mut Dsp) {
        self.syn.run(&self.x, out, dsp);
    }

    /// High frequency generation and envelope adjustment of one frame into `y`.
    fn high_band(&mut self, f: &SbrFrame, c: &ChanFrame, hf: &mut HfScratch) {
        let tabs = &*f.tabs;
        let (kx, m_max) = (f.kx[1], f.m[1]);
        let k0 = tabs.k0.min(32);
        let num_env = c.num_env.min(MAX_ENV);
        if num_env == 0 || m_max == 0 || tabs.kx != kx {
            return;
        }
        let first = 2 * c.t_env[0] as usize;
        let last = (2 * c.t_env[num_env] as usize).min(38);
        if first >= last {
            return;
        }

        // ---- inverse filter coefficients by covariance (4.6.18.6.2)
        // The sums over slots 1..=37 are shared by the two windows of each lag; the end
        // terms are added afterwards, so that no sum is formed by subtraction (the
        // matrix is close to singular for tonal bands).
        let mut r01 = [[0.0f32; 32]; 2];
        let mut r12 = [[0.0f32; 32]; 2];
        let mut r02 = [[0.0f32; 32]; 2];
        let mut r11 = [0.0f32; 32];
        let mut r22 = [0.0f32; 32];
        for t in 0..38 {
            let (ar, ai) = (&self.w_re[t], &self.w_im[t]);
            if t == 0 {
                let (cr, ci) = (&self.w_re[2], &self.w_im[2]);
                for k in 0..32 {
                    r02[0][k] = ar[k] * cr[k] + ai[k] * ci[k];
                    r02[1][k] = ar[k] * ci[k] - ai[k] * cr[k];
                }
                continue;
            }
            let (br, bi) = (&self.w_re[t + 1], &self.w_im[t + 1]);
            let (cr, ci) = (&self.w_re[t + 2], &self.w_im[t + 2]);
            for k in 0..32 {
                r22[k] += ar[k] * ar[k] + ai[k] * ai[k];
                r12[0][k] += ar[k] * br[k] + ai[k] * bi[k];
                r12[1][k] += ar[k] * bi[k] - ai[k] * br[k];
                r02[0][k] += ar[k] * cr[k] + ai[k] * ci[k];
                r02[1][k] += ar[k] * ci[k] - ai[k] * cr[k];
            }
        }
        for k in 0..32 {
            let x = |t: usize| (self.w_re[t][k], self.w_im[t][k]);
            let ((x0r, x0i), (x1r, x1i)) = (x(0), x(1));
            let ((x38r, x38i), (x39r, x39i)) = (x(38), x(39));
            r11[k] = r22[k] + x38r * x38r + x38i * x38i;
            r22[k] += x0r * x0r + x0i * x0i;
            r01[0][k] = r12[0][k] + x38r * x39r + x38i * x39i;
            r01[1][k] = r12[1][k] + x38r * x39i - x38i * x39r;
            r12[0][k] += x0r * x1r + x0i * x1i;
            r12[1][k] += x0r * x1i - x0i * x1r;
        }
        let mut alpha0 = [[0.0f32; 2]; 32];
        let mut alpha1 = [[0.0f32; 2]; 32];
        for k in 0..k0 {
            let dk = r22[k] * r11[k] - (r12[0][k] * r12[0][k] + r12[1][k] * r12[1][k]) / 1.000001;
            let mut a1 = [0.0f32; 2];
            if dk != 0.0 {
                a1[0] = (r01[0][k] * r12[0][k] - r01[1][k] * r12[1][k] - r02[0][k] * r11[k]) / dk;
                a1[1] = (r01[0][k] * r12[1][k] + r01[1][k] * r12[0][k] - r02[1][k] * r11[k]) / dk;
            }
            let mut a0 = [0.0f32; 2];
            if r11[k] != 0.0 {
                a0[0] = -(r01[0][k] + a1[0] * r12[0][k] + a1[1] * r12[1][k]) / r11[k];
                a0[1] = -(r01[1][k] + a1[1] * r12[0][k] - a1[0] * r12[1][k]) / r11[k];
            }
            // (damaged frames can be so loud that the products above overflow: not a number is no filter)
            let usable = |a: [f32; 2]| a[0] * a[0] + a[1] * a[1] < 16.0;
            if !usable(a1) || !usable(a0) {
                a0 = [0.0; 2];
                a1 = [0.0; 2];
            }
            alpha0[k] = a0;
            alpha1[k] = a1;
        }

        // ---- high frequency generation (4.6.18.6.3): xh[slot][m], m = band - kx
        let (xh_re, xh_im) = (&mut hf.xh_re, &mut hf.xh_im);
        let mut m = 0usize;
        let mut g = 0usize;
        for j in 0..tabs.num_patches {
            let num = tabs.patch_num[j] as usize;
            let p0 = tabs.patch_start[j] as usize;
            if m + num > m_max || p0 + num > 32 {
                break;
            }
            let mut c0 = [[0.0f32; MAX_M]; 2];
            let mut c1 = [[0.0f32; MAX_M]; 2];
            for x in 0..num {
                let k = kx + m + x;
                while g + 1 < tabs.n_q && k >= tabs.f_noise[g + 1] as usize {
                    g += 1;
                }
                let bw = c.bw_array[g];
                let p = p0 + x;
                c0[0][x] = alpha0[p][0] * bw;
                c0[1][x] = alpha0[p][1] * bw;
                c1[0][x] = alpha1[p][0] * bw * bw;
                c1[1][x] = alpha1[p][1] * bw * bw;
            }
            for l in first + T_HFADJ..last + T_HFADJ {
                let (x2r, x2i) = (&self.w_re[l - 2][p0..p0 + num], &self.w_im[l - 2][p0..p0 + num]);
                let (x1r, x1i) = (&self.w_re[l - 1][p0..p0 + num], &self.w_im[l - 1][p0..p0 + num]);
                let (x0r, x0i) = (&self.w_re[l][p0..p0 + num], &self.w_im[l][p0..p0 + num]);
                let (or, oi) = (&mut xh_re[l][m..m + num], &mut xh_im[l][m..m + num]);
                for x in 0..num {
                    or[x] = x2r[x] * c1[0][x] - x2i[x] * c1[1][x] + x1r[x] * c0[0][x] - x1i[x] * c0[1][x] + x0r[x];
                    oi[x] = x2i[x] * c1[0][x] + x2r[x] * c1[1][x] + x1i[x] * c0[0][x] + x1r[x] * c0[1][x] + x0i[x];
                }
            }
            m += num;
        }
        if m < m_max {
            for l in first + T_HFADJ..last + T_HFADJ {
                xh_re[l][m..m_max].fill(0.0);
                xh_im[l][m..m_max].fill(0.0);
            }
        }

        // ---- mapping of the transmitted data to QMF bands (4.6.18.7.2)
        let e_orig = &mut hf.e_orig;
        let q_mapped = &mut hf.q_mapped;
        let s_index = &mut hf.s_index;
        let s_mapped = &mut hf.s_mapped;
        for e in 0..num_env {
            let table = tabs.env_table(c.freq_res[e]);
            for i in 0..table.len() - 1 {
                for band in table[i] as usize..table[i + 1] as usize {
                    e_orig[e][band - kx] = c.env_facs[e][i];
                }
            }
            let noise_env = (c.num_noise > 1 && c.t_env[e] >= c.t_q[1]) as usize;
            for i in 0..tabs.n_q {
                for band in tabs.f_noise[i] as usize..tabs.f_noise[i + 1] as usize {
                    q_mapped[e][band - kx] = c.noise_facs[noise_env][i];
                }
            }
            s_index[e] = [false; MAX_M];
            if c.add_harmonic_flag {
                for i in 0..tabs.n[1] {
                    let mid = ((tabs.f_high[i] as usize + tabs.f_high[i + 1] as usize) >> 1) - kx;
                    s_index[e][mid] = c.add_harmonic[i] && (e as i32 >= c.e_a[1] as i32 || c.s_index_prev[mid]);
                }
            }
            for i in 0..table.len() - 1 {
                let (lo, hi) = (table[i] as usize - kx, table[i + 1] as usize - kx);
                let present = s_index[e][lo..hi].iter().any(|&s| s);
                s_mapped[e][lo..hi].fill(present);
            }
        }

        // ---- envelope of the generated high band (4.6.18.7.3)
        let e_curr = &mut hf.e_curr;
        for e in 0..num_env {
            let ilb = 2 * c.t_env[e] as usize + T_HFADJ;
            let iub = (2 * c.t_env[e + 1] as usize + T_HFADJ).min(40);
            let mut sum = [0.0f32; MAX_M];
            for l in ilb..iub {
                let (re, im) = (&xh_re[l], &xh_im[l]);
                for k in 0..MAX_M {
                    sum[k] += re[k] * re[k] + im[k] * im[k];
                }
            }
            if f.interpol_freq {
                let recip = 1.0 / (iub - ilb) as f32;
                for k in 0..m_max {
                    e_curr[e][k] = sum[k] * recip;
                }
            } else {
                let table = tabs.env_table(c.freq_res[e]);
                for i in 0..table.len() - 1 {
                    let (lo, hi) = (table[i] as usize - kx, table[i + 1] as usize - kx);
                    let total: f32 = sum[lo..hi].iter().sum();
                    let avg = total / ((iub - ilb) * (hi - lo)) as f32;
                    e_curr[e][lo..hi].fill(avg);
                }
            }
        }

        // ---- gains, limiter and boost (4.6.18.7.4, 4.6.18.7.5)
        const LIMGAIN: [f32; 4] = [0.70795, 1.0, 1.41254, 1e10];
        let (gain, q_m, s_m) = (&mut hf.gain, &mut hf.q_m, &mut hf.s_m);
        for e in 0..num_env {
            // bands the limiter table does not cover stay silent
            gain[e] = [0.0; MAX_M];
            q_m[e] = [0.0; MAX_M];
            s_m[e] = [0.0; MAX_M];
            let delta = !(e as i32 == c.e_a[1] as i32 || e as i32 == c.e_a[0] as i32);
            for k in 0..tabs.n_lim {
                let (lo, hi) = (tabs.f_lim[k] as usize - kx, tabs.f_lim[k + 1] as usize - kx);
                let mut sum = [0.0f32; 2];
                for m in lo..hi {
                    let temp = e_orig[e][m] / (1.0 + q_mapped[e][m]);
                    q_m[e][m] = (temp * q_mapped[e][m]).sqrt();
                    s_m[e][m] = if s_index[e][m] { temp.sqrt() } else { 0.0 };
                    gain[e][m] = if !s_mapped[e][m] {
                        (e_orig[e][m] / ((1.0 + e_curr[e][m]) * (1.0 + q_mapped[e][m] * delta as u8 as f32))).sqrt()
                    } else {
                        (e_orig[e][m] * q_mapped[e][m] / ((1.0 + e_curr[e][m]) * (1.0 + q_mapped[e][m]))).sqrt()
                    };
                    gain[e][m] += f32::MIN_POSITIVE;
                    sum[0] += e_orig[e][m];
                    sum[1] += e_curr[e][m];
                }
                let gain_max = (LIMGAIN[f.limiter_gains as usize & 3]
                    * ((f32::EPSILON + sum[0]) / (f32::EPSILON + sum[1])).sqrt())
                .min(100000.0);
                for m in lo..hi {
                    let q_m_max = q_m[e][m] * gain_max / gain[e][m];
                    q_m[e][m] = q_m[e][m].min(q_m_max);
                    gain[e][m] = gain[e][m].min(gain_max);
                }
                let mut sum = [0.0f32; 2];
                for m in lo..hi {
                    sum[0] += e_orig[e][m];
                    sum[1] += e_curr[e][m] * gain[e][m] * gain[e][m]
                        + s_m[e][m] * s_m[e][m]
                        + if delta && s_m[e][m] == 0.0 { q_m[e][m] * q_m[e][m] } else { 0.0 };
                }
                let gain_boost = ((f32::EPSILON + sum[0]) / (f32::EPSILON + sum[1])).sqrt().min(1.584_893_2);
                for m in lo..hi {
                    gain[e][m] *= gain_boost;
                    q_m[e][m] *= gain_boost;
                    s_m[e][m] *= gain_boost;
                }
            }
        }

        // ---- assembling the high band (4.6.18.7.6)
        const H_SMOOTH: [f32; 5] = [0.333_333_34, 0.301_502_83, 0.218_169_5, 0.115_163_83, 0.031_830_5];
        let h_sl = if f.smoothing_mode { 0 } else { 4 };
        let (g_temp, q_temp) = (&mut self.g_temp, &mut self.q_temp);
        if f.reset {
            for i in 0..h_sl {
                g_temp[first + i][..m_max].copy_from_slice(&gain[0][..m_max]);
                q_temp[first + i][..m_max].copy_from_slice(&q_m[0][..m_max]);
            }
        } else if h_sl != 0 {
            let old = 2 * c.t_env_num_env_old as usize;
            for i in 0..4 {
                if old + i < 42 {
                    g_temp[first + i] = g_temp[old + i];
                    q_temp[first + i] = q_temp[old + i];
                }
            }
        }
        for e in 0..num_env {
            for i in 2 * c.t_env[e] as usize..(2 * c.t_env[e + 1] as usize).min(38) {
                g_temp[h_sl + i][..m_max].copy_from_slice(&gain[e][..m_max]);
                q_temp[h_sl + i][..m_max].copy_from_slice(&q_m[e][..m_max]);
            }
        }
        let mut indexnoise = c.indexnoise;
        let mut indexsine = c.indexsine;
        let odd_sign = if kx & 1 != 0 { -1.0f32 } else { 1.0 };
        for e in 0..num_env {
            let transient = e as i32 == c.e_a[0] as i32 || e as i32 == c.e_a[1] as i32;
            for i in 2 * c.t_env[e] as usize..(2 * c.t_env[e + 1] as usize).min(38) {
                let mut g_filt = [0.0f32; MAX_M];
                let mut q_filt = [0.0f32; MAX_M];
                if h_sl != 0 && !transient {
                    for (j, &h) in H_SMOOTH.iter().enumerate() {
                        let (gt, qt) = (&g_temp[i + h_sl - j], &q_temp[i + h_sl - j]);
                        for m in 0..MAX_M {
                            g_filt[m] += gt[m] * h;
                            q_filt[m] += qt[m] * h;
                        }
                    }
                } else {
                    g_filt = g_temp[i + h_sl];
                    q_filt = q_temp[i];
                }
                let (xr, xi) = (&xh_re[i + T_HFADJ], &xh_im[i + T_HFADJ]);
                let (yr, yi) = (&mut self.y_re[i][kx..kx + m_max], &mut self.y_im[i][kx..kx + m_max]);
                for m in 0..m_max {
                    yr[m] = xr[m] * g_filt[m];
                    yi[m] = xi[m] * g_filt[m];
                }
                // sinusoid phase: 1, i, -1, -i; the imaginary part alternates over the bands
                let (sin_re, sin_im) = match indexsine {
                    0 => (1.0, 0.0),
                    1 => (0.0, odd_sign),
                    2 => (-1.0, 0.0),
                    _ => (0.0, -odd_sign),
                };
                let s = &s_m[e];
                for m in 0..m_max {
                    let alt = if m & 1 != 0 { -sin_im } else { sin_im };
                    if s[m] != 0.0 {
                        yr[m] += s[m] * sin_re;
                        yi[m] += s[m] * alt;
                    } else if !transient {
                        let v = NOISE_TABLE[(indexnoise + m + 1) & 0x1ff];
                        yr[m] += q_filt[m] * v[0];
                        yi[m] += q_filt[m] * v[1];
                    }
                }
                indexnoise = (indexnoise + m_max) & 0x1ff;
                indexsine = (indexsine + 1) & 3;
            }
        }
    }

    /// Process one core frame up to the QMF domain signal `self.x`.
    fn subbands(&mut self, f: &SbrFrame, c: &ChanFrame, core: &[f32], dsp: &mut Dsp, hf: &mut HfScratch) {
        self.analysis(core, dsp);
        let (kx0, kx1) = (f.kx[0].min(32), f.kx[1].min(32));
        // bands the previous frame did not treat as low band have no history
        if kx0 < kx1 {
            for l in 0..T_HFGEN {
                self.w_re[l][kx0..kx1].fill(0.0);
                self.w_im[l][kx0..kx1].fill(0.0);
            }
        }
        let i_temp = (2 * c.t_env_num_env_old as usize).saturating_sub(SLOTS).min(6);
        let active = f.start && c.num_env > 0;
        let first = if active { (2 * c.t_env[0] as usize).min(SLOTS) } else { SLOTS };
        // slots of the high band nothing writes in this frame are silent
        for i in i_temp.min(first)..first {
            self.y_re[i] = [0.0; 64];
            self.y_im[i] = [0.0; 64];
        }
        if active {
            self.high_band(f, c, hf);
        }
        for i in 0..SLOTS {
            let (xr, xi) = (&mut self.x.re[i], &mut self.x.im[i]);
            let (kx, m, yr, yi) = if i < i_temp {
                (kx0, f.m[0], &self.y_tail_re[i], &self.y_tail_im[i])
            } else {
                (kx1, f.m[1], &self.y_re[i], &self.y_im[i])
            };
            let top = (kx + m).min(64);
            xr[..kx].copy_from_slice(&self.w_re[i + T_HFADJ][..kx]);
            xi[..kx].copy_from_slice(&self.w_im[i + T_HFADJ][..kx]);
            xr[kx..top].copy_from_slice(&yr[kx..top]);
            xi[kx..top].copy_from_slice(&yi[kx..top]);
            xr[top..].fill(0.0);
            xi[top..].fill(0.0);
        }
        for i in 0..6 {
            self.y_tail_re[i] = self.y_re[SLOTS + i];
            self.y_tail_im[i] = self.y_im[SLOTS + i];
            self.y_re[SLOTS + i] = [0.0; 64];
            self.y_im[SLOTS + i] = [0.0; 64];
        }
    }
}

/// Per-frame work arrays of the envelope adjuster.
struct HfScratch {
    xh_re: Vec<[f32; MAX_M]>,
    xh_im: Vec<[f32; MAX_M]>,
    e_orig: [[f32; MAX_M]; MAX_ENV],
    q_mapped: [[f32; MAX_M]; MAX_ENV],
    e_curr: [[f32; MAX_M]; MAX_ENV],
    gain: [[f32; MAX_M]; MAX_ENV],
    q_m: [[f32; MAX_M]; MAX_ENV],
    s_m: [[f32; MAX_M]; MAX_ENV],
    s_index: [[bool; MAX_M]; MAX_ENV],
    s_mapped: [[bool; MAX_M]; MAX_ENV],
}

/// Signal state of one SBR element.
pub(crate) struct SbrSynth {
    dsp: Dsp,
    hf: Box<HfScratch>,
    ch: [Channel; 2],
    ps: Option<Box<PsSynth>>,
}

impl SbrSynth {
    pub(crate) fn new() -> SbrSynth {
        SbrSynth {
            dsp: Dsp::new(),
            hf: Box::new(HfScratch {
                xh_re: vec![[0.0; MAX_M]; 40],
                xh_im: vec![[0.0; MAX_M]; 40],
                e_orig: [[0.0; MAX_M]; MAX_ENV],
                q_mapped: [[0.0; MAX_M]; MAX_ENV],
                e_curr: [[0.0; MAX_M]; MAX_ENV],
                gain: [[0.0; MAX_M]; MAX_ENV],
                q_m: [[0.0; MAX_M]; MAX_ENV],
                s_m: [[0.0; MAX_M]; MAX_ENV],
                s_index: [[false; MAX_M]; MAX_ENV],
                s_mapped: [[false; MAX_M]; MAX_ENV],
            }),
            ch: [Channel::new(), Channel::new()],
            ps: None,
        }
    }

    /// Render one frame of a single channel: 1024 core samples in, 2048 out.
    pub(crate) fn mono(&mut self, f: &SbrFrame, core: &[f32], out: &mut [f32]) {
        self.ch[0].subbands(f, &f.ch[0], core, &mut self.dsp, &mut self.hf);
        self.ch[0].synthesis(out, &mut self.dsp);
    }

    /// Render one frame of a channel pair.
    pub(crate) fn pair(&mut self, f: &SbrFrame, core: [&[f32]; 2], out: [&mut [f32]; 2]) {
        for (c, (core, out)) in core.into_iter().zip(out).enumerate() {
            self.ch[c].subbands(f, &f.ch[c], core, &mut self.dsp, &mut self.hf);
            self.ch[c].synthesis(out, &mut self.dsp);
        }
    }

    /// Render one frame of a mono channel as stereo: with the frame's parametric stereo
    /// parameters, or the same signal on both channels when it has none.
    pub(crate) fn mono_to_stereo(&mut self, f: &SbrFrame, core: &[f32], out: [&mut [f32]; 2]) {
        let [a, b] = &mut self.ch;
        a.subbands(f, &f.ch[0], core, &mut self.dsp, &mut self.hf);
        match &f.ps {
            Some(ps) => {
                let low = low_bands(a, f);
                let synth = self.ps.get_or_insert_with(|| Box::new(PsSynth::new()));
                synth.apply(ps, &low, &mut a.x, &mut b.x, f.kx[1] + f.m[1]);
            }
            None => {
                b.x.re = a.x.re;
                b.x.im = a.x.im;
            }
        }
        let [out_a, out_b] = out;
        a.synthesis(out_a, &mut self.dsp);
        b.synthesis(out_b, &mut self.dsp);
    }

    /// The first part of [`SbrSynth::mono_to_stereo`]: everything up to the subband
    /// samples of the mono signal; [`StereoBack::finish`] makes the two channels of
    /// them. The split is where the state changes its nature: up to here a few frames
    /// of priming restore it, while the parametric stereo tool after it has recursive
    /// filters that only an uninterrupted run keeps.
    pub(crate) fn mono_to_stereo_front(&mut self, f: &SbrFrame, core: &[f32]) -> StereoJob {
        let a = &mut self.ch[0];
        a.subbands(f, &f.ch[0], core, &mut self.dsp, &mut self.hf);
        let low = f.ps.as_ref().map(|_| Box::new(low_bands(a, f)));
        // `subbands` writes all of `x` for every frame
        let x = std::mem::replace(&mut a.x, QmfFrame::new());
        StereoJob { x, low, ps: f.ps.clone(), top: f.kx[1] + f.m[1] }
    }
}

/// QMF bands 0..5 of the mono signal over the frame and the 6 slots after it.
fn low_bands(a: &Channel, f: &SbrFrame) -> [[[f32; 2]; SLOTS + 6]; 5] {
    let kx1 = f.kx[1].min(32);
    let mut low = [[[0.0f32; 2]; SLOTS + 6]; 5];
    for (k, band) in low.iter_mut().enumerate() {
        for (n, v) in band.iter_mut().enumerate() {
            *v = if n < SLOTS {
                [a.x.re[n][k], a.x.im[n][k]]
            } else if k < kx1 {
                [a.w_re[n + T_HFADJ][k], a.w_im[n + T_HFADJ][k]]
            } else {
                [0.0; 2]
            };
        }
    }
    low
}

/// A frame of a mono channel on its way to stereo: the subband samples of the mono
/// signal and what the parametric stereo tool needs besides.
pub(crate) struct StereoJob {
    x: Box<QmfFrame>,
    /// With `ps`: [`low_bands`].
    low: Option<Box<[[[f32; 2]; SLOTS + 6]; 5]>>,
    /// The frame's parameters; without them both channels get the mono signal.
    ps: Option<Box<PsFrame>>,
    top: usize,
}

/// The subband samples of the two channels of a frame.
struct StereoFrame {
    a: Box<QmfFrame>,
    /// `None`: the same as the first channel, now and in all frames before.
    b: Option<Box<QmfFrame>>,
}

/// The samples of the two channels of a frame.
pub(crate) type StereoOut = [Vec<f32>; 2];

/// The second part of [`SbrSynth::mono_to_stereo`]: the parametric stereo tool and the
/// synthesis filterbanks of the two channels. One per stream, fed in stream order.
///
/// Only the tool has to see the frames one after the other. The filterbanks reach back
/// less than a frame, so that groups of frames can go through them concurrently, each
/// primed with the frame before it.
pub(crate) struct StereoBack {
    dsp: Dsp,
    syn: [Synthesis; 2],
    ps: Option<Box<PsSynth>>,
    /// The last frame.
    last: Option<StereoFrame>,
    /// `syn` is not in the state after `last`.
    stale: bool,
    /// Both channels have had the same signal so far.
    twin: bool,
}

/// Frames per task of [`StereoBack::finish_all`].
const STEREO_GROUP: usize = 16;

impl StereoBack {
    pub(crate) fn new() -> StereoBack {
        StereoBack {
            dsp: Dsp::new(),
            syn: [Synthesis::new(), Synthesis::new()],
            ps: None,
            last: None,
            stale: false,
            twin: true,
        }
    }

    /// The parametric stereo tool.
    fn upmix(&mut self, job: StereoJob) -> StereoFrame {
        let mut a = job.x;
        let b = match (&job.ps, &job.low) {
            (Some(ps), Some(low)) => {
                self.twin = false;
                let mut b = QmfFrame::new();
                let synth = self.ps.get_or_insert_with(|| Box::new(PsSynth::new()));
                synth.apply(ps, low, &mut a, &mut b, job.top);
                Some(b)
            }
            _ if self.twin => None,
            _ => Some(Box::new(QmfFrame { re: a.re, im: a.im })),
        };
        StereoFrame { a, b }
    }

    /// Two channels of 2048 samples from one frame.
    pub(crate) fn finish(&mut self, job: StereoJob, out: &mut StereoOut) {
        let was_twin = self.twin;
        let frame = self.upmix(job);
        let [syn_a, syn_b] = &mut self.syn;
        if let Some(last) = &self.last {
            if self.stale {
                syn_a.prime(&last.a, &mut self.dsp);
            }
            if frame.b.is_some() && (self.stale || was_twin) {
                syn_b.prime(last.b.as_ref().unwrap_or(&last.a), &mut self.dsp);
            }
        }
        self.stale = false;
        let [out_a, out_b] = out;
        syn_a.run(&frame.a, out_a, &mut self.dsp);
        match &frame.b {
            Some(b) => syn_b.run(b, out_b, &mut self.dsp),
            None => out_b.copy_from_slice(out_a),
        }
        self.last = Some(frame);
    }

    /// [`StereoBack::finish`] for many frames, on all cores.
    pub(crate) fn finish_all(&mut self, jobs: Vec<StereoJob>) -> Vec<StereoOut> {
        let mut out: Vec<StereoOut> = Vec::new();
        out.resize_with(jobs.len(), Default::default);
        let mut jobs = jobs.into_iter();
        rayon::in_place_scope(|s| {
            for out in out.chunks_mut(STEREO_GROUP) {
                let last = self.last.take();
                let frames: Vec<StereoFrame> = jobs.by_ref().take(out.len()).map(|j| self.upmix(j)).collect();
                self.last = frames.last().map(StereoFrame::copy);
                s.spawn(move |_| synthesize_group(last, &frames, out));
            }
        });
        self.stale = true;
        out
    }
}

impl StereoFrame {
    fn copy(&self) -> StereoFrame {
        let copy = |x: &QmfFrame| Box::new(QmfFrame { re: x.re, im: x.im });
        StereoFrame { a: copy(&self.a), b: self.b.as_deref().map(copy) }
    }
}

/// The filterbanks over consecutive frames that follow the frame `last`.
fn synthesize_group(last: Option<StereoFrame>, frames: &[StereoFrame], out: &mut [StereoOut]) {
    let mut dsp = Dsp::new();
    let mut syn = Synthesis::new();
    if let Some(last) = &last {
        syn.prime(&last.a, &mut dsp);
    }
    for (f, o) in frames.iter().zip(out.iter_mut()) {
        o[0] = vec![0.0; 64 * SLOTS];
        syn.run(&f.a, &mut o[0], &mut dsp);
    }
    // the second channel, from the first frame on in which it is one of its own
    let mut before = last.as_ref();
    let mut syn: Option<Synthesis> = None;
    for (f, o) in frames.iter().zip(out.iter_mut()) {
        let Some(b) = &f.b else {
            o[1] = o[0].clone();
            before = Some(f);
            continue;
        };
        let syn = syn.get_or_insert_with(|| {
            let mut syn = Synthesis::new();
            if let Some(p) = before {
                syn.prime(p.b.as_ref().unwrap_or(&p.a), &mut dsp);
            }
            syn
        });
        o[1] = vec![0.0; 64 * SLOTS];
        syn.run(b, &mut o[1], &mut dsp);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sbr::SbrBits;

    fn noise(n: usize, mut seed: u32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 8) as f32 / (1 << 24) as f32 - 0.5
            })
            .collect()
    }

    #[test]
    fn analysis_matches_the_definition() {
        // X[k] = Σ u[n] · 2 · exp(iπ/64 · (k + ½)(2n − ½)), u folded from x[n] · c[2n]
        let mut ch = Channel::new();
        let mut dsp = Dsp { fft: Fft::new(32), dct: Mdct::new(64), work: [[0.0; 64]; 6] };
        let frames = [noise(CORE, 1), noise(CORE, 2)];
        ch.analysis(&frames[0], &mut dsp);
        ch.analysis(&frames[1], &mut dsp);
        let all: Vec<f64> = frames.iter().flatten().map(|&v| v as f64).collect();
        for slot in [0usize, 5, 31] {
            // newest sample of the slot in the concatenated signal
            let newest = CORE + 32 * slot + 31;
            let mut u = [0.0f64; 64];
            for n in 0..320 {
                u[n % 64] += all[newest - n] * QMF_WINDOW[2 * n] as f64;
            }
            for k in 0..32 {
                let (mut re, mut im) = (0.0f64, 0.0f64);
                for (n, &v) in u.iter().enumerate() {
                    let a = PI / 64.0 * (k as f64 + 0.5) * (2.0 * n as f64 - 0.5);
                    re += v * 2.0 * a.cos();
                    im += v * 2.0 * a.sin();
                }
                let (got_re, got_im) = (ch.w_re[T_HFGEN + slot][k] as f64, ch.w_im[T_HFGEN + slot][k] as f64);
                assert!((got_re - re * 32768.0).abs() < 0.05, "slot {slot} band {k}: {got_re} vs {}", re * 32768.0);
                assert!((got_im - im * 32768.0).abs() < 0.05, "slot {slot} band {k}: {got_im} vs {}", im * 32768.0);
            }
        }
    }

    #[test]
    fn synthesis_matches_the_definition() {
        let mut ch = Channel::new();
        let mut dsp = Dsp { fft: Fft::new(32), dct: Mdct::new(64), work: [[0.0; 64]; 6] };
        let vals = noise(2 * 64 * SLOTS, 7);
        for n in 0..SLOTS {
            for k in 0..64 {
                ch.x.re[n][k] = vals[128 * n + 2 * k] * 1000.0;
                ch.x.im[n][k] = vals[128 * n + 2 * k + 1] * 1000.0;
            }
        }
        let mut out = vec![0.0f32; 2048];
        ch.synthesis(&mut out, &mut dsp);
        // direct form of 4.6.18.4.2
        let mut v = vec![0.0f64; 1280];
        for slot in 0..SLOTS {
            v.copy_within(0..1152, 128);
            for n in 0..128 {
                let mut acc = 0.0f64;
                for k in 0..64 {
                    let a = PI / 128.0 * (k as f64 + 0.5) * (2.0 * n as f64 - 255.0);
                    acc += ch.x.re[slot][k] as f64 * a.cos() - ch.x.im[slot][k] as f64 * a.sin();
                }
                v[n] = acc / 64.0;
            }
            for k in 0..64 {
                let mut acc = 0.0f64;
                for n in 0..5 {
                    acc += v[256 * n + k] * QMF_WINDOW[128 * n + k] as f64;
                    acc += v[256 * n + 192 + k] * QMF_WINDOW[128 * n + 64 + k] as f64;
                }
                let got = out[64 * slot + k] as f64 * 32768.0;
                assert!((got - acc).abs() < 0.02, "slot {slot} k {k}: {got} vs {acc}");
            }
        }
    }

    #[test]
    fn upsampling_reconstructs_the_core_signal() {
        // Without SBR data the tool is a 2x interpolator; a band-limited tone comes
        // back at twice the rate, delayed by the filterbanks and the 6 slot offset.
        let mut synth = SbrSynth::new();
        let mut bits = SbrBits::new(48000);
        let total = 8 * CORE;
        let tone: Vec<f32> = (0..total).map(|i| 0.4 * (2.0 * PI * 1000.0 * i as f64 / 24000.0).sin() as f32).collect();
        let mut out = vec![0.0f32; 2 * total];
        for (i, core) in tone.chunks(CORE).enumerate() {
            let f = bits.frame(crate::sbr::ID_SCE, false);
            assert!(!f.start);
            synth.mono(&f, core, &mut out[2048 * i..2048 * (i + 1)]);
        }
        let mut best = (0usize, f64::MAX);
        for delay in 900..1030 {
            let err: f64 = (4096..12000)
                .map(|n| {
                    let want = 0.4 * (2.0 * PI * 1000.0 * (n - delay) as f64 / 48000.0).sin();
                    (out[n] as f64 - want).powi(2)
                })
                .sum();
            if err < best.1 {
                best = (delay, err);
            }
        }
        let snr = 10.0 * ((12000 - 4096) as f64 * 0.08 / best.1).log10();
        assert_eq!(best.0, 962, "delay");
        // the filterbank pair is only nearly perfectly reconstructing
        assert!(snr > 50.0, "SNR {snr:.1} dB");
    }
}
