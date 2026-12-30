//! Psychoacoustic model.
//!
//! A compact MDCT-domain model in the spirit of the public 3GPP TS 26.403
//! description: per scalefactor band energies are turned into masking thresholds
//! by a signal-to-mask ratio, spread over neighbouring bands
//! on the Bark scale, floored by the absolute threshold of hearing and limited
//! against the previous block (pre-echo control).

/// Maximum number of scalefactor bands of one window.
pub const MAX_SFB: usize = 52;

/// Signal-to-mask ratio applied to the band energy before spreading. A tonality
/// dependent ratio (less for noise-like bands) was evaluated and measured worse in
/// SNR and in an independent noise-to-mask estimate, so one conservative value is used.
const SMR_DB: f32 = 29.0;
/// Pre-echo control: a threshold may grow at most by this factor per block.
const RPELEV: f32 = 2.0;
/// ... and is never pushed below this fraction of its own value.
const RPMIN: f32 = 0.01;
/// Level (dB SPL) assigned to a full-scale sine; positions the hearing threshold.
const FULL_SCALE_SPL: f32 = 100.0;
/// The hearing threshold formula explodes towards 20 kHz; it is capped here so that
/// high frequency content is still coded when the bit rate allows.
const ATH_CAP_SPL: f32 = 40.0;
/// Below 22 kHz the hearing threshold is taken this much lower: noise that it alone would hide is
/// heard as soon as somebody turns up the volume, and there are bits enough to avoid it.
const LOW_RATE_ATH_DB: f32 = 40.0;
/// Post-echo control: a threshold may be this many times that of the next block ...
const POST_ELEV: f32 = 2.0;
/// ... and is never pushed below this fraction of its own value.
const POST_MIN: f32 = 0.01;

fn bark(f: f32) -> f32 {
    13.0 * (0.00076 * f).atan() + 3.5 * ((f / 7500.0) * (f / 7500.0)).atan()
}

/// Absolute threshold of hearing in dB SPL (Terhardt).
fn ath_db(f: f32) -> f32 {
    let k = (f.max(20.0)) / 1000.0;
    3.64 * k.powf(-0.8) - 6.5 * (-0.6 * (k - 3.3) * (k - 3.3)).exp() + 0.001 * k.powi(4)
}

/// Static per-band data for one window length.
pub struct PsyTable {
    pub off: &'static [u16],
    /// Spreading factor from band `b-1` up into band `b`.
    mask_hi: Vec<f32>,
    /// Spreading factor from band `b+1` down into band `b`.
    mask_lo: Vec<f32>,
    /// Factor on the masking threshold where the bands do not all get the same signal-to-mask
    /// ratio. A decibel less noise costs a wide critical band many times the bits it costs a
    /// narrow one, so the least noise above the mask on the whole is had with thresholds in
    /// proportion to the lines per Bark.
    share: Option<Vec<f32>>,
    /// Threshold in quiet as band energy.
    ath: Vec<f32>,
}

impl PsyTable {
    /// `m` = number of MDCT coefficients of the window (1024 or 128).
    /// `low_rate`: with the thresholds for sample rates below 22 kHz.
    pub fn new(off: &'static [u16], sample_rate: u32, m: usize, low_rate: bool) -> PsyTable {
        let nb = off.len() - 1;
        let hz_per_line = sample_rate as f32 / (2.0 * m as f32);
        let centre: Vec<f32> = (0..nb).map(|b| bark((off[b] + off[b + 1]) as f32 * 0.5 * hz_per_line)).collect();
        let (lo_db, hi_db) = if m >= 1024 { (30.0, 15.0) } else { (20.0, 15.0) };
        let mut mask_hi = vec![0.0; nb];
        let mut mask_lo = vec![0.0; nb];
        for b in 0..nb {
            if b > 0 {
                mask_hi[b] = 10f32.powf(-hi_db * (centre[b] - centre[b - 1]) / 10.0);
            }
            if b + 1 < nb {
                mask_lo[b] = 10f32.powf(-lo_db * (centre[b + 1] - centre[b]) / 10.0);
            }
        }
        // A sine of amplitude A (16-bit scale) has power A²/2; band energy of a
        // component of power P is 2·m²·P with the forward transform scaling used here.
        let fs_power = 32768.0f32 * 32768.0 / 2.0;
        let ath = (0..nb)
            .map(|b| {
                let mut db = f32::MAX;
                let lines = (off[b + 1] - off[b]) as usize;
                for i in 0..=lines {
                    db = db.min(ath_db((off[b] as f32 + i as f32) * hz_per_line));
                }
                let lower = if low_rate { LOW_RATE_ATH_DB } else { 0.0 };
                let p = fs_power * 10f32.powf((db.min(ATH_CAP_SPL) - FULL_SCALE_SPL - lower) / 10.0);
                2.0 * (m * m) as f32 * p
            })
            .collect();
        // (1 at 1 kHz)
        let lines_per_bark = |f: f32| 10.0 / (hz_per_line * (bark(f + 5.0) - bark(f - 5.0)));
        let share = low_rate.then(|| {
            let middle = |b: usize| (off[b] + off[b + 1]) as f32 * 0.5 * hz_per_line;
            (0..nb).map(|b| lines_per_bark(middle(b)) / lines_per_bark(1000.0)).collect()
        });
        PsyTable { off, mask_hi, mask_lo, share, ath }
    }
}

/// Inter-block state of one channel.
#[derive(Clone)]
pub struct PsyState {
    prev_long: [f32; MAX_SFB],
    prev_long_valid: bool,
    prev_short: [f32; 16],
    prev_short_valid: bool,
}

impl Default for PsyState {
    fn default() -> Self {
        PsyState { prev_long: [0.0; MAX_SFB], prev_long_valid: false, prev_short: [0.0; 16], prev_short_valid: false }
    }
}

/// Energy and masking threshold of the first `nb` bands of one window.
fn window_thresholds(tab: &PsyTable, coef: &[f32], nb: usize, en: &mut [f32], thr: &mut [f32]) {
    let smr = 10f32.powf(-SMR_DB / 10.0);
    for b in 0..nb {
        let band = &coef[tab.off[b] as usize..tab.off[b + 1] as usize];
        let mut e = 0.0f32;
        for &x in band {
            e += x * x;
        }
        en[b] = e;
        thr[b] = e * smr;
    }
    // spreading: upwards then downwards
    for b in 1..nb {
        let s = thr[b - 1] * tab.mask_hi[b];
        if s > thr[b] {
            thr[b] = s;
        }
    }
    for b in (0..nb.saturating_sub(1)).rev() {
        let s = thr[b + 1] * tab.mask_lo[b];
        if s > thr[b] {
            thr[b] = s;
        }
    }
    if let Some(share) = &tab.share {
        for (t, s) in thr[..nb].iter_mut().zip(share) {
            *t *= s;
        }
    }
    for b in 0..nb {
        if thr[b] < tab.ath[b] {
            thr[b] = tab.ath[b];
        }
    }
}

/// Analyse a long block. `coef` holds 1024 coefficients.
pub fn psy_long(tab: &PsyTable, st: &mut PsyState, coef: &[f32], nb: usize, en: &mut [f32], thr: &mut [f32]) {
    window_thresholds(tab, coef, nb, en, thr);
    if st.prev_long_valid {
        for b in 0..nb {
            let cur = thr[b];
            let limited = cur.min(RPELEV * st.prev_long[b]).max(RPMIN * cur).max(tab.ath[b]);
            st.prev_long[b] = cur;
            thr[b] = limited;
        }
    } else {
        st.prev_long[..nb].copy_from_slice(&thr[..nb]);
    }
    st.prev_long_valid = true;
    st.prev_short_valid = false;
}

/// Post-echo control: the noise in a sound that ends is heard in the silence after it, so the
/// thresholds are held near those of the block that follows, with the coefficients `next`.
pub fn limit_by_next(tab: &PsyTable, next: &[f32], nb: usize, thr: &mut [f32]) {
    let (mut en, mut after) = ([0.0; MAX_SFB], [0.0; MAX_SFB]);
    window_thresholds(tab, next, nb, &mut en, &mut after);
    for b in 0..nb {
        thr[b] = thr[b].min(POST_ELEV * after[b]).max(POST_MIN * thr[b]).max(tab.ath[b]);
    }
}

/// Analyse an eight-short block. `coef` holds 8 × 128 coefficients window after window.
pub fn psy_short(
    tab: &PsyTable,
    st: &mut PsyState,
    coef: &[f32],
    nb: usize,
    en: &mut [[f32; 16]; 8],
    thr: &mut [[f32; 16]; 8],
) {
    for w in 0..8 {
        window_thresholds(tab, &coef[w * 128..(w + 1) * 128], nb, &mut en[w], &mut thr[w]);
        if st.prev_short_valid {
            for b in 0..nb {
                let cur = thr[w][b];
                let limited = cur.min(RPELEV * st.prev_short[b]).max(RPMIN * cur).max(tab.ath[b]);
                st.prev_short[b] = cur;
                thr[w][b] = limited;
            }
        } else {
            st.prev_short[..nb].copy_from_slice(&thr[w][..nb]);
        }
        st.prev_short_valid = true;
    }
    st.prev_long_valid = false;
}
