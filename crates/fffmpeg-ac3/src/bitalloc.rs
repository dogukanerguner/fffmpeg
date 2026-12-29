//! Parametric bit allocation (clause 6.2), in the three stages the decoder re-runs
//! separately: PSD integration, masking curve, bit allocation pointers.
use crate::tables::{BANDS, BAND_START, BIN_TO_BAND, HEARING_THRESHOLD, LOG_ADD};

/// Parameters shared by all channels of a block.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct BitAllocParams {
    pub slow_decay: i32,
    pub fast_decay: i32,
    pub slow_gain: i32,
    pub db_per_bit: i32,
    pub floor: i32,
    /// Sample rate code used for the hearing threshold.
    pub sr_code: usize,
}

/// Delta bit allocation of one channel.
#[derive(Clone, Copy, Default, Debug)]
pub struct Dba {
    /// Table 4.11: 0 = reuse, 1 = new, 2 = none.
    pub mode: u8,
    pub nsegs: u8,
    pub offsets: [u8; 8],
    pub lengths: [u8; 8],
    pub values: [u8; 8],
}

/// Power spectral density per bin and integrated per band (clauses 6.2.2.2, 6.2.2.3).
#[inline(always)]
pub fn calc_psd(exps: &[u8; 256], start: usize, end: usize, psd: &mut [i16; 256], band_psd: &mut [i16; BANDS]) {
    for bin in start..end {
        psd[bin] = 3072 - ((exps[bin] as i16) << 7);
    }
    let mut bin = start;
    let mut band = BIN_TO_BAND[start] as usize;
    while bin < end {
        let last = (BAND_START[band + 1] as usize).min(end);
        let mut v = psd[bin] as i32;
        bin += 1;
        while bin < last {
            let p = psd[bin] as i32;
            let max = v.max(p);
            let adr = ((v - p).abs() >> 1).min(255) as usize;
            v = max + LOG_ADD[adr] as i32;
            bin += 1;
        }
        band_psd[band] = v as i16;
        band += 1;
    }
}

#[inline]
fn low_comp(a: i32, b0: i32, b1: i32, band: usize) -> i32 {
    if band < 7 {
        if b0 + 256 == b1 {
            384
        } else if b0 > b1 {
            (a - 64).max(0)
        } else {
            a
        }
    } else if band < 20 {
        if b0 + 256 == b1 {
            320
        } else if b0 > b1 {
            (a - 64).max(0)
        } else {
            a
        }
    } else {
        (a - 128).max(0)
    }
}

/// Excitation function, masking curve and delta bit allocation (clauses 6.2.2.4 –
/// 6.2.2.6). `fast_leak` / `slow_leak` are the coupling leak initial values (unused for
/// channels that start at bin 0). Returns `false` for invalid delta segments.
#[allow(clippy::too_many_arguments)]
pub fn calc_mask(
    p: &BitAllocParams,
    band_psd: &[i16; BANDS],
    start: usize,
    end: usize,
    fast_gain: i32,
    is_lfe: bool,
    dba: &Dba,
    mut fast_leak: i32,
    mut slow_leak: i32,
    mask: &mut [i16; BANDS],
) -> bool {
    if end <= start {
        return true;
    }
    let mut excite = [0i32; BANDS];
    let bnd_start = BIN_TO_BAND[start] as usize;
    let bnd_end = BIN_TO_BAND[end - 1] as usize + 1;
    let psd = |b: usize| band_psd[b] as i32;
    let mut begin;
    if bnd_start == 0 {
        let mut lowcomp = 0;
        lowcomp = low_comp(lowcomp, psd(0), psd(1), 0);
        excite[0] = psd(0) - fast_gain - lowcomp;
        lowcomp = low_comp(lowcomp, psd(1), psd(2), 1);
        excite[1] = psd(1) - fast_gain - lowcomp;
        begin = 7;
        for band in 2..7 {
            let not_last_lfe = !(is_lfe && band == 6);
            if not_last_lfe {
                lowcomp = low_comp(lowcomp, psd(band), psd(band + 1), band);
            }
            fast_leak = psd(band) - fast_gain;
            slow_leak = psd(band) - p.slow_gain;
            excite[band] = fast_leak - lowcomp;
            if not_last_lfe && psd(band) <= psd(band + 1) {
                begin = band + 1;
                break;
            }
        }
        let end1 = bnd_end.min(22);
        for band in begin..end1 {
            if !(is_lfe && band == 6) {
                lowcomp = low_comp(lowcomp, psd(band), psd(band + 1), band);
            }
            fast_leak = (fast_leak - p.fast_decay).max(psd(band) - fast_gain);
            slow_leak = (slow_leak - p.slow_decay).max(psd(band) - p.slow_gain);
            excite[band] = (fast_leak - lowcomp).max(slow_leak);
        }
        begin = 22;
    } else {
        begin = bnd_start;
    }
    for band in begin..bnd_end {
        fast_leak = (fast_leak - p.fast_decay).max(psd(band) - fast_gain);
        slow_leak = (slow_leak - p.slow_decay).max(psd(band) - p.slow_gain);
        excite[band] = fast_leak.max(slow_leak);
    }

    let hth = &HEARING_THRESHOLD[p.sr_code];
    for band in bnd_start..bnd_end {
        let mut e = excite[band];
        let tmp = p.db_per_bit - psd(band);
        if tmp > 0 {
            e += tmp >> 2;
        }
        mask[band] = e.max(hth[band] as i32).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
    }

    if dba.mode <= 1 {
        let mut band = bnd_start;
        for seg in 0..dba.nsegs as usize {
            band += dba.offsets[seg] as usize;
            let len = dba.lengths[seg] as usize;
            if band >= BANDS || len > BANDS - band {
                return false;
            }
            let v = dba.values[seg] as i32;
            let delta = if v >= 4 { (v - 3) << 7 } else { (v - 4) << 7 };
            for m in &mut mask[band..band + len] {
                *m = (*m as i32 + delta).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            }
            band += len;
        }
    }
    true
}

/// Bit allocation pointers from the masking curve (clause 6.2.2.7); `tab` is `baptab`
/// or `hebaptab`. `snr_offset` is `(((csnroffst - 15) << 4) + fsnroffst) << 2`.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn calc_bap(
    mask: &[i16; BANDS],
    psd: &[i16; 256],
    start: usize,
    end: usize,
    snr_offset: i32,
    floor: i32,
    tab: &[u8; 64],
    bap: &mut [u8; 256],
) {
    // csnroffst = 0 and fsnroffst = 0: no bits at all.
    if snr_offset == -960 {
        bap[..].fill(0);
        return;
    }
    let mut bin = start;
    let mut band = BIN_TO_BAND[start] as usize;
    while bin < end {
        let last = (BAND_START[band + 1] as usize).min(end);
        let m = ((mask[band] as i32 - snr_offset - floor).max(0) & 0x1fe0) + floor;
        for b in bin..last {
            let address = ((psd[b] as i32 - m) >> 5).clamp(0, 63);
            bap[b] = tab[address as usize];
        }
        bin = last;
        band += 1;
    }
}
