//! Development tool: objective comparison of a decoded signal against its reference.
//!
//! `aaceval <ref.f32> <test.f32> <channels> <delay_samples> [sample_rate] [window]`
//!
//! `window` (a power of two, 2048 by default) is the length of the spectra in samples; the default is
//! 46 ms at 44.1 kHz, but 128 ms at 16 kHz.
//!
//! Prints: SNR, band-limited (<15 kHz) segmental SNR, a noise-to-mask ratio proxy
//! (PEAQ-like Bark-band model, independent of the encoder's own model) and the
//! error level right before detected onsets (pre-echo).
use std::f64::consts::PI;

fn read(path: &str) -> Vec<f32> {
    std::fs::read(path).unwrap().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

fn fft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * PI / len as f64;
        for s in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (wr, wi) = ((ang * k as f64).cos(), (ang * k as f64).sin());
                let (a, b) = (s + k, s + k + len / 2);
                let tr = re[b] * wr - im[b] * wi;
                let ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
        len <<= 1;
    }
}

fn bark(f: f64) -> f64 {
    13.0 * (0.00076 * f).atan() + 3.5 * ((f / 7500.0) * (f / 7500.0)).atan()
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let r = read(&a[1]);
    let t = read(&a[2]);
    let ch: usize = a[3].parse().unwrap();
    let delay: usize = a[4].parse().unwrap();
    let sr: f64 = a.get(5).map_or(44100.0, |s| s.parse().unwrap());
    let n = (r.len() / ch).min((t.len() / ch).saturating_sub(delay));
    #[allow(non_snake_case)]
    let N: usize = a.get(6).map_or(2048, |s| s.parse().unwrap());
    let win: Vec<f64> = (0..N).map(|i| 0.5 - 0.5 * (2.0 * PI * (i as f64 + 0.5) / N as f64).cos()).collect();
    let nbark = bark(sr / 2.0).ceil() as usize;
    let bin_bark: Vec<usize> = (0..N / 2).map(|k| (bark(k as f64 * sr / N as f64) as usize).min(nbark - 1)).collect();
    let lim = ((15000.0 / sr) * N as f64) as usize;
    let (mut se, mut ne) = (0.0f64, 0.0f64);
    let (mut seg_sum, mut seg_n) = (0.0f64, 0usize);
    let (mut nmr_sum, mut nmr_n, mut nmr_bad, mut nmr_bands) = (0.0f64, 0usize, 0usize, 0usize);
    let (mut pre_err, mut pre_n) = (0.0f64, 0usize);
    let mut worst_nmr = f64::MIN;
    for c in 0..ch {
        let x: Vec<f64> = (0..n).map(|i| r[i * ch + c] as f64).collect();
        let y: Vec<f64> = (0..n).map(|i| t[(i + delay) * ch + c] as f64).collect();
        for i in 0..n {
            se += x[i] * x[i];
            ne += (x[i] - y[i]) * (x[i] - y[i]);
        }
        let mut pos = 0;
        while pos + N <= n {
            let mut xr: Vec<f64> = (0..N).map(|i| x[pos + i] * win[i]).collect();
            let mut xi = vec![0.0; N];
            let mut er: Vec<f64> = (0..N).map(|i| (x[pos + i] - y[pos + i]) * win[i]).collect();
            let mut ei = vec![0.0; N];
            fft(&mut xr, &mut xi);
            fft(&mut er, &mut ei);
            let mut sb = vec![0.0f64; nbark];
            let mut nb = vec![0.0f64; nbark];
            let (mut s15, mut n15) = (0.0, 0.0);
            for k in 1..N / 2 {
                let ps = xr[k] * xr[k] + xi[k] * xi[k];
                let pn = er[k] * er[k] + ei[k] * ei[k];
                sb[bin_bark[k]] += ps;
                nb[bin_bark[k]] += pn;
                if k < lim {
                    s15 += ps;
                    n15 += pn;
                }
            }
            if s15 > 1e-3 {
                seg_sum += (10.0 * (s15 / n15.max(1e-12)).log10()).clamp(-10.0, 80.0);
                seg_n += 1;
            }
            // spreading: +27 dB/Bark towards lower bands, -10 dB/Bark upwards
            let mut mask = sb.clone();
            for b in 1..nbark {
                mask[b] = mask[b].max(mask[b - 1] * 10f64.powf(-1.0));
            }
            for b in (0..nbark - 1).rev() {
                mask[b] = mask[b].max(mask[b + 1] * 10f64.powf(-2.7));
            }
            let mut fr = 0.0;
            let mut cnt = 0;
            for b in 0..nbark {
                let off_db = if b <= 12 { 3.0 } else { 0.25 * b as f64 };
                // absolute floor: -90 dBFS-ish per band (window energy scale)
                let m = mask[b] * 10f64.powf(-off_db / 10.0) + 1e-6;
                if sb[b] > 1e-4 {
                    let ratio = nb[b] / m;
                    fr += ratio;
                    cnt += 1;
                    nmr_bands += 1;
                    if ratio > 1.0 {
                        nmr_bad += 1;
                    }
                }
            }
            if cnt > 0 {
                let v = fr / cnt as f64;
                nmr_sum += v;
                nmr_n += 1;
                worst_nmr = worst_nmr.max(10.0 * v.log10());
            }
            pos += N / 2;
        }
        // onsets: 5 ms energy jumps of more than 20 dB
        let h = (sr * 0.005) as usize;
        let mut i = h;
        while i + h <= n {
            let e0: f64 = x[i - h..i].iter().map(|v| v * v).sum::<f64>() + 1e-9;
            let e1: f64 = x[i..i + h].iter().map(|v| v * v).sum();
            if e1 > 100.0 * e0 && e1 / h as f64 > 1e-4 {
                pre_err += (i - h..i).map(|j| (x[j] - y[j]) * (x[j] - y[j])).sum::<f64>() / h as f64;
                pre_n += 1;
                i += 4 * h;
            } else {
                i += h;
            }
        }
    }
    println!(
        "snr {:6.2} dB | segsnr<15k {:6.2} dB | nmr {:6.2} dB (worst frame {:6.2}, bands above mask {:5.2}%) | pre-echo err {:7.2} dBFS ({} onsets)",
        10.0 * (se / ne.max(1e-20)).log10(),
        seg_sum / seg_n.max(1) as f64,
        10.0 * (nmr_sum / nmr_n.max(1) as f64).log10(),
        worst_nmr,
        100.0 * nmr_bad as f64 / nmr_bands.max(1) as f64,
        if pre_n > 0 { 10.0 * (pre_err / pre_n as f64).log10() } else { f64::NAN },
        pre_n
    );
}
