//! `atempo`: time-stretching without pitch change (WSOLA).
//!
//! # Algorithm
//!
//! Waveform-similarity overlap-add with long flat segments: the output is assembled
//! from input segments of `seq` samples taken every `tempo * (seq - overlap)` input
//! samples. Each new segment may slide inside a seek window around its nominal
//! position; the offset that best continues the previous segment (normalised
//! cross-correlation over the overlap, computed on a mono mix so that all channels move
//! together and the stereo image is preserved) is chosen and the two are cross-faded.
//! When the natural continuation of the previous segment already lies inside the seek
//! window it is used as is, so `tempo` near 1 copies long stretches untouched and
//! `tempo=1` is the identity. One stage covers the whole 0.5–100 range.
//!
//! Segment decisions depend only on absolute input positions, so the output does not
//! depend on how the input is cut into frames. The output length is
//! `round(input_len / tempo)`.
use crate::resample::dot;
use crate::util::{audio_frame, audio_inputs, desc, into_f32, planes, Fifo, O};
use fffmpeg_core::{Error, Filter, FilterOutput, Frame, LinkInfo, MediaType, Options, Registry, Result};

/// `dot(t, &x[j..j + t.len()])` for `j` in `0..4`, with the bits of [`dot`], where
/// there is code for it (`false` otherwise): the candidates share the loads of the
/// template, and four sums in flight fill the adders that one leaves idle.
#[inline]
fn corr4(t: &[f32], x: &[f32], out: &mut [f32; 4]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if t.len() % 16 == 0 && x.len() >= t.len() + 3 {
        // SAFETY: the lengths were just checked; AVX only after detection.
        unsafe {
            if std::is_x86_feature_detected!("avx") {
                x86::corr4_avx(t, x, out);
            } else {
                x86::corr4_sse2(t, x, out);
            }
        }
        return true;
    }
    let _ = (t, x, out);
    false
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    //! [`super::corr4`]. Lane `k` of the sixteen accumulators of the dot product lives
    //! in lane `k % W` of vector `k / W`, multiplication and addition are separate
    //! instructions, and the lanes are added in its order: the bits are the same.
    use core::arch::x86_64::*;

    /// `(c0 + c2) + (c1 + c3)`.
    #[inline(always)]
    unsafe fn finish(c: __m128) -> f32 {
        // SAFETY: SSE2 is part of the x86-64 baseline.
        unsafe {
            let t = _mm_add_ps(c, _mm_movehl_ps(c, c));
            _mm_cvtss_f32(_mm_add_ss(t, _mm_shuffle_ps::<1>(t, t)))
        }
    }

    /// # Safety
    /// `t.len() % 16 == 0`, `x.len() >= t.len() + 3`, and the CPU has AVX.
    #[target_feature(enable = "avx")]
    pub(super) unsafe fn corr4_avx(t: &[f32], x: &[f32], out: &mut [f32; 4]) {
        // SAFETY: every load reads eight floats below `t.len()` of `t`, or below
        // `t.len() + 3` of `x`.
        unsafe {
            let (tp, xp) = (t.as_ptr(), x.as_ptr());
            let mut a = [_mm256_setzero_ps(); 8];
            let mut i = 0;
            while i < t.len() {
                let (t0, t1) = (_mm256_loadu_ps(tp.add(i)), _mm256_loadu_ps(tp.add(i + 8)));
                for j in 0..4 {
                    a[2 * j] = _mm256_add_ps(a[2 * j], _mm256_mul_ps(t0, _mm256_loadu_ps(xp.add(i + j))));
                    a[2 * j + 1] = _mm256_add_ps(a[2 * j + 1], _mm256_mul_ps(t1, _mm256_loadu_ps(xp.add(i + j + 8))));
                }
                i += 16;
            }
            for j in 0..4 {
                let b = _mm256_add_ps(a[2 * j], a[2 * j + 1]);
                out[j] = finish(_mm_add_ps(_mm256_castps256_ps128(b), _mm256_extractf128_ps::<1>(b)));
            }
        }
    }

    /// # Safety
    /// `t.len() % 16 == 0` and `x.len() >= t.len() + 3`.
    pub(super) unsafe fn corr4_sse2(t: &[f32], x: &[f32], out: &mut [f32; 4]) {
        // SAFETY: as above with four floats a load; SSE2 is part of the baseline.
        unsafe {
            let (tp, xp) = (t.as_ptr(), x.as_ptr());
            for pair in 0..2 {
                let mut a = [_mm_setzero_ps(); 8];
                let mut i = 0;
                while i < t.len() {
                    for v in 0..4 {
                        let tv = _mm_loadu_ps(tp.add(i + 4 * v));
                        for j in 0..2 {
                            let s = _mm_loadu_ps(xp.add(i + 4 * v + 2 * pair + j));
                            a[4 * j + v] = _mm_add_ps(a[4 * j + v], _mm_mul_ps(tv, s));
                        }
                    }
                    i += 16;
                }
                for j in 0..2 {
                    let b = _mm_add_ps(_mm_add_ps(a[4 * j], a[4 * j + 2]), _mm_add_ps(a[4 * j + 1], a[4 * j + 3]));
                    out[2 * pair + j] = finish(b);
                }
            }
        }
    }
}

struct ATempo {
    tempo: f64,
    rate: u32,
    channels: usize,
    /// Input from absolute position `base` on.
    fifo: Fifo,
    /// Mono mix of the same span, for the similarity search.
    mono: Vec<f32>,
    base: i64,
    total_in: i64,
    eof: bool,
    seq: usize,
    overlap: usize,
    seek: usize,
    /// Step counter and the continuation pointer of the previous segment.
    step: i64,
    cont: i64,
    out_count: i64,
    first_pts: Option<i64>,
    done: bool,
}

fn make_atempo(o: &Options) -> Result<Box<dyn Filter>> {
    let tempo = O(o).num_in(&["tempo"], 1.0, 0.5, 100.0)?;
    Ok(Box::new(ATempo {
        tempo,
        rate: 0,
        channels: 0,
        fifo: Fifo::new(0),
        mono: Vec::new(),
        base: 0,
        total_in: 0,
        eof: false,
        seq: 0,
        overlap: 0,
        seek: 0,
        step: 0,
        cont: 0,
        out_count: 0,
        first_pts: None,
        done: false,
    }))
}

impl ATempo {
    fn set_params(&mut self) {
        let r = self.rate as f64;
        // Longer segments for slow tempi (fewer splices), shorter for fast ones.
        let x = ((self.tempo - 0.5) / 1.5).clamp(0.0, 1.0);
        let seq_ms = 90.0 - 50.0 * x;
        let seek_ms = 26.0 - 10.0 * x;
        let ov_ms = 10.0;
        // overlap is a multiple of 16 so the correlation runs in full SIMD lanes
        self.overlap = (((ov_ms * r / 1000.0) as usize).max(16) / 16) * 16;
        self.seq = ((seq_ms * r / 1000.0) as usize).max(self.overlap * 3);
        self.seek = ((seek_ms * r / 1000.0) as usize).max(8);
    }

    fn append(&mut self, p: &[Vec<f32>]) {
        let n = p.first().map_or(0, |c| c.len());
        self.fifo.push(p);
        let start = self.mono.len();
        self.mono.resize(start + n, 0.0);
        let scale = 1.0 / self.channels.max(1) as f32;
        for c in p {
            for (m, v) in self.mono[start..].iter_mut().zip(c) {
                *m += v * scale;
            }
        }
    }

    fn pad_to(&mut self, abs_end: i64) {
        let have = self.base + self.fifo.len() as i64;
        if abs_end > have {
            let n = (abs_end - have) as usize;
            self.fifo.push_silence(n);
            let l = self.mono.len();
            self.mono.resize(l + n, 0.0);
        }
    }

    /// Best start position in `[lo, hi]` for a segment continuing `mono[cont..cont+ov]`.
    fn search(&self, lo: i64, hi: i64) -> i64 {
        let ov = self.overlap;
        let t = (self.cont - self.base) as usize;
        let template = &self.mono[t..t + ov];
        let l = (lo - self.base) as usize;
        let h = (hi - self.base) as usize;
        let mut energy: f64 = self.mono[l..l + ov].iter().map(|v| (*v as f64) * (*v as f64)).sum();
        let mut best = (f64::NEG_INFINITY, l);
        let mut c = l;
        while c <= h {
            // the correlations of up to four neighbouring candidates at once
            let n = (h + 1 - c).min(4);
            let mut corr = [0.0f32; 4];
            if n == 4 && corr4(template, &self.mono[c..c + ov + 3], &mut corr) {
            } else {
                for (j, v) in corr[..n].iter_mut().enumerate() {
                    *v = dot(template, &self.mono[c + j..c + j + ov]);
                }
            }
            for (j, v) in corr[..n].iter().enumerate() {
                let c = c + j;
                let score = *v as f64 / (energy + 1e-9).sqrt();
                if score > best.0 {
                    best = (score, c);
                }
                let (a, b) = (self.mono[c] as f64, self.mono[c + ov] as f64);
                energy = (energy - a * a + b * b).max(0.0);
            }
            c += n;
        }
        best.1 as i64 + self.base
    }

    fn pump(&mut self, out: &mut FilterOutput) {
        if self.done || self.channels == 0 {
            return;
        }
        let (ov, hop) = (self.overlap, self.seq - self.overlap);
        let half = (self.seek / 2) as i64;
        let target = if self.eof { (self.total_in as f64 / self.tempo).round() as i64 } else { i64::MAX };
        let mut acc: Vec<Vec<f32>> = vec![Vec::new(); self.channels];
        loop {
            if self.out_count >= target {
                self.done = true;
                break;
            }
            let nominal = (self.step as f64 * hop as f64 * self.tempo).round() as i64;
            let lo = (nominal - half).max(0);
            let hi = (nominal + half).max(lo);
            // one extra sample for the sliding energy update
            let need = (self.cont + ov as i64).max(hi + hop as i64 + 1).max(hi + ov as i64 + 1);
            if !self.eof {
                // Wait for the input this step looks at, and never let the output run
                // ahead of the input received so far (keeps the final length exact).
                let after = ((self.out_count + hop as i64) as f64 * self.tempo).ceil() as i64;
                if need > self.total_in || after > self.total_in {
                    break;
                }
            } else if need > self.base + self.fifo.len() as i64 {
                self.pad_to(need);
            }
            let p = if self.cont >= lo && self.cont <= hi { self.cont } else { self.search(lo, hi) };
            let (ci, pi) = ((self.cont - self.base) as usize, (p - self.base) as usize);
            let take = (hop as i64).min(target - self.out_count) as usize;
            for (c, dst) in acc.iter_mut().enumerate() {
                let x = self.fifo.chan(c);
                if p == self.cont {
                    dst.extend_from_slice(&x[pi..pi + take]);
                } else {
                    let k = take.min(ov);
                    let inv = 1.0 / ov as f32;
                    dst.extend((0..k).map(|i| {
                        let w = i as f32 * inv;
                        x[ci + i] + (x[pi + i] - x[ci + i]) * w
                    }));
                    if take > ov {
                        dst.extend_from_slice(&x[pi + ov..pi + take]);
                    }
                }
            }
            self.out_count += take as i64;
            self.cont = p + hop as i64;
            self.step += 1;
            // drop input nothing will look at again
            let next_nominal = (self.step as f64 * hop as f64 * self.tempo).round() as i64;
            let keep = self.cont.min(next_nominal - half).max(self.base).min(self.base + self.fifo.len() as i64);
            let d = (keep - self.base) as usize;
            if d >= 4096 || d == self.fifo.len() {
                self.fifo.discard(d);
                self.mono.drain(..d);
                self.base += d as i64;
            }
        }
        let n = acc[0].len() as i64;
        if n > 0 {
            let pts = self.first_pts.unwrap_or(0) + self.out_count - n;
            out.push((0, audio_frame(acc, self.rate, Some(pts))));
        }
    }
}

impl Filter for ATempo {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Audio]
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let i = audio_inputs(inputs, 1, "atempo")?;
        self.rate = i.sample_rate;
        self.channels = i.channels as usize;
        self.fifo = Fifo::new(self.channels);
        self.set_params();
        Ok(vec![LinkInfo::audio(i.sample_rate, i.channels)])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let a = into_f32(frame)?;
        if a.channels() != self.channels {
            return Err(Error::invalid("atempo: channel count changed"));
        }
        if self.tempo == 1.0 {
            out.push((0, Frame::Audio(a)));
            return Ok(());
        }
        if self.first_pts.is_none() {
            self.first_pts = Some(crate::util::pts_in_samples(&a).unwrap_or(0));
        }
        self.total_in += a.samples() as i64;
        self.append(planes(&a));
        self.pump(out);
        Ok(())
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        if self.tempo != 1.0 && !self.eof {
            self.eof = true;
            self.pump(out);
        }
        Ok(())
    }
}

pub fn register(reg: &mut Registry) {
    reg.add_filter(desc(
        "atempo",
        "Adjust audio tempo (WSOLA time stretch, pitch preserved).",
        "A->A",
        &["tempo"],
        make_atempo,
    ));
}

#[cfg(test)]
mod tests {
    use crate::testutil::*;

    /// The grouped correlations have the bits of the dot product.
    #[test]
    #[cfg(target_arch = "x86_64")]
    fn corr4_is_dot() {
        let mut rng = crate::util::Rng::new(3);
        for len in [16usize, 32, 432, 480] {
            let t: Vec<f32> = (0..len).map(|_| rng.bipolar() as f32).collect();
            let x: Vec<f32> = (0..len + 3).map(|_| rng.bipolar() as f32).collect();
            let want: Vec<u32> = (0..4).map(|j| super::dot(&t, &x[j..j + len]).to_bits()).collect();
            let mut got = [0.0f32; 4];
            // SAFETY: the lengths fit; AVX only when the CPU has it.
            unsafe { super::x86::corr4_sse2(&t, &x, &mut got) };
            assert_eq!(got.map(f32::to_bits).to_vec(), want, "sse2 len={len}");
            if std::is_x86_feature_detected!("avx") {
                unsafe { super::x86::corr4_avx(&t, &x, &mut got) };
                assert_eq!(got.map(f32::to_bits).to_vec(), want, "avx len={len}");
            }
        }
    }

    #[test]
    fn identity() {
        let x = vec![noise(1, 20000, 0.5), noise(2, 20000, 0.5)];
        assert_eq!(run_chunk_invariant("atempo", "1.0", 44100, &x).planes, x);
        assert_eq!(run_chunk_invariant("atempo", "", 44100, &x).planes, x);
    }

    #[test]
    fn length_and_chunk_invariance() {
        let rate = 44100;
        let n = rate as usize * 3;
        let x = vec![program(1, rate, n), program(2, rate, n)];
        for tempo in [0.5, 0.8, 0.97, 1.03, 1.25, 1.5, 2.0, 3.7, 10.0, 100.0] {
            let r = run_chunk_invariant("atempo", &tempo.to_string(), rate, &x);
            let expect = (n as f64 / tempo).round() as usize;
            assert_eq!(r.samples(), expect, "tempo {tempo}");
            assert_eq!(r.frames[0].0, Some(0));
            assert!(peak(&r.planes[0]) <= peak(&x[0]) * 1.05 + 1e-3, "tempo {tempo} overshoots");
        }
        assert!(registry().make_filter("atempo", "0.2").is_err());
        assert!(registry().make_filter("atempo", "200").is_err());
    }

    #[test]
    fn pitch_and_level_are_preserved() {
        let rate = 48000;
        let n = rate as usize * 2;
        for f in [110.0, 440.0, 1000.0, 3520.0] {
            let x = vec![sine(f, rate, n, 0.5)];
            for tempo in [0.5, 0.75, 1.1, 1.5, 2.0] {
                let r = run("atempo", &tempo.to_string(), rate, &x, Chunk::Random(3));
                let y = &r.planes[0][4000..r.samples() - 4000];
                // the tone is still there at full level...
                let a = tone_amplitude(y, f, rate as f64);
                assert!((a / 0.5 - 1.0).abs() < 0.06, "{f} Hz tempo {tempo}: amplitude {a}");
                // ...and carries nearly all of the energy (splices are clean)
                let total = rms(y) * std::f64::consts::SQRT_2;
                let spur = (total * total - a * a).max(0.0).sqrt();
                let sdr = 20.0 * (a / spur.max(1e-9)).log10();
                assert!(sdr > 24.0, "{f} Hz tempo {tempo}: tone-to-residual {sdr:.1} dB");
            }
        }
    }

    #[test]
    fn stereo_image_is_kept() {
        // identical channels must stay identical; a quiet channel stays quiet
        let rate = 44100;
        let m = program(3, rate, rate as usize * 2);
        let x = vec![m.clone(), m.clone(), vec![0.0; m.len()]];
        let r = run("atempo", "1.3", rate, &x, Chunk::Random(8));
        assert_eq!(r.planes[0], r.planes[1]);
        assert!(r.planes[2].iter().all(|v| *v == 0.0));
        let ratio = rms(&r.planes[0]) / rms(&m);
        assert!((ratio - 1.0).abs() < 0.1, "level changed by {ratio}");
    }

    #[test]
    fn length_matches_ffmpeg() {
        let rate = 44100;
        let x = vec![program(1, rate, rate as usize * 2)];
        for tempo in ["0.5", "1.5", "2.0"] {
            let Some(t) = ffmpeg_af(&format!("atempo={tempo}"), rate, &x) else { return };
            let r = run("atempo", tempo, rate, &x, Chunk::Fixed(1024));
            let diff = r.samples().abs_diff(t[0].len());
            assert!(diff < rate as usize / 20, "tempo {tempo}: ours {} ffmpeg {}", r.samples(), t[0].len());
            let lvl = rms(&r.planes[0]) / rms(&t[0]);
            assert!((lvl - 1.0).abs() < 0.15, "tempo {tempo}: level ratio vs ffmpeg {lvl}");
        }
    }

    /// Tone-to-residual ratio (dB) of a stretched sine: how clean the splices are.
    fn sdr(y: &[f32], f: f64, rate: f64) -> f64 {
        let y = &y[4000..y.len() - 4000];
        let a = tone_amplitude(y, f, rate);
        let total = rms(y) * std::f64::consts::SQRT_2;
        20.0 * (a / (total * total - a * a).max(1e-18).sqrt()).log10()
    }

    #[test]
    #[ignore = "report: cargo test -p fffmpeg-afilters --release -- --ignored report_atempo_quality --nocapture"]
    fn report_atempo_quality() {
        let rate = 48000;
        for f in [110.0, 440.0, 1000.0, 3520.0] {
            let x = vec![sine(f, rate, rate as usize * 2, 0.5)];
            for tempo in ["0.5", "0.75", "1.1", "1.5", "2.0"] {
                let ours = run("atempo", tempo, rate, &x, Chunk::Fixed(1024));
                let theirs = ffmpeg_af(&format!("atempo={tempo}"), rate, &x);
                eprintln!(
                    "{f:>6} Hz tempo {tempo}: tone-to-residual ours {:.1} dB, ffmpeg {}",
                    sdr(&ours.planes[0], f, rate as f64),
                    theirs.map_or("n/a".to_string(), |t| format!("{:.1} dB", sdr(&t[0], f, rate as f64)))
                );
            }
        }
    }

    #[test]
    #[ignore = "benchmark: cargo test -p fffmpeg-afilters --release -- --ignored bench_atempo --nocapture"]
    fn bench_atempo() {
        let rate = 44100;
        let secs = 300;
        let x = vec![program(1, rate, rate as usize * secs), program(2, rate, rate as usize * secs)];
        for tempo in ["0.5", "1.25", "2.0"] {
            let t = std::time::Instant::now();
            let r = run("atempo", tempo, rate, &x, Chunk::Fixed(4096));
            let dt = t.elapsed().as_secs_f64();
            eprintln!(
                "atempo={tempo}: {secs}s stereo in {dt:.3}s ({:.0}x realtime), {} samples out",
                secs as f64 / dt,
                r.samples()
            );
        }
    }
}
