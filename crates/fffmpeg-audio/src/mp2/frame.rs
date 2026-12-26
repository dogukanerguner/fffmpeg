//! One layer II frame: scale factors, bit allocation, quantisation and packing.
use super::filterbank::{analyse, OVERLAP, SLOTS, SUBBANDS};
use super::masking::Masking;
use super::tables::{allocation, scale_factor, Allocation, Choices, BITRATES, BITRATES_LSF, QUANTISERS};
use fffmpeg_core::bits::BitWriter;
use std::sync::LazyLock;

/// Samples of a frame.
pub const FRAME_SIZE: usize = 1152;
/// Scale factors of a sub-band.
pub const PARTS: usize = 3;
/// Largest scale factor index (63 is reserved).
const MAX_INDEX: u8 = 62;

pub struct FrameConfig {
    pub channels: usize,
    pub sample_rate: u32,
    /// MPEG-2 half sample rates.
    pub lsf: bool,
    pub rate_code: usize,
    pub bitrate_index: usize,
    /// Lowest sub-band coded as one signal for both channels, a multiple of 4 up to 16.
    joint: Option<usize>,
    masking: Masking,
    allocation: Allocation,
}

impl FrameConfig {
    pub fn new(channels: usize, sample_rate: u32, rate_code: usize, bitrate_index: usize) -> FrameConfig {
        let lsf = sample_rate < 32000;
        let kbps = if lsf { BITRATES_LSF } else { BITRATES }[bitrate_index - 1] as u32;
        FrameConfig {
            channels,
            sample_rate,
            lsf,
            rate_code,
            bitrate_index,
            joint: None,
            masking: Masking::new(sample_rate),
            allocation: allocation(sample_rate, kbps / channels as u32),
        }
    }

    /// Code the upper sub-bands of both channels as one signal and its level in each.
    pub fn use_intensity(&mut self) {
        let per_channel = self.bit_rate() / self.channels as u32;
        self.joint = (self.channels == 2).then_some(match self.allocation.subbands {
            ..=12 => 4,
            _ if per_channel < 96000 => 8,
            _ => 16,
        });
    }

    pub fn bit_rate(&self) -> u32 {
        (if self.lsf { BITRATES_LSF } else { BITRATES })[self.bitrate_index - 1] as u32 * 1000
    }

    /// Bytes of frame `n`: the size alternates where the rate asks for a fraction.
    fn frame_bytes(&self, n: u64) -> (usize, bool) {
        let bytes = |frames: u64| frames * 144 * self.bit_rate() as u64 / self.sample_rate as u64;
        let size = (bytes(n + 1) - bytes(n)) as usize;
        (size, size as u64 > bytes(1))
    }
}

struct Factors {
    value: [f32; 64],
    /// 1 / (3 levels²): noise power for a scale factor of 1.
    noise: [f32; QUANTISERS.len()],
}

static FACTORS: LazyLock<Factors> = LazyLock::new(|| Factors {
    value: std::array::from_fn(|i| scale_factor(i as u8)),
    noise: QUANTISERS.map(|q| 1.0 / (3.0 * (q.levels as f32).powi(2))),
});

/// Index of the smallest scale factor that is not below `peak`.
fn factor_index(peak: f32) -> u8 {
    if peak <= FACTORS.value[MAX_INDEX as usize] {
        return MAX_INDEX;
    }
    let i = (3.0 * (1.0 - peak.log2())).floor().clamp(0.0, MAX_INDEX as f32) as u8;
    // (rounding of the logarithm)
    if i > 0 && FACTORS.value[i as usize] < peak {
        i - 1
    } else {
        i
    }
}

/// Scale factors of a sub-band and how they are sent.
#[derive(Clone, Copy, Default)]
struct Scale {
    index: [u8; PARTS],
    /// `scfsi`
    select: u8,
    bits: u32,
}

/// `scfsi`, number of scale factors, and the one that each part uses.
const PATTERNS: [(u8, u32, [usize; PARTS]); 4] =
    [(0, 3, [0, 1, 2]), (1, 2, [0, 0, 1]), (3, 2, [0, 1, 1]), (2, 1, [0, 0, 0])];

impl Scale {
    /// The pattern with the best trade of noise for bits.
    fn new(index: [u8; PARTS]) -> (Scale, f32) {
        // A bit more for every sample of the sub-band takes 36 bits and leaves a quarter of
        // the noise; so much noise is a bit of side information worth.
        const NOISE_PER_FACTOR: f32 = 1.26; // 4 ^ (6 / 36)
        let mut best = (Scale::default(), 0.0, f32::MAX);
        for (select, count, groups) in PATTERNS {
            let mut of = [MAX_INDEX; PARTS];
            for (part, &g) in groups.iter().enumerate() {
                of[g] = of[g].min(index[part]);
            }
            let index = groups.map(|g| of[g]);
            let power: f32 = index.iter().map(|&i| FACTORS.value[i as usize].powi(2)).sum();
            let cost = power * [1.0, NOISE_PER_FACTOR, NOISE_PER_FACTOR * NOISE_PER_FACTOR][count as usize - 1];
            if cost < best.2 {
                best = (Scale { index, select, bits: 6 * count }, power, cost);
            }
        }
        (best.0, best.1)
    }
}

/// Samples that share an allocation: a sub-band of a channel, or of both.
struct Item {
    subband: usize,
    /// Index into the samples; 2 is the sum of the channels.
    source: usize,
    choices: &'static Choices,
    /// Noise power with a scale factor of 1 for each quantiser, times its weight.
    noise: f32,
    /// What is lost without any bits.
    silence: f32,
    side_bits: u32,
    /// Allocation code.
    code: usize,
    /// The best step from here: gain per bit, code, bits.
    next: (f32, usize, u32),
}

impl Item {
    fn level(&self, code: usize) -> (f32, u32) {
        if code == 0 {
            return (self.silence, 0);
        }
        let q = self.choices.quantisers[code - 1] as usize;
        (self.noise * FACTORS.noise[q], self.side_bits + QUANTISERS[q].bits * SLOTS as u32)
    }

    /// Find the step with the largest gain per bit among those that take at most `room` bits.
    fn plan(&mut self, room: u32) {
        let (noise, bits) = self.level(self.code);
        self.next = (0.0, 0, 0);
        // (the best one is never far away)
        for code in (self.code + 1..=self.choices.quantisers.len()).take(4) {
            let (n, b) = self.level(code);
            let more = b - bits;
            let gain = (noise - n) / more as f32;
            if more <= room && gain > self.next.0 {
                self.next = (gain, code, more);
            }
        }
    }
}

/// Values of which the largest is asked for again and again.
struct Gains {
    values: [[f32; 8]; 8],
    /// The largest of each row.
    tops: [f32; 8],
}

fn largest(row: &[f32; 8]) -> (usize, f32) {
    row.iter().enumerate().fold((0, 0.0), |m, (i, &v)| if v > m.1 { (i, v) } else { m })
}

impl Gains {
    fn new() -> Gains {
        Gains { values: [[0.0; 8]; 8], tops: [0.0; 8] }
    }

    #[inline]
    fn set(&mut self, i: usize, v: f32) {
        let row = i / 8 % 8;
        self.values[row][i % 8] = v;
        self.tops[row] = largest(&self.values[row]).1;
    }

    /// Index of the first largest value, if it is not 0.
    #[inline]
    fn best(&self) -> Option<usize> {
        let (row, top) = largest(&self.tops);
        (top > 0.0).then(|| row * 8 + largest(&self.values[row]).0)
    }
}

/// Largest magnitude and energy.
#[inline(always)]
fn measure(s: &[f32; SLOTS]) -> (f32, f32) {
    let (mut peak, mut energy) = ([0f32; 4], [0f32; 4]);
    for v in s.as_chunks::<4>().0 {
        for i in 0..4 {
            let a = v[i].abs();
            peak[i] = if a > peak[i] { a } else { peak[i] };
            energy[i] += v[i] * v[i];
        }
    }
    (peak.into_iter().fold(0.0, f32::max), energy.iter().sum())
}

type Samples = [[[f32; SLOTS]; SUBBANDS]; PARTS];

#[derive(Default)]
pub struct FrameEncoder {
    /// Sub-band samples of the channels and of their sum.
    samples: [Samples; 3],
    items: Vec<Item>,
}

impl FrameEncoder {
    /// `x` has [`OVERLAP`] samples of the past and [`FRAME_SIZE`] new ones for each channel.
    pub fn encode(&mut self, cfg: &FrameConfig, x: &[&[f32]], number: u64) -> Vec<u8> {
        let (bytes, padding) = cfg.frame_bytes(number);
        let subbands = cfg.allocation.subbands;
        let bound = cfg.joint.filter(|_| cfg.channels == 2).map_or(subbands, |b| b.min(subbands));

        let mut scales = [[Scale::default(); SUBBANDS]; 2];
        let mut powers = [[0f32; SUBBANDS]; 2];
        let mut energies = [[0f32; SUBBANDS]; 2];
        for (c, x) in x.iter().enumerate() {
            for part in 0..PARTS {
                if let Some(x) = x[part * SUBBANDS * SLOTS..].first_chunk::<{ OVERLAP + SUBBANDS * SLOTS }>() {
                    analyse(x, &mut self.samples[c][part]);
                }
            }
            for k in 0..subbands {
                let mut index = [0; PARTS];
                for (part, index) in index.iter_mut().enumerate() {
                    let (peak, energy) = measure(&self.samples[c][part][k]);
                    *index = factor_index(peak);
                    energies[c][k] += energy;
                }
                (scales[c][k], powers[c][k]) = Scale::new(index);
            }
        }

        let mut weights = [[0f32; SUBBANDS]; 2];
        for c in 0..cfg.channels {
            weights[c] = cfg.masking.weights(&self.samples[c], &energies[c]);
        }

        // what can be coded
        self.items.clear();
        for k in 0..subbands {
            let choices = cfg.allocation.choices(k);
            let item = |source, noise, silence, side_bits| Item {
                subband: k,
                source,
                choices,
                noise,
                silence,
                side_bits,
                code: 0,
                next: (0.0, 0, 0),
            };
            if k < bound {
                for c in 0..cfg.channels {
                    let w = SLOTS as f32 * weights[c][k];
                    let silence = energies[c][k] * weights[c][k];
                    self.items.push(item(c, powers[c][k] * w, silence, 2 + scales[c][k].bits));
                }
            } else {
                let [left, right, sum] = &mut self.samples;
                let (mut noise, mut silence, mut side) = (0.0, 0.0, 0);
                let mut index = [[0; PARTS]; 2];
                for part in 0..PARTS {
                    let (l, r, s) = (&left[part][k], &right[part][k], &mut sum[part][k]);
                    *s = std::array::from_fn(|i| l[i] + r[i]);
                    let peak = s.iter().fold(1e-9f32, |m, v| m.max(v.abs()));
                    let power = s.iter().map(|v| v * v).sum::<f32>().max(1e-20);
                    s.iter_mut().for_each(|v| *v /= peak);
                    for (c, x) in [l, r].into_iter().enumerate() {
                        // the level that gives the channel its power back
                        let e = x.iter().map(|v| v * v).sum::<f32>();
                        let level = peak * (e / power).sqrt();
                        index[c][part] = (3.0 * (1.0 - level.max(1e-9).log2())).round().clamp(0.0, 62.0) as u8;
                    }
                }
                for c in 0..2 {
                    let (scale, power) = Scale::new(index[c]);
                    scales[c][k] = scale;
                    noise += power * SLOTS as f32 * weights[c][k];
                    silence += energies[c][k] * weights[c][k];
                    side += 2 + scale.bits;
                }
                self.items.push(item(2, noise, silence, side));
            }
        }

        // Spend the bits where they take away most.
        let header = 32 + self.items.iter().map(|i| i.choices.code_bits).sum::<u32>();
        let mut room = (bytes as u32 * 8).saturating_sub(header);
        let mut gains = Gains::new();
        for (i, item) in self.items.iter_mut().enumerate() {
            item.plan(room);
            gains.set(i, item.next.0);
        }
        while let Some(at) = gains.best() {
            let Some(item) = self.items.get_mut(at) else { break };
            let (_, code, bits) = item.next;
            if bits <= room {
                room -= bits;
                item.code = code;
            }
            item.plan(room);
            gains.set(at, item.next.0);
        }

        self.pack(cfg, &scales, bytes, padding, bound)
    }

    fn pack(
        &self,
        cfg: &FrameConfig,
        scales: &[[Scale; SUBBANDS]; 2],
        bytes: usize,
        padding: bool,
        bound: usize,
    ) -> Vec<u8> {
        let f = &*FACTORS;
        let mut w = BitWriter::with_capacity(bytes + 8);
        w.put(12, 0xfff);
        w.put(1, !cfg.lsf as u32);
        w.put(2, 0b10); // layer II
        w.put(1, 1); // no checksum
        w.put(4, cfg.bitrate_index as u32);
        w.put(2, cfg.rate_code as u32);
        w.put(1, padding as u32);
        w.put(1, 0);
        let (mode, extension) = match (cfg.channels, cfg.joint) {
            (1, _) => (3, 0),
            (_, Some(b)) => (1, b as u32 / 4 - 1),
            _ => (0, 0),
        };
        w.put(2, mode);
        w.put(2, extension);
        w.put(4, 0b0100); // no copyright, original, no emphasis

        let channels = |item: &Item| if item.source == 2 { 0..2 } else { item.source..item.source + 1 };
        for item in &self.items {
            w.put(item.choices.code_bits, item.code as u32);
        }
        let coded = || self.items.iter().filter(|i| i.code > 0);
        for item in coded() {
            for c in channels(item) {
                w.put(2, scales[c][item.subband].select as u32);
            }
        }
        for item in coded() {
            for c in channels(item) {
                let s = &scales[c][item.subband];
                let [a, b, c] = s.index.map(|i| i as u32);
                match s.select {
                    0 => w.put(18, a << 12 | b << 6 | c),
                    1 | 3 => w.put(12, a << 6 | c),
                    _ => w.put(6, a),
                }
            }
        }
        debug_assert!(self.items.iter().all(|i| i.source < 2 || i.subband >= bound));
        for part in 0..PARTS {
            // the samples as numbers of quantisation levels
            let mut levels = [[0u32; SLOTS]; 2 * SUBBANDS];
            for (item, out) in coded().zip(&mut levels) {
                let q = &QUANTISERS[item.choices.quantisers[item.code - 1] as usize];
                let n = q.levels as f32;
                let scale = match item.source {
                    2 => 0.5 * n,
                    c => 0.5 * n / f.value[scales[c][item.subband].index[part] as usize],
                };
                for (out, v) in out.iter_mut().zip(&self.samples[item.source][part][item.subband]) {
                    *out = (v * scale + 0.5 * n).clamp(0.0, n - 1.0) as u32;
                }
            }
            for triple in 0..SLOTS / 3 {
                for (item, v) in coded().zip(&levels) {
                    let q = &QUANTISERS[item.choices.quantisers[item.code - 1] as usize];
                    let [a, b, c] = v.as_chunks::<3>().0[triple];
                    if q.grouped {
                        w.put(q.bits, a + q.levels * (b + q.levels * c));
                    } else {
                        let bits = q.bits / 3;
                        w.put_u64(q.bits, (a as u64) << (2 * bits) | (b as u64) << bits | c as u64);
                    }
                }
            }
        }
        let mut out = w.finish();
        debug_assert!(out.len() <= bytes);
        out.resize(bytes, 0);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_factors_cover_the_peak() {
        for i in 0..4000 {
            let peak = 1.9 * 0.995f32.powi(i);
            let index = factor_index(peak);
            let f = |i: u8| scale_factor(i);
            assert!(f(index) >= peak && (index == MAX_INDEX || f(index + 1) < peak), "{peak} {index}");
        }
    }

    #[test]
    fn frame_sizes_follow_the_bit_rate() {
        let c = FrameConfig::new(2, 44100, 0, 14);
        let sizes: Vec<usize> = (0..4900).map(|n| c.frame_bytes(n).0).collect();
        assert_eq!(sizes[..4], [1253, 1254, 1254, 1254]);
        assert_eq!(sizes.iter().sum::<usize>(), 4900 * 144 * 384000 / 44100);
        assert!((0..4900).all(|n| c.frame_bytes(n).1 == (sizes[n as usize] == 1254)));
    }
}
