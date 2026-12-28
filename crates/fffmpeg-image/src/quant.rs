//! Colour quantisation for the GIF encoder: median cut over a 15-bit histogram,
//! k-means refinement, nearest-colour mapping with a lazily filled cache and optional
//! Floyd–Steinberg error diffusion.

use std::collections::HashMap;

const BINS: usize = 1 << 15;
const UNKNOWN: u16 = 0xffff;

#[inline(always)]
fn bin_of(r: u8, g: u8, b: u8) -> usize {
    ((r as usize >> 3) << 10) | ((g as usize >> 3) << 5) | (b as usize >> 3)
}

/// Pack a colour the way the samples are passed in: `r | g << 8 | b << 16`.
#[inline(always)]
pub(crate) fn pack_rgb(r: u8, g: u8, b: u8) -> u32 {
    u32::from_le_bytes([r, g, b, 0])
}

#[derive(Clone, Copy)]
struct Bin {
    count: u32,
    sum: [u32; 3],
    /// The first colour that fell into this bin.
    first: u32,
    /// Mean of every channel in 1/256 steps: the sort keys of the median cut.
    key: [u32; 3],
}

const EMPTY_BIN: Bin = Bin { count: 0, sum: [0; 3], first: 0, key: [0; 3] };

/// A palette plus the machinery to map colours onto it.
pub(crate) struct Quantizer {
    pub palette: Vec<[u8; 3]>,
    /// Palette index per histogram bin ([`UNKNOWN`]: not looked up yet).
    cache: Vec<u16>,
    /// Set when the picture has no more colours than the palette: exact, lossless mapping.
    exact: Option<HashMap<u32, u8>>,
    /// Every colour of the picture can be mapped through `cache` alone.
    cached_samples: bool,
    /// The palette laid out for the vectorised nearest-colour search.
    channels: Box<Channels>,
}

struct BoxRange {
    start: usize,
    end: usize,
    /// Axis with the largest weighted variance and that variance (the split priority).
    axis: usize,
    score: f64,
}

fn eval_box(order: &[u16], bins: &[Bin], start: usize, end: usize) -> BoxRange {
    let mut n = 0f64;
    let mut s = [0f64; 3];
    let mut s2 = [0f64; 3];
    for &i in &order[start..end] {
        let b = &bins[i as usize];
        let c = b.count as f64;
        n += c;
        for k in 0..3 {
            let v = b.sum[k] as f64 / c;
            s[k] += v * c;
            s2[k] += v * v * c;
        }
    }
    let mut axis = 0;
    let mut score = -1.0;
    // Perceptual-ish channel weights (green matters most).
    let wgt = [0.6, 1.0, 0.4];
    for k in 0..3 {
        let var = (s2[k] - s[k] * s[k] / n.max(1.0)) * wgt[k];
        if var > score {
            score = var;
            axis = k;
        }
    }
    if end - start < 2 {
        score = -1.0;
    }
    BoxRange { start, end, axis, score }
}

/// A palette as one array per channel. Entries behind the palette repeat its last colour,
/// so that a search in groups never finds them: the lower index wins.
pub(crate) struct Channels {
    pub(crate) rgb: [[i16; 256]; 3],
    pub(crate) n: usize,
}

/// Index of the palette entry closest to every colour of `of` (weighted squared distance;
/// the lowest index wins ties).
fn nearest_in(channels: &Channels, of: &[[i32; 3]], out: &mut Vec<u16>) {
    out.clear();
    if !crate::simd::nearest(channels, of, out) {
        out.extend(of.iter().map(|c| nearest_one(channels, *c)));
    }
}

/// Distance and index share one integer so that the search is a plain minimum.
#[inline]
fn nearest_one(channels: &Channels, [r, g, b]: [i32; 3]) -> u16 {
    let [pr, pg, pb] = channels.rgb.each_ref().map(|c| &c[..channels.n]);
    let mut best = u32::MAX;
    for i in 0..channels.n {
        let (dr, dg, db) = (r - pr[i] as i32, g - pg[i] as i32, b - pb[i] as i32);
        // at most 255 * 255 * 10: fits 20 bits
        let d = (dr * dr * 3 + dg * dg * 5 + db * db * 2) as u32;
        best = best.min((d << 8) | i as u32);
    }
    (best & 0xff) as u16
}

fn split_channels(palette: &[[u8; 3]]) -> Box<Channels> {
    let last = palette.last().copied().unwrap_or_default();
    let mut c = Box::new(Channels { rgb: [[0; 256]; 3], n: palette.len().min(256) });
    for (k, channel) in c.rgb.iter_mut().enumerate() {
        for (i, v) in channel.iter_mut().enumerate() {
            *v = palette.get(i).unwrap_or(&last)[k] as i16;
        }
    }
    c
}

/// The distinct colours of `samples` in order of first appearance, or `None` when
/// there are more than `max`.
fn distinct_colours(samples: &[u32], max: usize) -> Option<Vec<[u8; 3]>> {
    let mut seen: HashMap<u32, ()> = HashMap::with_capacity(512);
    let mut list = Vec::new();
    let mut last = u32::MAX;
    for &p in samples {
        let key = p & 0x00ff_ffff;
        if key != last {
            last = key;
            if !seen.contains_key(&key) {
                if seen.len() >= max {
                    return None;
                }
                seen.insert(key, ());
                let [r, g, b, _] = key.to_le_bytes();
                list.push([r, g, b]);
            }
        }
    }
    Some(list)
}

impl Quantizer {
    /// Build a palette of at most `max_colors` entries from `(r, g, b)` samples.
    #[cfg(test)]
    pub(crate) fn build(pixels: impl Iterator<Item = [u8; 3]>, max_colors: usize) -> Quantizer {
        let samples: Vec<u32> = pixels.map(|[r, g, b]| pack_rgb(r, g, b)).collect();
        Quantizer::build_packed(&samples, max_colors)
    }

    /// Build a palette of at most `max_colors` entries from samples packed with
    /// [`pack_rgb`] (the top byte is ignored).
    pub(crate) fn build_packed(samples: &[u32], max_colors: usize) -> Quantizer {
        let max_colors = max_colors.clamp(1, 256);
        let mut bins = vec![EMPTY_BIN; BINS];
        // Occupied bins in order of first appearance; `mixed`: some bin holds more than
        // one colour.
        let mut occupied: Vec<u16> = Vec::with_capacity(1024);
        let mut mixed = false;
        for &p in samples {
            let key = p & 0x00ff_ffff;
            let [r, g, b, _] = key.to_le_bytes();
            let i = bin_of(r, g, b);
            let e = &mut bins[i];
            if e.count == 0 {
                e.first = key;
                occupied.push(i as u16);
            }
            mixed |= e.first != key;
            e.count += 1;
            e.sum[0] += r as u32;
            e.sum[1] += g as u32;
            e.sum[2] += b as u32;
        }
        // No more colours than palette entries: keep them all, in order of appearance.
        if occupied.len() <= max_colors {
            let list = if mixed {
                distinct_colours(samples, max_colors)
            } else {
                Some(
                    occupied
                        .iter()
                        .map(|&i| bins[i as usize].first.to_le_bytes())
                        .map(|[r, g, b, _]| [r, g, b])
                        .collect(),
                )
            };
            if let Some(mut list) = list {
                if list.is_empty() {
                    list.push([0, 0, 0]);
                }
                let map = list.iter().enumerate().map(|(i, c)| (pack_rgb(c[0], c[1], c[2]), i as u8)).collect();
                let mut cache = Vec::new();
                if !mixed {
                    // one colour per bin: the bin alone identifies the palette entry
                    cache = vec![UNKNOWN; BINS];
                    for (i, &bin) in occupied.iter().enumerate() {
                        cache[bin as usize] = i as u16;
                    }
                }
                let channels = split_channels(&list);
                return Quantizer { palette: list, cache, exact: Some(map), cached_samples: !mixed, channels };
            }
        }
        let mut order = occupied;
        order.sort_unstable();
        for &i in &order {
            let b = &mut bins[i as usize];
            for k in 0..3 {
                b.key[k] = (b.sum[k] as u64 * 256 / b.count as u64) as u32;
            }
        }
        let mut boxes: Vec<BoxRange> = Vec::with_capacity(max_colors);
        if !order.is_empty() {
            boxes.push(eval_box(&order, &bins, 0, order.len()));
        }
        while boxes.len() < max_colors && !boxes.is_empty() {
            // Split the box with the largest error.
            let (bi, _) = boxes
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.score.partial_cmp(&b.1.score).unwrap_or(std::cmp::Ordering::Equal))
                .unwrap();
            if boxes[bi].score <= 0.0 {
                break;
            }
            let BoxRange { start, end, axis, .. } = boxes[bi];
            let slice = &mut order[start..end];
            slice.sort_unstable_by_key(|&i| bins[i as usize].key[axis]);
            let total: u64 = slice.iter().map(|&i| bins[i as usize].count as u64).sum();
            let mut acc = 0u64;
            let mut cut = 1;
            for (k, &i) in slice.iter().enumerate() {
                acc += bins[i as usize].count as u64;
                if acc * 2 >= total {
                    cut = k + 1;
                    break;
                }
            }
            let cut = cut.clamp(1, slice.len() - 1);
            let a = eval_box(&order, &bins, start, start + cut);
            let b = eval_box(&order, &bins, start + cut, end);
            boxes[bi] = a;
            boxes.push(b);
        }
        let mut palette = Vec::with_capacity(boxes.len().max(1));
        let mut cache = vec![UNKNOWN; BINS];
        for bx in boxes.iter() {
            let mut n = 0u64;
            let mut s = [0u64; 3];
            for &i in &order[bx.start..bx.end] {
                let b = &bins[i as usize];
                n += b.count as u64;
                for k in 0..3 {
                    s[k] += b.sum[k] as u64;
                }
            }
            let n = n.max(1);
            palette.push([((s[0] + n / 2) / n) as u8, ((s[1] + n / 2) / n) as u8, ((s[2] + n / 2) / n) as u8]);
        }
        if palette.is_empty() {
            palette.push([0, 0, 0]);
        }
        // Lloyd (k-means) refinement over the histogram bins: two update rounds, then
        // the final assignment doubles as the colour cache for every bin that occurs.
        let means: Vec<[i32; 3]> = order
            .iter()
            .map(|&i| {
                let b = &bins[i as usize];
                let c = b.count;
                [((b.sum[0] + c / 2) / c) as i32, ((b.sum[1] + c / 2) / c) as i32, ((b.sum[2] + c / 2) / c) as i32]
            })
            .collect();
        let mut channels = split_channels(&palette);
        let mut entries = Vec::with_capacity(means.len());
        for round in 0..3 {
            let mut acc = vec![(0u64, [0u64; 3]); palette.len()];
            nearest_in(&channels, &means, &mut entries);
            for (&i, &pi) in order.iter().zip(&entries) {
                let b = &bins[i as usize];
                cache[i as usize] = pi;
                let a = &mut acc[pi as usize];
                a.0 += b.count as u64;
                for k in 0..3 {
                    a.1[k] += b.sum[k] as u64;
                }
            }
            if round == 2 {
                break;
            }
            for (p, (n, s)) in palette.iter_mut().zip(&acc) {
                if *n > 0 {
                    *p = [((s[0] + n / 2) / n) as u8, ((s[1] + n / 2) / n) as u8, ((s[2] + n / 2) / n) as u8];
                }
            }
            channels = split_channels(&palette);
        }
        Quantizer { palette, cache, exact: None, cached_samples: true, channels }
    }

    fn nearest(&self, r: i32, g: i32, b: i32) -> u16 {
        nearest_one(&self.channels, [r, g, b])
    }

    /// Palette index of a colour that was among the samples the palette was built from.
    #[inline(always)]
    pub(crate) fn map_sample(&mut self, p: u32) -> u8 {
        let [r, g, b, _] = p.to_le_bytes();
        if self.cached_samples {
            // exact palettes: one colour per bin; otherwise the last k-means round
            // assigned every occupied bin
            let c = self.cache[bin_of(r, g, b)];
            if c != UNKNOWN {
                return c as u8;
            }
        }
        self.map(r, g, b)
    }

    /// Palette index for a colour.
    #[inline]
    pub(crate) fn map(&mut self, r: u8, g: u8, b: u8) -> u8 {
        if let Some(m) = &self.exact {
            if let Some(&i) = m.get(&u32::from_le_bytes([r, g, b, 0])) {
                return i;
            }
            return self.nearest(r as i32, g as i32, b as i32) as u8;
        }
        let bin = bin_of(r, g, b);
        let c = self.cache[bin];
        if c != UNKNOWN {
            return c as u8;
        }
        // Evaluate at the centre of the bin so the cache entry is valid for all of it.
        let c = self.nearest((r as i32 & !7) + 4, (g as i32 & !7) + 4, (b as i32 & !7) + 4);
        self.cache[bin] = c;
        c as u8
    }

    /// Map a whole picture with Floyd–Steinberg dithering. `get(i)` returns the colour of
    /// pixel `i` or `None` for pixels that must not be touched; `put(i, idx)` stores the result.
    pub(crate) fn dither(
        &mut self,
        width: usize,
        height: usize,
        get: impl Fn(usize) -> Option<[u8; 3]>,
        mut put: impl FnMut(usize, u8),
    ) {
        let mut cur = vec![[0i32; 3]; width + 2];
        let mut next = vec![[0i32; 3]; width + 2];
        for y in 0..height {
            for x in 0..width {
                let i = y * width + x;
                let Some(px) = get(i) else {
                    cur[x + 1] = [0; 3];
                    continue;
                };
                let e = cur[x + 1];
                let v = [
                    (px[0] as i32 + (e[0] + 8) / 16).clamp(0, 255),
                    (px[1] as i32 + (e[1] + 8) / 16).clamp(0, 255),
                    (px[2] as i32 + (e[2] + 8) / 16).clamp(0, 255),
                ];
                let idx = self.map(v[0] as u8, v[1] as u8, v[2] as u8);
                put(i, idx);
                let p = self.palette[idx as usize];
                for k in 0..3 {
                    let err = v[k] - p[k] as i32;
                    cur[x + 2][k] += err * 7;
                    next[x][k] += err * 3;
                    next[x + 1][k] += err * 5;
                    next[x + 2][k] += err;
                }
            }
            std::mem::swap(&mut cur, &mut next);
            next.iter_mut().for_each(|e| *e = [0; 3]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_nearest_entry_is_found_on_every_tier() {
        let mut seed = 5u32;
        let mut byte = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        for n in [1, 2, 7, 8, 9, 100, 255, 256] {
            let palette: Vec<[u8; 3]> = (0..n).map(|_| [byte() & 0xf8, byte() & 0xf0, byte()]).collect();
            let of: Vec<[i32; 3]> = (0..500).map(|_| [byte(), byte(), byte()].map(i32::from)).collect();
            let channels = split_channels(&palette);
            let mut out = Vec::new();
            nearest_in(&channels, &of, &mut out);
            for (c, &i) in of.iter().zip(&out) {
                let far = |p: &[u8; 3]| {
                    let d: [i32; 3] = std::array::from_fn(|k| (c[k] - p[k] as i32).pow(2));
                    3 * d[0] + 5 * d[1] + 2 * d[2]
                };
                let want = (0..n).min_by_key(|&i| far(&palette[i])).unwrap();
                assert_eq!((i as usize, nearest_one(&channels, *c) as usize), (want, want));
            }
        }
    }

    #[test]
    fn exact_when_few_colours() {
        let cols = [[255u8, 0, 0], [0, 255, 0], [0, 0, 255], [10, 20, 30]];
        let px: Vec<[u8; 3]> = (0..1000).map(|i| cols[i % 4]).collect();
        let mut q = Quantizer::build(px.iter().copied(), 256);
        assert_eq!(q.palette.len(), 4);
        for c in cols {
            let i = q.map(c[0], c[1], c[2]);
            assert_eq!(q.palette[i as usize], c);
        }
    }

    #[test]
    fn respects_limit_and_is_close() {
        let px: Vec<[u8; 3]> = (0..65536u32).map(|i| [(i & 255) as u8, (i >> 8) as u8, ((i * 7) >> 5) as u8]).collect();
        for max in [2usize, 16, 255, 256] {
            let mut q = Quantizer::build(px.iter().copied(), max);
            assert!(q.palette.len() <= max && !q.palette.is_empty());
            if max >= 255 {
                let mut err = 0u64;
                for p in &px {
                    let i = q.map(p[0], p[1], p[2]) as usize;
                    let c = q.palette[i];
                    err += (0..3).map(|k| (p[k] as i64 - c[k] as i64).pow(2) as u64).sum::<u64>();
                }
                let mse = err as f64 / (px.len() * 3) as f64;
                assert!(mse < 200.0, "mse {mse}");
            }
        }
        let mut q = Quantizer::build(px.iter().copied(), 64);
        let mut out = vec![0u8; 256 * 256];
        q.dither(256, 256, |i| Some(px[i]), |i, v| out[i] = v);
        assert!(out.iter().all(|&v| (v as usize) < q.palette.len()));
    }
}
