//! Floor type 1 (Vorbis I specification, section 7): the spectral envelope as a line
//! through points on a decibel scale.
use crate::bits::Bits;
use crate::codebook::{ilog, Codebook};
use fffmpeg_core::{Error, Result};

/// Most points a floor may have.
const MAX_POINTS: usize = 65;

struct Class {
    dims: usize,
    /// Number of bits that select one of the books.
    sub_bits: u32,
    master: usize,
    /// `None`: the value is 0.
    books: Vec<Option<usize>>,
}

pub struct Floor {
    partitions: Vec<usize>,
    classes: Vec<Class>,
    multiplier: i32,
    /// Position of every point in coding order; the first two are the ends.
    x: Vec<i32>,
    /// Indices of the points by position.
    order: Vec<u8>,
    /// For the points from the third on: the points next to it among those before it.
    neighbours: Vec<(u8, u8)>,
}

/// The points of one channel in one packet: the height of each, or -1 for a point that
/// is not on the line.
pub type Points = [i32; MAX_POINTS];

/// The amplitudes of the decibel scale: 256 steps of 35/64 dB up to 1.
fn amplitudes() -> &'static [f32; 256] {
    static T: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    T.get_or_init(|| std::array::from_fn(|i| 10f64.powf((i as f64 - 255.0) * 35.0 / 64.0 / 20.0) as f32))
}

/// The height at `x` of the line from `(x0, y0)` to `(x1, y1)`, rounded towards `y0`.
fn on_line(x0: i32, y0: i32, x1: i32, y1: i32, x: i32) -> i32 {
    y0 + (y1 - y0) * (x - x0) / (x1 - x0)
}

impl Floor {
    pub fn read(b: &mut Bits, books: &[Codebook]) -> Result<Floor> {
        let bad = |what: &str| Error::invalid(format!("vorbis: floor: {what}"));
        let partitions: Vec<usize> = (0..b.get(5)).map(|_| b.get(4) as usize).collect();
        let n_classes = partitions.iter().max().map_or(0, |m| m + 1);
        let mut classes = Vec::with_capacity(n_classes);
        for _ in 0..n_classes {
            let dims = b.get(3) as usize + 1;
            let sub_bits = b.get(2);
            let master = if sub_bits > 0 { b.get(8) as usize } else { 0 };
            let subs: Vec<Option<usize>> = (0..1 << sub_bits).map(|_| (b.get(8) as usize).checked_sub(1)).collect();
            if master >= books.len() || subs.iter().flatten().any(|&s| s >= books.len()) {
                return Err(bad("bad codebook number"));
            }
            classes.push(Class { dims, sub_bits, master, books: subs });
        }
        let multiplier = b.get(2) as i32 + 1;
        let range_bits = b.get(4);
        let mut x = vec![0, 1 << range_bits];
        for &p in &partitions {
            for _ in 0..classes[p].dims {
                x.push(b.get(range_bits) as i32);
            }
        }
        if x.len() > MAX_POINTS || b.overrun() {
            return Err(bad("bad point list"));
        }
        let mut order: Vec<u8> = (0..x.len() as u8).collect();
        order.sort_by_key(|&i| x[i as usize]);
        if order.windows(2).any(|w| x[w[0] as usize] == x[w[1] as usize]) {
            return Err(bad("two points at one position"));
        }
        let neighbours = (2..x.len())
            .map(|i| {
                let low = (0..i).filter(|&j| x[j] < x[i]).max_by_key(|&j| x[j]).unwrap_or(0);
                let high = (0..i).filter(|&j| x[j] > x[i]).min_by_key(|&j| x[j]).unwrap_or(1);
                (low as u8, high as u8)
            })
            .collect();
        Ok(Floor { partitions, classes, multiplier, x, order, neighbours })
    }

    /// Read the points of one channel. `false`: the channel is silent.
    pub fn decode(&self, b: &mut Bits, books: &[Codebook], y: &mut Points) -> bool {
        if !b.flag() || b.overrun() {
            return false;
        }
        let range = [256, 128, 86, 64][self.multiplier as usize - 1];
        let bits = ilog(range as u32 - 1);
        y[0] = b.get(bits) as i32;
        y[1] = b.get(bits) as i32;
        let mut at = 2;
        for &p in &self.partitions {
            let class = &self.classes[p];
            let mut select = if class.sub_bits > 0 { books[class.master].decode(b) } else { 0 };
            for _ in 0..class.dims {
                let book = class.books[select & ((1 << class.sub_bits) - 1)];
                select >>= class.sub_bits;
                y[at] = book.map_or(0, |k| books[k].decode(b) as i32);
                at += 1;
            }
        }
        if b.overrun() {
            return false;
        }

        // The values are differences to the line through the points around them.
        let mut on = [false; MAX_POINTS];
        (on[0], on[1]) = (true, true);
        for i in 2..self.x.len() {
            let (lo, hi) = self.neighbours[i - 2];
            let (lo, hi) = (lo as usize, hi as usize);
            let predicted = on_line(self.x[lo], y[lo], self.x[hi], y[hi], self.x[i]);
            let val = y[i];
            let (above, below) = (range - predicted, predicted);
            y[i] = if val == 0 {
                predicted
            } else {
                (on[lo], on[hi], on[i]) = (true, true, true);
                if val >= 2 * above.min(below) {
                    if above > below {
                        val
                    } else {
                        range - 1 - val
                    }
                } else if val & 1 != 0 {
                    predicted - (val + 1) / 2
                } else {
                    predicted + val / 2
                }
            };
            // (Only a damaged packet leaves the range.)
            y[i] = y[i].clamp(0, range - 1);
        }
        for (y, on) in y.iter_mut().zip(on) {
            if !on {
                *y = -1;
            }
        }
        true
    }

    /// Multiply the spectrum by the envelope.
    pub fn apply(&self, y: &Points, spectrum: &mut [f32]) {
        let amp = amplitudes();
        let n = spectrum.len() as i32;
        let (mut x0, mut y0) = (0, y[0] * self.multiplier);
        for &i in &self.order[1..] {
            if y[i as usize] < 0 {
                continue;
            }
            let (x1, y1) = (self.x[i as usize], y[i as usize] * self.multiplier);
            if x0 >= n {
                return;
            }
            line(amp, x0, y0, x1, y1, &mut spectrum[x0 as usize..x1.min(n) as usize]);
            (x0, y0) = (x1, y1);
        }
        if x0 < n {
            let a = amp[y0 as usize & 255];
            spectrum[x0 as usize..].iter_mut().for_each(|s| *s *= a);
        }
    }
}

/// Multiply `out`, which starts at `x0`, by the amplitudes along the line from
/// `(x0, y0)` to `(x1, y1)`, whose heights are rounded towards `y0`.
#[inline(always)]
fn line(amp: &[f32; 256], x0: i32, y0: i32, x1: i32, y1: i32, out: &mut [f32]) {
    let dx = x1 - x0;
    let dy = y1 - y0;
    if dy == 0 {
        let a = amp[y0 as usize & 255];
        out.iter_mut().for_each(|s| *s *= a);
        return;
    }
    // The distance from `y0` after `i` steps is `i * |dy| / dx`, rounded down. With
    // `1 / dx` rounded up at 40 binary places that is one addition per step, and exact:
    // `i * |dy|` is below 2^24, so the error stays far below the `1 / dx` by which the
    // quotient can miss the next whole number.
    let step = dy.unsigned_abs() as u64 * ((1u64 << 40) / dx as u64 + 1);
    let mut far = 0u64;
    if dy > 0 {
        for s in out {
            *s *= amp[(y0 as usize + (far >> 40) as usize) & 255];
            far += step;
        }
    } else {
        for s in out {
            *s *= amp[(y0 as usize).wrapping_sub((far >> 40) as usize) & 255];
            far += step;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn amplitude_table_matches_the_specification() {
        // The first and last values of the table in section 10.1.
        let t = amplitudes();
        for (i, v) in [(0, 1.0649863e-07f32), (1, 1.1341951e-07), (254, 0.93897390), (255, 1.0)] {
            assert!((t[i] / v - 1.0).abs() < 1.5e-4, "{i}: {} {v}", t[i]);
        }
    }

    #[test]
    fn line_is_the_rounded_line() {
        let amp = amplitudes();
        for (y0, y1, dx) in [
            (10, 200, 37),
            (200, 10, 37),
            (5, 9, 100),
            (90, 3, 200),
            (0, 255, 3),
            (7, 7, 9),
            (0, 255, 32767),
            (255, 0, 8191),
            (3, 131, 4096),
            (1, 0, 32768),
        ] {
            let mut out = vec![1.0f32; dx as usize];
            line(amp, 50, y0, 50 + dx, y1, &mut out);
            for (i, v) in out.iter().enumerate() {
                assert_eq!(*v, amp[on_line(50, y0, 50 + dx, y1, 50 + i as i32) as usize], "{y0} {y1} {dx} {i}");
            }
        }
    }
}
