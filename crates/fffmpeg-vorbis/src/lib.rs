//! A Vorbis I decoder, written from the specification published by the Xiph.Org
//! Foundation.
//!
//! [`VorbisDecoder`] turns packets into planar `f32` in the channel order of the
//! stream. The only thing a packet shares with the one before it is the overlap of
//! their transforms. Streams with floor type 0 (written by encoders older than Vorbis
//! 1.0) are reported as unsupported.
#![deny(unsafe_code)]

mod bits;
mod codebook;
mod floor;
mod residue;

use bits::{Bits, PADDING};
use codebook::{ilog, Codebook};
use fffmpeg_aac::mdct::Mdct;
use fffmpeg_core::{Error, Result};
use floor::Floor;
use residue::Residue;
use std::sync::Arc;

/// Bound for the entries and numbers of all codebooks together, so that a damaged header
/// cannot ask for gigabytes (streams use some ten thousand).
const MAX_VALUES: usize = 1 << 23;

struct Mapping {
    /// Pairs of magnitude and angle channels.
    coupling: Vec<(usize, usize)>,
    /// For every channel its submap.
    mux: Vec<usize>,
    /// Floor, residue and channels of every submap.
    submaps: Vec<(usize, usize, Vec<usize>)>,
}

struct Mode {
    long: bool,
    mapping: usize,
}

/// The parsed headers of a stream; shared by decoders that work on it together.
pub struct Setup {
    pub channels: usize,
    pub sample_rate: u32,
    /// Coefficients per channel (half the block size) of short and long blocks.
    sizes: [usize; 2],
    books: Vec<Codebook>,
    floors: Vec<Floor>,
    residues: Vec<Residue>,
    mappings: Vec<Mapping>,
    modes: Vec<Mode>,
    /// The rising slopes of the window for an overlap of `sizes` samples.
    slopes: [Vec<f32>; 2],
}

fn bad(what: &str) -> Error {
    Error::invalid(format!("vorbis: {what}"))
}

/// The body of a header packet of the given type, padded for the bit reader.
fn header_body(packet: &[u8], kind: u8) -> Result<Vec<u8>> {
    match packet.strip_prefix(&[kind]).and_then(|p| p.strip_prefix(b"vorbis")) {
        Some(body) => Ok([body, &[0; PADDING]].concat()),
        None => Err(bad("not the expected header packet")),
    }
}

fn slope(n: usize) -> Vec<f32> {
    use std::f64::consts::FRAC_PI_2;
    (0..n).map(|i| (((i as f64 + 0.5) / n as f64 * FRAC_PI_2).sin().powi(2) * FRAC_PI_2).sin() as f32).collect()
}

impl Setup {
    /// Parse the identification and the setup header.
    pub fn read(ident: &[u8], setup: &[u8]) -> Result<Setup> {
        let body = header_body(ident, 1)?;
        let mut b = Bits::new(&body);
        let version = b.get(32);
        let channels = b.get(8) as usize;
        let sample_rate = b.get(32);
        b.get(32);
        b.get(32);
        b.get(32);
        let (short, long) = (b.get(4), b.get(4));
        if version != 0 || channels == 0 || sample_rate == 0 || !b.flag() || b.overrun() {
            return Err(bad("bad identification header"));
        }
        if !(6..=13).contains(&short) || !(short..=13).contains(&long) {
            return Err(bad("bad block sizes"));
        }
        let sizes = [1 << (short - 1), 1 << (long - 1)];

        let body = header_body(setup, 5)?;
        let mut b = Bits::new(&body);
        let b = &mut b;
        let count = b.get(8) + 1;
        let mut books = Vec::with_capacity(count as usize);
        let mut room = MAX_VALUES;
        for _ in 0..count {
            let book = Codebook::read(b, room)?;
            room -= book.entries.max(book.values.len());
            books.push(book);
        }
        for _ in 0..b.get(6) + 1 {
            if b.get(16) != 0 {
                return Err(bad("bad time domain transform"));
            }
        }
        let floors = (0..b.get(6) + 1)
            .map(|_| match b.get(16) {
                0 => Err(Error::unsupported("vorbis: floor type 0")),
                1 => Floor::read(b, &books),
                _ => Err(bad("unknown floor type")),
            })
            .collect::<Result<Vec<_>>>()?;
        let residues = (0..b.get(6) + 1).map(|_| Residue::read(b, &books)).collect::<Result<Vec<_>>>()?;
        let mappings = (0..b.get(6) + 1)
            .map(|_| Self::read_mapping(b, channels, floors.len(), residues.len()))
            .collect::<Result<Vec<_>>>()?;
        let modes = (0..b.get(6) + 1)
            .map(|_| {
                let long = b.flag();
                let (window, transform, mapping) = (b.get(16), b.get(16), b.get(8) as usize);
                if window != 0 || transform != 0 || mapping >= mappings.len() {
                    return Err(bad("bad mode"));
                }
                Ok(Mode { long, mapping })
            })
            .collect::<Result<Vec<_>>>()?;
        if !b.flag() || b.overrun() {
            return Err(bad("bad setup header"));
        }
        let slopes = sizes.map(slope);
        Ok(Setup { channels, sample_rate, sizes, books, floors, residues, mappings, modes, slopes })
    }

    fn read_mapping(b: &mut Bits, channels: usize, floors: usize, residues: usize) -> Result<Mapping> {
        if b.get(16) != 0 {
            return Err(bad("unknown mapping type"));
        }
        let n = if b.flag() { b.get(4) as usize + 1 } else { 1 };
        let mut coupling = Vec::new();
        if b.flag() {
            let bits = ilog(channels as u32 - 1);
            for _ in 0..b.get(8) + 1 {
                let (m, a) = (b.get(bits) as usize, b.get(bits) as usize);
                if m == a || m >= channels || a >= channels {
                    return Err(bad("bad channel coupling"));
                }
                coupling.push((m, a));
            }
        }
        if b.get(2) != 0 {
            return Err(bad("bad mapping"));
        }
        let mux: Vec<usize> = (0..channels).map(|_| if n > 1 { b.get(4) as usize } else { 0 }).collect();
        if mux.iter().any(|&m| m >= n) {
            return Err(bad("bad submap"));
        }
        let mut submaps = Vec::with_capacity(n);
        for i in 0..n {
            b.get(8);
            let (floor, residue) = (b.get(8) as usize, b.get(8) as usize);
            if floor >= floors || residue >= residues {
                return Err(bad("bad submap"));
            }
            submaps.push((floor, residue, (0..channels).filter(|&c| mux[c] == i).collect()));
        }
        Ok(Mapping { coupling, mux, submaps })
    }
}

/// Undo the coupling of a magnitude and an angle vector.
#[inline(never)]
fn decouple(magnitude: &mut [f32], angle: &mut [f32]) {
    for (m, a) in magnitude.iter_mut().zip(angle) {
        // The angle, with the sign of the magnitude, is subtracted from one of the two.
        let signed = if *m > 0.0 { *a } else { -*a };
        let (x, y) = (*m, *m - signed);
        let (p, q) = (*m + signed, *m);
        let positive = *a > 0.0;
        *m = if positive { x } else { p };
        *a = if positive { y } else { q };
    }
}

/// The decoder of one stream.
pub struct VorbisDecoder {
    setup: Arc<Setup>,
    transforms: [Mdct; 2],
    /// Size of the previous block, 0 after a reset.
    previous: usize,
    /// Per channel, the half of the previous transform that reaches into this block.
    tails: Vec<Vec<f32>>,
    /// Work space.
    data: Vec<u8>,
    spectrum: Vec<Vec<f32>>,
    transformed: Vec<f32>,
    points: Vec<floor::Points>,
    class_of: Vec<u8>,
    interleaved: Vec<f32>,
}

impl VorbisDecoder {
    pub fn new(setup: Arc<Setup>) -> VorbisDecoder {
        let (ch, long) = (setup.channels, setup.sizes[1]);
        VorbisDecoder {
            transforms: setup.sizes.map(Mdct::new),
            previous: 0,
            tails: vec![vec![0.0; long / 2]; ch],
            data: Vec::new(),
            spectrum: vec![vec![0.0; long]; ch],
            transformed: vec![0.0; long],
            points: vec![[0; 65]; ch],
            class_of: Vec::new(),
            interleaved: Vec::new(),
            setup,
        }
    }

    pub fn setup(&self) -> &Setup {
        &self.setup
    }

    /// Forget the previous block (after a seek): the next packet yields no samples.
    pub fn reset(&mut self) {
        self.previous = 0;
    }

    /// Decode an audio packet to one plane per channel, in the channel order of the
    /// stream. The first packet yields empty planes.
    pub fn decode(&mut self, packet: &[u8]) -> Result<Vec<Vec<f32>>> {
        let setup = self.setup.clone();
        self.data.clear();
        self.data.extend_from_slice(packet);
        self.data.extend_from_slice(&[0; PADDING]);
        let mut b = Bits::new(&self.data);
        if b.flag() {
            return Err(bad("not an audio packet"));
        }
        let mode =
            setup.modes.get(b.get(ilog(setup.modes.len() as u32 - 1)) as usize).ok_or_else(|| bad("bad mode"))?;
        if mode.long {
            // The window shapes of the neighbours: known from the neighbours themselves.
            b.get(2);
        }
        if b.overrun() {
            return Err(bad("empty packet"));
        }
        let n = setup.sizes[mode.long as usize];
        let map = &setup.mappings[mode.mapping];

        let mut silent = vec![false; setup.channels];
        for (c, silent) in silent.iter_mut().enumerate() {
            let floor = &setup.floors[map.submaps[map.mux[c]].0];
            *silent = !floor.decode(&mut b, &setup.books, &mut self.points[c]);
            self.spectrum[c][..n].fill(0.0);
        }
        let no_floor = silent.clone();
        // A channel is needed when the one it is coupled with is.
        for &(m, a) in &map.coupling {
            if !silent[m] || !silent[a] {
                (silent[m], silent[a]) = (false, false);
            }
        }
        for (_, residue, channels) in &map.submaps {
            setup.residues[*residue].decode(
                &mut b,
                &setup.books,
                n,
                channels,
                &silent,
                &mut self.spectrum,
                &mut self.class_of,
                &mut self.interleaved,
            );
        }
        for &(m, a) in map.coupling.iter().rev() {
            if let Ok([m, a]) = self.spectrum.get_disjoint_mut([m, a]) {
                decouple(&mut m[..n], &mut a[..n]);
            }
        }

        let previous = std::mem::replace(&mut self.previous, n);
        let mut planes = Vec::with_capacity(setup.channels);
        for c in 0..setup.channels {
            let y = &mut self.transformed[..n];
            if no_floor[c] {
                y.fill(0.0);
            } else {
                let spectrum = &mut self.spectrum[c][..n];
                setup.floors[map.submaps[map.mux[c]].0].apply(&self.points[c], spectrum);
                self.transforms[mode.long as usize].dct4(spectrum, y, 1.0);
            }
            let (tail, head) = y.split_at(n / 2);
            planes.push(if previous == 0 {
                Vec::new()
            } else {
                let short = previous.min(n);
                overlap(&self.tails[c][..previous / 2], head, &setup.slopes[(short != setup.sizes[0]) as usize])
            });
            self.tails[c][..n / 2].copy_from_slice(tail);
        }
        Ok(planes)
    }
}

/// The samples from the middle of the previous block to the middle of this one.
///
/// A transform of `n` coefficients gives `2n` samples with a symmetry that leaves `n`
/// numbers `y`: the samples of the first half are `y[n/2..]` followed by its negated
/// mirror image, those of the second half the negated mirror image of `y[..n/2]`
/// followed by its negation. `tail` is `y[..n/2]` of the previous block and `head` is
/// `y[n/2..]` of this one. `slope` is the window over the samples both blocks share.
#[inline(never)]
fn overlap(tail: &[f32], head: &[f32], slope: &[f32]) -> Vec<f32> {
    /// Numbers handled at a time; every half block is a multiple of it.
    const W: usize = 8;
    let half = slope.len() / 2;
    let (before, after) = (tail.len() - half, head.len() - half);
    let mut out = vec![0.0; tail.len() + head.len()];
    let (alone, rest) = out.split_at_mut(before);
    let (first, rest) = rest.split_at_mut(half);
    let (second, last) = rest.split_at_mut(half);
    // The previous block alone.
    mirror(&tail[half..], alone);
    // Both: the two halves of the shared samples come from the same numbers.
    let (up, down) = slope.split_at(half);
    let (new, _) = head[after..].as_chunks::<W>();
    let (old, _) = tail[..half].as_chunks::<W>();
    let (up, down) = (up.as_chunks::<W>().0, down.as_chunks::<W>().0);
    let (first, second) = (first.as_chunks_mut::<W>().0, second.as_chunks_mut::<W>().0);
    for ((((n, o), u), d), (x, y)) in new
        .iter()
        .zip(old.iter().rev())
        .zip(up)
        .zip(down.iter().rev())
        .zip(first.iter_mut().zip(second.iter_mut().rev()))
    {
        let (mut p, mut q) = ([0.0; W], [0.0; W]);
        for i in 0..W {
            let (o, d) = (o[W - 1 - i], d[W - 1 - i]);
            p[i] = n[i] * u[i] - o * d;
            q[W - 1 - i] = -(n[i] * d) - o * u[i];
        }
        (*x, *y) = (p, q);
    }
    // This block alone.
    mirror(&head[..after], last);
    out
}

/// `from` negated and in reverse order.
#[inline(always)]
fn mirror(from: &[f32], to: &mut [f32]) {
    for (o, v) in to.iter_mut().zip(from.iter().rev()) {
        *o = -v;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The overlap against the definition: both blocks written out in full, windowed
    /// and added.
    #[test]
    fn overlap_matches_the_written_out_blocks() {
        let noise = |n: usize, s: f32| -> Vec<f32> { (0..n).map(|i| (i as f32 * s).sin()).collect() };
        for (p, n) in [(64, 64), (64, 512), (512, 64), (32, 4096), (1024, 1024)] {
            let (old, new) = (noise(p, 1.3), noise(n, 0.7));
            let shape = slope(p.min(n));
            let got = overlap(&old[..p / 2], &new[n / 2..], &shape);
            assert_eq!(got.len(), p / 2 + n / 2);
            // Second half of the old block and first half of the new one.
            let mirrored = |v: &[f32]| -> Vec<f32> { v.iter().rev().map(|x| -x).collect() };
            let falling = [mirrored(&old[..p / 2]), old[..p / 2].iter().map(|x| -x).collect()].concat();
            let rising = [new[n / 2..].to_vec(), mirrored(&new[n / 2..])].concat();
            let (m, start) = (shape.len(), p / 2 - shape.len() / 2);
            for (i, v) in got.iter().enumerate() {
                let up = if i < start { 0.0 } else { shape.get(i - start).copied().unwrap_or(1.0) };
                let down =
                    if i < start { 1.0 } else { shape.get((m - 1).wrapping_sub(i - start)).copied().unwrap_or(0.0) };
                let a = falling.get(i).copied().unwrap_or(0.0);
                // The new block begins `n / 2` before the end of the output.
                let b = (i + n / 2).checked_sub(p / 2).map_or(0.0, |j| rising[j]);
                assert!((v - (a * down + b * up)).abs() < 1e-6, "{p} {n} {i}");
            }
        }
    }

    #[test]
    fn decoupling_covers_the_four_cases() {
        let (mut m, mut a) = ([3.0, 3.0, -3.0, -3.0, 0.0], [1.0, -1.0, 1.0, -1.0, 2.0]);
        decouple(&mut m, &mut a);
        assert_eq!(m, [3.0, 2.0, -3.0, -2.0, 0.0]);
        assert_eq!(a, [2.0, 3.0, -2.0, -3.0, 2.0]);
    }

    #[test]
    fn damaged_headers_are_refused() {
        assert!(Setup::read(b"", b"").is_err());
        assert!(Setup::read(b"\x01vorbis", b"\x05vorbis").is_err());
        let mut ident = b"\x01vorbis\0\0\0\0\x02\x44\xac\0\0".to_vec();
        ident.extend([0; 12]);
        ident.extend([0xb8, 1]);
        for seed in 0..200u32 {
            let mut x = seed * 7919 + 1;
            let mut setup = b"\x05vorbis".to_vec();
            // One codebook with a valid start, then noise.
            setup.extend([0, 0x42, 0x43, 0x56]);
            setup.extend((0..300).map(|_| {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                (x >> 24) as u8
            }));
            assert!(Setup::read(&ident, &setup).is_err());
        }
    }
}
