//! Differential verification against a reference decoder (used by the tests and the
//! `ac3check` example; not part of the decoding path).
//!
//! Time domain comparison alone cannot tell a decoding error from the noise that
//! AC-3 decoders are required to add (dither for zero-bit mantissas, spectral extension
//! noise), because every decoder uses its own noise generator. So the difference of the
//! two outputs is transformed back with the forward MDCT (the lapped transform is
//! orthogonal, which returns exactly the difference of the coefficients each decoder
//! fed into its inverse transform) and every coefficient is checked against what this
//! decoder knows about it: bins coded with real mantissas must agree, bins that carry
//! decoder noise may differ by at most the noise amplitude.
use crate::decoder::{channel_plan, Ac3Decoder};
use crate::header::{crc16, parse_header_bytes, Header, STREAM_DEPENDENT};
use crate::mdct::Mdct;
use crate::substream::{BlockTrace, Mark, Stats};
use crate::tables::tabs;
use fffmpeg_core::{AudioData, Options};

/// Byte ranges of the access units of an elementary stream: an independent frame with
/// the dependent frames (and frames of other programmes) that follow it.
pub fn split_units(data: &[u8]) -> Vec<(usize, usize)> {
    let mut units: Vec<(usize, usize)> = Vec::new();
    let mut pos = 0;
    while pos + 8 <= data.len() {
        match parse_header_bytes(&data[pos..]) {
            Ok(h) => {
                let end = (pos + h.frame_size).min(data.len());
                let extends = h.eac3 && (h.strmtyp == STREAM_DEPENDENT || h.substreamid != 0);
                match units.last_mut() {
                    Some(u) if extends => u.1 = end,
                    _ => units.push((pos, end)),
                }
                pos = end;
            }
            Err(_) => pos += 1,
        }
    }
    units
}

/// A whole stream decoded sequentially.
pub struct Decoded {
    /// Planar samples in output channel order.
    pub planes: Vec<Vec<f32>>,
    pub sample_rate: u32,
    pub units: usize,
    pub errors: Vec<String>,
    /// Per 256-sample block: for every output channel, `(short transform, noise bound)`.
    /// Empty unless tracing was requested.
    pub blocks: Vec<Vec<(bool, [f32; 256])>>,
    /// Blocks before which the overlap-add buffers were rearranged (ffmpeg quirk).
    pub rearranged: Vec<usize>,
    pub stats: (Stats, Stats),
}

/// Decode an elementary stream unit by unit with a single [`Ac3Decoder`].
pub fn decode_stream(data: &[u8], opts: &Options, trace: bool) -> Decoded {
    let mut dec = Ac3Decoder::new(opts);
    let mut out = Decoded {
        planes: Vec::new(),
        sample_rate: 0,
        units: 0,
        errors: Vec::new(),
        blocks: Vec::new(),
        rearranged: Vec::new(),
        stats: Default::default(),
    };
    for (i, &(a, b)) in split_units(data).iter().enumerate() {
        if trace {
            for s in dec.substreams() {
                s.trace = Some(Vec::new());
            }
        }
        let d = dec.decode_packet(&data[a..b], i as u64);
        out.units += 1;
        if let Some(e) = d.error {
            out.errors.push(format!("unit {i}: {e}"));
        }
        for (block, rate) in d.blocks {
            let AudioData::F32(planes) = block else { unreachable!() };
            out.sample_rate = rate;
            if out.planes.len() != planes.len() {
                // a change of the channel configuration restarts the comparison
                out.planes = vec![Vec::new(); planes.len()];
                out.blocks.clear();
            }
            for (dst, src) in out.planes.iter_mut().zip(&planes) {
                dst.extend_from_slice(src);
            }
        }
        if trace {
            // headers of the frames this unit decoded
            let mut headers: [Option<Header>; 2] = [None, None];
            let mut pos = a;
            while pos + 8 <= b {
                let Ok(h) = parse_header_bytes(&data[pos..b]) else { break };
                let slot = (h.eac3 && h.strmtyp == STREAM_DEPENDENT) as usize;
                if headers[slot].is_none() && (!h.eac3 || h.substreamid == 0) {
                    headers[slot] = Some(h);
                }
                pos += h.frame_size;
            }
            let traces: Vec<Vec<BlockTrace>> =
                dec.substreams().iter_mut().map(|s| s.trace.take().unwrap_or_default()).collect();
            if let Some(h0) = headers[0] {
                let dep = headers[1].filter(|_| traces[1].len() == traces[0].len());
                let plan = channel_plan(&h0, dep.as_ref());
                for blk in 0..traces[0].len() {
                    if traces[0][blk].rearranged {
                        out.rearranged.push(out.blocks.len());
                    }
                    let row = plan
                        .iter()
                        .map(|&(sub, ch)| {
                            let t = &traces[sub][blk];
                            (t.short[ch], t.bound.get(ch).copied().unwrap_or([f32::INFINITY; 256]))
                        })
                        .collect();
                    out.blocks.push(row);
                }
            }
        }
    }
    out.stats = dec.stats();
    out
}

/// Result of [`compare`].
#[derive(Clone, Debug, Default)]
pub struct Report {
    pub units: usize,
    pub channels: usize,
    pub sample_rate: u32,
    /// Samples per channel of this decoder / the reference.
    pub samples: usize,
    pub reference_samples: usize,
    pub errors: Vec<String>,
    /// Time domain: largest absolute difference and the lowest per-channel SNR (dB).
    pub max_abs: f64,
    pub snr_db: f64,
    /// Transform domain, bins without decoder noise: count and largest difference.
    pub exact_bins: u64,
    /// Bins among them that differ by more than 2e-6.
    pub exact_off: u64,
    pub exact_max: f64,
    /// `(output channel, block, bin)` of `exact_max` and of `noise_worst`.
    pub exact_at: (usize, usize, usize),
    pub noise_at: (usize, usize, usize),
    /// Bins that carry decoder noise: count, how many exceed their bound, the worst
    /// ratio `|difference| / bound`, and the mean square difference relative to that of
    /// noise uniformly distributed within the bound.
    pub noise_bins: u64,
    pub noise_violations: u64,
    pub noise_worst: f64,
    pub noise_power: f64,
    /// Blocks left out of the transform domain check (next to concealed blocks).
    pub skipped_blocks: u64,
    pub stats: (Stats, Stats),
}

impl std::fmt::Display for Report {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "{}ch {}Hz samples {}/{} err {} | time: max {:.2e} snr {:.1} dB | exact bins {} off {} max {:.2e} | noise bins {} viol {} worst {:.2} power {:.2} | skipped {}",
            self.channels,
            self.sample_rate,
            self.samples,
            self.reference_samples,
            self.errors.len(),
            self.max_abs,
            self.snr_db,
            self.exact_bins,
            self.exact_off,
            self.exact_max,
            self.noise_bins,
            self.noise_violations,
            self.noise_worst,
            self.noise_power,
            self.skipped_blocks
        )
    }
}

/// Decode `data` without decoder noise and compare with `reference` (interleaved
/// samples of a decoder that adds its own noise). `options` are passed to the decoder.
pub fn compare(data: &[u8], reference: &[f32], options: &Options) -> Report {
    let mut opts = options.clone();
    opts.set("dither", "0");
    let d = decode_stream(data, &opts, true);
    let ch = d.planes.len().max(1);
    let samples = d.planes.first().map_or(0, |p| p.len());
    let mut rep = Report {
        units: d.units,
        channels: d.planes.len(),
        sample_rate: d.sample_rate,
        samples,
        reference_samples: reference.len() / ch,
        errors: d.errors,
        snr_db: f64::INFINITY,
        stats: d.stats,
        ..Report::default()
    };
    let n = samples.min(reference.len() / ch);
    let mut analysis = Mdct::new(&tabs().window);
    let mut noise_expected = 0.0f64;
    let mut noise_measured = 0.0f64;
    for (c, plane) in d.planes.iter().enumerate() {
        let diff: Vec<f32> = (0..n).map(|i| reference[i * ch + c] - plane[i]).collect();
        let err: f64 = diff.iter().map(|&v| v as f64 * v as f64).sum();
        let pow: f64 = (0..n).map(|i| (reference[i * ch + c] as f64).powi(2)).sum();
        rep.max_abs = diff.iter().fold(rep.max_abs, |m, v| m.max(v.abs() as f64));
        if pow > 0.0 && err > 0.0 {
            rep.snr_db = rep.snr_db.min(10.0 * (pow / err).log10());
        }
        let blocks = (n / 256).min(d.blocks.len());
        let concealed = |b: usize| d.blocks[b][c].1[0].is_infinite();
        let mut coeffs = [0.0f32; 256];
        for b in 0..blocks.saturating_sub(1) {
            let rearranged = d.rearranged.contains(&b) || d.rearranged.contains(&(b + 1));
            if rearranged || concealed(b) || concealed(b + 1) || (b > 0 && concealed(b - 1)) {
                rep.skipped_blocks += 1;
                continue;
            }
            let (short, bound) = &d.blocks[b][c];
            analysis.run(&diff[b * 256..b * 256 + 512], *short, &mut coeffs);
            for (k, &v) in coeffs.iter().enumerate() {
                let v = v.abs() as f64;
                let limit = bound[k] as f64;
                if limit == 0.0 {
                    rep.exact_bins += 1;
                    rep.exact_off += (v > 2e-6) as u64;
                    if v > rep.exact_max {
                        rep.exact_max = v;
                        rep.exact_at = (c, b, k);
                    }
                } else {
                    rep.noise_bins += 1;
                    if v / limit > rep.noise_worst {
                        rep.noise_worst = v / limit;
                        rep.noise_at = (c, b, k);
                    }
                    if v > limit * 1.05 + 2e-6 {
                        rep.noise_violations += 1;
                    }
                    noise_expected += limit * limit / 3.0;
                    noise_measured += v * v;
                }
            }
        }
    }
    rep.noise_power = if noise_expected > 0.0 { noise_measured / noise_expected } else { 0.0 };
    rep
}

/// Recompute the CRC at the end of a syncframe (`crc2` of AC-3, the only CRC of E-AC-3).
pub fn fix_crc(frame: &mut [u8]) {
    let n = frame.len();
    if n < 6 {
        return;
    }
    let crc = crc16(&frame[2..n - 2]);
    frame[n - 2] = (crc >> 8) as u8;
    frame[n - 1] = crc as u8;
}

/// Bitstream surgery: clear every explicit dither flag of a stream so that all
/// decoders reconstruct it identically (AC-3 always codes the flags; E-AC-3 streams
/// that signal implicit dither are returned unchanged). Returns the flags cleared.
pub fn clear_dither_flags(data: &mut [u8]) -> usize {
    let mut dec = Ac3Decoder::new(&Options::new());
    let (mut pos, mut cleared) = (0, 0);
    while pos + 8 <= data.len() {
        let Ok(h) = parse_header_bytes(&data[pos..]) else {
            pos += 1;
            continue;
        };
        let end = (pos + h.frame_size).min(data.len());
        for s in dec.substreams() {
            s.dither_flag_bits = Some(Vec::new());
        }
        let _ = dec.decode_packet(&data[pos..end], 0);
        let mut bits = Vec::new();
        for s in dec.substreams() {
            bits.extend(s.dither_flag_bits.take().unwrap_or_default());
        }
        for bit in bits {
            if data[pos + bit / 8] & (0x80 >> (bit % 8)) != 0 {
                data[pos + bit / 8] &= !(0x80 >> (bit % 8));
                cleared += 1;
            }
        }
        if end - pos == h.frame_size {
            fix_crc(&mut data[pos..end]);
        }
        pos = end;
    }
    cleared
}

/// Bitstream surgery: turn an independent E-AC-3 syncframe (6 blocks, no mixing
/// metadata) into a dependent one of substream 0 that carries `chanmap`: the channel
/// map is inserted and the converter fields are removed. `None` if the frame does not qualify.
pub fn make_dependent(frame: &[u8], chanmap: u16) -> Option<Vec<u8>> {
    let h = parse_header_bytes(frame).ok()?;
    if !h.eac3 || h.strmtyp != 0 || h.num_blocks != 6 || frame.len() != h.frame_size {
        return None;
    }
    let bit = |i: usize| (frame[i / 8] >> (7 - i % 8)) & 1;
    // syncword, strmtyp, substreamid, frmsiz, fscod, numblkscod, acmod, lfeon, bsid, dialnorm
    let mut pos = 16 + 2 + 3 + 11 + 2 + 2 + 3 + 1 + 5 + 5;
    pos += if bit(pos) == 1 { 9 } else { 1 }; // compre, compr
    if h.acmod == 0 {
        pos += 5;
        pos += if bit(pos) == 1 { 9 } else { 1 };
    }
    if bit(pos) == 1 {
        return None; // mixing metadata differs between the stream types
    }
    // the fields that dependent substreams do not have
    let mut dec = Ac3Decoder::new(&Options::new());
    dec.substreams()[0].independent_only_bits = Some(Vec::new());
    if dec.decode_packet(frame, 0).error.is_some() {
        return None;
    }
    let drop = dec.substreams()[0].independent_only_bits.take()?;
    let total = frame.len() * 8;
    let mut bits: Vec<u8> = (0..pos).map(bit).collect();
    bits.push(1);
    bits.extend((0..16).rev().map(|i| ((chanmap >> i) & 1) as u8));
    bits.extend(
        (pos..total - 16).filter(|i| !drop.iter().any(|&(start, len)| (start..start + len).contains(i))).map(bit),
    );
    let len = (bits.len() + 16).next_multiple_of(16).max(total);
    bits.resize(len, 0);
    let mut out = vec![0u8; bits.len() / 8];
    for (i, b) in bits.iter().enumerate() {
        out[i / 8] |= b << (7 - i % 8);
    }
    out[2] = (out[2] & 0x3f) | 0x40;
    let words = out.len() / 2 - 1;
    out[2] = (out[2] & 0xf8) | (words >> 8) as u8;
    out[3] = words as u8;
    fix_crc(&mut out);
    Some(out)
}

/// Interleave two E-AC-3 streams of equal frame count into one programme: the frames
/// of `dependent` become dependent frames carrying `chanmap` ([`make_dependent`]).
pub fn merge_dependent(independent: &[u8], dependent: &[u8], chanmap: u16) -> Option<Vec<u8>> {
    let (a, b) = (split_units(independent), split_units(dependent));
    if a.len() != b.len() || a.is_empty() {
        return None;
    }
    let mut out = Vec::new();
    for (&(a0, a1), &(b0, b1)) in a.iter().zip(&b) {
        out.extend_from_slice(&independent[a0..a1]);
        out.extend_from_slice(&make_dependent(&dependent[b0..b1], chanmap)?);
    }
    Some(out)
}

/// What [`rewrite_eac3`] switches on.
#[derive(Clone, Copy, Debug, Default)]
pub struct Surgery {
    /// Code block switch flags and set about a third of them.
    pub short_blocks: bool,
    /// Code dither flags, all cleared.
    pub no_dither: bool,
    /// Use phase flags in the coupling of 2/0 streams, at random.
    pub phase_flags: bool,
    /// Delta bit allocation in the last block of every frame, whose mantissas are
    /// replaced by random valid ones (the bit allocation changes, so the coded ones
    /// no longer fit).
    pub dba: bool,
}

struct Xorshift(u64);

impl Xorshift {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn bits(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| (self.next() >> 20) as u8 & 1).collect()
    }
}

fn marks_of(frame: &[u8]) -> Option<Vec<(Mark, usize)>> {
    let mut opts = Options::new();
    opts.set("crccheck", "0");
    let mut dec = Ac3Decoder::new(&opts);
    dec.substreams()[0].marks = Some(Vec::new());
    if dec.decode_packet(frame, 0).error.is_some() {
        return None;
    }
    dec.substreams()[0].marks.take()
}

/// Bitstream surgery on the independent E-AC-3 frames of a stream made by an encoder
/// that never uses the syntax elements of [`Surgery`]: they are switched on with
/// arbitrary content. The result is a valid stream (of no audible merit) that every
/// decoder must reconstruct in the same way. Returns the stream and the number of
/// frames rewritten; frames that do not qualify are copied.
pub fn rewrite_eac3(data: &[u8], what: &Surgery, seed: u64) -> (Vec<u8>, usize) {
    let mut rng = Xorshift(seed | 1);
    let mut out = Vec::with_capacity(data.len() * 2);
    let mut rewritten = 0;
    for (a, b) in split_units(data) {
        match rewrite_frame(&data[a..b], what, &mut rng) {
            Some(frame) => {
                out.extend_from_slice(&frame);
                rewritten += 1;
            }
            None => out.extend_from_slice(&data[a..b]),
        }
    }
    (out, rewritten)
}

fn rewrite_frame(frame: &[u8], what: &Surgery, rng: &mut Xorshift) -> Option<Vec<u8>> {
    let h = parse_header_bytes(frame).ok()?;
    if !h.eac3 || h.strmtyp != 0 || frame.len() != h.frame_size {
        return None;
    }
    let marks = marks_of(frame)?;
    let enabled = |m: Mark| marks.iter().any(|&(k, p)| k == m && frame[p / 8] & (0x80 >> (p % 8)) != 0);
    let short = what.short_blocks && !enabled(Mark::BlockSwitchEnable);
    let no_dither = what.no_dither && !enabled(Mark::DitherEnable);
    let dba = what.dba && !enabled(Mark::DbaEnable) && h.num_blocks == 6;
    // bits to set and bits to insert, by position
    let mut set: Vec<usize> = Vec::new();
    let mut insert: Vec<(usize, Vec<u8>)> = Vec::new();
    for &(mark, pos) in &marks {
        match mark {
            Mark::BlockSwitchEnable if short => set.push(pos),
            Mark::DitherEnable if no_dither => set.push(pos),
            Mark::DbaEnable if dba => set.push(pos),
            Mark::PhaseInUse if what.phase_flags => set.push(pos),
            Mark::BlockStart => {
                let mut bits = Vec::new();
                if short {
                    bits.extend((0..h.fbw).map(|_| (rng.next() % 3 == 0) as u8));
                }
                if no_dither {
                    bits.extend(std::iter::repeat_n(0, h.fbw));
                }
                insert.push((pos, bits));
            }
            Mark::PhaseSlot(bands) if what.phase_flags => insert.push((pos, rng.bits(bands as usize))),
            Mark::DbaSlot(blk, cpl, fbw) if dba => {
                let mut bits = vec![(blk == 5) as u8];
                if blk == 5 {
                    let channels = fbw as usize + cpl as usize;
                    // new information for every channel
                    bits.extend(std::iter::repeat_n([0, 1], channels).flatten());
                    for _ in 0..channels {
                        let segments = rng.next() as usize % 8;
                        bits.extend((0..3).rev().map(|i| (segments >> i) as u8 & 1));
                        for _ in 0..=segments {
                            // offset (5), length (4), adjustment (3); short enough for
                            // eight segments to stay within the 50 bands
                            let (offset, length) = (rng.next() % 3, rng.next() % 3);
                            bits.extend((0..5).rev().map(|i| (offset >> i) as u8 & 1));
                            bits.extend((0..4).rev().map(|i| (length >> i) as u8 & 1));
                            bits.extend(rng.bits(3));
                        }
                    }
                }
                insert.push((pos, bits));
            }
            _ => {}
        }
    }
    let bit = |i: usize| (frame[i / 8] >> (7 - i % 8)) & 1;
    let total = frame.len() * 8;
    let mut bits: Vec<u8> = Vec::with_capacity(total * 2);
    let mut next = 0;
    insert.sort_by_key(|&(pos, _)| pos);
    for (pos, extra) in &insert {
        bits.extend((next..*pos).map(|i| if set.contains(&i) { 1 } else { bit(i) }));
        bits.extend_from_slice(extra);
        next = *pos;
    }
    bits.extend((next..total - 16).map(|i| if set.contains(&i) { 1 } else { bit(i) }));
    // room for the mantissas of a changed bit allocation, then the CRC
    let room = if dba { 2048 * 8 } else { 0 };
    let len = (bits.len() + 16 + room).next_multiple_of(16).min(4096 * 8);
    if bits.len() + 16 > len {
        return None;
    }
    bits.resize(len, 0);
    let pack = |bits: &[u8]| {
        let mut out = vec![0u8; bits.len() / 8];
        for (i, b) in bits.iter().enumerate() {
            out[i / 8] |= b << (7 - i % 8);
        }
        let words = out.len() / 2 - 1;
        out[2] = (out[2] & 0xf8) | (words >> 8) as u8;
        out[3] = words as u8;
        fix_crc(&mut out);
        out
    };
    let mut out = pack(&bits);
    if dba {
        // valid mantissa codes for the last block, wherever its codes are read now
        for (mark, pos) in marks_of(&out)? {
            if let Mark::Mantissa(width, valid) = mark {
                let width = width as usize;
                if pos + width > len - 16 {
                    return None;
                }
                let value = if valid > 0 { rng.next() % valid as u64 } else { rng.next() };
                for i in 0..width {
                    bits[pos + i] = (value >> (width - 1 - i)) as u8 & 1;
                }
            }
        }
        out = pack(&bits);
    }
    // the result must decode cleanly
    marks_of(&out).map(|_| out)
}

/// Bitstream surgery: set the coded block switch flags of a stream at random (about a
/// third of them), which makes its channels use the short transforms. Returns the
/// number of flags set.
pub fn randomize_block_switch(data: &mut [u8], seed: u64) -> usize {
    let mut rng = Xorshift(seed | 1);
    let mut count = 0;
    for (a, b) in split_units(data) {
        let Ok(h) = parse_header_bytes(&data[a..b]) else { continue };
        let end = (a + h.frame_size).min(b);
        if end - a != h.frame_size {
            continue;
        }
        let Some(marks) = marks_of(&data[a..end]) else { continue };
        for (mark, pos) in marks {
            if mark == Mark::BlockSwitchBit {
                let on = rng.next() % 3 == 0;
                let mask = 0x80 >> (pos % 8);
                data[a + pos / 8] = (data[a + pos / 8] & !mask) | if on { mask } else { 0 };
                count += on as usize;
            }
        }
        fix_crc(&mut data[a..end]);
    }
    count
}
