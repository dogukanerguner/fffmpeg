//! Audio sample formats, channel layouts and sample storage.
use crate::error::{Error, Result};

/// Sample type of decoded audio. Storage is always planar (one buffer per channel);
/// the ffmpeg names `s16`/`s16p`, `flt`/`fltp` ... map to the same variant.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SampleFormat {
    U8,
    S16,
    /// Also used for 24-bit audio (left-justified, like ffmpeg).
    S32,
    F32,
    F64,
}

impl SampleFormat {
    pub fn name(self) -> &'static str {
        match self {
            SampleFormat::U8 => "u8",
            SampleFormat::S16 => "s16",
            SampleFormat::S32 => "s32",
            SampleFormat::F32 => "flt",
            SampleFormat::F64 => "dbl",
        }
    }
    pub fn from_name(s: &str) -> Option<SampleFormat> {
        Some(match s {
            "u8" | "u8p" => SampleFormat::U8,
            "s16" | "s16p" => SampleFormat::S16,
            "s32" | "s32p" | "s24" => SampleFormat::S32,
            "flt" | "fltp" | "f32" => SampleFormat::F32,
            "dbl" | "dblp" | "f64" => SampleFormat::F64,
            _ => return None,
        })
    }
    pub fn bytes(self) -> usize {
        match self {
            SampleFormat::U8 => 1,
            SampleFormat::S16 => 2,
            SampleFormat::S32 | SampleFormat::F32 => 4,
            SampleFormat::F64 => 8,
        }
    }
    pub fn is_float(self) -> bool {
        matches!(self, SampleFormat::F32 | SampleFormat::F64)
    }
}

/// Names of the channels of an ffmpeg channel mask, in stream order (bit n = channel
/// id n: FL FR FC LFE BL BR FLC FRC BC SL SR TC TFL TFC TFR TBL TBC TBR ...). Bits
/// without a name here are reported as `?`.
pub fn channel_mask_names(mask: u64) -> Vec<&'static str> {
    const NAMES: [&str; 18] = [
        "FL", "FR", "FC", "LFE", "BL", "BR", "FLC", "FRC", "BC", "SL", "SR", "TC", "TFL", "TFC", "TFR", "TBL", "TBC",
        "TBR",
    ];
    (0..64).filter(|b| mask >> b & 1 != 0).map(|b| NAMES.get(b).copied().unwrap_or("?")).collect()
}

/// ffmpeg's name of a channel mask (`5.1(side)`, `7.1`, ...), or `N channels (FL+...)`.
pub fn channel_mask_layout_name(mask: u64) -> String {
    let name = match mask {
        0x4 => "mono",
        0x3 => "stereo",
        0xb => "2.1",
        0x7 => "3.0",
        0x103 => "3.0(back)",
        0x107 => "4.0",
        0x33 => "quad",
        0x603 => "quad(side)",
        0xf => "3.1",
        0x37 => "5.0",
        0x607 => "5.0(side)",
        0x10f => "4.1",
        0x3f => "5.1",
        0x60f => "5.1(side)",
        0x707 => "6.0",
        0x70f => "6.1",
        0x13f => "6.1(back)",
        0x637 => "7.0",
        0x63f => "7.1",
        0xff => "7.1(wide)",
        0x6cf => "7.1(wide-side)",
        0x6c3 => "6.0(front)",
        0x6cb => "6.1(front)",
        0x6c7 => "7.0(front)",
        0x137 => "hexagonal",
        0x737 => "octagonal",
        _ => return format!("{} channels ({})", mask.count_ones(), channel_mask_names(mask).join("+")),
    };
    name.to_string()
}

/// The channel mask of an ALAC stream: the format has one layout per channel count.
pub fn alac_channel_mask(channels: u16) -> u64 {
    match channels {
        1 => 0x4,
        2 => 0x3,
        3 => 0x7,
        4 => 0x107,
        5 => 0x37,
        6 => 0x3f,
        7 => 0x13f,
        8 => 0xff,
        _ => 0,
    }
}

/// Human readable layout name for a channel count (`mono`, `stereo`, `5.1`, ...).
pub fn channel_layout_name(channels: u16) -> String {
    match channels {
        1 => "mono".into(),
        2 => "stereo".into(),
        3 => "2.1".into(),
        4 => "4.0".into(),
        5 => "5.0".into(),
        6 => "5.1".into(),
        7 => "6.1".into(),
        8 => "7.1".into(),
        n => format!("{n} channels"),
    }
}

/// Parse a layout name or a channel count.
pub fn parse_channel_layout(s: &str) -> Option<u16> {
    Some(match s {
        "mono" => 1,
        "stereo" => 2,
        "2.1" | "3.0" | "surround" => 3,
        "quad" | "4.0" | "3.1" => 4,
        "5.0" | "4.1" => 5,
        "5.1" | "5.1(side)" | "6.0" | "hexagonal" => 6,
        "6.1" | "7.0" => 7,
        "7.1" | "7.1(wide)" | "octagonal" => 8,
        _ => {
            let n = s.strip_suffix('c').unwrap_or(s).parse::<u16>().ok()?;
            if n == 0 || n > 64 {
                return None;
            }
            n
        }
    })
}

/// Planar sample storage: `data[channel][sample]`.
#[derive(Clone, Debug, PartialEq)]
pub enum AudioData {
    U8(Vec<Vec<u8>>),
    S16(Vec<Vec<i16>>),
    S32(Vec<Vec<i32>>),
    F32(Vec<Vec<f32>>),
    F64(Vec<Vec<f64>>),
}

macro_rules! each {
    ($self:expr, $v:ident => $e:expr) => {
        match $self {
            AudioData::U8($v) => $e,
            AudioData::S16($v) => $e,
            AudioData::S32($v) => $e,
            AudioData::F32($v) => $e,
            AudioData::F64($v) => $e,
        }
    };
}

impl AudioData {
    /// Allocate silence.
    /// Append `other` when it has the same sample format and channel count; hands it back otherwise.
    pub fn try_append(&mut self, other: AudioData) -> std::result::Result<(), AudioData> {
        macro_rules! join {
            ($a:expr, $b:expr, $v:path) => {{
                if $a.len() != $b.len() {
                    return Err($v($b));
                }
                for (dst, src) in $a.iter_mut().zip($b.iter()) {
                    dst.extend_from_slice(src);
                }
                Ok(())
            }};
        }
        match (self, other) {
            (AudioData::U8(a), AudioData::U8(b)) => join!(a, b, AudioData::U8),
            (AudioData::S16(a), AudioData::S16(b)) => join!(a, b, AudioData::S16),
            (AudioData::S32(a), AudioData::S32(b)) => join!(a, b, AudioData::S32),
            (AudioData::F32(a), AudioData::F32(b)) => join!(a, b, AudioData::F32),
            (AudioData::F64(a), AudioData::F64(b)) => join!(a, b, AudioData::F64),
            (_, other) => Err(other),
        }
    }

    /// Make room for `additional` more samples per channel, so that appending them
    /// does not move the samples again.
    pub fn reserve(&mut self, additional: usize) {
        each!(self, v => v.iter_mut().for_each(|c| c.reserve(additional)))
    }

    pub fn new(format: SampleFormat, channels: usize, samples: usize) -> AudioData {
        match format {
            SampleFormat::U8 => AudioData::U8(vec![vec![0x80; samples]; channels]),
            SampleFormat::S16 => AudioData::S16(vec![vec![0; samples]; channels]),
            SampleFormat::S32 => AudioData::S32(vec![vec![0; samples]; channels]),
            SampleFormat::F32 => AudioData::F32(vec![vec![0.0; samples]; channels]),
            SampleFormat::F64 => AudioData::F64(vec![vec![0.0; samples]; channels]),
        }
    }
    pub fn format(&self) -> SampleFormat {
        match self {
            AudioData::U8(_) => SampleFormat::U8,
            AudioData::S16(_) => SampleFormat::S16,
            AudioData::S32(_) => SampleFormat::S32,
            AudioData::F32(_) => SampleFormat::F32,
            AudioData::F64(_) => SampleFormat::F64,
        }
    }
    pub fn channels(&self) -> usize {
        each!(self, v => v.len())
    }
    /// Samples per channel.
    pub fn samples(&self) -> usize {
        each!(self, v => v.first().map_or(0, |c| c.len()))
    }
    /// Keep only `[start, start+len)` of every channel.
    pub fn slice(&self, start: usize, len: usize) -> AudioData {
        macro_rules! sl {
            ($v:expr, $ctor:path) => {
                $ctor(
                    $v.iter()
                        .map(|c| {
                            let s = start.min(c.len());
                            let e = (start + len).min(c.len());
                            c[s..e].to_vec()
                        })
                        .collect(),
                )
            };
        }
        match self {
            AudioData::U8(v) => sl!(v, AudioData::U8),
            AudioData::S16(v) => sl!(v, AudioData::S16),
            AudioData::S32(v) => sl!(v, AudioData::S32),
            AudioData::F32(v) => sl!(v, AudioData::F32),
            AudioData::F64(v) => sl!(v, AudioData::F64),
        }
    }
    /// Append the samples of `other` (must be the same format and channel count).
    pub fn append(&mut self, other: &AudioData) -> Result<()> {
        macro_rules! ap {
            ($a:expr, $b:expr) => {{
                if $a.len() != $b.len() {
                    return Err(Error::invalid("channel count mismatch"));
                }
                for (x, y) in $a.iter_mut().zip($b.iter()) {
                    x.extend_from_slice(y);
                }
                Ok(())
            }};
        }
        match (self, other) {
            (AudioData::U8(a), AudioData::U8(b)) => ap!(a, b),
            (AudioData::S16(a), AudioData::S16(b)) => ap!(a, b),
            (AudioData::S32(a), AudioData::S32(b)) => ap!(a, b),
            (AudioData::F32(a), AudioData::F32(b)) => ap!(a, b),
            (AudioData::F64(a), AudioData::F64(b)) => ap!(a, b),
            _ => Err(Error::invalid("sample format mismatch")),
        }
    }
    /// Remove the first `n` samples of every channel.
    pub fn drain_front(&mut self, n: usize) {
        each!(self, v => for c in v.iter_mut() {
            let n = n.min(c.len());
            c.drain(..n);
        })
    }

    /// Convert to another sample format (no-op clone if identical).
    pub fn convert(&self, to: SampleFormat) -> AudioData {
        if self.format() == to {
            return self.clone();
        }
        match to {
            SampleFormat::F32 => AudioData::F32(self.to_f32()),
            SampleFormat::F64 => AudioData::F64(self.to_f64()),
            SampleFormat::S16 => AudioData::S16(self.to_s16()),
            SampleFormat::S32 => AudioData::S32(self.to_s32()),
            SampleFormat::U8 => AudioData::U8(self.to_u8()),
        }
    }

    /// Convert to another sample format the way libswresample does, for one block of
    /// samples that ffmpeg would convert in one call (one frame at the end of its
    /// filter graph, one output block of `aresample`).
    ///
    /// Differs from [`AudioData::convert`] only from floating point to integers:
    /// values are rounded to the nearest integer with ties to even (`lrint`) and
    /// clipped; from `f64` without a detour through `f32`.
    ///
    /// On AArch64 ffmpeg converts `f32` to 16 bits with NEON code that does not round
    /// like its C code, and uses it for the samples up to the last multiple of 16 of
    /// each block. It rounds ties upwards; and when the source is planar float
    /// (`planar`) with more than one channel it does not round at all but truncates
    /// (`floor(x · 32768)` for all but tiny negative remainders). Both are reproduced
    /// there, so that the output has the bits of an ffmpeg running on the same kind
    /// of CPU.
    pub fn convert_swr(&self, to: SampleFormat, planar: bool) -> AudioData {
        self.convert_swr_blocks(to, &[], planar)
    }

    /// [`AudioData::convert_swr`] for several blocks in a row with the given lengths
    /// (samples after the last listed block form one more block).
    pub fn convert_swr_blocks(&self, to: SampleFormat, blocks: &[u32], planar: bool) -> AudioData {
        match (self, to) {
            (AudioData::F32(v), SampleFormat::S16) => AudioData::S16(swr_f32_to_s16(v, blocks, planar)),
            (AudioData::F32(v), SampleFormat::S32) => AudioData::S32(swr_f32_to_s32(v)),
            (AudioData::F32(v), SampleFormat::U8) => {
                AudioData::U8(map(v, |s| (rint_clamped((s * 128.0f32) as f64, -128.0, 127.0) + 128) as u8))
            }
            (AudioData::F64(v), SampleFormat::S16) => AudioData::S16(v.iter().map(|c| swr_f64_to_s16(c)).collect()),
            (AudioData::F64(v), SampleFormat::S32) => AudioData::S32(v.iter().map(|c| swr_f64_to_s32(c)).collect()),
            (AudioData::F64(v), SampleFormat::U8) => {
                AudioData::U8(map(v, |s| (rint_clamped(s * 128.0, -128.0, 127.0) + 128) as u8))
            }
            _ => self.convert(to),
        }
    }

    pub fn to_f32(&self) -> Vec<Vec<f32>> {
        match self {
            AudioData::U8(v) => map(v, |s| (s as f32 - 128.0) / 128.0),
            AudioData::S16(v) => map(v, |s| s as f32 / 32768.0),
            AudioData::S32(v) => map(v, |s| s as f32 / 2147483648.0),
            AudioData::F32(v) => v.clone(),
            AudioData::F64(v) => map(v, |s| s as f32),
        }
    }
    pub fn to_f64(&self) -> Vec<Vec<f64>> {
        match self {
            AudioData::U8(v) => map(v, |s| (s as f64 - 128.0) / 128.0),
            AudioData::S16(v) => map(v, |s| s as f64 / 32768.0),
            AudioData::S32(v) => map(v, |s| s as f64 / 2147483648.0),
            AudioData::F32(v) => map(v, |s| s as f64),
            AudioData::F64(v) => v.clone(),
        }
    }
    pub fn to_s16(&self) -> Vec<Vec<i16>> {
        match self {
            AudioData::U8(v) => map(v, |s| ((s as i16) - 128) << 8),
            AudioData::S16(v) => v.clone(),
            AudioData::S32(v) => map(v, |s| (s >> 16) as i16),
            AudioData::F32(v) => map(v, f32_to_s16),
            AudioData::F64(v) => map(v, |s| f32_to_s16(s as f32)),
        }
    }
    pub fn to_s32(&self) -> Vec<Vec<i32>> {
        match self {
            AudioData::U8(v) => map(v, |s| ((s as i32) - 128) << 24),
            AudioData::S16(v) => map(v, |s| (s as i32) << 16),
            AudioData::S32(v) => v.clone(),
            AudioData::F32(v) => map(v, |s| f64_to_s32(s as f64)),
            AudioData::F64(v) => map(v, f64_to_s32),
        }
    }
    pub fn to_u8(&self) -> Vec<Vec<u8>> {
        match self {
            AudioData::U8(v) => v.clone(),
            AudioData::S16(v) => map(v, |s| ((s >> 8) + 128) as u8),
            AudioData::S32(v) => map(v, |s| ((s >> 24) + 128) as u8),
            AudioData::F32(v) => map(v, |s| ((s * 128.0).round().clamp(-128.0, 127.0) as i32 + 128) as u8),
            AudioData::F64(v) => map(v, |s| ((s * 128.0).round().clamp(-128.0, 127.0) as i32 + 128) as u8),
        }
    }
}

#[inline]
pub fn f32_to_s16(s: f32) -> i16 {
    (s * 32768.0).round().clamp(-32768.0, 32767.0) as i16
}
/// `f32` to 16 bits as libswresample converts blocks of the given lengths (see
/// [`AudioData::convert_swr_blocks`]).
fn swr_f32_to_s16(planes: &[Vec<f32>], blocks: &[u32], planar: bool) -> Vec<Vec<i16>> {
    let rint = |s: f32| (s * 32768.0).round_ties_even().clamp(-32768.0, 32767.0) as i16;
    #[cfg(target_arch = "aarch64")]
    {
        let rounding = planes.len() == 1 || !planar;
        let simd = |s: f32| {
            // to Q31, truncating towards zero and saturating
            let q = (s as f64 * 2147483648.0) as i32;
            if rounding {
                // rounding, saturating narrowing shift
                ((q as i64 + 0x8000) >> 16).clamp(-32768, 32767) as i16
            } else {
                // the upper half of the word
                (q >> 16) as i16
            }
        };
        planes
            .iter()
            .map(|c| {
                let mut out = Vec::with_capacity(c.len());
                let mut rest = &c[..];
                let mut lens = blocks.iter().map(|b| *b as usize);
                while !rest.is_empty() {
                    let n = lens.next().unwrap_or(rest.len()).min(rest.len());
                    let (block, tail) = rest.split_at(n);
                    let vec = n & !15;
                    let at = out.len();
                    out.resize(at + vec, 0);
                    swr_neon_f32_to_s16(&block[..vec], &mut out[at..], rounding);
                    debug_assert!(block[..vec].iter().zip(&out[at..]).all(|(&s, &o)| simd(s) == o));
                    out.extend(block[vec..].iter().map(|&s| rint(s)));
                    rest = tail;
                }
                out
            })
            .collect()
    }
    #[cfg(target_arch = "x86_64")]
    {
        let _ = (blocks, planar, rint);
        planes.iter().map(|c| x86::f32_to_s16(c)).collect()
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let _ = (blocks, planar);
        map(planes, rint)
    }
}

/// `x` rounded to the nearest integer (ties to even) and clipped to `lo..=hi`, which
/// are integers; 0 for NaN.
#[doc(hidden)]
#[inline(always)]
pub fn rint_clamped(x: f64, lo: f64, hi: f64) -> i32 {
    #[cfg(target_arch = "x86_64")]
    {
        // one instruction where `round_ties_even` is a call into the C library
        // (rounding instructions are not part of the x86-64 baseline)
        if x.is_nan() {
            return 0;
        }
        // SAFETY: SSE2 is part of the x86-64 baseline. The conversion rounds as the
        // rounding mode says, which is to nearest (ties to even) in a Rust program.
        unsafe { core::arch::x86_64::_mm_cvtsd_si32(core::arch::x86_64::_mm_set_sd(x.clamp(lo, hi))) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        x.round_ties_even().clamp(lo, hi) as i32
    }
}

/// `f64` to 32 bits as libswresample does it: `s · 2^31` rounded to the nearest integer
/// (ties to even) and clipped; 0 for NaN. Two samples to a vector operation where the
/// CPU has one that rounds like that.
fn swr_f64_to_s32(src: &[f64]) -> Vec<i32> {
    let one = |s: f64| rint_clamped(s * 2147483648.0, -2147483648.0, 2147483647.0);
    let mut out: Vec<i32> = Vec::with_capacity(src.len());
    let vec = src.len() & !1;
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is part of the AArch64 baseline; `i + 2 <= vec` for the source and
    // for the capacity of `out`, whose length is set to what has been written.
    unsafe {
        use core::arch::aarch64::*;
        let scale = vdupq_n_f64(2147483648.0);
        for i in (0..vec).step_by(2) {
            // to 64 bits rounding to nearest (saturating, 0 for NaN), then narrowed
            // with saturation: the clip
            let v = vcvtnq_s64_f64(vmulq_f64(vld1q_f64(src.as_ptr().add(i)), scale));
            vst1_s32(out.as_mut_ptr().add(i), vqmovn_s64(v));
        }
        out.set_len(vec);
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE2 is part of the x86-64 baseline; the rest as above.
    unsafe {
        use core::arch::x86_64::*;
        let (scale, lo, hi) = (_mm_set1_pd(2147483648.0), _mm_set1_pd(-2147483648.0), _mm_set1_pd(2147483647.0));
        for i in (0..vec).step_by(2) {
            let v = _mm_mul_pd(_mm_loadu_pd(src.as_ptr().add(i)), scale);
            // NaN becomes 0, then the clip (the bounds are integers) and the rounding
            let v = _mm_and_pd(v, _mm_cmpord_pd(v, v));
            let r = _mm_cvtpd_epi32(_mm_max_pd(_mm_min_pd(v, hi), lo));
            _mm_storel_epi64(out.as_mut_ptr().add(i) as *mut __m128i, r);
        }
        out.set_len(vec);
    }
    // the rest, or all of it where there is no such operation
    let done = out.len().min(vec);
    out.extend(src[done..].iter().map(|s| one(*s)));
    out
}

/// `f64` to 16 bits the same way.
fn swr_f64_to_s16(src: &[f64]) -> Vec<i16> {
    let one = |s: f64| rint_clamped(s * 32768.0, -32768.0, 32767.0) as i16;
    let mut out: Vec<i16> = Vec::with_capacity(src.len());
    let vec = src.len() & !3;
    #[cfg(target_arch = "aarch64")]
    // SAFETY: as in `swr_f64_to_s32`, four samples at a time.
    unsafe {
        use core::arch::aarch64::*;
        let scale = vdupq_n_f64(32768.0);
        for i in (0..vec).step_by(4) {
            let p = src.as_ptr().add(i);
            let a = vqmovn_s64(vcvtnq_s64_f64(vmulq_f64(vld1q_f64(p), scale)));
            let b = vqmovn_s64(vcvtnq_s64_f64(vmulq_f64(vld1q_f64(p.add(2)), scale)));
            vst1_s16(out.as_mut_ptr().add(i), vqmovn_s32(vcombine_s32(a, b)));
        }
        out.set_len(vec);
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: as in `swr_f64_to_s32`, four samples at a time.
    unsafe {
        use core::arch::x86_64::*;
        let (scale, lo, hi) = (_mm_set1_pd(32768.0), _mm_set1_pd(-32768.0), _mm_set1_pd(32767.0));
        let conv = |p: *const f64| {
            let v = _mm_mul_pd(_mm_loadu_pd(p), scale);
            let v = _mm_and_pd(v, _mm_cmpord_pd(v, v));
            _mm_cvtpd_epi32(_mm_max_pd(_mm_min_pd(v, hi), lo))
        };
        for i in (0..vec).step_by(4) {
            let p = src.as_ptr().add(i);
            let r = _mm_unpacklo_epi64(conv(p), conv(p.add(2)));
            _mm_storel_epi64(out.as_mut_ptr().add(i) as *mut __m128i, _mm_packs_epi32(r, r));
        }
        out.set_len(vec);
    }
    // the rest, or all of it where there is no such operation
    let done = out.len().min(vec);
    out.extend(src[done..].iter().map(|s| one(*s)));
    out
}

/// `f32` to 32 bits as libswresample does it: the product is formed in single
/// precision, rounded to the nearest integer (ties to even) and clipped.
fn swr_f32_to_s32(planes: &[Vec<f32>]) -> Vec<Vec<i32>> {
    #[cfg(target_arch = "x86_64")]
    {
        planes.iter().map(|c| x86::f32_to_s32(c)).collect()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        map(planes, |s| (s * 2147483648.0f32).round_ties_even().clamp(-2147483648.0, 2147483647.0) as i32)
    }
}

/// Float to integer conversions with SSE2 (part of the x86-64 baseline): the packed
/// conversion rounds to the nearest integer, ties to even, where the portable
/// `round_ties_even` is a call into the C library per sample.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use core::arch::x86_64::*;

    /// `(s · 32768)` rounded and clipped to 16 bits; 0 for NaN.
    pub(super) fn f32_to_s16(src: &[f32]) -> Vec<i16> {
        let n = src.len();
        let mut out = vec![0i16; n];
        let vec = n & !7;
        // SAFETY: SSE2 is part of the x86-64 baseline; `i + 8 <= vec <= n` for both
        // slices.
        unsafe {
            let (scale, lo, hi) = (_mm_set1_ps(32768.0), _mm_set1_ps(-32768.0), _mm_set1_ps(32767.0));
            let conv = |p: *const f32| {
                let v = _mm_mul_ps(_mm_loadu_ps(p), scale);
                // NaN becomes 0, then the clip (both bounds are integers, so clipping
                // before rounding gives what rounding before clipping gives)
                let v = _mm_and_ps(v, _mm_cmpord_ps(v, v));
                _mm_cvtps_epi32(_mm_max_ps(_mm_min_ps(v, hi), lo))
            };
            let mut i = 0;
            while i < vec {
                let p = src.as_ptr().add(i);
                let packed = _mm_packs_epi32(conv(p), conv(p.add(4)));
                _mm_storeu_si128(out.as_mut_ptr().add(i) as *mut __m128i, packed);
                i += 8;
            }
        }
        for (o, s) in out[vec..].iter_mut().zip(&src[vec..]) {
            *o = super::rint_clamped((*s * 32768.0) as f64, -32768.0, 32767.0) as i16;
        }
        out
    }

    /// `(s · 2^31)`, formed in single precision, rounded and clipped to 32 bits; 0 for
    /// NaN.
    pub(super) fn f32_to_s32(src: &[f32]) -> Vec<i32> {
        let n = src.len();
        let mut out = vec![0i32; n];
        let vec = n & !3;
        // SAFETY: as above, with `i + 4 <= vec <= n`.
        unsafe {
            let scale = _mm_set1_ps(2147483648.0);
            let mut i = 0;
            while i < vec {
                let v = _mm_mul_ps(_mm_loadu_ps(src.as_ptr().add(i)), scale);
                let v = _mm_and_ps(v, _mm_cmpord_ps(v, v));
                // out of range converts to 0x8000_0000: right below the range, and
                // turned into 0x7fff_ffff above it
                let over = _mm_castps_si128(_mm_cmpge_ps(v, scale));
                let r = _mm_xor_si128(_mm_cvtps_epi32(v), over);
                _mm_storeu_si128(out.as_mut_ptr().add(i) as *mut __m128i, r);
                i += 4;
            }
        }
        for (o, s) in out[vec..].iter_mut().zip(&src[vec..]) {
            *o = super::rint_clamped((*s * 2147483648.0f32) as f64, -2147483648.0, 2147483647.0);
        }
        out
    }
}

/// The arithmetic of ffmpeg's NEON float to 16-bit conversion: to Q31 truncating and
/// saturating, then the upper half, rounded (saturating) or not. `src.len()` is a
/// multiple of four.
#[cfg(target_arch = "aarch64")]
fn swr_neon_f32_to_s16(src: &[f32], dst: &mut [i16], rounding: bool) {
    use core::arch::aarch64::*;
    for (s, d) in src.chunks_exact(4).zip(dst.chunks_exact_mut(4)) {
        // SAFETY: NEON is part of the AArch64 baseline; both chunks hold four elements.
        unsafe {
            let q = vcvtq_n_s32_f32::<31>(vld1q_f32(s.as_ptr()));
            let h = if rounding { vqrshrn_n_s32::<16>(q) } else { vshrn_n_s32::<16>(q) };
            vst1_s16(d.as_mut_ptr(), h);
        }
    }
}

#[inline]
pub fn f64_to_s32(s: f64) -> i32 {
    (s * 2147483648.0).round().clamp(-2147483648.0, 2147483647.0) as i32
}

fn map<A: Copy, B>(v: &[Vec<A>], f: impl Fn(A) -> B + Copy) -> Vec<Vec<B>> {
    v.iter().map(|c| c.iter().map(|&s| f(s)).collect()).collect()
}

/// Interleave planar channels into one buffer.
pub fn interleave<T: Copy>(planes: &[Vec<T>]) -> Vec<T> {
    let ch = planes.len();
    if ch == 0 {
        return Vec::new();
    }
    if ch == 1 {
        return planes[0].clone();
    }
    let n = planes.iter().map(|p| p.len()).min().unwrap_or(0);
    let mut out = Vec::with_capacity(n * ch);
    for i in 0..n {
        for p in planes {
            out.push(p[i]);
        }
    }
    out
}

/// Split an interleaved buffer into planar channels.
pub fn deinterleave<T: Copy>(data: &[T], channels: usize) -> Vec<Vec<T>> {
    if channels == 0 {
        return Vec::new();
    }
    if channels == 1 {
        return vec![data.to_vec()];
    }
    let n = data.len() / channels;
    let mut out: Vec<Vec<T>> = (0..channels).map(|_| Vec::with_capacity(n)).collect();
    for frame in data.chunks_exact(channels) {
        for (c, &s) in frame.iter().enumerate() {
            out[c].push(s);
        }
    }
    out
}

#[cfg(test)]
mod swr_conversion_tests {
    use super::*;

    /// Away from the AArch64 block rule: nearest with ties to even, clipped, and
    /// doubles without a detour through single precision.
    #[test]
    fn rounds_like_lrint() {
        let step = 1.0 / 32768.0f32;
        // short blocks (below 16 samples) are converted by the C code on every CPU
        let x = vec![vec![0.5 * step, 1.5 * step, 2.5 * step, -0.5 * step, -1.5 * step, 1.0, -1.0, 2.0, -2.0, 0.3]];
        let AudioData::S16(y) = AudioData::F32(x.clone()).convert_swr(SampleFormat::S16, true) else { panic!() };
        assert_eq!(y[0], [0, 2, 2, 0, -2, 32767, -32768, 32767, -32768, 9830]);
        // the general conversion rounds halves away from zero
        let AudioData::S16(z) = AudioData::F32(x).convert(SampleFormat::S16) else { panic!() };
        assert_eq!(z[0][..5], [1, 2, 3, -1, -2]);

        let d = vec![vec![0.5 / 32768.0, 1.5 / 32768.0, (0.5 + 1e-9) / 32768.0, 1.0, -1.0, 1.0 - 1e-12]];
        let AudioData::S16(y) = AudioData::F64(d.clone()).convert_swr(SampleFormat::S16, false) else { panic!() };
        assert_eq!(y[0], [0, 2, 1, 32767, -32768, 32767]);
        let AudioData::S32(y) = AudioData::F64(d).convert_swr(SampleFormat::S32, false) else { panic!() };
        assert_eq!(y[0][3..], [i32::MAX, i32::MIN, 2147483647]);
        let AudioData::S32(y) =
            AudioData::F32(vec![vec![1.0, -1.0, 0.25, 3.0e-10]]).convert_swr(SampleFormat::S32, false)
        else {
            panic!()
        };
        assert_eq!(y[0], [i32::MAX, i32::MIN, 1 << 29, 1]);
        let AudioData::U8(y) =
            AudioData::F32(vec![vec![0.0, 1.0, -1.0, 0.5 / 128.0, 1.5 / 128.0]]).convert_swr(SampleFormat::U8, false)
        else {
            panic!()
        };
        assert_eq!(y[0], [128, 255, 0, 128, 130]);
        // integers and same-format data pass through the general conversion
        let i = AudioData::S16(vec![vec![1, -2, 3]]);
        assert_eq!(i.convert_swr(SampleFormat::S16, false), i);
    }

    /// The conversions to integers against their definition (rounding to the nearest
    /// integer, ties to even, then clipping; NaN is 0), whatever instructions compute
    /// them: lengths that reach the vector code and its remainder, ties, the limits.
    #[test]
    fn swr_rounding_is_the_definition() {
        let mut x: Vec<f32> = vec![0.0, -0.0, 1.0, -1.0, 0.999_999_94, -0.999_999_94, 1.5, -1.5, 3.0e9, -3.0e9, 1e-9];
        x.extend([f32::NAN, f32::INFINITY, f32::NEG_INFINITY, f32::MAX, f32::MIN, f32::MIN_POSITIVE]);
        x.extend((-40..40).map(|i| (i as f32 + 0.5) / 32768.0));
        x.extend((-40..40).map(|i| (i as f32 * 2.0 + 1.0) / 4294967296.0));
        x.extend((0..3).map(|i| 0.999_969_5 + i as f32 * 1e-6));
        let mut state = 0x2545_f491_4f6c_dd1du64;
        x.extend((0..997).map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 40) as f32 / 8388608.0 - 1.0) * 1.2
        }));
        for n in [x.len(), x.len() - 1, x.len() - 5, 9, 3, 1, 0] {
            let f = &x[..n];
            let d: Vec<f64> = f.iter().map(|v| *v as f64 * 1.000_000_1).collect();
            let s32 =
                |v: f64| if v.is_nan() { 0 } else { v.round_ties_even().clamp(-2147483648.0, 2147483647.0) as i32 };
            let s16 = |v: f64| s32(v).clamp(-32768, 32767) as i16;
            match AudioData::F32(vec![f.to_vec()]).convert_swr(SampleFormat::S32, false) {
                AudioData::S32(p) => {
                    let want: Vec<i32> = f.iter().map(|v| s32((v * 2147483648.0f32) as f64)).collect();
                    assert_eq!(p[0], want, "f32 to s32, {n} samples");
                }
                _ => panic!(),
            }
            match AudioData::F64(vec![d.clone()]).convert_swr(SampleFormat::S32, false) {
                AudioData::S32(p) => assert_eq!(p[0], d.iter().map(|v| s32(v * 2147483648.0)).collect::<Vec<_>>()),
                _ => panic!(),
            }
            match AudioData::F64(vec![d.clone()]).convert_swr(SampleFormat::S16, false) {
                AudioData::S16(p) => assert_eq!(p[0], d.iter().map(|v| s16(v * 32768.0)).collect::<Vec<_>>()),
                _ => panic!(),
            }
            // AArch64 follows ffmpeg's NEON code for 16 bits (see the next test)
            if !cfg!(target_arch = "aarch64") {
                match AudioData::F32(vec![f.to_vec()]).convert_swr(SampleFormat::S16, false) {
                    AudioData::S16(p) => {
                        let want: Vec<i16> = f.iter().map(|v| s16((v * 32768.0f32) as f64)).collect();
                        assert_eq!(p[0], want, "f32 to s16, {n} samples");
                    }
                    _ => panic!(),
                }
            }
        }
    }

    /// Blocks of 16 samples and more: on AArch64 ffmpeg's NEON code converts all but
    /// the last `len % 16` samples of every block, truncating when the source is
    /// planar with several channels and rounding halves up otherwise; other CPUs round
    /// to nearest even throughout.
    #[test]
    fn blocks_follow_the_cpu_of_ffmpeg() {
        let step = 1.0 / 32768.0f32;
        let plane: Vec<f32> = (0..40).map(|i| (i as f32 + 0.75) * step * if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
        let halves: Vec<f32> = (0..40).map(|i| (i as f32 + 0.5) * step).collect();
        let s16 = |d: AudioData| match d {
            AudioData::S16(p) => p,
            _ => panic!(),
        };
        let nearest = |v: f32| (v * 32768.0).round_ties_even() as i16;
        let stereo = AudioData::F32(vec![plane.clone(), halves.clone()]);
        let y = s16(stereo.convert_swr_blocks(SampleFormat::S16, &[20, 20], true));
        let z = s16(stereo.convert_swr_blocks(SampleFormat::S16, &[], true));
        let packed = s16(stereo.convert_swr_blocks(SampleFormat::S16, &[], false));
        let mono = s16(AudioData::F32(vec![halves.clone()]).convert_swr_blocks(SampleFormat::S16, &[], true));
        for i in 0..40 {
            let floor = (plane[i] * 32768.0).floor() as i16;
            if cfg!(target_arch = "aarch64") {
                // two blocks of 20: 16 by NEON, 4 by the C code; one block of 40: 32 and 8
                assert_eq!(y[0][i], if i % 20 < 16 { floor } else { nearest(plane[i]) }, "sample {i}");
                assert_eq!(z[0][i], if i < 32 { floor } else { nearest(plane[i]) }, "sample {i}");
                // rounding variants: halves go up
                let up = if i < 32 { i as i16 + 1 } else { nearest(halves[i]) };
                assert_eq!(packed[1][i], up, "sample {i}");
                assert_eq!(mono[0][i], up, "sample {i}");
            } else {
                for got in [y[0][i], z[0][i], packed[0][i]] {
                    assert_eq!(got, nearest(plane[i]), "sample {i}");
                }
                assert_eq!(mono[0][i], nearest(halves[i]), "sample {i}");
            }
        }
        // extremes saturate either way
        let wild = vec![f32::INFINITY, f32::NEG_INFINITY, 1.0, -1.0, 0.999_99, -0.999_99, 3.0, -3.0];
        let wild: Vec<f32> = wild.iter().cycle().take(64).copied().collect();
        for planar in [false, true] {
            let y = s16(AudioData::F32(vec![wild.clone(), wild.clone()]).convert_swr(SampleFormat::S16, planar));
            for (i, v) in y[0].iter().enumerate() {
                match i % 8 {
                    0 | 2 | 6 => assert_eq!(*v, 32767),
                    1 | 3 | 7 => assert_eq!(*v, -32768),
                    4 => assert!(*v >= 32766),
                    _ => assert!(*v <= -32767),
                }
            }
        }
    }
}
