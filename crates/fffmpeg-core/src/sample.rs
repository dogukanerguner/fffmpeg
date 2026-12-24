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

/// ffmpeg's name of a channel mask (`5.1(side)`, `7.1`, ...), or the names of its
/// channels joined with `+`.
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
        _ => return channel_mask_names(mask).join("+"),
    };
    name.to_string()
}

/// Human readable layout name for a channel count (`mono`, `stereo`, `5.1`, ...).
pub fn channel_layout_name(channels: u16) -> String {
    match channels {
        1 => "mono".into(),
        2 => "stereo".into(),
        3 => "2.1".into(),
        4 => "quad".into(),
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
