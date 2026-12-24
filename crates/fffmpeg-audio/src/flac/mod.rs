//! FLAC: codec (decoder + encoder), native container and shared bitstream helpers.
//!
//! Written from the FLAC specification (RFC 9639). The helpers in this module
//! ([`StreamInfo`], [`FrameHeader`], [`parse_frame_header`]) are public so that other
//! containers (MP4 `dfLa`, Matroska, Ogg) can reuse them.
use crate::util::crc8;
use fffmpeg_core::{Error, Result};
use std::sync::Mutex;

#[cfg(test)]
pub(crate) mod codec_tests;
pub mod decoder;
pub mod encoder;
pub mod format;

pub use crate::util::{crc16, crc8 as frame_header_crc8};

/// Size of the STREAMINFO metadata block body (the `flac` codec extradata).
pub const STREAMINFO_SIZE: usize = 34;

/// The STREAMINFO metadata block.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StreamInfo {
    pub min_block_size: u16,
    pub max_block_size: u16,
    /// Bytes, 0 = unknown.
    pub min_frame_size: u32,
    /// Bytes, 0 = unknown.
    pub max_frame_size: u32,
    pub sample_rate: u32,
    pub channels: u8,
    pub bits_per_sample: u8,
    /// Samples per channel, 0 = unknown.
    pub total_samples: u64,
    /// MD5 of the unencoded audio, all zero = unknown.
    pub md5: [u8; 16],
}

impl StreamInfo {
    /// Parse the 34 byte block body.
    pub fn parse(d: &[u8]) -> Result<StreamInfo> {
        if d.len() < STREAMINFO_SIZE {
            return Err(Error::invalid("FLAC STREAMINFO is too short"));
        }
        let packed = u64::from_be_bytes([d[10], d[11], d[12], d[13], d[14], d[15], d[16], d[17]]);
        let mut md5 = [0u8; 16];
        md5.copy_from_slice(&d[18..34]);
        let si = StreamInfo {
            min_block_size: u16::from_be_bytes([d[0], d[1]]),
            max_block_size: u16::from_be_bytes([d[2], d[3]]),
            min_frame_size: u32::from_be_bytes([0, d[4], d[5], d[6]]),
            max_frame_size: u32::from_be_bytes([0, d[7], d[8], d[9]]),
            sample_rate: (packed >> 44) as u32,
            channels: ((packed >> 41) & 7) as u8 + 1,
            bits_per_sample: ((packed >> 36) & 31) as u8 + 1,
            total_samples: packed & 0xf_ffff_ffff,
            md5,
        };
        if si.bits_per_sample < 4 {
            return Err(Error::invalid("FLAC STREAMINFO: invalid bit depth"));
        }
        Ok(si)
    }

    /// Find and parse STREAMINFO in codec extradata: either the bare 34 byte block or
    /// a full `fLaC` header (marker + metadata block header + block).
    pub fn from_extradata(extradata: &[u8]) -> Result<StreamInfo> {
        StreamInfo::parse(streaminfo_bytes(extradata).ok_or_else(|| Error::invalid("missing FLAC STREAMINFO"))?)
    }

    /// Serialise the block body.
    pub fn to_bytes(&self) -> [u8; STREAMINFO_SIZE] {
        let mut o = [0u8; STREAMINFO_SIZE];
        o[0..2].copy_from_slice(&self.min_block_size.to_be_bytes());
        o[2..4].copy_from_slice(&self.max_block_size.to_be_bytes());
        o[4..7].copy_from_slice(&self.min_frame_size.min(0xff_ffff).to_be_bytes()[1..]);
        o[7..10].copy_from_slice(&self.max_frame_size.min(0xff_ffff).to_be_bytes()[1..]);
        let packed = ((self.sample_rate as u64 & 0xf_ffff) << 44)
            | ((self.channels.clamp(1, 8) as u64 - 1) << 41)
            | ((self.bits_per_sample.clamp(1, 32) as u64 - 1) << 36)
            | (self.total_samples & 0xf_ffff_ffff);
        o[10..18].copy_from_slice(&packed.to_be_bytes());
        o[18..34].copy_from_slice(&self.md5);
        o
    }
}

/// Locate the 34 STREAMINFO bytes inside codec extradata.
pub fn streaminfo_bytes(extradata: &[u8]) -> Option<&[u8]> {
    if extradata.len() >= 8 + STREAMINFO_SIZE && &extradata[..4] == b"fLaC" {
        return Some(&extradata[8..8 + STREAMINFO_SIZE]);
    }
    extradata.get(..STREAMINFO_SIZE)
}

/// Inter-channel decorrelation of a frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChannelAssignment {
    /// `n` independently coded channels.
    Independent(u8),
    LeftSide,
    SideRight,
    MidSide,
}

impl ChannelAssignment {
    pub fn channels(self) -> usize {
        match self {
            ChannelAssignment::Independent(n) => n as usize,
            _ => 2,
        }
    }
}

/// A decoded FLAC frame header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameHeader {
    /// Variable block size stream: `number` is a sample number, else a frame number.
    pub variable_block_size: bool,
    /// Samples per channel in this frame.
    pub block_size: u32,
    /// 0 = take from STREAMINFO.
    pub sample_rate: u32,
    pub channel_assignment: ChannelAssignment,
    /// 0 = take from STREAMINFO.
    pub bits_per_sample: u8,
    /// Frame number (fixed block size) or first sample number (variable block size).
    pub number: u64,
    /// Length of the header in bytes, including its CRC-8.
    pub header_len: usize,
}

impl FrameHeader {
    pub fn channels(&self) -> usize {
        self.channel_assignment.channels()
    }
    /// First sample of the frame. `stream_block_size` is the nominal block size of a
    /// fixed block size stream (STREAMINFO minimum block size).
    pub fn first_sample(&self, stream_block_size: u32) -> u64 {
        if self.variable_block_size {
            self.number
        } else {
            self.number * stream_block_size as u64
        }
    }
    /// Does this header fit the stream described by `si`? Used to reject false sync codes.
    pub fn matches(&self, si: &StreamInfo) -> bool {
        (self.sample_rate == 0 || si.sample_rate == 0 || self.sample_rate == si.sample_rate)
            && (self.bits_per_sample == 0 || si.bits_per_sample == 0 || self.bits_per_sample == si.bits_per_sample)
            && (si.channels == 0 || self.channels() == si.channels as usize)
            && (si.max_block_size == 0 || self.block_size <= si.max_block_size as u32)
    }
}

/// Maximum length of a frame header in bytes.
pub const MAX_FRAME_HEADER: usize = 16;

/// Cheap test for the 15 bit frame sync code + reserved bit.
#[inline]
pub fn is_sync(b0: u8, b1: u8) -> bool {
    b0 == 0xff && (b1 & 0xfe) == 0xf8
}

/// Parse and validate (CRC-8) a frame header at the start of `d`.
/// `Err(Error::Eof)` when `d` is too short to hold the complete header.
pub fn parse_frame_header(d: &[u8]) -> Result<FrameHeader> {
    let bad = |m: &str| Error::invalid(format!("FLAC frame header: {m}"));
    if d.len() < 5 {
        return Err(Error::Eof);
    }
    if !is_sync(d[0], d[1]) {
        return Err(bad("no sync code"));
    }
    let variable = d[1] & 1 != 0;
    let bs_code = d[2] >> 4;
    let sr_code = d[2] & 15;
    let ch_code = d[3] >> 4;
    let bps_code = (d[3] >> 1) & 7;
    if d[3] & 1 != 0 {
        return Err(bad("reserved bit set"));
    }
    if bs_code == 0 {
        return Err(bad("reserved block size"));
    }
    if sr_code == 15 {
        return Err(bad("invalid sample rate"));
    }
    let channel_assignment = match ch_code {
        0..=7 => ChannelAssignment::Independent(ch_code + 1),
        8 => ChannelAssignment::LeftSide,
        9 => ChannelAssignment::SideRight,
        10 => ChannelAssignment::MidSide,
        _ => return Err(bad("reserved channel assignment")),
    };
    let bits_per_sample = match bps_code {
        0 => 0,
        1 => 8,
        2 => 12,
        4 => 16,
        5 => 20,
        6 => 24,
        7 => 32,
        _ => return Err(bad("reserved sample size")),
    };
    // UTF-8 style coded number (up to 36 bits in 7 bytes).
    let lead = d[4];
    let extra = match lead {
        0x00..=0x7f => 0,
        0xc0..=0xdf => 1,
        0xe0..=0xef => 2,
        0xf0..=0xf7 => 3,
        0xf8..=0xfb => 4,
        0xfc..=0xfd => 5,
        0xfe => 6,
        _ => return Err(bad("invalid coded number")),
    };
    if !variable && extra > 5 {
        return Err(bad("frame number too large"));
    }
    let mut pos = 5 + extra;
    let tail = match bs_code {
        6 => 1,
        7 => 2,
        _ => 0,
    } + match sr_code {
        12 => 1,
        13 | 14 => 2,
        _ => 0,
    };
    if d.len() < pos + tail + 1 {
        return Err(Error::Eof);
    }
    let mut number = if extra == 0 { lead as u64 } else { (lead as u64) & (0x3f >> extra) };
    for &b in &d[5..5 + extra] {
        if b & 0xc0 != 0x80 {
            return Err(bad("invalid coded number"));
        }
        number = (number << 6) | (b & 0x3f) as u64;
    }
    let block_size = match bs_code {
        1 => 192,
        2..=5 => 576 << (bs_code - 2),
        6 => {
            pos += 1;
            d[pos - 1] as u32 + 1
        }
        7 => {
            pos += 2;
            u16::from_be_bytes([d[pos - 2], d[pos - 1]]) as u32 + 1
        }
        _ => 256 << (bs_code - 8),
    };
    let sample_rate = match sr_code {
        0 => 0,
        1 => 88200,
        2 => 176400,
        3 => 192000,
        4 => 8000,
        5 => 16000,
        6 => 22050,
        7 => 24000,
        8 => 32000,
        9 => 44100,
        10 => 48000,
        11 => 96000,
        12 => {
            pos += 1;
            d[pos - 1] as u32 * 1000
        }
        13 => {
            pos += 2;
            u16::from_be_bytes([d[pos - 2], d[pos - 1]]) as u32
        }
        _ => {
            pos += 2;
            u16::from_be_bytes([d[pos - 2], d[pos - 1]]) as u32 * 10
        }
    };
    if crc8(&d[..pos]) != d[pos] {
        return Err(bad("CRC-8 mismatch"));
    }
    Ok(FrameHeader {
        variable_block_size: variable,
        block_size,
        sample_rate,
        channel_assignment,
        bits_per_sample,
        number,
        header_len: pos + 1,
    })
}

/// Append the UTF-8 style coded frame / sample number used in frame headers.
pub fn write_coded_number(out: &mut Vec<u8>, v: u64) {
    if v < 0x80 {
        out.push(v as u8);
        return;
    }
    let bits = 64 - v.leading_zeros();
    // n continuation bytes hold 6 bits each; the lead byte holds 6 - n bits (0 for n = 6).
    let n = (1..=6).find(|&n| bits <= 6 * n + (6 - n)).unwrap_or(6);
    let lead_mark = (0xffu32 << (7 - n)) as u8;
    let lead_bits = if n == 6 { 0 } else { (v >> (6 * n)) as u8 & (0x3f >> n) };
    out.push(lead_mark | lead_bits);
    for i in (0..n).rev() {
        out.push(0x80 | ((v >> (6 * i)) & 0x3f) as u8);
    }
}

// ---------------------------------------------------------------------------------
// Encoder → muxer side channel for the final STREAMINFO
// ---------------------------------------------------------------------------------

/// A cheap fingerprint of a sequence of FLAC frames (length + CRC-16 of each frame).
///
/// The encoder only knows the final STREAMINFO (frame sizes, sample count, MD5 of
/// the audio) after its last frame, but the generic pipeline hands the muxer the
/// *initial* extradata. Both sides therefore fingerprint the frames they see; the
/// encoder publishes its final STREAMINFO under the fingerprint with
/// [`publish_final_streaminfo`] when flushed and a muxer can fetch it in its trailer
/// with [`lookup_final_streaminfo`] — it only matches when the muxer wrote exactly
/// the frames the encoder produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StreamFingerprint {
    hash: u64,
    frames: u64,
}

impl Default for StreamFingerprint {
    fn default() -> Self {
        StreamFingerprint::new()
    }
}

impl StreamFingerprint {
    pub fn new() -> StreamFingerprint {
        StreamFingerprint { hash: 0xcbf2_9ce4_8422_2325, frames: 0 }
    }
    /// Account for one complete frame.
    pub fn update(&mut self, frame: &[u8]) {
        let n = frame.len();
        let mut mix = |b: u8| {
            self.hash ^= b as u64;
            self.hash = self.hash.wrapping_mul(0x0000_0100_0000_01b3);
        };
        for b in (n as u32).to_le_bytes() {
            mix(b);
        }
        for &b in &frame[..n.min(8)] {
            mix(b);
        }
        for &b in &frame[n.saturating_sub(4)..] {
            mix(b);
        }
        self.frames += 1;
    }
    pub fn frames(&self) -> u64 {
        self.frames
    }
}

static FINAL_INFOS: Mutex<Vec<(StreamFingerprint, [u8; STREAMINFO_SIZE])>> = Mutex::new(Vec::new());

/// Publish the final STREAMINFO of an encoded stream (called by the encoder on flush).
pub fn publish_final_streaminfo(fp: StreamFingerprint, info: &StreamInfo) {
    if let Ok(mut v) = FINAL_INFOS.lock() {
        v.retain(|(f, _)| *f != fp);
        if v.len() >= 256 {
            v.remove(0);
        }
        v.push((fp, info.to_bytes()));
    }
}

/// Fetch the final STREAMINFO published for exactly this frame sequence.
pub fn lookup_final_streaminfo(fp: StreamFingerprint) -> Option<StreamInfo> {
    let v = FINAL_INFOS.lock().ok()?;
    let (_, bytes) = v.iter().find(|(f, _)| *f == fp)?;
    StreamInfo::parse(bytes).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaminfo_roundtrip() {
        let si = StreamInfo {
            min_block_size: 4096,
            max_block_size: 4096,
            min_frame_size: 14,
            max_frame_size: 13000,
            sample_rate: 44100,
            channels: 2,
            bits_per_sample: 16,
            total_samples: 0x1_2345_6789,
            md5: [7; 16],
        };
        let b = si.to_bytes();
        assert_eq!(StreamInfo::parse(&b).unwrap(), si);
        let mut full = b"fLaC\x80\0\0\x22".to_vec();
        full.extend_from_slice(&b);
        assert_eq!(StreamInfo::from_extradata(&full).unwrap(), si);
        assert!(StreamInfo::parse(&b[..20]).is_err());
    }

    #[test]
    fn coded_numbers() {
        for v in [
            0u64,
            1,
            127,
            128,
            2047,
            2048,
            65535,
            65536,
            0x1f_ffff,
            0x20_0000,
            0x3ff_ffff,
            0x400_0000,
            0x7fff_ffff,
            0x8000_0000,
            0xf_ffff_ffff,
        ] {
            let mut h = vec![0xff, 0xf9, 0xc9, 0x18];
            write_coded_number(&mut h, v);
            h.push(crc8(&h));
            let p = parse_frame_header(&h).unwrap();
            assert_eq!(p.number, v, "value {v:#x}");
            assert_eq!(p.header_len, h.len());
            assert_eq!(p.block_size, 4096);
            assert_eq!(p.sample_rate, 44100);
            assert_eq!(p.bits_per_sample, 16);
            assert_eq!(p.channel_assignment, ChannelAssignment::Independent(2));
        }
    }

    #[test]
    fn header_errors() {
        assert!(matches!(parse_frame_header(&[0xff, 0xf8]), Err(Error::Eof)));
        assert!(parse_frame_header(&[0xff, 0xf8, 0x09, 0x18, 0, 0]).is_err());
        let mut h = vec![0xff, 0xf8, 0x69, 0xa8, 0x05, 99];
        h.push(crc8(&h));
        let p = parse_frame_header(&h).unwrap();
        assert_eq!(p.block_size, 100);
        assert_eq!(p.channel_assignment, ChannelAssignment::MidSide);
        h[6] ^= 1;
        assert!(parse_frame_header(&h).is_err());
    }

    #[test]
    fn fingerprint_registry() {
        let mut a = StreamFingerprint::new();
        a.update(&[1, 2, 3, 4, 5]);
        let mut b = StreamFingerprint::new();
        b.update(&[1, 2, 3, 4, 5]);
        assert_eq!(a, b);
        b.update(&[9]);
        assert_ne!(a, b);
        let si = StreamInfo { sample_rate: 8000, channels: 1, bits_per_sample: 8, ..Default::default() };
        publish_final_streaminfo(a, &si);
        assert_eq!(lookup_final_streaminfo(b), None);
        assert_eq!(lookup_final_streaminfo(a), Some(si));
    }
}
