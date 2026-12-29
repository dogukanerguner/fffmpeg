//! What ffprobe reports about an HEVC stream, read from its parameter sets: no picture is
//! decoded.
use fffmpeg_core::bits::BitReader;
use fffmpeg_core::h26x::unescape_rbsp;
use fffmpeg_core::{Error, Result};

pub const NAL_VPS: u8 = 32;
pub const NAL_SPS: u8 = 33;
pub const NAL_PPS: u8 = 34;
pub const NAL_SEI_PREFIX: u8 = 39;

/// Type of a NAL unit from its two byte header.
pub fn nal_type(nal: &[u8]) -> u8 {
    nal.first().map_or(63, |b| (b >> 1) & 0x3f)
}

/// The parameter sets of an `hvcC` box.
#[derive(Clone, Debug, Default)]
pub struct Config {
    pub nal_length_size: usize,
    pub nals: Vec<Vec<u8>>,
}

impl Config {
    pub fn parse(hvcc: &[u8]) -> Option<Config> {
        if hvcc.len() < 23 || hvcc[0] != 1 {
            return None;
        }
        let mut out = Config { nal_length_size: (hvcc[21] & 3) as usize + 1, nals: Vec::new() };
        let mut at = 23;
        for _ in 0..hvcc[22] {
            let count = u16::from_be_bytes([*hvcc.get(at + 1)?, *hvcc.get(at + 2)?]);
            at += 3;
            for _ in 0..count {
                let len = u16::from_be_bytes([*hvcc.get(at)?, *hvcc.get(at + 1)?]) as usize;
                out.nals.push(hvcc.get(at + 2..at + 2 + len)?.to_vec());
                at += 2 + len;
            }
        }
        Some(out)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sps {
    pub profile_idc: u8,
    pub level_idc: u8,
    pub chroma_format_idc: u32,
    pub bit_depth: u32,
    /// Size of the coded picture and what is left after the conformance window.
    pub coded_width: usize,
    pub coded_height: usize,
    pub width: usize,
    pub height: usize,
    /// sps_max_num_reorder_pics of the highest sub-layer.
    pub reorder: u32,
    pub sar: Option<(u32, u32)>,
    pub full_range: bool,
    pub primaries: u32,
    pub transfer: u32,
    pub matrix: u32,
    pub chroma_loc: Option<u32>,
    pub field_seq: bool,
}

const SAR: [(u32, u32); 17] = [
    (0, 1),
    (1, 1),
    (12, 11),
    (10, 11),
    (16, 11),
    (40, 33),
    (24, 11),
    (20, 11),
    (32, 11),
    (80, 33),
    (18, 11),
    (15, 11),
    (64, 33),
    (160, 99),
    (4, 3),
    (3, 2),
    (2, 1),
];

fn bad() -> Error {
    Error::InvalidData("HEVC parameter set".into())
}

/// Skips one short term reference picture set; returns its number of pictures.
fn skip_st_rps(r: &mut BitReader, idx: usize, counts: &[u32]) -> Result<u32> {
    let inter = idx != 0 && r.read_bit()?;
    if inter {
        // in a parameter set the reference is always the set before
        let reference = *counts.get(idx - 1).ok_or_else(bad)?;
        r.read_bit()?;
        r.read_ue()?;
        let mut n = 0;
        for _ in 0..=reference {
            let used = r.read_bit()?;
            let delta = used || r.read_bit()?;
            n += delta as u32;
        }
        Ok(n)
    } else {
        let negative = r.read_ue()?;
        let positive = r.read_ue()?;
        if negative > 16 || positive > 16 {
            return Err(bad());
        }
        for _ in 0..negative + positive {
            r.read_ue()?;
            r.read_bit()?;
        }
        Ok(negative + positive)
    }
}

fn skip_scaling_lists(r: &mut BitReader) -> Result<()> {
    for size_id in 0..4u32 {
        let step = if size_id == 3 { 3 } else { 1 };
        let mut matrix = 0;
        while matrix < 6 {
            if !r.read_bit()? {
                r.read_ue()?;
            } else {
                let coefs = 64.min(1u32 << (4 + (size_id << 1)));
                if size_id > 1 {
                    r.read_se()?;
                }
                for _ in 0..coefs {
                    r.read_se()?;
                }
            }
            matrix += step;
        }
    }
    Ok(())
}

/// Parse a sequence parameter set NAL unit (with its two byte header).
pub fn parse_sps(nal: &[u8]) -> Result<Sps> {
    let rbsp = unescape_rbsp(nal.get(2..).unwrap_or(&[]));
    let mut r = BitReader::new(&rbsp);
    let mut s = Sps { primaries: 2, transfer: 2, matrix: 2, ..Default::default() };
    r.read(4)?;
    let sub_layers = r.read(3)? as usize;
    r.read_bit()?;
    // profile_tier_level
    s.profile_idc = (r.read(8)? & 0x1f) as u8;
    r.read(32)?;
    r.read(32)?;
    r.read(16)?;
    s.level_idc = r.read(8)? as u8;
    let mut present = Vec::new();
    for _ in 0..sub_layers {
        present.push((r.read_bit()?, r.read_bit()?));
    }
    if sub_layers > 0 {
        for _ in sub_layers..8 {
            r.read(2)?;
        }
    }
    for (profile, level) in present {
        if profile {
            r.read(32)?;
            r.read(32)?;
            r.read(24)?;
        }
        if level {
            r.read(8)?;
        }
    }
    r.read_ue()?;
    s.chroma_format_idc = r.read_ue()?;
    if s.chroma_format_idc > 3 {
        return Err(bad());
    }
    if s.chroma_format_idc == 3 {
        r.read_bit()?;
    }
    s.coded_width = r.read_ue()? as usize;
    s.coded_height = r.read_ue()? as usize;
    let (mut left, mut right, mut top, mut bottom) = (0, 0, 0, 0);
    if r.read_bit()? {
        let (sub_w, sub_h) = match s.chroma_format_idc {
            1 => (2, 2),
            2 => (2, 1),
            _ => (1, 1),
        };
        left = r.read_ue()? as usize * sub_w;
        right = r.read_ue()? as usize * sub_w;
        top = r.read_ue()? as usize * sub_h;
        bottom = r.read_ue()? as usize * sub_h;
    }
    s.width = s.coded_width.saturating_sub(left + right);
    s.height = s.coded_height.saturating_sub(top + bottom);
    s.bit_depth = 8 + r.read_ue()?.min(8);
    r.read_ue()?;
    let log2_max_poc = r.read_ue()?.min(12) + 4;
    let all_layers = r.read_bit()?;
    for _ in if all_layers { 0 } else { sub_layers }..=sub_layers {
        r.read_ue()?;
        s.reorder = r.read_ue()?;
        r.read_ue()?;
    }
    for _ in 0..6 {
        r.read_ue()?;
    }
    if r.read_bit()? && r.read_bit()? {
        skip_scaling_lists(&mut r)?;
    }
    r.read(2)?;
    if r.read_bit()? {
        r.read(8)?;
        r.read_ue()?;
        r.read_ue()?;
        r.read_bit()?;
    }
    let sets = r.read_ue()? as usize;
    if sets > 64 {
        return Err(bad());
    }
    let mut counts = Vec::with_capacity(sets);
    for i in 0..sets {
        let n = skip_st_rps(&mut r, i, &counts)?;
        counts.push(n);
    }
    if r.read_bit()? {
        let n = r.read_ue()?;
        if n > 32 {
            return Err(bad());
        }
        for _ in 0..n {
            r.read(log2_max_poc)?;
            r.read_bit()?;
        }
    }
    r.read(2)?;
    if r.read_bit()? {
        // VUI
        if r.read_bit()? {
            let idc = r.read(8)? as usize;
            s.sar = if idc == 255 {
                let w = r.read(16)?;
                let h = r.read(16)?;
                Some((w, h))
            } else {
                SAR.get(idc).copied()
            }
            .filter(|(n, d)| *n > 0 && *d > 0);
        }
        if r.read_bit()? {
            r.read_bit()?;
        }
        if r.read_bit()? {
            r.read(3)?;
            s.full_range = r.read_bit()?;
            if r.read_bit()? {
                s.primaries = r.read(8)?;
                s.transfer = r.read(8)?;
                s.matrix = r.read(8)?;
            }
        }
        if r.read_bit()? {
            s.chroma_loc = Some(r.read_ue()?);
            r.read_ue()?;
        }
        r.read_bit()?;
        s.field_seq = r.read_bit()?;
    }
    Ok(s)
}

impl Sps {
    pub fn profile_name(&self) -> Option<&'static str> {
        Some(match self.profile_idc {
            1 => "Main",
            2 => "Main 10",
            3 => "Main Still Picture",
            4 => "Rext",
            6 => "Multiview Main",
            9 => "SCC",
            _ => return None,
        })
    }

    pub fn pix_fmt(&self) -> Option<String> {
        let base = match self.chroma_format_idc {
            0 => "gray",
            1 => "yuv420p",
            2 => "yuv422p",
            _ if self.matrix == 0 => "gbrp",
            _ => "yuv444p",
        };
        Some(match (self.bit_depth, self.chroma_format_idc) {
            (8, 1) if self.full_range => "yuvj420p".to_string(),
            (8, _) => base.to_string(),
            (d @ (9 | 10 | 12), 0) => format!("gray{d}le"),
            (d @ (9 | 10 | 12), _) => format!("{base}{d}le"),
            _ => return None,
        })
    }
}

/// What a slice header needs from its picture parameter set.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Pps {
    pub extra_slice_header_bits: u32,
}

pub fn parse_pps(nal: &[u8]) -> Result<Pps> {
    let rbsp = unescape_rbsp(nal.get(2..).unwrap_or(&[]));
    let mut r = BitReader::new(&rbsp);
    r.read_ue()?;
    r.read_ue()?;
    r.read(2)?;
    Ok(Pps { extra_slice_header_bits: r.read(3)? })
}

/// Slice type of the first slice segment of a picture: 0 = B, 1 = P, 2 = I. `None` for
/// anything else (another segment, or not a slice).
pub fn slice_type(nal: &[u8], pps: Pps) -> Option<u32> {
    let kind = nal_type(nal);
    if kind > 21 || (10..16).contains(&kind) {
        return None;
    }
    // the header sits in the first bytes; no need to unescape the whole slice
    let rbsp = unescape_rbsp(nal.get(2..nal.len().min(32))?);
    let mut r = BitReader::new(&rbsp);
    if !r.read_bit().ok()? {
        return None;
    }
    if kind >= 16 {
        r.read_bit().ok()?;
    }
    r.read_ue().ok()?;
    r.read(pps.extra_slice_header_bits).ok()?;
    r.read_ue().ok().filter(|t| *t <= 2)
}

/// Payload types of the messages in a prefix SEI NAL unit.
pub fn sei_types(nal: &[u8]) -> Vec<u32> {
    let rbsp = unescape_rbsp(nal.get(2..).unwrap_or(&[]));
    let mut out = Vec::new();
    let mut at = 0;
    while at + 2 <= rbsp.len() {
        let mut kind = 0u32;
        while rbsp.get(at) == Some(&0xff) {
            kind += 255;
            at += 1;
        }
        let Some(b) = rbsp.get(at) else { break };
        kind += *b as u32;
        at += 1;
        let mut size = 0usize;
        while rbsp.get(at) == Some(&0xff) {
            size += 255;
            at += 1;
        }
        let Some(b) = rbsp.get(at) else { break };
        size += *b as usize;
        at += 1 + size;
        if at > rbsp.len() {
            break;
        }
        out.push(kind);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes the fields of a parameter set bit by bit.
    #[derive(Default)]
    struct Bits(Vec<bool>);

    impl Bits {
        fn u(&mut self, n: u32, v: u32) -> &mut Self {
            for i in (0..n).rev() {
                self.0.push((v >> i) & 1 == 1);
            }
            self
        }
        fn ue(&mut self, v: u32) -> &mut Self {
            let x = v + 1;
            let len = 32 - x.leading_zeros();
            self.u(len - 1, 0).u(len, x)
        }
        fn nal(&self, kind: u8) -> Vec<u8> {
            let mut out = vec![kind << 1, 1];
            let mut bits = self.0.clone();
            bits.push(true);
            while bits.len() % 8 != 0 {
                bits.push(false);
            }
            let mut zeros = 0;
            for chunk in bits.chunks(8) {
                let byte = chunk.iter().fold(0u8, |a, b| (a << 1) | *b as u8);
                if zeros >= 2 && byte <= 3 {
                    out.push(3);
                    zeros = 0;
                }
                zeros = if byte == 0 { zeros + 1 } else { 0 };
                out.push(byte);
            }
            out
        }
    }

    fn sps(vui: bool) -> Vec<u8> {
        let mut b = Bits::default();
        b.u(4, 0).u(3, 0).u(1, 1);
        // Main 10 profile, level 4.1
        b.u(8, 2).u(32, 0x2000_0000).u(32, 0).u(16, 0).u(8, 123);
        b.ue(0).ue(1).ue(1920).ue(1088);
        b.u(1, 1).ue(0).ue(0).ue(0).ue(4); // conformance window: 8 lines off the bottom
        b.ue(2).ue(2).ue(4);
        b.u(1, 1).ue(4).ue(2).ue(0);
        b.ue(0).ue(3).ue(0).ue(3).ue(0).ue(0);
        b.u(1, 0).u(2, 0).u(1, 0);
        // two reference picture sets, the second predicted from the first
        b.ue(2);
        b.ue(1).ue(0).ue(0).u(1, 1);
        b.u(1, 1).u(1, 0).ue(0).u(1, 1).u(1, 0).u(1, 1);
        b.u(1, 0).u(2, 0);
        b.u(1, vui as u32);
        if vui {
            b.u(1, 1).u(8, 255).u(16, 4).u(16, 3);
            b.u(1, 0);
            b.u(1, 1).u(3, 5).u(1, 0).u(1, 1).u(8, 9).u(8, 16).u(8, 9);
            b.u(1, 1).ue(2).ue(2);
            b.u(1, 0).u(1, 0);
        }
        b.nal(NAL_SPS)
    }

    #[test]
    fn sequence_parameter_set() {
        let s = parse_sps(&sps(true)).unwrap();
        assert_eq!((s.profile_idc, s.level_idc), (2, 123));
        assert_eq!((s.coded_width, s.coded_height, s.width, s.height), (1920, 1088, 1920, 1080));
        assert_eq!((s.bit_depth, s.chroma_format_idc, s.reorder), (10, 1, 2));
        assert_eq!(s.sar, Some((4, 3)));
        assert_eq!((s.primaries, s.transfer, s.matrix, s.full_range), (9, 16, 9, false));
        assert_eq!(s.chroma_loc, Some(2));
        assert_eq!(s.profile_name(), Some("Main 10"));
        assert_eq!(s.pix_fmt().as_deref(), Some("yuv420p10le"));
        let s = parse_sps(&sps(false)).unwrap();
        assert_eq!((s.sar, s.primaries, s.chroma_loc), (None, 2, None));
        // cut short: an error, never a panic
        let whole = sps(true);
        for n in 0..whole.len() - 1 {
            let _ = parse_sps(&whole[..n]);
        }
        assert!(parse_sps(&whole[..10]).is_err());
    }

    #[test]
    fn slice_types_and_sei() {
        let mut b = Bits::default();
        b.ue(0).ue(0).u(1, 0).u(1, 0).u(3, 2);
        let pps = parse_pps(&b.nal(NAL_PPS)).unwrap();
        assert_eq!(pps.extra_slice_header_bits, 2);
        // a trailing picture: first segment, pps 0, two extra bits, slice type 0 (B)
        let mut b = Bits::default();
        b.u(1, 1).ue(0).u(2, 0).ue(0);
        assert_eq!(slice_type(&b.nal(1), pps), Some(0));
        // an IDR picture has one more flag before the pps id; type 2 (I)
        let mut b = Bits::default();
        b.u(1, 1).u(1, 0).ue(0).u(2, 0).ue(2);
        assert_eq!(slice_type(&b.nal(19), pps), Some(2));
        // not the first segment of its picture
        let mut b = Bits::default();
        b.u(1, 0).ue(0);
        assert_eq!(slice_type(&b.nal(1), pps), None);
        assert_eq!(slice_type(&[NAL_SPS << 1, 1, 0x80], pps), None);
        // user data unregistered (5) of 2 bytes, then recovery point (6) of 1
        assert_eq!(sei_types(&[NAL_SEI_PREFIX << 1, 1, 5, 2, 0xaa, 0xbb, 6, 1, 0x40, 0x80]), vec![5, 6]);
        assert!(sei_types(&[NAL_SEI_PREFIX << 1, 1, 5, 200, 1]).is_empty());
    }

    #[test]
    fn configuration_record() {
        let mut c = vec![1u8; 22];
        c[21] = 0xff;
        c.push(1);
        c.extend_from_slice(&[0x80 | NAL_SPS, 0, 1, 0, 3, 0x42, 1, 7]);
        let cfg = Config::parse(&c).unwrap();
        assert_eq!(cfg.nal_length_size, 4);
        assert_eq!(cfg.nals, vec![vec![0x42, 1, 7]]);
        assert_eq!(nal_type(&cfg.nals[0]), NAL_SPS);
        assert!(Config::parse(&c[..c.len() - 1]).is_none());
        assert!(Config::parse(&[]).is_none());
    }
}
