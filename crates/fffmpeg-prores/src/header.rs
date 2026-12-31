//! Frame and picture headers, the order of the coefficients, and where the slices are
//! (RDD 36, clauses 5 and 6).
use fffmpeg_core::{Error, Result};

pub type Matrix = [u8; 64];

/// The place in a block of each coefficient in the order they are coded, in progressive and
/// in field pictures (figures 4 and 5): `v * 8 + u`.
pub static SCANS: [[u8; 64]; 2] = [
    inverse([
        0, 1, 4, 5, 16, 17, 21, 22, 2, 3, 6, 7, 18, 20, 23, 28, 8, 9, 12, 13, 19, 24, 27, 29, 10, 11, 14, 15, 25, 26,
        30, 31, 32, 33, 37, 38, 45, 46, 53, 54, 34, 36, 39, 44, 47, 52, 55, 60, 35, 40, 43, 48, 51, 56, 59, 61, 41, 42,
        49, 50, 57, 58, 62, 63,
    ]),
    inverse([
        0, 2, 8, 10, 32, 34, 35, 41, 1, 3, 9, 11, 33, 36, 40, 42, 4, 6, 12, 14, 37, 39, 43, 49, 5, 7, 13, 15, 38, 44,
        48, 50, 16, 18, 19, 25, 45, 47, 51, 57, 17, 20, 24, 26, 46, 52, 56, 58, 21, 23, 27, 30, 53, 55, 59, 62, 22, 28,
        29, 31, 54, 60, 61, 63,
    ]),
];

const fn inverse(order: [u8; 64]) -> [u8; 64] {
    let mut out = [0; 64];
    let mut i = 0;
    while i < 64 {
        out[order[i] as usize] = i as u8;
        i += 1;
    }
    out
}

/// Bytes in front of the frame header: the size of the frame and `icpf`.
pub const PREFIX: usize = 8;

#[derive(Clone, Debug, PartialEq)]
pub struct FrameHeader {
    /// Bytes of the header.
    pub len: usize,
    pub version: u16,
    pub vendor: [u8; 4],
    pub width: usize,
    pub height: usize,
    /// 4:4:4 (else 4:2:2).
    pub full_chroma: bool,
    /// 0 progressive, 1 top field first, 2 bottom field first.
    pub interlace: u8,
    pub aspect: u8,
    pub rate: u8,
    pub primaries: u8,
    pub transfer: u8,
    pub matrix: u8,
    /// Bits of a sample of the alpha plane: 0, 8, 16.
    pub alpha_bits: u8,
    pub luma: Matrix,
    pub chroma: Matrix,
}

/// The matrix of a stream that sends none.
pub const FLAT: Matrix = [4; 64];

fn damaged(what: &str) -> Error {
    Error::invalid(format!("prores: {what}"))
}

fn u16_at(d: &[u8], at: usize) -> usize {
    usize::from(u16::from_be_bytes([d[at], d[at + 1]]))
}

/// The frame without the size and the `icpf` in front (some containers leave them out).
pub fn strip(data: &[u8]) -> &[u8] {
    match data {
        [a, b, c, d, b'i', b'c', b'p', b'f', ..] => {
            let size = u32::from_be_bytes([*a, *b, *c, *d]) as usize;
            let end = if size > PREFIX { size.min(data.len()) } else { data.len() };
            &data[PREFIX..end]
        }
        _ => data,
    }
}

impl FrameHeader {
    /// `d` starts behind the `icpf`.
    pub fn parse(d: &[u8]) -> Result<FrameHeader> {
        if d.len() < 20 {
            return Err(damaged("frame header cut off"));
        }
        let len = u16_at(d, 0);
        let version = u16_at(d, 2) as u16;
        if version > 1 {
            return Err(Error::unsupported(format!("prores: bitstream version {version}")));
        }
        let (width, height) = (u16_at(d, 8), u16_at(d, 10));
        if len < 20 || len > d.len() || width == 0 || height == 0 {
            return Err(damaged("wrong frame header"));
        }
        let interlace = d[12] >> 2 & 3;
        if interlace == 3 {
            return Err(damaged("wrong interlace mode"));
        }
        let alpha_bits = match d[17] & 15 {
            0 => 0,
            1 => 8,
            2 => 16,
            _ => return Err(damaged("wrong kind of alpha")),
        };
        let mut at = 20;
        let mut matrix = |sent: bool| -> Result<Option<Matrix>> {
            if !sent {
                return Ok(None);
            }
            let m = d[..len].get(at..at + 64).ok_or_else(|| damaged("quantisation matrix cut off"))?;
            at += 64;
            Ok(Some(std::array::from_fn(|i| m[i])))
        };
        let luma = matrix(d[19] & 2 != 0)?.unwrap_or(FLAT);
        let chroma = matrix(d[19] & 1 != 0)?.unwrap_or(luma);
        Ok(FrameHeader {
            len,
            version,
            vendor: [d[4], d[5], d[6], d[7]],
            width,
            height,
            full_chroma: d[12] >> 6 == 3,
            interlace,
            aspect: d[13] >> 4,
            rate: d[13] & 15,
            primaries: d[14],
            transfer: d[15],
            matrix: d[16],
            alpha_bits,
            luma,
            chroma,
        })
    }

    /// Append the header; [`FrameHeader::len`] does not matter.
    pub fn write(&self, out: &mut Vec<u8>) {
        let custom = self.luma != FLAT || self.chroma != FLAT;
        let len = 20 + if custom { 128 } else { 0 };
        out.extend_from_slice(&(len as u16).to_be_bytes());
        out.extend_from_slice(&self.version.to_be_bytes());
        out.extend_from_slice(&self.vendor);
        out.extend_from_slice(&(self.width as u16).to_be_bytes());
        out.extend_from_slice(&(self.height as u16).to_be_bytes());
        out.push(if self.full_chroma { 0xc0 } else { 0x80 } | self.interlace << 2);
        out.push(self.aspect << 4 | self.rate);
        out.extend_from_slice(&[self.primaries, self.transfer, self.matrix, self.alpha_bits / 8, 0]);
        out.push(if custom { 3 } else { 0 });
        if custom {
            out.extend_from_slice(&self.luma);
            out.extend_from_slice(&self.chroma);
        }
    }

    pub fn pictures(&self) -> usize {
        if self.interlace == 0 {
            1
        } else {
            2
        }
    }

    /// Whether picture `n` in the stream is the bottom field.
    pub fn bottom(&self, n: usize) -> bool {
        self.interlace != 0 && (n == 1) == (self.interlace == 1)
    }

    /// Rows of picture `n`.
    pub fn picture_height(&self, n: usize) -> usize {
        match (self.interlace, self.bottom(n)) {
            (0, _) => self.height,
            (_, false) => self.height.div_ceil(2),
            (_, true) => self.height / 2,
        }
    }

    pub fn width_in_mb(&self) -> usize {
        self.width.div_ceil(16)
    }
}

/// Where the slices of a row of macroblocks begin and how many macroblocks they have.
pub fn slices_of_row(width_in_mb: usize, log2_size: u32) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity((width_in_mb >> log2_size) + 3);
    let (mut at, mut size) = (0, 1 << log2_size);
    while at < width_in_mb {
        while width_in_mb - at >= size {
            out.push((at, size));
            at += size;
        }
        size /= 2;
    }
    out
}

/// A picture: a frame or a field.
pub struct Picture<'a> {
    /// The slices of a row, as [`slices_of_row`] gives them.
    pub row: Vec<(usize, usize)>,
    pub rows: usize,
    /// The data of all slices, those of a row together. What is missing is empty.
    pub slices: Vec<&'a [u8]>,
    /// Bytes of the whole picture.
    pub len: usize,
}

impl<'a> Picture<'a> {
    pub fn parse(d: &'a [u8], width_in_mb: usize, height: usize) -> Result<Picture<'a>> {
        if d.len() < 8 {
            return Err(damaged("picture header cut off"));
        }
        let header = usize::from(d[0] >> 3);
        let len = u32::from_be_bytes([d[1], d[2], d[3], d[4]]) as usize;
        if header < 8 || len < header || len > d.len() {
            return Err(damaged("wrong picture size"));
        }
        let row = slices_of_row(width_in_mb, u32::from(d[7] >> 4 & 3));
        let rows = height.div_ceil(16);
        let n = row.len() * rows;
        let d = &d[..len];
        let sizes = d.get(header..header + 2 * n).ok_or_else(|| damaged("slice table cut off"))?;
        let mut at = header + 2 * n;
        let slices = sizes
            .chunks_exact(2)
            .map(|s| {
                let from = at.min(len);
                at += u16_at(s, 0);
                d.get(from..at).unwrap_or(&[])
            })
            .collect();
        Ok(Picture { row, rows, slices, len })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slices_get_smaller_at_the_end_of_a_row() {
        let sizes = |w, log| slices_of_row(w, log).iter().map(|s| s.1).collect::<Vec<_>>();
        // the example of clause 4
        assert_eq!(sizes(45, 3), [8, 8, 8, 8, 8, 4, 1]);
        assert_eq!(sizes(3, 0), [1, 1, 1]);
        assert_eq!(sizes(7, 2), [4, 2, 1]);
    }

    #[test]
    fn headers_come_back() {
        let mut h = FrameHeader {
            len: 148,
            version: 1,
            vendor: *b"test",
            width: 1921,
            height: 1081,
            full_chroma: true,
            interlace: 2,
            aspect: 3,
            rate: 5,
            primaries: 9,
            transfer: 16,
            matrix: 9,
            alpha_bits: 16,
            luma: std::array::from_fn(|i| 2 + i as u8 % 62),
            chroma: [7; 64],
        };
        let mut d = Vec::new();
        h.write(&mut d);
        assert_eq!(FrameHeader::parse(&d).unwrap(), h);
        assert_eq!((h.picture_height(0), h.picture_height(1)), (540, 541));
        assert!(h.bottom(0) && !h.bottom(1));
        (h.luma, h.chroma, h.len) = (FLAT, FLAT, 20);
        d.clear();
        h.write(&mut d);
        assert_eq!(FrameHeader::parse(&d).unwrap(), h);
        assert!((0..d.len()).all(|n| FrameHeader::parse(&d[..n]).is_err()));
    }

    #[test]
    fn scans() {
        for s in &SCANS {
            let mut all = *s;
            all.sort_unstable();
            assert!(all.iter().enumerate().all(|(i, &v)| i == usize::from(v)));
        }
        assert_eq!(SCANS[0][..6], [0, 1, 8, 9, 2, 3]);
        assert_eq!(SCANS[1][..6], [0, 8, 1, 9, 16, 24]);
    }
}
