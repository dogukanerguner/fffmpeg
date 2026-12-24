//! Low level helpers: a bounds-checked slice reader, a tolerant box iterator and a
//! nested box writer.
use fffmpeg_core::{Error, Result};

/// Bounds-checked big-endian reader over a byte slice.
#[derive(Clone)]
pub struct Rd<'a> {
    pub d: &'a [u8],
    pub p: usize,
}

impl<'a> Rd<'a> {
    pub fn new(d: &'a [u8]) -> Rd<'a> {
        Rd { d, p: 0 }
    }
    pub fn left(&self) -> usize {
        self.d.len().saturating_sub(self.p)
    }
    pub fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.left() < n {
            return Err(Error::invalid("truncated box"));
        }
        let s = &self.d[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }
    pub fn skip(&mut self, n: usize) -> Result<()> {
        self.bytes(n).map(|_| ())
    }
    pub fn rest(&mut self) -> &'a [u8] {
        let s = &self.d[self.p.min(self.d.len())..];
        self.p = self.d.len();
        s
    }
    pub fn u8(&mut self) -> Result<u8> {
        Ok(self.bytes(1)?[0])
    }
    pub fn u16(&mut self) -> Result<u16> {
        let b = self.bytes(2)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }
    pub fn i16(&mut self) -> Result<i16> {
        Ok(self.u16()? as i16)
    }
    pub fn u24(&mut self) -> Result<u32> {
        let b = self.bytes(3)?;
        Ok(u32::from_be_bytes([0, b[0], b[1], b[2]]))
    }
    pub fn u32(&mut self) -> Result<u32> {
        let b = self.bytes(4)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }
    pub fn i32(&mut self) -> Result<i32> {
        Ok(self.u32()? as i32)
    }
    pub fn u64(&mut self) -> Result<u64> {
        let b = self.bytes(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(b);
        Ok(u64::from_be_bytes(a))
    }
    pub fn tag(&mut self) -> Result<[u8; 4]> {
        let b = self.bytes(4)?;
        Ok([b[0], b[1], b[2], b[3]])
    }
    /// Version and flags of a full box.
    pub fn full(&mut self) -> Result<(u8, u32)> {
        let v = self.u32()?;
        Ok(((v >> 24) as u8, v & 0xff_ffff))
    }
}

/// Iterator over the child boxes stored in a byte slice. Tolerant: a zero size means
/// "to the end", sizes running past the end are clamped, garbage stops the iteration.
pub struct Boxes<'a> {
    d: &'a [u8],
    p: usize,
}

pub fn boxes(d: &[u8]) -> Boxes<'_> {
    Boxes { d, p: 0 }
}

impl<'a> Iterator for Boxes<'a> {
    /// (type, body, offset of the box header inside the parent slice)
    type Item = ([u8; 4], &'a [u8], usize);
    fn next(&mut self) -> Option<Self::Item> {
        let d = self.d;
        let start = self.p;
        if d.len() < start + 8 {
            return None;
        }
        let size32 = u32::from_be_bytes([d[start], d[start + 1], d[start + 2], d[start + 3]]) as u64;
        let tag = [d[start + 4], d[start + 5], d[start + 6], d[start + 7]];
        let mut hdr = 8usize;
        let avail = (d.len() - start) as u64;
        let size = if size32 == 1 {
            if d.len() < start + 16 {
                return None;
            }
            hdr = 16;
            let mut a = [0u8; 8];
            a.copy_from_slice(&d[start + 8..start + 16]);
            u64::from_be_bytes(a)
        } else if size32 == 0 {
            avail
        } else {
            size32
        };
        if size < hdr as u64 {
            return None;
        }
        let size = size.min(avail) as usize;
        self.p = start + size;
        Some((tag, &d[start + hdr..start + size], start))
    }
}

/// Find the first child box of a given type.
pub fn find<'a>(d: &'a [u8], tag: &[u8; 4]) -> Option<&'a [u8]> {
    boxes(d).find(|(t, _, _)| t == tag).map(|(_, b, _)| b)
}

/// Growable buffer with nested box support.
#[derive(Default)]
pub struct W(pub Vec<u8>);

impl W {
    pub fn new() -> W {
        W(Vec::new())
    }
    pub fn u8(&mut self, v: u8) {
        self.0.push(v);
    }
    pub fn u16(&mut self, v: u16) {
        self.0.extend_from_slice(&v.to_be_bytes());
    }
    pub fn u24(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_be_bytes()[1..]);
    }
    pub fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_be_bytes());
    }
    pub fn i32(&mut self, v: i32) {
        self.0.extend_from_slice(&v.to_be_bytes());
    }
    pub fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_be_bytes());
    }
    pub fn bytes(&mut self, b: &[u8]) {
        self.0.extend_from_slice(b);
    }
    pub fn zeros(&mut self, n: usize) {
        self.0.resize(self.0.len() + n, 0);
    }
    pub fn len(&self) -> usize {
        self.0.len()
    }
    /// Write a box; the size is patched once `f` returns.
    pub fn bx<R>(&mut self, tag: &[u8; 4], f: impl FnOnce(&mut W) -> R) -> R {
        let start = self.0.len();
        self.u32(0);
        self.bytes(tag);
        let r = f(self);
        let size = (self.0.len() - start) as u32;
        self.0[start..start + 4].copy_from_slice(&size.to_be_bytes());
        r
    }
    /// Write a full box (version + flags).
    pub fn full<R>(&mut self, tag: &[u8; 4], version: u8, flags: u32, f: impl FnOnce(&mut W) -> R) -> R {
        self.bx(tag, |w| {
            w.u32(((version as u32) << 24) | (flags & 0xff_ffff));
            f(w)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn write_and_iterate() {
        let mut w = W::new();
        w.bx(b"moov", |w| {
            w.full(b"mvhd", 1, 0, |w| w.u32(7));
            w.bx(b"trak", |_| {});
        });
        let all: Vec<_> = boxes(&w.0).collect();
        assert_eq!(all.len(), 1);
        assert_eq!(&all[0].0, b"moov");
        let kids: Vec<_> = boxes(all[0].1).map(|(t, b, _)| (t, b.len())).collect();
        assert_eq!(kids, vec![(*b"mvhd", 8), (*b"trak", 0)]);
        assert!(find(all[0].1, b"trak").is_some());
    }
    #[test]
    fn tolerant_sizes() {
        // size 0 = to end, oversized is clamped, undersized stops
        let d = [0, 0, 0, 0, b'f', b'r', b'e', b'e', 1, 2, 3];
        let v: Vec<_> = boxes(&d).collect();
        assert_eq!(v[0].1, &[1, 2, 3]);
        let d = [0, 0, 1, 0, b'f', b'r', b'e', b'e', 1, 2];
        assert_eq!(boxes(&d).next().unwrap().1, &[1, 2]);
        let d = [0, 0, 0, 4, b'f', b'r', b'e', b'e'];
        assert!(boxes(&d).next().is_none());
        let mut r = Rd::new(&[1, 2]);
        assert!(r.u32().is_err());
    }
}
