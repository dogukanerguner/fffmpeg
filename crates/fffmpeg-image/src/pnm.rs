//! Netpbm family: PBM / PGM / PPM (P1–P6) and PAM (P7).
use crate::util::{check_dims, ImageDecoder, ImageEncoder};
use fffmpeg_core::{
    CodecId, CodecParameters, Decoder, Encoder, EncoderConfig, Error, Options, PixelFormat, Result, VideoFrame,
};

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Header {
    pub kind: u8,
    pub width: usize,
    pub height: usize,
    pub maxval: u32,
    /// Channels per pixel in the file.
    pub depth: usize,
    pub black_and_white: bool,
    /// Offset of the raster.
    pub data: usize,
}

struct Tok<'a> {
    d: &'a [u8],
    p: usize,
}

impl<'a> Tok<'a> {
    /// Next whitespace separated token, skipping `#` comments.
    fn next(&mut self) -> Option<&'a [u8]> {
        loop {
            while self.p < self.d.len() && self.d[self.p].is_ascii_whitespace() {
                self.p += 1;
            }
            if self.p < self.d.len() && self.d[self.p] == b'#' {
                while self.p < self.d.len() && self.d[self.p] != b'\n' {
                    self.p += 1;
                }
                continue;
            }
            break;
        }
        let start = self.p;
        while self.p < self.d.len() && !self.d[self.p].is_ascii_whitespace() {
            self.p += 1;
        }
        (self.p > start).then(|| &self.d[start..self.p])
    }
    fn num(&mut self) -> Option<u32> {
        let t = self.next()?;
        if t.len() > 9 {
            return None;
        }
        std::str::from_utf8(t).ok()?.parse().ok()
    }
}

impl Header {
    pub(crate) fn parse(d: &[u8]) -> Result<Header> {
        let bad = || Error::invalid("pnm: malformed header");
        if d.len() < 3 || d[0] != b'P' || !(b'1'..=b'7').contains(&d[1]) {
            return Err(Error::invalid("pnm: bad magic"));
        }
        let kind = d[1] - b'0';
        let mut t = Tok { d, p: 2 };
        let mut h = Header { kind, width: 0, height: 0, maxval: 1, depth: 1, black_and_white: false, data: 0 };
        if kind == 7 {
            let mut depth = 0;
            let mut tupl = Vec::new();
            loop {
                let key = t.next().ok_or_else(bad)?;
                match key {
                    b"WIDTH" => h.width = t.num().ok_or_else(bad)? as usize,
                    b"HEIGHT" => h.height = t.num().ok_or_else(bad)? as usize,
                    b"DEPTH" => depth = t.num().ok_or_else(bad)? as usize,
                    b"MAXVAL" => h.maxval = t.num().ok_or_else(bad)?,
                    b"TUPLTYPE" => tupl = t.next().ok_or_else(bad)?.to_vec(),
                    b"ENDHDR" => break,
                    _ => return Err(bad()),
                }
            }
            // exactly one newline ends the header
            while t.p < d.len() && d[t.p] != b'\n' {
                t.p += 1;
            }
            h.data = (t.p + 1).min(d.len());
            if !(1..=4).contains(&depth) {
                return Err(Error::invalid("pnm: unsupported PAM depth"));
            }
            h.depth = depth;
            h.black_and_white = depth == 1 && h.maxval == 1 && tupl.starts_with(b"BLACKANDWHITE");
        } else {
            h.width = t.num().ok_or_else(bad)? as usize;
            h.height = t.num().ok_or_else(bad)? as usize;
            if !matches!(kind, 1 | 4) {
                h.maxval = t.num().ok_or_else(bad)?;
            }
            h.depth = if matches!(kind, 3 | 6) { 3 } else { 1 };
            // a single whitespace byte separates header and raster
            h.data = (t.p + 1).min(d.len());
            if kind == 1 {
                h.data = t.p;
            }
        }
        if h.maxval == 0 || h.maxval > 65535 {
            return Err(Error::invalid("pnm: invalid maxval"));
        }
        check_dims(h.width, h.height)?;
        Ok(h)
    }

    pub(crate) fn pix_fmt(&self) -> PixelFormat {
        use PixelFormat::*;
        let wide = self.maxval > 255;
        match (self.kind, self.depth) {
            (1 | 4, _) => MonoWhite,
            (7, 1) if self.black_and_white => MonoBlack,
            (_, 1) => {
                if wide {
                    Gray16le
                } else {
                    Gray8
                }
            }
            (_, 2) => {
                if wide {
                    Rgba64le
                } else {
                    Ya8
                }
            }
            (_, 3) => {
                if wide {
                    Rgb48le
                } else {
                    Rgb24
                }
            }
            _ => {
                if wide {
                    Rgba64le
                } else {
                    Rgba
                }
            }
        }
    }

    /// Size in bytes of a binary raster (`None` for the ASCII variants).
    pub(crate) fn raster_size(&self) -> Option<usize> {
        let bps = if self.maxval > 255 { 2 } else { 1 };
        match self.kind {
            4 => Some((self.width + 7) / 8 * self.height),
            5 | 6 | 7 => Some(self.width * self.height * self.depth * bps),
            _ => None,
        }
    }
}

pub(crate) fn probe_info(d: &[u8]) -> Option<(usize, usize, PixelFormat)> {
    let h = Header::parse(d).ok()?;
    Some((h.width, h.height, h.pix_fmt()))
}

#[inline(always)]
fn scale8(v: u32, max: u32) -> u8 {
    if max == 255 {
        v.min(255) as u8
    } else {
        ((v.min(max) * 510 + max) / (2 * max)) as u8
    }
}

#[inline(always)]
fn scale16(v: u32, max: u32) -> u16 {
    if max == 65535 {
        v as u16
    } else {
        ((v.min(max) as u64 * 131070 + max as u64) / (2 * max as u64)) as u16
    }
}

pub(crate) fn decode(d: &[u8]) -> Result<VideoFrame> {
    let h = Header::parse(d)?;
    let fmt = h.pix_fmt();
    let (w, ht) = (h.width, h.height);
    let mut f = VideoFrame::new(fmt, w, ht);
    let stride = f.planes[0].stride;
    let wide = h.maxval > 255;
    let max = h.maxval;
    // Samples per row in the file.
    let spr = w * h.depth;
    // Bring everything into a flat sample array view per row.
    let mut ascii_samples: Vec<u32> = Vec::new();
    match h.kind {
        1 => {
            let mut it = d[h.data..].iter().filter(|b| matches!(b, b'0' | b'1'));
            for y in 0..ht {
                let row = &mut f.planes[0].data[y * stride..(y + 1) * stride];
                for x in 0..w {
                    match it.next() {
                        Some(b'1') => row[x >> 3] |= 0x80 >> (x & 7),
                        Some(_) => {}
                        None => return Ok(f),
                    }
                }
            }
            return Ok(f);
        }
        4 => {
            let rb = (w + 7) / 8;
            let src = &d[h.data..];
            if src.len() < rb {
                return Err(Error::invalid("pnm: truncated raster"));
            }
            for (row, s) in f.planes[0].data.chunks_exact_mut(stride).zip(src.chunks_exact(rb)) {
                row[..rb].copy_from_slice(s);
            }
            return Ok(f);
        }
        2 | 3 => {
            let mut t = Tok { d, p: h.data };
            ascii_samples.reserve(spr * ht);
            while ascii_samples.len() < spr * ht {
                match t.num() {
                    Some(v) => ascii_samples.push(v),
                    None => break,
                }
            }
            if ascii_samples.is_empty() {
                return Err(Error::invalid("pnm: no pixel data"));
            }
            ascii_samples.resize(spr * ht, 0);
        }
        _ => {
            let bps = if wide { 2 } else { 1 };
            if d.len() - h.data < spr * bps {
                return Err(Error::invalid("pnm: truncated raster"));
            }
        }
    }
    let ascii = !ascii_samples.is_empty();
    let src = &d[h.data..];
    let bps = if wide { 2 } else { 1 };
    let mut tmp: Vec<u32> = vec![0; spr];
    for y in 0..ht {
        // Fetch the row's samples.
        if ascii {
            tmp.copy_from_slice(&ascii_samples[y * spr..(y + 1) * spr]);
        } else {
            let Some(row) = src.get(y * spr * bps..(y + 1) * spr * bps) else { break };
            // Fast paths: native 8-bit layouts are plain copies.
            if !wide && max == 255 && !h.black_and_white {
                f.planes[0].data[y * stride..][..spr].copy_from_slice(row);
                continue;
            }
            if wide {
                for (o, s) in tmp.iter_mut().zip(row.chunks_exact(2)) {
                    *o = u16::from_be_bytes([s[0], s[1]]) as u32;
                }
            } else {
                for (o, &s) in tmp.iter_mut().zip(row) {
                    *o = s as u32;
                }
            }
        }
        let dst = &mut f.planes[0].data[y * stride..(y + 1) * stride];
        if h.black_and_white {
            for (x, &v) in tmp.iter().enumerate() {
                if v != 0 {
                    dst[x >> 3] |= 0x80 >> (x & 7);
                }
            }
        } else if !wide {
            for (o, &v) in dst.iter_mut().zip(&tmp) {
                *o = scale8(v, max);
            }
        } else if h.depth == 2 {
            // gray + alpha, 16 bit -> rgba64
            for (o, s) in dst.chunks_exact_mut(8).zip(tmp.chunks_exact(2)) {
                let g = scale16(s[0], max).to_le_bytes();
                let a = scale16(s[1], max).to_le_bytes();
                o.copy_from_slice(&[g[0], g[1], g[0], g[1], g[0], g[1], a[0], a[1]]);
            }
        } else {
            for (o, &v) in dst.chunks_exact_mut(2).zip(&tmp) {
                o.copy_from_slice(&scale16(v, max).to_le_bytes());
            }
        }
    }
    Ok(f)
}

pub(crate) fn make_decoder(_p: &CodecParameters, _o: &Options) -> Result<Box<dyn Decoder>> {
    ImageDecoder::boxed(decode)
}

pub(crate) const PPM_FORMATS: &[PixelFormat] = &[PixelFormat::Rgb24, PixelFormat::Rgb48le];
pub(crate) const PGM_FORMATS: &[PixelFormat] = &[PixelFormat::Gray8, PixelFormat::Gray16le];
pub(crate) const PBM_FORMATS: &[PixelFormat] = &[PixelFormat::MonoWhite];
pub(crate) const PAM_FORMATS: &[PixelFormat] = &[
    PixelFormat::Rgb24,
    PixelFormat::Rgba,
    PixelFormat::Gray8,
    PixelFormat::Ya8,
    PixelFormat::Rgb48le,
    PixelFormat::Rgba64le,
    PixelFormat::Gray16le,
    PixelFormat::MonoBlack,
];

fn push_rows(out: &mut Vec<u8>, f: &VideoFrame, row_bytes: usize, swap16: bool) -> Result<()> {
    let p = &f.planes[0];
    if p.stride < row_bytes || p.data.len() < p.stride * (f.height - 1) + row_bytes {
        return Err(Error::invalid("pnm: frame buffer too small"));
    }
    for y in 0..f.height {
        let row = &p.data[y * p.stride..][..row_bytes];
        if swap16 {
            let start = out.len();
            out.extend_from_slice(row);
            for c in out[start..].chunks_exact_mut(2) {
                c.swap(0, 1);
            }
        } else {
            out.extend_from_slice(row);
        }
    }
    Ok(())
}

/// Encode as `id` (ppm / pgm / pbm / pam). The frame format must suit the codec.
pub(crate) fn encode(id: CodecId, f: &VideoFrame) -> Result<Vec<u8>> {
    use PixelFormat::*;
    let (w, h) = (f.width, f.height);
    check_dims(w, h)?;
    let unsupported = || Error::unsupported(format!("{}: cannot encode pixel format {}", id.name(), f.format));
    let wide = f.format.desc().depth > 8;
    let maxval = if wide { 65535 } else { 255 };
    let mut out;
    match id {
        CodecId::Ppm | CodecId::Pgm => {
            let (magic, ch) = match (id, f.format) {
                (CodecId::Ppm, Rgb24 | Rgb48le) => ("P6", 3),
                (CodecId::Pgm, Gray8 | Gray16le) => ("P5", 1),
                _ => return Err(unsupported()),
            };
            let rb = w * ch * if wide { 2 } else { 1 };
            out = Vec::with_capacity(rb * h + 32);
            out.extend_from_slice(format!("{magic}\n{w} {h}\n{maxval}\n").as_bytes());
            push_rows(&mut out, f, rb, wide)?;
        }
        CodecId::Pbm => {
            if f.format != MonoWhite {
                return Err(unsupported());
            }
            let rb = (w + 7) / 8;
            out = Vec::with_capacity(rb * h + 32);
            out.extend_from_slice(format!("P4\n{w} {h}\n").as_bytes());
            push_rows(&mut out, f, rb, false)?;
        }
        CodecId::Pam => {
            let (ch, tupl) = match f.format {
                Rgb24 | Rgb48le => (3, "RGB"),
                Rgba | Rgba64le => (4, "RGB_ALPHA"),
                Gray8 | Gray16le => (1, "GRAYSCALE"),
                Ya8 => (2, "GRAYSCALE_ALPHA"),
                MonoBlack => (1, "BLACKANDWHITE"),
                _ => return Err(unsupported()),
            };
            let mono = f.format == MonoBlack;
            let mv = if mono { 1 } else { maxval };
            let rb = w * ch * if wide { 2 } else { 1 };
            out = Vec::with_capacity(rb * h + 96);
            out.extend_from_slice(
                format!("P7\nWIDTH {w}\nHEIGHT {h}\nDEPTH {ch}\nMAXVAL {mv}\nTUPLTYPE {tupl}\nENDHDR\n").as_bytes(),
            );
            if mono {
                let p = &f.planes[0];
                if p.stride < (w + 7) / 8 || p.data.len() < p.stride * (h - 1) + (w + 7) / 8 {
                    return Err(Error::invalid("pam: frame buffer too small"));
                }
                for y in 0..h {
                    let row = &p.data[y * p.stride..];
                    out.extend((0..w).map(|x| (row[x >> 3] >> (7 - (x & 7))) & 1));
                }
            } else {
                push_rows(&mut out, f, rb, wide)?;
            }
        }
        _ => return Err(unsupported()),
    }
    Ok(out)
}

pub(crate) fn make_ppm_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    ImageEncoder::boxed(CodecId::Ppm, cfg, PPM_FORMATS, Box::new(|f| encode(CodecId::Ppm, f)))
}
pub(crate) fn make_pgm_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    ImageEncoder::boxed(CodecId::Pgm, cfg, PGM_FORMATS, Box::new(|f| encode(CodecId::Pgm, f)))
}
pub(crate) fn make_pbm_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    ImageEncoder::boxed(CodecId::Pbm, cfg, PBM_FORMATS, Box::new(|f| encode(CodecId::Pbm, f)))
}
pub(crate) fn make_pam_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    ImageEncoder::boxed(CodecId::Pam, cfg, PAM_FORMATS, Box::new(|f| encode(CodecId::Pam, f)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    const ALL: [(CodecId, &[PixelFormat]); 4] = [
        (CodecId::Ppm, PPM_FORMATS),
        (CodecId::Pgm, PGM_FORMATS),
        (CodecId::Pbm, PBM_FORMATS),
        (CodecId::Pam, PAM_FORMATS),
    ];

    #[test]
    fn roundtrip() {
        for (id, fmts) in ALL {
            for &fmt in fmts {
                for (w, h) in [(1, 1), (9, 4), (50, 33)] {
                    let f = test_frame(fmt, w, h);
                    let b = encode(id, &f).unwrap();
                    let d = decode(&b).unwrap();
                    assert_eq!(d.format, fmt, "{id}");
                    assert_bytes!(d.to_packed_bytes(), f.to_packed_bytes(), "{id} {fmt} {w}x{h}");
                    assert_eq!(probe_info(&b[..b.len().min(100)]), Some((w, h, fmt)));
                    let hd = Header::parse(&b).unwrap();
                    assert_eq!(hd.data + hd.raster_size().unwrap(), b.len());
                }
            }
        }
    }

    #[test]
    fn ascii_and_odd_maxval() {
        let f = decode(b"P1\n# c\n3 2\n1 0 1\n011\n").unwrap();
        assert_eq!(f.format, PixelFormat::MonoWhite);
        assert_eq!((f.planes[0].data[0], f.planes[0].data[1]), (0b1010_0000, 0b0110_0000));
        let f = decode(b"P2\n2 2\n15\n0 15\n# x\n7 3\n").unwrap();
        assert_eq!(f.planes[0].data, vec![0, 255, 119, 51]);
        let f = decode(b"P3 1 2 255 1 2 3 250 251 252").unwrap();
        assert_eq!(f.planes[0].data, vec![1, 2, 3, 250, 251, 252]);
        let f = decode(b"P3 1 1 1023 0 1023 512").unwrap();
        assert_eq!(f.format, PixelFormat::Rgb48le);
        assert_eq!(f.planes[0].data, vec![0, 0, 255, 255, 0x20, 0x80]);
        let f = decode(b"P5 2 1 3 \x01\x03").unwrap();
        assert_eq!(f.planes[0].data, vec![85, 255]);
    }

    #[test]
    fn garbage_is_safe() {
        let f = test_frame(PixelFormat::Rgba, 10, 6);
        let b = encode(CodecId::Pam, &f).unwrap();
        for n in 0..b.len() {
            let _ = decode(&b[..n]);
        }
        for junk in [
            &b"P6 99999999 99999999 255 "[..],
            b"P7\nWIDTH 5\n",
            b"P5 0 0 255 ",
            b"P9",
            b"P6 -1 2 3",
            b"P2 2 2 70000 1 2 3 4",
        ] {
            assert!(decode(junk).is_err());
        }
    }

    #[test]
    fn interop() {
        let Some(dir) = TempDir::new("pnm") else { return };
        for (id, fmts) in ALL {
            for &fmt in fmts {
                let f = test_frame(fmt, 45, 28);
                let path = dir.file(&format!("o_{}.{}", fmt.name(), id.name()));
                std::fs::write(&path, encode(id, &f).unwrap()).unwrap();
                let raw = ffmpeg_decode(&path, fmt.name()).unwrap_or_else(|| panic!("ffmpeg failed on our {id} {fmt}"));
                assert_bytes!(raw, f.to_packed_bytes(), "{id} {fmt}");
            }
        }
        for (ext, ff, fmt) in [
            ("ppm", "rgb24", PixelFormat::Rgb24),
            ("ppm", "rgb48be", PixelFormat::Rgb48le),
            ("pgm", "gray", PixelFormat::Gray8),
            ("pgm", "gray16be", PixelFormat::Gray16le),
            ("pbm", "monow", PixelFormat::MonoWhite),
            ("pam", "rgba", PixelFormat::Rgba),
            ("pam", "rgba64be", PixelFormat::Rgba64le),
            ("pam", "ya8", PixelFormat::Ya8),
            ("pam", "monob", PixelFormat::MonoBlack),
            ("pam", "gray", PixelFormat::Gray8),
        ] {
            let path = dir.file(&format!("i_{ff}.{ext}"));
            assert!(ffmpeg_make(&["-pix_fmt", ff], &path, 53, 31), "{ext} {ff}");
            let d = decode(&std::fs::read(&path).unwrap()).unwrap();
            assert_eq!(d.format, fmt, "{ext} {ff}");
            assert_bytes!(d.to_packed_bytes(), ffmpeg_decode(&path, fmt.name()).unwrap(), "{ext} {ff}");
        }
    }
}
