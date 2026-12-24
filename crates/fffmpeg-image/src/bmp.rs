//! BMP (Windows / OS/2 bitmap) decoder and encoder.
use crate::util::{check_dims, put_palette, ImageDecoder, ImageEncoder, Rd};
use fffmpeg_core::{
    CodecId, CodecParameters, Decoder, Encoder, EncoderConfig, Error, Options, PixelFormat, Result, VideoFrame,
};

struct Info {
    width: usize,
    height: usize,
    top_down: bool,
    bpp: u16,
    compression: u32,
    masks: [u32; 4],
    data_offset: usize,
    pal_offset: usize,
    pal_entry: usize,
    pal_count: usize,
}

fn parse(d: &[u8]) -> Result<Info> {
    let mut r = Rd::new(d);
    if r.bytes(2)? != b"BM" {
        return Err(Error::invalid("bmp: bad signature"));
    }
    r.skip(8)?;
    let data_offset = r.u32le()? as usize;
    let dib = r.u32le()? as usize;
    let (width, height, top_down, bpp, compression, clr_used);
    if dib == 12 {
        width = r.u16le()? as usize;
        height = r.u16le()? as usize;
        top_down = false;
        r.skip(2)?;
        bpp = r.u16le()?;
        compression = 0;
        clr_used = 0;
    } else if dib >= 40 && dib <= 1024 {
        let w = r.u32le()? as i32;
        let h = r.u32le()? as i32;
        if w <= 0 || h == 0 || h == i32::MIN {
            return Err(Error::invalid("bmp: invalid dimensions"));
        }
        width = w as usize;
        height = h.unsigned_abs() as usize;
        top_down = h < 0;
        r.skip(2)?;
        bpp = r.u16le()?;
        compression = r.u32le()?;
        r.skip(12)?;
        clr_used = r.u32le()? as usize;
        r.skip(4)?;
    } else {
        return Err(Error::invalid("bmp: unsupported header size"));
    }
    check_dims(width, height)?;
    if !matches!(bpp, 1 | 4 | 8 | 16 | 24 | 32) {
        return Err(Error::invalid(format!("bmp: unsupported bit depth {bpp}")));
    }
    let mut masks = match bpp {
        16 => [0x7C00, 0x03E0, 0x001F, 0],
        _ => [0x00FF_0000, 0x0000_FF00, 0x0000_00FF, 0xFF00_0000],
    };
    let mut pal_offset = 14 + dib;
    match compression {
        0 => {}
        1 if bpp == 8 => {}
        2 if bpp == 4 => {}
        3 | 6 if bpp == 16 || bpp == 32 => {
            // Masks live inside V2+ headers, or directly after a 40 byte header.
            let n = if dib >= 56 || (dib == 40 && compression == 6) { 4 } else { 3 };
            let mut m = Rd::new(d);
            m.skip(14 + 40)?;
            masks[3] = 0;
            for k in masks.iter_mut().take(n) {
                *k = m.u32le()?;
            }
            if dib == 40 {
                pal_offset += n * 4;
            }
            if masks[..3].iter().any(|&k| k == 0) {
                return Err(Error::invalid("bmp: invalid channel masks"));
            }
        }
        _ => return Err(Error::unsupported(format!("bmp: compression {compression} with {bpp} bpp"))),
    }
    let pal_entry = if dib == 12 { 3 } else { 4 };
    let mut pal_count = 0;
    if bpp <= 8 {
        pal_count = if clr_used > 0 { clr_used.min(256) } else { 1 << bpp };
        let room = data_offset.min(d.len()).saturating_sub(pal_offset) / pal_entry;
        pal_count = pal_count.min(room);
    }
    if data_offset > d.len() {
        return Err(Error::invalid("bmp: pixel data offset beyond end of file"));
    }
    Ok(Info { width, height, top_down, bpp, compression, masks, data_offset, pal_offset, pal_entry, pal_count })
}

fn out_format(i: &Info) -> PixelFormat {
    match i.bpp {
        1 | 4 | 8 => PixelFormat::Pal8,
        16 => PixelFormat::Rgb24,
        24 => PixelFormat::Bgr24,
        _ => PixelFormat::Bgra,
    }
}

pub(crate) fn probe_info(d: &[u8]) -> Option<(usize, usize, PixelFormat)> {
    // The pixel data need not be present for a header probe.
    let mut r = Rd::new(d);
    if r.bytes(2).ok()? != b"BM" {
        return None;
    }
    let mut head = d[..d.len().min(14 + 124 + 16)].to_vec();
    if head.len() >= 14 {
        head[10..14].copy_from_slice(&0u32.to_le_bytes());
    }
    let i = parse(&head).ok()?;
    Some((i.width, i.height, out_format(&i)))
}

/// Channel extractor for an arbitrary contiguous bit mask.
#[derive(Clone, Copy)]
struct Chan {
    mask: u32,
    shift: u32,
    bits: u32,
}

impl Chan {
    fn new(mask: u32) -> Chan {
        if mask == 0 {
            return Chan { mask: 0, shift: 0, bits: 0 };
        }
        let shift = mask.trailing_zeros();
        Chan { mask, shift, bits: 32 - (mask >> shift).leading_zeros() }
    }
    #[inline(always)]
    fn get(&self, px: u32) -> u8 {
        if self.bits == 0 {
            return 255;
        }
        let v = (px & self.mask) >> self.shift;
        if self.bits >= 8 {
            return (v >> (self.bits - 8)) as u8;
        }
        // Widen by bit replication (5 bits: abcde -> abcdeabc), like swscale.
        let mut out = 0u32;
        let mut filled = 0;
        while filled < 8 {
            out = (out << self.bits) | v;
            filled += self.bits;
        }
        (out >> (filled - 8)) as u8
    }
}

fn decode_rle(d: &[u8], w: usize, h: usize, rle4: bool) -> Vec<u8> {
    let mut out = vec![0u8; w * h];
    let (mut x, mut y) = (0usize, 0usize);
    let mut p = 0;
    let mut put = |x: usize, y: usize, v: u8| {
        if x < w && y < h {
            out[y * w + x] = v;
        }
    };
    while p + 1 < d.len() && y < h {
        let (n, c) = (d[p] as usize, d[p + 1]);
        p += 2;
        if n > 0 {
            for k in 0..n {
                let v = if rle4 {
                    if k & 1 == 0 {
                        c >> 4
                    } else {
                        c & 15
                    }
                } else {
                    c
                };
                put(x, y, v);
                x += 1;
            }
            continue;
        }
        match c {
            0 => {
                x = 0;
                y += 1;
            }
            1 => break,
            2 => {
                if p + 1 >= d.len() {
                    break;
                }
                x += d[p] as usize;
                y += d[p + 1] as usize;
                p += 2;
            }
            n => {
                let n = n as usize;
                let bytes = if rle4 { (n + 1) / 2 } else { n };
                if p + bytes > d.len() {
                    break;
                }
                for k in 0..n {
                    let v = if rle4 {
                        let b = d[p + k / 2];
                        if k & 1 == 0 {
                            b >> 4
                        } else {
                            b & 15
                        }
                    } else {
                        d[p + k]
                    };
                    put(x, y, v);
                    x += 1;
                }
                p += bytes + (bytes & 1);
            }
        }
    }
    out
}

pub(crate) fn decode(d: &[u8]) -> Result<VideoFrame> {
    let i = parse(d)?;
    let (w, h) = (i.width, i.height);
    let fmt = out_format(&i);
    let mut f = VideoFrame::new(fmt, w, h);
    let pix = &d[i.data_offset..];
    // Map output row -> stored row.
    let src_y = |y: usize| if i.top_down { y } else { h - 1 - y };
    if i.bpp <= 8 {
        let mut pal = Vec::with_capacity(i.pal_count);
        for k in 0..i.pal_count {
            let o = i.pal_offset + k * i.pal_entry;
            match d.get(o..o + 3) {
                Some(c) => pal.push([c[0], c[1], c[2], 255]),
                None => break,
            }
        }
        put_palette(&mut f, &pal);
    }
    let dst_stride = f.planes[0].stride;
    if i.compression == 1 || i.compression == 2 {
        let idx = decode_rle(pix, w, h, i.compression == 2);
        for y in 0..h {
            // RLE data is always bottom-up.
            f.planes[0].data[y * dst_stride..][..w].copy_from_slice(&idx[(h - 1 - y) * w..][..w]);
        }
        return Ok(f);
    }
    let stride = (w * i.bpp as usize + 31) / 32 * 4;
    let row_bytes = (w * i.bpp as usize + 7) / 8;
    if pix.len() < row_bytes {
        return Err(Error::invalid("bmp: truncated pixel data"));
    }
    let chans = i.masks.map(Chan::new);
    let mut any_alpha = false;
    for y in 0..h {
        let o = src_y(y) * stride;
        let Some(src) = pix.get(o..o + row_bytes) else { continue };
        let dst = &mut f.planes[0].data[y * dst_stride..(y + 1) * dst_stride];
        match i.bpp {
            1 => {
                for (x, o) in dst[..w].iter_mut().enumerate() {
                    *o = (src[x >> 3] >> (7 - (x & 7))) & 1;
                }
            }
            4 => {
                for (x, o) in dst[..w].iter_mut().enumerate() {
                    *o = if x & 1 == 0 { src[x >> 1] >> 4 } else { src[x >> 1] & 15 };
                }
            }
            8 => dst[..w].copy_from_slice(src),
            16 => {
                for (o, s) in dst.chunks_exact_mut(3).zip(src.chunks_exact(2)) {
                    let px = u16::from_le_bytes([s[0], s[1]]) as u32;
                    o[0] = chans[0].get(px);
                    o[1] = chans[1].get(px);
                    o[2] = chans[2].get(px);
                }
            }
            24 => dst[..w * 3].copy_from_slice(src),
            _ => {
                if i.compression == 0 {
                    dst[..w * 4].copy_from_slice(src);
                    any_alpha |= src.chunks_exact(4).any(|p| p[3] != 0);
                } else {
                    for (o, s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
                        let px = u32::from_le_bytes([s[0], s[1], s[2], s[3]]);
                        o[0] = chans[2].get(px);
                        o[1] = chans[1].get(px);
                        o[2] = chans[0].get(px);
                        o[3] = chans[3].get(px);
                        any_alpha |= o[3] != 0;
                    }
                }
            }
        }
    }
    if i.bpp == 32 && !any_alpha {
        // An all-zero alpha channel means "no alpha".
        for p in f.planes[0].data.chunks_exact_mut(4) {
            p[3] = 255;
        }
    }
    Ok(f)
}

pub(crate) fn make_decoder(_p: &CodecParameters, _o: &Options) -> Result<Box<dyn Decoder>> {
    ImageDecoder::boxed(decode)
}

pub(crate) const ENC_FORMATS: &[PixelFormat] =
    &[PixelFormat::Bgr24, PixelFormat::Bgra, PixelFormat::Pal8, PixelFormat::Gray8, PixelFormat::MonoBlack];

pub(crate) fn encode(f: &VideoFrame) -> Result<Vec<u8>> {
    let (w, h) = (f.width, f.height);
    check_dims(w, h)?;
    let (bpp, ncol): (usize, usize) = match f.format {
        PixelFormat::Bgr24 => (24, 0),
        PixelFormat::Bgra => (32, 0),
        PixelFormat::Pal8 | PixelFormat::Gray8 => (8, 256),
        PixelFormat::MonoBlack => (1, 2),
        other => return Err(Error::unsupported(format!("bmp: cannot encode pixel format {other}"))),
    };
    let row_bytes = (w * bpp + 7) / 8;
    let stride = (w * bpp + 31) / 32 * 4;
    let p = &f.planes[0];
    if p.stride < row_bytes || p.data.len() < p.stride * (h - 1) + row_bytes {
        return Err(Error::invalid("bmp: frame buffer too small"));
    }
    let data_offset = 14 + 40 + ncol * 4;
    let size = data_offset + stride * h;
    if size > u32::MAX as usize {
        return Err(Error::invalid("bmp: picture too large"));
    }
    let mut out = Vec::with_capacity(size);
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&(size as u32).to_le_bytes());
    out.extend_from_slice(&[0; 4]);
    out.extend_from_slice(&(data_offset as u32).to_le_bytes());
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&(w as u32).to_le_bytes());
    out.extend_from_slice(&(h as u32).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&(bpp as u16).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&((stride * h) as u32).to_le_bytes());
    out.extend_from_slice(&[0; 16]);
    match f.format {
        PixelFormat::Pal8 => {
            let pal = f.planes.get(1).map(|p| &p.data[..]).unwrap_or(&[]);
            if pal.len() < 1024 {
                return Err(Error::invalid("bmp: pal8 frame without palette"));
            }
            for e in pal.chunks_exact(4).take(256) {
                out.extend_from_slice(&[e[0], e[1], e[2], 0]);
            }
        }
        PixelFormat::Gray8 => {
            for v in 0..=255u8 {
                out.extend_from_slice(&[v, v, v, 0]);
            }
        }
        PixelFormat::MonoBlack => out.extend_from_slice(&[0, 0, 0, 0, 255, 255, 255, 0]),
        _ => {}
    }
    let pad = [0u8; 3];
    for y in (0..h).rev() {
        out.extend_from_slice(&p.data[y * p.stride..][..row_bytes]);
        out.extend_from_slice(&pad[..stride - row_bytes]);
    }
    Ok(out)
}

pub(crate) fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    ImageEncoder::boxed(CodecId::Bmp, cfg, ENC_FORMATS, Box::new(encode))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    #[test]
    fn roundtrip() {
        for &fmt in ENC_FORMATS {
            for (w, h) in [(1, 1), (5, 3), (31, 9), (64, 48)] {
                let f = test_frame(fmt, w, h);
                let b = encode(&f).unwrap();
                let d = decode(&b).unwrap();
                let want_fmt = match fmt {
                    PixelFormat::Gray8 | PixelFormat::MonoBlack => PixelFormat::Pal8,
                    o => o,
                };
                assert_eq!(d.format, want_fmt);
                assert_eq!(probe_info(&b[..b.len().min(200)]), Some((w, h, want_fmt)));
                let got = fffmpeg_core::pixconv::convert(&d, PixelFormat::Bgra).unwrap().to_packed_bytes();
                let mut src = f.clone();
                if fmt == PixelFormat::Pal8 {
                    // BMP palettes have no alpha
                    for e in src.planes[1].data.chunks_exact_mut(4) {
                        e[3] = 255;
                    }
                }
                if fmt == PixelFormat::Bgra {
                    // an all-zero alpha channel is read back as opaque
                    if f.planes[0].data.chunks_exact(4).any(|p| p[3] != 0) {
                        assert_bytes!(d.to_packed_bytes(), f.to_packed_bytes());
                    }
                } else {
                    let want = fffmpeg_core::pixconv::convert(&src, PixelFormat::Bgra).unwrap().to_packed_bytes();
                    assert_bytes!(got, want, "{fmt} {w}x{h}");
                }
            }
        }
    }

    #[test]
    fn rle8_and_rle4() {
        // 4x2 RLE8: bottom row = 4 x idx1, top row = absolute 2,3 then run of 2 x idx0
        let mut b = Vec::new();
        let pixels: &[u8] = &[4, 1, 0, 0, 0, 3, 2, 3, 9, 0, 1, 0, 0, 1];
        let pal_n = 4usize;
        let off = 14 + 40 + pal_n * 4;
        b.extend_from_slice(b"BM");
        b.extend_from_slice(&((off + pixels.len()) as u32).to_le_bytes());
        b.extend_from_slice(&[0; 4]);
        b.extend_from_slice(&(off as u32).to_le_bytes());
        b.extend_from_slice(&40u32.to_le_bytes());
        b.extend_from_slice(&4u32.to_le_bytes());
        b.extend_from_slice(&2u32.to_le_bytes());
        b.extend_from_slice(&1u16.to_le_bytes());
        b.extend_from_slice(&8u16.to_le_bytes());
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&[0; 12]);
        b.extend_from_slice(&(pal_n as u32).to_le_bytes());
        b.extend_from_slice(&[0; 4]);
        for i in 0..pal_n as u8 {
            b.extend_from_slice(&[i * 10, i * 20, i * 30, 0]);
        }
        b.extend_from_slice(pixels);
        let f = decode(&b).unwrap();
        assert_eq!(f.format, PixelFormat::Pal8);
        assert_eq!(&f.planes[0].data[..8], &[2, 3, 9, 0, 1, 1, 1, 1]);
        assert_eq!(&f.planes[1].data[4..8], &[10, 20, 30, 255]);
        // RLE4 variant: run of 4 alternating 1,2
        let mut b4 = b.clone();
        b4[28] = 4;
        b4[30] = 2;
        let n = b4.len() - pixels.len();
        b4.truncate(n);
        b4.extend_from_slice(&[4, 0x12, 0, 0, 0, 3, 0x30, 0x10, 0, 1]);
        let f = decode(&b4).unwrap();
        assert_eq!(&f.planes[0].data[..8], &[3, 0, 1, 0, 1, 2, 1, 2]);
    }

    #[test]
    fn garbage_is_safe() {
        let f = test_frame(PixelFormat::Bgr24, 20, 10);
        let b = encode(&f).unwrap();
        for n in 0..b.len() {
            let _ = decode(&b[..n]);
        }
        for i in 0..60 {
            for v in [0u8, 1, 0x7f, 0x80, 0xff] {
                let mut bad = b.clone();
                bad[i] = v;
                let _ = decode(&bad);
                let _ = probe_info(&bad);
            }
        }
    }

    #[test]
    fn interop() {
        let Some(dir) = TempDir::new("bmp") else { return };
        // ours -> ffmpeg
        for &fmt in ENC_FORMATS {
            let f = test_frame(fmt, 67, 35);
            let path = dir.file(&format!("o_{}.bmp", fmt.name()));
            std::fs::write(&path, encode(&f).unwrap()).unwrap();
            let raw = ffmpeg_decode(&path, "bgra").expect("ffmpeg failed on our bmp");
            let mut src = f.clone();
            if fmt == PixelFormat::Pal8 {
                for e in src.planes[1].data.chunks_exact_mut(4) {
                    e[3] = 255;
                }
            }
            let want = fffmpeg_core::pixconv::convert(&src, PixelFormat::Bgra).unwrap().to_packed_bytes();
            assert_bytes!(raw, want, "{fmt}");
        }
        // ffmpeg -> ours
        for (ff, cmp) in [
            ("bgr24", "bgr24"),
            ("bgra", "bgra"),
            ("pal8", "bgra"),
            ("gray", "bgra"),
            ("monow", "bgra"),
            ("rgb555le", "rgb24"),
            ("rgb565le", "rgb24"),
        ] {
            let path = dir.file(&format!("i_{ff}.bmp"));
            assert!(ffmpeg_make(&["-pix_fmt", ff], &path, 77, 41), "{ff}");
            let d = decode(&std::fs::read(&path).unwrap()).unwrap();
            let fmt = PixelFormat::from_name(cmp).unwrap();
            let got = fffmpeg_core::pixconv::convert(&d, fmt).unwrap().to_packed_bytes();
            assert_bytes!(got, ffmpeg_decode(&path, cmp).unwrap(), "{ff}");
        }
    }
}
