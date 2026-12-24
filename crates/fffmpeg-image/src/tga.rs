//! Truevision TGA decoder (types 1/2/3/9/10/11) and encoder.
use crate::util::{check_dims, put_palette, ImageDecoder, ImageEncoder, Rd};
use fffmpeg_core::{
    CodecId, CodecParameters, Decoder, Encoder, EncoderConfig, Error, Options, PixelFormat, Result, VideoFrame,
};

struct Info {
    id_len: usize,
    cmap_type: u8,
    kind: u8,
    rle: bool,
    cmap_first: usize,
    cmap_len: usize,
    cmap_bits: u8,
    width: usize,
    height: usize,
    bpp: u8,
    top: bool,
    right: bool,
}

fn parse(d: &[u8]) -> Result<Info> {
    let mut r = Rd::new(d);
    let id_len = r.u8()? as usize;
    let cmap_type = r.u8()?;
    let ty = r.u8()?;
    let cmap_first = r.u16le()? as usize;
    let cmap_len = r.u16le()? as usize;
    let cmap_bits = r.u8()?;
    r.skip(4)?;
    let width = r.u16le()? as usize;
    let height = r.u16le()? as usize;
    let bpp = r.u8()?;
    let desc = r.u8()?;
    let (kind, rle) = match ty {
        1 | 2 | 3 => (ty, false),
        9 | 10 | 11 => (ty - 8, true),
        _ => return Err(Error::invalid("tga: unsupported image type")),
    };
    let ok = match kind {
        1 => bpp == 8 && cmap_type == 1 && matches!(cmap_bits, 15 | 16 | 24 | 32),
        2 => matches!(bpp, 15 | 16 | 24 | 32),
        _ => matches!(bpp, 8 | 16),
    };
    if !ok || cmap_type > 1 {
        return Err(Error::invalid("tga: unsupported pixel layout"));
    }
    check_dims(width, height)?;
    Ok(Info {
        id_len,
        cmap_type,
        kind,
        rle,
        cmap_first,
        cmap_len,
        cmap_bits,
        width,
        height,
        bpp,
        top: desc & 0x20 != 0,
        right: desc & 0x10 != 0,
    })
}

fn out_format(i: &Info) -> PixelFormat {
    match (i.kind, i.bpp) {
        (1, _) => PixelFormat::Pal8,
        (2, 15 | 16) => PixelFormat::Rgb24,
        (2, 24) => PixelFormat::Bgr24,
        (2, _) => PixelFormat::Bgra,
        (_, 8) => PixelFormat::Gray8,
        _ => PixelFormat::Ya8,
    }
}

pub(crate) fn probe_info(d: &[u8]) -> Option<(usize, usize, PixelFormat)> {
    let i = parse(d).ok()?;
    Some((i.width, i.height, out_format(&i)))
}

#[inline(always)]
fn rgb555(v: u16) -> [u8; 3] {
    // bit replication, like swscale's rgb555 -> rgb24
    let e = |c: u16| ((c << 3) | (c >> 2)) as u8;
    [e(v >> 10 & 31), e(v >> 5 & 31), e(v & 31)]
}

pub(crate) fn decode(d: &[u8]) -> Result<VideoFrame> {
    let i = parse(d)?;
    let (w, h) = (i.width, i.height);
    let mut r = Rd::new(d);
    r.skip(18 + i.id_len)?;
    let fmt = out_format(&i);
    let mut f = VideoFrame::new(fmt, w, h);
    if i.cmap_type == 1 {
        let eb = (i.cmap_bits as usize + 7) / 8;
        let table = r.bytes(i.cmap_len * eb)?;
        if i.kind == 1 {
            let mut pal = vec![[0u8, 0, 0, 255]; 256];
            for (k, e) in table.chunks_exact(eb).enumerate() {
                let Some(slot) = pal.get_mut(i.cmap_first + k) else { break };
                *slot = match eb {
                    2 => {
                        let c = rgb555(u16::from_le_bytes([e[0], e[1]]));
                        [c[2], c[1], c[0], 255]
                    }
                    3 => [e[0], e[1], e[2], 255],
                    _ => [e[0], e[1], e[2], e[3]],
                };
            }
            put_palette(&mut f, &pal);
        }
    }
    let bytes = (i.bpp as usize + 7) / 8;
    let total = w * h * bytes;
    let src = &d[r.p..];
    // Unpack to a flat pixel buffer in file order.
    let raw: std::borrow::Cow<[u8]> = if i.rle {
        let mut out = vec![0u8; total];
        let mut o = 0;
        let mut p = 0;
        while o < total && p < src.len() {
            let c = src[p];
            p += 1;
            let n = ((c & 127) as usize + 1) * bytes;
            let n = n.min(total - o);
            if c & 128 != 0 {
                let Some(px) = src.get(p..p + bytes) else { break };
                p += bytes;
                for t in out[o..o + n].chunks_mut(bytes) {
                    t.copy_from_slice(&px[..t.len()]);
                }
            } else {
                let avail = n.min(src.len() - p);
                out[o..o + avail].copy_from_slice(&src[p..p + avail]);
                p += n;
            }
            o += n;
        }
        if o == 0 {
            return Err(Error::invalid("tga: no pixel data"));
        }
        out.into()
    } else {
        if src.len() < w * bytes {
            return Err(Error::invalid("tga: truncated pixel data"));
        }
        src.into()
    };
    let stride = f.planes[0].stride;
    let row_in = w * bytes;
    for y in 0..h {
        let sy = if i.top { y } else { h - 1 - y };
        let Some(s) = raw.get(sy * row_in..(sy + 1) * row_in) else { continue };
        let dst = &mut f.planes[0].data[y * stride..(y + 1) * stride];
        match (i.kind, bytes) {
            (2, 2) => {
                for (o, c) in dst.chunks_exact_mut(3).zip(s.chunks_exact(2)) {
                    o.copy_from_slice(&rgb555(u16::from_le_bytes([c[0], c[1]])));
                }
            }
            _ => dst[..row_in].copy_from_slice(s),
        }
        if i.right {
            let ob = fmt.desc().bpp as usize / 8;
            let n = w;
            for x in 0..n / 2 {
                for k in 0..ob {
                    dst.swap(x * ob + k, (n - 1 - x) * ob + k);
                }
            }
        }
    }
    Ok(f)
}

pub(crate) fn make_decoder(_p: &CodecParameters, _o: &Options) -> Result<Box<dyn Decoder>> {
    ImageDecoder::boxed(decode)
}

pub(crate) const ENC_FORMATS: &[PixelFormat] =
    &[PixelFormat::Bgr24, PixelFormat::Bgra, PixelFormat::Gray8, PixelFormat::Pal8];

fn rle_row(row: &[u8], bytes: usize, out: &mut Vec<u8>) {
    let n = row.len() / bytes;
    let px = |i: usize| &row[i * bytes..(i + 1) * bytes];
    let mut i = 0;
    while i < n {
        // length of the run starting at i
        let mut run = 1;
        while i + run < n && run < 128 && px(i + run) == px(i) {
            run += 1;
        }
        if run >= 2 {
            out.push(0x80 | (run - 1) as u8);
            out.extend_from_slice(px(i));
            i += run;
            continue;
        }
        // literal stretch until the next run of >= 2 (>= 3 for single byte pixels)
        let start = i;
        i += 1;
        while i < n && i - start < 128 {
            let same = i + 1 < n && px(i + 1) == px(i);
            if same && (bytes > 1 || (i + 2 < n && px(i + 2) == px(i))) {
                break;
            }
            i += 1;
        }
        out.push((i - start - 1) as u8);
        out.extend_from_slice(&row[start * bytes..i * bytes]);
    }
}

pub(crate) fn encode(f: &VideoFrame, rle: bool) -> Result<Vec<u8>> {
    let (w, h) = (f.width, f.height);
    if w == 0 || h == 0 || w > 65535 || h > 65535 {
        return Err(Error::invalid("tga: picture size must be 1..65535"));
    }
    let (kind, bytes, desc): (u8, usize, u8) = match f.format {
        PixelFormat::Bgr24 => (2, 3, 0x20),
        PixelFormat::Bgra => (2, 4, 0x28),
        PixelFormat::Gray8 => (3, 1, 0x20),
        PixelFormat::Pal8 => (1, 1, 0x20),
        other => return Err(Error::unsupported(format!("targa: cannot encode pixel format {other}"))),
    };
    let p = &f.planes[0];
    if p.stride < w * bytes || p.data.len() < p.stride * (h - 1) + w * bytes {
        return Err(Error::invalid("tga: frame buffer too small"));
    }
    let mut out = Vec::with_capacity(w * h * bytes + 1024 + 64);
    out.extend_from_slice(&[0, (kind == 1) as u8, kind + if rle { 8 } else { 0 }]);
    if kind == 1 {
        let pal = f.planes.get(1).map(|p| &p.data[..]).unwrap_or(&[]);
        if pal.len() < 1024 {
            return Err(Error::invalid("tga: pal8 frame without palette"));
        }
        let alpha = pal.chunks_exact(4).any(|e| e[3] != 255);
        out.extend_from_slice(&[0, 0, 0, 1, if alpha { 32 } else { 24 }]);
        out.extend_from_slice(&[0; 4]);
        out.extend_from_slice(&(w as u16).to_le_bytes());
        out.extend_from_slice(&(h as u16).to_le_bytes());
        out.extend_from_slice(&[8, desc]);
        for e in pal.chunks_exact(4).take(256) {
            out.extend_from_slice(if alpha { &e[..4] } else { &e[..3] });
        }
    } else {
        out.extend_from_slice(&[0; 9]);
        out.extend_from_slice(&(w as u16).to_le_bytes());
        out.extend_from_slice(&(h as u16).to_le_bytes());
        out.extend_from_slice(&[(bytes * 8) as u8, desc]);
    }
    for y in 0..h {
        let row = &p.data[y * p.stride..][..w * bytes];
        if rle {
            rle_row(row, bytes, &mut out);
        } else {
            out.extend_from_slice(row);
        }
    }
    out.extend_from_slice(&[0; 8]);
    out.extend_from_slice(b"TRUEVISION-XFILE.\0");
    Ok(out)
}

pub(crate) fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    let rle = cfg.options.get_bool("rle", true);
    ImageEncoder::boxed(CodecId::Tga, cfg, ENC_FORMATS, Box::new(move |f| encode(f, rle)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    #[test]
    fn roundtrip() {
        for &fmt in ENC_FORMATS {
            for rle in [false, true] {
                for (w, h) in [(1, 1), (13, 7), (300, 40)] {
                    let mut f = test_frame(fmt, w, h);
                    // add flat areas so RLE runs happen
                    let n = f.planes[0].data.len();
                    f.planes[0].data[n / 3..n / 2].fill(7);
                    let b = encode(&f, rle).unwrap();
                    let d = decode(&b).unwrap();
                    assert_eq!(d.format, fmt);
                    assert_bytes!(d.to_packed_bytes(), f.to_packed_bytes(), "{fmt} rle={rle} {w}x{h}");
                    assert_eq!(probe_info(&b[..18]), Some((w, h, fmt)));
                }
            }
        }
        let flat = VideoFrame::new(PixelFormat::Bgr24, 500, 10);
        assert!(encode(&flat, true).unwrap().len() < 300);
    }

    #[test]
    fn garbage_is_safe() {
        let b = encode(&test_frame(PixelFormat::Bgra, 20, 10), true).unwrap();
        for n in 0..b.len() {
            let _ = decode(&b[..n]);
        }
        for i in 0..18 {
            for v in [0u8, 1, 9, 0x7f, 0xff] {
                let mut bad = b.clone();
                bad[i] = v;
                let _ = decode(&bad);
            }
        }
    }

    #[test]
    fn interop() {
        let Some(dir) = TempDir::new("tga") else { return };
        for &fmt in ENC_FORMATS {
            for rle in [false, true] {
                let f = test_frame(fmt, 71, 39);
                let path = dir.file(&format!("o_{}_{rle}.tga", fmt.name()));
                std::fs::write(&path, encode(&f, rle).unwrap()).unwrap();
                let raw = ffmpeg_decode(&path, "bgra").expect("ffmpeg failed on our tga");
                let want = fffmpeg_core::pixconv::convert(&f, PixelFormat::Bgra).unwrap().to_packed_bytes();
                assert_bytes!(raw, want, "{fmt} rle={rle}");
            }
        }
        for (ff, cmp) in
            [("bgr24", "bgr24"), ("bgra", "bgra"), ("gray", "gray"), ("rgb555le", "rgb24"), ("pal8", "bgra")]
        {
            for rle in ["0", "1"] {
                let path = dir.file(&format!("i_{ff}_{rle}.tga"));
                assert!(ffmpeg_make(&["-pix_fmt", ff, "-rle", rle], &path, 77, 41), "{ff}");
                let d = decode(&std::fs::read(&path).unwrap()).unwrap();
                let fmt = PixelFormat::from_name(cmp).unwrap();
                let got = fffmpeg_core::pixconv::convert(&d, fmt).unwrap().to_packed_bytes();
                assert_bytes!(got, ffmpeg_decode(&path, cmp).unwrap(), "{ff} rle={rle}");
            }
        }
    }
}
