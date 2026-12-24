//! Baseline TIFF: strip based, uncompressed / PackBits / LZW / Deflate decoding of
//! bilevel, gray, palette, RGB and RGBA pictures (8 / 16 bit); uncompressed,
//! PackBits and Deflate encoding.
use crate::util::{check_dims, put_palette, ImageDecoder, ImageEncoder};
use crate::zlib::{inflate_zlib, zlib_compress};
use fffmpeg_core::{
    CodecId, CodecParameters, Decoder, Encoder, EncoderConfig, Error, Options, PixelFormat, Result, VideoFrame,
};

struct Reader<'a> {
    d: &'a [u8],
    le: bool,
}

impl Reader<'_> {
    fn u16(&self, o: usize) -> Result<u32> {
        let b = self.d.get(o..o + 2).ok_or_else(|| Error::invalid("tiff: truncated"))?;
        Ok(if self.le { u16::from_le_bytes([b[0], b[1]]) } else { u16::from_be_bytes([b[0], b[1]]) } as u32)
    }
    fn u32(&self, o: usize) -> Result<u32> {
        let b = self.d.get(o..o + 4).ok_or_else(|| Error::invalid("tiff: truncated"))?;
        Ok(if self.le {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        } else {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        })
    }
    /// Values of an IFD entry located at `e` (BYTE / SHORT / LONG), at most `cap` of them.
    fn values(&self, e: usize, cap: usize) -> Result<Vec<u32>> {
        let ty = self.u16(e + 2)?;
        let count = self.u32(e + 4)? as usize;
        let size = match ty {
            1 | 6 | 7 => 1,
            3 | 8 => 2,
            4 | 9 => 4,
            _ => return Err(Error::invalid("tiff: unsupported field type")),
        };
        if count > cap {
            return Err(Error::invalid("tiff: field too large"));
        }
        let base = if count * size <= 4 { e + 8 } else { self.u32(e + 8)? as usize };
        let mut v = Vec::with_capacity(count);
        for i in 0..count {
            let o = base.checked_add(i * size).ok_or_else(|| Error::invalid("tiff: bad offset"))?;
            v.push(match size {
                1 => *self.d.get(o).ok_or_else(|| Error::invalid("tiff: truncated"))? as u32,
                2 => self.u16(o)?,
                _ => self.u32(o)?,
            });
        }
        Ok(v)
    }
}

#[derive(Default)]
struct Ifd {
    width: usize,
    height: usize,
    bits: Vec<u32>,
    compression: u32,
    photometric: u32,
    strip_offsets: Vec<u32>,
    spp: usize,
    rows_per_strip: usize,
    strip_counts: Vec<u32>,
    planar: u32,
    predictor: u32,
    colormap: Vec<u32>,
    extra: Vec<u32>,
    fill_order: u32,
    tiled: bool,
}

fn parse(d: &[u8]) -> Result<(Reader<'_>, Ifd)> {
    if d.len() < 8 {
        return Err(Error::invalid("tiff: too short"));
    }
    let le = match &d[..2] {
        b"II" => true,
        b"MM" => false,
        _ => return Err(Error::invalid("tiff: bad byte order mark")),
    };
    let r = Reader { d, le };
    if r.u16(2)? != 42 {
        return Err(Error::invalid("tiff: bad magic (BigTIFF is not supported)"));
    }
    let ifd_off = r.u32(4)? as usize;
    let n = r.u16(ifd_off)? as usize;
    let mut ifd = Ifd {
        spp: 1,
        compression: 1,
        planar: 1,
        predictor: 1,
        photometric: 1,
        fill_order: 1,
        rows_per_strip: usize::MAX,
        ..Default::default()
    };
    const MAX_STRIPS: usize = 1 << 24;
    for i in 0..n {
        let e = ifd_off + 2 + i * 12;
        let tag = r.u16(e)?;
        let one = |r: &Reader| -> Result<u32> {
            r.values(e, 16)?.first().copied().ok_or_else(|| Error::invalid("tiff: empty field"))
        };
        match tag {
            256 => ifd.width = one(&r)? as usize,
            257 => ifd.height = one(&r)? as usize,
            258 => ifd.bits = r.values(e, 16)?,
            259 => ifd.compression = one(&r)?,
            262 => ifd.photometric = one(&r)?,
            266 => ifd.fill_order = one(&r)?,
            273 => ifd.strip_offsets = r.values(e, MAX_STRIPS)?,
            277 => ifd.spp = one(&r)? as usize,
            278 => ifd.rows_per_strip = one(&r)? as usize,
            279 => ifd.strip_counts = r.values(e, MAX_STRIPS)?,
            284 => ifd.planar = one(&r)?,
            317 => ifd.predictor = one(&r)?,
            320 => ifd.colormap = r.values(e, 3 * 65536)?,
            322 | 323 | 324 | 325 => ifd.tiled = true,
            338 => ifd.extra = r.values(e, 16)?,
            _ => {}
        }
    }
    check_dims(ifd.width, ifd.height)?;
    if ifd.bits.is_empty() {
        ifd.bits = vec![1];
    }
    if ifd.spp == 0 || ifd.spp > 4 || ifd.bits.iter().any(|&b| b != ifd.bits[0]) {
        return Err(Error::unsupported("tiff: unsupported sample layout"));
    }
    if ifd.rows_per_strip == 0 {
        return Err(Error::invalid("tiff: RowsPerStrip is zero"));
    }
    Ok((r, ifd))
}

fn out_format(i: &Ifd) -> Result<PixelFormat> {
    use PixelFormat::*;
    let bits = i.bits[0];
    Ok(match (i.photometric, i.spp, bits) {
        (0, 1, 1) => MonoWhite,
        (1, 1, 1) => MonoBlack,
        (0 | 1, 1, 8) => Gray8,
        (0 | 1, 1, 16) => Gray16le,
        (0 | 1, 2, 8) => Ya8,
        (0 | 1, 2, 16) => Rgba64le,
        (3, 1, 8) => Pal8,
        (2, 3, 8) => Rgb24,
        (2, 3, 16) => Rgb48le,
        (2, 4, 8) => Rgba,
        (2, 4, 16) => Rgba64le,
        _ => {
            return Err(Error::unsupported(format!(
                "tiff: photometric {} with {} x {} bit samples",
                i.photometric, i.spp, bits
            )))
        }
    })
}

pub(crate) fn probe_info(d: &[u8]) -> Option<(usize, usize, PixelFormat)> {
    let (_, i) = parse(d).ok()?;
    Some((i.width, i.height, out_format(&i).ok()?))
}

fn unpackbits(src: &[u8], out: &mut [u8]) {
    let mut p = 0;
    let mut o = 0;
    while p < src.len() && o < out.len() {
        let c = src[p] as i8;
        p += 1;
        if c >= 0 {
            let n = (c as usize + 1).min(out.len() - o).min(src.len() - p);
            out[o..o + n].copy_from_slice(&src[p..p + n]);
            p += c as usize + 1;
            o += n;
        } else if c != -128 {
            let n = (1 - c as isize) as usize;
            let Some(&v) = src.get(p) else { break };
            p += 1;
            let n = n.min(out.len() - o);
            out[o..o + n].fill(v);
            o += n;
        }
    }
}

/// TIFF LZW: MSB-first codes, "early change" width switching.
fn unlzw(src: &[u8], out: &mut [u8]) {
    let mut prefix = [0u16; 4096];
    let mut suffix = [0u8; 4096];
    let mut first = [0u8; 4096];
    let mut length = [0u16; 4096];
    for i in 0..256 {
        suffix[i] = i as u8;
        first[i] = i as u8;
        length[i] = 1;
    }
    let mut width = 9u32;
    let mut next = 258usize;
    let mut prev: Option<usize> = None;
    let mut acc = 0u64;
    let mut nbits = 0u32;
    let mut ip = 0;
    let mut pos = 0;
    while pos < out.len() {
        while nbits < width {
            if ip >= src.len() {
                return;
            }
            acc = acc << 8 | src[ip] as u64;
            ip += 1;
            nbits += 8;
        }
        let code = ((acc >> (nbits - width)) & ((1 << width) - 1)) as usize;
        nbits -= width;
        if code == 256 {
            width = 9;
            next = 258;
            prev = None;
            continue;
        }
        if code == 257 {
            return;
        }
        match prev {
            None => {
                if code > 255 {
                    return;
                }
            }
            Some(p) => {
                if code < next {
                    if next < 4096 {
                        prefix[next] = p as u16;
                        suffix[next] = first[code];
                        first[next] = first[p];
                        length[next] = length[p] + 1;
                        next += 1;
                    }
                } else if code == next && next < 4096 {
                    prefix[next] = p as u16;
                    suffix[next] = first[p];
                    first[next] = first[p];
                    length[next] = length[p] + 1;
                    next += 1;
                } else {
                    return;
                }
            }
        }
        let len = length[code] as usize;
        let avail = out.len() - pos;
        let mut c = code;
        let mut i = len;
        while i > 0 {
            i -= 1;
            if i < avail {
                out[pos + i] = suffix[c];
            }
            c = prefix[c] as usize;
        }
        pos += len.min(avail);
        prev = Some(code);
        if next + 1 >= (1 << width) && width < 12 {
            width += 1;
        }
    }
}

pub(crate) fn decode(d: &[u8]) -> Result<VideoFrame> {
    let (r, i) = parse(d)?;
    let fmt = out_format(&i)?;
    if i.tiled {
        return Err(Error::unsupported("tiff: tiled images are not supported"));
    }
    if !matches!(i.compression, 1 | 5 | 8 | 32946 | 32773) {
        return Err(Error::unsupported(format!("tiff: compression scheme {}", i.compression)));
    }
    if i.fill_order == 2 {
        return Err(Error::unsupported("tiff: LSB-first fill order"));
    }
    if i.strip_offsets.is_empty() {
        return Err(Error::invalid("tiff: no strips"));
    }
    let (w, h) = (i.width, i.height);
    let bits = i.bits[0] as usize;
    let bytes = bits / 8;
    let planes = if i.planar == 2 && i.spp > 1 { i.spp } else { 1 };
    let chans = if planes > 1 { 1 } else { i.spp };
    let row_bytes = (w * chans * bits + 7) / 8;
    let rps = i.rows_per_strip.min(h);
    let strips_per_plane = (h + rps - 1) / rps;
    // Decode every plane into a contiguous buffer.
    let mut bufs: Vec<Vec<u8>> = Vec::with_capacity(planes);
    for pl in 0..planes {
        let mut buf = vec![0u8; row_bytes * h];
        for s in 0..strips_per_plane {
            let idx = pl * strips_per_plane + s;
            let Some(&off) = i.strip_offsets.get(idx) else { break };
            let off = off as usize;
            if off >= d.len() {
                continue;
            }
            let count = match i.strip_counts.get(idx) {
                Some(&c) if c > 0 => (c as usize).min(d.len() - off),
                _ => d.len() - off,
            };
            let src = &d[off..off + count];
            let y0 = s * rps;
            let rows = rps.min(h - y0);
            let dst = &mut buf[y0 * row_bytes..(y0 + rows) * row_bytes];
            match i.compression {
                1 => {
                    let n = dst.len().min(src.len());
                    dst[..n].copy_from_slice(&src[..n]);
                }
                5 => unlzw(src, dst),
                32773 => unpackbits(src, dst),
                _ => {
                    let (v, n) = inflate_zlib(src, dst.len());
                    dst[..n].copy_from_slice(&v[..n]);
                }
            }
            if i.predictor == 2 && bits >= 8 {
                for row in dst.chunks_exact_mut(row_bytes) {
                    if bytes == 1 {
                        for x in chans..row.len() {
                            row[x] = row[x].wrapping_add(row[x - chans]);
                        }
                    } else {
                        let step = chans * 2;
                        for x in (step..row.len() - 1).step_by(2) {
                            let rd = |b: &[u8]| {
                                if r.le {
                                    u16::from_le_bytes([b[0], b[1]])
                                } else {
                                    u16::from_be_bytes([b[0], b[1]])
                                }
                            };
                            let v = rd(&row[x..]).wrapping_add(rd(&row[x - step..]));
                            let o = if r.le { v.to_le_bytes() } else { v.to_be_bytes() };
                            row[x..x + 2].copy_from_slice(&o);
                        }
                    }
                }
            }
        }
        bufs.push(buf);
    }
    // Interleave separate planes.
    let (data, row_bytes) = if planes > 1 {
        let rb = row_bytes * planes;
        let mut out = vec![0u8; rb * h];
        let unit = bytes.max(1);
        for (pl, b) in bufs.iter().enumerate() {
            for (o, s) in out.chunks_exact_mut(unit * planes).zip(b.chunks_exact(unit)) {
                o[pl * unit..(pl + 1) * unit].copy_from_slice(s);
            }
        }
        (out, rb)
    } else {
        (bufs.pop().unwrap(), row_bytes)
    };
    let mut f = VideoFrame::new(fmt, w, h);
    let stride = f.planes[0].stride;
    let invert = i.photometric == 0 && bits >= 8;
    let swap = bytes == 2 && !r.le;
    for (dst, src) in f.planes[0].data.chunks_exact_mut(stride).zip(data.chunks_exact(row_bytes)) {
        if fmt == PixelFormat::Rgba64le && i.spp == 2 {
            for (o, s) in dst.chunks_exact_mut(8).zip(src.chunks_exact(4)) {
                let (g, a) = if swap { ([s[1], s[0]], [s[3], s[2]]) } else { ([s[0], s[1]], [s[2], s[3]]) };
                o.copy_from_slice(&[g[0], g[1], g[0], g[1], g[0], g[1], a[0], a[1]]);
            }
            continue;
        }
        dst[..row_bytes].copy_from_slice(src);
        if swap {
            for c in dst[..row_bytes].chunks_exact_mut(2) {
                c.swap(0, 1);
            }
        }
        if invert {
            // WhiteIsZero: invert the gray channel (not alpha).
            if i.spp == 1 {
                dst[..row_bytes].iter_mut().for_each(|v| *v = !*v);
            } else {
                for px in dst[..row_bytes].chunks_exact_mut(2) {
                    px[0] = !px[0];
                }
            }
        }
    }
    if fmt == PixelFormat::Pal8 {
        let n = i.colormap.len() / 3;
        let pal: Vec<[u8; 4]> = (0..n.min(256))
            .map(|k| {
                [(i.colormap[2 * n + k] >> 8) as u8, (i.colormap[n + k] >> 8) as u8, (i.colormap[k] >> 8) as u8, 255]
            })
            .collect();
        put_palette(&mut f, &pal);
    }
    Ok(f)
}

pub(crate) fn make_decoder(_p: &CodecParameters, _o: &Options) -> Result<Box<dyn Decoder>> {
    ImageDecoder::boxed(decode)
}

pub(crate) const ENC_FORMATS: &[PixelFormat] = &[
    PixelFormat::Rgb24,
    PixelFormat::Rgba,
    PixelFormat::Gray8,
    PixelFormat::Gray16le,
    PixelFormat::Rgb48le,
    PixelFormat::Rgba64le,
    PixelFormat::Ya8,
    PixelFormat::MonoBlack,
];

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Compression {
    Raw,
    PackBits,
    Deflate,
}

fn packbits_row(row: &[u8], out: &mut Vec<u8>) {
    let n = row.len();
    let mut i = 0;
    while i < n {
        let mut run = 1;
        while i + run < n && run < 128 && row[i + run] == row[i] {
            run += 1;
        }
        if run >= 2 {
            out.push((1 - run as i32) as i8 as u8);
            out.push(row[i]);
            i += run;
            continue;
        }
        let start = i;
        i += 1;
        while i < n && i - start < 128 {
            if i + 2 < n && row[i] == row[i + 1] && row[i] == row[i + 2] {
                break;
            }
            i += 1;
        }
        out.push((i - start - 1) as u8);
        out.extend_from_slice(&row[start..i]);
    }
}

pub(crate) fn encode(f: &VideoFrame, comp: Compression) -> Result<Vec<u8>> {
    use PixelFormat::*;
    let (w, h) = (f.width, f.height);
    check_dims(w, h)?;
    let (spp, bits, photometric, alpha): (usize, usize, u16, bool) = match f.format {
        Rgb24 => (3, 8, 2, false),
        Rgba => (4, 8, 2, true),
        Gray8 => (1, 8, 1, false),
        Gray16le => (1, 16, 1, false),
        Rgb48le => (3, 16, 2, false),
        Rgba64le => (4, 16, 2, true),
        Ya8 => (2, 8, 1, true),
        MonoBlack => (1, 1, 1, false),
        other => return Err(Error::unsupported(format!("tiff: cannot encode pixel format {other}"))),
    };
    let rb = (w * spp * bits + 7) / 8;
    let p = &f.planes[0];
    if p.stride < rb || p.data.len() < p.stride * (h - 1) + rb {
        return Err(Error::invalid("tiff: frame buffer too small"));
    }
    let mut out = Vec::with_capacity(rb * h + 512);
    out.extend_from_slice(b"II*\0\0\0\0\0");
    let strip_off = out.len();
    match comp {
        Compression::Raw => {
            for y in 0..h {
                out.extend_from_slice(&p.data[y * p.stride..][..rb]);
            }
        }
        Compression::PackBits => {
            for y in 0..h {
                packbits_row(&p.data[y * p.stride..][..rb], &mut out);
            }
        }
        Compression::Deflate => {
            let mut raw = Vec::with_capacity(rb * h);
            for y in 0..h {
                raw.extend_from_slice(&p.data[y * p.stride..][..rb]);
            }
            out.extend_from_slice(&zlib_compress(&raw, 6));
        }
    }
    let strip_len = out.len() - strip_off;
    if out.len() % 2 == 1 {
        out.push(0);
    }
    if out.len() > u32::MAX as usize - 1024 {
        return Err(Error::invalid("tiff: picture too large"));
    }
    // BitsPerSample array (only needed out of line for more than two samples).
    let bits_off = out.len();
    if spp > 2 {
        for _ in 0..spp {
            out.extend_from_slice(&(bits as u16).to_le_bytes());
        }
    }
    let ifd_off = out.len() as u32;
    out[4..8].copy_from_slice(&ifd_off.to_le_bytes());
    let mut entries: Vec<(u16, u16, u32, u32)> = Vec::new();
    let short = |v: usize| v as u32;
    entries.push((256, 4, 1, w as u32));
    entries.push((257, 4, 1, h as u32));
    match spp {
        1 => entries.push((258, 3, 1, short(bits))),
        2 => entries.push((258, 3, 2, (bits | bits << 16) as u32)),
        _ => entries.push((258, 3, spp as u32, bits_off as u32)),
    }
    let comp_tag = match comp {
        Compression::Raw => 1,
        Compression::PackBits => 32773,
        Compression::Deflate => 8,
    };
    entries.push((259, 3, 1, comp_tag));
    entries.push((262, 3, 1, photometric as u32));
    entries.push((273, 4, 1, strip_off as u32));
    entries.push((277, 3, 1, spp as u32));
    entries.push((278, 4, 1, h as u32));
    entries.push((279, 4, 1, strip_len as u32));
    entries.push((284, 3, 1, 1));
    if alpha {
        entries.push((338, 3, 1, 2));
    }
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    for (tag, ty, count, value) in entries {
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&ty.to_le_bytes());
        out.extend_from_slice(&count.to_le_bytes());
        out.extend_from_slice(&value.to_le_bytes());
    }
    out.extend_from_slice(&[0; 4]);
    Ok(out)
}

pub(crate) fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    let comp = match cfg.options.get("compression_algo").map(|s| s.trim()) {
        None | Some("raw") | Some("none") => Compression::Raw,
        Some("packbits") => Compression::PackBits,
        Some("deflate") | Some("zip") => Compression::Deflate,
        Some(other) => {
            return Err(Error::arg(format!("tiff: unsupported compression_algo '{other}' (raw, packbits, deflate)")))
        }
    };
    ImageEncoder::boxed(CodecId::Tiff, cfg, ENC_FORMATS, Box::new(move |f| encode(f, comp)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    #[test]
    fn roundtrip() {
        for &fmt in ENC_FORMATS {
            for comp in [Compression::Raw, Compression::PackBits, Compression::Deflate] {
                for (w, h) in [(1, 1), (11, 6), (130, 70)] {
                    let mut f = test_frame(fmt, w, h);
                    let n = f.planes[0].data.len();
                    f.planes[0].data[n / 3..n / 2].fill(0);
                    let b = encode(&f, comp).unwrap();
                    let d = decode(&b).unwrap();
                    assert_eq!(d.format, fmt);
                    assert_bytes!(d.to_packed_bytes(), f.to_packed_bytes(), "{fmt} {comp:?} {w}x{h}");
                    assert_eq!(probe_info(&b), Some((w, h, fmt)));
                }
            }
        }
    }

    #[test]
    fn garbage_is_safe() {
        let b = encode(&test_frame(PixelFormat::Rgb24, 16, 8), Compression::PackBits).unwrap();
        for n in 0..b.len() {
            let _ = decode(&b[..n]);
        }
        for i in 0..b.len() {
            for v in [0u8, 0xff, 0x80] {
                let mut bad = b.clone();
                bad[i] = v;
                let _ = decode(&bad);
            }
        }
    }

    #[test]
    fn interop() {
        let Some(dir) = TempDir::new("tiff") else { return };
        for &fmt in ENC_FORMATS {
            for comp in [Compression::Raw, Compression::PackBits, Compression::Deflate] {
                let f = test_frame(fmt, 61, 37);
                let path = dir.file(&format!("o_{}_{comp:?}.tiff", fmt.name()));
                std::fs::write(&path, encode(&f, comp).unwrap()).unwrap();
                let raw = ffmpeg_decode(&path, fmt.name())
                    .unwrap_or_else(|| panic!("ffmpeg failed on our tiff {fmt} {comp:?}"));
                assert_bytes!(raw, f.to_packed_bytes(), "{fmt} {comp:?}");
            }
        }
        for (ff, fmt) in [
            ("rgb24", PixelFormat::Rgb24),
            ("rgba", PixelFormat::Rgba),
            ("gray", PixelFormat::Gray8),
            ("gray16le", PixelFormat::Gray16le),
            ("rgb48le", PixelFormat::Rgb48le),
            ("rgba64le", PixelFormat::Rgba64le),
            ("ya8", PixelFormat::Ya8),
            ("pal8", PixelFormat::Pal8),
            ("monob", PixelFormat::MonoBlack),
        ] {
            for comp in ["raw", "packbits", "lzw", "deflate"] {
                let path = dir.file(&format!("i_{ff}_{comp}.tiff"));
                assert!(ffmpeg_make(&["-pix_fmt", ff, "-compression_algo", comp], &path, 73, 45), "{ff} {comp}");
                let d = decode(&std::fs::read(&path).unwrap()).unwrap_or_else(|e| panic!("{ff} {comp}: {e}"));
                let cmp = if fmt == PixelFormat::Pal8 { PixelFormat::Bgra } else { fmt };
                let got = fffmpeg_core::pixconv::convert(&d, cmp).unwrap().to_packed_bytes();
                assert_bytes!(got, ffmpeg_decode(&path, cmp.name()).unwrap(), "{ff} {comp}");
            }
        }
    }
}
