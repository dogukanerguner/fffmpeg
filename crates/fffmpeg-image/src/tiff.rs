//! Baseline TIFF: strip based, uncompressed / PackBits / LZW / Deflate decoding and
//! encoding of bilevel, gray, palette, RGB, RGBA (8 / 16 bit) and YCbCr pictures (8 bit).
use crate::util::{check_dims, put_palette, ImageDecoder, ImageEncoder};
use crate::zlib::{inflate_zlib, zlib_compress};
use fffmpeg_core::{
    CodecId, CodecParameters, Decoder, Encoder, EncoderConfig, Error, Options, PixelFormat, Rational, Result,
    VideoFrame,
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
    /// Luma samples per chroma sample, across and down.
    subsampling: (u32, u32),
    /// Pixels per unit of length across and down, as fractions.
    density: [Option<Rational>; 2],
    tiled: bool,
}

impl Ifd {
    fn sar(&self) -> Option<Rational> {
        // more pixels per inch down than across: they are wide
        let [Some(x), Some(y)] = self.density else { return None };
        Some(Rational::new(y.num * x.den, y.den * x.num).reduced())
    }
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
        subsampling: (2, 2),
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
            282 | 283 => {
                let at = r.u32(e + 8)? as usize;
                let part = |o: usize| r.u32(at.saturating_add(o)).map(i64::from);
                if let (5, Ok(num), Ok(den)) = (r.u16(e + 2)?, part(0), part(4)) {
                    ifd.density[tag as usize - 282] = (num > 0 && den > 0).then(|| Rational::new(num, den));
                }
            }
            284 => ifd.planar = one(&r)?,
            317 => ifd.predictor = one(&r)?,
            320 => ifd.colormap = r.values(e, 3 * 65536)?,
            322 | 323 | 324 | 325 => ifd.tiled = true,
            338 => ifd.extra = r.values(e, 16)?,
            530 => {
                if let [x, y, ..] = r.values(e, 2)?[..] {
                    ifd.subsampling = (x, y);
                }
            }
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
        (6, 3, 8) if i.planar == 1 => match i.subsampling {
            (1, 1) => Yuv444p,
            (2, 1) => Yuv422p,
            (2, 2) => Yuv420p,
            (1, 2) => Yuv440p,
            (4, 1) => Yuv411p,
            (4, 4) => Yuv410p,
            (x, y) => return Err(Error::unsupported(format!("tiff: chroma subsampling {x}x{y}"))),
        },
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
    let mut f = decode_picture(d, &r, &i)?;
    if let Some(sar) = i.sar() {
        f.sar = sar;
    }
    Ok(f)
}

/// The aspect ratio of the pixels, when the file has one.
pub(crate) fn probe_sar(d: &[u8]) -> Option<Rational> {
    parse(d).ok()?.1.sar()
}

fn decode_picture(d: &[u8], r: &Reader<'_>, i: &Ifd) -> Result<VideoFrame> {
    let fmt = out_format(i)?;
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
    // YCbCr: a "row" is a row of blocks, each with its luma samples and then one Cb and Cr.
    let blocks = (i.photometric == 6).then(|| Blocks::of(fmt));
    let (w, h, rows_per_strip) = match &blocks {
        Some(b) => (b.across(w), b.down(h), i.rows_per_strip.div_ceil(b.high)),
        None => (w, h, i.rows_per_strip),
    };
    let row_bytes = blocks.as_ref().map_or((w * chans * bits).div_ceil(8), |b| w * b.bytes());
    let rps = rows_per_strip.min(h);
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
            if i.predictor == 2 && bits >= 8 && blocks.is_none() {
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
    if let Some(b) = blocks {
        let mut f = VideoFrame::new(fmt, i.width, i.height);
        for (y, row) in bufs.concat().chunks_exact(row_bytes).enumerate() {
            b.unpack(row, y, &mut f);
        }
        return Ok(f);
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

/// How YCbCr samples are stored: `wide` x `high` luma samples, then one Cb and one Cr.
struct Blocks {
    wide: usize,
    high: usize,
}

impl Blocks {
    fn of(f: PixelFormat) -> Blocks {
        let d = f.desc();
        Blocks { wide: 1 << d.log2_cw, high: 1 << d.log2_ch }
    }
    fn across(&self, width: usize) -> usize {
        width.div_ceil(self.wide)
    }
    fn down(&self, height: usize) -> usize {
        height.div_ceil(self.high)
    }
    fn bytes(&self) -> usize {
        self.wide * self.high + 2
    }

    /// Block row `row` of a picture; samples outside of it repeat its border.
    fn pack(&self, f: &VideoFrame, row: usize, out: &mut Vec<u8>) {
        let at = |p: usize, x: usize, y: usize| f.planes[p].data[y * f.planes[p].stride + x];
        for bx in 0..self.across(f.width) {
            for y in 0..self.high {
                let y = (row * self.high + y).min(f.height - 1);
                out.extend((0..self.wide).map(|x| at(0, (bx * self.wide + x).min(f.width - 1), y)));
            }
            out.extend([at(1, bx, row), at(2, bx, row)]);
        }
    }

    fn unpack(&self, src: &[u8], row: usize, f: &mut VideoFrame) {
        let (width, height) = (f.width, f.height);
        for (bx, block) in src.chunks_exact(self.bytes()).enumerate() {
            let (luma, chroma) = block.split_at(self.wide * self.high);
            for (k, &v) in luma.iter().enumerate() {
                let (x, y) = (bx * self.wide + k % self.wide, row * self.high + k / self.wide);
                if x < width && y < height {
                    let p = &mut f.planes[0];
                    p.data[y * p.stride + x] = v;
                }
            }
            for (p, &v) in f.planes[1..].iter_mut().zip(chroma) {
                p.data[row * p.stride + bx] = v;
            }
        }
    }
}

pub(crate) const ENC_FORMATS: &[PixelFormat] = &[
    PixelFormat::Rgb24,
    PixelFormat::Rgb48le,
    PixelFormat::Pal8,
    PixelFormat::Rgba,
    PixelFormat::Rgba64le,
    PixelFormat::Gray8,
    PixelFormat::Ya8,
    PixelFormat::Gray16le,
    PixelFormat::MonoBlack,
    PixelFormat::MonoWhite,
    PixelFormat::Yuv420p,
    PixelFormat::Yuv422p,
    PixelFormat::Yuv440p,
    PixelFormat::Yuv444p,
    PixelFormat::Yuv410p,
    PixelFormat::Yuv411p,
];

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Compression {
    Raw,
    PackBits,
    Lzw,
    Deflate,
}

/// LZW with the highest bit first; codes get longer one entry early, as TIFF wants it.
fn lzw(src: &[u8], out: &mut Vec<u8>) {
    const CLEAR: u32 = 256;
    const END: u32 = 257;
    let (mut acc, mut held) = (0u32, 0u32);
    let mut put = |code: u32, width: u32| {
        acc = acc << width | code;
        held += width;
        while held >= 8 {
            held -= 8;
            out.push((acc >> held) as u8);
        }
        acc &= (1 << held) - 1;
    };
    // (code of the string so far, next byte) to the code of both
    let mut table = std::collections::HashMap::<(u32, u8), u32>::new();
    let (mut next, mut width) = (258u32, 9u32);
    put(CLEAR, width);
    let mut last: Option<u32> = None;
    for &b in src {
        let Some(code) = last else {
            last = Some(b as u32);
            continue;
        };
        if let Some(&longer) = table.get(&(code, b)) {
            last = Some(longer);
            continue;
        }
        put(code, width);
        table.insert((code, b), next);
        next += 1;
        if next == 4095 {
            put(CLEAR, width);
            table.clear();
            (next, width) = (258, 9);
        } else if next == 1 << width {
            width += 1;
        }
        last = Some(b as u32);
    }
    if let Some(code) = last {
        put(code, width);
        // (the decoder makes an entry for this one, too)
        if next + 1 == 1 << width && width < 12 {
            width += 1;
        }
    }
    put(END, width);
    put(0, 7);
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

pub(crate) fn encode(f: &VideoFrame, comp: Compression, dpi: u32) -> Result<Vec<u8>> {
    use PixelFormat::*;
    let (w, h) = (f.width, f.height);
    check_dims(w, h)?;
    let (spp, bits, photometric, alpha): (usize, usize, u32, bool) = match f.format {
        Rgb24 => (3, 8, 2, false),
        Rgba => (4, 8, 2, true),
        Gray8 => (1, 8, 1, false),
        Gray16le => (1, 16, 1, false),
        Rgb48le => (3, 16, 2, false),
        Rgba64le => (4, 16, 2, true),
        Ya8 => (2, 8, 1, true),
        MonoBlack => (1, 1, 1, false),
        MonoWhite => (1, 1, 0, false),
        Pal8 => (1, 8, 3, false),
        Yuv420p | Yuv422p | Yuv440p | Yuv444p | Yuv410p | Yuv411p => (3, 8, 6, false),
        other => return Err(Error::unsupported(format!("tiff: cannot encode pixel format {other}"))),
    };
    let blocks = (photometric == 6).then(|| Blocks::of(f.format));
    let rb = blocks.as_ref().map_or((w * spp * bits).div_ceil(8), |b| b.across(w) * b.bytes());
    let fits = |p: usize, bytes: usize, rows: usize| {
        f.planes.get(p).is_some_and(|p| p.stride >= bytes && p.data.len() >= p.stride * (rows - 1) + bytes)
    };
    let complete = match &blocks {
        Some(b) => fits(0, w, h) && (1..3).all(|p| fits(p, b.across(w), b.down(h))),
        None => fits(0, rb, h) && (photometric != 3 || fits(1, 1024, 1)),
    };
    if !complete {
        return Err(Error::invalid("tiff: frame buffer too small"));
    }
    // Strips of about 8 KB, as ffmpeg makes them; all in one with a dictionary.
    let high = blocks.as_ref().map_or(1, |b| b.high);
    let rows = h.div_ceil(high);
    let per_strip = match comp {
        Compression::Raw | Compression::PackBits => (8192 / (rb / high + 1)).max(1).div_ceil(high),
        Compression::Lzw | Compression::Deflate => rows,
    };
    let mut out = Vec::with_capacity(rb * rows + 512);
    out.extend_from_slice(b"II*\0\0\0\0\0");
    let (mut starts, mut sizes) = (Vec::new(), Vec::new());
    let mut raw = Vec::with_capacity(rb * per_strip.min(rows));
    for first in (0..rows).step_by(per_strip) {
        raw.clear();
        for y in first..(first + per_strip).min(rows) {
            match &blocks {
                Some(b) => b.pack(f, y, &mut raw),
                None => raw.extend_from_slice(&f.planes[0].data[y * f.planes[0].stride..][..rb]),
            }
        }
        let start = out.len();
        match comp {
            Compression::Raw => out.extend_from_slice(&raw),
            Compression::PackBits => raw.chunks_exact(rb).for_each(|row| packbits_row(row, &mut out)),
            Compression::Lzw => lzw(&raw, &mut out),
            Compression::Deflate => out.extend_from_slice(&zlib_compress(&raw, 6)),
        }
        starts.push(start as u32);
        sizes.push((out.len() - start) as u32);
    }
    if out.len() > u32::MAX as usize - (1 << 20) {
        return Err(Error::invalid("tiff: picture too large"));
    }
    if out.len() % 2 == 1 {
        out.push(0);
    }
    const SHORT: u16 = 3;
    const LONG: u16 = 4;
    const RATIONAL: u16 = 5;
    let comp_tag = match comp {
        Compression::Raw => 1,
        Compression::Lzw => 5,
        Compression::PackBits => 32773,
        Compression::Deflate => 32946,
    };
    // pixels that are not square: another density down than across
    let sar = if f.sar.num > 0 && f.sar.den > 0 { f.sar } else { Rational::new(1, 1) };
    let down = Rational::new(sar.num * dpi as i64, sar.den).reduced();
    let down = if down.num.max(down.den) > u32::MAX as i64 { Rational::new(dpi as i64, 1) } else { down };
    // (an entry of the type RATIONAL lists numerators and denominators)
    let mut entries: Vec<(u16, u16, Vec<u32>)> = vec![
        (254, LONG, vec![0]),
        (256, LONG, vec![w as u32]),
        (257, LONG, vec![h as u32]),
        (258, SHORT, vec![bits as u32; spp]),
        (259, SHORT, vec![comp_tag]),
        (262, SHORT, vec![photometric]),
        (273, LONG, starts),
        (277, SHORT, vec![spp as u32]),
        (278, LONG, vec![(per_strip * high) as u32]),
        (279, LONG, sizes),
        (282, RATIONAL, vec![dpi, 1]),
        (283, RATIONAL, vec![down.num as u32, down.den as u32]),
        // (per inch)
        (296, SHORT, vec![2]),
    ];
    if photometric == 3 {
        let color = |c: usize| f.planes[1].data[..1024].iter().skip(c).step_by(4).map(|&v| v as u32 * 257);
        entries.push((320, SHORT, color(2).chain(color(1)).chain(color(0)).collect()));
    }
    if alpha {
        entries.push((338, SHORT, vec![2]));
    }
    if let Some(b) = &blocks {
        entries.push((530, SHORT, vec![b.wide as u32, b.high as u32]));
        // black and white of the three components
        entries.push((532, RATIONAL, [15, 235, 128, 240, 128, 240].iter().flat_map(|&v| [v, 1]).collect()));
    }
    // Values that do not fit into their entry come before the directory.
    let mut dir = (entries.len() as u16).to_le_bytes().to_vec();
    for (tag, ty, values) in entries {
        let bytes: Vec<u8> = match ty {
            SHORT => values.iter().flat_map(|&v| (v as u16).to_le_bytes()).collect(),
            _ => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        };
        let count = if ty == RATIONAL { values.len() / 2 } else { values.len() };
        dir.extend_from_slice(&tag.to_le_bytes());
        dir.extend_from_slice(&ty.to_le_bytes());
        dir.extend_from_slice(&(count as u32).to_le_bytes());
        if bytes.len() <= 4 {
            dir.extend((0..4).map(|i| bytes.get(i).copied().unwrap_or(0)));
        } else {
            dir.extend_from_slice(&(out.len() as u32).to_le_bytes());
            out.extend_from_slice(&bytes);
        }
    }
    dir.extend_from_slice(&[0; 4]);
    let at = (out.len() as u32).to_le_bytes();
    out[4..8].copy_from_slice(&at);
    out.extend_from_slice(&dir);
    Ok(out)
}

pub(crate) fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    let comp = match cfg.options.get("compression_algo").map(|s| s.trim()) {
        None | Some("packbits" | "32773") => Compression::PackBits,
        Some("raw" | "none" | "1") => Compression::Raw,
        Some("lzw" | "5") => Compression::Lzw,
        Some("deflate" | "zip" | "32946") => Compression::Deflate,
        Some(other) => {
            return Err(Error::arg(format!(
                "tiff: unsupported compression_algo '{other}' (raw, packbits, lzw, deflate)"
            )))
        }
    };
    let dpi = cfg.options.get_parsed::<u32>("dpi")?.unwrap_or(72);
    if !(1..=65536).contains(&dpi) {
        return Err(Error::arg("tiff: dpi must be 1 to 65536"));
    }
    ImageEncoder::boxed(CodecId::Tiff, cfg, ENC_FORMATS, Box::new(move |f| encode(f, comp, dpi)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    #[test]
    fn roundtrip() {
        for &fmt in ENC_FORMATS {
            for comp in [Compression::Raw, Compression::PackBits, Compression::Lzw, Compression::Deflate] {
                for (w, h) in [(1, 1), (11, 6), (130, 70)] {
                    let mut f = test_frame(fmt, w, h);
                    if fmt == PixelFormat::Pal8 {
                        // (the colours of a TIFF have no alpha)
                        f.planes[1].data.as_chunks_mut::<4>().0.iter_mut().for_each(|c| c[3] = 255);
                    }
                    let n = f.planes[0].data.len();
                    f.planes[0].data[n / 3..n / 2].fill(0);
                    let b = encode(&f, comp, 72).unwrap();
                    let d = decode(&b).unwrap();
                    assert_eq!(d.format, fmt);
                    assert_bytes!(d.to_packed_bytes(), f.to_packed_bytes(), "{fmt} {comp:?} {w}x{h}");
                    assert_eq!(probe_info(&b), Some((w, h, fmt)));
                }
            }
        }
    }

    #[test]
    fn aspect_ratio_in_the_density() {
        let mut f = test_frame(PixelFormat::Rgb24, 16, 8);
        for (sar, dpi, down) in [((3, 7), 300, (900, 7)), ((2, 1), 72, (144, 1)), ((1, 1), 72, (72, 1))] {
            f.sar = Rational::new(sar.0, sar.1);
            let b = encode(&f, Compression::PackBits, dpi).unwrap();
            let ifd = parse(&b).unwrap().1;
            assert_eq!(ifd.density, [Some(Rational::new(dpi as i64, 1)), Some(Rational::new(down.0, down.1))]);
            assert_eq!(decode(&b).unwrap().sar, f.sar);
        }
    }

    #[test]
    fn garbage_is_safe() {
        let b = encode(&test_frame(PixelFormat::Rgb24, 16, 8), Compression::PackBits, 72).unwrap();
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
    fn long_dictionaries_and_strips() {
        // more than 4096 entries, and runs that are longer than any
        for f in [test_frame(PixelFormat::Rgb24, 300, 200), VideoFrame::new(PixelFormat::Yuv420p, 1001, 501)] {
            let lzw = encode(&f, Compression::Lzw, 72).unwrap();
            assert_bytes!(decode(&lzw).unwrap().to_packed_bytes(), f.to_packed_bytes());
        }
        // strips as ffmpeg makes them: (format, width) to rows
        for (fmt, w, rows) in [
            (PixelFormat::Rgb24, 640, 4),
            (PixelFormat::Yuv420p, 640, 8),
            (PixelFormat::Yuv410p, 640, 12),
            (PixelFormat::Yuv420p, 5000, 2),
            (PixelFormat::Rgba64le, 640, 1),
            (PixelFormat::MonoBlack, 640, 101),
        ] {
            let b = encode(&VideoFrame::new(fmt, w, 360), Compression::Raw, 72).unwrap();
            let ifd = parse(&b).unwrap().1;
            assert_eq!((ifd.rows_per_strip, ifd.strip_offsets.len()), (rows, 360usize.div_ceil(rows)), "{fmt} {w}");
        }
    }

    #[test]
    fn interop() {
        let Some(dir) = TempDir::new("tiff") else { return };
        for &fmt in ENC_FORMATS {
            for comp in [Compression::Raw, Compression::PackBits, Compression::Lzw, Compression::Deflate] {
                // (what is beyond the width in the last byte of a bilevel row does not matter)
                let width = if fmt.desc().depth == 1 { 64 } else { 61 };
                // (nor does ffmpeg read YUV without compression when the last row of chroma stands for less than
                // the others, not even its own)
                let mut f = test_frame(fmt, width, 40);
                if fmt == PixelFormat::Pal8 {
                    f.planes[1].data.as_chunks_mut::<4>().0.iter_mut().for_each(|c| c[3] = 255);
                }
                let seen = if fmt == PixelFormat::Pal8 { PixelFormat::Bgra } else { fmt };
                let path = dir.file(&format!("o_{}_{comp:?}.tiff", fmt.name()));
                std::fs::write(&path, encode(&f, comp, 72).unwrap()).unwrap();
                let raw = ffmpeg_decode(&path, seen.name())
                    .unwrap_or_else(|| panic!("ffmpeg failed on our tiff {fmt} {comp:?}"));
                let want = fffmpeg_core::pixconv::convert(&f, seen).unwrap().to_packed_bytes();
                assert_bytes!(raw, want, "{fmt} {comp:?}");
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
            ("monow", PixelFormat::MonoWhite),
            ("yuv420p", PixelFormat::Yuv420p),
            ("yuv422p", PixelFormat::Yuv422p),
            ("yuv440p", PixelFormat::Yuv440p),
            ("yuv444p", PixelFormat::Yuv444p),
            ("yuv410p", PixelFormat::Yuv410p),
            ("yuv411p", PixelFormat::Yuv411p),
        ] {
            for comp in ["raw", "packbits", "lzw", "deflate"] {
                let path = dir.file(&format!("i_{ff}_{comp}.tiff"));
                let width = if fmt.desc().depth == 1 { 72 } else { 73 };
                assert!(ffmpeg_make(&["-pix_fmt", ff, "-compression_algo", comp], &path, width, 44), "{ff} {comp}");
                let d = decode(&std::fs::read(&path).unwrap()).unwrap_or_else(|e| panic!("{ff} {comp}: {e}"));
                let cmp = if fmt == PixelFormat::Pal8 { PixelFormat::Bgra } else { fmt };
                let got = fffmpeg_core::pixconv::convert(&d, cmp).unwrap().to_packed_bytes();
                assert_bytes!(got, ffmpeg_decode(&path, cmp.name()).unwrap(), "{ff} {comp}");
            }
        }
    }
}
