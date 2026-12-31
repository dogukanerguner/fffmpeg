//! PNG decoder / encoder (ISO/IEC 15948) and the APNG frame compositor.
use crate::deflate::literal_bits;
use crate::util::{check_dims, stamp, ImageDecoder, ImageEncoder};
use crate::zlib::{adler32, adler32_combine, crc32, crc32_update, inflate_band, inflate_zlib, zlib_header, Deflater};
use fffmpeg_core::pixconv;
use fffmpeg_core::{
    CodecId, CodecParameters, ColorInfo, Decoder, Encoder, EncoderConfig, Error, Frame, Options, Packet, PixelFormat,
    Rational, Result, VideoFrame,
};
use rayon::prelude::*;
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::VecDeque;

pub(crate) const SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];

/// Private ancillary chunk (unsafe-to-copy) written by our encoder ahead of the image
/// data: version byte `1` + rows per band (u32). It promises that
/// * `IDAT` number *i* holds exactly band *i* (the first after the 2 byte zlib header),
///   deflated without references to earlier bands and ending on a byte boundary,
///   and one final 4 byte `IDAT` holds the Adler-32;
/// * the first row of every band uses filter None or Sub.
/// Bands can therefore be inflated and unfiltered in parallel. Other decoders ignore
/// the chunk and see an ordinary PNG; ours falls back to the serial path whenever the
/// promise does not check out.
const BAND_CHUNK: &[u8; 4] = b"ffBD";

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Header {
    pub width: usize,
    pub height: usize,
    pub depth: u8,
    pub color: u8,
    pub interlace: bool,
}

impl Header {
    fn channels(&self) -> usize {
        match self.color {
            0 | 3 => 1,
            4 => 2,
            2 => 3,
            _ => 4,
        }
    }
    fn bits_per_pixel(&self) -> usize {
        self.channels() * self.depth as usize
    }
    fn row_bytes(&self, w: usize) -> usize {
        (w * self.bits_per_pixel() + 7) / 8
    }
    /// Filter unit in bytes.
    fn bpp(&self) -> usize {
        (self.bits_per_pixel() / 8).max(1)
    }
    pub(crate) fn parse(d: &[u8]) -> Result<Header> {
        if d.len() < 13 {
            return Err(Error::invalid("png: short IHDR"));
        }
        let h = Header {
            width: u32::from_be_bytes([d[0], d[1], d[2], d[3]]) as usize,
            height: u32::from_be_bytes([d[4], d[5], d[6], d[7]]) as usize,
            depth: d[8],
            color: d[9],
            interlace: d[12] == 1,
        };
        let ok = match h.color {
            0 => matches!(h.depth, 1 | 2 | 4 | 8 | 16),
            3 => matches!(h.depth, 1 | 2 | 4 | 8),
            2 | 4 | 6 => matches!(h.depth, 8 | 16),
            _ => false,
        };
        if !ok || d[10] != 0 || d[11] != 0 || d[12] > 1 {
            return Err(Error::invalid("png: unsupported IHDR parameters"));
        }
        check_dims(h.width, h.height)?;
        Ok(h)
    }
    /// The pixel format the decoder produces.
    pub(crate) fn pix_fmt(&self, has_trns: bool) -> PixelFormat {
        use PixelFormat::*;
        match (self.color, self.depth) {
            (0, 1) if !has_trns => MonoBlack,
            (0, 16) => {
                if has_trns {
                    Rgba64le
                } else {
                    Gray16le
                }
            }
            (0, _) => {
                if has_trns {
                    Ya8
                } else {
                    Gray8
                }
            }
            (2, 8) => {
                if has_trns {
                    Rgba
                } else {
                    Rgb24
                }
            }
            (2, _) => {
                if has_trns {
                    Rgba64le
                } else {
                    Rgb48le
                }
            }
            (3, _) => Pal8,
            (4, 8) => Ya8,
            (4, _) => Rgba64le,
            (_, 8) => Rgba,
            _ => Rgba64le,
        }
    }
}

/// APNG frame control chunk.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Fctl {
    pub width: usize,
    pub height: usize,
    pub x: usize,
    pub y: usize,
    pub delay_num: u16,
    pub delay_den: u16,
    pub dispose: u8,
    pub blend: u8,
}

impl Fctl {
    pub(crate) fn parse(d: &[u8]) -> Option<Fctl> {
        if d.len() < 26 {
            return None;
        }
        let u = |o: usize| u32::from_be_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]]) as usize;
        Some(Fctl {
            width: u(4),
            height: u(8),
            x: u(12),
            y: u(16),
            delay_num: u16::from_be_bytes([d[20], d[21]]),
            delay_den: u16::from_be_bytes([d[22], d[23]]),
            dispose: d[24],
            blend: d[25],
        })
    }
}

pub(crate) struct Parsed<'a> {
    pub hdr: Header,
    pub plte: &'a [u8],
    pub trns: Option<&'a [u8]>,
    pub idat: Vec<&'a [u8]>,
    pub sar: Rational,
    marks: Marks,
    pub fctl: Option<Fctl>,
    /// An `acTL` chunk was seen before the image data.
    pub animated: bool,
    /// FFFmpeg band layout (`ffBD` chunk): rows per independently coded band.
    pub band_rows: Option<usize>,
}

/// What the chunks of a file say about its colour.
#[derive(Default)]
struct Marks {
    cicp: Option<(u8, u8)>,
    srgb: bool,
    primaries: Option<u8>,
    transfer: Option<u8>,
}

/// The chromaticities (`cHRM`: white, red, green, blue, in 1/100000) of the colour primaries that
/// have a code in ISO/IEC 23091-2.
const CHROMATICITIES: [(u8, [u32; 8]); 11] = [
    (1, [31270, 32900, 64000, 33000, 30000, 60000, 15000, 6000]),
    (4, [31000, 31600, 67000, 33000, 21000, 71000, 14000, 8000]),
    (5, [31270, 32900, 64000, 33000, 29000, 60000, 15000, 6000]),
    (6, [31270, 32900, 63000, 34000, 31000, 59500, 15500, 7000]),
    (7, [31270, 32900, 63000, 34000, 31000, 59500, 15500, 7000]),
    (8, [31000, 31600, 68100, 31900, 24300, 69200, 14500, 4900]),
    (9, [31270, 32900, 70800, 29200, 17000, 79700, 13100, 4600]),
    (10, [33333, 33333, 73500, 26500, 27400, 71800, 16700, 900]),
    (11, [31400, 35100, 68000, 32000, 26500, 69000, 15000, 6000]),
    (12, [31270, 32900, 68000, 32000, 26500, 69000, 15000, 6000]),
    (22, [31270, 32900, 63000, 34000, 29500, 60500, 15500, 7700]),
];

/// The exponent (`gAMA`, in 1/100000) that ffmpeg writes for a transfer characteristic.
fn gamma_of(transfer: u8) -> Option<u32> {
    match transfer {
        1 | 4 | 6 | 7 | 12..=15 => Some(45455),
        5 => Some(35714),
        8 => Some(100_000),
        17 => Some(38462),
        _ => None,
    }
}

fn numbers(body: &[u8]) -> impl Iterator<Item = u32> + '_ {
    body.as_chunks::<4>().0.iter().map(|b| u32::from_be_bytes(*b))
}

/// The primaries nearest to a `cHRM` chunk, if they are as good as equal.
fn primaries_of(body: &[u8]) -> Option<u8> {
    let far = |known: &[u32; 8]| known.iter().zip(numbers(body)).map(|(a, b)| a.abs_diff(b) as u64).sum::<u64>();
    CHROMATICITIES.iter().find(|(_, known)| body.len() == 32 && far(known) < 100).map(|c| c.0)
}

fn transfer_of(body: &[u8]) -> Option<u8> {
    let g = numbers(body).next()?;
    [4, 5, 8, 17].into_iter().find(|t| gamma_of(*t).is_some_and(|k| k.abs_diff(g) < 100))
}

impl Marks {
    /// Primaries and transfer: of `cICP`, else of `sRGB`, else of `cHRM` and `gAMA`.
    fn color(&self) -> ColorInfo {
        let known = |c: u8| if c == 0 { 2 } else { c };
        let (primaries, transfer) = match (self.cicp, self.srgb) {
            (Some((p, t)), _) => (known(p), known(t)),
            (None, true) => (1, 13),
            (None, false) => (self.primaries.unwrap_or(2), self.transfer.unwrap_or(2)),
        };
        ColorInfo { primaries, transfer, ..ColorInfo::UNSPECIFIED }
    }
}

/// The chunks that tell the colour of a picture, those of ffmpeg.
fn put_color(out: &mut Vec<u8>, c: &ColorInfo) {
    if (c.primaries, c.transfer) == (1, 13) {
        put_chunk(out, b"sRGB", &[1]);
    } else if !matches!(c.transfer, 0 | 2) {
        put_chunk(out, b"cICP", &[c.primaries, c.transfer, 0, 1]);
    }
    if let Some((_, xy)) = CHROMATICITIES.iter().find(|(p, _)| *p == c.primaries) {
        put_chunk(out, b"cHRM", &xy.map(u32::to_be_bytes).concat());
    }
    if let Some(g) = gamma_of(c.transfer) {
        put_chunk(out, b"gAMA", &g.to_be_bytes());
    }
}

/// Walk the chunk list. With `header_only` parsing stops at the first `IDAT`.
pub(crate) fn parse(data: &[u8], header_only: bool) -> Result<Parsed<'_>> {
    if data.len() < 8 || data[..8] != SIG {
        return Err(Error::invalid("png: bad signature"));
    }
    let mut pos = 8;
    let mut hdr: Option<Header> = None;
    let mut out = Parsed {
        hdr: Header::default(),
        plte: &[],
        trns: None,
        idat: Vec::new(),
        sar: Rational::new(1, 1),
        marks: Marks::default(),
        fctl: None,
        animated: false,
        band_rows: None,
    };
    while pos + 8 <= data.len() {
        let len = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        let ty = [data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]];
        if &ty == b"IDAT" && header_only {
            break;
        }
        let body_start = pos + 8;
        let Some(body_end) = body_start.checked_add(len).filter(|&e| e.checked_add(4).is_some_and(|x| x <= data.len()))
        else {
            // Truncated file: keep what is left of the image data.
            if &ty == b"IDAT" && hdr.is_some() && body_start < data.len() {
                out.idat.push(&data[body_start..]);
            }
            break;
        };
        let body = &data[body_start..body_end];
        let stored = u32::from_be_bytes([data[body_end], data[body_end + 1], data[body_end + 2], data[body_end + 3]]);
        let crc_ok = crc32_update(crc32(&ty), body) == stored;
        pos = body_end + 4;
        let critical = ty[0] & 0x20 == 0;
        if !crc_ok {
            if critical {
                return Err(Error::invalid(format!("png: CRC mismatch in {} chunk", String::from_utf8_lossy(&ty))));
            }
            continue;
        }
        match &ty {
            b"IHDR" => {
                if hdr.is_some() {
                    return Err(Error::invalid("png: duplicate IHDR"));
                }
                hdr = Some(Header::parse(body)?);
            }
            _ if hdr.is_none() => return Err(Error::invalid("png: IHDR is not the first chunk")),
            b"PLTE" => out.plte = &body[..body.len() - body.len() % 3],
            b"tRNS" => out.trns = Some(body),
            b"IDAT" => out.idat.push(body),
            b"acTL" => {
                if out.idat.is_empty() {
                    out.animated = true;
                }
            }
            b"fcTL" => {
                if out.idat.is_empty() {
                    out.fctl = Fctl::parse(body);
                }
            }
            b"pHYs" => {
                if body.len() >= 9 {
                    let x = u32::from_be_bytes([body[0], body[1], body[2], body[3]]) as i64;
                    let y = u32::from_be_bytes([body[4], body[5], body[6], body[7]]) as i64;
                    if x > 0 && y > 0 {
                        out.sar = Rational::new(x, y).reduced();
                    }
                }
            }
            b"cICP" if body.len() >= 2 => out.marks.cicp = Some((body[0], body[1])),
            b"sRGB" => out.marks.srgb = true,
            b"cHRM" => out.marks.primaries = primaries_of(body),
            b"gAMA" => out.marks.transfer = transfer_of(body),
            BAND_CHUNK => {
                if body.len() == 5 && body[0] == 1 && out.idat.is_empty() {
                    out.band_rows = Some(u32::from_be_bytes([body[1], body[2], body[3], body[4]]) as usize);
                }
            }
            b"IEND" => break,
            _ => {}
        }
    }
    out.hdr = hdr.ok_or_else(|| Error::invalid("png: missing IHDR"))?;
    if out.hdr.color == 3 && out.plte.is_empty() && !header_only {
        return Err(Error::invalid("png: palette image without PLTE"));
    }
    // tRNS is only meaningful for gray / rgb / palette images.
    if matches!(out.hdr.color, 4 | 6) {
        out.trns = None;
    }
    if let Some(t) = out.trns {
        let need = match out.hdr.color {
            0 => 2,
            2 => 6,
            _ => 0,
        };
        if t.len() < need {
            out.trns = None;
        }
    }
    Ok(out)
}

/// Colour primaries and transfer that the first bytes of a file tell.
pub(crate) fn probe_color(data: &[u8]) -> ColorInfo {
    parse(data, true).map_or(ColorInfo::UNSPECIFIED, |p| p.marks.color())
}

/// Dimensions and decoded pixel format from the first bytes of a file.
pub(crate) fn probe_info(data: &[u8]) -> Option<(usize, usize, PixelFormat)> {
    let p = parse(data, true).ok()?;
    Some((p.hdr.width, p.hdr.height, p.hdr.pix_fmt(p.trns.is_some())))
}

// ---------------------------------------------------------------------------------
// Unfiltering
// ---------------------------------------------------------------------------------

#[inline(always)]
fn paeth(a: u8, b: u8, c: u8) -> u8 {
    let (ia, ib, ic) = (a as i16, b as i16, c as i16);
    let pa = (ib - ic).abs();
    let pb = (ia - ic).abs();
    let pc = (ia + ib - 2 * ic).abs();
    if pa <= pb && pa <= pc {
        a
    } else if pb <= pc {
        b
    } else {
        c
    }
}

fn unsub<const B: usize>(cur: &mut [u8]) {
    let mut a = [0u8; B];
    for x in cur.chunks_exact_mut(B) {
        for i in 0..B {
            let v = x[i].wrapping_add(a[i]);
            x[i] = v;
            a[i] = v;
        }
    }
}

fn unavg<const B: usize>(cur: &mut [u8], prev: &[u8]) {
    let mut a = [0u8; B];
    for (x, p) in cur.chunks_exact_mut(B).zip(prev.chunks_exact(B)) {
        for i in 0..B {
            let v = x[i].wrapping_add(((a[i] as u16 + p[i] as u16) >> 1) as u8);
            x[i] = v;
            a[i] = v;
        }
    }
}

fn unpaeth<const B: usize>(cur: &mut [u8], prev: &[u8]) {
    let mut a = [0u8; B];
    let mut c = [0u8; B];
    for (x, p) in cur.chunks_exact_mut(B).zip(prev.chunks_exact(B)) {
        for i in 0..B {
            let v = x[i].wrapping_add(paeth(a[i], p[i], c[i]));
            x[i] = v;
            a[i] = v;
            c[i] = p[i];
        }
    }
}

macro_rules! by_bpp {
    ($bpp:expr, $f:ident ( $($arg:expr),* )) => {
        match $bpp {
            1 => $f::<1>($($arg),*),
            2 => $f::<2>($($arg),*),
            3 => $f::<3>($($arg),*),
            4 => $f::<4>($($arg),*),
            6 => $f::<6>($($arg),*),
            _ => $f::<8>($($arg),*),
        }
    };
}

/// Reverse one row's filter. `prev` is the reconstructed previous row (zeros for the first).
fn unfilter_row(ft: u8, bpp: usize, cur: &mut [u8], prev: &[u8]) -> Result<()> {
    match ft {
        0 => {}
        1 => by_bpp!(bpp, unsub(cur)),
        2 => {
            for (x, p) in cur.iter_mut().zip(prev) {
                *x = x.wrapping_add(*p);
            }
        }
        3 => by_bpp!(bpp, unavg(cur, prev)),
        4 => by_bpp!(bpp, unpaeth(cur, prev)),
        _ => return Err(Error::invalid("png: invalid filter type")),
    }
    Ok(())
}

/// Unfilter `rows` rows of `rb + 1` bytes stored back to back in `buf`.
fn unfilter(buf: &mut [u8], rb: usize, rows: usize, bpp: usize) -> Result<()> {
    let stride = rb + 1;
    let zero = vec![0u8; rb];
    for y in 0..rows {
        let (before, rest) = buf.split_at_mut(y * stride);
        let ft = rest[0];
        let cur = &mut rest[1..stride];
        let prev: &[u8] = if y == 0 { &zero } else { &before[(y - 1) * stride + 1..] };
        unfilter_row(ft, bpp, cur, &prev[..rb])?;
    }
    Ok(())
}

/// Unfilter `rows` rows of `rb + 1` bytes stored back to back in `buf` straight into a
/// picture plane whose rows are `dstride` bytes apart (the filtered data is left alone).
/// Runs of Paeth rows - what most encoders emit for true colour pictures - go through
/// the multi-row kernel.
fn unfilter_into(buf: &[u8], rb: usize, rows: usize, bpp: usize, dst: &mut [u8], dstride: usize) -> Result<()> {
    use crate::simd::{unpaeth_rows, PAETH_ROWS};
    let stride = rb + 1;
    let zero = vec![0u8; rb];
    let src_row = |y: usize| &buf[y * stride + 1..(y + 1) * stride];
    let mut y = 0;
    while y < rows {
        let (before, rest) = dst.split_at_mut(y * dstride);
        let prev: &[u8] = if y == 0 { &zero } else { &before[(y - 1) * dstride..][..rb] };
        if y + PAETH_ROWS <= rows && (0..PAETH_ROWS).all(|k| buf[(y + k) * stride] == 4) {
            let mut it = rest.chunks_mut(dstride).map(|r| r.get_mut(..rb));
            if let (Some(Some(d0)), Some(Some(d1)), Some(Some(d2)), Some(Some(d3))) =
                (it.next(), it.next(), it.next(), it.next())
            {
                let src = [src_row(y), src_row(y + 1), src_row(y + 2), src_row(y + 3)];
                if unpaeth_rows(src, prev, [d0, d1, d2, d3], bpp) {
                    y += PAETH_ROWS;
                    continue;
                }
            }
        }
        let cur = &mut rest[..rb];
        cur.copy_from_slice(src_row(y));
        unfilter_row(buf[y * stride], bpp, cur, prev)?;
        y += 1;
    }
    Ok(())
}

const ADAM7: [(usize, usize, usize, usize); 7] =
    [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)];

fn pass_size(w: usize, h: usize, pass: usize) -> (usize, usize) {
    let (xs, ys, dx, dy) = ADAM7[pass];
    let pw = if w > xs { (w - xs + dx - 1) / dx } else { 0 };
    let ph = if h > ys { (h - ys + dy - 1) / dy } else { 0 };
    (pw, ph)
}

/// Total size of the inflated image data.
fn inflated_size(h: &Header) -> usize {
    if !h.interlace {
        return (h.row_bytes(h.width) + 1) * h.height;
    }
    (0..7)
        .map(|p| {
            let (pw, ph) = pass_size(h.width, h.height, p);
            if pw == 0 || ph == 0 {
                0
            } else {
                (h.row_bytes(pw) + 1) * ph
            }
        })
        .sum()
}

/// Unfilter and de-interlace into a contiguous `row_bytes * height` buffer.
fn deinterlace(h: &Header, buf: &mut [u8], valid: usize) -> Result<Vec<u8>> {
    let rb = h.row_bytes(h.width);
    let mut full = vec![0u8; rb * h.height];
    let bits = h.bits_per_pixel();
    let bpp = h.bpp();
    let mut off = 0;
    for pass in 0..7 {
        let (pw, ph) = pass_size(h.width, h.height, pass);
        if pw == 0 || ph == 0 {
            continue;
        }
        let prb = h.row_bytes(pw);
        let size = (prb + 1) * ph;
        let avail_rows = (valid.saturating_sub(off) / (prb + 1)).min(ph);
        let pbuf = &mut buf[off..off + size];
        unfilter(pbuf, prb, avail_rows, bpp)?;
        let (xs, ys, dx, dy) = ADAM7[pass];
        for py in 0..avail_rows {
            let src = &pbuf[py * (prb + 1) + 1..][..prb];
            let dst = &mut full[(ys + py * dy) * rb..][..rb];
            if bits >= 8 {
                let n = bits / 8;
                for (px, s) in src.chunks_exact(n).enumerate() {
                    let o = (xs + px * dx) * n;
                    dst[o..o + n].copy_from_slice(s);
                }
            } else {
                let mask = ((1u16 << bits) - 1) as u8;
                for px in 0..pw {
                    let sbit = px * bits;
                    let v = (src[sbit >> 3] >> (8 - bits - (sbit & 7))) & mask;
                    let dbit = (xs + px * dx) * bits;
                    dst[dbit >> 3] |= v << (8 - bits - (dbit & 7));
                }
            }
        }
        off += size;
    }
    Ok(full)
}

/// Expand packed 1/2/4-bit samples to one byte each (unscaled).
fn unpack_bits(src: &[u8], depth: u8, out: &mut [u8]) {
    match depth {
        8 => out.copy_from_slice(&src[..out.len()]),
        4 => {
            for (o, s) in out.chunks_mut(2).zip(src) {
                o[0] = s >> 4;
                if o.len() > 1 {
                    o[1] = s & 15;
                }
            }
        }
        2 => {
            for (o, s) in out.chunks_mut(4).zip(src) {
                for (i, v) in o.iter_mut().enumerate() {
                    *v = (s >> (6 - 2 * i)) & 3;
                }
            }
        }
        _ => {
            for (o, s) in out.chunks_mut(8).zip(src) {
                for (i, v) in o.iter_mut().enumerate() {
                    *v = (s >> (7 - i)) & 1;
                }
            }
        }
    }
}

pub(crate) fn decode(data: &[u8]) -> Result<VideoFrame> {
    let p = parse(data, false)?;
    decode_parsed(&p)
}

/// Parallel path for files carrying our band layout chunk: inflate + unfilter every
/// band on its own thread. `None` means "not applicable / did not check out".
fn decode_bands(p: &Parsed, total: usize) -> Option<Vec<u8>> {
    let h = &p.hdr;
    let rows_per_band = p.band_rows?;
    if h.interlace || rows_per_band == 0 {
        return None;
    }
    let nbands = (h.height + rows_per_band - 1) / rows_per_band;
    if nbands < 2 || p.idat.len() != nbands + 1 || p.idat[nbands].len() != 4 || p.idat[0].len() < 2 {
        return None;
    }
    let stride = h.row_bytes(h.width) + 1;
    let bpp = h.bpp();
    let mut buf = vec![0u8; total];
    let ok = buf
        .par_chunks_mut(rows_per_band * stride)
        .zip(p.idat[..nbands].par_iter())
        .enumerate()
        .map(|(b, (dst, src))| {
            let src = if b == 0 { &src[2..] } else { &src[..] };
            let last = b + 1 == nbands;
            // The first row must not look at the previous band.
            inflate_band(src, last, dst) && dst[0] <= 1 && unfilter(dst, stride - 1, dst.len() / stride, bpp).is_ok()
        })
        .reduce(|| true, |a, b| a && b);
    ok.then_some(buf)
}

pub(crate) fn decode_parsed(p: &Parsed) -> Result<VideoFrame> {
    let h = &p.hdr;
    if p.idat.is_empty() {
        return Err(Error::invalid("png: no image data"));
    }
    let total = inflated_size(h);
    let rb = h.row_bytes(h.width);
    let (mut buf, valid, unfiltered) = match decode_bands(p, total) {
        Some(buf) => (buf, total, true),
        None => {
            let z: Cow<[u8]> = if p.idat.len() == 1 { Cow::Borrowed(p.idat[0]) } else { Cow::Owned(p.idat.concat()) };
            let (buf, valid) = inflate_zlib(&z, total);
            (buf, valid, false)
        }
    };
    // half a picture is an error, as it is in ffmpeg (exit status 69)
    if valid < total {
        return Err(Error::invalid("png: corrupt or missing image data"));
    }
    let fmt = h.pix_fmt(p.trns.is_some());
    // 8 bit gray / gray+alpha / RGB / RGBA rows are stored exactly as the picture plane
    // wants them: reconstruct them in place there.
    if !h.interlace && !unfiltered && h.depth == 8 && h.color != 3 && p.trns.is_none() {
        let mut frame = VideoFrame::new(fmt, h.width, h.height);
        frame.sar = p.sar;
        frame.color = p.marks.color();
        let plane = &mut frame.planes[0];
        if plane.stride >= rb && plane.data.len() >= plane.stride * (h.height - 1) + rb {
            let rows = (valid / (rb + 1)).min(h.height);
            unfilter_into(&buf, rb, rows, h.bpp(), &mut plane.data, plane.stride)?;
            return Ok(frame);
        }
    }
    // Normalise to rows `stride` apart, pixels starting `off` bytes into each row.
    let (raw, stride, off) = if h.interlace {
        (deinterlace(h, &mut buf, valid)?, rb, 0)
    } else {
        if !unfiltered {
            let rows = (valid / (rb + 1)).min(h.height);
            unfilter(&mut buf, rb, rows, h.bpp())?;
        }
        (buf, rb + 1, 1)
    };
    let mut frame = VideoFrame::new(fmt, h.width, h.height);
    frame.sar = p.sar;
    frame.color = p.marks.color();
    let w = h.width;
    let dstride = frame.planes[0].stride;
    let src_rows = raw.chunks_exact(stride).map(|r| &r[off..off + rb]);
    let dst_rows = frame.planes[0].data.chunks_exact_mut(dstride);
    let trns = p.trns.unwrap_or(&[]);
    match (h.color, h.depth) {
        // ---- gray ----
        (0, 16) if p.trns.is_none() => {
            for (d, s) in dst_rows.zip(src_rows) {
                for (o, i) in d.chunks_exact_mut(2).zip(s.chunks_exact(2)) {
                    o[0] = i[1];
                    o[1] = i[0];
                }
            }
        }
        (0, 16) => {
            let key = [trns[0], trns[1]];
            for (d, s) in dst_rows.zip(src_rows) {
                for (o, i) in d.chunks_exact_mut(8).zip(s.chunks_exact(2)) {
                    let a = if i == key { 0 } else { 0xff };
                    o.copy_from_slice(&[i[1], i[0], i[1], i[0], i[1], i[0], a, a]);
                }
            }
        }
        (0, 8) if p.trns.is_none() => {
            for (d, s) in dst_rows.zip(src_rows) {
                d[..w].copy_from_slice(s);
            }
        }
        (0, 1) if p.trns.is_none() => {
            // Padding bits are passed through untouched (as ffmpeg does).
            for (d, s) in dst_rows.zip(src_rows) {
                d[..rb].copy_from_slice(s);
            }
        }
        (0, depth) => {
            let scale = match depth {
                1 => 255,
                2 => 85,
                4 => 17,
                _ => 1,
            };
            let key = trns.get(1).copied();
            let mut tmp = vec![0u8; w];
            for (d, s) in dst_rows.zip(src_rows) {
                unpack_bits(s, depth, &mut tmp);
                if p.trns.is_some() {
                    for (o, &v) in d.chunks_exact_mut(2).zip(&tmp) {
                        o[0] = v * scale;
                        o[1] = if Some(v) == key { 0 } else { 255 };
                    }
                } else {
                    for (o, &v) in d.iter_mut().zip(&tmp) {
                        *o = v * scale;
                    }
                }
            }
        }
        // ---- truecolour ----
        (2, 8) if p.trns.is_none() => {
            for (d, s) in dst_rows.zip(src_rows) {
                d[..rb].copy_from_slice(s);
            }
        }
        (2, 8) => {
            let key = [trns[1], trns[3], trns[5]];
            for (d, s) in dst_rows.zip(src_rows) {
                for (o, i) in d.chunks_exact_mut(4).zip(s.chunks_exact(3)) {
                    o[..3].copy_from_slice(i);
                    o[3] = if i == key { 0 } else { 255 };
                }
            }
        }
        (2, _) if p.trns.is_none() => {
            for (d, s) in dst_rows.zip(src_rows) {
                for (o, i) in d.chunks_exact_mut(2).zip(s.chunks_exact(2)) {
                    o[0] = i[1];
                    o[1] = i[0];
                }
            }
        }
        (2, _) => {
            let key = &trns[..6];
            for (d, s) in dst_rows.zip(src_rows) {
                for (o, i) in d.chunks_exact_mut(8).zip(s.chunks_exact(6)) {
                    let a = if i == key { 0 } else { 0xff };
                    o.copy_from_slice(&[i[1], i[0], i[3], i[2], i[5], i[4], a, a]);
                }
            }
        }
        // ---- palette ----
        (3, depth) => {
            for (d, s) in dst_rows.zip(src_rows) {
                unpack_bits(s, depth, &mut d[..w]);
            }
            let pal = &mut frame.planes[1].data;
            for (i, e) in pal.chunks_exact_mut(4).enumerate() {
                match p.plte.get(i * 3..i * 3 + 3) {
                    Some(c) => e.copy_from_slice(&[c[2], c[1], c[0], trns.get(i).copied().unwrap_or(255)]),
                    None => e.copy_from_slice(&[0, 0, 0, 255]),
                }
            }
        }
        // ---- gray + alpha ----
        (4, 8) => {
            for (d, s) in dst_rows.zip(src_rows) {
                d[..rb].copy_from_slice(s);
            }
        }
        (4, _) => {
            for (d, s) in dst_rows.zip(src_rows) {
                for (o, i) in d.chunks_exact_mut(8).zip(s.chunks_exact(4)) {
                    o.copy_from_slice(&[i[1], i[0], i[1], i[0], i[1], i[0], i[3], i[2]]);
                }
            }
        }
        // ---- rgba ----
        (_, 8) => {
            for (d, s) in dst_rows.zip(src_rows) {
                d[..rb].copy_from_slice(s);
            }
        }
        _ => {
            for (d, s) in dst_rows.zip(src_rows) {
                for (o, i) in d.chunks_exact_mut(2).zip(s.chunks_exact(2)) {
                    o[0] = i[1];
                    o[1] = i[0];
                }
            }
        }
    }
    Ok(frame)
}

pub(crate) fn make_decoder(_p: &CodecParameters, _o: &Options) -> Result<Box<dyn Decoder>> {
    ImageDecoder::boxed(decode)
}

// ---------------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------------

pub(crate) const ENC_FORMATS: &[PixelFormat] = &[
    PixelFormat::Rgb24,
    PixelFormat::Rgba,
    PixelFormat::Gray8,
    PixelFormat::Gray16le,
    PixelFormat::Ya8,
    PixelFormat::Rgb48le,
    PixelFormat::Rgba64le,
    PixelFormat::Pal8,
    PixelFormat::MonoBlack,
];

/// Row filter selection (`-pred`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Pred {
    None,
    Sub,
    Up,
    Avg,
    Paeth,
    /// Per-row minimum sum of absolute differences.
    Mixed,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct EncOptions {
    pub level: u8,
    pub pred: Option<Pred>,
    /// 0 = auto, 1 = single threaded.
    pub threads: usize,
}

/// Default deflate effort for the string-matching path. Together with the adaptive
/// Huffman-only path this gives files no larger than ffmpeg's default output at a
/// fraction of the time.
pub(crate) const DEFAULT_LEVEL: u8 = 4;

impl Default for EncOptions {
    fn default() -> Self {
        EncOptions { level: DEFAULT_LEVEL, pred: None, threads: 0 }
    }
}

impl EncOptions {
    pub(crate) fn from_config(cfg: &EncoderConfig) -> Result<EncOptions> {
        let mut o = EncOptions { threads: cfg.threads, ..Default::default() };
        if let Some(l) = cfg.options.get_parsed::<i32>("compression_level")? {
            if !(-1..=9).contains(&l) {
                return Err(Error::arg("png: compression_level must be 0..9"));
            }
            if l >= 0 {
                o.level = l as u8;
            }
        }
        if let Some(p) = cfg.options.get("pred") {
            o.pred = Some(match p.trim() {
                "none" | "0" => Pred::None,
                "sub" | "1" => Pred::Sub,
                "up" | "2" => Pred::Up,
                "avg" | "3" => Pred::Avg,
                "paeth" | "4" => Pred::Paeth,
                "mixed" | "5" => Pred::Mixed,
                other => return Err(Error::arg(format!("png: unknown prediction method '{other}'"))),
            });
        }
        Ok(o)
    }
}

pub(crate) fn put_chunk(out: &mut Vec<u8>, ty: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(ty);
    out.extend_from_slice(data);
    out.extend_from_slice(&crc32_update(crc32(ty), data).to_be_bytes());
}

#[inline(always)]
fn cost(row: &[u8]) -> u32 {
    row.iter().map(|&v| (v as i8).unsigned_abs() as u32).sum()
}

#[inline(always)]
fn f_sub(cur: &[u8], bpp: usize, out: &mut [u8]) {
    out[..bpp].copy_from_slice(&cur[..bpp]);
    for ((o, &c), &a) in out[bpp..].iter_mut().zip(&cur[bpp..]).zip(cur) {
        *o = c.wrapping_sub(a);
    }
}

#[inline(always)]
fn f_up(cur: &[u8], prev: &[u8], out: &mut [u8]) {
    for ((o, &c), &b) in out.iter_mut().zip(cur).zip(prev) {
        *o = c.wrapping_sub(b);
    }
}

#[inline(always)]
fn f_avg(cur: &[u8], prev: &[u8], bpp: usize, out: &mut [u8]) {
    for i in 0..bpp {
        out[i] = cur[i].wrapping_sub(prev[i] >> 1);
    }
    for (((o, &c), &b), &a) in out[bpp..].iter_mut().zip(&cur[bpp..]).zip(&prev[bpp..]).zip(cur) {
        *o = c.wrapping_sub(((a as u16 + b as u16) >> 1) as u8);
    }
}

#[inline(always)]
fn f_paeth(cur: &[u8], prev: &[u8], bpp: usize, out: &mut [u8]) {
    for i in 0..bpp {
        out[i] = cur[i].wrapping_sub(prev[i]);
    }
    for ((((o, &x), &b), &a), &c) in out[bpp..].iter_mut().zip(&cur[bpp..]).zip(&prev[bpp..]).zip(cur).zip(prev) {
        *o = x.wrapping_sub(paeth(a, b, c));
    }
}

/// Filter one row into `out` (`out[0]` is the filter type byte).
fn filter_row(pred: Pred, cur: &[u8], prev: &[u8], bpp: usize, out: &mut [u8], scratch: &mut [Vec<u8>; 3]) {
    crate::simd::png_filter_row(fffmpeg_core::cpu::tier(), pred, cur, prev, bpp, out, scratch)
}

/// The portable row filter; [`filter_row`] runs it compiled for the tier of the CPU.
#[inline(always)]
pub(crate) fn filter_row_portable(
    pred: Pred,
    cur: &[u8],
    prev: &[u8],
    bpp: usize,
    out: &mut [u8],
    scratch: &mut [Vec<u8>; 3],
) {
    let n = cur.len();
    let (ft, body) = out.split_at_mut(1);
    match pred {
        Pred::None => {
            ft[0] = 0;
            body.copy_from_slice(cur);
        }
        Pred::Sub => {
            ft[0] = 1;
            f_sub(cur, bpp, body);
        }
        Pred::Up => {
            ft[0] = 2;
            f_up(cur, prev, body);
        }
        Pred::Avg => {
            ft[0] = 3;
            f_avg(cur, prev, bpp, body);
        }
        Pred::Paeth => {
            ft[0] = 4;
            f_paeth(cur, prev, bpp, body);
        }
        Pred::Mixed => {
            for s in scratch.iter_mut() {
                s.resize(n, 0);
            }
            // The best candidate so far lives in `body`; the others are tried in scratch.
            let mut best = cost(cur);
            let mut best_ft = 0u8;
            f_sub(cur, bpp, body);
            let c = cost(body);
            if c < best {
                best = c;
                best_ft = 1;
            }
            let [s_up, s_avg, s_paeth] = scratch;
            f_up(cur, prev, s_up);
            let c_up = cost(s_up);
            f_avg(cur, prev, bpp, s_avg);
            let c_avg = cost(s_avg);
            f_paeth(cur, prev, bpp, s_paeth);
            let c_paeth = cost(s_paeth);
            let mut pick: Option<&[u8]> = None;
            if c_up < best {
                best = c_up;
                best_ft = 2;
                pick = Some(s_up);
            }
            if c_avg < best {
                best = c_avg;
                best_ft = 3;
                pick = Some(s_avg);
            }
            if c_paeth < best {
                best_ft = 4;
                pick = Some(s_paeth);
            }
            ft[0] = best_ft;
            match pick {
                Some(p) => body.copy_from_slice(p),
                None if best_ft == 0 => body.copy_from_slice(cur),
                None => {}
            }
        }
    }
}

thread_local! {
    /// Kept from picture to picture: one per worker, however many bands there are.
    static BAND_STATE: RefCell<Option<BandState>> = const { RefCell::new(None) };
}

/// Per-thread working state of the band compressor.
struct BandState {
    level: u8,
    /// LZ77 + Huffman (zlib "default" strategy).
    lz: Deflater,
    /// Huffman only: best for noisy (photographic) residuals, and very fast.
    huff: Deflater,
    filt: Vec<u8>,
    sample: Vec<u8>,
    scratch: [Vec<u8>; 3],
}

enum Strategy {
    Lz,
    Huffman,
    Both,
}

/// Decide how to deflate the filtered band in `state.filt`.
///
/// Photographic residuals compress *better* without string matching (the matches a
/// fast parser finds cost more than the literals they replace), while flat or
/// repetitive content needs it badly. Three small probes of the band are compressed
/// both ways; string matching is kept unless every probe says it does not pay.
fn choose_strategy(state: &mut BandState, level: u8) -> Strategy {
    const PROBE: usize = 12 * 1024;
    let n = state.filt.len();
    if level == 0 {
        return Strategy::Lz;
    }
    if level >= 7 || n <= 3 * PROBE {
        return Strategy::Both;
    }
    let mut lz_total = 0;
    let mut huff_total = 0;
    for start in [0, (n - PROBE) / 2, n - PROBE] {
        let probe = &state.filt[start..start + PROBE];
        state.sample.clear();
        state.lz.compress(probe, true, &mut state.sample);
        let lz = state.sample.len();
        let huff = (literal_bits(probe) / 8) as usize;
        if lz * 10 < huff * 8 {
            // part of the band is clearly repetitive
            return Strategy::Lz;
        }
        lz_total += lz;
        huff_total += huff;
    }
    if lz_total < huff_total {
        Strategy::Lz
    } else {
        Strategy::Huffman
    }
}

struct Band {
    /// Complete IDAT chunk (length, type, payload, CRC).
    chunk: Vec<u8>,
    adler: u32,
    raw_len: u64,
}

/// Encode a picture. The frame must be in one of [`ENC_FORMATS`].
pub(crate) fn encode(frame: &VideoFrame, o: &EncOptions) -> Result<Vec<u8>> {
    encode_with(frame, o, &[])
}

/// Like [`encode`], inserting `extra` (already serialised chunks) before the image data.
pub(crate) fn encode_with(frame: &VideoFrame, o: &EncOptions, extra: &[u8]) -> Result<Vec<u8>> {
    use PixelFormat::*;
    let (w, h) = (frame.width, frame.height);
    check_dims(w, h)?;
    let (color, depth, channels): (u8, u8, usize) = match frame.format {
        Gray8 => (0, 8, 1),
        Gray16le => (0, 16, 1),
        Ya8 => (4, 8, 2),
        Rgb24 => (2, 8, 3),
        Rgba => (6, 8, 4),
        Rgb48le => (2, 16, 3),
        Rgba64le => (6, 16, 4),
        Pal8 => (3, 8, 1),
        MonoBlack => (0, 1, 1),
        other => return Err(Error::unsupported(format!("png: cannot encode pixel format {other}"))),
    };
    let rb = (w * channels * depth as usize + 7) / 8;
    let bpp = (channels * depth as usize / 8).max(1);
    let plane = &frame.planes[0];
    if plane.stride < rb || plane.data.len() < plane.stride * (h - 1) + rb {
        return Err(Error::invalid("png: frame buffer too small"));
    }
    let parallel = o.threads != 1 && rb * h >= 256 * 1024;

    // Rows in PNG byte order.
    let swapped: Option<Vec<u8>> = if depth == 16 {
        let mut v = vec![0u8; rb * h];
        let swap_row = |(y, d): (usize, &mut [u8])| {
            let s = &plane.data[y * plane.stride..][..rb];
            for (o, i) in d.chunks_exact_mut(2).zip(s.chunks_exact(2)) {
                o[0] = i[1];
                o[1] = i[0];
            }
        };
        if parallel {
            v.par_chunks_exact_mut(rb).enumerate().for_each(swap_row);
        } else {
            v.chunks_exact_mut(rb).enumerate().for_each(swap_row);
        }
        Some(v)
    } else {
        None
    };
    let (src, sstride): (&[u8], usize) = match &swapped {
        Some(v) => (v, rb),
        None => (&plane.data, plane.stride),
    };
    let row = |y: usize| &src[y * sstride..y * sstride + rb];

    let pred = o.pred.unwrap_or(if color == 3 || depth < 8 { Pred::None } else { Pred::Mixed });
    let pred = if o.level == 0 { Pred::None } else { pred };
    let level = o.level.min(9);

    // Split into bands of whole rows that are filtered + deflated independently.
    let total = (rb + 1) * h;
    let threads = if parallel { rayon::current_num_threads().max(1) } else { 1 };
    let band_bytes = if parallel { (total / (threads * 3)).clamp(192 * 1024, 4 << 20) } else { total };
    let rows_per_band = (band_bytes / (rb + 1)).max(1);
    let nbands = (h + rows_per_band - 1) / rows_per_band;
    let zero = vec![0u8; rb];

    let do_band = |state: &mut BandState, b: usize| -> Band {
        let y0 = b * rows_per_band;
        let y1 = (y0 + rows_per_band).min(h);
        let filt = &mut state.filt;
        filt.clear();
        filt.resize((y1 - y0) * (rb + 1), 0);
        for (y, out) in (y0..y1).zip(filt.chunks_exact_mut(rb + 1)) {
            if y == y0 && nbands > 1 {
                // Band start: only filters that ignore the previous row (see BAND_CHUNK).
                // Against a zero row Up degenerates to None and Paeth to Sub, so the
                // adaptive choice below picks between exactly those two.
                let first = match pred {
                    Pred::None | Pred::Up => Pred::None,
                    Pred::Mixed => Pred::Mixed,
                    _ => Pred::Sub,
                };
                filter_row(first, row(y), &zero, bpp, out, &mut state.scratch);
                match out[0] {
                    2 => out[0] = 0,
                    4 => out[0] = 1,
                    3 => {
                        out[0] = 1;
                        f_sub(row(y), bpp, &mut out[1..]);
                    }
                    _ => {}
                }
                continue;
            }
            let prev = if y == 0 { &zero[..] } else { row(y - 1) };
            filter_row(pred, row(y), prev, bpp, out, &mut state.scratch);
        }
        let last = b + 1 == nbands;
        let mut chunk = Vec::with_capacity(filt.len() / 2 + 64);
        chunk.extend_from_slice(&[0, 0, 0, 0]);
        chunk.extend_from_slice(b"IDAT");
        if b == 0 {
            chunk.extend_from_slice(&zlib_header(level));
        }
        let head = chunk.len();
        match choose_strategy(state, level) {
            Strategy::Lz => state.lz.compress(&state.filt, last, &mut chunk),
            Strategy::Huffman => state.huff.compress(&state.filt, last, &mut chunk),
            Strategy::Both => {
                state.lz.compress(&state.filt, last, &mut chunk);
                state.sample.clear();
                state.huff.compress(&state.filt, last, &mut state.sample);
                if state.sample.len() < chunk.len() - head {
                    chunk.truncate(head);
                    chunk.extend_from_slice(&state.sample);
                }
            }
        }
        let len = (chunk.len() - 8) as u32;
        chunk[..4].copy_from_slice(&len.to_be_bytes());
        let crc = crc32(&chunk[4..]);
        chunk.extend_from_slice(&crc.to_be_bytes());
        Band { chunk, adler: adler32(&state.filt), raw_len: state.filt.len() as u64 }
    };
    let init = || BandState {
        level,
        lz: Deflater::new(level, 0),
        huff: Deflater::new(level.max(1), 2),
        filt: Vec::new(),
        sample: Vec::new(),
        scratch: [Vec::new(), Vec::new(), Vec::new()],
    };
    let bands: Vec<Band> = if parallel && nbands > 1 {
        let on_worker = |b: usize| {
            BAND_STATE.with_borrow_mut(|kept| {
                if kept.as_ref().is_some_and(|st| st.level != level) {
                    *kept = None;
                }
                do_band(kept.get_or_insert_with(init), b)
            })
        };
        (0..nbands).into_par_iter().map(on_worker).collect()
    } else {
        let mut st = init();
        (0..nbands).map(|b| do_band(&mut st, b)).collect()
    };

    let mut out = Vec::with_capacity(bands.iter().map(|b| b.chunk.len()).sum::<usize>() + 1024 + extra.len());
    out.extend_from_slice(&SIG);
    let mut ihdr = [0u8; 13];
    ihdr[..4].copy_from_slice(&(w as u32).to_be_bytes());
    ihdr[4..8].copy_from_slice(&(h as u32).to_be_bytes());
    ihdr[8] = depth;
    ihdr[9] = color;
    put_chunk(&mut out, b"IHDR", &ihdr);
    {
        // Always present, as ffmpeg writes it: the pixel aspect ratio with "unit unknown"
        // (0:1 when the aspect ratio is not known).
        let (num, den) = if frame.sar.is_valid() && frame.sar.num > 0 {
            let r = frame.sar.reduced();
            (r.num.min(u32::MAX as i64) as u32, r.den.min(u32::MAX as i64) as u32)
        } else {
            (0, 1)
        };
        let mut phys = [0u8; 9];
        phys[..4].copy_from_slice(&num.to_be_bytes());
        phys[4..8].copy_from_slice(&den.to_be_bytes());
        put_chunk(&mut out, b"pHYs", &phys);
    }
    put_color(&mut out, &frame.color);
    if color == 3 {
        let pal = frame.planes.get(1).map(|p| &p.data[..]).unwrap_or(&[]);
        if pal.len() < 1024 {
            return Err(Error::invalid("png: pal8 frame without palette"));
        }
        let n = 256;
        let mut plte = Vec::with_capacity(n * 3);
        let mut trns = Vec::with_capacity(n);
        for e in pal.chunks_exact(4).take(n) {
            plte.extend_from_slice(&[e[2], e[1], e[0]]);
            trns.push(e[3]);
        }
        put_chunk(&mut out, b"PLTE", &plte);
        while trns.last() == Some(&255) {
            trns.pop();
        }
        if !trns.is_empty() {
            put_chunk(&mut out, b"tRNS", &trns);
        }
    }
    out.extend_from_slice(extra);
    if nbands > 1 {
        let mut body = [1u8; 5];
        body[1..].copy_from_slice(&(rows_per_band as u32).to_be_bytes());
        put_chunk(&mut out, BAND_CHUNK, &body);
    }
    let mut adler = 1u32;
    for b in &bands {
        out.extend_from_slice(&b.chunk);
        adler = adler32_combine(adler, b.adler, b.raw_len);
    }
    put_chunk(&mut out, b"IDAT", &adler.to_be_bytes());
    put_chunk(&mut out, b"IEND", &[]);
    Ok(out)
}

pub(crate) fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    let o = EncOptions::from_config(cfg)?;
    ImageEncoder::boxed(CodecId::Png, cfg, ENC_FORMATS, Box::new(move |f| encode(f, &o)))
}

// ---------------------------------------------------------------------------------
// APNG: frames arrive as complete PNG files carrying an fcTL chunk (see `apng.rs`)
// ---------------------------------------------------------------------------------

/// Pictures of an animation: only the rectangle that changed, except for the first one.
pub(crate) struct ApngEncoder {
    options: EncOptions,
    last: Option<VideoFrame>,
}

impl ApngEncoder {
    pub(crate) fn new(options: EncOptions) -> ApngEncoder {
        ApngEncoder { options, last: None }
    }

    pub(crate) fn encode(&mut self, frame: &VideoFrame) -> Result<Vec<u8>> {
        let part = self.last.as_ref().and_then(|last| changed_part(last, frame));
        let data = match part {
            None => encode(frame, &self.options)?,
            Some((x, y, part)) => {
                let mut fctl = [0u8; 26];
                for (o, v) in [(4, part.width), (8, part.height), (12, x), (16, y)] {
                    fctl[o..o + 4].copy_from_slice(&(v as u32).to_be_bytes());
                }
                let mut chunk = Vec::with_capacity(38);
                put_chunk(&mut chunk, b"fcTL", &fctl);
                encode_with(&part, &self.options, &chunk)?
            }
        };
        self.last = Some(frame.clone());
        Ok(data)
    }
}

/// The smallest rectangle of `cur` with all that differs from `last` (one pixel if nothing
/// does). `None`: the pictures cannot be compared, or have less than a byte per pixel.
fn changed_part(last: &VideoFrame, cur: &VideoFrame) -> Option<(usize, usize, VideoFrame)> {
    let (w, h) = (cur.width, cur.height);
    let desc = cur.format.desc();
    let bpp = desc.bpp as usize / 8;
    let same_palette = || last.planes.get(1).map(|p| &p.data) == cur.planes.get(1).map(|p| &p.data);
    if bpp == 0 || (last.format, last.width, last.height) != (cur.format, w, h) || !same_palette() {
        return None;
    }
    let line = |f: &VideoFrame, y: usize| y * f.planes[0].stride..y * f.planes[0].stride + w * bpp;
    let (mut left, mut right, mut rows) = (w, 0, None);
    for y in 0..h {
        let (a, b) = (last.planes[0].data.get(line(last, y))?, cur.planes[0].data.get(line(cur, y))?);
        if a == b {
            continue;
        }
        let differs = |i: &usize| a[*i] != b[*i];
        left = left.min((0..left * bpp).find(differs).map_or(left, |i| i / bpp));
        right = right.max((right * bpp..w * bpp).rev().find(differs).map_or(right, |i| i / bpp + 1));
        rows = Some((rows.map_or(y, |(first, _)| first), y + 1));
    }
    let (left, right, (top, bottom)) = match rows {
        Some(rows) => (left, right, rows),
        None => (0, 1, (0, 1)),
    };
    let mut part = VideoFrame::new(cur.format, right - left, bottom - top);
    part.copy_props(cur);
    let stride = part.planes[0].stride;
    for (y, out) in (top..bottom).zip(part.planes[0].data.chunks_mut(stride)) {
        let from = y * cur.planes[0].stride;
        out[..(right - left) * bpp].copy_from_slice(&cur.planes[0].data[from + left * bpp..from + right * bpp]);
    }
    if let (Some(to), Some(from)) = (part.planes.get_mut(1), cur.planes.get(1)) {
        to.data.clone_from(&from.data);
    }
    Some((left, top, part))
}

pub(crate) struct ApngDecoder {
    width: usize,
    height: usize,
    /// RGBA canvas.
    canvas: Vec<u8>,
    /// What to do with the previous frame's region before drawing the next one.
    pending: Option<(Fctl, Option<Vec<u8>>)>,
    out: VecDeque<Frame>,
    eof: bool,
}

impl ApngDecoder {
    fn region(&self, f: &Fctl) -> Vec<u8> {
        let mut v = Vec::with_capacity(f.width * f.height * 4);
        for y in 0..f.height {
            let o = ((f.y + y) * self.width + f.x) * 4;
            v.extend_from_slice(&self.canvas[o..o + f.width * 4]);
        }
        v
    }
}

impl Decoder for ApngDecoder {
    fn send_packet(&mut self, p: &Packet) -> Result<()> {
        if p.data.is_empty() {
            return Ok(());
        }
        let parsed = parse(&p.data, false)?;
        let sub = decode_parsed(&parsed)?;
        let sub = if sub.format == PixelFormat::Rgba { sub } else { pixconv::convert(&sub, PixelFormat::Rgba)? };
        let fctl = parsed.fctl.unwrap_or(Fctl { width: sub.width, height: sub.height, ..Default::default() });
        if self.width == 0 || self.height == 0 {
            // No canvas size from the container: the first frame defines it.
            self.width = fctl.x + sub.width;
            self.height = fctl.y + sub.height;
            check_dims(self.width, self.height)?;
            self.canvas = vec![0u8; self.width * self.height * 4];
        }
        if fctl.width != sub.width
            || fctl.height != sub.height
            || fctl.x.checked_add(sub.width).is_none_or(|e| e > self.width)
            || fctl.y.checked_add(sub.height).is_none_or(|e| e > self.height)
        {
            return Err(Error::invalid("apng: frame region outside the canvas"));
        }
        // Dispose of the previous frame.
        if let Some((pf, saved)) = self.pending.take() {
            match (pf.dispose, saved) {
                (2, Some(saved)) => {
                    for y in 0..pf.height {
                        let o = ((pf.y + y) * self.width + pf.x) * 4;
                        self.canvas[o..o + pf.width * 4].copy_from_slice(&saved[y * pf.width * 4..][..pf.width * 4]);
                    }
                }
                (1, _) | (2, None) => {
                    for y in 0..pf.height {
                        let o = ((pf.y + y) * self.width + pf.x) * 4;
                        self.canvas[o..o + pf.width * 4].fill(0);
                    }
                }
                _ => {}
            }
        }
        let saved = (fctl.dispose == 2).then(|| self.region(&fctl));
        let sp = &sub.planes[0];
        for y in 0..fctl.height {
            let o = ((fctl.y + y) * self.width + fctl.x) * 4;
            let dst = &mut self.canvas[o..o + fctl.width * 4];
            let src = &sp.data[y * sp.stride..][..fctl.width * 4];
            if fctl.blend == 0 {
                dst.copy_from_slice(src);
            } else {
                for (d, s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
                    let sa = s[3] as u32;
                    if sa == 255 || d[3] == 0 {
                        if sa != 0 {
                            d.copy_from_slice(s);
                        }
                    } else if sa != 0 {
                        let da = d[3] as u32;
                        let oa = sa * 255 + da * (255 - sa); // scaled by 255
                        for c in 0..3 {
                            let v = s[c] as u32 * sa * 255 + d[c] as u32 * da * (255 - sa);
                            d[c] = ((v + oa / 2) / oa) as u8;
                        }
                        d[3] = ((oa + 127) / 255) as u8;
                    }
                }
            }
        }
        self.pending = Some((fctl, saved));
        let mut frame = VideoFrame::new(PixelFormat::Rgba, self.width, self.height);
        frame.planes[0].data.copy_from_slice(&self.canvas);
        stamp(&mut frame, p);
        frame.key = p.key;
        self.out.push_back(Frame::Video(frame));
        Ok(())
    }
    fn receive_frame(&mut self) -> Result<Frame> {
        match self.out.pop_front() {
            Some(f) => Ok(f),
            None if self.eof => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }
    fn flush(&mut self) -> Result<()> {
        self.eof = true;
        Ok(())
    }
    fn reset(&mut self) {
        self.out.clear();
        self.eof = false;
        self.pending = None;
        self.canvas.fill(0);
    }
}

pub(crate) fn make_apng_decoder(p: &CodecParameters, _o: &Options) -> Result<Box<dyn Decoder>> {
    let (w, h) = (p.width, p.height);
    if w != 0 || h != 0 {
        check_dims(w, h)?;
    }
    Ok(Box::new(ApngDecoder {
        width: w,
        height: h,
        canvas: vec![0u8; w * h * 4],
        pending: None,
        out: VecDeque::new(),
        eof: false,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    /// Every tier the CPU can run filters a row to the same bytes as the portable code.
    #[test]
    fn row_filters_match_on_every_tier() {
        use fffmpeg_core::cpu::{available, Tier};
        let mut seed = 0x0BAD_5EEDu32;
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        };
        for bpp in [1usize, 2, 3, 4, 6, 8] {
            for px in [1usize, 2, 5, 11, 16, 33, 100] {
                let n = bpp * px;
                // Smooth rows (so that every filter wins somewhere) with some noise.
                let prev: Vec<u8> = (0..n).map(|i| (i * 3 / bpp) as u8 ^ (rnd() & 3)).collect();
                let cur: Vec<u8> =
                    (0..n).map(|i| if px % 2 == 0 { rnd() } else { (i * 5 / bpp) as u8 ^ (rnd() & 7) }).collect();
                for pred in [Pred::None, Pred::Sub, Pred::Up, Pred::Avg, Pred::Paeth, Pred::Mixed] {
                    let run = |t: Tier| {
                        let mut out = vec![0xEE; n + 1];
                        crate::simd::png_filter_row(t, pred, &cur, &prev, bpp, &mut out, &mut Default::default());
                        out
                    };
                    let want = run(Tier::Scalar);
                    for t in available() {
                        assert_eq!(run(t), want, "{t:?} {pred:?} bpp {bpp} n {n}");
                    }
                }
            }
        }
    }

    fn roundtrip(fmt: PixelFormat, w: usize, h: usize, o: &EncOptions) {
        let f = test_frame(fmt, w, h);
        let png = encode(&f, o).unwrap();
        let d = decode(&png).unwrap();
        assert_eq!(d.format, fmt, "{fmt}");
        assert_eq!((d.width, d.height), (w, h));
        assert_bytes!(d.to_packed_bytes(), f.to_packed_bytes(), "{fmt} {w}x{h} {o:?}");
        assert_eq!(probe_info(&png[..png.len().min(2048)]), Some((w, h, fmt)));
    }

    #[test]
    fn roundtrip_all_formats() {
        for &fmt in ENC_FORMATS {
            for (w, h) in [(1, 1), (7, 5), (33, 17), (640, 400)] {
                roundtrip(fmt, w, h, &EncOptions::default());
            }
        }
    }

    #[test]
    fn roundtrip_levels_preds_threads() {
        for level in 0..=9 {
            roundtrip(PixelFormat::Rgb24, 301, 211, &EncOptions { level, pred: None, threads: 0 });
        }
        for pred in [Pred::None, Pred::Sub, Pred::Up, Pred::Avg, Pred::Paeth, Pred::Mixed] {
            for fmt in [PixelFormat::Rgba, PixelFormat::Gray8, PixelFormat::Rgb48le] {
                roundtrip(fmt, 97, 53, &EncOptions { level: 6, pred: Some(pred), threads: 1 });
            }
        }
        // large enough for several parallel bands
        roundtrip(PixelFormat::Rgb24, 1280, 720, &EncOptions::default());
        roundtrip(PixelFormat::Rgba64le, 800, 600, &EncOptions::default());
    }

    #[test]
    fn rejects_garbage() {
        assert!(decode(b"not a png").is_err());
        let f = test_frame(PixelFormat::Rgb24, 40, 30);
        let png = encode(&f, &EncOptions::default()).unwrap();
        // every truncation must fail cleanly or give a partial picture, never panic
        for n in 0..png.len() {
            let _ = decode(&png[..n]);
        }
        // flipping bytes must be caught by the CRC or handled gracefully
        for i in (8..png.len()).step_by(7) {
            let mut bad = png.clone();
            bad[i] ^= 0x55;
            let _ = decode(&bad);
        }
        let mut bad = png.clone();
        let n = bad.len();
        bad[n - 30] ^= 1; // inside IDAT
        assert!(decode(&bad).is_err());
    }

    #[test]
    fn ffmpeg_decodes_our_png() {
        let Some(dir) = TempDir::new("png_enc") else { return };
        for &fmt in ENC_FORMATS {
            let f = test_frame(fmt, 123, 77);
            let path = dir.file(&format!("o_{}.png", fmt.name()));
            std::fs::write(&path, encode(&f, &EncOptions::default()).unwrap()).unwrap();
            let raw = ffmpeg_decode(&path, fmt.name()).expect("ffmpeg failed to read our png");
            assert_bytes!(raw, f.to_packed_bytes(), "{fmt}");
        }
        // multi-band output
        let f = test_frame(PixelFormat::Rgb24, 1920, 1080);
        let path = dir.file("big.png");
        std::fs::write(&path, encode(&f, &EncOptions::default()).unwrap()).unwrap();
        assert_bytes!(ffmpeg_decode(&path, "rgb24").unwrap(), f.to_packed_bytes());
    }

    #[test]
    fn we_decode_ffmpeg_png() {
        let Some(dir) = TempDir::new("png_dec") else { return };
        // (ffmpeg pix_fmt written, expected decoded format)
        let cases = [
            ("rgb24", PixelFormat::Rgb24),
            ("rgba", PixelFormat::Rgba),
            ("gray", PixelFormat::Gray8),
            ("gray16be", PixelFormat::Gray16le),
            ("ya8", PixelFormat::Ya8),
            ("rgb48be", PixelFormat::Rgb48le),
            ("rgba64be", PixelFormat::Rgba64le),
            ("pal8", PixelFormat::Pal8),
            ("monob", PixelFormat::MonoBlack),
            ("ya16be", PixelFormat::Rgba64le),
        ];
        for (ff, fmt) in cases {
            for pred in ["none", "sub", "up", "avg", "paeth", "mixed"] {
                let path = dir.file(&format!("i_{ff}_{pred}.png"));
                if !ffmpeg_make(&["-pix_fmt", ff, "-pred", pred], &path, 131, 67) {
                    panic!("ffmpeg could not create {ff}");
                }
                let d = decode(&std::fs::read(&path).unwrap()).unwrap();
                assert_eq!(d.format, fmt, "{ff}");
                assert_bytes!(d.to_packed_bytes(), ffmpeg_decode(&path, fmt.name()).unwrap(), "{ff} {pred}");
            }
        }
    }

    /// Bit-level pixel access on packed PNG rows (test fixture helper).
    fn get_px(row: &[u8], x: usize, bits: usize) -> u64 {
        let mut v = 0u64;
        for k in 0..bits {
            let bit = x * bits + k;
            v = v << 1 | ((row[bit >> 3] >> (7 - (bit & 7))) & 1) as u64;
        }
        v
    }
    fn put_px(row: &mut [u8], x: usize, bits: usize, v: u64) {
        for k in 0..bits {
            let bit = x * bits + k;
            if (v >> (bits - 1 - k)) & 1 != 0 {
                row[bit >> 3] |= 0x80 >> (bit & 7);
            }
        }
    }

    /// Build a PNG file by hand: any colour type / depth, optional Adam7, a different
    /// filter type on every row, image data split over several IDAT chunks.
    fn build_png(
        w: usize,
        h: usize,
        color: u8,
        depth: u8,
        interlace: bool,
        plte: Option<&[u8]>,
        trns: Option<&[u8]>,
    ) -> Vec<u8> {
        let hdr = Header { width: w, height: h, depth, color, interlace };
        let bits = hdr.bits_per_pixel();
        let bpp = hdr.bpp();
        let mut seed = 0x9E37u32 + color as u32 * 77 + depth as u32;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        // full resolution packed rows
        let rb = hdr.row_bytes(w);
        let mut rows = vec![vec![0u8; rb]; h];
        for (y, row) in rows.iter_mut().enumerate() {
            for x in 0..w {
                // mostly smooth with noise; small values so palette indices stay valid
                let v = if bits <= 8 {
                    (rnd() as u64 >> 7) & ((1 << bits) - 1)
                } else {
                    (rnd() as u64) << 32 | rnd() as u64
                };
                let v = if bits <= 8 && (x + y) % 3 == 0 { (x as u64 + y as u64) & ((1 << bits) - 1) } else { v };
                put_px(row, x, bits, v & (u64::MAX >> (64 - bits)));
            }
        }
        let mut raw = Vec::new();
        let emit_pass = |prows: &[Vec<u8>], raw: &mut Vec<u8>| {
            let zero = vec![0u8; prows.first().map_or(0, |r| r.len())];
            for (y, row) in prows.iter().enumerate() {
                let prev = if y == 0 { &zero } else { &prows[y - 1] };
                let mut out = vec![0u8; row.len() + 1];
                let ft = (y % 5) as u8;
                out[0] = ft;
                match ft {
                    0 => out[1..].copy_from_slice(row),
                    1 => f_sub(row, bpp, &mut out[1..]),
                    2 => f_up(row, prev, &mut out[1..]),
                    3 => f_avg(row, prev, bpp, &mut out[1..]),
                    _ => f_paeth(row, prev, bpp, &mut out[1..]),
                }
                raw.extend_from_slice(&out);
            }
        };
        if interlace {
            for pass in 0..7 {
                let (pw, ph) = pass_size(w, h, pass);
                if pw == 0 || ph == 0 {
                    continue;
                }
                let (xs, ys, dx, dy) = ADAM7[pass];
                let prows: Vec<Vec<u8>> = (0..ph)
                    .map(|py| {
                        let mut r = vec![0u8; hdr.row_bytes(pw)];
                        for px in 0..pw {
                            put_px(&mut r, px, bits, get_px(&rows[ys + py * dy], xs + px * dx, bits));
                        }
                        r
                    })
                    .collect();
                emit_pass(&prows, &mut raw);
            }
        } else {
            emit_pass(&rows, &mut raw);
        }
        let z = crate::zlib::zlib_compress(&raw, 6);
        let mut out = SIG.to_vec();
        let mut ihdr = [0u8; 13];
        ihdr[..4].copy_from_slice(&(w as u32).to_be_bytes());
        ihdr[4..8].copy_from_slice(&(h as u32).to_be_bytes());
        ihdr[8] = depth;
        ihdr[9] = color;
        ihdr[12] = interlace as u8;
        put_chunk(&mut out, b"IHDR", &ihdr);
        put_chunk(&mut out, b"tEXt", b"Comment\0fixture");
        if let Some(p) = plte {
            put_chunk(&mut out, b"PLTE", p);
        }
        if let Some(t) = trns {
            put_chunk(&mut out, b"tRNS", t);
        }
        for part in z.chunks((z.len() / 3).max(1)) {
            put_chunk(&mut out, b"IDAT", part);
        }
        put_chunk(&mut out, b"IEND", &[]);
        out
    }

    /// Every legal colour type / bit depth, with and without tRNS.
    fn all_layouts() -> Vec<(u8, u8, bool)> {
        let mut v = Vec::new();
        for d in [1, 2, 4, 8, 16] {
            v.push((0, d, false));
            v.push((0, d, true));
        }
        for d in [8, 16] {
            v.push((2, d, false));
            v.push((2, d, true));
            v.push((4, d, false));
            v.push((6, d, false));
        }
        for d in [1, 2, 4, 8] {
            v.push((3, d, false));
            v.push((3, d, true));
        }
        v
    }

    fn layout_png(w: usize, h: usize, color: u8, depth: u8, trns: bool, interlace: bool) -> Vec<u8> {
        let plte: Vec<u8> = (0..(1usize << depth.min(8)) * 3).map(|i| (i * 37 + 11) as u8).collect();
        let t: Vec<u8> = match color {
            // a key value that actually occurs: (x + y) & mask with x + y = 3
            0 => vec![0, 3 & ((1u16 << depth.min(8)) - 1) as u8],
            2 => vec![0, 1, 0, 2, 0, 3],
            _ => vec![0, 128, 255, 7],
        };
        build_png(w, h, color, depth, interlace, (color == 3).then_some(&plte[..]), trns.then_some(&t[..]))
    }

    #[test]
    fn every_layout_interlaced_matches_progressive() {
        for (color, depth, trns) in all_layouts() {
            for (w, h) in [(1, 1), (3, 2), (13, 11), (40, 9)] {
                let a = decode(&layout_png(w, h, color, depth, trns, false)).unwrap();
                let b = decode(&layout_png(w, h, color, depth, trns, true)).unwrap();
                assert_eq!(a.format, Header { width: w, height: h, depth, color, interlace: false }.pix_fmt(trns));
                assert_eq!(a.format, b.format);
                assert_bytes!(
                    a.to_packed_bytes(),
                    b.to_packed_bytes(),
                    "color {color} depth {depth} trns {trns} {w}x{h}"
                );
            }
        }
        // spot checks of exact values
        let f = decode(&build_png(2, 1, 0, 2, false, None, None)).unwrap();
        assert!(f.planes[0].data.iter().all(|v| v % 85 == 0));
        let f = decode(&build_png(3, 1, 3, 2, false, Some(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]), Some(&[9, 0])))
            .unwrap();
        assert_eq!(&f.planes[1].data[..12], &[3, 2, 1, 9, 6, 5, 4, 0, 9, 8, 7, 255]);
        assert_eq!(&f.planes[1].data[16..20], &[0, 0, 0, 255]);
    }

    #[test]
    fn every_layout_matches_ffmpeg() {
        let Some(dir) = TempDir::new("png_layouts") else { return };
        for (color, depth, trns) in all_layouts() {
            for interlace in [false, true] {
                let data = layout_png(13, 11, color, depth, trns, interlace);
                let path = dir.file(&format!("l_{color}_{depth}_{trns}_{interlace}.png"));
                std::fs::write(&path, &data).unwrap();
                let ours = decode(&data).unwrap();
                // compare in a format both sides can express exactly
                let cmp = match ours.format {
                    PixelFormat::Pal8 => PixelFormat::Rgba,
                    f => f,
                };
                let got = pixconv::convert(&ours, cmp).unwrap().to_packed_bytes();
                let want = ffmpeg_decode(&path, cmp.name()).expect("ffmpeg rejected a fixture");
                if ours.format == PixelFormat::MonoBlack {
                    // padding bits are unspecified
                    let rb = (13 + 7) / 8;
                    for (a, b) in got.chunks(rb).zip(want.chunks(rb)) {
                        assert_eq!((a[0], a[1] & 0xf8), (b[0], b[1] & 0xf8));
                    }
                    continue;
                }
                if color == 0 && depth < 8 && trns {
                    // ffmpeg compares the key with the already expanded sample, so a non-zero
                    // key never matches below 8 bits. We follow the PNG specification (as
                    // libpng does): check the gray channel against ffmpeg and alpha by rule.
                    let key_gray = (3 & ((1u16 << depth) - 1)) as u8 * (255 / ((1u16 << depth) - 1) as u8);
                    assert!(got.chunks_exact(2).any(|p| p[1] == 0));
                    for (a, b) in got.chunks_exact(2).zip(want.chunks_exact(2)) {
                        assert_eq!(a[0], b[0]);
                        assert_eq!(a[1] == 0, a[0] == key_gray);
                    }
                    continue;
                }
                assert_bytes!(got, want, "color {color} depth {depth} trns {trns} interlace {interlace}");
            }
        }
    }

    #[test]
    fn band_layout_decodes_in_parallel_and_falls_back() {
        for fmt in [PixelFormat::Rgb24, PixelFormat::Rgba64le, PixelFormat::Gray8, PixelFormat::Pal8] {
            for pred in [None, Some(Pred::Paeth), Some(Pred::Up), Some(Pred::Avg), Some(Pred::None)] {
                let f = test_frame(fmt, 1100, 700);
                let png = encode(&f, &EncOptions { level: 4, pred, threads: 0 }).unwrap();
                let parsed = parse(&png, false).unwrap();
                assert!(parsed.band_rows.is_some() && parsed.idat.len() > 2, "{fmt}");
                let total = inflated_size(&parsed.hdr);
                assert!(decode_bands(&parsed, total).is_some(), "{fmt} {pred:?}: fast path not taken");
                assert_bytes!(decode(&png).unwrap().to_packed_bytes(), f.to_packed_bytes(), "{fmt} {pred:?}");
                // Without the marker (as any other decoder sees it) the picture is the same.
                let mut plain = png.clone();
                let at = plain.windows(4).position(|w| w == BAND_CHUNK).unwrap();
                plain[at + 3] = b'X';
                let parsed = parse(&plain, false).unwrap();
                assert!(parsed.band_rows.is_none());
                assert_bytes!(decode(&plain).unwrap().to_packed_bytes(), f.to_packed_bytes(), "{fmt} {pred:?} serial");
            }
        }
        // A marker that lies (wrong rows-per-band) must be detected and ignored.
        let f = test_frame(PixelFormat::Rgb24, 1100, 700);
        let png = encode(&f, &EncOptions::default()).unwrap();
        let at = png.windows(4).position(|w| w == BAND_CHUNK).unwrap();
        for delta in [1u32, 7, 1000] {
            let mut lie = png.clone();
            let rows = u32::from_be_bytes([lie[at + 5], lie[at + 6], lie[at + 7], lie[at + 8]]);
            lie[at + 5..at + 9].copy_from_slice(&(rows + delta).to_be_bytes());
            let crc = crate::zlib::crc32(&lie[at..at + 9]);
            lie[at + 9..at + 13].copy_from_slice(&crc.to_be_bytes());
            let parsed = parse(&lie, false).unwrap();
            assert_eq!(parsed.band_rows, Some((rows + delta) as usize));
            assert_bytes!(decode(&lie).unwrap().to_packed_bytes(), f.to_packed_bytes(), "delta {delta}");
        }
        // single-threaded encodes carry no marker
        let png = encode(&f, &EncOptions { threads: 1, ..Default::default() }).unwrap();
        assert!(parse(&png, false).unwrap().band_rows.is_none());
    }

    #[test]
    fn compresses_flat_and_noisy_content_sensibly() {
        // flat picture: string matching must kick in
        let flat = VideoFrame::new(PixelFormat::Rgb24, 1920, 1080);
        assert!(encode(&flat, &EncOptions::default()).unwrap().len() < 40_000);
        // noise: must not blow up beyond the raw size by more than a sliver
        let mut noise = VideoFrame::new(PixelFormat::Rgb24, 640, 480);
        let mut s = 1u32;
        for v in noise.planes[0].data.iter_mut() {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = (s >> 24) as u8;
        }
        let n = encode(&noise, &EncOptions::default()).unwrap().len();
        assert!(n < 640 * 480 * 3 + 4096, "{n}");
        assert_bytes!(
            decode(&encode(&noise, &EncOptions::default()).unwrap()).unwrap().to_packed_bytes(),
            noise.to_packed_bytes()
        );
    }

    #[test]
    fn options_and_metadata() {
        let mut cfg =
            EncoderConfig::new(CodecParameters::video(CodecId::Png, 4, 4, PixelFormat::Rgb24), Rational::new(1, 25));
        cfg.options.set("compression_level", "12");
        assert!(EncOptions::from_config(&cfg).is_err());
        cfg.options.set("compression_level", "0");
        cfg.options.set("pred", "paeth");
        let o = EncOptions::from_config(&cfg).unwrap();
        assert_eq!((o.level, o.pred), (0, Some(Pred::Paeth)));
        cfg.options.set("pred", "bogus");
        assert!(EncOptions::from_config(&cfg).is_err());
        // level 0 stores, and still round-trips
        let f = test_frame(PixelFormat::Rgb24, 64, 64);
        let stored = encode(&f, &EncOptions { level: 0, pred: None, threads: 1 }).unwrap();
        assert!(stored.len() > 64 * 64 * 3);
        assert_bytes!(decode(&stored).unwrap().to_packed_bytes(), f.to_packed_bytes());
        // pixel aspect ratio survives through pHYs
        let mut g = f.clone();
        g.sar = Rational::new(4, 3);
        assert_eq!(decode(&encode(&g, &EncOptions::default()).unwrap()).unwrap().sar, Rational::new(4, 3));
    }

    /// The chunks that say the primaries and the transfer: ours read back, and those of others.
    #[test]
    fn colour_chunks() {
        let mut f = VideoFrame::new(PixelFormat::Rgb24, 4, 4);
        let chunk = |png: &[u8], ty: &[u8; 4]| png.windows(4).any(|w| w == ty);
        for (primaries, transfer, cicp, srgb) in [
            (2, 2, false, false),
            (1, 1, true, false),
            (9, 16, true, false),
            (1, 13, false, true),
            (9, 2, false, false),
        ] {
            (f.color.primaries, f.color.transfer) = (primaries, transfer);
            let png = encode(&f, &EncOptions::default()).unwrap();
            let back = decode(&png).unwrap().color;
            assert_eq!((back.primaries, back.transfer), (primaries, transfer));
            assert_eq!((chunk(&png, b"cICP"), chunk(&png, b"sRGB")), (cicp, srgb), "{primaries} {transfer}");
            assert_eq!(probe_color(&png), back);
        }
        assert_eq!(transfer_of(&45450u32.to_be_bytes()), Some(4));
        assert_eq!(transfer_of(&50000u32.to_be_bytes()), None);
        assert_eq!(primaries_of(&[0; 32]), None);
        assert_eq!(primaries_of(&[]), None);
    }
}
