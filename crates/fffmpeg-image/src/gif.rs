//! GIF (87a / 89a): LZW codec, compositing decoder, quantising encoder and the
//! animated GIF container.
//!
//! Packet layout for `CodecId::Gif`: every packet is a small self-contained GIF file
//! (header, logical screen descriptor, optional global colour table, graphic control
//! extension, one image, trailer). Frames may still depend on the canvas left by
//! earlier frames (disposal / transparency), exactly as inside a GIF file.
use crate::quant::Quantizer;
use crate::util::{check_dims, conform, encoder_params, packet_for, stamp};
use fffmpeg_core::{
    rescale, CodecId, CodecParameters, Decoder, Demuxer, Encoder, EncoderConfig, Error, Frame, Input, Metadata, Muxer,
    Options, Output, Packet, PixelFormat, ProbeData, Rational, Result, Stream, VideoFrame,
};
use std::collections::VecDeque;
use std::sync::{mpsc, Arc};

// ---------------------------------------------------------------------------------
// LZW
// ---------------------------------------------------------------------------------

/// Decode GIF-flavoured LZW (`data` is the de-chunked code stream) into `out`.
/// Returns the number of pixels produced; stops quietly at corrupt data.
pub(crate) fn lzw_decode(min_code: u8, data: &[u8], out: &mut [u8]) -> usize {
    if !(1..=11).contains(&min_code) {
        return 0;
    }
    let clear = 1usize << min_code;
    let eoi = clear + 1;
    let mut prefix = [0u16; 4096];
    let mut suffix = [0u8; 4096];
    let mut first = [0u8; 4096];
    let mut length = [0u16; 4096];
    for i in 0..clear.min(256) {
        suffix[i] = i as u8;
        first[i] = i as u8;
        length[i] = 1;
    }
    for l in length.iter_mut().take(clear).skip(256) {
        *l = 1;
    }
    let mut width = min_code as u32 + 1;
    let mut next = clear + 2;
    let mut prev: Option<usize> = None;
    let mut acc: u64 = 0;
    let mut nbits: u32 = 0;
    let mut ip = 0;
    let mut pos = 0;
    while pos < out.len() {
        while nbits < width {
            if ip >= data.len() {
                return pos;
            }
            acc |= (data[ip] as u64) << nbits;
            ip += 1;
            nbits += 8;
        }
        let code = (acc & ((1u64 << width) - 1)) as usize;
        acc >>= width;
        nbits -= width;
        if code == clear {
            width = min_code as u32 + 1;
            next = clear + 2;
            prev = None;
            continue;
        }
        if code == eoi {
            break;
        }
        match prev {
            None => {
                if code >= clear {
                    break;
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
                    break;
                }
            }
        }
        // Emit the string for `code`, walking the prefix chain backwards.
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
        if next == (1 << width) && width < 12 {
            width += 1;
        }
    }
    pos
}

struct SubBlockWriter<'a> {
    out: &'a mut Vec<u8>,
    block_start: usize,
    acc: u64,
    nbits: u32,
}

impl<'a> SubBlockWriter<'a> {
    fn new(out: &'a mut Vec<u8>) -> Self {
        let block_start = out.len();
        out.push(0);
        SubBlockWriter { out, block_start, acc: 0, nbits: 0 }
    }
    #[inline(always)]
    fn byte(&mut self, b: u8) {
        if self.out.len() - self.block_start == 256 {
            self.out[self.block_start] = 255;
            self.block_start = self.out.len();
            self.out.push(0);
        }
        self.out.push(b);
    }
    #[inline(always)]
    fn put(&mut self, code: u32, width: u32) {
        self.acc |= (code as u64) << self.nbits;
        self.nbits += width;
        while self.nbits >= 8 {
            self.byte(self.acc as u8);
            self.acc >>= 8;
            self.nbits -= 8;
        }
    }
    fn finish(mut self) {
        if self.nbits > 0 {
            self.byte(self.acc as u8);
        }
        let n = self.out.len() - self.block_start - 1;
        if n == 0 {
            // empty block doubles as the terminator
            return;
        }
        self.out[self.block_start] = n as u8;
        self.out.push(0);
    }
}

const HASH_BITS: u32 = 14;
const HASH_SIZE: usize = 1 << HASH_BITS;
const FREE: u32 = u32::MAX;

/// Compress `pixels` and append `min_code_size`, the data sub-blocks and the block
/// terminator to `out`.
pub(crate) fn lzw_encode(min_code: u8, pixels: &[u8], out: &mut Vec<u8>) {
    let min_code = min_code.clamp(2, 8);
    out.push(min_code);
    let clear = 1u32 << min_code;
    let eoi = clear + 1;
    let mask = (clear - 1) as u8;
    let mut w = SubBlockWriter::new(out);
    // Open addressing; an entry is `(prefix code << 8 | pixel) << 12 | code`. A prefix is
    // always below the newest code, so no entry is all ones: that marks a free slot.
    let mut table = vec![FREE; HASH_SIZE];
    let mut width = min_code as u32 + 1;
    let mut next = clear + 2;
    w.put(clear, width);
    let mut it = pixels.iter();
    let Some(&p0) = it.next() else {
        w.put(eoi, width);
        w.finish();
        return;
    };
    let mut cur = (p0 & mask) as u32;
    for &px in it {
        let px = (px & mask) as u32;
        let key = cur << 8 | px;
        // (`cur` goes in as it is: the next step waits for this one, `px` is known long before)
        let mut h = (px.wrapping_mul(0x9E37_79B1) >> (32 - HASH_BITS) ^ cur << 2) as usize;
        let found = loop {
            let e = table[h];
            if e >> 12 == key {
                break Some(e & 0xfff);
            }
            if e == FREE {
                break None;
            }
            h = (h + 1) & (HASH_SIZE - 1);
        };
        if let Some(code) = found {
            cur = code;
            continue;
        }
        w.put(cur, width);
        if next < 4096 {
            table[h] = key << 12 | next;
            if next == (1 << width) {
                width += 1;
            }
            next += 1;
        } else {
            w.put(clear, width);
            table.fill(FREE);
            width = min_code as u32 + 1;
            next = clear + 2;
        }
        cur = px;
    }
    w.put(cur, width);
    // The decoder adds one more table entry after this code and may widen.
    if next < 4096 && next == (1 << width) && width < 12 {
        width += 1;
    }
    w.put(eoi, width);
    w.finish();
}

// ---------------------------------------------------------------------------------
// Container level parsing
// ---------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Gce {
    pub disposal: u8,
    /// Hundredths of a second.
    pub delay: u16,
    pub trans: Option<u8>,
}

#[derive(Clone, Debug)]
pub(crate) struct Screen<'a> {
    pub width: usize,
    pub height: usize,
    pub bg: u8,
    /// Pixel aspect ratio byte (0 = not given).
    pub aspect: u8,
    /// RGB triples.
    pub gct: Option<&'a [u8]>,
}

#[derive(Clone, Debug)]
pub(crate) struct Image<'a> {
    pub gce: Option<Gce>,
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
    pub interlace: bool,
    pub lct: Option<&'a [u8]>,
    /// `min_code_size` followed by the data sub-blocks (including the terminator when present).
    pub data: &'a [u8],
}

pub(crate) fn is_gif(d: &[u8]) -> bool {
    d.len() >= 6 && (&d[..6] == b"GIF89a" || &d[..6] == b"GIF87a")
}

/// Parse the header + logical screen descriptor. Returns the screen and the offset of
/// the first block.
pub(crate) fn parse_screen(d: &[u8]) -> Result<(Screen<'_>, usize)> {
    if !is_gif(d) || d.len() < 13 {
        return Err(Error::invalid("gif: bad header"));
    }
    let width = u16::from_le_bytes([d[6], d[7]]) as usize;
    let height = u16::from_le_bytes([d[8], d[9]]) as usize;
    let flags = d[10];
    let mut pos = 13;
    let gct = if flags & 0x80 != 0 {
        let n = 3 << ((flags & 7) + 1);
        let t = d.get(pos..pos + n).ok_or_else(|| Error::invalid("gif: truncated colour table"))?;
        pos += n;
        Some(t)
    } else {
        None
    };
    Ok((Screen { width, height, bg: d[11], aspect: d[12], gct }, pos))
}

/// End offset of a run of data sub-blocks starting at `pos` (clamped to the data).
fn skip_sub_blocks(d: &[u8], mut pos: usize) -> usize {
    loop {
        let Some(&n) = d.get(pos) else { return d.len() };
        pos += 1 + n as usize;
        if n == 0 {
            return pos.min(d.len());
        }
        if pos >= d.len() {
            return d.len();
        }
    }
}

pub(crate) struct Blocks<'a> {
    pub images: Vec<Image<'a>>,
    /// NETSCAPE2.0 loop count when present.
    pub loop_count: Option<u16>,
}

/// Parse every block after the screen descriptor.
pub(crate) fn parse_blocks(d: &[u8], mut pos: usize) -> Blocks<'_> {
    let mut out = Blocks { images: Vec::new(), loop_count: None };
    let mut gce: Option<Gce> = None;
    while pos < d.len() {
        match d[pos] {
            0x21 => {
                let Some(&label) = d.get(pos + 1) else { break };
                let body = pos + 2;
                let end = skip_sub_blocks(d, body);
                match label {
                    0xF9 => {
                        if let Some(b) = d.get(body..body + 6) {
                            if b[0] >= 4 {
                                gce = Some(Gce {
                                    disposal: (b[1] >> 2) & 7,
                                    delay: u16::from_le_bytes([b[2], b[3]]),
                                    trans: (b[1] & 1 != 0).then_some(b[4]),
                                });
                            }
                        }
                    }
                    0xFF => {
                        if let Some(b) = d.get(body..body + 17) {
                            if b[0] == 11
                                && (&b[1..12] == b"NETSCAPE2.0" || &b[1..12] == b"ANIMEXTS1.0")
                                && b[12] >= 3
                                && b[13] == 1
                            {
                                out.loop_count = Some(u16::from_le_bytes([b[14], b[15]]));
                            }
                        }
                    }
                    _ => {}
                }
                pos = end;
            }
            0x2C => {
                let Some(b) = d.get(pos + 1..pos + 10) else { break };
                let flags = b[8];
                let mut p = pos + 10;
                let lct = if flags & 0x80 != 0 {
                    let n = 3 << ((flags & 7) + 1);
                    let Some(t) = d.get(p..p + n) else { break };
                    p += n;
                    Some(t)
                } else {
                    None
                };
                if p >= d.len() {
                    break;
                }
                let end = skip_sub_blocks(d, p + 1);
                out.images.push(Image {
                    gce: gce.take(),
                    x: u16::from_le_bytes([b[0], b[1]]) as usize,
                    y: u16::from_le_bytes([b[2], b[3]]) as usize,
                    w: u16::from_le_bytes([b[4], b[5]]) as usize,
                    h: u16::from_le_bytes([b[6], b[7]]) as usize,
                    interlace: flags & 0x40 != 0,
                    lct,
                    data: &d[p..end],
                });
                pos = end;
            }
            0x3B => break,
            // Stray bytes between blocks: skip them.
            _ => pos += 1,
        }
    }
    out
}

fn put_color_table(out: &mut Vec<u8>, rgb: &[u8]) -> u8 {
    let n = (rgb.len() / 3).clamp(1, 256);
    let mut bits = 1;
    while (1usize << bits) < n {
        bits += 1;
    }
    out.extend_from_slice(&rgb[..n * 3]);
    out.resize(out.len() + ((1 << bits) - n) * 3, 0);
    bits as u8 - 1
}

fn table_size_bits(rgb: &[u8]) -> u8 {
    let n = (rgb.len() / 3).clamp(1, 256);
    let mut bits = 1;
    while (1usize << bits) < n {
        bits += 1;
    }
    bits as u8 - 1
}

fn put_gce(out: &mut Vec<u8>, g: &Gce) {
    out.extend_from_slice(&[0x21, 0xF9, 4, (g.disposal & 7) << 2 | g.trans.is_some() as u8]);
    out.extend_from_slice(&g.delay.to_le_bytes());
    out.extend_from_slice(&[g.trans.unwrap_or(0), 0]);
}

fn put_image(out: &mut Vec<u8>, im: &Image, lct: Option<&[u8]>) {
    out.push(0x2C);
    for v in [im.x, im.y, im.w, im.h] {
        out.extend_from_slice(&(v as u16).to_le_bytes());
    }
    let mut flags = if im.interlace { 0x40 } else { 0 };
    match lct {
        Some(t) => {
            flags |= 0x80 | table_size_bits(t);
            out.push(flags);
            put_color_table(out, t);
        }
        None => out.push(flags),
    }
    out.extend_from_slice(im.data);
    // Guarantee the block terminator (the source may have been truncated).
    let end = skip_terminated(im.data);
    if !end {
        out.push(0);
    }
}

/// Does the image data end with a proper block terminator?
fn skip_terminated(data: &[u8]) -> bool {
    let mut pos = 1;
    loop {
        let Some(&n) = data.get(pos) else { return false };
        if n == 0 {
            return true;
        }
        pos += 1 + n as usize;
    }
}

/// `aspect` is the pixel aspect ratio byte: 0 = not given, else `(aspect + 15) / 64`.
fn put_screen(out: &mut Vec<u8>, width: usize, height: usize, bg: u8, aspect: u8, gct: Option<&[u8]>) {
    out.extend_from_slice(b"GIF89a");
    out.extend_from_slice(&(width as u16).to_le_bytes());
    out.extend_from_slice(&(height as u16).to_le_bytes());
    match gct {
        Some(t) => {
            let b = table_size_bits(t);
            out.extend_from_slice(&[0x80 | b << 4 | b, bg, aspect]);
            put_color_table(out, t);
        }
        None => out.extend_from_slice(&[0x70, 0, aspect]),
    }
}

/// Serialise one image as a self-contained GIF (the packet layout).
pub(crate) fn build_packet(screen: &Screen, im: &Image) -> Vec<u8> {
    let mut out =
        Vec::with_capacity(im.data.len() + 64 + screen.gct.map_or(0, |t| t.len()) + im.lct.map_or(0, |t| t.len()));
    put_screen(&mut out, screen.width, screen.height, screen.bg, 0, screen.gct);
    if let Some(g) = &im.gce {
        put_gce(&mut out, g);
    }
    put_image(&mut out, im, im.lct);
    out.push(0x3B);
    out
}

/// The aspect byte ffmpeg writes for a sample aspect ratio: `64 * sar - 15` when that
/// fits the byte, 0 (not given) otherwise.
fn aspect_byte(sar: Rational) -> u8 {
    if sar.num <= 0 || sar.den <= 0 {
        return 0;
    }
    let v = 64 * sar.num as i128 / sar.den as i128 - 15;
    if (1..=255).contains(&v) {
        v as u8
    } else {
        0
    }
}

pub(crate) fn probe_info(d: &[u8]) -> Option<(usize, usize, PixelFormat)> {
    let (s, _) = parse_screen(d).ok()?;
    (s.width > 0 && s.height > 0).then_some((s.width, s.height, PixelFormat::Bgra))
}

// ---------------------------------------------------------------------------------
// Decoder
// ---------------------------------------------------------------------------------

/// Transparent canvas pixels (BGRA). White with zero alpha, the value ffmpeg uses.
pub(crate) const TRANSPARENT: [u8; 4] = [255, 255, 255, 0];

struct GifDecoder {
    width: usize,
    height: usize,
    /// BGRA canvas.
    canvas: Vec<u8>,
    first: bool,
    /// Disposal of the previously drawn image: (method, x, y, w, h, fill colour).
    prev: Option<(u8, usize, usize, usize, usize, [u8; 4])>,
    saved: Option<Vec<u8>>,
    idx: Vec<u8>,
    codes: Vec<u8>,
    out: VecDeque<Frame>,
    eof: bool,
}

fn fill_rect(canvas: &mut [u8], cw: usize, x: usize, y: usize, w: usize, h: usize, c: [u8; 4]) {
    for row in y..y + h {
        for px in canvas[(row * cw + x) * 4..(row * cw + x + w) * 4].chunks_exact_mut(4) {
            px.copy_from_slice(&c);
        }
    }
}

impl GifDecoder {
    fn draw(&mut self, screen: &Screen, im: &Image) -> Result<()> {
        if self.first || self.canvas.is_empty() {
            let (w, h) = if screen.width > 0 && screen.height > 0 {
                (screen.width, screen.height)
            } else {
                (im.x + im.w, im.y + im.h)
            };
            check_dims(w, h)?;
            self.width = w;
            self.height = h;
            self.canvas = TRANSPARENT.repeat(w * h);
            self.prev = None;
            self.saved = None;
        }
        let (cw, ch) = (self.width, self.height);
        let trans = im.gce.and_then(|g| g.trans);
        let bg_color: [u8; 4] = match screen.gct {
            Some(t) => match t.get(screen.bg as usize * 3..screen.bg as usize * 3 + 3) {
                Some(c) => [c[2], c[1], c[0], 255],
                None => [0, 0, 0, 255],
            },
            // ffmpeg: without a global table the "background colour" is all zero
            None => [0, 0, 0, 0],
        };
        if self.first {
            if trans.is_none() && screen.gct.is_some() {
                fill_rect(&mut self.canvas, cw, 0, 0, cw, ch, bg_color);
            }
            self.first = false;
        }
        // Dispose of the previous image.
        if let Some((method, x, y, w, h, fill)) = self.prev.take() {
            match method {
                2 => fill_rect(&mut self.canvas, cw, x, y, w, h, fill),
                3 => {
                    if let Some(s) = self.saved.take() {
                        if s.len() == self.canvas.len() {
                            self.canvas.copy_from_slice(&s);
                        }
                    }
                }
                _ => {}
            }
        }
        // Clip the image rectangle to the canvas.
        let x0 = im.x.min(cw);
        let y0 = im.y.min(ch);
        let vw = im.w.min(cw - x0);
        let vh = im.h.min(ch - y0);
        let disposal = im.gce.map_or(0, |g| g.disposal);
        match disposal {
            2 => {
                let fill = if trans.is_some() { TRANSPARENT } else { bg_color };
                self.prev = Some((2, x0, y0, vw, vh, fill));
            }
            3 => {
                self.saved = Some(self.canvas.clone());
                self.prev = Some((3, x0, y0, vw, vh, TRANSPARENT));
            }
            _ => {}
        }
        if im.w == 0 || im.h == 0 {
            return Ok(());
        }
        // De-chunk and decompress.
        let min_code = *im.data.first().ok_or_else(|| Error::invalid("gif: missing image data"))?;
        self.codes.clear();
        let mut p = 1;
        while let Some(&n) = im.data.get(p) {
            if n == 0 {
                break;
            }
            let end = (p + 1 + n as usize).min(im.data.len());
            self.codes.extend_from_slice(&im.data[p + 1..end]);
            p = end;
        }
        self.idx.clear();
        self.idx.resize(im.w * im.h, 0);
        let got = lzw_decode(min_code, &self.codes, &mut self.idx);
        if got < self.idx.len() {
            fffmpeg_core::flog::damage("gif", "LZW decode failed");
        }
        let rows_ok = if got == im.w * im.h { im.h } else { got / im.w };
        // Build the colour lookup (BGRA, transparent index has alpha 0).
        let table = im.lct.or(screen.gct).unwrap_or(&[]);
        let mut lut = [[0u8, 0, 0, 255]; 256];
        for (e, c) in lut.iter_mut().zip(table.chunks_exact(3)) {
            *e = [c[2], c[1], c[0], 255];
        }
        if let Some(t) = trans {
            lut[t as usize][3] = 0;
        }
        // Row order.
        let mut src_row = 0;
        let put_row = |canvas: &mut [u8], idx: &[u8], src_row: usize, y: usize| {
            if y >= vh || src_row >= rows_ok {
                return;
            }
            let src = &idx[src_row * im.w..src_row * im.w + vw];
            let dst = &mut canvas[((y0 + y) * cw + x0) * 4..((y0 + y) * cw + x0 + vw) * 4];
            for (d, &i) in dst.chunks_exact_mut(4).zip(src) {
                let c = lut[i as usize];
                if c[3] != 0 {
                    d.copy_from_slice(&c);
                }
            }
        };
        if im.interlace {
            for (start, step) in [(0, 8), (4, 8), (2, 4), (1, 2)] {
                let mut y = start;
                while y < im.h {
                    put_row(&mut self.canvas, &self.idx, src_row, y);
                    src_row += 1;
                    y += step;
                }
            }
        } else {
            for y in 0..im.h.min(vh) {
                put_row(&mut self.canvas, &self.idx, y, y);
            }
        }
        Ok(())
    }
}

impl Decoder for GifDecoder {
    fn send_packet(&mut self, p: &Packet) -> Result<()> {
        if p.data.is_empty() {
            return Ok(());
        }
        let (screen, pos) = parse_screen(&p.data)?;
        let blocks = parse_blocks(&p.data, pos);
        if blocks.images.is_empty() {
            return Err(Error::invalid("gif: packet without an image"));
        }
        let n = blocks.images.len();
        for (i, im) in blocks.images.iter().enumerate() {
            self.draw(&screen, im)?;
            let mut frame = VideoFrame::new(PixelFormat::Bgra, self.width, self.height);
            frame.planes[0].data.copy_from_slice(&self.canvas);
            stamp(&mut frame, p);
            frame.key = p.key;
            if n > 1 {
                // A whole animation in one packet: space the frames by their delays.
                let tb = if p.time_base.is_valid() { p.time_base } else { Rational::new(1, 100) };
                let delay = rescale(effective_delay(im.gce) as i64, Rational::new(1, 100), tb).max(1);
                let base = frame.pts.unwrap_or(0);
                let before: i64 = blocks.images[..i]
                    .iter()
                    .map(|im| rescale(effective_delay(im.gce) as i64, Rational::new(1, 100), tb).max(1))
                    .sum();
                frame.pts = Some(base + before);
                frame.duration = delay;
            }
            self.out.push_back(Frame::Video(frame));
        }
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
        self.first = true;
        self.prev = None;
        self.saved = None;
    }
}

pub(crate) fn make_decoder(_p: &CodecParameters, _o: &Options) -> Result<Box<dyn Decoder>> {
    Ok(Box::new(GifDecoder {
        width: 0,
        height: 0,
        canvas: Vec::new(),
        first: true,
        prev: None,
        saved: None,
        idx: Vec::new(),
        codes: Vec::new(),
        out: VecDeque::new(),
        eof: false,
    }))
}

/// Decode the first image of a GIF file (used by tests and single-image paths).
#[cfg(test)]
pub(crate) fn decode_all(data: &[u8]) -> Result<Vec<VideoFrame>> {
    let mut d = make_decoder(&CodecParameters::new(CodecId::Gif), &Options::new())?;
    d.send_packet(&Packet::new(0, data.to_vec()))?;
    let mut v = Vec::new();
    while let Ok(f) = d.receive_frame() {
        v.push(f.into_video()?);
    }
    Ok(v)
}

/// Frame delay in 1/100 s with the same defaults as ffmpeg (delays below 2 become 10).
pub(crate) fn effective_delay(g: Option<Gce>) -> u16 {
    match g {
        Some(g) if g.delay >= 2 => g.delay,
        _ => 10,
    }
}

// ---------------------------------------------------------------------------------
// Encoder
// ---------------------------------------------------------------------------------

/// What the encoder asks for, as ffmpeg's does: true colour is dithered to the fixed palette
/// of `bgr8` on its way here.
pub(crate) const PIX_FMTS: &[PixelFormat] =
    &[PixelFormat::Bgr8, PixelFormat::Rgb8, PixelFormat::Gray8, PixelFormat::Pal8];

/// What it takes. Pictures handed over in true colour get a palette of their own.
pub(crate) const ENC_FORMATS: &[PixelFormat] = &[
    PixelFormat::Bgr8,
    PixelFormat::Rgb8,
    PixelFormat::Rgb24,
    PixelFormat::Rgba,
    PixelFormat::Bgra,
    PixelFormat::Bgr24,
    PixelFormat::Pal8,
    PixelFormat::Gray8,
];

/// A picture waiting for the one after it: whether it must clear the canvas afterwards
/// (disposal 2) is only known once the next picture has been seen.
struct Held {
    /// The packet the picture becomes, still without its payload.
    packet: Packet,
    picture: Picture,
    /// The payload for the usual case (nothing to clear), already being encoded.
    guess: Option<Pending>,
}

/// Everything one picture's payload depends on. Pictures only refer to the *source*
/// pixels of their predecessor, never to its encoded form, so they can be encoded
/// concurrently.
#[derive(Clone)]
struct Picture {
    size: (usize, usize),
    cur: Arc<Vec<u32>>,
    /// Previous source picture, `None` when the canvas is cleared / unknown.
    prev: Option<Arc<Vec<u32>>>,
    /// The source frame, kept only for the fixed-palette formats.
    indexed: Option<Arc<VideoFrame>>,
    transparent: bool,
    clear_after: bool,
    dither: bool,
    colors: usize,
    flags: Flags,
}

/// `-gifflags`.
#[derive(Clone, Copy)]
struct Flags {
    /// Only the changed part of a picture is written.
    offsetting: bool,
    /// Unchanged pixels become transparent.
    transdiff: bool,
    /// `-global_palette`: the colours go in front of the file, not of the picture.
    global: bool,
}

/// The colours of a format with a fixed palette.
fn fixed_palette(f: PixelFormat) -> Option<[[u8; 3]; 256]> {
    fn level(v: usize, step: usize) -> u8 {
        (v * step) as u8
    }
    let color: fn(usize) -> [u8; 3] = match f {
        PixelFormat::Gray8 => |i| [i as u8; 3],
        PixelFormat::Bgr8 => |i| [level(i & 7, 36), level(i >> 3 & 7, 36), level(i >> 6, 85)],
        PixelFormat::Rgb8 => |i| [level(i >> 5, 36), level(i >> 2 & 7, 36), level(i & 3, 85)],
        _ => return None,
    };
    Some(std::array::from_fn(color))
}

/// A payload that is finished or still being encoded on the thread pool.
enum Pending {
    Ready(Vec<u8>),
    Waiting(mpsc::Receiver<Vec<u8>>),
}

impl Pending {
    fn poll(&mut self) -> bool {
        if let Pending::Waiting(rx) = self {
            match rx.try_recv() {
                Ok(data) => *self = Pending::Ready(data),
                Err(mpsc::TryRecvError::Empty) => return false,
                // the worker died: `wait` reports it
                Err(mpsc::TryRecvError::Disconnected) => {}
            }
        }
        true
    }
    fn wait(self) -> Result<Vec<u8>> {
        match self {
            Pending::Ready(data) => Ok(data),
            Pending::Waiting(rx) => rx.recv().map_err(|_| Error::invalid("gif: encoder worker failed")),
        }
    }
}

struct GifEncoder {
    params: CodecParameters,
    time_base: Rational,
    dither: bool,
    /// Largest palette of a true-colour picture (the transparent entry included).
    colors: usize,
    flags: Flags,
    /// `-gifimage`: every picture stands for itself.
    single: bool,
    /// Previous source picture, `None` when the canvas is cleared / unknown.
    prev: Option<Arc<Vec<u32>>>,
    size: (usize, usize),
    held: Option<Held>,
    /// Encode pictures on the rayon pool, at most `depth` at a time.
    parallel: bool,
    depth: usize,
    queue: VecDeque<(Pending, Packet)>,
    eof: bool,
    count: i64,
}

#[inline(always)]
fn pack(r: u8, g: u8, b: u8) -> u32 {
    u32::from_le_bytes([r, g, b, 255])
}

/// Resolve a frame to packed RGBA pixels (transparent pixels become 0).
fn resolve(f: &VideoFrame) -> Result<Vec<u32>> {
    let (w, h) = (f.width, f.height);
    let mut out = Vec::with_capacity(w * h);
    let p = &f.planes[0];
    let need = |bytes: usize| -> Result<()> {
        if p.stride < bytes || p.data.len() < p.stride * (h - 1) + bytes {
            return Err(Error::invalid("gif: frame buffer too small"));
        }
        Ok(())
    };
    if let Some(palette) = fixed_palette(f.format) {
        need(w)?;
        let lut = palette.map(|[r, g, b]| pack(r, g, b));
        for y in 0..h {
            out.extend(p.data[y * p.stride..][..w].iter().map(|&i| lut[i as usize]));
        }
        return Ok(out);
    }
    match f.format {
        PixelFormat::Rgb24 | PixelFormat::Bgr24 => {
            need(w * 3)?;
            let bgr = f.format == PixelFormat::Bgr24;
            for y in 0..h {
                let row = &p.data[y * p.stride..][..w * 3];
                if bgr {
                    out.extend(row.chunks_exact(3).map(|c| pack(c[2], c[1], c[0])));
                } else {
                    out.extend(row.chunks_exact(3).map(|c| pack(c[0], c[1], c[2])));
                }
            }
        }
        PixelFormat::Rgba | PixelFormat::Bgra => {
            need(w * 4)?;
            let bgr = f.format == PixelFormat::Bgra;
            for y in 0..h {
                let row = &p.data[y * p.stride..][..w * 4];
                out.extend(row.chunks_exact(4).map(|c| {
                    if c[3] < 128 {
                        0
                    } else if bgr {
                        pack(c[2], c[1], c[0])
                    } else {
                        pack(c[0], c[1], c[2])
                    }
                }));
            }
        }
        PixelFormat::Pal8 => {
            need(w)?;
            let pal = f.planes.get(1).map(|p| &p.data[..]).unwrap_or(&[]);
            if pal.len() < 1024 {
                return Err(Error::invalid("gif: pal8 frame without palette"));
            }
            let mut lut = [0u32; 256];
            for (e, c) in lut.iter_mut().zip(pal.chunks_exact(4)) {
                *e = if c[3] < 128 { 0 } else { pack(c[2], c[1], c[0]) };
            }
            for y in 0..h {
                out.extend(p.data[y * p.stride..][..w].iter().map(|&i| lut[i as usize]));
            }
        }
        other => return Err(Error::unsupported(format!("gif: cannot encode pixel format {other}"))),
    }
    Ok(out)
}

/// The result of palettising one frame region.
struct Paletted {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    idx: Vec<u8>,
    /// RGB triples.
    palette: Vec<u8>,
    trans: Option<u8>,
}

/// Fixed-palette sources (pal8 / gray): keep the indices, only remap for transparency.
fn palettise_indexed(
    f: &VideoFrame,
    cur: &[u32],
    changed: Option<&[bool]>,
    rect: (usize, usize, usize, usize),
    force_trans: bool,
) -> Paletted {
    let (x0, y0, w, h) = rect;
    let fw = f.width;
    let p = &f.planes[0];
    if let Some(palette) = fixed_palette(f.format) {
        // always the whole of it: no picture needs a table of its own
        let mut idx: Vec<u8> = (y0..y0 + h).flat_map(|y| &p.data[y * p.stride + x0..][..w]).copied().collect();
        // unchanged pixels take the first index that this part does not use, if there is one
        let mut trans = None;
        if let Some(changed) = changed {
            let mut used = [false; 256];
            idx.iter().for_each(|&v| used[v as usize] = true);
            trans = used.iter().position(|u| !u).map(|t| t as u8);
            if let Some(t) = trans {
                for (y, row) in (y0..).zip(idx.chunks_exact_mut(w)) {
                    let mask = &changed[y * fw + x0..][..w];
                    row.iter_mut().zip(mask).filter(|(_, c)| !**c).for_each(|(v, _)| *v = t);
                }
            }
        }
        return Paletted { x: x0, y: y0, w, h, idx, palette: palette.as_flattened().to_vec(), trans };
    }
    let mut palette = vec![0u8; 768];
    {
        for (c, e) in palette.chunks_exact_mut(3).zip(f.planes[1].data.chunks_exact(4)) {
            c.copy_from_slice(&[e[2], e[1], e[0]]);
        }
    }
    // Which indices are needed for visible, changed pixels?
    let mut used = [false; 256];
    let mut need_trans = force_trans;
    for y in y0..y0 + h {
        for x in x0..x0 + w {
            let i = y * fw + x;
            if cur[i] == 0 || changed.map_or(false, |c| !c[i]) {
                need_trans = true;
            } else {
                used[p.data[y * p.stride + x] as usize] = true;
            }
        }
    }
    let trans = if need_trans { (0..256).find(|&i| !used[i]).map(|i| i as u8) } else { None };
    let mut idx = Vec::with_capacity(w * h);
    for y in y0..y0 + h {
        for x in x0..x0 + w {
            let i = y * fw + x;
            let v = p.data[y * p.stride + x];
            idx.push(match trans {
                Some(t) if cur[i] == 0 || changed.map_or(false, |c| !c[i]) => t,
                _ => v,
            });
        }
    }
    let n = used.iter().rposition(|&u| u).unwrap_or(0).max(trans.unwrap_or(0) as usize) + 1;
    palette.truncate(n * 3);
    Paletted { x: x0, y: y0, w, h, idx, palette, trans }
}

/// True-colour sources: median-cut palette over the pixels that will be drawn.
fn palettise_rgb(
    fw: usize,
    cur: &[u32],
    changed: Option<&[bool]>,
    rect: (usize, usize, usize, usize),
    force_trans: bool,
    dither: bool,
    colors: usize,
) -> Paletted {
    let (x0, y0, w, h) = rect;
    // The pixels that will be drawn, in raster order.
    let mut samples: Vec<u32> = Vec::with_capacity(w * h);
    for y in y0..y0 + h {
        let row = &cur[y * fw + x0..][..w];
        match changed {
            None => samples.extend(row.iter().copied().filter(|&c| c != 0)),
            Some(m) => {
                let m = &m[y * fw + x0..][..w];
                samples.extend(row.iter().zip(m).filter(|&(&c, &m)| c != 0 && m).map(|(&c, _)| c));
            }
        }
    }
    let need_trans = force_trans || samples.len() != w * h;
    let max_colors = if need_trans { colors.min(255) } else { colors };
    let mut q = Quantizer::build_packed(&samples, max_colors);
    let trans = need_trans.then_some(q.palette.len() as u8);
    let mut idx = vec![trans.unwrap_or(0); w * h];
    if dither && q.palette.len() > 2 {
        let at = |k: usize| (y0 + k / w) * fw + x0 + k % w;
        let get = |k: usize| {
            let i = at(k);
            (cur[i] != 0 && changed.map_or(true, |c| c[i])).then(|| {
                let c = cur[i].to_le_bytes();
                [c[0], c[1], c[2]]
            })
        };
        q.dither(w, h, get, |k, v| idx[k] = v);
    } else if samples.len() == w * h {
        for (o, &c) in idx.iter_mut().zip(&samples) {
            *o = q.map_sample(c);
        }
    } else {
        for (y, out) in (y0..y0 + h).zip(idx.chunks_exact_mut(w)) {
            let row = &cur[y * fw + x0..][..w];
            let mask = changed.map(|m| &m[y * fw + x0..][..w]);
            for (x, (o, &c)) in out.iter_mut().zip(row).enumerate() {
                if c != 0 && mask.map_or(true, |m| m[x]) {
                    *o = q.map_sample(c);
                }
            }
        }
    }
    let mut palette: Vec<u8> = q.palette.iter().flatten().copied().collect();
    if need_trans {
        palette.extend_from_slice(&[0, 0, 0]);
    }
    Paletted { x: x0, y: y0, w, h, idx, palette, trans }
}

/// Encode one picture into its packet payload.
fn encode_picture(p: &Picture) -> Vec<u8> {
    let (w, h) = p.size;
    let cur = &p.cur[..];
    // Frame differencing against the previous picture (only on a known, opaque canvas).
    let mut rect = (0, 0, w, h);
    let mut changed: Option<Vec<bool>> = None;
    if let (Some(prev), false) = (&p.prev, p.transparent) {
        let mask: Vec<bool> = cur.iter().zip(prev.iter()).map(|(a, b)| a != b).collect();
        let mut x_min = w;
        let mut x_max = 0;
        let mut y_min = h;
        let mut y_max = 0;
        for (y, row) in mask.chunks_exact(w).enumerate() {
            if let Some(first) = row.iter().position(|&c| c) {
                let last = row.iter().rposition(|&c| c).unwrap_or(first);
                x_min = x_min.min(first);
                x_max = x_max.max(last);
                y_min = y_min.min(y);
                y_max = y;
            }
        }
        if p.clear_after {
            // the whole canvas is wiped after this picture: it must cover all of it
        } else if !p.flags.offsetting {
            // the whole picture
        } else if x_min > x_max {
            // nothing changed: a single pixel keeps the timing
            rect = (w - 1, h - 1, 1, 1);
        } else {
            rect = (x_min, y_min, x_max - x_min + 1, y_max - y_min + 1);
        }
        changed = p.flags.transdiff.then_some(mask);
    }
    // Decoders clear to "transparent" only when the disposed picture declares a
    // transparent index (otherwise to the background colour), so force one.
    let pal = match &p.indexed {
        Some(f) => palettise_indexed(f, cur, changed.as_deref(), rect, p.clear_after),
        None => palettise_rgb(w, cur, changed.as_deref(), rect, p.clear_after, p.dither, p.colors),
    };
    let disposal = if p.transparent || p.clear_after { 2 } else { 1 };
    let ncol = pal.palette.len() / 3;
    let mut bits = 1u8;
    while (1usize << bits) < ncol {
        bits += 1;
    }
    let mut data = Vec::with_capacity(pal.idx.len() / 2 + 16);
    lzw_encode(bits.max(2), &pal.idx, &mut data);
    let fixed = p.indexed.as_ref().is_some_and(|f| f.format != PixelFormat::Pal8);
    let screen = Screen {
        width: w,
        height: h,
        bg: if fixed { 31 } else { pal.trans.unwrap_or(31) },
        aspect: 0,
        gct: p.flags.global.then_some(&pal.palette[..]),
    };
    let image = Image {
        gce: Some(Gce { disposal, delay: 0, trans: pal.trans }),
        x: pal.x,
        y: pal.y,
        w: pal.w,
        h: pal.h,
        interlace: false,
        lct: (!p.flags.global).then_some(&pal.palette[..]),
        data: &data,
    };
    build_packet(&screen, &image)
}

impl GifEncoder {
    /// Start encoding a picture on the pool.
    fn spawn(picture: Picture) -> Pending {
        let (tx, rx) = mpsc::sync_channel(1);
        rayon::spawn(move || {
            // the receiver is gone when the result is no longer wanted
            let _ = tx.send(encode_picture(&picture));
        });
        Pending::Waiting(rx)
    }

    /// Queue the held picture: its dependencies are all known now.
    fn emit(&mut self, held: Held, clear_after: bool) {
        let Held { packet, mut picture, guess } = held;
        let pending = match guess {
            Some(job) if !clear_after => job,
            _ => {
                picture.clear_after = clear_after;
                if self.parallel {
                    Self::spawn(picture)
                } else {
                    Pending::Ready(encode_picture(&picture))
                }
            }
        };
        self.queue.push_back((pending, packet));
    }
}

impl Encoder for GifEncoder {
    fn params(&self) -> &CodecParameters {
        &self.params
    }
    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        let Frame::Video(v) = frame else {
            return Err(Error::invalid("gif: need video frames"));
        };
        let mut tmp = None;
        let v = conform(v, ENC_FORMATS, &mut tmp)?;
        if v.width > 65535 || v.height > 65535 {
            return Err(Error::invalid("gif: picture larger than 65535 pixels"));
        }
        let cur = resolve(v)?;
        // A picture with holes must not show the previous one through them.
        let opaque = matches!(v.format, PixelFormat::Rgb24 | PixelFormat::Bgr24) || fixed_palette(v.format).is_some();
        let transparent = !opaque && cur.iter().any(|&c| c == 0);
        if let Some(prev) = self.held.take() {
            self.emit(prev, transparent);
        }
        let mut packet = packet_for(v, Vec::new(), self.time_base, self.params.frame_rate, &mut self.count);
        let size = (v.width, v.height);
        if self.size != size {
            self.prev = None;
            self.size = size;
        }
        let cur = Arc::new(cur);
        let prev = self.prev.take();
        packet.key = prev.is_none();
        self.prev = if transparent || self.single { None } else { Some(cur.clone()) };
        let indexed = (v.format == PixelFormat::Pal8 || fixed_palette(v.format).is_some()).then(|| Arc::new(v.clone()));
        let picture = Picture {
            size,
            cur,
            prev,
            indexed,
            transparent,
            clear_after: false,
            dither: self.dither,
            colors: self.colors,
            flags: self.flags,
        };
        // Nearly every picture is followed by an opaque one: start on that assumption
        // instead of waiting for the next picture (or the end of the stream).
        let guess = self.parallel.then(|| Self::spawn(picture.clone()));
        self.held = Some(Held { packet, picture, guess });
        Ok(())
    }
    fn receive_packet(&mut self) -> Result<Packet> {
        let full = self.queue.len() >= self.depth;
        let ready = match self.queue.front_mut() {
            None => return Err(if self.eof { Error::Eof } else { Error::Again }),
            // Wait for the oldest picture only when nothing else can be done.
            Some((job, _)) => self.eof || full || job.poll(),
        };
        if !ready {
            return Err(Error::Again);
        }
        let (job, mut packet) = self.queue.pop_front().ok_or(Error::Again)?;
        packet.data = job.wait()?;
        Ok(packet)
    }
    fn flush(&mut self) -> Result<()> {
        if let Some(held) = self.held.take() {
            self.emit(held, false);
        }
        self.eof = true;
        Ok(())
    }
}

pub(crate) fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    let dither = match cfg.options.get("dither").map(|s| s.trim().to_ascii_lowercase()) {
        None => false,
        Some(s) => match s.as_str() {
            "none" | "0" | "false" | "off" | "no" => false,
            "floyd_steinberg" | "fs" | "1" | "true" | "on" | "yes" => true,
            other => return Err(Error::arg(format!("gif: unknown dither mode '{other}' (none, floyd_steinberg)"))),
        },
    };
    // Fewer colours give smaller files: every picture gets its own palette of this size.
    let colors = match cfg.options.get_parsed::<usize>("colors")? {
        None => 256,
        Some(n) if (2..=256).contains(&n) => n,
        Some(n) => return Err(Error::arg(format!("gif: colors must be between 2 and 256, not {n}"))),
    };
    // (`+a-b` changes the default of both, a plain list replaces it)
    let (mut offsetting, mut transdiff) = (true, true);
    if let Some(text) = cfg.options.get("gifflags") {
        let text = text.trim();
        if !text.starts_with(['+', '-']) {
            (offsetting, transdiff) = (false, false);
        }
        let mut on = true;
        for part in text.split_inclusive(['+', '-']) {
            let name = part.trim_end_matches(['+', '-']);
            match name {
                "" | "0" => {}
                "offsetting" => offsetting = on,
                "transdiff" => transdiff = on,
                _ => return Err(Error::arg(format!("gif: unknown flag '{name}' in -gifflags"))),
            }
            on = !part.ends_with('-');
        }
    }
    // Pictures are encoded on the shared pool unless one thread was asked for or this
    // already is a pool thread (waiting for the pool from inside it could starve it).
    let threads = match cfg.options.get_parsed::<usize>("threads")? {
        Some(n) if n > 0 => n.min(rayon::current_num_threads()),
        _ => rayon::current_num_threads(),
    };
    let parallel = threads > 1 && rayon::current_thread_index().is_none();
    Ok(Box::new(GifEncoder {
        params: encoder_params(CodecId::Gif, cfg, ENC_FORMATS),
        time_base: cfg.time_base,
        dither,
        colors,
        flags: Flags { offsetting, transdiff, global: cfg.options.get_bool("global_palette", true) },
        single: cfg.options.get_bool("gifimage", false),
        prev: None,
        size: (0, 0),
        held: None,
        parallel,
        depth: if parallel { 2 * threads } else { 1 },
        queue: VecDeque::new(),
        eof: false,
        count: 0,
    }))
}

// ---------------------------------------------------------------------------------
// Demuxer
// ---------------------------------------------------------------------------------

struct FrameRef {
    gce: Option<Gce>,
    /// Byte range of the image descriptor (+ local table + data) in the file.
    start: usize,
    end: usize,
    pts: i64,
    delay: i64,
    key: bool,
}

struct GifDemuxer {
    data: Vec<u8>,
    /// Header + logical screen descriptor + global colour table.
    head_len: usize,
    frames: Vec<FrameRef>,
    next: usize,
    streams: Vec<Stream>,
    metadata: Metadata,
    /// Passes over the file still to come after the current one (`None`: without end).
    /// Only `-ignore_loop 0` plays the animation as often as the file asks.
    replays: Option<u64>,
    /// Timestamp of the first frame of the current pass, and the length of a pass.
    pass_start: i64,
    pass_len: i64,
}

pub(crate) fn probe(p: &ProbeData) -> u32 {
    if is_gif(p.buf) && p.buf.len() >= 13 {
        100
    } else {
        0
    }
}

pub(crate) fn open(mut input: Input, opts: &Options) -> Result<Box<dyn Demuxer>> {
    let data = input.read_to_end()?;
    let (screen, head_len) = parse_screen(&data)?;
    let blocks = parse_blocks(&data, head_len);
    let base = data.as_ptr() as usize;
    let mut frames = Vec::with_capacity(blocks.images.len());
    let mut pts = 0i64;
    let mut max_w = screen.width;
    let mut max_h = screen.height;
    for (i, im) in blocks.images.iter().enumerate() {
        let delay = effective_delay(im.gce) as i64;
        // Offset of the image separator: 10 bytes of descriptor (+ table) precede the data.
        let data_off = im.data.as_ptr() as usize - base;
        let start = data_off - 10 - im.lct.map_or(0, |t| t.len());
        let full = im.x == 0 && im.y == 0 && im.w >= screen.width && im.h >= screen.height;
        let key = i == 0 || (full && im.gce.map_or(true, |g| g.trans.is_none()));
        frames.push(FrameRef { gce: im.gce, start, end: data_off + im.data.len(), pts, delay, key });
        pts += delay;
        max_w = max_w.max(im.x + im.w);
        max_h = max_h.max(im.y + im.h);
    }
    if frames.is_empty() {
        return Err(Error::invalid("gif: no images"));
    }
    let (w, h) = if screen.width > 0 && screen.height > 0 { (screen.width, screen.height) } else { (max_w, max_h) };
    check_dims(w, h)?;
    let mut params = CodecParameters::video(CodecId::Gif, w, h, PixelFormat::Bgra);
    // 0 = no aspect ratio given (unknown, as ffmpeg reports it).
    params.sar =
        if screen.aspect != 0 { Rational::new(screen.aspect as i64 + 15, 64).reduced() } else { Rational::new(0, 1) };
    let n = frames.len() as i64;
    params.frame_rate = if frames.iter().all(|f| f.delay == frames[0].delay) {
        Rational::new(100, frames[0].delay).reduced()
    } else {
        Rational::new(100 * n, pts.max(1)).reduced()
    };
    let mut st = Stream::new(0, params, Rational::new(1, 100));
    st.start_time = Some(0);
    st.duration = Some(pts);
    st.nb_frames = Some(frames.len() as u64);
    // The loop count of the file is not a tag (ffmpeg shows none); it decides how
    // often the frames are read when the loop is not ignored: 0 is for ever.
    let replays = if opts.get_bool("ignore_loop", true) {
        Some(0)
    } else {
        match blocks.loop_count {
            Some(0) => None,
            Some(n) => Some(u64::from(n).saturating_sub(1)),
            None => Some(0),
        }
    };
    drop(blocks);
    Ok(Box::new(GifDemuxer {
        data,
        head_len,
        frames,
        next: 0,
        streams: vec![st],
        metadata: Metadata::new(),
        replays,
        pass_start: 0,
        pass_len: pts,
    }))
}

impl Demuxer for GifDemuxer {
    fn streams(&self) -> &[Stream] {
        &self.streams
    }
    fn metadata(&self) -> &Metadata {
        &self.metadata
    }
    fn read_packet(&mut self) -> Result<Packet> {
        if self.next >= self.frames.len() && self.pass_len > 0 {
            match &mut self.replays {
                Some(0) => {}
                Some(n) => {
                    *n -= 1;
                    self.next = 0;
                    self.pass_start += self.pass_len;
                }
                None => {
                    self.next = 0;
                    self.pass_start += self.pass_len;
                }
            }
        }
        let Some(f) = self.frames.get(self.next) else {
            return Err(Error::Eof);
        };
        self.next += 1;
        let pts = self.pass_start + f.pts;
        let body = &self.data[f.start..f.end];
        let mut out = Vec::with_capacity(self.head_len + body.len() + 16);
        out.extend_from_slice(&self.data[..self.head_len]);
        if let Some(g) = &f.gce {
            put_gce(&mut out, g);
        }
        out.extend_from_slice(body);
        if !skip_terminated(&body[10 + if body[9] & 0x80 != 0 { 3 << ((body[9] & 7) + 1) } else { 0 }..]) {
            out.push(0);
        }
        out.push(0x3B);
        Ok(Packet {
            stream_index: 0,
            data: out,
            pts: Some(pts),
            dts: Some(pts),
            duration: f.delay,
            time_base: Rational::new(1, 100),
            key: f.key,
            pos: Some(f.start as u64),
            ..Default::default()
        })
    }
    fn seek(&mut self, ts_us: i64) -> Result<()> {
        let target = rescale(ts_us, Rational::MICROS, Rational::new(1, 100));
        let mut best = 0;
        for (i, f) in self.frames.iter().enumerate() {
            if f.pts > target {
                break;
            }
            if f.key {
                best = i;
            }
        }
        self.next = best;
        self.pass_start = 0;
        Ok(())
    }
}

// ---------------------------------------------------------------------------------
// Muxer
// ---------------------------------------------------------------------------------

struct GifMuxer {
    out: Output,
    loop_count: i32,
    final_delay: Option<u16>,
    header_written: bool,
    /// Global colour table of the file.
    gct: Option<Vec<u8>>,
    /// The packet waiting for its successor (its delay depends on the next pts).
    pending: Option<(Vec<u8>, Option<i64>, i64)>,
    last_delay: u16,
    stream_size: (usize, usize),
    /// Pixel aspect ratio byte of the logical screen descriptor (0 = not given).
    aspect: u8,
}

pub(crate) fn create(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    let loop_count = opts.get_parsed::<i32>("loop")?.unwrap_or(0);
    if !(-1..=65535).contains(&loop_count) {
        return Err(Error::arg("gif: loop must be -1..65535"));
    }
    let final_delay = opts.get_parsed::<i32>("final_delay")?.filter(|&d| d >= 0).map(|d| d.min(65535) as u16);
    Ok(Box::new(GifMuxer {
        out,
        loop_count,
        final_delay,
        header_written: false,
        gct: None,
        pending: None,
        last_delay: 0,
        stream_size: (0, 0),
        aspect: 0,
    }))
}

impl GifMuxer {
    fn write_frame(&mut self, data: &[u8], delay: u16) -> Result<()> {
        let (screen, pos) = parse_screen(data)?;
        let blocks = parse_blocks(data, pos);
        if blocks.images.is_empty() {
            return Err(Error::invalid("gif muxer: packet without an image"));
        }
        let mut buf = Vec::with_capacity(data.len() + 64);
        if !self.header_written {
            let (w, h) = if screen.width > 0 { (screen.width, screen.height) } else { self.stream_size };
            // The first packet's global table becomes the file's global table.
            self.gct = screen.gct.map(|t| t.to_vec());
            put_screen(&mut buf, w, h, screen.bg, self.aspect, screen.gct);
            if self.loop_count >= 0 {
                buf.extend_from_slice(&[0x21, 0xFF, 11]);
                buf.extend_from_slice(b"NETSCAPE2.0");
                buf.extend_from_slice(&[3, 1]);
                buf.extend_from_slice(&(self.loop_count as u16).to_le_bytes());
                buf.push(0);
            }
            self.header_written = true;
        }
        let single = blocks.images.len() == 1;
        for im in &blocks.images {
            let mut gce = im.gce.unwrap_or_default();
            if single {
                gce.delay = delay;
            }
            put_gce(&mut buf, &gce);
            // Use a local table whenever the packet's palette is not the file's global one.
            let lct = match (im.lct, screen.gct) {
                (Some(l), _) => Some(l),
                (None, Some(g)) if self.gct.as_deref() != Some(g) => Some(g),
                _ => None,
            };
            put_image(&mut buf, im, lct);
        }
        self.out.write(&buf)
    }
}

impl Muxer for GifMuxer {
    fn write_header(&mut self, streams: &[Stream], _metadata: &Metadata) -> Result<()> {
        let video: Vec<&Stream> = streams.iter().filter(|s| s.params.is_video()).collect();
        if video.len() != 1 || streams.len() != 1 {
            return Err(Error::arg("gif muxer: exactly one video stream is required"));
        }
        if video[0].params.codec_id != CodecId::Gif {
            return Err(Error::arg(format!(
                "gif muxer: codec '{}' is not supported, use gif",
                video[0].params.codec_id
            )));
        }
        self.stream_size = (video[0].params.width, video[0].params.height);
        self.aspect = aspect_byte(video[0].params.sar);
        Ok(())
    }
    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        if packet.data.is_empty() {
            return Ok(());
        }
        let tb = Rational::new(1, 100);
        let from = if packet.time_base.is_valid() { packet.time_base } else { tb };
        let pts = packet.pts_or_dts().map(|t| rescale(t, from, tb));
        let dur = rescale(packet.duration, from, tb);
        if let Some((data, ppts, pdur)) = self.pending.take() {
            let delay = match (ppts, pts) {
                (Some(a), Some(b)) if b > a => b - a,
                _ => pdur,
            }
            .clamp(0, 65535) as u16;
            self.last_delay = delay;
            self.write_frame(&data, delay)?;
        }
        self.pending = Some((packet.data.clone(), pts, dur));
        Ok(())
    }
    fn write_trailer(&mut self) -> Result<()> {
        if let Some((data, _, pdur)) = self.pending.take() {
            let delay = match self.final_delay {
                Some(d) => d,
                None if pdur > 0 => pdur.clamp(0, 65535) as u16,
                None => self.last_delay,
            };
            self.write_frame(&data, delay)?;
        }
        if !self.header_written {
            return Err(Error::invalid("gif muxer: no frames written"));
        }
        self.out.write(&[0x3B])?;
        self.out.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aspect_byte_like_ffmpeg() {
        assert_eq!(aspect_byte(Rational::new(1, 1)), 0x31);
        assert_eq!(aspect_byte(Rational::new(0, 1)), 0);
        assert_eq!(aspect_byte(Rational::new(4, 3)), 70);
        assert_eq!(aspect_byte(Rational::new(1, 8)), 0);
        assert_eq!(aspect_byte(Rational::new(100, 1)), 0);
    }
    use crate::testutil::*;

    #[test]
    fn lzw_roundtrip() {
        for (bits, n) in [(2u8, 1usize), (2, 100), (4, 5000), (8, 1), (8, 70_000), (8, 300_000), (5, 12345)] {
            let mask = ((1u16 << bits) - 1) as u8;
            // mix of runs and noise so the table fills and resets
            let px: Vec<u8> = (0..n).map(|i| (((i / 7) ^ (i * i >> 5) ^ (i >> 9)) as u8) & mask).collect();
            let mut enc = Vec::new();
            lzw_encode(bits, &px, &mut enc);
            let mut codes = Vec::new();
            let mut p = 1;
            while enc[p] != 0 {
                let l = enc[p] as usize;
                codes.extend_from_slice(&enc[p + 1..p + 1 + l]);
                p += 1 + l;
            }
            assert_eq!(p + 1, enc.len());
            let mut out = vec![0u8; n];
            assert_eq!(lzw_decode(enc[0], &codes, &mut out), n, "bits {bits} n {n}");
            assert_eq!(out, px);
        }
        // constant data exercises the KwKwK case
        let px = vec![3u8; 10_000];
        let mut enc = Vec::new();
        lzw_encode(2, &px, &mut enc);
        assert!(enc.len() < 400);
    }

    /// ffmpeg's `-gifimage` writes no picture as a difference, `-global_palette 0` gives each
    /// a table of its own.
    #[test]
    fn single_images_and_local_palettes() {
        let frames: Vec<VideoFrame> = (0..3)
            .map(|n| {
                let mut f = VideoFrame::new(PixelFormat::Bgr8, 16, 16);
                f.planes[0].data[n] = 7;
                f
            })
            .collect();
        for (opts, whole, local) in [
            (&[][..], false, false),
            (&[("gifimage", "1")][..], true, false),
            (&[("global_palette", "0")][..], false, true),
        ] {
            for (n, p) in encode_frames(&frames, opts).iter().enumerate() {
                let (screen, pos) = parse_screen(&p.data).unwrap();
                let blocks = parse_blocks(&p.data, pos);
                let im = &blocks.images[0];
                assert_eq!((im.w, im.h) == (16, 16), whole || n == 0, "{opts:?} {n}");
                assert_eq!((im.lct.is_some(), screen.gct.is_none()), (local, local), "{opts:?} {n}");
                assert_eq!(p.key, whole || n == 0);
            }
        }
    }

    #[test]
    fn lzw_garbage_is_safe() {
        let mut out = vec![0u8; 1000];
        for seed in 0..200u32 {
            let d: Vec<u8> = (0..300u32).map(|i| (i.wrapping_mul(seed * 2 + 1) >> 3) as u8).collect();
            for min in 0..=12 {
                let n = lzw_decode(min, &d, &mut out);
                assert!(n <= out.len());
            }
        }
    }

    fn encode_frames(frames: &[VideoFrame], opts: &[(&str, &str)]) -> Vec<Packet> {
        let mut cfg = EncoderConfig::new(
            CodecParameters::video(CodecId::Gif, frames[0].width, frames[0].height, frames[0].format),
            Rational::new(1, 100),
        );
        for (k, v) in opts {
            cfg.options.set(*k, *v);
        }
        let mut e = make_encoder(&cfg).unwrap();
        let mut out = Vec::new();
        for (i, f) in frames.iter().enumerate() {
            let mut f = f.clone();
            f.pts = Some(i as i64 * 7);
            f.duration = 7;
            f.time_base = Rational::new(1, 100);
            e.send_frame(&Frame::Video(f)).unwrap();
            while let Ok(p) = e.receive_packet() {
                out.push(p);
            }
        }
        e.flush().unwrap();
        while let Ok(p) = e.receive_packet() {
            out.push(p);
        }
        out
    }

    fn mux(packets: &[Packet], w: usize, h: usize) -> Vec<u8> {
        let mut m = GifMuxer {
            out: Output::memory(),
            loop_count: 0,
            final_delay: None,
            header_written: false,
            gct: None,
            pending: None,
            last_delay: 0,
            stream_size: (w, h),
            aspect: 0,
        };
        for p in packets {
            m.write_packet(p).unwrap();
        }
        m.write_trailer().unwrap();
        m.out.into_memory().unwrap()
    }

    fn demux_decode(file: &[u8]) -> (Vec<Packet>, Vec<VideoFrame>) {
        let mut d = open(Input::from_memory(file.to_vec(), "t.gif"), &Options::new()).unwrap();
        let mut dec = make_decoder(&d.streams()[0].params, &Options::new()).unwrap();
        let mut pk = Vec::new();
        let mut fr = Vec::new();
        while let Ok(p) = d.read_packet() {
            dec.send_packet(&p).unwrap();
            while let Ok(f) = dec.receive_frame() {
                fr.push(f.into_video().unwrap());
            }
            pk.push(p);
        }
        (pk, fr)
    }

    /// A small animation with few colours so quantisation is lossless.
    fn anim(n: usize, w: usize, h: usize, alpha: bool) -> Vec<VideoFrame> {
        (0..n)
            .map(|t| {
                let mut f = VideoFrame::new(if alpha { PixelFormat::Rgba } else { PixelFormat::Rgb24 }, w, h);
                let bpp = if alpha { 4 } else { 3 };
                for y in 0..h {
                    for x in 0..w {
                        let o = (y * w + x) * bpp;
                        let inside = x >= 5 + t * 3 && x < 20 + t * 3 && y >= 4 + t && y < 16 + t;
                        let c: [u8; 3] = if inside {
                            [250, 40 + (t as u8) * 20, 10]
                        } else {
                            [(x / 8 * 30) as u8, (y / 8 * 40) as u8, 128]
                        };
                        f.planes[0].data[o..o + 3].copy_from_slice(&c);
                        if alpha {
                            f.planes[0].data[o + 3] = if !inside && (x + y) % 11 == 0 { 0 } else { 255 };
                        }
                    }
                }
                f
            })
            .collect()
    }

    fn as_bgra(f: &VideoFrame) -> Vec<u8> {
        fffmpeg_core::pixconv::convert(f, PixelFormat::Bgra).unwrap().to_packed_bytes()
    }

    #[test]
    fn encode_mux_demux_decode() {
        let frames = anim(6, 64, 40, false);
        let packets = encode_frames(&frames, &[]);
        assert_eq!(packets.len(), 6);
        assert!(packets[0].key && !packets[1].key);
        // differencing makes later frames much smaller
        assert!(packets[1].data.len() * 2 < packets[0].data.len());
        let file = mux(&packets, 64, 40);
        let (pk, fr) = demux_decode(&file);
        assert_eq!(fr.len(), 6);
        for (i, (f, src)) in fr.iter().zip(&frames).enumerate() {
            assert_bytes!(f.to_packed_bytes(), as_bgra(src), "frame {i}");
            assert_eq!(pk[i].pts, Some(i as i64 * 7));
            assert_eq!(pk[i].duration, 7);
        }
        // stream copy: demuxed packets muxed again decode identically
        let file2 = mux(&pk, 64, 40);
        let (_, fr2) = demux_decode(&file2);
        assert_eq!(fr2.len(), 6);
        for (a, b) in fr.iter().zip(&fr2) {
            assert_bytes!(a.to_packed_bytes(), b.to_packed_bytes());
        }
    }

    #[test]
    fn transparency_and_identical_frames() {
        let frames = anim(4, 48, 32, true);
        let packets = encode_frames(&frames, &[]);
        let file = mux(&packets, 48, 32);
        let (_, fr) = demux_decode(&file);
        for (f, src) in fr.iter().zip(&frames) {
            let mut want = as_bgra(src);
            for px in want.chunks_exact_mut(4) {
                if px[3] == 0 {
                    px.copy_from_slice(&TRANSPARENT);
                }
            }
            assert_bytes!(f.to_packed_bytes(), want);
        }
        // identical consecutive frames collapse to a 1x1 update
        let f = anim(1, 64, 40, false).remove(0);
        let packets = encode_frames(&[f.clone(), f.clone(), f.clone()], &[]);
        assert!(packets[1].data.len() < 64, "{}", packets[1].data.len());
        let (_, fr) = demux_decode(&mux(&packets, 64, 40));
        assert_eq!(fr.len(), 3);
        assert_bytes!(fr[2].to_packed_bytes(), as_bgra(&f));
    }

    #[test]
    fn photographic_content_quantises_well() {
        for dither in ["none", "floyd_steinberg"] {
            let f = test_frame(PixelFormat::Rgb24, 160, 120);
            let packets = encode_frames(std::slice::from_ref(&f), &[("dither", dither)]);
            let (_, fr) = demux_decode(&mux(&packets, 160, 120));
            let got = fr[0].to_packed_bytes();
            let want = as_bgra(&f);
            let mse: f64 =
                got.iter().zip(&want).map(|(a, b)| (*a as f64 - *b as f64).powi(2)).sum::<f64>() / got.len() as f64;
            assert!(mse < 200.0, "{dither}: mse {mse}");
        }
    }

    #[test]
    fn colors_option_limits_the_palette() {
        let f = test_frame(PixelFormat::Rgb24, 160, 120);
        let full = encode_frames(std::slice::from_ref(&f), &[]);
        let small = encode_frames(std::slice::from_ref(&f), &[("colors", "16")]);
        assert!(small[0].data.len() < full[0].data.len());
        // logical screen descriptor: the low three bits give the global table size
        assert_eq!(full[0].data[10] & 7, 7);
        assert_eq!(small[0].data[10] & 7, 3);
        let (_, fr) = demux_decode(&mux(&small, 160, 120));
        assert_eq!((fr[0].width, fr[0].height), (160, 120));
        let mut cfg =
            EncoderConfig::new(CodecParameters::video(CodecId::Gif, 8, 8, PixelFormat::Rgb24), Rational::new(1, 100));
        cfg.options.set("colors", "1");
        assert!(make_encoder(&cfg).is_err());
    }

    /// Pictures encoded concurrently give exactly the packets of the serial encoder.
    #[test]
    fn frame_threads_do_not_change_the_output() {
        let mut photo: Vec<VideoFrame> = Vec::new();
        for t in 0..24usize {
            let mut f = test_frame(PixelFormat::Rgb24, 96, 64);
            // a moving block over a still picture, and now and then an unchanged picture
            if t % 5 != 4 {
                for y in 8..24 {
                    let o = (y * 96 + 4 + t * 3) * 3;
                    f.planes[0].data[o..o + 36].fill((t * 10) as u8);
                }
            }
            photo.push(f);
        }
        for (frames, dither) in [(photo, "none"), (anim(9, 48, 32, true), "none"), (anim(9, 48, 32, false), "fs")] {
            let serial = encode_frames(&frames, &[("threads", "1"), ("dither", dither)]);
            let pooled = encode_frames(&frames, &[("dither", dither)]);
            assert_eq!(serial.len(), frames.len());
            assert_eq!(serial.len(), pooled.len());
            for (a, b) in serial.iter().zip(&pooled) {
                assert_eq!((a.pts, a.duration, a.key), (b.pts, b.duration, b.key));
                assert!(a.data == b.data, "payload differs at pts {:?}", a.pts);
            }
        }
    }

    #[test]
    fn pal8_and_gray_input() {
        for fmt in [PixelFormat::Pal8, PixelFormat::Gray8] {
            let a = test_frame(fmt, 50, 30);
            let mut b = a.clone();
            for v in b.planes[0].data[200..260].iter_mut() {
                *v = v.wrapping_add(13);
            }
            let packets = encode_frames(&[a.clone(), b.clone()], &[]);
            let (_, fr) = demux_decode(&mux(&packets, 50, 30));
            for (f, src) in fr.iter().zip([&a, &b]) {
                let mut want = as_bgra(src);
                for px in want.chunks_exact_mut(4) {
                    if px[3] < 128 {
                        px.copy_from_slice(&TRANSPARENT);
                    } else {
                        px[3] = 255;
                    }
                }
                assert_bytes!(f.to_packed_bytes(), want, "{fmt}");
            }
        }
    }

    #[test]
    fn garbage_is_safe() {
        let frames = anim(3, 40, 30, false);
        let file = mux(&encode_frames(&frames, &[]), 40, 30);
        for n in 0..file.len() {
            if let Ok(mut d) = open(Input::from_memory(file[..n].to_vec(), "t.gif"), &Options::new()) {
                let mut dec = make_decoder(&d.streams()[0].params, &Options::new()).unwrap();
                while let Ok(p) = d.read_packet() {
                    let _ = dec.send_packet(&p);
                }
            }
        }
        for i in (0..file.len()).step_by(3) {
            let mut bad = file.clone();
            bad[i] = bad[i].wrapping_mul(31).wrapping_add(77);
            let _ = decode_all(&bad);
        }
    }

    #[test]
    fn ffmpeg_reads_our_gif() {
        let Some(dir) = TempDir::new("gif_enc") else { return };
        for alpha in [false, true] {
            let frames = anim(5, 64, 40, alpha);
            let file = mux(&encode_frames(&frames, &[]), 64, 40);
            let path = dir.file(&format!("ours_{alpha}.gif"));
            std::fs::write(&path, &file).unwrap();
            let raw = ffmpeg_decode_all(&path, "bgra").expect("ffmpeg failed on our gif");
            let (_, ours) = demux_decode(&file);
            let mut want = Vec::new();
            for f in &ours {
                want.extend_from_slice(&f.to_packed_bytes());
            }
            assert_eq!(raw.len(), want.len(), "alpha {alpha}");
            assert_bytes!(raw, want, "alpha {alpha}: ffmpeg decodes our gif differently");
            // timing: 5 frames of 7/100 s
            let info = ffprobe_field(&path, "stream=nb_read_frames,avg_frame_rate");
            assert!(info.contains('5'), "{info}");
        }
    }

    #[test]
    fn we_read_ffmpeg_gif() {
        let Some(dir) = TempDir::new("gif_dec") else { return };
        let cases: [(&str, &[&str]); 3] = [
            ("plain", &["-f", "lavfi", "-i", "testsrc2=s=160x120:r=10", "-frames:v", "8"]),
            (
                "pal",
                &[
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc=s=128x96:r=5:d=1.2",
                    "-frames:v",
                    "6",
                    "-vf",
                    "split[a][b];[a]palettegen[p];[b][p]paletteuse",
                ],
            ),
            (
                "alpha",
                &[
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc2=s=96x64:r=8:alpha=0:d=0.625",
                    "-frames:v",
                    "5",
                    "-vf",
                    "format=rgba,split[a][b];[a]palettegen=reserve_transparent=1[p];[b][p]paletteuse",
                ],
            ),
        ];
        for (name, args) in cases {
            let path = dir.file(&format!("{name}.gif"));
            let mut a: Vec<&str> = args.to_vec();
            a.push(&path);
            assert!(ffmpeg_run(&a), "{name}");
            let file = std::fs::read(&path).unwrap();
            let (pk, ours) = demux_decode(&file);
            let raw = ffmpeg_decode_all(&path, "bgra").unwrap();
            let mut got = Vec::new();
            for f in &ours {
                got.extend_from_slice(&f.to_packed_bytes());
            }
            assert_eq!(raw.len(), got.len(), "{name}: frame count");
            assert_bytes!(raw, got, "{name}");
            // durations match the container
            let total: i64 = pk.iter().map(|p| p.duration).sum();
            let dur: f64 = ffprobe_field(&path, "format=duration").trim().parse().unwrap_or(0.0);
            assert!((total as f64 / 100.0 - dur).abs() < 0.011, "{name}: {total} vs {dur}");
        }
    }

    /// A hand-built GIF exercising disposal methods, interlacing, local palettes,
    /// transparency and odd geometry.
    fn tricky_gif(first_transparent: bool, global_table: bool) -> Vec<u8> {
        let (sw, sh) = (20usize, 16usize);
        let gct: Vec<u8> = vec![10, 20, 30, 200, 40, 50, 60, 220, 90, 250, 250, 0];
        let lct: Vec<u8> = (0..8 * 3).map(|i| (i * 29 + 3) as u8).collect();
        let mut out = Vec::new();
        put_screen(&mut out, sw, sh, 1, 0, global_table.then_some(&gct[..]));
        out.extend_from_slice(b"\x21\xFE\x05hello\x00"); // comment extension
        let frame = |out: &mut Vec<u8>,
                     gce: Gce,
                     rect: (usize, usize, usize, usize),
                     interlace: bool,
                     local: bool,
                     seed: usize| {
            let (x, y, w, h) = rect;
            let ncol = if local { 8 } else { 4 };
            let px: Vec<u8> = (0..w * h).map(|i| ((i * 7 + seed + (i / w) * 3) % ncol) as u8).collect();
            let mut data = Vec::new();
            lzw_encode(if local { 3 } else { 2 }, &px, &mut data);
            put_gce(out, &gce);
            let im = Image { gce: None, x, y, w, h, interlace, lct: None, data: &data };
            put_image(out, &im, (local || !global_table).then_some(if local { &lct[..] } else { &gct[..] }));
        };
        let t0 = if first_transparent { Some(2) } else { None };
        frame(&mut out, Gce { disposal: 1, delay: 5, trans: t0 }, (0, 0, sw, sh), false, false, 0);
        frame(&mut out, Gce { disposal: 2, delay: 7, trans: Some(0) }, (5, 4, 8, 6), true, true, 1);
        frame(&mut out, Gce { disposal: 3, delay: 0, trans: None }, (2, 2, 10, 10), false, false, 2);
        frame(&mut out, Gce { disposal: 0, delay: 3, trans: Some(1) }, (0, 0, 6, 6), true, false, 3);
        frame(&mut out, Gce { disposal: 2, delay: 4, trans: None }, (12, 9, 8, 7), false, true, 4);
        frame(&mut out, Gce { disposal: 3, delay: 9, trans: Some(3) }, (1, 1, 17, 13), true, true, 5);
        frame(&mut out, Gce { disposal: 1, delay: 2, trans: Some(2) }, (0, 0, sw, sh), false, false, 6);
        out.push(0x3B);
        out
    }

    #[test]
    fn disposal_interlace_and_local_tables() {
        for (ft, gt) in [(false, true), (true, true), (false, false)] {
            let file = tricky_gif(ft, gt);
            let (pk, fr) = demux_decode(&file);
            assert_eq!(fr.len(), 7);
            assert_eq!(pk.iter().map(|p| p.duration).collect::<Vec<_>>(), vec![5, 7, 10, 3, 4, 9, 2]);
            assert_eq!(pk[6].pts, Some(38));
            // remuxing keeps every frame identical
            let (_, fr2) = demux_decode(&mux(&pk, 20, 16));
            assert_eq!(fr2.len(), 7);
            for (i, (a, b)) in fr.iter().zip(&fr2).enumerate() {
                assert_bytes!(a.to_packed_bytes(), b.to_packed_bytes(), "remux frame {i} ({ft} {gt})");
            }
            // seeking lands on a key frame and decoding from there works
            let mut d = open(Input::from_memory(file.clone(), "t.gif"), &Options::new()).unwrap();
            d.seek(1_000_000).unwrap();
            assert!(d.read_packet().unwrap().key);
        }
    }

    #[test]
    fn disposal_matches_ffmpeg() {
        let Some(dir) = TempDir::new("gif_tricky") else { return };
        for (ft, gt) in [(false, true), (true, true), (false, false)] {
            let file = tricky_gif(ft, gt);
            let path = dir.file(&format!("tricky_{ft}_{gt}.gif"));
            std::fs::write(&path, &file).unwrap();
            let (_, ours) = demux_decode(&file);
            let raw = ffmpeg_decode_all(&path, "bgra").expect("ffmpeg rejected the fixture");
            let mut got = Vec::new();
            for f in &ours {
                got.extend_from_slice(&f.to_packed_bytes());
            }
            assert_bytes!(got, raw, "first_transparent {ft} global_table {gt}");
        }
    }

    #[test]
    fn transparent_frame_after_opaque_clears_the_canvas() {
        // opaque, then a picture with holes: the holes must not show the first picture
        let opaque = anim(1, 32, 24, false).remove(0);
        let holes = anim(2, 32, 24, true).remove(1);
        // a small change first, so that the picture before the holes is a partial update
        let mut touched = opaque.clone();
        touched.planes[0].data[..3].copy_from_slice(&[1, 2, 3]);
        let packets = encode_frames(&[opaque.clone(), touched, holes.clone(), opaque.clone()], &[]);
        assert_eq!(packets.len(), 4);
        let (_, mut fr) = demux_decode(&mux(&packets, 32, 24));
        fr.remove(0);
        let mut want = as_bgra(&holes);
        for px in want.chunks_exact_mut(4) {
            if px[3] == 0 {
                px.copy_from_slice(&TRANSPARENT);
            }
        }
        assert_bytes!(fr[1].to_packed_bytes(), want);
        assert_bytes!(fr[2].to_packed_bytes(), as_bgra(&opaque));
    }

    #[test]
    fn muxer_options_and_errors() {
        let frames = anim(2, 16, 16, false);
        let packets = encode_frames(&frames, &[]);
        let mut o = Options::new();
        o.set("loop", "3");
        let mut m = create(Output::memory(), &o).unwrap();
        let st = Stream::new(0, CodecParameters::video(CodecId::Gif, 16, 16, PixelFormat::Bgra), Rational::new(1, 100));
        m.write_header(std::slice::from_ref(&st), &Metadata::new()).unwrap();
        o.set("loop", "70000");
        assert!(create(Output::memory(), &o).is_err());
        let bad =
            Stream::new(0, CodecParameters::video(CodecId::Png, 16, 16, PixelFormat::Rgb24), Rational::new(1, 100));
        assert!(create(Output::memory(), &Options::new()).unwrap().write_header(&[bad], &Metadata::new()).is_err());
        // loop count is stored and read back
        let mut m = GifMuxer {
            out: Output::memory(),
            loop_count: 3,
            final_delay: Some(50),
            header_written: false,
            gct: None,
            pending: None,
            last_delay: 0,
            stream_size: (16, 16),
            aspect: 0,
        };
        for p in &packets {
            m.write_packet(p).unwrap();
        }
        m.write_trailer().unwrap();
        let file = m.out.into_memory().unwrap();
        let mut d = open(Input::from_memory(file.clone(), "t.gif"), &Options::new()).unwrap();
        assert_eq!(d.metadata().get("loop"), None);
        d.read_packet().unwrap();
        assert_eq!(d.read_packet().unwrap().duration, 50);
        assert!(d.read_packet().is_err());
        // -ignore_loop 0 reads the frames as often as the file says, on one timeline
        let mut o = Options::new();
        o.set("ignore_loop", "0");
        let mut d = open(Input::from_memory(file, "t.gif"), &o).unwrap();
        let mut pts = Vec::new();
        while let Ok(p) = d.read_packet() {
            pts.push(p.pts.unwrap());
        }
        assert_eq!(pts.len(), 6);
        assert!(pts.windows(2).all(|w| w[0] < w[1]));
        assert!(make_encoder(&{
            let mut c = EncoderConfig::new(
                CodecParameters::video(CodecId::Gif, 4, 4, PixelFormat::Rgb24),
                Rational::new(1, 25),
            );
            c.options.set("dither", "weird");
            c
        })
        .is_err());
    }
}
