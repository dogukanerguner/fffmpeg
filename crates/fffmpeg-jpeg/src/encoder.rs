//! Baseline JPEG encoder.
//!
//! Pipeline per picture: (1) MCU rows are transformed, quantised and turned into compact
//! tokens in parallel, (2) Huffman tables are optionally optimised for the picture,
//! (3) every row is entropy coded in parallel into its own bit buffer, (4) the row
//! buffers are concatenated bit-exactly (with 0xFF stuffing) - so the output is identical
//! no matter how many threads were used, and needs no restart markers.
use fffmpeg_core::pixconv;
use fffmpeg_core::{ColorInfo, ColorMatrix, ColorRange, Error, Options, PixelFormat, Result, VideoFrame};
use rayon::prelude::*;
use std::sync::Mutex;

use crate::dct::{aan_scale, fdct_block};
use crate::tables::*;

/// How the quantisation tables are chosen.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Quantizer {
    /// ffmpeg `-q:v` semantics, 1 (best) ..= 31 (worst): the MPEG default intra matrix
    /// scaled by `q / 8` for every component with a fixed DC step of 8. Produces the same
    /// tables as ffmpeg's mjpeg encoder at the same `q` (ffmpeg itself never goes below 2).
    Qscale(f32),
    /// libjpeg style quality, 1 (worst) ..= 100 (best): the Annex K luminance and
    /// chrominance tables scaled with the IJG formula.
    Quality(f32),
}

/// Encoder configuration.
#[derive(Clone, Debug)]
pub struct EncodeOptions {
    pub quantizer: Quantizer,
    /// Build picture-specific Huffman tables (two-pass) instead of the Annex K ones.
    pub optimal_huffman: bool,
    /// Emit a restart marker every this many MCU rows (0 = no restart markers).
    pub restart_rows: usize,
    /// Rounding offset used when quantising AC coefficients: 0.5 rounds to nearest,
    /// smaller values widen the dead zone around zero (fewer bits for slightly more
    /// distortion - a better rate/distortion trade-off for typical pictures).
    pub ac_rounding: f32,
}

/// AC rounding offset used with [`Quantizer::Qscale`]: reproduces the rate/distortion
/// behaviour of ffmpeg's encoder (same size and PSNR at the same `q`).
pub const QSCALE_AC_ROUNDING: f32 = 0.37;
/// AC rounding offset used with [`Quantizer::Quality`] (round to nearest, like libjpeg).
pub const QUALITY_AC_ROUNDING: f32 = 0.5;

impl Default for EncodeOptions {
    fn default() -> Self {
        EncodeOptions::from_qscale(DEFAULT_QSCALE)
    }
}

impl EncodeOptions {
    /// libjpeg style quality, 1 (worst) ..= 100 (best).
    pub fn from_quality(quality: f32) -> EncodeOptions {
        EncodeOptions {
            quantizer: Quantizer::Quality(quality.clamp(1.0, 100.0)),
            optimal_huffman: true,
            restart_rows: 0,
            ac_rounding: QUALITY_AC_ROUNDING,
        }
    }

    /// ffmpeg style quantiser scale (`-q:v`), 1 (best) ..= 31 (worst).
    pub fn from_qscale(q: f32) -> EncodeOptions {
        EncodeOptions {
            quantizer: Quantizer::Qscale(q.clamp(1.0, 31.0)),
            optimal_huffman: true,
            restart_rows: 0,
            ac_rounding: QSCALE_AC_ROUNDING,
        }
    }

    /// Parse the codec options `q` / `qscale`, `quality`, `huffman` and `restart_rows`.
    pub fn from_options(opts: &Options) -> Result<EncodeOptions> {
        let mut o = if let Some(quality) = opts.get_parsed::<f32>("quality")? {
            if !(1.0..=100.0).contains(&quality) {
                return Err(Error::arg("mjpeg: quality must be within 1..100"));
            }
            EncodeOptions::from_quality(quality)
        } else {
            let q = match opts.get_parsed::<f32>("q")? {
                Some(q) => Some(q),
                None => match opts.get_parsed::<f32>("qscale")? {
                    Some(q) => Some(q),
                    None => opts.get_parsed::<f32>("global_quality")?,
                },
            };
            let q = q.unwrap_or(DEFAULT_QSCALE);
            if !(q > 0.0) {
                return Err(Error::arg("mjpeg: q must be within 1..31"));
            }
            EncodeOptions::from_qscale(q)
        };
        match opts.get("huffman") {
            None => {}
            Some("optimal") | Some("1") => o.optimal_huffman = true,
            Some("default") | Some("0") => o.optimal_huffman = false,
            Some(other) => return Err(Error::arg(format!("mjpeg: unknown huffman mode '{other}' (optimal, default)"))),
        }
        if let Some(r) = opts.get_parsed::<usize>("restart_rows")? {
            o.restart_rows = r;
        }
        if let Some(r) = opts.get_parsed::<f32>("ac_rounding")? {
            if !(0.0..=0.5).contains(&r) {
                return Err(Error::arg("mjpeg: ac_rounding must be within 0..0.5"));
            }
            o.ac_rounding = r;
        }
        Ok(o)
    }

    /// The (luma, chroma) quantisation tables in natural order.
    pub fn quant_tables(&self) -> [[u8; 64]; 2] {
        let mut t = [[0u8; 64]; 2];
        match self.quantizer {
            Quantizer::Qscale(q) => {
                let q = q.clamp(1.0, 31.0);
                for n in 0..64 {
                    let v =
                        if n == 0 { 8.0 } else { (MPEG_INTRA_MATRIX[n] as f32 * q / 8.0).floor().clamp(1.0, 255.0) };
                    t[0][n] = v as u8;
                    t[1][n] = v as u8;
                }
            }
            Quantizer::Quality(quality) => {
                let quality = quality.clamp(1.0, 100.0);
                let scale = if quality < 50.0 { 5000.0 / quality } else { 200.0 - 2.0 * quality };
                for (ti, base) in [STD_LUMA_Q, STD_CHROMA_Q].iter().enumerate() {
                    for n in 0..64 {
                        t[ti][n] = ((base[n] as f32 * scale + 50.0) / 100.0).floor().clamp(1.0, 255.0) as u8;
                    }
                }
            }
        }
        t
    }
}

/// Default `-q:v` when the user gives none.
pub const DEFAULT_QSCALE: f32 = 3.0;

/// The default intra quantiser matrix of ISO/IEC 11172-2 (MPEG-1 video), natural order.
const MPEG_INTRA_MATRIX: [u8; 64] = [
    8, 16, 19, 22, 26, 27, 29, 34, 16, 16, 22, 24, 27, 29, 34, 37, 19, 22, 26, 27, 29, 34, 34, 38, 22, 22, 26, 27, 29,
    34, 37, 40, 22, 26, 27, 29, 32, 35, 40, 48, 26, 27, 29, 32, 35, 40, 48, 58, 26, 27, 29, 34, 38, 46, 56, 69, 27, 29,
    35, 38, 46, 56, 69, 83,
];

/// Everything derived from [`EncodeOptions`] that is constant across pictures.
pub(crate) struct EncSettings {
    pub opts: EncodeOptions,
    /// Quantisation tables (luma, chroma) in natural order.
    qtab: [[u8; 64]; 2],
    /// Reciprocal tables in the layout produced by [`fdct_block`], AAN scale folded in.
    recip: [[f32; 64]; 2],
    std_codes: Box<[u32; 1024]>,
    /// Recycled per-picture work buffers (fresh large allocations are surprisingly
    /// expensive when many pictures are encoded concurrently).
    pool: Mutex<Vec<Scratch>>,
}

const STD_TABLES: [(&[u8; 16], &[u8]); 4] = [
    (&STD_DC_LUMA_BITS, &STD_DC_VALS),
    (&STD_AC_LUMA_BITS, &STD_AC_LUMA_VALS),
    (&STD_DC_CHROMA_BITS, &STD_DC_VALS),
    (&STD_AC_CHROMA_BITS, &STD_AC_CHROMA_VALS),
];

impl EncSettings {
    pub(crate) fn new(opts: EncodeOptions) -> EncSettings {
        let qtab = opts.quant_tables();
        let mut recip = [[0f32; 64]; 2];
        for t in 0..2 {
            for n in 0..64 {
                let (row, col) = (n / 8, n % 8);
                recip[t][col * 8 + row] = (1.0 / (qtab[t][n] as f64 * aan_scale(col) * aan_scale(row) * 8.0)) as f32;
            }
        }
        let mut std_codes = Box::new([0u32; 1024]);
        for (t, (bits, vals)) in STD_TABLES.iter().enumerate() {
            fill_codes(bits, vals, &mut std_codes[t * 256..(t + 1) * 256]);
        }
        EncSettings { opts, qtab, recip, std_codes, pool: Mutex::new(Vec::new()) }
    }
}

/// Canonical code assignment: `codes[symbol] = code << 8 | length`.
fn fill_codes(bits: &[u8; 16], vals: &[u8], codes: &mut [u32]) {
    let mut code = 0u32;
    let mut k = 0;
    for len in 1..=16u32 {
        for _ in 0..bits[len as usize - 1] {
            if let Some(&sym) = vals.get(k) {
                codes[sym as usize] = (code << 8) | len;
            }
            code += 1;
            k += 1;
        }
        code <<= 1;
    }
}

/// Length-limited (16 bit) Huffman code for the given symbol frequencies (T.81 K.2,
/// including the reserved all-ones code word). Returns the DHT `bits` / `vals` lists.
fn optimal_table(freq: &[u32]) -> ([u8; 16], Vec<u8>) {
    // (weight, symbol); symbol 256 is the dummy that reserves the all-ones code.
    let mut leaves: Vec<(u64, u16)> =
        freq.iter().enumerate().filter(|(_, &f)| f > 0).map(|(s, &f)| (f as u64 * 2, s as u16)).collect();
    if leaves.is_empty() {
        leaves.push((2, 0));
    }
    leaves.push((1, 256));
    leaves.sort_unstable();
    let n = leaves.len();
    // Two-queue Huffman construction; nodes 0..n are leaves, n.. are internal.
    let mut weight: Vec<u64> = leaves.iter().map(|l| l.0).collect();
    let mut parent = vec![0usize; 2 * n - 1];
    let (mut a, mut b) = (0usize, n); // heads of the leaf / internal queues
    for node in n..2 * n - 1 {
        let pick = |weight: &Vec<u64>, a: &mut usize, b: &mut usize| -> usize {
            if *a < n && (*b >= node || weight[*a] <= weight[*b]) {
                *a += 1;
                *a - 1
            } else {
                *b += 1;
                *b - 1
            }
        };
        let x = pick(&weight, &mut a, &mut b);
        let y = pick(&weight, &mut a, &mut b);
        weight.push(weight[x] + weight[y]);
        parent[x] = node;
        parent[y] = node;
    }
    let mut depth = vec![0usize; 2 * n - 1];
    for i in (0..2 * n - 2).rev() {
        depth[i] = depth[parent[i]] + 1;
    }
    let mut count = [0u32; 260];
    for d in &depth[..n] {
        count[(*d).min(259)] += 1;
    }
    // Limit code lengths to 16 bits (Figure K.3).
    for i in (17..260).rev() {
        while count[i] > 0 {
            let mut j = i - 2;
            while j > 0 && count[j] == 0 {
                j -= 1;
            }
            if j == 0 || count[i] < 2 {
                // Cannot happen for a valid tree; bail out to a safe state.
                count[i - 1] += count[i];
                count[i] = 0;
                break;
            }
            count[i] -= 2;
            count[i - 1] += 1;
            count[j + 1] += 2;
            count[j] -= 1;
        }
    }
    // Drop the dummy symbol: it owns the last code of the longest length.
    let mut i = 16;
    while i > 0 && count[i] == 0 {
        i -= 1;
    }
    if i > 0 {
        count[i] -= 1;
    }
    let mut bits = [0u8; 16];
    for len in 1..=16 {
        bits[len - 1] = count[len] as u8;
    }
    // Most frequent symbols get the shortest codes.
    let mut syms: Vec<(u64, u16)> = leaves.into_iter().filter(|l| l.1 != 256).collect();
    syms.sort_unstable_by(|x, y| y.0.cmp(&x.0).then(x.1.cmp(&y.1)));
    (bits, syms.iter().map(|s| s.1 as u8).collect())
}

/// A component as seen by the encoder.
struct EComp<'a> {
    data: &'a [u8],
    stride: usize,
    pw: usize,
    ph: usize,
    h: usize,
    v: usize,
    /// 0 = luma tables, 1 = chroma tables.
    class: usize,
    /// `Some((mul, add))`: samples are limited range and are mapped to level shifted
    /// full range as `sample * mul + add`.
    range: Option<(f32, f32)>,
}

#[derive(Default)]
struct RowTokens {
    tokens: Vec<u32>,
    first_dc: [i32; 3],
    first_tok: [usize; 3],
    last_dc: [i32; 3],
    hist: Option<Box<[u32; 1024]>>,
}

#[derive(Default)]
struct RowBits {
    words: Vec<u32>,
    tail: u32,
    tail_bits: u32,
}

/// Work buffers of one picture, reused between pictures.
#[derive(Default)]
pub(crate) struct Scratch {
    rows: Vec<RowTokens>,
    bits: Vec<RowBits>,
}

#[inline(always)]
fn dc_token(class: usize, diff: i32) -> u32 {
    let s = 32 - diff.unsigned_abs().leading_zeros();
    let bits = (diff + (diff >> 31)) as u32 & ((1u32 << s) - 1);
    ((class as u32 * 2) << 24) | (s << 16) | bits
}

/// Fetch an 8x8 block of samples (replicating the last column / row at the picture edge)
/// and convert it to level shifted f32.
#[inline(always)]
fn load_block(c: &EComp, x0: usize, y0: usize) -> [[f32; 8]; 8] {
    let mut raw = [[0u8; 8]; 8];
    if x0 + 8 <= c.pw && y0 + 8 <= c.ph {
        for (y, r) in raw.iter_mut().enumerate() {
            let o = (y0 + y) * c.stride + x0;
            r.copy_from_slice(&c.data[o..o + 8]);
        }
    } else {
        for (y, r) in raw.iter_mut().enumerate() {
            let yy = (y0 + y).min(c.ph - 1);
            for (x, p) in r.iter_mut().enumerate() {
                *p = c.data[yy * c.stride + (x0 + x).min(c.pw - 1)];
            }
        }
    }
    let mut px = [[0f32; 8]; 8];
    match c.range {
        None => {
            for y in 0..8 {
                for x in 0..8 {
                    px[y][x] = (raw[y][x] as i32 - 128) as f32;
                }
            }
        }
        Some((mul, add)) => {
            // limited ("TV") range -> full range on the fly
            for y in 0..8 {
                for x in 0..8 {
                    px[y][x] = (raw[y][x] as f32 * mul + add).clamp(-128.0, 127.0);
                }
            }
        }
    }
    px
}

/// Transform, quantise and tokenise one block. Returns the quantised DC.
#[inline(always)]
fn tokenize_block(
    px: &[[f32; 8]; 8],
    recip: &[f32; 64],
    bias: f32,
    pred: &mut i32,
    class: usize,
    tokens: &mut Vec<u32>,
) -> i32 {
    let f = fdct_block(px);
    let mut q = [0i16; 64];
    let mut nz = [0u8; 64];
    for i in 0..8 {
        for j in 0..8 {
            let x = f[i][j] * recip[i * 8 + j];
            let r = ((x + bias.copysign(x)) as i32).clamp(-1023, 1023);
            q[i * 8 + j] = r as i16;
            nz[i * 8 + j] = (r != 0) as u8;
        }
    }
    let dcx = f[0][0] * recip[0];
    let dc = ((dcx + 0.5f32.copysign(dcx)) as i32).clamp(-1024, 1023);
    // Non-zero bitmap in block layout, then permuted into zigzag order.
    let mut nat = 0u64;
    for r in 0..8 {
        let w = u64::from_le_bytes([
            nz[r * 8],
            nz[r * 8 + 1],
            nz[r * 8 + 2],
            nz[r * 8 + 3],
            nz[r * 8 + 4],
            nz[r * 8 + 5],
            nz[r * 8 + 6],
            nz[r * 8 + 7],
        ]);
        nat |= (w.wrapping_mul(0x0102_0408_1020_4080) >> 56) << (r * 8);
    }
    nat &= !1;
    let mut zz = 0u64;
    while nat != 0 {
        zz |= 1u64 << ZIGZAG_T_INV[nat.trailing_zeros() as usize];
        nat &= nat - 1;
    }
    tokens.reserve(80);
    tokens.push(dc_token(class, dc - *pred));
    *pred = dc;
    let ac = ((class as u32 * 2 + 1) << 24) as u32;
    let mut prev = 0u32;
    while zz != 0 {
        let k = zz.trailing_zeros();
        zz &= zz - 1;
        let mut run = k - prev - 1;
        prev = k;
        while run >= 16 {
            tokens.push(ac | (0xF0 << 16));
            run -= 16;
        }
        let v = q[ZIGZAG_T[k as usize] as usize] as i32;
        let s = 32 - v.unsigned_abs().leading_zeros();
        let bits = (v + (v >> 31)) as u32 & ((1u32 << s) - 1);
        tokens.push(ac | ((run << 4 | s) << 16) | bits);
    }
    if prev != 63 {
        tokens.push(ac);
    }
    dc
}

fn tokenize_row(
    comps: &[EComp],
    recip: &[[f32; 64]; 2],
    bias: f32,
    my: usize,
    mcux: usize,
    want_hist: bool,
    out: &mut RowTokens,
) {
    out.tokens.clear();
    let mut pred = [0i32; 3];
    for mx in 0..mcux {
        for (i, c) in comps.iter().enumerate() {
            let rc = &recip[c.class];
            for by in 0..c.v {
                for bx in 0..c.h {
                    let px = load_block(c, (mx * c.h + bx) * 8, (my * c.v + by) * 8);
                    if mx == 0 && by == 0 && bx == 0 {
                        out.first_tok[i] = out.tokens.len();
                        out.first_dc[i] = tokenize_block(&px, rc, bias, &mut pred[i], c.class, &mut out.tokens);
                    } else {
                        tokenize_block(&px, rc, bias, &mut pred[i], c.class, &mut out.tokens);
                    }
                }
            }
        }
    }
    out.last_dc = pred;
    if want_hist {
        let mut hist = out.hist.take().unwrap_or_else(|| Box::new([0u32; 1024]));
        hist.fill(0);
        for &t in &out.tokens {
            hist[(t >> 16) as usize & 1023] += 1;
        }
        out.hist = Some(hist);
    }
}

fn emit_row(tokens: &[u32], codes: &[u32; 1024], out: &mut RowBits) {
    out.words.clear();
    out.words.reserve(tokens.len() / 2 + 16);
    let mut acc = 0u64;
    let mut n = 0u32;
    for &t in tokens {
        let c = codes[(t >> 16) as usize & 1023];
        let size = (t >> 16) & 15;
        let total = (c & 0xff) + size;
        acc = (acc << total) | (((c >> 8) as u64) << size) | (t & 0xffff) as u64;
        n += total;
        if n >= 32 {
            n -= 32;
            out.words.push((acc >> n) as u32);
        }
    }
    out.tail = (acc & ((1u64 << n) - 1)) as u32;
    out.tail_bits = n;
}

/// Final byte stream writer: MSB first, inserts a zero byte after every 0xFF.
struct StuffWriter {
    out: Vec<u8>,
    acc: u64,
    n: u32,
}

impl StuffWriter {
    #[inline(always)]
    fn put(&mut self, v: u32, bits: u32) {
        self.acc = (self.acc << bits) | v as u64;
        self.n += bits;
        if self.n >= 32 {
            self.n -= 32;
            let x = (self.acc >> self.n) as u32;
            let y = !x;
            if y.wrapping_sub(0x0101_0101) & !y & 0x8080_8080 == 0 {
                self.out.extend_from_slice(&x.to_be_bytes());
            } else {
                for b in x.to_be_bytes() {
                    self.out.push(b);
                    if b == 0xFF {
                        self.out.push(0);
                    }
                }
            }
        }
    }

    /// Pad with one bits to the next byte boundary and write everything out.
    fn align(&mut self) {
        let pad = (8 - self.n % 8) % 8;
        if pad > 0 {
            self.put((1u32 << pad) - 1, pad);
        }
        while self.n >= 8 {
            self.n -= 8;
            let b = (self.acc >> self.n) as u8;
            self.out.push(b);
            if b == 0xFF {
                self.out.push(0);
            }
        }
    }
}

fn push_segment(out: &mut Vec<u8>, marker: u8, body: &[u8]) {
    out.extend_from_slice(&[0xFF, marker]);
    out.extend_from_slice(&((body.len() + 2) as u16).to_be_bytes());
    out.extend_from_slice(body);
}

/// Copy `src` into `dst`, reusing the plane allocations of `dst`.
pub(crate) fn copy_frame_into(dst: &mut VideoFrame, src: &VideoFrame) {
    dst.format = src.format;
    dst.width = src.width;
    dst.height = src.height;
    dst.color = src.color;
    dst.sar = src.sar;
    dst.planes.resize_with(src.planes.len(), || fffmpeg_core::Plane { data: Vec::new(), stride: 0 });
    for (d, s) in dst.planes.iter_mut().zip(src.planes.iter()) {
        d.stride = s.stride;
        d.data.clear();
        d.data.extend_from_slice(&s.data);
    }
}

/// Bring a frame into a layout the encoder handles natively.
pub(crate) fn prepare_frame(frame: &VideoFrame) -> Result<std::borrow::Cow<'_, VideoFrame>> {
    use std::borrow::Cow;
    use PixelFormat::*;
    match frame.format {
        Yuv420p | Yuv422p | Yuv444p | Yuv440p | Yuv411p | Gray8 => Ok(Cow::Borrowed(frame)),
        f => {
            let target = if f.is_gray() {
                Gray8
            } else if f.is_rgb() {
                Yuv444p
            } else {
                match (f.desc().log2_cw, f.desc().log2_ch) {
                    (0, 0) => Yuv444p,
                    (1, 0) => Yuv422p,
                    _ => Yuv420p,
                }
            };
            let color = ColorInfo { range: ColorRange::Full, matrix: ColorMatrix::Bt601, ..ColorInfo::UNSPECIFIED };
            let mut out = pixconv::convert_with(frame, target, color)?;
            out.color.range = ColorRange::Full;
            Ok(Cow::Owned(out))
        }
    }
}

/// Encode one picture (the frame must be in a natively supported format, see [`prepare_frame`]).
pub(crate) fn encode_frame(frame: &VideoFrame, s: &EncSettings, parallel: bool) -> Result<Vec<u8>> {
    let mut scratch = s.pool.lock().ok().and_then(|mut p| p.pop()).unwrap_or_default();
    let r = encode_with_scratch(frame, s, parallel, &mut scratch);
    if let Ok(mut p) = s.pool.lock() {
        if p.len() < 64 {
            p.push(scratch);
        }
    }
    r
}

fn encode_with_scratch(frame: &VideoFrame, s: &EncSettings, parallel: bool, scratch: &mut Scratch) -> Result<Vec<u8>> {
    let (w, h) = (frame.width, frame.height);
    if w == 0 || h == 0 || w > 65535 || h > 65535 {
        return Err(Error::arg(format!("mjpeg: unsupported picture size {w}x{h}")));
    }
    let fmt = frame.format;
    let gray = fmt == PixelFormat::Gray8;
    let (hs, vs) = match fmt {
        PixelFormat::Yuv420p => (2, 2),
        PixelFormat::Yuv422p => (2, 1),
        PixelFormat::Yuv444p | PixelFormat::Gray8 => (1, 1),
        PixelFormat::Yuv440p => (1, 2),
        PixelFormat::Yuv411p => (4, 1),
        other => {
            return Err(Error::unsupported(format!("mjpeg: pixel format {other} is not supported by the encoder")))
        }
    };
    let ncomp = if gray { 1 } else { 3 };
    if frame.planes.len() < ncomp {
        return Err(Error::arg("mjpeg: frame has too few planes"));
    }
    let limited = match frame.color.range {
        ColorRange::Full => false,
        ColorRange::Limited => true,
        ColorRange::Unspecified => !gray,
    };
    let mut comps: Vec<EComp> = Vec::with_capacity(ncomp);
    for i in 0..ncomp {
        let p = &frame.planes[i];
        let (pw, ph) = (fmt.plane_width(i, w), fmt.plane_height(i, h));
        if p.stride < pw || p.data.len() < p.stride * (ph - 1) + pw {
            return Err(Error::arg("mjpeg: frame plane is smaller than the picture"));
        }
        let range = if !limited {
            None
        } else if i == 0 {
            Some((255.0 / 219.0, -16.0 * 255.0 / 219.0 - 128.0))
        } else {
            Some((255.0 / 224.0, -128.0 * 255.0 / 224.0))
        };
        let (ch, cv) = if i == 0 { (hs, vs) } else { (1, 1) };
        comps.push(EComp { data: &p.data, stride: p.stride, pw, ph, h: ch, v: cv, class: (i > 0) as usize, range });
    }
    let mcux = w.div_ceil(8 * hs);
    let mcuy = h.div_ceil(8 * vs);
    let optimal = s.opts.optimal_huffman;
    let restart_rows = s.opts.restart_rows.min(65535 / mcux.max(1));
    let parallel = parallel && mcux * mcuy >= 128 && mcuy >= 2;
    let comps = &comps;

    // 1. transform + tokenise
    let per_row_guess = mcux * (hs * vs + 2 * (ncomp - 1)) * 12;
    let bias = s.opts.ac_rounding.clamp(0.0, 0.5);
    scratch.rows.resize_with(mcuy, RowTokens::default);
    scratch.bits.resize_with(mcuy, RowBits::default);
    let Scratch { rows, bits } = scratch;
    let make_row = |(my, r): (usize, &mut RowTokens)| {
        r.tokens.clear();
        r.tokens.reserve(per_row_guess);
        tokenize_row(comps, &s.recip, bias, my, mcux, optimal, r);
    };
    if parallel {
        rows.par_iter_mut().enumerate().for_each(make_row);
    } else {
        rows.iter_mut().enumerate().for_each(make_row);
    }

    // 2. DC prediction across row boundaries + statistics
    let mut hist = [0u32; 1024];
    if optimal {
        for r in rows.iter() {
            if let Some(h) = &r.hist {
                for (a, b) in hist.iter_mut().zip(h.iter()) {
                    *a += *b;
                }
            }
        }
    }
    let is_restart = |my: usize| restart_rows > 0 && my % restart_rows == 0;
    for my in 1..mcuy {
        if is_restart(my) {
            continue;
        }
        let prev = rows[my - 1].last_dc;
        let row = &mut rows[my];
        for (i, c) in comps.iter().enumerate() {
            let at = row.first_tok[i];
            let old = row.tokens[at];
            let new = dc_token(c.class, row.first_dc[i] - prev[i]);
            row.tokens[at] = new;
            if optimal {
                hist[(old >> 16) as usize & 1023] -= 1;
                hist[(new >> 16) as usize & 1023] += 1;
            }
        }
    }

    // 3. code tables
    let ntab = if gray { 2 } else { 4 };
    let mut opt_codes = [0u32; 1024];
    let mut dht: Vec<([u8; 16], Vec<u8>)> = Vec::with_capacity(ntab);
    for t in 0..ntab {
        if optimal {
            let (bits, vals) = optimal_table(&hist[t * 256..(t + 1) * 256]);
            fill_codes(&bits, &vals, &mut opt_codes[t * 256..(t + 1) * 256]);
            dht.push((bits, vals));
        } else {
            dht.push((*STD_TABLES[t].0, STD_TABLES[t].1.to_vec()));
        }
    }
    let codes: &[u32; 1024] = if optimal { &opt_codes } else { &s.std_codes };

    // 4. entropy code the rows
    let emit = |(r, b): (&RowTokens, &mut RowBits)| emit_row(&r.tokens, codes, b);
    if parallel {
        rows.par_iter().zip(bits.par_iter_mut()).for_each(emit);
    } else {
        rows.iter().zip(bits.iter_mut()).for_each(emit);
    }
    let payload: usize = bits.iter().map(|b| b.words.len() * 4 + 4).sum();

    // 5. headers + concatenation
    let mut out = Vec::with_capacity(payload + payload / 32 + 1024);
    out.extend_from_slice(&[0xFF, 0xD8]);
    let (sn, sd) = {
        let r = frame.sar.reduced();
        if r.num > 0 && r.den > 0 && r.num <= 65535 && r.den <= 65535 {
            (r.num as u16, r.den as u16)
        } else {
            (1, 1)
        }
    };
    let mut app0 = Vec::with_capacity(14);
    app0.extend_from_slice(b"JFIF\0\x01\x02\x00");
    app0.extend_from_slice(&sn.to_be_bytes());
    app0.extend_from_slice(&sd.to_be_bytes());
    app0.extend_from_slice(&[0, 0]);
    push_segment(&mut out, 0xE0, &app0);
    // One shared table when luma and chroma quantise identically.
    let shared_q = gray || s.qtab[0] == s.qtab[1];
    let mut dqt = Vec::with_capacity(130);
    for t in 0..(if shared_q { 1 } else { 2 }) {
        dqt.push(t as u8);
        for k in 0..64 {
            dqt.push(s.qtab[t][ZIGZAG[k] as usize]);
        }
    }
    push_segment(&mut out, 0xDB, &dqt);
    let mut sof = vec![8, (h >> 8) as u8, h as u8, (w >> 8) as u8, w as u8, ncomp as u8];
    for (i, c) in comps.iter().enumerate() {
        sof.extend_from_slice(&[i as u8 + 1, ((c.h << 4) | c.v) as u8, if shared_q { 0 } else { c.class as u8 }]);
    }
    push_segment(&mut out, 0xC0, &sof);
    let mut seg = Vec::with_capacity(450);
    for (t, (bits, vals)) in dht.iter().enumerate() {
        // table index: 0 = DC luma, 1 = AC luma, 2 = DC chroma, 3 = AC chroma
        seg.push((((t & 1) as u8) << 4) | (t >> 1) as u8);
        seg.extend_from_slice(bits);
        seg.extend_from_slice(vals);
    }
    push_segment(&mut out, 0xC4, &seg);
    if restart_rows > 0 {
        push_segment(&mut out, 0xDD, &((restart_rows * mcux) as u16).to_be_bytes());
    }
    let mut sos = vec![ncomp as u8];
    for (i, c) in comps.iter().enumerate() {
        sos.extend_from_slice(&[i as u8 + 1, ((c.class << 4) | c.class) as u8]);
    }
    sos.extend_from_slice(&[0, 63, 0]);
    push_segment(&mut out, 0xDA, &sos);

    let mut wr = StuffWriter { out, acc: 0, n: 0 };
    let mut rst = 0u8;
    for (my, b) in bits.iter().enumerate() {
        if my > 0 && is_restart(my) {
            wr.align();
            wr.out.extend_from_slice(&[0xFF, 0xD0 + (rst & 7)]);
            rst = rst.wrapping_add(1);
        }
        for &word in &b.words {
            wr.put(word, 32);
        }
        if b.tail_bits > 0 {
            wr.put(b.tail, b.tail_bits);
        }
    }
    wr.align();
    let mut out = wr.out;
    out.extend_from_slice(&[0xFF, 0xD9]);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optimal_table_is_valid_prefix_code() {
        // Fibonacci-like frequencies force very deep trees -> exercises the 16 bit limit.
        let mut freq = [0u32; 256];
        let (mut a, mut b) = (1u32, 1u32);
        for f in freq.iter_mut().take(40) {
            *f = a;
            let c = a.saturating_add(b);
            a = b;
            b = c;
        }
        let (bits, vals) = optimal_table(&freq);
        assert_eq!(vals.len(), 40);
        assert_eq!(bits.iter().map(|&b| b as usize).sum::<usize>(), 40);
        // Kraft sum must leave room for the reserved all-ones code.
        let kraft: u64 = bits.iter().enumerate().map(|(i, &n)| (n as u64) << (16 - (i + 1))).sum();
        assert!(kraft < 1 << 16);
        // most frequent symbol (index 39) must have the shortest code
        assert_eq!(vals[0], 39);
        let (bits, vals) = optimal_table(&[0u32; 256]);
        assert_eq!(bits.iter().map(|&b| b as usize).sum::<usize>(), 1);
        assert_eq!(vals, vec![0]);
    }

    #[test]
    fn stuffing_writer() {
        let mut w = StuffWriter { out: Vec::new(), acc: 0, n: 0 };
        w.put(0xFF, 8);
        w.put(0x1, 3);
        w.put(0xFFFF_FFFF, 32);
        w.align();
        assert_eq!(w.out, vec![0xFF, 0, 0x3F, 0xFF, 0, 0xFF, 0, 0xFF, 0, 0xFF, 0]);
    }
}
