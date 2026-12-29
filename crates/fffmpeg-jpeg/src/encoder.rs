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

use crate::dct::aan_scale;
use crate::kernel::{fdct_quant, RawBlock};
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

    /// Whether the options name a quantiser; without one the rate control chooses it.
    pub fn is_fixed(opts: &Options) -> bool {
        ["quality", "q", "qscale", "global_quality"].iter().any(|n| opts.contains(n))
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
    /// Reciprocal tables in the layout of the block kernel with the AAN scale folded in:
    /// luma, chroma for full range samples, then luma, chroma for limited range samples
    /// (which also fold in the gain of the range expansion).
    recip: [[f32; 64]; 4],
    /// The matching DC offsets (the constant part of the range expansion).
    dc_offset: [f32; 4],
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
        // Limited ("TV") range -> full range: `full = sample * gain + offset`, relative to
        // the level shift of 128 that the kernel applies.
        let gain = [1.0, 1.0, 255.0 / 219.0, 255.0 / 224.0];
        let offset = [0.0, 0.0, (128.0 - 16.0) * 255.0 / 219.0 - 128.0, 0.0];
        let mut recip = [[0f32; 64]; 4];
        let mut dc_offset = [0f32; 4];
        for t in 0..4 {
            let q = &qtab[t & 1];
            for n in 0..64 {
                let (row, col) = (n / 8, n % 8);
                recip[t][col * 8 + row] = (gain[t] / (q[n] as f64 * aan_scale(col) * aan_scale(row) * 8.0)) as f32;
            }
            // A constant `offset` on all 64 samples adds `64 * offset` to the kernel's DC term.
            dc_offset[t] = (64.0 * offset[t] / (q[0] as f64 * 8.0)) as f32;
        }
        let mut std_codes = Box::new([0u32; 1024]);
        for (t, (bits, vals)) in STD_TABLES.iter().enumerate() {
            fill_codes(bits, vals, &mut std_codes[t * 256..(t + 1) * 256]);
        }
        EncSettings { opts, qtab, recip, dc_offset, std_codes, pool: Mutex::new(Vec::new()) }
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
    /// Index of the kernel table: `class`, plus 2 for limited range samples (expanded
    /// to full range on the fly).
    table: usize,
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
    blocks: Vec<QBlock>,
}

#[inline(always)]
fn dc_token(class: usize, diff: i32) -> u32 {
    let s = 32 - diff.unsigned_abs().leading_zeros();
    let bits = (diff + (diff >> 31)) as u32 & ((1u32 << s) - 1);
    ((class as u32 * 2) << 24) | (s << 16) | bits
}

/// A quantised block between the transform and the tokeniser.
#[derive(Clone, Copy)]
pub(crate) struct QBlock {
    /// Non-zero AC coefficients by zigzag position.
    zz: u64,
    dc: i32,
    /// Coefficients in the transposed layout; only meaningful where `zz` has a bit set.
    q: [i16; 64],
}

const EMPTY_BLOCK: QBlock = QBlock { zz: 0, dc: 0, q: [0; 64] };

/// Transform and quantise one row of blocks of a component, left to right.
/// `y0` is the first sample row; samples beyond the picture replicate its last column / row.
fn quantize_block_row(c: &EComp, y0: usize, recip: &[f32; 64], dc_offset: f32, bias: f32, out: &mut [QBlock]) {
    #[cfg(target_arch = "x86_64")]
    if fffmpeg_core::cpu::tier() >= fffmpeg_core::cpu::Tier::Avx2 {
        // SAFETY: the tier says that the running CPU supports AVX2.
        return unsafe { quantize_block_row_avx2(c, y0, recip, dc_offset, bias, out) };
    }
    quantize_block_row_with(c, y0, recip, dc_offset, bias, out, fdct_quant)
}

/// [`quantize_block_row`] compiled for AVX2, so that the block kernel of that tier is
/// inlined into the loop over the blocks (one dispatch per row of blocks).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn quantize_block_row_avx2(c: &EComp, y0: usize, recip: &[f32; 64], dc_offset: f32, bias: f32, out: &mut [QBlock]) {
    quantize_block_row_with(c, y0, recip, dc_offset, bias, out, |raw, recip, dc_offset, bias, q| {
        crate::kernel::fdct_quant_avx2(raw, recip, dc_offset, bias, q)
    })
}

#[inline(always)]
fn quantize_block_row_with(
    c: &EComp,
    y0: usize,
    recip: &[f32; 64],
    dc_offset: f32,
    bias: f32,
    out: &mut [QBlock],
    kernel: impl Fn(&RawBlock, &[f32; 64], f32, f32, &mut [i16; 64]) -> (i32, u64),
) {
    let rows: [&[u8]; 8] = std::array::from_fn(|y| {
        let o = (y0 + y).min(c.ph - 1) * c.stride;
        &c.data[o..o + c.pw]
    });
    let inside = (c.pw / 8).min(out.len());
    let (full, edge) = out.split_at_mut(inside);
    let mut raw: RawBlock = [[0u8; 8]; 8];
    for (bx, o) in full.iter_mut().enumerate() {
        let x0 = bx * 8;
        for (r, row) in raw.iter_mut().zip(rows.iter()) {
            r.copy_from_slice(&row[x0..x0 + 8]);
        }
        (o.dc, o.zz) = kernel(&raw, recip, dc_offset, bias, &mut o.q);
    }
    for (bx, o) in edge.iter_mut().enumerate() {
        let x0 = (inside + bx) * 8;
        for (r, row) in raw.iter_mut().zip(rows.iter()) {
            for (x, p) in r.iter_mut().enumerate() {
                *p = row[(x0 + x).min(c.pw - 1)];
            }
        }
        (o.dc, o.zz) = kernel(&raw, recip, dc_offset, bias, &mut o.q);
    }
}

/// Append the tokens of one block: the DC difference, then (run, size) + value bits for
/// every non-zero AC coefficient, ZRL for runs of 16 zeros and EOB.
#[inline(always)]
fn tokenize_block(b: &QBlock, pred: &mut i32, class: usize, tokens: &mut Vec<u32>) {
    tokens.reserve(80);
    tokens.push(dc_token(class, b.dc - *pred));
    *pred = b.dc;
    let ac = (class as u32 * 2 + 1) << 24;
    let mut zz = b.zz;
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
        let v = b.q[ZIGZAG_T[k as usize] as usize] as i32;
        let s = 32 - v.unsigned_abs().leading_zeros();
        let bits = (v + (v >> 31)) as u32 & ((1u32 << s) - 1);
        tokens.push(ac | ((run << 4 | s) << 16) | bits);
    }
    if prev != 63 {
        tokens.push(ac);
    }
}

/// Symbol statistics of a token list. Four interleaved tables keep consecutive
/// occurrences of one symbol (very common: EOB after EOB) from waiting on each other.
fn count_symbols(tokens: &[u32], hist: &mut [u32; 1024]) {
    let mut h = [[0u32; 1024]; 3];
    hist.fill(0);
    let mut chunks = tokens.chunks_exact(4);
    for c in &mut chunks {
        hist[(c[0] >> 16) as usize & 1023] += 1;
        h[0][(c[1] >> 16) as usize & 1023] += 1;
        h[1][(c[2] >> 16) as usize & 1023] += 1;
        h[2][(c[3] >> 16) as usize & 1023] += 1;
    }
    for &t in chunks.remainder() {
        hist[(t >> 16) as usize & 1023] += 1;
    }
    for t in &h {
        for (a, b) in hist.iter_mut().zip(t.iter()) {
            *a += *b;
        }
    }
}

/// Tokenise one MCU row. `blocks` is scratch space.
#[allow(clippy::too_many_arguments)]
fn tokenize_row(
    comps: &[EComp],
    s: &EncSettings,
    bias: f32,
    my: usize,
    mcux: usize,
    want_hist: bool,
    blocks: &mut Vec<QBlock>,
    out: &mut RowTokens,
) {
    out.tokens.clear();
    // 1. transform + quantise, one component block row after the other
    let total: usize = comps.iter().map(|c| c.v * c.h * mcux).sum();
    if blocks.len() < total {
        blocks.resize(total, EMPTY_BLOCK);
    }
    let mut base = [0usize; 3];
    let mut at = 0;
    for (i, c) in comps.iter().enumerate() {
        base[i] = at;
        let per_row = c.h * mcux;
        for by in 0..c.v {
            let (recip, dc_offset) = (&s.recip[c.table], s.dc_offset[c.table]);
            quantize_block_row(c, (my * c.v + by) * 8, recip, dc_offset, bias, &mut blocks[at..at + per_row]);
            at += per_row;
        }
    }
    // 2. tokens in MCU order
    let mut pred = [0i32; 3];
    for i in 0..comps.len() {
        out.first_dc[i] = blocks[base[i]].dc;
    }
    for mx in 0..mcux {
        for (i, c) in comps.iter().enumerate() {
            if mx == 0 {
                out.first_tok[i] = out.tokens.len();
            }
            let per_row = c.h * mcux;
            for by in 0..c.v {
                let o = base[i] + by * per_row + mx * c.h;
                for b in &blocks[o..o + c.h] {
                    tokenize_block(b, &mut pred[i], c.class, &mut out.tokens);
                }
            }
        }
    }
    out.last_dc = pred;
    if want_hist {
        let mut hist = out.hist.take().unwrap_or_else(|| Box::new([0u32; 1024]));
        count_symbols(&out.tokens, &mut hist);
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
///
/// Bits are collected in `acc` and moved to the output a whole word at a time: the
/// caller may `add` up to 56 bits between two calls of `flush`.
struct StuffWriter {
    /// Output buffer; only the first `pos` bytes are valid (the rest is headroom).
    out: Vec<u8>,
    pos: usize,
    acc: u64,
    /// Number of pending bits at the low end of `acc` (0..=7 after a flush).
    n: u32,
}

impl StuffWriter {
    /// Continue after the bytes already in `out`.
    fn new(mut out: Vec<u8>) -> StuffWriter {
        let pos = out.len();
        let room = out.capacity().max(pos + 64);
        out.resize(room, 0);
        StuffWriter { out, pos, acc: 0, n: 0 }
    }

    #[inline(always)]
    fn add(&mut self, v: u64, bits: u32) {
        self.acc = (self.acc << bits) | v;
        self.n += bits;
    }

    /// Move all complete bytes to the output.
    #[inline(always)]
    fn flush(&mut self) {
        debug_assert!(self.n < 64);
        // The pending bits left aligned; everything below them is zero.
        let x = (self.acc << (63 - self.n)) << 1;
        let bytes = (self.n >> 3) as usize;
        self.n &= 7;
        if self.pos + 16 > self.out.len() {
            self.grow();
        }
        let y = !x;
        if y.wrapping_sub(0x0101_0101_0101_0101) & !y & 0x8080_8080_8080_8080 == 0 {
            // No 0xFF anywhere: store the whole word, keep the complete bytes.
            self.out[self.pos..self.pos + 8].copy_from_slice(&x.to_be_bytes());
            self.pos += bytes;
        } else {
            for &b in &x.to_be_bytes()[..bytes] {
                self.out[self.pos] = b;
                self.pos += 1;
                if b == 0xFF {
                    self.out[self.pos] = 0;
                    self.pos += 1;
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self) {
        let len = self.out.len();
        self.out.resize(len + len / 2 + 4096, 0);
    }

    #[inline(always)]
    fn put(&mut self, v: u32, bits: u32) {
        self.add(v as u64, bits);
        self.flush();
    }

    /// Pad with one bits to the next byte boundary and write everything out.
    fn align(&mut self) {
        self.flush();
        let pad = (8 - self.n % 8) % 8;
        if pad > 0 {
            self.put((1u32 << pad) - 1, pad);
        }
    }

    /// Append raw bytes (markers); the stream must be byte aligned.
    fn raw(&mut self, bytes: &[u8]) {
        debug_assert_eq!(self.n, 0);
        while self.pos + bytes.len() + 16 > self.out.len() {
            self.grow();
        }
        self.out[self.pos..self.pos + bytes.len()].copy_from_slice(bytes);
        self.pos += bytes.len();
    }

    fn finish(mut self) -> Vec<u8> {
        self.align();
        self.out.truncate(self.pos);
        self.out
    }
}

/// Per symbol `(code << size) << 8 | (code length + size)`: everything the bit writer
/// needs to append a token's code and value bits in one step.
fn emit_table(codes: &[u32; 1024]) -> Box<[u64; 1024]> {
    let mut t = Box::new([0u64; 1024]);
    for (sym, (e, &c)) in t.iter_mut().zip(codes.iter()).enumerate() {
        let size = sym as u32 & 15;
        *e = (((c >> 8) as u64) << size) << 8 | ((c & 0xff) + size) as u64;
    }
    t
}

/// Entropy code a token list straight into the final stream.
fn emit_tokens(tokens: &[u32], table: &[u64; 1024], wr: &mut StuffWriter) {
    // Two tokens are at most 2 * 27 bits: they fit the accumulator next to the (up to
    // seven) bits left over from the previous flush.
    let mut pairs = tokens.chunks_exact(2);
    for p in &mut pairs {
        let e0 = table[(p[0] >> 16) as usize & 1023];
        let e1 = table[(p[1] >> 16) as usize & 1023];
        wr.add((e0 >> 8) | (p[0] & 0xffff) as u64, (e0 & 0xff) as u32);
        wr.add((e1 >> 8) | (p[1] & 0xffff) as u64, (e1 & 0xff) as u32);
        wr.flush();
    }
    for &t in pairs.remainder() {
        let e = table[(t >> 16) as usize & 1023];
        wr.add((e >> 8) | (t & 0xffff) as u64, (e & 0xff) as u32);
        wr.flush();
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
    dst.planes.resize_with(src.planes.len(), || fffmpeg_core::Plane { data: Default::default(), stride: 0 });
    for (d, s) in dst.planes.iter_mut().zip(src.planes.iter()) {
        d.stride = s.stride;
        let data = d.data.to_mut();
        data.clear();
        data.extend_from_slice(&s.data);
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
        let (ch, cv) = if i == 0 { (hs, vs) } else { (1, 1) };
        let class = (i > 0) as usize;
        let table = class + 2 * limited as usize;
        comps.push(EComp { data: &p.data, stride: p.stride, pw, ph, h: ch, v: cv, class, table });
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
    let Scratch { rows, bits, blocks } = scratch;
    let make_row = |blocks: &mut Vec<QBlock>, (my, r): (usize, &mut RowTokens)| {
        r.tokens.clear();
        r.tokens.reserve(per_row_guess);
        tokenize_row(comps, s, bias, my, mcux, optimal, blocks, r);
    };
    if parallel {
        rows.par_iter_mut().enumerate().for_each_init(Vec::new, make_row);
    } else {
        rows.iter_mut().enumerate().for_each(|r| make_row(blocks, r));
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

    // 4. entropy code the rows (in parallel: every row into its own bit buffer)
    let payload: usize = if parallel {
        let emit = |(r, b): (&RowTokens, &mut RowBits)| emit_row(&r.tokens, codes, b);
        rows.par_iter().zip(bits.par_iter_mut()).for_each(emit);
        bits.iter().map(|b| b.words.len() * 4 + 4).sum()
    } else {
        if optimal {
            // Exact size of the entropy coded data before byte stuffing.
            let nbits: u64 = hist
                .iter()
                .zip(codes.iter())
                .enumerate()
                .map(|(sym, (&n, &c))| n as u64 * ((c & 0xff) + (sym as u32 & 15)) as u64)
                .sum();
            (nbits / 8) as usize + 8
        } else {
            rows.iter().map(|r| r.tokens.len()).sum::<usize>()
        }
    };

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

    let mut wr = StuffWriter::new(out);
    let table = if parallel { None } else { Some(emit_table(codes)) };
    let mut rst = 0u8;
    for my in 0..mcuy {
        if my > 0 && is_restart(my) {
            wr.align();
            wr.raw(&[0xFF, 0xD0 + (rst & 7)]);
            rst = rst.wrapping_add(1);
        }
        match &table {
            // Straight from the tokens into the final stream.
            Some(table) => emit_tokens(&rows[my].tokens, table, &mut wr),
            None => {
                let b = &bits[my];
                for &word in &b.words {
                    wr.put(word, 32);
                }
                if b.tail_bits > 0 {
                    wr.put(b.tail, b.tail_bits);
                }
            }
        }
    }
    let mut out = wr.finish();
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
        let mut w = StuffWriter::new(vec![7]);
        w.put(0xFF, 8);
        w.put(0x1, 3);
        w.put(0xFFFF_FFFF, 32);
        assert_eq!(w.finish(), vec![7, 0xFF, 0, 0x3F, 0xFF, 0, 0xFF, 0, 0xFF, 0, 0xFF, 0]);
        // long runs without and with stuffing, in every bit phase, across buffer growth
        for phase in 0..8u32 {
            let mut w = StuffWriter::new(Vec::new());
            let mut want = Vec::new();
            w.put(0, phase);
            let (mut acc, mut n) = (0u64, phase);
            for i in 0..20_000u32 {
                let (v, bits) = match i % 5 {
                    0 => (0xFFFF, 16),
                    1 => (i & 0x7ff, 11),
                    2 => (0x1FF_FFFF, 27),
                    3 => (i & 1, 1),
                    _ => (0, 5),
                };
                w.add(v as u64, bits);
                if i % 2 == 1 {
                    w.flush();
                }
                acc = (acc << bits) | v as u64;
                n += bits;
                while n >= 8 {
                    n -= 8;
                    let b = (acc >> n) as u8;
                    want.push(b);
                    if b == 0xFF {
                        want.push(0);
                    }
                }
            }
            if n > 0 {
                let b = ((acc << (8 - n)) as u8) | (0xFF >> n);
                want.push(b);
                if b == 0xFF {
                    want.push(0);
                }
            }
            assert_eq!(w.finish(), want, "phase {phase}");
        }
    }
}
