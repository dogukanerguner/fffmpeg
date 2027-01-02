//! JPEG decoder: baseline / extended sequential and progressive DCT, 8-bit.
use std::sync::{Arc, Mutex};

use fffmpeg_core::{
    ColorInfo, ColorMatrix, ColorRange, Error, PictureType, PixelFormat, Plane, Rational, Result, VideoFrame,
};
use rayon::prelude::*;

use crate::dct::{idct_block, idct_block_hint, idct_multipliers};
use crate::huff::{find_marker, BitReader, Corrupt, HuffTable, COMBINED, FAST};
use crate::tables::*;

/// Largest picture (in padded samples of the biggest component) the decoder accepts.
const MAX_SAMPLES: u64 = 1 << 28;

/// Quantisation and Huffman tables; they persist across scans (and, for streams whose
/// tables live in the codec extradata, across pictures).
#[derive(Clone)]
pub(crate) struct Tables {
    /// Zigzag order, as transmitted. All zero = undefined.
    quant: [[u16; 64]; 4],
    quant_set: [bool; 4],
    dc: [Option<Arc<HuffTable>>; 4],
    ac: [Option<Arc<HuffTable>>; 4],
}

impl Tables {
    /// The Annex K Huffman tables pre-installed (MJPEG in AVI usually omits DHT).
    pub(crate) fn standard() -> Tables {
        let mk = |bits: &[u8; 16], vals: &[u8], ac: bool| HuffTable::build(bits, vals, ac).ok().map(Arc::new);
        Tables {
            quant: [[0; 64]; 4],
            quant_set: [false; 4],
            dc: [mk(&STD_DC_LUMA_BITS, &STD_DC_VALS, false), mk(&STD_DC_CHROMA_BITS, &STD_DC_VALS, false), None, None],
            ac: [
                mk(&STD_AC_LUMA_BITS, &STD_AC_LUMA_VALS, true),
                mk(&STD_AC_CHROMA_BITS, &STD_AC_CHROMA_VALS, true),
                None,
                None,
            ],
        }
    }

    /// Pick up DQT / DHT segments from a header-only JPEG fragment (codec extradata).
    pub(crate) fn absorb_extradata(&mut self, data: &[u8]) {
        let mut pos = 0;
        while let Some((at, m)) = find_marker(data, pos) {
            pos = at + 2;
            if m == 0xD8 || m == 0xD9 || (0xD0..=0xD7).contains(&m) || m == 0x01 {
                continue;
            }
            if m == 0xDA || pos + 2 > data.len() {
                break;
            }
            let len = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
            if len < 2 || pos + len > data.len() {
                break;
            }
            let seg = &data[pos + 2..pos + len];
            let _ = match m {
                0xDB => self.parse_dqt(seg),
                0xC4 => self.parse_dht(seg),
                _ => Ok(()),
            };
            pos += len;
        }
    }

    fn parse_dqt(&mut self, mut seg: &[u8]) -> Result<()> {
        while !seg.is_empty() {
            let pq = seg[0] >> 4;
            let tq = (seg[0] & 15) as usize;
            if tq > 3 || pq > 1 {
                return Err(Error::invalid("jpeg: bad DQT"));
            }
            let n = if pq == 1 { 128 } else { 64 };
            if seg.len() < 1 + n {
                return Err(Error::invalid("jpeg: truncated DQT"));
            }
            for k in 0..64 {
                self.quant[tq][k] =
                    if pq == 1 { u16::from_be_bytes([seg[1 + 2 * k], seg[2 + 2 * k]]) } else { seg[1 + k] as u16 };
            }
            self.quant_set[tq] = true;
            seg = &seg[1 + n..];
        }
        Ok(())
    }

    fn parse_dht(&mut self, mut seg: &[u8]) -> Result<()> {
        while !seg.is_empty() {
            if seg.len() < 17 {
                return Err(Error::invalid("jpeg: truncated DHT"));
            }
            let tc = seg[0] >> 4;
            let th = (seg[0] & 15) as usize;
            if tc > 1 || th > 3 {
                return Err(Error::invalid("jpeg: bad DHT"));
            }
            let mut bits = [0u8; 16];
            bits.copy_from_slice(&seg[1..17]);
            let total: usize = bits.iter().map(|&b| b as usize).sum();
            if total > 256 || seg.len() < 17 + total {
                return Err(Error::invalid("jpeg: truncated DHT"));
            }
            let table = Arc::new(HuffTable::build(&bits, &seg[17..17 + total], tc == 1)?);
            if tc == 0 {
                self.dc[th] = Some(table);
            } else {
                self.ac[th] = Some(table);
            }
            seg = &seg[17 + total..];
        }
        Ok(())
    }

    /// Dequantisation multipliers of slot `tq` for [`idct_block`].
    fn idct_quant(&self, tq: usize) -> Result<[i32; 64]> {
        if !self.quant_set[tq] {
            return Err(Error::invalid("jpeg: missing quantisation table"));
        }
        Ok(idct_multipliers(&self.quant[tq]))
    }
}

#[derive(Clone, Copy, Default)]
struct Comp {
    id: u8,
    h: usize,
    v: usize,
    tq: usize,
    /// Blocks per row / column of the padded (MCU aligned) component.
    bw: usize,
    bh: usize,
    /// Blocks per row / column that really carry picture data (non-interleaved scans).
    nbw: usize,
    nbh: usize,
}

struct FrameInfo {
    width: usize,
    height: usize,
    progressive: bool,
    comps: Vec<Comp>,
    hmax: usize,
    vmax: usize,
    mcux: usize,
    mcuy: usize,
}

struct ScanInfo {
    /// (component index, DC table, AC table)
    comps: Vec<(usize, usize, usize)>,
    ss: usize,
    se: usize,
    ah: u32,
    al: u32,
}

/// Basic properties of a JPEG picture, read from its headers only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageInfo {
    pub width: usize,
    pub height: usize,
    /// The pixel format [`crate::decode`] will produce.
    pub pix_fmt: PixelFormat,
    pub progressive: bool,
    pub components: usize,
}

/// Read the picture header (up to the first scan) without decoding.
pub fn probe_info(data: &[u8]) -> Result<ImageInfo> {
    let mut d = Dec::new(data, &Tables::empty(), false);
    d.headers_only = true;
    let _ = d.run();
    let f = d.frame.as_ref().ok_or_else(|| Error::invalid("jpeg: no frame header found"))?;
    Ok(ImageInfo {
        width: f.width,
        height: f.height,
        pix_fmt: d.output_layout()?.0,
        progressive: f.progressive,
        components: f.comps.len(),
    })
}

impl Tables {
    fn empty() -> Tables {
        // Header probing needs no Huffman tables.
        Tables {
            quant: [[0; 64]; 4],
            quant_set: [false; 4],
            dc: [None, None, None, None],
            ac: [None, None, None, None],
        }
    }
}

/// How the decoded components map to the output frame.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Layout {
    /// Planes are used as decoded.
    Direct,
    /// Three components that need replication to full resolution (YCbCr).
    Upsample444,
    /// Three RGB components -> planar GBR.
    Rgb,
    /// Four components, Adobe CMYK (inverted) -> planar GBR.
    Cmyk,
    /// Four components, Adobe YCCK -> planar GBR.
    Ycck,
}

struct Dec<'a> {
    data: &'a [u8],
    tables: Tables,
    parallel: bool,
    headers_only: bool,
    frame: Option<FrameInfo>,
    restart_interval: usize,
    adobe_transform: Option<u8>,
    sar: Rational,
    /// Decoded sample planes (padded), one per component.
    planes: Vec<Vec<u8>>,
    /// Whole picture coefficient storage (progressive / multi-scan pictures).
    coefs: Vec<Vec<i16>>,
    quants: [Option<[i32; 64]>; 4],
    scans: usize,
    /// The single interleaved baseline scan was decoded straight into `planes`.
    streamed: bool,
}

/// Decode one JPEG picture.
pub(crate) fn decode_image(data: &[u8], base: &Tables, parallel: bool) -> Result<VideoFrame> {
    let mut d = Dec::new(data, base, parallel);
    let r = d.run();
    if d.scans == 0 {
        return Err(match r {
            Err(e) => e,
            Ok(()) => Error::invalid("jpeg: no image data"),
        });
    }
    // At least one scan was (partially) decoded: deliver what we have, like ffmpeg does.
    d.finish()
}

impl<'a> Dec<'a> {
    fn new(data: &'a [u8], base: &Tables, parallel: bool) -> Dec<'a> {
        Dec {
            data,
            tables: base.clone(),
            parallel,
            headers_only: false,
            frame: None,
            restart_interval: 0,
            adobe_transform: None,
            sar: Rational::new(1, 1),
            planes: Vec::new(),
            coefs: Vec::new(),
            quants: [None; 4],
            scans: 0,
            streamed: false,
        }
    }

    fn run(&mut self) -> Result<()> {
        let data = self.data;
        // Locate SOI (tolerate leading garbage).
        let mut pos = match data.windows(2).position(|w| w == [0xFF, 0xD8]) {
            Some(p) => p + 2,
            None => return Err(Error::invalid("jpeg: no SOI marker")),
        };
        loop {
            let (at, m) = match find_marker(data, pos) {
                Some(x) => x,
                None => break,
            };
            pos = at + 2;
            match m {
                0xD8 => {
                    if self.scans > 0 {
                        break;
                    }
                    continue;
                }
                0xD9 => break,
                0xD0..=0xD7 | 0x01 => continue,
                _ => {}
            }
            if pos + 2 > data.len() {
                return Err(Error::invalid("jpeg: truncated marker segment"));
            }
            let len = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
            if len < 2 || pos + len > data.len() {
                return Err(Error::invalid("jpeg: truncated marker segment"));
            }
            let seg = &data[pos + 2..pos + len];
            let after = pos + len;
            match m {
                0xC0 | 0xC1 | 0xC2 => self.parse_sof(seg, m == 0xC2)?,
                0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => {
                    return Err(Error::unsupported(format!(
                        "jpeg: SOF{} (lossless / hierarchical / arithmetic coding) is not supported",
                        m - 0xC0
                    )))
                }
                0xCC => return Err(Error::unsupported("jpeg: arithmetic coding is not supported")),
                0xC4 => self.tables.parse_dht(seg)?,
                0xDB => self.tables.parse_dqt(seg)?,
                0xDD => {
                    if seg.len() < 2 {
                        return Err(Error::invalid("jpeg: bad DRI"));
                    }
                    self.restart_interval = u16::from_be_bytes([seg[0], seg[1]]) as usize;
                }
                0xE0 => self.parse_app0(seg),
                0xEE => {
                    if seg.len() >= 12 && &seg[..5] == b"Adobe" {
                        self.adobe_transform = Some(seg[11]);
                    }
                }
                0xDA => {
                    if self.headers_only {
                        return Ok(());
                    }
                    let scan = self.parse_sos(seg)?;
                    pos = self.decode_scan(after, &scan)?;
                    if self.streamed {
                        break;
                    }
                    continue;
                }
                _ => {}
            }
            pos = after;
        }
        Ok(())
    }

    fn parse_app0(&mut self, seg: &[u8]) {
        if seg.len() >= 12 && &seg[..5] == b"JFIF\0" {
            let xd = u16::from_be_bytes([seg[8], seg[9]]) as i64;
            let yd = u16::from_be_bytes([seg[10], seg[11]]) as i64;
            if xd > 0 && yd > 0 {
                self.sar = Rational::new(xd, yd).reduced();
            }
        }
    }

    fn parse_sof(&mut self, seg: &[u8], progressive: bool) -> Result<()> {
        if self.frame.is_some() {
            return Err(Error::invalid("jpeg: multiple frame headers"));
        }
        if seg.len() < 6 {
            return Err(Error::invalid("jpeg: truncated SOF"));
        }
        let precision = seg[0];
        let height = u16::from_be_bytes([seg[1], seg[2]]) as usize;
        let width = u16::from_be_bytes([seg[3], seg[4]]) as usize;
        let n = seg[5] as usize;
        if precision != 8 {
            return Err(Error::unsupported(format!("jpeg: {precision}-bit samples are not supported")));
        }
        if width == 0 || height == 0 {
            return Err(Error::invalid("jpeg: zero picture size (DNL is not supported)"));
        }
        if !(n == 1 || n == 3 || n == 4) {
            return Err(Error::unsupported(format!("jpeg: {n} components are not supported")));
        }
        if seg.len() < 6 + 3 * n {
            return Err(Error::invalid("jpeg: truncated SOF"));
        }
        let mut comps = Vec::with_capacity(n);
        for i in 0..n {
            let c = &seg[6 + 3 * i..9 + 3 * i];
            let (h, v) = ((c[1] >> 4) as usize, (c[1] & 15) as usize);
            let tq = c[2] as usize;
            if !(1..=4).contains(&h) || !(1..=4).contains(&v) || tq > 3 {
                return Err(Error::invalid("jpeg: bad component parameters"));
            }
            if comps.iter().any(|o: &Comp| o.id == c[0]) {
                return Err(Error::invalid("jpeg: duplicate component id"));
            }
            comps.push(Comp { id: c[0], h, v, tq, ..Default::default() });
        }
        if n == 1 {
            // A single component is never interleaved: its sampling factors are irrelevant.
            comps[0].h = 1;
            comps[0].v = 1;
        }
        let hmax = comps.iter().map(|c| c.h).max().unwrap_or(1);
        let vmax = comps.iter().map(|c| c.v).max().unwrap_or(1);
        let mcux = width.div_ceil(8 * hmax);
        let mcuy = height.div_ceil(8 * vmax);
        if (mcux * 8 * hmax) as u64 * (mcuy * 8 * vmax) as u64 > MAX_SAMPLES {
            return Err(Error::invalid("jpeg: picture too large"));
        }
        let mut blocks = 0u64;
        for c in comps.iter_mut() {
            c.bw = mcux * c.h;
            c.bh = mcuy * c.v;
            c.nbw = (width * c.h).div_ceil(hmax).div_ceil(8);
            c.nbh = (height * c.v).div_ceil(vmax).div_ceil(8);
            blocks += (c.bw * c.bh) as u64;
        }
        // Every block costs at least a bit or two; refuse big headers that promise absurdly
        // more picture than there is data (pictures up to 16 MP are always attempted, so
        // heavily truncated files still decode as far as they go).
        if blocks > (1 << 18) && blocks > (self.data.len() as u64).saturating_mul(8) {
            return Err(Error::invalid("jpeg: picture size is implausible for the amount of data"));
        }
        self.frame = Some(FrameInfo { width, height, progressive, comps, hmax, vmax, mcux, mcuy });
        Ok(())
    }

    fn parse_sos(&mut self, seg: &[u8]) -> Result<ScanInfo> {
        let frame = self.frame.as_ref().ok_or_else(|| Error::invalid("jpeg: SOS before SOF"))?;
        if seg.is_empty() {
            return Err(Error::invalid("jpeg: truncated SOS"));
        }
        let ns = seg[0] as usize;
        if !(1..=4).contains(&ns) || seg.len() < 1 + 2 * ns + 3 {
            return Err(Error::invalid("jpeg: bad SOS"));
        }
        let mut comps = Vec::with_capacity(ns);
        for i in 0..ns {
            let id = seg[1 + 2 * i];
            let t = seg[2 + 2 * i];
            let ci = frame
                .comps
                .iter()
                .position(|c| c.id == id)
                .ok_or_else(|| Error::invalid("jpeg: scan references an unknown component"))?;
            if comps.iter().any(|&(c, _, _)| c == ci) {
                return Err(Error::invalid("jpeg: component listed twice in a scan"));
            }
            let (td, ta) = ((t >> 4) as usize, (t & 15) as usize);
            if td > 3 || ta > 3 {
                return Err(Error::invalid("jpeg: bad table selector"));
            }
            comps.push((ci, td, ta));
        }
        let p = &seg[1 + 2 * ns..];
        let (mut ss, mut se, mut ah, mut al) = (p[0] as usize, p[1] as usize, (p[2] >> 4) as u32, (p[2] & 15) as u32);
        if frame.progressive {
            if ss > se || se > 63 || ah > 13 || al > 13 {
                return Err(Error::invalid("jpeg: bad progressive scan parameters"));
            }
            if ss == 0 && se != 0 {
                return Err(Error::invalid("jpeg: progressive DC scan with AC coefficients"));
            }
            if ss > 0 && ns != 1 {
                return Err(Error::invalid("jpeg: interleaved progressive AC scan"));
            }
        } else {
            ss = 0;
            se = 63;
            ah = 0;
            al = 0;
        }
        if ns > 1 {
            let per_mcu: usize = comps.iter().map(|&(ci, _, _)| frame.comps[ci].h * frame.comps[ci].v).sum();
            if per_mcu > 10 {
                return Err(Error::invalid("jpeg: too many blocks per MCU"));
            }
        }
        Ok(ScanInfo { comps, ss, se, ah, al })
    }

    fn dc_table(&self, i: usize) -> Result<Arc<HuffTable>> {
        self.tables.dc[i].clone().ok_or_else(|| Error::invalid("jpeg: missing DC Huffman table"))
    }
    fn ac_table(&self, i: usize) -> Result<Arc<HuffTable>> {
        self.tables.ac[i].clone().ok_or_else(|| Error::invalid("jpeg: missing AC Huffman table"))
    }

    /// Decode the entropy coded segment starting at `start`; returns the position where
    /// marker parsing should resume.
    fn decode_scan(&mut self, start: usize, scan: &ScanInfo) -> Result<usize> {
        let frame = self.frame.as_ref().ok_or_else(|| Error::invalid("jpeg: SOS before SOF"))?;
        let all = scan.comps.len() == frame.comps.len();
        if !frame.progressive && all && self.scans == 0 {
            self.scan_streaming(start, scan)
        } else {
            self.scan_buffered(start, scan)
        }
    }

    // ---------------------------------------------------------------------------------
    // Single interleaved baseline scan: decode straight into the sample planes.

    fn scan_streaming(&mut self, start: usize, scan: &ScanInfo) -> Result<usize> {
        let frame = self.frame.as_ref().unwrap();
        let data = self.data;
        let (mcux, mcuy) = (frame.mcux, frame.mcuy);
        let mut tabs = Vec::with_capacity(scan.comps.len());
        for &(ci, td, ta) in &scan.comps {
            tabs.push((self.dc_table(td)?, self.ac_table(ta)?, self.tables.idct_quant(frame.comps[ci].tq)?, ci));
        }
        let mut sc: Vec<SComp> = Vec::with_capacity(tabs.len());
        let mut off = 0;
        let mut mcu_off = 0;
        for (dc, ac, q, ci) in tabs.iter() {
            let c = &frame.comps[*ci];
            sc.push(SComp { dc, ac, q, ci: *ci, h: c.h, v: c.v, bw: c.bw, off, mcu_off });
            off += c.v * c.bw * 64;
            mcu_off += c.h * c.v;
        }
        let row_len = off;
        let bpm = mcu_off;
        let mut planes: Vec<Vec<u8>> = frame.comps.iter().map(|c| vec![0u8; c.bw * 8 * c.bh * 8]).collect();
        let total_mcus = mcux * mcuy;
        let ri = self.restart_interval;
        let big = self.parallel && total_mcus >= 512 && mcuy >= 4;
        let end;

        if big && ri > 0 && total_mcus >= 4 * ri {
            // Restart intervals are independent: decode them concurrently.
            let mut starts = vec![start];
            let mut p = start;
            loop {
                match find_marker(data, p) {
                    Some((at, m)) if (0xD0..=0xD7).contains(&m) => {
                        starts.push(at + 2);
                        p = at + 2;
                    }
                    Some((at, _)) => {
                        end = at;
                        break;
                    }
                    None => {
                        end = data.len();
                        break;
                    }
                }
            }
            let n_int = total_mcus.div_ceil(ri);
            let sc_ref = &sc;
            let starts_ref = &starts;
            let intervals: Vec<Vec<i16>> = (0..n_int)
                .into_par_iter()
                .map(|i| {
                    let n = ri.min(total_mcus - i * ri);
                    let mut buf = vec![0i16; n * bpm * 64];
                    if let Some(&s) = starts_ref.get(i) {
                        let stop = starts_ref.get(i + 1).map_or(end, |e| e - 2);
                        let mut br = BitReader::new(&data[..stop], s);
                        let mut pred = [0i32; 4];
                        'mcus: for mcu in buf.chunks_exact_mut(bpm * 64) {
                            let mut blocks = mcu.chunks_exact_mut(64);
                            for (i, c) in sc_ref.iter().enumerate() {
                                for _ in 0..c.h * c.v {
                                    let blk: &mut [i16; 64] = blocks.next().unwrap().try_into().unwrap();
                                    if decode_block(&mut br, c.dc, c.ac, &mut pred[i], blk).is_err() {
                                        break 'mcus;
                                    }
                                }
                            }
                            if br.overrun() {
                                break;
                            }
                        }
                    }
                    buf
                })
                .collect();
            let intervals = &intervals;
            let mut rows = split_rows(&mut planes, frame);
            rows.par_iter_mut().enumerate().for_each(|(my, outs)| {
                for c in sc_ref.iter() {
                    let out = &mut *outs[c.ci];
                    let stride = c.bw * 8;
                    for mx in 0..mcux {
                        let mcu = my * mcux + mx;
                        let ib = &intervals[mcu / ri];
                        let base = (mcu % ri) * bpm + c.mcu_off;
                        for by in 0..c.v {
                            for bx in 0..c.h {
                                let o = (base + by * c.h + bx) * 64;
                                let blk: &[i16; 64] = ib[o..o + 64].try_into().unwrap();
                                idct_block(blk, c.q, &mut out[by * 8 * stride + (mx * c.h + bx) * 8..], stride);
                            }
                        }
                    }
                }
            });
        } else {
            let mut br = BitReader::new(data, start);
            let mut st = EntropyState { pred: [0; 4], ri, to_restart: ri, mcus_left: total_mcus };
            let mut failed_after: Option<usize> = None;
            if big {
                let pool: Mutex<Vec<RowBuf>> = Mutex::new(Vec::new());
                let pool = &pool;
                let sc_ref = &sc;
                let mut rows = split_rows(&mut planes, frame).into_iter();
                rayon::scope(|s| {
                    for my in 0..mcuy {
                        let mut buf =
                            pool.lock().ok().and_then(|mut p| p.pop()).unwrap_or_else(|| RowBuf::new(row_len / 64));
                        let ok = decode_mcu_row(&mut br, sc_ref, &mut buf, mcux, &mut st);
                        let outs = match rows.next() {
                            Some(o) => o,
                            None => break,
                        };
                        s.spawn(move |_| {
                            let mut outs = outs;
                            for c in sc_ref.iter() {
                                buf.idct_band(c, &mut *outs[c.ci]);
                            }
                            if let Ok(mut p) = pool.lock() {
                                p.push(buf);
                            }
                        });
                        if !ok {
                            failed_after = Some(my + 1);
                            break;
                        }
                    }
                });
            } else {
                let mut buf = RowBuf::new(row_len / 64);
                for my in 0..mcuy {
                    let ok = decode_mcu_row(&mut br, &sc, &mut buf, mcux, &mut st);
                    for c in sc.iter() {
                        let stride = c.bw * 8;
                        buf.idct_band(c, &mut planes[c.ci][my * c.v * 8 * stride..(my + 1) * c.v * 8 * stride]);
                    }
                    if !ok {
                        failed_after = Some(my + 1);
                        break;
                    }
                }
            }
            if let Some(rows_done) = failed_after {
                fffmpeg_core::flog::damage("mjpeg", &format!("damaged data in macroblock row {}", rows_done - 1));
                // Neutral grey for everything that could not be decoded.
                for c in sc.iter() {
                    let from = rows_done * c.v * 8 * c.bw * 8;
                    if let Some(rest) = planes[c.ci].get_mut(from..) {
                        rest.fill(128);
                    }
                }
            }
            end = br.byte_pos();
        }
        drop(sc);
        self.planes = planes;
        self.streamed = true;
        self.scans += 1;
        Ok(end)
    }

    // ---------------------------------------------------------------------------------
    // Progressive and multi-scan pictures: accumulate coefficients, transform at the end.

    fn scan_buffered(&mut self, start: usize, scan: &ScanInfo) -> Result<usize> {
        let frame = self.frame.as_ref().unwrap();
        let progressive = frame.progressive;
        let mode = if !progressive {
            Mode::Baseline
        } else if scan.ss == 0 {
            if scan.ah == 0 {
                Mode::DcFirst
            } else {
                Mode::DcRefine
            }
        } else if scan.ah == 0 {
            Mode::AcFirst
        } else {
            Mode::AcRefine
        };
        // Resolve the tables this scan needs.
        let mut tabs: Vec<(Option<Arc<HuffTable>>, Option<Arc<HuffTable>>)> = Vec::new();
        for &(_, td, ta) in &scan.comps {
            let dc = match mode {
                Mode::Baseline | Mode::DcFirst => Some(self.dc_table(td)?),
                _ => None,
            };
            let ac = match mode {
                Mode::Baseline | Mode::AcFirst | Mode::AcRefine => Some(self.ac_table(ta)?),
                _ => None,
            };
            tabs.push((dc, ac));
        }
        for &(ci, _, _) in &scan.comps {
            if self.quants[ci].is_none() {
                self.quants[ci] = Some(self.tables.idct_quant(frame.comps[ci].tq)?);
            }
        }
        if self.coefs.is_empty() {
            self.coefs = frame.comps.iter().map(|c| vec![0i16; c.bw * c.bh * 64]).collect();
        }
        let mut coefs = std::mem::take(&mut self.coefs);
        let mut br = BitReader::new(self.data, start);
        let ri = self.restart_interval;
        let interleaved = scan.comps.len() > 1;
        let (cols, rows) = if interleaved {
            (frame.mcux, frame.mcuy)
        } else {
            let c = &frame.comps[scan.comps[0].0];
            (c.nbw, c.nbh)
        };
        let mut pred = [0i32; 4];
        let mut eobrun = 0u32;
        let mut to_restart = ri;
        let mut left = cols * rows;
        let p = BlockParams { ss: scan.ss, se: scan.se, al: scan.al };
        'scan: for y in 0..rows {
            for x in 0..cols {
                for (i, &(ci, _, _)) in scan.comps.iter().enumerate() {
                    let c = &frame.comps[ci];
                    let (nh, nv) = if interleaved { (c.h, c.v) } else { (1, 1) };
                    let (dc, ac) = (tabs[i].0.as_deref(), tabs[i].1.as_deref());
                    for by in 0..nv {
                        for bx in 0..nh {
                            let idx = (y * nv + by) * c.bw + x * nh + bx;
                            let blk: &mut [i16; 64] = match coefs[ci].get_mut(idx * 64..idx * 64 + 64) {
                                Some(b) => b.try_into().unwrap(),
                                None => break 'scan,
                            };
                            let r = match (mode, dc, ac) {
                                (Mode::Baseline, Some(dc), Some(ac)) => {
                                    decode_block(&mut br, dc, ac, &mut pred[i], blk).map(|_| ())
                                }
                                (Mode::DcFirst, Some(dc), _) => decode_dc_first(&mut br, dc, &mut pred[i], blk, &p),
                                (Mode::DcRefine, _, _) => {
                                    if br.get_bit() {
                                        blk[0] |= (1i32 << p.al) as i16;
                                    }
                                    Ok(())
                                }
                                (Mode::AcFirst, _, Some(ac)) => decode_ac_first(&mut br, ac, blk, &p, &mut eobrun),
                                (Mode::AcRefine, _, Some(ac)) => decode_ac_refine(&mut br, ac, blk, &p, &mut eobrun),
                                _ => Err(Corrupt),
                            };
                            if r.is_err() {
                                break 'scan;
                            }
                        }
                    }
                }
                if br.overrun() {
                    break 'scan;
                }
                left -= 1;
                if ri > 0 {
                    to_restart -= 1;
                    if to_restart == 0 && left > 0 {
                        if !br.restart() {
                            break 'scan;
                        }
                        pred = [0; 4];
                        eobrun = 0;
                        to_restart = ri;
                    }
                }
            }
        }
        self.coefs = coefs;
        self.scans += 1;
        Ok(br.byte_pos())
    }

    /// Inverse transform the accumulated coefficients of every component.
    fn transform_buffered(&mut self) {
        let frame = match self.frame.as_ref() {
            Some(f) => f,
            None => return,
        };
        let parallel = self.parallel && frame.mcux * frame.mcuy >= 256;
        let mut planes = Vec::with_capacity(frame.comps.len());
        for (ci, c) in frame.comps.iter().enumerate() {
            let stride = c.bw * 8;
            let mut plane = vec![0u8; stride * c.bh * 8];
            match (self.quants[ci].as_ref(), self.coefs.get(ci)) {
                (Some(q), Some(co)) if stride > 0 => {
                    if parallel {
                        plane
                            .par_chunks_mut(stride * 8)
                            .zip(co.par_chunks(c.bw * 64))
                            .for_each(|(out, cf)| idct_band(cf, c.bw, q, out, stride));
                    } else {
                        idct_band(co, c.bw, q, &mut plane, stride);
                    }
                }
                _ => plane.fill(128),
            }
            planes.push(plane);
        }
        self.planes = planes;
        self.coefs = Vec::new();
    }

    /// Output pixel format and component mapping.
    fn output_layout(&self) -> Result<(PixelFormat, Layout)> {
        let f = self.frame.as_ref().ok_or_else(|| Error::invalid("jpeg: no frame header found"))?;
        let ids: Vec<u8> = f.comps.iter().map(|c| c.id).collect();
        match f.comps.len() {
            1 => Ok((PixelFormat::Gray8, Layout::Direct)),
            3 => {
                let rgb = match self.adobe_transform {
                    Some(0) => true,
                    Some(_) => false,
                    None => ids == [b'R', b'G', b'B'],
                };
                if rgb {
                    return Ok((PixelFormat::Gbrp, Layout::Rgb));
                }
                let (y, cb, cr) = (&f.comps[0], &f.comps[1], &f.comps[2]);
                let regular = y.h == f.hmax
                    && y.v == f.vmax
                    && cb.h == cr.h
                    && cb.v == cr.v
                    && f.hmax % cb.h == 0
                    && f.vmax % cb.v == 0;
                if regular {
                    let fmt = match (f.hmax / cb.h, f.vmax / cb.v) {
                        (1, 1) => Some(PixelFormat::Yuv444p),
                        (2, 1) => Some(PixelFormat::Yuv422p),
                        (1, 2) => Some(PixelFormat::Yuv440p),
                        (2, 2) => Some(PixelFormat::Yuv420p),
                        (4, 1) => Some(PixelFormat::Yuv411p),
                        (4, 4) => Some(PixelFormat::Yuv410p),
                        _ => None,
                    };
                    if let Some(fmt) = fmt {
                        return Ok((fmt, Layout::Direct));
                    }
                }
                Ok((PixelFormat::Yuv444p, Layout::Upsample444))
            }
            4 => Ok((PixelFormat::Gbrp, if self.adobe_transform == Some(2) { Layout::Ycck } else { Layout::Cmyk })),
            n => Err(Error::unsupported(format!("jpeg: {n} components are not supported"))),
        }
    }

    fn finish(mut self) -> Result<VideoFrame> {
        if !self.streamed {
            self.transform_buffered();
        }
        let (format, layout) = self.output_layout()?;
        let f = self.frame.as_ref().ok_or_else(|| Error::invalid("jpeg: no frame header found"))?;
        let (w, h) = (f.width, f.height);
        if self.planes.len() != f.comps.len() {
            return Err(Error::invalid("jpeg: no image data"));
        }
        let mut src = std::mem::take(&mut self.planes);
        let planes: Vec<Plane> = match layout {
            Layout::Direct => src
                .drain(..)
                .enumerate()
                .map(|(i, mut data)| {
                    let stride = f.comps[i].bw * 8;
                    data.truncate(stride * format.plane_height(i, h));
                    Plane { data: data.into(), stride }
                })
                .collect(),
            _ => {
                let full: Vec<Vec<u8>> = src
                    .iter()
                    .zip(f.comps.iter())
                    .map(|(p, c)| upsample_full(p, c.bw * 8, c.h, c.v, f.hmax, f.vmax, w, h))
                    .collect();
                let mk = |data: Vec<u8>| Plane { data: data.into(), stride: w };
                match layout {
                    Layout::Upsample444 => full.into_iter().map(mk).collect(),
                    Layout::Rgb => {
                        let mut it = full.into_iter();
                        let (r, g, b) = (it.next().unwrap(), it.next().unwrap(), it.next().unwrap());
                        vec![mk(g), mk(b), mk(r)]
                    }
                    _ => {
                        let n = w * h;
                        let (mut r, mut g, mut b) = (vec![0u8; n], vec![0u8; n], vec![0u8; n]);
                        let k = &full[3];
                        for i in 0..n {
                            let (c0, c1, c2) = (full[0][i] as i32, full[1][i] as i32, full[2][i] as i32);
                            let (rr, gg, bb) = if layout == Layout::Ycck {
                                let (cb, cr) = (c1 - 128, c2 - 128);
                                (
                                    (c0 + ((91881 * cr + 32768) >> 16)).clamp(0, 255),
                                    (c0 - ((22554 * cb + 46802 * cr + 32768) >> 16)).clamp(0, 255),
                                    (c0 + ((116130 * cb + 32768) >> 16)).clamp(0, 255),
                                )
                            } else {
                                (c0, c1, c2)
                            };
                            let kk = k[i] as i32;
                            r[i] = ((rr * kk + 127) / 255) as u8;
                            g[i] = ((gg * kk + 127) / 255) as u8;
                            b[i] = ((bb * kk + 127) / 255) as u8;
                        }
                        vec![mk(g), mk(b), mk(r)]
                    }
                }
            }
        };
        let color = if format == PixelFormat::Gbrp {
            ColorInfo { range: ColorRange::Full, ..ColorInfo::UNSPECIFIED }
        } else {
            ColorInfo { range: ColorRange::Full, matrix: ColorMatrix::Bt601, ..ColorInfo::UNSPECIFIED }
        };
        Ok(VideoFrame {
            alpha: Default::default(),
            format,
            width: w,
            height: h,
            planes,
            pts: None,
            duration: 0,
            time_base: Rational::new(1, 25),
            key: true,
            pict_type: PictureType::I,
            color,
            chroma_loc: 2,
            field: 0,
            hold_us: 0,
            sar: self.sar,
            metadata: None,
            hints: None,
            hdr: None,
        })
    }
}

/// Nearest-neighbour replication of a padded component plane to the full picture size.
fn upsample_full(
    src: &[u8],
    stride: usize,
    ch: usize,
    cv: usize,
    hmax: usize,
    vmax: usize,
    w: usize,
    h: usize,
) -> Vec<u8> {
    let mut out = vec![0u8; w * h];
    if stride == 0 {
        return out;
    }
    let rows = src.len() / stride;
    for (y, orow) in out.chunks_exact_mut(w.max(1)).enumerate() {
        let sy = (y * cv / vmax).min(rows.saturating_sub(1));
        let srow = &src[sy * stride..(sy + 1) * stride];
        if ch == hmax {
            orow.copy_from_slice(&srow[..w]);
        } else {
            for (x, o) in orow.iter_mut().enumerate() {
                *o = srow[(x * ch / hmax).min(stride - 1)];
            }
        }
    }
    out
}

/// Split every plane into per-MCU-row bands: `result[mcu_row][component]`.
fn split_rows<'p>(planes: &'p mut [Vec<u8>], frame: &FrameInfo) -> Vec<Vec<&'p mut [u8]>> {
    let mut rows: Vec<Vec<&'p mut [u8]>> = (0..frame.mcuy).map(|_| Vec::with_capacity(planes.len())).collect();
    for (plane, c) in planes.iter_mut().zip(frame.comps.iter()) {
        let band = (c.v * 8 * c.bw * 8).max(1);
        for (row, chunk) in rows.iter_mut().zip(plane.chunks_mut(band)) {
            row.push(chunk);
        }
    }
    rows
}

/// A component of the interleaved baseline scan.
struct SComp<'t> {
    dc: &'t HuffTable,
    ac: &'t HuffTable,
    q: &'t [i32; 64],
    ci: usize,
    h: usize,
    v: usize,
    bw: usize,
    /// Offset of this component's band inside the MCU row coefficient buffer.
    off: usize,
    /// Index of this component's first block inside an MCU.
    mcu_off: usize,
}

struct EntropyState {
    pred: [i32; 4],
    ri: usize,
    to_restart: usize,
    mcus_left: usize,
}

/// Inverse transform a band of blocks (`bw` blocks per row) into `out`.
fn idct_band(coefs: &[i16], bw: usize, q: &[i32; 64], out: &mut [u8], stride: usize) {
    if bw == 0 {
        return;
    }
    for (crow, orow) in coefs.chunks_exact(bw * 64).zip(out.chunks_exact_mut(stride * 8)) {
        for (bx, blk) in crow.chunks_exact(64).enumerate() {
            let blk: &[i16; 64] = blk.try_into().unwrap();
            idct_block(blk, q, &mut orow[bx * 8..], stride);
        }
    }
}

/// Coefficients of one MCU row plus, per block, the zigzag index of its last non-zero
/// coefficient. Invariant between rows: all AC coefficients are zero.
struct RowBuf {
    coefs: Vec<i16>,
    last: Vec<u8>,
}

impl RowBuf {
    fn new(blocks: usize) -> RowBuf {
        RowBuf { coefs: vec![0i16; blocks * 64], last: vec![0u8; blocks] }
    }

    /// Transform the band of component `c` into `out` and restore the all-zero invariant.
    fn idct_band(&mut self, c: &SComp, out: &mut [u8]) {
        let stride = c.bw * 8;
        if stride == 0 {
            return;
        }
        let n = c.v * c.bw;
        let coefs = &mut self.coefs[c.off..c.off + n * 64];
        let last = &self.last[c.off / 64..c.off / 64 + n];
        for ((crow, lrow), orow) in
            coefs.chunks_exact_mut(c.bw * 64).zip(last.chunks_exact(c.bw)).zip(out.chunks_exact_mut(stride * 8))
        {
            for (bx, (blk, &l)) in crow.chunks_exact_mut(64).zip(lrow.iter()).enumerate() {
                let blk: &mut [i16; 64] = blk.try_into().unwrap();
                idct_block_hint(blk, l, c.q, &mut orow[bx * 8..], stride);
                if l != 0 {
                    *blk = [0i16; 64];
                }
            }
        }
    }
}

/// Entropy decode one row of MCUs into the row buffer. False on corrupt data (the
/// blocks that were not decoded are cleared).
fn decode_mcu_row(br: &mut BitReader, comps: &[SComp], row: &mut RowBuf, mcux: usize, st: &mut EntropyState) -> bool {
    for mx in 0..mcux {
        let mut ok = true;
        'mcu: for (i, c) in comps.iter().enumerate() {
            for by in 0..c.v {
                for bx in 0..c.h {
                    let idx = c.off / 64 + by * c.bw + mx * c.h + bx;
                    let blk: &mut [i16; 64] = (&mut row.coefs[idx * 64..idx * 64 + 64]).try_into().unwrap();
                    match decode_block(br, c.dc, c.ac, &mut st.pred[i], blk) {
                        Ok(l) => row.last[idx] = l,
                        Err(_) => {
                            ok = false;
                            break 'mcu;
                        }
                    }
                }
            }
        }
        if ok && br.overrun() {
            ok = false;
        }
        if ok {
            st.mcus_left -= 1;
            if st.ri > 0 {
                st.to_restart -= 1;
                if st.to_restart == 0 && st.mcus_left > 0 {
                    ok = br.restart();
                    st.pred = [0; 4];
                    st.to_restart = st.ri;
                    if !ok {
                        // The marker is missing; the MCUs up to here are fine.
                        clear_from(comps, row, mx + 1, mcux);
                        return false;
                    }
                }
            }
        } else {
            clear_from(comps, row, mx, mcux);
            return false;
        }
    }
    true
}

/// Reset the blocks of MCUs `from..mcux` (neutral grey after the transform).
fn clear_from(comps: &[SComp], row: &mut RowBuf, from: usize, mcux: usize) {
    for mx in from..mcux {
        for c in comps {
            for by in 0..c.v {
                for bx in 0..c.h {
                    let idx = c.off / 64 + by * c.bw + mx * c.h + bx;
                    row.coefs[idx * 64..idx * 64 + 64].fill(0);
                    row.last[idx] = 0;
                }
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Baseline,
    DcFirst,
    DcRefine,
    AcFirst,
    AcRefine,
}

struct BlockParams {
    ss: usize,
    se: usize,
    al: u32,
}

/// Sequential (baseline) block: T.81 F.2.2. The AC part of the block must be zero.
/// Returns the zigzag index of the last coefficient written.
#[inline(always)]
fn decode_block(
    br: &mut BitReader,
    dc: &HuffTable,
    ac: &HuffTable,
    pred: &mut i32,
    block: &mut [i16; 64],
) -> std::result::Result<u8, Corrupt> {
    br.fill();
    let e = dc.fast[br.peek(FAST) as usize];
    if e & COMBINED != 0 {
        br.consume(e & 0x3f);
        *pred = pred.wrapping_add((e >> 16) as i16 as i32);
    } else {
        let s = if e != 0 {
            br.consume(e & 0x3f);
            (e >> 8) & 0xff
        } else {
            dc.decode_slow(br)?
        };
        if s != 0 {
            if s > 15 {
                return Err(Corrupt);
            }
            *pred = pred.wrapping_add(br.receive_extend(s));
        }
    }
    block[0] = *pred as i16;
    let lut = &*ac.fast;
    let mut k = 1usize;
    let mut last = 0usize;
    'ac: while k < 64 {
        // At least 56 bits from here: enough for one long symbol (31 bits) or for
        // three "combined" ones (at most FAST bits each).
        br.fill();
        let mut e = lut[br.peek(FAST) as usize];
        if e & COMBINED != 0 {
            for _ in 0..3 {
                br.consume(e & 0x3f);
                k += ((e >> 8) & 0x7f) as usize;
                if k > 63 {
                    break 'ac;
                }
                block[(ZIGZAG_T[k] & 63) as usize] = (e >> 16) as i16;
                last = k;
                k += 1;
                if k > 63 {
                    break 'ac;
                }
                e = lut[br.peek(FAST) as usize];
                if e & COMBINED == 0 {
                    break;
                }
            }
            continue;
        }
        let sym = if e != 0 {
            br.consume(e & 0x3f);
            (e >> 8) & 0xff
        } else {
            ac.decode_slow(br)?
        };
        let (r, s) = ((sym >> 4) as usize, sym & 15);
        if s == 0 {
            if r != 15 {
                break;
            }
            k += 16;
            continue;
        }
        k += r;
        if k > 63 {
            return Err(Corrupt);
        }
        block[(ZIGZAG_T[k] & 63) as usize] = br.receive_extend(s) as i16;
        last = k;
        k += 1;
    }
    Ok(last as u8)
}

/// Progressive DC, first pass (G.1.2.1).
#[inline]
fn decode_dc_first(
    br: &mut BitReader,
    dc: &HuffTable,
    pred: &mut i32,
    block: &mut [i16; 64],
    p: &BlockParams,
) -> std::result::Result<(), Corrupt> {
    br.refill();
    let s = dc.decode(br)?;
    if s != 0 {
        if s > 15 {
            return Err(Corrupt);
        }
        *pred = pred.wrapping_add(br.receive_extend(s));
    }
    block[0] = pred.wrapping_shl(p.al) as i16;
    Ok(())
}

/// Progressive AC, first pass (G.1.2.2).
#[inline]
fn decode_ac_first(
    br: &mut BitReader,
    ac: &HuffTable,
    block: &mut [i16; 64],
    p: &BlockParams,
    eobrun: &mut u32,
) -> std::result::Result<(), Corrupt> {
    if *eobrun > 0 {
        *eobrun -= 1;
        return Ok(());
    }
    let mut k = p.ss;
    while k <= p.se {
        br.refill();
        let e = ac.fast[br.peek(FAST) as usize];
        if e & COMBINED != 0 {
            br.consume(e & 0x3f);
            k += ((e >> 8) & 0x7f) as usize;
            if k > p.se {
                break;
            }
            block[ZIGZAG_T[k & 63] as usize] = (((e >> 16) as i16 as i32) << p.al) as i16;
            k += 1;
        } else {
            let sym = if e != 0 {
                br.consume(e & 0x3f);
                (e >> 8) & 0xff
            } else {
                ac.decode_slow(br)?
            };
            let (r, s) = (sym >> 4, sym & 15);
            if s == 0 {
                if r < 15 {
                    *eobrun = (1u32 << r) - 1;
                    if r > 0 {
                        *eobrun += br.get_bits(r);
                    }
                    break;
                }
                k += 16;
                continue;
            }
            k += r as usize;
            if k > p.se {
                return Err(Corrupt);
            }
            br.refill();
            block[ZIGZAG_T[k & 63] as usize] = (br.receive_extend(s) << p.al) as i16;
            k += 1;
        }
    }
    Ok(())
}

/// Progressive AC, refinement pass (G.1.2.3).
fn decode_ac_refine(
    br: &mut BitReader,
    ac: &HuffTable,
    block: &mut [i16; 64],
    p: &BlockParams,
    eobrun: &mut u32,
) -> std::result::Result<(), Corrupt> {
    let p1 = (1i32 << p.al) as i16;
    let m1 = (-1i32 << p.al) as i16;
    let mut k = p.ss;
    #[inline(always)]
    fn refine(br: &mut BitReader, c: &mut i16, p1: i16, m1: i16) {
        if br.get_bit() && (*c & p1) == 0 {
            *c = c.wrapping_add(if *c >= 0 { p1 } else { m1 });
        }
    }
    if *eobrun == 0 {
        while k <= p.se {
            br.refill();
            let sym = ac.decode(br)?;
            let (mut r, s) = (sym >> 4, sym & 15);
            let mut val = 0i16;
            if s == 0 {
                if r < 15 {
                    *eobrun = 1u32 << r;
                    if r > 0 {
                        *eobrun += br.get_bits(r);
                    }
                    break;
                }
            } else {
                // The magnitude is always 1 in a refinement scan; only the sign is sent.
                val = if br.get_bit() { p1 } else { m1 };
            }
            while k <= p.se {
                let c = &mut block[ZIGZAG_T[k & 63] as usize];
                if *c != 0 {
                    refine(br, c, p1, m1);
                } else {
                    if r == 0 {
                        if val != 0 {
                            *c = val;
                        }
                        k += 1;
                        break;
                    }
                    r -= 1;
                }
                k += 1;
            }
        }
    }
    if *eobrun > 0 {
        while k <= p.se {
            let c = &mut block[ZIGZAG_T[k & 63] as usize];
            if *c != 0 {
                refine(br, c, p1, m1);
            }
            k += 1;
        }
        *eobrun -= 1;
    }
    Ok(())
}
