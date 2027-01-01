//! The uncompressed header (sections 6.2 and 7.2) and what of it lasts from frame to frame.
use fffmpeg_core::bits::BitReader;
use fffmpeg_core::{Error, Result};

pub const REFS: usize = 8;

/// Layout of the samples.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Format {
    pub bit_depth: u8,
    pub sub_x: u8,
    pub sub_y: u8,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct LoopFilter {
    pub level: u8,
    pub sharpness: u8,
    pub delta_enabled: bool,
    pub ref_deltas: [i8; 4],
    pub mode_deltas: [i8; 2],
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Quant {
    pub base: u8,
    pub y_dc: i8,
    pub uv_dc: i8,
    pub uv_ac: i8,
}

impl Quant {
    pub fn lossless(&self) -> bool {
        *self == Quant::default()
    }
}

pub const SEG_ALT_Q: usize = 0;
pub const SEG_ALT_L: usize = 1;
pub const SEG_REF: usize = 2;
pub const SEG_SKIP: usize = 3;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Segmentation {
    pub enabled: bool,
    pub update_map: bool,
    pub temporal_update: bool,
    pub tree_probs: [u8; 7],
    pub pred_probs: [u8; 3],
    pub absolute: bool,
    /// By segment, feature.
    pub features: [[Option<i16>; 4]; 8],
}

impl Segmentation {
    #[inline]
    pub fn feature(&self, segment: u8, f: usize) -> Option<i16> {
        if self.enabled {
            self.features[segment as usize][f]
        } else {
            None
        }
    }

    /// The quantizer index of a segment (8.6.1).
    pub fn q_index(&self, segment: u8, base: u8) -> i32 {
        match self.feature(segment, SEG_ALT_Q) {
            Some(d) if self.absolute => (d as i32).clamp(0, 255),
            Some(d) => (base as i32 + d as i32).clamp(0, 255),
            None => base as i32,
        }
    }
}

#[derive(Clone, Debug)]
pub struct FrameHeader {
    pub profile: u8,
    pub key: bool,
    pub show: bool,
    pub error_resilient: bool,
    pub intra_only: bool,
    pub reset_context: u8,
    pub format: Format,
    /// As coded: 0 unknown, 1 BT.601, 2 BT.709, 3 SMPTE 170, 4 SMPTE 240, 5 BT.2020, 7 RGB.
    /// `None` where the frame does not say.
    pub color: Option<(u8, bool)>,
    pub refresh: u8,
    /// Slots of the last, golden and alternate reference.
    pub ref_idx: [u8; 3],
    /// By reference, from 1; 0 is unused.
    pub sign_bias: [bool; 4],
    pub width: usize,
    pub height: usize,
    pub render: Option<(usize, usize)>,
    pub high_precision: bool,
    /// 0 regular, 1 smooth, 2 sharp, 3 bilinear, 4 chosen for every block.
    pub filter: u8,
    pub refresh_context: bool,
    pub parallel: bool,
    pub context: u8,
    pub lf: LoopFilter,
    pub quant: Quant,
    pub seg: Segmentation,
    pub tile_cols_log2: u8,
    pub tile_rows_log2: u8,
    /// Of the compressed header.
    pub header_size: usize,
}

impl FrameHeader {
    pub fn intra(&self) -> bool {
        self.key || self.intra_only
    }
    pub fn mi_cols(&self) -> usize {
        self.width.div_ceil(8)
    }
    pub fn mi_rows(&self) -> usize {
        self.height.div_ceil(8)
    }
    /// The filter strength changes with this instead of being reset: what
    /// `setup_past_independence` is called for.
    pub fn independent(&self) -> bool {
        self.intra() || self.error_resilient
    }
    pub fn lossless(&self) -> bool {
        self.quant.lossless()
    }
    /// References with different directions: two at a time are possible (6.3.12).
    pub fn compound_allowed(&self) -> bool {
        self.sign_bias[2] != self.sign_bias[1] || self.sign_bias[3] != self.sign_bias[1]
    }
    /// The fixed reference of compound prediction and the two others (6.3.18).
    pub fn compound_refs(&self) -> (i8, [i8; 2]) {
        let s = &self.sign_bias;
        if s[1] == s[2] {
            (3, [1, 2])
        } else if s[1] == s[3] {
            (2, [1, 3])
        } else {
            (1, [2, 3])
        }
    }
}

pub enum Header {
    /// Show what a slot has.
    Existing(u8),
    Frame(Box<FrameHeader>, usize),
}

/// State headers refer to.
#[derive(Clone)]
pub struct Persistent {
    pub lf: LoopFilter,
    pub seg: Segmentation,
    /// Of the last frame that said so.
    pub format: Format,
    /// Dimensions in the slots.
    pub sizes: [Option<(usize, usize)>; REFS],
}

impl Default for Persistent {
    fn default() -> Persistent {
        Persistent {
            lf: LoopFilter::default(),
            seg: Segmentation::default(),
            format: Format { bit_depth: 8, sub_x: 1, sub_y: 1 },
            sizes: [None; REFS],
        }
    }
}

fn bad(what: &str) -> Error {
    Error::invalid(format!("vp9: {what}"))
}

fn flag(r: &mut BitReader) -> Result<bool> {
    Ok(r.read(1)? != 0)
}

fn signed(r: &mut BitReader, n: u32) -> Result<i32> {
    let v = r.read(n)? as i32;
    Ok(if flag(r)? { -v } else { v })
}

fn sync_code(r: &mut BitReader) -> Result<()> {
    match r.read(24)? {
        0x498342 => Ok(()),
        _ => Err(bad("invalid sync code")),
    }
}

/// 6.2.2; the colour space and whether the range is full.
fn color_config(r: &mut BitReader, profile: u8) -> Result<(Format, (u8, bool))> {
    let bit_depth = match profile {
        0 | 1 => 8,
        _ => 10 + 2 * r.read(1)? as u8,
    };
    let space = r.read(3)? as u8;
    let odd = profile & 1 == 1;
    let (mut sub_x, mut sub_y) = (1, 1);
    let full;
    if space != 7 {
        full = flag(r)?;
        if odd {
            sub_x = r.read(1)? as u8;
            sub_y = r.read(1)? as u8;
            if (sub_x, sub_y) == (1, 1) {
                return Err(bad("4:2:0 in profile 1 or 3"));
            }
            if flag(r)? {
                return Err(bad("reserved bit set"));
            }
        }
    } else {
        full = true;
        if !odd {
            return Err(bad("RGB in profile 0 or 2"));
        }
        (sub_x, sub_y) = (0, 0);
        if flag(r)? {
            return Err(bad("reserved bit set"));
        }
    }
    Ok((Format { bit_depth, sub_x, sub_y }, (space, full)))
}

fn size(r: &mut BitReader) -> Result<(usize, usize)> {
    Ok((r.read(16)? as usize + 1, r.read(16)? as usize + 1))
}

/// The smallest and the largest log2 of the number of tile columns (6.2.14).
pub fn tile_cols_range(mi_cols: usize) -> (u8, u8) {
    let sb = mi_cols.div_ceil(8);
    let mut min = 0;
    while 64 << min < sb {
        min += 1;
    }
    let mut max = 1;
    while sb >> max >= 4 {
        max += 1;
    }
    (min, max - 1)
}

/// 6.4.1
pub fn tile_offset(n: usize, mis: usize, log2: u8) -> usize {
    (((n * mis.div_ceil(8)) >> log2) << 3).min(mis)
}

impl Persistent {
    /// Parses the header of a frame. `self` changes as the header says.
    pub fn parse(&mut self, data: &[u8]) -> Result<Header> {
        let mut r = BitReader::new(data);
        let r = &mut r;
        if r.read(2)? != 2 {
            return Err(bad("invalid frame marker"));
        }
        let profile = (r.read(1)? | r.read(1)? << 1) as u8;
        if profile == 3 && flag(r)? {
            return Err(bad("reserved profile"));
        }
        if flag(r)? {
            return Ok(Header::Existing(r.read(3)? as u8));
        }
        let key = !flag(r)?;
        let show = flag(r)?;
        let error_resilient = flag(r)?;
        let mut h = FrameHeader {
            profile,
            key,
            show,
            error_resilient,
            intra_only: false,
            reset_context: 0,
            format: self.format,
            color: None,
            refresh: 0xff,
            ref_idx: [0; 3],
            sign_bias: [false; 4],
            width: 0,
            height: 0,
            render: None,
            high_precision: false,
            filter: 0,
            refresh_context: false,
            parallel: true,
            context: 0,
            lf: LoopFilter::default(),
            quant: Quant::default(),
            seg: Segmentation::default(),
            tile_cols_log2: 0,
            tile_rows_log2: 0,
            header_size: 0,
        };
        let render =
            |r: &mut BitReader| -> Result<Option<(usize, usize)>> { Ok(if flag(r)? { Some(size(r)?) } else { None }) };
        if key {
            sync_code(r)?;
            let (f, c) = color_config(r, profile)?;
            (h.format, h.color) = (f, Some(c));
            (h.width, h.height) = size(r)?;
            h.render = render(r)?;
        } else {
            h.intra_only = !show && flag(r)?;
            if !error_resilient {
                h.reset_context = r.read(2)? as u8;
            }
            if h.intra_only {
                sync_code(r)?;
                if profile > 0 {
                    let (f, c) = color_config(r, profile)?;
                    (h.format, h.color) = (f, Some(c));
                } else {
                    h.format = Format { bit_depth: 8, sub_x: 1, sub_y: 1 };
                }
                h.refresh = r.read(8)? as u8;
                (h.width, h.height) = size(r)?;
                h.render = render(r)?;
            } else {
                h.refresh = r.read(8)? as u8;
                for i in 0..3 {
                    h.ref_idx[i] = r.read(3)? as u8;
                    // The specification does not say it, but ffmpeg, libvpx and VideoToolbox all take the
                    // directions for equal in frames with error resilience, whatever is written.
                    h.sign_bias[i + 1] = flag(r)? && !error_resilient;
                }
                let mut found = None;
                for i in h.ref_idx {
                    if flag(r)? {
                        found = Some(self.sizes[i as usize].ok_or_else(|| bad("missing reference picture"))?);
                        break;
                    }
                }
                (h.width, h.height) = match found {
                    Some(s) => s,
                    None => size(r)?,
                };
                h.render = render(r)?;
                h.high_precision = flag(r)?;
                h.filter = if flag(r)? { 4 } else { [1, 0, 2, 3][r.read(2)? as usize] };
            }
        }
        if !error_resilient {
            h.refresh_context = flag(r)?;
            h.parallel = flag(r)?;
        }
        h.context = r.read(2)? as u8;
        if h.independent() {
            self.seg = Segmentation::default();
            self.lf.delta_enabled = true;
            self.lf.ref_deltas = [1, 0, -1, -1];
            self.lf.mode_deltas = [0; 2];
        }
        self.format = h.format;
        // loop filter (6.2.8)
        let lf = &mut self.lf;
        lf.level = r.read(6)? as u8;
        lf.sharpness = r.read(3)? as u8;
        lf.delta_enabled = flag(r)?;
        if lf.delta_enabled && flag(r)? {
            for d in lf.ref_deltas.iter_mut().chain(&mut lf.mode_deltas) {
                if flag(r)? {
                    *d = signed(r, 6)? as i8;
                }
            }
        }
        h.lf = *lf;
        // quantizers (6.2.9)
        h.quant.base = r.read(8)? as u8;
        let mut delta = || -> Result<i8> { Ok(if flag(r)? { signed(r, 4)? as i8 } else { 0 }) };
        (h.quant.y_dc, h.quant.uv_dc, h.quant.uv_ac) = (delta()?, delta()?, delta()?);
        self.segmentation(r)?;
        h.seg = self.seg;
        // tiles (6.2.13)
        let (min, max) = tile_cols_range(h.mi_cols());
        h.tile_cols_log2 = min;
        while h.tile_cols_log2 < max && flag(r)? {
            h.tile_cols_log2 += 1;
        }
        if flag(r)? {
            h.tile_rows_log2 = 1 + r.read(1)? as u8;
        }
        h.header_size = r.read(16)? as usize;
        if h.header_size == 0 {
            return Err(bad("no compressed header"));
        }
        let at = r.position().div_ceil(8);
        Ok(Header::Frame(Box::new(h), at))
    }

    /// 6.2.11
    fn segmentation(&mut self, r: &mut BitReader) -> Result<()> {
        let s = &mut self.seg;
        s.update_map = false;
        s.temporal_update = false;
        s.enabled = flag(r)?;
        if !s.enabled {
            return Ok(());
        }
        s.update_map = flag(r)?;
        if s.update_map {
            let mut prob = || -> Result<u8> { Ok(if flag(r)? { r.read(8)? as u8 } else { 255 }) };
            for p in &mut s.tree_probs {
                *p = prob()?;
            }
            s.temporal_update = flag(r)?;
            for p in &mut s.pred_probs {
                *p = if s.temporal_update && flag(r)? { r.read(8)? as u8 } else { 255 };
            }
        }
        if flag(r)? {
            s.absolute = flag(r)?;
            for f in s.features.iter_mut() {
                for (j, f) in f.iter_mut().enumerate() {
                    *f = None;
                    if flag(r)? {
                        let v = match j {
                            SEG_ALT_Q => signed(r, 8)?,
                            SEG_ALT_L => signed(r, 6)?,
                            SEG_REF => r.read(2)? as i32,
                            _ => 0,
                        };
                        *f = Some(v as i16);
                    }
                }
            }
        }
        Ok(())
    }
}

/// The frames of a packet: the parts of a superframe (annex B), or all of it.
pub fn split_superframe(data: &[u8]) -> Vec<&[u8]> {
    let index = || -> Option<Vec<&[u8]>> {
        let last = *data.last()?;
        if last & 0xe0 != 0xc0 {
            return None;
        }
        let (frames, bytes) = ((last & 7) as usize + 1, (last >> 3 & 3) as usize + 1);
        let start = data.len().checked_sub(2 + frames * bytes)?;
        if data[start] != last {
            return None;
        }
        let mut out = Vec::new();
        let mut at = 0;
        for s in data[start + 1..data.len() - 1].chunks_exact(bytes) {
            let n = s.iter().rev().fold(0usize, |v, b| v << 8 | *b as usize);
            // (what does not fit is what a damaged index says)
            let end = (at + n).min(start);
            if end > at {
                out.push(&data[at..end]);
            }
            at = end;
        }
        Some(out)
    };
    index().unwrap_or_else(|| vec![data])
}
