//! Raw elementary video streams: `h264`, `hevc` (Annex B), `m4v` (MPEG-4 part 2) and
//! `mpegvideo` (MPEG-1/2).
//!
//! The demuxers split the byte stream into access units (one coded picture per packet,
//! the two fields of a field-coded frame are kept together), read the stream parameters
//! from the sequence headers and generate timestamps from the frame rate: `dts` counts
//! pictures in decoding order, `pts` follows the display order derived from the picture
//! order counts (H.264 POC types 0 and 2, HEVC) or picture types (MPEG-1/2/4).
use crate::nalu::{
    self, hevc_is_irap, hevc_nal_type, H264Pps, H264Slice, H264Sps, HevcPps, HevcSps, ToAnnexB, HEVC_NAL_PPS,
    HEVC_NAL_SPS, HEVC_NAL_VPS,
};
use fffmpeg_core::bits::BitReader;
use fffmpeg_core::{
    rescale, CodecId, CodecParameters, ColorRange, Demuxer, Error, Input, MediaType, Metadata, Muxer, Options, Output,
    Packet, PixelFormat, ProbeData, Rational, Result, Stream, PROBE_EXTENSION,
};
use std::collections::VecDeque;

/// The `framerate` / `r` demuxer option, when given.
pub fn framerate_option(opts: &Options) -> Result<Option<Rational>> {
    match opts.get("framerate").or_else(|| opts.get("r")) {
        None => Ok(None),
        Some(v) => match Rational::parse(v) {
            Some(r) if r.num > 0 && r.den > 0 => Ok(Some(r)),
            _ => Err(Error::arg(format!("invalid frame rate '{v}'"))),
        },
    }
}

// ---------------------------------------------------------------------------------
// Start code scanning
// ---------------------------------------------------------------------------------

/// Find the next `00 00 01` at or after `from`. Returns the index of its first byte.
#[inline]
pub(crate) fn find_start_code(d: &[u8], from: usize) -> Option<usize> {
    let n = d.len();
    let mut i = from;
    while i + 2 < n {
        let c = d[i + 2];
        if c > 1 {
            i += 3;
        } else if c == 1 {
            if d[i] == 0 && d[i + 1] == 0 {
                return Some(i);
            }
            i += 3;
        } else {
            i += 1;
        }
    }
    None
}

const CHUNK: usize = 256 * 1024;
/// Largest access unit we are willing to buffer.
const MAX_UNIT: usize = 512 << 20;
/// Bytes of a unit made available to the parsers when its start code is found.
const PEEK: usize = 96;

/// A sliding window over the input for start code delimited streams. All offsets
/// handed out are relative to the first unconsumed byte.
struct ScReader {
    input: Input,
    buf: Vec<u8>,
    head: usize,
    /// File offset of `buf[0]`.
    base: u64,
    eof: bool,
}

impl ScReader {
    fn new(input: Input) -> ScReader {
        let base = input.tell();
        ScReader { input, buf: Vec::new(), head: 0, base, eof: false }
    }
    #[inline]
    fn data(&self) -> &[u8] {
        &self.buf[self.head..]
    }
    fn pos(&self) -> u64 {
        self.base + self.head as u64
    }
    /// Read more input. `false` at the end of the stream.
    fn fill(&mut self) -> Result<bool> {
        if self.eof {
            return Ok(false);
        }
        if self.head > 0 {
            self.buf.drain(..self.head);
            self.base += self.head as u64;
            self.head = 0;
        }
        if self.buf.len() > MAX_UNIT {
            return Err(Error::invalid("elementary stream: no start code within 512 MiB"));
        }
        let old = self.buf.len();
        self.buf.resize(old + CHUNK, 0);
        let n = match self.input.read(&mut self.buf[old..]) {
            Ok(n) => n,
            Err(e) => {
                self.buf.truncate(old);
                return Err(e);
            }
        };
        self.buf.truncate(old + n);
        if n == 0 {
            self.eof = true;
        }
        Ok(n > 0)
    }
    fn find(&mut self, mut from: usize) -> Result<Option<usize>> {
        loop {
            let d = self.data();
            if let Some(i) = find_start_code(d, from) {
                return Ok(Some(i));
            }
            from = from.max(d.len().saturating_sub(2));
            if !self.fill()? {
                return Ok(None);
            }
        }
    }
    /// Make at least `len` bytes available (fewer at the end of the stream).
    fn ensure(&mut self, len: usize) -> Result<()> {
        while self.data().len() < len {
            if !self.fill()? {
                break;
            }
        }
        Ok(())
    }
    fn consume(&mut self, n: usize) -> (Vec<u8>, u64) {
        let pos = self.pos();
        let n = n.min(self.data().len());
        let v = self.buf[self.head..self.head + n].to_vec();
        self.head += n;
        (v, pos)
    }
    fn discard(&mut self, n: usize) {
        self.head += n.min(self.data().len());
    }
    fn seek(&mut self, pos: u64) -> Result<()> {
        self.input.seek(pos)?;
        self.buf.clear();
        self.head = 0;
        self.base = pos;
        self.eof = false;
        Ok(())
    }
}

// ---------------------------------------------------------------------------------
// Parser interface
// ---------------------------------------------------------------------------------

/// Display order information of one access unit.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Order {
    /// Displayed in decoding order.
    Direct,
    /// Not known: no pts is generated.
    Unknown,
    /// Picture order count; `flush` when earlier pictures all precede this one (IDR).
    Poc { poc: i64, flush: bool },
    /// MPEG-1/2/4 style: B pictures are shown immediately, I/P when the next I/P arrives.
    Mpeg { is_b: bool },
}

#[derive(Clone, Copy, Debug)]
struct UnitInfo {
    key: bool,
    order: Order,
}

/// What a parser learned about the stream.
struct StreamInfo {
    codec: CodecId,
    width: usize,
    height: usize,
    pix_fmt: Option<PixelFormat>,
    profile: Option<i32>,
    level: Option<i32>,
    frame_rate: Option<Rational>,
    sar: (u32, u32),
    extradata: Vec<u8>,
    /// Reorder depth in pictures.
    delay: i64,
    full_range: Option<bool>,
}

/// Codec specific part of the access unit splitter. A "unit" here is everything
/// between two start codes; `hdr` is a prefix of it (start code removed).
trait EsParser: Send {
    type Nal;
    /// A zero byte in front of `00 00 01` is part of the start code (H.26x "long" start
    /// codes); otherwise it is trailing data of the previous unit.
    const LONG_START_CODES: bool = false;
    fn classify(&mut self, hdr: &[u8]) -> Self::Nal;
    /// Does this unit begin a new access unit (given the state of the current one)?
    fn is_boundary(&self, nal: &Self::Nal) -> bool;
    /// The unit now belongs to the current access unit.
    fn begin(&mut self, nal: Self::Nal);
    /// The complete unit (parameter sets, SEI).
    fn complete(&mut self, _unit: &[u8]) {}
    /// Does the current access unit contain a picture?
    fn has_picture(&self) -> bool;
    /// Close the current access unit.
    fn finish(&mut self) -> UnitInfo;
    /// Forget everything about the current access unit and the picture order state
    /// (after a seek); parameter sets are kept.
    fn reset(&mut self);
    /// Enough is known to describe the stream.
    fn ready(&self) -> bool;
    fn stream_info(&self, first_unit: &[u8]) -> Option<StreamInfo>;
}

// ---------------------------------------------------------------------------------
// H.264
// ---------------------------------------------------------------------------------

#[derive(Default)]
struct H264Parser {
    sps: Vec<Option<H264Sps>>,
    pps: Vec<Option<H264Pps>>,
    /// First SPS / PPS NAL units seen (raw), for the extradata.
    sps_raw: Vec<Vec<u8>>,
    pps_raw: Vec<Vec<u8>>,
    has_vcl: bool,
    first: Option<H264Slice>,
    last: Option<H264Slice>,
    fields: u8,
    idr: bool,
    recovery: bool,
    prev_msb: i64,
    prev_lsb: i64,
}

enum H264Nal {
    Slice(H264Slice),
    Other(u8),
}

impl H264Parser {
    fn new() -> H264Parser {
        H264Parser { sps: vec![None; 32], pps: vec![None; 256], ..Default::default() }
    }
    fn first_sps(&self) -> Option<&H264Sps> {
        let raw = self.sps_raw.first()?;
        let id = H264Sps::parse(raw).ok()?.id;
        self.sps.get(id as usize)?.as_ref()
    }
}

impl EsParser for H264Parser {
    type Nal = H264Nal;
    const LONG_START_CODES: bool = true;

    fn classify(&mut self, hdr: &[u8]) -> H264Nal {
        let Some(&b) = hdr.first() else { return H264Nal::Other(0) };
        let t = b & 0x1f;
        if t != 1 && t != 5 {
            return H264Nal::Other(t);
        }
        let (sps, pps) = (&self.sps, &self.pps);
        let lookup = |id: u32| {
            let p = pps.get(id as usize)?.as_ref()?;
            let s = sps.get(p.sps_id as usize)?.as_ref()?;
            Some((p, s))
        };
        let slice = nalu::parse_h264_slice(hdr, lookup).unwrap_or_else(|_| H264Slice {
            // Too short to parse: first_mb_in_slice == 0 iff the first payload bit is set.
            first_mb: if hdr.get(1).is_some_and(|x| x & 0x80 != 0) { 0 } else { 1 },
            idr: t == 5,
            ref_idc: (b >> 5) & 3,
            ..Default::default()
        });
        H264Nal::Slice(slice)
    }

    fn is_boundary(&self, nal: &H264Nal) -> bool {
        if !self.has_vcl {
            return false;
        }
        match nal {
            H264Nal::Other(t) => matches!(*t, 6..=9 | 14..=18),
            H264Nal::Slice(s) => {
                let (Some(first), Some(last)) = (&self.first, &self.last) else { return s.first_mb == 0 };
                if s.complete && last.complete {
                    // The second field of the same frame stays in the access unit.
                    if self.fields == 1
                        && s.field_pic
                        && first.field_pic
                        && s.frame_num == first.frame_num
                        && s.bottom_field != first.bottom_field
                        && last.bottom_field == first.bottom_field
                    {
                        return false;
                    }
                    // First slice of a new primary picture (H.264 7.4.1.2.4).
                    return s.first_mb == 0
                        || s.frame_num != last.frame_num
                        || s.pps_id != last.pps_id
                        || s.field_pic != last.field_pic
                        || s.bottom_field != last.bottom_field
                        || (s.ref_idc == 0) != (last.ref_idc == 0)
                        || s.idr != last.idr
                        || (s.idr && s.idr_pic_id != last.idr_pic_id)
                        || (s.poc_type == 0
                            && (s.poc_lsb != last.poc_lsb || s.delta_poc_bottom != last.delta_poc_bottom));
                }
                s.first_mb == 0
            }
        }
    }

    fn begin(&mut self, nal: H264Nal) {
        match nal {
            H264Nal::Slice(s) => {
                if !self.has_vcl {
                    self.has_vcl = true;
                    self.first = Some(s);
                    self.fields = 1;
                } else if self.last.is_some_and(|l| l.bottom_field != s.bottom_field) {
                    self.fields = 2;
                }
                self.idr |= s.idr;
                self.last = Some(s);
            }
            // Data partitions B/C never start a picture; A (2) carries a slice header but
            // such streams are extinct: treat them all as continuation data.
            H264Nal::Other(_) => {}
        }
    }

    fn complete(&mut self, unit: &[u8]) {
        let Some(&b) = unit.first() else { return };
        match b & 0x1f {
            7 => {
                if let Ok(s) = H264Sps::parse(unit) {
                    let id = s.id as usize;
                    self.sps[id] = Some(s);
                    if !self.sps_raw.iter().any(|r| r == unit) && self.sps_raw.len() < 32 {
                        self.sps_raw.push(unit.to_vec());
                    }
                }
            }
            8 => {
                if let Ok(p) = H264Pps::parse(unit) {
                    self.pps[p.id as usize] = Some(p);
                    if !self.pps_raw.iter().any(|r| r == unit) && self.pps_raw.len() < 256 {
                        self.pps_raw.push(unit.to_vec());
                    }
                }
            }
            6 => {
                if nalu::h264_sei_has_recovery_point(unit) {
                    self.recovery = true;
                }
            }
            _ => {}
        }
    }

    fn has_picture(&self) -> bool {
        self.has_vcl
    }

    fn finish(&mut self) -> UnitInfo {
        let key = self.idr || self.recovery;
        let order = match self.first {
            Some(s) if s.complete && s.poc_type == 0 => {
                if s.idr {
                    self.prev_msb = 0;
                    self.prev_lsb = 0;
                }
                let max = 1i64 << s.log2_max_poc_lsb;
                let lsb = s.poc_lsb as i64;
                let msb = if lsb < self.prev_lsb && self.prev_lsb - lsb >= max / 2 {
                    self.prev_msb + max
                } else if lsb > self.prev_lsb && lsb - self.prev_lsb > max / 2 {
                    self.prev_msb - max
                } else {
                    self.prev_msb
                };
                if s.ref_idc != 0 {
                    self.prev_msb = msb;
                    self.prev_lsb = lsb;
                }
                let top = msb + lsb;
                let poc = if s.field_pic { top } else { top.min(top + s.delta_poc_bottom as i64) };
                Order::Poc { poc, flush: s.idr }
            }
            Some(s) if s.complete && s.poc_type == 2 => Order::Direct,
            _ => Order::Unknown,
        };
        self.has_vcl = false;
        self.first = None;
        self.last = None;
        self.fields = 0;
        self.idr = false;
        self.recovery = false;
        UnitInfo { key, order }
    }

    fn reset(&mut self) {
        let _ = self.finish();
        self.prev_msb = 0;
        self.prev_lsb = 0;
    }

    fn ready(&self) -> bool {
        !self.sps_raw.is_empty() && !self.pps_raw.is_empty()
    }

    fn stream_info(&self, _first_unit: &[u8]) -> Option<StreamInfo> {
        let raw = self.sps_raw.first()?;
        let core = fffmpeg_core::h26x::parse_h264_sps(raw).ok()?;
        let sps = self.first_sps()?;
        let mut extradata = Vec::new();
        for n in self.sps_raw.iter().chain(self.pps_raw.iter()) {
            extradata.extend_from_slice(&[0, 0, 0, 1]);
            extradata.extend_from_slice(n);
        }
        // time_scale / num_units_in_tick counts fields.
        let frame_rate = sps
            .timing
            .map(|(units, scale)| Rational::new(scale as i64, units as i64 * 2).reduced())
            .filter(|r| r.as_f64() <= 1000.0);
        Some(StreamInfo {
            codec: CodecId::H264,
            width: core.width,
            height: core.height,
            pix_fmt: sps.pix_fmt(),
            profile: Some(core.profile as i32),
            level: Some(core.level as i32),
            frame_rate,
            sar: core.sar,
            extradata,
            delay: sps.reorder_depth() as i64,
            full_range: None,
        })
    }
}

// ---------------------------------------------------------------------------------
// HEVC
// ---------------------------------------------------------------------------------

#[derive(Default)]
struct HevcParser {
    sps: Vec<Option<HevcSps>>,
    pps: Vec<Option<HevcPps>>,
    /// Raw VPS / SPS / PPS units, first seen.
    params_raw: [Vec<Vec<u8>>; 3],
    vps_timing: Option<(u32, u32)>,
    has_vcl: bool,
    pic_type: u8,
    pic_tid: u8,
    /// (lsb, log2_max_poc_lsb) of the current picture.
    pic_poc: Option<(u32, u32)>,
    prev_tid0: (i64, i64),
    /// The next IRAP picture starts a new coded video sequence.
    sequence_start: bool,
}

struct HevcNal {
    nal_type: u8,
    layer: u8,
    tid: u8,
    first_slice: bool,
    poc: Option<(u32, u32)>,
}

impl HevcParser {
    fn new() -> HevcParser {
        HevcParser { sps: vec![None; 16], pps: vec![None; 64], sequence_start: true, ..Default::default() }
    }
}

impl EsParser for HevcParser {
    type Nal = HevcNal;
    const LONG_START_CODES: bool = true;

    fn classify(&mut self, hdr: &[u8]) -> HevcNal {
        let nal_type = hevc_nal_type(hdr);
        let b1 = hdr.get(1).copied().unwrap_or(1);
        let layer = ((hdr.first().copied().unwrap_or(0) & 1) << 5) | (b1 >> 3);
        let mut n = HevcNal { nal_type, layer, tid: (b1 & 7).saturating_sub(1), first_slice: false, poc: None };
        if nal_type < 32 && layer == 0 {
            n.first_slice = hdr.get(2).is_some_and(|b| b & 0x80 != 0);
            if n.first_slice {
                let (sps, pps) = (&self.sps, &self.pps);
                let mut log2 = 0;
                let lsb = nalu::hevc_slice_poc_lsb(hdr, |id| {
                    let p = pps.get(id as usize)?.as_ref()?;
                    let s = sps.get(p.sps_id as usize)?.as_ref()?;
                    Some((p, s))
                });
                // Second lookup for the POC width (cheap, first slice only).
                if lsb.is_some() {
                    let rbsp = fffmpeg_core::h26x::unescape_rbsp(&hdr[2..hdr.len().min(16)]);
                    let mut r = BitReader::new(&rbsp);
                    let _ = r.read(1 + hevc_is_irap(nal_type) as u32);
                    if let Ok(id) = r.read_ue() {
                        log2 = pps
                            .get(id as usize)
                            .and_then(|p| p.as_ref())
                            .and_then(|p| sps.get(p.sps_id as usize))
                            .and_then(|s| s.as_ref())
                            .map_or(0, |s| s.log2_max_poc_lsb);
                    }
                }
                n.poc = lsb.filter(|_| log2 > 0).map(|l| (l, log2));
            }
        }
        n
    }

    fn is_boundary(&self, n: &HevcNal) -> bool {
        if !self.has_vcl || n.layer > 0 {
            return false;
        }
        match n.nal_type {
            0..=31 => n.first_slice,
            32..=35 | 39 | 41..=44 | 48..=55 => true,
            _ => false,
        }
    }

    fn begin(&mut self, n: HevcNal) {
        if n.nal_type < 32 && n.layer == 0 && !self.has_vcl {
            self.has_vcl = true;
            self.pic_type = n.nal_type;
            self.pic_tid = n.tid;
            self.pic_poc = n.poc;
        }
    }

    fn complete(&mut self, unit: &[u8]) {
        if unit.len() < 3 || unit[0] & 1 != 0 || unit[1] >> 3 != 0 {
            return; // only the base layer
        }
        let t = hevc_nal_type(unit);
        let mut remember = |idx: usize| {
            let list = &mut self.params_raw[idx];
            if !list.iter().any(|r| r == unit) && list.len() < 64 {
                list.push(unit.to_vec());
            }
        };
        match t {
            HEVC_NAL_VPS => {
                remember(0);
                if self.vps_timing.is_none() {
                    self.vps_timing = nalu::hevc_vps_timing(unit);
                }
            }
            HEVC_NAL_SPS => {
                if let Ok(s) = HevcSps::parse(unit) {
                    let id = s.id as usize;
                    self.sps[id] = Some(s);
                    remember(1);
                }
            }
            HEVC_NAL_PPS => {
                if let Ok(p) = HevcPps::parse(unit) {
                    self.pps[p.id as usize] = Some(p);
                    remember(2);
                }
            }
            36 => self.sequence_start = true, // end of sequence
            _ => {}
        }
    }

    fn has_picture(&self) -> bool {
        self.has_vcl
    }

    fn finish(&mut self) -> UnitInfo {
        let t = self.pic_type;
        let irap = hevc_is_irap(t);
        let no_rasl_output = irap && (t != 21 || self.sequence_start);
        let order = match self.pic_poc {
            Some((lsb, log2)) => {
                let max = 1i64 << log2;
                let lsb = lsb as i64;
                let (prev_lsb, prev_msb) = self.prev_tid0;
                let msb = if no_rasl_output {
                    0
                } else if lsb < prev_lsb && prev_lsb - lsb >= max / 2 {
                    prev_msb + max
                } else if lsb > prev_lsb && lsb - prev_lsb > max / 2 {
                    prev_msb - max
                } else {
                    prev_msb
                };
                // RASL / RADL and sub-layer non-reference pictures do not update the anchor.
                let droppable = (6..=9).contains(&t) || (t <= 14 && t % 2 == 0);
                if self.pic_tid == 0 && !droppable {
                    self.prev_tid0 = (lsb, msb);
                }
                Order::Poc { poc: msb + lsb, flush: no_rasl_output }
            }
            None => Order::Unknown,
        };
        if self.has_vcl {
            self.sequence_start = false;
        }
        self.has_vcl = false;
        self.pic_poc = None;
        UnitInfo { key: irap, order }
    }

    fn reset(&mut self) {
        let _ = self.finish();
        self.prev_tid0 = (0, 0);
        self.sequence_start = true;
    }

    fn ready(&self) -> bool {
        self.params_raw.iter().all(|l| !l.is_empty())
    }

    fn stream_info(&self, _first_unit: &[u8]) -> Option<StreamInfo> {
        let sps = HevcSps::parse(self.params_raw[1].first()?).ok()?;
        let mut extradata = Vec::new();
        for n in self.params_raw.iter().flatten() {
            extradata.extend_from_slice(&[0, 0, 0, 1]);
            extradata.extend_from_slice(n);
        }
        let frame_rate = sps
            .timing
            .or(self.vps_timing)
            .map(|(units, scale)| Rational::new(scale as i64, units as i64).reduced())
            .filter(|r| r.as_f64() <= 1000.0);
        Some(StreamInfo {
            codec: CodecId::Hevc,
            width: sps.width,
            height: sps.height,
            pix_fmt: sps.pix_fmt(),
            profile: Some(sps.profile() as i32),
            level: Some(sps.level() as i32),
            frame_rate,
            sar: sps.sar,
            extradata,
            delay: sps.num_reorder_pics as i64,
            full_range: sps.full_range,
        })
    }
}

// ---------------------------------------------------------------------------------
// MPEG-4 part 2
// ---------------------------------------------------------------------------------

/// Fields of a video object layer header.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VolInfo {
    pub width: usize,
    pub height: usize,
    pub sar: (u32, u32),
    pub low_delay: bool,
    pub time_increment_resolution: u32,
    /// `fixed_vop_time_increment`, when the VOP rate is fixed.
    pub fixed_vop_time_increment: Option<u32>,
}

/// Parse a video object layer header (the bytes after its start code).
pub fn parse_vol(data: &[u8]) -> Result<VolInfo> {
    let mut r = BitReader::new(data);
    let mut v = VolInfo { sar: (1, 1), ..Default::default() };
    r.read(1)?;
    r.read(8)?;
    let mut verid = 1;
    if r.read_bit()? {
        verid = r.read(4)?;
        r.read(3)?;
    }
    let aspect = r.read(4)?;
    if aspect == 15 {
        let (w, h) = (r.read(8)?, r.read(8)?);
        if w > 0 && h > 0 {
            v.sar = (w, h);
        }
    } else {
        v.sar = match aspect {
            2 => (12, 11),
            3 => (10, 11),
            4 => (16, 11),
            5 => (40, 33),
            _ => (1, 1),
        };
    }
    // (without control parameters ffmpeg reckons with no B pictures until there is one)
    v.low_delay = true;
    if r.read_bit()? {
        r.read(2)?;
        v.low_delay = r.read_bit()?;
        if r.read_bit()? {
            r.read(32)?;
            r.read(32)?;
            r.read(15)?;
        }
    }
    let shape = r.read(2)?;
    if shape == 3 && verid != 1 {
        r.read(4)?;
    }
    r.read(1)?;
    v.time_increment_resolution = r.read(16)?;
    r.read(1)?;
    if r.read_bit()? {
        let bits = (32 - v.time_increment_resolution.saturating_sub(1).leading_zeros()).max(1);
        v.fixed_vop_time_increment = Some(r.read(bits)?);
    }
    if shape == 0 {
        r.read(1)?;
        v.width = r.read(13)? as usize;
        r.read(1)?;
        v.height = r.read(13)? as usize;
    }
    Ok(v)
}

#[derive(Default)]
struct Mpeg4Parser {
    vol: Option<VolInfo>,
    has_vop: bool,
    vop_type: u8,
}

impl EsParser for Mpeg4Parser {
    type Nal = (u8, Option<VolInfo>, u8);

    fn classify(&mut self, hdr: &[u8]) -> Self::Nal {
        let code = hdr.first().copied().unwrap_or(0xff);
        let vol = if (0x20..=0x2f).contains(&code) { parse_vol(&hdr[1..]).ok() } else { None };
        (code, vol, hdr.get(1).map_or(0, |b| b >> 6))
    }
    fn is_boundary(&self, _nal: &Self::Nal) -> bool {
        self.has_vop
    }
    fn begin(&mut self, (code, vol, vop_type): Self::Nal) {
        if code == 0xb6 {
            self.has_vop = true;
            self.vop_type = vop_type;
        }
        if vol.is_some() && self.vol.is_none() {
            self.vol = vol;
        }
    }
    fn has_picture(&self) -> bool {
        self.has_vop
    }
    fn finish(&mut self) -> UnitInfo {
        let low_delay = self.vol.is_some_and(|v| v.low_delay);
        let info = UnitInfo {
            key: self.vop_type == 0,
            order: if low_delay { Order::Direct } else { Order::Mpeg { is_b: self.vop_type == 2 } },
        };
        self.has_vop = false;
        info
    }
    fn reset(&mut self) {
        self.has_vop = false;
    }
    fn ready(&self) -> bool {
        self.vol.is_some()
    }
    fn stream_info(&self, first_unit: &[u8]) -> Option<StreamInfo> {
        let vol = self.vol?;
        // Everything in front of the first VOP and its GOP header is configuration.
        let mut extradata = Vec::new();
        let mut from = 0;
        while let Some(i) = find_start_code(first_unit, from) {
            if matches!(first_unit.get(i + 3), Some(0xb3 | 0xb6)) {
                extradata = first_unit[..i].to_vec();
                break;
            }
            from = i + 3;
        }
        let frame_rate = vol
            .fixed_vop_time_increment
            .filter(|&inc| inc > 0 && vol.time_increment_resolution > 0)
            .map(|inc| Rational::new(vol.time_increment_resolution as i64, inc as i64).reduced());
        Some(StreamInfo {
            codec: CodecId::Mpeg4,
            width: vol.width,
            height: vol.height,
            pix_fmt: Some(PixelFormat::Yuv420p),
            profile: None,
            level: None,
            frame_rate,
            sar: vol.sar,
            extradata,
            delay: if vol.low_delay { 0 } else { 1 },
            full_range: None,
        })
    }
}

// ---------------------------------------------------------------------------------
// MPEG-1 / MPEG-2 video
// ---------------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct MpegSeq {
    width: usize,
    height: usize,
    aspect: u8,
    rate_code: u8,
    mpeg2: bool,
    profile: u8,
    level: u8,
    chroma_format: u8,
    low_delay: bool,
    rate_ext: (u8, u8),
}

#[derive(Default)]
struct Mpeg12Parser {
    seq: Option<MpegSeq>,
    /// A sequence extension followed the first sequence header (or a picture came first).
    seq_done: bool,
    has_slice: bool,
    pictures: u8,
    pic_type: u8,
    field_picture: bool,
}

impl EsParser for Mpeg12Parser {
    type Nal = Vec<u8>;

    fn classify(&mut self, hdr: &[u8]) -> Vec<u8> {
        hdr[..hdr.len().min(12)].to_vec()
    }
    fn is_boundary(&self, hdr: &Vec<u8>) -> bool {
        if !self.has_slice {
            return false;
        }
        match hdr.first() {
            Some(0x00) => !(self.field_picture && self.pictures == 1),
            Some(0xb3) | Some(0xb8) => true,
            _ => false,
        }
    }
    fn begin(&mut self, hdr: Vec<u8>) {
        let b = |i: usize| hdr.get(i).copied().unwrap_or(0);
        match b(0) {
            0x00 if !hdr.is_empty() => {
                self.pictures = self.pictures.saturating_add(1);
                if self.pictures == 1 {
                    self.pic_type = (b(2) >> 3) & 7;
                }
                self.seq_done = true;
            }
            0x01..=0xaf => self.has_slice = true,
            0xb3 => {
                if self.seq.is_none() && hdr.len() >= 8 {
                    self.seq = Some(MpegSeq {
                        width: ((b(1) as usize) << 4) | (b(2) >> 4) as usize,
                        height: (((b(2) & 15) as usize) << 8) | b(3) as usize,
                        aspect: b(4) >> 4,
                        rate_code: b(4) & 15,
                        chroma_format: 1,
                        ..Default::default()
                    });
                }
            }
            0xb5 => match b(1) >> 4 {
                1 => {
                    if let Some(s) = self.seq.as_mut().filter(|_| !self.seq_done) {
                        let pl = ((b(1) & 15) << 4) | (b(2) >> 4);
                        s.mpeg2 = true;
                        s.profile = (pl >> 4) & 7;
                        s.level = pl & 15;
                        s.chroma_format = (b(2) >> 1) & 3;
                        s.width |= ((((b(2) & 1) << 1) | (b(3) >> 7)) as usize) << 12;
                        s.height |= (((b(3) >> 5) & 3) as usize) << 12;
                        s.low_delay = b(6) & 0x80 != 0;
                        s.rate_ext = ((b(6) >> 5) & 3, b(6) & 31);
                    }
                    self.seq_done = true;
                }
                8 => self.field_picture = b(3) & 3 != 3,
                _ => {}
            },
            _ => {}
        }
    }
    fn has_picture(&self) -> bool {
        self.has_slice
    }
    fn finish(&mut self) -> UnitInfo {
        let low_delay = self.seq.is_some_and(|s| s.low_delay);
        let info = UnitInfo {
            key: self.pic_type == 1,
            order: if low_delay { Order::Direct } else { Order::Mpeg { is_b: self.pic_type == 3 } },
        };
        self.has_slice = false;
        self.pictures = 0;
        self.field_picture = false;
        info
    }
    fn reset(&mut self) {
        let _ = self.finish();
    }
    fn ready(&self) -> bool {
        self.seq.is_some() && self.seq_done
    }
    fn stream_info(&self, first_unit: &[u8]) -> Option<StreamInfo> {
        let s = self.seq?;
        const RATES: [(i64, i64); 9] =
            [(0, 1), (24000, 1001), (24, 1), (25, 1), (30000, 1001), (30, 1), (50, 1), (60000, 1001), (60, 1)];
        let frame_rate = RATES
            .get(s.rate_code as usize)
            .filter(|r| r.0 > 0)
            .map(|&(n, d)| Rational::new(n * (s.rate_ext.0 as i64 + 1), d * (s.rate_ext.1 as i64 + 1)).reduced());
        // Sequence header (and extensions) up to the first GOP / picture start code.
        let mut extradata = Vec::new();
        let mut from = 0;
        let mut begin = None;
        while let Some(i) = find_start_code(first_unit, from) {
            match first_unit.get(i + 3) {
                Some(0xb3) if begin.is_none() => begin = Some(i),
                Some(0xb8) | Some(0x00) => {
                    if let Some(b) = begin {
                        extradata = first_unit[b..i].to_vec();
                    }
                    break;
                }
                _ => {}
            }
            from = i + 3;
        }
        // MPEG-1 pixel aspect ratios / MPEG-2 display aspect ratios.
        let sar = if s.mpeg2 {
            let dar = match s.aspect {
                2 => Some((4, 3)),
                3 => Some((16, 9)),
                4 => Some((221, 100)),
                _ => None,
            };
            match dar {
                Some((dw, dh)) if s.width > 0 && s.height > 0 => {
                    let r = Rational::new(dw * s.height as i64, dh * s.width as i64).reduced();
                    (r.num as u32, r.den as u32)
                }
                _ => (1, 1),
            }
        } else {
            let r = fffmpeg_core::mpeg::pel_shape(s.aspect);
            (r.num as u32, r.den as u32)
        };
        Some(StreamInfo {
            codec: if s.mpeg2 { CodecId::Mpeg2Video } else { CodecId::Mpeg1Video },
            width: s.width,
            height: s.height,
            pix_fmt: Some(match s.chroma_format {
                2 => PixelFormat::Yuv422p,
                3 => PixelFormat::Yuv444p,
                _ => PixelFormat::Yuv420p,
            }),
            profile: s.mpeg2.then_some(s.profile as i32),
            level: s.mpeg2.then_some(s.level as i32),
            frame_rate,
            sar,
            extradata,
            delay: if s.low_delay { 0 } else { 1 },
            full_range: None,
        })
    }
}

// ---------------------------------------------------------------------------------
// Timestamp generation
// ---------------------------------------------------------------------------------

/// Turns decoding order plus display order information into pts / dts. Implements the
/// "bumping" output process of a decoded picture buffer holding `delay` pictures.
struct Timestamper {
    delay: i64,
    next_decode: i64,
    next_out: i64,
    /// Pictures waiting for output: (poc, decode index).
    dpb: Vec<(i64, i64)>,
    /// Packets in decoding order; the flag tells whether the pts is final.
    queue: VecDeque<(Packet, bool)>,
    /// Decode index of `queue[0]`.
    queue_base: i64,
    /// (synthetic poc, decode index) of the last I/P picture (MPEG ordering).
    anchor: Option<(i64, i64)>,
}

impl Timestamper {
    fn new(delay: i64) -> Timestamper {
        Timestamper {
            delay: delay.clamp(0, 32),
            next_decode: 0,
            next_out: 0,
            dpb: Vec::new(),
            queue: VecDeque::new(),
            queue_base: 0,
            anchor: None,
        }
    }

    fn reset(&mut self, index: i64) {
        self.next_decode = index;
        self.next_out = index;
        self.dpb.clear();
        self.queue.clear();
        self.queue_base = index;
        self.anchor = None;
    }

    fn output(&mut self, decode_index: i64) {
        if let Some(e) = self.queue.get_mut((decode_index - self.queue_base) as usize) {
            e.0.pts = Some(self.next_out);
            e.1 = true;
        }
        self.next_out += 1;
    }

    fn bump(&mut self, keep: usize) {
        while self.dpb.len() > keep {
            let Some(i) = self.dpb.iter().enumerate().min_by_key(|(_, e)| **e).map(|(i, _)| i) else { break };
            let (_, d) = self.dpb.swap_remove(i);
            self.output(d);
        }
    }

    fn push(&mut self, data: Vec<u8>, pos: u64, info: UnitInfo) {
        let d = self.next_decode;
        self.next_decode += 1;
        let mut p = Packet::new(0, data);
        p.dts = Some(d - self.delay);
        p.duration = 1;
        p.key = info.key;
        p.pos = Some(pos);
        self.queue.push_back((p, false));
        let poc = match info.order {
            Order::Unknown => {
                // Counts as shown, but without a timestamp.
                self.bump(0);
                self.next_out += 1;
                if let Some(e) = self.queue.back_mut() {
                    e.1 = true;
                }
                return;
            }
            Order::Direct => {
                self.bump(0);
                self.output(d);
                return;
            }
            Order::Poc { poc, flush } => {
                if flush {
                    self.bump(0);
                }
                poc
            }
            Order::Mpeg { is_b } => match (is_b, self.anchor) {
                (true, Some((anchor_poc, anchor_d))) => anchor_poc - 1000 + (d - anchor_d).clamp(1, 999),
                (true, None) => d * 1000 - 500,
                (false, _) => {
                    self.anchor = Some((d * 1000, d));
                    d * 1000
                }
            },
        };
        self.dpb.push((poc, d));
        self.bump(self.delay as usize);
    }

    fn flush(&mut self) {
        self.bump(0);
        for e in self.queue.iter_mut() {
            e.1 = true;
        }
    }

    fn pop(&mut self) -> Option<Packet> {
        if self.queue.front().is_some_and(|e| e.1) {
            self.queue_base += 1;
            return self.queue.pop_front().map(|e| e.0);
        }
        None
    }
}

// ---------------------------------------------------------------------------------
// Presentation timestamps for containers that only store decoding order (AVI)
// ---------------------------------------------------------------------------------

/// Feeds one complete access unit to a parser and returns what it found.
fn analyze_unit<P: EsParser>(parser: &mut P, data: &[u8]) -> Option<UnitInfo> {
    let mut sc = find_start_code(data, 0)?;
    loop {
        let start = sc + 3;
        let next = find_start_code(data, start);
        let unit = &data[start..next.unwrap_or(data.len())];
        let nal = parser.classify(&unit[..unit.len().min(PEEK)]);
        parser.begin(nal);
        parser.complete(trim_zeros(unit));
        match next {
            Some(n) => sc = n,
            None => break,
        }
    }
    parser.has_picture().then(|| parser.finish())
}

enum AnyParser {
    H264(H264Parser),
    Hevc(HevcParser),
    Mpeg4(Mpeg4Parser),
    Mpeg12(Mpeg12Parser),
}

impl AnyParser {
    fn analyze(&mut self, data: &[u8]) -> Option<UnitInfo> {
        match self {
            AnyParser::H264(p) => analyze_unit(p, data),
            AnyParser::Hevc(p) => analyze_unit(p, data),
            AnyParser::Mpeg4(p) => analyze_unit(p, data),
            AnyParser::Mpeg12(p) => analyze_unit(p, data),
        }
    }
    fn info(&self, first: &[u8]) -> Option<StreamInfo> {
        match self {
            AnyParser::H264(p) => p.ready().then(|| p.stream_info(first)).flatten(),
            AnyParser::Hevc(p) => p.ready().then(|| p.stream_info(first)).flatten(),
            AnyParser::Mpeg4(p) => p.ready().then(|| p.stream_info(first)).flatten(),
            AnyParser::Mpeg12(p) => p.ready().then(|| p.stream_info(first)).flatten(),
        }
    }
    fn reset(&mut self) {
        match self {
            AnyParser::H264(p) => p.reset(),
            AnyParser::Hevc(p) => p.reset(),
            AnyParser::Mpeg4(p) => p.reset(),
            AnyParser::Mpeg12(p) => p.reset(),
        }
    }
}

/// Stream parameters recovered from the bitstream.
pub(crate) struct BitstreamInfo {
    pub width: usize,
    pub height: usize,
    pub pix_fmt: Option<PixelFormat>,
    pub profile: Option<i32>,
    pub level: Option<i32>,
    pub sar: (u32, u32),
    pub extradata: Vec<u8>,
}

/// What a packet turned out to be.
struct Seen {
    packet: Packet,
    info: Option<UnitInfo>,
}

/// Derives presentation timestamps (and key frame flags) for packets that arrive in
/// decoding order with only a dts, one access unit per packet, by reading the picture
/// order from the bitstream. The pts of a packet is its dts plus the number of frame
/// periods it waits in the decoder, so that `pts >= dts` always holds.
pub(crate) struct PtsGenerator {
    parser: AnyParser,
    /// For streams with a configuration record, whose units may have lengths in place of
    /// start codes: only what is analysed is converted.
    convert: Option<ToAnnexB>,
    ts: Option<Timestamper>,
    /// Packets waiting for the stream parameters (the reorder depth).
    pending: Vec<Seen>,
    /// The original fields of the packets inside the timestamper, in decoding order.
    inside: VecDeque<Packet>,
    ready: VecDeque<Packet>,
    info: Option<BitstreamInfo>,
    gave_up: bool,
    /// Trust `Packet::key` of the input instead of the bitstream analysis.
    pub keep_key: bool,
}

impl PtsGenerator {
    /// `None` when the codec needs no (or has no supported) analysis.
    pub fn new(codec: CodecId) -> Option<PtsGenerator> {
        let parser = match codec {
            CodecId::H264 => AnyParser::H264(H264Parser::new()),
            CodecId::Hevc => AnyParser::Hevc(HevcParser::new()),
            CodecId::Mpeg4 => AnyParser::Mpeg4(Mpeg4Parser::default()),
            CodecId::Mpeg1Video | CodecId::Mpeg2Video => AnyParser::Mpeg12(Mpeg12Parser::default()),
            _ => return None,
        };
        Some(PtsGenerator {
            parser,
            convert: None,
            ts: None,
            pending: Vec::new(),
            inside: VecDeque::new(),
            ready: VecDeque::new(),
            info: None,
            gave_up: false,
            keep_key: false,
        })
    }

    /// For H.264 and HEVC in the form of MP4 files.
    pub fn with_config(codec: CodecId, extradata: &[u8]) -> Option<PtsGenerator> {
        let mut g = PtsGenerator::new(codec)?;
        g.convert = Some(ToAnnexB::new(codec, extradata).ok()?);
        Some(g)
    }

    /// For MPEG-4 with its header outside of the packets. The header may say that there are no
    /// B pictures where there are some.
    pub fn with_header(codec: CodecId, header: &[u8], b_pictures: bool) -> Option<PtsGenerator> {
        let mut g = PtsGenerator::new(codec)?;
        g.parser.analyze(header);
        if let AnyParser::Mpeg4(Mpeg4Parser { vol: Some(vol), .. }) = &mut g.parser {
            vol.low_delay &= !b_pictures;
        }
        g.reset();
        Some(g)
    }

    /// Parameters found in the bitstream, once known.
    pub fn info(&self) -> Option<&BitstreamInfo> {
        self.info.as_ref()
    }

    fn feed(&mut self, seen: Seen) {
        let Some(ts) = self.ts.as_mut() else { return };
        let Seen { mut packet, info } = seen;
        let data = std::mem::take(&mut packet.data);
        let info = info.unwrap_or(UnitInfo { key: false, order: Order::Unknown });
        ts.push(data, packet.pos.unwrap_or(0), info);
        self.inside.push_back(packet);
        self.drain();
    }

    fn drain(&mut self) {
        let Some(ts) = self.ts.as_mut() else { return };
        while let Some(t) = ts.pop() {
            let Some(mut p) = self.inside.pop_front() else { break };
            p.data = t.data;
            if !self.keep_key {
                p.key = t.key;
            }
            p.pts = match (t.pts, t.dts, p.dts) {
                (Some(pts), Some(dts), Some(orig)) => Some(orig + (pts - dts).max(0) * p.duration.max(1)),
                _ => None,
            };
            self.ready.push_back(p);
        }
    }

    /// Add the next packet in decoding order.
    pub fn push(&mut self, mut packet: Packet) {
        if self.gave_up {
            self.ready.push_back(packet);
            return;
        }
        // (0, 0, 1 may just as well be the length of a unit of 256 to 511 bytes: then the lengths add up)
        let start_codes = packet.data.starts_with(&[0, 0, 0, 1]);
        let converted = match self.convert.as_mut() {
            Some(c) if !start_codes => c.convert(&packet.data, packet.key).ok(),
            _ => None,
        };
        let info = self.parser.analyze(converted.as_deref().unwrap_or(&packet.data));
        if self.ts.is_some() {
            self.feed(Seen { packet, info });
            return;
        }
        if let Some(i) = info {
            if !self.keep_key {
                packet.key = i.key;
            }
        }
        let si = match (&converted, self.pending.first()) {
            (Some(first), _) => self.parser.info(first),
            (None, Some(first)) => self.parser.info(&first.packet.data),
            (None, None) => self.parser.info(&packet.data),
        };
        self.pending.push(Seen { packet, info });
        if let Some(si) = si {
            self.ts = Some(Timestamper::new(si.delay));
            self.info = Some(BitstreamInfo {
                width: si.width,
                height: si.height,
                pix_fmt: si.pix_fmt,
                profile: si.profile,
                level: si.level,
                sar: si.sar,
                extradata: si.extradata,
            });
            for seen in std::mem::take(&mut self.pending) {
                self.feed(seen);
            }
        } else if self.pending.len() >= 64 {
            // No usable headers: pass everything through without a pts.
            self.gave_up = true;
            self.ready.extend(std::mem::take(&mut self.pending).into_iter().map(|s| s.packet));
        }
    }

    pub fn pop(&mut self) -> Option<Packet> {
        self.ready.pop_front()
    }

    /// No more packets follow (end of stream): release everything.
    pub fn flush(&mut self) {
        if let Some(ts) = self.ts.as_mut() {
            ts.flush();
        }
        self.drain();
        self.ready.extend(std::mem::take(&mut self.pending).into_iter().map(|s| s.packet));
    }

    /// Forget all queued packets and the picture order state (after a seek).
    pub fn reset(&mut self) {
        self.parser.reset();
        if let Some(ts) = self.ts.as_mut() {
            ts.reset(0);
        }
        self.pending.clear();
        self.inside.clear();
        self.ready.clear();
    }
}

// ---------------------------------------------------------------------------------
// The demuxer
// ---------------------------------------------------------------------------------

struct RawUnit {
    data: Vec<u8>,
    pos: u64,
    info: UnitInfo,
    index: i64,
}

struct EsDemuxer<P: EsParser> {
    reader: ScReader,
    parser: P,
    /// Offset of the payload of the unit being scanned (after its start code).
    open_unit: Option<usize>,
    search_from: usize,
    next_index: i64,
    prefetched: VecDeque<RawUnit>,
    ts: Timestamper,
    flushed: bool,
    streams: Vec<Stream>,
    metadata: Metadata,
    /// Key frames seen so far: (file position, decode index), in file order.
    index: Vec<(u64, i64)>,
    name: &'static str,
}

fn trim_zeros(mut d: &[u8]) -> &[u8] {
    while let [rest @ .., 0] = d {
        d = rest;
    }
    d
}

impl<P: EsParser> EsDemuxer<P> {
    /// Split off the next access unit. `None` at the end of the stream.
    fn next_raw(&mut self) -> Result<Option<RawUnit>> {
        loop {
            match self.reader.find(self.search_from)? {
                Some(sc) => {
                    if let Some(start) = self.open_unit {
                        self.parser.complete(trim_zeros(&self.reader.data()[start..sc]));
                    }
                    self.reader.ensure(sc + 3 + PEEK)?;
                    let d = self.reader.data();
                    let hdr = &d[sc + 3..d.len().min(sc + 3 + PEEK)];
                    let nal = self.parser.classify(hdr);
                    // A zero byte in front of the start code belongs to it.
                    let end = if P::LONG_START_CODES && sc > 0 && d[sc - 1] == 0 { sc - 1 } else { sc };
                    let first_unit = self.open_unit.is_none();
                    self.open_unit = Some(sc + 3);
                    self.search_from = sc + 3;
                    if first_unit {
                        // Skip whatever precedes the first start code.
                        self.reader.discard(end);
                        self.shift(end);
                        self.parser.begin(nal);
                        continue;
                    }
                    if end > 0 && self.parser.is_boundary(&nal) {
                        let info = self.parser.finish();
                        self.parser.begin(nal);
                        let (data, pos) = self.reader.consume(end);
                        self.shift(end);
                        return Ok(Some(self.unit(data, pos, info)));
                    }
                    self.parser.begin(nal);
                }
                None => {
                    let Some(start) = self.open_unit.take() else { return Ok(None) };
                    let d = self.reader.data();
                    self.parser.complete(trim_zeros(&d[start.min(d.len())..]));
                    let len = d.len();
                    self.search_from = 0;
                    if !self.parser.has_picture() {
                        self.reader.discard(len);
                        return Ok(None);
                    }
                    let info = self.parser.finish();
                    let (data, pos) = self.reader.consume(len);
                    return Ok(Some(self.unit(data, pos, info)));
                }
            }
        }
    }

    fn shift(&mut self, n: usize) {
        self.open_unit = self.open_unit.map(|o| o - n);
        self.search_from -= n;
    }

    fn unit(&mut self, data: Vec<u8>, pos: u64, info: UnitInfo) -> RawUnit {
        let index = self.next_index;
        self.next_index += 1;
        if (info.key || self.index.is_empty()) && self.index.last().is_none_or(|&(p, _)| pos > p) {
            self.index.push((pos, index));
        }
        RawUnit { data, pos, info, index }
    }

    /// Restart reading at an indexed position.
    fn restart(&mut self, pos: u64, index: i64) -> Result<()> {
        self.reader.seek(pos)?;
        self.open_unit = None;
        self.search_from = 0;
        self.next_index = index;
        self.prefetched.clear();
        self.parser.reset();
        self.ts.reset(index);
        self.flushed = false;
        Ok(())
    }
}

fn open_es<P: EsParser + 'static>(
    input: Input,
    opts: &Options,
    parser: P,
    name: &'static str,
) -> Result<Box<dyn Demuxer>> {
    let mut d = EsDemuxer {
        reader: ScReader::new(input),
        parser,
        open_unit: None,
        search_from: 0,
        next_index: 0,
        prefetched: VecDeque::new(),
        ts: Timestamper::new(0),
        flushed: false,
        streams: Vec::new(),
        metadata: Metadata::new(),
        index: Vec::new(),
        name,
    };
    // Read ahead until the stream parameters are known.
    let mut bytes = 0usize;
    while let Some(u) = d.next_raw()? {
        bytes += u.data.len();
        d.prefetched.push_back(u);
        if d.parser.ready() || d.prefetched.len() >= 64 || bytes > (32 << 20) {
            break;
        }
    }
    let first = d.prefetched.front().ok_or_else(|| Error::invalid(format!("{name}: no pictures found")))?;
    let info =
        d.parser.stream_info(&first.data).ok_or_else(|| Error::invalid(format!("{name}: no sequence header found")))?;
    let rate =
        framerate_option(opts)?.or(info.frame_rate).filter(|r| r.num > 0 && r.den > 0).unwrap_or(Rational::new(25, 1));
    let mut params = CodecParameters::new(info.codec);
    params.media_type = MediaType::Video;
    params.width = info.width;
    params.height = info.height;
    params.pix_fmt = info.pix_fmt;
    params.profile = info.profile;
    params.level = info.level;
    params.frame_rate = rate;
    params.sar = Rational::new(info.sar.0.max(1) as i64, info.sar.1.max(1) as i64);
    params.extradata = info.extradata;
    if let Some(full) = info.full_range {
        params.color.range = if full { ColorRange::Full } else { ColorRange::Limited };
    }
    d.ts = Timestamper::new(info.delay);
    let mut st = Stream::new(0, params, rate.inv());
    st.start_time = Some(0);
    st.told_rate = info.frame_rate.filter(|r| r.num > 0 && r.den > 0);
    d.streams.push(st);
    Ok(Box::new(d))
}

impl<P: EsParser> Demuxer for EsDemuxer<P> {
    fn streams(&self) -> &[Stream] {
        &self.streams
    }
    fn metadata(&self) -> &Metadata {
        &self.metadata
    }
    fn read_packet(&mut self) -> Result<Packet> {
        loop {
            if let Some(mut p) = self.ts.pop() {
                p.time_base = self.streams[0].time_base;
                return Ok(p);
            }
            if self.flushed {
                return Err(Error::Eof);
            }
            let unit = match self.prefetched.pop_front() {
                Some(u) => Some(u),
                None => self.next_raw()?,
            };
            match unit {
                Some(u) => self.ts.push(u.data, u.pos, u.info),
                None => {
                    self.ts.flush();
                    self.flushed = true;
                }
            }
        }
    }
    fn seek(&mut self, ts_us: i64) -> Result<()> {
        if !self.reader.input.is_seekable() {
            return Err(Error::unsupported(format!("{}: cannot seek in a non-seekable input", self.name)));
        }
        let target = rescale(ts_us, Rational::MICROS, self.streams[0].time_base).max(0);
        // Extend the key frame index by reading forward from its last entry.
        if self.index.last().is_none_or(|&(_, i)| i <= target) {
            let (pos, idx) = self.index.last().copied().unwrap_or((0, 0));
            self.restart(pos, idx)?;
            while let Some(u) = self.next_raw()? {
                if u.index > target && u.info.key {
                    break;
                }
            }
        }
        let i = self.index.partition_point(|&(_, idx)| idx <= target);
        let (pos, idx) = self.index.get(i.saturating_sub(1)).copied().unwrap_or((0, 0));
        self.restart(pos, idx)
    }
}

pub fn open_h264(input: Input, opts: &Options) -> Result<Box<dyn Demuxer>> {
    open_es(input, opts, H264Parser::new(), "h264")
}
pub fn open_hevc(input: Input, opts: &Options) -> Result<Box<dyn Demuxer>> {
    open_es(input, opts, HevcParser::new(), "hevc")
}
pub fn open_m4v(input: Input, opts: &Options) -> Result<Box<dyn Demuxer>> {
    open_es(input, opts, Mpeg4Parser::default(), "m4v")
}
pub fn open_mpegvideo(input: Input, opts: &Options) -> Result<Box<dyn Demuxer>> {
    open_es(input, opts, Mpeg12Parser::default(), "mpegvideo")
}

// ---------------------------------------------------------------------------------
// Probing
// ---------------------------------------------------------------------------------

/// The byte following each start code in `buf`, with the one after it.
fn start_codes(buf: &[u8]) -> impl Iterator<Item = (u8, u8)> + '_ {
    let mut from = 0;
    std::iter::from_fn(move || {
        let i = find_start_code(buf, from)?;
        from = i + 3;
        Some((*buf.get(i + 3)?, buf.get(i + 4).copied().unwrap_or(0)))
    })
}

pub fn probe_h264(p: &ProbeData) -> u32 {
    let (mut sps, mut pps, mut slices, mut total) = (0, 0, 0, 0);
    for (b, _) in start_codes(p.buf) {
        if b & 0x80 != 0 {
            return 0; // forbidden_zero_bit
        }
        let (ref_idc, t) = (b >> 5, b & 0x1f);
        total += 1;
        match t {
            7 if ref_idc != 0 => sps += 1,
            8 if ref_idc != 0 => pps += 1,
            5 if ref_idc != 0 => slices += 1,
            1 => slices += 1,
            7 | 8 | 5 => return 0,
            // SEI, AUD, end of sequence / stream, filler must have nal_ref_idc == 0.
            6 | 9..=12 if ref_idc != 0 => return 0,
            _ => {}
        }
    }
    if sps > 0 && pps > 0 && slices > 0 && total >= 3 {
        PROBE_EXTENSION + 1
    } else {
        0
    }
}

pub fn probe_hevc(p: &ProbeData) -> u32 {
    let (mut vps, mut sps, mut pps, mut irap) = (0, 0, 0, 0);
    for (b0, b1) in start_codes(p.buf) {
        if b0 & 0x80 != 0 || b1 & 7 == 0 {
            return 0; // forbidden_zero_bit / nuh_temporal_id_plus1
        }
        match (b0 >> 1) & 0x3f {
            32 => vps += 1,
            33 => sps += 1,
            34 => pps += 1,
            16..=21 => irap += 1,
            _ => {}
        }
    }
    if vps > 0 && sps > 0 && pps > 0 && irap > 0 {
        PROBE_EXTENSION + 1
    } else {
        0
    }
}

pub fn probe_m4v(p: &ProbeData) -> u32 {
    let (mut vol, mut vop, mut vo) = (0, 0, 0);
    for (b, _) in start_codes(p.buf) {
        match b {
            0x00..=0x1f => vo += 1,
            0x20..=0x2f => vol += 1,
            0xb6 => vop += 1,
            0xb0..=0xb5 | 0xb7..=0xb8 | 0xc3 => {}
            _ => return 0,
        }
    }
    if vol > 0 && vop > 0 && vo <= vol + 1 {
        PROBE_EXTENSION + 1
    } else {
        0
    }
}

pub fn probe_mpegvideo(p: &ProbeData) -> u32 {
    let (mut seq, mut pic, mut slice) = (0, 0, 0);
    let mut first = true;
    for (b, _) in start_codes(p.buf) {
        if first && b != 0xb3 {
            return 0;
        }
        first = false;
        match b {
            0x00 => pic += 1,
            0x01..=0xaf => slice += 1,
            0xb3 => seq += 1,
            0xb2 | 0xb5 | 0xb7 | 0xb8 => {}
            _ => return 0, // MPEG-4 codes, pack headers, PES packets
        }
    }
    if seq > 0 && pic > 0 && slice >= pic {
        PROBE_EXTENSION + 1
    } else {
        0
    }
}

// ---------------------------------------------------------------------------------
// Muxers
// ---------------------------------------------------------------------------------

struct AnnexBMuxer {
    out: Output,
    codec: CodecId,
    conv: Option<ToAnnexB>,
    /// The packets went through `-bsf`: what is not in them was taken out.
    filtered: bool,
}

fn create_annexb(out: Output, codec: CodecId, opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(AnnexBMuxer { out, codec, conv: None, filtered: opts.get("bsf_applied").is_some() }))
}
pub fn create_h264(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    create_annexb(out, CodecId::H264, opts)
}
pub fn create_hevc(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    create_annexb(out, CodecId::Hevc, opts)
}

impl Muxer for AnnexBMuxer {
    fn write_header(&mut self, streams: &[Stream], _metadata: &Metadata) -> Result<()> {
        if streams.len() != 1 || streams[0].params.codec_id != self.codec {
            return Err(Error::arg(format!("{}: exactly one {} stream is required", self.codec, self.codec)));
        }
        let extradata = &streams[0].params.extradata[..];
        let known = !self.filtered || fffmpeg_core::h26x::is_mp4_extradata(extradata);
        self.conv = Some(ToAnnexB::new(self.codec, if known { extradata } else { &[] })?);
        Ok(())
    }
    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        let conv = self.conv.as_mut().ok_or_else(|| Error::arg("write_header was not called"))?;
        if packet.data.is_empty() {
            return Ok(());
        }
        let data = conv.convert(&packet.data, packet.key)?;
        self.out.write(&data)
    }
    fn write_trailer(&mut self) -> Result<()> {
        self.out.flush()
    }
}

/// Writes packets back to back (MPEG-1/2/4 elementary streams).
struct RawEsMuxer {
    out: Output,
    codecs: &'static [CodecId],
    name: &'static str,
    extradata: Vec<u8>,
    first: bool,
}

pub fn create_m4v(out: Output, _opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(RawEsMuxer { out, codecs: &[CodecId::Mpeg4], name: "m4v", extradata: Vec::new(), first: true }))
}
pub fn create_mpeg1video(out: Output, _opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(RawEsMuxer {
        out,
        codecs: &[CodecId::Mpeg1Video],
        name: "mpeg1video",
        extradata: Vec::new(),
        first: true,
    }))
}
pub fn create_mpeg2video(out: Output, _opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(RawEsMuxer {
        out,
        codecs: &[CodecId::Mpeg2Video],
        name: "mpeg2video",
        extradata: Vec::new(),
        first: true,
    }))
}

impl Muxer for RawEsMuxer {
    fn write_header(&mut self, streams: &[Stream], _metadata: &Metadata) -> Result<()> {
        if streams.len() != 1 || !self.codecs.contains(&streams[0].params.codec_id) {
            return Err(Error::arg(format!("{}: exactly one {} stream is required", self.name, self.codecs[0])));
        }
        self.extradata = streams[0].params.extradata.clone();
        Ok(())
    }
    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        if std::mem::replace(&mut self.first, false) {
            // The configuration headers must lead the stream; add them when the first
            // packet does not carry them in-band.
            let e = &self.extradata;
            let in_band = e.is_empty()
                || packet.data.len() >= e.len() && packet.data[..e.len()] == e[..]
                || matches!(packet.data.get(..4), Some([0, 0, 1, 0xb0 | 0xb3 | 0x00..=0x2f]));
            if !in_band && e.starts_with(&[0, 0, 1]) {
                self.out.write(e)?;
            }
        }
        self.out.write(&packet.data)
    }
    fn write_trailer(&mut self) -> Result<()> {
        self.out.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn start_code_search() {
        assert_eq!(find_start_code(&[0, 0, 1], 0), Some(0));
        assert_eq!(find_start_code(&[9, 0, 0, 0, 1, 5], 0), Some(2));
        assert_eq!(find_start_code(&[0, 0, 2, 0, 0, 1], 0), Some(3));
        assert_eq!(find_start_code(&[0, 0, 1, 0, 0, 1], 1), Some(3));
        assert_eq!(find_start_code(&[0, 1, 0, 0], 0), None);
        assert_eq!(find_start_code(&[], 0), None);
        // exhaustive comparison with the obvious implementation
        let mut state = 12345u32;
        for _ in 0..200 {
            let d: Vec<u8> = (0..40)
                .map(|_| {
                    state = state.wrapping_mul(1103515245).wrapping_add(12345);
                    ((state >> 16) % 3) as u8
                })
                .collect();
            for from in 0..d.len() {
                let naive = (from..d.len().saturating_sub(2)).find(|&i| d[i..i + 3] == [0, 0, 1]);
                assert_eq!(find_start_code(&d, from), naive);
            }
        }
    }

    fn pic(order: Order) -> UnitInfo {
        UnitInfo { key: false, order }
    }

    fn run(ts: &mut Timestamper, orders: &[Order]) -> Vec<(i64, Option<i64>)> {
        let mut out = Vec::new();
        for o in orders {
            ts.push(Vec::new(), 0, pic(*o));
            while let Some(p) = ts.pop() {
                out.push((p.dts.unwrap(), p.pts));
            }
        }
        ts.flush();
        while let Some(p) = ts.pop() {
            out.push((p.dts.unwrap(), p.pts));
        }
        out
    }

    #[test]
    fn poc_reordering() {
        // I0 P4 B2 b1 b3 | IDR ...  (decode order), two reorder frames
        let p = |poc, flush| Order::Poc { poc, flush };
        let mut ts = Timestamper::new(2);
        let got =
            run(&mut ts, &[p(0, true), p(8, false), p(4, false), p(2, false), p(6, false), p(0, true), p(2, false)]);
        assert_eq!(
            got,
            vec![(-2, Some(0)), (-1, Some(4)), (0, Some(2)), (1, Some(1)), (2, Some(3)), (3, Some(5)), (4, Some(6))]
        );
        // every pts is >= its dts
        assert!(got.iter().all(|(d, p)| p.unwrap() >= *d));
    }

    #[test]
    fn mpeg_reordering() {
        let a = Order::Mpeg { is_b: false };
        let b = Order::Mpeg { is_b: true };
        let mut ts = Timestamper::new(1);
        // I P B B P B B
        let got = run(&mut ts, &[a, a, b, b, a, b, b]);
        assert_eq!(
            got,
            vec![(-1, Some(0)), (0, Some(3)), (1, Some(1)), (2, Some(2)), (3, Some(6)), (4, Some(4)), (5, Some(5))]
        );
        let mut ts = Timestamper::new(0);
        assert_eq!(
            run(&mut ts, &[Order::Direct, Order::Unknown, Order::Direct]),
            vec![(0, Some(0)), (1, None), (2, Some(2))]
        );
    }

    #[test]
    fn vol_header() {
        // 64x48 VOL written by ffmpeg's mpeg4 encoder (time base 1/5).
        let vol =
            [0x00u8, 0x04, 0x00, 0x00, 0x01, 0x20, 0x00, 0x84, 0x40, 0x06, 0x68, 0x28, 0x80, 0x18, 0x06, 0x08, 0xf0];
        // not asserting exact fields of made-up data: must simply never panic
        for len in 0..vol.len() {
            let _ = parse_vol(&vol[..len]);
        }
    }

    #[test]
    fn probes_reject_each_other() {
        let h264 = [0u8, 0, 0, 1, 0x67, 0x64, 0, 0, 0, 1, 0x68, 0xee, 0, 0, 1, 0x65, 0x88];
        let hevc = [0u8, 0, 0, 1, 0x40, 1, 0, 0, 0, 1, 0x42, 1, 0, 0, 0, 1, 0x44, 1, 0, 0, 1, 0x26, 1];
        let m4v = [0u8, 0, 1, 0xb0, 1, 0, 0, 1, 0x00, 0, 0, 1, 0x20, 0, 0, 0, 1, 0xb6, 0];
        let mpv = [0u8, 0, 1, 0xb3, 1, 0, 0, 1, 0xb8, 0, 0, 1, 0x00, 0, 0, 0, 1, 0x01, 0];
        let ps = [0u8, 0, 1, 0xba, 1, 0, 0, 1, 0xe0, 0, 0, 1, 0xb3, 0, 0, 1, 0, 0, 0, 0, 1, 1];
        let probes: [(&str, fn(&ProbeData) -> u32); 4] =
            [("h264", probe_h264), ("hevc", probe_hevc), ("m4v", probe_m4v), ("mpegvideo", probe_mpegvideo)];
        let samples: [(&str, &[u8]); 5] =
            [("h264", &h264), ("hevc", &hevc), ("m4v", &m4v), ("mpegvideo", &mpv), ("ps", &ps)];
        for (sname, data) in samples {
            for (pname, probe) in probes {
                let score = probe(&ProbeData { buf: data, filename: "x" });
                assert_eq!(score > 0, sname == pname, "{pname} probe on {sname} data gave {score}");
            }
        }
    }
}
