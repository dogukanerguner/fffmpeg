//! AV1 helpers (OBU walking, sequence header parsing, `av1C`) and the raw `obu`
//! format: AV1 low-overhead bitstream (Section 5) with temporal delimiters.
use fffmpeg_core::bits::BitReader;
use fffmpeg_core::{
    CodecId, CodecParameters, ColorRange, Demuxer, Error, Input, Metadata, Muxer, Options, Output, Packet, PixelFormat,
    ProbeData, Rational, Result, Stream,
};

pub const OBU_SEQUENCE_HEADER: u8 = 1;
pub const OBU_TEMPORAL_DELIMITER: u8 = 2;
pub const OBU_FRAME_HEADER: u8 = 3;
pub const OBU_FRAME: u8 = 6;

/// One OBU inside a buffer.
#[derive(Clone, Copy, Debug)]
pub struct Obu<'a> {
    pub obu_type: u8,
    /// The complete OBU (header, size field, payload).
    pub raw: &'a [u8],
    pub payload: &'a [u8],
}

/// Read a LEB128 value. Returns (value, bytes used).
pub fn leb128(data: &[u8]) -> Option<(u64, usize)> {
    let mut v = 0u64;
    for (i, &b) in data.iter().take(8).enumerate() {
        v |= ((b & 0x7f) as u64) << (7 * i);
        if b & 0x80 == 0 {
            return Some((v, i + 1));
        }
    }
    None
}

/// Parse the OBU header at the start of `data`: (type, header length incl. size field, payload size).
/// An OBU without a size field extends to the end of `data` (`None` payload size).
pub fn obu_header(data: &[u8]) -> Option<(u8, usize, Option<usize>)> {
    let b = *data.first()?;
    if b & 0x80 != 0 {
        return None; // forbidden bit
    }
    let obu_type = (b >> 3) & 15;
    let ext = b & 4 != 0;
    let has_size = b & 2 != 0;
    let mut hdr = 1 + ext as usize;
    if data.len() < hdr {
        return None;
    }
    if has_size {
        let (size, n) = leb128(&data[hdr..])?;
        hdr += n;
        if size > u32::MAX as u64 {
            return None;
        }
        Some((obu_type, hdr, Some(size as usize)))
    } else {
        Some((obu_type, hdr, None))
    }
}

/// Split a buffer into OBUs. Stops silently at the first malformed OBU.
pub fn obus(mut data: &[u8]) -> Vec<Obu<'_>> {
    let mut out = Vec::new();
    while !data.is_empty() {
        let Some((obu_type, hdr, size)) = obu_header(data) else { break };
        let size = size.unwrap_or(data.len().saturating_sub(hdr));
        let Some(end) = hdr.checked_add(size).filter(|&e| e <= data.len()) else { break };
        out.push(Obu { obu_type, raw: &data[..end], payload: &data[hdr..end] });
        data = &data[end..];
    }
    out
}

/// The fields of a sequence header OBU that containers care about.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SequenceHeader {
    pub profile: u8,
    pub level: u8,
    pub tier: u8,
    pub still_picture: bool,
    pub reduced_still_picture_header: bool,
    pub width: usize,
    pub height: usize,
    pub bit_depth: u8,
    pub monochrome: bool,
    pub subsampling_x: bool,
    pub subsampling_y: bool,
    pub chroma_sample_position: u8,
    pub full_range: bool,
    /// Frames per second when the stream signals a constant picture interval.
    pub frame_rate: Option<Rational>,
}

impl SequenceHeader {
    /// Parse the payload of a sequence header OBU.
    pub fn parse(payload: &[u8]) -> Result<SequenceHeader> {
        let mut r = BitReader::new(payload);
        let mut s = SequenceHeader { profile: r.read(3)? as u8, ..Default::default() };
        s.still_picture = r.read_bit()?;
        s.reduced_still_picture_header = r.read_bit()?;
        if s.reduced_still_picture_header {
            s.level = r.read(5)? as u8;
        } else {
            let mut decoder_model = false;
            let mut buffer_delay_len = 0;
            if r.read_bit()? {
                // timing_info
                let units = r.read(32)?;
                let scale = r.read(32)?;
                if r.read_bit()? {
                    // uvlc num_ticks_per_picture_minus_1
                    let mut zeros = 0;
                    while !r.read_bit()? {
                        zeros += 1;
                        if zeros > 32 {
                            return Err(Error::invalid("bad uvlc in AV1 sequence header"));
                        }
                    }
                    let ticks = if zeros >= 32 { u32::MAX as u64 } else { (r.read(zeros)? as u64) + (1u64 << zeros) };
                    if units > 0 && scale > 0 {
                        s.frame_rate = Some(Rational::new(scale as i64, units as i64 * ticks as i64).reduced());
                    }
                }
                decoder_model = r.read_bit()?;
                if decoder_model {
                    buffer_delay_len = r.read(5)? + 1;
                    r.read(32)?;
                    r.read(10)?;
                }
            }
            let initial_display_delay = r.read_bit()?;
            let op_count = r.read(5)? + 1;
            for i in 0..op_count {
                r.read(12)?;
                let level = r.read(5)? as u8;
                let tier = if level > 7 { r.read(1)? as u8 } else { 0 };
                if i == 0 {
                    s.level = level;
                    s.tier = tier;
                }
                if decoder_model && r.read_bit()? {
                    r.read_u64(buffer_delay_len)?;
                    r.read_u64(buffer_delay_len)?;
                    r.read(1)?;
                }
                if initial_display_delay && r.read_bit()? {
                    r.read(4)?;
                }
            }
        }
        let wbits = r.read(4)? + 1;
        let hbits = r.read(4)? + 1;
        s.width = r.read(wbits)? as usize + 1;
        s.height = r.read(hbits)? as usize + 1;
        if !s.reduced_still_picture_header && r.read_bit()? {
            r.read(7)?;
        }
        r.read(3)?; // 128x128, filter_intra, intra_edge
        if !s.reduced_still_picture_header {
            r.read(4)?;
            let order_hint = r.read_bit()?;
            if order_hint {
                r.read(2)?;
            }
            let force_sct = if r.read_bit()? { 2 } else { r.read(1)? };
            if force_sct > 0 && !r.read_bit()? {
                r.read(1)?;
            }
            if order_hint {
                r.read(3)?;
            }
        }
        r.read(3)?; // superres, cdef, restoration
                    // color_config
        let high_bitdepth = r.read_bit()?;
        s.bit_depth = if s.profile == 2 && high_bitdepth {
            if r.read_bit()? {
                12
            } else {
                10
            }
        } else if high_bitdepth {
            10
        } else {
            8
        };
        s.monochrome = if s.profile == 1 { false } else { r.read_bit()? };
        let (cp, tc, mc) = if r.read_bit()? { (r.read(8)?, r.read(8)?, r.read(8)?) } else { (2, 2, 2) };
        if s.monochrome {
            s.full_range = r.read_bit()?;
            s.subsampling_x = true;
            s.subsampling_y = true;
        } else if cp == 1 && tc == 13 && mc == 0 {
            s.full_range = true;
        } else {
            s.full_range = r.read_bit()?;
            match s.profile {
                0 => {
                    s.subsampling_x = true;
                    s.subsampling_y = true;
                }
                1 => {}
                _ => {
                    if s.bit_depth == 12 {
                        s.subsampling_x = r.read_bit()?;
                        s.subsampling_y = if s.subsampling_x { r.read_bit()? } else { false };
                    } else {
                        s.subsampling_x = true;
                    }
                }
            }
            if s.subsampling_x && s.subsampling_y {
                s.chroma_sample_position = r.read(2)? as u8;
            }
        }
        Ok(s)
    }

    pub fn pix_fmt(&self) -> Option<PixelFormat> {
        use PixelFormat::*;
        Some(match (self.bit_depth, self.monochrome, self.subsampling_x, self.subsampling_y) {
            (8, true, _, _) => Gray8,
            (8, false, true, true) => Yuv420p,
            (8, false, true, false) => Yuv422p,
            (8, false, false, false) => Yuv444p,
            (10, false, true, true) => Yuv420p10le,
            (10, false, true, false) => Yuv422p10le,
            (10, false, false, false) => Yuv444p10le,
            (12, false, true, true) => Yuv420p12le,
            (12, false, true, false) => Yuv422p12le,
            (12, false, false, false) => Yuv444p12le,
            _ => return None,
        })
    }

    /// Fill codec parameters from this header.
    pub fn apply(&self, p: &mut CodecParameters) {
        p.width = self.width;
        p.height = self.height;
        p.profile = Some(self.profile as i32);
        p.level = Some(self.level as i32);
        if let Some(f) = self.pix_fmt() {
            p.pix_fmt = Some(f);
        }
        p.color.range = if self.full_range { ColorRange::Full } else { ColorRange::Limited };
    }

    /// Build an `av1C` record from this header and the raw sequence header OBU.
    pub fn av1c(&self, seq_obu: &[u8]) -> Vec<u8> {
        let mut o = vec![
            0x81,
            (self.profile << 5) | (self.level & 31),
            (self.tier << 7)
                | (((self.bit_depth > 8) as u8) << 6)
                | (((self.bit_depth == 12) as u8) << 5)
                | ((self.monochrome as u8) << 4)
                | ((self.subsampling_x as u8) << 3)
                | ((self.subsampling_y as u8) << 2)
                | (self.chroma_sample_position & 3),
            0,
        ];
        o.extend_from_slice(seq_obu);
        o
    }
}

/// Find and parse the first sequence header in a buffer of OBUs. Returns it with its raw OBU.
pub fn find_sequence_header(data: &[u8]) -> Option<(SequenceHeader, &[u8])> {
    obus(data)
        .into_iter()
        .find(|o| o.obu_type == OBU_SEQUENCE_HEADER)
        .and_then(|o| SequenceHeader::parse(o.payload).ok().map(|s| (s, o.raw)))
}

/// The sequence header stored in an `av1C` record (or in bare OBU extradata).
pub fn sequence_header_from_extradata(extradata: &[u8]) -> Option<(SequenceHeader, &[u8])> {
    if extradata.len() > 4 && extradata[0] == 0x81 {
        find_sequence_header(&extradata[4..])
    } else {
        find_sequence_header(extradata)
    }
}

/// Make an `av1C` record from whatever the stream offers (existing record, raw OBUs or a key packet).
pub fn make_av1c(extradata: &[u8], first_packet: &[u8]) -> Option<Vec<u8>> {
    if extradata.len() >= 4 && extradata[0] == 0x81 {
        return Some(extradata.to_vec());
    }
    let (seq, raw) = find_sequence_header(extradata).or_else(|| find_sequence_header(first_packet))?;
    Some(seq.av1c(raw))
}

/// Does this temporal unit start with a key frame? `reduced` is the
/// `reduced_still_picture_header` flag of the active sequence header (updated when the unit
/// carries a sequence header itself).
pub fn is_keyframe(tu: &[u8], reduced: &mut bool) -> bool {
    for o in obus(tu) {
        match o.obu_type {
            OBU_SEQUENCE_HEADER => {
                if let Ok(s) = SequenceHeader::parse(o.payload) {
                    *reduced = s.reduced_still_picture_header;
                }
            }
            OBU_FRAME_HEADER | OBU_FRAME => {
                if *reduced {
                    return true;
                }
                let Some(&b) = o.payload.first() else { return false };
                // show_existing_frame(1) frame_type(2) show_frame(1)
                return b & 0x80 == 0 && (b >> 5) & 3 == 0;
            }
            _ => {}
        }
    }
    false
}

/// Does the buffer begin with a temporal delimiter OBU?
pub fn starts_with_temporal_delimiter(data: &[u8]) -> bool {
    matches!(obu_header(data), Some((OBU_TEMPORAL_DELIMITER, _, _)))
}

/// A temporal delimiter OBU with a size field.
pub const TEMPORAL_DELIMITER: [u8; 2] = [0x12, 0x00];

// ---------------------------------------------------------------------------------
// obu demuxer / muxer
// ---------------------------------------------------------------------------------

pub fn probe(p: &ProbeData) -> u32 {
    let b = p.buf;
    if !b.starts_with(&TEMPORAL_DELIMITER) {
        return 0;
    }
    // A sequence header must follow, then a plausible chain of OBUs.
    let mut pos = 2;
    let mut seq = false;
    let mut count = 0;
    while pos < b.len() && count < 16 {
        let Some((t, hdr, Some(size))) = obu_header(&b[pos..]) else { return 0 };
        if t == 0 || (9..15).contains(&t) {
            return 0;
        }
        if count == 0 && t != OBU_SEQUENCE_HEADER {
            return 0;
        }
        if t == OBU_SEQUENCE_HEADER {
            let end = pos + hdr + size;
            if end > b.len() || SequenceHeader::parse(&b[pos + hdr..end]).is_err() {
                return 0;
            }
            seq = true;
        }
        pos += hdr + size;
        count += 1;
    }
    if seq {
        fffmpeg_core::PROBE_EXTENSION + 1
    } else {
        0
    }
}

/// Maximum size of one temporal unit we are willing to buffer.
const MAX_TU: usize = 256 << 20;

struct ObuDemuxer {
    input: Input,
    streams: Vec<Stream>,
    metadata: Metadata,
    index: i64,
    reduced: bool,
    /// Packets parsed while looking for the stream parameters.
    pending: std::collections::VecDeque<Packet>,
    eof: bool,
    data_start: u64,
}

impl ObuDemuxer {
    /// Read one temporal unit: everything from a temporal delimiter up to the next one.
    fn read_tu(&mut self) -> Result<(Vec<u8>, u64)> {
        if self.eof {
            return Err(Error::Eof);
        }
        let pos = self.input.tell();
        let mut tu = Vec::new();
        loop {
            let head = self.input.peek(10)?;
            if head.is_empty() {
                self.eof = true;
                break;
            }
            let (t, hdr, size) = match obu_header(head) {
                Some((t, hdr, Some(size))) => (t, hdr, size),
                _ => {
                    if tu.is_empty() {
                        return Err(Error::invalid("obu: malformed OBU header (a size field is required)"));
                    }
                    // Trailing garbage: stop cleanly with what we have.
                    self.eof = true;
                    break;
                }
            };
            if t == OBU_TEMPORAL_DELIMITER && !tu.is_empty() {
                break;
            }
            let total = hdr + size;
            if tu.len() + total > MAX_TU {
                return Err(Error::invalid("obu: temporal unit too large"));
            }
            let start = tu.len();
            tu.resize(start + total, 0);
            if let Err(e) = self.input.read_exact(&mut tu[start..]) {
                if !e.is_eof() {
                    return Err(e);
                }
                // truncated last OBU: drop it
                tu.truncate(start);
                self.eof = true;
                break;
            }
        }
        if tu.is_empty() {
            return Err(Error::Eof);
        }
        Ok((tu, pos))
    }

    fn next_packet(&mut self) -> Result<Packet> {
        let (data, pos) = self.read_tu()?;
        let key = is_keyframe(&data, &mut self.reduced);
        let mut p = Packet::new(0, data);
        p.pts = Some(self.index);
        p.dts = Some(self.index);
        p.duration = 1;
        p.key = key;
        p.pos = Some(pos);
        self.index += 1;
        Ok(p)
    }
}

pub fn open(input: Input, opts: &Options) -> Result<Box<dyn Demuxer>> {
    let mut d = ObuDemuxer {
        data_start: input.tell(),
        input,
        streams: Vec::new(),
        metadata: Metadata::new(),
        index: 0,
        reduced: false,
        pending: Default::default(),
        eof: false,
    };
    let mut params = CodecParameters::new(CodecId::Av1);
    let mut rate = crate::es::framerate_option(opts)?;
    // Look for a sequence header in the first few temporal units.
    for _ in 0..8 {
        match d.next_packet() {
            Ok(p) => {
                let found = find_sequence_header(&p.data).map(|(s, _)| s);
                d.pending.push_back(p);
                if let Some(seq) = found {
                    seq.apply(&mut params);
                    if rate.is_none() {
                        rate = seq.frame_rate;
                    }
                    break;
                }
            }
            Err(Error::Eof) => break,
            Err(e) => return Err(e),
        }
    }
    if d.pending.is_empty() {
        return Err(Error::invalid("obu: no temporal units found"));
    }
    let rate = rate.filter(|r| r.num > 0 && r.den > 0).unwrap_or(Rational::new(25, 1));
    params.frame_rate = rate;
    d.streams.push(Stream::new(0, params, rate.inv()));
    Ok(Box::new(d))
}

impl Demuxer for ObuDemuxer {
    fn streams(&self) -> &[Stream] {
        &self.streams
    }
    fn metadata(&self) -> &Metadata {
        &self.metadata
    }
    fn read_packet(&mut self) -> Result<Packet> {
        let mut p = match self.pending.pop_front() {
            Some(p) => p,
            None => self.next_packet()?,
        };
        p.time_base = self.streams[0].time_base;
        Ok(p)
    }
    fn seek(&mut self, ts_us: i64) -> Result<()> {
        // No index: restart and skip forward to the last key frame at or before the target.
        let tb = self.streams[0].time_base;
        let target = fffmpeg_core::rescale(ts_us, Rational::MICROS, tb).max(0);
        self.input.seek(self.data_start)?;
        self.pending.clear();
        self.eof = false;
        self.index = 0;
        self.reduced = false;
        let mut best: Option<(u64, i64)> = None;
        loop {
            let pos = self.input.tell();
            let idx = self.index;
            match self.next_packet() {
                Ok(p) => {
                    if idx > target && best.is_some() {
                        break;
                    }
                    if p.key || best.is_none() {
                        best = Some((pos, idx));
                    }
                }
                Err(Error::Eof) => break,
                Err(e) => return Err(e),
            }
        }
        let (pos, idx) = best.unwrap_or((self.data_start, 0));
        self.input.seek(pos)?;
        self.eof = false;
        self.index = idx;
        Ok(())
    }
}

struct ObuMuxer {
    out: Output,
}

pub fn create(out: Output, _opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(ObuMuxer { out }))
}

impl Muxer for ObuMuxer {
    fn write_header(&mut self, streams: &[Stream], _metadata: &Metadata) -> Result<()> {
        if streams.len() != 1 || streams[0].params.codec_id != CodecId::Av1 {
            return Err(Error::arg("obu: exactly one AV1 stream is required"));
        }
        Ok(())
    }
    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        if packet.data.is_empty() {
            return Ok(());
        }
        if !starts_with_temporal_delimiter(&packet.data) {
            self.out.write(&TEMPORAL_DELIMITER)?;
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
    fn leb_and_headers() {
        assert_eq!(leb128(&[0x05]), Some((5, 1)));
        assert_eq!(leb128(&[0xe5, 0x8e, 0x26]), Some((624485, 3)));
        assert_eq!(leb128(&[0x80]), None);
        assert_eq!(obu_header(&[0x12, 0x00]), Some((OBU_TEMPORAL_DELIMITER, 2, Some(0))));
        assert_eq!(obu_header(&[0x80]), None);
        let data = [0x12, 0x00, 0x0a, 0x02, 0xaa, 0xbb, 0x32, 0x01, 0x10];
        let o = obus(&data);
        assert_eq!(o.len(), 3);
        assert_eq!(o[1].obu_type, OBU_SEQUENCE_HEADER);
        assert_eq!(o[1].payload, &[0xaa, 0xbb]);
        assert_eq!(o[2].obu_type, OBU_FRAME);
        // truncated size never panics
        assert_eq!(obus(&[0x0a, 0x7f, 1, 2]).len(), 0);
    }

    #[test]
    fn sequence_header() {
        // Sequence header written by SVT-AV1 for a 64x48 8-bit 4:2:0 stream.
        let payload = [0x00, 0x00, 0x00, 0x02, 0xaf, 0xf7, 0x8d, 0x5f, 0x20, 0x08];
        let s = SequenceHeader::parse(&payload).unwrap();
        assert_eq!((s.width, s.height), (64, 48));
        assert_eq!(s.bit_depth, 8);
        assert_eq!(s.pix_fmt(), Some(PixelFormat::Yuv420p));
        let mut obu = vec![0x0a, 0x0a];
        obu.extend_from_slice(&payload);
        let c = s.av1c(&obu);
        assert_eq!(&c[..4], &[0x81, 0x00, 0x0c, 0x00]);
        assert_eq!(sequence_header_from_extradata(&c).unwrap().0, s);
        assert!(SequenceHeader::parse(&payload[..3]).is_err());
    }
}
