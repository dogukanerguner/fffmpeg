//! Codec specific configuration records used inside sample entries: MPEG-4
//! descriptors (`esds`), hvcC, av1C, vpcC, dOps, dac3/dec3 and friends.
use crate::boxes::{Rd, W};
use fffmpeg_core::bits::BitReader;
use fffmpeg_core::h26x::{unescape_rbsp, AacPce, AAC_SAMPLE_RATES};
use fffmpeg_core::{CodecId, Error, Result};

// ---------------------------------------------------------------------------------
// MPEG-4 descriptors
// ---------------------------------------------------------------------------------

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Esds {
    pub object_type: u8,
    pub stream_type: u8,
    pub max_bitrate: u32,
    pub avg_bitrate: u32,
    /// DecoderSpecificInfo payload.
    pub dsi: Vec<u8>,
}

fn descr_header(r: &mut Rd) -> Result<(u8, usize)> {
    let tag = r.u8()?;
    let mut len = 0usize;
    for _ in 0..4 {
        let b = r.u8()?;
        len = (len << 7) | (b & 0x7f) as usize;
        if b & 0x80 == 0 {
            break;
        }
    }
    Ok((tag, len))
}

/// Parse the body of an `esds` box (after the box header, including version/flags).
pub fn parse_esds(body: &[u8]) -> Result<Esds> {
    let mut r = Rd::new(body);
    r.skip(4)?;
    let mut e = Esds::default();
    let (tag, _) = descr_header(&mut r)?;
    if tag == 0x03 {
        r.skip(2)?;
        let flags = r.u8()?;
        if flags & 0x80 != 0 {
            r.skip(2)?;
        }
        if flags & 0x40 != 0 {
            let n = r.u8()? as usize;
            r.skip(n)?;
        }
        if flags & 0x20 != 0 {
            r.skip(2)?;
        }
    } else {
        // Some files start directly with the DecoderConfigDescriptor.
        r.p = 4;
    }
    let (tag, _) = descr_header(&mut r)?;
    if tag != 0x04 {
        return Err(Error::invalid("esds: missing DecoderConfigDescriptor"));
    }
    e.object_type = r.u8()?;
    e.stream_type = r.u8()? >> 2;
    r.skip(3)?;
    e.max_bitrate = r.u32()?;
    e.avg_bitrate = r.u32()?;
    if r.left() >= 2 {
        if let Ok((tag, len)) = descr_header(&mut r) {
            if tag == 0x05 {
                let len = len.min(r.left());
                e.dsi = r.bytes(len)?.to_vec();
            }
        }
    }
    Ok(e)
}

fn put_descr(w: &mut W, tag: u8, len: usize) {
    w.u8(tag);
    w.u8(0x80 | ((len >> 21) & 0x7f) as u8);
    w.u8(0x80 | ((len >> 14) & 0x7f) as u8);
    w.u8(0x80 | ((len >> 7) & 0x7f) as u8);
    w.u8((len & 0x7f) as u8);
}

/// Write a complete `esds` box.
pub fn write_esds(w: &mut W, es_id: u16, e: &Esds, buffer_size: u32) {
    w.full(b"esds", 0, 0, |w| {
        let dsi_len = if e.dsi.is_empty() { 0 } else { 5 + e.dsi.len() };
        let dec_len = 13 + dsi_len;
        put_descr(w, 0x03, 3 + 5 + dec_len + 5 + 1);
        w.u16(es_id);
        w.u8(0);
        put_descr(w, 0x04, dec_len);
        w.u8(e.object_type);
        w.u8((e.stream_type << 2) | 1);
        w.u24(buffer_size.min(0xff_ffff));
        w.u32(e.max_bitrate.max(e.avg_bitrate));
        w.u32(e.avg_bitrate);
        if !e.dsi.is_empty() {
            put_descr(w, 0x05, e.dsi.len());
            w.bytes(&e.dsi);
        }
        put_descr(w, 0x06, 1);
        w.u8(0x02);
    });
}

/// MPEG-4 object type indication → codec.
pub fn codec_from_object_type(ot: u8) -> CodecId {
    match ot {
        0x40 | 0x66 | 0x67 | 0x68 => CodecId::Aac,
        0x69 | 0x6B => CodecId::Mp3,
        0x20 => CodecId::Mpeg4,
        0x21 => CodecId::H264,
        0x23 => CodecId::Hevc,
        0x60..=0x65 => CodecId::Mpeg2Video,
        0x6A => CodecId::Mpeg1Video,
        0x6C => CodecId::Mjpeg,
        0x6D => CodecId::Png,
        0xA5 => CodecId::Ac3,
        0xA6 => CodecId::Eac3,
        0xA9 | 0xAA | 0xAB | 0xAC => CodecId::Dts,
        0xAD => CodecId::Opus,
        0xB1 => CodecId::Vp9,
        0xC1 => CodecId::Flac,
        0xDD => CodecId::Vorbis,
        _ => CodecId::Unknown,
    }
}

/// Fields of an AudioSpecificConfig that containers care about.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AscInfo {
    pub object_type: u8,
    pub sample_rate: u32,
    /// Output rate when SBR is signalled explicitly.
    pub ext_sample_rate: u32,
    pub channels: u16,
}

pub fn parse_asc(asc: &[u8]) -> Result<AscInfo> {
    fn object_type(r: &mut BitReader) -> Result<u8> {
        let ot = r.read(5)? as u8;
        Ok(if ot == 31 { 32 + r.read(6)? as u8 } else { ot })
    }
    fn rate(r: &mut BitReader) -> Result<u32> {
        let idx = r.read(4)? as usize;
        if idx == 15 {
            r.read(24)
        } else {
            AAC_SAMPLE_RATES.get(idx).copied().ok_or_else(|| Error::invalid("bad AAC sample rate index"))
        }
    }
    let mut r = BitReader::new(asc);
    let mut info = AscInfo { object_type: object_type(&mut r)?, ..Default::default() };
    info.sample_rate = rate(&mut r)?;
    let ch = r.read(4)? as u16;
    info.channels = match ch {
        0 => AacPce::of_config(asc).map_or(0, |p| p.channels as u16),
        7 => 8,
        c => c,
    };
    if info.object_type == 5 || info.object_type == 29 {
        info.ext_sample_rate = rate(&mut r)?;
        if info.object_type == 29 && info.channels == 1 {
            info.channels = 2; // parametric stereo
        }
    }
    Ok(info)
}

// ---------------------------------------------------------------------------------
// Opus
// ---------------------------------------------------------------------------------

/// `dOps` body → `OpusHead` identification header.
pub fn opus_head_from_dops(d: &[u8]) -> Result<Vec<u8>> {
    if d.len() < 11 {
        return Err(Error::invalid("dOps too short"));
    }
    let mut o = Vec::with_capacity(d.len() + 8);
    o.extend_from_slice(b"OpusHead");
    o.push(1);
    o.push(d[1]);
    o.extend_from_slice(&[d[3], d[2]]); // pre-skip
    o.extend_from_slice(&[d[7], d[6], d[5], d[4]]); // input sample rate
    o.extend_from_slice(&[d[9], d[8]]); // output gain
    o.extend_from_slice(&d[10..]); // mapping family (+ table)
    Ok(o)
}

/// `OpusHead` → `dOps` body. Falls back to a default header when `head` is unusable.
pub fn dops_from_opus_head(head: &[u8], channels: u16, sample_rate: u32, pre_skip: u16) -> Vec<u8> {
    if head.len() >= 19 && head.starts_with(b"OpusHead") {
        let mut o = vec![0, head[9], head[11], head[10], head[15], head[14], head[13], head[12], head[17], head[16]];
        o.extend_from_slice(&head[18..]);
        return o;
    }
    let mut o = vec![0, channels.clamp(1, 2) as u8];
    o.extend_from_slice(&pre_skip.to_be_bytes());
    o.extend_from_slice(&sample_rate.to_be_bytes());
    o.extend_from_slice(&[0, 0, 0]);
    o
}

/// Pre-skip (in 48 kHz samples) stored in an `OpusHead`.
pub fn opus_pre_skip(head: &[u8]) -> u32 {
    if head.len() >= 12 && head.starts_with(b"OpusHead") {
        u16::from_le_bytes([head[10], head[11]]) as u32
    } else {
        0
    }
}

// ---------------------------------------------------------------------------------
// H.264 helpers beyond fffmpeg_core::h26x
// ---------------------------------------------------------------------------------

/// (chroma_format_idc, bit_depth_luma, bit_depth_chroma) of a high profile SPS.
pub fn h264_sps_ext(sps: &[u8]) -> Option<(u8, u8, u8)> {
    if sps.len() < 5 {
        return None;
    }
    let profile = sps[1];
    if !matches!(profile, 100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135) {
        return None;
    }
    let rbsp = unescape_rbsp(&sps[4..]);
    let mut r = BitReader::new(&rbsp);
    r.read_ue().ok()?;
    let chroma = r.read_ue().ok()?;
    if chroma == 3 {
        r.read_bit().ok()?;
    }
    let bl = r.read_ue().ok()?.checked_add(8)?;
    let bc = r.read_ue().ok()?.checked_add(8)?;
    if chroma > 3 || bl > 14 || bc > 14 {
        return None;
    }
    Some((chroma as u8, bl as u8, bc as u8))
}

// ---------------------------------------------------------------------------------
// HEVC
// ---------------------------------------------------------------------------------

#[derive(Clone, Debug, Default, PartialEq)]
pub struct HevcSps {
    /// The 12 bytes of general profile / tier / level.
    pub ptl: [u8; 12],
    pub max_sub_layers: u8,
    pub temporal_id_nested: bool,
    pub chroma_format: u8,
    pub bit_depth_luma: u8,
    pub bit_depth_chroma: u8,
    pub width: usize,
    pub height: usize,
}

/// Parse the part of an HEVC SPS NAL unit (with its 2 byte header) needed for hvcC.
pub fn parse_hevc_sps(nal: &[u8]) -> Result<HevcSps> {
    if nal.len() < 16 {
        return Err(Error::invalid("HEVC SPS too short"));
    }
    let rbsp = unescape_rbsp(&nal[2..]);
    if rbsp.len() < 14 {
        return Err(Error::invalid("HEVC SPS too short"));
    }
    let mut r = BitReader::new(&rbsp);
    r.skip(4);
    let max_sub_layers_minus1 = r.read(3)? as usize;
    let nested = r.read_bit()?;
    let mut s =
        HevcSps { max_sub_layers: max_sub_layers_minus1 as u8 + 1, temporal_id_nested: nested, ..Default::default() };
    s.ptl.copy_from_slice(&rbsp[1..13]);
    r.skip(96);
    let mut profile_present = [false; 8];
    let mut level_present = [false; 8];
    for i in 0..max_sub_layers_minus1 {
        profile_present[i] = r.read_bit()?;
        level_present[i] = r.read_bit()?;
    }
    if max_sub_layers_minus1 > 0 {
        for _ in max_sub_layers_minus1..8 {
            r.read(2)?;
        }
    }
    for i in 0..max_sub_layers_minus1 {
        if profile_present[i] {
            r.read_u64(44)?;
            r.read_u64(44)?;
        }
        if level_present[i] {
            r.read(8)?;
        }
    }
    r.read_ue()?; // sps id
    let chroma = r.read_ue()?;
    if chroma > 3 {
        return Err(Error::invalid("HEVC SPS: bad chroma_format_idc"));
    }
    let mut separate = false;
    if chroma == 3 {
        separate = r.read_bit()?;
    }
    let mut width = r.read_ue()? as usize;
    let mut height = r.read_ue()? as usize;
    if r.read_bit()? {
        let (l, rr, t, b) =
            (r.read_ue()? as usize, r.read_ue()? as usize, r.read_ue()? as usize, r.read_ue()? as usize);
        let (sw, sh) = match (chroma, separate) {
            (1, false) => (2, 2),
            (2, false) => (2, 1),
            _ => (1, 1),
        };
        width = width.saturating_sub((l.saturating_add(rr)).saturating_mul(sw));
        height = height.saturating_sub((t.saturating_add(b)).saturating_mul(sh));
    }
    let bl = r.read_ue()?;
    let bc = r.read_ue()?;
    if bl > 8 || bc > 8 {
        return Err(Error::invalid("HEVC SPS: bad bit depth"));
    }
    s.chroma_format = chroma as u8;
    s.bit_depth_luma = bl as u8 + 8;
    s.bit_depth_chroma = bc as u8 + 8;
    s.width = width;
    s.height = height;
    Ok(s)
}

/// Parameter sets collected for an `hvcC` record.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HevcConfig {
    pub vps: Vec<Vec<u8>>,
    pub sps: Vec<Vec<u8>>,
    pub pps: Vec<Vec<u8>>,
    pub sei: Vec<Vec<u8>>,
}

impl HevcConfig {
    /// Collect VPS / SPS / PPS from NAL units. Returns `None` unless all three exist.
    pub fn from_nals<'a>(nals: impl IntoIterator<Item = &'a [u8]>) -> Option<HevcConfig> {
        let mut c = HevcConfig::default();
        for nal in nals {
            if nal.len() < 3 {
                continue;
            }
            let dst = match (nal[0] >> 1) & 0x3f {
                32 => &mut c.vps,
                33 => &mut c.sps,
                34 => &mut c.pps,
                _ => continue,
            };
            if !dst.iter().any(|n| n == nal) {
                dst.push(nal.to_vec());
            }
        }
        if c.vps.is_empty() || c.sps.is_empty() || c.pps.is_empty() {
            return None;
        }
        Some(c)
    }

    pub fn sps_info(&self) -> Result<HevcSps> {
        parse_hevc_sps(self.sps.first().ok_or_else(|| Error::invalid("no HEVC SPS"))?)
    }

    /// Serialise as an HEVCDecoderConfigurationRecord.
    pub fn to_hvcc(&self) -> Result<Vec<u8>> {
        let sps = self.sps_info()?;
        let mut o = vec![1u8];
        o.extend_from_slice(&sps.ptl);
        o.extend_from_slice(&[0xf0, 0x00]); // min_spatial_segmentation_idc
        o.push(0xfc); // parallelismType
        o.push(0xfc | sps.chroma_format);
        o.push(0xf8 | (sps.bit_depth_luma - 8));
        o.push(0xf8 | (sps.bit_depth_chroma - 8));
        o.extend_from_slice(&[0, 0]); // avgFrameRate
        o.push(((sps.max_sub_layers.min(7)) << 3) | ((sps.temporal_id_nested as u8) << 2) | 3);
        let arrays: [(u8, &Vec<Vec<u8>>); 4] = [(32, &self.vps), (33, &self.sps), (34, &self.pps), (39, &self.sei)];
        o.push(arrays.iter().filter(|(_, a)| !a.is_empty()).count() as u8);
        for (ty, list) in arrays {
            if list.is_empty() {
                continue;
            }
            o.push(0x80 | ty);
            o.extend_from_slice(&(list.len().min(0xffff) as u16).to_be_bytes());
            for n in list.iter().take(0xffff) {
                if n.len() > 0xffff {
                    return Err(Error::invalid("HEVC parameter set too large"));
                }
                o.extend_from_slice(&(n.len() as u16).to_be_bytes());
                o.extend_from_slice(n);
            }
        }
        Ok(o)
    }
}

// ---------------------------------------------------------------------------------
// AV1
// ---------------------------------------------------------------------------------

/// One OBU inside a buffer: (type, start of the OBU, end of the OBU, start of payload).
pub struct Obu {
    pub ty: u8,
    pub start: usize,
    pub end: usize,
    pub payload: usize,
}

/// Split a low-overhead-format buffer into OBUs. Stops silently at malformed data.
pub fn av1_obus(data: &[u8]) -> Vec<Obu> {
    let mut out = Vec::new();
    let mut p = 0;
    while p < data.len() {
        let start = p;
        let h = data[p];
        p += 1;
        if h & 0x80 != 0 {
            break;
        }
        let ty = (h >> 3) & 0xf;
        if h & 4 != 0 {
            p += 1;
        }
        let size = if h & 2 != 0 {
            let mut v = 0u64;
            let mut ok = false;
            for i in 0..8 {
                let Some(&b) = data.get(p) else { break };
                p += 1;
                v |= ((b & 0x7f) as u64) << (7 * i);
                if b & 0x80 == 0 {
                    ok = true;
                    break;
                }
            }
            if !ok {
                break;
            }
            v as usize
        } else {
            data.len().saturating_sub(p)
        };
        if p > data.len() || size > data.len() - p {
            break;
        }
        out.push(Obu { ty, start, end: p + size, payload: p });
        p += size;
    }
    out
}

/// Remove temporal delimiter OBUs (they are not stored in ISOBMFF samples).
pub fn av1_strip_temporal_delimiters(data: &[u8]) -> Option<Vec<u8>> {
    let obus = av1_obus(data);
    if !obus.iter().any(|o| o.ty == 2) || obus.last().map(|o| o.end) != Some(data.len()) {
        return None;
    }
    let mut out = Vec::with_capacity(data.len());
    for o in obus.iter().filter(|o| o.ty != 2) {
        out.extend_from_slice(&data[o.start..o.end]);
    }
    Some(out)
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Av1Seq {
    pub profile: u8,
    pub level: u8,
    pub tier: u8,
    pub high_bitdepth: bool,
    pub twelve_bit: bool,
    pub monochrome: bool,
    pub ss_x: bool,
    pub ss_y: bool,
    pub chroma_pos: u8,
    pub full_range: bool,
    /// Primaries, transfer and matrix, where the header has them.
    pub color: Option<[u8; 3]>,
    pub width: usize,
    pub height: usize,
}

/// Parse a sequence header OBU payload.
pub fn parse_av1_sequence_header(p: &[u8]) -> Result<Av1Seq> {
    let mut r = BitReader::new(p);
    let mut s = Av1Seq { profile: r.read(3)? as u8, ..Default::default() };
    r.read_bit()?; // still_picture
    let reduced = r.read_bit()?;
    let mut decoder_model = false;
    let mut buffer_delay_len = 0;
    if reduced {
        s.level = r.read(5)? as u8;
    } else {
        if r.read_bit()? {
            r.read(32)?;
            r.read(32)?;
            if r.read_bit()? {
                // uvlc
                let mut zeros = 0;
                while !r.read_bit()? {
                    zeros += 1;
                    if zeros >= 32 {
                        break;
                    }
                }
                if zeros > 0 && zeros < 32 {
                    r.read(zeros)?;
                }
            }
            decoder_model = r.read_bit()?;
            if decoder_model {
                buffer_delay_len = r.read(5)? + 1;
                r.read(32)?;
                r.read(5)?;
                r.read(5)?;
            }
        }
        let display_delay = r.read_bit()?;
        let ops = r.read(5)? + 1;
        for i in 0..ops {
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
                r.read_bit()?;
            }
            if display_delay && r.read_bit()? {
                r.read(4)?;
            }
        }
    }
    let wbits = r.read(4)? + 1;
    let hbits = r.read(4)? + 1;
    s.width = r.read(wbits)? as usize + 1;
    s.height = r.read(hbits)? as usize + 1;
    if !reduced && r.read_bit()? {
        r.read(7)?;
    }
    r.read(3)?; // 128x128, filter_intra, intra_edge
    if !reduced {
        r.read(4)?; // interintra, masked, warped, dual_filter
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
    s.high_bitdepth = r.read_bit()?;
    if s.profile == 2 && s.high_bitdepth {
        s.twelve_bit = r.read_bit()?;
    }
    s.monochrome = if s.profile == 1 { false } else { r.read_bit()? };
    let (mut cp, mut tc, mut mc) = (2, 2, 2);
    if r.read_bit()? {
        cp = r.read(8)?;
        tc = r.read(8)?;
        mc = r.read(8)?;
        s.color = Some([cp as u8, tc as u8, mc as u8]);
    }
    if s.monochrome {
        s.full_range = r.read_bit()?;
        s.ss_x = true;
        s.ss_y = true;
    } else if cp == 1 && tc == 13 && mc == 0 {
        // sRGB: 4:4:4
        s.full_range = true;
    } else {
        s.full_range = r.read_bit()?;
        match s.profile {
            0 => {
                s.ss_x = true;
                s.ss_y = true;
            }
            1 => {}
            _ => {
                if s.twelve_bit {
                    s.ss_x = r.read_bit()?;
                    if s.ss_x {
                        s.ss_y = r.read_bit()?;
                    }
                } else {
                    s.ss_x = true;
                }
            }
        }
        if s.ss_x && s.ss_y {
            s.chroma_pos = r.read(2)? as u8;
        }
    }
    Ok(s)
}

/// Build an `av1C` record from a temporal unit that contains a sequence header.
pub fn av1c_from_obus(data: &[u8]) -> Option<(Vec<u8>, Av1Seq)> {
    let obus = av1_obus(data);
    let sh = obus.iter().find(|o| o.ty == 1)?;
    let seq = parse_av1_sequence_header(&data[sh.payload..sh.end]).ok()?;
    let mut o = vec![
        0x81,
        (seq.profile << 5) | (seq.level & 0x1f),
        (seq.tier << 7)
            | ((seq.high_bitdepth as u8) << 6)
            | ((seq.twelve_bit as u8) << 5)
            | ((seq.monochrome as u8) << 4)
            | ((seq.ss_x as u8) << 3)
            | ((seq.ss_y as u8) << 2)
            | (seq.chroma_pos & 3),
        0,
    ];
    // configOBUs: the sequence header (re-emitted with a size field), then metadata OBUs.
    let hdr = data[sh.start];
    let ext = hdr & 4 != 0;
    o.push(hdr | 2);
    if ext {
        o.push(data[sh.start + 1]);
    }
    let mut len = sh.end - sh.payload;
    loop {
        let b = (len & 0x7f) as u8;
        len >>= 7;
        if len == 0 {
            o.push(b);
            break;
        }
        o.push(b | 0x80);
    }
    o.extend_from_slice(&data[sh.payload..sh.end]);
    Some((o, seq))
}

// ---------------------------------------------------------------------------------
// VP9
// ---------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vp9Info {
    pub profile: u8,
    pub bit_depth: u8,
    /// vpcC chroma subsampling code (1 = 4:2:0 colocated, 2 = 4:2:2, 3 = 4:4:4).
    pub chroma: u8,
    pub full_range: bool,
}

impl Default for Vp9Info {
    fn default() -> Self {
        Vp9Info { profile: 0, bit_depth: 8, chroma: 1, full_range: false }
    }
}

/// Parse the uncompressed header of a VP9 key frame.
pub fn parse_vp9_keyframe(data: &[u8]) -> Option<Vp9Info> {
    let mut r = BitReader::new(data);
    if r.read(2).ok()? != 2 {
        return None;
    }
    let lo = r.read(1).ok()?;
    let hi = r.read(1).ok()?;
    let profile = (hi << 1 | lo) as u8;
    if profile == 3 {
        r.read(1).ok()?;
    }
    if r.read_bit().ok()? {
        return None; // show_existing_frame
    }
    if r.read_bit().ok()? {
        return None; // not a key frame
    }
    r.read(2).ok()?;
    if r.read(24).ok()? != 0x498342 {
        return None;
    }
    let mut info = Vp9Info { profile, ..Default::default() };
    if profile >= 2 {
        info.bit_depth = if r.read_bit().ok()? { 12 } else { 10 };
    }
    let cs = r.read(3).ok()?;
    if cs != 7 {
        info.full_range = r.read_bit().ok()?;
        if profile == 1 || profile == 3 {
            let sx = r.read_bit().ok()?;
            let sy = r.read_bit().ok()?;
            info.chroma = match (sx, sy) {
                (true, true) => 1,
                (true, false) => 2,
                _ => 3,
            };
        }
    } else {
        info.full_range = true;
        info.chroma = 3;
    }
    Some(info)
}

// ---------------------------------------------------------------------------------
// AC-3 / E-AC-3
// ---------------------------------------------------------------------------------

const AC3_RATES: [u32; 3] = [48000, 44100, 32000];
const AC3_BITRATES: [u32; 19] =
    [32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640];
const AC3_CHANNELS: [u16; 8] = [2, 1, 2, 3, 3, 4, 4, 5];

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Ac3Info {
    pub fscod: u8,
    pub bsid: u8,
    pub bsmod: u8,
    pub acmod: u8,
    pub lfeon: bool,
    /// AC-3: bit rate code; E-AC-3: unused.
    pub bit_rate_code: u8,
    pub sample_rate: u32,
    pub channels: u16,
    /// kbit/s
    pub bit_rate: u32,
}

/// Parse an AC-3 or E-AC-3 sync frame header.
pub fn parse_ac3_frame(d: &[u8]) -> Option<Ac3Info> {
    if d.len() < 8 || d[0] != 0x0b || d[1] != 0x77 {
        return None;
    }
    let bsid = d[5] >> 3;
    let mut r = BitReader::new(&d[2..]);
    let mut i = Ac3Info { bsid, ..Default::default() };
    if bsid <= 10 {
        r.skip(16);
        i.fscod = r.read(2).ok()? as u8;
        let frmsizecod = r.read(6).ok()? as u8;
        r.skip(5);
        i.bsmod = r.read(3).ok()? as u8;
        i.acmod = r.read(3).ok()? as u8;
        if i.acmod & 1 != 0 && i.acmod != 1 {
            r.skip(2);
        }
        if i.acmod & 4 != 0 {
            r.skip(2);
        }
        if i.acmod == 2 {
            r.skip(2);
        }
        i.lfeon = r.read_bit().ok()?;
        i.bit_rate_code = frmsizecod >> 1;
        i.sample_rate = *AC3_RATES.get(i.fscod as usize)?;
        i.bit_rate = *AC3_BITRATES.get(i.bit_rate_code as usize)?;
    } else if bsid <= 16 {
        r.skip(5);
        let frmsiz = r.read(11).ok()? + 1;
        i.fscod = r.read(2).ok()? as u8;
        let (rate, blocks) = if i.fscod == 3 {
            let f2 = r.read(2).ok()? as usize;
            (*AC3_RATES.get(f2)? / 2, 6)
        } else {
            let nb = r.read(2).ok()? as usize;
            (AC3_RATES[i.fscod as usize], [1u32, 2, 3, 6][nb])
        };
        i.acmod = r.read(3).ok()? as u8;
        i.lfeon = r.read_bit().ok()?;
        i.sample_rate = rate;
        i.bit_rate = (frmsiz * 2 * 8) * rate / (blocks * 256) / 1000;
    } else {
        return None;
    }
    i.channels = AC3_CHANNELS[i.acmod as usize] + i.lfeon as u16;
    Some(i)
}

pub fn dac3_body(i: &Ac3Info) -> [u8; 3] {
    let v: u32 = ((i.fscod as u32) << 22)
        | ((i.bsid as u32) << 17)
        | ((i.bsmod as u32) << 14)
        | ((i.acmod as u32) << 11)
        | ((i.lfeon as u32) << 10)
        | ((i.bit_rate_code as u32) << 5);
    [(v >> 16) as u8, (v >> 8) as u8, v as u8]
}

pub fn dec3_body(i: &Ac3Info) -> [u8; 5] {
    let head: u16 = ((i.bit_rate.min(0x1fff) as u16) << 3) | 0; // num_ind_sub - 1 = 0
    let v: u32 = ((i.fscod as u32) << 22)
        | ((i.bsid as u32) << 17)
        | ((i.bsmod as u32) << 12)
        | ((i.acmod as u32) << 9)
        | ((i.lfeon as u32) << 8);
    [(head >> 8) as u8, head as u8, (v >> 16) as u8, (v >> 8) as u8, v as u8]
}

/// (sample_rate, channels, bit_rate) from a `dac3` body.
pub fn parse_dac3(d: &[u8]) -> Option<(u32, u16, u32)> {
    if d.len() < 3 {
        return None;
    }
    let v = u32::from_be_bytes([0, d[0], d[1], d[2]]);
    let fscod = (v >> 22) & 3;
    let acmod = (v >> 11) & 7;
    let lfe = (v >> 10) & 1;
    let br = AC3_BITRATES.get(((v >> 5) & 0x1f) as usize).copied().unwrap_or(0) * 1000;
    Some((*AC3_RATES.get(fscod as usize)?, AC3_CHANNELS[acmod as usize] + lfe as u16, br))
}

/// (sample_rate, channels, bit_rate) from a `dec3` body (first independent substream).
pub fn parse_dec3(d: &[u8]) -> Option<(u32, u16, u32)> {
    if d.len() < 5 {
        return None;
    }
    let data_rate = (u16::from_be_bytes([d[0], d[1]]) >> 3) as u32;
    let v = u32::from_be_bytes([0, d[2], d[3], d[4]]);
    let fscod = (v >> 22) & 3;
    let acmod = (v >> 9) & 7;
    let lfe = (v >> 8) & 1;
    let rate = AC3_RATES.get(fscod as usize).copied().unwrap_or(48000);
    Some((rate, AC3_CHANNELS[acmod as usize] + lfe as u16, data_rate * 1000))
}

// ---------------------------------------------------------------------------------
// Languages
// ---------------------------------------------------------------------------------

/// Macintosh language codes 0..=94 as the names ffmpeg reports for them ("" = none).
const MAC_LANGS: [&str; 95] = [
    "eng", "fra", "ger", "ita", "dut", "sve", "spa", "dan", "por", "nor", "heb", "jpn", "ara", "fin", "gre", "ice",
    "mlt", "tur", "hr", "chi", "urd", "hin", "tha", "kor", "lit", "pol", "hun", "est", "lav", "smi", "fo", "per",
    "rus", "chi", "", "iri", "alb", "ron", "ces", "slk", "slv", "yid", "sr", "mac", "bul", "ukr", "bel", "uzb", "kaz",
    "aze", "aze", "arm", "geo", "mol", "kir", "tgk", "tuk", "mon", "", "pus", "kur", "kas", "snd", "tib", "nep", "san",
    "mar", "ben", "asm", "guj", "pa", "ori", "mal", "kan", "tam", "tel", "sin", "bur", "khm", "lao", "vie", "ind",
    "tgl", "may", "may", "amh", "tir", "orm", "som", "swa", "kin", "run", "nya", "mlg", "epo",
];
/// Macintosh language codes from 128 on.
const MAC_LANGS_HIGH: [&str; 11] = ["wel", "baq", "cat", "lat", "que", "grn", "aym", "tat", "uig", "dzo", "jav"];

/// Decode an mdhd language field (ISO 639-2/T packed, or a Macintosh language code).
pub fn language_from_code(code: u16) -> String {
    if code == 0x7fff || code == 0x55c4 {
        return "und".into();
    }
    if code < 0x400 {
        let name = match code {
            0..=94 => MAC_LANGS[code as usize],
            128..=138 => MAC_LANGS_HIGH[code as usize - 128],
            _ => "",
        };
        return if name.is_empty() { "und" } else { name }.to_string();
    }
    let c = [((code >> 10) & 0x1f) as u8 + 0x60, ((code >> 5) & 0x1f) as u8 + 0x60, (code & 0x1f) as u8 + 0x60];
    if c.iter().all(|b| b.is_ascii_lowercase()) {
        String::from_utf8_lossy(&c).into_owned()
    } else {
        "und".into()
    }
}

/// The Macintosh language code QuickTime files store for a language name, when it has one.
pub fn language_to_mac_code(lang: &str) -> Option<u16> {
    if lang.is_empty() {
        return None;
    }
    if let Some(i) = MAC_LANGS.iter().position(|l| *l == lang) {
        return Some(i as u16);
    }
    MAC_LANGS_HIGH.iter().position(|l| *l == lang).map(|i| i as u16 + 128)
}

/// Pack a 3 letter language code for mdhd. Unknown / invalid → `und`.
pub fn language_to_code(lang: &str) -> u16 {
    let b = lang.as_bytes();
    let b: &[u8] = if b.len() == 3 && b.iter().all(|c| c.is_ascii_lowercase()) { b } else { b"und" };
    (((b[0] - 0x60) as u16) << 10) | (((b[1] - 0x60) as u16) << 5) | (b[2] - 0x60) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn esds_roundtrip() {
        let e =
            Esds { object_type: 0x40, stream_type: 5, max_bitrate: 128000, avg_bitrate: 96000, dsi: vec![0x12, 0x10] };
        let mut w = W::new();
        write_esds(&mut w, 2, &e, 0);
        let back = parse_esds(&w.0[8..]).unwrap();
        assert_eq!(back, e);
        assert_eq!(codec_from_object_type(0x40), CodecId::Aac);
        assert_eq!(codec_from_object_type(0x6B), CodecId::Mp3);
        // truncated input never panics
        for n in 0..w.0.len() {
            let _ = parse_esds(&w.0[..n]);
        }
    }

    #[test]
    fn asc() {
        let i = parse_asc(&[0x12, 0x10]).unwrap();
        assert_eq!((i.object_type, i.sample_rate, i.channels), (2, 44100, 2));
        // HE-AAC explicit: AOT 5, 22050 core, 2ch, ext 44100
        let i = parse_asc(&[0x2b, 0x92, 0x08, 0x00]).unwrap();
        assert_eq!((i.object_type, i.sample_rate, i.ext_sample_rate, i.channels), (5, 22050, 44100, 2));
    }

    #[test]
    fn opus_roundtrip() {
        let mut head = b"OpusHead".to_vec();
        head.extend_from_slice(&[1, 2, 0x38, 0x01, 0x80, 0xbb, 0, 0, 0, 0, 0]);
        let dops = dops_from_opus_head(&head, 2, 48000, 0);
        assert_eq!(dops, vec![0, 2, 0x01, 0x38, 0, 0, 0xbb, 0x80, 0, 0, 0]);
        assert_eq!(opus_head_from_dops(&dops).unwrap(), head);
        assert_eq!(opus_pre_skip(&head), 312);
    }

    #[test]
    fn languages() {
        assert_eq!(language_from_code(language_to_code("eng")), "eng");
        assert_eq!(language_from_code(language_to_code("tur")), "tur");
        assert_eq!(language_to_code("bogus"), language_to_code("und"));
        assert_eq!(language_from_code(0), "eng");
        assert_eq!(language_from_code(0x7fff), "und");
    }

    #[test]
    fn ac3_header() {
        // 48 kHz, frmsizecod 0x1e (192k... code 15 → 448), bsid 8, acmod 7, lfe
        let frame = [0x0b, 0x77, 0, 0, 0x1e, 0x40, 0xe1 | 0x00, 0xff, 0, 0];
        let i = parse_ac3_frame(&frame).unwrap();
        assert_eq!(i.sample_rate, 48000);
        assert_eq!(i.bsid, 8);
        assert_eq!(i.bit_rate, 448);
        let d = dac3_body(&i);
        let (rate, ch, br) = parse_dac3(&d).unwrap();
        assert_eq!(rate, 48000);
        assert_eq!(br, 448_000);
        assert_eq!(ch, i.channels);
    }

    #[test]
    fn obu_split() {
        // temporal delimiter + a fake 3 byte OBU of type 6 (frame)
        let d = [0x12, 0x00, 0x32, 0x03, 1, 2, 3];
        let o = av1_obus(&d);
        assert_eq!(o.len(), 2);
        assert_eq!(o[0].ty, 2);
        assert_eq!(o[1].ty, 6);
        assert_eq!(av1_strip_temporal_delimiters(&d).unwrap(), vec![0x32, 0x03, 1, 2, 3]);
        assert!(av1_strip_temporal_delimiters(&d[2..]).is_none());
        // garbage does not panic
        let _ = av1_obus(&[0x7a, 0xff, 0xff, 0xff]);
    }
}
