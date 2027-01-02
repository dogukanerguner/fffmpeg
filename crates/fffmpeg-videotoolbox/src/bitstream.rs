//! Platform independent bitstream helpers: H.264 / HEVC parameter set parsing, `hvcC`
//! records, AV1 / VP9 / ProRes header sniffing and the MPEG-4 `esds` descriptor used as
//! AudioToolbox "magic cookie". Written from the respective specifications.
use fffmpeg_core::bits::BitReader;
use fffmpeg_core::h26x::{annexb_nals, is_annexb, length_prefixed_nals, unescape_rbsp, AvcConfig};
use fffmpeg_core::{Error, Result};

/// The two NAL based codecs handled here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Nal {
    H264,
    Hevc,
}

impl Nal {
    /// NAL unit type of a NAL (header included).
    #[inline]
    pub fn unit_type(self, nal: &[u8]) -> u8 {
        match self {
            Nal::H264 => nal.first().map_or(0, |b| b & 0x1f),
            Nal::Hevc => nal.first().map_or(63, |b| (b >> 1) & 0x3f),
        }
    }
    /// Coded slice data (what the hardware decoder wants in a sample).
    #[inline]
    pub fn is_vcl(self, t: u8) -> bool {
        match self {
            Nal::H264 => (1..=5).contains(&t),
            Nal::Hevc => t <= 31,
        }
    }
    /// Random access point slice (IDR for H.264; IRAP for HEVC).
    #[inline]
    pub fn is_keyframe_type(self, t: u8) -> bool {
        match self {
            Nal::H264 => t == 5,
            Nal::Hevc => (16..=23).contains(&t),
        }
    }
    /// Where the SEI messages begin in a unit of type `t`, if it has such.
    #[inline]
    pub fn messages(self, t: u8) -> Option<usize> {
        match self {
            Nal::H264 => (t == 6).then_some(1),
            Nal::Hevc => (t == 39).then_some(2),
        }
    }
    /// Is this a parameter set (SPS/PPS, VPS/SPS/PPS)?
    #[inline]
    pub fn is_parameter_set(self, t: u8) -> bool {
        match self {
            Nal::H264 => t == 7 || t == 8,
            Nal::Hevc => (32..=34).contains(&t),
        }
    }
}

/// The ordered parameter sets of a stream (H.264: SPS.., PPS..; HEVC: VPS.., SPS.., PPS..).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ParamSets {
    pub sets: Vec<Vec<u8>>,
}

impl ParamSets {
    pub fn is_complete(&self, codec: Nal) -> bool {
        let has = |t: u8| self.sets.iter().any(|s| codec.unit_type(s) == t);
        match codec {
            Nal::H264 => has(7) && has(8),
            Nal::Hevc => has(32) && has(33) && has(34),
        }
    }
    /// Identity of a parameter set: (type, id) so that a re-sent set replaces the old one.
    fn key(codec: Nal, nal: &[u8]) -> (u8, u32) {
        let t = codec.unit_type(nal);
        let id = match codec {
            Nal::H264 => {
                let rbsp = unescape_rbsp(nal.get(1..nal.len().min(40)).unwrap_or(&[]));
                let mut r = BitReader::new(&rbsp);
                if t == 7 {
                    r.skip(24);
                }
                r.read_ue().unwrap_or(0)
            }
            Nal::Hevc => {
                let rbsp = unescape_rbsp(nal.get(2..nal.len().min(40)).unwrap_or(&[]));
                let mut r = BitReader::new(&rbsp);
                match t {
                    32 => r.read(4).unwrap_or(0),
                    33 => {
                        // The SPS id sits behind the profile_tier_level; streams with several
                        // SPS are rare enough that keying on the VPS id is sufficient.
                        r.read(4).unwrap_or(0)
                    }
                    _ => r.read_ue().unwrap_or(0),
                }
            }
        };
        (t, id)
    }
    /// Insert or replace one parameter set. Returns true when something changed.
    pub fn insert(&mut self, codec: Nal, nal: &[u8]) -> bool {
        if nal.len() < 2 {
            return false;
        }
        let key = Self::key(codec, nal);
        if let Some(existing) = self.sets.iter_mut().find(|s| Self::key(codec, s) == key) {
            if existing.as_slice() == nal {
                return false;
            }
            *existing = nal.to_vec();
            return true;
        }
        self.sets.push(nal.to_vec());
        // Type numbers ascend in the canonical order (SPS, PPS / VPS, SPS, PPS).
        self.sets.sort_by_key(|s| codec.unit_type(s));
        true
    }
    /// Parse codec extradata: avcC / hvcC or Annex B parameter sets. Returns the sets and
    /// the NAL length size of the packets (`None` = Annex B packets).
    pub fn from_extradata(codec: Nal, extradata: &[u8]) -> Result<(ParamSets, Option<usize>)> {
        let mut ps = ParamSets::default();
        if extradata.is_empty() {
            return Ok((ps, None));
        }
        if is_annexb(extradata) {
            for nal in annexb_nals(extradata) {
                if codec.is_parameter_set(codec.unit_type(nal)) {
                    ps.insert(codec, nal);
                }
            }
            return Ok((ps, None));
        }
        if extradata[0] != 1 {
            // Unknown layout: treat the packets as Annex B and wait for in-band sets.
            return Ok((ps, None));
        }
        match codec {
            Nal::H264 => {
                let c = AvcConfig::parse(extradata)?;
                for s in c.sps.iter().chain(c.pps.iter()) {
                    ps.insert(codec, s);
                }
                Ok((ps, Some(c.nal_length_size)))
            }
            Nal::Hevc => {
                let (sets, ls) = parse_hvcc(extradata)?;
                for s in &sets {
                    if codec.is_parameter_set(codec.unit_type(s)) {
                        ps.insert(codec, s);
                    }
                }
                Ok((ps, Some(ls)))
            }
        }
    }
    /// Annex B serialisation (4-byte start codes).
    pub fn to_annexb(&self) -> Vec<u8> {
        let mut o = Vec::with_capacity(self.sets.iter().map(|s| s.len() + 4).sum());
        for s in &self.sets {
            o.extend_from_slice(&[0, 0, 0, 1]);
            o.extend_from_slice(s);
        }
        o
    }
    /// 4-byte length prefixed serialisation.
    pub fn to_length_prefixed(&self) -> Vec<u8> {
        let mut o = Vec::with_capacity(self.sets.iter().map(|s| s.len() + 4).sum());
        for s in &self.sets {
            o.extend_from_slice(&(s.len() as u32).to_be_bytes());
            o.extend_from_slice(s);
        }
        o
    }
    /// avcC (H.264) or hvcC (HEVC) record with 4-byte NAL lengths.
    pub fn to_config_record(&self, codec: Nal) -> Result<Vec<u8>> {
        match codec {
            Nal::H264 => {
                let mut c = AvcConfig { nal_length_size: 4, ..Default::default() };
                for s in &self.sets {
                    match codec.unit_type(s) {
                        7 => c.sps.push(s.clone()),
                        8 => c.pps.push(s.clone()),
                        _ => {}
                    }
                }
                let sps = c.sps.first().ok_or_else(|| Error::invalid("no SPS"))?;
                if sps.len() < 4 || c.pps.is_empty() {
                    return Err(Error::invalid("incomplete H.264 parameter sets"));
                }
                c.profile = sps[1];
                c.compat = sps[2];
                c.level = sps[3];
                let mut out = c.to_avcc();
                // High profiles carry the chroma format / bit depth trailer.
                if matches!(c.profile, 100 | 110 | 122 | 144 | 244) {
                    if let Ok(info) = parse_h264_sps(sps) {
                        out.push(0xfc | (info.chroma_format_idc as u8 & 3));
                        out.push(0xf8 | ((info.bit_depth.saturating_sub(8)) as u8 & 7));
                        out.push(0xf8 | ((info.bit_depth.saturating_sub(8)) as u8 & 7));
                        out.push(0);
                    }
                }
                Ok(out)
            }
            Nal::Hevc => build_hvcc(&self.sets),
        }
    }
}

/// Split one packet into NAL units, in either packet form.
pub fn packet_nals(data: &[u8], nal_length_size: Option<usize>) -> Result<Vec<&[u8]>> {
    match nal_length_size {
        Some(ls) => {
            // Some muxers leave Annex B data in "MP4 form" streams; tolerate it when the
            // length-prefixed interpretation is impossible.
            match length_prefixed_nals(data, ls) {
                Ok(n) => Ok(n),
                Err(e) => {
                    if is_annexb(data) {
                        Ok(annexb_nals(data))
                    } else {
                        Err(e)
                    }
                }
            }
        }
        None => Ok(annexb_nals(data)),
    }
}

// ------------------------------------------------------------------------- H.264

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct H264Sps {
    pub profile: u8,
    pub constraint_flags: u8,
    pub level: u8,
    pub chroma_format_idc: u32,
    pub bit_depth: u32,
    pub width: usize,
    pub height: usize,
    pub frame_mbs_only: bool,
    pub max_num_ref_frames: u32,
    pub full_range: Option<bool>,
    /// `max_num_reorder_frames` from the VUI bitstream restriction, when present.
    pub max_num_reorder_frames: Option<u32>,
    pub max_dec_frame_buffering: Option<u32>,
}

impl H264Sps {
    /// Number of frames that may have to be held back to output in presentation order.
    pub fn reorder_depth(&self) -> usize {
        if let Some(n) = self.max_num_reorder_frames {
            return (n as usize).min(16);
        }
        // Constrained baseline / baseline streams have no B-frames; picture order equals
        // decode order in practice.
        if self.profile == 66 {
            return 0;
        }
        // No bitstream restriction: assume the worst the level allows (MaxDpbFrames).
        let max_dpb_mbs: usize = match self.level {
            0..=10 => 396,
            11 => 900,
            12 | 13 | 20 => 2376,
            21 => 4752,
            22 | 30 => 8100,
            31 => 18000,
            32 => 20480,
            40 | 41 => 32768,
            42 => 34816,
            50 => 110400,
            51 | 52 => 184320,
            _ => 696320,
        };
        let mbs = (self.width.div_ceil(16) * self.height.div_ceil(16)).max(1);
        (max_dpb_mbs / mbs).clamp(1, 16)
    }
}

fn skip_h264_hrd(r: &mut BitReader) -> Result<()> {
    let cpb_cnt = r.read_ue()? + 1;
    if cpb_cnt > 32 {
        return Err(Error::invalid("bad cpb_cnt"));
    }
    r.skip(8);
    for _ in 0..cpb_cnt {
        r.read_ue()?;
        r.read_ue()?;
        r.skip(1);
    }
    r.skip(20);
    Ok(())
}

/// Parse an H.264 SPS NAL (header byte included).
pub fn parse_h264_sps(nal: &[u8]) -> Result<H264Sps> {
    if nal.len() < 4 {
        return Err(Error::invalid("SPS too short"));
    }
    let rbsp = unescape_rbsp(&nal[1..]);
    let mut r = BitReader::new(&rbsp);
    let mut s = H264Sps { chroma_format_idc: 1, bit_depth: 8, ..Default::default() };
    s.profile = r.read(8)? as u8;
    s.constraint_flags = r.read(8)? as u8;
    s.level = r.read(8)? as u8;
    r.read_ue()?;
    let mut separate_colour_plane = false;
    if matches!(s.profile, 100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135) {
        s.chroma_format_idc = r.read_ue()?;
        if s.chroma_format_idc > 3 {
            return Err(Error::invalid("bad chroma_format_idc"));
        }
        if s.chroma_format_idc == 3 {
            separate_colour_plane = r.read_bit()?;
        }
        s.bit_depth = r.read_ue()? + 8;
        r.read_ue()?;
        r.skip(1);
        if r.read_bit()? {
            let count = if s.chroma_format_idc != 3 { 8 } else { 12 };
            for i in 0..count {
                if r.read_bit()? {
                    let size = if i < 6 { 16 } else { 64 };
                    let (mut last, mut next) = (8i32, 8i32);
                    for _ in 0..size {
                        if next != 0 {
                            let delta = r.read_se()?;
                            next = (last + delta + 256) % 256;
                        }
                        if next != 0 {
                            last = next;
                        }
                    }
                }
            }
        }
    }
    r.read_ue()?;
    let poc_type = r.read_ue()?;
    if poc_type == 0 {
        r.read_ue()?;
    } else if poc_type == 1 {
        r.skip(1);
        r.read_se()?;
        r.read_se()?;
        let n = r.read_ue()?;
        if n > 255 {
            return Err(Error::invalid("bad num_ref_frames_in_pic_order_cnt_cycle"));
        }
        for _ in 0..n {
            r.read_se()?;
        }
    }
    s.max_num_ref_frames = r.read_ue()?;
    r.skip(1);
    let mbs_w = r.read_ue()? as usize + 1;
    let map_h = r.read_ue()? as usize + 1;
    if mbs_w > 4096 || map_h > 4096 {
        return Err(Error::invalid("bad H.264 picture size"));
    }
    s.frame_mbs_only = r.read_bit()?;
    if !s.frame_mbs_only {
        r.skip(1);
    }
    r.skip(1);
    s.width = mbs_w * 16;
    s.height = map_h * 16 * if s.frame_mbs_only { 1 } else { 2 };
    if r.read_bit()? {
        let (l, rr, t, b) =
            (r.read_ue()? as usize, r.read_ue()? as usize, r.read_ue()? as usize, r.read_ue()? as usize);
        let fm = if s.frame_mbs_only { 1 } else { 2 };
        let (cx, cy) = if separate_colour_plane || s.chroma_format_idc == 0 {
            (1, fm)
        } else {
            (if s.chroma_format_idc == 3 { 1 } else { 2 }, if s.chroma_format_idc == 1 { 2 * fm } else { fm })
        };
        s.width = s.width.saturating_sub(l.saturating_add(rr).saturating_mul(cx));
        s.height = s.height.saturating_sub(t.saturating_add(b).saturating_mul(cy));
    }
    // VUI: everything after this point is optional information; stop quietly on damage.
    let _ = (|| -> Result<()> {
        if !r.read_bit()? {
            return Ok(());
        }
        if r.read_bit()? && r.read(8)? == 255 {
            r.read(32)?;
        }
        if r.read_bit()? {
            r.read(1)?;
        }
        if r.read_bit()? {
            r.read(3)?;
            s.full_range = Some(r.read_bit()?);
            if r.read_bit()? {
                r.read(24)?;
            }
        }
        if r.read_bit()? {
            r.read_ue()?;
            r.read_ue()?;
        }
        if r.read_bit()? {
            r.read(32)?;
            r.read(32)?;
            r.read(1)?;
        }
        let nal_hrd = r.read_bit()?;
        if nal_hrd {
            skip_h264_hrd(&mut r)?;
        }
        let vcl_hrd = r.read_bit()?;
        if vcl_hrd {
            skip_h264_hrd(&mut r)?;
        }
        if nal_hrd || vcl_hrd {
            r.read(1)?;
        }
        r.read(1)?;
        if r.read_bit()? {
            r.read(1)?;
            r.read_ue()?;
            r.read_ue()?;
            r.read_ue()?;
            r.read_ue()?;
            let reorder = r.read_ue()?;
            let dpb = r.read_ue()?;
            if reorder <= 16 && dpb <= 16 {
                s.max_num_reorder_frames = Some(reorder);
                s.max_dec_frame_buffering = Some(dpb);
            }
        }
        Ok(())
    })();
    Ok(s)
}

// -------------------------------------------------------------------------- HEVC

#[derive(Clone, Debug, Default, PartialEq)]
pub struct HevcSps {
    /// The 12 bytes of `general_profile_space .. general_level_idc`.
    pub general_ptl: [u8; 12],
    pub max_sub_layers: u8,
    pub temporal_id_nesting: bool,
    pub chroma_format_idc: u32,
    pub width: usize,
    pub height: usize,
    pub bit_depth_luma: u32,
    pub bit_depth_chroma: u32,
    pub max_num_reorder: u32,
    pub max_dec_pic_buffering: u32,
}

impl HevcSps {
    pub fn profile_idc(&self) -> u8 {
        self.general_ptl[0] & 0x1f
    }
    pub fn level_idc(&self) -> u8 {
        self.general_ptl[11]
    }
}

/// Parse the leading part of an HEVC SPS NAL (2-byte header included).
pub fn parse_hevc_sps(nal: &[u8]) -> Result<HevcSps> {
    if nal.len() < 16 {
        return Err(Error::invalid("HEVC SPS too short"));
    }
    let rbsp = unescape_rbsp(&nal[2..]);
    if rbsp.len() < 14 {
        return Err(Error::invalid("HEVC SPS too short"));
    }
    let mut r = BitReader::new(&rbsp);
    let mut s = HevcSps::default();
    r.skip(4);
    let max_sub_layers_minus1 = r.read(3)? as usize;
    s.max_sub_layers = max_sub_layers_minus1 as u8 + 1;
    s.temporal_id_nesting = r.read_bit()?;
    s.general_ptl.copy_from_slice(&rbsp[1..13]);
    r.skip(96);
    let mut present = [(false, false); 8];
    for p in present.iter_mut().take(max_sub_layers_minus1) {
        *p = (r.read_bit()?, r.read_bit()?);
    }
    if max_sub_layers_minus1 > 0 {
        for _ in max_sub_layers_minus1..8 {
            r.read(2)?;
        }
    }
    for p in present.iter().take(max_sub_layers_minus1) {
        if p.0 {
            r.read_u64(44)?;
            r.read_u64(44)?;
        }
        if p.1 {
            r.read(8)?;
        }
    }
    r.read_ue()?;
    s.chroma_format_idc = r.read_ue()?;
    if s.chroma_format_idc > 3 {
        return Err(Error::invalid("bad HEVC chroma_format_idc"));
    }
    let mut separate = false;
    if s.chroma_format_idc == 3 {
        separate = r.read_bit()?;
    }
    s.width = r.read_ue()? as usize;
    s.height = r.read_ue()? as usize;
    if s.width == 0 || s.height == 0 || s.width > 65536 || s.height > 65536 {
        return Err(Error::invalid("bad HEVC picture size"));
    }
    if r.read_bit()? {
        let (l, rr, t, b) =
            (r.read_ue()? as usize, r.read_ue()? as usize, r.read_ue()? as usize, r.read_ue()? as usize);
        let (cx, cy) = match (s.chroma_format_idc, separate) {
            (1, false) => (2, 2),
            (2, false) => (2, 1),
            _ => (1, 1),
        };
        s.width = s.width.saturating_sub(l.saturating_add(rr).saturating_mul(cx));
        s.height = s.height.saturating_sub(t.saturating_add(b).saturating_mul(cy));
    }
    s.bit_depth_luma = r.read_ue()? + 8;
    s.bit_depth_chroma = r.read_ue()? + 8;
    if s.bit_depth_luma > 16 || s.bit_depth_chroma > 16 {
        return Err(Error::invalid("bad HEVC bit depth"));
    }
    r.read_ue()?;
    let ordering_present = r.read_bit()?;
    let first = if ordering_present { 0 } else { max_sub_layers_minus1 };
    for _ in first..=max_sub_layers_minus1 {
        let dpb = r.read_ue()? + 1;
        let reorder = r.read_ue()?;
        r.read_ue()?;
        s.max_dec_pic_buffering = s.max_dec_pic_buffering.max(dpb);
        s.max_num_reorder = s.max_num_reorder.max(reorder);
    }
    Ok(s)
}

/// Parse an `HEVCDecoderConfigurationRecord`: all NAL units and the NAL length size.
pub fn parse_hvcc(d: &[u8]) -> Result<(Vec<Vec<u8>>, usize)> {
    if d.len() < 23 || d[0] != 1 {
        return Err(Error::invalid("not an hvcC record"));
    }
    let ls = (d[21] & 3) as usize + 1;
    let arrays = d[22] as usize;
    let mut i = 23;
    let mut out = Vec::new();
    for _ in 0..arrays {
        if i + 3 > d.len() {
            return Err(Error::invalid("truncated hvcC"));
        }
        let n = u16::from_be_bytes([d[i + 1], d[i + 2]]) as usize;
        i += 3;
        for _ in 0..n {
            if i + 2 > d.len() {
                return Err(Error::invalid("truncated hvcC"));
            }
            let len = u16::from_be_bytes([d[i], d[i + 1]]) as usize;
            i += 2;
            if i + len > d.len() {
                return Err(Error::invalid("truncated hvcC"));
            }
            out.push(d[i..i + len].to_vec());
            i += len;
        }
    }
    Ok((out, ls))
}

/// Build an `HEVCDecoderConfigurationRecord` (4-byte NAL lengths) from VPS/SPS/PPS NALs.
pub fn build_hvcc(sets: &[Vec<u8>]) -> Result<Vec<u8>> {
    let sps_nal = sets.iter().find(|s| Nal::Hevc.unit_type(s) == 33).ok_or_else(|| Error::invalid("no HEVC SPS"))?;
    let sps = parse_hevc_sps(sps_nal)?;
    let mut o = vec![1u8];
    o.extend_from_slice(&sps.general_ptl);
    o.extend_from_slice(&[0xf0, 0x00]); // min_spatial_segmentation_idc = 0
    o.push(0xfc); // parallelismType = 0 (unknown)
    o.push(0xfc | (sps.chroma_format_idc as u8 & 3));
    o.push(0xf8 | ((sps.bit_depth_luma - 8) as u8 & 7));
    o.push(0xf8 | ((sps.bit_depth_chroma - 8) as u8 & 7));
    o.extend_from_slice(&[0, 0]); // avgFrameRate unknown
    o.push(((sps.max_sub_layers & 7) << 3) | ((sps.temporal_id_nesting as u8) << 2) | 3);
    let types = [32u8, 33, 34];
    let present: Vec<u8> =
        types.iter().copied().filter(|t| sets.iter().any(|s| Nal::Hevc.unit_type(s) == *t)).collect();
    o.push(present.len() as u8);
    for t in present {
        o.push(0x80 | t);
        let nals: Vec<&Vec<u8>> = sets.iter().filter(|s| Nal::Hevc.unit_type(s) == t).collect();
        o.extend_from_slice(&(nals.len() as u16).to_be_bytes());
        for n in nals {
            if n.len() > u16::MAX as usize {
                return Err(Error::invalid("parameter set too large"));
            }
            o.extend_from_slice(&(n.len() as u16).to_be_bytes());
            o.extend_from_slice(n);
        }
    }
    Ok(o)
}

// --------------------------------------------------------------------------- AV1

/// What we need to know from an AV1 sequence header.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Av1Seq {
    pub profile: u8,
    pub level: u8,
    pub tier: u8,
    pub bit_depth: u8,
    pub monochrome: bool,
    pub subsampling_x: bool,
    pub subsampling_y: bool,
    pub chroma_sample_position: u8,
    pub full_range: bool,
    pub width: usize,
    pub height: usize,
}

fn leb128(d: &[u8]) -> Option<(usize, usize)> {
    let mut v: u64 = 0;
    for (i, &b) in d.iter().take(8).enumerate() {
        v |= ((b & 0x7f) as u64) << (7 * i);
        if b & 0x80 == 0 {
            return Some((v as usize, i + 1));
        }
    }
    None
}

/// Iterate over the OBUs of a temporal unit: `(obu_type, whole_obu, payload)`.
pub fn av1_obus(data: &[u8]) -> Vec<(u8, &[u8], &[u8])> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < data.len() {
        let h = data[i];
        let obu_type = (h >> 3) & 0xf;
        let ext = h & 4 != 0;
        let has_size = h & 2 != 0;
        let hdr = 1 + ext as usize;
        if i + hdr > data.len() {
            break;
        }
        let (size, n) = if has_size {
            match leb128(&data[i + hdr..]) {
                Some(v) => v,
                None => break,
            }
        } else {
            (data.len() - i - hdr, 0)
        };
        let start = i + hdr + n;
        let Some(end) = start.checked_add(size).filter(|&e| e <= data.len()) else { break };
        out.push((obu_type, &data[i..end], &data[start..end]));
        i = end;
    }
    out
}

/// Parse a sequence header OBU payload.
pub fn parse_av1_sequence_header(p: &[u8]) -> Result<Av1Seq> {
    let mut r = BitReader::new(p);
    let mut s = Av1Seq { profile: r.read(3)? as u8, ..Default::default() };
    r.read(1)?; // still_picture
    let reduced = r.read_bit()?;
    if reduced {
        s.level = r.read(5)? as u8;
    } else {
        let mut decoder_model = false;
        let mut delay_len = 0;
        if r.read_bit()? {
            // timing_info
            r.read(32)?;
            r.read(32)?;
            if r.read_bit()? {
                // uvlc num_ticks_per_picture_minus_1
                let mut zeros = 0;
                while !r.read_bit()? {
                    zeros += 1;
                    if zeros > 32 {
                        return Err(Error::invalid("bad AV1 uvlc"));
                    }
                }
                if zeros > 0 {
                    r.read(zeros.min(32))?;
                }
            }
            decoder_model = r.read_bit()?;
            if decoder_model {
                delay_len = r.read(5)? + 1;
                r.read(32)?;
                r.read(10)?;
            }
        }
        let display_model = r.read_bit()?;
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
                r.read(delay_len)?;
                r.read(delay_len)?;
                r.read(1)?;
            }
            if display_model && r.read_bit()? {
                r.read(4)?;
            }
        }
    }
    let wbits = r.read(4)? + 1;
    let hbits = r.read(4)? + 1;
    s.width = r.read(wbits)? as usize + 1;
    s.height = r.read(hbits)? as usize + 1;
    if !reduced && r.read_bit()? {
        r.read(7)?; // delta_frame_id_length_minus_2, additional_frame_id_length_minus_1
    }
    r.read(3)?; // use_128x128_superblock, enable_filter_intra, enable_intra_edge_filter
    if !reduced {
        r.read(4)?; // interintra, masked, warped, dual_filter
        let order_hint = r.read_bit()?;
        if order_hint {
            r.read(2)?;
        }
        let force_screen = if r.read_bit()? { 2 } else { r.read(1)? };
        if force_screen > 0 {
            if !r.read_bit()? {
                r.read(1)?;
            }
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
    let (mut cp, mut tc, mut mc) = (2, 2, 2);
    if r.read_bit()? {
        cp = r.read(8)?;
        tc = r.read(8)?;
        mc = r.read(8)?;
    }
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
                    if s.subsampling_x {
                        s.subsampling_y = r.read_bit()?;
                    }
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

/// Build an `av1C` record from the sequence header OBU found in a temporal unit.
pub fn av1c_from_packet(data: &[u8]) -> Option<(Vec<u8>, Av1Seq)> {
    for (t, obu, payload) in av1_obus(data) {
        if t != 1 {
            continue;
        }
        let s = parse_av1_sequence_header(payload).ok()?;
        let mut o = vec![
            0x81,
            (s.profile << 5) | (s.level & 0x1f),
            (s.tier << 7)
                | (((s.bit_depth > 8) as u8) << 6)
                | (((s.bit_depth == 12) as u8) << 5)
                | ((s.monochrome as u8) << 4)
                | ((s.subsampling_x as u8) << 3)
                | ((s.subsampling_y as u8) << 2)
                | (s.chroma_sample_position & 3),
            0,
        ];
        // configOBUs must carry a size field.
        if obu[0] & 2 != 0 {
            o.extend_from_slice(obu);
        } else {
            o.push(obu[0] | 2);
            let mut n = payload.len();
            loop {
                let b = (n & 0x7f) as u8;
                n >>= 7;
                o.push(if n > 0 { b | 0x80 } else { b });
                if n == 0 {
                    break;
                }
            }
            o.extend_from_slice(payload);
        }
        return Some((o, s));
    }
    None
}

/// Sequence header stored in an `av1C` record, when it has one.
pub fn av1_seq_from_av1c(av1c: &[u8]) -> Option<Av1Seq> {
    if av1c.len() < 4 {
        return None;
    }
    av1_obus(&av1c[4..]).into_iter().find(|o| o.0 == 1).and_then(|o| parse_av1_sequence_header(o.2).ok())
}

// --------------------------------------------------------------------------- VP9

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Vp9Header {
    pub profile: u8,
    pub show_existing_frame: bool,
    pub keyframe: bool,
    pub bit_depth: u8,
    pub color_space: u8,
    pub full_range: bool,
    pub subsampling_x: bool,
    pub subsampling_y: bool,
    pub width: usize,
    pub height: usize,
}

/// Parse the start of a VP9 uncompressed header (enough for key frames).
pub fn parse_vp9_header(d: &[u8]) -> Result<Vp9Header> {
    let mut r = BitReader::new(d);
    if r.read(2)? != 2 {
        return Err(Error::invalid("bad VP9 frame marker"));
    }
    let low = r.read(1)? as u8;
    let high = r.read(1)? as u8;
    let mut h = Vp9Header { profile: (high << 1) | low, bit_depth: 8, ..Default::default() };
    if h.profile == 3 {
        r.read(1)?;
    }
    h.show_existing_frame = r.read_bit()?;
    if h.show_existing_frame {
        return Ok(h);
    }
    h.keyframe = !r.read_bit()?;
    r.read(2)?; // show_frame, error_resilient_mode
    if !h.keyframe {
        return Ok(h);
    }
    if r.read(24)? != 0x49_83_42 {
        return Err(Error::invalid("bad VP9 sync code"));
    }
    if h.profile >= 2 {
        h.bit_depth = if r.read_bit()? { 12 } else { 10 };
    }
    h.color_space = r.read(3)? as u8;
    if h.color_space != 7 {
        h.full_range = r.read_bit()?;
        if h.profile == 1 || h.profile == 3 {
            h.subsampling_x = r.read_bit()?;
            h.subsampling_y = r.read_bit()?;
            r.read(1)?;
        } else {
            h.subsampling_x = true;
            h.subsampling_y = true;
        }
    } else {
        h.full_range = true;
        if h.profile == 1 || h.profile == 3 {
            r.read(1)?;
        }
    }
    h.width = r.read(16)? as usize + 1;
    h.height = r.read(16)? as usize + 1;
    Ok(h)
}

/// Build the body of a `vpcC` box (version 1, including the FullBox header).
pub fn build_vpcc(h: &Vp9Header, level: u8) -> Vec<u8> {
    let chroma: u8 = match (h.subsampling_x, h.subsampling_y) {
        (true, true) => 1,
        (true, false) => 2,
        _ => 3,
    };
    let matrix = match h.color_space {
        1 => 6,
        2 => 1,
        3 => 6,
        4 => 7,
        5 => 9,
        7 => 0,
        _ => 2,
    };
    vec![1, 0, 0, 0, h.profile, level, (h.bit_depth << 4) | (chroma << 1) | h.full_range as u8, 2, 2, matrix, 0, 0]
}

// ------------------------------------------------------------------------ ProRes

/// (chroma_format, width, height, has_alpha) from a ProRes frame (`icpf`).
pub fn parse_prores_frame(d: &[u8]) -> Result<(u8, usize, usize, bool)> {
    if d.len() < 28 || &d[4..8] != b"icpf" {
        return Err(Error::invalid("not a ProRes frame"));
    }
    let width = u16::from_be_bytes([d[16], d[17]]) as usize;
    let height = u16::from_be_bytes([d[18], d[19]]) as usize;
    let chroma = d[20] >> 6;
    let alpha = d[25] & 0x0f != 0;
    if width == 0 || height == 0 {
        return Err(Error::invalid("bad ProRes frame size"));
    }
    Ok((chroma, width, height, alpha))
}

// ---------------------------------------------------------------- MPEG-4 esds

fn put_descr(out: &mut Vec<u8>, tag: u8, len: usize) {
    out.push(tag);
    for shift in [21, 14, 7] {
        out.push(((len >> shift) & 0x7f) as u8 | 0x80);
    }
    out.push((len & 0x7f) as u8);
}

/// Wrap an AudioSpecificConfig in the ES_Descriptor AudioToolbox expects as magic cookie.
pub fn esds_cookie(asc: &[u8]) -> Vec<u8> {
    let mut o = Vec::with_capacity(asc.len() + 40);
    put_descr(&mut o, 0x03, 3 + 5 + 13 + 5 + asc.len());
    o.extend_from_slice(&[0, 0, 0]); // ES_ID, flags
    put_descr(&mut o, 0x04, 13 + 5 + asc.len());
    o.push(0x40); // objectTypeIndication: MPEG-4 audio
    o.push(0x15); // streamType audio
    o.extend_from_slice(&[0, 0, 0]); // bufferSizeDB
    o.extend_from_slice(&[0; 4]); // maxBitrate
    o.extend_from_slice(&[0; 4]); // avgBitrate
    put_descr(&mut o, 0x05, asc.len());
    o.extend_from_slice(asc);
    o
}

fn read_descr(d: &[u8], i: &mut usize) -> Option<(u8, usize)> {
    let tag = *d.get(*i)?;
    *i += 1;
    let mut len = 0usize;
    for _ in 0..4 {
        let b = *d.get(*i)?;
        *i += 1;
        len = (len << 7) | (b & 0x7f) as usize;
        if b & 0x80 == 0 {
            break;
        }
    }
    Some((tag, len))
}

/// Extract the AudioSpecificConfig from an esds-style magic cookie. A cookie that is
/// not a descriptor is assumed to already be an AudioSpecificConfig.
pub fn asc_from_cookie(cookie: &[u8]) -> Vec<u8> {
    let mut i = 0;
    while i < cookie.len() {
        let Some((tag, len)) = read_descr(cookie, &mut i) else { break };
        match tag {
            0x03 => {
                // ES_ID(2) + flags(1) (+ optional fields selected by the flags)
                let Some(&flags) = cookie.get(i + 2) else { break };
                i += 3;
                if flags & 0x80 != 0 {
                    i += 2;
                }
                if flags & 0x40 != 0 {
                    let Some(&l) = cookie.get(i) else { break };
                    i += 1 + l as usize;
                }
                if flags & 0x20 != 0 {
                    i += 2;
                }
            }
            0x04 => i += 13,
            0x05 => {
                if let Some(asc) = cookie.get(i..i + len) {
                    return asc.to_vec();
                }
                break;
            }
            _ => i += len,
        }
    }
    cookie.to_vec()
}

/// Details of an AudioSpecificConfig relevant to picking an AudioToolbox format.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AscInfo {
    /// Audio object type of the core coder (2 = LC, ...).
    pub object_type: u8,
    /// 0 = plain, 1 = explicit SBR (HE-AAC), 2 = explicit SBR + PS (HE-AAC v2).
    pub sbr: u8,
    pub sample_rate: u32,
    /// Output rate when SBR is signalled explicitly.
    pub ext_sample_rate: u32,
    pub channel_config: u8,
    pub frame_length_960: bool,
}

pub fn parse_asc(asc: &[u8]) -> Result<AscInfo> {
    const RATES: [u32; 13] = fffmpeg_core::h26x::AAC_SAMPLE_RATES;
    let mut r = BitReader::new(asc);
    let read_aot = |r: &mut BitReader| -> Result<u8> {
        let ot = r.read(5)? as u8;
        Ok(if ot == 31 { 32 + r.read(6)? as u8 } else { ot })
    };
    let read_rate = |r: &mut BitReader| -> Result<u32> {
        let idx = r.read(4)? as usize;
        if idx == 15 {
            r.read(24)
        } else {
            RATES.get(idx).copied().ok_or_else(|| Error::invalid("bad AAC sample rate index"))
        }
    };
    let mut ot = read_aot(&mut r)?;
    let sample_rate = read_rate(&mut r)?;
    let channel_config = r.read(4)? as u8;
    let mut info = AscInfo {
        object_type: ot,
        sbr: 0,
        sample_rate,
        ext_sample_rate: sample_rate,
        channel_config,
        frame_length_960: false,
    };
    if ot == 5 || ot == 29 {
        info.sbr = if ot == 29 { 2 } else { 1 };
        info.ext_sample_rate = read_rate(&mut r)?;
        ot = read_aot(&mut r)?;
        info.object_type = ot;
    }
    if matches!(ot, 1 | 2 | 3 | 4 | 6 | 7) && channel_config != 0 {
        // GASpecificConfig, then the optional backward compatible SBR / PS signalling.
        let _ = (|| -> Result<()> {
            info.frame_length_960 = r.read_bit()?;
            if r.read_bit()? {
                r.read(14)?;
            }
            let extension = r.read_bit()?;
            if extension && matches!(ot, 6 | 20) {
                r.read(3)?;
            }
            if info.sbr == 0 && r.bits_left() >= 16 && r.read(11)? == 0x2b7 && read_aot(&mut r)? == 5 && r.read_bit()? {
                info.sbr = 1;
                info.ext_sample_rate = read_rate(&mut r)?;
                if r.bits_left() >= 12 && r.read(11)? == 0x548 && r.read_bit()? {
                    info.sbr = 2;
                }
            }
            Ok(())
        })();
    }
    Ok(info)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn esds_round_trip() {
        let asc = vec![0x12, 0x10];
        let cookie = esds_cookie(&asc);
        assert_eq!(asc_from_cookie(&cookie), asc);
        // A bare ASC is returned unchanged.
        assert_eq!(asc_from_cookie(&asc), asc);
        let i = parse_asc(&asc).unwrap();
        assert_eq!((i.object_type, i.sample_rate, i.channel_config, i.sbr), (2, 44100, 2, 0));
    }

    #[test]
    fn asc_explicit_sbr() {
        // AOT 5 (SBR), 24 kHz core (idx 6), stereo, ext rate 48 kHz (idx 3), AOT 2.
        let mut w = fffmpeg_core::bits::BitWriter::new();
        w.put(5, 5);
        w.put(4, 6);
        w.put(4, 2);
        w.put(4, 3);
        w.put(5, 2);
        w.put(3, 0);
        w.align();
        let i = parse_asc(w.bytes()).unwrap();
        assert_eq!((i.object_type, i.sbr, i.sample_rate, i.ext_sample_rate), (2, 1, 24000, 48000));
    }

    #[test]
    fn param_set_bookkeeping() {
        let sps = vec![0x67, 0x42, 0xc0, 0x1e, 0x8c, 0x8d, 0x40];
        let pps = vec![0x68, 0xce, 0x3c, 0x80];
        let mut ps = ParamSets::default();
        assert!(ps.insert(Nal::H264, &pps));
        assert!(ps.insert(Nal::H264, &sps));
        assert!(!ps.insert(Nal::H264, &sps));
        assert!(ps.is_complete(Nal::H264));
        assert_eq!(Nal::H264.unit_type(&ps.sets[0]), 7);
        let avcc = ps.to_config_record(Nal::H264).unwrap();
        let (back, ls) = ParamSets::from_extradata(Nal::H264, &avcc).unwrap();
        assert_eq!(ls, Some(4));
        assert_eq!(back, ps);
        let (annexb, ls) = ParamSets::from_extradata(Nal::H264, &ps.to_annexb()).unwrap();
        assert_eq!(ls, None);
        assert_eq!(annexb, ps);
    }

    #[test]
    fn malformed_input_does_not_panic() {
        for len in 0..64 {
            let junk: Vec<u8> = (0..len).map(|i| (i * 37 + 11) as u8).collect();
            let _ = parse_h264_sps(&junk);
            let _ = parse_hevc_sps(&junk);
            let _ = parse_hvcc(&junk);
            let _ = parse_av1_sequence_header(&junk);
            let _ = av1_obus(&junk);
            let _ = av1c_from_packet(&junk);
            let _ = parse_vp9_header(&junk);
            let _ = parse_prores_frame(&junk);
            let _ = asc_from_cookie(&junk);
            let _ = parse_asc(&junk);
            let _ = ParamSets::from_extradata(Nal::Hevc, &junk);
            let _ = ParamSets::from_extradata(Nal::H264, &junk);
            let _ = packet_nals(&junk, Some(4));
        }
        let ones = [0xffu8; 64];
        let _ = parse_h264_sps(&ones);
        let _ = parse_hevc_sps(&ones);
        let _ = parse_av1_sequence_header(&ones);
        let zeros = [0u8; 64];
        let _ = parse_h264_sps(&zeros);
        let _ = parse_hevc_sps(&zeros);
        let _ = parse_av1_sequence_header(&zeros);
    }
}
