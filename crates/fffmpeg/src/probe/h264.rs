//! What ffprobe reports about an H.264 stream, read from its sequence parameter set.
use fffmpeg_core::bits::BitReader;
use fffmpeg_core::h26x::unescape_rbsp;
use fffmpeg_core::Result;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sps {
    pub profile_idc: u8,
    pub constraints: u8,
    pub level_idc: u8,
    pub chroma_format_idc: u32,
    pub bit_depth: u32,
    pub refs: u32,
    pub frame_mbs_only: bool,
    /// Size of the coded picture (whole macroblocks).
    pub coded_width: usize,
    pub coded_height: usize,
    /// Size after cropping.
    pub width: usize,
    pub height: usize,
    pub sar: Option<(u32, u32)>,
    /// `Some(full_range)` when the video signal type is present.
    pub full_range: Option<bool>,
    pub primaries: u32,
    pub transfer: u32,
    pub matrix: u32,
    /// chroma_sample_loc_type_top_field when present.
    /// There is usability information.
    pub vui: bool,
    pub chroma_loc: Option<u32>,
    /// (num_units_in_tick, time_scale)
    pub timing: Option<(u32, u32)>,
    /// max_num_reorder_frames when the bitstream restriction is present.
    pub reorder_frames: Option<u32>,
}

/// Parse an SPS NAL unit (with its header byte).
pub fn parse_sps(nal: &[u8]) -> Result<Sps> {
    let rbsp = unescape_rbsp(nal.get(1..).unwrap_or(&[]));
    let mut r = BitReader::new(&rbsp);
    let mut s = Sps { primaries: 2, transfer: 2, matrix: 2, chroma_format_idc: 1, bit_depth: 8, ..Default::default() };
    s.profile_idc = r.read(8)? as u8;
    s.constraints = r.read(8)? as u8;
    s.level_idc = r.read(8)? as u8;
    r.read_ue()?;
    let mut separate_planes = false;
    if matches!(s.profile_idc, 100 | 110 | 122 | 244 | 44 | 83 | 86 | 118 | 128 | 138 | 139 | 134 | 135) {
        s.chroma_format_idc = r.read_ue()?.min(3);
        if s.chroma_format_idc == 3 {
            separate_planes = r.read_bit()?;
        }
        s.bit_depth = 8 + r.read_ue()?.min(8);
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
                            next = last.wrapping_add(delta).rem_euclid(256);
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
        for _ in 0..n.min(255) {
            r.read_se()?;
        }
    }
    s.refs = r.read_ue()?;
    r.skip(1);
    let mbs_w = (r.read_ue()? as usize + 1).min(1 << 16);
    let map_h = (r.read_ue()? as usize + 1).min(1 << 16);
    s.frame_mbs_only = r.read_bit()?;
    if !s.frame_mbs_only {
        r.skip(1);
    }
    r.skip(1);
    s.coded_width = mbs_w * 16;
    s.coded_height = map_h * 16 * if s.frame_mbs_only { 1 } else { 2 };
    s.width = s.coded_width;
    s.height = s.coded_height;
    if r.read_bit()? {
        let l = r.read_ue()? as usize;
        let rr = r.read_ue()? as usize;
        let t = r.read_ue()? as usize;
        let b = r.read_ue()? as usize;
        let fields = if s.frame_mbs_only { 1 } else { 2 };
        let (cx, cy) = if separate_planes || s.chroma_format_idc == 0 {
            (1, fields)
        } else {
            (if s.chroma_format_idc == 3 { 1 } else { 2 }, if s.chroma_format_idc == 1 { 2 * fields } else { fields })
        };
        s.width = s.coded_width.saturating_sub(l.saturating_add(rr).saturating_mul(cx));
        s.height = s.coded_height.saturating_sub(t.saturating_add(b).saturating_mul(cy));
    }
    // The VUI is optional and encoders get it wrong: what was read before an error stays.
    let _ = parse_vui(&mut r, &mut s);
    Ok(s)
}

fn skip_hrd(r: &mut BitReader) -> Result<()> {
    let n = r.read_ue()?.min(31) + 1;
    r.skip(8);
    for _ in 0..n {
        r.read_ue()?;
        r.read_ue()?;
        r.skip(1);
    }
    r.skip(20);
    Ok(())
}

fn parse_vui(r: &mut BitReader, s: &mut Sps) -> Result<()> {
    s.vui = true;
    if !r.read_bit()? {
        return Ok(());
    }
    if r.read_bit()? {
        let idc = r.read(8)?;
        const TABLE: [(u32, u32); 17] = [
            (0, 1),
            (1, 1),
            (12, 11),
            (10, 11),
            (16, 11),
            (40, 33),
            (24, 11),
            (20, 11),
            (32, 11),
            (80, 33),
            (18, 11),
            (15, 11),
            (64, 33),
            (160, 99),
            (4, 3),
            (3, 2),
            (2, 1),
        ];
        if idc == 255 {
            let w = r.read(16)?;
            let h = r.read(16)?;
            if w > 0 && h > 0 {
                s.sar = Some((w, h));
            }
        } else if idc > 0 && (idc as usize) < TABLE.len() {
            s.sar = Some(TABLE[idc as usize]);
        }
    }
    if r.read_bit()? {
        r.skip(1);
    }
    if r.read_bit()? {
        r.skip(3);
        s.full_range = Some(r.read_bit()?);
        if r.read_bit()? {
            s.primaries = r.read(8)?;
            s.transfer = r.read(8)?;
            s.matrix = r.read(8)?;
        }
    }
    if r.read_bit()? {
        s.chroma_loc = Some(r.read_ue()?);
        r.read_ue()?;
    }
    if r.read_bit()? {
        let units = r.read(32)?;
        let scale = r.read(32)?;
        r.skip(1);
        if units > 0 && scale > 0 {
            s.timing = Some((units, scale));
        }
    }
    let nal_hrd = r.read_bit()?;
    if nal_hrd {
        skip_hrd(r)?;
    }
    let vcl_hrd = r.read_bit()?;
    if vcl_hrd {
        skip_hrd(r)?;
    }
    if nal_hrd || vcl_hrd {
        r.skip(1);
    }
    r.skip(1);
    if r.read_bit()? {
        r.skip(1);
        r.read_ue()?;
        r.read_ue()?;
        r.read_ue()?;
        r.read_ue()?;
        s.reorder_frames = Some(r.read_ue()?.min(16));
        r.read_ue()?;
    }
    Ok(())
}

impl Sps {
    /// ffmpeg's profile name.
    pub fn profile_name(&self) -> Option<&'static str> {
        let set1 = self.constraints & 0x40 != 0;
        let set3 = self.constraints & 0x10 != 0;
        Some(match self.profile_idc {
            66 if set1 => "Constrained Baseline",
            66 => "Baseline",
            77 => "Main",
            88 => "Extended",
            100 => "High",
            110 if set3 => "High 10 Intra",
            110 => "High 10",
            122 if set3 => "High 4:2:2 Intra",
            122 => "High 4:2:2",
            244 if set3 => "High 4:4:4 Intra",
            244 => "High 4:4:4 Predictive",
            44 => "CAVLC 4:4:4",
            118 => "Multiview High",
            128 => "Stereo High",
            _ => return None,
        })
    }
    /// The level as ffmpeg numbers it (level 1b is 9).
    pub fn level(&self) -> i32 {
        if self.level_idc == 11 && self.constraints & 0x10 != 0 && matches!(self.profile_idc, 66 | 77 | 88) {
            9
        } else {
            self.level_idc as i32
        }
    }
    pub fn pix_fmt(&self) -> Option<String> {
        let full = self.full_range == Some(true);
        let base = match (self.chroma_format_idc, self.bit_depth) {
            (0, 8) => return Some("gray".into()),
            (0, d) => return Some(format!("gray{d}le")),
            (1, _) => "420",
            (2, _) => "422",
            _ => "444",
        };
        Some(match self.bit_depth {
            8 if full => format!("yuvj{base}p"),
            8 => format!("yuv{base}p"),
            d => format!("yuv{base}p{d}le"),
        })
    }
}

/// The NAL units of an Annex B buffer with the length each occupies up to the next start
/// code (trailing zero bytes included, as ffmpeg's extradata extraction counts them).
pub fn annexb_raw_nals(data: &[u8]) -> Vec<(&[u8], usize)> {
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 3 <= data.len() {
        if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            starts.push(i);
            i += 3;
        } else {
            i += 1;
        }
    }
    let mut out = Vec::new();
    for (k, &s) in starts.iter().enumerate() {
        let begin = s + 3;
        let end = starts.get(k + 1).copied().unwrap_or(data.len());
        let mut trimmed = end;
        while trimmed > begin && data[trimmed - 1] == 0 {
            trimmed -= 1;
        }
        if trimmed > begin {
            out.push((&data[begin..trimmed], end - begin));
        }
    }
    out
}
