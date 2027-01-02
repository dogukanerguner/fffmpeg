//! Parameter sets (H.265 clause 7.3.2, 7.3.4, 7.3.7, annex E).
use fffmpeg_core::bits::BitReader;
use fffmpeg_core::{Error, Result};

/// A short-term reference picture set with its deltas derived (7.4.8).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ShortTermRps {
    /// Pictures before the current one, closest first: POC delta (negative) and whether the
    /// current picture uses it.
    pub before: Vec<(i32, bool)>,
    /// Pictures after it, closest first.
    pub after: Vec<(i32, bool)>,
}

impl ShortTermRps {
    pub fn len(&self) -> usize {
        self.before.len() + self.after.len()
    }
}

/// Scaling factors by matrix (0–2 intra, 3–5 inter; Y, Cb, Cr) in raster order.
#[derive(Clone, Debug, PartialEq)]
pub struct ScalingList {
    pub m4: [[u8; 16]; 6],
    pub m8: [[u8; 64]; 6],
    pub m16: [Vec<u8>; 6],
    /// (that of chroma is for 4:4:4)
    pub m32: [Vec<u8>; 6],
}

/// The tools of the range extensions a sequence uses (`sps_range_extension()`).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RangeTools {
    pub skip_rotation: bool,
    pub skip_context: bool,
    pub implicit_rdpcm: bool,
    pub explicit_rdpcm: bool,
    pub extended_precision: bool,
    pub no_smoothing: bool,
    pub high_precision_offsets: bool,
    pub persistent_rice: bool,
    pub bypass_alignment: bool,
}

#[derive(Clone, Debug)]
pub struct Sps {
    pub id: u8,
    pub vps_id: u8,
    /// `general_level_idc`, and the high tier.
    pub level: u8,
    pub high_tier: bool,
    pub chroma_format_idc: u8,
    /// `separate_colour_plane_flag`
    pub separate_planes: bool,
    pub width: usize,
    pub height: usize,
    /// Cropping in luma samples: left, right, top, bottom.
    pub crop: [usize; 4],
    pub bit_depth_luma: u8,
    pub bit_depth_chroma: u8,
    pub log2_max_poc_lsb: u32,
    pub max_dec_pic_buffering: usize,
    pub max_num_reorder: usize,
    /// `sps_max_latency_increase_plus1`
    pub max_latency_plus1: u32,
    pub log2_min_cb: u32,
    pub log2_ctb: u32,
    pub log2_min_tb: u32,
    pub log2_max_tb: u32,
    pub max_th_depth_inter: u32,
    pub max_th_depth_intra: u32,
    pub scaling_list: Option<Box<ScalingList>>,
    pub amp: bool,
    pub sao: bool,
    pub pcm: Option<Pcm>,
    pub st_rps: Vec<ShortTermRps>,
    pub long_term_present: bool,
    pub lt_ref_pics: Vec<(u32, bool)>,
    pub temporal_mvp: bool,
    pub strong_intra_smoothing: bool,
    pub sar: (u32, u32),
    /// `video_format` (5: not said).
    pub video_format: u8,
    pub full_range: Option<bool>,
    /// Primaries, transfer characteristics, matrix coefficients.
    pub colour: Option<(u8, u8, u8)>,
    /// `chroma_sample_loc_type_top_field`
    pub chroma_loc: Option<u8>,
    pub field_seq: bool,
    pub range: RangeTools,
    /// The screen content coding extension is in use.
    pub screen_content: bool,
    pub ctb_w: usize,
    pub ctb_h: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Pcm {
    pub depth_luma: u8,
    pub depth_chroma: u8,
    pub log2_min: u32,
    pub log2_max: u32,
    pub no_loop_filter: bool,
}

#[derive(Clone, Debug)]
pub struct Pps {
    pub id: u8,
    pub sps_id: u8,
    pub dependent_slices: bool,
    pub output_flag_present: bool,
    pub num_extra_slice_header_bits: u32,
    pub sign_data_hiding: bool,
    pub cabac_init_present: bool,
    pub num_ref_idx_default: [u8; 2],
    pub init_qp: i32,
    pub constrained_intra_pred: bool,
    pub transform_skip: bool,
    pub cu_qp_delta: bool,
    pub diff_cu_qp_delta_depth: u32,
    pub cb_qp_offset: i32,
    pub cr_qp_offset: i32,
    pub slice_chroma_qp_offsets: bool,
    pub weighted_pred: bool,
    pub weighted_bipred: bool,
    pub transquant_bypass: bool,
    pub tiles: bool,
    pub entropy_sync: bool,
    /// `num_tile_columns`, `num_tile_rows`, and the sizes if not uniform (without the last).
    pub tile_grid: (usize, usize),
    pub tile_sizes: Option<(Vec<usize>, Vec<usize>)>,
    pub loop_filter_across_tiles: bool,
    pub loop_filter_across_slices: bool,
    pub deblocking_override: bool,
    pub deblocking_disabled: bool,
    pub beta_offset: i32,
    pub tc_offset: i32,
    pub scaling_list: Option<Box<ScalingList>>,
    pub lists_modification: bool,
    pub log2_par_mrg_level: u32,
    pub slice_header_extension: bool,
    /// Range extension: largest block without a transform; prediction of chroma residuals
    /// from luma; log2 of the block that has a chroma quantiser offset, and the offsets (Cb,
    /// Cr) to choose from; scale of the sample adaptive offsets of luma and chroma.
    pub log2_max_transform_skip: u32,
    pub cross_component: bool,
    pub diff_cu_chroma_qp_offset_depth: u32,
    pub chroma_qp_offsets: Vec<(i32, i32)>,
    pub log2_sao_scale: [u32; 2],
}

/// What a PPS means for pictures of a certain SPS: tile and scan conversion (6.5).
#[derive(Clone, Debug)]
pub struct Layout {
    /// Tile column and row boundaries in CTBs, with the picture size at the end.
    pub col_bd: Vec<usize>,
    pub row_bd: Vec<usize>,
    pub rs_to_ts: Vec<u32>,
    pub ts_to_rs: Vec<u32>,
    /// Tile number by raster address.
    pub tile_id: Vec<u16>,
}

fn invalid(what: &str) -> Error {
    Error::invalid(format!("hevc: {what}"))
}

fn ue(r: &mut BitReader, max: u32, what: &str) -> Result<u32> {
    let v = r.read_ue()?;
    if v > max {
        return Err(invalid(what));
    }
    Ok(v)
}

fn se(r: &mut BitReader, min: i32, max: i32, what: &str) -> Result<i32> {
    let v = r.read_se()?;
    if v < min || v > max {
        return Err(invalid(what));
    }
    Ok(v)
}

/// `profile_tier_level()`
pub(crate) fn skip_ptl(r: &mut BitReader, sub_layers: u32) -> Result<()> {
    if r.bits_left() < 96 {
        return Err(invalid("short profile"));
    }
    r.skip(96);
    let mut present = Vec::new();
    for _ in 1..sub_layers {
        present.push((r.read_bit()?, r.read_bit()?));
    }
    if sub_layers > 1 {
        r.skip(2 * (9 - sub_layers as usize));
    }
    for (profile, level) in present {
        r.skip(88 * profile as usize + 8 * level as usize);
    }
    Ok(())
}

/// Up-right diagonal scan of a square with `1 << log2` positions a side: (x, y).
pub fn diagonal(log2: u32) -> Vec<(u8, u8)> {
    let n = 1i32 << log2;
    let mut v = Vec::with_capacity((n * n) as usize);
    for d in 0..2 * n - 1 {
        for x in 0..n {
            let y = d - x;
            if (0..n).contains(&y) {
                v.push((x as u8, y as u8));
            }
        }
    }
    v
}

/// Default 8x8 lists (table 7-6), in diagonal scan order.
const DEFAULT_INTRA: [u8; 64] = [
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 16, 17, 16, 17, 18, 17, 18, 18, 17, 18, 21, 19, 20, 21, 20, 19, 21, 24,
    22, 22, 24, 24, 22, 22, 24, 25, 25, 27, 30, 27, 25, 25, 29, 31, 35, 35, 31, 29, 36, 41, 44, 41, 36, 47, 54, 54, 47,
    65, 70, 65, 88, 88, 115,
];
const DEFAULT_INTER: [u8; 64] = [
    16, 16, 16, 16, 16, 16, 16, 16, 16, 16, 17, 17, 17, 17, 17, 18, 18, 18, 18, 18, 18, 20, 20, 20, 20, 20, 20, 20, 24,
    24, 24, 24, 24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 28, 28, 28, 28, 28, 28, 33, 33, 33, 33, 33, 41, 41, 41, 41,
    54, 54, 54, 71, 71, 91,
];

type Lists = ([[u8; 16]; 6], [[[u8; 64]; 6]; 3], [[u8; 6]; 2]);

fn default_lists() -> Lists {
    let both = [DEFAULT_INTRA, DEFAULT_INTRA, DEFAULT_INTRA, DEFAULT_INTER, DEFAULT_INTER, DEFAULT_INTER];
    ([[16; 16]; 6], [both; 3], [[16; 6]; 2])
}

impl ScalingList {
    pub fn default_list() -> ScalingList {
        ScalingList::expand(&default_lists())
    }

    fn expand(l: &Lists) -> ScalingList {
        let (d2, d3) = (diagonal(2), diagonal(3));
        let spread = |list: &[u8; 64], dc: u8, up: usize| {
            let n = 8 * up;
            let mut m = vec![0u8; n * n];
            for (i, &(x, y)) in d3.iter().enumerate() {
                for yy in 0..up {
                    let at = (y as usize * up + yy) * n + x as usize * up;
                    m[at..at + up].fill(list[i]);
                }
            }
            m[0] = dc;
            m
        };
        let mut s = ScalingList {
            m4: [[0; 16]; 6],
            m8: [[0; 64]; 6],
            m16: std::array::from_fn(|i| spread(&l.1[1][i], l.2[0][i], 2)),
            m32: std::array::from_fn(|i| {
                // (chroma has no list of its own of this size)
                let size = if i % 3 == 0 { 2 } else { 1 };
                spread(&l.1[size][i], l.2[size - 1][i], 4)
            }),
        };
        for m in 0..6 {
            for (i, &(x, y)) in d2.iter().enumerate() {
                s.m4[m][y as usize * 4 + x as usize] = l.0[m][i];
            }
            for (i, &(x, y)) in d3.iter().enumerate() {
                s.m8[m][y as usize * 8 + x as usize] = l.1[0][m][i];
            }
        }
        s
    }

    /// `scaling_list_data()`
    fn parse(r: &mut BitReader) -> Result<ScalingList> {
        let def = default_lists();
        let mut l = default_lists();
        for size in 0..4usize {
            let step = if size == 3 { 3 } else { 1 };
            for m in (0..6).step_by(step) {
                if !r.read_bit()? {
                    let delta = ue(r, (m / step) as u32, "scaling list reference")? as usize * step;
                    if delta == 0 {
                        // the default list
                        if size == 0 {
                            l.0[m] = def.0[m];
                        } else {
                            l.1[size - 1][m] = def.1[size - 1][m];
                            if size > 1 {
                                l.2[size - 2][m] = 16;
                            }
                        }
                    } else if size == 0 {
                        l.0[m] = l.0[m - delta];
                    } else {
                        l.1[size - 1][m] = l.1[size - 1][m - delta];
                        if size > 1 {
                            l.2[size - 2][m] = l.2[size - 2][m - delta];
                        }
                    }
                    continue;
                }
                let mut next = 8i32;
                if size > 1 {
                    next = se(r, -7, 247, "scaling list")? + 8;
                    l.2[size - 2][m] = next as u8;
                }
                for i in 0..if size == 0 { 16 } else { 64 } {
                    next = (next + se(r, -128, 127, "scaling list")? + 256) & 255;
                    if size == 0 {
                        l.0[m][i] = next as u8;
                    } else {
                        l.1[size - 1][m][i] = next as u8;
                    }
                }
            }
        }
        Ok(ScalingList::expand(&l))
    }
}

impl ShortTermRps {
    /// `st_ref_pic_set(idx)`; `sets` are those of the SPS, `idx == sets.len()` in a slice header.
    pub fn parse(r: &mut BitReader, idx: usize, sets: &[ShortTermRps], in_slice: bool) -> Result<ShortTermRps> {
        if idx != 0 && r.read_bit()? {
            let delta_idx = if in_slice { ue(r, idx as u32 - 1, "reference picture set")? as usize + 1 } else { 1 };
            let negative = r.read_bit()?;
            let abs = ue(r, 32767, "reference picture set")? as i32 + 1;
            let delta = if negative { -abs } else { abs };
            let from = &sets[idx - delta_idx];
            // in the order of the syntax: the pictures before, those after, and the reference itself
            let all: Vec<i32> = from.before.iter().chain(&from.after).map(|p| p.0).chain([0]).collect();
            let mut used = Vec::with_capacity(all.len());
            for _ in &all {
                let by_cur = r.read_bit()?;
                let keep = by_cur || r.read_bit()?;
                used.push((by_cur, keep));
            }
            let mut s = ShortTermRps::default();
            for (p, u) in all.iter().zip(&used).filter(|(_, u)| u.1) {
                match p + delta {
                    0 => {}
                    d if d < 0 => s.before.push((d, u.0)),
                    d => s.after.push((d, u.0)),
                }
            }
            s.before.sort_by_key(|p| -p.0);
            s.after.sort_by_key(|p| p.0);
            if s.len() > 16 {
                return Err(invalid("reference picture set"));
            }
            return Ok(s);
        }
        let n = [ue(r, 16, "reference picture set")?, ue(r, 16, "reference picture set")?];
        if n[0] + n[1] > 16 {
            return Err(invalid("reference picture set"));
        }
        let mut s = ShortTermRps::default();
        for (side, n) in n.into_iter().enumerate() {
            let mut poc = 0;
            for _ in 0..n {
                poc += ue(r, 32767, "reference picture set")? as i32 + 1;
                let used = r.read_bit()?;
                if side == 0 {
                    s.before.push((-poc, used));
                } else {
                    s.after.push((poc, used));
                }
            }
        }
        Ok(s)
    }
}

fn skip_hrd(r: &mut BitReader, common: bool, sub_layers: u32) -> Result<()> {
    let (mut nal, mut vcl, mut sub_pic) = (false, false, false);
    if common {
        nal = r.read_bit()?;
        vcl = r.read_bit()?;
        if nal || vcl {
            sub_pic = r.read_bit()?;
            if sub_pic {
                r.skip(8 + 5 + 1 + 5);
            }
            r.skip(8);
            if sub_pic {
                r.skip(4);
            }
            r.skip(15);
        }
    }
    for _ in 0..sub_layers {
        let fixed_general = r.read_bit()?;
        let fixed_cvs = fixed_general || r.read_bit()?;
        let mut low_delay = false;
        if fixed_cvs {
            r.read_ue()?;
        } else {
            low_delay = r.read_bit()?;
        }
        let cpb = if low_delay { 1 } else { ue(r, 31, "HRD")? + 1 };
        for _ in 0..nal as u32 + vcl as u32 {
            for _ in 0..cpb {
                r.read_ue()?;
                r.read_ue()?;
                if sub_pic {
                    r.read_ue()?;
                    r.read_ue()?;
                }
                r.read_bit()?;
            }
        }
    }
    Ok(())
}

impl Sps {
    /// From the RBSP behind the two bytes of the NAL unit header.
    pub fn parse(data: &[u8]) -> Result<Sps> {
        let r = &mut BitReader::new(data);
        let vps_id = r.read(4)? as u8;
        let sub_layers = r.read(3)? + 1;
        if sub_layers > 7 {
            return Err(invalid("number of sub-layers"));
        }
        r.read_bit()?;
        let (high_tier, level) = (data.get(1).is_some_and(|b| b & 0x20 != 0), data.get(12).copied().unwrap_or(0));
        skip_ptl(r, sub_layers)?;
        let id = ue(r, 15, "SPS id")? as u8;
        let chroma_format_idc = ue(r, 3, "chroma format")? as u8;
        let separate_planes = chroma_format_idc == 3 && r.read_bit()?;
        let (width, height) = (r.read_ue()? as usize, r.read_ue()? as usize);
        if width == 0 || height == 0 || width > 16384 || height > 16384 {
            return Err(invalid("picture size"));
        }
        let mut crop = [0; 4];
        if r.read_bit()? {
            let unit = [(1, 1), (2, 2), (2, 1), (1, 1)][chroma_format_idc as usize];
            for (i, c) in crop.iter_mut().enumerate() {
                *c = r.read_ue()? as usize * if i < 2 { unit.0 } else { unit.1 };
            }
            if crop[0].saturating_add(crop[1]) >= width || crop[2].saturating_add(crop[3]) >= height {
                return Err(invalid("cropping"));
            }
        }
        let bit_depth_luma = ue(r, 8, "bit depth")? as u8 + 8;
        let bit_depth_chroma = ue(r, 8, "bit depth")? as u8 + 8;
        let log2_max_poc_lsb = ue(r, 12, "POC size")? + 4;
        let all = r.read_bit()?;
        let mut dpb = (0, 0, 0);
        for _ in 0..if all { sub_layers } else { 1 } {
            dpb = (ue(r, 15, "DPB size")? as usize + 1, ue(r, 15, "reorder depth")? as usize, r.read_ue()?);
        }
        let log2_min_cb = ue(r, 3, "coding block size")? + 3;
        let log2_ctb = log2_min_cb + ue(r, 3, "coding tree block size")?;
        let log2_min_tb = ue(r, 3, "transform block size")? + 2;
        let log2_max_tb = log2_min_tb + ue(r, 3, "transform block size")?;
        if !(4..=6).contains(&log2_ctb) || log2_max_tb > log2_ctb.min(5) || log2_min_tb >= log2_min_cb {
            return Err(invalid("block sizes"));
        }
        let min_cb = (1usize << log2_min_cb) - 1;
        if width & min_cb != 0 || height & min_cb != 0 {
            return Err(invalid("picture size"));
        }
        let max_th_depth_inter = ue(r, log2_ctb - log2_min_tb, "transform depth")?;
        let max_th_depth_intra = ue(r, log2_ctb - log2_min_tb, "transform depth")?;
        let scaling_list = if r.read_bit()? {
            Some(Box::new(if r.read_bit()? { ScalingList::parse(r)? } else { ScalingList::default_list() }))
        } else {
            None
        };
        let amp = r.read_bit()?;
        let sao = r.read_bit()?;
        let pcm = if r.read_bit()? {
            let (depth_luma, depth_chroma) = (r.read(4)? as u8 + 1, r.read(4)? as u8 + 1);
            let log2_min = ue(r, 2, "PCM size")? + 3;
            let log2_max = log2_min + ue(r, 2, "PCM size")?;
            if log2_max > log2_ctb.min(5) || depth_luma > bit_depth_luma || depth_chroma > bit_depth_chroma {
                return Err(invalid("PCM"));
            }
            Some(Pcm { depth_luma, depth_chroma, log2_min, log2_max, no_loop_filter: r.read_bit()? })
        } else {
            None
        };
        let n = ue(r, 64, "number of reference picture sets")? as usize;
        let mut st_rps = Vec::with_capacity(n);
        for i in 0..n {
            let s = ShortTermRps::parse(r, i, &st_rps, false)?;
            st_rps.push(s);
        }
        let long_term_present = r.read_bit()?;
        let mut lt_ref_pics = Vec::new();
        if long_term_present {
            for _ in 0..ue(r, 32, "number of long-term pictures")? {
                lt_ref_pics.push((r.read(log2_max_poc_lsb)?, r.read_bit()?));
            }
        }
        let temporal_mvp = r.read_bit()?;
        let strong_intra_smoothing = r.read_bit()?;
        let mut s = Sps {
            id,
            vps_id,
            level,
            high_tier,
            chroma_format_idc,
            separate_planes,
            width,
            height,
            crop,
            bit_depth_luma,
            bit_depth_chroma,
            log2_max_poc_lsb,
            max_dec_pic_buffering: dpb.0,
            max_num_reorder: dpb.1,
            max_latency_plus1: dpb.2,
            log2_min_cb,
            log2_ctb,
            log2_min_tb,
            log2_max_tb,
            max_th_depth_inter,
            max_th_depth_intra,
            scaling_list,
            amp,
            sao,
            pcm,
            st_rps,
            long_term_present,
            lt_ref_pics,
            temporal_mvp,
            strong_intra_smoothing,
            sar: (0, 1),
            video_format: 5,
            full_range: None,
            colour: None,
            chroma_loc: None,
            field_seq: false,
            range: RangeTools::default(),
            screen_content: false,
            ctb_w: width.div_ceil(1 << log2_ctb),
            ctb_h: height.div_ceil(1 << log2_ctb),
        };
        if r.read_bit()? {
            // Broken VUI is common enough; what precedes it is all that decoding needs.
            if s.vui(r, sub_layers).is_err() {
                return Ok(s);
            }
        }
        if r.read_bit().unwrap_or(false) {
            // range, multilayer, 3D and screen content extensions
            let kinds = r.read(8)?;
            if kinds & 0x80 != 0 {
                s.range = RangeTools {
                    skip_rotation: r.read_bit()?,
                    skip_context: r.read_bit()?,
                    implicit_rdpcm: r.read_bit()?,
                    explicit_rdpcm: r.read_bit()?,
                    extended_precision: r.read_bit()?,
                    no_smoothing: r.read_bit()?,
                    high_precision_offsets: r.read_bit()?,
                    persistent_rice: r.read_bit()?,
                    bypass_alignment: r.read_bit()?,
                };
            }
            s.screen_content = kinds & 0x10 != 0;
        }
        Ok(s)
    }

    /// Whether the planes are G, B and R (`matrix_coeffs` 0 in 4:4:4).
    pub fn is_rgb(&self) -> bool {
        self.chroma_format_idc == 3 && self.colour.is_some_and(|c| c.2 == 0)
    }

    /// How many planes there are to decode.
    #[inline]
    pub fn planes(&self) -> usize {
        if self.chroma_format_idc == 0 {
            1
        } else {
            3
        }
    }

    /// log2 of the luma samples a sample of plane `c` stands for: across, and down.
    #[inline]
    pub fn sub(&self, c: usize) -> (u32, u32) {
        if c == 0 {
            return (0, 0);
        }
        ((self.chroma_format_idc != 3) as u32, (self.chroma_format_idc < 2) as u32)
    }

    /// What the decoder has no way to decode, if anything.
    pub fn unsupported(&self) -> Option<String> {
        let depth = self.bit_depth_luma.max(self.bit_depth_chroma);
        if self.separate_planes {
            Some("three separately coded colour planes".into())
        } else if self.screen_content {
            Some("the screen content coding extensions".into())
        } else if depth > 12 {
            Some(format!("{depth} bits a sample (up to 12 are)"))
        } else if self.range.extended_precision {
            Some("extended precision processing (16-bit profiles)".into())
        } else if self.range.bypass_alignment {
            Some("aligned bypass decoding (high throughput profile)".into())
        } else {
            None
        }
    }

    fn vui(&mut self, r: &mut BitReader, sub_layers: u32) -> Result<()> {
        const SAR: [(u32, u32); 17] = [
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
        if r.read_bit()? {
            let idc = r.read(8)? as usize;
            self.sar = if idc == 255 { (r.read(16)?, r.read(16)?) } else { *SAR.get(idc).unwrap_or(&(0, 1)) };
        }
        if r.read_bit()? {
            r.read_bit()?;
        }
        if r.read_bit()? {
            self.video_format = r.read(3)? as u8;
            self.full_range = Some(r.read_bit()?);
            if r.read_bit()? {
                self.colour = Some((r.read(8)? as u8, r.read(8)? as u8, r.read(8)? as u8));
            }
        }
        if r.read_bit()? {
            self.chroma_loc = Some(ue(r, 5, "chroma location")? as u8);
            ue(r, 5, "chroma location")?;
        }
        r.read_bit()?;
        self.field_seq = r.read_bit()?;
        r.read_bit()?;
        if r.read_bit()? {
            // default display window: ffmpeg ignores it, too
            for _ in 0..4 {
                r.read_ue()?;
            }
        }
        if r.read_bit()? {
            r.skip(64);
            if r.read_bit()? {
                r.read_ue()?;
            }
            if r.read_bit()? {
                skip_hrd(r, true, sub_layers)?;
            }
        }
        if r.read_bit()? {
            // restrictions of the bitstream
            r.read(3)?;
            for _ in 0..5 {
                r.read_ue()?;
            }
        }
        Ok(())
    }
}

impl Pps {
    pub fn parse(data: &[u8]) -> Result<Pps> {
        let r = &mut BitReader::new(data);
        let id = ue(r, 63, "PPS id")? as u8;
        let sps_id = ue(r, 15, "SPS id")? as u8;
        let dependent_slices = r.read_bit()?;
        let output_flag_present = r.read_bit()?;
        let num_extra_slice_header_bits = r.read(3)?;
        let sign_data_hiding = r.read_bit()?;
        let cabac_init_present = r.read_bit()?;
        let num_ref_idx_default = [ue(r, 14, "reference count")? as u8 + 1, ue(r, 14, "reference count")? as u8 + 1];
        let init_qp = 26 + se(r, -26 - 48, 25, "initial QP")?;
        let constrained_intra_pred = r.read_bit()?;
        let transform_skip = r.read_bit()?;
        let cu_qp_delta = r.read_bit()?;
        let diff_cu_qp_delta_depth = if cu_qp_delta { ue(r, 3, "QP group size")? } else { 0 };
        let cb_qp_offset = se(r, -12, 12, "chroma QP offset")?;
        let cr_qp_offset = se(r, -12, 12, "chroma QP offset")?;
        let slice_chroma_qp_offsets = r.read_bit()?;
        let weighted_pred = r.read_bit()?;
        let weighted_bipred = r.read_bit()?;
        let transquant_bypass = r.read_bit()?;
        let tiles = r.read_bit()?;
        let entropy_sync = r.read_bit()?;
        let (mut tile_grid, mut tile_sizes, mut loop_filter_across_tiles) = ((1, 1), None, true);
        if tiles {
            tile_grid = (ue(r, 1023, "tiles")? as usize + 1, ue(r, 1023, "tiles")? as usize + 1);
            if !r.read_bit()? {
                let mut list = |n: usize| -> Result<Vec<usize>> {
                    (1..n).map(|_| Ok(ue(r, 16384, "tile size")? as usize + 1)).collect()
                };
                tile_sizes = Some((list(tile_grid.0)?, list(tile_grid.1)?));
            }
            loop_filter_across_tiles = r.read_bit()?;
        }
        let loop_filter_across_slices = r.read_bit()?;
        let (mut deblocking_override, mut deblocking_disabled, mut beta_offset, mut tc_offset) = (false, false, 0, 0);
        if r.read_bit()? {
            deblocking_override = r.read_bit()?;
            deblocking_disabled = r.read_bit()?;
            if !deblocking_disabled {
                beta_offset = 2 * se(r, -6, 6, "deblocking offset")?;
                tc_offset = 2 * se(r, -6, 6, "deblocking offset")?;
            }
        }
        let scaling_list = if r.read_bit()? { Some(Box::new(ScalingList::parse(r)?)) } else { None };
        let lists_modification = r.read_bit()?;
        let log2_par_mrg_level = ue(r, 4, "merge level")? + 2;
        let slice_header_extension = r.read_bit()?;
        let (mut log2_max_transform_skip, mut cross_component, mut diff_cu_chroma_qp_offset_depth) = (2, false, 0);
        let (mut chroma_qp_offsets, mut log2_sao_scale) = (Vec::new(), [0; 2]);
        if r.read_bit()? {
            // range, multilayer, 3D and screen content extensions
            let range = r.read_bit()?;
            let more = r.read(7)?;
            if range {
                if transform_skip {
                    log2_max_transform_skip = 2 + ue(r, 3, "transform skip size")?;
                }
                cross_component = r.read_bit()?;
                if r.read_bit()? {
                    diff_cu_chroma_qp_offset_depth = ue(r, 3, "chroma QP offset depth")?;
                    for _ in 0..=ue(r, 5, "chroma QP offsets")? {
                        let mut one = || se(r, -12, 12, "chroma QP offset");
                        chroma_qp_offsets.push((one()?, one()?));
                    }
                }
                log2_sao_scale = [ue(r, 6, "SAO scale")?, ue(r, 6, "SAO scale")?];
            }
            if more & 0x10 != 0 {
                return Err(Error::unsupported("hevc: screen content coding extensions"));
            }
        }
        Ok(Pps {
            id,
            sps_id,
            dependent_slices,
            output_flag_present,
            num_extra_slice_header_bits,
            sign_data_hiding,
            cabac_init_present,
            num_ref_idx_default,
            init_qp,
            constrained_intra_pred,
            transform_skip,
            cu_qp_delta,
            diff_cu_qp_delta_depth,
            cb_qp_offset,
            cr_qp_offset,
            slice_chroma_qp_offsets,
            weighted_pred,
            weighted_bipred,
            transquant_bypass,
            tiles,
            entropy_sync,
            tile_grid,
            tile_sizes,
            loop_filter_across_tiles,
            loop_filter_across_slices,
            deblocking_override,
            deblocking_disabled,
            beta_offset,
            tc_offset,
            scaling_list,
            lists_modification,
            log2_par_mrg_level,
            slice_header_extension,
            log2_max_transform_skip,
            cross_component,
            diff_cu_chroma_qp_offset_depth,
            chroma_qp_offsets,
            log2_sao_scale,
        })
    }

    pub fn layout(&self, s: &Sps) -> Result<Layout> {
        let bounds = |n: usize, size: usize, given: Option<&Vec<usize>>| -> Result<Vec<usize>> {
            if n > size {
                return Err(invalid("more tiles than blocks"));
            }
            let mut b = vec![0];
            match given {
                Some(list) => list.iter().for_each(|w| b.push(b.last().unwrap() + w)),
                None => b.extend((1..n).map(|i| i * size / n)),
            }
            if *b.last().unwrap() >= size {
                return Err(invalid("tile sizes"));
            }
            b.push(size);
            Ok(b)
        };
        let col_bd = bounds(self.tile_grid.0, s.ctb_w, self.tile_sizes.as_ref().map(|t| &t.0))?;
        let row_bd = bounds(self.tile_grid.1, s.ctb_h, self.tile_sizes.as_ref().map(|t| &t.1))?;
        let n = s.ctb_w * s.ctb_h;
        let mut l =
            Layout { col_bd, row_bd, rs_to_ts: vec![0; n], ts_to_rs: Vec::with_capacity(n), tile_id: vec![0; n] };
        let mut tile = 0;
        for ys in l.row_bd.windows(2) {
            for xs in l.col_bd.windows(2) {
                for y in ys[0]..ys[1] {
                    for x in xs[0]..xs[1] {
                        let rs = y * s.ctb_w + x;
                        l.rs_to_ts[rs] = l.ts_to_rs.len() as u32;
                        l.ts_to_rs.push(rs as u32);
                        l.tile_id[rs] = tile;
                    }
                }
                tile += 1;
            }
        }
        Ok(l)
    }
}
