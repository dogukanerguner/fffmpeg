//! Parameter sets, slice headers and messages (H.265 clauses 7.3.2, 7.3.6, annexes A, D and E).
use crate::bits::{nal, nal_unit, BitWriter};

/// What a viewer should know about the pictures: the VUI.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Vui {
    /// Shape of a sample, if known.
    pub sar: Option<(u16, u16)>,
    /// `video_format` (5: not said).
    pub video_format: u8,
    pub full_range: Option<bool>,
    /// Primaries, transfer and matrix by their numbers in H.273.
    pub colour: Option<(u8, u8, u8)>,
    pub chroma_loc: Option<u8>,
    /// Duration of a picture as a fraction of a second.
    pub timing: Option<(u32, u32)>,
    /// Pictures are fields; is the first one the top field?
    pub fields: Option<bool>,
    pub hrd: Option<Hrd>,
}

/// The buffer a stream is made for (annex C): bits a second and bits, each a number and how often it is
/// doubled, less 6 and 4 times.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hrd {
    rate: (u32, u32),
    size: (u32, u32),
}

impl Hrd {
    /// Lengths of what is sent of it.
    const INITIAL: u32 = 24;
    const REMOVAL: u32 = 24;
    const OUTPUT: u32 = 8;

    /// (What cannot be said exactly is a little more for the rate, and a little less for the size.)
    pub fn new(rate: f64, size: f64) -> Hrd {
        let split = |v: f64, least: u32, up: bool| {
            let v = v.clamp(1.0, 1e12) as u64;
            let twos = v.trailing_zeros().clamp(least, least + 15);
            let twos = twos.max((64 - (v >> 31).leading_zeros()).min(least + 15));
            let n = if up { v.div_ceil(1 << twos) } else { v >> twos };
            (n.clamp(1, u32::MAX as u64 - 1) as u32, twos - least)
        };
        Hrd { rate: split(rate, 6, true), size: split(size, 4, false) }
    }

    pub fn rate(&self) -> f64 {
        self.rate.0 as f64 * (64u64 << self.rate.1) as f64
    }

    pub fn size(&self) -> f64 {
        self.size.0 as f64 * (16u64 << self.size.1) as f64
    }

    /// `hrd_parameters()` for one layer, for a stream of NAL units.
    fn write(&self, w: &mut BitWriter) {
        // (for NAL units, not for slices alone; no parts of pictures)
        w.put(3, 0b100);
        w.put(4, self.rate.1);
        w.put(4, self.size.1);
        for n in [Hrd::INITIAL, Hrd::REMOVAL, Hrd::OUTPUT] {
            w.put(5, n - 1);
        }
        // the rate of pictures is fixed, one tick for each; one buffer
        w.flag(true);
        w.ue(0);
        w.ue(0);
        w.ue(self.rate.0 - 1);
        w.ue(self.size.0 - 1);
        w.flag(false);
    }
}

/// All that stays the same in a stream, and which tools there are.
#[derive(Clone, Debug, PartialEq)]
pub struct Stream {
    /// What is seen.
    pub width: usize,
    pub height: usize,
    /// 0 gray, 1 4:2:0, 2 4:2:2, 3 4:4:4.
    pub format: u8,
    pub depth: u32,
    /// Ten times 3 times the number, as `general_level_idc`; 0: what fits.
    pub level: u8,
    pub high_tier: bool,
    /// Pictures a second, and bits a second where there is a limit: for the level.
    pub rate: f64,
    pub max_bits: f64,
    /// Pictures that are kept, with the current one; and those that overtake others.
    pub pictures: usize,
    pub reorder: usize,
    pub log2_ctb: u32,
    /// How often inter and intra transform blocks are split, at most.
    pub depth_inter: u32,
    pub depth_intra: u32,
    pub amp: bool,
    pub sao: bool,
    pub temporal_mvp: bool,
    pub strong_smoothing: bool,
    pub sign_hiding: bool,
    pub transform_skip: bool,
    pub weighted: bool,
    /// Blocks have quantisers of their own, by squares of `1 << (log2_ctb - qp_depth)`.
    pub adaptive_qp: bool,
    pub qp_depth: u32,
    /// Quantisers of Cb and Cr relative to what the table makes of that of luma.
    pub chroma_qp: [i8; 2],
    pub deblock: bool,
    /// See [`crate::syntax::Tools::lossless`].
    pub lossless: bool,
    /// Half of `beta_offset` and of `tc_offset`.
    pub deblock_offsets: (i8, i8),
    pub vui: Vui,
    /// Sets of reference pictures that slices will often have, see [`relative`]; at most 64.
    pub sets: Vec<Vec<(i32, bool)>>,
    /// Numbers of the VPS (up to 15), the SPS (up to 15) and the PPS (up to 63).
    pub ids: [u8; 3],
    /// At least so many pictures are said to be kept, and to overtake others.
    pub room: (usize, usize),
    /// The coded size is at least this.
    pub least: (usize, usize),
    /// Profile, tier and level as another stream has them, which this one goes into.
    pub profile: Option<[u8; 12]>,
    /// How many temporal layers there may be (this stream only has the first one), and whether they are nested.
    pub layers: (u8, bool),
}

pub const LOG2_POC: u32 = 8;
/// `init_qp`
const INIT_QP: i32 = 26;

impl Stream {
    /// The coded size: whole coding blocks of 8x8.
    pub fn coded(&self) -> (usize, usize) {
        let (w, h) = self.least;
        (self.width.max(w).next_multiple_of(8), self.height.max(h).next_multiple_of(8))
    }

    pub fn planes(&self) -> usize {
        if self.format == 0 {
            1
        } else {
            3
        }
    }

    /// log2 of the luma samples that a sample of plane `c` stands for, across and down.
    pub fn sub(&self, c: usize) -> (u32, u32) {
        if c == 0 {
            return (0, 0);
        }
        ((self.format != 3) as u32, (self.format < 2) as u32)
    }

    /// The lowest level (and whether it has to be the high tier) whose limits the stream keeps to.
    fn fitting_level(&self) -> (u8, bool) {
        // level, samples of a picture, samples a second, kbit/s in the main and in the high tier
        const LEVELS: [(u8, u64, u64, u32, u32); 13] = [
            (30, 36864, 552960, 128, 0),
            (60, 122880, 3686400, 1500, 0),
            (63, 245760, 7372800, 3000, 0),
            (90, 552960, 16588800, 6000, 0),
            (93, 983040, 33177600, 10000, 0),
            (120, 2228224, 66846720, 12000, 30000),
            (123, 2228224, 133693440, 20000, 50000),
            (150, 8912896, 267386880, 25000, 100000),
            (153, 8912896, 534773760, 40000, 160000),
            (156, 8912896, 1069547520, 60000, 240000),
            (180, 35651584, 1069547520, 60000, 240000),
            (183, 35651584, 2139095040, 120000, 480000),
            (186, 35651584, 4278190080, 240000, 800000),
        ];
        let (w, h) = self.coded();
        let size = (w * h) as u64;
        for high in [false, true] {
            for (level, most, second, main, more) in LEVELS {
                let kept = match size {
                    s if s <= most / 4 => 16,
                    s if s <= most / 2 => 12,
                    s if s <= most * 3 / 4 => 8,
                    _ => 6,
                };
                let bits = if high { more } else { main } as f64 * 1000.0;
                if size <= most
                    && (w.max(h) as u64).pow(2) <= most * 8
                    && size as f64 * self.rate <= second as f64
                    && self.max_bits <= bits
                    && self.pictures <= kept
                {
                    return (level, high);
                }
            }
        }
        (255, true)
    }

    /// `profile_tier_level()`
    fn profile(&self, w: &mut BitWriter) {
        if let Some(p) = self.profile {
            return p.iter().for_each(|b| w.put(8, *b as u32));
        }
        let (mut level, mut high) = self.fitting_level();
        if self.level != 0 {
            (level, high) = (self.level, self.high_tier && self.level >= 120);
        }
        let idc = match (self.format, self.depth) {
            (1, 8) => 1,
            (1, 9 | 10) => 2,
            _ => 4,
        };
        w.put(2, 0);
        w.flag(high);
        w.put(5, idc);
        // (who decodes Main 10 decodes Main)
        let compatible = 1u32 << (31 - idc) | if idc == 1 { 1 << 29 } else { 0 };
        w.put(32, compatible);
        // progressive or interlaced, not packed in any way, frames only
        w.put(4, if self.vui.fields.is_some() { 0b0100 } else { 0b1001 });
        if idc == 4 {
            w.flag(self.depth <= 12);
            w.flag(self.depth <= 10);
            w.flag(self.depth <= 8);
            w.flag(self.format <= 2);
            w.flag(self.format <= 1);
            w.flag(self.format == 0);
            // not only intra pictures, not only one picture, not twice the bits
            w.put(3, 0b001);
            w.put(32, 0);
            w.put(2, 0);
        } else {
            w.put(32, 0);
            w.put(11, 0);
        }
        w.put(1, 0);
        w.put(8, level as u32);
    }

    /// Nothing is said about single temporal layers, if there are several.
    fn no_sub_layers(&self, w: &mut BitWriter) {
        if self.layers.0 > 1 {
            w.put(16, 0);
        }
    }

    /// Sizes of the picture buffer, the same in the VPS and the SPS.
    fn buffers(&self, w: &mut BitWriter) {
        // (the same for all temporal layers)
        w.flag(self.layers.0 == 1);
        w.ue(self.pictures as u32 - 1);
        w.ue(self.reorder as u32);
        w.ue(0);
    }

    fn vps(&self) -> Vec<u8> {
        let mut w = BitWriter::new();
        // base layer there and available, one layer
        w.put(4, self.ids[0] as u32);
        w.put(2, 0b11);
        w.put(6, 0);
        w.put(3, self.layers.0 as u32 - 1);
        w.flag(self.layers.1);
        w.put(16, 0xffff);
        self.profile(&mut w);
        self.no_sub_layers(&mut w);
        self.buffers(&mut w);
        w.put(6, 0);
        w.ue(0);
        w.flag(self.vui.timing.is_some());
        if let Some((n, d)) = self.vui.timing {
            w.put(32, n);
            w.put(32, d);
            w.flag(false);
            w.ue(0);
        }
        w.flag(false);
        w.trail();
        nal_unit(nal::VPS, 0, &w.bytes())
    }

    fn sps(&self) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.put(4, self.ids[0] as u32);
        w.put(3, self.layers.0 as u32 - 1);
        w.flag(self.layers.1);
        self.profile(&mut w);
        self.no_sub_layers(&mut w);
        w.ue(self.ids[1] as u32);
        w.ue(self.format as u32);
        if self.format == 3 {
            w.flag(false);
        }
        let coded = self.coded();
        w.ue(coded.0 as u32);
        w.ue(coded.1 as u32);
        let beside = (coded.0 - self.width, coded.1 - self.height);
        w.flag(beside != (0, 0));
        if beside != (0, 0) {
            // (without chroma the unit is one sample, 6.2)
            let (x, y) = if self.format == 0 { (0, 0) } else { self.sub(1) };
            w.ue(0);
            w.ue(beside.0 as u32 >> x);
            w.ue(0);
            w.ue(beside.1 as u32 >> y);
        }
        w.ue(self.depth - 8);
        w.ue(self.depth - 8);
        w.ue(LOG2_POC - 4);
        self.buffers(&mut w);
        // coding blocks from 8 up, transform blocks from 4 to 32
        w.ue(0);
        w.ue(self.log2_ctb - 3);
        w.ue(0);
        w.ue(self.log2_ctb.min(5) - 2);
        // (no deeper than from the tree block to 4x4, 7.4.3.2.1, which no transform is either)
        w.ue(self.depth_inter.min(self.log2_ctb - 2));
        w.ue(self.depth_intra.min(self.log2_ctb - 2));
        w.flag(false);
        w.flag(self.amp);
        w.flag(self.sao);
        w.flag(false);
        w.ue(self.sets.len() as u32);
        for (i, s) in self.sets.iter().enumerate() {
            if i > 0 {
                w.flag(false);
            }
            write_set(&mut w, s);
        }
        w.flag(false);
        w.flag(self.temporal_mvp);
        w.flag(self.strong_smoothing);
        w.flag(true);
        self.write_vui(&mut w);
        w.flag(false);
        w.trail();
        nal_unit(nal::SPS, 0, &w.bytes())
    }

    fn write_vui(&self, w: &mut BitWriter) {
        const SAR: [(u16, u16); 16] = [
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
        let v = &self.vui;
        w.flag(v.sar.is_some());
        if let Some(sar) = v.sar {
            match SAR.iter().position(|s| *s == sar) {
                Some(i) => w.put(8, i as u32 + 1),
                None => {
                    w.put(8, 255);
                    w.put(16, sar.0 as u32);
                    w.put(16, sar.1 as u32);
                }
            }
        }
        w.flag(false);
        let signal = v.full_range.is_some() || v.colour.is_some() || v.video_format != 5;
        w.flag(signal);
        if signal {
            w.put(3, v.video_format as u32 & 7);
            w.flag(v.full_range == Some(true));
            w.flag(v.colour.is_some());
            if let Some((p, t, m)) = v.colour {
                w.put(8, p as u32);
                w.put(8, t as u32);
                w.put(8, m as u32);
            }
        }
        w.flag(v.chroma_loc.is_some());
        if let Some(l) = v.chroma_loc {
            w.ue(l as u32);
            w.ue(l as u32);
        }
        // neutral chroma, fields, field info, default window
        w.put(4, if v.fields.is_some() { 0b0110 } else { 0 });
        w.flag(v.timing.is_some());
        if let Some((n, d)) = v.timing {
            w.put(32, n);
            w.put(32, d);
            w.flag(false);
            w.flag(v.hrd.is_some());
            if let Some(h) = &v.hrd {
                h.write(w);
            }
        }
        // no restrictions are promised
        w.flag(false);
    }

    fn pps(&self) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.ue(self.ids[2] as u32);
        w.ue(self.ids[1] as u32);
        w.flag(false);
        w.flag(false);
        w.put(3, 0);
        w.flag(self.sign_hiding);
        // the slice says which initial contexts it takes
        w.flag(true);
        w.ue(0);
        w.ue(0);
        w.se(INIT_QP - 26);
        w.flag(false);
        w.flag(self.transform_skip);
        w.flag(self.adaptive_qp);
        if self.adaptive_qp {
            w.ue(self.qp_depth);
        }
        w.se(self.chroma_qp[0] as i32);
        w.se(self.chroma_qp[1] as i32);
        // (offsets by slice)
        w.flag(true);
        w.flag(self.weighted);
        w.flag(self.weighted);
        // lossless blocks, no tiles, no wavefronts
        w.put(3, (self.lossless as u32) << 2);
        w.flag(false);
        let offsets = self.deblock_offsets;
        w.flag(!self.deblock || offsets != (0, 0));
        if !self.deblock || offsets != (0, 0) {
            w.flag(false);
            w.flag(!self.deblock);
            if self.deblock {
                w.se(offsets.0 as i32);
                w.se(offsets.1 as i32);
            }
        }
        w.flag(false);
        w.flag(false);
        w.ue(0);
        w.flag(false);
        w.flag(false);
        w.trail();
        nal_unit(nal::PPS, 0, &w.bytes())
    }

    /// VPS, SPS and PPS, as NAL units.
    pub fn parameter_sets(&self) -> [Vec<u8>; 3] {
        [self.vps(), self.sps(), self.pps()]
    }

    /// The configuration record of mp4 and mkv (ISO/IEC 14496-15, 8.3.3.1).
    pub fn hvcc(&self) -> Vec<u8> {
        let sets = self.parameter_sets();
        let mut p = BitWriter::new();
        self.profile(&mut p);
        let p = p.bytes();
        let mut out = vec![1];
        // profile space, tier, profile; compatibility; constraints; level
        out.extend_from_slice(&p[..12]);
        // (no smallest segmentation, unknown parallelism)
        out.extend_from_slice(&[0xf0, 0, 0xfc, 0xfc | self.format]);
        let depth = 0xf8 | (self.depth - 8) as u8;
        out.extend_from_slice(&[depth, depth, 0, 0]);
        // temporal layers; sizes in four bytes
        out.extend_from_slice(&[self.layers.0 << 3 | (self.layers.1 as u8) << 2 | 3, 3]);
        for (s, kind) in sets.iter().zip([nal::VPS, nal::SPS, nal::PPS]) {
            out.extend_from_slice(&[0x80 | kind, 0, 1]);
            out.extend_from_slice(&(s.len() as u16).to_be_bytes());
            out.extend_from_slice(s);
        }
        out
    }
}

/// Weights of a reference in the units of the slice header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Weights {
    pub scale: [i16; 3],
    /// On the scale of 8 bits.
    pub offset: [i16; 3],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SliceType {
    B,
    P,
    I,
}

/// The header of the one slice of a picture.
/// The pictures that are kept besides the one with number `poc`, and whether it uses them: how far away they
/// are, those before it first, the nearest first.
pub fn relative(poc: i32, kept: &[(i32, bool)]) -> Vec<(i32, bool)> {
    let mut set: Vec<_> = kept.iter().map(|k| (k.0 - poc, k.1)).collect();
    set.sort_by_key(|k| (k.0 > 0, k.0.abs()));
    set
}

/// `st_ref_pic_set()` without the flag for a prediction from another one.
fn write_set(w: &mut BitWriter, set: &[(i32, bool)]) {
    let (before, after) = set.split_at(set.partition_point(|k| k.0 < 0));
    w.ue(before.len() as u32);
    w.ue(after.len() as u32);
    for side in [before, after] {
        let mut last = 0;
        for (d, used) in side {
            w.ue(d.abs_diff(last) - 1);
            w.flag(*used);
            last = *d;
        }
    }
}

#[derive(Clone, Debug)]
pub struct Slice {
    /// Type of the NAL unit.
    pub nal: u8,
    pub kind: SliceType,
    pub poc: i32,
    /// The reference picture set: POC, and whether this picture refers to it.
    pub kept: Vec<(i32, bool)>,
    /// POCs of the lists.
    pub refs: [Vec<i32>; 2],
    pub temporal_mvp: bool,
    /// The collocated picture: list and index.
    pub collocated: (usize, usize),
    /// Vectors of list 1 are not sent for blocks with both lists.
    pub mvd_l1_zero: bool,
    /// The initial contexts of the other type are taken.
    pub other_contexts: bool,
    pub max_merge: usize,
    pub sao: [bool; 2],
    pub qp: i32,
    pub chroma_qp: [i8; 2],
    /// log2 of the denominators, and the weights by list.
    pub weight_shift: [u8; 2],
    pub weights: [Vec<Option<Weights>>; 2],
}

impl Slice {
    /// Which of the three tables of initial contexts is used.
    pub fn init_type(&self) -> usize {
        match self.kind {
            SliceType::I => 0,
            SliceType::P => 1 + self.other_contexts as usize,
            SliceType::B => 2 - self.other_contexts as usize,
        }
    }

    /// Everything of the slice before its data.
    pub fn write(&self, s: &Stream) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.flag(true);
        if (16..=23).contains(&self.nal) {
            // (pictures that were to be shown still are)
            w.flag(false);
        }
        w.ue(s.ids[2] as u32);
        w.ue(match self.kind {
            SliceType::B => 0,
            SliceType::P => 1,
            SliceType::I => 2,
        });
        if !matches!(self.nal, nal::IDR_N_LP | nal::IDR_W_RADL) {
            w.put(LOG2_POC, self.poc as u32 & ((1 << LOG2_POC) - 1));
            self.reference_set(&mut w, s);
            if s.temporal_mvp {
                w.flag(self.temporal_mvp);
            }
        }
        if s.sao {
            w.flag(self.sao[0]);
            if s.format != 0 {
                w.flag(self.sao[1]);
            }
        }
        if self.kind != SliceType::I {
            self.inter(&mut w, s);
        }
        w.se(self.qp - INIT_QP);
        w.se(self.chroma_qp[0] as i32);
        w.se(self.chroma_qp[1] as i32);
        w.trail();
        w.bytes()
    }

    /// The pictures that are kept, by the number of a set of the sequence or written out.
    fn reference_set(&self, w: &mut BitWriter, s: &Stream) {
        let set = relative(self.poc, &self.kept);
        let known = s.sets.iter().position(|k| *k == set);
        w.flag(known.is_some());
        match known {
            Some(i) => w.put(s.sets.len().next_power_of_two().ilog2(), i as u32),
            None => {
                if !s.sets.is_empty() {
                    w.flag(false);
                }
                write_set(w, &set);
            }
        }
    }

    /// The lists as they come out of the reference picture set without changes to them (8.3.4).
    pub fn plain_lists(poc: i32, kept: &[(i32, bool)], sizes: [usize; 2]) -> [Vec<i32>; 2] {
        let used = || kept.iter().filter(|k| k.1).map(|k| k.0);
        let mut before: Vec<i32> = used().filter(|p| *p < poc).collect();
        let mut after: Vec<i32> = used().filter(|p| *p > poc).collect();
        before.sort_by_key(|p| -p);
        after.sort();
        let list = |a: &[i32], b: &[i32], n| a.iter().chain(b).copied().cycle().take(n).collect::<Vec<_>>();
        if before.is_empty() && after.is_empty() {
            return [Vec::new(), Vec::new()];
        }
        [list(&before, &after, sizes[0]), list(&after, &before, sizes[1])]
    }

    fn inter(&self, w: &mut BitWriter, s: &Stream) {
        let b = self.kind == SliceType::B;
        let sizes = [self.refs[0].len(), self.refs[1].len()];
        let other = sizes[0] != 1 || b && sizes[1] != 1;
        w.flag(other);
        if other {
            w.ue(sizes[0] as u32 - 1);
            if b {
                w.ue(sizes[1] as u32 - 1);
            }
        }
        debug_assert_eq!(Slice::plain_lists(self.poc, &self.kept, sizes), self.refs);
        if b {
            w.flag(self.mvd_l1_zero);
        }
        w.flag(self.other_contexts);
        if s.temporal_mvp && self.temporal_mvp {
            if b {
                w.flag(self.collocated.0 == 0);
            }
            if sizes[self.collocated.0] > 1 {
                w.ue(self.collocated.1 as u32);
            }
        }
        if s.weighted {
            self.weight_table(w, s);
        }
        w.ue(5 - self.max_merge as u32);
    }

    fn weight_table(&self, w: &mut BitWriter, s: &Stream) {
        let shift = self.weight_shift.map(|v| v as i32);
        w.ue(shift[0] as u32);
        if s.format != 0 {
            w.se(shift[1] - shift[0]);
        }
        for l in 0..1 + (self.kind == SliceType::B) as usize {
            let of = |i: usize| self.weights[l].get(i).copied().flatten();
            let n = self.refs[l].len();
            let luma = |g: &Weights| (g.scale[0], g.offset[0]) != (1 << shift[0], 0);
            let chroma = |g: &Weights| (1..3).any(|c| (g.scale[c], g.offset[c]) != (1 << shift[1], 0));
            for i in 0..n {
                w.flag(of(i).is_some_and(|g| luma(&g)));
            }
            if s.format != 0 {
                for i in 0..n {
                    w.flag(of(i).is_some_and(|g| chroma(&g)));
                }
            }
            for g in (0..n).filter_map(of) {
                if luma(&g) {
                    w.se(g.scale[0] as i32 - (1 << shift[0]));
                    w.se(g.offset[0] as i32);
                }
                if s.format != 0 && chroma(&g) {
                    for c in 1..3 {
                        let scale = g.scale[c] as i32;
                        w.se(scale - (1 << shift[1]));
                        // (what the scale does to the middle is predicted)
                        let middle = 128 - ((128 * scale) >> shift[1]);
                        w.se((g.offset[c] as i32 - middle).clamp(-512, 511));
                    }
                }
            }
        }
    }
}

/// The access unit delimiter in front of a picture of this kind.
pub fn delimiter(kind: SliceType) -> Vec<u8> {
    let types = match kind {
        SliceType::I => 0,
        SliceType::P => 1,
        SliceType::B => 2,
    };
    // three bits, and the one that ends it
    nal_unit(nal::AUD, 0, &[types << 5 | 0x10])
}

/// Supplementary messages.
pub mod sei {
    use super::*;

    /// A message of this type as a NAL unit before the picture.
    pub fn message(kind: u32, payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(payload.len() + 4);
        for v in [kind as usize, payload.len()] {
            out.extend(std::iter::repeat_n(255, v / 255));
            out.push((v % 255) as u8);
        }
        out.extend_from_slice(payload);
        out.push(0x80);
        nal_unit(nal::SEI, 0, &out)
    }

    /// Any text or data, by an identifier.
    pub fn user_data(uuid: [u8; 16], text: &[u8]) -> Vec<u8> {
        message(5, &[&uuid[..], text].concat())
    }

    /// Primaries (green, blue, red) and white in units of 0.00002, luminance in 0.0001 cd/m2.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Mastering {
        pub primaries: [(u16, u16); 3],
        pub white: (u16, u16),
        pub max: u32,
        pub min: u32,
    }

    pub fn mastering(m: &Mastering) -> Vec<u8> {
        let mut p = Vec::new();
        for (x, y) in m.primaries.iter().chain([&m.white]) {
            p.extend_from_slice(&x.to_be_bytes());
            p.extend_from_slice(&y.to_be_bytes());
        }
        p.extend_from_slice(&m.max.to_be_bytes());
        p.extend_from_slice(&m.min.to_be_bytes());
        message(137, &p)
    }

    /// The transfer function for displays that know it, where the VUI names one for those that do not.
    pub fn preferred_transfer(code: u8) -> Vec<u8> {
        message(147, &[code])
    }

    /// The time from when a buffer begins to fill until its first picture is taken out, and what is missing
    /// to a full one, in units of 90 kHz.
    pub fn buffering(sps: u8, delays: [u32; 2]) -> Vec<u8> {
        let mut w = BitWriter::new();
        // no other delays, nothing was cut out
        w.ue(sps as u32);
        w.put(2, 0);
        w.put(Hrd::REMOVAL, 0);
        for d in delays {
            w.put(Hrd::INITIAL, d.min((1 << Hrd::INITIAL) - 1));
        }
        w.align();
        message(0, &w.bytes())
    }

    /// When a picture is taken out of the buffer, in pictures since the last buffering period, and how much
    /// later it is shown; and whether it is a top field, if it is one.
    pub fn timing(field: Option<bool>, hrd: Option<(u32, u32)>) -> Vec<u8> {
        let mut w = BitWriter::new();
        if let Some(top) = field {
            w.put(4, if top { 1 } else { 2 });
            // interlaced, shown once
            w.put(3, 0);
        }
        if let Some((removal, output)) = hrd {
            w.put(Hrd::REMOVAL, removal.saturating_sub(1).min((1 << Hrd::REMOVAL) - 1));
            w.put(Hrd::OUTPUT, output.min((1 << Hrd::OUTPUT) - 1));
        }
        w.align();
        message(1, &w.bytes())
    }

    /// Brightest sample and brightest mean of a picture.
    pub fn content_light(max: u16, mean: u16) -> Vec<u8> {
        message(144, &[max.to_be_bytes(), mean.to_be_bytes()].concat())
    }
}
