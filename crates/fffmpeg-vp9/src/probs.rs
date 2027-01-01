//! Probabilities of the syntax elements, how often their values occur, and the adaptation of the
//! former to the latter (sections 8.4, 9.3 and 10.5).
use crate::boolcoder::BoolDecoder;
use crate::tables::*;

pub static INTRA_MODE_TREE: [i8; 18] = [0, 2, -9, 4, -1, 6, 8, 12, -2, 10, -4, -5, -3, 14, -8, 16, -6, -7];
pub static PARTITION_TREE: [i8; 6] = [0, 2, -1, 4, -2, -3];
pub static SEGMENT_TREE: [i8; 14] = [2, 4, 6, 8, 10, 12, 0, -1, -2, -3, -4, -5, -6, -7];
/// Values: 0 nearest, 1 near, 2 zero, 3 new.
pub static INTER_MODE_TREE: [i8; 6] = [-2, 2, 0, 4, -1, -3];
pub static INTERP_FILTER_TREE: [i8; 4] = [0, 2, -1, -2];
pub static MV_JOINT_TREE: [i8; 6] = [0, 2, -1, 4, -2, -3];
pub static MV_CLASS_TREE: [i8; 20] = [0, 2, -1, 4, 6, 8, -2, -3, 10, 12, -4, -5, -6, 14, 16, 18, -7, -8, -9, -10];
pub static MV_FR_TREE: [i8; 6] = [0, 2, -1, 4, -2, -3];
/// Trees with fewer transform sizes end earlier: 8x8, 16x16, 32x32 as the largest.
pub static TX_TREES: [[i8; 6]; 4] = [[0; 6], [0, -1, 0, 0, 0, 0], [0, 2, -1, -2, 0, 0], [0, 2, -1, 4, -2, -3]];

pub type CoefProbs = [[[[[[u8; 3]; 6]; 6]; 2]; 2]; 4];

#[derive(Clone)]
pub struct Probs {
    pub coef: CoefProbs,
    pub skip: [u8; 3],
    /// By the largest size (1: 8x8), context.
    pub tx: [[[u8; 3]; 2]; 4],
    pub inter_mode: [[u8; 3]; 7],
    pub interp_filter: [[u8; 2]; 4],
    pub is_inter: [u8; 4],
    pub comp_mode: [u8; 5],
    pub single_ref: [[u8; 2]; 5],
    pub comp_ref: [u8; 5],
    pub y_mode: [[u8; 9]; 4],
    pub uv_mode: [[u8; 9]; 10],
    pub partition: [[u8; 3]; 16],
    pub mv_joint: [u8; 3],
    pub mv: [MvProbs; 2],
}

/// For one component of motion vectors.
#[derive(Clone, Copy)]
pub struct MvProbs {
    pub sign: u8,
    pub class: [u8; 10],
    pub class0: u8,
    pub bits: [u8; 10],
    pub class0_fr: [[u8; 3]; 2],
    pub fr: [u8; 3],
    pub class0_hp: u8,
    pub hp: u8,
}

impl Default for Probs {
    fn default() -> Probs {
        Probs {
            coef: DEFAULT_COEF_PROBS,
            skip: DEFAULT_SKIP_PROB,
            tx: DEFAULT_TX_PROBS,
            inter_mode: DEFAULT_INTER_MODE_PROBS,
            interp_filter: DEFAULT_INTERP_FILTER_PROBS,
            is_inter: DEFAULT_IS_INTER_PROB,
            comp_mode: DEFAULT_COMP_MODE_PROB,
            single_ref: DEFAULT_SINGLE_REF_PROB,
            comp_ref: DEFAULT_COMP_REF_PROB,
            y_mode: DEFAULT_Y_MODE_PROBS,
            uv_mode: DEFAULT_UV_MODE_PROBS,
            partition: DEFAULT_PARTITION_PROBS,
            mv_joint: DEFAULT_MV_JOINT_PROBS,
            mv: [0, 1].map(|i| MvProbs {
                sign: DEFAULT_MV_SIGN_PROB[i],
                class: DEFAULT_MV_CLASS_PROBS[i],
                class0: DEFAULT_MV_CLASS0_BIT_PROB[i],
                bits: DEFAULT_MV_BITS_PROB[i],
                class0_fr: DEFAULT_MV_CLASS0_FR_PROBS[i],
                fr: DEFAULT_MV_FR_PROBS[i],
                class0_hp: DEFAULT_MV_CLASS0_HP_PROB[i],
                hp: DEFAULT_MV_HP_PROB[i],
            }),
        }
    }
}

/// How often each value was coded, by the names of [`Probs`].
#[derive(Clone, Default)]
pub struct Counts {
    /// ZERO_TOKEN, ONE_TOKEN, larger.
    pub token: [[[[[[u32; 3]; 6]; 6]; 2]; 2]; 4],
    pub more_coefs: [[[[[[u32; 2]; 6]; 6]; 2]; 2]; 4],
    pub skip: [[u32; 2]; 3],
    pub tx: [[[u32; 4]; 2]; 4],
    pub inter_mode: [[u32; 4]; 7],
    pub interp_filter: [[u32; 3]; 4],
    pub is_inter: [[u32; 2]; 4],
    pub comp_mode: [[u32; 2]; 5],
    pub single_ref: [[[u32; 2]; 2]; 5],
    pub comp_ref: [[u32; 2]; 5],
    pub y_mode: [[u32; 10]; 4],
    pub uv_mode: [[u32; 10]; 10],
    pub partition: [[u32; 4]; 16],
    pub mv_joint: [u32; 4],
    pub mv: [MvCounts; 2],
}

#[derive(Clone, Copy, Default)]
pub struct MvCounts {
    pub sign: [u32; 2],
    pub class: [u32; 11],
    pub class0: [u32; 2],
    pub bits: [[u32; 2]; 10],
    pub class0_fr: [[u32; 4]; 2],
    pub fr: [u32; 4],
    pub class0_hp: [u32; 2],
    pub hp: [u32; 2],
}

/// Adds up counts of any shape.
trait Sum {
    fn sum(&mut self, o: &Self);
}
impl Sum for u32 {
    fn sum(&mut self, o: &u32) {
        *self += *o;
    }
}
impl<T: Sum, const N: usize> Sum for [T; N] {
    fn sum(&mut self, o: &[T; N]) {
        self.iter_mut().zip(o).for_each(|(a, b)| a.sum(b));
    }
}

impl Counts {
    pub fn add(&mut self, o: &Counts) {
        self.token.sum(&o.token);
        self.more_coefs.sum(&o.more_coefs);
        self.skip.sum(&o.skip);
        self.tx.sum(&o.tx);
        self.inter_mode.sum(&o.inter_mode);
        self.interp_filter.sum(&o.interp_filter);
        self.is_inter.sum(&o.is_inter);
        self.comp_mode.sum(&o.comp_mode);
        self.single_ref.sum(&o.single_ref);
        self.comp_ref.sum(&o.comp_ref);
        self.y_mode.sum(&o.y_mode);
        self.uv_mode.sum(&o.uv_mode);
        self.partition.sum(&o.partition);
        self.mv_joint.sum(&o.mv_joint);
        for (a, b) in self.mv.iter_mut().zip(&o.mv) {
            a.sign.sum(&b.sign);
            a.class.sum(&b.class);
            a.class0.sum(&b.class0);
            a.bits.sum(&b.bits);
            a.class0_fr.sum(&b.class0_fr);
            a.fr.sum(&b.fr);
            a.class0_hp.sum(&b.class0_hp);
            a.hp.sum(&b.hp);
        }
    }
}

/// 8.4.1
pub fn merge_prob(pre: u8, c: [u32; 2], sat: u32, max_factor: u32) -> u8 {
    let den = c[0] as u64 + c[1] as u64;
    if den == 0 {
        return pre;
    }
    let prob = ((c[0] as u64 * 256 + (den >> 1)) / den).clamp(1, 255) as u32;
    let factor = max_factor * (den.min(sat as u64) as u32) / sat;
    ((pre as u32 * (256 - factor) + prob * factor + 128) >> 8) as u8
}

/// 8.4.2
fn merge_probs(tree: &[i8], i: usize, probs: &mut [u8], counts: &[u32], sat: u32, factor: u32) -> u32 {
    let mut side = |s: i8| {
        if s <= 0 {
            counts[-s as usize]
        } else {
            merge_probs(tree, s as usize, probs, counts, sat, factor)
        }
    };
    let c = [side(tree[i]), side(tree[i + 1])];
    probs[i >> 1] = merge_prob(probs[i >> 1], c, sat, factor);
    c[0] + c[1]
}

fn adapt_tree(tree: &[i8], probs: &mut [u8], counts: &[u32]) {
    merge_probs(tree, 0, probs, counts, 20, 128);
}

fn adapt(p: &mut u8, counts: &[u32; 2]) {
    *p = merge_prob(*p, *counts, 20, 128);
}

impl Probs {
    /// 8.4.3, on the probabilities the frame started from.
    pub fn adapt_coefs(&mut self, c: &Counts, factor: u32) {
        for t in 0..4 {
            for i in 0..2 {
                for j in 0..2 {
                    for k in 0..6 {
                        for l in 0..if k == 0 { 3 } else { 6 } {
                            let p = &mut self.coef[t][i][j][k][l];
                            let [zero, one, more] = c.token[t][i][j][k][l];
                            p[2] = merge_prob(p[2], [one, more], 24, factor);
                            p[1] = merge_prob(p[1], [zero, one + more], 24, factor);
                            p[0] = merge_prob(p[0], c.more_coefs[t][i][j][k][l], 24, factor);
                        }
                    }
                }
            }
        }
    }

    /// 8.4.4
    pub fn adapt_others(&mut self, c: &Counts, switchable_filter: bool, tx_select: bool, high_precision: bool) {
        for i in 0..4 {
            adapt(&mut self.is_inter[i], &c.is_inter[i]);
        }
        for i in 0..5 {
            adapt(&mut self.comp_mode[i], &c.comp_mode[i]);
            adapt(&mut self.comp_ref[i], &c.comp_ref[i]);
            adapt(&mut self.single_ref[i][0], &c.single_ref[i][0]);
            adapt(&mut self.single_ref[i][1], &c.single_ref[i][1]);
        }
        for i in 0..7 {
            adapt_tree(&INTER_MODE_TREE, &mut self.inter_mode[i], &c.inter_mode[i]);
        }
        for i in 0..4 {
            adapt_tree(&INTRA_MODE_TREE, &mut self.y_mode[i], &c.y_mode[i]);
        }
        for i in 0..10 {
            adapt_tree(&INTRA_MODE_TREE, &mut self.uv_mode[i], &c.uv_mode[i]);
        }
        for i in 0..16 {
            adapt_tree(&PARTITION_TREE, &mut self.partition[i], &c.partition[i]);
        }
        for i in 0..3 {
            adapt(&mut self.skip[i], &c.skip[i]);
        }
        if switchable_filter {
            for i in 0..4 {
                adapt_tree(&INTERP_FILTER_TREE, &mut self.interp_filter[i], &c.interp_filter[i]);
            }
        }
        if tx_select {
            for t in 1..4 {
                for i in 0..2 {
                    adapt_tree(&TX_TREES[t], &mut self.tx[t][i], &c.tx[t][i]);
                }
            }
        }
        adapt_tree(&MV_JOINT_TREE, &mut self.mv_joint, &c.mv_joint);
        for (p, c) in self.mv.iter_mut().zip(&c.mv) {
            adapt(&mut p.sign, &c.sign);
            adapt_tree(&MV_CLASS_TREE, &mut p.class, &c.class);
            adapt(&mut p.class0, &c.class0);
            for j in 0..10 {
                adapt(&mut p.bits[j], &c.bits[j]);
            }
            for j in 0..2 {
                adapt_tree(&MV_FR_TREE, &mut p.class0_fr[j], &c.class0_fr[j]);
            }
            adapt_tree(&MV_FR_TREE, &mut p.fr, &c.fr);
            if high_precision {
                adapt(&mut p.class0_hp, &c.class0_hp);
                adapt(&mut p.hp, &c.hp);
            }
        }
    }
}

fn inv_recenter_nonneg(v: i32, m: i32) -> i32 {
    if v > 2 * m {
        v
    } else if v & 1 != 0 {
        m - ((v + 1) >> 1)
    } else {
        m + (v >> 1)
    }
}

/// 6.3.5
pub fn inv_remap_prob(delta: usize, prob: u8) -> u8 {
    let v = INV_MAP_TABLE[delta.min(254)] as i32;
    let m = prob as i32 - 1;
    let r = if m << 1 <= 255 { 1 + inv_recenter_nonneg(v, m) } else { 255 - inv_recenter_nonneg(v, 254 - m) };
    r.clamp(1, 255) as u8
}

/// 6.3.3
fn diff_update(d: &mut BoolDecoder, p: &mut u8) {
    if d.read(252) {
        let delta = if !d.read(128) {
            d.literal(4)
        } else if !d.read(128) {
            d.literal(4) + 16
        } else if !d.read(128) {
            d.literal(5) + 32
        } else {
            let v = d.literal(7);
            if v < 65 {
                v + 64
            } else {
                (v << 1) - 1 + d.literal(1)
            }
        };
        *p = inv_remap_prob(delta as usize, *p);
    }
}

fn mv_update(d: &mut BoolDecoder, p: &mut u8) {
    if d.read(252) {
        *p = (d.literal(7) << 1 | 1) as u8;
    }
}

/// How blocks refer to other pictures: with one reference, two, or either.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum ReferenceMode {
    #[default]
    Single,
    Compound,
    Select,
}

/// What the compressed header says apart from probabilities.
#[derive(Clone, Copy, Debug, Default)]
pub struct Modes {
    /// 0..=3: the largest transform; 4: chosen for every block.
    pub tx_mode: u8,
    pub reference: ReferenceMode,
}

/// What decides which parts the compressed header has.
pub struct CompressedInfo {
    pub lossless: bool,
    pub intra: bool,
    pub switchable_filter: bool,
    pub compound_allowed: bool,
    pub high_precision: bool,
}

impl Probs {
    /// The compressed header (6.3).
    pub fn read_updates(&mut self, d: &mut BoolDecoder, h: &CompressedInfo) -> Modes {
        let mut m = Modes::default();
        if !h.lossless {
            m.tx_mode = d.literal(2) as u8;
            if m.tx_mode == 3 {
                m.tx_mode += d.literal(1) as u8;
            }
        }
        if m.tx_mode == 4 {
            for t in 1..4 {
                for i in 0..2 {
                    self.tx[t][i][..t].iter_mut().for_each(|p| diff_update(d, p));
                }
            }
        }
        for t in 0..=m.tx_mode.min(3) as usize {
            if d.literal(1) == 1 {
                for bands in self.coef[t].iter_mut().flatten() {
                    for (k, band) in bands.iter_mut().enumerate() {
                        let n = if k == 0 { 3 } else { 6 };
                        band[..n].iter_mut().flatten().for_each(|p| diff_update(d, p));
                    }
                }
            }
        }
        self.skip.iter_mut().for_each(|p| diff_update(d, p));
        if h.intra {
            return m;
        }
        self.inter_mode.iter_mut().flatten().for_each(|p| diff_update(d, p));
        if h.switchable_filter {
            self.interp_filter.iter_mut().flatten().for_each(|p| diff_update(d, p));
        }
        self.is_inter.iter_mut().for_each(|p| diff_update(d, p));
        if h.compound_allowed && d.literal(1) == 1 {
            m.reference = if d.literal(1) == 1 { ReferenceMode::Select } else { ReferenceMode::Compound };
        }
        if m.reference == ReferenceMode::Select {
            self.comp_mode.iter_mut().for_each(|p| diff_update(d, p));
        }
        if m.reference != ReferenceMode::Compound {
            self.single_ref.iter_mut().flatten().for_each(|p| diff_update(d, p));
        }
        if m.reference != ReferenceMode::Single {
            self.comp_ref.iter_mut().for_each(|p| diff_update(d, p));
        }
        self.y_mode.iter_mut().flatten().for_each(|p| diff_update(d, p));
        self.partition.iter_mut().flatten().for_each(|p| diff_update(d, p));
        self.mv_joint.iter_mut().for_each(|p| mv_update(d, p));
        for p in &mut self.mv {
            mv_update(d, &mut p.sign);
            p.class.iter_mut().for_each(|p| mv_update(d, p));
            mv_update(d, &mut p.class0);
            p.bits.iter_mut().for_each(|p| mv_update(d, p));
        }
        for p in &mut self.mv {
            p.class0_fr.iter_mut().flatten().for_each(|p| mv_update(d, p));
            p.fr.iter_mut().for_each(|p| mv_update(d, p));
        }
        if h.high_precision {
            for p in &mut self.mv {
                mv_update(d, &mut p.class0_hp);
                mv_update(d, &mut p.hp);
            }
        }
        m
    }
}

/// The eight probabilities behind the third of a coefficient model, for every value of that (9.3.2).
pub static PARETO: [[u8; 8]; 256] = {
    let mut t = [[0; 8]; 256];
    let mut p = 1;
    while p < 256 {
        let x = (p - 1) / 2;
        let mut i = 0;
        while i < 8 {
            t[p][i] = if p & 1 == 1 {
                PARETO_TABLE[x][i]
            } else {
                ((PARETO_TABLE[x][i] as u16 + PARETO_TABLE[x + 1][i] as u16) >> 1) as u8
            };
            i += 1;
        }
        p += 1;
    }
    t
};
