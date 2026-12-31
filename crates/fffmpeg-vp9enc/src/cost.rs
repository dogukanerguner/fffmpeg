//! What symbols cost, in 1/256 bits.
use fffmpeg_vp9::probs::*;
use fffmpeg_vp9::tables::{KF_PARTITION_PROBS, KF_UV_MODE_PROBS, KF_Y_MODE_PROBS};

/// -log2(p / 256) * 256
static BIT: [u16; 257] = {
    let mut t = [0u16; 257];
    let mut p = 1;
    while p <= 256 {
        // the logarithm bit by bit, by squaring a number in 1..2 with 30 bits behind the point
        let mut e = 0;
        while p >> (e + 1) != 0 {
            e += 1;
        }
        let mut x = (p as u64) << (30 - e);
        let mut log = 0u32;
        let mut i = 0;
        while i < 12 {
            x = (x * x) >> 30;
            log <<= 1;
            if x >= 2 << 30 {
                x >>= 1;
                log |= 1;
            }
            i += 1;
        }
        let v = ((e as u32) << 12) + log;
        t[p as usize] = (((8 << 12) - v + 8) >> 4) as u16;
        p += 1;
    }
    t[0] = 2048;
    t
};

/// Of a boolean that is false with probability `p` / 256.
#[inline(always)]
pub fn bit(p: u8, b: bool) -> u32 {
    BIT[if b { 256 - p as usize } else { p as usize }] as u32
}

/// Of all values of a tree.
pub fn tree<const N: usize>(tree: &[i8], probs: &[u8]) -> [u16; N] {
    let mut out = [0; N];
    walk(tree, probs, 0, 0, &mut out);
    out
}

fn walk(tree: &[i8], probs: &[u8], at: usize, cost: u32, out: &mut [u16]) {
    for b in [false, true] {
        let c = cost + bit(probs[at >> 1], b);
        let next = tree[at + b as usize];
        if next <= 0 {
            out[-next as usize] = c.min(u16::MAX as u32) as u16;
        } else {
            walk(tree, probs, next as usize, c, out);
        }
    }
}

pub const TOKENS: usize = 12;
/// Index of the end of a block among the tokens.
pub const END: usize = 11;

/// Token of a magnitude (0..=10: zero, one, two, three, four, categories 1 to 6).
#[inline(always)]
pub fn token(v: u32) -> usize {
    TOKEN[v.min(67) as usize] as usize
}

static TOKEN: [u8; 68] = {
    let mut t = [0; 68];
    let mut v = 0;
    while v < 68 {
        t[v] = match v {
            0..=4 => v as u8,
            5..=6 => 5,
            7..=10 => 6,
            11..=18 => 7,
            19..=34 => 8,
            35..=66 => 9,
            _ => 10,
        };
        v += 1;
    }
    t
};

/// How a token raises the context of those behind it.
pub static ENERGY: [u8; 11] = [0, 1, 2, 3, 3, 4, 4, 5, 5, 5, 5];

pub static CAT: [&[u8]; 5] =
    [&[159], &[165, 145], &[173, 148, 140], &[176, 155, 140, 135], &[180, 157, 141, 134, 130]];
pub static CAT6: [u8; 18] =
    [255, 255, 255, 255, 254, 254, 254, 252, 249, 243, 230, 196, 177, 153, 140, 133, 130, 129];
pub static CAT_BASE: [u32; 6] = [5, 7, 11, 19, 35, 67];

fn extra(probs: &[u8], v: u32) -> u32 {
    let n = probs.len();
    probs.iter().enumerate().map(|(i, p)| bit(*p, v >> (n - 1 - i) & 1 == 1)).sum()
}

/// Of what follows a token: the rest of the magnitude and the sign.
pub struct Levels {
    small: [u16; 1024],
    bit_depth: usize,
}

impl Levels {
    pub fn new(bit_depth: u8) -> Levels {
        let mut l = Levels { small: [0; 1024], bit_depth: bit_depth as usize };
        for v in 1..1024 {
            l.small[v as usize] = l.slow(v) as u16;
        }
        l
    }
    fn slow(&self, v: u32) -> u32 {
        256 + match token(v) {
            t @ 5..=9 => extra(CAT[t - 5], v - CAT_BASE[t - 5]),
            10 => extra(&CAT6[12 - self.bit_depth..], v - 67),
            _ => 0,
        }
    }
    #[inline(always)]
    pub fn of(&self, v: u32) -> u32 {
        if v < 1024 {
            self.small[v as usize] as u32
        } else {
            self.slow(v)
        }
    }
}

/// By whether the end can come here (it cannot behind a zero), token.
pub type CoefCosts = [[u16; TOKENS]; 2];
/// By band, context.
pub type TxCosts = [[CoefCosts; 6]; 6];

/// Costs with the probabilities of a frame.
pub struct Costs {
    /// By transform size, luma or chroma, intra or inter.
    pub coef: Box<[[[TxCosts; 2]; 2]; 4]>,
    pub levels: Levels,
    pub skip: [[u16; 2]; 3],
    pub tx: [[[u16; 4]; 2]; 4],
    /// By context, mode - NEARESTMV.
    pub inter_mode: [[u16; 4]; 7],
    pub filter: [[u16; 3]; 4],
    pub is_inter: [[u16; 2]; 4],
    pub comp_mode: [[u16; 2]; 5],
    pub single_ref: [[[u16; 2]; 2]; 5],
    pub comp_ref: [[u16; 2]; 5],
    /// By size group.
    pub y_mode: [[u16; 10]; 4],
    pub uv_mode: [[u16; 10]; 10],
    /// By the modes above and to the left, on pictures without references.
    pub kf_y_mode: Box<[[[u16; 10]; 10]; 10]>,
    pub partition: [[u16; 4]; 16],
    pub mv: MvCosts,
}

/// Motion vector differences reach this far each way in the tables, in eighths.
const MV_MAX: usize = 1 << 11;

pub struct MvCosts {
    pub joint: [u16; 4],
    /// By component, precision (1: eighths), magnitude.
    parts: [[Vec<u16>; 2]; 2],
    sign: [[u16; 2]; 2],
}

impl MvCosts {
    fn new(p: &Probs) -> MvCosts {
        let mut c = MvCosts {
            joint: tree(&MV_JOINT_TREE, &p.mv_joint),
            parts: [0, 1].map(|_| [0, 1].map(|_| vec![0; MV_MAX + 1])),
            sign: [[0; 2]; 2],
        };
        for i in 0..2 {
            let q = &p.mv[i];
            c.sign[i] = [bit(q.sign, false) as u16, bit(q.sign, true) as u16];
            let class: [u16; 11] = tree(&MV_CLASS_TREE, &q.class);
            let class0_fr: [[u16; 4]; 2] = [0, 1].map(|j| tree(&MV_FR_TREE, &q.class0_fr[j]));
            let fr: [u16; 4] = tree(&MV_FR_TREE, &q.fr);
            for v in 1..=MV_MAX {
                let (k, d) = mv_class(v as u32 - 1);
                let (int, f, h) = (d >> 3, (d >> 1 & 3) as usize, d & 1 == 1);
                let base = class[k] as u32;
                let (rest, hp) = if k == 0 {
                    (bit(q.class0, int == 1) + class0_fr[int as usize & 1][f] as u32, bit(q.class0_hp, h))
                } else {
                    let bits = (0..k).map(|b| bit(q.bits[b], int >> b & 1 == 1)).sum::<u32>();
                    (bits + fr[f] as u32, bit(q.hp, h))
                };
                c.parts[i][0][v] = (base + rest) as u16;
                c.parts[i][1][v] = (base + rest + hp) as u16;
            }
        }
        c
    }

    /// Of a difference; `eighths`: whether the last bit is coded.
    #[inline]
    pub fn of(&self, row: i32, col: i32, eighths: bool) -> u32 {
        let one = |i: usize, v: i32| {
            let m = v.unsigned_abs() as usize;
            if m == 0 {
                return 0;
            }
            // (far ones: a few more bits)
            let far = if m > MV_MAX { 512 } else { 0 };
            self.parts[i][eighths as usize][m.min(MV_MAX)] as u32 + self.sign[i][(v < 0) as usize] as u32 + far
        };
        self.joint[(row != 0) as usize * 2 + (col != 0) as usize] as u32 + one(0, row) + one(1, col)
    }
}

/// Class and offset of a magnitude less one.
#[inline]
pub fn mv_class(z: u32) -> (usize, u32) {
    if z < 16 {
        return (0, z);
    }
    let k = (31 - z.leading_zeros() - 3) as usize;
    (k, z - (2 << (k + 2)))
}

impl Costs {
    pub fn new(p: &Probs, intra: bool, bit_depth: u8) -> Costs {
        let b = |p: u8| [bit(p, false) as u16, bit(p, true) as u16];
        let mut coef: Box<[[[TxCosts; 2]; 2]; 4]> =
            vec![[[[[[[0u16; TOKENS]; 2]; 6]; 6]; 2]; 2]; 4].into_boxed_slice().try_into().ok().unwrap();
        let to = coef.iter_mut().flatten().flatten().flatten().flatten();
        for (to, p) in to.zip(p.coef.iter().flatten().flatten().flatten().flatten()) {
            // (the first band has three contexts only)
            if p[0] == 0 {
                continue;
            }
            let t = &PARETO[p[2] as usize];
            let more = bit(p[1], true);
            let large = more + bit(p[2], true);
            let low = large + bit(t[0], false);
            let high = large + bit(t[0], true);
            let (middle, top) = (high + bit(t[3], false), high + bit(t[3], true));
            let c = [
                bit(p[1], false),
                more + bit(p[2], false),
                low + bit(t[1], false),
                low + bit(t[1], true) + bit(t[2], false),
                low + bit(t[1], true) + bit(t[2], true),
                middle + bit(t[4], false),
                middle + bit(t[4], true),
                top + bit(t[5], false) + bit(t[6], false),
                top + bit(t[5], false) + bit(t[6], true),
                top + bit(t[5], true) + bit(t[7], false),
                top + bit(t[5], true) + bit(t[7], true),
            ];
            for (i, c) in c.into_iter().enumerate() {
                to[0][i] = c as u16;
                to[1][i] = (c + bit(p[0], true)) as u16;
            }
            to[1][END] = bit(p[0], false) as u16;
        }
        let kf: Vec<[[u16; 10]; 10]> =
            KF_Y_MODE_PROBS.iter().map(|a| std::array::from_fn(|l| tree(&INTRA_MODE_TREE, &a[l]))).collect();
        Costs {
            coef,
            levels: Levels::new(bit_depth),
            skip: p.skip.map(b),
            tx: std::array::from_fn(|t| p.tx[t].map(|q| if t > 0 { tree(&TX_TREES[t], &q) } else { [0; 4] })),
            inter_mode: p.inter_mode.map(|p| tree(&INTER_MODE_TREE, &p)),
            filter: p.interp_filter.map(|p| tree(&INTERP_FILTER_TREE, &p)),
            is_inter: p.is_inter.map(b),
            comp_mode: p.comp_mode.map(b),
            single_ref: p.single_ref.map(|p| p.map(b)),
            comp_ref: p.comp_ref.map(b),
            y_mode: p.y_mode.map(|p| tree(&INTRA_MODE_TREE, &p)),
            uv_mode: std::array::from_fn(|i| {
                tree(&INTRA_MODE_TREE, if intra { &KF_UV_MODE_PROBS[i] } else { &p.uv_mode[i] })
            }),
            kf_y_mode: kf.into_boxed_slice().try_into().ok().unwrap(),
            partition: std::array::from_fn(|i| {
                tree(&PARTITION_TREE, if intra { &KF_PARTITION_PROBS[i] } else { &p.partition[i] })
            }),
            mv: MvCosts::new(p),
        }
    }
}
