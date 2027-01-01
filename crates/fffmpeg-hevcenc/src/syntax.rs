//! The syntax of slice data (H.265 clause 7.3.8), written once for the arithmetic coder and for the
//! counter that tells what things would cost.
use crate::cabac::*;
use crate::code::{Code, Cu, Grid, Info, Mv, Node, Part, Pu, NO_MERGE};

/// What the syntax depends on besides the blocks.
#[derive(Clone, Copy, Debug)]
pub struct Tools {
    /// The picture, in coded samples.
    pub width: usize,
    pub height: usize,
    pub log2_ctb: u32,
    pub log2_max_tb: u32,
    pub depth_inter: u32,
    pub depth_intra: u32,
    pub amp: bool,
    pub sign_hiding: bool,
    /// All units are without transforms and quantisers, and exact.
    pub lossless: bool,
    pub transform_skip: bool,
    pub strong_smoothing: bool,
    /// Levels come with quantisers, one for each square of `1 << log2_qg` samples.
    pub adaptive_qp: bool,
    pub log2_qg: u32,
    /// There is inter prediction, and that from two lists.
    pub inter: bool,
    pub b: bool,
    pub refs: [usize; 2],
    pub max_merge: usize,
    pub mvd_l1_zero: bool,
    /// `chroma_format_idc`
    pub format: u8,
    pub depth: u32,
    /// Offset adaption of luma, of chroma.
    pub sao: [bool; 2],
}

// ---------------------------------------------------------------------- levels

/// Orders of the positions of levels: diagonal, in rows, in columns.
pub struct Scans {
    /// The positions (y * 4 + x) in a block of 4x4.
    pub inside: [[u8; 16]; 3],
    /// Bits by position to bits in the order of the scan, for the lower and the upper eight.
    order: [[[u16; 256]; 2]; 3],
    /// The blocks of 4x4 of a transform block by its log2 - 2: (x, y).
    pub blocks: [[[(u8, u8); 64]; 4]; 3],
    /// Which context the significance of a level has: for blocks in larger ones by which neighbours
    /// have levels (right 1, below 2), and last for blocks of 4x4.
    pub significant: [[[u8; 16]; 5]; 3],
}

const fn scans() -> Scans {
    /// `ctxIdxMap`
    const SMALL: [u8; 16] = [0, 1, 4, 5, 2, 3, 4, 5, 6, 6, 8, 8, 7, 7, 8, 8];
    let mut s = Scans {
        inside: [[0; 16]; 3],
        order: [[[0; 256]; 2]; 3],
        blocks: [[[(0, 0); 64]; 4]; 3],
        significant: [[[0; 16]; 5]; 3],
    };
    let mut kind = 0;
    while kind < 3 {
        let mut log2 = 0;
        while log2 < 4 {
            let n = 1usize << log2;
            let mut i = 0;
            // (diagonals from the lower left to the upper right)
            let (mut d, mut y) = (0, 0);
            while i < n * n {
                let (bx, by) = match kind {
                    0 => (d - y, y),
                    1 => (i % n, i / n),
                    _ => (i / n, i % n),
                };
                s.blocks[kind][log2][i] = (bx as u8, by as u8);
                i += 1;
                if y == 0 || d - y + 1 == n {
                    d += 1;
                    y = if d < n { d } else { n - 1 };
                } else {
                    y -= 1;
                }
            }
            log2 += 1;
        }
        let mut k = 0;
        while k < 16 {
            let (x, y) = s.blocks[kind][2][k];
            s.inside[kind][k] = y * 4 + x;
            s.significant[kind][0][k] = if x + y == 0 { 2 } else { (x + y < 3) as u8 };
            s.significant[kind][1][k] = if y == 0 { 2 } else { (y == 1) as u8 };
            s.significant[kind][2][k] = if x == 0 { 2 } else { (x == 1) as u8 };
            s.significant[kind][3][k] = 2;
            s.significant[kind][4][k] = SMALL[(y * 4 + x) as usize];
            let mut bits = 0;
            while bits < 256 {
                let p = s.inside[kind][k] as usize;
                s.order[kind][p / 8][bits] |= ((bits >> (p % 8) & 1) as u16) << k;
                bits += 1;
            }
            k += 1;
        }
        kind += 1;
    }
    s
}

impl Scans {
    /// A bit by position in a block of 4x4 to one by number in the scan.
    #[inline(always)]
    pub fn ordered(&self, scan: usize, bits: u32) -> u32 {
        let t = &self.order[scan];
        (t[0][bits as usize & 255] | t[1][bits as usize >> 8 & 255]) as u32
    }
}

pub static SCANS: Scans = scans();

/// Which scan the levels of an intra block have (7.4.9.11); 0 for inter blocks.
#[inline(always)]
pub fn scan_of(mode: u8, log2: u32, chroma: bool) -> usize {
    if log2 > 3 || log2 == 3 && chroma {
        return 0;
    }
    match mode {
        6..=14 => 2,
        22..=30 => 1,
        _ => 0,
    }
}

/// [`scan_of`] for chroma, whose mode is the one predicted with.
#[inline(always)]
pub fn scan_of_chroma(mode: u8, log2: u32, format: u8) -> usize {
    scan_of(mode, log2, format != 3)
}

/// First context of the significance of levels in a block of 4x4, which comes as number `i` in its
/// transform block: [`Scans::significant`] is added.
#[inline(always)]
pub fn significance(log2: u32, chroma: bool, scan: usize, i: usize) -> usize {
    SIG_COEFF
        + if chroma {
            27 + match log2 {
                2 => 0,
                3 => 9,
                _ => 12,
            }
        } else {
            match log2 {
                2 => 0,
                3 => (if scan == 0 { 9 } else { 15 }) + if i > 0 { 3 } else { 0 },
                _ => 21 + if i > 0 { 3 } else { 0 },
            }
        }
}

/// The code of a last position: prefix, bits behind it, and how many.
#[inline(always)]
pub fn last_code(v: u32) -> (u32, u32, u32) {
    if v < 4 {
        return (v, 0, 0);
    }
    let top = 31 - v.leading_zeros();
    let bits = top - 1;
    (2 * top + (v >> bits & 1), v & ((1 << bits) - 1), bits)
}

/// First context and shift of the prefix of a last position.
#[inline(always)]
pub fn last_contexts(log2: u32, chroma: bool) -> (usize, u32) {
    if chroma {
        (15, log2 - 2)
    } else {
        ((3 * (log2 - 2) + ((log2 - 1) >> 2)) as usize, (log2 + 1) >> 2)
    }
}

/// `coeff_abs_level_remaining`: prefix of ones with a zero behind, then bits.
#[inline(always)]
fn remaining<C: Coder>(c: &mut C, v: u32, rice: u32) {
    if v < 4 << rice {
        let prefix = v >> rice;
        let n = prefix + 1 + rice;
        return c.bypass(n, ((1 << prefix) - 1) << (1 + rice) | v & ((1 << rice) - 1));
    }
    let v = v - (4 << rice);
    // (v + 2^(rice + 1)) has its top bit at rice + 1 + k, for a prefix of 4 + k
    let w = v + (2 << rice);
    let top = 31 - w.leading_zeros();
    let k = top - rice - 1;
    let prefix = 4 + k;
    c.bypass(prefix + 1, ((1 << prefix) - 1) << 1);
    c.bypass(top, w - (1 << top));
}

/// How many bins [`remaining`] takes.
#[inline(always)]
pub fn remaining_bins(v: u32, rice: u32) -> u32 {
    if v < 4 << rice {
        return (v >> rice) + 1 + rice;
    }
    let top = 31 - (v - (4 << rice) + (2 << rice)).leading_zeros();
    4 + 2 * top - rice
}

/// `residual_coding()` of a block of `1 << log2` that has at least one level. `plain`: it has no
/// transform. `hide`: signs are hidden.
pub fn residual<C: Coder>(
    c: &mut C,
    levels: &[i16],
    log2: u32,
    chroma: bool,
    scan: usize,
    plain: Option<bool>,
    hide: bool,
) {
    let n = 1usize << log2;
    let levels = &levels[..n * n];
    if let (Some(p), 2) = (plain, log2) {
        c.bin(TRANSFORM_SKIP + chroma as usize, p);
    }
    let blocks = &SCANS.blocks[scan][log2 as usize - 2];
    let inside = &SCANS.inside[scan];
    // the levels of the block, and in the order of the scan a bit for each that is not 0
    let gather = |i: usize| {
        let (x, y) = blocks[i];
        let at = y as usize * 4 * n + x as usize * 4;
        let (v, some) = crate::dsp::four_by_four(levels, at, n);
        (v, SCANS.ordered(scan, some))
    };
    let mut last = n * n / 16 - 1;
    let mut here = gather(last);
    while here.1 == 0 {
        debug_assert!(last > 0);
        last -= 1;
        here = gather(last);
    }
    let last_pos = 31 - here.1.leading_zeros();
    {
        let at = inside[last_pos as usize] as u32;
        let (mut x, mut y) = (blocks[last].0 as u32 * 4 + (at & 3), blocks[last].1 as u32 * 4 + (at >> 2));
        if scan == 2 {
            (x, y) = (y, x);
        }
        let (first, shift) = last_contexts(log2, chroma);
        let (x, y) = (last_code(x), last_code(y));
        for (base, (prefix, ..)) in [(LAST_X, x), (LAST_Y, y)] {
            for i in 0..prefix {
                c.bin(base + first + (i >> shift) as usize, true);
            }
            if prefix < 2 * log2 - 1 {
                c.bin(base + first + (prefix >> shift) as usize, false);
            }
        }
        for (_, v, bits) in [x, y] {
            if bits > 0 {
                c.bypass(bits, v);
            }
        }
    }
    let mut coded = [0u16; 9];
    let mut state = 1usize;
    for i in (0..=last).rev() {
        if i < last {
            here = gather(i);
        }
        let (v, mask) = &here;
        let (bx, by) = (blocks[i].0 as usize, blocks[i].1 as usize);
        let near = (coded[by] >> (bx + 1) & 1 | (coded[by + 1] >> bx & 1) << 1) as usize;
        let mut infer = false;
        if i < last && i > 0 {
            c.bin(CODED_SUB_BLOCK + (near != 0) as usize + 2 * chroma as usize, *mask != 0);
            if *mask == 0 {
                continue;
            }
            infer = *mask == 1;
        }
        coded[by] |= 1 << bx;
        let table = &SCANS.significant[scan][if log2 == 2 { 4 } else { near }];
        let base = significance(log2, chroma, scan, i);
        let from = if i == last { last_pos } else { 16 };
        for k in (1..from).rev() {
            c.bin(base + table[k as usize] as usize, mask >> k & 1 != 0);
        }
        if from > 0 && !infer {
            let at = if log2 > 2 && i == 0 { SIG_COEFF + 27 * chroma as usize } else { base + table[0] as usize };
            c.bin(at, mask & 1 != 0);
        }
        if *mask == 0 {
            continue;
        }
        let mut set = if i == 0 || chroma { 0 } else { 2 };
        if state == 0 {
            set += 1;
        }
        state = 1;
        let count = mask.count_ones();
        let (mut signs, mut left) = (0u32, *mask);
        // the first eight say whether they are greater than 1, the first of these whether than 2
        let mut first = None;
        let mut flagged = [0u32; 16];
        let mut k = 0;
        while left != 0 {
            let p = 31 - left.leading_zeros();
            left &= !(1 << p);
            let level = v[inside[p as usize] as usize];
            signs = signs << 1 | (level < 0) as u32;
            let a = level.unsigned_abs() as u32;
            flagged[k] = a;
            if k < 8 {
                c.bin(GREATER1 + set * 4 + 16 * chroma as usize + state, a > 1);
                if a > 1 {
                    state = 0;
                    if first.is_none() {
                        first = Some(k);
                    }
                } else if state > 0 && state < 3 {
                    state += 1;
                }
            }
            k += 1;
        }
        if let Some(f) = first {
            c.bin(GREATER2 + set + 4 * chroma as usize, flagged[f] > 2);
        }
        let hidden = hide && 31 - mask.leading_zeros() - mask.trailing_zeros() > 3;
        if hidden {
            debug_assert_eq!(flagged.iter().sum::<u32>() & 1, signs & 1);
            c.bypass(count - 1, signs >> 1);
        } else {
            c.bypass(count, signs);
        }
        if first.is_none() && count <= 8 {
            continue;
        }
        let mut rice = 0;
        for (k, a) in flagged.iter().enumerate().take(count as usize) {
            let base = match k {
                8.. => 1,
                _ if Some(k) == first => 3,
                // (before the first one, all are 1, and that is known)
                _ => 2,
            };
            if *a >= base {
                remaining(c, a - base, rice);
                if *a > 3 << rice {
                    rice = (rice + 1).min(4);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------- units

/// The quantiser of a group: what is predicted for it, and whether the difference was sent.
#[derive(Clone, Copy, Debug)]
pub struct Group {
    pub predicted: i32,
    pub sent: bool,
}

/// `cu_qp_delta_abs` and its sign.
pub fn qp_delta<C: Coder>(c: &mut C, v: i32) {
    let a = v.unsigned_abs();
    for i in 0..a.min(5) {
        c.bin(CU_QP_DELTA + (i > 0) as usize, true);
    }
    if a < 5 {
        c.bin(CU_QP_DELTA + (a > 0) as usize, false);
    } else {
        c.golomb(a - 5, 0);
    }
    if a > 0 {
        c.bypass(1, (v < 0) as u32);
    }
}

/// The difference between quantisers as it is sent: modulo their number.
pub fn wrap_qp(d: i32, depth: u32) -> i32 {
    let offset = 6 * (depth as i32 - 8);
    let all = 52 + offset;
    let low = 26 + offset / 2;
    (d + low).rem_euclid(all) - low
}

fn vector_difference<C: Coder>(c: &mut C, d: Mv) {
    let v = [d.x as i32, d.y as i32];
    for v in v {
        c.bin(MVD_GREATER0, v != 0);
    }
    for v in v {
        if v != 0 {
            c.bin(MVD_GREATER1, v.abs() > 1);
        }
    }
    for v in v {
        if v != 0 {
            if v.abs() > 1 {
                c.golomb(v.unsigned_abs() - 2, 1);
            }
            c.bypass(1, (v < 0) as u32);
        }
    }
}

/// How many bins without context [`vector_difference`] takes for a component, about; and those with.
#[inline(always)]
pub fn mvd_bins(v: i32) -> u32 {
    let a = v.unsigned_abs();
    match a {
        0 => 1,
        1 => 3,
        // (order 1: a - 2 + 2 has its top bit at k, for k - 1 ones, a zero and k bits)
        _ => 3 + 2 * (31 - a.leading_zeros()),
    }
}

pub fn merge_index<C: Coder>(c: &mut C, t: &Tools, i: u8) {
    if t.max_merge > 1 {
        c.bin(MERGE_IDX, i > 0);
        if i > 0 {
            let last = t.max_merge as u32 - 1;
            let i = i as u32;
            // (ones, and a zero unless it is the last)
            let n = if i < last { i } else { i - 1 };
            if n > 0 {
                c.bypass(n, if i < last { (1 << n) - 2 } else { (1 << n) - 1 });
            }
        }
    }
}

/// `prediction_unit()` of a unit that is not skipped, of `w` by `h` in a coding unit at `depth`.
pub fn prediction_unit<C: Coder>(c: &mut C, t: &Tools, pu: &Pu, w: usize, h: usize, depth: usize) {
    c.bin(MERGE_FLAG, pu.merge != NO_MERGE);
    if pu.merge != NO_MERGE {
        return merge_index(c, t, pu.merge);
    }
    let refs = pu.motion.refs;
    if t.b {
        let both = pu.motion.both();
        if w + h != 12 {
            c.bin(INTER_PRED_IDC + depth, both);
        }
        if !both {
            c.bin(INTER_PRED_IDC + 4, refs[1] >= 0);
        }
    }
    for l in 0..2 {
        if refs[l] < 0 {
            continue;
        }
        let (r, last) = (refs[l] as usize, t.refs[l] - 1);
        for i in 0..(r + 1).min(last) {
            if i < 2 {
                c.bin(REF_IDX + i, r > i);
            } else {
                c.bypass(1, (r > i) as u32);
            }
        }
        if !(l == 1 && t.mvd_l1_zero && refs[0] >= 0) {
            vector_difference(c, pu.mvd[l]);
        }
        c.bin(MVP_FLAG, pu.mvp[l] != 0);
    }
}

fn part_mode<C: Coder>(c: &mut C, t: &Tools, cu: &Cu) {
    if cu.intra {
        if cu.log2 == 3 {
            c.bin(PART_MODE, cu.part == Part::Whole);
        }
        return;
    }
    use Part::*;
    c.bin(PART_MODE, cu.part == Whole);
    if cu.part == Whole {
        return;
    }
    let rows = matches!(cu.part, Rows | RowsUp | RowsDown);
    c.bin(PART_MODE + 1, rows);
    // (blocks of 8x8 are not divided in four, nor have they quarters)
    if cu.log2 > 3 && t.amp {
        let halves = matches!(cu.part, Rows | Columns);
        c.bin(PART_MODE + 3, halves);
        if !halves {
            c.bypass(1, matches!(cu.part, RowsDown | ColumnsRight) as u32);
        }
    }
}

/// How the modes of an intra unit are sent.
pub fn intra_modes<C: Coder>(c: &mut C, t: &Tools, cu: &Cu) {
    let sent = &cu.sent[..if cu.part == Part::Quarters { 4 } else { 1 }];
    for s in sent {
        c.bin(PREV_INTRA_LUMA, *s < 3);
    }
    for s in sent {
        match *s {
            0 => c.bypass(1, 0),
            s @ 1..=2 => c.bypass(2, 1 + s as u32),
            s => c.bypass(5, s as u32 - 3),
        }
    }
    // (4:4:4 has one for each part: here they are all sent in the same way)
    for _ in 0..[0, 1, 1, sent.len()][t.format as usize] {
        chroma_mode(c, cu.chroma_sent);
    }
}

pub fn chroma_mode<C: Coder>(c: &mut C, sent: u8) {
    c.bin(INTRA_CHROMA, sent != 4);
    if sent != 4 {
        c.bypass(2, sent as u32);
    }
}

/// Where a walk through the nodes of a transform tree is.
pub struct Walk<'a> {
    pub nodes: &'a [Node],
    pub levels: &'a [i16],
}

/// The context of the flags of chroma at this depth.
#[inline(always)]
pub fn cbf_chroma(depth: u32) -> usize {
    if depth < 4 {
        CBF_CHROMA + depth as usize
    } else {
        CBF_CHROMA_DEEP
    }
}

/// Chroma of a block of luma that is not split: log2 of the side of its blocks, and how many there are of
/// each plane. None for the small ones whose chroma is that of their parent.
#[inline(always)]
pub fn chroma_blocks(format: u8, log2: u32) -> Option<(u32, usize)> {
    match format {
        1 if log2 > 2 => Some((log2 - 1, 1)),
        2 if log2 > 2 => Some((log2 - 1, 2)),
        3 => Some((log2, 1)),
        _ => None,
    }
}

/// The flags of a node before its contents: whether it is split, and where chroma has levels.
pub fn node_flags<C: Coder>(c: &mut C, t: &Tools, cu: &Cu, node: &Node, log2: u32, depth: u32, parent: u8) {
    let quarters = cu.intra && cu.part == Part::Quarters;
    let max_depth = if cu.intra { t.depth_intra + quarters as u32 } else { t.depth_inter };
    if log2 <= t.log2_max_tb && log2 > 2 && depth < max_depth && !(quarters && depth == 0) {
        c.bin(SPLIT_TRANSFORM + 5 - log2 as usize, node.split);
    }
    if log2 > 2 && t.format != 0 || t.format == 3 {
        let ctx = cbf_chroma(depth);
        for p in [2, 4] {
            if (parent | parent >> 2) & p != 0 {
                c.bin(ctx, node.cbf & p != 0);
                if t.format == 2 && (!node.split || log2 == 3) {
                    c.bin(ctx, node.cbf >> 2 & p != 0);
                }
            }
        }
    }
}

/// Must a transform block of this size be split, whatever is best?
pub fn must_split(t: &Tools, cu: &Cu, log2: u32, depth: u32) -> bool {
    let quarters = cu.intra && cu.part == Part::Quarters;
    log2 > t.log2_max_tb || depth == 0 && (quarters || t.depth_inter == 0 && !cu.intra && cu.part != Part::Whole)
}

pub fn may_split(t: &Tools, cu: &Cu, log2: u32, depth: u32) -> bool {
    let quarters = cu.intra && cu.part == Part::Quarters;
    log2 > 2 && depth < if cu.intra { t.depth_intra + quarters as u32 } else { t.depth_inter }
}

fn transform_tree<C: Coder>(
    c: &mut C,
    t: &Tools,
    cu: &Cu,
    walk: &mut Walk,
    log2: u32,
    depth: u32,
    index: usize,
    parent: &Node,
    qp: &mut Option<i32>,
) {
    let node = walk.nodes[0];
    walk.nodes = &walk.nodes[1..];
    node_flags(c, t, cu, &node, log2, depth, parent.cbf);
    if node.split {
        for i in 0..4 {
            transform_tree(c, t, cu, walk, log2 - 1, depth + 1, i, &node, qp);
        }
        return;
    }
    // (small blocks have the chroma of their parent, all four together)
    let chroma = if log2 == 2 && t.format != 3 { parent } else { &node };
    let any_chroma = chroma.cbf & 0x1e != 0;
    if cu.intra || depth != 0 || any_chroma {
        c.bin(CBF_LUMA + (depth == 0) as usize, node.cbf & 1 != 0);
    }
    if node.cbf & 1 != 0 || any_chroma {
        if let Some(d) = qp.take() {
            qp_delta(c, d);
        }
    }
    let part = if cu.part == Part::Quarters && depth == 1 { index } else { 0 };
    let plain = |n: &Node, p: u8| t.transform_skip.then_some(n.plain & p != 0);
    if node.cbf & 1 != 0 {
        let scan = if cu.intra { scan_of(cu.luma[part], log2, false) } else { 0 };
        residual(c, &walk.levels[node.at[0] as usize..], log2, false, scan, plain(&node, 1), t.sign_hiding);
    }
    if t.format == 0 || log2 == 2 && t.format != 3 && index != 3 {
        return;
    }
    let whole = if t.format == 3 { log2 } else { log2.max(3) };
    let (log2, _) = chroma_blocks(t.format, whole).expect("a block with chroma");
    let scan = if cu.intra { scan_of_chroma(cu.chroma[part], log2, t.format) } else { 0 };
    for p in [1, 3, 2, 4] {
        if chroma.cbf >> p & 1 != 0 {
            let levels = &walk.levels[chroma.at[p] as usize..];
            residual(c, levels, log2, true, scan, plain(chroma, 1 << p), t.sign_hiding);
        }
    }
}

/// The contexts that a unit has from its neighbours: how many of the two are split deeper than
/// `depth`, and how many are skipped.
#[inline(always)]
pub fn beside(info: &Info, x: usize, y: usize, depth: u32) -> (usize, usize) {
    let cells = &info.cells;
    let (x, y) = (x / 8, y / 8);
    let mut n = (0, 0);
    if x > 0 {
        let c = cells.at(x - 1, y);
        n = ((c.depth as u32 > depth) as usize, c.skip as usize);
    }
    if y > 0 {
        let c = cells.at(x, y - 1);
        n = (n.0 + (c.depth as u32 > depth) as usize, n.1 + c.skip as usize);
    }
    n
}

/// `coding_unit()`. `skipped`: how many neighbours are. `qp`: the difference of quantisers, if it has
/// not been sent for the group; taken when it is.
pub fn coding_unit<C: Coder>(c: &mut C, t: &Tools, cu: &Cu, walk: &mut Walk, skipped: usize, qp: &mut Option<i32>) {
    if t.lossless {
        c.bin(CU_BYPASS, true);
    }
    if t.inter {
        c.bin(CU_SKIP + skipped, cu.skip);
        if cu.skip {
            return merge_index(c, t, cu.pu[0].merge);
        }
        c.bin(PRED_MODE, cu.intra);
    }
    if !cu.intra || cu.log2 == 3 {
        part_mode(c, t, cu);
    }
    if cu.intra {
        intra_modes(c, t, cu);
    } else {
        let (units, count) = cu.part.units(cu.size());
        for (u, pu) in units.iter().zip(&cu.pu).take(count) {
            prediction_unit(c, t, pu, u.2, u.3, (t.log2_ctb - cu.log2 as u32) as usize);
        }
        if !(cu.part == Part::Whole && cu.pu[0].merge != NO_MERGE) {
            c.bin(RQT_ROOT_CBF, cu.coded);
        }
        if !cu.coded {
            return;
        }
    }
    let root = Node { cbf: if t.format != 0 { 6 } else { 0 }, ..Node::default() };
    transform_tree(c, t, cu, walk, cu.log2 as u32, 0, 0, &root, qp);
}

// ---------------------------------------------------------------------- tree blocks

/// Sample adaptive offset of a plane of a tree block.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sao {
    /// 0 none, 1 bands, 2 edges.
    pub kind: u8,
    /// The first band, or the direction.
    pub class: u8,
    /// By band, or by category with their signs.
    pub offset: [i8; 4],
}

/// Offsets go up to this.
pub fn sao_most(depth: u32) -> i32 {
    (1 << (depth.min(10) - 5)) - 1
}

/// The offsets of one plane. `c`: its number; Cr has the kind and the direction of Cb.
pub fn sao_plane<C: Coder>(c: &mut C, s: &Sao, plane: usize, depth: u32) {
    if plane < 2 {
        c.bin(SAO_TYPE, s.kind != 0);
        if s.kind != 0 {
            c.bypass(1, (s.kind == 2) as u32);
        }
    }
    if s.kind == 0 {
        return;
    }
    let most = sao_most(depth) as u32;
    for o in s.offset {
        let a = o.unsigned_abs() as u32;
        // (ones, and a zero if more were possible)
        let (n, v) = if a < most { (a + 1, (1u64 << (a + 1)) - 2) } else { (a, (1u64 << a) - 1) };
        c.bypass(n, v as u32);
    }
    if s.kind == 1 {
        for o in s.offset.into_iter().filter(|o| *o != 0) {
            c.bypass(1, (o < 0) as u32);
        }
        c.bypass(5, s.class as u32);
    } else if plane < 2 {
        c.bypass(2, s.class as u32);
    }
}

fn sao<C: Coder>(c: &mut C, t: &Tools, grid: &Grid<[Sao; 3]>, x: usize, y: usize) {
    let s = grid.at(x, y);
    if x > 0 {
        let same = grid.at(x - 1, y) == s;
        c.bin(SAO_MERGE, same);
        if same {
            return;
        }
    }
    if y > 0 {
        let same = grid.at(x, y - 1) == s;
        c.bin(SAO_MERGE, same);
        if same {
            return;
        }
    }
    for (i, s) in s.iter().enumerate().take(if t.format != 0 { 3 } else { 1 }) {
        if t.sao[(i > 0) as usize] {
            sao_plane(c, s, i, t.depth);
        }
    }
}

/// Goes through the units of a tree block in the order of the syntax.
pub struct Units<'a> {
    cus: &'a [Cu],
    nodes: &'a [Node],
    levels: &'a [i16],
}

impl<'a> Units<'a> {
    pub fn new(code: &'a Code) -> Units<'a> {
        Units { cus: &code.cus, nodes: &code.nodes, levels: &code.levels }
    }
}

impl<'a> Iterator for Units<'a> {
    type Item = (&'a Cu, Walk<'a>);
    fn next(&mut self) -> Option<Self::Item> {
        let (cu, cus) = self.cus.split_first()?;
        let (nodes, rest) = self.nodes.split_at(cu.nodes as usize);
        let (levels, more) = self.levels.split_at(cu.levels as usize);
        (self.cus, self.nodes, self.levels) = (cus, rest, more);
        Some((cu, Walk { nodes, levels }))
    }
}

/// Writes the tree block at (`x`, `y`) with all that is in it. `qps`: the differences that go with the
/// units, from [`settle_qp`].
pub fn tree_block<C: Coder>(
    c: &mut C,
    t: &Tools,
    info: &Info,
    offsets: &Grid<[Sao; 3]>,
    code: &Code,
    qps: &[i8],
    x: usize,
    y: usize,
) {
    if t.sao[0] || t.sao[1] {
        sao(c, t, offsets, x >> t.log2_ctb, y >> t.log2_ctb);
    }
    let mut units = Units::new(code).zip(qps);
    quadtree(c, t, info, &mut units.by_ref().peekable(), x, y, t.log2_ctb, &mut None);
}

type Zipped<'a, 'b> = std::iter::Zip<Units<'a>, std::slice::Iter<'b, i8>>;

fn quadtree<C: Coder>(
    c: &mut C,
    t: &Tools,
    info: &Info,
    units: &mut std::iter::Peekable<&mut Zipped>,
    x: usize,
    y: usize,
    log2: u32,
    sent: &mut Option<()>,
) {
    let Some(((cu, _), _)) = units.peek() else { return };
    let split = (cu.log2 as u32) < log2;
    let depth = t.log2_ctb - log2;
    let (deeper, skipped) = beside(info, x, y, depth);
    let n = 1 << log2;
    if log2 > 3 && x + n <= t.width && y + n <= t.height {
        c.bin(SPLIT_CU + deeper, split);
    }
    if t.adaptive_qp && log2 >= t.log2_qg {
        *sent = Some(());
    }
    if split {
        let h = n / 2;
        for (dx, dy) in [(0, 0), (h, 0), (0, h), (h, h)] {
            if x + dx < t.width && y + dy < t.height {
                quadtree(c, t, info, units, x + dx, y + dy, log2 - 1, sent);
            }
        }
        return;
    }
    let ((cu, mut walk), qp) = units.next().expect("a unit");
    let mut delta = sent.map(|_| *qp as i32);
    coding_unit(c, t, cu, &mut walk, skipped, &mut delta);
    *sent = delta.map(|_| ());
}

/// Finds out the quantisers that the decoder has for the units of a tree block (8.6.1): those without
/// levels have the predicted one. Writes them into the grid, and the differences that are sent to
/// `deltas`. `last`: the quantiser of the last unit before it in coding order.
pub fn settle_qp(t: &Tools, info: &Info, code: &Code, last: &mut i32, deltas: &mut Vec<i8>) {
    deltas.clear();
    if !t.adaptive_qp {
        // (the grid has that of the slice everywhere)
        return deltas.resize(code.cus.len(), 0);
    }
    let ctb = (1usize << t.log2_ctb) - 1;
    let size = 1usize << t.log2_qg;
    let mut group = (usize::MAX, usize::MAX);
    let (mut predicted, mut sent) = (0, false);
    for cu in &code.cus {
        let (x, y) = (cu.x as usize, cu.y as usize);
        let g = (x & !(size - 1), y & !(size - 1));
        if g != group {
            group = g;
            let left = if g.0 & ctb != 0 { info.qps.at(g.0 / 8 - 1, g.1 / 8) as i32 } else { *last };
            let up = if g.1 & ctb != 0 { info.qps.at(g.0 / 8, g.1 / 8 - 1) as i32 } else { *last };
            (predicted, sent) = ((left + up + 1) >> 1, false);
        }
        let mut delta = 0;
        if cu.coded && !sent {
            delta = wrap_qp(cu.qp as i32 - predicted, t.depth);
            (sent, predicted) = (true, cu.qp as i32);
        }
        deltas.push(delta as i8);
        *last = predicted;
        let n = cu.size() / 8;
        info.qps.paint(x / 8, y / 8, n, n, predicted as i8);
    }
}
