//! Frame headers (sections 6.2 and 6.3 of the specification), and which probabilities they change.
use crate::bits::{BitWriter, BoolEncoder};
use crate::cost::bit;
use fffmpeg_vp9::header::{tile_cols_range, FrameHeader, SEG_ALT_L, SEG_ALT_Q, SEG_REF};
use fffmpeg_vp9::probs::*;
use std::sync::LazyLock;

/// The uncompressed header. References have the size of the frame.
pub fn uncompressed(h: &FrameHeader, compressed: usize) -> Vec<u8> {
    let mut w = BitWriter::default();
    w.put(2, 2);
    w.put(h.profile as u32 & 1, 1);
    w.put(h.profile as u32 >> 1, 1);
    if h.profile == 3 {
        w.flag(false);
    }
    w.flag(false); // show_existing_frame
    w.flag(!h.key);
    w.flag(h.show);
    w.flag(h.error_resilient);
    let size = |w: &mut BitWriter| {
        w.put(h.width as u32 - 1, 16);
        w.put(h.height as u32 - 1, 16);
    };
    let render = |w: &mut BitWriter| {
        w.flag(h.render.is_some());
        if let Some((x, y)) = h.render {
            w.put(x as u32 - 1, 16);
            w.put(y as u32 - 1, 16);
        }
    };
    if h.key {
        w.put(0x498342, 24);
        let (space, full) = h.color.unwrap_or((0, false));
        if h.profile >= 2 {
            w.flag(h.format.bit_depth == 12);
        }
        w.put(space as u32, 3);
        w.flag(full);
        size(&mut w);
        render(&mut w);
    } else {
        if !h.show {
            w.flag(h.intra_only);
        }
        if !h.error_resilient {
            w.put(h.reset_context as u32, 2);
        }
        w.put(h.refresh as u32, 8);
        for i in 0..3 {
            w.put(h.ref_idx[i] as u32, 3);
            w.flag(h.sign_bias[i + 1]);
        }
        w.flag(true); // the size of the first reference
        render(&mut w);
        w.flag(h.high_precision);
        w.flag(h.filter == 4);
        if h.filter != 4 {
            w.put([1, 0, 2, 3][h.filter as usize], 2);
        }
    }
    if !h.error_resilient {
        w.flag(h.refresh_context);
        w.flag(h.parallel);
    }
    w.put(h.context as u32, 2);
    w.put(h.lf.level as u32, 6);
    w.put(h.lf.sharpness as u32, 3);
    w.flag(h.lf.delta_enabled);
    if h.lf.delta_enabled {
        w.flag(false); // (those that count without being said)
    }
    w.put(h.quant.base as u32, 8);
    for d in [h.quant.y_dc, h.quant.uv_dc, h.quant.uv_ac] {
        w.flag(d != 0);
        if d != 0 {
            w.signed(d as i32, 4);
        }
    }
    segmentation(&mut w, h);
    let (min, max) = tile_cols_range(h.mi_cols());
    for i in min..max {
        w.flag(h.tile_cols_log2 > i);
        if h.tile_cols_log2 <= i {
            break;
        }
    }
    w.flag(h.tile_rows_log2 > 0);
    if h.tile_rows_log2 > 0 {
        w.flag(h.tile_rows_log2 > 1);
    }
    w.put(compressed as u32, 16);
    w.bytes
}

fn segmentation(w: &mut BitWriter, h: &FrameHeader) {
    let s = &h.seg;
    w.flag(s.enabled);
    if !s.enabled {
        return;
    }
    w.flag(s.update_map);
    if s.update_map {
        let prob = |w: &mut BitWriter, p: u8| {
            w.flag(p != 255);
            if p != 255 {
                w.put(p as u32, 8);
            }
        };
        s.tree_probs.iter().for_each(|p| prob(w, *p));
        w.flag(s.temporal_update);
        if s.temporal_update {
            s.pred_probs.iter().for_each(|p| prob(w, *p));
        }
    }
    w.flag(true); // the features
    w.flag(s.absolute);
    for f in &s.features {
        for (j, f) in f.iter().enumerate() {
            w.flag(f.is_some());
            if let Some(v) = f {
                match j {
                    SEG_ALT_Q => w.signed(*v as i32, 8),
                    SEG_ALT_L => w.signed(*v as i32, 6),
                    SEG_REF => w.put(*v as u32, 2),
                    _ => {}
                }
            }
        }
    }
}

/// What to code to get from a probability (first index) to another; 255: impossible.
static DELTA: LazyLock<Box<[[u8; 256]]>> = LazyLock::new(|| {
    let mut t = vec![[255u8; 256]; 256];
    for old in 1..256 {
        // (the shorter codes win)
        for d in (0..254).rev() {
            t[old][inv_remap_prob(d, old as u8) as usize] = d as u8;
        }
    }
    t.into_boxed_slice()
});

fn delta_cost(d: u8) -> u32 {
    256 * match d {
        0..=15 => 5,
        16..=31 => 6,
        32..=63 => 8,
        64..=128 => 10,
        _ => 11,
    }
}

fn put_delta(e: &mut BoolEncoder, d: u8) {
    let d = d as u32;
    match d {
        0..=15 => {
            e.literal(0, 1);
            e.literal(d, 4);
        }
        16..=31 => {
            e.literal(2, 2);
            e.literal(d - 16, 4);
        }
        32..=63 => {
            e.literal(6, 3);
            e.literal(d - 32, 5);
        }
        64..=128 => {
            e.literal(7, 3);
            e.literal(d - 64, 7);
        }
        _ => {
            // v << 1, less one, and a bit
            let v = d + 1;
            e.literal(7, 3);
            e.literal(v >> 1, 7);
            e.literal(v & 1, 1);
        }
    }
}

/// Codes a better probability for something counted, if that pays.
fn update(e: &mut BoolEncoder, p: &mut u8, c: [u32; 2]) {
    let mut best = *p;
    if c != [0; 2] {
        let cost = |p: u8| c[0] as u64 * bit(p, false) as u64 + c[1] as u64 * bit(p, true) as u64;
        let mut least = cost(*p) + bit(252, false) as u64;
        let from = &DELTA[*p as usize];
        let all = c[0] as u64 + c[1] as u64;
        // those near what was counted
        let ideal = ((c[0] as u64 * 256 + all / 2) / all).clamp(1, 255) as i32;
        for q in (ideal - 16).max(1)..=(ideal + 16).min(255) {
            let d = from[q as usize];
            if d == 255 {
                continue;
            }
            let v = cost(q as u8) + (bit(252, true) + delta_cost(d)) as u64;
            if v < least {
                (least, best) = (v, q as u8);
            }
        }
    }
    e.put(252, best != *p);
    if best != *p {
        put_delta(e, DELTA[*p as usize][best as usize]);
        *p = best;
    }
}

fn mv_update(e: &mut BoolEncoder, p: &mut u8, c: [u32; 2]) {
    let mut best = *p;
    if c != [0; 2] {
        let cost = |p: u8| c[0] as u64 * bit(p, false) as u64 + c[1] as u64 * bit(p, true) as u64;
        let all = c[0] as u64 + c[1] as u64;
        let q = ((c[0] as u64 * 256 + all / 2) / all).clamp(1, 255) as u8 | 1;
        if cost(q) + (bit(252, true) + 7 * 256) as u64 <= cost(*p) + bit(252, false) as u64 {
            best = q;
        }
    }
    e.put(252, best != *p);
    if best != *p {
        e.literal(best as u32 >> 1, 7);
        *p = best;
    }
}

/// Goes through the nodes of a tree with how often each side was taken.
fn nodes(tree: &[i8], counts: &[u32], out: &mut [[u32; 2]]) {
    fn sum(tree: &[i8], at: usize, counts: &[u32], out: &mut [[u32; 2]]) -> u32 {
        let c = [0, 1].map(|b| {
            let n = tree[at + b];
            if n <= 0 {
                counts[-n as usize]
            } else {
                sum(tree, n as usize, counts, out)
            }
        });
        out[at >> 1] = c;
        c[0] + c[1]
    }
    sum(tree, 0, counts, out);
}

type Update = fn(&mut BoolEncoder, &mut u8, [u32; 2]);

fn tree(e: &mut BoolEncoder, t: &[i8], probs: &mut [u8], counts: &[u32], f: Update) {
    let mut c = [[0; 2]; 12];
    nodes(t, counts, &mut c);
    for (p, c) in probs.iter_mut().zip(c) {
        f(e, p, c);
    }
}

fn coefs(
    e: &mut BoolEncoder,
    p: &mut [[[[[u8; 3]; 6]; 6]; 2]; 2],
    token: &[[[[[u32; 3]; 6]; 6]; 2]; 2],
    more: &[[[[[u32; 2]; 6]; 6]; 2]; 2],
) {
    let bands = p.iter_mut().flatten().zip(token.iter().flatten().zip(more.iter().flatten()));
    for (p, (token, more)) in bands {
        for k in 0..6 {
            for l in 0..if k == 0 { 3 } else { 6 } {
                let ([zero, one, large], p) = (token[k][l], &mut p[k][l]);
                update(e, &mut p[0], more[k][l]);
                update(e, &mut p[1], [zero, one + large]);
                update(e, &mut p[2], [one, large]);
            }
        }
    }
}

/// The compressed header. `p` are the probabilities before and become those the frame is coded with.
pub fn compressed(p: &mut Probs, c: &Counts, m: &Modes, h: &CompressedInfo) -> Vec<u8> {
    let mut e = BoolEncoder::default();
    let e = &mut e;
    if !h.lossless {
        e.literal(m.tx_mode.min(3) as u32, 2);
        if m.tx_mode >= 3 {
            e.literal(m.tx_mode as u32 - 3, 1);
        }
    }
    if m.tx_mode == 4 {
        for t in 1..4 {
            for i in 0..2 {
                tree(e, &TX_TREES[t], &mut p.tx[t][i][..t], &c.tx[t][i], update);
            }
        }
    }
    for t in 0..=m.tx_mode.min(3) as usize {
        // tried on the side: a size may have nothing to say
        let mut q = p.coef[t];
        coefs(&mut BoolEncoder::default(), &mut q, &c.token[t], &c.more_coefs[t]);
        let any = q != p.coef[t];
        e.literal(any as u32, 1);
        if any {
            coefs(e, &mut p.coef[t], &c.token[t], &c.more_coefs[t]);
        }
    }
    for (p, c) in p.skip.iter_mut().zip(&c.skip) {
        update(e, p, *c);
    }
    if !h.intra {
        inter(e, p, c, m, h);
    }
    std::mem::take(e).finish()
}

fn inter(e: &mut BoolEncoder, p: &mut Probs, c: &Counts, m: &Modes, h: &CompressedInfo) {
    for (p, c) in p.inter_mode.iter_mut().zip(&c.inter_mode) {
        tree(e, &INTER_MODE_TREE, p, c, update);
    }
    if h.switchable_filter {
        for (p, c) in p.interp_filter.iter_mut().zip(&c.interp_filter) {
            tree(e, &INTERP_FILTER_TREE, p, c, update);
        }
    }
    for (p, c) in p.is_inter.iter_mut().zip(&c.is_inter) {
        update(e, p, *c);
    }
    if h.compound_allowed {
        e.literal((m.reference != ReferenceMode::Single) as u32, 1);
        if m.reference != ReferenceMode::Single {
            e.literal((m.reference == ReferenceMode::Select) as u32, 1);
        }
    }
    if m.reference == ReferenceMode::Select {
        for (p, c) in p.comp_mode.iter_mut().zip(&c.comp_mode) {
            update(e, p, *c);
        }
    }
    if m.reference != ReferenceMode::Compound {
        for (p, c) in p.single_ref.iter_mut().flatten().zip(c.single_ref.iter().flatten()) {
            update(e, p, *c);
        }
    }
    if m.reference != ReferenceMode::Single {
        for (p, c) in p.comp_ref.iter_mut().zip(&c.comp_ref) {
            update(e, p, *c);
        }
    }
    for (p, c) in p.y_mode.iter_mut().zip(&c.y_mode) {
        tree(e, &INTRA_MODE_TREE, p, c, update);
    }
    for (p, c) in p.partition.iter_mut().zip(&c.partition) {
        tree(e, &PARTITION_TREE, p, c, update);
    }
    tree(e, &MV_JOINT_TREE, &mut p.mv_joint, &c.mv_joint, mv_update);
    for (p, c) in p.mv.iter_mut().zip(&c.mv) {
        mv_update(e, &mut p.sign, c.sign);
        tree(e, &MV_CLASS_TREE, &mut p.class, &c.class, mv_update);
        mv_update(e, &mut p.class0, c.class0);
        for (p, c) in p.bits.iter_mut().zip(&c.bits) {
            mv_update(e, p, *c);
        }
    }
    for (p, c) in p.mv.iter_mut().zip(&c.mv) {
        for (p, c) in p.class0_fr.iter_mut().zip(&c.class0_fr) {
            tree(e, &MV_FR_TREE, p, c, mv_update);
        }
        tree(e, &MV_FR_TREE, &mut p.fr, &c.fr, mv_update);
    }
    if h.high_precision {
        for (p, c) in p.mv.iter_mut().zip(&c.mv) {
            mv_update(e, &mut p.class0_hp, c.class0_hp);
            mv_update(e, &mut p.hp, c.hp);
        }
    }
}
