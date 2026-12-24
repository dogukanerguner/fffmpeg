//! Palette → nearest-colour mapper: a bucketed k-d tree over the opaque palette entries
//! in OkLab space, fronted by an exact, lock-free, lazily allocated cache covering the
//! whole 24-bit RGB cube (4096 blocks of 4096 colours; only blocks that are touched
//! get allocated, so memory follows the colours actually present).
use super::oklab::Lab;
use std::sync::atomic::{AtomicU16, Ordering};
use std::sync::OnceLock;

type Block = Box<[AtomicU16]>;

const LEAF: usize = 6;

#[derive(Clone, Copy)]
struct Node {
    /// 0..=2 = split axis, 3 = leaf.
    axis: u8,
    split: f32,
    /// Internal: left / right child. Leaf: point range `a..b`.
    a: u32,
    b: u32,
}

pub struct PalMap {
    /// Palette entries as `0xAARRGGBB`.
    pub argb: [u32; 256],
    /// Index of the (first) transparent entry, if any.
    pub transparent: Option<u8>,
    lab: Lab,
    nodes: Vec<Node>,
    pts: Vec<[f32; 3]>,
    idx: Vec<u8>,
    /// `cache[r>>4, g>>4, b>>4][r&15, g&15, b&15]` = palette index + 1 (0 = not computed yet).
    cache: Vec<OnceLock<Block>>,
}

impl PalMap {
    /// Build from 256 `0xAARRGGBB` entries; entries with alpha below `alpha_threshold`
    /// are transparent and never chosen for opaque pixels.
    pub fn new(argb: [u32; 256], alpha_threshold: u32) -> PalMap {
        let lab = Lab::new();
        let mut transparent = None;
        let mut items: Vec<([f32; 3], u8)> = Vec::with_capacity(256);
        let mut seen: Vec<u32> = Vec::with_capacity(256);
        for (i, &c) in argb.iter().enumerate() {
            if (c >> 24) < alpha_threshold {
                if transparent.is_none() {
                    transparent = Some(i as u8);
                }
                continue;
            }
            let rgb = c & 0xff_ffff;
            if seen.contains(&rgb) {
                continue;
            }
            seen.push(rgb);
            items.push((lab.from_packed(rgb), i as u8));
        }
        let mut nodes = Vec::new();
        if !items.is_empty() {
            let n = items.len();
            build(&mut nodes, &mut items, 0, n);
        }
        let pts = items.iter().map(|i| i.0).collect();
        let idx = items.iter().map(|i| i.1).collect();
        let cache = (0..4096).map(|_| OnceLock::new()).collect();
        PalMap { argb, transparent, lab, nodes, pts, idx, cache }
    }

    /// Number of distinct opaque colours.
    #[cfg(test)]
    pub fn opaque_colors(&self) -> usize {
        self.pts.len()
    }

    /// Cached [`PalMap::nearest`] for a `0x00RRGGBB` colour. Safe to call from many threads.
    #[inline]
    pub fn lookup(&self, rgb: u32) -> u8 {
        let hi = ((rgb >> 12) & 0xf00 | (rgb >> 8) & 0xf0 | (rgb >> 4) & 0xf) as usize;
        let lo = ((rgb >> 8) & 0xf00 | (rgb >> 4) & 0xf0 | rgb & 0xf) as usize;
        let block = self.cache[hi].get_or_init(|| (0..4096).map(|_| AtomicU16::new(0)).collect());
        let slot = &block[lo];
        let v = slot.load(Ordering::Relaxed);
        if v != 0 {
            return (v - 1) as u8;
        }
        let i = self.nearest(rgb);
        slot.store(i as u16 + 1, Ordering::Relaxed);
        i
    }

    /// Index of the opaque palette entry closest to the colour (uncached).
    pub fn nearest(&self, rgb: u32) -> u8 {
        if self.nodes.is_empty() {
            return self.transparent.unwrap_or(0);
        }
        let q = self.lab.from_packed(rgb);
        let mut best = (f32::INFINITY, 0u8);
        self.search(0, &q, &mut best);
        best.1
    }

    fn search(&self, node: usize, q: &[f32; 3], best: &mut (f32, u8)) {
        let n = self.nodes[node];
        if n.axis == 3 {
            let (a, b) = (n.a as usize, n.b as usize);
            for (p, &i) in self.pts[a..b].iter().zip(&self.idx[a..b]) {
                let (d0, d1, d2) = (p[0] - q[0], p[1] - q[1], p[2] - q[2]);
                let d = d0 * d0 + d1 * d1 + d2 * d2;
                if d < best.0 {
                    *best = (d, i);
                }
            }
            return;
        }
        let delta = q[n.axis as usize] - n.split;
        let (near, far) = if delta < 0.0 { (n.a, n.b) } else { (n.b, n.a) };
        self.search(near as usize, q, best);
        if delta * delta < best.0 {
            self.search(far as usize, q, best);
        }
    }

    /// The palette as the 1024-byte `Pal8` plane (B, G, R, A per entry).
    pub fn pal_plane(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(1024);
        for c in self.argb {
            v.extend_from_slice(&[c as u8, (c >> 8) as u8, (c >> 16) as u8, (c >> 24) as u8]);
        }
        v
    }
}

fn build(nodes: &mut Vec<Node>, items: &mut [([f32; 3], u8)], start: usize, end: usize) -> u32 {
    let me = nodes.len();
    nodes.push(Node { axis: 3, split: 0.0, a: start as u32, b: end as u32 });
    let slice = &mut items[start..end];
    if slice.len() <= LEAF {
        return me as u32;
    }
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for (p, _) in slice.iter() {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    let axis = (0..3).max_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b]))).unwrap_or(0);
    slice.sort_unstable_by(|x, y| x.0[axis].total_cmp(&y.0[axis]));
    let mid = slice.len() / 2;
    let split = slice[mid].0[axis];
    let a = build(nodes, items, start, start + mid);
    let b = build(nodes, items, start + mid, end);
    nodes[me] = Node { axis: axis as u8, split, a, b };
    me as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tree_agrees_with_brute_force() {
        let mut pal = [0u32; 256];
        let mut s = 12345u32;
        for p in pal.iter_mut() {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            *p = 0xff00_0000 | (s >> 8);
        }
        pal[255] = 0x0000_ff00;
        let map = PalMap::new(pal, 128);
        assert_eq!(map.transparent, Some(255));
        let lab = Lab::new();
        for i in 0..20000u32 {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            let q = if i % 3 == 0 { pal[(s >> 24) as usize % 255] & 0xff_ffff } else { s >> 8 };
            let ql = lab.from_packed(q);
            let mut best = (f32::INFINITY, 0usize);
            for (j, &c) in pal.iter().enumerate().take(255) {
                let p = lab.from_packed(c & 0xff_ffff);
                let d = (p[0] - ql[0]).powi(2) + (p[1] - ql[1]).powi(2) + (p[2] - ql[2]).powi(2);
                if d < best.0 {
                    best = (d, j);
                }
            }
            let got = map.lookup(q) as usize;
            let pg = lab.from_packed(pal[got] & 0xff_ffff);
            let dg = (pg[0] - ql[0]).powi(2) + (pg[1] - ql[1]).powi(2) + (pg[2] - ql[2]).powi(2);
            assert!((dg - best.0).abs() <= 1e-9, "query {q:06x}: got {got} ({dg}) want {} ({})", best.1, best.0);
            assert_eq!(map.lookup(q) as usize, got);
            assert_eq!(map.nearest(q) as usize, got);
        }
    }

    #[test]
    fn degenerate_palettes() {
        let map = PalMap::new([0; 256], 128);
        assert_eq!(map.opaque_colors(), 0);
        assert_eq!(map.nearest(0x123456), 0);
        let map = PalMap::new([0xff10_2030; 256], 128);
        assert_eq!(map.opaque_colors(), 1);
        assert_eq!(map.nearest(0xffffff), 0);
        assert_eq!(map.pal_plane()[..4], [0x30, 0x20, 0x10, 0xff]);
    }
}
