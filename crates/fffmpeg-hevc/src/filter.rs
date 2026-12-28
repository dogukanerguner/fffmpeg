//! In-loop filters: deblocking (H.265 clause 8.7.2) and sample adaptive offset (8.7.3).
use crate::ctu::{chroma_qp, Info, Sao, MODE_INTRA};
use crate::pic::{Motion, Pixel, SliceRefs};
use crate::ps::{Layout, Pps, Sps};

#[rustfmt::skip]
const BETA: [u8; 52] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 22, 24, 26, 28,
    30, 32, 34, 36, 38, 40, 42, 44, 46, 48, 50, 52, 54, 56, 58, 60, 62, 64,
];
#[rustfmt::skip]
const TC: [u8; 54] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4,
    5, 5, 6, 6, 7, 8, 9, 10, 11, 13, 14, 16, 18, 20, 22, 24,
];

/// What the filters know of the picture.
pub struct Filter<'a> {
    pub sps: &'a Sps,
    pub pps: &'a Pps,
    pub layout: &'a Layout,
    pub info: &'a Info,
    pub motion: &'a [Motion],
    pub slices: &'a [SliceRefs],
}

impl Filter<'_> {
    pub fn run<P: Pixel>(&self, planes: &mut [Vec<P>; 3]) {
        for vertical in [true, false] {
            self.deblock(planes, vertical);
        }
        for c in 0..3 {
            if self.info.sao.iter().any(|s| s[c].kind != 0) {
                self.offset(&mut planes[c], c);
            }
        }
    }

    /// Is motion on both sides of an edge different enough to filter it?
    fn differs(&self, p: usize, q: usize) -> bool {
        let (a, b) = (&self.motion[p], &self.motion[q]);
        let refs = |m: &Motion, unit: usize| {
            let (x, y) = (unit % self.info.unit_w * 4, unit / self.info.unit_w * 4);
            let l = self.sps.log2_ctb;
            let s = &self.slices[self.info.header[(y >> l) * self.sps.ctb_w + (x >> l)] as usize].0;
            [0, 1].map(|l| (m.ref_idx[l] >= 0).then(|| s[l][m.ref_idx[l] as usize].0))
        };
        let far = |i: usize, j: usize| {
            let (u, v) = (a.mv[i], b.mv[j]);
            (u.x as i32 - v.x as i32).abs() >= 4 || (u.y as i32 - v.y as i32).abs() >= 4
        };
        let (ra, rb) = (refs(a, p), refs(b, q));
        match (ra, rb) {
            ([Some(a0), Some(a1)], [Some(b0), Some(b1)]) => {
                if !(a0 == b0 && a1 == b1 || a0 == b1 && a1 == b0) {
                    true
                } else if a0 != a1 {
                    if a0 == b0 {
                        far(0, 0) || far(1, 1)
                    } else {
                        far(0, 1) || far(1, 0)
                    }
                } else {
                    (far(0, 0) || far(1, 1)) && (far(0, 1) || far(1, 0))
                }
            }
            ([Some(_), Some(_)], _) | (_, [Some(_), Some(_)]) => true,
            _ => {
                let (i, j) = (ra[0].is_none() as usize, rb[0].is_none() as usize);
                ra[i] != rb[j] || far(i, j)
            }
        }
    }

    fn deblock<P: Pixel>(&self, planes: &mut [Vec<P>; 3], vertical: bool) {
        let (s, info) = (self.sps, self.info);
        let min = s.log2_min_cb;
        let edges = if vertical { &info.edge_v } else { &info.edge_h };
        let back = if vertical { 1 } else { info.unit_w };
        for (q, kind) in edges.iter().enumerate() {
            if *kind == 0 {
                continue;
            }
            let p = q - back;
            let cb = |u: usize| {
                let (x, y) = (u % info.unit_w * 4, u / info.unit_w * 4);
                (y >> min) * info.cb_w + (x >> min)
            };
            let (cp, cq) = (cb(p), cb(q));
            let strength = if info.mode[cp] == MODE_INTRA || info.mode[cq] == MODE_INTRA {
                2
            } else if *kind == 2 && (info.coded[p] || info.coded[q]) || self.differs(p, q) {
                1
            } else {
                continue;
            };
            let (x, y) = (q % info.unit_w * 4, q / info.unit_w * 4);
            let l = s.log2_ctb;
            let header = &info.headers[info.header[(y >> l) * s.ctb_w + (x >> l)] as usize];
            let qp = (info.qp[cp] as i32 + info.qp[cq] as i32 + 1) >> 1;
            let keep = (info.untouched[cp], info.untouched[cq]);
            let tc = |qp: i32, depth: u8| {
                let q = (qp + 2 * (strength - 1) + header.tc_offset).clamp(0, 53);
                (TC[q as usize] as i32) << (depth - 8)
            };
            let beta = (BETA[(qp + header.beta_offset).clamp(0, 51) as usize] as i32) << (s.bit_depth_luma - 8);
            let (across, along) = if vertical { (1, s.width) } else { (s.width, 1) };
            let max = (1 << s.bit_depth_luma) - 1;
            luma_edge(&mut planes[0], y * s.width + x, across, along, beta, tc(qp, s.bit_depth_luma), keep, max);
            if strength == 2 && (if vertical { x } else { y }) % 16 == 0 {
                let w = s.width / 2;
                let (across, along) = if vertical { (1, w) } else { (w, 1) };
                let max = (1 << s.bit_depth_chroma) - 1;
                for (c, offset) in [(1, self.pps.cb_qp_offset), (2, self.pps.cr_qp_offset)] {
                    let tc = tc(chroma_qp(qp + offset), s.bit_depth_chroma);
                    chroma_edge(&mut planes[c], y / 2 * w + x / 2, across, along, tc, keep, max);
                }
            }
        }
    }

    // ------------------------------------------------------------------ sample adaptive offset

    fn offset<P: Pixel>(&self, plane: &mut [P], c: usize) {
        let (s, info) = (self.sps, self.info);
        let sub = (c > 0) as u32;
        let (w, h) = (s.width >> sub, s.height >> sub);
        let log2 = s.log2_ctb - sub;
        let depth = if c == 0 { s.bit_depth_luma } else { s.bit_depth_chroma } as u32;
        let max = (1 << depth) - 1;
        let from = plane.to_vec();
        for ctb in 0..info.sao.len() {
            let sao: Sao = info.sao[ctb][c];
            let (cx, cy) = (ctb % s.ctb_w, ctb / s.ctb_w);
            let (x0, y0) = (cx << log2, cy << log2);
            let (x1, y1) = ((x0 + (1 << log2)).min(w), (y0 + (1 << log2)).min(h));
            let untouched = |x: usize, y: usize| {
                let m = s.log2_min_cb - sub;
                info.any_untouched && info.untouched[(y >> m) * info.cb_w + (x >> m)]
            };
            match sao.kind {
                1 => {
                    let mut table = [0i32; 32];
                    for (k, o) in sao.offset.iter().enumerate() {
                        table[(sao.class as usize + k) & 31] = *o as i32;
                    }
                    for y in y0..y1 {
                        for x in x0..x1 {
                            let v = from[y * w + x].get();
                            if !untouched(x, y) {
                                plane[y * w + x] = P::new((v + table[(v >> (depth - 5)) as usize & 31]).clamp(0, max));
                            }
                        }
                    }
                }
                2 => {
                    let (dx, dy) = [(-1isize, 0isize), (0, -1), (-1, -1), (1, -1)][sao.class as usize];
                    // may the samples of the coding tree blocks around be looked at?
                    let mut open = [[false; 3]; 3];
                    for (j, row) in open.iter_mut().enumerate() {
                        for (i, o) in row.iter_mut().enumerate() {
                            *o = self.open(ctb, i as isize - 1, j as isize - 1);
                        }
                    }
                    let side = |v: isize, lo: usize, hi: usize| {
                        if v < lo as isize {
                            0
                        } else {
                            1 + (v >= hi as isize) as usize
                        }
                    };
                    let offsets = [sao.offset[0], sao.offset[1], 0, sao.offset[2], sao.offset[3]];
                    for y in y0..y1 {
                        for x in x0..x1 {
                            let (xa, ya) = (x as isize + dx, y as isize + dy);
                            let (xb, yb) = (x as isize - dx, y as isize - dy);
                            if !open[side(ya, y0, y1)][side(xa, x0, x1)]
                                || !open[side(yb, y0, y1)][side(xb, x0, x1)]
                                || untouched(x, y)
                            {
                                continue;
                            }
                            let v = from[y * w + x].get();
                            let a = from[ya as usize * w + xa as usize].get();
                            let b = from[yb as usize * w + xb as usize].get();
                            let k = 2 + (v - a).signum() + (v - b).signum();
                            plane[y * w + x] = P::new((v + offsets[k as usize] as i32).clamp(0, max));
                        }
                    }
                }
                _ => {}
            }
        }
    }

    /// May the block at a distance be used for the edge offset of this one?
    fn open(&self, ctb: usize, dx: isize, dy: isize) -> bool {
        let (s, info) = (self.sps, self.info);
        let (x, y) = ((ctb % s.ctb_w) as isize + dx, (ctb / s.ctb_w) as isize + dy);
        if x < 0 || y < 0 || x >= s.ctb_w as isize || y >= s.ctb_h as isize {
            return false;
        }
        let n = y as usize * s.ctb_w + x as usize;
        if info.slice_addr[n] != info.slice_addr[ctb] {
            // the later of the two slices decides
            let later = if self.layout.rs_to_ts[n] > self.layout.rs_to_ts[ctb] { n } else { ctb };
            let header = info.headers.get(info.header[later] as usize);
            if !header.is_some_and(|h| h.loop_filter_across) {
                return false;
            }
        }
        self.pps.loop_filter_across_tiles || self.layout.tile_id[n] == self.layout.tile_id[ctb]
    }
}

/// Four samples along a luma edge; `at`: the first sample behind it.
#[allow(clippy::too_many_arguments)]
fn luma_edge<P: Pixel>(
    d: &mut [P],
    at: usize,
    across: usize,
    along: usize,
    beta: i32,
    tc: i32,
    keep: (bool, bool),
    max: i32,
) {
    let line = |d: &[P], k: usize| -> ([i32; 4], [i32; 4]) {
        let o = at + k * along;
        ([1, 2, 3, 4].map(|i| d[o - i * across].get()), [0, 1, 2, 3].map(|i| d[o + i * across].get()))
    };
    let bend = |v: &[i32; 4]| (v[2] - 2 * v[1] + v[0]).abs();
    let ((p0, q0), (p3, q3)) = (line(d, 0), line(d, 3));
    let (dp0, dq0, dp3, dq3) = (bend(&p0), bend(&q0), bend(&p3), bend(&q3));
    if dp0 + dq0 + dp3 + dq3 >= beta {
        return;
    }
    let flat = |p: &[i32; 4], q: &[i32; 4], dpq: i32| {
        2 * dpq < beta >> 2
            && (p[3] - p[0]).abs() + (q[0] - q[3]).abs() < beta >> 3
            && (p[0] - q[0]).abs() < (5 * tc + 1) >> 1
    };
    let strong = flat(&p0, &q0, dp0 + dq0) && flat(&p3, &q3, dp3 + dq3);
    let limit = (beta + (beta >> 1)) >> 3;
    let (more_p, more_q) = (dp0 + dp3 < limit, dq0 + dq3 < limit);
    for k in 0..4 {
        let (p, q) = line(d, k);
        let o = at + k * along;
        let (mut np, mut nq) = (p, q);
        if strong {
            let side = |a: &[i32; 4], b: &[i32; 4]| {
                let c = |v: i32, old: i32| v.clamp(old - 2 * tc, old + 2 * tc);
                [
                    c((a[2] + 2 * a[1] + 2 * a[0] + 2 * b[0] + b[1] + 4) >> 3, a[0]),
                    c((a[2] + a[1] + a[0] + b[0] + 2) >> 2, a[1]),
                    c((2 * a[3] + 3 * a[2] + a[1] + a[0] + b[0] + 4) >> 3, a[2]),
                    a[3],
                ]
            };
            (np, nq) = (side(&p, &q), side(&q, &p));
        } else {
            let delta = (9 * (q[0] - p[0]) - 3 * (q[1] - p[1]) + 8) >> 4;
            if delta.abs() >= tc * 10 {
                continue;
            }
            let delta = delta.clamp(-tc, tc);
            np[0] = (p[0] + delta).clamp(0, max);
            nq[0] = (q[0] - delta).clamp(0, max);
            let half = tc >> 1;
            if more_p {
                let v = ((((p[2] + p[0] + 1) >> 1) - p[1] + delta) >> 1).clamp(-half, half);
                np[1] = (p[1] + v).clamp(0, max);
            }
            if more_q {
                let v = ((((q[2] + q[0] + 1) >> 1) - q[1] - delta) >> 1).clamp(-half, half);
                nq[1] = (q[1] + v).clamp(0, max);
            }
        }
        for i in 0..3 {
            if !keep.0 {
                d[o - (i + 1) * across] = P::new(np[i]);
            }
            if !keep.1 {
                d[o + i * across] = P::new(nq[i]);
            }
        }
    }
}

/// Two samples along a chroma edge.
fn chroma_edge<P: Pixel>(d: &mut [P], at: usize, across: usize, along: usize, tc: i32, keep: (bool, bool), max: i32) {
    for k in 0..2 {
        let o = at + k * along;
        let [p1, p0, q0, q1] = [o - 2 * across, o - across, o, o + across].map(|i| d[i].get());
        let delta = ((((q0 - p0) << 2) + p1 - q1 + 4) >> 3).clamp(-tc, tc);
        if !keep.0 {
            d[o - across] = P::new((p0 + delta).clamp(0, max));
        }
        if !keep.1 {
            d[o] = P::new((q0 - delta).clamp(0, max));
        }
    }
}
