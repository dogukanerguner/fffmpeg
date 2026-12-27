//! Motion estimation for one block: integer search (diamond, hexagon or uneven
//! multi-hexagon) followed by half and quarter sample refinement.
use crate::bits::se_len;
use crate::config::MeMethod;
use crate::frame::{ref_ptr, Recon, MV_MARGIN};
use crate::pixel;

/// One block to search for in one reference picture.
pub struct MeBlock<'a> {
    pub src: *const u8,
    pub ss: usize,
    pub r: &'a Recon,
    /// Position of the block in the picture, in samples.
    pub x: i32,
    pub y: i32,
    pub w: usize,
    pub h: usize,
    /// Motion vector predictor (quarter samples).
    pub mvp: [i16; 2],
    pub lambda: u32,
    /// SAD per sample above which the hexagon search is preceded by a wide one.
    pub wide: u32,
    /// The starting points are those of a good search of the whole macroblock: only
    /// look around the best of them.
    pub quick: bool,
    /// Take the half-sample step by SAD and only the quarter-sample one by SATD.
    pub hpel_sad: bool,
    /// Inclusive motion vector limits in quarter samples.
    pub lo: [i32; 2],
    pub hi: [i32; 2],
}

/// Motion vector limits (quarter samples) of a `w`x`h` block at (`x`, `y`) in a
/// `pw`x`ph` picture: the block stays within the padded reference and the vertical
/// component within `range_v` samples.
pub fn mv_limits(x: i32, y: i32, w: usize, h: usize, pw: usize, ph: usize, range_v: i32) -> ([i32; 2], [i32; 2]) {
    let m = MV_MARGIN + 16;
    let lo = [(-m - x).max(-2040) * 4, (-m - y).max(-range_v) * 4];
    let hi = [(pw as i32 + m - w as i32 - x).min(2040) * 4, (ph as i32 + m - h as i32 - y).min(range_v) * 4];
    (lo, hi)
}

static HEX: [(i32, i32); 6] = [(-2, 0), (-1, -2), (1, -2), (2, 0), (1, 2), (-1, 2)];
static SQUARE: [(i32, i32); 8] = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)];
static DIAMOND: [(i32, i32); 4] = [(0, -1), (-1, 0), (1, 0), (0, 1)];
/// The 16 points of the uneven multi-hexagon pattern (scaled by the ring number).
static UMH: [(i32, i32); 16] = [
    (-4, 2),
    (-4, 1),
    (-4, 0),
    (-4, -1),
    (-4, -2),
    (4, -2),
    (4, -1),
    (4, 0),
    (4, 1),
    (4, 2),
    (2, 3),
    (2, -3),
    (-2, 3),
    (-2, -3),
    (0, 4),
    (0, -4),
];

impl MeBlock<'_> {
    #[inline(always)]
    fn mv_cost(&self, mx: i32, my: i32) -> u32 {
        self.lambda * (se_len(mx - self.mvp[0] as i32) + se_len(my - self.mvp[1] as i32))
    }

    /// SAD at a whole-sample displacement plus the motion vector cost.
    #[inline(always)]
    fn cost_full(&self, fx: i32, fy: i32) -> u32 {
        let p = self.r.luma[0].at((self.x + fx) as isize, (self.y + fy) as isize);
        // SAFETY: the displacement is within the limits, so the block is inside the padded plane.
        let sad = unsafe { pixel::sad(self.src, self.ss, p, self.r.luma[0].stride, self.w, self.h) };
        sad + self.mv_cost(fx * 4, fy * 4)
    }

    /// Cost at a quarter-sample vector: SATD (or SAD) plus the motion vector cost.
    #[inline(always)]
    fn cost_sub(&self, mx: i32, my: i32, satd: bool, tmp: *mut u8) -> u32 {
        // SAFETY: the vector is within the limits; `tmp` holds a 16x16 block.
        let d = unsafe {
            let (p, ps) = ref_ptr(self.r, self.x * 4 + mx, self.y * 4 + my, self.w, self.h, tmp);
            if satd {
                pixel::satd(self.src, self.ss, p, ps, self.w, self.h)
            } else {
                pixel::sad(self.src, self.ss, p, ps, self.w, self.h)
            }
        };
        d + self.mv_cost(mx, my)
    }

    /// Search starting from the predictor and `cands` (quarter-sample vectors).
    /// Returns the best vector and its cost (SATD + motion vector bits * lambda).
    ///
    /// `tmp` must point to 256 writable bytes.
    pub fn search(&self, method: MeMethod, range: i32, cands: &[[i16; 2]], subme: u8, tmp: *mut u8) -> ([i16; 2], u32) {
        let flo = [(self.lo[0] + 3) >> 2, (self.lo[1] + 3) >> 2];
        let fhi = [self.hi[0] >> 2, self.hi[1] >> 2];
        let clampf = |v: [i16; 2]| -> (i32, i32) {
            (((v[0] as i32 + 2) >> 2).clamp(flo[0], fhi[0]), ((v[1] as i32 + 2) >> 2).clamp(flo[1], fhi[1]))
        };
        let inside = |x: i32, y: i32| x >= flo[0] && x <= fhi[0] && y >= flo[1] && y <= fhi[1];
        let (mut bx, mut by) = clampf(self.mvp);
        let mut bcost = self.cost_full(bx, by);
        // Neighbouring blocks mostly agree: every candidate is tried once.
        let mut tried = [(bx, by); 14];
        let mut n_tried = 1;
        for &c in cands {
            let (cx, cy) = clampf(c);
            if tried[..n_tried].contains(&(cx, cy)) {
                continue;
            }
            if n_tried < tried.len() {
                tried[n_tried] = (cx, cy);
                n_tried += 1;
            }
            let cost = self.cost_full(cx, cy);
            if cost < bcost {
                (bx, by, bcost) = (cx, cy, cost);
            }
        }
        macro_rules! try_pt {
            ($x:expr, $y:expr, $best:ident) => {{
                let (x, y) = ($x, $y);
                if inside(x, y) {
                    let cost = self.cost_full(x, y);
                    if cost < bcost {
                        bcost = cost;
                        $best = (x, y);
                    }
                }
            }};
        }
        let (method, range) = if self.quick { (MeMethod::Dia, 4) } else { (method, range) };
        match method {
            MeMethod::Dia => {
                let mut from = (bx, by);
                for _ in 0..range {
                    let mut best = (bx, by);
                    for &(dx, dy) in &DIAMOND {
                        // Not back to where the last step came from.
                        if (bx + dx, by + dy) != from {
                            try_pt!(bx + dx, by + dy, best);
                        }
                    }
                    if best == (bx, by) {
                        break;
                    }
                    from = (bx, by);
                    (bx, by) = best;
                }
            }
            MeMethod::Hex | MeMethod::Umh => {
                // Blocks that hardly any starting point predicts are worth a wide search.
                let wide = bcost > (self.w * self.h) as u32 * self.wide;
                if method == MeMethod::Umh || wide {
                    let mut best = (bx, by);
                    // Unsymmetrical cross.
                    let (cx, cy) = (bx, by);
                    let mut d = 1;
                    while d <= range {
                        try_pt!(cx + d, cy, best);
                        try_pt!(cx - d, cy, best);
                        if d <= range / 2 {
                            try_pt!(cx, cy + d, best);
                            try_pt!(cx, cy - d, best);
                        }
                        d += 2;
                    }
                    // 5x5 around the best so far.
                    let (cx, cy) = best;
                    for dy in -2..=2 {
                        for dx in -2..=2 {
                            if dx != 0 || dy != 0 {
                                try_pt!(cx + dx, cy + dy, best);
                            }
                        }
                    }
                    // Uneven multi-hexagon rings.
                    let (cx, cy) = best;
                    for ring in 1..=(range / 4).max(1) {
                        for &(dx, dy) in &UMH {
                            try_pt!(cx + dx * ring, cy + dy * ring, best);
                        }
                    }
                    (bx, by) = best;
                }
                for _ in 0..(range / 2).max(1) {
                    let mut best = (bx, by);
                    for &(dx, dy) in &HEX {
                        try_pt!(bx + dx, by + dy, best);
                    }
                    if best == (bx, by) {
                        break;
                    }
                    (bx, by) = best;
                }
                let mut best = (bx, by);
                for &(dx, dy) in &SQUARE {
                    try_pt!(bx + dx, by + dy, best);
                }
                (bx, by) = best;
            }
        }
        // ---- sub-sample refinement
        let (hpel_iters, qpel_iters, satd) = match subme {
            0 => (0, 0, false),
            1 => (1, 1, false),
            2 => (1, 1, true),
            3 => (2, 1, true),
            _ => (2, 2, true),
        };
        let (mut mx, mut my) = (bx * 4, by * 4);
        if hpel_iters == 0 {
            return ([mx as i16, my as i16], self.cost_sub(mx, my, true, tmp));
        }
        // (The SAD at the whole-sample vector is known.)
        let mut bcost = if satd && !self.hpel_sad { self.cost_sub(mx, my, true, tmp) } else { bcost };
        let hsad = satd && self.hpel_sad;
        if hsad {
            bcost = self.cost_sub(mx, my, false, tmp);
        }
        for (step, iters) in [(2, hpel_iters), (1, qpel_iters)] {
            let satd = satd && !(hsad && step == 2);
            if hsad && step == 1 {
                bcost = self.cost_sub(mx, my, true, tmp);
            }
            for _ in 0..iters {
                let mut best = (mx, my);
                for &(dx, dy) in &DIAMOND {
                    let (x, y) = (mx + dx * step, my + dy * step);
                    if x < self.lo[0] || x > self.hi[0] || y < self.lo[1] || y > self.hi[1] {
                        continue;
                    }
                    let cost = self.cost_sub(x, y, satd, tmp);
                    if cost < bcost {
                        bcost = cost;
                        best = (x, y);
                    }
                }
                if best == (mx, my) {
                    break;
                }
                (mx, my) = best;
            }
        }
        if !satd {
            bcost = self.cost_sub(mx, my, true, tmp);
        }
        ([mx as i16, my as i16], bcost)
    }
}
