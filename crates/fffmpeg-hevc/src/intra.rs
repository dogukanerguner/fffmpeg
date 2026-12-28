//! Intra prediction from the neighbouring samples (H.265 clause 8.4.4.2).

const ANGLE: [i32; 35] = [
    0, 0, 32, 26, 21, 17, 13, 9, 5, 2, 0, -2, -5, -9, -13, -17, -21, -26, -32, -26, -21, -17, -13, -9, -5, -2, 0, 2, 5,
    9, 13, 17, 21, 26, 32,
];
const INVERSE_ANGLE: [i32; 15] =
    [-4096, -1638, -910, -630, -482, -390, -315, -256, -315, -390, -482, -630, -910, -1638, -4096];

/// Neighbouring samples around a block of n: `[0]` is the corner, `[1..=2n]` those along it.
pub struct Edges {
    pub left: [u16; 129],
    pub top: [u16; 129],
}

impl Edges {
    /// The filtering of neighbouring samples (8.4.4.2.3), where the mode asks for it.
    pub fn smooth(&mut self, log2: u32, mode: u8, strong: bool, bit_depth: u32) {
        let n = 1usize << log2;
        let m = mode as i32;
        let distance = (m - 26).abs().min((m - 10).abs());
        if mode == 1 || log2 == 2 || distance <= [7, 1, 0][log2 as usize - 3] {
            return;
        }
        let (l, t) = (&mut self.left, &mut self.top);
        let flat = |e: &[u16; 129]| (e[0] as i32 + e[2 * n] as i32 - 2 * e[n] as i32).abs() < 1 << (bit_depth - 5);
        if strong && log2 == 5 && flat(l) && flat(t) {
            for e in [l, t] {
                let (a, b) = (e[0] as u32, e[64] as u32);
                for i in 1..64 {
                    e[i] = (((64 - i as u32) * a + i as u32 * b + 32) >> 6) as u16;
                }
            }
            return;
        }
        let corner = (l[1] as u32 + 2 * l[0] as u32 + t[1] as u32 + 2) >> 2;
        for e in [l, t] {
            let mut before = e[0] as u32;
            for i in 1..2 * n {
                let this = e[i] as u32;
                e[i] = ((before + 2 * this + e[i + 1] as u32 + 2) >> 2) as u16;
                before = this;
            }
            e[0] = corner as u16;
        }
    }

    /// Predict a block; `out(x, y, value)`. `edge`: the boundary smoothing of DC, horizontal
    /// and vertical prediction applies (luma below 32x32).
    pub fn predict(&self, log2: u32, mode: u8, edge: bool, bit_depth: u32, mut out: impl FnMut(usize, usize, u16)) {
        let n = 1usize << log2;
        let (l, t) = (&self.left, &self.top);
        match mode {
            0 => {
                let (right, below) = (t[n + 1] as usize, l[n + 1] as usize);
                for y in 0..n {
                    for x in 0..n {
                        let v = (n - 1 - x) * l[y + 1] as usize
                            + (x + 1) * right
                            + (n - 1 - y) * t[x + 1] as usize
                            + (y + 1) * below
                            + n;
                        out(x, y, (v >> (log2 + 1)) as u16);
                    }
                }
            }
            1 => {
                let sum: u32 = l[1..=n].iter().chain(&t[1..=n]).map(|v| *v as u32).sum();
                let dc = (sum + n as u32) >> (log2 + 1);
                for y in 0..n {
                    for x in 0..n {
                        out(x, y, dc as u16);
                    }
                }
                if edge {
                    out(0, 0, ((l[1] as u32 + 2 * dc + t[1] as u32 + 2) >> 2) as u16);
                    for i in 1..n {
                        out(i, 0, ((t[i + 1] as u32 + 3 * dc + 2) >> 2) as u16);
                        out(0, i, ((l[i + 1] as u32 + 3 * dc + 2) >> 2) as u16);
                    }
                }
            }
            _ => {
                let vertical = mode >= 18;
                let (main, side) = if vertical { (t, l) } else { (l, t) };
                let angle = ANGLE[mode as usize];
                // reference samples from -n to 2n
                let mut line = [0u16; 64 + 129];
                let zero = 64;
                line[zero..=zero + 2 * n].copy_from_slice(&main[..=2 * n]);
                if angle < 0 {
                    let inverse = INVERSE_ANGLE[mode as usize - 11];
                    for x in (n as i32 * angle) >> 5..0 {
                        line[(zero as i32 + x) as usize] = side[((x * inverse + 128) >> 8) as usize];
                    }
                }
                for j in 0..n {
                    let at = (j as i32 + 1) * angle;
                    let (whole, part) = (at >> 5, (at & 31) as u32);
                    let from = &line[(zero as i32 + whole + 1) as usize..];
                    for i in 0..n {
                        let v = if part == 0 {
                            from[i]
                        } else {
                            (((32 - part) * from[i] as u32 + part * from[i + 1] as u32 + 16) >> 5) as u16
                        };
                        if vertical {
                            out(i, j, v)
                        } else {
                            out(j, i, v)
                        }
                    }
                }
                if angle == 0 && edge {
                    let max = (1 << bit_depth) - 1;
                    for j in 0..n {
                        let v = main[1] as i32 + ((side[j + 1] as i32 - side[0] as i32) >> 1);
                        let v = v.clamp(0, max) as u16;
                        if vertical {
                            out(0, j, v)
                        } else {
                            out(j, 0, v)
                        }
                    }
                }
            }
        }
    }
}
