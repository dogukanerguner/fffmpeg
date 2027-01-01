//! Pictures with a border.
use crate::code::Shared;
use crate::dsp::Px;
use crate::plan::View;

/// Samples around the luma plane; half of it around chroma.
pub const BORDER: usize = 96;
/// Vectors lead blocks at most this far out of the picture, so that filters find samples.
pub const REACH: i32 = 80;

pub struct Plane<P> {
    data: Shared<P>,
    origin: usize,
    pub stride: usize,
    /// The coded size.
    pub w: usize,
    pub h: usize,
    border: usize,
}

impl<P: Px> Plane<P> {
    pub fn new(w: usize, h: usize, border: usize) -> Plane<P> {
        // (whole tree blocks, so that kernels may write past the edge)
        let (full_w, full_h) = (w.next_multiple_of(64), h.next_multiple_of(64));
        let stride = full_w + 2 * border;
        let data = Shared::new(stride * (full_h + 2 * border), P::default());
        Plane { data, origin: border * stride + border, stride, w, h, border }
    }

    #[inline(always)]
    pub fn at(&self, x: usize, y: usize) -> *mut P {
        debug_assert!(x < self.stride - self.border && y * self.stride + self.origin + x < self.data.len());
        // SAFETY: inside the buffer.
        unsafe { self.data.ptr().add(self.origin + y * self.stride + x) }
    }

    /// The sample at a place that may be in the border.
    #[inline(always)]
    pub fn beyond(&self, x: i32, y: i32) -> *const P {
        let at = self.origin as isize + y as isize * self.stride as isize + x as isize;
        debug_assert!(at >= 0 && (at as usize) < self.data.len());
        // SAFETY: inside the buffer, as vectors are limited to `REACH`.
        unsafe { self.data.ptr().offset(at) }
    }

    /// `n` samples of a row.
    ///
    /// # Safety
    /// They are inside, and nobody writes them.
    #[inline(always)]
    pub unsafe fn row(&self, x: usize, y: usize, n: usize) -> &[P] {
        debug_assert!(n <= self.stride);
        // SAFETY: by the caller.
        unsafe { std::slice::from_raw_parts(self.at(x, y), n) }
    }

    /// # Safety
    /// They are inside and the caller's alone.
    #[allow(clippy::mut_from_ref)]
    #[inline(always)]
    pub unsafe fn row_mut(&self, x: usize, y: usize, n: usize) -> &mut [P] {
        // SAFETY: by the caller.
        unsafe { std::slice::from_raw_parts_mut(self.at(x, y), n) }
    }

    /// Repeats the samples at the edges of the rows `from..to` into the border, with the rows above the
    /// picture after its first one and those below it after the last.
    ///
    /// # Safety
    /// These rows are the caller's alone.
    pub unsafe fn extend(&self, from: usize, to: usize) {
        let b = self.border;
        let right = self.stride - b - self.w;
        // SAFETY: inside the buffer, and by the caller.
        unsafe {
            for y in from..to {
                let row = self.at(0, y);
                std::slice::from_raw_parts_mut(row.sub(b), b).fill(*row);
                std::slice::from_raw_parts_mut(row.add(self.w), right).fill(*row.add(self.w - 1));
            }
            if from == 0 {
                let first = self.at(0, 0).sub(b);
                for y in 1..=b {
                    std::ptr::copy_nonoverlapping(first, first.sub(y * self.stride), self.stride);
                }
            }
            if to == self.h {
                let last = self.at(0, self.h - 1).sub(b);
                let below = self.data.len() / self.stride - b - self.h;
                for y in 1..=below {
                    std::ptr::copy_nonoverlapping(last, last.add(y * self.stride), self.stride);
                }
            }
        }
    }
}

/// The planes of a picture: one or three.
pub struct Planes<P> {
    pub planes: Vec<Plane<P>>,
}

impl<P: Px> Planes<P> {
    /// `sub`: log2 of the luma samples that a chroma sample stands for.
    pub fn new(w: usize, h: usize, count: usize, sub: (u32, u32), border: usize) -> Planes<P> {
        let of = |c: usize| match c {
            0 => Plane::new(w, h, border),
            _ => Plane::new(w >> sub.0, h >> sub.1, border >> sub.0.min(sub.1)),
        };
        Planes { planes: (0..count).map(of).collect() }
    }

    /// What is seen of a picture that was taken by [`Planes::load`], with the size of the picture `like`.
    pub fn view<'a>(&'a self, like: &View<P>) -> View<'a, P> {
        let mut v = View { planes: [&[]; 3], stride: [0; 3], ..*like };
        for (c, p) in self.planes.iter().enumerate() {
            // SAFETY: the coded size, which is inside; nobody writes to it while it is borrowed.
            v.planes[c] = unsafe { std::slice::from_raw_parts(p.at(0, 0), (p.h - 1) * p.stride + p.w) };
            v.stride[c] = p.stride;
        }
        v
    }

    /// Takes a picture; the last column and row are repeated up to the coded size.
    pub fn load(&mut self, v: &View<P>) {
        for (c, p) in self.planes.iter().enumerate() {
            let (sx, sy) = if c == 0 { (0, 0) } else { v.shift };
            let (w, h) = ((v.width + (1 << sx) - 1) >> sx, (v.height + (1 << sy) - 1) >> sy);
            for y in 0..p.h {
                let from = &v.planes[c][y.min(h - 1) * v.stride[c]..][..w];
                // SAFETY: inside, and the picture is borrowed alone.
                let to = unsafe { p.row_mut(0, y, p.w) };
                to[..w].copy_from_slice(from);
                to[w..].fill(from[w - 1]);
            }
        }
    }
}
