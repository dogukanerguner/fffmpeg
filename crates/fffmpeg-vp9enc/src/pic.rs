//! Pictures with a border, 4:2:0.
use fffmpeg_vp9::pixel::Pixel;
use fffmpeg_vp9::shared::Shared;

/// Samples around the luma plane; half of it around the others.
pub const BORDER: usize = 96;

pub struct Plane<P> {
    data: Shared<P>,
    origin: usize,
    pub stride: usize,
    /// What is seen.
    pub width: usize,
    pub height: usize,
    /// Whole superblocks.
    pub full: (usize, usize),
    pub border: usize,
}

impl<P: Pixel> Plane<P> {
    pub(crate) fn new(width: usize, height: usize, full: (usize, usize), border: usize) -> Plane<P> {
        let stride = full.0 + 2 * border;
        let data = Shared::new(stride * (full.1 + 2 * border));
        Plane { data, origin: border * stride + border, stride, width, height, full, border }
    }

    /// The sample at the origin.
    #[inline(always)]
    pub fn ptr(&self) -> *mut P {
        // SAFETY: inside the buffer.
        unsafe { self.data.ptr().add(self.origin) }
    }

    #[inline(always)]
    pub fn at(&self, x: usize, y: usize) -> *mut P {
        debug_assert!(x < self.full.0 + self.border && y < self.full.1 + self.border);
        // SAFETY: inside the buffer.
        unsafe { self.data.ptr().add(self.origin + y * self.stride + x) }
    }

    /// `n` samples of a row.
    ///
    /// # Safety
    /// They are inside, and nobody writes them.
    #[inline(always)]
    pub unsafe fn row(&self, x: usize, y: usize, n: usize) -> &[P] {
        // SAFETY: by the caller.
        unsafe { std::slice::from_raw_parts(self.at(x, y), n) }
    }

    /// The visible rows, to fill.
    pub fn row_mut(&mut self, y: usize) -> &mut [P] {
        assert!(y < self.height);
        let at = self.origin + y * self.stride;
        let w = self.width;
        &mut self.data.get_mut()[at..at + w]
    }

    /// Repeats the edges of what is seen into everything around it.
    ///
    /// # Safety
    /// The plane is the caller's alone.
    pub unsafe fn extend(&self) {
        let b = self.border;
        let right = self.full.0 + b - self.width;
        // SAFETY: inside the buffer, and by the caller.
        unsafe {
            for y in 0..self.height {
                let row = self.ptr().add(y * self.stride);
                std::slice::from_raw_parts_mut(row.sub(b), b).fill(*row);
                std::slice::from_raw_parts_mut(row.add(self.width), right).fill(*row.add(self.width - 1));
            }
            let first = self.ptr().sub(b);
            for y in 1..=b {
                std::ptr::copy_nonoverlapping(first, first.sub(y * self.stride), self.stride);
            }
            let last = first.add((self.height - 1) * self.stride);
            for y in 1..=self.full.1 + b - self.height {
                std::ptr::copy_nonoverlapping(last, last.add(y * self.stride), self.stride);
            }
        }
    }
}

pub struct Pic<P> {
    pub planes: [Plane<P>; 3],
}

impl<P: Pixel> Pic<P> {
    pub fn new(width: usize, height: usize) -> Pic<P> {
        let (fw, fh) = (width.next_multiple_of(64), height.next_multiple_of(64));
        let chroma = || Plane::new(width.div_ceil(2), height.div_ceil(2), (fw / 2, fh / 2), BORDER / 2);
        Pic { planes: [Plane::new(width, height, (fw, fh), BORDER), chroma(), chroma()] }
    }

    /// # Safety
    /// As for [`Plane::extend`].
    pub unsafe fn extend(&self) {
        // SAFETY: by the caller.
        self.planes.iter().for_each(|p| unsafe { p.extend() });
    }

    /// Sum of squared differences of the visible parts, by plane.
    pub fn sse(&self, o: &Pic<P>) -> [u64; 3] {
        std::array::from_fn(|i| {
            let (a, b) = (&self.planes[i], &o.planes[i]);
            (0..a.height)
                .map(|y| {
                    // SAFETY: finished pictures.
                    let (a, b) = unsafe { (a.row(0, y, a.width), b.row(0, y, a.width)) };
                    a.iter().zip(b).map(|(a, b)| ((a.int() - b.int()) * (a.int() - b.int())) as u32 as u64).sum::<u64>()
                })
                .sum()
        })
    }
}
