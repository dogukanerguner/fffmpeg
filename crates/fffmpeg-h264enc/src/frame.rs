//! Picture buffers: padded planes, source pictures and reconstructed reference pictures
//! with their half-sample planes.
use crate::pixel;
use std::cell::UnsafeCell;

/// Luma padding around every plane, in samples.
pub const PAD: usize = 48;
/// How far (in whole luma samples) a motion compensated block may reach outside the
/// picture. Leaves room inside `PAD` for the interpolation filter taps.
pub const MV_MARGIN: i32 = 24;

/// A fixed-size array that several threads write at disjoint indices.
///
/// # Invariant
/// The encoder's wavefront schedule guarantees that an element is never written by
/// one thread while another thread reads or writes it: a macroblock only touches its
/// own entries and reads entries of macroblocks that were completed before it was
/// started. All accesses are bounds checked.
pub struct Shared<T>(Box<[UnsafeCell<T>]>);

// SAFETY: see the invariant above; the element type itself is `Send`.
unsafe impl<T: Send> Sync for Shared<T> {}
// SAFETY: ownership of the elements moves with the box.
unsafe impl<T: Send> Send for Shared<T> {}

impl<T: Clone> Shared<T> {
    pub fn new(n: usize, v: T) -> Shared<T> {
        Shared((0..n).map(|_| UnsafeCell::new(v.clone())).collect())
    }
    pub fn fill(&mut self, v: T) {
        for c in self.0.iter_mut() {
            *c.get_mut() = v.clone();
        }
    }
}

impl<T> Shared<T> {
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.0.len()
    }
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    /// Mutable access to one element.
    #[allow(clippy::mut_from_ref)]
    #[inline(always)]
    pub fn at(&self, i: usize) -> &mut T {
        // SAFETY: the index is checked; exclusive access follows from the type's invariant.
        unsafe { &mut *self.0[i].get() }
    }
}

impl<T: Copy> Shared<T> {
    #[inline(always)]
    pub fn get(&self, i: usize) -> T {
        // SAFETY: the index is checked; no concurrent write per the type's invariant.
        unsafe { *self.0[i].get() }
    }
    #[inline(always)]
    pub fn set(&self, i: usize, v: T) {
        // SAFETY: the index is checked; no concurrent access per the type's invariant.
        unsafe { *self.0[i].get() = v }
    }
    /// Set the `N` elements from `i` on.
    #[inline(always)]
    pub fn set_run<const N: usize>(&self, i: usize, v: T) {
        let run = &self.0[i..i + N];
        for c in run {
            // SAFETY: no concurrent access per the type's invariant.
            unsafe { *c.get() = v }
        }
    }
}

/// One plane of 8-bit samples with `pad` samples of border on every side.
///
/// # Invariant
/// Samples are accessed through raw pointers derived from [`Plane::ptr`]. Writers
/// (reconstruction, deblocking, border extension) only run on sample rows that no
/// other thread reads at that time (wavefront schedule), and a plane is immutable
/// once its picture is used as a reference.
pub struct Plane {
    buf: Box<[UnsafeCell<u8>]>,
    pub stride: usize,
    pub w: usize,
    pub h: usize,
    pub pad: usize,
}

// SAFETY: see the invariant on the type.
unsafe impl Sync for Plane {}
// SAFETY: the buffer is owned.
unsafe impl Send for Plane {}

impl Plane {
    pub fn new(w: usize, h: usize, pad: usize) -> Plane {
        let stride = (w + 2 * pad + 31) & !31;
        let n = stride * (h + 2 * pad) + 64;
        Plane { buf: (0..n).map(|_| UnsafeCell::new(0u8)).collect(), stride, w, h, pad }
    }

    /// Pointer to sample (0, 0).
    #[inline(always)]
    pub fn ptr(&self) -> *mut u8 {
        // SAFETY: the offset is inside the buffer by construction.
        unsafe { (self.buf.as_ptr() as *mut u8).add(self.pad * self.stride + self.pad) }
    }

    /// Pointer to sample (x, y); coordinates may be negative, within the padding.
    #[inline(always)]
    pub fn at(&self, x: isize, y: isize) -> *mut u8 {
        debug_assert!(x >= -(self.pad as isize) && x <= (self.w + self.pad) as isize);
        debug_assert!(y >= -(self.pad as isize) && y <= (self.h + self.pad) as isize);
        // SAFETY: inside the buffer as asserted (callers stay within the padding).
        unsafe { self.ptr().offset(y * self.stride as isize + x) }
    }

    /// Copy `w`x`h` samples from a strided source and replicate the last column / row
    /// up to the plane size.
    pub fn load(&mut self, src: &[u8], src_stride: usize, w: usize, h: usize) {
        let (pw, ph, stride) = (self.w, self.h, self.stride);
        for y in 0..ph {
            let sy = y.min(h - 1);
            let row = &src[sy * src_stride..sy * src_stride + w];
            // SAFETY: row `y` of the plane holds `pw` samples; `&mut self` gives exclusivity.
            let dst = unsafe { std::slice::from_raw_parts_mut(self.ptr().add(y * stride), pw) };
            dst[..w].copy_from_slice(row);
            let last = row[w - 1];
            dst[w..].fill(last);
        }
    }

    /// Replicate the border samples of rows `y0..y1` sideways, and (when the range
    /// touches the first / last row) the whole first / last row into the padding above
    /// / below.
    pub fn extend_rows(&self, y0: usize, y1: usize) {
        let (w, h, pad, stride) = (self.w, self.h, self.pad, self.stride as isize);
        // SAFETY: all writes are inside the padded buffer; the caller owns these rows
        // (see the type's invariant).
        unsafe {
            for y in y0..y1 {
                let row = self.ptr().offset(y as isize * stride);
                std::ptr::write_bytes(row.sub(pad), *row, pad);
                std::ptr::write_bytes(row.add(w), *row.add(w - 1), pad);
            }
            let full = w + 2 * pad;
            if y0 == 0 {
                let top = self.ptr().sub(pad);
                for y in 1..=pad as isize {
                    std::ptr::copy_nonoverlapping(top, top.offset(-y * stride), full);
                }
            }
            if y1 == h {
                let bottom = self.ptr().offset((h as isize - 1) * stride).sub(pad);
                for y in 1..=pad as isize {
                    std::ptr::copy_nonoverlapping(bottom, bottom.offset(y * stride), full);
                }
            }
        }
    }

    /// Copy the visible `w`x`h` samples out, tightly packed.
    pub fn store(&self, out: &mut Vec<u8>, w: usize, h: usize) {
        for y in 0..h {
            // SAFETY: row `y` holds at least `w` samples; nobody writes a finished picture.
            out.extend_from_slice(unsafe { std::slice::from_raw_parts(self.ptr().add(y * self.stride), w) });
        }
    }
}

/// A source picture, planes padded to whole macroblocks.
pub struct Picture {
    pub y: Plane,
    pub u: Plane,
    pub v: Plane,
}

impl Picture {
    pub fn new(mb_w: usize, mb_h: usize, pad: usize) -> Picture {
        Picture {
            y: Plane::new(mb_w * 16, mb_h * 16, pad),
            u: Plane::new(mb_w * 8, mb_h * 8, pad / 2),
            v: Plane::new(mb_w * 8, mb_h * 8, pad / 2),
        }
    }
}

/// Motion data a reference picture keeps for the direct prediction of B pictures.
#[derive(Default)]
pub struct ColMotion {
    /// Per 4x4 block: motion vector of list 0 (or of list 1 when list 0 is unused).
    pub mv: Vec<[i16; 2]>,
    /// Per 8x8 block: reference index belonging to `mv` (-1 = intra).
    pub ref_idx: Vec<i8>,
    /// Per 8x8 block: `mv` is of list 1 (only for motion search).
    pub list1: Vec<bool>,
    /// Signed display distances to the picture's references by list and index (only for
    /// motion search).
    pub dist: [Vec<i32>; 2],
}

impl ColMotion {
    /// The motion of macroblock (`mbx`, `mby`), scaled to a display distance of `d`.
    pub fn scaled(&self, mb_w: usize, mbx: usize, mby: usize, d: i64) -> [i16; 2] {
        let i = mby * mb_w * 4 + mbx * 2;
        let Ok(r) = usize::try_from(self.ref_idx[i]) else { return [0; 2] };
        let d0 = self.dist[self.list1[i] as usize].get(r).copied().unwrap_or(0);
        if d0 == 0 {
            return [0; 2];
        }
        let mv = self.mv[(mby * 4 + 1) * mb_w * 4 + mbx * 4 + 1];
        mv.map(|v| (v as i32 * d as i32 / d0).clamp(-8000, 8000) as i16)
    }
}

/// A reconstructed picture: luma with its three half-sample planes, and chroma.
pub struct Recon {
    /// `[full, horizontal half, vertical half, centre]`, all with the same geometry.
    pub luma: [Plane; 4],
    pub u: Plane,
    pub v: Plane,
    pub poc: i32,
    pub frame_num: u32,
    /// Display index of the picture (for timestamps and ordering).
    pub display: i64,
    pub col: ColMotion,
    /// Average QP of the picture (for rate control of later pictures).
    pub avg_qp: f32,
    /// QP rate control gave the picture, before the adaptive offsets.
    pub rc_qp: f32,
    pub is_idr: bool,
    /// The refresh the picture belongs to, and the macroblock columns that are right from
    /// here on for a decoder that started with it.
    pub refresh: (u32, usize),
    /// A B picture other pictures refer to.
    pub is_b: bool,
    /// Brightness and contrast of the source, for weighted prediction.
    pub stats: Option<crate::weight::Stats>,
}

impl Recon {
    /// The luma planes of a picture, with their padding.
    pub fn luma_planes(mb_w: usize, mb_h: usize) -> [Plane; 4] {
        [(); 4].map(|_| Plane::new(mb_w * 16, mb_h * 16, PAD))
    }

    pub fn new(mb_w: usize, mb_h: usize) -> Recon {
        Recon {
            luma: Recon::luma_planes(mb_w, mb_h),
            u: Plane::new(mb_w * 8, mb_h * 8, PAD / 2),
            v: Plane::new(mb_w * 8, mb_h * 8, PAD / 2),
            poc: 0,
            frame_num: 0,
            display: 0,
            col: ColMotion {
                mv: vec![[0; 2]; mb_w * mb_h * 16],
                ref_idx: vec![-1; mb_w * mb_h * 4],
                list1: vec![false; mb_w * mb_h * 4],
                dist: [Vec::new(), Vec::new()],
            },
            avg_qp: 0.0,
            rc_qp: 0.0,
            is_idr: false,
            refresh: (0, 0),
            is_b: false,
            stats: None,
        }
    }

    /// Replicate the picture borders of all three full-sample planes into the padding.
    pub fn extend_borders(&self) {
        self.luma[0].extend_rows(0, self.luma[0].h);
        self.u.extend_rows(0, self.u.h);
        self.v.extend_rows(0, self.v.h);
    }

    /// First and one-past-last row of the half-sample planes.
    pub fn hpel_range(&self) -> (isize, isize) {
        (-(PAD as isize - 3), self.luma[0].h as isize + PAD as isize - 3)
    }

    /// Compute rows `y0..y1` (inside [`Recon::hpel_range`]) of the half-sample planes.
    /// The full-sample plane must be final and border-extended.
    pub fn hpel_rows(&self, y0: isize, y1: isize) {
        pixel::hpel_filter(&self.luma, y0, y1);
    }
}

/// Fetch the prediction of a `w`x`h` luma block at quarter-sample position
/// (`qx`, `qy`) (absolute, in quarter samples) into `dst`.
///
/// # Safety
/// `dst` must be valid for `h` rows of `w` samples with `dst_stride`; the position must
/// respect [`MV_MARGIN`].
#[inline]
pub unsafe fn mc_luma(r: &Recon, qx: i32, qy: i32, w: usize, h: usize, dst: *mut u8, dst_stride: usize) {
    let (ix, iy) = ((qx >> 2) as isize, (qy >> 2) as isize);
    let idx = ((qy & 3) * 4 + (qx & 3)) as usize;
    let stride = r.luma[0].stride;
    let s = HPEL_SEL[idx];
    // SAFETY: positions are within the padded planes per the function contract.
    unsafe {
        let a = r.luma[s.0 as usize].at(ix + s.1 as isize, iy + s.2 as isize);
        if s.3 == 0xff {
            pixel::copy(dst, dst_stride, a, stride, w, h);
        } else {
            let b = r.luma[s.3 as usize].at(ix + s.4 as isize, iy + s.5 as isize);
            pixel::avg(dst, dst_stride, a, b, stride, w, h);
        }
    }
}

/// A pointer to the prediction at a quarter-sample position: straight into a plane
/// when the position is a full or half sample one, else `tmp` filled with the average.
///
/// # Safety
/// As [`mc_luma`]; `tmp` must hold `h` rows of 16 samples (stride 16).
#[inline(always)]
pub unsafe fn ref_ptr(r: &Recon, qx: i32, qy: i32, w: usize, h: usize, tmp: *mut u8) -> (*const u8, usize) {
    let (ix, iy) = ((qx >> 2) as isize, (qy >> 2) as isize);
    let idx = ((qy & 3) * 4 + (qx & 3)) as usize;
    let stride = r.luma[0].stride;
    let s = HPEL_SEL[idx];
    let a = r.luma[s.0 as usize].at(ix + s.1 as isize, iy + s.2 as isize);
    if s.3 == 0xff {
        (a, stride)
    } else {
        let b = r.luma[s.3 as usize].at(ix + s.4 as isize, iy + s.5 as isize);
        // SAFETY: guaranteed by the caller.
        unsafe { pixel::avg(tmp, 16, a, b, stride, w, h) };
        (tmp, 16)
    }
}

/// The blocks whose rounded average is the prediction at a quarter-sample position; only
/// one where the position is a full or half sample one.
#[inline(always)]
pub fn ref_planes(luma: &[Plane; 4], qx: i32, qy: i32) -> (*const u8, Option<*const u8>) {
    let (ix, iy) = ((qx >> 2) as isize, (qy >> 2) as isize);
    let s = HPEL_SEL[((qy & 3) * 4 + (qx & 3)) as usize];
    let a = luma[s.0 as usize].at(ix + s.1 as isize, iy + s.2 as isize) as *const u8;
    let b = (s.3 != 0xff).then(|| luma[s.3 as usize & 3].at(ix + s.4 as isize, iy + s.5 as isize) as *const u8);
    (a, b)
}

/// Per quarter-sample phase `fy * 4 + fx`: `(plane a, dx, dy, plane b or 0xff, dx, dy)`.
/// Planes: 0 full, 1 horizontal half, 2 vertical half, 3 centre.
static HPEL_SEL: [(u8, u8, u8, u8, u8, u8); 16] = [
    (0, 0, 0, 0xff, 0, 0), // G
    (0, 0, 0, 1, 0, 0),    // a = (G + b)
    (1, 0, 0, 0xff, 0, 0), // b
    (1, 0, 0, 0, 1, 0),    // c = (b + H)
    (0, 0, 0, 2, 0, 0),    // d = (G + h)
    (1, 0, 0, 2, 0, 0),    // e = (b + h)
    (1, 0, 0, 3, 0, 0),    // f = (b + j)
    (1, 0, 0, 2, 1, 0),    // g = (b + m)
    (2, 0, 0, 0xff, 0, 0), // h
    (2, 0, 0, 3, 0, 0),    // i = (h + j)
    (3, 0, 0, 0xff, 0, 0), // j
    (3, 0, 0, 2, 1, 0),    // k = (j + m)
    (2, 0, 0, 0, 0, 1),    // n = (h + M)
    (2, 0, 0, 1, 0, 1),    // p = (h + s)
    (3, 0, 0, 1, 0, 1),    // q = (j + s)
    (2, 1, 0, 1, 0, 1),    // r = (m + s)
];
