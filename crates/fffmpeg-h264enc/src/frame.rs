//! Picture buffers: padded planes, source pictures and reconstructed reference pictures
//! with their half-sample planes.
use super::pixel;
use super::px::*;
use crate::state::MbState;
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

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
/// started. Another picture reads the rows that [`Recon::ready`] counts, which are not written
/// any more. All accesses are bounds checked.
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
    /// The `N` elements from `i` on.
    #[inline(always)]
    pub fn run<const N: usize>(&self, i: usize) -> [T; N] {
        let run: &[UnsafeCell<T>; N] = self.0[i..i + N].try_into().expect("N elements");
        // SAFETY: no concurrent write per the type's invariant.
        std::array::from_fn(|k| unsafe { *run[k].get() })
    }
    /// Store `v` from element `i` on.
    #[inline(always)]
    pub fn put_run<const N: usize>(&self, i: usize, v: [T; N]) {
        for (c, v) in self.0[i..i + N].iter().zip(v) {
            // SAFETY: no concurrent access per the type's invariant.
            unsafe { *c.get() = v }
        }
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

/// One plane of samples with `pad` samples of border on every side.
///
/// # Invariant
/// Samples are accessed through raw pointers derived from [`Plane::ptr`]. Writers
/// (reconstruction, deblocking, border extension) only run on sample rows that no
/// other thread reads at that time (wavefront schedule). Pictures that refer to this one may be
/// coded at the same time: they read only what [`Recon::ready`] says is final, which
/// `MbEnc::limits` makes sure of for every motion vector.
pub struct Plane {
    buf: Box<[UnsafeCell<Px>]>,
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
        Plane { buf: (0..n).map(|_| UnsafeCell::new(0 as Px)).collect(), stride, w, h, pad }
    }

    /// Pointer to sample (0, 0).
    #[inline(always)]
    pub fn ptr(&self) -> *mut Px {
        // SAFETY: the offset is inside the buffer by construction.
        unsafe { (self.buf.as_ptr() as *mut Px).add(self.pad * self.stride + self.pad) }
    }

    /// Pointer to sample (x, y); coordinates may be negative, within the padding.
    #[inline(always)]
    pub fn at(&self, x: isize, y: isize) -> *mut Px {
        debug_assert!(x >= -(self.pad as isize) && x <= (self.w + self.pad) as isize);
        debug_assert!(y >= -(self.pad as isize) && y <= (self.h + self.pad) as isize);
        // SAFETY: inside the buffer as asserted (callers stay within the padding).
        unsafe { self.ptr().offset(y * self.stride as isize + x) }
    }

    /// Copy `w`x`h` samples (little endian, rows `src_stride` bytes apart) and replicate the
    /// last column / row up to the plane size.
    pub fn load(&mut self, src: &[u8], src_stride: usize, w: usize, h: usize) {
        let (pw, ph, stride) = (self.w, self.h, self.stride);
        for y in 0..ph {
            let sy = y.min(h - 1);
            let row = &src[sy * src_stride..sy * src_stride + w * BYTES];
            // SAFETY: row `y` of the plane holds `pw` samples; `&mut self` gives exclusivity.
            let dst = unsafe { std::slice::from_raw_parts_mut(self.ptr().add(y * stride), pw) };
            for (d, s) in dst[..w].iter_mut().zip(row.as_chunks::<BYTES>().0) {
                // (what is out of range would be so in the tables, too)
                *d = Px::from_le_bytes(*s).min(MAX as Px);
            }
            let last = dst[w - 1];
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
                std::slice::from_raw_parts_mut(row.sub(pad), pad).fill(*row);
                std::slice::from_raw_parts_mut(row.add(w), pad).fill(*row.add(w - 1));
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

    /// Copy the visible `w`x`h` samples out, tightly packed, little endian.
    pub fn store(&self, out: &mut Vec<u8>, w: usize, h: usize) {
        for y in 0..h {
            // SAFETY: row `y` holds at least `w` samples; nobody writes a finished picture.
            let row = unsafe { std::slice::from_raw_parts(self.ptr().add(y * self.stride), w) };
            out.extend(row.iter().flat_map(|v| v.to_le_bytes()));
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
    /// `mb_c`: columns and rows of a macroblock's chroma blocks.
    pub fn new(mb_w: usize, mb_h: usize, mb_c: [usize; 2], pad: usize) -> Picture {
        let c = || Plane::new(mb_w * mb_c[0], mb_h * mb_c[1], pad * mb_c[0] / 16);
        Picture { y: Plane::new(mb_w * 16, mb_h * 16, pad), u: c(), v: c() }
    }
}

impl crate::lookahead::Source for Picture {
    const MORE: u32 = MORE;

    fn halve(&self, y: usize, to: &mut [u8]) {
        assert!(2 * to.len() <= self.y.w && 2 * y + 1 < self.y.h);
        // SAFETY: the two rows are inside the plane, and nobody writes a finished picture.
        let row = |y: usize| unsafe { std::slice::from_raw_parts(self.y.at(0, y as isize), 2 * to.len()) };
        let (a, b) = (row(2 * y), row(2 * y + 1));
        pixel::halve_rows(to, a, b);
    }

    fn mb_c(&self) -> [usize; 2] {
        // (8 for a picture of no size)
        [16 * self.u.w / self.y.w.max(1), 16 * self.u.h / self.y.h.max(1)].map(|n| n.max(8))
    }

    #[inline]
    fn sums(&self, plane: usize, mbx: usize, mby: usize) -> (u32, u32) {
        let p = [&self.y, &self.u, &self.v][plane];
        let [n, h] = if plane == 0 { [16; 2] } else { self.mb_c() };
        assert!((mbx + 1) * n <= p.w && (mby + 1) * h <= p.h);
        // SAFETY: the block is inside the plane.
        unsafe { pixel::var_sums(p.at((mbx * n) as isize, (mby * h) as isize), p.stride, n, h) }
    }

    fn rough(&self, mbx: usize, mby: usize) -> u32 {
        let (p, s) = (&self.y, self.y.stride);
        assert!((mbx + 1) * 16 <= p.w && (mby + 1) * 16 <= p.h);
        // SAFETY: the blocks are inside the macroblock, which is inside the plane.
        unsafe {
            let a = p.at((mbx * 16) as isize, (mby * 16) as isize);
            // (Every other row tells as much.)
            let side = pixel::ssd(a, 2 * s, a.add(1), 2 * s, 8, 8) + pixel::ssd(a.add(7), 2 * s, a.add(8), 2 * s, 8, 8);
            2 * (pixel::ssd(a, 2 * s, a.add(s), 2 * s, 16, 8) + side)
        }
    }
}

/// `to` becomes the weighted copy of `from`, a plane of the same size, with its padding.
pub fn copy_plane(pool: Option<&crate::par::Pool>, dsp: &Dsp, from: &Plane, to: &Plane, w: crate::weight::Weight) {
    let (stride, pad) = (from.stride, from.pad);
    debug_assert!(stride == to.stride && pad == to.pad && from.h == to.h);
    let rows = from.h + 2 * pad;
    crate::par::for_each(pool, rows.div_ceil(16), |c| {
        let y0 = c * 16;
        let h = 16.min(rows - y0);
        // SAFETY: rows `y0..y0 + h` of the padded planes are `stride` samples apart and start
        // `pad` samples left of the picture; the buffers extend to 64 samples after the last
        // row, and `stride` is a multiple of 16, so whole rows are inside. Each row of `to`
        // is written by one thread, and `from` is a finished picture.
        unsafe {
            let y = y0 as isize - pad as isize;
            let (s, d) = (from.at(-(pad as isize), y), to.at(-(pad as isize), y));
            std::ptr::copy_nonoverlapping(s, d, stride * h);
            for x in (0..stride).step_by(16) {
                dsp.weight(0, d.add(x), stride, h, w);
            }
        }
    });
}

/// Motion data a reference picture keeps for the direct prediction of B pictures.
pub struct ColMotion {
    /// Per 4x4 block: motion vector of list 0 (or of list 1 when list 0 is unused).
    pub mv: Shared<[i16; 2]>,
    /// Per 8x8 block: reference index belonging to `mv` (-1 = intra).
    pub ref_idx: Shared<i8>,
    /// Per 8x8 block: `mv` is of list 1 (only for motion search).
    pub list1: Shared<bool>,
    /// Signed display distances to the picture's references by list and index (only for
    /// motion search).
    pub dist: [Vec<i32>; 2],
}

impl ColMotion {
    /// The motion of macroblock (`mbx`, `mby`), scaled to a display distance of `d`.
    pub fn scaled(&self, mb_w: usize, mbx: usize, mby: usize, d: i64) -> [i16; 2] {
        let i = mby * mb_w * 4 + mbx * 2;
        let Ok(r) = usize::try_from(self.ref_idx.get(i)) else { return [0; 2] };
        let d0 = self.dist[self.list1.get(i) as usize].get(r).copied().unwrap_or(0);
        if d0 == 0 {
            return [0; 2];
        }
        let mv = self.mv.get((mby * 4 + 1) * mb_w * 4 + mbx * 4 + 1);
        mv.map(|v| (v as i32 * d as i32 / d0).clamp(-8000, 8000) as i16)
    }

    /// Keep the motion of macroblock row `mby`.
    fn keep_row(&self, st: &MbState, mby: usize) {
        let g = st.g;
        for y in mby * 4..mby * 4 + 4 {
            for x in 0..g.mb_w * 2 {
                let l = (st.refi[0].get(g.b8(x, y / 2)) < 0) as usize;
                let v = st.mv[l].run::<2>(g.b4(2 * x, y));
                self.mv.put_run(y * g.mb_w * 4 + 2 * x, v);
            }
        }
        for y in mby * 2..mby * 2 + 2 {
            for x in 0..g.mb_w * 2 {
                let i = g.b8(x, y);
                let r = st.refi[0].get(i);
                self.list1.set(y * g.mb_w * 2 + x, r < 0);
                self.ref_idx.set(y * g.mb_w * 2 + x, if r < 0 { st.refi[1].get(i) } else { r });
            }
        }
    }
}

/// A reconstructed picture: luma with its three half-sample planes, and chroma.
pub struct Recon {
    /// `[full, horizontal half, vertical half, centre]`, all with the same geometry.
    pub luma: [Plane; 4],
    pub u: Plane,
    pub v: Plane,
    /// The half-sample planes of `u` and `v` (only with 4:4:4).
    pub half: [Vec<Plane>; 2],
    pub poc: i32,
    pub frame_num: u32,
    /// Display index of the picture (for timestamps and ordering).
    pub display: i64,
    pub col: ColMotion,
    /// Average QP of the picture, and the one that rate control gave it before the adaptive offsets
    /// (for rate control of later pictures), as the bits of `f32`.
    qps: [AtomicU32; 2],
    /// Macroblock rows from the top that later pictures may refer to, with their motion. Their last
    /// [`Recon::BLUR`] luma rows are not final before the row below is.
    ready: AtomicUsize,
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

    /// `mb_c`: columns and rows of a macroblock's chroma blocks.
    pub fn new(mb_w: usize, mb_h: usize, mb_c: [usize; 2]) -> Recon {
        let full = mb_c[0] == 16;
        let c = || Plane::new(mb_w * mb_c[0], mb_h * mb_c[1], PAD * mb_c[1] / 16);
        Recon {
            luma: Recon::luma_planes(mb_w, mb_h),
            // (as many rows of chroma as of luma with 4:2:2)
            u: c(),
            v: c(),
            half: [(); 2].map(|_| (0..if full { 3 } else { 0 }).map(|_| c()).collect()),
            poc: 0,
            frame_num: 0,
            display: 0,
            col: ColMotion {
                mv: Shared::new(mb_w * mb_h * 16, [0; 2]),
                ref_idx: Shared::new(mb_w * mb_h * 4, -1),
                list1: Shared::new(mb_w * mb_h * 4, false),
                dist: [Vec::new(), Vec::new()],
            },
            qps: Default::default(),
            ready: AtomicUsize::new(0),
            is_idr: false,
            refresh: (0, 0),
            is_b: false,
            stats: None,
        }
    }

    /// See [`Recon::ready`]: the deblocking filter changes three rows above an edge, and the half-sample
    /// filter reads three rows below a sample.
    pub const BLUR: usize = 6;

    /// Average QP, and the one from rate control.
    pub fn qps(&self) -> [f64; 2] {
        [0, 1].map(|i| f32::from_bits(self.qps[i].load(Ordering::Relaxed)) as f64)
    }

    pub fn set_qps(&self, qps: [f64; 2]) {
        for (to, q) in self.qps.iter().zip(qps) {
            to.store((q as f32).to_bits(), Ordering::Relaxed);
        }
    }

    /// Macroblock rows that later pictures may refer to.
    #[inline(always)]
    pub fn ready(&self) -> usize {
        self.ready.load(Ordering::Acquire)
    }

    /// Nothing of the picture is there yet.
    pub fn restart(&mut self) {
        *self.ready.get_mut() = 0;
    }

    /// Plane `s` of `[full, horizontal half, vertical half, centre]` of luma (`pl` 0), Cb or Cr;
    /// chroma has the last three only with 4:4:4.
    #[inline(always)]
    pub fn plane(&self, pl: usize, s: usize) -> &Plane {
        match (pl, s) {
            (0, _) => &self.luma[s],
            (1, 0) => &self.u,
            (_, 0) => &self.v,
            _ => &self.half[pl - 1][s - 1],
        }
    }

    /// Replicate the picture borders of all three full-sample planes into the padding.
    pub fn extend_borders(&self) {
        self.luma[0].extend_rows(0, self.luma[0].h);
        self.u.extend_rows(0, self.u.h);
        self.v.extend_rows(0, self.v.h);
    }

    /// What makes a reference picture of the samples that are final once macroblock row `mby`
    /// went through the deblocking filter (its lowest samples are only when the next row did):
    /// the borders and, with `hpel`, the half-sample planes, and the motion. For all rows in order.
    pub fn finish_row(&self, st: &MbState, mby: usize, hpel: bool) {
        self.col.keep_row(st, mby);
        let rows = self.luma[0].h / 16;
        let last = mby + 1 == rows;
        // The filter changes three rows of luma samples above an edge, one of chroma.
        let of = |p: &Plane, n: usize, back: usize| {
            let end = if last { p.h } else { (mby + 1) * n - back };
            (if mby == 0 { 0 } else { mby * n - back }, end)
        };
        let (y0, y1) = of(&self.luma[0], 16, 3);
        self.luma[0].extend_rows(y0, y1);
        for p in [&self.u, &self.v] {
            let (y0, y1) = of(p, p.h / rows, if self.half[0].is_empty() { 1 } else { 3 });
            p.extend_rows(y0, y1);
        }
        if hpel {
            // The half-sample filter reads three rows further.
            let (a, b) = self.hpel_range();
            self.hpel_rows(if mby == 0 { a } else { y0 as isize - 3 }, if last { b } else { y1 as isize - 3 });
        }
        self.ready.store(mby + 1, Ordering::Release);
    }

    /// The whole picture went through [`Recon::extend_borders`] and [`Recon::hpel_rows`].
    pub fn finish(&self, st: &MbState) {
        (0..st.g.mb_h).for_each(|y| self.col.keep_row(st, y));
        self.ready.store(st.g.mb_h, Ordering::Release);
    }

    /// First and one-past-last row of the half-sample planes.
    pub fn hpel_range(&self) -> (isize, isize) {
        (-(PAD as isize - 3), self.luma[0].h as isize + PAD as isize - 3)
    }

    /// Compute rows `y0..y1` (inside [`Recon::hpel_range`]) of the half-sample planes.
    /// The full-sample plane must be final and border-extended.
    pub fn hpel_rows(&self, y0: isize, y1: isize) {
        pixel::hpel_filter(self.luma.each_ref(), y0, y1);
        for (pl, h) in self.half.iter().enumerate() {
            if let [a, b, c] = &h[..] {
                pixel::hpel_filter([self.plane(1 + pl, 0), a, b, c], y0, y1);
            }
        }
    }
}

/// Fetch the prediction of a `w`x`h` block of plane `pl` (luma, or chroma of 4:4:4) at quarter-sample position
/// (`qx`, `qy`) (absolute, in quarter samples) into `dst`.
///
/// # Safety
/// `dst` must be valid for `h` rows of `w` samples with `dst_stride`; the position must
/// respect [`MV_MARGIN`].
#[inline]
#[allow(clippy::too_many_arguments)]
pub unsafe fn mc_luma(r: &Recon, pl: usize, qx: i32, qy: i32, w: usize, h: usize, dst: *mut Px, dst_stride: usize) {
    let (ix, iy) = ((qx >> 2) as isize, (qy >> 2) as isize);
    let idx = ((qy & 3) * 4 + (qx & 3)) as usize;
    let stride = r.plane(pl, 0).stride;
    let s = HPEL_SEL[idx];
    // SAFETY: positions are within the padded planes per the function contract.
    unsafe {
        let a = r.plane(pl, s.0 as usize).at(ix + s.1 as isize, iy + s.2 as isize);
        if s.3 == 0xff {
            pixel::copy(dst, dst_stride, a, stride, w, h);
        } else {
            let b = r.plane(pl, s.3 as usize).at(ix + s.4 as isize, iy + s.5 as isize);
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
pub unsafe fn ref_ptr(r: &Recon, pl: usize, qx: i32, qy: i32, w: usize, h: usize, tmp: *mut Px) -> (*const Px, usize) {
    let (ix, iy) = ((qx >> 2) as isize, (qy >> 2) as isize);
    let idx = ((qy & 3) * 4 + (qx & 3)) as usize;
    let stride = r.plane(pl, 0).stride;
    let s = HPEL_SEL[idx];
    let a = r.plane(pl, s.0 as usize).at(ix + s.1 as isize, iy + s.2 as isize);
    if s.3 == 0xff {
        (a, stride)
    } else {
        let b = r.plane(pl, s.3 as usize).at(ix + s.4 as isize, iy + s.5 as isize);
        // SAFETY: guaranteed by the caller.
        unsafe { pixel::avg(tmp, 16, a, b, stride, w, h) };
        (tmp, 16)
    }
}

/// The blocks whose rounded average is the prediction at a quarter-sample position; only
/// one where the position is a full or half sample one.
#[inline(always)]
pub fn ref_planes(luma: &[Plane; 4], qx: i32, qy: i32) -> (*const Px, Option<*const Px>) {
    let (ix, iy) = ((qx >> 2) as isize, (qy >> 2) as isize);
    let s = HPEL_SEL[((qy & 3) * 4 + (qx & 3)) as usize];
    let a = luma[s.0 as usize].at(ix + s.1 as isize, iy + s.2 as isize) as *const Px;
    let b = (s.3 != 0xff).then(|| luma[s.3 as usize & 3].at(ix + s.4 as isize, iy + s.5 as isize) as *const Px);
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
