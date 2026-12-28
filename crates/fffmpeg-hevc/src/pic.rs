//! Pictures: sample planes and the motion that later pictures refer to.
use crate::ps::Sps;
use crate::simd::{Kernels, Native};
use crate::v8::V8;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

/// A sample of 8 bits, or of up to 16.
pub trait Pixel: Kernels + Native + Copy + Default + Send + Sync + 'static {
    fn new(v: i32) -> Self;
    fn get(self) -> i32;
    /// The same in 16 bits, which vector code has more of at once.
    fn narrow(v: i16) -> Self;
    fn wide(self) -> i16;
    fn load(v: &[Self; 8]) -> V8;
    /// The lanes are values of samples.
    fn store(v: V8, to: &mut [Self; 8]);
}

macro_rules! pixel {
    ($($t:ty: $from:ident $to:ident,)*) => {
        $(impl Pixel for $t {
            #[inline(always)]
            fn new(v: i32) -> $t {
                v as $t
            }
            #[inline(always)]
            fn get(self) -> i32 {
                self as i32
            }
            #[inline(always)]
            fn narrow(v: i16) -> $t {
                v as $t
            }
            #[inline(always)]
            fn wide(self) -> i16 {
                self as i16
            }
            #[inline(always)]
            fn load(v: &[$t; 8]) -> V8 {
                V8::$from(v)
            }
            #[inline(always)]
            fn store(v: V8, to: &mut [$t; 8]) {
                v.$to(to)
            }
        })*
    };
}
pixel! {
    u8: from_bytes to_bytes,
    u16: from_words to_words,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Mv {
    pub x: i16,
    pub y: i16,
}

/// Motion of a 4x4 block; a list without a reference has index -1, an intra block two.
// (12 bytes in words: it is written and compared a lot)
#[derive(Clone, Copy, Debug)]
#[repr(C, align(4))]
pub struct Motion {
    pub mv: [Mv; 2],
    pub ref_idx: [i8; 2],
}

// (all at once: field by field is up to six jumps)
impl PartialEq for Motion {
    #[inline(always)]
    fn eq(&self, b: &Motion) -> bool {
        let vectors = |m: &Motion| {
            let part = |v: i16, at: u32| (v as u16 as u64) << at;
            part(m.mv[0].x, 0) | part(m.mv[0].y, 16) | part(m.mv[1].x, 32) | part(m.mv[1].y, 48)
        };
        let refs = |m: &Motion| u16::from_ne_bytes(m.ref_idx.map(|r| r as u8)) as u64;
        (vectors(self) ^ vectors(b)) | (refs(self) ^ refs(b)) == 0
    }
}
impl Eq for Motion {}

impl Motion {
    pub const NONE: Motion = Motion { mv: [Mv { x: 0, y: 0 }; 2], ref_idx: [-1; 2] };
}

/// The reference pictures of a slice, as far as later pictures need them: POC, long-term.
#[derive(Clone, Debug, Default)]
pub struct SliceRefs(pub [Vec<(i32, bool)>; 2]);

/// A heap array that is reached through raw pointers only, so that one thread can write
/// parts of it while others read different parts.
pub struct Shared<T> {
    ptr: *mut T,
    len: usize,
}

// SAFETY: plain memory; who may touch which part when is up to the callers of the unsafe
// methods, see `Picture`.
unsafe impl<T: Send> Send for Shared<T> {}
unsafe impl<T: Sync> Sync for Shared<T> {}

impl<T: Copy> Shared<T> {
    pub fn new(value: T, len: usize) -> Shared<T> {
        Shared { ptr: Box::into_raw(vec![value; len].into_boxed_slice()) as *mut T, len }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    /// # Safety
    /// Nobody writes to these elements as long as the slice is in use.
    #[inline]
    pub unsafe fn get(&self, r: Range<usize>) -> &[T] {
        assert!(r.start <= r.end && r.end <= self.len);
        // SAFETY: inside the allocation; no writer by contract.
        unsafe { std::slice::from_raw_parts(self.ptr.add(r.start), r.end - r.start) }
    }

    /// # Safety
    /// Nobody else reads or writes these elements as long as the slice is in use.
    #[inline]
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn get_mut(&self, r: Range<usize>) -> &mut [T] {
        assert!(r.start <= r.end && r.end <= self.len);
        // SAFETY: inside the allocation; the only access by contract.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(r.start), r.end - r.start) }
    }

    /// Have the cache line of an element fetched, if there is such an element.
    #[inline(always)]
    pub fn prefetch(&self, i: usize) {
        if i < self.len {
            // SAFETY: inside the allocation; a prefetch changes nothing but the cache.
            unsafe {
                let _p = self.ptr.add(i);
                #[cfg(target_arch = "x86_64")]
                std::arch::x86_64::_mm_prefetch::<{ std::arch::x86_64::_MM_HINT_T0 }>(_p.cast());
                #[cfg(target_arch = "aarch64")]
                std::arch::asm!("prfm pldl1keep, [{}]", in(reg) _p, options(nostack, readonly, preserves_flags));
            }
        }
    }

    /// # Safety
    /// Nobody writes to the element at the same time.
    #[inline]
    pub unsafe fn at(&self, i: usize) -> T {
        assert!(i < self.len);
        // SAFETY: inside the allocation; no writer by contract.
        unsafe { self.ptr.add(i).read() }
    }
}

impl<T> Drop for Shared<T> {
    fn drop(&mut self) {
        // SAFETY: pointer and length are those of the boxed slice it was made from.
        drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(self.ptr, self.len)) });
    }
}

pub enum Samples {
    Eight([Shared<u8>; 3]),
    High([Shared<u16>; 3]),
}

/// The visible part of the planes for the frame of a picture. The thread that decodes it
/// copies rows as they become final, when they are still in its cache.
pub struct Output {
    /// Of every plane: the visible area, and by how many bits samples are brought up to the
    /// depth of the format.
    pub area: [Area; 3],
    pub up: [u32; 3],
    pub planes: [Vec<u8>; 3],
}

#[derive(Clone, Copy)]
pub struct Area {
    pub x: usize,
    pub y: usize,
    pub w: usize,
    pub h: usize,
}

/// Progress of a picture that is finished.
pub const DONE: usize = usize::MAX;

/// A picture: planes without padding (the width is the distance of the rows) and motion.
///
/// It is shared by the thread that decodes it and those that predict from it. There is one
/// writer, the job of the picture. It publishes how many rows of luma samples are final
/// (chroma: half of it); others touch only rows below that count, and the motion of coding
/// tree block rows that are decoded (`motion_rows`). Published rows are not written again,
/// and the writer in turn takes no mutable slice that has a published row in it. After
/// `DONE` there is no writer until the decoder reuses the picture as its only owner.
pub struct Picture {
    pub samples: Samples,
    /// What the frame made of the picture gets, if it is shown.
    pub output: Mutex<Option<Output>>,
    /// Width and height of the planes.
    pub size: [(usize, usize); 3],
    pub motion: Shared<Motion>,
    /// Width of `motion`.
    pub motion_w: usize,
    /// The slice of every coding tree block, and the references of those slices.
    pub slice_of: Shared<u16>,
    pub slices: Vec<SliceRefs>,
    pub log2_ctb: u32,
    pub ctb_w: usize,
    progress: AtomicUsize,
    /// Somebody may be waiting.
    waiting: AtomicBool,
    lock: Mutex<()>,
    changed: Condvar,
}

/// The rows behind the last coding tree block row decoded that may still change: three by
/// deblocking the edge below, and one more that sample adaptive offset looks at.
pub const PENDING: usize = 4;

impl Picture {
    pub fn new(s: &Sps) -> Picture {
        let chroma = (s.width / 2, s.height / 2);
        let size = [(s.width, s.height), chroma, chroma];
        let samples = if s.bit_depth_luma == 8 && s.bit_depth_chroma == 8 {
            Samples::Eight(size.map(|(w, h)| Shared::new(0, w * h)))
        } else {
            Samples::High(size.map(|(w, h)| Shared::new(0, w * h)))
        };
        let motion_w = s.width / 4;
        Picture {
            samples,
            output: Mutex::new(None),
            size,
            motion: Shared::new(Motion::NONE, motion_w * (s.height / 4)),
            motion_w,
            slice_of: Shared::new(0, s.ctb_w * s.ctb_h),
            slices: Vec::new(),
            log2_ctb: s.log2_ctb,
            ctb_w: s.ctb_w,
            progress: AtomicUsize::new(0),
            waiting: AtomicBool::new(false),
            lock: Mutex::new(()),
            changed: Condvar::new(),
        }
    }

    /// Can pictures of this sequence be decoded into it, and refer to it?
    pub fn fits(&self, s: &Sps) -> bool {
        let high = s.bit_depth_luma > 8 || s.bit_depth_chroma > 8;
        self.size[0] == (s.width, s.height)
            && self.log2_ctb == s.log2_ctb
            && matches!(self.samples, Samples::High(_)) == high
    }

    /// Prepare for another picture.
    pub fn restart(&mut self, slices: Vec<SliceRefs>) {
        self.slices = slices;
        *self.progress.get_mut() = 0;
        *self.waiting.get_mut() = false;
    }

    /// `rows` rows of luma are final from now on.
    pub fn publish(&self, rows: usize) {
        self.progress.store(rows, Ordering::SeqCst);
        if self.waiting.swap(false, Ordering::SeqCst) {
            drop(self.lock.lock().unwrap_or_else(|e| e.into_inner()));
            self.changed.notify_all();
        }
    }

    /// Copy the rows that `publish(rows)` makes final to the output.
    pub fn deliver(&self, rows: usize) {
        let mut output = self.output.lock().unwrap_or_else(|e| e.into_inner());
        let Some(o) = output.as_mut() else { return };
        for c in 0..3 {
            let (area, up, to) = (o.area[c], o.up[c], &mut o.planes[c]);
            let (stride, height) = self.size[c];
            let end = if rows == DONE { height } else { rows >> (c > 0) as u32 };
            let bytes = area.w * if matches!(self.samples, Samples::High(_)) { 2 } else { 1 };
            let first = area.y + to.len() / bytes.max(1);
            for y in first..end.min(area.y + area.h) {
                let row = y * stride + area.x..y * stride + area.x + area.w;
                // SAFETY (both): rows that are final, so nobody writes to them.
                match &self.samples {
                    Samples::Eight(p) => to.extend_from_slice(unsafe { p[c].get(row) }),
                    Samples::High(p) => {
                        let row = unsafe { p[c].get(row) };
                        if up == 0 && cfg!(target_endian = "little") {
                            // SAFETY: samples without padding, as the bytes they are made of.
                            to.extend_from_slice(unsafe {
                                std::slice::from_raw_parts(row.as_ptr().cast(), 2 * row.len())
                            });
                        } else {
                            to.extend(row.iter().flat_map(|v| (v << up).to_le_bytes()));
                        }
                    }
                }
            }
        }
    }

    pub fn finished(&self) -> bool {
        self.progress.load(Ordering::Acquire) == DONE
    }

    /// Wait until `rows` rows of luma are final; the number that is.
    #[inline]
    pub fn wait(&self, rows: usize) -> usize {
        let there = self.progress.load(Ordering::Acquire);
        if there >= rows {
            there
        } else {
            self.block(rows)
        }
    }

    #[cold]
    fn block(&self, rows: usize) -> usize {
        // (most waits are short)
        for _ in 0..200 {
            std::hint::spin_loop();
            let there = self.progress.load(Ordering::Acquire);
            if there >= rows {
                return there;
            }
        }
        let mut guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            self.waiting.store(true, Ordering::SeqCst);
            let there = self.progress.load(Ordering::SeqCst);
            if there >= rows {
                return there;
            }
            guard = self.changed.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// What `publish` says when the coding tree block row `row` is decoded.
    pub fn rows_after(&self, row: usize) -> usize {
        let end = (row + 1) << self.log2_ctb;
        if end >= self.size[0].1 {
            DONE
        } else {
            end - PENDING
        }
    }
}

impl Picture {
    /// The hash of a "decoded picture hash" SEI message (D.3.19) of the picture.
    pub fn hash(&self, method: u8, s: &Sps, md5: fn(&[u8]) -> [u8; 16]) -> Option<Vec<u8>> {
        let mut out = Vec::new();
        for c in 0..3 {
            let wide = if c == 0 { s.bit_depth_luma } else { s.bit_depth_chroma } > 8;
            self.wait(DONE);
            // SAFETY: the picture is finished.
            let v: Vec<u16> = unsafe {
                match &self.samples {
                    Samples::Eight(p) => p[c].get(0..p[c].len()).iter().map(|v| *v as u16).collect(),
                    Samples::High(p) => p[c].get(0..p[c].len()).to_vec(),
                }
            };
            match method {
                0 if wide => out.extend(md5(&v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())),
                0 => out.extend(md5(&v.iter().map(|v| *v as u8).collect::<Vec<u8>>())),
                1 => {
                    let mut crc = 0xffffu32;
                    let mut feed = |byte: u32| {
                        for i in (0..8).rev() {
                            let top = crc >> 15 & 1;
                            crc = (crc << 1 | byte >> i & 1) & 0xffff ^ top * 0x1021;
                        }
                    };
                    for v in &v {
                        feed(*v as u32 & 255);
                        if wide {
                            feed(*v as u32 >> 8);
                        }
                    }
                    feed(0);
                    feed(0);
                    out.extend((crc as u16).to_be_bytes());
                }
                2 => {
                    let mut sum = 0u32;
                    for (i, v) in v.iter().enumerate() {
                        let (x, y) = (i % self.size[c].0, i / self.size[c].0);
                        let mask = ((x ^ y ^ (x >> 8) ^ (y >> 8)) & 255) as u32;
                        sum = sum.wrapping_add(*v as u32 & 255 ^ mask);
                        if wide {
                            sum = sum.wrapping_add(*v as u32 >> 8 ^ mask);
                        }
                    }
                    out.extend(sum.to_be_bytes());
                }
                _ => return None,
            }
        }
        Some(out)
    }
}
