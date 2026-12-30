//! Pictures: sample planes and the motion that later pictures refer to.
use crate::ps::Sps;
use crate::simd::{Kernels, Native};
use crate::v8::V8;
use std::alloc::{alloc, dealloc, handle_alloc_error, Layout};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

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

    /// The vectors are written as one word. (A processor has to wait where 8 bytes are read that
    /// were just written in parts, and motion is copied to the map at once.)
    #[inline(always)]
    pub fn of(a: Mv, b: Mv, ref_idx: [i8; 2]) -> Motion {
        let mut m = Motion { mv: [a, b], ref_idx };
        if cfg!(target_endian = "little") {
            let word = |v: Mv| v.x as u16 as u64 | (v.y as u16 as u64) << 16;
            let both = word(a) | word(b) << 32;
            // SAFETY: the vectors are the first 8 of the 12 bytes, and any bits are vectors.
            unsafe { (&raw mut m).cast::<u64>().write_unaligned(both) };
        }
        m
    }

    /// Is there a reference?
    #[inline(always)]
    pub fn exists(&self) -> bool {
        self.ref_idx != [-1; 2]
    }
}

/// The reference pictures of a slice, as far as later pictures need them: POC, long-term.
#[derive(Clone, Debug, Default)]
pub struct SliceRefs(pub [Vec<(i32, bool)>; 2]);

/// A heap array that is reached through raw pointers only, so that one thread can write
/// parts of it while others read different parts.
pub struct Shared<T> {
    ptr: *mut T,
    len: usize,
    _memory: Arc<Memory>,
}

// SAFETY: plain memory; who may touch which part when is up to the callers of the unsafe
// methods, see `Picture`.
unsafe impl<T: Send> Send for Shared<T> {}
unsafe impl<T: Sync> Sync for Shared<T> {}

/// The memory of a picture, which its [`Shared`] arrays are parts of.
///
/// Prediction reads rows of some pictures here and there, which are 2 KB and more apart: with
/// pages of 4 KB nearly every row takes a look into the page tables. So this is one block, and
/// where Linux has large pages for those who ask it is asked for them.
struct Memory {
    ptr: *mut u8,
    layout: Layout,
}

const LARGE_PAGE: usize = 2 << 20;

impl Memory {
    /// Uninitialised memory.
    fn new(size: usize) -> Memory {
        let large = size >= LARGE_PAGE;
        let align = if large { LARGE_PAGE } else { 64 };
        // (a page that would be at least half used is worth having)
        let size = if large && size % LARGE_PAGE >= LARGE_PAGE / 2 { size.next_multiple_of(LARGE_PAGE) } else { size };
        let layout = Layout::from_size_align(size.max(1), align).expect("size of a picture");
        // SAFETY: the size is not zero.
        let ptr = unsafe { alloc(layout) };
        if ptr.is_null() {
            handle_alloc_error(layout);
        }
        #[cfg(target_os = "linux")]
        if large {
            extern "C" {
                fn madvise(at: *mut u8, len: usize, advice: i32) -> i32;
            }
            const HUGE_PAGE: i32 = 14;
            // SAFETY: whole pages inside the allocation; it is a hint that changes no contents
            // (where it is not known it fails, and nothing is lost).
            unsafe { madvise(ptr, size / LARGE_PAGE * LARGE_PAGE, HUGE_PAGE) };
        }
        Memory { ptr, layout }
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        // SAFETY: allocated with this layout, and no array uses it any more.
        unsafe { dealloc(self.ptr, self.layout) }
    }
}

// SAFETY: just an allocation; who may touch what is up to the arrays in it.
unsafe impl Send for Memory {}
unsafe impl Sync for Memory {}

/// Hands out parts of a [`Memory`].
struct Parts {
    memory: Arc<Memory>,
    used: usize,
}

impl Parts {
    /// What `len` elements take up.
    fn size<T>(len: usize) -> usize {
        (len * std::mem::size_of::<T>()).next_multiple_of(64)
    }

    fn array<T: Copy>(&mut self, value: T, len: usize) -> Shared<T> {
        let at = self.used;
        self.used += Parts::size::<T>(len);
        assert!(self.used <= self.memory.layout.size() && std::mem::align_of::<T>() <= 64);
        // SAFETY: a part of the allocation that nobody else has, aligned to 64 bytes; all of it
        // is written before it is read.
        unsafe {
            let ptr = self.memory.ptr.add(at).cast::<T>();
            for i in 0..len {
                ptr.add(i).write(value);
            }
            Shared { ptr, len, _memory: self.memory.clone() }
        }
    }
}

impl<T: Copy> Shared<T> {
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

    /// # Safety
    /// Nobody writes to the element at the same time.
    #[inline]
    pub unsafe fn at(&self, i: usize) -> T {
        assert!(i < self.len);
        // SAFETY: inside the allocation; no writer by contract.
        unsafe { self.ptr.add(i).read() }
    }
}

pub enum Samples {
    Eight([Shared<u8>; 3]),
    High([Shared<u16>; 3]),
}

/// Progress of a picture that is finished.
pub const DONE: usize = usize::MAX;

/// A picture: planes without padding (the width is the distance of the rows) and motion.
///
/// It is shared by the thread that decodes it and those that predict from it. There is one
/// writer, the job of the picture. It publishes how many rows of luma samples are final
/// (of chroma as many or half of it, as it has rows); others touch only rows below that count, and the motion of coding
/// tree block rows that are decoded (`motion_rows`). Published rows are not written again,
/// and the writer in turn takes no mutable slice that has a published row in it. After
/// `DONE` there is no writer until the decoder reuses the picture as its only owner.
pub struct Picture {
    pub samples: Samples,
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
        let size = Picture::sizes(s);
        let motion_w = s.width / 4;
        let units = motion_w * (s.height / 4);
        let ctbs = s.ctb_w * s.ctb_h;
        let high = s.bit_depth_luma > 8 || s.bit_depth_chroma > 8;
        let bytes: usize = size.iter().map(|(w, h)| Parts::size::<u8>((w * h) << high as u32)).sum();
        let all = bytes + Parts::size::<Motion>(units) + Parts::size::<u16>(ctbs);
        let mut parts = Parts { memory: Arc::new(Memory::new(all)), used: 0 };
        let samples = if !high {
            Samples::Eight(size.map(|(w, h)| parts.array(0, w * h)))
        } else {
            Samples::High(size.map(|(w, h)| parts.array(0, w * h)))
        };
        Picture {
            samples,
            size,
            motion: parts.array(Motion::NONE, units),
            motion_w,
            slice_of: parts.array(0, ctbs),
            slices: Vec::new(),
            log2_ctb: s.log2_ctb,
            ctb_w: s.ctb_w,
            progress: AtomicUsize::new(0),
            waiting: AtomicBool::new(false),
            lock: Mutex::new(()),
            changed: Condvar::new(),
        }
    }

    /// Width and height of the planes; those of chroma are empty if there is none.
    fn sizes(s: &Sps) -> [(usize, usize); 3] {
        [0, 1, 2].map(|c| {
            let (across, down) = s.sub(c);
            if c < s.planes() {
                (s.width >> across, s.height >> down)
            } else {
                (0, 0)
            }
        })
    }

    /// Can pictures of this sequence be decoded into it, and refer to it?
    pub fn fits(&self, s: &Sps) -> bool {
        let high = s.bit_depth_luma > 8 || s.bit_depth_chroma > 8;
        self.size == Picture::sizes(s)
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
        for c in 0..s.planes() {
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
