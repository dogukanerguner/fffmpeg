//! Decoded pictures: padded sample planes plus the motion data later pictures need.
use crate::ps::Format;
use fffmpeg_core::{PictureType, Rational};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// Rows replicated above and below the luma plane. Motion compensation clamps the
/// vertical block position so that every read (including the 6-tap filter margins)
/// stays inside. There is no border left and right: rows are exactly the picture width
/// apart, the same layout as an output frame, and blocks that reach over the left or
/// right edge are assembled in a scratch buffer.
pub const PAD_LUMA: usize = 32;
/// Rows above and below each chroma plane of 4:2:0 video (else as for luma).
pub const PAD_CHROMA: usize = 16;

/// A motion vector in quarter luma samples.
#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Mv {
    pub x: i16,
    pub y: i16,
}

impl Mv {
    /// Both components as one word, for equality tests.
    #[inline(always)]
    pub fn as_u32(self) -> u32 {
        (self.x as u16 as u32) | ((self.y as u16 as u32) << 16)
    }

    pub const ZERO: Mv = Mv { x: 0, y: 0 };
}

/// Not a reference picture.
pub const REF_NONE: u8 = 0;
pub const REF_SHORT: u8 = 1;
pub const REF_LONG: u8 = 2;

/// Progress value of a picture that is completely decoded (borders included).
pub const DONE: i32 = i32::MAX;

/// A heap array that is only reached through raw pointers, so that one thread can write
/// parts of it while others read different parts.
struct RawBuf<T> {
    ptr: *mut T,
    len: usize,
}

impl<T: Clone> RawBuf<T> {
    fn new(value: T, len: usize) -> RawBuf<T> {
        let b = vec![value; len].into_boxed_slice();
        RawBuf { ptr: Box::into_raw(b) as *mut T, len }
    }
}

impl<T> Drop for RawBuf<T> {
    fn drop(&mut self) {
        // SAFETY: `ptr` and `len` come from `Box::into_raw` of a boxed slice.
        unsafe { drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(self.ptr, self.len))) };
    }
}

/// The mean quantiser of a picture is not known.
const NO_QP: i32 = i32::MIN;

/// Sample planes and motion data of one picture, shared between the thread that decodes
/// the picture and the threads that predict from it.
///
/// Access protocol: exactly one writer (the job decoding the picture, or the decoder
/// thread while no job has it). The writer publishes how many luma rows are final with
/// [`PicBuf::publish`]; other threads only read sample rows below the published count
/// (chroma: half of it) and motion data of macroblock rows that the count covers, after
/// having observed the count. Published rows are never written again.
///
/// Samples of more than 8 bits take two bytes. Pointers to samples are byte pointers
/// and strides count bytes in any case; the storage is aligned for both.
///
/// There is one count per field parity. A picture coded as a frame advances both
/// together, in frame rows. A picture coded as two fields has one writer per field
/// (they write different rows and different table entries), each advancing the count
/// of its field, in rows of that field.
///
/// Macroblock data is always stored in frame layout: the macroblock at column `x` of
/// frame macroblock row `r` is entry `r * mb_w + x`. A field macroblock of field row
/// `k` (in a field picture or in a field macroblock pair) is stored at row `2 * k` for
/// the top field and `2 * k + 1` for the bottom field.
pub struct PicBuf {
    /// In words, for the alignment.
    words: RawBuf<u64>,
    pub format: Format,
    off: [usize; 3],
    /// Luma stride in bytes.
    pub ls: usize,
    /// Chroma stride in bytes.
    pub cs: usize,
    pub mb_w: usize,
    pub mb_h: usize,
    /// Motion vectors, `[list][mb][4x4 block in raster order]`.
    mv: RawBuf<Mv>,
    /// Reference indices, `[list][mb][8x8 block]`; negative = list not used.
    ref_idx: RawBuf<i8>,
    /// Unique ids of the referenced pictures, same layout as `ref_idx`; -1 = none.
    ref_id: RawBuf<i32>,
    mb_type: RawBuf<u16>,
    /// Mean quantiser of the macroblocks in 256ths, once the picture is decoded, or [`NO_QP`].
    mean_qp: AtomicI32,

    /// Number of final luma rows per field parity, or [`DONE`].
    progress: [AtomicI32; 2],
    /// A thread is (or was) blocked in [`PicBuf::wait`].
    waiting: AtomicBool,
    lock: Mutex<()>,
    cond: Condvar,
}

// SAFETY: the buffers are plain memory; concurrent use follows the protocol above.
unsafe impl Send for PicBuf {}
unsafe impl Sync for PicBuf {}

impl PicBuf {
    pub fn new(mb_w: usize, mb_h: usize, format: Format) -> PicBuf {
        let h = mb_h * 16;
        let ls = Self::luma_stride(mb_w) << format.px();
        let (cw, ch) = format.mb_chroma();
        let cs = ls * cw / 16;
        let pad = Self::pad_chroma(format);
        let luma_size = ls * (h + 2 * PAD_LUMA);
        let chroma_size = cs * (mb_h * ch + 2 * pad);
        let off = [ls * PAD_LUMA, luma_size + cs * pad, luma_size + chroma_size + cs * pad];
        let mbs = mb_w * mb_h;
        PicBuf {
            // A few spare bytes behind the last row.
            words: RawBuf::new(0u64, (luma_size + 2 * chroma_size).div_ceil(8) + 8),
            format,
            off,
            ls,
            cs,
            mb_w,
            mb_h,
            mv: RawBuf::new(Mv::ZERO, mbs * 32),
            ref_idx: RawBuf::new(-1, mbs * 8),
            ref_id: RawBuf::new(-1, mbs * 8),
            mb_type: RawBuf::new(0, mbs),
            mean_qp: AtomicI32::new(NO_QP),
            progress: [AtomicI32::new(0), AtomicI32::new(0)],
            waiting: AtomicBool::new(false),
            lock: Mutex::new(()),
            cond: Condvar::new(),
        }
    }

    /// Rows above and below each chroma plane.
    fn pad_chroma(format: Format) -> usize {
        if format.mb_chroma().1 == 8 {
            PAD_CHROMA
        } else {
            PAD_LUMA
        }
    }

    /// All samples, as bytes.
    fn bytes(&self) -> (*mut u8, usize) {
        (self.words.ptr as *mut u8, self.words.len * 8)
    }

    /// Width in bytes and height in rows of the samples of plane `p`.
    fn dims(&self, p: usize) -> (usize, usize) {
        let (w, h) = if p == 0 { (16, 16) } else { self.format.mb_chroma() };
        ((self.mb_w * w) << self.format.px(), self.mb_h * h)
    }

    /// Distance between luma rows in samples: the picture width, except for pictures narrower than
    /// the widest block with filter margins that the edge scratch buffer must hold.
    pub fn luma_stride(mb_w: usize) -> usize {
        (mb_w * 16).max(32)
    }

    /// Pointer to the first byte of sample (0, 0) of plane `p`.
    #[inline]
    pub fn plane(&self, p: usize) -> *mut u8 {
        // SAFETY: offsets are inside `buf` by construction.
        unsafe { self.bytes().0.add(self.off[p]) }
    }

    #[inline]
    pub fn mv(&self) -> *mut Mv {
        self.mv.ptr
    }

    #[inline]
    pub fn ref_idx(&self) -> *mut i8 {
        self.ref_idx.ptr
    }

    #[inline]
    pub fn ref_id(&self) -> *mut i32 {
        self.ref_id.ptr
    }

    #[inline]
    pub fn mb_type(&self) -> *mut u16 {
        self.mb_type.ptr
    }

    /// Remember the mean of the macroblocks' quantisers `qps`, which have `offset` added, for
    /// [`PicBuf::export_hints`]; without any it is unknown.
    pub fn set_mean_qp(&self, qps: &[u8], offset: i32) {
        let sum: i64 = qps.iter().map(|&q| q as i64).sum();
        let mean = (sum * 256).checked_div(qps.len() as i64).map_or(NO_QP, |m| m as i32 - offset * 256);
        self.mean_qp.store(mean, Ordering::Relaxed);
    }

    /// The coding decisions of this picture, for an encoder that codes it again. Only once
    /// the picture is completely decoded, and only of a picture coded as a frame.
    pub fn export_hints(&self, h: &mut fffmpeg_core::hints::MbHints) {
        let mbs = self.mb_w * self.mb_h;
        (h.mb_w, h.mb_h) = (self.mb_w, self.mb_h);
        // SAFETY: the tables hold `mbs` entries (16 vectors and 4 references per list each),
        // and nobody writes a picture that is complete.
        let (types, mv, ids) = unsafe {
            (
                std::slice::from_raw_parts(self.mb_type.ptr, mbs),
                std::slice::from_raw_parts(self.mv.ptr, mbs * 32),
                std::slice::from_raw_parts(self.ref_id.ptr, mbs * 8),
            )
        };
        if types.iter().any(|t| t & (1 << 11) != 0) {
            // Field macroblocks: their vectors mean something else.
            return;
        }
        h.mb_type = types.to_vec();
        h.qp = Some(self.mean_qp.load(Ordering::Relaxed)).filter(|&q| q != NO_QP).map(|q| q as f32 / 256.0);
        let w8 = self.mb_w * 2;
        for l in 0..2 {
            let mut mvs = vec![[0i16; 2]; mbs * 4];
            let mut refs = vec![-1i32; mbs * 4];
            for mb in 0..mbs {
                let (x, y) = (mb % self.mb_w, mb / self.mb_w);
                for b in 0..4 {
                    let to = (y * 2 + (b >> 1)) * w8 + x * 2 + (b & 1);
                    let id = ids[(l * mbs + mb) * 4 + b];
                    if id >= 0 && types[mb] & 7 == 0 {
                        let v = mv[(l * mbs + mb) * 16 + (b >> 1) * 8 + (b & 1) * 2];
                        mvs[to] = [v.x, v.y];
                        // (Reference ids are four times the picture's plus its structure.)
                        refs[to] = id >> 2;
                    }
                }
            }
            h.mv[l] = mvs;
            h.ref_id[l] = refs;
        }
    }

    /// Number of final luma rows of field `f` ([`DONE`] when it is complete).
    #[inline]
    pub fn progress(&self, f: usize) -> i32 {
        self.progress[f].load(Ordering::SeqCst)
    }

    /// The smaller of the two counts.
    #[inline]
    fn progress_min(&self) -> i32 {
        self.progress(0).min(self.progress(1))
    }

    /// Forget the progress of the previous use. Only while no other thread has the picture.
    pub fn restart(&self) {
        self.progress[0].store(0, Ordering::SeqCst);
        self.progress[1].store(0, Ordering::SeqCst);
        self.waiting.store(false, Ordering::SeqCst);
    }

    #[inline]
    fn wake(&self) {
        // Either this load sees the flag of a thread about to sleep, or that thread's
        // re-check (made after setting the flag) sees the new progress.
        if self.waiting.load(Ordering::SeqCst) {
            let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            self.cond.notify_all();
        }
    }

    /// Announce that `rows` luma rows of the frame are final (monotonically increasing).
    #[inline]
    pub fn publish(&self, rows: i32) {
        self.progress[0].store(rows, Ordering::SeqCst);
        self.progress[1].store(rows, Ordering::SeqCst);
        self.wake();
    }

    /// Announce that `rows` luma rows of field `f` are final.
    #[inline]
    pub fn publish_field(&self, f: usize, rows: i32) {
        self.progress[f].store(rows, Ordering::SeqCst);
        self.wake();
    }

    /// Block until both counts are at least `need`; returns the smaller one.
    pub fn wait(&self, need: i32) -> i32 {
        self.wait_for(|b| b.progress_min(), need)
    }

    /// Block until at least `need` rows of field `f` are final; returns the progress seen.
    pub fn wait_field(&self, f: usize, need: i32) -> i32 {
        self.wait_for(|b| b.progress(f), need)
    }

    fn wait_for(&self, get: impl Fn(&PicBuf) -> i32, need: i32) -> i32 {
        for _ in 0..WAIT_SPINS {
            let p = get(self);
            if p >= need {
                return p;
            }
            std::hint::spin_loop();
        }
        let mut guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            self.waiting.store(true, Ordering::SeqCst);
            let p = get(self);
            if p >= need {
                return p;
            }
            guard = self.cond.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Row `y` of plane `p`, `len` bytes starting at byte `x`.
    ///
    /// # Safety
    /// The row must be final (see the access protocol) and inside the plane.
    pub unsafe fn row(&self, p: usize, x: usize, y: usize, len: usize) -> &[u8] {
        let stride = if p == 0 { self.ls } else { self.cs };
        // SAFETY: guaranteed by the caller.
        unsafe { std::slice::from_raw_parts(self.plane(p).add(y * stride + x), len) }
    }

    /// Fill all planes with medium gray (stand-in for missing references).
    ///
    /// # Safety
    /// No other thread may access the picture.
    pub unsafe fn fill_gray(&self) {
        // SAFETY: exclusive access; the ranges are the whole allocations.
        unsafe {
            std::slice::from_raw_parts_mut(self.words.ptr, self.words.len).fill(self.format.gray());
            std::slice::from_raw_parts_mut(self.mv.ptr, self.mv.len).fill(Mv::ZERO);
            std::slice::from_raw_parts_mut(self.ref_idx.ptr, self.ref_idx.len).fill(-1);
            std::slice::from_raw_parts_mut(self.ref_id.ptr, self.ref_id.len).fill(-1);
            std::slice::from_raw_parts_mut(self.mb_type.ptr, self.mb_type.len).fill(0);
        }
    }

    /// Overwrite everything with values that depend on `seed` and look like valid data
    /// (test aid: makes a read of something not yet decoded show up in the output).
    ///
    /// # Safety
    /// No other thread may access the picture.
    pub unsafe fn poison(&self, seed: u32) {
        // SAFETY: exclusive access; the ranges are the whole allocations.
        unsafe {
            let (ptr, len) = self.bytes();
            let mask = if self.format.depth > 8 { ((1u32 << self.format.depth) - 1) as u16 } else { u16::MAX };
            let mask = mask.to_ne_bytes();
            for (i, b) in std::slice::from_raw_parts_mut(ptr, len).iter_mut().enumerate() {
                *b = (i as u32).wrapping_mul(2654435761).wrapping_add(seed.wrapping_mul(97)).to_le_bytes()[3];
                *b &= mask[i & 1];
            }
            poison_motion(
                seed,
                std::slice::from_raw_parts_mut(self.mv.ptr, self.mv.len),
                std::slice::from_raw_parts_mut(self.ref_idx.ptr, self.ref_idx.len),
                std::slice::from_raw_parts_mut(self.ref_id.ptr, self.ref_id.len),
                std::slice::from_raw_parts_mut(self.mb_type.ptr, self.mb_type.len),
            );
        }
    }

    /// Copy samples and motion data from another picture of the same geometry.
    ///
    /// # Safety
    /// No other thread may access `self`, and `src` must be completely decoded.
    pub unsafe fn copy_from(&self, src: &PicBuf) {
        assert!(self.words.len == src.words.len && self.mv.len == src.mv.len && self.format == src.format);
        // SAFETY: exclusive access to `self`, `src` is final, equal sizes checked above.
        unsafe {
            std::ptr::copy_nonoverlapping(src.words.ptr, self.words.ptr, self.words.len);
            std::ptr::copy_nonoverlapping(src.mv.ptr, self.mv.ptr, self.mv.len);
            std::ptr::copy_nonoverlapping(src.ref_idx.ptr, self.ref_idx.ptr, self.ref_idx.len);
            std::ptr::copy_nonoverlapping(src.ref_id.ptr, self.ref_id.ptr, self.ref_id.len);
            std::ptr::copy_nonoverlapping(src.mb_type.ptr, self.mb_type.ptr, self.mb_type.len);
        }
    }

    /// Luma rows `from..to` (4:2:0 chroma: `from / 2..to / 2`) are final: with row 0 the top
    /// border is written, with the last row the bottom border.
    ///
    /// # Safety
    /// Only the writer of the picture may call this, for rows that are not published yet.
    pub unsafe fn extend_rows(&self, from: usize, to: usize) {
        for p in 0..3 {
            let h = self.dims(p).1;
            let (a, b) = if h == self.mb_h * 16 { (from, to) } else { (from / 2, to / 2) };
            if a >= b {
                continue;
            }
            // SAFETY: as required of the caller.
            unsafe {
                if a == 0 {
                    self.extend_plane(p, false);
                }
                if b == h {
                    self.extend_plane(p, true);
                }
            }
        }
    }

    /// Write the border above (`bottom` = false) or below plane `p` from its first or
    /// last row.
    unsafe fn extend_plane(&self, p: usize, bottom: bool) {
        let (w, h) = self.dims(p);
        let (stride, pad) = if p == 0 { (self.ls, PAD_LUMA) } else { (self.cs, Self::pad_chroma(self.format)) };
        let base = self.plane(p);
        // SAFETY: the border rows are inside the padded plane and never published
        // before this call.
        unsafe {
            if bottom {
                let last = base.add((h - 1) * stride);
                for i in 1..=pad {
                    std::ptr::copy_nonoverlapping(last, last.add(i * stride), w);
                }
            } else {
                for i in 1..=pad {
                    std::ptr::copy_nonoverlapping(base, base.sub(i * stride), w);
                }
            }
        }
    }

    /// Write the border above the picture; its first row must be final.
    ///
    /// # Safety
    /// Only a writer of the picture may call this, before the row is published.
    pub unsafe fn extend_top(&self) {
        for p in 0..3 {
            // SAFETY: as required of the caller.
            unsafe { self.extend_plane(p, false) };
        }
    }

    /// Write the border below the picture; its last row must be final.
    ///
    /// # Safety
    /// As for [`PicBuf::extend_top`].
    pub unsafe fn extend_bottom(&self) {
        for p in 0..3 {
            // SAFETY: as required of the caller.
            unsafe { self.extend_plane(p, true) };
        }
    }

    /// Stand in for a field that was never decoded: copy the rows of field `present`
    /// (samples and motion) over the rows of the other field and write that field's
    /// border.
    ///
    /// # Safety
    /// Field `present` must be final and no thread may be writing the picture.
    pub unsafe fn fill_missing_field(&self, present: usize) {
        for p in 0..3 {
            let (w, h) = self.dims(p);
            let stride = if p == 0 { self.ls } else { self.cs };
            let base = self.plane(p);
            // SAFETY: both rows of each pair are inside the plane; see the contract.
            unsafe {
                for y in (0..h).step_by(2) {
                    let src = base.add((y + present) * stride);
                    std::ptr::copy_nonoverlapping(src, base.add((y + (present ^ 1)) * stride), w);
                }
                self.extend_plane(p, present == 0);
            }
        }
        // The motion of the field goes with its samples: a picture that takes this
        // one as its colocated picture must not find what the buffer held before.
        // Macroblock row `r` of a field is row `2 * r + parity` of the tables.
        let (w, mbs) = (self.mb_w, self.mb_w * self.mb_h);
        // SAFETY: both rows of each pair are inside the tables; see the contract.
        unsafe {
            for r in (0..self.mb_h & !1).step_by(2) {
                let (src, dst) = ((r + present) * w, (r + (present ^ 1)) * w);
                std::ptr::copy_nonoverlapping(self.mb_type.ptr.add(src), self.mb_type.ptr.add(dst), w);
                for list in 0..2 {
                    let (src, dst) = (list * mbs + src, list * mbs + dst);
                    std::ptr::copy_nonoverlapping(self.mv.ptr.add(src * 16), self.mv.ptr.add(dst * 16), w * 16);
                    std::ptr::copy_nonoverlapping(self.ref_idx.ptr.add(src * 4), self.ref_idx.ptr.add(dst * 4), w * 4);
                    std::ptr::copy_nonoverlapping(self.ref_id.ptr.add(src * 4), self.ref_id.ptr.add(dst * 4), w * 4);
                }
            }
        }
    }
}

/// Fill motion tables with plausible but wrong data (see [`PicBuf::poison`]).
pub fn poison_motion(seed: u32, mv: &mut [Mv], ref_idx: &mut [i8], ref_id: &mut [i32], mb_type: &mut [u16]) {
    for (i, m) in mv.iter_mut().enumerate() {
        let v = (i as u32).wrapping_mul(40503).wrapping_add(seed);
        *m = Mv { x: (v % 61) as i16 - 30, y: ((v >> 8) % 61) as i16 - 30 };
    }
    ref_idx.fill(0);
    ref_id.fill(seed as i32 & 0xffff);
    // Inter 16x16 predicted from list 0.
    mb_type.fill((1 << 3) | (1 << 12));
}

/// Iterations of the lock-free check before a waiting thread goes to sleep.
const WAIT_SPINS: usize = 200;

/// A picture slot of the decoder: the shared buffers plus the bookkeeping that only the
/// decoder thread touches.
pub struct Picture {
    /// Sample and motion storage. Slots that have only held pictures decoded straight
    /// into their output frame have none.
    pub buf: Option<Arc<PicBuf>>,
    /// The output planes of a picture decoded straight into them (without threading).
    pub planes: Option<Vec<fffmpeg_core::Plane>>,
    pub mb_w: usize,
    pub mb_h: usize,
    pub format: Format,
    /// The decode job of this picture (frame threading only).
    pub job: Option<Arc<crate::thread::Job>>,

    /// Unique id of this picture (never reused within a decoder instance).
    pub id: i32,
    /// Picture order count of the frame: the smaller one of its fields.
    pub poc: i32,
    /// Picture order count of the top and bottom field; `i32::MAX` for a field that
    /// has not been decoded.
    pub field_poc: [i32; 2],
    /// Decoded as field pictures (one or two) and not as a frame.
    pub field_coded: bool,
    /// Fields marked as used for reference: bit 0 top, bit 1 bottom (`reference` tells
    /// whether short or long term).
    pub ref_mask: u8,
    pub frame_num: i32,
    /// `FrameNumWrap` / `PicNum` relative to the picture being decoded.
    pub pic_num: i32,
    pub long_idx: i32,
    pub reference: u8,
    /// Waiting in the output queue.
    pub output_pending: bool,
    /// Picture is being decoded.
    pub busy: bool,
    pub idr: bool,
    pub mmco_reset: bool,
    /// Created to fill a `frame_num` gap or as a stand-in for a missing reference.
    pub synthetic: bool,
    /// Decoded before the first recovery point; never output.
    pub discard: bool,
    pub pict_type: PictureType,
    pub pts: Option<i64>,
    pub duration: i64,
    pub time_base: Rational,
    pub crop: [usize; 4],
}

impl Picture {
    pub fn new(mb_w: usize, mb_h: usize, format: Format) -> Picture {
        Picture {
            buf: None,
            planes: None,
            mb_w,
            mb_h,
            format,
            job: None,
            id: -1,
            poc: 0,
            field_poc: [0; 2],
            field_coded: false,
            ref_mask: 0,
            frame_num: 0,
            pic_num: 0,
            long_idx: -1,
            reference: REF_NONE,
            output_pending: false,
            busy: false,
            idr: false,
            mmco_reset: false,
            synthetic: false,
            discard: false,
            pict_type: PictureType::Unknown,
            pts: None,
            duration: 0,
            time_base: Rational::new(1, 25),
            crop: [0; 4],
        }
    }

    /// Not needed by the decoder thread any more.
    pub fn is_unused(&self) -> bool {
        self.reference == REF_NONE && !self.output_pending && !self.busy
    }

    /// Not needed by the decoder thread any more, and not held by any decode job or by a
    /// frame that was given out.
    pub fn is_free(&self) -> bool {
        self.is_unused() && self.buf.as_ref().is_none_or(|b| Arc::strong_count(b) == 1)
    }
}
