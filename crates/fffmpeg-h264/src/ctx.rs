//! Slice decoding context: per-picture macroblock tables, per-macroblock neighbour
//! caches and the macroblock loop.
//!
//! Layout of the neighbour caches (motion vectors, reference indices, intra modes,
//! luma coefficient counts): 8 entries per row, the 4x4 block at `(x, y)` of the
//! current macroblock lives at `12 + x + 8 * y`. Its left neighbour is at `-1`, the
//! top one at `-8`, top-left at `-9` and top-right at `-7`.
use crate::bits::BitReader;
use crate::cabac::{Cabac, NUM_CTX};
use crate::dsp::Dsp;
use crate::pic::{Mv, PicBuf, Picture, DONE};
use crate::ps::{Format, Pps};
use crate::tables::{
    CHROMA_QP, FIELD4, FIELD4_T, FIELD8_CAVLC, FIELD8_T, SIG_CTX_8X8, SIG_CTX_8X8_FIELD, ZIGZAG4, ZIGZAG4_T,
    ZIGZAG8_CAVLC, ZIGZAG8_T,
};
use fffmpeg_core::{Plane, Samples};
use std::sync::Arc;

// Macroblock type flags.
pub const MB_I_NXN: u16 = 1 << 0;
pub const MB_I16: u16 = 1 << 1;
pub const MB_PCM: u16 = 1 << 2;
pub const MB_INTRA: u16 = MB_I_NXN | MB_I16 | MB_PCM;
pub const MB_16X16: u16 = 1 << 3;
pub const MB_16X8: u16 = 1 << 4;
pub const MB_8X16: u16 = 1 << 5;
pub const MB_8X8: u16 = 1 << 6;
pub const MB_SKIP: u16 = 1 << 7;
/// Whole macroblock predicted in direct mode (B_Skip, B_Direct_16x16).
pub const MB_DIRECT: u16 = 1 << 8;
pub const MB_T8X8: u16 = 1 << 9;
/// All 16 blocks share one motion (both lists). Set by motion compensation.
pub const MB_UNIFORM: u16 = 1 << 10;
/// Field macroblock: every macroblock of a field picture, and the macroblocks of a
/// field pair in a macroblock-adaptive frame.
pub const MB_FIELD: u16 = 1 << 11;
pub const MB_P0L0: u16 = 1 << 12;
pub const MB_P1L0: u16 = 1 << 13;
pub const MB_P0L1: u16 = 1 << 14;
pub const MB_P1L1: u16 = 1 << 15;

// Sub-macroblock type flags.
pub const SUB_8X8: u8 = 1;
pub const SUB_8X4: u8 = 2;
pub const SUB_4X8: u8 = 4;
pub const SUB_4X4: u8 = 8;
pub const SUB_L0: u8 = 16;
pub const SUB_L1: u8 = 32;
pub const SUB_DIRECT: u8 = 64;

/// Reference cache value: the list is not used by that block (or it is intra).
pub const REF_NOT_USED: i8 = -1;
/// Reference cache value: the neighbour is not available.
pub const REF_UNAVAILABLE: i8 = -2;

/// Picture structures; the value minus one is the field parity.
pub const PICT_TOP: u8 = 1;
pub const PICT_BOTTOM: u8 = 2;
pub const PICT_FRAME: u8 = 3;

pub const SLICE_P: u8 = 0;
pub const SLICE_B: u8 = 1;
pub const SLICE_I: u8 = 2;

/// Decoding failure inside slice data; turned into `Error::InvalidData` by the caller.
pub type R<T> = Result<T, &'static str>;

/// A reference picture (a frame or one field of a frame) as seen by the macroblock
/// decoder.
#[derive(Clone, Copy)]
pub struct RefPic {
    /// The shared picture, for progress queries; null for an empty entry.
    pub buf: *const PicBuf,
    /// Sample (0, 0) of each plane; for a field its first row.
    pub planes: [*const u8; 3],
    /// Motion tables of the frame (see `PicBuf` for the layout).
    pub mv: *const Mv,
    pub ref_idx: *const i8,
    pub ref_id: *const i32,
    pub mb_type: *const u16,
    /// Identifies the picture: four times the unique id of the frame plus `structure`.
    pub id: i32,
    /// Picture order count of the frame or field.
    pub poc: i32,
    /// Picture order counts of both fields of the frame.
    pub field_poc: [i32; 2],
    pub long_term: bool,
    /// `PICT_FRAME`, or which field of the frame this entry is.
    pub structure: u8,
    /// The frame was decoded as field pictures.
    pub field_coded: bool,
    /// Added to the vertical chroma vector: the two fields of a frame are half a chroma
    /// row apart, so prediction between fields of different parity is shifted.
    pub cmv_off: i16,
}

impl RefPic {
    pub fn none() -> RefPic {
        RefPic {
            buf: std::ptr::null(),
            planes: [std::ptr::null(); 3],
            mv: std::ptr::null(),
            ref_idx: std::ptr::null(),
            ref_id: std::ptr::null(),
            mb_type: std::ptr::null(),
            id: -1,
            poc: 0,
            field_poc: [0; 2],
            long_term: false,
            structure: PICT_FRAME,
            field_coded: false,
            cmv_off: 0,
        }
    }

    /// The frame in `pic`, or one of its fields.
    pub fn of(pic: &Picture, structure: u8) -> RefPic {
        let Some(b) = pic.buf.as_deref() else { return RefPic::none() };
        let frame = RefPic {
            buf: b,
            planes: [b.plane(0), b.plane(1), b.plane(2)],
            mv: b.mv(),
            ref_idx: b.ref_idx(),
            ref_id: b.ref_id(),
            mb_type: b.mb_type(),
            id: pic.id * 4 + PICT_FRAME as i32,
            poc: pic.poc,
            field_poc: pic.field_poc,
            long_term: pic.reference == crate::pic::REF_LONG,
            structure: PICT_FRAME,
            field_coded: pic.field_coded,
            cmv_off: 0,
        };
        if structure == PICT_FRAME {
            frame
        } else {
            frame.field(structure as usize - 1, b.ls, b.cs)
        }
    }

    /// Field `parity` of this frame entry; `ls` / `cs` are the frame strides.
    pub fn field(&self, parity: usize, ls: usize, cs: usize) -> RefPic {
        if self.buf.is_null() {
            return *self;
        }
        let mut f = *self;
        // SAFETY: the second row of each plane is inside the picture.
        unsafe {
            f.planes =
                [self.planes[0].add(parity * ls), self.planes[1].add(parity * cs), self.planes[2].add(parity * cs)];
        }
        f.id = (self.id & !3) | (parity as i32 + 1);
        f.poc = self.field_poc[parity];
        f.structure = parity as u8 + 1;
        f
    }
}

/// What the macroblock decoder needs to know about the picture it starts.
#[derive(Clone, Copy)]
pub struct PicStart {
    /// `PICT_FRAME`, `PICT_TOP` or `PICT_BOTTOM`.
    pub structure: u8,
    /// A frame with macroblock-adaptive frame/field coding.
    pub mbaff: bool,
    /// The other field of the frame has been decoded into the same storage.
    pub second_field: bool,
    /// Picture order count of the frame or field.
    pub poc: i32,
    /// Picture order counts of the fields (only meaningful for frames).
    pub field_poc: [i32; 2],
    pub is_ref: bool,
    /// The sequence allows field coding (`frame_mbs_only_flag` is 0): reference
    /// pictures may be structured differently from this picture.
    pub interlaced: bool,
}

/// Empty planes with room for a picture of `mb_w` x `mb_h` macroblocks that is decoded
/// straight into its output frame: rows are exactly the picture width apart, with a few
/// spare bytes at the end. The samples are written into the spare capacity and the
/// planes get their length from [`finish_frame_planes`]. Only for geometries where
/// [`frame_planes_possible`] holds.
pub fn alloc_frame_planes(mb_w: usize, mb_h: usize) -> Vec<Plane> {
    let (w, h) = (mb_w * 16, mb_h * 16);
    [(w, h), (w / 2, h / 2), (w / 2, h / 2)]
        .iter()
        .map(|&(w, h)| Plane { data: fffmpeg_core::planepool::take(w * h + 64).into(), stride: w })
        .collect()
}

/// A picture can be decoded straight into tight output planes when nothing is cropped
/// on the left, right or top, and its rows are as far apart as those of the reference
/// pictures (see [`PicBuf::luma_stride`]).
pub fn frame_planes_possible(mb_w: usize, crop: [usize; 4]) -> bool {
    crop[0] == 0 && crop[1] == 0 && crop[2] == 0 && PicBuf::luma_stride(mb_w) == mb_w * 16
}

/// First byte of a row, first row, bytes per row and rows of the visible part of the
/// planes of a picture.
fn visible(buf: &PicBuf, crop: [usize; 4]) -> [(usize, usize, usize, usize); 3] {
    let (w, h) = (buf.mb_w * 16 - crop[0] - crop[1], buf.mb_h * 16 - crop[2] - crop[3]);
    let (cw, ch) = buf.format.mb_chroma();
    let (sx, sy, px) = ((cw == 8) as usize, (ch == 8) as usize, buf.format.px());
    let chroma = ((crop[0] >> sx) << px, crop[2] >> sy, w.div_ceil(1 << sx) << px, h.div_ceil(1 << sy));
    [(crop[0] << px, crop[2], w << px, h), chroma, chroma]
}

/// The visible part of a finished picture as planes that keep `buf` alive, if its rows
/// follow each other without gaps ([`frame_planes_possible`], but rows cut off at the top
/// do no harm).
///
/// # Safety
/// The picture is finished, and nobody writes to the buffer before the planes are gone.
pub unsafe fn lend_planes(buf: &Arc<PicBuf>, crop: [usize; 4]) -> Option<Vec<Plane>> {
    if crop[0] != 0 || crop[1] != 0 || PicBuf::luma_stride(buf.mb_w) != buf.mb_w * 16 {
        return None;
    }
    let lend = |(i, &(_, y, w, rows)): (usize, &(usize, usize, usize, usize))| {
        // SAFETY: rows of the picture; the rest is up to the caller.
        let data = unsafe { Samples::lent(buf.row(i, 0, y, w * rows).as_ptr(), w * rows, buf.clone()) };
        Plane { data, stride: w }
    };
    Some(visible(buf, crop).iter().enumerate().map(lend).collect())
}

/// Give planes from [`alloc_frame_planes`] the length of the visible rows.
///
/// # Safety
/// Every sample of the picture must have been written (which [`Ctx::end_picture`]
/// guarantees for the planes passed to [`Ctx::begin_frame`]).
pub unsafe fn finish_frame_planes(planes: &mut [Plane], mb_h: usize, crop: [usize; 4]) {
    let h = mb_h * 16 - crop[3];
    for (i, p) in planes.iter_mut().enumerate() {
        let rows = if i == 0 { h } else { h.div_ceil(2) };
        debug_assert!(rows * p.stride <= p.data.capacity());
        // SAFETY: the bytes are initialised per the contract and inside the capacity.
        unsafe { p.data.to_mut().set_len(rows * p.stride) };
    }
}

/// Copy one row of samples to an output plane with non-temporal stores, which keep
/// the output out of the caches (x86-64; elsewhere an ordinary copy).
/// [`stream_rows_done`] must follow the last row.
///
/// # Safety
/// `src` is valid for reads and `dst` for writes of `len` bytes; they do not overlap.
#[inline(always)]
unsafe fn stream_row(dst: *mut u8, src: *const u8, len: usize) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: as for the function: every access is inside `len` bytes. SSE2 is part of
    // x86-64, and the streaming stores go to addresses aligned to 16 bytes.
    unsafe {
        use std::arch::x86_64::*;
        let head = dst.align_offset(16).min(len);
        std::ptr::copy_nonoverlapping(src, dst, head);
        let mut i = head;
        while i + 64 <= len {
            let (s, d) = (src.add(i) as *const __m128i, dst.add(i) as *mut __m128i);
            let a =
                [_mm_loadu_si128(s), _mm_loadu_si128(s.add(1)), _mm_loadu_si128(s.add(2)), _mm_loadu_si128(s.add(3))];
            _mm_stream_si128(d, a[0]);
            _mm_stream_si128(d.add(1), a[1]);
            _mm_stream_si128(d.add(2), a[2]);
            _mm_stream_si128(d.add(3), a[3]);
            i += 64;
        }
        std::ptr::copy_nonoverlapping(src.add(i), dst.add(i), len - i);
    }
    #[cfg(not(target_arch = "x86_64"))]
    // SAFETY: as for the function.
    unsafe {
        std::ptr::copy_nonoverlapping(src, dst, len)
    }
}

/// Make the rows written by [`stream_row`] visible to other threads in the usual order.
#[inline(always)]
fn stream_rows_done() {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE is part of x86-64.
    unsafe {
        std::arch::x86_64::_mm_sfence()
    }
}

/// Copy the visible part of a finished picture into tight planes (reusing the storage
/// of `planes` when it comes from [`alloc_frame_planes`]: all output planes of a stream
/// then have the same allocation size, which lets the allocator recycle them).
///
/// `stream` writes the planes past the caches. With frame threading the decoder does
/// not touch them again and the picture is not in this thread's cache either: measured
/// on three x86-64 server CPU models, that took 1 to 4 % less CPU time with four
/// threads. With one thread it took about 1 % more, so that path copies normally.
pub fn copy_planes(buf: &PicBuf, crop: [usize; 4], planes: &mut Vec<Plane>, stream: bool) {
    planes.resize_with(3, || Plane { data: Default::default(), stride: 0 });
    for (i, &(x0, y0, pw, ph)) in visible(buf, crop).iter().enumerate() {
        let p = &mut planes[i];
        p.stride = pw;
        let data = p.data.to_mut();
        data.clear();
        data.reserve(pw * ph);
        if !stream {
            for y in 0..ph {
                // SAFETY: the caller passes a finished picture; the rows are inside it.
                data.extend_from_slice(unsafe { buf.row(i, x0, y0 + y, pw) });
            }
            continue;
        }
        for y in 0..ph {
            // SAFETY: the caller passes a finished picture; the rows are inside it, and
            // the destination row is inside the capacity reserved above.
            unsafe {
                let src = buf.row(i, x0, y0 + y, pw);
                stream_row(data.as_mut_ptr().add(y * pw), src.as_ptr(), pw);
            }
        }
        // SAFETY: all `pw * ph` bytes have been written.
        unsafe { data.set_len(pw * ph) };
    }
    if stream {
        stream_rows_done();
    }
}

/// Deblocking parameters of one slice, kept for the whole picture because the filter
/// runs one macroblock row behind the decoder.
#[derive(Clone, Copy, Default)]
pub struct SliceDeblock {
    /// `disable_deblocking_filter_idc`.
    pub idc: u8,
    pub alpha_offset: i8,
    pub beta_offset: i8,
    pub chroma_qp_offset: [i8; 2],
}

#[derive(Clone, Copy, Default)]
pub struct WeightEntry {
    pub luma: [i16; 2],
    pub chroma: [[i16; 2]; 2],
    pub luma_flag: bool,
    pub chroma_flag: bool,
}

/// CABAC context offsets of `significant_coeff_flag` and `last_significant_coeff_flag`
/// by block category (0 Intra16x16 DC, 1 Intra16x16 AC, 2 luma 4x4, 3 chroma DC,
/// 4 chroma AC, 5 luma 8x8), for frame and field macroblocks.
///
/// In 4:4:4 video Cb has the categories 6 to 9 and Cr 10 to 13 (as 0, 1, 2 and 5 for luma),
/// with contexts `PLANE_CTX` and twice that further on.
pub static SIG_BASE: [[u16; 14]; 2] = [planes([105, 120, 134, 149, 152, 402]), planes([277, 292, 306, 321, 324, 436])];
pub static LAST_BASE: [[u16; 14]; 2] = [planes([166, 181, 195, 210, 213, 417]), planes([338, 353, 367, 382, 385, 451])];
/// Where the interleaved flags (see `cabac::slot`) of each category start.
pub static MAP_BASE: [[u16; 14]; 2] = [maps(&SIG_BASE[0], 105), maps(&SIG_BASE[1], 277)];

/// The categories of all planes from those of luma and 4:2:0 chroma.
pub const fn planes(luma: [u16; 6]) -> [u16; 14] {
    let mut t = [0; 14];
    let mut cat = 0;
    while cat < 14 {
        t[cat] = if cat < 6 {
            luma[cat]
        } else {
            luma[[0, 1, 2, 5][(cat - 6) % 4]] + (crate::cabac::PLANE_CTX * (1 + (cat - 6) / 4)) as u16
        };
        cat += 1;
    }
    t
}

const fn maps(sig: &[u16; 14], first: u16) -> [u16; 14] {
    let mut t = [0; 14];
    let mut cat = 0;
    while cat < 14 {
        let plane = if cat < 6 { 0 } else { (crate::cabac::PLANE_CTX * (1 + (cat - 6) / 4)) as u16 };
        t[cat] = 2 * (sig[cat] - plane) - first + plane;
        cat += 1;
    }
    t
}

/// Aligned coefficient storage: 16 luma, 4 Cb and 4 Cr blocks of 16. With `Ctx::ext`
/// the coefficients are `i32` and there are 16 blocks of each plane.
#[repr(C, align(64))]
pub struct Coefs(pub [i16; 2 * 48 * 16]);

/// Macroblock rows in the motion tables of a picture that no other picture predicts from.
pub const WINDOW_ROWS: usize = 8;

pub struct Ctx {
    // ---- geometry ----
    pub mb_w: usize,
    /// Height of a frame in macroblocks.
    pub fmb_h: usize,
    /// Macroblocks per frame: the size of the per-picture tables (see `PicBuf` for
    /// their layout).
    pub mbs: usize,
    /// Macroblock rows of the structure being decoded: of the frame, of the field
    /// picture, or (macroblock-adaptive frames) of the frame or field the current
    /// macroblock belongs to. Sample positions are relative to that structure.
    pub mb_h: usize,
    /// Macroblock rows and macroblocks of the current picture.
    pub pic_rows: usize,
    pub pic_mbs: usize,
    /// Table index distance between vertically adjacent macroblocks of the picture
    /// (twice the width for a field picture), and the index of its first macroblock.
    pub row_step: usize,
    pub xy_base: usize,

    // ---- sample format (see `Format`) ----
    pub format: Format,
    /// Anything but 8-bit 4:2:0. The macroblock functions have a const parameter `X`
    /// of the same meaning: with `X` the coefficients are 32 bits wide and the fields
    /// below apply; without it they have the values of 8-bit 4:2:0.
    pub ext: bool,
    /// A sample takes `1 << px` bytes.
    pub px: u32,
    /// Added to the QPs of the syntax in `qp`, `qpc` and `qp_tab`.
    pub qp_off: i32,
    /// Size in samples of the chroma block of a macroblock.
    pub mb_cw: usize,
    pub mb_ch: usize,

    // ---- current picture ----
    /// `PICT_FRAME`, `PICT_TOP` or `PICT_BOTTOM`.
    pub structure: u8,
    /// Macroblock-adaptive frame/field frame.
    pub mbaff: bool,
    pub second_field: bool,
    /// The sequence allows field coding; selects the macroblock decoding variant that
    /// copes with fields and with references of another structure.
    pub il: bool,
    /// Sample (0, 0) of the frame and its strides (in bytes, as all strides).
    pub frame_planes: [*mut u8; 3],
    pub frame_ls: isize,
    pub frame_cs: isize,
    /// Sample (0, 0) and strides of the structure being decoded (see `mb_h`).
    pub cur_planes: [*mut u8; 3],
    pub ls: isize,
    pub cs: isize,
    /// Picture order counts of the fields of the current frame.
    pub cur_field_poc: [i32; 2],
    ///
    /// Macroblock `mb` of list `l` is entry `l * list_mbs + mb` of the motion tables. With
    /// a window (see `slide_window`) the pointers stand for a table start outside of the
    /// allocation, so they are only offset with `wrapping_add`.
    pub cur_mv: *mut Mv,
    pub cur_ref_idx: *mut i8,
    pub cur_ref_id: *mut i32,
    pub cur_mb_type: *mut u16,
    /// Macroblocks from a list 0 entry of the motion tables to that of list 1.
    pub list_mbs: usize,
    /// First macroblock row in the motion tables when they are a window of
    /// `WINDOW_ROWS` rows of this context; `usize::MAX`: they hold the whole picture.
    pub window: usize,
    pub cur_poc: i32,
    /// The shared picture being decoded; null between pictures and for pictures decoded
    /// straight into an output frame.
    pub cur_buf: *const PicBuf,
    /// Between `begin_*` and `end_picture`.
    pub open: bool,
    /// The current picture is a reference: its borders are extended and its row
    /// progress is published while it is decoded.
    pub cur_is_ref: bool,
    /// Luma rows of the current picture that are final and have their borders.
    pub final_rows: usize,

    // ---- per picture macroblock tables ----
    /// Slice number of each macroblock, `u32::MAX` while not decoded.
    pub slice_table: Vec<u32>,
    pub qp_tab: Vec<u8>,
    /// Bits 0-3 luma, 4-5 chroma, 8 luma DC coded, 9 Cb DC coded, 10 Cr DC coded.
    pub cbp_tab: Vec<u16>,
    /// Coefficient counts per 4x4 block: luma in decoding order, then Cb, then Cr.
    pub nnz_tab: Vec<[u8; 24]>,
    /// The same for Cb and Cr of 4:2:2 and 4:4:4, blocks in raster order, four to a row
    /// (4:2:2 uses two of them).
    pub nnzc_tab: Vec<[[u8; 16]; 2]>,
    /// Bit `4 * y + x` set when the transform block covering luma 4x4 block (x, y) has coefficients.
    pub nz_mask: Vec<u16>,
    /// Intra NxN prediction modes: bottom row (4), then right column (4).
    pub ipred_tab: Vec<[i8; 8]>,
    pub chroma_mode_tab: Vec<u8>,
    /// Absolute motion vector differences (CABAC): bottom row (4), then right column (4).
    pub mvd_tab: [Vec<[[u8; 2]; 8]>; 2],
    /// Bit `b8` set when that 8x8 block was predicted in direct mode.
    pub direct_tab: Vec<u8>,
    /// Motion of the skipped macroblocks that do not move (`Ctx::still_key`), 0 for all
    /// other macroblocks. Only comparable within a slice.
    pub still_tab: Vec<u16>,
    /// No edge of the macroblock needs deblocking (known for runs of skipped ones).
    pub quiet_tab: Vec<bool>,
    pub slices: Vec<SliceDeblock>,
    /// First macroblock row not yet deblocked.
    pub deblock_row: usize,
    /// Number of macroblocks decoded in the current picture.
    pub decoded_mbs: usize,
    /// Addresses below this one have been given contents if no slice decoded them
    /// (see `fill_missing`).
    pub fill_pos: usize,
    /// One past the highest macroblock address decoded in the current picture, in the
    /// unit of `first_mb_in_slice`.
    pub mb_high: usize,
    /// Address of the current macroblock (or macroblock pair) in that unit.
    pub mb_addr: usize,

    // ---- slice state ----
    pub pps: Option<Arc<Pps>>,
    pub slice_num: u32,
    /// Address of the first macroblock of the slice.
    pub first_mb: usize,
    pub slice_type: u8,
    pub cabac_mode: bool,
    pub direct_8x8_inference: bool,
    pub direct_spatial: bool,
    pub transform_8x8_mode: bool,
    pub constrained_intra: bool,
    /// Number of reference indices of the current macroblock (doubled for the field
    /// macroblocks of a macroblock-adaptive frame).
    pub ref_count: [usize; 2],
    /// `num_ref_idx_active` of the slice.
    pub slice_ref_count: [usize; 2],
    /// Reference picture lists, `[set][list][index]`. Set 0 is the list of the picture
    /// (frames, or fields for a field picture). In a macroblock-adaptive frame, sets 1
    /// and 2 are the field lists used by top and bottom field macroblocks.
    pub refs: [[[RefPic; 32]; 2]; 3],
    /// The set used by the current macroblock.
    pub rs: usize,
    /// Luma rows of each reference known to be final (a cached copy of its progress),
    /// in rows of the reference as the set uses it; `i32::MIN` = not asked yet, so that
    /// even a block entirely above the picture (a row count of zero or less) waits for
    /// the top border to be written.
    pub ref_avail: [[[i32; 32]; 2]; 3],
    /// 0 = none, 1 = explicit, 2 = implicit.
    pub weight_mode: u8,
    pub luma_log2_denom: i32,
    pub chroma_log2_denom: i32,
    pub weights: [[WeightEntry; 32]; 2],
    /// Implicit bi-prediction weight of the list 0 sample, `[set][ref0][ref1]`.
    pub implicit_w0: [[[i16; 32]; 32]; 3],
    pub dist_scale: [[i32; 32]; 3],
    /// The colocated picture reference is a long term picture.
    pub col_long: bool,
    pub chroma_qp_offset: [i32; 2],
    pub deblock: SliceDeblock,

    // ---- entropy decoding ----
    pub br: BitReader,
    /// Bit position of the RBSP stop bit.
    pub stop_bit: usize,
    pub cabac: Cabac,
    pub cabac_state: [crate::cabac::State; NUM_CTX],
    /// Start and length of the data the CABAC engine was last initialised on.
    pub cabac_base: *const u8,
    pub cabac_len: usize,

    // ---- macroblock state ----
    pub mb_x: usize,
    /// Row of the current macroblock in the structure it is decoded in (see `mb_h`).
    pub mb_y: usize,
    /// Table index of the current macroblock.
    pub mb_xy: usize,
    /// The current macroblock is a field macroblock.
    pub mb_field: bool,
    /// Per list, for luma and chroma: the cache lines (address / 64 of the first row)
    /// of the reference samples prefetched last.
    pub prefetched: [[[usize; 2]; 2]; 2],
    /// `MB_FIELD` for field macroblocks: merged into the stored macroblock type.
    pub type_or: u16,
    /// Macroblock-adaptive frames: row of the current macroblock pair, and whether the
    /// current macroblock is the bottom one.
    pub pair_y: usize,
    pub mb_bottom: bool,
    /// Table indices of the neighbours: above, left (for the upper and lower half of
    /// the macroblock), above left, above right. Only valid where the type is not 0.
    pub top_xy: usize,
    pub left_xy: [usize; 2],
    pub topleft_xy: usize,
    pub topright_xy: usize,
    /// Macroblock-adaptive frames: how the rows of the left neighbour pair map to the
    /// current macroblock. 0 = same kind of pair, 1 = frame macroblock next to a field
    /// pair, 2 = field macroblock next to a frame pair.
    pub left_mix: u8,
    /// 4x4 block row of the left neighbour for each block row of this macroblock
    /// (rows 0-1 in `left_xy[0]`, rows 2-3 in `left_xy[1]`).
    pub left_rows: [u8; 4],
    /// Types of `left_xy` (0 = not available).
    pub left_types: [u16; 2],
    /// 4x4 block row of the above-left neighbour macroblock that holds its motion.
    pub topleft_row: u8,
    /// Intra availability of the left neighbour, separately for the two halves.
    pub ia_left_h: [bool; 2],
    // Scans and context tables of the current macroblock (frame or field).
    pub scan4: &'static [u8; 16],
    pub scan4_dc: &'static [u8; 16],
    pub scan8: &'static [u8; 64],
    pub scan8_cavlc: &'static [[u8; 16]; 4],
    pub sig_base: &'static [u16; 14],
    pub map_base: &'static [u16; 14],
    pub last_base: &'static [u16; 14],
    pub sig8: &'static [u8; 63],
    pub qp: i32,
    pub qpc: [i32; 2],
    pub last_qp_delta: i32,
    pub mb_type: u16,
    pub cbp: u32,
    pub intra16_mode: u8,
    pub chroma_pred_mode: u8,
    pub sub_type: [u8; 4],
    /// Neighbour macroblock types, 0 = not available (left, top, top-left, top-right).
    pub left_type: u16,
    pub top_type: u16,
    pub topleft_type: u16,
    pub topright_type: u16,
    /// Neighbours usable for intra prediction (constrained intra prediction applied).
    pub ia_left: bool,
    pub ia_top: bool,
    pub ia_topleft: bool,
    pub ia_topright: bool,

    pub mv_cache: [[Mv; 40]; 2],
    pub ref_cache: [[i8; 40]; 2],
    pub mvd_cache: [[[u8; 2]; 40]; 2],
    pub direct_cache: [u8; 40],
    /// The last whole-macroblock direct prediction produced one motion for all blocks.
    pub direct_uniform: bool,
    pub ipred_cache: [i8; 40],
    /// Luma rows 1..=4 as in the other caches; Cb at `49 + x + 8 * y`, Cr at `53 + x + 8 * y`.
    pub nnz_cache: [u8; 64],
    /// Chroma of 4:2:2 and 4:4:4, laid out as the luma rows of `nnz_cache`.
    pub nnzc_cache: [[u8; 40]; 2],
    /// Total coefficients of each 8x8 luma block when the 8x8 transform is used.
    pub nnz8: [u8; 4],
    /// The same of Cb and Cr in 4:4:4 video.
    pub nnzc8: [[u8; 4]; 2],
    /// Intra16x16 DC levels of Cb and Cr in 4:4:4 video.
    pub plane_dc32: [[i32; 16]; 2],
    pub coef: Box<Coefs>,
    pub luma_dc: [i16; 16],
    pub chroma_dc: [[i16; 4]; 2],
    /// `luma_dc` and `chroma_dc` with `ext`.
    pub luma_dc32: [i32; 16],
    pub chroma_dc32: [[i32; 8]; 2],
    pub luma_dc_nz: bool,
    pub chroma_dc_nz: [bool; 2],
    /// Scratch for the second prediction of weighted bi-prediction (16 rows at `ls`;
    /// in words, for the alignment).
    pub tmp: Vec<u64>,
    /// Scratch for prediction blocks that reach over the left or right picture edge
    /// (21 rows at `ls`).
    pub edge: Vec<u64>,
    /// Motion tables for pictures that no other picture predicts from (see `PicBuf`
    /// for the layout); allocated on first use.
    pub own_mv: Vec<Mv>,
    pub own_ref_idx: Vec<i8>,
    pub own_ref_id: Vec<i32>,
    pub own_mb_type: Vec<u16>,
    /// Test aid: fill pictures decoded into output planes with wrong data first.
    pub poison: bool,

    pub dsp: Dsp,
}

// SAFETY: the raw pointers refer to buffers owned by the decoder that owns this context;
// both move between threads together and are never shared.
unsafe impl Send for Ctx {}

/// Fill a `w`x`h` rectangle (in 4x4 blocks; `w` is 1, 2 or 4) of a cache starting at
/// index `idx`. The width is tested once, so that every row is one store.
#[inline(always)]
pub fn fill_rect<T: Copy>(c: &mut [T; 40], idx: usize, w: usize, h: usize, v: T) {
    let rows = (0..h).map(|y| idx + 8 * y);
    match w {
        4 => rows.for_each(|o| c[o..o + 4].copy_from_slice(&[v; 4])),
        2 => rows.for_each(|o| c[o..o + 2].copy_from_slice(&[v; 2])),
        _ => rows.for_each(|o| c[o] = v),
    }
}

/// The luma blocks of the macroblock with coefficients, from `nnz_cache`: bit
/// `4 * y + x` for the block in column `x`, row `y`.
#[inline(always)]
pub fn coded_blocks<const N: usize>(c: &[u8; N]) -> u16 {
    let mut mask = 0;
    for y in 0..4 {
        let row = u32::from_le_bytes([c[12 + 8 * y], c[13 + 8 * y], c[14 + 8 * y], c[15 + 8 * y]]);
        // The top bit of every byte that is not zero (counts are at most 16), gathered
        // in the top four bits.
        let set = (row + 0x7f7f_7f7f) & 0x8080_8080;
        mask |= ((set.wrapping_mul(0x0020_4081) >> 28) as u16) << (4 * y);
    }
    mask
}

/// Chroma QP (without the offset of the bit depth) that belongs to luma QP `qp`;
/// `qp_off`: 6 for every bit above 8.
#[inline(always)]
pub fn chroma_qp_deep(qp: i32, offset: i32, qp_off: i32) -> i32 {
    let q = (qp + offset).max(-qp_off).min(51);
    if q < 0 {
        q
    } else {
        CHROMA_QP[q as usize] as i32
    }
}

/// Cache index of each of the 24 coefficient blocks in `nnz_cache`.
#[rustfmt::skip]
pub static NNZ_IDX: [u8; 24] = [
    12, 13, 20, 21, 14, 15, 22, 23, 28, 29, 36, 37, 30, 31, 38, 39,
    49, 50, 57, 58,
    53, 54, 61, 62,
];

impl Ctx {
    pub fn new(dsp: Dsp) -> Ctx {
        Ctx {
            mb_w: 0,
            fmb_h: 0,
            mbs: 0,
            mb_h: 0,
            format: Format::YUV420P8,
            ext: false,
            px: 0,
            qp_off: 0,
            mb_cw: 8,
            mb_ch: 8,
            pic_rows: 0,
            pic_mbs: 0,
            row_step: 0,
            xy_base: 0,
            structure: PICT_FRAME,
            mbaff: false,
            second_field: false,
            il: false,
            frame_planes: [std::ptr::null_mut(); 3],
            frame_ls: 0,
            frame_cs: 0,
            cur_planes: [std::ptr::null_mut(); 3],
            ls: 0,
            cs: 0,
            cur_field_poc: [0; 2],
            cur_mv: std::ptr::null_mut(),
            cur_ref_idx: std::ptr::null_mut(),
            cur_ref_id: std::ptr::null_mut(),
            cur_mb_type: std::ptr::null_mut(),
            list_mbs: 0,
            window: usize::MAX,
            cur_poc: 0,
            cur_buf: std::ptr::null(),
            open: false,
            cur_is_ref: false,
            final_rows: 0,
            slice_table: Vec::new(),
            qp_tab: Vec::new(),
            cbp_tab: Vec::new(),
            nnz_tab: Vec::new(),
            nnzc_tab: Vec::new(),
            nz_mask: Vec::new(),
            ipred_tab: Vec::new(),
            chroma_mode_tab: Vec::new(),
            mvd_tab: [Vec::new(), Vec::new()],
            direct_tab: Vec::new(),
            still_tab: Vec::new(),
            quiet_tab: Vec::new(),
            slices: Vec::new(),
            deblock_row: 0,
            decoded_mbs: 0,
            fill_pos: 0,
            mb_high: 0,
            mb_addr: 0,
            pps: None,
            slice_num: 0,
            first_mb: 0,
            slice_type: SLICE_I,
            cabac_mode: false,
            direct_8x8_inference: true,
            direct_spatial: true,
            transform_8x8_mode: false,
            constrained_intra: false,
            ref_count: [0; 2],
            slice_ref_count: [0; 2],
            refs: [[[RefPic::none(); 32]; 2]; 3],
            rs: 0,
            ref_avail: [[[DONE; 32]; 2]; 3],
            weight_mode: 0,
            luma_log2_denom: 0,
            chroma_log2_denom: 0,
            weights: [[WeightEntry::default(); 32]; 2],
            implicit_w0: [[[32; 32]; 32]; 3],
            dist_scale: [[0; 32]; 3],
            col_long: false,
            chroma_qp_offset: [0; 2],
            deblock: SliceDeblock::default(),
            br: BitReader::empty(),
            stop_bit: 0,
            cabac: Cabac::empty(),
            cabac_state: [0; NUM_CTX],
            cabac_base: std::ptr::null(),
            cabac_len: 0,
            mb_x: 0,
            mb_y: 0,
            mb_xy: 0,
            mb_field: false,
            prefetched: [[[0; 2]; 2]; 2],
            type_or: 0,
            pair_y: 0,
            mb_bottom: false,
            top_xy: 0,
            left_xy: [0; 2],
            topleft_xy: 0,
            topright_xy: 0,
            left_mix: 0,
            left_rows: [0, 1, 2, 3],
            left_types: [0; 2],
            topleft_row: 3,
            ia_left_h: [false; 2],
            scan4: &ZIGZAG4_T,
            scan4_dc: &ZIGZAG4,
            scan8: &ZIGZAG8_T,
            scan8_cavlc: &ZIGZAG8_CAVLC,
            sig_base: &SIG_BASE[0],
            map_base: &MAP_BASE[0],
            last_base: &LAST_BASE[0],
            sig8: &SIG_CTX_8X8,
            qp: 26,
            qpc: [26; 2],
            last_qp_delta: 0,
            mb_type: 0,
            cbp: 0,
            intra16_mode: 0,
            chroma_pred_mode: 0,
            sub_type: [0; 4],
            left_type: 0,
            top_type: 0,
            topleft_type: 0,
            topright_type: 0,
            ia_left: false,
            ia_top: false,
            ia_topleft: false,
            ia_topright: false,
            mv_cache: [[Mv::ZERO; 40]; 2],
            ref_cache: [[REF_UNAVAILABLE; 40]; 2],
            mvd_cache: [[[0; 2]; 40]; 2],
            direct_cache: [0; 40],
            direct_uniform: false,
            ipred_cache: [-1; 40],
            nnz_cache: [0; 64],
            nnzc_cache: [[0; 40]; 2],
            nnzc8: [[0; 4]; 2],
            plane_dc32: [[0; 16]; 2],
            nnz8: [0; 4],
            coef: Box::new(Coefs([0; 2 * 48 * 16])),
            luma_dc: [0; 16],
            chroma_dc: [[0; 4]; 2],
            luma_dc32: [0; 16],
            chroma_dc32: [[0; 8]; 2],
            luma_dc_nz: false,
            chroma_dc_nz: [false; 2],
            tmp: Vec::new(),
            edge: Vec::new(),
            own_mv: Vec::new(),
            own_ref_idx: Vec::new(),
            own_ref_id: Vec::new(),
            own_mb_type: Vec::new(),
            poison: false,
            dsp,
        }
    }

    /// Size the per-picture tables for a new sequence (`mb_h`: frame height; `ls`: luma
    /// stride in bytes).
    pub fn set_geometry(&mut self, mb_w: usize, mb_h: usize, ls: usize, format: Format) {
        self.format = format;
        self.ext = format.ext();
        self.px = format.px();
        self.qp_off = format.qp_offset();
        (self.mb_cw, self.mb_ch) = format.mb_chroma();
        self.mb_w = mb_w;
        self.fmb_h = mb_h;
        self.mb_h = mb_h;
        self.mbs = mb_w * mb_h;
        let n = self.mbs;
        self.slice_table = vec![u32::MAX; n];
        self.qp_tab = vec![0; n];
        self.cbp_tab = vec![0; n];
        self.nnz_tab = vec![[0; 24]; n];
        self.nnzc_tab = if self.format.chroma >= 2 { vec![[[0; 16]; 2]; n] } else { Vec::new() };
        self.nz_mask = vec![0; n];
        self.ipred_tab = vec![[2; 8]; n];
        self.chroma_mode_tab = vec![0; n];
        self.mvd_tab = [vec![[[0; 2]; 8]; n], vec![[[0; 2]; 8]; n]];
        self.direct_tab = vec![0; n];
        self.still_tab = vec![0; n];
        self.quiet_tab = vec![false; n];
        // Rows of a field are two frame rows apart.
        self.tmp = vec![0; ls * 4 + 8];
        self.edge = vec![0; (ls * 21).div_ceil(4) + 8];
        self.own_mv = Vec::new();
    }

    /// Point the context at a new current picture (a frame, or one field of it). The
    /// caller keeps `pic` alive and gives this context sole write access to it until
    /// [`Ctx::end_picture`] returns.
    pub fn begin_picture(&mut self, pic: &PicBuf, st: &PicStart) {
        if self.mb_w != pic.mb_w || self.fmb_h != pic.mb_h || self.format != pic.format {
            self.set_geometry(pic.mb_w, pic.mb_h, pic.ls, pic.format);
        }
        self.frame_planes = [pic.plane(0), pic.plane(1), pic.plane(2)];
        self.cur_mv = pic.mv();
        self.cur_ref_idx = pic.ref_idx();
        self.cur_ref_id = pic.ref_id();
        self.cur_mb_type = pic.mb_type();
        self.list_mbs = self.mbs;
        self.window = usize::MAX;
        self.cur_buf = pic;
        // (That of the picture the buffer had before.)
        pic.set_mean_qp(&[], 0);
        self.cur_is_ref = st.is_ref;
        self.begin_common(st);
    }

    /// Decode the next picture straight into the spare capacity of `planes` (allocated
    /// by [`alloc_frame_planes`] for this geometry), which must stay untouched until
    /// [`Ctx::end_picture`] returns; the two fields of a frame go into the same planes.
    /// Only for 8-bit 4:2:0 pictures that are not used for reference: their motion data
    /// stays in this context.
    pub fn begin_frame(&mut self, planes: &mut [Plane], mb_w: usize, mb_h: usize, st: &PicStart) {
        if self.mb_w != mb_w || self.fmb_h != mb_h || self.ext {
            self.set_geometry(mb_w, mb_h, PicBuf::luma_stride(mb_w), Format::YUV420P8);
        }
        // No other picture reads the motion of this one, and within it only the rows
        // that are not deblocked yet are needed.
        let window = st.structure == PICT_FRAME && !st.mbaff && mb_h > WINDOW_ROWS;
        self.list_mbs = if window { WINDOW_ROWS * mb_w } else { self.mbs };
        self.window = if window { 0 } else { usize::MAX };
        self.size_own_tables();
        if self.poison {
            for p in planes.iter_mut() {
                // SAFETY: the whole spare capacity is written; the length stays zero.
                unsafe { std::ptr::write_bytes(p.data.to_mut().as_mut_ptr(), 0x5a ^ st.poc as u8, p.data.capacity()) };
            }
            crate::pic::poison_motion(
                st.poc as u32,
                &mut self.own_mv,
                &mut self.own_ref_idx,
                &mut self.own_ref_id,
                &mut self.own_mb_type,
            );
        }
        self.frame_planes = [0, 1, 2].map(|i| planes[i].data.to_mut().as_mut_ptr());
        self.cur_mv = self.own_mv.as_mut_ptr();
        self.cur_ref_idx = self.own_ref_idx.as_mut_ptr();
        self.cur_ref_id = self.own_ref_id.as_mut_ptr();
        self.cur_mb_type = self.own_mb_type.as_mut_ptr();
        self.cur_buf = std::ptr::null();
        self.cur_is_ref = false;
        self.begin_common(st);
    }

    /// Make the motion tables of this context large enough for `list_mbs`.
    fn size_own_tables(&mut self) {
        let n = self.list_mbs;
        if self.own_mv.len() < n * 32 {
            self.own_mv = vec![Mv::ZERO; n * 32];
            self.own_ref_idx = vec![-1; n * 8];
            self.own_ref_id = vec![-1; n * 8];
        }
        if self.own_mb_type.len() != self.mbs {
            self.own_mb_type = vec![0; self.mbs];
        }
    }

    /// Point the motion tables at the window when its first row is `row`.
    fn place_window(&mut self, row: usize) {
        let mb = row * self.mb_w;
        self.window = row;
        self.cur_mv = self.own_mv.as_mut_ptr().wrapping_sub(mb * 16);
        self.cur_ref_idx = self.own_ref_idx.as_mut_ptr().wrapping_sub(mb * 4);
        self.cur_ref_id = self.own_ref_id.as_mut_ptr().wrapping_sub(mb * 4);
    }

    /// Macroblock row `mb_y` is next and the rows before `mb_y - 1` are deblocked: when
    /// the window ends here, move it on. Decoding and filtering still need the last two
    /// rows.
    #[inline(always)]
    pub fn slide_window(&mut self) {
        if self.window != usize::MAX && self.mb_y >= self.window + WINDOW_ROWS && self.mb_y < self.pic_rows {
            self.move_window();
        }
    }

    #[cold]
    #[inline(never)]
    fn move_window(&mut self) {
        let from = (self.mb_y - 2 - self.window) * self.mb_w;
        let n = 2 * self.mb_w;
        for l in 0..2 {
            let at = l * self.list_mbs;
            let src = at + from;
            self.own_mv.copy_within(src * 16..(src + n) * 16, at * 16);
            self.own_ref_idx.copy_within(src * 4..(src + n) * 4, at * 4);
            self.own_ref_id.copy_within(src * 4..(src + n) * 4, at * 4);
        }
        self.place_window(self.mb_y - 2);
    }

    /// Go on with motion tables for the whole picture: a damaged picture is not decoded
    /// row after row. The rows before the window are not needed any more.
    #[cold]
    fn drop_window(&mut self) {
        if self.window == usize::MAX {
            return;
        }
        let (first, rows) = (self.window * self.mb_w, WINDOW_ROWS.min(self.mb_h - self.window) * self.mb_w);
        let old = self.list_mbs;
        let mv = std::mem::take(&mut self.own_mv);
        let ref_idx = std::mem::take(&mut self.own_ref_idx);
        let ref_id = std::mem::take(&mut self.own_ref_id);
        self.list_mbs = self.mbs;
        self.size_own_tables();
        for l in 0..2 {
            let (src, dst) = (l * old, l * self.mbs + first);
            self.own_mv[dst * 16..][..rows * 16].copy_from_slice(&mv[src * 16..][..rows * 16]);
            self.own_ref_idx[dst * 4..][..rows * 4].copy_from_slice(&ref_idx[src * 4..][..rows * 4]);
            self.own_ref_id[dst * 4..][..rows * 4].copy_from_slice(&ref_id[src * 4..][..rows * 4]);
        }
        self.place_window(0);
        self.window = usize::MAX;
    }

    fn begin_common(&mut self, st: &PicStart) {
        self.frame_ls = (PicBuf::luma_stride(self.mb_w) << self.px) as isize;
        self.frame_cs = self.frame_ls * self.mb_cw as isize / 16;
        self.structure = st.structure;
        self.mbaff = st.mbaff && st.structure == PICT_FRAME;
        self.second_field = st.second_field;
        self.il = st.interlaced;
        self.cur_poc = st.poc;
        self.cur_field_poc = st.field_poc;
        let field = st.structure != PICT_FRAME;
        self.pic_rows = if field { self.fmb_h / 2 } else { self.fmb_h };
        self.pic_mbs = self.pic_rows * self.mb_w;
        self.row_step = if field { 2 * self.mb_w } else { self.mb_w };
        self.xy_base = if st.structure == PICT_BOTTOM { self.mb_w } else { 0 };
        self.set_mb_structure(field, st.structure == PICT_BOTTOM);
        // Only the neighbour derivation of macroblock-adaptive frames changes these.
        self.left_mix = 0;
        self.left_rows = [0, 1, 2, 3];
        self.topleft_row = 3;
        self.open = true;
        self.final_rows = 0;
        self.slice_table.fill(u32::MAX);
        self.quiet_tab.fill(false);
        self.slices.clear();
        self.slice_num = 0;
        self.deblock_row = 0;
        self.decoded_mbs = 0;
        self.fill_pos = 0;
        self.mb_high = 0;
    }

    /// Select the structure macroblocks are decoded in: the frame, or the field of the
    /// given parity. Sets the sample geometry, the reference list set and the scans.
    #[inline]
    pub fn set_mb_structure(&mut self, field: bool, bottom: bool) {
        self.mb_field = field;
        self.type_or = if field { MB_FIELD } else { 0 };
        // SAFETY: the second row of each plane is inside the picture.
        unsafe {
            if field {
                let p = bottom as isize;
                self.cur_planes = [
                    self.frame_planes[0].offset(p * self.frame_ls),
                    self.frame_planes[1].offset(p * self.frame_cs),
                    self.frame_planes[2].offset(p * self.frame_cs),
                ];
                self.ls = 2 * self.frame_ls;
                self.cs = 2 * self.frame_cs;
                self.mb_h = self.fmb_h / 2;
            } else {
                self.cur_planes = self.frame_planes;
                self.ls = self.frame_ls;
                self.cs = self.frame_cs;
                self.mb_h = self.fmb_h;
            }
        }
        if self.mbaff {
            self.rs = if field { 1 + bottom as usize } else { 0 };
            let k = field as usize;
            self.ref_count = [self.slice_ref_count[0] << k, self.slice_ref_count[1] << k];
        } else {
            self.rs = 0;
        }
        let f = field as usize;
        self.scan4 = [&ZIGZAG4_T, &FIELD4_T][f];
        self.scan4_dc = [&ZIGZAG4, &FIELD4][f];
        self.scan8 = [&ZIGZAG8_T, &FIELD8_T][f];
        self.scan8_cavlc = [&ZIGZAG8_CAVLC, &FIELD8_CAVLC][f];
        self.sig_base = &SIG_BASE[f];
        self.map_base = &MAP_BASE[f];
        self.last_base = &LAST_BASE[f];
        self.sig8 = [&SIG_CTX_8X8, &SIG_CTX_8X8_FIELD][f];
    }

    /// Table index of the macroblock at column `x`, row `y` of the current picture
    /// (not for macroblock-adaptive frames, where it depends on the pair).
    #[inline(always)]
    pub fn xy_of(&self, x: usize, y: usize) -> usize {
        self.xy_base + x + y * self.row_step
    }

    /// Finish the current picture: filter what is left and mark it complete.
    pub fn end_picture(&mut self) {
        if !self.open {
            return;
        }
        if self.decoded_mbs < self.pic_mbs {
            let field = self.structure != PICT_FRAME;
            self.set_mb_structure(field, self.structure == PICT_BOTTOM);
            self.fill_missing(usize::MAX);
        }
        if !self.cur_buf.is_null() && self.structure == PICT_FRAME {
            // SAFETY: `cur_buf` is valid from `begin_picture` until `abandon_picture`.
            unsafe { &*self.cur_buf }.set_mean_qp(&self.qp_tab, self.qp_off);
        }
        self.finish_deblock();
        self.abandon_picture();
    }

    /// Give the macroblocks before address `limit` (in the units of `first_mb_in_slice`)
    /// that no slice has decoded defined contents: samples of value zero and intra
    /// "motion". Without this they would keep what the picture buffer held before,
    /// which depends on the order in which buffers are reused. Called before the next
    /// slice is decoded and before the picture ends, that is before the rows concerned
    /// are deblocked and published to other threads. The sample geometry must be
    /// that of the picture (`set_mb_structure`), not of a field macroblock pair.
    #[cold]
    pub fn fill_missing(&mut self, limit: usize) {
        self.drop_window();
        // A macroblock pair of a macroblock-adaptive frame is two rows of the tables.
        let pair = self.mbaff as usize;
        let units = self.pic_mbs >> pair;
        for u in self.fill_pos..limit.min(units) {
            let x = u % self.mb_w;
            let rows = ((u / self.mb_w) << pair)..=((u / self.mb_w) << pair) + pair;
            // The rows of a field macroblock pair belong to both of its macroblocks:
            // a pair is kept whole or not at all.
            if rows.clone().all(|y| self.slice_table[self.xy_of(x, y)] != u32::MAX) {
                continue;
            }
            for y in rows {
                let xy = self.xy_of(x, y);
                self.slice_table[xy] = u32::MAX;
                // SAFETY: the macroblock lies inside the current picture, `xy < mbs`.
                unsafe {
                    for p in 0..3 {
                        let (w, h, stride) = if p == 0 { (16, 16, self.ls) } else { (self.mb_cw, self.mb_ch, self.cs) };
                        for r in 0..h {
                            let at = (y * h + r) as isize * stride + ((x * w) << self.px) as isize;
                            std::ptr::write_bytes(self.cur_planes[p].offset(at), 0, w << self.px);
                        }
                    }
                    *self.cur_mb_type.add(xy) = MB_I16 | self.type_or;
                    for list in 0..2 {
                        *(self.mv_ptr(list, xy) as *mut [Mv; 16]) = [Mv::ZERO; 16];
                        *(self.ref_idx_ptr(list, xy) as *mut [i8; 4]) = [-1; 4];
                        *(self.ref_id_ptr(list, xy) as *mut [i32; 4]) = [-1; 4];
                    }
                }
            }
        }
        self.fill_pos = self.fill_pos.max(limit.min(units));
    }

    /// Stop working on the current picture as it is.
    pub fn abandon_picture(&mut self) {
        if !self.cur_buf.is_null() {
            // SAFETY: `cur_buf` is valid from `begin_picture` until here.
            let buf = unsafe { &*self.cur_buf };
            if self.structure == PICT_FRAME {
                buf.publish(DONE);
            } else {
                buf.publish_field(self.structure as usize - 1, DONE);
            }
        }
        self.cur_buf = std::ptr::null();
        self.open = false;
    }

    /// All macroblocks of the current picture have been decoded.
    pub fn picture_complete(&self) -> bool {
        self.decoded_mbs >= self.pic_mbs
    }

    /// Macroblock row `r` has been deblocked: everything above its last three luma rows
    /// (which the filter of the next row still changes) is final.
    #[inline]
    pub fn rows_final(&mut self, r: usize) {
        if !self.cur_is_ref {
            return;
        }
        let last = r + 1 == self.pic_rows;
        self.publish_rows(if last { self.pic_rows * 16 } else { (r + 1) * 16 - 3 }, last);
    }

    /// Luma rows `0..to` of the current picture are final (`last`: all of them).
    pub fn publish_rows(&mut self, to: usize, last: bool) {
        // SAFETY: this context is the writer of the current picture and the rows have
        // not been published.
        unsafe {
            let buf = &*self.cur_buf;
            if self.structure == PICT_FRAME {
                buf.extend_rows(self.final_rows, to);
                buf.publish(if last { DONE } else { to as i32 });
            } else {
                // The border above the frame repeats the first row of the top field, the
                // one below it the last row of the bottom field.
                if self.structure == PICT_TOP && self.final_rows == 0 && to > 0 {
                    buf.extend_top();
                }
                if self.structure == PICT_BOTTOM && last {
                    buf.extend_bottom();
                }
                buf.publish_field(self.structure as usize - 1, if last { DONE } else { to as i32 });
            }
        }
        self.final_rows = to;
    }

    /// Make sure luma rows `0..need` of reference `r` in `list` of set `rs` are final
    /// (rows past the bottom edge stand for the whole picture including its border).
    #[inline(always)]
    pub fn need_ref(&mut self, rs: usize, list: usize, r: usize, need: i32) {
        if need > self.ref_avail[rs][list][r] {
            self.wait_ref(rs, list, r, need);
        }
    }

    #[cold]
    #[inline(never)]
    fn wait_ref(&mut self, rs: usize, list: usize, r: usize, need: i32) {
        let rp = self.refs[rs][list][r];
        if rp.buf.is_null() {
            self.ref_avail[rs][list][r] = DONE;
            return;
        }
        // SAFETY: the slice being decoded keeps its reference pictures alive.
        let buf = unsafe { &*rp.buf };
        let frame_h = (self.fmb_h * 16) as i32;
        let avail = if rp.structure == PICT_FRAME {
            // The top border is written together with the first rows, so a block above
            // the picture needs them too.
            let need = if need >= frame_h { DONE } else { need.max(4) };
            if rp.field_coded {
                // Frame rows of a picture decoded as two fields.
                let n = if need == DONE { DONE } else { (need + 1) / 2 };
                let p = buf.wait_field(0, n).min(buf.wait_field(1, n));
                if p == DONE {
                    DONE
                } else {
                    2 * p
                }
            } else {
                buf.wait(need)
            }
        } else {
            let f = rp.structure as usize - 1;
            let need = if need >= frame_h / 2 { DONE } else { need.max(1) };
            if rp.field_coded {
                buf.wait_field(f, need)
            } else {
                // Field rows of a picture decoded as a frame.
                let p = buf.wait(if need == DONE { DONE } else { 2 * need });
                if p == DONE {
                    DONE
                } else {
                    p / 2
                }
            }
        };
        self.ref_avail[rs][list][r] = avail;
    }

    /// Set the QP (without the offset of the bit depth, as in the syntax).
    #[inline(always)]
    pub fn set_qp<const X: bool>(&mut self, qp: i32) {
        if X {
            self.qp = qp + self.qp_off;
            self.qpc = self.chroma_qp_offset.map(|o| chroma_qp_deep(qp, o, self.qp_off) + self.qp_off);
            return;
        }
        self.qp = qp;
        self.qpc = [
            CHROMA_QP[(qp + self.chroma_qp_offset[0]).clamp(0, 51) as usize] as i32,
            CHROMA_QP[(qp + self.chroma_qp_offset[1]).clamp(0, 51) as usize] as i32,
        ];
    }

    /// Pointer to the motion vectors of macroblock `mb` in list `list` of the current picture.
    #[inline(always)]
    pub fn mv_ptr(&self, list: usize, mb: usize) -> *mut Mv {
        debug_assert!(mb < self.mbs && list < 2);
        self.cur_mv.wrapping_add((list * self.list_mbs + mb) * 16)
    }

    #[inline(always)]
    pub fn ref_idx_ptr(&self, list: usize, mb: usize) -> *mut i8 {
        debug_assert!(mb < self.mbs && list < 2);
        self.cur_ref_idx.wrapping_add((list * self.list_mbs + mb) * 4)
    }

    #[inline(always)]
    pub fn ref_id_ptr(&self, list: usize, mb: usize) -> *mut i32 {
        debug_assert!(mb < self.mbs && list < 2);
        self.cur_ref_id.wrapping_add((list * self.list_mbs + mb) * 4)
    }

    #[inline(always)]
    pub fn type_of(&self, mb: usize) -> u16 {
        // SAFETY: callers pass `mb < mbs`.
        unsafe { *self.cur_mb_type.add(mb) }
    }

    /// Determine which neighbouring macroblocks belong to the current slice.
    #[inline(always)]
    pub fn find_neighbours(&mut self) {
        let xy = self.mb_xy;
        let w = self.mb_w;
        let sn = self.slice_num;
        let (has_left, has_top) = (self.mb_x > 0, self.mb_y > 0);
        let top = xy.wrapping_sub(self.row_step);
        self.top_xy = top;
        self.left_xy = [xy.wrapping_sub(1); 2];
        self.topleft_xy = top.wrapping_sub(1);
        self.topright_xy = top.wrapping_add(1);
        self.left_type = if has_left && self.slice_table[xy - 1] == sn { self.type_of(xy - 1) } else { 0 };
        self.top_type = if has_top && self.slice_table[top] == sn { self.type_of(top) } else { 0 };
        self.topleft_type =
            if has_left && has_top && self.slice_table[top - 1] == sn { self.type_of(top - 1) } else { 0 };
        self.topright_type =
            if has_top && self.mb_x + 1 < w && self.slice_table[top + 1] == sn { self.type_of(top + 1) } else { 0 };
        if self.constrained_intra {
            self.ia_left = self.left_type & MB_INTRA != 0;
            self.ia_top = self.top_type & MB_INTRA != 0;
            self.ia_topleft = self.topleft_type & MB_INTRA != 0;
            self.ia_topright = self.topright_type & MB_INTRA != 0;
        } else {
            self.ia_left = self.left_type != 0;
            self.ia_top = self.top_type != 0;
            self.ia_topleft = self.topleft_type != 0;
            self.ia_topright = self.topright_type != 0;
        }
    }

    /// [`Ctx::fill_nnz_cache`] for the chroma of 4:2:2 and 4:4:4, whose blocks have the rows
    /// of luma; also clears the counts of the current macroblock.
    pub fn fill_nnzc_cache(&mut self, unavailable: u8) {
        for p in 0..2 {
            let c = &mut self.nnzc_cache[p];
            // The last column that 4:2:2 uses is the second one.
            let last = self.mb_cw / 4 - 1;
            for i in 0..4 {
                c[4 + i] = if self.top_type != 0 { self.nnzc_tab[self.top_xy][p][12 + i] } else { unavailable };
                c[11 + 8 * i] = if self.left_type != 0 {
                    self.nnzc_tab[self.left_xy[i >> 1]][p][4 * self.left_rows[i] as usize + last]
                } else {
                    unavailable
                };
                c[12 + 8 * i..16 + 8 * i].fill(0);
            }
        }
    }

    /// 4:4:4 video with CABAC, a macroblock with the 8x8 transform: `coded_block_flag` of its
    /// 8x8 blocks is predicted from 8x8 blocks only (clause 9.3.3.1.1.9): neighbours with the
    /// 4x4 transform count as blocks without coefficients.
    pub fn only_8x8_neighbours(&mut self) {
        let small = |t: u16| t != 0 && t & (MB_T8X8 | MB_PCM) == 0;
        let left = if self.mbaff {
            std::array::from_fn(|h| self.left_type != 0 && small(self.type_of(self.left_xy[h])))
        } else {
            [small(self.left_type); 2]
        };
        let top = small(self.top_type);
        let [cb, cr] = &mut self.nnzc_cache;
        for c in [&mut self.nnz_cache[..], &mut cb[..], &mut cr[..]] {
            if top {
                c[4..8].fill(0);
            }
            for i in 0..4 {
                if left[i >> 1] {
                    c[11 + 8 * i] = 0;
                }
            }
        }
    }

    /// Load the coefficient count neighbours. `unavailable` is the value assumed for
    /// blocks outside the slice.
    #[inline(always)]
    pub fn fill_nnz_cache(&mut self, unavailable: u8) {
        let c = &mut self.nnz_cache;
        if self.top_type != 0 {
            let t = &self.nnz_tab[self.top_xy];
            c[4] = t[10];
            c[5] = t[11];
            c[6] = t[14];
            c[7] = t[15];
            c[41] = t[18];
            c[42] = t[19];
            c[45] = t[22];
            c[46] = t[23];
        } else {
            c[4..8].fill(unavailable);
            c[41] = unavailable;
            c[42] = unavailable;
            c[45] = unavailable;
            c[46] = unavailable;
        }
        if self.left_type != 0 {
            let l = &self.nnz_tab[self.left_xy[0]];
            c[11] = l[5];
            c[19] = l[7];
            c[27] = l[13];
            c[35] = l[15];
            c[48] = l[17];
            c[56] = l[19];
            c[52] = l[21];
            c[60] = l[23];
        } else {
            c[11] = unavailable;
            c[19] = unavailable;
            c[27] = unavailable;
            c[35] = unavailable;
            c[48] = unavailable;
            c[56] = unavailable;
            c[52] = unavailable;
            c[60] = unavailable;
        }
    }

    /// Reset the coefficient counts of the current macroblock in the cache.
    #[inline(always)]
    pub fn clear_nnz(&mut self) {
        let c = &mut self.nnz_cache;
        for y in 0..4 {
            c[12 + 8 * y..16 + 8 * y].fill(0);
        }
        c[49] = 0;
        c[50] = 0;
        c[57] = 0;
        c[58] = 0;
        c[53] = 0;
        c[54] = 0;
        c[61] = 0;
        c[62] = 0;
    }

    /// Load the intra prediction mode neighbours for an Intra NxN macroblock.
    #[inline(always)]
    pub fn fill_ipred_cache(&mut self) {
        let c = &mut self.ipred_cache;
        if self.top_type & MB_I_NXN != 0 {
            let t = &self.ipred_tab[self.top_xy];
            c[4..8].copy_from_slice(&t[..4]);
        } else {
            let v = if self.ia_top { 2 } else { -1 };
            c[4..8].fill(v);
        }
        if self.left_type & MB_I_NXN != 0 {
            let l = &self.ipred_tab[self.left_xy[0]];
            c[11] = l[4];
            c[19] = l[5];
            c[27] = l[6];
            c[35] = l[7];
        } else {
            let v = if self.ia_left { 2 } else { -1 };
            c[11] = v;
            c[19] = v;
            c[27] = v;
            c[35] = v;
        }
    }

    /// Load only the neighbours "A", "B" and "C" of the whole macroblock (cache entries
    /// 11, 4, 8 and 3): all that P_Skip-like prediction for a 16x16 block needs.
    #[inline(always)]
    pub fn fill_mv_cache_corners(&mut self, list: usize) {
        let w = self.row_step;
        let base = list * self.list_mbs + self.mb_xy;
        // SAFETY: as in `fill_mv_cache`.
        unsafe {
            let mvc = &mut self.mv_cache[list];
            let rc = &mut self.ref_cache[list];
            let mut get = |avail: bool, idx: usize, mb: usize, blk: usize, b8: usize| {
                if avail {
                    mvc[idx] = *self.cur_mv.wrapping_add(mb * 16 + blk);
                    rc[idx] = *self.cur_ref_idx.wrapping_add(mb * 4 + b8);
                } else {
                    mvc[idx] = Mv::ZERO;
                    rc[idx] = REF_UNAVAILABLE;
                }
            };
            get(self.left_type != 0, 11, base.wrapping_sub(1), 3, 1);
            get(self.top_type != 0, 4, base.wrapping_sub(w), 12, 2);
            get(self.topright_type != 0, 8, base.wrapping_sub(w).wrapping_add(1), 12, 2);
            get(self.topleft_type != 0, 3, base.wrapping_sub(w + 1), 15, 3);
        }
    }

    /// Load the motion neighbours of list `list` for an inter macroblock.
    #[inline(always)]
    pub fn fill_mv_cache(&mut self, list: usize) {
        let xy = self.mb_xy;
        let w = self.row_step;
        // SAFETY: neighbour indices are inside the picture whenever the neighbour type is
        // non-zero; pointers come from the current picture's tables.
        unsafe {
            let mvc = &mut self.mv_cache[list];
            let rc = &mut self.ref_cache[list];
            if self.top_type != 0 {
                let m = self.cur_mv.wrapping_add((list * self.list_mbs + xy - w) * 16 + 12);
                std::ptr::copy_nonoverlapping(m, mvc.as_mut_ptr().add(4), 4);
                let r = self.cur_ref_idx.wrapping_add((list * self.list_mbs + xy - w) * 4);
                rc[4] = *r.add(2);
                rc[5] = *r.add(2);
                rc[6] = *r.add(3);
                rc[7] = *r.add(3);
            } else {
                mvc[4..8].fill(Mv::ZERO);
                rc[4..8].fill(REF_UNAVAILABLE);
            }
            if self.left_type != 0 {
                let m = self.cur_mv.wrapping_add((list * self.list_mbs + xy - 1) * 16);
                let r = self.cur_ref_idx.wrapping_add((list * self.list_mbs + xy - 1) * 4);
                mvc[11] = *m.add(3);
                mvc[19] = *m.add(7);
                mvc[27] = *m.add(11);
                mvc[35] = *m.add(15);
                rc[11] = *r.add(1);
                rc[19] = *r.add(1);
                rc[27] = *r.add(3);
                rc[35] = *r.add(3);
            } else {
                for i in [11, 19, 27, 35] {
                    mvc[i] = Mv::ZERO;
                    rc[i] = REF_UNAVAILABLE;
                }
            }
            if self.topleft_type != 0 {
                mvc[3] = *self.cur_mv.wrapping_add((list * self.list_mbs + xy - w - 1) * 16 + 15);
                rc[3] = *self.cur_ref_idx.wrapping_add((list * self.list_mbs + xy - w - 1) * 4 + 3);
            } else {
                mvc[3] = Mv::ZERO;
                rc[3] = REF_UNAVAILABLE;
            }
            if self.topright_type != 0 {
                mvc[8] = *self.cur_mv.wrapping_add((list * self.list_mbs + xy - w + 1) * 16 + 12);
                rc[8] = *self.cur_ref_idx.wrapping_add((list * self.list_mbs + xy - w + 1) * 4 + 2);
            } else {
                mvc[8] = Mv::ZERO;
                rc[8] = REF_UNAVAILABLE;
            }
            // Blocks to the right of the macroblock never exist yet.
            rc[16] = REF_UNAVAILABLE;
            rc[24] = REF_UNAVAILABLE;
            rc[32] = REF_UNAVAILABLE;
            // Blocks decoded later than the one that would use them as "C".
            rc[14] = REF_UNAVAILABLE;
            rc[30] = REF_UNAVAILABLE;
        }
    }

    /// Load the CABAC motion vector difference neighbours of list `list`.
    #[inline(always)]
    pub fn fill_mvd_cache(&mut self, list: usize) {
        let c = &mut self.mvd_cache[list];
        if self.top_type != 0 && self.top_type & (MB_INTRA | MB_SKIP | MB_DIRECT) == 0 {
            let t = &self.mvd_tab[list][self.top_xy];
            c[4..8].copy_from_slice(&t[..4]);
        } else {
            c[4..8].fill([0; 2]);
        }
        if self.left_type != 0 && self.left_type & (MB_INTRA | MB_SKIP | MB_DIRECT) == 0 {
            let l = &self.mvd_tab[list][self.left_xy[0]];
            c[11] = l[4];
            c[19] = l[5];
            c[27] = l[6];
            c[35] = l[7];
        } else {
            c[11] = [0; 2];
            c[19] = [0; 2];
            c[27] = [0; 2];
            c[35] = [0; 2];
        }
    }

    /// [`Ctx::fill_mvd_cache`] and, in B slices, [`Ctx::fill_direct_cache`] for a 16x16
    /// partition, which only looks at the first block to the left and above.
    #[inline(always)]
    pub fn fill_mvd_cache_corners(&mut self, lists: usize) {
        let has = |t: u16| t != 0 && t & (MB_INTRA | MB_SKIP | MB_DIRECT) == 0;
        let (top, left) = (has(self.top_type), has(self.left_type));
        for list in 0..lists {
            let (t, c) = (&self.mvd_tab[list], &mut self.mvd_cache[list]);
            c[4] = if top { t[self.top_xy][0] } else { [0; 2] };
            c[11] = if left { t[self.left_xy[0]][4] } else { [0; 2] };
        }
        if lists == 2 {
            let top = if self.top_type != 0 { self.direct_tab[self.top_xy] } else { 0 };
            let left = if self.left_type != 0 { self.direct_tab[self.left_xy[0]] } else { 0 };
            self.direct_cache[4] = (top >> 2) & 1;
            self.direct_cache[11] = (left >> 1) & 1;
        }
    }

    /// Load the "predicted in direct mode" flags of the neighbours (B slices, CABAC).
    #[inline(always)]
    pub fn fill_direct_cache(&mut self) {
        let c = &mut self.direct_cache;
        let top = if self.top_type != 0 { self.direct_tab[self.top_xy] } else { 0 };
        c[4] = (top >> 2) & 1;
        c[5] = (top >> 2) & 1;
        c[6] = (top >> 3) & 1;
        c[7] = (top >> 3) & 1;
        let left = if self.left_type != 0 { self.direct_tab[self.left_xy[0]] } else { 0 };
        c[11] = (left >> 1) & 1;
        c[19] = (left >> 1) & 1;
        c[27] = (left >> 3) & 1;
        c[35] = (left >> 3) & 1;
        for y in 0..4 {
            c[12 + 8 * y..16 + 8 * y].fill(0);
        }
    }

    /// Store the per-macroblock results every later stage needs.
    #[inline(always)]
    pub fn write_back_common(&mut self) {
        let xy = self.mb_xy;
        // SAFETY: `xy < mbs`.
        unsafe { *self.cur_mb_type.add(xy) = self.mb_type | self.type_or };
        self.slice_table[xy] = self.slice_num;
        self.qp_tab[xy] = self.qp as u8;
        self.cbp_tab[xy] = self.cbp as u16;
        self.still_tab[xy] = 0;
    }

    /// Store the coefficient counts and derive the deblocking mask.
    #[inline(always)]
    pub fn write_back_nnz(&mut self) {
        let xy = self.mb_xy;
        let c = &self.nnz_cache;
        let t = &mut self.nnz_tab[xy];
        let mut mask = 0u16;
        // The blocks lie in `NNZ_IDX` order, that is in pairs side by side.
        for (i, v) in t.chunks_exact_mut(2).enumerate() {
            let at = NNZ_IDX[2 * i] as usize;
            v.copy_from_slice(&c[at..at + 2]);
        }
        if self.mb_type & MB_T8X8 != 0 {
            for b8 in 0..4 {
                if self.nnz8[b8] != 0 {
                    mask |= 0x33 << ((b8 & 1) * 2 + (b8 >> 1) * 8);
                }
            }
        } else {
            mask = coded_blocks(c);
        }
        self.nz_mask[xy] = mask;
    }

    /// Store the counts of `nnzc_cache`.
    pub fn write_back_nnzc(&mut self) {
        for (c, t) in self.nnzc_cache.iter().zip(&mut self.nnzc_tab[self.mb_xy]) {
            for y in 0..4 {
                t[4 * y..4 * y + 4].copy_from_slice(&c[12 + 8 * y..16 + 8 * y]);
            }
        }
    }

    /// Store motion data of list `list` from the caches into the current picture.
    #[inline(always)]
    pub fn write_back_motion<const IL: bool>(&mut self, list: usize) {
        let xy = self.mb_xy;
        let rs = if IL { self.rs } else { 0 };
        // SAFETY: `xy < mbs`; the tables hold 16 vectors / 4 indices per macroblock and list.
        unsafe {
            let m = self.mv_ptr(list, xy);
            let mvc = &self.mv_cache[list];
            let rc = &self.ref_cache[list];
            let r = self.ref_idx_ptr(list, xy);
            let id = self.ref_id_ptr(list, xy);
            if self.mb_type & MB_UNIFORM != 0 {
                // One vector for the whole macroblock: no need to read the cache back.
                let v = rc[12];
                *(m as *mut [Mv; 16]) = [mvc[12]; 16];
                *(r as *mut [i8; 4]) = [v; 4];
                *(id as *mut [i32; 4]) = [if v >= 0 { self.refs[rs][list][v as usize & 31].id } else { -1 }; 4];
                return;
            }
            for y in 0..4 {
                std::ptr::copy_nonoverlapping(mvc.as_ptr().add(12 + 8 * y), m.add(4 * y), 4);
            }
            for (b8, idx) in [12usize, 14, 28, 30].into_iter().enumerate() {
                let v = rc[idx];
                *r.add(b8) = v;
                *id.add(b8) = if v >= 0 { self.refs[rs][list][v as usize & 31].id } else { -1 };
            }
        }
    }

    /// Mark list `list` of the current macroblock as unused in the picture tables.
    #[inline(always)]
    pub fn write_back_no_motion(&mut self, list: usize, clear_mv: bool) {
        let xy = self.mb_xy;
        // SAFETY: as in `write_back_motion`.
        unsafe {
            if clear_mv {
                std::ptr::write_bytes(self.mv_ptr(list, xy), 0, 16);
            }
            *(self.ref_idx_ptr(list, xy) as *mut [i8; 4]) = [-1; 4];
            *(self.ref_id_ptr(list, xy) as *mut [i32; 4]) = [-1; 4];
        }
    }

    /// Store the CABAC motion vector differences of the bottom row and right column.
    #[inline(always)]
    pub fn write_back_mvd(&mut self, list: usize) {
        let c = &self.mvd_cache[list];
        let t = &mut self.mvd_tab[list][self.mb_xy];
        t[..4].copy_from_slice(&c[36..40]);
        t[4] = c[15];
        t[5] = c[23];
        t[6] = c[31];
        t[7] = c[39];
    }

    #[inline(always)]
    pub fn write_back_ipred(&mut self) {
        let c = &self.ipred_cache;
        let t = &mut self.ipred_tab[self.mb_xy];
        t[..4].copy_from_slice(&c[36..40]);
        t[4] = c[15];
        t[5] = c[23];
        t[6] = c[31];
        t[7] = c[39];
    }

    /// Fill a `w`x`h` rectangle (in 4x4 blocks) of the motion caches starting at cache index `idx`.
    #[inline(always)]
    pub fn fill_motion(&mut self, list: usize, idx: usize, w: usize, h: usize, r: i8, mv: Mv) {
        fill_rect(&mut self.mv_cache[list], idx, w, h, mv);
        fill_rect(&mut self.ref_cache[list], idx, w, h, r);
    }

    #[inline(always)]
    pub fn fill_mvd(&mut self, list: usize, idx: usize, w: usize, h: usize, v: [u8; 2]) {
        fill_rect(&mut self.mvd_cache[list], idx, w, h, v);
    }
}

impl Ctx {
    /// Per-slice tables for B slices: temporal direct scaling and implicit weights of
    /// reference list set `rs`, whose pictures are predicted from a picture with order
    /// count `cur` using `n0` / `n1` reference indices.
    pub fn setup_b_slice(&mut self, rs: usize, cur: i32, n0: usize, n1: usize) {
        let scale = |poc0: i32, poc1: i32| -> Option<i32> {
            let td = poc1.wrapping_sub(poc0).clamp(-128, 127);
            let tb = cur.wrapping_sub(poc0).clamp(-128, 127);
            if td == 0 {
                return None;
            }
            let tx = (16384 + (td / 2).abs()) / td;
            Some(((tb * tx + 32) >> 6).clamp(-1024, 1023))
        };
        let col = self.refs[rs][1][0];
        self.col_long = col.long_term;
        for i in 0..n0.min(32) {
            let r0 = &self.refs[rs][0][i];
            self.dist_scale[rs][i] = if r0.long_term { 256 } else { scale(r0.poc, col.poc).unwrap_or(256) };
            for j in 0..n1.min(32) {
                let r1 = &self.refs[rs][1][j];
                let mut w0 = 32;
                if !r0.long_term && !r1.long_term {
                    if let Some(s) = scale(r0.poc, r1.poc) {
                        let w1 = s >> 2;
                        if (-64..=128).contains(&w1) {
                            w0 = 64 - w1;
                        }
                    }
                }
                self.implicit_w0[rs][i][j] = w0 as i16;
            }
        }
    }
}
