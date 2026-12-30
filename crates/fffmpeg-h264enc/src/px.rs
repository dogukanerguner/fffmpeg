//! What follows from the format of the samples, and the kernels shared with the decoder in
//! terms of samples.
//!
//! The modules that touch samples are compiled once per format (`crate` for 8 bits,
//! [`crate::deep`] for 10): each copy finds [`Px`], [`Coef`] and [`DEPTH`] in the `depth`
//! module next to it.
pub use super::depth::{Coef, Px, DEPTH};
use crate::weight::Weight;
use fffmpeg_h264::{deep, intra, tables::CHROMA_QP};

/// Bits beyond 8.
pub const MORE: u32 = DEPTH - 8;
/// Bytes of a sample.
pub const BYTES: usize = size_of::<Px>();
/// The largest sample.
pub const MAX: i32 = (1 << DEPTH) - 1;
/// The middle of the range.
pub const MID: Px = 1 << (DEPTH - 1);
/// `QpBdOffset`: macroblocks count their quantiser from 0, which is this much below QP 0.
pub const QP_BD: i32 = 6 * MORE as i32;
/// How many quantisers there are.
pub const QPS: usize = 52 + QP_BD as usize;

/// The chroma quantiser that belongs to a luma quantiser (both from 0).
#[inline(always)]
pub fn chroma_qp(qp: i32, offset: i32) -> i32 {
    let q = (qp + offset).clamp(0, QPS as i32 - 1) - QP_BD;
    if q < 0 {
        q + QP_BD
    } else {
        CHROMA_QP[q as usize] as i32 + QP_BD
    }
}

/// A distance in samples in bytes.
#[inline(always)]
pub fn bytes(samples: isize) -> isize {
    samples * BYTES as isize
}

/// The kernel table for the sample format. Strides are in samples here.
#[derive(Clone, Copy)]
pub struct Dsp {
    /// The table itself: byte pointers and strides.
    pub all: fffmpeg_h264::dsp::Dsp,
}

impl Dsp {
    /// The kernels for chroma blocks of `mb_ch` rows in a macroblock.
    pub fn best(mb_ch: usize) -> Dsp {
        let mut all = fffmpeg_h264::dsp::Dsp::best();
        if DEPTH > 8 || mb_ch == 16 {
            let t = deep::table(&all, DEPTH as u8, mb_ch == 16).expect("a supported depth");
            if DEPTH == 8 {
                all.loop_chroma_h = t.loop_chroma_h;
                all.loop_chroma_intra_h = t.loop_chroma_intra_h;
            } else {
                all = t;
            }
        }
        Dsp { all }
    }

    /// # Safety
    /// As the kernel of [`fffmpeg_h264::dsp::Dsp`].
    #[inline(always)]
    pub unsafe fn idct4_add(&self, dst: *mut Px, stride: usize, c: *mut Coef) {
        // SAFETY: same contract.
        unsafe { (self.all.idct4_add)(dst as *mut u8, bytes(stride as isize), c as *mut i16) }
    }

    /// # Safety
    /// As the kernel of [`fffmpeg_h264::dsp::Dsp`].
    #[inline(always)]
    pub unsafe fn idct4_dc_add(&self, dst: *mut Px, stride: usize, c: *mut Coef) {
        // SAFETY: same contract.
        unsafe { (self.all.idct4_dc_add)(dst as *mut u8, bytes(stride as isize), c as *mut i16) }
    }

    /// # Safety
    /// As the kernel of [`fffmpeg_h264::dsp::Dsp`].
    #[inline(always)]
    pub unsafe fn idct8_add(&self, dst: *mut Px, stride: usize, c: *mut Coef) {
        // SAFETY: same contract.
        unsafe { (self.all.idct8_add)(dst as *mut u8, bytes(stride as isize), c as *mut i16) }
    }

    /// # Safety
    /// As the kernel of [`fffmpeg_h264::dsp::Dsp`].
    #[inline(always)]
    pub unsafe fn put_chroma(&self, wi: usize, dst: *mut Px, src: *const Px, stride: usize, h: i32, mx: i32, my: i32) {
        // SAFETY: same contract.
        unsafe {
            (self.all.put_chroma[wi])(dst as *mut u8, src as *const u8, bytes(stride as isize), h, mx, my);
        }
    }

    /// # Safety
    /// As the kernel of [`fffmpeg_h264::dsp::Dsp`].
    #[inline(always)]
    pub unsafe fn avg_chroma(&self, wi: usize, dst: *mut Px, src: *const Px, stride: usize, h: i32, mx: i32, my: i32) {
        // SAFETY: same contract.
        unsafe {
            (self.all.avg_chroma[wi])(dst as *mut u8, src as *const u8, bytes(stride as isize), h, mx, my);
        }
    }

    /// Implicit weights `wd` and `ws` in 64ths.
    ///
    /// # Safety
    /// As the kernel of [`fffmpeg_h264::dsp::Dsp`].
    #[inline(always)]
    pub unsafe fn biweight(&self, wi: usize, dst: *mut Px, src: *const Px, stride: usize, h: i32, wd: i32, ws: i32) {
        // SAFETY: same contract.
        unsafe {
            (self.all.biweight[wi])(dst as *mut u8, src as *const u8, bytes(stride as isize), h, 5, wd, ws, 0);
        }
    }

    /// # Safety
    /// As the kernel of [`fffmpeg_h264::dsp::Dsp`].
    #[inline(always)]
    pub unsafe fn weight(&self, wi: usize, dst: *mut Px, stride: usize, h: usize, w: Weight) {
        // The offset is one of 8-bit samples.
        let o = (w.o as i32) << MORE;
        // SAFETY: same contract.
        unsafe {
            (self.all.weight[wi])(dst as *mut u8, bytes(stride as isize), h as i32, w.denom as i32, w.w as i32, o);
        }
    }
}

/// # Safety
/// As [`intra::pred_nxn`].
#[inline(always)]
pub unsafe fn pred_nxn<const N: usize>(dst: *mut Px, stride: isize, mode: u8, e: &[Px; 32], top: bool, left: bool) {
    // SAFETY: same contract.
    unsafe { intra::pred_nxn_px::<Px, N>(dst, stride, mode, e, top, left, DEPTH) }
}

/// # Safety
/// As [`intra::pred16`].
pub unsafe fn pred16(dst: *mut Px, stride: isize, mode: u8, top: bool, left: bool) {
    // SAFETY: same contract.
    unsafe { intra::pred16_px::<Px>(dst, stride, mode, top, left, DEPTH) }
}

/// # Safety
/// As [`intra::pred_chroma`], for `rows` (8 or 16) rows.
pub unsafe fn pred_chroma(dst: *mut Px, stride: isize, rows: usize, mode: u8, top: bool, left: bool) {
    // SAFETY: same contract.
    unsafe {
        if rows == 16 {
            intra::pred_chroma422_px::<Px>(dst, stride, mode, top, [left; 2], DEPTH)
        } else {
            intra::pred_chroma_px::<Px>(dst, stride, mode, top, left, DEPTH)
        }
    }
}
