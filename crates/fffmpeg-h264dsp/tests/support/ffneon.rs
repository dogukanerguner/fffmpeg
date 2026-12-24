//! Declarations of the NEON kernels of a locally built FFmpeg, used only as
//! an optional external oracle / benchmark opponent (never linked by
//! default). Enable with:
//!
//! ```text
//! mkdir ffneon && cd ffneon
//! ar x /path/to/libavcodec.a h264cmc_neon.o h264dsp_neon.o h264idct_neon.o \
//!     hpeldsp_neon.o h264qpel_neon.o
//! ar rcs libffneon.a *.o
//! RUSTFLAGS="--cfg ffneon -L $PWD" cargo test -p fffmpeg-h264dsp --test ffmpeg_oracle
//! RUSTFLAGS="--cfg ffneon -L $PWD" cargo run --release -p fffmpeg-h264dsp --example bench
//! ```
#![allow(dead_code)]

pub type Qpel = unsafe extern "C" fn(dst: *mut u8, src: *const u8, stride: isize);
pub type Chroma = unsafe extern "C" fn(dst: *mut u8, src: *const u8, stride: isize, h: i32, x: i32, y: i32);
pub type Idct = unsafe extern "C" fn(dst: *mut u8, block: *mut i16, stride: i32);
pub type Weight = unsafe extern "C" fn(block: *mut u8, stride: isize, h: i32, ld: i32, w: i32, o: i32);
pub type Biweight =
    unsafe extern "C" fn(dst: *mut u8, src: *mut u8, stride: isize, h: i32, ld: i32, wd: i32, ws: i32, o: i32);
pub type Loop = unsafe extern "C" fn(pix: *mut u8, stride: isize, a: i32, b: i32, tc0: *mut i8);
pub type LoopIntra = unsafe extern "C" fn(pix: *mut u8, stride: isize, a: i32, b: i32);

#[link(name = "ffneon", kind = "static")]
extern "C" {
    pub fn ff_put_h264_qpel16_mc00_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_put_h264_qpel16_mc10_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_put_h264_qpel16_mc20_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_put_h264_qpel16_mc30_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_put_h264_qpel16_mc01_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_put_h264_qpel16_mc11_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_put_h264_qpel16_mc21_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_put_h264_qpel16_mc31_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_put_h264_qpel16_mc02_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_put_h264_qpel16_mc12_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_put_h264_qpel16_mc22_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_put_h264_qpel16_mc32_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_put_h264_qpel16_mc03_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_put_h264_qpel16_mc13_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_put_h264_qpel16_mc23_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_put_h264_qpel16_mc33_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_put_h264_qpel8_mc00_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_put_h264_qpel8_mc10_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_put_h264_qpel8_mc20_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_put_h264_qpel8_mc30_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_put_h264_qpel8_mc01_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_put_h264_qpel8_mc11_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_put_h264_qpel8_mc21_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_put_h264_qpel8_mc31_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_put_h264_qpel8_mc02_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_put_h264_qpel8_mc12_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_put_h264_qpel8_mc22_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_put_h264_qpel8_mc32_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_put_h264_qpel8_mc03_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_put_h264_qpel8_mc13_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_put_h264_qpel8_mc23_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_put_h264_qpel8_mc33_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_put_h264_chroma_mc8_neon(dst: *mut u8, src: *const u8, stride: isize, h: i32, x: i32, y: i32);
    pub fn ff_put_h264_chroma_mc4_neon(dst: *mut u8, src: *const u8, stride: isize, h: i32, x: i32, y: i32);
    pub fn ff_put_h264_chroma_mc2_neon(dst: *mut u8, src: *const u8, stride: isize, h: i32, x: i32, y: i32);
    pub fn ff_avg_h264_qpel16_mc00_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_avg_h264_qpel16_mc10_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_avg_h264_qpel16_mc20_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_avg_h264_qpel16_mc30_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_avg_h264_qpel16_mc01_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_avg_h264_qpel16_mc11_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_avg_h264_qpel16_mc21_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_avg_h264_qpel16_mc31_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_avg_h264_qpel16_mc02_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_avg_h264_qpel16_mc12_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_avg_h264_qpel16_mc22_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_avg_h264_qpel16_mc32_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_avg_h264_qpel16_mc03_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_avg_h264_qpel16_mc13_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_avg_h264_qpel16_mc23_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_avg_h264_qpel16_mc33_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_avg_h264_qpel8_mc00_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_avg_h264_qpel8_mc10_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_avg_h264_qpel8_mc20_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_avg_h264_qpel8_mc30_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_avg_h264_qpel8_mc01_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_avg_h264_qpel8_mc11_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_avg_h264_qpel8_mc21_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_avg_h264_qpel8_mc31_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_avg_h264_qpel8_mc02_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_avg_h264_qpel8_mc12_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_avg_h264_qpel8_mc22_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_avg_h264_qpel8_mc32_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_avg_h264_qpel8_mc03_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_avg_h264_qpel8_mc13_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_avg_h264_qpel8_mc23_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_avg_h264_qpel8_mc33_neon(dst: *mut u8, src: *const u8, stride: isize);
    pub fn ff_avg_h264_chroma_mc8_neon(dst: *mut u8, src: *const u8, stride: isize, h: i32, x: i32, y: i32);
    pub fn ff_avg_h264_chroma_mc4_neon(dst: *mut u8, src: *const u8, stride: isize, h: i32, x: i32, y: i32);
    pub fn ff_avg_h264_chroma_mc2_neon(dst: *mut u8, src: *const u8, stride: isize, h: i32, x: i32, y: i32);
    pub fn ff_h264_idct_add_neon(dst: *mut u8, block: *mut i16, stride: i32);
    pub fn ff_h264_idct_dc_add_neon(dst: *mut u8, block: *mut i16, stride: i32);
    pub fn ff_h264_idct8_add_neon(dst: *mut u8, block: *mut i16, stride: i32);
    pub fn ff_h264_idct8_dc_add_neon(dst: *mut u8, block: *mut i16, stride: i32);
    pub fn ff_weight_h264_pixels_16_neon(block: *mut u8, stride: isize, h: i32, ld: i32, w: i32, o: i32);
    pub fn ff_biweight_h264_pixels_16_neon(
        dst: *mut u8,
        src: *mut u8,
        stride: isize,
        h: i32,
        ld: i32,
        wd: i32,
        ws: i32,
        o: i32,
    );
    pub fn ff_weight_h264_pixels_8_neon(block: *mut u8, stride: isize, h: i32, ld: i32, w: i32, o: i32);
    pub fn ff_biweight_h264_pixels_8_neon(
        dst: *mut u8,
        src: *mut u8,
        stride: isize,
        h: i32,
        ld: i32,
        wd: i32,
        ws: i32,
        o: i32,
    );
    pub fn ff_weight_h264_pixels_4_neon(block: *mut u8, stride: isize, h: i32, ld: i32, w: i32, o: i32);
    pub fn ff_biweight_h264_pixels_4_neon(
        dst: *mut u8,
        src: *mut u8,
        stride: isize,
        h: i32,
        ld: i32,
        wd: i32,
        ws: i32,
        o: i32,
    );
    pub fn ff_h264_v_loop_filter_luma_neon(pix: *mut u8, stride: isize, a: i32, b: i32, tc0: *mut i8);
    pub fn ff_h264_v_loop_filter_luma_intra_neon(pix: *mut u8, stride: isize, a: i32, b: i32);
    pub fn ff_h264_v_loop_filter_chroma_neon(pix: *mut u8, stride: isize, a: i32, b: i32, tc0: *mut i8);
    pub fn ff_h264_v_loop_filter_chroma_intra_neon(pix: *mut u8, stride: isize, a: i32, b: i32);
    pub fn ff_h264_h_loop_filter_luma_neon(pix: *mut u8, stride: isize, a: i32, b: i32, tc0: *mut i8);
    pub fn ff_h264_h_loop_filter_luma_intra_neon(pix: *mut u8, stride: isize, a: i32, b: i32);
    pub fn ff_h264_h_loop_filter_chroma_neon(pix: *mut u8, stride: isize, a: i32, b: i32, tc0: *mut i8);
    pub fn ff_h264_h_loop_filter_chroma_intra_neon(pix: *mut u8, stride: isize, a: i32, b: i32);
}

/// `[size][my * 4 + mx]`, size 0 = 16x16, 1 = 8x8.
pub static PUT_QPEL: [[Qpel; 16]; 2] = [
    [
        ff_put_h264_qpel16_mc00_neon,
        ff_put_h264_qpel16_mc10_neon,
        ff_put_h264_qpel16_mc20_neon,
        ff_put_h264_qpel16_mc30_neon,
        ff_put_h264_qpel16_mc01_neon,
        ff_put_h264_qpel16_mc11_neon,
        ff_put_h264_qpel16_mc21_neon,
        ff_put_h264_qpel16_mc31_neon,
        ff_put_h264_qpel16_mc02_neon,
        ff_put_h264_qpel16_mc12_neon,
        ff_put_h264_qpel16_mc22_neon,
        ff_put_h264_qpel16_mc32_neon,
        ff_put_h264_qpel16_mc03_neon,
        ff_put_h264_qpel16_mc13_neon,
        ff_put_h264_qpel16_mc23_neon,
        ff_put_h264_qpel16_mc33_neon,
    ],
    [
        ff_put_h264_qpel8_mc00_neon,
        ff_put_h264_qpel8_mc10_neon,
        ff_put_h264_qpel8_mc20_neon,
        ff_put_h264_qpel8_mc30_neon,
        ff_put_h264_qpel8_mc01_neon,
        ff_put_h264_qpel8_mc11_neon,
        ff_put_h264_qpel8_mc21_neon,
        ff_put_h264_qpel8_mc31_neon,
        ff_put_h264_qpel8_mc02_neon,
        ff_put_h264_qpel8_mc12_neon,
        ff_put_h264_qpel8_mc22_neon,
        ff_put_h264_qpel8_mc32_neon,
        ff_put_h264_qpel8_mc03_neon,
        ff_put_h264_qpel8_mc13_neon,
        ff_put_h264_qpel8_mc23_neon,
        ff_put_h264_qpel8_mc33_neon,
    ],
];
/// Widths 8, 4, 2.
pub static PUT_CHROMA: [Chroma; 3] =
    [ff_put_h264_chroma_mc8_neon, ff_put_h264_chroma_mc4_neon, ff_put_h264_chroma_mc2_neon];
/// `[size][my * 4 + mx]`, size 0 = 16x16, 1 = 8x8.
pub static AVG_QPEL: [[Qpel; 16]; 2] = [
    [
        ff_avg_h264_qpel16_mc00_neon,
        ff_avg_h264_qpel16_mc10_neon,
        ff_avg_h264_qpel16_mc20_neon,
        ff_avg_h264_qpel16_mc30_neon,
        ff_avg_h264_qpel16_mc01_neon,
        ff_avg_h264_qpel16_mc11_neon,
        ff_avg_h264_qpel16_mc21_neon,
        ff_avg_h264_qpel16_mc31_neon,
        ff_avg_h264_qpel16_mc02_neon,
        ff_avg_h264_qpel16_mc12_neon,
        ff_avg_h264_qpel16_mc22_neon,
        ff_avg_h264_qpel16_mc32_neon,
        ff_avg_h264_qpel16_mc03_neon,
        ff_avg_h264_qpel16_mc13_neon,
        ff_avg_h264_qpel16_mc23_neon,
        ff_avg_h264_qpel16_mc33_neon,
    ],
    [
        ff_avg_h264_qpel8_mc00_neon,
        ff_avg_h264_qpel8_mc10_neon,
        ff_avg_h264_qpel8_mc20_neon,
        ff_avg_h264_qpel8_mc30_neon,
        ff_avg_h264_qpel8_mc01_neon,
        ff_avg_h264_qpel8_mc11_neon,
        ff_avg_h264_qpel8_mc21_neon,
        ff_avg_h264_qpel8_mc31_neon,
        ff_avg_h264_qpel8_mc02_neon,
        ff_avg_h264_qpel8_mc12_neon,
        ff_avg_h264_qpel8_mc22_neon,
        ff_avg_h264_qpel8_mc32_neon,
        ff_avg_h264_qpel8_mc03_neon,
        ff_avg_h264_qpel8_mc13_neon,
        ff_avg_h264_qpel8_mc23_neon,
        ff_avg_h264_qpel8_mc33_neon,
    ],
];
/// Widths 8, 4, 2.
pub static AVG_CHROMA: [Chroma; 3] =
    [ff_avg_h264_chroma_mc8_neon, ff_avg_h264_chroma_mc4_neon, ff_avg_h264_chroma_mc2_neon];
