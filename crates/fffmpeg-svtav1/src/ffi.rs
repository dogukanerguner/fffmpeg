//! Hand-written bindings for the SVT-AV1 encoder API (`EbSvtAv1Enc.h`, 4.x).
//!
//! Only the small, stable structures are mirrored. The big configuration structure
//! (`EbSvtAv1EncConfiguration`) is treated as an opaque blob: the library fills in its
//! defaults and every field is set through `svt_av1_enc_parse_parameter`, so no field
//! offset of it is baked into this crate.
#![allow(non_camel_case_types)]
use std::ffi::{c_char, c_int, c_void};

/// `EbErrorType` (a C enum holding values with the sign bit set: `int`).
pub type EbErrorType = i32;
pub const EB_ERROR_NONE: EbErrorType = 0;
pub const EB_NO_ERROR_EMPTY_QUEUE: EbErrorType = 0x8000_2033_u32 as i32;

pub const EB_AV1_KEY_PICTURE: u32 = 3;
pub const EB_AV1_INVALID_PICTURE: u32 = 0xFF;

pub const EB_BUFFERFLAG_EOS: u32 = 0x0000_0001;
pub const EB_BUFFERFLAG_ERROR_MASK: u32 = 0xFFFF_FFF0;

pub const SVT_AV1_LOG_ERROR: c_int = 1;
pub const SVT_AV1_LOG_WARN: c_int = 2;

/// `EbComponentType`: only ever handled through a pointer.
#[repr(C)]
pub struct EbComponentType {
    _opaque: [u8; 0],
}

/// Storage for `EbSvtAv1EncConfiguration` (664 bytes in 4.1.0, 8-byte aligned).
/// Generously oversized so that a newer 4.x library with a larger structure still
/// fits; the library only reads / writes its own `sizeof`.
#[repr(C, align(16))]
pub struct ConfigStorage(pub [u8; 8192]);

/// `EbSvtIOFormat`: one input picture.
#[repr(C)]
pub struct EbSvtIOFormat {
    pub luma: *const u8,
    pub cb: *const u8,
    pub cr: *const u8,
    /// Strides are in samples (not bytes).
    pub y_stride: u32,
    pub cr_stride: u32,
    pub cb_stride: u32,
}

/// `EbBufferHeaderType`.
#[repr(C)]
pub struct EbBufferHeaderType {
    pub size: u32,
    pub p_buffer: *mut u8,
    pub n_filled_len: u32,
    pub n_alloc_len: u32,
    pub p_app_private: *mut c_void,
    pub wrapper_ptr: *mut c_void,
    pub n_tick_count: u32,
    pub dts: i64,
    pub pts: i64,
    pub temporal_layer_index: u8,
    pub qp: u32,
    pub avg_qp: u32,
    pub pic_type: u32,
    pub luma_sse: u64,
    pub cr_sse: u64,
    pub cb_sse: u64,
    pub flags: u32,
    pub luma_ssim: f64,
    pub cr_ssim: f64,
    pub cb_ssim: f64,
    pub metadata: *mut c_void,
}

// Layout of the installed 4.1.0 header on LP64 (checked with a C `offsetof` probe).
#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(std::mem::size_of::<EbBufferHeaderType>() == 144);
    assert!(std::mem::offset_of!(EbBufferHeaderType, p_buffer) == 8);
    assert!(std::mem::offset_of!(EbBufferHeaderType, dts) == 48);
    assert!(std::mem::offset_of!(EbBufferHeaderType, pts) == 56);
    assert!(std::mem::offset_of!(EbBufferHeaderType, pic_type) == 76);
    assert!(std::mem::offset_of!(EbBufferHeaderType, flags) == 104);
    assert!(std::mem::offset_of!(EbBufferHeaderType, metadata) == 136);
    assert!(std::mem::size_of::<EbSvtIOFormat>() == 40);
};

/// A header we hand to the library, followed by zeroed slack in case a newer 4.x
/// library appends fields to the structure.
#[repr(C)]
pub struct InputHeader {
    pub header: EbBufferHeaderType,
    pub _slack: [u64; 16],
}

/// `va_list` as it is passed to a function: a pointer on every ABI we build for
/// (a plain pointer on Apple arm64 / Windows, a decayed array on x86-64 System V, a
/// by-reference structure on AAPCS64).
pub type VaList = *mut c_void;

pub type SvtAv1LogCallback =
    Option<unsafe extern "C" fn(context: *mut c_void, level: c_int, tag: *const c_char, fmt: *const c_char, VaList)>;

extern "C" {
    pub fn svt_av1_get_version() -> *const c_char;
    pub fn svt_av1_set_log_callback(callback: SvtAv1LogCallback, context: *mut c_void);
    pub fn svt_av1_enc_init_handle(p_handle: *mut *mut EbComponentType, config: *mut ConfigStorage) -> EbErrorType;
    pub fn svt_av1_enc_set_parameter(handle: *mut EbComponentType, config: *mut ConfigStorage) -> EbErrorType;
    pub fn svt_av1_enc_parse_parameter(
        config: *mut ConfigStorage,
        name: *const c_char,
        value: *const c_char,
    ) -> EbErrorType;
    pub fn svt_av1_enc_init(handle: *mut EbComponentType) -> EbErrorType;
    pub fn svt_av1_enc_stream_header(
        handle: *mut EbComponentType,
        output_stream_ptr: *mut *mut EbBufferHeaderType,
    ) -> EbErrorType;
    pub fn svt_av1_enc_stream_header_release(stream_header_ptr: *mut EbBufferHeaderType) -> EbErrorType;
    pub fn svt_av1_enc_send_picture(handle: *mut EbComponentType, p_buffer: *mut EbBufferHeaderType) -> EbErrorType;
    pub fn svt_av1_enc_get_packet(
        handle: *mut EbComponentType,
        p_buffer: *mut *mut EbBufferHeaderType,
        pic_send_done: u8,
    ) -> EbErrorType;
    pub fn svt_av1_enc_release_out_buffer(p_buffer: *mut *mut EbBufferHeaderType);
    pub fn svt_av1_enc_deinit(handle: *mut EbComponentType) -> EbErrorType;
    pub fn svt_av1_enc_deinit_handle(handle: *mut EbComponentType) -> EbErrorType;
}

#[cfg(unix)]
extern "C" {
    pub fn vsnprintf(buf: *mut c_char, size: usize, fmt: *const c_char, args: VaList) -> c_int;
}
