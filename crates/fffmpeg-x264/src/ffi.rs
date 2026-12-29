//! Hand-written declarations for the x264 API, builds 164 and 165 (`x264.h`).
//!
//! `x264_param_t` and `x264_picture_t` are mirrored field for field. The layout is
//! guarded twice: `build.rs` only enables the bridge for the API builds listed there
//! (the build number is part of the `x264_encoder_open_*` symbol), and
//! [`crate::encoder`] checks the documented defaults through this mirror before it
//! trusts it.
#![allow(non_camel_case_types, dead_code)]
use std::ffi::{c_char, c_double, c_float, c_int, c_uint, c_void};

pub const X264_CSP_I400: c_int = 0x0001;
pub const X264_CSP_I420: c_int = 0x0002;
pub const X264_CSP_NV12: c_int = 0x0004;
pub const X264_CSP_I422: c_int = 0x0006;
pub const X264_CSP_I444: c_int = 0x000c;
pub const X264_CSP_HIGH_DEPTH: c_int = 0x2000;

pub const X264_TYPE_AUTO: c_int = 0;
pub const X264_TYPE_IDR: c_int = 1;
pub const X264_TYPE_KEYFRAME: c_int = 6;

pub const X264_LOG_ERROR: c_int = 0;
pub const X264_LOG_WARNING: c_int = 1;

pub const X264_RC_CQP: c_int = 0;
pub const X264_RC_CRF: c_int = 1;
pub const X264_RC_ABR: c_int = 2;

pub const NAL_SEI: c_int = 6;
pub const NAL_SPS: c_int = 7;
pub const NAL_PPS: c_int = 8;

pub const X264_PARAM_BAD_NAME: c_int = -1;
pub const X264_PARAM_BAD_VALUE: c_int = -2;

/// `va_list` as it crosses the C ABI in a callback argument: pointer sized everywhere
/// (a plain pointer on Apple arm64 / Windows, a decayed array on x86-64 System V, a
/// by-reference structure on AAPCS64).
pub type VaList = *mut c_void;

#[repr(C)]
pub struct x264_t {
    _opaque: [u8; 0],
}

#[repr(C)]
pub struct x264_nal_t {
    pub i_ref_idc: c_int,
    pub i_type: c_int,
    pub b_long_startcode: c_int,
    pub i_first_mb: c_int,
    pub i_last_mb: c_int,
    pub i_payload: c_int,
    pub p_payload: *mut u8,
    pub i_padding: c_int,
}

#[repr(C)]
pub struct x264_level_t {
    pub level_idc: u8,
    pub mbps: i32,
    pub frame_size: i32,
    pub dpb: i32,
    pub bitrate: i32,
    pub cpb: i32,
    pub mv_range: u16,
    pub mvs_per_2mb: u8,
    pub slice_rate: u8,
    pub mincr: u8,
    pub bipred8x8: u8,
    pub direct8x8: u8,
    pub frame_only: u8,
}

#[repr(C)]
pub struct Vui {
    pub i_sar_height: c_int,
    pub i_sar_width: c_int,
    pub i_overscan: c_int,
    pub i_vidformat: c_int,
    pub b_fullrange: c_int,
    pub i_colorprim: c_int,
    pub i_transfer: c_int,
    pub i_colmatrix: c_int,
    pub i_chroma_loc: c_int,
}

#[repr(C)]
pub struct Analyse {
    pub intra: c_uint,
    pub inter: c_uint,
    pub b_transform_8x8: c_int,
    pub i_weighted_pred: c_int,
    pub b_weighted_bipred: c_int,
    pub i_direct_mv_pred: c_int,
    pub i_chroma_qp_offset: c_int,
    pub i_me_method: c_int,
    pub i_me_range: c_int,
    pub i_mv_range: c_int,
    pub i_mv_range_thread: c_int,
    pub i_subpel_refine: c_int,
    pub b_chroma_me: c_int,
    pub b_mixed_references: c_int,
    pub i_trellis: c_int,
    pub b_fast_pskip: c_int,
    pub b_dct_decimate: c_int,
    pub i_noise_reduction: c_int,
    pub f_psy_rd: c_float,
    pub f_psy_trellis: c_float,
    pub b_psy: c_int,
    pub b_mb_info: c_int,
    pub b_mb_info_update: c_int,
    pub i_luma_deadzone: [c_int; 2],
    pub b_psnr: c_int,
    pub b_ssim: c_int,
}

#[repr(C)]
pub struct Rc {
    pub i_rc_method: c_int,
    pub i_qp_constant: c_int,
    pub i_qp_min: c_int,
    pub i_qp_max: c_int,
    pub i_qp_step: c_int,
    pub i_bitrate: c_int,
    pub f_rf_constant: c_float,
    pub f_rf_constant_max: c_float,
    pub f_rate_tolerance: c_float,
    pub i_vbv_max_bitrate: c_int,
    pub i_vbv_buffer_size: c_int,
    pub f_vbv_buffer_init: c_float,
    pub f_ip_factor: c_float,
    pub f_pb_factor: c_float,
    pub b_filler: c_int,
    pub i_aq_mode: c_int,
    pub f_aq_strength: c_float,
    pub b_mb_tree: c_int,
    pub i_lookahead: c_int,
    pub b_stat_write: c_int,
    pub psz_stat_out: *mut c_char,
    pub b_stat_read: c_int,
    pub psz_stat_in: *mut c_char,
    pub f_qcompress: c_float,
    pub f_qblur: c_float,
    pub f_complexity_blur: c_float,
    pub zones: *mut c_void,
    pub i_zones: c_int,
    pub psz_zones: *mut c_char,
}

#[repr(C)]
pub struct CropRect {
    pub i_left: c_int,
    pub i_top: c_int,
    pub i_right: c_int,
    pub i_bottom: c_int,
}

#[repr(C)]
pub struct MasteringDisplay {
    pub b_mastering_display: c_int,
    pub i_green_x: c_int,
    pub i_green_y: c_int,
    pub i_blue_x: c_int,
    pub i_blue_y: c_int,
    pub i_red_x: c_int,
    pub i_red_y: c_int,
    pub i_white_x: c_int,
    pub i_white_y: c_int,
    pub i_display_max: i64,
    pub i_display_min: i64,
}

#[repr(C)]
pub struct ContentLightLevel {
    pub b_cll: c_int,
    pub i_max_cll: c_int,
    pub i_max_fall: c_int,
}

pub type LogFn = Option<unsafe extern "C" fn(*mut c_void, c_int, *const c_char, VaList)>;

#[repr(C)]
pub struct x264_param_t {
    pub cpu: u32,
    pub i_threads: c_int,
    pub i_lookahead_threads: c_int,
    pub b_sliced_threads: c_int,
    pub b_deterministic: c_int,
    pub b_cpu_independent: c_int,
    pub i_sync_lookahead: c_int,

    pub i_width: c_int,
    pub i_height: c_int,
    pub i_csp: c_int,
    pub i_bitdepth: c_int,
    pub i_level_idc: c_int,
    pub i_frame_total: c_int,
    pub i_nal_hrd: c_int,
    pub vui: Vui,

    pub i_frame_reference: c_int,
    pub i_dpb_size: c_int,
    pub i_keyint_max: c_int,
    pub i_keyint_min: c_int,
    pub i_scenecut_threshold: c_int,
    pub b_intra_refresh: c_int,
    pub i_bframe: c_int,
    pub i_bframe_adaptive: c_int,
    pub i_bframe_bias: c_int,
    pub i_bframe_pyramid: c_int,
    pub b_open_gop: c_int,
    pub b_bluray_compat: c_int,
    pub i_avcintra_class: c_int,
    pub i_avcintra_flavor: c_int,
    pub b_deblocking_filter: c_int,
    pub i_deblocking_filter_alphac0: c_int,
    pub i_deblocking_filter_beta: c_int,
    pub b_cabac: c_int,
    pub i_cabac_init_idc: c_int,
    pub b_interlaced: c_int,
    pub b_constrained_intra: c_int,
    pub i_cqm_preset: c_int,
    pub psz_cqm_file: *mut c_char,
    pub cqm_4iy: [u8; 16],
    pub cqm_4py: [u8; 16],
    pub cqm_4ic: [u8; 16],
    pub cqm_4pc: [u8; 16],
    pub cqm_8iy: [u8; 64],
    pub cqm_8py: [u8; 64],
    pub cqm_8ic: [u8; 64],
    pub cqm_8pc: [u8; 64],

    pub pf_log: LogFn,
    pub p_log_private: *mut c_void,
    pub i_log_level: c_int,
    pub b_full_recon: c_int,
    pub psz_dump_yuv: *mut c_char,

    pub analyse: Analyse,
    pub rc: Rc,
    pub crop_rect: CropRect,
    pub i_frame_packing: c_int,
    pub mastering_display: MasteringDisplay,
    pub content_light_level: ContentLightLevel,
    pub i_alternative_transfer: c_int,

    pub b_aud: c_int,
    pub b_repeat_headers: c_int,
    pub b_annexb: c_int,
    pub i_sps_id: c_int,
    pub b_vfr_input: c_int,
    pub b_pulldown: c_int,
    pub i_fps_num: u32,
    pub i_fps_den: u32,
    pub i_timebase_num: u32,
    pub i_timebase_den: u32,
    pub b_tff: c_int,
    pub b_pic_struct: c_int,
    pub b_fake_interlaced: c_int,
    pub b_stitchable: c_int,
    pub b_opencl: c_int,
    pub i_opencl_device: c_int,
    pub opencl_device_id: *mut c_void,
    pub psz_clbin_file: *mut c_char,

    pub i_slice_max_size: c_int,
    pub i_slice_max_mbs: c_int,
    pub i_slice_min_mbs: c_int,
    pub i_slice_count: c_int,
    pub i_slice_count_max: c_int,

    pub param_free: Option<unsafe extern "C" fn(*mut c_void)>,
    pub nalu_process: Option<unsafe extern "C" fn(*mut x264_t, *mut x264_nal_t, *mut c_void)>,
    pub opaque: *mut c_void,
}

#[repr(C)]
pub struct x264_hrd_t {
    pub cpb_initial_arrival_time: c_double,
    pub cpb_final_arrival_time: c_double,
    pub cpb_removal_time: c_double,
    pub dpb_output_time: c_double,
}

#[repr(C)]
pub struct x264_sei_t {
    pub num_payloads: c_int,
    pub payloads: *mut c_void,
    pub sei_free: Option<unsafe extern "C" fn(*mut c_void)>,
}

#[repr(C)]
pub struct x264_image_t {
    pub i_csp: c_int,
    pub i_plane: c_int,
    pub i_stride: [c_int; 4],
    pub plane: [*mut u8; 4],
}

#[repr(C)]
pub struct x264_image_properties_t {
    pub quant_offsets: *mut c_float,
    pub quant_offsets_free: Option<unsafe extern "C" fn(*mut c_void)>,
    pub mb_info: *mut u8,
    pub mb_info_free: Option<unsafe extern "C" fn(*mut c_void)>,
    pub f_ssim: c_double,
    pub f_psnr_avg: c_double,
    pub f_psnr: [c_double; 3],
    pub f_crf_avg: c_double,
}

#[repr(C)]
pub struct x264_picture_t {
    pub i_type: c_int,
    pub i_qpplus1: c_int,
    pub i_pic_struct: c_int,
    pub b_keyframe: c_int,
    pub i_pts: i64,
    pub i_dts: i64,
    pub param: *mut x264_param_t,
    pub img: x264_image_t,
    pub prop: x264_image_properties_t,
    pub hrd_timing: x264_hrd_t,
    pub extra_sei: x264_sei_t,
    pub opaque: *mut c_void,
}

extern "C" {
    /// Terminated by an entry with `level_idc == 0`.
    pub static x264_levels: [x264_level_t; 0];

    pub fn x264_param_default(param: *mut x264_param_t);
    pub fn x264_param_default_preset(param: *mut x264_param_t, preset: *const c_char, tune: *const c_char) -> c_int;
    pub fn x264_param_apply_profile(param: *mut x264_param_t, profile: *const c_char) -> c_int;
    pub fn x264_param_apply_fastfirstpass(param: *mut x264_param_t);
    pub fn x264_param_parse(param: *mut x264_param_t, name: *const c_char, value: *const c_char) -> c_int;
    pub fn x264_param_cleanup(param: *mut x264_param_t);
    pub fn x264_picture_init(pic: *mut x264_picture_t);

    #[cfg_attr(x264_build_164, link_name = "x264_encoder_open_164")]
    #[cfg_attr(x264_build_165, link_name = "x264_encoder_open_165")]
    pub fn x264_encoder_open(param: *mut x264_param_t) -> *mut x264_t;
    pub fn x264_encoder_reconfig(h: *mut x264_t, param: *mut x264_param_t) -> c_int;
    pub fn x264_encoder_parameters(h: *mut x264_t, param: *mut x264_param_t);
    pub fn x264_encoder_headers(h: *mut x264_t, pp_nal: *mut *mut x264_nal_t, pi_nal: *mut c_int) -> c_int;
    pub fn x264_encoder_encode(
        h: *mut x264_t,
        pp_nal: *mut *mut x264_nal_t,
        pi_nal: *mut c_int,
        pic_in: *mut x264_picture_t,
        pic_out: *mut x264_picture_t,
    ) -> c_int;
    pub fn x264_encoder_delayed_frames(h: *mut x264_t) -> c_int;
    pub fn x264_encoder_close(h: *mut x264_t);
}

#[cfg(unix)]
extern "C" {
    pub fn vsnprintf(buf: *mut c_char, size: usize, fmt: *const c_char, args: VaList) -> c_int;
}
