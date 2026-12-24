//! H.264 software encoder: Cisco OpenH264 behind the FFFmpeg [`Encoder`] trait
//! (registered as `libopenh264`).
//!
//! The encoder object is driven through OpenH264's C interface directly (the vtable
//! of `ISVCEncoder`) instead of the `openh264` crate's safe wrapper, because the
//! wrapper hides the parameters that matter for a transcoder: CABAC, constant QP,
//! slice-based multi-threading, the sample aspect ratio and `EncodeParameterSets`
//! (needed to produce `avcC` extradata before the first frame).
//!
//! ## Options
//!
//! | option | meaning |
//! |---|---|
//! | `bit_rate` (`-b:v`) | target bits/s. 0 → about 0.07 bit per pixel and frame (≈2 Mbit/s for 720p30) |
//! | `rc_mode` | `quality` (default), `bitrate`, `buffer`, `timestamp`, `off` |
//! | `qp` / `crf` | constant quantiser 0–51: rate control off, every frame at that QP. OpenH264 has no CRF; `crf` is treated as `qp` |
//! | `qmin` / `qmax` | quantiser limits for the rate controlled modes |
//! | `maxrate` | peak bitrate |
//! | `g` | IDR interval in frames (default 250) |
//! | `profile` | `baseline` / `constrained_baseline`, `main`, `high` (default) |
//! | `level` | e.g. `3.1`, `4`, `5.1` (default: chosen by OpenH264) |
//! | `coder` | `cabac` (default for main/high) or `cavlc` |
//! | `preset` | x264 style names mapped to OpenH264 complexity: `ultrafast`…`faster` → low, `fast`/`medium` → medium, `slow`… → high |
//! | `complexity` | `low` / `medium` / `high` directly |
//! | `threads` | worker threads (0 = auto) |
//! | `slices` | slices per frame (default: one per thread, limited by picture height). OpenH264 only threads across slices |
//! | `refs` | reference frames |
//! | `allow_skip_frames` | let rate control drop frames (default off: every frame is coded) |
//! | `scenecut` | scene change detection → extra IDR frames (default on) |
//! | `aq` | adaptive quantisation (default on) |
//! | `denoise` | built-in denoiser (default off) |
//! | `loopfilter` | deblocking (default on) |
//! | `usage` | `camera` (default) or `screen` content |
//!
//! OpenH264 produces no B-frames, so `dts == pts` always.
#![allow(unsafe_code)]
use crate::h264_sps::{matrix_to_code, parse_sps};
use crate::util::{check_planes, frame_rate_of, opt, opt_bitrate, opt_num, thread_budget, time_base_of, Clock};
use fffmpeg_core::h26x::{annexb_nals, AvcConfig};
use fffmpeg_core::{
    rescale, CodecId, CodecParameters, ColorRange, Encoder, EncoderConfig, Error, Frame, Packet, PixelFormat, Rational,
    Result,
};
use openh264::OpenH264API;
use openh264_sys2 as sys;
use openh264_sys2::API as _;
use std::collections::VecDeque;
use std::os::raw::{c_int, c_void};
use std::ptr;

/// Owner of one `ISVCEncoder` object.
struct Native {
    api: OpenH264API,
    ptr: *mut sys::ISVCEncoder,
    initialized: bool,
    /// Output description, reused for every call (it is large: 128 layer slots). Its
    /// pointers reference encoder-owned memory and are only read right after a call.
    info: Box<sys::SFrameBSInfo>,
}

// SAFETY: an OpenH264 encoder object has no thread affinity; it only must not be used
// from two threads at once, which `&mut self` on every method guarantees.
unsafe impl Send for Native {}

fn rc_err(what: &str, rc: c_int) -> Error {
    Error::invalid(format!("libopenh264: {what} failed (error {rc})"))
}

impl Native {
    fn new() -> Result<Native> {
        let api = OpenH264API::from_source();
        let mut ptr: *mut sys::ISVCEncoder = ptr::null_mut();
        // SAFETY: `WelsCreateSVCEncoder` writes a valid encoder pointer or leaves null.
        let rc = unsafe { api.WelsCreateSVCEncoder(&mut ptr) };
        if rc != 0 || ptr.is_null() {
            return Err(Error::unsupported(format!("libopenh264: cannot create encoder (error {rc})")));
        }
        // SAFETY: a live encoder object starts with a pointer to its vtable.
        if unsafe { (*ptr).is_null() } {
            // SAFETY: `ptr` came from `WelsCreateSVCEncoder` and is destroyed exactly once.
            unsafe { api.WelsDestroySVCEncoder(ptr) };
            return Err(Error::unsupported("libopenh264: encoder object has no vtable"));
        }
        Ok(Native { api, ptr, initialized: false, info: Box::default() })
    }

    fn vtbl(&self) -> &sys::ISVCEncoderVtbl {
        // SAFETY: `ptr` and its vtable pointer were checked non-null in `new` and stay
        // valid until `drop`.
        unsafe { &**self.ptr }
    }

    fn default_params(&mut self) -> Result<sys::SEncParamExt> {
        let f =
            self.vtbl().GetDefaultParams.ok_or_else(|| Error::unsupported("libopenh264: GetDefaultParams missing"))?;
        let mut p = sys::SEncParamExt::default();
        // SAFETY: `p` is a valid, writable `SEncParamExt`.
        let rc = unsafe { f(self.ptr, &mut p) };
        if rc != 0 {
            return Err(rc_err("GetDefaultParams", rc));
        }
        Ok(p)
    }

    fn set_int_option(&mut self, option: sys::ENCODER_OPTION, mut value: c_int) -> c_int {
        match self.vtbl().SetOption {
            // SAFETY: both options used here take a pointer to one `int`.
            Some(f) => unsafe { f(self.ptr, option, (&mut value as *mut c_int).cast::<c_void>()) },
            None => -1,
        }
    }

    fn initialize(&mut self, params: &sys::SEncParamExt) -> Result<()> {
        let f = self.vtbl().InitializeExt.ok_or_else(|| Error::unsupported("libopenh264: InitializeExt missing"))?;
        // Keep the library from writing to stderr.
        self.set_int_option(sys::ENCODER_OPTION_TRACE_LEVEL, sys::WELS_LOG_QUIET as c_int);
        // SAFETY: `params` is a fully initialised `SEncParamExt`.
        let rc = unsafe { f(self.ptr, params) };
        if rc != 0 {
            return Err(Error::arg(format!(
                "libopenh264: the encoder rejected these settings (error {rc}); check size, bitrate, profile and level"
            )));
        }
        self.initialized = true;
        self.set_int_option(sys::ENCODER_OPTION_TRACE_LEVEL, sys::WELS_LOG_QUIET as c_int);
        let rc = self.set_int_option(sys::ENCODER_OPTION_DATAFORMAT, sys::videoFormatI420 as c_int);
        if rc != 0 {
            return Err(rc_err("selecting I420 input", rc));
        }
        Ok(())
    }

    /// Copy the NAL units described by `info` (Annex B, 4 byte start codes).
    fn collect(info: &sys::SFrameBSInfo, out: &mut Vec<u8>) {
        let layers = info.iLayerNum.clamp(0, info.sLayerInfo.len() as c_int) as usize;
        for layer in &info.sLayerInfo[..layers] {
            if layer.pBsBuf.is_null() || layer.pNalLengthInByte.is_null() || layer.iNalCount <= 0 {
                continue;
            }
            let mut total = 0usize;
            for i in 0..layer.iNalCount as usize {
                // SAFETY: OpenH264 guarantees `iNalCount` readable lengths.
                let len = unsafe { *layer.pNalLengthInByte.add(i) };
                total += len.max(0) as usize;
            }
            // SAFETY: the layer's bitstream buffer holds the sum of its NAL lengths and
            // stays valid until the next call into the encoder.
            out.extend_from_slice(unsafe { std::slice::from_raw_parts(layer.pBsBuf, total) });
        }
    }

    /// SPS + PPS as Annex B.
    fn parameter_sets(&mut self) -> Result<Vec<u8>> {
        let f = self
            .vtbl()
            .EncodeParameterSets
            .ok_or_else(|| Error::unsupported("libopenh264: EncodeParameterSets missing"))?;
        // SAFETY: the encoder is initialised and `info` is a valid output structure.
        let rc = unsafe { f(self.ptr, &mut *self.info) };
        if rc != 0 {
            return Err(rc_err("EncodeParameterSets", rc));
        }
        let mut out = Vec::new();
        Self::collect(&self.info, &mut out);
        Ok(out)
    }

    /// Encode one I420 picture. Returns the frame type; the bitstream is appended to `out`.
    fn encode(
        &mut self,
        planes: [&[u8]; 3],
        strides: [usize; 3],
        width: usize,
        height: usize,
        timestamp_ms: i64,
        out: &mut Vec<u8>,
    ) -> Result<sys::EVideoFrameType> {
        let f = self.vtbl().EncodeFrame.ok_or_else(|| Error::unsupported("libopenh264: EncodeFrame missing"))?;
        let mut pic = sys::SSourcePicture::default();
        pic.iColorFormat = sys::videoFormatI420 as c_int;
        pic.iPicWidth = width as c_int;
        pic.iPicHeight = height as c_int;
        pic.uiTimeStamp = timestamp_ms;
        for i in 0..3 {
            pic.iStride[i] = strides[i] as c_int;
            // OpenH264 only reads the source picture; the API is simply not const-correct.
            pic.pData[i] = planes[i].as_ptr().cast_mut();
        }
        // SAFETY: the caller verified (`check_planes`) that every plane holds
        // `stride * (rows - 1) + row_bytes` bytes for a `width`×`height` 4:2:0 picture
        // and the encoder was initialised for exactly that size.
        let rc = unsafe { f(self.ptr, &pic, &mut *self.info) };
        if rc != 0 {
            return Err(rc_err("EncodeFrame", rc));
        }
        Self::collect(&self.info, out);
        Ok(self.info.eFrameType)
    }
}

impl Drop for Native {
    fn drop(&mut self) {
        if self.initialized {
            if let Some(f) = self.vtbl().Uninitialize {
                // SAFETY: the encoder was initialised and is not used afterwards.
                unsafe { f(self.ptr) };
            }
        }
        // SAFETY: `ptr` came from `WelsCreateSVCEncoder` and is destroyed exactly once.
        unsafe { self.api.WelsDestroySVCEncoder(self.ptr) };
    }
}

pub struct OpenH264Encoder {
    native: Native,
    params: CodecParameters,
    width: usize,
    height: usize,
    clock: Clock,
    /// Emit length-prefixed NAL units without in-band parameter sets (MP4 form).
    mp4_form: bool,
    out: VecDeque<Packet>,
    scratch: Vec<u8>,
    eof: bool,
}

fn parse_level(v: &str) -> Result<c_int> {
    Ok(match v.trim() {
        "1" | "1.0" | "10" => sys::LEVEL_1_0,
        "1b" | "9" => sys::LEVEL_1_B,
        "1.1" | "11" => sys::LEVEL_1_1,
        "1.2" | "12" => sys::LEVEL_1_2,
        "1.3" | "13" => sys::LEVEL_1_3,
        "2" | "2.0" | "20" => sys::LEVEL_2_0,
        "2.1" | "21" => sys::LEVEL_2_1,
        "2.2" | "22" => sys::LEVEL_2_2,
        "3" | "3.0" | "30" => sys::LEVEL_3_0,
        "3.1" | "31" => sys::LEVEL_3_1,
        "3.2" | "32" => sys::LEVEL_3_2,
        "4" | "4.0" | "40" => sys::LEVEL_4_0,
        "4.1" | "41" => sys::LEVEL_4_1,
        "4.2" | "42" => sys::LEVEL_4_2,
        "5" | "5.0" | "50" => sys::LEVEL_5_0,
        "5.1" | "51" => sys::LEVEL_5_1,
        "5.2" | "52" => sys::LEVEL_5_2,
        "auto" | "0" => sys::LEVEL_UNKNOWN,
        other => return Err(Error::arg(format!("libopenh264: unknown level '{other}'"))),
    })
}

const SAR_IDC: [(i64, i64, c_int); 13] = [
    (1, 1, sys::ASP_1x1),
    (12, 11, sys::ASP_12x11),
    (10, 11, sys::ASP_10x11),
    (16, 11, sys::ASP_16x11),
    (40, 33, sys::ASP_40x33),
    (24, 11, sys::ASP_24x11),
    (20, 11, sys::ASP_20x11),
    (32, 11, sys::ASP_32x11),
    (80, 33, sys::ASP_80x33),
    (18, 11, sys::ASP_18x11),
    (15, 11, sys::ASP_15x11),
    (64, 33, sys::ASP_64x33),
    (160, 99, sys::ASP_160x99),
];

pub fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    let o = &cfg.options;
    let (width, height) = (cfg.params.width, cfg.params.height);
    if width == 0 || height == 0 {
        return Err(Error::arg("libopenh264: picture size is not set"));
    }
    if width % 2 != 0 || height % 2 != 0 {
        return Err(Error::arg(format!(
            "libopenh264: width and height must be even for 4:2:0 H.264 (got {width}x{height}); add e.g. scale=trunc(iw/2)*2:trunc(ih/2)*2"
        )));
    }
    if width.max(height) > 3840 || width.min(height) > 2160 {
        return Err(Error::unsupported(format!(
            "libopenh264: {width}x{height} exceeds the encoder's maximum of 3840x2160 (level 5.2)"
        )));
    }
    match cfg.params.pix_fmt {
        None | Some(PixelFormat::Yuv420p) => {}
        Some(f) => {
            return Err(Error::unsupported(format!("libopenh264: pixel format {f} is not supported (only yuv420p)")))
        }
    }

    let fps = frame_rate_of(cfg);
    let time_base = time_base_of(cfg, fps);
    let fps_f = fps.as_f64().max(0.001);
    // OpenH264 clamps its frame rate to 60: scale the bitrate so that the bits/second
    // target still holds for faster material.
    const MAX_FPS: f64 = 60.0;
    let enc_fps = fps_f.clamp(1.0, MAX_FPS);

    let mut native = Native::new()?;
    let mut p = native.default_params()?;

    // ---- rate control ----
    let qp = match opt_num::<f64>(o, &["qp"])? {
        Some(q) => Some(q),
        None => opt_num::<f64>(o, &["crf"])?,
    };
    if let Some(q) = qp {
        if !(0.0..=51.0).contains(&q) {
            return Err(Error::arg(format!("libopenh264: qp/crf must be within 0..51 (got {q})")));
        }
    }
    let default_bitrate = (width as f64 * height as f64 * fps_f.min(MAX_FPS) * 0.07).max(64_000.0);
    let bit_rate = if cfg.params.bit_rate > 0 { cfg.params.bit_rate as f64 } else { default_bitrate };
    let rc_mode = match opt(o, &["rc_mode", "rc-mode"]) {
        Some("quality") => sys::RC_QUALITY_MODE,
        Some("bitrate") => sys::RC_BITRATE_MODE,
        Some("buffer") => sys::RC_BUFFERBASED_MODE,
        Some("timestamp") => sys::RC_TIMESTAMP_MODE,
        Some("off") => sys::RC_OFF_MODE,
        Some(other) => {
            return Err(Error::arg(format!(
                "libopenh264: unknown rc_mode '{other}' (quality, bitrate, buffer, timestamp, off)"
            )))
        }
        None if qp.is_some() => sys::RC_OFF_MODE,
        None if cfg.params.bit_rate > 0 => sys::RC_BITRATE_MODE,
        None => sys::RC_QUALITY_MODE,
    };
    let scaled = |bps: f64| -> c_int { (bps * enc_fps / fps_f).clamp(1000.0, i32::MAX as f64 / 2.0) as c_int };
    let target = scaled(bit_rate);
    let max_rate = match opt_bitrate(o, &["maxrate"])? {
        Some(m) if m > 0 => scaled(m as f64).max(target),
        _ => sys::UNSPECIFIED_BIT_RATE as c_int,
    };
    let qmin = opt_num::<i32>(o, &["qmin"])?.unwrap_or(0).clamp(0, 51);
    let qmax = opt_num::<i32>(o, &["qmax"])?.unwrap_or(51).clamp(qmin, 51);

    // ---- profile / entropy coder ----
    let profile = match opt(o, &["profile"]).map(|s| s.to_ascii_lowercase()).as_deref() {
        Some("baseline") | Some("constrained_baseline") | Some("constrained-baseline") | Some("66") => {
            sys::PRO_BASELINE
        }
        Some("main") | Some("77") => sys::PRO_MAIN,
        Some("high") | Some("100") | None => sys::PRO_HIGH,
        Some(other) => {
            return Err(Error::arg(format!("libopenh264: unsupported profile '{other}' (baseline, main, high)")))
        }
    };
    let cabac = match opt(o, &["coder"]).map(|s| s.to_ascii_lowercase()).as_deref() {
        Some("cabac") | Some("ac") | Some("1") => true,
        Some("cavlc") | Some("vlc") | Some("0") => false,
        Some(other) => return Err(Error::arg(format!("libopenh264: unknown coder '{other}' (cabac, cavlc)"))),
        None => profile != sys::PRO_BASELINE,
    };
    if cabac && profile == sys::PRO_BASELINE {
        return Err(Error::arg("libopenh264: CABAC is not available in the baseline profile"));
    }

    // ---- speed ----
    let complexity = match opt(o, &["complexity"]).or(opt(o, &["preset"])).map(|s| s.to_ascii_lowercase()).as_deref() {
        Some("low") | Some("ultrafast") | Some("superfast") | Some("veryfast") | Some("faster") => sys::LOW_COMPLEXITY,
        Some("medium") | Some("fast") | None => sys::MEDIUM_COMPLEXITY,
        Some("high") | Some("slow") | Some("slower") | Some("veryslow") | Some("placebo") => sys::HIGH_COMPLEXITY,
        Some(other) => return Err(Error::arg(format!("libopenh264: unknown preset/complexity '{other}'"))),
    };
    let threads = thread_budget(cfg)?;
    let mb_rows = height.div_ceil(16);
    // OpenH264 parallelises across slices only. More slices cost a little compression,
    // so keep at least ~8 macroblock rows per slice unless the user asks otherwise.
    let slices = match opt_num::<usize>(o, &["slices"])? {
        Some(n) if n > 0 => n,
        _ => threads.min((mb_rows / 8).max(1)),
    }
    .clamp(1, 35.min(mb_rows));
    let threads = threads.min(slices).max(1);

    p.iUsageType = match opt(o, &["usage"]) {
        Some("screen") => sys::SCREEN_CONTENT_REAL_TIME,
        Some("camera") | None => sys::CAMERA_VIDEO_REAL_TIME,
        Some(other) => return Err(Error::arg(format!("libopenh264: unknown usage '{other}' (camera, screen)"))),
    };
    p.iPicWidth = width as c_int;
    p.iPicHeight = height as c_int;
    p.iTargetBitrate = target;
    p.iMaxBitrate = max_rate;
    p.iRCMode = rc_mode;
    p.fMaxFrameRate = enc_fps as f32;
    p.iTemporalLayerNum = 1;
    p.iSpatialLayerNum = 1;
    p.iComplexityMode = complexity;
    p.uiIntraPeriod = opt_num::<u32>(o, &["g", "keyint"])?.unwrap_or(250);
    if let Some(refs) = opt_num::<i32>(o, &["refs"])? {
        p.iNumRefFrame = refs.clamp(1, 16);
    }
    p.eSpsPpsIdStrategy = sys::CONSTANT_ID;
    p.bPrefixNalAddingCtrl = false;
    p.bEnableSSEI = false;
    p.bSimulcastAVC = false;
    p.iEntropyCodingModeFlag = cabac as c_int;
    p.bEnableFrameSkip = o.get_bool("allow_skip_frames", false);
    p.iMinQp = qmin;
    p.iMaxQp = qmax;
    p.bEnableLongTermReference = false;
    p.iMultipleThreadIdc = threads as u16;
    p.iLoopFilterDisableIdc = if o.get_bool("loopfilter", true) { 0 } else { 1 };
    p.bEnableDenoise = o.get_bool("denoise", false);
    p.bEnableBackgroundDetection = o.get_bool("background_detection", true);
    p.bEnableAdaptiveQuant = o.get_bool("aq", true);
    p.bEnableFrameCroppingFlag = true;
    p.bEnableSceneChangeDetect = o.get_bool("scenecut", true);

    let layer = &mut p.sSpatialLayers[0];
    layer.iVideoWidth = width as c_int;
    layer.iVideoHeight = height as c_int;
    layer.fFrameRate = enc_fps as f32;
    layer.iSpatialBitrate = target;
    layer.iMaxSpatialBitrate = max_rate;
    layer.uiProfileIdc = profile;
    layer.uiLevelIdc = match opt(o, &["level"]) {
        Some(v) => parse_level(v)?,
        None => sys::LEVEL_UNKNOWN,
    };
    if let Some(q) = qp {
        let q = q.round() as c_int;
        layer.iDLayerQp = q;
        if rc_mode == sys::RC_OFF_MODE {
            p.iMinQp = q;
            p.iMaxQp = q;
        }
    }
    layer.sSliceArgument.uiSliceMode = if slices > 1 { sys::SM_FIXEDSLCNUM_SLICE } else { sys::SM_SINGLE_SLICE };
    layer.sSliceArgument.uiSliceNum = slices as u32;
    let color = cfg.params.color;
    let matrix = matrix_to_code(color.matrix);
    if color.range != ColorRange::Unspecified || matrix != 2 || color.primaries != 2 || color.transfer != 2 {
        layer.bVideoSignalTypePresent = true;
        layer.uiVideoFormat = 5; // unspecified
        layer.bFullRange = color.range == ColorRange::Full;
        if matrix != 2 || color.primaries != 2 || color.transfer != 2 {
            layer.bColorDescriptionPresent = true;
            layer.uiColorPrimaries = if color.primaries == 0 { 2 } else { color.primaries };
            layer.uiTransferCharacteristics = if color.transfer == 0 { 2 } else { color.transfer };
            layer.uiColorMatrix = matrix;
        }
    }
    let sar = cfg.params.sar.reduced();
    if sar.num > 0 && sar.den > 0 && sar != Rational::new(1, 1) {
        layer.bAspectRatioPresent = true;
        match SAR_IDC.iter().find(|(n, d, _)| *n == sar.num && *d == sar.den) {
            Some(&(_, _, idc)) => layer.eAspectRatio = idc,
            None => {
                // Extended SAR holds two 16 bit values.
                let mut s = sar;
                while s.num > 65535 || s.den > 65535 {
                    s = Rational::new((s.num + 1) / 2, (s.den + 1) / 2);
                }
                layer.eAspectRatio = sys::ASP_EXT_SAR;
                layer.sAspectRatioExtWidth = s.num.max(1) as u16;
                layer.sAspectRatioExtHeight = s.den.max(1) as u16;
            }
        }
    }

    native.initialize(&p)?;
    let headers = native.parameter_sets()?;
    let avc = AvcConfig::from_annexb(&headers)
        .ok_or_else(|| Error::invalid("libopenh264: the encoder produced no SPS/PPS"))?;

    let mut params = CodecParameters::video(CodecId::H264, width, height, PixelFormat::Yuv420p);
    params.frame_rate = fps;
    params.sar = cfg.params.sar;
    params.color = color;
    params.bit_rate = if rc_mode == sys::RC_OFF_MODE { 0 } else { bit_rate as u64 };
    if let Some(sps) = annexb_nals(&headers).into_iter().find(|n| n.first().is_some_and(|h| h & 0x1f == 7)) {
        if let Ok(s) = parse_sps(sps) {
            params.profile = Some(s.profile_idc as i32);
            params.level = Some(s.level_idc as i32);
        }
    }
    // MP4 form (avcC + length prefixed NALs) for containers that want global headers,
    // otherwise Annex B with the parameter sets repeated in front of every IDR.
    params.extradata = if cfg.global_header { avc.to_avcc_full() } else { avc.to_annexb() };

    Ok(Box::new(OpenH264Encoder {
        native,
        params,
        width,
        height,
        clock: Clock::new(time_base, fps),
        mp4_form: cfg.global_header,
        out: VecDeque::new(),
        scratch: Vec::new(),
        eof: false,
    }))
}

impl Encoder for OpenH264Encoder {
    fn params(&self) -> &CodecParameters {
        &self.params
    }

    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        let Frame::Video(v) = frame else {
            return Err(Error::arg("libopenh264: expected a video frame"));
        };
        if v.format != PixelFormat::Yuv420p {
            return Err(Error::unsupported(format!("libopenh264: frame is {}, expected yuv420p", v.format)));
        }
        check_planes(v, self.width, self.height)?;
        if v.planes.iter().take(3).any(|p| p.stride > i32::MAX as usize) {
            return Err(Error::invalid("libopenh264: plane stride too large"));
        }
        let (pts, duration) = self.clock.stamp(v);
        let ms = rescale(pts, self.clock.time_base, Rational::MILLIS);

        let mut bits = std::mem::take(&mut self.scratch);
        bits.clear();
        let kind = self.native.encode(
            [&v.planes[0].data, &v.planes[1].data, &v.planes[2].data],
            [v.planes[0].stride, v.planes[1].stride, v.planes[2].stride],
            self.width,
            self.height,
            ms,
            &mut bits,
        );
        let kind = match kind {
            Ok(k) => k,
            Err(e) => {
                self.scratch = bits;
                return Err(e);
            }
        };
        // `Skip`: rate control dropped the frame (only with `allow_skip_frames`).
        if kind != sys::videoFrameTypeSkip && kind != sys::videoFrameTypeInvalid && !bits.is_empty() {
            let key = kind == sys::videoFrameTypeIDR;
            let data = if self.mp4_form {
                let mut d = Vec::with_capacity(bits.len());
                for nal in annexb_nals(&bits) {
                    // Parameter sets live in the avcC record.
                    if matches!(nal.first().map(|h| h & 0x1f), Some(7) | Some(8) | None) {
                        continue;
                    }
                    d.extend_from_slice(&(nal.len() as u32).to_be_bytes());
                    d.extend_from_slice(nal);
                }
                d
            } else {
                bits.clone()
            };
            let mut pkt = Packet::new(0, data);
            pkt.pts = Some(pts);
            pkt.dts = Some(pts);
            pkt.duration = duration;
            pkt.time_base = self.clock.time_base;
            pkt.key = key;
            self.out.push_back(pkt);
        }
        self.scratch = bits;
        Ok(())
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        match self.out.pop_front() {
            Some(p) => Ok(p),
            None if self.eof => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }

    fn flush(&mut self) -> Result<()> {
        // OpenH264 has no lookahead: every frame was coded when it was sent.
        self.eof = true;
        Ok(())
    }
}
