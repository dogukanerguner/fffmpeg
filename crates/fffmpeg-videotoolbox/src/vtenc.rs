//! VideoToolbox hardware encoders (`VTCompressionSession`): H.264, HEVC and ProRes.
//!
//! ## Global headers
//! VideoToolbox only reveals the parameter sets together with the first encoded frame,
//! but `Encoder::params()` must expose `avcC` / `hvcC` right after construction when the
//! container asks for global headers. The constructor therefore encodes one black frame
//! in a throw-away session configured exactly like the real one and takes the parameter
//! sets from its output. When the first real frame arrives its parameter sets are
//! compared with those; should they ever differ, the real ones are additionally written
//! in-band in front of every keyframe so the stream stays decodable.
//!
//! ## Timestamps
//! Packets leave in decode order with the pts of the frame they encode. VideoToolbox's
//! own decode timestamps are not usable for muxing when frame reordering is on (they
//! equal the pts of earlier frames without leaving room for the reordering delay), so dts
//! is derived the classic way: the n-th packet gets the n-th smallest pts, shifted back
//! by the reorder delay. The first dts are therefore negative (pts are never shifted)
//! and `dts <= pts` holds for every packet; muxers see the delay as `pts - dts` of the
//! first packet (an edit list / `ctts` offset in MP4).
//!
//! The hardware encoders use a B-pyramid whose depth is not announced up front (the
//! H.264 SPS carries no bitstream restriction), so the delay is *measured*: the first
//! [`DELAY_PROBE_PACKETS`] packets are held back, the largest displacement between decode
//! and presentation position among them becomes the delay, and only then are packets
//! released. The pattern is fixed for a session, so this is exact in practice; should a
//! later packet still need more, its dts is clamped to stay `<= pts` and increasing.
use crate::bitstream::{Nal, ParamSets};
use crate::cf::{self, check, Cf, Dict, LockedPixelBuffer};
use crate::ffi::*;
use crate::pixels;
use fffmpeg_core::force_key::ForcedKeys;
use fffmpeg_core::options::parse_size;
use fffmpeg_core::rate_wish::{RateWish, WISHES};
use fffmpeg_core::{
    rescale, CodecId, CodecParameters, ColorRange, Encoder, EncoderConfig, Error, Frame, Packet, PixelFormat, Rational,
    Result, VideoFrame,
};
use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::ptr;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Duration;

const STALL_TIMEOUT: Duration = Duration::from_secs(20);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EncKind {
    H264,
    Hevc,
    ProRes,
}

impl EncKind {
    fn name(self) -> &'static str {
        match self {
            EncKind::H264 => "h264_videotoolbox",
            EncKind::Hevc => "hevc_videotoolbox",
            EncKind::ProRes => "prores_videotoolbox",
        }
    }
    fn nal(self) -> Option<Nal> {
        match self {
            EncKind::H264 => Some(Nal::H264),
            EncKind::Hevc => Some(Nal::Hevc),
            EncKind::ProRes => None,
        }
    }
}

/// Everything derived from the `EncoderConfig`; shared by the probe and the real session.
#[derive(Clone, Debug)]
struct Settings {
    kind: EncKind,
    codec: u32,
    width: usize,
    height: usize,
    /// CoreVideo pixel format of the session's input buffers.
    cv_format: u32,
    profile_level: Option<String>,
    profile_explicit: bool,
    bit_rate: u64,
    max_rate: u64,
    quality: Option<f64>,
    gop: i32,
    reorder: bool,
    realtime: bool,
    prio_speed: Option<bool>,
    hardware: Hardware,
    entropy: Option<bool>,
    frame_rate: Rational,
    color: fffmpeg_core::ColorInfo,
    sar: Rational,
    max_frame_delay: Option<i32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Hardware {
    Prefer,
    Require,
    Software,
}

/// Map an x264-style CRF (0..51) to a VideoToolbox quality (1.0..0.0).
///
/// Calibrated on Apple Silicon (M5) against libx264 `-preset medium` on clean and noisy
/// 1080p material: the points below give matching PSNR (and bit rates within roughly
/// 0.8x .. 1.5x of x264's). `crf 23` lands on quality 0.60.
fn crf_to_quality(crf: f64) -> f64 {
    const POINTS: [(f64, f64); 6] = [(0.0, 1.0), (18.0, 0.78), (23.0, 0.60), (28.0, 0.47), (36.0, 0.30), (51.0, 0.05)];
    let crf = crf.clamp(0.0, 51.0);
    for w in POINTS.windows(2) {
        let ((c0, q0), (c1, q1)) = (w[0], w[1]);
        if crf <= c1 {
            return q0 + (q1 - q0) * (crf - c0) / (c1 - c0);
        }
    }
    0.05
}

fn cv_format_for(kind: EncKind, fmt: PixelFormat, full: bool) -> Result<u32> {
    use PixelFormat::*;
    Ok(match (fmt, full) {
        (Yuv420p | Nv12, false) => PF_420V,
        (Yuv420p | Nv12, true) => PF_420F,
        (Yuv420p10le | P010le, false) if kind != EncKind::H264 => PF_X420,
        (Yuv420p10le | P010le, true) if kind != EncKind::H264 => PF_XF20,
        (Yuv422p10le, false) if kind != EncKind::H264 => PF_X422,
        (Yuv422p10le, true) if kind != EncKind::H264 => PF_XF22,
        (Yuv444p10le, false) if kind == EncKind::ProRes => PF_X444,
        (Yuv444p10le, true) if kind == EncKind::ProRes => PF_XF44,
        (Yuv422p, false) if kind == EncKind::ProRes => PF_422V,
        (Yuv422p, true) if kind == EncKind::ProRes => PF_422F,
        _ => return Err(Error::unsupported(format!("{}: pixel format {} is not supported", kind.name(), fmt))),
    })
}

impl Settings {
    fn from_config(kind: EncKind, cfg: &EncoderConfig) -> Result<Settings> {
        let p = &cfg.params;
        let o = &cfg.options;
        if p.width == 0 || p.height == 0 || p.width > 16384 || p.height > 16384 {
            return Err(Error::arg(format!("{}: invalid picture size {}x{}", kind.name(), p.width, p.height)));
        }
        let fmt = p.pix_fmt.unwrap_or(PixelFormat::Yuv420p);
        let full = p.color.range == ColorRange::Full;
        let cv_format = cv_format_for(kind, fmt, full)?;
        let ten_bit = fmt.desc().depth > 8;
        let is_422 = fmt.desc().log2_cw == 1 && fmt.desc().log2_ch == 0;
        let profile_opt = o.get("profile").map(|s| s.trim().to_ascii_lowercase());
        let level_opt = o.get("level").map(|s| s.trim().to_string());

        let mut reorder = match (o.get("bf"), o.get("allow_b_frames")) {
            (_, Some(_)) => o.get_bool("allow_b_frames", true),
            (Some(_), None) => o.get_or::<i32>("bf", 1) > 0,
            // like ffmpeg
            (None, None) => false,
        };
        let mut codec = match kind {
            EncKind::H264 => kCMVideoCodecType_H264,
            EncKind::Hevc => kCMVideoCodecType_HEVC,
            EncKind::ProRes => kCMVideoCodecType_AppleProRes422,
        };
        let mut profile_level = None;
        match kind {
            EncKind::H264 => {
                let name = match profile_opt.as_deref() {
                    None | Some("high") | Some("100") => "High",
                    Some("main") | Some("77") => "Main",
                    Some("baseline") | Some("66") => "Baseline",
                    Some("constrained_baseline") | Some("constrainedbaseline") => "ConstrainedBaseline",
                    Some("constrained_high") | Some("constrainedhigh") => "ConstrainedHigh",
                    Some("extended") => "Extended",
                    Some(other) => return Err(Error::arg(format!("h264_videotoolbox: unknown profile '{other}'"))),
                };
                if name.contains("Baseline") || name == "ConstrainedHigh" {
                    reorder = false;
                }
                let level = match level_opt.as_deref() {
                    None | Some("auto") | Some("0") | Some("") => "AutoLevel".to_string(),
                    Some(l) => {
                        // "4.1", "41" and "4_1" are all accepted.
                        let digits: String = l.chars().filter(|c| c.is_ascii_digit()).collect();
                        match digits.len() {
                            1 => format!("{digits}_0"),
                            2 => format!("{}_{}", &digits[..1], &digits[1..]),
                            _ => return Err(Error::arg(format!("h264_videotoolbox: invalid level '{l}'"))),
                        }
                    }
                };
                profile_level = Some(format!("H264_{name}_{level}"));
            }
            EncKind::Hevc => {
                let name = match profile_opt.as_deref() {
                    None if is_422 => "Main42210",
                    None if ten_bit => "Main10",
                    None | Some("main") | Some("1") => "Main",
                    Some("main10") | Some("2") => "Main10",
                    Some("main42210") | Some("main422-10") | Some("rext") => "Main42210",
                    Some(other) => return Err(Error::arg(format!("hevc_videotoolbox: unknown profile '{other}'"))),
                };
                if name == "Main" && ten_bit {
                    return Err(Error::arg("hevc_videotoolbox: profile main needs an 8-bit pixel format"));
                }
                profile_level = Some(format!("HEVC_{name}_AutoLevel"));
            }
            EncKind::ProRes => {
                reorder = false;
                let is_444 = fmt == PixelFormat::Yuv444p10le;
                codec = match profile_opt.as_deref() {
                    None | Some("auto") if is_444 => kCMVideoCodecType_AppleProRes4444,
                    None | Some("auto") | Some("standard") | Some("2") | Some("422") => {
                        kCMVideoCodecType_AppleProRes422
                    }
                    Some("proxy") | Some("0") => kCMVideoCodecType_AppleProRes422Proxy,
                    Some("lt") | Some("1") => kCMVideoCodecType_AppleProRes422LT,
                    Some("hq") | Some("3") => kCMVideoCodecType_AppleProRes422HQ,
                    Some("4444") | Some("4") => kCMVideoCodecType_AppleProRes4444,
                    Some("xq") | Some("4444xq") | Some("5") => kCMVideoCodecType_AppleProRes4444XQ,
                    Some(other) => return Err(Error::arg(format!("prores_videotoolbox: unknown profile '{other}'"))),
                };
            }
        }

        let size_opt = |key: &str| -> Result<u64> {
            match o.get(key) {
                None => Ok(0),
                Some(v) => parse_size(v).ok_or_else(|| Error::arg(format!("invalid value '{v}' for option '{key}'"))),
            }
        };
        let mut bit_rate = p.bit_rate;
        if bit_rate == 0 {
            bit_rate = size_opt("b")?;
        }
        let mut max_rate = size_opt("maxrate")?;
        if o.contains(WISHES) && bit_rate > 0 {
            // Once lowered, macOS does not let the limit rise again, and beside a limit it does not
            // obey a new average. The average alone is kept well enough.
            max_rate = 0;
        }
        let mut quality = None;
        for key in ["constant_quality", "q", "qscale", "global_quality"] {
            if let Some(v) = o.get_parsed::<f64>(key)? {
                // 0..100 like ffmpeg's `-q:v` for VideoToolbox; values <= 1 are taken as-is.
                quality = Some(if v > 1.0 { (v / 100.0).clamp(0.0, 1.0) } else { v.clamp(0.0, 1.0) });
                break;
            }
        }
        if quality.is_none() {
            if let Some(crf) = o.get_parsed::<f64>("crf")? {
                quality = Some(crf_to_quality(crf));
            }
        }
        // With neither a quality nor a bit rate VideoToolbox chooses the rate, as in ffmpeg.
        if kind == EncKind::ProRes {
            // ProRes is a fixed-quality codec: the flavour decides the data rate.
            bit_rate = 0;
            quality = None;
        }

        let fps = if p.frame_rate.num > 0 && p.frame_rate.den > 0 { p.frame_rate } else { Rational::ZERO };
        let gop = match o.get_parsed::<i32>("g")? {
            Some(g) => g.max(1),
            None => 12,
        };
        let hardware = if o.get_bool("require_sw", false) {
            Hardware::Software
        } else if o.contains("allow_sw") && !o.get_bool("allow_sw", true) {
            Hardware::Require
        } else {
            Hardware::Prefer
        };
        let entropy = match o.get("entropy").or_else(|| o.get("coder")) {
            None => None,
            Some("cabac") | Some("ac") | Some("1") => Some(true),
            Some("cavlc") | Some("vlc") | Some("0") => Some(false),
            Some(other) => return Err(Error::arg(format!("unknown entropy mode '{other}' (cabac|cavlc)"))),
        };
        Ok(Settings {
            kind,
            codec,
            width: p.width,
            height: p.height,
            cv_format,
            profile_explicit: profile_opt.is_some() || level_opt.is_some(),
            profile_level,
            bit_rate,
            max_rate,
            quality,
            gop,
            reorder,
            realtime: o.get_bool("realtime", false),
            prio_speed: o.get("prio_speed").map(|_| o.get_bool("prio_speed", false)),
            hardware,
            entropy,
            frame_rate: fps,
            color: p.color,
            sar: p.sar,
            max_frame_delay: o.get_parsed::<i32>("max_frame_delay")?,
        })
    }
}

/// Bookkeeping for a submitted frame.
struct Pending {
    pts: i64,
    duration: i64,
    /// Position in submission (= presentation) order.
    index: i64,
}

/// One encoded frame as delivered by the callback (payload still length prefixed).
struct Encoded {
    data: Vec<u8>,
    key: bool,
    pts: i64,
    duration: i64,
    index: i64,
    /// Parameter sets, attached whenever the format description changed.
    sets: Option<ParamSets>,
}

#[derive(Default)]
struct State {
    pending: HashMap<usize, Pending>,
    out: VecDeque<Encoded>,
    error: Option<OSStatus>,
    dropped: u64,
    /// Address of the last format description seen (identity check only, never dereferenced).
    last_format: usize,
}

struct Shared {
    state: Mutex<State>,
    cond: Condvar,
    nal: Option<Nal>,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

extern "C" fn encode_callback(
    refcon: *mut c_void,
    frame_refcon: *mut c_void,
    status: OSStatus,
    _flags: u32,
    sample: CMSampleBufferRef,
) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if refcon.is_null() {
            return;
        }
        // SAFETY: `refcon` is `Arc::as_ptr` of the `Shared` owned by the `Session`, which
        // completes and invalidates the VT session before dropping its Arc.
        let shared = unsafe { &*(refcon as *const Shared) };
        let seq = frame_refcon as usize;
        // The sample buffer is only borrowed for the duration of the callback.
        let mut encoded: Option<Result<(Vec<u8>, bool, usize)>> = None;
        if status == 0 && !sample.is_null() {
            // SAFETY: `sample` is a valid sample buffer during the callback; all accessors
            // follow the Get rule and their results are used before returning.
            encoded = Some(unsafe {
                let key = {
                    let arr = CMSampleBufferGetSampleAttachmentsArray(sample, 0);
                    if arr.is_null() || CFArrayGetCount(arr) < 1 {
                        true
                    } else {
                        let d = CFArrayGetValueAtIndex(arr, 0);
                        !cf::is_true(cf::dict_get(d, kCMSampleAttachmentKey_NotSync))
                    }
                };
                let fmt = CMSampleBufferGetFormatDescription(sample) as usize;
                cf::block_buffer_bytes(CMSampleBufferGetDataBuffer(sample)).map(|d| (d, key, fmt))
            });
        }
        let mut st = shared.lock();
        let meta = st.pending.remove(&seq);
        match (meta, encoded) {
            (Some(m), Some(Ok((data, key, fmt)))) => {
                let mut sets = None;
                if let Some(nal) = shared.nal {
                    if fmt != st.last_format {
                        st.last_format = fmt;
                        // SAFETY: the format description belongs to the live sample buffer.
                        let list =
                            cf::parameter_sets(unsafe { CMSampleBufferGetFormatDescription(sample) }, nal == Nal::Hevc);
                        let mut ps = ParamSets::default();
                        for s in &list {
                            ps.insert(nal, s);
                        }
                        sets = Some(ps);
                    }
                }
                st.out.push_back(Encoded { data, key, pts: m.pts, duration: m.duration, index: m.index, sets });
            }
            (Some(_), Some(Err(_))) => st.error = Some(-1),
            (Some(_), None) => {
                if status != 0 {
                    st.error = Some(status);
                } else {
                    st.dropped += 1;
                }
            }
            (None, _) => {}
        }
        drop(st);
        shared.cond.notify_all();
    }));
}

/// An open compression session; dropping completes outstanding frames and invalidates it.
struct Session {
    session: Cf,
    shared: Arc<Shared>,
}

fn set_prop(session: &Cf, key: CFStringRef, value: CFTypeRef) -> OSStatus {
    // SAFETY: valid session, immortal key constant, valid CF value.
    unsafe { VTSessionSetProperty(session.as_mut_ptr(), key, value) }
}

impl Session {
    fn new(s: &Settings) -> Result<Session> {
        let shared = Arc::new(Shared { state: Mutex::new(State::default()), cond: Condvar::new(), nal: s.kind.nal() });
        let mut spec = Dict::new();
        let mut attrs = Dict::new();
        let io_surface = Dict::new();
        // SAFETY: reading immortal framework constants.
        unsafe {
            match s.hardware {
                Hardware::Prefer => {
                    spec.set_bool(kVTVideoEncoderSpecification_EnableHardwareAcceleratedVideoEncoder, true)
                }
                Hardware::Require => {
                    spec.set_bool(kVTVideoEncoderSpecification_RequireHardwareAcceleratedVideoEncoder, true)
                }
                Hardware::Software => {
                    spec.set_bool(kVTVideoEncoderSpecification_EnableHardwareAcceleratedVideoEncoder, false)
                }
            }
            attrs.set_i32(kCVPixelBufferPixelFormatTypeKey, s.cv_format as i32);
            attrs.set_i32(kCVPixelBufferWidthKey, s.width as i32);
            attrs.set_i32(kCVPixelBufferHeightKey, s.height as i32);
            attrs.set(kCVPixelBufferIOSurfacePropertiesKey, io_surface.as_ptr());
        }
        let mut out: VTCompressionSessionRef = ptr::null_mut();
        // SAFETY: valid dictionaries and out pointer. The refcon outlives the session
        // because `Session` owns the Arc and invalidates the VT session in `Drop`.
        let st = unsafe {
            VTCompressionSessionCreate(
                ptr::null(),
                s.width as i32,
                s.height as i32,
                s.codec,
                spec.as_ptr(),
                attrs.as_ptr(),
                ptr::null(),
                encode_callback,
                Arc::as_ptr(&shared) as *mut c_void,
                &mut out,
            )
        };
        check(st, &format!("{}: VTCompressionSessionCreate", s.kind.name()))?;
        let session =
            Cf::from_owned(out).ok_or_else(|| Error::invalid("VTCompressionSessionCreate returned no session"))?;
        let this = Session { session, shared };
        this.configure(s)?;
        // SAFETY: valid session.
        check(
            unsafe { VTCompressionSessionPrepareToEncodeFrames(this.session.as_mut_ptr()) },
            "VTCompressionSessionPrepareToEncodeFrames",
        )?;
        Ok(this)
    }

    fn configure(&self, s: &Settings) -> Result<()> {
        let se = &self.session;
        let name = s.kind.name();
        // SAFETY (whole block): reading immortal framework key constants.
        unsafe {
            set_prop(se, kVTCompressionPropertyKey_RealTime, cf::boolean(s.realtime));
            if let Some(pl) = &s.profile_level {
                let v = cf::string(pl);
                let st = set_prop(se, kVTCompressionPropertyKey_ProfileLevel, v.as_ptr());
                if st != 0 {
                    if s.profile_explicit {
                        return Err(Error::arg(format!(
                            "{name}: profile/level '{pl}' rejected by VideoToolbox ({st})"
                        )));
                    }
                    return Err(cf::os_error(st, &format!("{name}: setting profile {pl}")));
                }
            }
            if s.kind != EncKind::ProRes {
                // Not fatal when refused: the encoder then simply does not reorder, and the
                // dts logic measures the real delay anyway.
                set_prop(se, kVTCompressionPropertyKey_AllowFrameReordering, cf::boolean(s.reorder));
                set_prop(se, kVTCompressionPropertyKey_MaxKeyFrameInterval, cf::number_i32(s.gop).as_ptr());
                if let Some(d) = s.max_frame_delay {
                    set_prop(se, kVTCompressionPropertyKey_MaxFrameDelayCount, cf::number_i32(d).as_ptr());
                }
                if s.bit_rate > 0 {
                    let st = set_prop(
                        se,
                        kVTCompressionPropertyKey_AverageBitRate,
                        cf::number_i64(s.bit_rate as i64).as_ptr(),
                    );
                    check(st, &format!("{name}: setting the bit rate"))?;
                } else if let Some(q) = s.quality {
                    let st = set_prop(se, kVTCompressionPropertyKey_Quality, cf::number_f64(q).as_ptr());
                    check(st, &format!("{name}: setting constant quality"))?;
                }
                if s.max_rate > 0 {
                    // [bytes, seconds]: cap the data rate over a one second window.
                    let bytes = cf::number_i64((s.max_rate / 8) as i64);
                    let secs = cf::number_f64(1.0);
                    let arr = cf::array(&[bytes.as_ptr(), secs.as_ptr()]);
                    set_prop(se, kVTCompressionPropertyKey_DataRateLimits, arr.as_ptr());
                }
                if let Some(speed) = s.prio_speed {
                    set_prop(se, kVTCompressionPropertyKey_PrioritizeEncodingSpeedOverQuality, cf::boolean(speed));
                }
            }
            if s.kind == EncKind::H264 {
                if let Some(cabac) = s.entropy {
                    let v = if cabac { kVTH264EntropyMode_CABAC } else { kVTH264EntropyMode_CAVLC };
                    set_prop(se, kVTCompressionPropertyKey_H264EntropyMode, v);
                }
            }
            // Where VideoToolbox chooses the rate it takes the frame rate into account, 30 if none
            // is given. ffmpeg gives none.
            let own_rate = s.kind != EncKind::ProRes && s.bit_rate == 0 && s.quality.is_none();
            if s.frame_rate.num > 0 && !own_rate {
                set_prop(
                    se,
                    kVTCompressionPropertyKey_ExpectedFrameRate,
                    cf::number_f64(s.frame_rate.as_f64()).as_ptr(),
                );
            }
            let c = &s.color;
            if c.primaries != 2 {
                let v = cf::color::primaries_string(c.primaries as i32);
                if !v.is_null() {
                    set_prop(se, kVTCompressionPropertyKey_ColorPrimaries, v);
                }
            }
            if c.transfer != 2 {
                let v = cf::color::transfer_string(c.transfer as i32);
                if !v.is_null() {
                    set_prop(se, kVTCompressionPropertyKey_TransferFunction, v);
                }
            }
            if let Some(code) = cf::color::matrix_code(c.matrix) {
                let v = cf::color::matrix_string(code);
                if !v.is_null() {
                    set_prop(se, kVTCompressionPropertyKey_YCbCrMatrix, v);
                }
            }
            if s.sar.num > 0 && s.sar.den > 0 && s.sar.num != s.sar.den {
                let mut par = Dict::new();
                par.set_i32(
                    kCVImageBufferPixelAspectRatioHorizontalSpacingKey,
                    s.sar.num.clamp(1, i32::MAX as i64) as i32,
                );
                par.set_i32(
                    kCVImageBufferPixelAspectRatioVerticalSpacingKey,
                    s.sar.den.clamp(1, i32::MAX as i64) as i32,
                );
                set_prop(se, kVTCompressionPropertyKey_PixelAspectRatio, par.as_ptr());
            }
        }
        Ok(())
    }

    /// A writable input buffer, from the session's pool when it has one.
    fn pixel_buffer(&self, s: &Settings) -> Result<Cf> {
        let mut out: CVPixelBufferRef = ptr::null_mut();
        // SAFETY: valid session; the pool is borrowed (Get rule) and used immediately.
        let st = unsafe {
            let pool = VTCompressionSessionGetPixelBufferPool(self.session.as_mut_ptr());
            if pool.is_null() {
                let mut attrs = Dict::new();
                let io_surface = Dict::new();
                attrs.set(kCVPixelBufferIOSurfacePropertiesKey, io_surface.as_ptr());
                CVPixelBufferCreate(ptr::null(), s.width, s.height, s.cv_format, attrs.as_ptr(), &mut out)
            } else {
                CVPixelBufferPoolCreatePixelBuffer(ptr::null(), pool, &mut out)
            }
        };
        check(st, "CVPixelBufferPoolCreatePixelBuffer")?;
        Cf::from_owned(out).ok_or_else(|| Error::invalid("no pixel buffer"))
    }

    /// Go on with this part of the bitrate.
    fn set_rate(&self, s: &Settings, part: f64) {
        // SAFETY: a constant of the framework.
        let key = unsafe { kVTCompressionPropertyKey_AverageBitRate };
        set_prop(&self.session, key, cf::number_i64((s.bit_rate as f64 * part) as i64).as_ptr());
    }

    fn encode(&self, image: &Cf, pts: CMTime, duration: CMTime, seq: usize, key: bool) -> OSStatus {
        let mut info = 0u32;
        let forced = key.then(|| {
            let mut d = Dict::new();
            // SAFETY: a constant of the framework.
            d.set_bool(unsafe { kVTEncodeFrameOptionKey_ForceKeyFrame }, true);
            d
        });
        // SAFETY: valid session and pixel buffer (retained by VT for as long as needed).
        unsafe {
            VTCompressionSessionEncodeFrame(
                self.session.as_mut_ptr(),
                image.as_mut_ptr(),
                pts,
                duration,
                forced.as_ref().map_or(ptr::null(), |d| d.as_ptr()),
                seq as *mut c_void,
                &mut info,
            )
        }
    }

    fn complete(&self) -> OSStatus {
        // SAFETY: valid session; an invalid time means "everything".
        unsafe { VTCompressionSessionCompleteFrames(self.session.as_mut_ptr(), CMTime::INVALID) }
    }

    fn is_hardware(&self) -> bool {
        let mut v: CFTypeRef = ptr::null();
        // SAFETY: valid session; Copy rule, the result is wrapped and released.
        let st = unsafe {
            VTSessionCopyProperty(
                self.session.as_mut_ptr(),
                kVTCompressionPropertyKey_UsingHardwareAcceleratedVideoEncoder,
                ptr::null(),
                &mut v as *mut CFTypeRef as *mut c_void,
            )
        };
        let owned = Cf::from_owned(v);
        st == 0 && owned.as_ref().is_some_and(|o| cf::is_true(o.as_ptr()))
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.complete();
        // SAFETY: valid session; no callbacks are delivered after invalidation.
        unsafe { VTCompressionSessionInvalidate(self.session.as_mut_ptr()) };
    }
}

/// Copy a frame into a (locked) CoreVideo bi-planar buffer.
fn upload(frame: &VideoFrame, image: &Cf) -> Result<()> {
    let mut lock = LockedPixelBuffer::lock(image, false)?;
    let (w, h) = (frame.width, frame.height);
    let d = frame.format.desc();
    let wide = d.depth > 8;
    let bps = if wide { 2 } else { 1 };
    let semi = matches!(frame.format, PixelFormat::Nv12 | PixelFormat::P010le);
    let cw = frame.format.plane_width(1, w);
    let ch = frame.format.plane_height(1, h);
    let (p0, p1) = match (lock.plane(0), lock.plane(1)) {
        (Some(a), Some(b)) => (a, b),
        _ => return Err(Error::invalid("encoder input buffer has no CPU-writable planes")),
    };
    if lock.width() != w || lock.height() != h || p0.height < h || p1.height < ch {
        return Err(Error::invalid("encoder input buffer does not match the frame size"));
    }
    let need = if semi { 2 } else { 3 };
    if frame.planes.len() < need {
        return Err(Error::invalid("frame has too few planes"));
    }
    for (i, p) in frame.planes.iter().take(need).enumerate() {
        let rows = frame.format.plane_height(i, h);
        let rb = frame.format.plane_row_bytes(i, w);
        if p.stride < rb || p.data.len() < p.stride * rows.saturating_sub(1) + rb {
            return Err(Error::invalid("frame plane is smaller than its picture"));
        }
    }
    {
        let y_dst = lock.plane_bytes_mut(&cf::PlaneRef { height: h, ..p0 }, w * bps)?;
        let y = &frame.planes[0];
        if wide && !semi {
            pixels::shift_rows16(&y.data, y.stride, y_dst, p0.stride, w, h, -6);
        } else {
            pixels::copy_rows(&y.data, y.stride, y_dst, p0.stride, w * bps, h);
        }
    }
    let c_dst = lock.plane_bytes_mut(&cf::PlaneRef { height: ch, ..p1 }, cw * 2 * bps)?;
    if semi {
        let c = &frame.planes[1];
        pixels::copy_rows(&c.data, c.stride, c_dst, p1.stride, cw * 2 * bps, ch);
    } else {
        let (u, v) = (&frame.planes[1], &frame.planes[2]);
        if wide {
            pixels::interleave16(&u.data, u.stride, &v.data, v.stride, c_dst, p1.stride, cw, ch, 6);
        } else {
            pixels::interleave8(&u.data, u.stride, &v.data, v.stride, c_dst, p1.stride, cw, ch);
        }
    }
    Ok(())
}

/// Encode one black frame in a throw-away session and return its parameter sets.
fn probe_parameter_sets(s: &Settings, fmt: PixelFormat) -> Result<ParamSets> {
    let session = Session::new(s)?;
    let mut black = VideoFrame::new(fmt, s.width, s.height);
    black.color = s.color;
    black.fill_black();
    let image = session.pixel_buffer(s)?;
    upload(&black, &image)?;
    session.shared.lock().pending.insert(1, Pending { pts: 0, duration: 1, index: 0 });
    let (num, den) = if s.frame_rate.num > 0 { (s.frame_rate.den, s.frame_rate.num) } else { (1, 25) };
    let st = session.encode(
        &image,
        CMTime::new(0, den.clamp(1, i32::MAX as i64) as i32),
        CMTime::new(num, den.clamp(1, i32::MAX as i64) as i32),
        1,
        false,
    );
    check(st, "VTCompressionSessionEncodeFrame (probe)")?;
    check(session.complete(), "VTCompressionSessionCompleteFrames (probe)")?;
    let mut st = session.shared.lock();
    if let Some(e) = st.error {
        return Err(cf::os_error(e, "probe encode"));
    }
    st.out
        .iter_mut()
        .find_map(|e| e.sets.take())
        .ok_or_else(|| Error::invalid("VideoToolbox produced no parameter sets"))
}

pub(crate) struct VtEncoder {
    settings: Settings,
    session: Session,
    params: CodecParameters,
    time_base: Rational,
    input_format: PixelFormat,
    global_header: bool,
    /// Parameter sets announced in `params().extradata` (global header mode).
    header_sets: Option<ParamSets>,
    /// Parameter sets of the running session.
    sets: ParamSets,
    /// Write the parameter sets in-band although global headers were requested.
    inband_fallback: bool,
    next_seq: usize,
    /// `-force_key_frames`, and what viewers ask for.
    /// The network may want fewer bits.
    wish: RateWish,
    forced: ForcedKeys,
    /// pts of submitted frames, ascending, not yet used as a dts.
    dts_queue: VecDeque<i64>,
    first_pts: Option<i64>,
    last_pts: Option<i64>,
    frame_duration: i64,
    /// Reorder delay in frames; measured from the first packets when reordering is on.
    delay: i64,
    delay_known: bool,
    held: VecDeque<Encoded>,
    submitted: i64,
    emitted: i64,
    last_dts: Option<i64>,
    flushed: bool,
    /// CMTime scale used for the session's timestamps and the factor applied to pts.
    cm_scale: i32,
    cm_mul: i64,
    exact_cm: bool,
}

impl VtEncoder {
    pub(crate) fn new(kind: EncKind, cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
        let settings = Settings::from_config(kind, cfg)?;
        let input_format = cfg.params.pix_fmt.unwrap_or(PixelFormat::Yuv420p);
        if kind != EncKind::ProRes && (cfg.params.width % 2 != 0 || cfg.params.height % 2 != 0) {
            // VideoToolbox would silently drop the last column / row (measured: 321x241
            // comes out as 320x240) and the stream would no longer match the declared size.
            return Err(Error::arg(format!(
                "{}: width and height must be even (got {}x{}); crop, pad or scale first",
                kind.name(),
                cfg.params.width,
                cfg.params.height
            )));
        }
        let tb = if cfg.time_base.num > 0 && cfg.time_base.den > 0 { cfg.time_base } else { Rational::new(1, 25) };
        let mut params = cfg.params.clone();
        params.media_type = fffmpeg_core::MediaType::Video;
        params.codec_id = match kind {
            EncKind::H264 => CodecId::H264,
            EncKind::Hevc => CodecId::Hevc,
            EncKind::ProRes => CodecId::ProRes,
        };
        params.pix_fmt = Some(input_format);
        params.extradata.clear();
        if kind == EncKind::ProRes {
            params.codec_tag = u32::from_le_bytes(settings.codec.to_be_bytes());
        }
        let mut header_sets = None;
        if let Some(nal) = kind.nal() {
            if cfg.global_header {
                let sets = probe_parameter_sets(&settings, input_format)?;
                params.extradata = sets.to_config_record(nal)?;
                header_sets = Some(sets);
            }
        }
        let session = Session::new(&settings)?;
        let frame_duration = if settings.frame_rate.num > 0 {
            rescale(1, Rational::new(settings.frame_rate.den, settings.frame_rate.num), tb).max(1)
        } else {
            0
        };
        // Express pts exactly as CMTime when the time base allows it.
        let (cm_scale, cm_mul, exact_cm) = if tb.den <= i32::MAX as i64 && tb.num <= 1 << 20 {
            (tb.den as i32, tb.num, true)
        } else {
            (1_000_000, 1, false)
        };
        let delay_known = !settings.reorder;
        let wish = RateWish::new(&cfg.options, settings.bit_rate);
        Ok(Box::new(VtEncoder {
            settings,
            session,
            params,
            time_base: tb,
            input_format,
            global_header: cfg.global_header,
            header_sets,
            sets: ParamSets::default(),
            inband_fallback: false,
            next_seq: 1,
            wish,
            forced: ForcedKeys::parse(&cfg.options, kind.name())?,
            dts_queue: VecDeque::new(),
            first_pts: None,
            last_pts: None,
            frame_duration,
            delay: 0,
            delay_known,
            held: VecDeque::new(),
            submitted: 0,
            emitted: 0,
            last_dts: None,
            flushed: false,
            cm_scale,
            cm_mul,
            exact_cm,
        }))
    }

    #[allow(dead_code)]
    pub(crate) fn is_hardware(&self) -> bool {
        self.session.is_hardware()
    }

    fn cm_time(&self, t: i64) -> CMTime {
        if self.exact_cm {
            CMTime::new(t.saturating_mul(self.cm_mul), self.cm_scale)
        } else {
            CMTime::new(rescale(t, self.time_base, Rational::MICROS), self.cm_scale)
        }
    }

    fn compatible(&self, f: PixelFormat) -> bool {
        use PixelFormat::*;
        f == self.input_format
            || matches!(
                (f, self.input_format),
                (Nv12, Yuv420p) | (Yuv420p, Nv12) | (P010le, Yuv420p10le) | (Yuv420p10le, P010le)
            )
    }

    fn finish_packet(&mut self, e: Encoded) -> Result<Packet> {
        let dur = if e.duration > 0 { e.duration } else { self.frame_duration.max(1) };
        // n-th packet <- n-th smallest pts, `delay` frames late.
        let k = self.emitted;
        self.emitted += 1;
        let mut dts = if self.delay == 0 {
            self.dts_queue.pop_front();
            e.pts
        } else if k < self.delay {
            // Nothing is popped before the first `delay` packets are out, so the queue still
            // starts with the first frame: shift by the real distance of the frames (the
            // input may have a variable frame rate).
            let first = self.first_pts.unwrap_or(e.pts);
            let at = |i: i64| usize::try_from(i).ok().and_then(|i| self.dts_queue.get(i)).copied();
            match (at(k), at(self.delay)) {
                (Some(p), Some(q)) => p - (q - first),
                _ => first - (self.delay - k) * self.frame_duration.max(1),
            }
        } else {
            self.dts_queue.pop_front().unwrap_or(e.pts)
        };
        if dts > e.pts {
            dts = e.pts;
        }
        if let Some(last) = self.last_dts {
            if dts <= last {
                dts = last + 1;
            }
        }
        self.last_dts = Some(dts);

        let mut data = e.data;
        if self.settings.kind.nal().is_some() {
            if let Some(sets) = e.sets {
                if let Some(h) = &self.header_sets {
                    if *h != sets {
                        self.inband_fallback = true;
                    }
                }
                self.sets = sets;
            }
            // Validate the length-prefixed layout before trusting it.
            let mut i = 0;
            while i + 4 <= data.len() {
                let len = u32::from_be_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]) as usize;
                if len == 0 || i + 4 + len > data.len() {
                    return Err(Error::invalid(format!("{}: malformed encoder output", self.settings.kind.name())));
                }
                if !self.global_header {
                    data[i..i + 4].copy_from_slice(&[0, 0, 0, 1]);
                }
                i += 4 + len;
            }
            if i != data.len() {
                return Err(Error::invalid(format!("{}: malformed encoder output", self.settings.kind.name())));
            }
            if e.key {
                let prefix = if !self.global_header {
                    self.sets.to_annexb()
                } else if self.inband_fallback {
                    self.sets.to_length_prefixed()
                } else {
                    Vec::new()
                };
                if !prefix.is_empty() {
                    let mut joined = Vec::with_capacity(prefix.len() + data.len());
                    joined.extend_from_slice(&prefix);
                    joined.extend_from_slice(&data);
                    data = joined;
                }
            }
        }
        let mut p = Packet::new(0, data);
        p.pts = Some(e.pts);
        p.dts = Some(dts);
        p.duration = dur;
        p.time_base = self.time_base;
        p.key = e.key;
        Ok(p)
    }
}

/// Packets inspected to measure the reorder delay before the first one is released.
const DELAY_PROBE_PACKETS: usize = 16;

impl Encoder for VtEncoder {
    fn params(&self) -> &CodecParameters {
        &self.params
    }

    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        let Frame::Video(f) = frame else {
            return Err(Error::arg(format!("{}: expected a video frame", self.settings.kind.name())));
        };
        if f.width != self.settings.width || f.height != self.settings.height {
            return Err(Error::arg(format!(
                "{}: frame size {}x{} does not match the encoder ({}x{})",
                self.settings.kind.name(),
                f.width,
                f.height,
                self.settings.width,
                self.settings.height
            )));
        }
        if !self.compatible(f.format) {
            return Err(Error::arg(format!(
                "{}: frame pixel format {} does not match the encoder ({})",
                self.settings.kind.name(),
                f.format,
                self.input_format
            )));
        }
        if let Some(e) = self.session.shared.lock().error.take() {
            return Err(cf::os_error(e, &format!("{}: encoding", self.settings.kind.name())));
        }
        self.flushed = false;
        let mut pts = match f.pts {
            Some(p) => rescale(p, f.time_base, self.time_base),
            None => self.last_pts.map_or(0, |l| l + self.frame_duration.max(1)),
        };
        if let Some(last) = self.last_pts {
            if pts <= last {
                // VideoToolbox requires strictly increasing presentation times.
                pts = last + 1;
            }
            if self.frame_duration == 0 || self.settings.frame_rate.num == 0 {
                self.frame_duration = pts - last;
            }
        }
        let duration = if f.duration > 0 { rescale(f.duration, f.time_base, self.time_base) } else { 0 };
        self.last_pts = Some(pts);
        self.first_pts.get_or_insert(pts);

        let image = self.session.pixel_buffer(&self.settings)?;
        upload(f, &image)?;
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1).max(1);
        self.session.shared.lock().pending.insert(seq, Pending { pts, duration, index: self.submitted });
        self.submitted += 1;
        self.dts_queue.push_back(pts);
        let cm_dur = if duration > 0 {
            self.cm_time(duration)
        } else if self.frame_duration > 0 {
            self.cm_time(self.frame_duration)
        } else {
            CMTime::INVALID
        };
        if let Some(part) = self.wish.changed() {
            self.session.set_rate(&self.settings, part);
        }
        let key = self.forced.wants_key(pts, self.time_base);
        let st = self.session.encode(&image, self.cm_time(pts), cm_dur, seq, key);
        if st != 0 {
            self.session.shared.lock().pending.remove(&seq);
            self.dts_queue.pop_back();
            self.submitted -= 1;
            return Err(cf::os_error(st, &format!("{}: VTCompressionSessionEncodeFrame", self.settings.kind.name())));
        }
        Ok(())
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        let shared = self.session.shared.clone();
        let mut st = shared.lock();
        loop {
            if !self.delay_known {
                // Measure the reorder delay on the first packets before releasing any.
                self.held.extend(st.out.drain(..));
                let done = self.flushed && st.pending.is_empty();
                if self.held.len() >= DELAY_PROBE_PACKETS || (done && !self.held.is_empty()) {
                    self.delay =
                        self.held.iter().enumerate().map(|(k, e)| k as i64 - e.index).max().unwrap_or(0).clamp(0, 16);
                    self.delay_known = true;
                }
            }
            if self.delay_known {
                if let Some(e) = self.held.pop_front().or_else(|| st.out.pop_front()) {
                    drop(st);
                    return self.finish_packet(e);
                }
            }
            if let Some(e) = st.error.take() {
                return Err(cf::os_error(e, &format!("{}: encoding", self.settings.kind.name())));
            }
            if !self.flushed {
                return Err(Error::Again);
            }
            if st.pending.is_empty() {
                return Err(Error::Eof);
            }
            let pending = st.pending.len();
            let (guard, timeout) = shared.cond.wait_timeout(st, STALL_TIMEOUT).unwrap_or_else(|e| e.into_inner());
            st = guard;
            if timeout.timed_out() && st.pending.len() == pending && st.out.is_empty() {
                st.pending.clear();
                return Err(Error::invalid(format!("{}: VideoToolbox stopped responding", self.settings.kind.name())));
            }
        }
    }

    fn flush(&mut self) -> Result<()> {
        let st = self.session.complete();
        self.flushed = true;
        // Frames the encoder dropped never produce a callback payload; forget them.
        check(st, &format!("{}: VTCompressionSessionCompleteFrames", self.settings.kind.name()))
    }
}

pub(crate) fn make_h264(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    VtEncoder::new(EncKind::H264, cfg)
}
pub(crate) fn make_hevc(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    VtEncoder::new(EncKind::Hevc, cfg)
}
pub(crate) fn make_prores(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    VtEncoder::new(EncKind::ProRes, cfg)
}
