//! VideoToolbox hardware decoders (`VTDecompressionSession`): H.264, HEVC, ProRes, AV1, VP9.
//!
//! Packets are submitted asynchronously; the VideoToolbox callback copies the decoded
//! `CVPixelBuffer` into a [`VideoFrame`] on VideoToolbox's own thread and hands it over
//! through a mutex / condvar protected queue. VideoToolbox emits frames in *decode*
//! order, so a small pts-ordered reorder queue restores presentation order.
use crate::bitstream::{self, Nal, ParamSets};
use crate::cf::{self, check, Cf, Dict, LockedPixelBuffer};
use crate::ffi::*;
use crate::pixels;
use fffmpeg_core::h26x::unescape_rbsp;
use fffmpeg_core::{
    CodecParameters, ColorInfo, ColorRange, Decoder, Error, Frame, Hdr, Options, Packet, PictureType, PixelFormat,
    Rational, Result, VideoFrame,
};
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Duration;

/// Frames that may be in flight beyond the reorder depth before `receive_frame` blocks.
const PIPELINE_SLACK: usize = 6;
/// Upper bound of the reorder queue.
const MAX_REORDER: usize = 16;
/// Give up when VideoToolbox does not answer for this long.
const STALL_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    H264,
    Hevc,
    ProRes,
    Av1,
    Vp9,
}

impl Kind {
    fn nal(self) -> Option<Nal> {
        match self {
            Kind::H264 => Some(Nal::H264),
            Kind::Hevc => Some(Nal::Hevc),
            _ => None,
        }
    }
    fn name(self) -> &'static str {
        match self {
            Kind::H264 => "h264_videotoolbox",
            Kind::Hevc => "hevc_videotoolbox",
            Kind::ProRes => "prores_videotoolbox",
            Kind::Av1 => "av1_videotoolbox",
            Kind::Vp9 => "vp9_videotoolbox",
        }
    }
}

/// Does this machine decode `codec` in hardware?
pub(crate) fn hardware_decode_supported(codec: u32) -> bool {
    // SAFETY: plain query functions taking a FourCC.
    unsafe {
        if codec == kCMVideoCodecType_VP9 || codec == kCMVideoCodecType_AV1 {
            VTRegisterSupplementalVideoDecoderIfAvailable(codec);
        }
        VTIsHardwareDecodeSupported(codec) != 0
    }
}

/// Per submitted packet bookkeeping, looked up by the callback through its sequence number.
/// The IDR pictures up to this one, and its time: whatever its time, a picture behind an IDR picture is
/// shown after all in front of it (the times of joined files may overlap).
type Order = (u64, i64);

struct Meta {
    pts: Option<i64>,
    duration: i64,
    time_base: Rational,
    key: bool,
    order: Order,
    color: ColorInfo,
    hdr: Option<Arc<Hdr>>,
    sar: Rational,
}

struct Ready {
    order: Order,
    seq: usize,
    frame: VideoFrame,
}

#[derive(Default)]
struct State {
    pending: HashMap<usize, Meta>,
    ready: Vec<Ready>,
    decoded: u64,
    errors: u64,
    last_error: OSStatus,
}

struct Shared {
    state: Mutex<State>,
    cond: Condvar,
    /// Emit semi-planar frames (NV12 / P010) instead of planar ones.
    semi_planar: bool,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Copy a decoded pixel buffer into a `VideoFrame`.
fn copy_out(image: &Cf, semi_planar: bool) -> Result<VideoFrame> {
    let lock = LockedPixelBuffer::lock(image, true)?;
    let (w, h) = (lock.width(), lock.height());
    // (16-bit samples, log2 chroma width, log2 chroma height, full range)
    let (wide, lcw, lch, full) = match lock.pixel_format() {
        PF_420V => (false, 1, 1, false),
        PF_420F => (false, 1, 1, true),
        PF_422V => (false, 1, 0, false),
        PF_422F => (false, 1, 0, true),
        PF_444V => (false, 0, 0, false),
        PF_444F => (false, 0, 0, true),
        PF_X420 => (true, 1, 1, false),
        PF_XF20 => (true, 1, 1, true),
        PF_X422 => (true, 1, 0, false),
        PF_XF22 => (true, 1, 0, true),
        PF_X444 => (true, 0, 0, false),
        PF_XF44 => (true, 0, 0, true),
        other => {
            return Err(Error::unsupported(format!(
                "unexpected VideoToolbox pixel format '{}'",
                String::from_utf8_lossy(&other.to_be_bytes())
            )))
        }
    };
    let (p0, p1) = match (lock.plane(0), lock.plane(1)) {
        (Some(a), Some(b)) => (a, b),
        _ => return Err(Error::invalid("decoded pixel buffer has no CPU-readable planes")),
    };
    let cw = (w + (1 << lcw) - 1) >> lcw;
    let ch = (h + (1 << lch) - 1) >> lch;
    let bps = if wide { 2 } else { 1 };
    if w == 0 || h == 0 || p0.height < h || p1.height < ch {
        return Err(Error::invalid("decoded pixel buffer smaller than its picture"));
    }
    let y_src = lock.plane_bytes(&cf::PlaneRef { height: h, ..p0 }, w * bps)?;
    let c_src = lock.plane_bytes(&cf::PlaneRef { height: ch, ..p1 }, cw * 2 * bps)?;

    let nv = semi_planar && lcw == 1 && lch == 1;
    let format = match (nv, wide, lcw, lch) {
        (true, false, ..) => PixelFormat::Nv12,
        (true, true, ..) => PixelFormat::P010le,
        (false, false, 1, 1) => PixelFormat::Yuv420p,
        (false, false, 1, 0) => PixelFormat::Yuv422p,
        (false, false, ..) => PixelFormat::Yuv444p,
        (false, true, 1, 1) => PixelFormat::Yuv420p10le,
        (false, true, 1, 0) => PixelFormat::Yuv422p10le,
        (false, true, ..) => PixelFormat::Yuv444p10le,
    };
    let mut f = VideoFrame::new(format, w, h);
    if nv {
        let (ys, cs) = (f.planes[0].stride, f.planes[1].stride);
        pixels::copy_rows(y_src, p0.stride, &mut f.planes[0].data, ys, w * bps, h);
        pixels::copy_rows(c_src, p1.stride, &mut f.planes[1].data, cs, cw * 2 * bps, ch);
    } else {
        let (y, rest) = f.planes.split_at_mut(1);
        let (u, v) = rest.split_at_mut(1);
        if wide {
            pixels::shift_rows16(y_src, p0.stride, &mut y[0].data, w * 2, w, h, 6);
            pixels::deinterleave16(c_src, p1.stride, &mut u[0].data, &mut v[0].data, cw, ch, 6);
        } else {
            pixels::copy_rows(y_src, p0.stride, &mut y[0].data, w, w, h);
            pixels::deinterleave8(c_src, p1.stride, &mut u[0].data, &mut v[0].data, cw, ch);
        }
    }
    f.color.range = if full { ColorRange::Full } else { ColorRange::Limited };
    Ok(f)
}

extern "C" fn decode_callback(
    refcon: *mut c_void,
    frame_refcon: *mut c_void,
    status: OSStatus,
    _flags: u32,
    image: CVPixelBufferRef,
    _pts: CMTime,
    _duration: CMTime,
) {
    // Never unwind into VideoToolbox.
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        if refcon.is_null() {
            return;
        }
        // SAFETY: `refcon` is `Arc::as_ptr` of the `Shared` kept alive by the `Session`
        // that owns the VT session; the session is invalidated before that Arc is dropped.
        let shared = unsafe { &*(refcon as *const Shared) };
        let seq = frame_refcon as usize;
        // Convert outside the lock: this is the expensive part and runs on VT's thread.
        let converted =
            if status == 0 { Cf::retain(image).map(|img| copy_out(&img, shared.semi_planar)) } else { None };
        let mut st = shared.lock();
        if let Some(meta) = st.pending.remove(&seq) {
            match converted {
                Some(Ok(mut frame)) => {
                    frame.pts = meta.pts;
                    frame.duration = meta.duration;
                    frame.time_base = meta.time_base;
                    frame.key = meta.key;
                    frame.pict_type = if meta.key { PictureType::I } else { PictureType::Unknown };
                    frame.sar = meta.sar;
                    let range = frame.color.range;
                    frame.color = meta.color;
                    frame.color.range = range;
                    frame.hdr = meta.hdr;
                    st.decoded += 1;
                    st.ready.push(Ready { order: meta.order, seq, frame });
                }
                Some(Err(_)) => {
                    st.errors += 1;
                    st.last_error = -1;
                }
                // A NULL image with a zero status is a frame VideoToolbox chose not to
                // show (VP9 hidden frames, dropped frames): not an error.
                None => {
                    if status != 0 {
                        st.errors += 1;
                        st.last_error = status;
                    }
                }
            }
        }
        drop(st);
        shared.cond.notify_all();
    }));
}

/// An open decompression session. Dropping waits for outstanding callbacks, invalidates
/// the session and only then lets go of the callback context.
struct Session {
    session: Cf,
    _shared: Arc<Shared>,
}

impl Session {
    fn new(format: &Cf, pixel_format: u32, shared: &Arc<Shared>, hw: Hardware) -> Result<Session> {
        let mut spec = Dict::new();
        let mut attrs = Dict::new();
        // SAFETY: reading immortal framework constants.
        unsafe {
            spec.set_bool(kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder, hw != Hardware::Software);
            if hw == Hardware::Require {
                spec.set_bool(kVTVideoDecoderSpecification_RequireHardwareAcceleratedVideoDecoder, true);
            }
            attrs.set_i32(kCVPixelBufferPixelFormatTypeKey, pixel_format as i32);
        }
        let record = VTDecompressionOutputCallbackRecord {
            decompressionOutputCallback: decode_callback,
            decompressionOutputRefCon: Arc::as_ptr(shared) as *mut c_void,
        };
        let mut out: VTDecompressionSessionRef = ptr::null_mut();
        // SAFETY: all arguments are valid for the duration of the call; VT copies the
        // callback record. The refcon stays valid because `Session` holds an `Arc<Shared>`.
        let st = unsafe {
            VTDecompressionSessionCreate(ptr::null(), format.as_ptr(), spec.as_ptr(), attrs.as_ptr(), &record, &mut out)
        };
        if st != 0 && hw == Hardware::Require {
            return Err(Error::unsupported(format!(
                "VideoToolbox has no hardware decoder for this stream (OSStatus {st}); use a software decoder or the option allow_sw=1"
            )));
        }
        check(st, "VTDecompressionSessionCreate")?;
        let session =
            Cf::from_owned(out).ok_or_else(|| Error::invalid("VTDecompressionSessionCreate returned no session"))?;
        // SAFETY: valid session; best-effort property (ignored when unsupported).
        unsafe { VTSessionSetProperty(session.as_mut_ptr(), kVTDecompressionPropertyKey_RealTime, cf::boolean(false)) };
        Ok(Session { session, _shared: shared.clone() })
    }
    fn wait(&self) {
        // SAFETY: valid session.
        unsafe {
            VTDecompressionSessionFinishDelayedFrames(self.session.as_mut_ptr());
            VTDecompressionSessionWaitForAsynchronousFrames(self.session.as_mut_ptr());
        }
    }
    fn accepts(&self, format: &Cf) -> bool {
        // SAFETY: valid session and format description.
        unsafe { VTDecompressionSessionCanAcceptFormatDescription(self.session.as_mut_ptr(), format.as_ptr()) != 0 }
    }
    fn is_hardware(&self) -> bool {
        let mut v: CFTypeRef = ptr::null();
        // SAFETY: valid session; Copy rule, so the result is wrapped and released.
        let st = unsafe {
            VTSessionCopyProperty(
                self.session.as_mut_ptr(),
                kVTDecompressionPropertyKey_UsingHardwareAcceleratedVideoDecoder,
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
        self.wait();
        // SAFETY: valid session; after invalidation no further callbacks are delivered.
        unsafe { VTDecompressionSessionInvalidate(self.session.as_mut_ptr()) };
    }
}

/// Which VideoToolbox decoder implementation to ask for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Hardware {
    /// Hardware when available, Apple's software decoder otherwise.
    Prefer,
    Require,
    Software,
}

pub(crate) struct VtDecoder {
    kind: Kind,
    shared: Arc<Shared>,
    session: Option<Session>,
    format: Option<Cf>,
    /// Requested CoreVideo pixel format of the current session.
    pixel_format: u32,
    sets: ParamSets,
    /// `Some(n)`: packets are length prefixed with `n` bytes; `None`: Annex B.
    nal_length_size: Option<usize>,
    params: CodecParameters,
    color: ColorInfo,
    /// What the messages between the pictures say of the screen and the light.
    hdr: Option<Arc<Hdr>>,
    hardware: Hardware,
    /// Hardware choice of the open session (interlaced H.264 is forced to software).
    session_hw: Hardware,
    depth: usize,
    fixed_depth: Option<usize>,
    next_seq: usize,
    waiting_for_key: bool,
    flushed: bool,
    last_order: Option<i64>,
    last_emitted: Option<Order>,
    idr_count: u64,
}

fn biplanar_format(chroma_format_idc: u32, bit_depth: u32, full: bool) -> Result<u32> {
    Ok(match (chroma_format_idc, bit_depth, full) {
        (0 | 1, 8, false) => PF_420V,
        (0 | 1, 8, true) => PF_420F,
        (2, 8, false) => PF_422V,
        (2, 8, true) => PF_422F,
        (3, 8, false) => PF_444V,
        (3, 8, true) => PF_444F,
        (0 | 1, 9..=16, false) => PF_X420,
        (0 | 1, 9..=16, true) => PF_XF20,
        (2, 9..=16, false) => PF_X422,
        (2, 9..=16, true) => PF_XF22,
        (3, 9..=16, false) => PF_X444,
        (3, 9..=16, true) => PF_XF44,
        _ => return Err(Error::unsupported("unsupported chroma format / bit depth")),
    })
}

impl VtDecoder {
    pub(crate) fn new(kind: Kind, params: &CodecParameters, opts: &Options) -> Result<Box<dyn Decoder>> {
        let semi_planar = match opts.get("output_format") {
            None | Some("yuv420p") | Some("planar") => false,
            Some("nv12") | Some("p010le") | Some("p010") | Some("semi_planar") => true,
            Some(other) => {
                return Err(Error::arg(format!("{}: unknown output_format '{other}' (nv12|yuv420p)", kind.name())))
            }
        };
        let fixed_depth = opts.get_parsed::<usize>("reorder_depth")?.map(|d| d.min(MAX_REORDER));
        // Only real hardware decoding is bit-exact and fast: Apple's software fallback is
        // slower than a native decoder and not conformant for interlaced H.264, so it is
        // opt-in (`allow_sw=1`), except for ProRes where it is the reference decoder.
        let hardware = if opts.get_bool("require_sw", false) {
            Hardware::Software
        } else if opts.get_bool("allow_sw", kind == Kind::ProRes) && !opts.get_bool("require_hw", false) {
            Hardware::Prefer
        } else {
            Hardware::Require
        };
        if matches!(kind, Kind::Vp9 | Kind::Av1) {
            let hw = hardware_decode_supported(if kind == Kind::Vp9 {
                kCMVideoCodecType_VP9
            } else {
                kCMVideoCodecType_AV1
            });
            if !hw && hardware == Hardware::Require {
                return Err(Error::Unsupported(format!("{}: no hardware decoder on this machine", kind.name())));
            }
        }
        let shared = Arc::new(Shared { state: Mutex::new(State::default()), cond: Condvar::new(), semi_planar });
        let mut dec = VtDecoder {
            kind,
            shared,
            session: None,
            format: None,
            pixel_format: 0,
            sets: ParamSets::default(),
            nal_length_size: None,
            params: params.clone(),
            color: params.color,
            hdr: None,
            hardware,
            session_hw: hardware,
            depth: fixed_depth.unwrap_or(0),
            fixed_depth,
            next_seq: 1,
            waiting_for_key: true,
            flushed: false,
            last_order: None,
            last_emitted: None,
            idr_count: 0,
        };
        // Open the session right away when the extradata allows it, so that an
        // unsupported stream is reported at construction time.
        match kind {
            Kind::H264 | Kind::Hevc => {
                let (sets, ls) = ParamSets::from_extradata(kind.nal().unwrap(), &params.extradata)?;
                dec.sets = sets;
                dec.nal_length_size = ls;
                if dec.sets.is_complete(kind.nal().unwrap()) {
                    dec.configure_nal()?;
                }
            }
            Kind::Av1 => {
                if params.extradata.len() >= 4 && params.extradata[0] == 0x81 {
                    let seq = bitstream::av1_seq_from_av1c(&params.extradata);
                    let (w, h) = match (&seq, params.width, params.height) {
                        (_, w, h) if w > 0 && h > 0 => (w, h),
                        (Some(s), ..) => (s.width, s.height),
                        _ => (0, 0),
                    };
                    if w > 0 && h > 0 {
                        // Without a sequence header in the record the profile byte tells the depth.
                        let hi = params.extradata[2] & 0x40 != 0;
                        let (sx, sy) = (params.extradata[2] & 8 != 0, params.extradata[2] & 4 != 0);
                        let full = seq.as_ref().is_some_and(|s| s.full_range);
                        let av1c = params.extradata.clone();
                        dec.configure_atom(
                            kCMVideoCodecType_AV1,
                            w,
                            h,
                            Some(("av1C", &av1c)),
                            chroma_idc(sx, sy),
                            if hi { 10 } else { 8 },
                            full,
                        )?;
                    }
                }
            }
            Kind::ProRes | Kind::Vp9 => {}
        }
        Ok(Box::new(dec))
    }

    fn open_session(&mut self, format: Cf, pixel_format: u32, hw: Hardware) -> Result<()> {
        let reuse = self.pixel_format == pixel_format
            && self.session_hw == hw
            && self.session.as_ref().is_some_and(|s| s.accepts(&format));
        if let Some(s) = &self.session {
            // Frames of the old configuration must all be delivered first.
            s.wait();
        }
        if !reuse {
            self.session = None;
            self.session = Some(Session::new(&format, pixel_format, &self.shared, hw)?);
            self.session_hw = hw;
        }
        let c = cf::color::from_format(format.as_ptr());
        // Bitstream signalling wins; container information fills the gaps.
        let mut color = self.params.color;
        if c.range != ColorRange::Unspecified {
            color.range = c.range;
        }
        if c.matrix != fffmpeg_core::ColorMatrix::Unspecified {
            color.matrix = c.matrix;
        }
        if c.primaries != 2 {
            color.primaries = c.primaries;
        }
        if c.transfer != 2 {
            color.transfer = c.transfer;
        }
        self.color = color;
        self.format = Some(format);
        self.pixel_format = pixel_format;
        Ok(())
    }

    /// (Re)build format description and session from the current H.264 / HEVC parameter sets.
    fn configure_nal(&mut self) -> Result<()> {
        let codec = self.kind.nal().unwrap();
        let (chroma, depth, reorder, sps_full) = match codec {
            Nal::H264 => {
                let sps =
                    self.sets.sets.iter().find(|s| codec.unit_type(s) == 7).ok_or_else(|| Error::invalid("no SPS"))?;
                let s = bitstream::parse_h264_sps(sps)?;
                (s.chroma_format_idc, s.bit_depth, s.reorder_depth(), s.full_range)
            }
            Nal::Hevc => {
                let sps =
                    self.sets.sets.iter().find(|s| codec.unit_type(s) == 33).ok_or_else(|| Error::invalid("no SPS"))?;
                let s = bitstream::parse_hevc_sps(sps)?;
                // (it gives pictures with planes of chroma, which are `gray` in ffmpeg and our decoder)
                if s.chroma_format_idc == 0 {
                    return Err(Error::unsupported("hevc_videotoolbox: pictures without chroma"));
                }
                // (and takes the planes of RGB for YUV)
                let whole = fffmpeg_hevc::ps::Sps::parse(&fffmpeg_core::h26x::unescape_rbsp(&sps[2..]));
                if whole.is_ok_and(|s| s.is_rgb()) {
                    return Err(Error::unsupported("hevc_videotoolbox: RGB"));
                }
                (s.chroma_format_idc, s.bit_depth_luma, (s.max_num_reorder as usize).min(MAX_REORDER), None)
            }
        };
        let format = cf::format_from_parameter_sets(&self.sets.sets, codec == Nal::Hevc)?;
        let c = cf::color::from_format(format.as_ptr());
        let full = match c.range {
            ColorRange::Full => true,
            ColorRange::Limited => false,
            ColorRange::Unspecified => sps_full.unwrap_or(self.params.color.range == ColorRange::Full),
        };
        let pf = biplanar_format(chroma, depth, full)?;
        self.open_session(format, pf, self.hardware)?;
        if self.fixed_depth.is_none() {
            // Never shrink mid-stream: frames of the previous sequence may still be queued.
            self.depth = self.depth.max(reorder);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn configure_atom(
        &mut self,
        codec: u32,
        w: usize,
        h: usize,
        atom: Option<(&str, &[u8])>,
        chroma: u32,
        depth: u32,
        full: bool,
    ) -> Result<()> {
        if w == 0 || h == 0 || w > 65536 || h > 65536 {
            return Err(Error::invalid("invalid picture size"));
        }
        let format = cf::format_with_atom(codec, w, h, atom)?;
        let pf = biplanar_format(chroma, depth, full)?;
        self.open_session(format, pf, self.hardware)
    }

    /// Turn one packet into the sample payload VideoToolbox expects. `Ok(None)`: nothing
    /// to decode (parameter sets only, or still waiting for a random access point).
    fn prepare(&mut self, packet: &Packet) -> Result<Option<(Cf, bool)>> {
        let data = &packet.data[..];
        match self.kind {
            Kind::H264 | Kind::Hevc => {
                let codec = self.kind.nal().unwrap();
                let nals = bitstream::packet_nals(data, self.nal_length_size)?;
                let mut changed = false;
                let mut has_sets = false;
                let mut key = false;
                let mut idr = false;
                let mut total = 0usize;
                for nal in &nals {
                    let t = codec.unit_type(nal);
                    idr |= if codec == Nal::Hevc { t == 19 || t == 20 } else { t == 5 };
                    if codec.is_parameter_set(t) {
                        has_sets = true;
                        changed |= self.sets.insert(codec, nal);
                    } else if codec.is_vcl(t) {
                        key |= codec.is_keyframe_type(t);
                        total += 4 + nal.len();
                    } else if let Some(from) = codec.messages(t) {
                        let mut hdr = self.hdr.as_deref().copied().unwrap_or_default();
                        hdr.messages(&unescape_rbsp(&nal[from.min(nal.len())..]));
                        if hdr != Hdr::default() && self.hdr.as_deref() != Some(&hdr) {
                            self.hdr = Some(Arc::new(hdr));
                        }
                    }
                }
                if (changed || self.format.is_none()) && self.sets.is_complete(codec) {
                    if let Err(e) = self.configure_nal() {
                        // Sets of several encoders side by side are refused when they differ in the profile
                        // or the size of the coding tree blocks: go on with those of this packet.
                        let mut own = ParamSets::default();
                        nals.iter().filter(|n| codec.is_parameter_set(codec.unit_type(n))).for_each(|n| {
                            own.insert(codec, n);
                        });
                        if !own.is_complete(codec) || own.sets == self.sets.sets {
                            return Err(e);
                        }
                        self.sets = own;
                        self.configure_nal()?;
                    }
                }
                if total == 0 || self.format.is_none() {
                    return Ok(None);
                }
                if self.waiting_for_key && !(key || packet.key || has_sets) {
                    return Ok(None);
                }
                self.idr_count += idr as u64;
                let bb = cf::block_buffer(total, |out| {
                    let mut o = 0;
                    for nal in nals.iter().filter(|n| codec.is_vcl(codec.unit_type(n))) {
                        out[o..o + 4].copy_from_slice(&(nal.len() as u32).to_be_bytes());
                        out[o + 4..o + 4 + nal.len()].copy_from_slice(nal);
                        o += 4 + nal.len();
                    }
                })?;
                Ok(Some((bb, key || (self.waiting_for_key && packet.key))))
            }
            Kind::ProRes => {
                let (chroma, w, h, _alpha) = bitstream::parse_prores_frame(data)?;
                if self.format.is_none() {
                    // The container FourCC names the exact flavour; fall back on the
                    // chroma format found in the frame header.
                    let tag = u32::from_be_bytes(self.params.codec_tag.to_le_bytes());
                    let codec = match &tag.to_be_bytes() {
                        b"apco" | b"apcs" | b"apcn" | b"apch" | b"ap4h" | b"ap4x" => tag,
                        _ if chroma == 3 => kCMVideoCodecType_AppleProRes4444,
                        _ => kCMVideoCodecType_AppleProRes422,
                    };
                    let full = self.params.color.range == ColorRange::Full;
                    self.configure_atom(codec, w, h, None, if chroma == 3 { 3 } else { 2 }, 10, full)?;
                }
                let bb = cf::block_buffer(data.len(), |out| out.copy_from_slice(data))?;
                Ok(Some((bb, true)))
            }
            Kind::Av1 => {
                let obus = bitstream::av1_obus(data);
                if obus.is_empty() {
                    return Ok(None);
                }
                let has_seq = obus.iter().any(|o| o.0 == 1);
                if self.format.is_none() {
                    let Some((av1c, seq)) = bitstream::av1c_from_packet(data) else { return Ok(None) };
                    self.configure_atom(
                        kCMVideoCodecType_AV1,
                        seq.width,
                        seq.height,
                        Some(("av1C", &av1c)),
                        chroma_idc(seq.subsampling_x, seq.subsampling_y),
                        seq.bit_depth as u32,
                        seq.full_range,
                    )?;
                }
                if self.waiting_for_key && !(packet.key || has_seq) {
                    return Ok(None);
                }
                // Samples carry no temporal delimiters (ISOBMFF form).
                let total: usize = obus.iter().filter(|o| o.0 != 2).map(|o| o.1.len()).sum();
                if total == 0 {
                    return Ok(None);
                }
                let bb = cf::block_buffer(total, |out| {
                    let mut o = 0;
                    for (_, whole, _) in obus.iter().filter(|o| o.0 != 2) {
                        out[o..o + whole.len()].copy_from_slice(whole);
                        o += whole.len();
                    }
                })?;
                Ok(Some((bb, packet.key || has_seq)))
            }
            Kind::Vp9 => {
                let hdr = bitstream::parse_vp9_header(data)?;
                if hdr.keyframe && self.format.is_none() {
                    let vpcc = bitstream::build_vpcc(&hdr, 0);
                    let chroma = chroma_idc(hdr.subsampling_x, hdr.subsampling_y);
                    self.configure_atom(
                        kCMVideoCodecType_VP9,
                        hdr.width,
                        hdr.height,
                        Some(("vpcC", &vpcc)),
                        chroma,
                        hdr.bit_depth as u32,
                        hdr.full_range,
                    )?;
                }
                if self.format.is_none() || (self.waiting_for_key && !hdr.keyframe) {
                    return Ok(None);
                }
                let bb = cf::block_buffer(data.len(), |out| out.copy_from_slice(data))?;
                Ok(Some((bb, hdr.keyframe)))
            }
        }
    }

    fn pop_ready(&mut self, st: &mut State) -> Frame {
        let i = st.ready.iter().enumerate().min_by_key(|(_, r)| (r.order, r.seq)).map(|(i, _)| i).unwrap();
        let r = st.ready.swap_remove(i);
        if let Some(last) = self.last_emitted {
            // Presentation order violated: the stream reorders deeper than announced.
            if r.order < last && !self.flushed && self.fixed_depth.is_none() && self.depth < MAX_REORDER {
                self.depth += 1;
            }
        }
        self.last_emitted = Some(self.last_emitted.map_or(r.order, |l| l.max(r.order)));
        Frame::Video(r.frame)
    }
}

fn chroma_idc(subsampling_x: bool, subsampling_y: bool) -> u32 {
    match (subsampling_x, subsampling_y) {
        (true, true) => 1,
        (true, false) => 2,
        _ => 3,
    }
}

impl Decoder for VtDecoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        if packet.data.is_empty() {
            return Ok(());
        }
        if self.flushed {
            // Decoding continues after a drain (e.g. concatenated inputs).
            self.flushed = false;
        }
        let Some((block, key)) = self.prepare(packet)? else { return Ok(()) };
        let (Some(session), Some(format)) = (&self.session, &self.format) else { return Ok(()) };
        self.waiting_for_key = false;

        let size = {
            // SAFETY: valid block buffer.
            unsafe { CMBlockBufferGetDataLength(block.as_mut_ptr()) }
        };
        let mut sample: CMSampleBufferRef = ptr::null_mut();
        // SAFETY: valid block buffer / format; one sample with one size entry and no
        // timing (timestamps travel through our own bookkeeping).
        let st = unsafe {
            CMSampleBufferCreateReady(
                ptr::null(),
                block.as_mut_ptr(),
                format.as_ptr(),
                1,
                0,
                ptr::null(),
                1,
                &size,
                &mut sample,
            )
        };
        check(st, "CMSampleBufferCreateReady")?;
        let sample = Cf::from_owned(sample).ok_or_else(|| Error::invalid("no sample buffer"))?;

        let order = match packet.pts.or(packet.dts) {
            Some(t) => t,
            None => self.last_order.map_or(0, |l| l + 1),
        };
        self.last_order = Some(self.last_order.map_or(order, |l| l.max(order)));
        let seq = self.next_seq;
        self.next_seq = self.next_seq.wrapping_add(1).max(1);
        let meta = Meta {
            pts: packet.pts.or(packet.dts),
            duration: packet.duration,
            time_base: packet.time_base,
            key,
            order: (self.idr_count, order),
            color: self.color,
            hdr: self.hdr.clone(),
            sar: self.params.sar,
        };
        self.shared.lock().pending.insert(seq, meta);
        let mut info = 0u32;
        // SAFETY: valid session and sample; the per-frame refcon is a plain integer.
        let st = unsafe {
            VTDecompressionSessionDecodeFrame(
                session.session.as_mut_ptr(),
                sample.as_mut_ptr(),
                kVTDecodeFrame_EnableAsynchronousDecompression,
                seq as *mut c_void,
                &mut info,
            )
        };
        if st != 0 {
            // Whether or not the callback ran for this frame, make sure it is not left pending.
            let mut s = self.shared.lock();
            if s.pending.remove(&seq).is_some() {
                s.errors += 1;
                s.last_error = st;
            }
            drop(s);
            self.shared.cond.notify_all();
            // kVTInvalidSessionErr: the hardware session was torn down (e.g. the GPU was
            // reset); rebuild it on the next keyframe.
            if st == -12903 {
                self.session = None;
                self.format = None;
                self.waiting_for_key = true;
            }
        }
        Ok(())
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        let shared = self.shared.clone();
        let mut st = shared.lock();
        loop {
            let (pending, ready) = (st.pending.len(), st.ready.len());
            if ready > self.depth || (self.flushed && pending == 0 && ready > 0) {
                return Ok(self.pop_ready(&mut st));
            }
            if self.flushed {
                if pending == 0 {
                    if st.decoded == 0 && st.errors > 0 {
                        let e = st.last_error;
                        st.errors = 0;
                        return Err(cf::os_error(e, &format!("{}: decoding", self.kind.name())));
                    }
                    return Err(Error::Eof);
                }
            } else if pending + ready <= self.depth + PIPELINE_SLACK {
                return Err(Error::Again);
            }
            // Frames are in flight: wait for the callback.
            let (guard, timeout) = shared.cond.wait_timeout(st, STALL_TIMEOUT).unwrap_or_else(|e| e.into_inner());
            st = guard;
            if timeout.timed_out() && st.pending.len() == pending && st.ready.len() == ready {
                st.pending.clear();
                return Err(Error::invalid(format!("{}: VideoToolbox stopped responding", self.kind.name())));
            }
        }
    }

    fn flush(&mut self) -> Result<()> {
        if let Some(s) = &self.session {
            s.wait();
        }
        self.flushed = true;
        Ok(())
    }

    fn reset(&mut self) {
        if let Some(s) = &self.session {
            s.wait();
        }
        let mut st = self.shared.lock();
        st.pending.clear();
        st.ready.clear();
        st.errors = 0;
        st.decoded = 0;
        drop(st);
        self.waiting_for_key = true;
        self.flushed = false;
        self.last_order = None;
        self.last_emitted = None;
    }
}

impl VtDecoder {
    /// Is the open session backed by the hardware decoder? (`None` before the first packet.)
    #[allow(dead_code)]
    pub(crate) fn is_hardware(&self) -> Option<bool> {
        self.session.as_ref().map(|s| s.is_hardware())
    }
}

pub(crate) fn make_h264(p: &CodecParameters, o: &Options) -> Result<Box<dyn Decoder>> {
    VtDecoder::new(Kind::H264, p, o)
}
pub(crate) fn make_hevc(p: &CodecParameters, o: &Options) -> Result<Box<dyn Decoder>> {
    VtDecoder::new(Kind::Hevc, p, o)
}
pub(crate) fn make_prores(p: &CodecParameters, o: &Options) -> Result<Box<dyn Decoder>> {
    VtDecoder::new(Kind::ProRes, p, o)
}
pub(crate) fn make_av1(p: &CodecParameters, o: &Options) -> Result<Box<dyn Decoder>> {
    VtDecoder::new(Kind::Av1, p, o)
}
pub(crate) fn make_vp9(p: &CodecParameters, o: &Options) -> Result<Box<dyn Decoder>> {
    VtDecoder::new(Kind::Vp9, p, o)
}
