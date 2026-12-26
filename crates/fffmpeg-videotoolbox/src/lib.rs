//! Apple VideoToolbox / AudioToolbox hardware codecs for FFFmpeg.
//!
//! | name | codec | kind | priority |
//! |---|---|---|---|
//! | `h264_videotoolbox` | H.264 | hardware decoder + encoder | 10 |
//! | `hevc_videotoolbox` | HEVC (Main, Main10, 4:2:2 10-bit encode) | hardware decoder + encoder | 10 |
//! | `prores_videotoolbox` | ProRes (proxy, lt, standard, hq, 4444, xq) | decoder + encoder | 10 |
//! | `av1_videotoolbox` | AV1 | hardware decoder, registered only on machines that have one | 10 |
//! | `vp9_videotoolbox` | VP9 | hardware decoder, registered only when available | 10 |
//! | `aac_at` | AAC (LC, HE, HEv2, LD, ELD) | AudioToolbox encoder | 10 |
//! | `aac_at` | AAC (LC, HE, HEv2) | AudioToolbox decoder | 5 |
//! | `alac_at`, `mp3_at` | ALAC, MP3 | AudioToolbox decoders | -1 |
//!
//! Notes that matter to callers:
//!
//! * The video decoders insist on real hardware by default and fail to open with
//!   `Error::Unsupported` otherwise (interlaced or 10-bit H.264, for example): Apple's
//!   software fallback is not bit-exact for such streams. `allow_sw=1` opts in.
//! * Decoder option `output_format` selects planar (`yuv420p`, default) or semi-planar
//!   (`nv12` / `p010le`) output.
//! * The H.264 / HEVC encoders emit Annex B with in-band parameter sets, or — with
//!   `global_header` — length-prefixed samples plus an `avcC` / `hvcC` record that is
//!   available from `params()` right after construction (obtained from a throw-away
//!   session; should the real session ever disagree, the real parameter sets are
//!   additionally sent in-band so the stream stays decodable).
//! * Encoder dts: pts are never shifted; the reorder delay is measured from the first
//!   packets and shows up as negative leading dts.
//!
//! The implementation only exists on Apple platforms; elsewhere [`register`] does nothing.
//!
//! This crate is FFI by nature. All `unsafe` lives in `ffi` (declarations), `cf` (RAII
//! wrappers: every CF/CM/CV/VT object is owned by a `Cf` that releases it on drop) and
//! the session wrappers / C callbacks of the codec modules.
use fffmpeg_core::Registry;

pub mod bitstream;

#[cfg(any(target_os = "macos", target_os = "ios"))]
mod at;
#[cfg(any(target_os = "macos", target_os = "ios"))]
mod cf;
#[cfg(any(target_os = "macos", target_os = "ios"))]
mod ffi;
#[cfg(any(target_os = "macos", target_os = "ios"))]
mod pixels;
#[cfg(any(target_os = "macos", target_os = "ios"))]
mod vtdec;
#[cfg(any(target_os = "macos", target_os = "ios"))]
mod vtenc;

/// Register everything this crate provides.
#[cfg(not(any(target_os = "macos", target_os = "ios")))]
pub fn register(_reg: &mut Registry) {}

/// Register everything this crate provides.
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub fn register(reg: &mut Registry) {
    use fffmpeg_core::{CodecDesc, CodecId, PixelFormat, SampleFormat};

    // ---- video: hardware decoders + encoders
    reg.add_codec(CodecDesc {
        decoder: Some(vtdec::make_h264),
        encoder: Some(vtenc::make_h264),
        pix_fmts: &[PixelFormat::Yuv420p, PixelFormat::Nv12],
        priority: 10,
        ..CodecDesc::new(CodecId::H264, "h264_videotoolbox", "H.264 (VideoToolbox hardware codec)")
    });
    reg.add_codec(CodecDesc {
        decoder: Some(vtdec::make_hevc),
        encoder: Some(vtenc::make_hevc),
        pix_fmts: &[
            PixelFormat::Yuv420p,
            PixelFormat::Nv12,
            PixelFormat::Yuv420p10le,
            PixelFormat::P010le,
            PixelFormat::Yuv422p10le,
        ],
        priority: 10,
        ..CodecDesc::new(CodecId::Hevc, "hevc_videotoolbox", "HEVC (VideoToolbox hardware codec)")
    });
    reg.add_codec(CodecDesc {
        decoder: Some(vtdec::make_prores),
        encoder: Some(vtenc::make_prores),
        pix_fmts: &[PixelFormat::Yuv422p10le, PixelFormat::Yuv444p10le],
        priority: 10,
        ..CodecDesc::new(CodecId::ProRes, "prores_videotoolbox", "Apple ProRes (VideoToolbox codec)")
    });
    // Registered without asking the system: the query costs ~20 ms of every start-up. The
    // decoders decline (`Unsupported`) on machines without the hardware, and the registry's
    // fallback chain then picks the software decoder.
    reg.add_codec(CodecDesc {
        decoder: Some(vtdec::make_av1),
        priority: 10,
        ..CodecDesc::new(CodecId::Av1, "av1_videotoolbox", "AV1 (VideoToolbox hardware decoder)")
    });
    reg.add_codec(CodecDesc {
        decoder: Some(vtdec::make_vp9),
        priority: 10,
        ..CodecDesc::new(CodecId::Vp9, "vp9_videotoolbox", "VP9 (VideoToolbox hardware decoder)")
    });

    // ---- audio
    reg.add_codec(CodecDesc {
        encoder: Some(at::make_aac_encoder),
        sample_fmts: &[SampleFormat::F32, SampleFormat::S16],
        sample_rates: at::AAC_ENCODE_RATES,
        max_channels: 8,
        priority: 10,
        ..CodecDesc::new(CodecId::Aac, "aac_at", "AAC (AudioToolbox encoder)")
    });
    reg.add_codec(CodecDesc {
        decoder: Some(at::make_aac_decoder),
        priority: 5,
        ..CodecDesc::new(CodecId::Aac, "aac_at", "AAC (AudioToolbox decoder)")
    });
    reg.add_codec(CodecDesc {
        decoder: Some(at::make_alac_decoder),
        priority: -1,
        ..CodecDesc::new(CodecId::Alac, "alac_at", "ALAC (AudioToolbox decoder)")
    });
    reg.add_codec(CodecDesc {
        decoder: Some(at::make_mp3_decoder),
        priority: -1,
        ..CodecDesc::new(CodecId::Mp3, "mp3_at", "MP3 (AudioToolbox decoder)")
    });
}
