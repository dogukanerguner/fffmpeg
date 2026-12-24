//! SVT-AV1 encoder bridge: the system `SvtAv1Enc` library behind the FFFmpeg
//! [`Encoder`](fffmpeg_core::Encoder) trait, registered as `libsvtav1`.
//!
//! The library is located by `build.rs` (pkg-config, Homebrew, common prefixes). When
//! it is missing — or is not a supported major version — the crate still builds and
//! [`register`] does nothing.
//!
//! ## Options (same names as ffmpeg's `libsvtav1`)
//!
//! | option | meaning |
//! |---|---|
//! | `preset` | -1 … 13 (higher is faster); unset or -2: the library default (8 in SVT-AV1 4.1), exactly like ffmpeg |
//! | `crf` | constant rate factor, 1–70 (fractions in 0.25 steps); library default 35 |
//! | `qp` | constant quantizer 1–63 (adaptive quantization off, like ffmpeg) |
//! | `bit_rate` (`-b:v`) | target bits/s: VBR, unless `crf` / `qp` is given |
//! | `maxrate` | with `crf`: capped CRF; equal to `-b:v`: CBR |
//! | `g` / `keyint` | keyframe interval in frames (library default: about 5 seconds) |
//! | `threads` | level of parallelism handed to the library (`lp`, 0 = automatic) |
//! | `svtav1-params` | `key=value:key=value` passed to the library verbatim, applied last |
//!
//! Accepted pixel formats: `yuv420p`, `yuv420p10le`.
//!
//! Each packet is one temporal unit in presentation order with `dts == pts`. With
//! `global_header` the sequence header goes into an `av1C` record (extradata) and
//! temporal delimiters are stripped from the packets (the MP4 / Matroska form);
//! otherwise packets are complete temporal units (the IVF / `.obu` form).
use fffmpeg_core::Registry;

#[cfg(have_svtav1)]
mod encoder;
#[cfg(have_svtav1)]
mod ffi;
#[cfg(have_svtav1)]
mod obu;

/// Priority of `libsvtav1` among the AV1 encoders (`librav1e` registers with 0).
pub const PRIORITY: i32 = 10;

/// Was the crate built against an SVT-AV1 library?
pub const fn available() -> bool {
    cfg!(have_svtav1)
}

/// Version of the linked SVT-AV1 library (`None` when the bridge is disabled).
pub fn library_version() -> Option<String> {
    #[cfg(have_svtav1)]
    {
        Some(encoder::library_version())
    }
    #[cfg(not(have_svtav1))]
    {
        None
    }
}

pub fn register(reg: &mut Registry) {
    #[cfg(have_svtav1)]
    reg.add_codec(fffmpeg_core::CodecDesc {
        encoder: Some(encoder::make_encoder),
        pix_fmts: encoder::PIX_FMTS,
        priority: PRIORITY,
        ..fffmpeg_core::CodecDesc::new(
            fffmpeg_core::CodecId::Av1,
            "libsvtav1",
            "SVT-AV1 (Scalable Video Technology for AV1)",
        )
    });
    #[cfg(not(have_svtav1))]
    let _ = reg;
}
