//! # fffmpeg-codecs-video
//!
//! Video codec bridges: this crate is FFFmpeg's deliberate exception to "implement it
//! yourself". It adapts established Rust-ecosystem codecs to the FFFmpeg
//! [`Decoder`](fffmpeg_core::Decoder) / [`Encoder`](fffmpeg_core::Encoder) traits so
//! that real-world H.264 and AV1 files work from day one.
//!
//! | registered name | codec | direction | backend | cargo feature |
//! |---|---|---|---|---|
//! | `libopenh264` | `h264` | decode + encode | Cisco OpenH264, compiled from bundled C++ source | `openh264` |
//! | `av1` | `av1` | decode | rav1d (Rust port of dav1d) | `rav1d` |
//! | `librav1e` | `av1` | encode | rav1e | `rav1e` |
//! | `vp8` | `vp8` | decode | vp8-decoder (pure Rust) | `vp8` |
//! | `vp9` | `vp9` | decode | filmcraft-vp9 (pure Rust) | `vp9` |
//! | `webp` | `webp` | decode + encode | image-webp | `webp` |
//!
//! All features are on by default and need nothing but a C/C++ compiler (for
//! OpenH264 and, on aarch64, the NEON assembly of rav1e / rav1d). On x86 the assembly
//! of rav1e / rav1d needs `nasm`: the `asm` feature, on by default in the `fffmpeg` crate.
//!
//! There is no VP8 encoder. VP9 has its own crates, `fffmpeg-vp9` and `fffmpeg-vp9enc`.
#![deny(unsafe_op_in_unsafe_fn)]
#![deny(unsafe_code)]
#[cfg(feature = "asm")]
use fffmpeg_av1_asm as _;
#[cfg(feature = "openh264")]
use fffmpeg_core::PixelFormat;
use fffmpeg_core::Registry;
#[cfg(any(
    feature = "openh264",
    feature = "rav1e",
    feature = "rav1d",
    feature = "webp",
    feature = "vp8",
    feature = "vp9"
))]
use fffmpeg_core::{CodecDesc, CodecId};

#[cfg(feature = "rav1d")]
mod av1_dec;
#[cfg(feature = "rav1e")]
mod av1_enc;
#[cfg(feature = "openh264")]
mod h264_dec;
#[cfg(feature = "openh264")]
mod h264_enc;
#[cfg(any(feature = "openh264", feature = "rav1d"))]
#[cfg_attr(not(feature = "openh264"), allow(dead_code))]
pub mod h264_sps;
#[cfg(any(feature = "rav1e", feature = "rav1d"))]
#[cfg_attr(not(all(feature = "rav1e", feature = "rav1d")), allow(dead_code))]
pub mod obu;
#[cfg(any(
    feature = "openh264",
    feature = "rav1e",
    feature = "rav1d",
    feature = "webp",
    feature = "vp8",
    feature = "vp9"
))]
// Not every helper is needed by every feature subset.
#[cfg_attr(
    not(all(
        feature = "openh264",
        feature = "rav1e",
        feature = "rav1d",
        feature = "webp",
        feature = "vp8",
        feature = "vp9"
    )),
    allow(dead_code)
)]
mod util;
#[cfg(feature = "vp8")]
mod vp8_dec;
#[cfg(feature = "vp9")]
mod vp9_dec;
#[cfg(feature = "webp")]
mod webp;

/// Register everything this crate provides.
#[allow(unused_variables)]
pub fn register(reg: &mut Registry) {
    #[cfg(feature = "openh264")]
    reg.add_codec(CodecDesc {
        decoder: Some(h264_dec::make_decoder),
        encoder: Some(h264_enc::make_encoder),
        pix_fmts: &[PixelFormat::Yuv420p],
        priority: 0,
        ..CodecDesc::new(CodecId::H264, "libopenh264", "OpenH264 H.264 / AVC / MPEG-4 AVC / MPEG-4 part 10")
    });
    #[cfg(feature = "rav1d")]
    reg.add_codec(CodecDesc {
        decoder: Some(av1_dec::make_decoder),
        priority: 0,
        ..CodecDesc::new(CodecId::Av1, "av1", "Alliance for Open Media AV1 (rav1d)")
    });
    #[cfg(feature = "rav1e")]
    reg.add_codec(CodecDesc {
        encoder: Some(av1_enc::make_encoder),
        pix_fmts: av1_enc::PIX_FMTS,
        priority: 0,
        ..CodecDesc::new(CodecId::Av1, "librav1e", "librav1e AV1")
    });
    #[cfg(feature = "vp8")]
    reg.add_codec(CodecDesc {
        decoder: Some(vp8_dec::make_decoder),
        priority: 0,
        ..CodecDesc::new(CodecId::Vp8, "vp8", "On2 VP8")
    });
    #[cfg(feature = "vp9")]
    reg.add_codec(CodecDesc {
        decoder: Some(vp9_dec::make_decoder),
        priority: 0,
        ..CodecDesc::new(CodecId::Vp9, "vp9", "Google VP9")
    });
    #[cfg(feature = "webp")]
    reg.add_codec(CodecDesc {
        decoder: Some(webp::make_decoder),
        encoder: Some(webp::make_encoder),
        pix_fmts: webp::ENC_PIX_FMTS,
        priority: 0,
        ..CodecDesc::new(CodecId::WebP, "webp", "WebP image")
    });
}
