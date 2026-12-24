//! GIF-style palette generation and application: `palettegen` and `paletteuse`.
//!
//! Colours are compared in the OkLab perceptual space (as current ffmpeg does). The
//! nearest-colour search is a bucketed k-d tree fronted by an exact cache over the RGB cube.
use fffmpeg_core::{Error, PixelFormat, Registry, Result, VideoFrame};

mod apply;
mod gen;
mod kdtree;
mod oklab;
#[cfg(test)]
mod tests;

/// Packed 8-bit RGB formats with alpha that both filters accept (rgb32 = `Bgra` first, like ffmpeg).
pub(crate) const RGBA_FMTS: &[PixelFormat] =
    &[PixelFormat::Bgra, PixelFormat::Rgba, PixelFormat::Argb, PixelFormat::Abgr];

/// Byte offsets of (R, G, B, A) in a 4-byte pixel of `fmt`.
pub(crate) fn layout(fmt: PixelFormat) -> Result<(usize, usize, usize, usize)> {
    match fffmpeg_core::pixconv::rgb8_layout(fmt) {
        Some((r, g, b, Some(a), 4)) => Ok((r, g, b, a)),
        _ => Err(Error::invalid(format!("palette filters need a packed RGB format with alpha, got {fmt}"))),
    }
}

/// Validate a packed 4-byte-per-pixel frame so that row slicing cannot panic.
pub(crate) fn check_rgba(f: &VideoFrame) -> Result<()> {
    layout(f.format)?;
    let ok = f.width > 0
        && f.height > 0
        && !f.planes.is_empty()
        && f.planes[0].stride >= f.width * 4
        && f.planes[0].data.len() >= f.planes[0].stride * (f.height - 1) + f.width * 4;
    if ok {
        Ok(())
    } else {
        Err(Error::invalid("malformed RGBA frame on palette filter input"))
    }
}

pub fn register(reg: &mut Registry) {
    crate::common::add(
        reg,
        "palettegen",
        "Find the optimal palette for a given stream.",
        &["max_colors", "reserve_transparent", "transparency_color", "stats_mode"],
        gen::make,
    );
    crate::common::add_sig(
        reg,
        "paletteuse",
        "Use a palette to downsample an input video stream.",
        &["dither", "bayer_scale", "diff_mode", "new", "alpha_threshold"],
        "VV->V",
        apply::make,
    );
}
