//! Video colour, effect, restoration, analysis, palette and drawing filters.
//!
//! Every filter uses ffmpeg's name, option names, positional order and defaults.
//! Shared plumbing lives in [`common`] (option parsing, the single-input filter
//! adapter, row-parallel helpers) and [`color`] (colour string parser).
use fffmpeg_core::Registry;

pub mod color;
pub mod common;

#[cfg(feature = "blur")]
pub mod blur;
#[cfg(feature = "colour")]
pub mod colour;
#[cfg(feature = "draw")]
pub mod draw;
#[cfg(feature = "effects")]
pub mod effects;
#[cfg(feature = "fields")]
pub mod fields;
#[cfg(feature = "fields")]
pub mod metrics;
#[cfg(feature = "palette")]
pub mod palette;

pub mod cadence;
mod colorspace;
mod deband;
pub mod delogo;
pub mod detect;
pub mod extra;
mod flash;
mod hqx;
pub mod lut3d;
mod measure;
mod pixelart;
pub mod restore;
pub mod retime;
#[cfg(feature = "draw")]
pub mod subtitles;
pub mod xfade;

#[cfg(test)]
pub(crate) mod testutil;

/// Register everything this crate provides.
pub fn register(reg: &mut Registry) {
    #[cfg(feature = "colour")]
    colour::register(reg);
    #[cfg(feature = "effects")]
    effects::register(reg);
    #[cfg(feature = "blur")]
    blur::register(reg);
    #[cfg(feature = "fields")]
    fields::register(reg);
    #[cfg(feature = "palette")]
    palette::register(reg);
    #[cfg(feature = "draw")]
    draw::register(reg);
    xfade::register(reg);
    cadence::register(reg);
    colorspace::register(reg);
    deband::register(reg);
    flash::register(reg);
    hqx::register(reg);
    pixelart::register(reg);
    delogo::register(reg);
    detect::register(reg);
    measure::register(reg);
    extra::register(reg);
    lut3d::register(reg);
    restore::register(reg);
    retime::register(reg);
    #[cfg(feature = "draw")]
    subtitles::register(reg);
}

#[cfg(all(
    test,
    feature = "colour",
    feature = "effects",
    feature = "blur",
    feature = "fields",
    feature = "palette",
    feature = "draw"
))]
mod tests {
    #[test]
    fn registry_is_complete_and_unique() {
        let reg = crate::testutil::registry();
        let mut names: Vec<&str> = reg.filters.iter().map(|f| f.name).collect();
        let total = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), total, "duplicate filter names registered");
        for must in [
            "eq",
            "hue",
            "negate",
            "lut",
            "lutyuv",
            "lutrgb",
            "curves",
            "colorbalance",
            "colorchannelmixer",
            "colorlevels",
            "colortemperature",
            "colorkey",
            "chromakey",
            "lumakey",
            "colormatrix",
            "fade",
            "vignette",
            "boxblur",
            "gblur",
            "avgblur",
            "unsharp",
            "convolution",
            "edgedetect",
            "sobel",
            "prewitt",
            "hqdn3d",
            "median",
            "noise",
            "yadif",
            "drawbox",
            "drawgrid",
            "drawtext",
            "blackdetect",
            "cropdetect",
            "psnr",
            "ssim",
            "showinfo",
            "palettegen",
            "paletteuse",
        ] {
            assert!(reg.filter(must).is_some(), "filter '{must}' is not registered");
        }
    }
}
