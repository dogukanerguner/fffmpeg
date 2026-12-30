//! Video filters and sources.
use fffmpeg_core::registry::MakeFilterFn;
use fffmpeg_core::{FilterDesc, Registry};

mod charts;
pub mod color;
pub mod geom;
pub mod joint;
pub mod multi;
pub mod resample;
pub mod scale;
pub mod sources;
pub mod timing;
pub mod util;
pub mod zoompan;

#[cfg(test)]
pub(crate) mod testutil;

fn add(
    reg: &mut Registry,
    name: &'static str,
    signature: &'static str,
    positional: &'static [&'static str],
    make: MakeFilterFn,
    description: &'static str,
) {
    reg.add_filter(FilterDesc { name, description, positional, make, signature });
}

/// Register everything this crate provides.
pub fn register(reg: &mut Registry) {
    add(reg, "crop", "V->V", &["w", "h", "x", "y", "keep_aspect", "exact"], geom::make_crop, "Crop the input video.");
    add(reg, "pad", "V->V", &["width", "height", "x", "y", "color"], geom::make_pad, "Pad the input video.");
    add(reg, "hflip", "V->V", &[], geom::make_hflip, "Horizontally flip the input video.");
    add(reg, "vflip", "V->V", &[], geom::make_vflip, "Flip the input video vertically.");
    add(reg, "transpose", "V->V", &["dir", "passthrough"], geom::make_transpose, "Transpose input video.");
    add(reg, "rotate", "V->V", &["angle", "out_w", "out_h", "fillcolor"], geom::make_rotate, "Rotate the input image.");
    add(reg, "setsar", "V->V", &["sar"], geom::make_setsar, "Set the pixel sample aspect ratio.");
    add(reg, "setdar", "V->V", &["dar"], geom::make_setdar, "Set the frame display aspect ratio.");
    add(
        reg,
        "format",
        "V->V",
        &["pix_fmts"],
        geom::make_format,
        "Convert the input video to one of the specified pixel formats.",
    );
    add(
        reg,
        "noformat",
        "V->V",
        &["pix_fmts"],
        geom::make_noformat,
        "Force libavfilter not to use any of the specified pixel formats.",
    );
    add(reg, "null", "V->V", &[], geom::make_null, "Pass the source unchanged to the output.");
    add(reg, "copy", "V->V", &[], geom::make_null, "Copy the input video unchanged to the output.");
    add(reg, "fps", "V->V", &["fps"], timing::make_fps, "Force constant framerate.");
    add(reg, "setpts", "V->V", &["expr"], timing::make_setpts, "Set PTS for the output video frame.");
    add(reg, "settb", "V->V", &["expr"], timing::make_settb, "Set timebase for the video output link.");
    add(
        reg,
        "trim",
        "V->V",
        &["start", "end", "duration"],
        timing::make_trim,
        "Pick one continuous section from the input, drop the rest.",
    );
    add(reg, "select", "V->N", &["expr"], timing::make_select, "Select video frames to pass in output.");
    add(reg, "aselect", "A->N", &["expr"], timing::make_aselect, "Select audio frames to pass in output.");
    add(reg, "framestep", "V->V", &["step"], timing::make_framestep, "Select one frame every N frames.");
    add(reg, "loop", "V->V", &["loop", "size", "start"], timing::make_loop, "Loop video frames.");
    add(reg, "reverse", "V->V", &[], timing::make_reverse, "Reverse a clip.");
    add(reg, "tpad", "V->V", &["start", "stop"], timing::make_tpad, "Temporarily pad video frames.");
    add(
        reg,
        "thumbnail",
        "V->V",
        &["n"],
        timing::make_thumbnail,
        "Select the most representative frame in a given sequence of consecutive frames.",
    );
    add(reg, "split", "V->N", &["outputs"], multi::make_split, "Pass on the input to N video outputs.");
    add(reg, "overlay", "VV->V", &["x", "y"], multi::make_overlay, "Overlay a video source on top of the input.");
    add(reg, "hstack", "N->V", &[], multi::make_hstack, "Stack video inputs horizontally.");
    add(reg, "vstack", "N->V", &[], multi::make_vstack, "Stack video inputs vertically.");
    add(reg, "xstack", "N->V", &[], multi::make_xstack, "Stack video inputs into a custom layout.");
    add(reg, "blend", "VV->V", &[], multi::make_blend, "Blend two video frames into each other.");
    add(
        reg,
        "mix",
        "N->V",
        &["inputs", "weights", "scale", "planes", "duration"],
        joint::make_mix,
        "Mix video inputs.",
    );
    let what = "Compute and apply a lookup table from two video inputs.";
    add(reg, "lut2", "VV->V", &["c0", "c1", "c2", "c3", "d"], joint::make_lut2, what);
    let what = "Displace pixels.";
    add(reg, "displace", "VVV->V", &["edge"], joint::make_displace, what);
    add(reg, "streamselect", "N->N", &["inputs", "map"], joint::make_streamselect, "Select video streams");
    let what = "Generate a frame packed stereoscopic video.";
    add(reg, "framepack", "VV->V", &["format"], joint::make_framepack, what);
    add(reg, "tblend", "V->V", &[], multi::make_tblend, "Blend successive frames.");
    add(reg, "concat", "N->N", &["n", "v", "a"], multi::make_concat, "Concatenate audio and video streams.");
    add(reg, "interleave", "N->V", &["nb_inputs"], multi::make_interleave, "Temporally interleave video inputs.");
    add(
        reg,
        "tile",
        "V->V",
        &["layout", "nb_frames", "margin", "padding"],
        multi::make_tile,
        "Tile several successive frames together.",
    );
    add(
        reg,
        "alphamerge",
        "VV->V",
        &[],
        multi::make_alphamerge,
        "Copy the luma value of the second input into the alpha channel of the first input.",
    );
    add(
        reg,
        "alphaextract",
        "V->V",
        &[],
        multi::make_alphaextract,
        "Extract an alpha channel as a grayscale image component.",
    );
    add(reg, "extractplanes", "V->N", &["planes"], multi::make_extractplanes, "Extract planes as grayscale frames.");
    add(
        reg,
        "zoompan",
        "V->V",
        &["zoom", "x", "y", "d", "s", "fps"],
        zoompan::make_zoompan,
        "Apply Zoom & Pan effect.",
    );
    add(
        reg,
        "scale2ref",
        "VV->VV",
        &["w", "h", "flags"],
        zoompan::make_scale2ref,
        "Scale the input video size and/or convert the image format to the given reference.",
    );
    const SRC: &[&str] = &["size", "rate", "duration", "sar"];
    add(
        reg,
        "color",
        "->V",
        &["color", "size", "rate", "duration", "sar"],
        sources::make_color,
        "Provide an uniformly colored input.",
    );
    add(
        reg,
        "nullsrc",
        "->V",
        SRC,
        sources::make_nullsrc,
        "Null video source, return unprocessed (black) video frames.",
    );
    add(reg, "testsrc", "->V", SRC, sources::make_testsrc, "Generate test pattern.");
    add(reg, "testsrc2", "->V", SRC, sources::make_testsrc2, "Generate another test pattern.");
    add(reg, "rgbtestsrc", "->V", SRC, sources::make_rgbtestsrc, "Generate RGB test pattern.");
    add(reg, "yuvtestsrc", "->V", SRC, sources::make_yuvtestsrc, "Generate YUV test pattern.");
    add(reg, "smptebars", "->V", SRC, sources::make_smptebars, "Generate SMPTE color bars.");
    add(reg, "smptehdbars", "->V", SRC, sources::make_smptehdbars, "Generate SMPTE HD color bars.");
    add(reg, "pal75bars", "->V", SRC, sources::make_pal75bars, "Generate PAL 75% color bars.");
    add(reg, "pal100bars", "->V", SRC, sources::make_pal100bars, "Generate PAL 100% color bars.");
    add(reg, "mandelbrot", "->V", SRC, sources::make_mandelbrot, "Render a Mandelbrot fractal.");
    add(reg, "gradients", "->V", SRC, sources::make_gradients, "Draw a gradients.");
    add(reg, "allrgb", "->V", &["rate", "duration", "sar"], charts::make_allrgb, "Generate all RGB colors.");
    add(reg, "allyuv", "->V", &["rate", "duration", "sar"], charts::make_allyuv, "Generate all yuv colors.");
    add(
        reg,
        "haldclutsrc",
        "->V",
        &["level", "rate", "duration", "sar"],
        charts::make_haldclutsrc,
        "Provide an identity Hald CLUT.",
    );
    add(
        reg,
        "colorchart",
        "->V",
        &["rate", "duration", "sar", "patch_size", "preset"],
        charts::make_colorchart,
        "Generate color checker chart.",
    );
    add(
        reg,
        "colorspectrum",
        "->V",
        &["size", "rate", "duration", "sar", "type"],
        charts::make_colorspectrum,
        "Generate colors spectrum.",
    );
    add(reg, "zoneplate", "->V", SRC, charts::make_zoneplate, "Generate zone-plate.");
    add(
        reg,
        "scale",
        "V->V",
        &["w", "h", "flags"],
        scale::make,
        "Scale the input video size and/or convert the colour range.",
    );
}
