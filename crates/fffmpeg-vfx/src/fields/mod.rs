//! Deinterlacing / field filters and pass-through analysis filters.
//!
//! * [`deint`]: `yadif`, `bwdif`
//! * [`field`]: `field`, `il`
//! * [`analysis`]: `showinfo`, `blackdetect`, `cropdetect`
//! * [`bbox`]: `bbox`, `vfrdet`
//! * [`compare`]: `psnr`, `ssim` (two inputs; numbers from [`crate::metrics`])
use crate::common::{add, add_sig, wrap};
use fffmpeg_core::Registry;

pub mod analysis;
pub mod bbox;
pub mod compare;
pub mod deint;
pub mod field;

pub fn register(reg: &mut Registry) {
    add(
        reg,
        "yadif",
        "Deinterlace the input image (yet another deinterlacing filter).",
        &["mode", "parity", "deint"],
        |o| Ok(wrap(deint::Deint::new(deint::Kind::Yadif, o)?)),
    );
    add(
        reg,
        "bwdif",
        "Deinterlace the input image (Bob Weaver deinterlacing filter).",
        &["mode", "parity", "deint"],
        |o| Ok(wrap(deint::Deint::new(deint::Kind::Bwdif, o)?)),
    );
    add(reg, "field", "Extract a field from the input video.", &["type"], |o| Ok(wrap(field::Field::new(o)?)));
    add(
        reg,
        "il",
        "Deinterleave or interleave fields.",
        &["luma_mode", "chroma_mode", "alpha_mode", "luma_swap", "chroma_swap", "alpha_swap"],
        |o| Ok(wrap(field::Il::new(o)?)),
    );
    add(reg, "showinfo", "Show textual information for each video frame.", &["checksum"], |o| {
        Ok(wrap(analysis::ShowInfo::new(o)?))
    });
    add(
        reg,
        "blackdetect",
        "Detect video intervals that are (almost) black.",
        &["black_min_duration", "picture_black_ratio_th", "pixel_black_th"],
        |o| Ok(wrap(analysis::BlackDetect::new(o)?)),
    );
    add(reg, "cropdetect", "Auto-detect crop size.", &["limit", "round", "reset", "skip", "max_outliers"], |o| {
        Ok(wrap(analysis::CropDetect::new(o)?))
    });
    add(reg, "bbox", "Compute bounding box for each frame.", &["min_val"], |o| Ok(wrap(bbox::BBox::new(o)?)));
    add(reg, "vfrdet", "Variable frame rate detect filter.", &[], |o| Ok(wrap(bbox::VfrDet::new(o)?)));
    add_sig(
        reg,
        "identity",
        "Calculate the Identity between two video streams.",
        &["eof_action"],
        "VV->V",
        compare::make_identity,
    );
    add_sig(reg, "psnr", "Calculate the PSNR between two video streams.", &["stats_file"], "VV->V", compare::make_psnr);
    add_sig(reg, "ssim", "Calculate the SSIM between two video streams.", &["stats_file"], "VV->V", compare::make_ssim);
}
