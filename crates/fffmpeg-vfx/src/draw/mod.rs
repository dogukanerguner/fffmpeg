//! Drawing filters: `drawbox`, `drawgrid`, `fillborders`, `drawtext`.
//!
//! * [`drawbox`] — `drawbox` and `drawgrid`, bit-exact with ffmpeg on planar YUV.
//! * [`fillborders`] — `fillborders`.
//! * [`drawtext`] — `drawtext`, using [`font`] (built-in stroke font from [`font_data`],
//!   or TrueType/OpenType through `fontdue`), [`text_expand`] (`%{...}` expansion) and
//!   [`blend`] (coverage blending onto YUV / RGB frames).
use fffmpeg_core::Registry;

pub mod blend;
pub mod drawbox;
pub mod drawtext;
pub mod fillborders;
pub mod font;
pub mod font_data;
pub mod text_expand;

pub fn register(reg: &mut Registry) {
    drawbox::register(reg);
    fillborders::register(reg);
    drawtext::register(reg);
}
