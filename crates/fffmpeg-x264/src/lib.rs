//! H.264 encoder bridge: the system `libx264` behind the FFFmpeg
//! [`Encoder`](fffmpeg_core::Encoder) trait, registered as `libx264`.
//!
//! The library is located by `build.rs` (pkg-config, Homebrew, common prefixes). When
//! it is missing — or is not a supported API build (164, 165) — the crate still builds
//! and [`register`] does nothing. `FFFMPEG_NO_X264=1` at build time turns the bridge off
//! even when the library is installed.
//!
//! ## Licence
//!
//! The code of this crate is under the workspace licence (MIT OR Apache-2.0), but x264
//! itself is licensed under the **GNU GPL, version 2 or later**. A binary that links
//! libx264 through this crate is a combined work: whoever **distributes** such a binary
//! must do so under the terms of the GPL (or hold a commercial x264 licence). Building
//! and using it privately carries no such obligation. To produce a binary without the
//! GPL dependency, build without the `x264` feature of the `fffmpeg` crate (it is part
//! of the default `bridges` set) or set `FFFMPEG_NO_X264=1`; H.264 encoding then falls
//! back to the other registered encoders.
//!
//! ## Same parameters as ffmpeg
//!
//! For the same options the library gets the parameters ffmpeg gives it: preset `medium`
//! unless another is named, x264's CRF 23 unless a rate control option says otherwise,
//! closed GOPs, x264's choice of the thread count, time stamps in the clock of the
//! packets, and so on. This is derived from x264's API (`x264.h`, `x264 --fullhelp`),
//! ffmpeg's documentation of the options and the parameter string x264 leaves in every
//! stream ffmpeg makes with it, and it is checked there: `tests/x264_params.rs` of the
//! `fffmpeg` crate encodes with both programs over a matrix of command lines and requires
//! the same string and the same bytes. (x264's output depends on its thread count, which
//! it derives from the number of cores and the picture height; pass `-threads N` to pin
//! it across machines.)
//!
//! ## Options (same names as ffmpeg's `libx264`)
//!
//! | option | meaning |
//! |---|---|
//! | `preset`, `tune`, `profile`, `level` | as x264 (`preset` defaults to `medium`) |
//! | `crf`, `crf_max`, `qp` | constant rate factor / constant quantizer |
//! | `bit_rate` (`-b:v`), `maxrate`, `bufsize`, `rc_init_occupancy` | average bit rate and VBV |
//! | `g`, `keyint_min`, `sc_threshold`, `bf`, `b_strategy`, `b-pyramid`, `b-bias`, `refs` | GOP structure |
//! | `qmin`, `qmax`, `qdiff`, `qblur`, `qcomp`, `i_qfactor`, `b_qfactor`, `cplxblur`, `chromaoffset` | quantizer control |
//! | `aq-mode`, `aq-strength`, `psy`, `psy-rd`, `rc-lookahead`, `mbtree` | adaptive quantization, lookahead |
//! | `me_method` / `motion-est`, `me_range`, `subq`, `trellis`, `cmp`, `partitions`, `direct-pred`, `mixed-refs`, `8x8dct`, `fast-pskip`, `weightb`, `weightp` / `wpredp`, `noise_reduction` | analysis |
//! | `coder`, `deblock`, `aud`, `nal-hrd`, `slices`, `slice-max-size`, `intra-refresh`, `bluray-compat`, `avcintra-class`, `ssim` | bitstream |
//! | `flags`, `top` | `cgop` (default on), `ildct`, `psnr`; which field comes first |
//! | `threads`, `thread_type` | 0 / unset: decided by the library |
//! | `chroma_sample_location` | `left`, `center`, ... (written to the VUI) |
//! | `force_key_frames`, `forced-idr` | keyframes at a list of times or by `expr:` (`n`, `n_forced`, `prev_forced_n`, `prev_forced_t`, `t`) |
//! | `x264opts` | `key=value:key:...` passed to the library after the other options; an error stops the encode |
//! | `x264-params` | `key=value:...` (`\` and `'...'` quote) passed to the library last; a refused value is a warning |
//! | `pass`, `stats`, `fastfirstpass` | two-pass rate control with the library's statistics file |
//!
//! Where `x264opts` / `x264-params` and an option disagree, the list wins, except for what
//! x264 can change while it runs (`crf`, `crf_max`, `maxrate` with `bufsize`, the sample
//! aspect ratio): the stream opens with the value of the list and is coded with that of the
//! option, as with ffmpeg.
//!
//! Not supported: `force_key_frames source`, closed-caption and user-data SEI
//! pass-through, a chroma location that only the pictures carry.
//!
//! When a live output has less room (`fffmpeg_core::rate_wish`) the bitrate changes on the way;
//! the library can do that with `maxrate` and `bufsize`, but not with `nal-hrd`.
//!
//! Accepted pixel formats: `yuv420p`, `yuv422p`, `yuv444p`, `nv12`, `gray`,
//! `yuv420p10le`, `yuv422p10le`, `yuv444p10le`, `gray10le` (10-bit needs a library built with it).
//!
//! With `global_header` the parameter sets go into an `avcC` record (extradata), packets
//! hold length-prefixed NAL units, and the SEI with the encoder settings is put in
//! front of the first packet (the MP4 / Matroska form, as ffmpeg writes it); otherwise
//! packets are Annex B with the parameter sets in front of every keyframe. Decode
//! timestamps come from the library and start below zero by the reordering delay.
use fffmpeg_core::Registry;

#[cfg(have_x264)]
mod encoder;
#[cfg(have_x264)]
mod ffi;
#[cfg(have_x264)]
mod params;

/// Priority of `libx264` among the H.264 encoders: ahead of `libopenh264` (0) and the
/// hardware encoder (10), so `-c:v h264` means libx264 as it does with ffmpeg.
pub const PRIORITY: i32 = 20;

/// Was the crate built against an x264 library?
pub const fn available() -> bool {
    cfg!(have_x264)
}

/// API build (`X264_BUILD`) of the library the crate was built against.
pub fn library_build() -> Option<u32> {
    option_env!("FFFMPEG_X264_BUILD").and_then(|v| v.parse().ok())
}

pub fn register(reg: &mut Registry) {
    #[cfg(have_x264)]
    reg.add_codec(fffmpeg_core::CodecDesc {
        encoder: Some(encoder::make_encoder),
        pix_fmts: encoder::PIX_FMTS,
        priority: PRIORITY,
        ..fffmpeg_core::CodecDesc::new(
            fffmpeg_core::CodecId::H264,
            "libx264",
            "libx264 H.264 / AVC / MPEG-4 AVC / MPEG-4 part 10",
        )
    });
    #[cfg(not(have_x264))]
    let _ = reg;
}
