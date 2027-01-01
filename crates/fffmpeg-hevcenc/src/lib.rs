//! # fffmpeg-hevcenc
//!
//! A native H.265 / HEVC video encoder, written from the standard (ITU-T H.265) and the published
//! literature; no code of another encoder is in it.
#![deny(unsafe_op_in_unsafe_fn)]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments, clippy::type_complexity)]
#![allow(clippy::precedence, clippy::missing_safety_doc, clippy::manual_clamp, clippy::manual_is_multiple_of)]
pub mod bits;
pub mod cabac;
pub mod code;
pub mod config;
pub mod dsp;
pub mod engine;
pub mod filter;
pub mod fmath;
pub mod frame;
pub mod gop;
pub mod headers;
pub mod look;
pub mod motion;
pub mod mvpred;
pub mod options;
pub mod pic;
pub mod plan;
pub mod planner;
pub mod quant;
pub mod rate;
pub mod search;
pub mod syntax;
