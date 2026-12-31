//! # fffmpeg-vp9enc
//!
//! A native VP9 video encoder, written from the "VP9 Bitstream & Decoding Process Specification" and
//! the published literature; no code of another encoder is in it.
#![deny(unsafe_op_in_unsafe_fn)]
#![allow(clippy::needless_range_loop, clippy::too_many_arguments, clippy::type_complexity)]
#![allow(clippy::precedence, clippy::missing_safety_doc)]
pub mod bits;
pub mod cost;
pub mod engine;
pub mod frame;
pub mod header;
pub mod kernels;
pub mod pic;
pub mod quant;
pub mod search;
pub mod syntax;
