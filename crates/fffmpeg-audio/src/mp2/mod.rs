//! MPEG-1 / MPEG-2 audio layer II encoder.
pub mod encoder;
mod filterbank;
mod frame;
mod masking;
mod tables;
#[cfg(test)]
mod tests;
