//! `-c:v smart` in a build without the H.264 decoder or encoder: it says so.
use fffmpeg_core::{CodecParameters, Error, Options, Packet, Rational, Result};

#[derive(Clone, Debug, Default)]
pub struct Window;

impl Window {
    pub fn new(_: bool, _: i64, _: Option<i64>, _: i64, _: Option<i64>) -> Window {
        Window
    }
}

pub struct SmartCut;

impl SmartCut {
    pub fn new(_: &CodecParameters, _: Rational, _: Options, _: Window, label: String) -> Result<SmartCut> {
        Err(Error::unsupported(format!(
            "{label} -c:v smart needs the H.264 decoder and encoder, which this build lacks"
        )))
    }
}

pub enum Smart {
    Cut(Box<SmartCut>),
    Join(Box<join::SmartJoin>),
}

pub fn cuts(codec: fffmpeg_core::CodecId) -> bool {
    codec == fffmpeg_core::CodecId::H264
}

impl Smart {
    pub fn cut(
        params: &CodecParameters,
        tb: Rational,
        options: Options,
        window: Window,
        label: String,
        _: Option<range::RangeFilter>,
    ) -> Result<Smart> {
        SmartCut::new(params, tb, options, window, label).map(|c| Smart::Cut(Box::new(c)))
    }
    pub fn extradata(&self) -> &[u8] {
        &[]
    }
    pub fn take_output(&mut self) -> Vec<Packet> {
        Vec::new()
    }
    pub fn push(&mut self, _: Packet, _: bool, _: (usize, i64)) -> Result<bool> {
        Ok(false)
    }
    pub fn finish(&mut self) -> Result<()> {
        Ok(())
    }
    pub fn summary(&self) -> String {
        String::new()
    }
}

pub mod join {
    use super::*;

    pub struct SmartJoin;

    impl SmartJoin {
        pub fn set_filter(&mut self, _: Option<range::RangeFilter>) {}
        pub fn new(
            _: &[fffmpeg_core::traits::Part],
            _: usize,
            _: Rational,
            _: Options,
            label: String,
        ) -> Result<SmartJoin> {
            Err(Error::unsupported(format!(
                "{label} -c:v smart needs the H.264 decoder and encoder, which this build lacks"
            )))
        }
    }
}

#[path = "smart/range.rs"]
pub mod range;
