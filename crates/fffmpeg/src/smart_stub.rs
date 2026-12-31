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
    pub fn extradata(&self) -> &[u8] {
        &[]
    }
    pub fn take_output(&mut self) -> Vec<Packet> {
        Vec::new()
    }
    pub fn push(&mut self, _: Packet, _: bool) -> Result<bool> {
        Ok(false)
    }
    pub fn finish(&mut self) -> Result<()> {
        Ok(())
    }
    pub fn summary(&self) -> String {
        String::new()
    }
}
