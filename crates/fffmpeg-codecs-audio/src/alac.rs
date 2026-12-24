//! ALAC decoder (`alac`) bridged from `symphonia-codec-alac`.
//!
//! `extradata` is the magic cookie: the 24-byte `ALACSpecificConfig`, optionally
//! preceded by the 12-byte `alac` atom header (the 36-byte MP4 form) and optionally
//! followed by a channel layout atom. Output: `S16` for streams of up to 16 bits,
//! otherwise left-justified `S32`.
use fffmpeg_core::{CodecParameters, Decoder, Error, Frame, Options, Packet, Result};
use symphonia_codec_alac::AlacDecoder as SymAlacDecoder;
use symphonia_core::codecs::audio::well_known::CODEC_ID_ALAC;

use crate::sym::{self, BoxedDecoder};
use crate::util::DecoderOutput;

pub struct AlacDecoder {
    dec: BoxedDecoder,
    bits: u32,
    frame_length: u64,
    out: DecoderOutput,
}

/// Locate the 24-byte ALACSpecificConfig inside a magic cookie.
fn specific_config(cookie: &[u8]) -> Option<&[u8]> {
    let mut c = cookie;
    for tag in [b"frma", b"alac"] {
        if c.len() >= 12 && &c[4..8] == tag {
            c = &c[12..];
        }
    }
    (c.len() >= 24).then_some(c)
}

pub fn make_decoder(params: &CodecParameters, _opts: &Options) -> Result<Box<dyn Decoder>> {
    let config =
        specific_config(&params.extradata).ok_or_else(|| Error::invalid("alac: missing or short magic cookie"))?;
    let frame_length = u32::from_be_bytes([config[0], config[1], config[2], config[3]]) as u64;
    let bits = config[5] as u32;
    if !(1..=32).contains(&bits) {
        return Err(Error::invalid("alac: invalid bit depth in magic cookie"));
    }
    let mut p = sym::params(CODEC_ID_ALAC);
    p.with_extra_data(params.extradata.clone().into_boxed_slice());
    let dec = SymAlacDecoder::try_new(&p, &sym::options()).map_err(|e| sym::init_error("alac", e))?;
    Ok(Box::new(AlacDecoder {
        dec: Box::new(dec),
        bits,
        frame_length,
        out: DecoderOutput::new(params.initial_padding),
    }))
}

impl Decoder for AlacDecoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        if packet.data.is_empty() {
            return Ok(());
        }
        self.out.begin_packet(packet);
        let (audio, rate) = sym::decode(self.dec.as_mut(), "alac", &packet.data, self.frame_length, self.bits)?;
        self.out.push(audio, rate, None);
        Ok(())
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        self.out.pop()
    }

    fn flush(&mut self) -> Result<()> {
        self.out.flush();
        Ok(())
    }

    fn reset(&mut self) {
        self.dec.reset();
        self.out.reset();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cookie_forms() {
        let config = [0u8; 24];
        assert_eq!(specific_config(&config).map(|c| c.len()), Some(24));
        let mut mp4 = vec![0, 0, 0, 36, b'a', b'l', b'a', b'c', 0, 0, 0, 0];
        mp4.extend_from_slice(&config);
        assert_eq!(specific_config(&mp4).map(|c| c.len()), Some(24));
        let mut qt = vec![0, 0, 0, 12, b'f', b'r', b'm', b'a', b'a', b'l', b'a', b'c'];
        qt.extend_from_slice(&mp4);
        assert_eq!(specific_config(&qt).map(|c| c.len()), Some(24));
        assert!(specific_config(&mp4[..20]).is_none());
        let p = CodecParameters::new(fffmpeg_core::CodecId::Alac);
        assert!(make_decoder(&p, &Options::new()).is_err());
    }
}
