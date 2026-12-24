//! MPEG audio layer I / II / III decoder (`mp1`, `mp2`, `mp3`) bridged from
//! `symphonia-bundle-mp3`.
//!
//! Payload: MPEG audio frames with their 4-byte headers; normally one per packet, but
//! several concatenated frames (as found in AVI / MPEG-PS) are split here. The layer is
//! taken from the bitstream, so a mislabelled stream (`mp3` that is really layer II)
//! still decodes. Output: planar `f32`.
use fffmpeg_core::{CodecParameters, Decoder, Error, Frame, Options, Packet, Result};
use symphonia_bundle_mp3::MpaDecoder as SymMpaDecoder;
use symphonia_core::codecs::audio::well_known::{CODEC_ID_MP1, CODEC_ID_MP2, CODEC_ID_MP3};

use crate::mpa::MpaHeader;
use crate::sym::{self, BoxedDecoder};
use crate::util::DecoderOutput;

/// Stream configuration a Symphonia MPEG audio decoder instance is bound to.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Shape {
    layer: u8,
    sample_rate: u32,
    channels: u16,
}

pub struct MpaDecoder {
    dec: Option<(Shape, BoxedDecoder)>,
    out: DecoderOutput,
}

pub fn make_decoder(params: &CodecParameters, _opts: &Options) -> Result<Box<dyn Decoder>> {
    Ok(Box::new(MpaDecoder { dec: None, out: DecoderOutput::new(params.initial_padding) }))
}

impl MpaDecoder {
    fn decoder_for(&mut self, h: &MpaHeader) -> Result<&mut BoxedDecoder> {
        let shape = Shape { layer: h.layer, sample_rate: h.sample_rate, channels: h.channels };
        if self.dec.as_ref().map(|(s, _)| *s) != Some(shape) {
            let id = match h.layer {
                1 => CODEC_ID_MP1,
                2 => CODEC_ID_MP2,
                _ => CODEC_ID_MP3,
            };
            let dec = SymMpaDecoder::try_new(&sym::params(id), &sym::options())
                .map_err(|e| sym::init_error("mpeg audio", e))?;
            self.dec = Some((shape, Box::new(dec)));
        }
        match self.dec.as_mut() {
            Some((_, d)) => Ok(d),
            None => Err(Error::invalid("mpeg audio: decoder unavailable")),
        }
    }
}

impl Decoder for MpaDecoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        let data = &packet.data[..];
        if data.is_empty() {
            return Ok(());
        }
        self.out.begin_packet(packet);
        let mut off = 0;
        let mut decoded = 0usize;
        let mut failure: Option<Error> = None;
        while off + 4 <= data.len() {
            let Some(h) = MpaHeader::parse(&data[off..]) else {
                // Trailing junk (tags, padding) after at least one frame is ignored.
                break;
            };
            let len = if h.frame_len == 0 { data.len() - off } else { h.frame_len };
            if len <= 4 || off + len > data.len() {
                failure = Some(Error::invalid("mpeg audio: truncated frame"));
                break;
            }
            let frame = &data[off..off + len];
            off += len;
            let dec = self.decoder_for(&h)?;
            match sym::decode(dec.as_mut(), "mpeg audio", frame, h.samples as u64, 32) {
                Ok((audio, rate)) => {
                    self.out.push(audio, rate, None);
                    decoded += 1;
                }
                Err(e) => failure = Some(e),
            }
        }
        match failure {
            Some(e) => Err(e),
            None if decoded == 0 => Err(Error::invalid("mpeg audio: no frame header in packet")),
            None => Ok(()),
        }
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        self.out.pop()
    }

    fn flush(&mut self) -> Result<()> {
        self.out.flush();
        Ok(())
    }

    fn reset(&mut self) {
        if let Some((_, d)) = self.dec.as_mut() {
            d.reset();
        }
        self.out.reset();
    }
}
