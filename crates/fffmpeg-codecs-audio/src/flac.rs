//! FLAC decoder bridged from `symphonia-bundle-flac`, registered as `flac_symphonia`
//! at priority −10: a fallback behind FFFmpeg's native FLAC decoder.
//!
//! `extradata` is the 34-byte STREAMINFO body (a leading `fLaC` + block header is
//! skipped). Output: `S16` up to 16 bits, otherwise left-justified `S32`.
use fffmpeg_core::{CodecParameters, Decoder, Error, Frame, Options, Packet, Result};
use symphonia_bundle_flac::FlacDecoder as SymFlacDecoder;
use symphonia_core::codecs::audio::well_known::CODEC_ID_FLAC;

use crate::sym::{self, BoxedDecoder};
use crate::util::DecoderOutput;

pub struct FlacDecoder {
    dec: BoxedDecoder,
    bits: u32,
    out: DecoderOutput,
}

pub fn make_decoder(params: &CodecParameters, _opts: &Options) -> Result<Box<dyn Decoder>> {
    let mut info = &params.extradata[..];
    if info.len() >= 42 && &info[..4] == b"fLaC" {
        info = &info[8..];
    }
    if info.len() < 34 {
        return Err(Error::invalid("flac: missing STREAMINFO extradata"));
    }
    let info = &info[..34];
    // Bits per sample: 5 bits starting at bit 4 of byte 12, stored minus one.
    let bits = ((((info[12] & 1) as u32) << 4) | (info[13] as u32 >> 4)) + 1;
    let mut p = sym::params(CODEC_ID_FLAC);
    p.with_extra_data(info.to_vec().into_boxed_slice());
    let dec = SymFlacDecoder::try_new(&p, &sym::options()).map_err(|e| sym::init_error("flac", e))?;
    Ok(Box::new(FlacDecoder { dec: Box::new(dec), bits, out: DecoderOutput::new(params.initial_padding) }))
}

/// CRC-16 (polynomial 0x8005, no reflection, zero init) of the frame including its
/// two trailing CRC bytes is zero for an intact frame.
fn frame_crc_ok(frame: &[u8]) -> bool {
    if frame.len() < 6 {
        return false;
    }
    let mut crc = 0u16;
    for &b in frame {
        crc ^= (b as u16) << 8;
        for _ in 0..8 {
            crc = if crc & 0x8000 != 0 { (crc << 1) ^ 0x8005 } else { crc << 1 };
        }
    }
    crc == 0
}

impl Decoder for FlacDecoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        if packet.data.is_empty() {
            return Ok(());
        }
        // Every FLAC frame ends with a CRC-16 of itself. Checking it here rejects damaged
        // frames before the backend's (unchecked) sample arithmetic sees them.
        if !frame_crc_ok(&packet.data) {
            return Err(Error::invalid("flac: frame CRC mismatch"));
        }
        self.out.begin_packet(packet);
        let (audio, rate) = sym::decode(self.dec.as_mut(), "flac", &packet.data, 0, self.bits)?;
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
