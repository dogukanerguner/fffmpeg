//! ALAC decoder (`alac`) bridged from `symphonia-codec-alac`.
//!
//! `extradata` is the magic cookie: the 24-byte `ALACSpecificConfig`, optionally
//! preceded by the 12-byte `alac` atom header (the 36-byte MP4 form) and optionally
//! followed by a channel layout atom. Output: `S16` for streams of up to 16 bits,
//! otherwise left-justified `S32`.
//!
//! ALAC packets are independent of each other, so they are decoded on several cores
//! through [`fffmpeg_audio::chunkdec`] (a chunk needs no priming); the output is that
//! of a sequential decode (`threads=1`), only sooner.
use std::collections::VecDeque;

use fffmpeg_audio::chunkdec::{self, ChunkConfig, ChunkedDecoder, Decoded, Kernel, Stage};
use fffmpeg_core::{AudioData, CodecParameters, Decoder, Error, Frame, Options, Packet, Result};
use symphonia_codec_alac::AlacDecoder as SymAlacDecoder;
use symphonia_core::codecs::audio::well_known::CODEC_ID_ALAC;

use crate::sym::{self, BoxedDecoder};
use crate::util::DecoderOutput;

/// One Symphonia decoder.
struct AlacKernel {
    dec: BoxedDecoder,
    bits: u32,
    frame_length: u64,
}

impl Kernel for AlacKernel {
    type Parsed = ();

    fn reset(&mut self) {
        self.dec.reset();
    }

    fn parse(&mut self, _packet: &Packet) {}

    fn render(&mut self, packet: &Packet, _parsed: &(), _carry: u64) -> Decoded {
        let mut out = Decoded::default();
        match sym::decode(self.dec.as_mut(), "alac", &packet.data, self.frame_length, self.bits) {
            Ok(block) => out.blocks.push(block),
            Err(e) => out.error = Some(e),
        }
        out
    }

    /// Nothing is carried from a packet to the next.
    fn prime(&mut self, _packet: &Packet, _parsed: &(), _carry: u64) {}
}

/// Timestamps.
struct AlacStage {
    out: DecoderOutput,
}

impl Stage for AlacStage {
    fn emit(&mut self, packet: &Packet, blocks: Vec<(AudioData, u32)>, out: &mut VecDeque<Frame>) {
        self.out.begin_packet(packet);
        for (audio, rate) in blocks {
            self.out.push(audio, rate, None);
        }
        while let Ok(mut f) = self.out.pop() {
            if let Frame::Audio(a) = &mut f {
                ffmpeg_order(&mut a.data);
                a.channel_mask = fffmpeg_core::sample::alac_channel_mask(a.channels() as u16);
            }
            out.push_back(f);
        }
    }

    fn reset(&mut self) {
        self.out.reset();
    }
}

/// Symphonia puts the channels of ALAC's 6.1 and 7.1 layouts in another order than
/// ffmpeg's `6.1(back)` (BL BR BC last) and `7.1(wide)` (FLC FRC last).
fn ffmpeg_order(data: &mut AudioData) {
    fn turn<T>(planes: &mut [Vec<T>]) {
        match planes.len() {
            7 => planes[4..].rotate_left(1),
            8 => planes[4..].rotate_left(2),
            _ => {}
        }
    }
    match data {
        AudioData::U8(p) => turn(p),
        AudioData::S16(p) => turn(p),
        AudioData::S32(p) => turn(p),
        AudioData::F32(p) => turn(p),
        AudioData::F64(p) => turn(p),
    }
}

fn no_warmup(_context: &[Packet]) -> usize {
    0
}

/// A packet is 4096 samples, a tenth of a second: a few make a chunk worth a worker.
const CHUNKS: ChunkConfig = ChunkConfig { max_warmup: 0, warmup: no_warmup, min_chunk: 4 };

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

pub fn make_decoder(params: &CodecParameters, opts: &Options) -> Result<Box<dyn Decoder>> {
    let config =
        specific_config(&params.extradata).ok_or_else(|| Error::invalid("alac: missing or short magic cookie"))?;
    let frame_length = u32::from_be_bytes([config[0], config[1], config[2], config[3]]) as u64;
    let bits = config[5] as u32;
    if !(1..=32).contains(&bits) {
        return Err(Error::invalid("alac: invalid bit depth in magic cookie"));
    }
    let extradata = params.extradata.clone();
    let make = move || {
        let mut p = sym::params(CODEC_ID_ALAC);
        p.with_extra_data(extradata.clone().into_boxed_slice());
        let dec = SymAlacDecoder::try_new(&p, &sym::options()).map_err(|e| sym::init_error("alac", e))?;
        Ok(AlacKernel { dec: Box::new(dec), bits, frame_length })
    };
    let stage = AlacStage { out: DecoderOutput::new(params.initial_padding) };
    Ok(Box::new(ChunkedDecoder::new(make, stage, CHUNKS, chunkdec::thread_budget(opts))?))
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
