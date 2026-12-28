//! MPEG audio layer I / II / III decoder (`mp1`, `mp2`, `mp3`) bridged from
//! `symphonia-bundle-mp3`.
//!
//! Payload: MPEG audio frames with their 4-byte headers; normally one per packet, but
//! several concatenated frames (as found in AVI / MPEG-PS) are split here. The layer is
//! taken from the bitstream, so a mislabelled stream (`mp3` that is really layer II)
//! still decodes. Output: planar `f32`.
//!
//! Decoding runs on several cores through [`fffmpeg_audio::chunkdec`]: the stream is cut
//! into chunks and every chunk is decoded by its own Symphonia instance, primed with the
//! frames before the chunk. The inter-frame state of MPEG audio is short — the layer III
//! bit reservoir reaches back at most 511 bytes, the IMDCT overlap one granule and the
//! polyphase filterbank 16 of the 18 (layer III) sub-band samples of a granule — so the
//! result is bit-identical to a sequential decode (`threads=1`).
use std::collections::VecDeque;

use fffmpeg_audio::chunkdec::{self, ChunkConfig, ChunkedDecoder, Decoded, Kernel, Stage};
use fffmpeg_core::{AudioData, CodecParameters, Decoder, Error, Frame, Options, Packet, Result};
use symphonia_bundle_mp3::MpaDecoder as SymMpaDecoder;
use symphonia_core::codecs::audio::well_known::{CODEC_ID_MP1, CODEC_ID_MP2, CODEC_ID_MP3};

use crate::mpa::MpaHeader;
use crate::sym::{self, BoxedDecoder};
use crate::util::{end_keep, DecoderOutput};

/// Stream configuration a Symphonia MPEG audio decoder instance is bound to.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Shape {
    layer: u8,
    sample_rate: u32,
    channels: u16,
}

/// One Symphonia decoder and the stream shape it is bound to.
#[derive(Default)]
struct MpaKernel {
    dec: Option<(Shape, BoxedDecoder)>,
}

impl MpaKernel {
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

impl Kernel for MpaKernel {
    /// Symphonia decodes a frame in one go: there is no separate bitstream pass.
    type Parsed = ();

    fn reset(&mut self) {
        if let Some((_, d)) = self.dec.as_mut() {
            d.reset();
        }
    }

    fn parse(&mut self, _packet: &Packet) {}

    fn render(&mut self, packet: &Packet, _parsed: &(), _carry: u64) -> Decoded {
        let data = &packet.data[..];
        let mut out = Decoded::default();
        let mut off = 0;
        while off + 4 <= data.len() {
            let Some(h) = MpaHeader::parse(&data[off..]) else {
                // Trailing junk (tags, padding) after at least one frame is ignored.
                break;
            };
            let len = if h.frame_len == 0 { data.len() - off } else { h.frame_len };
            if len <= 4 {
                return out;
            }
            // The file was cut inside this frame. What is there is decoded, like in ffmpeg: the
            // audio of a layer III frame often lies in the frames before it.
            let cut = off + len > data.len();
            let padded;
            let frame = if cut {
                if data.len() - off < MIN_CUT_FRAME {
                    return out;
                }
                let mut whole = data[off..].to_vec();
                whole.resize(len, 0);
                padded = whole;
                &padded[..]
            } else {
                &data[off..off + len]
            };
            off += len;
            let dec = match self.decoder_for(&h) {
                Ok(d) => d,
                Err(e) => {
                    out.error = Some(e);
                    return out;
                }
            };
            match sym::decode(dec.as_mut(), "mpeg audio", frame, h.samples as u64, 32) {
                Ok(block) => out.blocks.push(block),
                Err(_) if cut => return out,
                Err(e) => out.error = Some(e),
            }
        }
        if out.error.is_none() && out.blocks.is_empty() {
            out.error = Some(Error::invalid("mpeg audio: no frame header in packet"));
        }
        out
    }
}

/// Timestamps and encoder delay removal.
struct MpaStage {
    out: DecoderOutput,
}

impl Stage for MpaStage {
    fn emit(&mut self, packet: &Packet, blocks: Vec<(AudioData, u32)>, out: &mut VecDeque<Frame>) {
        self.out.begin_packet(packet);
        // A packet shorter than its single frame: the demuxer cut the end padding.
        let single = blocks.len() == 1;
        for (audio, rate) in blocks {
            let keep = if single { end_keep(packet, rate, audio.samples()) } else { None };
            self.out.push(audio, rate, keep);
        }
        while let Ok(f) = self.out.pop() {
            out.push_back(f);
        }
    }

    fn reset(&mut self) {
        self.out.reset();
    }
}

/// A frame cut off before this many bytes has nothing to decode.
const MIN_CUT_FRAME: usize = 8;

/// Bytes of a frame that never hold main data: header, CRC and the largest side info.
const MAX_FRAME_OVERHEAD: usize = 4 + 2 + 32;
/// The bit reservoir reaches back at most this many bytes (9 bit `main_data_begin`).
const MAX_RESERVOIR: usize = 511;

/// Priming length for a cold decoder. The output of a frame depends on the spectra of
/// the two granules before it (IMDCT overlap, filterbank history), i.e. on up to two
/// earlier frames, and those need their bit reservoir filled by the frames before them.
fn warmup(context: &[Packet]) -> usize {
    let n = context.len();
    if n <= 2 {
        return n;
    }
    let mut main_data = 0usize;
    let mut take = 2;
    for p in context[..n - 2].iter().rev() {
        take += 1;
        main_data += p.data.len().saturating_sub(MAX_FRAME_OVERHEAD);
        if main_data >= MAX_RESERVOIR {
            break;
        }
    }
    take
}

const CHUNKS: ChunkConfig = ChunkConfig { max_warmup: 40, warmup, min_chunk: 12 };

pub fn make_decoder(params: &CodecParameters, opts: &Options) -> Result<Box<dyn Decoder>> {
    let stage = MpaStage { out: DecoderOutput::new(params.initial_padding) };
    let threads = chunkdec::thread_budget(opts);
    Ok(Box::new(ChunkedDecoder::new(|| Ok(MpaKernel::default()), stage, CHUNKS, threads)?))
}
