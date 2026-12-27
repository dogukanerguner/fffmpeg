//! Vorbis decoder (`vorbis`): the native one of `fffmpeg-vorbis`, and bridges to
//! `symphonia-codec-vorbis` and `lewton` for what it leaves out (floor type 0).
//!
//! Of the bridges, mono and stereo streams go to Symphonia (the faster of the two), and
//! streams with more channels to lewton: Symphonia 0.6.1 does not reproduce the reference decode for
//! 3, 4, 5, 7 and 8 channel streams (30-60 dB SNR against libavcodec, where lewton
//! reaches 130 dB). With only one of the two features compiled in, that bridge takes
//! both.
//!
//! `extradata` is the Xiph-laced header block (Matroska `CodecPrivate` layout); the
//! 16-bit-length-prefixed layout some tools use is converted. Output: planar `f32`
//! in the conventional (WAVE) channel order.
//!
//! Like libvorbis, the first packet after start / reset yields no audio. A packet
//! whose duration (in a `1/sample_rate` time base) is shorter than what it decodes to
//! is trimmed: that is how Ogg signals the end of the stream.
//!
//! Decoding runs on several cores through [`fffmpeg_audio::chunkdec`]. A Vorbis packet
//! is coded on its own (floors and residues refer to nothing before it); what it shares
//! with its neighbour is the overlap of the two transforms, so a decoder that starts
//! with the packet before a chunk is in the state of one that decoded the whole stream,
//! and the result is bit-identical to a sequential decode (`threads=1`).
use std::collections::VecDeque;

use fffmpeg_audio::chunkdec::{self, ChunkConfig, ChunkedDecoder, Decoded, Kernel, Stage};
use fffmpeg_core::{AudioData, CodecParameters, Decoder, Error, Frame, Options, Packet, Result};

use crate::util::{end_keep, DecoderOutput};

/// Split Xiph-laced extradata into its packets.
pub(crate) fn xiph_unlace(data: &[u8]) -> Option<Vec<&[u8]>> {
    let count = *data.first()? as usize + 1;
    let mut pos = 1;
    let mut sizes = Vec::with_capacity(count);
    for _ in 0..count - 1 {
        let mut size = 0usize;
        loop {
            let b = *data.get(pos)?;
            pos += 1;
            size += b as usize;
            if b != 255 {
                break;
            }
        }
        sizes.push(size);
    }
    let mut out = Vec::with_capacity(count);
    for size in sizes {
        out.push(data.get(pos..pos.checked_add(size)?)?);
        pos += size;
    }
    out.push(data.get(pos..)?);
    Some(out)
}

/// Build Xiph-laced extradata from packets.
pub(crate) fn xiph_lace(packets: &[&[u8]]) -> Vec<u8> {
    let mut out = vec![packets.len().saturating_sub(1) as u8];
    for p in &packets[..packets.len().saturating_sub(1)] {
        let mut n = p.len();
        while n >= 255 {
            out.push(255);
            n -= 255;
        }
        out.push(n as u8);
    }
    for p in packets {
        out.extend_from_slice(p);
    }
    out
}

/// Split extradata stored as three `u16` big-endian length-prefixed packets.
fn split_length_prefixed(data: &[u8]) -> Option<Vec<&[u8]>> {
    let mut pos = 0;
    let mut out = Vec::new();
    while pos < data.len() {
        let len = u16::from_be_bytes([*data.get(pos)?, *data.get(pos + 1)?]) as usize;
        out.push(data.get(pos + 2..pos + 2 + len)?);
        pos += 2 + len;
    }
    (out.len() == 3).then_some(out)
}

fn is_header(p: &[u8], kind: u8) -> bool {
    p.len() > 7 && p[0] == kind && &p[1..7] == b"vorbis"
}

/// Normalise extradata to the Xiph-laced form with identification, comment and setup
/// headers.
fn normalise_extradata(extradata: &[u8]) -> Result<Vec<u8>> {
    let packets = match xiph_unlace(extradata) {
        Some(p) if p.len() == 3 && is_header(p[0], 1) && is_header(p[2], 5) => return Ok(extradata.to_vec()),
        _ => split_length_prefixed(extradata),
    };
    match packets {
        Some(p) if is_header(p[0], 1) && is_header(p[2], 5) => Ok(xiph_lace(&p)),
        _ => Err(Error::invalid("vorbis: extradata does not hold the three Vorbis headers")),
    }
}

/// Vorbis channel order -> WAVE order.
#[cfg(any(feature = "native-vorbis", feature = "lewton"))]
fn to_native_order(planes: Vec<Vec<f32>>) -> AudioData {
    let channels = planes.len();
    let mut native: Vec<Vec<f32>> = vec![Vec::new(); channels];
    for (i, plane) in planes.into_iter().enumerate() {
        let to = crate::util::VORBIS_TO_NATIVE.get(channels).map_or(i, |m| m.get(i).copied().unwrap_or(i));
        native[to.min(channels - 1)] = plane;
    }
    AudioData::F32(native)
}

enum Backend {
    #[cfg(feature = "native-vorbis")]
    Native(Box<fffmpeg_vorbis::VorbisDecoder>),
    #[cfg(feature = "symphonia")]
    Symphonia(crate::sym::BoxedDecoder),
    #[cfg(feature = "lewton")]
    Lewton(Box<LewtonState>),
}

#[cfg(feature = "lewton")]
struct LewtonState {
    ident: lewton::header::IdentHeader,
    setup: lewton::header::SetupHeader,
    pwr: lewton::audio::PreviousWindowRight,
}

#[cfg(feature = "lewton")]
impl LewtonState {
    fn new(headers: &[&[u8]]) -> Result<LewtonState> {
        let bad =
            |what: &str, e: lewton::header::HeaderReadError| Error::invalid(format!("vorbis: {what} header: {e}"));
        let ident = lewton::header::read_header_ident(headers[0]).map_err(|e| bad("identification", e))?;
        let setup =
            lewton::header::read_header_setup(headers[2], ident.audio_channels, (ident.blocksize_0, ident.blocksize_1))
                .map_err(|e| bad("setup", e))?;
        Ok(LewtonState { ident, setup, pwr: lewton::audio::PreviousWindowRight::new() })
    }

    fn decode(&mut self, data: &[u8]) -> Result<(fffmpeg_core::AudioData, u32)> {
        let channels = self.ident.audio_channels as usize;
        let planes: Vec<Vec<f32>> =
            lewton::audio::read_audio_packet_generic(&self.ident, &self.setup, data, &mut self.pwr)
                .map_err(|e| Error::invalid(format!("vorbis: {e}")))?;
        if planes.len() != channels {
            return Err(Error::invalid("vorbis: unexpected channel count"));
        }
        Ok((to_native_order(planes), self.ident.audio_sample_rate))
    }
}

/// Header packets (odd first byte) repeated in-band carry no audio.
fn is_audio(packet: &Packet) -> bool {
    packet.data.first().is_some_and(|b| b & 1 == 0)
}

impl Kernel for Backend {
    type Parsed = ();

    fn reset(&mut self) {
        match self {
            #[cfg(feature = "native-vorbis")]
            Backend::Native(dec) => dec.reset(),
            #[cfg(feature = "symphonia")]
            Backend::Symphonia(dec) => dec.reset(),
            #[cfg(feature = "lewton")]
            Backend::Lewton(state) => state.pwr = lewton::audio::PreviousWindowRight::new(),
        }
    }

    fn parse(&mut self, _packet: &Packet) {}

    fn render(&mut self, packet: &Packet, _parsed: &(), _carry: u64) -> Decoded {
        let mut out = Decoded::default();
        let data = &packet.data[..];
        if !is_audio(packet) {
            // (as in ffmpeg: what is neither audio nor a repeated header is damaged)
            if !data.is_empty() && ![1, 3, 5].iter().any(|&kind| is_header(data, kind)) {
                out.error = Some(Error::invalid("vorbis: not an audio packet"));
            }
            return out;
        }
        let decoded = match self {
            #[cfg(feature = "native-vorbis")]
            Backend::Native(dec) => {
                let rate = dec.setup().sample_rate;
                dec.decode(data).map(|planes| (to_native_order(planes), rate))
            }
            #[cfg(feature = "symphonia")]
            Backend::Symphonia(dec) => crate::sym::decode(dec.as_mut(), "vorbis", data, 0, 32),
            #[cfg(feature = "lewton")]
            Backend::Lewton(state) => state.decode(data),
        };
        match decoded {
            Ok(block) => out.blocks.push(block),
            Err(e) => out.error = Some(e),
        }
        out
    }
}

/// Timestamps, priming removal and the trimmed last packet.
struct VorbisStage {
    out: DecoderOutput,
}

impl Stage for VorbisStage {
    fn emit(&mut self, packet: &Packet, blocks: Vec<(AudioData, u32)>, out: &mut VecDeque<Frame>) {
        if !is_audio(packet) {
            return;
        }
        self.out.begin_packet(packet);
        for (audio, rate) in blocks {
            let keep = end_keep(packet, rate, audio.samples());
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

/// Packets a cold decoder has to see before a chunk.
const MAX_WARMUP: usize = 6;

/// The audio of a packet needs the transform of the audio packet before it and nothing
/// older; one more is decoded so that the decoder has left its start-up behind (the
/// first packet after a reset yields nothing). In-band headers are stepped over.
fn warmup(context: &[Packet]) -> usize {
    let mut audio = 0;
    for (n, p) in context.iter().rev().enumerate() {
        audio += is_audio(p) as usize;
        if audio == 2 {
            return n + 1;
        }
    }
    context.len()
}

const CHUNKS: ChunkConfig = ChunkConfig { max_warmup: MAX_WARMUP, warmup, min_chunk: 12 };

#[cfg(feature = "symphonia")]
fn symphonia_backend(extradata: Vec<u8>) -> Result<Backend> {
    use crate::sym;
    let mut p = sym::params(symphonia_core::codecs::audio::well_known::CODEC_ID_VORBIS);
    p.with_extra_data(extradata.into_boxed_slice());
    let dec = symphonia_codec_vorbis::VorbisDecoder::try_new(&p, &sym::options())
        .map_err(|e| sym::init_error("vorbis", e))?;
    Ok(Backend::Symphonia(Box::new(dec)))
}

pub fn make_decoder(params: &CodecParameters, opts: &Options) -> Result<Box<dyn Decoder>> {
    if params.extradata.is_empty() {
        return Err(Error::invalid("vorbis: missing header extradata"));
    }
    let extradata = normalise_extradata(&params.extradata)?;
    let headers = xiph_unlace(&extradata).ok_or_else(|| Error::invalid("vorbis: bad header lacing"))?;
    // Identification header: "\x01vorbis", version (4 bytes), channel count.
    let channels = headers[0].get(11).copied().unwrap_or(0);
    if channels == 0 {
        return Err(Error::invalid("vorbis: identification header declares no channels"));
    }
    #[cfg(feature = "native-vorbis")]
    let setup = match fffmpeg_vorbis::Setup::read(headers[0], headers[2]) {
        Ok(setup) => Some(std::sync::Arc::new(setup)),
        Err(Error::Unsupported(_)) => None,
        Err(e) => return Err(e),
    };
    let make = move || {
        #[cfg(feature = "native-vorbis")]
        if let Some(setup) = &setup {
            return Ok(Backend::Native(Box::new(fffmpeg_vorbis::VorbisDecoder::new(setup.clone()))));
        }
        let headers = xiph_unlace(&extradata).ok_or_else(|| Error::invalid("vorbis: bad header lacing"))?;
        make_backend(channels, &headers, &extradata)
    };
    let stage = VorbisStage { out: DecoderOutput::new(params.initial_padding) };
    Ok(Box::new(ChunkedDecoder::new(make, stage, CHUNKS, chunkdec::thread_budget(opts))?))
}

#[cfg(all(feature = "symphonia", feature = "lewton"))]
fn make_backend(channels: u8, headers: &[&[u8]], extradata: &[u8]) -> Result<Backend> {
    if channels <= 2 {
        symphonia_backend(extradata.to_vec())
    } else {
        Ok(Backend::Lewton(Box::new(LewtonState::new(headers)?)))
    }
}

#[cfg(all(feature = "symphonia", not(feature = "lewton")))]
fn make_backend(channels: u8, _headers: &[&[u8]], extradata: &[u8]) -> Result<Backend> {
    if channels > 2 {
        return Err(Error::unsupported("vorbis: more than two channels need the `lewton` feature"));
    }
    symphonia_backend(extradata.to_vec())
}

#[cfg(not(any(feature = "lewton", feature = "symphonia")))]
fn make_backend(_channels: u8, _headers: &[&[u8]], _extradata: &[u8]) -> Result<Backend> {
    Err(Error::unsupported("vorbis: this stream needs the `lewton` or the `symphonia` feature"))
}

#[cfg(all(feature = "lewton", not(feature = "symphonia")))]
fn make_backend(_channels: u8, headers: &[&[u8]], _extradata: &[u8]) -> Result<Backend> {
    Ok(Backend::Lewton(Box::new(LewtonState::new(headers)?)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xiph_lacing_round_trips() {
        let a = vec![1u8; 30];
        let b = vec![2u8; 600];
        let c = vec![3u8; 5];
        let laced = xiph_lace(&[&a, &b, &c]);
        assert_eq!(&laced[..5], &[2, 30, 255, 255, 90]);
        let back = xiph_unlace(&laced).unwrap();
        assert_eq!(back, vec![&a[..], &b[..], &c[..]]);
        // Truncated lacing must not panic.
        assert!(xiph_unlace(&laced[..20]).is_none());
        assert!(xiph_unlace(&[]).is_none());
        assert!(xiph_unlace(&[2, 255]).is_none());
    }

    #[test]
    fn rejects_bad_extradata() {
        let mut p = CodecParameters::new(fffmpeg_core::CodecId::Vorbis);
        assert!(make_decoder(&p, &Options::new()).is_err());
        p.extradata = vec![2, 1, 1, 0, 0, 0];
        assert!(make_decoder(&p, &Options::new()).is_err());
        p.extradata = vec![0xff; 64];
        assert!(make_decoder(&p, &Options::new()).is_err());
    }
}
