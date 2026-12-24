//! Vorbis decoder (`vorbis`) bridged from `symphonia-codec-vorbis` and `lewton`.
//!
//! Mono and stereo streams go to Symphonia (the faster of the two). Streams with more
//! channels go to lewton: Symphonia 0.6.1 does not reproduce the reference decode for
//! 3, 4, 5, 7 and 8 channel streams (30-60 dB SNR against libavcodec, where lewton
//! reaches 130 dB). With only one of the two features compiled in, that backend
//! decodes everything.
//!
//! `extradata` is the Xiph-laced header block (Matroska `CodecPrivate` layout); the
//! 16-bit-length-prefixed layout some tools use is converted. Output: planar `f32`
//! in the conventional (WAVE) channel order.
//!
//! Like libvorbis, the first packet after start / reset yields no audio. A packet
//! whose duration (in a `1/sample_rate` time base) is shorter than what it decodes to
//! is trimmed: that is how Ogg signals the end of the stream.
use fffmpeg_core::{CodecParameters, Decoder, Error, Frame, Options, Packet, Result};

use crate::util::{exact_duration_samples, DecoderOutput};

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

enum Backend {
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
        // Vorbis channel order -> WAVE order.
        let mut native: Vec<Vec<f32>> = vec![Vec::new(); channels];
        for (i, plane) in planes.into_iter().enumerate() {
            let to = crate::util::VORBIS_TO_NATIVE.get(channels).map_or(i, |m| m.get(i).copied().unwrap_or(i));
            native[to.min(channels - 1)] = plane;
        }
        Ok((fffmpeg_core::AudioData::F32(native), self.ident.audio_sample_rate))
    }
}

pub struct VorbisDecoder {
    backend: Backend,
    out: DecoderOutput,
}

#[cfg(feature = "symphonia")]
fn symphonia_backend(extradata: Vec<u8>) -> Result<Backend> {
    use crate::sym;
    let mut p = sym::params(symphonia_core::codecs::audio::well_known::CODEC_ID_VORBIS);
    p.with_extra_data(extradata.into_boxed_slice());
    let dec = symphonia_codec_vorbis::VorbisDecoder::try_new(&p, &sym::options())
        .map_err(|e| sym::init_error("vorbis", e))?;
    Ok(Backend::Symphonia(Box::new(dec)))
}

pub fn make_decoder(params: &CodecParameters, _opts: &Options) -> Result<Box<dyn Decoder>> {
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
    let backend = make_backend(channels, &headers, &extradata)?;
    Ok(Box::new(VorbisDecoder { backend, out: DecoderOutput::new(params.initial_padding) }))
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

#[cfg(all(feature = "lewton", not(feature = "symphonia")))]
fn make_backend(_channels: u8, headers: &[&[u8]], _extradata: &[u8]) -> Result<Backend> {
    Ok(Backend::Lewton(Box::new(LewtonState::new(headers)?)))
}

impl Decoder for VorbisDecoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        let data = &packet.data[..];
        // Header packets (odd first byte) repeated in-band carry no audio.
        if data.is_empty() || data[0] & 1 == 1 {
            return Ok(());
        }
        self.out.begin_packet(packet);
        let (audio, rate) = match &mut self.backend {
            #[cfg(feature = "symphonia")]
            Backend::Symphonia(dec) => crate::sym::decode(dec.as_mut(), "vorbis", data, 0, 32)?,
            #[cfg(feature = "lewton")]
            Backend::Lewton(state) => state.decode(data)?,
        };
        let keep = exact_duration_samples(packet, rate);
        self.out.push(audio, rate, keep);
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
        match &mut self.backend {
            #[cfg(feature = "symphonia")]
            Backend::Symphonia(dec) => dec.reset(),
            #[cfg(feature = "lewton")]
            Backend::Lewton(state) => state.pwr = lewton::audio::PreviousWindowRight::new(),
        }
        self.out.reset();
    }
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
