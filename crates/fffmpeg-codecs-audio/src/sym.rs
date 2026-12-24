//! Glue shared by every Symphonia-backed decoder: parameter translation, feeding a
//! payload to a Symphonia decoder, converting its output buffer and mapping errors.
use fffmpeg_core::{AudioData, Error, Result};

use symphonia_core::audio::{Audio, AudioBuffer, Channels, GenericAudioBufferRef, Position};
use symphonia_core::codecs::audio::{AudioCodecId, AudioCodecParameters, AudioDecoder, AudioDecoderOptions};
use symphonia_core::errors::Error as SymError;
use symphonia_core::packet::PacketRef;
use symphonia_core::units::{Duration, Timestamp};

pub(crate) type BoxedDecoder = Box<dyn AudioDecoder>;

/// Decoder options: Symphonia's "gapless" trimming is driven by container metadata we
/// do not pass through (we trim ourselves from `initial_padding`), but it also makes
/// the Vorbis decoder drop the meaningless first block, which is what we want.
pub(crate) fn options() -> AudioDecoderOptions {
    AudioDecoderOptions::default()
}

/// Channel description for `count` channels in the conventional (WAVE) order.
pub(crate) fn channels(count: u16) -> Channels {
    match Position::from_wave_channel_count(count as u32) {
        Some(p) if count > 0 => Channels::Positioned(p),
        _ => Channels::Discrete(count),
    }
}

pub(crate) fn params(codec: AudioCodecId) -> AudioCodecParameters {
    let mut p = AudioCodecParameters::new();
    p.for_codec(codec);
    p
}

/// An error raised while creating a decoder.
pub(crate) fn init_error(what: &str, e: SymError) -> Error {
    match e {
        SymError::Unsupported(m) => Error::unsupported(format!("{what}: {m}")),
        other => Error::invalid(format!("{what}: {other}")),
    }
}

/// An error raised while decoding one packet. Always `InvalidData`: the packet is
/// dropped and the stream goes on. (An unexpected end of the *packet* must not turn
/// into `Error::Eof`, which would end the stream.)
pub(crate) fn packet_error(what: &str, e: SymError) -> Error {
    Error::invalid(format!("{what}: {e}"))
}

/// Decode one payload. Returns the decoded block and its sample rate.
///
/// `dur` is the packet duration in frames for the codecs that need it (ADPCM).
/// `int_bits` is the real bit depth of integer output (≤ 16 → `S16`, else `S32`,
/// left-justified).
pub(crate) fn decode(
    dec: &mut dyn AudioDecoder,
    what: &str,
    data: &[u8],
    dur: u64,
    int_bits: u32,
) -> Result<(AudioData, u32)> {
    let packet = PacketRef::new(0, Timestamp::from(0u32), Duration::from(dur), data);
    match dec.decode_ref(&packet) {
        Ok(buf) => {
            let rate = buf.spec().rate();
            Ok((convert(&buf, int_bits), rate))
        }
        Err(SymError::ResetRequired) => {
            dec.reset();
            Err(Error::invalid(format!("{what}: decoder had to be reset")))
        }
        Err(e) => Err(packet_error(what, e)),
    }
}

fn planes<S: symphonia_core::audio::sample::Sample>(buf: &AudioBuffer<S>) -> Vec<Vec<S>> {
    (0..buf.num_planes()).map(|i| buf.plane(i).map(|p| p.to_vec()).unwrap_or_default()).collect()
}

/// Copy a Symphonia buffer into planar `AudioData` of the closest sample type.
pub(crate) fn convert(buf: &GenericAudioBufferRef<'_>, int_bits: u32) -> AudioData {
    match buf {
        GenericAudioBufferRef::F32(b) => AudioData::F32(planes(b)),
        GenericAudioBufferRef::F64(b) => AudioData::F64(planes(b)),
        GenericAudioBufferRef::S16(b) => AudioData::S16(planes(b)),
        GenericAudioBufferRef::U8(b) => AudioData::U8(planes(b)),
        GenericAudioBufferRef::S32(b) if int_bits > 16 => AudioData::S32(planes(b)),
        GenericAudioBufferRef::S32(b) => AudioData::S16(
            (0..b.num_planes())
                .map(|i| b.plane(i).map(|p| p.iter().map(|&s| (s >> 16) as i16).collect()).unwrap_or_default())
                .collect(),
        ),
        // Unusual layouts (unsigned 16/24/32, signed 8/24): widen to left-justified S32.
        other => {
            let mut v: Vec<Vec<i32>> = Vec::new();
            other.copy_to_vecs_planar::<i32>(&mut v);
            AudioData::S32(v)
        }
    }
}
