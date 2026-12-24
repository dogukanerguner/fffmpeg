//! PCM, G.711 and ADPCM decoders bridged from `symphonia-codec-pcm` /
//! `symphonia-codec-adpcm`, registered as `<codec>_symphonia` at priority −10:
//! fallbacks behind FFFmpeg's native implementations.
//!
//! PCM payloads are interleaved samples. ADPCM payloads are whole blocks of
//! `block_align` bytes (several per packet are fine); output is `S16`.
use fffmpeg_core::{CodecId, CodecParameters, Decoder, Error, Frame, Options, Packet, Result};
use symphonia_codec_adpcm::AdpcmDecoder as SymAdpcmDecoder;
use symphonia_codec_pcm::PcmDecoder as SymPcmDecoder;
use symphonia_core::codecs::audio::well_known::*;
use symphonia_core::codecs::audio::AudioCodecId;

use crate::sym::{self, BoxedDecoder};
use crate::util::DecoderOutput;

/// (Symphonia id, bytes per sample) of a PCM codec.
fn pcm_id(id: CodecId) -> Option<(AudioCodecId, usize)> {
    Some(match id {
        CodecId::PcmU8 => (CODEC_ID_PCM_U8, 1),
        CodecId::PcmS8 => (CODEC_ID_PCM_S8, 1),
        CodecId::PcmS16le => (CODEC_ID_PCM_S16LE, 2),
        CodecId::PcmS16be => (CODEC_ID_PCM_S16BE, 2),
        CodecId::PcmU16le => (CODEC_ID_PCM_U16LE, 2),
        CodecId::PcmU16be => (CODEC_ID_PCM_U16BE, 2),
        CodecId::PcmS24le => (CODEC_ID_PCM_S24LE, 3),
        CodecId::PcmS24be => (CODEC_ID_PCM_S24BE, 3),
        CodecId::PcmS32le => (CODEC_ID_PCM_S32LE, 4),
        CodecId::PcmS32be => (CODEC_ID_PCM_S32BE, 4),
        CodecId::PcmF32le => (CODEC_ID_PCM_F32LE, 4),
        CodecId::PcmF32be => (CODEC_ID_PCM_F32BE, 4),
        CodecId::PcmF64le => (CODEC_ID_PCM_F64LE, 8),
        CodecId::PcmF64be => (CODEC_ID_PCM_F64BE, 8),
        CodecId::PcmAlaw => (CODEC_ID_PCM_ALAW, 1),
        CodecId::PcmMulaw => (CODEC_ID_PCM_MULAW, 1),
        _ => return None,
    })
}

/// The PCM codec ids this module can decode.
pub(crate) const PCM_IDS: &[CodecId] = &[
    CodecId::PcmU8,
    CodecId::PcmS8,
    CodecId::PcmS16le,
    CodecId::PcmS16be,
    CodecId::PcmU16le,
    CodecId::PcmU16be,
    CodecId::PcmS24le,
    CodecId::PcmS24be,
    CodecId::PcmS32le,
    CodecId::PcmS32be,
    CodecId::PcmF32le,
    CodecId::PcmF32be,
    CodecId::PcmF64le,
    CodecId::PcmF64be,
    CodecId::PcmAlaw,
    CodecId::PcmMulaw,
];

fn check_layout(params: &CodecParameters, what: &str) -> Result<()> {
    if params.sample_rate == 0 || params.channels == 0 {
        return Err(Error::invalid(format!("{what}: sample rate and channel count are required")));
    }
    Ok(())
}

pub struct PcmDecoder {
    dec: BoxedDecoder,
    frame_bytes: usize,
    /// Bytes of a sample frame split across two packets.
    carry: Vec<u8>,
    out: DecoderOutput,
}

pub fn make_pcm_decoder(params: &CodecParameters, _opts: &Options) -> Result<Box<dyn Decoder>> {
    let (id, bytes) = pcm_id(params.codec_id).ok_or_else(|| Error::unsupported("pcm: not a supported PCM codec"))?;
    check_layout(params, "pcm")?;
    let mut p = sym::params(id);
    p.with_sample_rate(params.sample_rate).with_channels(sym::channels(params.channels));
    let dec = SymPcmDecoder::try_new(&p, &sym::options()).map_err(|e| sym::init_error("pcm", e))?;
    Ok(Box::new(PcmDecoder {
        dec: Box::new(dec),
        frame_bytes: bytes * params.channels as usize,
        carry: Vec::new(),
        out: DecoderOutput::new(params.initial_padding),
    }))
}

impl Decoder for PcmDecoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        if packet.data.is_empty() {
            return Ok(());
        }
        // Packets normally hold whole sample frames; when one is split across two
        // packets the tail is kept for the next call.
        let joined;
        let data: &[u8] = if self.carry.is_empty() {
            &packet.data
        } else {
            let mut v = std::mem::take(&mut self.carry);
            v.extend_from_slice(&packet.data);
            joined = v;
            &joined
        };
        let usable = data.len() / self.frame_bytes * self.frame_bytes;
        self.carry = data[usable..].to_vec();
        if usable == 0 {
            return Ok(());
        }
        self.out.begin_packet(packet);
        let frames = (usable / self.frame_bytes) as u64;
        let (audio, rate) = sym::decode(self.dec.as_mut(), "pcm", &data[..usable], frames, 32)?;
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
        self.carry.clear();
        self.dec.reset();
        self.out.reset();
    }
}

/// The ADPCM codec ids this module can decode.
pub(crate) const ADPCM_IDS: &[CodecId] = &[CodecId::AdpcmMs, CodecId::AdpcmImaWav, CodecId::AdpcmImaQt];

/// Block geometry of an ADPCM stream: (Symphonia id, bytes per block, samples per block).
fn adpcm_geometry(params: &CodecParameters) -> Result<(AudioCodecId, usize, usize)> {
    let ch = params.channels as usize;
    let align = params.block_align as usize;
    let bad = || Error::invalid("adpcm: invalid block_align for this codec");
    match params.codec_id {
        CodecId::AdpcmMs => {
            // 7 header bytes per channel hold two samples; then one nibble per sample.
            if ch == 0 || align <= 7 * ch || !align.is_multiple_of(ch) {
                return Err(bad());
            }
            Ok((CODEC_ID_ADPCM_MS, align, (align - 7 * ch) * 2 / ch + 2))
        }
        CodecId::AdpcmImaWav => {
            // 4 header bytes per channel hold one sample; data comes in 4-byte groups
            // per channel (8 samples each).
            if align <= 4 * ch || !(align - 4 * ch).is_multiple_of(4 * ch) {
                return Err(bad());
            }
            Ok((CODEC_ID_ADPCM_IMA_WAV, align, (align - 4 * ch) * 2 / ch + 1))
        }
        CodecId::AdpcmImaQt => {
            // Fixed: a 2-byte preamble and 32 data bytes (64 samples) per channel.
            if align != 0 && align != 34 * ch {
                return Err(bad());
            }
            Ok((CODEC_ID_ADPCM_IMA_QT, 34 * ch, 64))
        }
        _ => Err(Error::unsupported("adpcm: not a supported ADPCM codec")),
    }
}

pub struct AdpcmDecoder {
    dec: BoxedDecoder,
    /// Channel count for MS ADPCM (whose blocks are vetted before decoding), else 0.
    ms_channels: usize,
    block_bytes: usize,
    block_samples: usize,
    out: DecoderOutput,
}

/// Whether the step size of an MS ADPCM block stays in the range a conforming
/// encoder produces. The step adapts by up to x3 per sample from the nibbles alone,
/// so damaged data can drive it beyond what the backend's 32-bit arithmetic holds;
/// such blocks are rejected up front (libavcodec flags the same condition).
fn ms_block_is_sane(block: &[u8], channels: usize) -> bool {
    const TABLE: [i64; 16] = [230, 230, 230, 230, 307, 409, 512, 614, 768, 614, 512, 409, 307, 230, 230, 230];
    const LIMIT: i64 = (i32::MAX / 768) as i64;
    if channels == 0 || channels > 2 || block.len() < 7 * channels {
        return false;
    }
    let mut delta = [0i64; 2];
    for (c, d) in delta.iter_mut().enumerate().take(channels) {
        let at = channels + 2 * c;
        *d = i16::from_le_bytes([block[at], block[at + 1]]) as i64;
    }
    let mut step = |c: usize, nibble: u8| {
        delta[c] = (TABLE[nibble as usize] * delta[c] / 256).max(16);
        delta[c] <= LIMIT
    };
    block[7 * channels..].iter().all(|&b| {
        if channels == 1 {
            step(0, b >> 4) && step(0, b & 15)
        } else {
            step(0, b >> 4) && step(1, b & 15)
        }
    })
}

pub fn make_adpcm_decoder(params: &CodecParameters, _opts: &Options) -> Result<Box<dyn Decoder>> {
    check_layout(params, "adpcm")?;
    if params.channels > 2 {
        return Err(Error::unsupported("adpcm: more than two channels"));
    }
    let (id, block_bytes, block_samples) = adpcm_geometry(params)?;
    let mut p = sym::params(id);
    p.with_sample_rate(params.sample_rate)
        .with_channels(sym::channels(params.channels))
        .with_max_frames_per_packet(block_samples as u64)
        .with_frames_per_block(block_samples as u64);
    let dec = SymAdpcmDecoder::try_new(&p, &sym::options()).map_err(|e| sym::init_error("adpcm", e))?;
    Ok(Box::new(AdpcmDecoder {
        dec: Box::new(dec),
        ms_channels: if params.codec_id == CodecId::AdpcmMs { params.channels as usize } else { 0 },
        block_bytes,
        block_samples,
        out: DecoderOutput::new(params.initial_padding),
    }))
}

impl Decoder for AdpcmDecoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        if packet.data.len() < self.block_bytes {
            return if packet.data.is_empty() { Ok(()) } else { Err(Error::invalid("adpcm: short block")) };
        }
        self.out.begin_packet(packet);
        let mut failure = None;
        // One block per call keeps the backend's fixed-size buffer in bounds.
        for block in packet.data.chunks_exact(self.block_bytes) {
            if self.ms_channels != 0 && !ms_block_is_sane(block, self.ms_channels) {
                failure = Some(Error::invalid("adpcm: step size out of range"));
                continue;
            }
            match sym::decode(self.dec.as_mut(), "adpcm", block, self.block_samples as u64, 16) {
                Ok((audio, rate)) => self.out.push(audio, rate, None),
                Err(e) => failure = Some(e),
            }
        }
        failure.map_or(Ok(()), Err)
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
    use fffmpeg_core::{AudioData, SampleFormat};

    fn params(id: CodecId, rate: u32, ch: u16) -> CodecParameters {
        CodecParameters::audio(id, rate, ch, SampleFormat::S16)
    }

    fn decode(id: CodecId, ch: u16, data: Vec<u8>) -> AudioData {
        let mut d = make_pcm_decoder(&params(id, 8000, ch), &Options::new()).unwrap();
        d.send_packet(&Packet::new(0, data)).unwrap();
        match d.receive_frame().unwrap() {
            Frame::Audio(a) => a.data,
            _ => unreachable!(),
        }
    }

    #[test]
    fn pcm_layouts() {
        assert_eq!(
            decode(CodecId::PcmS16le, 2, vec![1, 0, 2, 0, 0xff, 0xff, 0, 0x80, 9]),
            AudioData::S16(vec![vec![1, -1], vec![2, -32768]])
        );
        assert_eq!(decode(CodecId::PcmS16be, 1, vec![0x12, 0x34]), AudioData::S16(vec![vec![0x1234]]));
        assert_eq!(decode(CodecId::PcmU8, 1, vec![0, 128, 255]), AudioData::U8(vec![vec![0, 128, 255]]));
        assert_eq!(
            decode(CodecId::PcmS24le, 1, vec![0x56, 0x34, 0x12, 0xff, 0xff, 0xff]),
            AudioData::S32(vec![vec![0x1234_5600, -256]])
        );
        assert_eq!(decode(CodecId::PcmS32be, 1, vec![0x80, 0, 0, 1]), AudioData::S32(vec![vec![i32::MIN + 1]]));
        assert_eq!(decode(CodecId::PcmF32le, 1, 0.25f32.to_le_bytes().to_vec()), AudioData::F32(vec![vec![0.25]]));
        assert_eq!(decode(CodecId::PcmF64be, 1, (-0.5f64).to_be_bytes().to_vec()), AudioData::F64(vec![vec![-0.5]]));
        // G.711: 0xff is (near) zero in mu-law, 0xd5 in A-law.
        match decode(CodecId::PcmMulaw, 1, vec![0xff, 0x00]) {
            AudioData::S16(v) => assert_eq!(v[0], vec![0, -32124]),
            other => panic!("unexpected {other:?}"),
        }
        match decode(CodecId::PcmAlaw, 1, vec![0xd5]) {
            AudioData::S16(v) => assert_eq!(v[0], vec![8]),
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn requires_layout_and_geometry() {
        assert!(make_pcm_decoder(&params(CodecId::PcmS16le, 0, 2), &Options::new()).is_err());
        assert!(make_pcm_decoder(&params(CodecId::PcmS16le, 8000, 0), &Options::new()).is_err());
        let mut p = params(CodecId::AdpcmMs, 8000, 2);
        assert!(make_adpcm_decoder(&p, &Options::new()).is_err()); // block_align 0
        p.block_align = 1024;
        assert!(make_adpcm_decoder(&p, &Options::new()).is_ok());
        let mut p = params(CodecId::AdpcmImaWav, 8000, 2);
        p.block_align = 1021; // not 4-byte groups per channel
        assert!(make_adpcm_decoder(&p, &Options::new()).is_err());
        p.block_align = 1024;
        assert!(make_adpcm_decoder(&p, &Options::new()).is_ok());
        assert_eq!(adpcm_geometry(&p).unwrap().2, 1017);
        let mut p = params(CodecId::AdpcmImaQt, 8000, 1);
        p.block_align = 34;
        assert_eq!(adpcm_geometry(&p).unwrap().2, 64);
    }
}
