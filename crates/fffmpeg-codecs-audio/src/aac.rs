//! AAC-LC decoder (`aac`) bridged from `symphonia-codec-aac`.
//!
//! Payload: raw AAC frames with an AudioSpecificConfig in `extradata`. ADTS framed
//! payloads (MPEG-TS, `.aac` files) are detected per packet and unwrapped; without
//! extradata the configuration is derived from the first ADTS header (or, failing
//! that, from the stream's sample rate and channel count). Output: planar `f32`.
//!
//! Limits of the backend: AAC-LC, mono / stereo, 1024-sample frames. HE-AAC streams
//! signalled explicitly (object types 5 / 29) are decoded as their AAC-LC core, i.e.
//! at half the sample rate, band limited and (for parametric stereo) in mono.
use fffmpeg_core::bits::BitReader;
use fffmpeg_core::h26x::{aac_make_asc, AAC_SAMPLE_RATES};
use fffmpeg_core::{CodecParameters, Decoder, Error, Frame, Options, Packet, Result};
use symphonia_codec_aac::AacDecoder as SymAacDecoder;
use symphonia_core::codecs::audio::well_known::CODEC_ID_AAC;

use crate::sym::{self, BoxedDecoder};
use crate::util::DecoderOutput;

/// The useful fields of an ADTS fixed + variable header (ISO/IEC 13818-7 §6.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AdtsHeader {
    /// MPEG-4 audio object type (profile + 1).
    pub object_type: u8,
    pub sample_rate_index: u8,
    pub channel_config: u8,
    /// 7, or 9 when a CRC follows.
    pub header_len: usize,
    /// Whole frame including the header.
    pub frame_len: usize,
}

impl AdtsHeader {
    pub(crate) fn parse(d: &[u8]) -> Option<AdtsHeader> {
        if d.len() < 7 || d[0] != 0xff || d[1] & 0xf6 != 0xf0 {
            return None; // syncword 0xfff, layer 0
        }
        let sample_rate_index = (d[2] >> 2) & 0x0f;
        if sample_rate_index as usize >= AAC_SAMPLE_RATES.len() {
            return None;
        }
        let header_len = if d[1] & 1 == 1 { 7 } else { 9 };
        let frame_len = ((d[3] as usize & 3) << 11) | ((d[4] as usize) << 3) | (d[5] as usize >> 5);
        if frame_len <= header_len {
            return None;
        }
        Some(AdtsHeader {
            object_type: (d[2] >> 6) + 1,
            sample_rate_index,
            channel_config: ((d[2] & 1) << 2) | (d[3] >> 6),
            header_len,
            frame_len,
        })
    }

    pub(crate) fn sample_rate(&self) -> u32 {
        AAC_SAMPLE_RATES[self.sample_rate_index as usize]
    }

    /// The equivalent 2-byte AudioSpecificConfig.
    pub(crate) fn asc(&self) -> Vec<u8> {
        aac_make_asc(self.object_type, self.sample_rate(), self.channel_config)
    }
}

/// Rewrite an explicitly signalled HE-AAC (SBR / PS) AudioSpecificConfig into the
/// config of its AAC-LC core. Other configs are returned unchanged.
fn core_asc(asc: &[u8]) -> Vec<u8> {
    let parsed = (|| -> Result<Option<Vec<u8>>> {
        let mut r = BitReader::new(asc);
        let ot = r.read(5)?;
        if ot != 5 && ot != 29 {
            return Ok(None);
        }
        let idx = r.read(4)?;
        let rate = if idx == 15 {
            r.read(24)?
        } else {
            *AAC_SAMPLE_RATES.get(idx as usize).ok_or_else(|| Error::invalid("bad AAC sample rate index"))?
        };
        let channels = r.read(4)? as u8;
        // The core must be one of the standard rates to be expressible in two bytes.
        if !AAC_SAMPLE_RATES.contains(&rate) || channels == 0 || channels > 2 {
            return Ok(None);
        }
        Ok(Some(aac_make_asc(2, rate, channels)))
    })();
    match parsed {
        Ok(Some(core)) => core,
        _ => asc.to_vec(),
    }
}

pub struct AacDecoder {
    dec: Option<BoxedDecoder>,
    /// The ASC the current decoder was built from.
    asc: Vec<u8>,
    /// Stream parameters used when neither extradata nor ADTS headers are available.
    fallback: (u32, u16),
    out: DecoderOutput,
}

pub fn make_decoder(params: &CodecParameters, _opts: &Options) -> Result<Box<dyn Decoder>> {
    let mut d = AacDecoder {
        dec: None,
        asc: Vec::new(),
        fallback: (params.sample_rate, params.channels),
        out: DecoderOutput::new(params.initial_padding),
    };
    if !params.extradata.is_empty() {
        // Fail early on configurations the backend cannot decode.
        d.configure(&core_asc(&params.extradata))?;
    }
    Ok(Box::new(d))
}

impl AacDecoder {
    fn configure(&mut self, asc: &[u8]) -> Result<()> {
        let mut p = sym::params(CODEC_ID_AAC);
        if asc.len() >= 2 {
            p.with_extra_data(asc.to_vec().into_boxed_slice());
        } else {
            let (rate, channels) = self.fallback;
            if rate == 0 || channels == 0 {
                return Err(Error::invalid("aac: no AudioSpecificConfig, ADTS header or stream parameters"));
            }
            p.with_sample_rate(rate).with_channels(sym::channels(channels));
        }
        let dec = SymAacDecoder::try_new(&p, &sym::options()).map_err(|e| sym::init_error("aac", e))?;
        self.dec = Some(Box::new(dec));
        self.asc = asc.to_vec();
        Ok(())
    }

    fn decode_raw(&mut self, raw: &[u8]) -> Result<()> {
        let Some(dec) = self.dec.as_mut() else {
            return Err(Error::invalid("aac: decoder not configured"));
        };
        let (audio, rate) = sym::decode(dec.as_mut(), "aac", raw, 1024, 32)?;
        self.out.push(audio, rate, None);
        Ok(())
    }
}

impl Decoder for AacDecoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        let data = &packet.data[..];
        if data.is_empty() {
            return Ok(());
        }
        self.out.begin_packet(packet);

        // ADTS framed? The frame lengths must tile the packet exactly, which a raw
        // AAC frame (starting with the 3-bit element id) practically never does.
        let mut frames: Vec<(AdtsHeader, usize)> = Vec::new();
        let mut off = 0;
        while off < data.len() {
            match AdtsHeader::parse(&data[off..]) {
                Some(h) if off + h.frame_len <= data.len() => {
                    frames.push((h, off));
                    off += h.frame_len;
                }
                _ => {
                    frames.clear();
                    break;
                }
            }
        }

        // A (re)configuration forced by a packet is a property of that packet: when it
        // fails the packet is invalid, whatever the backend calls the reason.
        let per_packet = |e: Error| match e {
            Error::Unsupported(m) => Error::invalid(m),
            other => other,
        };

        if frames.is_empty() {
            if self.dec.is_none() {
                self.configure(&[]).map_err(per_packet)?;
            }
            return self.decode_raw(data);
        }

        let mut failure = None;
        for (h, off) in frames {
            // Without out-of-band configuration the ADTS header is authoritative.
            if self.dec.is_none() || (self.asc.len() <= 2 && self.asc != h.asc()) {
                if let Err(e) = self.configure(&h.asc()) {
                    failure = Some(per_packet(e));
                    continue;
                }
            }
            if let Err(e) = self.decode_raw(&data[off + h.header_len..off + h.frame_len]) {
                failure = Some(e);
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
        if let Some(d) = self.dec.as_mut() {
            d.reset();
        }
        self.out.reset();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adts_header_fields() {
        // AAC-LC, 44.1 kHz, stereo, frame length 0x123, no CRC.
        let len = 0x123usize;
        let h = [0xff, 0xf1, 0x50, 0x80 | (len >> 11) as u8, (len >> 3) as u8, ((len & 7) << 5) as u8 | 0x1f, 0xfc];
        let a = AdtsHeader::parse(&h).unwrap();
        assert_eq!((a.object_type, a.sample_rate(), a.channel_config), (2, 44100, 2));
        assert_eq!((a.header_len, a.frame_len), (7, len));
        assert_eq!(a.asc(), vec![0x12, 0x10]);
        // CRC present.
        let mut c = h;
        c[1] = 0xf0;
        assert_eq!(AdtsHeader::parse(&c).unwrap().header_len, 9);
        // Not ADTS.
        assert!(AdtsHeader::parse(&[0x21, 0x00, 0x49, 0x90, 0x02, 0x19, 0x00]).is_none());
        assert!(AdtsHeader::parse(&[0xff, 0xf1, 0x50]).is_none());
        // Layer bits set: an MPEG audio header, not ADTS.
        assert!(AdtsHeader::parse(&[0xff, 0xfb, 0x90, 0x64, 0, 0, 0]).is_none());
    }

    #[test]
    fn he_aac_config_is_reduced_to_its_core() {
        // AOT 5 (SBR), core 24 kHz (index 6), stereo, extension 48 kHz (index 3), AOT 2.
        // 00101 0110 0010 0011 00010 000 -> 0x2b 0x11 0x88
        assert_eq!(core_asc(&[0x2b, 0x11, 0x88]), aac_make_asc(2, 24000, 2));
        // Plain LC is left alone.
        assert_eq!(core_asc(&[0x12, 0x10]), vec![0x12, 0x10]);
        assert_eq!(core_asc(&[]), Vec::<u8>::new());
    }

    #[test]
    fn rejects_unusable_configurations() {
        let mut p = CodecParameters::new(fffmpeg_core::CodecId::Aac);
        // AAC Main profile is not supported by the backend.
        p.extradata = aac_make_asc(1, 44100, 2);
        assert!(make_decoder(&p, &Options::new()).is_err());
        // No configuration at all: creation works, decoding reports InvalidData.
        let p = CodecParameters::new(fffmpeg_core::CodecId::Aac);
        let mut d = make_decoder(&p, &Options::new()).unwrap();
        let r = d.send_packet(&Packet::new(0, vec![0x21, 0x00, 0x49]));
        assert!(matches!(r, Err(Error::InvalidData(_))));
    }
}
