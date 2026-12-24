//! LATM / LOAS de-framing (ISO/IEC 14496-3, 1.7): the transport of AAC in DVB style
//! MPEG transport streams (stream type 0x11).
//!
//! A LOAS AudioSyncStream is a sync word and a length around one AudioMuxElement,
//! which carries the stream configuration (an AudioSpecificConfig, repeated now and
//! then) and the raw AAC frames, neither of them byte aligned. Like FFmpeg, only the
//! layout broadcasts use is handled: one program with one layer.

use crate::bits::BitReader;
use crate::decoder::audio_specific_config_bits;
use fffmpeg_core::{Error, Result};

const LOAS_SYNC: u32 = 0x2b7;

/// Split a buffer that consists of whole LOAS frames into their AudioMuxElements.
/// `None` when it does not.
pub(crate) fn loas_frames(data: &[u8]) -> Option<Vec<&[u8]>> {
    let mut frames = Vec::new();
    let mut off = 0;
    while off < data.len() {
        let head = data.get(off..off + 3)?;
        if (head[0] as u32) << 3 | (head[1] as u32) >> 5 != LOAS_SYNC {
            return None;
        }
        let len = ((head[1] as usize & 0x1f) << 8) | head[2] as usize;
        let body = data.get(off + 3..off + 3 + len)?;
        frames.push(body);
        off += 3 + len;
    }
    (!frames.is_empty()).then_some(frames)
}

/// `bits` bits of `data` from bit position `from`, left aligned and zero padded.
pub(crate) fn copy_bits(data: &[u8], from: usize, bits: usize) -> Vec<u8> {
    let (byte, shift) = (from / 8, from % 8);
    let get = |i: usize| data.get(byte + i).copied().unwrap_or(0) as u16;
    let mut out: Vec<u8> = (0..bits.div_ceil(8)).map(|i| (((get(i) << 8 | get(i + 1)) << shift) >> 8) as u8).collect();
    if bits % 8 != 0 {
        if let Some(last) = out.last_mut() {
            *last &= 0xff << (8 - bits % 8);
        }
    }
    out
}

/// The multiplex configuration as last transmitted.
#[derive(Default)]
pub(crate) struct LatmState {
    /// The AudioSpecificConfig of the stream (empty until one was seen).
    pub asc: Vec<u8>,
    version_a: bool,
    sub_frames: usize,
    frame_length_type: u32,
    frame_length: usize,
}

fn latm_value(r: &mut BitReader) -> Result<u32> {
    let bytes = r.read(2)?;
    r.read(8 * (bytes + 1))
}

impl LatmState {
    fn stream_mux_config(&mut self, r: &mut BitReader, data: &[u8]) -> Result<()> {
        let version = r.read(1)?;
        self.version_a = version == 1 && r.read(1)? == 1;
        if self.version_a {
            return Err(Error::unsupported("aac: LATM audioMuxVersionA 1 is not supported"));
        }
        if version == 1 {
            latm_value(r)?; // taraBufferFullness
        }
        r.read(1)?; // allStreamsSameTimeFraming
        self.sub_frames = r.read(6)? as usize;
        if r.read(4)? != 0 {
            return Err(Error::unsupported("aac: LATM with several programs is not supported"));
        }
        if r.read(3)? != 0 {
            return Err(Error::unsupported("aac: LATM with several layers is not supported"));
        }
        let start = r.position();
        let bits = if version == 0 {
            // the config is as long as it parses
            let mut sub = BitReader::new(data);
            sub.seek(start);
            audio_specific_config_bits(&mut sub)?;
            sub.position() - start
        } else {
            latm_value(r)? as usize
        };
        let start = r.position();
        if r.bits_left() < bits {
            return Err(Error::invalid("aac: truncated LATM stream configuration"));
        }
        self.asc = copy_bits(data, start, bits);
        r.seek(start + bits);
        self.frame_length_type = r.read(3)?;
        match self.frame_length_type {
            0 => {
                r.read(8)?; // latmBufferFullness
            }
            1 => self.frame_length = r.read(9)? as usize,
            3..=5 => {
                r.read(6)?;
            }
            6 | 7 => {
                r.read(1)?;
            }
            _ => {}
        }
        if r.read(1)? != 0 {
            // other data
            if version == 1 {
                latm_value(r)?;
            } else {
                while r.read(9)? & 0x100 != 0 {}
            }
        }
        if r.read(1)? != 0 {
            r.read(8)?; // crcCheckSum
        }
        Ok(())
    }

    /// The raw AAC frames of one AudioMuxElement. Empty while no configuration has
    /// been seen.
    pub(crate) fn mux_element(&mut self, data: &[u8]) -> Result<Vec<Vec<u8>>> {
        let mut r = BitReader::new(data);
        let same_config = r.read(1)? != 0;
        if !same_config {
            self.stream_mux_config(&mut r, data)?;
        } else if self.asc.is_empty() {
            return Ok(Vec::new());
        }
        let mut frames = Vec::new();
        for _ in 0..=self.sub_frames {
            let bytes = match self.frame_length_type {
                0 => {
                    let mut n = 0usize;
                    loop {
                        let v = r.read(8)? as usize;
                        n += v;
                        if v != 255 {
                            break n;
                        }
                    }
                }
                1 => self.frame_length,
                _ => return Err(Error::unsupported("aac: LATM frame length type is not supported")),
            };
            if bytes * 8 > r.bits_left() {
                return Err(Error::invalid("aac: incomplete LATM frame"));
            }
            frames.push(copy_bits(data, r.position(), bytes * 8));
            r.skip(bytes * 8);
        }
        Ok(frames)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fffmpeg_core::bits::BitWriter;

    fn mux_element(version: u32, config: bool, asc: &[u8], asc_bits: u32, payload: &[u8]) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.put(1, !config as u32);
        if config {
            w.put(1, version);
            if version == 1 {
                w.put(1, 0); // audioMuxVersionA
                w.put(2, 0);
                w.put(8, 0xff); // taraBufferFullness
            }
            w.put(1, 1); // allStreamsSameTimeFraming
            w.put(6, 0); // numSubFrames
            w.put(4, 0); // numProgram
            w.put(3, 0); // numLayer
            if version == 1 {
                w.put(2, 0);
                w.put(8, asc_bits);
            }
            let mut left = asc_bits;
            for &b in asc {
                let n = left.min(8);
                w.put(n, (b >> (8 - n)) as u32);
                left -= n;
            }
            w.put(3, 0); // frameLengthType
            w.put(8, 0xff); // latmBufferFullness
            w.put(1, 0); // otherDataPresent
            w.put(1, 0); // crcCheckPresent
        }
        let mut n = payload.len();
        while n >= 255 {
            w.put(8, 255);
            n -= 255;
        }
        w.put(8, n as u32);
        for &b in payload {
            w.put(8, b as u32);
        }
        w.finish()
    }

    fn loas(body: &[u8]) -> Vec<u8> {
        let mut out = vec![0x56, 0xe0 | (body.len() >> 8) as u8, body.len() as u8];
        out.extend_from_slice(body);
        out
    }

    #[test]
    fn mux_elements_give_config_and_payload() {
        let payload: Vec<u8> = (0..300u32).map(|i| (i * 37 + 11) as u8).collect();
        // AAC-LC, 48 kHz, stereo: 16 bits; with a sync extension (only countable with
        // audioMuxVersion 1): 5 bytes
        for (version, asc, bits) in
            [(0u32, vec![0x11u8, 0x90], 16u32), (1, vec![0x11, 0x90], 16), (1, vec![0x13, 0x10, 0x56, 0xe5, 0x98], 37)]
        {
            let mut st = LatmState::default();
            // no configuration yet: nothing comes out
            let early = mux_element(version, false, &asc, bits, &payload);
            assert!(st.mux_element(&early).unwrap().is_empty());
            let first = mux_element(version, true, &asc, bits, &payload);
            let mut stream = loas(&first);
            stream.extend(loas(&early));
            let frames = loas_frames(&stream).unwrap();
            assert_eq!(frames.len(), 2);
            for f in frames {
                assert_eq!(st.mux_element(f).unwrap(), vec![payload.clone()]);
                assert_eq!(st.asc.len(), bits.div_ceil(8) as usize);
                assert_eq!(st.asc[..2], asc[..2]);
            }
        }
        assert!(loas_frames(&[0x56, 0xe0, 5, 1, 2]).is_none());
        assert!(loas_frames(&[0xff, 0xf1, 0, 0]).is_none());
        assert!(loas_frames(&[]).is_none());
    }
}
