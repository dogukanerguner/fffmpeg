//! MPEG-1/2/2.5 audio frame header parsing (ISO/IEC 11172-3 §2.4.1, 13818-3 §2.4.1).
#![allow(dead_code)]

/// The fields of a 4-byte MPEG audio frame header that the bridges need.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MpaHeader {
    /// 1, 2 or 3.
    pub layer: u8,
    /// 1 = MPEG-1, 2 = MPEG-2 (LSF), 25 = MPEG-2.5.
    pub version: u8,
    pub sample_rate: u32,
    pub channels: u16,
    /// Bits per second; 0 for free format.
    pub bit_rate: u32,
    /// Samples per channel in this frame.
    pub samples: usize,
    /// Total frame length in bytes including the header; 0 for free format.
    pub frame_len: usize,
    /// Bytes of side information following the header (and CRC), layer 3 only.
    pub side_info_len: usize,
    pub has_crc: bool,
}

const BITRATES: [[u16; 15]; 5] = [
    // MPEG-1 layer 1, 2, 3
    [0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448],
    [0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384],
    [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320],
    // MPEG-2 / 2.5 layer 1, layers 2 & 3
    [0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256],
    [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
];

impl MpaHeader {
    /// Parse the header at the start of `data`. `None` when it is not a valid header.
    pub(crate) fn parse(data: &[u8]) -> Option<MpaHeader> {
        if data.len() < 4 || data[0] != 0xff || data[1] & 0xe0 != 0xe0 {
            return None;
        }
        let version = match (data[1] >> 3) & 3 {
            0 => 25,
            2 => 2,
            3 => 1,
            _ => return None,
        };
        let layer = match (data[1] >> 1) & 3 {
            1 => 3,
            2 => 2,
            3 => 1,
            _ => return None,
        };
        let has_crc = data[1] & 1 == 0;
        let br_index = (data[2] >> 4) as usize;
        let sr_index = ((data[2] >> 2) & 3) as usize;
        if br_index == 15 || sr_index == 3 {
            return None;
        }
        let padding = ((data[2] >> 1) & 1) as usize;
        let base_rate = [44100u32, 48000, 32000][sr_index];
        let sample_rate = match version {
            1 => base_rate,
            2 => base_rate / 2,
            _ => base_rate / 4,
        };
        let row = match (version == 1, layer) {
            (true, l) => l as usize - 1,
            (false, 1) => 3,
            (false, _) => 4,
        };
        let bit_rate = BITRATES[row][br_index] as u32 * 1000;
        let samples = match (layer, version == 1) {
            (1, _) => 384,
            (2, _) | (3, true) => 1152,
            _ => 576,
        };
        let frame_len = if bit_rate == 0 {
            0
        } else if layer == 1 {
            (12 * bit_rate as usize / sample_rate as usize + padding) * 4
        } else {
            samples / 8 * bit_rate as usize / sample_rate as usize + padding
        };
        let mono = data[3] >> 6 == 3;
        let side_info_len = if layer != 3 {
            0
        } else {
            match (version == 1, mono) {
                (true, false) => 32,
                (true, true) | (false, false) => 17,
                (false, true) => 9,
            }
        };
        Some(MpaHeader {
            layer,
            version,
            sample_rate,
            channels: if mono { 1 } else { 2 },
            bit_rate,
            samples,
            frame_len,
            side_info_len,
            has_crc,
        })
    }

    /// Whether `frame` (a whole layer 3 frame starting with this header) is a
    /// Xing / Info / VBRI tag frame, which carries no audio.
    pub(crate) fn is_info_frame(&self, frame: &[u8]) -> bool {
        if self.layer != 3 {
            return false;
        }
        let off = 4 + if self.has_crc { 2 } else { 0 } + self.side_info_len;
        let tag = frame.get(off..off + 4);
        tag == Some(b"Xing".as_slice())
            || tag == Some(b"Info".as_slice())
            || frame.get(36..40) == Some(b"VBRI".as_slice())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_common_headers() {
        // MPEG-1 layer 3, 128 kb/s, 44.1 kHz, joint stereo, no padding.
        let h = MpaHeader::parse(&[0xff, 0xfb, 0x90, 0x64]).unwrap();
        assert_eq!((h.layer, h.version, h.sample_rate, h.channels), (3, 1, 44100, 2));
        assert_eq!((h.bit_rate, h.samples, h.frame_len, h.side_info_len), (128_000, 1152, 417, 32));
        // Same with padding.
        assert_eq!(MpaHeader::parse(&[0xff, 0xfb, 0x92, 0x64]).unwrap().frame_len, 418);
        // MPEG-2 layer 3, 64 kb/s, 22.05 kHz mono.
        let h = MpaHeader::parse(&[0xff, 0xf3, 0x80, 0xc4]).unwrap();
        assert_eq!((h.version, h.sample_rate, h.channels, h.samples, h.frame_len), (2, 22050, 1, 576, 208));
        // MPEG-2.5 layer 3, 16 kb/s, 8 kHz mono.
        let h = MpaHeader::parse(&[0xff, 0xe3, 0x28, 0xc4]).unwrap();
        assert_eq!((h.version, h.sample_rate, h.samples, h.frame_len), (25, 8000, 576, 144));
        // MPEG-1 layer 2, 192 kb/s, 48 kHz.
        let h = MpaHeader::parse(&[0xff, 0xfd, 0xa4, 0x04]).unwrap();
        assert_eq!((h.layer, h.sample_rate, h.samples, h.frame_len), (2, 48000, 1152, 576));
        // MPEG-1 layer 1, 256 kb/s, 32 kHz.
        let h = MpaHeader::parse(&[0xff, 0xff, 0x88, 0x04]).unwrap();
        assert_eq!((h.layer, h.sample_rate, h.samples, h.frame_len), (1, 32000, 384, 384));
    }

    #[test]
    fn rejects_garbage() {
        assert!(MpaHeader::parse(&[0xff, 0xfb, 0xf0, 0x00]).is_none()); // bad bit rate
        assert!(MpaHeader::parse(&[0xff, 0xfb, 0x9c, 0x00]).is_none()); // bad sample rate
        assert!(MpaHeader::parse(&[0xff, 0xe9, 0x90, 0x00]).is_none()); // reserved version
        assert!(MpaHeader::parse(&[0xff, 0xf9, 0x90, 0x00]).is_none()); // reserved layer
        assert!(MpaHeader::parse(&[0x00, 0xfb, 0x90, 0x00]).is_none());
        assert!(MpaHeader::parse(&[0xff, 0xfb]).is_none());
    }
}
