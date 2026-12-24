//! MPEG audio (MP1 / MP2 / MP3) frame header parsing, used to re-frame audio chunks and
//! to derive stream parameters where the container is vague.
use fffmpeg_core::CodecId;

/// A decoded MPEG audio frame header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MpaHeader {
    /// 1, 2 or 3.
    pub layer: u8,
    pub sample_rate: u32,
    pub channels: u16,
    /// Bits per second.
    pub bit_rate: u32,
    /// Size of the whole frame in bytes, header included.
    pub frame_len: usize,
    /// Samples per channel in this frame.
    pub samples: u32,
}

impl MpaHeader {
    /// Parse the 4 header bytes. `None` when they are not a valid (non free-format) header.
    pub fn parse(h: &[u8]) -> Option<MpaHeader> {
        if h.len() < 4 || h[0] != 0xff || h[1] & 0xe0 != 0xe0 {
            return None;
        }
        let version = (h[1] >> 3) & 3; // 0 = 2.5, 2 = 2, 3 = 1
        let layer = 4 - ((h[1] >> 1) & 3);
        let br_idx = (h[2] >> 4) as usize;
        let sr_idx = ((h[2] >> 2) & 3) as usize;
        if version == 1 || layer == 4 || br_idx == 0 || br_idx == 15 || sr_idx == 3 {
            return None;
        }
        let padding = ((h[2] >> 1) & 1) as usize;
        const V1: [[u32; 14]; 3] = [
            [32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448],
            [32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384],
            [32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320],
        ];
        const V2: [[u32; 14]; 2] = [
            [32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256],
            [8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160],
        ];
        let mpeg1 = version == 3;
        let kbps = if mpeg1 { V1[layer as usize - 1][br_idx - 1] } else { V2[(layer > 1) as usize][br_idx - 1] };
        let sample_rate = [44100u32, 48000, 32000][sr_idx]
            >> if mpeg1 {
                0
            } else if version == 2 {
                1
            } else {
                2
            };
        let bit_rate = kbps * 1000;
        let (frame_len, samples) = match layer {
            1 => ((12 * bit_rate / sample_rate) as usize * 4 + padding * 4, 384),
            2 => ((144 * bit_rate / sample_rate) as usize + padding, 1152),
            _ if mpeg1 => ((144 * bit_rate / sample_rate) as usize + padding, 1152),
            _ => ((72 * bit_rate / sample_rate) as usize + padding, 576),
        };
        if frame_len < 4 {
            return None;
        }
        Some(MpaHeader {
            layer,
            sample_rate,
            channels: if h[3] >> 6 == 3 { 1 } else { 2 },
            bit_rate,
            frame_len,
            samples,
        })
    }

    pub fn codec(&self) -> CodecId {
        match self.layer {
            1 => CodecId::Mp1,
            2 => CodecId::Mp2,
            _ => CodecId::Mp3,
        }
    }
}

/// Splits an arbitrary chunking of an MPEG audio stream into whole frames.
#[derive(Default)]
pub struct MpaReframer {
    buf: Vec<u8>,
}

impl MpaReframer {
    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }
    pub fn clear(&mut self) {
        self.buf.clear();
    }
    pub fn push(&mut self, data: &[u8]) {
        self.buf.extend_from_slice(data);
    }
    /// The next complete frame, if one is buffered. Garbage between frames is dropped.
    pub fn next_frame(&mut self) -> Option<(Vec<u8>, MpaHeader)> {
        let mut i = 0;
        while i + 4 <= self.buf.len() {
            if let Some(h) = MpaHeader::parse(&self.buf[i..]) {
                if i + h.frame_len > self.buf.len() {
                    break; // wait for the rest
                }
                // Confirm with the next header when it is available.
                let next = &self.buf[i + h.frame_len..];
                if next.len() < 4 || MpaHeader::parse(next).is_some() {
                    let frame = self.buf[i..i + h.frame_len].to_vec();
                    self.buf.drain(..i + h.frame_len);
                    return Some((frame, h));
                }
            }
            i += 1;
        }
        if i > 0 {
            self.buf.drain(..i);
        }
        None
    }
    /// At the end of the stream: a last frame that could not be confirmed by a successor.
    pub fn flush(&mut self) -> Option<(Vec<u8>, MpaHeader)> {
        let h = MpaHeader::parse(&self.buf)?;
        if h.frame_len > self.buf.len() {
            self.buf.clear();
            return None;
        }
        let frame = self.buf[..h.frame_len].to_vec();
        self.buf.drain(..h.frame_len);
        Some((frame, h))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headers() {
        // MPEG-1 layer III, 128 kb/s, 44.1 kHz, stereo
        let h = MpaHeader::parse(&[0xff, 0xfb, 0x90, 0x00]).unwrap();
        assert_eq!(
            (h.layer, h.sample_rate, h.channels, h.bit_rate, h.frame_len, h.samples),
            (3, 44100, 2, 128000, 417, 1152)
        );
        // with padding, mono
        let h = MpaHeader::parse(&[0xff, 0xfb, 0x92, 0xc0]).unwrap();
        assert_eq!((h.frame_len, h.channels), (418, 1));
        // MPEG-2 layer III, 64 kb/s, 22.05 kHz
        let h = MpaHeader::parse(&[0xff, 0xf3, 0x80, 0xc0]).unwrap();
        assert_eq!((h.sample_rate, h.frame_len, h.samples), (22050, 208, 576));
        // MPEG-1 layer II, 192 kb/s, 48 kHz
        let h = MpaHeader::parse(&[0xff, 0xfd, 0xa4, 0x00]).unwrap();
        assert_eq!((h.layer, h.sample_rate, h.frame_len, h.codec()), (2, 48000, 576, CodecId::Mp2));
        assert!(MpaHeader::parse(&[0xff, 0xfb, 0xf0, 0x00]).is_none());
        assert!(MpaHeader::parse(&[0xff, 0xfb, 0x00, 0x00]).is_none());
        assert!(MpaHeader::parse(&[0x00, 0xfb, 0x90, 0x00]).is_none());
        assert!(MpaHeader::parse(&[0xff, 0xfb]).is_none());
    }

    #[test]
    fn reframe() {
        let mut frame = vec![0u8; 417];
        frame[..4].copy_from_slice(&[0xff, 0xfb, 0x90, 0x00]);
        let mut stream = vec![1, 2, 3]; // leading junk
        for _ in 0..3 {
            stream.extend_from_slice(&frame);
        }
        let mut r = MpaReframer::default();
        let mut got = 0;
        for chunk in stream.chunks(100) {
            r.push(chunk);
            while let Some((f, h)) = r.next_frame() {
                assert_eq!(f, frame);
                assert_eq!(h.samples, 1152);
                got += 1;
            }
        }
        // The last frame ends exactly at the end of the data: it is complete, too.
        assert_eq!(got, 3);
        assert!(r.is_empty());
        assert!(r.flush().is_none());
        // A frame followed by too few bytes to confirm it comes out of flush().
        r.push(&frame);
        r.push(&[0xff, 0xfb, 0x90, 0x00, 0, 0]);
        assert_eq!(r.next_frame().unwrap().0, frame);
        assert!(r.next_frame().is_none());
        assert!(r.flush().is_none());
    }
}
