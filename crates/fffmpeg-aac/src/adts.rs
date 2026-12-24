//! Minimal ADTS framing helpers (used by tests, tools and for stream inspection).
use fffmpeg_core::h26x::AAC_SAMPLE_RATES;

/// Build the 7 byte ADTS header for one raw AAC-LC frame of `payload_len` bytes.
/// Returns `None` when the parameters cannot be expressed in ADTS.
pub fn adts_header(sample_rate: u32, channels: u8, payload_len: usize) -> Option<[u8; 7]> {
    let idx = AAC_SAMPLE_RATES.iter().position(|&r| r == sample_rate)? as u8;
    let len = payload_len + 7;
    if len > 0x1fff || channels == 0 || channels > 7 {
        return None;
    }
    Some([
        0xff,
        0xf1, // MPEG-4, layer 0, no CRC
        (1 << 6) | (idx << 2) | (channels >> 2),
        ((channels & 3) << 6) | (len >> 11) as u8,
        (len >> 3) as u8,
        (((len & 7) as u8) << 5) | 0x1f,
        0xfc,
    ])
}

/// One parsed ADTS frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdtsFrame {
    /// Audio object type (2 = AAC-LC).
    pub object_type: u8,
    pub sample_rate: u32,
    pub channel_config: u8,
    /// Offset of the raw payload from the start of the header.
    pub header_len: usize,
    /// Total frame length including the header.
    pub frame_len: usize,
}

/// Parse the ADTS header at the start of `data`.
pub fn parse_adts(data: &[u8]) -> Option<AdtsFrame> {
    if data.len() < 7 || data[0] != 0xff || data[1] & 0xf6 != 0xf0 {
        return None;
    }
    let protection_absent = data[1] & 1;
    let object_type = (data[2] >> 6) + 1;
    let idx = ((data[2] >> 2) & 15) as usize;
    let sample_rate = *AAC_SAMPLE_RATES.get(idx)?;
    let channel_config = ((data[2] & 1) << 2) | (data[3] >> 6);
    let frame_len = ((data[3] as usize & 3) << 11) | (data[4] as usize) << 3 | (data[5] as usize >> 5);
    let header_len = if protection_absent == 1 { 7 } else { 9 };
    if frame_len < header_len {
        return None;
    }
    Some(AdtsFrame { object_type, sample_rate, channel_config, header_len, frame_len })
}
