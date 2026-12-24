//! The little bit of AV1 OBU handling the bridge needs (AV1 specification §5.3–5.5):
//! dropping temporal delimiters and building an `av1C` record from the sequence header.
use fffmpeg_core::bits::BitReader;
use fffmpeg_core::{Error, Result};

const OBU_SEQUENCE_HEADER: u8 = 1;
const OBU_TEMPORAL_DELIMITER: u8 = 2;

/// One OBU inside a buffer: its type and the byte range it occupies (header included).
struct ObuSpan {
    obu_type: u8,
    start: usize,
    payload: usize,
    end: usize,
}

fn read_leb128(data: &[u8]) -> Result<(usize, usize)> {
    let mut value = 0u64;
    for (i, &b) in data.iter().take(8).enumerate() {
        value |= u64::from(b & 0x7f) << (7 * i);
        if b & 0x80 == 0 {
            if value > u64::from(u32::MAX) {
                break;
            }
            return Ok((value as usize, i + 1));
        }
    }
    Err(Error::invalid("AV1: bad leb128 value"))
}

fn next_obu(data: &[u8], start: usize) -> Result<ObuSpan> {
    let head = *data.get(start).ok_or_else(|| Error::invalid("AV1: truncated OBU"))?;
    if head & 0x80 != 0 {
        return Err(Error::invalid("AV1: forbidden bit set in OBU header"));
    }
    let obu_type = (head >> 3) & 0x0f;
    let mut pos = start + 1 + usize::from(head & 0x04 != 0);
    let size = if head & 0x02 != 0 {
        let (size, n) = read_leb128(data.get(pos..).unwrap_or(&[]))?;
        pos += n;
        size
    } else {
        data.len().saturating_sub(pos)
    };
    let end = pos.checked_add(size).filter(|&e| e <= data.len() && pos <= data.len());
    let end = end.ok_or_else(|| Error::invalid("AV1: OBU runs past the end of the packet"))?;
    Ok(ObuSpan { obu_type, start, payload: pos, end })
}

/// Copy a temporal unit, leaving out its temporal delimiter OBUs (the form MP4 and
/// Matroska store).
pub fn without_temporal_delimiters(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    let mut pos = 0;
    while pos < data.len() {
        let obu = next_obu(data, pos)?;
        if obu.obu_type != OBU_TEMPORAL_DELIMITER {
            out.extend_from_slice(&data[obu.start..obu.end]);
        }
        pos = obu.end;
    }
    Ok(out)
}

/// What an `av1C` record needs to know about the stream.
#[derive(Debug, Default, PartialEq, Eq)]
struct SeqInfo {
    profile: u8,
    level: u8,
    tier: u8,
    high_bitdepth: bool,
    twelve_bit: bool,
    monochrome: bool,
    subsampling_x: bool,
    subsampling_y: bool,
    chroma_sample_position: u8,
    initial_display_delay_minus_1: Option<u8>,
}

/// `uvlc()` of the AV1 specification (§4.10.3).
fn read_uvlc(r: &mut BitReader) -> Result<()> {
    let mut zeros = 0u32;
    while !r.read_bit()? {
        zeros += 1;
        if zeros > 32 {
            return Err(Error::invalid("AV1: bad uvlc value"));
        }
    }
    if zeros < 32 {
        r.read(zeros)?;
    }
    Ok(())
}

/// Parse a sequence header OBU payload (§5.5) as far as the color configuration.
fn parse_sequence_header(payload: &[u8]) -> Result<SeqInfo> {
    let mut r = BitReader::new(payload);
    let mut s = SeqInfo { profile: r.read(3)? as u8, ..SeqInfo::default() };
    let _still_picture = r.read_bit()?;
    let reduced = r.read_bit()?;
    if reduced {
        s.level = r.read(5)? as u8;
    } else {
        let mut decoder_model = false;
        let mut buffer_delay_bits = 0;
        if r.read_bit()? {
            // timing_info()
            r.read(32)?;
            r.read(32)?;
            if r.read_bit()? {
                read_uvlc(&mut r)?;
            }
            decoder_model = r.read_bit()?;
            if decoder_model {
                buffer_delay_bits = r.read(5)? + 1;
                r.read(32)?;
                r.read(10)?;
            }
        }
        let display_delay_present = r.read_bit()?;
        let points = r.read(5)? + 1;
        for i in 0..points {
            r.read(12)?; // operating_point_idc
            let level = r.read(5)? as u8;
            let tier = if level > 7 { r.read(1)? as u8 } else { 0 };
            if decoder_model && r.read_bit()? {
                r.read(buffer_delay_bits)?;
                r.read(buffer_delay_bits)?;
                r.read(1)?;
            }
            let delay = if display_delay_present && r.read_bit()? { Some(r.read(4)? as u8) } else { None };
            if i == 0 {
                s.level = level;
                s.tier = tier;
                s.initial_display_delay_minus_1 = delay;
            }
        }
    }
    let width_bits = r.read(4)? + 1;
    let height_bits = r.read(4)? + 1;
    r.read(width_bits)?;
    r.read(height_bits)?;
    if !reduced && r.read_bit()? {
        r.read(7)?; // frame id lengths
    }
    r.read(3)?; // use_128x128_superblock, enable_filter_intra, enable_intra_edge_filter
    if !reduced {
        r.read(4)?; // interintra, masked compound, warped motion, dual filter
        let order_hint = r.read_bit()?;
        if order_hint {
            r.read(2)?; // jnt_comp, ref_frame_mvs
        }
        let force_screen_content_tools = if r.read_bit()? { 2 } else { r.read(1)? };
        if force_screen_content_tools > 0 && !r.read_bit()? {
            r.read(1)?; // seq_force_integer_mv
        }
        if order_hint {
            r.read(3)?;
        }
    }
    r.read(3)?; // superres, cdef, restoration
                // color_config()
    s.high_bitdepth = r.read_bit()?;
    if s.profile == 2 && s.high_bitdepth {
        s.twelve_bit = r.read_bit()?;
    }
    s.monochrome = if s.profile == 1 { false } else { r.read_bit()? };
    let mut srgb = false;
    if r.read_bit()? {
        let (cp, tc, mc) = (r.read(8)?, r.read(8)?, r.read(8)?);
        srgb = cp == 1 && tc == 13 && mc == 0;
    }
    if s.monochrome {
        s.subsampling_x = true;
        s.subsampling_y = true;
    } else if srgb {
        // 4:4:4, nothing more to read
    } else {
        r.read(1)?; // color_range
        match s.profile {
            0 => (s.subsampling_x, s.subsampling_y) = (true, true),
            1 => {}
            _ if s.twelve_bit => {
                s.subsampling_x = r.read_bit()?;
                s.subsampling_y = s.subsampling_x && r.read_bit()?;
            }
            _ => s.subsampling_x = true,
        }
        if s.subsampling_x && s.subsampling_y {
            s.chroma_sample_position = r.read(2)? as u8;
        }
    }
    Ok(s)
}

/// Build an `av1C` record (`AV1CodecConfigurationRecord`) from the OBUs returned by
/// `svt_av1_enc_stream_header`; its `configOBUs` hold the sequence header.
pub fn build_av1c(stream_header: &[u8]) -> Result<Vec<u8>> {
    let mut pos = 0;
    while pos < stream_header.len() {
        let obu = next_obu(stream_header, pos)?;
        pos = obu.end;
        if obu.obu_type != OBU_SEQUENCE_HEADER {
            continue;
        }
        let payload = &stream_header[obu.payload..obu.end];
        let s = parse_sequence_header(payload)
            .map_err(|_| Error::invalid("libsvtav1: cannot parse the sequence header"))?;
        let mut out = Vec::with_capacity(payload.len() + 8);
        out.push(0x81); // marker + version 1
        out.push((s.profile << 5) | (s.level & 0x1f));
        out.push(
            (s.tier << 7)
                | (u8::from(s.high_bitdepth) << 6)
                | (u8::from(s.twelve_bit) << 5)
                | (u8::from(s.monochrome) << 4)
                | (u8::from(s.subsampling_x) << 3)
                | (u8::from(s.subsampling_y) << 2)
                | (s.chroma_sample_position & 3),
        );
        out.push(match s.initial_display_delay_minus_1 {
            Some(d) => 0x10 | (d & 0x0f),
            None => 0,
        });
        // configOBUs: the sequence header, always with a size field and no extension.
        out.push((OBU_SEQUENCE_HEADER << 3) | 0x02);
        let mut size = payload.len();
        loop {
            let byte = (size & 0x7f) as u8;
            size >>= 7;
            out.push(if size > 0 { byte | 0x80 } else { byte });
            if size == 0 {
                break;
            }
        }
        out.extend_from_slice(payload);
        return Ok(out);
    }
    Err(Error::invalid("libsvtav1: stream header has no sequence header OBU"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_delimiters_and_keeps_the_rest() {
        // TD, a 3 byte "frame" OBU (type 6), TD, a padding OBU with extension byte.
        let tu = [0x12, 0x00, 0x32, 0x03, 1, 2, 3, 0x12, 0x00, 0x7e, 0x00, 0x01, 9];
        let out = without_temporal_delimiters(&tu).unwrap();
        assert_eq!(out, [0x32, 0x03, 1, 2, 3, 0x7e, 0x00, 0x01, 9]);
        assert!(without_temporal_delimiters(&[]).unwrap().is_empty());
    }

    #[test]
    fn malformed_obus_are_errors_not_panics() {
        assert!(without_temporal_delimiters(&[0x32, 0x09, 1]).is_err());
        assert!(without_temporal_delimiters(&[0x92, 0x00]).is_err());
        assert!(without_temporal_delimiters(&[0x32, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]).is_err());
        assert!(without_temporal_delimiters(&[0x36]).is_err());
        assert!(build_av1c(&[0x12, 0x00]).is_err());
        assert!(build_av1c(&[0x0a, 0x01, 0x00]).is_err());
        for len in 0..12 {
            let _ = build_av1c(&[0x0a, 0x0b, 0, 0, 0, 0x42, 0xab, 0xbf, 0xc3, 0x71, 0xab, 0xe6, 0x01][..len]);
        }
    }
}
