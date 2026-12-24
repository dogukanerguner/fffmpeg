//! AV1 bitstream plumbing (AV1 specification §5.3–5.5 and the AV1-ISOBMFF binding):
//! OBU splitting, sequence header parsing and the `av1C` configuration record.
use fffmpeg_core::bits::BitReader;
use fffmpeg_core::{Error, Result};

pub const OBU_SEQUENCE_HEADER: u8 = 1;
pub const OBU_TEMPORAL_DELIMITER: u8 = 2;
pub const OBU_FRAME_HEADER: u8 = 3;
pub const OBU_TILE_GROUP: u8 = 4;
pub const OBU_METADATA: u8 = 5;
pub const OBU_FRAME: u8 = 6;
pub const OBU_REDUNDANT_FRAME_HEADER: u8 = 7;
pub const OBU_TILE_LIST: u8 = 8;
pub const OBU_PADDING: u8 = 15;

/// One OBU inside a low-overhead bitstream.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Obu<'a> {
    pub obu_type: u8,
    pub has_size_field: bool,
    /// Header bytes (1 or 2), without the size field.
    pub header: &'a [u8],
    pub payload: &'a [u8],
    /// The whole OBU as it appears in the stream.
    pub raw: &'a [u8],
}

/// Read an unsigned LEB128 value. Returns `(value, bytes consumed)`.
pub fn read_leb128(data: &[u8]) -> Result<(u64, usize)> {
    let mut value = 0u64;
    for (i, &b) in data.iter().take(8).enumerate() {
        value |= ((b & 0x7f) as u64) << (7 * i);
        if b & 0x80 == 0 {
            if value > u32::MAX as u64 {
                break;
            }
            return Ok((value, i + 1));
        }
    }
    Err(Error::invalid("AV1: bad leb128 value"))
}

/// Append an unsigned LEB128 value.
pub fn write_leb128(out: &mut Vec<u8>, mut value: u64) {
    loop {
        let b = (value & 0x7f) as u8;
        value >>= 7;
        if value == 0 {
            out.push(b);
            return;
        }
        out.push(b | 0x80);
    }
}

/// Split a temporal unit (or any run of OBUs in the low-overhead format).
pub fn split_obus(data: &[u8]) -> Result<Vec<Obu<'_>>> {
    let mut out = Vec::new();
    let mut pos = 0;
    while pos < data.len() {
        let b0 = data[pos];
        if b0 & 0x80 != 0 {
            return Err(Error::invalid("AV1: OBU forbidden bit is set"));
        }
        let obu_type = (b0 >> 3) & 0x0f;
        let has_ext = b0 & 0x04 != 0;
        let has_size_field = b0 & 0x02 != 0;
        let hdr_len = 1 + has_ext as usize;
        if pos + hdr_len > data.len() {
            return Err(Error::invalid("AV1: truncated OBU header"));
        }
        let (size, size_len) = if has_size_field {
            let (v, n) = read_leb128(&data[pos + hdr_len..])?;
            (v as usize, n)
        } else {
            // Without a size field the OBU runs to the end of the data.
            (data.len() - pos - hdr_len, 0)
        };
        let start = pos + hdr_len + size_len;
        let end = start
            .checked_add(size)
            .filter(|&e| e <= data.len())
            .ok_or_else(|| Error::invalid("AV1: OBU exceeds the packet"))?;
        out.push(Obu {
            obu_type,
            has_size_field,
            header: &data[pos..pos + hdr_len],
            payload: &data[start..end],
            raw: &data[pos..end],
        });
        pos = end;
    }
    Ok(out)
}

/// Serialise an OBU with a size field (the form containers and `av1C` require).
pub fn write_obu_with_size(out: &mut Vec<u8>, obu: &Obu<'_>) {
    out.push(obu.header[0] | 0x02);
    out.extend_from_slice(&obu.header[1..]);
    write_leb128(out, obu.payload.len() as u64);
    out.extend_from_slice(obu.payload);
}

/// Remove temporal delimiters (and padding) – the form MP4 and Matroska store.
/// Every remaining OBU gets a size field.
pub fn strip_temporal_delimiters(data: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len());
    for obu in split_obus(data)? {
        if obu.obu_type == OBU_TEMPORAL_DELIMITER || obu.obu_type == OBU_PADDING {
            continue;
        }
        if obu.has_size_field {
            out.extend_from_slice(obu.raw);
        } else {
            write_obu_with_size(&mut out, &obu);
        }
    }
    Ok(out)
}

/// The first sequence header OBU of `data`, if any.
pub fn find_sequence_header(data: &[u8]) -> Option<Obu<'_>> {
    split_obus(data).ok()?.into_iter().find(|o| o.obu_type == OBU_SEQUENCE_HEADER)
}

/// Fields of a sequence header OBU.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SequenceHeader {
    pub profile: u8,
    pub still_picture: bool,
    pub level: u8,
    pub tier: u8,
    pub bit_depth: u8,
    pub monochrome: bool,
    pub subsampling_x: bool,
    pub subsampling_y: bool,
    pub chroma_sample_position: u8,
    pub max_width: usize,
    pub max_height: usize,
    pub color_primaries: u8,
    pub transfer_characteristics: u8,
    pub matrix_coefficients: u8,
    pub full_range: bool,
    /// `initial_display_delay_minus_1` of operating point 0, when signalled.
    pub initial_display_delay_minus_1: Option<u8>,
    pub film_grain_params_present: bool,
}

/// Parse the payload of a sequence header OBU.
pub fn parse_sequence_header(payload: &[u8]) -> Result<SequenceHeader> {
    let mut r = BitReader::new(payload);
    let mut s = SequenceHeader { profile: r.read(3)? as u8, ..Default::default() };
    if s.profile > 2 {
        return Err(Error::invalid("AV1: reserved seq_profile"));
    }
    s.still_picture = r.read_bit()?;
    let reduced = r.read_bit()?;
    if reduced {
        s.level = r.read(5)? as u8;
    } else {
        let mut decoder_model = false;
        let mut delay_len = 0;
        if r.read_bit()? {
            // timing_info
            r.read(32)?;
            r.read(32)?;
            if r.read_bit()? {
                // uvlc
                let mut zeros = 0;
                while !r.read_bit()? {
                    zeros += 1;
                    if zeros > 32 {
                        return Err(Error::invalid("AV1: bad uvlc"));
                    }
                }
                if zeros < 32 {
                    r.read(zeros)?;
                }
            }
            decoder_model = r.read_bit()?;
            if decoder_model {
                delay_len = r.read(5)? + 1;
                r.read(32)?;
                r.read(10)?;
            }
        }
        let display_delay = r.read_bit()?;
        let ops = r.read(5)? + 1;
        for i in 0..ops {
            r.read(12)?;
            let level = r.read(5)? as u8;
            let tier = if level > 7 { r.read(1)? as u8 } else { 0 };
            if i == 0 {
                s.level = level;
                s.tier = tier;
            }
            if decoder_model && r.read_bit()? {
                r.read_u64(delay_len)?;
                r.read_u64(delay_len)?;
                r.read_bit()?;
            }
            if display_delay && r.read_bit()? {
                let d = r.read(4)? as u8;
                if i == 0 {
                    s.initial_display_delay_minus_1 = Some(d);
                }
            }
        }
    }
    let wbits = r.read(4)? + 1;
    let hbits = r.read(4)? + 1;
    s.max_width = r.read(wbits)? as usize + 1;
    s.max_height = r.read(hbits)? as usize + 1;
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
        let force_sct = if r.read_bit()? { 2 } else { r.read(1)? };
        if force_sct > 0 && !r.read_bit()? {
            r.read(1)?; // seq_force_integer_mv
        }
        if order_hint {
            r.read(3)?;
        }
    }
    r.read(3)?; // superres, cdef, restoration
                // color_config()
    let high_bitdepth = r.read_bit()?;
    s.bit_depth = if s.profile == 2 && high_bitdepth {
        if r.read_bit()? {
            12
        } else {
            10
        }
    } else if high_bitdepth {
        10
    } else {
        8
    };
    s.monochrome = if s.profile == 1 { false } else { r.read_bit()? };
    if r.read_bit()? {
        s.color_primaries = r.read(8)? as u8;
        s.transfer_characteristics = r.read(8)? as u8;
        s.matrix_coefficients = r.read(8)? as u8;
    } else {
        s.color_primaries = 2;
        s.transfer_characteristics = 2;
        s.matrix_coefficients = 2;
    }
    if s.monochrome {
        s.full_range = r.read_bit()?;
        s.subsampling_x = true;
        s.subsampling_y = true;
    } else if s.color_primaries == 1 && s.transfer_characteristics == 13 && s.matrix_coefficients == 0 {
        s.full_range = true;
    } else {
        s.full_range = r.read_bit()?;
        match s.profile {
            0 => {
                s.subsampling_x = true;
                s.subsampling_y = true;
            }
            1 => {}
            _ => {
                if s.bit_depth == 12 {
                    s.subsampling_x = r.read_bit()?;
                    s.subsampling_y = if s.subsampling_x { r.read_bit()? } else { false };
                } else {
                    s.subsampling_x = true;
                }
            }
        }
        if s.subsampling_x && s.subsampling_y {
            s.chroma_sample_position = r.read(2)? as u8;
        }
    }
    if !s.monochrome {
        r.read_bit()?; // separate_uv_delta_q
    }
    s.film_grain_params_present = r.read_bit()?;
    Ok(s)
}

/// Build an `av1C` record (`AV1CodecConfigurationRecord`) whose `configOBUs` hold the
/// given sequence header OBU.
pub fn build_av1c(seq_obu: &Obu<'_>) -> Result<Vec<u8>> {
    if seq_obu.obu_type != OBU_SEQUENCE_HEADER {
        return Err(Error::invalid("AV1: not a sequence header OBU"));
    }
    let s = parse_sequence_header(seq_obu.payload)?;
    let mut out = Vec::with_capacity(4 + seq_obu.raw.len() + 2);
    out.push(0x81); // marker + version 1
    out.push((s.profile << 5) | (s.level & 0x1f));
    out.push(
        (s.tier << 7)
            | (((s.bit_depth > 8) as u8) << 6)
            | (((s.bit_depth == 12) as u8) << 5)
            | ((s.monochrome as u8) << 4)
            | ((s.subsampling_x as u8) << 3)
            | ((s.subsampling_y as u8) << 2)
            | (s.chroma_sample_position & 3),
    );
    out.push(match s.initial_display_delay_minus_1 {
        Some(d) => 0x10 | (d & 0x0f),
        None => 0,
    });
    write_obu_with_size(&mut out, seq_obu);
    Ok(out)
}

/// The OBUs stored in codec extradata: the `configOBUs` of an `av1C` record, or the
/// extradata itself when it is a bare run of OBUs.
pub fn config_obus(extradata: &[u8]) -> &[u8] {
    if extradata.len() >= 4 && extradata[0] == 0x81 {
        &extradata[4..]
    } else if extradata.first().is_some_and(|b| b & 0x81 == 0) && split_obus(extradata).is_ok() {
        extradata
    } else {
        &[]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leb128_round_trip() {
        for v in [0u64, 1, 127, 128, 300, 16383, 16384, 1 << 20, u32::MAX as u64] {
            let mut b = Vec::new();
            write_leb128(&mut b, v);
            assert_eq!(read_leb128(&b).unwrap(), (v, b.len()));
        }
        assert!(read_leb128(&[]).is_err());
        assert!(read_leb128(&[0x80, 0x80]).is_err());
        assert!(read_leb128(&[0xff; 12]).is_err());
    }

    #[test]
    fn split_and_strip() {
        // temporal delimiter, then a padding OBU with 3 payload bytes, then a metadata OBU without size.
        let tu = [0x12, 0x00, 0x7a, 0x03, 1, 2, 3, 0x28, 9, 9];
        let obus = split_obus(&tu).unwrap();
        assert_eq!(obus.len(), 3);
        assert_eq!(obus[0].obu_type, OBU_TEMPORAL_DELIMITER);
        assert_eq!(obus[1].obu_type, OBU_PADDING);
        assert_eq!(obus[1].payload, &[1, 2, 3]);
        assert_eq!(obus[2].obu_type, OBU_METADATA);
        assert!(!obus[2].has_size_field);
        assert_eq!(obus[2].payload, &[9, 9]);
        assert_eq!(strip_temporal_delimiters(&tu).unwrap(), vec![0x2a, 0x02, 9, 9]);
        // Malformed input fails cleanly.
        assert!(split_obus(&[0x80]).is_err());
        assert!(split_obus(&[0x12, 0x05, 0x00]).is_err());
        assert!(split_obus(&[0x16]).is_err());
    }

    #[test]
    fn garbage_sequence_headers_do_not_panic() {
        let mut seed = 0x1234_5678u32;
        for len in 0..64 {
            let v: Vec<u8> = (0..len)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 24) as u8
                })
                .collect();
            let _ = parse_sequence_header(&v);
            let _ = split_obus(&v);
            let _ = config_obus(&v);
        }
    }
}
