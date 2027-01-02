//! EBML (RFC 8794) primitives: element ids, variable length integers, an in-memory
//! element iterator for the demuxer and an element builder for the muxer.
use fffmpeg_core::{Error, Input, Result};

/// Element ids used by Matroska (RFC 9559), including their length marker bits.
pub mod id {
    pub const EBML: u32 = 0x1A45_DFA3;
    pub const EBML_VERSION: u32 = 0x4286;
    pub const EBML_READ_VERSION: u32 = 0x42F7;
    pub const EBML_MAX_ID_LENGTH: u32 = 0x42F2;
    pub const EBML_MAX_SIZE_LENGTH: u32 = 0x42F3;
    pub const DOC_TYPE: u32 = 0x4282;
    pub const DOC_TYPE_VERSION: u32 = 0x4287;
    pub const DOC_TYPE_READ_VERSION: u32 = 0x4285;
    pub const VOID: u32 = 0xEC;
    pub const CRC32: u32 = 0xBF;

    pub const SEGMENT: u32 = 0x1853_8067;

    pub const SEEK_HEAD: u32 = 0x114D_9B74;
    pub const SEEK: u32 = 0x4DBB;
    pub const SEEK_ID: u32 = 0x53AB;
    pub const SEEK_POSITION: u32 = 0x53AC;

    pub const INFO: u32 = 0x1549_A966;
    pub const TIMESTAMP_SCALE: u32 = 0x2A_D7B1;
    pub const DURATION: u32 = 0x4489;
    pub const DATE_UTC: u32 = 0x4461;
    pub const TITLE: u32 = 0x7BA9;
    pub const MUXING_APP: u32 = 0x4D80;
    pub const WRITING_APP: u32 = 0x5741;

    pub const CLUSTER: u32 = 0x1F43_B675;
    pub const TIMESTAMP: u32 = 0xE7;
    pub const POSITION: u32 = 0xA7;
    pub const PREV_SIZE: u32 = 0xAB;
    pub const SIMPLE_BLOCK: u32 = 0xA3;
    pub const BLOCK_GROUP: u32 = 0xA0;
    pub const BLOCK: u32 = 0xA1;
    pub const BLOCK_DURATION: u32 = 0x9B;
    pub const REFERENCE_BLOCK: u32 = 0xFB;
    pub const DISCARD_PADDING: u32 = 0x75A2;
    pub const BLOCK_ADDITIONS: u32 = 0x75A1;
    pub const BLOCK_MORE: u32 = 0xA6;
    pub const BLOCK_ADD_ID: u32 = 0xEE;
    pub const BLOCK_ADDITIONAL: u32 = 0xA5;
    pub const ALPHA_MODE: u32 = 0x53C0;
    pub const CODEC_STATE: u32 = 0xA4;
    pub const ENCRYPTED_BLOCK: u32 = 0xAF;
    pub const SILENT_TRACKS: u32 = 0x5854;

    pub const TRACKS: u32 = 0x1654_AE6B;
    pub const TRACK_ENTRY: u32 = 0xAE;
    pub const TRACK_NUMBER: u32 = 0xD7;
    pub const TRACK_UID: u32 = 0x73C5;
    pub const TRACK_TYPE: u32 = 0x83;
    pub const FLAG_ENABLED: u32 = 0xB9;
    pub const FLAG_DEFAULT: u32 = 0x88;
    pub const FLAG_FORCED: u32 = 0x55AA;
    pub const FLAG_HEARING_IMPAIRED: u32 = 0x55AB;
    pub const FLAG_VISUAL_IMPAIRED: u32 = 0x55AC;
    pub const FLAG_TEXT_DESCRIPTIONS: u32 = 0x55AD;
    pub const FLAG_ORIGINAL: u32 = 0x55AE;
    pub const FLAG_COMMENTARY: u32 = 0x55AF;
    pub const FLAG_LACING: u32 = 0x9C;
    pub const DEFAULT_DURATION: u32 = 0x23_E383;
    pub const NAME: u32 = 0x536E;
    pub const LANGUAGE: u32 = 0x22_B59C;
    pub const LANGUAGE_BCP47: u32 = 0x22_B59D;
    pub const CODEC_ID: u32 = 0x86;
    pub const CODEC_PRIVATE: u32 = 0x63A2;
    pub const CODEC_NAME: u32 = 0x25_8688;
    pub const CODEC_DELAY: u32 = 0x56AA;
    pub const SEEK_PRE_ROLL: u32 = 0x56BB;
    pub const VIDEO: u32 = 0xE0;
    pub const FLAG_INTERLACED: u32 = 0x9A;
    pub const FIELD_ORDER: u32 = 0x9D;
    pub const PIXEL_WIDTH: u32 = 0xB0;
    pub const PIXEL_HEIGHT: u32 = 0xBA;
    pub const DISPLAY_WIDTH: u32 = 0x54B0;
    pub const DISPLAY_HEIGHT: u32 = 0x54BA;
    pub const DISPLAY_UNIT: u32 = 0x54B2;
    pub const PROJECTION: u32 = 0x7670;
    pub const PROJECTION_POSE_YAW: u32 = 0x7673;
    pub const PROJECTION_POSE_ROLL: u32 = 0x7675;
    pub const UNCOMPRESSED_FOURCC: u32 = 0x2E_B524;
    pub const COLOUR: u32 = 0x55B0;
    pub const MATRIX_COEFFICIENTS: u32 = 0x55B1;
    pub const RANGE: u32 = 0x55B9;
    pub const TRANSFER_CHARACTERISTICS: u32 = 0x55BA;
    pub const PRIMARIES: u32 = 0x55BB;
    pub const MAX_CLL: u32 = 0x55BC;
    pub const MAX_FALL: u32 = 0x55BD;
    pub const MASTERING_METADATA: u32 = 0x55D0;
    /// Red, green, blue and white, x before y; then the most and the least light.
    pub const MASTERING: [u32; 10] = [0x55D1, 0x55D2, 0x55D3, 0x55D4, 0x55D5, 0x55D6, 0x55D7, 0x55D8, 0x55D9, 0x55DA];
    pub const BLOCK_ADDITION_MAPPING: u32 = 0x41E4;
    pub const BLOCK_ADD_ID_NAME: u32 = 0x41A4;
    pub const BLOCK_ADD_ID_TYPE: u32 = 0x41E7;
    pub const BLOCK_ADD_ID_EXTRA_DATA: u32 = 0x41ED;
    pub const AUDIO: u32 = 0xE1;
    pub const SAMPLING_FREQUENCY: u32 = 0xB5;
    pub const OUTPUT_SAMPLING_FREQUENCY: u32 = 0x78B5;
    pub const CHANNELS: u32 = 0x9F;
    pub const BIT_DEPTH: u32 = 0x6264;
    pub const CONTENT_ENCODINGS: u32 = 0x6D80;
    pub const CONTENT_ENCODING: u32 = 0x6240;
    pub const CONTENT_ENCODING_ORDER: u32 = 0x5031;
    pub const CONTENT_ENCODING_SCOPE: u32 = 0x5032;
    pub const CONTENT_ENCODING_TYPE: u32 = 0x5033;
    pub const CONTENT_COMPRESSION: u32 = 0x5034;
    pub const CONTENT_COMP_ALGO: u32 = 0x4254;
    pub const CONTENT_COMP_SETTINGS: u32 = 0x4255;
    pub const CONTENT_ENCRYPTION: u32 = 0x5035;

    pub const CUES: u32 = 0x1C53_BB6B;
    pub const CUE_POINT: u32 = 0xBB;
    pub const CUE_TIME: u32 = 0xB3;
    pub const CUE_TRACK_POSITIONS: u32 = 0xB7;
    pub const CUE_TRACK: u32 = 0xF7;
    pub const CUE_CLUSTER_POSITION: u32 = 0xF1;
    pub const CUE_RELATIVE_POSITION: u32 = 0xF0;
    pub const CUE_DURATION: u32 = 0xB2;

    pub const ATTACHMENTS: u32 = 0x1941_A469;
    pub const ATTACHED_FILE: u32 = 0x61A7;
    pub const FILE_DESCRIPTION: u32 = 0x467E;
    pub const FILE_NAME: u32 = 0x466E;
    pub const FILE_MIME_TYPE: u32 = 0x4660;
    pub const FILE_DATA: u32 = 0x465C;
    pub const FILE_UID: u32 = 0x46AE;

    pub const CHAPTERS: u32 = 0x1043_A770;
    pub const EDITION_ENTRY: u32 = 0x45B9;
    pub const EDITION_UID: u32 = 0x45BC;
    pub const EDITION_FLAG_DEFAULT: u32 = 0x45DB;
    pub const CHAPTER_ATOM: u32 = 0xB6;
    pub const CHAPTER_UID: u32 = 0x73C4;
    pub const CHAPTER_TIME_START: u32 = 0x91;
    pub const CHAPTER_TIME_END: u32 = 0x92;
    pub const CHAPTER_FLAG_HIDDEN: u32 = 0x98;
    pub const CHAPTER_FLAG_ENABLED: u32 = 0x4598;
    pub const CHAPTER_DISPLAY: u32 = 0x80;
    pub const CHAP_STRING: u32 = 0x85;
    pub const CHAP_LANGUAGE: u32 = 0x437C;

    pub const TAGS: u32 = 0x1254_C367;
    pub const TAG: u32 = 0x7373;
    pub const TARGETS: u32 = 0x63C0;
    pub const TARGET_TYPE_VALUE: u32 = 0x68CA;
    pub const TAG_TRACK_UID: u32 = 0x63C5;
    pub const TAG_EDITION_UID: u32 = 0x63C9;
    pub const TAG_CHAPTER_UID: u32 = 0x63C4;
    pub const TAG_ATTACHMENT_UID: u32 = 0x63C6;
    pub const SIMPLE_TAG: u32 = 0x67C8;
    pub const TAG_NAME: u32 = 0x45A3;
    pub const TAG_LANGUAGE: u32 = 0x447A;
    pub const TAG_DEFAULT: u32 = 0x4484;
    pub const TAG_STRING: u32 = 0x4487;
}

/// Marker for "unknown size" element data sizes.
pub const UNKNOWN_SIZE: u64 = u64::MAX;

// ---------------------------------------------------------------------------------
// Reading from an `Input`
// ---------------------------------------------------------------------------------

/// Read an element id (1..=4 bytes, marker bits kept). `Err(Eof)` at a clean end.
pub fn read_id(input: &mut Input) -> Result<u32> {
    let b0 = input.read_u8()?;
    let len = b0.leading_zeros() as usize + 1;
    if len > 4 {
        return Err(Error::invalid("EBML element id longer than 4 bytes"));
    }
    let mut v = b0 as u32;
    for _ in 1..len {
        v = (v << 8) | input.read_u8()? as u32;
    }
    Ok(v)
}

/// Read an element data size (1..=8 bytes). All-ones means [`UNKNOWN_SIZE`].
pub fn read_size(input: &mut Input) -> Result<u64> {
    let b0 = input.read_u8()?;
    if b0 == 0 {
        return Err(Error::invalid("EBML size longer than 8 bytes"));
    }
    let len = b0.leading_zeros() + 1;
    let mut v = (b0 as u64) & (0xffu64 >> len);
    for _ in 1..len {
        v = (v << 8) | input.read_u8()? as u64;
    }
    if v == (1u64 << (7 * len)) - 1 {
        return Ok(UNKNOWN_SIZE);
    }
    Ok(v)
}

// ---------------------------------------------------------------------------------
// Parsing from memory
// ---------------------------------------------------------------------------------

/// Parse a variable length integer from a slice: `(value without marker, length)`.
pub fn parse_vint(data: &[u8]) -> Option<(u64, usize)> {
    let b0 = *data.first()?;
    if b0 == 0 {
        return None;
    }
    let len = b0.leading_zeros() as usize + 1;
    if data.len() < len {
        return None;
    }
    let mut v = (b0 as u64) & (0xffu64 >> len);
    for &b in &data[1..len] {
        v = (v << 8) | b as u64;
    }
    Some((v, len))
}

/// Parse an element id from a slice: `(id with marker, length)`.
pub fn parse_id(data: &[u8]) -> Option<(u32, usize)> {
    let b0 = *data.first()?;
    let len = b0.leading_zeros() as usize + 1;
    if len > 4 || data.len() < len {
        return None;
    }
    let mut v = 0u32;
    for &b in &data[..len] {
        v = (v << 8) | b as u32;
    }
    Some((v, len))
}

/// Iterator over the child elements of a master element held in memory.
/// Stops silently at the first malformed child (lenient, never panics).
pub struct Elements<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Elements<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Elements { data, pos: 0 }
    }
}

impl<'a> Iterator for Elements<'a> {
    type Item = (u32, &'a [u8]);
    fn next(&mut self) -> Option<(u32, &'a [u8])> {
        let rest = self.data.get(self.pos..)?;
        if rest.is_empty() {
            return None;
        }
        let (id, il) = parse_id(rest)?;
        let (size, sl) = parse_vint(&rest[il..])?;
        let start = il + sl;
        let unknown = size == (1u64 << (7 * sl)) - 1;
        let avail = rest.len() - start;
        let size = if unknown || size > avail as u64 { avail } else { size as usize };
        self.pos += start + size;
        Some((id, &rest[start..start + size]))
    }
}

/// Unsigned integer element payload (0..=8 bytes, longer payloads use the last 8).
pub fn get_uint(d: &[u8]) -> u64 {
    let d = if d.len() > 8 { &d[d.len() - 8..] } else { d };
    d.iter().fold(0u64, |a, &b| (a << 8) | b as u64)
}

/// Signed integer element payload.
pub fn get_sint(d: &[u8]) -> i64 {
    if d.is_empty() {
        return 0;
    }
    let d = if d.len() > 8 { &d[d.len() - 8..] } else { d };
    let mut v = if d[0] & 0x80 != 0 { -1i64 } else { 0 };
    for &b in d {
        v = (v << 8) | b as i64;
    }
    v
}

/// Float element payload (4 or 8 bytes; anything else is 0).
pub fn get_float(d: &[u8]) -> f64 {
    match d.len() {
        4 => f32::from_be_bytes([d[0], d[1], d[2], d[3]]) as f64,
        8 => f64::from_be_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]]),
        _ => 0.0,
    }
}

/// String / UTF-8 element payload (terminated at the first NUL).
pub fn get_string(d: &[u8]) -> String {
    let end = d.iter().position(|&b| b == 0).unwrap_or(d.len());
    String::from_utf8_lossy(&d[..end]).into_owned()
}

// ---------------------------------------------------------------------------------
// Writing
// ---------------------------------------------------------------------------------

/// Append an element id.
pub fn put_id(out: &mut Vec<u8>, id: u32) {
    let b = id.to_be_bytes();
    let skip = (id.leading_zeros() / 8) as usize;
    out.extend_from_slice(&b[skip.min(3)..]);
}

/// Number of bytes the shortest size encoding of `size` takes.
pub fn size_len(size: u64) -> usize {
    let mut len = 1;
    // the all-ones pattern is reserved for "unknown"
    while len < 8 && size >= (1u64 << (7 * len)) - 1 {
        len += 1;
    }
    len
}

/// Append a data size using exactly `len` bytes.
pub fn put_size_len(out: &mut Vec<u8>, size: u64, len: usize) {
    let len = len.clamp(1, 8);
    let v = size | (1u64 << (7 * len));
    out.extend_from_slice(&v.to_be_bytes()[8 - len..]);
}

/// Append a data size (shortest form).
pub fn put_size(out: &mut Vec<u8>, size: u64) {
    put_size_len(out, size, size_len(size));
}

/// Append the 8 byte "unknown size" marker.
pub fn put_unknown_size(out: &mut Vec<u8>) {
    out.extend_from_slice(&[0x01, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]);
}

pub fn put_binary(out: &mut Vec<u8>, id: u32, data: &[u8]) {
    put_id(out, id);
    put_size(out, data.len() as u64);
    out.extend_from_slice(data);
}

pub fn put_uint(out: &mut Vec<u8>, id: u32, v: u64) {
    let bytes = (64 - v.leading_zeros() as usize).div_ceil(8).max(1);
    put_id(out, id);
    put_size(out, bytes as u64);
    out.extend_from_slice(&v.to_be_bytes()[8 - bytes..]);
}

/// Unsigned integer with a fixed 8 byte payload (for values patched later).
pub fn put_uint8(out: &mut Vec<u8>, id: u32, v: u64) {
    put_id(out, id);
    put_size(out, 8);
    out.extend_from_slice(&v.to_be_bytes());
}

pub fn put_sint(out: &mut Vec<u8>, id: u32, v: i64) {
    let mut bytes = 8;
    while bytes > 1 {
        let shifted = v >> ((bytes - 1) * 8 - 1);
        if shifted == 0 || shifted == -1 {
            bytes -= 1;
        } else {
            break;
        }
    }
    put_id(out, id);
    put_size(out, bytes as u64);
    out.extend_from_slice(&v.to_be_bytes()[8 - bytes..]);
}

pub fn put_float(out: &mut Vec<u8>, id: u32, v: f64) {
    put_id(out, id);
    put_size(out, 8);
    out.extend_from_slice(&v.to_be_bytes());
}

pub fn put_string(out: &mut Vec<u8>, id: u32, s: &str) {
    put_binary(out, id, s.as_bytes());
}

/// Append a master element whose children are produced by `f`.
pub fn put_master(out: &mut Vec<u8>, id: u32, f: impl FnOnce(&mut Vec<u8>)) {
    let mut body = Vec::new();
    f(&mut body);
    put_binary(out, id, &body);
}

/// Start a master element with a fixed 4 byte size field; children are appended
/// directly to `out` (so their absolute offsets are stable). Finish with [`end_master`].
pub fn begin_master(out: &mut Vec<u8>, id: u32) -> usize {
    put_id(out, id);
    let mark = out.len();
    out.extend_from_slice(&[0x10, 0, 0, 0]);
    mark
}

pub fn end_master(out: &mut [u8], mark: usize) {
    let size = (out.len() - mark - 4) as u64;
    debug_assert!(size < (1 << 28) - 1);
    let v = (size as u32 & 0x0fff_ffff) | 0x1000_0000;
    out[mark..mark + 4].copy_from_slice(&v.to_be_bytes());
}

/// Append a Void element occupying exactly `total` bytes (`total >= 2`).
pub fn put_void(out: &mut Vec<u8>, total: usize) {
    debug_assert!(total >= 2);
    out.push(id::VOID as u8);
    if total < 10 {
        put_size_len(out, (total - 2) as u64, 1);
        out.resize(out.len() + total - 2, 0);
    } else {
        put_size_len(out, (total - 9) as u64, 8);
        out.resize(out.len() + total - 9, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vint_roundtrip() {
        for &v in &[0u64, 1, 126, 127, 128, 16382, 16383, 16384, 0x1f_ffff, 0x20_0000, 1 << 40, (1 << 56) - 2] {
            let mut b = Vec::new();
            put_size(&mut b, v);
            let (r, l) = parse_vint(&b).unwrap();
            assert_eq!(l, b.len());
            assert_eq!(r, v, "value {v}");
            let mut inp = Input::from_memory(b, "m");
            assert_eq!(read_size(&mut inp).unwrap(), v);
        }
        // 127 must not use the reserved one byte all-ones form
        assert_eq!(size_len(127), 2);
        let mut inp = Input::from_memory(vec![0xff], "m");
        assert_eq!(read_size(&mut inp).unwrap(), UNKNOWN_SIZE);
        let mut inp = Input::from_memory(vec![0x01, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff], "m");
        assert_eq!(read_size(&mut inp).unwrap(), UNKNOWN_SIZE);
    }

    #[test]
    fn ids_and_scalars() {
        let mut b = Vec::new();
        put_uint(&mut b, id::TRACK_NUMBER, 5);
        put_sint(&mut b, id::REFERENCE_BLOCK, -129);
        put_float(&mut b, id::DURATION, 1234.5);
        put_string(&mut b, id::DOC_TYPE, "matroska");
        put_master(&mut b, id::SEGMENT, |m| put_uint(m, id::TIMESTAMP_SCALE, 1_000_000));
        let m = begin_master(&mut b, id::CLUSTER);
        put_uint(&mut b, id::TIMESTAMP, 0);
        end_master(&mut b, m);
        put_void(&mut b, 2);
        put_void(&mut b, 9);
        put_void(&mut b, 100);
        let v: Vec<_> = Elements::new(&b).collect();
        assert_eq!(v.len(), 9);
        assert_eq!((v[0].0, get_uint(v[0].1)), (id::TRACK_NUMBER, 5));
        assert_eq!((v[1].0, get_sint(v[1].1)), (id::REFERENCE_BLOCK, -129));
        assert_eq!((v[2].0, get_float(v[2].1)), (id::DURATION, 1234.5));
        assert_eq!((v[3].0, get_string(v[3].1).as_str()), (id::DOC_TYPE, "matroska"));
        assert_eq!(v[4].0, id::SEGMENT);
        let inner: Vec<_> = Elements::new(v[4].1).collect();
        assert_eq!(get_uint(inner[0].1), 1_000_000);
        assert_eq!(v[5].0, id::CLUSTER);
        assert_eq!(v[5].1.len(), 3);
        assert_eq!(v[6].1.len(), 0);
        assert_eq!(v[7].1.len(), 7);
        assert_eq!(v[8].1.len(), 91);
        for x in [-1i64, 0, 1, 127, 128, -128, -129, 32767, -32768, i64::MIN, i64::MAX] {
            let mut b = Vec::new();
            put_sint(&mut b, id::REFERENCE_BLOCK, x);
            let (_, d) = Elements::new(&b).next().unwrap();
            assert_eq!(get_sint(d), x);
        }
    }

    #[test]
    fn malformed_does_not_panic() {
        let junk = [0x00u8, 0xff, 0x1a, 0x45, 0xdf, 0xa3, 0x01, 0x00];
        for i in 0..junk.len() {
            let _ = Elements::new(&junk[i..]).count();
        }
        // size larger than the buffer is clamped
        let v: Vec<_> = Elements::new(&[0xA3, 0x90, 1, 2]).collect();
        assert_eq!(v[0].1, &[1, 2]);
    }
}
