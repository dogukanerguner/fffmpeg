//! CRC-32, Adler-32 and thin wrappers around the pure-Rust inflate / deflate engines.
use miniz_oxide::deflate::core::{
    compress_to_output, create_comp_flags_from_zip_params, CompressorOxide, TDEFLFlush, TDEFLStatus,
};

const fn make_crc_tables() -> [[u32; 256]; 8] {
    let mut t = [[0u32; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u32;
        let mut k = 0;
        while k < 8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            k += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut i = 0;
    while i < 256 {
        let mut c = t[0][i];
        let mut k = 1;
        while k < 8 {
            c = t[0][(c & 0xff) as usize] ^ (c >> 8);
            t[k][i] = c;
            k += 1;
        }
        i += 1;
    }
    t
}

static CRC_TABLES: [[u32; 256]; 8] = make_crc_tables();

/// Continue a CRC-32 (IEEE, as used by PNG / zlib). Start with `0`.
pub(crate) fn crc32_update(crc: u32, data: &[u8]) -> u32 {
    match crate::simd::crc32_update(crc, data) {
        Some(c) => c,
        None => crc32_update_table(crc, data),
    }
}

/// Portable CRC-32: slicing by eight.
pub(crate) fn crc32_update_table(crc: u32, data: &[u8]) -> u32 {
    let t = &CRC_TABLES;
    let mut c = !crc;
    let mut chunks = data.chunks_exact(8);
    for ch in &mut chunks {
        let lo = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) ^ c;
        let hi = u32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]);
        c = t[7][(lo & 0xff) as usize]
            ^ t[6][((lo >> 8) & 0xff) as usize]
            ^ t[5][((lo >> 16) & 0xff) as usize]
            ^ t[4][(lo >> 24) as usize]
            ^ t[3][(hi & 0xff) as usize]
            ^ t[2][((hi >> 8) & 0xff) as usize]
            ^ t[1][((hi >> 16) & 0xff) as usize]
            ^ t[0][(hi >> 24) as usize];
    }
    for &b in chunks.remainder() {
        c = t[0][((c ^ b as u32) & 0xff) as usize] ^ (c >> 8);
    }
    !c
}

pub(crate) fn crc32(data: &[u8]) -> u32 {
    crc32_update(0, data)
}

const ADLER_MOD: u32 = 65521;

/// Adler-32 of `data` (initial value 1).
pub(crate) fn adler32(data: &[u8]) -> u32 {
    let mut a: u32 = 1;
    let mut b: u32 = 0;
    // 5552 is the largest n with 255*n*(n+1)/2 + (n+1)*(MOD-1) < 2^32.
    for block in data.chunks(5552) {
        let mut it = block.chunks_exact(4);
        for q in &mut it {
            a += q[0] as u32;
            b += a;
            a += q[1] as u32;
            b += a;
            a += q[2] as u32;
            b += a;
            a += q[3] as u32;
            b += a;
        }
        for &v in it.remainder() {
            a += v as u32;
            b += a;
        }
        a %= ADLER_MOD;
        b %= ADLER_MOD;
    }
    (b << 16) | a
}

/// Combine `adler32(A)` and `adler32(B)` into `adler32(A ++ B)`; `len2` is the length of B.
pub(crate) fn adler32_combine(ad1: u32, ad2: u32, len2: u64) -> u32 {
    let rem = (len2 % ADLER_MOD as u64) as u32;
    let a1 = ad1 & 0xffff;
    let b1 = ad1 >> 16;
    let a2 = ad2 & 0xffff;
    let b2 = ad2 >> 16;
    let a = (a1 + a2 + ADLER_MOD - 1) % ADLER_MOD;
    let b = ((rem as u64 * a1 as u64) % ADLER_MOD as u64) as u32;
    let b = (b + b1 + b2 + ADLER_MOD - rem) % ADLER_MOD;
    (b << 16) | a
}

/// Inflate a zlib stream into a buffer of exactly `expected` bytes (zero padded).
/// Returns the buffer and the number of bytes actually produced; a corrupt or
/// truncated stream yields the valid prefix. The Adler-32 trailer is not verified
/// (PNG data is already protected by chunk CRCs).
pub(crate) fn inflate_zlib(data: &[u8], expected: usize) -> (Vec<u8>, usize) {
    use zune_inflate::{DeflateDecoder, DeflateOptions};
    let opts = DeflateOptions::default()
        .set_size_hint(expected.saturating_add(64))
        .set_limit(expected)
        .set_confirm_checksum(false);
    let mut dec = DeflateDecoder::new_with_options(data, opts);
    let mut out = match dec.decode_zlib() {
        Ok(v) => v,
        // Damaged stream: redo it with the strict streaming decoder, which reports
        // exactly how much valid data precedes the error.
        Err(_) => return inflate_zlib_miniz(data, expected),
    };
    let got = out.len().min(expected);
    out.resize(expected, 0);
    (out, got)
}

/// Inflate one independently compressed band of raw deflate data into `out`, which
/// it must fill exactly. Bands other than the last end with a sync flush instead of
/// a final block; an empty final stored block is appended so that the fast one-shot
/// decoder accepts them.
pub(crate) fn inflate_band(data: &[u8], last: bool, out: &mut [u8]) -> bool {
    use zune_inflate::{DeflateDecoder, DeflateOptions};
    let opts = DeflateOptions::default().set_size_hint(out.len() + 64).set_limit(out.len()).set_confirm_checksum(false);
    let res = if last {
        DeflateDecoder::new_with_options(data, opts).decode_deflate()
    } else {
        let mut tmp = Vec::with_capacity(data.len() + 5);
        tmp.extend_from_slice(data);
        tmp.extend_from_slice(&[0x01, 0x00, 0x00, 0xFF, 0xFF]);
        DeflateDecoder::new_with_options(&tmp, opts).decode_deflate()
    };
    match res {
        Ok(v) if v.len() == out.len() => {
            out.copy_from_slice(&v);
            true
        }
        _ => false,
    }
}

/// Same contract as [`inflate_zlib`], using miniz_oxide: slower, but exact about partial output.
pub(crate) fn inflate_zlib_miniz(data: &[u8], expected: usize) -> (Vec<u8>, usize) {
    use miniz_oxide::inflate::core::{decompress, inflate_flags::*, DecompressorOxide};
    let mut out = vec![0u8; expected];
    let mut r = DecompressorOxide::new();
    // HAS_MORE_INPUT makes a truncated stream stop with what it has instead of failing outright.
    let flags = TINFL_FLAG_PARSE_ZLIB_HEADER
        | TINFL_FLAG_USING_NON_WRAPPING_OUTPUT_BUF
        | TINFL_FLAG_IGNORE_ADLER32
        | TINFL_FLAG_HAS_MORE_INPUT;
    let (_status, _consumed, written) = decompress(&mut r, data, &mut out, 0, flags);
    (out, written.min(expected))
}

/// A reusable raw-deflate compressor.
pub(crate) struct Deflater {
    inner: Box<CompressorOxide>,
}

impl Deflater {
    /// `level` 0..=9; `strategy` as in zlib: 0 default, 1 filtered, 2 Huffman only, 3 RLE.
    pub(crate) fn new(level: u8, strategy: u8) -> Deflater {
        let flags = create_comp_flags_from_zip_params(level.min(9) as i32, -15, strategy as i32);
        Deflater { inner: Box::new(CompressorOxide::new(flags)) }
    }

    /// Compress `data` as a run of raw deflate blocks appended to `out`.
    /// With `finish == false` the output ends on a byte boundary (sync flush) so the
    /// result of another call (or another compressor) can simply be appended.
    pub(crate) fn compress(&mut self, data: &[u8], finish: bool, out: &mut Vec<u8>) {
        self.inner.reset();
        let flush = if finish { TDEFLFlush::Finish } else { TDEFLFlush::Sync };
        let mut pos = 0;
        loop {
            let (status, consumed) = compress_to_output(&mut self.inner, &data[pos..], flush, |chunk: &[u8]| {
                out.extend_from_slice(chunk);
                true
            });
            pos += consumed;
            match status {
                TDEFLStatus::Done => break,
                TDEFLStatus::Okay if pos >= data.len() => break,
                TDEFLStatus::Okay => continue,
                _ => break,
            }
        }
    }
}

/// zlib header bytes for a compression level.
pub(crate) fn zlib_header(level: u8) -> [u8; 2] {
    match level {
        0..=1 => [0x78, 0x01],
        2..=5 => [0x78, 0x5E],
        6 => [0x78, 0x9C],
        _ => [0x78, 0xDA],
    }
}

/// One-shot zlib compression.
pub(crate) fn zlib_compress(data: &[u8], level: u8) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() / 2 + 64);
    out.extend_from_slice(&zlib_header(level));
    Deflater::new(level, 0).compress(data, true, &mut out);
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc_known() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
        let d: Vec<u8> = (0..1000u32).map(|i| (i * 7 + 3) as u8).collect();
        assert_eq!(crc32_update(crc32(&d[..333]), &d[333..]), crc32(&d));
    }

    #[test]
    fn adler_known_and_combine() {
        assert_eq!(adler32(b"Wikipedia"), 0x11E6_0398);
        let d: Vec<u8> = (0..100_000u32).map(|i| (i * 31 + i / 7) as u8).collect();
        let (a, b) = d.split_at(33_333);
        assert_eq!(adler32_combine(adler32(a), adler32(b), b.len() as u64), adler32(&d));
    }

    #[test]
    fn zlib_roundtrip_and_bands() {
        let d: Vec<u8> = (0..200_000u32).map(|i| ((i / 3) ^ (i >> 7)) as u8).collect();
        for level in [0u8, 1, 4, 6, 9] {
            let z = zlib_compress(&d, level);
            let (o, n) = inflate_zlib(&z, d.len());
            assert_eq!(n, d.len());
            assert_eq!(o, d);
            let (o, n) = inflate_zlib_miniz(&z, d.len());
            assert_eq!(n, d.len());
            assert_eq!(o, d);
        }
        // independently compressed bands concatenate into one valid stream
        let mut z = zlib_header(6).to_vec();
        let mut def = Deflater::new(6, 1);
        let bands: Vec<&[u8]> = d.chunks(50_000).collect();
        for (i, b) in bands.iter().enumerate() {
            def.compress(b, i + 1 == bands.len(), &mut z);
        }
        z.extend_from_slice(&adler32(&d).to_be_bytes());
        let (o, n) = inflate_zlib(&z, d.len());
        assert_eq!((n, o == d), (d.len(), true));
        let (o, n) = inflate_zlib_miniz(&z, d.len());
        assert_eq!((n, o == d), (d.len(), true));
        // ... and each band inflates on its own
        let mut def = Deflater::new(4, 2);
        for (i, b) in bands.iter().enumerate() {
            let last = i + 1 == bands.len();
            let mut z = Vec::new();
            def.compress(b, last, &mut z);
            let mut o = vec![0u8; b.len()];
            assert!(inflate_band(&z, last, &mut o));
            assert!(o == *b);
            let mut short = vec![0u8; b.len() - 1];
            assert!(!inflate_band(&z, last, &mut short));
            assert!(!inflate_band(&z[..z.len() / 2], last, &mut o));
        }
    }

    #[test]
    fn truncated_stream_gives_prefix() {
        let d: Vec<u8> = (0..50_000u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8 & 0x3f).collect();
        let z = zlib_compress(&d, 6);
        let (o, n) = inflate_zlib(&z[..z.len() / 2], d.len());
        assert!(n > 1000 && n <= d.len(), "{n}");
        assert!(o[..n] == d[..n]);
        let (_, n) = inflate_zlib(&[1, 2, 3], 10);
        assert_eq!(n, 0);
    }
}
