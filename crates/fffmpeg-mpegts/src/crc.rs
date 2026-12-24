//! CRC-32/MPEG-2 (polynomial 0x04C11DB7, init 0xFFFFFFFF, no reflection, no final xor)
//! as used by PSI sections.

const fn make_table() -> [u32; 256] {
    let mut t = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = (i as u32) << 24;
        let mut k = 0;
        while k < 8 {
            c = if c & 0x8000_0000 != 0 { (c << 1) ^ 0x04C1_1DB7 } else { c << 1 };
            k += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
}

static TABLE: [u32; 256] = make_table();

/// CRC over `data`. A section including its trailing CRC yields 0.
pub fn crc32_mpeg2(data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c = (c << 8) ^ TABLE[((c >> 24) as u8 ^ b) as usize];
    }
    c
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn check_value() {
        // Standard check value of CRC-32/MPEG-2.
        assert_eq!(crc32_mpeg2(b"123456789"), 0x0376_E6E7);
        let mut v = b"hello".to_vec();
        let c = crc32_mpeg2(&v);
        v.extend_from_slice(&c.to_be_bytes());
        assert_eq!(crc32_mpeg2(&v), 0);
    }
}
