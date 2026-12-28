//! SHA-256 (FIPS 180-4), for the Digest authentication of RFC 7616.

/// The first 32 bits of the fractional parts of the cube roots of the first 64 primes.
const K: [u32; 64] = {
    let (mut k, mut n, mut prime) = ([0u32; 64], 0, 2u128);
    while n < 64 {
        let (mut d, mut is_prime) = (2, true);
        while d * d <= prime {
            if prime % d == 0 {
                is_prime = false;
            }
            d += 1;
        }
        if is_prime {
            // the cube root in units of 2^-32, bit by bit
            let (mut root, mut bit) = (0u128, 1u128 << 34);
            while bit > 0 {
                let r = root | bit;
                if r * r * r <= prime << 96 {
                    root = r;
                }
                bit >>= 1;
            }
            k[n] = root as u32;
            n += 1;
        }
        prime += 1;
    }
    k
};

pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut m = data.to_vec();
    m.push(0x80);
    m.resize((m.len() + 8).next_multiple_of(64), 0);
    let end = m.len() - 8;
    m[end..].copy_from_slice(&(data.len() as u64 * 8).to_be_bytes());
    let mut state =
        [0x6a09_e667u32, 0xbb67_ae85, 0x3c6e_f372, 0xa54f_f53a, 0x510e_527f, 0x9b05_688c, 0x1f83_d9ab, 0x5be0_cd19];
    for block in m.chunks(64) {
        let mut w = [0u32; 64];
        for (w, b) in w.iter_mut().zip(block.chunks(4)) {
            *w = u32::from_be_bytes([b[0], b[1], b[2], b[3]]);
        }
        for i in 16..64 {
            let (a, b) = (w[i - 15], w[i - 2]);
            let s0 = a.rotate_right(7) ^ a.rotate_right(18) ^ (a >> 3);
            let s1 = b.rotate_right(17) ^ b.rotate_right(19) ^ (b >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for (w, k) in w.iter().zip(K) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let t1 = h.wrapping_add(s1).wrapping_add((e & f) ^ (!e & g)).wrapping_add(k).wrapping_add(*w);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let t2 = s0.wrapping_add((a & b) ^ (a & c) ^ (b & c));
            (h, g, f, e, d, c, b, a) = (g, f, e, d.wrapping_add(t1), c, b, a, t1.wrapping_add(t2));
        }
        for (s, v) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *s = s.wrapping_add(v);
        }
    }
    std::array::from_fn(|i| state[i / 4].to_be_bytes()[i % 4])
}

#[cfg(test)]
mod tests {
    /// The examples of FIPS 180-4, one of them longer than a block.
    #[test]
    fn vectors() {
        let hex = |d: &[u8]| super::sha256(d).iter().map(|b| format!("{b:02x}")).collect::<String>();
        assert_eq!(hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(
            hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }
}
