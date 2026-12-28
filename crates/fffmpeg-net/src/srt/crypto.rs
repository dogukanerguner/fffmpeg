//! The encryption of SRT (draft-sharabayko-srt-01, sections 3.2.2 and 6): AES in counter mode
//! with a stream key, which travels wrapped in a key made from the passphrase.
use super::packet::be32;
use aes::cipher::{generic_array::GenericArray, BlockDecrypt, BlockEncrypt, KeyInit};
use aes::{Aes128, Aes192, Aes256};

/// SHA-1 (FIPS 180-4), for the key derivation only.
fn sha1(parts: &[&[u8]]) -> [u8; 20] {
    let mut m: Vec<u8> = parts.concat();
    let bits = (m.len() as u64) * 8;
    m.push(0x80);
    m.resize((m.len() + 8).next_multiple_of(64), 0);
    let end = m.len() - 8;
    m[end..].copy_from_slice(&bits.to_be_bytes());
    let mut h: [u32; 5] = [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476, 0xc3d2e1f0];
    for block in m.chunks_exact(64) {
        let mut w = [0u32; 80];
        w.iter_mut().zip(block.chunks_exact(4)).for_each(|(w, b)| *w = be32(b, 0));
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = h;
        for (i, w) in w.iter().enumerate() {
            let (f, k) = match i / 20 {
                0 => ((b & c) | (!b & d), 0x5a827999),
                1 => (b ^ c ^ d, 0x6ed9eba1),
                2 => ((b & c) | (b & d) | (c & d), 0x8f1bbcdc),
                _ => (b ^ c ^ d, 0xca62c1d6u32),
            };
            let t = a.rotate_left(5).wrapping_add(f).wrapping_add(e).wrapping_add(k).wrapping_add(*w);
            (e, d, c, b, a) = (d, c, b.rotate_left(30), a, t);
        }
        for (h, v) in h.iter_mut().zip([a, b, c, d, e]) {
            *h = h.wrapping_add(v);
        }
    }
    let mut out = [0; 20];
    out.chunks_exact_mut(4).zip(h).for_each(|(o, h)| o.copy_from_slice(&h.to_be_bytes()));
    out
}

pub fn hmac(key: &[u8], message: &[u8]) -> [u8; 20] {
    let mut k = [0u8; 64];
    if key.len() > 64 {
        k[..20].copy_from_slice(&sha1(&[key]));
    } else {
        k[..key.len()].copy_from_slice(key);
    }
    let inner = sha1(&[&k.map(|b| b ^ 0x36), message]);
    sha1(&[&k.map(|b| b ^ 0x5c), &inner])
}

/// PBKDF2 with HMAC-SHA1 (RFC 8018).
fn pbkdf2(password: &[u8], salt: &[u8], rounds: u32, len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len + 20);
    for i in 1u32.. {
        if out.len() >= len {
            break;
        }
        let mut u = hmac(password, &[salt, &i.to_be_bytes()].concat());
        let mut t = u;
        for _ in 1..rounds {
            u = hmac(password, &u);
            t.iter_mut().zip(u).for_each(|(t, u)| *t ^= u);
        }
        out.extend_from_slice(&t);
    }
    out.truncate(len);
    out
}

#[derive(Clone)]
enum Aes {
    A128(Aes128),
    A192(Aes192),
    A256(Aes256),
}

impl Aes {
    fn new(key: &[u8]) -> Option<Aes> {
        Some(match key.len() {
            16 => Aes::A128(Aes128::new_from_slice(key).ok()?),
            24 => Aes::A192(Aes192::new_from_slice(key).ok()?),
            32 => Aes::A256(Aes256::new_from_slice(key).ok()?),
            _ => return None,
        })
    }
    fn encrypt(&self, blocks: &mut [aes::Block]) {
        match self {
            Aes::A128(a) => a.encrypt_blocks(blocks),
            Aes::A192(a) => a.encrypt_blocks(blocks),
            Aes::A256(a) => a.encrypt_blocks(blocks),
        }
    }
    fn decrypt(&self, block: &mut aes::Block) {
        match self {
            Aes::A128(a) => a.decrypt_block(block),
            Aes::A192(a) => a.decrypt_block(block),
            Aes::A256(a) => a.decrypt_block(block),
        }
    }
}

/// The check value of RFC 3394.
const WRAP_IV: [u8; 8] = [0xa6; 8];

fn wrap(kek: &Aes, key: &[u8]) -> Vec<u8> {
    let n = key.len() / 8;
    let mut a = WRAP_IV;
    let mut r = key.to_vec();
    for t in 1..=6 * n {
        let i = (t - 1) % n * 8;
        let mut b = GenericArray::clone_from_slice(&[&a[..], &r[i..i + 8]].concat());
        kek.encrypt(std::slice::from_mut(&mut b));
        a.copy_from_slice(&b[..8]);
        a.iter_mut().zip((t as u64).to_be_bytes()).for_each(|(a, t)| *a ^= t);
        r[i..i + 8].copy_from_slice(&b[8..]);
    }
    [&a[..], &r].concat()
}

fn unwrap(kek: &Aes, wrapped: &[u8]) -> Option<Vec<u8>> {
    let mut a: [u8; 8] = wrapped.get(..8)?.try_into().ok()?;
    let mut r = wrapped[8..].to_vec();
    let n = r.len() / 8;
    for t in (1..=6 * n).rev() {
        let i = (t - 1) % n * 8;
        a.iter_mut().zip((t as u64).to_be_bytes()).for_each(|(a, t)| *a ^= t);
        let mut b = GenericArray::clone_from_slice(&[&a[..], &r[i..i + 8]].concat());
        kek.decrypt(&mut b);
        a.copy_from_slice(&b[..8]);
        r[i..i + 8].copy_from_slice(&b[8..]);
    }
    (a == WRAP_IV).then_some(r)
}

pub fn random<const N: usize>() -> std::io::Result<[u8; N]> {
    let mut b = [0; N];
    getrandom::fill(&mut b).map_err(|e| std::io::Error::other(format!("no random numbers: {e}")))?;
    Ok(b)
}

#[derive(Clone)]
struct Key {
    raw: Vec<u8>,
    aes: Aes,
    salt: [u8; 16],
}

/// What a Key Material message can turn out to be.
#[derive(Debug, PartialEq)]
pub enum KeyError {
    /// Not what the specification describes, or a cipher other than AES-CTR.
    Unknown,
    /// It does not open with our passphrase.
    WrongPassphrase,
}

/// The keys of one direction: an even one and an odd one, of which one is in use.
#[derive(Clone, Default)]
pub struct Keys {
    slots: [Option<Key>; 2],
    /// The flag of the key that encrypts: 1 even, 2 odd.
    pub active: u8,
}

const KM_HEADER: usize = 16;

impl Keys {
    /// A new even key of `len` bytes.
    pub fn generate(len: usize) -> std::io::Result<Keys> {
        let mut keys = Keys { slots: [None, None], active: 1 };
        keys.renew(1, len, random()?)?;
        Ok(keys)
    }

    fn renew(&mut self, flag: u8, len: usize, salt: [u8; 16]) -> std::io::Result<()> {
        let raw = random::<32>()?[..len].to_vec();
        let aes = Aes::new(&raw).ok_or(std::io::ErrorKind::InvalidInput)?;
        self.slots[flag as usize - 1] = Some(Key { raw, aes, salt });
        Ok(())
    }

    /// Make the key that follows the active one.
    pub fn prepare_next(&mut self) -> std::io::Result<()> {
        let Some(k) = &self.slots[self.active as usize - 1] else { return Ok(()) };
        let (len, salt) = (k.raw.len(), k.salt);
        self.renew(3 - self.active, len, salt)
    }

    pub fn switch(&mut self) {
        self.active = 3 - self.active;
    }

    pub fn forget_old(&mut self) {
        self.slots[2 - self.active as usize] = None;
    }

    /// The Key Material message with every key there is.
    pub fn message(&self, passphrase: &str) -> Vec<u8> {
        let keys: Vec<&Key> = self.slots.iter().flatten().collect();
        let Some(first) = keys.first() else { return Vec::new() };
        let len = first.raw.len();
        let flags = self.slots[0].is_some() as u8 | (self.slots[1].is_some() as u8) << 1;
        let mut out = vec![0x12, 0x20, 0x29, flags, 0, 0, 0, 0, 2, 0, 2, 0, 0, 0, 4, (len / 4) as u8];
        out.extend_from_slice(&first.salt);
        let Some(kek) = Aes::new(&pbkdf2(passphrase.as_bytes(), &first.salt[8..], 2048, len)) else {
            return Vec::new();
        };
        let raw: Vec<u8> = keys.iter().flat_map(|k| k.raw.iter().copied()).collect();
        out.extend_from_slice(&wrap(&kek, &raw));
        out
    }

    /// Take the keys of a Key Material message. The first one received is the active one.
    pub fn read(&mut self, message: &[u8], passphrase: &str) -> Result<(), KeyError> {
        let m = message.get(..KM_HEADER).ok_or(KeyError::Unknown)?;
        let flags = m[3] & 3;
        let (salt_len, len) = (m[14] as usize * 4, m[15] as usize * 4);
        let size = len * flags.count_ones() as usize + 8;
        if m[..3] != [0x12, 0x20, 0x29] || flags == 0 || m[8] != 2 || m[9] != 0 || salt_len != 16 {
            return Err(KeyError::Unknown);
        }
        let rest = message.get(KM_HEADER..KM_HEADER + 16 + size).ok_or(KeyError::Unknown)?;
        let (salt, wrapped) = rest.split_at(16);
        if !matches!(len, 16 | 24 | 32) {
            return Err(KeyError::Unknown);
        }
        let kek = Aes::new(&pbkdf2(passphrase.as_bytes(), &salt[8..], 2048, len)).ok_or(KeyError::Unknown)?;
        let raw = unwrap(&kek, wrapped).ok_or(KeyError::WrongPassphrase)?;
        let mut raw = raw.chunks_exact(len);
        for (i, slot) in self.slots.iter_mut().enumerate() {
            if flags >> i & 1 == 1 {
                let raw = raw.next().ok_or(KeyError::Unknown)?.to_vec();
                let aes = Aes::new(&raw).ok_or(KeyError::Unknown)?;
                let salt = salt.try_into().map_err(|_| KeyError::Unknown)?;
                *slot = Some(Key { raw, aes, salt });
            }
        }
        if self.active == 0 {
            self.active = if flags & 1 == 1 { 1 } else { 2 };
        }
        Ok(())
    }

    /// The length of the keys in bytes.
    pub fn key_len(&self) -> usize {
        self.slots.iter().flatten().next().map_or(0, |k| k.raw.len())
    }

    /// Encrypt or decrypt (the same thing) the payload of packet `seq` with the key `flag`.
    /// False: there is no such key.
    pub fn apply(&self, flag: u8, seq: u32, payload: &mut [u8]) -> bool {
        let Some(Some(key)) = (flag as usize).checked_sub(1).and_then(|i| self.slots.get(i)) else { return false };
        let mut counter = [0u8; 16];
        counter[..14].copy_from_slice(&key.salt[..14]);
        counter[10..14].iter_mut().zip(seq.to_be_bytes()).for_each(|(c, s)| *c ^= s);
        let mut stream = [aes::Block::default(); 16];
        for (n, part) in payload.chunks_mut(16 * 16).enumerate() {
            for (i, b) in stream.iter_mut().enumerate() {
                b.copy_from_slice(&counter);
                b[14..].copy_from_slice(&((n * 16 + i) as u16).to_be_bytes());
            }
            let used = part.len().div_ceil(16);
            key.aes.encrypt(&mut stream[..used]);
            part.iter_mut().zip(stream.iter().flatten()).for_each(|(p, k)| *p ^= k);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(b: &[u8]) -> String {
        b.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn known_answers() {
        assert_eq!(hex(&sha1(&[b"abc"])), "a9993e364706816aba3e25717850c26c9cd0d89d");
        for (n, want) in [
            (55, "c1c8bbdc22796e28c0e15163d20899b65621d65a"),
            (56, "c2db330f6083854c99d4b5bfb6e8f29f201be699"),
            (63, "03f09f5b158a7a8cdad920bddc29b81c18a551f5"),
        ] {
            assert_eq!(hex(&sha1(&[&vec![b'a'; n]])), want);
        }
        // RFC 2202, RFC 6070
        let mac = hmac(b"Jefe", b"what do ya want for nothing?");
        assert_eq!(hex(&mac), "effcdf6ae5eb2fa2d27416d5f184df9c259a7c79");
        assert_eq!(hex(&pbkdf2(b"password", b"salt", 4096, 20)), "4b007901b765489abead49d926f721d065a429c1");
        let long = pbkdf2(b"passwordPASSWORDpassword", b"saltSALTsaltSALTsaltSALTsaltSALTsalt", 4096, 25);
        assert_eq!(hex(&long), "3d2eec4fe41c849b80c8d83662c0e44a8b291a964cf2f07038");
        // RFC 3394, 4.1 and 4.6
        let kek: Vec<u8> = (0..32).collect();
        let key: Vec<u8> = (0..16).map(|i| i * 0x11).collect();
        let w = wrap(&Aes::new(&kek[..16]).unwrap(), &key);
        assert_eq!(hex(&w), "1fa68b0a8112b447aef34bd8fb5a7b829d3e862371d2cfe5");
        assert_eq!(unwrap(&Aes::new(&kek[..16]).unwrap(), &w), Some(key.clone()));
        let key = [&key[..], &kek[..16]].concat();
        let w = wrap(&Aes::new(&kek).unwrap(), &key);
        assert_eq!(hex(&w), "28c9f404c4b810f4cbccb35cfb87f8263f5786e2d80ed326cbc7f0e71a99f43bfb988b9b7a02dd21");
    }

    #[test]
    fn keys_travel_and_change() {
        for len in [16, 24, 32] {
            let mut tx = Keys::generate(len).unwrap();
            let mut rx = Keys::default();
            assert_eq!(rx.read(&tx.message("a passphrase"), "another one"), Err(KeyError::WrongPassphrase));
            rx.read(&tx.message("a passphrase"), "a passphrase").unwrap();
            let check = |tx: &Keys, rx: &Keys, flag: u8| {
                let plain: Vec<u8> = (0..1316u32).map(|i| i as u8).collect();
                let mut b = plain.clone();
                assert!(tx.apply(flag, 0x7fff_fff0, &mut b) && b != plain);
                assert!(rx.apply(flag, 0x7fff_fff0, &mut b) && b == plain);
            };
            check(&tx, &rx, 1);
            tx.prepare_next().unwrap();
            rx.read(&tx.message("a passphrase"), "a passphrase").unwrap();
            tx.switch();
            assert_eq!((tx.active, rx.active, rx.key_len()), (2, 1, len));
            check(&tx, &rx, 1);
            check(&tx, &rx, 2);
            tx.forget_old();
            assert!(!tx.apply(1, 0, &mut [0]) && tx.apply(2, 0, &mut [0]));
        }
        for junk in [&[][..], &[0; 80], &Keys::generate(16).unwrap().message("a passphrase")[..50]] {
            assert_eq!(Keys::default().read(junk, "a passphrase"), Err(KeyError::Unknown));
        }
    }
}
