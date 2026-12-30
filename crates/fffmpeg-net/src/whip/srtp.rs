//! SRTP (RFC 3711, with AES-GCM: RFC 7714), as WebRTC uses it: the keys come from DTLS
//! (RFC 5764), and there is neither a new derivation of keys on the way nor an MKI.
use aes::cipher::{BlockEncrypt, KeyInit};
use aes::Aes128;
use dimpl::SrtpProfile;
use ring::{aead, hmac};

const HEADER: usize = 12;
/// Of a report, what stays readable.
const REPORT_HEADER: usize = 8;
/// In front of the number of a report: it is encrypted.
const ENCRYPTED: u32 = 1 << 31;
const SHA1_TAG: usize = 10;
const GCM_TAG: usize = 16;

/// The largest number of bytes that protection adds to a packet or a report.
pub const OVERHEAD: usize = GCM_TAG + 4;

/// AES in counter mode, from the given first block on.
fn keystream(key: &Aes128, mut counter: [u8; 16], data: &mut [u8]) {
    for (i, chunk) in data.chunks_mut(16).enumerate() {
        counter[14..].copy_from_slice(&(i as u16).to_be_bytes());
        let mut block = counter.into();
        key.encrypt_block(&mut block);
        chunk.iter_mut().zip(block).for_each(|(d, k)| *d ^= k);
    }
}

/// 4.3.3, with a key derivation rate of 0.
fn derive(master: &Aes128, salt: &[u8; 14], label: u8, out: &mut [u8]) {
    let mut block = [0; 16];
    block[..14].copy_from_slice(salt);
    block[7] ^= label;
    out.fill(0);
    keystream(master, block, out);
}

enum Keys {
    Cm { cipher: Box<Aes128>, salt: [u8; 14], auth: hmac::Key, tag: usize },
    Gcm { cipher: Box<aead::LessSafeKey>, salt: [u8; 12] },
}

impl Keys {
    /// `first`: the label of the first of three keys (0 for packets, 3 for reports).
    fn new(profile: SrtpProfile, key: &[u8; 16], salt: &[u8], first: u8) -> Keys {
        let master = Aes128::new(key.into());
        let mut padded = [0; 14];
        padded[..salt.len()].copy_from_slice(salt);
        let mut own = [0; 16];
        derive(&master, &padded, first, &mut own);
        if profile == SrtpProfile::AES128_CM_SHA1_80 {
            let (mut auth, mut salt) = ([0; 20], [0; 14]);
            derive(&master, &padded, first + 1, &mut auth);
            derive(&master, &padded, first + 2, &mut salt);
            let auth = hmac::Key::new(hmac::HMAC_SHA1_FOR_LEGACY_USE_ONLY, &auth);
            return Keys::Cm { cipher: Box::new(Aes128::new(&own.into())), salt, auth, tag: SHA1_TAG };
        }
        let mut salt = [0; 12];
        derive(&master, &padded, first + 2, &mut salt);
        Keys::gcm(&own, salt)
    }

    fn gcm(key: &[u8; 16], salt: [u8; 12]) -> Keys {
        let key = aead::UnboundKey::new(&aead::AES_128_GCM, key).expect("a key of 16 bytes");
        Keys::Gcm { cipher: Box::new(aead::LessSafeKey::new(key)), salt }
    }
}

/// The first block of the counter for a packet (4.1.1).
fn counter(salt: &[u8; 14], ssrc: [u8; 4], index: u64) -> [u8; 16] {
    let mut b = [0; 16];
    b[..14].copy_from_slice(salt);
    b[4..8].iter_mut().zip(ssrc).for_each(|(b, s)| *b ^= s);
    b[8..14].iter_mut().zip(&index.to_be_bytes()[2..]).for_each(|(b, i)| *b ^= i);
    b
}

/// RFC 7714, 8.1 and 9.1.
fn nonce(salt: &[u8; 12], ssrc: [u8; 4], index: u64) -> aead::Nonce {
    let mut b = *salt;
    b[2..6].iter_mut().zip(ssrc).for_each(|(b, s)| *b ^= s);
    b[6..].iter_mut().zip(&index.to_be_bytes()[2..]).for_each(|(b, i)| *b ^= i);
    aead::Nonce::assume_unique_for_key(b)
}

/// Length of the header of RTP with its list of sources and its extension.
pub fn header(b: &[u8]) -> Option<usize> {
    let mut n = HEADER + (b.first()? & 15) as usize * 4;
    if b[0] & 0x10 != 0 {
        let words = b.get(n + 2..n + 4)?;
        n += 4 + u16::from_be_bytes([words[0], words[1]]) as usize * 4;
    }
    (n <= b.len()).then_some(n)
}

fn four(b: &[u8]) -> [u8; 4] {
    [b[0], b[1], b[2], b[3]]
}

/// One direction of a connection.
pub struct Context {
    media: Keys,
    reports: Keys,
    /// The number of the next report.
    next: u32,
    /// Of the reports received, by their sender: the highest number, and which of the 64 up to it
    /// were there.
    seen: Vec<(u32, u32, u64)>,
}

/// How often the sequence number of a stream has begun anew.
#[derive(Default)]
pub struct Rollover {
    last: Option<u16>,
    count: u32,
}

impl Rollover {
    /// For packets that are sent in their order.
    fn index(&mut self, seq: u16) -> u64 {
        if self.last.is_some_and(|l| seq < l) {
            self.count = self.count.wrapping_add(1);
        }
        self.last = Some(seq);
        (self.count as u64) << 16 | seq as u64
    }
}

/// Which packets of a source have come.
#[derive(Default)]
pub struct Received {
    /// The highest number, with the turns of its 16 bits.
    highest: Option<u64>,
    /// Which of the 128 up to it were there.
    mask: u128,
    /// How often the numbers had begun anew when the first packet came.
    turns: u32,
}

impl Received {
    /// Of a source whose numbers have begun anew so often.
    pub fn after(turns: u32) -> Received {
        Received { turns, ..Default::default() }
    }

    /// 3.3.1: the whole number of a packet.
    fn index(&self, seq: u16) -> u64 {
        let Some(h) = self.highest else { return (self.turns as u64) << 16 | seq as u64 };
        let ahead = seq.wrapping_sub(h as u16) as i16 as i64;
        h.checked_add_signed(ahead).unwrap_or(seq as u64)
    }

    /// False: it was there before, or is too old to say.
    fn is_new(&mut self, index: u64) -> bool {
        let h = self.highest.unwrap_or(index);
        if index > h || self.highest.is_none() {
            self.mask = u32::try_from(index - h).ok().and_then(|n| self.mask.checked_shl(n)).unwrap_or(0) | 1;
            self.highest = Some(index);
            return true;
        }
        let bit = u32::try_from(h - index).ok().and_then(|n| 1u128.checked_shl(n)).unwrap_or(0);
        let new = bit != 0 && self.mask & bit == 0;
        self.mask |= bit;
        new
    }
}

impl Context {
    pub fn new(profile: SrtpProfile, key: &[u8; 16], salt: &[u8]) -> Context {
        let keys = |first| Keys::new(profile, key, salt, first);
        Context { media: keys(0), reports: keys(3), next: 1, seen: Vec::new() }
    }

    /// Four bytes to check a packet by instead of ten (`AES_CM_128_HMAC_SHA1_32`); reports keep theirs.
    pub fn shorten(&mut self) {
        if let Keys::Cm { tag, .. } = &mut self.media {
            *tag = 4;
        }
    }

    /// Both directions from what DTLS has agreed on: what we send, what we receive.
    /// `None`: a profile that was not offered.
    pub fn pair(profile: SrtpProfile, material: &[u8], client: bool) -> Option<(Context, Context)> {
        let salt = match profile {
            SrtpProfile::AES128_CM_SHA1_80 => 14,
            SrtpProfile::AEAD_AES_128_GCM => 12,
            _ => return None,
        };
        // RFC 5764, 4.2: the keys of client and server, then the salts
        let side = |i: usize| -> Option<Context> {
            let key = material.get(i * 16..)?.first_chunk()?;
            Some(Context::new(profile, key, material.get(32 + i * salt..)?.get(..salt)?))
        };
        let (c, s) = (side(0)?, side(1)?);
        Some(if client { (c, s) } else { (s, c) })
    }

    /// Protect a packet, whose header stays readable.
    pub fn protect(&self, packet: &mut Vec<u8>, rollover: &mut Rollover) {
        let Some(header) = header(packet) else { return };
        let index = rollover.index(u16::from_be_bytes([packet[2], packet[3]]));
        let ssrc = four(&packet[8..]);
        match &self.media {
            Keys::Cm { cipher, salt, auth, tag } => {
                keystream(cipher, counter(salt, ssrc, index), &mut packet[header..]);
                let mut mac = hmac::Context::with_key(auth);
                mac.update(packet);
                mac.update(&((index >> 16) as u32).to_be_bytes());
                packet.extend_from_slice(&mac.sign().as_ref()[..*tag]);
            }
            Keys::Gcm { cipher, salt } => {
                let (head, body) = packet.split_at_mut(header);
                let aad = aead::Aad::from(&head[..]);
                if let Ok(tag) = cipher.seal_in_place_separate_tag(nonce(salt, ssrc, index), aad, body) {
                    packet.extend_from_slice(tag.as_ref());
                }
            }
        }
    }

    /// The packet as it was before its protection. `None`: not from the peer, damaged, or
    /// received before.
    pub fn open(&self, packet: &[u8], seen: &mut Received) -> Option<Vec<u8>> {
        let start = header(packet)?;
        let index = seen.index(u16::from_be_bytes([packet[2], packet[3]]));
        let ssrc = four(&packet[8..]);
        let out = match &self.media {
            Keys::Cm { cipher, salt, auth, tag: size } => {
                let (signed, tag) = packet.split_at_checked(packet.len().checked_sub(*size)?)?;
                let mut mac = hmac::Context::with_key(auth);
                mac.update(signed);
                mac.update(&((index >> 16) as u32).to_be_bytes());
                same(&mac.sign().as_ref()[..*size], tag).then_some(())?;
                let mut out = signed.to_vec();
                keystream(cipher, counter(salt, ssrc, index), out.get_mut(start..)?);
                out
            }
            Keys::Gcm { cipher, salt } => {
                let (head, body) = packet.split_at(start);
                let mut body = body.to_vec();
                let plain = cipher.open_in_place(nonce(salt, ssrc, index), aead::Aad::from(head), &mut body).ok()?;
                [head, plain].concat()
            }
        };
        seen.is_new(index).then_some(out)
    }

    pub fn protect_report(&mut self, report: &mut Vec<u8>) {
        if report.len() < REPORT_HEADER {
            return;
        }
        let index = self.next & !ENCRYPTED;
        self.next = self.next.wrapping_add(1);
        let word = (index | ENCRYPTED).to_be_bytes();
        let ssrc = four(&report[4..]);
        match &self.reports {
            Keys::Cm { cipher, salt, auth, .. } => {
                keystream(cipher, counter(salt, ssrc, index as u64), &mut report[REPORT_HEADER..]);
                report.extend_from_slice(&word);
                let tag = hmac::sign(auth, report);
                report.extend_from_slice(&tag.as_ref()[..SHA1_TAG]);
            }
            Keys::Gcm { cipher, salt } => {
                let (head, body) = report.split_at_mut(REPORT_HEADER);
                let aad = aead::Aad::from([&head[..], &word].concat());
                if let Ok(tag) = cipher.seal_in_place_separate_tag(nonce(salt, ssrc, index as u64), aad, body) {
                    report.extend_from_slice(tag.as_ref());
                }
                report.extend_from_slice(&word);
            }
        }
    }

    /// `None`: not from the peer, damaged, or received before.
    pub fn open_report(&mut self, b: &[u8]) -> Option<Vec<u8>> {
        let tag = if matches!(self.reports, Keys::Cm { .. }) { SHA1_TAG } else { GCM_TAG };
        if b.len() < REPORT_HEADER + tag + 4 {
            return None;
        }
        let ssrc = four(&b[4..]);
        let (word, out) = match &self.reports {
            Keys::Cm { cipher, salt, auth, .. } => {
                let (signed, tag) = b.split_at(b.len() - SHA1_TAG);
                same(&hmac::sign(auth, signed).as_ref()[..SHA1_TAG], tag).then_some(())?;
                let (body, word) = signed.split_at(signed.len() - 4);
                let word = u32::from_be_bytes(four(word));
                let mut out = body.to_vec();
                if word & ENCRYPTED != 0 {
                    let first = counter(salt, ssrc, (word & !ENCRYPTED) as u64);
                    keystream(cipher, first, &mut out[REPORT_HEADER..]);
                }
                (word, out)
            }
            Keys::Gcm { cipher, salt } => {
                let (body, word) = b.split_at(b.len() - 4);
                let number = u32::from_be_bytes(four(word));
                // (reports in the clear are allowed by the RFC and used by nobody)
                if number & ENCRYPTED == 0 {
                    return None;
                }
                let (head, sealed) = body.split_at(REPORT_HEADER);
                let mut data = sealed.to_vec();
                let n = nonce(salt, ssrc, (number & !ENCRYPTED) as u64);
                let plain = cipher.open_in_place(n, aead::Aad::from([head, word].concat()), &mut data).ok()?;
                (number, [head, plain].concat())
            }
        };
        self.is_new(u32::from_be_bytes(ssrc), word & !ENCRYPTED).then_some(out)
    }

    /// 3.3.2. Every sender counts for itself (3.2.3), and one server can be several: pion reports
    /// arrivals, losses and wishes for key pictures under different names.
    fn is_new(&mut self, sender: u32, index: u32) -> bool {
        let Some((_, high, mask)) = self.seen.iter_mut().find(|s| s.0 == sender) else {
            // (only the peer gets this far; a list without end it does not get)
            if self.seen.len() >= 64 {
                self.seen.remove(0);
            }
            self.seen.push((sender, index, 1));
            return true;
        };
        if index > *high {
            *mask = mask.checked_shl(index - *high).unwrap_or(0) | 1;
            *high = index;
            return true;
        }
        let bit = 1u64.checked_shl(*high - index).unwrap_or(0);
        let new = bit != 0 && *mask & bit == 0;
        *mask |= bit;
        new
    }
}

/// In a time that does not depend on where they differ.
pub fn same(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0, |n, (a, b)| n | (a ^ b)) == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(s: &str) -> Vec<u8> {
        let s: String = s.split_whitespace().collect();
        (0..s.len() / 2).map(|i| u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).unwrap()).collect()
    }

    fn array<const N: usize>(s: &str) -> [u8; N] {
        hex(s).try_into().unwrap()
    }

    /// RFC 3711, appendix B.
    #[test]
    fn counter_mode_and_derivation() {
        let key = Aes128::new(&array("2B7E151628AED2A6ABF7158809CF4F3C").into());
        let mut out = vec![0; 0xff02 * 16];
        keystream(&key, array("F0F1F2F3F4F5F6F7F8F9FAFBFCFD0000"), &mut out);
        assert_eq!(
            out[..48],
            hex("E03EAD0935C95E80E166B16DD92B4EB4 D23513162B02D0F72A43A2FE4A5F97AB 41E95B3BB0A2E8DD477901E4FCA894C0")
        );
        assert_eq!(
            out[0xfeff * 16..],
            hex("EC8CDF7398607CB0F2D21675EA9EA1E4 362B7C3C6773516318A077D7FC5073AE 6A2CC3787889374FBEB4C81B17BA6C44")
        );
        let master = Aes128::new(&array("E1F97A0D3E018BE0D64FA32C06DE4139").into());
        let salt = array("0EC675AD498AFEEBB6960B3AABE6");
        let made = |label, n| {
            let mut out = vec![0; n];
            derive(&master, &salt, label, &mut out);
            out
        };
        assert_eq!(made(0, 16), hex("C61E7A93744F39EE10734AFE3FF7A087"));
        assert_eq!(made(2, 14), hex("30CBBC08863D8C85D49DB34A9AE1"));
        assert_eq!(
            made(1, 94),
            hex("CEBE321F6FF7716B6FD4AB49AF256A15 6D38BAA48F0A0ACF3C34E2359E6CDBCE
                 E049646C43D9327AD175578EF7227098 6371C10C9A369AC2F94A8C5FBCDDDC25
                 6D6E919A48B610EF17C2041E47403576 6B68642C59BBFC2F34DB60DBDFB2")
        );
    }

    fn gcm() -> Context {
        // (the vectors give the keys of the session, not those they are made from)
        let keys = || Keys::gcm(&array("000102030405060708090a0b0c0d0e0f"), array("51756964 2070726f 2071756f"));
        Context { media: keys(), reports: keys(), next: 0x5d4, seen: Vec::new() }
    }

    /// RFC 7714, 16.1.1 and 17.1.
    #[test]
    fn gcm_vectors() {
        let mut c = gcm();
        let mut p = hex("8040f17b 8041f8d3 5501a0b2 47616c6c 69612065 7374206f 6d6e6973 20646976
                         69736120 696e2070 61727465 73207472 6573");
        c.protect(&mut p, &mut Rollover::default());
        assert_eq!(
            p,
            hex("8040f17b 8041f8d3 5501a0b2 f24de3a3 fb34de6c acba861c 9d7e4bca be633bd5
                 0d294e6f 42a5f47a 51c7d19b 36de3adf 8833899d 7f27beb1 6a9152cf 765ee439 0cce")
        );
        let plain = hex("81c8000d 4d617273 4e545031 4e545032 52545020 0000042a 0000e930 4c756e61
                         deadbeef deadbeef deadbeef deadbeef deadbeef");
        let mut r = plain.clone();
        c.protect_report(&mut r);
        assert_eq!(
            r,
            hex("81c8000d 4d617273 63e94885 dcdab67c a727d766 2f6b7e99 7ff5c0f7 6c06f32d c676a5f1
                 730d6fda 4ce09b46 86303ded 0bb9275b c84aa458 96cf4d2f c5abf872 45d9eade 800005d4")
        );
        assert_eq!(c.open_report(&r), Some(plain));
        assert_eq!(c.open_report(&r), None, "the same once more");
    }

    #[test]
    fn both_profiles_both_ways() {
        let material: Vec<u8> = (0..60).collect();
        for profile in [SrtpProfile::AES128_CM_SHA1_80, SrtpProfile::AEAD_AES_128_GCM] {
            let (mut to, _) = Context::pair(profile, &material, true).unwrap();
            let (_, mut from) = Context::pair(profile, &material, false).unwrap();
            let report: Vec<u8> = (0..52).collect();
            let mut all = Vec::new();
            for _ in 0..100 {
                let mut r = report.clone();
                to.protect_report(&mut r);
                assert!(r.len() <= report.len() + OVERHEAD && r[8..20] != report[8..20]);
                all.push(r);
            }
            // out of order, twice, too late, damaged
            for (i, ok) in [(3, true), (1, true), (3, false), (99, true), (98, true), (30, false), (98, false)] {
                assert_eq!(from.open_report(&all[i]), ok.then(|| report.clone()), "{profile:?} {i}");
            }
            for n in 0..all[50].len() {
                let mut bad = all[50].clone();
                bad[n] ^= 1;
                assert_eq!(from.open_report(&bad), None);
                assert_eq!(from.open_report(&all[50][..n]), None);
            }
            assert!(from.open_report(&all[50]).is_some());
            // another sender, whose numbers are behind
            let (mut late, mut other) = (Context::pair(profile, &material, true).unwrap().0, report.clone());
            other[4] ^= 1;
            let want = other.clone();
            late.protect_report(&mut other);
            assert_eq!((from.open_report(&other), from.open_report(&other)), (Some(want), None));
            assert!(Context::pair(profile, &material[..50], true).is_none());
        }
        for profile in [SrtpProfile::AES128_CM_SHA1_80, SrtpProfile::AEAD_AES_128_GCM] {
            // packets, over the end of their numbers, some with an extension
            let (to, _) = Context::pair(profile, &material, true).unwrap();
            let (_, from) = Context::pair(profile, &material, false).unwrap();
            let (mut count, mut seen) = (Rollover::default(), Received::default());
            let plain = |i: u16| match i % 2 {
                0 => [&[0x80, 96][..], &i.to_be_bytes(), &[7; 8], &[i as u8; 40]].concat(),
                _ => [&[0x90, 96][..], &i.to_be_bytes(), &[7; 8], &[0xbe, 0xde, 0, 1, 1, 2, 3, 4], &[9; 40]].concat(),
            };
            let all: Vec<Vec<u8>> = (0..200u16)
                .map(|i| {
                    let mut p = plain(65_500u16.wrapping_add(i));
                    to.protect(&mut p, &mut count);
                    p
                })
                .collect();
            for (i, ok) in
                [(0, true), (2, true), (1, true), (1, false), (40, true), (30, true), (190, true), (50, false)]
            {
                let want = plain(65_500u16.wrapping_add(i as u16));
                assert_eq!(from.open(&all[i], &mut seen), ok.then_some(want), "{profile:?} {i}");
            }
            for n in 0..all[191].len() {
                let mut bad = all[191].clone();
                bad[n] ^= 1;
                assert_eq!(from.open(&bad, &mut seen), None);
                assert_eq!(from.open(&all[191][..n], &mut seen), None);
            }
            assert!(from.open(&all[191], &mut seen).is_some());
        }
        assert!(Context::pair(SrtpProfile::AEAD_AES_256_GCM, &[0; 88], true).is_none());
    }

    /// The count of the rollovers is part of the key stream and of the tag.
    #[test]
    fn rollover() {
        let mut r = Rollover::default();
        assert_eq!([65534, 65535, 0, 1].map(|s| r.index(s)), [65534, 65535, 65536, 65537]);
        let (c, _) = Context::pair(SrtpProfile::AES128_CM_SHA1_80, &[7; 60], true).unwrap();
        let packet = [&[0x80, 96, 0, 5, 0, 0, 0, 0, 1, 2, 3, 4][..], &[9; 40]].concat();
        let (mut a, mut b) = (packet.clone(), packet);
        c.protect(&mut a, &mut Rollover::default());
        c.protect(&mut b, &mut Rollover { last: Some(6), count: 0 });
        assert!(a[..12] == b[..12] && a[12..] != b[12..] && a.len() == 62);
    }
}
