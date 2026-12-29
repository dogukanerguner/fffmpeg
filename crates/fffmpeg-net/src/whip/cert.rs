//! Certificates for DTLS. In WebRTC they carry nothing but a key: who it belongs to is said
//! by its fingerprint in the session description. So ours is made on the spot, and of the
//! peer's only the key is read (X.509: RFC 5280, DER: X.690, keys: RFC 5480).
use ring::rand::{SecureRandom, SystemRandom};
use ring::signature::{EcdsaKeyPair, KeyPair, ECDSA_P256_SHA256_ASN1_SIGNING};
use ring::{digest, pkcs8};

const EC_KEY: &[u8] = &[0x2a, 0x86, 0x48, 0xce, 0x3d, 2, 1];
const P256: &[u8] = &[0x2a, 0x86, 0x48, 0xce, 0x3d, 3, 1, 7];
const P384: &[u8] = &[0x2b, 0x81, 4, 0, 0x22];
const ECDSA_SHA256: &[u8] = &[0x2a, 0x86, 0x48, 0xce, 0x3d, 4, 3, 2];
const COMMON_NAME: &[u8] = &[0x55, 4, 3];

const INTEGER: u8 = 2;
const BITS: u8 = 3;
const OID: u8 = 6;
const TEXT: u8 = 0x0c;
const TIME: u8 = 0x17;
const SEQUENCE: u8 = 0x30;
const SET: u8 = 0x31;
const VERSION: u8 = 0xa0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Curve {
    P256,
    P384,
}

pub struct PublicKey<'a> {
    pub curve: Curve,
    /// Uncompressed.
    pub point: &'a [u8],
}

/// Take one element off the front: its tag and contents.
fn take<'a>(b: &mut &'a [u8]) -> Option<(u8, &'a [u8])> {
    let [tag, first, rest @ ..] = *b else { return None };
    // (tags of several bytes do not occur in what is read here)
    if tag & 31 == 31 {
        return None;
    }
    let (len, rest) = match *first {
        n @ 0..=0x7f => (n as usize, rest),
        n @ 0x81..=0x84 => {
            let (len, rest) = rest.split_at_checked((n & 0x7f) as usize)?;
            (len.iter().fold(0usize, |a, b| a << 8 | *b as usize), rest)
        }
        _ => return None,
    };
    let (inside, rest) = rest.split_at_checked(len)?;
    *b = rest;
    Some((*tag, inside))
}

fn want<'a>(b: &mut &'a [u8], tag: u8) -> Option<&'a [u8]> {
    take(b).filter(|(t, _)| *t == tag).map(|(_, inside)| inside)
}

/// The key in a certificate, if it is one for ECDSA on a curve we know.
pub fn public_key(der: &[u8]) -> Option<PublicKey<'_>> {
    let mut all = der;
    let mut outer = want(&mut all, SEQUENCE)?;
    let mut b = want(&mut outer, SEQUENCE)?;
    if b.first() == Some(&VERSION) {
        take(&mut b)?;
    }
    want(&mut b, INTEGER)?;
    // signature algorithm, issuer, validity, subject
    for _ in 0..4 {
        want(&mut b, SEQUENCE)?;
    }
    let mut info = want(&mut b, SEQUENCE)?;
    let mut kind = want(&mut info, SEQUENCE)?;
    if want(&mut kind, OID)? != EC_KEY {
        return None;
    }
    let (curve, len) = match want(&mut kind, OID)? {
        P256 => (Curve::P256, 65),
        P384 => (Curve::P384, 97),
        _ => return None,
    };
    match want(&mut info, BITS)? {
        // no unused bits, and both coordinates
        [0, point @ ..] if point.len() == len && point[0] == 4 => Some(PublicKey { curve, point }),
        _ => None,
    }
}

fn element(tag: u8, parts: &[&[u8]]) -> Vec<u8> {
    let n: usize = parts.iter().map(|p| p.len()).sum();
    let mut out = vec![tag];
    match n {
        0..=0x7f => out.push(n as u8),
        0x80..=0xff => out.extend([0x81, n as u8]),
        _ => out.extend([0x82, (n >> 8) as u8, n as u8]),
    }
    parts.iter().for_each(|p| out.extend_from_slice(p));
    out
}

pub fn key_pair(pkcs8: &[u8]) -> Option<EcdsaKeyPair> {
    EcdsaKeyPair::from_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, pkcs8, &SystemRandom::new()).ok()
}

/// A new key and a certificate for it, signed by itself. `None`: the system gives no
/// random numbers.
pub fn generate() -> Option<dimpl::DtlsCertificate> {
    let random = SystemRandom::new();
    let private: pkcs8::Document = EcdsaKeyPair::generate_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, &random).ok()?;
    let key = key_pair(private.as_ref())?;
    let mut serial = [0; 12];
    random.fill(&mut serial).ok()?;
    serial[0] = serial[0] & 0x3f | 0x40; // positive, and without a zero in front
    let signing = element(SEQUENCE, &[&element(OID, &[ECDSA_SHA256])]);
    let common = element(SEQUENCE, &[&element(OID, &[COMMON_NAME]), &element(TEXT, &[b"fffmpeg"])]);
    let name = element(SEQUENCE, &[&element(SET, &[&common])]);
    // (nobody has to have the right time to talk to us)
    let dates = element(SEQUENCE, &[&element(TIME, &[b"200101000000Z"]), &element(TIME, &[b"491231235959Z"])]);
    let kind = element(SEQUENCE, &[&element(OID, &[EC_KEY]), &element(OID, &[P256])]);
    let info = element(SEQUENCE, &[&kind, &element(BITS, &[&[0], key.public_key().as_ref()])]);
    let version = element(VERSION, &[&element(INTEGER, &[&[2]])]);
    let serial = element(INTEGER, &[&serial]);
    let body = element(SEQUENCE, &[&version, &serial, &signing, &name, &dates, &name, &info]);
    let signature = key.sign(&random, &body).ok()?;
    let certificate = element(SEQUENCE, &[&body, &signing, &element(BITS, &[&[0], signature.as_ref()])]);
    Some(dimpl::DtlsCertificate { certificate, private_key: private.as_ref().to_vec() })
}

/// The value of `a=fingerprint` (RFC 8122) for a certificate. `None`: a hash that is not
/// known, or too weak.
pub fn fingerprint(hash: &str, certificate: &[u8]) -> Option<String> {
    let kind = match hash.to_ascii_lowercase().as_str() {
        "sha-256" => &digest::SHA256,
        "sha-384" => &digest::SHA384,
        "sha-512" => &digest::SHA512,
        _ => return None,
    };
    let d = digest::digest(kind, certificate);
    Some(d.as_ref().iter().map(|b| format!("{b:02X}")).collect::<Vec<_>>().join(":"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use ring::signature::{UnparsedPublicKey, ECDSA_P256_SHA256_ASN1};

    #[test]
    fn own_certificate() {
        let c = generate().unwrap();
        let der = &c.certificate[..];
        let key = public_key(der).unwrap();
        assert_eq!((key.curve, key.point), (Curve::P256, key_pair(&c.private_key).unwrap().public_key().as_ref()));
        // it signs itself
        let mut outer = want(&mut &der[..], SEQUENCE).unwrap();
        let whole = outer;
        take(&mut outer).unwrap();
        let body = &whole[..whole.len() - outer.len()];
        want(&mut outer, SEQUENCE).unwrap();
        let signature = &want(&mut outer, BITS).unwrap()[1..];
        UnparsedPublicKey::new(&ECDSA_P256_SHA256_ASN1, key.point).verify(body, signature).unwrap();
        assert!(outer.is_empty());
        assert_ne!(generate().unwrap().certificate, c.certificate);
        // damaged ones are refused without a panic
        for n in 0..der.len() {
            assert!(public_key(&der[..n]).is_none());
            let mut d = der.to_vec();
            for v in [0, 0x80, 0xff, d[n] ^ 1] {
                d[n] = v;
                public_key(&d);
            }
        }
    }

    #[test]
    fn fingerprints() {
        assert!(fingerprint("SHA-256", b"abc").unwrap().starts_with("BA:78:16:BF:8F:01:CF:EA:41:41:40:DE"));
        assert_eq!(fingerprint("sha-512", b"").unwrap().len(), 64 * 3 - 1);
        assert!(fingerprint("sha-1", b"abc").is_none());
    }
}
