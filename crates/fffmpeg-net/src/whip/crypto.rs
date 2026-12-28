//! The cryptography that the DTLS of WebRTC needs, made of what is here for other reasons:
//! `ring` (TLS) and `aes` (SRT, HLS). dimpl checks it with test vectors of its own whenever
//! a configuration is made.
use super::cert;
use aes::cipher::{BlockEncrypt, KeyInit};
use dimpl::crypto::{
    Aad, ActiveKeyExchange, Buf, Cipher, CryptoProvider, Dtls12CipherSuite, Dtls13CipherSuite, HashContext,
    HashProvider, HmacProvider, KeyProvider, Nonce, SecureRandom, SignatureVerifier, SigningKey,
    SupportedDtls12CipherSuite, SupportedDtls13CipherSuite, SupportedKxGroup, TmpBuf,
};
use dimpl::{CryptoError, CryptoOperation, HashAlgorithm, NamedGroup, SignatureAlgorithm};
use ring::{aead, agreement, digest, hmac, rand, rand::SecureRandom as _, signature};
use std::fmt;

type Result<T> = std::result::Result<T, CryptoError>;

fn failed<E>(what: CryptoOperation) -> impl Fn(E) -> CryptoError {
    move |_| CryptoError::OperationFailed(what)
}

struct Gcm(aead::LessSafeKey);

impl fmt::Debug for Gcm {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Gcm")
    }
}

fn nonce(n: &Nonce) -> Result<aead::Nonce> {
    let n = n.get(..aead::NONCE_LEN).ok_or(CryptoError::InvalidNonce)?;
    aead::Nonce::try_assume_unique_for_key(n).map_err(|_| CryptoError::InvalidNonce)
}

impl Cipher for Gcm {
    fn encrypt(&mut self, data: &mut Buf, aad: Aad, n: Nonce) -> Result<()> {
        let aad = aead::Aad::from(&aad[..]);
        let tag = self.0.seal_in_place_separate_tag(nonce(&n)?, aad, data.as_mut());
        data.extend_from_slice(tag.map_err(failed(CryptoOperation::Encrypt))?.as_ref());
        Ok(())
    }

    fn decrypt(&mut self, data: &mut TmpBuf, aad: Aad, n: Nonce) -> Result<()> {
        let plain = self.0.open_in_place(nonce(&n)?, aead::Aad::from(&aad[..]), data.as_mut());
        let len = plain.map_err(failed(CryptoOperation::Decrypt))?.len();
        data.truncate(len);
        Ok(())
    }
}

/// AES-GCM with a key of 128 or 256 bits, for either version of DTLS.
#[derive(Debug)]
struct Suite {
    long: bool,
}

impl Suite {
    fn hash(&self) -> HashAlgorithm {
        if self.long {
            HashAlgorithm::SHA384
        } else {
            HashAlgorithm::SHA256
        }
    }

    fn cipher(&self, key: &[u8]) -> Result<Box<dyn Cipher>> {
        let kind = if self.long { &aead::AES_256_GCM } else { &aead::AES_128_GCM };
        let key = aead::UnboundKey::new(kind, key).map_err(failed(CryptoOperation::CreateCipher))?;
        Ok(Box::new(Gcm(aead::LessSafeKey::new(key))))
    }
}

impl SupportedDtls12CipherSuite for Suite {
    fn suite(&self) -> Dtls12CipherSuite {
        if self.long {
            Dtls12CipherSuite::ECDHE_ECDSA_AES256_GCM_SHA384
        } else {
            Dtls12CipherSuite::ECDHE_ECDSA_AES128_GCM_SHA256
        }
    }
    fn hash_algorithm(&self) -> HashAlgorithm {
        self.hash()
    }
    fn key_lengths(&self) -> (usize, usize, usize) {
        (0, if self.long { 32 } else { 16 }, 4)
    }
    fn explicit_nonce_len(&self) -> usize {
        8
    }
    fn tag_len(&self) -> usize {
        16
    }
    fn create_cipher(&self, key: &[u8]) -> Result<Box<dyn Cipher>> {
        self.cipher(key)
    }
}

// (Only 1.2 is spoken here, but dimpl does not take a provider without this.)
impl SupportedDtls13CipherSuite for Suite {
    fn suite(&self) -> Dtls13CipherSuite {
        if self.long {
            Dtls13CipherSuite::AES_256_GCM_SHA384
        } else {
            Dtls13CipherSuite::AES_128_GCM_SHA256
        }
    }
    fn hash_algorithm(&self) -> HashAlgorithm {
        self.hash()
    }
    fn key_len(&self) -> usize {
        if self.long {
            32
        } else {
            16
        }
    }
    fn iv_len(&self) -> usize {
        12
    }
    fn tag_len(&self) -> usize {
        16
    }
    fn create_cipher(&self, key: &[u8]) -> Result<Box<dyn Cipher>> {
        self.cipher(key)
    }
    fn encrypt_sn(&self, key: &[u8], sample: &[u8; 16]) -> [u8; 16] {
        let mut b = (*sample).into();
        // (dimpl gives keys of `key_len` bytes)
        if self.long {
            aes::Aes256::new_from_slice(key).expect("a key of 32 bytes").encrypt_block(&mut b);
        } else {
            aes::Aes128::new_from_slice(key).expect("a key of 16 bytes").encrypt_block(&mut b);
        }
        b.into()
    }
}

#[derive(Debug)]
struct Group(NamedGroup, &'static agreement::Algorithm);

#[derive(Debug)]
struct Exchange {
    group: NamedGroup,
    kind: &'static agreement::Algorithm,
    own: agreement::EphemeralPrivateKey,
    public: Buf,
}

impl SupportedKxGroup for Group {
    fn name(&self) -> NamedGroup {
        self.0
    }
    fn start_exchange(&self, mut public: Buf) -> Result<Box<dyn ActiveKeyExchange>> {
        let lost = failed(CryptoOperation::GenerateSigningKey);
        let own = agreement::EphemeralPrivateKey::generate(self.1, &rand::SystemRandom::new()).map_err(&lost)?;
        public.clear();
        public.extend_from_slice(own.compute_public_key().map_err(&lost)?.as_ref());
        Ok(Box::new(Exchange { group: self.0, kind: self.1, own, public }))
    }
}

impl ActiveKeyExchange for Exchange {
    fn pub_key(&self) -> &[u8] {
        &self.public
    }
    fn complete(self: Box<Self>, peer: &[u8], out: &mut Buf) -> Result<()> {
        let peer = agreement::UnparsedPublicKey::new(self.kind, peer);
        agreement::agree_ephemeral(self.own, &peer, |secret| {
            out.clear();
            out.extend_from_slice(secret);
        })
        .map_err(failed(CryptoOperation::Decrypt))
    }
    fn group(&self) -> NamedGroup {
        self.group
    }
}

#[derive(Debug)]
struct Signatures;

impl SignatureVerifier for Signatures {
    fn verify_signature(
        &self,
        certificate: &[u8],
        data: &[u8],
        signature: &[u8],
        hash: HashAlgorithm,
        kind: SignatureAlgorithm,
    ) -> Result<()> {
        if kind != SignatureAlgorithm::ECDSA {
            return Err(CryptoError::UnsupportedSignatureAlgorithm(kind));
        }
        let key = cert::public_key(certificate).ok_or(CryptoError::CertificateParseFailed)?;
        let how = match (key.curve, hash) {
            (cert::Curve::P256, HashAlgorithm::SHA256) => &signature::ECDSA_P256_SHA256_ASN1,
            (cert::Curve::P256, HashAlgorithm::SHA384) => &signature::ECDSA_P256_SHA384_ASN1,
            (cert::Curve::P384, HashAlgorithm::SHA256) => &signature::ECDSA_P384_SHA256_ASN1,
            (cert::Curve::P384, HashAlgorithm::SHA384) => &signature::ECDSA_P384_SHA384_ASN1,
            _ => return Err(CryptoError::UnsupportedSignatureAlgorithm(kind)),
        };
        let key = signature::UnparsedPublicKey::new(how, key.point);
        key.verify(data, signature).map_err(failed(CryptoOperation::Decrypt))
    }
}

#[derive(Debug)]
struct Keys;

#[derive(Debug)]
struct Own(signature::EcdsaKeyPair);

impl KeyProvider for Keys {
    fn load_private_key(&self, der: &[u8]) -> Result<Box<dyn SigningKey>> {
        cert::key_pair(der).map(|k| Box::new(Own(k)) as Box<dyn SigningKey>).ok_or(CryptoError::InvalidPrivateKey)
    }
}

impl SigningKey for Own {
    fn sign(&mut self, data: &[u8], _: HashAlgorithm, out: &mut Buf) -> Result<()> {
        let s = self.0.sign(&rand::SystemRandom::new(), data).map_err(failed(CryptoOperation::Sign))?;
        out.clear();
        out.extend_from_slice(s.as_ref());
        Ok(())
    }
    fn algorithm(&self) -> SignatureAlgorithm {
        SignatureAlgorithm::ECDSA
    }
    fn hash_algorithm(&self) -> HashAlgorithm {
        HashAlgorithm::SHA256
    }
    fn supported_hash_algorithms(&self) -> &[HashAlgorithm] {
        &[HashAlgorithm::SHA256]
    }
}

#[derive(Debug)]
struct Common;

impl SecureRandom for Common {
    fn fill(&self, out: &mut [u8]) -> Result<()> {
        rand::SystemRandom::new().fill(out).map_err(failed(CryptoOperation::GenerateSigningKey))
    }
}

struct Hash(digest::Context);

impl fmt::Debug for Hash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Hash")
    }
}

impl HashContext for Hash {
    fn update(&mut self, data: &[u8]) {
        self.0.update(data);
    }
    fn clone_and_finalize(&self, out: &mut Buf) {
        out.clear();
        out.extend_from_slice(self.0.clone().finish().as_ref());
    }
}

impl HashProvider for Common {
    fn create_hash(&self, kind: HashAlgorithm) -> Box<dyn HashContext> {
        let kind = if kind == HashAlgorithm::SHA384 { &digest::SHA384 } else { &digest::SHA256 };
        Box::new(Hash(digest::Context::new(kind)))
    }
}

impl HmacProvider for Common {
    fn hmac(&self, hash: HashAlgorithm, key: &[u8], data: &[u8], out: &mut [u8]) -> Result<usize> {
        let kind = match hash {
            HashAlgorithm::SHA256 => hmac::HMAC_SHA256,
            HashAlgorithm::SHA384 => hmac::HMAC_SHA384,
            _ => return Err(CryptoError::UnsupportedHmacHash(hash)),
        };
        let tag = hmac::sign(&hmac::Key::new(kind, key), data);
        let tag = tag.as_ref();
        let to = out.get_mut(..tag.len()).ok_or(CryptoError::OperationFailed(CryptoOperation::ComputeHmac))?;
        to.copy_from_slice(tag);
        Ok(tag.len())
    }
}

static X25519: Group = Group(NamedGroup::X25519, &agreement::X25519);
static P256: Group = Group(NamedGroup::Secp256r1, &agreement::ECDH_P256);
static P384: Group = Group(NamedGroup::Secp384r1, &agreement::ECDH_P384);

static GROUPS: [&dyn SupportedKxGroup; 3] = [&X25519, &P256, &P384];

pub fn provider() -> CryptoProvider {
    CryptoProvider {
        kx_groups: &GROUPS,
        signature_verification: &Signatures,
        key_provider: &Keys,
        secure_random: &Common,
        hash_provider: &Common,
        hmac_provider: &Common,
        cipher_suites: &[&Suite { long: false }, &Suite { long: true }],
        dtls13_cipher_suites: &[&Suite { long: false }, &Suite { long: true }],
    }
}

#[cfg(test)]
mod tests {
    /// Ciphers, key exchange, signatures, hashes, HMAC and the key derivation, all with the
    /// vectors that come with dimpl.
    #[test]
    fn vectors_of_dimpl() {
        super::provider().validate().unwrap();
    }
}
