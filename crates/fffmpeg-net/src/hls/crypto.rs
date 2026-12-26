//! AES-128-CBC segment decryption (`#EXT-X-KEY:METHOD=AES-128`), PKCS#7 padded.
use aes::cipher::{generic_array::GenericArray, BlockDecrypt, KeyInit};
use aes::Aes128;
use std::io::{self, Read};

const BLOCK: usize = 16;
const CHUNK: usize = 64 * 1024;

/// Decrypts a ciphertext stream on the fly.
pub struct AesCbcReader<R: Read> {
    inner: R,
    cipher: Aes128,
    /// Previous ciphertext block (the IV for the first one).
    prev: [u8; BLOCK],
    /// Ciphertext not yet decrypted (always less than one chunk).
    pending: Vec<u8>,
    /// Decrypted bytes not yet handed out.
    plain: Vec<u8>,
    plain_pos: usize,
    eof: bool,
}

impl<R: Read> AesCbcReader<R> {
    pub fn new(inner: R, key: &[u8; 16], iv: &[u8; 16]) -> AesCbcReader<R> {
        AesCbcReader {
            inner,
            cipher: Aes128::new(GenericArray::from_slice(key)),
            prev: *iv,
            pending: Vec::with_capacity(CHUNK + BLOCK),
            plain: Vec::with_capacity(CHUNK + BLOCK),
            plain_pos: 0,
            eof: false,
        }
    }

    fn decrypt_blocks(&mut self, n: usize) {
        self.plain.clear();
        self.plain_pos = 0;
        for block in self.pending[..n].chunks_exact(BLOCK) {
            let mut b = GenericArray::clone_from_slice(block);
            self.cipher.decrypt_block(&mut b);
            for (o, p) in b.iter_mut().zip(self.prev.iter()) {
                *o ^= *p;
            }
            self.plain.extend_from_slice(&b);
            self.prev.copy_from_slice(block);
        }
        self.pending.drain(..n);
    }

    /// Refill `plain`. The last block is held back until the end of the input is known,
    /// because it carries the padding.
    fn refill(&mut self) -> io::Result<()> {
        let mut tmp = [0u8; 16 * 1024];
        while !self.eof && self.pending.len() < CHUNK {
            let n = match self.inner.read(&mut tmp) {
                Ok(n) => n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            };
            if n == 0 {
                self.eof = true;
            } else {
                self.pending.extend_from_slice(&tmp[..n]);
            }
        }
        if self.eof {
            if self.pending.len() % BLOCK != 0 {
                // Truncated ciphertext: decrypt what is complete and drop the tail.
                let whole = self.pending.len() / BLOCK * BLOCK;
                self.decrypt_blocks(whole);
                self.pending.clear();
                return Ok(());
            }
            let n = self.pending.len();
            self.decrypt_blocks(n);
            // Strip PKCS#7 padding when it is well formed (some packagers omit it).
            if let Some(&pad) = self.plain.last() {
                let pad = pad as usize;
                let len = self.plain.len();
                if (1..=BLOCK).contains(&pad)
                    && pad <= len
                    && self.plain[len - pad..].iter().all(|b| *b as usize == pad)
                {
                    self.plain.truncate(len - pad);
                }
            }
        } else {
            let keep = BLOCK;
            let n = (self.pending.len() - keep) / BLOCK * BLOCK;
            self.decrypt_blocks(n);
        }
        Ok(())
    }
}

impl<R: Read> Read for AesCbcReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        while self.plain_pos >= self.plain.len() {
            if self.eof && self.pending.is_empty() {
                return Ok(0);
            }
            self.refill()?;
            if self.eof && self.pending.is_empty() && self.plain.is_empty() {
                return Ok(0);
            }
        }
        let n = buf.len().min(self.plain.len() - self.plain_pos);
        buf[..n].copy_from_slice(&self.plain[self.plain_pos..self.plain_pos + n]);
        self.plain_pos += n;
        Ok(n)
    }
}

/// The implicit IV of a segment without an `IV` attribute: its media sequence number as a
/// 128-bit big-endian integer.
pub fn sequence_iv(seq: u64) -> [u8; 16] {
    let mut iv = [0u8; 16];
    iv[8..].copy_from_slice(&seq.to_be_bytes());
    iv
}

/// AES-128-CBC with PKCS#7 padding: how an HLS muxer encrypts one media segment.
pub fn encrypt(plain: &[u8], key: &[u8; 16], iv: &[u8; 16]) -> Vec<u8> {
    use aes::cipher::BlockEncrypt;
    let cipher = Aes128::new(GenericArray::from_slice(key));
    let pad = BLOCK - plain.len() % BLOCK;
    let mut data = Vec::with_capacity(plain.len() + pad);
    data.extend_from_slice(plain);
    data.extend(std::iter::repeat(pad as u8).take(pad));
    let mut prev = *iv;
    for block in data.chunks_exact_mut(BLOCK) {
        for (b, p) in block.iter_mut().zip(prev.iter()) {
            *b ^= *p;
        }
        let mut g = GenericArray::clone_from_slice(block);
        cipher.encrypt_block(&mut g);
        block.copy_from_slice(&g);
        prev.copy_from_slice(block);
    }
    data
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Yields at most `step` bytes per call.
    struct Dribble<'a>(&'a [u8], usize);
    impl Read for Dribble<'_> {
        fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
            let n = self.0.len().min(self.1).min(buf.len());
            buf[..n].copy_from_slice(&self.0[..n]);
            self.0 = &self.0[n..];
            Ok(n)
        }
    }

    #[test]
    fn nist_vector() {
        // NIST SP 800-38A F.2.2 CBC-AES128.Decrypt, first block.
        let key = [0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6, 0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf, 0x4f, 0x3c];
        let iv: [u8; 16] = std::array::from_fn(|i| i as u8);
        let ct = [0x76, 0x49, 0xab, 0xac, 0x81, 0x19, 0xb2, 0x46, 0xce, 0xe9, 0x8e, 0x9b, 0x12, 0xe9, 0x19, 0x7d];
        let pt = [0x6b, 0xc1, 0xbe, 0xe2, 0x2e, 0x40, 0x9f, 0x96, 0xe9, 0x3d, 0x7e, 0x11, 0x73, 0x93, 0x17, 0x2a];
        let mut out = Vec::new();
        AesCbcReader::new(&ct[..], &key, &iv).read_to_end(&mut out).unwrap();
        assert_eq!(out, pt);
    }

    #[test]
    fn roundtrip_all_lengths_and_read_sizes() {
        let key = [7u8; 16];
        let iv = sequence_iv(0x0102_0304);
        assert_eq!(iv[12..], [1, 2, 3, 4]);
        for len in [0usize, 1, 15, 16, 17, 31, 32, 1000, CHUNK - 1, CHUNK, CHUNK + 1, 3 * CHUNK + 5] {
            let plain: Vec<u8> = (0..len).map(|i| (i * 31 + 7) as u8).collect();
            let ct = encrypt(&plain, &key, &iv);
            for step in [1usize, 7, 4096, 1 << 20] {
                if step == 1 && len > 2000 {
                    continue;
                }
                let mut out = Vec::new();
                AesCbcReader::new(Dribble(&ct, step), &key, &iv).read_to_end(&mut out).unwrap();
                assert_eq!(out, plain, "len {len} step {step}");
            }
        }
    }

    #[test]
    fn truncated_ciphertext_yields_whole_blocks() {
        let key = [9u8; 16];
        let iv = [3u8; 16];
        let plain: Vec<u8> = (0..64u8).collect();
        let ct = encrypt(&plain, &key, &iv);
        let mut out = Vec::new();
        AesCbcReader::new(&ct[..40], &key, &iv).read_to_end(&mut out).unwrap();
        assert_eq!(out, &plain[..32]);
    }
}
