//! Shared helpers: checksums, MD5 and Vorbis comments.
use fffmpeg_core::{Error, Metadata, Result};

// ---------------------------------------------------------------------------------
// CRC
// ---------------------------------------------------------------------------------

const fn make_crc8() -> [u8; 256] {
    let mut t = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        let mut c = i as u8;
        let mut k = 0;
        while k < 8 {
            c = if c & 0x80 != 0 { (c << 1) ^ 0x07 } else { c << 1 };
            k += 1;
        }
        t[i] = c;
        i += 1;
    }
    t
}

const fn make_crc16() -> [[u16; 256]; 8] {
    let mut t = [[0u16; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut c = (i as u16) << 8;
        let mut k = 0;
        while k < 8 {
            c = if c & 0x8000 != 0 { (c << 1) ^ 0x8005 } else { c << 1 };
            k += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    // t[s][b] = CRC of byte b followed by s zero bytes (slicing-by-8).
    let mut s = 1;
    while s < 8 {
        let mut i = 0;
        while i < 256 {
            let prev = t[s - 1][i];
            t[s][i] = (prev << 8) ^ t[0][(prev >> 8) as usize];
            i += 1;
        }
        s += 1;
    }
    t
}

const fn make_crc32() -> [[u32; 256]; 4] {
    let mut t = [[0u32; 256]; 4];
    let mut i = 0;
    while i < 256 {
        let mut c = (i as u32) << 24;
        let mut k = 0;
        while k < 8 {
            c = if c & 0x8000_0000 != 0 { (c << 1) ^ 0x04c1_1db7 } else { c << 1 };
            k += 1;
        }
        t[0][i] = c;
        i += 1;
    }
    let mut s = 1;
    while s < 4 {
        let mut i = 0;
        while i < 256 {
            let prev = t[s - 1][i];
            t[s][i] = (prev << 8) ^ t[0][(prev >> 24) as usize];
            i += 1;
        }
        s += 1;
    }
    t
}

static CRC8: [u8; 256] = make_crc8();
static CRC16_SLICES: [[u16; 256]; 8] = make_crc16();
/// Byte-at-a-time CRC-16 table (polynomial 0x8005).
pub(crate) static CRC16: [u16; 256] = CRC16_SLICES[0];
static CRC32: [[u32; 256]; 4] = make_crc32();

/// CRC-8, polynomial `x^8 + x^2 + x + 1`, initial value 0 (FLAC frame headers).
pub fn crc8(data: &[u8]) -> u8 {
    data.iter().fold(0u8, |c, &b| CRC8[(c ^ b) as usize])
}

/// Continue a CRC-16 (polynomial 0x8005, MSB first, as used by FLAC frames and AC-3).
#[inline]
pub fn crc16_update(mut crc: u16, data: &[u8]) -> u16 {
    let t = &CRC16_SLICES;
    let mut chunks = data.chunks_exact(8);
    for c in &mut chunks {
        let x = u64::from_be_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]) ^ ((crc as u64) << 48);
        crc = t[7][(x >> 56) as usize]
            ^ t[6][(x >> 48) as usize & 255]
            ^ t[5][(x >> 40) as usize & 255]
            ^ t[4][(x >> 32) as usize & 255]
            ^ t[3][(x >> 24) as usize & 255]
            ^ t[2][(x >> 16) as usize & 255]
            ^ t[1][(x >> 8) as usize & 255]
            ^ t[0][x as usize & 255];
    }
    for &b in chunks.remainder() {
        crc = (crc << 8) ^ CRC16[((crc >> 8) as u8 ^ b) as usize];
    }
    crc
}

/// CRC-16, polynomial 0x8005, initial value 0 (FLAC frame footer).
pub fn crc16(data: &[u8]) -> u16 {
    crc16_update(0, data)
}

/// Continue an Ogg page CRC-32 (polynomial 0x04c11db7, no reflection, initial value 0).
pub fn ogg_crc_update(mut crc: u32, data: &[u8]) -> u32 {
    let mut chunks = data.chunks_exact(4);
    for c in &mut chunks {
        crc ^= u32::from_be_bytes([c[0], c[1], c[2], c[3]]);
        crc = CRC32[3][(crc >> 24) as usize]
            ^ CRC32[2][((crc >> 16) & 0xff) as usize]
            ^ CRC32[1][((crc >> 8) & 0xff) as usize]
            ^ CRC32[0][(crc & 0xff) as usize];
    }
    for &b in chunks.remainder() {
        crc = (crc << 8) ^ CRC32[0][((crc >> 24) as u8 ^ b) as usize];
    }
    crc
}

// ---------------------------------------------------------------------------------
// MD5 (RFC 1321)
// ---------------------------------------------------------------------------------

/// Incremental MD5.
#[derive(Clone)]
pub struct Md5 {
    state: [u32; 4],
    buf: [u8; 64],
    buf_len: usize,
    total: u64,
}

const MD5_S: [u32; 64] = [
    7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20, 5, 9, 14, 20,
    4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15,
    21,
];

const fn make_md5_k() -> [u32; 64] {
    // floor(2^32 * |sin(i + 1)|), tabulated from RFC 1321.
    [
        0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501, 0x698098d8,
        0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340,
        0x265e5a51, 0xe9b6c7aa, 0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87,
        0x455a14ed, 0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c,
        0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05, 0xd9d4d039,
        0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92,
        0xffeff47d, 0x85845dd1, 0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb,
        0xeb86d391,
    ]
}
static MD5_K: [u32; 64] = make_md5_k();

impl Default for Md5 {
    fn default() -> Self {
        Md5::new()
    }
}

impl Md5 {
    pub fn new() -> Md5 {
        Md5 { state: [0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476], buf: [0; 64], buf_len: 0, total: 0 }
    }

    #[inline]
    fn block(state: &mut [u32; 4], block: &[u8]) {
        let mut m = [0u32; 16];
        for (w, c) in m.iter_mut().zip(block.chunks_exact(4)) {
            *w = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
        let [mut a, mut b, mut c, mut d] = *state;
        // One step: a = b + rotl(a + f + k + m, s), then rotate the roles of a..d.
        macro_rules! round {
            ($range:expr, $f:expr, $g:expr) => {
                for i in $range {
                    let f: u32 = $f(b, c, d);
                    let g: usize = $g(i);
                    let t = a.wrapping_add(f).wrapping_add(MD5_K[i]).wrapping_add(m[g & 15]);
                    a = d;
                    d = c;
                    c = b;
                    b = b.wrapping_add(t.rotate_left(MD5_S[i]));
                }
            };
        }
        round!(0..16, |b: u32, c: u32, d: u32| d ^ (b & (c ^ d)), |i: usize| i);
        round!(16..32, |b: u32, c: u32, d: u32| c ^ (d & (b ^ c)), |i: usize| 5 * i + 1);
        round!(32..48, |b: u32, c: u32, d: u32| b ^ c ^ d, |i: usize| 3 * i + 5);
        round!(48..64, |b: u32, c: u32, d: u32| c ^ (b | !d), |i: usize| 7 * i);
        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total = self.total.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len < 64 {
                return;
            }
            let b = self.buf;
            Md5::block(&mut self.state, &b);
            self.buf_len = 0;
        }
        let mut chunks = data.chunks_exact(64);
        for c in &mut chunks {
            Md5::block(&mut self.state, c);
        }
        let rem = chunks.remainder();
        self.buf[..rem.len()].copy_from_slice(rem);
        self.buf_len = rem.len();
    }

    pub fn finish(mut self) -> [u8; 16] {
        let bits = self.total.wrapping_mul(8);
        let mut pad = [0u8; 72];
        pad[0] = 0x80;
        let pad_len = if self.buf_len < 56 { 56 - self.buf_len } else { 120 - self.buf_len };
        pad[pad_len..pad_len + 8].copy_from_slice(&bits.to_le_bytes());
        let total = self.total;
        self.update(&pad[..pad_len + 8]);
        self.total = total;
        let mut out = [0u8; 16];
        for (o, s) in out.chunks_exact_mut(4).zip(self.state) {
            o.copy_from_slice(&s.to_le_bytes());
        }
        out
    }

    pub fn digest(data: &[u8]) -> [u8; 16] {
        let mut m = Md5::new();
        m.update(data);
        m.finish()
    }
}

// ---------------------------------------------------------------------------------
// Vorbis comments
// ---------------------------------------------------------------------------------

/// Vendor string written into comment headers created by FFFmpeg.
pub const VENDOR: &str = "FFFmpeg";

/// Like ffmpeg, four names are translated and every other key is kept as the file spells
/// it (`TITLE`, `Genre`, ...); lookups are case-insensitive everywhere.
fn vc_key_to_meta(key: &str) -> String {
    match key.to_ascii_lowercase().as_str() {
        "albumartist" | "album artist" => "album_artist".into(),
        "tracknumber" => "track".into(),
        "discnumber" => "disc".into(),
        "description" => "comment".into(),
        _ => key.to_string(),
    }
}

fn meta_key_to_vc(key: &str) -> String {
    match key.to_ascii_lowercase().as_str() {
        "album_artist" => "ALBUMARTIST".into(),
        "track" => "TRACKNUMBER".into(),
        "disc" => "DISCNUMBER".into(),
        "comment" => "DESCRIPTION".into(),
        // a field name is printable ASCII without '='
        _ => key.chars().map(|c| if (' '..='}').contains(&c) && c != '=' { c } else { '_' }).collect(),
    }
}

/// Parse a Vorbis comment block body (vendor string + comments). Returns the vendor
/// string; tags are merged into `meta` (ffmpeg style names, the file's own spelling otherwise).
/// Embedded pictures (`METADATA_BLOCK_PICTURE`) are skipped. Truncated blocks keep
/// what could be parsed.
pub fn parse_vorbis_comment(data: &[u8], meta: &mut Metadata) -> Result<String> {
    fn take<'a>(d: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
        if d.len() < n {
            return None;
        }
        let (a, b) = d.split_at(n);
        *d = b;
        Some(a)
    }
    fn u32le(d: &mut &[u8]) -> Option<usize> {
        take(d, 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
    }
    let mut d = data;
    let bad = || Error::invalid("truncated Vorbis comment header");
    let vlen = u32le(&mut d).ok_or_else(bad)?;
    let vendor = String::from_utf8_lossy(take(&mut d, vlen).ok_or_else(bad)?).into_owned();
    let count = u32le(&mut d).ok_or_else(bad)?;
    for _ in 0..count {
        let Some(len) = u32le(&mut d) else { break };
        let Some(raw) = take(&mut d, len) else { break };
        let Some(eq) = raw.iter().position(|&b| b == b'=') else { continue };
        let key = String::from_utf8_lossy(&raw[..eq]);
        if key.is_empty() || key.eq_ignore_ascii_case("METADATA_BLOCK_PICTURE") || key.eq_ignore_ascii_case("COVERART")
        {
            continue;
        }
        let value = String::from_utf8_lossy(&raw[eq + 1..]).into_owned();
        let key = vc_key_to_meta(&key);
        // Repeated keys (multiple artists, ...) are joined like ffmpeg does.
        match meta.0.iter_mut().find(|(k, _)| k.eq_ignore_ascii_case(&key)) {
            Some(e) => {
                e.1.push(';');
                e.1.push_str(&value);
            }
            None => meta.0.push((key, value)),
        }
    }
    Ok(vendor)
}

/// Serialise a Vorbis comment block body.
pub fn build_vorbis_comment(vendor: &str, meta: &Metadata) -> Vec<u8> {
    let mut out = Vec::with_capacity(64);
    out.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
    out.extend_from_slice(vendor.as_bytes());
    let items: Vec<String> = meta
        .iter()
        .filter(|(k, v)| !k.is_empty() && !v.is_empty())
        .map(|(k, v)| format!("{}={}", meta_key_to_vc(k), v))
        .collect();
    out.extend_from_slice(&(items.len() as u32).to_le_bytes());
    for it in items {
        out.extend_from_slice(&(it.len() as u32).to_le_bytes());
        out.extend_from_slice(it.as_bytes());
    }
    out
}

/// Split Xiph-laced codec headers (`0x02, len, len, id, comment, setup`) into packets.
pub fn split_xiph_headers(extradata: &[u8]) -> Result<Vec<&[u8]>> {
    let bad = || Error::invalid("malformed Xiph laced extradata");
    let n = *extradata.first().ok_or_else(bad)? as usize + 1;
    let mut pos = 1;
    let mut sizes = Vec::with_capacity(n);
    for _ in 0..n - 1 {
        let mut size = 0usize;
        loop {
            let b = *extradata.get(pos).ok_or_else(bad)?;
            pos += 1;
            size += b as usize;
            if b != 255 {
                break;
            }
        }
        sizes.push(size);
    }
    let mut out = Vec::with_capacity(n);
    for s in sizes {
        out.push(extradata.get(pos..pos + s).ok_or_else(bad)?);
        pos += s;
    }
    out.push(&extradata[pos..]);
    Ok(out)
}

/// Build Xiph-laced extradata from header packets.
pub fn lace_xiph_headers(packets: &[&[u8]]) -> Vec<u8> {
    let mut out = Vec::new();
    if packets.is_empty() {
        return out;
    }
    out.push((packets.len() - 1) as u8);
    for p in &packets[..packets.len() - 1] {
        let mut l = p.len();
        while l >= 255 {
            out.push(255);
            l -= 255;
        }
        out.push(l as u8);
    }
    for p in packets {
        out.extend_from_slice(p);
    }
    out
}

/// Run a closure only when the system `ffmpeg` exists (interop tests).
#[cfg(test)]
pub(crate) mod testutil {
    use std::path::PathBuf;
    use std::process::Command;

    pub fn have(tool: &str) -> bool {
        Command::new("which").arg(tool).output().map(|o| o.status.success()).unwrap_or(false)
    }

    /// A unique temporary directory, removed on drop.
    pub struct TempDir(pub PathBuf);
    impl TempDir {
        pub fn new(tag: &str) -> TempDir {
            use std::sync::atomic::{AtomicU32, Ordering};
            static N: AtomicU32 = AtomicU32::new(0);
            let p = std::env::temp_dir().join(format!(
                "fffmpeg-audio-{}-{}-{}",
                tag,
                std::process::id(),
                N.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir_all(&p).unwrap();
            TempDir(p)
        }
        pub fn path(&self, name: &str) -> String {
            self.0.join(name).to_string_lossy().into_owned()
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Run ffmpeg with the given arguments; panics when it fails.
    pub fn ffmpeg(args: &[&str]) {
        let out = Command::new("ffmpeg")
            .args(["-hide_banner", "-loglevel", "error", "-nostdin", "-y"])
            .args(args)
            .output()
            .unwrap();
        assert!(out.status.success(), "ffmpeg {:?} failed: {}", args, String::from_utf8_lossy(&out.stderr));
    }

    pub fn ffprobe(args: &[&str]) -> String {
        let out = Command::new("ffprobe").args(["-v", "error"]).args(args).output().unwrap();
        assert!(out.status.success(), "ffprobe {:?} failed: {}", args, String::from_utf8_lossy(&out.stderr));
        String::from_utf8_lossy(&out.stdout).into_owned()
    }

    /// Deterministic "music-like" stereo test signal: a few detuned tones with slow
    /// amplitude modulation plus a little noise. Returns planar i32 samples scaled to
    /// `bits` bits.
    pub fn synth(channels: usize, samples: usize, rate: u32, bits: u32) -> Vec<Vec<i32>> {
        let amp = ((1i64 << (bits - 1)) - 1) as f64;
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut out = vec![Vec::with_capacity(samples); channels];
        for i in 0..samples {
            let t = i as f64 / rate as f64;
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let noise = ((seed >> 33) as f64 / (1u64 << 31) as f64 - 0.5) * 0.004;
            for (c, ch) in out.iter_mut().enumerate() {
                let ph = c as f64 * 0.37;
                let env = 0.6 + 0.4 * (t * 1.3 + ph).sin();
                let v = 0.30 * (2.0 * std::f64::consts::PI * 220.0 * t + ph).sin()
                    + 0.20 * (2.0 * std::f64::consts::PI * 441.3 * t * (1.0 + 0.01 * c as f64)).sin()
                    + 0.10 * (2.0 * std::f64::consts::PI * 1319.0 * t + 2.0 * ph).sin()
                    + 0.05 * (2.0 * std::f64::consts::PI * 5274.0 * t).sin();
                ch.push(((v * env + noise) * amp).round() as i32);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn md5_vectors() {
        let hex = |d: [u8; 16]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
        assert_eq!(hex(Md5::digest(b"")), "d41d8cd98f00b204e9800998ecf8427e");
        assert_eq!(hex(Md5::digest(b"abc")), "900150983cd24fb0d6963f7d28e17f72");
        assert_eq!(
            hex(Md5::digest(b"12345678901234567890123456789012345678901234567890123456789012345678901234567890")),
            "57edf4a22be3c955ac49da2e2107b67a"
        );
        let mut m = Md5::new();
        for chunk in b"The quick brown fox jumps over the lazy dog".chunks(5) {
            m.update(chunk);
        }
        assert_eq!(hex(m.finish()), "9e107d9d372bb6826bd81d3542a419d6");
    }

    #[test]
    fn crcs() {
        assert_eq!(crc8(b"123456789"), 0xf4);
        assert_eq!(crc16(b"123456789"), 0xfee8);
        let long: Vec<u8> = (0..1000u32).map(|i| (i * 31 + 7) as u8).collect();
        let slow = long.iter().fold(0u16, |c, &b| (c << 8) ^ CRC16[((c >> 8) as u8 ^ b) as usize]);
        assert_eq!(crc16(&long), slow);
        assert_eq!(crc16_update(crc16(&long[..333]), &long[333..]), slow);
        // CRC-32/MPEG-2 style without the initial / final inversion.
        assert_eq!(ogg_crc_update(0, b"123456789"), 0x89a1897f);
        assert_eq!(ogg_crc_update(ogg_crc_update(0, b"1234"), b"56789"), 0x89a1897f);
    }

    #[test]
    fn vorbis_comment_roundtrip() {
        let mut m = Metadata::new();
        m.set("title", "Hello");
        m.set("album_artist", "Någon");
        m.set("track", "3");
        let raw = build_vorbis_comment("vendor", &m);
        let mut back = Metadata::new();
        assert_eq!(parse_vorbis_comment(&raw, &mut back).unwrap(), "vendor");
        assert_eq!(back, m);
        assert!(parse_vorbis_comment(&raw[..5], &mut back).is_err());
    }

    #[test]
    fn xiph_lacing() {
        let a = vec![1u8; 30];
        let b = vec![2u8; 600];
        let c = vec![3u8; 10];
        let l = lace_xiph_headers(&[&a, &b, &c]);
        let s = split_xiph_headers(&l).unwrap();
        assert_eq!(s, vec![&a[..], &b[..], &c[..]]);
        assert!(split_xiph_headers(&[2, 200, 200, 0]).is_err());
    }
}
