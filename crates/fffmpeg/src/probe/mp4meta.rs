//! What ffmpeg's MOV demuxer reports about a track beyond the common stream fields: the
//! language as stored, the vendor and the compressor name of the sample description, and the
//! tracks it shows as data streams.
use std::io::{Read, Seek, SeekFrom};

#[derive(Clone, Debug, Default)]
pub struct Track {
    pub id: u32,
    /// `mdhd` language, `None` when the code does not name one.
    pub language: Option<String>,
    pub handler_name: String,
    /// Handler type (`vide`, `soun`, `text`, ...).
    pub handler: [u8; 4],
    pub fourcc: [u8; 4],
    pub vendor: [u8; 4],
    /// Compressor name of a video sample description.
    pub compressor: String,
    pub timescale: u32,
    /// `mdhd` creation time, seconds since 1904 (0: not set).
    pub created: u64,
    pub duration: u64,
    pub samples: u64,
    /// Sum of the sample sizes.
    pub bytes: u64,
    /// Bytes of the sample description after its header.
    pub extradata: Vec<u8>,
    pub enabled: bool,
    /// The `fiel` box: number of fields and their order.
    pub fields: Option<(u8, u8)>,
}

#[derive(Clone, Debug, Default)]
pub struct Movie {
    /// A QuickTime file (no `ftyp`, or the `qt  ` brand).
    pub quicktime: bool,
    pub tracks: Vec<Track>,
}

const MAX_MOOV: u64 = 256 << 20;

fn be32(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(b.get(at..at + 4)?.try_into().ok()?))
}
fn be64(b: &[u8], at: usize) -> Option<u64> {
    Some(u64::from_be_bytes(b.get(at..at + 8)?.try_into().ok()?))
}

/// Child boxes of a container body: (type, body).
fn boxes(mut b: &[u8]) -> Vec<([u8; 4], &[u8])> {
    let mut out = Vec::new();
    while b.len() >= 8 {
        let size = be32(b, 0).unwrap_or(0) as u64;
        let kind = [b[4], b[5], b[6], b[7]];
        let (head, size) = match size {
            0 => (8, b.len() as u64),
            1 => match be64(b, 8) {
                Some(s) => (16, s),
                None => break,
            },
            s => (8, s),
        };
        if size < head as u64 || size > b.len() as u64 {
            break;
        }
        out.push((kind, &b[head..size as usize]));
        b = &b[size as usize..];
    }
    out
}

fn find<'a>(list: &[([u8; 4], &'a [u8])], kind: &[u8; 4]) -> Option<&'a [u8]> {
    list.iter().find(|(k, _)| k == kind).map(|(_, b)| *b)
}

fn mac_language(code: u16) -> Option<&'static str> {
    const LANGS: [&str; 34] = [
        "eng", "fra", "ger", "ita", "dut", "sve", "spa", "dan", "por", "nor", "heb", "jpn", "ara", "fin", "gre", "ice",
        "mlt", "tur", "hr ", "chi", "urd", "hin", "tha", "kor", "lit", "pol", "hun", "est", "lav", "", "fo ", "",
        "rus", "chi",
    ];
    LANGS.get(code as usize).copied().filter(|l| !l.is_empty())
}

fn language(code: u16) -> Option<String> {
    if code >= 0x400 && code != 0x7fff {
        let c = [((code >> 10) & 0x1f) as u8 + 0x60, ((code >> 5) & 0x1f) as u8 + 0x60, (code & 0x1f) as u8 + 0x60];
        return c.iter().all(|b| b.is_ascii_lowercase()).then(|| String::from_utf8_lossy(&c).into_owned());
    }
    mac_language(code).map(str::to_string)
}

fn track(body: &[u8], quicktime: bool) -> Option<Track> {
    let top = boxes(body);
    let mut t = Track::default();
    let tkhd = find(&top, b"tkhd")?;
    let v1 = *tkhd.first()? == 1;
    t.enabled = tkhd.get(3).is_some_and(|f| f & 1 != 0);
    t.id = be32(tkhd, if v1 { 20 } else { 12 })?;
    let mdia = boxes(find(&top, b"mdia")?);
    let mdhd = find(&mdia, b"mdhd")?;
    let lang_at = if *mdhd.first()? == 1 {
        t.created = be64(mdhd, 4)?;
        t.timescale = be32(mdhd, 20)?;
        t.duration = be64(mdhd, 24)?;
        32
    } else {
        t.created = be32(mdhd, 4)? as u64;
        t.timescale = be32(mdhd, 12)?;
        t.duration = be32(mdhd, 16)? as u64;
        20
    };
    let code = u16::from_be_bytes(mdhd.get(lang_at..lang_at + 2)?.try_into().ok()?);
    t.language = language(code);
    if let Some(hdlr) = find(&mdia, b"hdlr") {
        if let Some(h) = hdlr.get(8..12) {
            t.handler.copy_from_slice(h);
        }
        let mut name = hdlr.get(24..).unwrap_or(&[]);
        // QuickTime stores a counted string
        if quicktime && !name.is_empty() {
            let n = (name[0] as usize).min(name.len() - 1);
            name = &name[1..1 + n];
        }
        let end = name.iter().position(|b| *b == 0).unwrap_or(name.len());
        t.handler_name = String::from_utf8_lossy(&name[..end]).into_owned();
    }
    let minf = boxes(find(&mdia, b"minf")?);
    let stbl = boxes(find(&minf, b"stbl")?);
    if let Some(stsd) = find(&stbl, b"stsd") {
        if let Some((kind, entry)) = boxes(stsd.get(8..).unwrap_or(&[])).first() {
            // behind the 78 bytes that every video entry begins with
            if let Some([n, order, ..]) = find(&boxes(entry.get(78..).unwrap_or(&[])), b"fiel") {
                t.fields = Some((*n, *order));
            }
            t.fourcc = *kind;
            t.extradata = entry.get(8..).unwrap_or(&[]).to_vec();
            if entry.len() >= 16 && (&t.handler == b"vide" || &t.handler == b"soun") {
                t.vendor.copy_from_slice(&entry[12..16]);
            }
            if &t.handler == b"vide" && entry.len() >= 74 {
                let n = (entry[42] as usize).min(31);
                t.compressor = String::from_utf8_lossy(&entry[43..43 + n]).into_owned();
            }
        }
    }
    if let Some(stsz) = find(&stbl, b"stsz") {
        let fixed = be32(stsz, 4).unwrap_or(0) as u64;
        let count = be32(stsz, 8).unwrap_or(0) as u64;
        t.samples = count;
        t.bytes = if fixed != 0 {
            fixed.saturating_mul(count)
        } else {
            stsz.get(12..)
                .unwrap_or(&[])
                .chunks_exact(4)
                .take(count as usize)
                .map(|c| u32::from_be_bytes([c[0], c[1], c[2], c[3]]) as u64)
                .sum()
        };
    }
    Some(t)
}

/// Read the track descriptions of an MP4 / MOV file.
pub fn read(path: &str) -> Option<Movie> {
    let mut f = std::fs::File::open(path).ok()?;
    let len = f.metadata().ok()?.len();
    let mut pos = 0u64;
    let mut movie = Movie { quicktime: true, tracks: Vec::new() };
    let mut seen = 0;
    while pos + 8 <= len && seen < 10_000 {
        seen += 1;
        let mut head = [0u8; 16];
        f.seek(SeekFrom::Start(pos)).ok()?;
        f.read_exact(&mut head[..8]).ok()?;
        let mut size = u32::from_be_bytes([head[0], head[1], head[2], head[3]]) as u64;
        let kind = [head[4], head[5], head[6], head[7]];
        let mut hlen = 8;
        if size == 1 {
            f.read_exact(&mut head[8..16]).ok()?;
            size = be64(&head, 8)?;
            hlen = 16;
        } else if size == 0 {
            size = len - pos;
        }
        if size < hlen || pos + size > len {
            break;
        }
        match &kind {
            b"ftyp" => {
                let mut brand = [0u8; 4];
                if size >= hlen + 4 && f.read_exact(&mut brand).is_ok() {
                    movie.quicktime = &brand == b"qt  ";
                }
            }
            b"moov" if size - hlen <= MAX_MOOV => {
                let mut body = vec![0u8; (size - hlen) as usize];
                f.read_exact(&mut body).ok()?;
                for (k, b) in boxes(&body) {
                    if &k == b"trak" {
                        if let Some(t) = track(b, movie.quicktime) {
                            movie.tracks.push(t);
                        }
                    }
                }
                return Some(movie);
            }
            _ => {}
        }
        pos += size;
    }
    None
}

/// A QuickTime time (seconds since 1904) as ffmpeg prints it; `None` when it is not set.
pub fn creation_time(t: u64) -> Option<String> {
    if t == 0 {
        return None;
    }
    // some writers store Unix time
    let unix = if t >= 2_082_844_800 { t - 2_082_844_800 } else { t } as i64;
    let (days, secs) = (unix.div_euclid(86400), unix.rem_euclid(86400));
    // days since 1970 to a civil date
    let z = days + 719_468;
    let (era, doe) = (z.div_euclid(146_097), z.rem_euclid(146_097));
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + (m <= 2) as i64;
    (1970..=9999)
        .contains(&y)
        .then(|| format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}.000000Z", secs / 3600, secs / 60 % 60, secs % 60))
}

#[cfg(test)]
mod tests {
    #[test]
    fn creation_times() {
        // 2024-01-02 03:04:05 UTC is 1704164645 in Unix time
        assert_eq!(super::creation_time(1_704_164_645 + 2_082_844_800).as_deref(), Some("2024-01-02T03:04:05.000000Z"));
        assert_eq!(super::creation_time(0), None);
        assert_eq!(super::creation_time(2_082_844_800 + 951_782_400).as_deref(), Some("2000-02-29T00:00:00.000000Z"));
    }
}
