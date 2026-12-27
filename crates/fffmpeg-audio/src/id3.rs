//! ID3v1 and ID3v2.2 / 2.3 / 2.4 tags: parsing into metadata and writing.
use fffmpeg_core::{Chapter, Input, Metadata, Result};

/// Largest ID3v2 tag we are willing to buffer (the format maximum is 256 MiB).
const MAX_TAG: usize = 256 << 20;

/// ID3v1 genre names.
pub static GENRES: [&str; 148] = [
    "Blues",
    "Classic Rock",
    "Country",
    "Dance",
    "Disco",
    "Funk",
    "Grunge",
    "Hip-Hop",
    "Jazz",
    "Metal",
    "New Age",
    "Oldies",
    "Other",
    "Pop",
    "R&B",
    "Rap",
    "Reggae",
    "Rock",
    "Techno",
    "Industrial",
    "Alternative",
    "Ska",
    "Death Metal",
    "Pranks",
    "Soundtrack",
    "Euro-Techno",
    "Ambient",
    "Trip-Hop",
    "Vocal",
    "Jazz+Funk",
    "Fusion",
    "Trance",
    "Classical",
    "Instrumental",
    "Acid",
    "House",
    "Game",
    "Sound Clip",
    "Gospel",
    "Noise",
    "AlternRock",
    "Bass",
    "Soul",
    "Punk",
    "Space",
    "Meditative",
    "Instrumental Pop",
    "Instrumental Rock",
    "Ethnic",
    "Gothic",
    "Darkwave",
    "Techno-Industrial",
    "Electronic",
    "Pop-Folk",
    "Eurodance",
    "Dream",
    "Southern Rock",
    "Comedy",
    "Cult",
    "Gangsta",
    "Top 40",
    "Christian Rap",
    "Pop/Funk",
    "Jungle",
    "Native American",
    "Cabaret",
    "New Wave",
    "Psychadelic",
    "Rave",
    "Showtunes",
    "Trailer",
    "Lo-Fi",
    "Tribal",
    "Acid Punk",
    "Acid Jazz",
    "Polka",
    "Retro",
    "Musical",
    "Rock & Roll",
    "Hard Rock",
    "Folk",
    "Folk-Rock",
    "National Folk",
    "Swing",
    "Fast Fusion",
    "Bebob",
    "Latin",
    "Revival",
    "Celtic",
    "Bluegrass",
    "Avantgarde",
    "Gothic Rock",
    "Progressive Rock",
    "Psychedelic Rock",
    "Symphonic Rock",
    "Slow Rock",
    "Big Band",
    "Chorus",
    "Easy Listening",
    "Acoustic",
    "Humour",
    "Speech",
    "Chanson",
    "Opera",
    "Chamber Music",
    "Sonata",
    "Symphony",
    "Booty Bass",
    "Primus",
    "Porn Groove",
    "Satire",
    "Slow Jam",
    "Club",
    "Tango",
    "Samba",
    "Folklore",
    "Ballad",
    "Power Ballad",
    "Rhythmic Soul",
    "Freestyle",
    "Duet",
    "Punk Rock",
    "Drum Solo",
    "A capella",
    "Euro-House",
    "Dance Hall",
    "Goa",
    "Drum & Bass",
    "Club-House",
    "Hardcore",
    "Terror",
    "Indie",
    "BritPop",
    "Negerpunk",
    "Polsk Punk",
    "Beat",
    "Christian Gangsta Rap",
    "Heavy Metal",
    "Black Metal",
    "Crossover",
    "Contemporary Christian",
    "Christian Rock",
    "Merengue",
    "Salsa",
    "Thrash Metal",
    "Anime",
    "JPop",
    "Synthpop",
];

/// (metadata key, v2.3/v2.4 frame id, v2.2 frame id)
static TEXT_FRAMES: [(&str, &str, &str); 19] = [
    ("title", "TIT2", "TT2"),
    ("artist", "TPE1", "TP1"),
    ("album", "TALB", "TAL"),
    ("album_artist", "TPE2", "TP2"),
    ("track", "TRCK", "TRK"),
    ("disc", "TPOS", "TPA"),
    ("genre", "TCON", "TCO"),
    ("date", "TDRC", "TYE"),
    ("composer", "TCOM", "TCM"),
    ("copyright", "TCOP", "TCR"),
    ("encoded_by", "TENC", "TEN"),
    ("encoder", "TSSE", "TSS"),
    ("language", "TLAN", "TLA"),
    ("publisher", "TPUB", "TPB"),
    ("performer", "TPE3", "TP3"),
    ("lyricist", "TEXT", "TXT"),
    ("grouping", "TIT1", "TT1"),
    ("compilation", "TCMP", "TCP"),
    ("creation_time", "TDEN", ""),
];

fn syncsafe(b: &[u8]) -> usize {
    ((b[0] as usize & 0x7f) << 21)
        | ((b[1] as usize & 0x7f) << 14)
        | ((b[2] as usize & 0x7f) << 7)
        | (b[3] as usize & 0x7f)
}

fn to_syncsafe(v: usize) -> [u8; 4] {
    [((v >> 21) & 0x7f) as u8, ((v >> 14) & 0x7f) as u8, ((v >> 7) & 0x7f) as u8, (v & 0x7f) as u8]
}

/// Total size (header + body + footer) of the ID3v2 tag starting at `head`, which
/// must hold at least 10 bytes. `None` when there is no tag.
pub fn id3v2_size(head: &[u8]) -> Option<usize> {
    if head.len() < 10 || &head[..3] != b"ID3" || head[3] == 0xff || head[4] == 0xff {
        return None;
    }
    if head[6..10].iter().any(|&b| b & 0x80 != 0) {
        return None;
    }
    let footer = if head[5] & 0x10 != 0 { 10 } else { 0 };
    Some(10 + syncsafe(&head[6..10]) + footer)
}

/// Offset of the first byte after any ID3v2 tags at the start of `buf` (may lie
/// beyond the end of `buf` when a tag is larger than the buffer).
pub fn id3v2_prefix_len(buf: &[u8]) -> usize {
    let mut pos = 0usize;
    while pos + 10 <= buf.len() {
        match id3v2_size(&buf[pos..]) {
            Some(n) => pos += n,
            None => break,
        }
    }
    pos
}

fn remove_unsync(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    let mut i = 0;
    while i < data.len() {
        out.push(data[i]);
        if data[i] == 0xff && data.get(i + 1) == Some(&0) {
            i += 1;
        }
        i += 1;
    }
    out
}

/// Split off one encoded string (up to its terminator) from `d`.
fn take_string(d: &mut &[u8], enc: u8) -> String {
    let (text, rest): (&[u8], &[u8]) = if enc == 1 || enc == 2 {
        let mut end = None;
        let mut i = 0;
        while i + 1 < d.len() {
            if d[i] == 0 && d[i + 1] == 0 {
                end = Some(i);
                break;
            }
            i += 2;
        }
        match end {
            Some(e) => (&d[..e], &d[e + 2..]),
            None => (d, &[]),
        }
    } else {
        match d.iter().position(|&b| b == 0) {
            Some(e) => (&d[..e], &d[e + 1..]),
            None => (d, &[]),
        }
    };
    *d = rest;
    decode_text(text, enc)
}

/// Decode text in one of the four ID3v2 encodings.
pub fn decode_text(d: &[u8], enc: u8) -> String {
    let s = match enc {
        0 => d.iter().map(|&b| b as char).collect::<String>(),
        1 | 2 => {
            let (mut be, mut body) = (enc == 2, d);
            if d.len() >= 2 {
                if d[0] == 0xff && d[1] == 0xfe {
                    be = false;
                    body = &d[2..];
                } else if d[0] == 0xfe && d[1] == 0xff {
                    be = true;
                    body = &d[2..];
                }
            }
            let units: Vec<u16> = body
                .chunks_exact(2)
                .map(|c| if be { u16::from_be_bytes([c[0], c[1]]) } else { u16::from_le_bytes([c[0], c[1]]) })
                .collect();
            String::from_utf16_lossy(&units)
        }
        _ => String::from_utf8_lossy(d).into_owned(),
    };
    s.trim_end_matches('\0').to_string()
}

fn resolve_genre(s: &str) -> String {
    let t = s.trim();
    if let Some(rest) = t.strip_prefix('(') {
        if let Some((num, tail)) = rest.split_once(')') {
            if !tail.trim().is_empty() {
                return tail.trim().to_string();
            }
            if let Ok(i) = num.parse::<usize>() {
                if let Some(g) = GENRES.get(i) {
                    return g.to_string();
                }
            }
        }
    }
    if let Ok(i) = t.parse::<usize>() {
        if let Some(g) = GENRES.get(i) {
            return g.to_string();
        }
    }
    t.to_string()
}

fn add_tag(meta: &mut Metadata, key: &str, value: String) {
    let value = value.trim_end_matches('\0').to_string();
    if key.is_empty() || value.is_empty() {
        return;
    }
    if meta.get_ci(key).is_none() {
        meta.0.push((key.to_string(), value));
    }
}

/// What a tag holds besides text.
#[derive(Default)]
pub struct Extras {
    /// `APIC` frames.
    pub pictures: Vec<Picture>,
    /// `CHAP` frames (ID3v2 chapter frame addendum), in the order of the tag.
    pub chapters: Vec<Chapter>,
}

/// A chapter: element id, start and end in milliseconds, two byte offsets, and frames of
/// its own, of which the title matters here.
fn parse_chapter(d: &[u8], version: u8) -> Option<Chapter> {
    let id_end = d.iter().position(|b| *b == 0)?;
    let times = d.get(id_end + 1..id_end + 17)?;
    let ms = |at: usize| u32::from_be_bytes([times[at], times[at + 1], times[at + 2], times[at + 3]]) as i64;
    let mut title = String::new();
    let mut rest = &d[id_end + 17..];
    while rest.len() > 10 && rest[0] != 0 {
        let size = if version == 4 {
            syncsafe(&rest[4..8])
        } else {
            u32::from_be_bytes([rest[4], rest[5], rest[6], rest[7]]) as usize
        };
        let Some(data) = rest.get(10..10usize.saturating_add(size)) else { break };
        if &rest[..4] == b"TIT2" {
            let mut m = Metadata::new();
            parse_frame("TIT2", data, &mut m, &mut None);
            title = m.get("title").unwrap_or("").to_string();
        }
        rest = &rest[10 + size..];
    }
    Some(Chapter { start_us: ms(0) * 1000, end_us: ms(4) * 1000, title })
}

fn parse_frame(id: &str, d: &[u8], meta: &mut Metadata, pics: &mut Option<&mut Extras>) {
    if d.is_empty() {
        return;
    }
    let enc = d[0];
    let mut body = &d[1..];
    match id {
        "APIC" | "PIC" => {
            let Some(pics) = pics.as_mut().map(|x| &mut x.pictures) else { return };
            let mime = if id == "PIC" {
                // v2.2: a three character image format
                if body.len() < 3 {
                    return;
                }
                let f = String::from_utf8_lossy(&body[..3]).to_ascii_lowercase();
                body = &body[3..];
                if f == "jpg" {
                    "image/jpeg".to_string()
                } else {
                    format!("image/{f}")
                }
            } else {
                take_string(&mut body, 0)
            };
            let Some((&pic_type, rest)) = body.split_first() else { return };
            body = rest;
            let description = take_string(&mut body, enc);
            if body.is_empty() || pics.len() >= 64 {
                return;
            }
            pics.push(Picture { mime, pic_type, description, data: body.to_vec() });
        }
        "TXXX" | "TXX" => {
            let desc = take_string(&mut body, enc);
            let value = decode_text(body, enc);
            // ffmpeg renames the keys after reading, whichever frame they came from
            let key = match desc.as_str() {
                "USLT" => "lyrics",
                "TCMP" => "compilation",
                d => TEXT_FRAMES.iter().find(|(_, id, _)| *id == d).map_or(d, |(k, _, _)| *k),
            };
            add_tag(meta, key, value);
        }
        "COMM" | "COM" | "USLT" | "ULT" => {
            if body.len() < 3 {
                return;
            }
            body = &body[3..];
            let desc = take_string(&mut body, enc);
            let value = decode_text(body, enc);
            let base = if id.starts_with('C') { "comment" } else { "lyrics" };
            // iTunes stores normalisation data etc. in described comments.
            if desc.is_empty() || !id.starts_with('C') {
                add_tag(meta, base, value);
            } else {
                add_tag(meta, &desc, value);
            }
        }
        _ if id.starts_with('T') => {
            // v2.4 allows several NUL separated values.
            let mut values = Vec::new();
            while !body.is_empty() {
                let v = take_string(&mut body, enc);
                if !v.is_empty() {
                    values.push(v);
                }
            }
            let mut value = values.join(";");
            let key = TEXT_FRAMES
                .iter()
                .find(|(_, v34, v2)| *v34 == id || (!v2.is_empty() && *v2 == id))
                .map(|(k, _, _)| *k)
                .or(match id {
                    "TYER" => Some("date"),
                    "TDOR" | "TORY" => Some("originaldate"),
                    _ => None,
                })
                .unwrap_or(id);
            if key == "genre" {
                value = resolve_genre(&value);
            }
            add_tag(meta, key, value);
        }
        _ => {}
    }
}

/// An attached picture (ID3v2 `APIC`, FLAC `PICTURE`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Picture {
    pub mime: String,
    /// ID3v2 picture type (3 = front cover).
    pub pic_type: u8,
    pub description: String,
    pub data: Vec<u8>,
}

/// Names of the ID3v2 picture types, as ffmpeg spells them in the `comment` tag.
pub const PICTURE_TYPES: [&str; 21] = [
    "Other",
    "32x32 pixels 'file icon'",
    "Other file icon",
    "Cover (front)",
    "Cover (back)",
    "Leaflet page",
    "Media (e.g. label side of CD)",
    "Lead artist/lead performer/soloist",
    "Artist/performer",
    "Conductor",
    "Band/Orchestra",
    "Composer",
    "Lyricist/text writer",
    "Recording Location",
    "During recording",
    "During performance",
    "Movie/video screen capture",
    "A bright coloured fish",
    "Illustration",
    "Band/artist logotype",
    "Publisher/Studio logotype",
];

impl Picture {
    /// Codec and dimensions from the image data itself.
    pub fn sniff(&self) -> Option<(fffmpeg_core::CodecId, usize, usize)> {
        use fffmpeg_core::CodecId;
        let d = &self.data[..];
        if d.len() >= 24 && d.starts_with(b"\x89PNG\r\n\x1a\n") {
            let w = u32::from_be_bytes([d[16], d[17], d[18], d[19]]) as usize;
            let h = u32::from_be_bytes([d[20], d[21], d[22], d[23]]) as usize;
            return Some((CodecId::Png, w, h));
        }
        if d.len() >= 4 && d[0] == 0xff && d[1] == 0xd8 {
            // Walk the markers to the frame header.
            let mut i = 2;
            while i + 9 < d.len() {
                if d[i] != 0xff {
                    i += 1;
                    continue;
                }
                let m = d[i + 1];
                if m == 0xff || m == 0 || (0xd0..=0xd8).contains(&m) || m == 1 {
                    i += 2;
                    continue;
                }
                let len = u16::from_be_bytes([d[i + 2], d[i + 3]]) as usize;
                if (0xc0..=0xcf).contains(&m) && !matches!(m, 0xc4 | 0xc8 | 0xcc) {
                    let h = u16::from_be_bytes([d[i + 5], d[i + 6]]) as usize;
                    let w = u16::from_be_bytes([d[i + 7], d[i + 8]]) as usize;
                    return Some((CodecId::Mjpeg, w, h));
                }
                if m == 0xda || len < 2 {
                    break;
                }
                i += 2 + len;
            }
            return Some((CodecId::Mjpeg, 0, 0));
        }
        if d.starts_with(b"GIF8") && d.len() >= 10 {
            let w = u16::from_le_bytes([d[6], d[7]]) as usize;
            let h = u16::from_le_bytes([d[8], d[9]]) as usize;
            return Some((CodecId::Gif, w, h));
        }
        if d.starts_with(b"BM") && d.len() >= 26 {
            let w = u32::from_le_bytes([d[18], d[19], d[20], d[21]]) as usize;
            let h = u32::from_le_bytes([d[22], d[23], d[24], d[25]]) as usize;
            return Some((CodecId::Bmp, w, h));
        }
        None
    }

    /// The MIME type ffmpeg writes for a picture codec.
    pub fn mime_for(codec: fffmpeg_core::CodecId) -> Option<&'static str> {
        use fffmpeg_core::CodecId;
        Some(match codec {
            CodecId::Mjpeg => "image/jpeg",
            CodecId::Png => "image/png",
            CodecId::Gif => "image/gif",
            CodecId::Bmp => "image/bmp",
            _ => return None,
        })
    }

    /// The picture type named by a `comment` tag (default: "Other" = 0).
    pub fn type_from_comment(comment: Option<&str>) -> u8 {
        comment.and_then(|c| PICTURE_TYPES.iter().position(|t| t.eq_ignore_ascii_case(c.trim()))).unwrap_or(0) as u8
    }

    /// The stream ffmpeg shows for an attached picture: one key packet, 90 kHz clock,
    /// `title` = description, `comment` = the type name.
    pub fn to_stream(&self, index: usize) -> Option<fffmpeg_core::Stream> {
        let (codec, w, h) = self.sniff()?;
        let mut params = fffmpeg_core::CodecParameters::new(codec);
        params.media_type = fffmpeg_core::MediaType::Video;
        params.width = w;
        params.height = h;
        // (one picture; its rate is that of the clock, as ffmpeg has it)
        params.frame_rate = fffmpeg_core::Rational::new(90000, 1);
        let mut st = fffmpeg_core::Stream::new(index, params, fffmpeg_core::Rational::new(1, 90000));
        st.disposition.attached_pic = true;
        if !self.description.is_empty() {
            st.metadata.set("title", &self.description);
        }
        if let Some(t) = PICTURE_TYPES.get(self.pic_type as usize) {
            st.metadata.set("comment", *t);
        }
        Some(st)
    }

    /// The picture a muxer stores for an attached-picture stream's packet.
    pub fn from_stream(st: &fffmpeg_core::Stream, data: &[u8]) -> Option<Picture> {
        let mime = Picture::mime_for(st.params.codec_id)?;
        Some(Picture {
            mime: mime.to_string(),
            pic_type: Picture::type_from_comment(st.metadata.get_ci("comment")),
            description: st.metadata.get_ci("title").unwrap_or("").to_string(),
            data: data.to_vec(),
        })
    }
}

/// Parse a complete ID3v2 tag (starting at the `ID3` marker) into `meta`.
/// Existing keys are kept. Malformed tags are parsed as far as possible.
pub fn parse_id3v2(tag: &[u8], meta: &mut Metadata) {
    parse_id3v2_pictures(tag, meta, None)
}

/// [`parse_id3v2`] that also collects the attached pictures (`APIC` frames).
pub fn parse_id3v2_pictures(tag: &[u8], meta: &mut Metadata, mut pics: Option<&mut Extras>) {
    if tag.len() < 10 || &tag[..3] != b"ID3" {
        return;
    }
    let version = tag[3];
    let flags = tag[5];
    if !(2..=4).contains(&version) {
        return;
    }
    let size = syncsafe(&tag[6..10]).min(tag.len() - 10);
    let whole_unsync = flags & 0x80 != 0;
    let owned;
    let mut body: &[u8] = &tag[10..10 + size];
    if whole_unsync && version < 4 {
        owned = remove_unsync(body);
        body = &owned;
    }
    if flags & 0x40 != 0 && version >= 3 {
        // Extended header.
        if body.len() < 4 {
            return;
        }
        let ext = if version == 4 {
            syncsafe(&body[..4])
        } else {
            u32::from_be_bytes([body[0], body[1], body[2], body[3]]) as usize + 4
        };
        if ext > body.len() {
            return;
        }
        body = &body[ext..];
    }
    let head = if version == 2 { 6 } else { 10 };
    while body.len() > head {
        if body[0] == 0 {
            break; // padding
        }
        let id_len = if version == 2 { 3 } else { 4 };
        let id_raw = &body[..id_len];
        if !id_raw.iter().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit()) {
            break;
        }
        let id = std::str::from_utf8(id_raw).unwrap_or("");
        let (fsize, fflags) = match version {
            2 => (u32::from_be_bytes([0, body[3], body[4], body[5]]) as usize, 0u16),
            3 => (
                u32::from_be_bytes([body[4], body[5], body[6], body[7]]) as usize,
                u16::from_be_bytes([body[8], body[9]]),
            ),
            _ => (syncsafe(&body[4..8]), u16::from_be_bytes([body[8], body[9]])),
        };
        if fsize > body.len() - head {
            break;
        }
        let mut data = &body[head..head + fsize];
        body = &body[head + fsize..];
        let (compressed, encrypted, unsync, mut skip) = match version {
            3 => (fflags & 0x80 != 0, fflags & 0x40 != 0, false, if fflags & 0x20 != 0 { 1 } else { 0 }),
            4 => (
                fflags & 0x08 != 0,
                fflags & 0x04 != 0,
                fflags & 0x02 != 0 || whole_unsync,
                if fflags & 0x40 != 0 { 1 } else { 0 },
            ),
            _ => (false, false, false, 0usize),
        };
        if compressed || encrypted {
            continue;
        }
        if version == 4 && fflags & 0x01 != 0 {
            skip += 4; // data length indicator
        }
        if skip > data.len() {
            continue;
        }
        data = &data[skip..];
        let clean;
        if unsync {
            clean = remove_unsync(data);
            data = &clean;
        }
        if id == "CHAP" {
            if let Some(x) = pics.as_mut().filter(|x| x.chapters.len() < 10_000) {
                x.chapters.extend(parse_chapter(data, version));
            }
        } else if id != "CTOC" {
            parse_frame(id, data, meta, &mut pics);
        }
    }
    merge_v23_date(meta);
}

/// ID3v2.3 splits a date into `TYER` (year), `TDAT` (DDMM) and `TIME` (HHMM).
fn merge_v23_date(meta: &mut Metadata) {
    let four =
        |v: Option<&str>| v.filter(|v| v.len() == 4 && v.bytes().all(|b| b.is_ascii_digit())).map(str::to_string);
    let (Some(year), Some(dm)) = (four(meta.get("date")), four(meta.get("TDAT"))) else { return };
    let mut date = format!("{year}-{}-{}", &dm[2..], &dm[..2]);
    if let Some(t) = four(meta.get("TIME")) {
        date.push_str(&format!(" {}:{}", &t[..2], &t[2..]));
        meta.remove("TIME");
    }
    meta.remove("TDAT");
    meta.set("date", date);
}

/// Read and parse every ID3v2 tag at the current position of `input`. Returns the
/// number of bytes consumed (0 when there is no tag).
pub fn read_id3v2(input: &mut Input, meta: &mut Metadata) -> Result<u64> {
    read_id3v2_pictures(input, meta, None)
}

/// [`read_id3v2`] that also collects the attached pictures.
pub fn read_id3v2_pictures(input: &mut Input, meta: &mut Metadata, mut pics: Option<&mut Extras>) -> Result<u64> {
    let mut total = 0u64;
    loop {
        let head = input.peek(10)?;
        let Some(size) = id3v2_size(head) else { break };
        if size > MAX_TAG + 20 {
            break;
        }
        // Read in pieces so that a corrupt size cannot force a huge allocation.
        let mut tag = Vec::new();
        while tag.len() < size {
            let chunk = input.read_up_to((size - tag.len()).min(1 << 20))?;
            if chunk.is_empty() {
                break;
            }
            tag.extend_from_slice(&chunk);
        }
        total += tag.len() as u64;
        parse_id3v2_pictures(&tag, meta, pics.as_deref_mut());
        if tag.len() < size {
            break;
        }
    }
    Ok(total)
}

/// Parse a 128 byte ID3v1 tag. Existing keys are kept. Returns false when `tag` is
/// not an ID3v1 tag.
pub fn parse_id3v1(tag: &[u8], meta: &mut Metadata) -> bool {
    if tag.len() < 128 || &tag[..3] != b"TAG" {
        return false;
    }
    let field = |a: usize, b: usize| {
        let raw = &tag[a..b];
        let end = raw.iter().position(|&c| c == 0).unwrap_or(raw.len());
        raw[..end].iter().map(|&c| c as char).collect::<String>().trim_end().to_string()
    };
    add_tag(meta, "title", field(3, 33));
    add_tag(meta, "artist", field(33, 63));
    add_tag(meta, "album", field(63, 93));
    add_tag(meta, "date", field(93, 97));
    if tag[125] == 0 && tag[126] != 0 {
        add_tag(meta, "comment", field(97, 125));
        add_tag(meta, "track", tag[126].to_string());
    } else {
        add_tag(meta, "comment", field(97, 127));
    }
    if let Some(g) = GENRES.get(tag[127] as usize) {
        add_tag(meta, "genre", g.to_string());
    }
    true
}

/// Build a 128 byte ID3v1.1 tag.
pub fn build_id3v1(meta: &Metadata) -> [u8; 128] {
    let mut t = [0u8; 128];
    t[..3].copy_from_slice(b"TAG");
    let mut put = |a: usize, len: usize, key: &str| {
        if let Some(v) = meta.get_ci(key) {
            for (dst, c) in t[a..a + len].iter_mut().zip(v.chars()) {
                *dst = if (c as u32) < 256 { c as u32 as u8 } else { b'?' };
            }
        }
    };
    put(3, 30, "title");
    put(33, 30, "artist");
    put(63, 30, "album");
    put(93, 4, "date");
    put(97, 28, "comment");
    if let Some(n) = meta.get_ci("track").and_then(|v| v.split('/').next()?.trim().parse::<u8>().ok()) {
        t[126] = n;
    }
    t[127] = meta
        .get_ci("genre")
        .and_then(|g| GENRES.iter().position(|n| n.eq_ignore_ascii_case(g)))
        .map_or(255, |i| i as u8);
    t
}

/// Text frames both ID3v2.3 and ID3v2.4 define.
const T_FRAMES_COMMON: &str = "TALB TBPM TCOM TCON TCOP TDLY TENC TEXT TFLT TIT1 TIT2 TIT3 TKEY TLAN TLEN TMED \
     TOAL TOFN TOLY TOPE TOWN TPE1 TPE2 TPE3 TPE4 TPOS TPUB TRCK TRSN TRSO TSRC TSSE";
const T_FRAMES_V3: &str = "TDAT TIME TORY TRDA TSIZ TYER";
const T_FRAMES_V4: &str = "TDEN TDOR TDRC TDRL TDTG TIPL TMCL TMOO TPRO TSOA TSOP TSOT TSST";

/// The frame a metadata key is written to, as ffmpeg chooses it: `Ok(frame id)` for a
/// text frame, `Err(description)` for a `TXXX` frame (which is what `comment`, `lyrics`
/// and every key without a frame of its own become).
fn text_frame_id<'a>(key: &'a str, lower: &str, v4: bool) -> std::result::Result<&'static str, &'a str> {
    let common = match lower {
        "album" => "TALB",
        "composer" => "TCOM",
        "genre" => "TCON",
        "copyright" => "TCOP",
        "encoded_by" => "TENC",
        "title" => "TIT2",
        "language" => "TLAN",
        "artist" => "TPE1",
        "album_artist" => "TPE2",
        "performer" => "TPE3",
        "disc" => "TPOS",
        "publisher" => "TPUB",
        "track" => "TRCK",
        "encoder" => "TSSE",
        "lyrics" => return Err("USLT"),
        _ => "",
    };
    if !common.is_empty() {
        return Ok(common);
    }
    if v4 {
        match lower {
            "date" => return Ok("TDRC"),
            "grouping" => return Ok("TIT1"),
            "creation_time" => return Ok("TDEN"),
            "album-sort" => return Ok("TSOA"),
            "artist-sort" => return Ok("TSOP"),
            "title-sort" => return Ok("TSOT"),
            "compilation" => return Err("TCMP"),
            _ => {}
        }
    }
    if key.len() == 4 && key.starts_with('T') {
        let lists = [T_FRAMES_COMMON, if v4 { T_FRAMES_V4 } else { T_FRAMES_V3 }];
        for id in lists.iter().flat_map(|l| l.split_ascii_whitespace()) {
            if id == key {
                return Ok(id);
            }
        }
    }
    Err(key)
}

/// Build an ID3v2 tag (`version` 3 or 4) from metadata (a tag without frames is still a tag).
pub fn build_id3v2(meta: &Metadata, version: u8) -> Vec<u8> {
    build_id3v2_with(meta, version, &[], &[])
}

/// [`build_id3v2`] with chapters (a table of contents and `CHAP` frames) and attached
/// pictures (`APIC` frames) after the text frames.
pub fn build_id3v2_with(meta: &Metadata, version: u8, pics: &[Picture], chapters: &[Chapter]) -> Vec<u8> {
    let v4 = version != 3;
    let mut frames = Vec::new();
    let encode = |s: &str, out: &mut Vec<u8>| {
        // Returns the encoding byte through the first pushed byte.
        // Every string is terminated, as ffmpeg writes them.
        if v4 {
            out.push(3);
            out.extend_from_slice(s.as_bytes());
            out.push(0);
        } else if s.is_ascii() {
            out.push(0);
            out.extend_from_slice(s.as_bytes());
            out.push(0);
        } else {
            out.push(1);
            out.extend_from_slice(&[0xff, 0xfe]);
            for u in s.encode_utf16() {
                out.extend_from_slice(&u.to_le_bytes());
            }
            out.extend_from_slice(&[0, 0]);
        }
    };
    // A user text frame: encoding, description, text; both terminated.
    let described = |desc: &str, text: &str, out: &mut Vec<u8>| {
        let wide = !v4 && !(desc.is_ascii() && text.is_ascii());
        out.push(if v4 {
            3
        } else if wide {
            1
        } else {
            0
        });
        for s in [desc, text] {
            if wide {
                out.extend_from_slice(&[0xff, 0xfe]);
                for u in s.encode_utf16() {
                    out.extend_from_slice(&u.to_le_bytes());
                }
                out.extend_from_slice(&[0, 0]);
            } else {
                out.extend_from_slice(s.as_bytes());
                out.push(0);
            }
        }
    };
    let put_frame = |id: &str, data: &[u8], frames: &mut Vec<u8>| {
        frames.extend_from_slice(id.as_bytes());
        if v4 {
            frames.extend_from_slice(&to_syncsafe(data.len()));
        } else {
            frames.extend_from_slice(&(data.len() as u32).to_be_bytes());
        }
        frames.extend_from_slice(&[0, 0]);
        frames.extend_from_slice(data);
    };
    for (key, value) in meta.iter() {
        if key.is_empty() || value.is_empty() {
            continue;
        }
        let lower = key.to_ascii_lowercase();
        let mut data = Vec::new();
        // ID3v2.3 has no TDRC: the year goes to TYER, a full date's day and month to TDAT.
        if lower == "date" && !v4 {
            let b = value.as_bytes();
            if b.len() >= 4 && b[..4].iter().all(u8::is_ascii_digit) {
                encode(&value[..4], &mut data);
                put_frame("TYER", &data, &mut frames);
                let full = b.len() == 10
                    && b[4] == b'-'
                    && b[7] == b'-'
                    && [5, 6, 8, 9].iter().all(|&i| b[i].is_ascii_digit());
                if full {
                    let mut data = Vec::new();
                    encode(&format!("{}{}", &value[8..10], &value[5..7]), &mut data);
                    put_frame("TDAT", &data, &mut frames);
                }
                continue;
            }
        }
        match text_frame_id(key, &lower, v4) {
            Ok(id) => {
                encode(value, &mut data);
                put_frame(id, &data, &mut frames);
            }
            // everything else is a user text frame named after the key
            Err(desc) => {
                described(desc, value, &mut data);
                put_frame("TXXX", &data, &mut frames);
            }
        }
    }
    if !chapters.is_empty() {
        // a table that lists all of them (as many as its counter can say), in order
        let mut toc = b"toc\0\x03".to_vec();
        toc.push(chapters.len().min(255) as u8);
        for i in 0..chapters.len().min(255) {
            toc.extend_from_slice(format!("ch{i}\0").as_bytes());
        }
        put_frame("CTOC", &toc, &mut frames);
        for (i, c) in chapters.iter().enumerate() {
            let mut data = format!("ch{i}\0").into_bytes();
            for us in [c.start_us, c.end_us] {
                data.extend_from_slice(&((us.max(0) + 500) / 1000).min(u32::MAX as i64 - 1).to_be_bytes()[4..]);
            }
            // no byte offsets
            data.extend_from_slice(&[0xff; 8]);
            if !c.title.is_empty() {
                let mut text = Vec::new();
                encode(&c.title, &mut text);
                put_frame("TIT2", &text, &mut data);
            }
            put_frame("CHAP", &data, &mut frames);
        }
    }
    for pic in pics {
        let mut data = Vec::with_capacity(pic.data.len() + pic.description.len() + pic.mime.len() + 8);
        let wide = !v4 && !pic.description.is_ascii();
        data.push(if v4 {
            3
        } else if wide {
            1
        } else {
            0
        });
        data.extend_from_slice(pic.mime.as_bytes());
        data.push(0);
        data.push(pic.pic_type);
        if wide {
            data.extend_from_slice(&[0xff, 0xfe]);
            for u in pic.description.encode_utf16() {
                data.extend_from_slice(&u.to_le_bytes());
            }
            data.extend_from_slice(&[0, 0]);
        } else {
            data.extend_from_slice(pic.description.as_bytes());
            data.push(0);
        }
        data.extend_from_slice(&pic.data);
        if data.len() >= 1 << 28 {
            continue;
        }
        frames.extend_from_slice(b"APIC");
        if v4 {
            frames.extend_from_slice(&to_syncsafe(data.len()));
        } else {
            frames.extend_from_slice(&(data.len() as u32).to_be_bytes());
        }
        frames.extend_from_slice(&[0, 0]);
        frames.extend_from_slice(&data);
    }
    let limit = if pics.is_empty() { MAX_TAG } else { 1 << 28 };
    if frames.len() >= limit {
        return Vec::new();
    }
    // A little padding, as ffmpeg leaves it.
    const PADDING: usize = 10;
    let mut out = Vec::with_capacity(frames.len() + 10 + PADDING);
    out.extend_from_slice(b"ID3");
    out.extend_from_slice(&[if v4 { 4 } else { 3 }, 0, 0]);
    out.extend_from_slice(&to_syncsafe(frames.len() + PADDING));
    out.extend_from_slice(&frames);
    out.extend_from_slice(&[0; PADDING]);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_meta() -> Metadata {
        let mut m = Metadata::new();
        m.set("title", "Şarkı ✓");
        m.set("artist", "Somebody");
        m.set("album", "Album");
        m.set("track", "3/12");
        m.set("date", "2024");
        m.set("genre", "Rock");
        m.set("comment", "hello world");
        m.set("my_custom", "värde");
        m
    }

    #[test]
    fn v24_roundtrip() {
        let m = sample_meta();
        let tag = build_id3v2(&m, 4);
        assert_eq!(id3v2_size(&tag), Some(tag.len()));
        assert_eq!(id3v2_prefix_len(&tag), tag.len());
        let mut back = Metadata::new();
        parse_id3v2(&tag, &mut back);
        assert_eq!(back, m);
    }

    #[test]
    fn v23_roundtrip_utf16() {
        let m = sample_meta();
        let tag = build_id3v2(&m, 3);
        let mut back = Metadata::new();
        parse_id3v2(&tag, &mut back);
        assert_eq!(back, m);
    }

    #[test]
    fn v22_and_unsync() {
        // ID3v2.2 tag with whole-tag unsynchronisation: "TT2" latin-1 title containing 0xff.
        let frame_data = [0u8, b'A', 0xff, b'B'];
        let mut body = b"TT2".to_vec();
        body.extend_from_slice(&[0, 0, frame_data.len() as u8]);
        body.extend_from_slice(&frame_data);
        body.extend_from_slice(b"TCO\0\0\x05\0(17)");
        let mut unsynced = Vec::new();
        for &b in &body {
            unsynced.push(b);
            if b == 0xff {
                unsynced.push(0);
            }
        }
        let mut tag = b"ID3\x02\x00\x80".to_vec();
        tag.extend_from_slice(&to_syncsafe(unsynced.len()));
        tag.extend_from_slice(&unsynced);
        let mut m = Metadata::new();
        parse_id3v2(&tag, &mut m);
        assert_eq!(m.get("title"), Some("AÿB"));
        assert_eq!(m.get("genre"), Some("Rock"));
    }

    #[test]
    fn v1_roundtrip() {
        let mut m = Metadata::new();
        m.set("title", "T");
        m.set("artist", "A");
        m.set("album", "B");
        m.set("date", "1999");
        m.set("comment", "c");
        m.set("track", "7");
        m.set("genre", "Jazz");
        let t = build_id3v1(&m);
        let mut back = Metadata::new();
        assert!(parse_id3v1(&t, &mut back));
        assert_eq!(back, m);
        assert!(!parse_id3v1(&[0u8; 128], &mut back));
    }

    #[test]
    fn garbage_does_not_panic() {
        let mut m = Metadata::new();
        let mut tag = b"ID3\x04\x00\x40\x00\x00\x00\x7f".to_vec();
        tag.extend_from_slice(&[0xff; 100]);
        parse_id3v2(&tag, &mut m);
        let mut tag = b"ID3\x03\x00\x00\x00\x00\x00\x20TIT2\xff\xff\xff\xff\x00\x00".to_vec();
        tag.extend_from_slice(&[1; 40]);
        parse_id3v2(&tag, &mut m);
        parse_id3v2(b"ID3\x04\x00\x00\x00\x00\x00\x0aTXXX\x00\x00\x00\x00\x00\x00", &mut m);
        assert!(m.is_empty());
    }
}
