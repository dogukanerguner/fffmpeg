//! ASF (Advanced Systems Format): the container of .wmv and .wma files, writing it.
//!
//! After the ASF specification (Microsoft, revision 01.20.03) and with the choices ffmpeg
//! makes, as its files show: packets of 3200 bytes that a picture may be spread over, a
//! preroll of 3.1 seconds, decoding times as the times of the payloads, an index with an
//! entry per second. `asf_stream` is the same in the frames of the MMS over HTTP protocol.
use crate::avi::{audio_tag, video_tag};
use fffmpeg_core::{
    rescale, Chapter, CodecId, CodecParameters, Error, MediaType, Metadata, Muxer, Options, Output, Packet,
    PixelFormat, Rational, Result, Stream,
};

pub static CODECS: &[CodecId] = &[
    CodecId::H264,
    CodecId::Mpeg4,
    CodecId::Mjpeg,
    CodecId::Png,
    CodecId::Mpeg1Video,
    CodecId::Mpeg2Video,
    CodecId::Vp8,
    CodecId::Vp9,
    CodecId::Av1,
    CodecId::DvVideo,
    CodecId::HuffYuv,
    CodecId::FfvHuff,
    CodecId::Ffv1,
    CodecId::Wmv1,
    CodecId::Wmv2,
    CodecId::Msmpeg4v2,
    CodecId::Msmpeg4v3,
    CodecId::Wmv3,
    CodecId::Vc1,
    CodecId::H263,
    CodecId::Flv1,
    CodecId::Cinepak,
    CodecId::UtVideo,
    CodecId::ProRes,
    CodecId::DnxHd,
    CodecId::RawVideo,
    CodecId::Mp3,
    CodecId::Aac,
    CodecId::PcmS16le,
    CodecId::PcmU8,
    CodecId::PcmS24le,
    CodecId::PcmS32le,
    CodecId::PcmF32le,
    CodecId::PcmF64le,
    CodecId::PcmAlaw,
    CodecId::PcmMulaw,
    CodecId::AdpcmMs,
    CodecId::AdpcmImaWav,
    CodecId::AdpcmG722,
    CodecId::Mp2,
    CodecId::Ac3,
    CodecId::Eac3,
    CodecId::Flac,
    CodecId::Wmav1,
    CodecId::Wmav2,
];

/// The names of the objects, as the bytes in the file.
pub(crate) type Guid = [u8; 16];
pub(crate) const fn guid(v: u128) -> Guid {
    v.to_be_bytes()
}
pub(crate) const HEADER: Guid = guid(0x3026b2758e66cf11a6d900aa0062ce6c);
pub(crate) const DATA: Guid = guid(0x3626b2758e66cf11a6d900aa0062ce6c);
pub(crate) const FILE_PROPERTIES: Guid = guid(0xa1dcab8c47a9cf118ee400c00c205365);
pub(crate) const STREAM_PROPERTIES: Guid = guid(0x9107dcb7b7a9cf118ee600c00c205365);
pub(crate) const HEADER_EXTENSION: Guid = guid(0xb503bf5f2ea9cf118ee300c00c205365);
const RESERVED_1: Guid = guid(0x11d2d3abbaa9cf118ee600c00c205365);
pub(crate) const METADATA: Guid = guid(0xeacbf8c5af5b77488467aa8c44fa4cca);
pub(crate) const LANGUAGES: Guid = guid(0xa946437ce0effc4bb229393ede415c85);
pub(crate) const EXTENDED_STREAM: Guid = guid(0xcba5e61472c632438399a96952065b5a);
const MUTUAL_EXCLUSION: Guid = guid(0x405a46d1795a3843b71be36b8fd6c249);
const EXCLUSIVE_LANGUAGE: Guid = guid(0x002ae2d6da35d111903400a0c90349be);
pub(crate) const CONTENT_DESCRIPTION: Guid = guid(0x3326b2758e66cf11a6d900aa0062ce6c);
pub(crate) const EXTENDED_CONTENT: Guid = guid(0x40a4d0d207e3d21197f000a0c95ea850);
pub(crate) const MARKERS: Guid = guid(0x01cd87f451a9cf118ee600c00c205365);
const RESERVED_4: Guid = guid(0x20dbfe4cf675cf119c0f00a0c90349cb);
pub(crate) const VIDEO: Guid = guid(0xc0ef19bc4d5bcf11a8fd00805f5c442b);
pub(crate) const AUDIO: Guid = guid(0x409e69f84d5bcf11a8fd00805f5c442b);
const NO_CORRECTION: Guid = guid(0x0057fb20555bcf11a8fd00805f5c442b);
pub(crate) const AUDIO_SPREAD: Guid = guid(0x50cdc3bf8f61cf118bb200aa00b4e220);
const CODEC_LIST: Guid = guid(0x4052d1861d31d011a3a400a0c90348f6);
const RESERVED_2: Guid = guid(0x4152d1861d31d011a3a400a0c90348f6);
const SIMPLE_INDEX: Guid = guid(0x90080033b1e5cf1189f400a0c90349cb);

/// Milliseconds a player buffers; every time in the file is later by this.
const PREROLL: i64 = 3100;
/// Bytes of a packet before the payloads, if it has one payload or more than one, and those
/// before every payload.
const ONE: usize = 11;
const SEVERAL: usize = 12;
const PAYLOAD: usize = 15;
/// Seconds that an index can have at most (a year).
const LONGEST: i64 = 366 * 86_400;

struct Track {
    video: bool,
    objects: u64,
}

/// Where a key picture begins.
struct Key {
    /// Milliseconds.
    time: i64,
    packet: u32,
    /// How many packets were finished by it.
    count: u16,
}

pub struct AsfMuxer {
    out: Output,
    /// In the frames of MMS over HTTP; how many were written.
    framed: Option<u32>,
    size: usize,
    streams: Vec<Stream>,
    metadata: Metadata,
    chapters: Vec<Chapter>,
    tracks: Vec<Track>,
    header: usize,
    /// The packet that is being filled: the payloads with their headers, how many there are,
    /// and the times of the first and the last one.
    payloads: Vec<u8>,
    count: u8,
    times: [i64; 2],
    /// Whether the only payload has the packet for itself.
    alone: bool,
    packets: u32,
    /// The end of the last payload, in milliseconds, and when the last packet is shown.
    end: i64,
    last: i64,
    keys: Vec<Key>,
}

pub fn create(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    make(out, opts, false)
}

pub fn create_stream(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    make(out, opts, true)
}

fn make(out: Output, opts: &Options, framed: bool) -> Result<Box<dyn Muxer>> {
    let size = opts.get_parsed::<i64>("packet_size")?.unwrap_or(3200);
    if !(100..=65536).contains(&size) {
        return Err(Error::arg(format!("asf: packet_size {size} is not in the range 100 - 65536")));
    }
    Ok(Box::new(AsfMuxer {
        out,
        framed: framed.then_some(0),
        size: size as usize,
        streams: Vec::new(),
        metadata: Metadata::new(),
        chapters: Vec::new(),
        tracks: Vec::new(),
        header: 0,
        payloads: Vec::new(),
        count: 0,
        times: [0; 2],
        alone: false,
        packets: 0,
        end: 0,
        last: 0,
        keys: Vec::new(),
    }))
}

fn put16(b: &mut Vec<u8>, v: usize) {
    b.extend_from_slice(&(v.min(0xffff) as u16).to_le_bytes());
}
fn put32(b: &mut Vec<u8>, v: u64) {
    b.extend_from_slice(&(v.min(0xffff_ffff) as u32).to_le_bytes());
}
fn put64(b: &mut Vec<u8>, v: u64) {
    b.extend_from_slice(&v.to_le_bytes());
}
fn object(b: &mut Vec<u8>, name: Guid, body: &[u8]) {
    b.extend_from_slice(&name);
    put64(b, body.len() as u64 + 24);
    b.extend_from_slice(body);
}

/// UTF-16 with a zero at the end, short enough for a length of 16 bits.
fn wide(text: &str) -> Vec<u8> {
    let mut units: Vec<u16> = text.encode_utf16().take_while(|u| *u != 0).take(0x7ff0).collect();
    units.push(0);
    units.iter().flat_map(|u| u.to_le_bytes()).collect()
}

/// ffmpeg's names for tags, and those of Windows Media.
fn tag_name(key: &str) -> &str {
    match key.to_ascii_lowercase().as_str() {
        "artist" => "Author",
        "album" => "WM/AlbumTitle",
        "album_artist" => "WM/AlbumArtist",
        "comment" => "Description",
        "composer" => "WM/Composer",
        "disc" => "WM/PartOfSet",
        "encoded_by" => "WM/EncodedBy",
        "encoder" => "WM/EncodingSettings",
        "genre" => "WM/Genre",
        "language" => "WM/Language",
        "publisher" => "WM/Publisher",
        "track" => "WM/TrackNumber",
        _ => key,
    }
}

/// The languages of ISO 639-2 and their two letters in ISO 639-1.
#[rustfmt::skip]
const CODES: &[(&str, &str)] = &[
    ("aar", "aa"), ("abk", "ab"), ("afr", "af"), ("aka", "ak"), ("alb", "sq"), ("amh", "am"), ("ara", "ar"),
    ("arg", "an"), ("arm", "hy"), ("asm", "as"), ("aze", "az"), ("baq", "eu"), ("bel", "be"), ("ben", "bn"),
    ("bos", "bs"), ("bre", "br"), ("bul", "bg"), ("bur", "my"), ("cat", "ca"), ("ces", "cs"), ("chi", "zh"),
    ("cos", "co"), ("cym", "cy"), ("cze", "cs"), ("dan", "da"), ("deu", "de"), ("dut", "nl"), ("ell", "el"),
    ("eng", "en"), ("epo", "eo"), ("est", "et"), ("eus", "eu"), ("fao", "fo"), ("fas", "fa"), ("fin", "fi"),
    ("fra", "fr"), ("fre", "fr"), ("fry", "fy"), ("geo", "ka"), ("ger", "de"), ("gla", "gd"), ("gle", "ga"),
    ("glg", "gl"), ("gre", "el"), ("guj", "gu"), ("hau", "ha"), ("heb", "he"), ("hin", "hi"), ("hrv", "hr"),
    ("hun", "hu"), ("hye", "hy"), ("ibo", "ig"), ("ice", "is"), ("ind", "id"), ("isl", "is"), ("ita", "it"),
    ("jav", "jv"), ("jpn", "ja"), ("kan", "kn"), ("kat", "ka"), ("kaz", "kk"), ("khm", "km"), ("kir", "ky"),
    ("kor", "ko"), ("kur", "ku"), ("lao", "lo"), ("lat", "la"), ("lav", "lv"), ("lit", "lt"), ("ltz", "lb"),
    ("mac", "mk"), ("mal", "ml"), ("mar", "mr"), ("may", "ms"), ("mkd", "mk"), ("mlt", "mt"), ("mon", "mn"),
    ("msa", "ms"), ("mya", "my"), ("nep", "ne"), ("nld", "nl"), ("nno", "nn"), ("nob", "nb"), ("nor", "no"),
    ("oci", "oc"), ("ori", "or"), ("pan", "pa"), ("per", "fa"), ("pol", "pl"), ("por", "pt"), ("pus", "ps"),
    ("roh", "rm"), ("ron", "ro"), ("rum", "ro"), ("rus", "ru"), ("san", "sa"), ("sin", "si"), ("slk", "sk"),
    ("slo", "sk"), ("slv", "sl"), ("som", "so"), ("spa", "es"), ("sqi", "sq"), ("srp", "sr"), ("swa", "sw"),
    ("swe", "sv"), ("tam", "ta"), ("tat", "tt"), ("tel", "te"), ("tgk", "tg"), ("tha", "th"), ("tib", "bo"),
    ("tuk", "tk"), ("tur", "tr"), ("uig", "ug"), ("ukr", "uk"), ("urd", "ur"), ("uzb", "uz"), ("vie", "vi"),
    ("wel", "cy"), ("xho", "xh"), ("yid", "yi"), ("yor", "yo"), ("zho", "zh"), ("zul", "zu"),
];

/// The two letters of ISO 639-1 for the three of ISO 639-2.
fn short_language(code: &str) -> Option<&'static str> {
    CODES.iter().find(|c| c.0 == code).map(|c| c.1)
}

/// The other way round, with the names libraries use where there are two. What follows the
/// language (a country) does not count.
pub(crate) fn long_language(code: &str) -> Option<&'static str> {
    const NATIVE: &[&str] = &[
        "bod", "ces", "cym", "deu", "ell", "eus", "fas", "fra", "hye", "isl", "kat", "mkd", "mri", "msa", "mya", "nld",
        "ron", "slk", "sqi", "zho",
    ];
    let short = code.get(..2)?;
    CODES.iter().find(|c| c.1 == short && !NATIVE.contains(&c.0)).map(|c| c.0)
}

/// What stands for the codec of a stream: four letters, or the number of a WAVE format.
fn tag_of(p: &CodecParameters) -> Option<Vec<u8>> {
    if p.media_type == MediaType::Audio {
        let tag = if p.codec_id == CodecId::Eac3 { Some(0x2000) } else { audio_tag(p.codec_id) };
        return tag.map(|t| t.to_le_bytes().to_vec());
    }
    let tag = match p.codec_id {
        CodecId::RawVideo => match p.pix_fmt? {
            PixelFormat::Yuv420p => *b"I420",
            PixelFormat::Yuyv422 => *b"YUY2",
            PixelFormat::Uyvy422 => *b"UYVY",
            PixelFormat::Nv12 => *b"NV12",
            PixelFormat::Nv21 => *b"NV21",
            PixelFormat::Gray8 => *b"Y800",
            PixelFormat::Yuv422p => *b"Y42B",
            PixelFormat::Yuv444p => *b"444P",
            _ => return None,
        },
        CodecId::Mpeg4 => match video_tag(p)? {
            t if t.to_vec() == p.codec_tag.to_le_bytes() => t,
            _ => *b"M4S2",
        },
        _ => video_tag(p)?,
    };
    Some(tag.to_vec())
}

/// BITMAPINFOHEADER with what goes in front of it.
fn video_format(p: &CodecParameters, tag: &[u8]) -> Vec<u8> {
    let mut b = Vec::new();
    let extra = &p.extradata[..p.extradata.len().min(0xff00)];
    put32(&mut b, p.width as u64);
    put32(&mut b, p.height as u64);
    b.push(2);
    put16(&mut b, 40 + extra.len());
    put32(&mut b, 40 + extra.len() as u64);
    put32(&mut b, p.width as u64);
    put32(&mut b, p.height as u64);
    put16(&mut b, 1);
    let raw = p.pix_fmt.filter(|_| p.codec_id == CodecId::RawVideo);
    let bytes = raw.map_or(p.width * p.height * 3, |f| f.image_size(p.width, p.height));
    put16(&mut b, if raw.is_some() { bytes * 8 / (p.width * p.height).max(1) } else { 24 });
    b.extend_from_slice(tag);
    put32(&mut b, bytes as u64);
    b.extend_from_slice(&[0; 16]);
    b.extend_from_slice(extra);
    b
}

/// The bit rate that a frame of audio tells, 0 when it tells none.
fn coded_rate(p: &CodecParameters, data: &[u8]) -> u64 {
    match p.codec_id {
        CodecId::Mp2 | CodecId::Mp3 => crate::mpa::MpaHeader::parse(data).map_or(0, |h| u64::from(h.bit_rate)),
        // A/52, table 5.18: the code of the frame size names the rate
        CodecId::Ac3 if data.len() > 5 && data[5] >> 3 <= 8 => {
            const RATES: [u16; 19] =
                [32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640];
            RATES.get(usize::from(data[4] & 63) / 2).map_or(0, |r| u64::from(*r) * 1000)
        }
        // six blocks of 256 samples
        CodecId::Ac3 | CodecId::Eac3 => data.len() as u64 * 8 * u64::from(p.sample_rate) / 1536,
        _ => 0,
    }
}

/// WAVEFORMATEX or WAVEFORMATEXTENSIBLE, and the number of bytes the spreading of the audio
/// over the packets is said to use.
fn audio_format(p: &CodecParameters, tag: u16) -> Result<(Vec<u8>, usize)> {
    use CodecId::*;
    let channels = usize::from(p.channels);
    let depth = match p.codec_id {
        PcmU8 | PcmAlaw | PcmMulaw => 8,
        PcmS16le => 16,
        PcmS24le => 24,
        PcmS32le | PcmF32le => 32,
        PcmF64le => 64,
        _ => 0,
    };
    let rate = p.sample_rate as usize;
    let given = p.block_align as usize;
    let (align, bits, spread) = match p.codec_id {
        _ if depth > 0 => (channels * depth / 8, depth, channels * depth / 8 * 256),
        AdpcmMs | AdpcmImaWav => (given, 4, given),
        Wmav1 | Wmav2 => (given, 16, given),
        AdpcmG722 => (1, 4, 400),
        Mp3 => (if rate < 32000 { 576 } else { 1152 }, 0, 400),
        Mp2 if given > 0 => (given, 0, given),
        Mp2 if p.bit_rate == 0 => (1152, 0, 400),
        Mp2 => ((144 * p.bit_rate as usize).div_ceil(rate.max(1)), 0, 400),
        Aac => (768 * channels, 16, 400),
        Ac3 => (3840, 16, 400),
        _ => (channels * 2, 16, 400),
    };
    if align == 0 || align > 0xffff {
        return Err(Error::arg(format!("asf: {} without a block size", p.codec_id)));
    }
    let extra = match p.codec_id {
        Mp3 => {
            let mut e = Vec::new();
            put16(&mut e, 1);
            put32(&mut e, 2);
            put16(&mut e, align);
            put16(&mut e, 1);
            put16(&mut e, 1393);
            e
        }
        Mp2 => {
            let mut e = Vec::new();
            put16(&mut e, 2);
            put32(&mut e, p.bit_rate);
            put16(&mut e, if channels == 2 { 1 } else { 8 });
            put16(&mut e, 0);
            put16(&mut e, 1);
            put16(&mut e, 16);
            put64(&mut e, 0);
            e
        }
        _ if depth > 0 => Vec::new(),
        _ => p.extradata[..p.extradata.len().min(0xff00)].to_vec(),
    };
    let float = matches!(p.codec_id, PcmF32le | PcmF64le);
    let extended = channels > 2 || rate > 48000 || depth > 16 && !float || p.codec_id == Eac3;
    let mut b = Vec::new();
    put16(&mut b, if extended { 0xfffe } else { usize::from(tag) });
    put16(&mut b, channels);
    put32(&mut b, rate as u64);
    put32(&mut b, if depth > 0 { (rate * align) as u64 } else { p.bit_rate / 8 });
    put16(&mut b, align);
    put16(&mut b, bits);
    if extended {
        put16(&mut b, 22 + extra.len());
        put16(&mut b, bits);
        let mask = if p.channel_mask != 0 { p.channel_mask } else { default_mask(channels) };
        put32(&mut b, mask);
        if p.codec_id == Eac3 {
            b.extend_from_slice(&guid(0xaf87fba7022dfb42a4d405cd93843bdd));
        } else {
            put32(&mut b, u64::from(tag));
            b.extend_from_slice(&[0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71]);
        }
    } else {
        put16(&mut b, extra.len());
    }
    b.extend_from_slice(&extra);
    b.resize(b.len().next_multiple_of(2), 0);
    Ok((b, spread))
}

fn default_mask(channels: usize) -> u64 {
    match channels {
        1 => 4,
        2 => 3,
        3 => 0xb,
        4 => 0x107,
        5 => 0x37,
        6 => 0x3f,
        7 => 0x70f,
        8 => 0x63f,
        _ => 0,
    }
}

impl AsfMuxer {
    /// The header, and the beginning of the data object. `done` when everything is written:
    /// the sizes are known then.
    fn head(&self, done: bool) -> Result<Vec<u8>> {
        let mut objects = Vec::new();
        let mut count = 0;
        let live = !self.out.is_seekable() || self.framed.is_some();
        let time = |ms: i64| ms.max(0) as u64 * 10_000;
        let mut b = Vec::new();

        // file properties
        b.extend_from_slice(&[0; 16]);
        put64(&mut b, if done { self.out.len() } else { 0 });
        let created = self.metadata.get("creation_time").and_then(fffmpeg_core::timefmt::parse_date).unwrap_or(0);
        put64(&mut b, created.saturating_add(11_644_473_600).clamp(0, 1 << 36) as u64 * 10_000_000);
        put64(&mut b, if done { self.packets.into() } else { 0 });
        put64(&mut b, time(self.end + PREROLL));
        put64(&mut b, time(self.end));
        put64(&mut b, PREROLL as u64);
        put32(&mut b, if live { 3 } else { 2 });
        put32(&mut b, self.size as u64);
        put32(&mut b, self.size as u64);
        let total: u64 = self.streams.iter().map(|s| s.params.bit_rate).sum();
        put32(&mut b, if total == 0 { u64::MAX } else { total });
        object(&mut objects, FILE_PROPERTIES, &b);
        count += 1;

        // header extension
        let mut inner = Vec::new();
        self.languages(&mut inner);
        let mut records = Vec::new();
        let mut n = 0;
        let known = |s: &Stream| s.params.sar.num > 0 && s.params.sar.den > 0;
        for (i, s) in self.streams.iter().enumerate().filter(|(i, s)| self.tracks[*i].video && known(s)) {
            let sar = s.params.sar;
            for (name, v) in [("AspectRatioX", sar.num), ("AspectRatioY", sar.den)] {
                let name = wide(name);
                put16(&mut records, 0);
                put16(&mut records, i + 1);
                put16(&mut records, name.len());
                put16(&mut records, 3);
                put32(&mut records, 4);
                records.extend_from_slice(&name);
                put32(&mut records, v as u64);
                n += 1;
            }
        }
        if n > 0 {
            b.clear();
            put16(&mut b, n);
            b.extend_from_slice(&records);
            object(&mut inner, METADATA, &b);
        }
        b.clear();
        b.extend_from_slice(&RESERVED_1);
        put16(&mut b, 6);
        put32(&mut b, inner.len() as u64);
        b.extend_from_slice(&inner);
        object(&mut objects, HEADER_EXTENSION, &b);
        count += 1;

        // tags
        let tags: Vec<(&str, &str)> =
            self.metadata.iter().filter(|t| t.0 != "creation_time").map(|(k, v)| (tag_name(k), v)).collect();
        let find = |name: &str| tags.iter().find(|t| t.0.eq_ignore_ascii_case(name)).map(|t| wide(t.1));
        let (title, author, copyright, rating) = (find("title"), find("author"), find("copyright"), find("rating"));
        if title.is_some() || author.is_some() || copyright.is_some() || rating.is_some() {
            b.clear();
            let parts = [title, author, copyright, None, rating].map(Option::unwrap_or_default);
            parts.iter().for_each(|p| put16(&mut b, p.len()));
            parts.iter().for_each(|p| b.extend_from_slice(p));
            object(&mut objects, CONTENT_DESCRIPTION, &b);
            count += 1;
        }
        if !tags.is_empty() {
            b.clear();
            put16(&mut b, tags.len());
            for (k, v) in tags.iter().take(0xffff) {
                for (i, text) in [wide(k), wide(v)].iter().enumerate() {
                    if i == 1 {
                        put16(&mut b, 0);
                    }
                    put16(&mut b, text.len());
                    b.extend_from_slice(text);
                }
            }
            object(&mut objects, EXTENDED_CONTENT, &b);
            count += 1;
        }

        let markers = objects.len();
        let mut rest = Vec::new();
        let mut codecs = RESERVED_2.to_vec();
        put32(&mut codecs, self.streams.len() as u64);
        for (i, s) in self.streams.iter().enumerate() {
            let p = &s.params;
            let video = self.tracks[i].video;
            let tag = tag_of(p).ok_or_else(|| Error::unsupported(format!("asf: codec '{}'", p.codec_id)))?;
            let (format, spread) =
                if video { (video_format(p, &tag), 0) } else { audio_format(p, u16::from_le_bytes([tag[0], tag[1]]))? };
            b.clear();
            b.extend_from_slice(if video { &VIDEO } else { &AUDIO });
            b.extend_from_slice(if video { &NO_CORRECTION } else { &AUDIO_SPREAD });
            put64(&mut b, 0);
            put32(&mut b, format.len() as u64);
            put32(&mut b, if video { 0 } else { 8 });
            put16(&mut b, i + 1);
            put32(&mut b, 0);
            b.extend_from_slice(&format);
            if !video {
                b.push(1);
                put16(&mut b, spread);
                put16(&mut b, spread);
                put16(&mut b, 1);
                b.push(0);
            }
            object(&mut rest, STREAM_PROPERTIES, &b);
            count += 1;

            let name = match p.codec_id {
                CodecId::Wmav2 => wide("Windows Media Audio V8"),
                id => wide(&id.to_string()),
            };
            put16(&mut codecs, if video { 1 } else { 2 });
            put16(&mut codecs, name.len() / 2);
            codecs.extend_from_slice(&name);
            put16(&mut codecs, 0);
            put16(&mut codecs, tag.len());
            codecs.extend_from_slice(&tag);
        }
        object(&mut rest, CODEC_LIST, &codecs);
        count += 1;

        // chapters: they say where the data begins, which is behind them
        if !self.chapters.is_empty() {
            let names: Vec<Vec<u8>> = self.chapters.iter().map(|c| wide(&c.title)).collect();
            let length = 24 + 24 + names.iter().map(|n| 30 + n.len()).sum::<usize>();
            let begin = (30 + objects.len() + length + rest.len() + 50) as u64;
            b.clear();
            b.extend_from_slice(&RESERVED_4);
            put32(&mut b, self.chapters.len() as u64);
            put16(&mut b, 0);
            put16(&mut b, 0);
            for (c, name) in self.chapters.iter().zip(&names) {
                put64(&mut b, begin + self.place(c.start_us / 1000) * self.size as u64);
                put64(&mut b, time(c.start_us / 1000 + PREROLL));
                put16(&mut b, 12 + name.len());
                put64(&mut b, 0);
                put32(&mut b, name.len() as u64 / 2);
                b.extend_from_slice(name);
            }
            let mut o = Vec::new();
            object(&mut o, MARKERS, &b);
            objects.splice(markers..markers, o);
            count += 1;
        }
        objects.extend_from_slice(&rest);

        let mut all = HEADER.to_vec();
        put64(&mut all, objects.len() as u64 + 30);
        put32(&mut all, count);
        all.extend_from_slice(&[1, 2]);
        all.extend_from_slice(&objects);
        all.extend_from_slice(&DATA);
        put64(&mut all, 50 + if done { u64::from(self.packets) * self.size as u64 } else { 0 });
        all.extend_from_slice(&[0; 16]);
        put64(&mut all, if done { self.packets.into() } else { 0 });
        all.extend_from_slice(&[1, 1]);
        Ok(all)
    }

    /// The packet with the last key picture at `ms`.
    fn place(&self, ms: i64) -> u64 {
        self.keys.iter().take_while(|k| k.time <= ms).last().map_or(0, |k| k.packet.into())
    }

    /// The languages of the streams, and what goes with them.
    fn languages(&self, out: &mut Vec<u8>) {
        let own: Vec<Option<&str>> =
            self.streams.iter().map(|s| s.metadata.get("language").and_then(short_language)).collect();
        let mut list: Vec<&str> = Vec::new();
        for l in own.iter().flatten() {
            if !list.contains(l) {
                list.push(l);
            }
        }
        if list.is_empty() {
            return;
        }
        let mut b = Vec::new();
        put16(&mut b, list.len());
        for l in &list {
            let l = wide(l);
            b.push(l.len() as u8);
            b.extend_from_slice(&l);
        }
        object(out, LANGUAGES, &b);
        let index = |i: usize| own[i].and_then(|l| list.iter().position(|k| *k == l)).unwrap_or(0);
        if list.len() > 1 {
            // only one of the audio streams is to be played
            b.clear();
            b.extend_from_slice(&EXCLUSIVE_LANGUAGE);
            let groups: Vec<Vec<usize>> = (0..list.len())
                .map(|l| (0..own.len()).filter(|&i| !self.tracks[i].video && index(i) == l).collect())
                .collect();
            put16(&mut b, groups.len());
            for g in &groups {
                put16(&mut b, g.len());
                g.iter().for_each(|i| put16(&mut b, i + 1));
            }
            object(out, MUTUAL_EXCLUSION, &b);
        }
        for (i, s) in self.streams.iter().enumerate().filter(|s| s.1.metadata.contains("language")) {
            b.clear();
            put64(&mut b, 0);
            put64(&mut b, 0);
            for _ in 0..2 {
                put32(&mut b, s.params.bit_rate);
                put32(&mut b, 5000);
                put32(&mut b, 0);
            }
            put32(&mut b, 0);
            put32(&mut b, 2);
            put16(&mut b, i + 1);
            put16(&mut b, index(i));
            put64(&mut b, 0);
            put32(&mut b, 0);
            object(out, EXTENDED_STREAM, &b);
        }
    }

    fn frame(&mut self, kind: u8, flags: u16, data: &[u8]) -> Result<()> {
        if let Some(n) = &mut self.framed {
            let mut b = vec![b'$', kind];
            put16(&mut b, data.len() + 8);
            put32(&mut b, u64::from(*n));
            b.extend_from_slice(&flags.to_be_bytes());
            put16(&mut b, data.len() + 8);
            *n += 1;
            self.out.write(&b)?;
        }
        self.out.write(data)
    }

    /// Write the packet that is being filled.
    fn close(&mut self) -> Result<()> {
        if self.count == 0 {
            return Ok(());
        }
        let mut b = vec![0x82, 0, 0];
        let several = u8::from(!self.alone);
        let left = self.size - if self.alone { ONE } else { SEVERAL } - self.payloads.len();
        let (kind, padding): (u8, &[u8]) = match left {
            0 => (0, &[]),
            1..=255 => (0x08, &[(left - 1) as u8]),
            _ => (0x10, &((left - 2) as u16).to_le_bytes()),
        };
        b.push(kind | several);
        b.push(0x5d);
        b.extend_from_slice(padding);
        put32(&mut b, self.times[0].max(0) as u64);
        put16(&mut b, (self.times[1] - self.times[0]).max(0) as usize);
        if !self.alone {
            b.push(0x80 | self.count);
        }
        b.append(&mut self.payloads);
        b.resize(self.size, 0);
        self.count = 0;
        self.alone = false;
        self.packets = self.packets.saturating_add(1);
        self.frame(b'D', 0, &b)
    }
}

impl Muxer for AsfMuxer {
    fn write_header(&mut self, streams: &[Stream], metadata: &Metadata) -> Result<()> {
        if streams.is_empty() || streams.len() > 127 {
            return Err(Error::arg("ASF can only handle a maximum of 127 streams"));
        }
        for s in streams {
            let p = &s.params;
            if p.codec_id == CodecId::Aac && p.extradata.is_empty() {
                return Err(Error::arg("ADTS is only supported with codec tag 0x1610"));
            }
            let video = p.media_type == MediaType::Video;
            if video && (p.width == 0 || p.height == 0) || !video && (p.sample_rate == 0 || p.channels == 0) {
                return Err(Error::arg("asf: dimensions or sample rate not set"));
            }
            self.tracks.push(Track { video, objects: 0 });
        }
        self.streams = streams.to_vec();
        self.metadata = metadata.clone();
        let head = self.head(false)?;
        self.header = head.len();
        self.frame(b'H', 0x000c, &head)
    }

    fn set_chapters(&mut self, chapters: &[Chapter]) {
        self.chapters = chapters.to_vec();
    }

    fn time_base(&self, _stream: usize) -> Option<Rational> {
        Some(Rational::new(1, 1000))
    }

    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        let i = packet.stream_index;
        let (Some(track), Some(stream)) = (self.tracks.get_mut(i), self.streams.get_mut(i)) else {
            return Err(Error::arg("asf: packet for an undeclared stream"));
        };
        if packet.data.is_empty() {
            return Ok(());
        }
        if track.objects == 0 && stream.params.bit_rate == 0 {
            // for the header that is written at the end
            stream.params.bit_rate = coded_rate(&stream.params, &packet.data);
        }
        let tb = if packet.time_base.num > 0 && packet.time_base.den > 0 { packet.time_base } else { stream.time_base };
        let ms = |t: i64| rescale(t, tb, Rational::new(1, 1000));
        let Some(time) = packet.dts_or_pts().map(ms) else {
            return Err(Error::arg("asf: a packet without a timestamp"));
        };
        if !(-PREROLL..=i64::from(u32::MAX) - PREROLL).contains(&time) {
            return Err(Error::arg("asf: timestamps go beyond what the format can store"));
        }
        track.objects += 1;
        let (video, number) = (track.video, track.objects as u8);
        self.end = self.end.max(packet.pts.map_or(time, ms).saturating_add(ms(packet.duration.max(0))));
        self.last = packet.pts.map_or(time, ms);
        let begin = self.packets;
        let total = packet.data.len();
        let mut at = 0;
        while at < total {
            let left = total - at;
            let whole = self.size - ONE - PAYLOAD;
            let mut room = self.size - SEVERAL - self.payloads.len();
            // audio is not cut if it need not be
            if self.count > 0 && (room <= PAYLOAD + 2 || self.count == 63 || !video && room < left + PAYLOAD + 2) {
                self.close()?;
                room = self.size - SEVERAL;
            }
            // (no other payload would fit behind the end of an object that nearly fills it)
            self.alone = self.count == 0 && left + 20 >= whole;
            let mut n = if self.alone {
                left.min(whole) - usize::from(left + 1 == whole)
            } else {
                left.min(room - PAYLOAD - 2)
            };
            let behind = if self.alone { 0 } else { room - PAYLOAD - 2 - n };
            if n > 1 && (behind == 1 || behind == PAYLOAD + 4 && self.count == 0) {
                // a single byte cannot be padded (as ffmpeg sees it), so there are two; and the
                // first payload of a packet leaves no place that is nearly too small for another
                n -= 1;
            }
            if self.count == 0 {
                self.times[0] = time;
            }
            self.times[1] = time;
            self.count += 1;
            let b = &mut self.payloads;
            b.push((i + 1) as u8 | if video && packet.key { 0x80 } else { 0 });
            b.push(number);
            put32(b, at as u64);
            b.push(8);
            put32(b, total as u64);
            put32(b, (time + PREROLL) as u64);
            if !self.alone {
                put16(b, n);
            }
            b.extend_from_slice(&packet.data[at..at + n]);
            at += n;
            // (at once: what comes next begins in the next packet, also for the index)
            if self.alone || self.payloads.len() + SEVERAL + PAYLOAD + 2 >= self.size {
                self.close()?;
            }
        }
        if video && packet.key {
            let time = packet.pts.map_or(time, ms);
            self.keys.push(Key { time, packet: begin, count: (self.packets - begin).min(0xffff) as u16 });
        }
        Ok(())
    }

    fn write_trailer(&mut self) -> Result<()> {
        self.close()?;
        if self.framed.is_some() {
            return self.frame(b'E', 0, &[]);
        }
        if !self.out.is_seekable() {
            return Ok(());
        }
        if self.tracks.iter().any(|t| t.video) {
            let mut b = vec![0; 16];
            put64(&mut b, 10_000_000);
            put32(&mut b, self.keys.iter().map(|k| k.count).max().unwrap_or(0).into());
            let last = (self.last + PREROLL) / 1000 + 2;
            let last = last.clamp(0, LONGEST);
            put32(&mut b, last as u64);
            let mut next = 0;
            for second in 0..last {
                while self.keys.get(next + 1).is_some_and(|k| k.time + PREROLL <= second * 1000) {
                    next += 1;
                }
                let k = self.keys.get(next);
                put32(&mut b, k.map_or(0, |k| k.packet.into()));
                put16(&mut b, k.map_or(0, |k| k.count.into()));
            }
            let mut o = Vec::new();
            object(&mut o, SIMPLE_INDEX, &b);
            self.out.write(&o)?;
        }
        let head = self.head(true)?;
        if head.len() == self.header {
            let end = self.out.tell();
            self.out.seek(0)?;
            self.out.write(&head)?;
            self.out.seek(end)?;
        }
        Ok(())
    }
}
