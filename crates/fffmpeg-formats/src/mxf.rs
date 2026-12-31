//! MXF (Material eXchange Format, SMPTE ST 377-1), operational pattern 1a.
//!
//! Everything in the file is a KLV triplet: a 16 byte key (a SMPTE universal label), a BER
//! coded length and the value. A partition pack opens every part of the file; the header
//! partition holds the metadata as "local sets", a graph of objects that refer to each other
//! by their instance ids: the material package says what is to be played, the source package
//! which tracks the file has, the descriptors what they contain.
//!
//! The essence is frame wrapped (ST 379): one content package per edit unit (a video frame)
//! with a system item, the picture and the sound that belongs to it. An index table in the
//! footer says where each of them starts (ST 377-1, clause 11).
//!
//! The muxer writes MPEG-2 video (ST 381-1), H.264 (ST 381-3) and PCM (ST 382). Its layout of partitions, the order of
//! the sets and the values of the descriptors follow what ffmpeg's files contain.
use crate::es::PtsGenerator;
use crate::nalu::{H264Sps, ToAnnexB};
use fffmpeg_core::bits::BitReader;
use fffmpeg_core::{
    rescale, CodecId, CodecParameters, ColorMatrix, ColorRange, Demuxer, Error, Input, MediaType, Metadata, Muxer,
    Options, Output, Packet, PixelFormat, ProbeData, Rational, Result, SampleFormat, Stream,
};
use std::collections::{HashMap, VecDeque};

type Ul = [u8; 16];

const fn ul(v: u128) -> Ul {
    v.to_be_bytes()
}

/// Partition pack; byte 13 is the kind, byte 14 the status.
const PARTITION: Ul = ul(0x060e2b34_02050101_0d010201_01000000);
const PRIMER: Ul = ul(0x060e2b34_02050101_0d010201_01050100);
const RANDOM_INDEX: Ul = ul(0x060e2b34_02050101_0d010201_01110100);
const FILL: Ul = ul(0x060e2b34_01010102_03010210_01000000);
const INDEX_SEGMENT: Ul = ul(0x060e2b34_02530101_0d010201_01100100);
/// Structural metadata; byte 14 is the kind of set.
const LOCAL_SET: Ul = ul(0x060e2b34_02530101_0d010101_01010000);
/// Essence element; the last four bytes are the track number.
const ESSENCE: Ul = ul(0x060e2b34_01020101_0d010301_00000000);
const SYSTEM_ITEM: Ul = ul(0x060e2b34_02050101_0d010301_04010100);
const PACKAGE_METADATA: Ul = ul(0x060e2b34_02430101_0d010301_04010201);

const OP1A: Ul = ul(0x060e2b34_04010101_0d010201_01010900);
const MULTIPLE_WRAPPINGS: Ul = ul(0x060e2b34_04010103_0d010301_027f0100);
const AVC_FRAME_WRAPPED: Ul = ul(0x060e2b34_0401010a_0d010301_02106001);
const MPEG_FRAME_WRAPPED: Ul = ul(0x060e2b34_04010102_0d010301_02046001);
const WAVE_FRAME_WRAPPED: Ul = ul(0x060e2b34_04010101_0d010301_02060300);

const DATA_TIMECODE: Ul = ul(0x060e2b34_04010101_01030201_01000000);
const DATA_PICTURE: Ul = ul(0x060e2b34_04010101_01030202_01000000);
const DATA_SOUND: Ul = ul(0x060e2b34_04010101_01030202_02000000);

const PRODUCT: Ul = *b"FFFmpeg\0OP1a\0\0\0\0";

/// The local tags in use and what they stand for (SMPTE RP 210).
#[rustfmt::skip]
const TAGS: &[(u16, u128)] = &[
    (0x0201, 0x060e2b34_01010102_04070100_00000000),
    (0x0202, 0x060e2b34_01010102_07020201_01030000),
    (0x1001, 0x060e2b34_01010102_06010104_06090000),
    (0x1101, 0x060e2b34_01010102_06010103_01000000),
    (0x1102, 0x060e2b34_01010102_06010103_02000000),
    (0x1201, 0x060e2b34_01010102_07020103_01040000),
    (0x1501, 0x060e2b34_01010102_07020103_01050000),
    (0x1502, 0x060e2b34_01010102_04040101_02060000),
    (0x1503, 0x060e2b34_01010101_04040101_05000000),
    (0x1901, 0x060e2b34_01010102_06010104_05010000),
    (0x1902, 0x060e2b34_01010102_06010104_05020000),
    (0x2701, 0x060e2b34_01010102_06010106_01000000),
    (0x3001, 0x060e2b34_01010101_04060101_00000000),
    (0x3002, 0x060e2b34_01010101_04060102_00000000),
    (0x3004, 0x060e2b34_01010102_06010104_01020000),
    (0x3006, 0x060e2b34_01010105_06010103_05000000),
    (0x3201, 0x060e2b34_01010102_04010601_00000000),
    (0x3202, 0x060e2b34_01010101_04010502_01000000),
    (0x3203, 0x060e2b34_01010101_04010502_02000000),
    (0x3204, 0x060e2b34_01010101_04010501_07000000),
    (0x3205, 0x060e2b34_01010101_04010501_08000000),
    (0x3206, 0x060e2b34_01010101_04010501_09000000),
    (0x3207, 0x060e2b34_01010101_04010501_0a000000),
    (0x3208, 0x060e2b34_01010101_04010501_0b000000),
    (0x3209, 0x060e2b34_01010101_04010501_0c000000),
    (0x320a, 0x060e2b34_01010101_04010501_0d000000),
    (0x320b, 0x060e2b34_01010101_04010501_0e000000),
    (0x320c, 0x060e2b34_01010101_04010301_04000000),
    (0x320d, 0x060e2b34_01010102_04010302_05000000),
    (0x320e, 0x060e2b34_01010101_04010101_01000000),
    (0x3212, 0x060e2b34_01010102_04010301_06000000),
    (0x3217, 0x060e2b34_01010105_04010302_07000000),
    (0x321a, 0x060e2b34_01010102_04010201_01030100),
    (0x3301, 0x060e2b34_01010102_04010503_0a000000),
    (0x3302, 0x060e2b34_01010101_04010501_05000000),
    (0x3303, 0x060e2b34_01010101_04010501_06000000),
    (0x3304, 0x060e2b34_01010101_04010503_03000000),
    (0x3305, 0x060e2b34_01010101_04010503_04000000),
    (0x3306, 0x060e2b34_01010102_04010503_05000000),
    (0x3307, 0x060e2b34_01010102_04180104_00000000),
    (0x3308, 0x060e2b34_01010102_04010501_10000000),
    (0x3b02, 0x060e2b34_01010102_07020110_02040000),
    (0x3b03, 0x060e2b34_01010102_06010104_02010000),
    (0x3b05, 0x060e2b34_01010102_03010201_05000000),
    (0x3b06, 0x060e2b34_01010102_06010104_06040000),
    (0x3b07, 0x060e2b34_01010102_03010201_04000000),
    (0x3b09, 0x060e2b34_01010105_01020203_00000000),
    (0x3b0a, 0x060e2b34_01010105_01020210_02010000),
    (0x3b0b, 0x060e2b34_01010105_01020210_02020000),
    (0x3c01, 0x060e2b34_01010102_05200701_02010000),
    (0x3c02, 0x060e2b34_01010102_05200701_03010000),
    (0x3c03, 0x060e2b34_01010102_05200701_04000000),
    (0x3c04, 0x060e2b34_01010102_05200701_05010000),
    (0x3c05, 0x060e2b34_01010102_05200701_07000000),
    (0x3c06, 0x060e2b34_01010102_07020110_02030000),
    (0x3c07, 0x060e2b34_01010102_05200701_0a000000),
    (0x3c08, 0x060e2b34_01010102_05200701_06010000),
    (0x3c09, 0x060e2b34_01010102_05200701_01000000),
    (0x3c0a, 0x060e2b34_01010101_01011502_00000000),
    (0x3d01, 0x060e2b34_01010104_04020303_04000000),
    (0x3d02, 0x060e2b34_01010104_04020301_04000000),
    (0x3d03, 0x060e2b34_01010105_04020301_01010000),
    (0x3d07, 0x060e2b34_01010105_04020101_04000000),
    (0x3d09, 0x060e2b34_01010105_04020303_05000000),
    (0x3d0a, 0x060e2b34_01010105_04020302_01000000),
    (0x3f01, 0x060e2b34_01010104_06010104_060b0000),
    (0x3f05, 0x060e2b34_01010104_04060201_00000000),
    (0x3f06, 0x060e2b34_01010104_01030405_00000000),
    (0x3f07, 0x060e2b34_01010104_01030404_00000000),
    (0x3f08, 0x060e2b34_01010104_04040401_01000000),
    (0x3f09, 0x060e2b34_01010105_04040401_06000000),
    (0x3f0a, 0x060e2b34_01010105_04040402_05000000),
    (0x3f0b, 0x060e2b34_01010105_05300406_00000000),
    (0x3f0c, 0x060e2b34_01010105_07020103_010a0000),
    (0x3f0d, 0x060e2b34_01010105_07020201_01020000),
    (0x4401, 0x060e2b34_01010101_01011510_00000000),
    (0x4403, 0x060e2b34_01010102_06010104_06050000),
    (0x4404, 0x060e2b34_01010102_07020110_02050000),
    (0x4405, 0x060e2b34_01010102_07020110_01030000),
    (0x4701, 0x060e2b34_01010102_06010104_02030000),
    (0x4801, 0x060e2b34_01010102_01070101_00000000),
    (0x4803, 0x060e2b34_01010102_06010104_02040000),
    (0x4804, 0x060e2b34_01010102_01040103_00000000),
    (0x4b01, 0x060e2b34_01010102_05300405_00000000),
    (0x4b02, 0x060e2b34_01010102_07020103_01030000),
    (0x8000, 0x060e2b34_01010105_04010602_010b0000),
    (0x8003, 0x060e2b34_01010105_04010602_01050000),
    (0x8004, 0x060e2b34_01010105_04010602_01060000),
    (0x8006, 0x060e2b34_01010105_04010602_01080000),
    (0x8007, 0x060e2b34_01010105_04010602_010a0000),
    (0x8008, 0x060e2b34_01010105_04010602_01090000),
    (0x8100, 0x060e2b34_01010109_06010104_06100000),
    (0x8200, 0x060e2b34_0101010e_04010606_010e0000),
    (0x8201, 0x060e2b34_0101010e_04010606_010a0000),
    (0x8202, 0x060e2b34_0101010e_04010606_010d0000),
];

const BODY_SID: u32 = 1;
const INDEX_SID: u32 = 2;
/// Everything starts at a multiple of this ("KLV alignment grid").
const GRID: u64 = 512;
/// The value of a local tag is at most 64 KiB, which limits an index segment.
const SEGMENT_ENTRIES: usize = 4000;

/// The kinds of sets, by byte 14 of their key.
mod set {
    pub const SEQUENCE: u8 = 0x0f;
    pub const SOURCE_CLIP: u8 = 0x11;
    pub const TIMECODE: u8 = 0x14;
    pub const CONTENT_STORAGE: u8 = 0x18;
    pub const ESSENCE_DATA: u8 = 0x23;
    pub const CDCI: u8 = 0x28;
    pub const PREFACE: u8 = 0x2f;
    pub const IDENTIFICATION: u8 = 0x30;
    pub const MATERIAL_PACKAGE: u8 = 0x36;
    pub const SOURCE_PACKAGE: u8 = 0x37;
    pub const TRACK: u8 = 0x3b;
    pub const MULTIPLE: u8 = 0x44;
    pub const AES3: u8 = 0x47;
    pub const MPEG2: u8 = 0x51;
    pub const AVC: u8 = 0x6e;
}

// ---------------------------------------------------------------------------------
// Writing
// ---------------------------------------------------------------------------------

fn put_klv(out: &mut Vec<u8>, key: &Ul, value: &[u8]) {
    out.extend_from_slice(key);
    put_length(out, value.len());
    out.extend_from_slice(value);
}

/// Four bytes, or nine for what does not fit.
fn put_length(out: &mut Vec<u8>, n: usize) {
    if n < 1 << 24 {
        out.extend_from_slice(&(n as u32 | 0x83 << 24).to_be_bytes());
    } else {
        out.push(0x88);
        out.extend_from_slice(&(n as u64).to_be_bytes());
    }
}

/// Bytes a fill item needs at `at` to reach the grid: none, or enough for its key and length.
fn fill_size(at: u64) -> usize {
    match (GRID - at % GRID) % GRID {
        0 => 0,
        n if n < 20 => (n + GRID) as usize,
        n => n as usize,
    }
}

fn put_fill(out: &mut Vec<u8>, at: u64) {
    let n = fill_size(at);
    if n > 0 {
        put_klv(out, &FILL, &vec![0; n - 20]);
    }
}

fn set_key(kind: u8) -> Ul {
    let mut key = LOCAL_SET;
    key[14] = kind;
    key
}

/// The instance id of an object: only has to differ within the file.
fn uid(kind: u8, n: usize) -> Ul {
    let mut id = *b"FFFmpeg\0\0\0\0\0\0\0\0\0";
    id[11] = kind;
    id[12..].copy_from_slice(&(n as u32).to_be_bytes());
    id
}

/// A local set under construction.
struct LocalSet {
    kind: u8,
    body: Vec<u8>,
}

impl LocalSet {
    fn new(kind: u8, n: usize) -> LocalSet {
        let mut s = LocalSet { kind, body: Vec::new() };
        s.put(0x3c0a, &uid(kind, n));
        s
    }
    fn put(&mut self, tag: u16, value: &[u8]) {
        debug_assert!(TAGS.iter().any(|t| t.0 == tag), "{tag:04x} is not in the primer");
        self.body.extend_from_slice(&tag.to_be_bytes());
        self.body.extend_from_slice(&(value.len().min(0xffff) as u16).to_be_bytes());
        self.body.extend_from_slice(&value[..value.len().min(0xffff)]);
    }
    fn u8(&mut self, tag: u16, v: u8) {
        self.put(tag, &[v]);
    }
    fn u16(&mut self, tag: u16, v: u16) {
        self.put(tag, &v.to_be_bytes());
    }
    fn u32(&mut self, tag: u16, v: u32) {
        self.put(tag, &v.to_be_bytes());
    }
    fn i64(&mut self, tag: u16, v: i64) {
        self.put(tag, &v.to_be_bytes());
    }
    fn ratio(&mut self, tag: u16, r: Rational) {
        self.put(tag, &ratio(r));
    }
    fn text(&mut self, tag: u16, s: &str) {
        let v: Vec<u8> = s.encode_utf16().chain([0]).flat_map(u16::to_be_bytes).collect();
        self.put(tag, &v);
    }
    fn batch(&mut self, tag: u16, items: &[Ul]) {
        self.put(tag, &batch(items));
    }
    fn write(&self, out: &mut Vec<u8>) {
        put_klv(out, &set_key(self.kind), &self.body);
    }
}

fn ratio(r: Rational) -> [u8; 8] {
    let mut v = [0; 8];
    v[..4].copy_from_slice(&(r.num as u32).to_be_bytes());
    v[4..].copy_from_slice(&(r.den as u32).to_be_bytes());
    v
}

fn batch(items: &[Ul]) -> Vec<u8> {
    let mut v = (items.len() as u32).to_be_bytes().to_vec();
    v.extend_from_slice(&16u32.to_be_bytes());
    v.extend_from_slice(items.as_flattened());
    v
}

/// The frame rates of ST 377-1 content and their code in the system item (ST 326).
fn rate_code(r: Rational) -> Option<u8> {
    let r = r.reduced();
    Some(match (r.num, r.den) {
        (24, 1) => 2,
        (24000, 1001) => 3,
        (25, 1) => 4,
        (30, 1) => 6,
        (30000, 1001) => 7,
        (50, 1) => 10,
        (60, 1) => 12,
        (60000, 1001) => 13,
        _ => return None,
    })
}

/// A timecode as frames since midnight.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Timecode {
    start: i64,
    /// Frames per second, rounded up.
    base: i64,
    drop: bool,
}

impl Timecode {
    fn parse(text: &str, base: i64) -> Option<Timecode> {
        let drop = text.contains([';', '.']);
        let v: Vec<i64> = text.split([':', ';', '.']).map(|s| s.parse().ok()).collect::<Option<_>>()?;
        let [h, m, s, f] = v[..] else { return None };
        if !(0..24).contains(&h) || !(0..60).contains(&m) || !(0..60).contains(&s) || !(0..base).contains(&f) {
            return None;
        }
        let minutes = h * 60 + m;
        let dropped = if drop { (minutes - minutes / 10) * (base / 15) } else { 0 };
        Some(Timecode { start: (minutes * 60 + s) * base + f - dropped, base, drop })
    }

    /// Hours, minutes, seconds and frames of a frame.
    fn split(&self, frame: i64) -> [i64; 4] {
        let mut n = frame;
        if self.drop {
            // two labels (four at 60) are left out every minute but every tenth
            let two = self.base / 15;
            let ten = self.base * 600 - 9 * two;
            let minute = self.base * 60 - two;
            let (d, m) = (n / ten, n % ten);
            n += 9 * two * d + if m >= two { two * ((m - two) / minute) } else { 0 };
        }
        let s = n / self.base;
        [s / 3600 % 24, s / 60 % 60, s % 60, n % self.base]
    }

    fn text(&self) -> String {
        let [h, m, s, f] = self.split(self.start);
        format!("{h:02}:{m:02}:{s:02}{}{f:02}", if self.drop { ';' } else { ':' })
    }

    /// The label of a frame as ST 12 has it in a recording: every second frame of the rates
    /// above 30 has the number of the one before and a mark.
    fn label(&self, n: i64) -> [u8; 4] {
        let [h, m, s, f] = self.split(self.start + n);
        let (f, second) = if self.base > 30 { (f / 2, f % 2 != 0) } else { (f, false) };
        let bcd = |v: i64| (v / 10 << 4 | v % 10) as u8;
        [bcd(f) | u8::from(self.drop) << 6, bcd(s) | u8::from(second) << 7, bcd(m), bcd(h)]
    }
}

enum Essence {
    Video(Option<ToAnnexB>),
    /// Sound: what has not been written yet, and bytes per sample of all channels.
    Audio(VecDeque<u8>, usize),
}

struct OutTrack {
    params: CodecParameters,
    number: u32,
    essence: Essence,
}

/// One edit unit in the index table.
struct Unit {
    /// Distance to the key frame before it.
    key: i8,
    flags: u8,
    offset: u64,
    /// Where the sound starts in it.
    slice: u32,
    pts: i64,
}

struct MxfMuxer {
    out: Output,
    tracks: Vec<OutTrack>,
    rate: Rational,
    timecode: Timecode,
    /// `-timecode`
    start_label: Option<String>,
    created: [u8; 8],
    umid: [u8; 32],
    /// Pictures waiting for their sound.
    waiting: VecDeque<(Vec<u8>, bool, i64)>,
    /// How many pictures the first one is decoded before it is shown.
    ahead: Option<usize>,
    units: Vec<Unit>,
    last_key: usize,
    /// The key picture before that one, and the time of the last.
    key_before: usize,
    key_pts: i64,
    closed: bool,
    /// The longest group and run of B pictures, and whether every group was closed.
    longest: (usize, usize),
    all_closed: bool,
    run: usize,
    /// Set once the descriptor of the picture is known and the header has been written.
    essence_start: Option<u64>,
    video: Option<VideoInfo>,
}

/// What the descriptor needs to know of the first picture.
#[derive(Clone)]
struct VideoInfo {
    coding: Ul,
    interlaced: bool,
    profile: u8,
    level: u8,
    format: PixelFormat,
    /// Of MPEG-2 video.
    mpeg2: Option<Mpeg2Info>,
}

#[derive(Clone, Copy)]
struct Mpeg2Info {
    bit_rate: u32,
    low_delay: bool,
    /// The upper field comes first.
    upper: bool,
}

/// The headers in front of the slices of an MPEG-2 picture (ISO/IEC 13818-2, 6.2.2 and 6.2.3).
#[derive(Default)]
struct Mpeg2Picture {
    sequence: Option<u32>,
    /// Profile and level, progressive, 4:2:2, low delay.
    extension: Option<(u8, bool, bool, bool)>,
    closed: bool,
    kind: u8,
    upper: bool,
}

impl Mpeg2Picture {
    fn read(data: &[u8]) -> Mpeg2Picture {
        let mut p = Mpeg2Picture::default();
        let mut at = 0;
        while let Some(n) = data[at..].windows(3).position(|w| w == [0, 0, 1]) {
            at += n + 3;
            let mut v = [0u8; 7];
            let Some((&code, rest)) = data[at..].split_first() else { break };
            let n = rest.len().min(7);
            v[..n].copy_from_slice(&rest[..n]);
            match (code, v[0] >> 4) {
                (0xb3, _) => p.sequence = Some(u32::from(v[4]) << 10 | u32::from(v[5]) << 2 | u32::from(v[6]) >> 6),
                (0xb5, 1) => {
                    let more = u32::from(v[2] & 0x1f) << 7 | u32::from(v[3]) >> 1;
                    p.sequence = p.sequence.map(|low| low | more << 18);
                    p.extension = Some((v[0] << 4 | v[1] >> 4, v[1] & 8 != 0, v[1] & 6 == 4, v[5] & 0x80 != 0));
                }
                (0xb8, _) => p.closed = v[3] & 0x40 != 0,
                (0, _) => p.kind = v[1] >> 3 & 7,
                (0xb5, 8) => p.upper = v[3] & 0x80 != 0,
                (1..=0xaf, _) => break,
                _ => {}
            }
        }
        p
    }

    /// Index flags (ST 377-1, 11.2.3): random access, sequence header, the two directions of
    /// prediction.
    fn flags(&self) -> u8 {
        match self.kind {
            2 => 0x22,
            3 => 0x33,
            _ if self.sequence.is_none() => 0,
            _ => 0x40 | u8::from(self.closed) << 7,
        }
    }
}

pub fn create(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(MxfMuxer {
        out,
        tracks: Vec::new(),
        rate: Rational::new(25, 1),
        timecode: Timecode { start: 0, base: 25, drop: false },
        start_label: opts.get("timecode").map(str::to_string),
        created: [0; 8],
        umid: [0; 32],
        waiting: VecDeque::new(),
        ahead: None,
        units: Vec::new(),
        last_key: 0,
        key_before: 0,
        key_pts: 0,
        closed: true,
        longest: (0, 0),
        all_closed: true,
        run: 0,
        essence_start: None,
        video: None,
    }))
}

/// `2024-05-06T07:08:09.123Z` in the form of the file: the date, the time and quarters of
/// hundredths of a second.
fn timestamp(text: &str) -> Option<[u8; 8]> {
    let v: Vec<u32> = text
        .split(|c: char| !c.is_ascii_digit())
        .filter(|s| !s.is_empty())
        .map(|s| s.get(..4.min(s.len())).and_then(|s| s.parse().ok()))
        .collect::<Option<_>>()?;
    if v.len() < 6 {
        return None;
    }
    let millis = v.get(6).copied().unwrap_or(0).min(999);
    let y = (v[0] as u16).to_be_bytes();
    Some([y[0], y[1], v[1] as u8, v[2] as u8, v[3] as u8, v[4] as u8, v[5] as u8, (millis / 4) as u8])
}

/// A number no other file has.
fn unique() -> [u8; 16] {
    use std::hash::{BuildHasher, Hasher, RandomState};
    let half = || RandomState::new().build_hasher().finish().to_be_bytes();
    let mut v = [0; 16];
    v[..8].copy_from_slice(&half());
    v[8..].copy_from_slice(&half());
    v
}

impl VideoInfo {
    fn h264(data: &[u8], params: &CodecParameters) -> VideoInfo {
        let nals = fffmpeg_core::h26x::annexb_nals(data);
        let sps = nals.iter().find(|n| n.first().is_some_and(|b| b & 0x1f == 7)).and_then(|n| H264Sps::parse(n).ok());
        let sps = sps.unwrap_or_default();
        // The picture coding of ST 381-3: the profile, and whether it is one of the intra ones.
        let intra = sps.constraint_flags & 0x10 != 0;
        let coding = match (sps.profile, intra) {
            (66, _) => 0x3111_01,
            (77, _) => 0x3120_01,
            (100, _) => 0x3140_01,
            (110, false) => 0x3150_01,
            (110, true) => 0x3220_01,
            (122, false) => 0x3160_01,
            (122, true) => 0x3230_01,
            (244, false) => 0x3170_01,
            (244, true) => 0x3240_01,
            _ => 0x3000_00,
        };
        VideoInfo {
            // (the label of the intra 4:4:4 profile is of a later version of the registry)
            coding: ul(if coding == 0x3240_01 {
                0x060e2b34_0401010d_04010202_01324001
            } else {
                0x060e2b34_0401010a_04010202_01000000 | coding
            }),
            interlaced: sps.width_mbs > 0 && !sps.frame_mbs_only,
            profile: sps.profile,
            level: sps.level,
            format: params.pix_fmt.or_else(|| sps.pix_fmt()).unwrap_or(PixelFormat::Yuv420p),
            mpeg2: None,
        }
    }

    fn mpeg2(data: &[u8], params: &CodecParameters) -> Result<VideoInfo> {
        let p = Mpeg2Picture::read(data);
        let (Some(rate), Some((profile, progressive, full, low_delay))) = (p.sequence, p.extension) else {
            return Err(Error::invalid("mxf: the first picture has no MPEG-2 sequence header"));
        };
        // The picture coding of ST 381-1, by profile and level.
        let coding = match profile {
            0x44 => 0x0303_00,
            0x46 => 0x0503_00,
            0x82 => 0x0403_00,
            0x85 => 0x0203_00,
            _ => 0x0111_00,
        };
        // (all ones: a variable rate that is not given)
        let written = if rate & 0x3ffff == 0x3ffff { 0 } else { rate.saturating_mul(400) };
        Ok(VideoInfo {
            coding: ul(0x060e2b34_04010103_04010202_01000000 | coding),
            interlaced: !progressive,
            profile,
            level: 0,
            format: if full { PixelFormat::Yuv422p } else { PixelFormat::Yuv420p },
            mpeg2: Some(Mpeg2Info {
                bit_rate: u32::try_from(params.bit_rate).ok().filter(|b| *b > 0).unwrap_or(written),
                low_delay,
                upper: p.upper,
            }),
        })
    }
}

/// Index flags of a picture: ffmpeg's values for the three types.
fn picture_flags(data: &[u8], key: bool) -> u8 {
    if key {
        return 0xc4;
    }
    for nal in fffmpeg_core::h26x::annexb_nals(data) {
        if matches!(nal.first().map(|b| b & 0x1f), Some(1 | 5)) {
            let mut r = BitReader::new(&nal[1..nal.len().min(16)]);
            let kind = r.read_ue().and_then(|_| r.read_ue()).unwrap_or(0) % 5;
            return match kind {
                1 => 0x33,
                2 | 4 => 0x44,
                _ => 0x26,
            };
        }
    }
    0x26
}

impl MxfMuxer {
    fn is_mpeg2(&self) -> bool {
        self.tracks.first().is_some_and(|t| t.params.codec_id == CodecId::Mpeg2Video)
    }

    /// How the pictures are wrapped.
    fn wrapping(&self) -> Ul {
        if self.is_mpeg2() {
            MPEG_FRAME_WRAPPED
        } else {
            AVC_FRAME_WRAPPED
        }
    }

    fn containers(&self) -> Vec<Ul> {
        let mut v = vec![self.wrapping()];
        if self.tracks.len() > 1 {
            v.push(WAVE_FRAME_WRAPPED);
            v.push(MULTIPLE_WRAPPINGS);
        }
        v
    }

    /// `kind`: 2 header, 3 body, 4 footer. `closed`: nothing in it will change.
    fn partition(&self, kind: u8, closed: bool, at: u64, sizes: (u64, u64), footer: u64) -> Vec<u8> {
        let mut key = PARTITION;
        key[13] = kind;
        key[14] = if closed { 4 } else { 1 };
        let previous = if kind == 4 { self.body_at() } else { 0 };
        let (index_sid, body_sid) = match kind {
            3 => (0, BODY_SID),
            4 => (if self.units.is_empty() { 0 } else { INDEX_SID }, 0),
            _ => (0, 0),
        };
        let mut v = Vec::new();
        v.extend_from_slice(&[0, 1, 0, 3]);
        v.extend_from_slice(&(GRID as u32).to_be_bytes());
        for n in [at, previous, footer, sizes.0, sizes.1] {
            v.extend_from_slice(&n.to_be_bytes());
        }
        v.extend_from_slice(&index_sid.to_be_bytes());
        v.extend_from_slice(&0u64.to_be_bytes());
        v.extend_from_slice(&body_sid.to_be_bytes());
        v.extend_from_slice(&OP1A);
        v.extend_from_slice(&batch(&self.containers()));
        let mut out = Vec::new();
        put_klv(&mut out, &key, &v);
        let n = out.len() as u64;
        put_fill(&mut out, n);
        out
    }

    /// Where the body partition starts.
    fn body_at(&self) -> u64 {
        self.essence_start.unwrap_or(0).saturating_sub(GRID)
    }

    /// The header partition. Its size does not depend on the arguments.
    fn header(&self, closed: bool, footer: u64) -> Vec<u8> {
        let mut meta = Vec::new();
        let mut primer = (TAGS.len() as u32).to_be_bytes().to_vec();
        primer.extend_from_slice(&18u32.to_be_bytes());
        for (tag, label) in TAGS {
            primer.extend_from_slice(&tag.to_be_bytes());
            primer.extend_from_slice(&ul(*label));
        }
        put_klv(&mut meta, &PRIMER, &primer);
        let n = meta.len() as u64;
        put_fill(&mut meta, n);
        self.metadata(&mut meta, if closed { self.units.len() as i64 } else { -1 });
        let n = meta.len() as u64;
        put_fill(&mut meta, n);
        let mut out = self.partition(2, closed, 0, (meta.len() as u64, 0), footer);
        out.append(&mut meta);
        out
    }

    fn metadata(&self, out: &mut Vec<u8>, duration: i64) {
        let several = self.tracks.len() > 1;
        let mut s = LocalSet::new(set::PREFACE, 0);
        s.put(0x3b02, &self.created);
        s.u16(0x3b05, 0x0103);
        s.u32(0x3b07, 1);
        s.batch(0x3b06, &[uid(set::IDENTIFICATION, 0)]);
        s.put(0x3b03, &uid(set::CONTENT_STORAGE, 0));
        s.put(0x3b09, &OP1A);
        s.batch(0x3b0a, &self.containers());
        s.batch(0x3b0b, &[]);
        s.write(out);

        let mut s = LocalSet::new(set::IDENTIFICATION, 0);
        s.put(0x3c09, &uid(set::IDENTIFICATION, 1));
        s.text(0x3c01, "FFFmpeg");
        s.text(0x3c02, "OP1a Muxer");
        let mut version = [0u8; 10];
        for (v, part) in version.chunks_exact_mut(2).zip(env!("CARGO_PKG_VERSION").split('.')) {
            v.copy_from_slice(&part.parse::<u16>().unwrap_or(0).to_be_bytes());
        }
        s.put(0x3c03, &version);
        s.text(0x3c04, env!("CARGO_PKG_VERSION"));
        s.text(0x3c08, &format!("fffmpeg ({})", std::env::consts::OS));
        s.put(0x3c05, &PRODUCT);
        s.put(0x3c06, &self.created);
        s.put(0x3c07, &version);
        s.write(out);

        let mut s = LocalSet::new(set::CONTENT_STORAGE, 0);
        s.batch(0x1901, &[uid(set::MATERIAL_PACKAGE, 0), uid(set::SOURCE_PACKAGE, 0)]);
        s.batch(0x1902, &[uid(set::ESSENCE_DATA, 0)]);
        s.write(out);

        let source = self.umid_of(1);
        for (package, kind) in [(0, set::MATERIAL_PACKAGE), (1, set::SOURCE_PACKAGE)] {
            // the first track of a package is its timecode
            let count = self.tracks.len() + 1;
            let ids: Vec<usize> = (0..count).map(|i| package * count + i).collect();
            let mut s = LocalSet::new(kind, 0);
            s.put(0x4401, &self.umid_of(package as u8));
            s.put(0x4405, &self.created);
            s.put(0x4404, &self.created);
            s.batch(0x4403, &ids.iter().map(|n| uid(set::TRACK, *n)).collect::<Vec<_>>());
            if package == 1 {
                let kind = if several { set::MULTIPLE } else { self.picture_set() };
                s.put(0x4701, &uid(kind, 0));
            }
            s.write(out);
            if package == 1 {
                self.descriptors(out, duration);
            }
            for (i, n) in ids.iter().enumerate() {
                let track = i.checked_sub(1).map(|i| &self.tracks[i]);
                let (data, component) = match track.map(|t| &t.essence) {
                    None => (DATA_TIMECODE, set::TIMECODE),
                    Some(Essence::Video(_)) => (DATA_PICTURE, set::SOURCE_CLIP),
                    Some(Essence::Audio(..)) => (DATA_SOUND, set::SOURCE_CLIP),
                };
                let mut s = LocalSet::new(set::TRACK, *n);
                s.u32(0x4801, i as u32 + 1);
                s.u32(0x4804, track.filter(|_| package == 1).map_or(0, |t| t.number));
                s.ratio(0x4b01, self.rate);
                s.i64(0x4b02, 0);
                s.put(0x4803, &uid(set::SEQUENCE, *n));
                s.write(out);

                let mut s = LocalSet::new(set::SEQUENCE, *n);
                s.put(0x0201, &data);
                s.i64(0x0202, duration);
                s.batch(0x1001, &[uid(component, *n)]);
                s.write(out);

                let mut s = LocalSet::new(component, *n);
                s.put(0x0201, &data);
                s.i64(0x0202, duration);
                if track.is_none() {
                    s.i64(0x1501, self.timecode.start);
                    s.u16(0x1502, self.timecode.base as u16);
                    s.u8(0x1503, self.timecode.drop.into());
                } else {
                    s.i64(0x1201, 0);
                    // the material package plays the source package, which comes from nowhere
                    s.put(0x1101, &if package == 0 { source } else { [0; 32] });
                    s.u32(0x1102, if package == 0 { i as u32 + 1 } else { 0 });
                }
                s.write(out);
            }
        }

        let mut s = LocalSet::new(set::ESSENCE_DATA, 0);
        s.put(0x2701, &source);
        s.u32(0x3f07, BODY_SID);
        s.u32(0x3f06, INDEX_SID);
        s.write(out);
    }

    fn umid_of(&self, package: u8) -> [u8; 32] {
        let mut v = self.umid;
        v[31] = package;
        v
    }

    /// The kind of set that describes the pictures.
    fn picture_set(&self) -> u8 {
        if self.is_mpeg2() {
            set::MPEG2
        } else {
            set::CDCI
        }
    }

    fn descriptors(&self, out: &mut Vec<u8>, duration: i64) {
        let kind_of = |t: &OutTrack| if t.params.is_video() { self.picture_set() } else { set::AES3 };
        if self.tracks.len() > 1 {
            let mut s = LocalSet::new(set::MULTIPLE, 0);
            s.ratio(0x3001, self.rate);
            s.i64(0x3002, duration);
            s.put(0x3004, &MULTIPLE_WRAPPINGS);
            let all: Vec<Ul> = self.tracks.iter().enumerate().map(|(i, t)| uid(kind_of(t), i)).collect();
            s.batch(0x3f01, &all);
            s.write(out);
        }
        for (i, t) in self.tracks.iter().enumerate() {
            let mut s = LocalSet::new(kind_of(t), i);
            s.u32(0x3006, i as u32 + 2);
            if let Essence::Audio(_, align) = t.essence {
                let rate = Rational::new(t.params.sample_rate.into(), 1);
                s.ratio(0x3001, rate);
                s.put(0x3004, &WAVE_FRAME_WRAPPED);
                s.u8(0x3d02, 1);
                s.ratio(0x3d03, rate);
                s.u32(0x3d07, t.params.channels.into());
                s.u32(0x3d01, align as u32 * 8 / u32::from(t.params.channels.max(1)));
                s.u16(0x3d0a, align as u16);
                s.u32(0x3d09, align as u32 * t.params.sample_rate);
                s.write(out);
                continue;
            }
            let Some(info) = &self.video else { continue };
            self.picture_descriptor(&mut s, &t.params, info);
            if let Some(m) = &info.mpeg2 {
                if info.interlaced {
                    s.u8(0x3212, if m.upper { 1 } else { 2 });
                }
                s.u32(0x8000, m.bit_rate);
                s.u8(0x8007, info.profile);
                s.u8(0x8003, m.low_delay.into());
                s.u8(0x8004, self.all_closed.into());
                s.u16(0x8006, self.longest.0.min(0xffff) as u16);
                s.u16(0x8008, self.longest.1.min(0xffff) as u16);
                s.write(out);
                continue;
            }
            s.batch(0x8100, &[uid(set::AVC, 0)]);
            s.write(out);
            let mut s = LocalSet::new(set::AVC, 0);
            s.u8(0x8200, 0xff);
            s.u8(0x8201, info.profile);
            s.u8(0x8202, info.level);
            s.write(out);
        }
    }

    fn picture_descriptor(&self, s: &mut LocalSet, p: &CodecParameters, info: &VideoInfo) {
        let (w, h) = (p.width as u32, p.height as u32);
        // Interlaced pictures are described by the field.
        let fields = if info.interlaced { 2 } else { 1 };
        s.ratio(0x3001, self.rate);
        s.put(0x3004, &self.wrapping());
        s.u32(0x3203, w.next_multiple_of(16));
        s.u32(0x3202, h.next_multiple_of(16) / fields);
        s.u32(0x3205, w);
        s.u32(0x3204, h / fields);
        s.u32(0x3206, 0);
        s.u32(0x3207, 0);
        s.u32(0x3209, w);
        s.u32(0x3208, h / fields);
        s.u32(0x320a, 0);
        s.u32(0x320b, 0);
        if info.interlaced {
            s.u32(0x3217, 0);
        }
        let d = info.format.desc();
        s.u32(0x3301, d.depth.into());
        s.u32(0x3302, 1 << d.log2_cw);
        s.u32(0x3308, 1 << d.log2_ch);
        // The chroma of H.264 lies at the left unless it says otherwise. ST 377-1 has no value
        // for that of progressive 4:2:0 in MPEG-2; that of 4:2:2 is at the first sample.
        let siting = match (info.mpeg2.is_some(), d.log2_ch, info.interlaced) {
            (true, 0, _) => 0,
            (true, _, false) => 0xff,
            _ => 6,
        };
        s.u8(0x3303, siting);
        s.u16(0x3307, 0);
        let up = d.depth.saturating_sub(8);
        let levels: Option<[u32; 3]> = match p.color.range {
            ColorRange::Unspecified if info.mpeg2.is_none() => None,
            ColorRange::Limited | ColorRange::Unspecified => Some([16 << up, 235 << up, (224 << up) + 1]),
            ColorRange::Full => Some([0, (256 << up) - 1, 256 << up]),
        };
        for (tag, v) in [0x3304, 0x3305, 0x3306].into_iter().zip(levels.into_iter().flatten()) {
            s.u32(tag, v);
        }
        s.u8(0x320c, info.interlaced.into());
        // The first line of the picture in the signal, for both fields.
        let lines: [u32; 2] = match (h, info.interlaced) {
            (576, false) => [46, 0],
            (480, false) => [40, 0],
            (720, false) => [26, 0],
            (1080, false) => [42, 0],
            (576, true) => [23, 336],
            (480, true) => [20, 283],
            (1080, true) => [21, 584],
            _ => [0, 0],
        };
        let mut map = vec![0, 0, 0, 2, 0, 0, 0, 4];
        lines.iter().for_each(|l| map.extend_from_slice(&l.to_be_bytes()));
        s.put(0x320d, &map);
        let sar = if p.sar.num > 0 && p.sar.den > 0 { p.sar } else { Rational::new(1, 1) };
        s.ratio(0x320e, Rational::new(i64::from(w) * sar.num, i64::from(h.max(1)) * sar.den).reduced());
        let equations = match p.color.matrix {
            ColorMatrix::Bt709 => Some(0x060e2b34_04010101_04010101_02020000),
            ColorMatrix::Smpte170m | ColorMatrix::Bt601 => Some(0x060e2b34_04010101_04010101_02010000),
            ColorMatrix::Bt2020 => Some(0x060e2b34_0401010d_04010101_02060000),
            _ => None,
        };
        if let Some(e) = equations {
            s.put(0x321a, &ul(e));
        }
        s.put(0x3201, &info.coding);
    }

    /// Header and body partition, once the first picture has told what it is.
    fn start(&mut self) -> Result<()> {
        let header = self.header(false, 0);
        self.out.write(&header)?;
        let at = self.out.tell();
        self.essence_start = Some(at + GRID);
        let body = self.partition(3, true, at, (0, 0), 0);
        self.out.write(&body)
    }

    /// Bytes of sound that go with edit unit `n`: up to the sample nearest to its end.
    fn sound_size(&self, n: usize, t: &OutTrack) -> usize {
        let Essence::Audio(_, align) = t.essence else { return 0 };
        let r = self.rate;
        let end = |n: usize| {
            let (a, b) = (n as i128 * i128::from(t.params.sample_rate) * i128::from(r.den), i128::from(r.num));
            (2 * a + b) / (2 * b)
        };
        (end(n + 1) - end(n)) as usize * align
    }

    /// Write the edit units that are complete; `all`: with silence for what is missing.
    fn flush_units(&mut self, all: bool) -> Result<()> {
        let mut padded = false;
        while !self.waiting.is_empty() {
            let n = self.units.len();
            let sizes: Vec<usize> = self.tracks.iter().map(|t| self.sound_size(n, t)).collect();
            let ready = self.tracks.iter().zip(&sizes).all(|(t, size)| match &t.essence {
                Essence::Audio(q, _) => q.len() >= *size,
                Essence::Video(_) => true,
            });
            if !ready && !all {
                break;
            }
            // `-t` with a copy cuts by decoding time: as many pictures too many as the first is
            // early. They end with the sound, as in ffmpeg.
            let silent = |(t, size): (&OutTrack, &usize)| matches!(&t.essence, Essence::Audio(q, _) if q.is_empty() && *size > 0);
            if all && !padded && self.tracks.iter().zip(&sizes).any(silent) {
                if self.waiting.len() <= self.ahead.unwrap_or(0) {
                    self.waiting.clear();
                    break;
                }
                padded = true;
            }
            let Some((data, key, pts)) = self.waiting.pop_front() else { break };
            self.write_unit(&data, key, pts, &sizes)?;
        }
        Ok(())
    }

    fn write_unit(&mut self, picture: &[u8], key: bool, pts: i64, sizes: &[usize]) -> Result<()> {
        let n = self.units.len();
        if self.essence_start.is_none() {
            let params = &self.tracks[0].params;
            self.video = Some(match params.codec_id {
                CodecId::Mpeg2Video => VideoInfo::mpeg2(picture, params)?,
                _ => VideoInfo::h264(picture, params),
            });
            self.start()?;
        }
        let mpeg2 = self.is_mpeg2().then(|| Mpeg2Picture::read(picture));
        if key {
            self.key_before = std::mem::replace(&mut self.last_key, n);
            self.key_pts = pts;
        }
        let mut from = self.last_key;
        if let Some(p) = &mpeg2 {
            if key {
                self.closed = p.closed;
                self.all_closed &= p.closed;
            } else if p.kind == 3 && pts < self.key_pts && !self.closed {
                // shown before the key picture: needs the group before as well
                from = self.key_before;
            }
            self.run = if p.kind == 3 { self.run + 1 } else { 0 };
            self.longest.0 = self.longest.0.max(n + 1 - self.last_key);
            self.longest.1 = self.longest.1.max(self.run);
        }
        let distance = n - from;
        let Ok(back) = i8::try_from(-(distance as i64)) else {
            return Err(Error::unsupported(format!(
                "mxf: the index of the file reaches 128 frames back, but the last key frame is {distance} away; \
                 use a smaller GOP (-g)"
            )));
        };
        let start = self.out.tell();
        let mut buf = Vec::with_capacity(1024);
        let mut system = vec![if self.tracks.len() > 1 { 0x5c } else { 0x58 }, rate_code(self.rate).unwrap_or(0), 0];
        system.extend_from_slice(&[0, 0]);
        system.extend_from_slice(&(n as u16).to_be_bytes());
        system.extend_from_slice(&if self.tracks.len() > 1 { MULTIPLE_WRAPPINGS } else { self.wrapping() });
        system.extend_from_slice(&[0; 17]);
        system.push(0x81);
        system.extend_from_slice(&self.timecode.label(n as i64));
        system.extend_from_slice(&[0; 12]);
        put_klv(&mut buf, &SYSTEM_ITEM, &system);
        let mut metadata = vec![0x83, 0, 32];
        metadata.extend_from_slice(&self.umid_of(1));
        put_klv(&mut buf, &PACKAGE_METADATA, &metadata);
        let at = start + buf.len() as u64;
        put_fill(&mut buf, at);
        let mut slice = 0;
        for (t, size) in self.tracks.iter_mut().zip(sizes) {
            let mut k = ESSENCE;
            k[12..].copy_from_slice(&t.number.to_be_bytes());
            match &mut t.essence {
                Essence::Video(_) => put_klv(&mut buf, &k, picture),
                Essence::Audio(q, _) => {
                    if slice == 0 {
                        slice = buf.len() as u32;
                    }
                    let mut data: Vec<u8> = q.drain(..q.len().min(*size)).collect();
                    data.resize(*size, 0);
                    put_klv(&mut buf, &k, &data);
                }
            }
            let at = start + buf.len() as u64;
            put_fill(&mut buf, at);
        }
        self.out.write(&buf)?;
        self.units.push(Unit {
            key: back,
            flags: mpeg2.map_or_else(|| picture_flags(picture, key), |p| p.flags()),
            offset: start - self.essence_start.unwrap_or(start),
            slice,
            pts,
        });
        Ok(())
    }

    /// The index table: `units` in the order of the file.
    fn index(&self) -> Vec<u8> {
        // For a picture in the order of display: how much later it is stored.
        let mut order: Vec<usize> = (0..self.units.len()).collect();
        order.sort_by_key(|i| self.units[*i].pts);
        let mut deltas = vec![(0u8, 0u32), (0, GRID as u32)];
        let mut at = 0;
        for size in self.tracks.iter().skip(1).map(|t| self.sound_size(0, t)) {
            deltas.push((1, at));
            let end = u64::from(at) + 20 + size as u64;
            at = (end + fill_size(end) as u64) as u32;
        }
        let mut out = Vec::new();
        for (n, part) in self.units.chunks(SEGMENT_ENTRIES).enumerate() {
            let first = n * SEGMENT_ENTRIES;
            let mut v = Vec::new();
            let mut put = |tag: u16, value: &[u8]| {
                v.extend_from_slice(&tag.to_be_bytes());
                v.extend_from_slice(&(value.len() as u16).to_be_bytes());
                v.extend_from_slice(value);
            };
            put(0x3c0a, &uid(0xf0, n));
            put(0x3f0b, &ratio(self.rate));
            put(0x3f0c, &(first as i64).to_be_bytes());
            put(0x3f0d, &(part.len() as i64).to_be_bytes());
            put(0x3f05, &0u32.to_be_bytes());
            put(0x3f06, &INDEX_SID.to_be_bytes());
            put(0x3f07, &BODY_SID.to_be_bytes());
            put(0x3f08, &[1]);
            let mut a = (deltas.len() as u32).to_be_bytes().to_vec();
            a.extend_from_slice(&6u32.to_be_bytes());
            for (slice, delta) in &deltas {
                a.extend_from_slice(&[0, *slice]);
                a.extend_from_slice(&delta.to_be_bytes());
            }
            put(0x3f09, &a);
            let mut a = (part.len() as u32).to_be_bytes().to_vec();
            a.extend_from_slice(&15u32.to_be_bytes());
            for (i, u) in part.iter().enumerate() {
                let shown = first + i;
                let later = (order[shown] as i64 - shown as i64).clamp(-128, 127) as i8;
                a.extend_from_slice(&[later as u8, u.key as u8, u.flags]);
                a.extend_from_slice(&u.offset.to_be_bytes());
                a.extend_from_slice(&u.slice.to_be_bytes());
            }
            put(0x3f0a, &a);
            put_klv(&mut out, &INDEX_SEGMENT, &v);
        }
        out
    }
}

impl Muxer for MxfMuxer {
    fn write_header(&mut self, streams: &[Stream], metadata: &Metadata) -> Result<()> {
        if !streams.first().is_some_and(|s| s.params.is_video())
            || streams.iter().filter(|s| s.params.is_video()).count() != 1
        {
            return Err(Error::arg("mxf: there must be exactly one video stream and it must be the first one"));
        }
        let rate = streams[0].params.frame_rate.reduced();
        if rate_code(rate).is_none() {
            return Err(Error::arg(format!("mxf: unsupported frame rate {}/{}", rate.num, rate.den)));
        }
        self.rate = rate;
        let base = (rate.num + rate.den - 1) / rate.den;
        let sounds = streams.iter().filter(|s| s.params.is_audio()).count() as u32;
        if sounds > 127 {
            return Err(Error::unsupported("mxf: more than 127 audio streams"));
        }
        let mut nth = 0;
        for (i, s) in streams.iter().enumerate() {
            let p = &s.params;
            let bytes = match p.codec_id {
                CodecId::H264 | CodecId::Mpeg2Video => {
                    let form = match p.codec_id {
                        CodecId::H264 => Some(ToAnnexB::new(p.codec_id, &p.extradata)?),
                        _ => None,
                    };
                    self.tracks.push(OutTrack {
                        params: p.clone(),
                        number: 0x1501_0500,
                        essence: Essence::Video(form),
                    });
                    continue;
                }
                CodecId::PcmS16le => 2,
                CodecId::PcmS24le => 3,
                other => {
                    return Err(Error::unsupported(format!(
                    "mxf: track {i}: codec {other} is not supported in this container (mpeg2video, h264, pcm_s16le, \
                         pcm_s24le)"
                )))
                }
            };
            if p.sample_rate != 48000 {
                return Err(Error::arg("mxf: only 48khz is implemented"));
            }
            self.tracks.push(OutTrack {
                params: p.clone(),
                number: 0x1600_0300 | sounds << 16 | nth,
                essence: Essence::Audio(VecDeque::new(), bytes * p.channels.max(1) as usize),
            });
            nth += 1;
        }
        let tag = |name: &str| {
            metadata.get_ci(name).or_else(|| streams.iter().find_map(|s| s.metadata.get_ci(name))).map(str::to_string)
        };
        self.timecode = match self.start_label.take().or_else(|| tag("timecode")) {
            None => Timecode { start: 0, base, drop: false },
            Some(t) => Timecode::parse(&t, base)
                .ok_or_else(|| Error::arg(format!("mxf: invalid timecode '{t}' for {base} frames per second")))?,
        };
        self.created = tag("creation_time").and_then(|t| timestamp(&t)).unwrap_or([0; 8]);
        self.umid[..13].copy_from_slice(&[6, 0x0a, 0x2b, 0x34, 1, 1, 1, 5, 1, 1, 0x0d, 0, 0x13]);
        self.umid[16..].copy_from_slice(&unique());
        Ok(())
    }

    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        let Some(t) = self.tracks.get_mut(packet.stream_index) else {
            return Err(Error::invalid("mxf: packet of an unknown stream"));
        };
        match &mut t.essence {
            Essence::Video(form) => {
                let data = match form {
                    Some(form) => form.convert(&packet.data, packet.key)?,
                    None => packet.data.to_vec(),
                };
                let pts = packet.pts_or_dts().map_or(self.waiting.len() as i64, |p| {
                    // (fine enough to tell the pictures apart)
                    rescale(p, packet.time_base, Rational::MICROS)
                });
                self.waiting.push_back((data, packet.key, pts));
                let rate = self.rate;
                self.ahead.get_or_insert_with(|| match (packet.pts, packet.dts) {
                    (Some(p), Some(d)) => rescale(p - d, packet.time_base, rate.inv()).clamp(0, 16) as usize,
                    _ => 0,
                });
            }
            Essence::Audio(q, _) => q.extend(&packet.data),
        }
        self.flush_units(false)
    }

    fn write_trailer(&mut self) -> Result<()> {
        self.flush_units(true)?;
        if self.essence_start.is_none() {
            return Err(Error::invalid("mxf: no pictures were written"));
        }
        let footer = self.out.tell();
        let mut index = self.index();
        let n = index.len() as u64;
        put_fill(&mut index, n);
        let mut out = self.partition(4, true, footer, (0, index.len() as u64), footer);
        out.append(&mut index);
        let mut parts = Vec::new();
        for (sid, at) in [(0, 0), (BODY_SID, self.body_at()), (0, footer)] {
            parts.extend_from_slice(&sid.to_be_bytes());
            parts.extend_from_slice(&at.to_be_bytes());
        }
        parts.extend_from_slice(&(parts.len() as u32 + 24).to_be_bytes());
        put_klv(&mut out, &RANDOM_INDEX, &parts);
        self.out.write(&out)?;
        if self.out.is_seekable() {
            let header = self.header(true, footer);
            self.out.seek(0)?;
            self.out.write(&header)?;
            self.out.seek_end()?;
        }
        Ok(())
    }

    fn time_base(&self, stream: usize) -> Option<Rational> {
        self.tracks.get(stream).map(|t| match t.essence {
            Essence::Video(_) => self.rate.inv(),
            Essence::Audio(..) => Rational::new(1, i64::from(t.params.sample_rate)),
        })
    }
}

// ---------------------------------------------------------------------------------
// Reading
// ---------------------------------------------------------------------------------

/// The key of a header partition without its status.
const HEADER_START: [u8; 14] = {
    let (p, mut k, mut i) = (PARTITION, [0; 14], 0);
    while i < 13 {
        k[i] = p[i];
        i += 1;
    }
    k[13] = 2;
    k
};
/// What may come before the first partition.
const RUN_IN: usize = 65536;
/// Sets, index segments and the like are read whole up to this size.
const MAX_SET: u64 = 64 << 20;
const MAX_PARTITIONS: usize = 100_000;

fn find_header(d: &[u8]) -> Option<usize> {
    d.windows(14).take(RUN_IN + 1).position(|w| w == HEADER_START)
}

pub fn probe(p: &ProbeData) -> u32 {
    if find_header(p.buf).is_some() {
        100
    } else {
        0
    }
}

fn be(d: &[u8], at: usize, n: usize) -> u64 {
    d.get(at..at + n).map_or(0, |s| s.iter().fold(0, |a, b| a << 8 | u64::from(*b)))
}

struct Klv {
    key: Ul,
    len: u64,
    /// Where the key starts.
    at: u64,
}

fn read_klv(input: &mut Input) -> Result<Klv> {
    let at = input.tell();
    let mut key = [0; 16];
    if input.peek(1)?.is_empty() {
        return Err(Error::Eof);
    }
    input.read_exact(&mut key).map_err(|_| Error::Eof)?;
    if key[..4] != PARTITION[..4] {
        return Err(Error::invalid(format!("mxf: no KLV packet at byte {at}")));
    }
    let first = input.read_u8()?;
    let len = match first {
        0..=0x7f => u64::from(first),
        0x81..=0x88 => {
            let v = input.read_vec(usize::from(first & 0x7f))?;
            be(&v, 0, v.len())
        }
        _ => return Err(Error::invalid(format!("mxf: bad length at byte {at}"))),
    };
    Ok(Klv { key, len, at })
}

fn is_essence(key: &Ul) -> bool {
    // (byte 7 is the version of the registry)
    key[4..7] == ESSENCE[4..7] && key[8..12] == ESSENCE[8..12]
}

fn is_system(key: &Ul) -> bool {
    key[4] == 2 && key[8..12] == SYSTEM_ITEM[8..12]
}

/// The items of a local set, by tag.
#[derive(Default, Clone)]
struct Set {
    kind: u8,
    items: HashMap<u16, Vec<u8>>,
}

impl Set {
    fn parse(kind: u8, d: &[u8]) -> Set {
        let mut items = HashMap::new();
        let mut p = 0;
        while p + 4 <= d.len() {
            let n = be(d, p + 2, 2) as usize;
            let Some(v) = d.get(p + 4..p + 4 + n) else { break };
            items.insert(be(d, p, 2) as u16, v.to_vec());
            p += 4 + n;
        }
        Set { kind, items }
    }
    fn bytes(&self, tag: u16) -> &[u8] {
        self.items.get(&tag).map_or(&[], |v| v)
    }
    fn num(&self, tag: u16) -> Option<u64> {
        self.items.get(&tag).filter(|v| (1..=8).contains(&v.len())).map(|v| be(v, 0, v.len()))
    }
    fn ratio(&self, tag: u16) -> Option<Rational> {
        let v = self.items.get(&tag).filter(|v| v.len() == 8)?;
        let r = Rational::new(be(v, 0, 4).into_signed(), be(v, 4, 4).into_signed());
        (r.num > 0 && r.den > 0).then_some(r)
    }
    fn uid(&self, tag: u16) -> Option<Ul> {
        self.bytes(tag).try_into().ok()
    }
    fn batch(&self, tag: u16) -> Vec<Ul> {
        let v = self.bytes(tag);
        if be(v, 4, 4) != 16 {
            return Vec::new();
        }
        v[8..].as_chunks::<16>().0.iter().take(be(v, 0, 4) as usize).copied().collect()
    }
    fn text(&self, tag: u16) -> String {
        let v: Vec<u16> =
            self.bytes(tag).as_chunks::<2>().0.iter().map(|c| u16::from_be_bytes(*c)).take_while(|c| *c != 0).collect();
        String::from_utf16_lossy(&v)
    }
}

trait IntoSigned {
    fn into_signed(self) -> i64;
}
impl IntoSigned for u64 {
    fn into_signed(self) -> i64 {
        i64::from(self as u32 as i32)
    }
}

#[derive(Clone, Copy)]
struct Part {
    body_sid: u32,
    /// Offset of the first essence byte within the essence container.
    body_offset: u64,
    /// The same in the file.
    essence: u64,
}

#[derive(Clone, Copy, Default)]
struct Entry {
    temporal: i8,
    key: i8,
    offset: u64,
}

/// Everything but the essence.
#[derive(Default)]
struct Structure {
    sets: HashMap<Ul, Set>,
    /// In the order of the file.
    order: Vec<Ul>,
    parts: Vec<Part>,
    /// Index of the essence container, by edit unit.
    index: HashMap<i64, Entry>,
    /// Edit units of a constant size.
    unit_size: u64,
}

impl Structure {
    fn index_segment(&mut self, d: &[u8]) {
        let s = Set::parse(0, d);
        let start = s.num(0x3f0c).unwrap_or(0) as i64;
        self.unit_size = self.unit_size.max(s.num(0x3f05).unwrap_or(0));
        let v = s.bytes(0x3f0a);
        let size = be(v, 4, 4) as usize;
        if size < 11 || v.len() < 8 {
            return;
        }
        for (i, e) in v[8..].chunks_exact(size).take(be(v, 0, 4) as usize).enumerate() {
            let entry = Entry { temporal: e[0] as i8, key: e[1] as i8, offset: be(e, 3, 8) };
            self.index.insert(start.saturating_add(i as i64), entry);
        }
    }

    /// Read a partition from its key up to its essence, which is not touched, or the next
    /// partition. Returns the pack.
    fn partition(&mut self, input: &mut Input, run_in: u64) -> Result<Vec<u8>> {
        let klv = read_klv(input)?;
        if klv.key[..13] != PARTITION[..13] || !(2..=4).contains(&klv.key[13]) || !(80..=1 << 20).contains(&klv.len) {
            return Err(Error::invalid(format!("mxf: no partition at byte {}", klv.at)));
        }
        let pack = input.read_vec(klv.len as usize)?;
        // (`peek` may give less than was asked for only at the end)
        while let Ok(head) = input.peek(16) {
            let Ok(key) = <Ul>::try_from(head) else { break };
            let partition = key[..13] == PARTITION[..13];
            if is_essence(&key) || is_system(&key) || partition && matches!(key[13], 2..=4 | 0x11) {
                break;
            }
            let klv = match read_klv(input) {
                Ok(k) => k,
                Err(Error::Eof) => break,
                Err(e) => return Err(e),
            };
            if klv.len > MAX_SET {
                input.skip(klv.len)?;
            } else if klv.key[..14] == LOCAL_SET[..14] {
                let set = Set::parse(klv.key[14], &input.read_vec(klv.len as usize)?);
                if let Some(id) = set.uid(0x3c0a) {
                    if self.sets.insert(id, set).is_none() {
                        self.order.push(id);
                    }
                }
            } else if klv.key[..15] == INDEX_SEGMENT[..15] {
                let d = input.read_vec(klv.len as usize)?;
                self.index_segment(&d);
            } else {
                input.skip(klv.len)?;
            }
        }
        let body_sid = be(&pack, 60, 4) as u32;
        if body_sid != 0 {
            let part = Part { body_sid, body_offset: be(&pack, 52, 8), essence: input.tell() - run_in };
            if !self.parts.iter().any(|p| p.essence == part.essence) {
                self.parts.push(part);
            }
        }
        Ok(pack)
    }

    fn all(&self, kind: u8) -> impl Iterator<Item = &Set> {
        self.order.iter().filter_map(|id| self.sets.get(id)).filter(move |s| s.kind == kind)
    }

    fn children(&self, s: &Set, tag: u16) -> Vec<&Set> {
        s.batch(tag).iter().filter_map(|id| self.sets.get(id)).collect()
    }

    /// The clips and timecodes of a track.
    fn components(&self, track: &Set) -> Vec<&Set> {
        let sequence = track.uid(0x4803).and_then(|id| self.sets.get(&id));
        match sequence {
            Some(s) if s.kind == set::SEQUENCE => self.children(s, 0x1001),
            Some(s) => vec![s],
            None => Vec::new(),
        }
    }

    fn timecode(&self, package: &Set) -> Option<Timecode> {
        let tracks = self.children(package, 0x4403);
        let c = tracks.iter().flat_map(|t| self.components(t)).find(|c| c.kind == set::TIMECODE)?;
        let base = c.num(0x1502).filter(|b| (1..=1000).contains(b))? as i64;
        Some(Timecode { start: c.num(0x1501)?.min(1 << 40) as i64, base, drop: c.num(0x1503) == Some(1) && base >= 30 })
    }
}

fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// `adab4424-2f25-4dc7-92ff-000c00000000`
fn uuid(d: &[u8]) -> String {
    let h = hex(d);
    match h.len() {
        32 => format!("{}-{}-{}-{}-{}", &h[..8], &h[8..12], &h[12..16], &h[16..20], &h[20..]),
        _ => h,
    }
}

fn product_version(d: &[u8]) -> String {
    d.as_chunks::<2>().0.iter().map(|v| u16::from_be_bytes(*v).to_string()).collect::<Vec<_>>().join(".")
}

fn date(d: &[u8]) -> Option<String> {
    if d.len() != 8 || d.iter().all(|b| *b == 0) {
        return None;
    }
    Some(format!(
        "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}.{:06}Z",
        be(d, 0, 2),
        d[2],
        d[3],
        d[4],
        d[5],
        d[6],
        u32::from(d[7]) * 4000
    ))
}

struct InTrack {
    number: u32,
    stream: usize,
    /// Frames per second for a picture, samples for sound.
    codec: CodecId,
    align: usize,
    /// Position in the stream: edit units or samples.
    at: i64,
}

struct MxfDemuxer {
    input: Input,
    run_in: u64,
    structure: Structure,
    streams: Vec<Stream>,
    metadata: Metadata,
    tracks: Vec<InTrack>,
    ready: VecDeque<Packet>,
    /// Packets in the order of the file; `None` is a picture whose time is not known yet.
    waiting: VecDeque<Option<Packet>>,
    /// Finds the order of display where the index does not tell.
    order: Option<PtsGenerator>,
    /// Edit unit in the file → its place in the order of display.
    shown: Vec<i64>,
    /// Frames the decoder runs ahead of the display.
    delay: i64,
    /// The rest of a clip of sound: track, bytes.
    clip: Option<(usize, u64)>,
    ended: bool,
}

/// What the label of the picture coding (or else of the container) says.
fn picture_codec(coding: &[u8], container: &[u8]) -> CodecId {
    let known = |d: &[u8], start: &[u8]| d.len() == 16 && d[..4] == PARTITION[..4] && d[8..].starts_with(start);
    for (start, codec) in [
        (&[4, 1, 2, 2, 1, 0x20][..], CodecId::Mpeg4),
        (&[4, 1, 2, 2, 1, 0x30], CodecId::H264),
        (&[4, 1, 2, 2, 1, 0x31], CodecId::H264),
        (&[4, 1, 2, 2, 1, 0x32], CodecId::H264),
        (&[4, 1, 2, 2, 1, 0x40], CodecId::Hevc),
        (&[4, 1, 2, 2, 1], CodecId::Mpeg2Video),
        (&[4, 1, 2, 2, 2], CodecId::DvVideo),
        (&[4, 1, 2, 2, 3, 6], CodecId::ProRes),
        (&[4, 1, 2, 2, 0x71], CodecId::DnxHd),
    ] {
        if known(coding, start) {
            return codec;
        }
    }
    for (kind, codec) in [
        (0x01, CodecId::Mpeg2Video),
        (0x02, CodecId::DvVideo),
        (0x04, CodecId::Mpeg2Video),
        (0x10, CodecId::H264),
        (0x11, CodecId::DnxHd),
        (0x1c, CodecId::ProRes),
    ] {
        if known(container, &[0x0d, 1, 3, 1, 2, kind]) {
            return codec;
        }
    }
    CodecId::Unknown
}

fn picture_params(d: &Set, rate: Rational) -> CodecParameters {
    let mut p = CodecParameters::new(picture_codec(d.bytes(0x3201), d.bytes(0x3004)));
    p.media_type = MediaType::Video;
    if let (CodecId::ProRes, Some(n @ 1..=6)) = (p.codec_id, d.bytes(0x3201).get(14)) {
        // the label counts the profiles
        let tags = [b"apco", b"apcs", b"apcn", b"apch", b"ap4h", b"ap4x"];
        p.codec_tag = fffmpeg_core::fourcc(tags[usize::from(*n) - 1]);
    }
    let size =
        |tags: [u16; 3]| tags.iter().find_map(|t| d.num(*t).filter(|v| *v > 0)).unwrap_or(0).min(1 << 16) as usize;
    p.width = size([0x3209, 0x3205, 0x3203]);
    p.height = size([0x3208, 0x3204, 0x3202]);
    if d.num(0x320c) == Some(1) {
        // separate fields
        p.height *= 2;
    }
    p.frame_rate = rate;
    if let (Some(dar), true) = (d.ratio(0x320e), p.width > 0 && p.height > 0) {
        p.sar = Rational::new(dar.num * p.height as i64, dar.den * p.width as i64).reduced();
    }
    p.color.range = match (d.num(0x3304), d.num(0x3301).filter(|d| (8..=16).contains(d))) {
        (Some(0), Some(_)) => ColorRange::Full,
        (Some(black), Some(depth)) if black == 16 << (depth - 8) => ColorRange::Limited,
        _ => p.color.range,
    };
    let equations = d.bytes(0x321a);
    if equations.len() == 16 && equations[8..13] == [4, 1, 1, 1, 2] {
        p.color.matrix = match equations[13] {
            1 => ColorMatrix::Bt601,
            2 => ColorMatrix::Bt709,
            6 => ColorMatrix::Bt2020,
            _ => p.color.matrix,
        };
    }
    p
}

fn sound_params(d: &Set) -> CodecParameters {
    let bits = d.num(0x3d01).unwrap_or(16);
    let coding = d.bytes(0x3d06);
    let codec = match bits {
        // A-law has a label of its own
        _ if coding.len() == 16 && coding[8..15] == [4, 2, 2, 2, 3, 1, 1] => CodecId::PcmAlaw,
        8 => CodecId::PcmU8,
        16 => CodecId::PcmS16le,
        24 => CodecId::PcmS24le,
        32 => CodecId::PcmS32le,
        _ => CodecId::Unknown,
    };
    let mut p = CodecParameters::new(codec);
    p.media_type = MediaType::Audio;
    p.channels = d.num(0x3d07).unwrap_or(1).min(256) as u16;
    p.sample_rate = d.ratio(0x3d03).or(d.ratio(0x3001)).map_or(48000, |r| (r.num / r.den).clamp(1, 1 << 24) as u32);
    p.bits_per_sample = bits.min(64) as u32;
    p.block_align = p.bits_per_sample / 8 * u32::from(p.channels);
    p.bit_rate = u64::from(p.block_align) * 8 * u64::from(p.sample_rate);
    p.sample_fmt = match codec {
        CodecId::PcmU8 => Some(SampleFormat::U8),
        CodecId::PcmS24le | CodecId::PcmS32le => Some(SampleFormat::S32),
        CodecId::Unknown => None,
        _ => Some(SampleFormat::S16),
    };
    p
}

pub fn open(mut input: Input, _opts: &Options) -> Result<Box<dyn Demuxer>> {
    let run_in = find_header(input.peek(RUN_IN + 16)?).ok_or_else(|| Error::invalid("mxf: no header partition"))?;
    input.skip(run_in as u64)?;
    let run_in = input.tell();
    let mut s = Structure::default();
    let pack = s.partition(&mut input, run_in)?;
    if input.is_seekable() {
        let back = input.tell();
        read_ahead(&mut input, &mut s, run_in, be(&pack, 24, 8));
        input.seek(back)?;
    }
    let mut d = MxfDemuxer {
        input,
        run_in,
        structure: s,
        streams: Vec::new(),
        metadata: Metadata::new(),
        tracks: Vec::new(),
        ready: VecDeque::new(),
        waiting: VecDeque::new(),
        order: None,
        shown: Vec::new(),
        delay: 0,
        clip: None,
        ended: false,
    };
    d.find_streams()?;
    d.find_tags();
    d.find_order()?;
    Ok(Box::new(d))
}

/// Collect the partitions behind the first: they may hold newer metadata and the index.
/// Damage there is no reason not to play the file.
fn read_ahead(input: &mut Input, s: &mut Structure, run_in: u64, footer: u64) {
    let mut at: Vec<u64> = Vec::new();
    let size = input.size().unwrap_or(0);
    let mut list = || -> Result<()> {
        if size < run_in + 32 {
            return Ok(());
        }
        input.seek(size - 4)?;
        let n = u64::from(input.read_u32be()?);
        if n < 20 || n > size - run_in {
            return Ok(());
        }
        input.seek(size - n)?;
        let klv = read_klv(input)?;
        if klv.key[..14] == RANDOM_INDEX[..14] && klv.len >= 4 && klv.len / 12 <= MAX_PARTITIONS as u64 {
            let v = input.read_vec(klv.len as usize - 4)?;
            at.extend(v.as_chunks::<12>().0.iter().map(|e| be(e, 4, 8)));
        }
        Ok(())
    };
    let _ = list();
    if at.is_empty() && footer > 0 {
        at.push(footer);
    }
    at.retain(|p| *p > 0);
    for p in at {
        let Some(p) = p.checked_add(run_in).filter(|p| *p < size) else { continue };
        if input.seek(p).and_then(|_| s.partition(input, run_in)).is_err() {
            break;
        }
    }
    s.parts.sort_by_key(|p| p.essence);
}

impl MxfDemuxer {
    fn find_streams(&mut self) -> Result<()> {
        let s = &self.structure;
        let sources: Vec<&Set> = s.all(set::SOURCE_PACKAGE).collect();
        // The tracks in the order in which the material package plays them.
        let mut wanted: Vec<(&Set, &Set)> = Vec::new();
        for material in s.all(set::MATERIAL_PACKAGE) {
            for track in s.children(material, 0x4403) {
                for clip in s.components(track).into_iter().filter(|c| c.kind == set::SOURCE_CLIP) {
                    let Some(p) = sources.iter().find(|p| p.bytes(0x4401) == clip.bytes(0x1101)) else { continue };
                    let id = clip.num(0x1102);
                    let Some(t) = s.children(p, 0x4403).into_iter().find(|t| t.num(0x4801) == id) else { continue };
                    if !wanted.iter().any(|w| std::ptr::eq(w.1, t)) {
                        wanted.push((p, t));
                    }
                    break;
                }
            }
        }
        if wanted.is_empty() {
            wanted = sources.iter().flat_map(|p| s.children(p, 0x4403).into_iter().map(|t| (*p, t))).collect();
        }
        for (package, track) in wanted {
            let number = track.num(0x4804).unwrap_or(0) as u32;
            let descriptor = package.uid(0x4701).and_then(|id| s.sets.get(&id));
            let Some(mut d) = descriptor.filter(|_| number != 0) else { continue };
            if d.kind == set::MULTIPLE {
                let id = track.num(0x4801);
                let Some(own) = s.children(d, 0x3f01).into_iter().find(|d| d.num(0x3006) == id) else { continue };
                d = own;
            }
            let rate = track.ratio(0x4b01).unwrap_or(Rational::new(25, 1));
            let units = track.uid(0x4803).and_then(|id| s.sets.get(&id)).and_then(|s| s.num(0x0202));
            let units = units.map(|v| v as i64).filter(|v| (0..1 << 40).contains(v));
            // (a file written to a pipe tells only in its index)
            let units = units.or(s.index.keys().max().map(|n| n + 1));
            let sound = d.items.contains_key(&0x3d07) || d.items.contains_key(&0x3d03);
            let (params, tb) = if sound {
                let p = sound_params(d);
                let rate = i64::from(p.sample_rate);
                (p, Rational::new(1, rate))
            } else if d.items.contains_key(&0x3203) || d.items.contains_key(&0x3201) {
                (picture_params(d, rate), rate.inv())
            } else {
                continue;
            };
            let mut st = Stream::new(self.streams.len(), params, tb);
            st.id = u64::from(number);
            st.start_time = Some(0);
            st.duration = units.map(|n| rescale(n, rate.inv(), tb));
            st.metadata.set("file_package_umid", format!("0x{}", hex(package.bytes(0x4401)).to_uppercase()));
            self.tracks.push(InTrack {
                number,
                stream: st.index,
                codec: st.params.codec_id,
                align: st.params.block_align.max(1) as usize,
                at: 0,
            });
            self.streams.push(st);
        }
        if self.streams.is_empty() {
            return Err(Error::invalid("mxf: no essence tracks"));
        }
        Ok(())
    }

    fn find_tags(&mut self) {
        let s = &self.structure;
        let m = &mut self.metadata;
        if let Some(op) = s.all(set::PREFACE).find_map(|p| p.uid(0x3b09)) {
            let h = hex(&op);
            m.set("operational_pattern_ul", format!("{}.{}.{}.{}", &h[..8], &h[8..16], &h[16..24], &h[24..]));
        }
        if let Some(i) = s.all(set::IDENTIFICATION).last() {
            for (tag, name) in [
                (0x3c0a, "uid"),
                (0x3c09, "generation_uid"),
                (0x3c01, "company_name"),
                (0x3c02, "product_name"),
                (0x3c03, "product_version_num"),
                (0x3c04, "product_version"),
                (0x3c08, "application_platform"),
                (0x3c05, "product_uid"),
                (0x3c06, "modification_date"),
                (0x3c07, "toolkit_version_num"),
            ] {
                let v = i.bytes(tag);
                let text = match tag {
                    0x3c0a | 0x3c09 | 0x3c05 => uuid(v),
                    0x3c03 | 0x3c07 => product_version(v),
                    0x3c06 => date(v).unwrap_or_default(),
                    _ => i.text(tag),
                };
                if !text.is_empty() {
                    m.set(name, text);
                }
            }
        }
        if let Some(p) = s.all(set::MATERIAL_PACKAGE).next() {
            m.set("material_package_umid", format!("0x{}", hex(p.bytes(0x4401)).to_uppercase()));
            let name = p.text(0x4402);
            if !name.is_empty() {
                m.set("material_package_name", name);
            }
            if let Some(t) = s.timecode(p) {
                m.set("timecode", t.text());
            }
        }
    }

    fn video(&self) -> Option<&InTrack> {
        self.tracks.iter().find(|t| self.streams[t.stream].params.is_video())
    }

    /// Find out in which order the pictures are shown, and what the stream headers say.
    fn find_order(&mut self) -> Result<()> {
        let Some((codec, stream)) = self.video().map(|t| (t.codec, t.stream)) else { return Ok(()) };
        let index = &self.structure.index;
        if index.values().any(|e| e.temporal != 0) {
            let n = index.len() as i64;
            let mut shown = vec![-1; index.len()];
            for d in 0..n {
                let to = index.get(&d).map_or(-1, |e| d + i64::from(e.temporal));
                if let Some(s) = usize::try_from(to).ok().and_then(|t| shown.get_mut(t)) {
                    *s = d;
                }
            }
            if shown.iter().all(|s| *s >= 0) {
                self.delay = shown.iter().zip(0..).map(|(d, c)| c - d).max().unwrap_or(0);
                self.shown = shown;
            }
        }
        // The generator also knows how to read the stream headers.
        self.order = PtsGenerator::new(codec);
        if self.order.is_none() {
            return Ok(());
        }
        let first = loop {
            match self.next_packet() {
                Ok(p) => {
                    let video = p.stream_index == stream;
                    self.ready.push_back(p);
                    if video {
                        break self.ready.len() - 1;
                    }
                }
                Err(Error::Eof) => return Ok(()),
                Err(e) => return Err(e),
            }
        };
        if self.shown.is_empty() {
            let shift = self.ready[first].pts.unwrap_or(0);
            self.delay = shift;
            for p in self.ready.iter_mut().filter(|p| p.stream_index == stream) {
                p.pts = p.pts.map(|t| t - shift);
                p.dts = p.dts.map(|t| t - shift);
            }
        }
        if let Some(i) = self.order.as_ref().and_then(|o| o.info()) {
            let p = &mut self.streams[stream].params;
            p.width = i.width;
            p.height = i.height;
            p.pix_fmt = i.pix_fmt.or(p.pix_fmt);
            p.profile = i.profile;
            p.level = i.level;
            p.extradata.clone_from(&i.extradata);
            if i.sar.0 > 0 && i.sar.1 > 0 {
                p.sar = Rational::new(i64::from(i.sar.0), i64::from(i.sar.1));
            }
        }
        Ok(())
    }

    /// The next packet in the order of the file with final timestamps.
    fn next_packet(&mut self) -> Result<Packet> {
        loop {
            if let Some(p) = self.order.as_mut().and_then(PtsGenerator::pop) {
                let p = self.place(p);
                match self.waiting.iter_mut().find(|w| w.is_none()) {
                    Some(w) => *w = Some(p),
                    None => self.waiting.push_back(Some(p)),
                }
                continue;
            }
            // (at the end nothing more is known of a picture that is still missing)
            while self.ended && matches!(self.waiting.front(), Some(None)) {
                self.waiting.pop_front();
            }
            if let Some(p) = self.waiting.front_mut().and_then(Option::take) {
                self.waiting.pop_front();
                return Ok(p);
            }
            if self.ended {
                return Err(Error::Eof);
            }
            match self.read_element() {
                Ok(Some(p)) if self.streams[p.stream_index].params.is_video() && self.order.is_some() => {
                    if let Some(o) = &mut self.order {
                        o.push(p);
                        self.waiting.push_back(None);
                    }
                }
                Ok(Some(p)) if self.streams[p.stream_index].params.is_video() => return Ok(self.place(p)),
                Ok(Some(p)) if self.waiting.is_empty() => return Ok(p),
                Ok(Some(p)) => self.waiting.push_back(Some(p)),
                Ok(None) => {}
                Err(Error::Eof) => {
                    self.ended = true;
                    if let Some(o) = &mut self.order {
                        o.flush();
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// Final timestamps of a picture whose decoding time is its edit unit: the order of the
    /// index goes before that of the bitstream.
    fn place(&self, mut p: Packet) -> Packet {
        let place = p.dts.and_then(|unit| self.shown.get(usize::try_from(unit).ok()?));
        p.pts = place.copied().or(p.pts.map(|t| t - self.delay));
        p.dts = p.dts.map(|t| t - self.delay);
        p
    }

    /// Read one KLV packet of the essence.
    fn read_element(&mut self) -> Result<Option<Packet>> {
        if let Some((track, left)) = self.clip.take() {
            // sound in one piece: cut it like ffmpeg, into the samples of one picture at 25 fps
            let t = &self.tracks[track];
            let rate = i64::from(self.streams[t.stream].params.sample_rate);
            let n = left.min((rate / 25).max(1) as u64 * t.align as u64);
            if left > n {
                self.clip = Some((track, left - n));
            }
            let at = self.input.tell();
            return self.packet(track, n, at).map(Some);
        }
        let klv = read_klv(&mut self.input)?;
        let number = be(&klv.key, 12, 4) as u32;
        let track = self.tracks.iter().position(|t| is_essence(&klv.key) && t.number == number);
        let Some(track) = track else {
            self.input.skip(klv.len)?;
            return Ok(None);
        };
        let t = &self.tracks[track];
        let p = &self.streams[t.stream].params;
        if p.is_audio() && klv.len > u64::from(p.sample_rate) * t.align as u64 {
            self.clip = Some((track, klv.len));
            return Ok(None);
        }
        self.packet(track, klv.len, klv.at).map(Some)
    }

    fn packet(&mut self, track: usize, len: u64, at: u64) -> Result<Packet> {
        let len = usize::try_from(len).map_err(|_| Error::invalid("mxf: element too large"))?;
        let mut data = self.input.read_up_to(len)?;
        if data.is_empty() && len > 0 {
            return Err(Error::Eof);
        }
        let t = &mut self.tracks[track];
        let st = &self.streams[t.stream];
        let video = st.params.is_video();
        let units = if video {
            1
        } else {
            data.truncate(data.len() / t.align * t.align);
            (data.len() / t.align) as i64
        };
        let dts = t.at;
        t.at += units;
        Ok(Packet {
            stream_index: t.stream,
            data,
            pts: Some(dts),
            dts: Some(dts),
            duration: units,
            time_base: st.time_base,
            key: true,
            pos: Some(at),
            ..Default::default()
        })
    }

    /// File position of edit unit `n`.
    fn position(&self, n: i64) -> Option<u64> {
        let s = &self.structure;
        let offset = match s.index.get(&n) {
            Some(e) => e.offset,
            None if s.unit_size > 0 => s.unit_size.checked_mul(n as u64)?,
            None => return None,
        };
        let sid = s.parts.first()?.body_sid;
        let part = s.parts.iter().rfind(|p| p.body_sid == sid && p.body_offset <= offset)?;
        Some(part.essence + (offset - part.body_offset) + self.run_in)
    }
}

impl Demuxer for MxfDemuxer {
    fn streams(&self) -> &[Stream] {
        &self.streams
    }
    fn metadata(&self) -> &Metadata {
        &self.metadata
    }
    fn read_packet(&mut self) -> Result<Packet> {
        match self.ready.pop_front() {
            Some(p) => Ok(p),
            None => self.next_packet(),
        }
    }
    fn seek(&mut self, ts_us: i64) -> Result<()> {
        let rate = match self.video() {
            Some(t) => self.streams[t.stream].params.frame_rate,
            None => return Err(Error::unsupported("mxf: seeking needs a picture track")),
        };
        let last = self.structure.index.keys().max().copied().unwrap_or(i64::MAX);
        let shown = rescale(ts_us.max(0), Rational::MICROS, rate.inv()).min(last);
        // From the order of display to that of the file, and back to the key frame.
        let entry = |n: i64| self.structure.index.get(&n).copied().unwrap_or_default();
        let stored = shown + i64::from(entry(shown).temporal);
        let mut unit = (stored + i64::from(entry(stored).key)).max(0);
        if self.shown.is_empty() {
            // which picture is shown then is not known; the one stored there is not later
            unit = (shown + i64::from(entry(shown).key)).max(0);
        }
        let at = self.position(unit).ok_or_else(|| Error::unsupported("mxf: no index to seek with"))?;
        self.input.seek(at)?;
        self.ready.clear();
        self.waiting.clear();
        self.clip = None;
        self.ended = false;
        if let Some(o) = &mut self.order {
            o.reset();
        }
        for t in &mut self.tracks {
            let p = &self.streams[t.stream].params;
            t.at = if p.is_video() {
                unit
            } else {
                let (a, b) =
                    (i128::from(unit) * i128::from(p.sample_rate) * i128::from(rate.den), i128::from(rate.num));
                ((2 * a + b) / (2 * b)) as i64
            };
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::SharedBuf;

    fn picture(kind: u8, n: u8) -> Vec<u8> {
        // SPS and PPS of x264 (320x240, High), then a slice of the type wanted
        let mut d = Vec::new();
        if kind == 7 {
            d.extend_from_slice(&[
                0, 0, 0, 1, 0x67, 0x64, 0x00, 0x0d, 0xac, 0xd9, 0x41, 0x41, 0xfb, 0x01, 0x10, 0x00, 0x00, 0x03, 0x00,
                0x10, 0x00, 0x00, 0x03, 0x03, 0x20, 0xf1, 0x42, 0x99, 0x60, 0, 0, 0, 1, 0x68, 0xeb, 0xe3, 0xcb, 0x22,
                0xc0,
            ]);
            d.extend_from_slice(&[0, 0, 1, 0x65, 0x88, 0x84, n]);
        } else {
            d.extend_from_slice(&[0, 0, 0, 1, 0x41, 0x9a, 0x24, n]);
        }
        d
    }

    fn file(frames: usize, rate: Rational, timecode: Option<&str>) -> Vec<u8> {
        let out = SharedBuf::default();
        let mut m = create(out.output(), &Options::new()).unwrap();
        let mut v = CodecParameters::video(CodecId::H264, 320, 240, PixelFormat::Yuv420p);
        v.frame_rate = rate;
        let mut a = CodecParameters::new(CodecId::PcmS16le);
        a.sample_rate = 48000;
        a.channels = 2;
        let streams = [Stream::new(0, v, rate.inv()), Stream::new(1, a, Rational::new(1, 48000))];
        let mut meta = Metadata::new();
        if let Some(t) = timecode {
            meta.set("timecode", t);
        }
        m.write_header(&streams, &meta).unwrap();
        for n in 0..frames {
            let key = n % 5 == 0;
            m.write_packet(&Packet {
                data: picture(if key { 7 } else { 1 }, n as u8),
                pts: Some(n as i64),
                dts: Some(n as i64),
                key,
                time_base: rate.inv(),
                duration: 1,
                ..Default::default()
            })
            .unwrap();
        }
        let sound: Vec<u8> = (0..frames * 1000 * 4).map(|i| (i / 7) as u8).collect();
        for (n, d) in sound.chunks(4096).enumerate() {
            m.write_packet(&Packet {
                stream_index: 1,
                data: d.to_vec(),
                pts: Some(n as i64 * 1024),
                dts: Some(n as i64 * 1024),
                key: true,
                time_base: Rational::new(1, 48000),
                duration: 1024,
                ..Default::default()
            })
            .unwrap();
        }
        m.write_trailer().unwrap();
        out.take()
    }

    fn packets(d: &mut dyn Demuxer) -> Vec<Packet> {
        std::iter::from_fn(|| d.read_packet().ok()).collect()
    }

    #[test]
    fn round_trip() {
        let rate = Rational::new(30000, 1001);
        let bytes = file(12, rate, Some("01:00:00;02"));
        assert_eq!(probe(&ProbeData { buf: &bytes[..2000], filename: "" }), 100);
        let mut d = open(Input::from_memory(bytes, "a.mxf"), &Options::new()).unwrap();
        let s = d.streams();
        assert_eq!((s.len(), s[0].params.codec_id, s[1].params.codec_id), (2, CodecId::H264, CodecId::PcmS16le));
        assert_eq!((s[0].params.width, s[0].params.height, s[0].params.frame_rate), (320, 240, rate));
        assert_eq!((s[0].duration, s[1].duration), (Some(12), Some(19219)));
        assert_eq!(d.metadata().get("timecode"), Some("01:00:00;02"));
        let p = packets(&mut *d);
        let video: Vec<&Packet> = p.iter().filter(|p| p.stream_index == 0).collect();
        assert_eq!(video.len(), 12);
        assert!(video.iter().enumerate().all(|(n, p)| p.data == picture(if n % 5 == 0 { 7 } else { 1 }, n as u8)));
        let sizes: Vec<i64> = p.iter().filter(|p| p.stream_index == 1).map(|p| p.duration).collect();
        assert_eq!(sizes[..5], [1602, 1601, 1602, 1601, 1602]);
        // what is missing at the end is silence
        let sound: Vec<u8> = p.iter().filter(|p| p.stream_index == 1).flat_map(|p| p.data.clone()).collect();
        assert!(sound.iter().take(48000).enumerate().all(|(i, v)| *v == (i / 7) as u8));
        assert!(sound[48000..].iter().all(|v| *v == 0));

        d.seek(260_000).unwrap();
        let p = packets(&mut *d);
        let first = |n: usize| p.iter().find(|p| p.stream_index == n).unwrap();
        assert_eq!((&first(0).data, first(0).key), (&picture(7, 5), true));
        assert_eq!(first(1).pts, Some(8008));
    }

    #[test]
    fn pictures_of_a_cut_end_with_the_sound() {
        let rate = Rational::new(25, 1);
        // 12 pictures, decoded two before they are shown
        let count = |sound: usize| {
            let out = SharedBuf::default();
            let mut m = create(out.output(), &Options::new()).unwrap();
            let mut v = CodecParameters::video(CodecId::H264, 320, 240, PixelFormat::Yuv420p);
            v.frame_rate = rate;
            let mut a = CodecParameters::new(CodecId::PcmS16le);
            (a.sample_rate, a.channels) = (48000, 1);
            let hz = Rational::new(1, 48000);
            m.write_header(&[Stream::new(0, v, rate.inv()), Stream::new(1, a, hz)], &Metadata::new()).unwrap();
            for n in 0..12 {
                m.write_packet(&Packet {
                    data: picture(if n == 0 { 7 } else { 1 }, n as u8),
                    pts: Some(n),
                    dts: Some(n - 2),
                    key: n == 0,
                    time_base: rate.inv(),
                    ..Default::default()
                })
                .unwrap();
            }
            let data = vec![1; sound * 1920 * 2];
            m.write_packet(&Packet { stream_index: 1, data, pts: Some(0), time_base: hz, ..Default::default() })
                .unwrap();
            m.write_trailer().unwrap();
            let mut d = open(Input::from_memory(out.take(), "a.mxf"), &Options::new()).unwrap();
            packets(&mut *d).iter().filter(|p| p.stream_index == 0).count()
        };
        // two too many go; where the sound is really shorter every picture stays
        assert_eq!([count(12), count(11), count(10), count(9)], [12, 11, 10, 12]);
    }

    #[test]
    fn mpeg2_pictures() {
        // headers of a sequence (720x576, 4:2:0, Main at Main), a group and a picture
        let picture = |kind: u8, closed: bool| {
            let mut d = Vec::new();
            if kind == 1 {
                d.extend_from_slice(&[0, 0, 1, 0xb3, 0x2d, 0x02, 0x40, 0x13, 0x09, 0xc4, 0x20, 0x38]);
                d.extend_from_slice(&[0, 0, 1, 0xb5, 0x14, 0x82, 0, 1, 0, 0]);
                d.extend_from_slice(&[0, 0, 1, 0xb8, 0, 8, 0, u8::from(closed) << 6]);
            }
            d.extend_from_slice(&[0, 0, 1, 0, 0, kind << 3, 0, 0]);
            d.extend_from_slice(&[0, 0, 1, 0xb5, 0x8f, 0xff, 0xf3, 0xc1, 0x80, 0, 0, 1, 1, 9]);
            d
        };
        // (a file: the header is written again at the end)
        let path = std::env::temp_dir().join(format!("fffmpeg-mxf-mpeg2-{}.mxf", std::process::id()));
        let mut m = create(Output::create(path.to_str().unwrap()).unwrap(), &Options::new()).unwrap();
        let rate = Rational::new(25, 1);
        let mut v = CodecParameters::video(CodecId::Mpeg2Video, 720, 576, PixelFormat::Yuv420p);
        v.frame_rate = rate;
        m.write_header(&[Stream::new(0, v, rate.inv())], &Metadata::new()).unwrap();
        // I P B B, then an open group: I B B P
        let kinds = [(1, 0), (2, 3), (3, 1), (3, 2), (1, 6), (3, 4), (3, 5), (2, 7)];
        for (n, (kind, pts)) in kinds.into_iter().enumerate() {
            m.write_packet(&Packet {
                data: picture(kind, n == 0),
                pts: Some(pts),
                dts: Some(n as i64 - 1),
                key: kind == 1,
                time_base: rate.inv(),
                duration: 1,
                ..Default::default()
            })
            .unwrap();
        }
        m.write_trailer().unwrap();
        drop(m);
        let bytes = std::fs::read(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        let at =
            |what: &[u8]| bytes.windows(what.len()).rposition(|w| w == what).unwrap_or_else(|| panic!("{what:x?}"));
        // the descriptor in the header that was written last: 10000 * 400 bit/s, MP@ML, not
        // all groups closed, four pictures in a group, two B pictures in a row
        at(&[0x80, 0, 0, 4, 0, 0x3d, 0x09, 0]);
        at(&[0x80, 7, 0, 1, 0x48]);
        at(&[0x80, 4, 0, 1, 0]);
        at(&[0x80, 6, 0, 2, 0, 4]);
        at(&[0x80, 8, 0, 2, 0, 2]);
        at(&[0x32, 0x12, 0, 1, 1]);
        // the index: flags and the way back to the key picture
        let table = &bytes[at(&[0x3f, 0x0a])..];
        let entries: Vec<(i8, u8)> = table[12..].chunks(15).take(8).map(|e| (e[1] as i8, e[2])).collect();
        let want = [(0, 0xc0), (-1, 0x22), (-2, 0x33), (-3, 0x33), (0, 0x40), (-5, 0x33), (-6, 0x33), (-3, 0x22)];
        assert_eq!(entries, want);
        let mut d = open(Input::from_memory(bytes, "a.mxf"), &Options::new()).unwrap();
        assert_eq!(d.streams()[0].params.codec_id, CodecId::Mpeg2Video);
        let shown: Vec<Option<i64>> = packets(&mut *d).iter().map(|p| p.pts).collect();
        assert_eq!(shown, kinds.map(|k| Some(k.1)));
        // no sequence header, no file
        let mut m = create(SharedBuf::default().output(), &Options::new()).unwrap();
        let mut v = CodecParameters::video(CodecId::Mpeg2Video, 720, 576, PixelFormat::Yuv420p);
        v.frame_rate = rate;
        m.write_header(&[Stream::new(0, v, rate.inv())], &Metadata::new()).unwrap();
        assert!(m.write_packet(&Packet { data: vec![0, 0, 1, 0], ..Default::default() }).is_err());
    }

    #[test]
    fn timecodes() {
        let t = |s: &str, base| Timecode::parse(s, base).unwrap();
        assert_eq!(t("01:02:03:04", 25).start, 0x16b97);
        assert_eq!(t("01:02:03:04", 25).label(0), [4, 3, 2, 1]);
        for (text, n) in [("00:00:59;29", 1799), ("00:01:00;02", 1800), ("00:10:00;00", 17982), ("01:00:00;00", 107892)]
        {
            assert_eq!(t(text, 30).start, n, "{text}");
            assert_eq!(t(text, 30).text(), text);
        }
        assert_eq!(t("00:00:00:00", 50).label(1), [0, 0x80, 0, 0]);
        assert_eq!(t("00:00:00:00", 50).label(2), [1, 0, 0, 0]);
        assert!(Timecode::parse("1:2:3", 25).is_none());
        assert!(Timecode::parse("00:00:00:25", 25).is_none());
    }

    #[test]
    fn damaged_files_are_errors() {
        let bytes = file(6, Rational::new(25, 1), None);
        let mut x = 1u32;
        for round in 0..300 {
            let mut b = bytes.clone();
            for _ in 0..8 {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let at = (x >> 8) as usize % if round % 2 == 0 { 8000 } else { b.len() };
                b[at] = x as u8;
            }
            b.truncate(b.len() - (round * 131) % bytes.len());
            if let Ok(mut d) = open(Input::from_memory(b, "a.mxf"), &Options::new()) {
                packets(&mut *d);
                let _ = d.seek(100_000);
                packets(&mut *d);
            }
        }
    }
}
