//! ASF (Advanced Systems Format): reading .asf, .wmv and .wma files.
//!
//! After the ASF specification (Microsoft, revision 01.20.03). The payloads of a stream are
//! put together to its media objects; an object that is not complete is left out. The times
//! in the file are decoding times in milliseconds, which the preroll is taken from.
use crate::asf::*;
use crate::avi::{audio_codec, dib_to_packed, raw_video_format, video_codec, RawKind};
use crate::es::PtsGenerator;
use crate::mpa::MpaHeader;
use crate::util::{le16, le32, le64};
use fffmpeg_core::{
    flog, rate, Chapter, CodecId, CodecParameters, Demuxer, Error, Input, MediaType, Metadata, Options, Packet,
    PixelFormat, ProbeData, Rational, Result, SampleFormat, Stream, PROBE_MAX,
};
use std::collections::VecDeque;

const ENCRYPTION: Guid = guid(0xfbb3112223bdd211b4b700a0c955fc6e);
const METADATA_LIBRARY: Guid = guid(0x941c23449894d149a1411d134e457054);
const EAC3: Guid = guid(0xaf87fba7022dfb42a4d405cd93843bdd);
const MS: Rational = Rational { num: 1, den: 1000 };
/// Largest header kept in memory.
const MAX_HEADER: u64 = 64 << 20;
/// Largest packet: the size is a field of 32 bits, but no writer goes this far.
const MAX_PACKET: usize = 16 << 20;
/// Pictures looked at for the frame rate, and packets read at most to find them.
const PICTURES: usize = 40;
const LOOK: u64 = 2000;
/// Pictures of MPEG-4 looked at for B pictures.
const HELD: usize = 18;

pub fn probe(p: &ProbeData) -> u32 {
    if p.buf.starts_with(&HEADER) {
        PROBE_MAX
    } else {
        0
    }
}

/// How the audio of an object is mixed: chunks of `chunk` bytes, taken in turn from `span`
/// parts of `part` bytes.
#[derive(Clone, Copy)]
struct Spread {
    span: usize,
    part: usize,
    chunk: usize,
}

impl Spread {
    fn undo(self, data: Vec<u8>) -> Vec<u8> {
        if self.chunk == 0 || !self.part.is_multiple_of(self.chunk) || data.len() != self.part * self.span {
            return data;
        }
        let mut out = Vec::with_capacity(data.len());
        for at in (0..self.part).step_by(self.chunk) {
            for part in data.chunks_exact(self.part) {
                out.extend_from_slice(&part[at..at + self.chunk]);
            }
        }
        out
    }
}

/// The media object that is being put together.
struct Object {
    number: u8,
    total: usize,
    time: i64,
    key: bool,
    pos: u64,
    data: Vec<u8>,
}

struct Track {
    /// The number of the stream in the file.
    number: u8,
    media: MediaType,
    codec: CodecId,
    open: Option<Object>,
    spread: Option<Spread>,
    raw: RawKind,
    palette: Vec<u8>,
    width: usize,
    height: usize,
    bytes_per_second: u64,
    order: Option<Order>,
    /// After a seek the pictures before the next key picture are left out.
    wait_key: bool,
    /// ... and those before this time.
    from: i64,
    /// The time of a picture, where its successor does not tell.
    period: i64,
}

/// Finds the presentation times of pictures that have only a decoding time.
struct Order {
    pictures: PtsGenerator,
    /// Decoding times from picture number `first` on.
    times: VecDeque<i64>,
    first: i64,
    next: i64,
    waiting: VecDeque<Packet>,
    /// The first pictures of an MPEG-4 stream, until it is known whether some are B pictures.
    held: Option<Vec<Packet>>,
    /// The header of such a stream.
    config: Vec<u8>,
    b_pictures: bool,
    /// The largest number of pictures one was moved by.
    depth: i64,
    done: bool,
}

impl Order {
    fn push(&mut self, p: Packet) {
        let Some(held) = &mut self.held else { return self.add(p) };
        held.push(p);
        if held.len() == HELD {
            self.start();
        }
    }

    /// Nothing follows.
    fn finish(&mut self) {
        self.start();
        self.pictures.flush();
        self.done = true;
    }

    fn start(&mut self) {
        let Some(held) = self.held.take() else { return };
        let vop = |p: &Packet| {
            let at = p.data.windows(4).position(|w| w == [0, 0, 1, 0xb6])?;
            p.data.get(at + 4).map(|b| b >> 6)
        };
        let mut header = self.config.clone();
        if let Some(p) = held.first() {
            header.extend_from_slice(&p.data);
        }
        let b = held.iter().any(|p| vop(p) == Some(2));
        if let Some(mut g) = PtsGenerator::with_header(CodecId::Mpeg4, &header, b) {
            g.keep_key = true;
            self.pictures = g;
            self.b_pictures = b;
        }
        held.into_iter().for_each(|p| self.add(p));
    }

    fn add(&mut self, mut p: Packet) {
        self.times.push_back(p.dts.unwrap_or(0));
        // the number of the picture stands for the time
        (p.dts, p.duration) = (Some(self.next), 1);
        self.next += 1;
        self.pictures.push(p);
    }

    fn pop(&mut self, period: i64) -> Option<Packet> {
        while let Some(p) = self.pictures.pop() {
            self.waiting.push_back(p);
        }
        let front = self.waiting.front()?;
        let number = front.dts.unwrap_or(self.first);
        let shift = front.pts.map_or(0, |t| (t - number).max(0));
        let at = usize::try_from(number - self.first + shift).ok()?;
        let last = self.times.len().checked_sub(1)?;
        if at > last && !self.done {
            return None;
        }
        let pts = self.times[at.min(last)] + at.saturating_sub(last) as i64 * period;
        let mut p = self.waiting.pop_front()?;
        while self.first < number && self.times.len() > 1 {
            self.times.pop_front();
            self.first += 1;
        }
        (p.dts, p.pts, p.duration) = (self.times.front().copied(), Some(pts), period);
        self.depth = self.depth.max(shift);
        Some(p)
    }

    fn reset(&mut self) {
        if let Some(held) = &mut self.held {
            held.clear();
        }
        self.pictures.reset();
        self.times.clear();
        self.waiting.clear();
        (self.first, self.next, self.done) = (0, 0, false);
    }
}

pub struct AsfDemuxer {
    input: Input,
    streams: Vec<Stream>,
    metadata: Metadata,
    chapters: Vec<Chapter>,
    tracks: Vec<Track>,
    preroll: i64,
    size: usize,
    data_start: u64,
    data_end: Option<u64>,
    queue: VecDeque<Packet>,
    ended: bool,
}

/// The objects in `b`: name and contents.
fn objects(mut b: &[u8]) -> impl Iterator<Item = (Guid, &[u8])> {
    std::iter::from_fn(move || {
        let name: Guid = b.get(..16)?.try_into().ok()?;
        let size = usize::try_from(le64(b, 16)).ok()?;
        let body = b.get(24..size.min(b.len()))?;
        b = &b[size.min(b.len())..];
        Some((name, body))
    })
}

/// Text in UTF-16, up to a zero.
fn text(b: &[u8]) -> String {
    let units = b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).take_while(|u| *u != 0);
    char::decode_utf16(units).map(|c| c.unwrap_or('\u{fffd}')).collect()
}

/// `n` bytes at `at`, and the place behind them.
fn part<'a>(b: &'a [u8], at: &mut usize, n: usize) -> Option<&'a [u8]> {
    let s = b.get(*at..at.checked_add(n)?)?;
    *at += n;
    Some(s)
}

/// A field of 0, 1, 2 or 4 bytes.
fn field(b: &[u8], at: &mut usize, kind: u8) -> Option<usize> {
    let s = part(b, at, [0, 1, 2, 4][usize::from(kind & 3)])?;
    Some(s.iter().rev().fold(0, |v, &b| v << 8 | usize::from(b)))
}

/// The value of a tag; bytes are none.
fn value(kind: u16, b: &[u8]) -> Option<String> {
    let number = || b.iter().take(8).rev().fold(0u64, |v, &b| v << 8 | u64::from(b));
    match kind {
        0 => Some(text(b)).filter(|t| !t.is_empty()),
        2 => Some(u8::from(number() != 0).to_string()),
        3..=5 => Some(number().to_string()),
        _ => None,
    }
}

/// ffmpeg's name of a tag of Windows Media.
fn key_name(name: &str) -> &str {
    const NAMES: &[(&str, &str)] = &[
        ("Title", "title"),
        ("Author", "artist"),
        ("Description", "comment"),
        ("WM/AlbumTitle", "album"),
        ("WM/AlbumArtist", "album_artist"),
        ("WM/Composer", "composer"),
        ("WM/PartOfSet", "disc"),
        ("WM/EncodedBy", "encoded_by"),
        ("WM/EncodingSettings", "encoder"),
        ("WM/Tool", "encoder"),
        ("WM/Genre", "genre"),
        ("WM/Language", "language"),
        ("WM/Publisher", "publisher"),
        ("WM/TrackNumber", "track"),
    ];
    NAMES.iter().find(|n| n.0.eq_ignore_ascii_case(name)).map_or(name, |n| n.1)
}

/// What the parts of the header say about the streams, to be put together at the end.
#[derive(Default)]
struct Head {
    languages: Vec<String>,
    /// Stream number and index of the language.
    language_of: Vec<(u16, u16)>,
    /// Stream number (0: all) and a number of the pixel aspect ratio, x or y.
    aspect: Vec<(u16, bool, u32)>,
    /// Stream number and the time of a frame in units of 100 ns.
    frame_time: Vec<(u16, u64)>,
    markers: Vec<(i64, String)>,
    preroll: i64,
    size: usize,
    packets: u64,
    duration: i64,
    live: bool,
}

impl AsfDemuxer {
    fn header(&mut self, body: &[u8], h: &mut Head, depth: u8) {
        for (name, b) in objects(body) {
            match name {
                FILE_PROPERTIES if b.len() >= 80 => {
                    h.packets = le64(b, 32);
                    h.preroll = i64::try_from(le64(b, 56)).unwrap_or(0).min(1 << 40);
                    h.duration = (le64(b, 40) / 10_000).min(1 << 50) as i64 - h.preroll;
                    h.live = le32(b, 64) & 1 != 0;
                    h.size = le32(b, 72) as usize;
                }
                STREAM_PROPERTIES => self.stream(b),
                HEADER_EXTENSION if depth == 0 => self.header(b.get(22..).unwrap_or(&[]), h, 1),
                EXTENDED_STREAM => drop(self.extended_stream(b, h)),
                CONTENT_DESCRIPTION => {
                    let mut at = 10;
                    for (i, name) in ["title", "artist", "copyright", "comment"].iter().enumerate() {
                        let Some(s) = part(b, &mut at, le16(b, i * 2).into()) else { break };
                        let s = text(s);
                        if !s.is_empty() {
                            self.metadata.set(*name, &s);
                        }
                    }
                }
                EXTENDED_CONTENT => drop(self.tags(b)),
                METADATA | METADATA_LIBRARY => drop(self.records(b, h)),
                LANGUAGES => {
                    let mut at = 2;
                    for _ in 0..le16(b, 0) {
                        let n = b.get(at).copied().unwrap_or(0);
                        at += 1;
                        let Some(s) = part(b, &mut at, n.into()) else { break };
                        h.languages.push(text(s));
                    }
                }
                MARKERS => {
                    let mut at = 24 + usize::from(le16(b, 22));
                    for _ in 0..le32(b, 16) {
                        let time = le64(b, at + 8).min(1 << 60) as i64 / 10;
                        let n = le32(b, at + 26) as usize;
                        at += 30;
                        let Some(s) = n.checked_mul(2).and_then(|n| part(b, &mut at, n)) else { break };
                        h.markers.push((time, text(s)));
                    }
                }
                ENCRYPTION => flog::warning("asf", "DRM protected stream detected, decoding will likely fail!"),
                _ => {}
            }
        }
    }

    fn tags(&mut self, b: &[u8]) -> Option<()> {
        let mut at = 2;
        for _ in 0..le16(b, 0) {
            let n = field(b, &mut at, 2)?;
            let name = text(part(b, &mut at, n)?);
            let kind = field(b, &mut at, 2)? as u16;
            let n = field(b, &mut at, 2)?;
            if let Some(v) = value(kind, part(b, &mut at, n)?) {
                self.metadata.set(key_name(&name), &v);
            }
        }
        Some(())
    }

    /// Tags that may belong to a stream.
    fn records(&mut self, b: &[u8], h: &mut Head) -> Option<()> {
        let mut at = 2;
        for _ in 0..le16(b, 0) {
            field(b, &mut at, 2)?;
            let stream = field(b, &mut at, 2)? as u16;
            let n = field(b, &mut at, 2)?;
            let kind = field(b, &mut at, 2)? as u16;
            let size = field(b, &mut at, 3)?;
            let name = text(part(b, &mut at, n)?);
            let data = part(b, &mut at, size)?;
            match name.as_str() {
                "AspectRatioX" | "AspectRatioY" => {
                    let v = value(kind, data).and_then(|v| v.parse().ok()).unwrap_or(0);
                    h.aspect.push((stream, name.ends_with('Y'), v));
                }
                _ => {
                    if let Some(v) = value(kind, data) {
                        self.metadata.set(key_name(&name), &v);
                    }
                }
            }
        }
        Some(())
    }

    fn extended_stream(&mut self, b: &[u8], h: &mut Head) -> Option<()> {
        let number = le16(b, 48);
        h.language_of.push((number, le16(b, 50)));
        h.frame_time.push((number, le64(b, 52)));
        let mut at = 64;
        for _ in 0..le16(b, 60) {
            part(b, &mut at, 2)?;
            let n = field(b, &mut at, 2)?;
            part(b, &mut at, n)?;
        }
        for _ in 0..le16(b, 62) {
            part(b, &mut at, 18)?;
            let n = field(b, &mut at, 3)?;
            part(b, &mut at, n)?;
        }
        // the properties of a stream that older players should not see
        for (name, b) in objects(b.get(at..)?) {
            if name == STREAM_PROPERTIES {
                self.stream(b);
            }
        }
        Some(())
    }

    fn stream(&mut self, b: &[u8]) {
        let number = (le16(b, 48) & 127) as u8;
        if b.len() < 54 || number == 0 || self.tracks.iter().any(|t| t.number == number) {
            return;
        }
        let format = b.get(54..).unwrap_or(&[]);
        let (format, correction) = format.split_at(format.len().min(le32(b, 40) as usize));
        let mut params = CodecParameters::new(CodecId::Unknown);
        params.media_type = match b[..16] {
            ref n if n == VIDEO => MediaType::Video,
            ref n if n == AUDIO => MediaType::Audio,
            _ => MediaType::Data,
        };
        let mut track = Track {
            number,
            media: params.media_type,
            codec: CodecId::Unknown,
            open: None,
            spread: None,
            raw: RawKind::AsIs,
            palette: Vec::new(),
            width: 0,
            height: 0,
            bytes_per_second: 0,
            order: None,
            wait_key: false,
            from: i64::MIN,
            period: 0,
        };
        match track.media {
            MediaType::Video => video(format, &mut params, &mut track),
            MediaType::Audio => {
                audio(format, &mut params, &mut track);
                let span = usize::from(correction.first().copied().unwrap_or(0));
                if b[16..32] == AUDIO_SPREAD && span > 1 {
                    track.spread =
                        Some(Spread { span, part: le16(correction, 1).into(), chunk: le16(correction, 3).into() });
                }
            }
            _ => {}
        }
        track.codec = params.codec_id;
        let mut s = Stream::new(self.streams.len(), params, MS);
        s.id = number.into();
        self.streams.push(s);
        self.tracks.push(track);
    }

    /// The next packet of the file, with its place; `Eof` behind the last one.
    fn packet(&mut self) -> Result<(u64, Vec<u8>)> {
        let pos = self.input.tell();
        if self.data_end.is_some_and(|end| pos + self.size as u64 > end) {
            return Err(Error::Eof);
        }
        let b = self.input.read_vec(self.size)?;
        Ok((pos, b))
    }

    /// Read one packet and queue what became complete by it.
    fn step(&mut self) -> Result<()> {
        match self.packet() {
            Ok((pos, b)) => {
                // (what is damaged ends the packet, not the file)
                let _ = payloads(&b, |p| self.payload(pos, &p));
                Ok(())
            }
            Err(Error::Eof) => {
                self.ended = true;
                for i in 0..self.tracks.len() {
                    if let Some(o) = &mut self.tracks[i].order {
                        o.finish();
                    }
                    self.release(i);
                }
                Ok(())
            }
            Err(e) => Err(e),
        }
    }

    fn payload(&mut self, pos: u64, p: &Payload) {
        let Some(i) = self.tracks.iter().position(|t| t.number == p.stream) else { return };
        let t = &mut self.tracks[i];
        if p.offset == 0 {
            let time = p.time as i64 - self.preroll;
            t.open = Some(Object { number: p.number, total: p.total, time, key: p.key, pos, data: Vec::new() });
        }
        let Some(o) = &mut t.open else { return };
        if o.number != p.number || o.data.len() != p.offset || p.data.len() > o.total - o.data.len() {
            // something is missing
            t.open = None;
            return;
        }
        o.data.extend_from_slice(p.data);
        if o.data.len() == o.total {
            if let Some(o) = t.open.take().filter(|o| !o.data.is_empty()) {
                self.complete(i, o);
            }
        }
    }

    fn complete(&mut self, i: usize, o: Object) {
        let (t, params) = (&mut self.tracks[i], &self.streams[i].params);
        let key = o.key || t.media != MediaType::Video;
        if t.wait_key && (!key || o.time < t.from) {
            return;
        }
        t.wait_key = false;
        let mut p = Packet::new(i, o.data);
        (p.time_base, p.pts, p.dts, p.key, p.pos) = (MS, Some(o.time), Some(o.time), key, Some(o.pos));
        if t.media == MediaType::Audio {
            if let Some(s) = t.spread {
                p.data = s.undo(p.data);
            }
            let rate = u64::from(params.sample_rate.max(1));
            let ms = |samples: u64| (samples * 1000 / rate) as i64;
            if matches!(t.codec, CodecId::Mp1 | CodecId::Mp2 | CodecId::Mp3) {
                // a decoder wants the frames one by one
                let mut samples = 0;
                let mut at = 0;
                while let Some(h) = MpaHeader::parse(&p.data[at..]).filter(|h| at + h.frame_len < p.data.len()) {
                    let mut f = Packet::new(i, p.data[at..at + h.frame_len].to_vec());
                    let start = o.time + ms(samples);
                    samples += u64::from(h.samples);
                    f.duration = ms(h.samples.into());
                    (f.time_base, f.pts, f.dts, f.key, f.pos) = (MS, Some(start), Some(start), true, p.pos);
                    self.queue.push_back(f);
                    at += h.frame_len;
                }
                if at > 0 {
                    p.data.drain(..at);
                    p.pts = Some(o.time + ms(samples));
                    p.dts = p.pts;
                }
                p.duration = MpaHeader::parse(&p.data).map_or(0, |h| ms(h.samples.into()));
            } else {
                let samples = match t.codec {
                    CodecId::Aac => 1024,
                    CodecId::Ac3 | CodecId::Eac3 => 1536,
                    _ if params.sample_fmt.is_some() => p.data.len() as u64 / u64::from(params.block_align.max(1)),
                    _ => 0,
                };
                p.duration = match samples {
                    0 if t.bytes_per_second > 0 => (p.data.len() as u64 * 1000 / t.bytes_per_second) as i64,
                    n => ms(n),
                };
            }
            self.queue.push_back(p);
            return;
        }
        match t.raw {
            RawKind::AsIs => {}
            RawKind::Dib { .. } => {
                if let Some(packed) = dib_to_packed(&p.data, t.width, t.height, t.raw, &t.palette) {
                    p.data = packed;
                }
            }
            RawKind::SwapUv => {
                let luma = t.width * t.height;
                if p.data.len() > luma {
                    let chroma = (p.data.len() - luma) / 2;
                    let (u, v) = p.data[luma..].split_at_mut(chroma);
                    u.swap_with_slice(&mut v[..chroma]);
                }
            }
        }
        p.duration = t.period;
        match &mut t.order {
            Some(order) => {
                order.push(p);
                self.release(i);
            }
            None => self.queue.push_back(p),
        }
    }

    /// Queue the pictures whose presentation time is known by now.
    fn release(&mut self, i: usize) {
        let t = &mut self.tracks[i];
        let Some(order) = &mut t.order else { return };
        while let Some(p) = order.pop(t.period) {
            self.queue.push_back(p);
        }
    }

    /// Read the beginning, for what the header does not tell.
    fn look(&mut self, h: &Head) {
        let mut read = 0;
        while !self.ended && read < LOOK {
            let few = |(i, t): (usize, &Track)| {
                let n = self.queue.iter().filter(|p| p.stream_index == i).take(PICTURES).count();
                match t.media {
                    MediaType::Video => n < PICTURES,
                    MediaType::Audio => n == 0,
                    _ => false,
                }
            };
            if !self.tracks.iter().enumerate().any(few) || self.step().is_err() {
                break;
            }
            read += 1;
        }
        for (i, (t, s)) in self.tracks.iter_mut().zip(&mut self.streams).enumerate() {
            let own = |p: &&Packet| p.stream_index == i;
            s.start_time = self.queue.iter().filter(own).filter_map(|p| p.pts).min();
            if t.media == MediaType::Audio {
                // (E-AC-3 often goes by the number of AC-3)
                let later =
                    |p: &Packet| p.data.starts_with(&[0x0b, 0x77]) && p.data.get(5).is_some_and(|b| b >> 3 > 10);
                if t.codec == CodecId::Ac3 && self.queue.iter().find(own).is_some_and(later) {
                    t.codec = CodecId::Eac3;
                    s.params.codec_id = CodecId::Eac3;
                }
                if let Some(m) = self.queue.iter().find(own).and_then(|p| MpaHeader::parse(&p.data)) {
                    if matches!(t.codec, CodecId::Mp1 | CodecId::Mp2 | CodecId::Mp3) {
                        s.params.codec_id = m.codec();
                        s.params.frame_size = m.samples;
                    }
                }
                continue;
            }
            if t.media != MediaType::Video {
                continue;
            }
            let dts: Vec<i64> = self.queue.iter().filter(own).filter_map(|p| p.dts).collect();
            let told = h.frame_time.iter().find(|f| f.0 == u16::from(t.number) && (1..=100_000_000).contains(&f.1));
            let found = rate::base_rate(dts.iter().copied(), MS);
            s.params.frame_rate = match (found, told) {
                (Some(r), _) => r,
                (None, Some(f)) => Rational::new(10_000_000, f.1 as i64).reduced(),
                (None, None) => match (dts.first(), dts.last()) {
                    (Some(a), Some(b)) if b > a => Rational::new((dts.len() as i64 - 1) * 1000, b - a).reduced(),
                    _ => s.params.frame_rate,
                },
            };
            if s.params.frame_rate.num > 0 {
                t.period = (1000.0 / s.params.frame_rate.as_f64()).round() as i64;
                for p in self.queue.iter_mut().filter(|p| p.stream_index == i) {
                    p.duration = t.period;
                }
            }
            s.params.b_pictures = t.order.as_ref().is_some_and(|o| o.b_pictures);
            if let Some(info) = t.order.as_ref().and_then(|o| o.pictures.info()) {
                let p = &mut s.params;
                if p.extradata.is_empty() {
                    p.extradata = info.extradata.clone();
                }
                (p.pix_fmt, p.profile, p.level) = (info.pix_fmt, info.profile, info.level);
                if p.width == 0 || p.height == 0 {
                    (p.width, p.height) = (info.width, info.height);
                }
                if info.sar.0 > 0 && info.sar.1 > 0 && p.sar.num == p.sar.den {
                    p.sar = Rational::new(info.sar.0.into(), info.sar.1.into()).reduced();
                }
            }
        }
    }

    fn jump(&mut self, pos: u64) -> Result<()> {
        self.input.seek(pos)?;
        self.queue.clear();
        self.ended = false;
        for t in &mut self.tracks {
            t.open = None;
            t.wait_key = t.media == MediaType::Video;
            t.from = i64::MIN;
            if let Some(o) = &mut t.order {
                o.reset();
            }
        }
        Ok(())
    }
}

fn video(b: &[u8], params: &mut CodecParameters, track: &mut Track) {
    // the size, then a BITMAPINFOHEADER
    let info = b.get(11..).unwrap_or(&[]);
    let height = le32(info, 8) as i32;
    params.width = (le32(info, 4) as i32).unsigned_abs().min(65535) as usize;
    params.height = height.unsigned_abs().min(65535) as usize;
    if params.width == 0 || params.height == 0 {
        (params.width, params.height) = (le32(b, 0).min(65535) as usize, le32(b, 4).min(65535) as usize);
    }
    let bits = le16(info, 14);
    params.codec_tag = le32(info, 16);
    params.bits_per_sample = bits.into();
    let tag = params.codec_tag.to_le_bytes();
    let end = usize::from(le16(b, 9)).min(info.len());
    let extra = info.get(40..end).unwrap_or(&[]);
    if let Some((format, kind)) = raw_video_format(tag, bits, height > 0, extra) {
        params.codec_id = CodecId::RawVideo;
        params.pix_fmt = Some(format);
        track.raw = kind;
        if format == PixelFormat::Pal8 {
            let used = if le32(info, 32) == 0 { 256 } else { le32(info, 32).min(256) as usize };
            track.palette = extra.chunks_exact(4).take(used).flat_map(|e| [e[0], e[1], e[2], 0xff]).collect();
            track.palette.resize(1024, 0);
        }
    } else {
        params.codec_id = video_codec(tag);
        if !matches!(params.codec_id, CodecId::Mjpeg | CodecId::Png | CodecId::DvVideo) {
            params.extradata = extra.to_vec();
        }
    }
    (track.width, track.height) = (params.width, params.height);
    let mp4_form = params.extradata.first() == Some(&1);
    let pictures = if mp4_form && matches!(params.codec_id, CodecId::H264 | CodecId::Hevc) {
        PtsGenerator::with_config(params.codec_id, &params.extradata)
    } else {
        PtsGenerator::new(params.codec_id)
    };
    track.order = pictures.map(|mut pictures| {
        pictures.keep_key = true;
        let (times, waiting) = (VecDeque::new(), VecDeque::new());
        let held = (params.codec_id == CodecId::Mpeg4).then(Vec::new);
        let config = if held.is_some() { params.extradata.clone() } else { Vec::new() };
        Order { pictures, times, first: 0, next: 0, waiting, held, config, b_pictures: false, depth: 0, done: false }
    });
}

fn audio(b: &[u8], params: &mut CodecParameters, track: &mut Track) {
    let mut tag = le16(b, 0);
    let bits = le16(b, 14);
    let mut extra = b.get(18..).map_or(&[][..], |e| &e[..usize::from(le16(b, 16)).min(e.len())]);
    let mut codec = None;
    if tag == 0xfffe && extra.len() >= 22 {
        if extra[6..22] == EAC3 {
            codec = Some(CodecId::Eac3);
        }
        params.channel_mask = le32(extra, 2).into();
        (tag, extra) = (le16(extra, 6), &extra[22..]);
    }
    let codec = codec.unwrap_or_else(|| audio_codec(tag, bits));
    params.codec_id = codec;
    params.codec_tag = tag.into();
    params.channels = le16(b, 2);
    params.sample_rate = le32(b, 4);
    params.bit_rate = u64::from(le32(b, 8)) * 8;
    track.bytes_per_second = le32(b, 8).into();
    params.block_align = le16(b, 12).into();
    params.bits_per_sample = bits.into();
    params.sample_fmt = match codec {
        CodecId::PcmU8 => Some(SampleFormat::U8),
        CodecId::PcmS16le | CodecId::PcmAlaw | CodecId::PcmMulaw => Some(SampleFormat::S16),
        CodecId::PcmS24le | CodecId::PcmS32le => Some(SampleFormat::S32),
        CodecId::PcmF32le => Some(SampleFormat::F32),
        CodecId::PcmF64le => Some(SampleFormat::F64),
        _ => None,
    };
    params.extradata = match codec {
        CodecId::Flac if extra.starts_with(b"fLaC") && extra.len() >= 42 => extra[8..42].to_vec(),
        CodecId::Mp1 | CodecId::Mp2 | CodecId::Mp3 => Vec::new(),
        _ if params.sample_fmt.is_some() => Vec::new(),
        _ => extra.to_vec(),
    };
    if codec == CodecId::Flac && params.extradata.len() >= 14 {
        // (what stands in the format is not the size of the samples)
        let e = &params.extradata;
        params.bits_per_sample = u32::from((e[12] & 1) << 4 | e[13] >> 4) + 1;
    }
    if codec == CodecId::Aac {
        params.frame_size = 1024;
        params.bits_per_sample = 0;
    }
}

/// A piece of a media object.
struct Payload<'a> {
    stream: u8,
    key: bool,
    number: u8,
    offset: usize,
    total: usize,
    /// Milliseconds, with the preroll.
    time: u32,
    data: &'a [u8],
}

/// Go through the payloads of a packet. `None`: it is damaged.
fn payloads<'a>(b: &'a [u8], mut found: impl FnMut(Payload<'a>)) -> Option<()> {
    let mut at = 0;
    // error correction data in front
    if *b.first()? & 0x80 != 0 {
        at = 1 + usize::from(b[0] & 15);
    }
    let (kind, fields) = (*b.get(at)?, *b.get(at + 1)?);
    at += 2;
    let length = field(b, &mut at, kind >> 5)?;
    field(b, &mut at, kind >> 1)?;
    let padding = field(b, &mut at, kind >> 3)?;
    let sent = field(b, &mut at, 3)? as u32;
    part(b, &mut at, 2)?;
    let end = if length > 0 { length.min(b.len()) } else { b.len() }.checked_sub(padding)?;
    let b = b.get(..end)?;
    let several = kind & 1 != 0;
    let mut count = 1;
    let mut size_kind = 0;
    if several {
        let v = *b.get(at)?;
        at += 1;
        (count, size_kind) = (v & 63, v >> 6);
    }
    for _ in 0..count {
        let v = *b.get(at)?;
        at += 1;
        let (stream, key) = (v & 127, v & 128 != 0);
        let mut number = field(b, &mut at, fields >> 4)? as u8;
        let offset = field(b, &mut at, fields >> 2)?;
        let n = field(b, &mut at, fields)?;
        let copied = part(b, &mut at, n)?;
        let size = if several { field(b, &mut at, size_kind)? } else { b.len() - at };
        let data = part(b, &mut at, size)?;
        if let [step] = copied {
            // whole objects, each with its size, and the time in place of the offset
            let mut time = offset as u32;
            let mut at = 0;
            while at < data.len() {
                let n = field(data, &mut at, 1)?;
                let data = part(data, &mut at, n)?;
                found(Payload { stream, key, number, offset: 0, total: n, time, data });
                number = number.wrapping_add(1);
                time = time.wrapping_add((*step).into());
            }
        } else if copied.len() >= 8 {
            let (total, time) = (le32(copied, 0) as usize, le32(copied, 4));
            found(Payload { stream, key, number, offset, total, time, data });
        } else {
            found(Payload { stream, key, number, offset: 0, total: data.len(), time: sent, data });
        }
    }
    Some(())
}

pub fn open(mut input: Input, _opts: &Options) -> Result<Box<dyn Demuxer>> {
    let head = input.read_vec(30).map_err(|_| Error::invalid("asf: truncated header"))?;
    if !head.starts_with(&HEADER) {
        return Err(Error::invalid("asf: missing header object"));
    }
    let length = le64(&head, 16).saturating_sub(30);
    if length > MAX_HEADER {
        return Err(Error::invalid("asf: header too large"));
    }
    let body = input.read_vec(length as usize).map_err(|_| Error::invalid("asf: truncated header"))?;
    let mut d = AsfDemuxer {
        input,
        streams: Vec::new(),
        metadata: Metadata::new(),
        chapters: Vec::new(),
        tracks: Vec::new(),
        preroll: 0,
        size: 0,
        data_start: 0,
        data_end: None,
        queue: VecDeque::new(),
        ended: false,
    };
    let mut h = Head::default();
    d.header(&body, &mut h, 0);
    if d.streams.is_empty() {
        return Err(Error::invalid("asf: no streams found"));
    }
    if !(16..=MAX_PACKET).contains(&h.size) {
        return Err(Error::invalid(format!("asf: invalid packet size {}", h.size)));
    }
    (d.preroll, d.size) = (h.preroll, h.size);
    // the data, behind objects nobody knows
    let length = loop {
        let o = d.input.read_vec(24).map_err(|_| Error::invalid("asf: no data object found"))?;
        let length = le64(&o, 16);
        if o.starts_with(&DATA) {
            d.input.skip(26).map_err(|_| Error::invalid("asf: truncated data object"))?;
            break length;
        }
        let rest = length.checked_sub(24).ok_or_else(|| Error::invalid("asf: damaged object"))?;
        d.input.skip(rest).map_err(|_| Error::invalid("asf: no data object found"))?;
    };
    d.data_start = d.input.tell();
    if !h.live {
        d.data_end = match length.checked_sub(50) {
            Some(n) if n > 0 => d.data_start.checked_add(n),
            _ => h.packets.checked_mul(d.size as u64).filter(|n| *n > 0).and_then(|n| d.data_start.checked_add(n)),
        };
        if h.duration > 0 {
            d.streams.iter_mut().for_each(|s| s.duration = Some(h.duration));
        }
    }
    for (s, t) in d.streams.iter_mut().zip(&d.tracks) {
        let number = u16::from(t.number);
        let language = h.language_of.iter().find(|l| l.0 == number).and_then(|l| h.languages.get(usize::from(l.1)));
        if let Some(l) = language.and_then(|l| long_language(l)) {
            s.metadata.set("language", l);
        }
        let ratio = |y: bool| h.aspect.iter().rev().find(|a| a.1 == y && (a.0 == number || a.0 == 0)).map(|a| a.2);
        if let (MediaType::Video, Some(x @ 1..), Some(y @ 1..)) = (t.media, ratio(false), ratio(true)) {
            s.params.sar = Rational::new(x.into(), y.into()).reduced();
        }
    }
    let begin = |time: i64| time - h.preroll * 1000;
    let end = h.duration.max(0) * 1000;
    for (i, (time, title)) in h.markers.iter().enumerate() {
        let start_us = begin(*time);
        let end_us = h.markers.get(i + 1).map_or(end, |m| begin(m.0)).max(start_us);
        d.chapters.push(Chapter { start_us, end_us, title: title.clone() });
    }
    d.look(&h);
    Ok(Box::new(d))
}

impl Demuxer for AsfDemuxer {
    fn streams(&self) -> &[Stream] {
        &self.streams
    }

    fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    fn chapters(&self) -> &[Chapter] {
        &self.chapters
    }

    /// Every stream has the length of the file, from its own beginning on.
    fn duration(&self) -> Option<i64> {
        let length = self.streams.iter().find_map(|s| s.duration)?;
        let starts = || self.streams.iter().filter_map(|s| s.start_time);
        Some((length + starts().max().unwrap_or(0) - starts().min().unwrap_or(0)) * 1000)
    }

    fn read_packet(&mut self) -> Result<Packet> {
        loop {
            if let Some(p) = self.queue.pop_front() {
                return Ok(p);
            }
            if self.ended {
                return Err(Error::Eof);
            }
            self.step()?;
        }
    }

    fn seek(&mut self, ts_us: i64) -> Result<()> {
        if !self.input.is_seekable() {
            return Err(Error::unsupported("asf: cannot seek in a non-seekable input"));
        }
        let main = self.tracks.iter().position(|t| t.media == MediaType::Video);
        let main = main.or_else(|| self.tracks.iter().position(|t| t.media == MediaType::Audio)).unwrap_or(0);
        let t = &self.tracks[main];
        let (number, video) = (t.number, t.media == MediaType::Video);
        // (a picture is decoded before it is shown)
        let early = t.order.as_ref().map_or(0, |o| o.depth * t.period);
        let target = ts_us.div_euclid(1000) - early + self.preroll;
        let size = self.size as u64;
        let end = self.data_end.into_iter().chain(self.input.size()).min().unwrap_or(self.data_start);
        let packets = end.saturating_sub(self.data_start) / size;
        let start = self.data_start;
        // the time of a packet, or of the last object to begin with in it
        let mut entry = |n: u64, any: bool| -> Result<Option<i64>> {
            self.input.seek(start + n * size)?;
            let b = self.input.read_vec(size as usize)?;
            let mut found = None;
            let _ = payloads(&b, |p| {
                let time = i64::from(p.time);
                let good = p.stream == number && p.offset == 0 && (p.key || !video);
                if found.is_none() && (any || good) || !any && good && time <= target {
                    found = Some(time);
                }
            });
            Ok(found)
        };
        // the last packet that begins at or before the target, then back to a key picture
        let (mut lo, mut hi) = (0, packets);
        while hi > lo + 1 {
            let mid = lo + (hi - lo) / 2;
            match entry(mid, true)? {
                Some(t) if t > target => hi = mid,
                _ => lo = mid,
            }
        }
        let mut from = i64::MIN;
        while hi > 0 {
            if let Some(t) = entry(lo, false)?.filter(|t| *t <= target) {
                from = t - self.preroll;
                break;
            }
            if lo == 0 {
                break;
            }
            lo -= 1;
        }
        self.jump(start + lo * size)?;
        self.tracks[main].from = from;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spread_audio_is_put_in_order() {
        let cells = |s: Spread, n: u8| s.undo((0..n).collect());
        assert_eq!(cells(Spread { span: 2, part: 4, chunk: 1 }, 8), [0, 4, 1, 5, 2, 6, 3, 7]);
        assert_eq!(cells(Spread { span: 2, part: 4, chunk: 2 }, 8), [0, 1, 4, 5, 2, 3, 6, 7]);
        // sizes that do not fit
        assert_eq!(cells(Spread { span: 2, part: 4, chunk: 2 }, 6), [0, 1, 2, 3, 4, 5]);
        assert_eq!(cells(Spread { span: 3, part: 2, chunk: 0 }, 6), [0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn several_objects_in_one_payload() {
        // two payloads: one with objects of 2 and 1 bytes 10 ms apart, one with a piece
        let mut b = vec![0x01, 0x5d, 9, 0, 0, 0, 0, 0, 0x82];
        b.extend([0x81, 7, 100, 0, 0, 0, 1, 10, 5, 0, 2, 1, 2, 1, 3]);
        b.extend([0x02, 9, 4, 0, 0, 0, 8, 6, 0, 0, 0, 50, 0, 0, 0, 2, 0, 8, 9]);
        let mut all = Vec::new();
        payloads(&b, |p| all.push((p.stream, p.key, p.number, p.offset, p.total, p.time, p.data.to_vec()))).unwrap();
        assert_eq!(all.len(), 3);
        assert_eq!(all[0], (1, true, 7, 0, 2, 100, vec![1, 2]));
        assert_eq!(all[1], (1, true, 8, 0, 1, 110, vec![3]));
        assert_eq!(all[2], (2, false, 9, 4, 6, 50, vec![8, 9]));
        for n in 0..b.len() {
            assert!(payloads(&b[..n], |_| ()).is_none());
        }
    }
}
