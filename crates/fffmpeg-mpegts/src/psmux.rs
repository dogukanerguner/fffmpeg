//! Program streams (`mpeg`, `vob`, `dvd`, `svcd`, `vcd`): packs of ISO/IEC 11172-1 and of
//! ISO/IEC 13818-1, clause 2.5.
//!
//! The file is a row of sectors of one size. Every sector is sent at a time of the system
//! clock, which goes on by what the sector takes at the multiplex rate, and to a stream whose
//! decoder buffer (its size is in the system header) has room for it.
use crate::demux::TS_TIME_BASE;
use crate::es;
use crate::mux::NalConv;
use fffmpeg_core::options::parse_size;
use fffmpeg_core::{
    flog, rescale, CodecId, Error, MediaType, Metadata, Muxer, Options, Output, Packet, Rational, Result, Stream,
};
use std::collections::VecDeque;

const WRAP_MASK: i64 = (1 << 33) - 1;
/// Before the first timestamp the decoder has this time to fill its buffers.
const PRELOAD: i64 = 45_000;
/// Nothing is sent longer than this before it is decoded.
const AHEAD: i64 = 63_000;
/// Packets wait for those of other streams until this much is there of one of them.
const MOST_QUEUED: usize = 16 << 20;
const MOST_SPAN: i64 = 90_000 * 4;
/// The rate of all streams together (bit/s) if one of them has no known rate.
const UNKNOWN_RATE: f64 = 838_860_800.0;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// MPEG-1 systems.
    Mpeg,
    Vcd,
    Vob,
    Svcd,
    Dvd,
}

impl Kind {
    fn mpeg2(self) -> bool {
        !matches!(self, Kind::Mpeg | Kind::Vcd)
    }
    fn name(self) -> &'static str {
        match self {
            Kind::Mpeg => "mpeg",
            Kind::Vcd => "vcd",
            Kind::Vob => "vob",
            Kind::Svcd => "svcd",
            Kind::Dvd => "dvd",
        }
    }
}

/// An access unit that waits, or that lies in the buffer of the decoder.
struct Unit {
    pts: i64,
    dts: i64,
    /// Bytes that are still to be sent; bytes in all.
    left: usize,
    size: usize,
    /// Nothing of it has been sent.
    fresh: bool,
    key: bool,
}

struct PsStream {
    id: u8,
    /// Within private_stream_1.
    sub: Option<u8>,
    codec: CodecId,
    media: MediaType,
    time_base: Rational,
    conv: Option<NalConv>,
    /// Rate (bit/s) if it is known, and size of the decoder buffer in bytes.
    rate: Option<f64>,
    room: usize,
    data: VecDeque<u8>,
    units: VecDeque<Unit>,
    /// Whole samples of PCM only: (bytes per sample, samples per second).
    pcm: Option<(usize, i64)>,
    /// What the decoder has not taken out yet: when it does, and the bytes.
    held: VecDeque<(i64, usize)>,
    holding: usize,
    started: bool,
    last_dts: Option<i64>,
}

pub struct PsMuxer {
    out: Output,
    kind: Kind,
    sector: usize,
    preload: i64,
    /// Multiplex rate in units of 50 bytes a second; 0 until it is known.
    rate: u32,
    asked_rate: Option<f64>,
    streams: Vec<PsStream>,
    /// System clock (90 kHz) in fractions, and when it was last written.
    clock: f64,
    packed: Option<i64>,
    /// Sectors since the last system header.
    since_header: usize,
    warned: bool,
    /// The clock jumped: MPEG-1 packs begin only then and now and then.
    jumped: bool,
}

/// Creates the muxer of `kind`.
fn create(kind: Kind, out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    let name = kind.name();
    let size = |key: &str| -> Result<Option<f64>> {
        let bad = |v: &str| Error::arg(format!("{name}: invalid value '{v}' for option '{key}'"));
        opts.get(key).map(|v| parse_size(v).map(|v| v as f64).ok_or_else(|| bad(v))).transpose()
    };
    let sector = match opts.get_parsed::<usize>("packetsize")?.unwrap_or(0) {
        0 => 2048,
        n if (64..=65_535).contains(&n) => n,
        n => return Err(Error::arg(format!("{name}: packetsize {n} is not in the range 64 - 65535"))),
    };
    let preload = match (opts.get_parsed::<f64>("muxpreload")?, opts.get_parsed::<f64>("preload")?) {
        (Some(s), _) => s * 90_000.0,
        (None, Some(us)) => us * 0.09,
        _ => PRELOAD as f64,
    };
    if !(0.0..=9e7).contains(&preload) {
        return Err(Error::arg(format!("{name}: invalid preload")));
    }
    Ok(Box::new(PsMuxer {
        out,
        kind,
        sector,
        preload: preload.round() as i64,
        rate: 0,
        asked_rate: size("muxrate")?.filter(|r| *r > 0.0),
        streams: Vec::new(),
        clock: 0.0,
        packed: None,
        since_header: 0,
        warned: false,
        jumped: true,
    }))
}

pub fn mpeg(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    create(Kind::Mpeg, out, opts)
}
pub fn vcd(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    create(Kind::Vcd, out, opts)
}
pub fn vob(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    create(Kind::Vob, out, opts)
}
pub fn svcd(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    create(Kind::Svcd, out, opts)
}
pub fn dvd(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    create(Kind::Dvd, out, opts)
}

/// A timestamp of 33 bits with its marker bits behind the four bits `prefix`.
fn stamp(out: &mut Vec<u8>, prefix: u8, t: i64) {
    let t = t & WRAP_MASK;
    out.push(prefix << 4 | ((t >> 30) as u8 & 7) << 1 | 1);
    out.extend_from_slice(&((t >> 14) as u16 | 1).to_be_bytes());
    out.extend_from_slice(&((t << 1) as u16 | 1).to_be_bytes());
}

/// The size of a decoder buffer as the headers have it: a scale bit and 13 bits.
fn bound(video: bool, room: usize) -> u16 {
    if video {
        1 << 13 | (room / 1024).min(0x1fff) as u16
    } else {
        (room / 128).min(0x1fff) as u16
    }
}

impl PsMuxer {
    fn pack_header(&self, out: &mut Vec<u8>) {
        let t = self.clock as i64 & WRAP_MASK;
        out.extend_from_slice(&[0, 0, 1, 0xba]);
        if self.kind.mpeg2() {
            // '01', three parts of the clock with markers, its extension (0), a marker
            let v = 1u64 << 46
                | (t as u64 >> 30) << 43
                | 1 << 42
                | (t as u64 >> 15 & 0x7fff) << 27
                | 1 << 26
                | (t as u64 & 0x7fff) << 11
                | 1 << 10
                | 1;
            out.extend_from_slice(&v.to_be_bytes()[2..]);
            let r = self.rate << 2 | 3;
            out.extend_from_slice(&r.to_be_bytes()[1..]);
            out.push(0xf8);
        } else {
            stamp(out, 2, t);
            let r = 1 << 23 | self.rate << 1 | 1;
            out.extend_from_slice(&r.to_be_bytes()[1..]);
        }
    }

    /// `only`: a Video CD has one for every stream.
    fn system_header(&self, out: &mut Vec<u8>, only: Option<usize>) {
        let listed = || self.streams.iter().enumerate().filter(|(i, _)| only.is_none_or(|o| o == *i)).map(|s| s.1);
        let audio = listed().filter(|s| s.media == MediaType::Audio).count().min(32) as u8;
        let video = listed().filter(|s| s.media == MediaType::Video).count().min(16) as u8;
        let mut entries: Vec<(u8, u16)> = Vec::new();
        if self.kind == Kind::Dvd {
            // all video and all audio streams, private streams 1 and 2
            let largest = |video: bool, least: usize| {
                let of = self.streams.iter().filter(|s| (s.media == MediaType::Video) == video);
                bound(video, of.map(|s| s.room).max().unwrap_or(least))
            };
            entries =
                vec![(0xb9, largest(true, 230 << 10)), (0xb8, largest(false, 4096)), (0xbd, 0), (0xbf, 1 << 13 | 2)];
        } else {
            for s in listed() {
                if !entries.iter().any(|e| e.0 == s.id) {
                    entries.push((s.id, bound(s.media == MediaType::Video, s.room)));
                }
            }
        }
        out.extend_from_slice(&[0, 0, 1, 0xbb]);
        out.extend_from_slice(&(6 + entries.len() as u16 * 3).to_be_bytes());
        out.extend_from_slice(&(1 << 23 | self.rate << 1 | 1).to_be_bytes()[1..]);
        let (fixed, locked) = match self.kind {
            Kind::Vcd => (1, 0xe0),
            Kind::Dvd => (0, 0xe0),
            _ => (0, 0x20),
        };
        out.extend_from_slice(&[audio << 2 | fixed, locked | video.max(u8::from(self.kind == Kind::Dvd)), 0]);
        *out.last_mut().expect("just written") = if self.kind == Kind::Dvd { 0x7f } else { 0xff };
        for (id, size) in entries {
            out.push(id);
            out.extend_from_slice(&(0xc000 | size).to_be_bytes());
        }
    }

    fn padding(&self, out: &mut Vec<u8>, size: usize) {
        // (6 bytes are the least that a padding packet takes)
        let n = size - 6;
        out.extend_from_slice(&[0, 0, 1, 0xbe]);
        out.extend_from_slice(&(n as u16).to_be_bytes());
        let from = out.len();
        out.resize(from + n, 0xff);
        if !self.kind.mpeg2() && n > 0 {
            out[from] = 0x0f;
        }
    }

    fn write(&mut self, sector: &[u8]) -> Result<()> {
        self.out.write(sector)?;
        self.clock += sector.len() as f64 * 90_000.0 / (f64::from(self.rate) * 50.0);
        self.since_header += 1;
        Ok(())
    }

    /// The first sector of a DVD unit: a place for navigation data, which is left empty.
    fn navigation(&mut self) -> Result<()> {
        let mut s = Vec::with_capacity(self.sector);
        self.pack_header(&mut s);
        self.system_header(&mut s, None);
        for (size, sub) in [(980u16, 0u8), (1018, 1)] {
            s.extend_from_slice(&[0, 0, 1, 0xbf]);
            s.extend_from_slice(&size.to_be_bytes());
            s.push(sub);
            s.resize(s.len() + usize::from(size) - 1, 0);
        }
        self.since_header = 0;
        self.write(&s)
    }

    /// A sector with a system header and nothing else, as the discs in the size of a CD have.
    fn lead(&mut self, i: usize) -> Result<()> {
        let only = (self.kind == Kind::Vcd).then_some(i);
        let mut s = Vec::with_capacity(self.sector);
        self.pack_header(&mut s);
        self.system_header(&mut s, only);
        let tail = self.tail(i);
        let Some(rest) = self.sector.checked_sub(s.len() + tail).filter(|n| *n >= 6) else { return Ok(()) };
        self.padding(&mut s, rest);
        s.resize(self.sector, 0);
        self.since_header = 0;
        self.packed = Some(self.clock as i64);
        self.write(&s)
    }

    /// Bytes at the end of a sector that stay zero: sound on a Video CD.
    fn tail(&self, i: usize) -> usize {
        if self.kind == Kind::Vcd && self.streams[i].media == MediaType::Audio {
            20
        } else {
            0
        }
    }

    /// One sector with data of stream `i`.
    fn send(&mut self, i: usize) -> Result<()> {
        let mpeg2 = self.kind.mpeg2();
        if self.kind == Kind::Vcd && !self.streams[i].started || self.kind == Kind::Svcd && self.packed.is_none() {
            self.lead(i)?;
        }
        let now = self.clock as i64;
        let video = self.streams[i].media == MediaType::Video;
        if self.kind == Kind::Dvd && self.sector == 2048 && video {
            let first = self.streams[i].units.front().is_some_and(|u| u.fresh && u.key);
            if first && self.streams.iter().take(i).all(|s| s.media != MediaType::Video) {
                self.navigation()?;
            }
        }
        let mut s = Vec::with_capacity(self.sector);
        // MPEG-1 has a pack only where the clock does not simply go on, and twice a second
        if mpeg2 || self.kind == Kind::Vcd || self.jumped || self.packed.is_none_or(|p| now - p > PRELOAD) {
            self.pack_header(&mut s);
            let first = self.packed.is_none();
            if !matches!(self.kind, Kind::Dvd | Kind::Vcd) && (first || mpeg2 && self.since_header >= 40) {
                self.system_header(&mut s, None);
                self.since_header = 0;
            }
            self.packed = Some(now);
            self.jumped = false;
        }
        let tail = self.tail(i);
        let st = &mut self.streams[i];
        // what begins in this packet gives it its timestamps: never more than one is needed
        let room = self.sector.saturating_sub(s.len() + 6 + tail);
        let extension = mpeg2 && !st.started;
        let private = match (st.sub, st.pcm) {
            (Some(0x20..=0x3f), _) => 1,
            (Some(_), None) => 4,
            (Some(_), Some(_)) => 7,
            _ => 0,
        };
        let head = |stamps: usize| {
            private + stamps + if mpeg2 { 4 + if extension { 3 } else { 0 } } else { usize::from(stamps == 0) }
        };
        let have = st.data.len();
        // The first unit that begins in a packet with a header for `stamps` bytes of them.
        let begins = |stamps: usize| -> Option<(usize, i64, i64)> {
            let fits = room.saturating_sub(head(stamps)).min(have);
            let mut at = 0;
            for u in &st.units {
                if u.fresh || st.pcm.is_some() {
                    return (at < fits).then_some((at, u.pts, u.dts));
                }
                at += u.left;
            }
            None
        };
        let begin = begins(10).or_else(|| begins(5).filter(|b| b.1 == b.2));
        let begin = begin.map(|(at, pts, dts)| match (st.pcm, st.units.front()) {
            // a packet of PCM begins with a sample wherever it is cut
            (Some((bytes, rate)), Some(u)) if u.left < u.size => {
                let t = u.pts + rescale(((u.size - u.left) / bytes) as i64, Rational::new(1, rate), TS_TIME_BASE);
                (0, t, t)
            }
            _ => (at, pts, dts),
        });
        let stamps = begin.map_or(0, |b| if b.1 == b.2 { 5 } else { 10 });
        let mut n = room.saturating_sub(head(stamps)).min(have);
        if let Some((bytes, _)) = st.pcm {
            n -= n % bytes;
        }
        if n == 0 {
            return Err(Error::arg(format!("{}: the packet size is too small", self.kind.name())));
        }
        // What is left of the sector is filled in the header, or by a packet if it is more.
        let spare = room - head(stamps) - n;
        let (stuffing, pad) = if spare > 16 { (0, spare) } else { (spare, 0) };
        s.extend_from_slice(&[0, 0, 1, st.id]);
        s.extend_from_slice(&((head(stamps) + stuffing + n) as u16).to_be_bytes());
        let put_stamps = |s: &mut Vec<u8>| {
            if let Some((_, pts, dts)) = begin {
                if pts == dts {
                    stamp(s, 2, pts);
                } else {
                    stamp(s, 3, pts);
                    stamp(s, 1, dts);
                }
            }
        };
        if mpeg2 {
            s.push(0x80);
            s.push([0, 0x80, 0xc0][stamps / 5] | u8::from(extension));
            s.push((stamps + if extension { 3 } else { 0 } + stuffing + 1) as u8);
            put_stamps(&mut s);
            if extension {
                s.push(0x10);
                s.extend_from_slice(&(0x4000 | bound(video, st.room)).to_be_bytes());
            }
            s.resize(s.len() + stuffing + 1, 0xff);
        } else {
            s.resize(s.len() + stuffing, 0xff);
            put_stamps(&mut s);
            if stamps == 0 {
                s.push(0x0f);
            }
        }
        if let Some(sub) = st.sub {
            s.push(sub);
            if let Some((bytes, rate)) = st.pcm {
                // units that begin here, where (behind these two bytes), 16 bits at 48 or 96 kHz
                let channels = (bytes / 2).clamp(1, 8) as u8;
                s.extend_from_slice(&[7, 0, 4, 0x0c, u8::from(rate == 96_000) << 4 | (channels - 1), 0x80]);
            } else if sub >= 0x80 {
                let mut at = 0;
                let count = st.units.iter().filter(|u| {
                    let here = u.fresh && at < n;
                    at += u.left;
                    here
                });
                let count = count.count().min(255) as u8;
                let first = begin.map_or(0, |b| b.0 as u16 + 1);
                s.push(count);
                s.extend_from_slice(&first.to_be_bytes());
            }
        }
        let (a, b) = st.data.as_slices();
        let cut = n.min(a.len());
        s.extend_from_slice(&a[..cut]);
        s.extend_from_slice(&b[..n - cut]);
        st.data.drain(..n);
        st.started = true;
        // the decoder holds the bytes until it decodes what they belong to
        let mut left = n;
        while left > 0 {
            let Some(u) = st.units.front_mut() else { break };
            let part = left.min(u.left);
            st.held.push_back((u.dts, part));
            st.holding += part;
            (u.left, u.fresh) = (u.left - part, false);
            left -= part;
            if u.left == 0 {
                st.units.pop_front();
            }
        }
        if pad > 0 {
            self.padding(&mut s, pad);
        }
        s.resize(s.len() + tail, 0);
        self.write(&s)
    }

    /// The payload that a sector has at most.
    fn payload(&self) -> usize {
        self.sector.saturating_sub(if self.kind.mpeg2() { 26 } else { 7 + if self.kind == Kind::Vcd { 32 } else { 0 } })
    }

    fn drain(&mut self, all: bool) -> Result<()> {
        if self.rate == 0 {
            self.settle();
        }
        loop {
            let full = self.payload();
            let waiting = |s: &PsStream| s.data.len() < full && matches!(s.media, MediaType::Audio | MediaType::Video);
            if !all && self.streams.iter().any(waiting) {
                let much = |s: &PsStream| {
                    let span = s.units.back().zip(s.units.front()).map_or(0, |(b, a)| b.dts - a.dts);
                    s.data.len() > MOST_QUEUED || span > MOST_SPAN
                };
                if !self.streams.iter().any(much) {
                    return Ok(());
                }
            }
            let now = self.clock as i64;
            for s in &mut self.streams {
                while let Some(&(_, n)) = s.held.front().filter(|h| h.0 <= now) {
                    s.held.pop_front();
                    s.holding -= n;
                }
            }
            // the stream whose next unit is due first, of those that have room and enough
            let next = |s: &PsStream| s.units.front().map(|u| u.dts);
            let ready = |s: &PsStream| {
                s.data.len() >= full || all || next(s).is_some_and(|t| t - now < AHEAD / 4) || s.data.len() > s.room / 2
            };
            let fits = |s: &PsStream| {
                s.holding + full.min(s.data.len()) <= s.room && next(s).is_some_and(|t| t - now <= AHEAD)
            };
            let order = |i: &usize| next(&self.streams[*i]).unwrap_or(i64::MAX);
            let some = || (0..self.streams.len()).filter(|&i| !self.streams[i].units.is_empty());
            let choice = some().filter(|&i| ready(&self.streams[i]) && fits(&self.streams[i])).min_by_key(order);
            if let Some(i) = choice {
                self.send(i)?;
                continue;
            }
            let Some(first) = some().min_by_key(order) else { return Ok(()) };
            let due = next(&self.streams[first]).unwrap_or(now);
            // wait until a decoder takes something out, or until the next unit may be sent
            let freed = self.streams.iter().filter_map(|s| s.held.front().map(|h| h.0));
            let soon = some().filter_map(|i| next(&self.streams[i]).map(|t| t - AHEAD));
            let then = freed.chain(soon).filter(|t| *t > now).min();
            match then {
                Some(t) if t < due => {
                    self.clock = t as f64;
                    self.jumped = true;
                }
                _ => {
                    if !self.warned {
                        let what = "a packet is larger than the decoder's buffer, or the multiplex rate is too low: ignoring the limits";
                        flog::warning(self.kind.name(), what);
                        self.warned = true;
                    }
                    self.send(first)?;
                }
            }
        }
    }

    /// The rate and the sizes that stand in the headers.
    fn settle(&mut self) {
        let count = self.streams.len().max(1) as f64;
        let sum: f64 = self.streams.iter().map(|s| s.rate.unwrap_or(UNKNOWN_RATE / count)).sum();
        let rate = self.asked_rate.unwrap_or(sum * 1.05 + 10_000.0);
        self.rate = (rate / 400.0).ceil().clamp(1.0, f64::from(0x3f_ffffu32)) as u32;
    }

    fn describe(st: &mut PsStream, data: &[u8]) {
        if matches!(st.codec, CodecId::Mpeg1Video | CodecId::Mpeg2Video) {
            let at = es::find_start_code(data, 0).filter(|i| data.get(i + 3) == Some(&0xb3));
            if let Some((rate, buffer)) = at.and_then(|i| es::mpeg12_limits(&data[i + 4..])) {
                st.rate = Some(rate);
                st.room = (buffer + 6 * 1024).max(8192);
            }
        } else if let (true, Some(h)) = (st.rate.is_none(), es::parse_mpa(data)) {
            st.rate = Some(f64::from(h.bit_rate));
        }
    }
}

impl Muxer for PsMuxer {
    fn time_base(&self, _stream: usize) -> Option<Rational> {
        Some(TS_TIME_BASE)
    }

    fn write_header(&mut self, streams: &[Stream], _metadata: &Metadata) -> Result<()> {
        use CodecId::*;
        let name = self.kind.name();
        // the next of its kind: MPEG audio, video, H.264, AC-3, DTS, PCM, subtitles
        let mut next = [0xc0u8, 0xe0, 0xe2, 0x80, 0x88, 0xa0, 0x20];
        let last = [0xdf, 0xef, 0xef, 0x87, 0x8f, 0xaf, 0x3f];
        for st in streams {
            let p = &st.params;
            let mut pcm = None;
            let group = match p.codec_id {
                Mp1 | Mp2 | Mp3 => 0,
                Ac3 => 3,
                Dts => 4,
                PcmS16be => {
                    if !matches!(p.sample_rate, 48_000 | 96_000) {
                        return Err(Error::unsupported(format!(
                            "{name}: Unsupported sampling rate {} for PCM; the rate must be 48000 or 96000",
                            p.sample_rate
                        )));
                    }
                    if !(1..=8).contains(&p.channels) {
                        return Err(Error::unsupported(format!("{name}: {} channels of PCM", p.channels)));
                    }
                    pcm = Some((usize::from(p.channels) * 2, i64::from(p.sample_rate)));
                    5
                }
                DvdSubtitle => 6,
                H264 => 2,
                _ if p.media_type == MediaType::Video => 1,
                _ if p.media_type == MediaType::Audio => {
                    return Err(Error::unsupported(format!(
                        "{name}: Unsupported audio codec. Must be one of mp1, mp2, mp3, pcm_s16be, ac3 or dts."
                    )))
                }
                other => return Err(Error::unsupported(format!("{name}: codec {other} cannot be stored"))),
            };
            while self.streams.iter().any(|s| s.sub.unwrap_or(s.id) == next[group]) {
                next[group] += 1;
            }
            if next[group] > last[group] {
                return Err(Error::arg(format!("{name}: too many streams of one kind")));
            }
            let number = next[group];
            let private = group >= 3;
            let video = p.media_type == MediaType::Video;
            let rate = match pcm {
                Some((bytes, rate)) => Some((bytes as i64 * rate * 8) as f64),
                None if !video && p.bit_rate > 0 => Some(p.bit_rate as f64),
                _ => None,
            };
            self.streams.push(PsStream {
                id: if private { 0xbd } else { number },
                sub: private.then_some(number),
                codec: p.codec_id,
                media: p.media_type,
                time_base: st.time_base,
                conv: matches!(p.codec_id, H264 | Hevc)
                    .then(|| NalConv::new(p.codec_id, &p.extradata))
                    .filter(|_| fffmpeg_core::h26x::is_mp4_extradata(&p.extradata)),
                rate: rate.or((!video && p.media_type != MediaType::Audio).then_some(3000.0)),
                room: if video { 230 << 10 } else { [4 << 10, 16 << 10][usize::from(group == 6)] },
                data: VecDeque::new(),
                units: VecDeque::new(),
                pcm,
                held: VecDeque::new(),
                holding: 0,
                started: false,
                last_dts: None,
            });
        }
        if self.streams.is_empty() {
            return Err(Error::arg(format!("{name}: no streams to mux")));
        }
        Ok(())
    }

    fn write_packet(&mut self, pkt: &Packet) -> Result<()> {
        let preload = self.preload;
        let Some(st) = self.streams.get_mut(pkt.stream_index) else {
            return Err(Error::arg(format!("{}: packet for unknown stream {}", self.kind.name(), pkt.stream_index)));
        };
        if pkt.data.is_empty() {
            return Ok(());
        }
        let known = pkt.time_base.num != 0 && pkt.time_base.den != 0;
        let tb = if known { pkt.time_base } else { st.time_base };
        let conv = |t: i64| rescale(t, tb, TS_TIME_BASE) + preload;
        let dts = match pkt.dts.or(pkt.pts) {
            Some(t) => conv(t),
            None => st.last_dts.unwrap_or(preload),
        };
        let pts = pkt.pts.map_or(dts, conv);
        st.last_dts = Some(dts + rescale(pkt.duration, tb, TS_TIME_BASE));
        let converted = st.conv.as_ref().map(|c| {
            let (mut out, mut ranges) = (Vec::new(), Vec::new());
            c.convert(&pkt.data, pkt.key, &mut out, &mut ranges);
            out
        });
        let data = converted.as_deref().unwrap_or(&pkt.data);
        if self.rate == 0 && st.units.is_empty() {
            Self::describe(st, data);
        }
        let mut size = data.len();
        if let Some((bytes, _)) = st.pcm {
            size -= size % bytes;
        }
        if size > 0 {
            st.data.extend(&data[..size]);
            st.units.push_back(Unit { pts, dts, left: size, size, fresh: true, key: pkt.key });
        }
        // (the first clock is the preload before the first packet)
        if self.packed.is_none() {
            let first = self.streams.iter().filter_map(|s| s.units.front()).map(|u| u.dts).min();
            self.clock = first.map_or(0, |t| t - preload) as f64;
        }
        self.drain(false)
    }

    fn write_trailer(&mut self) -> Result<()> {
        self.drain(true)?;
        self.out.flush()
    }
}
