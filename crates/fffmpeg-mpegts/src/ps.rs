//! Demuxer for program streams: ISO/IEC 11172-1 (MPEG-1 systems) and ISO/IEC 13818-1,
//! clause 2.5 (`.mpg`, `.vob`).
use crate::demux::{read_ts, Clock, Ctx, Es, Framing, TS_TIME_BASE, WRAP};
use crate::es::{self, find_start_code};
use fffmpeg_core::{
    flog, rescale, CodecId, CodecParameters, Demuxer, Error, Input, Metadata, Options, Packet, ProbeData, Rational,
    Result, Stream,
};
use std::collections::VecDeque;

/// How much of the input `open` looks at to find the streams.
const PROBE_BYTES: u64 = 5 << 20;
const PROBE_TICKS: i64 = 5 * 90_000;
const CHUNK: usize = 256 * 1024;

/// Packs that begin in the first bytes.
pub fn probe(p: &ProbeData) -> u32 {
    let d = p.buf;
    let (mut packs, mut packets, mut others, mut at) = (0u32, 0u32, 0u32, 0);
    while let Some(i) = find_start_code(d, at) {
        at = i + 3;
        let Some(&id) = d.get(i + 3) else { break };
        match id {
            0xba => {
                // the first bits of a pack of either kind
                match d.get(i + 4).map(|b| b >> 4) {
                    Some(2 | 4..=7) => packs += 1,
                    _ => others += 1,
                }
            }
            0xbd..=0xef if packs > 0 => {
                // what a packet holds is not looked at
                packets += 1;
                if let Some(n) = d.get(i + 4..i + 6) {
                    at = i + 6 + usize::from(u16::from_be_bytes([n[0], n[1]]));
                }
            }
            0xb9..=0xbc => {}
            _ => others += 1,
        }
        if at >= d.len() {
            break;
        }
    }
    match (packs, packets) {
        (0, _) | (_, 0) => 0,
        _ if others > packs + packets => 5,
        _ if d.starts_with(&[0, 0, 1, 0xba]) => 100,
        _ => 52,
    }
}

/// A subtitle or data packet of several sectors, which says in the beginning how long it is.
#[derive(Clone, Default)]
struct Joined {
    data: Vec<u8>,
    stamps: (Option<i64>, Option<i64>),
    pos: u64,
    /// PCM with more than 16 bits: `data` is then the beginning of a group that ends in the
    /// next packet.
    packing: Option<Packing>,
}

/// How PCM with more than 16 bits lies in a program stream: the upper 16 bits of four samples
/// (of two with one channel), then their lower bits.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Packing {
    Bits20,
    Bits24,
}

impl Packing {
    /// Samples of a channel until a group ends together with the last channel.
    fn moments(channels: usize) -> usize {
        if channels > 1 && channels % 2 == 1 {
            4
        } else {
            2
        }
    }

    /// Bytes of as many samples.
    fn block(self, channels: usize) -> usize {
        Packing::moments(channels) * channels * if self == Packing::Bits20 { 5 } else { 6 } / 2
    }

    /// Whole blocks as samples of 24 bits, one after the other.
    fn unpack(self, data: &[u8], channels: usize) -> Vec<u8> {
        let values = if channels == 1 { 2 } else { 4 };
        let group = values * if self == Packing::Bits20 { 5 } else { 6 } / 2;
        let mut out = Vec::with_capacity(data.len() / group * values * 3);
        for g in data.chunks_exact(group) {
            let (high, low) = g.split_at(values * 2);
            for (i, h) in high.chunks_exact(2).enumerate() {
                let l = match self {
                    Packing::Bits24 => low[i],
                    Packing::Bits20 if i % 2 == 0 => low[i / 2] & 0xf0,
                    Packing::Bits20 => low[i / 2] << 4,
                };
                out.extend_from_slice(&[h[0], h[1], l]);
            }
        }
        out
    }
}

pub struct PsDemuxer {
    input: Input,
    rd: Vec<u8>,
    /// The place in the file of `rd[0]`.
    base: u64,
    eof: bool,
    flushed: bool,
    es: Vec<Es>,
    joined: Vec<Joined>,
    /// stream_id, or 0xbd00 and the number within private_stream_1, of each of `es`.
    keys: Vec<u16>,
    streams: Vec<Stream>,
    /// stream_type by stream_id, if there is a program stream map.
    map: Vec<(u8, u8)>,
    metadata: Metadata,
    queue: VecDeque<Packet>,
    clock: Clock,
    probing: bool,
    start_ts: Option<i64>,
    duration_us: Option<i64>,
    landing: Option<u64>,
    warned: bool,
}

pub fn open(input: Input, _opts: &Options) -> Result<Box<dyn Demuxer>> {
    Ok(Box::new(PsDemuxer::new(input)?))
}

struct Head {
    pts: Option<i64>,
    dts: Option<i64>,
    /// Where the payload begins.
    len: usize,
}

/// The header of a packet behind its length field.
fn packet_head(d: &[u8]) -> Option<Head> {
    let mut h = Head { pts: None, dts: None, len: 0 };
    let first = *d.first()?;
    if first >> 6 == 2 {
        // MPEG-2
        let (flags, n) = (*d.get(1)?, usize::from(*d.get(2)?));
        let fields = d.get(3..3 + n)?;
        if flags & 0x80 != 0 {
            h.pts = Some(read_ts(fields.get(..5)?));
            if flags & 0x40 != 0 {
                h.dts = Some(read_ts(fields.get(5..10)?));
            }
        }
        h.len = 3 + n;
        return Some(h);
    }
    let mut at = d.iter().take_while(|b| **b == 0xff).count();
    if d.get(at)? >> 6 == 1 {
        at += 2;
    }
    match d.get(at)? >> 4 {
        2 => {
            h.pts = Some(read_ts(d.get(at..at + 5)?));
            at += 5;
        }
        3 => {
            h.pts = Some(read_ts(d.get(at..at + 5)?));
            h.dts = Some(read_ts(d.get(at + 5..at + 10)?));
            at += 10;
        }
        // (a packet that is nothing but filling has no more)
        _ => at += 1,
    }
    h.len = at.min(d.len());
    Some(h)
}

/// What a video stream is by its first start codes.
fn video_kind(d: &[u8]) -> Option<(Framing, CodecId)> {
    let mut at = 0;
    while let Some(i) = find_start_code(d, at) {
        at = i + 3;
        let (Some(&a), next) = (d.get(i + 3), d.get(i + 4)) else { break };
        match a {
            0xb3 | 0xb8 => return Some((Framing::Mpeg12, CodecId::Mpeg2Video)),
            0xb0 | 0xb5 | 0x20 => return Some((Framing::Mpeg4, CodecId::Mpeg4)),
            0x40 | 0x42 | 0x44 | 0x46 if next == Some(&1) => return Some((Framing::Hevc, CodecId::Hevc)),
            0x09 | 0x27 | 0x47 | 0x67 => return Some((Framing::H264, CodecId::H264)),
            _ => {}
        }
    }
    None
}

fn is_nav(s: &Stream) -> bool {
    s.params.codec_id == CodecId::DvdNav
}

impl PsDemuxer {
    pub fn new(input: Input) -> Result<PsDemuxer> {
        let mut d = PsDemuxer {
            base: input.tell(),
            input,
            rd: Vec::new(),
            eof: false,
            flushed: false,
            es: Vec::new(),
            joined: Vec::new(),
            keys: Vec::new(),
            streams: Vec::new(),
            map: Vec::new(),
            metadata: Metadata::new(),
            queue: VecDeque::new(),
            clock: Clock::default(),
            probing: true,
            start_ts: None,
            duration_us: None,
            landing: None,
            warned: false,
        };
        let begin = d.base;
        loop {
            let span = d.clock.first.map_or(0, |f| d.clock.last - f);
            let ready = !d.es.is_empty() && d.es.iter().all(|e| e.params_done || e.framing == Framing::Whole);
            let read = d.base - begin;
            if ready && (read >= PROBE_BYTES || span >= PROBE_TICKS) || read >= 4 * PROBE_BYTES {
                break;
            }
            if !d.read_chunk()? {
                d.flush_all();
                break;
            }
        }
        d.probing = false;
        if d.es.is_empty() {
            return Err(Error::invalid("no streams found in the program stream"));
        }
        for e in &d.es {
            d.streams[e.stream].start_time = e.first_pts;
        }
        d.start_ts = d.es.iter().filter_map(|e| e.first_pts).min();
        d.estimate_duration();
        Ok(d)
    }

    /// Read a block and take the whole packets in it apart. `false` at the end of the input.
    fn read_chunk(&mut self) -> Result<bool> {
        if self.eof {
            return Ok(false);
        }
        let have = self.rd.len();
        self.rd.resize(have + CHUNK, 0);
        let n = self.input.read(&mut self.rd[have..])?;
        self.rd.truncate(have + n);
        self.eof = n == 0;
        let rd = std::mem::take(&mut self.rd);
        let used = self.packets(&rd);
        self.rd = rd;
        self.rd.drain(..used);
        self.base += used as u64;
        Ok(!self.eof)
    }

    /// Goes through the packets in `d`; returns how many bytes are done with.
    fn packets(&mut self, d: &[u8]) -> usize {
        let mut at = 0;
        loop {
            let Some(i) = find_start_code(d, at) else {
                return if self.eof { d.len() } else { at.max(d.len().saturating_sub(3)) };
            };
            at = i;
            let Some(&id) = d.get(i + 3) else { return if self.eof { d.len() } else { at } };
            // (a pack header holds no start code: the search goes on behind its first bytes)
            if id < 0xbb {
                at += 4;
                continue;
            }
            let Some(n) = d.get(i + 4..i + 6) else { return if self.eof { d.len() } else { at } };
            let size = usize::from(u16::from_be_bytes([n[0], n[1]]));
            let body = i + 6;
            let end = if self.eof { (body + size).min(d.len()) } else { body + size };
            let Some(body) = d.get(body..end) else { return at };
            match id {
                0xbc => self.stream_map(body),
                0xbd | 0xc0..=0xef | 0xfd => self.packet(id, body, self.base + i as u64),
                0xbf if self.probing && body.len() == 980 && !self.streams.iter().any(is_nav) => {
                    // the navigation of a DVD: ffmpeg shows it as a stream, without packets
                    let mut st = Stream::new(self.streams.len(), CodecParameters::new(CodecId::DvdNav), TS_TIME_BASE);
                    st.id = 0x1bf;
                    self.streams.push(st);
                }
                _ => {}
            }
            at = end;
        }
    }

    fn stream_map(&mut self, d: &[u8]) {
        let two = |at: usize| d.get(at..at + 2).map(|b| usize::from(u16::from_be_bytes([b[0], b[1]])));
        let Some(info) = two(2) else { return };
        let Some(all) = two(4 + info) else { return };
        let mut at = 6 + info;
        let end = at + all;
        while at + 4 <= end.min(d.len()) {
            let (kind, id) = (d[at], d[at + 1]);
            if !self.map.iter().any(|m| m.0 == id) {
                self.map.push((id, kind));
            }
            at += 4 + two(at + 2).unwrap_or(0);
        }
    }

    fn packet(&mut self, id: u8, d: &[u8], pos: u64) {
        let Some(h) = packet_head(d) else { return };
        let mut data = &d[h.len..];
        if data.is_empty() {
            return;
        }
        let mut key = u16::from(id);
        let mut pcm = None;
        if id == 0xbd {
            // AC-3 may stand there as it is; else a byte says what it is
            let sub = data[0];
            let skip = match sub {
                0x0b if data.get(1) == Some(&0x77) => 0,
                0x20..=0x3f => 1,
                0x80..=0x8f | 0x98..=0x9f | 0xc0..=0xcf => 4,
                0xa0..=0xaf => {
                    pcm = data.get(4..7).map(|p| [p[0], p[1], p[2]]);
                    7
                }
                _ => return,
            };
            key = 0xbd00 | if skip == 0 { 0 } else { u16::from(sub) };
            data = data.get(skip..).unwrap_or(&[]);
            if data.is_empty() {
                return;
            }
        }
        let index = match self.keys.iter().position(|k| *k == key) {
            Some(i) => i,
            None => match self.found(key, data, pcm) {
                Some(i) => i,
                None => return,
            },
        };
        let es = &mut self.es[index];
        let mut cx = Ctx {
            st: &mut self.streams[es.stream],
            out: &mut self.queue,
            clock: &mut self.clock,
            probing: self.probing,
        };
        let subtitle = cx.st.params.codec_id == CodecId::DvdSubtitle;
        if !subtitle {
            if es.framing != Framing::Whole {
                es.program_data(data, (h.pts, h.dts), pos, &mut cx);
                return;
            }
            // PCM: one packet each
            let channels = usize::from(cx.st.params.channels.max(1));
            let (mut pts, _) = cx.clock.pes(h.pts, h.dts);
            let (bytes, samples) = match self.joined[index].packing {
                None => (channels * 2, data[..data.len() - data.len() % (channels * 2)].to_vec()),
                Some(packing) => {
                    let rest = &mut self.joined[index].data;
                    let block = packing.block(channels);
                    let early = (rest.len() * Packing::moments(channels) / block) as i64 * 90_000
                        / i64::from(cx.st.params.sample_rate.max(1));
                    pts = pts.map(|t| t - early);
                    rest.extend_from_slice(data);
                    let whole = rest.len() - rest.len() % block;
                    let samples = packing.unpack(&rest[..whole], channels);
                    rest.drain(..whole);
                    (channels * 3, samples)
                }
            };
            if samples.is_empty() {
                return;
            }
            let mut p = Packet::new(es.stream, samples);
            p.duration = (p.data.len() / bytes) as i64 * 90_000 / i64::from(cx.st.params.sample_rate.max(1));
            p.pts = pts.or(es.end_ts);
            (p.dts, p.pos, p.key, p.time_base) = (p.pts, Some(pos), true, TS_TIME_BASE);
            Self::done(es, p, &mut self.queue);
            return;
        }
        let j = &mut self.joined[index];
        if h.pts.is_some() || j.data.is_empty() {
            *j = Joined { data: Vec::new(), stamps: cx.clock.pes(h.pts, h.dts), pos, packing: None };
        }
        j.data.extend_from_slice(data);
        let size = j.data.get(..2).map_or(usize::MAX, |b| usize::from(u16::from_be_bytes([b[0], b[1]])));
        if j.data.len() >= size.max(4) {
            let j = std::mem::take(j);
            let mut p = Packet::new(es.stream, j.data);
            p.data.truncate(size.max(4));
            (p.pts, p.dts, p.pos, p.key, p.time_base) = (j.stamps.0, j.stamps.1, Some(j.pos), true, TS_TIME_BASE);
            Self::done(es, p, &mut self.queue);
        }
    }

    fn done(es: &mut Es, p: Packet, queue: &mut VecDeque<Packet>) {
        if let Some(t) = p.pts {
            es.first_pts = es.first_pts.or(Some(t));
            es.end_ts = Some(t + p.duration);
        }
        es.packets += 1;
        queue.push_back(p);
    }

    /// A new stream, if it can be told what it is.
    fn found(&mut self, key: u16, data: &[u8], pcm: Option<[u8; 3]>) -> Option<usize> {
        use CodecId::*;
        if !self.probing || self.es.len() >= 256 {
            return None;
        }
        let mapped = self.map.iter().find(|m| u16::from(m.0) == key).map(|m| m.1);
        let (framing, codec) = match key {
            0xe0..=0xef => match mapped {
                Some(1 | 2) => (Framing::Mpeg12, Mpeg2Video),
                Some(0x10) => (Framing::Mpeg4, Mpeg4),
                Some(0x1b) => (Framing::H264, H264),
                Some(0x24) => (Framing::Hevc, Hevc),
                _ => video_kind(data)?,
            },
            0xc0..=0xdf => {
                let adts = mapped == Some(0x0f)
                    || mapped.is_none() && {
                        let first = data.windows(4).position(|w| es::parse_mpa(w).is_some());
                        let adts = data.windows(7).position(|w| es::parse_adts(w).is_some());
                        adts.is_some_and(|a| first.is_none_or(|f| a < f))
                    };
                if adts {
                    (Framing::Adts, Aac)
                } else {
                    (Framing::Mpa, Mp2)
                }
            }
            0xbd00 | 0xbd80..=0xbd87 | 0xbdc0..=0xbdcf => (Framing::Ac3, Ac3),
            0xbd88..=0xbd8f | 0xbd98..=0xbd9f => (Framing::Dts, Dts),
            0xbd20..=0xbd3f => (Framing::Whole, DvdSubtitle),
            0xbda0..=0xbdaf => (Framing::Whole, if pcm?[1] >> 6 == 0 { PcmS16be } else { PcmS24be }),
            _ => return None,
        };
        let mut params = CodecParameters::new(codec);
        let mut joined = Joined::default();
        if matches!(codec, PcmS16be | PcmS24be) {
            let [_, form, _] = pcm?;
            // (20 bits lie in 24)
            let packing = match form >> 6 {
                0 => None,
                1 => Some(Packing::Bits20),
                2 => Some(Packing::Bits24),
                _ => {
                    if !std::mem::replace(&mut self.warned, true) {
                        flog::warning("mpeg", "PCM of an unknown sample size: left out");
                    }
                    return None;
                }
            };
            params.sample_rate = [48_000, 96_000, 44_100, 32_000][usize::from(form >> 4 & 3)];
            params.channels = u16::from(form & 7) + 1;
            params.bits_per_sample = if packing.is_some() { 24 } else { 16 };
            params.block_align = u32::from(params.channels) * params.bits_per_sample / 8;
            joined.packing = packing;
            params.bit_rate = u64::from(params.sample_rate) * u64::from(params.block_align) * 8;
        }
        let mut st = Stream::new(self.streams.len(), params, TS_TIME_BASE);
        // as ffprobe shows them
        st.id = u64::from(if key >= 0xbd00 { key & 0xff } else { 0x100 | key });
        self.es.push(Es::of_program(self.streams.len(), framing));
        self.joined.push(joined);
        self.keys.push(key);
        self.streams.push(st);
        Some(self.es.len() - 1)
    }

    fn flush_all(&mut self) {
        if std::mem::replace(&mut self.flushed, true) {
            return;
        }
        for es in &mut self.es {
            let mut cx = Ctx {
                st: &mut self.streams[es.stream],
                out: &mut self.queue,
                clock: &mut self.clock,
                probing: self.probing,
            };
            es.flush(&mut cx);
        }
    }

    fn jump(&mut self, pos: u64) -> Result<()> {
        self.input.seek(pos)?;
        (self.base, self.eof, self.flushed) = (pos, false, false);
        self.rd.clear();
        self.queue.clear();
        for (e, j) in self.es.iter_mut().zip(&mut self.joined) {
            e.reset();
            *j = Joined { packing: j.packing, ..Joined::default() };
        }
        Ok(())
    }

    /// Reads the end of a file one can seek in, for the last timestamps.
    fn estimate_duration(&mut self) {
        let Some(size) = self.input.size().filter(|_| self.input.is_seekable()) else { return };
        let end_of = |e: &Es| e.pes_end_ts.max(e.end_ts);
        let mut ends: Vec<Option<i64>> = self.es.iter().map(end_of).collect();
        if !self.eof {
            let saved = (self.es.clone(), self.clock.clone(), std::mem::take(&mut self.queue));
            let (rd, base, joined) = (std::mem::take(&mut self.rd), self.base, self.joined.clone());
            let next = base + rd.len() as u64;
            for window in [1u64 << 20, 6 << 20] {
                let from = size.saturating_sub(window).max(base);
                if self.jump(from).is_err() {
                    break;
                }
                for e in &mut self.es {
                    (e.end_ts, e.pes_end_ts) = (None, None);
                }
                (self.clock.reference, self.clock.forward) = (Some(saved.1.last), true);
                while let Ok(true) = self.read_chunk() {
                    self.queue.clear();
                }
                self.flush_all();
                for (end, e) in ends.iter_mut().zip(&self.es) {
                    *end = (*end).max(end_of(e));
                }
                if from == base || self.es.iter().all(|e| end_of(e).is_some()) {
                    break;
                }
            }
            (self.es, self.clock, self.queue) = saved;
            (self.rd, self.base, self.joined) = (rd, base, joined);
            self.flushed = false;
            self.eof = self.input.seek(next).is_err();
        }
        let mut last = None;
        for (e, end) in self.es.iter().zip(ends) {
            if let (Some(start), Some(end)) = (e.first_pts, end) {
                if end > start {
                    self.streams[e.stream].duration = Some(end - start);
                    last = last.max(Some(end));
                }
            }
        }
        if let (Some(s), Some(e)) = (self.start_ts, last) {
            self.duration_us = Some(rescale(e - s, TS_TIME_BASE, Rational::MICROS));
            for st in self.streams.iter_mut().filter(|s| is_nav(s)) {
                (st.start_time, st.duration) = (Some(s), Some(e - s));
            }
        }
    }

    /// The first decoding time of stream `key` behind `pos`, near `hint`.
    fn ts_at(&mut self, pos: u64, key: u16, hint: i64) -> Option<i64> {
        self.input.seek(pos).ok()?;
        let mut d = vec![0u8; 512 * 1024];
        let mut have = 0;
        while have < d.len() {
            match self.input.read(&mut d[have..]).ok()? {
                0 => break,
                n => have += n,
            }
        }
        let d = &d[..have];
        let mut at = 0;
        while let Some(i) = find_start_code(d, at) {
            let (Some(&id), Some(n)) = (d.get(i + 3), d.get(i + 4..i + 6)) else { break };
            at = i + 4;
            if !matches!(id, 0xbb..=0xef) {
                continue;
            }
            let body = d.get(i + 6..).unwrap_or(&[]);
            let body = &body[..body.len().min(usize::from(u16::from_be_bytes([n[0], n[1]])))];
            at = i + 6 + body.len();
            let Some(h) = packet_head(body).filter(|_| matches!(id, 0xbd | 0xc0..=0xef)) else { continue };
            let sub = body.get(h.len).map_or(0, |b| u16::from(*b));
            let mine = key == u16::from(id) || id == 0xbd && (key == 0xbd00 | sub || key == 0xbd00);
            if let (true, Some(t)) = (mine, h.dts.or(h.pts)) {
                return Some(t + (hint - t + WRAP / 2).div_euclid(WRAP) * WRAP);
            }
        }
        None
    }

    /// A place whose timestamps are not after `target`.
    fn find_pos(&mut self, target: i64, key: u16) -> u64 {
        let size = self.input.size().unwrap_or(0);
        let start = self.start_ts.unwrap_or(0);
        let length = self.duration_us.map_or(0, |d| rescale(d, Rational::MICROS, TS_TIME_BASE));
        let (mut lo, mut hi) = (0, size);
        while hi - lo > 128 * 1024 {
            let mid = lo + (hi - lo) / 2;
            let hint = start + (i128::from(mid) * i128::from(length) / i128::from(size.max(1))) as i64;
            match self.ts_at(mid, key, hint) {
                Some(t) if t <= target => lo = mid,
                _ => hi = mid,
            }
        }
        lo
    }
}

impl Demuxer for PsDemuxer {
    fn streams(&self) -> &[Stream] {
        &self.streams
    }
    fn metadata(&self) -> &Metadata {
        &self.metadata
    }
    fn duration(&self) -> Option<i64> {
        self.duration_us
    }

    fn read_packet(&mut self) -> Result<Packet> {
        loop {
            if let Some(p) = self.queue.pop_front() {
                return Ok(p);
            }
            if !self.read_chunk()? && self.queue.is_empty() {
                if self.flushed {
                    return Err(Error::Eof);
                }
                self.flush_all();
            }
        }
    }

    fn seek_landing(&self) -> Option<u64> {
        self.landing
    }

    fn seek(&mut self, ts_us: i64) -> Result<()> {
        if !self.input.is_seekable() || self.input.size().is_none() {
            return Err(Error::unsupported("cannot seek in a non-seekable program stream"));
        }
        let start = self.start_ts.unwrap_or(0);
        let target = rescale(ts_us, Rational::MICROS, TS_TIME_BASE).max(start);
        let timed = |e: &Es| e.first_pts.is_some();
        let video = self.es.iter().position(|e| e.framing.is_video() && timed(e));
        let Some(index) = video.or_else(|| self.es.iter().position(timed)) else { return self.jump(0) };
        let (stream, key) = (self.es[index].stream, self.keys[index]);
        let mut best = None;
        self.landing = None;
        for back in [0i64, 90_000, 4 * 90_000, 16 * 90_000, 64 * 90_000, i64::MAX / 4] {
            let from = target.saturating_sub(back);
            let pos = if from <= start { 0 } else { self.find_pos(from, key) };
            self.jump(pos)?;
            (self.clock.reference, self.clock.forward) = (Some(from.max(start)), false);
            'scan: loop {
                while let Some(p) = self.queue.pop_front() {
                    if p.stream_index != stream {
                        continue;
                    }
                    if p.dts_or_pts().is_some_and(|t| t > target) {
                        break 'scan;
                    }
                    self.landing = p.pos.or(self.landing);
                    if p.key && p.pos.is_some() && p.pts_or_dts().is_some_and(|t| t <= target) {
                        best = p.pos;
                    }
                }
                if !self.read_chunk()? {
                    if self.flushed {
                        break;
                    }
                    self.flush_all();
                }
            }
            if best.is_some() || pos == 0 {
                break;
            }
        }
        self.jump(best.unwrap_or(0))?;
        (self.clock.reference, self.clock.forward) = (Some(target), false);
        for e in &mut self.es {
            e.wait_key = e.framing.is_video();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deep_pcm() {
        // four samples: the upper 16 bits of all, then the lower ones
        let b = [1, 2, 3, 4, 5, 6, 7, 8, 0xa1, 0xb2, 0xc3, 0xd4];
        let all = Packing::Bits24.unpack(&b, 2);
        assert_eq!(all, [1, 2, 0xa1, 3, 4, 0xb2, 5, 6, 0xc3, 7, 8, 0xd4]);
        let all = Packing::Bits20.unpack(&b[..10], 2);
        assert_eq!(all, [1, 2, 0xa0, 3, 4, 0x10, 5, 6, 0xb0, 7, 8, 0x20]);
        assert_eq!((Packing::Bits24.block(2), Packing::Bits20.block(2)), (12, 10));
        // one channel: groups of two; three channels: they end together after four moments
        assert_eq!(Packing::Bits24.unpack(&[0, 1, 2, 3, 4, 5], 1), [0, 1, 4, 2, 3, 5]);
        assert_eq!((Packing::Bits24.block(1), Packing::Bits20.block(3), Packing::Bits24.block(6)), (6, 30, 36));
    }
}
