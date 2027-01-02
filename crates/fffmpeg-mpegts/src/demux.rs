//! MPEG-2 transport stream demuxer.
use crate::es::{self, find_start_code};
use crate::psi::{self, Pmt, PmtStream, SectionBuf};
use fffmpeg_core::h26x;
use fffmpeg_core::options::flag_enabled;
use fffmpeg_core::{
    rescale, CodecId, CodecParameters, Demuxer, Error, Input, MediaType, Metadata, Options, Packet, ProbeData,
    Rational, Result, Stream,
};
use std::collections::VecDeque;

pub const TS_TIME_BASE: Rational = Rational { num: 1, den: 90000 };
pub(crate) const WRAP: i64 = 1 << 33;
/// How much of the input `open` may look at to find the stream parameters.
const PROBE_BYTES: u64 = 5 << 20;
const PROBE_TICKS: i64 = 5 * 90000;
/// Upper bound for one access unit / PES packet held in memory.
const MAX_UNIT: usize = 64 << 20;

// ---------------------------------------------------------------------------------
// Packet size detection / format probe
// ---------------------------------------------------------------------------------

/// Best `(packet_size, offset_of_first_packet, consecutive_hits)` for a buffer.
fn detect_packet_size(buf: &[u8]) -> Option<(usize, usize, usize)> {
    const ENOUGH: usize = 16;
    let mut best: Option<(usize, usize, usize)> = None;
    for &(size, prefix) in &[(188usize, 0usize), (192, 4), (204, 0)] {
        // Earliest position that starts a convincing run of sync bytes for this size.
        let mut found: Option<(usize, usize)> = None;
        for off in 0..buf.len() {
            if buf[off] != 0x47 {
                continue;
            }
            let mut hits = 0;
            let mut p = off;
            while p < buf.len() && buf[p] == 0x47 && hits < ENOUGH {
                hits += 1;
                p += size;
            }
            // Long runs, or shorter ones that reach the end of the buffer.
            let complete = hits >= ENOUGH || (hits >= 2 && p >= buf.len());
            if complete && found.is_none_or(|(_, h)| hits > h) {
                found = Some((off, hits));
                if hits >= ENOUGH {
                    break;
                }
            }
            if off >= 3 * size && found.is_some() {
                break;
            }
        }
        if let Some((off, hits)) = found {
            if best.is_none_or(|(_, _, h)| hits > h) {
                let start = if off >= prefix { off - prefix } else { off + size - prefix };
                best = Some((size, start, hits));
            }
        }
    }
    best
}

pub fn probe(p: &ProbeData) -> u32 {
    let buf = &p.buf[..p.buf.len().min(64 * 1024)];
    match detect_packet_size(buf) {
        Some((size, start, hits)) => {
            let expected = (buf.len().saturating_sub(start)) / size;
            if hits >= 8 && start < 4096 {
                100
            } else if hits >= 5 {
                60
            } else if hits >= 3 && hits + 1 >= expected {
                30
            } else {
                0
            }
        }
        None => 0,
    }
}

// ---------------------------------------------------------------------------------
// Timestamps
// ---------------------------------------------------------------------------------

/// Unwraps 33-bit timestamps into a monotonic timeline.
#[derive(Clone, Debug, Default)]
pub(crate) struct Clock {
    pub(crate) reference: Option<i64>,
    /// The next timestamp is taken as the first value not (much) before `reference`.
    pub(crate) forward: bool,
    pub(crate) first: Option<i64>,
    pub(crate) last: i64,
}

impl Clock {
    fn unwrap(&mut self, raw: i64) -> i64 {
        let v = match self.reference {
            // (a file that begins in the last minute before the counter starts over begins before zero)
            None if raw >= WRAP - 60 * 90_000 => raw - WRAP,
            None => raw,
            Some(r) => {
                if self.forward {
                    let floor = r - 60 * 90000;
                    raw + (floor - raw + WRAP - 1).div_euclid(WRAP) * WRAP
                } else {
                    raw + (r - raw + WRAP / 2).div_euclid(WRAP) * WRAP
                }
            }
        };
        self.forward = false;
        v
    }
    /// Unwrap the timestamps of one PES header and advance the reference.
    pub(crate) fn pes(&mut self, pts: Option<i64>, dts: Option<i64>) -> (Option<i64>, Option<i64>) {
        let d = dts.or(pts).map(|t| self.unwrap(t));
        if let Some(d) = d {
            self.reference = Some(d);
            if self.first.is_none() {
                self.first = Some(d);
            }
            self.last = d;
        }
        let p = match (pts, dts) {
            (Some(p), Some(_)) => Some(self.unwrap(p)),
            (Some(_), None) => d,
            _ => None,
        };
        (p, if dts.is_some() { d } else { p })
    }
}

/// `ts + samples / sample_rate` in 90 kHz units without accumulating rounding errors:
/// the timestamp is advanced on the grid of whole frames and keeps its offset to that grid.
fn add_samples(ts: i64, samples: u32, sample_rate: u32) -> i64 {
    if sample_rate == 0 || samples == 0 {
        return ts;
    }
    let frame = Rational::new(samples as i64, sample_rate as i64).reduced();
    let m = frame.num * 90000;
    if m % frame.den == 0 {
        return ts + m / frame.den;
    }
    let old = rescale(ts, TS_TIME_BASE, frame);
    let old_ts = rescale(old, frame, TS_TIME_BASE);
    rescale(old + 1, frame, TS_TIME_BASE) + (ts - old_ts)
}

// ---------------------------------------------------------------------------------
// PES header
// ---------------------------------------------------------------------------------

struct PesHead {
    header_len: usize,
    pts: Option<i64>,
    dts: Option<i64>,
    payload_len: Option<usize>,
}

enum PesParse {
    Done(PesHead),
    More,
    Bad,
}

#[inline]
pub(crate) fn read_ts(b: &[u8]) -> i64 {
    (((b[0] >> 1) & 7) as i64) << 30
        | (b[1] as i64) << 22
        | ((b[2] >> 1) as i64) << 15
        | (b[3] as i64) << 7
        | (b[4] >> 1) as i64
}

fn parse_pes(d: &[u8]) -> PesParse {
    if d.len() < 6 {
        let n = d.len().min(3);
        return if d[..n] == [0u8, 0, 1][..n] { PesParse::More } else { PesParse::Bad };
    }
    if d[0] != 0 || d[1] != 0 || d[2] != 1 {
        return PesParse::Bad;
    }
    let sid = d[3];
    let plen = u16::from_be_bytes([d[4], d[5]]) as usize;
    // program_stream_map, padding, private_stream_2, ECM, EMM, directory, DSMCC, H.222.1 type E
    if matches!(sid, 0xBC | 0xBE | 0xBF | 0xF0 | 0xF1 | 0xFF | 0xF2 | 0xF8) {
        if sid == 0xBE {
            return PesParse::Bad;
        }
        return PesParse::Done(PesHead {
            header_len: 6,
            pts: None,
            dts: None,
            payload_len: (plen > 0).then_some(plen),
        });
    }
    if d.len() < 9 {
        return PesParse::More;
    }
    if d[6] & 0xC0 != 0x80 {
        return PesParse::Bad;
    }
    let flags = d[7];
    let hl = d[8] as usize;
    if d.len() < 9 + hl {
        return PesParse::More;
    }
    let mut pts = None;
    let mut dts = None;
    if flags & 0x80 != 0 && hl >= 5 {
        pts = Some(read_ts(&d[9..14]));
        if flags & 0x40 != 0 && hl >= 10 {
            dts = Some(read_ts(&d[14..19]));
        }
    }
    PesParse::Done(PesHead {
        header_len: 9 + hl,
        pts,
        dts,
        payload_len: (plen > 0).then(|| plen.saturating_sub(3 + hl)),
    })
}

// ---------------------------------------------------------------------------------
// Elementary streams
// ---------------------------------------------------------------------------------

/// Parameter sets of an H.264 or H.265 picture, which become the extradata, and what the
/// sequence header says.
fn h26x_headers(p: &mut CodecParameters, hevc: bool, data: &[u8]) -> Option<es::VideoInfo> {
    if hevc {
        let (mut extra, mut info) = (Vec::new(), None);
        for nal in h26x::annexb_nals(data) {
            let t = nal.first().map_or(0, |h| h >> 1 & 63);
            if (32..=34).contains(&t) {
                extra.extend_from_slice(&[0, 0, 0, 1]);
                extra.extend_from_slice(nal);
                if t == 33 && info.is_none() {
                    info = es::parse_hevc_sps(nal).ok();
                }
            }
        }
        p.extradata = if info.is_some() { extra } else { return None };
        return info;
    }
    let cfg = h26x::AvcConfig::from_annexb(data)?;
    let sps = h26x::parse_h264_sps(cfg.sps.first()?).ok()?;
    p.extradata = cfg.to_annexb();
    let mut vi = es::VideoInfo {
        width: sps.width,
        height: sps.height,
        sar: sps.sar,
        color: sps.color,
        profile: Some(sps.profile as i32),
        level: Some(sps.level as i32),
        ..Default::default()
    };
    // These profiles only allow 8-bit 4:2:0 (bit depth 0 = not known here).
    if matches!(sps.profile, 66 | 77 | 88 | 100) {
        vi.chroma_format_idc = 1;
        vi.bit_depth = 8;
    }
    if let Some((units, scale)) = sps.timing {
        vi.frame_rate = Rational::new(scale as i64, units as i64 * 2).reduced();
    }
    Some(vi)
}

/// Fill in the parameters of an H.264 or H.265 stream from the Annex B parameter sets in its
/// extradata.
pub fn describe_video(p: &mut CodecParameters) {
    let sets = p.extradata.clone();
    let hevc = p.codec_id == CodecId::Hevc;
    if hevc || p.codec_id == CodecId::H264 {
        if let Some(vi) = h26x_headers(p, hevc, &sets) {
            apply(p, &vi);
        }
    }
}

fn apply(p: &mut CodecParameters, vi: &es::VideoInfo) {
    p.width = vi.width;
    p.height = vi.height;
    if vi.frame_rate.num > 0 && vi.frame_rate.den > 0 {
        p.frame_rate = vi.frame_rate;
    }
    p.field_order = vi.field_order;
    if let Some(color) = vi.color {
        p.color = color;
    }
    if vi.sar.0 > 0 && vi.sar.1 > 0 {
        p.sar = Rational::new(vi.sar.0 as i64, vi.sar.1 as i64);
    }
    p.profile = vi.profile;
    p.level = vi.level;
    use fffmpeg_core::PixelFormat::*;
    p.pix_fmt = match (vi.chroma_format_idc, vi.bit_depth) {
        (0, 8) => Some(Gray8),
        (1, 8) => Some(Yuv420p),
        (2, 8) => Some(Yuv422p),
        (3, 8) => Some(Yuv444p),
        (1, 10) => Some(Yuv420p10le),
        (2, 10) => Some(Yuv422p10le),
        (3, 10) => Some(Yuv444p10le),
        (1, 12) => Some(Yuv420p12le),
        (2, 12) => Some(Yuv422p12le),
        (3, 12) => Some(Yuv444p12le),
        _ => None,
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Framing {
    H264,
    Hevc,
    Mpeg12,
    Mpeg4,
    Mpa,
    Adts,
    Ac3,
    Dts,
    Opus,
    /// One packet per PES.
    Whole,
    /// Private data of unknown content: decided from the first payload bytes.
    Sniff,
}

impl Framing {
    pub(crate) fn is_video(self) -> bool {
        matches!(self, Framing::H264 | Framing::Hevc | Framing::Mpeg12 | Framing::Mpeg4)
    }
}

#[derive(Clone, Copy, Debug)]
struct Mark {
    off: usize,
    pts: Option<i64>,
    dts: Option<i64>,
    pos: u64,
    rai: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PesState {
    /// Waiting for a payload unit start.
    Idle,
    Header,
    Payload,
}

/// What the framers need besides the elementary stream state.
pub(crate) struct Ctx<'a> {
    pub(crate) st: &'a mut Stream,
    pub(crate) out: &'a mut VecDeque<Packet>,
    pub(crate) clock: &'a mut Clock,
    pub(crate) probing: bool,
}

#[derive(Clone)]
pub(crate) struct Es {
    pub(crate) stream: usize,
    pub(crate) framing: Framing,
    last_cc: u8,
    state: PesState,
    hdr: Vec<u8>,
    pes_left: Option<usize>,
    buf: Vec<u8>,
    marks: VecDeque<Mark>,
    /// Do not run the framer before this many bytes are buffered.
    need: usize,
    // ---- video framer ----
    scan: usize,
    has_vcl: bool,
    au_key: bool,
    sei: Vec<usize>,
    frame_dur: i64,
    last_dts: Option<i64>,
    // ---- audio framer ----
    next_ts: Option<i64>,
    // ---- probing / seeking ----
    pub(crate) params_done: bool,
    /// The parameters of ADTS frames unlike the first ones.
    other_kind: Option<(u8, u8, u8)>,
    pub(crate) packets: u64,
    pub(crate) first_pts: Option<i64>,
    pub(crate) end_ts: Option<i64>,
    /// End of the latest audio frame whose timestamp came straight from a PES header
    /// (ffmpeg's duration estimate ignores the frames behind it in the same PES).
    pub(crate) pes_end_ts: Option<i64>,
    pub(crate) wait_key: bool,
    // ---- error tracking (`-fflags +discardcorrupt`) ----
    /// Transport packets of this PID were lost or flagged erroneous since the last emitted
    /// packet: the data being assembled is incomplete.
    damaged: bool,
    /// Drop packets assembled from damaged data instead of passing them on.
    discard_corrupt: bool,
    // ---- program streams ----
    /// Packets begin anywhere: nothing counts before the first start of an access unit.
    seeking: bool,
    /// The packets do not name the time of every picture: when the one with
    /// temporal_reference 0 of the group is shown, and the last one shown in it.
    group: Option<(i64, i64)>,
    fill_pts: bool,
}

impl Es {
    pub(crate) fn new(stream: usize, framing: Framing) -> Es {
        Es {
            stream,
            framing,
            last_cc: 0xFF,
            state: PesState::Idle,
            hdr: Vec::new(),
            pes_left: None,
            buf: Vec::new(),
            marks: VecDeque::new(),
            need: 0,
            scan: 0,
            has_vcl: false,
            au_key: false,
            sei: Vec::new(),
            frame_dur: 0,
            last_dts: None,
            next_ts: None,
            params_done: false,
            other_kind: None,
            packets: 0,
            first_pts: None,
            end_ts: None,
            pes_end_ts: None,
            wait_key: false,
            damaged: false,
            discard_corrupt: false,
            seeking: false,
            group: None,
            fill_pts: false,
        }
    }

    /// Forget all partially assembled data (after a seek).
    pub(crate) fn reset(&mut self) {
        self.last_cc = 0xFF;
        self.state = PesState::Idle;
        self.hdr.clear();
        self.pes_left = None;
        self.buf.clear();
        self.marks.clear();
        self.need = 0;
        self.scan = 0;
        self.has_vcl = false;
        self.au_key = false;
        self.sei.clear();
        self.last_dts = None;
        self.next_ts = None;
        self.wait_key = false;
        self.damaged = false;
        self.seeking = self.fill_pts;
        self.group = None;
    }

    /// An elementary stream of a program stream: its packets are cut without regard to the
    /// access units, and their timestamps belong to the first one that begins in them.
    pub(crate) fn of_program(stream: usize, framing: Framing) -> Es {
        Es { seeking: true, fill_pts: true, ..Es::new(stream, framing) }
    }

    /// The payload of one packet of a program stream.
    pub(crate) fn program_data(
        &mut self,
        mut data: &[u8],
        (pts, dts): (Option<i64>, Option<i64>),
        pos: u64,
        cx: &mut Ctx,
    ) {
        let (pts, dts) = cx.clock.pes(pts, dts);
        if self.framing.is_video() && self.seeking {
            let mut from = 0;
            let begins = loop {
                let Some(i) = find_start_code(data, from) else { return };
                let Some(&b) = data.get(i + 3) else { return };
                let start = match self.framing {
                    Framing::Mpeg12 => matches!(b, 0 | 0xb3 | 0xb8),
                    Framing::H264 => matches!(b & 31, 1 | 5..=7 | 9),
                    Framing::Hevc => matches!(b >> 1 & 63, 0..=35 | 39),
                    _ => matches!(b, 0xb0 | 0xb3 | 0xb5 | 0xb6 | 0..=0x2f),
                };
                if start {
                    break i;
                }
                from = i + 3;
            };
            data = &data[begins..];
            self.seeking = false;
        }
        if pts.is_some() && self.marks.len() < 1024 {
            self.marks.push_back(Mark { off: self.buf.len(), pts, dts, pos, rai: false });
        }
        self.pes_left = None;
        self.state = PesState::Payload;
        self.append(data, cx);
    }

    /// When a picture is shown whose packet does not say so: by its place in the group.
    fn place_in_group(&mut self, data: &[u8], pts: Option<i64>) -> Option<i64> {
        let (mut at, mut new) = (0, false);
        let number = loop {
            let i = find_start_code(data, at)?;
            match data.get(i + 3)? {
                0xb8 => new = true,
                0 => break i64::from(u16::from_be_bytes([*data.get(i + 4)?, *data.get(i + 5)?]) >> 6),
                _ => {}
            }
            at = i + 3;
        };
        if new {
            // it goes on after the last picture of the group before
            self.group = self.group.map(|(_, last)| (last + self.frame_dur, last));
        }
        let shown = pts.or_else(|| self.group.map(|g| g.0 + number * self.frame_dur))?;
        let first = shown - number * self.frame_dur;
        self.group = Some((first, self.group.map_or(shown, |g| g.1.max(shown))));
        Some(shown)
    }

    fn start_pes(&mut self, h: &PesHead, pos: u64, rai: bool, cx: &mut Ctx) {
        let (pts, dts) = cx.clock.pes(h.pts, h.dts);
        if self.marks.len() >= 1024 {
            self.marks.pop_front();
        }
        self.marks.push_back(Mark { off: self.buf.len(), pts, dts, pos, rai });
        self.pes_left = h.payload_len;
        self.state = PesState::Payload;
    }

    /// One transport packet payload of this PID.
    fn push(&mut self, payload: &[u8], pusi: bool, rai: bool, pos: u64, cx: &mut Ctx) {
        let mut data = payload;
        if pusi {
            if self.state == PesState::Payload && self.pes_left.is_some_and(|l| l > 0) {
                // The previous PES ended before its declared length.
                self.damaged = true;
            }
            if self.framing == Framing::Sniff && !self.buf.is_empty() {
                self.sniff(cx, true);
                if !matches!(self.framing, Framing::Sniff | Framing::Whole) {
                    self.feed_audio(cx, false);
                }
            }
            if self.framing == Framing::Whole {
                self.emit_whole(cx);
            }
            self.hdr.clear();
            match parse_pes(data) {
                PesParse::Done(h) => {
                    self.start_pes(&h, pos, rai, cx);
                    data = &data[h.header_len.min(data.len())..];
                }
                PesParse::More => {
                    self.hdr.extend_from_slice(data);
                    // Remember where the PES started for `start_pes`.
                    self.marks.push_back(Mark { off: usize::MAX, pts: None, dts: None, pos, rai });
                    self.state = PesState::Header;
                    return;
                }
                PesParse::Bad => {
                    self.state = PesState::Idle;
                    return;
                }
            }
        } else {
            match self.state {
                PesState::Idle => return,
                PesState::Payload => {}
                PesState::Header => {
                    self.hdr.extend_from_slice(data);
                    let (pos0, rai0) = match self.marks.back() {
                        Some(m) if m.off == usize::MAX => (m.pos, m.rai),
                        _ => (pos, rai),
                    };
                    match parse_pes(&self.hdr) {
                        PesParse::Done(h) => {
                            self.marks.retain(|m| m.off != usize::MAX);
                            self.start_pes(&h, pos0, rai0, cx);
                            let hdr = std::mem::take(&mut self.hdr);
                            self.append(&hdr[h.header_len.min(hdr.len())..], cx);
                            self.hdr = hdr;
                            self.hdr.clear();
                        }
                        PesParse::More => {
                            if self.hdr.len() > 512 {
                                self.marks.retain(|m| m.off != usize::MAX);
                                self.state = PesState::Idle;
                            }
                        }
                        PesParse::Bad => {
                            self.marks.retain(|m| m.off != usize::MAX);
                            self.state = PesState::Idle;
                        }
                    }
                    return;
                }
            }
        }
        self.append(data, cx);
    }

    fn append(&mut self, mut data: &[u8], cx: &mut Ctx) {
        if let Some(left) = self.pes_left {
            if data.len() >= left {
                data = &data[..left];
                self.buf.extend_from_slice(data);
                self.pes_left = None;
                if self.framing == Framing::Sniff {
                    self.sniff(cx, true);
                }
                if self.framing == Framing::Whole {
                    self.emit_whole(cx);
                    self.state = PesState::Idle;
                    return;
                }
                if !self.framing.is_video() {
                    // Bounded PES packets end here; anything else in the packet is stuffing.
                    self.state = PesState::Idle;
                }
                self.run(cx, false);
                return;
            }
            self.pes_left = Some(left - data.len());
        }
        self.buf.extend_from_slice(data);
        if self.buf.len() > MAX_UNIT && !self.framing.is_video() {
            // Unbounded PES of a data stream (or damaged audio): hand over what we have.
            match self.framing {
                Framing::Whole | Framing::Sniff => self.emit_whole(cx),
                _ => {
                    self.buf.clear();
                    self.marks.clear();
                }
            }
            self.state = PesState::Idle;
            return;
        }
        self.run(cx, false);
    }

    #[inline]
    fn run(&mut self, cx: &mut Ctx, flush: bool) {
        if self.buf.len() < self.need && !flush {
            return;
        }
        match self.framing {
            Framing::Whole => {}
            Framing::Sniff => {
                self.sniff(cx, flush);
                if !matches!(self.framing, Framing::Sniff | Framing::Whole) {
                    self.feed_audio(cx, flush);
                }
            }
            f if f.is_video() => self.feed_video(cx),
            _ => self.feed_audio(cx, flush),
        }
    }

    /// Identify the content of a private stream that the PMT does not describe.
    fn sniff(&mut self, cx: &mut Ctx, fin: bool) {
        use CodecId::*;
        let d = &self.buf[..];
        let mut decided: Option<(Framing, Option<CodecId>)> = None;
        // `Some(true)` = confirmed by a second frame header, `None` = need more data.
        let confirm = |size: usize, ok: &dyn Fn(&[u8]) -> bool, hdr: usize| -> Option<bool> {
            if d.len() == size && fin {
                Some(true)
            } else if d.len() >= size + hdr {
                Some(ok(&d[size..]))
            } else if fin {
                Some(false)
            } else {
                None
            }
        };
        if !cx.probing {
            decided = Some((Framing::Whole, None));
        } else if d.len() >= 12 {
            if let Some(h) = es::parse_ac3(d) {
                decided = Some((Framing::Ac3, Some(if h.eac3 { Eac3 } else { Ac3 })));
            } else if es::parse_dts_core(d).is_some() {
                decided = Some((Framing::Dts, Some(Dts)));
            } else if let Some(h) = es::parse_adts(d) {
                decided = confirm(h.frame_size, &|n| es::parse_adts(n).is_some(), 7).map(|ok| {
                    if ok {
                        (Framing::Adts, Some(Aac))
                    } else {
                        (Framing::Whole, None)
                    }
                });
            } else if let Some(h) = es::parse_mpa(d) {
                decided = confirm(h.frame_size, &|n| es::parse_mpa(n).is_some(), 4).map(|ok| {
                    if ok {
                        (Framing::Mpa, Some(Mp2))
                    } else {
                        (Framing::Whole, None)
                    }
                });
            } else {
                decided = Some((Framing::Whole, None));
            }
        } else if fin {
            decided = Some((Framing::Whole, None));
        }
        if let Some((f, codec)) = decided {
            self.framing = f;
            if let Some(c) = codec {
                cx.st.params.codec_id = c;
                cx.st.params.media_type = c.media_type();
            }
        }
    }

    /// End of input: emit whatever is complete.
    pub(crate) fn flush(&mut self, cx: &mut Ctx) {
        if self.framing == Framing::Sniff {
            self.sniff(cx, true);
        }
        match self.framing {
            Framing::Whole | Framing::Sniff => self.emit_whole(cx),
            f if f.is_video() => {
                self.feed_video(cx);
                if self.has_vcl && !self.buf.is_empty() {
                    let n = self.buf.len();
                    self.emit_video(n, cx);
                }
            }
            _ => self.feed_audio(cx, true),
        }
        self.buf.clear();
        self.marks.clear();
        self.state = PesState::Idle;
    }

    fn finish_packet(&mut self, mut pkt: Packet, cx: &mut Ctx) {
        pkt.stream_index = self.stream;
        pkt.time_base = TS_TIME_BASE;
        if std::mem::take(&mut self.damaged) && self.discard_corrupt {
            return;
        }
        if self.wait_key {
            if !pkt.key {
                return;
            }
            self.wait_key = false;
        }
        if self.first_pts.is_none() {
            self.first_pts = pkt.pts_or_dts();
        }
        if let Some(t) = pkt.pts_or_dts() {
            let end = t + pkt.duration;
            if self.end_ts.is_none_or(|e| end > e) {
                self.end_ts = Some(end);
            }
        }
        self.packets += 1;
        cx.out.push_back(pkt);
    }

    // ---- whole PES ----

    fn emit_whole(&mut self, cx: &mut Ctx) {
        let mark = self.marks.iter().copied().find(|m| m.off != usize::MAX);
        self.marks.retain(|m| m.off == usize::MAX);
        if self.buf.is_empty() {
            return;
        }
        let data = std::mem::take(&mut self.buf);
        let mut pkt = Packet::new(self.stream, data);
        pkt.key = true;
        if let Some(m) = mark {
            pkt.pts = m.pts;
            pkt.dts = m.dts;
            pkt.pos = Some(m.pos);
            if cx.st.params.media_type == MediaType::Video {
                pkt.key = m.rai;
            }
        }
        self.finish_packet(pkt, cx);
    }

    // ---- video ----

    fn feed_video(&mut self, cx: &mut Ctx) {
        if self.buf.len() > MAX_UNIT {
            // No access unit is this large: the stream is damaged, start over.
            self.buf.clear();
            self.marks.clear();
            self.sei.clear();
            self.scan = 0;
            self.has_vcl = false;
            self.au_key = false;
            self.state = PesState::Idle;
            return;
        }
        let need = match self.framing {
            Framing::Hevc | Framing::Mpeg12 => 3,
            _ => 2,
        };
        loop {
            let Some(i) = find_start_code(&self.buf, self.scan) else {
                self.scan = self.scan.max(self.buf.len().saturating_sub(2));
                break;
            };
            if i + 3 + need > self.buf.len() {
                self.scan = i;
                break;
            }
            let b0 = self.buf[i + 3];
            let b1 = self.buf[i + 4];
            // (starts a new access unit when the current one already has picture data, is picture data)
            let (boundary, vcl) = match self.framing {
                Framing::H264 => match b0 & 0x1F {
                    1 | 5 => (b1 & 0x80 != 0, true),
                    2..=4 => (false, true),
                    6..=9 | 14..=18 => (true, false),
                    _ => (false, false),
                },
                Framing::Hevc => {
                    let t = (b0 >> 1) & 0x3F;
                    match t {
                        0..=31 => (self.buf[i + 5] & 0x80 != 0, true),
                        32..=35 | 39 | 41..=44 | 48..=55 => (true, false),
                        _ => (false, false),
                    }
                }
                Framing::Mpeg12 => match b0 {
                    0x01..=0xAF => (false, true),
                    0xB7 => (false, false),
                    _ => (true, false),
                },
                _ => match b0 {
                    0xB6 => (true, true),
                    0xB1 => (false, false),
                    _ => (true, false),
                },
            };
            let mut i = i;
            if boundary && self.has_vcl {
                let four = matches!(self.framing, Framing::H264 | Framing::Hevc);
                let cut = if four && i > 0 && self.buf[i - 1] == 0 { i - 1 } else { i };
                if cut > 0 {
                    self.emit_video(cut, cx);
                    i -= cut;
                }
            }
            if vcl {
                self.has_vcl = true;
            }
            match self.framing {
                Framing::H264 => match b0 & 0x1F {
                    5 => self.au_key = true,
                    6 => self.sei.push(i + 3),
                    _ => {}
                },
                Framing::Hevc => {
                    if (16..=23).contains(&((b0 >> 1) & 0x3F)) {
                        self.au_key = true;
                    }
                }
                Framing::Mpeg12 => {
                    if b0 == 0x00 && (self.buf[i + 5] >> 3) & 7 == 1 {
                        self.au_key = true;
                    }
                }
                _ => {
                    if b0 == 0xB6 && b1 >> 6 == 0 {
                        self.au_key = true;
                    }
                }
            }
            self.scan = i + 3;
        }
    }

    /// Emit `buf[..cut]` as one access unit.
    fn emit_video(&mut self, cut: usize, cx: &mut Ctx) {
        // Size the next buffer like this access unit to avoid regrowing it.
        let mut rest = Vec::with_capacity((self.buf.len() - cut) + cut.min(1 << 22));
        rest.extend_from_slice(&self.buf[cut..]);
        let mut data = std::mem::replace(&mut self.buf, rest);
        data.truncate(cut);
        self.scan = self.scan.saturating_sub(cut);

        let mut mark = None;
        if let Some(m) = self.marks.front() {
            if m.off == 0 {
                mark = self.marks.pop_front();
            }
        }
        for m in self.marks.iter_mut() {
            if m.off != usize::MAX {
                m.off = m.off.saturating_sub(cut);
            }
        }
        while self.marks.len() >= 2 && self.marks[1].off == 0 {
            self.marks.remove(1);
        }

        let mut key = self.au_key;
        if self.framing == Framing::H264 && !key {
            key = self.sei.iter().any(|&s| h264_sei_has_recovery_point(&data[s.min(data.len())..]));
        }
        self.sei.clear();
        self.has_vcl = false;
        self.au_key = false;

        if cx.probing && !self.params_done {
            self.probe_video(&data, cx.st);
        }
        if self.frame_dur == 0 {
            let fr = cx.st.params.frame_rate;
            if fr.num > 0 && fr.den > 0 {
                self.frame_dur = 90_000 * fr.den / fr.num;
            }
        }
        let mut pkt = Packet::new(self.stream, data);
        pkt.key = key;
        pkt.duration = self.frame_dur;
        match mark {
            Some(m) => {
                pkt.pts = m.pts;
                pkt.dts = m.dts;
                pkt.pos = Some(m.pos);
                if pkt.dts.is_none() {
                    pkt.dts = self.last_dts.map(|d| d + self.frame_dur);
                }
            }
            None => pkt.dts = self.last_dts.map(|d| d + self.frame_dur),
        }
        if self.fill_pts && self.framing == Framing::Mpeg12 && self.frame_dur > 0 {
            pkt.pts = self.place_in_group(&pkt.data, pkt.pts);
        }
        self.last_dts = pkt.dts;
        self.finish_packet(pkt, cx);
    }

    fn probe_video(&mut self, data: &[u8], st: &mut Stream) {
        let p = &mut st.params;
        let mut info = None;
        match self.framing {
            Framing::H264 | Framing::Hevc => {
                let Some(vi) = h26x_headers(p, self.framing == Framing::Hevc, data) else { return };
                info = Some(vi);
            }
            Framing::Mpeg12 => {
                let mut from = 0;
                while let Some(i) = find_start_code(data, from) {
                    from = i + 3;
                    if data.get(i + 3) == Some(&0xB3) {
                        let Ok(vi) = es::parse_mpeg12_sequence(&data[i + 4..]) else { return };
                        // Headers up to the first GOP / picture start code.
                        let mut end = data.len();
                        let mut f = i + 4;
                        while let Some(j) = find_start_code(data, f) {
                            f = j + 3;
                            if matches!(data.get(j + 3), Some(&0xB8) | Some(&0x00)) {
                                end = j;
                                break;
                            }
                        }
                        p.extradata = data[i..end].to_vec();
                        if !vi.mpeg2 {
                            p.codec_id = CodecId::Mpeg1Video;
                        }
                        p.bit_rate = vi.bit_rate;
                        info = Some(vi);
                        break;
                    }
                }
            }
            _ => {
                let mut from = 0;
                while let Some(i) = find_start_code(data, from) {
                    from = i + 3;
                    match data.get(i + 3) {
                        Some(0x20..=0x2F) if info.is_none() => {
                            info = es::parse_mpeg4_vol(&data[i + 4..]).ok();
                        }
                        Some(0xB6) | Some(0xB3) => {
                            if info.is_some() {
                                p.extradata = data[..i].to_vec();
                            }
                            break;
                        }
                        _ => {}
                    }
                }
            }
        }
        let Some(vi) = info else { return };
        apply(p, &vi);
        self.params_done = true;
    }

    // ---- audio ----

    fn take_mark(&mut self, at: usize) -> Option<Mark> {
        let mut got = None;
        while let Some(m) = self.marks.front() {
            if m.off <= at {
                got = self.marks.pop_front();
            } else {
                break;
            }
        }
        got
    }

    fn feed_audio(&mut self, cx: &mut Ctx, flush: bool) {
        let mut head = 0usize;
        self.need = 0;
        loop {
            let d = &self.buf[head..];
            // (frame size, bytes to strip at the front, samples, sample rate)
            let (size, strip, samples, rate);
            match self.framing {
                Framing::Mpa => {
                    if d.len() < 4 {
                        break;
                    }
                    let Some(h) = es::parse_mpa(d) else {
                        head += resync(d, 0xFF);
                        continue;
                    };
                    if cx.probing && !self.params_done {
                        let p = &mut cx.st.params;
                        p.codec_id = [CodecId::Mp1, CodecId::Mp2, CodecId::Mp3][h.layer as usize - 1];
                        p.sample_rate = h.sample_rate;
                        p.channels = h.channels;
                        p.frame_size = h.samples;
                        p.bit_rate = h.bit_rate as u64;
                        self.params_done = true;
                    }
                    (size, strip, samples, rate) = (h.frame_size, 0, h.samples, h.sample_rate);
                }
                Framing::Adts => {
                    if d.len() < 7 {
                        break;
                    }
                    let Some(h) = es::parse_adts(d) else {
                        head += resync(d, 0xFF);
                        continue;
                    };
                    let pce = d.get(h.header_size..h.frame_size).and_then(fffmpeg_core::h26x::AacPce::of_frame);
                    if h.channel_config == 0 && !self.params_done && !flush && d.len() < h.frame_size {
                        // the frame says what the channels are
                        break;
                    }
                    let known = h.channel_config != 0 || pce.is_some();
                    if cx.probing && !self.params_done && (known || cx.st.params.extradata.is_empty()) {
                        let p = &mut cx.st.params;
                        p.sample_rate = h.sample_rate;
                        p.channels = if h.channel_config == 7 { 8 } else { h.channel_config as u16 };
                        p.frame_size = 1024;
                        p.profile = Some(h.object_type as i32 - 1);
                        p.extradata =
                            vec![(h.object_type << 3) | (h.sr_index >> 1), (h.sr_index << 7) | (h.channel_config << 3)];
                        if let Some(pce) = pce.filter(|_| h.channel_config == 0) {
                            p.extradata = pce.config(h.object_type, h.sr_index);
                            (p.channels, p.channel_mask) = (pce.channels as u16, pce.mask);
                        }
                        self.params_done = known;
                    }
                    // Another rate or other channels than at the start: the frame keeps its header,
                    // which tells the decoder (two frames that agree, not a damaged one).
                    let kind = |h: &es::AdtsHeader| (h.object_type, h.sr_index, h.channel_config);
                    let asc = |(o, r, c): (u8, u8, u8)| [(o << 3) | (r >> 1), (r << 7) | (c << 3)];
                    let first = cx.st.params.extradata.as_slice();
                    let next = d.get(h.frame_size..).and_then(es::parse_adts);
                    let known = self.other_kind == Some(kind(&h));
                    let other = first.len() == 2
                        && h.channel_config != 0
                        && first != asc(kind(&h)).as_slice()
                        && (known || next.is_some_and(|n| kind(&n) == kind(&h)));
                    if other {
                        self.other_kind = Some(kind(&h));
                    }
                    let strip_len = if other { 0 } else { h.header_size };
                    (size, strip, samples, rate) = (h.frame_size, strip_len, h.samples, h.sample_rate);
                }
                Framing::Ac3 => {
                    if d.len() < 8 {
                        if !(flush && d.len() >= 6) {
                            break;
                        }
                    }
                    let Some(h) = es::parse_ac3(d) else {
                        head += resync(d, 0x0B);
                        continue;
                    };
                    if cx.probing && !self.params_done && !h.dependent {
                        let p = &mut cx.st.params;
                        p.codec_id = if h.eac3 { CodecId::Eac3 } else { CodecId::Ac3 };
                        p.sample_rate = h.sample_rate;
                        p.channels = h.channels;
                        p.frame_size = h.samples;
                        p.bit_rate = h.bit_rate as u64;
                        self.params_done = true;
                    }
                    let mut total = h.frame_size;
                    if h.eac3 {
                        // Dependent substreams belong to the preceding independent frame.
                        let mut wait = false;
                        loop {
                            if d.len() < total + 6 {
                                wait = !flush;
                                break;
                            }
                            match es::parse_ac3(&d[total..]) {
                                Some(n) if n.eac3 && n.dependent => {
                                    if d.len() < total + n.frame_size {
                                        wait = !flush;
                                        break;
                                    }
                                    total += n.frame_size;
                                }
                                _ => break,
                            }
                        }
                        if wait {
                            self.need = head + total + 6;
                            break;
                        }
                    }
                    (size, strip, samples, rate) = (total, 0, h.samples, h.sample_rate);
                }
                Framing::Dts => {
                    if d.len() < 12 {
                        break;
                    }
                    let (mut total, smp, sr) = if let Some(h) = es::parse_dts_core(d) {
                        if cx.probing && !self.params_done {
                            let p = &mut cx.st.params;
                            p.sample_rate = h.sample_rate;
                            p.channels = h.channels;
                            p.frame_size = h.samples;
                            self.params_done = true;
                        }
                        (h.frame_size, h.samples, h.sample_rate)
                    } else if let Some(sz) = es::parse_dts_exss_size(d) {
                        (sz, 0, 0)
                    } else {
                        head += resync(d, 0x7F).min(resync(d, 0x64));
                        continue;
                    };
                    let mut wait = false;
                    loop {
                        if d.len() < total + 10 {
                            wait = !flush;
                            break;
                        }
                        match es::parse_dts_exss_size(&d[total..]) {
                            Some(sz) if smp != 0 => {
                                if d.len() < total + sz {
                                    wait = !flush;
                                    break;
                                }
                                total += sz;
                            }
                            _ => break,
                        }
                    }
                    if wait {
                        self.need = head + total + 10;
                        break;
                    }
                    (size, strip, samples, rate) = (total, 0, smp, sr);
                }
                _ => {
                    // Opus: control header + one packet.
                    if d.len() < 3 {
                        break;
                    }
                    if d[0] != 0x7F || d[1] & 0xE0 != 0xE0 {
                        head += resync(d, 0x7F);
                        continue;
                    }
                    let flags = d[1];
                    let mut i = 2;
                    let mut psize = 0usize;
                    let mut complete = false;
                    while i < d.len() {
                        psize += d[i] as usize;
                        i += 1;
                        if d[i - 1] != 0xFF {
                            complete = true;
                            break;
                        }
                    }
                    if !complete {
                        break;
                    }
                    if flags & 0x10 != 0 {
                        i += 2;
                    }
                    if flags & 0x08 != 0 {
                        i += 2;
                    }
                    if flags & 0x04 != 0 {
                        match d.get(i) {
                            Some(&l) => i += 1 + l as usize,
                            None => break,
                        }
                    }
                    if d.len() <= i {
                        break;
                    }
                    if !self.params_done {
                        self.params_done = true;
                    }
                    (size, strip, samples, rate) = (i + psize, i, es::opus_packet_samples(&d[i..]), 48000);
                }
            }
            if d.len() < size {
                self.need = head + size;
                break;
            }
            let data = d[strip.min(size)..size].to_vec();
            let mark = self.take_mark(head);
            let mut pkt = Packet::new(self.stream, data);
            pkt.key = true;
            let mut ts = self.next_ts;
            let mut from_pes = false;
            if let Some(m) = mark {
                pkt.pos = Some(m.pos);
                if m.pts.is_some() {
                    ts = m.pts;
                    from_pes = true;
                }
            }
            pkt.pts = ts;
            pkt.dts = ts;
            if rate > 0 {
                pkt.duration = (samples as i64 * 90000) / rate as i64;
                if let (true, Some(t)) = (from_pes, ts) {
                    let end = t + pkt.duration;
                    if self.pes_end_ts.is_none_or(|e| end > e) {
                        self.pes_end_ts = Some(end);
                    }
                }
                // Like ffmpeg: AAC timestamps continue on the exact sample grid, the other
                // codecs advance by the (rounded down) packet duration.
                self.next_ts = match self.framing {
                    Framing::Adts => ts.map(|t| add_samples(t, samples, rate)),
                    _ => ts.map(|t| t + pkt.duration),
                };
            }
            head += size;
            self.finish_packet(pkt, cx);
        }
        if head > 0 {
            self.buf.drain(..head.min(self.buf.len()));
            for m in self.marks.iter_mut() {
                if m.off != usize::MAX {
                    m.off = m.off.saturating_sub(head);
                }
            }
            self.need = self.need.saturating_sub(head);
        }
    }
}

/// Distance to the next candidate sync byte (at least 1).
fn resync(d: &[u8], sync: u8) -> usize {
    match d[1..].iter().position(|&b| b == sync) {
        Some(p) => p + 1,
        None => d.len().max(1),
    }
}

/// Does this H.264 SEI NAL unit (starting at its header byte, possibly followed by
/// further NAL units) contain a recovery point message?
fn h264_sei_has_recovery_point(d: &[u8]) -> bool {
    let end = find_start_code(d, 0).unwrap_or(d.len());
    if end < 2 {
        return false;
    }
    let rbsp = h26x::unescape_rbsp(&d[1..end]);
    let mut i = 0;
    while i + 1 < rbsp.len() {
        let mut ty = 0usize;
        while i < rbsp.len() && rbsp[i] == 0xFF {
            ty += 255;
            i += 1;
        }
        let Some(&b) = rbsp.get(i) else { break };
        ty += b as usize;
        i += 1;
        let mut size = 0usize;
        while i < rbsp.len() && rbsp[i] == 0xFF {
            size += 255;
            i += 1;
        }
        let Some(&b) = rbsp.get(i) else { break };
        size += b as usize;
        i += 1;
        if ty == 6 {
            return true;
        }
        i += size;
    }
    false
}

// ---------------------------------------------------------------------------------
// Stream description from the PMT
// ---------------------------------------------------------------------------------

fn stream_from_pmt(index: usize, s: &PmtStream, hdmv: bool) -> (Stream, Framing) {
    use CodecId::*;
    let mut reg: Option<[u8; 4]> = None;
    let mut lang = String::new();
    let mut desc_codec: Option<CodecId> = None;
    let mut extradata = Vec::new();
    let mut opus_channels = 0u8;
    let mut teletext = false;
    for (tag, body) in psi::descriptors(&s.descriptors) {
        match tag {
            0x05 if body.len() >= 4 && reg.is_none() => reg = Some([body[0], body[1], body[2], body[3]]),
            0x0A => {
                for l in body.chunks_exact(4) {
                    let code: String = l[..3].iter().filter(|c| c.is_ascii_alphabetic()).map(|&c| c as char).collect();
                    if code.len() == 3 {
                        if !lang.is_empty() {
                            lang.push(',');
                        }
                        lang.push_str(&code.to_ascii_lowercase());
                    }
                }
            }
            0x56 => {
                teletext = true;
                if body.len() >= 3 && lang.is_empty() {
                    lang = body[..3].iter().map(|&c| c as char).filter(|c| c.is_ascii_alphabetic()).collect();
                }
            }
            0x59 => {
                desc_codec = Some(DvbSubtitle);
                if body.len() >= 8 {
                    if lang.is_empty() {
                        lang = body[..3].iter().map(|&c| c as char).filter(|c| c.is_ascii_alphabetic()).collect();
                    }
                    extradata = vec![body[4], body[5], body[6], body[7], body[3]];
                }
            }
            0x6A => desc_codec = desc_codec.or(Some(Ac3)),
            0x7A => desc_codec = Some(Eac3),
            0x7B => desc_codec = desc_codec.or(Some(Dts)),
            0x7C => desc_codec = desc_codec.or(Some(Aac)),
            0x7F if body.len() >= 2 && body[0] == 0x80 => opus_channels = body[1],
            _ => {}
        }
    }
    let by_reg = |r: &[u8; 4]| -> Option<CodecId> {
        Some(match r {
            b"AC-3" => Ac3,
            b"EAC3" => Eac3,
            b"DTS1" | b"DTS2" | b"DTS3" => Dts,
            b"Opus" => Opus,
            b"HEVC" => Hevc,
            b"VC-1" => Vc1,
            _ => return None,
        })
    };
    let mut codec = match s.stream_type {
        0x01 => Mpeg1Video,
        0x02 => Mpeg2Video,
        0x03 | 0x04 => Mp2,
        0x0F => Aac,
        0x10 => Mpeg4,
        0x11 => Aac,
        0x1B => H264,
        0x24 => Hevc,
        0x33 => Vvc,
        0x15 => BinData,
        0x81 => Ac3,
        0x82 | 0x85 | 0x86 | 0x8A => Dts,
        0x83 => TrueHd,
        0x84 | 0x87 => Eac3,
        0x90 => HdmvPgs,
        0xA1 if hdmv => Eac3,
        0xA2 if hdmv => Dts,
        0xEA => Vc1,
        0x06 => desc_codec.or_else(|| reg.as_ref().and_then(by_reg)).unwrap_or(BinData),
        _ => Unknown,
    };
    if s.stream_type >= 0x80 && !hdmv {
        // User private types: a registration descriptor is more trustworthy.
        if let Some(c) = reg.as_ref().and_then(by_reg) {
            codec = c;
        }
    }
    let framing = match (codec, s.stream_type) {
        (H264, _) => Framing::H264,
        (Hevc, _) => Framing::Hevc,
        (Mpeg1Video | Mpeg2Video, _) => Framing::Mpeg12,
        (Mpeg4, _) => Framing::Mpeg4,
        (Mp2, _) => Framing::Mpa,
        (Aac, 0x0F) => Framing::Adts,
        (Ac3 | Eac3, _) => Framing::Ac3,
        (Dts, _) => Framing::Dts,
        (Opus, _) => Framing::Opus,
        (BinData, 0x06) if !teletext => Framing::Sniff,
        _ => Framing::Whole,
    };
    let mut params = CodecParameters::new(codec);
    params.codec_tag = s.stream_type as u32;
    if codec == Unknown || codec == BinData {
        params.media_type = MediaType::Data;
    }
    if codec == Opus {
        params.sample_rate = 48000;
        params.channels = opus_channels.clamp(1, 8) as u16;
        if opus_channels == 0 {
            params.channels = 2;
        }
        params.extradata = es::opus_head(params.channels as u8, 0);
    }
    if codec == DvbSubtitle {
        params.extradata = extradata;
    }
    let mut st = Stream::new(index, params, TS_TIME_BASE);
    st.id = s.pid as u64;
    if !lang.is_empty() {
        st.metadata.set("language", lang);
    }
    if teletext {
        st.metadata.set("codec", "dvb_teletext");
    } else if s.stream_type == 0x15 {
        st.metadata.set("codec", "timed_id3");
    } else if s.stream_type == 0x11 {
        st.metadata.set("codec", "aac_latm");
    }
    (st, framing)
}

// ---------------------------------------------------------------------------------
// The demuxer
// ---------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum PidKind {
    None,
    Pat,
    Sdt,
    Pmt(u16),
    Es(u16),
}

struct PmtState {
    program: u16,
    sec: SectionBuf,
    seen: bool,
}

pub struct TsDemuxer {
    input: Input,
    psize: usize,
    prefix: usize,
    data_start: u64,
    rd: Vec<u8>,
    rd_len: usize,
    /// File offset of the next packet to process (`rd[0]`).
    next_pos: u64,
    eof: bool,
    flushed: bool,
    pids: Vec<PidKind>,
    pat_sec: SectionBuf,
    sdt_sec: SectionBuf,
    pat_seen: bool,
    pmts: Vec<PmtState>,
    es: Vec<Es>,
    es_pids: Vec<u16>,
    streams: Vec<Stream>,
    metadata: Metadata,
    /// Tags of the services (SDT), by program number.
    programs: Vec<(u32, Metadata)>,
    queue: VecDeque<Packet>,
    clock: Clock,
    probing: bool,
    duration_us: Option<i64>,
    start_ts: Option<i64>,
    /// Duration known to a wrapper (HLS playlists).
    pub(crate) forced_duration_us: Option<i64>,
    /// Position of the last packet of the reference stream at or before the seek target.
    landing: Option<u64>,
    discard_corrupt: bool,
}

pub fn open(input: Input, opts: &Options) -> Result<Box<dyn Demuxer>> {
    Ok(Box::new(TsDemuxer::new(input, opts)?))
}

impl TsDemuxer {
    pub fn new(mut input: Input, opts: &Options) -> Result<TsDemuxer> {
        // `-fflags +discardcorrupt`: drop packets assembled across lost / erroneous
        // transport packets (ffmpeg's AV_PKT_FLAG_CORRUPT + AVFMT_FLAG_DISCARD_CORRUPT).
        let discard_corrupt = opts.get("fflags").is_some_and(|f| flag_enabled(f, "discardcorrupt"));
        let head = input.peek(64 * 1024)?;
        let (psize, start, _) = detect_packet_size(head)
            .ok_or_else(|| Error::invalid("not an MPEG transport stream (no sync bytes found)"))?;
        let prefix = if psize == 192 { 4 } else { 0 };
        input.skip(start as u64)?;
        let data_start = input.tell();
        let mut pids = vec![PidKind::None; 8192];
        pids[psi::PID_PAT as usize] = PidKind::Pat;
        pids[psi::PID_SDT as usize] = PidKind::Sdt;
        let mut d = TsDemuxer {
            input,
            psize,
            prefix,
            data_start,
            rd: vec![0u8; psize * 1400],
            rd_len: 0,
            next_pos: data_start,
            eof: false,
            flushed: false,
            pids,
            pat_sec: SectionBuf::default(),
            sdt_sec: SectionBuf::default(),
            pat_seen: false,
            pmts: Vec::new(),
            es: Vec::new(),
            es_pids: Vec::new(),
            streams: Vec::new(),
            metadata: Metadata::new(),
            programs: Vec::new(),
            queue: VecDeque::new(),
            clock: Clock::default(),
            probing: true,
            duration_us: None,
            start_ts: None,
            forced_duration_us: None,
            landing: None,
            discard_corrupt,
        };
        d.probe_streams()?;
        d.estimate_duration();
        Ok(d)
    }

    // ---- reading ----

    /// Read and process one block of transport packets. `false` at the end of the input.
    fn read_chunk(&mut self) -> Result<bool> {
        if self.eof {
            return Ok(false);
        }
        while self.rd_len < self.psize {
            let n = self.input.read(&mut self.rd[self.rd_len..])?;
            if n == 0 {
                self.eof = true;
                return Ok(false);
            }
            self.rd_len += n;
        }
        let rd = std::mem::take(&mut self.rd);
        let (psize, prefix, len) = (self.psize, self.prefix, self.rd_len);
        let mut o = 0;
        while o + psize <= len {
            if rd[o + prefix] != 0x47 {
                // Lost sync: look for two sync bytes one packet apart.
                let mut p = o + 1;
                loop {
                    if p + prefix >= len {
                        break;
                    }
                    if rd[p + prefix] == 0x47 && (p + prefix + psize >= len || rd[p + prefix + psize] == 0x47) {
                        break;
                    }
                    p += 1;
                }
                o = p.min(len);
                continue;
            }
            let pkt = &rd[o + prefix..o + prefix + 188];
            self.process(pkt, self.next_pos + o as u64);
            o += psize;
        }
        self.rd = rd;
        self.rd.copy_within(o..len, 0);
        self.rd_len = len - o;
        self.next_pos += o as u64;
        Ok(true)
    }

    #[inline]
    fn process(&mut self, pkt: &[u8], pos: u64) {
        let b1 = pkt[1];
        let pid = (((b1 & 0x1F) as usize) << 8) | pkt[2] as usize;
        let kind = self.pids[pid];
        if b1 & 0x80 != 0 {
            // transport_error_indicator: the packet is unusable and its PID has a hole now.
            if let PidKind::Es(i) = kind {
                self.es[i as usize].damaged = true;
            }
            return;
        }
        if kind == PidKind::None {
            return;
        }
        let b3 = pkt[3];
        if b3 & 0x10 == 0 || b3 & 0xC0 != 0 {
            // No payload, or scrambled.
            return;
        }
        let pusi = b1 & 0x40 != 0;
        let mut off = 4;
        let mut rai = false;
        let mut disc = false;
        if b3 & 0x20 != 0 {
            let afl = pkt[4] as usize;
            if afl > 0 {
                rai = pkt[5] & 0x40 != 0;
                disc = pkt[5] & 0x80 != 0;
            }
            off = 5 + afl;
            if off >= 188 {
                return;
            }
        }
        let payload = &pkt[off..];
        match kind {
            PidKind::Es(i) => {
                let es = &mut self.es[i as usize];
                let cc = b3 & 0x0F;
                if cc == es.last_cc && !disc {
                    // Duplicate packet.
                    return;
                }
                if es.last_cc != 0xFF && !disc && cc != (es.last_cc + 1) & 0x0F {
                    // Continuity counter jump: transport packets were lost.
                    es.damaged = true;
                }
                es.last_cc = cc;
                let mut cx = Ctx {
                    st: &mut self.streams[es.stream],
                    out: &mut self.queue,
                    clock: &mut self.clock,
                    probing: self.probing,
                };
                es.push(payload, pusi, rai, pos, &mut cx);
            }
            PidKind::Pat => {
                let mut secs = Vec::new();
                self.pat_sec.push(payload, pusi, |s| secs.push(s.to_vec()));
                for s in secs {
                    self.on_pat(&s);
                }
            }
            PidKind::Pmt(i) => {
                let mut secs = Vec::new();
                self.pmts[i as usize].sec.push(payload, pusi, |s| secs.push(s.to_vec()));
                for s in secs {
                    self.on_pmt(i as usize, &s);
                }
            }
            PidKind::Sdt => {
                if !self.probing {
                    return;
                }
                let mut secs = Vec::new();
                self.sdt_sec.push(payload, pusi, |s| secs.push(s.to_vec()));
                for s in secs {
                    if let Some(services) = psi::parse_sdt(&s) {
                        // Program tags, not container tags (ffmpeg shows them under
                        // the program and does not copy them on a remux).
                        for (id, provider, name) in services {
                            if self.programs.iter().any(|(p, _)| *p == id as u32) || self.programs.len() >= 256 {
                                continue;
                            }
                            let mut m = Metadata::new();
                            if !name.is_empty() {
                                m.set("service_name", name);
                            }
                            if !provider.is_empty() {
                                m.set("service_provider", provider);
                            }
                            self.programs.push((id as u32, m));
                        }
                    }
                }
            }
            PidKind::None => {}
        }
    }

    fn on_pat(&mut self, sec: &[u8]) {
        if !self.probing {
            return;
        }
        let Some(programs) = psi::parse_pat(sec) else { return };
        self.pat_seen = true;
        for (program, pid) in programs {
            if pid as usize >= 0x1FFF || pid < 0x10 {
                continue;
            }
            if self.pids[pid as usize] != PidKind::None {
                continue;
            }
            if self.pmts.len() >= 4096 {
                break;
            }
            self.pids[pid as usize] = PidKind::Pmt(self.pmts.len() as u16);
            self.pmts.push(PmtState { program, sec: SectionBuf::default(), seen: false });
        }
    }

    fn on_pmt(&mut self, idx: usize, sec: &[u8]) {
        if !self.probing {
            return;
        }
        let Some(pmt) = psi::parse_pmt(sec) else { return };
        if pmt.program != self.pmts[idx].program {
            return;
        }
        self.pmts[idx].seen = true;
        self.add_program(&pmt);
    }

    fn add_program(&mut self, pmt: &Pmt) {
        let hdmv = psi::descriptors(&pmt.program_info).any(|(t, b)| t == 0x05 && b.starts_with(b"HDMV"));
        for s in &pmt.streams {
            let pid = s.pid as usize;
            if pid >= 0x1FFF || self.pids[pid] != PidKind::None || self.es.len() >= 4096 {
                continue;
            }
            let (mut st, framing) = stream_from_pmt(self.streams.len(), s, hdmv);
            if self.pmts.len() > 1 {
                st.metadata.set("program", pmt.program.to_string());
            }
            self.pids[pid] = PidKind::Es(self.es.len() as u16);
            let mut es = Es::new(self.streams.len(), framing);
            es.discard_corrupt = self.discard_corrupt;
            self.es.push(es);
            self.es_pids.push(s.pid);
            self.streams.push(st);
        }
    }

    fn flush_all(&mut self) {
        if self.flushed {
            return;
        }
        self.flushed = true;
        for es in self.es.iter_mut() {
            let mut cx = Ctx {
                st: &mut self.streams[es.stream],
                out: &mut self.queue,
                clock: &mut self.clock,
                probing: self.probing,
            };
            es.flush(&mut cx);
        }
    }

    // ---- probing ----

    fn probe_complete(&self) -> bool {
        if !self.pat_seen || self.es.is_empty() || self.pmts.iter().any(|p| !p.seen) {
            return false;
        }
        self.es.iter().all(|e| {
            if e.framing == Framing::Whole {
                return true;
            }
            if e.framing == Framing::Sniff {
                // Sparse private data must not hold the probe back for long.
                return self.next_pos - self.data_start >= 512 * 1024;
            }
            if !e.params_done {
                return false;
            }
            // Without a coded frame rate, wait for a few frames to estimate it.
            !(e.framing.is_video() && self.streams[e.stream].params.frame_rate.num <= 0 && e.packets < 12)
        })
    }

    fn probe_streams(&mut self) -> Result<()> {
        loop {
            if self.probe_complete() {
                break;
            }
            let read = self.next_pos - self.data_start;
            let span = self.clock.first.map_or(0, |f| self.clock.last - f);
            // Give up when the limits are reached (keep going while nothing at all was found).
            if !self.es.is_empty() && (read >= PROBE_BYTES || span >= PROBE_TICKS) {
                break;
            }
            if read >= 4 * PROBE_BYTES {
                break;
            }
            if !self.read_chunk()? {
                self.flush_all();
                break;
            }
        }
        self.probing = false;
        if self.streams.is_empty() {
            return Err(Error::invalid("no streams found in the transport stream (missing PAT / PMT)"));
        }
        // Frame rate estimate from timestamps when the bitstream does not code one.
        for e in &self.es {
            let st = &mut self.streams[e.stream];
            st.start_time = e.first_pts;
            if e.framing.is_video() || st.params.media_type == MediaType::Video {
                if st.params.frame_rate.num > 0 {
                    continue;
                }
                let mut dts: Vec<i64> =
                    self.queue.iter().filter(|p| p.stream_index == e.stream).filter_map(|p| p.dts_or_pts()).collect();
                dts.sort_unstable();
                let min = dts.windows(2).map(|w| w[1] - w[0]).filter(|d| *d > 0).min();
                if let Some(d) = min {
                    st.params.frame_rate = match d {
                        3003 => Rational::new(30000, 1001),
                        3753 | 3754 => Rational::new(24000, 1001),
                        1501 | 1502 => Rational::new(60000, 1001),
                        _ => Rational::new(90000, d).reduced(),
                    };
                    // Packets demuxed before the rate was known get their duration now.
                    for p in self.queue.iter_mut().filter(|p| p.stream_index == e.stream && p.duration == 0) {
                        p.duration = d;
                    }
                }
            }
        }
        self.start_ts = self.es.iter().filter_map(|e| e.first_pts).min();
        Ok(())
    }

    /// Find the last timestamps by demuxing the tail of a seekable input.
    fn estimate_duration(&mut self) {
        let Some(size) = self.input.size() else { return };
        if !self.input.is_seekable() || size <= self.data_start {
            return;
        }
        let resume_pos = self.next_pos;
        let saved_es = self.es.clone();
        let saved_clock = self.clock.clone();
        let saved_queue = std::mem::take(&mut self.queue);
        let saved_eof = (self.eof, self.flushed);
        let saved_rd_len = self.rd_len;
        let saved_rd: Vec<u8> = self.rd[..self.rd_len].to_vec();

        // Like ffmpeg, which looks at the timestamps of the last PES packets: a stream ends
        // one frame after the start of its last PES.
        let end_of = |e: &Es| e.pes_end_ts.or(e.end_ts);
        let mut ends: Vec<Option<i64>> = saved_es.iter().map(end_of).collect();
        for window in [1u64 << 20, 6 << 20] {
            let tail = size.saturating_sub(window).max(self.data_start);
            let tail = self.data_start + (tail - self.data_start) / self.psize as u64 * self.psize as u64;
            if tail <= resume_pos {
                // The probe already got (nearly) there: just continue from where it stopped.
                self.es = saved_es.clone();
                self.clock = saved_clock.clone();
                self.rd[..saved_rd_len].copy_from_slice(&saved_rd);
                self.rd_len = saved_rd_len;
                self.next_pos = resume_pos;
                self.eof = saved_eof.0;
                self.flushed = saved_eof.1;
                if self.input.seek(resume_pos + saved_rd_len as u64).is_err() {
                    break;
                }
            } else {
                if self.jump(tail).is_err() {
                    break;
                }
                for e in self.es.iter_mut() {
                    e.reset();
                    e.end_ts = None;
                    e.pes_end_ts = None;
                }
                self.clock.reference = Some(saved_clock.last);
                self.clock.forward = true;
            }
            loop {
                match self.read_chunk() {
                    Ok(true) => self.queue.clear(),
                    _ => break,
                }
            }
            self.flush_all();
            self.queue.clear();
            for (i, e) in self.es.iter().enumerate() {
                if let Some(t) = end_of(e) {
                    if ends[i].is_none_or(|x| t > x) {
                        ends[i] = Some(t);
                    }
                }
            }
            let have_all = self.es.iter().enumerate().all(|(i, e)| e.framing == Framing::Whole || ends[i].is_some());
            if have_all || tail <= resume_pos {
                break;
            }
        }

        // Restore the state reached by the probe.
        self.es = saved_es;
        self.clock = saved_clock;
        self.queue = saved_queue;
        self.rd[..saved_rd_len].copy_from_slice(&saved_rd);
        self.rd_len = saved_rd_len;
        self.next_pos = resume_pos;
        self.eof = saved_eof.0;
        self.flushed = saved_eof.1;
        if self.input.seek(resume_pos + saved_rd_len as u64).is_err() {
            self.eof = true;
        }

        let mut max_end = None;
        for (i, e) in self.es.iter().enumerate() {
            if let (Some(start), Some(end)) = (e.first_pts, ends[i]) {
                if end > start {
                    self.streams[e.stream].duration = Some(end - start);
                    if max_end.is_none_or(|m| end > m) {
                        max_end = Some(end);
                    }
                }
            }
        }
        if let (Some(s), Some(e)) = (self.start_ts, max_end) {
            self.duration_us = Some(rescale(e - s, TS_TIME_BASE, Rational::MICROS));
        }
    }

    /// Continue reading at `pos` (a packet boundary), dropping buffered input.
    fn jump(&mut self, pos: u64) -> Result<()> {
        self.input.seek(pos)?;
        self.rd_len = 0;
        self.next_pos = pos;
        self.eof = false;
        self.flushed = false;
        Ok(())
    }

    fn restart_at(&mut self, pos: u64, reference: i64) -> Result<()> {
        self.jump(pos)?;
        for e in self.es.iter_mut() {
            e.reset();
        }
        self.queue.clear();
        self.clock.reference = Some(reference);
        self.clock.forward = false;
        Ok(())
    }

    /// Replace the byte source (used by the HLS demuxer when seeking between segments).
    pub(crate) fn replace_input(&mut self, input: Input, reference: i64) {
        self.input = input;
        self.rd_len = 0;
        self.next_pos = 0;
        self.eof = false;
        self.flushed = false;
        for e in self.es.iter_mut() {
            e.reset();
            if e.framing.is_video() {
                e.wait_key = true;
            }
        }
        self.queue.clear();
        self.clock.reference = Some(reference);
        self.clock.forward = false;
    }

    pub(crate) fn start_ts(&self) -> Option<i64> {
        self.start_ts
    }

    fn align(&self, pos: u64) -> u64 {
        let p = pos.max(self.data_start);
        self.data_start + (p - self.data_start) / self.psize as u64 * self.psize as u64
    }

    /// First PES timestamp of `pid` found at or after `pos`.
    fn ts_at(&mut self, pos: u64, pid: u16, hint: i64) -> Option<i64> {
        self.input.seek(pos).ok()?;
        let (psize, prefix) = (self.psize, self.prefix);
        let mut buf = vec![0u8; psize * 256];
        let mut scanned = 0usize;
        while scanned < (4 << 20) {
            let mut len = 0;
            while len < buf.len() {
                let n = self.input.read(&mut buf[len..]).ok()?;
                if n == 0 {
                    break;
                }
                len += n;
            }
            if len < psize {
                return None;
            }
            let mut o = 0;
            while o + psize <= len {
                let p = &buf[o + prefix..o + prefix + 188];
                o += psize;
                if p[0] != 0x47 {
                    // Positions are packet aligned; a lost sync here is not worth chasing.
                    continue;
                }
                let ppid = (((p[1] & 0x1F) as u16) << 8) | p[2] as u16;
                if ppid != pid || p[1] & 0x40 == 0 || p[3] & 0x10 == 0 {
                    continue;
                }
                let mut off = 4;
                if p[3] & 0x20 != 0 {
                    off = 5 + p[4] as usize;
                    if off >= 188 {
                        continue;
                    }
                }
                if let PesParse::Done(h) = parse_pes(&p[off..]) {
                    if let Some(t) = h.dts.or(h.pts) {
                        return Some(t + (hint - t + WRAP / 2).div_euclid(WRAP) * WRAP);
                    }
                }
            }
            scanned += len;
        }
        None
    }

    /// A packet aligned position whose timestamps are at or before `target` (90 kHz).
    fn find_pos(&mut self, target: i64, pid: u16) -> u64 {
        let size = self.input.size().unwrap_or(0);
        let start_ts = self.start_ts.unwrap_or(0);
        let dur = self.duration_us.map_or(0, |d| rescale(d, Rational::MICROS, TS_TIME_BASE));
        let mut lo = self.data_start;
        let mut hi = size;
        let span = (size - self.data_start).max(1);
        while hi > lo && hi - lo > self.psize as u64 * 1024 {
            let mid = self.align(lo + (hi - lo) / 2);
            if mid <= lo {
                break;
            }
            let hint = start_ts + ((mid - self.data_start) as i128 * dur as i128 / span as i128) as i64;
            match self.ts_at(mid, pid, hint) {
                Some(t) if t <= target => lo = mid,
                _ => hi = mid,
            }
        }
        lo
    }
}

impl Demuxer for TsDemuxer {
    fn streams(&self) -> &[Stream] {
        &self.streams
    }
    fn metadata(&self) -> &Metadata {
        &self.metadata
    }
    fn program_metadata(&self) -> &[(u32, Metadata)] {
        &self.programs
    }
    fn duration(&self) -> Option<i64> {
        self.forced_duration_us.or(self.duration_us)
    }

    fn read_packet(&mut self) -> Result<Packet> {
        loop {
            if let Some(p) = self.queue.pop_front() {
                return Ok(p);
            }
            if !self.read_chunk()? {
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
            return Err(Error::unsupported("cannot seek in a non-seekable transport stream"));
        }
        let start_ts = self.start_ts.unwrap_or(0);
        let target = fffmpeg_core::rescale(ts_us, Rational::MICROS, TS_TIME_BASE).max(start_ts);
        // Reference stream: the first video stream, else the first stream with timestamps.
        let ref_es = self
            .es
            .iter()
            .position(|e| e.framing.is_video() && e.first_pts.is_some())
            .or_else(|| self.es.iter().position(|e| e.first_pts.is_some()))
            .unwrap_or(0);
        let ref_stream = self.es[ref_es].stream;
        let pid = self.es_pids[ref_es];
        let mut best: Option<u64> = None;
        self.landing = None;
        for back in [0i64, 90000, 4 * 90000, 16 * 90000, 64 * 90000, i64::MAX / 4] {
            let from_ts = target.saturating_sub(back);
            let pos = if from_ts <= start_ts { self.data_start } else { self.find_pos(from_ts, pid) };
            self.restart_at(pos, from_ts.max(start_ts))?;
            'scan: loop {
                while let Some(p) = self.queue.pop_front() {
                    if p.stream_index != ref_stream {
                        continue;
                    }
                    if p.dts_or_pts().is_some_and(|t| t > target) {
                        break 'scan;
                    }
                    if p.pos.is_some() {
                        self.landing = p.pos;
                    }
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
            if best.is_some() || pos == self.data_start {
                break;
            }
        }
        let pos = best.unwrap_or(self.data_start);
        self.restart_at(pos, target)?;
        for e in self.es.iter_mut() {
            if e.framing.is_video() {
                e.wait_key = true;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clock_unwraps() {
        let mut c = Clock::default();
        let (p, d) = c.pes(Some(WRAP - 100), Some(WRAP - 200));
        assert_eq!((p, d), (Some(-100), Some(-200)));
        let (p, d) = c.pes(Some(50), None);
        assert_eq!((p, d), (Some(50), Some(50)));
        let (p, _) = c.pes(Some(WRAP - 10), None);
        assert_eq!(p, Some(-10));
        let mut c = Clock::default();
        assert_eq!(c.pes(Some(WRAP - 60 * 90_000 - 1), None).0, Some(WRAP - 60 * 90_000 - 1));
        assert_eq!(c.pes(Some(5), None).0, Some(WRAP + 5));
    }

    #[test]
    fn stable_audio_timestamps() {
        // The sequence ffmpeg produces for 44.1 kHz AAC.
        let mut t = 131110;
        let mut got = vec![];
        for _ in 0..4 {
            t = add_samples(t, 1024, 44100);
            got.push(t);
        }
        assert_eq!(got, vec![133200, 135290, 137380, 139469]);
    }

    #[test]
    fn pes_header() {
        let mut h = vec![0, 0, 1, 0xE0, 0, 0, 0x80, 0xC0, 10];
        let enc = |t: i64, pre: u8| {
            vec![
                (pre << 4) | (((t >> 30) & 7) as u8) << 1 | 1,
                (t >> 22) as u8,
                (((t >> 15) & 0x7F) as u8) << 1 | 1,
                (t >> 7) as u8,
                ((t & 0x7F) as u8) << 1 | 1,
            ]
        };
        h.extend(enc(0x1_2345_6789, 3));
        h.extend(enc(0x1_0000_0001, 1));
        h.extend([1, 2, 3]);
        match parse_pes(&h) {
            PesParse::Done(p) => {
                assert_eq!(p.header_len, 19);
                assert_eq!(p.pts, Some(0x1_2345_6789));
                assert_eq!(p.dts, Some(0x1_0000_0001));
                assert_eq!(p.payload_len, None);
            }
            _ => panic!(),
        }
        assert!(matches!(parse_pes(&h[..12]), PesParse::More));
        assert!(matches!(parse_pes(&[1, 2, 3, 4, 5, 6, 7, 8, 9]), PesParse::Bad));
    }

    #[test]
    fn sei_recovery_point() {
        assert!(h264_sei_has_recovery_point(&[0x06, 0x06, 0x01, 0xC4, 0x80]));
        assert!(!h264_sei_has_recovery_point(&[0x06, 0x05, 0x01, 0xC4, 0x80]));
        assert!(h264_sei_has_recovery_point(&[0x06, 0x05, 0x01, 0xC4, 0x06, 0x01, 0xC4, 0x80, 0, 0, 1, 0x65]));
    }
}
