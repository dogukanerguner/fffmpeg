//! Container formats: raw MJPEG streams (concatenated JPEG pictures) and multipart JPEG.
use fffmpeg_core::{
    CodecId, CodecParameters, ColorInfo, ColorMatrix, ColorRange, Demuxer, Error, Input, Metadata, Muxer, Options,
    Output, Packet, ProbeData, Rational, Result, Stream,
};

use crate::decoder::probe_info;
use crate::huff::find_marker;

const CHUNK: usize = 256 * 1024;
/// Upper bound for a single picture (guards against endless growth on garbage input).
const MAX_FRAME: usize = 1 << 30;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum State {
    /// Looking for the next SOI.
    Soi,
    /// At a marker boundary inside a picture.
    Marker,
    /// Inside entropy coded data.
    Entropy,
}

/// Incremental splitter of a byte stream into JPEG pictures. It follows the marker
/// structure (segment lengths, entropy coded data) so embedded thumbnails and stuffed
/// bytes never cause false splits.
pub(crate) struct Splitter {
    state: State,
    pos: usize,
    start: usize,
}

impl Splitter {
    pub(crate) fn new() -> Splitter {
        Splitter { state: State::Soi, pos: 0, start: 0 }
    }

    /// Number of leading bytes of `buf` that can be discarded (garbage before a picture).
    fn discardable(&self) -> usize {
        if self.state == State::Soi {
            self.pos
        } else {
            0
        }
    }

    fn rebase(&mut self, n: usize) {
        self.pos -= n;
        self.start = self.start.saturating_sub(n);
    }

    /// Continue scanning `buf` (which only ever grows between calls, or is rebased).
    /// Returns the byte range of the next complete picture.
    pub(crate) fn advance(&mut self, buf: &[u8], eof: bool) -> Option<(usize, usize)> {
        let n = buf.len();
        loop {
            match self.state {
                State::Soi => {
                    let from = self.pos.min(n);
                    match buf[from..].windows(2).position(|w| w == [0xFF, 0xD8]) {
                        Some(i) => {
                            self.start = from + i;
                            self.pos = self.start + 2;
                            self.state = State::Marker;
                        }
                        None => {
                            // Keep a trailing 0xFF: the D8 may be in the next chunk.
                            self.pos = if n > from && buf[n - 1] == 0xFF { n - 1 } else { n.max(from) };
                            return None;
                        }
                    }
                }
                State::Marker => {
                    if self.pos + 2 > n {
                        return self.at_end(n, eof);
                    }
                    if buf[self.pos] != 0xFF {
                        self.pos += 1;
                        continue;
                    }
                    let m = buf[self.pos + 1];
                    match m {
                        0xFF | 0x00 => self.pos += 1,
                        0xD8 => {
                            // A new picture starts although the previous one never ended.
                            let r = (self.start, self.pos);
                            self.start = self.pos;
                            self.pos += 2;
                            return Some(r);
                        }
                        0xD9 => {
                            let r = (self.start, self.pos + 2);
                            self.pos += 2;
                            self.state = State::Soi;
                            return Some(r);
                        }
                        0xD0..=0xD7 | 0x01 => self.pos += 2,
                        _ => {
                            if self.pos + 4 > n {
                                return self.at_end(n, eof);
                            }
                            let len = u16::from_be_bytes([buf[self.pos + 2], buf[self.pos + 3]]) as usize;
                            self.pos += 2 + len.max(2);
                            if m == 0xDA {
                                self.state = State::Entropy;
                            }
                        }
                    }
                }
                State::Entropy => {
                    if self.pos >= n {
                        return self.at_end(n, eof);
                    }
                    match find_marker(buf, self.pos) {
                        Some((at, m)) if (0xD0..=0xD7).contains(&m) => self.pos = at + 2,
                        Some((at, _)) => {
                            self.pos = at;
                            self.state = State::Marker;
                        }
                        None => {
                            self.pos = if buf[n - 1] == 0xFF { n - 1 } else { n };
                            return self.at_end(n, eof);
                        }
                    }
                }
            }
        }
    }

    fn at_end(&mut self, n: usize, eof: bool) -> Option<(usize, usize)> {
        if eof && self.state != State::Soi && n > self.start + 4 {
            // Truncated final picture: hand over what is there.
            let r = (self.start, n);
            self.state = State::Soi;
            self.pos = n;
            return Some(r);
        }
        None
    }
}

pub(crate) struct MjpegDemuxer {
    input: Input,
    streams: Vec<Stream>,
    metadata: Metadata,
    buf: Vec<u8>,
    /// File offset of `buf[0]`.
    base: u64,
    eof: bool,
    splitter: Splitter,
    frame_no: i64,
    pending: Option<(Vec<u8>, u64)>,
}

impl MjpegDemuxer {
    fn next_picture(&mut self) -> Result<Option<(Vec<u8>, u64)>> {
        loop {
            if let Some((a, b)) = self.splitter.advance(&self.buf, self.eof) {
                let data = self.buf[a..b].to_vec();
                let pos = self.base + a as u64;
                self.buf.drain(..b);
                self.base += b as u64;
                self.splitter = Splitter::new();
                return Ok(Some((data, pos)));
            }
            let d = self.splitter.discardable();
            if d > 0 {
                self.buf.drain(..d);
                self.base += d as u64;
                self.splitter.rebase(d);
            }
            if self.eof {
                return Ok(None);
            }
            if self.buf.len() > MAX_FRAME {
                return Err(Error::invalid("mjpeg: picture exceeds the size limit"));
            }
            let len = self.buf.len();
            self.buf.resize(len + CHUNK, 0);
            let got = self.input.read(&mut self.buf[len..])?;
            self.buf.truncate(len + got);
            if got == 0 {
                self.eof = true;
            }
        }
    }

    fn restart(&mut self) -> Result<()> {
        self.input.seek(0)?;
        self.buf.clear();
        self.base = 0;
        self.eof = false;
        self.splitter = Splitter::new();
        self.frame_no = 0;
        self.pending = None;
        Ok(())
    }
}

pub(crate) fn open_mjpeg(input: Input, opts: &Options) -> Result<Box<dyn Demuxer>> {
    let rate = match opts.get("framerate").or_else(|| opts.get("r")) {
        Some(v) => Rational::parse(v)
            .filter(|r| r.num > 0 && r.den > 0)
            .ok_or_else(|| Error::arg(format!("mjpeg: invalid framerate '{v}'")))?,
        None => Rational::new(25, 1),
    };
    let mut d = MjpegDemuxer {
        input,
        streams: Vec::new(),
        metadata: Metadata::new(),
        buf: Vec::new(),
        base: 0,
        eof: false,
        splitter: Splitter::new(),
        frame_no: 0,
        pending: None,
    };
    let first = d.next_picture()?.ok_or_else(|| Error::invalid("mjpeg: no JPEG picture found"))?;
    let mut params = CodecParameters::new(CodecId::Mjpeg);
    if let Ok(info) = probe_info(&first.0) {
        params.width = info.width;
        params.height = info.height;
        params.pix_fmt = Some(info.pix_fmt);
    }
    params.frame_rate = rate;
    params.color = ColorInfo { range: ColorRange::Full, matrix: ColorMatrix::Bt601, ..ColorInfo::UNSPECIFIED };
    d.pending = Some(first);
    d.streams.push(Stream::new(0, params, rate.inv()));
    Ok(Box::new(d))
}

impl Demuxer for MjpegDemuxer {
    fn streams(&self) -> &[Stream] {
        &self.streams
    }
    fn metadata(&self) -> &Metadata {
        &self.metadata
    }
    fn read_packet(&mut self) -> Result<Packet> {
        let (data, pos) = match self.pending.take() {
            Some(p) => p,
            None => self.next_picture()?.ok_or(Error::Eof)?,
        };
        let mut pkt = Packet::new(0, data);
        pkt.pts = Some(self.frame_no);
        pkt.dts = Some(self.frame_no);
        pkt.duration = 1;
        pkt.time_base = self.streams[0].time_base;
        pkt.key = true;
        pkt.pos = Some(pos);
        self.frame_no += 1;
        Ok(pkt)
    }
    fn seek(&mut self, ts_us: i64) -> Result<()> {
        if !self.input.is_seekable() {
            return Err(Error::unsupported("mjpeg: cannot seek in a non-seekable input"));
        }
        // No index: restart and skip pictures (every picture is a keyframe).
        let target = fffmpeg_core::rational::rescale_floor(ts_us.max(0), Rational::MICROS, self.streams[0].time_base);
        self.restart()?;
        while self.frame_no < target {
            match self.next_picture()? {
                Some(_) => self.frame_no += 1,
                None => break,
            }
        }
        Ok(())
    }
}

/// Content probe for raw MJPEG streams.
pub(crate) fn probe_mjpeg(p: &ProbeData) -> u32 {
    let b = p.buf;
    if b.len() < 4 || b[0] != 0xFF || b[1] != 0xD8 || b[2] != 0xFF {
        return 0;
    }
    let ext = p.extension();
    if ext == "mjpg" || ext == "mjpeg" {
        return 99;
    }
    // Count pictures in the probe buffer: several concatenated pictures = a stream.
    let mut sp = Splitter::new();
    let mut count = 0;
    let mut off = 0;
    while let Some((_, end)) = sp.advance(&b[off..], false) {
        count += 1;
        off += end;
        sp = Splitter::new();
        if count >= 3 {
            break;
        }
    }
    match count {
        0 | 1 => 12,
        _ => 51,
    }
}

// ---------------------------------------------------------------------------------------

struct MjpegMuxer {
    out: Output,
}

pub(crate) fn create_mjpeg(out: Output, _opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(MjpegMuxer { out }))
}

fn check_single_mjpeg(streams: &[Stream], name: &str) -> Result<()> {
    if streams.len() != 1 || streams[0].params.codec_id != CodecId::Mjpeg {
        return Err(Error::arg(format!("{name}: exactly one mjpeg video stream is required")));
    }
    Ok(())
}

impl Muxer for MjpegMuxer {
    fn write_header(&mut self, streams: &[Stream], _metadata: &Metadata) -> Result<()> {
        check_single_mjpeg(streams, "mjpeg")
    }
    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        self.out.write(&packet.data)
    }
    fn write_trailer(&mut self) -> Result<()> {
        self.out.flush()
    }
}

struct MpjpegMuxer {
    out: Output,
    boundary: String,
}

pub(crate) fn create_mpjpeg(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    let boundary = opts.get("boundary_tag").unwrap_or("ffmpeg").to_string();
    if boundary.is_empty() || boundary.bytes().any(|b| b == b'\r' || b == b'\n') {
        return Err(Error::arg("mpjpeg: invalid boundary_tag"));
    }
    Ok(Box::new(MpjpegMuxer { out, boundary }))
}

impl Muxer for MpjpegMuxer {
    fn write_header(&mut self, streams: &[Stream], _metadata: &Metadata) -> Result<()> {
        check_single_mjpeg(streams, "mpjpeg")?;
        self.out.write(format!("--{}\r\n", self.boundary).as_bytes())
    }
    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        let head = format!("Content-type: image/jpeg\r\nContent-length: {}\r\n\r\n", packet.data.len());
        self.out.write(head.as_bytes())?;
        self.out.write(&packet.data)?;
        self.out.write(format!("\r\n--{}\r\n", self.boundary).as_bytes())
    }
    fn write_trailer(&mut self) -> Result<()> {
        self.out.flush()
    }
}
