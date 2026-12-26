//! Native FLAC container: demuxer and muxer.
use super::{
    is_sync, lookup_final_streaminfo, parse_frame_header, FrameHeader, StreamFingerprint, StreamInfo, MAX_FRAME_HEADER,
    STREAMINFO_SIZE,
};
use crate::id3;
use crate::util::{build_vorbis_comment, crc16, crc16_update, parse_vorbis_comment, VENDOR};
use fffmpeg_core::{
    rescale, CodecId, CodecParameters, Demuxer, Error, Input, Metadata, Muxer, Options, Output, Packet, ProbeData,
    Rational, Result, SampleFormat, Stream,
};

/// Parse the body of a PICTURE metadata block.
fn parse_picture(d: &[u8]) -> Option<id3::Picture> {
    let be32 = |o: usize| d.get(o..o + 4).map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as usize);
    let pic_type = be32(0)?;
    let mime_len = be32(4)?;
    let mime = d.get(8..8usize.checked_add(mime_len)?)?;
    let mut o = 8 + mime_len;
    let desc_len = be32(o)?;
    let desc = d.get(o + 4..(o + 4).checked_add(desc_len)?)?;
    o += 4 + desc_len + 16;
    let data_len = be32(o)?;
    let data = d.get(o + 4..(o + 4).checked_add(data_len)?)?;
    Some(id3::Picture {
        mime: String::from_utf8_lossy(mime).into_owned(),
        pic_type: pic_type.min(255) as u8,
        description: String::from_utf8_lossy(desc).into_owned(),
        data: data.to_vec(),
    })
}

/// Build a PICTURE metadata block body.
fn build_picture(pic: &id3::Picture, depth: u32) -> Vec<u8> {
    let (w, h) = pic.sniff().map_or((0, 0), |(_, w, h)| (w as u32, h as u32));
    let mut b = Vec::with_capacity(pic.data.len() + pic.mime.len() + pic.description.len() + 32);
    b.extend_from_slice(&(pic.pic_type as u32).to_be_bytes());
    b.extend_from_slice(&(pic.mime.len() as u32).to_be_bytes());
    b.extend_from_slice(pic.mime.as_bytes());
    b.extend_from_slice(&(pic.description.len() as u32).to_be_bytes());
    b.extend_from_slice(pic.description.as_bytes());
    b.extend_from_slice(&w.to_be_bytes());
    b.extend_from_slice(&h.to_be_bytes());
    b.extend_from_slice(&depth.to_be_bytes());
    b.extend_from_slice(&0u32.to_be_bytes());
    b.extend_from_slice(&(pic.data.len() as u32).to_be_bytes());
    b.extend_from_slice(&pic.data);
    b
}

/// Content probe: `fLaC` marker, optionally behind ID3v2 tags.
pub fn probe(p: &ProbeData) -> u32 {
    let off = id3::id3v2_prefix_len(p.buf);
    match p.buf.get(off..off + 4) {
        Some(b"fLaC") if off == 0 => 100,
        Some(b"fLaC") => 90,
        _ => 0,
    }
}

/// Stream parameters for a FLAC stream described by `info`.
pub fn codec_parameters(info: &StreamInfo) -> CodecParameters {
    let fmt = if info.bits_per_sample <= 16 { SampleFormat::S16 } else { SampleFormat::S32 };
    let mut p = CodecParameters::audio(CodecId::Flac, info.sample_rate, info.channels as u16, fmt);
    p.bits_per_sample = info.bits_per_sample as u32;
    p.extradata = info.to_bytes().to_vec();
    if info.min_block_size == info.max_block_size {
        p.frame_size = info.max_block_size as u32;
    }
    p
}

pub struct FlacDemuxer {
    input: Input,
    /// Attached pictures not yet delivered.
    pending_pics: std::collections::VecDeque<Packet>,
    streams: Vec<Stream>,
    metadata: Metadata,
    info: StreamInfo,
    /// Offset of the first frame.
    data_start: u64,
    /// (first sample, offset relative to `data_start`)
    seek_table: Vec<(u64, u64)>,
    /// Block size used to turn frame numbers into sample numbers.
    stream_block_size: u32,
    /// Drop packets that end at or before this sample (set by `seek`).
    skip_until: Option<i64>,
    /// The last frame has been delivered (trailing ID3v1 tag reached).
    done: bool,
}

/// Demuxer factory.
pub fn open(mut input: Input, _opts: &Options) -> Result<Box<dyn Demuxer>> {
    let mut id3_meta = Metadata::new();
    id3::read_id3v2(&mut input, &mut id3_meta)?;
    let mut marker = [0u8; 4];
    input.read_exact(&mut marker).map_err(|_| Error::invalid("not a FLAC file"))?;
    if &marker != b"fLaC" {
        return Err(Error::invalid("not a FLAC file (missing fLaC marker)"));
    }
    let mut info: Option<StreamInfo> = None;
    let mut metadata = Metadata::new();
    let mut seek_table = Vec::new();
    let mut pictures: Vec<id3::Picture> = Vec::new();
    loop {
        let head = input.read_u8()?;
        let len = input.read_u24be()? as usize;
        let last = head & 0x80 != 0;
        match head & 0x7f {
            0 => {
                let body = input.read_vec(len)?;
                if info.is_none() {
                    info = Some(StreamInfo::parse(&body)?);
                }
            }
            3 => {
                let body = input.read_vec(len)?;
                for e in body.chunks_exact(18) {
                    let sample = u64::from_be_bytes(e[0..8].try_into().unwrap());
                    let offset = u64::from_be_bytes(e[8..16].try_into().unwrap());
                    if sample != u64::MAX {
                        seek_table.push((sample, offset));
                    }
                }
                seek_table.sort_unstable();
            }
            4 => {
                let body = input.read_vec(len)?;
                // A damaged comment block is not fatal.
                let _ = parse_vorbis_comment(&body, &mut metadata);
            }
            6 if len <= 64 << 20 => {
                let body = input.read_vec(len)?;
                if let (Some(p), true) = (parse_picture(&body), pictures.len() < 64) {
                    pictures.push(p);
                }
            }
            127 => return Err(Error::invalid("FLAC: invalid metadata block type")),
            _ => input.skip(len as u64)?,
        }
        if last {
            break;
        }
    }
    let info = info.ok_or_else(|| Error::invalid("FLAC: missing STREAMINFO block"))?;
    if info.sample_rate == 0 {
        return Err(Error::invalid("FLAC: sample rate is zero"));
    }
    for (k, v) in id3_meta.iter() {
        if metadata.get_ci(k).is_none() {
            metadata.0.push((k.to_string(), v.to_string()));
        }
    }
    let data_start = input.tell();
    let mut stream_block_size = info.min_block_size as u32;
    if info.min_block_size != info.max_block_size || stream_block_size == 0 {
        if let Ok(h) = parse_frame_header(input.peek(MAX_FRAME_HEADER)?) {
            stream_block_size = h.block_size;
        }
    }
    let mut stream = Stream::new(0, codec_parameters(&info), Rational::new(1, info.sample_rate as i64));
    stream.start_time = Some(0);
    if info.total_samples > 0 {
        stream.duration = Some(info.total_samples as i64);
        if let Some(size) = input.size() {
            let bytes = size.saturating_sub(data_start) as u128;
            stream.params.bit_rate = (bytes * 8 * info.sample_rate as u128 / info.total_samples as u128) as u64;
        }
    }
    let mut streams = vec![stream];
    let mut pending_pics = std::collections::VecDeque::new();
    for pic in pictures {
        let Some(mut st) = pic.to_stream(streams.len()) else { continue };
        // (ffmpeg lists the kind of picture first here, and last in ID3)
        if let Some(title) = st.metadata.remove("title") {
            st.metadata.set("title", title);
        }
        st.start_time = Some(0);
        st.duration = streams[0].duration.map(|t| rescale(t, streams[0].time_base, st.time_base));
        let mut pkt = Packet::new(st.index, pic.data);
        pkt.pts = Some(0);
        pkt.dts = Some(0);
        pkt.key = true;
        pkt.time_base = st.time_base;
        pending_pics.push_back(pkt);
        streams.push(st);
    }
    Ok(Box::new(FlacDemuxer {
        input,
        pending_pics,
        streams,
        metadata,
        info,
        data_start,
        seek_table,
        stream_block_size,
        skip_until: None,
        done: false,
    }))
}

impl FlacDemuxer {
    /// Upper bound for the size of a frame with this header.
    fn max_frame_bytes(&self, h: &FrameHeader) -> usize {
        if self.info.max_frame_size > 0 {
            return self.info.max_frame_size as usize + 16;
        }
        let bps = if h.bits_per_sample != 0 { h.bits_per_sample as usize } else { self.info.bits_per_sample as usize };
        // Verbatim coding plus generous slack for headers and Rice escapes.
        let raw = h.block_size as usize * h.channels() * (bps + 1) / 8;
        raw + raw / 4 + 1024
    }

    fn header_at(&self, buf: &[u8]) -> Option<FrameHeader> {
        if buf.len() < 2 || !is_sync(buf[0], buf[1]) {
            return None;
        }
        parse_frame_header(buf).ok().filter(|h| h.matches(&self.info))
    }

    /// Read the frame at the current position (resynchronising when needed).
    fn next_frame(&mut self) -> Result<(FrameHeader, Vec<u8>, u64)> {
        // 1. Find a valid frame header.
        let mut skipped = 0usize;
        let hdr = loop {
            let buf = self.input.peek(MAX_FRAME_HEADER)?;
            if buf.len() < 6 {
                return Err(Error::Eof);
            }
            let head: [u8; MAX_FRAME_HEADER] = {
                let mut h = [0u8; MAX_FRAME_HEADER];
                h[..buf.len()].copy_from_slice(buf);
                h
            };
            let n = buf.len();
            if let Some(h) = self.header_at(&head[..n]) {
                break h;
            }
            let buf = self.input.peek(1 << 16)?;
            let step = buf[1..].iter().position(|&b| b == 0xff).map_or(buf.len().max(2) - 1, |i| i + 1);
            self.input.skip(step as u64)?;
            skipped += step;
            if skipped > 32 << 20 {
                return Err(Error::invalid("FLAC: no frame found"));
            }
        };
        let pos = self.input.tell();
        // 2. Find the end: the next valid header at a point where the CRC-16 of
        //    everything since the frame start is zero (the footer makes it so).
        let cap = self.max_frame_bytes(&hdr).max(64);
        let mut window = 16 << 10;
        // Candidates before `scanned` have been ruled out; `crc` covers `buf[..crc_len]`.
        let mut scanned = hdr.header_len + 1;
        let mut crc = 0u16;
        let mut crc_len = 0usize;
        let info = self.info.clone();
        let end = loop {
            let buf = self.input.peek(window)?;
            let at_eof = buf.len() < window;
            let limit = if at_eof { buf.len() } else { buf.len() - MAX_FRAME_HEADER };
            let mut found = None;
            let mut p = scanned;
            // Cheap tests first: sync code, then the header with its CRC-8, and only for
            // those few candidates the CRC-16 of everything before them.
            while p < limit {
                let Some(step) = find_sync(&buf[p..limit.min(buf.len() - 1) + 1]) else {
                    p = limit;
                    break;
                };
                p += step;
                if p >= limit {
                    p = limit;
                    break;
                }
                if parse_frame_header(&buf[p..]).is_ok_and(|h| h.matches(&info)) {
                    crc = crc16_update(crc, &buf[crc_len..p]);
                    crc_len = p;
                    if crc == 0 {
                        found = Some(p);
                        break;
                    }
                }
                p += 1;
            }
            scanned = p.max(scanned);
            if let Some(e) = found {
                break e;
            }
            if at_eof {
                let n = buf.len();
                crc = crc16_update(crc, &buf[crc_len..n]);
                // The last frame runs to the end of the file, unless an ID3v1 tag follows.
                if crc != 0
                    && n > 128 + hdr.header_len
                    && &buf[n - 128..n - 125] == b"TAG"
                    && crc16(&buf[..n - 128]) == 0
                {
                    self.done = true;
                    break n - 128;
                }
                break n;
            }
            if window > cap + MAX_FRAME_HEADER {
                // Damaged frame: no CRC match within the size bound. Cut at the next
                // plausible header instead so that the stream stays in sync.
                let mut cut = buf.len() - MAX_FRAME_HEADER;
                for p in hdr.header_len + 1..buf.len() - MAX_FRAME_HEADER {
                    if buf[p] == 0xff && is_sync(0xff, buf[p + 1]) {
                        if let Ok(h) = parse_frame_header(&buf[p..]) {
                            if h.matches(&info) {
                                cut = p;
                                break;
                            }
                        }
                    }
                }
                break cut;
            }
            window = (window * 2).min(cap + 2 * MAX_FRAME_HEADER + 1).max(window + 1);
        };
        if end == 0 {
            return Err(Error::Eof);
        }
        let data = self.input.read_vec(end)?;
        Ok((hdr, data, pos))
    }

    /// Find the first plausible frame header in `[from, limit)`.
    fn sync_at(&mut self, from: u64, limit: u64) -> Result<Option<(u64, u64)>> {
        self.input.seek(from)?;
        let mut pos = from;
        while pos < limit {
            let want = ((limit - pos).min(1 << 16) as usize) + MAX_FRAME_HEADER;
            let buf = self.input.peek(want)?;
            if buf.len() < 6 {
                return Ok(None);
            }
            let usable = buf.len().saturating_sub(MAX_FRAME_HEADER).max(1).min((limit - pos) as usize);
            let mut hit = None;
            for p in 0..usable {
                if buf[p] == 0xff && p + 1 < buf.len() && is_sync(0xff, buf[p + 1]) {
                    if let Ok(h) = parse_frame_header(&buf[p..]) {
                        if h.matches(&self.info) {
                            hit = Some((p, h));
                            break;
                        }
                    }
                }
            }
            if let Some((p, h)) = hit {
                return Ok(Some((pos + p as u64, h.first_sample(self.stream_block_size))));
            }
            let at_eof = buf.len() < want;
            if at_eof {
                return Ok(None);
            }
            self.input.skip(usable as u64)?;
            pos += usable as u64;
        }
        Ok(None)
    }
}

/// Offset of the first `0xff` byte that is followed by the second byte of a frame sync
/// code. The last byte of `buf` is only looked at as a second byte.
fn find_sync(buf: &[u8]) -> Option<usize> {
    let n = buf.len().saturating_sub(1);
    let mut i = 0;
    while i < n {
        // Skip 32 bytes at a time while none of them is 0xff (this loop vectorises).
        while i + 32 <= n && buf[i..i + 32].iter().fold(0u8, |acc, &b| acc | (b == 0xff) as u8) == 0 {
            i += 32;
        }
        let end = (i + 32).min(n);
        while i < end {
            if buf[i] == 0xff && is_sync(0xff, buf[i + 1]) {
                return Some(i);
            }
            i += 1;
        }
    }
    None
}

impl Demuxer for FlacDemuxer {
    fn streams(&self) -> &[Stream] {
        &self.streams
    }
    fn metadata(&self) -> &Metadata {
        &self.metadata
    }

    fn read_packet(&mut self) -> Result<Packet> {
        if let Some(p) = self.pending_pics.pop_front() {
            return Ok(p);
        }
        loop {
            if self.done {
                return Err(Error::Eof);
            }
            let (hdr, data, pos) = self.next_frame()?;
            let pts = hdr.first_sample(self.stream_block_size) as i64;
            let duration = hdr.block_size as i64;
            if let Some(t) = self.skip_until {
                if pts + duration <= t {
                    continue;
                }
                self.skip_until = None;
            }
            return Ok(Packet {
                stream_index: 0,
                data,
                pts: Some(pts),
                dts: Some(pts),
                duration,
                time_base: self.streams[0].time_base,
                key: true,
                pos: Some(pos),
                ..Default::default()
            });
        }
    }

    fn seek(&mut self, ts_us: i64) -> Result<()> {
        if !self.input.is_seekable() {
            return Err(Error::unsupported("cannot seek in a non-seekable FLAC stream"));
        }
        let size = self.input.size().unwrap_or(u64::MAX);
        let mut target = rescale(ts_us.max(0), Rational::MICROS, self.streams[0].time_base);
        if self.info.total_samples > 0 {
            target = target.min(self.info.total_samples as i64 - 1).max(0);
        }
        let (mut lo, mut hi) = (self.data_start, size);
        for &(sample, offset) in &self.seek_table {
            let abs = self.data_start.saturating_add(offset);
            if abs >= size {
                continue;
            }
            if sample as i64 <= target {
                lo = lo.max(abs);
            } else {
                hi = hi.min(abs);
            }
        }
        // Bisect on byte positions; the final stretch is scanned linearly by read_packet.
        let mut rounds = 0;
        while hi > lo && hi - lo > (128 << 10) && rounds < 64 {
            rounds += 1;
            let mid = lo + (hi - lo) / 2;
            match self.sync_at(mid, hi)? {
                Some((pos, sample)) if sample as i64 <= target => lo = pos,
                _ => hi = mid,
            }
        }
        self.input.seek(lo)?;
        self.done = false;
        self.skip_until = Some(target);
        Ok(())
    }
}

// ---------------------------------------------------------------------------------
// Muxer
// ---------------------------------------------------------------------------------

pub struct FlacMuxer {
    out: Output,
    padding: usize,
    info: Option<StreamInfo>,
    /// File offset of the STREAMINFO body.
    info_pos: u64,
    min_frame: u32,
    max_frame: u32,
    total_samples: u64,
    max_block: u32,
    fingerprint: StreamFingerprint,
    audio_index: usize,
    /// Attached-picture streams (stream index, stream) and their pictures once received.
    pic_streams: Vec<(usize, Stream)>,
    pictures: Vec<Option<id3::Picture>>,
    /// Vorbis comment block body, written (after the pictures) by `finish_header`.
    comment: Vec<u8>,
    started: bool,
    queue: Vec<Packet>,
}

/// Muxer factory. Options: `padding` (bytes of PADDING after the comments, default 8192).
pub fn create(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    let padding: usize = opts.get_parsed("padding")?.unwrap_or(8192);
    Ok(Box::new(FlacMuxer {
        out,
        padding: padding.min(0xff_ffff),
        info: None,
        info_pos: 0,
        min_frame: 0,
        max_frame: 0,
        total_samples: 0,
        max_block: 0,
        fingerprint: StreamFingerprint::new(),
        audio_index: 0,
        pic_streams: Vec::new(),
        pictures: Vec::new(),
        comment: Vec::new(),
        started: false,
        queue: Vec::new(),
    }))
}

impl Muxer for FlacMuxer {
    fn write_header(&mut self, streams: &[Stream], metadata: &Metadata) -> Result<()> {
        let audio: Vec<usize> = (0..streams.len()).filter(|&i| streams[i].params.codec_id == CodecId::Flac).collect();
        let video = streams.iter().filter(|s| s.params.is_video()).count();
        if audio.len() != 1 || audio.len() + video != streams.len() {
            return Err(Error::arg("the flac muxer takes exactly one FLAC audio stream (plus attached pictures)"));
        }
        self.audio_index = audio[0];
        // Video streams are cover art when flagged as attached pictures; others are
        // ignored, as ffmpeg does.
        self.pic_streams = streams
            .iter()
            .enumerate()
            .filter(|(_, s)| {
                s.params.is_video() && s.disposition.attached_pic && id3::Picture::mime_for(s.params.codec_id).is_some()
            })
            .map(|(i, s)| (i, s.clone()))
            .collect();
        self.pictures = vec![None; self.pic_streams.len()];
        let streams = &streams[audio[0]..audio[0] + 1];
        let p = &streams[self.audio_index].params;
        let info = match StreamInfo::from_extradata(&p.extradata) {
            Ok(i) => i,
            // No STREAMINFO from the source: describe the stream from its parameters.
            Err(_) if p.sample_rate > 0 && p.channels > 0 => StreamInfo {
                sample_rate: p.sample_rate,
                channels: p.channels.min(8) as u8,
                bits_per_sample: if (4..=32).contains(&p.bits_per_sample) { p.bits_per_sample as u8 } else { 16 },
                ..Default::default()
            },
            Err(e) => return Err(e),
        };
        self.out.write(b"fLaC")?;
        self.out.write(&[0, 0, 0, STREAMINFO_SIZE as u8])?;
        self.info_pos = self.out.tell();
        self.out.write(&info.to_bytes())?;
        // Only the container's tags (ffmpeg ignores the stream's here).
        let tags = metadata.clone();
        let vc = build_vorbis_comment(VENDOR, &tags);
        if vc.len() > 0xff_ffff {
            return Err(Error::arg("flac muxer: metadata is too large"));
        }
        self.comment = vc;
        self.info = Some(info);
        if self.pic_streams.is_empty() {
            self.finish_header()?;
        }
        Ok(())
    }

    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        if self.info.is_none() {
            return Err(Error::arg("flac muxer: write_header was not called"));
        }
        if packet.data.is_empty() {
            return Ok(());
        }
        if packet.stream_index != self.audio_index {
            if let Some(slot) = self.pic_streams.iter().position(|(i, _)| *i == packet.stream_index) {
                if !self.started && self.pictures[slot].is_none() {
                    self.pictures[slot] = id3::Picture::from_stream(&self.pic_streams[slot].1, &packet.data);
                    if self.pictures.iter().all(|p| p.is_some()) {
                        self.finish_header()?;
                    }
                }
            }
            return Ok(());
        }
        if !self.started {
            self.queue.push(packet.clone());
            return Ok(());
        }
        self.write_audio(packet)
    }

    fn write_trailer(&mut self) -> Result<()> {
        if self.info.is_some() && !self.started {
            self.finish_header()?;
        }
        self.finish()
    }
}

impl FlacMuxer {
    /// The metadata blocks behind STREAMINFO (pictures, comments, padding), then the
    /// audio that waited for the pictures.
    fn finish_header(&mut self) -> Result<()> {
        self.started = true;
        let pics: Vec<(id3::Picture, u32)> = self
            .pictures
            .drain(..)
            .zip(self.pic_streams.iter())
            .filter_map(|(p, (_, st))| {
                let depth = st.params.pix_fmt.map_or(0, |f| (f.image_size(16, 16) * 8 / 256) as u32);
                p.map(|p| (p, depth))
            })
            .collect();
        for (pic, depth) in &pics {
            let body = build_picture(pic, *depth);
            if body.len() > 0xff_ffff {
                return Err(Error::arg("flac muxer: attached picture is too large (16 MiB limit)"));
            }
            self.out.write(&[6])?;
            self.out.put_u24be(body.len() as u32)?;
            self.out.write(&body)?;
        }
        let vc = std::mem::take(&mut self.comment);
        let last = if self.padding == 0 { 0x80 } else { 0 };
        self.out.write(&[4 | last])?;
        self.out.put_u24be(vc.len() as u32)?;
        self.out.write(&vc)?;
        if self.padding > 0 {
            self.out.write(&[0x81])?;
            self.out.put_u24be(self.padding as u32)?;
            self.out.write(&vec![0u8; self.padding])?;
        }
        for p in std::mem::take(&mut self.queue) {
            self.write_audio(&p)?;
        }
        Ok(())
    }

    fn write_audio(&mut self, packet: &Packet) -> Result<()> {
        let size = packet.data.len() as u32;
        self.min_frame = if self.min_frame == 0 { size } else { self.min_frame.min(size) };
        self.max_frame = self.max_frame.max(size);
        if let Ok(h) = parse_frame_header(&packet.data) {
            self.total_samples += h.block_size as u64;
            self.max_block = self.max_block.max(h.block_size);
        }
        self.fingerprint.update(&packet.data);
        self.out.write(&packet.data)
    }

    fn finish(&mut self) -> Result<()> {
        let Some(header) = self.info.clone() else {
            return Err(Error::arg("flac muxer: write_header was not called"));
        };
        if self.out.is_seekable() {
            let mut info = match lookup_final_streaminfo(self.fingerprint) {
                // Published by our encoder for exactly these frames: has the MD5.
                Some(fin) if fin.total_samples == self.total_samples & 0xf_ffff_ffff => fin,
                _ => {
                    let mut i = header.clone();
                    if header.total_samples != self.total_samples {
                        // Not the complete original stream: its MD5 no longer applies.
                        i.md5 = [0; 16];
                    }
                    i
                }
            };
            info.min_frame_size = self.min_frame;
            info.max_frame_size = self.max_frame;
            info.total_samples = self.total_samples & 0xf_ffff_ffff;
            if info.max_block_size == 0 || (info.max_block_size as u32) < self.max_block {
                info.max_block_size = self.max_block.min(65535) as u16;
            }
            if info.min_block_size == 0 {
                info.min_block_size = info.max_block_size;
            }
            if info != header {
                self.out.seek(self.info_pos)?;
                self.out.write(&info.to_bytes())?;
                self.out.seek_end()?;
            }
        }
        self.out.flush()
    }
}
