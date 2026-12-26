//! Apple Core Audio Format (`caf`): linear PCM, A-law, mu-law and ALAC.
use crate::common::{audio_stream, default_channel_mask, pcm_params, single_audio, text, Chunker};
use fffmpeg_core::{
    rescale, CodecId, CodecParameters, Demuxer, Error, Input, Metadata, Muxer, Options, Output, Packet, ProbeData,
    Rational, Result, SampleFormat, Stream,
};

const FLAG_FLOAT: u32 = 1;
const FLAG_LITTLE_ENDIAN: u32 = 2;

pub fn probe(p: &ProbeData) -> u32 {
    let b = p.buf;
    if b.len() >= 12 && &b[..4] == b"caff" && b[4] == 0 && b[5] == 1 && &b[8..12] == b"desc" {
        100
    } else {
        0
    }
}

fn parse_desc(d: &[u8]) -> Result<CodecParameters> {
    if d.len() < 32 {
        return Err(Error::invalid("caf: desc chunk is too short"));
    }
    let be32 = |at: usize| u32::from_be_bytes([d[at], d[at + 1], d[at + 2], d[at + 3]]);
    let rate = f64::from_be_bytes([d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]]).round();
    let format = [d[8], d[9], d[10], d[11]];
    let flags = be32(12);
    let bytes_per_packet = be32(16);
    let frames_per_packet = be32(20);
    let channels = be32(24);
    let bits = be32(28);
    if !(1.0..=4294967295.0).contains(&rate) {
        return Err(Error::invalid("caf: invalid sample rate"));
    }
    if channels == 0 || channels > 65535 {
        return Err(Error::invalid("caf: invalid channel count"));
    }
    use CodecId::*;
    let le = flags & FLAG_LITTLE_ENDIAN != 0;
    let id = match &format {
        b"alac" => {
            let mut p = CodecParameters::audio(Alac, rate as u32, channels as u16, SampleFormat::S16);
            p.frame_size = frames_per_packet;
            p.codec_tag = u32::from_le_bytes(format);
            return Ok(p);
        }
        b"lpcm" => {
            if frames_per_packet != 1 || bytes_per_packet == 0 || bytes_per_packet % channels != 0 {
                return Err(Error::invalid("caf: inconsistent lpcm packet description"));
            }
            let bytes = bytes_per_packet / channels;
            match (flags & FLAG_FLOAT != 0, bytes, le) {
                (false, 1, _) => PcmS8,
                (false, 2, true) => PcmS16le,
                (false, 2, false) => PcmS16be,
                (false, 3, true) => PcmS24le,
                (false, 3, false) => PcmS24be,
                (false, 4, true) => PcmS32le,
                (false, 4, false) => PcmS32be,
                (true, 4, true) => PcmF32le,
                (true, 4, false) => PcmF32be,
                (true, 8, true) => PcmF64le,
                (true, 8, false) => PcmF64be,
                _ => return Err(Error::unsupported(format!("caf: {bytes} byte lpcm samples"))),
            }
        }
        b"alaw" => PcmAlaw,
        b"ulaw" => PcmMulaw,
        _ => return Err(Error::unsupported(format!("caf: format '{}'", String::from_utf8_lossy(&format)))),
    };
    let mut p = pcm_params(id, rate as u32, channels as u16)?;
    if format == *b"lpcm" && bits != 0 && bits < p.bits_per_sample {
        p.bits_per_sample = bits;
    }
    p.codec_tag = u32::from_le_bytes(format);
    Ok(p)
}

fn parse_info(d: &[u8], meta: &mut Metadata) {
    if d.len() < 4 {
        return;
    }
    let count = u32::from_be_bytes([d[0], d[1], d[2], d[3]]);
    let mut parts = d[4..].split(|&b| b == 0);
    for _ in 0..count {
        let (Some(k), Some(v)) = (parts.next(), parts.next()) else { break };
        let (k, v) = (text(k), text(v));
        if !k.is_empty() && !v.is_empty() {
            meta.set(k, v);
        }
    }
}

/// The 36-byte ALAC cookie from a `kuki` chunk: the bare 24-byte configuration, or the
/// older form with `frma` and `alac` atoms around it.
fn parse_alac_cookie(d: &[u8]) -> Option<Vec<u8>> {
    let mut c = d;
    for tag in [b"frma", b"alac"] {
        if c.len() >= 12 && &c[4..8] == tag {
            c = &c[12..];
        }
    }
    let config = c.get(..24)?;
    let mut out = vec![0, 0, 0, 36, b'a', b'l', b'a', b'c', 0, 0, 0, 0];
    out.extend_from_slice(config);
    Some(out)
}

/// The packet table of a compressed stream (`pakt`).
#[derive(Default)]
struct PacketTable {
    valid_frames: u64,
    priming: u32,
    sizes: Vec<u32>,
}

fn parse_packet_table(d: &[u8]) -> Option<PacketTable> {
    let be64 = |at: usize| d.get(at..at + 8).map(|b| i64::from_be_bytes(b.try_into().unwrap()));
    let count = usize::try_from(be64(0)?).ok()?;
    let valid_frames = u64::try_from(be64(8)?).ok()?;
    let priming = u32::from_be_bytes(d.get(16..20)?.try_into().ok()?);
    let body = d.get(24..)?;
    // every entry takes at least one byte
    let mut sizes = Vec::with_capacity(count.min(body.len()));
    let mut v = 0u32;
    for &b in body {
        if sizes.len() == count {
            break;
        }
        if v >> 25 != 0 {
            return None;
        }
        v = (v << 7) | (b & 0x7f) as u32;
        if b & 0x80 == 0 {
            sizes.push(v);
            v = 0;
        }
    }
    Some(PacketTable { valid_frames, priming, sizes })
}

/// Reads the packets of a compressed stream with a constant packet duration.
struct TableReader {
    input: Input,
    /// Byte positions of the packets, and the end of the last one.
    offsets: Vec<u64>,
    next: usize,
    frames_per_packet: u64,
    total: u64,
    time_base: Rational,
}

impl TableReader {
    fn read_packet(&mut self) -> Result<Packet> {
        let i = self.next;
        let (Some(&from), Some(&to)) = (self.offsets.get(i), self.offsets.get(i + 1)) else {
            return Err(Error::Eof);
        };
        if self.input.tell() != from {
            self.input.seek(from)?;
        }
        let data = self.input.read_up_to((to - from) as usize)?;
        if data.is_empty() && to > from {
            return Err(Error::Eof);
        }
        self.next += 1;
        let start = i as u64 * self.frames_per_packet;
        Ok(Packet {
            data,
            pts: Some(start as i64),
            dts: Some(start as i64),
            duration: self.frames_per_packet.min(self.total.saturating_sub(start)).max(1) as i64,
            time_base: self.time_base,
            key: true,
            pos: Some(from),
            ..Default::default()
        })
    }
    fn seek(&mut self, ts_us: i64) {
        let at = rescale(ts_us.max(0), Rational::MICROS, self.time_base) as u64;
        self.next = ((at / self.frames_per_packet) as usize).min(self.offsets.len().saturating_sub(1));
    }
}

enum Body {
    Pcm(Chunker),
    Table(TableReader),
}

pub struct CafDemuxer {
    streams: Vec<Stream>,
    metadata: Metadata,
    body: Body,
}

pub fn open(mut input: Input, _opts: &Options) -> Result<Box<dyn Demuxer>> {
    if &input.read_tag()? != b"caff" {
        return Err(Error::invalid("caf: missing caff header"));
    }
    input.skip(4)?;
    let mut params: Option<CodecParameters> = None;
    let mut data: Option<(u64, Option<u64>)> = None;
    let mut metadata = Metadata::new();
    let mut cookie = None;
    let mut table = None;
    loop {
        let (id, size) = match (input.read_tag(), input.read_i64be()) {
            (Ok(id), Ok(size)) => (id, size),
            _ => break,
        };
        let body = input.tell();
        if &id == b"data" && data.is_none() {
            // 4 bytes edit count, then audio; size -1 = until the end of the file
            let end = (size >= 4).then(|| body.saturating_add(size as u64));
            data = Some((body + 4, end));
            match (end, input.size()) {
                (Some(e), Some(total)) if input.is_seekable() && e.saturating_add(12) <= total => {
                    if input.seek(e).is_err() {
                        break;
                    }
                    continue;
                }
                _ => break,
            }
        }
        if size < 0 {
            break;
        }
        let size = size as u64;
        let step: Result<()> = (|| {
            match &id {
                b"desc" if params.is_none() => {
                    if size > 4096 {
                        return Err(Error::invalid("caf: desc chunk is too large"));
                    }
                    params = Some(parse_desc(&input.read_vec(size as usize)?)?);
                }
                b"kuki" if size <= 1 << 16 => cookie = parse_alac_cookie(&input.read_vec(size as usize)?),
                b"pakt" if size <= 1 << 28 => table = parse_packet_table(&input.read_vec(size as usize)?),
                b"info" if size <= 1 << 20 => parse_info(&input.read_vec(size as usize)?, &mut metadata),
                _ => {}
            }
            Ok(())
        })();
        if let Err(e) = step {
            if data.is_some() {
                break;
            }
            return Err(match e {
                Error::Eof => Error::invalid("caf: truncated header"),
                e => e,
            });
        }
        let next = body.saturating_add(size);
        if next < input.tell() || input.seek(next).is_err() {
            break;
        }
    }
    let mut params = params.ok_or_else(|| Error::invalid("caf: no desc chunk"))?;
    let (start, mut end) = data.ok_or_else(|| Error::invalid("caf: no data chunk"))?;
    match (end, input.size()) {
        (Some(e), Some(total)) if e > total => end = Some(total.max(start)),
        (None, Some(total)) => end = Some(total.max(start)),
        _ => {}
    }
    input.seek(start).map_err(|_| Error::invalid("caf: truncated file"))?;
    if params.codec_id == CodecId::Alac {
        params.extradata = cookie.ok_or_else(|| Error::invalid("caf: alac without a magic cookie"))?;
        let config = &params.extradata[12..];
        params.bits_per_sample = config[5] as u32;
        if config[5] > 16 {
            params.sample_fmt = Some(SampleFormat::S32);
        }
        if params.frame_size == 0 {
            params.frame_size = u32::from_be_bytes([config[0], config[1], config[2], config[3]]);
        }
        if params.frame_size == 0 {
            return Err(Error::invalid("caf: alac with packets of no duration"));
        }
        let table = table.ok_or_else(|| {
            Error::unsupported("caf: compressed audio without a packet table in reach (is the input seekable?)")
        })?;
        params.initial_padding = table.priming;
        let mut offsets = Vec::with_capacity(table.sizes.len() + 1);
        let mut at = start;
        offsets.push(at);
        for &n in &table.sizes {
            at += n as u64;
            if end.is_some_and(|e| at > e) {
                break;
            }
            offsets.push(at);
        }
        let frames = params.frame_size as u64;
        let packets = (offsets.len() - 1) as u64;
        let mut total = packets * frames;
        if table.valid_frames > 0 {
            total = total.min(table.valid_frames.saturating_add(table.priming as u64));
        }
        let stream = audio_stream(params, Some(total));
        let time_base = stream.time_base;
        let body = Body::Table(TableReader { input, offsets, next: 0, frames_per_packet: frames, total, time_base });
        return Ok(Box::new(CafDemuxer { streams: vec![stream], metadata, body }));
    }
    let mut ck = Chunker::new(input, start, end, &params);
    if ck.block_samples == 1 {
        // ffmpeg's CAF demuxer reads 4096 bytes of PCM at a time
        ck.packet_blocks = (4096 / ck.block).max(1);
    }
    let stream = audio_stream(params, ck.total_samples());
    Ok(Box::new(CafDemuxer { streams: vec![stream], metadata, body: Body::Pcm(ck) }))
}

impl Demuxer for CafDemuxer {
    fn streams(&self) -> &[Stream] {
        &self.streams
    }
    fn metadata(&self) -> &Metadata {
        &self.metadata
    }
    fn read_packet(&mut self) -> Result<Packet> {
        match &mut self.body {
            Body::Pcm(ck) => ck.read_packet(),
            Body::Table(t) => t.read_packet(),
        }
    }
    fn seek(&mut self, ts_us: i64) -> Result<()> {
        let seekable = match &self.body {
            Body::Pcm(ck) => ck.input.is_seekable(),
            Body::Table(t) => t.input.is_seekable(),
        };
        if !seekable {
            return Err(Error::unsupported("caf: input is not seekable"));
        }
        match &mut self.body {
            Body::Pcm(ck) => ck.seek(ts_us),
            Body::Table(t) => {
                t.seek(ts_us);
                Ok(())
            }
        }
    }
}

pub struct CafMuxer {
    out: Output,
    size_pos: Option<u64>,
    bytes: u64,
    /// Compressed audio: samples per packet and rate; the packet table so far.
    packets: Option<(u32, u32)>,
    count: u64,
    frames: u64,
    table: Vec<u8>,
}

pub fn create(out: Output, _opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(CafMuxer { out, size_pos: None, bytes: 0, packets: None, count: 0, frames: 0, table: Vec::new() }))
}

impl Muxer for CafMuxer {
    fn write_header(&mut self, streams: &[Stream], metadata: &Metadata) -> Result<()> {
        let s = single_audio(streams, "caf")?;
        let p = &s.params;
        use CodecId::*;
        let (format, flags, bits): (&[u8; 4], u32, u32) = match p.codec_id {
            PcmS8 => (b"lpcm", 0, 8),
            PcmS16be => (b"lpcm", 0, 16),
            PcmS24be => (b"lpcm", 0, 24),
            PcmS32be => (b"lpcm", 0, 32),
            PcmS16le => (b"lpcm", FLAG_LITTLE_ENDIAN, 16),
            PcmS24le => (b"lpcm", FLAG_LITTLE_ENDIAN, 24),
            PcmS32le => (b"lpcm", FLAG_LITTLE_ENDIAN, 32),
            PcmF32be => (b"lpcm", FLAG_FLOAT, 32),
            PcmF64be => (b"lpcm", FLAG_FLOAT, 64),
            PcmF32le => (b"lpcm", FLAG_FLOAT | FLAG_LITTLE_ENDIAN, 32),
            PcmF64le => (b"lpcm", FLAG_FLOAT | FLAG_LITTLE_ENDIAN, 64),
            PcmAlaw => (b"alaw", 0, 8),
            PcmMulaw => (b"ulaw", 0, 8),
            Alac if parse_alac_cookie(&p.extradata).is_none() => {
                return Err(Error::invalid("caf muxer: alac without a magic cookie"));
            }
            // the flags say how many bits the source had
            Alac => (
                b"alac",
                match p.bits_per_sample {
                    20 => 2,
                    24 => 3,
                    32 => 4,
                    _ => 1,
                },
                0,
            ),
            id => return Err(Error::unsupported(format!("caf muxer: codec '{id}' is not supported"))),
        };
        let ch = p.channels as u32;
        if p.codec_id == Alac {
            if !self.out.is_seekable() {
                return Err(Error::arg("caf muxer: compressed audio needs a seekable output"));
            }
            self.packets = Some((if p.frame_size > 0 { p.frame_size } else { 4096 }, p.sample_rate));
        }
        let out = &mut self.out;
        out.put_tag(b"caff")?;
        out.put_u16be(1)?;
        out.put_u16be(0)?;
        out.put_tag(b"desc")?;
        out.put_u64be(32)?;
        out.put_u64be((p.sample_rate as f64).to_bits())?;
        out.put_tag(format)?;
        out.put_u32be(flags)?;
        out.put_u32be(ch * bits / 8)?;
        out.put_u32be(self.packets.map_or(1, |p| p.0))?;
        out.put_u32be(ch)?;
        out.put_u32be(bits)?;
        // channel layout: mono / stereo tags, a channel bitmap otherwise
        let (tag, bitmap) = match ch {
            1 => ((100 << 16) | 1, 0),
            2 => ((101 << 16) | 2, 0),
            _ => (1 << 16, if p.channel_mask != 0 { p.channel_mask as u32 } else { default_channel_mask(p.channels) }),
        };
        if ch <= 2 || bitmap != 0 {
            out.put_tag(b"chan")?;
            out.put_u64be(12)?;
            out.put_u32be(tag)?;
            out.put_u32be(bitmap)?;
            out.put_u32be(0)?;
        }
        if p.codec_id == Alac {
            let cookie = parse_alac_cookie(&p.extradata).unwrap_or_default();
            out.put_tag(b"kuki")?;
            out.put_u64be(cookie.len() as u64 + 12)?;
            out.put_u32be(12)?;
            out.put_tag(b"frma")?;
            out.put_tag(b"alac")?;
            out.write(&cookie)?;
        }
        let mut info = Vec::new();
        let mut count = 0u32;
        for (k, v) in metadata.iter() {
            if k.is_empty()
                || v.is_empty()
                || k.contains('\0')
                || v.contains('\0')
                || info.len() + k.len() + v.len() > 1 << 20
            {
                continue;
            }
            info.extend_from_slice(k.as_bytes());
            info.push(0);
            info.extend_from_slice(v.as_bytes());
            info.push(0);
            count += 1;
        }
        if count > 0 {
            out.put_tag(b"info")?;
            out.put_u64be(info.len() as u64 + 4)?;
            out.put_u32be(count)?;
            out.write(&info)?;
        }
        out.put_tag(b"data")?;
        self.size_pos = Some(out.tell());
        out.put_u64be(u64::MAX)?; // -1: unknown, patched in the trailer
        out.put_u32be(0)?; // edit count
        Ok(())
    }
    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        if self.size_pos.is_none() {
            return Err(Error::invalid("muxer: write_header was not called"));
        }
        self.out.write(&packet.data)?;
        self.bytes += packet.data.len() as u64;
        if let Some((frames, rate)) = self.packets {
            let n = rescale(packet.duration, packet.time_base, Rational::new(1, rate.max(1) as i64));
            self.frames += if (1..=frames as i64).contains(&n) { n as u64 } else { frames as u64 };
            self.count += 1;
            // big endian groups of seven bits
            let size = packet.data.len() as u32;
            for i in (1..5).rev() {
                if size >> (7 * i) != 0 {
                    self.table.push(0x80 | (size >> (7 * i)) as u8);
                }
            }
            self.table.push(size as u8 & 0x7f);
        }
        Ok(())
    }
    fn write_trailer(&mut self) -> Result<()> {
        let pos = self.size_pos.ok_or_else(|| Error::invalid("muxer: write_header was not called"))?;
        if self.out.is_seekable() {
            self.out.seek(pos)?;
            self.out.put_u64be(self.bytes + 4)?;
            self.out.seek_end()?;
        }
        if let Some((frames, _)) = self.packets {
            let out = &mut self.out;
            out.put_tag(b"pakt")?;
            out.put_u64be(24 + self.table.len() as u64)?;
            out.put_u64be(self.count)?;
            out.put_u64be(self.frames)?;
            out.put_u32be(0)?;
            out.put_u32be((self.count * frames as u64).saturating_sub(self.frames) as u32)?;
            out.write(&self.table)?;
        }
        self.out.flush()
    }
}
