//! Apple Core Audio Format (`caf`): linear PCM, A-law and mu-law.
use crate::common::{audio_stream, default_channel_mask, pcm_params, single_audio, text, Chunker};
use fffmpeg_core::{
    CodecId, CodecParameters, Demuxer, Error, Input, Metadata, Muxer, Options, Output, Packet, ProbeData, Result,
    Stream,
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

pub struct CafDemuxer {
    streams: Vec<Stream>,
    metadata: Metadata,
    ck: Chunker,
}

pub fn open(mut input: Input, _opts: &Options) -> Result<Box<dyn Demuxer>> {
    if &input.read_tag()? != b"caff" {
        return Err(Error::invalid("caf: missing caff header"));
    }
    input.skip(4)?;
    let mut params: Option<CodecParameters> = None;
    let mut data: Option<(u64, Option<u64>)> = None;
    let mut metadata = Metadata::new();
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
    let params = params.ok_or_else(|| Error::invalid("caf: no desc chunk"))?;
    let (start, mut end) = data.ok_or_else(|| Error::invalid("caf: no data chunk"))?;
    match (end, input.size()) {
        (Some(e), Some(total)) if e > total => end = Some(total.max(start)),
        (None, Some(total)) => end = Some(total.max(start)),
        _ => {}
    }
    input.seek(start).map_err(|_| Error::invalid("caf: truncated file"))?;
    let mut ck = Chunker::new(input, start, end, &params);
    if ck.block_samples == 1 {
        // ffmpeg's CAF demuxer reads 4096 bytes of PCM at a time
        ck.packet_blocks = (4096 / ck.block).max(1);
    }
    let stream = audio_stream(params, ck.total_samples());
    Ok(Box::new(CafDemuxer { streams: vec![stream], metadata, ck }))
}

impl Demuxer for CafDemuxer {
    fn streams(&self) -> &[Stream] {
        &self.streams
    }
    fn metadata(&self) -> &Metadata {
        &self.metadata
    }
    fn read_packet(&mut self) -> Result<Packet> {
        self.ck.read_packet()
    }
    fn seek(&mut self, ts_us: i64) -> Result<()> {
        if !self.ck.input.is_seekable() {
            return Err(Error::unsupported("caf: input is not seekable"));
        }
        self.ck.seek(ts_us)
    }
}

pub struct CafMuxer {
    out: Output,
    size_pos: Option<u64>,
    bytes: u64,
}

pub fn create(out: Output, _opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(CafMuxer { out, size_pos: None, bytes: 0 }))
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
            id => return Err(Error::unsupported(format!("caf muxer: codec '{id}' is not supported"))),
        };
        let ch = p.channels as u32;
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
        out.put_u32be(1)?;
        out.put_u32be(ch)?;
        out.put_u32be(bits)?;
        // channel layout: mono / stereo tags, a channel bitmap otherwise
        let (tag, bitmap) = match ch {
            1 => ((100 << 16) | 1, 0),
            2 => ((101 << 16) | 2, 0),
            _ => (1 << 16, default_channel_mask(p.channels)),
        };
        if ch <= 2 || bitmap != 0 {
            out.put_tag(b"chan")?;
            out.put_u64be(12)?;
            out.put_u32be(tag)?;
            out.put_u32be(bitmap)?;
            out.put_u32be(0)?;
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
        Ok(())
    }
    fn write_trailer(&mut self) -> Result<()> {
        let pos = self.size_pos.ok_or_else(|| Error::invalid("muxer: write_header was not called"))?;
        if self.out.is_seekable() {
            self.out.seek(pos)?;
            self.out.put_u64be(self.bytes + 4)?;
            self.out.seek_end()?;
        }
        self.out.flush()
    }
}
