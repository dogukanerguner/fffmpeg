//! Audio Interchange File Format: AIFF and AIFF-C (`aiff`).
use crate::common::{audio_stream, pcm_params, single_audio, text, Chunker};
use fffmpeg_core::{
    CodecId, CodecParameters, Demuxer, Error, Input, Metadata, Muxer, Options, Output, Packet, ProbeData, Result,
    SampleFormat, Stream,
};

/// AIFF-C version 1 timestamp.
const AIFC_VERSION: u32 = 0xA280_5140;
const UNKNOWN_SIZE: u32 = 0xFFFF_FFFF;

const TEXT_CHUNKS: &[(&[u8; 4], &str)] =
    &[(b"NAME", "title"), (b"AUTH", "author"), (b"(c) ", "copyright"), (b"ANNO", "comment")];

/// Decode an 80-bit IEEE 754 extended float (big-endian).
pub(crate) fn ext80_to_f64(b: &[u8]) -> f64 {
    if b.len() < 10 {
        return 0.0;
    }
    let exp = (((b[0] & 0x7f) as i32) << 8) | b[1] as i32;
    let mant = u64::from_be_bytes([b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9]]);
    if mant == 0 {
        return 0.0;
    }
    let v = mant as f64 * 2f64.powi(exp - 16383 - 63);
    if b[0] & 0x80 != 0 {
        -v
    } else {
        v
    }
}

/// Encode an integer as an 80-bit extended float (exact).
pub(crate) fn u32_to_ext80(v: u32) -> [u8; 10] {
    let mut out = [0u8; 10];
    if v == 0 {
        return out;
    }
    let lz = (v as u64).leading_zeros();
    let exp = (16383 + 63 - lz) as u16;
    out[..2].copy_from_slice(&exp.to_be_bytes());
    out[2..].copy_from_slice(&((v as u64) << lz).to_be_bytes());
    out
}

pub fn probe(p: &ProbeData) -> u32 {
    let b = p.buf;
    if b.len() >= 12 && &b[..4] == b"FORM" && (&b[8..12] == b"AIFF" || &b[8..12] == b"AIFC") {
        100
    } else {
        0
    }
}

struct Comm {
    frames: u32,
    params: CodecParameters,
    /// Samples per block (64 for `ima4`, otherwise 1).
    block_samples: u64,
}

fn parse_comm(d: &[u8]) -> Result<Comm> {
    if d.len() < 18 {
        return Err(Error::invalid("aiff: COMM chunk is too short"));
    }
    let channels = u16::from_be_bytes([d[0], d[1]]);
    let frames = u32::from_be_bytes([d[2], d[3], d[4], d[5]]);
    let bits = u16::from_be_bytes([d[6], d[7]]);
    let rate = ext80_to_f64(&d[8..18]).round();
    if !(1.0..=4294967295.0).contains(&rate) {
        return Err(Error::invalid("aiff: invalid sample rate"));
    }
    if channels == 0 {
        return Err(Error::invalid("aiff: zero channels"));
    }
    let sr = rate as u32;
    let comp: [u8; 4] = if d.len() >= 22 { [d[18], d[19], d[20], d[21]] } else { *b"NONE" };
    let bytes = bits.div_ceil(8);
    use CodecId::*;
    let by_width = |ids: [CodecId; 4]| match bytes {
        1..=4 => Ok(ids[bytes as usize - 1]),
        _ => Err(Error::unsupported(format!("aiff: {bits}-bit samples"))),
    };
    let mut block_samples = 1;
    let id = match &comp {
        b"NONE" | b"twos" => by_width([PcmS8, PcmS16be, PcmS24be, PcmS32be])?,
        b"sowt" => by_width([PcmS8, PcmS16le, PcmS24le, PcmS32le])?,
        b"raw " => PcmU8,
        b"in24" => PcmS24be,
        b"in32" => PcmS32be,
        b"42ni" => PcmS24le,
        b"23ni" => PcmS32le,
        b"fl32" | b"FL32" => PcmF32be,
        b"fl64" | b"FL64" => PcmF64be,
        b"alaw" | b"ALAW" => PcmAlaw,
        b"ulaw" | b"ULAW" => PcmMulaw,
        b"ima4" => AdpcmImaQt,
        _ => return Err(Error::unsupported(format!("aiff: compression '{}'", String::from_utf8_lossy(&comp)))),
    };
    let mut params = if id == AdpcmImaQt {
        let mut p = CodecParameters::audio(id, sr, channels, SampleFormat::S16);
        p.block_align = 34 * channels as u32;
        p.frame_size = 64;
        p.bits_per_sample = 4;
        p.bit_rate = sr as u64 * p.block_align as u64 * 8 / 64;
        block_samples = 64;
        p
    } else {
        pcm_params(id, sr, channels)?
    };
    if id.is_pcm() && !matches!(id, PcmAlaw | PcmMulaw) && bits != 0 && (bits as u32) < params.bits_per_sample {
        params.bits_per_sample = bits as u32;
    }
    params.codec_tag = u32::from_le_bytes(comp);
    Ok(Comm { frames, params, block_samples })
}

pub struct AiffDemuxer {
    streams: Vec<Stream>,
    metadata: Metadata,
    ck: Chunker,
}

pub fn open(mut input: Input, _opts: &Options) -> Result<Box<dyn Demuxer>> {
    if &input.read_tag()? != b"FORM" {
        return Err(Error::invalid("aiff: missing FORM header"));
    }
    input.skip(4)?;
    let form = input.read_tag()?;
    if &form != b"AIFF" && &form != b"AIFC" {
        return Err(Error::invalid("aiff: not an AIFF file"));
    }
    let mut comm: Option<Comm> = None;
    let mut data: Option<(u64, Option<u64>)> = None;
    let mut metadata = Metadata::new();
    loop {
        let (id, size) = match (input.read_tag(), input.read_u32be()) {
            (Ok(id), Ok(size)) => (id, size as u64),
            _ => break,
        };
        let body = input.tell();
        if &id == b"SSND" && data.is_none() {
            let offset = match input.read_u32be() {
                Ok(o) => o as u64,
                Err(_) => break,
            };
            let start = body + 8 + offset;
            let len = size.checked_sub(8 + offset).filter(|&n| n > 0 && size < 0xFFFF_FFF0);
            data = Some((start, len.map(|n| start + n)));
            let after = body + size + (size & 1);
            match input.size() {
                Some(total) if size >= 8 && input.is_seekable() && after + 8 <= total => {
                    if input.seek(after).is_err() {
                        break;
                    }
                    continue;
                }
                _ => break,
            }
        }
        let step: Result<()> = (|| {
            if &id == b"COMM" && comm.is_none() {
                if size > 1 << 16 {
                    return Err(Error::invalid("aiff: COMM chunk is too large"));
                }
                comm = Some(parse_comm(&input.read_vec(size as usize)?)?);
            } else if let Some((_, key)) = TEXT_CHUNKS.iter().find(|(t, _)| **t == id) {
                if size <= 1 << 20 {
                    let v = text(&input.read_vec(size as usize)?);
                    if !v.is_empty() && metadata.get_ci(key).is_none() {
                        metadata.set(*key, v);
                    }
                }
            }
            Ok(())
        })();
        if let Err(e) = step {
            if data.is_some() {
                break;
            }
            return Err(match e {
                Error::Eof => Error::invalid("aiff: truncated header"),
                e => e,
            });
        }
        let next = body + size + (size & 1);
        if next < input.tell() || input.seek(next).is_err() {
            break;
        }
    }
    let comm = comm.ok_or_else(|| Error::invalid("aiff: no COMM chunk"))?;
    let (start, mut end) = data.ok_or_else(|| Error::invalid("aiff: no SSND chunk"))?;
    if comm.frames > 0 {
        let by_frames = start + comm.frames as u64 * comm.params.block_align as u64;
        end = Some(end.map_or(by_frames, |e| e.min(by_frames)));
    }
    match (end, input.size()) {
        (Some(e), Some(total)) if e > total => end = Some(total.max(start)),
        (None, Some(total)) => end = Some(total.max(start)),
        _ => {}
    }
    input.seek(start).map_err(|_| Error::invalid("aiff: sound data offset is out of range"))?;
    let mut ck = Chunker::new(input, start, end, &comm.params);
    if comm.block_samples > 1 {
        ck.block_samples = comm.block_samples;
        ck.packet_blocks = 64;
    } else {
        // ffmpeg's AIFF demuxer reads 4096 bytes of PCM at a time
        ck.packet_blocks = (4096 / ck.block).max(1);
    }
    let stream = audio_stream(comm.params, ck.total_samples());
    Ok(Box::new(AiffDemuxer { streams: vec![stream], metadata, ck }))
}

impl Demuxer for AiffDemuxer {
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
            return Err(Error::unsupported("aiff: input is not seekable"));
        }
        self.ck.seek(ts_us)
    }
}

// ---------------------------------------------------------------------------------
// muxer
// ---------------------------------------------------------------------------------

struct MuxState {
    block_align: u64,
    frames_pos: u64,
    ssnd_size_pos: u64,
    bytes: u64,
}

pub struct AiffMuxer {
    out: Output,
    st: Option<MuxState>,
}

pub fn create(out: Output, _opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(AiffMuxer { out, st: None }))
}

fn not_started() -> Error {
    Error::invalid("muxer: write_header was not called")
}

impl Muxer for AiffMuxer {
    fn write_header(&mut self, streams: &[Stream], metadata: &Metadata) -> Result<()> {
        let s = single_audio(streams, "aiff")?;
        let p = &s.params;
        use CodecId::*;
        let (comp, bits): (Option<&[u8; 4]>, u16) = match p.codec_id {
            PcmS8 => (None, 8),
            PcmS16be => (None, 16),
            PcmS24be => (None, 24),
            PcmS32be => (None, 32),
            PcmU8 => (Some(b"raw "), 8),
            PcmS16le => (Some(b"sowt"), 16),
            PcmF32be => (Some(b"fl32"), 32),
            PcmF64be => (Some(b"fl64"), 64),
            PcmAlaw => (Some(b"alaw"), 8),
            PcmMulaw => (Some(b"ulaw"), 8),
            id => return Err(Error::unsupported(format!("aiff muxer: codec '{id}' is not supported"))),
        };
        if p.channels > i16::MAX as u16 {
            return Err(Error::arg("aiff muxer: too many channels"));
        }
        let block_align = p.channels as u64 * (bits as u64 / 8);
        let out = &mut self.out;
        // Sizes are patched in the trailer; on a pipe they stay "unknown", which readers
        // (ffmpeg included) take as "until the end of the stream".
        out.put_tag(b"FORM")?;
        out.put_u32be(UNKNOWN_SIZE)?;
        out.put_tag(if comp.is_some() { b"AIFC" } else { b"AIFF" })?;
        if comp.is_some() {
            out.put_tag(b"FVER")?;
            out.put_u32be(4)?;
            out.put_u32be(AIFC_VERSION)?;
        }
        out.put_tag(b"COMM")?;
        out.put_u32be(if comp.is_some() { 24 } else { 18 })?;
        out.put_u16be(p.channels)?;
        let frames_pos = out.tell();
        out.put_u32be(0)?;
        out.put_u16be(bits)?;
        out.write(&u32_to_ext80(p.sample_rate))?;
        if let Some(c) = comp {
            out.put_tag(c)?;
            out.put_u16be(0)?; // empty compression name (pascal string + pad)
        }
        for (tag, key) in TEXT_CHUNKS {
            // AUTH is "author" in ffmpeg's dictionary; fall back to the more common "artist"
            let v = metadata.get_ci(key).or_else(|| if *key == "author" { metadata.get_ci("artist") } else { None });
            let Some(v) = v else { continue };
            if v.is_empty() || v.len() > 1 << 20 {
                continue;
            }
            out.put_tag(tag)?;
            out.put_u32be(v.len() as u32)?;
            out.write(v.as_bytes())?;
            if v.len() % 2 == 1 {
                out.put_u8(0)?;
            }
        }
        out.put_tag(b"SSND")?;
        let ssnd_size_pos = out.tell();
        out.put_u32be(UNKNOWN_SIZE)?;
        out.put_u32be(0)?; // offset
        out.put_u32be(0)?; // block size
        self.st = Some(MuxState { block_align, frames_pos, ssnd_size_pos, bytes: 0 });
        Ok(())
    }
    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        let st = self.st.as_mut().ok_or_else(not_started)?;
        self.out.write(&packet.data)?;
        st.bytes += packet.data.len() as u64;
        Ok(())
    }
    fn write_trailer(&mut self) -> Result<()> {
        let st = self.st.as_mut().ok_or_else(not_started)?;
        let out = &mut self.out;
        if st.bytes % 2 == 1 {
            out.put_u8(0)?;
        }
        if out.is_seekable() {
            let total = out.tell();
            let clamp = |v: u64| v.min(u32::MAX as u64) as u32;
            out.seek(4)?;
            out.put_u32be(clamp(total - 8))?;
            out.seek(st.frames_pos)?;
            out.put_u32be(clamp(st.bytes / st.block_align.max(1)))?;
            out.seek(st.ssnd_size_pos)?;
            out.put_u32be(clamp(st.bytes + 8))?;
            out.seek_end()?;
        }
        out.flush()
    }
}
