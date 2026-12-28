//! Sun / NeXT audio (`au`).
use crate::common::{audio_stream, pcm_params, single_audio, text, Chunker};
use fffmpeg_core::{
    CodecId, Demuxer, Error, Input, Metadata, Muxer, Options, Output, Packet, ProbeData, Result, Stream,
};

const UNKNOWN_SIZE: u32 = 0xFFFF_FFFF;
/// Metadata stored as `Key=value` lines in the annotation field: `(name in the file, metadata key)`.
const ANNOTATION_KEYS: &[(&str, &str)] =
    &[("Title", "title"), ("Artist", "artist"), ("Album", "album"), ("Track", "track"), ("Genre", "genre")];

fn codec_of(encoding: u32) -> Option<CodecId> {
    Some(match encoding {
        1 => CodecId::PcmMulaw,
        2 => CodecId::PcmS8,
        3 => CodecId::PcmS16be,
        4 => CodecId::PcmS24be,
        5 => CodecId::PcmS32be,
        6 => CodecId::PcmF32be,
        7 => CodecId::PcmF64be,
        24 => CodecId::AdpcmG722,
        27 => CodecId::PcmAlaw,
        _ => return None,
    })
}

fn encoding_of(id: CodecId) -> Option<u32> {
    (1..=27).find(|&e| codec_of(e) == Some(id))
}

pub fn probe(p: &ProbeData) -> u32 {
    let b = p.buf;
    if b.len() < 24 || &b[..4] != b".snd" {
        return 0;
    }
    let be = |at: usize| u32::from_be_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]);
    if be(4) >= 24 && be(12) != 0 && be(12) < 64 && be(16) != 0 && be(20) != 0 {
        100
    } else {
        25
    }
}

pub struct AuDemuxer {
    streams: Vec<Stream>,
    metadata: Metadata,
    ck: Chunker,
}

pub fn open(mut input: Input, _opts: &Options) -> Result<Box<dyn Demuxer>> {
    if &input.read_tag()? != b".snd" {
        return Err(Error::invalid("au: missing .snd header"));
    }
    let header = input.read_u32be()?;
    let size = input.read_u32be()?;
    let encoding = input.read_u32be()?;
    let rate = input.read_u32be()?;
    let channels = input.read_u32be()?;
    if header < 24 {
        return Err(Error::invalid("au: invalid header size"));
    }
    let id = codec_of(encoding).ok_or_else(|| Error::unsupported(format!("au: encoding {encoding}")))?;
    if channels == 0 || channels > 65535 {
        return Err(Error::invalid("au: invalid channel count"));
    }
    let params = match id {
        CodecId::AdpcmG722 if rate > 0 => {
            fffmpeg_core::CodecParameters { codec_tag: encoding, ..crate::g722::params(rate) }
        }
        _ => pcm_params(id, rate, channels as u16)?,
    };
    let mut metadata = Metadata::new();
    let ann = header as u64 - 24;
    if ann > 0 && ann <= 1 << 20 {
        let raw = input.read_vec(ann as usize).map_err(|_| Error::invalid("au: truncated header"))?;
        for line in text(&raw).lines() {
            if let Some((k, v)) = line.split_once('=') {
                let key = ANNOTATION_KEYS.iter().find(|(name, _)| name.eq_ignore_ascii_case(k.trim()));
                if let (Some((_, key)), false) = (key, v.trim().is_empty()) {
                    metadata.set(*key, v.trim());
                }
            }
        }
    } else {
        input.seek(header as u64).map_err(|_| Error::invalid("au: truncated header"))?;
    }
    let start = header as u64;
    let mut end = (size != UNKNOWN_SIZE && size != 0).then(|| start + size as u64);
    match (end, input.size()) {
        (Some(e), Some(total)) if e > total => end = Some(total.max(start)),
        (None, Some(total)) => end = Some(total.max(start)),
        _ => {}
    }
    let ck = Chunker::new(input, start, end, &params);
    let stream = audio_stream(params, ck.total_samples());
    Ok(Box::new(AuDemuxer { streams: vec![stream], metadata, ck }))
}

impl Demuxer for AuDemuxer {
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
            return Err(Error::unsupported("au: input is not seekable"));
        }
        self.ck.seek(ts_us)
    }
}

pub struct AuMuxer {
    out: Output,
    started: bool,
    bytes: u64,
}

pub fn create(out: Output, _opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(AuMuxer { out, started: false, bytes: 0 }))
}

impl Muxer for AuMuxer {
    fn write_header(&mut self, streams: &[Stream], metadata: &Metadata) -> Result<()> {
        let s = single_audio(streams, "au")?;
        let encoding = encoding_of(s.params.codec_id)
            .ok_or_else(|| Error::unsupported(format!("au muxer: codec '{}' is not supported", s.params.codec_id)))?;
        let mut ann = Vec::new();
        for (name, key) in ANNOTATION_KEYS {
            if let Some(v) = metadata.get_ci(key) {
                if !v.is_empty() && v.len() < 4096 && !v.contains('\n') {
                    ann.extend_from_slice(format!("{name}={v}\n").as_bytes());
                }
            }
        }
        // NUL terminated, at least 8 bytes, a multiple of 8
        ann.push(0);
        ann.resize(ann.len().div_ceil(8) * 8, 0);
        let out = &mut self.out;
        out.put_tag(b".snd")?;
        out.put_u32be(24 + ann.len() as u32)?;
        out.put_u32be(UNKNOWN_SIZE)?;
        out.put_u32be(encoding)?;
        out.put_u32be(s.params.sample_rate)?;
        out.put_u32be(s.params.channels as u32)?;
        out.write(&ann)?;
        self.started = true;
        Ok(())
    }
    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        if !self.started {
            return Err(Error::invalid("muxer: write_header was not called"));
        }
        self.out.write(&packet.data)?;
        self.bytes += packet.data.len() as u64;
        Ok(())
    }
    fn write_trailer(&mut self) -> Result<()> {
        if !self.started {
            return Err(Error::invalid("muxer: write_header was not called"));
        }
        if self.out.is_seekable() && self.bytes < UNKNOWN_SIZE as u64 {
            self.out.seek(8)?;
            self.out.put_u32be(self.bytes as u32)?;
            self.out.seek_end()?;
        }
        self.out.flush()
    }
}
