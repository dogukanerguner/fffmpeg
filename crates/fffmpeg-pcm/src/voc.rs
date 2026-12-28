//! Creative Voice (`voc`): a header and a chain of blocks (type byte, 24-bit size, body).
use crate::common::{audio_stream, pcm_params, single_audio};
use fffmpeg_core::{
    CodecId, CodecParameters, Demuxer, Error, Input, Metadata, Muxer, Options, Output, Packet, ProbeData, Rational,
    Result, Stream,
};

const MAGIC: &[u8; 20] = b"Creative Voice File\x1a";
const HEADER: u64 = 26;
const VERSION: u16 = 0x0114;
/// Bytes per packet, as ffmpeg's reader cuts a block.
const PACKET: usize = 2048;

const END: u8 = 0;
const DATA: u8 = 1;
const MORE: u8 = 2;
const EXTENDED: u8 = 8;
const NEW_DATA: u8 = 9;

fn codec_of(tag: u16) -> Option<CodecId> {
    Some(match tag {
        0 => CodecId::PcmU8,
        4 => CodecId::PcmS16le,
        6 => CodecId::PcmAlaw,
        7 => CodecId::PcmMulaw,
        _ => return None,
    })
}

pub fn probe(p: &ProbeData) -> u32 {
    let b = p.buf;
    if b.len() < HEADER as usize || &b[..20] != MAGIC {
        return 0;
    }
    let u16at = |i: usize| u16::from_le_bytes([b[i], b[i + 1]]);
    // the check word is made of the version
    if u16at(24) == (!u16at(22)).wrapping_add(0x1234) {
        100
    } else {
        10
    }
}

pub struct VocDemuxer {
    input: Input,
    streams: Vec<Stream>,
    metadata: Metadata,
    params: CodecParameters,
    /// Bytes left in the block being read.
    left: usize,
    samples: i64,
}

/// Go to the next block with audio. Returns its size and, if it states them, the parameters.
fn next_block(input: &mut Input) -> Result<(usize, Option<CodecParameters>)> {
    let mut extended: Option<(u32, u16)> = None;
    loop {
        let kind = input.read_u8()?;
        if kind == END {
            return Err(Error::Eof);
        }
        let b = input.read_vec(3)?;
        let size = u32::from_le_bytes([b[0], b[1], b[2], 0]) as usize;
        match kind {
            DATA if size >= 2 => {
                let (rate, tag) = (input.read_u8()?, input.read_u8()?);
                let (rate, channels) = extended.unwrap_or((1_000_000 / (256 - rate as u32), 1));
                return Ok((size - 2, Some(params_of(tag as u16, rate, channels)?)));
            }
            MORE => return Ok((size, None)),
            EXTENDED if size >= 4 => {
                let time = input.read_u16le()?;
                input.skip(1)?;
                let channels = input.read_u8()? as u16 + 1;
                extended = Some((256_000_000 / (65_536 - time as u32) / channels as u32, channels));
                input.skip(size as u64 - 4)?;
            }
            NEW_DATA if size >= 12 => {
                let rate = input.read_u32le()?;
                input.skip(1)?;
                let channels = input.read_u8()? as u16;
                let tag = input.read_u16le()?;
                input.skip(4)?;
                return Ok((size - 12, Some(params_of(tag, rate, channels)?)));
            }
            _ => input.skip(size as u64)?,
        }
    }
}

fn params_of(tag: u16, rate: u32, channels: u16) -> Result<CodecParameters> {
    let id = codec_of(tag).ok_or_else(|| Error::unsupported(format!("voc: codec {tag}")))?;
    pcm_params(id, rate, channels)
}

pub fn open(mut input: Input, _opts: &Options) -> Result<Box<dyn Demuxer>> {
    if input.read_vec(20).ok().as_deref() != Some(MAGIC) {
        return Err(Error::invalid("voc: missing header"));
    }
    let header = input.read_u16le()? as u64;
    if header < HEADER {
        return Err(Error::invalid("voc: invalid header size"));
    }
    input.skip(header - 22)?;
    let (left, params) = match next_block(&mut input) {
        Ok((n, Some(p))) => (n, p),
        Ok((_, None)) | Err(Error::Eof) => return Err(Error::invalid("voc: no audio")),
        Err(e) => return Err(e),
    };
    // like ffmpeg: everything behind the header counts as audio
    let block = params.block_align.max(1) as u64;
    let total = input.size().map(|n| (n.saturating_sub(header) + block / 2) / block);
    let stream = audio_stream(params.clone(), total);
    Ok(Box::new(VocDemuxer { input, streams: vec![stream], metadata: Metadata::new(), params, left, samples: 0 }))
}

impl Demuxer for VocDemuxer {
    fn streams(&self) -> &[Stream] {
        &self.streams
    }
    fn metadata(&self) -> &Metadata {
        &self.metadata
    }
    fn read_packet(&mut self) -> Result<Packet> {
        let block = self.params.block_align.max(1) as usize;
        while self.left == 0 {
            let (n, params) = next_block(&mut self.input)?;
            if params.is_some_and(|p| {
                (p.codec_id, p.channels, p.sample_rate)
                    != (self.params.codec_id, self.params.channels, self.params.sample_rate)
            }) {
                return Err(Error::unsupported("voc: the audio parameters change in the file"));
            }
            self.left = n;
        }
        let pos = self.input.tell();
        let data = self.input.read_up_to(self.left.min((PACKET / block).max(1) * block))?;
        if data.is_empty() {
            return Err(Error::Eof);
        }
        self.left -= data.len();
        let samples = (data.len() / block) as i64;
        let mut p = Packet::new(0, data);
        p.pts = Some(self.samples);
        p.dts = p.pts;
        p.duration = samples;
        p.time_base = Rational::new(1, self.params.sample_rate as i64);
        p.key = true;
        p.pos = Some(pos);
        self.samples += samples;
        Ok(p)
    }
}

pub struct VocMuxer {
    out: Output,
    params: Option<CodecParameters>,
    first: bool,
}

pub fn create(out: Output, _opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(VocMuxer { out, params: None, first: true }))
}

impl VocMuxer {
    fn block(&mut self, kind: u8, size: usize) -> Result<()> {
        if size >= 1 << 24 {
            return Err(Error::invalid("voc muxer: packet too large"));
        }
        self.out.write(&[kind])?;
        self.out.write(&(size as u32).to_le_bytes()[..3])
    }
}

impl Muxer for VocMuxer {
    fn write_header(&mut self, streams: &[Stream], _metadata: &Metadata) -> Result<()> {
        let p = &single_audio(streams, "voc")?.params;
        if (0..8).all(|t| codec_of(t) != Some(p.codec_id)) {
            return Err(Error::unsupported(format!("voc muxer: codec '{}' is not supported", p.codec_id)));
        }
        if p.channels > 255 {
            return Err(Error::arg("voc muxer: too many channels"));
        }
        self.params = Some(p.clone());
        self.out.write(MAGIC)?;
        self.out.put_u16le(HEADER as u16)?;
        self.out.put_u16le(VERSION)?;
        self.out.put_u16le((!VERSION).wrapping_add(0x1234))
    }
    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        let Some(p) = &self.params else {
            return Err(Error::invalid("muxer: write_header was not called"));
        };
        let (id, rate, channels) = (p.codec_id, p.sample_rate.max(1), p.channels.max(1));
        let bits = p.bits_per_sample.max(8) as u8;
        let len = packet.data.len();
        if !std::mem::take(&mut self.first) {
            self.block(MORE, len)?;
        } else if id == CodecId::PcmU8 {
            // the old blocks hold a time constant instead of the sample rate
            if channels > 1 {
                let all = rate as u64 * channels as u64;
                self.block(EXTENDED, 4)?;
                self.out.put_u16le((65_536 - ((256_000_000 + all / 2) / all).min(65_536)) as u16)?;
                self.out.write(&[0, (channels - 1) as u8])?;
            }
            self.block(DATA, len + 2)?;
            self.out.write(&[(256 - ((1_000_000 + rate / 2) / rate).min(256)) as u8, 0])?;
        } else {
            let tag = (0..8).find(|t| codec_of(*t) == Some(id)).unwrap_or(4);
            self.block(NEW_DATA, len + 12)?;
            self.out.put_u32le(rate)?;
            self.out.write(&[bits, channels as u8])?;
            self.out.put_u16le(tag)?;
            self.out.put_u32le(0)?;
        }
        self.out.write(&packet.data)
    }
    fn write_trailer(&mut self) -> Result<()> {
        self.out.write(&[END])?;
        self.out.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(d: Vec<u8>) -> Result<(CodecParameters, Vec<u8>)> {
        let mut r = open(Input::from_memory(d, "x.voc"), &Options::new())?;
        let p = r.streams()[0].params.clone();
        let mut all = Vec::new();
        loop {
            match r.read_packet() {
                Ok(p) => all.extend_from_slice(&p.data),
                Err(Error::Eof) => return Ok((p, all)),
                Err(e) => return Err(e),
            }
        }
    }

    #[test]
    fn reads_every_kind_of_block() {
        // the headers ffmpeg writes: 8 bit stereo at 44.1 kHz, then 16 bit
        let head = b"Creative Voice File\x1a\x1a\0\x14\x01\x1f\x11";
        let mut d = head.to_vec();
        d.extend_from_slice(b"\x08\x04\0\0\xaa\xf4\0\x01\x01\x06\0\0\xe9\0abcd");
        d.extend_from_slice(b"\x05\x02\0\0x\0\x02\x02\0\0ef\0");
        let (p, a) = read(d.clone()).unwrap();
        assert_eq!((p.codec_id, p.sample_rate, p.channels, &a[..]), (CodecId::PcmU8, 44107, 2, &b"abcdef"[..]));
        assert_eq!(probe(&ProbeData { buf: &d, filename: "" }), 100);
        let mut e = head.to_vec();
        e.extend_from_slice(b"\x09\x10\0\0\x44\xac\0\0\x10\x02\x04\0\0\0\0\0abcd");
        let (p, a) = read(e.clone()).unwrap();
        assert_eq!((p.codec_id, p.sample_rate, p.channels, &a[..]), (CodecId::PcmS16le, 44100, 2, &b"abcd"[..]));
        for file in [d, e] {
            for n in 0..file.len() {
                let _ = read(file[..n].to_vec());
                let mut bad = file.clone();
                bad[n] ^= 0xff;
                let _ = read(bad);
            }
        }
    }
}
