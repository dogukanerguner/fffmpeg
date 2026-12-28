//! Helpers shared by the container implementations of this crate.
use crate::adpcm;
use crate::pcm::pcm_layout;
use fffmpeg_core::rational::{rescale, rescale_floor};
use fffmpeg_core::{CodecId, CodecParameters, Error, Input, MediaType, Packet, Rational, Result, Stream};

/// Sample frames per packet for ADPCM payloads.
pub(crate) const PACKET_FRAMES: usize = 4096;

/// Sample frames per packet of plain PCM, as ffmpeg's WAV, AU and raw PCM demuxers
/// cut it: about a tenth of a second, rounded down to a power of two (4096 at 44.1
/// and 48 kHz, 16384 at 192 kHz, 512 at 8 kHz). The frame boundaries are visible
/// downstream wherever ffmpeg's processing depends on them (the output blocks of its
/// resampler), so they are kept the same.
pub(crate) fn pcm_packet_frames(sample_rate: u32) -> usize {
    1usize << (sample_rate / 10).max(1).ilog2()
}

/// Reads a contiguous region of constant-size blocks as packets.
///
/// For PCM a block is one sample frame; for ADPCM it is one codec block that decodes to
/// `block_samples` frames.
pub(crate) struct Chunker {
    pub input: Input,
    /// First payload byte.
    pub start: u64,
    /// One past the last payload byte; `None` = until end of input.
    pub end: Option<u64>,
    /// Absolute position of the next unread payload byte.
    pub pos: u64,
    pub block: usize,
    pub block_samples: u64,
    pub packet_blocks: usize,
    /// Hand out the odd bytes at the end of a cut file with the last packet, like ffmpeg's WAV
    /// reader (its duration counts whole sample frames only).
    pub keep_tail: bool,
    pub time_base: Rational,
}

impl Chunker {
    pub fn new(input: Input, start: u64, end: Option<u64>, params: &CodecParameters) -> Chunker {
        let block = (params.block_align as usize).max(1);
        let block_samples = match params.codec_id {
            CodecId::AdpcmImaWav | CodecId::AdpcmMs => {
                adpcm::block_samples(params.codec_id, block, params.channels as usize).max(1) as u64
            }
            CodecId::AdpcmG722 => 2,
            _ => 1,
        };
        // never more than ~1 MiB for absurdly wide frames
        let frames = if block_samples <= 2 { pcm_packet_frames(params.sample_rate) } else { PACKET_FRAMES };
        let packet_blocks = (frames / block_samples as usize).min((1 << 20) / block).max(1);
        Chunker {
            input,
            start,
            end,
            pos: start,
            block,
            block_samples,
            packet_blocks,
            keep_tail: false,
            time_base: Rational::new(1, params.sample_rate.max(1) as i64),
        }
    }

    /// Total number of sample frames, when the payload size is known.
    pub fn total_samples(&self) -> Option<u64> {
        let bytes = self.end?.saturating_sub(self.start);
        Some(bytes / self.block as u64 * self.block_samples)
    }

    /// Read up to `want` bytes of payload from the current position.
    pub fn read_bytes(&mut self, want: usize) -> Result<Vec<u8>> {
        let want = match self.end {
            Some(e) => (e.saturating_sub(self.pos)).min(want as u64) as usize,
            None => want,
        };
        if want == 0 {
            return Err(Error::Eof);
        }
        let data = self.input.read_up_to(want)?;
        if data.is_empty() {
            return Err(Error::Eof);
        }
        Ok(data)
    }

    pub fn read_packet(&mut self) -> Result<Packet> {
        let block = self.block;
        let mut data = self.read_bytes(self.packet_blocks * block)?;
        let got = data.len();
        let pos = self.pos;
        self.pos += got as u64;
        let mut blocks = got / block;
        if got % block != 0 {
            if self.block_samples > 1 && got % block >= 16 {
                // A truncated final ADPCM block still decodes partially.
                blocks += 1;
            } else if !(self.keep_tail && self.block_samples == 1 && blocks > 0) {
                // Never emit a split sample frame.
                data.truncate(blocks * block);
                if data.is_empty() {
                    return Err(Error::Eof);
                }
            }
        }
        let index = (pos - self.start) / block as u64;
        let mut pkt = Packet::new(0, data);
        pkt.pts = Some((index * self.block_samples) as i64);
        pkt.dts = pkt.pts;
        pkt.duration = (blocks as u64 * self.block_samples) as i64;
        pkt.time_base = self.time_base;
        pkt.key = true;
        pkt.pos = Some(pos);
        Ok(pkt)
    }

    /// Seek to the block containing `ts_us`. Plain PCM (blocks of one sample) goes to
    /// the *nearest* sample, as ffmpeg does: that is the sample a `-ss` of that time
    /// begins with, so the packets, and with them the frames, begin there too.
    pub fn seek(&mut self, ts_us: i64) -> Result<()> {
        let floor = rescale_floor(ts_us.max(0), Rational::MICROS, self.time_base).max(0) as u64;
        let nearest = rescale(ts_us.max(0), Rational::MICROS, self.time_base).max(0) as u64;
        let at = |frame: u64| self.start.saturating_add((frame / self.block_samples).saturating_mul(self.block as u64));
        let end = self.end.or(self.input.size());
        // (a time inside the last sample is not rounded up past the end)
        let rounds = self.block_samples == 1 && end.map_or(true, |e| at(nearest) < e || at(floor) >= e);
        let mut target = at(if rounds { nearest } else { floor });
        if let Some(e) = end {
            if target > e {
                target = self.start + (e.saturating_sub(self.start)) / self.block as u64 * self.block as u64;
            }
        }
        self.seek_abs(target)
    }

    pub fn seek_abs(&mut self, target: u64) -> Result<()> {
        if target == self.pos {
            return Ok(());
        }
        if !self.input.is_seekable() && target < self.pos {
            return Err(Error::unsupported("cannot seek backwards in a non-seekable input"));
        }
        self.input.seek(target)?;
        self.pos = target;
        Ok(())
    }
}

/// Fill the derived PCM fields (`sample_fmt`, `bits_per_sample`, `block_align`, `bit_rate`).
pub(crate) fn pcm_params(id: CodecId, sample_rate: u32, channels: u16) -> Result<CodecParameters> {
    let (bytes, fmt) = pcm_layout(id).ok_or_else(|| Error::unsupported(format!("'{id}' is not a PCM codec")))?;
    if channels == 0 {
        return Err(Error::invalid("audio stream without channels"));
    }
    if sample_rate == 0 {
        return Err(Error::invalid("audio stream without a sample rate"));
    }
    let mut p = CodecParameters::audio(id, sample_rate, channels, fmt);
    p.bits_per_sample = bytes as u32 * 8;
    p.block_align = bytes as u32 * channels as u32;
    p.bit_rate = sample_rate as u64 * p.block_align as u64 * 8;
    Ok(p)
}

/// Build the single audio stream of a PCM style container.
pub(crate) fn audio_stream(params: CodecParameters, total_samples: Option<u64>) -> Stream {
    let tb = Rational::new(1, params.sample_rate.max(1) as i64);
    let mut st = Stream::new(0, params, tb);
    st.start_time = Some(0);
    st.duration = total_samples.map(|n| n as i64);
    st
}

/// The one audio stream a single-stream audio muxer accepts.
pub(crate) fn single_audio<'a>(streams: &'a [Stream], format: &str) -> Result<&'a Stream> {
    match streams {
        [s] if s.params.media_type == MediaType::Audio => {
            if s.params.channels == 0 || s.params.sample_rate == 0 {
                return Err(Error::arg(format!("{format} muxer: channel count / sample rate not set")));
            }
            Ok(s)
        }
        _ => Err(Error::arg(format!("{format} muxer does not support more than one stream of type audio"))),
    }
}

/// Default WAVE channel mask for a channel count (0 = unspecified): ffmpeg's default
/// layouts (four channels are `4.0`, not `quad`).
pub(crate) fn default_channel_mask(channels: u16) -> u32 {
    match channels {
        1 => 0x4,
        2 => 0x3,
        3 => 0xB,
        4 => 0x107,
        5 => 0x37,
        6 => 0x3F,
        7 => 0x70F,
        8 => 0x63F,
        _ => 0,
    }
}

/// Decode metadata text: UTF-8 when valid, Latin-1 otherwise; cut at the first NUL.
pub(crate) fn text(bytes: &[u8]) -> String {
    let bytes = match bytes.iter().position(|&b| b == 0) {
        Some(i) => &bytes[..i],
        None => bytes,
    };
    match std::str::from_utf8(bytes) {
        Ok(s) => s.trim_end().to_string(),
        Err(_) => bytes.iter().map(|&b| b as char).collect::<String>().trim_end().to_string(),
    }
}
