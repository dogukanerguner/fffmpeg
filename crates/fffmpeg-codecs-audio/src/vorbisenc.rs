//! Vorbis encoder (`libvorbis`) bridged from `vorbis-enc`, a pure-Rust port of the
//! aoTuV-tuned libvorbis encoder.
//!
//! The backend writes an Ogg stream; this module takes the pages apart again and hands
//! out the raw Vorbis packets, with the three header packets as Xiph-laced `extradata`.
//!
//! Options: `q` (quality −1 … 10 like `-q:a` of libvorbis; default 3 when no bit rate
//! is given), `bit_rate` (average bit rate, managed mode), `minrate` / `maxrate`
//! (bits per second, managed mode).
//!
//! Timing follows ffmpeg: the first audio packet only primes the decoder (it decodes
//! to nothing), so it is stamped `first_pts − d0` with duration `d0` (half its block
//! size) and the second packet starts at `first_pts`. `initial_padding` is therefore 0.
//! The last packet's duration is cut to end exactly with the input.
use std::io::Write;
use std::num::{NonZeroU32, NonZeroU8};
use std::sync::{Arc, Mutex};

use fffmpeg_core::{CodecId, CodecParameters, Encoder, EncoderConfig, Error, Frame, Packet, Result, SampleFormat};
use vorbis_enc::{BitrateManagementStrategy, EncoderBuilder};

use crate::util::{audio_frame, parse_bitrate, PacketClock, PacketQueue, VORBIS_TO_NATIVE};

/// The byte sink the backend writes its Ogg pages to.
#[derive(Clone, Default)]
struct SharedSink(Arc<Mutex<Vec<u8>>>);

impl SharedSink {
    fn take(&self) -> Vec<u8> {
        match self.0.lock() {
            Ok(mut v) => std::mem::take(&mut *v),
            Err(poisoned) => std::mem::take(&mut *poisoned.into_inner()),
        }
    }
}

impl Write for SharedSink {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self.0.lock() {
            Ok(mut v) => v.extend_from_slice(buf),
            Err(poisoned) => poisoned.into_inner().extend_from_slice(buf),
        }
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// A packet recovered from the Ogg stream.
struct OggPacket {
    data: Vec<u8>,
    /// Granule position of its page, if it is the last packet completed on that page.
    granule: Option<i64>,
}

/// Incremental Ogg page parser (RFC 3533) for a single logical stream.
#[derive(Default)]
struct OggDepacketizer {
    buf: Vec<u8>,
    partial: Vec<u8>,
}

impl OggDepacketizer {
    fn feed(&mut self, bytes: &[u8], out: &mut Vec<OggPacket>) -> Result<()> {
        self.buf.extend_from_slice(bytes);
        let mut pos = 0;
        loop {
            let rest = &self.buf[pos..];
            if rest.len() < 27 {
                break;
            }
            if &rest[..4] != b"OggS" {
                return Err(Error::invalid("libvorbis: encoder produced a malformed Ogg stream"));
            }
            let nsegs = rest[26] as usize;
            if rest.len() < 27 + nsegs {
                break;
            }
            let lacing = &rest[27..27 + nsegs];
            let body_len: usize = lacing.iter().map(|&l| l as usize).sum();
            if rest.len() < 27 + nsegs + body_len {
                break;
            }
            let granule =
                i64::from_le_bytes([rest[6], rest[7], rest[8], rest[9], rest[10], rest[11], rest[12], rest[13]]);
            let first = out.len();
            let mut off = 27 + nsegs;
            for &l in lacing {
                self.partial.extend_from_slice(&rest[off..off + l as usize]);
                off += l as usize;
                if l < 255 {
                    out.push(OggPacket { data: std::mem::take(&mut self.partial), granule: None });
                }
            }
            if out.len() > first && granule >= 0 {
                if let Some(last) = out.last_mut() {
                    last.granule = Some(granule);
                }
            }
            pos += off;
        }
        self.buf.drain(..pos);
        Ok(())
    }
}

/// Block sizes and the block flag of every mode, recovered from the Vorbis headers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct VorbisModes {
    /// Short and long block size in samples.
    pub blocksize: [usize; 2],
    /// `true` = the mode uses the long block.
    pub block_flag: Vec<bool>,
    /// Bits used for the mode number in each audio packet.
    pub mode_bits: u32,
}

impl VorbisModes {
    /// Recover the mode table from the identification and setup headers.
    ///
    /// The mode list is the last thing in the setup header (Vorbis I §4.2.4): a 6-bit
    /// count, then per mode a block flag, two 16-bit fields that must be zero and an
    /// 8-bit mapping number, then the framing bit. It is read backwards from the
    /// framing bit, which avoids decoding the codebooks before it.
    pub(crate) fn parse(ident: &[u8], setup: &[u8]) -> Result<VorbisModes> {
        if ident.len() < 30 || ident[0] != 1 || &ident[1..7] != b"vorbis" {
            return Err(Error::invalid("vorbis: bad identification header"));
        }
        let exp0 = (ident[28] & 0x0f) as u32;
        let exp1 = (ident[28] >> 4) as u32;
        if !(6..=13).contains(&exp0) || !(6..=13).contains(&exp1) || exp0 > exp1 {
            return Err(Error::invalid("vorbis: bad block sizes"));
        }
        if setup.len() < 8 || setup[0] != 5 || &setup[1..7] != b"vorbis" {
            return Err(Error::invalid("vorbis: bad setup header"));
        }
        let bit = |i: usize| (setup[i / 8] >> (i % 8)) & 1;
        let bits = |start: usize, n: usize| (0..n).fold(0u32, |v, k| v | ((bit(start + k) as u32) << k));
        // The framing bit is the last set bit of the packet.
        let total = setup.len() * 8;
        let framing =
            (0..total).rev().find(|&i| bit(i) == 1).ok_or_else(|| Error::invalid("vorbis: empty setup header"))?;
        const MODE_BITS: usize = 1 + 16 + 16 + 8;
        let floor = 7 * 8 + 6; // header signature and the count field itself
        let mut best: Option<usize> = None;
        for n in 1..=64usize {
            let Some(start) = framing.checked_sub(n * MODE_BITS) else { break };
            if start < floor {
                break;
            }
            // The n-th mode from the end must have zero window and transform types.
            if bits(start + 1, 16) != 0 || bits(start + 17, 16) != 0 {
                break;
            }
            if bits(start - 6, 6) as usize + 1 == n {
                best = Some(n);
            }
        }
        let n = best.ok_or_else(|| Error::invalid("vorbis: cannot locate the mode table"))?;
        let start = framing - n * MODE_BITS;
        let block_flag = (0..n).map(|m| bit(start + m * MODE_BITS) == 1).collect();
        let mode_bits = usize::BITS - (n - 1).leading_zeros();
        Ok(VorbisModes { blocksize: [1 << exp0, 1 << exp1], block_flag, mode_bits })
    }

    /// Block size of an audio packet; `None` for header or malformed packets.
    pub(crate) fn packet_blocksize(&self, packet: &[u8]) -> Option<usize> {
        let first = *packet.first()?;
        if first & 1 != 0 {
            return None;
        }
        let mode = ((first >> 1) as usize) & ((1usize << self.mode_bits) - 1);
        let flag = *self.block_flag.get(mode)?;
        Some(self.blocksize[flag as usize])
    }
}

pub struct VorbisEncoder {
    enc: Option<vorbis_enc::Encoder<SharedSink>>,
    sink: SharedSink,
    ogg: OggDepacketizer,
    modes: VorbisModes,
    params: CodecParameters,
    channels: usize,
    /// Block size of the previous audio packet (0 before the first).
    prev_block: usize,
    /// Stream position (samples decoded) after the packets seen so far.
    position: i64,
    received: u64,
    clock: PacketClock,
    queue: PacketQueue,
}

fn codec_error(e: vorbis_enc::Error) -> Error {
    match e {
        vorbis_enc::Error::Unsupported => {
            Error::unsupported("libvorbis: no encoder setup for this sample rate / channel count / bit rate")
        }
        vorbis_enc::Error::InvalidQuality | vorbis_enc::Error::MissingBitrate => Error::arg(format!("libvorbis: {e}")),
        other => Error::invalid(format!("libvorbis: {other}")),
    }
}

fn rate_option(cfg: &EncoderConfig, key: &str) -> Result<Option<NonZeroU32>> {
    match cfg.options.get(key) {
        None => Ok(None),
        Some(s) => match parse_bitrate(s).and_then(|v| u32::try_from(v).ok()).and_then(NonZeroU32::new) {
            Some(v) => Ok(Some(v)),
            None => Err(Error::arg(format!("libvorbis: bad {key} '{s}'"))),
        },
    }
}

pub fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    let channels = cfg.params.channels as usize;
    if !(1..=8).contains(&channels) {
        return Err(Error::arg(format!("libvorbis: unsupported channel count {channels}")));
    }
    let rate =
        NonZeroU32::new(cfg.params.sample_rate).ok_or_else(|| Error::arg("libvorbis: sample rate is required"))?;
    let quality: Option<f32> = cfg.options.get_parsed("q")?;
    if let Some(q) = quality {
        if !(-1.0..=10.0).contains(&q) {
            return Err(Error::arg("libvorbis: q must be between -1 and 10"));
        }
    }
    let minimum = rate_option(cfg, "minrate")?;
    let maximum = rate_option(cfg, "maxrate")?;
    let average = u32::try_from(cfg.params.bit_rate).ok().and_then(NonZeroU32::new);
    let strategy = match (quality, average, minimum, maximum) {
        (Some(q), _, _, _) => BitrateManagementStrategy::QualityVbr { target_quality: q / 10.0 },
        (None, None, None, None) => BitrateManagementStrategy::QualityVbr { target_quality: 0.3 },
        (None, Some(avg), None, None) => BitrateManagementStrategy::Abr { average_bitrate: avg },
        (None, avg, min, max) => {
            BitrateManagementStrategy::Managed { minimum_bitrate: min, average_bitrate: avg, maximum_bitrate: max }
        }
    };
    let sink = SharedSink::default();
    let enc = EncoderBuilder::new(rate, NonZeroU8::new(channels as u8).unwrap_or(NonZeroU8::MIN), sink.clone())
        .bitrate_management_strategy(strategy)
        .build()
        .map_err(codec_error)?;

    // The three header packets are written (and flushed) by `build`.
    let mut ogg = OggDepacketizer::default();
    let mut headers = Vec::new();
    ogg.feed(&sink.take(), &mut headers)?;
    if headers.len() != 3 {
        return Err(Error::invalid("libvorbis: encoder did not produce the three Vorbis headers"));
    }
    let modes = VorbisModes::parse(&headers[0].data, &headers[2].data)?;
    let mut extradata = vec![2u8];
    for h in &headers[..2] {
        let mut n = h.data.len();
        while n >= 255 {
            extradata.push(255);
            n -= 255;
        }
        extradata.push(n as u8);
    }
    for h in &headers {
        extradata.extend_from_slice(&h.data);
    }

    let mut params = CodecParameters::audio(CodecId::Vorbis, rate.get(), channels as u16, SampleFormat::F32);
    params.extradata = extradata;
    // Nominal bit rate from the identification header, when the setup has one.
    let nominal =
        i32::from_le_bytes([headers[0].data[20], headers[0].data[21], headers[0].data[22], headers[0].data[23]]);
    params.bit_rate = if nominal > 0 { nominal as u64 } else { cfg.params.bit_rate };
    params.initial_padding = 0;

    Ok(Box::new(VorbisEncoder {
        enc: Some(enc),
        sink,
        ogg,
        modes,
        params,
        channels,
        prev_block: 0,
        position: 0,
        received: 0,
        clock: PacketClock::new(cfg.time_base, rate.get(), 0),
        queue: PacketQueue::default(),
    }))
}

impl VorbisEncoder {
    /// Turn the pages the backend has written since the last call into packets.
    fn collect(&mut self) -> Result<()> {
        let bytes = self.sink.take();
        if bytes.is_empty() {
            return Ok(());
        }
        let mut packets = Vec::new();
        self.ogg.feed(&bytes, &mut packets)?;
        for p in packets {
            let Some(block) = self.modes.packet_blocksize(&p.data) else {
                continue; // not an audio packet
            };
            let mut duration = if self.prev_block == 0 {
                // The priming packet: nominal duration d0, placed before the anchor.
                let d0 = block / 2;
                self.clock.set_delay(d0 as u32);
                self.position = -(d0 as i64);
                d0 as i64
            } else {
                ((self.prev_block + block) / 4) as i64
            };
            self.prev_block = block;
            // The page's granule position is authoritative for where its last packet
            // ends; this is what shortens the final packet of the stream.
            if let Some(granule) = p.granule {
                let end = self.position + duration;
                if granule < end {
                    duration = (granule - self.position).max(0);
                }
            }
            self.position += duration;
            let packet = self.clock.stamp(p.data, duration as usize);
            self.queue.push(packet);
        }
        Ok(())
    }
}

impl Encoder for VorbisEncoder {
    fn params(&self) -> &CodecParameters {
        &self.params
    }

    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        let a = audio_frame(frame)?;
        let Some(enc) = self.enc.as_mut() else {
            return Err(Error::arg("libvorbis: frame sent after flush"));
        };
        if a.data.channels() != self.channels {
            return Err(Error::arg(format!(
                "libvorbis: encoder configured for {} channels but received a frame with {}",
                self.channels,
                a.data.channels()
            )));
        }
        self.clock.see_frame(a.pts, a.time_base);
        if a.data.samples() == 0 {
            return Ok(());
        }
        let converted;
        let planes: &Vec<Vec<f32>> = match &a.data {
            fffmpeg_core::AudioData::F32(p) => p,
            other => {
                converted = other.to_f32();
                &converted
            }
        };
        // The backend wants channels in Vorbis order.
        let order = VORBIS_TO_NATIVE[self.channels];
        enc.encode_audio_block(order.iter().map(|&native| &planes[native][..])).map_err(codec_error)?;
        self.received += a.data.samples() as u64;
        self.collect()
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        self.queue.pop()
    }

    fn flush(&mut self) -> Result<()> {
        if let Some(enc) = self.enc.take() {
            enc.finish().map_err(codec_error)?;
            self.collect()?;
        }
        self.queue.flushed = true;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fffmpeg_core::{AudioData, AudioFrame, Rational};

    fn encode(
        rate: u32,
        ch: u16,
        opts: &[(&str, &str)],
        bit_rate: u64,
        total: usize,
    ) -> (CodecParameters, Vec<Packet>) {
        let mut params = CodecParameters::audio(CodecId::Vorbis, rate, ch, SampleFormat::F32);
        params.bit_rate = bit_rate;
        let mut cfg = EncoderConfig::new(params, Rational::new(1, rate as i64));
        for (k, v) in opts {
            cfg.options.set(*k, *v);
        }
        let mut enc = make_encoder(&cfg).unwrap();
        let mut packets = Vec::new();
        let mut pos = 0;
        while pos < total {
            let n = 1500.min(total - pos);
            let planes: Vec<Vec<f32>> = (0..ch)
                .map(|c| (pos..pos + n).map(|i| 0.3 * (i as f32 * 0.03 * (c + 1) as f32).sin()).collect())
                .collect();
            let mut f = AudioFrame::new(AudioData::F32(planes), rate);
            f.pts = Some(pos as i64);
            enc.send_frame(&Frame::Audio(f)).unwrap();
            while let Ok(p) = enc.receive_packet() {
                packets.push(p);
            }
            pos += n;
        }
        enc.flush().unwrap();
        loop {
            match enc.receive_packet() {
                Ok(p) => packets.push(p),
                Err(Error::Eof) => break,
                Err(e) => panic!("{e}"),
            }
        }
        (enc.params().clone(), packets)
    }

    #[test]
    fn headers_and_timeline() {
        let total = 44100 + 321;
        let (params, packets) = encode(44100, 2, &[], 0, total);
        // Xiph-laced extradata with the three headers.
        assert_eq!(params.extradata[0], 2);
        let id_len = params.extradata[1] as usize;
        assert_eq!(id_len, 30);
        assert!(packets.len() > 10);
        // Packet 0 primes the decoder and sits before the anchor.
        let d0 = packets[0].duration;
        assert!(d0 > 0);
        assert_eq!(packets[0].pts, Some(-d0));
        assert_eq!(packets[1].pts, Some(0));
        let mut expect = -d0;
        for p in &packets {
            assert_eq!(p.pts, Some(expect));
            assert_eq!(p.data[0] & 1, 0, "audio packets only");
            assert!(p.duration >= 0);
            expect += p.duration;
        }
        assert_eq!(expect, total as i64, "timeline ends with the input");
    }

    #[test]
    fn mode_table_is_found() {
        let (params, _) = encode(48000, 1, &[("q", "5")], 0, 4800);
        let e = &params.extradata;
        // Lacing: count byte, the identification header length (30, one byte), then the
        // comment header length in 255-terminated form.
        let l0 = e[1] as usize;
        let mut i = 2;
        let mut l1 = 0usize;
        while e[i] == 255 {
            l1 += 255;
            i += 1;
        }
        l1 += e[i] as usize;
        let hdr_start = i + 1;
        let ident = &e[hdr_start..hdr_start + l0];
        let setup = &e[hdr_start + l0 + l1..];
        let modes = VorbisModes::parse(ident, setup).unwrap();
        assert_eq!(modes.block_flag, vec![false, true]);
        assert_eq!(modes.mode_bits, 1);
        assert_eq!(modes.blocksize, [256, 2048]);
        // Garbage never panics.
        assert!(VorbisModes::parse(ident, &[5, b'v', b'o', b'r', b'b', b'i', b's', 0, 0]).is_err());
        assert!(VorbisModes::parse(&ident[..10], setup).is_err());
        // A truncated setup header may or may not look plausible, but must not panic.
        let _ = VorbisModes::parse(ident, &setup[..setup.len() / 2]);
    }

    #[test]
    fn managed_bitrate_and_bad_options() {
        let (params, _) = encode(44100, 2, &[], 128_000, 44100);
        assert_eq!(params.bit_rate, 128_000);
        // Quality drives the size.
        let size = |q: &str| encode(44100, 2, &[("q", q)], 0, 44100).1.iter().map(|p| p.data.len()).sum::<usize>();
        let (small, large) = (size("0"), size("9"));
        assert!(large > small, "q=9 gives {large} bytes, q=0 {small}");

        let mk = |rate, ch, opts: &[(&str, &str)]| {
            let mut cfg = EncoderConfig::new(
                CodecParameters::audio(CodecId::Vorbis, rate, ch, SampleFormat::F32),
                Rational::new(1, rate as i64),
            );
            for (k, v) in opts {
                cfg.options.set(*k, *v);
            }
            make_encoder(&cfg).map(|_| ())
        };
        assert!(mk(44100, 0, &[]).is_err());
        assert!(mk(44100, 9, &[]).is_err());
        assert!(mk(0, 2, &[]).is_err());
        assert!(mk(44100, 2, &[("q", "11")]).is_err());
        assert!(mk(44100, 2, &[("maxrate", "lots")]).is_err());
        assert!(mk(44100, 6, &[("q", "4")]).is_ok());
    }
}
