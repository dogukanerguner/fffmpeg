//! Opus decoder (`opus`) and encoder (`libopus`) bridged from `opus-pure`, a pure-Rust
//! implementation of RFC 6716 (SILK, CELT and hybrid modes, multistream surround).
//!
//! Payload: one Opus packet per `Packet`; `extradata`: the `OpusHead` structure of
//! RFC 7845 §5.1.
//!
//! Decoder: always decodes at 48 kHz to planar `f32` (mono / stereo, or 3–8 channels
//! with the Vorbis channel mapping family 1, reordered to the conventional layout),
//! applies the header's output gain, drops `initial_padding` leading samples (the
//! demuxer copies the pre-skip there) and trims a final packet whose duration, in a
//! 1/48000 time base, is shorter than its content.
//! Runs on several cores (`opusdec`) unless `threads=1`.
//!
//! Encoder options (ffmpeg `libopus` names): `application` (`audio` | `voip` |
//! `lowdelay`), `frame_duration` (ms: 2.5, 5, 10, 20, 40, 60, 80, 100, 120; default
//! 20), `vbr` (`on` | `off` | `constrained`; default `on`), `compression_level`
//! (0–10; default 10), `packet_loss` (percent), `fec` and `dtx` (booleans).
use fffmpeg_core::{
    CodecId, CodecParameters, Decoder, Encoder, EncoderConfig, Error, Frame, Options, Packet, Result, SampleFormat,
};
use opus_pure::{Application, ChannelLayout, OpusMSDecoder, OpusMSEncoder, RateControl};

use crate::opusdec::{Kernel, ParallelDecoder, Pcm};
use crate::util::{
    audio_frame, check_sample_format, DecoderOutput, PacketClock, PacketQueue, SampleFifo, VORBIS_TO_NATIVE,
};

/// Opus always runs on a 48 kHz clock.
const OPUS_RATE: u32 = 48_000;
/// Longest packet: 120 ms.
const MAX_FRAME: usize = 5760;
const MAX_PACKET_BYTES: usize = 1275 * 6 + 7;

/// The parsed `OpusHead` identification header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct OpusHead {
    pub channels: u8,
    /// Samples at 48 kHz to discard from the start of the decoded stream.
    pub pre_skip: u16,
    pub input_sample_rate: u32,
    /// Output gain in Q7.8 dB.
    pub output_gain: i16,
    pub mapping_family: u8,
    pub streams: u8,
    pub coupled: u8,
    pub mapping: Vec<u8>,
}

impl OpusHead {
    pub(crate) fn parse(d: &[u8]) -> Result<OpusHead> {
        if d.len() < 19 || &d[..8] != b"OpusHead" {
            return Err(Error::invalid("opus: extradata is not an OpusHead"));
        }
        if d[8] > 15 {
            return Err(Error::unsupported("opus: unknown OpusHead version"));
        }
        let channels = d[9];
        if channels == 0 {
            return Err(Error::invalid("opus: OpusHead with zero channels"));
        }
        let mapping_family = d[18];
        let (streams, coupled, mapping) = if mapping_family == 0 {
            if channels > 2 {
                return Err(Error::invalid("opus: mapping family 0 allows at most two channels"));
            }
            (1, channels - 1, (0..channels).collect())
        } else {
            let table = d
                .get(21..21 + channels as usize)
                .ok_or_else(|| Error::invalid("opus: truncated channel mapping table"))?;
            (d[19], d[20], table.to_vec())
        };
        Ok(OpusHead {
            channels,
            pre_skip: u16::from_le_bytes([d[10], d[11]]),
            input_sample_rate: u32::from_le_bytes([d[12], d[13], d[14], d[15]]),
            output_gain: i16::from_le_bytes([d[16], d[17]]),
            mapping_family,
            streams,
            coupled,
            mapping,
        })
    }

    pub(crate) fn to_bytes(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(21 + self.mapping.len());
        v.extend_from_slice(b"OpusHead");
        v.push(1);
        v.push(self.channels);
        v.extend_from_slice(&self.pre_skip.to_le_bytes());
        v.extend_from_slice(&self.input_sample_rate.to_le_bytes());
        v.extend_from_slice(&self.output_gain.to_le_bytes());
        v.push(self.mapping_family);
        if self.mapping_family != 0 {
            v.push(self.streams);
            v.push(self.coupled);
            v.extend_from_slice(&self.mapping);
        }
        v
    }
}

fn codec_error(e: opus_pure::Error) -> Error {
    Error::invalid(format!("opus: {e}"))
}

fn init_error(e: opus_pure::Error) -> Error {
    match e {
        opus_pure::Error::InvalidArgument(m) => Error::arg(format!("opus: {m}")),
        other => Error::invalid(format!("opus: {other}")),
    }
}

// -------------------------------------------------------------------- decoder

enum DecBackend {
    Single(Box<opus_pure::OpusDecoder>),
    Multi(Box<OpusMSDecoder>),
}

/// The packet decoder: its output in Vorbis order made planar in native order,
/// with the gain of the header.
struct OpusKernel {
    backend: DecBackend,
    channels: usize,
    /// Linear output gain from the header (1.0 = none).
    gain: f32,
    pcm: Vec<f32>,
}

impl Kernel for OpusKernel {
    fn decode(&mut self, data: &[u8], reuse: Pcm) -> Result<Pcm> {
        let ch = self.channels;
        let gain = self.gain;
        let mut planes = reuse;
        planes.resize_with(ch, Vec::new);
        match &mut self.backend {
            DecBackend::Single(d) => {
                let n = d.decode(data, MAX_FRAME, &mut self.pcm).map_err(codec_error)?;
                let pcm = &self.pcm[..n.min(MAX_FRAME) * ch];
                planes.iter_mut().for_each(Vec::clear);
                if ch == 2 {
                    planes[0].extend(pcm.chunks_exact(2).map(|s| s[0] * gain));
                    planes[1].extend(pcm.chunks_exact(2).map(|s| s[1] * gain));
                } else {
                    planes[0].extend(pcm.iter().map(|s| s * gain));
                }
            }
            DecBackend::Multi(d) => {
                d.decode_planar(data, MAX_FRAME, gain, &mut planes).map_err(codec_error)?;
                let mut coded = std::mem::replace(&mut planes, vec![Vec::new(); ch]);
                for (plane, &native) in coded.iter_mut().zip(VORBIS_TO_NATIVE[ch]) {
                    planes[native] = std::mem::take(plane);
                }
            }
        }
        Ok(planes)
    }

    fn reset(&mut self) {
        // A failing state reset cannot be reported here; the decoder then simply
        // converges on the following packets like after any packet loss.
        let _ = match &mut self.backend {
            DecBackend::Single(d) => d.reset_state(),
            DecBackend::Multi(d) => d.reset_state(),
        };
    }
}

pub fn make_decoder(params: &CodecParameters, opts: &Options) -> Result<Box<dyn Decoder>> {
    let head = if params.extradata.is_empty() {
        // No header (raw packets, e.g. from RTP): mono or stereo from the stream.
        let channels = if params.channels == 1 { 1 } else { 2 };
        OpusHead {
            channels,
            pre_skip: 0,
            input_sample_rate: OPUS_RATE,
            output_gain: 0,
            mapping_family: 0,
            streams: 1,
            coupled: channels - 1,
            mapping: (0..channels).collect(),
        }
    } else {
        OpusHead::parse(&params.extradata)?
    };
    let channels = head.channels as usize;
    match head.mapping_family {
        0 => {}
        1 => {
            if channels > 8 {
                return Err(Error::invalid("opus: mapping family 1 allows at most eight channels"));
            }
            // The backend implements the standard Vorbis layouts, which is what every
            // encoder writes for family 1.
            let layout = ChannelLayout::surround(channels, 1).map_err(init_error)?;
            if layout.nb_streams != head.streams as usize
                || layout.nb_coupled_streams != head.coupled as usize
                || layout.mapping != head.mapping
            {
                return Err(Error::unsupported("opus: non-standard channel mapping table"));
            }
        }
        f => return Err(Error::unsupported(format!("opus: channel mapping family {f}"))),
    }
    let gain = if head.output_gain == 0 { 1.0 } else { 10f32.powf(head.output_gain as f32 / (20.0 * 256.0)) };
    let make = move || {
        let rate = OPUS_RATE as i32;
        let backend = if head.mapping_family == 0 {
            DecBackend::Single(Box::new(opus_pure::OpusDecoder::new(rate, channels).map_err(init_error)?))
        } else {
            DecBackend::Multi(Box::new(OpusMSDecoder::new(rate, channels, 1).map_err(init_error)?))
        };
        let pcm = vec![0.0; if head.mapping_family == 0 { MAX_FRAME * channels } else { 0 }];
        Ok(OpusKernel { backend, channels, gain, pcm })
    };
    let out = DecoderOutput::new(params.initial_padding);
    Ok(Box::new(ParallelDecoder::new(make, channels, out, thread_budget(opts))?))
}

/// Worker budget from the `threads` decoder option (absent or 0 = all cores).
fn thread_budget(opts: &Options) -> usize {
    let cores = rayon::current_num_threads().max(1);
    match opts.get("threads").and_then(|v| v.parse::<usize>().ok()) {
        Some(0) | None => cores,
        Some(n) => n.min(cores),
    }
}

// -------------------------------------------------------------------- encoder

enum EncBackend {
    Single(Box<opus_pure::OpusEncoder>),
    Multi(Box<OpusMSEncoder>),
}

pub struct OpusEncoder {
    backend: EncBackend,
    params: CodecParameters,
    fifo: SampleFifo,
    /// Samples per channel per packet.
    frame: usize,
    lookahead: usize,
    /// Samples per channel received / handed to the codec.
    received: u64,
    encoded: u64,
    clock: PacketClock,
    queue: PacketQueue,
    buf: Vec<u8>,
}

fn parse_frame_duration(opts: &Options, rate: u32) -> Result<usize> {
    let ms: f64 = match opts.get("frame_duration") {
        Some(s) => s.parse().map_err(|_| Error::arg(format!("libopus: bad frame_duration '{s}'")))?,
        None => 20.0,
    };
    const ALLOWED: [f64; 9] = [2.5, 5.0, 10.0, 20.0, 40.0, 60.0, 80.0, 100.0, 120.0];
    if !ALLOWED.contains(&ms) {
        return Err(Error::arg(format!(
            "libopus: frame_duration must be one of 2.5, 5, 10, 20, 40, 60, 80, 100, 120 ms (got {ms})"
        )));
    }
    Ok((rate as f64 * ms / 1000.0).round() as usize)
}

pub fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    let rate = cfg.params.sample_rate;
    if ![48000, 24000, 16000, 12000, 8000].contains(&rate) {
        return Err(Error::arg(format!(
            "libopus: unsupported sample rate {rate} (use 48000, 24000, 16000, 12000 or 8000)"
        )));
    }
    let channels = cfg.params.channels as usize;
    if !(1..=8).contains(&channels) {
        return Err(Error::arg(format!("libopus: unsupported channel count {channels}")));
    }
    if let Some(fmt) = cfg.params.sample_fmt {
        check_sample_format(fmt, &[SampleFormat::F32, SampleFormat::S16], "libopus")?;
    }
    let opts = &cfg.options;
    let application = match opts.get("application").unwrap_or("audio") {
        "audio" => Application::Audio,
        "voip" => Application::Voip,
        "lowdelay" => Application::RestrictedLowDelay,
        other => return Err(Error::arg(format!("libopus: unknown application '{other}'"))),
    };
    let rate_control = match opts.get("vbr").unwrap_or("on") {
        "on" | "1" | "true" => RateControl::Vbr,
        "off" | "0" | "false" => RateControl::Cbr,
        "constrained" | "2" => RateControl::ConstrainedVbr,
        other => return Err(Error::arg(format!("libopus: unknown vbr mode '{other}'"))),
    };
    let complexity: i32 = opts.get_parsed("compression_level")?.unwrap_or(10);
    if !(0..=10).contains(&complexity) {
        return Err(Error::arg("libopus: compression_level must be between 0 and 10"));
    }
    let packet_loss: i32 = opts.get_parsed("packet_loss")?.unwrap_or(0);
    if !(0..=100).contains(&packet_loss) {
        return Err(Error::arg("libopus: packet_loss must be between 0 and 100"));
    }
    let fec = opts.get_bool("fec", false);
    let dtx = opts.get_bool("dtx", false);
    let frame = parse_frame_duration(opts, rate)?;

    let layout = ChannelLayout::surround(channels, if channels <= 2 { 0 } else { 1 }).map_err(init_error)?;
    let coupled = layout.nb_coupled_streams;
    let bit_rate = if cfg.params.bit_rate > 0 {
        cfg.params.bit_rate
    } else {
        // ffmpeg's default: 64 kb/s per stream plus 32 kb/s per coupled pair.
        64_000 * layout.nb_streams as u64 + 32_000 * coupled as u64
    };
    let bit_rate = bit_rate.clamp(500, 256_000 * channels as u64) as i32;

    let configure = |e: &mut opus_pure::OpusEncoder| {
        e.complexity = complexity;
        e.rate_control = rate_control;
        e.packet_loss_perc = packet_loss;
        e.use_inband_fec = fec;
        e.use_dtx = dtx;
    };
    let (backend, lookahead) = if channels <= 2 {
        let mut e = opus_pure::OpusEncoder::new(rate as i32, channels, application).map_err(init_error)?;
        configure(&mut e);
        e.bitrate_bps = bit_rate;
        let la = e.lookahead();
        (EncBackend::Single(Box::new(e)), la)
    } else {
        let mut e = OpusMSEncoder::new(rate as i32, channels, 1, application).map_err(init_error)?;
        e.streams_mut().iter_mut().for_each(configure);
        e.set_bitrate(bit_rate);
        let la = e.streams().first().map_or(0, |s| s.lookahead());
        (EncBackend::Multi(Box::new(e)), la)
    };

    let head = OpusHead {
        channels: channels as u8,
        pre_skip: (lookahead as u64 * OPUS_RATE as u64 / rate as u64) as u16,
        input_sample_rate: rate,
        output_gain: 0,
        mapping_family: layout.mapping_family,
        streams: layout.nb_streams as u8,
        coupled: coupled as u8,
        mapping: layout.mapping.clone(),
    };
    let mut params = CodecParameters::audio(CodecId::Opus, rate, channels as u16, SampleFormat::F32);
    params.extradata = head.to_bytes();
    params.bit_rate = bit_rate as u64;
    params.frame_size = frame as u32;
    params.initial_padding = lookahead as u32;

    Ok(Box::new(OpusEncoder {
        backend,
        params,
        fifo: SampleFifo::new(channels),
        frame,
        lookahead,
        received: 0,
        encoded: 0,
        clock: PacketClock::new(cfg.time_base, rate, lookahead as u32),
        queue: PacketQueue::default(),
        buf: vec![0; MAX_PACKET_BYTES],
    }))
}

impl OpusEncoder {
    /// Encode one frame from the FIFO into a packet lasting `duration` samples.
    fn encode_frame(&mut self, duration: usize) -> Result<()> {
        let pcm = self.fifo.peek(self.frame);
        let n = match &mut self.backend {
            EncBackend::Single(e) => e.encode(pcm, self.frame, &mut self.buf),
            EncBackend::Multi(e) => e.encode(pcm, self.frame, &mut self.buf),
        }
        .map_err(codec_error)?;
        self.fifo.consume(self.frame);
        self.encoded += self.frame as u64;
        let packet = self.clock.stamp(self.buf[..n].to_vec(), duration);
        self.queue.push(packet);
        Ok(())
    }
}

impl Encoder for OpusEncoder {
    fn params(&self) -> &CodecParameters {
        &self.params
    }

    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        if self.queue.flushed {
            return Err(Error::arg("libopus: frame sent after flush"));
        }
        let a = audio_frame(frame)?;
        check_sample_format(a.data.format(), &[SampleFormat::F32, SampleFormat::S16], "libopus")?;
        self.clock.see_frame(a.pts, a.time_base);
        let channels = self.fifo.channels;
        self.fifo.push(&a.data, Some(VORBIS_TO_NATIVE[channels]))?;
        self.received += a.data.samples() as u64;
        while self.fifo.len() >= self.frame {
            self.encode_frame(self.frame)?;
        }
        Ok(())
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        self.queue.pop()
    }

    fn flush(&mut self) -> Result<()> {
        if self.queue.flushed {
            return Ok(());
        }
        if self.received > 0 {
            // The decoder needs `lookahead` more samples than we were given to
            // reproduce the whole input; the last packet's duration is cut so that
            // durations add up to exactly input + lookahead.
            let target = self.received + self.lookahead as u64;
            while self.encoded < target {
                let missing = self.frame.saturating_sub(self.fifo.len());
                self.fifo.pad(missing);
                let duration = (target - self.encoded).min(self.frame as u64) as usize;
                self.encode_frame(duration)?;
            }
        }
        self.queue.flushed = true;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fffmpeg_core::{AudioData, AudioFrame, Rational};

    #[test]
    fn opus_head_round_trip() {
        let head = OpusHead {
            channels: 6,
            pre_skip: 312,
            input_sample_rate: 44100,
            output_gain: -256,
            mapping_family: 1,
            streams: 4,
            coupled: 2,
            mapping: vec![0, 4, 1, 2, 3, 5],
        };
        let bytes = head.to_bytes();
        assert_eq!(bytes.len(), 27);
        assert_eq!(OpusHead::parse(&bytes).unwrap(), head);
        // Stereo: the canonical 19 bytes.
        let st = OpusHead { channels: 2, mapping_family: 0, streams: 1, coupled: 1, mapping: vec![0, 1], ..head };
        assert_eq!(st.to_bytes().len(), 19);
        assert_eq!(OpusHead::parse(&st.to_bytes()).unwrap(), st);
        // Malformed headers are errors, not panics.
        assert!(OpusHead::parse(b"OpusHead").is_err());
        assert!(OpusHead::parse(&bytes[..22]).is_err());
        let mut bad = st.to_bytes();
        bad[9] = 0;
        assert!(OpusHead::parse(&bad).is_err());
        bad[9] = 3;
        assert!(OpusHead::parse(&bad).is_err());
    }

    fn sine(ch: usize, n: usize, rate: u32) -> Vec<Vec<f32>> {
        (0..ch)
            .map(|c| {
                (0..n)
                    .map(|i| {
                        0.4 * (2.0 * std::f32::consts::PI * (330.0 + 110.0 * c as f32) * i as f32 / rate as f32).sin()
                    })
                    .collect()
            })
            .collect()
    }

    fn drain_packets(enc: &mut dyn Encoder, out: &mut Vec<Packet>, end: bool) {
        loop {
            match enc.receive_packet() {
                Ok(p) => out.push(p),
                Err(Error::Again) if !end => break,
                Err(Error::Eof) if end => break,
                Err(e) => panic!("{e}"),
            }
        }
    }

    fn round_trip(
        ch: usize,
        rate: u32,
        opts: &[(&str, &str)],
        total: usize,
    ) -> (CodecParameters, Vec<Packet>, Vec<Vec<f32>>) {
        let mut cfg = EncoderConfig::new(
            CodecParameters::audio(CodecId::Opus, rate, ch as u16, SampleFormat::F32),
            Rational::new(1, rate as i64),
        );
        for (k, v) in opts {
            cfg.options.set(*k, *v);
        }
        let mut enc = make_encoder(&cfg).unwrap();
        let input = sine(ch, total, rate);
        let mut packets = Vec::new();
        let mut pos = 0;
        while pos < total {
            let n = 1000.min(total - pos);
            let mut f = AudioFrame::new(AudioData::F32(input.iter().map(|c| c[pos..pos + n].to_vec()).collect()), rate);
            f.pts = Some(pos as i64);
            enc.send_frame(&Frame::Audio(f)).unwrap();
            drain_packets(enc.as_mut(), &mut packets, false);
            pos += n;
        }
        enc.flush().unwrap();
        drain_packets(enc.as_mut(), &mut packets, true);
        let params = enc.params().clone();

        // Decode again (the decoder works at 48 kHz).
        let mut dparams = params.clone();
        dparams.initial_padding = OpusHead::parse(&params.extradata).unwrap().pre_skip as u32;
        let mut dec = make_decoder(&dparams, &Options::new()).unwrap();
        let mut out: Vec<Vec<f32>> = vec![Vec::new(); ch];
        let scale = (OPUS_RATE / rate) as i64;
        let mut drain = |dec: &mut dyn Decoder| {
            while let Ok(Frame::Audio(a)) = dec.receive_frame() {
                if out[0].is_empty() {
                    assert_eq!(a.pts, Some(0), "first decoded frame must start at 0 after pre-skip");
                }
                match a.data {
                    AudioData::F32(p) => out.iter_mut().zip(p).for_each(|(o, c)| o.extend(c)),
                    _ => panic!("opus decodes to f32"),
                }
            }
        };
        for p in &packets {
            let mut p48 = p.clone();
            p48.pts = p.pts.map(|t| t * scale);
            p48.duration = p.duration * scale;
            p48.time_base = Rational::new(1, OPUS_RATE as i64);
            dec.send_packet(&p48).unwrap();
            drain(dec.as_mut());
        }
        dec.flush().unwrap();
        drain(dec.as_mut());
        (params, packets, out)
    }

    fn snr(a: &[f32], b: &[f32]) -> f64 {
        let (mut s, mut n) = (0f64, 0f64);
        for (x, y) in a.iter().zip(b) {
            s += (*x as f64).powi(2);
            n += (*x as f64 - *y as f64).powi(2);
        }
        10.0 * (s / n.max(1e-20)).log10()
    }

    #[test]
    fn stereo_round_trip_is_sample_exact_in_length() {
        let total = 48_000 + 137;
        let (params, packets, out) = round_trip(2, 48000, &[], total);
        assert_eq!(params.initial_padding, 312);
        assert_eq!(params.frame_size, 960);
        assert_eq!(params.bit_rate, 96_000);
        assert_eq!(packets[0].pts, Some(-312));
        assert_eq!(packets[1].pts, Some(648));
        let dur: i64 = packets.iter().map(|p| p.duration).sum();
        assert_eq!(dur, total as i64 + 312);
        assert_eq!(out[0].len(), total);
        let input = sine(2, total, 48000);
        for c in 0..2 {
            let s = snr(&input[c][2000..], &out[c][2000..]);
            assert!(s > 30.0, "channel {c}: SNR {s:.1} dB");
        }
    }

    #[test]
    fn mono_low_rate_and_frame_durations() {
        for (rate, dur, frame) in [(16000u32, "20", 320u32), (48000, "2.5", 120), (24000, "60", 1440), (8000, "10", 80)]
        {
            let total = rate as usize / 2 + 11;
            let (params, packets, out) =
                round_trip(1, rate, &[("frame_duration", dur), ("application", "voip"), ("vbr", "off")], total);
            assert_eq!(params.frame_size, frame);
            assert_eq!(params.bit_rate, 64_000);
            let la = params.initial_padding as i64;
            assert_eq!(packets[0].pts, Some(-la));
            assert_eq!(packets.iter().map(|p| p.duration).sum::<i64>(), total as i64 + la);
            // Decoded at 48 kHz.
            assert_eq!(out[0].len(), total * (48000 / rate as usize), "rate {rate}");
        }
    }

    #[test]
    fn surround_round_trip_keeps_channel_order() {
        let total = 24_000;
        let (params, _packets, out) = round_trip(6, 48000, &[], total);
        let head = OpusHead::parse(&params.extradata).unwrap();
        assert_eq!((head.mapping_family, head.streams, head.coupled), (1, 4, 2));
        assert_eq!(params.bit_rate, 320_000);
        assert_eq!(out.len(), 6);
        let input = sine(6, total, 48000);
        // Each channel carries its own frequency, so a permutation would show up as
        // a terrible SNR. The LFE channel (index 3) is band limited by the codec and
        // our tones are far above its range, so it is not compared.
        for c in [0usize, 1, 2, 4, 5] {
            let s = snr(&input[c][4000..], &out[c][4000..]);
            assert!(s > 20.0, "channel {c}: SNR {s:.1} dB");
        }
    }

    #[test]
    fn rejects_bad_configuration() {
        let mk = |rate, ch, opts: &[(&str, &str)]| {
            let mut cfg = EncoderConfig::new(
                CodecParameters::audio(CodecId::Opus, rate, ch, SampleFormat::F32),
                Rational::new(1, rate as i64),
            );
            for (k, v) in opts {
                cfg.options.set(*k, *v);
            }
            make_encoder(&cfg).map(|_| ())
        };
        assert!(mk(44100, 2, &[]).is_err());
        assert!(mk(48000, 0, &[]).is_err());
        assert!(mk(48000, 9, &[]).is_err());
        assert!(mk(48000, 2, &[("application", "music")]).is_err());
        assert!(mk(48000, 2, &[("frame_duration", "15")]).is_err());
        assert!(mk(48000, 2, &[("vbr", "maybe")]).is_err());
        assert!(mk(48000, 2, &[("compression_level", "11")]).is_err());
        assert!(
            mk(48000, 2, &[("application", "lowdelay"), ("vbr", "constrained"), ("compression_level", "0")]).is_ok()
        );
    }

    #[test]
    fn decoder_survives_garbage() {
        let (params, packets, _) = round_trip(2, 48000, &[], 9600);
        let mut dec = make_decoder(&params, &Options::new()).unwrap();
        let mut state = 0x1234_5678u32;
        let mut rnd = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            state
        };
        let mut errors = 0;
        for round in 0..400 {
            let mut data = packets[round % packets.len()].data.clone();
            match round % 4 {
                0 => data.truncate(rnd() as usize % data.len().max(1)),
                1 => {
                    for _ in 0..3 {
                        let i = rnd() as usize % data.len();
                        data[i] ^= 1 << (rnd() % 8);
                    }
                }
                2 => data = (0..(rnd() % 64) as usize + 1).map(|_| rnd() as u8).collect(),
                _ => {}
            }
            match dec.send_packet(&Packet::new(0, data)) {
                Ok(()) => {}
                Err(Error::InvalidData(_)) => errors += 1,
                Err(e) => panic!("unexpected error kind: {e}"),
            }
            while dec.receive_frame().is_ok() {}
        }
        assert!(errors > 0);
        // Still usable afterwards.
        dec.reset();
        dec.send_packet(&packets[2]).unwrap();
        assert!(matches!(dec.receive_frame(), Ok(Frame::Audio(_))));
    }
}
