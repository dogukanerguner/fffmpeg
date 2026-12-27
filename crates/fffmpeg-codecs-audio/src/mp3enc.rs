//! MP3 encoder (`rusty_mp3`) bridged from the pure-Rust `rusty_mp3` crate: MPEG-1 /
//! MPEG-2 / MPEG-2.5 Layer III with a psychoacoustic model, bit reservoir and joint
//! stereo. `-c:a libmp3lame` and `-c:a mp3` select it through the codec alias when
//! the optional LAME backend is not compiled in.
//!
//! Options: `bit_rate` (CBR, default 128 kb/s, snapped to the nearest legal Layer III
//! rate), `q` (VBR quality 0 = best … 9 = smallest, like `-q:a` of libmp3lame; selects
//! VBR when present), `joint_stereo` (default on), `compression_level` (accepted for
//! command line compatibility; this encoder has a single speed setting).
//!
//! Packets are whole MPEG audio frames (1152 samples; 576 below 32 kHz). The encoder's
//! Xing / Info tag frame is not emitted — writing one is the MP3 muxer's job — and
//! `initial_padding` is the full decoded delay (encoder 528 + decoder 529 samples).
//! The first packet's pts is `first_pts - initial_padding`, and the final packet's
//! duration is shortened so that durations add up to exactly input + delay.
use std::collections::VecDeque;

use fffmpeg_core::{CodecId, CodecParameters, Encoder, EncoderConfig, Error, Frame, Packet, Result, SampleFormat};
use rusty_mp3::encode::lametag::{DECODER_DELAY, ENCODER_DELAY};
use rusty_mp3::{Mp3Encoder as RustyEncoder, Mp3EncoderConfig, StereoMode};

use crate::mpa::MpaHeader;
use crate::util::{audio_frame, check_sample_format, PacketClock, PacketQueue, SampleFifo};

/// The bit rate LAME takes when none is asked for: about eleven bits of PCM become one,
/// so it depends on the sample rate and the number of channels.
pub(crate) fn default_bit_rate(sample_rate: u32, channels: u16) -> u64 {
    let (mono, stereo) = match sample_rate {
        0 => (128, 128),
        1..=8000 => (8, 24),
        8001..=12000 => (16, 32),
        12001..=16000 => (24, 48),
        16001..=24000 => (32, 64),
        24001..=32000 => (48, 96),
        _ => (64, 128),
    };
    1000 * if channels == 1 { mono } else { stereo }
}

/// Sample rates Layer III can carry.
pub(crate) const SAMPLE_RATES: &[u32] = &[44100, 48000, 32000, 22050, 24000, 16000, 11025, 12000, 8000];

const DELAY: usize = ENCODER_DELAY + DECODER_DELAY;

pub struct Mp3Encoder {
    enc: RustyEncoder,
    params: CodecParameters,
    fifo: SampleFifo,
    rate: u32,
    channels: u16,
    /// Samples per frame.
    spf: usize,
    /// Samples per channel received so far.
    received: u64,
    /// Timeline samples already assigned to released packets.
    assigned: u64,
    /// The codec's first packet (its tag frame) has been dropped.
    tag_dropped: bool,
    /// Finished frames whose duration is not yet known to be a full frame.
    held: VecDeque<Vec<u8>>,
    clock: PacketClock,
    queue: PacketQueue,
}

fn codec_error(e: rusty_mp3::Error) -> Error {
    match e {
        rusty_mp3::Error::Unsupported(m) => Error::unsupported(format!("rusty_mp3: {m}")),
        other => Error::invalid(format!("rusty_mp3: {other}")),
    }
}

pub fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    let rate = cfg.params.sample_rate;
    if !SAMPLE_RATES.contains(&rate) {
        return Err(Error::arg(format!("rusty_mp3: unsupported sample rate {rate}")));
    }
    let channels = cfg.params.channels;
    if !(1..=2).contains(&channels) {
        return Err(Error::arg(format!("rusty_mp3: unsupported channel count {channels} (mono or stereo only)")));
    }
    if let Some(fmt) = cfg.params.sample_fmt {
        check_sample_format(fmt, &[SampleFormat::S16, SampleFormat::F32], "rusty_mp3")?;
    }
    let opts = &cfg.options;
    let quality: Option<f32> = opts.get_parsed("q")?;
    if let Some(q) = quality {
        if !(0.0..=9.999).contains(&q) {
            return Err(Error::arg("rusty_mp3: q must be between 0 and 9"));
        }
    }
    if let Some(level) = opts.get_parsed::<i32>("compression_level")? {
        if !(0..=9).contains(&level) {
            return Err(Error::arg("rusty_mp3: compression_level must be between 0 and 9"));
        }
    }
    let spf = if rate >= 32000 { 1152 } else { 576 };
    // Legal Layer III rates: 32–320 kb/s for MPEG-1, 8–160 kb/s below 32 kHz.
    let (min_kbps, max_kbps) = if rate >= 32000 { (32, 320) } else { (8, 160) };
    let requested = if cfg.params.bit_rate > 0 {
        cfg.params.bit_rate
    } else {
        crate::mp3enc::default_bit_rate(cfg.params.sample_rate, cfg.params.channels)
    };
    let kbps = ((requested + 500) / 1000).clamp(min_kbps, max_kbps) as u32;
    let stereo_mode = if opts.get_bool("joint_stereo", true) { StereoMode::Joint } else { StereoMode::Stereo };
    let vbr_target = quality.map(rusty_mp3::vbr_quality_index);
    let enc = RustyEncoder::new(Mp3EncoderConfig { bitrate_kbps: kbps, vbr_quality: vbr_target })
        .with_stereo_mode(stereo_mode);

    let mut params = CodecParameters::audio(CodecId::Mp3, rate, channels, SampleFormat::F32);
    params.bit_rate = match vbr_target {
        Some(target_kbps) => (target_kbps * 1000.0) as u64,
        None => kbps as u64 * 1000,
    };
    params.frame_size = spf as u32;
    params.initial_padding = DELAY as u32;

    Ok(Box::new(Mp3Encoder {
        enc,
        params,
        fifo: SampleFifo::new(channels as usize),
        rate,
        channels,
        spf,
        received: 0,
        assigned: 0,
        tag_dropped: false,
        held: VecDeque::new(),
        clock: PacketClock::new(cfg.time_base, rate, DELAY as u32),
        queue: PacketQueue::default(),
    }))
}

impl Mp3Encoder {
    /// Move finished frames from the codec into `held`.
    fn collect(&mut self) -> Result<()> {
        loop {
            match self.enc.next_packet() {
                Ok(frame) => {
                    if !self.tag_dropped {
                        // The codec's first packet is its Xing / Info tag frame.
                        self.tag_dropped = true;
                        let is_tag = MpaHeader::parse(&frame).is_some_and(|h| h.is_info_frame(&frame));
                        if is_tag {
                            continue;
                        }
                    }
                    self.held.push_back(frame);
                }
                Err(rusty_mp3::Error::Again) | Err(rusty_mp3::Error::Eof) => return Ok(()),
                Err(e) => return Err(codec_error(e)),
            }
        }
    }

    /// Release held frames. Frame `k` covers samples `[k * spf, (k + 1) * spf)` of the
    /// timeline "delay followed by the input"; while more input may come, only frames
    /// that are certainly full are released.
    fn release(&mut self, end: bool) {
        let target = self.received + DELAY as u64;
        while !self.held.is_empty() {
            let full = self.assigned + self.spf as u64 <= target;
            if !full && !end {
                break;
            }
            let duration = target.saturating_sub(self.assigned).min(self.spf as u64) as usize;
            let frame = self.held.pop_front().unwrap_or_default();
            if duration == 0 {
                // Only reachable for the padding frames of a near-empty stream.
                continue;
            }
            self.assigned += duration as u64;
            let packet = self.clock.stamp(frame, duration);
            self.queue.push(packet);
        }
    }
}

impl Encoder for Mp3Encoder {
    fn params(&self) -> &CodecParameters {
        &self.params
    }

    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        if self.queue.flushed {
            return Err(Error::arg("rusty_mp3: frame sent after flush"));
        }
        let a = audio_frame(frame)?;
        check_sample_format(a.data.format(), &[SampleFormat::S16, SampleFormat::F32], "rusty_mp3")?;
        self.clock.see_frame(a.pts, a.time_base);
        let n = a.data.samples();
        if n == 0 {
            return Ok(());
        }
        self.fifo.push(&a.data, None)?;
        let pushed = self.enc.push_pcm_f32(self.fifo.peek(n), self.channels, self.rate);
        self.fifo.consume(n);
        pushed.map_err(codec_error)?;
        self.received += n as u64;
        self.collect()?;
        self.release(false);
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
            self.enc.finish();
            self.collect()?;
            self.release(true);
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
        s16: bool,
    ) -> (CodecParameters, Vec<Packet>) {
        let mut params = CodecParameters::audio(CodecId::Mp3, rate, ch, SampleFormat::F32);
        params.bit_rate = bit_rate;
        let mut cfg = EncoderConfig::new(params, Rational::new(1, rate as i64));
        for (k, v) in opts {
            cfg.options.set(*k, *v);
        }
        let mut enc = make_encoder(&cfg).unwrap();
        let mut packets = Vec::new();
        let mut pos = 0;
        while pos < total {
            let n = 777.min(total - pos);
            let planes: Vec<Vec<f32>> = (0..ch)
                .map(|c| (pos..pos + n).map(|i| 0.3 * (i as f32 * 0.05 * (c + 1) as f32).sin()).collect())
                .collect();
            let data = AudioData::F32(planes);
            let data = if s16 { data.convert(SampleFormat::S16) } else { data };
            let mut f = AudioFrame::new(data, rate);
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

    fn check_frames(packets: &[Packet], rate: u32, ch: u16, spf: usize, total: usize) {
        assert!(!packets.is_empty());
        let mut expect_pts = -(DELAY as i64);
        for (i, p) in packets.iter().enumerate() {
            let h = MpaHeader::parse(&p.data).expect("packet starts with a frame header");
            assert_eq!((h.layer, h.sample_rate, h.channels, h.samples), (3, rate, ch, spf));
            assert_eq!(h.frame_len, p.data.len(), "packet {i} is exactly one frame");
            assert!(!h.is_info_frame(&p.data), "tag frames are not emitted");
            assert_eq!(p.pts, Some(expect_pts));
            assert_eq!(p.dts, p.pts);
            assert!(p.key);
            if i + 1 < packets.len() {
                assert_eq!(p.duration, spf as i64);
            } else {
                assert!(p.duration > 0 && p.duration <= spf as i64);
            }
            expect_pts += p.duration;
        }
        assert_eq!(expect_pts, total as i64, "timeline ends with the input");
    }

    #[test]
    fn cbr_stereo_frames_and_timing() {
        let total = 44100;
        let (params, packets) = encode(44100, 2, &[], 0, total, false);
        assert_eq!(params.bit_rate, 128_000);
        assert_eq!(params.frame_size, 1152);
        assert_eq!(params.initial_padding, 1057);
        check_frames(&packets, 44100, 2, 1152, total);
        assert!(packets.iter().all(|p| MpaHeader::parse(&p.data).unwrap().bit_rate == 128_000));
    }

    #[test]
    fn lsf_mono_s16_and_vbr() {
        let total = 22050;
        let (params, packets) = encode(22050, 1, &[], 64_000, total, true);
        assert_eq!((params.bit_rate, params.frame_size), (64_000, 576));
        check_frames(&packets, 22050, 1, 576, total);

        let (_, vbr) = encode(48000, 2, &[("q", "4"), ("joint_stereo", "0")], 0, 48000, false);
        check_frames(&vbr, 48000, 2, 1152, 48000);
        let (_, mpeg25) = encode(8000, 1, &[], 16_000, 8000, false);
        check_frames(&mpeg25, 8000, 1, 576, 8000);
    }

    #[test]
    fn tiny_and_empty_inputs() {
        let (_, packets) = encode(44100, 2, &[], 0, 10, false);
        check_frames(&packets, 44100, 2, 1152, 10);
        let (_, none) = encode(44100, 2, &[], 0, 0, false);
        assert!(none.is_empty());
    }

    #[test]
    fn rejects_bad_configuration() {
        let mk = |rate, ch, opts: &[(&str, &str)]| {
            let mut cfg = EncoderConfig::new(
                CodecParameters::audio(CodecId::Mp3, rate, ch, SampleFormat::S16),
                Rational::new(1, rate as i64),
            );
            for (k, v) in opts {
                cfg.options.set(*k, *v);
            }
            make_encoder(&cfg).map(|_| ())
        };
        assert!(mk(44100, 2, &[]).is_ok());
        assert!(mk(96000, 2, &[]).is_err());
        assert!(mk(44100, 3, &[]).is_err());
        assert!(mk(44100, 2, &[("q", "12")]).is_err());
        assert!(mk(44100, 2, &[("q", "fast")]).is_err());
        assert!(mk(44100, 2, &[("compression_level", "42")]).is_err());
    }
}
