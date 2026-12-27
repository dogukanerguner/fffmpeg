//! MP3 encoder `libmp3lame`: the LAME library through the `mp3lame-encoder` crate.
//!
//! **Not part of the default build.** LAME is C code (compiled by `mp3lame-sys` with
//! the `cc` crate, so a C compiler is needed) and it is licensed under the **LGPL**;
//! a binary built with the `lame` feature has to honour that licence. When the
//! feature is on, this encoder is preferred over the pure-Rust `rusty_mp3` one
//! (priority 10) for `-c:a libmp3lame` / `-c:a mp3`.
//!
//! Options, as for ffmpeg's libmp3lame wrapper: `bit_rate` (CBR, default 128 kb/s),
//! `q` (VBR quality 0 = best … 9 = smallest; selects VBR), `compression_level`
//! (algorithm quality 0 = slowest / best … 9 = fastest, default 5), `joint_stereo`
//! (default on).
//!
//! Packets are whole MPEG audio frames. No Xing / Info frame is produced (that is the
//! muxer's job); `initial_padding` is LAME's encoder delay plus the decoder delay
//! (576 + 529 samples).
use std::collections::VecDeque;
use std::num::NonZeroU32;

use fffmpeg_core::{CodecId, CodecParameters, Encoder, EncoderConfig, Error, Frame, Packet, Result, SampleFormat};
use mp3lame_encoder::{Bitrate, Builder, DualPcm, FlushGap, Mode, MonoPcm, Quality, VbrMode};

use crate::mpa::MpaHeader;
use crate::util::{audio_frame, check_sample_format, PacketClock, PacketQueue};

/// Sample rates Layer III can carry.
pub(crate) const SAMPLE_RATES: &[u32] = &[44100, 48000, 32000, 22050, 24000, 16000, 11025, 12000, 8000];

/// LAME's encoder delay (576) plus the decoder's (529).
const DELAY: usize = 576 + 529;

const BITRATES: [(u32, Bitrate); 16] = [
    (8, Bitrate::Kbps8),
    (16, Bitrate::Kbps16),
    (24, Bitrate::Kbps24),
    (32, Bitrate::Kbps32),
    (40, Bitrate::Kbps40),
    (48, Bitrate::Kbps48),
    (64, Bitrate::Kbps64),
    (80, Bitrate::Kbps80),
    (96, Bitrate::Kbps96),
    (112, Bitrate::Kbps112),
    (128, Bitrate::Kbps128),
    (160, Bitrate::Kbps160),
    (192, Bitrate::Kbps192),
    (224, Bitrate::Kbps224),
    (256, Bitrate::Kbps256),
    (320, Bitrate::Kbps320),
];

fn quality(level: i32) -> Quality {
    match level {
        i32::MIN..=0 => Quality::Best,
        1 => Quality::SecondBest,
        2 => Quality::NearBest,
        3 => Quality::VeryNice,
        4 => Quality::Nice,
        5 => Quality::Good,
        6 => Quality::Decent,
        7 => Quality::Ok,
        8 => Quality::SecondWorst,
        _ => Quality::Worst,
    }
}

pub struct LameEncoder {
    enc: mp3lame_encoder::Encoder,
    params: CodecParameters,
    channels: usize,
    /// Samples per frame.
    spf: usize,
    /// Samples per channel received so far.
    received: u64,
    /// Timeline samples already assigned to released packets.
    assigned: u64,
    /// LAME's output that does not yet form a whole frame.
    bytes: Vec<u8>,
    /// Finished frames whose duration is not yet known to be a full frame.
    held: VecDeque<Vec<u8>>,
    clock: PacketClock,
    queue: PacketQueue,
}

pub fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    let rate = cfg.params.sample_rate;
    if !SAMPLE_RATES.contains(&rate) {
        return Err(Error::arg(format!("libmp3lame: unsupported sample rate {rate}")));
    }
    let channels = cfg.params.channels;
    if !(1..=2).contains(&channels) {
        return Err(Error::arg(format!("libmp3lame: unsupported channel count {channels} (mono or stereo only)")));
    }
    if let Some(fmt) = cfg.params.sample_fmt {
        check_sample_format(fmt, &[SampleFormat::S16, SampleFormat::F32], "libmp3lame")?;
    }
    let opts = &cfg.options;
    let vbr: Option<f32> = opts.get_parsed("q")?;
    if vbr.is_some_and(|q| !(0.0..=9.999).contains(&q)) {
        return Err(Error::arg("libmp3lame: q must be between 0 and 9"));
    }
    let level: i32 = opts.get_parsed("compression_level")?.unwrap_or(5);
    if !(0..=9).contains(&level) {
        return Err(Error::arg("libmp3lame: compression_level must be between 0 and 9"));
    }
    let spf = if rate >= 32000 { 1152 } else { 576 };
    let (min_kbps, max_kbps) = if rate >= 32000 { (32, 320) } else { (8, 160) };
    let requested = if cfg.params.bit_rate > 0 {
        cfg.params.bit_rate
    } else {
        crate::mp3enc::default_bit_rate(cfg.params.sample_rate, cfg.params.channels)
    };
    let wanted = ((requested + 500) / 1000).clamp(min_kbps, max_kbps) as u32;
    let (kbps, brate) = BITRATES
        .iter()
        .copied()
        .filter(|(k, _)| (min_kbps as u32..=max_kbps as u32).contains(k))
        .min_by_key(|(k, _)| k.abs_diff(wanted))
        .unwrap_or((128, Bitrate::Kbps128));

    let build = |e: mp3lame_encoder::BuildError| Error::arg(format!("libmp3lame: {e}"));
    let mut b = Builder::new().ok_or_else(|| Error::unsupported("libmp3lame: cannot allocate the encoder"))?;
    b.set_num_channels(channels as u8).map_err(build)?;
    b.set_sample_rate(rate).map_err(build)?;
    // Never let LAME resample on its own: the stream keeps the input rate.
    b.set_output_sample_rate(NonZeroU32::new(rate)).map_err(build)?;
    b.set_mode(match (channels, opts.get_bool("joint_stereo", true)) {
        (1, _) => Mode::Mono,
        (_, true) => Mode::JointStereo,
        (_, false) => Mode::Stereo,
    })
    .map_err(build)?;
    b.set_quality(quality(level)).map_err(build)?;
    match vbr {
        Some(q) => {
            b.set_vbr_mode(VbrMode::Mtrh).map_err(build)?;
            b.set_vbr_quality(quality(q as i32)).map_err(build)?;
        }
        None => {
            b.set_vbr_mode(VbrMode::Off).map_err(build)?;
            b.set_brate(brate).map_err(build)?;
        }
    }
    // The Info frame belongs to the muxer, which knows the final stream length.
    b.set_to_write_vbr_tag(false).map_err(build)?;
    let enc = b.build().map_err(build)?;

    let mut params = CodecParameters::audio(CodecId::Mp3, rate, channels, SampleFormat::F32);
    params.bit_rate = if vbr.is_some() { 0 } else { kbps as u64 * 1000 };
    params.frame_size = spf as u32;
    params.initial_padding = DELAY as u32;

    Ok(Box::new(LameEncoder {
        enc,
        params,
        channels: channels as usize,
        spf,
        received: 0,
        assigned: 0,
        bytes: Vec::new(),
        held: VecDeque::new(),
        clock: PacketClock::new(cfg.time_base, rate, DELAY as u32),
        queue: PacketQueue::default(),
    }))
}

impl LameEncoder {
    /// Cut whole frames out of LAME's byte stream.
    fn collect(&mut self) -> Result<()> {
        let mut pos = 0;
        while self.bytes.len() - pos >= 4 {
            let Some(h) = MpaHeader::parse(&self.bytes[pos..]) else {
                return Err(Error::invalid("libmp3lame: encoder output is not an MPEG audio frame"));
            };
            if h.frame_len == 0 || self.bytes.len() - pos < h.frame_len {
                break;
            }
            self.held.push_back(self.bytes[pos..pos + h.frame_len].to_vec());
            pos += h.frame_len;
        }
        self.bytes.drain(..pos);
        Ok(())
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
                // Trailing padding frames beyond the end of the audio.
                continue;
            }
            self.assigned += duration as u64;
            let packet = self.clock.stamp(frame, duration);
            self.queue.push(packet);
        }
    }
}

impl Encoder for LameEncoder {
    fn params(&self) -> &CodecParameters {
        &self.params
    }

    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        if self.queue.flushed {
            return Err(Error::arg("libmp3lame: frame sent after flush"));
        }
        let a = audio_frame(frame)?;
        check_sample_format(a.data.format(), &[SampleFormat::S16, SampleFormat::F32], "libmp3lame")?;
        if a.data.channels() != self.channels {
            return Err(Error::arg("libmp3lame: channel count changed"));
        }
        self.clock.see_frame(a.pts, a.time_base);
        let n = a.data.samples();
        if n == 0 {
            return Ok(());
        }
        let planes = a.data.to_f32();
        self.bytes.reserve(mp3lame_encoder::max_required_buffer_size(n));
        let result = if self.channels == 1 {
            self.enc.encode_to_vec(MonoPcm(&planes[0][..]), &mut self.bytes)
        } else {
            self.enc.encode_to_vec(DualPcm { left: &planes[0][..], right: &planes[1][..] }, &mut self.bytes)
        };
        result.map_err(|e| Error::invalid(format!("libmp3lame: {e}")))?;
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
            self.bytes.reserve(7200);
            self.enc
                .flush_to_vec::<FlushGap>(&mut self.bytes)
                .map_err(|e| Error::invalid(format!("libmp3lame: {e}")))?;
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

    #[test]
    fn frames_and_timeline() {
        for (rate, ch, opts, spf) in [
            (44100u32, 2u16, &[][..], 1152usize),
            (48000, 1, &[("q", "4")][..], 1152),
            (22050, 2, &[("compression_level", "9")][..], 576),
        ] {
            let mut params = CodecParameters::audio(CodecId::Mp3, rate, ch, SampleFormat::F32);
            params.bit_rate = 96_000;
            let mut cfg = EncoderConfig::new(params, Rational::new(1, rate as i64));
            for (k, v) in opts {
                cfg.options.set(*k, *v);
            }
            let mut enc = make_encoder(&cfg).unwrap();
            assert_eq!(enc.params().initial_padding, 1105);
            let total = 30_000usize;
            let mut packets = Vec::new();
            let mut pos = 0;
            while pos < total {
                let n = 1000.min(total - pos);
                let planes: Vec<Vec<f32>> = (0..ch)
                    .map(|c| (pos..pos + n).map(|i| 0.3 * (i as f32 * 0.05 * (c + 1) as f32).sin()).collect())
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
            let mut expect = -1105i64;
            for p in &packets {
                let h = MpaHeader::parse(&p.data).unwrap();
                assert_eq!((h.layer, h.sample_rate, h.channels, h.samples), (3, rate, ch, spf));
                assert_eq!(h.frame_len, p.data.len());
                assert!(!h.is_info_frame(&p.data));
                assert_eq!(p.pts, Some(expect));
                expect += p.duration;
            }
            assert_eq!(expect, total as i64, "durations add up to input + delay");
        }
    }

    #[test]
    fn rejects_bad_configuration() {
        let cfg = |rate, ch| {
            EncoderConfig::new(
                CodecParameters::audio(CodecId::Mp3, rate, ch, SampleFormat::F32),
                Rational::new(1, 1000),
            )
        };
        assert!(make_encoder(&cfg(44101, 2)).is_err());
        assert!(make_encoder(&cfg(44100, 3)).is_err());
        let mut c = cfg(44100, 2);
        c.options.set("q", "11");
        assert!(make_encoder(&c).is_err());
    }
}
