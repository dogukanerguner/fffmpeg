//! The encoder around [`FrameEncoder`]: MPEG-1 and MPEG-2 (half sample rates) layer II,
//! written from ISO/IEC 11172-3 and 13818-3.
//!
//! * 16 to 48 kHz, mono and stereo, every bit rate of the format (8-384 kbit/s, 384 without
//!   `-b:a` like ffmpeg, 160 at the half rates).
//! * Scale factor patterns and the bit allocation are chosen by noise against a wanted
//!   noise that follows the signal in part.
//! * Not used: free format, checksums, dual channel mode, multichannel extensions.
//!
//! | option | values |
//! |---|---|
//! | `joint_stereo` | 1: intensity stereo above a sub-band that depends on the bit rate (default 0) |
use super::filterbank::OVERLAP;
use super::frame::{FrameConfig, FrameEncoder, FRAME_SIZE};
use super::tables::{BITRATES, BITRATES_LSF, SAMPLE_RATES, SAMPLE_RATES_LSF};
use fffmpeg_core::{
    rescale, AudioData, CodecId, CodecParameters, Encoder, EncoderConfig, Error, Frame, Packet, Rational, Result,
    SampleFormat,
};
use rayon::prelude::*;
use std::collections::VecDeque;

/// Delay of analysis and synthesis together.
const DELAY: usize = OVERLAP + 1;

pub struct Mp2Encoder {
    params: CodecParameters,
    cfg: FrameConfig,
    time_base: Rational,
    /// Samples not encoded yet, after [`OVERLAP`] samples of the past.
    buf: Vec<Vec<f32>>,
    /// Frames encoded together.
    batch: usize,
    parallel: bool,
    pool: Option<rayon::ThreadPool>,
    single: Box<FrameEncoder>,
    samples_in: u64,
    frames_out: u64,
    /// pts of the first sample in `time_base` units; `None` until the first frame.
    start_pts: Option<i64>,
    queue: VecDeque<Packet>,
    flushed: bool,
}

/// Encoder factory registered for [`CodecId::Mp2`].
pub fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    Ok(Box::new(Mp2Encoder::new(cfg)?))
}

impl Mp2Encoder {
    pub fn new(cfg: &EncoderConfig) -> Result<Mp2Encoder> {
        let p = &cfg.params;
        if !(1..=2).contains(&p.channels) {
            return Err(Error::arg(format!("mp2: unsupported channel count {} (1-2)", p.channels)));
        }
        let lsf = p.sample_rate < 32000;
        let (rates, bitrates) = if lsf { (SAMPLE_RATES_LSF, BITRATES_LSF) } else { (SAMPLE_RATES, BITRATES) };
        let Some(rate_code) = rates.iter().position(|&r| r == p.sample_rate) else {
            return Err(Error::arg(format!(
                "mp2: unsupported sample rate {} (44100, 48000, 32000, 22050, 24000, 16000)",
                p.sample_rate
            )));
        };
        let bit_rate = match p.bit_rate {
            0 => bitrates[13] as u64 * 1000,
            b => b,
        };
        let Some(index) = bitrates.iter().position(|&b| b as u64 * 1000 == bit_rate) else {
            let list: Vec<String> = bitrates.iter().map(|b| format!("{b}k")).collect();
            return Err(Error::arg(format!(
                "mp2: bitrate {bit_rate} is not allowed at {} Hz (possible: {})",
                p.sample_rate,
                list.join(", ")
            )));
        };
        let mut frames = FrameConfig::new(p.channels as usize, p.sample_rate, rate_code, index + 1);
        match cfg.options.get_parsed::<u32>("joint_stereo")?.unwrap_or(0) {
            0 => {}
            1 => frames.use_intensity(),
            v => return Err(Error::arg(format!("mp2: joint_stereo {v} is out of range (0-1)"))),
        }

        let mut params = CodecParameters::audio(CodecId::Mp2, p.sample_rate, p.channels, SampleFormat::S16);
        params.channel_mask = if p.channels == 1 { 0b100 } else { 0b11 };
        params.bit_rate = bit_rate;
        params.frame_size = FRAME_SIZE as u32;
        params.initial_padding = DELAY as u32;
        let time_base = if cfg.time_base.num > 0 && cfg.time_base.den > 0 {
            cfg.time_base
        } else {
            Rational::new(1, p.sample_rate as i64)
        };
        let workers = match cfg.threads {
            0 => rayon::current_num_threads(),
            n => n,
        };
        Ok(Mp2Encoder {
            params,
            cfg: frames,
            time_base,
            buf: vec![vec![0.0; OVERLAP]; p.channels as usize],
            batch: if workers > 1 { (workers * 4).clamp(8, 256) } else { 1 },
            parallel: workers > 1,
            pool: (cfg.threads > 1)
                .then(|| rayon::ThreadPoolBuilder::new().num_threads(cfg.threads).build().ok())
                .flatten(),
            single: Box::default(),
            samples_in: 0,
            frames_out: 0,
            start_pts: None,
            queue: VecDeque::new(),
            flushed: false,
        })
    }

    fn encode_buffered(&mut self, flush: bool) {
        // The last samples come out of the decoder with a delay.
        let frames = if flush && self.samples_in > 0 {
            let total = (self.samples_in + DELAY as u64).div_ceil(FRAME_SIZE as u64);
            let frames = (total - self.frames_out) as usize;
            for b in &mut self.buf {
                b.resize(OVERLAP + frames * FRAME_SIZE, 0.0);
            }
            frames
        } else {
            (self.buf[0].len() - OVERLAP) / FRAME_SIZE
        };
        if frames == 0 || (!flush && frames < self.batch) {
            return;
        }
        let (cfg, buf, first) = (&self.cfg, &self.buf, self.frames_out);
        let one = |i: usize, enc: &mut FrameEncoder| {
            let mut x: [&[f32]; 2] = [&[]; 2];
            for (dst, src) in x.iter_mut().zip(buf) {
                *dst = &src[i * FRAME_SIZE..(i + 1) * FRAME_SIZE + OVERLAP];
            }
            enc.encode(cfg, &x[..buf.len()], first + i as u64)
        };
        let packets: Vec<Vec<u8>> = if self.parallel && frames > 1 {
            let run = || {
                (0..frames)
                    .into_par_iter()
                    .with_min_len(2)
                    .map_init(FrameEncoder::default, |enc, i| one(i, enc))
                    .collect()
            };
            match &self.pool {
                Some(pool) => pool.install(run),
                None => run(),
            }
        } else {
            (0..frames).map(|i| one(i, &mut self.single)).collect()
        };
        let rate = Rational::new(1, self.params.sample_rate as i64);
        let start = self.start_pts.unwrap_or(0);
        let at = |samples: i64| start + rescale(samples - DELAY as i64, rate, self.time_base);
        for data in packets {
            let from = self.frames_out as i64 * FRAME_SIZE as i64;
            self.frames_out += 1;
            let mut to = from + FRAME_SIZE as i64;
            if flush {
                to = to.min(self.samples_in as i64 + DELAY as i64);
            }
            self.queue.push_back(Packet {
                data,
                pts: Some(at(from)),
                dts: Some(at(from)),
                duration: at(to) - at(from),
                time_base: self.time_base,
                key: true,
                ..Default::default()
            });
        }
        for ch in &mut self.buf {
            ch.drain(..frames * FRAME_SIZE);
        }
    }
}

impl Encoder for Mp2Encoder {
    fn params(&self) -> &CodecParameters {
        &self.params
    }

    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        let Frame::Audio(af) = frame else {
            return Err(Error::arg("mp2 encoder: expected an audio frame"));
        };
        if self.flushed {
            return Err(Error::arg("mp2 encoder: frame sent after flush"));
        }
        if af.channels() != self.buf.len() {
            return Err(Error::arg(format!(
                "mp2 encoder: frame has {} channels, expected {}",
                af.channels(),
                self.buf.len()
            )));
        }
        if self.start_pts.is_none() {
            self.start_pts = Some(af.pts.map_or(0, |p| rescale(p, af.time_base, self.time_base)));
        }
        let mut append = |planes: &[Vec<f32>]| {
            for (dst, src) in self.buf.iter_mut().zip(planes) {
                dst.extend(src.iter().map(|&v| if v.is_finite() { v } else { 0.0 }));
            }
            self.samples_in += planes.first().map_or(0, |p| p.len()) as u64;
        };
        match &af.data {
            AudioData::F32(p) => append(p),
            other => append(&other.to_f32()),
        }
        self.encode_buffered(false);
        Ok(())
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
            None if self.flushed => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }

    fn flush(&mut self) -> Result<()> {
        if !self.flushed {
            self.encode_buffered(true);
            self.flushed = true;
        }
        Ok(())
    }
}
