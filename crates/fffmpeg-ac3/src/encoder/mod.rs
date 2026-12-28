//! AC-3 (Dolby Digital) and E-AC-3 (Dolby Digital Plus) encoder, written from ATSC A/52 /
//! ETSI TS 102 366.
//!
//! * 32, 44.1 and 48 kHz, every channel mode from mono to 3/2 with and without LFE, the
//!   nineteen nominal bit rates from 32 to 640 kbit/s at a constant rate.
//! * Block switching for transients, rematrixing (2/0), channel coupling with phase
//!   flags, D15 / D25 / D45 / reused exponents chosen by cost, parametric bit
//!   allocation with one SNR offset per frame.
//! * Not used: delta bit allocation, dynamic range control words, dual mono (1+1).
//! * E-AC-3 streams are one independent substream with six blocks per frame at any bit
//!   rate that fits (at most 2048 words per frame); the adaptive hybrid transform,
//!   spectral extension and enhanced coupling are not used.
//!
//! | option | values |
//! |---|---|
//! | `dialnorm` | -31 – -1 dB (default -31) |
//! | `center_mixlev` / `surround_mixlev` | downmix levels: 0.707, 0.595, 0.5 / 0.707, 0.5, 0 |
//! | `dsur_mode`, `dsurex_mode`, `dheadphone_mode`, `dmix_mode`, `ltrt_cmixlev`, `ltrt_surmixlev`, `loro_cmixlev`, `loro_surmixlev`, `ad_conv_type`, `mixing_level`, `room_type`, `copyright`, `original` | metadata |
//! | `stereo_rematrixing` | sum / difference coding (default on) |
//! | `channel_coupling`, `cpl_start_band` | -1 (auto), 0 (off), 1 (on); 0 – 15 |
//! | `cutoff` | bandwidth in Hz (default from the bit rate) |
mod bitwriter;
mod frame;
#[cfg(test)]
mod tests;

use crate::tables::{BITRATES, FBW_CHANNELS, SAMPLE_RATES};
use fffmpeg_core::{
    rescale, AudioData, CodecId, CodecParameters, Encoder, EncoderConfig, Error, Frame, Options, Packet, Rational,
    Result, SampleFormat,
};
use frame::{FrameConfig, FrameEncoder, Metadata, FRAME_SIZE, OVERLAP};
use rayon::prelude::*;
use std::collections::VecDeque;

// speaker positions of a channel mask
const FL: u64 = 1 << 0;
const FR: u64 = 1 << 1;
const FC: u64 = 1 << 2;
const LFE: u64 = 1 << 3;
const BL: u64 = 1 << 4;
const BR: u64 = 1 << 5;
const BC: u64 = 1 << 8;
const SL: u64 = 1 << 9;
const SR: u64 = 1 << 10;

/// `acmod`, LFE and the input channel of every coded one, for a speaker layout.
fn channel_mode(mask: u64) -> Option<(u8, bool, Vec<usize>)> {
    let surround = if mask & (SL | SR) == SL | SR { [SL, SR] } else { [BL, BR] };
    let modes: [(u8, &[u64]); 7] = [
        (1, &[FC]),
        (2, &[FL, FR]),
        (3, &[FL, FC, FR]),
        (4, &[FL, FR, BC]),
        (5, &[FL, FC, FR, BC]),
        (6, &[FL, FR, surround[0], surround[1]]),
        (7, &[FL, FC, FR, surround[0], surround[1]]),
    ];
    let (acmod, list) = modes.into_iter().find(|(_, list)| list.iter().fold(0, |m, b| m | b) == mask & !LFE)?;
    let lfe = mask & LFE != 0;
    let index = |bit: u64| (mask & (bit - 1)).count_ones() as usize;
    let order = list.iter().copied().chain(lfe.then_some(LFE)).map(index).collect();
    Some((acmod, lfe, order))
}

fn default_mask(channels: u16) -> u64 {
    match channels {
        1 => FC,
        2 => FL | FR,
        3 => FL | FR | LFE,
        4 => FL | FR | FC | BC,
        5 => FL | FR | FC | BL | BR,
        _ => FL | FR | FC | LFE | BL | BR,
    }
}

/// Bit rate in kbit/s without `-b:a`, by number of full bandwidth channels.
fn default_rate(fbw: usize) -> u64 {
    [96, 96, 192, 320, 384, 448][fbw.min(5)]
}

/// An integer option with a range and names for some of its values; -1 is "not set".
fn choice(o: &Options, name: &str, names: &[(&str, i64)], range: std::ops::RangeInclusive<i64>) -> Result<Option<i64>> {
    let Some(text) = o.get(name) else { return Ok(None) };
    let v = match names.iter().find(|n| n.0 == text) {
        Some(n) => n.1,
        None => text.trim().parse().map_err(|_| Error::arg(format!("ac3: invalid value '{text}' for {name}")))?,
    };
    if !range.contains(&v) {
        return Err(Error::arg(format!("ac3: {name} {v} is out of range ({}-{})", range.start(), range.end())));
    }
    Ok(Some(v).filter(|&v| v != -1 || name == "dialnorm"))
}

/// A gain option as the code of the entry of `levels` it names (0.6 will do for 0.595).
/// `None` without the option and, like in ffmpeg, for gains the format does not have.
fn level(o: &Options, name: &str, levels: &[(f32, u8)], range: std::ops::RangeInclusive<f32>) -> Result<Option<u8>> {
    let Some(v) = o.get_parsed::<f32>(name)? else { return Ok(None) };
    if !range.contains(&v) {
        return Err(Error::arg(format!("ac3: {name} {v} is out of range ({}-{})", range.start(), range.end())));
    }
    Ok(levels.iter().find(|l| (l.0 - v).abs() < 0.01).map(|l| l.1))
}

fn metadata(o: &Options, eac3: bool) -> Result<Metadata> {
    const MODE: &[(&str, i64)] = &[("notindicated", 0), ("off", 1), ("on", 2)];
    use std::f32::consts::{FRAC_1_SQRT_2, SQRT_2};
    const FULL: [(f32, u8); 8] =
        [(SQRT_2, 0), (1.189_207, 1), (1.0, 2), (0.840_896, 3), (FRAC_1_SQRT_2, 4), (0.594_604, 5), (0.5, 6), (0.0, 7)];
    let center = level(o, "center_mixlev", &[(FRAC_1_SQRT_2, 0), (0.594_604, 1), (0.5, 2)], 0.0..=1.0)?;
    let surround = level(o, "surround_mixlev", &[(FRAC_1_SQRT_2, 0), (0.5, 1), (0.0, 2)], 0.0..=1.0)?;
    let mixing = choice(o, "mixing_level", &[], -1..=111)?;
    let room = choice(o, "room_type", &[("notindicated", 0), ("large", 1), ("small", 2)], -1..=2)?;
    let production = match (mixing, room) {
        (None, None) => None,
        (None, Some(_)) => return Err(Error::arg("ac3: mixing_level must be set if room_type is set")),
        (Some(v @ 80..=111), room) => Some((v as u8 - 80, room.unwrap_or(0) as u8)),
        (Some(_), _) => return Err(Error::arg("ac3: invalid mixing level. must be between 80dB and 111dB")),
    };
    let downmix = choice(o, "dmix_mode", &[("notindicated", 0), ("ltrt", 1), ("loro", 2), ("dplii", 3)], -1..=3)?;
    let levels = [
        level(o, "ltrt_cmixlev", &FULL, -1.0..=2.0)?,
        level(o, "ltrt_surmixlev", &FULL[3..], -1.0..=2.0)?,
        level(o, "loro_cmixlev", &FULL, -1.0..=2.0)?,
        level(o, "loro_surmixlev", &FULL[3..], -1.0..=2.0)?,
    ];
    let xbsi1 = (downmix.is_some() || levels.iter().any(|l| l.is_some())).then(|| {
        [
            downmix.unwrap_or(0) as u8,
            levels[0].unwrap_or(5),
            levels[1].unwrap_or(6),
            levels[2].unwrap_or(5),
            levels[3].unwrap_or(6),
        ]
    });
    let ex = choice(o, "dsurex_mode", &[MODE[0], MODE[1], MODE[2], ("dpliiz", 3)], -1..=3)?;
    let headphone = choice(o, "dheadphone_mode", MODE, -1..=2)?;
    let adc = choice(o, "ad_conv_type", &[("standard", 0), ("hdcd", 1)], -1..=1)?;
    let xbsi2 = (ex.is_some() || headphone.is_some() || adc.is_some())
        .then(|| [ex.unwrap_or(0) as u8, headphone.unwrap_or(0) as u8, adc.unwrap_or(0) as u8]);
    let dialnorm = choice(o, "dialnorm", &[], -31..=-1)?.unwrap_or(-31);
    if eac3 && adc.is_some() && production.is_none() {
        // sent as part of the production information
        return Err(Error::arg("eac3: mixing_level must be set if ad_conv_type is set"));
    }
    let info = production.is_some()
        || xbsi2.is_some()
        || ["dsur_mode", "copyright", "original"].iter().any(|n| o.get(n).is_some_and(|v| v.trim() != "-1"));
    Ok(Metadata {
        center_mix: center.unwrap_or(1),
        surround_mix: surround.unwrap_or(1),
        dsur_mode: choice(o, "dsur_mode", MODE, -1..=2)?.unwrap_or(0) as u8,
        dialnorm: -dialnorm as u8,
        production,
        copyright: choice(o, "copyright", &[], -1..=1)? == Some(1),
        original: choice(o, "original", &[], -1..=1)? != Some(0),
        xbsi1,
        xbsi2,
        info,
    })
}

/// Highest frequency worth coding with `rate` bit/s per full bandwidth channel.
fn cutoff_for_rate(rate: f64) -> f64 {
    const POINTS: [(f64, f64); 8] = [
        (16e3, 3500.0),
        (32e3, 6500.0),
        (40e3, 8000.0),
        (48e3, 9500.0),
        (64e3, 13000.0),
        (80e3, 16000.0),
        (96e3, 19000.0),
        (112e3, 20300.0),
    ];
    if rate <= POINTS[0].0 {
        return POINTS[0].1;
    }
    for w in POINTS.windows(2) {
        if rate < w[1].0 {
            return w[0].1 + (w[1].1 - w[0].1) * (rate - w[0].0) / (w[1].0 - w[0].0);
        }
    }
    POINTS[POINTS.len() - 1].1
}

pub struct Ac3Encoder {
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

/// Encoder factory registered for [`CodecId::Ac3`] and [`CodecId::Eac3`]; the options are listed in the
/// module documentation.
pub fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    Ok(Box::new(Ac3Encoder::new(cfg)?))
}

impl Ac3Encoder {
    pub fn new(cfg: &EncoderConfig) -> Result<Ac3Encoder> {
        let p = &cfg.params;
        let o = &cfg.options;
        if p.channels == 0 || p.channels > 6 {
            return Err(Error::arg(format!("ac3: unsupported channel count {} (1-6)", p.channels)));
        }
        let Some(sr_code) = SAMPLE_RATES.iter().position(|&r| r == p.sample_rate) else {
            return Err(Error::arg(format!("ac3: unsupported sample rate {} (48000, 44100, 32000)", p.sample_rate)));
        };
        let mask = match p.channel_mask {
            m if m.count_ones() == p.channels as u32 => m,
            _ => default_mask(p.channels),
        };
        let Some((acmod, lfe, order)) = channel_mode(mask) else {
            return Err(Error::arg(format!(
                "ac3: channel layout {} is not supported (mono, stereo, 2.1, 3.0, 3.1, 4.0, 4.1, quad, 5.0, 5.1)",
                fffmpeg_core::sample::channel_mask_layout_name(mask)
            )));
        };
        let fbw = FBW_CHANNELS[acmod as usize] as usize;
        let eac3 = p.codec_id == CodecId::Eac3;
        let kbps = match p.bit_rate {
            0 => default_rate(fbw),
            b => b.div_ceil(1000).max(1),
        };
        let rate_index = (0..BITRATES.len()).min_by_key(|&i| (BITRATES[i] as u64).abs_diff(kbps)).unwrap_or(0);
        let bit_rate = match p.bit_rate {
            b if eac3 && b > 0 => b,
            _ => BITRATES[rate_index] as u64 * 1000,
        };
        if eac3 {
            // one to 2048 words per frame
            let (low, high) = ((p.sample_rate as u64).div_ceil(96), 2048 * p.sample_rate as u64 / 96);
            if !(low..=high).contains(&bit_rate) {
                return Err(Error::arg(format!(
                    "eac3: invalid bit rate {bit_rate}, must be {low} to {high} for this sample rate"
                )));
            }
        }
        let meta = metadata(o, eac3)?;
        // the metadata of an option that never changes: accepted for ffmpeg's sake
        let _ = o.get_bool("per_frame_metadata", false);
        let rate = bit_rate as f64 / fbw as f64;
        let cutoff = match o.get_parsed::<f64>("cutoff")? {
            Some(c) if c > 0.0 => c,
            _ => cutoff_for_rate(rate * 48000.0 / p.sample_rate as f64).min(p.sample_rate as f64 / 2.0),
        };
        let bins = cutoff * 512.0 / p.sample_rate as f64;
        let bandwidth_code = ((bins - 73.0) / 3.0).round().clamp(0.0, 60.0) as usize;
        let mode = choice(o, "channel_coupling", &[("auto", -1)], -1..=1)?;
        let band = choice(o, "cpl_start_band", &[("auto", -1)], -1..=15)?;
        let coupling = coupling_range(mode, band, fbw, rate, bandwidth_code);
        let rematrix = o.get_bool("stereo_rematrixing", true);

        let mut params = CodecParameters::audio(
            if eac3 { CodecId::Eac3 } else { CodecId::Ac3 },
            p.sample_rate,
            p.channels,
            SampleFormat::F32,
        );
        params.channel_mask = mask;
        params.bit_rate = bit_rate;
        params.frame_size = FRAME_SIZE as u32;
        params.initial_padding = OVERLAP as u32;
        let time_base = if cfg.time_base.num > 0 && cfg.time_base.den > 0 {
            cfg.time_base
        } else {
            Rational::new(1, p.sample_rate as i64)
        };
        let workers = match cfg.threads {
            0 => rayon::current_num_threads(),
            n => n,
        };
        Ok(Ac3Encoder {
            params,
            cfg: FrameConfig {
                acmod,
                fbw,
                lfe,
                order,
                sr_code,
                rate_index,
                bandwidth_code,
                rematrix,
                coupling,
                meta,
                eac3: eac3.then_some(bit_rate),
            },
            time_base,
            buf: vec![vec![0.0; OVERLAP]; p.channels as usize],
            batch: if workers > 1 { (workers * 4).clamp(8, 256) } else { 1 },
            parallel: workers > 1,
            pool: (cfg.threads > 1)
                .then(|| rayon::ThreadPoolBuilder::new().num_threads(cfg.threads).build().ok())
                .flatten(),
            single: Box::new(FrameEncoder::new()),
            samples_in: 0,
            frames_out: 0,
            start_pts: None,
            queue: VecDeque::new(),
            flushed: false,
        })
    }

    fn encode_buffered(&mut self, flush: bool) -> Result<()> {
        // The overlap of the last frame has to be coded too.
        let frames = if flush && self.samples_in > 0 {
            let total = (self.samples_in + OVERLAP as u64).div_ceil(FRAME_SIZE as u64);
            let frames = (total - self.frames_out) as usize;
            for b in &mut self.buf {
                b.resize(OVERLAP + frames * FRAME_SIZE, 0.0);
            }
            frames
        } else {
            (self.buf[0].len() - OVERLAP) / FRAME_SIZE
        };
        if frames == 0 || (!flush && frames < self.batch) {
            return Ok(());
        }
        let (cfg, buf, first) = (&self.cfg, &self.buf, self.frames_out);
        let one = |i: usize, enc: &mut FrameEncoder| {
            let mut x: [&[f32]; 6] = [&[]; 6];
            for (dst, src) in x.iter_mut().zip(buf) {
                *dst = &src[i * FRAME_SIZE..(i + 1) * FRAME_SIZE + OVERLAP];
            }
            enc.encode(cfg, &x[..buf.len()], first + i as u64)
        };
        let packets: Result<Vec<Vec<u8>>> = if self.parallel && frames > 1 {
            let run = || {
                (0..frames).into_par_iter().with_min_len(2).map_init(FrameEncoder::new, |enc, i| one(i, enc)).collect()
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
        let at = |samples: i64| start + rescale(samples - OVERLAP as i64, rate, self.time_base);
        for data in packets? {
            let from = self.frames_out as i64 * FRAME_SIZE as i64;
            self.frames_out += 1;
            let mut to = from + FRAME_SIZE as i64;
            if flush {
                to = to.min(self.samples_in as i64 + OVERLAP as i64);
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
        Ok(())
    }
}

/// First and last coupling sub-band (`cplbegf`, `cplendf`), or no coupling.
fn coupling_range(
    mode: Option<i64>,
    band: Option<i64>,
    fbw: usize,
    rate: f64,
    bandwidth_code: usize,
) -> Option<(usize, usize)> {
    if fbw < 2 || mode == Some(0) || (mode.is_none() && rate > COUPLE_BELOW) {
        return None;
    }
    // sub-bands of twelve bins from bin 37 up to the bandwidth
    let top = ((bandwidth_code * 3 + 73 - 37) as f64 / 12.0).round() as usize;
    let end = top.clamp(3, 18);
    let begin = band.map_or(end.saturating_sub(8).max(4), |b| b as usize).min(15).min(end - 1);
    (end > begin).then_some((begin, end - 3))
}

/// Bit rate per channel up to which channels are coupled by default.
const COUPLE_BELOW: f64 = 0.0;

impl Encoder for Ac3Encoder {
    fn params(&self) -> &CodecParameters {
        &self.params
    }

    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        let Frame::Audio(af) = frame else {
            return Err(Error::arg("ac3 encoder: expected an audio frame"));
        };
        if self.flushed {
            return Err(Error::arg("ac3 encoder: frame sent after flush"));
        }
        if af.channels() != self.buf.len() {
            return Err(Error::arg(format!(
                "ac3 encoder: frame has {} channels, expected {}",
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
        self.encode_buffered(false)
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
            self.encode_buffered(true)?;
            self.flushed = true;
        }
        Ok(())
    }
}
