//! Shared plumbing for the bridged codecs: timestamp tracking and priming removal on
//! the decoder side, sample FIFO and packet timing on the encoder side.
#![allow(dead_code)] // which helpers are used depends on the enabled features

use std::collections::VecDeque;

use fffmpeg_core::{rescale, AudioData, AudioFrame, Error, Frame, Packet, Rational, Result, SampleFormat};

/// For each channel in Vorbis order (used by Vorbis and by Opus multistream), its index in
/// the conventional (WAVE / ffmpeg) order. Index: channel count.
pub(crate) const VORBIS_TO_NATIVE: [&[usize]; 9] = [
    &[],
    &[0],
    &[0, 1],
    &[0, 2, 1],
    &[0, 1, 2, 3],
    &[0, 2, 1, 3, 4],
    &[0, 2, 1, 4, 5, 3],
    &[0, 2, 1, 5, 6, 4, 3],
    &[0, 2, 1, 6, 7, 4, 5, 3],
];

/// `1 / rate` as a time base.
pub(crate) fn rate_tb(rate: u32) -> Rational {
    Rational::new(1, rate.max(1) as i64)
}

fn tb_usable(tb: Rational) -> bool {
    tb.num > 0 && tb.den > 0
}

/// Decoder output stage: stamps decoded blocks with timestamps, removes the encoder
/// delay (`CodecParameters::initial_padding`) and queues the frames.
///
/// Timestamps: a block decoded from a packet with a pts starts at that pts; blocks from
/// packets without one continue from the previous block. Samples removed at the front
/// move the pts forward by their duration, so with the usual container convention
/// (the first packet's pts is `-initial_padding` samples, or the muxer shifted
/// everything) audio and video stay in sync.
pub(crate) struct DecoderOutput {
    frames: VecDeque<Frame>,
    /// Samples still to drop at the start of the stream.
    skip: usize,
    initial_padding: usize,
    /// pts of the timeline anchor in `tb` units.
    base: i64,
    /// Samples decoded since the anchor.
    since: i64,
    tb: Rational,
    anchored: bool,
    /// pts of the very first packet of the stream (to re-arm the skip after a seek to
    /// the start).
    first_pts: Option<i64>,
    after_reset: bool,
    flushed: bool,
}

impl DecoderOutput {
    pub(crate) fn new(initial_padding: u32) -> DecoderOutput {
        DecoderOutput {
            frames: VecDeque::new(),
            skip: initial_padding as usize,
            initial_padding: initial_padding as usize,
            base: 0,
            since: 0,
            tb: Rational::new(0, 1),
            anchored: false,
            first_pts: None,
            after_reset: false,
            flushed: false,
        }
    }

    /// Call once per packet before pushing its decoded audio.
    pub(crate) fn begin_packet(&mut self, packet: &Packet) {
        if self.after_reset {
            self.after_reset = false;
            // Seeking back to the very start replays the priming samples.
            if let (Some(p), Some(first)) = (packet.pts, self.first_pts) {
                self.skip = if p <= first { self.initial_padding } else { 0 };
            }
        }
        match packet.pts {
            Some(pts) => {
                if self.first_pts.is_none() {
                    self.first_pts = Some(pts);
                }
                self.base = pts;
                self.since = 0;
                self.tb = packet.time_base;
                self.anchored = true;
            }
            None if !self.anchored => {
                self.base = 0;
                self.since = 0;
                self.tb = packet.time_base;
                self.anchored = true;
            }
            None => {}
        }
    }

    /// Queue a decoded block. `keep` limits the block to its first `keep` samples
    /// (end trimming); the dropped tail does not advance the timeline.
    pub(crate) fn push(&mut self, mut data: AudioData, rate: u32, keep: Option<usize>) {
        let mut n = data.samples();
        if let Some(k) = keep {
            if k < n {
                data = data.slice(0, k);
                n = k;
            }
        }
        if n == 0 {
            return;
        }
        let drop = self.skip.min(n);
        self.skip -= drop;
        let start = self.since + drop as i64;
        self.since += n as i64;
        if drop == n {
            return;
        }
        if drop > 0 {
            data.drain_front(drop);
        }
        let tb = if tb_usable(self.tb) { self.tb } else { rate_tb(rate) };
        let pts = self.base + rescale(start, rate_tb(rate), tb);
        let mut frame = AudioFrame::new(data, rate);
        frame.pts = Some(pts);
        frame.time_base = tb;
        self.frames.push_back(Frame::Audio(frame));
    }

    pub(crate) fn pop(&mut self) -> Result<Frame> {
        match self.frames.pop_front() {
            Some(f) => Ok(f),
            None if self.flushed => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }

    pub(crate) fn flush(&mut self) {
        self.flushed = true;
    }

    pub(crate) fn reset(&mut self) {
        self.frames.clear();
        self.anchored = false;
        self.since = 0;
        self.flushed = false;
        self.after_reset = true;
        self.skip = 0;
    }
}

/// How many of the `decoded` samples of a packet to keep: the packet's own discard
/// count when it has one, else its duration when that is exact in samples.
pub(crate) fn end_keep(packet: &Packet, rate: u32, decoded: usize) -> Option<usize> {
    if packet.discard_padding > 0 {
        return Some(decoded.saturating_sub(packet.discard_padding as usize));
    }
    exact_duration_samples(packet, rate)
}

/// If `tb` counts samples of `rate` exactly, the packet's duration in samples.
/// Used for end trimming (the last packet of an Ogg stream is shortened that way).
pub(crate) fn exact_duration_samples(packet: &Packet, rate: u32) -> Option<usize> {
    let tb = packet.time_base;
    if packet.duration <= 0 || tb.num <= 0 || tb.den <= 0 || rate == 0 {
        return None;
    }
    if tb.den == tb.num * rate as i64 {
        return Some(packet.duration as usize);
    }
    // A finer time base in which every sample is a whole number of ticks (the MP3
    // demuxer's 1/14112000).
    if tb.num == 1 && tb.den % rate as i64 == 0 {
        let ticks = tb.den / rate as i64;
        if packet.duration % ticks == 0 {
            return Some((packet.duration / ticks) as usize);
        }
    }
    None
}

// ------------------------------------------------------------------ encoders

/// Interleaved f32 FIFO fed from frames of any supported sample format.
pub(crate) struct SampleFifo {
    pub(crate) channels: usize,
    buf: Vec<f32>,
    read: usize,
}

impl SampleFifo {
    pub(crate) fn new(channels: usize) -> SampleFifo {
        SampleFifo { channels, buf: Vec::new(), read: 0 }
    }

    /// Samples per channel available.
    pub(crate) fn len(&self) -> usize {
        (self.buf.len() - self.read) / self.channels
    }

    /// Append a frame, interleaving (and converting to f32). `order[i]` is the input
    /// channel stored at interleaved position `i`.
    pub(crate) fn push(&mut self, data: &AudioData, order: Option<&[usize]>) -> Result<()> {
        if data.channels() != self.channels {
            return Err(Error::arg(format!(
                "encoder configured for {} channels but received a frame with {}",
                self.channels,
                data.channels()
            )));
        }
        if self.read > 0 && self.read * 2 >= self.buf.len() {
            self.buf.drain(..self.read);
            self.read = 0;
        }
        let n = data.samples();
        let ch = self.channels;
        let start = self.buf.len();
        self.buf.resize(start + n * ch, 0.0);
        let dst = &mut self.buf[start..];
        macro_rules! fill {
            ($planes:expr, $conv:expr) => {
                for i in 0..ch {
                    let src = &$planes[order.map_or(i, |o| o[i])];
                    for (d, s) in dst[i..].iter_mut().step_by(ch).zip(src.iter()) {
                        *d = $conv(*s);
                    }
                }
            };
        }
        match data {
            AudioData::F32(p) => fill!(p, |s: f32| s),
            AudioData::S16(p) => fill!(p, |s: i16| s as f32 / 32768.0),
            AudioData::S32(p) => fill!(p, |s: i32| s as f32 / 2147483648.0),
            AudioData::U8(p) => fill!(p, |s: u8| (s as f32 - 128.0) / 128.0),
            AudioData::F64(p) => fill!(p, |s: f64| s as f32),
        }
        Ok(())
    }

    /// Borrow the next `n` samples per channel (interleaved) without consuming them.
    pub(crate) fn peek(&self, n: usize) -> &[f32] {
        &self.buf[self.read..self.read + n * self.channels]
    }

    pub(crate) fn consume(&mut self, n: usize) {
        self.read += n * self.channels;
        if self.read >= self.buf.len() {
            self.buf.clear();
            self.read = 0;
        }
    }

    /// Append `n` samples per channel of silence.
    pub(crate) fn pad(&mut self, n: usize) {
        let len = self.buf.len();
        self.buf.resize(len + n * self.channels, 0.0);
    }
}

/// Packet timing for an audio encoder: a running sample counter anchored at the first
/// frame's pts, shifted back by the encoder delay (ffmpeg convention: the first packet
/// has pts `first_pts - initial_padding`).
pub(crate) struct PacketClock {
    tb: Rational,
    rate: u32,
    anchor: Option<i64>,
    /// Samples (at `rate`) already assigned to packets.
    pos: i64,
    delay: i64,
}

impl PacketClock {
    pub(crate) fn new(tb: Rational, rate: u32, delay: u32) -> PacketClock {
        let tb = if tb_usable(tb) { tb } else { rate_tb(rate) };
        PacketClock { tb, rate, anchor: None, pos: 0, delay: delay as i64 }
    }

    /// Change the encoder delay; only meaningful before the first packet is stamped.
    pub(crate) fn set_delay(&mut self, delay: u32) {
        self.delay = delay as i64;
    }

    /// Note the pts of an incoming frame (only the first one anchors the clock).
    pub(crate) fn see_frame(&mut self, pts: Option<i64>, frame_tb: Rational) {
        if self.anchor.is_none() {
            let p = match pts {
                Some(p) if tb_usable(frame_tb) => rescale(p, frame_tb, self.tb),
                Some(p) => p,
                None => 0,
            };
            self.anchor = Some(p);
        }
    }

    fn at(&self, samples: i64) -> i64 {
        self.anchor.unwrap_or(0) + rescale(samples - self.delay, rate_tb(self.rate), self.tb)
    }

    /// Stamp a packet covering the next `samples` samples.
    pub(crate) fn stamp(&mut self, data: Vec<u8>, samples: usize) -> Packet {
        let start = self.at(self.pos);
        let end = self.at(self.pos + samples as i64);
        self.pos += samples as i64;
        let mut p = Packet::new(0, data);
        p.pts = Some(start);
        p.dts = Some(start);
        p.duration = end - start;
        p.time_base = self.tb;
        p.key = true;
        p
    }
}

/// Queue of finished packets with the usual `Again` / `Eof` protocol.
#[derive(Default)]
pub(crate) struct PacketQueue {
    packets: VecDeque<Packet>,
    pub(crate) flushed: bool,
}

impl PacketQueue {
    pub(crate) fn push(&mut self, p: Packet) {
        self.packets.push_back(p);
    }
    pub(crate) fn pop(&mut self) -> Result<Packet> {
        match self.packets.pop_front() {
            Some(p) => Ok(p),
            None if self.flushed => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }
}

/// Parse a bit rate option value such as `128k`, `1.5M` or `96000`.
pub(crate) fn parse_bitrate(s: &str) -> Option<u64> {
    fffmpeg_core::options::parse_size(s)
}

/// The audio frame of a `Frame`, or an error for video.
pub(crate) fn audio_frame(frame: &Frame) -> Result<&AudioFrame> {
    match frame {
        Frame::Audio(a) => Ok(a),
        _ => Err(Error::arg("audio encoder received a video frame")),
    }
}

pub(crate) fn check_sample_format(fmt: SampleFormat, allowed: &[SampleFormat], who: &str) -> Result<()> {
    if allowed.contains(&fmt) {
        Ok(())
    } else {
        Err(Error::arg(format!("{who}: unsupported sample format '{}'", fmt.name())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pkt(pts: Option<i64>, tb: Rational) -> Packet {
        let mut p = Packet::new(0, Vec::new());
        p.pts = pts;
        p.time_base = tb;
        p
    }

    fn pts_of(f: Frame) -> (i64, usize) {
        match f {
            Frame::Audio(a) => (a.pts.unwrap(), a.data.samples()),
            _ => unreachable!(),
        }
    }

    #[test]
    fn padding_is_dropped_and_pts_moves() {
        let tb = Rational::new(1, 44100);
        let mut out = DecoderOutput::new(1500);
        out.begin_packet(&pkt(Some(-1500), tb));
        out.push(AudioData::new(SampleFormat::F32, 2, 1152), 44100, None);
        assert!(matches!(out.pop(), Err(Error::Again)));
        out.begin_packet(&pkt(Some(-348), tb));
        out.push(AudioData::new(SampleFormat::F32, 2, 1152), 44100, None);
        assert_eq!(pts_of(out.pop().unwrap()), (0, 804));
        // A packet without pts continues the timeline.
        out.begin_packet(&pkt(None, tb));
        out.push(AudioData::new(SampleFormat::F32, 2, 1152), 44100, None);
        assert_eq!(pts_of(out.pop().unwrap()), (804, 1152));
        out.flush();
        assert!(matches!(out.pop(), Err(Error::Eof)));
    }

    #[test]
    fn coarse_time_base_does_not_drift() {
        let tb = Rational::new(1, 1000);
        let mut out = DecoderOutput::new(0);
        out.begin_packet(&pkt(Some(10), tb));
        let mut last = 0;
        for _ in 0..1000 {
            out.push(AudioData::new(SampleFormat::S16, 1, 441), 44100, None);
            out.begin_packet(&pkt(None, tb));
            last = pts_of(out.pop().unwrap()).0;
        }
        assert_eq!(last, 10 + 9990);
    }

    #[test]
    fn reset_rearms_only_at_stream_start() {
        let tb = Rational::new(1, 48000);
        let mut out = DecoderOutput::new(312);
        out.begin_packet(&pkt(Some(0), tb));
        out.push(AudioData::new(SampleFormat::F32, 1, 960), 48000, None);
        assert_eq!(pts_of(out.pop().unwrap()), (312, 648));
        out.reset();
        out.begin_packet(&pkt(Some(96000), tb));
        out.push(AudioData::new(SampleFormat::F32, 1, 960), 48000, None);
        assert_eq!(pts_of(out.pop().unwrap()), (96000, 960));
        out.reset();
        out.begin_packet(&pkt(Some(0), tb));
        out.push(AudioData::new(SampleFormat::F32, 1, 960), 48000, Some(900));
        assert_eq!(pts_of(out.pop().unwrap()), (312, 588));
    }

    #[test]
    fn fifo_interleaves_and_converts() {
        let mut f = SampleFifo::new(2);
        f.push(&AudioData::S16(vec![vec![16384, -16384], vec![0, 32767]]), None).unwrap();
        assert_eq!(f.len(), 2);
        assert_eq!(f.peek(2), &[0.5, 0.0, -0.5, 32767.0 / 32768.0]);
        f.consume(1);
        f.push(&AudioData::F32(vec![vec![0.25], vec![-0.25]]), Some(&[1, 0])).unwrap();
        assert_eq!(f.peek(2), &[-0.5, 32767.0 / 32768.0, -0.25, 0.25]);
        assert!(f.push(&AudioData::F32(vec![vec![0.0]]), None).is_err());
    }

    #[test]
    fn clock_starts_before_anchor_by_delay() {
        let mut c = PacketClock::new(Rational::new(1, 48000), 48000, 312);
        c.see_frame(Some(1000), Rational::new(1, 1000));
        let a = c.stamp(vec![1], 960);
        let b = c.stamp(vec![2], 960);
        assert_eq!((a.pts, a.duration), (Some(48000 - 312), 960));
        assert_eq!(b.pts, Some(48000 - 312 + 960));
        // Coarse time base: durations add up without drift.
        let mut c = PacketClock::new(Rational::new(1, 1000), 44100, 0);
        c.see_frame(None, Rational::new(0, 1));
        let total: i64 = (0..1000).map(|_| c.stamp(Vec::new(), 1152).duration).sum();
        assert_eq!(total, rescale(1_152_000, Rational::new(1, 44100), Rational::new(1, 1000)));
    }
}
