//! Timestamp discontinuities of inputs whose format allows them (MPEG transport streams).
//!
//! Such streams may restart their clock at any point: two recordings joined byte by byte
//! (`cat a.ts b.ts`, the `concat:` protocol), a broadcast that wraps or is re-timed. Like
//! ffmpeg, the reader notices a jump and shifts everything after it so that the output
//! keeps running time.
use fffmpeg_core::{rescale, MediaType, Packet, Rational};

/// A jump of more than this many microseconds, in either direction, is a discontinuity.
const JUMP_US: i64 = 10_000_000;
/// Going back by more than this many microseconds is a discontinuity too.
const BACKWARDS_US: i64 = 100_000;

pub struct Discontinuity {
    enabled: bool,
    /// Added to every timestamp of the input (microseconds).
    offset_us: i64,
    /// Per stream: where its next packet is expected (dts + duration of the last one).
    next_dts_us: Vec<Option<i64>>,
    /// The dts of the last audio / video packet of any stream.
    last_us: Option<i64>,
}

impl Discontinuity {
    pub fn new(format_name: &str, streams: usize) -> Discontinuity {
        Discontinuity {
            enabled: format_name == "mpegts",
            offset_us: 0,
            next_dts_us: vec![None; streams],
            last_us: None,
        }
    }

    /// What has been added to the timestamps of the last packet (microseconds).
    pub fn offset_us(&self) -> i64 {
        self.offset_us
    }

    /// Correct the timestamps of the next packet read from the input.
    pub fn apply(&mut self, pkt: &mut Packet, media: MediaType) {
        if !self.enabled || !pkt.time_base.is_valid() {
            return;
        }
        let shift = |pkt: &mut Packet, us: i64| {
            let d = rescale(us, Rational::MICROS, pkt.time_base);
            pkt.pts = pkt.pts.map(|t| t + d);
            pkt.dts = pkt.dts.map(|t| t + d);
        };
        if self.offset_us != 0 {
            shift(pkt, self.offset_us);
        }
        if !matches!(media, MediaType::Video | MediaType::Audio) {
            return;
        }
        let Some(dts) = pkt.dts_or_pts() else { return };
        let mut dts_us = rescale(dts, pkt.time_base, Rational::MICROS);
        let expected = self.next_dts_us.get(pkt.stream_index).copied().flatten();
        let delta = match expected {
            // Within a stream: far from where the stream was going, or going back.
            Some(e) if (dts_us - e).abs() > JUMP_US || dts_us + BACKWARDS_US < e => Some(dts_us - e),
            Some(_) => None,
            // The first packet of a stream is compared with the other streams.
            None => self.last_us.map(|l| dts_us - l).filter(|d| d.abs() > JUMP_US),
        };
        if let Some(delta) = delta {
            self.offset_us -= delta;
            crate::log_verbose!(
                "timestamp discontinuity (stream {}): {} us, new offset {} us",
                pkt.stream_index,
                delta,
                self.offset_us
            );
            shift(pkt, -delta);
            dts_us -= delta;
        }
        let duration_us = rescale(pkt.duration.max(0), pkt.time_base, Rational::MICROS);
        if let Some(slot) = self.next_dts_us.get_mut(pkt.stream_index) {
            *slot = Some(dts_us + duration_us);
        }
        self.last_us = Some(dts_us);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn packet(stream: usize, dts: i64) -> Packet {
        let mut p = Packet::new(stream, Vec::new());
        p.pts = Some(dts);
        p.dts = Some(dts);
        p.duration = 3600;
        p.time_base = Rational::new(1, 90000);
        p
    }

    #[test]
    fn restart_continues_the_timeline() {
        let mut d = Discontinuity::new("mpegts", 2);
        let mut out = Vec::new();
        // Two copies of the same two-stream recording, one after the other.
        for _ in 0..2 {
            for i in 0..100 {
                for s in 0..2 {
                    let mut p = packet(s, 126_000 + i * 3600);
                    d.apply(&mut p, if s == 0 { MediaType::Video } else { MediaType::Audio });
                    out.push((s, p.dts.unwrap()));
                }
            }
        }
        for s in 0..2 {
            let ts: Vec<i64> = out.iter().filter(|(x, _)| *x == s).map(|(_, t)| *t).collect();
            assert_eq!(ts.len(), 200);
            assert!(ts.windows(2).all(|w| w[1] - w[0] == 3600), "stream {s} is continuous");
        }
        // Other formats are left alone.
        let mut d = Discontinuity::new("matroska", 1);
        let mut p = packet(0, 900_000);
        d.apply(&mut p, MediaType::Video);
        let mut p = packet(0, 0);
        d.apply(&mut p, MediaType::Video);
        assert_eq!(p.dts, Some(0));
    }

    #[test]
    fn small_steps_are_kept() {
        let mut d = Discontinuity::new("mpegts", 1);
        for dts in [0, 3600, 7200, 5400, 14_400, 18_000] {
            let mut p = packet(0, dts);
            d.apply(&mut p, MediaType::Video);
            assert_eq!(p.dts, Some(dts));
        }
    }
}
