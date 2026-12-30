//! Timestamps of copied streams: decoding times the container does not store, where a
//! seek for a copy starts, and audio times that a coarse clock has rounded.
use crate::probe::{h264, hevc};
use fffmpeg_core::{rescale, CodecId, CodecParameters, MediaType, Packet, Rational, Stream};

/// How many pictures the decoder of a stream holds back to put them in order, as far as
/// the headers say (0 when they do not).
pub fn reorder_depth(p: &CodecParameters) -> usize {
    match p.codec_id {
        CodecId::H264 => {
            let sps = match fffmpeg_core::h26x::AvcConfig::parse(&p.extradata) {
                Ok(c) if p.extradata.first() == Some(&1) => c.sps.first().cloned(),
                _ => annexb_nal(&p.extradata, |n| n[0] & 0x1f == 7),
            };
            sps.and_then(|n| h264::parse_sps(&n).ok()).and_then(|s| s.reorder_frames).unwrap_or(0) as usize
        }
        CodecId::Hevc => {
            let nals = match hevc::Config::parse(&p.extradata) {
                Some(c) => c.nals,
                None => annexb_nal(&p.extradata, |n| hevc::nal_type(n) == hevc::NAL_SPS).into_iter().collect(),
            };
            nals.iter()
                .find(|n| hevc::nal_type(n) == hevc::NAL_SPS)
                .and_then(|n| hevc::parse_sps(n).ok())
                .map_or(0, |s| s.reorder as usize)
        }
        CodecId::Mpeg1Video | CodecId::Mpeg2Video => 1,
        CodecId::Mpeg4 if p.b_pictures => 1,
        _ => 0,
    }
    .min(16)
}

fn annexb_nal(data: &[u8], want: impl Fn(&[u8]) -> bool) -> Option<Vec<u8>> {
    h264::annexb_raw_nals(data).into_iter().map(|(n, _)| n).find(|n| !n.is_empty() && want(n)).map(<[u8]>::to_vec)
}

/// The running decode time of one input stream. Containers such as Matroska store
/// presentation times only; ffmpeg fills in the decoding times when it copies.
pub struct DecodeClock {
    media: MediaType,
    depth: usize,
    /// The latest presentation times, in order (the first slot is the incoming one).
    recent: Vec<Option<i64>>,
    /// Microseconds.
    frame_us: Option<i64>,
    sample_rate: i64,
    frame_size: i64,
    next: Option<i64>,
    seen: bool,
}

impl DecodeClock {
    pub fn new(st: &Stream) -> DecodeClock {
        let depth = if st.media_type() == MediaType::Video { reorder_depth(&st.params) } else { 0 };
        let rate = st.params.frame_rate;
        DecodeClock {
            media: st.media_type(),
            depth,
            recent: vec![None; depth + 1],
            frame_us: rate.is_valid().then(|| rescale(1, rate.inv(), Rational::MICROS)),
            sample_rate: st.params.sample_rate as i64,
            frame_size: st.params.frame_size as i64,
            next: None,
            seen: false,
        }
    }

    /// Work out the decode time of the next packet: the one it carries (or that follows
    /// from the order of the presentation times, which is then stored in it), else where
    /// the previous packet led. Returns it in microseconds.
    pub fn next(&mut self, p: &mut Packet) -> i64 {
        if self.media == MediaType::Video && p.dts.is_none() && p.pts.is_some() {
            // A picture is decoded when the one shown `depth` pictures earlier leaves the
            // reorder buffer.
            self.recent[0] = p.pts;
            self.recent.sort_unstable();
            p.dts = self.recent[0];
        }
        let us = |t: i64| rescale(t, p.time_base, Rational::MICROS);
        if !self.seen {
            self.seen = true;
            let lead = self.frame_us.map_or(0, |f| f * self.depth as i64);
            self.next.get_or_insert(p.pts.map_or(0, us) - lead);
        }
        let dts = p.dts.map(us).or(self.next).unwrap_or(0);
        let step = match self.media {
            MediaType::Audio if p.duration <= 0 && self.sample_rate > 0 => {
                self.frame_size * 1_000_000 / self.sample_rate
            }
            MediaType::Video if p.duration <= 0 => self.frame_us.unwrap_or(0),
            _ => us(p.duration.max(0)),
        };
        self.next = Some(dts + step);
        dts
    }
}

/// Samples in a packet when the codec's packets all have the same length (0: unknown).
pub fn packet_samples(par: &CodecParameters, bytes: usize) -> i64 {
    if par.codec_id.is_pcm() && par.channels > 0 {
        let frame = match par.block_align {
            0 => par.bits_per_sample as usize / 8 * par.channels as usize,
            b => b as usize,
        };
        return if frame > 0 { (bytes / frame) as i64 } else { 0 };
    }
    match (par.frame_size, par.codec_id) {
        (_, CodecId::Opus | CodecId::Vorbis | CodecId::Flac) => 0,
        (n, _) if n > 1 => n as i64,
        (_, CodecId::Aac) => 1024,
        (_, CodecId::Mp3) => {
            if par.sample_rate > 0 && par.sample_rate < 32_000 {
                576
            } else {
                1152
            }
        }
        (_, CodecId::Mp2) => 1152,
        (_, CodecId::Ac3) => 1536,
        _ => 0,
    }
}

/// Follows the sample count of an audio stream whose timestamps were rounded to a coarse
/// clock (Matroska and FLV count milliseconds): a rounded time stands for an interval,
/// and as long as the running count lies in it, the count is the exact time.
#[derive(Default)]
pub struct SampleClock {
    /// Where the next packet begins, in samples.
    next: Option<i64>,
}

impl SampleClock {
    /// `ts` in `from` units as a time in `to` units; `samples` is the packet's length.
    pub fn convert(&mut self, ts: i64, from: Rational, to: Rational, rate: i64, samples: i64) -> i64 {
        let per_sample = Rational::new(1, rate.max(1));
        let nearest = rescale(ts, from, per_sample);
        // nothing to gain when the source clock is not the coarser one
        let coarse = from.num as i128 * to.den as i128 > to.num as i128 * from.den as i128;
        if let (Some(next), true, true) = (self.next, samples > 0, coarse) {
            // the interval of half a source tick around `ts`, in samples, rounded outwards
            let (num, den) = (from.num as i128 * per_sample.den as i128, 2 * from.den as i128 * per_sample.num as i128);
            let lo = ((2 * ts as i128 - 1) * num).div_euclid(den) as i64;
            let hi = -(-(2 * ts as i128 + 1) * num).div_euclid(den) as i64;
            // more than its own width outside of it: the stream has jumped
            let width = hi - lo;
            if next >= lo - width && next <= hi + width {
                let at = next.clamp(lo, hi);
                self.next = Some(at + samples);
                return rescale(at, per_sample, to);
            }
        }
        self.next = Some(nearest + samples);
        rescale(ts, from, to)
    }
}

/// ffmpeg seeks this much earlier (in microseconds) in formats whose index may count in
/// decoding times, when a stream has reordered pictures.
pub const SEEK_LEAD_US: i64 = 3_000_000 / 23;

/// Formats whose seek positions are presentation times: no lead is needed there.
pub fn seeks_by_pts(format_name: &str) -> bool {
    matches!(format_name, "mp4" | "mov" | "ipod" | "3gp" | "3g2" | "hls" | "concat")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_clock_undoes_millisecond_rounding() {
        let (ms, out) = (Rational::MILLIS, Rational::new(1, 44_100));
        let mut c = SampleClock::default();
        for i in 0..5000i64 {
            let exact = i * 1024;
            let ts = rescale(exact, out, ms);
            assert_eq!(c.convert(ts, ms, out, 44_100, 1024), exact, "packet {i}");
        }
        // a gap is followed, not smoothed over
        assert_eq!(c.convert(500_000, ms, out, 44_100, 1024), 22_050_000);
        assert_eq!(c.convert(500_023, ms, out, 44_100, 1024), 22_051_024);
    }

    #[test]
    fn missing_decode_times() {
        let mut par = CodecParameters::new(CodecId::Vp8);
        par.frame_rate = Rational::new(25, 1);
        let mut st = Stream::new(0, par, Rational::MILLIS);
        st.params.media_type = MediaType::Video;
        let mut c = DecodeClock::new(&st);
        c.depth = 2;
        c.recent = vec![None; 3];
        let got: Vec<(Option<i64>, i64)> = [23, 143, 63, 103, 263, 183]
            .iter()
            .map(|&t| {
                let mut p = Packet::new(0, Vec::new());
                p.time_base = Rational::MILLIS;
                p.pts = Some(t);
                p.duration = 40;
                let us = c.next(&mut p);
                (p.dts, us / 1000)
            })
            .collect();
        assert_eq!(got, [(None, -57), (None, -17), (Some(23), 23), (Some(63), 63), (Some(103), 103), (Some(143), 143)]);
    }
}
