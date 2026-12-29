//! Sending a stream as RTP, with the reports that say how several of them belong together.
use super::pack::Packer;
use fffmpeg_core::{Error, Packet, Rational, Result};
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Reports this often; the first one comes before the first packet. RFC 3550 (6.2) allows more
/// than one in five seconds for streams of some bandwidth, and whoever joins in the middle
/// cannot bring sound and picture together before one has come.
const REPORTS: Duration = Duration::from_secs(1);

/// The time of day, as NTP counts it: seconds since 1900.
fn now() -> f64 {
    SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs_f64() + 2_208_988_800.0
}

/// `rtpflags`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Flags {
    pub skip_rtcp: bool,
    pub mode0: bool,
    /// AAC as MP4A-LATM.
    pub latm: bool,
    pub send_bye: bool,
    /// `-rtp_timestamp`: the RTP time of time 0, by which can be tried what happens when it runs over.
    pub base: Option<u32>,
}

impl Flags {
    pub fn parse(options: &fffmpeg_core::Options) -> Result<Flags> {
        let mut f = Flags::default();
        for name in options.get("rtpflags").unwrap_or("").split(['+', '|']).filter(|f| !f.is_empty() && *f != "0") {
            match name {
                "skip_rtcp" => f.skip_rtcp = true,
                "h264_mode0" => f.mode0 = true,
                "latm" => f.latm = true,
                "send_bye" => f.send_bye = true,
                other => return Err(Error::Unsupported(format!("rtp: the flag '{other}' of -rtpflags"))),
            }
        }
        if let Some(v) = options.get("rtp_timestamp") {
            let e = || Error::arg(format!("rtp: invalid value '{v}' for option 'rtp_timestamp'"));
            f.base = Some(v.trim().parse().map_err(|_| e())?);
        }
        Ok(f)
    }
}

/// The time of day at which the streams have their time 0. Streams that go out as separate
/// outputs of one program share it, or nobody could tell that they belong together.
#[derive(Default)]
pub struct Clock(Option<f64>);

static SHARED: Mutex<f64> = Mutex::new(0.0);

impl Clock {
    /// `at`: the time of the packet that is sent now.
    fn zero(&mut self, at: f64) -> f64 {
        *self.0.get_or_insert_with(|| {
            let own = now() - at;
            let mut shared = SHARED.lock().unwrap_or_else(|e| e.into_inner());
            // (another run in the same process has times of its own)
            if (*shared - own).abs() > 10.0 {
                *shared = own;
            }
            *shared
        })
    }
}

pub struct Sending {
    pub packer: Packer,
    pub ssrc: u32,
    seq: u16,
    /// RTP time of time 0.
    base: u32,
    packets: u32,
    octets: u32,
    reported: Option<Instant>,
    name: String,
    flags: Flags,
}

/// To where: the media of a stream, or its reports.
pub type Send<'a> = &'a mut dyn FnMut(bool, &[u8]) -> Result<()>;

impl Sending {
    pub fn new(packer: Packer, flags: Flags, name: &str) -> Sending {
        Sending {
            packer,
            ssrc: super::random(),
            seq: super::random() as u16,
            base: flags.base.unwrap_or_else(super::random),
            packets: 0,
            octets: 0,
            reported: None,
            name: name.chars().take(200).collect(),
            flags,
        }
    }

    /// `-seq` and `-ssrc`.
    pub fn numbered(mut self, options: &fffmpeg_core::Options) -> Result<Sending> {
        let number = |key: &str, max: i64| -> Result<Option<i64>> {
            let Some(v) = options.get(key) else { return Ok(None) };
            let n = v.trim().parse().ok().filter(|n| (-1..=max).contains(n));
            n.map(|n: i64| Some(n).filter(|n| *n >= 0))
                .ok_or_else(|| Error::arg(format!("rtp: invalid value '{v}' for option '{key}'")))
        };
        self.seq = number("seq", 65_535)?.map_or(self.seq, |n| n as u16);
        self.ssrc = number("ssrc", u32::MAX as i64)?.filter(|n| *n > 0).map_or(self.ssrc, |n| n as u32);
        Ok(self)
    }

    pub fn write(&mut self, p: &Packet, clock: &mut Clock, send: Send) -> Result<()> {
        let tb = Rational::new(1, self.packer.clock as i64);
        let time = p.pts.or(p.dts).map_or(0, |t| fffmpeg_core::rescale(t, p.time_base, tb));
        if !self.flags.skip_rtcp && self.reported.is_none_or(|r| r.elapsed() >= REPORTS) {
            // (pictures are sent in the order of their dts)
            let at = p.dts.or(p.pts).map_or(0, |t| fffmpeg_core::rescale(t, p.time_base, tb));
            self.report_at(at as f64 / self.packer.clock as f64, clock, send)?;
        }
        let (kind, ssrc, base) = (self.packer.payload_type, self.ssrc, self.base);
        let (seq, packets, octets) = (&mut self.seq, &mut self.packets, &mut self.octets);
        let mut b = Vec::with_capacity(1500);
        self.packer.pack(p, &mut |(data, marker, off)| {
            b.clear();
            b.extend_from_slice(&[0x80, kind | (marker as u8) << 7]);
            b.extend_from_slice(&seq.to_be_bytes());
            b.extend_from_slice(&base.wrapping_add((time + off) as u32).to_be_bytes());
            b.extend_from_slice(&ssrc.to_be_bytes());
            b.extend_from_slice(data);
            *seq = seq.wrapping_add(1);
            *packets = packets.wrapping_add(1);
            *octets = octets.wrapping_add(data.len() as u32);
            send(false, &b)
        })
    }

    /// The report that is due at this time of the stream, in seconds, sent now.
    pub fn report_at(&mut self, seconds: f64, clock: &mut Clock, send: Send) -> Result<()> {
        self.reported = Some(Instant::now());
        let at = (seconds * self.packer.clock as f64).round() as i64;
        send(true, &self.report(clock.zero(seconds) + seconds, self.base.wrapping_add(at as u32), false))
    }

    /// The last word, if wanted.
    pub fn end(&mut self, clock: &mut Clock, send: Send) -> Result<()> {
        if !self.flags.send_bye || self.packets == 0 {
            return Ok(());
        }
        // (the time of now, whatever the last packet was)
        let ntp = now();
        let at = (ntp - clock.zero(0.0)) * self.packer.clock as f64;
        send(true, &self.report(ntp, self.base.wrapping_add(at as i64 as u32), true))
    }

    /// A sender report, our name, and the goodbye.
    fn report(&self, ntp: f64, time: u32, bye: bool) -> Vec<u8> {
        let mut b = vec![0x80, 200, 0, 6];
        b.extend_from_slice(&self.ssrc.to_be_bytes());
        b.extend_from_slice(&(ntp as u32).to_be_bytes());
        b.extend_from_slice(&((ntp.fract() * 4_294_967_296.0) as u32).to_be_bytes());
        for v in [time, self.packets, self.octets] {
            b.extend_from_slice(&v.to_be_bytes());
        }
        let mut item = vec![1, self.name.len().min(255) as u8];
        item.extend_from_slice(&self.name.as_bytes()[..self.name.len().min(255)]);
        // at least one byte of zero ends the list
        item.resize((item.len() + 1).next_multiple_of(4), 0);
        b.extend_from_slice(&[0x81, 202, 0, (1 + item.len() / 4) as u8]);
        b.extend_from_slice(&self.ssrc.to_be_bytes());
        b.extend_from_slice(&item);
        if bye {
            b.extend_from_slice(&[0x81, 203, 0, 1]);
            b.extend_from_slice(&self.ssrc.to_be_bytes());
        }
        b
    }
}

#[cfg(test)]
mod tests {
    use super::super::rtp;
    use super::*;
    use fffmpeg_core::{CodecId, CodecParameters};

    #[test]
    fn packets_and_reports() {
        let mut c = CodecParameters::new(CodecId::PcmMulaw);
        (c.sample_rate, c.channels) = (8000, 1);
        let mut o = fffmpeg_core::Options::new();
        o.set("seq", "65535");
        o.set("ssrc", "77");
        o.set("rtpflags", "send_bye");
        let packer = Packer::new(&c, 97, false, 1472, Flags::default()).unwrap();
        let mut s = Sending::new(packer, Flags::parse(&o).unwrap(), "me").numbered(&o).unwrap();
        let (mut media, mut reports, mut clock) = (Vec::new(), Vec::new(), Clock::default());
        for i in 0..3 {
            let p = Packet {
                data: vec![1; 160],
                pts: Some(i * 20),
                time_base: Rational::new(1, 1000),
                ..Default::default()
            };
            s.write(&p, &mut clock, &mut |r, b| {
                if r { &mut reports } else { &mut media }.push(b.to_vec());
                Ok(())
            })
            .unwrap();
        }
        s.end(&mut clock, &mut |r, b| {
            assert!(r);
            reports.push(b.to_vec());
            Ok(())
        })
        .unwrap();
        let h: Vec<rtp::Header> = media.iter().map(|b| rtp::parse(b).unwrap().0).collect();
        assert_eq!(h.iter().map(|h| h.seq).collect::<Vec<_>>(), [65535, 0, 1]);
        assert_eq!((h[1].time.wrapping_sub(h[0].time), h[0].payload, h[0].ssrc), (160, 0, 77));
        assert_eq!(reports.len(), 2);
        let (first, bye) = rtp::parse_rtcp(&reports[0]);
        assert_eq!((first.unwrap().time, first.unwrap().ssrc, bye), (h[0].time, 77, false));
        assert!(rtp::parse_rtcp(&reports[1]).1);
        // every part has the length that it says
        assert_eq!(reports[1].len(), 28 + (1 + reports[1][31] as usize) * 4 + 8);
        for bad in [("seq", "x"), ("seq", "70000"), ("ssrc", "-5")] {
            let mut o = fffmpeg_core::Options::new();
            o.set(bad.0, bad.1);
            let packer = Packer::new(&c, 97, false, 1472, Flags::default()).unwrap();
            assert!(Sending::new(packer, Flags::default(), "").numbered(&o).is_err());
        }
        o.set("rtp_timestamp", "-1");
        assert!(Flags::parse(&o).is_err());
        o.set("rtp_timestamp", "4294967295");
        assert_eq!(Flags::parse(&o).unwrap().base, Some(u32::MAX));
        o.set("rtpflags", "rfc2190");
        assert!(Flags::parse(&o).is_err());
    }
}
