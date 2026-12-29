//! From RTP payloads to the packets of a codec: H.264 (RFC 6184), H.265 (RFC 7798), AAC
//! (RFC 3640, and RFC 6416 as LATM), Opus (RFC 7587) and G.711 (RFC 3551).
use super::latm;
use super::sdp::Media;
use crate::log::verbose;
use fffmpeg_core::{h26x, CodecId, CodecParameters, Error, Rational, Result};

/// Damaged input may not collect more than this for one packet.
const LARGEST: usize = 64 << 20;
const START: [u8; 4] = [0, 0, 0, 1];

#[derive(Debug, Default, PartialEq)]
pub struct Unit {
    pub data: Vec<u8>,
    /// In units of the RTP clock.
    pub time: i64,
    pub duration: i64,
    pub key: bool,
}

enum Kind {
    H264,
    Hevc,
    Aac {
        size: u32,
        index: u32,
        delta: u32,
        samples: i64,
        /// A packet that comes in several payloads: its size and what is there.
        part: Option<(usize, Vec<u8>)>,
    },
    /// AAC as MP4A-LATM.
    Latm {
        /// The packets say how they are made.
        inside: bool,
        config: Option<latm::Config>,
        clock: u32,
        /// The payloads of an element until the marker.
        part: Vec<u8>,
        broken: bool,
        /// Something is missing before it.
        gap: bool,
    },
    Opus,
    /// Samples of one byte.
    Bytes {
        channels: i64,
    },
}

pub struct Payload {
    kind: Kind,
    /// The picture that is being collected.
    picture: Vec<u8>,
    time: i64,
    key: bool,
    /// The picture has slices (and not only headers).
    slices: bool,
    /// Where in `picture` the NAL unit begins that comes in fragments.
    fragment: Option<usize>,
}

pub fn from_base64(text: &str) -> Vec<u8> {
    let (mut out, mut word, mut bits) = (Vec::new(), 0u32, 0);
    for c in text.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => continue,
        };
        (word, bits) = (word << 6 | v as u32, bits + 6);
        if bits >= 8 {
            bits -= 8;
            out.push((word >> bits) as u8);
        }
    }
    out
}

fn from_hex(text: &str) -> Vec<u8> {
    let digits: Vec<u8> = text.chars().filter_map(|c| c.to_digit(16)).map(|d| d as u8).collect();
    digits.chunks(2).filter(|d| d.len() == 2).map(|d| d[0] << 4 | d[1]).collect()
}

/// Parameter sets in the description, as an Annex B stream.
fn parameter_sets(m: &Media, names: &[&str]) -> Vec<u8> {
    let mut out = Vec::new();
    for set in names.iter().filter_map(|n| m.param(n)).flat_map(|v| v.split(',')) {
        let nal = from_base64(set);
        if !nal.is_empty() {
            out.extend_from_slice(&START);
            out.extend_from_slice(&nal);
        }
    }
    out
}

fn opus_head(channels: u8) -> Vec<u8> {
    let mut h = b"OpusHead\x01".to_vec();
    h.push(channels);
    h.extend_from_slice(&[0, 0]);
    h.extend_from_slice(&48_000u32.to_le_bytes());
    h.extend_from_slice(&[0, 0, 0]);
    h
}

/// Samples (48 kHz) of an Opus packet (RFC 6716, 3.1).
fn opus_samples(p: &[u8]) -> i64 {
    let Some(&toc) = p.first() else { return 0 };
    let frame = match toc >> 3 {
        c @ 0..=11 => [480, 960, 1920, 2880][c as usize & 3],
        c @ 12..=15 => [480, 960][c as usize & 1],
        c => [120, 240, 480, 960][c as usize & 3],
    };
    let count = match toc & 3 {
        0 => 1,
        3 => p.get(1).map_or(0, |b| b & 63) as i64,
        _ => 2,
    };
    frame * count
}

fn bits(data: &[u8], at: &mut usize, n: u32) -> usize {
    let mut v = 0;
    for _ in 0..n {
        v = v << 1 | data.get(*at / 8).map_or(0, |b| b >> (7 - *at % 8) & 1) as usize;
        *at += 1;
    }
    v
}

impl Payload {
    /// For a stream of the description, with its codec parameters. An error says what it is
    /// that we do not have.
    pub fn new(m: &Media) -> Result<(Payload, CodecParameters)> {
        let unsupported = |what: String| Err(Error::Unsupported(format!("rtsp: {what}")));
        let mut p = match m.kind.as_str() {
            "video" => CodecParameters::new(CodecId::H264),
            "audio" => CodecParameters::new(CodecId::Aac),
            other => return unsupported(format!("a stream of type '{other}'")),
        };
        if m.clock == 0 {
            return Err(Error::invalid(format!("rtsp: no clock rate for {}", m.encoding)));
        }
        let kind = match m.encoding.as_str() {
            "H264" => {
                if m.number("packetization-mode") == Some(2) {
                    return unsupported("H.264 in interleaved mode".into());
                }
                p.codec_id = CodecId::H264;
                p.extradata = parameter_sets(m, &["sprop-parameter-sets"]);
                Kind::H264
            }
            "H265" => {
                if m.number("sprop-max-don-diff").is_some_and(|n| n > 0) {
                    return unsupported("H.265 out of decoding order".into());
                }
                p.codec_id = CodecId::Hevc;
                p.extradata = parameter_sets(m, &["sprop-vps", "sprop-sps", "sprop-pps"]);
                Kind::Hevc
            }
            "MPEG4-GENERIC" => {
                let mode = m.param("mode").unwrap_or("").to_ascii_lowercase();
                let config = from_hex(m.param("config").unwrap_or(""));
                if !matches!(mode.as_str(), "aac-hbr" | "aac-lbr") || config.is_empty() {
                    return unsupported(format!("MPEG-4 audio in mode '{mode}'"));
                }
                let (_, rate, channels) = h26x::aac_parse_asc(&config)?;
                p.codec_id = CodecId::Aac;
                p.sample_rate = rate;
                p.channels = if channels == 0 { m.channels.max(1) } else { channels as u16 };
                p.frame_size = 1024;
                p.extradata = config;
                let default = if mode == "aac-hbr" { (13, 3) } else { (6, 2) };
                let field = |n: &str, d: u32| m.number(n).unwrap_or(d).min(32);
                Kind::Aac {
                    size: field("sizelength", default.0),
                    index: field("indexlength", default.1),
                    delta: field("indexdeltalength", default.1),
                    samples: m.number("constantduration").map_or(1024 * m.clock as i64 / rate.max(1) as i64, i64::from),
                    part: None,
                }
            }
            "MP4A-LATM" => {
                // (the configuration is in the packets unless this says otherwise)
                let inside = m.number("cpresent") != Some(0);
                let config = match m.param("config").map(from_hex).filter(|c| !c.is_empty()) {
                    Some(c) => Some(latm::Config::parse(&c)?),
                    None if !inside => return unsupported("MPEG-4 audio without its configuration".into()),
                    None => None,
                };
                p.codec_id = CodecId::Aac;
                p.frame_size = 1024;
                (p.sample_rate, p.channels) = (m.clock, m.channels.max(1));
                if let Some(c) = &config {
                    configured(&mut p, &c.asc)?;
                }
                Kind::Latm { inside, config, clock: m.clock, part: Vec::new(), broken: false, gap: false }
            }
            "OPUS" => {
                p.codec_id = CodecId::Opus;
                p.sample_rate = 48_000;
                // (the 2 of `opus/48000/2` is fixed)
                p.channels = if m.param("sprop-stereo") == Some("0") { 1 } else { 2 };
                p.extradata = opus_head(p.channels as u8);
                Kind::Opus
            }
            "PCMU" | "PCMA" => {
                p.codec_id = if m.encoding == "PCMU" { CodecId::PcmMulaw } else { CodecId::PcmAlaw };
                p.sample_rate = m.clock;
                p.channels = m.channels.max(1);
                p.bits_per_sample = 8;
                p.block_align = p.channels as u32;
                Kind::Bytes { channels: p.channels as i64 }
            }
            "" => return unsupported(format!("payload type {} without a name", m.payload)),
            other => return unsupported(format!("the payload format {other}")),
        };
        if let Some(r) = m.frame_rate {
            p.frame_rate = Rational::new((r * 1000.0).round() as i64, 1000);
        }
        let payload = Payload { kind, picture: Vec::new(), time: i64::MIN, key: false, slices: false, fragment: None };
        Ok((payload, p))
    }

    /// What only the packets say about the stream, once it is known.
    pub fn learned(&self, p: &mut CodecParameters) {
        if let (Kind::Latm { config: Some(c), .. }, true) = (&self.kind, p.extradata.is_empty()) {
            let _ = configured(p, &c.asc);
        }
    }

    /// The payload of the next packet. `gap`: some are missing before it.
    pub fn push(&mut self, b: &[u8], marker: bool, time: i64, gap: bool, out: &mut Vec<Unit>) {
        match &mut self.kind {
            Kind::H264 | Kind::Hevc => self.picture_part(b, marker, time, gap, out),
            Kind::Aac { size, index, delta, samples, part } => {
                if gap {
                    *part = None;
                }
                let sizes = (*size, *index, *delta);
                aac(b, sizes, *samples, part, time, out);
            }
            Kind::Latm { inside, config, clock, part, broken, gap: before } => {
                // (a packet is an element, or a part of one)
                if time != self.time {
                    // (the end of the one before is missing, or was not marked)
                    part.clear();
                    (*broken, *before, self.time) = (false, gap, time);
                } else {
                    *broken |= gap;
                }
                part.extend_from_slice(b);
                *broken |= part.len() > 1 << 20;
                if marker || *broken {
                    let data = std::mem::take(part);
                    if !*broken {
                        latm(&data, (*inside, *before, *clock), config, time, out);
                    }
                }
            }
            Kind::Opus => {
                if !b.is_empty() {
                    out.push(Unit { data: b.to_vec(), time, duration: opus_samples(b), key: true });
                }
            }
            Kind::Bytes { channels } => {
                let whole = b.len() - b.len() % *channels as usize;
                if whole > 0 {
                    let duration = whole as i64 / *channels;
                    out.push(Unit { data: b[..whole].to_vec(), time, duration, key: true });
                }
            }
        }
    }

    /// The picture that is complete, if there is one.
    fn finish(&mut self, out: &mut Vec<Unit>) {
        self.drop_fragment();
        if !self.picture.is_empty() {
            let data = std::mem::take(&mut self.picture);
            out.push(Unit { data, time: self.time, duration: 0, key: self.key });
        }
        (self.key, self.slices) = (false, false);
    }

    fn drop_fragment(&mut self) {
        if let Some(at) = self.fragment.take() {
            self.picture.truncate(at);
        }
    }

    fn nal(&mut self, nal: &[u8]) {
        let Some(&first) = nal.first() else { return };
        let (slice, key) = match self.kind {
            Kind::H264 => (matches!(first & 31, 1..=5), first & 31 == 5),
            _ => (first >> 1 & 63 < 32, (16..=23).contains(&(first >> 1 & 63))),
        };
        self.slices |= slice;
        self.key |= key;
        self.picture.extend_from_slice(&START);
        self.picture.extend_from_slice(nal);
    }

    /// Several NAL units in one payload.
    fn aggregate(&mut self, mut b: &[u8]) {
        while b.len() > 2 {
            let n = u16::from_be_bytes([b[0], b[1]]) as usize;
            let Some(nal) = b.get(2..2 + n) else { return };
            self.nal(nal);
            b = &b[2 + n..];
        }
    }

    /// A piece of a NAL unit; `header`: that of the whole unit.
    fn piece(&mut self, start: bool, end: bool, header: &[u8], data: &[u8]) {
        if start {
            self.drop_fragment();
            let at = self.picture.len();
            self.nal(header);
            self.fragment = Some(at);
        }
        // (without its beginning it is of no use)
        if self.fragment.is_some() {
            self.picture.extend_from_slice(data);
            if end {
                self.fragment = None;
            }
        }
    }

    fn picture_part(&mut self, b: &[u8], marker: bool, time: i64, gap: bool, out: &mut Vec<Unit>) {
        if time != self.time || self.picture.len() > LARGEST {
            self.finish(out);
            self.time = time;
        }
        if gap {
            self.drop_fragment();
        }
        match (&self.kind, b) {
            (Kind::H264, [h, rest @ ..]) => match h & 31 {
                1..=23 => self.nal(b),
                24 => self.aggregate(rest),
                28 => {
                    if let [f, data @ ..] = rest {
                        self.piece(f & 0x80 != 0, f & 0x40 != 0, &[h & 0xe0 | f & 31], data);
                    }
                }
                _ => {}
            },
            (_, [h0, h1, rest @ ..]) => match h0 >> 1 & 63 {
                48 => self.aggregate(rest),
                49 => {
                    if let [f, data @ ..] = rest {
                        self.piece(f & 0x80 != 0, f & 0x40 != 0, &[h0 & 0x81 | (f & 63) << 1, *h1], data);
                    }
                }
                0..=47 => self.nal(b),
                _ => {}
            },
            _ => {}
        }
        // (some cameras mark the packets with the parameter sets, too)
        if marker && self.slices {
            self.finish(out);
        }
    }
}

/// The parameters that stand in the configuration of the decoder.
fn configured(p: &mut CodecParameters, asc: &[u8]) -> Result<()> {
    let (_, rate, channels) = h26x::aac_parse_asc(asc)?;
    p.sample_rate = rate;
    if channels > 0 {
        p.channels = channels as u16;
    }
    p.extradata = asc.to_vec();
    Ok(())
}

fn latm(
    b: &[u8],
    (inside, gap, clock): (bool, bool, u32),
    config: &mut Option<latm::Config>,
    time: i64,
    out: &mut Vec<Unit>,
) {
    let units = match latm::units(b, inside, gap, config) {
        Ok(u) => u,
        Err(e) => return verbose!("{e}"),
    };
    let rate = config.as_ref().and_then(|c| h26x::aac_parse_asc(&c.asc).ok()).map_or(clock, |(_, rate, _)| rate);
    let samples = 1024 * clock as i64 / rate.max(1) as i64;
    for (n, data) in units.into_iter().enumerate().filter(|(_, d)| !d.is_empty()) {
        out.push(Unit { data, time: time + n as i64 * samples, duration: samples, key: true });
    }
}

fn aac(
    b: &[u8],
    (size, index, delta): (u32, u32, u32),
    samples: i64,
    part: &mut Option<(usize, Vec<u8>)>,
    time: i64,
    out: &mut Vec<Unit>,
) {
    let Some(head) = b.get(..2) else { return };
    let len = u16::from_be_bytes([head[0], head[1]]) as usize;
    let Some((heads, mut data)) = b[2..].split_at_checked(len.div_ceil(8)) else { return };
    let (mut at, mut n) = (0, 0i64);
    while size > 0 && at + (size + if n == 0 { index } else { delta }) as usize <= len {
        let bytes = bits(heads, &mut at, size);
        n += bits(heads, &mut at, if n == 0 { index } else { delta }) as i64;
        let unit = |data: Vec<u8>, n: i64| Unit { data, time: time + n * samples, duration: samples, key: true };
        if let Some((d, rest)) = data.split_at_checked(bytes) {
            *part = None;
            if !d.is_empty() {
                out.push(unit(d.to_vec(), n));
            }
            data = rest;
        } else {
            // one unit in several packets, each of which says how long the whole is
            let (want, have) = part.get_or_insert_with(|| (bytes, Vec::new()));
            have.extend_from_slice(data);
            if *want != bytes || have.len() >= bytes {
                let (want, have) = part.take().expect("just used");
                if want == bytes && have.len() == bytes {
                    out.push(unit(have, n));
                }
            }
            return;
        }
        n += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::super::sdp;
    use super::*;

    fn payload(map: &str, fmtp: &str) -> (Payload, CodecParameters) {
        let kind = if map.starts_with('H') { "video" } else { "audio" };
        let s = sdp::parse(&format!("m={kind} 0 RTP/AVP 96\na=rtpmap:96 {map}\na=fmtp:96 {fmtp}\n"));
        Payload::new(&s.media[0]).unwrap()
    }

    fn units(p: &mut Payload, packets: &[(&[u8], bool, i64, bool)]) -> Vec<Unit> {
        let mut out = Vec::new();
        packets.iter().for_each(|(b, marker, time, gap)| p.push(b, *marker, *time, *gap, &mut out));
        out
    }

    #[test]
    fn h264() {
        let (mut p, c) = payload("H264/90000", "packetization-mode=1;sprop-parameter-sets=Z0I=,aM4=");
        assert_eq!(c.extradata, [0, 0, 0, 1, 0x67, 0x42, 0, 0, 0, 1, 0x68, 0xce]);
        let got = units(
            &mut p,
            &[
                // two headers in one packet (marked, wrongly), then a picture in three pieces
                (&[24, 0, 2, 0x67, 1, 0, 2, 0x68, 2], true, 0, false),
                (&[0x7c, 0x85, 10, 11], false, 0, false),
                (&[0x7c, 0x05, 12], false, 0, false),
                (&[0x7c, 0x45, 13], true, 0, false),
                // no marker: the next time ends it
                (&[0x41, 20], false, 3000, false),
                // two slices; the second one loses its middle
                (&[0x41, 30], false, 6000, false),
                (&[0x5c, 0x81, 31], false, 6000, false),
                (&[0x5c, 0x41, 33], true, 6000, true),
                (&[0x41, 40], true, 9000, false),
            ],
        );
        let want: [(&[u8], i64, bool); 4] = [
            (&[0, 0, 0, 1, 0x67, 1, 0, 0, 0, 1, 0x68, 2, 0, 0, 0, 1, 0x65, 10, 11, 12, 13], 0, true),
            (&[0, 0, 0, 1, 0x41, 20], 3000, false),
            (&[0, 0, 0, 1, 0x41, 30], 6000, false),
            (&[0, 0, 0, 1, 0x41, 40], 9000, false),
        ];
        assert_eq!(got.iter().map(|u| (&u.data[..], u.time, u.key)).collect::<Vec<_>>(), want);
    }

    #[test]
    fn h265() {
        let (mut p, c) = payload("H265/90000", "sprop-vps=QAE=;sprop-sps=QgE=;sprop-pps=RAE=");
        assert_eq!(c.extradata, [0, 0, 0, 1, 0x40, 1, 0, 0, 0, 1, 0x42, 1, 0, 0, 0, 1, 0x44, 1]);
        let got = units(
            &mut p,
            &[
                (&[0x60, 1, 0, 3, 0x40, 1, 5, 0, 3, 0x42, 1, 6], false, 0, false),
                (&[0x62, 1, 0x93, 7], false, 0, false),
                (&[0x62, 1, 0x53, 8], true, 0, false),
                (&[2, 1, 9], true, 3000, false),
            ],
        );
        assert_eq!(got[0].data, [0, 0, 0, 1, 0x40, 1, 5, 0, 0, 0, 1, 0x42, 1, 6, 0, 0, 0, 1, 0x26, 1, 7, 8]);
        assert_eq!((got[0].key, &got[1].data[..], got[1].key), (true, &[0, 0, 0, 1, 2, 1, 9][..], false));
    }

    #[test]
    fn audio() {
        let (mut p, c) =
            payload("mpeg4-generic/44100/2", "mode=AAC-hbr;config=1210;SizeLength=13;IndexLength=3;IndexDeltaLength=3");
        assert_eq!((c.sample_rate, c.channels, &c.extradata[..]), (44100, 2, &[0x12, 0x10][..]));
        let got = units(
            &mut p,
            &[
                (&[0, 32, 0, 2 << 3, 0, 3 << 3, 1, 2, 3, 4, 5], true, 100, false),
                // one in two packets
                (&[0, 16, 0, 4 << 3, 1, 2], false, 2148, false),
                (&[0, 16, 0, 4 << 3, 3, 4], true, 2148, false),
                // the beginning is lost
                (&[0, 16, 0, 4 << 3, 3, 4], true, 3172, true),
            ],
        );
        let want: [(&[u8], i64); 3] = [(&[1, 2], 100), (&[3, 4, 5], 1124), (&[1, 2, 3, 4], 2148)];
        assert_eq!(got.iter().map(|u| (&u.data[..], u.time)).collect::<Vec<_>>(), want);

        // the same in the other packets: 1 + 3 units
        let (mut p, c) = payload("MP4A-LATM/44100/2", "cpresent=0;config=400024203FC0");
        assert_eq!((c.sample_rate, c.channels, &c.extradata[..]), (44100, 2, &[0x12, 0x10][..]));
        let got = units(
            &mut p,
            &[
                (&[2, 1, 2], true, 100, false),
                (&[5, 1, 2], false, 1124, false),
                (&[3, 4, 5], true, 1124, false),
                // its beginning is lost, then its end
                (&[3, 4, 5], true, 2148, true),
                (&[5, 1, 2], false, 3172, false),
                (&[1, 9], true, 4196, true),
                (&[1, 8], true, 5220, false),
            ],
        );
        let want: [(&[u8], i64); 4] = [(&[1, 2], 100), (&[1, 2, 3, 4, 5], 1124), (&[9], 4196), (&[8], 5220)];
        assert_eq!(got.iter().map(|u| (&u.data[..], u.time)).collect::<Vec<_>>(), want);

        let (mut p, c) = payload("opus/48000/2", "sprop-stereo=1");
        assert_eq!((c.channels, c.extradata.len()), (2, 19));
        assert_eq!(units(&mut p, &[(&[0xfc, 1, 2], true, 5, false)])[0].duration, 960);
        let (mut p, _) = payload("PCMU/8000", "");
        assert_eq!(units(&mut p, &[(&[1; 160], true, 5, false)])[0].duration, 160);
    }

    /// Whatever comes, nothing panics and nothing grows without end.
    #[test]
    fn rubbish() {
        let mut x = 1u32;
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            x
        };
        let aac = "mode=AAC-hbr;config=1210;SizeLength=13;IndexLength=3;IndexDeltaLength=3";
        for (map, fmtp) in [
            ("H264/90000", ""),
            ("H265/90000", ""),
            ("mpeg4-generic/44100/2", aac),
            ("opus/48000", ""),
            ("MP4A-LATM/44100", ""),
        ] {
            let (mut p, _) = payload(map, fmtp);
            let mut out = Vec::new();
            for i in 0..20_000 {
                let b: Vec<u8> = (0..next() % 24).map(|_| next() as u8 & next() as u8).collect();
                p.push(&b, next() & 3 == 0, i / 5, next() & 7 == 0, &mut out);
                out.clear();
            }
        }
    }
}
