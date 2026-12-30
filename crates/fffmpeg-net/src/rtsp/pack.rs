//! From the packets of a codec to RTP payloads, the other way round of `payload.rs`: H.264
//! (RFC 6184), H.265 (RFC 7798), AAC (RFC 3640, or RFC 6416 as LATM), Opus (RFC 7587) and G.711 (RFC 3551).
use super::send::Flags;
use fffmpeg_core::{h26x, CodecId, CodecParameters, Error, MediaType, Packet, Result};

const HEADER: usize = 12;

enum Kind {
    H264 { single: bool },
    Hevc,
    Aac,
    Latm,
    Opus,
    Bytes { channels: usize },
}

pub struct Packer {
    kind: Kind,
    /// Bytes of the length in front of a NAL unit; 0: start codes.
    prefix: usize,
    /// The parameter sets that are not in the stream.
    sets: Vec<Vec<u8>>,
    pub payload_type: u8,
    pub clock: u32,
    /// The lines of the description, from `m=` on, without port and address.
    attributes: Vec<String>,
    video: bool,
    /// Largest payload.
    size: usize,
}

/// A payload, its marker, and how many units of the clock it is after the packet's time.
pub type Part<'a> = (&'a [u8], bool, i64);

fn hex(b: &[u8]) -> String {
    b.iter().map(|b| format!("{b:02X}")).collect()
}

/// The parameter sets of an hvcC record (ISO/IEC 14496-15, 8.3.3).
fn hvcc_sets(b: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let Some((&arrays, mut rest)) = b.get(22..).and_then(|b| b.split_first()) else { return out };
    for _ in 0..arrays {
        let [_, h, l, tail @ ..] = rest else { return out };
        rest = tail;
        for _ in 0..u16::from_be_bytes([*h, *l]) {
            let [h, l, tail @ ..] = rest else { return out };
            let Some((nal, tail)) = tail.split_at_checked(u16::from_be_bytes([*h, *l]) as usize) else { return out };
            out.push(nal.to_vec());
            rest = tail;
        }
    }
    out
}

/// Without the ADTS header, if there is one.
fn raw_aac(b: &[u8]) -> &[u8] {
    match b {
        [0xff, second, ..] if second & 0xf6 == 0xf0 => b.get(if second & 1 == 0 { 9 } else { 7 }..).unwrap_or(&[]),
        _ => b,
    }
}

impl Packer {
    /// `number`: the payload type for formats that have no fixed one, or for all if `forced`.
    /// `packet`: largest RTP packet. Of the flags `mode0` (no NAL units in pieces or together)
    /// and `latm` (for AAC) count.
    pub fn new(p: &CodecParameters, number: u8, forced: bool, packet: usize, flags: Flags) -> Result<Packer> {
        let single = flags.mode0;
        let mut o = Packer {
            kind: Kind::Opus,
            prefix: 0,
            sets: Vec::new(),
            payload_type: number,
            clock: 90_000,
            attributes: Vec::new(),
            video: p.media_type == MediaType::Video,
            size: packet.clamp(HEADER + 64, 65_000) - HEADER,
        };
        let mp4 = h26x::is_mp4_extradata(&p.extradata);
        let (map, format);
        match p.codec_id {
            CodecId::H264 => {
                o.kind = Kind::H264 { single };
                if mp4 {
                    let c = h26x::AvcConfig::parse(&p.extradata)?;
                    o.prefix = (p.extradata[4] & 3) as usize + 1;
                    o.sets = c.sps.into_iter().chain(c.pps).collect();
                } else {
                    let nals = h26x::annexb_nals(&p.extradata).into_iter();
                    o.sets =
                        nals.filter(|n| matches!(n.first().map(|h| h & 31), Some(7 | 8))).map(<[u8]>::to_vec).collect();
                }
                map = "H264/90000".to_string();
                let mut f = format!("packetization-mode={}", !single as u8);
                if !o.sets.is_empty() {
                    let sets: Vec<String> = o.sets.iter().map(|s| crate::base64(s)).collect();
                    f += &format!("; sprop-parameter-sets={}", sets.join(","));
                    if let Some([_, a, b, c, ..]) = o.sets.first().map(|s| &s[..]) {
                        f += &format!("; profile-level-id={a:02X}{b:02X}{c:02X}");
                    }
                }
                format = f;
            }
            CodecId::Hevc => {
                o.kind = Kind::Hevc;
                let is_set = |n: &[u8]| n.first().is_some_and(|h| (32..=34).contains(&(h >> 1 & 63)));
                if mp4 {
                    o.prefix = p.extradata.get(21).map_or(3, |b| b & 3) as usize + 1;
                    o.sets = hvcc_sets(&p.extradata);
                } else {
                    o.sets = h26x::annexb_nals(&p.extradata).into_iter().map(<[u8]>::to_vec).collect();
                }
                o.sets.retain(|n| is_set(n));
                map = "H265/90000".to_string();
                let of = |kind: u8| {
                    let all = o.sets.iter().filter(|s| s[0] >> 1 & 63 == kind).map(|s| crate::base64(s));
                    all.collect::<Vec<_>>().join(",")
                };
                format = match o.sets.is_empty() {
                    true => String::new(),
                    false => format!("sprop-vps={}; sprop-sps={}; sprop-pps={}", of(32), of(33), of(34)),
                };
            }
            CodecId::Aac => {
                let config = match p.extradata.is_empty() {
                    true => h26x::aac_make_asc(2, p.sample_rate, p.channels as u8),
                    false => p.extradata.clone(),
                };
                h26x::aac_parse_asc(&config)?;
                o.kind = if flags.latm { Kind::Latm } else { Kind::Aac };
                o.clock = p.sample_rate;
                if flags.latm {
                    // (the levels of the AAC profile, ISO/IEC 14496-3, 1.5.2.4)
                    let level = match (p.channels, p.sample_rate) {
                        (0..=2, 0..=24_000) => 40,
                        (0..=2, 0..=48_000) => 41,
                        (_, 0..=48_000) => 42,
                        _ => 43,
                    };
                    let config = hex(&super::latm::Config::write(&config)?);
                    (map, format) = (
                        format!("MP4A-LATM/{}/{}", p.sample_rate, p.channels),
                        format!("profile-level-id={level};object=2;cpresent=0;config={config}"),
                    );
                } else {
                    map = format!("MPEG4-GENERIC/{}/{}", p.sample_rate, p.channels);
                    format = format!(
                        "profile-level-id=1;mode=AAC-hbr;sizelength=13;indexlength=3;indexdeltalength=3; config={}",
                        hex(&config)
                    );
                }
            }
            CodecId::Opus => {
                if p.channels > 2 {
                    return Err(Error::Unsupported(format!(
                        "RTP takes Opus with one or two channels, not {}",
                        p.channels
                    )));
                }
                o.clock = 48_000;
                map = "opus/48000/2".to_string();
                format = format!("sprop-stereo={}", (p.channels == 2) as u8);
            }
            CodecId::PcmMulaw | CodecId::PcmAlaw => {
                let (name, fixed) = if p.codec_id == CodecId::PcmMulaw { ("PCMU", 0) } else { ("PCMA", 8) };
                o.kind = Kind::Bytes { channels: p.channels.max(1) as usize };
                o.clock = p.sample_rate;
                let usual = (p.sample_rate, p.channels) == (8000, 1);
                if usual && !forced {
                    o.payload_type = fixed;
                }
                map = if usual && !forced { String::new() } else { format!("{name}/{}/{}", p.sample_rate, p.channels) };
                format = String::new();
            }
            other => return Err(Error::Unsupported(format!("Unsupported codec {}", other.name()))),
        }
        if o.clock == 0 {
            return Err(Error::invalid("a stream without a sample rate"));
        }
        if p.bit_rate > 0 {
            o.attributes.push(format!("b=AS:{}", p.bit_rate / 1000));
        }
        if o.video && p.frame_rate.is_valid() && p.frame_rate.num > 0 {
            let rate = p.frame_rate.num as f64 / p.frame_rate.den as f64;
            o.attributes.push(format!("a=framerate:{}", (rate * 1000.0).round() / 1000.0));
        }
        if !map.is_empty() {
            o.attributes.push(format!("a=rtpmap:{} {map}", o.payload_type));
        }
        if !format.is_empty() {
            o.attributes.push(format!("a=fmtp:{} {format}", o.payload_type));
        }
        Ok(o)
    }

    /// `profile-level-id` of H.264, if the parameter sets are known.
    pub fn profile(&self) -> Option<[u8; 3]> {
        self.sets.iter().find(|s| self.is_set(s)).and_then(|s| s.get(1..)?.first_chunk().copied())
    }

    /// This stream in a session description (RFC 8866).
    pub fn describe(&self, port: u16, more: &str) -> String {
        let kind = if self.video { "video" } else { "audio" };
        let mut s = format!("m={kind} {port} RTP/AVP {}\r\n", self.payload_type);
        for a in &self.attributes {
            s += &format!("{a}\r\n");
        }
        s + more
    }

    /// The NAL units of a picture.
    fn nals<'a>(&self, p: &'a Packet) -> Result<Vec<&'a [u8]>> {
        Ok(match self.prefix {
            // (some sources have start codes although the headers say otherwise)
            0 => h26x::annexb_nals(&p.data),
            n => match h26x::length_prefixed_nals(&p.data, n) {
                Err(_) if h26x::is_annexb(&p.data) => h26x::annexb_nals(&p.data),
                r => r?,
            },
        })
    }

    /// Whether no other picture is made from this one (H.264: `nal_ref_idc` is 0).
    pub fn is_free(&self, p: &Packet) -> bool {
        let Kind::H264 { .. } = self.kind else { return false };
        let slices = |n: &&[u8]| n.first().is_some_and(|h| matches!(h & 31, 1..=5));
        self.nals(p).is_ok_and(|all| {
            let mut all = all.into_iter().filter(slices).peekable();
            all.peek().is_some() && all.all(|n| n[0] >> 5 & 3 == 0)
        })
    }

    /// Cut a packet into payloads.
    pub fn pack(&self, p: &Packet, send: &mut dyn FnMut(Part) -> Result<()>) -> Result<()> {
        let size = self.size;
        match &self.kind {
            Kind::H264 { .. } | Kind::Hevc => {
                let mut nals: Vec<&[u8]> =
                    self.nals(p)?.into_iter().filter(|n| n.len() > self.nal_header() - 1).collect();
                // Whoever joins later has only what is in the stream.
                if p.key && !nals.iter().any(|n| self.is_set(n)) {
                    let at = nals.iter().position(|n| !self.is_delimiter(n)).unwrap_or(0);
                    nals.splice(at..at, self.sets.iter().map(|s| &s[..]));
                }
                self.picture(&nals, send)
            }
            Kind::Aac => {
                let data = raw_aac(&p.data);
                if data.len() >= 1 << 13 {
                    return Err(Error::invalid(format!("an AAC packet of {} bytes is too large for RTP", data.len())));
                }
                let head = [0, 16, (data.len() >> 5) as u8, (data.len() << 3) as u8];
                let mut chunks = data.chunks(size - 4).peekable();
                while let Some(c) = chunks.next() {
                    send((&[&head, c].concat(), chunks.peek().is_none(), 0))?;
                }
                Ok(())
            }
            Kind::Latm => {
                let data = raw_aac(&p.data);
                let whole = [&super::latm::length(data.len()), data].concat();
                let mut chunks = whole.chunks(size).peekable();
                while let Some(c) = chunks.next() {
                    send((c, chunks.peek().is_none(), 0))?;
                }
                Ok(())
            }
            Kind::Opus => match p.data.len() {
                0 => Ok(()),
                n if n > size => Err(Error::invalid(format!("an Opus packet of {n} bytes does not fit into pkt_size"))),
                _ => send((&p.data, false, 0)),
            },
            Kind::Bytes { channels } => {
                let whole = size / channels * channels;
                for (i, c) in p.data.chunks(whole).enumerate() {
                    send((c, false, (i * whole / channels) as i64))?;
                }
                Ok(())
            }
        }
    }

    fn nal_header(&self) -> usize {
        if matches!(self.kind, Kind::Hevc) {
            2
        } else {
            1
        }
    }

    fn is_set(&self, nal: &[u8]) -> bool {
        match self.kind {
            Kind::Hevc => nal[0] >> 1 & 63 == 33,
            _ => nal[0] & 31 == 7,
        }
    }

    fn is_delimiter(&self, nal: &[u8]) -> bool {
        match self.kind {
            Kind::Hevc => nal[0] >> 1 & 63 == 35,
            _ => nal[0] & 31 == 9,
        }
    }

    fn picture(&self, nals: &[&[u8]], send: &mut dyn FnMut(Part) -> Result<()>) -> Result<()> {
        let (size, head) = (self.size, self.nal_header());
        let single = matches!(self.kind, Kind::H264 { single: true });
        let mut i = 0;
        while i < nals.len() {
            let n = nals[i];
            // As many as fit together.
            let (mut count, mut bytes) = (0, head);
            while !single && i + count < nals.len() && bytes + 2 + nals[i + count].len() <= size {
                bytes += 2 + nals[i + count].len();
                count += 1;
            }
            let last = i + count.max(1) == nals.len();
            if count > 1 {
                let group = &nals[i..i + count];
                let mut b = Vec::with_capacity(bytes);
                match self.kind {
                    Kind::Hevc => {
                        // the lowest layer and temporal id of all
                        let layer = group.iter().map(|n| (n[0] & 1) << 5 | n[1] >> 3).min().unwrap_or(0);
                        let tid = group.iter().map(|n| n[1] & 7).min().unwrap_or(1);
                        b.extend_from_slice(&[48 << 1 | layer >> 5, layer << 3 | tid]);
                    }
                    _ => b.push(24 | group.iter().map(|n| n[0] & 0x60).max().unwrap_or(0)),
                }
                for n in group {
                    b.extend_from_slice(&(n.len() as u16).to_be_bytes());
                    b.extend_from_slice(n);
                }
                send((&b, last, 0))?;
                i += count;
                continue;
            }
            i += 1;
            if n.len() <= size {
                send((n, last, 0))?;
                continue;
            }
            if single {
                return Err(Error::invalid(format!(
                    "a NAL unit of {} bytes does not fit into a packet, and h264_mode0 does not allow to cut it",
                    n.len()
                )));
            }
            let (front, kind) = match self.kind {
                Kind::Hevc => (vec![n[0] & 0x81 | 49 << 1, n[1]], n[0] >> 1 & 63),
                _ => (vec![n[0] & 0xe0 | 28], n[0] & 31),
            };
            let mut chunks = n[head..].chunks(size - head - 1).peekable();
            let mut start = 0x80;
            while let Some(c) = chunks.next() {
                let end = chunks.peek().is_none();
                let b = [&front[..], &[start | (end as u8) << 6 | kind], c].concat();
                send((&b, last && end, 0))?;
                start = 0;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::payload::{Payload, Unit};
    use super::super::sdp;
    use super::*;

    /// Through the packets and back.
    fn round(
        p: &CodecParameters,
        packets: &[(Vec<u8>, bool)],
        size: usize,
    ) -> (Vec<Unit>, CodecParameters, Vec<usize>) {
        round_as(p, packets, size, Flags::default())
    }

    fn round_as(
        p: &CodecParameters,
        packets: &[(Vec<u8>, bool)],
        size: usize,
        flags: Flags,
    ) -> (Vec<Unit>, CodecParameters, Vec<usize>) {
        let packer = Packer::new(p, 96, false, size, flags).unwrap();
        let s = sdp::parse(&packer.describe(0, ""));
        let (mut back, params) = Payload::new(&s.media[0]).unwrap();
        let (mut out, mut sizes) = (Vec::new(), Vec::new());
        for (i, (data, key)) in packets.iter().enumerate() {
            let p = Packet { data: data.clone(), key: *key, ..Default::default() };
            let mut send = |(b, marker, off): Part| {
                sizes.push(b.len());
                back.push(b, marker, i as i64 * 3000 + off, false, &mut out);
                Ok(())
            };
            packer.pack(&p, &mut send).unwrap();
        }
        (out, params, sizes)
    }

    fn annexb(nals: &[&[u8]]) -> Vec<u8> {
        nals.iter().flat_map(|n| [&[0, 0, 0, 1], *n].concat()).collect()
    }

    #[test]
    fn pictures() {
        let (sps, pps) = (&[0x67, 0x64, 0, 0x1f, 9][..], &[0x68, 1, 2][..]);
        let (idr, p1) = ([&[0x65][..], &[7; 5000]].concat(), [&[0x41][..], &[8; 300]].concat());
        let mut c = CodecParameters::new(CodecId::H264);
        c.extradata = annexb(&[sps, pps]);
        // with the headers added, in pieces, and two slices in one packet
        let sent = [(annexb(&[&[9, 0x10], &idr]), true), (annexb(&[&p1, &p1]), false), (annexb(&[&p1]), false)];
        let (got, params, sizes) = round(&c, &sent, 1472);
        assert_eq!(params.extradata, c.extradata);
        assert_eq!(got[0].data, annexb(&[&[9, 0x10], sps, pps, &idr]));
        assert_eq!((got[0].key, &got[1].data, &got[2].data), (true, &sent[1].0, &sent[2].0));
        assert!(sizes.iter().all(|s| *s <= 1460) && sizes.len() == 7, "{sizes:?}");
        // the same from MP4
        let nals: Vec<Vec<u8>> = vec![sps.to_vec(), pps.to_vec()];
        c.extradata = h26x::AvcConfig::from_annexb(&annexb(&[sps, pps])).unwrap().to_avcc();
        let (got, params, _) = round(&c, &[(h26x::annexb_to_length_prefixed(&annexb(&[&idr])), true)], 1472);
        assert_eq!(params.extradata, annexb(&[&nals[0], &nals[1]]));
        assert_eq!(got[0].data, annexb(&[sps, pps, &idr]));

        let sets: [&[u8]; 3] = [&[0x40, 1, 5], &[0x42, 1, 6], &[0x44, 1, 7]];
        let mut c = CodecParameters::new(CodecId::Hevc);
        c.extradata = annexb(&sets);
        let idr = [&[0x26, 1][..], &[9; 4000]].concat();
        let (got, params, sizes) = round(&c, &[(annexb(&[&idr]), true), (annexb(&[&[2, 1, 3]]), false)], 1472);
        assert_eq!(params.extradata, c.extradata);
        assert_eq!(got[0].data, annexb(&[sets[0], sets[1], sets[2], &idr]));
        assert_eq!((&got[1].data[..], sizes.len()), (&annexb(&[&[2, 1, 3]])[..], 5));
        let mut hvcc = vec![1; 23];
        (hvcc[21], hvcc[22]) = (3, 3);
        for (i, s) in sets.iter().enumerate() {
            hvcc.extend_from_slice(&[32 + i as u8, 0, 1, 0, 3]);
            hvcc.extend_from_slice(s);
        }
        assert_eq!(hvcc_sets(&hvcc), sets);
        for n in 0..hvcc.len() {
            hvcc_sets(&hvcc[..n]);
        }
    }

    #[test]
    fn sound() {
        let mut c = CodecParameters::new(CodecId::Aac);
        (c.sample_rate, c.channels) = (44_100, 2);
        let adts = [&[0xff, 0xf1, 0, 0, 0, 0, 0][..], &[3; 100]].concat();
        let (got, params, sizes) = round(&c, &[(vec![1; 200], true), (vec![2; 3000], true), (adts, true)], 1472);
        assert_eq!((&params.extradata[..], params.sample_rate, params.channels), (&[0x12, 0x10][..], 44_100, 2));
        assert_eq!(
            got.iter().map(|u| (u.data.len(), u.time)).collect::<Vec<_>>(),
            [(200, 0), (3000, 3000), (100, 6000)]
        );
        assert_eq!(sizes.len(), 5);
        let latm = Flags { latm: true, ..Default::default() };
        let (got, params, sizes) = round_as(&c, &[(vec![1; 255], true), (vec![2; 3000], true)], 1472, latm);
        assert_eq!((&params.extradata[..], params.sample_rate, params.channels), (&[0x12, 0x10][..], 44_100, 2));
        let got: Vec<_> = got.iter().map(|u| (u.data.len(), u.data[0], u.time)).collect();
        assert_eq!((got, &sizes[..2]), (vec![(255, 1, 0), (3000, 2, 3000)], &[257, 1460][..]));

        let mut c = CodecParameters::new(CodecId::Opus);
        c.channels = 1;
        let (got, params, _) = round(&c, &[(vec![0xfc, 1], true)], 1472);
        assert_eq!((got[0].data.len(), params.channels), (2, 1));
        c.channels = 6;
        assert!(Packer::new(&c, 96, false, 1472, Flags::default()).is_err());

        let mut c = CodecParameters::new(CodecId::PcmAlaw);
        (c.sample_rate, c.channels) = (8000, 1);
        let p = Packer::new(&c, 96, false, 1472, Flags::default()).unwrap();
        assert_eq!(p.describe(5, ""), "m=audio 5 RTP/AVP 8\r\n");
        (c.sample_rate, c.channels) = (16_000, 2);
        let (got, params, _) = round(&c, &[(vec![5; 4000], true)], 1472);
        assert_eq!((params.sample_rate, params.channels), (16_000, 2));
        assert_eq!(
            got.iter().map(|u| (u.data.len(), u.time)).collect::<Vec<_>>(),
            [(1460, 0), (1460, 730), (1080, 1460)]
        );
        assert!(Packer::new(&CodecParameters::new(CodecId::Vp8), 96, false, 1472, Flags::default()).is_err());
    }
}
