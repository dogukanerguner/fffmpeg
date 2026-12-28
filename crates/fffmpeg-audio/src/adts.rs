//! AAC in ADTS framing: `aac` demuxer and `adts` muxer.
use crate::rawaudio::{probe_score, FramedDemuxer, Framing};
use fffmpeg_core::bits::BitReader;
use fffmpeg_core::h26x::{AacPce, AAC_SAMPLE_RATES};
use fffmpeg_core::{
    CodecId, CodecParameters, Demuxer, Error, Input, Metadata, Muxer, Options, Output, Packet, ProbeData, Result,
    SampleFormat, Stream,
};

/// A decoded ADTS frame header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdtsHeader {
    /// MPEG-4 audio object type (profile + 1): 2 = AAC-LC.
    pub object_type: u8,
    pub sample_rate_index: u8,
    pub sample_rate: u32,
    /// MPEG-4 channel configuration (0 = defined in-band).
    pub channel_config: u8,
    /// Whole frame in bytes, header included.
    pub frame_size: usize,
    /// 7, or 9 with CRC.
    pub header_size: usize,
    /// Number of raw data blocks (1..=4), 1024 samples each.
    pub blocks: u8,
}

impl AdtsHeader {
    /// Parse the fixed + variable header (7 bytes needed).
    pub fn parse(d: &[u8]) -> Option<AdtsHeader> {
        if d.len() < 7 || d[0] != 0xff || d[1] & 0xf6 != 0xf0 {
            return None;
        }
        let sample_rate_index = (d[2] >> 2) & 15;
        let sample_rate = *AAC_SAMPLE_RATES.get(sample_rate_index as usize)?;
        let header_size = if d[1] & 1 == 0 { 9 } else { 7 };
        let frame_size = (((d[3] & 3) as usize) << 11) | ((d[4] as usize) << 3) | (d[5] >> 5) as usize;
        if frame_size < header_size {
            return None;
        }
        Some(AdtsHeader {
            object_type: (d[2] >> 6) + 1,
            sample_rate_index,
            sample_rate,
            channel_config: ((d[2] & 1) << 2) | (d[3] >> 6),
            frame_size,
            header_size,
            blocks: (d[6] & 3) + 1,
        })
    }

    pub fn channels(&self) -> u16 {
        match self.channel_config {
            0 => 2, // signalled in-band by a program config element; the decoder knows better
            7 => 8,
            c => c as u16,
        }
    }

    /// The matching 2 byte AudioSpecificConfig.
    pub fn audio_specific_config(&self) -> Vec<u8> {
        vec![
            (self.object_type << 3) | (self.sample_rate_index >> 1),
            (self.sample_rate_index << 7) | (self.channel_config << 3),
        ]
    }
}

/// The program config element of the first frame that has one (usually the very first).
fn channel_elements(mut buf: &[u8]) -> Option<AacPce> {
    loop {
        let h = AdtsHeader::parse(buf)?;
        let frame = buf.get(..h.frame_size)?;
        if let Some(pce) = AacPce::of_frame(&frame[h.header_size..]) {
            return Some(pce);
        }
        buf = &buf[h.frame_size..];
    }
}

struct Adts;

impl Framing for Adts {
    const KEEP_TRUNCATED: bool = true;
    const EVEN_STEPS: bool = true;
    type Header = AdtsHeader;
    const HEADER_LEN: usize = 7;
    fn parse(buf: &[u8]) -> Option<AdtsHeader> {
        AdtsHeader::parse(buf)
    }
    fn frame_size(h: &AdtsHeader) -> usize {
        h.frame_size
    }
    fn samples(h: &AdtsHeader) -> u32 {
        1024 * h.blocks as u32
    }
    fn sample_rate(h: &AdtsHeader) -> u32 {
        h.sample_rate
    }
    fn compatible(a: &AdtsHeader, b: &AdtsHeader) -> bool {
        a.object_type == b.object_type
            && a.sample_rate_index == b.sample_rate_index
            && a.channel_config == b.channel_config
    }
    fn payload_offset(h: &AdtsHeader) -> usize {
        h.header_size
    }
    fn params(h: &AdtsHeader, buf: &[u8]) -> CodecParameters {
        let mut p = CodecParameters::audio(CodecId::Aac, h.sample_rate, h.channels(), SampleFormat::F32);
        p.extradata = h.audio_specific_config();
        if let Some(pce) = channel_elements(buf).filter(|_| h.channel_config == 0) {
            p.extradata = pce.config(h.object_type, h.sample_rate_index);
            (p.channels, p.channel_mask) = (pce.channels as u16, pce.mask);
        }
        p.profile = Some(h.object_type as i32 - 1);
        p.frame_size = 1024;
        p
    }
}

/// Content probe.
pub fn probe(p: &ProbeData) -> u32 {
    probe_score::<Adts>(p.buf, |_| true)
}

/// Demuxer factory: packets are raw AAC frames, the AudioSpecificConfig is in `extradata`.
pub fn open(input: Input, _opts: &Options) -> Result<Box<dyn Demuxer>> {
    Ok(Box::new(FramedDemuxer::<Adts>::open(input)?))
}

/// What the muxer needs from an AudioSpecificConfig.
fn parse_asc(asc: &[u8]) -> Result<(u8, u8, u8)> {
    let bad = |_| Error::invalid("adts muxer: truncated AudioSpecificConfig");
    let mut r = BitReader::new(asc);
    let read_aot = |r: &mut BitReader| -> Result<u32> {
        let a = r.read(5).map_err(bad)?;
        Ok(if a == 31 { 32 + r.read(6).map_err(bad)? } else { a })
    };
    let read_rate_index =
        |r: &mut BitReader| -> Result<u8> {
            let i = r.read(4).map_err(bad)?;
            if i != 15 {
                return Ok(i as u8);
            }
            let rate = r.read(24).map_err(bad)?;
            AAC_SAMPLE_RATES.iter().position(|&x| x == rate).map(|i| i as u8).ok_or_else(|| {
                Error::unsupported(format!("adts muxer: sample rate {rate} cannot be signalled in ADTS"))
            })
        };
    let mut aot = read_aot(&mut r)?;
    let index = read_rate_index(&mut r)?;
    let channels = r.read(4).map_err(bad)? as u8;
    if aot == 5 || aot == 29 {
        // Explicit SBR / PS signalling: ADTS carries the core codec, the extension is implicit.
        read_rate_index(&mut r)?;
        aot = read_aot(&mut r)?;
    }
    if !(1..=4).contains(&aot) {
        return Err(Error::unsupported(format!("adts muxer: audio object type {aot} cannot be stored in ADTS")));
    }
    if index as usize >= AAC_SAMPLE_RATES.len() {
        return Err(Error::invalid("adts muxer: invalid sample rate index"));
    }
    if channels > 7 || channels == 0 && AacPce::of_config(asc).is_none() {
        return Err(Error::unsupported(format!(
            "adts muxer: channel configuration {channels} cannot be stored in ADTS"
        )));
    }
    Ok((aot as u8, index, channels))
}

pub struct AdtsMuxer {
    out: Output,
    /// (object type, sample rate index, channel configuration)
    config: Option<(u8, u8, u8)>,
    /// Packets already carry ADTS headers (stream without extradata).
    header_written: bool,
    /// The channels of configuration 0, for the first frame.
    pce: Option<AacPce>,
}

/// `adts` muxer factory.
pub fn create(out: Output, _opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(AdtsMuxer { out, config: None, header_written: false, pce: None }))
}

impl Muxer for AdtsMuxer {
    fn write_header(&mut self, streams: &[Stream], _metadata: &Metadata) -> Result<()> {
        if streams.len() != 1 || streams[0].params.codec_id != CodecId::Aac {
            return Err(Error::arg("the adts muxer takes exactly one AAC stream"));
        }
        let p = &streams[0].params;
        if !p.extradata.is_empty() {
            self.config = Some(parse_asc(&p.extradata)?);
            self.pce = AacPce::of_config(&p.extradata);
        } else if let Some(index) = AAC_SAMPLE_RATES.iter().position(|&r| r == p.sample_rate) {
            // No AudioSpecificConfig: assume AAC-LC unless the packets turn out to be ADTS already.
            let channels = match p.channels {
                8 => 7,
                c @ 1..=6 => c as u8,
                _ => 2,
            };
            self.config = Some((2, index as u8, channels));
        }
        self.header_written = true;
        Ok(())
    }

    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        if !self.header_written {
            return Err(Error::arg("adts muxer: write_header was not called"));
        }
        let d = &packet.data;
        if d.is_empty() {
            return Ok(());
        }
        // (no raw frame begins like a header: that would be its end)
        if AdtsHeader::parse(d).is_some_and(|h| h.frame_size == d.len()) {
            return self.out.write(d);
        }
        let Some((aot, index, channels)) = self.config else {
            return Err(Error::arg("adts muxer: the AAC stream has no AudioSpecificConfig"));
        };
        // (a frame may bring them itself)
        let pce = self.pce.take().filter(|_| AacPce::of_frame(d).is_none()).map_or(Vec::new(), |p| p.frame_start());
        let len = d.len() + pce.len() + 7;
        if len >= 1 << 13 {
            return Err(Error::invalid("adts muxer: AAC frame is too large for ADTS"));
        }
        let header = [
            0xff,
            0xf1,
            ((aot - 1) << 6) | (index << 2) | (channels >> 2),
            ((channels & 3) << 6) | (len >> 11) as u8,
            (len >> 3) as u8,
            (((len & 7) as u8) << 5) | 0x1f,
            0xfc,
        ];
        self.out.write(&header)?;
        self.out.write(&pce)?;
        self.out.write(d)
    }

    fn write_trailer(&mut self) -> Result<()> {
        self.out.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::testutil::{ffmpeg, ffprobe, have, TempDir};
    use fffmpeg_core::Rational;

    fn read_all(d: &mut dyn Demuxer) -> Vec<Packet> {
        let mut v = Vec::new();
        loop {
            match d.read_packet() {
                Ok(p) => v.push(p),
                Err(e) => {
                    assert!(e.is_eof(), "{e}");
                    return v;
                }
            }
        }
    }

    fn payload(i: usize) -> Vec<u8> {
        (0..100 + (i * 37) % 300).map(|j| ((i * 131 + j * 7) % 251) as u8).collect()
    }

    #[test]
    fn roundtrip_and_seek() {
        let dir = TempDir::new("adts-rt");
        let path = dir.path("rt.aac");
        let mut params = CodecParameters::audio(CodecId::Aac, 48000, 2, SampleFormat::F32);
        params.extradata = vec![0x11, 0x90]; // AAC-LC, 48 kHz, stereo
        let st = Stream::new(0, params, Rational::new(1, 48000));
        let mut m = create(Output::create(&path).unwrap(), &Options::new()).unwrap();
        m.write_header(&[st], &Metadata::new()).unwrap();
        let frames: Vec<Vec<u8>> = (0..300).map(payload).collect();
        for f in &frames {
            m.write_packet(&Packet::new(0, f.clone())).unwrap();
        }
        m.write_trailer().unwrap();
        let raw = std::fs::read(&path).unwrap();
        assert_eq!(probe(&ProbeData { buf: &raw[..raw.len().min(65536)], filename: "x.aac" }), 90);
        let mut d = open(Input::open(&path).unwrap(), &Options::new()).unwrap();
        let s = d.streams()[0].clone();
        assert_eq!(s.params.extradata, vec![0x11, 0x90]);
        assert_eq!((s.params.sample_rate, s.params.channels), (48000, 2));
        let dur = s.duration.unwrap() as f64 / 48000.0;
        assert!((dur - 6.4).abs() < 0.7, "estimated duration {dur}");
        let got = read_all(d.as_mut());
        assert_eq!(got.len(), frames.len());
        for (i, (p, f)) in got.iter().zip(&frames).enumerate() {
            assert_eq!(&p.data, f);
            assert_eq!(p.pts, Some(i as i64 * 1024));
            assert_eq!(p.duration, 1024);
        }
        for frame in [200usize, 5, 299, 0, 77, 5000] {
            d.seek((frame as i64 * 1024 + 100) * 1_000_000 / 48000).unwrap();
            let p = d.read_packet().unwrap();
            let want = frame.min(299);
            assert_eq!(p.pts, Some(want as i64 * 1024), "seek to frame {frame}");
            assert_eq!(p.data, frames[want]);
        }
        // Damage in the middle only costs the frames it touches.
        let mut bad = raw.clone();
        let mid = bad.len() / 2;
        for b in &mut bad[mid..mid + 50] {
            *b = 0xff;
        }
        let mut d = open(Input::from_memory(bad, "bad.aac"), &Options::new()).unwrap();
        let n = read_all(d.as_mut()).len();
        assert!((296..=300).contains(&n), "{n} frames survived");
    }

    #[test]
    fn asc_variants() {
        assert_eq!(parse_asc(&[0x12, 0x10]).unwrap(), (2, 4, 2));
        // HE-AAC with explicit signalling: AOT 5, 24 kHz core, stereo, 48 kHz extension, AOT 2
        assert_eq!(parse_asc(&[0x2b, 0x11, 0x88, 0x00]).unwrap(), (2, 6, 2));
        assert!(parse_asc(&[0x12]).is_err());
        assert!(parse_asc(&[0x12, 0x00]).is_err()); // channel configuration 0 without its elements
        assert!(parse_asc(&[0xb8, 0x90]).is_err()); // AOT 23 is not allowed in ADTS
    }

    #[test]
    fn ffmpeg_interop() {
        if !have("ffmpeg") || !have("ffprobe") {
            eprintln!("ffmpeg not found: skipping");
            return;
        }
        let dir = TempDir::new("adts-ff");
        for (name, args) in [
            ("lc.aac", vec!["-ac", "2", "-ar", "44100"]),
            ("mono.aac", vec!["-ac", "1", "-ar", "22050"]),
            ("51.aac", vec!["-ac", "6", "-ar", "48000"]),
        ] {
            let path = dir.path(name);
            let mut a = vec!["-f", "lavfi", "-i", "sine=frequency=700:duration=3", "-c:a", "aac", "-b:a", "96k"];
            a.extend_from_slice(&args);
            a.push(&path);
            ffmpeg(&a);
            let mut d = open(Input::open(&path).unwrap(), &Options::new()).unwrap();
            let st = d.streams()[0].clone();
            let probe_out =
                ffprobe(&["-show_entries", "stream=sample_rate,channels:packet=size", "-of", "default=nw=1", &path]);
            assert!(probe_out.contains(&format!("sample_rate={}", st.params.sample_rate)), "{name}");
            assert!(probe_out.contains(&format!("channels={}", st.params.channels)), "{name}");
            let ours = read_all(d.as_mut());
            // ffmpeg reports ADTS packets with their 7 byte headers.
            let theirs: Vec<usize> =
                probe_out.lines().filter_map(|l| l.strip_prefix("size=").and_then(|s| s.parse().ok())).collect();
            let sizes: Vec<usize> = ours.iter().map(|p| p.data.len() + 7).collect();
            assert_eq!(sizes, theirs, "{name}");
            // Remux: byte-identical to the original elementary stream.
            let remux = dir.path(&format!("re-{name}"));
            let mut m = create(Output::create(&remux).unwrap(), &Options::new()).unwrap();
            m.write_header(&[st], &Metadata::new()).unwrap();
            for p in &ours {
                m.write_packet(p).unwrap();
            }
            m.write_trailer().unwrap();
            assert!(std::fs::read(&remux).unwrap() == std::fs::read(&path).unwrap(), "{name}: remux differs");
        }
    }
}
