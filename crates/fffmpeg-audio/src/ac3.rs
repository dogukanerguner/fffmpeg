//! Raw AC-3 and E-AC-3 elementary streams (ATSC A/52): demuxers and muxers for stream copy.
use crate::rawaudio::{probe_score, FramedDemuxer, Framing};
use fffmpeg_core::{
    CodecId, CodecParameters, Demuxer, Error, Input, Metadata, Muxer, Options, Output, Packet, ProbeData, Result,
    SampleFormat, Stream,
};

/// A decoded AC-3 / E-AC-3 syncframe header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ac3Header {
    pub eac3: bool,
    pub sample_rate: u32,
    /// Full bandwidth channels plus LFE.
    pub channels: u16,
    /// Whole syncframe in bytes.
    pub frame_size: usize,
    /// Samples per channel in this frame.
    pub samples: u32,
    /// Bits per second.
    pub bit_rate: u32,
    /// E-AC-3 dependent substream (extends the preceding independent frame).
    pub dependent: bool,
}

const AC3_BITRATES: [u16; 19] =
    [32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 448, 512, 576, 640];
const AC3_CHANNELS: [u16; 8] = [2, 1, 2, 3, 3, 4, 4, 5];

impl Ac3Header {
    /// Parse a syncframe header (8 bytes needed).
    pub fn parse(d: &[u8]) -> Option<Ac3Header> {
        if d.len() < 8 || d[0] != 0x0b || d[1] != 0x77 {
            return None;
        }
        let bsid = d[5] >> 3;
        if bsid <= 10 {
            let fscod = d[4] >> 6;
            let frmsizecod = (d[4] & 0x3f) as usize;
            if fscod == 3 || frmsizecod >= 38 {
                return None;
            }
            let kbps = AC3_BITRATES[frmsizecod >> 1] as usize;
            let words = match fscod {
                0 => 2 * kbps,
                1 => kbps * 320 / 147 + (frmsizecod & 1),
                _ => 3 * kbps,
            };
            // bsid 9 and 10 halve / quarter the sample rate.
            let shift = bsid.saturating_sub(8) as u32;
            let acmod = d[6] >> 5;
            // Skip the mix level fields that sit between acmod and lfeon.
            let mut bit = 3;
            if acmod & 1 != 0 && acmod != 1 {
                bit += 2;
            }
            if acmod & 4 != 0 {
                bit += 2;
            }
            if acmod == 2 {
                bit += 2;
            }
            let word = u16::from_be_bytes([d[6], d[7]]);
            let lfe = (word >> (15 - bit)) & 1;
            Some(Ac3Header {
                eac3: false,
                sample_rate: [48000u32, 44100, 32000][fscod as usize] >> shift,
                channels: AC3_CHANNELS[acmod as usize] + lfe,
                frame_size: words * 2,
                samples: 1536,
                bit_rate: (kbps as u32 * 1000) >> shift,
                dependent: false,
            })
        } else if bsid <= 16 {
            let strmtyp = d[2] >> 6;
            if strmtyp == 3 {
                return None;
            }
            let frame_size = ((((d[2] & 7) as usize) << 8) | d[3] as usize) * 2 + 2;
            let fscod = d[4] >> 6;
            let code2 = (d[4] >> 4) & 3;
            let (sample_rate, blocks) = if fscod == 3 {
                if code2 == 3 {
                    return None;
                }
                ([24000u32, 22050, 16000][code2 as usize], 6u32)
            } else {
                ([48000u32, 44100, 32000][fscod as usize], [1u32, 2, 3, 6][code2 as usize])
            };
            let acmod = (d[4] >> 1) & 7;
            let lfe = (d[4] & 1) as u16;
            let samples = 256 * blocks;
            Some(Ac3Header {
                eac3: true,
                sample_rate,
                channels: AC3_CHANNELS[acmod as usize] + lfe,
                frame_size,
                samples,
                bit_rate: (frame_size as u64 * 8 * sample_rate as u64 / samples as u64) as u32,
                dependent: strmtyp == 1,
            })
        } else {
            None
        }
    }
}

struct Ac3;

impl Framing for Ac3 {
    type Header = Ac3Header;
    const HEADER_LEN: usize = 8;
    fn parse(buf: &[u8]) -> Option<Ac3Header> {
        Ac3Header::parse(buf).filter(|h| h.frame_size >= 8)
    }
    fn frame_size(h: &Ac3Header) -> usize {
        h.frame_size
    }
    fn samples(h: &Ac3Header) -> u32 {
        if h.dependent {
            0
        } else {
            h.samples
        }
    }
    fn sample_rate(h: &Ac3Header) -> u32 {
        h.sample_rate
    }
    fn compatible(a: &Ac3Header, b: &Ac3Header) -> bool {
        // dependent E-AC-3 frames also extend an AC-3 core (7.1 on Blu-ray)
        a.sample_rate == b.sample_rate && (a.eac3 == b.eac3 || a.dependent || b.dependent)
    }
    fn continues_packet(h: &Ac3Header) -> bool {
        h.dependent
    }
    const KEEP_TRUNCATED: bool = true;
    fn params(h: &Ac3Header, _buf: &[u8]) -> CodecParameters {
        let id = if h.eac3 { CodecId::Eac3 } else { CodecId::Ac3 };
        let mut p = CodecParameters::audio(id, h.sample_rate, h.channels, SampleFormat::F32);
        p.frame_size = h.samples;
        p.bit_rate = h.bit_rate as u64;
        p
    }
}

/// An AC-3 core with dependent E-AC-3 frames: handled as E-AC-3, like ffmpeg does.
struct Hybrid;

impl Framing for Hybrid {
    type Header = Ac3Header;
    const HEADER_LEN: usize = Ac3::HEADER_LEN;
    const KEEP_TRUNCATED: bool = true;
    fn parse(buf: &[u8]) -> Option<Ac3Header> {
        Ac3::parse(buf)
    }
    fn frame_size(h: &Ac3Header) -> usize {
        Ac3::frame_size(h)
    }
    fn samples(h: &Ac3Header) -> u32 {
        Ac3::samples(h)
    }
    fn sample_rate(h: &Ac3Header) -> u32 {
        Ac3::sample_rate(h)
    }
    fn compatible(a: &Ac3Header, b: &Ac3Header) -> bool {
        Ac3::compatible(a, b)
    }
    fn continues_packet(h: &Ac3Header) -> bool {
        Ac3::continues_packet(h)
    }
    fn params(h: &Ac3Header, _buf: &[u8]) -> CodecParameters {
        let mut p = Ac3::params(h, _buf);
        p.codec_id = CodecId::Eac3;
        p
    }
}

/// Does the buffer start with an AC-3 frame that is followed by a dependent E-AC-3
/// frame? Dependent frames in front (a stream cut inside an access unit) are skipped.
fn is_hybrid(mut buf: &[u8]) -> bool {
    while let Some(h) = Ac3::parse(buf).filter(|h| h.dependent) {
        buf = buf.get(h.frame_size..).unwrap_or(&[]);
    }
    let Some(first) = Ac3::parse(buf).filter(|h| !h.eac3) else { return false };
    buf.get(first.frame_size..).and_then(Ac3::parse).is_some_and(|h| h.dependent && h.sample_rate == first.sample_rate)
}

/// Content probe for AC-3.
pub fn probe(p: &ProbeData) -> u32 {
    if is_hybrid(p.buf) {
        return 0;
    }
    probe_score::<Ac3>(p.buf, |h| !h.eac3)
}

/// Content probe for E-AC-3 (independent frames, or an AC-3 core with dependent frames).
pub fn probe_eac3(p: &ProbeData) -> u32 {
    let hybrid = is_hybrid(p.buf);
    probe_score::<Ac3>(p.buf, |h| !h.dependent && (h.eac3 || hybrid))
}

/// Demuxer factory (AC-3 and E-AC-3): one access unit per packet, that is a syncframe
/// with the dependent E-AC-3 frames that follow it.
pub fn open(mut input: Input, _opts: &Options) -> Result<Box<dyn Demuxer>> {
    if is_hybrid(input.peek(8192)?) {
        return Ok(Box::new(FramedDemuxer::<Hybrid>::open(input)?));
    }
    Ok(Box::new(FramedDemuxer::<Ac3>::open(input)?))
}

pub struct Ac3Muxer {
    out: Output,
    eac3: bool,
    header_written: bool,
}

/// `ac3` muxer factory: syncframes are written as they are.
pub fn create(out: Output, _opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(Ac3Muxer { out, eac3: false, header_written: false }))
}

/// `eac3` muxer factory.
pub fn create_eac3(out: Output, _opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(Ac3Muxer { out, eac3: true, header_written: false }))
}

impl Muxer for Ac3Muxer {
    fn write_header(&mut self, streams: &[Stream], _metadata: &Metadata) -> Result<()> {
        let want = if self.eac3 { CodecId::Eac3 } else { CodecId::Ac3 };
        if streams.len() != 1 || streams[0].params.codec_id != want {
            return Err(Error::arg(format!("the {want} muxer takes exactly one {want} stream")));
        }
        self.header_written = true;
        Ok(())
    }

    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        if !self.header_written {
            return Err(Error::arg("ac3 muxer: write_header was not called"));
        }
        self.out.write(&packet.data)
    }

    fn write_trailer(&mut self) -> Result<()> {
        self.out.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::testutil::{ffmpeg, ffprobe, have, TempDir};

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

    #[test]
    fn header_parsing() {
        // AC-3, 48 kHz, 192 kbit/s (frmsizecod 20), bsid 8, acmod 2 (stereo), no LFE
        let h = Ac3Header::parse(&[0x0b, 0x77, 0, 0, 0x14, 0x40, 0x40, 0x00]).unwrap();
        assert_eq!(
            (h.eac3, h.sample_rate, h.channels, h.frame_size, h.samples, h.bit_rate),
            (false, 48000, 2, 768, 1536, 192_000)
        );
        // AC-3, 44.1 kHz, 448 kbit/s with the odd frame size code, acmod 7 (3/2) + LFE
        let h = Ac3Header::parse(&[0x0b, 0x77, 0, 0, 0x40 | 31, 0x40, 0xe0 | 0x01, 0x00]).unwrap();
        assert_eq!((h.sample_rate, h.channels, h.frame_size), (44100, 6, 2 * 976));
        // E-AC-3, independent, frmsiz 383 (768 bytes), 48 kHz, 6 blocks, acmod 7 + LFE, bsid 16
        let h = Ac3Header::parse(&[0x0b, 0x77, 0x01, 0x7f, 0x3f, 0x80, 0, 0]).unwrap();
        assert_eq!(
            (h.eac3, h.sample_rate, h.channels, h.frame_size, h.samples, h.dependent),
            (true, 48000, 6, 768, 1536, false)
        );
        assert_eq!(h.bit_rate, 192_000);
        assert!(Ac3Header::parse(&[0x0b, 0x77, 0, 0, 0xc0, 0x40, 0, 0]).is_none());
        assert!(Ac3Header::parse(&[0x0b, 0x77, 0, 0, 0x3f, 0x40, 0, 0]).is_none());
        assert!(Ac3Header::parse(&[0x0b, 0x78, 0, 0, 0x14, 0x40, 0, 0]).is_none());
        assert!(Ac3Header::parse(&[0x0b, 0x77, 0, 0, 0x14, 0x88, 0, 0]).is_none());
    }

    #[test]
    fn dependent_substreams_are_merged() {
        // independent (strmtyp 0) + dependent (strmtyp 1) frame pairs, 32 bytes each
        let frame = |dependent: bool, tag: u8| {
            let mut f = vec![tag; 32];
            f[..6].copy_from_slice(&[0x0b, 0x77, if dependent { 0x40 } else { 0x00 }, 15, 0x34, 0x80]);
            f
        };
        let mut raw = Vec::new();
        for i in 0..20u8 {
            raw.extend_from_slice(&frame(false, i));
            raw.extend_from_slice(&frame(true, 100 + i));
        }
        assert_eq!(probe_eac3(&ProbeData { buf: &raw, filename: "x" }), 90);
        assert_eq!(probe(&ProbeData { buf: &raw, filename: "x" }), 0);
        let mut d = open(Input::from_memory(raw.clone(), "x.eac3"), &Options::new()).unwrap();
        assert_eq!(d.streams()[0].params.codec_id, CodecId::Eac3);
        let packets = read_all(d.as_mut());
        assert_eq!(packets.len(), 20);
        for (i, p) in packets.iter().enumerate() {
            assert_eq!(p.data.len(), 64);
            assert_eq!(p.data, raw[i * 64..(i + 1) * 64]);
            assert_eq!(p.pts, Some(i as i64 * 1536));
        }
        d.seek(10 * 1536 * 1_000_000 / 48000 + 1000).unwrap();
        assert_eq!(d.read_packet().unwrap().pts, Some(10 * 1536));
    }

    #[test]
    fn ac3_core_with_dependent_frames() {
        // AC-3 core (128 bytes: 48 kHz, 32 kbit/s, bsid 8, 2/0) followed by a dependent
        // E-AC-3 frame (32 bytes), as on Blu-ray 7.1 tracks
        let core = |tag: u8| {
            let mut f = vec![tag; 128];
            f[..8].copy_from_slice(&[0x0b, 0x77, 0, 0, 0x00, 0x40, 0x40, 0x00]);
            f
        };
        let dependent = |tag: u8| {
            let mut f = vec![tag; 32];
            f[..6].copy_from_slice(&[0x0b, 0x77, 0x40, 15, 0x34, 0x80]);
            f
        };
        // the stream starts on a dependent frame whose core is missing
        let mut raw = dependent(99);
        for i in 0..20u8 {
            raw.extend_from_slice(&core(i));
            raw.extend_from_slice(&dependent(100 + i));
        }
        // ... and ends inside a dependent frame
        raw.truncate(raw.len() - 10);
        assert_eq!(probe(&ProbeData { buf: &raw[32..], filename: "x" }), 0);
        assert_eq!(probe_eac3(&ProbeData { buf: &raw[32..], filename: "x" }), 90);
        for start in [0, 32] {
            let mut d = open(Input::from_memory(raw[start..].to_vec(), "x.eac3"), &Options::new()).unwrap();
            assert_eq!(d.streams()[0].params.codec_id, CodecId::Eac3);
            let packets = read_all(d.as_mut());
            assert_eq!(packets.len(), 20, "start {start}");
            for (i, p) in packets.iter().enumerate() {
                let at = 32 + i * 160;
                assert_eq!(p.data, raw[at..(at + 160).min(raw.len())], "packet {i}");
                assert_eq!(p.pts, Some(i as i64 * 1536));
            }
        }
        // a core frame cut short is kept as well
        raw.truncate(raw.len() - 60);
        let mut d = open(Input::from_memory(raw.clone(), "x.eac3"), &Options::new()).unwrap();
        let packets = read_all(d.as_mut());
        assert_eq!(packets.len(), 20);
        assert_eq!(packets[19].data.len(), 160 - 70);
        // plain AC-3 keeps its truncated last frame too and stays AC-3
        let mut plain: Vec<u8> = (0..10u8).flat_map(core).collect();
        plain.truncate(plain.len() - 50);
        let mut d = open(Input::from_memory(plain, "x.ac3"), &Options::new()).unwrap();
        assert_eq!(d.streams()[0].params.codec_id, CodecId::Ac3);
        let packets = read_all(d.as_mut());
        assert_eq!((packets.len(), packets[9].data.len()), (10, 78));
    }

    #[test]
    fn ffmpeg_interop() {
        if !have("ffmpeg") || !have("ffprobe") {
            eprintln!("ffmpeg not found: skipping");
            return;
        }
        let dir = TempDir::new("ac3-ff");
        for (name, codec, args) in [
            ("a.ac3", CodecId::Ac3, vec!["-c:a", "ac3", "-b:a", "192k", "-ac", "2", "-ar", "48000"]),
            ("b.ac3", CodecId::Ac3, vec!["-c:a", "ac3", "-b:a", "448k", "-ac", "6", "-ar", "44100"]),
            ("c.eac3", CodecId::Eac3, vec!["-c:a", "eac3", "-b:a", "224k", "-ac", "6", "-ar", "48000"]),
            ("d.eac3", CodecId::Eac3, vec!["-c:a", "eac3", "-b:a", "96k", "-ac", "1", "-ar", "32000"]),
        ] {
            let path = dir.path(name);
            let mut a = vec!["-f", "lavfi", "-i", "sine=frequency=300:duration=3"];
            a.extend_from_slice(&args);
            a.push(&path);
            ffmpeg(&a);
            let raw = std::fs::read(&path).unwrap();
            let pd = ProbeData { buf: &raw[..raw.len().min(65536)], filename: name };
            assert_eq!(
                (probe(&pd) > 0, probe_eac3(&pd) > 0),
                (codec == CodecId::Ac3, codec == CodecId::Eac3),
                "{name}"
            );
            let mut d = open(Input::open(&path).unwrap(), &Options::new()).unwrap();
            let st = d.streams()[0].clone();
            assert_eq!(st.params.codec_id, codec, "{name}");
            let info = ffprobe(&[
                "-show_entries",
                "stream=sample_rate,channels,bit_rate:packet=size,duration",
                "-of",
                "default=nw=1",
                &path,
            ]);
            assert!(
                info.contains(&format!("sample_rate={}", st.params.sample_rate)),
                "{name}: {}",
                st.params.sample_rate
            );
            assert!(
                info.contains(&format!("channels={}", st.params.channels)),
                "{name}: {} channels",
                st.params.channels
            );
            assert!(
                info.contains(&format!("bit_rate={}", st.params.bit_rate)),
                "{name}: bit rate {}",
                st.params.bit_rate
            );
            let ours = read_all(d.as_mut());
            let theirs: Vec<usize> =
                info.lines().filter_map(|l| l.strip_prefix("size=").and_then(|s| s.parse().ok())).collect();
            assert_eq!(ours.iter().map(|p| p.data.len()).collect::<Vec<_>>(), theirs, "{name}");
            let dur = st.duration.unwrap() as f64 / st.params.sample_rate as f64;
            assert!((dur - 3.0).abs() < 0.1, "{name}: {dur}");
            let remux = dir.path(&format!("re-{name}"));
            let mut m = if codec == CodecId::Ac3 {
                create(Output::create(&remux).unwrap(), &Options::new())
            } else {
                create_eac3(Output::create(&remux).unwrap(), &Options::new())
            }
            .unwrap();
            m.write_header(&[st], &Metadata::new()).unwrap();
            for p in &ours {
                m.write_packet(p).unwrap();
            }
            m.write_trailer().unwrap();
            assert!(std::fs::read(&remux).unwrap() == raw, "{name}: remux differs");
        }
    }
}
