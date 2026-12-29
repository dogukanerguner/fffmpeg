//! IVF: the simple frame container used for VP8, VP9 and AV1 elementary streams.
use crate::av1;
use fffmpeg_core::{
    rescale, CodecId, CodecParameters, Demuxer, Error, Input, Metadata, Muxer, Options, Output, Packet, PixelFormat,
    ProbeData, Rational, Result, Stream, PROBE_MAX,
};

const HEADER_LEN: usize = 32;
/// Frames larger than this are considered corrupt.
const MAX_FRAME: u32 = 1 << 30;

pub fn probe(p: &ProbeData) -> u32 {
    if p.buf.len() >= 8 && &p.buf[..4] == b"DKIF" && p.buf[4] == 0 && p.buf[5] == 0 {
        PROBE_MAX
    } else {
        0
    }
}

fn codec_from_fourcc(tag: &[u8]) -> CodecId {
    match &tag.to_ascii_uppercase()[..] {
        b"VP80" => CodecId::Vp8,
        b"VP90" => CodecId::Vp9,
        b"AV01" => CodecId::Av1,
        b"H264" | b"AVC1" | b"X264" => CodecId::H264,
        b"HEVC" | b"H265" | b"HVC1" => CodecId::Hevc,
        _ => CodecId::Unknown,
    }
}

/// Key frame detection from the first bytes of a frame.
pub(crate) fn frame_is_key(codec: CodecId, data: &[u8], av1_reduced: &mut bool) -> bool {
    match codec {
        CodecId::Vp8 => data.first().is_some_and(|b| b & 1 == 0),
        CodecId::Vp9 => data.first().is_some_and(|&b| {
            if b >> 6 != 2 {
                return false;
            }
            let profile = ((b >> 3) & 2) | ((b >> 5) & 1);
            let (show_existing, frame_type) = if profile == 3 { (b & 4, b & 2) } else { (b & 8, b & 4) };
            show_existing == 0 && frame_type == 0
        }),
        CodecId::Av1 => av1::is_keyframe(data, av1_reduced),
        CodecId::H264 => fffmpeg_core::h26x::h264_is_keyframe(data, false, 4),
        _ => true,
    }
}

struct IvfDemuxer {
    input: Input,
    streams: Vec<Stream>,
    metadata: Metadata,
    data_start: u64,
    last_duration: i64,
    av1_reduced: bool,
    /// (file position, pts) of the key frames seen so far, in file order.
    index: Vec<(u64, i64)>,
    /// The index covers the file up to this position.
    indexed_to: u64,
}

pub fn open(mut input: Input, _opts: &Options) -> Result<Box<dyn Demuxer>> {
    let h = input.read_vec(HEADER_LEN).map_err(|_| Error::invalid("ivf: truncated header"))?;
    if &h[..4] != b"DKIF" {
        return Err(Error::invalid("ivf: missing DKIF signature"));
    }
    let header_len = crate::util::le16(&h, 6) as u64;
    let codec = codec_from_fourcc(&h[8..12]);
    let width = crate::util::le16(&h, 12) as usize;
    let height = crate::util::le16(&h, 14) as usize;
    let den = crate::util::le32(&h, 16) as i64;
    let num = crate::util::le32(&h, 20) as i64;
    let nb_frames = crate::util::le32(&h, 24) as u64;
    if header_len > HEADER_LEN as u64 {
        input.skip(header_len - HEADER_LEN as u64)?;
    }
    let tb = if num > 0 && den > 0 { Rational::new(num, den) } else { Rational::new(1, 30) };
    let mut params = CodecParameters::new(codec);
    params.media_type = fffmpeg_core::MediaType::Video;
    params.codec_tag = crate::util::le32(&h, 8);
    params.width = width;
    params.height = height;
    if matches!(codec, CodecId::Vp8) {
        params.pix_fmt = Some(PixelFormat::Yuv420p);
    }
    // A time base of 1/fps is the common case; anything much finer is a clock, not a frame rate.
    let fps = tb.inv().reduced();
    if fps.as_f64() <= 1000.0 {
        params.frame_rate = fps;
    }
    if codec == CodecId::Av1 {
        // Stream parameters come from the sequence header of the first frame.
        let head = input.peek(12 + 4096)?;
        if head.len() > 12 {
            let size = (crate::util::le32(head, 0) as usize).min(head.len() - 12);
            if let Some((seq, _)) = av1::find_sequence_header(&head[12..12 + size]) {
                let (w, h) = (params.width, params.height);
                seq.apply(&mut params);
                if w > 0 && h > 0 {
                    params.width = w;
                    params.height = h;
                }
            }
        }
    }
    let mut st = Stream::new(0, params, tb);
    st.start_time = Some(0);
    if nb_frames > 0 && nb_frames != u32::MAX as u64 {
        st.nb_frames = Some(nb_frames);
        if fps.as_f64() <= 1000.0 {
            st.duration = Some(nb_frames as i64);
        }
    }
    let data_start = input.tell();
    Ok(Box::new(IvfDemuxer {
        input,
        streams: vec![st],
        metadata: Metadata::new(),
        data_start,
        last_duration: 1,
        av1_reduced: false,
        index: Vec::new(),
        indexed_to: data_start,
    }))
}

impl IvfDemuxer {
    /// Read a frame header: (size, pts). `Eof` at the end of the file.
    fn frame_header(&mut self) -> Result<(u32, i64)> {
        let mut h = [0u8; 12];
        self.input.read_exact(&mut h)?;
        let size = crate::util::le32(&h, 0);
        let pts = crate::util::le64(&h, 4) as i64;
        if size > MAX_FRAME {
            return Err(Error::invalid("ivf: frame size out of range"));
        }
        Ok((size, pts))
    }

    /// Extend the key frame index by scanning frame headers until `until_pts` is passed.
    fn scan_index(&mut self, until_pts: i64) -> Result<()> {
        let codec = self.streams[0].params.codec_id;
        self.input.seek(self.indexed_to)?;
        loop {
            let pos = self.input.tell();
            let (size, pts) = match self.frame_header() {
                Ok(v) => v,
                Err(Error::Eof) => break,
                Err(e) => return Err(e),
            };
            let head = self.input.peek((size as usize).min(256))?;
            if head.len() < (size as usize).min(256) {
                break; // truncated
            }
            let mut reduced = self.av1_reduced;
            let key = frame_is_key(codec, head, &mut reduced);
            self.av1_reduced = reduced;
            if self.input.skip(size as u64).is_err() {
                break;
            }
            if key || self.index.is_empty() {
                self.index.push((pos, pts));
            }
            self.indexed_to = self.input.tell();
            if pts > until_pts {
                break;
            }
        }
        Ok(())
    }
}

impl Demuxer for IvfDemuxer {
    fn streams(&self) -> &[Stream] {
        &self.streams
    }
    fn metadata(&self) -> &Metadata {
        &self.metadata
    }
    fn read_packet(&mut self) -> Result<Packet> {
        let pos = self.input.tell();
        let (size, pts) = self.frame_header()?;
        let data = self.input.read_vec(size as usize)?;
        let codec = self.streams[0].params.codec_id;
        let key = frame_is_key(codec, &data, &mut self.av1_reduced);
        // The duration is the distance to the next frame, when there is one.
        let next = self.input.peek(12)?;
        if next.len() == 12 {
            let d = (crate::util::le64(next, 4) as i64).wrapping_sub(pts);
            if d > 0 {
                self.last_duration = d;
            }
        }
        let mut p = Packet::new(0, data);
        p.pts = Some(pts);
        p.dts = Some(pts);
        p.duration = self.last_duration;
        p.key = key;
        p.pos = Some(pos);
        p.time_base = self.streams[0].time_base;
        Ok(p)
    }
    fn seek(&mut self, ts_us: i64) -> Result<()> {
        if !self.input.is_seekable() {
            return Err(Error::unsupported("ivf: cannot seek in a non-seekable input"));
        }
        let target = rescale(ts_us, Rational::MICROS, self.streams[0].time_base);
        if self.index.last().is_none_or(|&(_, pts)| pts <= target) {
            self.scan_index(target)?;
        }
        let i = self.index.partition_point(|&(_, pts)| pts <= target);
        let pos = if i == 0 { self.index.first().map_or(self.data_start, |e| e.0) } else { self.index[i - 1].0 };
        self.input.seek(pos)
    }
}

struct IvfMuxer {
    out: Output,
    tb: Rational,
    codec: CodecId,
    frames: u64,
    last_pts: i64,
}

pub fn create(out: Output, _opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(IvfMuxer { out, tb: Rational::new(1, 30), codec: CodecId::Unknown, frames: 0, last_pts: -1 }))
}

impl Muxer for IvfMuxer {
    fn write_header(&mut self, streams: &[Stream], _metadata: &Metadata) -> Result<()> {
        if streams.len() != 1 {
            return Err(Error::arg("ivf: exactly one video stream is required"));
        }
        let s = &streams[0];
        let tag: &[u8; 4] = match s.params.codec_id {
            CodecId::Vp8 => b"VP80",
            CodecId::Vp9 => b"VP90",
            CodecId::Av1 => b"AV01",
            other => return Err(Error::unsupported(format!("ivf: codec '{other}' is not supported (vp8, vp9, av1)"))),
        };
        self.codec = s.params.codec_id;
        let fits = |r: Rational| r.num > 0 && r.den > 0 && r.num <= u32::MAX as i64 && r.den <= u32::MAX as i64;
        let tb = s.time_base.reduced();
        self.tb = if fits(tb) {
            tb
        } else if fits(s.params.frame_rate.reduced()) {
            s.params.frame_rate.reduced().inv()
        } else {
            Rational::new(1, 1000)
        };
        self.out.write(b"DKIF")?;
        self.out.put_u16le(0)?;
        self.out.put_u16le(HEADER_LEN as u16)?;
        self.out.put_tag(tag)?;
        self.out.put_u16le(s.params.width.min(u16::MAX as usize) as u16)?;
        self.out.put_u16le(s.params.height.min(u16::MAX as usize) as u16)?;
        self.out.put_u32le(self.tb.den as u32)?;
        self.out.put_u32le(self.tb.num as u32)?;
        self.out.put_u32le(0)?; // frame count, patched in the trailer
        self.out.put_u32le(0)
    }
    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        if packet.data.is_empty() {
            return Ok(());
        }
        let ts = packet.pts_or_dts().map_or(self.last_pts + 1, |t| rescale(t, packet.time_base, self.tb));
        // Timestamps must be non-negative and should not go backwards.
        let ts = ts.max(0);
        self.last_pts = ts;
        let add_td = self.codec == CodecId::Av1 && !av1::starts_with_temporal_delimiter(&packet.data);
        let size = packet.data.len() + if add_td { 2 } else { 0 };
        if size > MAX_FRAME as usize {
            return Err(Error::arg("ivf: frame too large"));
        }
        self.out.put_u32le(size as u32)?;
        self.out.put_u64le(ts as u64)?;
        if add_td {
            self.out.write(&av1::TEMPORAL_DELIMITER)?;
        }
        self.out.write(&packet.data)?;
        self.frames += 1;
        Ok(())
    }
    fn write_trailer(&mut self) -> Result<()> {
        if self.out.is_seekable() {
            let end = self.out.tell();
            self.out.seek(24)?;
            self.out.put_u32le(self.frames.min(u32::MAX as u64) as u32)?;
            self.out.seek(end)?;
        }
        self.out.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::SharedBuf;

    fn sample_stream() -> Stream {
        Stream::new(0, CodecParameters::video(CodecId::Vp8, 64, 48, PixelFormat::Yuv420p), Rational::new(1, 25))
    }

    #[test]
    fn roundtrip() {
        let buf = SharedBuf::default();
        let mut m = create(buf.output(), &Options::new()).unwrap();
        m.write_header(&[sample_stream()], &Metadata::new()).unwrap();
        let frames: Vec<Vec<u8>> = vec![vec![0x10, 1, 2, 3], vec![0x11, 9], vec![0x31; 300]];
        for (i, f) in frames.iter().enumerate() {
            let mut p = Packet::new(0, f.clone());
            p.time_base = Rational::new(1, 1000);
            p.pts = Some(i as i64 * 40);
            m.write_packet(&p).unwrap();
        }
        m.write_trailer().unwrap();
        let bytes = buf.take();
        assert_eq!(probe(&ProbeData { buf: &bytes, filename: "x" }), PROBE_MAX);
        let mut d = open(Input::from_memory(bytes, "mem"), &Options::new()).unwrap();
        let st = &d.streams()[0];
        assert_eq!(st.params.codec_id, CodecId::Vp8);
        assert_eq!((st.params.width, st.params.height), (64, 48));
        assert_eq!(st.time_base, Rational::new(1, 25));
        for (i, f) in frames.iter().enumerate() {
            let p = d.read_packet().unwrap();
            assert_eq!(&p.data, f);
            assert_eq!(p.pts, Some(i as i64));
            assert_eq!(p.duration, 1);
            assert_eq!(p.key, i == 0);
        }
        assert!(d.read_packet().unwrap_err().is_eof());
        // seek back to the start: only the first frame is a key frame
        d.seek(80_000).unwrap();
        assert_eq!(d.read_packet().unwrap().pts, Some(0));
    }

    #[test]
    fn malformed() {
        assert!(open(Input::from_memory(b"DKIF".to_vec(), "m"), &Options::new()).is_err());
        let mut h = vec![0u8; 32];
        h[..4].copy_from_slice(b"DKIF");
        h[6] = 32;
        h[8..12].copy_from_slice(b"VP90");
        // frame claiming 3 GiB
        h.extend_from_slice(&0xC000_0000u32.to_le_bytes());
        h.extend_from_slice(&[0; 8]);
        let mut d = open(Input::from_memory(h, "m"), &Options::new()).unwrap();
        assert!(d.read_packet().is_err());
    }

    #[test]
    fn vp9_key_bits() {
        let mut r = false;
        assert!(frame_is_key(CodecId::Vp9, &[0x82], &mut r)); // profile 0 key frame
        assert!(!frame_is_key(CodecId::Vp9, &[0x86], &mut r)); // inter frame
        assert!(!frame_is_key(CodecId::Vp9, &[0x8a], &mut r)); // show_existing_frame
        assert!(!frame_is_key(CodecId::Vp9, &[], &mut r));
    }
}
