//! `image2pipe` and the `*_pipe` formats: images concatenated in one byte stream.
use crate::image2::{params_from_head, sniff};
use crate::{pnm, qoi};
use fffmpeg_core::{
    CodecId, Demuxer, Error, Input, Metadata, Muxer, Options, Output, Packet, ProbeData, Rational, Result, Stream,
};

/// Largest single image accepted from a pipe.
const MAX_IMAGE: usize = 1 << 30;

fn read_png(input: &mut Input) -> Result<Vec<u8>> {
    let mut out = input.read_vec(8)?;
    loop {
        let head = input.read_vec(8)?;
        let len = u32::from_be_bytes([head[0], head[1], head[2], head[3]]) as usize;
        if len > i32::MAX as usize || out.len() + len > MAX_IMAGE {
            return Err(Error::invalid("png_pipe: invalid chunk length"));
        }
        let end = &head[4..8] == b"IEND";
        out.extend_from_slice(&head);
        let body = input.read_vec(len + 4)?;
        out.extend_from_slice(&body);
        if end {
            return Ok(out);
        }
    }
}

fn read_bmp(input: &mut Input) -> Result<Vec<u8>> {
    let head = input.peek(6)?;
    if head.len() < 6 {
        return Err(Error::Eof);
    }
    let size = u32::from_le_bytes([head[2], head[3], head[4], head[5]]) as usize;
    if !(26..=MAX_IMAGE).contains(&size) {
        return Err(Error::invalid("bmp_pipe: invalid file size field"));
    }
    input.read_vec(size)
}

fn read_pnm(input: &mut Input) -> Result<Vec<u8>> {
    let head = input.peek(4096)?.to_vec();
    let h = pnm::Header::parse(&head)?;
    if let Some(n) = h.raster_size() {
        if n > MAX_IMAGE {
            return Err(Error::invalid("pnm pipe: picture too large"));
        }
        return input.read_vec(h.data + n);
    }
    // ASCII rasters: consume tokens until every sample has been seen.
    let mut out = input.read_vec(h.data)?;
    let mut need = h.width * h.height * h.depth;
    let single_chars = h.kind == 1;
    let mut in_token = false;
    let mut in_comment = false;
    while need > 0 {
        let b = match input.read_u8() {
            Ok(b) => b,
            Err(e) if e.is_eof() => break,
            Err(e) => return Err(e),
        };
        out.push(b);
        if out.len() > MAX_IMAGE {
            return Err(Error::invalid("pnm pipe: picture too large"));
        }
        if in_comment {
            in_comment = b != b'\n';
        } else if b == b'#' {
            in_comment = true;
        } else if single_chars {
            if b == b'0' || b == b'1' {
                need -= 1;
            }
        } else if b.is_ascii_whitespace() {
            if in_token {
                need -= 1;
            }
            in_token = false;
        } else {
            in_token = true;
        }
    }
    Ok(out)
}

fn read_qoi(input: &mut Input) -> Result<Vec<u8>> {
    let mut out = input.read_vec(14)?;
    loop {
        let part = input.read_until(1, 1 << 20)?;
        if part.is_empty() {
            return if out.len() > 14 { Ok(out) } else { Err(Error::Eof) };
        }
        out.extend_from_slice(&part);
        if out.len() >= 22 && out[out.len() - 8..] == qoi::END {
            return Ok(out);
        }
        if out.len() > MAX_IMAGE {
            return Err(Error::invalid("qoi_pipe: picture too large"));
        }
    }
}

fn read_jpeg(input: &mut Input) -> Result<Vec<u8>> {
    let mut out = input.read_vec(2)?;
    // `have_ff`: the 0xFF that introduces the next marker is already in `out`.
    let mut have_ff = false;
    loop {
        if !have_ff {
            let b = input.read_u8()?;
            out.push(b);
            if b != 0xFF {
                continue;
            }
        }
        have_ff = false;
        // Marker code (0xFF fill bytes may precede it).
        let mut b;
        loop {
            b = input.read_u8()?;
            out.push(b);
            if b != 0xFF {
                break;
            }
        }
        match b {
            0xD9 => return Ok(out),
            0x00 | 0x01 | 0xD0..=0xD8 => continue,
            _ => {}
        }
        let l = input.read_vec(2)?;
        let len = u16::from_be_bytes([l[0], l[1]]) as usize;
        out.extend_from_slice(&l);
        if len < 2 {
            return Err(Error::invalid("jpeg_pipe: invalid segment length"));
        }
        out.extend_from_slice(&input.read_vec(len - 2)?);
        if out.len() > MAX_IMAGE {
            return Err(Error::invalid("jpeg_pipe: picture too large"));
        }
        if b == 0xDA {
            // Entropy coded data: runs until a marker that is not a stuffed byte or RSTn.
            loop {
                let part = input.read_until(0xFF, 1 << 20)?;
                if part.is_empty() {
                    return Ok(out);
                }
                let hit = part.last() == Some(&0xFF);
                out.extend_from_slice(&part);
                if out.len() > MAX_IMAGE {
                    return Err(Error::invalid("jpeg_pipe: picture too large"));
                }
                if !hit {
                    continue;
                }
                let next = input.peek(1)?.first().copied();
                match next {
                    None => return Ok(out),
                    Some(0x00) | Some(0xD0..=0xD7) => out.push(input.read_u8()?),
                    Some(0xFF) => {}
                    Some(0xD9) => {
                        out.push(input.read_u8()?);
                        return Ok(out);
                    }
                    Some(_) => {
                        // Another segment follows (progressive scans, tables).
                        have_ff = true;
                        break;
                    }
                }
            }
        }
    }
}

fn read_webp(input: &mut Input) -> Result<Vec<u8>> {
    let head = input.peek(8)?;
    if head.len() < 8 {
        return Err(Error::Eof);
    }
    let size = u32::from_le_bytes([head[4], head[5], head[6], head[7]]) as usize;
    if size > MAX_IMAGE {
        return Err(Error::invalid("webp pipe: picture too large"));
    }
    input.read_vec(8 + size + (size & 1))
}

/// Read the next image from the stream. `forced` restricts the accepted type.
fn read_image(input: &mut Input, forced: Option<CodecId>) -> Result<(CodecId, Vec<u8>)> {
    // Tolerate padding / newlines between images.
    loop {
        let b = input.peek(1)?;
        match b.first() {
            None => return Err(Error::Eof),
            Some(c) if c.is_ascii_whitespace() || *c == 0 => input.skip(1)?,
            Some(_) => break,
        }
    }
    let head = input.peek(32)?.to_vec();
    let sniffed = sniff(&head);
    let same_family = |a: CodecId, b: CodecId| {
        let pnm = |c| matches!(c, CodecId::Ppm | CodecId::Pgm | CodecId::Pbm | CodecId::Pam);
        a == b || (pnm(a) && pnm(b))
    };
    let id = match (forced, sniffed) {
        (Some(f), Some(s)) if same_family(f, s) => s,
        (Some(f), _) => return Err(Error::invalid(format!("{}_pipe: input is not a {} image", f.name(), f.name()))),
        (None, Some(s)) => s,
        (None, None) => return Err(Error::invalid("image2pipe: unrecognised image data")),
    };
    let data = match id {
        CodecId::Png => read_png(input)?,
        CodecId::Bmp => read_bmp(input)?,
        CodecId::Ppm | CodecId::Pgm | CodecId::Pbm | CodecId::Pam => read_pnm(input)?,
        CodecId::Qoi => read_qoi(input)?,
        CodecId::Mjpeg => read_jpeg(input)?,
        CodecId::WebP => read_webp(input)?,
        other => {
            return Err(Error::unsupported(format!("image2pipe: cannot split a stream of {} images", other.name())))
        }
    };
    Ok((id, data))
}

struct PipeDemuxer {
    input: Input,
    forced: Option<CodecId>,
    pending: Option<Vec<u8>>,
    index: i64,
    time_base: Rational,
    streams: Vec<Stream>,
    metadata: Metadata,
}

fn open_pipe(mut input: Input, opts: &Options, forced: Option<CodecId>) -> Result<Box<dyn Demuxer>> {
    let fps = match opts.get("framerate").or_else(|| opts.get("r")) {
        None => Rational::new(25, 1),
        Some(s) => Rational::parse(s.trim())
            .filter(|r| r.num > 0 && r.den > 0)
            .ok_or_else(|| Error::arg(format!("invalid framerate '{s}'")))?,
    };
    let (id, first) = match read_image(&mut input, forced) {
        Ok(v) => v,
        Err(e) if e.is_eof() => return Err(Error::invalid("image pipe: no image data")),
        Err(e) => return Err(e),
    };
    let mut params = params_from_head(id, &first);
    params.frame_rate = fps;
    let time_base = fps.inv();
    let mut st = Stream::new(0, params, time_base);
    st.start_time = Some(0);
    Ok(Box::new(PipeDemuxer {
        input,
        forced,
        pending: Some(first),
        index: 0,
        time_base,
        streams: vec![st],
        metadata: Metadata::new(),
    }))
}

impl Demuxer for PipeDemuxer {
    fn streams(&self) -> &[Stream] {
        &self.streams
    }
    fn metadata(&self) -> &Metadata {
        &self.metadata
    }
    fn read_packet(&mut self) -> Result<Packet> {
        let pos = self.input.tell();
        let data = match self.pending.take() {
            Some(d) => d,
            None => read_image(&mut self.input, self.forced)?.1,
        };
        let pts = self.index;
        self.index += 1;
        Ok(Packet {
            stream_index: 0,
            data,
            pts: Some(pts),
            dts: Some(pts),
            duration: 1,
            time_base: self.time_base,
            key: true,
            pos: Some(pos),
            ..Default::default()
        })
    }
}

macro_rules! pipe_openers {
    ($($name:ident => $id:expr;)*) => {
        $(pub(crate) fn $name(input: Input, opts: &Options) -> Result<Box<dyn Demuxer>> {
            open_pipe(input, opts, $id)
        })*
    };
}

pipe_openers! {
    open_any => None;
    open_png => Some(CodecId::Png);
    open_bmp => Some(CodecId::Bmp);
    open_ppm => Some(CodecId::Ppm);
    open_pgm => Some(CodecId::Pgm);
    open_pbm => Some(CodecId::Pbm);
    open_pam => Some(CodecId::Pam);
    open_qoi => Some(CodecId::Qoi);
    open_jpeg => Some(CodecId::Mjpeg);
}

/// `image2pipe` only volunteers for piped input (pipes and sockets); files go through `image2`.
pub(crate) fn probe_any(p: &ProbeData) -> u32 {
    if !fffmpeg_core::io::is_stream_url(p.filename) {
        return 0;
    }
    match sniff(p.buf) {
        Some(
            CodecId::Png
            | CodecId::Bmp
            | CodecId::Ppm
            | CodecId::Pgm
            | CodecId::Pbm
            | CodecId::Pam
            | CodecId::Qoi
            | CodecId::Mjpeg,
        ) => 90,
        _ => 0,
    }
}

struct PipeMuxer {
    out: Output,
    video_stream: usize,
}

pub(crate) fn create(out: Output, _opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(PipeMuxer { out, video_stream: 0 }))
}

impl Muxer for PipeMuxer {
    fn write_header(&mut self, streams: &[Stream], _metadata: &Metadata) -> Result<()> {
        self.video_stream = streams
            .iter()
            .position(|s| s.params.is_video())
            .ok_or_else(|| Error::arg("image pipe muxer: a video stream is required"))?;
        Ok(())
    }
    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        if packet.stream_index != self.video_stream {
            return Ok(());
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
    use crate::testutil::*;
    use crate::{bmp, png};
    use fffmpeg_core::{CodecParameters, PixelFormat};

    fn images(id: CodecId, n: usize) -> Vec<Vec<u8>> {
        (0..n)
            .map(|i| {
                let fmt = match id {
                    CodecId::Bmp => PixelFormat::Bgr24,
                    CodecId::Pgm => PixelFormat::Gray8,
                    CodecId::Pbm => PixelFormat::MonoWhite,
                    _ => PixelFormat::Rgb24,
                };
                let mut f = test_frame(fmt, 40 + i, 30);
                f.planes[0].data[5] = i as u8;
                match id {
                    CodecId::Png => png::encode(&f, &Default::default()).unwrap(),
                    CodecId::Bmp => bmp::encode(&f).unwrap(),
                    CodecId::Qoi => qoi::encode(&f).unwrap(),
                    other => pnm::encode(other, &f).unwrap(),
                }
            })
            .collect()
    }

    fn mux(imgs: &[Vec<u8>], id: CodecId) -> Vec<u8> {
        let mut out = Vec::new();
        // the muxer simply concatenates; exercise it through the trait
        let mut m = PipeMuxer { out: Output::memory(), video_stream: 0 };
        let st = Stream::new(0, CodecParameters::video(id, 1, 1, PixelFormat::Rgb24), Rational::new(1, 25));
        m.write_header(&[st], &Metadata::new()).unwrap();
        for i in imgs {
            m.write_packet(&Packet::new(0, i.clone())).unwrap();
        }
        m.write_trailer().unwrap();
        out.extend_from_slice(&m.out.into_memory().unwrap());
        out
    }

    #[test]
    fn split_streams() {
        type Opener = fn(Input, &Options) -> Result<Box<dyn Demuxer>>;
        let cases: [(CodecId, Opener); 7] = [
            (CodecId::Png, open_png),
            (CodecId::Bmp, open_bmp),
            (CodecId::Ppm, open_ppm),
            (CodecId::Pgm, open_pgm),
            (CodecId::Pbm, open_pbm),
            (CodecId::Pam, open_pam),
            (CodecId::Qoi, open_qoi),
        ];
        for (id, opener) in cases {
            let imgs = images(id, 4);
            let stream = mux(&imgs, id);
            for open in [opener, open_any as Opener] {
                // non-seekable, like a real pipe
                let input = Input::from_reader(Box::new(std::io::Cursor::new(stream.clone())), "pipe:0");
                let mut d = open(input, &Options::new()).unwrap();
                let st = &d.streams()[0];
                assert_eq!(st.params.codec_id, id);
                assert_eq!((st.params.width, st.params.height), (40, 30));
                for (i, want) in imgs.iter().enumerate() {
                    let p = d.read_packet().unwrap();
                    assert_bytes!(&p.data, want, "{id} #{i}");
                    assert_eq!(p.pts, Some(i as i64));
                }
                assert!(d.read_packet().unwrap_err().is_eof());
            }
        }
        // wrong forced type is rejected, garbage is rejected
        let png_stream = mux(&images(CodecId::Png, 1), CodecId::Png);
        assert!(open_bmp(Input::from_memory(png_stream, "x"), &Options::new()).is_err());
        assert!(open_any(Input::from_memory(b"garbage data".to_vec(), "x"), &Options::new()).is_err());
        assert!(open_any(Input::from_memory(Vec::new(), "x"), &Options::new()).is_err());
    }

    #[test]
    fn ascii_pnm_stream() {
        let stream = b"P3\n2 1\n255\n1 2 3 4 5 6\nP2\n# c\n1 2 9\n3\n4\nP1 2 2 0110".to_vec();
        let mut d = open_any(Input::from_memory(stream, "x"), &Options::new()).unwrap();
        assert_eq!(pnm::decode(&d.read_packet().unwrap().data).unwrap().planes[0].data, vec![1, 2, 3, 4, 5, 6]);
        assert_eq!(pnm::decode(&d.read_packet().unwrap().data).unwrap().planes[0].data, vec![85, 113]);
        assert_eq!(pnm::decode(&d.read_packet().unwrap().data).unwrap().planes[0].data, vec![0x40, 0x80]);
        assert!(d.read_packet().unwrap_err().is_eof());
    }

    #[test]
    fn jpeg_stream_and_ffmpeg_interop() {
        let Some(dir) = TempDir::new("pipe") else { return };
        // ffmpeg writes a concatenated stream; we split it and get the same pictures back
        for (codec, opener, n) in [
            ("mjpeg", open_jpeg as fn(Input, &Options) -> Result<Box<dyn Demuxer>>, 5),
            ("png", open_png, 4),
            ("ppm", open_ppm, 4),
            ("bmp", open_bmp, 3),
        ] {
            let path = dir.file(&format!("s.{codec}.bin"));
            let frames = n.to_string();
            assert!(ffmpeg_run(&[
                "-f",
                "lavfi",
                "-i",
                "testsrc2=s=96x64:r=5",
                "-frames:v",
                &frames,
                "-c:v",
                codec,
                "-f",
                "image2pipe",
                &path
            ]));
            let data = std::fs::read(&path).unwrap();
            let mut d =
                opener(Input::from_reader(Box::new(std::io::Cursor::new(data.clone())), "pipe:0"), &Options::new())
                    .unwrap();
            assert_eq!((d.streams()[0].params.width, d.streams()[0].params.height), (96, 64));
            let mut total = 0;
            let mut count = 0;
            while let Ok(p) = d.read_packet() {
                total += p.data.len();
                count += 1;
            }
            assert_eq!(count, n, "{codec}");
            assert_eq!(total, data.len(), "{codec}");
        }
        // our concatenated ppm stream is read by ffmpeg
        let imgs: Vec<Vec<u8>> =
            (0..3).map(|_| pnm::encode(CodecId::Ppm, &test_frame(PixelFormat::Rgb24, 48, 32)).unwrap()).collect();
        let path = dir.file("ours.ppm.bin");
        std::fs::write(&path, mux(&imgs, CodecId::Ppm)).unwrap();
        let raw = ffmpeg_run_capture(&[
            "-f",
            "image2pipe",
            "-c:v",
            "ppm",
            "-i",
            &path,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ])
        .unwrap();
        assert_eq!(raw.len(), 3 * 48 * 32 * 3);
        assert_bytes!(&raw[..48 * 32 * 3], &test_frame(PixelFormat::Rgb24, 48, 32).to_packed_bytes()[..]);
    }
}
