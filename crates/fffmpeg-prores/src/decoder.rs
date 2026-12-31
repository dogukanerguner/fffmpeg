//! The decoder.
use crate::header::{strip, FrameHeader, Picture};
use crate::slice::{Tables, Target, Work};
use fffmpeg_core::{
    fourcc, CodecParameters, ColorMatrix, ColorRange, Decoder, Error, Frame, Options, Packet, PictureType, PixelFormat,
    Result, VideoFrame,
};
use rayon::prelude::*;
use std::collections::VecDeque;

/// Decoder factory registered for [`fffmpeg_core::CodecId::ProRes`].
pub fn make_decoder(params: &CodecParameters, opts: &Options) -> Result<Box<dyn Decoder>> {
    Ok(Box::new(ProResDecoder::new(params, opts)?))
}

pub struct ProResDecoder {
    params: CodecParameters,
    parallel: bool,
    pool: Option<rayon::ThreadPool>,
    work: Work,
    queue: VecDeque<Frame>,
    flushed: bool,
}

/// The format of the pictures, which ffmpeg chooses by the tag of the container: 12 bits for
/// the 4444 profiles, 10 for the others. The stream itself does not say which it is.
pub fn pixel_format(h: &FrameHeader, tag: u32) -> PixelFormat {
    let known = |tags: &[&[u8; 4]]| tags.iter().any(|t| fourcc(t) == tag);
    let deep = known(&[b"ap4h", b"ap4x"]) || (h.full_chroma && !known(&[b"apch", b"apcn", b"apcs", b"apco"]));
    match (h.full_chroma, h.alpha_bits != 0, deep) {
        (false, false, false) => PixelFormat::Yuv422p10le,
        (false, false, true) => PixelFormat::Yuv422p12le,
        (false, true, false) => PixelFormat::Yuva422p10le,
        (false, true, true) => PixelFormat::Yuva422p12le,
        (true, false, false) => PixelFormat::Yuv444p10le,
        (true, false, true) => PixelFormat::Yuv444p12le,
        (true, true, false) => PixelFormat::Yuva444p10le,
        (true, true, true) => PixelFormat::Yuva444p12le,
    }
}

impl ProResDecoder {
    pub fn new(params: &CodecParameters, opts: &Options) -> Result<ProResDecoder> {
        let threads = opts.get_or("threads", 0usize);
        let workers = if threads == 0 { rayon::current_num_threads() } else { threads };
        Ok(ProResDecoder {
            params: params.clone(),
            parallel: workers > 1,
            pool: (threads > 1).then(|| rayon::ThreadPoolBuilder::new().num_threads(threads).build().ok()).flatten(),
            work: Work::default(),
            queue: VecDeque::new(),
            flushed: false,
        })
    }

    fn decode(&mut self, packet: &Packet) -> Result<VideoFrame> {
        let data = strip(&packet.data);
        let h = FrameHeader::parse(data)?;
        let mut pictures = Vec::with_capacity(2);
        let mut rest = &data[h.len..];
        for n in 0..h.pictures() {
            let height = h.picture_height(n);
            if height == 0 {
                // the other field of a single line
                continue;
            }
            let p = Picture::parse(rest, h.width_in_mb(), height)?;
            rest = &rest[p.len..];
            pictures.push((n, p));
        }
        let format = pixel_format(&h, self.params.codec_tag);
        let desc = format.desc();
        let mut frame = VideoFrame::for_overwrite(format, h.width, h.height);
        let tables = Tables::new(&h, u32::from(desc.depth));

        // One job for each row of macroblocks; those of two fields share their lines.
        let fields = h.pictures();
        let lines = 16 * fields;
        let mut jobs: Vec<Vec<&mut [u8]>> = (0..h.height.div_ceil(lines)).map(|_| Vec::with_capacity(4)).collect();
        for p in &mut frame.planes {
            let stride = p.stride;
            for (job, part) in jobs.iter_mut().zip(p.data.to_mut().chunks_mut(stride * lines)) {
                job.push(part);
            }
        }
        let strides: Vec<usize> = (0..jobs[0].len()).map(|p| format.plane_row_bytes(p, h.width)).collect();
        let run = |work: &mut Work, (row, mut planes): (usize, Vec<&mut [u8]>)| -> usize {
            let mut damaged = 0;
            for &(n, ref picture) in &pictures {
                if row >= picture.rows {
                    continue;
                }
                let bottom = usize::from(h.bottom(n));
                let mut targets: Vec<Target> = planes
                    .iter_mut()
                    .zip(&strides)
                    .enumerate()
                    .map(|(i, (data, &stride))| Target {
                        height: (data.len() / stride).saturating_sub(bottom).div_ceil(fields),
                        data: data.get_mut(bottom * stride..).unwrap_or_default(),
                        stride: stride * fields,
                        width: format.plane_width(i, h.width),
                    })
                    .collect();
                let slices = &picture.slices[row * picture.row.len()..][..picture.row.len()];
                for (data, &(at, mbs)) in slices.iter().zip(&picture.row) {
                    damaged += usize::from(!tables.decode(work, data, at, mbs, &mut targets));
                }
            }
            damaged
        };
        let jobs = jobs.into_iter().enumerate();
        let damaged: usize = if self.parallel {
            let jobs: Vec<_> = jobs.collect();
            let all = || jobs.into_par_iter().map_init(Work::default, run).sum();
            match &self.pool {
                Some(pool) => pool.install(all),
                None => all(),
            }
        } else {
            jobs.map(|j| run(&mut self.work, j)).sum()
        };
        if damaged > 0 {
            fffmpeg_core::flog::damage("prores", &format!("{damaged} damaged slices"));
        }

        frame.pts = packet.pts.or(packet.dts);
        frame.duration = packet.duration;
        frame.time_base = packet.time_base;
        frame.key = true;
        frame.pict_type = PictureType::I;
        frame.field = h.interlace;
        frame.sar = self.params.sar;
        frame.color = self.params.color;
        if frame.color.range == ColorRange::Unspecified {
            frame.color.range = ColorRange::Limited;
        }
        if !matches!(h.primaries, 0 | 2) {
            frame.color.primaries = h.primaries;
        }
        if !matches!(h.transfer, 0 | 2) {
            frame.color.transfer = h.transfer;
        }
        match h.matrix {
            1 => frame.color.matrix = ColorMatrix::Bt709,
            6 => frame.color.matrix = ColorMatrix::Smpte170m,
            9 => frame.color.matrix = ColorMatrix::Bt2020,
            _ => {}
        }
        Ok(frame)
    }
}

impl Decoder for ProResDecoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        let frame = self.decode(packet)?;
        self.queue.push_back(Frame::Video(frame));
        Ok(())
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None if self.flushed => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }

    fn flush(&mut self) -> Result<()> {
        self.flushed = true;
        Ok(())
    }

    fn reset(&mut self) {
        self.queue.clear();
        self.flushed = false;
    }
}
