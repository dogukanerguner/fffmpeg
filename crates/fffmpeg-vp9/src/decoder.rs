//! From packets to frames: headers, probabilities, reference pictures and output (sections 6.1, 8.1,
//! 8.4, 8.10 and annex B).
use crate::block::Grid;
use crate::boolcoder::BoolDecoder;
use crate::header::{split_superframe, FrameHeader, Header, Persistent};
use crate::parse::{filter_levels, parse_tile, quantizers, Above, FrameContext, TileData};
use crate::picture::{Picture, Samples, DONE};
use crate::probs::{CompressedInfo, Counts, Probs};
use crate::recon::{Job, Reference, Worker};
use crate::shared::Shared;
use crate::thread::Pool;
use fffmpeg_core::{
    CodecParameters, ColorInfo, ColorMatrix, ColorRange, Decoder, Error, Frame, Options, Packet, PictureType,
    PixelFormat, Plane, Rational, Result, VideoFrame,
};
use std::collections::VecDeque;
use std::sync::Arc;

/// Upper bound for the number of decoding threads.
const MAX_THREADS: usize = 64;
/// Larger frames are refused: more than any level allows, and what a few bytes can ask for.
const MAX_PIXELS: usize = 16384 * 16384;

fn bad(what: &str) -> Error {
    Error::invalid(format!("vp9: {what}"))
}

/// A decoded frame, maybe still in the making.
pub struct Output {
    pub pic: Arc<Picture>,
    pub key: bool,
    pub intra: bool,
    pub color: Option<(u8, bool)>,
}

/// Decodes frames to pictures.
pub struct FrameDecoder {
    persistent: Persistent,
    contexts: [Probs; 4],
    slots: [Option<Arc<Picture>>; 8],
    /// Colour as the last frame that said so has it.
    color: Option<(u8, bool)>,
    last_key: bool,
    /// The frame before: its size, whether it was shown, and its blocks.
    last_size: (usize, usize),
    last_shown: bool,
    last_grid: Option<Arc<Grid>>,
    /// The segment of every block, as last said.
    segments: Vec<u8>,
    new_segments: Shared<u8>,
    above: Option<(usize, Above)>,
    pictures: Vec<Arc<Picture>>,
    grids: Vec<Arc<Grid>>,
    tiles: Vec<TileData>,
    threads: usize,
    pool: Option<Pool>,
    worker: Worker,
}

impl Default for FrameDecoder {
    fn default() -> Self {
        FrameDecoder {
            persistent: Persistent::default(),
            contexts: std::array::from_fn(|_| Probs::default()),
            slots: Default::default(),
            color: None,
            last_key: false,
            last_size: (0, 0),
            last_shown: false,
            last_grid: None,
            segments: Vec::new(),
            new_segments: Shared::new(0),
            above: None,
            pictures: Vec::new(),
            grids: Vec::new(),
            tiles: Vec::new(),
            threads: 1,
            pool: None,
            worker: Worker::default(),
        }
    }
}

impl FrameDecoder {
    /// Decode up to `threads` pictures at a time; 0: as suits the machine.
    pub fn set_threads(&mut self, threads: usize) {
        self.threads = match threads {
            0 => std::thread::available_parallelism().map_or(1, |n| if n.get() > 1 { n.get() + 2 } else { 1 }),
            n => n,
        }
        .min(MAX_THREADS);
        self.pool = None;
    }

    fn picture(&mut self, h: &FrameHeader) -> Arc<Picture> {
        let fits = |p: &Picture| p.width == h.width && p.height == h.height && p.format == h.format;
        self.pictures.retain(|p| Arc::strong_count(p) > 1 || fits(p));
        for p in self.pictures.iter_mut().filter(|p| fits(p)) {
            if let Some(free) = Arc::get_mut(p) {
                free.progress.restart();
                return p.clone();
            }
        }
        let p = Arc::new(Picture::new(h.width, h.height, h.format));
        self.pictures.push(p.clone());
        p
    }

    fn grid(&mut self, cols: usize, rows: usize) -> Arc<Grid> {
        self.grids.retain(|g| (g.cols, g.rows) == (cols, rows));
        if let Some(g) = self.grids.iter_mut().find_map(|g| Arc::get_mut(g).is_some().then_some(g)) {
            return g.clone();
        }
        let g = Arc::new(Grid::new(cols, rows));
        self.grids.push(g.clone());
        g
    }

    /// Decodes one frame (not a superframe). `None`: it is not shown.
    pub fn decode(&mut self, data: &[u8]) -> Result<Option<Output>> {
        // what a frame that turns out to be damaged changes counts for nothing
        let mut state = self.persistent.clone();
        let header = state.parse(data).map_err(|e| match e {
            Error::Eof => bad("truncated header"),
            e => e,
        })?;
        let (h, at) = match header {
            Header::Existing(i) => {
                let pic = self.slots[i as usize].clone().ok_or_else(|| bad("missing picture to show"))?;
                return Ok(Some(Output { pic, key: false, intra: false, color: self.color }));
            }
            Header::Frame(h, at) => (*h, at),
        };
        if h.width * h.height > MAX_PIXELS {
            return Err(Error::unsupported(format!("vp9: {}x{} is too large", h.width, h.height)));
        }
        let compressed = data.get(at..at + h.header_size).ok_or_else(|| bad("truncated header"))?;
        let mut rest = &data[at + h.header_size..];
        // (a frame needs some bytes: do not reserve memory for one that is not there)
        let (tile_rows, tile_cols) = (1 << h.tile_rows_log2, 1 << h.tile_cols_log2);
        if rest.len() < tile_rows * tile_cols * 5 - 4 {
            return Err(bad("truncated frame"));
        }
        let mut parts = Vec::new();
        for i in 0..tile_rows * tile_cols {
            let part = if i + 1 == tile_rows * tile_cols {
                rest
            } else {
                let (size, more) = rest.split_first_chunk::<4>().ok_or_else(|| bad("truncated frame"))?;
                let size = u32::from_be_bytes(*size) as usize;
                let part = more.get(..size).ok_or_else(|| bad("truncated tile"))?;
                rest = &more[size..];
                part
            };
            parts.push(part);
        }
        // references
        let mut refs: [Option<Reference>; 3] = Default::default();
        if !h.intra() {
            for (r, i) in refs.iter_mut().zip(h.ref_idx) {
                let pic = self.slots[i as usize].clone().ok_or_else(|| bad("missing reference picture"))?;
                *r = Reference::new(pic, &h);
            }
            if refs.iter().all(|r| r.is_none()) {
                return Err(bad("no reference picture of a usable size"));
            }
        }
        // probabilities
        let mut contexts = self.contexts.clone();
        let mut context = h.context as usize;
        if h.independent() {
            if h.key || h.error_resilient || h.reset_context == 3 {
                contexts = std::array::from_fn(|_| Probs::default());
            } else if h.reset_context == 2 {
                contexts[context] = Probs::default();
            }
            context = 0;
        }
        let mut probs = contexts[context].clone();
        let info = CompressedInfo {
            lossless: h.lossless(),
            intra: h.intra(),
            switchable_filter: h.filter == 4,
            compound_allowed: h.compound_allowed(),
            high_precision: h.high_precision,
        };
        let modes = probs.read_updates(&mut BoolDecoder::new(compressed)?, &info);

        // what the frame before leaves
        let (cols, rows) = (h.mi_cols(), h.mi_rows());
        let size = (h.width, h.height);
        let same_size = self.last_size == size;
        if !same_size || h.independent() || self.segments.len() != cols * rows {
            self.segments.clear();
            self.segments.resize(cols * rows, 0);
        }
        if self.new_segments.len() != cols * rows {
            self.new_segments = Shared::new(cols * rows);
        }
        if self.above.as_ref().is_none_or(|a| a.0 != cols) {
            self.above = Some((cols, Above::new(cols)));
        }
        let use_prev = same_size && self.last_shown && !h.error_resilient && !h.intra();
        let prev = self.last_grid.take().filter(|_| use_prev);
        let grid = self.grid(cols, rows);

        let mut tiles = std::mem::take(&mut self.tiles);
        tiles.resize_with(parts.len(), TileData::default);
        let mut counts = Box::<Counts>::default();
        let f = FrameContext {
            h: &h,
            modes,
            probs: &probs,
            grid: &grid,
            prev: prev.as_deref(),
            prev_segments: Some(&self.segments),
            segments: &self.new_segments,
            above: &self.above.as_ref().unwrap().1,
            usable: [true, refs[0].is_some(), refs[1].is_some(), refs[2].is_some()],
            quant: quantizers(&h),
            levels: filter_levels(&h),
        };
        for (i, part) in parts.iter().enumerate() {
            if let Err(e) = parse_tile(&f, part, i / tile_cols, i % tile_cols, &mut tiles[i], &mut counts) {
                self.tiles = tiles;
                return Err(e);
            }
        }

        // the frame is good: its effects on the next
        if !h.error_resilient && !h.parallel {
            let mut p = contexts[context].clone();
            let factor = if !h.intra() && self.last_key { 128 } else { 112 };
            p.adapt_coefs(&counts, factor);
            if h.intra() {
                (p.tx, p.skip) = (probs.tx, probs.skip);
            } else {
                p.adapt_others(&counts, h.filter == 4, modes.tx_mode == 4, h.high_precision);
            }
            probs = p;
        }
        if h.refresh_context {
            contexts[context] = probs;
        }
        self.contexts = contexts;
        self.persistent = state;
        self.last_key = h.key;
        self.last_size = size;
        self.last_shown = h.show;
        self.last_grid = Some(grid.clone());
        if h.seg.enabled && h.seg.update_map {
            self.segments.copy_from_slice(self.new_segments.get_mut());
        }
        if h.color.is_some() {
            self.color = h.color;
        }
        let pic = self.picture(&h);
        for (i, s) in self.slots.iter_mut().enumerate() {
            if h.refresh >> i & 1 == 1 {
                *s = Some(pic.clone());
                self.persistent.sizes[i] = Some(size);
            }
        }
        let out = Output { pic: pic.clone(), key: h.key, intra: h.intra(), color: self.color };
        let shown = h.show;
        self.start(Job { header: Arc::new(h), grid, tiles, pic, refs });
        Ok(shown.then_some(out))
    }

    fn start(&mut self, mut job: Job) {
        if self.threads > 1 && self.pool.is_none() {
            let pool = Pool::new(self.threads);
            match pool.size() {
                0 => self.threads = 1,
                _ => self.pool = Some(pool),
            }
        }
        match &self.pool {
            Some(p) => self.tiles = p.submit(job).unwrap_or_default(),
            None => {
                self.worker.run(&job);
                self.tiles = std::mem::take(&mut job.tiles);
            }
        }
    }

    /// Waits for the pictures under way.
    pub fn finish(&self) {
        if let Some(p) = &self.pool {
            p.finish();
        }
    }

    /// The blocks of the last frame, for tools. Wait for the frame first.
    pub fn blocks(&self) -> Option<&Grid> {
        self.last_grid.as_deref()
    }

    /// Forgets the stream.
    pub fn reset(&mut self) {
        self.finish();
        let threads = self.threads;
        let pool = self.pool.take();
        *self = FrameDecoder { threads, pool, ..FrameDecoder::default() };
    }
}

/// The pixel format of a picture.
pub fn pixel_format(p: &Picture, rgb: bool) -> Result<PixelFormat> {
    use PixelFormat::*;
    let f = p.format;
    let by_depth = match (f.sub_x, f.sub_y) {
        (1, 1) => [Yuv420p, Yuv420p10le, Yuv420p12le],
        (1, 0) => [Yuv422p, Yuv422p10le, Yuv422p12le],
        (0, 1) => [Yuv440p, Yuv440p10le, Yuv440p12le],
        _ if rgb => [Gbrp, Gbrp10le, Gbrp12le],
        _ => [Yuv444p, Yuv444p10le, Yuv444p12le],
    };
    Ok(by_depth[(f.bit_depth as usize - 8) / 2])
}

/// The planes of a finished picture, lent.
pub fn planes(pic: &Arc<Picture>) -> Vec<Plane> {
    pic.progress.wait(DONE);
    (0..3)
        .map(|i| {
            let (w, h) = pic.plane_size(i);
            let stride = pic.strides[i];
            match &pic.samples {
                Samples::Eight(p) => {
                    let len = stride * (h - 1) + w;
                    // whole rows, so that every reader finds the last one complete
                    let len = len.next_multiple_of(stride).min(p[i].len());
                    // SAFETY: the picture is finished, and not written again while somebody holds it.
                    let data = unsafe { fffmpeg_core::Samples::lent(p[i].ptr(), len, pic.clone()) };
                    Plane { data, stride }
                }
                Samples::High(p) if cfg!(target_endian = "little") => {
                    // SAFETY: as above; samples without padding, as the bytes they are made of.
                    let data = unsafe { fffmpeg_core::Samples::lent(p[i].ptr().cast(), stride * h * 2, pic.clone()) };
                    Plane { data, stride: stride * 2 }
                }
                Samples::High(p) => {
                    // SAFETY: as above.
                    let s = unsafe { p[i].slice(0, stride * h) };
                    Plane { data: s.iter().flat_map(|v| v.to_le_bytes()).collect(), stride: stride * 2 }
                }
            }
        })
        .collect()
}

/// VP9 for the pipeline.
pub struct Vp9Decoder {
    frames: FrameDecoder,
    /// Decodes the alpha beside the pictures. There is one if the decoder was asked for as
    /// `libvpx-vp9`, which gives one picture for a packet at most, too.
    alpha: Option<FrameDecoder>,
    out: VecDeque<(VideoFrame, Vec<Arc<Picture>>)>,
    color: ColorInfo,
    sar: Rational,
    eof: bool,
}

impl Vp9Decoder {
    pub fn new(params: &CodecParameters, threads: usize) -> Vp9Decoder {
        let mut frames = FrameDecoder::default();
        frames.set_threads(threads);
        Vp9Decoder { frames, alpha: None, out: VecDeque::new(), color: params.color, sar: params.sar, eof: false }
    }

    fn output(&mut self, o: Output, alpha: Option<Output>, packet: &Packet) -> Result<()> {
        let mut color = self.color;
        let mut rgb = false;
        if let Some((space, full)) = o.color {
            color.range = if full { ColorRange::Full } else { ColorRange::Limited };
            rgb = space == 7;
            match space {
                1 => color.matrix = ColorMatrix::Bt601,
                2 => color.matrix = ColorMatrix::Bt709,
                3 => color.matrix = ColorMatrix::Smpte170m,
                5 => color.matrix = ColorMatrix::Bt2020,
                _ => {}
            }
        }
        let mut format = pixel_format(&o.pic, rgb)?;
        let same_size = |a: &Output| (a.pic.width, a.pic.height) == (o.pic.width, o.pic.height);
        let alpha = alpha.filter(|a| format == PixelFormat::Yuv420p && a.pic.format.bit_depth == 8 && same_size(a));
        if alpha.is_some() {
            format = PixelFormat::Yuva420p;
        }
        let mut f = VideoFrame::new(format, 0, 0);
        (f.width, f.height) = (o.pic.width, o.pic.height);
        f.planes = Vec::new();
        f.pts = packet.pts.or(packet.dts);
        f.duration = packet.duration;
        if packet.time_base.num != 0 && packet.time_base.den != 0 {
            f.time_base = packet.time_base;
        }
        f.key = o.key;
        f.pict_type = if o.intra { PictureType::I } else { PictureType::P };
        f.color = color;
        f.sar = self.sar;
        self.out.push_back((f, std::iter::once(o.pic).chain(alpha.map(|a| a.pic)).collect()));
        Ok(())
    }
}

impl Decoder for Vp9Decoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        self.eof = false;
        let mut result = Ok(());
        let mut last = None;
        for part in split_superframe(&packet.data) {
            match self.frames.decode(part) {
                Ok(Some(o)) if self.alpha.is_some() => last = Some(o),
                Ok(Some(o)) => self.output(o, None, packet)?,
                Ok(None) => {}
                Err(e) => result = result.and(Err(e)),
            }
        }
        if let Some(frames) = &mut self.alpha {
            let mut alpha = None;
            for part in packet.alpha.iter().flat_map(|a| split_superframe(a)) {
                match frames.decode(part) {
                    Ok(o) => alpha = o.or(alpha),
                    Err(e) => result = result.and(Err(e)),
                }
            }
            if let Some(o) = last {
                self.output(o, alpha, packet)?;
            }
        }
        result
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        // a frame in the making is worth waiting for only at the end, or when enough others are
        let ready = self.eof || self.out.len() > self.frames.threads || self.frames.threads == 1;
        let next = self.out.front().is_some_and(|(_, p)| ready || p.iter().all(|p| p.progress.finished()));
        match next.then(|| self.out.pop_front()).flatten() {
            Some((mut f, pic)) => {
                f.planes = planes(&pic[0]);
                if let Some(alpha) = pic.get(1) {
                    f.planes.extend(planes(alpha).drain(..1));
                }
                Ok(Frame::Video(f))
            }
            None if self.eof => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }

    fn flush(&mut self) -> Result<()> {
        self.eof = true;
        Ok(())
    }

    fn reset(&mut self) {
        self.frames.reset();
        if let Some(a) = &mut self.alpha {
            a.reset();
        }
        self.out.clear();
        self.eof = false;
    }
}

/// [`make_decoder`] with alpha: the factory of `libfffvp9`.
pub fn make_library_decoder(params: &CodecParameters, opts: &Options) -> Result<Box<dyn Decoder>> {
    let threads = opts.get("threads").and_then(|v| v.parse().ok()).unwrap_or(0);
    let mut d = Vp9Decoder::new(params, threads);
    let mut alpha = FrameDecoder::default();
    alpha.set_threads(threads);
    d.alpha = Some(alpha);
    Ok(Box::new(d))
}

/// Factory with the signature the registry expects.
///
/// Option `threads`: pictures decoded at a time; 0 or absent: as suits the machine.
pub fn make_decoder(params: &CodecParameters, opts: &Options) -> Result<Box<dyn Decoder>> {
    let threads = opts.get("threads").and_then(|v| v.parse().ok()).unwrap_or(0);
    Ok(Box::new(Vp9Decoder::new(params, threads)))
}
