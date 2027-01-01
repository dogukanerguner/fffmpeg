//! From packets to frames: headers, probabilities, reference pictures and output (sections 6.1, 8.1,
//! 8.4, 8.10 and annex B).
use crate::block::Grid;
use crate::boolcoder::BoolDecoder;
use crate::header::{split_superframe, FrameHeader, Header, Persistent};
use crate::parse::{Above, Segments};
use crate::picture::{Picture, Samples, DONE};
use crate::probs::{CompressedInfo, Probs};
use crate::recon::{Adaptation, Job, Parts, Reference, Verdict, Worker};
use crate::thread::Pool;
use crate::watch;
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

/// What the next frame starts from.
#[derive(Clone)]
struct State {
    persistent: Persistent,
    contexts: Arc<[Probs; 4]>,
    /// The frame that says what one of the contexts is from now on, once it is read.
    adapting: Option<(Arc<Verdict>, usize)>,
    slots: [Option<Arc<Picture>>; 8],
    /// Colour as the last frame that said so has it.
    color: Option<(u8, bool)>,
    last_key: bool,
    /// The frame before: its size, whether it was shown, and its blocks.
    last_size: (usize, usize),
    last_shown: bool,
    last_grid: Option<Arc<Grid>>,
    /// The segment of every block, as last said; `None`: all 0.
    segments: Option<Arc<Segments>>,
}

impl Default for State {
    fn default() -> Self {
        State {
            persistent: Persistent::default(),
            contexts: Arc::new(std::array::from_fn(|_| Probs::default())),
            adapting: None,
            slots: Default::default(),
            color: None,
            last_key: false,
            last_size: (0, 0),
            last_shown: false,
            last_grid: None,
            segments: None,
        }
    }
}

/// A frame that was accepted.
struct Accepted {
    /// `None`: it is not shown.
    output: Option<Output>,
    /// Comes later if its tiles are still being read. If it is bad, the frame and all that followed do
    /// not count.
    verdict: Arc<Verdict>,
}

/// Decodes frames to pictures.
pub struct FrameDecoder {
    state: State,
    pictures: Vec<Arc<Picture>>,
    grids: Vec<Arc<Grid>>,
    threads: usize,
    pool: Option<Pool>,
    worker: Worker,
}

impl Default for FrameDecoder {
    fn default() -> Self {
        FrameDecoder {
            state: State::default(),
            pictures: Vec::new(),
            grids: Vec::new(),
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
                free.restart();
                return p.clone();
            }
        }
        let p = Arc::new(Picture::new(h.width, h.height, h.format));
        self.pictures.push(p.clone());
        p
    }

    fn grid(&mut self, cols: usize, rows: usize) -> Arc<Grid> {
        self.grids.retain(|g| (g.cols, g.rows) == (cols, rows));
        for g in &mut self.grids {
            if let Some(free) = Arc::get_mut(g) {
                free.restart();
                return g.clone();
            }
        }
        let g = Arc::new(Grid::new(cols, rows));
        self.grids.push(g.clone());
        g
    }

    /// Decodes one frame (not a superframe), for tools. `None`: it is not shown. Says nothing of tiles that
    /// end too early.
    pub fn decode(&mut self, data: &[u8]) -> Result<Option<Output>> {
        self.frame(data, true).map(|a| a.output)
    }

    /// Decodes one frame. `wait`: until it is certain that it is good.
    fn frame(&mut self, data: &[u8], wait: bool) -> Result<Accepted> {
        // what a frame that turns out to be damaged changes counts for nothing
        if let Some((verdict, i)) = self.state.adapting.take() {
            // (if that one was bad, whoever did not wait will do all from there on again)
            if let Some(probs) = verdict.wait()? {
                Arc::make_mut(&mut self.state.contexts)[i] = (*probs).clone();
            }
        }
        let mut state = self.state.persistent.clone();
        let header = state.parse(data).map_err(|e| match e {
            Error::Eof => bad("truncated header"),
            e => e,
        })?;
        let (h, at) = match header {
            Header::Existing(i) => {
                let pic = self.state.slots[i as usize].clone().ok_or_else(|| bad("missing picture to show"))?;
                let output = Some(Output { pic, key: false, intra: false, color: self.state.color });
                return Ok(Accepted { output, verdict: Verdict::fine() });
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
        let mut tiles = Vec::new();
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
            let start = part.as_ptr() as usize - data.as_ptr() as usize;
            tiles.push(start..start + part.len());
        }
        // references
        let mut refs: [Option<Reference>; 3] = Default::default();
        if !h.intra() {
            for (r, i) in refs.iter_mut().zip(h.ref_idx) {
                let pic = self.state.slots[i as usize].clone().ok_or_else(|| bad("missing reference picture"))?;
                *r = Reference::new(pic, &h);
            }
            if refs.iter().all(|r| r.is_none()) {
                return Err(bad("no reference picture of a usable size"));
            }
        }
        // probabilities
        let mut contexts = self.state.contexts.clone();
        let mut context = h.context as usize;
        if h.independent() {
            if h.key || h.error_resilient || h.reset_context == 3 {
                contexts = Arc::new(std::array::from_fn(|_| Probs::default()));
            } else if h.reset_context == 2 {
                Arc::make_mut(&mut contexts)[context] = Probs::default();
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
        let last = &self.state;
        let (cols, rows) = (h.mi_cols(), h.mi_rows());
        let size = (h.width, h.height);
        let same_size = last.last_size == size;
        let prev_segments = last.segments.clone().filter(|_| same_size && !h.independent());
        let use_prev = same_size && last.last_shown && !h.error_resilient && !h.intra();
        let prev = last.last_grid.clone().filter(|_| use_prev);
        let last_key = last.last_key;

        let adaptation = (h.refresh_context && !h.error_resilient && !h.parallel).then(|| Adaptation {
            from: contexts[context].clone(),
            coef_factor: if !h.intra() && last_key { 128 } else { 112 },
        });
        if h.refresh_context && adaptation.is_none() {
            Arc::make_mut(&mut contexts)[context] = probs.clone();
        }
        self.start_pool();
        // Columns of tiles side by side; if the next frame waits for the probabilities, reading first. Where
        // there is little to read, pictures side by side wait less for each other than the parts of one.
        let much = data.len() > h.width * h.height / 64;
        let (parts, ahead) = match &self.pool {
            Some(_) if adaptation.is_some() => (tile_cols, true),
            Some(_) if much => (tile_cols, false),
            Some(p) => (if p.size() < 8 { 1 } else { 2 }, false),
            None => (1, false),
        };
        let parts = parts.min(tile_cols).min(self.threads);
        let verdict = Arc::<Verdict>::default();
        let segments = (h.seg.enabled && h.seg.update_map).then(|| Arc::new(Segments::new(cols * rows)));
        let grid = self.grid(cols, rows);
        let pic = self.picture(&h);

        // what it leaves itself if it is good
        let old = (wait || self.pool.is_none()).then(|| self.state.clone());
        let s = &mut self.state;
        s.contexts = contexts;
        s.adapting = adaptation.is_some().then(|| (verdict.clone(), context));
        s.persistent = state;
        s.last_key = h.key;
        s.last_size = size;
        s.last_shown = h.show;
        s.last_grid = Some(grid.clone());
        s.segments = segments.clone().or_else(|| prev_segments.clone());
        if h.color.is_some() {
            s.color = h.color;
        }
        for (i, slot) in s.slots.iter_mut().enumerate() {
            if h.refresh >> i & 1 == 1 {
                *slot = Some(pic.clone());
                s.persistent.sizes[i] = Some(size);
            }
        }
        let output = h.show.then(|| Output { pic: pic.clone(), key: h.key, intra: h.intra(), color: s.color });
        let job = Job {
            modes,
            probs,
            data: data.to_vec(),
            tiles,
            above: Above::new(cols),
            grid,
            prev,
            prev_segments,
            segments,
            pic,
            refs,
            adaptation,
            ahead,
            parts: Parts::new(parts),
            verdict: verdict.clone(),
            number: watch::job(),
            header: Arc::new(h),
        };
        match &self.pool {
            Some(p) => p.submit(job),
            None => self.worker.run(&job, 0),
        }
        if let Some(old) = old {
            verdict.known().inspect_err(|_| self.state = old)?;
        }
        Ok(Accepted { output, verdict })
    }

    fn start_pool(&mut self) {
        if self.threads > 1 && self.pool.is_none() {
            let pool = Pool::new(self.threads);
            match pool.size() {
                0 => self.threads = 1,
                _ => self.pool = Some(pool),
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
        self.state.last_grid.as_deref()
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
    pic.watch.iter().for_each(|w| w.finished());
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

/// A frame for the pipeline, and its pictures (the second has the alpha).
type Shown = (VideoFrame, Vec<Arc<Picture>>);

/// What comes of a frame, besides a picture.
enum Said {
    Accepted(Arc<Verdict>),
    Refused(Error),
}

/// What comes of a packet.
#[derive(Default)]
struct Work {
    shown: Vec<Shown>,
    frames: Vec<Said>,
}

impl Work {
    fn verdicts(&self) -> impl Iterator<Item = &Arc<Verdict>> {
        self.frames.iter().filter_map(|f| match f {
            Said::Accepted(v) => Some(v),
            Said::Refused(_) => None,
        })
    }

    /// The errors, once all verdicts are there: one of each frame that was refused or has a tile that ends
    /// too early.
    fn errors(self) -> impl Iterator<Item = Error> {
        self.frames.into_iter().filter_map(|f| match f {
            Said::Accepted(v) => v.overrun(),
            Said::Refused(e) => Some(e),
        })
    }
}

/// A packet whose frames are being read.
struct Pending {
    packet: Packet,
    /// What it started from.
    before: State,
    alpha_before: Option<State>,
    /// What comes of it if all frames up to its last are good.
    work: Work,
}

/// VP9 for the pipeline.
///
/// With several threads it goes on with the next packet before it is known whether all tiles of a frame
/// can be read. If they cannot, which is rare, everything from that packet on is decoded once more,
/// one frame after the other, so that the result does not depend on the number of threads.
pub struct Vp9Decoder {
    frames: FrameDecoder,
    /// Decodes the alpha beside the pictures. There is one if the decoder was asked for as
    /// `libvpx-vp9`, which gives one picture for a packet at most, too.
    alpha: Option<FrameDecoder>,
    pending: VecDeque<Pending>,
    out: VecDeque<Shown>,
    errors: VecDeque<Error>,
    color: ColorInfo,
    sar: Rational,
    eof: bool,
}

impl Vp9Decoder {
    pub fn new(params: &CodecParameters, threads: usize) -> Vp9Decoder {
        let mut frames = FrameDecoder::default();
        frames.set_threads(threads);
        Vp9Decoder {
            frames,
            alpha: None,
            pending: VecDeque::new(),
            out: VecDeque::new(),
            errors: VecDeque::new(),
            color: params.color,
            sar: params.sar,
            eof: false,
        }
    }

    /// Decodes the frames of a packet; what it says of them is for `to`.
    fn packet(&mut self, packet: &Packet, wait: bool) -> Work {
        let mut to = Work::default();
        let mut last = None;
        for part in split_superframe(&packet.data) {
            match self.frames.frame(part, wait) {
                Ok(a) => {
                    to.frames.push(Said::Accepted(a.verdict));
                    match a.output {
                        Some(o) if self.alpha.is_some() => last = Some(o),
                        Some(o) => self.show(o, None, packet, &mut to),
                        None => {}
                    }
                }
                Err(e) => to.frames.push(Said::Refused(e)),
            }
        }
        if let Some(frames) = &mut self.alpha {
            let mut alpha = None;
            for part in packet.alpha.iter().flat_map(|a| split_superframe(a)) {
                match frames.frame(part, wait) {
                    Ok(a) => {
                        to.frames.push(Said::Accepted(a.verdict));
                        alpha = a.output.or(alpha);
                    }
                    Err(e) => to.frames.push(Said::Refused(e)),
                }
            }
            if let Some(o) = last {
                self.show(o, alpha, packet, &mut to);
            }
        }
        to
    }

    fn show(&self, o: Output, alpha: Option<Output>, packet: &Packet, to: &mut Work) {
        match self.output(o, alpha, packet) {
            Ok(s) => to.shown.push(s),
            Err(e) => to.frames.push(Said::Refused(e)),
        }
    }

    fn done(&mut self, mut work: Work) {
        self.out.extend(work.shown.drain(..));
        self.errors.extend(work.errors());
    }

    /// Passes on what is certain. `wait`: until the first packet is.
    fn settle(&mut self, mut wait: bool) {
        while let Some(p) = self.pending.front() {
            if wait {
                p.work.verdicts().for_each(|v| v.settled());
                wait = false;
            }
            let doubt = p.work.verdicts().map(|v| v.good()).find(|g| *g != Some(true));
            match doubt {
                Some(None) => return,
                Some(_) => return self.again(),
                None => {}
            }
            if let Some(p) = self.pending.pop_front() {
                self.done(p.work);
            }
        }
    }

    /// Decodes the packets from the first that is not certain on again, each frame once the one before is.
    fn again(&mut self) {
        let all = std::mem::take(&mut self.pending);
        self.frames.finish();
        if let Some(a) = &self.alpha {
            a.finish();
        }
        for (i, p) in all.into_iter().enumerate() {
            if i == 0 {
                self.frames.state = p.before;
                if let (Some(a), Some(s)) = (&mut self.alpha, p.alpha_before) {
                    a.state = s;
                }
            }
            drop(p.work);
            let work = self.packet(&p.packet, true);
            self.done(work);
        }
    }

    fn output(&self, o: Output, alpha: Option<Output>, packet: &Packet) -> Result<Shown> {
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
        Ok((f, std::iter::once(o.pic).chain(alpha.map(|a| a.pic)).collect()))
    }
}

impl Decoder for Vp9Decoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        self.eof = false;
        if self.frames.threads == 1 {
            let work = self.packet(packet, true);
            self.done(work);
        } else {
            let (before, alpha_before) = (self.frames.state.clone(), self.alpha.as_ref().map(|a| a.state.clone()));
            let work = self.packet(packet, false);
            self.pending.push_back(Pending { packet: packet.clone(), before, alpha_before, work });
            self.settle(false);
        }
        // (maybe that of an earlier packet)
        self.errors.pop_front().map_or(Ok(()), Err)
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        self.settle(false);
        // a frame in the making is worth waiting for only at the end, or when enough others are
        let lead = self.out.len() + self.pending.iter().map(|p| p.work.shown.len()).sum::<usize>();
        let wait = self.eof || lead > self.frames.threads || self.frames.threads == 1;
        while wait && self.out.is_empty() && self.errors.is_empty() && !self.pending.is_empty() {
            self.settle(true);
        }
        let next = self.out.front().is_some_and(|(_, p)| wait || p.iter().all(|p| p.progress.finished()));
        match next.then(|| self.out.pop_front()).flatten() {
            Some((mut f, pic)) => {
                f.planes = planes(&pic[0]);
                if let Some(alpha) = pic.get(1) {
                    f.planes.extend(planes(alpha).drain(..1));
                }
                Ok(Frame::Video(f))
            }
            None => Err(match self.errors.pop_front() {
                Some(e) => e,
                None if self.eof => Error::Eof,
                None => Error::Again,
            }),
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
        self.pending.clear();
        self.out.clear();
        self.errors.clear();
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
