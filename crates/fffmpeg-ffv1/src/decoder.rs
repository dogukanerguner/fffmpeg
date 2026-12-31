//! The decoder.
use crate::config::{crc, Config, QuantSet};
use crate::golomb::{fold, BitReader, VlcState, LOG2_RUN};
use crate::line::{few_steps, kernels, predict, Cell, PlaneAt, Rect, Rows, Sample, States, Stream, LEFT};
use crate::range::{Context, Ones, RangeDecoder, Transitions, DEFAULT_ONE, FAST, FRESH};
use crate::simd;
use fffmpeg_core::{
    flog, CodecParameters, ColorMatrix, ColorRange, Decoder, Error, Frame, Options, Packet, PictureType, PixelFormat,
    Rational, Result, VideoFrame,
};
use rayon::prelude::*;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

/// Upper limit for the pictures decoded together, in bytes.
const MAX_BATCH: usize = 128 << 20;

/// So many frames are decoded together at the start, so that the first one comes soon.
const FIRST_BATCH: usize = 6;

/// Decoder factory registered for [`fffmpeg_core::CodecId::Ffv1`].
pub fn make_decoder(params: &CodecParameters, opts: &Options) -> Result<Box<dyn Decoder>> {
    Ok(Box::new(Ffv1Decoder::new(params, opts)?))
}

pub struct Ffv1Decoder {
    params: CodecParameters,
    /// From the configuration record or, in old versions, from the last key frame.
    stream: Option<Arc<Stream>>,
    /// The parameters come with the key frames.
    in_band: bool,
    /// The slices after the last frame decoded.
    chains: Vec<Chain>,
    waiting: Vec<Waiting>,
    /// Frames to decode together: the limit for now, and what it becomes after this batch.
    batch: usize,
    soon: usize,
    most: usize,
    parallel: bool,
    pool: Option<rayon::ThreadPool>,
    /// Source of the pixels of broken slices.
    last: Option<VideoFrame>,
    queue: VecDeque<Result<Frame>>,
    flushed: bool,
}

/// A packet to be decoded.
struct Waiting {
    data: Vec<u8>,
    slices: Vec<std::ops::Range<usize>>,
    key: bool,
    stream: Arc<Stream>,
    pts: Option<i64>,
    duration: i64,
    time_base: Rational,
}

/// What a slice hands on to the slice at its place in the next frame.
#[derive(Default)]
struct Chain {
    /// Position and quantisation table sets; `None` while nothing can be decoded.
    head: Option<(Cell, [usize; 3])>,
    states: Vec<States>,
}

/// A decoded slice: for each plane of the frame its area in it and the bytes.
struct Piece {
    rect: Rect,
    planes: Vec<Vec<u8>>,
    sar: Rational,
}

/// Numbers of a run of frames and of a slice, and what the slice needs to know.
type Job = (usize, usize, Chain);

impl Ffv1Decoder {
    pub fn new(params: &CodecParameters, opts: &Options) -> Result<Ffv1Decoder> {
        if params.width == 0 || params.height == 0 || params.width > 65535 || params.height > 65535 {
            return Err(Error::invalid(format!("ffv1: invalid picture size {}x{}", params.width, params.height)));
        }
        let mut stream = None;
        if !params.extradata.is_empty() {
            let c = Config::from_extradata(&params.extradata)?;
            let format = c.pixel_format()?;
            stream = Some(Arc::new(Stream::new(c, format, params.width, params.height)));
        }
        let threads = opts.get_or("threads", 0usize);
        let workers = if threads == 0 { rayon::current_num_threads() } else { threads };
        Ok(Ffv1Decoder {
            params: params.clone(),
            in_band: stream.is_none(),
            stream,
            chains: Vec::new(),
            waiting: Vec::new(),
            batch: 1,
            soon: FIRST_BATCH,
            most: FIRST_BATCH,
            parallel: workers > 1,
            pool: (threads > 1).then(|| rayon::ThreadPoolBuilder::new().num_threads(threads).build().ok()).flatten(),
            last: None,
            queue: VecDeque::new(),
            flushed: false,
        })
    }

    /// Find out what is needed to decode the packet later.
    fn take(&mut self, packet: Packet) -> Result<()> {
        let data = packet.data;
        if data.len() < 2 {
            return Err(Error::invalid("ffv1: packet too short"));
        }
        let plain = Transitions::new(&DEFAULT_ONE);
        let mut r = RangeDecoder::new(&data);
        let key = r.get(&plain, &mut 128);
        if key && self.in_band {
            let c = Config::read(&mut r, &plain)?;
            if c.version >= 3 {
                return Err(Error::invalid("ffv1: configuration record missing"));
            }
            if self.stream.as_ref().is_none_or(|s| s.config != c) {
                let format = c.pixel_format()?;
                self.stream = Some(Arc::new(Stream::new(c, format, self.params.width, self.params.height)));
            }
        }
        let Some(stream) = self.stream.clone() else {
            return Err(Error::invalid("ffv1: no key frame yet"));
        };
        let whole = 0..data.len();
        let slices = if stream.config.version < 3 { vec![whole] } else { find_slices(&stream.config, &data)? };
        if self.parallel {
            let threads = rayon::current_num_threads();
            let size = stream.format.image_size(stream.width, stream.height).max(1);
            // Groups of pictures can be decoded side by side. Collect whole ones, as many as
            // it takes to give the threads equal shares.
            let jobs: usize = self.waiting.iter().filter(|f| f.key).map(|f| f.slices.len()).sum();
            if key && self.waiting.len() >= FIRST_BATCH && jobs >= 8 * threads {
                self.decode_waiting();
            }
            self.batch = self.soon.min(MAX_BATCH / size).max(1);
            self.most = (2 * threads).max(24);
        }
        self.waiting.push(Waiting {
            data,
            slices,
            key,
            stream,
            pts: packet.pts.or(packet.dts),
            duration: packet.duration,
            time_base: packet.time_base,
        });
        Ok(())
    }

    fn decode_waiting(&mut self) {
        let frames = std::mem::take(&mut self.waiting);
        self.soon = (2 * self.soon).min(self.most);
        // one job for each run of dependent frames and each slice
        let mut runs: Vec<std::ops::Range<usize>> = Vec::new();
        for (i, f) in frames.iter().enumerate() {
            match runs.last_mut() {
                Some(run) if !f.key => run.end = i + 1,
                _ => runs.push(i..i + 1),
            }
        }
        let mut jobs = Vec::new();
        for (n, run) in runs.iter().enumerate() {
            let slices = frames[run.clone()].iter().map(|f| f.slices.len()).max().unwrap_or(0);
            for i in 0..slices {
                let chain = if n == 0 { self.chains.get_mut(i).map(std::mem::take) } else { None };
                jobs.push((n, i, chain.unwrap_or_default()));
            }
        }
        let work = |(n, i, mut chain): Job| {
            let pieces: Vec<Option<Piece>> = frames[runs[n].clone()]
                .iter()
                .map(|f| match f.slices.get(i) {
                    Some(at) => chain.decode(f, &f.data[at.clone()], i),
                    None => {
                        chain.head = None;
                        None
                    }
                })
                .collect();
            (n, pieces, chain)
        };
        let put_together = |(f, pieces): (&Waiting, Vec<Option<Piece>>)| (assemble(f, &pieces, None), pieces);
        let run_all = |parallel: bool| {
            let done: Vec<_> = if parallel {
                // The heaviest first, so that all threads finish at about the same time.
                let bytes = |&(n, i, _): &Job| -> usize {
                    frames[runs[n].clone()].iter().filter_map(|f| f.slices.get(i)).map(|s| s.len()).sum()
                };
                let mut order: Vec<(usize, usize, Job)> =
                    jobs.into_iter().enumerate().map(|(at, job)| (bytes(&job), at, job)).collect();
                order.sort_unstable_by_key(|o| std::cmp::Reverse(o.0));
                let queue = Mutex::new(order.into_iter());
                let take = || queue.lock().unwrap_or_else(|e| e.into_inner()).next();
                let worker = |_| std::iter::from_fn(take).map(|(_, at, job)| (at, work(job))).collect::<Vec<_>>();
                let threads = rayon::current_num_threads();
                let mut done: Vec<_> = (0..threads).into_par_iter().with_max_len(1).flat_map_iter(worker).collect();
                done.sort_unstable_by_key(|d| d.0);
                done.into_iter().map(|d| d.1).collect()
            } else {
                jobs.into_iter().map(work).collect()
            };
            let mut pieces: Vec<Vec<Option<Piece>>> = frames.iter().map(|_| Vec::new()).collect();
            let mut chains = Vec::new();
            for (n, slices, chain) in done {
                for (f, piece) in runs[n].clone().zip(slices) {
                    pieces[f].push(piece);
                }
                if n + 1 == runs.len() {
                    chains.push(chain);
                }
            }
            let out: Vec<_> = if parallel {
                frames.par_iter().zip(pieces).map(put_together).collect()
            } else {
                frames.iter().zip(pieces).map(put_together).collect()
            };
            (out, chains)
        };
        let (out, chains) = match &self.pool {
            Some(pool) => pool.install(|| run_all(true)),
            None => run_all(self.parallel),
        };
        self.chains = chains;
        for (i, (f, (mut frame, pieces))) in frames.iter().zip(out).enumerate() {
            let broken = pieces.iter().filter(|p| p.is_none()).count();
            if broken == pieces.len() {
                self.queue.push_back(Err(Error::invalid("ffv1: no slice of the frame can be decoded")));
                continue;
            }
            if broken > 0 {
                flog::warning("ffv1", &format!("{broken} of {} slices are damaged", pieces.len()));
                let before = self.queue.iter().rev().find_map(|f| match f {
                    Ok(Frame::Video(f)) if i > 0 => Some(f.clone()),
                    _ => None,
                });
                let base = before.or(self.last.take()).filter(|l| (l.format, l.width) == (frame.format, frame.width));
                frame = assemble(f, &pieces, base);
            }
            frame.color = self.params.color;
            if !frame.format.is_yuv() {
                // (the marks of such a file say what the samples are, not how to make YUV of them)
                (frame.color.range, frame.color.matrix) = (ColorRange::Unspecified, ColorMatrix::Unspecified);
            }
            if self.params.sar.num > 0 && self.params.sar != Rational::new(1, 1) {
                frame.sar = self.params.sar;
            }
            if i + 1 == frames.len() {
                self.last = Some(frame.clone());
            }
            self.queue.push_back(Ok(Frame::Video(frame)));
        }
    }
}

/// The slices of a frame, found from the end by the sizes in their footers.
fn find_slices(c: &Config, data: &[u8]) -> Result<Vec<std::ops::Range<usize>>> {
    let footer = if c.crc { 8 } else { 3 };
    let mut slices = Vec::new();
    let mut end = data.len();
    while end > 0 {
        let size = end
            .checked_sub(footer)
            .map(|at| u32::from_be_bytes([0, data[at], data[at + 1], data[at + 2]]) as usize + footer)
            .filter(|&n| n <= end && slices.len() < (c.h_slices * c.v_slices) as usize)
            .ok_or_else(|| Error::invalid("ffv1: broken slice sizes"))?;
        slices.push(end - size..end);
        end -= size;
    }
    slices.reverse();
    Ok(slices)
}

/// Position, quantisation table sets and pixel aspect ratio of a slice; `None` if they
/// make no sense.
fn slice_header(s: &Stream, r: &mut RangeDecoder) -> Option<(Cell, [usize; 3], Rational)> {
    let c = &s.config;
    let mut sets = [0; 3];
    if c.version < 3 {
        return Some((Cell { x: 0, y: 0, w: 1, h: 1 }, sets, Rational::new(0, 1)));
    }
    let mut state = FRESH;
    let mut get = || r.get_unsigned(&s.custom, &mut state);
    let cell = Cell { x: get(), y: get(), w: get().wrapping_add(1), h: get().wrapping_add(1) };
    let inside = |at: u32, n: u32, all: u32| n > 0 && at < all && n <= all - at;
    if !inside(cell.x, cell.w, c.h_slices) || !inside(cell.y, cell.h, c.v_slices) {
        return None;
    }
    for set in &mut sets[..c.context_sets()] {
        *set = get() as usize;
        if *set >= c.sets.len() {
            return None;
        }
    }
    get(); // interlaced or not
    Some((cell, sets, Rational::new(get() as i64, get() as i64)))
}

/// What a stream says about itself.
#[derive(Clone, Debug, PartialEq)]
pub struct Description {
    /// ffmpeg's name of the pixel format, which can be one that [`Ffv1Decoder`] delivers
    /// in another arrangement (`gbrp16le` as `rgb48le`).
    pub pix_fmt: &'static str,
    pub bits: u32,
    pub rgb: bool,
    /// Pixel aspect ratio, if the first packet has one.
    pub sar: Option<(i64, i64)>,
}

/// Look into the configuration record and the first packet (which may be missing).
pub fn describe(params: &CodecParameters, first: &[u8]) -> Option<Description> {
    let plain = Transitions::new(&DEFAULT_ONE);
    let mut r = RangeDecoder::new(first);
    let key = r.get(&plain, &mut 128);
    let config = if params.extradata.is_empty() {
        Config::read(&mut r, &plain).ok()?
    } else {
        Config::from_extradata(&params.extradata).ok()?
    };
    let format = config.pixel_format().ok()?;
    let s = Stream::new(config, format, params.width, params.height);
    let head = if key { slice_header(&s, &mut r) } else { None };
    Some(Description {
        pix_fmt: match format {
            PixelFormat::Rgb48le => "gbrp16le",
            PixelFormat::Rgba64le => "gbrap16le",
            f => f.name(),
        },
        bits: s.config.bits,
        rgb: s.config.rgb,
        sar: head.map(|h| (h.2.num, h.2.den)).filter(|s| s.0 > 0 && s.1 > 0),
    })
}

impl Chain {
    fn decode(&mut self, f: &Waiting, data: &[u8], index: usize) -> Option<Piece> {
        let head = self.head.take();
        let s = &*f.stream;
        let c = &s.config;
        let mut body = data;
        if c.version >= 3 {
            if c.crc && crc(data) != 0 {
                return None;
            }
            body = &data[..data.len() - if c.crc { 8 } else { 3 }];
        }
        let mut r = RangeDecoder::new(body);
        if index == 0 {
            r.get(&s.plain, &mut 128);
            if f.key && c.version < 3 {
                Config::read(&mut r, &s.plain).ok()?;
            }
        }
        let (cell, sets, sar) = slice_header(s, &mut r)?;
        if f.key {
            self.states = sets[..c.context_sets()].iter().map(|&set| States::fresh(c, set)).collect();
        } else if head != Some((cell, sets)) {
            return None;
        }
        let rect = cell.rect(c, s.width, s.height);
        let mut source = match c.coder {
            0 => {
                let n = r.finish((c.version >= 3).then_some(&s.custom));
                Source::Golomb(BitReader::new(body.get(n..)?))
            }
            _ => Source::Range(r),
        };
        let planes = match (c.rgb, s.narrow()) {
            (false, true) => self.planes::<i16>(s, &sets, &mut source, &rect),
            (false, false) => self.planes::<i32>(s, &sets, &mut source, &rect),
            (true, true) => self.rgb::<i16>(s, &sets, &mut source, &rect),
            (true, false) => self.rgb::<i32>(s, &sets, &mut source, &rect),
        };
        if let Source::Range(r) = &source {
            // Reading on far behind the end means that the data is not what it seems.
            if r.consumed() > body.len() + 8 {
                return None;
            }
        }
        self.head = Some((cell, sets));
        Some(Piece { rect, planes, sar })
    }

    fn planes<S: Sample>(&mut self, s: &Stream, sets: &[usize; 3], source: &mut Source, rect: &Rect) -> Vec<Vec<u8>> {
        let bits = s.config.bits;
        let at = s.planes(rect);
        let mut out = vec![Vec::new(); s.format.desc().planes as usize];
        for p in at {
            let PlaneAt { step, area: Rect { w, h, .. }, .. } = p;
            let bytes = if bits > 8 { 2 } else { 1 };
            let stride = w * step * bytes;
            let out = &mut out[p.plane];
            out.resize(stride * h, 0);
            if w * h == 0 {
                continue;
            }
            let mut line = LineDecoder::new(s, sets[p.contexts], w);
            let mut rows = Rows::<S>::new(w);
            for dst in out.chunks_exact_mut(stride) {
                let (row, above, second) = rows.next();
                line.line(source, &mut self.states[p.contexts], (row, above, second), bits);
                let src = &row[LEFT..LEFT + w];
                match (bits, step) {
                    (..=8, 1) => dst.iter_mut().zip(src).for_each(|(d, v)| *d = v.int() as u8),
                    (..=8, _) => {
                        dst[p.offset..].iter_mut().step_by(step).zip(src).for_each(|(d, v)| *d = v.int() as u8)
                    }
                    _ => {
                        let dst = dst.as_chunks_mut::<2>().0;
                        dst.iter_mut().zip(src).for_each(|(d, v)| *d = (v.int() as u16).to_le_bytes());
                    }
                }
            }
        }
        out
    }

    fn rgb<S: Sample>(&mut self, s: &Stream, sets: &[usize; 3], source: &mut Source, rect: &Rect) -> Vec<Vec<u8>> {
        let c = &s.config;
        let (Rect { w, h, .. }, n) = (*rect, 3 + c.alpha as usize);
        let ([g, b, r, a], size) = s.rgb_layout();
        let order = s.rgb_planes();
        let offset = 1i32 << c.bits;
        // (for planar formats this stays empty)
        let mut out = vec![0; if order.is_some() { 0 } else { w * h * size }];
        let mut planes = vec![vec![0; 2 * w * h]; if order.is_some() { n } else { 0 }];
        if w * h == 0 {
            return if order.is_some() { planes } else { vec![out] };
        }
        let mut lines: Vec<LineDecoder> = sets.iter().map(|&set| LineDecoder::new(s, set, w)).collect();
        let mut rows: Vec<Rows<S>> = (0..n).map(|_| Rows::new(w)).collect();
        for y in 0..h {
            let mut run_index = lines[0].run_index;
            let mut done: [&[S]; 4] = [&[]; 4];
            for (i, rows) in rows.iter_mut().enumerate() {
                let k = i.div_ceil(2);
                let (row, above, second) = rows.next();
                lines[k].run_index = run_index;
                lines[k].line(source, &mut self.states[k], (&mut *row, above, second), c.bits + 1);
                run_index = lines[k].run_index;
                done[i] = &row[LEFT..LEFT + w];
            }
            lines[0].run_index = run_index;
            let at = y * w;
            let (y, cb, cr) = (&done[0][..w], &done[1][..w], &done[2][..w]);
            let pixel = |i: usize| {
                let (b, r) = (cb[i].int() - offset, cr[i].int() - offset);
                let g = y[i].int() - ((b + r) >> 2);
                (g, b + g, r + g)
            };
            if let Some([g, b, r, a]) = order {
                let mut put = |plane: usize, i: usize, v: i32| {
                    planes[plane].as_chunks_mut::<2>().0[at + i] = (v as u16).to_le_bytes();
                };
                for i in 0..w {
                    let v = pixel(i);
                    put(g, i, v.0);
                    put(b, i, v.1);
                    put(r, i, v.2);
                    if let Some(v) = done[3].get(i) {
                        put(a, i, v.int());
                    }
                }
                continue;
            }
            let dst = &mut out[at * size..][..w * size];
            if c.bits <= 8 {
                for (i, d) in dst.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    let v = pixel(i);
                    (d[g], d[b], d[r]) = (v.0 as u8, v.1 as u8, v.2 as u8);
                    d[a] = done[3].get(i).map_or(OPAQUE, |v| v.int() as u8);
                }
            } else {
                for (i, d) in dst.chunks_exact_mut(size).enumerate() {
                    let v = pixel(i);
                    let mut put = |at: usize, v: i32| d[at..at + 2].copy_from_slice(&(v as u16).to_le_bytes());
                    put(g, v.0);
                    put(b, v.1);
                    put(r, v.2);
                    if let Some(v) = done[3].get(i) {
                        put(a, v.int());
                    }
                }
            }
        }
        if order.is_some() {
            planes
        } else {
            vec![out]
        }
    }
}

/// The unused byte of `bgr0`.
const OPAQUE: u8 = 0;

/// The part of `rect` that lies in a plane, horizontally in bytes.
fn part(f: &Waiting, plane: usize, rect: &Rect) -> Rect {
    let c = &f.stream.config;
    let chroma = !c.rgb && c.chroma && matches!(plane, 1 | 2);
    let r = if chroma { rect.sub(c.hshift, c.vshift) } else { *rect };
    let d = f.stream.format.desc();
    let size = if d.planes == 1 { (d.bpp as usize).div_ceil(8) } else { f.stream.format.bytes_per_sample() };
    Rect { x: r.x * size, y: r.y, w: r.w * size, h: r.h }
}

/// Make a picture of the slices. Where there are none it shows `base`, if there is one.
fn assemble(f: &Waiting, pieces: &[Option<Piece>], base: Option<VideoFrame>) -> VideoFrame {
    let s = &*f.stream;
    let mut frame = base.unwrap_or_else(|| VideoFrame::new(s.format, s.width, s.height));
    for piece in pieces.iter().flatten() {
        for (i, (src, dst)) in piece.planes.iter().zip(&mut frame.planes).enumerate() {
            let Rect { x, y, w, .. } = part(f, i, &piece.rect);
            for (src, y) in src.chunks_exact(w.max(1)).zip(y..) {
                dst.row_mut(y)[x..x + w].copy_from_slice(src);
            }
        }
        frame.sar = Rational::new(1, 1);
        if piece.sar.num > 0 && piece.sar.den > 0 {
            frame.sar = piece.sar;
        }
    }
    frame.pts = f.pts;
    frame.duration = f.duration;
    frame.time_base = f.time_base;
    frame.key = f.key;
    frame.pict_type = PictureType::I;
    frame
}

impl Decoder for Ffv1Decoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        self.send_packet_owned(packet.clone())
    }

    fn send_packet_owned(&mut self, packet: Packet) -> Result<()> {
        if self.flushed {
            return Err(Error::Eof);
        }
        self.take(packet)?;
        if self.waiting.len() >= self.batch {
            self.decode_waiting();
        }
        Ok(())
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        match self.queue.pop_front() {
            Some(f) => f,
            None if self.flushed => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }

    fn flush(&mut self) -> Result<()> {
        if !self.waiting.is_empty() {
            self.decode_waiting();
        }
        self.flushed = true;
        Ok(())
    }

    fn reset(&mut self) {
        self.waiting.clear();
        self.queue.clear();
        self.chains.clear();
        self.last = None;
        self.soon = FIRST_BATCH;
        self.flushed = false;
    }
}

enum Source<'a> {
    Range(RangeDecoder<'a>),
    Golomb(BitReader<'a>),
}

struct LineDecoder<'a> {
    custom: &'a Transitions,
    q: &'a QuantSet,
    /// Can the vector code compute the contexts?
    few: bool,
    /// Samples are signed 16-bit numbers (3.3.1).
    signed: bool,
    run_index: usize,
    /// The part of the contexts that the row above decides.
    context: Vec<i16>,
    level: Vec<i8>,
}

impl<'a> LineDecoder<'a> {
    fn new(s: &'a Stream, set: usize, width: usize) -> Self {
        let signed = !s.config.rgb && s.config.bits == 16;
        let q = &s.config.sets[set];
        LineDecoder {
            custom: &s.custom,
            q,
            few: few_steps(q),
            signed,
            run_index: 0,
            context: vec![0; width],
            level: Vec::new(),
        }
    }

    fn line<S: Sample>(&mut self, source: &mut Source, states: &mut States, rows: (&mut [S], &[S], &[S]), bits: u32) {
        #[inline(always)]
        fn body<S: Sample>(
            line: &mut LineDecoder,
            source: &mut Source,
            states: &mut States,
            rows: (&mut [S], &[S], &[S]),
            bits: u32,
        ) {
            line.line_body(source, states, rows, bits)
        }
        let line = self;
        simd::with_avx2!(body<S>(
            line: &mut LineDecoder,
            source: &mut Source,
            states: &mut States,
            rows: (&mut [S], &[S], &[S]),
            bits: u32,
        ))
    }

    #[inline(always)]
    fn line_body<S: Sample>(
        &mut self,
        source: &mut Source,
        states: &mut States,
        rows: (&mut [S], &[S], &[S]),
        bits: u32,
    ) {
        let (row, above, second) = rows;
        let n = self.context.len();
        let five = self.q.five();
        if self.few {
            kernels::above(above, second, self.q, &mut self.context, &mut self.level);
        } else {
            let [_, q1, q2, _, q4] = &*self.q.table;
            let (tl, t, tr) = (&above[1..][..n], &above[2..][..n], &above[3..][..n]);
            let tt = &second[2..][..n];
            let d = |a: S, b: S| (a.int().wrapping_sub(b.int()) & 255) as usize;
            for i in 0..n {
                self.context[i] = q1[d(tl[i], t[i])] + q2[d(t[i], tr[i])] + q4[d(tt[i], t[i])];
            }
        }
        match (source, states) {
            (Source::Range(r), States::Range(states)) => match (self.signed, five) {
                (false, false) => self.range::<S, false, false>(r, states, row, above, bits),
                (false, true) => self.range::<S, false, true>(r, states, row, above, bits),
                (true, false) => self.range::<S, true, false>(r, states, row, above, bits),
                (true, true) => self.range::<S, true, true>(r, states, row, above, bits),
            },
            (Source::Golomb(r), States::Golomb(states)) => {
                if five {
                    self.golomb::<S, true>(r, states, row, above, bits)
                } else {
                    self.golomb::<S, false>(r, states, row, above, bits)
                }
            }
            _ => unreachable!("states made for the other coder"),
        }
        row[LEFT + n] = row[LEFT + n - 1];
    }

    #[inline(always)]
    fn range<S: Sample, const SIGNED: bool, const FIVE: bool>(
        &self,
        r: &mut RangeDecoder,
        states: &mut [Context],
        row: &mut [S],
        above: &[S],
        bits: u32,
    ) {
        let n = self.context.len();
        let mask = (1i32 << bits) - 1;
        let [q0, _, _, q3, _] = &*self.q.table;
        let row = &mut row[..n + LEFT];
        let above = &above[..n + LEFT];
        let (mut far, mut l) = (row[0].int(), row[1].int());
        let mut tl = above[1].int();
        let source = r;
        let mut r = *source;
        // how many zeros there have been
        let mut quiet = 0;
        let mut i = 0;
        while i < n {
            // In a flat area zeros can be read in blocks. As long as they last, a sample that
            // is equal to the one above it is followed by another one.
            if quiet >= 4 && l == tl && !FIVE {
                while let Some(block) = self.context[i..].first_chunk::<FAST>() {
                    if !zeros(&mut r, self.custom, states, block) {
                        quiet = 0;
                        break;
                    }
                    row[i + LEFT..][..FAST].copy_from_slice(&above[i + LEFT..][..FAST]);
                    i += FAST;
                }
                (far, l, tl) = (row[i + LEFT - 2].int(), row[i + LEFT - 1].int(), above[i + LEFT - 1].int());
                if i == n {
                    break;
                }
            }
            let part = self.context[i];
            let t = above[i + LEFT].int();
            let mut c = part as i32 + q0[(l.wrapping_sub(tl) & 255) as usize] as i32;
            if FIVE {
                c += q3[(far.wrapping_sub(l) & 255) as usize] as i32;
            }
            let v = r.get_symbol(self.custom, &mut states[c.unsigned_abs() as usize], true);
            quiet = if v == 0 { quiet + 1 } else { 0 };
            let sign = c >> 31;
            let v = predict(l, t, tl).wrapping_add((v ^ sign) - sign);
            let v = if SIGNED { fold(v, 16) } else { v & mask };
            row[i + LEFT] = S::of(v);
            (far, l, tl) = (l, v, t);
            i += 1;
        }
        *source = r;
    }

    #[inline(always)]
    fn golomb<S: Sample, const FIVE: bool>(
        &mut self,
        r: &mut BitReader,
        states: &mut [VlcState],
        row: &mut [S],
        above: &[S],
        bits: u32,
    ) {
        let n = self.context.len();
        let mask = (1i32 << bits) - 1;
        let [q0, _, _, q3, _] = &*self.q.table;
        let row = &mut row[..n + LEFT];
        let above = &above[..n + LEFT];
        let (mut far, mut l) = (row[0].int(), row[1].int());
        let mut tl = above[1].int();
        let context = |part: i16, far: i32, l: i32, tl: i32| {
            let c = part as i32 + q0[(l.wrapping_sub(tl) & 255) as usize] as i32;
            if FIVE {
                c + q3[(far.wrapping_sub(l) & 255) as usize] as i32
            } else {
                c
            }
        };
        let mut i = 0;
        while i < n {
            let mut c = context(self.context[i], far, l, tl);
            let v = if c != 0 {
                r.get_vlc(&mut states[c.unsigned_abs() as usize], bits)
            } else {
                loop {
                    let log2 = LOG2_RUN[self.run_index] as u32;
                    let whole = r.get(1) != 0;
                    let run = if whole { 1 << log2 } else { r.get(log2) as usize };
                    let left = n - i;
                    let end = i + run.min(left);
                    while i < end {
                        if l == tl {
                            // From here on the prediction is always the sample above.
                            row[i + LEFT..end + LEFT].copy_from_slice(&above[i + LEFT..end + LEFT]);
                            i = end;
                            (far, l) = (row[i + LEFT - 2].int(), row[i + LEFT - 1].int());
                            tl = l;
                            break;
                        }
                        let t = above[i + LEFT].int();
                        let v = predict(l, t, tl) & mask;
                        row[i + LEFT] = S::of(v);
                        (far, l, tl) = (l, v, t);
                        i += 1;
                    }
                    if whole && run <= left {
                        self.run_index = (self.run_index + 1).min(LOG2_RUN.len() - 1);
                    } else if !whole {
                        self.run_index = self.run_index.saturating_sub(1);
                    }
                    if !whole || i == n {
                        break;
                    }
                }
                if i == n {
                    break;
                }
                c = context(self.context[i], far, l, tl);
                let v = r.get_vlc(&mut states[c.unsigned_abs() as usize], bits);
                v + (v >= 0) as i32
            };
            let t = above[i + LEFT].int();
            let sign = c >> 31;
            let v = (predict(l, t, tl) + ((v ^ sign) - sign)) & mask;
            row[i + LEFT] = S::of(v);
            (far, l, tl) = (l, v, t);
            i += 1;
        }
    }
}

/// Read a zero for each of the contexts if that can be done at once.
#[inline(always)]
fn zeros(r: &mut RangeDecoder, t: &Transitions, states: &[Context], context: &[i16; FAST]) -> bool {
    let state = states[context[0].unsigned_abs() as usize][0];
    let differ = context.iter().fold(0, |d, c| d | (c ^ context[0])) != 0;
    if !t.settled(state) || differ && context.iter().any(|c| states[c.unsigned_abs() as usize][0] != state) {
        return false;
    }
    Ones::of(state).is_some_and(|ones| r.skip_ones(ones))
}
