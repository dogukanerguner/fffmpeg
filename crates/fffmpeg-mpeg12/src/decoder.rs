//! Packets in, pictures out in the order they are shown.
use crate::bits::Bits;
use crate::header::{Matrices, Picture, Scan, Sequence, BOTTOM, FRAME};
use crate::slice::{bands, shifts, Band, Job, Planes, Stop};
use fffmpeg_core::{
    CodecParameters, Decoder, Error, Frame, Options, Packet, PictureType, Plane, Rational, Result, Samples, VideoFrame,
};
use rayon::prelude::*;
use std::collections::VecDeque;
use std::sync::Arc;

pub fn make_decoder(params: &CodecParameters, opts: &Options) -> Result<Box<dyn Decoder>> {
    Ok(Box::new(Mpeg12Decoder::new(params, opts)?))
}

/// Pictures kept to be used again.
const USED: usize = 8;

/// B pictures that wait at most to be decoded together.
const TOGETHER: usize = 3;

/// What a frame takes along to the output.
#[derive(Clone, Default)]
struct Stamp {
    pts: Option<i64>,
    duration: i64,
    time_base: Rational,
    kind: PictureType,
    field: u8,
}

/// A frame that is not complete yet.
struct Current {
    /// (nobody else has it as long as it is here)
    planes: Arc<Planes>,
    stamp: Stamp,
    /// The fields that are there, as in [`Picture::structure`].
    fields: u8,
    kind: u8,
    /// Macroblocks that were decoded, of the field in work.
    done: Vec<bool>,
}

/// A frame picture that is still to be decoded.
struct Task {
    seq: Sequence,
    pic: Picture,
    scan: Scan,
    refs: [Option<Arc<Planes>>; 2],
    /// (nobody else has it)
    planes: Arc<Planes>,
    stamp: Stamp,
    data: Vec<u8>,
    /// The row and the place in `data` of every slice.
    slices: Vec<(usize, std::ops::Range<usize>)>,
}

pub struct Mpeg12Decoder {
    params: CodecParameters,
    seq: Option<Sequence>,
    matrices: Matrices,
    /// The last two I or P frames in coding order; the later one is `refs[1]`.
    refs: [Option<Arc<Planes>>; 2],
    /// Pictures that were given out, to use again when they are free.
    used: Vec<Arc<Planes>>,
    current: Option<Current>,
    /// Pictures that do not need each other, to be decoded side by side: B pictures. (The next
    /// picture that is a reference comes along as the last one.)
    tasks: Vec<Task>,
    /// Whether to wait for such pictures at all.
    together: bool,
    /// Pictures shown before the first I picture of this group do without the one before it.
    closed: bool,
    /// The later reference, which waits for the pictures shown before it.
    held: Option<Frame>,
    out: VecDeque<Result<Frame>>,
    pool: Option<rayon::ThreadPool>,
    parallel: bool,
    flushed: bool,
}

/// The start codes of a packet: the code and the bytes up to the next one.
fn units(data: &[u8]) -> Vec<(u8, &[u8])> {
    let mut starts = Vec::new();
    let mut i = 0;
    while i + 3 < data.len() {
        match data[i + 2] {
            0 => i += 1,
            1 if data[i] == 0 && data[i + 1] == 0 => {
                starts.push(i);
                i += 4;
            }
            _ => i += 3,
        }
    }
    let ends = starts.iter().skip(1).copied().chain([data.len()]);
    starts.iter().zip(ends).map(|(&s, e)| (data[s + 3], &data[s + 4..e.max(s + 4)])).collect()
}

impl Mpeg12Decoder {
    pub fn new(params: &CodecParameters, opts: &Options) -> Result<Mpeg12Decoder> {
        let threads = match opts.get_parsed::<i64>("threads")? {
            Some(n) if n > 0 => n.min(256) as usize,
            _ => 0,
        };
        let workers = if threads > 0 { threads } else { rayon::current_num_threads() };
        let mut d = Mpeg12Decoder {
            params: params.clone(),
            seq: None,
            matrices: Matrices::default(),
            refs: [None, None],
            used: Vec::new(),
            current: None,
            tasks: Vec::new(),
            together: workers > 1 && !opts.get("flags").is_some_and(|f| f.contains("low_delay")),
            closed: false,
            held: None,
            out: VecDeque::new(),
            pool: (threads > 1).then(|| rayon::ThreadPoolBuilder::new().num_threads(threads).build().ok()).flatten(),
            parallel: workers > 1,
            flushed: false,
        };
        // (whatever is wrong with it: the stream may bring its own)
        let head = params.extradata.clone();
        let _ = d.packet(&Packet::new(0, head));
        Ok(d)
    }

    fn sequence(&mut self, seq: Sequence) -> Result<()> {
        let done = if self.seq == Some(seq) { Ok(()) } else { self.finish_tasks() };
        let size = |s: &Sequence| (s.blocks(), s.chroma, s.width, s.height);
        if self.seq.as_ref().is_some_and(|old| size(old) != size(&seq)) {
            self.end_frame();
            self.out.extend(self.held.take().map(Ok));
            self.refs = [None, None];
        }
        self.seq = Some(seq);
        done
    }

    fn packet(&mut self, packet: &Packet) -> Result<()> {
        let units = units(&packet.data);
        let mut stamp =
            Stamp { pts: packet.pts, duration: packet.duration, time_base: packet.time_base, ..Default::default() };
        let mut seq: Option<Sequence> = None;
        let mut picture: Option<Picture> = None;
        let mut slices: Vec<(usize, &[u8])> = Vec::new();
        let mut trouble = Ok(());
        for (i, &(code, data)) in units.iter().enumerate() {
            let mut b = Bits::new(data);
            // the extensions of a header lie behind it, so it counts from the next one on
            if code != 0xb5 && code != 0xb2 {
                if let Some(s) = seq.take() {
                    trouble = trouble.and(self.sequence(s));
                }
            }
            match code {
                0x00 => {
                    picture = match Picture::parse(&mut b) {
                        Ok(p) => Some(p),
                        Err(e) => {
                            trouble = Err(e);
                            None
                        }
                    }
                }
                0x01..=0xaf => {
                    let mut row = usize::from(code) - 1;
                    if self.seq.is_some_and(|s| s.tall()) {
                        row += (b.get(3) as usize) << 7;
                    }
                    slices.push((row, data));
                }
                0xb3 => match Sequence::parse(&mut b, &mut self.matrices) {
                    Ok(s) => seq = Some(s),
                    Err(e) => trouble = Err(e),
                },
                0xb5 => match (b.get(4), &mut seq, &mut picture) {
                    (1, Some(s), _) => trouble = trouble.and(s.extend(&mut b)),
                    (2, Some(s), _) => s.display(&mut b),
                    (5, Some(_), _) | (9 | 10, ..) => {
                        return Err(Error::unsupported("mpeg2video: scalable streams are not supported"));
                    }
                    (3, ..) => self.matrices.extend(&mut b),
                    (8, _, Some(p)) => {
                        if let Err(e) = p.extend(&mut b) {
                            trouble = Err(e);
                            picture = None;
                        }
                    }
                    _ => {}
                },
                0xb8 => {
                    b.skip(25);
                    self.closed = b.flag();
                }
                _ => {}
            }
            let last = units.get(i + 1).is_none_or(|n| !(0x01..=0xaf).contains(&n.0));
            if last && !slices.is_empty() {
                let slices = std::mem::take(&mut slices);
                if let Some(p) = picture.take() {
                    trouble = trouble.and(self.picture(&p, &slices, &mut stamp));
                }
            }
        }
        if let Some(s) = seq.take() {
            trouble = trouble.and(self.sequence(s));
        }
        trouble
    }

    fn picture(&mut self, pic: &Picture, slices: &[(usize, &[u8])], stamp: &mut Stamp) -> Result<()> {
        let Some(seq) = self.seq else {
            return Err(Error::invalid("mpegvideo: a picture in front of the sequence header"));
        };
        let (across, down) = seq.blocks();
        let second = self.current.as_ref().is_some_and(|c| {
            pic.structure != FRAME && c.fields & pic.structure == 0 && (c.kind == 3) == (pic.kind == 3)
        });
        let mut trouble = Ok(());
        if !second {
            self.end_frame();
            if pic.kind > 1 && self.refs[1].is_none()
                || pic.kind == 3 && self.refs[0].is_none() && !self.closed && !seq.low_delay
            {
                // decoding began in the middle; ffmpeg drops these too
                return Ok(());
            }
            stamp.kind = [PictureType::I, PictureType::P, PictureType::B][usize::from(pic.kind) - 1];
            stamp.field = match (pic.progressive, pic.structure, pic.top_first) {
                (true, FRAME, _) => 0,
                (_, FRAME, true) | (_, crate::header::TOP, _) => 1,
                _ => 2,
            };
            let stamp = std::mem::take(stamp);
            if self.together && pic.structure == FRAME && across * down >= 400 {
                return self.task(&seq, pic, slices, stamp);
            }
            trouble = self.finish_tasks();
            self.current = Some(Current {
                planes: self.planes(across, down, seq.chroma),
                stamp,
                fields: 0,
                kind: pic.kind,
                done: Vec::new(),
            });
        }
        let Some(mut cur) = self.current.take() else { return Ok(()) };
        let down = if pic.structure == FRAME { down } else { down / 2 };
        cur.done.clear();
        cur.done.resize(across * down, false);
        cur.fields |= pic.structure;
        let refs: [Option<&Planes>; 2] = match pic.kind {
            3 => [self.refs[0].as_deref(), self.refs[1].as_deref()],
            _ => [self.refs[1].as_deref(), None],
        };
        // the first field is a reference of the second one, which goes into the same frame
        let partner = (second && pic.kind == 2).then(|| Planes::clone(&cur.planes));
        let scan = Scan::new(pic.alternate, &self.matrices);
        let job = Job { seq: &seq, pic, scan: &scan, refs, partner: partner.as_ref(), across, down };
        let Some(planes) = Arc::get_mut(&mut cur.planes) else { return Ok(()) };
        let parallel = self.parallel && across * down >= 400;
        let whole = run(vec![(&job, planes, &mut cur.done, slices)], parallel, self.pool.as_ref());
        let complete = cur.fields == FRAME;
        self.current = Some(cur);
        if complete {
            self.end_frame();
        }
        trouble.and(if whole { Ok(()) } else { Err(damaged()) })
    }

    /// Put off the decoding of a frame picture until there is something to do beside it.
    fn task(&mut self, seq: &Sequence, pic: &Picture, slices: &[(usize, &[u8])], stamp: Stamp) -> Result<()> {
        let (across, down) = seq.blocks();
        let refs = match pic.kind {
            3 => self.refs.clone(),
            _ => [self.refs[1].clone(), None],
        };
        let mut data = Vec::with_capacity(slices.iter().map(|s| s.1.len()).sum());
        let slices = slices.iter().map(|&(row, s)| {
            let from = data.len();
            data.extend_from_slice(s);
            (row, from..data.len())
        });
        let slices = slices.collect();
        let planes = self.planes(across, down, seq.chroma);
        let scan = Scan::new(pic.alternate, &self.matrices);
        self.tasks.push(Task { seq: *seq, pic: *pic, scan, refs, planes, stamp, data, slices });
        // the next one needs a picture that is not a B picture
        if pic.kind != 3 || self.tasks.len() == TOGETHER {
            return self.finish_tasks();
        }
        Ok(())
    }

    /// Decode what was put off.
    fn finish_tasks(&mut self) -> Result<()> {
        if self.tasks.is_empty() {
            return Ok(());
        }
        let mut tasks = std::mem::take(&mut self.tasks);
        let mut planes: Vec<Arc<Planes>> = tasks.iter_mut().map(|t| std::mem::take(&mut t.planes)).collect();
        let jobs: Vec<Job> = tasks
            .iter()
            .map(|t| {
                let (across, down) = t.seq.blocks();
                let refs = [t.refs[0].as_deref(), t.refs[1].as_deref()];
                Job { seq: &t.seq, pic: &t.pic, scan: &t.scan, refs, partner: None, across, down }
            })
            .collect();
        let mut done: Vec<Vec<bool>> = jobs.iter().map(|j| vec![false; j.across * j.down]).collect();
        let slices: Vec<Vec<(usize, &[u8])>> =
            tasks.iter().map(|t| t.slices.iter().map(|(row, at)| (*row, &t.data[at.clone()])).collect()).collect();
        let mut work = Vec::new();
        for (((job, planes), done), slices) in jobs.iter().zip(&mut planes).zip(&mut done).zip(&slices) {
            if let Some(planes) = Arc::get_mut(planes) {
                work.push((job, planes, &mut done[..], &slices[..]));
            }
        }
        let whole = run(work, true, self.pool.as_ref());
        drop(jobs);
        for (t, planes) in tasks.into_iter().zip(planes) {
            self.current = Some(Current { planes, stamp: t.stamp, fields: FRAME, kind: t.pic.kind, done: Vec::new() });
            self.end_frame();
        }
        if whole {
            Ok(())
        } else {
            Err(damaged())
        }
    }

    /// The frame in work is done: show it or keep it as a reference.
    fn end_frame(&mut self) {
        let (Some(cur), Some(seq)) = (self.current.take(), self.seq) else { return };
        let mut planes = cur.planes;
        if cur.fields != FRAME {
            // the other field did not come
            let lines = Arc::get_mut(&mut planes).map(|p| (&mut p.data, p.stride));
            for (plane, stride) in lines.into_iter().flat_map(|(d, s)| d.iter_mut().zip(s)) {
                let missing = usize::from(cur.fields != BOTTOM);
                plane.chunks_mut(stride).skip(missing).step_by(2).for_each(|line| line.fill(128));
            }
        }
        let f = self.frame(&seq, &planes, &cur.stamp);
        if self.used.len() == USED {
            self.used.remove(0);
        }
        self.used.push(planes.clone());
        if cur.kind == 3 {
            self.out.push_back(Ok(f));
            return;
        }
        self.refs = [self.refs[1].take(), Some(planes)];
        if seq.low_delay {
            self.out.push_back(Ok(f));
        } else if let Some(before) = self.held.replace(f) {
            self.out.push_back(Ok(before));
        }
    }

    /// Room for a picture, with anything in it.
    fn planes(&mut self, across: usize, down: usize, chroma: u8) -> Arc<Planes> {
        // (the last one that came is most likely still in the cache)
        let free = self.used.iter_mut().rposition(|p| Arc::get_mut(p).is_some());
        if let Some(p) = free.map(|i| self.used.remove(i)) {
            if p.fits(across, down, chroma) {
                return p;
            }
        }
        Arc::new(Planes::new(across, down, chroma))
    }

    fn frame(&self, seq: &Sequence, p: &Arc<Planes>, stamp: &Stamp) -> Frame {
        let p0 = &self.params;
        let mut f = VideoFrame { planes: Vec::new(), ..VideoFrame::new(seq.format(), 0, 0) };
        (f.width, f.height) = (seq.width, seq.height);
        let (_, sy) = shifts(seq.chroma);
        for (i, (data, stride)) in p.data.iter().zip(p.stride).enumerate() {
            let size = data.len().min(stride * if i == 0 { seq.height } else { seq.height.div_ceil(1 << sy) });
            #[allow(unsafe_code)]
            // SAFETY: the picture is only written to (and its planes are only replaced) through
            // `Arc::get_mut`, so not as long as the frame has it.
            let data = unsafe { Samples::lent(data.as_ptr(), size, p.clone()) };
            f.planes.push(Plane { data, stride });
        }
        f.pts = stamp.pts;
        f.duration = stamp.duration;
        f.time_base = stamp.time_base;
        f.pict_type = stamp.kind;
        f.key = stamp.kind == PictureType::I;
        f.field = stamp.field;
        f.color = seq.color;
        f.chroma_loc = if seq.mpeg2 { 1 } else { 2 };
        f.sar = if p0.sar.num > 0 && p0.sar.den > 0 { p0.sar } else { seq.sar() };
        Frame::Video(f)
    }
}

fn damaged() -> Error {
    Error::invalid("mpegvideo: damaged picture")
}

/// A picture to decode: into which planes, which macroblocks are done, and the slices with
/// their rows.
type Work<'a> = (&'a Job<'a>, &'a mut Planes, &'a mut [bool], &'a [(usize, &'a [u8])]);

/// Decode pictures that do not need each other; false if something is missing (and concealed).
fn run(mut work: Vec<Work>, parallel: bool, pool: Option<&rayon::ThreadPool>) -> bool {
    // (slices out of order are taken one after the other)
    let ordered = |slices: &[(usize, &[u8])]| slices.windows(2).all(|w| w[0].0 <= w[1].0);
    let mut again = vec![true; work.len()];
    if parallel {
        let mut rows = Vec::new();
        for (n, (job, planes, done, slices)) in work.iter_mut().enumerate().filter(|(_, w)| ordered(w.3)) {
            again[n] = false;
            for band in bands(planes, done, job.across, 1, job.seq.chroma, job.pic.structure) {
                let from = slices.partition_point(|s| s.0 < band.first);
                let to = slices.partition_point(|s| s.0 <= band.first);
                rows.push((n, *job, band, &slices[from..to]));
            }
        }
        let go = || -> Vec<usize> {
            let outside = |(n, job, mut band, slices): (usize, &Job, Band, &[(usize, &[u8])])| {
                let mut slices = slices.iter();
                slices.any(|&(row, data)| matches!(job.slice(&mut band, row, data), Err(Stop::Outside))).then_some(n)
            };
            rows.into_par_iter().filter_map(outside).collect()
        };
        let outside = match pool {
            Some(p) => p.install(go),
            None => go(),
        };
        for n in outside {
            again[n] = true;
        }
    }
    let mut whole = true;
    for ((job, planes, done, slices), again) in work.into_iter().zip(again) {
        if again {
            done.fill(false);
            for mut band in bands(planes, done, job.across, job.down, job.seq.chroma, job.pic.structure) {
                for &(row, data) in slices {
                    let _ = job.slice(&mut band, row, data);
                }
            }
        }
        if !done.iter().all(|d| *d) {
            conceal(job, planes, done);
            whole = false;
        }
    }
    whole
}

/// Macroblocks that are missing are taken from the reference, or are grey.
fn conceal(job: &Job, planes: &mut Planes, done: &[bool]) {
    let (sx, sy) = shifts(job.seq.chroma);
    let (step, parity) =
        if job.pic.structure == FRAME { (1, 0) } else { (2, usize::from(job.pic.structure == BOTTOM)) };
    for (at, _) in done.iter().enumerate().filter(|d| !*d.1) {
        for p in 0..3 {
            let (sx, sy) = if p == 0 { (0, 0) } else { (sx, sy) };
            let (x, w) = ((at % job.across * 16) >> sx, 16 >> sx);
            for line in 0..16 >> sy {
                let line = (((at / job.across * 16) >> sy) + line) * step + parity;
                let a = line * planes.stride[p] + x;
                match job.refs[0] {
                    Some(from) => planes.data[p][a..a + w].copy_from_slice(&from.data[p][a..a + w]),
                    None => planes.data[p][a..a + w].fill(128),
                }
            }
        }
    }
}

impl Decoder for Mpeg12Decoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        if self.flushed {
            return Err(Error::Eof);
        }
        self.packet(packet)
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        match self.out.pop_front() {
            Some(f) => f,
            None if self.flushed => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }

    fn flush(&mut self) -> Result<()> {
        if !self.flushed {
            let done = self.finish_tasks();
            self.end_frame();
            self.out.extend(self.held.take().map(Ok));
            // (behind the pictures: some stop reading at an error)
            self.out.extend(done.err().map(Err));
            self.flushed = true;
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.refs = [None, None];
        self.current = None;
        self.tasks.clear();
        self.held = None;
        self.out.clear();
        self.flushed = false;
    }
}
