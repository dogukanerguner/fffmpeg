//! Packets in, pictures out in the order they are shown.
use crate::bits::Bits;
use crate::header::{Matrices, Picture, Scan, Sequence, BOTTOM, FRAME};
use crate::slice::{bands, shifts, Job, Planes, Stop};
use fffmpeg_core::{
    CodecParameters, Decoder, Error, Frame, Options, Packet, PictureType, Plane, Rational, Result, VideoFrame,
};
use rayon::prelude::*;
use std::collections::VecDeque;
use std::sync::Arc;

pub fn make_decoder(params: &CodecParameters, opts: &Options) -> Result<Box<dyn Decoder>> {
    Ok(Box::new(Mpeg12Decoder::new(params, opts)?))
}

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
    planes: Planes,
    stamp: Stamp,
    /// The fields that are there, as in [`Picture::structure`].
    fields: u8,
    kind: u8,
    /// Macroblocks that were decoded, of the field in work.
    done: Vec<bool>,
}

pub struct Mpeg12Decoder {
    params: CodecParameters,
    seq: Option<Sequence>,
    matrices: Matrices,
    /// The last two I or P frames in coding order; the later one is `refs[1]`.
    refs: [Option<Arc<Planes>>; 2],
    current: Option<Current>,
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
            current: None,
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

    fn sequence(&mut self, seq: Sequence) {
        let size = |s: &Sequence| (s.blocks(), s.chroma, s.width, s.height);
        if self.seq.as_ref().is_some_and(|old| size(old) != size(&seq)) {
            self.end_frame();
            self.out.extend(self.held.take().map(Ok));
            self.refs = [None, None];
        }
        self.seq = Some(seq);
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
                    self.sequence(s);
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
            self.sequence(s);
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
            self.current = Some(Current {
                planes: Planes::new(across, down, seq.chroma),
                stamp: std::mem::take(stamp),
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
        let partner = (second && pic.kind == 2).then(|| cur.planes.clone());
        let scan = Scan::new(pic.alternate, &self.matrices);
        let job = Job { seq: &seq, pic, scan: &scan, refs, partner: partner.as_ref(), across, down };
        let whole = run(&job, &mut cur, slices, self.parallel && across * down >= 400, self.pool.as_ref());
        if !whole {
            conceal(&job, &mut cur);
        }
        let complete = cur.fields == FRAME;
        self.current = Some(cur);
        if complete {
            self.end_frame();
        }
        if whole {
            Ok(())
        } else {
            Err(Error::invalid("mpegvideo: damaged picture"))
        }
    }

    /// The frame in work is done: show it or keep it as a reference.
    fn end_frame(&mut self) {
        let (Some(cur), Some(seq)) = (self.current.take(), self.seq) else { return };
        if cur.kind == 3 {
            let f = self.frame(&seq, cur.planes, &cur.stamp);
            self.out.push_back(Ok(f));
            return;
        }
        let planes = Arc::new(cur.planes);
        let f = self.frame(&seq, copy(&planes), &cur.stamp);
        self.refs = [self.refs[1].take(), Some(planes)];
        if seq.low_delay {
            self.out.push_back(Ok(f));
        } else if let Some(before) = self.held.replace(f) {
            self.out.push_back(Ok(before));
        }
    }

    fn frame(&self, seq: &Sequence, p: Planes, stamp: &Stamp) -> Frame {
        let p0 = &self.params;
        let mut f = VideoFrame { planes: Vec::new(), ..VideoFrame::new(seq.format(), 0, 0) };
        (f.width, f.height) = (seq.width, seq.height);
        let (_, sy) = shifts(seq.chroma);
        for (i, (mut data, stride)) in p.data.into_iter().zip(p.stride).enumerate() {
            data.truncate(stride * if i == 0 { seq.height } else { seq.height.div_ceil(1 << sy) });
            f.planes.push(Plane { data: data.into(), stride });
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

fn copy(p: &Planes) -> Planes {
    let data = std::array::from_fn(|i| {
        let mut v = fffmpeg_core::planepool::take(p.data[i].len());
        v.extend_from_slice(&p.data[i]);
        v
    });
    Planes { data, stride: p.stride, lines: p.lines }
}

/// Decode the slices; false if something is missing.
fn run(
    job: &Job,
    cur: &mut Current,
    slices: &[(usize, &[u8])],
    parallel: bool,
    pool: Option<&rayon::ThreadPool>,
) -> bool {
    if parallel && slices.windows(2).all(|w| w[0].0 <= w[1].0) {
        let outside = {
            let work: Vec<_> = bands(&mut cur.planes, &mut cur.done, job.across, 1, job.seq.chroma, job.pic.structure)
                .into_iter()
                .map(|band| {
                    let from = slices.partition_point(|s| s.0 < band.first);
                    let to = slices.partition_point(|s| s.0 <= band.first);
                    (band, &slices[from..to])
                })
                .collect();
            let go = || {
                work.into_par_iter()
                    .map(|(mut band, slices)| {
                        slices.iter().any(|&(row, data)| matches!(job.slice(&mut band, row, data), Err(Stop::Outside)))
                    })
                    .reduce(|| false, |a, b| a || b)
            };
            match pool {
                Some(p) => p.install(go),
                None => go(),
            }
        };
        if !outside {
            return cur.done.iter().all(|d| *d);
        }
        cur.done.fill(false);
    }
    for mut band in bands(&mut cur.planes, &mut cur.done, job.across, job.down, job.seq.chroma, job.pic.structure) {
        for &(row, data) in slices {
            let _ = job.slice(&mut band, row, data);
        }
    }
    cur.done.iter().all(|d| *d)
}

/// Macroblocks that are missing are taken from the reference.
fn conceal(job: &Job, cur: &mut Current) {
    let Some(from) = job.refs[0] else { return };
    let (sx, sy) = shifts(job.seq.chroma);
    let (step, parity) =
        if job.pic.structure == FRAME { (1, 0) } else { (2, usize::from(job.pic.structure == BOTTOM)) };
    for (at, _) in cur.done.iter().enumerate().filter(|d| !*d.1) {
        for p in 0..3 {
            let (sx, sy) = if p == 0 { (0, 0) } else { (sx, sy) };
            let (x, w) = (at % job.across * 16 >> sx, 16 >> sx);
            for line in 0..16 >> sy {
                let line = ((at / job.across * 16 >> sy) + line) * step + parity;
                let a = line * from.stride[p] + x;
                cur.planes.data[p][a..a + w].copy_from_slice(&from.data[p][a..a + w]);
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
            self.end_frame();
            self.out.extend(self.held.take().map(Ok));
            self.flushed = true;
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.refs = [None, None];
        self.current = None;
        self.held = None;
        self.out.clear();
        self.flushed = false;
    }
}
