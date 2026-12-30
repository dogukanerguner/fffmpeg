//! MPEG-4 part 2 video (ISO/IEC 14496-2): the Simple and the Advanced Simple profile.
//!
//! Pictures are read ([`parse`]) and built ([`build`]) apart: the first is one long chain of
//! codes, but needs no samples, so several pictures are read side by side; the second goes row by
//! row, and no row needs another one of the same picture.
mod build;
mod header;
mod parse;
mod tables;
#[cfg(test)]
mod tests;
mod vlc;
mod warp;
mod xvid;

use crate::bits::Bits;
use crate::slice::Planes;
use build::{Band, Job};
use fffmpeg_core::{
    CodecParameters, Decoder, Error, Frame, Options, Packet, PictureType, PixelFormat, Plane, Rational, Result,
    Samples, VideoFrame,
};
use header::{Clock, Habits, Kind, Layer, Picture};
use parse::{Parsed, Parser, Room};
use rayon::prelude::*;
use std::collections::VecDeque;
use std::sync::{Arc, OnceLock};

pub fn make_decoder(params: &CodecParameters, opts: &Options) -> Result<Box<dyn Decoder>> {
    Ok(Box::new(Mpeg4Decoder::new(params, opts)?))
}

/// Pictures that are read side by side at most.
const TOGETHER: usize = 16;

/// A picture, as far as it is done.
#[derive(Default)]
struct Built {
    parsed: OnceLock<Parsed>,
    planes: OnceLock<Planes>,
}

#[derive(Clone, Copy, Default)]
struct Stamp {
    pts: Option<i64>,
    dts: Option<i64>,
    duration: i64,
    time_base: Rational,
}

struct Task {
    layer: Arc<Layer>,
    habits: Habits,
    pic: Picture,
    stamp: Stamp,
    data: Vec<u8>,
    /// Where the macroblocks begin in it, in bits.
    from: usize,
    refs: [Option<Arc<Built>>; 2],
    built: Arc<Built>,
    /// Where it goes to.
    planes: Planes,
    parsed: Parsed,
}

pub struct Mpeg4Decoder {
    params: CodecParameters,
    layer: Option<Arc<Layer>>,
    habits: Habits,
    clock: Clock,
    /// The last two references in coding order; the later one is `refs[1]`.
    refs: [Option<Arc<Built>>; 2],
    tasks: Vec<Task>,
    /// Pictures that were read, but not yet built.
    read: Vec<Task>,
    together: usize,
    /// Pictures that were given out, to use their memory again.
    used: Vec<Arc<Built>>,
    /// Memory that is free.
    free: Vec<(Planes, Parsed)>,
    /// The later reference, which waits for the pictures shown before it.
    held: Option<Frame>,
    /// The last reference, which was shown already.
    again: Option<Frame>,
    /// There are B pictures.
    reorders: bool,
    /// Packets can hold a B picture that belongs to the next one.
    packed: bool,
    /// A second picture of a packet, which belongs to the time of the next one.
    left: Vec<u8>,
    out: VecDeque<Result<Frame>>,
    pool: Option<rayon::ThreadPool>,
    flushed: bool,
}

/// The start codes: the code, where it is, and the end of what belongs to it.
fn units(data: &[u8]) -> Vec<(u8, usize, usize)> {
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
    starts.iter().zip(ends).map(|(&s, e)| (data[s + 3], s, e.max(s + 4))).collect()
}

/// What the headers of a stream say about it.
#[derive(Clone, Copy, Debug, Default)]
pub struct Mpeg4Headers {
    /// `profile_and_level_indication`.
    pub profile: Option<u8>,
    /// Pictures may be shown in another order than they come.
    pub reorders: bool,
    pub sar: Option<Rational>,
    pub quarter: bool,
    pub packed: bool,
}

/// What a decoder would find out from the headers in `parts`, one after the other.
pub fn mpeg4_headers(parts: &[&[u8]]) -> Option<Mpeg4Headers> {
    let (mut h, mut found) = (Mpeg4Headers::default(), false);
    for data in parts {
        for (code, from, to) in units(data) {
            let unit = &data[from + 4..to];
            match code {
                0xb0 => h.profile = unit.first().copied().or(h.profile),
                USER => h.packed |= header::packed(unit),
                0x20..=0x2f => {
                    if let Ok(l) = Layer::parse(&mut Bits::new(unit)) {
                        found = true;
                        h.reorders = l.low_delay == Some(false);
                        (h.sar, h.quarter) = (l.sar, l.quarter);
                    }
                }
                _ => {}
            }
        }
    }
    found.then_some(h)
}

/// The pictures of a stream as its packets go by.
#[derive(Default)]
pub struct Mpeg4Pictures {
    layer: Option<Layer>,
    clock: Clock,
    packed: bool,
    left: Vec<u8>,
}

impl Mpeg4Pictures {
    /// The picture that a decoder makes of this packet: its type, whether it is interlaced, and
    /// whether the upper field comes first.
    pub fn next(&mut self, packet: &[u8]) -> Option<(PictureType, bool, bool)> {
        let left = std::mem::take(&mut self.left);
        if left.is_empty() {
            return self.first(packet);
        }
        let found = self.first(&left);
        let coded = units(packet).iter().find(|u| u.0 == PICTURE).and_then(|u| packet.get(u.1 + 4));
        if coded.is_some_and(|b| b >> 6 == 2) {
            self.left = packet.to_vec();
        }
        found
    }

    fn first(&mut self, data: &[u8]) -> Option<(PictureType, bool, bool)> {
        let mut found = None;
        let mut pictures = 0;
        for (code, from, to) in units(data) {
            let unit = &data[from + 4..to];
            match code {
                0x20..=0x2f => self.layer = Layer::parse(&mut Bits::new(unit)).ok().or(self.layer.take()),
                USER => self.packed |= header::packed(unit),
                0xb3 => self.clock.group(&mut Bits::new(unit)),
                PICTURE => {
                    pictures += 1;
                    if pictures == 2 {
                        if self.packed {
                            self.left = data[from..].to_vec();
                        }
                        break;
                    }
                    let layer = self.layer.as_ref()?;
                    let pic = Picture::parse(&mut Bits::new(unit), layer, &mut self.clock).ok()??;
                    found = Some((pic.kind.shown(), layer.interlaced, pic.top_first));
                }
                _ => {}
            }
        }
        found
    }
}

const USER: u8 = 0xb2;
const PICTURE: u8 = 0xb6;

fn damaged() -> Error {
    Error::invalid("mpeg4: damaged picture")
}

impl Mpeg4Decoder {
    pub fn new(params: &CodecParameters, opts: &Options) -> Result<Mpeg4Decoder> {
        let threads = match opts.get_parsed::<i64>("threads")? {
            Some(n) if n > 0 => n.min(256) as usize,
            _ => 0,
        };
        let workers = if threads > 0 { threads } else { rayon::current_num_threads() };
        let hurry = opts.get("flags").is_some_and(|f| f.contains("low_delay"));
        let mut d = Mpeg4Decoder {
            params: params.clone(),
            layer: None,
            habits: Habits::of_tag(params.codec_tag),
            clock: Clock::default(),
            refs: [None, None],
            tasks: Vec::new(),
            read: Vec::new(),
            together: if hurry {
                1
            } else {
                if workers > 1 {
                    (workers * 2).min(TOGETHER)
                } else {
                    1
                }
            },
            used: Vec::new(),
            free: Vec::new(),
            held: None,
            again: None,
            reorders: false,
            packed: false,
            left: Vec::new(),
            out: VecDeque::new(),
            pool: (threads > 1).then(|| rayon::ThreadPoolBuilder::new().num_threads(threads).build().ok()).flatten(),
            flushed: false,
        };
        // (whatever is wrong with it: the stream may bring its own)
        let _ = d.units(&params.extradata.clone(), Stamp::default());
        Ok(d)
    }

    fn layer(&mut self, layer: Layer) -> Result<()> {
        if self.layer.as_deref() == Some(&layer) {
            return Ok(());
        }
        let done = self.finish_tasks();
        let size = |l: &Layer| (l.width, l.height);
        if self.layer.as_ref().is_some_and(|old| size(old) != size(&layer)) {
            self.out.extend(self.held.take().map(Ok));
            self.refs = [None, None];
            self.free.clear();
            self.used.clear();
        }
        self.layer = Some(Arc::new(layer));
        done
    }

    fn packet(&mut self, packet: &Packet) -> Result<()> {
        let stamp = Stamp { pts: packet.pts, dts: packet.dts, duration: packet.duration, time_base: packet.time_base };
        if self.left.is_empty() {
            return self.units(&packet.data, stamp);
        }
        let left = std::mem::take(&mut self.left);
        let before = self.units(&left, stamp);
        // a B picture waits in its turn; one that is not coded only fills the place of the one
        // that was in the packet before
        let coded = units(&packet.data).iter().find(|u| u.0 == PICTURE).and_then(|u| packet.data.get(u.1 + 4));
        if coded.is_some_and(|b| b >> 6 == 2) {
            self.left.extend_from_slice(&packet.data);
            return before;
        }
        before.and(self.units(&packet.data, stamp))
    }

    fn units(&mut self, data: &[u8], stamp: Stamp) -> Result<()> {
        let units = units(data);
        let mut trouble = Ok(());
        let mut pictures = 0;
        for &(code, from, to) in &units {
            let unit = &data[from + 4..to];
            let mut b = Bits::new(unit);
            match code {
                0x20..=0x2f => match Layer::parse(&mut b) {
                    Ok(l) => trouble = trouble.and(self.layer(l)),
                    Err(e) => return Err(e),
                },
                USER => {
                    self.habits = Habits::of(unit).filter(|h| h.rank >= self.habits.rank).unwrap_or(self.habits);
                    self.packed |= header::packed(unit);
                }
                0xb3 => self.clock.group(&mut b),
                PICTURE => {
                    pictures += 1;
                    if pictures == 2 {
                        if self.packed {
                            self.left = data[from..].to_vec();
                        }
                        break;
                    }
                    trouble = trouble.and(self.picture(unit, stamp));
                }
                _ => {}
            }
        }
        trouble
    }

    fn picture(&mut self, data: &[u8], stamp: Stamp) -> Result<()> {
        let Some(layer) = self.layer.clone() else {
            return Err(Error::invalid("mpeg4: a picture in front of the header"));
        };
        let mut b = Bits::new(data);
        let Some(pic) = Picture::parse(&mut b, &layer, &mut self.clock)? else { return Ok(()) };
        if layer.partitioned {
            return Err(Error::unsupported("mpeg4: data partitioning is not supported"));
        }
        self.habits.check(self.params.codec_tag, &layer)?;
        let refs = match pic.kind {
            Kind::I => [None, None],
            Kind::B => self.refs.clone(),
            _ => [self.refs[1].clone(), None],
        };
        if pic.kind != Kind::I && refs[0].is_none() || pic.kind == Kind::B && refs[1].is_none() {
            // decoding began in the middle
            return Ok(());
        }
        let built = Arc::new(Built::default());
        if pic.kind != Kind::B {
            self.refs = [self.refs[1].take(), Some(built.clone())];
        }
        let (planes, parsed) = self.room(&layer);
        self.tasks.push(Task {
            layer,
            habits: self.habits,
            pic,
            stamp,
            data: data.to_vec(),
            from: b.position(),
            refs,
            built,
            planes,
            parsed,
        });
        if self.tasks.len() >= self.together {
            return self.advance();
        }
        Ok(())
    }

    /// Memory for a picture, with anything in it.
    fn room(&mut self, layer: &Layer) -> (Planes, Parsed) {
        if self.free.is_empty() {
            for i in (0..self.used.len()).rev() {
                if let Some(b) = Arc::get_mut(&mut self.used[i]) {
                    let b = std::mem::take(b);
                    self.used.swap_remove(i);
                    if let (Some(p), Some(q)) = (b.planes.into_inner(), b.parsed.into_inner()) {
                        self.free.push((p, q));
                    }
                }
            }
        }
        let (across, down) = (layer.across(), layer.down());
        match self.free.pop() {
            Some((p, q)) if p.fits(across, down, 1) => (p, q),
            _ => (Planes::new(across, down, 1), Parsed::default()),
        }
    }

    /// Decode all that was put off.
    fn finish_tasks(&mut self) -> Result<()> {
        let done = self.advance();
        done.and(self.advance())
    }

    /// Read the pictures that were put off, and meanwhile build those that were read before.
    fn advance(&mut self) -> Result<()> {
        let mut new = std::mem::take(&mut self.tasks);
        let mut tasks = std::mem::take(&mut self.read);
        if new.is_empty() && tasks.is_empty() {
            return Ok(());
        }
        let parallel = self.together > 1;
        let mut go = || {
            if parallel {
                let build = || tasks.iter_mut().for_each(|t| build(t, true));
                rayon::join(|| read(&mut new, true), build);
            } else {
                read(&mut new, false);
                new.iter_mut().for_each(|t| build(t, false));
            }
        };
        match &self.pool {
            Some(p) => p.install(go),
            None => go(),
        }
        if parallel {
            self.read = new;
        } else {
            tasks = new;
        }
        let mut whole = true;
        for t in tasks {
            whole &= !t.built.parsed.get().is_some_and(|p| p.damaged);
            let mut f = self.frame(&t);
            // (as many as wait to be written somewhere)
            if self.used.len() > 2 * TOGETHER {
                self.used.remove(0);
            }
            self.used.push(t.built.clone());
            self.reorders |= t.pic.kind == Kind::B;
            let at_once = t.layer.low_delay.unwrap_or(!self.reorders);
            if at_once && t.layer.low_delay.is_none() {
                // not known yet: if a B picture comes, ffmpeg shows the reference behind it again
                self.held = None;
                self.again = Some(f.clone());
            } else if let Some(f) = self.again.take() {
                self.held = Some(f);
            }
            if t.pic.kind == Kind::B || at_once {
                // (which packet a picture was in says little about its time then: it is that of
                // the packet that brings it out)
                if let (true, Frame::Video(f)) = (self.packed, &mut f) {
                    f.pts = t.stamp.dts;
                }
                self.out.extend(self.held.take_if(|_| at_once).map(Ok));
                self.out.push_back(Ok(f));
            } else if let Some(mut before) = self.held.replace(f) {
                if let (true, Frame::Video(f)) = (self.packed, &mut before) {
                    f.pts = t.stamp.dts;
                }
                self.out.push_back(Ok(before));
            }
        }
        if whole {
            Ok(())
        } else {
            Err(damaged())
        }
    }

    fn frame(&self, t: &Task) -> Frame {
        let layer = &t.layer;
        let mut f = VideoFrame { planes: Vec::new(), ..VideoFrame::new(PixelFormat::Yuv420p, 0, 0) };
        (f.width, f.height) = (layer.width, layer.height);
        if let Some(p) = t.built.planes.get() {
            for (i, (data, stride)) in p.data.iter().zip(p.stride).enumerate() {
                let size = data.len().min(stride * if i == 0 { layer.height } else { layer.height.div_ceil(2) });
                #[allow(unsafe_code)]
                // SAFETY: once they are in `built` the planes are not written to, and they are
                // only taken out through `Arc::get_mut`, so not as long as the frame has it.
                let data = unsafe { Samples::lent(data.as_ptr(), size, t.built.clone()) };
                f.planes.push(Plane { data, stride });
            }
        }
        f.pts = t.stamp.pts;
        f.duration = t.stamp.duration;
        f.time_base = t.stamp.time_base;
        f.pict_type = t.pic.kind.shown();
        f.key = t.pic.kind == Kind::I;
        f.field = match (layer.interlaced, t.pic.top_first) {
            (false, _) => 0,
            (_, true) => 1,
            _ => 2,
        };
        f.chroma_loc = 1;
        let known = |r: &Rational| r.num > 0 && r.den > 0;
        f.sar = Some(self.params.sar).filter(known).or(layer.sar).unwrap_or(Rational::new(1, 1));
        Frame::Video(f)
    }
}

/// Read the pictures: first those that others need, then the B pictures.
fn read(tasks: &mut [Task], parallel: bool) {
    let one = |t: &mut Task, b_pictures: bool| {
        if (t.pic.kind == Kind::B) != b_pictures {
            return;
        }
        let mut parsed = std::mem::take(&mut t.parsed);
        let mut bits = Bits::new(t.data.get(t.from / 8..).unwrap_or(&[]));
        if t.from % 8 > 0 {
            bits.skip(t.from as u32 % 8);
        }
        let behind = t.refs[1].as_ref().and_then(|r| r.parsed.get()).map(|p| &p.blocks[..]);
        // (what one macroblock leaves for others is kept from picture to picture)
        thread_local!(static ROOM: std::cell::RefCell<Room> = std::cell::RefCell::default());
        ROOM.with(|room| match room.try_borrow_mut() {
            Ok(mut room) => Parser::new(&t.layer, &t.pic, behind, &mut parsed, &mut room).run(bits),
            Err(_) => Parser::new(&t.layer, &t.pic, behind, &mut parsed, &mut Room::default()).run(bits),
        });
        let _ = t.built.parsed.set(parsed);
    };
    for b_pictures in [false, true] {
        if parallel && tasks.len() > 1 {
            tasks.par_iter_mut().with_max_len(1).for_each(|t| one(t, b_pictures));
        } else {
            tasks.iter_mut().for_each(|t| one(t, b_pictures));
        }
    }
}

fn build(t: &mut Task, parallel: bool) {
    let mut planes = std::mem::take(&mut t.planes);
    if let Some(parsed) = t.built.parsed.get() {
        let refs = [0, 1].map(|i| t.refs[i].as_ref().and_then(|r| r.planes.get()));
        let warp = warp::Warp::new(&t.layer, &t.pic);
        let job = Job { layer: &t.layer, habits: t.habits, parsed, warp, down: t.pic.down, refs };
        let stride = planes.stride;
        let [a, b, c] = &mut planes.data;
        let bands = a.chunks_mut(stride[0] * 16).zip(b.chunks_mut(stride[1] * 8).zip(c.chunks_mut(stride[2] * 8)));
        let bands = bands.enumerate().map(|(row, (a, (b, c)))| Band {
            planes: [a, b, c],
            stride,
            row,
            room: Default::default(),
        });
        if parallel && t.layer.across() * t.layer.down() >= 400 {
            bands.collect::<Vec<_>>().into_par_iter().for_each(|mut band| job.row(&mut band));
        } else {
            bands.for_each(|mut band| job.row(&mut band));
        }
    }
    let _ = t.built.planes.set(planes);
}

impl Decoder for Mpeg4Decoder {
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
            let left = std::mem::take(&mut self.left);
            let last = self.units(&left, Stamp::default());
            let done = self.finish_tasks().and(last);
            if let (true, Some(Frame::Video(f))) = (self.packed, &mut self.held) {
                f.pts = None;
            }
            self.out.extend(self.held.take().map(Ok));
            // (behind the pictures: some stop reading at an error)
            self.out.extend(done.err().map(Err));
            self.flushed = true;
        }
        Ok(())
    }

    fn reset(&mut self) {
        self.refs = [None, None];
        self.tasks.clear();
        self.read.clear();
        self.left.clear();
        self.held = None;
        self.out.clear();
        self.flushed = false;
    }
}
