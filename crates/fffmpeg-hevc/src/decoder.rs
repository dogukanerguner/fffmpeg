//! From packets to frames: NAL units, picture order count, reference picture sets, the
//! decoded picture buffer and its output (H.265 clauses 8.1 to 8.3 and C.5.2).
use crate::cabac::SliceData;
use crate::ctu::Reference;
use crate::pic::{Picture, Samples, SliceRefs, DONE};
use crate::ps::{Layout, Pps, Sps};
use crate::slice::{is_idr, is_irap, SliceHeader, SliceType};
use crate::thread::{Checked, Job, Pool, Slice, Worker};
use fffmpeg_core::bits::BitReader;
use fffmpeg_core::h26x::{annexb_nals, is_annexb, length_prefixed_nals, unescape_rbsp};
use fffmpeg_core::{
    planepool, CodecParameters, ColorInfo, ColorMatrix, ColorRange, Decoder, Error, Frame, Hdr, Options, Packet,
    PictureType, PixelFormat, Plane, Rational, Result, VideoFrame,
};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

const RADL_N: u8 = 6;
const RASL_N: u8 = 8;
const RASL_R: u8 = 9;
const CRA: u8 = 21;

/// Upper bound for the number of decoding threads.
const MAX_THREADS: usize = 64;

/// Pictures to decode at a time when the caller leaves it to the decoder: some of them wait
/// for rows of others, so there are a few more than CPUs.
fn auto_threads(cpus: usize) -> usize {
    if cpus <= 1 {
        1
    } else {
        cpus + (cpus / 4).max(1)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Marking {
    Unused,
    Short,
    Long,
}

/// A picture in the decoded picture buffer.
struct Stored {
    pic: Arc<Picture>,
    poc: i32,
    marking: Marking,
    /// The frame to put out, still without its samples.
    waiting: Option<VideoFrame>,
    latency: u32,
    sps: Arc<Sps>,
}

/// The picture whose slices are being collected.
struct Current {
    sps: Arc<Sps>,
    pps: Arc<Pps>,
    layout: Arc<Layout>,
    poc: i32,
    /// Before, after, long-term: the pictures this one may refer to.
    sets: [Vec<Reference>; 3],
    frame: Option<VideoFrame>,
    slices: Vec<Slice>,
    /// Slice header for the dependent segments to come.
    last: Option<Arc<SliceHeader>>,
    /// Hash type and values of the SEI message.
    hash: Option<(u8, Vec<u8>)>,
    kinds: [bool; 3],
}

/// Computes the MD5 of its input.
pub type Md5 = fn(&[u8]) -> [u8; 16];

pub struct HevcDecoder {
    nal_length_size: Option<usize>,
    sps: [Option<Arc<Sps>>; 16],
    pps: [Option<Arc<Pps>>; 64],
    active: Option<Arc<Sps>>,
    current: Option<Box<Current>>,
    /// All pictures there are; those nobody else holds are used again.
    pictures: Vec<Arc<Picture>>,
    dpb: Vec<Stored>,
    /// Frames in output order; their samples are copied when they are taken.
    out: VecDeque<(VideoFrame, Arc<Picture>, Arc<Sps>)>,
    /// Pictures decoded at a time, and the threads for it if there are several.
    threads: usize,
    pool: Option<Pool>,
    /// Decodes on the thread of the caller.
    worker: Worker,
    /// POC of the last picture with TemporalId 0 that others may refer to.
    prev_poc: i32,
    /// The next picture begins a sequence.
    fresh: bool,
    /// Leading pictures of the last IRAP picture refer to what is not there.
    skip_leading: bool,
    /// The rest of a skipped picture's slices.
    skipping: bool,
    color: ColorInfo,
    hdr: Option<Arc<Hdr>>,
    sar: Rational,
    pts: Option<i64>,
    duration: i64,
    time_base: Rational,
    eof: bool,
    /// What went wrong with a picture that ended when the next one began.
    late_error: Option<Error>,
    check: Option<Md5>,
    checked: Arc<Checked>,
}

fn invalid(what: &str) -> Error {
    Error::invalid(format!("hevc: {what}"))
}

impl HevcDecoder {
    pub fn new(params: &CodecParameters) -> Result<HevcDecoder> {
        let mut d = HevcDecoder {
            nal_length_size: None,
            sps: Default::default(),
            pps: std::array::from_fn(|_| None),
            active: None,
            current: None,
            pictures: Vec::new(),
            dpb: Vec::new(),
            out: VecDeque::new(),
            threads: 1,
            pool: None,
            worker: Worker::default(),
            prev_poc: 0,
            fresh: true,
            skip_leading: true,
            skipping: false,
            color: params.color,
            hdr: None,
            sar: params.sar,
            pts: None,
            duration: 0,
            time_base: Rational::new(1, 25),
            eof: false,
            late_error: None,
            check: None,
            checked: Default::default(),
        };
        let e = &params.extradata;
        if e.len() >= 23 && e[0] == 1 && !is_annexb(e) {
            d.parse_hvcc(e)?;
        } else if is_annexb(e) {
            d.decode_nals(&annexb_nals(e), true)?;
        }
        Ok(d)
    }

    /// Decode up to `threads` pictures at a time; 0: as suits the machine. For the start of
    /// a stream.
    pub fn set_threads(&mut self, threads: usize) {
        self.threads = match threads {
            0 => std::thread::available_parallelism().map_or(1, |n| auto_threads(n.get())),
            n => n,
        }
        .min(MAX_THREADS);
        self.pool = None;
    }

    /// Compare every picture with the hash the stream has for it, and count.
    pub fn check_hashes(&mut self, md5: Md5) {
        self.check = Some(md5);
    }

    /// Pictures whose hash was right, and wrong, so far.
    pub fn checked(&self) -> (usize, usize) {
        if let Some(p) = &self.pool {
            p.finish();
        }
        (self.checked.right.load(Ordering::Relaxed), self.checked.wrong.load(Ordering::Relaxed))
    }

    fn parse_hvcc(&mut self, e: &[u8]) -> Result<()> {
        let short = || invalid("truncated hvcC");
        self.nal_length_size = Some((e[21] & 3) as usize + 1);
        let mut at = 23;
        let word = |at: usize| Some(u16::from_be_bytes([*e.get(at)?, *e.get(at + 1)?]) as usize);
        let mut nals = Vec::new();
        for _ in 0..e[22] {
            let n = word(at + 1).ok_or_else(short)?;
            at += 3;
            for _ in 0..n {
                let len = word(at).ok_or_else(short)?;
                nals.push(e.get(at + 2..at + 2 + len).ok_or_else(short)?);
                at += 2 + len;
            }
        }
        self.decode_nals(&nals, true)
    }

    /// `strict`: what cannot be decoded at all is an error at once (extradata).
    fn decode_nals(&mut self, nals: &[&[u8]], strict: bool) -> Result<()> {
        let mut first = Ok(());
        for nal in nals {
            if let Err(e) = self.decode_nal(nal) {
                if first.is_ok() && (!strict || matches!(e, Error::Unsupported(_))) {
                    first = Err(e);
                }
            }
        }
        first
    }

    fn decode_nal(&mut self, nal: &[u8]) -> Result<()> {
        if nal.len() < 2 {
            return Ok(());
        }
        let kind = nal[0] >> 1 & 63;
        let layer = (nal[0] & 1) << 5 | nal[1] >> 3;
        let temporal_id = (nal[1] & 7).wrapping_sub(1);
        if layer != 0 {
            return Ok(());
        }
        match kind {
            0..=9 | 16..=21 => self.slice(kind, temporal_id, &unescape_rbsp(&nal[2..])),
            33 => {
                let s = Sps::parse(&unescape_rbsp(&nal[2..]))?;
                if let Some(what) = s.unsupported() {
                    return Err(Error::Unsupported(format!("H.265 with {what} is not implemented")));
                }
                let id = s.id as usize;
                self.sps[id] = Some(Arc::new(s));
                Ok(())
            }
            34 => {
                let p = Pps::parse(&unescape_rbsp(&nal[2..]))?;
                let id = p.id as usize;
                self.pps[id] = Some(Arc::new(p));
                Ok(())
            }
            // end of sequence, end of bitstream
            36 | 37 => {
                let r = self.finish_picture();
                self.fresh = true;
                r
            }
            // messages before and behind a picture
            39 | 40 if kind == 39 || self.check.is_some() => {
                self.messages(&unescape_rbsp(&nal[2..]));
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn messages(&mut self, data: &[u8]) {
        let mut at = 0;
        while at + 2 < data.len() {
            let mut value = || {
                let mut v = 0;
                while data.get(at) == Some(&255) {
                    v += 255;
                    at += 1;
                }
                v += *data.get(at).unwrap_or(&0) as usize;
                at += 1;
                v
            };
            let (kind, size) = (value(), value());
            let Some(body) = data.get(at..at + size) else { return };
            if let (132, Some(c), [method, rest @ ..]) = (kind, &mut self.current, body) {
                c.hash = Some((*method, rest.to_vec()));
            }
            if matches!(kind, 137 | 144) {
                let mut hdr = self.hdr.as_deref().copied().unwrap_or_default();
                if hdr.sei(kind, body) && self.hdr.as_deref() != Some(&hdr) {
                    self.hdr = Some(Arc::new(hdr));
                }
            }
            at += size;
        }
    }

    // ------------------------------------------------------------------ slices

    fn slice(&mut self, nal_type: u8, temporal_id: u8, data: &[u8]) -> Result<()> {
        let (first, _, pps_id) = SliceHeader::start(&mut BitReader::new(data), nal_type)?;
        if first {
            let finished = self.finish_picture();
            self.skipping = false;
            if self.fresh && !is_irap(nal_type) || self.skip_leading && matches!(nal_type, RASL_N | RASL_R) {
                // nothing to refer to
                self.skipping = true;
            }
            if let Err(e) = finished {
                // that is about the picture before: this one is decoded all the same
                self.late_error.get_or_insert(e);
            }
        }
        if self.skipping {
            return Ok(());
        }
        let (sps, pps) = match &self.current {
            Some(c) if !first => (c.sps.clone(), c.pps.clone()),
            None if !first => return Err(invalid("slice without the start of its picture")),
            _ => {
                let pps = self.pps[pps_id as usize].clone().ok_or_else(|| invalid("missing PPS"))?;
                let sps = self.sps[pps.sps_id as usize].clone().ok_or_else(|| invalid("missing SPS"))?;
                (sps, pps)
            }
        };
        let last = self.current.as_ref().and_then(|c| c.last.as_deref());
        let header = Arc::new(SliceHeader::parse(data, nal_type, &sps, &pps, last)?);
        if first {
            // (the rest of a picture that cannot be decoded is passed over)
            self.skipping = true;
            self.start_picture(nal_type, temporal_id, sps, pps, &header)?;
            self.skipping = false;
        }
        let Some(c) = &mut self.current else { return Ok(()) };
        let refs = c.ref_lists(&header)?;
        c.last = Some(header.clone());
        c.kinds[header.kind as usize] = true;
        if c.slices.len() >= u16::MAX as usize {
            return Err(invalid("too many slices"));
        }
        c.slices.push(Slice { header, refs, data: SliceData::new(data) });
        Ok(())
    }

    fn start_picture(
        &mut self,
        nal_type: u8,
        temporal_id: u8,
        sps: Arc<Sps>,
        pps: Arc<Pps>,
        h: &SliceHeader,
    ) -> Result<()> {
        let irap = is_irap(nal_type);
        let layout = Arc::new(pps.layout(&sps)?);
        // a sequence starts: IDR, BLA, or CRA with nothing before it (NoRaslOutputFlag)
        let starts = irap && (nal_type != CRA || self.fresh);
        if irap {
            self.skip_leading = starts;
        }
        let max_lsb = 1i32 << sps.log2_max_poc_lsb;
        let msb = if starts {
            0
        } else {
            let (lsb, prev_lsb) = (h.poc_lsb as i32, self.prev_poc & (max_lsb - 1));
            let prev_msb = self.prev_poc - prev_lsb;
            if lsb < prev_lsb && prev_lsb - lsb >= max_lsb / 2 {
                prev_msb + max_lsb
            } else if lsb > prev_lsb && lsb - prev_lsb > max_lsb / 2 {
                prev_msb - max_lsb
            } else {
                prev_msb
            }
        };
        let poc = msb.wrapping_add(h.poc_lsb as i32);
        // (leading pictures and those no others of their layer refer to do not count)
        if temporal_id == 0 && !(RADL_N..=RASL_R).contains(&nal_type) && !(nal_type < 16 && nal_type % 2 == 0) {
            self.prev_poc = poc;
        }
        if starts {
            self.dpb.iter_mut().for_each(|p| p.marking = Marking::Unused);
            // (a CRA picture that starts a sequence says so without the flag)
            if nal_type == CRA || !self.fresh && h.no_output_of_prior_pics {
                self.dpb.iter_mut().for_each(|p| p.waiting = None);
            }
            self.flush_output();
        }
        self.fresh = false;
        self.active = Some(sps.clone());
        self.note_format(&sps);
        let sets = self.reference_sets(h, poc, &sps, is_idr(nal_type));
        self.dpb.retain(|p| p.marking != Marking::Unused || p.waiting.is_some());
        self.bump(&sps, true);
        let sets = sets?;
        let output = h.pic_output && !(self.skip_leading && matches!(nal_type, RASL_N | RASL_R));
        let frame = output.then(|| self.frame(&sps, irap));
        self.current = Some(Box::new(Current {
            sps,
            pps,
            layout,
            poc,
            sets,
            frame,
            slices: Vec::new(),
            last: None,
            hash: None,
            kinds: [false; 3],
        }));
        Ok(())
    }

    /// Colour and shape of the samples from the VUI, where it has them.
    fn note_format(&mut self, s: &Sps) {
        if s.sar.0 > 0 && s.sar.1 > 0 && s.sar != (1, 1) {
            self.sar = Rational::new(s.sar.0 as _, s.sar.1 as _);
        }
        if let Some(full) = s.full_range {
            self.color.range = if full { ColorRange::Full } else { ColorRange::Limited };
        }
        if let Some((primaries, transfer, matrix)) = s.colour {
            if primaries != 2 {
                self.color.primaries = primaries;
            }
            if transfer != 2 {
                self.color.transfer = transfer;
            }
            match matrix_of(matrix) {
                ColorMatrix::Unspecified => {}
                m => self.color.matrix = m,
            }
        }
    }

    fn frame(&self, s: &Sps, key: bool) -> VideoFrame {
        let format = format_of(s);
        let mut color = self.color;
        if !format.is_yuv() {
            // (the marks say what the samples are, not how to make YUV of them)
            (color.range, color.matrix) = (ColorRange::Unspecified, ColorMatrix::Unspecified);
        }
        VideoFrame {
            alpha: Default::default(),
            format,
            width: s.width - s.crop[0] - s.crop[1],
            height: s.height - s.crop[2] - s.crop[3],
            planes: Vec::new(),
            pts: self.pts,
            duration: self.duration,
            time_base: self.time_base,
            key,
            pict_type: PictureType::Unknown,
            color,
            chroma_loc: s.chroma_loc.map_or((s.chroma_format_idc == 1) as u8, |c| c + 1),
            field: 0,
            hold_us: 0,
            sar: self.sar,
            metadata: None,
            hints: None,
            hdr: self.hdr.clone(),
        }
    }

    /// The reference picture set (8.3.2): marks the pictures, and finds those the current one refers to.
    fn reference_sets(&mut self, h: &SliceHeader, poc: i32, sps: &Arc<Sps>, idr: bool) -> Result<[Vec<Reference>; 3]> {
        let mut sets: [Vec<Reference>; 3] = Default::default();
        if idr {
            self.dpb.iter_mut().for_each(|p| p.marking = Marking::Unused);
            return Ok(sets);
        }
        let low = (1i32 << sps.log2_max_poc_lsb) - 1;
        let mut keep = vec![Marking::Unused; self.dpb.len()];
        let mut wanted = Vec::new();
        for (value, whole, used) in &h.lt_refs {
            let value = if *whole { value.wrapping_add(poc - (poc & low)) } else { *value };
            let found = self.dpb.iter().position(|p| {
                p.marking != Marking::Unused && if *whole { p.poc == value } else { p.poc & low == value }
            });
            wanted.push((2, value, *used, found, Marking::Long));
        }
        for (set, list) in [(0, &h.st_rps.before), (1, &h.st_rps.after)] {
            for (delta, used) in list {
                let value = poc.wrapping_add(*delta);
                let long = |i: usize| wanted.iter().any(|w| w.3 == Some(i) && w.4 == Marking::Long);
                let found = (0..self.dpb.len())
                    .find(|i| self.dpb[*i].marking == Marking::Short && self.dpb[*i].poc == value && !long(*i));
                wanted.push((set, value, *used, found, Marking::Short));
            }
        }
        for w in &wanted {
            if let Some(i) = w.3 {
                keep[i] = w.4;
            }
        }
        for (p, k) in self.dpb.iter_mut().zip(keep) {
            p.marking = k;
        }
        let mut missing = None;
        for (set, value, used, found, marking) in wanted {
            let fits = |p: &Stored| {
                p.sps.width == sps.width
                    && p.sps.height == sps.height
                    && p.sps.chroma_format_idc == sps.chroma_format_idc
                    && (p.sps.bit_depth_luma, p.sps.bit_depth_chroma) == (sps.bit_depth_luma, sps.bit_depth_chroma)
                    && p.sps.log2_ctb == sps.log2_ctb
            };
            let Some(i) = found.filter(|i| fits(&self.dpb[*i])) else {
                // the picture was lost, or could not be decoded for want of another
                if used && missing.is_none() {
                    missing = Some(value);
                }
                continue;
            };
            let pic = self.dpb[i].pic.clone();
            if used {
                sets[set].push(Reference { pic, poc: value, long_term: marking == Marking::Long });
            }
        }
        // (the POC of a long-term picture given by its low bits is that of the picture)
        for r in &mut sets[2] {
            if let Some(p) = self.dpb.iter().find(|p| Arc::ptr_eq(&p.pic, &r.pic)) {
                r.poc = p.poc;
            }
        }
        match missing {
            Some(poc) => Err(invalid(&format!("the reference picture with POC {poc} is missing"))),
            None => Ok(sets),
        }
    }

    // ------------------------------------------------------------------ output

    /// Put out what the limits of the sequence do not allow to hold back.
    fn bump(&mut self, sps: &Sps, before: bool) {
        loop {
            let waiting = self.dpb.iter().filter(|p| p.waiting.is_some()).count();
            let late = sps.max_latency_plus1 != 0
                && self.dpb.iter().any(|p| {
                    p.waiting.is_some()
                        && p.latency as usize >= sps.max_num_reorder + sps.max_latency_plus1 as usize - 1
                });
            let full = before && self.dpb.len() >= sps.max_dec_pic_buffering;
            if waiting == 0 || !(waiting > sps.max_num_reorder || late || full) {
                return;
            }
            self.output_next();
        }
    }

    fn output_next(&mut self) {
        let next = (0..self.dpb.len()).filter(|i| self.dpb[*i].waiting.is_some()).min_by_key(|i| self.dpb[*i].poc);
        let Some(i) = next else { return };
        let p = &mut self.dpb[i];
        if let Some(f) = p.waiting.take() {
            self.out.push_back((f, p.pic.clone(), p.sps.clone()));
        }
        if self.dpb[i].marking == Marking::Unused {
            self.dpb.remove(i);
        }
    }

    fn flush_output(&mut self) {
        while self.dpb.iter().any(|p| p.waiting.is_some()) {
            self.output_next();
        }
    }

    /// A picture nobody uses, for the slices given.
    fn picture(&mut self, sps: &Sps, slices: Vec<SliceRefs>) -> Arc<Picture> {
        self.pictures.retain(|p| Arc::strong_count(p) > 1 || p.fits(sps));
        // (one of another size may have been let go of by a thread since the line above)
        for p in self.pictures.iter_mut().filter(|p| p.fits(sps)) {
            if let Some(free) = Arc::get_mut(p) {
                free.restart(slices);
                return p.clone();
            }
        }
        let mut p = Picture::new(sps);
        p.restart(slices);
        let p = Arc::new(p);
        self.pictures.push(p.clone());
        p
    }

    /// All slices of the current picture are there: decode it, or have it decoded.
    fn finish_picture(&mut self) -> Result<()> {
        let Some(c) = self.current.take() else { return Ok(()) };
        let c = *c;
        let mut refs: Vec<SliceRefs> = c
            .slices
            .iter()
            .map(|s| SliceRefs([0, 1].map(|l| s.refs[l].iter().map(|r| (r.poc, r.long_term)).collect())))
            .collect();
        if refs.is_empty() {
            refs.push(SliceRefs::default());
        }
        let sps = c.sps;
        let pic = self.picture(&sps, refs);
        let waiting = c.frame.map(|mut f| {
            f.pict_type = match c.kinds {
                [true, ..] => PictureType::B,
                [_, true, _] => PictureType::P,
                _ => PictureType::I,
            };
            f
        });
        let job = Job {
            sps: sps.clone(),
            pps: c.pps,
            layout: c.layout,
            pic: pic.clone(),
            poc: c.poc,
            slices: c.slices,
            substitute: c.sets.iter().flatten().next().map(|r| r.pic.clone()),
            hash: self.check.zip(c.hash).map(|(md5, (method, want))| (method, want, md5, self.checked.clone())),
        };
        if self.threads > 1 && self.pool.is_none() {
            let pool = Pool::new(self.threads);
            match pool.size() {
                0 => self.threads = 1,
                _ => self.pool = Some(pool),
            }
        }
        let result = match &self.pool {
            Some(pool) => {
                pool.submit(job);
                pool.take_error().map_or(Ok(()), Err)
            }
            None => self.worker.run(&job, &AtomicBool::new(false)),
        };
        if waiting.is_some() {
            self.dpb.iter_mut().filter(|p| p.waiting.is_some()).for_each(|p| p.latency += 1);
        }
        self.dpb.push(Stored { pic, poc: c.poc, marking: Marking::Short, waiting, latency: 0, sps: sps.clone() });
        self.bump(&sps, false);
        result
    }
}

/// Bits a sample has in frames.
fn frame_depth(s: &Sps) -> u8 {
    match s.bit_depth_luma.max(if s.planes() > 1 { s.bit_depth_chroma } else { 0 }) {
        8 => 8,
        9 | 10 => 10,
        _ => 12,
    }
}

fn format_of(s: &Sps) -> PixelFormat {
    use PixelFormat::*;
    let by_depth = match s.chroma_format_idc {
        0 => [Gray8, Gray10le, Gray12le],
        1 => [Yuv420p, Yuv420p10le, Yuv420p12le],
        2 => [Yuv422p, Yuv422p10le, Yuv422p12le],
        // (the planes are G, B, R in the stream as well)
        _ if s.is_rgb() => [Gbrp, Gbrp10le, Gbrp12le],
        _ => [Yuv444p, Yuv444p10le, Yuv444p12le],
    };
    by_depth[(frame_depth(s) as usize - 8) / 2]
}

fn matrix_of(code: u8) -> ColorMatrix {
    match code {
        1 => ColorMatrix::Bt709,
        5 => ColorMatrix::Bt601,
        6 => ColorMatrix::Smpte170m,
        9 | 10 => ColorMatrix::Bt2020,
        _ => ColorMatrix::Unspecified,
    }
}

/// The visible part of a picture, once it is finished: the picture itself where all of its
/// columns are visible, otherwise a copy.
fn planes(p: &Arc<Picture>, s: &Sps) -> Vec<Plane> {
    p.wait(DONE);
    let depths = [s.bit_depth_luma, s.bit_depth_chroma, s.bit_depth_chroma];
    (0..s.planes())
        .map(|c| {
            let (across, down) = s.sub(c);
            let (x, y) = (s.crop[0] >> across, s.crop[2] >> down);
            let (w, h) = ((s.width - s.crop[0] - s.crop[1]) >> across, (s.height - s.crop[2] - s.crop[3]) >> down);
            let (stride, len) = (p.size[c].0, p.size[c].0 * p.size[c].1);
            if w == stride && depths[c] == frame_depth(s) && cfg!(target_endian = "little") {
                // SAFETY: finished, and not written again while somebody holds the picture
                // (`Decoder::picture`), as the plane does from now on.
                let (start, bytes) = unsafe {
                    match &p.samples {
                        Samples::Eight(d) => (d[c].get(y * w..(y + h) * w).as_ptr(), 1),
                        Samples::High(d) => (d[c].get(y * w..(y + h) * w).as_ptr().cast::<u8>(), 2),
                    }
                };
                // SAFETY: as above.
                let data = unsafe { fffmpeg_core::Samples::lent(start, w * h * bytes, p.clone()) };
                return Plane { data, stride: w * bytes };
            }
            let rows = (y..y + h).map(|r| r * stride + x..r * stride + x + w);
            match &p.samples {
                Samples::Eight(d) => {
                    // SAFETY (both kinds): finished, and not used again while it is held here.
                    let d = unsafe { d[c].get(0..len) };
                    let mut data = planepool::take(w * h);
                    rows.for_each(|r| data.extend_from_slice(&d[r]));
                    Plane { data: data.into(), stride: w }
                }
                Samples::High(d) => {
                    let d = unsafe { d[c].get(0..len) };
                    // planes of fewer bits than the format are brought up to it
                    let up = (frame_depth(s) - depths[c]) as u32;
                    let mut data = planepool::take(w * h * 2);
                    for r in rows {
                        let row = &d[r];
                        if up == 0 && cfg!(target_endian = "little") {
                            // SAFETY: samples without padding, as the bytes they are made of.
                            data.extend_from_slice(unsafe {
                                std::slice::from_raw_parts(row.as_ptr().cast::<u8>(), 2 * row.len())
                            });
                        } else {
                            data.extend(row.iter().flat_map(|v| (v << up).to_le_bytes()));
                        }
                    }
                    Plane { data: data.into(), stride: w * 2 }
                }
            }
        })
        .collect()
}

impl Current {
    /// The reference picture lists of a slice (8.3.4).
    fn ref_lists(&self, h: &SliceHeader) -> Result<[Vec<Reference>; 2]> {
        let mut lists: [Vec<Reference>; 2] = Default::default();
        if h.kind == SliceType::I {
            return Ok(lists);
        }
        let [before, after, long] = &self.sets;
        for (l, list) in lists.iter_mut().enumerate() {
            let order = if l == 0 { [before, after, long] } else { [after, before, long] };
            let all: Vec<&Reference> = order.into_iter().flatten().collect();
            if all.is_empty() {
                return Err(invalid("slice without reference pictures"));
            }
            for i in 0..h.num_refs[l] {
                let at = h.list_entries[l].as_ref().map_or(i % all.len(), |e| e[i] as usize);
                list.push((*all.get(at).ok_or_else(|| invalid("reference list"))?).clone());
            }
        }
        Ok(lists)
    }
}

impl Decoder for HevcDecoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        if packet.data.is_empty() {
            return Ok(());
        }
        self.eof = false;
        if packet.time_base.num != 0 && packet.time_base.den != 0 {
            self.time_base = packet.time_base;
        }
        (self.pts, self.duration) = (packet.pts.or(packet.dts), packet.duration);
        let r = match self.nal_length_size {
            Some(n) => {
                let nals = length_prefixed_nals(&packet.data, n)?;
                self.decode_nals(&nals, false)
            }
            None => self.decode_nals(&annexb_nals(&packet.data), false),
        };
        let r = r.and(self.finish_picture());
        r.and(self.late_error.take().map_or(Ok(()), Err))
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        // a frame that is still being decoded is worth waiting for only at the end, or when
        // enough others are under way
        let ready = self.eof || self.out.len() > self.threads || self.threads == 1;
        let next = self.out.front().is_some_and(|(_, p, _)| ready || p.finished());
        match next.then(|| self.out.pop_front()).flatten() {
            Some((mut f, pic, sps)) => {
                f.planes = planes(&pic, &sps);
                Ok(Frame::Video(f))
            }
            None if self.eof => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }

    fn flush(&mut self) -> Result<()> {
        if self.eof {
            return Ok(());
        }
        self.eof = true;
        let r = self.finish_picture();
        self.flush_output();
        if let Some(pool) = &self.pool {
            pool.finish();
            return r.and(pool.take_error().map_or(Ok(()), Err));
        }
        r
    }

    fn reset(&mut self) {
        if let Some(pool) = &self.pool {
            pool.cancel();
        }
        self.current = None;
        self.dpb.clear();
        self.out.clear();
        self.fresh = true;
        self.skip_leading = true;
        self.skipping = false;
        self.eof = false;
    }
}

/// Factory with the signature the registry expects.
///
/// Option `threads`: pictures decoded at a time; 0 or absent: as suits the machine.
pub fn make_decoder(params: &CodecParameters, opts: &Options) -> Result<Box<dyn Decoder>> {
    let mut d = HevcDecoder::new(params)?;
    d.set_threads(opts.get("threads").and_then(|v| v.parse().ok()).unwrap_or(0));
    Ok(Box::new(d))
}
