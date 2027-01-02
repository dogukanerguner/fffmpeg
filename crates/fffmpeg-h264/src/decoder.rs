//! The decoder object: NAL unit handling, picture management (reference marking,
//! reference lists, picture order count), output ordering and the `Decoder` trait.
use crate::bits::{BitReader, PADDING};
use crate::ctx::*;
use crate::dsp::Dsp;
use crate::pic::{PicBuf, Picture, DONE, REF_LONG, REF_NONE, REF_SHORT};
use crate::ps::{parse_pps, parse_sps, Format, Pps, Sps};
use crate::slice::{parse_slice_header, SliceHeader, SliceTask};
use crate::thread::{Job, Pool};
use fffmpeg_core::h26x::is_mp4_extradata;
use fffmpeg_core::{
    CodecParameters, ColorInfo, ColorMatrix, Decoder, Error, Frame, Hdr, Options, Packet, PictureType, PixelFormat,
    Plane, Rational, Result, VideoFrame,
};
use std::collections::VecDeque;
use std::sync::Arc;

/// Size of the POC history used to detect reordering.
const POC_HISTORY: usize = 16;
/// Upper bound for the picture pool: 16 references, 16 delayed pictures, the current
/// picture and some slack for synthetic ones.
const MAX_PICTURES: usize = 40;
/// Pictures decoded ahead in the beginning, and when whoever takes them has some waiting: it is
/// the slower one, and each of them takes memory twice (as a reference and as a frame).
const AHEAD_SUPPLIED: usize = 4;
/// Otherwise there is one more of them with every so many packets, up to one per thread.
const AHEAD_GROWS: usize = 2;
/// Idle picture buffers that are kept then.
const IDLE_SUPPLIED: usize = 2;
/// Picture buffers that were idle for this many pictures in a row are released.
const TRIM_WINDOW: usize = 16;
/// Upper bound for the number of decoding threads.
const MAX_THREADS: usize = 64;

/// Number of pictures decoded concurrently for a given number of CPUs when the caller
/// leaves the choice to the decoder: a quarter more than CPUs, at least one more.
///
/// A picture spends part of its time waiting for rows of its reference pictures, most
/// of all a cheap B picture behind an expensive P picture. With one picture per CPU
/// these waits leave CPUs idle. More pictures than this gain little and cost memory: on
/// four CPUs, five at a time keep them 90 % busy on camera content; with eight it is 94 %,
/// but they need more cache and the time stays the same.
fn auto_threads(cpus: usize) -> usize {
    if cpus <= 1 {
        1
    } else {
        cpus + (cpus / 4).max(1)
    }
}

/// Timestamp information taken from the packet that carried a picture.
#[derive(Clone, Copy)]
struct PacketInfo {
    pts: Option<i64>,
    duration: i64,
    time_base: Rational,
}

/// State of the picture being decoded that is needed when it is finished.
struct Current {
    slot: usize,
    nal_ref_idc: u8,
    idr: bool,
    frame_num: i32,
    pps_id: u8,
    poc_lsb: i32,
    idr_pic_id: u32,
    long_term_reference: bool,
    adaptive_marking: bool,
    mmco: [crate::slice::Op; crate::slice::MAX_OPS],
    mmco_count: usize,
    poc_msb: i32,
    frame_num_offset: i32,
    /// `PICT_FRAME`, or the field being decoded.
    structure: u8,
    /// The field completes the frame its slot already holds one field of.
    second_field: bool,
    /// A first field that is output even if its second field never comes.
    output_alone: bool,
    /// The decode job of the picture (frame threading only).
    job: Option<Arc<Job>>,
    /// `first_mb_in_slice` of the last slice handed to the job.
    last_first_mb: usize,
}

/// What tells the slices of one picture from those of the next.
#[derive(Clone, Copy)]
struct PicIdent {
    structure: u8,
    frame_num: i32,
    pps_id: u8,
    idr: bool,
    reference: bool,
    poc_lsb: i32,
    idr_pic_id: u32,
}

impl PicIdent {
    fn of(c: &Current) -> PicIdent {
        PicIdent {
            structure: c.structure,
            frame_num: c.frame_num,
            pps_id: c.pps_id,
            idr: c.idr,
            reference: c.nal_ref_idc != 0,
            poc_lsb: c.poc_lsb,
            idr_pic_id: c.idr_pic_id,
        }
    }

    /// A slice with header `h` starts another picture than this one.
    fn differs(&self, h: &SliceHeader, ref_idc: u8, sps: &Sps) -> bool {
        h.first_mb == 0
            || self.structure != h.structure
            || self.frame_num != h.frame_num
            || self.pps_id != h.pps_id
            || self.idr != h.idr
            || self.reference != (ref_idc != 0)
            || (sps.poc_type == 0 && self.poc_lsb != h.poc_lsb)
            || (h.idr && self.idr_pic_id != h.idr_pic_id)
    }
}

/// A decoded field waiting for the other field of its frame.
struct FirstField {
    slot: usize,
    structure: u8,
    frame_num: i32,
    is_ref: bool,
    /// Output the frame even if it stays incomplete.
    output_alone: bool,
}

/// An entry of the output queue.
enum Output {
    Ready(VideoFrame),
    /// The picture is decoded by a job. A picture without a buffer is decoded into its
    /// planes; one with a buffer is copied from it (with this cropping) only when it
    /// is its turn, so that pictures waiting in the queue have no second copy.
    Pending(Arc<Job>, VideoFrame, Option<(Arc<PicBuf>, [usize; 4])>),
}

/// Native H.264 decoder.
pub struct H264Decoder {
    sps: Vec<Option<Arc<Sps>>>,
    pps: Vec<Option<Arc<Pps>>>,
    active_sps: Option<Arc<Sps>>,
    /// Decoding context of the single-threaded path.
    ctx: Box<Ctx>,
    dsp: Dsp,
    /// `dsp` with the kernels for the sample format of the active sequence.
    format_dsp: Dsp,
    /// Number of pictures decoded concurrently; 1 = decode on the calling thread.
    threads: usize,
    pool: Option<Pool>,
    /// See [`Decoder::supplied`].
    supplied: bool,
    /// Pictures decoded ahead, times `AHEAD_GROWS`.
    ahead: usize,
    /// Test aid, see `set_poison`.
    poison: bool,
    pics: Vec<Picture>,
    cur: Option<Current>,
    /// Without frame threading: the picture that was finished as soon as its last
    /// macroblock was decoded, until the next picture starts.
    completed: Option<PicIdent>,
    /// The last picture was a first field: the next one may complete its frame.
    first_field: Option<FirstField>,
    /// Fields that stayed without their second field since the last complete pair.
    missing_fields: u32,
    /// Short term references, most recently decoded first.
    short_refs: Vec<usize>,
    long_refs: [Option<usize>; 16],
    /// Decoded pictures waiting for output, in decoding order.
    delayed: Vec<usize>,
    out: VecDeque<Output>,
    next_pic_id: i32,
    /// Frames carry the coding decisions of their pictures ([`fffmpeg_core::hints`]).
    hints: bool,
    /// The least number of idle picture buffers seen in the current window of
    /// `idle_window` pictures (see `trim_buffers`).
    idle_min: usize,
    idle_window: usize,

    prev_poc_msb: i32,
    prev_poc_lsb: i32,
    prev_frame_num: i32,
    prev_frame_num_offset: i32,
    prev_ref_frame_num: i32,

    last_pocs: [i32; POC_HISTORY],
    next_output_poc: i32,
    reorder_depth: usize,

    /// `Some(n)`: packets hold NAL units prefixed with `n` byte lengths.
    nal_length_size: Option<usize>,
    rbsp: Vec<u8>,
    /// A decodable entry point (IDR or recovery point) has been seen.
    synced: bool,
    /// Pictures that precede this POC are leftovers of an open GOP and are dropped.
    recovery_poc: Option<i32>,
    recovery_point_pending: bool,
    hdr: Option<Arc<Hdr>>,
    /// The previous picture carried memory management operation 5.
    reset_pending: bool,
    eof: bool,
    packet: PacketInfo,
    sar: Rational,
    color: ColorInfo,
}

/// The pixel format of the frames given out. (The parameter sets of other combinations
/// are rejected.)
fn pixel_format(f: Format) -> PixelFormat {
    match (f.chroma, f.depth) {
        (3, 8) if f.rgb => PixelFormat::Gbrp,
        (3, 10) if f.rgb => PixelFormat::Gbrp10le,
        (3, _) if f.rgb => PixelFormat::Gbrp12le,
        (3, 8) => PixelFormat::Yuv444p,
        (3, 10) => PixelFormat::Yuv444p10le,
        (3, _) => PixelFormat::Yuv444p12le,
        (2, 8) => PixelFormat::Yuv422p,
        (2, 10) => PixelFormat::Yuv422p10le,
        (2, _) => PixelFormat::Yuv422p12le,
        (_, 8) => PixelFormat::Yuv420p,
        (_, 10) => PixelFormat::Yuv420p10le,
        _ => PixelFormat::Yuv420p12le,
    }
}

/// The kernels for a sample format.
fn dsp_for(base: &Dsp, f: Format) -> Option<Dsp> {
    if f.ext() {
        crate::deep::table(base, f.depth, f.chroma == 2)
    } else {
        Some(*base)
    }
}

/// Empty planes for a copy of the picture in `buf`.
fn output_planes(buf: &PicBuf) -> Vec<Plane> {
    if buf.format.ext() {
        Vec::new()
    } else {
        alloc_frame_planes(buf.mb_w, buf.mb_h)
    }
}

fn find_start_code(data: &[u8], from: usize) -> Option<usize> {
    let mut i = from;
    while i + 3 <= data.len() {
        if data[i + 2] > 1 {
            i += 3;
        } else if data[i] == 0 && data[i + 1] == 0 && data[i + 2] == 1 {
            return Some(i);
        } else {
            i += 1;
        }
    }
    None
}

impl H264Decoder {
    /// Create a decoder for the stream described by `params`. Parameter sets found in
    /// the extradata are parsed immediately, so unsupported streams fail here.
    pub fn new(params: &CodecParameters) -> Result<H264Decoder> {
        let mut d = H264Decoder {
            sps: vec![None; 32],
            pps: (0..256).map(|_| None).collect(),
            active_sps: None,
            ctx: Box::new(Ctx::new(crate::dsp::default_dsp())),
            dsp: crate::dsp::default_dsp(),
            format_dsp: crate::dsp::default_dsp(),
            supplied: false,
            ahead: AHEAD_SUPPLIED * AHEAD_GROWS,
            threads: 1,
            pool: None,
            poison: false,
            pics: Vec::new(),
            cur: None,
            completed: None,
            first_field: None,
            missing_fields: 0,
            short_refs: Vec::new(),
            long_refs: [None; 16],
            delayed: Vec::new(),
            out: VecDeque::new(),
            next_pic_id: 0,
            hints: false,
            idle_min: usize::MAX,
            idle_window: 0,
            prev_poc_msb: 0,
            prev_poc_lsb: 0,
            prev_frame_num: 0,
            prev_frame_num_offset: 0,
            prev_ref_frame_num: 0,
            last_pocs: [i32::MIN; POC_HISTORY],
            next_output_poc: i32::MIN,
            reorder_depth: 0,
            nal_length_size: None,
            rbsp: Vec::new(),
            synced: false,
            recovery_poc: None,
            recovery_point_pending: false,
            hdr: None,
            reset_pending: false,
            eof: false,
            packet: PacketInfo { pts: None, duration: 0, time_base: Rational::MICROS },
            sar: params.sar,
            color: params.color,
        };
        let extra = &params.extradata;
        if is_mp4_extradata(extra) {
            d.nal_length_size = Some((extra[4] & 3) as usize + 1);
            d.parse_avcc(extra)?;
        } else if !extra.is_empty() {
            d.decode_annexb(extra, true)?;
        }
        Ok(d)
    }

    /// Let the frames carry the coding decisions of their pictures ([`fffmpeg_core::hints`]),
    /// for an encoder that codes them again. Pictures nothing predicts from are then decoded
    /// into a buffer like the others and copied, which costs a little.
    pub fn set_hints(&mut self, on: bool) {
        self.hints = on;
    }

    /// Replace the pixel kernels used by this decoder.
    pub fn set_dsp(&mut self, dsp: Dsp) {
        self.dsp = dsp;
        self.format_dsp = dsp;
        if let Some(sps) = &self.active_sps {
            self.format_dsp = dsp_for(&dsp, sps.format).unwrap_or(dsp);
        }
        self.ctx.dsp = self.format_dsp;
    }

    /// Create a decoder that decodes up to `threads` pictures concurrently
    /// (0 = chosen from the available CPUs, 1 = everything on the calling thread).
    pub fn with_threads(params: &CodecParameters, threads: usize) -> Result<H264Decoder> {
        let mut d = H264Decoder::new(params)?;
        d.set_threads(threads);
        Ok(d)
    }

    /// Change the number of decoding threads (see [`H264Decoder::with_threads`]).
    /// Pictures that are being decoded are abandoned, as with `reset`.
    pub fn set_threads(&mut self, threads: usize) {
        let n = if threads == 0 {
            std::thread::available_parallelism().map_or(1, |n| auto_threads(n.get()))
        } else {
            threads
        };
        let n = n.min(MAX_THREADS);
        if n != self.threads {
            Decoder::reset(self);
            self.pool = None;
            self.threads = n;
        }
    }

    /// Test aid: before a picture is decoded, fill its storage with data that is wrong
    /// but looks valid, so that a read of something not decoded yet (a missing wait
    /// between threads, a border that was not written) changes the output instead of
    /// going unnoticed because the memory still holds a similar older picture.
    #[doc(hidden)]
    pub fn set_poison(&mut self, on: bool) {
        self.poison = on;
        self.ctx.poison = on;
    }

    /// The worker pool, started on first use. `None` when no thread could be started.
    fn pool(&mut self) -> Option<&Pool> {
        if self.pool.is_none() && self.threads > 1 {
            let pool = Pool::new(self.threads);
            if pool.size() == 0 {
                self.threads = 1;
            } else {
                self.pool = Some(pool);
            }
        }
        self.pool.as_ref()
    }

    fn parse_avcc(&mut self, e: &[u8]) -> Result<()> {
        let short = || Error::invalid("H.264: truncated avcC");
        let mut pos = 5;
        for round in 0..2 {
            let mut n = *e.get(pos).ok_or_else(short)? as usize;
            if round == 0 {
                n &= 31;
            }
            pos += 1;
            for _ in 0..n {
                if pos + 2 > e.len() {
                    return Err(short());
                }
                let len = u16::from_be_bytes([e[pos], e[pos + 1]]) as usize;
                pos += 2;
                let nal = e.get(pos..pos + len).ok_or_else(short)?;
                pos += len;
                self.decode_nal(nal, true)?;
            }
        }
        Ok(())
    }

    fn decode_annexb(&mut self, data: &[u8], strict: bool) -> Result<()> {
        let mut result = Ok(());
        let mut start = match find_start_code(data, 0) {
            Some(i) => i + 3,
            None => return Ok(()),
        };
        loop {
            let next = find_start_code(data, start);
            let mut end = next.unwrap_or(data.len());
            while end > start && data[end - 1] == 0 {
                end -= 1;
            }
            if end > start {
                if let Err(e) = self.decode_nal(&data[start..end], strict) {
                    if result.is_ok() {
                        result = Err(e);
                    }
                }
            }
            match next {
                Some(i) => start = i + 3,
                None => return result,
            }
        }
    }

    fn decode_length_prefixed(&mut self, data: &[u8], n: usize) -> Result<()> {
        let mut result = Ok(());
        let mut pos = 0;
        while pos + n <= data.len() {
            let mut len = 0usize;
            for b in &data[pos..pos + n] {
                len = (len << 8) | *b as usize;
            }
            pos += n;
            if len > data.len() - pos {
                if result.is_ok() {
                    result = Err(Error::invalid("H.264: NAL unit length exceeds the packet size"));
                }
                break;
            }
            if len > 0 {
                if let Err(e) = self.decode_nal(&data[pos..pos + len], false) {
                    if result.is_ok() {
                        result = Err(e);
                    }
                }
            }
            pos += len;
        }
        result
    }

    /// Remove emulation prevention bytes from the NAL payload (header excluded) into the
    /// reusable RBSP buffer. Returns the RBSP length; the buffer is padded behind it.
    fn unescape(&mut self, payload: &[u8]) -> usize {
        let out = &mut self.rbsp;
        out.clear();
        out.reserve(payload.len() + PADDING);
        let mut start = 0;
        let mut i = 2;
        while i < payload.len() {
            if payload[i] > 3 {
                i += 3;
            } else if payload[i] == 3 && payload[i - 1] == 0 && payload[i - 2] == 0 {
                out.extend_from_slice(&payload[start..i]);
                start = i + 1;
                i += 3;
            } else {
                i += 1;
            }
        }
        out.extend_from_slice(&payload[start..]);
        let len = out.len();
        out.resize(len + PADDING, 0);
        len
    }

    /// Bit position of the RBSP stop bit (or the size in bits when there is none).
    fn stop_bit(&self, len: usize) -> usize {
        let mut n = len;
        while n > 0 && self.rbsp[n - 1] == 0 {
            n -= 1;
        }
        if n == 0 {
            return 0;
        }
        (n - 1) * 8 + 7 - self.rbsp[n - 1].trailing_zeros() as usize
    }

    /// Decode one NAL unit. `strict`: also report unsupported / broken parameter sets
    /// (used for extradata); in-band the error is returned either way.
    fn decode_nal(&mut self, nal: &[u8], _strict: bool) -> Result<()> {
        let Some(&header) = nal.first() else { return Ok(()) };
        if header & 0x80 != 0 {
            return Err(Error::invalid("H.264: forbidden_zero_bit set"));
        }
        let nal_type = header & 31;
        let ref_idc = (header >> 5) & 3;
        match nal_type {
            1 | 5 => {
                let len = self.unescape(&nal[1..]);
                self.decode_slice(nal_type, ref_idc, len)
            }
            2..=4 => Err(Error::unsupported("native H.264 decoder: data partitioning is not supported")),
            6 => {
                let len = self.unescape(&nal[1..]);
                self.parse_sei(len);
                Ok(())
            }
            7 => {
                let len = self.unescape(&nal[1..]);
                // SAFETY: `rbsp` holds `len` bytes followed by PADDING zero bytes.
                let mut br = unsafe { BitReader::new(self.rbsp.as_ptr(), len) };
                let sps = parse_sps(&mut br)?;
                let id = sps.id as usize;
                if self.sps[id].as_deref() != Some(&sps) {
                    self.sps[id] = Some(Arc::new(sps));
                }
                Ok(())
            }
            8 => {
                let len = self.unescape(&nal[1..]);
                let stop = self.stop_bit(len);
                // SAFETY: as above.
                let mut br = unsafe { BitReader::new(self.rbsp.as_ptr(), len) };
                let sps = &self.sps;
                let pps = parse_pps(&mut br, stop, |id| sps[id as usize & 31].as_deref())?;
                let id = pps.id as usize;
                self.pps[id] = Some(Arc::new(pps));
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn parse_sei(&mut self, len: usize) {
        let d = &self.rbsp[..len];
        let mut pos = 0;
        while pos + 2 <= d.len() {
            let mut ty = 0usize;
            while pos < d.len() && d[pos] == 0xff {
                ty += 255;
                pos += 1;
            }
            if pos >= d.len() {
                return;
            }
            ty += d[pos] as usize;
            pos += 1;
            let mut size = 0usize;
            while pos < d.len() && d[pos] == 0xff {
                size += 255;
                pos += 1;
            }
            if pos >= d.len() {
                return;
            }
            size += d[pos] as usize;
            pos += 1;
            if ty == 6 {
                self.recovery_point_pending = true;
            }
            if matches!(ty, 137 | 144) {
                let mut hdr = self.hdr.as_deref().copied().unwrap_or_default();
                if d.get(pos..pos + size).is_some_and(|b| hdr.sei(ty, b)) && self.hdr.as_deref() != Some(&hdr) {
                    self.hdr = Some(Arc::new(hdr));
                }
            }
            pos += size;
        }
    }

    // -----------------------------------------------------------------------------
    // Sequence activation and the picture pool
    // -----------------------------------------------------------------------------

    fn activate_sps(&mut self, sps: &Arc<Sps>) -> Result<()> {
        if let Some(a) = &self.active_sps {
            if Arc::ptr_eq(a, sps) {
                return Ok(());
            }
        }
        let format_dsp = dsp_for(&self.dsp, sps.format)
            .ok_or_else(|| Error::unsupported("native H.264 decoder: this bit depth is not supported"))?;
        let same_geometry = self
            .active_sps
            .as_ref()
            .is_some_and(|a| a.mb_width == sps.mb_width && a.mb_height == sps.mb_height && a.format == sps.format);
        if !same_geometry {
            // A new coded size starts a new sequence: everything decoded so far goes out.
            self.finish_picture();
            self.close_first_field();
            self.flush_delayed();
            self.short_refs.clear();
            self.long_refs = [None; 16];
            // Jobs still decoding keep their pictures alive on their own.
            self.pics.clear();
        }
        // Without a bitstream restriction only picture order count type 2 rules out
        // reordering (Baseline streams reorder too, with several reference frames):
        // every other stream gets the delay its level allows, as the standard infers.
        self.reorder_depth = if sps.bitstream_restriction {
            sps.num_reorder_frames as usize
        } else if sps.poc_type == 2 {
            0
        } else {
            sps.level_dpb_frames() as usize
        }
        .max(if same_geometry { self.reorder_depth } else { 0 })
        .min(16);
        if sps.sar.num > 0 && sps.sar.den > 0 && sps.sar != Rational::new(1, 1) {
            self.sar = sps.sar;
        }
        if sps.color != ColorInfo::UNSPECIFIED {
            let mut c = sps.color;
            if c.matrix == ColorMatrix::Unspecified {
                c.matrix = self.color.matrix;
            }
            if c.primaries == 2 {
                c.primaries = self.color.primaries;
            }
            if c.transfer == 2 {
                c.transfer = self.color.transfer;
            }
            self.color = c;
        }
        self.format_dsp = format_dsp;
        self.ctx.dsp = format_dsp;
        self.active_sps = Some(sps.clone());
        Ok(())
    }

    /// Find or create a free picture slot. With `need_buf` the slot gets sample and
    /// motion storage; pictures decoded straight into their output frame do without.
    fn alloc_picture(&mut self, need_buf: bool) -> Result<usize> {
        if self.supplied && need_buf {
            let idle = self.pics.iter_mut().filter(|p| p.is_free() && p.buf.is_some());
            idle.skip(IDLE_SUPPLIED).for_each(|p| p.buf = None);
        }
        let sps = self.active_sps.clone().ok_or_else(|| Error::invalid("H.264: no active SPS"))?;
        let slot = loop {
            // Prefer a slot that matches, so that buffers do not sit idle in slots used
            // for frame-only pictures.
            let free = |p: &Picture| p.is_free();
            let found = self.pics.iter().position(|p| free(p) && p.buf.is_some() == need_buf).or_else(|| {
                if need_buf {
                    self.pics.iter().position(free)
                } else {
                    None
                }
            });
            if let Some(i) = found {
                break i;
            }
            let bufs = self.pics.iter().filter(|p| p.buf.is_some()).count();
            let limit = MAX_PICTURES + 2 * self.threads;
            if (need_buf && bufs < limit) || (!need_buf && self.pics.len() < 2 * limit) {
                self.pics.push(Picture::new(sps.mb_width, sps.mb_height, sps.format));
                break self.pics.len() - 1;
            }
            if let Some(i) = self.pics.iter().position(free) {
                break i;
            }
            // Whoever holds many frames holds these buffers: leave them to the frames.
            if let Some(i) = self.pics.iter().position(|p| p.is_unused() && p.buf.is_some()) {
                self.pics[i].buf = None;
                break i;
            }
            // Pictures held only by the output queue become free when they are copied,
            // those held by running jobs when the jobs end.
            if self.copy_queued_outputs() {
                continue;
            }
            if !self.pool.as_ref().is_some_and(|p| p.wait_any()) {
                return Err(Error::invalid("H.264: decoded picture buffer overflow"));
            }
        };
        let id = self.next_pic_id;
        // Reference ids are four times this plus the picture structure.
        self.next_pic_id = self.next_pic_id.wrapping_add(1) & 0x0fff_ffff;
        let p = &mut self.pics[slot];
        if need_buf && p.buf.is_none() {
            p.buf = Some(Arc::new(PicBuf::new(p.mb_w, p.mb_h, p.format)));
        }
        if let Some(b) = &p.buf {
            b.restart();
            if self.poison {
                // SAFETY: a free slot is not shared with any job.
                unsafe { b.poison(id as u32) };
            }
        }
        p.job = None;
        p.planes = None;
        p.id = id;
        p.busy = true;
        p.reference = REF_NONE;
        p.ref_mask = 0;
        p.field_coded = false;
        p.field_poc = [i32::MAX; 2];
        p.output_pending = false;
        p.idr = false;
        p.mmco_reset = false;
        p.synthetic = false;
        p.discard = false;
        p.long_idx = -1;
        p.pict_type = PictureType::I;
        self.trim_buffers();
        Ok(slot)
    }

    /// The storage of a slot allocated with `need_buf`.
    fn buf(&self, slot: usize) -> &Arc<PicBuf> {
        self.pics[slot].buf.as_ref().expect("picture slot without storage")
    }

    fn unref(&mut self, slot: usize) {
        let p = &mut self.pics[slot];
        p.reference = REF_NONE;
        p.ref_mask = 0;
        p.long_idx = -1;
    }

    /// Drop the reference marking of the fields in `mask` of a short term picture.
    fn unref_short_fields(&mut self, slot: usize, mask: u8) {
        self.pics[slot].ref_mask &= !mask;
        if self.pics[slot].ref_mask == 0 {
            self.short_refs.retain(|&s| s != slot);
            self.unref(slot);
        }
    }

    /// The same for the long term picture with index `idx`.
    fn unref_long_fields(&mut self, idx: usize, mask: u8) {
        let Some(slot) = self.long_refs.get(idx).copied().flatten() else { return };
        self.pics[slot].ref_mask &= !mask;
        if self.pics[slot].ref_mask == 0 {
            self.long_refs[idx] = None;
            self.unref(slot);
        }
    }

    fn clear_refs(&mut self) {
        for s in std::mem::take(&mut self.short_refs) {
            self.unref(s);
        }
        for i in 0..16 {
            if let Some(s) = self.long_refs[i].take() {
                self.unref(s);
            }
        }
    }

    fn long_count(&self) -> usize {
        self.long_refs.iter().filter(|l| l.is_some()).count()
    }

    fn sliding_window(&mut self) {
        let max = self.active_sps.as_ref().map_or(1, |s| s.max_num_ref_frames.max(1)) as usize;
        while !self.short_refs.is_empty() && self.short_refs.len() + self.long_count() >= max {
            let s = self.short_refs.pop().unwrap();
            self.unref(s);
        }
    }

    /// A picture to stand in for a missing reference.
    fn fallback_ref(&mut self) -> Result<usize> {
        if let Some(&s) = self.short_refs.first() {
            return Ok(s);
        }
        if let Some(s) = self.long_refs.iter().flatten().next() {
            return Ok(*s);
        }
        let slot = self.alloc_picture(true)?;
        // SAFETY: a freshly allocated slot is not shared with any job.
        unsafe { self.buf(slot).fill_gray() };
        self.buf(slot).publish(DONE);
        let p = &mut self.pics[slot];
        p.busy = false;
        p.synthetic = true;
        p.poc = i32::MIN / 2;
        p.field_poc = [p.poc; 2];
        p.frame_num = 0;
        // Keep it alive as a reference so that it is not recycled mid-picture.
        p.reference = REF_SHORT;
        p.ref_mask = 3;
        self.short_refs.push(slot);
        Ok(slot)
    }

    // -----------------------------------------------------------------------------
    // Slices
    // -----------------------------------------------------------------------------

    fn decode_slice(&mut self, nal_type: u8, ref_idc: u8, len: usize) -> Result<()> {
        let stop = self.stop_bit(len);
        // SAFETY: `rbsp` holds `len` bytes followed by PADDING zero bytes and is not
        // touched until the slice has been decoded.
        let mut br = unsafe { BitReader::new(self.rbsp.as_ptr(), len) };
        let (_, _, pps_id) = crate::slice::peek_slice_pps(&mut br);
        br.set_pos(0);
        let pps = self
            .pps
            .get(pps_id as usize)
            .and_then(|p| p.clone())
            .ok_or_else(|| Error::invalid("H.264: slice refers to a missing PPS"))?;
        let sps = self.sps[pps.sps_id as usize & 31]
            .clone()
            .ok_or_else(|| Error::invalid("H.264: slice refers to a missing SPS"))?;
        let recovery = std::mem::take(&mut self.recovery_point_pending);
        if !self.synced {
            if nal_type != 5 && !recovery && self.cur.is_none() {
                // Not a clean entry point: wait for one.
                return Ok(());
            }
            self.synced = true;
        }
        let h = parse_slice_header(&mut br, nal_type, ref_idc, &sps, &pps)?;
        if h.redundant_pic_cnt > 0 {
            return Ok(());
        }

        // Does this slice start a new picture?
        let new_picture = match &self.cur {
            None => {
                if self.completed.is_some_and(|c| !c.differs(&h, ref_idc, &sps)) {
                    // Only damaged streams have more slices of a picture all of whose
                    // macroblocks have been decoded: they do not start a picture.
                    return Err(Error::invalid("H.264: slice of a picture that is already complete"));
                }
                true
            }
            Some(c) => PicIdent::of(c).differs(&h, ref_idc, &sps),
        };
        if new_picture {
            self.completed = None;
            self.finish_picture();
            self.activate_sps(&sps)?;
            self.start_picture(&h, &sps, recovery && nal_type != 5)?;
        } else if !self.active_sps.as_ref().is_some_and(|a| Arc::ptr_eq(a, &sps)) {
            return Err(Error::invalid("H.264: SPS changed inside a picture"));
        }
        let Some(cur) = &mut self.cur else { return Ok(()) };
        let slot = cur.slot;
        let job = cur.job.clone();
        if job.is_some() {
            // The exact test is made by the job; this one reports the common case early.
            if !new_picture && h.first_mb <= cur.last_first_mb {
                return Err(Error::unsupported("native H.264 decoder: arbitrary slice order is not supported"));
            }
            cur.last_first_mb = h.first_mb;
        }

        match h.slice_type {
            SLICE_B => self.pics[slot].pict_type = PictureType::B,
            SLICE_P if self.pics[slot].pict_type != PictureType::B => self.pics[slot].pict_type = PictureType::P,
            _ => {}
        }

        let mut task = SliceTask {
            h,
            pps,
            direct_8x8_inference: sps.direct_8x8_inference,
            rbsp: Vec::new(),
            len,
            pos: br.pos(),
            stop,
            refs: [[RefPic::none(); 32]; 2],
            concurrent: job.is_some(),
            keep: Vec::new(),
        };
        self.build_ref_lists(&mut task, &sps)?;
        match job {
            Some(job) => {
                // The job owns its data: the next NAL unit gets a new buffer.
                task.rbsp = std::mem::take(&mut self.rbsp);
                job.push_slice(task);
                Ok(())
            }
            None => {
                task.rbsp = std::mem::take(&mut self.rbsp);
                let r = self.ctx.run_slice(&task);
                self.rbsp = std::mem::take(&mut task.rbsp);
                if self.ctx.picture_complete() {
                    // Finished at once, so that the frame can go out with this packet.
                    self.completed = self.cur.as_ref().map(PicIdent::of);
                    self.finish_picture();
                }
                r
            }
        }
    }

    /// Picture order counts of the top and bottom field as the slice header gives them
    /// (a field picture only uses its own), `PicOrderCntMsb` and `FrameNumOffset`.
    fn compute_poc(&mut self, h: &SliceHeader, sps: &Sps) -> ([i32; 2], i32, i32) {
        let frame = h.structure == PICT_FRAME;
        let max_frame_num = 1i32 << sps.log2_max_frame_num;
        let frame_num_offset = if h.idr {
            0
        } else if self.prev_frame_num > h.frame_num {
            self.prev_frame_num_offset.wrapping_add(max_frame_num)
        } else {
            self.prev_frame_num_offset
        };
        match sps.poc_type {
            0 => {
                let max = 1i32 << sps.log2_max_poc_lsb;
                let (prev_msb, prev_lsb) = if h.idr { (0, 0) } else { (self.prev_poc_msb, self.prev_poc_lsb) };
                let msb = if h.poc_lsb < prev_lsb && prev_lsb - h.poc_lsb >= max / 2 {
                    prev_msb.wrapping_add(max)
                } else if h.poc_lsb > prev_lsb && h.poc_lsb - prev_lsb > max / 2 {
                    prev_msb.wrapping_sub(max)
                } else {
                    prev_msb
                };
                let top = msb.wrapping_add(h.poc_lsb);
                let bottom = if frame { top.wrapping_add(h.delta_poc_bottom) } else { top };
                ([top, bottom], msb, frame_num_offset)
            }
            1 => {
                let n = sps.ref_frame_offsets.len() as i32;
                let mut abs = if n != 0 { frame_num_offset.wrapping_add(h.frame_num) } else { 0 };
                if h.nal_ref_idc == 0 && abs > 0 {
                    abs -= 1;
                }
                let mut expected = 0i32;
                if abs > 0 {
                    let cycle: i32 = sps.ref_frame_offsets.iter().fold(0i32, |a, &b| a.wrapping_add(b));
                    let cnt = (abs - 1) / n;
                    let in_cycle = (abs - 1) % n;
                    expected = cnt.wrapping_mul(cycle);
                    for o in &sps.ref_frame_offsets[..=in_cycle as usize] {
                        expected = expected.wrapping_add(*o);
                    }
                }
                if h.nal_ref_idc == 0 {
                    expected = expected.wrapping_add(sps.offset_for_non_ref_pic);
                }
                let top = expected.wrapping_add(h.delta_poc[0]);
                let mut bottom = top.wrapping_add(sps.offset_for_top_to_bottom);
                if frame {
                    bottom = bottom.wrapping_add(h.delta_poc[1]);
                }
                ([top, bottom], 0, frame_num_offset)
            }
            _ => {
                let poc = if h.idr {
                    0
                } else {
                    2i32.wrapping_mul(frame_num_offset.wrapping_add(h.frame_num))
                        .wrapping_sub((h.nal_ref_idc == 0) as i32)
                };
                ([poc, poc], 0, frame_num_offset)
            }
        }
    }

    /// Insert stand-in frames for skipped `frame_num` values.
    fn fill_frame_num_gap(&mut self, h: &SliceHeader, sps: &Sps) -> Result<()> {
        let max = 1i32 << sps.log2_max_frame_num;
        let mut unused = (self.prev_ref_frame_num + 1) % max;
        let limit = sps.max_num_ref_frames.max(1) as i32;
        let gap = (h.frame_num - unused).rem_euclid(max);
        if gap > limit {
            unused = (h.frame_num - limit).rem_euclid(max);
        }
        while unused != h.frame_num {
            let src = self.short_refs.first().copied();
            let slot = self.alloc_picture(true)?;
            match src {
                Some(s) if s != slot && self.pics[s].buf.is_some() => {
                    // The source may still be decoding; every earlier job has been closed.
                    self.buf(s).wait(DONE);
                    // SAFETY: the new slot is not shared and the source is complete.
                    unsafe { self.buf(slot).copy_from(self.buf(s)) };
                    self.pics[slot].poc = self.pics[s].poc;
                    self.pics[slot].field_poc = self.pics[s].field_poc;
                }
                _ => {
                    // SAFETY: the new slot is not shared.
                    unsafe { self.buf(slot).fill_gray() };
                    // As for `fallback_ref`: not what the slot held before.
                    let p = &mut self.pics[slot];
                    p.poc = i32::MIN / 2;
                    p.field_poc = [p.poc; 2];
                }
            }
            self.buf(slot).publish(DONE);
            self.sliding_window();
            let p = &mut self.pics[slot];
            p.busy = false;
            p.synthetic = true;
            p.frame_num = unused;
            p.reference = REF_SHORT;
            p.ref_mask = 3;
            self.short_refs.insert(0, slot);
            self.prev_ref_frame_num = unused;
            self.prev_frame_num = unused;
            unused = (unused + 1) % max;
        }
        Ok(())
    }

    /// A first field that got no second field: it stays usable as a reference, with
    /// the missing field standing in as a copy of the decoded one.
    fn close_first_field(&mut self) {
        let Some(ff) = self.first_field.take() else { return };
        let slot = ff.slot;
        if let (Some(job), Some(pool)) = (self.pics[slot].job.take(), &self.pool) {
            pool.wait_job(&job);
        }
        let present = ff.structure as usize - 1;
        let buf = self.buf(slot);
        // SAFETY: the job of the field has ended and no other picture has been started
        // since, so nothing else accesses the picture.
        unsafe { buf.fill_missing_field(present) };
        buf.publish_field(present ^ 1, DONE);
        self.pics[slot].busy = false;
        if ff.output_alone {
            let restricted = self.active_sps.as_ref().is_some_and(|s| s.bitstream_restriction);
            self.queue_output(slot, restricted);
        }
    }

    fn start_picture(&mut self, h: &SliceHeader, sps: &Arc<Sps>, recovery_point: bool) -> Result<()> {
        let field = h.structure != PICT_FRAME;
        let parity = (h.structure == PICT_BOTTOM) as usize;
        let is_ref = h.nal_ref_idc != 0;
        // Does this field complete the frame of the previous picture?
        let mut second = None;
        if let Some(ff) = self.first_field.take() {
            let opposite = field && ff.structure != h.structure;
            if opposite && ff.frame_num == h.frame_num && ff.is_ref == is_ref && !h.idr {
                self.missing_fields = 0;
                second = Some(ff);
            } else {
                self.missing_fields = if opposite { 0 } else { self.missing_fields + 1 };
                self.first_field = Some(ff);
                self.close_first_field();
            }
        }
        if second.is_some() {
            // Same frame_num as the first field: nothing to do.
        } else if h.idr {
            self.clear_refs();
            self.last_pocs = [i32::MIN; POC_HISTORY];
            self.prev_ref_frame_num = 0;
            self.prev_frame_num = 0;
            self.prev_frame_num_offset = 0;
            self.recovery_poc = None;
        } else if h.frame_num != self.prev_ref_frame_num
            && h.frame_num != (self.prev_ref_frame_num + 1) % (1 << sps.log2_max_frame_num)
            && (!self.short_refs.is_empty() || self.long_count() > 0)
        {
            self.fill_frame_num_gap(h, sps)?;
        }
        let (fp, poc_msb, frame_num_offset) = self.compute_poc(h, sps);
        let second_field = second.is_some();
        // A picture nothing predicts from is decoded straight into its output frame.
        let direct =
            !is_ref && !field && !self.hints && !sps.format.ext() && frame_planes_possible(sps.mb_width, sps.crop);
        // Until a worker is free the picture needs no memory; what the pictures that end
        // meanwhile release is used again.
        if let Some(pool) = &self.pool {
            pool.wait_slot();
        }
        let slot = match &second {
            Some(ff) => ff.slot,
            None => self.alloc_picture(!direct)?,
        };
        let packet = self.packet;
        {
            let p = &mut self.pics[slot];
            if field {
                p.field_poc[parity] = fp[parity];
            } else {
                p.field_poc = fp;
            }
            p.poc = p.field_poc[0].min(p.field_poc[1]);
        }
        let poc = self.pics[slot].poc;
        if !second_field {
            if recovery_point && self.short_refs.is_empty() && self.long_count() == 0 {
                self.recovery_poc = Some(poc);
            }
            let discard = self.recovery_poc.is_some_and(|r| poc < r);
            let p = &mut self.pics[slot];
            p.field_coded = field;
            p.frame_num = h.frame_num;
            p.idr = h.idr;
            p.pts = packet.pts;
            p.duration = packet.duration;
            p.time_base = packet.time_base;
            p.crop = sps.crop;
            p.discard = discard;
        }
        let p = &self.pics[slot];
        let discard = p.discard;
        let start = PicStart {
            structure: h.structure,
            mbaff: h.mbaff,
            second_field,
            poc: if field { fp[parity] } else { poc },
            field_poc: p.field_poc,
            is_ref,
            interlaced: !sps.frame_mbs_only,
        };
        let buf = if direct { None } else { p.buf.clone() };
        let (mb_w, mb_h) = (p.mb_w, p.mb_h);
        let dsp = self.format_dsp;
        let poison = self.poison;
        // The cropping of a frame is that of its first field, as in `emit`.
        let crop = p.crop;
        let job = match self.pool() {
            Some(pool) => {
                // The output planes are allocated here, on the thread that will also
                // release them (when the frame's consumer runs on it): the allocator
                // then hands the same memory out again instead of piling it up in the
                // caches of the worker threads.
                //
                // Of a frame coded as two fields, the job of the second field makes
                // the output frame.
                let want = !discard && (!field || second_field);
                let planes = if direct { Some(alloc_frame_planes(mb_w, mb_h)) } else { None };
                let job = Arc::new(Job::new(buf, mb_w, mb_h, start, want, planes, crop, dsp, poison));
                pool.submit(job.clone());
                Some(job)
            }
            None => {
                match &buf {
                    Some(buf) => self.ctx.begin_picture(buf, &start),
                    None => {
                        let planes = self.pics[slot].planes.insert(alloc_frame_planes(mb_w, mb_h));
                        self.ctx.begin_frame(planes, mb_w, mb_h, &start);
                    }
                }
                None
            }
        };
        // FrameNumWrap of every short term reference relative to this picture.
        let max = 1i32 << sps.log2_max_frame_num;
        for &s in &self.short_refs {
            let r = &mut self.pics[s];
            r.pic_num = if r.frame_num > h.frame_num { r.frame_num - max } else { r.frame_num };
        }
        // From the second unpaired field in a row on, single fields are shown.
        let output_alone = match &second {
            Some(ff) => ff.output_alone,
            None => field && self.missing_fields > 1,
        };
        self.cur = Some(Current {
            slot,
            nal_ref_idc: h.nal_ref_idc,
            idr: h.idr,
            frame_num: h.frame_num,
            pps_id: h.pps_id,
            poc_lsb: h.poc_lsb,
            idr_pic_id: h.idr_pic_id,
            long_term_reference: h.long_term_reference,
            adaptive_marking: h.adaptive_marking,
            mmco: h.mmco,
            mmco_count: h.mmco_count,
            poc_msb,
            frame_num_offset,
            structure: h.structure,
            second_field,
            output_alone,
            job,
            last_first_mb: h.first_mb,
        });
        Ok(())
    }

    fn build_ref_lists(&mut self, task: &mut SliceTask, sps: &Sps) -> Result<()> {
        let h = &task.h;
        let lists = match h.slice_type {
            SLICE_I => 0,
            SLICE_P => 1,
            _ => 2,
        };
        if lists == 0 {
            return Ok(());
        }
        let cur_slot = self.cur.as_ref().map(|c| c.slot).unwrap_or(usize::MAX);
        let st = h.structure;
        let field = st != PICT_FRAME;
        let cur_poc = if field { self.pics[cur_slot].field_poc[st as usize - 1] } else { self.pics[cur_slot].poc };
        let max_frame_num = 1i32 << sps.log2_max_frame_num;
        // In a field, picture numbers count fields: twice the frame's number, plus one
        // for the field of the same parity.
        let (cur_pic_num, max_pic_num) =
            if field { (2 * h.frame_num + 1, 2 * max_frame_num) } else { (h.frame_num, max_frame_num) };
        let mut longs: Vec<usize> = self.long_refs.iter().flatten().copied().collect();
        longs.sort_by_key(|&s| self.pics[s].long_idx);
        // Turn an ordered list of frames into the entries of a list: the frames
        // themselves, or their reference fields, alternating between the parities and
        // starting with the parity of the current field (clause 8.2.4.2.5).
        let expand = |pics: &[Picture], frames: &[usize], out: &mut Vec<(usize, u8)>| {
            if !field {
                out.extend(frames.iter().filter(|&&s| pics[s].ref_mask != 0).map(|&s| (s, PICT_FRAME)));
                return;
            }
            let (mut same, mut other) = (0, 0);
            while same < frames.len() || other < frames.len() {
                while same < frames.len() && pics[frames[same]].ref_mask & st == 0 {
                    same += 1;
                }
                while other < frames.len() && pics[frames[other]].ref_mask & (st ^ 3) == 0 {
                    other += 1;
                }
                if same < frames.len() {
                    out.push((frames[same], st));
                    same += 1;
                }
                if other < frames.len() {
                    out.push((frames[other], st ^ 3));
                    other += 1;
                }
            }
        };
        let mut initial_l0: Vec<(usize, u8)> = Vec::new();
        for l in 0..lists {
            // Initial order (clause 8.2.4.2).
            let mut frames: Vec<usize> = Vec::with_capacity(18);
            if h.slice_type == SLICE_P {
                frames.extend(&self.short_refs);
                frames.sort_by_key(|&i| std::cmp::Reverse(self.pics[i].pic_num));
            } else {
                let mut before: Vec<usize> =
                    self.short_refs.iter().copied().filter(|&i| self.pics[i].poc <= cur_poc).collect();
                let mut after: Vec<usize> =
                    self.short_refs.iter().copied().filter(|&i| self.pics[i].poc > cur_poc).collect();
                before.sort_by_key(|&i| std::cmp::Reverse(self.pics[i].poc));
                after.sort_by_key(|&i| self.pics[i].poc);
                if l == 0 {
                    frames.extend(before);
                    frames.extend(after);
                } else {
                    frames.extend(&after);
                    frames.extend(&before);
                }
            }
            let mut list: Vec<(usize, u8)> = Vec::with_capacity(34);
            expand(&self.pics, &frames, &mut list);
            expand(&self.pics, &longs, &mut list);
            if l == 1 && list.len() > 1 && initial_l0 == list {
                list.swap(0, 1);
            }
            if l == 0 {
                initial_l0.clone_from(&list);
            }
            let n = h.num_ref[l];
            list.truncate(n);
            // Missing entries are replaced so that every index decodes to something.
            while list.len() < n {
                let f = match list.first() {
                    Some(&e) => e,
                    None => (self.fallback_ref()?, st),
                };
                list.push(f);
            }

            // Modification (clause 8.2.4.3).
            let mut pred = cur_pic_num;
            let mut idx = 0usize;
            for op in &h.rplm[l][..h.rplm_count[l]] {
                // A field picture number: odd for the same parity, even for the other.
                let split =
                    |num: i32| if field { (num >> 1, if num & 1 != 0 { st } else { st ^ 3 }) } else { (num, st) };
                let found = if op.op < 2 {
                    let diff = (op.a.min(1 << 18) as i32) + 1;
                    pred = if op.op == 0 { pred - diff } else { pred + diff } & (max_pic_num - 1);
                    let (frame_num, s) = split(pred);
                    self.short_refs
                        .iter()
                        .copied()
                        .find(|&r| self.pics[r].frame_num == frame_num && self.pics[r].ref_mask & s != 0)
                        .map(|r| (r, s))
                } else {
                    let (long_idx, s) = split(op.a.min(63) as i32);
                    self.long_refs
                        .iter()
                        .flatten()
                        .copied()
                        .find(|&r| self.pics[r].long_idx == long_idx && self.pics[r].ref_mask & s != 0)
                        .map(|r| (r, s))
                };
                let Some(pic) = found else {
                    return Err(Error::invalid("H.264: reference list modification names a missing picture"));
                };
                if idx >= n {
                    return Err(Error::invalid("H.264: too many reference list modifications"));
                }
                list.insert(idx, pic);
                idx += 1;
                // Drop the later duplicate of the picture just inserted, then cut back to size.
                if let Some(dup) = list[idx..].iter().position(|&s| s == pic) {
                    list.remove(idx + dup);
                }
                list.truncate(n);
            }
            for (i, &(s, structure)) in list.iter().enumerate() {
                task.refs[l][i] = RefPic::of(&self.pics[s], structure);
                if task.concurrent {
                    task.keep.extend(self.pics[s].buf.clone());
                }
            }
        }
        Ok(())
    }

    // -----------------------------------------------------------------------------
    // End of picture
    // -----------------------------------------------------------------------------

    fn finish_picture(&mut self) {
        let Some(cur) = self.cur.take() else { return };
        let slot = cur.slot;
        match &cur.job {
            Some(job) => job.close(),
            None => self.ctx.end_picture(),
        }
        self.pics[slot].job = cur.job.clone();
        let sps = match self.active_sps.clone() {
            Some(s) => s,
            None => return,
        };
        let st = cur.structure;
        let field = st != PICT_FRAME;
        let mut mmco5 = false;
        if cur.nal_ref_idc != 0 {
            // The current picture has been marked by an operation.
            let mut assigned = false;
            let set_long = |d: &mut Self, idx: usize| {
                if d.short_refs.first() == Some(&slot) {
                    d.short_refs.remove(0);
                }
                if d.long_refs[idx] != Some(slot) {
                    for l in d.long_refs.iter_mut() {
                        if *l == Some(slot) {
                            *l = None;
                        }
                    }
                    if let Some(old) = d.long_refs[idx].take() {
                        d.unref(old);
                    }
                    d.long_refs[idx] = Some(slot);
                }
                d.pics[slot].reference = REF_LONG;
                d.pics[slot].long_idx = idx as i32;
                d.pics[slot].ref_mask |= st;
            };
            if cur.idr {
                if !cur.second_field {
                    self.clear_refs();
                }
                if cur.long_term_reference {
                    set_long(self, 0);
                    assigned = true;
                }
            } else if cur.adaptive_marking {
                let max_frame_num = 1i32 << sps.log2_max_frame_num;
                // Picture numbers count fields in a field (see `build_ref_lists`).
                let (cur_pic_num, max_pic_num) =
                    if field { (2 * cur.frame_num + 1, 2 * max_frame_num) } else { (cur.frame_num, max_frame_num) };
                let split =
                    |num: i32| if field { (num >> 1, if num & 1 != 0 { st } else { st ^ 3 }) } else { (num, 3) };
                for op in &cur.mmco[..cur.mmco_count] {
                    match op.op {
                        1 | 3 => {
                            let num = cur_pic_num.wrapping_sub(op.a.min(1 << 18) as i32 + 1) & (max_pic_num - 1);
                            let (frame_num, fields) = split(num);
                            let Some(s) =
                                self.short_refs.iter().copied().find(|&s| self.pics[s].frame_num == frame_num)
                            else {
                                continue;
                            };
                            if op.op == 1 {
                                self.unref_short_fields(s, fields);
                            } else {
                                // The whole frame becomes a long term reference.
                                let idx = (op.b as usize).min(15);
                                if let Some(old) = self.long_refs[idx].take() {
                                    self.unref(old);
                                }
                                self.short_refs.retain(|&r| r != s);
                                self.pics[s].reference = REF_LONG;
                                self.pics[s].long_idx = idx as i32;
                                self.long_refs[idx] = Some(s);
                            }
                        }
                        2 => {
                            let (idx, fields) = split(op.a.min(63) as i32);
                            self.unref_long_fields(idx as usize, fields);
                        }
                        4 => {
                            for i in (op.a as usize).min(16)..16 {
                                if let Some(s) = self.long_refs[i].take() {
                                    self.unref(s);
                                }
                            }
                        }
                        5 => {
                            self.clear_refs();
                            mmco5 = true;
                        }
                        6 => {
                            set_long(self, (op.b as usize).min(15));
                            assigned = true;
                        }
                        _ => {}
                    }
                }
            } else if !(cur.second_field && self.pics[slot].ref_mask != 0) {
                // A second field joins its first field: no frame leaves the window.
                self.sliding_window();
            }
            if !assigned {
                if self.pics[slot].reference == REF_NONE {
                    self.pics[slot].reference = REF_SHORT;
                    self.short_refs.insert(0, slot);
                }
                self.pics[slot].ref_mask |= st;
            }
            // A broken stream must not grow the reference set beyond the declared size.
            let max = (sps.max_num_ref_frames.max(1) as usize).max(1);
            while self.short_refs.len() + self.long_count() > max && self.short_refs.len() > 1 {
                let s = self.short_refs.pop().unwrap();
                self.unref(s);
            }
        }

        // Picture order count / frame_num state for the next picture.
        if mmco5 {
            self.pics[slot].frame_num = 0;
            // The specification restarts picture order counting here (the picture gets
            // count zero and the predictor is cleared). The reference decoder keeps both,
            // which changes temporal direct scaling and implicit weights in later B
            // pictures; this decoder follows the reference decoder.
            self.prev_poc_msb = cur.poc_msb;
            self.prev_poc_lsb = cur.poc_lsb;
            self.prev_frame_num = 0;
            self.prev_frame_num_offset = 0;
            self.prev_ref_frame_num = 0;
        } else {
            if cur.nal_ref_idc != 0 {
                self.prev_poc_msb = cur.poc_msb;
                self.prev_poc_lsb = cur.poc_lsb;
                self.prev_ref_frame_num = cur.frame_num;
            }
            self.prev_frame_num = cur.frame_num;
            self.prev_frame_num_offset = cur.frame_num_offset;
        }

        if field && !cur.second_field {
            // Wait for the other field; the frame is output when it is complete.
            self.first_field = Some(FirstField {
                slot,
                structure: st,
                frame_num: cur.frame_num,
                is_ref: cur.nal_ref_idc != 0,
                output_alone: cur.output_alone,
            });
        } else {
            self.pics[slot].busy = false;
            // The output decision for a picture is taken as if at its start, before its
            // own marking: a reset only acts as a barrier from the next picture on.
            self.queue_output(slot, sps.bitstream_restriction);
        }
        if mmco5 {
            self.pics[slot].mmco_reset = true;
            self.last_pocs = [i32::MIN; POC_HISTORY];
            self.reset_pending = true;
        }
    }

    /// Output ordering: pictures are delayed by `reorder_depth` and leave in POC order
    /// within one coded video sequence.
    fn queue_output(&mut self, slot: usize, restricted: bool) {
        if std::mem::take(&mut self.reset_pending) {
            self.pics[slot].mmco_reset = true;
        }
        let poc = self.pics[slot].poc;
        let n = POC_HISTORY;
        let mut i = 0;
        loop {
            if i == n || poc < self.last_pocs[i] {
                if i > 0 {
                    self.last_pocs[i - 1] = poc;
                }
                break;
            } else if i > 0 {
                self.last_pocs[i - 1] = self.last_pocs[i];
            }
            i += 1;
        }
        let mut out_of_order = n - i;
        if self.pics[slot].pict_type == PictureType::B
            || (self.last_pocs[n - 2] > i32::MIN && self.last_pocs[n - 1] as i64 - self.last_pocs[n - 2] as i64 > 2)
        {
            out_of_order = out_of_order.max(1);
        }
        if out_of_order == n {
            for p in &mut self.last_pocs[1..] {
                *p = i32::MIN;
            }
            self.last_pocs[0] = poc;
            self.pics[slot].mmco_reset = true;
        } else if self.reorder_depth < out_of_order && !restricted {
            self.reorder_depth = out_of_order;
        }

        self.pics[slot].output_pending = true;
        self.delayed.push(slot);
        let (out_idx, out) = self.next_delayed();
        let barrier = |p: &Picture| p.idr || p.mmco_reset;
        // Nothing waits in front of a new start: its times count from the beginning, also
        // when the delay has just been raised from zero by another parameter set.
        if (self.reorder_depth == 0 || self.delayed.len() == 1) && barrier(&self.pics[self.delayed[0]]) {
            self.next_output_poc = i32::MIN;
        }
        let late = self.pics[out].poc < self.next_output_poc;
        let count = self.delayed.len();
        if late || count > self.reorder_depth {
            self.delayed.remove(out_idx);
            if !late {
                self.next_output_poc = if out_idx == 0 && self.delayed.first().is_some_and(|&d| barrier(&self.pics[d]))
                {
                    i32::MIN
                } else {
                    self.pics[out].poc
                };
                self.emit(out);
            } else {
                self.pics[out].output_pending = false;
            }
        }
    }

    /// The delayed picture that is next in output order: `(index in delayed, slot)`.
    fn next_delayed(&self) -> (usize, usize) {
        let mut out_idx = 0;
        let mut out = self.delayed[0];
        for (i, &d) in self.delayed.iter().enumerate().skip(1) {
            let p = &self.pics[d];
            if p.idr || p.mmco_reset {
                break;
            }
            if p.poc < self.pics[out].poc {
                out = d;
                out_idx = i;
            }
        }
        (out_idx, out)
    }

    fn flush_delayed(&mut self) {
        while !self.delayed.is_empty() {
            let (i, out) = self.next_delayed();
            self.delayed.remove(i);
            self.emit(out);
        }
        self.next_output_poc = i32::MIN;
    }

    /// Release picture buffers that no picture needed for a while. Called for every
    /// new picture: how many buffers are needed changes with the kinds of pictures in
    /// flight (frames that are not referenced are decoded into their output planes),
    /// and buffers that stay idle would add to the memory of those planes.
    fn trim_buffers(&mut self) {
        let idle = self.pics.iter().filter(|p| p.buf.is_some() && p.is_free()).count();
        self.idle_min = self.idle_min.min(idle);
        self.idle_window += 1;
        if self.idle_window < TRIM_WINDOW {
            return;
        }
        // These were idle during the whole window. The last slots go first: new
        // pictures take the first free one.
        let mut surplus = self.idle_min;
        for p in self.pics.iter_mut().rev() {
            if surplus == 0 {
                break;
            }
            if p.buf.is_some() && p.is_free() {
                p.buf = None;
                surplus -= 1;
            }
        }
        self.idle_min = usize::MAX;
        self.idle_window = 0;
    }

    /// Copy the queued pictures whose jobs have ended out of their buffers, which
    /// releases the buffers. Returns whether there was one.
    fn copy_queued_outputs(&mut self) -> bool {
        let mut any = false;
        for o in &mut self.out {
            let Output::Pending(job, frame, source) = o else { continue };
            if !job.is_done() {
                continue;
            }
            let Some((buf, crop)) = source.take() else { continue };
            any = true;
            if let Some(h) = frame.hints.as_mut().and_then(Arc::get_mut) {
                buf.export_hints(h);
            }
            if job.frame_ready() && frame.planes.is_empty() {
                let mut planes = output_planes(&buf);
                copy_planes(&buf, crop, &mut planes, true);
                frame.planes = planes;
            }
        }
        any
    }

    /// Move a picture to the output queue.
    fn emit(&mut self, slot: usize) {
        let p = &mut self.pics[slot];
        p.output_pending = false;
        let job = p.job.take();
        let planes = p.planes.take();
        if p.discard || p.synthetic {
            return;
        }
        let (w, h) = (p.mb_w * 16 - p.crop[0] - p.crop[1], p.mb_h * 16 - p.crop[2] - p.crop[3]);
        let mut frame = VideoFrame {
            alpha: Default::default(),
            format: pixel_format(p.format),
            width: w,
            height: h,
            planes: Vec::new(),
            pts: p.pts,
            duration: p.duration,
            time_base: p.time_base,
            key: p.idr,
            pict_type: p.pict_type,
            color: self.color,
            chroma_loc: 1,
            field: 0,
            hold_us: 0,
            sar: self.sar,
            metadata: None,
            hints: None,
            hdr: self.hdr.clone(),
        };
        // Pictures coded as fields are told apart from frames by nothing here: no hints.
        let hinted = self.hints && !p.field_coded && p.buf.is_some();
        let shell = |filled: Option<&PicBuf>| {
            let mut h = fffmpeg_core::hints::MbHints {
                id: p.id,
                pict_type: match p.pict_type {
                    PictureType::I => 1,
                    PictureType::P => 2,
                    PictureType::B => 3,
                    _ => 0,
                },
                ..Default::default()
            };
            if let Some(buf) = filled {
                buf.export_hints(&mut h);
            }
            Some(Arc::new(h))
        };
        match job {
            Some(job) => {
                // Holding the buffer keeps the slot from being used for another picture.
                let source = p.buf.as_ref().map(|b| (b.clone(), p.crop));
                if hinted {
                    // Filled in when the job is done.
                    frame.hints = shell(None);
                }
                self.out.push_back(Output::Pending(job, frame, source))
            }
            None => {
                frame.planes = match (planes, &p.buf) {
                    (Some(mut planes), _) => {
                        // SAFETY: the picture decoded into these planes has been ended
                        // (`finish_picture` runs before any output).
                        unsafe { finish_frame_planes(&mut planes, p.mb_h, p.crop) };
                        planes
                    }
                    (None, Some(buf)) => {
                        // SAFETY: as in `receive_frame`; the picture has been ended.
                        unsafe { lend_planes(buf, p.crop) }.unwrap_or_else(|| {
                            let mut planes = output_planes(buf);
                            copy_planes(buf, p.crop, &mut planes, false);
                            planes
                        })
                    }
                    (None, None) => return,
                };
                if hinted {
                    frame.hints = shell(p.buf.as_deref());
                }
                self.out.push_back(Output::Ready(frame));
            }
        }
    }

    /// Close the job of the current picture, if any, without finishing the picture.
    fn abandon_current(&mut self) {
        if let Some(c) = self.cur.take() {
            self.pics[c.slot].busy = false;
            match &c.job {
                Some(job) => job.close(),
                None => self.ctx.abandon_picture(),
            }
            if c.structure != PICT_FRAME && !c.second_field {
                // Nothing will decode the other field: release whoever waits for it.
                if let Some(buf) = &self.pics[c.slot].buf {
                    buf.publish_field(2 - c.structure as usize, DONE);
                }
            }
        }
        if let Some(ff) = self.first_field.take() {
            self.pics[ff.slot].busy = false;
            if let Some(buf) = &self.pics[ff.slot].buf {
                buf.publish_field(2 - ff.structure as usize, DONE);
            }
        }
    }

    /// Frame threading: wait when decoded pictures pile up behind a slow one, so that
    /// the queue stays bounded (one per thread; more take memory and gain nothing).
    fn throttle(&mut self) {
        let Some(pool) = &self.pool else { return };
        let most = self.threads;
        self.ahead = match self.supplied {
            true => self.ahead.saturating_sub(AHEAD_GROWS).max(AHEAD_SUPPLIED * AHEAD_GROWS),
            false => (self.ahead + 1).min(most * AHEAD_GROWS),
        };
        if self.out.len() >= most.min(self.ahead / AHEAD_GROWS) {
            if let Some(Output::Pending(job, ..)) = self.out.front() {
                pool.wait_job(job);
            }
        }
        // The caller does not take the frames: they must not hold on to buffers.
        if self.out.len() >= 2 * self.threads {
            self.copy_queued_outputs();
        }
    }
}

impl Drop for H264Decoder {
    fn drop(&mut self) {
        // A worker may be waiting for more slices of the current picture.
        if let Some(job) = self.cur.as_ref().and_then(|c| c.job.as_ref()) {
            job.close();
        }
        // Dropping the pool makes the jobs end early and joins the workers.
        self.pool = None;
    }
}

impl Decoder for H264Decoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        if packet.data.is_empty() {
            return Ok(());
        }
        self.eof = false;
        let tb = if packet.time_base.den != 0 && packet.time_base.num != 0 {
            packet.time_base
        } else {
            self.packet.time_base
        };
        self.packet = PacketInfo { pts: packet.pts.or(packet.dts), duration: packet.duration, time_base: tb };
        self.throttle();
        let r = match self.nal_length_size {
            Some(n) => self.decode_length_prefixed(&packet.data, n),
            None => self.decode_annexb(&packet.data, false),
        };
        // Errors found by decode jobs are reported with a later packet.
        match (r, self.pool.as_ref().and_then(|p| p.take_error())) {
            (Ok(()), Some(e)) => Err(e),
            (r, _) => r,
        }
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        loop {
            match self.out.front() {
                // (what the last jobs ran into; no packet is left to report it)
                None if self.eof => return Err(self.pool.as_ref().and_then(|p| p.take_error()).unwrap_or(Error::Eof)),
                None => return Err(Error::Again),
                Some(Output::Ready(_)) => {}
                Some(Output::Pending(job, ..)) => {
                    if !job.is_done() {
                        if !self.eof {
                            return Err(Error::Again);
                        }
                        if let Some(pool) = &self.pool {
                            pool.wait_job(job);
                        }
                    }
                }
            }
            match self.out.pop_front() {
                Some(Output::Ready(f)) => return Ok(Frame::Video(f)),
                Some(Output::Pending(job, mut f, source)) => {
                    // The picture of a job that was cut short is lost.
                    if job.frame_ready() {
                        if let (Some(h), Some((buf, _))) = (f.hints.as_mut().and_then(Arc::get_mut), &source) {
                            buf.export_hints(h);
                        }
                        if let Some(planes) = job.take_planes() {
                            f.planes = planes;
                        } else if let Some((buf, crop)) = source {
                            // SAFETY: the job has ended, and a buffer is used again only
                            // when nobody else holds it (`Picture::is_free`).
                            f.planes = unsafe { lend_planes(&buf, crop) }.unwrap_or_else(|| {
                                let mut planes = output_planes(&buf);
                                copy_planes(&buf, crop, &mut planes, true);
                                planes
                            });
                        }
                        // Else the picture was copied by `copy_queued_outputs`.
                        if !f.planes.is_empty() {
                            return Ok(Frame::Video(f));
                        }
                    }
                }
                None => {}
            }
        }
    }

    fn flush(&mut self) -> Result<()> {
        if self.eof {
            return Ok(());
        }
        self.eof = true;
        self.finish_picture();
        self.close_first_field();
        self.flush_delayed();
        Ok(())
    }

    fn supplied(&mut self, supplied: bool) {
        self.supplied = supplied;
    }

    fn reset(&mut self) {
        self.abandon_current();
        self.completed = None;
        if let Some(pool) = &self.pool {
            pool.cancel_all();
        }
        self.clear_refs();
        for d in std::mem::take(&mut self.delayed) {
            self.pics[d].output_pending = false;
        }
        for p in &mut self.pics {
            p.job = None;
        }
        self.out.clear();
        self.last_pocs = [i32::MIN; POC_HISTORY];
        self.next_output_poc = i32::MIN;
        self.prev_poc_msb = 0;
        self.prev_poc_lsb = 0;
        self.prev_frame_num = 0;
        self.prev_frame_num_offset = 0;
        self.prev_ref_frame_num = 0;
        self.synced = false;
        self.recovery_poc = None;
        self.recovery_point_pending = false;
        self.reset_pending = false;
        self.missing_fields = 0;
        self.eof = false;
    }
}

/// Factory with the signature the registry expects.
///
/// Option `threads`: number of pictures decoded concurrently; 0 or absent =
/// chosen from the available CPUs, 1 = decode on the calling thread.
pub fn make_decoder(params: &CodecParameters, opts: &Options) -> Result<Box<dyn Decoder>> {
    let threads = opts.get("threads").and_then(|v| v.parse::<usize>().ok()).unwrap_or(0);
    let mut d = H264Decoder::with_threads(params, threads)?;
    // Set by the pipeline for an encoder that asked for guidance (`-guided`).
    d.set_hints(opts.get("export_hints") == Some("1"));
    Ok(Box::new(d))
}
