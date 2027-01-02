//! `-c:v smart`: a frame-accurate cut of an H.264 stream (H.265: see `hevc`) that copies what it can.
//!
//! A cut at an arbitrary picture cannot be a plain copy: the pictures behind the cut point
//! are predicted from pictures in front of it. The usual answer is to decode and encode the
//! whole stream. Here only the pictures that need it are coded anew:
//!
//! * from the first IDR picture at or behind the start, the packets of the source are passed
//!   on as they are, group of pictures after group of pictures;
//! * the pictures between the start and that IDR picture are decoded (from the keyframe in
//!   front of them) and encoded by `libfffh264`, beginning with an IDR picture of their own;
//! * in the last group, packets are copied as long as no picture is missing that is shown
//!   before the end and decoded behind a picture that is not kept; what is left of the
//!   pictures in front of the end is coded anew behind them, again from an IDR picture on.
//!
//! The new pictures name parameter sets of their own, with numbers the source does not use,
//! and the stream's configuration record holds the sets of both, so one decoder session
//! plays the file. Where the stream goes from one encoder's pictures to the other's, the
//! packet also carries the sets it needs in front of its slices: some decoders (ffmpeg's
//! VideoToolbox path) set themselves up again only when they meet a set in the stream.
//! That is the only change to a copied packet; its slices stay as they are. An IDR picture empties the decoder's buffers, which is what makes it
//! legal to go from one encoder's pictures to the other's there (ITU-T H.264, 8.2.1 and C.4.4).
//!
//! Where copying is not safe the pictures are coded anew instead: a keyframe that is no IDR
//! picture (open groups of pictures, recovery points) does not start a copy, and neither do
//! field pictures, slices of sets that are not known, or a stream that comes without a
//! record of its sets.
#[cfg(all(feature = "hevc", feature = "hevcenc"))]
pub mod hevc;
pub mod join;
pub mod range;

use crate::log_warn;
use fffmpeg_core::h26x::{annexb_to_length_prefixed, is_annexb, length_prefixed_nals, AvcConfig};
use fffmpeg_core::rational::rescale;
use fffmpeg_core::traits::{Decoder, Encoder, EncoderConfig};
use fffmpeg_core::{CodecId, CodecParameters, Error, Frame, Options, Packet, PixelFormat, Rational, Result};
use fffmpeg_h264::probe::{Arrival, Sets};
use fffmpeg_h264::ps::Sps;
use fffmpeg_h264::renumber::{with_room, Renumber, Room};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// The constant rate factor of the pictures that are coded anew, unless `-crf` says otherwise.
pub const DEFAULT_CRF: &str = "13";
/// Their preset. `medium` gives 2 to 10 % fewer bytes for 2.6 times the CPU time. The quantiser of
/// the source is no guide to a coarser setting: sources of one quantiser but from different
/// encoders need very different ones.
pub const DEFAULT_PRESET: &str = "faster";

/// A group of pictures that holds more than this is not kept in memory for copying: it is
/// decoded and coded anew.
const HELD_LIMIT: usize = 256 << 20;

/// `idr_pic_id` of the first IDR picture coded here: nothing an encoder that counts from
/// zero reaches soon. (Two IDR pictures in a row must not have the same.)
const IDR_PIC_ID: u32 = 51966;

/// The part of the time line that is kept, as the decoding path of the pipeline cuts it
/// (`run_decoder` and `run_encoder`): times are microseconds on the input's shifted time line,
/// lengths are rounded to ticks of the stream's clock, as ffmpeg does.
#[derive(Clone, Debug, Default)]
pub struct Window {
    /// Pictures in front of `cut_in` go (`-ss` in front of the input, accurate seeking).
    pub trim_in: bool,
    pub cut_in: i64,
    /// `-t` / `-to` of the input: counted from the first picture that is not in front of it.
    pub len_in: Option<i64>,
    /// `-ss` of the output (0: none).
    pub ss_out: i64,
    /// `-t` / `-to` of the output: counted from `ss_out`, wherever the first picture lies.
    pub len_out: Option<i64>,
    /// Pictures from here on go, wherever the first one lies.
    until: Option<i64>,
    first_in: Option<i64>,
    /// The first tick that is not in front of the end `len_out` gives.
    end_out: Option<i64>,
    tb: Rational,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Before,
    Keep,
    After,
}

impl Window {
    pub fn new(trim_in: bool, cut_in: i64, len_in: Option<i64>, ss_out: i64, len_out: Option<i64>) -> Window {
        Window {
            trim_in,
            cut_in,
            len_in,
            ss_out,
            len_out,
            until: None,
            first_in: None,
            end_out: None,
            tb: Rational::MICROS,
        }
    }

    /// The pictures from `from` on that are shown before `until`.
    pub fn range(from: Option<i64>, until: Option<i64>) -> Window {
        Window { trim_in: from.is_some(), cut_in: from.unwrap_or(0), until, ..Window::default() }
    }

    /// In front of the start.
    pub fn before(&self, t: i64) -> bool {
        (self.trim_in && t < self.cut_in) || (self.ss_out > 0 && t < self.ss_out)
    }

    /// Lengths in ticks of `tb`.
    fn in_ticks(mut self, tb: Rational) -> Window {
        let ticks = |us: i64| rescale(us, Rational::MICROS, tb).max((us > 0) as i64);
        self.len_in = self.len_in.map(ticks);
        self.tb = tb;
        // (the first tick that is not in front of it)
        self.until = self.until.map(|us| {
            let mut t = rescale(us, Rational::MICROS, tb);
            while rescale(t, tb, Rational::MICROS) < us {
                t += 1;
            }
            while rescale(t - 1, tb, Rational::MICROS) >= us {
                t -= 1;
            }
            t
        });
        self
    }

    /// A packet of the stream has this time, in microseconds and in ticks. Every packet is
    /// told before a picture that is shown after it is judged, which holds for packets in
    /// decoding order and pictures as a decoder puts them out.
    pub fn note(&mut self, t: i64, ticks: i64) {
        if self.trim_in && t < self.cut_in {
            return;
        }
        self.first_in = Some(self.first_in.map_or(ticks, |f| f.min(ticks)));
        if self.len_in.is_some_and(|e| ticks - self.first_in.unwrap_or(ticks) >= e) {
            return;
        }
        if let (None, Some(len)) = (self.end_out, self.len_out) {
            // (`t` is rounded to a microsecond)
            let ahead = (self.ss_out + len - t - 1) as f64 / 1e6 / self.tb.as_f64();
            self.end_out = Some(ticks + ahead.ceil() as i64);
        }
    }

    /// The time the kept part ends at in ticks, as far as it is known.
    pub fn bound(&self) -> Option<i64> {
        let a = self.first_in.zip(self.len_in).map(|(f, e)| f + e);
        [a, self.end_out, self.until].into_iter().flatten().min()
    }

    pub fn judge(&self, t: i64, ticks: i64) -> Verdict {
        if self.before(t) {
            Verdict::Before
        } else if self.bound().is_some_and(|b| ticks >= b) {
            Verdict::After
        } else {
            Verdict::Keep
        }
    }
}

/// How many packets at the front of a group of pictures (in decoding order) can be copied
/// when only the pictures shown before `bound` are kept: all of them are shown before it,
/// and every other kept picture of the group is shown after all of them. The rest of the kept
/// pictures has to be coded anew. `pts` are the presentation times of the group's packets.
pub fn copy_prefix(pts: &[i64], bound: Option<i64>) -> usize {
    let Some(bound) = bound else { return pts.len() };
    let mut n = pts.iter().position(|&t| t >= bound).unwrap_or(pts.len());
    loop {
        let Some(last) = pts[..n].iter().copied().max() else { return 0 };
        if pts[n..].iter().any(|&t| t < bound && t < last) {
            n -= 1;
        } else {
            return n;
        }
    }
}

/// A cut, or several that make up one stream.
pub enum Smart {
    Cut(Box<SmartCut>),
    #[cfg(all(feature = "hevc", feature = "hevcenc"))]
    Hevc(Box<hevc::HevcCut>),
    Join(Box<join::SmartJoin>),
}

/// Can streams of this codec be cut?
pub fn cuts(codec: CodecId) -> bool {
    codec == CodecId::H264 || codec == CodecId::Hevc && cfg!(all(feature = "hevc", feature = "hevcenc"))
}

impl Smart {
    /// A cut of one stream; `filter` is on for a part of the time.
    pub fn cut(
        params: &CodecParameters,
        tb: Rational,
        options: Options,
        window: Window,
        label: String,
        filter: Option<range::RangeFilter>,
    ) -> Result<Smart> {
        #[cfg(all(feature = "hevc", feature = "hevcenc"))]
        if params.codec_id == CodecId::Hevc {
            let mut cut = hevc::HevcCut::new(params, tb, options, window, label)?;
            cut.set_filter(filter);
            return Ok(Smart::Hevc(Box::new(cut)));
        }
        let mut cut = SmartCut::new(params, tb, options, window, label)?;
        cut.set_filter(filter);
        Ok(Smart::Cut(Box::new(cut)))
    }
    pub fn extradata(&self) -> &[u8] {
        match self {
            Smart::Cut(c) => c.extradata(),
            #[cfg(all(feature = "hevc", feature = "hevcenc"))]
            Smart::Hevc(c) => c.extradata(),
            Smart::Join(j) => j.extradata(),
        }
    }
    pub fn take_output(&mut self) -> Vec<Packet> {
        match self {
            Smart::Cut(c) => c.take_output(),
            #[cfg(all(feature = "hevc", feature = "hevcenc"))]
            Smart::Hevc(c) => c.take_output(),
            Smart::Join(j) => j.take_output(),
        }
    }
    /// `part`: see [`fffmpeg_core::Demuxer::part`].
    pub fn push(&mut self, p: Packet, stored_dts: bool, part: (usize, i64)) -> Result<bool> {
        match self {
            Smart::Cut(c) => c.push(p, stored_dts),
            #[cfg(all(feature = "hevc", feature = "hevcenc"))]
            Smart::Hevc(c) => c.push(p, stored_dts),
            Smart::Join(j) => j.push(p, stored_dts, part),
        }
    }
    pub fn finish(&mut self) -> Result<()> {
        match self {
            Smart::Cut(c) => c.finish(),
            #[cfg(all(feature = "hevc", feature = "hevcenc"))]
            Smart::Hevc(c) => c.finish(),
            Smart::Join(j) => j.finish(),
        }
    }
    /// How long pictures are decoded before they are shown.
    fn delay(&self) -> i64 {
        match self {
            Smart::Cut(c) => c.delay(),
            #[cfg(all(feature = "hevc", feature = "hevcenc"))]
            Smart::Hevc(c) => c.delay(),
            Smart::Join(_) => 0,
        }
    }
    fn stats(&self) -> Stats {
        match self {
            Smart::Cut(c) => c.stats,
            #[cfg(all(feature = "hevc", feature = "hevcenc"))]
            Smart::Hevc(c) => c.stats,
            Smart::Join(_) => Stats::default(),
        }
    }
    fn take_filter(&mut self) -> Option<range::RangeFilter> {
        match self {
            Smart::Cut(c) => c.take_filter(),
            #[cfg(all(feature = "hevc", feature = "hevcenc"))]
            Smart::Hevc(c) => c.take_filter(),
            Smart::Join(_) => None,
        }
    }
    fn set_filter(&mut self, filter: Option<range::RangeFilter>) {
        match self {
            Smart::Cut(c) => c.set_filter(filter),
            #[cfg(all(feature = "hevc", feature = "hevcenc"))]
            Smart::Hevc(c) => c.set_filter(filter),
            Smart::Join(j) => j.set_filter(filter),
        }
    }
    pub fn summary(&self) -> String {
        match self {
            Smart::Cut(c) => c.summary(),
            #[cfg(all(feature = "hevc", feature = "hevcenc"))]
            Smart::Hevc(c) => c.summary(),
            Smart::Join(j) => j.summary(),
        }
    }
}

/// What the cut has done, for the summary.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub copied: u64,
    pub copied_bytes: u64,
    pub encoded: u64,
    pub encoded_bytes: u64,
    /// Parts that were coded anew.
    pub segments: u64,
}

impl Stats {
    fn line(&self, label: &str) -> String {
        let total = (self.copied + self.encoded).max(1);
        format!(
            "{label} smart cut: {} pictures copied ({} bytes), {} coded anew in {} part{} ({} bytes): {:.2}% of the \
             pictures are the source's",
            self.copied,
            self.copied_bytes,
            self.encoded,
            self.segments,
            if self.segments == 1 { "" } else { "s" },
            self.encoded_bytes,
            100.0 * self.copied as f64 / total as f64
        )
    }
}

#[derive(PartialEq, Eq, Clone, Copy, Debug)]
enum State {
    /// Nothing is wanted yet: the packets since the last keyframe wait in `held`.
    Wait,
    /// Pictures are decoded and coded anew.
    Encode,
    /// The group of pictures in `held` is copied when it is complete.
    Copy,
    Done,
}

/// Where a cut goes in a stream that is joined from several ([`crate::join`]).
#[derive(Default)]
pub struct Place {
    /// Numbers of the new pictures' sets.
    pub own_ids: (u32, u32),
    /// New numbers for the sets of the source.
    pub renumber: Option<Renumber>,
    /// IDR pictures coded for the parts in front, and `idr_pic_id` of the packet in front if it is one.
    pub idr_count: u32,
    pub last_idr: Option<u32>,
    /// What all sets of the joined stream say about the pictures a decoder keeps, if they differ.
    pub room: Option<Room>,
}

pub struct SmartCut {
    params: CodecParameters,
    tb: Rational,
    nal_len: usize,
    /// The packets come with start codes and are changed to the MP4 form.
    start_codes: bool,
    sets: Sets,
    /// Numbers of the parameter sets of the new pictures.
    own_ids: (u32, u32),
    /// The record of the output stream: the sets of the source and those of the new pictures.
    extradata: Vec<u8>,
    /// What the new pictures' encoder says its stream is.
    own_extradata: Vec<u8>,
    options: Options,
    window: Window,
    /// Why nothing is copied (any more).
    no_copy: Option<String>,
    state: State,
    held: Vec<Packet>,
    held_bytes: usize,
    dec: Option<Box<dyn Decoder>>,
    enc: Option<Box<dyn Encoder>>,
    /// Durations of the packets that went into the decoder, by presentation time.
    durations: BTreeMap<i64, i64>,
    /// Times of the pictures that went into the encoder, a packet still to come for each.
    fed: VecDeque<i64>,
    /// Those of them whose packets have not come out.
    under_way: BTreeSet<i64>,
    /// Presentation time minus decoding time of the first keyframe: the new packets keep it.
    delay: Option<i64>,
    last_dts: Option<i64>,
    last_pts_out: Option<i64>,
    /// `idr_pic_id` of the packet written last, if that is an IDR picture.
    last_idr: Option<u32>,
    idr_count: u32,
    /// `idr_pic_id` of the IDR picture at the front of `held`.
    held_idr: Option<u32>,
    /// The sets of the new pictures.
    own_sets: Sets,
    /// The source's sets as they are at the front of `held`, and as its record gives them.
    lead: Vec<Vec<u8>>,
    base: Vec<Vec<u8>>,
    /// The source's sets as a decoder of the output knows them.
    told: Vec<Vec<u8>>,
    /// The packet written last is one of the new pictures.
    last_own: bool,
    /// Times of pictures that are there for others only (`Packet::discard`).
    hidden: BTreeSet<i64>,
    /// Packets the decoder could not take.
    errors: u64,
    seen_key: bool,
    /// Its sets in the output stream, if others there have their numbers.
    renumber: Option<Renumber>,
    /// Filters that are on for a part of the time.
    filter: Option<range::RangeFilter>,
    /// Something else is in front in the output: the first packet brings its sets.
    joined: bool,
    out: Vec<Packet>,
    pub stats: Stats,
    label: String,
}

fn pix_fmt_of(sps: &Sps) -> Option<PixelFormat> {
    Some(match (sps.format.chroma, sps.format.depth) {
        // (what the decoder hands out for monochrome)
        (0, 8) => PixelFormat::Yuv420p,
        (0, 10) => PixelFormat::Yuv420p10le,
        (1, 8) => PixelFormat::Yuv420p,
        (2, 8) => PixelFormat::Yuv422p,
        (3, 8) => PixelFormat::Yuv444p,
        (1, 10) => PixelFormat::Yuv420p10le,
        (2, 10) => PixelFormat::Yuv422p10le,
        (3, 10) => PixelFormat::Yuv444p10le,
        _ => return None,
    })
}

fn profile_name(idc: u8) -> Option<&'static str> {
    Some(match idc {
        66 | 88 => "baseline",
        77 => "main",
        100 => "high",
        110 => "high10",
        122 => "high422",
        244 => "high444",
        _ => return None,
    })
}

/// Does the packet hold a NAL unit of this type (7: a sequence parameter set, 9: an access unit
/// delimiter)?
fn has_nal(data: &[u8], kind: u8) -> bool {
    length_prefixed_nals(data, 4).is_ok_and(|n| n.iter().any(|n| n.first().is_some_and(|b| b & 0x1f == kind)))
}

/// A packet whose parameter sets have other numbers.
fn renumbered(data: &[u8], map: &Renumber) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(data.len() + 64);
    for nal in length_prefixed_nals(data, 4)? {
        if let Some(n) = map.nal(nal)? {
            out.extend_from_slice(&(n.len() as u32).to_be_bytes());
            out.extend_from_slice(&n);
        }
    }
    Ok(out)
}

/// Put parameter sets in front of a picture, behind its access unit delimiter if it has one.
fn put_sets(data: &mut Vec<u8>, sets: &[Vec<u8>]) {
    let at = match length_prefixed_nals(data, 4) {
        Ok(n) => n.first().filter(|n| n.first().is_some_and(|b| b & 0x1f == 9)).map_or(0, |n| 4 + n.len()),
        Err(_) => return,
    };
    let mut front = Vec::new();
    for nal in sets {
        front.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        front.extend_from_slice(nal);
    }
    data.splice(at..at, front);
}

impl SmartCut {
    /// `params`: the source stream. `options`: what the command line says for the encoder of
    /// this output stream (`-crf`, `-preset`, ...).
    pub fn new(
        params: &CodecParameters,
        tb: Rational,
        options: Options,
        window: Window,
        label: String,
    ) -> Result<SmartCut> {
        SmartCut::new_at(params, tb, options, window, label, None)
    }

    /// The same as a part of a stream that others are part of.
    pub fn new_at(
        params: &CodecParameters,
        tb: Rational,
        mut options: Options,
        window: Window,
        label: String,
        place: Option<Place>,
    ) -> Result<SmartCut> {
        if params.codec_id != CodecId::H264 {
            return Err(Error::arg(format!(
                "{label} -c:v smart cuts H.264 streams; this one is {}. Use an encoder or -c:v copy.",
                params.codec_id.name()
            )));
        }
        // MPEG-TS and raw streams have start codes; from here on everything is in the MP4 form.
        let mut params = params.clone();
        let start_codes = is_annexb(&params.extradata);
        if start_codes {
            if let Some(avc) = AvcConfig::from_annexb(&params.extradata) {
                params.extradata = AvcConfig { nal_length_size: 4, ..avc }.to_avcc_full();
            }
        }
        let start_codes = start_codes && !is_annexb(&params.extradata);
        let params = &params;
        let mut no_copy = None;
        let mut sets = Sets::new();
        let mut nal_len = 4;
        let mut source = None;
        match AvcConfig::parse(&params.extradata) {
            Ok(avc) if !avc.sps.is_empty() && !avc.pps.is_empty() => {
                nal_len = avc.nal_length_size;
                for nal in avc.sps.iter().chain(&avc.pps) {
                    if sets.add(nal) == Arrival::Unreadable {
                        no_copy = Some(String::from("a parameter set of the stream cannot be read"));
                    }
                }
                if nal_len != 4 {
                    no_copy = Some(format!("its NAL units have lengths of {nal_len} bytes"));
                }
                source = Some(avc);
            }
            _ => no_copy = Some(String::from("the stream has no MP4 configuration record (avcC)")),
        }
        if sets.all_sps().any(|s| !s.frame_mbs_only) {
            no_copy = Some(String::from("the stream is coded in fields (interlaced)"));
        }
        if sets.all_sps().any(|s| s.format.chroma == 0) {
            no_copy = Some(String::from("the stream is monochrome, which libfffh264 does not write"));
        }
        let joined = place.is_some();
        let Place { own_ids: given_ids, mut renumber, idr_count, last_idr, mut room } = place.unwrap_or_default();
        let own_ids = match sets.free_ids() {
            _ if joined => given_ids,
            Some(ids) if no_copy.is_none() => ids,
            _ => {
                no_copy.get_or_insert_with(|| String::from("the stream uses every parameter set number"));
                (0, 0)
            }
        };
        // ---- the encoder of the new pictures: what its stream has to say is taken from the source
        let first = sets.all_sps().next();
        if !options.contains("crf") && !options.contains("qp") && !options.contains("b") {
            options.set("crf", DEFAULT_CRF);
        }
        if !options.contains("preset") {
            options.set("preset", DEFAULT_PRESET);
        }
        // B pictures (`-bf`) take a fifth less, but the worst of them are a little worse: only on
        // request, and where the source has them as well, for nothing may wait longer for its
        // turn than in the source.
        let waits = first.filter(|s| s.bitstream_restriction && s.poc_type != 2).map_or(0, |s| s.num_reorder_frames);
        let wanted = options.get("bf").and_then(|v| v.parse::<i32>().ok()).unwrap_or(0) > 0;
        options.set("bf", if wanted && waits > 0 { "2" } else { "0" });
        options.set("b-pyramid", if waits > 1 { "normal" } else { "none" });
        // (so that the sets are the same if there is no room for them after all)
        options.set("weightb", "0");
        options.set("g", "1000000");
        options.set("sps-id", own_ids.0.to_string());
        options.set("pps-id", own_ids.1.to_string());
        if let Some(sps) = first {
            if !options.contains("profile") {
                if let Some(p) = profile_name(sps.profile_idc) {
                    options.set("profile", p);
                }
            }
            // Without a word on it, what the level allows is what a decoder counts on.
            let (reorder, dpb) = sets.all_sps().fold((0, 0), |a, s| {
                let (r, d) = match (s.bitstream_restriction, s.poc_type) {
                    (true, _) => (s.num_reorder_frames, s.max_dec_frame_buffering),
                    (false, 2) => (0, s.level_dpb_frames()),
                    (false, _) => (s.level_dpb_frames(), s.level_dpb_frames()),
                };
                (a.0.max(r), a.1.max(d))
            });
            // The new pictures' sets say how many pictures wait. Where the source's leave it out,
            // ffmpeg starts without a delay and loses pictures when a later set brings one: so
            // the source's sets say what holds without a word (E.2.1) as well.
            let silent = |s: &Sps| (!s.bitstream_restriction && s.poc_type != 2) || s.num_reorder_frames != reorder;
            if !joined && no_copy.is_none() && sets.all_sps().any(silent) {
                let level = sets.all_sps().map(|s| s.level_idc as u8).max().unwrap_or(0);
                room = Some(Room { reorder, frames: dpb, level });
                renumber = Some(Renumber::default().with_room(room));
            }
            let signal = match sps.signal {
                None => String::from("0"),
                Some((f, r, None)) => format!("{f}:{}", r as u8),
                Some((f, r, Some([a, b, c]))) => format!("{f}:{}:{a}:{b}:{c}", r as u8),
            };
            options.set("vui-signal", signal);
            if let Some([a, b]) = sps.chroma_loc {
                options.set("vui-chroma-loc", format!("{a}:{b}"));
            }
            let (reorder, dpb) = room.map_or((reorder, dpb), |r| (r.reorder, r.frames));
            options.set("reorder-frames", reorder.to_string());
            options.set("dpb-frames", dpb.to_string());
        }
        let mut cut = SmartCut {
            params: params.clone(),
            tb,
            nal_len,
            start_codes,
            sets,
            own_ids,
            extradata: Vec::new(),
            own_extradata: Vec::new(),
            options,
            window: window.in_ticks(tb),
            no_copy,
            state: State::Wait,
            held: Vec::new(),
            held_bytes: 0,
            dec: None,
            enc: None,
            durations: BTreeMap::new(),
            fed: VecDeque::new(),
            under_way: BTreeSet::new(),
            delay: None,
            last_dts: None,
            last_pts_out: None,
            last_idr,
            idr_count,
            held_idr: None,
            own_sets: Sets::new(),
            lead: Vec::new(),
            base: Vec::new(),
            told: Vec::new(),
            last_own: false,
            hidden: BTreeSet::new(),
            errors: 0,
            seen_key: false,
            renumber,
            filter: None,
            joined,
            out: Vec::new(),
            stats: Stats::default(),
            label,
        };
        let fmt = cut.sets.all_sps().next().and_then(pix_fmt_of).or(params.pix_fmt);
        let Some(fmt) = fmt else {
            return Err(Error::arg(format!("{} -c:v smart: the sample format of the stream is not known", cut.label)));
        };
        // With the level of the source where the encoder takes it: nothing in the new pictures asks for more.
        let level = cut.sets.all_sps().next().map(|s| s.level_idc.to_string());
        let mut probe = None;
        if let (Some(level), false) = (&level, cut.options.contains("level")) {
            cut.options.set("level", level.clone());
            probe = cut.make_encoder(fmt, params.width, params.height).ok();
            if probe.is_none() {
                cut.options.remove("level");
            }
        }
        let probe = match probe {
            Some(p) => p,
            None => cut.make_encoder(fmt, params.width, params.height).map_err(|e| {
                Error::arg(format!(
                    "{} -c:v smart: libfffh264 cannot code pictures like those of the stream ({e})",
                    cut.label
                ))
            })?,
        };
        cut.own_extradata = probe.params().extradata.clone();
        let own = AvcConfig::parse(&cut.own_extradata)?;
        for nal in own.sps.iter().chain(&own.pps) {
            cut.own_sets.add(nal);
        }
        cut.extradata = match (&source, &cut.no_copy) {
            (Some(src), None) => {
                let mut all = src.clone();
                all.nal_length_size = 4;
                if let Some(r) = room.filter(|_| !joined) {
                    all.sps = all.sps.iter().map(|n| with_room(n, r)).collect::<Result<_>>()?;
                }
                all.sps.extend(own.sps.iter().cloned());
                all.pps.extend(own.pps.iter().cloned());
                all.to_avcc_full()
            }
            _ => cut.own_extradata.clone(),
        };
        cut.base = cut.sets.nals();
        cut.told = cut.base.clone();
        if let Some(why) = &cut.no_copy {
            log_warn!("{} -c:v smart: every picture is coded anew: {why}.", cut.label);
        }
        Ok(cut)
    }

    /// Pictures that `filter` changes are filtered and coded anew.
    pub fn set_filter(&mut self, filter: Option<range::RangeFilter>) {
        self.filter = filter;
    }

    pub fn take_filter(&mut self) -> Option<range::RangeFilter> {
        self.filter.take()
    }

    /// The record of the new pictures alone.
    pub fn own_extradata(&self) -> &[u8] {
        &self.own_extradata
    }

    /// How long pictures are decoded before they are shown, once the first packet is in.
    pub fn delay(&self) -> i64 {
        self.delay.unwrap_or(0)
    }

    /// For the next part of a joined stream: see [`Place`].
    pub fn idr_state(&self) -> (u32, Option<u32>) {
        (self.idr_count, self.last_idr)
    }

    /// The configuration record of the output stream.
    pub fn extradata(&self) -> &[u8] {
        &self.extradata
    }

    pub fn take_output(&mut self) -> Vec<Packet> {
        std::mem::take(&mut self.out)
    }

    fn make_encoder(&self, fmt: PixelFormat, width: usize, height: usize) -> Result<Box<dyn Encoder>> {
        let mut p = CodecParameters::video(CodecId::H264, width, height, fmt);
        p.frame_rate = self.params.frame_rate;
        // (what the stream says, which the container may override for all of it)
        p.sar = self.sets.all_sps().next().map_or(self.params.sar, |s| match s.sar_present {
            true => s.sar,
            false => Rational::new(0, 1),
        });
        p.color = self.params.color;
        let mut cfg = EncoderConfig::new(p, self.tb);
        cfg.options = self.options.clone();
        let id = match self.last_idr {
            Some(last) if last == (IDR_PIC_ID + self.idr_count) & 0xffff => IDR_PIC_ID + self.idr_count + 1,
            _ => IDR_PIC_ID + self.idr_count,
        };
        cfg.options.set("idr-pic-id", (id & 0xffff).to_string());
        // (each of the pictures that wait takes a tick between two decoding times)
        if self.seen_key && self.delay.unwrap_or(0) < 4 && cfg.options.get("bf") != Some("0") {
            let refs = cfg.options.get("b-pyramid") == Some("normal");
            cfg.options.set("bf", "0");
            cfg.options.set("b-headers", if refs { "2" } else { "1" });
        }
        cfg.global_header = true;
        fffmpeg_h264enc::make_encoder(&cfg)
    }

    fn us(&self, t: i64) -> i64 {
        rescale(t, self.tb, Rational::MICROS)
    }

    /// Look at a packet of the source: is it an IDR picture, and may it be copied?
    /// Also how many pictures it takes until everything is right when decoding starts here
    /// (a recovery point of a stream without IDR pictures).
    fn inspect(&mut self, data: &[u8]) -> (bool, Option<u32>, u32) {
        let Ok(nals) = length_prefixed_nals(data, self.nal_len) else {
            self.forbid("a packet is not a sequence of NAL units");
            return (false, None, 0);
        };
        let mut idr = false;
        let mut idr_id = None;
        let mut recovery = 0;
        let mut slices = 0;
        for nal in nals {
            let Some(&head) = nal.first() else { continue };
            match head & 0x1f {
                7 | 8 => match self.sets.add(nal) {
                    Arrival::Same => {}
                    Arrival::Unreadable => self.forbid("a parameter set in the stream cannot be read"),
                    Arrival::New | Arrival::Replaces => {
                        // The packets bring their sets along; the numbers of the new pictures'
                        // sets have to stay their own, and frames stay frames.
                        let taken = match head & 0x1f {
                            7 => fffmpeg_h264::probe::sps_of_nal(nal).map(|s| s.id as u32).ok() == Some(self.own_ids.0),
                            _ => fffmpeg_h264::probe::pps_ids(nal).map(|i| i.0) == Some(self.own_ids.1),
                        };
                        if self.renumber.is_some() {
                            self.forbid(
                                "the stream brings another parameter set on the way, and it is joined with others",
                            );
                        } else if taken {
                            self.forbid("the stream brings a parameter set with the number of the new pictures' set");
                        } else if self.sets.all_sps().any(|s| !s.frame_mbs_only) {
                            self.forbid("the stream goes on in fields (interlaced)");
                        }
                    }
                },
                kind @ (1 | 5) => {
                    slices += 1;
                    match self.sets.slice_start(nal) {
                        None => self.forbid("a slice names a parameter set that is not known"),
                        Some(s) if s.field => self.forbid("the stream has field pictures"),
                        Some(s) => {
                            if kind == 5 {
                                idr = true;
                                idr_id = s.idr_pic_id;
                            }
                        }
                    }
                }
                2..=4 => self.forbid("the stream uses data partitioning"),
                6 => recovery = recovery.max(fffmpeg_h264::probe::recovery_frames(nal).unwrap_or(0)),
                _ => {}
            }
        }
        (idr && slices > 0, idr_id, if idr { 0 } else { recovery })
    }

    fn forbid(&mut self, why: &str) {
        if self.no_copy.is_none() {
            log_warn!("{} -c:v smart: pictures are coded anew from here on: {why}.", self.label);
            self.no_copy = Some(why.to_string());
        }
    }

    /// When the new picture shown at `pts`, the next to come out of the encoder, is decoded: in the
    /// order of the pictures as they went in, the delay of the source earlier. Pictures that come
    /// at irregular times may leave less room in front of one that waits (B pictures).
    fn decoding_time(&mut self, pts: i64) -> i64 {
        let at = self.fed.pop_front().unwrap_or(pts) - self.delay.unwrap_or(0);
        self.under_way.remove(&pts);
        match self.under_way.first() {
            Some(&next) if next < pts => at.min(next - 2),
            _ => at.min(pts),
        }
    }

    /// Write a packet. `copied`: it is the source's.
    fn emit(&mut self, mut p: Packet, copied: bool, idr: Option<u32>) -> Result<()> {
        let pts = p.pts.ok_or_else(|| Error::invalid("-c:v smart: a packet has no timestamp"))?;
        if !copied {
            p.dts = Some(self.decoding_time(pts));
        }
        if let (Some(d), Some(last)) = (p.dts, self.last_dts) {
            if d <= last {
                p.dts = Some(last + 1);
            }
        }
        if p.dts.is_some_and(|d| d > pts) {
            return Err(Error::invalid(format!(
                "{} -c:v smart: the decoding times of the stream leave no room for the pictures that are coded anew \
                 (at {:.6} s)",
                self.label,
                pts as f64 * self.tb.as_f64()
            )));
        }
        if copied {
            if idr.is_some() {
                // The decoder has the sets of the new pictures at hand, or the source has
                // changed its own in a packet that is not part of the cut.
                // (At the very front, muxers of streams with start codes add the sets themselves,
                // but in front of an access unit delimiter they would belong to nothing.)
                let front = self.last_dts.is_none() && has_nal(&p.data, 9);
                let first = self.last_dts.is_none() && self.joined;
                if (self.last_own || self.lead != self.told || front || first) && !has_nal(&p.data, 7) {
                    put_sets(&mut p.data, &self.lead);
                }
                self.told = self.lead.clone();
                self.last_own = false;
            }
            if idr.is_some() && idr == self.last_idr {
                log_warn!(
                    "{} -c:v smart: two IDR pictures in a row have the same idr_pic_id at {:.6} s.",
                    self.label,
                    pts as f64 * self.tb.as_f64()
                );
            }
            if let Some(map) = &self.renumber {
                p.data = renumbered(&p.data, map)?;
            }
            self.stats.copied += 1;
            self.stats.copied_bytes += p.size() as u64;
        } else {
            if idr.is_some() && !self.last_own && (self.no_copy.is_none() || self.joined) {
                put_sets(&mut p.data, &self.own_sets.nals());
            }
            self.last_own = true;
            self.stats.encoded += 1;
            self.stats.encoded_bytes += p.size() as u64;
        }
        self.last_idr = idr;
        self.last_dts = p.dts.or(self.last_dts);
        self.last_pts_out = Some(self.last_pts_out.map_or(pts, |l| l.max(pts)));
        self.out.push(p);
        Ok(())
    }

    // ---- coding anew

    fn decode(&mut self, p: &Packet) -> Result<()> {
        let mut with_sets = None;
        if self.dec.is_none() {
            self.dec = Some(fffmpeg_h264::make_decoder(&self.params, &Options::new())?);
            if self.nal_len == 4 && self.lead != self.base && !has_nal(&p.data, 7) {
                // changed on the way, by a packet this decoder has not seen
                let mut p = p.clone();
                put_sets(&mut p.data, &self.lead);
                with_sets = Some(p);
            }
        }
        let p = with_sets.as_ref().unwrap_or(p);
        if let Some(t) = p.pts {
            self.durations.insert(t, p.duration);
        }
        let dec = self.dec.as_mut().unwrap();
        match dec.send_packet(p) {
            Ok(()) | Err(Error::Again) => {}
            Err(e) => self.damage(e)?,
        }
        self.drain_decoder()
    }

    /// A packet that does not decode costs its picture, not the cut (as with any encoder).
    fn damage(&mut self, e: Error) -> Result<()> {
        if !matches!(e, Error::InvalidData(_) | Error::Unsupported(_)) {
            return Err(e);
        }
        self.errors += 1;
        if self.errors <= 5 {
            log_warn!("{} -c:v smart: a picture could not be decoded: {e}", self.label);
        }
        Ok(())
    }

    fn drain_decoder(&mut self) -> Result<()> {
        loop {
            let Some(dec) = self.dec.as_mut() else { return Ok(()) };
            match dec.receive_frame() {
                Ok(f) => self.picture(f)?,
                Err(Error::Again) | Err(Error::Eof) => return Ok(()),
                Err(e) => {
                    self.damage(e)?;
                    return Ok(());
                }
            }
        }
    }

    /// A decoded picture: code it if it is one of those that are kept and not copied.
    fn picture(&mut self, frame: Frame) -> Result<()> {
        let Frame::Video(mut v) = frame else { return Ok(()) };
        let Some(pts) = v.pts else { return Ok(()) };
        if v.time_base.is_valid() && v.time_base != self.tb {
            v.pts = Some(rescale(pts, v.time_base, self.tb));
            v.duration = rescale(v.duration, v.time_base, self.tb);
        }
        v.time_base = self.tb;
        let pts = v.pts.unwrap();
        if self.hidden.remove(&pts) {
            return Ok(());
        }
        // (what is in the output already: the copied pictures of this group)
        if self.state == State::Done || self.last_pts_out.is_some_and(|l| pts <= l) {
            return Ok(());
        }
        match self.window.judge(self.us(pts), pts) {
            Verdict::Before => return Ok(()),
            Verdict::After => {
                self.state = State::Done;
                return Ok(());
            }
            Verdict::Keep => {}
        }
        if let Some(f) = self.filter.as_mut().filter(|f| f.changes(pts)) {
            v = f.apply(v, self.params.frame_rate)?;
        }
        if self.enc.is_none() {
            let enc = self.make_encoder(v.format, v.width, v.height)?;
            if enc.params().extradata != self.own_extradata {
                return Err(Error::invalid(format!(
                    "{} -c:v smart: the pictures at {:.6} s are not what the stream said it holds ({}x{} {})",
                    self.label,
                    pts as f64 * self.tb.as_f64(),
                    v.width,
                    v.height,
                    v.format.name()
                )));
            }
            self.enc = Some(enc);
            self.idr_count += 1;
            self.stats.segments += 1;
        }
        v.key = false;
        self.fed.push_back(pts);
        self.under_way.insert(pts);
        let enc = self.enc.as_mut().unwrap();
        enc.send_frame_owned(Frame::Video(v))?;
        self.drain_encoder()
    }

    fn drain_encoder(&mut self) -> Result<()> {
        loop {
            let Some(enc) = self.enc.as_mut() else { return Ok(()) };
            match enc.receive_packet() {
                Ok(mut p) => {
                    p.time_base = self.tb;
                    if let Some(d) = p.pts.and_then(|t| self.durations.get(&t)) {
                        p.duration = *d;
                    }
                    let id = length_prefixed_nals(&p.data, 4).ok().and_then(|nals| {
                        nals.iter().find_map(|n| self.own_sets.slice_start(n).and_then(|s| s.idr_pic_id))
                    });
                    self.emit(p, false, id)?;
                }
                Err(Error::Again) | Err(Error::Eof) => return Ok(()),
                Err(e) => return Err(e),
            }
        }
    }

    fn end_decoder(&mut self) -> Result<()> {
        if let Some(mut dec) = self.dec.take() {
            dec.flush()?;
            self.dec = Some(dec);
            self.drain_decoder()?;
            self.dec = None;
        }
        Ok(())
    }

    /// The end of a part that is coded anew: everything still under way comes out.
    fn end_segment(&mut self) -> Result<()> {
        self.end_decoder()?;
        if let Some(mut enc) = self.enc.take() {
            enc.flush()?;
            self.enc = Some(enc);
            self.drain_encoder()?;
            self.enc = None;
        }
        self.durations.clear();
        Ok(())
    }

    // ---- copying

    /// The group of pictures in `held` is complete: copy what can be copied of it, code the
    /// rest of what is kept.
    fn finish_group(&mut self) -> Result<()> {
        let held = std::mem::take(&mut self.held);
        self.held_bytes = 0;
        if held.is_empty() {
            return Ok(());
        }
        let pts: Vec<i64> = held.iter().map(|p| p.pts.unwrap_or(0)).collect();
        let bound = self.window.bound();
        // A picture that a filter changes ends the copy like the end of the cut does; the group
        // is coded anew from there on, for its pictures are predicted from each other.
        let changed = self.filter.as_ref().and_then(|f| pts.iter().copied().filter(|&t| f.changes(t)).min());
        let n = copy_prefix(&pts, [bound, changed].into_iter().flatten().min());
        let rest = pts[n..].iter().filter(|&&t| bound.is_none_or(|b| t < b)).count();
        for (i, p) in held.iter().enumerate().take(n) {
            let idr = if i == 0 { self.held_idr } else { None };
            self.emit(p.clone(), true, idr)?;
        }
        if rest > 0 {
            // The decoder needs everything up to the last picture that is kept; the pictures
            // that were copied are not coded again (`picture` knows them by their times).
            let last = (0..held.len()).rev().find(|&i| bound.is_none_or(|b| pts[i] < b)).unwrap_or(0);
            let state = self.state;
            for p in &held[..=last] {
                self.decode(p)?;
            }
            self.end_segment()?;
            self.state = state;
        }
        Ok(())
    }

    /// The group in `held` cannot be copied after all: decode it and go on coding.
    fn demote(&mut self) -> Result<()> {
        let held = std::mem::take(&mut self.held);
        self.held_bytes = 0;
        self.state = State::Encode;
        for p in &held {
            if self.state == State::Done {
                break;
            }
            self.decode(p)?;
        }
        Ok(())
    }

    fn hold(&mut self, p: Packet) {
        self.held_bytes += p.size();
        self.held.push(p);
    }

    /// The next packet of the stream, in decoding order. False: nothing more is needed.
    pub fn push(&mut self, mut p: Packet, stored_dts: bool) -> Result<bool> {
        if self.state == State::Done {
            return Ok(false);
        }
        if !p.time_base.is_valid() {
            p.time_base = self.tb;
        }
        if p.time_base != self.tb {
            p.rescale_ts(self.tb);
        }
        if p.pts.is_none() {
            p.pts = p.dts;
        }
        if self.start_codes {
            p.data = annexb_to_length_prefixed(&p.data);
        }
        let Some(pts) = p.pts else {
            return Err(Error::invalid(format!("{} -c:v smart: a packet has no timestamp", self.label)));
        };
        let first = !self.seen_key;
        if first {
            if !p.key {
                return Ok(true);
            }
            self.seen_key = true;
            self.delay = Some(p.dts.map_or(0, |d| (pts - d).max(0)));
        }
        let t = self.us(pts);
        // (outside an edit list, for one: decoded, never shown, so not copied either)
        let hidden = p.discard;
        if hidden {
            self.hidden.insert(pts);
        } else {
            self.window.note(t, pts);
        }
        let (idr, idr_id, recovery) = self.inspect(&p.data);
        if first && recovery > 0 {
            return Err(Error::invalid(format!(
                "{} -c:v smart: the stream has no IDR picture near the start (intra refresh): decoding from {:.6} s \
                 gives whole pictures only {recovery} pictures later. Put -ss behind the input: then it is decoded from \
                 its beginning.",
                self.label,
                pts as f64 * self.tb.as_f64()
            )));
        }
        let copyable = idr && !hidden && self.no_copy.is_none();
        let wanted = !self.window.before(t);
        match self.state {
            State::Done => {}
            State::Wait => {
                if copyable && wanted {
                    self.held.clear();
                    self.held_bytes = 0;
                    self.start_copy(p, idr_id)?;
                } else if wanted {
                    // the pictures since the keyframe are needed now
                    self.state = State::Encode;
                    if self.held.is_empty() {
                        self.lead = self.sets.nals();
                    }
                    let held = std::mem::take(&mut self.held);
                    self.held_bytes = 0;
                    for h in &held {
                        self.decode(h)?;
                    }
                    if self.state != State::Done {
                        self.decode(&p)?;
                    }
                } else {
                    if p.key && recovery == 0 {
                        self.held.clear();
                        self.held_bytes = 0;
                        self.lead = self.sets.nals();
                    }
                    self.hold(p);
                    if self.held_bytes > HELD_LIMIT {
                        // nothing is written before the start is reached, but the wait is over
                        self.demote()?;
                    }
                }
            }
            State::Encode => {
                if copyable && wanted {
                    self.end_segment()?;
                    if self.state != State::Done {
                        self.start_copy(p, idr_id)?;
                    }
                } else {
                    if idr {
                        // A change of the sets is a new start for the decoder.
                        let sets = self.sets.nals();
                        if sets != self.lead {
                            self.end_decoder()?;
                            self.lead = sets;
                        }
                    }
                    if self.state != State::Done {
                        self.decode(&p)?;
                    }
                }
            }
            State::Copy => {
                let first = self.held.first().and_then(|h| h.pts).unwrap_or(pts);
                if idr {
                    self.finish_group()?;
                    if copyable {
                        self.start_copy(p, idr_id)?;
                    } else {
                        self.state = State::Encode;
                        self.lead = self.sets.nals();
                        self.decode(&p)?;
                    }
                } else if self.no_copy.is_some() || hidden {
                    self.hold(p);
                    self.demote()?;
                } else if pts < first {
                    log_warn!(
                        "{} -c:v smart: a picture behind the IDR picture at {:.6} s is shown before it; this group of \
                         pictures is coded anew.",
                        self.label,
                        first as f64 * self.tb.as_f64()
                    );
                    self.hold(p);
                    self.demote()?;
                } else if stored_dts && p.dts.is_some_and(|d| self.window.bound().is_some_and(|b| d >= b)) {
                    // decoded behind the end: so is everything that follows
                    self.finish_group()?;
                    self.state = State::Done;
                } else {
                    self.hold(p);
                    if self.held_bytes > HELD_LIMIT {
                        log_warn!(
                            "{} -c:v smart: the group of pictures at {:.6} s is larger than {} MB; it is coded anew.",
                            self.label,
                            first as f64 * self.tb.as_f64(),
                            HELD_LIMIT >> 20
                        );
                        self.demote()?;
                    }
                }
            }
        }
        if self.state == State::Done {
            self.finish()?;
        }
        Ok(self.state != State::Done)
    }

    /// An IDR picture that is kept and can be copied arrives.
    fn start_copy(&mut self, p: Packet, idr_id: Option<u32>) -> Result<()> {
        if p.pts.is_some_and(|t| self.window.judge(self.us(t), t) == Verdict::After) {
            self.state = State::Done;
            return Ok(());
        }
        self.state = State::Copy;
        self.held_idr = idr_id;
        self.lead = self.sets.nals();
        self.hold(p);
        Ok(())
    }

    /// The stream is over.
    pub fn finish(&mut self) -> Result<()> {
        if self.state == State::Copy {
            self.finish_group()?;
        }
        self.held.clear();
        self.held_bytes = 0;
        // Pictures that are still under way: those behind the end are dropped as they come.
        self.end_segment()?;
        self.state = State::Done;
        Ok(())
    }

    /// One line for the log.
    pub fn summary(&self) -> String {
        self.stats.line(&self.label)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_without_reordering_is_everything_in_front_of_the_end() {
        let pts = [0, 1, 2, 3, 4, 5];
        assert_eq!(copy_prefix(&pts, None), 6);
        assert_eq!(copy_prefix(&pts, Some(6)), 6);
        assert_eq!(copy_prefix(&pts, Some(4)), 4);
        assert_eq!(copy_prefix(&pts, Some(1)), 1);
    }

    #[test]
    fn prefix_stops_where_a_kept_picture_needs_one_that_goes() {
        // I0 P3 B1 B2 P6 B4 B5
        let pts = [0, 3, 1, 2, 6, 4, 5];
        assert_eq!(copy_prefix(&pts, Some(7)), 7);
        // 0..=5 are kept, P6 is not: B4 and B5 are coded anew
        assert_eq!(copy_prefix(&pts, Some(6)), 4);
        assert_eq!(copy_prefix(&pts, Some(5)), 4);
        // 0..=3: exactly the first four packets
        assert_eq!(copy_prefix(&pts, Some(4)), 4);
        // 0..=2: P3 goes, B1 and B2 are coded anew
        assert_eq!(copy_prefix(&pts, Some(3)), 1);
        assert_eq!(copy_prefix(&pts, Some(1)), 1);
    }

    #[test]
    fn prefix_never_leaves_a_hole_in_front_of_what_is_coded_anew() {
        // a pyramid: I0 P8 B4 B2 B1 B3 B6 B5 B7
        let pts = [0, 8, 4, 2, 1, 3, 6, 5, 7];
        for bound in 1..=9 {
            let n = copy_prefix(&pts, Some(bound));
            let copied = &pts[..n];
            assert!(copied.iter().all(|&t| t < bound), "bound {bound}");
            let rest: Vec<i64> = pts[n..].iter().copied().filter(|&t| t < bound).collect();
            let last = copied.iter().copied().max().unwrap();
            assert!(rest.iter().all(|&t| t > last), "bound {bound}: {copied:?} then {rest:?}");
            assert_eq!(copied.len() + rest.len(), bound as usize, "bound {bound}");
        }
        assert_eq!(copy_prefix(&pts, Some(9)), 9);
        assert_eq!(copy_prefix(&pts, Some(8)), 1);
        // a picture that is decoded late and shown early
        assert_eq!(copy_prefix(&[0, 4, 5, 9, 2], Some(6)), 1);
    }

    #[test]
    fn window_counts_the_length_from_the_first_picture_kept() {
        let ms = Rational::new(1, 1000);
        let note = |w: &mut Window, times: &[i64]| times.iter().for_each(|&t| w.note(t * 1000, t));
        let judge = |w: &Window, t: i64| w.judge(t * 1000, t);
        // `-ss` in front of the input: time zero is the position, pictures before it go
        let mut w = Window::new(true, 0, Some(1_000_000), 0, None).in_ticks(ms);
        note(&mut w, &[-80, -40, 13, 53]);
        assert_eq!(judge(&w, -40), Verdict::Before);
        assert_eq!(judge(&w, 13), Verdict::Keep);
        assert_eq!(w.bound(), Some(1013));
        assert_eq!(judge(&w, 1012), Verdict::Keep);
        assert_eq!(judge(&w, 1013), Verdict::After);
        // packets in decoding order: a later one may be shown earlier
        let mut w = Window::new(false, 0, None, 500_000, Some(200_000)).in_ticks(ms);
        note(&mut w, &[0, 480, 600, 520]);
        assert_eq!(judge(&w, 480), Verdict::Before);
        assert_eq!(w.bound(), Some(700));
        // a length is rounded to the clock of the stream
        for (len, bound) in [(120_400, 120), (120_600, 121), (10, 1)] {
            let mut w = Window::new(true, 0, Some(len), 0, None).in_ticks(ms);
            w.note(0, 0);
            assert_eq!(w.bound(), Some(bound));
        }
        // no window at all
        let w = Window::default();
        assert_eq!(judge(&w, -5), Verdict::Keep);
        assert_eq!(w.bound(), None);
    }

    // ---- whole cuts, with this crate's own encoder as the source and its decoder as the judge

    const W: usize = 96;
    const H: usize = 64;

    fn picture(n: usize) -> Frame {
        let mut buf = vec![0u8; W * H * 3 / 2];
        for y in 0..H {
            for x in 0..W {
                let (sx, sy) = (x + 3 * n, y + n);
                let mut v = ((sx * 5 + sy * 3) % 200) as i32 + 20;
                if (sx / 12 + sy / 12) % 2 == 0 {
                    v += 25;
                }
                buf[y * W + x] = v.clamp(0, 255) as u8;
            }
        }
        for i in 0..W * H / 4 {
            buf[W * H + i] = (100 + (i + n) % 50) as u8;
            buf[W * H + W * H / 4 + i] = (140 - (i / 7 + 2 * n) % 40) as u8;
        }
        let mut f = fffmpeg_core::VideoFrame::from_packed_bytes(PixelFormat::Yuv420p, W, H, &buf).unwrap();
        f.pts = Some(n as i64 * 512);
        f.duration = 512;
        f.time_base = Rational::new(1, 12800);
        Frame::Video(f)
    }

    /// 60 pictures, an IDR picture every 12, as packets in decoding order.
    fn stream(opts: &[(&str, &str)]) -> (CodecParameters, Vec<Packet>) {
        let mut params = CodecParameters::video(CodecId::H264, W, H, PixelFormat::Yuv420p);
        params.frame_rate = Rational::new(25, 1);
        let mut cfg = EncoderConfig::new(params, Rational::new(1, 12800));
        cfg.global_header = true;
        for (k, v) in [("g", "12"), ("keyint_min", "12"), ("sc_threshold", "0"), ("crf", "20"), ("preset", "veryfast")]
        {
            cfg.options.set(k, v);
        }
        for (k, v) in opts {
            cfg.options.set(*k, *v);
        }
        let mut enc = fffmpeg_h264enc::make_encoder(&cfg).unwrap();
        let mut packets = Vec::new();
        let drain = |enc: &mut Box<dyn Encoder>, packets: &mut Vec<Packet>| {
            while let Ok(p) = enc.receive_packet() {
                packets.push(p);
            }
        };
        for n in 0..60 {
            enc.send_frame(&picture(n)).unwrap();
            drain(&mut enc, &mut packets);
        }
        enc.flush().unwrap();
        drain(&mut enc, &mut packets);
        assert_eq!(packets.len(), 60);
        (enc.params().clone(), packets)
    }

    fn decode(params: &CodecParameters, packets: &[Packet]) -> Vec<(i64, fffmpeg_core::VideoFrame)> {
        let mut dec = fffmpeg_h264::make_decoder(params, &Options::new()).unwrap();
        let mut out = Vec::new();
        let drain = |dec: &mut Box<dyn Decoder>, out: &mut Vec<(i64, fffmpeg_core::VideoFrame)>| {
            while let Ok(Frame::Video(v)) = dec.receive_frame() {
                out.push((v.pts.unwrap(), v));
            }
        };
        for p in packets {
            match dec.send_packet(p) {
                Ok(()) | Err(Error::Again) => {}
                Err(e) => panic!("{e}"),
            }
            drain(&mut dec, &mut out);
        }
        dec.flush().unwrap();
        drain(&mut dec, &mut out);
        out
    }

    fn psnr(a: &fffmpeg_core::VideoFrame, b: &fffmpeg_core::VideoFrame) -> f64 {
        let mut se = 0u64;
        for y in 0..H {
            for (p, q) in a.planes[0].row(y)[..W].iter().zip(&b.planes[0].row(y)[..W]) {
                se += (*p as i64 - *q as i64).pow(2) as u64;
            }
        }
        if se == 0 {
            return f64::INFINITY;
        }
        10.0 * (255.0f64 * 255.0 * (W * H) as f64 / se as f64).log10()
    }

    /// Cut the pictures `from..to` out of the stream (times as `-ss` / `-to` in front of the
    /// input give them) and check every picture of the result. Returns (copied, coded anew).
    fn cut(
        params: &CodecParameters,
        packets: &[Packet],
        whole: &[(i64, fffmpeg_core::VideoFrame)],
        from: i64,
        to: i64,
    ) -> (u64, u64) {
        let tb = Rational::new(1, 12800);
        // a start between two pictures: 0.3 pictures in front of `from`
        let ss = from * 512 - 154;
        let len_us = rescale((to - from) * 512, tb, Rational::MICROS);
        let window = Window::new(true, 0, Some(len_us), 0, None);
        let mut c = SmartCut::new(params, tb, Options::new(), window, String::from("[test]")).unwrap();
        // the demuxer hands over the packets from the keyframe in front of the position on
        let key = packets.iter().rposition(|p| p.key && p.pts.unwrap() <= ss.max(0)).unwrap_or(0);
        let mut out = Vec::new();
        for p in &packets[key..] {
            let mut p = p.clone();
            p.pts = p.pts.map(|t| t - ss);
            p.dts = p.dts.map(|t| t - ss);
            let more = c.push(p, true).unwrap();
            out.extend(c.take_output());
            if !more {
                break;
            }
        }
        c.finish().unwrap();
        out.extend(c.take_output());
        assert_eq!(out.len() as i64, to - from, "{from}..{to}: packets");
        for pair in out.windows(2) {
            assert!(pair[1].dts.unwrap() > pair[0].dts.unwrap(), "{from}..{to}: decoding times");
        }
        assert!(out.iter().all(|p| p.dts.unwrap() <= p.pts.unwrap()), "{from}..{to}: decoded before shown");
        assert!(out[0].key, "{from}..{to}: the first packet is a keyframe");
        let mut cut_params = params.clone();
        cut_params.extradata = c.extradata().to_vec();
        let got = decode(&cut_params, &out);
        assert_eq!(got.len() as i64, to - from, "{from}..{to}: pictures");
        let mut same = 0;
        for (k, (pts, v)) in got.iter().enumerate() {
            let (want_pts, want) = &whole[from as usize + k];
            assert_eq!(*pts, want_pts - ss, "{from}..{to}: time of picture {k}");
            if v.planes == want.planes {
                same += 1;
            } else {
                let q = psnr(v, want);
                assert!(q > 40.0, "{from}..{to}: picture {k} has {q:.1} dB");
            }
        }
        assert_eq!(same, c.stats.copied, "{from}..{to}: the copied pictures are the source's");
        assert_eq!(c.stats.copied + c.stats.encoded, (to - from) as u64);
        (c.stats.copied, c.stats.encoded)
    }

    #[test]
    fn cuts_of_a_stream_without_b_pictures() {
        let (params, packets) = stream(&[("bf", "0")]);
        let whole = decode(&params, &packets);
        assert_eq!(whole.len(), 60);
        // on IDR pictures: all copied
        assert_eq!(cut(&params, &packets, &whole, 12, 36), (24, 0));
        // one behind an IDR picture, up to the middle of a group: the rest of the first group is coded
        assert_eq!(cut(&params, &packets, &whole, 13, 41), (17, 11));
        // one in front
        assert_eq!(cut(&params, &packets, &whole, 11, 60), (48, 1));
        // inside one group
        assert_eq!(cut(&params, &packets, &whole, 14, 20), (0, 6));
        assert_eq!(cut(&params, &packets, &whole, 0, 5), (5, 0));
        assert_eq!(cut(&params, &packets, &whole, 59, 60), (0, 1));
    }

    #[test]
    fn cuts_of_a_stream_with_b_pictures() {
        for bf in ["2", "3"] {
            let (params, packets) = stream(&[("bf", bf), ("b-pyramid", "normal"), ("b_strategy", "0")]);
            assert!(packets.iter().any(|p| p.pts != p.dts), "the source reorders");
            let whole = decode(&params, &packets);
            assert_eq!(whole.len(), 60);
            assert_eq!(cut(&params, &packets, &whole, 12, 36), (24, 0));
            assert_eq!(cut(&params, &packets, &whole, 11, 60), (48, 1));
            for (from, to) in [(13, 41), (1, 59), (20, 26), (0, 7), (5, 30), (23, 25), (24, 38), (30, 31)] {
                let (copied, coded) = cut(&params, &packets, &whole, from, to);
                // whole groups inside the cut are copied; at the end at most the B pictures in
                // front of a picture that goes are coded
                let groups = (to / 12 - (from + 11) / 12).max(0) * 12;
                assert!(copied as i64 >= groups, "{from}..{to}: {copied} copied, {groups} in whole groups");
                let head = ((from + 11) / 12 * 12).min(to) - from;
                assert!(coded as i64 <= head + 4, "{from}..{to}: {coded} coded anew, {head} in front of the first IDR");
            }
        }
    }
}
