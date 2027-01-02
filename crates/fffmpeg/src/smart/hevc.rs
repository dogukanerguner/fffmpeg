//! `-c:v smart` of an H.265 stream: as [`super::SmartCut`], with what is different there.
//!
//! * A group of pictures begins with an IRAP picture (IDR, CRA or BLA). Leading pictures, which
//!   are decoded behind it and shown in front of it, belong to its group. Those of a CRA picture
//!   (RASL) may be predicted from the group in front as well: that is an open group. They can be
//!   copied only where that group was copied to its end, otherwise they are coded anew like the
//!   pictures in front of the cut point, and the CRA picture starts the copy.
//! * A CRA picture behind pictures that were coded anew becomes a BLA picture, which is the same
//!   but for the type of its NAL units: it says that what is in front of it is from elsewhere
//!   (ITU-T H.265, 7.4.2.2 and C.5.2.2). That byte is all that changes.
//! * The new pictures have a VPS, an SPS and a PPS of their own, with numbers the source does not
//!   use. They say what the source's say about the picture buffer, the level and the colours, so
//!   decoders do not start over between the two.
//! * Messages that describe the stream (mastering display, content light level, ...) are repeated
//!   in front of every part that is coded anew, and what belongs to single pictures (closed
//!   captions, HDR10+, the metadata of Dolby Vision) goes with the new pictures as well.
//!
//! Groups are looked at when they are complete.
use super::range::RangeFilter;
use super::{copy_prefix, Stats, Verdict, Window};
use crate::log_warn;
use fffmpeg_core::h26x::{
    annexb_nals, annexb_to_length_prefixed, hevc_sets, is_annexb, length_prefixed_nals, unescape_rbsp,
};
use fffmpeg_core::rational::rescale;
use fffmpeg_core::traits::{Decoder, Encoder, EncoderConfig};
use fffmpeg_core::{CodecId, CodecParameters, Error, Frame, Options, Packet, PixelFormat, Rational, Result};
use fffmpeg_hevc::ps::Sps;
use fffmpeg_hevc::sets::{kind, layer, messages, pps_of_slice, Renumber, Room, Sets, PPS, SEI, SPS};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// The constant rate factor of the pictures that are coded anew, unless `-crf` says otherwise.
pub const DEFAULT_CRF: &str = "15";
/// Their preset. `faster` takes 20 % more time and up to twice as much for 0.5 dB and 6 % more bytes,
/// which a lower `-crf` gives as well.
pub const DEFAULT_PRESET: &str = "superfast";

const RASL_N: u8 = 8;
const RASL_R: u8 = 9;
const BLA_N_LP: u8 = 18;
const CRA: u8 = 21;
const AUD: u8 = 35;
/// Unspecified types that Dolby Vision uses: the metadata of a picture, and its second layer.
const DV_META: u8 = 62;
const DV_LAYER: u8 = 63;

/// Messages that hold until the next ones, not for one picture: film grain, frame packing, display
/// orientation, mastering display, tone mapping, content light level, preferred transfer, ambient
/// light, colour volume, projections of 360 degrees.
const LASTING: &[u32] = &[19, 45, 47, 137, 142, 144, 147, 148, 149, 150, 151, 153, 154, 155, 156];
/// Data registered by ITU-T T.35: closed captions, HDR10+.
const REGISTERED: u32 = 4;

/// What there is to know about a packet.
#[derive(Clone, Debug, Default)]
struct Info {
    /// Type of the slices.
    vcl: Option<u8>,
    /// The sequence ends behind it.
    ends: bool,
    /// Messages for the whole stream.
    lasting: Vec<Vec<u8>>,
    /// NAL units in front of and behind the slices that belong to the picture, however it is coded.
    beside: [Vec<Vec<u8>>; 2],
}

impl Info {
    fn irap(&self) -> bool {
        matches!(self.vcl, Some(16..=23))
    }
    fn leading(&self) -> bool {
        matches!(self.vcl, Some(6..=9))
    }
    fn needs_front(&self) -> bool {
        matches!(self.vcl, Some(RASL_N | RASL_R))
    }
}

struct Member {
    p: Packet,
    info: Info,
    pts: i64,
}

/// An IRAP picture and what follows up to the next one, in decoding order.
struct Group {
    /// Number in the stream of the first packet in `of`.
    first: u64,
    of: Vec<Member>,
    /// The source's sets as they are at its beginning.
    sets: Sets,
    /// Its pictures in front of `first` are gone: it was too large to be kept.
    cut_off: bool,
    /// Decoding time of a leading picture that nobody can decode, which went.
    gone: Option<i64>,
    /// Why it cannot be copied.
    no_copy: bool,
}

/// Where a cut goes in a stream that is joined from several.
#[derive(Default)]
pub struct Place {
    /// Numbers of the new pictures' VPS, SPS and PPS.
    pub own_ids: [u8; 3],
    /// New numbers for the sets of the source.
    pub renumber: Option<Renumber>,
    /// What all sets of the joined stream say about the picture buffer.
    pub room: Option<Room>,
}

pub struct HevcCut {
    params: CodecParameters,
    tb: Rational,
    nal_len: usize,
    start_codes: bool,
    /// The source's sets as they are behind the last packet, and as its record gives them.
    sets: Sets,
    base: Sets,
    /// The same as a decoder of the output knows them.
    told: Sets,
    own_ids: [u8; 3],
    own_sets: Vec<Vec<u8>>,
    extradata: Vec<u8>,
    own_extradata: Vec<u8>,
    options: Options,
    window: Window,
    /// Why nothing is copied (any more).
    no_copy: Option<String>,
    /// The group that is being read, and the one in front of it.
    now: Option<Group>,
    before: Option<Group>,
    now_bytes: usize,
    count: u64,
    /// The output has every picture of `before`, as the source has them.
    whole: bool,
    done: bool,
    ended: bool,
    dec: Option<Box<dyn Decoder>>,
    /// The number of the packet that the decoder has to have next.
    dec_next: u64,
    enc: Option<Box<dyn Encoder>>,
    /// Times of the pictures that the decoder still has to give for coding anew.
    wanted: BTreeSet<i64>,
    /// Durations, and what goes with the new pictures, by presentation time.
    durations: BTreeMap<i64, i64>,
    beside: BTreeMap<i64, [Vec<Vec<u8>>; 2]>,
    /// The last messages for the whole stream, and those of the record.
    lasting: Vec<Vec<u8>>,
    recorded: Vec<Vec<u8>>,
    fed: VecDeque<i64>,
    under_way: BTreeSet<i64>,
    /// How long pictures are decoded before they are shown.
    delay: Option<i64>,
    last_dts: Option<i64>,
    last_pts_out: Option<i64>,
    last_own: bool,
    errors: u64,
    lost: u64,
    told_dv: bool,
    renumber: Option<Renumber>,
    filter: Option<RangeFilter>,
    joined: bool,
    out: Vec<Packet>,
    pub stats: Stats,
    label: String,
}

pub fn pix_fmt_of(s: &Sps) -> PixelFormat {
    use PixelFormat::*;
    let by_depth = match s.chroma_format_idc {
        0 => [Gray8, Gray10le, Gray12le],
        1 => [Yuv420p, Yuv420p10le, Yuv420p12le],
        2 => [Yuv422p, Yuv422p10le, Yuv422p12le],
        _ if s.is_rgb() => [Gbrp, Gbrp10le, Gbrp12le],
        _ => [Yuv444p, Yuv444p10le, Yuv444p12le],
    };
    by_depth[match s.bit_depth_luma.max(if s.chroma_format_idc == 0 { 0 } else { s.bit_depth_chroma }) {
        8 => 0,
        9 | 10 => 1,
        _ => 2,
    }]
}

/// The record of a stream in the MP4 form (`hvcC`): its first 22 bytes, and the arrays.
#[derive(Clone)]
pub struct Record {
    pub head: Vec<u8>,
    /// The byte with the type, and the NAL units.
    pub arrays: Vec<(u8, Vec<Vec<u8>>)>,
}

impl Record {
    pub fn parse(extradata: &[u8]) -> Option<Record> {
        if extradata.len() < 23 || extradata[0] != 1 {
            return None;
        }
        hevc_sets(extradata)?;
        let mut arrays = Vec::new();
        let mut at = 23;
        let word = |i: usize| u16::from_be_bytes([extradata[i], extradata[i + 1]]) as usize;
        for _ in 0..extradata[22] {
            let (head, n) = (extradata[at], word(at + 1));
            at += 3;
            let mut nals = Vec::new();
            for _ in 0..n {
                let len = word(at);
                nals.push(extradata[at + 2..at + 2 + len].to_vec());
                at += 2 + len;
            }
            arrays.push((head, nals));
        }
        Some(Record { head: extradata[..22].to_vec(), arrays })
    }

    pub fn of(params: &CodecParameters) -> Option<Record> {
        if is_annexb(&params.extradata) {
            return Record::from_annexb(&params.extradata);
        }
        Record::parse(&params.extradata)
    }

    fn from_annexb(data: &[u8]) -> Option<Record> {
        let mut r = Record { head: vec![1], arrays: Vec::new() };
        let nals = annexb_nals(data);
        for what in [32, SPS, PPS, SEI] {
            for nal in nals.iter().filter(|n| kind(n) == what && layer(n) == 0) {
                if !r.nals(what).any(|n| n == nal) {
                    r.add(nal.to_vec());
                }
            }
        }
        let sps = unescape_rbsp(r.nals(SPS).next()?.get(2..)?);
        let s = Sps::parse(&sps).ok()?;
        // profile, tier and level; no smallest segmentation, unknown parallelism
        r.head.extend_from_slice(sps.get(1..13)?);
        r.head.extend_from_slice(&[0xf0, 0, 0xfc, 0xfc | s.chroma_format_idc]);
        r.head.extend_from_slice(&[0xf8 | (s.bit_depth_luma - 8), 0xf8 | (s.bit_depth_chroma - 8), 0, 0]);
        r.head.push(((sps[0] >> 1 & 7) + 1) << 3 | (sps[0] & 1) << 2 | 3);
        Some(r)
    }

    /// NAL units of a type.
    pub fn nals(&self, kind: u8) -> impl Iterator<Item = &Vec<u8>> {
        self.arrays.iter().filter(move |a| a.0 & 63 == kind).flat_map(|a| &a.1)
    }

    pub fn add(&mut self, nal: Vec<u8>) {
        let kind = kind(&nal);
        match self.arrays.iter_mut().find(|a| a.0 & 63 == kind) {
            Some(a) => a.1.push(nal),
            None => self.arrays.push((0x80 | kind, vec![nal])),
        }
    }

    pub fn write(&self) -> Vec<u8> {
        let mut out = self.head.clone();
        out[21] |= 3;
        out.push(self.arrays.len() as u8);
        for (head, nals) in &self.arrays {
            out.push(*head);
            out.extend_from_slice(&(nals.len() as u16).to_be_bytes());
            for n in nals {
                out.extend_from_slice(&(n.len() as u16).to_be_bytes());
                out.extend_from_slice(n);
            }
        }
        out
    }

    /// The sets, or why they cannot be used.
    pub fn sets(&self) -> std::result::Result<Sets, String> {
        let mut sets = Sets::default();
        for kind in [32, SPS, PPS] {
            if self.nals(kind).next().is_none() {
                return Err(String::from("it does not say its parameter sets in front of the stream"));
            }
            for nal in self.nals(kind) {
                sets.add(nal).map_err(|e| format!("a parameter set cannot be read ({e})"))?;
            }
        }
        if let Some(what) = sets.all_sps().find_map(|s| s.unsupported()) {
            return Err(format!("it is H.265 with {what}"));
        }
        if sets.all_sps().any(|s| s.field_seq) {
            return Err(String::from("its pictures are fields (interlaced)"));
        }
        Ok(sets)
    }
}

fn push_nal(out: &mut Vec<u8>, nal: &[u8]) {
    out.extend_from_slice(&(nal.len() as u32).to_be_bytes());
    out.extend_from_slice(nal);
}

/// NAL units in front of a picture, behind its access unit delimiter if it has one.
fn put_front<'a>(data: &mut Vec<u8>, nals: impl IntoIterator<Item = &'a Vec<u8>>) {
    let at = match length_prefixed_nals(data, 4) {
        Ok(n) => n.first().filter(|n| kind(n) == AUD).map_or(0, |n| 4 + n.len()),
        Err(_) => return,
    };
    let mut front = Vec::new();
    nals.into_iter().for_each(|n| push_nal(&mut front, n));
    data.splice(at..at, front);
}

fn has_nal(data: &[u8], what: u8) -> bool {
    length_prefixed_nals(data, 4).is_ok_and(|n| n.iter().any(|n| kind(n) == what))
}

/// The IRAP picture is the first one of its encoder behind those of another: nothing of theirs is
/// dropped for it, and it does not go on from them.
fn cut_loose(data: &mut [u8]) {
    let mut at = 0;
    while at + 4 <= data.len() {
        let len = u32::from_be_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]) as usize;
        let Some(nal) = data.get_mut(at + 4..at + 4 + len) else { return };
        at += 4 + len;
        if nal.len() < 3 || !(16..=23).contains(&kind(nal)) {
            continue;
        }
        if kind(nal) == CRA {
            nal[0] = nal[0] & 0x81 | BLA_N_LP << 1;
        }
        // (`no_output_of_prior_pics_flag`, the second bit behind the two bytes of the header)
        nal[2] &= !0x40;
    }
}

impl HevcCut {
    pub fn new(
        params: &CodecParameters,
        tb: Rational,
        options: Options,
        window: Window,
        label: String,
    ) -> Result<HevcCut> {
        HevcCut::new_at(params, tb, options, window, label, None)
    }

    /// The same as a part of a stream that others are part of.
    pub fn new_at(
        params: &CodecParameters,
        tb: Rational,
        mut options: Options,
        window: Window,
        label: String,
        place: Option<Place>,
    ) -> Result<HevcCut> {
        let refuse = |why: String| {
            Error::arg(format!("{label} -c:v smart cannot cut this stream: {why}. Use an encoder or -c:v copy."))
        };
        let start_codes = is_annexb(&params.extradata);
        let none = || refuse(String::from("it does not say its parameter sets in front of the stream"));
        let source = Record::of(params).ok_or_else(none)?;
        let nal_len = if start_codes { 4 } else { (source.head[21] & 3) as usize + 1 };
        let sets = source.sets().map_err(refuse)?;
        let mut params = params.clone();
        params.extradata = source.write();

        let joined = place.is_some();
        let Place { own_ids: given, renumber, room } = place.unwrap_or_default();
        let own_ids = match sets.free() {
            _ if joined => given,
            Some(ids) => ids,
            None => return Err(refuse(String::from("it uses every number there is for parameter sets"))),
        };
        // ---- the encoder of the new pictures: what its stream has to say is taken from the source
        if !options.contains("crf") && !options.contains("qp") && !options.contains("b") {
            options.set("crf", DEFAULT_CRF);
        }
        if !options.contains("preset") {
            options.set("preset", DEFAULT_PRESET);
        }
        let room = room.or_else(|| sets.room()).ok_or_else(none)?;
        // Nothing may wait longer for its turn than in the source.
        let wanted = options.get("bf").and_then(|v| v.parse::<i32>().ok()).unwrap_or(0) > 0;
        let bf = if wanted { (1 << room.reorder.min(3)) - 1 } else { 0 };
        options.set("bf", bf.to_string());
        if !options.contains("refs") {
            let others = if wanted { room.reorder.max(1) } else { 1 };
            options.set("refs", room.pictures.saturating_sub(others).clamp(1, 3).to_string());
        }
        options.set("g", "1000000");
        // (the pictures are to be like those of the source, not better; and Apple's hardware takes no stream
        // whose sets differ in the size of the coding tree blocks)
        let more = options.get("x265-params").map_or(String::new(), |p| format!(":{p}"));
        let ctu = sets.all_sps().next().map_or(64, |s| 1 << s.log2_ctb);
        options.set("x265-params", format!("mcstf=0:ctu={ctu}{more}"));
        for (name, id) in ["vps-id", "sps-id", "pps-id"].into_iter().zip(own_ids) {
            options.set(name, id.to_string());
        }
        options.set("buffer-room", format!("{}:{}", room.pictures, room.reorder));
        // Apple's decoders want the sets of a stream to say the same here, to the last flag.
        let layers = (source.head[21] >> 3 & 7).max(1);
        options.set("temporal-room", format!("{layers}:{}", source.head[21] >> 2 & 1));
        let ptl = room.profile;
        options.set("profile-tier-level", ptl.iter().map(u8::to_string).collect::<Vec<_>>().join(":"));
        // (`general_intra_constraint_flag` of the range extensions)
        if ptl[0] & 31 >= 4 && ptl[6] & 0x20 != 0 {
            options.set("g", "1");
        }
        let first = sets.all_sps().next().ok_or_else(none)?;
        let signal = match (first.full_range, first.colour) {
            (None, _) => String::from("0"),
            (Some(r), None) => format!("{}:{}", first.video_format, r as u8),
            (Some(r), Some((a, b, c))) => format!("{}:{}:{a}:{b}:{c}", first.video_format, r as u8),
        };
        options.set("vui-signal", signal);
        if let Some(at) = first.chroma_loc {
            options.set("vui-chroma-loc", at.to_string());
        }
        let lasting: Vec<Vec<u8>> =
            source.nals(SEI).filter_map(|n| messages(n, &|k, _| LASTING.contains(&k))).collect();
        let mut cut = HevcCut {
            params,
            tb,
            nal_len,
            start_codes,
            base: sets.clone(),
            told: sets.clone(),
            sets,
            own_ids,
            own_sets: Vec::new(),
            extradata: Vec::new(),
            own_extradata: Vec::new(),
            options,
            window: window.in_ticks(tb),
            no_copy: None,
            now: None,
            before: None,
            now_bytes: 0,
            count: 0,
            whole: false,
            done: false,
            ended: false,
            dec: None,
            dec_next: 0,
            enc: None,
            wanted: BTreeSet::new(),
            durations: BTreeMap::new(),
            beside: BTreeMap::new(),
            recorded: lasting.clone(),
            lasting,
            fed: VecDeque::new(),
            under_way: BTreeSet::new(),
            delay: None,
            last_dts: None,
            last_pts_out: None,
            last_own: false,
            errors: 0,
            lost: 0,
            told_dv: false,
            renumber,
            filter: None,
            joined,
            out: Vec::new(),
            stats: Stats::default(),
            label,
        };
        // (Apple's decoders want it to be the same in all sets)
        if first.crop[0] + first.crop[1] <= 64 && first.crop[2] + first.crop[3] <= 64 {
            cut.options.set("coded-size", format!("{}:{}", first.width, first.height));
        }
        let size = (first.width - first.crop[0] - first.crop[1], first.height - first.crop[2] - first.crop[3]);
        let probe = cut.make_encoder(pix_fmt_of(&first), size.0, size.1).map_err(|e| {
            Error::arg(format!(
                "{} -c:v smart: libfffh265 cannot code pictures like those of the stream ({e})",
                cut.label
            ))
        })?;
        cut.own_extradata = probe.params().extradata.clone();
        let (_, own) = hevc_sets(&cut.own_extradata).ok_or_else(|| Error::invalid("libfffh265 has no record"))?;
        let mut all = source;
        own.iter().for_each(|n| all.add(n.clone()));
        cut.own_sets = own;
        cut.extradata = all.write();
        Ok(cut)
    }

    /// Pictures that `filter` changes are filtered and coded anew.
    pub fn set_filter(&mut self, filter: Option<RangeFilter>) {
        self.filter = filter;
    }
    pub fn take_filter(&mut self) -> Option<RangeFilter> {
        self.filter.take()
    }
    /// The record of the new pictures alone.
    pub fn own_extradata(&self) -> &[u8] {
        &self.own_extradata
    }
    /// How long pictures are decoded before they are shown.
    pub fn delay(&self) -> i64 {
        self.delay.unwrap_or(0)
    }
    /// The configuration record of the output stream.
    pub fn extradata(&self) -> &[u8] {
        &self.extradata
    }
    pub fn take_output(&mut self) -> Vec<Packet> {
        std::mem::take(&mut self.out)
    }

    fn make_encoder(&self, fmt: PixelFormat, width: usize, height: usize) -> Result<Box<dyn Encoder>> {
        let mut p = CodecParameters::video(CodecId::Hevc, width, height, fmt);
        p.frame_rate = self.params.frame_rate;
        // (what the stream says, which the container may override for all of it)
        let sar = self.base.all_sps().next().map_or((0, 1), |s| s.sar);
        p.sar = Rational::new(sar.0 as _, sar.1.max(1) as _);
        p.color = self.params.color;
        let mut cfg = EncoderConfig::new(p, self.tb);
        cfg.options = self.options.clone();
        cfg.global_header = true;
        fffmpeg_hevcenc::make_encoder(&cfg)
    }

    fn us(&self, t: i64) -> i64 {
        rescale(t, self.tb, Rational::MICROS)
    }

    fn at(&self, t: i64) -> f64 {
        t as f64 * self.tb.as_f64()
    }

    fn forbid(&mut self, why: &str) {
        if self.no_copy.is_none() {
            log_warn!("{} -c:v smart: pictures are coded anew from here on: {why}.", self.label);
            self.no_copy = Some(why.to_string());
        }
    }

    /// Looks at a packet of the source, and takes note of the parameter sets it brings.
    fn inspect(&mut self, data: &[u8]) -> Result<Info> {
        let mut info = Info::default();
        let Ok(nals) = length_prefixed_nals(data, 4) else {
            self.forbid("a packet is not a sequence of NAL units");
            return Ok(info);
        };
        let label = self.label.clone();
        let refuse = |what: &str| {
            Error::unsupported(format!(
                "{label} -c:v smart: the stream has {what}, and the pictures at the cut points could only be coded anew \
                 without it. Use -c:v copy, which cuts at keyframes."
            ))
        };
        for nal in nals {
            if nal.len() < 3 {
                continue;
            }
            match kind(nal) {
                DV_LAYER => return Err(refuse("the second layer of Dolby Vision")),
                k if layer(nal) != 0 && k < 48 => return Err(refuse("further layers (views, sizes or transparency)")),
                k @ 0..=31 => {
                    info.vcl.get_or_insert(k);
                    if pps_of_slice(nal).is_none_or(|n| !self.sets.has(PPS, n)) {
                        self.forbid("a slice names a parameter set that is not known");
                    }
                }
                k @ 32..=34 => match self.sets.add(nal) {
                    Ok(false) => {}
                    Ok(true) if self.renumber.is_some() => {
                        self.forbid("the stream brings another parameter set on the way, and it is joined with others")
                    }
                    Ok(true) => {
                        if self.sets.has(k, self.own_ids[(k - 32) as usize]) {
                            self.forbid("the stream brings a parameter set with the number of the new pictures' set");
                        }
                    }
                    Err(_) => self.forbid("a parameter set in the stream cannot be read"),
                },
                36 | 37 => info.ends = true,
                SEI => {
                    info.lasting.extend(messages(nal, &|k, _| LASTING.contains(&k)));
                    info.beside[0].extend(messages(nal, &|k, _| k == REGISTERED));
                }
                DV_META => {
                    info.beside[1].push(nal.to_vec());
                    if !self.told_dv {
                        self.told_dv = true;
                        log_warn!(
                            "{} -c:v smart: the stream has Dolby Vision metadata. New pictures keep that of the \
                             pictures they are made from.",
                            self.label
                        );
                    }
                }
                _ => {}
            }
        }
        Ok(info)
    }

    // ---- reading

    /// The next packet of the stream, in decoding order. False: nothing more is needed.
    pub fn push(&mut self, mut p: Packet, stored_dts: bool) -> Result<bool> {
        if self.done {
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
        } else if self.nal_len != 4 {
            let mut data = Vec::with_capacity(p.data.len() + 64);
            length_prefixed_nals(&p.data, self.nal_len)?.into_iter().for_each(|n| push_nal(&mut data, n));
            p.data = data;
        }
        let Some(pts) = p.pts else {
            return Err(Error::invalid(format!("{} -c:v smart: a packet has no timestamp", self.label)));
        };
        let info = self.inspect(&p.data)?;
        let fresh = self.now.is_none() || self.ended;
        if info.irap() {
            self.finish_group()?;
            if self.done {
                self.finish()?;
                return Ok(false);
            }
            if !info.lasting.is_empty() {
                self.lasting = info.lasting.clone();
            }
            let bla = matches!(info.vcl, Some(16..=18));
            self.now = Some(Group {
                first: self.count,
                of: Vec::new(),
                sets: self.sets.clone(),
                cut_off: false,
                // (until a leading picture that refers to what is not there has come)
                gone: (fresh || bla).then_some(i64::MIN),
                no_copy: false,
            });
            self.now_bytes = 0;
            self.ended = false;
        }
        self.ended |= info.ends;
        let Some(now) = &mut self.now else { return Ok(true) };
        if let (true, Some(gone)) = (info.needs_front(), &mut now.gone) {
            // No decoder shows it.
            *gone = p.dts.unwrap_or(i64::MIN).max(*gone);
            if let (Some(x), true) = (now.of.first_mut(), *gone != i64::MIN) {
                x.p.dts = x.p.dts.map(|d| d.max(*gone).min(x.pts));
            }
            return Ok(true);
        }
        if let Some(x) = now.of.first() {
            // (leading pictures come first, and only they are shown in front)
            now.no_copy |= info.leading() != (pts < x.pts)
                || info.leading() && now.of.len() > 1 && !now.of.last().is_some_and(|m| m.info.leading());
        }
        now.no_copy |= info.vcl.is_none();
        if !p.discard && info.vcl.is_some() {
            self.window.note(rescale(pts, self.tb, Rational::MICROS), pts);
        }
        let dts = p.dts;
        self.now_bytes += p.size();
        now.of.push(Member { p, info, pts });
        self.count += 1;
        if now.cut_off || self.now_bytes > super::HELD_LIMIT {
            self.overflow()?;
        }
        if stored_dts && dts.is_some_and(|d| self.window.bound().is_some_and(|b| d >= b)) {
            // decoded behind the end: so is everything that follows
            self.finish()?;
        }
        Ok(!self.done)
    }

    /// The group is too large to be kept: it is coded anew as it comes.
    fn overflow(&mut self) -> Result<()> {
        let Some(mut g) = self.now.take() else { return Ok(()) };
        if !g.cut_off {
            log_warn!(
                "{} -c:v smart: the group of pictures at {:.6} s is larger than {} MB; it is coded anew.",
                self.label,
                self.at(g.of[0].pts),
                super::HELD_LIMIT >> 20
            );
        }
        g.cut_off = true;
        let all = self.kept(&g, 0..g.of.len());
        self.code(&g, all, true)?;
        self.before = None;
        self.whole = false;
        (g.first, self.now_bytes) = (self.count, 0);
        g.of.clear();
        self.now = Some(g);
        Ok(())
    }

    // ---- a complete group

    /// The times of those of the packets whose pictures are kept.
    fn kept(&self, g: &Group, range: std::ops::Range<usize>) -> Vec<i64> {
        let of = g.of[range].iter().filter(|m| self.keeps(m));
        of.map(|m| m.pts).collect()
    }

    fn keeps(&self, m: &Member) -> bool {
        !m.p.discard && m.info.vcl.is_some() && self.window.judge(self.us(m.pts), m.pts) == Verdict::Keep
    }

    fn finish_group(&mut self) -> Result<()> {
        let Some(g) = self.now.take() else { return Ok(()) };
        if !g.cut_off {
            self.group(&g)?;
        }
        self.before = Some(g);
        Ok(())
    }

    /// Copies what can be copied of a group, and codes the rest of what is kept.
    fn group(&mut self, g: &Group) -> Result<()> {
        let Some(x) = g.of.first() else { return Ok(()) };
        if let (Some(dts), Some(first)) = (x.p.dts, g.of.iter().map(|m| m.pts).min()) {
            // (the IRAP picture is decoded in the turn of the first of its group that is shown)
            self.delay = Some((first - dts).max(0));
        }
        let n = g.of.len();
        let leads = g.of[1..].iter().take_while(|m| m.info.leading()).count();
        let changed = |cut: &HevcCut, m: &Member| cut.filter.as_ref().is_some_and(|f| f.changes(m.pts));
        let whole = std::mem::replace(&mut self.whole, false);
        if g.no_copy || self.no_copy.is_some() || !self.keeps(x) || changed(self, x) {
            let all = self.kept(g, 0..n);
            if !all.is_empty() {
                self.code(g, all, false)?;
            }
            self.done = self.window.judge(self.us(x.pts), x.pts) == Verdict::After;
            return Ok(());
        }
        // ---- the leading pictures
        let front = &g.of[1..1 + leads];
        // (a file does not begin with them: in MP4 its time line would begin behind them)
        let behind = self.last_dts.is_some() || self.enc.is_some();
        let with_leads = front.iter().all(|m| self.keeps(m) && !changed(self, m))
            && (front.is_empty() || whole || behind && !front.iter().any(|m| m.info.needs_front()));
        if !with_leads {
            let some = self.kept(g, 1..1 + leads);
            if !some.is_empty() {
                self.code(g, some, false)?;
            }
        }
        self.end_segment()?;
        // ---- the others: a picture that changes ends the copy like the end of the cut does
        let members: Vec<usize> = std::iter::once(0).chain(1 + leads..n).collect();
        let pts: Vec<i64> = members.iter().map(|&i| g.of[i].pts).collect();
        let first_change = g.of.iter().skip(1 + leads).filter(|m| changed(self, m)).map(|m| m.pts).min();
        let hidden = g.of.iter().skip(1 + leads).filter(|m| m.p.discard).map(|m| m.pts).min();
        let bound = [self.window.bound(), first_change, hidden].into_iter().flatten().min();
        let copied = copy_prefix(&pts, bound);
        for (k, &i) in members.iter().enumerate().take(copied) {
            let mut p = g.of[i].p.clone();
            if k == 0 && !with_leads {
                // its turn is that of the last picture that is not copied
                let turn = front.iter().filter_map(|m| m.p.dts).max();
                p.dts = p.dts.map(|d| turn.map_or(d, |t| t.max(d)).min(p.pts.unwrap_or(d)));
            }
            self.copy(p, (k == 0).then_some(&g.sets), k == 0 && !whole)?;
            if k == 0 && with_leads {
                for m in front {
                    self.copy(m.p.clone(), None, false)?;
                }
            }
        }
        self.whole = copied == members.len();
        if !self.whole {
            let rest: Vec<i64> =
                members[copied..].iter().filter(|&&i| self.keeps(&g.of[i])).map(|&i| pts_of(g, i)).collect();
            if !rest.is_empty() {
                self.code(g, rest, false)?;
            }
        }
        Ok(())
    }

    // ---- writing

    /// When the new picture shown at `pts`, the next to come out of the encoder, is decoded.
    fn decoding_time(&mut self, pts: i64) -> i64 {
        let at = self.fed.pop_front().unwrap_or(pts) - self.delay.unwrap_or(0);
        self.under_way.remove(&pts);
        match self.under_way.first() {
            Some(&next) if next < pts => at.min(next - 2),
            _ => at.min(pts),
        }
    }

    fn emit(&mut self, mut p: Packet) -> Result<()> {
        let pts = p.pts.unwrap_or(0);
        if let (Some(d), Some(last)) = (p.dts, self.last_dts) {
            p.dts = Some(d.max(last + 1));
        }
        if p.dts.is_some_and(|d| d > pts) {
            return Err(Error::invalid(format!(
                "{} -c:v smart: the decoding times of the stream leave no room for the pictures that are coded anew \
                 (at {:.6} s)",
                self.label,
                self.at(pts)
            )));
        }
        self.last_dts = p.dts.or(self.last_dts);
        self.last_pts_out = Some(self.last_pts_out.map_or(pts, |l| l.max(pts)));
        self.out.push(p);
        Ok(())
    }

    /// A packet of the source. `start`: the source's sets, if it begins a group. `seam`: what is in front of
    /// it in the output is not what is in front of it in the source.
    fn copy(&mut self, mut p: Packet, start: Option<&Sets>, seam: bool) -> Result<()> {
        if let Some(sets) = start {
            let first = self.last_dts.is_none() && self.out.is_empty();
            if seam && (!first || self.joined) {
                cut_loose(&mut p.data);
            }
            // (at the very front, muxers of streams with start codes add the sets themselves, but in
            // front of an access unit delimiter they would belong to nothing)
            let front = first && (self.joined || has_nal(&p.data, AUD));
            if first && self.joined && !self.recorded.is_empty() && !has_nal(&p.data, SEI) {
                // (the record of the joined stream does not have them)
                put_front(&mut p.data, &self.recorded);
            }
            if (self.last_own || self.told != *sets || front) && !has_nal(&p.data, SPS) {
                put_front(&mut p.data, sets.nals());
            }
            self.told = sets.clone();
            self.last_own = false;
        } else if has_nal(&p.data, PPS) {
            for nal in length_prefixed_nals(&p.data, 4)?.iter().filter(|n| (32..=34).contains(&kind(n))) {
                let _ = self.told.add(nal);
            }
        }
        if let Some(map) = &mut self.renumber {
            let mut data = Vec::with_capacity(p.data.len() + 64);
            for nal in length_prefixed_nals(&p.data, 4)? {
                if let Some(n) = map.nal(nal)? {
                    push_nal(&mut data, &n);
                }
            }
            p.data = data;
        }
        self.stats.copied += 1;
        self.stats.copied_bytes += p.size() as u64;
        self.emit(p)
    }

    // ---- coding anew

    /// Codes the pictures shown at `some`, which are in the group or still to come from the decoder.
    /// `all`: the decoder gets every packet, for others follow that are not here yet.
    fn code(&mut self, g: &Group, some: Vec<i64>, all: bool) -> Result<()> {
        if let (Some(last), Some(next)) = (self.last_pts_out, some.iter().min()) {
            if *next < last && self.enc.is_none() {
                return Err(Error::invalid(format!(
                    "{} -c:v smart: the picture at {:.6} s would have to be coded behind one that is shown later. \
                     Use an encoder.",
                    self.label,
                    self.at(*next)
                )));
            }
        }
        let x = g.of.first().map_or(0, |m| m.pts);
        let open = g.of.iter().any(|m| m.info.needs_front() && some.contains(&m.pts));
        let until = match all {
            true => g.of.len(),
            false => g.of.iter().rposition(|m| some.contains(&m.pts)).map_or(0, |i| i + 1),
        };
        self.wanted.extend(&some);
        let before = self.before.take().filter(|b| b.first + b.of.len() as u64 == g.first);
        // Go on with the decoder, or start one where it has all it needs.
        let oldest = before.as_ref().map_or(g.first, |b| b.first);
        if self.dec.is_none() || self.dec_next < oldest {
            let from = before.as_ref().filter(|_| open && some.iter().any(|t| *t < x)).unwrap_or(g);
            if let Some(mut d) = self.dec.take() {
                d.flush()?;
                self.dec = Some(d);
                self.drain_decoder()?;
            }
            self.dec = Some(fffmpeg_hevc::make_decoder(&self.params, &Options::new())?);
            self.dec_next = from.first;
            if from.sets != self.base {
                // changed on the way, by a packet this decoder has not seen
                if let Some(m) = from.of.first() {
                    let mut p = m.p.clone();
                    put_front(&mut p.data, from.sets.nals());
                    self.decode(m, &p)?;
                }
            }
        }
        let packets = before.iter().flat_map(|b| (b.first..).zip(&b.of)).chain((g.first..).zip(&g.of).take(until));
        for (n, m) in packets {
            if n == self.dec_next {
                self.decode(m, &m.p)?;
            }
        }
        self.before = before;
        Ok(())
    }

    fn decode(&mut self, m: &Member, p: &Packet) -> Result<()> {
        self.dec_next += 1;
        if self.wanted.contains(&m.pts) {
            self.durations.insert(m.pts, p.duration);
            if m.info.beside.iter().any(|b| !b.is_empty()) {
                self.beside.insert(m.pts, m.info.beside.clone());
            }
        }
        if let Some(dec) = self.dec.as_mut() {
            match dec.send_packet(p) {
                Ok(()) | Err(Error::Again) => {}
                Err(e) => self.damage(e)?,
            }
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
        let Some(pts) = v.pts.filter(|t| self.wanted.remove(t)) else { return Ok(()) };
        v.time_base = self.tb;
        if let Some(f) = self.filter.as_mut().filter(|f| f.changes(pts)) {
            v = f.apply(v, self.params.frame_rate)?;
        }
        if self.enc.is_none() {
            let enc = self.make_encoder(v.format, v.width, v.height)?;
            if enc.params().extradata != self.own_extradata {
                return Err(Error::invalid(format!(
                    "{} -c:v smart: the pictures at {:.6} s are not what the stream said it holds ({}x{} {})",
                    self.label,
                    self.at(pts),
                    v.width,
                    v.height,
                    v.format.name()
                )));
            }
            self.enc = Some(enc);
            self.stats.segments += 1;
        }
        v.key = false;
        self.fed.push_back(pts);
        self.under_way.insert(pts);
        if let Some(enc) = self.enc.as_mut() {
            enc.send_frame_owned(Frame::Video(v))?;
        }
        self.drain_encoder()
    }

    fn drain_encoder(&mut self) -> Result<()> {
        loop {
            let Some(enc) = self.enc.as_mut() else { return Ok(()) };
            match enc.receive_packet() {
                Ok(p) => self.write_own(p)?,
                Err(Error::Again) | Err(Error::Eof) => return Ok(()),
                Err(e) => return Err(e),
            }
        }
    }

    fn write_own(&mut self, mut p: Packet) -> Result<()> {
        p.time_base = self.tb;
        let pts = p.pts.ok_or_else(|| Error::invalid("-c:v smart: a packet has no timestamp"))?;
        if let Some(d) = self.durations.remove(&pts) {
            p.duration = d;
        }
        p.dts = Some(self.decoding_time(pts));
        let [front, behind] = self.beside.remove(&pts).unwrap_or_default();
        let mut head: Vec<Vec<u8>> = Vec::new();
        if !self.last_own {
            head.extend(self.own_sets.iter().chain(&self.lasting).cloned());
        }
        head.extend(front);
        put_front(&mut p.data, &head);
        behind.iter().for_each(|n| push_nal(&mut p.data, n));
        self.last_own = true;
        self.stats.encoded += 1;
        self.stats.encoded_bytes += p.size() as u64;
        self.emit(p)
    }

    /// The end of a part that is coded anew: everything still under way comes out.
    fn end_segment(&mut self) -> Result<()> {
        if let Some(mut dec) = self.dec.take() {
            let r = dec.flush();
            self.dec = Some(dec);
            r.or_else(|e| self.damage(e))?;
            self.drain_decoder()?;
            self.dec = None;
        }
        if let Some(mut enc) = self.enc.take() {
            enc.flush()?;
            self.enc = Some(enc);
            self.drain_encoder()?;
            self.enc = None;
        }
        if !self.wanted.is_empty() {
            self.lost += self.wanted.len() as u64;
            log_warn!(
                "{} -c:v smart: {} pictures of the source could not be decoded; they are missing.",
                self.label,
                self.wanted.len()
            );
            self.wanted.clear();
        }
        self.durations.clear();
        self.beside.clear();
        Ok(())
    }

    /// The stream is over.
    pub fn finish(&mut self) -> Result<()> {
        if !self.done {
            self.finish_group()?;
        }
        self.end_segment()?;
        (self.now, self.before) = (None, None);
        self.done = true;
        Ok(())
    }

    /// One line for the log.
    pub fn summary(&self) -> String {
        self.stats.line(&self.label)
    }
}

fn pts_of(g: &Group, i: usize) -> i64 {
    g.of[i].pts
}
