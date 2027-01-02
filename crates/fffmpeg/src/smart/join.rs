//! `-c:v smart` of a list of files (`-f concat`): every entry is a cut of its own
//! ([`SmartCut`]), and what they write becomes one stream.
//!
//! Streams of several encoders call their parameter sets by the same numbers. Where the sets
//! behind a number differ, those of the later file get numbers that are free, in the sets and in
//! the slice headers of the copied pictures; the rest of a slice stays as it is, bit for bit. The
//! record of the output holds all of them, so a player that reads nothing else has what it needs,
//! and where one entry goes over to the next the stream carries the sets once more.
//!
//! The decoding times of the entries are moved so that all of them are decoded equally long
//! before they are shown.
use super::range::RangeFilter;
use super::{Place, Smart, SmartCut, Stats, Window};
use crate::log_warn;
use fffmpeg_core::h26x::{is_annexb, AvcConfig};
use fffmpeg_core::rational::rescale;
use fffmpeg_core::traits::Part;
use fffmpeg_core::{CodecId, CodecParameters, Error, Options, Packet, Rational, Result};
use fffmpeg_h264::probe::{pps_ids, sps_of_nal};
use fffmpeg_h264::ps::Sps;
use fffmpeg_h264::renumber::{with_room, Renumber, Room};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};

#[cfg(all(feature = "hevc", feature = "hevcenc"))]
mod hevc;

/// Sets (NAL units with their header bytes) and the numbers they get.
type Numbers = Vec<(Vec<u8>, u32)>;

/// A coded stream that one or more entries are taken from.
struct Source {
    params: CodecParameters,
    /// The numbers of its sets in the output, unless they keep their own.
    renumber: Option<(Numbers, Numbers)>,
    room: Option<Room>,
    /// How many pictures wait for their turn.
    reorder: u32,
    /// Those of the sets of its new pictures.
    own_ids: (u32, u32),
    #[cfg(all(feature = "hevc", feature = "hevcenc"))]
    hevc: Option<hevc::Place>,
}

struct Entry {
    source: usize,
    tb: Rational,
    from_us: Option<i64>,
    until_us: Option<i64>,
}

pub struct SmartJoin {
    entries: Vec<Entry>,
    sources: Vec<Source>,
    options: Options,
    /// Clock of the output.
    tb: Rational,
    /// How long every picture is decoded before it is shown.
    delay: i64,
    extradata: Vec<u8>,
    at: Option<usize>,
    /// Ticks (of the entry's clock) that the list has added to its times.
    shift: i64,
    cut: Option<Smart>,
    idr: (u32, Option<u32>),
    /// How many of the sources have sets with new numbers.
    new_numbers: usize,
    /// Filters that are on for a part of the time (of the joined stream).
    filter: Option<RangeFilter>,
    last: Option<(i64, i64)>,
    clock: Clock,
    out: Vec<Packet>,
    stats: Stats,
    label: String,
}

fn refuse<T>(text: String) -> Result<T> {
    Err(Error::arg(text))
}

/// Decoding times for the packets of a file that has none (Matroska): the times of its pictures in
/// their order, as many pictures earlier as wait for their turn.
#[derive(Default)]
struct Clock {
    reorder: usize,
    waiting: BinaryHeap<Reverse<i64>>,
    first: Option<i64>,
    count: usize,
}

impl Clock {
    fn next(&mut self, pts: i64, duration: i64) -> i64 {
        let first = *self.first.get_or_insert(pts);
        self.waiting.push(Reverse(pts));
        self.count += 1;
        if self.count <= self.reorder {
            return first - (self.reorder + 1 - self.count) as i64 * duration.max(1);
        }
        self.waiting.pop().map_or(pts, |t| t.0)
    }
}

/// The record of a stream in the MP4 form.
fn record(params: &CodecParameters) -> Option<AvcConfig> {
    let avc = if is_annexb(&params.extradata) {
        AvcConfig::from_annexb(&params.extradata)
    } else {
        AvcConfig::parse(&params.extradata).ok()
    };
    avc.filter(|a| !a.sps.is_empty() && !a.pps.is_empty())
}

fn describe(s: &Sps) -> String {
    let chroma = ["4:0:0", "4:2:0", "4:2:2", "4:4:4"].get(s.format.chroma as usize).copied().unwrap_or("?");
    format!("{}x{} {chroma} {} bits", s.width(), s.height(), s.format.depth)
}

impl SmartJoin {
    /// `stream`: the video stream, the same in every entry. `tb`: the clock of the output.
    pub fn new(parts: &[Part], stream: usize, tb: Rational, options: Options, label: String) -> Result<SmartJoin> {
        #[cfg(all(feature = "hevc", feature = "hevcenc"))]
        if parts.iter().any(|p| p.streams.get(stream).is_some_and(|s| s.params.codec_id == CodecId::Hevc)) {
            return hevc::join(parts, stream, tb, options, label);
        }
        let mut sources: Vec<Source> = Vec::new();
        let mut entries = Vec::new();
        let mut first: Option<(String, String)> = None;
        let mut looks: Option<Sps> = None;
        let mut delay_us = 0;
        let mut records: Vec<AvcConfig> = Vec::new();
        let mut new_numbers = 0;
        for part in parts {
            let Some(st) = part.streams.get(stream) else {
                return refuse(format!("{label} -c:v smart: {} has no stream {stream}.", part.name));
            };
            if st.params.codec_id != CodecId::H264 {
                return refuse(format!(
                    "{label} -c:v smart joins H.264 streams; stream {stream} of {} is {}. Name an encoder instead.",
                    part.name,
                    st.params.codec_id.name()
                ));
            }
            let Some(avc) = record(&st.params) else {
                return refuse(format!("{label} -c:v smart: {} does not say its H.264 parameter sets.", part.name));
            };
            let sps = sps_of_nal(&avc.sps[0])
                .map_err(|e| Error::arg(format!("{label} -c:v smart: the parameter set of {}: {e}", part.name)))?;
            let is = describe(&sps);
            match &first {
                None => first = Some((part.name.clone(), is)),
                Some((name, want)) if *want != is => {
                    return refuse(format!(
                        "{label} -c:v smart joins files with pictures of one size and format: {} has {is}, {name} has \
                         {want}. Name an encoder and scale them.",
                        part.name
                    ));
                }
                _ => {}
            }
            match &looks {
                Some(l) if (l.signal, l.sar) != (sps.signal, sps.sar) => {
                    log_warn!(
                        "{label} -c:v smart: {} says something else about its colours or pixel shape than the first \
                         file. The container has room for one: players may show it differently.",
                        part.name
                    );
                }
                Some(_) => {}
                None => looks = Some(sps.clone()),
            }
            // Where the file does not say how long pictures wait, its pictures do.
            let reorder = match sps.bitstream_restriction {
                true => sps.num_reorder_frames,
                false if sps.poc_type == 2 => 0,
                false => sps.max_num_ref_frames,
            };
            let rate = st.params.frame_rate;
            let guess = if rate.is_valid() { reorder as i64 * 1_000_000 * rate.den / rate.num } else { 0 };
            delay_us = delay_us.max(part.delay_us.unwrap_or(guess));
            let source = match sources.iter().position(|s| s.params.extradata == st.params.extradata) {
                Some(i) => i,
                None => {
                    sources.push(Source {
                        params: st.params.clone(),
                        renumber: None,
                        room: None,
                        reorder,
                        own_ids: (0, 0),
                        #[cfg(all(feature = "hevc", feature = "hevcenc"))]
                        hevc: None,
                    });
                    records.push(avc);
                    sources.len() - 1
                }
            };
            entries.push(Entry { source, tb: st.time_base, from_us: part.from_us, until_us: part.until_us });
        }
        // ---- how many pictures wait: the same all the way, or decoders stumble over the change
        let mut rooms = Vec::new();
        for avc in &records {
            for nal in &avc.sps {
                let s = sps_of_nal(nal)?;
                rooms.push(if s.bitstream_restriction {
                    (s.num_reorder_frames, s.max_dec_frame_buffering.max(s.max_num_ref_frames), s.level_idc, true)
                } else {
                    // Not said: what holds then (E.2.1). The times do not tell: decoding times may be
                    // closer together than pictures are.
                    let most = s.level_dpb_frames();
                    (if s.poc_type == 2 { 0 } else { most }, most, s.level_idc, false)
                });
            }
        }
        // (the sets of new pictures always say it)
        let differ = rooms.iter().any(|r| (r.0, r.3) != (rooms[0].0, rooms[0].3) || !r.3 && r.0 > 0);
        let room = differ.then(|| Room {
            reorder: rooms.iter().map(|r| r.0).max().unwrap_or(0),
            frames: rooms.iter().map(|r| r.0.max(r.1)).max().unwrap_or(0),
            level: rooms.iter().map(|r| r.2 as u8).max().unwrap_or(0),
        });
        if let Some(r) = room {
            for avc in &mut records {
                avc.level = avc.level.max(r.level);
            }
        }
        // ---- the numbers of the sets
        let full = || {
            Error::arg(format!(
                "{label} -c:v smart: the files need more H.264 parameter sets than a stream can have; join fewer files \
                 at a time, or name an encoder."
            ))
        };
        let mut sps_at: BTreeMap<u32, Vec<u8>> = BTreeMap::new();
        let mut pps_at: BTreeMap<u32, Vec<u8>> = BTreeMap::new();
        for (source, avc) in sources.iter_mut().zip(&records) {
            let ids = |avc: &AvcConfig| -> Option<(Vec<u32>, Vec<u32>)> {
                let sps = avc.sps.iter().map(|n| sps_of_nal(n).ok().map(|s| s.id as u32)).collect::<Option<_>>()?;
                let pps = avc.pps.iter().map(|n| pps_ids(n).map(|i| i.0)).collect::<Option<_>>()?;
                Some((sps, pps))
            };
            let Some((sps, pps)) = ids(avc) else {
                return refuse(format!("{label} -c:v smart: a parameter set cannot be read."));
            };
            let fits = |at: &BTreeMap<u32, Vec<u8>>, ids: &[u32], nals: &[Vec<u8>]| {
                ids.iter().zip(nals).all(|(i, n)| at.get(i).is_none_or(|k| k == n))
            };
            let said: Vec<Vec<u8>> = match room {
                Some(r) => avc.sps.iter().map(|n| with_room(n, r)).collect::<Result<_>>()?,
                None => avc.sps.clone(),
            };
            source.room = room;
            if fits(&sps_at, &sps, &said) && fits(&pps_at, &pps, &avc.pps) {
                if said != avc.sps {
                    let numbers =
                        |nals: &[Vec<u8>], ids: &[u32]| nals.iter().cloned().zip(ids.iter().copied()).collect();
                    source.renumber = Some((numbers(&avc.sps, &sps), numbers(&avc.pps, &pps)));
                }
                sps_at.extend(sps.into_iter().zip(said));
                pps_at.extend(pps.into_iter().zip(avc.pps.iter().cloned()));
                continue;
            }
            let free = |at: &BTreeMap<u32, Vec<u8>>, n: usize, most: u32| -> Result<Vec<u32>> {
                let v: Vec<u32> = (0..most).filter(|i| !at.contains_key(i)).take(n).collect();
                if v.len() == n {
                    Ok(v)
                } else {
                    Err(full())
                }
            };
            let sps: Numbers = avc.sps.iter().cloned().zip(free(&sps_at, avc.sps.len(), 32)?).collect();
            let pps: Numbers = avc.pps.iter().cloned().zip(free(&pps_at, avc.pps.len(), 256)?).collect();
            let map = Renumber::new(&sps, &pps)?.with_room(room);
            new_numbers += 1;
            for (numbers, at) in [(&sps, &mut sps_at), (&pps, &mut pps_at)] {
                for (nal, to) in numbers {
                    at.insert(*to, map.nal(nal)?.unwrap_or_default());
                }
            }
            source.renumber = Some((sps, pps));
        }
        // ---- those of the new pictures: one pair for all sources whose encoders say the same
        let mut own: Vec<((u32, u32), Vec<u8>)> = Vec::new();
        for i in 0..sources.len() {
            let entry = entries.iter().find(|e| e.source == i).map_or(tb, |e| e.tb);
            let probe = |ids: (u32, u32), quiet: &str| {
                let place = Place { own_ids: ids, room, ..Place::default() };
                let window = Window::default();
                SmartCut::new_at(&sources[i].params, entry, options.clone(), window, quiet.to_string(), Some(place))
            };
            let mut found = None;
            for (ids, extradata) in &own {
                if probe(*ids, &label)?.own_extradata() == extradata {
                    found = Some(*ids);
                    break;
                }
            }
            let ids = match found {
                Some(ids) => ids,
                None => {
                    let sps = (0..32).find(|n| !sps_at.contains_key(n)).ok_or_else(full)?;
                    let pps = (0..256).find(|n| !pps_at.contains_key(n)).ok_or_else(full)?;
                    let extradata = probe((sps, pps), &label)?.own_extradata().to_vec();
                    let avc = AvcConfig::parse(&extradata)?;
                    sps_at.insert(sps, avc.sps.concat());
                    pps_at.insert(pps, avc.pps.concat());
                    own.push(((sps, pps), extradata));
                    (sps, pps)
                }
            };
            sources[i].own_ids = ids;
        }
        if sps_at.len() > 31 {
            // (as many as the record of MP4 can count)
            return Err(full());
        }
        let mut all = records.first().cloned().unwrap_or_default();
        for r in &records {
            if (r.profile, r.compat) != (all.profile, all.compat) {
                all.compat = 0;
                all.profile = all.profile.max(r.profile);
            }
            all.level = all.level.max(r.level);
        }
        all.nal_length_size = 4;
        all.sps = sps_at.into_values().collect();
        all.pps = pps_at.into_values().collect();
        Ok(SmartJoin {
            entries,
            sources,
            options,
            tb,
            delay: rescale(delay_us, Rational::MICROS, tb),
            extradata: all.to_avcc_full(),
            at: None,
            shift: 0,
            cut: None,
            idr: (0, None),
            new_numbers,
            filter: None,
            last: None,
            clock: Clock::default(),
            out: Vec::new(),
            stats: Stats::default(),
            label,
        })
    }

    pub fn set_filter(&mut self, filter: Option<RangeFilter>) {
        self.filter = filter;
    }

    pub fn extradata(&self) -> &[u8] {
        &self.extradata
    }

    pub fn take_output(&mut self) -> Vec<Packet> {
        std::mem::take(&mut self.out)
    }

    /// The next packet of the list. `part`: its entry, and the microseconds added to its times.
    pub fn push(&mut self, mut p: Packet, stored_dts: bool, part: (usize, i64)) -> Result<bool> {
        if self.at != Some(part.0) {
            self.end_entry()?;
            let Some(e) = self.entries.get(part.0) else {
                return Err(Error::invalid(format!("{} -c:v smart: an entry nobody announced", self.label)));
            };
            let s = &self.sources[e.source];
            self.cut = Some(self.open(s, e)?);
            self.at = Some(part.0);
            self.clock = Clock { reorder: s.reorder as usize, ..Clock::default() };
            self.shift = rescale(part.1, Rational::MICROS, e.tb);
            if let (Some(mut f), Some(cut)) = (self.filter.take(), &mut self.cut) {
                (f.shift, f.tb) = (self.shift, e.tb);
                cut.set_filter(Some(f));
            }
        }
        if let Some(cut) = &mut self.cut {
            // back to the time line of the file, on which the list has the in and out points
            p.pts = p.pts.map(|t| t - self.shift);
            p.dts = p.dts.map(|t| t - self.shift);
            if !stored_dts {
                p.dts = p.pts.map(|t| self.clock.next(t, p.duration));
            }
            let more = cut.push(p, stored_dts, part)?;
            self.collect()?;
            if !more {
                self.end_entry()?;
            }
        }
        Ok(true)
    }

    /// The cut that an entry is.
    fn open(&self, s: &Source, e: &Entry) -> Result<Smart> {
        let (window, options, label) = (Window::range(e.from_us, e.until_us), self.options.clone(), self.label.clone());
        #[cfg(all(feature = "hevc", feature = "hevcenc"))]
        if let Some(place) = &s.hevc {
            return place.open(&s.params, e.tb, options, window, label);
        }
        let renumber = match &s.renumber {
            Some((sps, pps)) => Some(Renumber::new(sps, pps)?.with_room(s.room)),
            None => None,
        };
        let place = Place { own_ids: s.own_ids, renumber, idr_count: self.idr.0, last_idr: self.idr.1, room: s.room };
        Ok(Smart::Cut(Box::new(SmartCut::new_at(&s.params, e.tb, options, window, label, Some(place))?)))
    }

    /// Take over what the cut of the current entry has written.
    fn collect(&mut self) -> Result<()> {
        let (Some(cut), Some(at)) = (&mut self.cut, self.at) else { return Ok(()) };
        let tb = self.entries[at].tb;
        for mut p in cut.take_output() {
            let wait = rescale(cut.delay(), tb, self.tb);
            let to = |t: i64| rescale(t + self.shift, tb, self.tb);
            let pts = p.pts.map_or(0, to);
            let mut dts = p.dts.map_or(pts - wait, to) - (self.delay - wait);
            if let Some((last, _)) = self.last {
                dts = dts.max(last + 1);
            }
            if dts > pts {
                return Err(Error::invalid(format!(
                    "{} -c:v smart: no room to decode the picture at {:.6} s of the joined stream in time",
                    self.label,
                    pts as f64 * self.tb.as_f64()
                )));
            }
            p.duration = rescale(p.duration, tb, self.tb);
            (p.pts, p.dts, p.time_base) = (Some(pts), Some(dts), self.tb);
            self.last = Some((dts, pts));
            self.out.push(p);
        }
        Ok(())
    }

    fn end_entry(&mut self) -> Result<()> {
        if let Some(cut) = &mut self.cut {
            cut.finish()?;
            self.collect()?;
        }
        if let Some(mut cut) = self.cut.take() {
            self.filter = cut.take_filter().or(self.filter.take());
            if let Smart::Cut(c) = &cut {
                self.idr = c.idr_state();
            }
            let s = cut.stats();
            self.stats.copied += s.copied;
            self.stats.copied_bytes += s.copied_bytes;
            self.stats.encoded += s.encoded;
            self.stats.encoded_bytes += s.encoded_bytes;
            self.stats.segments += s.segments;
        }
        Ok(())
    }

    pub fn finish(&mut self) -> Result<()> {
        self.end_entry()
    }

    pub fn summary(&self) -> String {
        let note = match self.new_numbers {
            0 => String::new(),
            n => format!("; the parameter sets of {n} of {} streams have new numbers", self.sources.len()),
        };
        format!("{}, from {} entries{note}", self.stats.line(&self.label), self.entries.len())
    }
}
