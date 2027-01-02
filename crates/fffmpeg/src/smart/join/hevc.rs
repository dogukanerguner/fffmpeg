//! Joining H.265 files: as for H.264. The sets also have to say the same about the profile, the level
//! and the picture buffer, or Apple's decoders do not take them together and others start over.
use super::super::hevc::{self, HevcCut, Record};
use super::{refuse, Clock, Entry, Smart, SmartJoin, Source, Stats, Window};
use crate::log_warn;
use fffmpeg_core::rational::rescale;
use fffmpeg_core::traits::Part;
use fffmpeg_core::{CodecId, CodecParameters, Error, Options, Rational, Result};
use fffmpeg_hevc::ps::Sps;
use fffmpeg_hevc::sets::{number, Renumber, Room, PPS, SEI, SPS, VPS};
use std::collections::BTreeMap;

/// How the pictures of a source go into the joined stream.
#[derive(Clone)]
pub struct Place {
    own_ids: [u8; 3],
    renumber: Option<Renumber>,
    room: Room,
}

impl Place {
    pub fn open(
        &self,
        params: &CodecParameters,
        tb: Rational,
        options: Options,
        window: Window,
        label: String,
    ) -> Result<Smart> {
        let place = hevc::Place { own_ids: self.own_ids, renumber: self.renumber.clone(), room: Some(self.room) };
        Ok(Smart::Hevc(Box::new(HevcCut::new_at(params, tb, options, window, label, Some(place))?)))
    }
}

fn describe(s: &Sps) -> String {
    let chroma = ["4:0:0", "4:2:0", "4:2:2", "4:4:4"].get(s.chroma_format_idc as usize).copied().unwrap_or("?");
    let (w, h) = (s.width - s.crop[0] - s.crop[1], s.height - s.crop[2] - s.crop[3]);
    format!("{w}x{h} {chroma} {} bits", s.bit_depth_luma)
}

pub fn join(parts: &[Part], stream: usize, tb: Rational, options: Options, label: String) -> Result<SmartJoin> {
    let mut sources: Vec<Source> = Vec::new();
    let mut records: Vec<Record> = Vec::new();
    let mut entries = Vec::new();
    let mut first: Option<(String, String, Sps)> = None;
    let mut room: Option<Room> = None;
    let mut delay_us = 0;
    for part in parts {
        let Some(st) = part.streams.get(stream) else {
            return refuse(format!("{label} -c:v smart: {} has no stream {stream}.", part.name));
        };
        if st.params.codec_id != CodecId::Hevc {
            return refuse(format!(
                "{label} -c:v smart joins streams of one codec; stream {stream} of {} is {}, others are hevc. Name \
                 an encoder instead.",
                part.name,
                st.params.codec_id.name()
            ));
        }
        let Some(record) = Record::of(&st.params) else {
            return refuse(format!("{label} -c:v smart: {} does not say its H.265 parameter sets.", part.name));
        };
        let sets = record.sets().map_err(|e| Error::arg(format!("{label} -c:v smart: {}: {e}.", part.name)))?;
        let (Some(sps), Some(asks)) = (sets.all_sps().next(), sets.room()) else {
            return refuse(format!("{label} -c:v smart: a parameter set of {} cannot be read.", part.name));
        };
        let is = describe(&sps);
        match &first {
            None => first = Some((part.name.clone(), is, sps.clone())),
            Some((name, want, _)) if *want != is => {
                return refuse(format!(
                    "{label} -c:v smart joins files with pictures of one size and format: {} has {is}, {name} has \
                     {want}. Name an encoder and scale them.",
                    part.name
                ));
            }
            Some((_, _, l)) => {
                if l.log2_ctb != sps.log2_ctb {
                    log_warn!(
                        "{label} -c:v smart: {} has coding tree blocks of {} samples, the first file of {}. Apple's \
                         hardware decoders take no stream with both; other decoders do.",
                        part.name,
                        1 << sps.log2_ctb,
                        1 << l.log2_ctb
                    );
                }
                if (l.full_range, l.colour, l.sar) != (sps.full_range, sps.colour, sps.sar) {
                    log_warn!(
                        "{label} -c:v smart: {} says something else about its colours or pixel shape than the first \
                         file. The container has room for one: players may show it differently.",
                        part.name
                    );
                }
            }
        }
        room = Some(room.map_or(asks, |r| r.join(asks)));
        let rate = st.params.frame_rate;
        let guess = if rate.is_valid() { asks.reorder as i64 * 1_000_000 * rate.den / rate.num } else { 0 };
        delay_us = delay_us.max(part.delay_us.unwrap_or(guess));
        let source = match sources.iter().position(|s| s.params.extradata == st.params.extradata) {
            Some(i) => i,
            None => {
                sources.push(Source {
                    params: st.params.clone(),
                    renumber: None,
                    room: None,
                    reorder: asks.reorder as u32,
                    own_ids: (0, 0),
                    hevc: None,
                });
                records.push(record);
                sources.len() - 1
            }
        };
        entries.push(Entry { source, tb: st.time_base, from_us: part.from_us, until_us: part.until_us });
    }
    let Some(room) = room else { return refuse(format!("{label} -c:v smart: the list is empty.")) };

    // ---- the numbers of the sets: those of a later file that are taken by others get free ones
    let full = || {
        Error::arg(format!(
            "{label} -c:v smart: the files need more H.265 parameter sets than a stream can have (16); join fewer \
             files at a time, or name an encoder."
        ))
    };
    let mut taken: BTreeMap<(u8, u8), Vec<u8>> = BTreeMap::new();
    let free = |taken: &BTreeMap<(u8, u8), Vec<u8>>, kind: u8, n: usize| -> Result<Vec<u8>> {
        let most = if kind == PPS { 64 } else { 16 };
        let v: Vec<u8> = (0..most).filter(|i| !taken.contains_key(&(kind, *i))).take(n).collect();
        if v.len() == n {
            Ok(v)
        } else {
            Err(full())
        }
    };
    let mut new_numbers = 0;
    for (source, record) in sources.iter_mut().zip(&records) {
        let nals: Vec<&Vec<u8>> = [VPS, SPS, PPS].into_iter().flat_map(|k| record.nals(k)).collect();
        let keys = nals.iter().map(|n| number(n)).collect::<Result<Vec<_>>>()?;
        let with = |ids: &[u8]| -> Result<(Renumber, Vec<Vec<u8>>)> {
            let numbers: Vec<(Vec<u8>, u8)> = nals.iter().map(|n| n.to_vec()).zip(ids.iter().copied()).collect();
            let mut map = Renumber::new(&numbers, Some(room))?;
            let said = nals.iter().map(|n| Ok(map.nal(n)?.unwrap_or_default())).collect::<Result<_>>()?;
            Ok((map, said))
        };
        let mut ids: Vec<u8> = keys.iter().map(|k| k.1).collect();
        let (mut map, mut said) = with(&ids)?;
        if keys.iter().zip(&said).any(|(k, n)| taken.get(k).is_some_and(|t| t != n)) {
            new_numbers += 1;
            ids.clear();
            for kind in [VPS, SPS, PPS] {
                ids.extend(free(&taken, kind, keys.iter().filter(|k| k.0 == kind).count())?);
            }
            (map, said) = with(&ids)?;
        }
        let same = nals.iter().zip(&said).all(|(a, b)| *a == b);
        taken.extend(keys.iter().zip(&ids).map(|(k, id)| (k.0, *id)).zip(said));
        source.hevc = Some(Place { own_ids: [0; 3], renumber: (!same).then_some(map), room });
    }
    // ---- those of the new pictures: one triple for all sources whose encoders say the same
    let mut own: Vec<([u8; 3], Vec<u8>)> = Vec::new();
    for (i, source) in sources.iter_mut().enumerate() {
        let entry = entries.iter().find(|e| e.source == i).map_or(tb, |e| e.tb);
        let probe = |ids: [u8; 3]| -> Result<Vec<u8>> {
            let place = hevc::Place { own_ids: ids, renumber: None, room: Some(room) };
            let (options, window) = (options.clone(), Window::default());
            let cut = HevcCut::new_at(&source.params, entry, options, window, label.clone(), Some(place))?;
            Ok(cut.own_extradata().to_vec())
        };
        let mut found = None;
        for (ids, extradata) in &own {
            if probe(*ids)? == *extradata {
                found = Some(*ids);
                break;
            }
        }
        let ids = match found {
            Some(ids) => ids,
            None => {
                let mut ids = [0; 3];
                for (id, kind) in ids.iter_mut().zip([VPS, SPS, PPS]) {
                    *id = free(&taken, kind, 1)?[0];
                }
                let extradata = probe(ids)?;
                let record = Record::parse(&extradata).ok_or_else(|| Error::invalid("libfffh265 has no record"))?;
                for kind in [VPS, SPS, PPS] {
                    for nal in record.nals(kind) {
                        taken.insert(number(nal)?, nal.clone());
                    }
                }
                own.push((ids, extradata));
                ids
            }
        };
        if let Some(p) = &mut source.hevc {
            p.own_ids = ids;
        }
    }
    let mut all = Record { arrays: Vec::new(), ..records[0].clone() };
    all.head[1..13].copy_from_slice(&room.profile);
    taken.into_values().for_each(|n| all.add(n));
    if records.len() == 1 {
        records[0].nals(SEI).for_each(|n| all.add(n.clone()));
    }
    Ok(SmartJoin {
        entries,
        sources,
        options,
        tb,
        delay: rescale(delay_us, Rational::MICROS, tb),
        extradata: all.write(),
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
