//! Other numbers for the parameter sets of a coded stream (ITU-T H.264 clauses 7.3.2.1,
//! 7.3.2.2 and 7.3.3), so that streams of several encoders, which all call their first set 0,
//! fit into one stream. The numbers are in the sets themselves, in every slice header and in the
//! buffering period message; nothing of what makes up a picture changes.
use crate::bits::BitReader;
use crate::probe::{rbsp, sps_of_nal};
use crate::ps::{parse_pps, Pps, Sps};
use crate::slice::parse_slice_header;
use fffmpeg_core::{Error, Result};
use std::collections::BTreeMap;

/// Bits in the order of the stream.
#[derive(Default)]
struct Bits {
    out: Vec<u8>,
    /// Bits of the last byte that are in use (0: all).
    used: u32,
}

impl Bits {
    fn put(&mut self, n: u32, v: u32) {
        for i in (0..n).rev() {
            if self.used == 0 {
                self.out.push(0);
            }
            *self.out.last_mut().unwrap() |= ((v >> i & 1) as u8) << (7 - self.used);
            self.used = (self.used + 1) % 8;
        }
    }

    fn ue(&mut self, v: u32) {
        let len = 32 - (v + 1).leading_zeros();
        self.put(len - 1, 0);
        self.put(len, v + 1);
    }

    /// The bits `from..to` of `src`.
    fn copy(&mut self, src: &[u8], mut from: usize, to: usize) {
        while from < to && (from % 8 != 0 || to - from < 8) {
            self.put(1, (src[from / 8] >> (7 - from % 8) & 1) as u32);
            from += 1;
        }
        let whole = &src[from.div_ceil(8).min(to / 8)..to / 8];
        if self.used == 0 {
            self.out.extend_from_slice(whole);
        } else {
            let (used, mut last) = (self.used, self.out.pop().unwrap());
            self.out.reserve(whole.len() + 1);
            for &b in whole {
                self.out.push(last | b >> used);
                last = b << (8 - used);
            }
            self.out.push(last);
        }
        from = from.max(to / 8 * 8);
        while from < to {
            self.put(1, (src[from / 8] >> (7 - from % 8) & 1) as u32);
            from += 1;
        }
    }

    fn align(&mut self, bit: u32) {
        while self.used != 0 {
            self.put(1, bit);
        }
    }
}

/// Append a payload with emulation prevention bytes, going on behind `out`.
fn escape(out: &mut Vec<u8>, payload: &[u8]) {
    out.reserve(payload.len() + payload.len() / 64 + 1);
    let mut zeros = 0;
    for &b in payload {
        if zeros >= 2 && b <= 3 {
            out.push(3);
            zeros = 0;
        }
        zeros = if b == 0 { zeros + 1 } else { 0 };
        out.push(b);
    }
    if zeros > 0 {
        // (cabac_zero_words: a NAL unit does not end in a zero byte)
        out.push(3);
    }
}

/// Position behind the last bit that is set: that of the stop bit, plus one.
fn data_end(buf: &[u8], len: usize) -> usize {
    match buf[..len].iter().rposition(|&b| b != 0) {
        Some(i) => i * 8 + 8 - buf[i].trailing_zeros() as usize,
        None => 0,
    }
}

/// The set with the numbers replaced: `ids` go where `skip` bits lie in front of the old ones.
fn set_with(nal: &[u8], skip: usize, ids: &[u32]) -> Vec<u8> {
    let (buf, len) = rbsp(&nal[1..], usize::MAX);
    // SAFETY: `buf` holds `len` bytes of data and the padding the reader wants, and outlives it.
    let mut br = unsafe { BitReader::new(buf.as_ptr(), len) };
    br.set_pos(skip);
    for _ in ids {
        br.ue();
    }
    let mut w = Bits::default();
    w.copy(&buf, 0, skip);
    ids.iter().for_each(|&i| w.ue(i));
    w.copy(&buf, br.pos(), data_end(&buf, len).max(br.pos()));
    let mut out = vec![nal[0]];
    escape(&mut out, &w.out);
    out
}

/// What a sequence parameter set says about the pictures a decoder keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Room {
    /// `max_num_reorder_frames`, `max_dec_frame_buffering`.
    pub reorder: u32,
    pub frames: u32,
    /// `level_idc`, if the one of the set is lower and does not allow as many.
    pub level: u8,
}

/// The sequence parameter set with `room` in place of what it says. A stream whose sets differ in
/// this makes decoders change how long they hold pictures back in the middle of it, and ffmpeg's
/// loses pictures there; more than a stream needs is always allowed.
pub fn with_room(nal: &[u8], room: Room) -> Result<Vec<u8>> {
    let sps = sps_of_nal(nal)?;
    if sps.bitstream_restriction && (sps.num_reorder_frames, sps.max_dec_frame_buffering) == (room.reorder, room.frames)
    {
        return Ok(nal.to_vec());
    }
    let (mut buf, len) = rbsp(&nal[1..], usize::MAX);
    if len < 3 {
        return Err(Error::invalid("H.264 SPS: truncated"));
    }
    if sps.max_dec_frame_buffering.max(sps.max_num_ref_frames) < room.frames {
        buf[2] = buf[2].max(room.level);
    }
    let mut w = Bits::default();
    match sps.restriction_at {
        Some(at) => w.copy(&buf, 0, at),
        None => {
            w.copy(&buf, 0, sps.vui_at);
            // Video usability information that says nothing else: eight flags that are off.
            w.put(1, 1);
            w.put(8, 0);
        }
    }
    w.put(1, 1);
    if let Some(at) = sps.restriction_at.filter(|_| sps.bitstream_restriction) {
        // SAFETY: as in `set_with`.
        let mut br = unsafe { BitReader::new(buf.as_ptr(), len) };
        br.set_pos(at + 2);
        (0..4).for_each(|_| {
            br.ue();
        });
        w.copy(&buf, at + 1, br.pos());
    } else {
        // What holds where nothing is said (E.2.1).
        w.put(1, 1);
        [2, 1, 16, 16].into_iter().for_each(|v| w.ue(v));
    }
    w.ue(room.reorder);
    w.ue(room.frames);
    w.put(1, 1);
    let mut out = vec![nal[0]];
    escape(&mut out, &w.out);
    Ok(out)
}

/// What the numbers of a stream's sets become.
#[derive(Default)]
pub struct Renumber {
    sps: BTreeMap<u32, (u32, Sps)>,
    pps: BTreeMap<u32, (u32, Pps)>,
    room: Option<Room>,
}

impl Renumber {
    /// `sps`, `pps`: the sets of the stream (NAL units with their header bytes) and their new numbers.
    pub fn new(sps: &[(Vec<u8>, u32)], pps: &[(Vec<u8>, u32)]) -> Result<Renumber> {
        let mut r = Renumber { sps: BTreeMap::new(), pps: BTreeMap::new(), room: None };
        for (nal, to) in sps {
            let s = sps_of_nal(nal)?;
            r.sps.insert(s.id as u32, (*to, s));
        }
        for (nal, to) in pps {
            let (buf, len) = rbsp(nal.get(1..).unwrap_or_default(), usize::MAX);
            // SAFETY: as in `set_with`.
            let mut br = unsafe { BitReader::new(buf.as_ptr(), len) };
            let stop = data_end(&buf, len).saturating_sub(1);
            let p = parse_pps(&mut br, stop, |id| r.sps.get(&(id as u32)).map(|s| &s.1))?;
            r.pps.insert(p.id as u32, (*to, p));
        }
        Ok(r)
    }

    /// The sequence parameter sets say this as well.
    pub fn with_room(mut self, room: Option<Room>) -> Renumber {
        self.room = room;
        self
    }

    /// Every set keeps its number.
    pub fn keeps_numbers(&self) -> bool {
        self.sps.iter().all(|(id, s)| *id == s.0) && self.pps.iter().all(|(id, p)| *id == p.0)
    }

    /// A NAL unit of the stream with the new numbers. `None`: it goes (a message that is about
    /// a set by its number and nothing else).
    pub fn nal(&self, nal: &[u8]) -> Result<Option<Vec<u8>>> {
        if self.keeps_numbers() {
            // (also sets that the stream brings only later)
            return Ok(Some(match (nal.first().map_or(0, |b| b & 0x1f), self.room) {
                (7, Some(r)) => with_room(nal, r)?,
                _ => nal.to_vec(),
            }));
        }
        let unknown = || Error::invalid("H.264: a slice or set names a parameter set that is not known");
        Ok(Some(match nal.first().map_or(0, |b| b & 0x1f) {
            7 => {
                let id = sps_of_nal(nal)?.id as u32;
                let nal = set_with(nal, 24, &[self.sps.get(&id).ok_or_else(unknown)?.0]);
                match self.room {
                    Some(r) => with_room(&nal, r)?,
                    None => nal,
                }
            }
            8 => {
                let (id, sps) = crate::probe::pps_ids(nal).ok_or_else(unknown)?;
                let (id, sps) = (self.pps.get(&id).ok_or_else(unknown)?, self.sps.get(&sps).ok_or_else(unknown)?);
                set_with(nal, 0, &[id.0, sps.0])
            }
            1 | 5 => self.slice(nal)?,
            6 => return Ok(without_buffering_period(nal)),
            _ => nal.to_vec(),
        }))
    }

    fn slice(&self, nal: &[u8]) -> Result<Vec<u8>> {
        let unknown = || Error::invalid("H.264: a slice names a parameter set that is not known");
        // A header is short; only one with every weight there can be needs more.
        let mut limit = 128;
        loop {
            let (buf, len) = rbsp(&nal[1..], limit);
            // SAFETY: as in `set_with`.
            let mut br = unsafe { BitReader::new(buf.as_ptr(), len) };
            br.ue();
            br.ue();
            let at = br.pos();
            let id = br.ue();
            let behind = br.pos();
            let (to, pps) = self.pps.get(&id).ok_or_else(unknown)?;
            let sps = &self.sps.get(&(pps.sps_id as u32)).ok_or_else(unknown)?.1;
            br.set_pos(0);
            let head = parse_slice_header(&mut br, nal[0] & 0x1f, nal[0] >> 5 & 3, sps, pps);
            if len == limit && (br.overrun() || head.is_err()) {
                limit *= 16;
                continue;
            }
            head?;
            let end = br.pos();
            let mut out = Vec::with_capacity(nal.len() + 8);
            out.push(nal[0]);
            let mut w = Bits::default();
            w.copy(&buf, 0, at);
            w.ue(*to);
            if pps.cabac {
                // The slice data begins on a byte: it stays as it is.
                w.copy(&buf, behind, end);
                w.align(1);
                let data = end.div_ceil(8);
                if data < len && data > 0 && buf[data - 1] != 0 && w.out.last() != Some(&0) {
                    escape(&mut out, &w.out);
                    out.extend_from_slice(&nal[1 + escaped_len(&nal[1..], data)..]);
                    return Ok(out);
                }
                let (buf, len) = rbsp(&nal[1..], usize::MAX);
                w.out.extend_from_slice(&buf[data.min(len)..len]);
            } else {
                let (buf, len) = rbsp(&nal[1..], usize::MAX);
                w.copy(&buf, behind, data_end(&buf, len).max(behind));
            }
            escape(&mut out, &w.out);
            return Ok(out);
        }
    }
}

/// How many bytes of `payload` hold the first `n` bytes without emulation prevention.
fn escaped_len(payload: &[u8], n: usize) -> usize {
    let (mut zeros, mut seen) = (0, 0);
    for (i, &b) in payload.iter().enumerate() {
        if seen == n {
            return i;
        }
        if zeros >= 2 && b == 3 {
            zeros = 0;
            continue;
        }
        zeros = if b == 0 { zeros + 1 } else { 0 };
        seen += 1;
    }
    payload.len()
}

/// A supplemental enhancement information NAL unit without its buffering period messages
/// (D.1.1), which name a sequence parameter set. `None`: nothing is left.
fn without_buffering_period(nal: &[u8]) -> Option<Vec<u8>> {
    let (buf, len) = rbsp(&nal[1..], usize::MAX);
    let buf = &buf[..len];
    let (mut at, mut kept, mut dropped) = (0, Vec::new(), false);
    while at + 2 < len {
        let start = at;
        let mut head = [0usize; 2];
        for v in &mut head {
            loop {
                let Some(&b) = buf.get(at) else { return Some(nal.to_vec()) };
                at += 1;
                *v += b as usize;
                if b != 0xff {
                    break;
                }
            }
        }
        at += head[1];
        let Some(message) = buf.get(start..at) else { return Some(nal.to_vec()) };
        if head[0] == 0 {
            dropped = true;
        } else {
            kept.extend_from_slice(message);
        }
    }
    if !dropped {
        return Some(nal.to_vec());
    }
    if kept.is_empty() {
        return None;
    }
    kept.push(0x80);
    let mut out = vec![nal[0]];
    escape(&mut out, &kept);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_are_copied_from_and_to_any_position() {
        let src: Vec<u8> = (0..40u32).map(|i| (i * 73 + 11) as u8).collect();
        let bit = |b: &[u8], i: usize| b[i / 8] >> (7 - i % 8) & 1;
        for lead in 0..9u32 {
            for from in 0..10 {
                for to in [from, from + 1, from + 7, from + 8, from + 9, 100, 317, 320] {
                    let mut w = Bits::default();
                    w.put(lead, 0x155 >> (9 - lead));
                    w.copy(&src, from, to);
                    let n = lead as usize + to - from;
                    w.put(1, 1);
                    assert!((0..to - from).all(|i| bit(&w.out, lead as usize + i) == bit(&src, from + i)));
                    assert_eq!(bit(&w.out, n), 1, "{lead} {from} {to}");
                    assert_eq!(w.out.len(), n / 8 + 1);
                }
            }
        }
    }

    #[test]
    fn payloads_are_escaped() {
        for data in [&[0u8, 0, 0, 1, 0, 0, 3, 9, 0, 0, 2, 0, 0, 5][..], &[0, 0, 0, 0, 0, 0, 1], &[7, 0, 0], &[1]] {
            let mut out = Vec::new();
            escape(&mut out, data);
            assert!(!out.windows(3).any(|w| w[0] == 0 && w[1] == 0 && w[2] < 3), "{out:?}");
            assert_ne!(out.last(), Some(&0));
            let (back, len) = rbsp(&out, usize::MAX);
            assert_eq!(&back[..len], data);
            for n in 0..data.len() {
                let (head, m) = rbsp(&out[..escaped_len(&out, n)], usize::MAX);
                assert_eq!(&head[..m], &data[..n]);
            }
        }
    }

    #[test]
    fn a_set_says_how_many_pictures_wait() {
        // Main profile, level 1.3, 176x144; without usability information, then with other values.
        let mut w = Bits::default();
        [77, 0, 13].into_iter().for_each(|b| w.put(8, b));
        [0, 0, 2, 1].into_iter().for_each(|v| w.ue(v));
        w.put(1, 0);
        [10, 8].into_iter().for_each(|v| w.ue(v));
        // frames only, direct inference, no cropping, no usability information; stop bit
        w.put(5, 0b11001);
        let mut plain = vec![0x67];
        escape(&mut plain, &w.out);
        let before = sps_of_nal(&plain).unwrap();
        assert!(!before.bitstream_restriction);
        let mut set = plain;
        for (reorder, frames, level) in [(2, 4, 30), (0, 1, 30), (3, 9, 40)] {
            set = with_room(&set, Room { reorder, frames, level }).unwrap();
            let s = sps_of_nal(&set).unwrap();
            assert!(s.bitstream_restriction);
            assert_eq!((s.num_reorder_frames, s.max_dec_frame_buffering), (reorder, frames));
            assert_eq!((s.width(), s.height(), s.max_num_ref_frames), (176, 144, 1));
            assert_eq!(s.level_idc, if level == 40 { 40 } else { 30 });
        }
    }

    #[test]
    fn a_buffering_period_goes_and_the_rest_stays() {
        assert_eq!(without_buffering_period(&[6, 0, 1, 0x80, 0x80]), None);
        assert_eq!(without_buffering_period(&[6, 5, 1, 9, 0x80]), Some(vec![6, 5, 1, 9, 0x80]));
        assert_eq!(without_buffering_period(&[6, 0, 1, 0x80, 6, 1, 0x84, 0x80]), Some(vec![6, 6, 1, 0x84, 0x80]));
    }
}
