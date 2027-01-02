//! The parameter sets of a coded stream as NAL units, by their numbers, and how to give them
//! other numbers (H.265 clauses 7.3.2.1 to 7.3.2.3 and 7.3.6.1): for streams that are made of the
//! pictures of several encoders, all of which call their first set 0. The numbers are in the
//! sets, in every slice segment header and in two messages; nothing of what makes up a picture
//! changes.
use crate::ps::{skip_ptl, Pps, Sps};
use crate::slice::SliceHeader;
use fffmpeg_core::bits::{BitReader, BitWriter};
use fffmpeg_core::h26x::unescape_rbsp;
use fffmpeg_core::{Error, Result};
use std::collections::BTreeMap;

pub const VPS: u8 = 32;
pub const SPS: u8 = 33;
pub const PPS: u8 = 34;
pub const SEI: u8 = 39;

/// `nal_unit_type`
pub fn kind(nal: &[u8]) -> u8 {
    nal.first().map_or(63, |b| b >> 1 & 63)
}

/// `nuh_layer_id`: not 0 in the further views, sizes and alpha planes of a stream with several.
pub fn layer(nal: &[u8]) -> u8 {
    match nal {
        [a, b, ..] => (a & 1) << 5 | b >> 3,
        _ => 0,
    }
}

/// What the sets of one stream should say alike: how many pictures decoders keep and how many
/// overtake others at most, for the highest sub-layer, and the twelve bytes of the general profile,
/// tier and level.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Room {
    pub pictures: usize,
    pub reorder: usize,
    pub profile: [u8; 12],
}

impl Room {
    /// What holds for streams with either.
    pub fn join(self, o: Room) -> Room {
        let (a, b) = (self.profile, o.profile);
        // what each of them keeps to; the profile with more, the high tier if one has it, the higher level
        let mut profile: [u8; 12] = std::array::from_fn(|i| a[i] & b[i]);
        profile[0] = (a[0] | b[0]) & 0x20 | (a[0] & 31).max(b[0] & 31);
        profile[11] = a[11].max(b[11]);
        Room { pictures: self.pictures.max(o.pictures), reorder: self.reorder.max(o.reorder), profile }
    }
}

/// The type and the number of a parameter set.
pub fn number(nal: &[u8]) -> Result<(u8, u8)> {
    let short = || Error::invalid("hevc: truncated parameter set");
    let head = unescape_rbsp(nal.get(2..nal.len().min(1024)).ok_or_else(short)?);
    let first = *head.first().ok_or_else(short)?;
    match kind(nal) {
        VPS => Ok((VPS, first >> 4)),
        SPS => {
            let r = &mut BitReader::new(&head);
            r.skip(4);
            let sub_layers = r.read(3)? + 1;
            r.skip(1);
            skip_ptl(r, sub_layers)?;
            Ok((SPS, u8::try_from(r.read_ue()?).ok().filter(|n| *n < 16).ok_or_else(short)?))
        }
        PPS => Ok((PPS, u8::try_from(BitReader::new(&head).read_ue()?).ok().filter(|n| *n < 64).ok_or_else(short)?)),
        _ => Err(Error::invalid("hevc: not a parameter set")),
    }
}

/// The number of the PPS that a slice segment names.
pub fn pps_of_slice(nal: &[u8]) -> Option<u8> {
    let head = unescape_rbsp(nal.get(2..nal.len().min(16))?);
    SliceHeader::start(&mut BitReader::new(&head), kind(nal)).ok().map(|s| s.2)
}

/// The sets a decoder has, by type and number.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Sets(BTreeMap<(u8, u8), Vec<u8>>);

impl Sets {
    /// Takes a set, in the place of one with its number. Was there none that is the same?
    pub fn add(&mut self, nal: &[u8]) -> Result<bool> {
        let n = number(nal)?;
        if self.0.get(&n).is_some_and(|k| k == nal) {
            return Ok(false);
        }
        match n.0 {
            SPS => drop(Sps::parse(&unescape_rbsp(&nal[2..]))?),
            PPS => drop(Pps::parse(&unescape_rbsp(&nal[2..]))?),
            _ => {}
        }
        self.0.insert(n, nal.to_vec());
        Ok(true)
    }

    /// The video sets, then those of sequences, then those of pictures.
    pub fn nals(&self) -> impl Iterator<Item = &Vec<u8>> {
        self.0.values()
    }

    pub fn has(&self, kind: u8, number: u8) -> bool {
        self.0.contains_key(&(kind, number))
    }

    /// What the sets of sequences say, together.
    pub fn room(&self) -> Option<Room> {
        let of = |n: &Vec<u8>| {
            let data = unescape_rbsp(&n[2..]);
            let s = Sps::parse(&data).ok()?;
            let profile = data.get(1..13)?.try_into().ok()?;
            Some(Room { pictures: s.max_dec_pic_buffering, reorder: s.max_num_reorder, profile })
        };
        self.0.iter().filter(|(k, _)| k.0 == SPS).filter_map(|(_, n)| of(n)).reduce(Room::join)
    }

    pub fn all_sps(&self) -> impl Iterator<Item = Sps> + '_ {
        self.0.iter().filter(|(k, _)| k.0 == SPS).filter_map(|(_, n)| Sps::parse(&unescape_rbsp(&n[2..])).ok())
    }

    /// Numbers that no set has: of a VPS, an SPS and a PPS.
    pub fn free(&self) -> Option<[u8; 3]> {
        let of = |kind: u8, most: u8| (0..most).find(|n| !self.has(kind, *n));
        Some([of(VPS, 16)?, of(SPS, 16)?, of(PPS, 64)?])
    }
}

/// Appends a payload, in which no three bytes look like a start code then.
fn escape(out: &mut Vec<u8>, payload: &[u8]) {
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
        out.push(3);
    }
}

/// How many bytes of `payload` hold its first `n` without emulation prevention.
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

/// Copies the bits `from..to` of `src`.
fn copy(w: &mut BitWriter, src: &[u8], from: usize, to: usize) {
    let r = &mut BitReader::new(src);
    r.seek_bits(from);
    let mut left = to.saturating_sub(from);
    while left > 0 {
        let n = left.min(24);
        let Ok(v) = r.read(n as u32) else { return };
        w.put(n as u32, v);
        left -= n;
    }
}

/// Where the last bit that is set is: the one that ends the data.
fn stop_bit(data: &[u8]) -> usize {
    data.iter().rposition(|b| *b != 0).map_or(0, |i| i * 8 + 7 - data[i].trailing_zeros() as usize)
}

fn finish(head: &[u8], mut w: BitWriter) -> Vec<u8> {
    w.put_bit(true);
    let mut out = head[..2].to_vec();
    escape(&mut out, &w.finish());
    out
}

/// A supplementary message NAL unit with the messages that `keep` takes, by type and payload. `None`: nothing
/// is left.
pub fn messages(nal: &[u8], keep: &dyn Fn(u32, &[u8]) -> bool) -> Option<Vec<u8>> {
    let data = unescape_rbsp(nal.get(2..)?);
    let (mut at, mut kept, mut dropped) = (0, Vec::new(), false);
    // (two bytes of a message at least, and the bit that ends the unit)
    while at + 2 < data.len() {
        let start = at;
        let mut head = [0usize; 2];
        for v in &mut head {
            loop {
                let b = *data.get(at)?;
                at += 1;
                *v += b as usize;
                if b != 0xff {
                    break;
                }
            }
        }
        let payload = data.get(at..at + head[1])?;
        at += head[1];
        if keep(head[0] as u32, payload) {
            kept.extend_from_slice(&data[start..at]);
        } else {
            dropped = true;
        }
    }
    if kept.is_empty() {
        return None;
    }
    if !dropped {
        return Some(nal.to_vec());
    }
    kept.push(0x80);
    let mut out = nal[..2].to_vec();
    escape(&mut out, &kept);
    Some(out)
}

/// A VPS or an SPS that asks for at least this much room, and says this profile and level.
fn with_room(nal: &[u8], room: Room) -> Result<Vec<u8>> {
    let mut data = unescape_rbsp(&nal[2..]);
    // the fixed part, and where the highest number of sub-layers is
    let (fixed, at) = if kind(nal) == VPS { (32, 12) } else { (8, 4) };
    let short = || Error::invalid("hevc: truncated parameter set");
    let ptl = data.get_mut(fixed / 8..fixed / 8 + 12).ok_or_else(short)?;
    ptl.copy_from_slice(&room.profile);
    let r = &mut BitReader::new(&data);
    r.seek_bits(at);
    let sub_layers = r.read(3)? + 1;
    r.seek_bits(fixed);
    skip_ptl(r, sub_layers)?;
    if kind(nal) == SPS {
        r.read_ue()?;
        if r.read_ue()? == 3 {
            r.skip(1);
        }
        r.read_ue()?;
        r.read_ue()?;
        if r.read_bit()? {
            for _ in 0..4 {
                r.read_ue()?;
            }
        }
        for _ in 0..3 {
            r.read_ue()?;
        }
    }
    let mut w = BitWriter::new();
    copy(&mut w, &data, 0, r.position());
    let all = r.read_bit()?;
    w.put_bit(all);
    for _ in 0..if all { sub_layers } else { 1 } {
        w.put_ue(r.read_ue()?.max(room.pictures as u32 - 1));
        w.put_ue(r.read_ue()?.max(room.reorder as u32));
        w.put_ue(r.read_ue()?);
    }
    copy(&mut w, &data, r.position(), stop_bit(&data));
    Ok(finish(nal, w))
}

/// What the numbers of a stream's sets become.
#[derive(Clone, Default)]
pub struct Renumber {
    vps: BTreeMap<u8, u8>,
    sps: BTreeMap<u8, (u8, Sps)>,
    pps: BTreeMap<u8, (u8, Pps)>,
    room: Option<Room>,
    /// The header that dependent segments go on with.
    last: Option<SliceHeader>,
}

impl Renumber {
    /// The sets of the stream and their new numbers, and what all of them have to say about the buffers.
    pub fn new(sets: &[(Vec<u8>, u8)], room: Option<Room>) -> Result<Renumber> {
        let mut r = Renumber { room, ..Renumber::default() };
        for (nal, to) in sets {
            let (kind, from) = number(nal)?;
            let data = unescape_rbsp(&nal[2..]);
            match kind {
                VPS => drop(r.vps.insert(from, *to)),
                SPS => drop(r.sps.insert(from, (*to, Sps::parse(&data)?))),
                _ => drop(r.pps.insert(from, (*to, Pps::parse(&data)?))),
            }
        }
        Ok(r)
    }

    /// A NAL unit of the stream with the new numbers. `None`: it goes (a message that is about sets by
    /// their numbers and nothing else).
    pub fn nal(&mut self, nal: &[u8]) -> Result<Option<Vec<u8>>> {
        let keeps = self.vps.iter().all(|v| v.0 == v.1)
            && self.sps.iter().all(|s| *s.0 == s.1 .0)
            && self.pps.iter().all(|p| *p.0 == p.1 .0);
        if keeps && !matches!(kind(nal), VPS | SPS) {
            return Ok(Some(nal.to_vec()));
        }
        let unknown = || Error::invalid("H.265: a slice or set names a parameter set that is not known");
        Ok(Some(match kind(nal) {
            0..=31 => self.slice(nal)?,
            k @ (VPS | SPS) => {
                let from = number(nal)?.1;
                let data = unescape_rbsp(&nal[2..]);
                let r = &mut BitReader::new(&data);
                let vps = *self.vps.get(&(r.read(4)? as u8)).ok_or_else(unknown)?;
                let mut w = BitWriter::new();
                w.put(4, vps as u32);
                if k == SPS {
                    let sub_layers = r.read(3)? + 1;
                    r.skip(1);
                    skip_ptl(r, sub_layers)?;
                    copy(&mut w, &data, 4, r.position());
                    r.read_ue()?;
                    w.put_ue(self.sps.get(&from).ok_or_else(unknown)?.0 as u32);
                }
                copy(&mut w, &data, r.position(), stop_bit(&data));
                let nal = finish(nal, w);
                match self.room {
                    Some(r) => with_room(&nal, r)?,
                    None => nal,
                }
            }
            PPS => {
                let data = unescape_rbsp(&nal[2..]);
                let r = &mut BitReader::new(&data);
                let (pps, sps) = (r.read_ue()? as u8, r.read_ue()? as u8);
                let mut w = BitWriter::new();
                w.put_ue(self.pps.get(&pps).ok_or_else(unknown)?.0 as u32);
                w.put_ue(self.sps.get(&sps).ok_or_else(unknown)?.0 as u32);
                copy(&mut w, &data, r.position(), stop_bit(&data));
                finish(nal, w)
            }
            // (buffering period, active parameter sets)
            SEI => return Ok(messages(nal, &|k, _| !matches!(k, 0 | 129))),
            _ => nal.to_vec(),
        }))
    }

    fn slice(&mut self, nal: &[u8]) -> Result<Vec<u8>> {
        let unknown = || Error::invalid("H.265: a slice names a parameter set that is not known");
        let data = unescape_rbsp(nal.get(2..).ok_or_else(unknown)?);
        let (_, _, id) = SliceHeader::start(&mut BitReader::new(&data), kind(nal))?;
        let (to, pps) = self.pps.get(&id).ok_or_else(unknown)?;
        let sps = &self.sps.get(&pps.sps_id).ok_or_else(unknown)?.1;
        let header = SliceHeader::parse(&data, kind(nal), sps, pps, self.last.as_ref())?;
        let begin = 1 + (16..=23).contains(&kind(nal)) as usize;
        let r = &mut BitReader::new(&data);
        r.seek_bits(begin);
        r.read_ue()?;
        let mut w = BitWriter::new();
        copy(&mut w, &data, 0, begin);
        w.put_ue(*to as u32);
        copy(&mut w, &data, r.position(), stop_bit(&data[..header.data_offset]));
        // The data begins on a byte, and the header does not end in a zero: the rest stays as it is.
        let mut out = finish(nal, w);
        out.extend_from_slice(&nal[2 + escaped_len(&nal[2..], header.data_offset)..]);
        self.last = Some(header);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_are_copied_from_any_position() {
        let src: Vec<u8> = (0..40u32).map(|i| (i * 73 + 11) as u8).collect();
        let bit = |b: &[u8], i: usize| b[i / 8] >> (7 - i % 8) & 1;
        for lead in 0..9u32 {
            for (from, to) in [(0, 0), (0, 1), (3, 30), (7, 319), (5, 320)] {
                let mut w = BitWriter::new();
                w.put(lead, 0);
                copy(&mut w, &src, from, to);
                w.put_bit(true);
                let out = w.finish();
                assert!((0..to - from).all(|i| bit(&out, lead as usize + i) == bit(&src, from + i)));
                assert_eq!(stop_bit(&out), lead as usize + to - from);
            }
        }
    }

    #[test]
    fn messages_are_chosen() {
        let nal = [78, 1, 0, 1, 0x80, 137, 2, 7, 8, 0x80];
        assert_eq!(messages(&nal, &|_, _| true), Some(nal.to_vec()));
        assert_eq!(messages(&nal, &|k, _| k == 137), Some(vec![78, 1, 137, 2, 7, 8, 0x80]));
        assert_eq!(messages(&nal, &|k, p| k == 137 && p == [7]), None);
        for n in 0..nal.len() {
            messages(&nal[..n], &|_, _| false);
        }
    }
}
