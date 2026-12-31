//! What a stream says about itself before anything is decoded: its parameter sets and the
//! first fields of its slice headers (ITU-T H.264 clauses 7.3.2.1, 7.3.2.2 and 7.3.3).
//!
//! This is what a cut that copies pictures has to know: where a picture can be the first one
//! of a stream (an IDR picture), which sets its slices name, and which numbers are still free
//! for the sets of the pictures that are coded anew.
use crate::bits::{BitReader, PADDING};
use crate::ps::{parse_sps, Sps};
use fffmpeg_core::{Error, Result};
use std::collections::BTreeMap;

/// The payload of a NAL unit (behind its header byte) without emulation prevention bytes,
/// at most `limit` bytes of it, followed by what the bit reader wants behind its data.
pub(crate) fn rbsp(payload: &[u8], limit: usize) -> (Vec<u8>, usize) {
    let mut out = Vec::with_capacity(payload.len().min(limit) + PADDING);
    let mut zeros = 0;
    for &b in payload {
        if out.len() >= limit {
            break;
        }
        if zeros >= 2 && b == 3 {
            zeros = 0;
            continue;
        }
        zeros = if b == 0 { zeros + 1 } else { 0 };
        out.push(b);
    }
    let len = out.len();
    out.resize(len + PADDING, 0);
    (out, len)
}

/// Parse a sequence parameter set NAL unit (with its header byte).
pub fn sps_of_nal(nal: &[u8]) -> Result<Sps> {
    if nal.len() < 4 || nal[0] & 0x1f != 7 {
        return Err(Error::invalid("not an H.264 sequence parameter set"));
    }
    let (buf, len) = rbsp(&nal[1..], usize::MAX);
    // SAFETY: `buf` holds `len` bytes of data and `PADDING` more, and outlives the reader.
    let mut br = unsafe { BitReader::new(buf.as_ptr(), len) };
    parse_sps(&mut br)
}

/// `pic_parameter_set_id` and `seq_parameter_set_id` of a picture parameter set NAL unit.
pub fn pps_ids(nal: &[u8]) -> Option<(u32, u32)> {
    if nal.len() < 2 || nal[0] & 0x1f != 8 {
        return None;
    }
    let (buf, len) = rbsp(&nal[1..], 16);
    // SAFETY: as in `sps_of_nal`.
    let mut br = unsafe { BitReader::new(buf.as_ptr(), len) };
    let ids = (br.ue(), br.ue());
    (!br.overrun() && ids.0 <= 255 && ids.1 <= 31).then_some(ids)
}

/// `recovery_frame_cnt` of the recovery point message in a supplemental enhancement
/// information NAL unit (D.1.8), if there is one.
pub fn recovery_frames(nal: &[u8]) -> Option<u32> {
    if nal.first()? & 0x1f != 6 {
        return None;
    }
    let (buf, len) = rbsp(&nal[1..], usize::MAX);
    let mut at = 0;
    // (the last byte holds the stop bit)
    while at + 2 < len {
        let mut head = [0usize; 2];
        for v in &mut head {
            loop {
                let b = *buf[..len].get(at)?;
                at += 1;
                *v += b as usize;
                if b != 0xff {
                    break;
                }
            }
        }
        if head[0] == 6 && at < len {
            // SAFETY: as in `sps_of_nal`; the range ends in front of the padding.
            let mut br = unsafe { BitReader::new(buf.as_ptr().add(at), len - at) };
            let n = br.ue();
            return (!br.overrun()).then_some(n);
        }
        at += head[1];
    }
    None
}

/// The start of a slice header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SliceStart {
    pub first_mb: u32,
    /// 0 P, 1 B, 2 I, 3 SP, 4 SI.
    pub slice_type: u32,
    pub pps_id: u32,
    pub frame_num: u32,
    /// A field of a frame (`field_pic_flag`).
    pub field: bool,
    /// Of the slices of an IDR picture.
    pub idr_pic_id: Option<u32>,
    pub nal_ref_idc: u8,
}

/// How a parameter set that arrives relates to the ones known.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arrival {
    /// The first set with this number.
    New,
    /// Byte for byte the set that is known under this number.
    Same,
    /// Another set takes the number over.
    Replaces,
    /// Not a parameter set, or one that cannot be read.
    Unreadable,
}

/// The parameter sets of a stream by their numbers.
#[derive(Default)]
pub struct Sets {
    sps: BTreeMap<u32, (Vec<u8>, Sps)>,
    /// NAL unit and the number of its sequence parameter set.
    pps: BTreeMap<u32, (Vec<u8>, u32)>,
}

impl Sets {
    pub fn new() -> Sets {
        Sets::default()
    }

    /// Take in a sequence or picture parameter set NAL unit (with its header byte).
    pub fn add(&mut self, nal: &[u8]) -> Arrival {
        match nal.first().map(|b| b & 0x1f) {
            Some(7) => {
                let Ok(sps) = sps_of_nal(nal) else { return Arrival::Unreadable };
                let id = sps.id as u32;
                match self.sps.get(&id) {
                    Some((known, _)) if known == nal => Arrival::Same,
                    Some(_) => {
                        self.sps.insert(id, (nal.to_vec(), sps));
                        Arrival::Replaces
                    }
                    None => {
                        self.sps.insert(id, (nal.to_vec(), sps));
                        Arrival::New
                    }
                }
            }
            Some(8) => {
                let Some((id, sps_id)) = pps_ids(nal) else { return Arrival::Unreadable };
                match self.pps.get(&id) {
                    Some((known, _)) if known == nal => Arrival::Same,
                    Some(_) => {
                        self.pps.insert(id, (nal.to_vec(), sps_id));
                        Arrival::Replaces
                    }
                    None => {
                        self.pps.insert(id, (nal.to_vec(), sps_id));
                        Arrival::New
                    }
                }
            }
            _ => Arrival::Unreadable,
        }
    }

    /// Every set as it was taken in, sequence parameter sets first.
    pub fn nals(&self) -> Vec<Vec<u8>> {
        self.sps.values().map(|s| s.0.clone()).chain(self.pps.values().map(|s| s.0.clone())).collect()
    }

    pub fn sps(&self, id: u32) -> Option<&Sps> {
        self.sps.get(&id).map(|s| &s.1)
    }

    /// The sequence parameter set a picture parameter set belongs to.
    pub fn sps_of_pps(&self, pps_id: u32) -> Option<&Sps> {
        self.sps(self.pps.get(&pps_id)?.1)
    }

    pub fn all_sps(&self) -> impl Iterator<Item = &Sps> {
        self.sps.values().map(|s| &s.1)
    }

    pub fn sps_nals(&self) -> impl Iterator<Item = &[u8]> {
        self.sps.values().map(|s| &s.0[..])
    }

    pub fn pps_nals(&self) -> impl Iterator<Item = &[u8]> {
        self.pps.values().map(|s| &s.0[..])
    }

    /// The lowest numbers no set has: for a sequence and for a picture parameter set.
    pub fn free_ids(&self) -> Option<(u32, u32)> {
        let sps = (0..32).find(|i| !self.sps.contains_key(i))?;
        let pps = (0..256).find(|i| !self.pps.contains_key(i))?;
        Some((sps, pps))
    }

    /// Read the start of the header of a slice NAL unit (type 1 or 5, with its header byte).
    /// `None`: not a slice, or one of a set that is not known.
    pub fn slice_start(&self, nal: &[u8]) -> Option<SliceStart> {
        let kind = nal.first()? & 0x1f;
        if kind != 1 && kind != 5 {
            return None;
        }
        let (buf, len) = rbsp(&nal[1..], 48);
        // SAFETY: as in `sps_of_nal`.
        let mut br = unsafe { BitReader::new(buf.as_ptr(), len) };
        let first_mb = br.ue();
        let slice_type = br.ue();
        let pps_id = br.ue();
        if slice_type > 9 || pps_id > 255 {
            return None;
        }
        let sps = self.sps_of_pps(pps_id)?;
        let frame_num = br.read(sps.log2_max_frame_num);
        let field = !sps.frame_mbs_only && br.read1() != 0;
        if field {
            br.read1();
        }
        let idr_pic_id = (kind == 5).then(|| br.ue());
        (!br.overrun()).then_some(SliceStart {
            first_mb,
            slice_type: slice_type % 5,
            pps_id,
            frame_num,
            field,
            idr_pic_id,
            nal_ref_idc: nal[0] >> 5 & 3,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovery_point_message_is_found() {
        // user data of 3 bytes, then a recovery point 5 pictures on
        assert_eq!(recovery_frames(&[6, 5, 3, 1, 2, 3, 6, 2, 0x30, 0x40, 0x80]), Some(5));
        assert_eq!(recovery_frames(&[6, 6, 1, 0x84, 0x80]), Some(0));
        assert_eq!(recovery_frames(&[6, 5, 3, 1, 2, 3, 0x80]), None);
        assert_eq!(recovery_frames(&[6, 6]), None);
        assert_eq!(recovery_frames(&[6, 5, 0xff, 0xff]), None);
        assert_eq!(recovery_frames(&[]), None);
    }
}
