//! Fragmented MP4 for the segmenting muxers (HLS `fmp4`, DASH): an initialization segment
//! (`ftyp` + `moov`) and media segments (`styp` + `sidx` + `moof` + `mdat`), produced with
//! the MP4 muxer in `frag_custom` mode.
use fffmpeg_core::{Error, Metadata, Options, Packet, Result, Stream};

/// Top-level (or child) boxes of `data`: `(type, start, payload start, end)`.
pub(crate) fn boxes(data: &[u8]) -> Vec<([u8; 4], usize, usize, usize)> {
    let mut v = Vec::new();
    let mut at = 0usize;
    while at + 8 <= data.len() {
        let size32 = u32::from_be_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]) as u64;
        let kind = [data[at + 4], data[at + 5], data[at + 6], data[at + 7]];
        let (size, hdr) = match size32 {
            1 if at + 16 <= data.len() => (u64::from_be_bytes(data[at + 8..at + 16].try_into().unwrap()), 16),
            0 => ((data.len() - at) as u64, 8),
            n => (n, 8),
        };
        if size < hdr as u64 || size > (data.len() - at) as u64 {
            break;
        }
        v.push((kind, at, at + hdr, at + size as usize));
        at += size as usize;
    }
    v
}

fn child<'a>(data: &'a [u8], kind: &[u8; 4]) -> Option<&'a [u8]> {
    boxes(data).into_iter().find(|b| &b.0 == kind).map(|b| &data[b.2..b.3])
}

fn be32(b: &[u8], at: usize) -> Option<u32> {
    b.get(at..at + 4).map(|s| u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

/// `(track id, media time scale)` of every track of a `moov` payload.
pub(crate) fn track_timescales(moov: &[u8]) -> Vec<(u32, u32)> {
    let mut v = Vec::new();
    for b in boxes(moov).into_iter().filter(|b| &b.0 == b"trak") {
        let trak = &moov[b.2..b.3];
        let id = child(trak, b"tkhd")
            .and_then(|t| if t.first() == Some(&1) { be32(t, 20) } else { be32(t, 12) })
            .unwrap_or(0);
        let ts = child(trak, b"mdia")
            .and_then(|m| child(m, b"mdhd"))
            .and_then(|m| if m.first() == Some(&1) { be32(m, 20) } else { be32(m, 12) })
            .unwrap_or(0);
        v.push((id, ts));
    }
    v
}

/// `(track id, total sample duration)` of every track fragment of a `moof` payload.
pub(crate) fn fragment_durations(moof: &[u8]) -> Vec<(u32, u64)> {
    let mut v = Vec::new();
    for b in boxes(moof).into_iter().filter(|b| &b.0 == b"traf") {
        let traf = &moof[b.2..b.3];
        let Some(tfhd) = child(traf, b"tfhd") else { continue };
        let flags = be32(tfhd, 0).unwrap_or(0) & 0xFF_FFFF;
        let id = be32(tfhd, 4).unwrap_or(0);
        let mut at = 8;
        if flags & 0x1 != 0 {
            at += 8;
        }
        if flags & 0x2 != 0 {
            at += 4;
        }
        let default_dur = if flags & 0x8 != 0 { be32(tfhd, at).unwrap_or(0) } else { 0 };
        let mut total = 0u64;
        for t in boxes(traf).into_iter().filter(|t| &t.0 == b"trun") {
            let trun = &traf[t.2..t.3];
            let tf = be32(trun, 0).unwrap_or(0) & 0xFF_FFFF;
            let n = be32(trun, 4).unwrap_or(0) as usize;
            let mut at = 8 + if tf & 0x1 != 0 { 4 } else { 0 } + if tf & 0x4 != 0 { 4 } else { 0 };
            let per = [0x100u32, 0x200, 0x400, 0x800].iter().filter(|f| tf & **f != 0).count() * 4;
            if tf & 0x100 == 0 {
                total += default_dur as u64 * n as u64;
                continue;
            }
            for _ in 0..n {
                let Some(d) = be32(trun, at) else { break };
                total += d as u64;
                at += per;
            }
        }
        v.push((id, total));
    }
    v
}

fn put_box(out: &mut Vec<u8>, kind: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&(payload.len() as u32 + 8).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(payload);
}

/// One `sidx` (version 1) describing a single subsegment.
fn sidx(
    track: u32,
    timescale: u32,
    earliest: u64,
    first_offset: u64,
    size: u32,
    duration: u32,
    starts: bool,
) -> Vec<u8> {
    let mut p = Vec::with_capacity(44);
    p.extend_from_slice(&[1, 0, 0, 0]);
    p.extend_from_slice(&track.to_be_bytes());
    p.extend_from_slice(&timescale.to_be_bytes());
    p.extend_from_slice(&earliest.to_be_bytes());
    p.extend_from_slice(&first_offset.to_be_bytes());
    p.extend_from_slice(&[0, 0, 0, 1]);
    p.extend_from_slice(&(size & 0x7FFF_FFFF).to_be_bytes());
    p.extend_from_slice(&duration.to_be_bytes());
    // whether it starts with a stream access point
    p.extend_from_slice(&(u32::from(starts) << 31).to_be_bytes());
    let mut b = Vec::with_capacity(52);
    put_box(&mut b, b"sidx", &p);
    b
}

/// The beginning of a media segment.
pub(crate) const STYP: &[u8] = b"\0\0\0\x18stypmsdh\0\0\0\0msdhmsix";

/// The index at the beginning of a file with all segments: length in bytes, duration of each.
pub(crate) fn global_sidx(timescale: u32, earliest: u64, segments: &[(u32, u32)]) -> Vec<u8> {
    let mut p = vec![1, 0, 0, 0, 0, 0, 0, 1];
    p.extend_from_slice(&timescale.to_be_bytes());
    p.extend_from_slice(&earliest.to_be_bytes());
    p.extend_from_slice(&[0; 10]);
    p.extend_from_slice(&(segments.len() as u16).to_be_bytes());
    for (size, duration) in segments {
        p.extend_from_slice(&(size & 0x7FFF_FFFF).to_be_bytes());
        p.extend_from_slice(&duration.to_be_bytes());
        p.extend_from_slice(&0x8000_0000u32.to_be_bytes());
    }
    let mut b = Vec::with_capacity(p.len() + 8);
    put_box(&mut b, b"sidx", &p);
    b
}

/// When the picture with the time `media` was there, by the clock (`prft`, ISO 14496-12, 8.16.5).
pub(crate) fn prft(track: u32, unix_us: i64, media: u64) -> Vec<u8> {
    let us = unix_us.max(0) as u64;
    let ntp = ((us / 1_000_000 + 2_208_988_800) << 32) | (((us % 1_000_000) << 32) / 1_000_000);
    // (24: a time of capture that all fragments mean the same way)
    let mut p = vec![1, 0, 0, 24];
    p.extend_from_slice(&track.to_be_bytes());
    p.extend_from_slice(&ntp.to_be_bytes());
    p.extend_from_slice(&media.to_be_bytes());
    let mut b = Vec::with_capacity(32);
    put_box(&mut b, b"prft", &p);
    b
}

/// A media segment produced by [`FragWriter::flush`].
pub(crate) struct Fragment {
    /// `styp` + `sidx`... + `moof` + `mdat`; empty when nothing was buffered.
    pub data: Vec<u8>,
}

#[cfg(feature = "mp4")]
pub(crate) struct FragWriter {
    /// One file with an index of all segments: that has the brand `dash`.
    pub dash: bool,
    mux: fffmpeg_mp4::mux::Mp4Muxer,
    init: Option<Vec<u8>>,
    timescales: Vec<(u32, u32)>,
    /// The earliest presentation time of each stream since the last flush.
    first_pts: Vec<Option<(i64, fffmpeg_core::Rational)>>,
}

#[cfg(feature = "mp4")]
impl FragWriter {
    pub fn new(streams: &[Stream], metadata: &Metadata, extra: &Options) -> Result<FragWriter> {
        use fffmpeg_core::{Muxer, Output};
        let mut opts = extra.clone();
        let user = opts.get("movflags").unwrap_or("").to_string();
        opts.set("movflags", format!("frag_custom+delay_moov+default_base_moof+skip_trailer+{user}"));
        let mut mux = fffmpeg_mp4::mux::Mp4Muxer::new(Output::memory(), &opts)?;
        mux.write_header(streams, metadata)?;
        Ok(FragWriter { dash: false, mux, init: None, timescales: Vec::new(), first_pts: vec![None; streams.len()] })
    }

    pub fn write_packet(&mut self, pkt: &Packet) -> Result<()> {
        use fffmpeg_core::Muxer;
        if let (Some(slot), Some(pts)) = (self.first_pts.get_mut(pkt.stream_index), pkt.pts_or_dts()) {
            if slot.is_none_or(|(first, tb)| tb == pkt.time_base && pts < first) {
                *slot = Some((pts, pkt.time_base));
            }
        }
        self.mux.write_packet(pkt)
    }

    /// The initialization segment, once the first fragment has been flushed.
    pub fn init_segment(&self) -> Option<&[u8]> {
        self.init.as_deref()
    }

    /// End the current fragment and return it as a media segment.
    pub fn flush(&mut self) -> Result<Fragment> {
        let data = self.fragment(true, true)?;
        Ok(Fragment { data: if data.is_empty() { data } else { [STYP, &data].concat() } })
    }

    /// End the current fragment and return it (`moof` + `mdat`), with an index (`sidx`) in front of
    /// it if asked for. `starts`: a decoder can begin there. Empty when nothing was buffered.
    pub fn fragment(&mut self, index: bool, starts: bool) -> Result<Vec<u8>> {
        use fffmpeg_core::Output;
        self.mux.end_fragment()?;
        let raw = self.mux.replace_output(Output::memory()).into_memory().unwrap_or_default();
        let top = boxes(&raw);
        let mut media_start = raw.len();
        for (kind, start, payload, end) in &top {
            match kind {
                b"moov" if self.init.is_none() => {
                    let mut init = Vec::with_capacity(28 + end - start);
                    let brands: &[u8] =
                        if self.dash { b"iso5\0\0\x02\0iso5iso6mp41dash" } else { b"iso5\0\0\x02\0iso5iso6mp41" };
                    put_box(&mut init, b"ftyp", brands);
                    init.extend_from_slice(&raw[*start..*end]);
                    self.timescales = track_timescales(&raw[*payload..*end]);
                    self.init = Some(init);
                }
                b"moof" => {
                    media_start = *start;
                    break;
                }
                _ => {}
            }
        }
        let n_streams = self.first_pts.len();
        let first_pts = std::mem::replace(&mut self.first_pts, vec![None; n_streams]);
        if media_start >= raw.len() {
            return Ok(Vec::new());
        }
        if self.init.is_none() {
            return Err(Error::invalid("fmp4: the MP4 muxer produced a fragment without a movie header"));
        }
        let media = &raw[media_start..];
        if media.len() > i32::MAX as usize {
            return Err(Error::invalid("fmp4: segment larger than 2 GiB"));
        }
        let moof = boxes(media).into_iter().find(|b| &b.0 == b"moof");
        let durations = moof.map(|b| fragment_durations(&media[b.2..b.3])).unwrap_or_default();
        // Track ids are handed out in stream order.
        let mut ids: Vec<u32> = self.timescales.iter().map(|t| t.0).collect();
        ids.sort_unstable();
        let mut out = Vec::with_capacity(media.len() + durations.len() * 52);
        let n = if index { durations.len() } else { 0 };
        for (i, (id, dur)) in durations.iter().take(n).enumerate() {
            let timescale = self.timescales.iter().find(|t| t.0 == *id).map_or(0, |t| t.1);
            let stream = ids.iter().position(|x| x == id).unwrap_or(usize::MAX);
            let earliest = match first_pts.get(stream).copied().flatten() {
                Some((pts, tb)) if timescale > 0 => {
                    fffmpeg_core::rescale(pts, tb, fffmpeg_core::Rational::new(1, timescale as i64)).max(0) as u64
                }
                _ => 0,
            };
            let first_offset = 52 * (n - 1 - i) as u64;
            out.extend_from_slice(&sidx(
                *id,
                timescale,
                earliest,
                first_offset,
                media.len() as u32,
                (*dur).min(u32::MAX as u64) as u32,
                starts,
            ));
        }
        out.extend_from_slice(media);
        Ok(out)
    }
}

#[cfg(not(feature = "mp4"))]
pub(crate) struct FragWriter {
    pub dash: bool,
}

#[cfg(not(feature = "mp4"))]
impl FragWriter {
    pub fn new(_streams: &[Stream], _metadata: &Metadata, _extra: &Options) -> Result<FragWriter> {
        Err(Error::unsupported("fragmented MP4 segments need the 'mp4' feature of this build"))
    }
    pub fn write_packet(&mut self, _pkt: &Packet) -> Result<()> {
        Ok(())
    }
    pub fn init_segment(&self) -> Option<&[u8]> {
        None
    }
    pub fn fragment(&mut self, _index: bool, _starts: bool) -> Result<Vec<u8>> {
        Ok(Vec::new())
    }
    pub fn flush(&mut self) -> Result<Fragment> {
        Ok(Fragment { data: Vec::new() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn box_walk_is_robust() {
        assert!(boxes(&[]).is_empty());
        assert!(boxes(&[0, 0, 0, 4, b'a', b'b', b'c', b'd']).is_empty());
        let mut d = Vec::new();
        put_box(&mut d, b"styp", b"msdh");
        put_box(&mut d, b"free", b"");
        d.extend_from_slice(&[0xFF; 5]);
        let b = boxes(&d);
        assert_eq!(b.len(), 2);
        assert_eq!((&b[0].0, b[0].1, b[0].2, b[0].3), (b"styp", 0, 8, 12));
        assert!(track_timescales(&[1, 2, 3]).is_empty());
        assert!(fragment_durations(&[0; 7]).is_empty());
    }

    #[test]
    fn sidx_layout() {
        let s = sidx(1, 15360, 328, 52, 212972, 61440, true);
        assert_eq!(s.len(), 52);
        assert_eq!(&s[4..8], b"sidx");
        assert_eq!(&s[44..52], &[0x00, 0x00, 0xF0, 0x00, 0x80, 0, 0, 0]);
    }
}
