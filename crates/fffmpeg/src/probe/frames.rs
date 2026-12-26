//! Packets as ffprobe shows them (side data, discard flags) and the frames a decoder makes
//! of them. The frame fields ffprobe prints (timestamps, picture type, sample counts, side
//! data) follow from the packet headers, so the streams are not decoded: frames are derived
//! packet by packet, with the reordering delay of ffmpeg's decoders.
use super::h264;
use super::info::{SideData, StreamInfo};
use fffmpeg_core::{CodecId, MediaType, Packet};

/// What ffprobe prints about a packet beyond its own fields.
#[derive(Clone, Debug, Default)]
pub struct PacketSide {
    /// `Skip Samples`: (samples to skip at the start, samples to discard at the end).
    pub skip_samples: Option<(i64, i64)>,
    /// The whole packet lies before the start of the stream (`D` flag).
    pub discard: bool,
    pub ts_stream_id: Option<i64>,
    /// Presentation time the demuxer knows where ffmpeg's does not: the order of the frames.
    pub order: Option<i64>,
}

/// Per stream state of the packet reader.
pub struct PacketState {
    format: String,
    first: bool,
    /// Samples still to skip at the start of the stream.
    start_skip: i64,
    last_pos: Option<u64>,
    /// The last presentation times, sorted: ffmpeg derives missing decoding times from them.
    pts_buffer: Vec<Option<i64>>,
    resume_at: Option<i64>,
    sought: bool,
}

const ADTS_RATES: [u32; 13] = [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350];

/// The ADTS header ffmpeg's demuxers leave on an AAC frame of these containers.
fn adts_header(s: &StreamInfo, payload: usize) -> Option<[u8; 7]> {
    let aot: u8 = s.mime.as_deref()?.strip_prefix("mp4a.40.")?.parse().ok()?;
    let aot = if aot == 5 || aot == 29 { 2 } else { aot };
    let rate = ADTS_RATES.iter().position(|r| *r == s.sample_rate)? as u8;
    let len = payload + 7;
    if !(1..=4).contains(&aot) || len >= 1 << 13 || s.channels > 7 {
        return None;
    }
    let ch = s.channels as u8;
    Some([
        0xff,
        0xf1,
        ((aot - 1) << 6) | (rate << 2) | (ch >> 2),
        ((ch & 3) << 6) | (len >> 11) as u8,
        (len >> 3) as u8,
        (((len & 7) as u8) << 5) | 0x1f,
        0xfc,
    ])
}

fn samples_to_ts(samples: i64, s: &StreamInfo) -> i64 {
    if s.sample_rate == 0 || s.time_base.num == 0 {
        return 0;
    }
    // samples / rate / time_base, rounded to nearest
    let num = samples as i128 * s.time_base.den as i128;
    let den = s.sample_rate as i128 * s.time_base.num as i128;
    ((num + den / 2).div_euclid(den)) as i64
}

fn ts_to_samples(ts: i64, s: &StreamInfo) -> i64 {
    if s.time_base.den == 0 {
        return 0;
    }
    let num = ts as i128 * s.time_base.num as i128 * s.sample_rate as i128;
    let den = s.time_base.den as i128;
    ((num + den / 2).div_euclid(den)) as i64
}

impl PacketState {
    pub fn new(s: &StreamInfo, format: &str) -> PacketState {
        PacketState {
            format: format.to_string(),
            first: true,
            start_skip: s.start_skip,
            last_pos: None,
            pts_buffer: vec![None; s.has_b_frames.clamp(0, 16) as usize + 1],
            resume_at: None,
            sought: false,
        }
    }

    /// The demuxer was repositioned to `target` (microseconds).
    pub fn after_seek(&mut self, s: &StreamInfo, target: i64, has_video: bool) {
        // ffmpeg's MOV demuxer primes the decoder again when it resumes with the first sample
        self.sought = true;
        let reprime = self.format.starts_with("mov") && s.media == MediaType::Audio;
        self.first = reprime;
        self.start_skip = if reprime { s.start_skip } else { 0 };
        self.last_pos = None;
        self.pts_buffer.iter_mut().for_each(|t| *t = None);
        // an audio file resumes with the frame that holds the position
        self.resume_at = (!has_video && s.media == MediaType::Audio && s.time_base.is_valid())
            .then(|| (target as i128 * s.time_base.den as i128 / (s.time_base.num as i128 * 1_000_000)) as i64);
    }

    /// Is this packet (already in the stream's time base) before the position sought?
    pub fn before_seek_point(&mut self, p: &Packet) -> bool {
        match (self.resume_at, p.pts) {
            (Some(at), Some(pts)) if pts + p.duration.max(0) <= at => true,
            _ => {
                self.resume_at = None;
                false
            }
        }
    }

    /// The packet as ffmpeg's demuxer delivers it, and its side data.
    pub fn next(&mut self, mut p: Packet, s: &StreamInfo) -> (Packet, PacketSide) {
        let mut side = PacketSide::default();
        if p.time_base.is_valid() && s.time_base.is_valid() && p.time_base != s.time_base {
            p.rescale_ts(s.time_base);
        }
        p.time_base = s.time_base;
        match self.format.as_str() {
            "h264" | "hevc" | "m4v" | "mpegvideo" => {
                side.order = p.pts;
                p.pts = None;
                p.dts = None;
            }
            "avi" => p.pos = p.pos.map(|x| x + 8),
            "yuv4mpegpipe" => p.pos = p.pos.map(|x| x + 6),
            "png_pipe" | "jpeg_pipe" | "bmp_pipe" | "webp_pipe" | "tiff_pipe" | "ppm_pipe" | "pgm_pipe"
            | "pbm_pipe" | "pam_pipe" | "qoi_pipe" => p.pos = p.pos.or(Some(0)),
            "aac" | "mpegts" if s.codec_id == CodecId::Aac => {
                let bare = !(p.data.len() > 2 && p.data[0] == 0xff && p.data[1] & 0xf6 == 0xf0);
                if let (true, Some(h)) = (bare, adts_header(s, p.data.len())) {
                    let mut data = Vec::with_capacity(p.data.len() + 7);
                    data.extend_from_slice(&h);
                    data.extend_from_slice(&p.data);
                    p.data = data;
                }
            }
            _ => {}
        }
        if s.media == MediaType::Video && p.dts.is_none() && p.pts.is_some() {
            // the decoding time of a frame is the presentation time of the frame that
            // leaves the reorder buffer when it enters
            let b = &mut self.pts_buffer;
            b[0] = p.pts;
            let mut i = 0;
            while i + 1 < b.len() && b[i] > b[i + 1] {
                b.swap(i, i + 1);
                i += 1;
            }
            p.dts = b[0];
        }
        if s.media == MediaType::Audio {
            let first = std::mem::replace(&mut self.first, false);
            if first && self.start_skip > 0 && (!self.sought || p.pts.is_some_and(|t| t < 0)) {
                side.skip_samples = Some((self.start_skip, 0));
                self.start_skip = 0;
            }
            // a packet that ends before the stream starts is only there to prime the decoder
            if let (Some(pts), true) = (p.pts, self.format.starts_with("mov")) {
                if pts < 0 && pts + p.duration <= 0 {
                    side.discard = true;
                }
            }
            // samples the container cuts off the end of the stream
            if s.discard_at_end && p.duration > 0 {
                let nominal = match s.codec_id {
                    CodecId::Opus => samples_to_ts(opus_samples(&p.data), s),
                    _ => p.duration,
                };
                let cut = match (s.audio_end, p.pts) {
                    (Some(end), Some(pts)) if pts < end && pts + nominal > end => pts + nominal - end,
                    (None, _) if nominal > p.duration => nominal - p.duration,
                    _ => 0,
                };
                let discard = ts_to_samples(cut, s);
                if discard > 0 {
                    let skip = side.skip_samples.map_or(0, |(k, _)| k);
                    side.skip_samples = Some((skip, discard));
                }
            }
        }
        if self.format == "mpegts" {
            side.ts_stream_id = Some(match s.media {
                MediaType::Video => 0xe0,
                MediaType::Audio if matches!(s.codec_id, CodecId::Ac3 | CodecId::Eac3 | CodecId::Dts) => 0xbd,
                MediaType::Audio => 0xc0,
                _ => 0xbd,
            });
            // frames cut out of one PES packet: only the first knows its position
            if s.media == MediaType::Audio {
                if p.pos.is_some() && p.pos == self.last_pos {
                    p.pos = None;
                } else {
                    self.last_pos = p.pos;
                }
            }
        }
        (p, side)
    }
}

/// A frame as ffprobe prints it.
#[derive(Clone, Debug, Default)]
pub struct FrameOut {
    pub key: bool,
    pub pts: Option<i64>,
    pub pkt_dts: Option<i64>,
    pub best_effort: Option<i64>,
    pub duration: i64,
    pub pkt_pos: Option<u64>,
    pub pkt_size: usize,
    pub pict_type: char,
    pub interlaced: bool,
    pub top_field_first: bool,
    pub nb_samples: i64,
    pub tags: Vec<(String, String)>,
    pub side_data: Vec<SideData>,
    pub sub_format: i64,
    pub sub_end_display: i64,
    pub sub_rects: i64,
    order: Option<i64>,
}

/// Turns the packets of one stream into the frames ffmpeg's decoder would output.
pub struct FrameMaker {
    /// Frames the decoder holds back to reorder them.
    delay: usize,
    pending: Vec<FrameOut>,
    skip_nokey: bool,
    nal_length_size: usize,
    annexb: bool,
    reskip: i64,
}

impl FrameMaker {
    pub fn new(s: &StreamInfo, skip_nokey: bool) -> FrameMaker {
        let annexb = !s.private.iter().any(|(k, v)| *k == "is_avc" && v == "true");
        let nal_length_size = s
            .private
            .iter()
            .find(|(k, _)| *k == "nal_length_size")
            .and_then(|(_, v)| v.parse().ok())
            .filter(|n| (1..=4).contains(n))
            .unwrap_or(4);
        let delay = if s.media == MediaType::Video { s.has_b_frames.max(0) as usize } else { 0 };
        // decoders that drop everything but key frames when asked to
        let skip_nokey = skip_nokey
            && matches!(
                s.codec_id,
                CodecId::H264
                    | CodecId::Hevc
                    | CodecId::Vp8
                    | CodecId::Mpeg4
                    | CodecId::Mpeg2Video
                    | CodecId::Mpeg1Video
            );
        FrameMaker { delay, pending: Vec::new(), skip_nokey, nal_length_size, annexb, reskip: 0 }
    }

    /// The decoder is flushed after a seek.
    pub fn reset(&mut self, s: &StreamInfo, format: &str) {
        self.pending.clear();
        // decoders fed by ffmpeg's Matroska and Ogg demuxers drop their priming samples again
        if s.media == MediaType::Audio && matches!(format, "matroska,webm" | "ogg") {
            self.reskip = s.start_skip;
        }
    }

    fn video_frame(&self, p: &Packet, s: &StreamInfo) -> FrameOut {
        let mut f = FrameOut {
            key: p.key,
            pts: p.pts,
            best_effort: p.pts.or(p.dts),
            duration: p.duration,
            pkt_pos: p.pos,
            pkt_size: p.data.len(),
            pict_type: if p.key { 'I' } else { 'P' },
            ..Default::default()
        };
        if s.codec_id == CodecId::Gif {
            return f;
        }
        for sd in &s.side_data {
            if let SideData::DisplayMatrix(m) = sd {
                f.side_data.push(SideData::DisplayMatrix(*m));
            }
        }
        match s.codec_id {
            CodecId::H264 => {
                let nals: Vec<&[u8]> = if self.annexb {
                    h264::annexb_raw_nals(&p.data).into_iter().map(|(n, _)| n).collect()
                } else {
                    fffmpeg_core::h26x::length_prefixed_nals(&p.data, self.nal_length_size).unwrap_or_default()
                };
                let mut idr = false;
                let mut slice_type = None;
                let mut recovery = false;
                for nal in nals {
                    if nal.is_empty() {
                        continue;
                    }
                    match nal[0] & 0x1f {
                        5 | 1 => {
                            idr |= nal[0] & 0x1f == 5;
                            if slice_type.is_none() {
                                slice_type = h264_slice_type(nal);
                            }
                        }
                        6 => {
                            for payload in h264_sei_types(nal) {
                                match payload {
                                    5 => f
                                        .side_data
                                        .push(SideData::Other("H.26[45] User Data Unregistered SEI message".into())),
                                    6 => recovery = true,
                                    _ => {}
                                }
                            }
                        }
                        _ => {}
                    }
                }
                f.pict_type = match slice_type {
                    Some(0 | 3) => 'P',
                    Some(1) => 'B',
                    Some(2 | 4) => 'I',
                    _ => f.pict_type,
                };
                f.key = idr || (recovery && f.pict_type == 'I') || (p.key && f.pict_type == 'I');
                if s.field_order.is_some_and(|o| o != "progressive") {
                    f.interlaced = true;
                    f.top_field_first = s.field_order == Some("tt");
                }
            }
            CodecId::Vp9 => {
                // frame marker, profile, show_existing_frame, frame_type
                if let Some(b) = p.data.first() {
                    let profile = ((b >> 5) & 1) | (((b >> 4) & 1) << 1);
                    let shift = if profile == 3 { 1 } else { 0 };
                    let existing = (b >> (3 - shift)) & 1;
                    let inter = (b >> (2 - shift)) & 1;
                    if existing == 0 {
                        f.pict_type = if inter == 0 { 'I' } else { 'P' };
                        f.key = inter == 0;
                    }
                }
            }
            CodecId::Vp8 => {
                if let Some(b) = p.data.first() {
                    f.key = b & 1 == 0;
                    f.pict_type = if f.key { 'I' } else { 'P' };
                }
            }
            id if id.is_intra_only() || matches!(id, CodecId::Png | CodecId::Apng | CodecId::Gif | CodecId::WebP) => {
                f.key = true;
                f.pict_type = 'I';
            }
            _ => {}
        }
        f
    }

    /// The frames the decoder outputs when it is sent this packet.
    pub fn send(&mut self, p: &Packet, side: &PacketSide, s: &StreamInfo) -> Vec<FrameOut> {
        match s.media {
            MediaType::Video => {
                if side.discard {
                    return Vec::new();
                }
                let mut f = self.video_frame(p, s);
                if self.skip_nokey && !f.key {
                    return Vec::new();
                }
                f.order = p.pts.or(side.order);
                // keep the frames ordered by presentation time; the earliest leaves first
                let at = self.pending.iter().position(|q| q.order > f.order).unwrap_or(self.pending.len());
                self.pending.insert(at, f);
                if self.pending.len() > self.delay {
                    let mut out = self.pending.remove(0);
                    out.pkt_dts = p.dts;
                    vec![out]
                } else {
                    Vec::new()
                }
            }
            MediaType::Audio => {
                let mut samples = packet_samples(p, s);
                let mut pts = p.pts;
                let mut duration = p.duration;
                let reskip = std::mem::take(&mut self.reskip);
                let skip_samples = match side.skip_samples {
                    None if reskip > 0 => Some((reskip, 0)),
                    other => other,
                };
                if let Some((skip, discard)) = skip_samples {
                    if side.discard || skip >= samples {
                        return Vec::new();
                    }
                    if skip > 0 {
                        samples -= skip;
                        let shift = samples_to_ts(skip, s);
                        pts = pts.map(|t| t + shift);
                        if duration >= shift {
                            duration -= shift;
                        }
                    }
                    if discard > 0 && discard < samples {
                        samples -= discard;
                        duration = samples_to_ts(samples, s);
                    }
                } else if side.discard {
                    return Vec::new();
                }
                vec![FrameOut {
                    key: true,
                    pts,
                    pkt_dts: if skip_samples.is_some_and(|(k, _)| k > 0) { pts } else { p.dts.or(p.pts) },
                    best_effort: pts,
                    duration,
                    pkt_pos: p.pos,
                    pkt_size: p.data.len(),
                    nb_samples: samples,
                    ..Default::default()
                }]
            }
            MediaType::Subtitle => {
                // an empty sample ends the previous cue
                if s.codec_id == CodecId::MovText && p.data.len() <= 2 {
                    return Vec::new();
                }
                let ms = |t: i64| {
                    let num = t as i128 * s.time_base.num as i128 * 1000;
                    (num / s.time_base.den.max(1) as i128) as i64
                };
                vec![FrameOut {
                    pts: p.pts,
                    sub_format: if matches!(s.codec_id, CodecId::DvdSubtitle | CodecId::DvbSubtitle | CodecId::HdmvPgs)
                    {
                        0
                    } else {
                        1
                    },
                    sub_end_display: ms(p.duration),
                    sub_rects: 1,
                    ..Default::default()
                }]
            }
            _ => Vec::new(),
        }
    }

    /// The frames left in the decoder at the end of the stream.
    pub fn flush(&mut self, _s: &StreamInfo) -> Vec<FrameOut> {
        std::mem::take(&mut self.pending)
    }
}

/// Samples (at 48 kHz) an Opus packet decodes to, from its TOC byte.
fn opus_samples(data: &[u8]) -> i64 {
    let Some(toc) = data.first() else { return 0 };
    let config = toc >> 3;
    let frame = match config {
        0..=11 => [480, 960, 1920, 2880][(config & 3) as usize],
        12..=15 => [480, 960][(config & 1) as usize],
        _ => [120, 240, 480, 960][(config & 3) as usize],
    };
    let count = match toc & 3 {
        0 => 1,
        1 | 2 => 2,
        _ => data.get(1).map_or(0, |b| (b & 0x3f) as i64),
    };
    frame * count
}

/// Decoded samples per packet.
fn packet_samples(p: &Packet, s: &StreamInfo) -> i64 {
    match s.codec_id {
        c if c.is_pcm() => {
            let block = (c.pcm_bits().unwrap_or(8) as i64 / 8).max(1) * s.channels.max(1) as i64;
            p.data.len() as i64 / block
        }
        CodecId::Aac => s.frame_samples.max(1024),
        CodecId::Mp3 => {
            // MPEG-1 layer III has 1152 samples per frame, MPEG-2 / 2.5 half of that
            if s.sample_rate >= 32000 {
                1152
            } else {
                576
            }
        }
        CodecId::Mp2 => 1152,
        CodecId::Ac3 => 1536,
        CodecId::Opus => opus_samples(&p.data),
        _ if s.frame_samples > 0 => s.frame_samples,
        _ => ts_to_samples(p.duration, s),
    }
}

/// slice_type modulo 5 of a slice NAL unit.
fn h264_slice_type(nal: &[u8]) -> Option<u32> {
    // first_mb_in_slice and slice_type sit in the first bytes: no need to unescape more
    let head: Vec<u8> = fffmpeg_core::h26x::unescape_rbsp(&nal[1..nal.len().min(16)]);
    let mut r = fffmpeg_core::bits::BitReader::new(&head);
    r.read_ue().ok()?;
    Some(r.read_ue().ok()? % 5)
}

/// Payload types of the messages in an SEI NAL unit.
fn h264_sei_types(nal: &[u8]) -> Vec<u32> {
    let rbsp = fffmpeg_core::h26x::unescape_rbsp(&nal[1..]);
    let mut out = Vec::new();
    let mut i = 0;
    while i + 2 <= rbsp.len() {
        let mut kind = 0u32;
        while i < rbsp.len() && rbsp[i] == 0xff {
            kind += 255;
            i += 1;
        }
        if i >= rbsp.len() {
            break;
        }
        kind += rbsp[i] as u32;
        i += 1;
        let mut size = 0usize;
        while i < rbsp.len() && rbsp[i] == 0xff {
            size += 255;
            i += 1;
        }
        if i >= rbsp.len() {
            break;
        }
        size += rbsp[i] as usize;
        i += 1;
        if i + size > rbsp.len() {
            break;
        }
        out.push(kind);
        i += size;
        // rbsp trailing bits
        if i + 1 == rbsp.len() && rbsp[i] == 0x80 {
            break;
        }
    }
    out
}

/// `-show_data_hash`: `MD5:...`, as ffmpeg names and prints its hashes.
pub fn data_hash(algo: &str, data: &[u8]) -> Option<String> {
    #[cfg(feature = "formats")]
    {
        use fffmpeg_formats::hash;
        let name = algo.to_ascii_lowercase();
        return Some(match name.as_str() {
            "md5" => format!("MD5:{}", hash::hex(&hash::md5(data))),
            "sha256" => {
                let mut h = hash::Sha256::new();
                h.update(data);
                format!("SHA256:{}", hash::hex(&h.finish()))
            }
            "crc32" => format!("CRC32:{:08x}", hash::crc32_update(0, data)),
            "adler32" => format!("adler32:{:08x}", hash::adler32_update(1, data)),
            _ => return None,
        });
    }
    #[cfg(not(feature = "formats"))]
    {
        let _ = (algo, data);
        None
    }
}

/// Is this a hash `-show_data_hash` can compute?
pub fn known_hash(algo: &str) -> bool {
    data_hash(algo, &[]).is_some()
}
