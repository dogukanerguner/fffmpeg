//! Container specific knowledge: what ffmpeg's demuxers report differently from ours, or
//! in addition to what ours carry.
use super::info::{ChapterInfo, Media, ProgramInfo, Scan, SideData, StreamInfo};
use super::mp4meta;
use fffmpeg_core::registry::FormatDesc;
use fffmpeg_core::traits::Demuxer;
use fffmpeg_core::{CodecId, MediaType, Metadata, Orientation, Rational, Stream};
use std::io::Read;

fn head(path: &str, n: usize) -> Vec<u8> {
    let mut buf = Vec::new();
    if let Ok(f) = std::fs::File::open(path) {
        let _ = f.take(n as u64).read_to_end(&mut buf);
    }
    buf
}

/// `a * b / c` rounded to nearest.
fn round_div(a: i128, b: i128) -> i64 {
    if b <= 0 {
        return 0;
    }
    ((a + b / 2) / b) as i64
}

/// The tag ffmpeg gives raw video of a pixel format.
fn raw_video_tag(pix_fmt: &str) -> u32 {
    let tag: &[u8; 4] = match pix_fmt {
        "yuv420p" => b"I420",
        "yuv410p" => b"YUV9",
        "yuv411p" => b"Y41B",
        "yuv422p" => b"Y42B",
        "yuv444p" => b"444P",
        "yuyv422" => b"YUY2",
        "uyvy422" => b"UYVY",
        "gray" => b"Y800",
        "nv12" => b"NV12",
        "nv21" => b"NV21",
        "rgb24" => b"RGB\x18",
        "bgr24" => b"BGR\x18",
        "rgba" => b"RGBA",
        "bgra" => b"BGRA",
        "argb" => b"ARGB",
        "abgr" => b"ABGR",
        "yuv420p10le" => b"Y3\x0b\x0a",
        "yuv422p10le" => b"Y3\x0a\x0a",
        "yuv444p10le" => b"Y3\x00\x0a",
        "gray16le" => b"Y1\x00\x10",
        _ => return 0,
    };
    u32::from_le_bytes(*tag)
}

/// The codec tag ffmpeg shows for a stream of an output: the one its muxer stores, 0 where
/// the container has none.
pub fn output_tag(format: &str, s: &super::info::StreamInfo, own: u32) -> u32 {
    use CodecId::*;
    let cc = |t: &[u8; 4]| u32::from_le_bytes(*t);
    let riff = matches!(format, "matroska" | "avi" | "wav" | "nut" | "asf");
    if matches!(format, "webm" | "null") {
        return 0;
    }
    match (format, s.codec_id) {
        ("mp4" | "mov" | "ipod" | "3gp", H264) => cc(b"avc1"),
        ("mp4" | "mov" | "ipod" | "3gp", Hevc) if own != cc(b"hvc1") => cc(b"hev1"),
        ("mp4" | "mov" | "ipod" | "3gp", Aac | Mpeg4) => {
            cc(if s.media == MediaType::Audio { b"mp4a" } else { b"mp4v" })
        }
        ("mp4" | "ipod", Mp3) => cc(b"mp4a"),
        ("mov", Mp3) => cc(b".mp3"),
        ("mov", Mjpeg) => cc(b"jpeg"),
        ("mp4", Mjpeg) => cc(b"mp4v"),
        ("mov", PcmS16le) => cc(b"sowt"),
        ("mov", PcmS24le) => cc(b"in24"),
        ("mp4", PcmS16le | PcmS24le | PcmS32le) => cc(b"ipcm"),
        ("mp4", Opus) => cc(b"Opus"),
        ("mp4" | "mov", Vp9) => cc(b"vp09"),
        ("mp4" | "mov", Av1) => cc(b"av01"),
        ("mp4" | "mov" | "ipod", MovText) => cc(if format == "mov" { b"text" } else { b"tx3g" }),
        ("flv", H264) => 7,
        ("flv", Aac) => 10,
        ("flv", Mp3) => 2,
        ("aiff", PcmS16be) => cc(b"NONE"),
        ("caf", c) if c.is_pcm() => cc(b"lpcm"),
        ("rawvideo" | "nut", RawVideo) => raw_video_tag(s.pix_fmt.as_deref().unwrap_or("")),
        // a tag brought along stays where the container has no list of its own
        ("mpegts", _) => own,
        _ if !riff => 0,
        (_, H264) if own != 0 => own,
        (_, H264) => cc(b"H264"),
        (_, Mjpeg) => cc(b"MJPG"),
        ("asf", Mpeg4) => cc(b"M4S2"),
        (_, Mpeg4) => cc(b"FMP4"),
        (_, Vp8) => cc(b"VP80"),
        (_, Vp9) => cc(b"VP90"),
        (_, Aac) => 0xff,
        (_, Mp3) => 0x55,
        (_, Mp2) => 0x50,
        (_, Ac3) => 0x2000,
        (_, Flac) => 0xf1ac,
        (_, PcmAlaw) => 6,
        (_, PcmMulaw) => 7,
        ("nut", c) if c.is_pcm() => 0,
        (_, PcmU8 | PcmS16le | PcmS24le | PcmS32le) => 1,
        (_, PcmF32le | PcmF64le) => 3,
        _ => 0,
    }
}

/// Headerless PCM: `-sample_rate` and `-ch_layout` are the demuxer's, `-ar` only reaches the
/// decoder, so with `-ar` alone ffprobe shows that rate over a 44100 Hz time base and
/// derives the length from the bit rate.
fn raw_pcm(media: &mut Media, options: &fffmpeg_core::Options) {
    let size = media.format.size.unwrap_or(0) as i64;
    media.format.start_time = None;
    for s in &mut media.streams {
        s.start_pts = None;
        let demux_rate = s.sample_rate as i64;
        if let Some(rate) = options.get("ar").and_then(|v| v.parse::<u32>().ok()).filter(|r| *r > 0) {
            s.sample_rate = rate;
        }
        let bit_rate = s.sample_rate as i64 * s.bits_per_sample.max(8) * s.channels.max(1) as i64;
        s.bit_rate = Some(bit_rate);
        if size > 0 && demux_rate > 0 {
            let ts = round_div(size as i128 * 8 * demux_rate as i128, bit_rate as i128);
            s.duration_ts = Some(ts);
            let us = rescale(ts, 1_000_000, demux_rate);
            media.format.duration = Some(us);
            if us > 0 {
                media.format.bit_rate = Some((size as i128 * 8 * 1_000_000 / us as i128) as i64);
            }
        }
        if s.channel_layout.is_none() {
            s.channel_layout = match (options.get("ch_layout"), s.channels) {
                (Some(l), _) => Some(l.to_string()),
                (None, 1) => Some("mono".into()),
                _ => None,
            };
        }
    }
}

fn rescale(a: i64, b: i64, c: i64) -> i64 {
    if c <= 0 {
        return 0;
    }
    ((a as i128 * b as i128 + c as i128 / 2) / c as i128) as i64
}

fn retime(s: &mut StreamInfo, tb: Rational) {
    let old = s.time_base;
    let conv = |t: i64| rescale(t, old.num * tb.den, old.den * tb.num);
    if old.is_valid() && old != tb {
        s.start_pts = s.start_pts.map(conv);
        s.duration_ts = s.duration_ts.map(conv);
    }
    s.time_base = tb;
}

fn set_tag(tags: &mut Vec<(String, String)>, key: &str, value: &str) {
    tags.retain(|(k, _)| !k.eq_ignore_ascii_case(key));
    tags.push((key.to_string(), value.to_string()));
}

fn remove_tag(tags: &mut Vec<(String, String)>, key: &str) -> Option<String> {
    let i = tags.iter().position(|(k, _)| k.eq_ignore_ascii_case(key))?;
    Some(tags.remove(i).1)
}

pub fn apply(
    media: &mut Media,
    url: &str,
    format: &FormatDesc,
    d: &dyn Demuxer,
    streams: &[Stream],
    scan: Option<&Scan>,
    options: &fffmpeg_core::Options,
) {
    media.streams.iter_mut().zip(streams).for_each(display_matrix);
    for (s, stream) in media.streams.iter_mut().zip(streams) {
        brightness(s, stream, format.name);
    }
    let path = url.strip_prefix("file:").unwrap_or(url);
    match format.name {
        "mp3" => {
            if mp3(media, path) {
                estimated(media, d, "mp3");
            }
        }
        "aac" => {
            aac(media, scan);
            estimated(media, d, "aac");
        }
        "wav" => wav(media),
        "g722" => {
            media.format.start_time = None;
            media.streams.iter_mut().for_each(|s| s.start_pts = None);
        }
        "flac" => {
            for s in &mut media.streams {
                if s.codec_id == CodecId::Flac {
                    s.bit_rate = None;
                }
            }
        }
        "ogg" => {
            ogg(media, streams);
            for (i, c) in media.chapters.iter_mut().enumerate() {
                retime_chapter(c, i as i64, Rational::new(1, 1000));
            }
        }
        "mp4" | "mov" => mov(media, path, format, scan),
        "matroska" | "webm" => matroska(media, scan, path),
        "mpegts" => mpegts(media, path, scan),
        "flv" => flv(media, scan),
        "avi" => avi(media, scan),
        "asf" => {
            for (i, c) in media.chapters.iter_mut().enumerate() {
                retime_chapter(c, i as i64, Rational::new(1, 10_000_000));
            }
            // (ffprobe finds no average rate for these)
            for s in media.streams.iter_mut().filter(|s| s.codec_id == CodecId::Mpeg4) {
                s.avg_frame_rate = Rational::new(0, 0);
            }
        }
        "gif" => {
            remove_tag(&mut media.format.tags, "loop");
        }
        "hls" => hls(media, path, d),
        "concat" => concat(media, path),
        "u8" | "s8" | "s16le" | "s16be" | "s24le" | "s24be" | "s32le" | "s32be" | "f32le" | "f32be" | "f64le"
        | "f64be" | "u16le" | "u16be" | "u24le" | "u24be" | "u32le" | "u32be" | "alaw" | "mulaw" => {
            raw_pcm(media, options)
        }
        "rawvideo" => {
            let size = media.format.size.unwrap_or(0) as i64;
            for s in &mut media.streams {
                s.codec_tag = raw_video_tag(s.pix_fmt.as_deref().unwrap_or(""));
                s.field_order = None;
                let rate = s.r_frame_rate;
                s.avg_frame_rate = Rational::new(0, 0);
                // the length comes from the size and the bit rate, rounded to whole frames
                if let (Some(br), true) = (s.bit_rate.filter(|b| *b > 0), rate.num > 0 && size > 0) {
                    let frames = round_div(size as i128 * 8 * rate.num as i128, br as i128 * rate.den as i128);
                    s.duration_ts = Some(frames);
                    let us = rescale(frames, 1_000_000 * rate.den, rate.num);
                    media.format.duration = Some(us);
                    if us > 0 {
                        media.format.bit_rate = Some((size as i128 * 8 * 1_000_000 / us as i128) as i64);
                    }
                }
            }
        }
        "ivf" => media.streams.iter_mut().for_each(|s| s.avg_frame_rate = Rational::new(0, 0)),
        "lavfi" => lavfi(media, url),
        "yuv4mpegpipe" => {
            for s in &mut media.streams {
                s.bit_rate = None;
                if s.pix_fmt.as_deref() == Some("yuv420p") {
                    s.codec_tag = u32::from_le_bytes(*b"I420");
                    s.chroma_location = Some("center");
                }
            }
        }
        "h264" | "hevc" | "m4v" | "mpegvideo" => {
            for (s, stream) in media.streams.iter_mut().zip(streams) {
                // ffmpeg's raw video demuxers count in 1/1200000 and assume 25 frames per second:
                // the average stays that, the base rate is what the stream says (H.264 counts
                // fields) or else the clock
                let clock = Rational::new(1_200_000, 1);
                s.avg_frame_rate = options.get("framerate").and_then(Rational::parse).unwrap_or(Rational::new(25, 1));
                s.r_frame_rate = match (stream.told_rate, s.codec_id) {
                    (Some(rate), CodecId::H264 | CodecId::Mpeg1Video) => {
                        Rational::new(rate.num * 2, rate.den).reduced()
                    }
                    (rate, _) => rate.unwrap_or(clock),
                };
                s.time_base = Rational::new(1, 1_200_000);
                s.start_pts = None;
                s.duration_ts = None;
                if s.codec_id != CodecId::Mpeg1Video {
                    s.bit_rate = None;
                }
            }
            media.format.duration = None;
            media.format.start_time = None;
        }
        "srt" | "ass" | "webvtt" | "subviewer" | "microdvd" => {
            for s in &mut media.streams {
                s.start_pts = None;
                s.duration_ts = None;
                if format.name == "ass" {
                    s.time_base = Rational::new(1, 100);
                }
            }
            media.format.duration = None;
        }
        "image2" => {
            if media.format.format_name.ends_with("_pipe") {
                for s in &mut media.streams {
                    s.start_pts = None;
                    s.duration_ts = None;
                    s.bit_rate = None;
                }
                media.format.duration = None;
            }
        }
        _ => {}
    }
    if matches!(format.name, "mpeg" | "mpegts") {
        for s in &mut media.streams {
            match s.codec_id {
                // (counted in fields)
                CodecId::Mpeg1Video => {
                    let r = s.r_frame_rate;
                    s.r_frame_rate = Rational::new(r.num * 2, r.den).reduced();
                }
                CodecId::Mpeg2Video => s.bit_rate = None,
                _ => {}
            }
        }
    }
    // Cover pictures have the frame rate of their clock, and last as long as the file.
    let length = media.format.duration;
    for s in &mut media.streams {
        if s.disposition & super::info::DISP_ATTACHED_PIC != 0 && s.time_base.is_valid() {
            s.nb_frames = None;
            if s.r_frame_rate.num == 0 {
                s.r_frame_rate = Rational::new(s.time_base.den, s.time_base.num);
            }
            if s.duration_ts.is_none() {
                s.duration_ts = length.map(|us| rescale(us, s.time_base.den, s.time_base.num * 1_000_000));
            }
        }
    }
}

fn estimated(media: &mut Media, d: &dyn Demuxer, name: &str) {
    if media.format.duration.is_some() {
        let at = d as *const dyn Demuxer as *const ();
        media.warnings.push((
            crate::log::WARNING,
            format!("[{name} @ {at:p}] Estimating duration from bitrate, this may be inaccurate"),
        ));
    }
}

/// The input came through a pipe: what ffmpeg cannot know without seeking.
/// Input that cannot seek. `fd`: read through ffmpeg's `fd:` protocol (`-`), which reports a
/// size of zero; `pipe:` reports none, and its MP3 reader then skips the Xing header.
pub fn piped(media: &mut Media, fd: bool) {
    media.format.size = if fd { Some(0) } else { None };
    let name = media.format.format_name.clone();
    // no size, no estimate; and the frame count of a Xing header cannot be checked
    let before = media.warnings.len();
    media.warnings.retain(|(_, text)| !text.ends_with("Estimating duration from bitrate, this may be inaccurate"));
    let estimated = media.warnings.len() != before;
    if name == "mp3" && !fd && media.format.duration.is_some() && !estimated {
        let at = media as *const Media;
        media.warnings.push((
            crate::log::WARNING,
            format!("[mp3 @ {at:p}] invalid concatenated file detected - using bitrate for duration"),
        ));
    }
    if matches!(name.as_str(), "mpegts" | "wav" | "ogg" | "aac") || (name == "mp3" && !fd) {
        for s in &mut media.streams {
            s.duration_ts = None;
        }
        media.format.duration = None;
    }
    if name == "avi" {
        for s in &mut media.streams {
            if s.media == MediaType::Video {
                s.bit_rate = None;
            }
        }
    }
    // without a duration the bit rate is the sum of the streams', when all are known
    media.format.bit_rate = match media.format.duration {
        Some(_) => None,
        None => media.streams.iter().map(|s| s.bit_rate).sum::<Option<i64>>().filter(|b| *b > 0),
    };
    media.format.bit_rate_fixed = true;
}

// ---------------------------------------------------------------------------------------
// MP3

struct Mp3Head {
    sample_rate: i64,
    bit_rate: i64,
    samples: i64,
    frame_len: usize,
    /// Offset of the Xing tag in the frame.
    xing_at: usize,
}

fn mp3_header(h: &[u8]) -> Option<Mp3Head> {
    if h.len() < 4 || h[0] != 0xff || h[1] & 0xe0 != 0xe0 {
        return None;
    }
    let version = (h[1] >> 3) & 3; // 3 = MPEG-1, 2 = MPEG-2, 0 = MPEG-2.5
    let layer = (h[1] >> 1) & 3;
    let br_index = (h[2] >> 4) as usize;
    let sr_index = ((h[2] >> 2) & 3) as usize;
    if version == 1 || !(1..=2).contains(&layer) || br_index == 0 || br_index == 15 || sr_index == 3 {
        return None;
    }
    let padding = ((h[2] >> 1) & 1) as usize;
    let mono = h[3] >> 6 == 3;
    const V1: [i64; 15] = [0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320];
    const V2: [i64; 15] = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160];
    const V1_LAYER2: [i64; 15] = [0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384];
    let base = [44100, 48000, 32000][sr_index];
    let (sample_rate, bit_rate, samples) = match version {
        3 if layer == 2 => (base, V1_LAYER2[br_index] * 1000, 1152),
        2 if layer == 2 => (base / 2, V2[br_index] * 1000, 1152),
        3 => (base, V1[br_index] * 1000, 1152),
        2 => (base / 2, V2[br_index] * 1000, 576),
        _ => (base / 4, V2[br_index] * 1000, 576),
    };
    let frame_len = (samples / 8 * bit_rate / sample_rate) as usize + padding;
    let xing_at = 4 + match (version == 3, mono) {
        (true, false) => 32,
        (true, true) | (false, false) => 17,
        (false, true) => 9,
    };
    Some(Mp3Head { sample_rate, bit_rate, samples, frame_len, xing_at })
}

/// Returns whether the duration had to be estimated from the bit rate.
fn mp3(media: &mut Media, path: &str) -> bool {
    for (i, c) in media.chapters.iter_mut().enumerate() {
        retime_chapter(c, i as i64, Rational::new(1, 1000));
    }
    let size = media.format.size.unwrap_or(0) as i64;
    let Some(s) = media.streams.first_mut() else { return false };
    let tb = Rational::new(1, 14_112_000);
    retime(s, tb);
    s.start_pts = Some(0);
    let buf = head(path, 1 << 20);
    // skip ID3v2 tags
    let mut at = 0usize;
    while buf.len() >= at + 10 && &buf[at..at + 3] == b"ID3" {
        let n = buf[at + 6..at + 10].iter().fold(0usize, |a, b| (a << 7) | (*b & 0x7f) as usize);
        at += 10 + n + if buf[at + 5] & 0x10 != 0 { 10 } else { 0 };
    }
    // the first frame header
    let mut start = at;
    let mut found = None;
    while start + 4 <= buf.len() && start < at + 65536 {
        if let Some(h) = mp3_header(&buf[start..]) {
            found = Some(h);
            break;
        }
        start += 1;
    }
    let Some(h) = found else { return false };
    let mut estimated = false;
    let frame = &buf[start..buf.len().min(start + h.frame_len.max(4))];
    // the bit rate of the audio: the tag frame may be smaller than the others
    let nominal = buf.get(start + h.frame_len..).and_then(mp3_header).map_or(h.bit_rate, |n| n.bit_rate);
    let tag = frame.get(h.xing_at..h.xing_at + 4);
    let unit = tb.den / h.sample_rate.max(1);
    let is_xing = tag == Some(b"Xing".as_slice());
    if is_xing || tag == Some(b"Info".as_slice()) {
        let mut p = h.xing_at + 4;
        let rd32 = |p: usize| frame.get(p..p + 4).map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as i64);
        let flags = rd32(p).unwrap_or(0);
        p += 4;
        let mut frames = 0;
        let mut bytes = 0;
        if flags & 1 != 0 {
            frames = rd32(p).unwrap_or(0);
            p += 4;
        }
        if flags & 2 != 0 {
            bytes = rd32(p).unwrap_or(0);
            p += 4;
        }
        if flags & 4 != 0 {
            p += 100;
        }
        if flags & 8 != 0 {
            p += 4;
        }
        let mut start_pad = 0i64;
        let mut end_pad = 0i64;
        if let Some(lame) = frame.get(p..p + 36) {
            let version = &lame[..9];
            let v = ((lame[21] as i64) << 16) | ((lame[22] as i64) << 8) | lame[23] as i64;
            if version.starts_with(b"LAME") || version.starts_with(b"Lavf") || version.starts_with(b"Lavc") {
                start_pad = v >> 12;
                end_pad = v & 0xfff;
            }
            // the tag names its writer when its checksum holds
            let crc = frame[..p + 34].iter().fold(0u16, |mut c, b| {
                c ^= *b as u16;
                for _ in 0..8 {
                    c = if c & 1 != 0 { (c >> 1) ^ 0xa001 } else { c >> 1 };
                }
                c
            });
            if crc == u16::from_be_bytes([lame[34], lame[35]]) && version[0] != 0 {
                let end = version.iter().position(|b| *b == 0).unwrap_or(9);
                set_tag(&mut s.tags, "encoder", &String::from_utf8_lossy(&version[..end]));
            }
        }
        if start_pad > 0 || end_pad > 0 {
            s.start_skip = start_pad + 528 + 1;
            s.start_pts = Some(s.start_skip * unit);
        }
        if frames > 0 {
            let total = frames * h.samples;
            s.duration_ts = Some((total - start_pad - end_pad).max(0) * unit);
            if end_pad > 0 {
                // the decoder's own delay moves the cut into the last frames
                s.audio_end = Some((total - end_pad + 528 + 1).min(total) * unit);
                s.discard_at_end = true;
            }
            if is_xing && bytes > 0 {
                s.bit_rate = Some(rescale(bytes, 8 * h.sample_rate, total));
            } else {
                s.bit_rate = Some(nominal);
            }
        } else {
            s.bit_rate = Some(nominal);
        }
    } else {
        // no frame count: the duration follows from the size and the first frame's bit rate
        s.bit_rate = Some(h.bit_rate);
        let mut audio = size - at as i64;
        if size > 128 {
            let tail = {
                use std::io::{Seek, SeekFrom};
                let mut t = [0u8; 3];
                std::fs::File::open(path)
                    .and_then(|mut f| f.seek(SeekFrom::End(-128)).and_then(|_| f.read_exact(&mut t)))
                    .map(|_| t)
                    .ok()
            };
            if tail == Some(*b"TAG") {
                audio -= 128;
            }
        }
        if h.bit_rate > 0 && audio > 0 {
            s.duration_ts = Some(rescale(audio * 8, tb.den, h.bit_rate));
            estimated = true;
        }
    }
    s.initial_padding = 0;
    media.format.duration = s.duration_ts.map(|t| rescale(t, 1_000_000, tb.den));
    estimated
}

// ---------------------------------------------------------------------------------------
// ADTS

fn aac(media: &mut Media, scan: Option<&Scan>) {
    let size = media.format.size.unwrap_or(0) as i64;
    let Some(s) = media.streams.first_mut() else { return };
    let tb = Rational::new(1, 28_224_000);
    retime(s, tb);
    s.start_pts = None;
    s.extradata_size = 0;
    s.extradata.clear();
    s.initial_padding = 0;
    let rate = scan.map_or(0, |sc| sc.aac_rate_50[0]);
    if rate > 0 && size > 0 {
        s.bit_rate = Some(rate);
        s.duration_ts = Some(rescale(size * 8, tb.den, rate));
        media.format.duration = s.duration_ts.map(|t| rescale(t, 1_000_000, tb.den));
    }
}

// ---------------------------------------------------------------------------------------
// WAV

fn wav(media: &mut Media) {
    for s in &mut media.streams {
        s.start_pts = None;
        if s.codec_id == CodecId::AdpcmG722 {
            // what the header says: a byte per sample
            s.bit_rate = Some(s.sample_rate as i64 * 8);
        }
    }
}

// ---------------------------------------------------------------------------------------
// Ogg

fn ogg(media: &mut Media, streams: &[Stream]) {
    // the comment header belongs to the stream
    media.format.tags.clear();
    for (s, st) in media.streams.iter_mut().zip(streams) {
        if s.codec_id == CodecId::Opus {
            // the pre-skip is part of the stream's time line (the demuxer reports the final
            // granule position, as ffmpeg does); the audio ends that much earlier
            let pre = st.params.initial_padding as i64;
            if let (Some(d), true) = (s.duration_ts, s.time_base == Rational::new(1, 48000)) {
                s.audio_end = Some(d - pre);
                s.discard_at_end = true;
            }
        }
    }
    if let Some(end) = media
        .streams
        .iter()
        .filter_map(|s| s.duration_ts.map(|d| rescale(d, s.time_base.num * 1_000_000, s.time_base.den)))
        .max()
    {
        media.format.duration = Some(end);
    }
}

// ---------------------------------------------------------------------------------------
// MOV / MP4

/// What belongs to the pictures of a stream, among it its rotation (which demuxers report as a
/// `rotate` entry) as a display matrix.
fn display_matrix((s, stream): (&mut StreamInfo, &Stream)) {
    let more = &stream.attached;
    if more.icc > 0 {
        s.side_data.push(SideData::Icc(more.icc));
    }
    if stream.crop != [0; 4] {
        s.side_data.push(SideData::Cropping(stream.crop));
    }
    if more.exif > 0 {
        s.side_data.push(SideData::Exif(more.exif));
    }
    if let Some(i) = s.tags.iter().position(|(k, _)| k == "rotate") {
        let mut md = Metadata::new();
        md.set("rotate", s.tags.remove(i).1);
        s.side_data.push(SideData::DisplayMatrix(Orientation::of(&md).matrix()));
    }
    if let Some((most, average)) = more.light {
        s.side_data.push(SideData::Light(most, average));
    }
}

/// What the container says of the screen, in ffmpeg's order.
fn brightness(s: &mut StreamInfo, stream: &Stream, format: &str) {
    let hdr = &stream.params.hdr;
    let matroska = format.starts_with("matroska");
    let screen = hdr.mastering.map(|m| SideData::Mastering(m, matroska));
    let light = hdr.light.map(|(most, average)| SideData::Light(most, average));
    let dovi = hdr.dovi.map(SideData::Dovi);
    let all = if matroska { [light, screen, dovi] } else { [dovi, screen, light] };
    s.side_data.extend(all.into_iter().flatten());
}

fn mov(media: &mut Media, path: &str, format: &FormatDesc, scan: Option<&Scan>) {
    let movie = mp4meta::read(path);
    for (i, s) in media.streams.iter_mut().enumerate() {
        // the base frame rate is the one all sample durations are multiples of, or the clock
        // itself when that is too fine for a frame rate
        if let (MediaType::Video, Some(sc), false) = (s.media, scan, s.base_known) {
            let tb = sc.first.get(i).and_then(|p| p.as_ref()).map(|p| p.time_base).filter(|tb| tb.is_valid());
            let step = sc.dts_step.get(i).copied().unwrap_or(0);
            if let (Some(tb), true) = (tb, step > 0 && s.disposition & super::info::DISP_ATTACHED_PIC == 0) {
                let mut rate = Rational::new(tb.den, tb.num * step).reduced();
                if rate.as_f64() >= 500.0 {
                    rate = Rational::new(tb.den, tb.num);
                }
                if rate.num > 0 && rate.den > 0 {
                    s.r_frame_rate = rate;
                }
            }
        }
        if s.time_base.num == s.time_base.den && s.nb_frames == Some(1) {
            // a still picture (HEIC)
            s.field_order = None;
        }
        let Some(t) = movie.as_ref().and_then(|m| m.tracks.iter().find(|t| Some(t.id as u64) == s.id)) else {
            continue;
        };
        let quicktime = movie.as_ref().is_some_and(|m| m.quicktime);
        if let (true, MediaType::Video, Some(f)) =
            (s.field_order.is_none() || t.fields.is_some_and(|f| f.0 == 2), s.media, t.fields)
        {
            s.field_order = match f {
                (1, _) => Some("progressive"),
                (2, 1) => Some("tt"),
                (2, 6) => Some("bb"),
                (2, 9) => Some("tb"),
                (2, 14) => Some("bt"),
                _ => None,
            };
        }
        // ffmpeg's order: language, handler_name, vendor_id, encoder, then the rest
        let mut tags = Vec::new();
        remove_tag(&mut s.tags, "creation_time");
        if let Some(c) = mp4meta::creation_time(t.created) {
            tags.push(("creation_time".to_string(), c));
        }
        let old_lang = remove_tag(&mut s.tags, "language");
        if let Some(l) = t.language.clone().or(old_lang) {
            tags.push(("language".to_string(), l));
        }
        if let Some(h) = remove_tag(&mut s.tags, "handler_name") {
            tags.push(("handler_name".to_string(), h));
        }
        remove_tag(&mut s.tags, "vendor_id");
        if quicktime && matches!(s.media, MediaType::Video | MediaType::Audio) {
            tags.push(("vendor_id".to_string(), super::fourcc_string(u32::from_le_bytes(t.vendor))));
        }
        if !t.compressor.is_empty() {
            remove_tag(&mut s.tags, "encoder");
            tags.push(("encoder".to_string(), t.compressor.clone()));
        }
        tags.append(&mut s.tags);
        s.tags = tags;
        if s.media == MediaType::Subtitle && t.bytes > 0 {
            if let Some(d) = s.duration_ts.filter(|d| *d > 0) {
                s.bit_rate = Some((t.bytes as i128 * 8 * s.time_base.den as i128 / d as i128) as i64);
            }
        }
    }
    // tracks ffmpeg shows as data streams and our demuxer keeps to itself (chapter text)
    if let Some(m) = &movie {
        for t in &m.tracks {
            let known = media.streams.iter().any(|s| s.id == Some(t.id as u64));
            if known || &t.handler != b"text" || t.timescale == 0 {
                continue;
            }
            let index = media.streams.len();
            let mut s = StreamInfo::data(index, format);
            s.codec_tag = u32::from_le_bytes(t.fourcc);
            s.id = Some(t.id as u64);
            s.time_base = Rational::new(1, t.timescale as i64);
            s.start_pts = Some(0);
            s.duration_ts = Some(t.duration as i64);
            if t.duration > 0 {
                s.bit_rate = Some((t.bytes as i128 * 8 * t.timescale as i128 / t.duration as i128) as i64);
            }
            s.nb_frames = Some(t.samples as i64);
            s.extradata_size = t.extradata.len();
            s.extradata = t.extradata.clone();
            let _ = t.enabled;
            if let Some(l) = &t.language {
                s.tags.push(("language".into(), l.clone()));
            }
            if !t.handler_name.is_empty() {
                s.tags.push(("handler_name".into(), t.handler_name.clone()));
            }
            media.streams.push(s);
        }
        media.format.nb_streams = media.streams.len();
    }
    for (i, c) in media.chapters.iter_mut().enumerate() {
        retime_chapter(c, i as i64, Rational::new(1, 1000));
    }
}

fn retime_chapter(c: &mut ChapterInfo, id: i64, tb: Rational) {
    let conv = |t: i64| rescale(t, c.time_base.num * tb.den, c.time_base.den * tb.num);
    c.start = conv(c.start);
    c.end = conv(c.end);
    c.time_base = tb;
    c.id = id;
}

// ---------------------------------------------------------------------------------------
// Matroska

/// Streams ffmpeg found no timestamps for take the file's start and duration.
fn fill_timings(media: &mut Media, start_us: Option<i64>) {
    let duration = media.format.duration;
    for s in &mut media.streams {
        if s.start_pts.is_none() && s.time_base.is_valid() {
            let conv = |t: i64| rescale(t, s.time_base.den, s.time_base.num * 1_000_000);
            s.start_pts = start_us.map(conv);
            s.duration_ts = duration.map(conv);
        }
    }
}

/// The last DiscardPadding of a Matroska file, in nanoseconds: the block group of the final
/// Opus packet carries it, in the last bytes of the file.
fn matroska_discard_padding(tail: &[u8]) -> Option<i64> {
    let at = tail.windows(2).rposition(|w| w == [0x75, 0xa2])?;
    let size = *tail.get(at + 2)?;
    let n = (size & 0x7f) as usize;
    if size & 0x80 == 0 || !(1..=8).contains(&n) {
        return None;
    }
    let bytes = tail.get(at + 3..at + 3 + n)?;
    let mut v = if bytes[0] & 0x80 != 0 { -1i64 } else { 0 };
    for b in bytes {
        v = (v << 8) | *b as i64;
    }
    // more than a packet of padding is not padding
    (v > 0 && v < 120_000_000).then_some(v)
}

fn tail(path: &str, n: u64) -> Vec<u8> {
    use std::io::{Seek, SeekFrom};
    let mut buf = Vec::new();
    if let Ok(mut f) = std::fs::File::open(path) {
        let len = f.metadata().map_or(0, |m| m.len());
        if f.seek(SeekFrom::Start(len.saturating_sub(n))).is_ok() {
            let _ = f.take(n).read_to_end(&mut buf);
        }
    }
    buf
}

fn matroska(media: &mut Media, scan: Option<&Scan>, path: &str) {
    if media.streams.iter().filter(|s| s.codec_id == CodecId::Opus).count() == 1 {
        if let Some(ns) = matroska_discard_padding(&tail(path, 16 << 10)) {
            for s in media.streams.iter_mut().filter(|s| s.codec_id == CodecId::Opus) {
                s.end_discard = Some(rescale(ns, 48_000, 1_000_000_000));
            }
        }
    }
    for (i, s) in media.streams.iter_mut().enumerate() {
        s.duration_ts = None;
        s.start_pts = match s.media {
            MediaType::Video | MediaType::Audio => scan.and_then(|sc| sc.min_pts[i]),
            _ => None,
        };
        // the samples the decoder drops come off the start
        if s.media == MediaType::Audio && s.initial_padding > 0 && s.sample_rate > 0 {
            let skip = rescale(s.initial_padding, s.time_base.den, s.sample_rate as i64 * s.time_base.num);
            s.start_pts = s.start_pts.map(|t| t + skip);
        }
    }
    let start = media.streams.iter().filter_map(|s| s.start_us()).min();
    fill_timings(media, start);
    for (i, c) in media.chapters.iter_mut().enumerate() {
        retime_chapter(c, i as i64 + 1, Rational::new(1, 1_000_000_000));
    }
}

// ---------------------------------------------------------------------------------------
// FLV

fn flv(media: &mut Media, scan: Option<&Scan>) {
    for (i, s) in media.streams.iter_mut().enumerate() {
        s.codec_tag = 0;
        s.start_pts = scan.and_then(|sc| sc.min_pts[i]);
        s.duration_ts = None;
        if s.codec_id == CodecId::Hevc {
            s.field_order = None;
        }
    }
}

/// ffmpeg looks at a file of the list when it gets there: the length is known in advance
/// only if every entry says it.
fn concat(media: &mut Media, path: &str) {
    for s in &mut media.streams {
        s.duration_ts = None;
    }
    let list = std::fs::read_to_string(path).unwrap_or_default();
    let count = |word: &str| list.lines().filter(|l| l.split_whitespace().next() == Some(word)).count();
    if count("duration") < count("file") {
        media.format.duration = None;
    }
}

// ---------------------------------------------------------------------------------------
// AVI

fn avi(media: &mut Media, scan: Option<&Scan>) {
    for (i, s) in media.streams.iter_mut().enumerate() {
        match s.media {
            MediaType::Audio => {
                // the stream header counts sample blocks, not time
                if s.nb_frames.is_none() {
                    s.nb_frames = s.duration_ts;
                }
                s.duration_ts = None;
            }
            MediaType::Video => {
                if s.codec_id == CodecId::Hevc {
                    s.field_order = None;
                }
                // the clock of the stream, which may be finer than its pictures
                if s.time_base.is_valid() && s.time_base.num > 0 {
                    s.avg_frame_rate = Rational::new(s.time_base.den, s.time_base.num).reduced();
                }
                // packets whose pictures may be out of order have no time stamps there
                if matches!(s.codec_id, CodecId::H264 | CodecId::Hevc) {
                    s.bit_rate = None;
                    continue;
                }
                // ffmpeg's estimate: the indexed bytes over the time from the first frame
                // to the last
                if let (None, Some(sc)) = (s.bit_rate, scan.filter(|sc| sc.full && sc.packets[i] > 1)) {
                    let span = sc.duration[i] - sc.duration[i] / sc.packets[i] as i64;
                    if span > 0 && s.time_base.is_valid() {
                        let (bits, time) =
                            (sc.bytes[i] as i128 * 8 * s.time_base.den as i128, span as i128 * s.time_base.num as i128);
                        s.bit_rate = Some(((bits + time / 2) / time) as i64);
                    }
                }
            }
            _ => {}
        }
    }
}

// ---------------------------------------------------------------------------------------
// MPEG-TS

/// Program tables of a transport stream, from its first packets.
#[derive(Default)]
struct Psi {
    ts_id: Option<i64>,
    /// (program number, PMT pid)
    programs: Vec<(i64, i64)>,
    /// (program number, PCR pid, elementary stream pids)
    maps: Vec<(i64, i64, Vec<i64>)>,
    /// (program number, provider, name)
    services: Vec<(i64, String, String)>,
    /// (elementary stream pid, format identifier of its registration descriptor)
    registrations: Vec<(i64, u32)>,
    packet_size: usize,
}

fn psi(path: &str) -> Psi {
    let buf = head(path, 4 << 20);
    let mut out = Psi::default();
    // packet size and phase
    let mut found = None;
    'outer: for size in [188usize, 192, 204] {
        for phase in 0..size.min(buf.len()) {
            if (0..5).all(|k| buf.get(phase + k * size) == Some(&0x47)) {
                found = Some((size, phase));
                break 'outer;
            }
        }
    }
    let Some((size, phase)) = found else { return out };
    out.packet_size = size;
    let mut sections: std::collections::HashMap<u16, Vec<u8>> = std::collections::HashMap::new();
    let handle = |pid: u16, sec: &[u8], out: &mut Psi| {
        if sec.len() < 12 {
            return;
        }
        let table = sec[0];
        let len = (((sec[1] & 0x0f) as usize) << 8 | sec[2] as usize) + 3;
        if len > sec.len() || len < 12 {
            return;
        }
        let ext = ((sec[3] as i64) << 8) | sec[4] as i64;
        let body = &sec[8..len - 4];
        match (pid, table) {
            (0, 0) if out.ts_id.is_none() => {
                out.ts_id = Some(ext);
                for c in body.chunks_exact(4) {
                    let num = ((c[0] as i64) << 8) | c[1] as i64;
                    let pmt = (((c[2] & 0x1f) as i64) << 8) | c[3] as i64;
                    if num != 0 {
                        out.programs.push((num, pmt));
                    }
                }
            }
            (0x11, 0x42) if out.services.is_empty() => {
                let mut b = body.get(3..).unwrap_or(&[]);
                while b.len() >= 5 {
                    let sid = ((b[0] as i64) << 8) | b[1] as i64;
                    let dlen = ((b[3] & 0x0f) as usize) << 8 | b[4] as usize;
                    let mut d = b.get(5..5 + dlen).unwrap_or(&[]);
                    while d.len() >= 2 {
                        let l = d[1] as usize;
                        let Some(desc) = d.get(2..2 + l) else { break };
                        if d[0] == 0x48 && desc.len() >= 3 {
                            let pl = desc[1] as usize;
                            let provider = desc.get(2..2 + pl).unwrap_or(&[]);
                            let nl = desc.get(2 + pl).copied().unwrap_or(0) as usize;
                            let name = desc.get(3 + pl..3 + pl + nl).unwrap_or(&[]);
                            let text = |b: &[u8]| {
                                // a leading byte below 0x20 selects a character table
                                let b = if b.first().is_some_and(|c| *c < 0x20) { &b[1..] } else { b };
                                String::from_utf8_lossy(b).into_owned()
                            };
                            out.services.push((sid, text(provider), text(name)));
                        }
                        d = &d[2 + l..];
                    }
                    b = b.get(5 + dlen..).unwrap_or(&[]);
                }
            }
            (_, 2) => {
                if out.maps.iter().any(|m| m.0 == ext) || body.len() < 4 {
                    return;
                }
                let pcr = (((body[0] & 0x1f) as i64) << 8) | body[1] as i64;
                let info = ((body[2] & 0x0f) as usize) << 8 | body[3] as usize;
                let mut b = body.get(4 + info..).unwrap_or(&[]);
                let mut pids = Vec::new();
                while b.len() >= 5 {
                    let es_pid = (((b[1] & 0x1f) as i64) << 8) | b[2] as i64;
                    pids.push(es_pid);
                    let l = ((b[3] & 0x0f) as usize) << 8 | b[4] as usize;
                    // a registration descriptor names the format of the stream
                    let mut d = b.get(5..5 + l).unwrap_or(&[]);
                    while d.len() >= 2 {
                        let dl = d[1] as usize;
                        if let (0x05, Some(tag)) = (d[0], d.get(2..6).filter(|_| dl >= 4)) {
                            out.registrations.push((es_pid, u32::from_le_bytes([tag[0], tag[1], tag[2], tag[3]])));
                        }
                        d = d.get(2 + dl..).unwrap_or(&[]);
                    }
                    b = b.get(5 + l..).unwrap_or(&[]);
                }
                out.maps.push((ext, pcr, pids));
            }
            _ => {}
        }
    };
    let mut at = phase;
    while at + 188 <= buf.len() {
        let p = &buf[at..at + 188];
        at += size;
        if p[0] != 0x47 {
            continue;
        }
        let pid = (((p[1] & 0x1f) as u16) << 8) | p[2] as u16;
        let wanted = pid == 0 || pid == 0x11 || out.programs.iter().any(|(_, pmt)| *pmt == pid as i64);
        if !wanted || p[3] & 0x10 == 0 {
            continue;
        }
        let mut off = 4;
        if p[3] & 0x20 != 0 {
            off += 1 + p[4] as usize;
        }
        if off >= 188 {
            continue;
        }
        let payload = &p[off..];
        if p[1] & 0x40 != 0 {
            let ptr = payload[0] as usize;
            let Some(rest) = payload.get(1 + ptr..) else { continue };
            sections.insert(pid, rest.to_vec());
        } else if let Some(s) = sections.get_mut(&pid) {
            if s.len() < 8192 {
                s.extend_from_slice(payload);
            }
        }
        if let Some(s) = sections.get(&pid) {
            if s.len() >= 3 {
                let len = (((s[1] & 0x0f) as usize) << 8 | s[2] as usize) + 3;
                if s.len() >= len {
                    let sec = sections.remove(&pid).unwrap_or_default();
                    handle(pid, &sec, &mut out);
                }
            }
        }
        if out.ts_id.is_some() && out.maps.len() >= out.programs.len() && !out.services.is_empty() {
            break;
        }
    }
    out
}

fn mpegts(media: &mut Media, path: &str, scan: Option<&Scan>) {
    for s in &mut media.streams {
        s.untyped = s.media == MediaType::Data && s.codec_id == CodecId::Unknown;
    }
    let psi = psi(path);
    remove_tag(&mut media.format.tags, "service_name");
    remove_tag(&mut media.format.tags, "service_provider");
    for (i, s) in media.streams.iter_mut().enumerate() {
        if let Some(id) = psi.ts_id {
            s.private.push(("ts_id", id.to_string()));
            s.private.push(("ts_packetsize", psi.packet_size.to_string()));
        }
        if s.codec_id == CodecId::Aac {
            s.extradata_size = 0;
            s.extradata.clear();
        }
        let Some(sc) = scan else { continue };
        if let Some(start) = sc.min_pts[i] {
            s.start_pts = Some(start);
            if sc.full {
                let end = if s.media == MediaType::Audio { sc.end_at_pos[i].or(sc.end[i]) } else { sc.end[i] };
                if let Some(end) = end {
                    s.duration_ts = Some(end - start);
                }
            }
        }
        if s.codec_id == CodecId::Aac && sc.aac_rate[i] > 0 {
            s.bit_rate = Some(sc.aac_rate[i]);
        }
    }
    if let Some(sc) = scan.filter(|sc| sc.full) {
        let us = |t: i64, s: &StreamInfo| rescale(t, s.time_base.num * 1_000_000, s.time_base.den);
        let start = media.streams.iter().filter_map(|s| s.start_pts.map(|t| us(t, s))).min();
        let end = media
            .streams
            .iter()
            .enumerate()
            .filter_map(|(i, s)| {
                let end = if s.media == MediaType::Audio { sc.end_at_pos[i].or(sc.end[i]) } else { sc.end[i] };
                end.map(|t| us(t, s))
            })
            .max();
        if let (Some(a), Some(b)) = (start, end) {
            media.format.duration = Some(b - a);
        }
    }
    for st in &mut media.streams {
        if let Some((_, tag)) = psi.registrations.iter().find(|(pid, _)| st.id == Some(*pid as u64)) {
            st.codec_tag = *tag;
        }
    }
    for (num, pmt) in &psi.programs {
        let map = psi.maps.iter().find(|m| m.0 == *num);
        let mut p =
            ProgramInfo { id: *num, num: *num, pmt_pid: *pmt, pcr_pid: map.map_or(0, |m| m.1), ..Default::default() };
        if let Some((_, provider, name)) = psi.services.iter().find(|s| s.0 == *num) {
            p.tags.push(("service_name".into(), name.clone()));
            p.tags.push(("service_provider".into(), provider.clone()));
        }
        if let Some(m) = map {
            p.streams = media
                .streams
                .iter()
                .enumerate()
                .filter(|(_, s)| s.id.is_some_and(|id| m.2.contains(&(id as i64))))
                .map(|(i, _)| i)
                .collect();
        }
        media.programs.push(p);
    }
}

// ---------------------------------------------------------------------------------------
// HLS

fn hls(media: &mut Media, path: &str, d: &dyn Demuxer) {
    let text = String::from_utf8_lossy(&head(path, 1 << 20)).into_owned();
    if let Some(first) = text.lines().map(str::trim).find(|l| !l.is_empty() && !l.starts_with('#')) {
        // segments are named relative to the playlist
        let dir = match path.rfind('/') {
            Some(i) if !first.contains("://") && !first.starts_with('/') => &path[..=i],
            _ => "",
        };
        let at = d as *const dyn Demuxer as *const ();
        media.warnings.push((crate::log::INFO, format!("[hls @ {at:p}] Opening '{dir}{first}' for reading")));
    }
    media.format.tags.clear();
    media.format.show_ids = true;
    for s in &mut media.streams {
        s.id = Some(0);
        s.duration_ts = None;
        s.tags.push(("variant_bitrate".into(), "0".into()));
        if s.codec_id == CodecId::Aac {
            s.extradata_size = 0;
            s.extradata.clear();
        }
        if s.media == MediaType::Video {
            s.field_order = None;
        }
    }
    media.programs.push(ProgramInfo {
        tags: vec![("variant_bitrate".into(), "0".into())],
        streams: (0..media.streams.len()).collect(),
        ..Default::default()
    });
}

// ---------------------------------------------------------------------------------------
// lavfi

/// The sample format a source filter produces when nothing after it asks for another.
fn lavfi_native_format(graph: &str) -> Option<&'static str> {
    let mut filters = graph.split(',').map(|f| f.trim().split(['=', '@']).next().unwrap_or("").trim());
    let format = match filters.next()? {
        "sine" | "flite" => "s16",
        "anoisesrc" | "aevalsrc" | "hilbert" | "sinc" | "afirsrc" => "dbl",
        "anullsrc" => "u8",
        _ => return None,
    };
    // filters that pass any sample format through
    let neutral = ["atrim", "asetpts", "aloop", "asetnsamples", "aresample", "areverse", "anull", "aselect", "asettb"];
    filters.all(|f| neutral.contains(&f)).then_some(format)
}

fn lavfi(media: &mut Media, graph: &str) {
    media.format.probe_score = 25;
    let native = if graph.contains(';') || graph.contains('[') { None } else { lavfi_native_format(graph) };
    for s in &mut media.streams {
        match s.media {
            MediaType::Video => {
                s.codec_name = "wrapped_avframe".into();
                s.codec_long_name = "AVFrame to AVPacket passthrough".into();
                s.field_order = None;
                // the packet is the frame structure itself
                s.packet_size = Some(424);
                s.no_key_flag = true;
                let rgb = s.pix_fmt.as_deref().is_some_and(|f| {
                    f.starts_with("rgb") || f.starts_with("bgr") || f.starts_with("gbr") || f.starts_with("argb")
                });
                // the stream says nothing; frames carry what the source set
                s.color_range = None;
                s.color_space = None;
                let source = graph.split(['=', ',']).next().unwrap_or("").trim();
                s.frame_color = if rgb {
                    Some(("pc", "gbr"))
                } else {
                    match source {
                        "smptebars" | "pal75bars" | "pal100bars" => Some(("tv", "bt470bg")),
                        "smptehdbars" => Some(("tv", "bt709")),
                        _ => Some(("unknown", "unknown")),
                    }
                };
            }
            MediaType::Audio => {
                if let Some((fmt, name, long, bits)) = match native {
                    Some("s16") => Some(("s16", "pcm_s16le", "PCM signed 16-bit little-endian", 16)),
                    Some("dbl") => Some(("dbl", "pcm_f64le", "PCM 64-bit floating point little-endian", 64)),
                    Some("u8") => Some(("u8", "pcm_u8", "PCM unsigned 8-bit", 8)),
                    _ => None,
                } {
                    s.sample_fmt = Some(fmt);
                    s.codec_name = name.into();
                    s.codec_long_name = long.into();
                    s.bits_per_sample = bits;
                    s.bit_rate = Some(s.sample_rate as i64 * s.channels as i64 * bits);
                }
                s.sample_bytes = (s.bits_per_sample.max(8) / 8) as usize * s.channels.max(1) as usize;
            }
            _ => {}
        }
    }
    media.format.bit_rate = media.streams.iter().map(|s| s.bit_rate).sum::<Option<i64>>().filter(|b| *b > 0);
    media.format.bit_rate_fixed = true;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mp3_frame_headers() {
        // MPEG-1 layer III, 128 kb/s, 44100 Hz, joint stereo
        let h = mp3_header(&[0xff, 0xfb, 0x90, 0x64]).unwrap();
        assert_eq!((h.sample_rate, h.bit_rate, h.samples, h.frame_len, h.xing_at), (44100, 128_000, 1152, 417, 36));
        // MPEG-2 layer III, 64 kb/s, 22050 Hz, mono
        let h = mp3_header(&[0xff, 0xf3, 0x80, 0xc4]).unwrap();
        assert_eq!((h.sample_rate, h.bit_rate, h.samples, h.xing_at), (22050, 64_000, 576, 13));
        assert!(mp3_header(&[0xff, 0xfb, 0xf0, 0x64]).is_none());
        assert!(mp3_header(&[0x49, 0x44, 0x33, 0x04]).is_none());
        assert!(mp3_header(&[0xff]).is_none());
    }

    #[test]
    fn raw_video_tags_and_rounding() {
        assert_eq!(super::super::fourcc_string(raw_video_tag("yuv420p")), "I420");
        assert_eq!(super::super::fourcc_string(raw_video_tag("rgb24")), "RGB[24]");
        assert_eq!(raw_video_tag("nosuch"), 0);
        // 2.5 frames of data are three frames, as ffmpeg rounds its estimate
        assert_eq!(round_div(576_000 * 8 * 25, 46_080_000), 3);
        assert_eq!(round_div(1, 0), 0);
        assert_eq!(rescale(441_000, 44_100, 48_000), 405_169);
    }

    #[test]
    fn matroska_discard_padding_is_read_from_the_tail() {
        // BlockGroup tail: DiscardPadding of 13.5 ms, then a seek head entry
        let tail = [0xa1, 0x81, 0x00, 0x75, 0xa2, 0x84, 0x00, 0xcd, 0xfe, 0x60, 0x1c, 0x53, 0xbb, 0x6b];
        assert_eq!(matroska_discard_padding(&tail), Some(13_500_000));
        assert_eq!(rescale(13_500_000, 48_000, 1_000_000_000), 648);
        // negative, absurd or cut off values are not used
        assert_eq!(matroska_discard_padding(&[0x75, 0xa2, 0x82, 0xff, 0x00]), None);
        assert_eq!(matroska_discard_padding(&[0x75, 0xa2, 0x88, 1, 0, 0, 0, 0, 0, 0, 0]), None);
        assert_eq!(matroska_discard_padding(&[0x75, 0xa2, 0x84, 0x00]), None);
        assert_eq!(matroska_discard_padding(&[1, 2, 3]), None);
    }

    #[test]
    fn piped_input_knows_less() {
        let mut m = Media::default();
        m.format.format_name = "mp3".into();
        m.format.duration = Some(5_000_000);
        m.format.size = Some(81_177);
        let mut fd = m.clone();
        piped(&mut fd, true);
        assert_eq!((fd.format.size, fd.format.duration), (Some(0), Some(5_000_000)));
        piped(&mut m, false);
        assert_eq!((m.format.size, m.format.duration), (None, None));
    }
}
