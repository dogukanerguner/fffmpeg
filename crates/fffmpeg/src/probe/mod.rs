//! Stream information: the human readable dump printed by `fffmpeg` and `fffprobe`
//! ([`dump_input`]) and everything behind `fffprobe`'s structured output.
pub mod frames;
pub mod h264;
pub mod hevc;
pub mod info;
pub mod mp4meta;
pub mod open;
pub mod quirks;
pub mod run;
pub mod writer;

use crate::cli::{spec_matches, StreamIdent};
use fffmpeg_core::rational::rescale;
use fffmpeg_core::registry::FormatDesc;
use fffmpeg_core::traits::Demuxer;
use fffmpeg_core::{MediaType, Rational, Stream};
use info::{Media, StreamInfo, DISPOSITIONS};
use std::fmt::Write as _;

/// Average bit rate of a stream in bits per second (0 if unknown).
pub fn stream_bit_rate(s: &Stream) -> u64 {
    s.params.bit_rate
}

/// ffmpeg's way of printing a rate: `25`, `29.97`, `12800`, `90k`.
fn fmt_fps(d: f64) -> String {
    let v = (d * 100.0).round() as u64;
    if v == 0 {
        format!("{d:.4}")
    } else if v % 100 != 0 {
        format!("{d:.2}")
    } else if v % (100 * 1000) != 0 {
        format!("{d:.0}")
    } else {
        format!("{:.0}k", d / 1000.0)
    }
}

/// A codec tag as ffmpeg prints it: `avc1`, `[27][0][0][0]`.
pub fn fourcc_string(tag: u32) -> String {
    let mut out = String::new();
    for b in tag.to_le_bytes() {
        let printable = b.is_ascii_alphanumeric() || (b != 0 && b" !#$%&'()+,-.;=@[]^_`{}~".contains(&b));
        if printable {
            out.push(b as char);
        } else {
            let _ = write!(out, "[{b}]");
        }
    }
    out
}

fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
        None => String::new(),
    }
}

fn dump_tags(out: &mut String, tags: &[(String, String)], indent: &str) {
    if tags.is_empty() || (tags.len() == 1 && tags[0].0 == "language") {
        return;
    }
    let _ = writeln!(out, "{indent}Metadata:");
    for (k, v) in tags {
        if k == "language" {
            continue;
        }
        let _ = write!(out, "{indent}  {k:<16}: ");
        // control characters end a line; the next one is aligned under the value
        let mut first = true;
        for line in v.split(|c: char| matches!(c, '\u{8}' | '\n' | '\u{b}' | '\u{c}' | '\r')) {
            if !first {
                let _ = write!(out, "\n{indent}  {:<16}: ", "");
            }
            first = false;
            out.push_str(line);
        }
        out.push('\n');
    }
}

/// One `Stream #0:0...` line, in the words of ffmpeg.
pub fn describe_stream_info(file: usize, s: &StreamInfo, show_ids: bool) -> String {
    let mut line = format!("  Stream #{}:{}", file, s.index);
    if let (true, Some(id)) = (show_ids, s.id) {
        let _ = write!(line, "[0x{id:x}]");
    }
    if let Some((_, l)) = s.tags.iter().find(|(k, _)| k == "language") {
        let _ = write!(line, "({l})");
    }
    let _ = write!(line, ": {}: {}", capitalize(s.media.name()), s.codec_name);
    if !s.decoder_name.is_empty() {
        let _ = write!(line, " ({})", s.decoder_name);
    }
    if let Some(profile) = &s.profile {
        let _ = write!(line, " ({profile})");
    }
    if s.codec_tag != 0 {
        let _ = write!(line, " ({} / 0x{:04X})", fourcc_string(s.codec_tag), s.codec_tag);
    }
    match s.media {
        MediaType::Video => {
            if let Some(f) = &s.pix_fmt {
                let _ = write!(line, ", {f}");
                let mut extra: Vec<String> = Vec::new();
                if let Some(r) = s.color_range {
                    extra.push(r.to_string());
                }
                if s.color_space.is_some() || s.color_primaries.is_some() || s.color_transfer.is_some() {
                    let (c, p, t) = (
                        s.color_space.unwrap_or("unknown"),
                        s.color_primaries.unwrap_or("unknown"),
                        s.color_transfer.unwrap_or("unknown"),
                    );
                    extra.push(if c == p && p == t { c.to_string() } else { format!("{c}/{p}/{t}") });
                }
                match s.field_order {
                    Some("progressive") => extra.push("progressive".into()),
                    Some("tt") => extra.push("top first".into()),
                    Some("bb") => extra.push("bottom first".into()),
                    Some("tb") => extra.push("top coded first (swapped)".into()),
                    Some("bt") => extra.push("bottom coded first (swapped)".into()),
                    _ => {}
                }
                if !extra.is_empty() {
                    let _ = write!(line, "({})", extra.join(", "));
                }
            }
            if s.width > 0 {
                let _ = write!(line, ", {}x{}", s.width, s.height);
                let dar = |n: i64, d: i64| Rational::new(s.width as i64 * n, s.height as i64 * d).reduced();
                if let Some((n, d)) = s.codec_sar {
                    let r = dar(n, d);
                    let _ = write!(line, " [SAR {n}:{d} DAR {}:{}]", r.num, r.den);
                }
                if let Some((n, d)) = s.stream_sar {
                    let same = s.codec_sar.is_some_and(|(cn, cd)| cn * d == cd * n);
                    if !same {
                        let r = dar(n, d);
                        let _ = write!(line, ", SAR {n}:{d} DAR {}:{}", r.num, r.den);
                    }
                }
            }
            if let Some(b) = s.bit_rate {
                let _ = write!(line, ", {} kb/s", b / 1000);
            }
            if s.avg_frame_rate.is_valid() && s.avg_frame_rate.num > 0 {
                let _ = write!(line, ", {} fps", fmt_fps(s.avg_frame_rate.as_f64()));
            }
            if s.r_frame_rate.is_valid() && s.r_frame_rate.num > 0 {
                let _ = write!(line, ", {} tbr", fmt_fps(s.r_frame_rate.as_f64()));
            }
            if s.time_base.is_valid() && s.time_base.num > 0 {
                let _ = write!(line, ", {} tbn", fmt_fps(s.time_base.inv().as_f64()));
            }
        }
        MediaType::Audio => {
            if s.sample_rate > 0 {
                let _ = write!(line, ", {} Hz", s.sample_rate);
            }
            if s.channels > 0 {
                match &s.channel_layout {
                    Some(l) => {
                        let _ = write!(line, ", {l}");
                    }
                    None => {
                        let _ = write!(line, ", {} channels", s.channels);
                    }
                }
            }
            if let Some(f) = s.sample_fmt {
                let _ = write!(line, ", {f}");
                let bytes = match f.trim_end_matches('p') {
                    "u8" => 8,
                    "s16" => 16,
                    "s32" | "flt" => 32,
                    _ => 64,
                };
                let raw = if s.codec_id.is_pcm() {
                    s.codec_id.pcm_bits().unwrap_or(0) as i64
                } else {
                    s.bits_per_raw_sample.unwrap_or(0)
                };
                if raw > 0 && raw != bytes {
                    let _ = write!(line, " ({raw} bit)");
                }
            }
            if let Some(b) = s.bit_rate {
                let _ = write!(line, ", {} kb/s", b / 1000);
            }
        }
        _ => {
            if s.width > 0 {
                let _ = write!(line, ", {}x{}", s.width, s.height);
            }
            if let Some(b) = s.bit_rate {
                let _ = write!(line, ", {} kb/s", b / 1000);
            }
        }
    }
    if let Some(t) = s.start_pts {
        if t != 0 && s.time_base.is_valid() {
            let _ = write!(line, ", start {:.6}", t as f64 * s.time_base.as_f64());
        }
    }
    for (bit, name) in DISPOSITIONS.iter().enumerate() {
        if s.disposition >> bit & 1 != 0 {
            let _ = write!(line, " ({})", name.replace('_', " "));
        }
    }
    line.push('\n');
    line
}

/// Start time of the container in microseconds.
pub fn container_start_us(d: &dyn Demuxer) -> Option<i64> {
    d.streams().iter().filter_map(|s| s.start_time.map(|t| rescale(t, s.time_base, Rational::MICROS))).min()
}

fn dump_stream(out: &mut String, index: usize, s: &StreamInfo, show_ids: bool) {
    out.push_str(&describe_stream_info(index, s, show_ids));
    dump_tags(out, &s.tags, "    ");
    if !s.side_data.is_empty() {
        out.push_str("    Side data:\n");
        for sd in &s.side_data {
            match sd {
                info::SideData::DisplayMatrix(m) => {
                    let _ = writeln!(out, "      Display Matrix: rotation of {:.2} degrees", info::display_rotation(m));
                }
                info::SideData::Other(name) => {
                    let _ = writeln!(out, "      {name}");
                }
            }
        }
    }
}

/// The `Input #0, ...` block of an analyzed input.
pub fn dump_media(index: usize, url: &str, m: &Media) -> String {
    let mut out = String::new();
    let f = &m.format;
    for (_, w) in &m.warnings {
        let _ = writeln!(out, "{w}");
    }
    let _ = writeln!(out, "Input #{index}, {}, from '{url}':", f.format_name);
    dump_tags(&mut out, &f.tags, "  ");
    out.push_str("  Duration: ");
    match f.duration {
        Some(d) => {
            let d = d.saturating_add(5000);
            let (secs, us) = (d / 1_000_000, d % 1_000_000);
            let _ = write!(out, "{:02}:{:02}:{:02}.{:02}", secs / 3600, secs / 60 % 60, secs % 60, us / 10_000);
        }
        None => out.push_str("N/A"),
    }
    if let Some(s) = f.start_time {
        let _ = write!(
            out,
            ", start: {}{}.{:06}",
            if s < 0 { "-" } else { "" },
            (s / 1_000_000).abs(),
            (s % 1_000_000).abs()
        );
    }
    out.push_str(", bitrate: ");
    match f.bit_rate {
        Some(b) if b > 0 => {
            let _ = writeln!(out, "{} kb/s", b / 1000);
        }
        _ => out.push_str("N/A\n"),
    }
    if !m.chapters.is_empty() {
        out.push_str("  Chapters:\n");
        for (i, c) in m.chapters.iter().enumerate() {
            let tb = c.time_base.as_f64();
            let _ = writeln!(
                out,
                "    Chapter #{index}:{i}: start {:.6}, end {:.6}",
                c.start as f64 * tb,
                c.end as f64 * tb
            );
            dump_tags(&mut out, &c.tags, "      ");
        }
    }
    let mut printed = vec![false; m.streams.len()];
    for p in &m.programs {
        let name = p.tags.iter().find(|(k, _)| k == "name").map_or("", |(_, v)| v.as_str());
        let _ = writeln!(out, "  Program {} {name}", p.id);
        dump_tags(&mut out, &p.tags, "    ");
        for &i in &p.streams {
            if let Some(s) = m.streams.get(i) {
                dump_stream(&mut out, index, s, f.show_ids);
                printed[i] = true;
            }
        }
    }
    if !m.programs.is_empty() && printed.iter().any(|p| !p) {
        out.push_str("  No Program\n");
    }
    for (i, s) in m.streams.iter().enumerate() {
        if !printed[i] {
            dump_stream(&mut out, index, s, f.show_ids);
        }
    }
    out
}

/// The `Input #0, ...` block.
pub fn dump_input(index: usize, url: &str, format: &FormatDesc, d: &dyn Demuxer) -> String {
    dump_media(index, url, &info::analyze(url, format, d, &fffmpeg_core::Options::new()))
}

/// ffmpeg's profile number of E-AC-3 with Dolby Atmos.
const EAC3_PROFILE_ATMOS: i32 = 30;

/// The streams of `d` with what only the first packets tell filled in: an AAC stream
/// that signals SBR / parametric stereo implicitly looks like plain AAC-LC at half the
/// sample rate until its first frame is read. For that the file is opened a second
/// time, so only regular files are examined.
pub fn refined_streams(url: &str, format: &FormatDesc, d: &dyn Demuxer) -> Vec<Stream> {
    use fffmpeg_core::CodecId;
    let mut streams = d.streams().to_vec();
    // codecs whose first packet says more than the container
    let wanted = |s: &Stream| match s.params.codec_id {
        CodecId::Aac => cfg!(feature = "aac"),
        CodecId::Ac3 | CodecId::Eac3 => cfg!(feature = "ac3"),
        _ => false,
    };
    let mut todo = streams.iter().filter(|s| wanted(s)).count();
    if todo == 0 || !std::path::Path::new(url).is_file() {
        return streams;
    }
    let options = fffmpeg_core::Options::new();
    let Ok((_, mut second)) = crate::pipeline::open_demuxer(crate::registry(), url, Some(format.name), &options) else {
        return streams;
    };
    let mut seen = vec![false; streams.len()];
    for _ in 0..2000 {
        if todo == 0 {
            break;
        }
        let packet = match second.read_packet() {
            Ok(p) => p,
            Err(fffmpeg_core::Error::Again) => continue,
            Err(_) => break,
        };
        let i = packet.stream_index;
        if i >= streams.len() || seen[i] || !wanted(&streams[i]) || packet.data.is_empty() {
            continue;
        }
        seen[i] = true;
        todo -= 1;
        #[cfg(feature = "aac")]
        if streams[i].params.codec_id == CodecId::Aac {
            if let Ok(info) = fffmpeg_aac::decoder::stream_info(&streams[i].params, &packet.data) {
                let p = &mut streams[i].params;
                p.profile = Some(info.profile);
                p.sample_rate = info.sample_rate;
                p.channels = info.channels;
            }
        }
        #[cfg(feature = "ac3")]
        if matches!(streams[i].params.codec_id, CodecId::Ac3 | CodecId::Eac3) {
            // the channel layout (5.1(side), 7.1 with a dependent substream), Atmos
            if let Some(info) = fffmpeg_ac3::decoder::stream_info(&packet.data) {
                let p = &mut streams[i].params;
                p.channels = info.channels as u16;
                p.channel_mask = info.channel_mask;
                p.sample_rate = info.sample_rate;
                if p.bit_rate == 0 || info.bit_rate as u64 > p.bit_rate {
                    p.bit_rate = info.bit_rate as u64;
                }
                if info.atmos {
                    p.profile = Some(EAC3_PROFILE_ATMOS);
                }
            }
        }
    }
    streams
}

/// Does `-select_streams` keep this stream?
pub fn stream_selected(select: Option<&str>, streams: &[Stream], idx: usize) -> bool {
    match select {
        None => true,
        Some(spec) => {
            let media = streams[idx].media_type();
            let type_index = streams[..idx].iter().filter(|s| s.media_type() == media).count();
            spec_matches(spec, StreamIdent { media, index: idx, type_index })
        }
    }
}

fn fmt_rate(r: Rational) -> String {
    let v = r.as_f64();
    if (v - v.round()).abs() < 1e-9 {
        format!("{}", v.round() as i64)
    } else {
        let s = format!("{v:.2}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// One line describing a stream from its parameters alone (the streams of an output, which
/// no demuxer has analyzed). The input banner uses [`describe_stream_info`].
pub fn describe_stream(file: usize, s: &Stream) -> String {
    let p = &s.params;
    let mut line = format!("  Stream #{}:{}", file, s.index);
    if let Some(l) = s.language() {
        let _ = write!(line, "({l})");
    }
    let _ = write!(line, ": {}: {}", capitalize(p.media_type.name()), p.codec_id.name());
    if let Some(profile) = profile_name(s) {
        let _ = write!(line, " ({profile})");
    }
    match p.media_type {
        MediaType::Video => {
            if let Some(f) = p.pix_fmt {
                let _ = write!(line, ", {}", f.name());
                let mut extra = Vec::new();
                match p.color.range {
                    fffmpeg_core::ColorRange::Limited => extra.push("tv"),
                    fffmpeg_core::ColorRange::Full => extra.push("pc"),
                    fffmpeg_core::ColorRange::Unspecified => {}
                }
                if p.color.matrix != fffmpeg_core::ColorMatrix::Unspecified {
                    extra.push(p.color.matrix.name());
                }
                if !extra.is_empty() {
                    let _ = write!(line, "({})", extra.join(", "));
                }
            }
            if p.width > 0 {
                let _ = write!(line, ", {}x{}", p.width, p.height);
                if p.sar.is_valid() && p.height > 0 {
                    let dar = Rational::new(p.width as i64 * p.sar.num, p.height as i64 * p.sar.den).reduced();
                    let sar = p.sar.reduced();
                    let _ = write!(line, " [SAR {}:{} DAR {}:{}]", sar.num, sar.den, dar.num, dar.den);
                }
            }
            if p.bit_rate > 0 {
                let _ = write!(line, ", {} kb/s", p.bit_rate / 1000);
            }
            if p.frame_rate.is_valid() {
                let _ = write!(line, ", {} fps", fmt_rate(p.frame_rate));
            }
            if s.time_base.is_valid() {
                let _ = write!(line, ", {} tbn", fmt_tbn(s.time_base));
            }
        }
        MediaType::Audio => {
            if p.sample_rate > 0 {
                let _ = write!(line, ", {} Hz", p.sample_rate);
            }
            if p.channels > 0 {
                let _ = write!(line, ", {}", layout_name(p));
            }
            if let Some(f) = p.sample_fmt {
                let _ = write!(line, ", {}", f.name());
            }
            if p.bit_rate > 0 {
                let _ = write!(line, ", {} kb/s", p.bit_rate / 1000);
            }
        }
        _ => {}
    }
    let mut flags = Vec::new();
    if s.disposition.default {
        flags.push("default");
    }
    if s.disposition.forced {
        flags.push("forced");
    }
    if s.disposition.attached_pic {
        flags.push("attached pic");
    }
    for f in flags {
        let _ = write!(line, " ({f})");
    }
    line.push('\n');
    line
}

fn fmt_tbn(tb: Rational) -> String {
    let v = tb.inv().as_f64();
    if v >= 1000.0 && (v / 1000.0).fract() == 0.0 {
        format!("{}k", (v / 1000.0) as i64)
    } else {
        fmt_rate(tb.inv())
    }
}

fn profile_name(s: &Stream) -> Option<&'static str> {
    use fffmpeg_core::CodecId;
    match (s.params.codec_id, s.params.profile?) {
        (CodecId::Aac, 0) => Some("Main"),
        (CodecId::Aac, 1) => Some("LC"),
        (CodecId::Aac, 2) => Some("SSR"),
        (CodecId::Aac, 3) => Some("LTP"),
        (CodecId::Aac, 4) => Some("HE-AAC"),
        (CodecId::Aac, 28) => Some("HE-AACv2"),
        (CodecId::Eac3, EAC3_PROFILE_ATMOS) => Some("Dolby Digital Plus + Dolby Atmos"),
        _ => None,
    }
}

/// Layout name of an audio stream: its channel mask when known, else by count.
fn layout_name(p: &fffmpeg_core::CodecParameters) -> String {
    if p.channel_mask != 0 && p.channel_mask.count_ones() == p.channels as u32 {
        fffmpeg_core::sample::channel_mask_layout_name(p.channel_mask)
    } else if p.codec_id == fffmpeg_core::CodecId::Alac && (1..=8).contains(&p.channels) {
        fffmpeg_core::sample::channel_mask_layout_name(fffmpeg_core::sample::alac_channel_mask(p.channels))
    } else {
        fffmpeg_core::sample::channel_layout_name(p.channels)
    }
}

/// ffmpeg's name and long name for one of our demuxers (`mov,mp4,m4a,3gp,3g2,mj2`,
/// `matroska,webm`): what `Input #0, <name>,` and `-formats` show. A still image file is
/// listed as `image2`; which pipe demuxer ffmpeg would pick is decided per file.
pub fn ffmpeg_demuxer_name(format: &FormatDesc) -> (&'static str, &'static str) {
    match format.name {
        "mp4" | "mov" => ("mov,mp4,m4a,3gp,3g2,mj2", "QuickTime / MOV"),
        "matroska" | "webm" => ("matroska,webm", "Matroska / WebM"),
        "image2" => ("image2", "image2 sequence"),
        "lavfi" => ("lavfi", "Libavfilter virtual input device"),
        _ => (format.name, format.long_name),
    }
}
