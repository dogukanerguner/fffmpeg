//! Filters that live next to the graph because they need more than a filter crate has:
//! `movie` / `amovie` (open a file through the registry and decode it) and `metadata` /
//! `ametadata` (work on the per-frame metadata of either media type).
use fffmpeg_core::expr::Expr;
use fffmpeg_core::traits::{Decoder, Demuxer, Filter, FilterOutput, LinkInfo};
use fffmpeg_core::{flog, Error, FilterDesc, Frame, MediaType, Options, Rational, Registry, Result};
use std::collections::VecDeque;
use std::io::Write;

pub fn register(reg: &mut Registry) {
    let mut add = |name: &'static str,
                   description: &'static str,
                   positional: &'static [&'static str],
                   make: fn(&Options) -> Result<Box<dyn Filter>>,
                   signature: &'static str| {
        if reg.filter(name).is_none() {
            reg.add_filter(FilterDesc { name, description, positional, make, signature });
        }
    };
    const META_POS: &[&str] = &["mode", "key", "value", "function", "expr", "file", "direct"];
    add("metadata", "Manipulate video frame metadata.", META_POS, |o| make_metadata(o, MediaType::Video), "V->V");
    add("ametadata", "Manipulate audio frame metadata.", META_POS, |o| make_metadata(o, MediaType::Audio), "A->A");
    const MOVIE_POS: &[&str] = &["filename"];
    add("movie", "Read from a movie source.", MOVIE_POS, |o| make_movie(o, MediaType::Video), "|->N");
    add("amovie", "Read audio from a movie source.", MOVIE_POS, |o| make_movie(o, MediaType::Audio), "|->N");
}

// ------------------------------------------------------------------------------------------
// metadata / ametadata

#[derive(Clone, Copy, PartialEq, Debug)]
enum Mode {
    Select,
    Add,
    Modify,
    Delete,
    Print,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Function {
    SameStr,
    StartsWith,
    Less,
    Equal,
    Greater,
    Expr,
    EndsWith,
}

enum Sink {
    Log,
    Stdout,
    File(std::io::BufWriter<std::fs::File>),
}

struct MetadataFilter {
    media: MediaType,
    name: &'static str,
    mode: Mode,
    key: Option<String>,
    value: Option<String>,
    function: Function,
    expr: Option<Expr>,
    sink: Sink,
    direct: bool,
    count: u64,
}

/// A time as ffmpeg prints it next to a timestamp, as its output shows: six digits
/// after the integer part, trailing zeros dropped (`1.021678`, `33366.700033`), and six
/// significant digits below one (`0.0928798`).
pub fn fmt_time(v: f64) -> String {
    if !v.is_finite() || v.abs() < 1.0 {
        return fmt_g6(v);
    }
    let s = format!("{v:.6}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s == "-0" {
        "0".to_string()
    } else {
        s.to_string()
    }
}

/// `%g` with six significant digits, as C prints a time in seconds.
pub fn fmt_g6(v: f64) -> String {
    if v == 0.0 {
        return "0".to_string();
    }
    if !v.is_finite() {
        return if v.is_nan() {
            "nan".into()
        } else if v > 0.0 {
            "inf".into()
        } else {
            "-inf".into()
        };
    }
    let exp = v.abs().log10().floor() as i32;
    // the rounding may carry into the next decade
    let sci = format!("{:.5e}", v);
    let (mant, e) = sci.split_once('e').unwrap_or((&sci, "0"));
    let e: i32 = e.parse().unwrap_or(exp);
    if !(-4..6).contains(&e) {
        let mant = mant.trim_end_matches('0').trim_end_matches('.');
        return format!("{mant}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs());
    }
    let decimals = (5 - e).max(0) as usize;
    let s = format!("{:.*}", decimals, v);
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    }
}

fn make_metadata(o: &Options, media: MediaType) -> Result<Box<dyn Filter>> {
    let name = if media == MediaType::Video { "metadata" } else { "ametadata" };
    let mode = match o.get("mode").unwrap_or("select") {
        "select" | "0" => Mode::Select,
        "add" | "1" => Mode::Add,
        "modify" | "2" => Mode::Modify,
        "delete" | "3" => Mode::Delete,
        "print" | "4" => Mode::Print,
        other => return Err(Error::arg(format!("{name}: unknown mode '{other}'"))),
    };
    let function = match o.get("function").unwrap_or("same_str") {
        "same_str" | "0" => Function::SameStr,
        "starts_with" | "1" => Function::StartsWith,
        "less" | "2" => Function::Less,
        "equal" | "3" => Function::Equal,
        "greater" | "4" => Function::Greater,
        "expr" | "5" => Function::Expr,
        "ends_with" | "6" => Function::EndsWith,
        other => return Err(Error::arg(format!("{name}: unknown function '{other}'"))),
    };
    let key = o.get("key").map(str::to_string);
    let value = o.get("value").map(str::to_string);
    if key.is_none() && !matches!(mode, Mode::Print | Mode::Delete) {
        return Err(Error::arg("The 'key' option must be set for the select, add and modify modes."));
    }
    if value.is_none() && matches!(mode, Mode::Add | Mode::Modify) {
        return Err(Error::arg("Missing key and/or value option for the add and modify modes."));
    }
    let expr = match (function, o.get("expr")) {
        (Function::Expr, Some(e)) => Some(Expr::parse(e, &["VALUE1", "VALUE2", "FRAMEVAL", "USERVAL"])?),
        (Function::Expr, None) => return Err(Error::arg("The 'expr' option must be set for the expr function.")),
        _ => None,
    };
    let sink = match (mode, o.get("file")) {
        (Mode::Print, Some("-")) => Sink::Stdout,
        (Mode::Print, Some(path)) if !path.is_empty() => {
            Sink::File(std::io::BufWriter::new(std::fs::File::create(path).map_err(Error::Io)?))
        }
        _ => Sink::Log,
    };
    Ok(Box::new(MetadataFilter {
        media,
        name,
        mode,
        key,
        value,
        function,
        expr,
        sink,
        direct: o.get_bool("direct", false),
        count: 0,
    }))
}

/// A leading number as C's `sscanf("%f")` reads it; `None` when there is none.
fn leading_number(s: &str) -> Option<f64> {
    let t = s.trim_start();
    let mut end = 0;
    for (i, _) in t.char_indices().chain(std::iter::once((t.len(), ' '))) {
        if i > 0 && t[..i].parse::<f64>().is_ok() {
            end = i;
        }
    }
    if end == 0 {
        None
    } else {
        t[..end].parse().ok()
    }
}

impl MetadataFilter {
    fn matches(&self, have: &str) -> bool {
        let Some(want) = self.value.as_deref() else { return true };
        match self.function {
            Function::SameStr => have == want,
            Function::StartsWith => have.starts_with(want),
            Function::EndsWith => have.ends_with(want),
            Function::Less | Function::Equal | Function::Greater | Function::Expr => {
                let (Some(a), Some(b)) = (leading_number(have), leading_number(want)) else { return false };
                match self.function {
                    // ffmpeg's comparisons have a tolerance: equal values are both
                    // "less" and "greater" (seen on its output)
                    Function::Less => a - b < f32::EPSILON as f64,
                    Function::Equal => (a - b).abs() < f32::EPSILON as f64,
                    Function::Greater => b - a < f32::EPSILON as f64,
                    _ => self.expr.as_ref().is_some_and(|e| e.eval(&[a, b, a, b]) != 0.0),
                }
            }
        }
    }

    fn emit(&mut self, text: &str) {
        match &mut self.sink {
            Sink::Log => flog::info(self.name, text),
            Sink::Stdout => {
                let out = std::io::stdout();
                let mut out = out.lock();
                let _ = out.write_all(text.as_bytes());
                let _ = out.flush();
            }
            Sink::File(f) => {
                let _ = f.write_all(text.as_bytes());
                if self.direct {
                    let _ = f.flush();
                }
            }
        }
    }
}

impl Filter for MetadataFilter {
    fn inputs(&self) -> Vec<MediaType> {
        vec![self.media]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![self.media]
    }
    fn takes_any_sample_format(&self) -> bool {
        true
    }
    fn wants_source_frames(&self) -> bool {
        true
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        Ok(vec![inputs.first().cloned().ok_or_else(|| Error::arg("metadata: no input"))?])
    }
    fn push(&mut self, _pad: usize, mut frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let n = self.count;
        self.count += 1;
        let key = self.key.clone();
        let current: Option<String> = match (&key, frame.metadata()) {
            (Some(k), Some(m)) => m.0.iter().find(|(kk, _)| kk == k).map(|(_, v)| v.clone()),
            _ => None,
        };
        match self.mode {
            Mode::Select => {
                if current.as_deref().is_some_and(|v| self.matches(v)) {
                    out.push((0, frame));
                }
                return Ok(());
            }
            Mode::Add => {
                if current.is_none() {
                    if let (Some(k), Some(v)) = (&key, &self.value) {
                        frame.set_meta(k, v.clone());
                    }
                }
            }
            Mode::Modify => {
                if current.is_some() {
                    if let (Some(k), Some(v)) = (&key, &self.value) {
                        frame.set_meta(k, v.clone());
                    }
                }
            }
            Mode::Delete => match &key {
                None => *frame.metadata_slot() = None,
                Some(k) => {
                    if current.as_deref().is_some_and(|v| self.matches(v)) {
                        let slot = frame.metadata_slot();
                        if let Some(m) = slot {
                            m.0.retain(|(kk, _)| kk != k);
                            if m.0.is_empty() {
                                *slot = None;
                            }
                        }
                    }
                }
            },
            Mode::Print => {
                let mut text = String::new();
                let tb = frame.time_base();
                let head = |text: &mut String| {
                    let (pts, time) = match frame.pts() {
                        Some(p) => (p.to_string(), fmt_time(p as f64 * tb.as_f64())),
                        None => ("NOPTS".to_string(), "NOPTS".to_string()),
                    };
                    text.push_str(&format!("frame:{n:<4} pts:{pts:<7} pts_time:{time}\n"));
                };
                match (&key, frame.metadata()) {
                    (None, Some(m)) if !m.0.is_empty() => {
                        head(&mut text);
                        for (k, v) in &m.0 {
                            text.push_str(&format!("{k}={v}\n"));
                        }
                    }
                    (Some(k), _) => {
                        if let Some(v) = current.as_deref().filter(|v| self.matches(v)) {
                            head(&mut text);
                            text.push_str(&format!("{k}={v}\n"));
                        }
                    }
                    _ => {}
                }
                if !text.is_empty() {
                    self.emit(&text);
                }
            }
        }
        out.push((0, frame));
        Ok(())
    }
    fn flush(&mut self, _out: &mut FilterOutput) -> Result<()> {
        if let Sink::File(f) = &mut self.sink {
            let _ = f.flush();
        }
        Ok(())
    }
}

// ------------------------------------------------------------------------------------------
// movie / amovie

struct MovieStream {
    /// Index of the stream in the file.
    index: usize,
    media: MediaType,
    decoder: Box<dyn Decoder>,
    info: Option<LinkInfo>,
    /// Timestamp offset (in the stream's time base) added by `loop`.
    offset: i64,
    /// End of the last frame, in the frame's time base.
    last_end: i64,
    frame_rate: Rational,
    done: bool,
}

struct Movie {
    name: &'static str,
    demuxer: Box<dyn Demuxer>,
    streams: Vec<MovieStream>,
    /// Frames decoded while finding out the formats.
    pending: VecDeque<(usize, Frame)>,
    loops_left: i64,
    seek_us: i64,
    eof: bool,
}

fn make_movie(o: &Options, default_media: MediaType) -> Result<Box<dyn Filter>> {
    let name = if default_media == MediaType::Video { "movie" } else { "amovie" };
    let filename = o.get("filename").filter(|f| !f.is_empty()).ok_or_else(|| Error::arg("No filename provided!"))?;
    let format = o.get("format_name").or_else(|| o.get("f"));
    let reg = crate::registry();
    let mut fopts = Options::new();
    if let Some(fo) = o.get("format_opts") {
        fopts = Options::parse(fo, ':');
    }
    let (_, mut demuxer) = crate::pipeline::open_demuxer(reg, filename, format, &fopts)?;
    let seek = o.get("seek_point").or_else(|| o.get("sp")).map(|s| {
        s.parse::<f64>().map_err(|_| Error::arg(format!("{name}: invalid seek point '{s}'"))).map(|v| (v * 1e6) as i64)
    });
    let seek_us = seek.transpose()?.unwrap_or(0);
    if seek_us > 0 {
        let start = crate::probe::container_start_us(demuxer.as_ref()).unwrap_or(0);
        demuxer.seek(start + seek_us)?;
    }
    // which streams
    let all = demuxer.streams().to_vec();
    let nth = |media: MediaType, n: usize| all.iter().filter(|s| s.media_type() == media).nth(n).map(|s| s.index);
    let mut chosen: Vec<usize> = Vec::new();
    let spec = o.get("streams").or_else(|| o.get("s"));
    let si: i64 = match o.get("stream_index").or_else(|| o.get("si")) {
        Some(v) => v.parse().map_err(|_| Error::arg(format!("{name}: invalid stream index '{v}'")))?,
        None => -1,
    };
    if let Some(spec) = spec {
        for part in spec.split('+').filter(|p| !p.is_empty()) {
            let idx = match part {
                "dv" => nth(MediaType::Video, 0),
                "da" => nth(MediaType::Audio, 0),
                p => {
                    if let Ok(i) = p.parse::<usize>() {
                        all.get(i).map(|s| s.index)
                    } else if let Some(rest) = p.strip_prefix("v:").or_else(|| p.strip_prefix("a:")) {
                        let media = if p.starts_with('v') { MediaType::Video } else { MediaType::Audio };
                        rest.parse::<usize>().ok().and_then(|n| nth(media, n))
                    } else if p == "v" {
                        nth(MediaType::Video, 0)
                    } else if p == "a" {
                        nth(MediaType::Audio, 0)
                    } else {
                        None
                    }
                }
            };
            chosen.push(
                idx.ok_or_else(|| Error::arg(format!("No matching stream for specifier '{part}' in '{filename}'")))?,
            );
        }
    } else if si >= 0 {
        let s = all.get(si as usize).ok_or_else(|| Error::arg(format!("{name}: no stream {si} in '{filename}'")))?;
        if s.media_type() != default_media {
            return Err(Error::arg(format!("{name}: stream {si} of '{filename}' is not {}", default_media.name())));
        }
        chosen.push(s.index);
    } else {
        chosen.push(
            nth(default_media, 0)
                .ok_or_else(|| Error::arg(format!("No {} stream found in '{filename}'", default_media.name())))?,
        );
    }
    if chosen.is_empty() {
        return Err(Error::arg(format!("{name}: no streams selected")));
    }
    let dec_opts = Options::new();
    let mut streams = Vec::new();
    for idx in chosen {
        let st = all.iter().find(|s| s.index == idx).ok_or_else(|| Error::invalid("movie: stream vanished"))?;
        let media = st.media_type();
        if !matches!(media, MediaType::Video | MediaType::Audio) {
            return Err(Error::arg(format!("{name}: stream {idx} of '{filename}' is neither video nor audio")));
        }
        let decoder = reg.make_decoder(&st.params, &dec_opts)?;
        streams.push(MovieStream {
            index: idx,
            media,
            decoder,
            info: None,
            offset: 0,
            last_end: 0,
            frame_rate: st.params.frame_rate,
            done: false,
        });
    }
    let loops: i64 = o.get_or("loop", 1);
    Ok(Box::new(Movie {
        name,
        demuxer,
        streams,
        pending: VecDeque::new(),
        loops_left: if loops == 0 { i64::MAX } else { loops - 1 },
        seek_us,
        eof: false,
    }))
}

fn info_of(f: &Frame, rate: Rational) -> LinkInfo {
    match f {
        Frame::Video(v) => {
            let rate = if rate.is_valid() { rate } else { Rational::ZERO };
            let mut li = LinkInfo::video(v.width, v.height, v.format, rate, v.time_base);
            li.sar = if v.sar.is_valid() { v.sar } else { Rational::new(1, 1) };
            li.color = v.color;
            li
        }
        Frame::Audio(a) => {
            let mut li = LinkInfo::audio(a.sample_rate, a.channels() as u16);
            li.time_base = a.time_base;
            li
        }
    }
}

impl Movie {
    /// Take what decoder `i` has ready.
    fn drain(&mut self, i: usize, out: &mut Vec<(usize, Frame)>) -> Result<()> {
        loop {
            let s = &mut self.streams[i];
            match s.decoder.receive_frame() {
                Ok(mut f) => {
                    if s.offset != 0 {
                        f.set_pts(f.pts().map(|p| p + s.offset));
                    }
                    let end = match &f {
                        Frame::Video(v) => v.pts.unwrap_or(s.last_end) + v.duration.max(0),
                        Frame::Audio(a) => a.pts.unwrap_or(s.last_end) + a.duration(),
                    };
                    s.last_end = s.last_end.max(end);
                    if s.info.is_none() {
                        s.info = Some(info_of(&f, s.frame_rate));
                    }
                    out.push((i, f));
                }
                Err(Error::Again) | Err(Error::Eof) => return Ok(()),
                Err(e) => return Err(e),
            }
        }
    }

    /// Read one packet and decode it; `Err(Eof)` when the file (and its loops) is over.
    fn step(&mut self, out: &mut Vec<(usize, Frame)>) -> Result<()> {
        if self.eof {
            return Err(Error::Eof);
        }
        match self.demuxer.read_packet() {
            Ok(p) => {
                if let Some(i) = self.streams.iter().position(|s| s.index == p.stream_index) {
                    match self.streams[i].decoder.send_packet_owned(p) {
                        Ok(()) | Err(Error::Again) => {}
                        Err(Error::InvalidData(m)) => {
                            flog::warning(self.name, &format!("Decode error: {m}"));
                        }
                        Err(e) => return Err(e),
                    }
                    self.drain(i, out)?;
                }
                Ok(())
            }
            Err(Error::Eof) => {
                for i in 0..self.streams.len() {
                    if !self.streams[i].done {
                        let _ = self.streams[i].decoder.flush();
                        self.drain(i, out)?;
                    }
                }
                if self.loops_left > 0 {
                    self.loops_left -= 1;
                    let start = crate::probe::container_start_us(self.demuxer.as_ref()).unwrap_or(0);
                    if self.demuxer.seek(start + self.seek_us).is_ok() {
                        for s in &mut self.streams {
                            s.decoder.reset();
                            s.offset = s.last_end;
                        }
                        return Ok(());
                    }
                }
                self.eof = true;
                if out.is_empty() {
                    Err(Error::Eof)
                } else {
                    Ok(())
                }
            }
            Err(e) => Err(e),
        }
    }
}

impl Filter for Movie {
    fn inputs(&self) -> Vec<MediaType> {
        Vec::new()
    }
    fn outputs(&self) -> Vec<MediaType> {
        self.streams.iter().map(|s| s.media).collect()
    }
    fn configure(&mut self, _inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        // decode until the format of every output is known
        let mut got = Vec::new();
        let mut packets = 0;
        while self.streams.iter().any(|s| s.info.is_none()) && packets < 5000 {
            packets += 1;
            match self.step(&mut got) {
                Ok(()) => {}
                Err(Error::Eof) => break,
                Err(e) => return Err(e),
            }
        }
        self.pending.extend(got);
        let all = self.demuxer.streams();
        let mut infos = Vec::new();
        for s in &self.streams {
            let info = match &s.info {
                Some(i) => i.clone(),
                None => {
                    // nothing decodable: what the container says
                    let st = all.iter().find(|x| x.index == s.index);
                    let p = st.map(|x| &x.params);
                    match (s.media, p) {
                        (MediaType::Video, Some(p)) if p.width > 0 && p.height > 0 && p.pix_fmt.is_some() => {
                            LinkInfo::video(
                                p.width,
                                p.height,
                                p.pix_fmt.unwrap_or(fffmpeg_core::PixelFormat::Yuv420p),
                                p.frame_rate,
                                st.map_or(Rational::new(1, 25), |x| x.time_base),
                            )
                        }
                        (MediaType::Audio, Some(p)) if p.sample_rate > 0 && p.channels > 0 => {
                            LinkInfo::audio(p.sample_rate, p.channels)
                        }
                        _ => {
                            return Err(Error::invalid(format!(
                                "{}: stream {} has no decodable frames",
                                self.name, s.index
                            )))
                        }
                    }
                }
            };
            infos.push(info);
        }
        Ok(infos)
    }
    fn push(&mut self, _pad: usize, _frame: Frame, _out: &mut FilterOutput) -> Result<()> {
        Err(Error::invalid("movie: a source has no inputs"))
    }
    fn is_finite_source(&self) -> bool {
        self.loops_left != i64::MAX
    }
    fn pull(&mut self, out: &mut FilterOutput) -> Result<()> {
        if !self.pending.is_empty() {
            out.extend(self.pending.drain(..));
            return Ok(());
        }
        let mut got = Vec::new();
        // some packets yield nothing (decoder delay): go on until something comes out
        loop {
            match self.step(&mut got) {
                Ok(()) if got.is_empty() => continue,
                Ok(()) => break,
                Err(Error::Eof) => {
                    if got.is_empty() {
                        return Err(Error::Eof);
                    }
                    break;
                }
                Err(e) => return Err(e),
            }
        }
        out.extend(got);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fffmpeg_core::{PixelFormat, VideoFrame};

    fn frame(n: i64, meta: &[(&str, &str)]) -> Frame {
        let mut v = VideoFrame::new(PixelFormat::Gray8, 2, 2);
        v.pts = Some(n * 512);
        v.time_base = Rational::new(1, 12800);
        let mut f = Frame::Video(v);
        for (k, val) in meta {
            f.set_meta(k, *val);
        }
        f
    }

    fn run(args: &str, frames: Vec<Frame>) -> Vec<Frame> {
        let o = fffmpeg_core::registry::parse_filter_args(args, &["mode", "key", "value", "function", "expr", "file"]);
        let mut f = make_metadata(&o, MediaType::Video).unwrap();
        let mut out = Vec::new();
        for fr in frames {
            f.push(0, fr, &mut out).unwrap();
        }
        out.into_iter().map(|(_, f)| f).collect()
    }

    #[test]
    fn g6_formatting() {
        assert_eq!(fmt_time(0.0), "0");
        assert_eq!(fmt_time(0.74322), "0.74322");
        assert_eq!(fmt_time(4096.0 / 44100.0), "0.0928798");
        assert_eq!(fmt_time(1.0216780045), "1.021678");
        assert_eq!(fmt_time(33366.700033), "33366.700033");
        assert_eq!(fmt_time(100100.1001), "100100.1001");
        assert_eq!(fmt_time(40.0), "40");
        assert_eq!(fmt_g6(0.0), "0");
        assert_eq!(fmt_g6(0.04), "0.04");
        assert_eq!(fmt_g6(4096.0 / 44100.0), "0.0928798");
        assert_eq!(fmt_g6(4.0232031), "4.0232");
        assert_eq!(fmt_g6(1234567.0), "1.23457e+06");
        assert_eq!(fmt_g6(0.00001234), "1.234e-05");
        assert_eq!(fmt_g6(100.0), "100");
        assert_eq!(fmt_g6(999999.5), "1e+06");
    }

    #[test]
    fn select_add_modify_delete() {
        // select: the key must exist, and match when a value is given
        let out = run("select:key=a", vec![frame(0, &[]), frame(1, &[("a", "1")])]);
        assert_eq!(out.len(), 1);
        let out = run(
            "select:key=a:value=1.5:function=greater",
            vec![frame(0, &[("a", "1.4")]), frame(1, &[("a", "1.6")]), frame(2, &[("a", "x")])],
        );
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].pts(), Some(512));
        let out = run(
            "select:key=a:value=2:function=expr:expr='gt(VALUE1,VALUE2)'",
            vec![frame(0, &[("a", "1")]), frame(1, &[("a", "3")])],
        );
        assert_eq!(out.len(), 1);
        // add does not replace, modify only replaces
        let out = run("add:key=a:value=new", vec![frame(0, &[("a", "old")]), frame(1, &[])]);
        assert_eq!(out[0].metadata().unwrap().get("a"), Some("old"));
        assert_eq!(out[1].metadata().unwrap().get("a"), Some("new"));
        let out = run("modify:key=a:value=new", vec![frame(0, &[("a", "old")]), frame(1, &[])]);
        assert_eq!(out[0].metadata().unwrap().get("a"), Some("new"));
        assert!(out[1].metadata().is_none());
        let out = run("delete:key=a", vec![frame(0, &[("a", "1"), ("b", "2")]), frame(1, &[("a", "1")])]);
        assert_eq!(out[0].metadata().unwrap().0.len(), 1);
        assert!(out[1].metadata().is_none());
        let out = run("delete", vec![frame(0, &[("a", "1"), ("b", "2")])]);
        assert!(out[0].metadata().is_none());
    }

    #[test]
    fn bad_options() {
        let p = |a: &str| {
            let o = fffmpeg_core::registry::parse_filter_args(a, &["mode", "key", "value"]);
            make_metadata(&o, MediaType::Video).is_err()
        };
        assert!(p("add"));
        assert!(p("add:key=x"));
        assert!(p("select"));
        assert!(p("nope"));
        assert!(!p("print"));
    }
}
