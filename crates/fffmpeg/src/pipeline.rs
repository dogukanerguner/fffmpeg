//! The transcoding engine.
//!
//! Every stage runs on its own thread and talks to its neighbours through bounded
//! channels, so demuxing, decoding, filtering, encoding and muxing of all streams
//! proceed in parallel with natural back-pressure:
//!
//! ```text
//! demux ─┬─► decode ─► filter graph ─► encode ─┬─► mux
//!        └──────────── stream copy ────────────┘
//! ```
use crate::cli::{spec_matches, CommandLine, FileOpts, StreamIdent};
use crate::graph::Graph;
use crate::{log_error, log_info, log_verbose, log_warn};
use crossbeam_channel::{bounded, Receiver, RecvError, RecvTimeoutError, Sender, TryRecvError};
use fffmpeg_core::options::parse_size;
use fffmpeg_core::rational::{format_time, parse_time, rescale};
use fffmpeg_core::registry::{CodecDesc, FormatDesc, ProbeData};
use fffmpeg_core::traits::{Chapter, Decoder, Demuxer, Encoder, EncoderConfig, LinkInfo, Muxer};
use fffmpeg_core::{
    AudioData, CodecId, CodecParameters, Error, Frame, Input, MediaType, Metadata, Options, Output, Packet,
    PixelFormat, Rational, Registry, Result, SampleFormat, Stream,
};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Options consumed by the front end for inputs (everything else goes to the demuxer / decoders).
const INPUT_KNOWN: &[&str] = &[
    "f",
    "ss",
    "t",
    "to",
    "itsoffset",
    "stream_loop",
    "re",
    "c",
    "accurate_seek",
    "threads",
    "an",
    "vn",
    "sn",
    "dn",
    "autorotate",
    "seek_timestamp",
    "thread_queue_size",
    "hwaccel",
    "hwaccel_output_format",
    "readrate",
];

/// Options consumed by the front end for outputs (everything else goes to the muxer / encoders).
const OUTPUT_KNOWN: &[&str] = &[
    "f",
    "ss",
    "t",
    "to",
    "c",
    "filter",
    "map",
    "an",
    "vn",
    "sn",
    "dn",
    "b",
    "r",
    "s",
    "pix_fmt",
    "ar",
    "ac",
    "frames",
    "metadata",
    "shortest",
    "map_metadata",
    "map_chapters",
    "disposition",
    "aspect",
    "fps_mode",
    "threads",
    "sample_fmt",
    "tag",
    "fs",
    "timestamp",
    "copyts",
    "start_at_zero",
    "bitexact",
    "vol",
    "max_muxing_queue_size",
    "avoid_negative_ts",
    "strict",
    "copytb",
    "muxdelay",
    "muxpreload",
    "bsf",
];

/// State shared by all threads of a run.
#[derive(Default)]
pub struct Shared {
    /// Graceful stop requested (Ctrl-C): inputs stop reading, everything is flushed and finalized.
    pub stop: AtomicBool,
    pub failed: AtomicBool,
    pub error: Mutex<Option<String>>,
    /// Frames of the primary video stream written so far.
    pub frames: AtomicU64,
    pub bytes: AtomicU64,
    pub out_time_us: AtomicI64,
    pub decode_errors: AtomicU64,
    pub packets_out: AtomicU64,
    pub done: AtomicBool,
}

impl Shared {
    fn fail(&self, context: &str, e: &Error) {
        self.failed.store(true, Ordering::SeqCst);
        self.stop.store(true, Ordering::SeqCst);
        let mut g = self.error.lock().unwrap();
        if g.is_none() {
            *g = Some(format!("{context}: {e}"));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------------------------

pub struct InputFile {
    pub index: usize,
    pub url: String,
    pub format: &'static FormatDesc,
    pub demuxer: Box<dyn Demuxer>,
    pub streams: Vec<Stream>,
    pub opts: FileOpts,
    /// Added to every timestamp (microseconds).
    ts_offset_us: i64,
    /// Stop reading at this (offset-adjusted) time.
    end_us: Option<i64>,
    /// Frames before time zero are discarded after decoding (accurate seek).
    seeking: bool,
    loops: i64,
    realtime: bool,
}

fn time_opt(fo: &FileOpts, name: &str) -> Result<Option<i64>> {
    match fo.get(name) {
        None => Ok(None),
        Some(v) => parse_time(v).map(Some).ok_or_else(|| Error::arg(format!("invalid time '{v}' for option '{name}'"))),
    }
}

/// Open an input URL and find its demuxer. Shared with fffprobe.
pub fn open_demuxer(
    reg: &'static Registry,
    url: &str,
    forced_format: Option<&str>,
    options: &Options,
) -> Result<(&'static FormatDesc, Box<dyn Demuxer>)> {
    if let Some(name) = forced_format {
        let desc =
            reg.demuxer_by_name(name).ok_or_else(|| Error::not_found(format!("unknown input format '{name}'")))?;
        let input = if desc.no_file { Input::null(url) } else { Input::open_with(url, options)? };
        let d = (desc.demuxer.unwrap())(input, options).map_err(|e| annotate(url, e))?;
        return Ok((desc, d));
    }
    if fffmpeg_core::io::is_network_url(url) {
        // A playlist URL is fetched by its own demuxer: do not download it twice for probing.
        if let Some((desc, score)) = reg.probe(&ProbeData { buf: &[], filename: url }) {
            if desc.no_file && score >= fffmpeg_core::PROBE_EXTENSION {
                let d = (desc.demuxer.unwrap())(Input::null(url), options).map_err(|e| annotate(url, e))?;
                return Ok((desc, d));
            }
        }
    }
    match Input::open_with(url, options) {
        Ok(mut input) => {
            // A socket delivers data at the pace of its sender: start with a small probe and
            // only wait for more while the format is not clear, as ffmpeg does.
            let mut probe_size = 256 * 1024;
            if !input.is_seekable() && fffmpeg_core::io::protocol_of(url).is_some() {
                let mut size = 2048;
                while size < probe_size {
                    match input.peek(size) {
                        Ok(head) if head.len() == size => {
                            let found = reg.probe(&ProbeData { buf: head, filename: url });
                            if found.is_some_and(|(_, score)| score > fffmpeg_core::PROBE_EXTENSION) {
                                probe_size = size;
                            }
                        }
                        // The end of the stream or an error: the full probe below deals with it.
                        _ => break,
                    }
                    size *= 2;
                }
            }
            // A source that fails while probing (stalled or dropped connection) still gets
            // probed with what arrived; with nothing at all the I/O error is the answer.
            let peeked = input.peek(probe_size).map(|b| b.to_vec());
            let head = match peeked {
                Ok(b) => b,
                Err(e) if input.buffered().is_empty() => return Err(e),
                Err(_) => input.buffered().to_vec(),
            };
            let (desc, _score) = reg.probe(&ProbeData { buf: &head, filename: url }).ok_or_else(|| {
                Error::invalid(format!("{url}: could not detect the input format (use -f to force one)"))
            })?;
            let input = if desc.no_file { Input::null(url) } else { input };
            let d = (desc.demuxer.unwrap())(input, options).map_err(|e| annotate(url, e))?;
            Ok((desc, d))
        }
        Err(open_err) => {
            // Not a plain file: maybe a pattern handled by a file-less demuxer (image sequences).
            if let Some((desc, _)) = reg.probe(&ProbeData { buf: &[], filename: url }) {
                if desc.no_file {
                    let d = (desc.demuxer.unwrap())(Input::null(url), options).map_err(|e| annotate(url, e))?;
                    return Ok((desc, d));
                }
            }
            Err(open_err)
        }
    }
}

fn annotate(url: &str, e: Error) -> Error {
    match e {
        Error::InvalidData(m) => Error::InvalidData(format!("{url}: {m}")),
        Error::Unsupported(m) => Error::Unsupported(format!("{url}: {m}")),
        Error::Eof => Error::InvalidData(format!("{url}: unexpected end of file")),
        other => other,
    }
}

fn open_input(reg: &'static Registry, fo: &FileOpts, index: usize) -> Result<InputFile> {
    let mut options = fo.private_options(INPUT_KNOWN, None);
    // Friendly aliases for raw formats.
    for (short, long) in [
        ("r", "framerate"),
        ("s", "video_size"),
        ("pix_fmt", "pixel_format"),
        ("ar", "sample_rate"),
        ("ac", "channels"),
    ] {
        if let Some(v) = options.get(short).map(str::to_string) {
            if !options.contains(long) {
                options.set(long, v);
            }
        }
    }
    let (format, mut demuxer) = open_demuxer(reg, &fo.url, fo.get("f"), &options)?;
    let streams: Vec<Stream> = demuxer.streams().to_vec();
    if streams.is_empty() {
        return Err(Error::invalid(format!("{}: no streams found", fo.url)));
    }
    let ss = time_opt(fo, "ss")?.unwrap_or(0);
    let t = time_opt(fo, "t")?;
    let to = time_opt(fo, "to")?;
    let itsoffset = time_opt(fo, "itsoffset")?.unwrap_or(0);
    let start_us = streams
        .iter()
        .filter(|s| matches!(s.media_type(), MediaType::Video | MediaType::Audio))
        .filter_map(|s| s.start_time.map(|v| rescale(v, s.time_base, Rational::MICROS)))
        .min()
        .unwrap_or(0);
    let mut seeking = false;
    if ss > 0 {
        seeking = true;
        if let Err(e) = demuxer.seek(start_us + ss) {
            log_verbose!("{}: seek not available ({e}); decoding from the start", fo.url);
        }
    }
    let end_us = match (t, to) {
        (Some(t), _) => Some(t),
        (None, Some(to)) => Some((to - ss).max(0)),
        _ => None,
    };
    let loops = fo.get("stream_loop").and_then(|v| v.parse::<i64>().ok()).unwrap_or(0);
    Ok(InputFile {
        index,
        url: fo.url.clone(),
        format,
        demuxer,
        streams,
        opts: fo.clone(),
        ts_offset_us: -start_us - ss + itsoffset,
        end_us,
        seeking,
        loops,
        realtime: fo.flag("re"),
    })
}

// ---------------------------------------------------------------------------------------------
// Planning
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
enum Source {
    Stream { file: usize, stream: usize },
    Graph { graph: usize, pad: usize },
}

struct OutStreamPlan {
    source: Source,
    media: MediaType,
    ident: StreamIdent,
    /// `None` = stream copy.
    encoder: Option<&'static CodecDesc>,
    codec_id: CodecId,
    /// Source subtitle codec when a text conversion is needed.
    sub_from: Option<CodecId>,
}

struct OutputPlan {
    index: usize,
    url: String,
    format: &'static FormatDesc,
    fo: FileOpts,
    streams: Vec<OutStreamPlan>,
    ss_us: i64,
    end_us: Option<i64>,
}

struct GraphPlan {
    graph: Graph,
    desc: String,
    /// Input stream feeding each graph input.
    inputs: Vec<(usize, usize)>,
    /// `(output file, output stream)` consuming each graph output.
    outputs: Vec<Option<(usize, usize)>>,
}

fn type_index(streams: &[Stream], idx: usize) -> usize {
    streams[..idx].iter().filter(|s| s.media_type() == streams[idx].media_type()).count()
}

fn ident_of(streams: &[Stream], idx: usize) -> StreamIdent {
    StreamIdent { media: streams[idx].media_type(), index: idx, type_index: type_index(streams, idx) }
}

/// Resolve `file[:spec]` (e.g. `0:v`, `1:a:2`, `0:3`, `0`) to the streams it selects.
fn resolve_stream_spec(inputs: &[InputFile], spec: &str) -> Result<Vec<(usize, usize)>> {
    let (file_s, rest) = match spec.split_once(':') {
        Some((f, r)) => (f, r),
        None => (spec, ""),
    };
    let file: usize = file_s.parse().map_err(|_| Error::arg(format!("invalid stream specifier '{spec}'")))?;
    let inp = inputs.get(file).ok_or_else(|| {
        Error::arg(format!("stream specifier '{spec}' refers to input #{file}, which does not exist"))
    })?;
    Ok((0..inp.streams.len()).filter(|&i| spec_matches(rest, ident_of(&inp.streams, i))).map(|i| (file, i)).collect())
}

fn stream_score(s: &Stream) -> u64 {
    let p = &s.params;
    let mut score = match p.media_type {
        MediaType::Video => (p.width * p.height) as u64,
        MediaType::Audio => p.channels as u64 * 1_000_000 + p.sample_rate as u64,
        _ => 0,
    };
    if s.disposition.default {
        score += 1 << 40;
    }
    if s.disposition.attached_pic {
        score = 0;
    }
    score + 1
}

fn find_encoder(
    reg: &'static Registry,
    format: &'static FormatDesc,
    id: CodecId,
    media: MediaType,
) -> Result<&'static CodecDesc> {
    if let Some(e) = reg.encoder(id) {
        return Ok(e);
    }
    // The preferred codec has no encoder in this build: fall back to anything the container accepts.
    if let Some(e) = format.codecs.iter().filter(|c| c.media_type() == media).find_map(|c| reg.encoder(*c)) {
        log_warn!("No encoder for '{}' in this build; using '{}' instead", id, e.name);
        return Ok(e);
    }
    Err(Error::not_found(format!(
        "no encoder for codec '{}' is available in this build (needed for the '{}' muxer); choose one with -c:{}",
        id,
        format.name,
        media.letter()
    )))
}

fn is_text_sub(id: CodecId) -> bool {
    matches!(id, CodecId::Subrip | CodecId::Ass | CodecId::WebVtt | CodecId::MovText | CodecId::Text)
}

struct Plan {
    outputs: Vec<OutputPlan>,
    graphs: Vec<GraphPlan>,
}

fn build_plan(reg: &'static Registry, cl: &CommandLine, inputs: &[InputFile]) -> Result<Plan> {
    // ---- complex filter graphs ----
    let mut graphs: Vec<GraphPlan> = Vec::new();
    let mut used: Vec<Vec<bool>> = inputs.iter().map(|i| vec![false; i.streams.len()]).collect();
    for desc in cl.globals("filter_complex") {
        let graph = Graph::parse(desc, reg)?;
        let mut ins = Vec::new();
        for gi in &graph.inputs {
            let found = match &gi.label {
                Some(label) => {
                    let cands = resolve_stream_spec(inputs, label)?;
                    let pick = cands
                        .iter()
                        .copied()
                        .filter(|&(f, s)| inputs[f].streams[s].media_type() == gi.media)
                        .find(|&(f, s)| !used[f][s])
                        .or_else(|| {
                            cands.iter().copied().find(|&(f, s)| inputs[f].streams[s].media_type() == gi.media)
                        });
                    pick.ok_or_else(|| {
                        Error::arg(format!("filtergraph input [{label}] matches no {} stream", gi.media.name()))
                    })?
                }
                None => {
                    let mut pick = None;
                    'outer: for (f, inp) in inputs.iter().enumerate() {
                        for (s, st) in inp.streams.iter().enumerate() {
                            if st.media_type() == gi.media && !used[f][s] {
                                pick = Some((f, s));
                                break 'outer;
                            }
                        }
                    }
                    pick.ok_or_else(|| {
                        Error::arg(format!(
                            "no unused {} input stream for an unlabeled filtergraph input",
                            gi.media.name()
                        ))
                    })?
                }
            };
            used[found.0][found.1] = true;
            ins.push(found);
        }
        let nout = graph.outputs.len();
        graphs.push(GraphPlan { graph, desc: desc.to_string(), inputs: ins, outputs: vec![None; nout] });
    }

    // ---- outputs ----
    let mut outputs = Vec::new();
    for (oi, fo) in cl.outputs.iter().enumerate() {
        let format: &'static FormatDesc = match fo.get("f") {
            Some(name) => {
                reg.muxer_by_name(name).ok_or_else(|| Error::not_found(format!("unknown output format '{name}'")))?
            }
            None => reg.muxer_for_filename(&fo.url).ok_or_else(|| {
                Error::arg(format!(
                    "unable to choose an output format for '{}'; use a standard extension or -f",
                    fo.url
                ))
            })?,
        };
        let disabled = |m: MediaType| match m {
            MediaType::Video => fo.flag("vn"),
            MediaType::Audio => fo.flag("an"),
            MediaType::Subtitle => fo.flag("sn"),
            MediaType::Data | MediaType::Attachment => fo.flag("dn"),
        };
        // (source, media, explicit)
        let mut picks: Vec<(Source, MediaType, bool)> = Vec::new();
        let maps = fo.all("map");
        if !maps.is_empty() {
            for m in maps {
                let v = m.value.trim();
                if let Some(label) = v.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
                    let mut found = false;
                    for (g, gp) in graphs.iter().enumerate() {
                        for (pad, o) in gp.graph.outputs.iter().enumerate() {
                            if o.label.as_deref() == Some(label) {
                                picks.push((Source::Graph { graph: g, pad }, o.media, true));
                                found = true;
                            }
                        }
                    }
                    if !found {
                        return Err(Error::arg(format!(
                            "output with label '{label}' does not exist in any filtergraph"
                        )));
                    }
                    continue;
                }
                let (negative, v) = match v.strip_prefix('-') {
                    Some(r) => (true, r),
                    None => (false, v),
                };
                let (v, optional) = match v.strip_suffix('?') {
                    Some(r) => (r, true),
                    None => (v, false),
                };
                let sel = resolve_stream_spec(inputs, v)?;
                if negative {
                    picks.retain(|(src, _, _)| !matches!(src, Source::Stream { file, stream } if sel.contains(&(*file, *stream))));
                    continue;
                }
                if sel.is_empty() && !optional {
                    return Err(Error::arg(format!(
                        "stream map '{}' matches no streams. To ignore this, add a trailing '?' to the map",
                        m.value
                    )));
                }
                for (f, s) in sel {
                    picks.push((Source::Stream { file: f, stream: s }, inputs[f].streams[s].media_type(), true));
                }
            }
        } else {
            // unlabeled complex outputs go to the first output file
            let mut covered: Vec<MediaType> = Vec::new();
            if oi == 0 {
                for (g, gp) in graphs.iter().enumerate() {
                    for (pad, o) in gp.graph.outputs.iter().enumerate() {
                        if o.label.is_none() {
                            picks.push((Source::Graph { graph: g, pad }, o.media, true));
                            covered.push(o.media);
                        }
                    }
                }
            }
            for media in [MediaType::Video, MediaType::Audio, MediaType::Subtitle] {
                if covered.contains(&media) {
                    continue;
                }
                let mut best: Option<((usize, usize), u64)> = None;
                for (f, inp) in inputs.iter().enumerate() {
                    for (s, st) in inp.streams.iter().enumerate() {
                        if st.media_type() != media || used[f][s] {
                            continue;
                        }
                        let sc = stream_score(st);
                        if best.map_or(true, |(_, b)| sc > b) {
                            best = Some(((f, s), sc));
                        }
                    }
                }
                if let Some(((f, s), _)) = best {
                    picks.push((Source::Stream { file: f, stream: s }, media, false));
                }
            }
        }

        let mut streams: Vec<OutStreamPlan> = Vec::new();
        for (source, media, explicit) in picks {
            if disabled(media) {
                continue;
            }
            let ident = StreamIdent {
                media,
                index: streams.len(),
                type_index: streams.iter().filter(|s| s.media == media).count(),
            };
            let src_codec = match source {
                Source::Stream { file, stream } => Some(inputs[file].streams[stream].params.codec_id),
                Source::Graph { .. } => None,
            };
            let requested = fo.get_for("c", ident);
            let default_id = || -> CodecId {
                if let Some(g) = format.guess_codec {
                    if let Some(id) = g(&fo.url, media) {
                        return id;
                    }
                }
                match media {
                    MediaType::Video => format.default_video,
                    MediaType::Audio => format.default_audio,
                    MediaType::Subtitle => format.default_subtitle,
                    _ => CodecId::Unknown,
                }
            };
            let plan = match (media, requested) {
                (_, Some("copy")) => {
                    let id = src_codec
                        .ok_or_else(|| Error::arg("streams produced by a filtergraph cannot be stream-copied"))?;
                    Some(OutStreamPlan { source, media, ident, encoder: None, codec_id: id, sub_from: None })
                }
                (MediaType::Video | MediaType::Audio, Some(name)) => {
                    let enc = reg
                        .encoder_by_name(name)
                        .filter(|e| e.media_type() == media)
                        .ok_or_else(|| Error::not_found(format!("unknown {} encoder '{name}'", media.name())))?;
                    Some(OutStreamPlan { source, media, ident, encoder: Some(enc), codec_id: enc.id, sub_from: None })
                }
                (MediaType::Video | MediaType::Audio, None) => {
                    let id = default_id();
                    if id == CodecId::Unknown {
                        if explicit {
                            return Err(Error::arg(format!(
                                "the '{}' format cannot store {} streams",
                                format.name,
                                media.name()
                            )));
                        }
                        None
                    } else {
                        let enc = find_encoder(reg, format, id, media)?;
                        Some(OutStreamPlan {
                            source,
                            media,
                            ident,
                            encoder: Some(enc),
                            codec_id: enc.id,
                            sub_from: None,
                        })
                    }
                }
                (MediaType::Subtitle, req) => {
                    let src = src_codec.unwrap_or(CodecId::Unknown);
                    let target = match req {
                        Some(name) => CodecId::from_alias(name)
                            .ok_or_else(|| Error::not_found(format!("unknown subtitle codec '{name}'")))?,
                        None => default_id(),
                    };
                    if target == CodecId::Unknown {
                        if explicit {
                            return Err(Error::arg(format!(
                                "the '{}' format cannot store subtitle streams",
                                format.name
                            )));
                        }
                        None
                    } else if target == src {
                        Some(OutStreamPlan { source, media, ident, encoder: None, codec_id: src, sub_from: None })
                    } else if is_text_sub(src) && is_text_sub(target) && cfg!(feature = "formats") {
                        Some(OutStreamPlan {
                            source,
                            media,
                            ident,
                            encoder: None,
                            codec_id: target,
                            sub_from: Some(src),
                        })
                    } else if explicit {
                        return Err(Error::unsupported(format!(
                            "subtitle conversion from '{src}' to '{target}' is not supported"
                        )));
                    } else {
                        None
                    }
                }
                _ => {
                    if explicit && src_codec.is_some() {
                        Some(OutStreamPlan {
                            source,
                            media,
                            ident,
                            encoder: None,
                            codec_id: src_codec.unwrap(),
                            sub_from: None,
                        })
                    } else {
                        None
                    }
                }
            };
            let Some(plan) = plan else { continue };
            if !format.supports_codec(plan.codec_id) {
                if explicit || requested.is_some() {
                    return Err(Error::arg(format!(
                        "the '{}' format cannot store '{}' streams{}",
                        format.name,
                        plan.codec_id,
                        if plan.encoder.is_none() { " (stream copy)" } else { "" }
                    )));
                }
                continue;
            }
            if let Source::Graph { graph, pad } = plan.source {
                if graphs[graph].outputs[pad].is_some() {
                    return Err(Error::arg(
                        "a filtergraph output can only be mapped once (use the split/asplit filter)",
                    ));
                }
                graphs[graph].outputs[pad] = Some((oi, streams.len()));
            }
            streams.push(plan);
        }
        if streams.is_empty() {
            return Err(Error::arg(format!("output file '{}' does not contain any stream", fo.url)));
        }
        let ss_us = time_opt(fo, "ss")?.unwrap_or(0);
        let end_us = match (time_opt(fo, "t")?, time_opt(fo, "to")?) {
            (Some(t), _) => Some(t),
            (None, Some(to)) => Some((to - ss_us).max(0)),
            _ => None,
        };
        outputs.push(OutputPlan { index: oi, url: fo.url.clone(), format, fo: fo.clone(), streams, ss_us, end_us });
    }

    for gp in &graphs {
        if let Some(p) = gp.outputs.iter().position(|o| o.is_none()) {
            let label = gp.graph.outputs[p].label.clone().unwrap_or_else(|| format!("#{p}"));
            return Err(Error::arg(format!("filtergraph output [{label}] is not connected to any output file")));
        }
    }

    // ---- simple graphs for transcoded streams ----
    for out in outputs.iter_mut() {
        for (si, st) in out.streams.iter_mut().enumerate() {
            let Source::Stream { file, stream } = st.source else { continue };
            if st.encoder.is_none() {
                continue;
            }
            let desc = simple_filter_desc(reg, &out.fo, st.ident, None)?;
            let graph = Graph::parse(&desc, reg)?;
            if graph.inputs.len() != 1 || graph.outputs.len() != 1 {
                return Err(Error::arg(format!(
                    "simple filtergraph '{desc}' must have exactly one input and one output; use -filter_complex"
                )));
            }
            if graph.inputs[0].media != st.media || graph.outputs[0].media != st.media {
                return Err(Error::arg(format!(
                    "filtergraph '{desc}' does not match the {} stream it is applied to",
                    st.media.name()
                )));
            }
            graphs.push(GraphPlan { graph, desc, inputs: vec![(file, stream)], outputs: vec![Some((out.index, si))] });
            st.source = Source::Graph { graph: graphs.len() - 1, pad: 0 };
        }
    }
    Ok(Plan { outputs, graphs })
}

/// Filters implied by output options (`-vf`, `-s`, `-r`, `-aspect`, `-af`, `-ar`, `-ac`, `-vol`).
fn simple_filter_desc(reg: &Registry, fo: &FileOpts, id: StreamIdent, _hint: Option<&str>) -> Result<String> {
    let mut parts: Vec<String> = Vec::new();
    if let Some(f) = fo.get_for("filter", id) {
        if !f.trim().is_empty() {
            parts.push(f.to_string());
        }
    }
    match id.media {
        MediaType::Video => {
            if let Some(s) = fo.get_for("s", id) {
                let (w, h) = fffmpeg_raw::rawvideo::parse_size(s)
                    .ok_or_else(|| Error::arg(format!("invalid frame size '{s}'")))?;
                parts.push(format!("scale={w}:{h}"));
            }
            if let Some(r) = fo.get_for("r", id) {
                Rational::parse(r)
                    .filter(|r| r.is_valid())
                    .ok_or_else(|| Error::arg(format!("invalid frame rate '{r}'")))?;
                parts.push(format!("fps={r}"));
            }
            if let Some(a) = fo.get_for("aspect", id) {
                parts.push(format!("setdar={}", a.replace(':', "/")));
            }
            if parts.is_empty() {
                parts.push("null".into());
            }
        }
        MediaType::Audio => {
            let ac = match fo.get_for("ac", id) {
                Some(c) => Some(c.parse::<u16>().map_err(|_| Error::arg(format!("invalid channel count '{c}'")))?),
                None => None,
            };
            let ar = match fo.get_for("ar", id) {
                Some(r) => Some(parse_size(r).ok_or_else(|| Error::arg(format!("invalid sample rate '{r}'")))?),
                None => None,
            };
            match (ac, ar) {
                // both at once are one conversion for ffmpeg, which decides whether to
                // mix or to resample first
                (Some(n), Some(hz)) => parts.push(format!("aresample={hz}:ac={n}")),
                (Some(n), None) => parts.push(format!("aresample=ac={n}")),
                (None, Some(hz)) => parts.push(format!("aresample={hz}")),
                (None, None) => {}
            }
            if let Some(v) = fo.get_for("vol", id) {
                let n: f64 = v.parse().map_err(|_| Error::arg(format!("invalid volume '{v}'")))?;
                parts.push(format!("volume={}", n / 256.0));
            }
            if parts.is_empty() {
                parts.push("anull".into());
            }
        }
        _ => {}
    }
    for p in &parts {
        // early, friendly error for missing filters
        for chain in crate::graph::parse_graph(p)? {
            for f in chain {
                if reg.filter(&f.name).is_none() {
                    return Err(Error::not_found(format!("no such filter: '{}'", f.name)));
                }
            }
        }
    }
    Ok(parts.join(","))
}

// ---------------------------------------------------------------------------------------------
// Messages
// ---------------------------------------------------------------------------------------------

enum EncMsg {
    Config { info: LinkInfo, src_fmt: Option<SampleFormat> },
    Frame(Frame),
}

enum MuxMsg {
    Ready(usize, Box<Stream>),
    Packet(Packet),
    End(usize),
}

// ---------------------------------------------------------------------------------------------
// Channels
// ---------------------------------------------------------------------------------------------
//
// A stage that waits on an empty queue is woken by the kernel for every item its producer
// sends, and a stage that waits on a full queue for every item its consumer takes. Around
// a slow stage (a software decoder between a fast demuxer and cheap consumers) these
// wake-ups are most of what the other stages do. Two measures keep them down without
// changing what travels or in which order:
//
// * A consumer may take several queued messages in one go (`BatchRx::ahead`), so that a
//   producer waiting on the full queue is woken once per group instead of once per item.
//   Nothing waits longer for it: items only leave the queue earlier.
// * A producer may hand over a few items in one message (`BatchTx` with a limit above 1).
//   This is used only where the items are small and nobody waits for them one by one:
//   for a decode whose pictures are dropped (see `DecJob::drop_pictures`). Holding
//   pictures back instead would keep more of them alive and cost more in cache misses
//   than the wake-ups do. A stage sends what it holds before it waits for input, so
//   nothing is held back while the input is slow or live.

/// What travels on a channel: one item, or several collected by a `BatchTx`.
enum Batch<T> {
    One(T),
    Many(Vec<T>),
}

/// The first items of a stream are never held back: jobs that want a handful of frames
/// (thumbnails) end as early as they did, and stream headers reach the muxer at once.
const BATCH_SLOW_START: usize = 16;

/// Items a stage may collect before it hands them on, where it may collect at all.
const BATCH: usize = 8;

/// Sending half of a channel; groups items when `limit` is above 1 (see the notes above).
struct BatchTx<T> {
    tx: Sender<Batch<T>>,
    held: Vec<T>,
    limit: usize,
    seen: usize,
}

impl<T> BatchTx<T> {
    /// A sender that hands every item on at once (`limit` 1).
    fn new(tx: Sender<Batch<T>>) -> BatchTx<T> {
        BatchTx { tx, held: Vec::new(), limit: 1, seen: 0 }
    }

    /// Queue an item. Returns false when the receiver is gone.
    fn send(&mut self, item: T) -> bool {
        self.seen = self.seen.saturating_add(1);
        // A consumer with messages still queued is not waiting: it is fed at once.
        let direct = self.limit <= 1 || self.seen <= BATCH_SLOW_START || !self.tx.is_empty();
        if direct && self.held.is_empty() {
            return self.tx.send(Batch::One(item)).is_ok();
        }
        self.held.push(item);
        if direct || self.held.len() >= self.limit {
            return self.flush();
        }
        true
    }

    /// Hand over what is held. Returns false when the receiver is gone.
    fn flush(&mut self) -> bool {
        let msg = match self.held.len() {
            0 => return true,
            1 => Batch::One(self.held.pop().unwrap()),
            _ => Batch::Many(std::mem::replace(&mut self.held, Vec::with_capacity(self.limit))),
        };
        self.tx.send(msg).is_ok()
    }
}

impl<T> Drop for BatchTx<T> {
    fn drop(&mut self) {
        self.flush();
    }
}

/// Receiving half of a channel of `Batch`es: hands the items out one by one, in order.
struct BatchRx<T> {
    rx: Receiver<Batch<T>>,
    local: VecDeque<T>,
    /// Queued messages taken along with the one that was waited for.
    ahead: usize,
}

impl<T> BatchRx<T> {
    fn new(rx: Receiver<Batch<T>>) -> BatchRx<T> {
        BatchRx { rx, local: VecDeque::new(), ahead: 0 }
    }

    fn unpack(&mut self, b: Batch<T>) {
        match b {
            Batch::One(v) => self.local.push_back(v),
            Batch::Many(v) => self.local.extend(v),
        }
    }

    fn take(&mut self, first: Batch<T>) -> T {
        self.unpack(first);
        for _ in 0..self.ahead {
            match self.rx.try_recv() {
                Ok(b) => self.unpack(b),
                Err(_) => break,
            }
        }
        self.local.pop_front().expect("a batch is never empty")
    }

    fn recv(&mut self) -> std::result::Result<T, RecvError> {
        match self.local.pop_front() {
            Some(v) => Ok(v),
            None => self.rx.recv().map(|b| self.take(b)),
        }
    }

    fn recv_timeout(&mut self, d: Duration) -> std::result::Result<T, RecvTimeoutError> {
        match self.local.pop_front() {
            Some(v) => Ok(v),
            None => self.rx.recv_timeout(d).map(|b| self.take(b)),
        }
    }

    fn try_recv(&mut self) -> std::result::Result<T, TryRecvError> {
        match self.local.pop_front() {
            Some(v) => Ok(v),
            None => self.rx.try_recv().map(|b| self.take(b)),
        }
    }

    /// Nothing to take without waiting.
    fn is_empty(&self) -> bool {
        self.local.is_empty() && self.rx.is_empty()
    }

    /// The producer cannot send without waiting.
    fn is_full(&self) -> bool {
        self.rx.is_full()
    }
}

fn batch_channel<T>(cap: usize) -> (Sender<Batch<T>>, BatchRx<T>) {
    let (tx, rx) = bounded(cap);
    (tx, BatchRx::new(rx))
}

// ---------------------------------------------------------------------------------------------
// Demux thread
// ---------------------------------------------------------------------------------------------

struct CopyRoute {
    tx: Sender<Batch<MuxMsg>>,
    out_index: usize,
    ss_us: i64,
    end_us: Option<i64>,
    need_key: bool,
    /// Drop packets that precede the requested start (only when -ss is in effect).
    cut_start: bool,
    started: bool,
    out_stop: Arc<AtomicBool>,
    max_frames: Option<u64>,
    count: u64,
    sub: Option<(CodecId, CodecId)>,
    sub_counter: u64,
}

enum Route {
    Decode(Sender<Batch<Packet>>),
    Copy(Box<CopyRoute>),
}

#[cfg(feature = "formats")]
fn convert_subtitle(from: CodecId, to: CodecId, data: &[u8], n: u64) -> Result<Vec<u8>> {
    fffmpeg_formats::subtitles::convert_packet(from, to, data, n)
}
#[cfg(not(feature = "formats"))]
fn convert_subtitle(_from: CodecId, _to: CodecId, _data: &[u8], _n: u64) -> Result<Vec<u8>> {
    Err(Error::unsupported("subtitle conversion is not available in this build"))
}

impl CopyRoute {
    /// Returns false when the route is finished.
    fn send(&mut self, pkt: Packet) -> Result<bool> {
        if self.out_stop.load(Ordering::Relaxed) {
            return Ok(false);
        }
        let ts = pkt.dts_or_pts().map(|t| rescale(t, pkt.time_base, Rational::MICROS)).unwrap_or(0);
        let pts_us = pkt.pts_or_dts().map(|t| rescale(t, pkt.time_base, Rational::MICROS)).unwrap_or(ts);
        if let Some(end) = self.end_us {
            if ts - self.ss_us >= end {
                return Ok(false);
            }
        }
        if !self.started {
            if (self.cut_start && pts_us < self.ss_us) || (self.need_key && !pkt.key) {
                return Ok(true);
            }
            self.started = true;
        }
        if let Some(max) = self.max_frames {
            if self.count >= max {
                return Ok(false);
            }
        }
        let mut p = pkt;
        if self.ss_us != 0 {
            let d = rescale(self.ss_us, Rational::MICROS, p.time_base);
            p.pts = p.pts.map(|t| t - d);
            p.dts = p.dts.map(|t| t - d);
        }
        if let Some((from, to)) = self.sub {
            p.data = convert_subtitle(from, to, &p.data, self.sub_counter)?;
            self.sub_counter += 1;
        }
        p.stream_index = self.out_index;
        self.count += 1;
        Ok(self.tx.send(Batch::One(MuxMsg::Packet(p))).is_ok())
    }
}

fn run_demuxer(mut inp: InputFile, mut routes: Vec<Vec<Route>>, shared: &Shared) -> Result<()> {
    let n = inp.streams.len();
    let mut done: Vec<bool> = routes.iter().map(|r| r.is_empty()).collect();
    let mut loop_offset_us = 0i64;
    let mut pass_end_us = 0i64;
    let mut loops_left = inp.loops;
    let wall_start = Instant::now();
    loop {
        if shared.stop.load(Ordering::Relaxed) || done.iter().all(|d| *d) {
            break;
        }
        let mut pkt = match inp.demuxer.read_packet() {
            Ok(p) => p,
            Err(Error::Eof) => {
                if loops_left != 0 && inp.demuxer.seek(0).is_ok() {
                    if loops_left > 0 {
                        loops_left -= 1;
                    }
                    loop_offset_us = pass_end_us;
                    continue;
                }
                break;
            }
            Err(Error::Again) => continue,
            Err(e) => return Err(e),
        };
        let si = pkt.stream_index;
        if si >= n || done[si] {
            continue;
        }
        if !pkt.time_base.is_valid() {
            pkt.time_base = inp.streams[si].time_base;
        }
        let off = rescale(inp.ts_offset_us + loop_offset_us, Rational::MICROS, pkt.time_base);
        pkt.pts = pkt.pts.map(|t| t + off);
        pkt.dts = pkt.dts.map(|t| t + off);
        let ts_us = pkt.dts_or_pts().map(|t| rescale(t, pkt.time_base, Rational::MICROS));
        if let Some(ts) = ts_us {
            let end = ts + rescale(pkt.duration.max(0), pkt.time_base, Rational::MICROS);
            if end > pass_end_us {
                pass_end_us = end;
            }
            if let Some(limit) = inp.end_us {
                // Video needs a little slack for B-frame reordering; decoders trim precisely.
                let slack = if inp.streams[si].media_type() == MediaType::Video { 1_000_000 } else { 0 };
                if ts >= limit + slack {
                    done[si] = true;
                    routes[si].clear();
                    continue;
                }
            }
            if inp.realtime {
                let target = Duration::from_micros(ts.max(0) as u64);
                let elapsed = wall_start.elapsed();
                if target > elapsed {
                    std::thread::sleep(target - elapsed);
                }
            }
        }
        let list = &mut routes[si];
        let mut i = 0;
        // The last consumer gets the packet itself; only fan-out pays for copies.
        let mut pkt = Some(pkt);
        while i < list.len() {
            let Some(p) = (if i + 1 == list.len() { pkt.take() } else { pkt.clone() }) else { break };
            let alive = match &mut list[i] {
                Route::Decode(tx) => tx.send(Batch::One(p)).is_ok(),
                Route::Copy(c) => c.send(p)?,
            };
            if alive {
                i += 1;
            } else {
                list.remove(i);
            }
        }
        if list.is_empty() {
            done[si] = true;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Decoder thread
// ---------------------------------------------------------------------------------------------

struct DecJob {
    label: String,
    stream: Stream,
    end_us: Option<i64>,
    trim_start: bool,
    /// Nothing downstream reads the pictures: the only consumer is a graph of `null`
    /// filters with no format constraint, feeding the rawvideo encoder in `discard`
    /// mode (null output). That path reads format, size and timestamps only, so the
    /// planes are freed here, on the thread that filled them, and the frames travel
    /// on without them.
    drop_pictures: bool,
}

fn run_decoder(
    mut dec: Box<dyn Decoder>,
    job: DecJob,
    mut rx: BatchRx<Packet>,
    mut sinks: Vec<BatchTx<Frame>>,
    shared: &Shared,
) -> Result<()> {
    let mut next_pts: Option<(i64, Rational)> = None;
    let mut errors = 0u64;
    let mut decoded = 0u64;
    let frame_dur_us = if job.stream.params.frame_rate.is_valid() {
        (1e6 / job.stream.params.frame_rate.as_f64()) as i64
    } else {
        40_000
    };

    // Format of the frames whose planes are dropped (`drop_pictures`): the first one, which
    // is what the graph is configured for. A frame in another format keeps its planes, as
    // the graph converts it.
    let mut dropped_fmt: Option<PixelFormat> = None;
    let mut handle = |frame: Frame, sinks: &mut Vec<BatchTx<Frame>>| -> bool {
        let mut frame = frame;
        // fill in missing timestamps
        match &mut frame {
            Frame::Video(v) => {
                if !v.time_base.is_valid() {
                    v.time_base = job.stream.time_base;
                }
                if v.pts.is_none() {
                    v.pts = Some(next_pts.map_or(0, |(p, tb)| rescale(p, tb, v.time_base)));
                }
                let dur = if v.duration > 0 {
                    v.duration
                } else {
                    rescale(frame_dur_us, Rational::MICROS, v.time_base).max(1)
                };
                next_pts = Some((v.pts.unwrap() + dur, v.time_base));
            }
            Frame::Audio(a) => {
                if !a.time_base.is_valid() {
                    a.time_base = Rational::new(1, a.sample_rate.max(1) as i64);
                }
                if a.pts.is_none() {
                    a.pts = Some(next_pts.map_or(0, |(p, tb)| rescale(p, tb, a.time_base)));
                }
                next_pts = Some((a.pts.unwrap() + a.duration(), a.time_base));
            }
        }
        // ffmpeg's decoders of compressed audio produce planar float (PCM is packed)
        if let Frame::Audio(a) = &mut frame {
            a.planar_float = a.format() == SampleFormat::F32 && !job.stream.params.codec_id.is_pcm();
        }
        // trimming (accurate seek / input duration)
        let t_us = rescale(frame.pts().unwrap_or(0), frame.time_base(), Rational::MICROS);
        match &mut frame {
            Frame::Video(_) => {
                if job.trim_start && t_us < 0 {
                    return true;
                }
                if job.end_us.map_or(false, |e| t_us >= e) {
                    return true;
                }
            }
            Frame::Audio(a) => {
                let n = a.samples() as i64;
                let rate = a.sample_rate.max(1) as i64;
                let mut skip = 0i64;
                let mut keep = n;
                if job.trim_start && t_us < 0 {
                    skip = ((-t_us) * rate + 999_999) / 1_000_000;
                    if skip >= n {
                        return true;
                    }
                }
                if let Some(e) = job.end_us {
                    let left = (e - t_us) * rate / 1_000_000;
                    if left <= skip {
                        return true;
                    }
                    keep = keep.min(left);
                }
                if skip > 0 || keep < n {
                    a.data = a.data.slice(skip as usize, (keep - skip) as usize);
                    if skip > 0 {
                        a.pts = Some(a.pts.unwrap() + rescale(skip, Rational::new(1, rate), a.time_base));
                    }
                }
            }
        }
        if job.drop_pictures {
            if let Frame::Video(v) = &mut frame {
                if *dropped_fmt.get_or_insert(v.format) == v.format {
                    v.planes = Vec::new();
                }
            }
        }
        let last = sinks.len().saturating_sub(1);
        let mut frame = Some(frame);
        let mut i = 0;
        while i < sinks.len() {
            let f = if i == last { frame.take().unwrap() } else { frame.clone().unwrap() };
            if sinks[i].send(f) {
                i += 1;
            } else {
                sinks.remove(i);
                if frame.is_none() {
                    break;
                }
            }
        }
        !sinks.is_empty()
    };

    // Small audio frames (1024 / 1152 samples) are merged into blocks before they travel on:
    // one channel hop, graph pass and encoder call per block instead of per codec frame.
    const AUDIO_BLOCK: usize = 16384;
    let mut pending: Option<Frame> = None;
    #[allow(clippy::type_complexity)]
    fn feed(
        f: Frame,
        pending: &mut Option<Frame>,
        handle: &mut dyn FnMut(Frame, &mut Vec<BatchTx<Frame>>) -> bool,
        sinks: &mut Vec<BatchTx<Frame>>,
    ) -> bool {
        let Frame::Audio(a) = f else {
            return handle(f, sinks);
        };
        let a = match pending.take() {
            Some(Frame::Audio(mut p)) => {
                let contiguous = p.sample_rate == a.sample_rate
                    && p.time_base == a.time_base
                    && match (p.pts, a.pts) {
                        (Some(pp), Some(ap)) => {
                            (pp + rescale(
                                p.samples() as i64,
                                Rational::new(1, p.sample_rate.max(1) as i64),
                                p.time_base,
                            ) - ap)
                                .abs()
                                <= 1
                        }
                        _ => false,
                    };
                if contiguous {
                    // remember where the frames met: ffmpeg hands them on one by one
                    let (pn, an) = (p.samples() as u32, a.samples() as u32);
                    match p.data.try_append(a.data) {
                        Ok(()) => {
                            if p.blocks.is_empty() {
                                p.blocks.push(pn);
                            }
                            p.blocks.push(an);
                            p
                        }
                        Err(data) => {
                            if !handle(Frame::Audio(p), sinks) {
                                return false;
                            }
                            fffmpeg_core::frame::AudioFrame { data, ..a }
                        }
                    }
                } else {
                    if !handle(Frame::Audio(p), sinks) {
                        return false;
                    }
                    a
                }
            }
            Some(other) => {
                if !handle(other, sinks) {
                    return false;
                }
                a
            }
            None => a,
        };
        if a.samples() >= AUDIO_BLOCK {
            handle(Frame::Audio(a), sinks)
        } else {
            *pending = Some(Frame::Audio(a));
            true
        }
    }

    'outer: while let Ok(pkt) = rx.recv() {
        match dec.send_packet_owned(pkt) {
            Ok(()) => {}
            Err(Error::Again) => {}
            Err(e @ (Error::InvalidData(_) | Error::Unsupported(_) | Error::Eof)) => {
                errors += 1;
                shared.decode_errors.fetch_add(1, Ordering::Relaxed);
                if errors <= 5 {
                    log_warn!("[{}] error while decoding: {e}", job.label);
                }
                if decoded == 0 && errors >= 200 {
                    return Err(Error::invalid(format!("{}: decoding failed for every packet ({e})", job.label)));
                }
                continue;
            }
            Err(e) => return Err(e),
        }
        loop {
            match dec.receive_frame() {
                Ok(f) => {
                    decoded += 1;
                    if !feed(f, &mut pending, &mut handle, &mut sinks) {
                        break 'outer;
                    }
                }
                Err(Error::Again) | Err(Error::Eof) => break,
                Err(e @ (Error::InvalidData(_) | Error::Unsupported(_))) => {
                    errors += 1;
                    shared.decode_errors.fetch_add(1, Ordering::Relaxed);
                    if errors <= 5 {
                        log_warn!("[{}] error while decoding: {e}", job.label);
                    }
                    break;
                }
                Err(e) => return Err(e),
            }
        }
        // Nothing queued behind this packet (live or slow input): do not sit on samples
        // or frames.
        if rx.is_empty() {
            if let Some(p) = pending.take() {
                if !handle(p, &mut sinks) {
                    break 'outer;
                }
            }
            sinks.retain_mut(|s| s.flush());
            if sinks.is_empty() {
                break 'outer;
            }
        }
    }
    drop(rx);
    if !sinks.is_empty() {
        let _ = dec.flush();
        let mut guard = 0;
        loop {
            match dec.receive_frame() {
                Ok(f) => {
                    if !feed(f, &mut pending, &mut handle, &mut sinks) {
                        break;
                    }
                }
                Err(Error::Again) => {
                    guard += 1;
                    if guard > 4 {
                        break;
                    }
                }
                Err(Error::InvalidData(_)) | Err(Error::Unsupported(_)) => {
                    shared.decode_errors.fetch_add(1, Ordering::Relaxed);
                    guard += 1;
                    if guard > 1000 {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    }
    if let Some(p) = pending.take() {
        if !sinks.is_empty() {
            handle(p, &mut sinks);
        }
    }

    if errors > 5 {
        log_warn!("[{}] {} decoding errors in total", job.label, errors);
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Filter graph thread
// ---------------------------------------------------------------------------------------------

fn link_info_from_frame(f: &Frame, stream: &Stream) -> LinkInfo {
    match f {
        Frame::Video(v) => {
            let rate = if stream.params.frame_rate.is_valid() { stream.params.frame_rate } else { Rational::ZERO };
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

fn link_info_from_params(stream: &Stream) -> Option<LinkInfo> {
    let p = &stream.params;
    match p.media_type {
        MediaType::Video if p.width > 0 && p.height > 0 && p.pix_fmt.is_some() => {
            let mut li = LinkInfo::video(p.width, p.height, p.pix_fmt.unwrap(), p.frame_rate, stream.time_base);
            li.sar = if p.sar.is_valid() { p.sar } else { Rational::new(1, 1) };
            li.color = p.color;
            Some(li)
        }
        MediaType::Audio if p.sample_rate > 0 && p.channels > 0 => Some(LinkInfo::audio(p.sample_rate, p.channels)),
        _ => None,
    }
}

struct GraphJob {
    graph: Graph,
    desc: String,
    in_streams: Vec<Stream>,
    /// `(input file, stream)` of every graph input.
    in_ids: Vec<(usize, usize)>,
    in_rx: Vec<BatchRx<Frame>>,
    out_tx: Vec<BatchTx<EncMsg>>,
    /// Per output with an audio encoder behind it: the requested sample format and
    /// the formats the encoder takes.
    out_fmts: Vec<Option<(Option<SampleFormat>, &'static [SampleFormat])>>,
}

fn run_graph(job: GraphJob, shared: &Shared) -> Result<()> {
    let GraphJob { mut graph, desc, in_streams, in_rx, out_tx, out_fmts, .. } = job;
    let n_in = in_rx.len();
    let mut rx: Vec<Option<BatchRx<Frame>>> = in_rx.into_iter().map(Some).collect();
    let mut out_tx: Vec<Option<BatchTx<EncMsg>>> = out_tx.into_iter().map(Some).collect();
    let mut last_t = vec![f64::NEG_INFINITY; n_in];
    let mut stash: Vec<VecDeque<Frame>> = (0..n_in).map(|_| VecDeque::new()).collect();
    let mut src_fmt: Option<SampleFormat> = None;

    // ---- wait for the first frame of every input to learn the real formats ----
    let mut infos: Vec<Option<LinkInfo>> = vec![None; n_in];
    let mut stashed = 0usize;
    while infos.iter().any(|i| i.is_none()) {
        let mut progressed = false;
        for i in 0..n_in {
            let Some(r) = &mut rx[i] else { continue };
            let res = if n_in == 1 {
                r.recv().map_err(|_| RecvTimeoutError::Disconnected)
            } else {
                r.recv_timeout(Duration::from_millis(2))
            };
            match res {
                Ok(f) => {
                    progressed = true;
                    if infos[i].is_none() {
                        if let Frame::Audio(a) = &f {
                            src_fmt.get_or_insert(a.format());
                        }
                        infos[i] = Some(link_info_from_frame(&f, &in_streams[i]));
                    }
                    stash[i].push_back(f);
                    stashed += 1;
                    if stashed > 2000 {
                        return Err(Error::invalid(format!(
                            "filtergraph '{desc}': too many frames buffered while waiting for the other inputs to start"
                        )));
                    }
                }
                Err(RecvTimeoutError::Disconnected) => {
                    rx[i] = None;
                    progressed = true;
                    if infos[i].is_none() {
                        // The stream produced nothing: fall back to what the container says.
                        infos[i] = Some(link_info_from_params(&in_streams[i]).ok_or_else(|| {
                            Error::invalid(format!("filtergraph '{desc}': input stream {i} produced no frames"))
                        })?);
                    }
                }
                Err(RecvTimeoutError::Timeout) => {}
            }
        }
        if shared.stop.load(Ordering::Relaxed) && !progressed {
            return Ok(());
        }
    }
    let infos: Vec<LinkInfo> = infos.into_iter().map(|i| i.unwrap()).collect();
    // A converter at the end of the graph works towards the format of the encoder,
    // as the conversion ffmpeg inserts there does.
    for (o, f) in out_fmts.iter().enumerate() {
        if let (Some((req, accepted)), Some(src)) = (f, src_fmt) {
            graph.set_output_sample_format(o, choose_sample_fmt(req.unwrap_or(src), accepted));
        }
    }
    graph.configure(&infos)?;
    for (o, tx) in out_tx.iter_mut().enumerate() {
        let info = graph.outputs[o].info.clone().ok_or_else(|| Error::invalid("filtergraph output not configured"))?;
        if let Some(tx) = tx {
            let _ = tx.send(EncMsg::Config { info, src_fmt });
        }
    }
    let has_sources = graph.has_sources();

    let dispatch = |graph: &mut Graph, out_tx: &mut Vec<Option<BatchTx<EncMsg>>>| {
        for (o, f) in graph.take_outputs() {
            if let Some(tx) = &mut out_tx[o] {
                if !tx.send(EncMsg::Frame(f)) {
                    out_tx[o] = None;
                    graph.outputs[o].closed = true;
                }
            }
        }
    };
    // Before waiting for input: hand on whatever the outputs still hold.
    let flush = |graph: &mut Graph, out_tx: &mut Vec<Option<BatchTx<EncMsg>>>| {
        for (o, slot) in out_tx.iter_mut().enumerate() {
            if slot.as_mut().map_or(false, |tx| !tx.flush()) {
                *slot = None;
                graph.outputs[o].closed = true;
            }
        }
    };

    // ---- graphs made only of sources ----
    if n_in == 0 {
        loop {
            let active = graph.pull_sources(None)?;
            dispatch(&mut graph, &mut out_tx);
            if !active || graph.all_outputs_done() || shared.stop.load(Ordering::Relaxed) {
                break;
            }
        }
        graph.finish_sources()?;
        dispatch(&mut graph, &mut out_tx);
        return Ok(());
    }

    let mut eof = vec![false; n_in];
    loop {
        // choose the input that is furthest behind
        let active: Vec<usize> = (0..n_in).filter(|&i| !eof[i]).collect();
        if active.is_empty() {
            break;
        }
        let cand = *active
            .iter()
            .min_by(|a, b| last_t[**a].partial_cmp(&last_t[**b]).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap();
        // (input, frame or end-of-stream)
        let mut got: Option<(usize, Option<Frame>)> = None;
        if let Some(f) = stash[cand].pop_front() {
            got = Some((cand, Some(f)));
        } else if rx[cand].is_none() {
            got = Some((cand, None));
        } else if active.len() == 1 {
            let r = rx[cand].as_mut().unwrap();
            if r.is_empty() {
                flush(&mut graph, &mut out_tx);
            }
            got = Some(match r.recv() {
                Ok(f) => (cand, Some(f)),
                Err(_) => (cand, None),
            });
        } else {
            let r = rx[cand].as_mut().unwrap();
            if r.is_empty() {
                flush(&mut graph, &mut out_tx);
            }
            match r.recv_timeout(Duration::from_millis(10)) {
                Ok(f) => got = Some((cand, Some(f))),
                Err(RecvTimeoutError::Disconnected) => got = Some((cand, None)),
                Err(RecvTimeoutError::Timeout) => {
                    // Avoid dead-locks with badly interleaved inputs: if another input's queue is
                    // full its producer is blocked, so take a frame from there.
                    for &j in &active {
                        if j == cand {
                            continue;
                        }
                        if let Some(f) = stash[j].pop_front() {
                            got = Some((j, Some(f)));
                            break;
                        }
                        if let Some(r) = &mut rx[j] {
                            if r.is_full() {
                                if let Ok(f) = r.try_recv() {
                                    got = Some((j, Some(f)));
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
        let Some((i, item)) = got else {
            if shared.stop.load(Ordering::Relaxed) && shared.failed.load(Ordering::Relaxed) {
                break;
            }
            continue;
        };
        match item {
            Some(frame) => {
                if let Some(p) = frame.pts() {
                    let t = p as f64 * frame.time_base().as_f64();
                    last_t[i] = t;
                    if has_sources {
                        graph.pull_sources_until(t)?;
                    }
                }
                graph.push(i, frame)?;
            }
            None => {
                eof[i] = true;
                rx[i] = None;
                graph.input_eof(i)?;
            }
        }
        dispatch(&mut graph, &mut out_tx);
        for j in 0..n_in {
            if !eof[j] && graph.input_done(j) {
                eof[j] = true;
                rx[j] = None;
                stash[j].clear();
            }
        }
        if graph.all_outputs_done() {
            break;
        }
    }
    drop(rx);
    for i in 0..n_in {
        graph.input_eof(i)?;
    }
    if has_sources {
        graph.finish_sources()?;
    }
    dispatch(&mut graph, &mut out_tx);
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Encoder thread
// ---------------------------------------------------------------------------------------------

struct EncJob {
    label: String,
    out_index: usize,
    media: MediaType,
    desc: &'static CodecDesc,
    global_header: bool,
    options: Options,
    bit_rate: u64,
    forced_rate: Option<Rational>,
    src_rate: Rational,
    sample_fmt_req: Option<SampleFormat>,
    ss_us: i64,
    end_us: Option<i64>,
    max_frames: Option<u64>,
    metadata: Metadata,
    disposition: fffmpeg_core::Disposition,
    threads: usize,
    primary_video: bool,
    out_stop: Arc<AtomicBool>,
    reg: &'static Registry,
}

/// Pick the encoder sample format closest to the source.
fn choose_sample_fmt(src: SampleFormat, accepted: &[SampleFormat]) -> SampleFormat {
    use SampleFormat::*;
    if accepted.is_empty() || accepted.contains(&src) {
        return src;
    }
    let pref: &[SampleFormat] = match src {
        U8 => &[S16, S32, F32, F64],
        S16 => &[S32, F32, F64, U8],
        S32 => &[F64, F32, S16, U8],
        F32 => &[F64, S32, S16, U8],
        F64 => &[F32, S32, S16, U8],
    };
    pref.iter().copied().find(|f| accepted.contains(f)).unwrap_or(accepted[0])
}

struct EncState {
    enc: Option<Box<dyn Encoder>>,
    time_base: Rational,
    sample_fmt: SampleFormat,
    last_pts: Option<i64>,
    frames: u64,
}

fn drain_packets(enc: &mut dyn Encoder, job: &EncJob, tb: Rational, tx: &mut BatchTx<MuxMsg>) -> Result<bool> {
    loop {
        match enc.receive_packet() {
            Ok(mut p) => {
                p.stream_index = job.out_index;
                if !p.time_base.is_valid() {
                    p.time_base = tb;
                }
                if !tx.send(MuxMsg::Packet(p)) {
                    return Ok(false);
                }
            }
            Err(Error::Again) | Err(Error::Eof) => return Ok(true),
            Err(e) => return Err(e),
        }
    }
}

fn create_encoder(
    job: &EncJob,
    frame: &Frame,
    info: Option<&LinkInfo>,
    src_fmt: Option<SampleFormat>,
    st: &mut EncState,
    tx: &mut BatchTx<MuxMsg>,
) -> Result<()> {
    let id = job.desc.id;
    let (params, tb) = match frame {
        Frame::Video(v) => {
            let mut p = CodecParameters::video(id, v.width, v.height, v.format);
            let link_rate = info.map(|i| i.frame_rate).filter(|r| r.is_valid());
            let rate =
                job.forced_rate.or(link_rate).or(Some(job.src_rate).filter(|r| r.is_valid())).unwrap_or_else(|| {
                    let guess = v.time_base.inv();
                    if v.time_base.is_valid() && guess.as_f64() <= 240.0 {
                        guess
                    } else {
                        Rational::new(25, 1)
                    }
                });
            p.frame_rate = rate;
            p.sar = v.sar;
            p.color = v.color;
            p.bit_rate = job.bit_rate;
            let tb = if v.time_base.is_valid() { v.time_base } else { rate.inv() };
            (p, tb)
        }
        Frame::Audio(a) => {
            let want = job.sample_fmt_req.or(src_fmt).unwrap_or(a.format());
            let fmt = choose_sample_fmt(want, job.desc.sample_fmts);
            st.sample_fmt = fmt;
            let mut p = CodecParameters::audio(id, a.sample_rate, a.channels() as u16, fmt);
            p.bit_rate = job.bit_rate;
            (p, Rational::new(1, a.sample_rate.max(1) as i64))
        }
    };
    let mut cfg = EncoderConfig::new(params, tb);
    cfg.options = job.options.clone();
    cfg.global_header = job.global_header;
    cfg.threads = job.threads;
    let make = job.desc.encoder.ok_or_else(|| Error::not_found("codec has no encoder"))?;
    let open_err = |e: Error| Error::InvalidArgument(format!("could not open encoder '{}': {e}", job.desc.name));
    // `-chunks auto|N`: chunk-parallel encoding (video only).
    let chunks = cfg.options.remove("chunks");
    let chunk_workers = cfg.options.remove("chunk_workers").and_then(|v| v.parse().ok()).unwrap_or(0);
    let enc: Box<dyn Encoder> = match chunks.as_deref() {
        Some(v) if frame.is_video() && v != "0" && v != "off" => {
            let n = v.parse::<usize>().unwrap_or(0);
            let c = crate::chunked::ChunkedEncoder::new(make, &cfg, n, chunk_workers).map_err(open_err)?;
            log_info!("[{}] chunk-parallel encoding: {} frames per chunk", job.label, c.chunk_len());
            Box::new(c)
        }
        _ => make(&cfg).map_err(open_err)?,
    };
    let mut stream = Stream::new(job.out_index, enc.params().clone(), tb);
    stream.metadata = job.metadata.clone();
    stream.disposition = job.disposition;
    st.time_base = tb;
    st.enc = Some(enc);
    let _ = tx.send(MuxMsg::Ready(job.out_index, Box::new(stream)));
    Ok(())
}

fn encode_frame(
    job: &EncJob,
    mut frame: Frame,
    info: Option<&LinkInfo>,
    src_fmt: Option<SampleFormat>,
    st: &mut EncState,
    tx: &mut BatchTx<MuxMsg>,
    shared: &Shared,
) -> Result<bool> {
    if st.enc.is_none() {
        create_encoder(job, &frame, info, src_fmt, st, tx)?;
    }
    match &mut frame {
        Frame::Video(v) => {
            // strictly increasing timestamps in the encoder time base
            let mut pts = v
                .pts
                .map(|p| rescale(p, v.time_base, st.time_base))
                .unwrap_or_else(|| st.last_pts.map_or(0, |l| l + 1));
            if let Some(l) = st.last_pts {
                if pts <= l {
                    pts = l + 1;
                }
            }
            v.duration = rescale(v.duration, v.time_base, st.time_base);
            v.pts = Some(pts);
            v.time_base = st.time_base;
            st.last_pts = Some(pts);
        }
        Frame::Audio(a) => {
            // A channel mixing matrix is normalised only when the audio leaves in an
            // integer format (swresample's rule; whenever it mixes in integers the
            // output is an integer format as well).
            if a.int_gain != 1.0 {
                if !st.sample_fmt.is_float() {
                    let gain = a.int_gain;
                    let mut data = std::mem::replace(&mut a.data, fffmpeg_core::AudioData::F32(Vec::new()))
                        .convert(SampleFormat::F32);
                    if let fffmpeg_core::AudioData::F32(planes) = &mut data {
                        for v in planes.iter_mut().flatten() {
                            *v *= gain;
                        }
                    }
                    a.data = data;
                }
                a.int_gain = 1.0;
            }
            if a.format() != st.sample_fmt {
                // The conversion ffmpeg performs at the end of its filter graph (an
                // automatically inserted aresample): rounded like libswresample, one
                // block per frame ffmpeg would have seen.
                a.data = a.data.convert_swr_blocks(st.sample_fmt, &a.blocks, a.planar_float);
            }
            a.blocks.clear();
        }
    }
    let enc = st.enc.as_mut().unwrap();
    enc.send_frame_owned(frame).map_err(|e| Error::InvalidData(format!("encoder '{}': {e}", job.desc.name)))?;
    st.frames += 1;
    if job.primary_video {
        shared.frames.fetch_add(1, Ordering::Relaxed);
    }
    drain_packets(enc.as_mut(), job, st.time_base, tx)
}

fn run_encoder(job: EncJob, mut rx: BatchRx<EncMsg>, mut tx: BatchTx<MuxMsg>, shared: &Shared) -> Result<()> {
    let mut info: Option<LinkInfo> = None;
    let mut src_fmt: Option<SampleFormat> = None;
    let mut st =
        EncState { enc: None, time_base: Rational::MICROS, sample_fmt: SampleFormat::F32, last_pts: None, frames: 0 };
    // Audio fix-up chain for encoder constraints (sample rate / channel count).
    let mut tail: Option<Graph> = None;
    let mut tail_checked = false;
    let mut alive = true;

    'recv: loop {
        // Before waiting for input: hand on whatever is still held.
        if rx.is_empty() && !tx.flush() {
            alive = false;
            break;
        }
        let Ok(msg) = rx.recv() else { break };
        if job.out_stop.load(Ordering::Relaxed) {
            break;
        }
        let mut frame = match msg {
            EncMsg::Config { info: i, src_fmt: f } => {
                info = Some(i);
                src_fmt = f;
                continue;
            }
            EncMsg::Frame(f) => f,
        };
        // ---- output time window (-ss / -t / -to on the output) ----
        let tb = frame.time_base();
        let t_us = rescale(frame.pts().unwrap_or(0), tb, Rational::MICROS);
        match &mut frame {
            Frame::Video(v) => {
                if t_us < job.ss_us {
                    continue;
                }
                if job.end_us.map_or(false, |e| t_us - job.ss_us >= e) {
                    break 'recv;
                }
                if job.ss_us != 0 {
                    v.pts = v.pts.map(|p| p - rescale(job.ss_us, Rational::MICROS, tb));
                }
            }
            Frame::Audio(a) => {
                let n = a.samples() as i64;
                let rate = a.sample_rate.max(1) as i64;
                // The window is counted in samples, its ends rounded to the nearest
                // one, as ffmpeg's trimming does. (In microseconds the start of a frame
                // is rounded: at rates whose sample period is no whole number of them
                // the count would depend on where the frames happen to begin.)
                let per_sample = Rational::new(1, rate);
                let start =
                    rescale(a.pts.unwrap_or(0), tb, per_sample) - rescale(job.ss_us, Rational::MICROS, per_sample);
                let mut skip = 0;
                let mut keep = n;
                if start < 0 {
                    skip = -start;
                    if skip >= n {
                        continue;
                    }
                }
                if let Some(e) = job.end_us {
                    let left = rescale(e, Rational::MICROS, per_sample) - start;
                    if left <= skip {
                        break 'recv;
                    }
                    keep = keep.min(left);
                }
                if skip > 0 || keep < n {
                    a.data = a.data.slice(skip as usize, (keep - skip) as usize);
                }
                let shift = rescale(job.ss_us, Rational::MICROS, a.time_base)
                    - rescale(skip, Rational::new(1, rate), a.time_base);
                a.pts = a.pts.map(|p| p - shift);
            }
        }
        // ---- encoder constraints on audio ----
        if !tail_checked {
            tail_checked = true;
            if let Frame::Audio(a) = &frame {
                let mut parts = Vec::new();
                let rates = job.desc.sample_rates;
                if !rates.is_empty() && !rates.contains(&a.sample_rate) {
                    let best = rates
                        .iter()
                        .copied()
                        .filter(|r| *r >= a.sample_rate)
                        .min()
                        .unwrap_or_else(|| rates.iter().copied().max().unwrap());
                    parts.push(format!("osr={best}"));
                }
                if job.desc.max_channels > 0 && a.channels() as u16 > job.desc.max_channels {
                    parts.push(format!("ac={}", job.desc.max_channels));
                }
                if !parts.is_empty() {
                    // one conversion, as in ffmpeg, that knows the format it is for
                    let want = job.sample_fmt_req.or(src_fmt).unwrap_or(a.format());
                    parts.push(format!("osf={}", choose_sample_fmt(want, job.desc.sample_fmts).name()));
                    parts = vec![format!("aresample={}", parts.join(":"))];
                }
                if !parts.is_empty() {
                    let desc = parts.join(",");
                    log_verbose!("[{}] inserting '{desc}' to satisfy encoder '{}'", job.label, job.desc.name);
                    let mut g = Graph::parse(&desc, job.reg)?;
                    g.configure(&[link_info_from_frame(
                        &frame,
                        &Stream::new(0, CodecParameters::new(CodecId::Unknown), tb),
                    )])?;
                    tail = Some(g);
                }
            }
        }
        let frames: Vec<Frame> = match &mut tail {
            Some(g) => {
                g.push(0, frame)?;
                g.take_outputs().into_iter().map(|(_, f)| f).collect()
            }
            None => vec![frame],
        };
        for f in frames {
            if !encode_frame(&job, f, info.as_ref(), src_fmt, &mut st, &mut tx, shared)? {
                alive = false;
                break 'recv;
            }
            if job.max_frames.map_or(false, |m| st.frames >= m) {
                break 'recv;
            }
        }
    }
    drop(rx);
    if alive {
        if let Some(g) = &mut tail {
            if !job.max_frames.map_or(false, |m| st.frames >= m) {
                g.input_eof(0)?;
                for (_, f) in g.take_outputs() {
                    if !encode_frame(&job, f, info.as_ref(), src_fmt, &mut st, &mut tx, shared)? {
                        alive = false;
                        break;
                    }
                }
            }
        }
    }
    if let Some(enc) = st.enc.as_mut() {
        if alive {
            enc.flush().map_err(|e| Error::InvalidData(format!("encoder '{}': {e}", job.desc.name)))?;
            let mut guard = 0;
            loop {
                match enc.receive_packet() {
                    Ok(mut p) => {
                        p.stream_index = job.out_index;
                        if !p.time_base.is_valid() {
                            p.time_base = st.time_base;
                        }
                        if !tx.send(MuxMsg::Packet(p)) {
                            break;
                        }
                    }
                    Err(Error::Eof) => break,
                    Err(Error::Again) => {
                        guard += 1;
                        if guard > 4 {
                            break;
                        }
                    }
                    Err(e) => return Err(e),
                }
            }
        }
        // Encoders may only know their final parameters (e.g. FLAC STREAMINFO) after flushing.
        let mut stream = Stream::new(job.out_index, enc.params().clone(), st.time_base);
        stream.metadata = job.metadata.clone();
        stream.disposition = job.disposition;
        let _ = tx.send(MuxMsg::Ready(job.out_index, Box::new(stream)));
    } else if !shared.stop.load(Ordering::Relaxed) {
        log_warn!("[{}] no frames were produced for this stream", job.label);
    }
    let _ = tx.send(MuxMsg::End(job.out_index));
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Mux thread
// ---------------------------------------------------------------------------------------------

struct MuxJob {
    url: String,
    muxer: Box<dyn Muxer>,
    nstreams: usize,
    metadata: Metadata,
    chapters: Vec<Chapter>,
    shortest: bool,
    sparse: Vec<bool>,
    video_stream: Option<usize>,
    allow_negative_ts: bool,
    pts_only: bool,
    primary: bool,
    out_stop: Arc<AtomicBool>,
    size_limit: Option<u64>,
}

fn pkt_us(p: &Packet) -> Option<i64> {
    p.dts_or_pts().map(|t| rescale(t, p.time_base, Rational::MICROS))
}

struct MuxState {
    job: MuxJob,
    streams: Vec<Option<Stream>>,
    ended: Vec<bool>,
    queues: Vec<VecDeque<Packet>>,
    final_idx: Vec<Option<usize>>,
    header_written: bool,
    shift_us: Option<i64>,
    shortest_end: Option<i64>,
    last_dts: Vec<Option<i64>>,
    written: u64,
    bytes: u64,
    size_hit: bool,
}

impl MuxState {
    fn try_header(&mut self, force: bool) -> Result<()> {
        let n = self.job.nstreams;
        if self.header_written || (!force && !(0..n).all(|i| self.streams[i].is_some() || self.ended[i])) {
            return Ok(());
        }
        let mut list = Vec::new();
        for i in 0..n {
            if let Some(s) = &self.streams[i] {
                let mut s = s.clone();
                self.final_idx[i] = Some(list.len());
                s.index = list.len();
                list.push(s);
            }
        }
        if list.is_empty() {
            return Err(Error::invalid(format!("{}: nothing was encoded; no streams to write", self.job.url)));
        }
        if !self.job.chapters.is_empty() {
            self.job.muxer.set_chapters(&self.job.chapters);
        }
        self.job.muxer.write_header(&list, &self.job.metadata).map_err(|e| annotate(&self.job.url, e))?;
        self.header_written = true;
        Ok(())
    }

    fn write_ready(&mut self, force: bool, shared: &Shared) -> Result<()> {
        let n = self.job.nstreams;
        if !self.header_written {
            return Ok(());
        }
        loop {
            let mut best: Option<(usize, i64)> = None;
            let mut waiting = false;
            let mut total = 0usize;
            let (mut lo, mut hi) = (i64::MAX, i64::MIN);
            for i in 0..n {
                total += self.queues[i].len();
                match self.queues[i].front() {
                    Some(p) => {
                        let t = pkt_us(p).unwrap_or(i64::MIN);
                        if best.map_or(true, |(_, b)| t < b) {
                            best = Some((i, t));
                        }
                        lo = lo.min(t);
                        if let Some(b) = self.queues[i].back().and_then(pkt_us) {
                            hi = hi.max(b);
                        }
                    }
                    None => {
                        if self.final_idx[i].is_some() && !self.ended[i] && !self.job.sparse[i] {
                            waiting = true;
                        }
                    }
                }
            }
            let Some((i, t)) = best else { return Ok(()) };
            if waiting && !force {
                let overflow = total > 8192 || (hi > lo && lo != i64::MIN && hi - lo > 10_000_000);
                if !overflow {
                    return Ok(());
                }
            }
            let mut p = self.queues[i].pop_front().unwrap();
            let Some(fi) = self.final_idx[i] else { continue };
            if self.shortest_end.map_or(false, |e| t > e) || self.size_hit {
                continue;
            }
            // shift so that timestamps do not start below zero
            if self.shift_us.is_none() {
                // Containers that only store pts (Matroska) are shifted by the smallest pts, others by dts.
                let mut first = t;
                if self.job.pts_only {
                    let us = |p: &Packet| p.pts.or(p.dts).map(|v| rescale(v, p.time_base, Rational::MICROS));
                    first = us(&p).unwrap_or(t);
                    for q in &self.queues {
                        if let Some(v) = q.front().and_then(us) {
                            first = first.min(v);
                        }
                    }
                }
                self.shift_us =
                    Some(if first < 0 && first != i64::MIN && !self.job.allow_negative_ts { -first } else { 0 });
            }
            let sh = self.shift_us.unwrap();
            if sh != 0 {
                let d = rescale(sh, Rational::MICROS, p.time_base);
                p.pts = p.pts.map(|v| v + d);
                p.dts = p.dts.map(|v| v + d);
            }
            // enforce monotonically increasing dts per stream
            if let (Some(d), Some(prev)) = (p.dts, self.last_dts[i]) {
                if d <= prev {
                    // dts must be strictly increasing within a stream
                    p.dts = Some(prev + 1);
                    if p.pts.map_or(false, |pp| pp < prev + 1) {
                        p.pts = Some(prev + 1);
                    }
                }
            }
            if p.dts.is_some() {
                self.last_dts[i] = p.dts;
            }
            p.stream_index = fi;
            self.job.muxer.write_packet(&p).map_err(|e| annotate(&self.job.url, e))?;
            self.written += 1;
            self.bytes += p.data.len() as u64;
            if self.job.primary {
                shared.bytes.fetch_add(p.data.len() as u64, Ordering::Relaxed);
                shared.packets_out.fetch_add(1, Ordering::Relaxed);
                if let Some(t) = p.pts_or_dts() {
                    let us = rescale(t + p.duration.max(0), p.time_base, Rational::MICROS);
                    shared.out_time_us.fetch_max(us, Ordering::Relaxed);
                }
            }
            if let Some(limit) = self.job.size_limit {
                if self.bytes >= limit {
                    self.size_hit = true;
                    self.job.out_stop.store(true, Ordering::Relaxed);
                }
            }
        }
    }
}

fn run_muxer(job: MuxJob, mut rx: BatchRx<MuxMsg>, shared: &Shared) -> Result<()> {
    let n = job.nstreams;
    let mut m = MuxState {
        job,
        streams: vec![None; n],
        ended: vec![false; n],
        queues: (0..n).map(|_| VecDeque::new()).collect(),
        final_idx: vec![None; n],
        header_written: false,
        shift_us: None,
        shortest_end: None,
        last_dts: vec![None; n],
        written: 0,
        bytes: 0,
        size_hit: false,
    };
    while let Ok(msg) = rx.recv() {
        match msg {
            MuxMsg::Ready(i, s) => {
                if !m.header_written {
                    m.streams[i] = Some(*s);
                }
            }
            MuxMsg::Packet(p) => {
                let i = p.stream_index;
                if i < n {
                    m.queues[i].push_back(p);
                }
            }
            MuxMsg::End(i) => {
                m.ended[i] = true;
                if m.job.shortest && !m.job.sparse[i] {
                    let end = m.queues[i].back().and_then(pkt_us).or_else(|| {
                        m.last_dts[i]
                            .and_then(|d| m.streams[i].as_ref().map(|s| rescale(d, s.time_base, Rational::MICROS)))
                    });
                    m.shortest_end = match (m.shortest_end, end) {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        (a, b) => a.or(b),
                    };
                    m.job.out_stop.store(true, Ordering::Relaxed);
                }
            }
        }
        m.try_header(false)?;
        m.write_ready(false, shared)?;
    }
    for e in m.ended.iter_mut() {
        *e = true;
    }
    m.try_header(true)?;
    m.write_ready(true, shared)?;
    m.job.muxer.write_trailer().map_err(|e| annotate(&m.job.url, e))?;
    let _ = m.job.video_stream;
    log_verbose!("[{}] wrote {} packets, {} bytes of payload", m.job.url, m.written, m.bytes);
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Orchestration
// ---------------------------------------------------------------------------------------------

/// Result of a finished run.
pub struct Summary {
    pub frames: u64,
    pub bytes: u64,
    pub out_time_us: i64,
    pub elapsed: Duration,
    pub decode_errors: u64,
}

fn confirm_overwrite(url: &str, cl: &CommandLine) -> Result<()> {
    if fffmpeg_core::io::is_pipe_url(url) || url.contains('%') {
        return Ok(());
    }
    let path = url.strip_prefix("file:").unwrap_or(url);
    if !std::path::Path::new(path).exists() || cl.global_flag("y") {
        return Ok(());
    }
    if cl.global_flag("n") {
        return Err(Error::arg(format!("File '{url}' already exists. Exiting.")));
    }
    use std::io::{IsTerminal, Write};
    if std::io::stdin().is_terminal() && cl.global("stdin") != Some("0") {
        eprint!("File '{url}' already exists. Overwrite? [y/N] ");
        let _ = std::io::stderr().flush();
        let mut line = String::new();
        let _ = std::io::stdin().read_line(&mut line);
        if line.trim().eq_ignore_ascii_case("y") || line.trim().eq_ignore_ascii_case("yes") {
            return Ok(());
        }
        return Err(Error::arg("Not overwriting - exiting"));
    }
    Err(Error::arg(format!("File '{url}' already exists. Use -y to overwrite.")))
}

fn spawn<F>(name: String, shared: &Arc<Shared>, f: F) -> std::thread::JoinHandle<()>
where
    F: FnOnce(&Shared) -> Result<()> + Send + 'static,
{
    let shared = shared.clone();
    let tname = name.clone();
    std::thread::Builder::new()
        .name(tname)
        .spawn(move || {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&shared)));
            match r {
                Ok(Ok(())) => {}
                Ok(Err(e)) => shared.fail(&name, &e),
                Err(_) => shared.fail(&name, &Error::invalid("internal error (thread panicked)")),
            }
        })
        .expect("failed to spawn thread")
}

/// Run a parsed command line to completion.
pub fn run(cl: &CommandLine, reg: &'static Registry, shared: Arc<Shared>) -> Result<Summary> {
    let started = Instant::now();
    if cl.inputs.is_empty() && cl.globals("filter_complex").is_empty() {
        return Err(Error::arg("at least one input file must be specified (-i)"));
    }
    if cl.outputs.is_empty() {
        return Err(Error::arg("at least one output file must be specified"));
    }
    let mut inputs = Vec::new();
    for (i, fo) in cl.inputs.iter().enumerate() {
        let inp = open_input(reg, fo, i)?;
        if crate::log::enabled(crate::log::INFO) {
            eprint!("{}", crate::probe::dump_input(i, &inp.url, inp.format, inp.demuxer.as_ref()));
        }
        inputs.push(inp);
    }
    let plan = build_plan(reg, cl, &inputs)?;
    let dry_run = cl.global_flag("plan");
    for o in &plan.outputs {
        if !dry_run {
            confirm_overwrite(&o.url, cl)?;
        }
    }
    let Plan { outputs, graphs } = plan;
    let threads_global: usize = cl.global("threads").and_then(|v| v.parse().ok()).unwrap_or(0);

    // ---- channels ----
    let mut routes: Vec<Vec<Vec<Route>>> =
        inputs.iter().map(|i| (0..i.streams.len()).map(|_| Vec::new()).collect()).collect();
    // decoder sinks per input stream
    let mut dec_sinks: Vec<Vec<Vec<BatchTx<Frame>>>> =
        inputs.iter().map(|i| (0..i.streams.len()).map(|_| Vec::new()).collect()).collect();
    let mut handles = Vec::new();
    let mut mux_handles = Vec::new();

    // muxers
    let mut mux_tx: Vec<Sender<Batch<MuxMsg>>> = Vec::new();
    let mut out_stops: Vec<Arc<AtomicBool>> = Vec::new();
    let mut mux_jobs = Vec::new();
    // Queue depth by bytes, not only by count: with raw or lightly compressed video a deep
    // queue is hundreds of megabytes of cold memory, which is slower than a short one that
    // stays in the cache.
    let biggest_picture = inputs
        .iter()
        .flat_map(|i| i.streams.iter())
        .filter(|st| st.media_type() == MediaType::Video)
        .map(|st| st.params.width * st.params.height * 3 / 2)
        .max()
        .unwrap_or(0);
    let mux_cap = if biggest_picture == 0 { 256 } else { ((8 << 20) / biggest_picture).clamp(2, 256) };
    for o in &outputs {
        let (tx, rx) = batch_channel::<MuxMsg>(mux_cap);
        let out_stop = Arc::new(AtomicBool::new(false));
        let mut mopts = o.fo.private_options(OUTPUT_KNOWN, None);
        if let Some(v) = o.fo.get("r") {
            if !mopts.contains("framerate") {
                mopts.set("framerate", v);
            }
        }
        let output =
            if o.format.no_file || dry_run { Output::null(&o.url) } else { Output::create_with(&o.url, &mopts)? };
        let muxer = (o.format.muxer.unwrap())(output, &mopts).map_err(|e| annotate(&o.url, e))?;
        // metadata
        let mut metadata = Metadata::new();
        let map_md = o.fo.get("map_metadata");
        let md_src: Option<usize> = match map_md {
            Some(v) => v.split(':').next().and_then(|s| s.parse::<i64>().ok()).and_then(|i| usize::try_from(i).ok()),
            None => Some(0),
        };
        if let Some(inp) = md_src.and_then(|i| inputs.get(i)) {
            metadata = inp.demuxer.metadata().clone();
        }
        for m in o.fo.all("metadata") {
            if m.spec.is_empty() || m.spec == "g" {
                if let Some((k, v)) = m.value.split_once('=') {
                    if v.is_empty() {
                        metadata.remove(k);
                    } else {
                        metadata.set(k, v);
                    }
                }
            }
        }
        if !o.fo.flag("bitexact") {
            metadata.set("encoder", crate::ident());
        }
        let chapters = match o.fo.get("map_chapters").and_then(|v| v.parse::<i64>().ok()) {
            Some(i) if i < 0 => Vec::new(),
            Some(i) => inputs.get(i as usize).map(|inp| inp.demuxer.chapters().to_vec()).unwrap_or_default(),
            None => inputs
                .iter()
                .map(|inp| inp.demuxer.chapters())
                .find(|c| !c.is_empty())
                .map(|c| c.to_vec())
                .unwrap_or_default(),
        };
        let sparse: Vec<bool> =
            o.streams.iter().map(|s| !matches!(s.media, MediaType::Video | MediaType::Audio)).collect();
        mux_jobs.push((
            MuxJob {
                url: o.url.clone(),
                muxer,
                nstreams: o.streams.len(),
                metadata,
                chapters,
                shortest: o.fo.flag("shortest"),
                sparse,
                video_stream: o.streams.iter().position(|s| s.media == MediaType::Video),
                allow_negative_ts: o.format.name == "mp4",
                pts_only: matches!(o.format.name, "matroska" | "webm"),
                primary: o.index == 0,
                out_stop: out_stop.clone(),
                size_limit: o.fo.get("fs").and_then(parse_size),
            },
            rx,
        ));
        mux_tx.push(tx);
        out_stops.push(out_stop);
    }

    // per output stream metadata / disposition helpers
    let stream_meta =
        |o: &OutputPlan, st: &OutStreamPlan, src: Option<&Stream>| -> (Metadata, fffmpeg_core::Disposition) {
            let mut md = src.map(|s| s.metadata.clone()).unwrap_or_default();
            let mut disp = src.map(|s| s.disposition).unwrap_or_default();
            if o.fo.get("map_metadata").map_or(false, |v| v.starts_with('-')) {
                md = Metadata::new();
            }
            for m in o.fo.all("metadata") {
                if let Some(spec) = m.spec.strip_prefix("s") {
                    let spec = spec.trim_start_matches(':');
                    if spec_matches(spec, st.ident) {
                        if let Some((k, v)) = m.value.split_once('=') {
                            if v.is_empty() {
                                md.remove(k);
                            } else {
                                md.set(k, v);
                            }
                        }
                    }
                }
            }
            if let Some(d) = o.fo.get_for("disposition", st.ident) {
                disp = fffmpeg_core::Disposition::default();
                for flag in d.split('+') {
                    match flag {
                        "default" => disp.default = true,
                        "forced" => disp.forced = true,
                        "attached_pic" => disp.attached_pic = true,
                        _ => {}
                    }
                }
            }
            (md, disp)
        };

    // ---- graph plumbing ----
    let mut graph_jobs: Vec<GraphJob> = Vec::new();
    let mut enc_rx: Vec<Vec<Option<BatchRx<EncMsg>>>> = Vec::new();
    // remember which input stream is the (single) source of each graph for metadata
    let mut graph_src: Vec<Option<(usize, usize)>> = Vec::new();
    for gp in graphs {
        let GraphPlan { mut graph, desc, inputs: g_inputs, outputs: g_outputs } = gp;
        // pixel format constraints of the consumers
        for (pad, target) in g_outputs.iter().enumerate() {
            let Some((oi, si)) = *target else { continue };
            let o = &outputs[oi];
            let st = &o.streams[si];
            if st.media != MediaType::Video {
                continue;
            }
            let enc = st.encoder.expect("graph outputs are always encoded");
            let mut accept: Vec<PixelFormat> = enc.pix_fmts.to_vec();
            if o.format.name == "yuv4mpegpipe" {
                accept = fffmpeg_raw::y4m::Y4M_PIX_FMTS.to_vec();
            }
            if let Some(name) = o.fo.get_for("pix_fmt", st.ident) {
                let (fmt, _full) =
                    PixelFormat::parse(name).ok_or_else(|| Error::arg(format!("unknown pixel format '{name}'")))?;
                if accept.is_empty() || accept.contains(&fmt) {
                    accept = vec![fmt];
                } else {
                    let alt = crate::graph::choose_pix_fmt(fmt, &accept);
                    log_warn!(
                        "Incompatible pixel format '{}' for codec '{}', auto-selecting format '{}'",
                        fmt,
                        enc.name,
                        alt
                    );
                    accept = vec![alt];
                }
            }
            if !accept.is_empty() {
                graph.outputs[pad].accept = Some(accept);
            }
        }
        let mut in_rx = Vec::new();
        let mut in_streams = Vec::new();
        for &(f, s) in &g_inputs {
            let cap = if inputs[f].streams[s].media_type() == MediaType::Video { 8 } else { 32 };
            let (tx, rx) = batch_channel::<Frame>(cap);
            dec_sinks[f][s].push(BatchTx::new(tx));
            in_rx.push(rx);
            in_streams.push(inputs[f].streams[s].clone());
        }
        let mut out_tx = Vec::new();
        let mut rxs = Vec::new();
        for _ in 0..g_outputs.len() {
            let (tx, rx) = batch_channel::<EncMsg>(8);
            out_tx.push(BatchTx::new(tx));
            rxs.push(Some(rx));
        }
        graph_src.push(if g_inputs.len() == 1 { Some(g_inputs[0]) } else { None });
        enc_rx.push(rxs);
        let out_fmts = vec![None; out_tx.len()];
        graph_jobs.push(GraphJob { graph, desc, in_streams, in_ids: g_inputs.clone(), in_rx, out_tx, out_fmts });
    }

    // ---- output streams: encoders and copy routes ----
    // `(input file, stream)` of the decoders whose pictures nobody reads.
    let mut drop_pictures: Vec<(usize, usize)> = Vec::new();
    let mut primary_video_assigned = false;
    for o in &outputs {
        for (si, st) in o.streams.iter().enumerate() {
            let tx = mux_tx[o.index].clone();
            let max_frames = o.fo.get_for("frames", st.ident).and_then(|v| v.parse::<u64>().ok());
            let primary_video = o.index == 0 && st.media == MediaType::Video && !primary_video_assigned;
            if primary_video {
                primary_video_assigned = true;
            }
            match st.source {
                Source::Stream { file, stream } => {
                    // stream copy
                    let src = &inputs[file].streams[stream];
                    let (md, disp) = stream_meta(o, st, Some(src));
                    let mut params = src.params.clone();
                    params.codec_id = st.codec_id;
                    if st.sub_from.is_some() {
                        params.extradata = if st.codec_id == CodecId::Ass { default_ass_header() } else { Vec::new() };
                        params.codec_tag = 0;
                    }
                    if let Some(tag) = o.fo.get_for("tag", st.ident) {
                        if tag.len() == 4 {
                            params.codec_tag = fffmpeg_core::fourcc(tag.as_bytes().try_into().unwrap());
                        }
                    } else if inputs[file].format.name != o.format.name {
                        params.codec_tag = 0;
                    }
                    let mut out_st = Stream::new(si, params, src.time_base);
                    out_st.metadata = md;
                    out_st.disposition = disp;
                    out_st.duration = src.duration;
                    out_st.nb_frames = src.nb_frames;
                    let _ = tx.send(Batch::One(MuxMsg::Ready(si, Box::new(out_st))));
                    routes[file][stream].push(Route::Copy(Box::new(CopyRoute {
                        tx,
                        out_index: si,
                        ss_us: o.ss_us,
                        end_us: o.end_us,
                        need_key: st.media == MediaType::Video && (o.ss_us > 0 || inputs[file].seeking),
                        cut_start: o.ss_us > 0 || inputs[file].seeking,
                        started: false,
                        out_stop: out_stops[o.index].clone(),
                        max_frames,
                        count: 0,
                        sub: st.sub_from.map(|f| (f, st.codec_id)),
                        sub_counter: 0,
                    })));
                }
                Source::Graph { graph, pad } => {
                    let enc = st.encoder.expect("graph outputs are always encoded");
                    let src = graph_src[graph].map(|(f, s)| &inputs[f].streams[s]);
                    let (md, disp) = stream_meta(o, st, src);
                    let mut options = o.fo.private_options(OUTPUT_KNOWN, Some(st.ident));
                    if let Some(q) = o.fo.get_for_default("q", st.ident, MediaType::Video) {
                        options.set("q", q);
                    }
                    let bit_rate =
                        o.fo.get_for_default("b", st.ident, MediaType::Video)
                            .map(|v| parse_size(v).ok_or_else(|| Error::arg(format!("invalid bitrate '{v}'"))))
                            .transpose()?
                            .unwrap_or(0);
                    let forced_rate = o.fo.get_for("r", st.ident).and_then(Rational::parse).filter(|r| r.is_valid());
                    let sample_fmt_req = o.fo.get_for("sample_fmt", st.ident).and_then(SampleFormat::from_name);
                    if st.media == MediaType::Audio {
                        if let Some(f) = graph_jobs[graph].out_fmts.get_mut(pad) {
                            *f = Some((sample_fmt_req, enc.sample_fmts));
                        }
                    }
                    let threads = o.fo.get("threads").and_then(|v| v.parse().ok()).unwrap_or(threads_global);
                    // The null muxer throws the picture away: do not pack it into a packet first.
                    let discard = o.format.name == "null" && enc.name == "rawvideo";
                    if discard {
                        options.set("discard", "1");
                    }
                    let mut tx = BatchTx::new(tx);
                    // When this encoder is all that a decoder works for, and the graph in
                    // between only passes frames on, the pictures are dropped at the decoder
                    // (`DecJob::drop_pictures`) and what is left of the frames travels in groups.
                    if discard && !options.contains("chunks") && graph_jobs[graph].graph.is_passthrough() {
                        let (f, s) = graph_jobs[graph].in_ids[0];
                        if dec_sinks[f][s].len() == 1 {
                            drop_pictures.push((f, s));
                            dec_sinks[f][s][0].limit = BATCH;
                            graph_jobs[graph].out_tx[pad].limit = BATCH;
                            tx.limit = BATCH;
                        }
                    }
                    let job = EncJob {
                        label: format!("out#{}:{}/{}", o.index, si, enc.name),
                        out_index: si,
                        media: st.media,
                        desc: enc,
                        global_header: o.format.global_header,
                        options,
                        bit_rate,
                        forced_rate,
                        src_rate: src.map(|s| s.params.frame_rate).unwrap_or(Rational::ZERO),
                        sample_fmt_req,
                        ss_us: o.ss_us,
                        end_us: o.end_us,
                        max_frames,
                        metadata: md,
                        disposition: disp,
                        threads,
                        primary_video,
                        out_stop: out_stops[o.index].clone(),
                        reg,
                    };
                    let rx = enc_rx[graph][pad].take().expect("graph output consumed twice");
                    let name = format!("enc:{}", job.label);
                    let _ = job.media;
                    handles.push(spawn(name, &shared, move |sh| run_encoder(job, rx, tx, sh)));
                }
            }
        }
    }
    drop(mux_tx);

    // ---- print the plan ----
    if dry_run {
        // Dry run: show what would happen and stop (an FFFmpeg extension).
        print!("{}", describe_plan(&inputs, &outputs, &graph_jobs));
        // Encoder threads are already waiting for frames: tell them this is a deliberate stop.
        // They are not joined: nothing has been started that could feed them.
        shared.stop.store(true, Ordering::SeqCst);
        return Ok(Summary { frames: 0, bytes: 0, out_time_us: 0, elapsed: started.elapsed(), decode_errors: 0 });
    }

    if crate::log::enabled(crate::log::INFO) {
        eprint!("{}", describe_plan(&inputs, &outputs, &graph_jobs));
    }

    // ---- start muxers, graphs, decoders, demuxers ----
    let (mux_alive_tx, mux_alive_rx) = bounded::<()>(0);
    for (job, rx) in mux_jobs {
        let name = format!("mux:{}", job.url);
        let alive = mux_alive_tx.clone();
        mux_handles.push(spawn(name, &shared, move |sh| {
            // Dropped when this muxer ends, however it ends: wakes the progress loop at once.
            let _alive = alive;
            run_muxer(job, rx, sh)
        }));
    }
    for job in graph_jobs {
        let name = format!("filter:{}", job.desc);
        handles.push(spawn(name, &shared, move |sh| run_graph(job, sh)));
    }
    // True when every output asks for at most a few frames (`-frames:v 1` and friends).
    let few_frames = !cl.outputs.is_empty()
        && cl.outputs.iter().all(|o| {
            let limits = o.all("frames");
            !limits.is_empty() && limits.iter().all(|l| l.value.parse::<u64>().map_or(false, |n| n <= 8))
        });
    for (f, inp) in inputs.iter().enumerate() {
        for (s, sinks) in dec_sinks[f].iter_mut().enumerate() {
            if sinks.is_empty() {
                continue;
            }
            let stream = inp.streams[s].clone();
            // `-threads N` before `-i` applies to this input's decoders.
            let dec_threads: usize = inp.opts.get("threads").and_then(|v| v.parse().ok()).unwrap_or(threads_global);
            let mut dopts = inp.opts.private_options(INPUT_KNOWN, Some(ident_of(&inp.streams, s)));
            dopts.set("threads", dec_threads.to_string());
            // Single-threaded software H.264 (OpenH264): decode closed GOPs on several cores.
            // The native "h264" decoder threads by frame itself and takes `threads` directly.
            let gop_parallel = |d: &fffmpeg_core::registry::CodecDesc| {
                dec_threads != 1 && !few_frames && crate::gopdec::is_supported(d.id) && d.name == "libopenh264"
            };
            let dec = match inp.opts.get_for("c", ident_of(&inp.streams, s)) {
                Some(name) => {
                    let d = reg
                        .decoder_by_name(name)
                        .ok_or_else(|| Error::not_found(format!("unknown decoder '{name}'")))?;
                    if gop_parallel(d) {
                        crate::gopdec::GopParallelDecoder::new(d.decoder.unwrap(), &stream.params, &dopts, dec_threads)
                            .map(|p| Box::new(p) as Box<dyn Decoder>)
                    } else {
                        (d.decoder.unwrap())(&stream.params, &dopts)
                    }
                }
                None => match {
                    // `-hwaccel none` keeps to software decoders, `-hwaccel videotoolbox` / `auto`
                    // asks for the hardware one; without the option the registry's order decides.
                    let id = stream.params.codec_id;
                    let is_hw = |c: &&fffmpeg_core::registry::CodecDesc| c.name.contains("videotoolbox");
                    let all = || reg.codecs.iter().filter(move |c| c.id == id && c.decoder.is_some());
                    match inp.opts.get("hwaccel") {
                        Some("none") => {
                            all().filter(|c| !is_hw(c)).max_by_key(|c| c.priority).or_else(|| reg.decoder(id))
                        }
                        Some(_) => all().filter(is_hw).max_by_key(|c| c.priority).or_else(|| reg.decoder(id)),
                        None => reg.decoder(id),
                    }
                } {
                    Some(d) if gop_parallel(d) => {
                        match crate::gopdec::GopParallelDecoder::new(
                            d.decoder.unwrap(),
                            &stream.params,
                            &dopts,
                            dec_threads,
                        ) {
                            Ok(p) => Ok(Box::new(p) as Box<dyn Decoder>),
                            // This decoder cannot handle the stream: let the registry try the others.
                            Err(Error::Unsupported(_)) => reg.make_decoder(&stream.params, &dopts),
                            Err(e) => Err(e),
                        }
                    }
                    // Packets of these codecs are independent: decode them on several cores, in order.
                    Some(d)
                        if dec_threads != 1
                            && crate::pardec::is_independent(d.id)
                            && !d.name.contains("videotoolbox") =>
                    {
                        crate::pardec::ParallelDecoder::new(d.decoder.unwrap(), &stream.params, &dopts, dec_threads)
                            .map(|p| Box::new(p) as Box<dyn Decoder>)
                    }
                    // Only a handful of frames wanted (thumbnails): opening a hardware decoder session
                    // costs more than decoding them in software.
                    Some(d) if few_frames && d.name.contains("videotoolbox") => reg
                        .codecs
                        .iter()
                        .filter(|c| c.id == d.id && c.decoder.is_some() && !c.name.contains("videotoolbox"))
                        .max_by_key(|c| c.priority)
                        .and_then(|c| (c.decoder.unwrap())(&stream.params, &dopts).ok())
                        .map_or_else(|| reg.make_decoder(&stream.params, &dopts), Ok),
                    // The chosen decoder first; the registry's fallback chain when it declines the stream.
                    Some(d) => match (d.decoder.unwrap())(&stream.params, &dopts) {
                        Err(Error::Unsupported(_)) => reg.make_decoder(&stream.params, &dopts),
                        r => r,
                    },
                    None => reg.make_decoder(&stream.params, &dopts),
                },
            }
            .or_else(|e| {
                // Last resort on macOS: the system's own software decoder (interlaced H.264 and
                // other streams that neither the hardware nor our decoders take).
                let user_chose = inp.opts.get_for("c", ident_of(&inp.streams, s)).is_some();
                let vt = reg
                    .codecs
                    .iter()
                    .find(|c| c.id == stream.params.codec_id && c.decoder.is_some() && c.name.contains("videotoolbox"));
                match (e, vt) {
                    (Error::Unsupported(m), Some(vt)) if !user_chose => {
                        let mut o = dopts.clone();
                        o.set("allow_sw", "1");
                        (vt.decoder.unwrap())(&stream.params, &o).map_err(|_| Error::Unsupported(m))
                    }
                    (e, _) => Err(e),
                }
            })
            .map_err(|e| match e {
                Error::NotFound(m) => Error::NotFound(format!("stream #{f}:{s}: {m}")),
                other => Error::InvalidData(format!(
                    "stream #{f}:{s}: could not open the '{}' decoder: {other}",
                    stream.params.codec_id
                )),
            })?;
            let cap = if stream.params.codec_id == CodecId::RawVideo {
                ((6 << 20) / (stream.params.width * stream.params.height * 3 / 2).max(1)).clamp(1, 64)
            } else if stream.media_type() == MediaType::Video {
                64
            } else {
                256
            };
            // The decoder takes up to half of the queue at a time, so that a demuxer waiting
            // on the full queue is woken once per group of packets, not once per packet.
            // Half of the packets wait in the channel, half with the decoder: `cap` in all.
            let ahead = cap / 2;
            let (tx, mut rx) = batch_channel::<Packet>(cap - ahead);
            rx.ahead = ahead;
            routes[f][s].push(Route::Decode(tx));
            let job = DecJob {
                label: format!("in#{f}:{s}/{}", stream.params.codec_id),
                stream,
                end_us: inp.end_us,
                trim_start: inp.seeking,
                drop_pictures: drop_pictures.contains(&(f, s)),
            };
            let sinks = std::mem::take(sinks);
            let name = format!("dec:{}", job.label);
            handles.push(spawn(name, &shared, move |sh| run_decoder(dec, job, rx, sinks, sh)));
        }
    }
    let mut routes_iter = routes.into_iter();
    for inp in inputs {
        let r = routes_iter.next().unwrap();
        let name = format!("demux:{}", inp.url);
        handles.push(spawn(name, &shared, move |sh| run_demuxer(inp, r, sh)));
    }

    // ---- wait, reporting progress ----
    let stats = cl.global("stats").map_or(true, |v| v != "0") && crate::log::enabled(crate::log::INFO);
    let progress_url = cl.global("progress").map(str::to_string);
    let mut progress_out = match &progress_url {
        Some(u) => Some(Output::create(u)?),
        None => None,
    };
    let mut last_print = Instant::now();
    drop(mux_alive_tx);
    loop {
        // Disconnects the moment the last muxer finishes; no polling delay at the end of a job.
        if mux_alive_rx.recv_timeout(Duration::from_millis(100)) != Err(crossbeam_channel::RecvTimeoutError::Timeout) {
            break;
        }
        if last_print.elapsed() >= Duration::from_millis(500) {
            last_print = Instant::now();
            if stats {
                eprint!("{}\r", progress_line(&shared, started.elapsed()));
            }
            if let Some(p) = &mut progress_out {
                let _ = p.write(progress_block(&shared, started.elapsed(), false).as_bytes());
                let _ = p.flush();
            }
        }
    }
    for h in mux_handles {
        let _ = h.join();
    }
    // Muxers are done; make sure everything else unwinds.
    shared.stop.store(true, Ordering::SeqCst);
    for h in handles {
        let _ = h.join();
    }
    shared.done.store(true, Ordering::SeqCst);
    let elapsed = started.elapsed();
    if stats {
        eprintln!("{}", progress_line(&shared, elapsed));
    }
    if let Some(p) = &mut progress_out {
        let _ = p.write(progress_block(&shared, elapsed, true).as_bytes());
        let _ = p.flush();
    }
    if shared.failed.load(Ordering::SeqCst) {
        let msg = shared.error.lock().unwrap().clone().unwrap_or_else(|| "unknown error".into());
        return Err(Error::InvalidData(msg));
    }
    Ok(Summary {
        frames: shared.frames.load(Ordering::Relaxed),
        bytes: shared.bytes.load(Ordering::Relaxed),
        out_time_us: shared.out_time_us.load(Ordering::Relaxed),
        elapsed,
        decode_errors: shared.decode_errors.load(Ordering::Relaxed),
    })
}

#[cfg(feature = "formats")]
fn default_ass_header() -> Vec<u8> {
    fffmpeg_formats::subtitles::default_ass_header()
}
#[cfg(not(feature = "formats"))]
fn default_ass_header() -> Vec<u8> {
    Vec::new()
}

fn progress_line(shared: &Shared, elapsed: Duration) -> String {
    let frames = shared.frames.load(Ordering::Relaxed);
    let bytes = shared.bytes.load(Ordering::Relaxed);
    let t = shared.out_time_us.load(Ordering::Relaxed).max(0);
    let secs = elapsed.as_secs_f64().max(1e-6);
    let fps = frames as f64 / secs;
    let bitrate = if t > 0 { bytes as f64 * 8.0 / (t as f64 / 1e6) / 1000.0 } else { 0.0 };
    let speed = t as f64 / 1e6 / secs;
    let mut s = String::new();
    if frames > 0 {
        s.push_str(&format!("frame={frames:5} fps={fps:3.0} "));
    }
    s.push_str(&format!(
        "size={:8}KiB time={} bitrate={:6.1}kbits/s speed={:.3}x    ",
        bytes / 1024,
        format_time(t),
        bitrate,
        speed
    ));
    s
}

fn progress_block(shared: &Shared, elapsed: Duration, end: bool) -> String {
    let frames = shared.frames.load(Ordering::Relaxed);
    let bytes = shared.bytes.load(Ordering::Relaxed);
    let t = shared.out_time_us.load(Ordering::Relaxed).max(0);
    let secs = elapsed.as_secs_f64().max(1e-6);
    format!(
        "frame={}\nfps={:.2}\ntotal_size={}\nout_time_us={}\nout_time={}\nspeed={:.3}x\nprogress={}\n",
        frames,
        frames as f64 / secs,
        bytes,
        t,
        format_time(t),
        t as f64 / 1e6 / secs,
        if end { "end" } else { "continue" }
    )
}

fn describe_plan(inputs: &[InputFile], outputs: &[OutputPlan], graphs: &[GraphJob]) -> String {
    let mut s = String::from("Stream mapping:\n");
    for o in outputs {
        for (si, st) in o.streams.iter().enumerate() {
            match st.source {
                Source::Stream { file, stream } => {
                    s.push_str(&format!("  Stream #{file}:{stream} -> #{}:{si} (copy)\n", o.index));
                }
                Source::Graph { graph, .. } => {
                    let enc = st.encoder.map(|e| e.name).unwrap_or("?");
                    let desc = &graphs[graph].desc;
                    let from: Vec<String> = graphs[graph]
                        .in_ids
                        .iter()
                        .map(|&(f, i)| format!("#{f}:{i} ({})", inputs[f].streams[i].params.codec_id))
                        .collect();
                    let from = if from.is_empty() { String::from("sources") } else { from.join(" + ") };
                    let filt = if desc == "null" || desc == "anull" { String::new() } else { format!(" [{desc}]") };
                    s.push_str(&format!("  Stream {from}{filt} -> #{}:{si} ({enc})\n", o.index));
                }
            }
        }
        s.push_str(&format!("Output #{}, {}, to '{}'\n", o.index, o.format.name, o.url));
    }
    s
}

/// Convert planar audio to the layout / format an encoder wants (used by tests and tools).
pub fn convert_audio(data: &AudioData, fmt: SampleFormat) -> AudioData {
    data.convert(fmt)
}

#[allow(dead_code)]
fn _assert_send() {
    fn is_send<T: Send>() {}
    is_send::<EncMsg>();
    is_send::<MuxMsg>();
    let _ = log_error_marker;
}

#[allow(dead_code)]
fn log_error_marker() {
    log_error!("");
    log_info!("");
}
