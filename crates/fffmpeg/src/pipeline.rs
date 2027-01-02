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
use crate::timing::{DecodeClock, SampleClock};
use crate::{log_error, log_info, log_verbose, log_warn};
use crossbeam_channel::{bounded, Receiver, RecvError, RecvTimeoutError, Sender, TryRecvError};
use fffmpeg_core::force_key::REQUESTS;
use fffmpeg_core::options::parse_size;
use fffmpeg_core::rate_wish::WISHES;
use fffmpeg_core::rational::{format_time, parse_time, rescale};
use fffmpeg_core::registry::{CodecDesc, FormatDesc, ProbeData};
use fffmpeg_core::traits::{Chapter, Decoder, Demuxer, Encoder, EncoderConfig, LinkInfo, Muxer};
use fffmpeg_core::{
    AudioData, CodecId, CodecParameters, ColorMatrix, ColorRange, Error, Frame, Input, MediaType, Metadata, Options,
    Orientation, Output, Packet, PixelFormat, Rational, Registry, Result, SampleFormat, Stream,
};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Options consumed by the front end for inputs (everything else goes to the demuxer / decoders).
const INPUT_KNOWN: &[&str] = &[
    "bsf",
    "f",
    "ss",
    "t",
    "to",
    "sseof",
    "itsoffset",
    "dump_attachment",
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
    "sseof",
    "itsscale",
    "readrate_initial_burst",
    "readrate_catchup",
    "find_stream_info",
    "hwaccel_device",
    "display_rotation",
    "display_hflip",
    "display_vflip",
    "isync",
];

/// Options of ffmpeg that are accepted and do nothing here, because what they tune does
/// not exist in this program or cannot change the result: queue sizes and thread counts
/// of ffmpeg's own scheduler, CPU feature overrides, the gate for experimental codecs
/// (nothing here is behind it), hardware device selection. `-copytb` and `-qphist` change
/// nothing in ffmpeg 8 either (the muxers choose their time bases themselves).
const NO_OPS: &[&str] = &[
    "thread_queue_size",
    "filter_threads",
    "filter_complex_threads",
    "hwaccel_output_format",
    "hwaccel_device",
    "find_stream_info",
    "cpuflags",
    "cpucount",
    "max_alloc",
    "strict",
    "shortest_buf_duration",
    "stdin",
    "hide_banner",
    "copytb",
    "qphist",
];

/// Options of ffmpeg that are accepted but not implemented: each use is answered with a
/// warning, never silently. (README, "Known differences", lists them.)
const NOT_IMPLEMENTED: &[&str] = &["benchmark_all", "print_graphs", "dump", "hex", "recast_media"];

/// Say which of the given options do nothing (see [`NOT_IMPLEMENTED`]).
fn warn_not_implemented(cl: &CommandLine) {
    let mut seen: Vec<&str> = Vec::new();
    let all = cl
        .global
        .iter()
        .chain(cl.inputs.iter().flat_map(|f| f.opts.iter()))
        .chain(cl.outputs.iter().flat_map(|f| f.opts.iter()));
    for o in all {
        let name = o.name.as_str();
        if seen.contains(&name) {
            continue;
        }
        if NOT_IMPLEMENTED.contains(&name) {
            seen.push(name);
            log_warn!("Option '{name}' is accepted for compatibility with ffmpeg but not implemented: it is ignored.");
        }
    }
    let _ = NO_OPS;
}

/// Options consumed by the front end for outputs (everything else goes to the muxer / encoders).
const OUTPUT_KNOWN: &[&str] = &[
    "passlogfile",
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
    "max_interleave_delta",
    "max_muxing_queue_size",
    "muxing_queue_data_threshold",
    "avoid_negative_ts",
    "output_ts_offset",
    "strict",
    "copytb",
    "bsf",
    "q",
    "copyinkf",
    "copypriorss",
    "fpsmax",
    "shortest_buf_duration",
    "enc_time_base",
    "apad",
    "frame_drop_threshold",
    "autoscale",
    "force_fps",
    "target",
    "reinit_filter",
    "filter_threads",
    "sws_flags",
    "ignore_unknown",
    "copy_unknown",
    "color_range",
    "colorspace",
    // (like ffmpeg, which then writes what the frames say)
    "color_primaries",
    "color_trc",
    "chroma_sample_location",
    "attach",
];

/// The chapters of an input on the clock of an output: moved by the seek, those that lie
/// outside of the output left out and the others cut to it.
fn cut_chapters(inp: &InputFile, o: &OutputPlan) -> Vec<fffmpeg_core::Chapter> {
    let offset = o.ss_us - inp.ts_offset_us;
    let length = o.end_us.unwrap_or(i64::MAX);
    let mut kept = Vec::new();
    for c in inp.demuxer.chapters() {
        if c.end_us < offset {
            continue;
        }
        if c.start_us.saturating_sub(offset) > length {
            break;
        }
        kept.push(fffmpeg_core::Chapter {
            start_us: (c.start_us - offset).max(0),
            end_us: (c.end_us - offset).min(length),
            title: c.title.clone(),
        });
    }
    kept
}

/// `-dump_attachment[:spec] file`: write the attached files of an input out. Without a
/// name (an empty argument) the file is called what the container says.
fn dump_attachments(inp: &InputFile, index: usize, cl: &CommandLine) -> std::result::Result<(), crate::fail::Failure> {
    let ctx = |i: usize| crate::fail::ctx(&format!("aist#{index}:{i}/none"));
    for (i, st) in inp.streams.iter().enumerate() {
        let Some(wanted) = inp.opts.get_for("dump_attachment", ident_of(&inp.streams, i)) else { continue };
        if st.media_type() != MediaType::Attachment || st.params.extradata.is_empty() {
            continue;
        }
        let name = if wanted.is_empty() { st.metadata.get_ci("filename").unwrap_or("") } else { wanted };
        let refuse = |line: String| crate::fail::Failure {
            code: 254,
            text: format!(
                "{line}\nError opening input file {0}.\nError opening input files: No such file or directory",
                inp.url
            ),
        };
        // a name out of the file stays in this directory
        let safe = !wanted.is_empty() || !(name.contains('/') || name.contains('\\') || name == "..");
        if name.is_empty() || !safe {
            return Err(refuse(format!("{} No filename specified and no 'filename' tag", ctx(i))));
        }
        confirm_overwrite(name, cl)?;
        std::fs::write(name, &st.params.extradata)
            .map_err(|_| refuse(format!("{} Could not open file {name} for writing.", ctx(i))))?;
        log_info!("{} Wrote attachment ({} bytes) to '{name}'", ctx(i), st.params.extradata.len());
    }
    Ok(())
}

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
    /// Exit status of the first failure (ffmpeg's: the low byte of the negated error code).
    pub exit_code: std::sync::atomic::AtomicU8,
    /// Frames repeated / left out by the frame rate conversion of the primary video stream.
    pub dup_frames: AtomicU64,
    pub drop_frames: AtomicU64,
    /// Payload written to the first output, by kind: video, audio, subtitles, everything else.
    pub payload: [AtomicU64; 4],
    /// The first output has a video stream, and whether it is a stream copy.
    pub has_video: AtomicBool,
    pub video_copy: AtomicBool,
    /// Exit status of a run whose outputs are complete, but which ffmpeg does not call a
    /// success: too many decoding errors, `-abort_on`.
    pub late_code: std::sync::atomic::AtomicU8,
    /// `-vstats_file`: one line per encoded video frame.
    pub vstats: Mutex<Option<std::fs::File>>,
    /// Why the run failed, in ffmpeg's words, with its exit status.
    pub failure: Mutex<Option<crate::fail::Failure>>,
}

impl Shared {
    fn give_up(&self, f: crate::fail::Failure) {
        let mut g = self.failure.lock().unwrap();
        if g.is_none() {
            *g = Some(f);
        }
    }

    fn fail(&self, context: &str, e: &Error) {
        self.failed.store(true, Ordering::SeqCst);
        self.stop.store(true, Ordering::SeqCst);
        let mut g = self.error.lock().unwrap();
        if g.is_none() {
            self.exit_code.store(crate::fail::describe(e).1, Ordering::SeqCst);
            // A message that already names its source in ffmpeg's form stands as it is.
            *g = Some(match crate::fail::detail(e) {
                Some(d) if d.starts_with('[') && d.contains(" @ 0x") => d.to_string(),
                _ => format!("{context}: {e}"),
            });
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
    /// Pictures whose tiles are streams (HEIC, AVIF).
    grids: Vec<fffmpeg_core::TileGrid>,
    pub opts: FileOpts,
    /// Added to every timestamp (microseconds).
    ts_offset_us: i64,
    /// The time in the file that reading starts at, and whether the file says when it begins.
    origin_us: i64,
    has_start: bool,
    /// `-isync`: the input to keep in step with, -1 = none.
    isync: i64,
    /// `-ss` / `-sseof` of the input, from its start.
    ss_us: i64,
    /// Stop reading at this (offset-adjusted) time.
    end_us: Option<i64>,
    /// Frames before `cut_us` are discarded after decoding (accurate seek).
    seeking: bool,
    /// Where the wanted part begins on the (offset) time line: zero, or the seek position
    /// itself with `-copyts`.
    cut_us: i64,
    loops: i64,
    /// Read at this multiple of real time (`-re` is 1); 0 = as fast as possible.
    readrate: f64,
    /// `-readrate_initial_burst`, `-readrate_catchup`.
    readrate_burst: f64,
    readrate_catchup: Option<f64>,
    /// `-itsscale`: timestamps are multiplied by this before anything else.
    ts_scale: f64,
    /// `-skip_frame nokey`: only keyframes of video streams are decoded.
    key_only: bool,
    /// `-r` as an input option.
    force_rate: Option<Rational>,
    /// `-ss` was asked for but the demuxer cannot seek: packets are read from the start
    /// and those in front of the last keyframe before the position are thrown away here.
    soft_seek: bool,
    /// `-noaccurate_seek`: the duration (`-t`) counts from where the seek really landed.
    relative_end: bool,
    /// Where the file begins, when that is what its timestamps are moved by (no `-copyts`).
    start_us: i64,
    /// Copied streams are read up to the duration (`-t`) counted from here.
    copy_from_us: i64,
}

impl InputFile {
    /// `-an`, `-vn`, `-sn`, `-dn` in front of an input: its streams of that kind do not exist
    /// for stream selection.
    fn ignores(&self, media: MediaType) -> bool {
        self.opts.flag(match media {
            MediaType::Video => "vn",
            MediaType::Audio => "an",
            MediaType::Subtitle => "sn",
            MediaType::Data | MediaType::Attachment => "dn",
        })
    }
}

/// `-isync N`: an input is shifted as much as input `N` is, so that both keep the distance
/// they have on the clock their timestamps come from.
fn sync_inputs(cl: &CommandLine, inputs: &mut [InputFile]) -> Result<()> {
    let refs: Vec<i64> = inputs.iter().map(|i| i.isync).collect();
    if refs.iter().enumerate().all(|(i, r)| *r < 0 || *r == i as i64) {
        return Ok(());
    }
    if cl.global_flag("copyts") && !cl.global_flag("start_at_zero") {
        return Err(Error::arg("Use of -isync requires that start_at_zero be set if copyts is set."));
    }
    // (where reading starts, seeks included)
    let starts: Vec<Option<i64>> = inputs.iter().map(|i| i.has_start.then_some(i.origin_us)).collect();
    for (i, &r) in refs.iter().enumerate() {
        if r < 0 || r == i as i64 {
            continue;
        }
        let r = r as usize;
        let Some(other) = refs.get(r) else {
            return Err(Error::arg(format!("-isync for input {i} references non-existent input {r}.")));
        };
        if *other >= 0 && *other != r as i64 {
            log_warn!("-isync for input {i} references a resynced input {r}. Sync not set.");
            continue;
        }
        let (Some(own), Some(first)) = (starts[i], starts[r]) else {
            log_warn!("Unable to identify start times for Inputs #{i} and {r} both. Sync skipped.");
            continue;
        };
        inputs[i].ts_offset_us += own - first;
    }
    Ok(())
}

fn time_opt(fo: &FileOpts, name: &str) -> Result<Option<i64>> {
    match fo.get(name) {
        None => Ok(None),
        Some(v) => {
            parse_time(v).map(Some).ok_or_else(|| Error::arg(format!("Invalid duration for option {name}: {v}")))
        }
    }
}

/// Open an input URL and find its demuxer. Shared with fffprobe.
pub fn open_demuxer(
    reg: &'static Registry,
    url: &str,
    forced_format: Option<&str>,
    options: &Options,
) -> Result<(&'static FormatDesc, Box<dyn Demuxer>)> {
    // What the RTMP protocol delivers is FLV by definition: no waiting for bytes to probe.
    let forced_format =
        forced_format
            .or(matches!(fffmpeg_core::io::protocol_of(url).as_deref(), Some("rtmp" | "rtmps")).then_some("flv"));
    if let Some(name) = forced_format {
        let desc = reg.demuxer_by_name(name).ok_or_else(|| Error::arg(format!("Unknown input format: '{name}'")))?;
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
                log_verbose!("{url}: could not detect the input format (use -f to force one)");
                Error::invalid("")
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
        // (ffmpeg says this one without the file name)
        Error::InvalidData(m) if m == "moov atom not found" => Error::InvalidData(m),
        Error::InvalidData(m) => Error::InvalidData(format!("{url}: {m}")),
        Error::Unsupported(m) => Error::Unsupported(format!("{url}: {m}")),
        Error::Eof => Error::InvalidData(format!("{url}: unexpected end of file")),
        other => other,
    }
}

fn open_input(reg: &'static Registry, fo: &FileOpts, index: usize, copyts: bool, from_zero: bool) -> Result<InputFile> {
    if let Some((line, _)) = bad_specifier(fo, "") {
        return Err(Error::arg(line));
    }
    for o in fo.all("bsf") {
        // what would be applied to the packets read; the parsers here see to these
        let plain = |f: &str| matches!(f, "null" | "" | "h264_mp4toannexb" | "hevc_mp4toannexb" | "aac_adtstoasc");
        if let Some(f) = o.value.split(',').map(|f| f.split('=').next().unwrap_or(f).trim()).find(|f| !plain(f)) {
            return Err(Error::unsupported(format!("Bitstream filter '{f}': -bsf is not implemented for inputs.")));
        }
    }
    let mut options = fo.private_options(INPUT_KNOWN, None);
    take_fflags(&mut options, true);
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
    let mut streams: Vec<Stream> = demuxer.streams().to_vec();
    for i in 0..streams.len() {
        if let Some(name) = fo.get_for("c", ident_of(&streams, i)) {
            if reg.decoder_by_name(name).is_none() {
                return Err(Error::not_found(format!("Unknown decoder '{name}'")));
            }
        }
    }
    // `-display_rotation` (counter-clockwise), `-display_hflip`, `-display_vflip`: how the
    // picture is to be shown, whatever the file says.
    for i in 0..streams.len() {
        if streams[i].media_type() != MediaType::Video {
            continue;
        }
        let id = ident_of(&streams, i);
        let turn = match fo.get_for("display_rotation", id) {
            Some(v) => Some(
                v.trim()
                    .parse::<f64>()
                    .ok()
                    .filter(|d| d.is_finite())
                    .ok_or_else(|| Error::arg(format!("Expected number for display_rotation but found: {v}")))?,
            ),
            None => None,
        };
        let on = |name| fo.get_for(name, id).is_some_and(|v| v.trim() != "0");
        let (h, v) = (on("display_hflip"), on("display_vflip"));
        if turn.is_some() || h || v {
            // top and bottom exchanged is a mirror image turned by half
            let half = if v { 180.0 } else { 0.0 };
            Orientation::new(half - turn.unwrap_or(0.0), h != v).store(&mut streams[i].metadata);
        }
    }
    // `-r` in front of an input: its video frames are evenly spaced at that rate,
    // whatever their timestamps say.
    let force_rate = fo.get("r").and_then(Rational::parse).filter(|r| r.is_valid());
    if let Some(r) = force_rate {
        for st in streams.iter_mut().filter(|s| s.media_type() == MediaType::Video) {
            st.params.frame_rate = r;
            st.base_rate = None;
        }
    }
    let mut ss = time_opt(fo, "ss")?.unwrap_or(0);
    if let Some(from_end) = time_opt(fo, "sseof")? {
        if from_end > 0 {
            return Err(Error::arg(format!("-sseof value must be negative; aborting ({})", fo.url)));
        }
        // `-sseof -N`: a position counted from the end of the file
        match demuxer.duration() {
            Some(d) if d > 0 => ss = (d + from_end).max(0),
            _ => log_warn!("Cannot use -sseof, file duration not known"),
        }
    }
    // a duration of nothing is no limit to ffmpeg
    let t = time_opt(fo, "t")?.filter(|t| *t != 0);
    let to = time_opt(fo, "to")?;
    let itsoffset = time_opt(fo, "itsoffset")?.unwrap_or(0);
    let start_us = streams
        .iter()
        .filter(|s| matches!(s.media_type(), MediaType::Video | MediaType::Audio))
        .filter_map(|s| s.start_time.map(|v| rescale(v, s.time_base, Rational::MICROS)))
        .min();
    let streams_start = start_us;
    let start_us = start_us.unwrap_or(0);
    // `-seek_timestamp 1`: `-ss` is a timestamp of the file, not a time from its start on
    let mut origin_us = start_us + ss;
    let asked_ss = ss;
    if fo.get("seek_timestamp").is_some_and(|v| v.trim() != "0") {
        origin_us = ss;
        ss = (ss - start_us).max(0);
    }
    let mut seeking = false;
    let mut seek_failed = false;
    // (`-ss 0` is a seek as well: in MP4 the samples before the position, as the first packet of AAC, are passed over)
    let to_start = ss == 0 && fo.get("ss").is_some() && matches!(format.name, "mp4" | "mov");
    if ss > 0 || to_start {
        seeking = fo.get("accurate_seek") != Some("0");
        // formats that seek by decode time: pictures shown at the position are decoded earlier
        let lead = if !crate::timing::seeks_by_pts(format.name)
            && streams.iter().any(|s| s.media_type() == MediaType::Video && crate::timing::reorder_depth(&s.params) > 0)
        {
            crate::timing::SEEK_LEAD_US
        } else {
            0
        };
        let any = fo.get("seek2any").is_some_and(|v| v.trim() != "0");
        let at = start_us + ss - lead;
        if let Err(e) = if any { demuxer.seek_any(at) } else { demuxer.seek(at) } {
            log_verbose!("{}: seek not available ({e}); reading from the start", fo.url);
            seek_failed = true;
        }
    }
    let end_us = match (t, to) {
        (Some(t), _) => Some(t),
        (None, Some(to)) if to <= asked_ss => {
            return Err(Error::arg(format!("-to value smaller than -ss; aborting ({})", fo.url)));
        }
        (None, Some(to)) => Some(to - asked_ss),
        _ => None,
    };
    let isync = match fo.get("isync") {
        Some(v) => {
            v.trim().parse::<i64>().map_err(|_| Error::arg(format!("Expected number for isync but found: {v}")))?
        }
        None => -1,
    };
    let loops = fo.get("stream_loop").and_then(|v| v.parse::<i64>().ok()).unwrap_or(0);
    Ok(InputFile {
        index,
        url: fo.url.clone(),
        format,
        grids: demuxer.tile_grids().to_vec(),
        demuxer,
        streams,
        opts: fo.clone(),
        // `-copyts`: timestamps stay what they are in the file; only `-itsoffset` moves them.
        ts_offset_us: if copyts { itsoffset - if from_zero { start_us } else { 0 } } else { itsoffset - origin_us },
        ss_us: ss,
        end_us,
        isync,
        origin_us,
        has_start: streams_start.is_some(),
        cut_us: if copyts && ss > 0 { ss + if from_zero { 0 } else { start_us } } else { 0 },
        seeking,
        loops,
        readrate: match fo.get("readrate").and_then(|v| v.parse::<f64>().ok()) {
            Some(r) if r > 0.0 => r,
            _ if fo.flag("re") => 1.0,
            _ => 0.0,
        },
        readrate_burst: fo.get("readrate_initial_burst").and_then(|v| v.parse::<f64>().ok()).unwrap_or(0.5),
        readrate_catchup: fo.get("readrate_catchup").and_then(|v| v.parse::<f64>().ok()),
        ts_scale: fo.get("itsscale").and_then(|v| v.parse::<f64>().ok()).filter(|v| *v > 0.0).unwrap_or(1.0),
        key_only: fo.get("skip_frame") == Some("nokey"),
        force_rate,
        soft_seek: seek_failed,
        relative_end: ss > 0 && !seeking && !copyts,
        start_us: if copyts && !from_zero { 0 } else { start_us },
        copy_from_us: if copyts { ss + if from_zero { 0 } else { start_us } } else { 0 },
    })
}

// ---------------------------------------------------------------------------------------------
// Planning
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
enum Source {
    Stream {
        file: usize,
        stream: usize,
    },
    Graph {
        graph: usize,
        pad: usize,
    },
    /// `-attach`: one of `OutputPlan::attachments`.
    File(usize),
}

/// Whether nothing is known about a stream, not even its kind: a stream type of MPEG-TS that
/// no codec belongs to.
pub fn untyped(format: &str, st: &Stream) -> bool {
    format == "mpegts" && st.media_type() == MediaType::Data && st.params.codec_id == CodecId::Unknown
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
    /// The files named by `-attach`: name and contents.
    attachments: Vec<(String, Vec<u8>)>,
    ss_us: i64,
    end_us: Option<i64>,
}

struct GraphPlan {
    graph: Graph,
    /// From `-filter_complex` (as opposed to the chain of one output stream).
    complex: bool,
    /// Puts the tiles of a picture together: filters may follow, as behind one stream.
    tiles: bool,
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
    Ok((0..inp.streams.len())
        .filter(|&i| !inp.ignores(inp.streams[i].media_type()) && spec_matches(rest, ident_of(&inp.streams, i)))
        .map(|i| (file, i))
        .collect())
}

/// The stream an input label of a filter graph names. A label that names no stream but a
/// file, or nothing at all (`[foo]`), stands for any stream of that file, or the first.
fn resolve_label(inputs: &[InputFile], label: &str) -> Result<Vec<(usize, usize)>> {
    let digits = label.bytes().take_while(u8::is_ascii_digit).count();
    let file = if digits == 0 { "0" } else { &label[..digits] };
    let rest = label[digits..].trim_start_matches(':');
    let known = rest.split(':').next().is_some_and(|k| {
        k.parse::<usize>().is_ok() || matches!(k, "" | "v" | "V" | "a" | "s" | "d" | "t" | "m" | "p" | "i" | "u" | "#")
    });
    resolve_stream_spec(inputs, &if known { format!("{file}:{rest}") } else { file.to_string() })
}

/// `-map 0:m:language:fra` and `-map 0:a:m:language:fra`: streams of a file selected by a
/// tag (and optionally a type before it). `None` when the specifier is not of this form.
fn map_by_metadata(inputs: &[InputFile], spec: &str) -> Option<Vec<(usize, usize)>> {
    let (file_s, rest) = spec.split_once(':')?;
    let file: usize = file_s.parse().ok()?;
    let inp = inputs.get(file)?;
    let (kind, rest) = match rest.split_once(':') {
        Some((k, r)) if matches!(k, "v" | "V" | "a" | "s" | "d" | "t") && r.starts_with("m:") => (k, r),
        _ => ("", rest),
    };
    let rest = rest.strip_prefix("m:")?;
    let (key, value) = match rest.split_once(':') {
        Some((k, v)) => (k, Some(v)),
        None => (rest, None),
    };
    Some(
        (0..inp.streams.len())
            .filter(|&i| {
                let st = &inp.streams[i];
                (kind.is_empty() || spec_matches(kind, ident_of(&inp.streams, i)))
                    && match (st.metadata.get(key), value) {
                        (Some(have), Some(want)) => have == want,
                        (Some(_), None) => true,
                        (None, _) => false,
                    }
            })
            .map(|i| (file, i))
            .collect(),
    )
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

/// Does this video encoder take longer for a picture than decoding it does (an ordinary stream,
/// not one with a very high bit rate)? Those not known to are taken for fast ones.
fn holds_back(encoder: &str, preset: Option<&str>) -> bool {
    match encoder {
        "h264_videotoolbox" | "hevc_videotoolbox" => true,
        "libx264" | "libx265" | "libfffh264" | "libfffh265" => {
            !matches!(preset, Some("ultrafast" | "superfast" | "0" | "1"))
        }
        "libsvtav1" => preset.is_none_or(|p| p.parse::<u32>().is_ok_and(|p| p <= 10)),
        _ => false,
    }
}

fn is_text_sub(id: CodecId) -> bool {
    matches!(id, CodecId::Subrip | CodecId::Ass | CodecId::WebVtt | CodecId::MovText | CodecId::Text)
}

struct Plan {
    outputs: Vec<OutputPlan>,
    graphs: Vec<GraphPlan>,
}

/// Where planning was when it failed, and the lines ffmpeg prints for that failure.
#[derive(Default)]
struct PlanNote {
    /// The output file being planned.
    out: Option<usize>,
    /// The error is about the value of an option (`-map`, `-ss`): ffmpeg says "Error
    /// parsing options for output file".
    parsing: bool,
    lines: Vec<String>,
    /// Replaces the closing lines (errors in `-filter_complex`, which belong to no file).
    tail: Option<String>,
    /// The exit status, where it is not the one of the error's category.
    code: Option<u8>,
}

/// What ffmpeg's muxers say to a codec they cannot store, and its exit status.
fn cannot_store(format: &str, codec: CodecId, media: MediaType, index: usize) -> (Vec<String>, u8) {
    use crate::fail::ctx;
    let (line, why, code) = match format {
        "webm" => (
            String::from(
                "Only VP8 or VP9 or AV1 video and Vorbis or Opus audio and WebVTT subtitles are supported for WebM.",
            ),
            "Invalid argument",
            234,
        ),
        "mp3" | "flac" => {
            let name = format.to_ascii_uppercase();
            (format!("Invalid audio stream. Exactly one {name} audio stream is required."), "Invalid argument", 234)
        }
        "ogg" | "oga" | "ogv" | "opus" | "spx" => {
            (format!("Unsupported codec id in stream {index}"), "Invalid argument", 234)
        }
        "webvtt" | "ass" | "srt" if media == MediaType::Subtitle => {
            let line = match format {
                "srt" => format!("Unsupported subtitles codec: {codec}"),
                f => format!("{f} muxer supports only codec {f} for type subtitle"),
            };
            (line, "Invalid argument", 234)
        }
        "webvtt" | "ass" | "srt" | "wav" if media != MediaType::Audio || format != "wav" => {
            (format!("{format} muxer does not support any stream of type {}", media.name()), "Invalid argument", 234)
        }
        "flv" => {
            let kind = if media == MediaType::Audio { "Audio" } else { "Video" };
            (format!("{kind} codec {codec} not compatible with flv"), "Function not implemented", 178)
        }
        "mov" | "ipod" if codec == CodecId::BinData => (
            String::from("Tag text incompatible with output codec id '98314' ([0][0][0][0])"),
            "Invalid data found when processing input",
            183,
        ),
        "wav" => (format!("Codec {codec} not supported in WAVE format"), "Function not implemented", 178),
        "avi" => (String::new(), "Operation not permitted", 255),
        "asf" | "asf_stream" if media == MediaType::Audio => (String::new(), "Operation not permitted", 255),
        "asf" | "asf_stream" => (String::new(), "Invalid argument", 234),
        "gif" => (String::from("gif muxer supports only codec gif for type video"), "Invalid argument", 234),
        "adts" => (String::from("adts muxer supports only codec aac for type audio"), "Invalid argument", 234),
        "h264" | "hevc" | "ac3" | "eac3" => {
            (format!("{format} muxer does not support any stream of type {}", media.name()), "Invalid argument", 234)
        }
        _ => (
            format!(
                "Could not find tag for codec {codec} in stream #{index}, codec not currently supported in container"
            ),
            "Invalid argument",
            234,
        ),
    };
    let mut lines = Vec::new();
    if !line.is_empty() {
        lines.push(format!("{} {line}", ctx(format)));
    }
    lines.push(format!(
        "{} Could not write header (incorrect codec parameters ?): {why}",
        ctx(&format!("out#0/{format}"))
    ));
    (lines, code)
}

impl PlanNote {
    fn failure(self, cl: &CommandLine, e: &Error) -> crate::fail::Failure {
        use crate::fail::{describe, detail, Failure};
        let (what, code) = describe(e);
        let code = self.code.unwrap_or(code);
        let mut lines = self.lines;
        let msg = detail(e).unwrap_or("");
        if lines.is_empty() {
            if let Some(name) = msg.strip_prefix("no such filter: ") {
                lines.push(format!("{} No such filter: {name}", crate::fail::ctx("AVFilterGraph")));
            } else if !msg.is_empty() {
                lines.push(msg.to_string());
            }
        }
        if let Some(tail) = self.tail {
            lines.push(tail.replace("{what}", &what));
            return Failure { code, text: lines.join("\n") };
        }
        let parsing = self.parsing
            || ["Invalid duration for option", "Expected number for", "Invalid frame size", "Invalid frame rate"]
                .iter()
                .any(|p| msg.starts_with(p));
        match self.out.and_then(|i| cl.outputs.get(i)) {
            Some(fo) => Failure::open_output(&fo.url, e, &lines, parsing),
            None => Failure { code, text: lines.join("\n") },
        }
    }
}

fn build_plan(
    reg: &'static Registry,
    cl: &CommandLine,
    inputs: &[InputFile],
    note: &std::cell::RefCell<PlanNote>,
) -> Result<Plan> {
    use crate::fail::ctx;
    // ---- complex filter graphs ----
    let mut graphs: Vec<GraphPlan> = Vec::new();
    let mut used: Vec<Vec<bool>> = inputs.iter().map(|i| vec![false; i.streams.len()]).collect();
    // (an unlabeled input takes a stream nothing else uses, `-map` included)
    let mut mapped = used.clone();
    for m in cl.outputs.iter().flat_map(|fo| fo.all("map")) {
        let spec = m.value.trim().trim_end_matches('?');
        if spec.starts_with(['-', '[']) {
            continue;
        }
        for (f, s) in resolve_stream_spec(inputs, spec).unwrap_or_default() {
            mapped[f][s] = true;
        }
    }
    for desc in &joined_graphs(cl.globals("filter_complex")) {
        let mut graph = Graph::parse(desc, reg).map_err(|e| {
            note.borrow_mut().tail = Some(String::from("Error : {what}"));
            match (crate::fail::detail(&e), &e) {
                (Some(m), Error::NotFound(_)) if m.contains("[fc#-1 ") => {
                    Error::not_found(m.replace("[fc#-1 ", &format!("[fc#{} ", graphs.len())))
                }
                _ => e,
            }
        })?;
        let fc = graphs.len();
        let unbound = |line: String| {
            let mut n = note.borrow_mut();
            n.lines.push(line);
            n.tail = Some(String::from("Error binding filtergraph inputs/outputs: {what}"));
            Error::arg("")
        };
        let mut ins = Vec::new();
        for gi in &graph.inputs {
            let found = match &gi.label {
                Some(label) if label != "in" => {
                    let cands = resolve_label(inputs, label).map_err(|_| {
                        unbound(format!(
                            "{} Invalid file index {} in filtergraph description {desc}.",
                            ctx(&format!("fc#{fc}")),
                            label.split(':').next().unwrap_or(label)
                        ))
                    })?;
                    let pick = cands
                        .iter()
                        .copied()
                        .filter(|&(f, s)| inputs[f].streams[s].media_type() == gi.media)
                        .find(|&(f, s)| !used[f][s])
                        .or_else(|| {
                            cands.iter().copied().find(|&(f, s)| inputs[f].streams[s].media_type() == gi.media)
                        });
                    pick.ok_or_else(|| {
                        unbound(format!(
                            "{} Stream specifier '{}' in filtergraph description {desc} matches no streams.",
                            ctx(&format!("fc#{fc}")),
                            label.find(':').map_or("", |i| &label[i..])
                        ))
                    })?
                }
                _ => {
                    let mut pick = None;
                    'outer: for (f, inp) in inputs.iter().enumerate() {
                        for (s, st) in inp.streams.iter().enumerate() {
                            if st.media_type() == gi.media && !used[f][s] && !mapped[f][s] && !inp.ignores(gi.media) {
                                pick = Some((f, s));
                                break 'outer;
                            }
                        }
                    }
                    pick.ok_or_else(|| {
                        unbound(format!(
                            "{} Cannot find an unused {} input stream to feed the unlabeled input pad {}.",
                            ctx(&format!("fc#{fc}")),
                            gi.media.name(),
                            gi.pad_name
                        ))
                    })?
                }
            };
            used[found.0][found.1] = true;
            ins.push(found);
        }
        let nout = graph.outputs.len();
        for (i, &(f, s)) in ins.iter().enumerate() {
            if let Some(turn) = shown_filters(&inputs[f], s) {
                graph.extend_input(i, &turn, reg)?;
            }
        }
        graphs.push(GraphPlan {
            graph,
            complex: true,
            tiles: false,
            desc: desc.to_string(),
            inputs: ins,
            outputs: vec![None; nout],
        });
    }

    // ---- outputs ----
    let mut outputs = Vec::new();
    for (oi, fo) in cl.outputs.iter().enumerate() {
        note.borrow_mut().out = Some(oi);
        let no_muxer = |first: String| {
            let mut n = note.borrow_mut();
            n.lines.push(format!("{} {first}", ctx("AVFormatContext")));
            n.lines.push(format!(
                "{} Error initializing the muxer for {}: Invalid argument",
                ctx(&format!("out#{oi}")),
                fo.url
            ));
            Error::arg("")
        };
        if fo.get("f") == Some("fifo") && fo.all("map").is_empty() && fo.get("fifo_format").is_some() {
            // as with `tee`: streams are not picked for it
            let mut n = note.borrow_mut();
            n.lines.push(format!("{} Output file does not contain any stream", ctx(&format!("out#{oi}/fifo"))));
            return Err(Error::arg(""));
        }
        // (what matters about a queue is the format behind it)
        let name = match fo.get("f") {
            Some("fifo") => fo.get("fifo_format").filter(|f| *f != "fifo"),
            f => f,
        };
        let format: &'static FormatDesc = match name {
            Some(name) => reg
                .muxer_by_name(name)
                .ok_or_else(|| no_muxer(format!("Requested output format '{name}' is not known.")))?,
            None => reg.muxer_for_filename(&fo.url).ok_or_else(|| {
                let ext = fo.url.rsplit('.').next().unwrap_or("").to_ascii_lowercase();
                let known = [("amr", "amr_nb"), ("gsm", "gsm")].into_iter().find(|k| k.0 == ext);
                let asked = fo.all("c").into_iter().rfind(|o| o.spec.is_empty() || o.spec.starts_with('a'));
                let asked = asked.map(|o| o.value.trim().to_string());
                let unknown = asked.as_deref().filter(|c| *c != "copy" && reg.encoder_by_name(c).is_none());
                if let (Some(_), Some(codec)) = (known, unknown) {
                    let c = ctx(&format!("aost#{oi}:0"));
                    let mut n = note.borrow_mut();
                    n.lines.push(format!("{c} Unknown encoder '{codec}'"));
                    n.lines.push(format!("{c} Error selecting an encoder"));
                    return Error::not_found("encoder");
                }
                if let (Some((format, codec)), None) = (known, asked) {
                    // a format ffmpeg can write, but not without an external encoder
                    let c = ctx(&format!("aost#{oi}:0"));
                    let mut n = note.borrow_mut();
                    n.lines.push(format!(
                        "{c} Automatic encoder selection failed Default encoder for format {format} (codec {codec}) is \
                         probably disabled. Please choose an encoder manually."
                    ));
                    n.lines.push(format!("{c} Error selecting an encoder"));
                    return Error::not_found("encoder");
                }
                no_muxer(format!(
                    "Unable to choose an output format for '{}'; use a standard extension for the filename or \
                     specify the format manually.",
                    fo.url
                ))
            })?,
        };
        let octx = ctx(&format!("out#{oi}/{}", format.name));
        for o in fo.all("frames") {
            if o.value.trim().parse::<f64>().is_err() {
                let mut n = note.borrow_mut();
                let spec = if o.spec.is_empty() { String::new() } else { format!(":{}", o.spec) };
                n.lines.push(format!("Expected number for frames{spec} but found: {}", o.value));
                n.parsing = true;
                return Err(Error::arg(""));
            }
        }
        let say = |line: String, parsing: bool| {
            let mut n = note.borrow_mut();
            n.lines.push(line);
            n.parsing = parsing;
        };
        let disabled = |m: MediaType| match m {
            MediaType::Video => fo.flag("vn"),
            MediaType::Audio => fo.flag("an"),
            MediaType::Subtitle => fo.flag("sn"),
            MediaType::Data | MediaType::Attachment => fo.flag("dn"),
        };
        if let Some((line, parsing)) = bad_specifier(fo, &octx) {
            say(line, parsing);
            return Err(Error::arg(""));
        }
        // (source, media, explicit)
        let mut picks: Vec<(Source, MediaType, bool)> = Vec::new();
        let maps = fo.all("map");
        // unlabeled outputs of the complex graphs go to the first output file, whatever is
        // mapped or switched off there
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
                        say(
                            format!(
                                "{octx} Output with label '{label}' does not exist in any defined filter graph, or \
                                 was already used elsewhere."
                            ),
                            false,
                        );
                        return Err(Error::arg(""));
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
                let bad_map = |first: String| {
                    say(first, true);
                    say(format!("Failed to set value '{}' for option 'map': Invalid argument", m.value), true);
                    Error::arg("")
                };
                let sel = match map_by_metadata(inputs, v) {
                    Some(sel) => sel,
                    None => resolve_stream_spec(inputs, v).map_err(|_| {
                        let file = v.split(':').next().unwrap_or(v);
                        bad_map(if file.parse::<usize>().is_ok() {
                            format!("Invalid input file index: {file}.")
                        } else {
                            format!("Invalid stream specifier: {v}.")
                        })
                    })?,
                };
                if negative {
                    picks.retain(|(src, _, _)| !matches!(src, Source::Stream { file, stream } if sel.contains(&(*file, *stream))));
                    continue;
                }
                if sel.is_empty() && !optional {
                    return Err(bad_map(String::from(
                        // (what follows the stream specifier would be named here: nothing)
                        "Stream map '' matches no streams.\nTo ignore this, add a trailing '?' to the map.",
                    )));
                }
                for (f, s) in sel {
                    let st = &inputs[f].streams[s];
                    if untyped(inputs[f].format.name, st) && !cl.global_flag("copy_unknown") {
                        if cl.global_flag("ignore_unknown") {
                            continue;
                        }
                        say(
                            format!(
                                "{octx} Cannot map stream #{f}:{s} - unsupported type.\n{octx} If you want unsupported \
                                 types ignored instead of failing, please use the -ignore_unknown option\nIf you want \
                                 them copied, please use -copy_unknown"
                            ),
                            false,
                        );
                        return Err(Error::arg(""));
                    }
                    picks.push((Source::Stream { file: f, stream: s }, st.media_type(), true));
                }
            }
        } else {
            for media in [MediaType::Video, MediaType::Audio, MediaType::Subtitle] {
                if covered.contains(&media) {
                    continue;
                }
                // ffmpeg only picks a kind of stream the container has a default codec for
                // (`ffmpeg -i film.mp4 sound.wav` takes the audio and nothing else).
                // Audio files have room for a cover and for no other picture.
                let covers = media == MediaType::Video && matches!(format.name, "mp3" | "flac");
                let storable = covers
                    || match media {
                        MediaType::Video => format.default_video != CodecId::Unknown,
                        MediaType::Audio => format.default_audio != CodecId::Unknown,
                        MediaType::Subtitle => {
                            format.default_subtitle != CodecId::Unknown
                                || fo.all("c").iter().any(|o| o.spec == "s" || o.spec.starts_with("s:"))
                        }
                        _ => true,
                    }
                    || format.guess_codec.is_some_and(|g| g(&fo.url, media).is_some());
                if !storable {
                    continue;
                }
                let mut best: Option<((usize, usize), u64)> = None;
                // a picture in tiles counts as a whole, its tiles not at all
                let mut grid: Option<((usize, usize), u64)> = None;
                for (f, inp) in inputs.iter().enumerate() {
                    let grids =
                        if media == MediaType::Video && !covers && !inp.ignores(media) { &inp.grids[..] } else { &[] };
                    for (g, picture) in grids.iter().enumerate() {
                        let sc = (picture.width * picture.height) as u64 + if picture.default { 1 << 40 } else { 0 };
                        if grid.map_or(true, |(_, b)| sc > b) {
                            grid = Some(((f, g), sc));
                        }
                    }
                    for (s, st) in inp.streams.iter().enumerate() {
                        if st.media_type() != media || inp.ignores(media) {
                            continue;
                        }
                        if covers && !st.disposition.attached_pic {
                            continue;
                        }
                        if inp.grids.iter().any(|g| g.tiles.iter().any(|t| t.0 == s)) {
                            continue;
                        }
                        let sc = stream_score(st);
                        if best.is_none_or(|(_, b)| sc > b) {
                            best = Some(((f, s), sc));
                        }
                    }
                }
                if let Some(((f, g), _)) = grid.filter(|g| best.map_or(true, |b| g.1 > b.1)) {
                    if !disabled(media) {
                        graphs.push(tile_graph(reg, &inputs[f], g)?);
                        picks.push((Source::Graph { graph: graphs.len() - 1, pad: 0 }, media, false));
                    }
                } else if let Some(((f, s), _)) = best {
                    picks.push((Source::Stream { file: f, stream: s }, media, false));
                }
            }
        }

        let no_encoder = |id: StreamIdent| {
            let c = ctx(&format!("{}ost#{oi}:{}", id.media.letter(), id.index));
            say(
                format!(
                    "{c} Automatic encoder selection failed Default encoder for format {} (codec none) is probably \
                     disabled. Please choose an encoder manually.",
                    format.name
                ),
                false,
            );
            say(format!("{c} Error selecting an encoder"), false);
            Error::not_found("encoder")
        };
        let mut streams: Vec<OutStreamPlan> = Vec::new();
        for (source, media, explicit) in picks {
            if disabled(media) && matches!(source, Source::Stream { .. }) {
                continue;
            }
            let ident = StreamIdent {
                media,
                index: streams.len(),
                type_index: streams.iter().filter(|s| s.media == media).count(),
            };
            let src_codec = match source {
                Source::Stream { file, stream } => Some(inputs[file].streams[stream].params.codec_id),
                _ => None,
            };
            let requested = fo.get_for("c", ident);
            let default_id = || -> CodecId {
                if let Some(g) = format.guess_codec {
                    if let Some(id) = g(&fo.url, media) {
                        return id;
                    }
                }
                match media {
                    MediaType::Video if matches!(format.name, "mp3" | "flac") => CodecId::Png,
                    MediaType::Video => format.default_video,
                    MediaType::Audio => format.default_audio,
                    MediaType::Subtitle => format.default_subtitle,
                    _ => CodecId::Unknown,
                }
            };
            let plan = match (media, requested) {
                (_, Some("copy")) => {
                    let id = src_codec.ok_or_else(|| {
                        say(
                            format!(
                                "{} Streamcopy requested for output stream fed from a complex filtergraph. Filtering \
                                 and streamcopy cannot be used together.",
                                ctx(&format!("{}ost#{oi}:{}", media.letter(), ident.index))
                            ),
                            false,
                        );
                        Error::arg("")
                    })?;
                    Some(OutStreamPlan { source, media, ident, encoder: None, codec_id: id, sub_from: None })
                }
                // `-c:v smart`: a copy in which the pictures at the cut points are coded anew
                (MediaType::Video, Some("smart")) => {
                    let codec = src_codec.filter(|c| crate::smart::cuts(*c));
                    let Some(codec) = codec.filter(|_| matches!(source, Source::Stream { .. })) else {
                        let c = ctx(&format!("vost#{oi}:{}", ident.index));
                        let what = match src_codec {
                            Some(id) => format!("this stream is {}", id.name()),
                            None => String::from("this one comes out of a filter graph"),
                        };
                        say(
                            format!(
                                "{c} -c:v smart copies an H.264 or H.265 stream and codes only the pictures at the \
                                 cut points anew; {what}. Use an encoder or -c:v copy."
                            ),
                            false,
                        );
                        return Err(Error::arg(""));
                    };
                    Some(OutStreamPlan { source, media, ident, encoder: None, codec_id: codec, sub_from: None })
                }
                (MediaType::Video | MediaType::Audio, Some(name)) => {
                    let enc = reg.encoder_by_name(name).filter(|e| e.media_type() == media).ok_or_else(|| {
                        let c = ctx(&format!("{}ost#{oi}:{}", media.letter(), ident.index));
                        say(format!("{c} Unknown encoder '{name}'"), false);
                        say(format!("{c} Error selecting an encoder"), false);
                        Error::not_found("encoder")
                    })?;
                    // A different encoder answering to the name of x264, x265 or libvpx gives other output
                    // and takes other options: never silently.
                    if matches!(name, "libx264" | "libx264rgb" | "libx265" | "libvpx-vp9") && enc.name != name {
                        log_warn!(
                            "Encoder '{name}' is not in this build: encoding {} with '{}' instead.",
                            enc.id.name(),
                            enc.name
                        );
                    }
                    Some(OutStreamPlan { source, media, ident, encoder: Some(enc), codec_id: enc.id, sub_from: None })
                }
                // The MP4 family takes covers as JPEG or PNG only. (ffmpeg encodes them as
                // H.264 and then refuses the file.)
                (MediaType::Video, None)
                    if matches!(format.name, "mp4" | "mov" | "ipod")
                        && matches!(source, Source::Stream { file, stream }
                            if inputs[file].streams[stream].disposition.attached_pic)
                        && matches!(src_codec, Some(CodecId::Png | CodecId::Mjpeg | CodecId::Bmp)) =>
                {
                    let codec_id = src_codec.unwrap_or(CodecId::Png);
                    Some(OutStreamPlan { source, media, ident, encoder: None, codec_id, sub_from: None })
                }
                (MediaType::Video | MediaType::Audio, None) => {
                    let id = default_id();
                    if id == CodecId::Unknown {
                        if explicit {
                            return Err(no_encoder(ident));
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
                            return Err(no_encoder(ident));
                        }
                        None
                    } else if target == src {
                        // decoded and written anew, as every stream without `-c copy`
                        let sub_from = Some(src).filter(|s| is_text_sub(*s) && cfg!(feature = "formats"));
                        Some(OutStreamPlan { source, media, ident, encoder: None, codec_id: src, sub_from })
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
            {
                let name = match plan.encoder.map_or("copy", |e| e.name) {
                    "rawvideo" if format.name == "null" => "wrapped_avframe",
                    n => n,
                };
                let c = ctx(&format!("{}ost#{oi}:{}/{name}", media.letter(), ident.index));
                if let Some(line) = bad_stream_option(fo, ident, plan.encoder.is_none(), &c) {
                    say(line, false);
                    return Err(Error::arg(""));
                }
                // the second pass of an encoder of our own needs what the first one wrote
                let pass = fo.get_for("pass", ident).and_then(|p| p.parse::<i64>().ok()).unwrap_or(0);
                if pass & 2 != 0 && matches!(name, "mpeg1video" | "mpeg2video") {
                    let prefix = fo.get_for("passlogfile", ident).unwrap_or("ffmpeg2pass");
                    let file = format!("{prefix}-{}.log", streams.len());
                    if std::fs::File::open(&file).is_err() {
                        say(format!("Error opening file {file}."), false);
                        say(format!("{c} Error reading log file '{file}' for pass-2 encoding"), false);
                        return Err(Error::Io(std::io::Error::other("Input/output error")));
                    }
                }
                if pass & 3 == 1 && matches!(name, "mpeg1video" | "mpeg2video") {
                    let prefix = fo.get_for("passlogfile", ident).unwrap_or("ffmpeg2pass");
                    let file = format!("{prefix}-{}.log", streams.len());
                    if let Err(e) = std::fs::File::create(&file) {
                        if !fffmpeg_core::flog::enabled(fffmpeg_core::flog::ERROR) {
                            return Err(Error::Io(e));
                        }
                        // the exit status is another one once ffmpeg has written this line
                        let why = crate::fail::describe(&Error::Io(e)).0;
                        say(format!("{c} Cannot write log file '{file}' for pass-1 encoding: {why}"), false);
                        return Err(Error::arg("Inappropriate ioctl for device"));
                    }
                }
            }
            // ffmpeg copies text subtitles as they are, and MP4 has no place for SubRip
            let foreign_text = requested == Some("copy")
                && matches!(format.name, "mp4" | "mov" | "ipod" | "3gp" | "3g2")
                && (matches!(plan.codec_id, CodecId::Subrip | CodecId::Text)
                    || plan.codec_id == CodecId::BinData && format.name != "mp4")
                || requested == Some("copy")
                    && media == MediaType::Subtitle
                    && match format.name {
                        "webvtt" => plan.codec_id != CodecId::WebVtt,
                        "ass" => plan.codec_id != CodecId::Ass,
                        "srt" => !matches!(plan.codec_id, CodecId::Subrip | CodecId::Text),
                        _ => false,
                    };
            if foreign_text || !format.supports_codec(plan.codec_id) {
                if explicit || requested.is_some() {
                    let (mut lines, code) = cannot_store(format.name, plan.codec_id, media, streams.len());
                    let mut n = note.borrow_mut();
                    n.tail = lines.pop().map(|l| l.replace("out#0/", &format!("out#{oi}/")));
                    n.lines.extend(lines);
                    n.code = Some(code);
                    return Err(Error::arg(format!(
                        "the '{}' format cannot store '{}' streams",
                        format.name, plan.codec_id
                    )));
                }
                continue;
            }
            if let Source::Graph { graph, pad } = plan.source {
                if graphs[graph].outputs[pad].is_some() {
                    let label = graphs[graph].graph.outputs[pad].label.as_deref().unwrap_or("");
                    return Err(Error::arg(format!(
                        "{octx} Output with label '{label}' does not exist in any defined filter graph, or was \
                         already used elsewhere."
                    )));
                }
                graphs[graph].outputs[pad] = Some((oi, streams.len()));
            }
            if let (MediaType::Video, true, Some(m)) =
                (plan.media, plan.encoder.is_some(), fo.get_for("fps_mode", plan.ident))
            {
                if crate::vsync::Mode::parse(m).is_err() {
                    say(format!("Invalid value {m} specified for fps_mode of #{oi}:{}.", streams.len()), false);
                    return Err(Error::arg(""));
                }
            }
            if let Some(spec) = fo.get_for("bsf", plan.ident) {
                if let Err(refused) = crate::bsf::Chain::parse(spec, plan.codec_id, shows_packets(format.name)) {
                    let own = format!("{}ost#{oi}:{}", media.letter(), ident.index);
                    let own = format!("{own}/{}", plan.encoder.map_or("copy", |e| e.name));
                    for (c, line) in refused.lines {
                        say(format!("{} {line}", ctx(c.as_deref().unwrap_or(&own))), false);
                    }
                    return Err(refused.error);
                }
            }
            streams.push(plan);
        }
        let mut attachments = Vec::new();
        for a in fo.all("attach") {
            let path = a.value.strip_prefix("file:").unwrap_or(&a.value);
            let data = std::fs::read(path).map_err(|e| {
                say(format!("{octx} Could not open attachment file {}.", a.value), false);
                Error::Io(e)
            })?;
            let name = a.value.rsplit(['/', ':']).next().unwrap_or(&a.value).to_string();
            let type_index = streams.iter().filter(|s: &&OutStreamPlan| s.media == MediaType::Attachment).count();
            attachments.push((name, data));
            streams.push(OutStreamPlan {
                source: Source::File(attachments.len() - 1),
                media: MediaType::Attachment,
                ident: StreamIdent { index: streams.len(), media: MediaType::Attachment, type_index },
                encoder: None,
                codec_id: CodecId::Unknown,
                sub_from: None,
            });
        }
        if streams.is_empty() && format.name != "ffmetadata" {
            say(format!("{octx} Output file does not contain any stream"), false);
            return Err(Error::arg(""));
        }
        let ss_us = time_opt(fo, "ss")?.unwrap_or(0);
        let end_us = match (time_opt(fo, "t")?, time_opt(fo, "to")?) {
            (Some(t), _) => Some(t),
            (None, Some(to)) => Some((to - ss_us).max(0)),
            _ => None,
        };
        outputs.push(OutputPlan {
            index: oi,
            url: fo.url.clone(),
            format,
            fo: fo.clone(),
            streams,
            attachments,
            ss_us,
            end_us,
        });
    }

    note.borrow_mut().out = None;
    for (fc, gp) in graphs.iter().enumerate() {
        if let Some(p) = gp.outputs.iter().position(|o| o.is_none()) {
            let o = &gp.graph.outputs[p];
            let mut n = note.borrow_mut();
            n.lines.push(format!(
                "{} Filter '{}' has output {} ({}) unconnected",
                ctx(&format!("fc#{fc}")),
                o.from.0,
                o.from.1,
                o.label.as_deref().unwrap_or("unlabeled")
            ));
            n.tail = Some(String::from("Error binding filtergraph inputs/outputs: {what}"));
            return Err(Error::arg(""));
        }
    }

    // ---- simple graphs for transcoded streams ----
    for out in outputs.iter_mut() {
        for (si, st) in out.streams.iter_mut().enumerate() {
            if let Source::Graph { graph, pad } = st.source {
                // Options that filter apply behind a `-filter_complex` as well.
                note.borrow_mut().out = Some(out.index);
                let own = out.fo.get_for("filter", st.ident).filter(|f| !f.trim().is_empty() && !graphs[graph].tiles);
                if let Some(f) = own {
                    return Err(Error::arg(format!(
                        "{} Filtergraph '{f}' was specified for a stream fed from a complex filtergraph. Simple and \
                         complex filtering cannot be used together for the same stream.",
                        ctx(&format!(
                            "{}ost#{}:{si}/{}",
                            st.media.letter(),
                            out.index,
                            st.encoder.map_or("copy", |e| e.name)
                        ))
                    )));
                }
                let desc = simple_filter_desc(reg, &out.fo, st.ident, None)?;
                if desc != "null" && desc != "anull" {
                    graphs[graph].graph.extend_output(pad, &desc, reg)?;
                }
                continue;
            }
            let Source::Stream { file, stream } = st.source else { continue };
            if st.encoder.is_none() {
                continue;
            }
            note.borrow_mut().out = Some(out.index);
            let mut desc = simple_filter_desc(reg, &out.fo, st.ident, None)?;
            // ffmpeg turns pictures upright before anything else when the stream carries a
            // rotation (phones), unless `-noautorotate` is given for the input.
            if let Some(turn) = shown_filters(&inputs[file], stream) {
                desc = if desc == "null" { turn } else { format!("{turn},{desc}") };
            }
            let graph = Graph::parse(&desc, reg)?;
            let c = ctx(&format!("{}f#{}:{}", st.media.letter(), out.index, st.ident.index));
            if graph.inputs.len() != 1 || graph.outputs.len() != 1 {
                return Err(Error::arg(format!(
                    "{c} Simple filtergraph '{desc}' was expected to have exactly 1 input and 1 output. However, it \
                     had {} input(s) and {} output(s). Please adjust, or use a complex filtergraph (-filter_complex) \
                     instead.",
                    graph.inputs.len(),
                    graph.outputs.len()
                )));
            }
            for (end, what) in [(graph.outputs[0].media, "output"), (graph.inputs[0].media, "input")] {
                if end != st.media {
                    return Err(Error::arg(format!(
                        "{c} Filtergraph has a {} {what}, cannot connect it to {} {what} stream",
                        end.name(),
                        st.media.name()
                    )));
                }
            }
            graphs.push(GraphPlan {
                graph,
                complex: false,
                tiles: false,
                desc,
                inputs: vec![(file, stream)],
                outputs: vec![Some((out.index, si))],
            });
            st.source = Source::Graph { graph: graphs.len() - 1, pad: 0 };
        }
    }
    Ok(Plan { outputs, graphs })
}

/// The value of `-aspect`: `4:3`, or a number that stands for a ratio of small numbers
/// (up to 255, as in ffmpeg: `1.333` is 4:3).
fn aspect_ratio(a: &str) -> Result<Rational> {
    Rational::parse(&a.replace(':', "/"))
        .filter(|r| r.is_valid() && r.num > 0)
        .map(|r| if r.num.max(r.den) > 255 { Rational::from_f64(r.as_f64(), 255) } else { r })
        .ok_or_else(|| Error::arg(format!("Invalid aspect ratio: {a}")))
}

/// What is wrong with the options of an output stream, in ffmpeg's words.
fn bad_stream_option(fo: &FileOpts, id: StreamIdent, copy: bool, c: &str) -> Option<String> {
    // (`-c:v smart` takes filters that are on for a part of the time)
    let smart = id.media == MediaType::Video && fo.get_for("c", id) == Some("smart");
    if copy && !smart && matches!(id.media, MediaType::Video | MediaType::Audio) {
        let f = fo.get_for("filter", id).filter(|f| !f.trim().is_empty())?;
        return Some(format!(
            "{c} Filtergraph '{f}' was specified, but codec copy was selected. Filtering and streamcopy cannot be \
             used together."
        ));
    }
    if id.media != MediaType::Video {
        return None;
    }
    if let Some(r) = fo.get_for("r", id).filter(|r| !Rational::parse(r).is_some_and(|r| r.is_valid())) {
        return Some(format!("{c} Invalid framerate value: {r}"));
    }
    if let Some(s) = fo.get_for("s", id).filter(|s| fffmpeg_raw::rawvideo::parse_size(s).is_none()) {
        return Some(format!("{c} Invalid frame size: {s}."));
    }
    let fmt = fo.get_for("pix_fmt", id).filter(|f| PixelFormat::parse(big_endian(f)).is_none())?;
    Some(format!("{c} Unknown pixel format requested: {fmt}."))
}

/// The `-filter_complex` graphs. Those that feed each other (an output label of one is an
/// input label of another) become one graph.
fn joined_graphs(descs: Vec<&str>) -> Vec<String> {
    let labels = |d: &str| {
        let (mut ins, mut outs) = (Vec::new(), Vec::new());
        for f in crate::graph::parse_graph(d).unwrap_or_default().into_iter().flatten() {
            ins.extend(f.in_labels);
            outs.extend(f.out_labels);
        }
        (ins, outs)
    };
    let mut list: Vec<(String, Vec<String>, Vec<String>)> = Vec::new();
    for d in descs {
        let (mut ins, mut outs) = labels(d);
        let mut text = d.to_string();
        while let Some(i) = list.iter().position(|(_, i, o)| {
            let meets = |a: &[String], b: &[String]| a.iter().any(|l| b.contains(l));
            meets(i, &outs) || meets(o, &ins)
        }) {
            let (t, i, o) = list.remove(i);
            text = format!("{};{text}", t.trim_end().trim_end_matches(';'));
            ins.extend(i);
            outs.extend(o);
        }
        list.push((text, ins, outs));
    }
    list.into_iter().map(|(t, ..)| t).collect()
}

/// Say that a packet could not be decoded, in the words scripts look for that check files
/// with `ffmpeg -v error -i file -f null -`. `label` is `aist#0:1/aac`.
fn report_damage(label: &str, e: &Error, count: u64) {
    if count > 50 {
        return;
    }
    let codec = label.split_once('/').map_or("", |(_, c)| c);
    let msg = crate::fail::detail(e).unwrap_or("damaged data");
    log_error!("{} {msg}", crate::fail::ctx(codec));
    log_error!(
        "{} {} Error submitting packet to decoder: Invalid data found when processing input",
        crate::fail::ctx(label),
        crate::fail::ctx(&format!("dec:{codec}"))
    );
    if count == 50 {
        log_error!("(further decoding errors are not shown)");
    }
}

/// The first option whose stream specifier makes no sense: what ffmpeg says about it, and
/// whether that happens while it reads the options of the file. Specifiers that make sense
/// but are not supported get a warning.
fn bad_specifier(fo: &FileOpts, c: &str) -> Option<(String, bool)> {
    let mut late = None;
    for o in &fo.opts {
        let mut spec = o.spec.as_str();
        let own = matches!(
            o.name.as_str(),
            "c" | "frames"
                | "disposition"
                | "r"
                | "s"
                | "aspect"
                | "pix_fmt"
                | "filter"
                | "filter_script"
                | "q"
                | "tag"
                | "bsf"
                | "fps_mode"
                | "force_key_frames"
                | "ar"
                | "ac"
                | "sample_fmt"
                | "pass"
                | "channel_layout"
        );
        if o.name == "metadata" {
            match spec.split_once(':').unwrap_or((spec, "")) {
                ("s", rest) => spec = rest,
                ("" | "g" | "c" | "p", _) => continue,
                (kind, _) => {
                    late.get_or_insert((format!("{c} Invalid metadata type {kind}."), false));
                    continue;
                }
            }
        } else if matches!(o.name.as_str(), "map_metadata" | "map_channel" | "map" | "map_chapters") {
            continue;
        }
        if let Some(rest) = crate::cli::spec_garbage(spec) {
            let line = format!("Trailing garbage at the end of a stream specifier: {rest}");
            if own {
                return Some((line, true));
            }
            late.get_or_insert((line, false));
        } else if crate::cli::spec_unsupported(spec) {
            log_warn!("-{}:{}: this stream specifier is not supported here; the option is ignored.", o.name, o.spec);
        }
    }
    late
}

/// An output that browsers watch.
fn to_browsers(o: &OutputPlan) -> bool {
    o.format.name == "whip" || o.format.name == "tee" && o.url.contains("f=whip")
}

/// An output whose viewers can ask for key pictures.
fn takes_requests(o: &OutputPlan) -> bool {
    let serves = || {
        let flags = o.fo.get("rtsp_flags").is_some_and(|f| f.contains("listen"));
        o.format.name == "rtsp" && (flags || o.fo.get("listen_timeout").is_some())
    };
    to_browsers(o) || serves()
}

/// 16-bit samples are in memory in the order of this program whatever they are called; PNG
/// stores them big-endian, which is what its ffmpeg names say.
fn big_endian(name: &str) -> &str {
    match name {
        "gray16be" => "gray16le",
        "rgb48be" => "rgb48le",
        "rgba64be" => "rgba64le",
        n => n,
    }
}

/// The filters that show a stream's pictures the way it says: cropped, then upright.
fn shown_filters(inp: &InputFile, stream: usize) -> Option<String> {
    let st = &inp.streams[stream];
    if st.media_type() != MediaType::Video {
        return None;
    }
    let turn = Orientation::of(&st.metadata);
    picture_filters(inp, st.crop, (st.params.width, st.params.height), &turn)
}

fn picture_filters(inp: &InputFile, crop: [usize; 4], size: (usize, usize), turn: &Orientation) -> Option<String> {
    let [top, bottom, left, right] = crop;
    let crop = (crop != [0; 4] && size.0 > left + right && size.1 > top + bottom)
        .then(|| format!("crop={}:{}:{left}:{top}", size.0 - left - right, size.1 - top - bottom));
    let turn = if inp.opts.get("autorotate") == Some("0") { None } else { autorotate_filters(turn) };
    match (crop, turn) {
        (Some(c), Some(t)) => Some(format!("{c},{t}")),
        (c, t) => c.or(t),
    }
}

/// The graph that makes one picture of its tiles.
fn tile_graph(reg: &Registry, inp: &InputFile, grid: usize) -> Result<GraphPlan> {
    let g = &inp.grids[grid];
    let mut desc = match &g.tiles[..] {
        [_] => String::new(),
        tiles => {
            let layout: Vec<String> = tiles.iter().map(|(_, x, y)| format!("{x}_{y}")).collect();
            format!("xstack=inputs={}:layout={}:fill=black", tiles.len(), layout.join("|"))
        }
    };
    let mut then = |f: String| {
        if !desc.is_empty() {
            desc.push(',');
        }
        desc.push_str(&f);
    };
    if (g.width, g.height) != (g.coded_width, g.coded_height) {
        then(format!("crop={}:{}:0:0", g.width, g.height));
    }
    if let Some(f) = picture_filters(inp, g.crop, (g.width, g.height), &g.orientation) {
        then(f);
    }
    if desc.is_empty() {
        desc.push_str("null");
    }
    Ok(GraphPlan {
        graph: Graph::parse(&desc, reg)?,
        complex: true,
        tiles: true,
        desc,
        inputs: g.tiles.iter().map(|t| (inp.index, t.0)).collect(),
        outputs: vec![None],
    })
}

/// The filters that show a stream's pictures the way it says, when automatic rotation
/// applies to it. As in ffmpeg, angles count in whole degrees, and of a picture that is
/// both mirrored and turned by anything but quarter turns only the angle of its first
/// matrix row is looked at.
fn autorotate_filters(o: &Orientation) -> Option<String> {
    let degrees = crate::probe::display_rotation(&o.matrix()).round() as i64;
    let f = match (o.degrees.round() as i64, o.mirrored) {
        (0 | 360, false) => return None,
        (0 | 360, true) => "hflip",
        (90, false) => "transpose=clock",
        (90, true) => "transpose=cclock_flip",
        (180, false) => "hflip,vflip",
        (180, true) => "vflip",
        (270, false) => "transpose=cclock",
        (270, true) => "transpose=clock_flip",
        _ => return Some(format!("rotate={}*PI/180", -degrees)),
    };
    Some(f.to_string())
}

/// Filters implied by output options (`-vf`, `-s`, `-r`, `-aspect`, `-af`, `-ar`, `-ac`, `-vol`).
fn simple_filter_desc(reg: &Registry, fo: &FileOpts, id: StreamIdent, _hint: Option<&str>) -> Result<String> {
    let mut parts: Vec<String> = Vec::new();
    if let Some(f) = fo.get_for("filter", id) {
        parts.push(f.to_string());
    }
    match id.media {
        MediaType::Video => {
            if let Some(s) = fo.get_for("s", id) {
                let (w, h) = fffmpeg_raw::rawvideo::parse_size(s)
                    .ok_or_else(|| Error::arg(format!("Invalid frame size: {s}.")))?;
                // `-sws_flags` chooses the scaler of `-s`, as it does in ffmpeg
                match fo.get_for("sws_flags", id) {
                    Some(flags) => parts.push(format!("scale={w}:{h}:flags={flags}")),
                    None => parts.push(format!("scale={w}:{h}")),
                }
            }
            if let Some(r) = fo.get_for("r", id) {
                // the rate itself is applied in front of the encoder (see `vsync`), as in ffmpeg
                Rational::parse(r)
                    .filter(|r| r.is_valid())
                    .ok_or_else(|| Error::arg(format!("Invalid frame rate: {r}.")))?;
            }
            if let Some(m) = fo.get_for("colorspace", id).filter(|m| !matches!(*m, "unknown" | "unspecified" | "2")) {
                parts.push(format!("scale=out_color_matrix={m}"));
            }
            if let Some(a) = fo.get_for("aspect", id) {
                let dar = aspect_ratio(a)?;
                parts.push(format!("setdar={}/{}:max=1000000", dar.num, dar.den));
            }
            if parts.is_empty() {
                parts.push("null".into());
            }
        }
        MediaType::Audio => {
            let ac = match fo.get_for("ac", id) {
                Some(c) => {
                    Some(c.parse::<u16>().map_err(|_| Error::arg(format!("Expected number for ac but found: {c}")))?)
                }
                None => None,
            };
            let ar = match fo.get_for("ar", id) {
                Some(r) => {
                    Some(parse_size(r).ok_or_else(|| Error::arg(format!("Expected number for ar but found: {r}")))?)
                }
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
            if fo.flag("apad") || fo.get("apad").is_some_and(|v| v != "0" && v != "1") {
                // `-apad`: silence after the audio (useful with -shortest)
                match fo.get("apad") {
                    Some(v) if v != "1" && v != "0" => parts.push(format!("apad={v}")),
                    _ => parts.push("apad".into()),
                }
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
                    return Err(crate::graph::unnamed_option(p, &f, None)
                        .unwrap_or_else(|| Error::not_found(format!("no such filter: '{}'", f.name))));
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
    /// The stream is over; for an encoded stream, where the frames given to its encoder end.
    End(usize, Option<i64>),
    /// `-shortest`: how far the frames given to this stream's encoder reach (microseconds).
    Fed(usize, i64),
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
//
// Queues of pictures are most of the memory of a transcode, and two pictures in each keep
// both sides busy, unless the machine has other work and a woken stage runs late. So these
// queues start short and get longer when that happens (`picture_channel`).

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
    /// One for every message that may be sent (`picture_channel`), and whether there was
    /// none at some time.
    room: Option<(Receiver<()>, Arc<AtomicBool>)>,
}

impl<T> BatchTx<T> {
    /// A sender that hands every item on at once (`limit` 1).
    fn new(tx: Sender<Batch<T>>) -> BatchTx<T> {
        BatchTx { tx, held: Vec::new(), limit: 1, seen: 0, room: None }
    }

    fn put(&self, msg: Batch<T>) -> bool {
        if let Some((room, waited)) = &self.room {
            if room.try_recv().is_err() {
                waited.store(true, Ordering::Relaxed);
                if room.recv().is_err() {
                    return false;
                }
            }
        }
        self.tx.send(msg).is_ok()
    }

    /// Queue an item. Returns false when the receiver is gone.
    fn send(&mut self, item: T) -> bool {
        self.seen = self.seen.saturating_add(1);
        // A consumer with messages still queued is not waiting: it is fed at once.
        let direct = self.limit <= 1 || self.seen <= BATCH_SLOW_START || !self.tx.is_empty();
        if direct && self.held.is_empty() {
            return self.put(Batch::One(item));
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
        self.put(msg)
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
    room: Option<Room>,
}

/// The receiving end's part of a `picture_channel`.
struct Room {
    free: Sender<()>,
    waited: Arc<AtomicBool>,
    /// By how much the queue may still grow.
    spare: usize,
}

impl<T> BatchRx<T> {
    fn new(rx: Receiver<Batch<T>>) -> BatchRx<T> {
        BatchRx { rx, local: VecDeque::new(), ahead: 0, room: None }
    }

    fn unpack(&mut self, b: Batch<T>) {
        if let Some(room) = &self.room {
            let _ = room.free.try_send(());
        }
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

    /// About to wait for a message. A queue that is empty although its producer had to wait
    /// for room since the last time is too short.
    fn grow(&mut self) {
        let Some(room) = &mut self.room else { return };
        if room.spare > 0 && self.rx.is_empty() && room.waited.swap(false, Ordering::Relaxed) {
            room.spare -= 1;
            let _ = room.free.try_send(());
        }
    }

    fn recv(&mut self) -> std::result::Result<T, RecvError> {
        match self.local.pop_front() {
            Some(v) => Ok(v),
            None => {
                self.grow();
                self.rx.recv().map(|b| self.take(b))
            }
        }
    }

    fn recv_timeout(&mut self, d: Duration) -> std::result::Result<T, RecvTimeoutError> {
        match self.local.pop_front() {
            Some(v) => Ok(v),
            None => {
                self.grow();
                self.rx.recv_timeout(d).map(|b| self.take(b))
            }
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
        match &self.room {
            Some(room) => room.free.is_empty(),
            None => self.rx.is_full(),
        }
    }
}

fn batch_channel<T>(cap: usize) -> (Sender<Batch<T>>, BatchRx<T>) {
    let (tx, rx) = bounded(cap);
    (tx, BatchRx::new(rx))
}

/// A channel for pictures: with room for `first` messages, later for up to `most`.
fn picture_channel<T>(first: usize, most: usize) -> (BatchTx<T>, BatchRx<T>) {
    let (tx, mut rx) = batch_channel(most);
    let mut tx = BatchTx::new(tx);
    let (free, room) = bounded(most);
    (0..first.min(most)).for_each(|_| free.send(()).expect("room for all"));
    let waited = Arc::new(AtomicBool::new(false));
    tx.room = Some((room, waited.clone()));
    rx.room = Some(Room { free, waited, spare: most.saturating_sub(first) });
    (tx, rx)
}

// ---------------------------------------------------------------------------------------------
// Demux thread
// ---------------------------------------------------------------------------------------------

/// Decoded pictures in one queue between two stages in the beginning, small ones may be more.
const QUEUE_BYTES: usize = 3 << 20;
/// Samples per channel of the blocks that decoded audio travels in.
const AUDIO_BLOCK: usize = 16384;
/// What such a queue may grow to in a live stream.
const LIVE_QUEUE_BYTES: usize = 4 << 20;

/// Copied packets on their way from one input to one muxer. A muxer that is woken for every
/// single one takes longer for that than for writing it, so they go in groups, as long as
/// reading on is a matter of moments.
struct Outbox {
    tx: Sender<Batch<MuxMsg>>,
    held: Vec<MuxMsg>,
    bytes: usize,
    /// The time of the first packet held (microseconds).
    since: i64,
    /// Packets go one by one: the next one may take a while.
    single: bool,
}

/// What a group may hold: packets, bytes, and time, so that no stream gets far ahead of others.
const GROUP: (usize, usize, i64) = (64, 512 << 10, 200_000);

impl Outbox {
    fn new(tx: Sender<Batch<MuxMsg>>, single: bool) -> Outbox {
        Outbox { tx, held: Vec::new(), bytes: 0, since: 0, single }
    }

    /// Returns false when the muxer is gone.
    fn packet(&mut self, p: Packet, at: i64) -> bool {
        if self.single {
            return self.tx.send(Batch::One(MuxMsg::Packet(p))).is_ok();
        }
        if self.held.is_empty() {
            self.since = at;
        }
        self.bytes += p.size();
        self.held.push(MuxMsg::Packet(p));
        let full = self.held.len() >= GROUP.0 || self.bytes >= GROUP.1 || (at - self.since).abs() >= GROUP.2;
        !full || self.flush()
    }

    fn flush(&mut self) -> bool {
        self.bytes = 0;
        match self.held.len() {
            0 => true,
            1 => self.tx.send(Batch::One(self.held.pop().unwrap())).is_ok(),
            _ => self.tx.send(Batch::Many(std::mem::replace(&mut self.held, Vec::with_capacity(GROUP.0)))).is_ok(),
        }
    }
}

type SharedOutbox = Arc<Mutex<Outbox>>;

fn outbox(o: &SharedOutbox) -> std::sync::MutexGuard<'_, Outbox> {
    o.lock().unwrap_or_else(|e| e.into_inner())
}

struct CopyRoute {
    tx: SharedOutbox,
    out_index: usize,
    ss_us: i64,
    end_us: Option<i64>,
    /// Wait for a keyframe before the first packet is copied (video; `-copyinkf` turns it off).
    need_key: bool,
    /// The output has its own `-ss`: nothing whose dts lies before it is copied.
    out_ss: bool,
    /// `-copypriorss 0`: packets presented before the start are left out as well.
    cut_prior: bool,
    started: bool,
    out_stop: Arc<AtomicI64>,
    max_frames: Option<u64>,
    count: u64,
    sub: Option<(CodecId, CodecId)>,
    sub_counter: u64,
    /// `-fix_sub_duration`: a cue ends where the next one begins, so each waits for it.
    fix_sub: bool,
    held: Option<Packet>,
    /// Priming samples the first packet is to be marked with.
    skip: u32,
    /// Its container leaves out a packet that is priming as a whole (edit list).
    skip_hides: bool,
    /// Take ADTS headers off: the container has no use for them.
    bare_aac: bool,
    /// `-c:v smart`: the packets go through a cut that codes the pictures at its ends anew.
    smart: Option<crate::smart::Smart>,
    /// A smart cut into MP4: a start less than a millisecond behind zero, which an edit list
    /// cannot express, is moved to zero by this much. `None` until the first packet.
    smart_shift: Option<i64>,
}

enum Route {
    Decode(Sender<Batch<Packet>>),
    Copy(Box<CopyRoute>),
}

#[cfg(feature = "formats")]
fn convert_subtitle(from: CodecId, to: CodecId, data: &[u8], n: u64) -> Result<Vec<u8>> {
    fffmpeg_formats::subtitles::reencode_packet(from, to, data, n)
}
#[cfg(not(feature = "formats"))]
fn convert_subtitle(_from: CodecId, _to: CodecId, _data: &[u8], _n: u64) -> Result<Vec<u8>> {
    Err(Error::unsupported("subtitle conversion is not available in this build"))
}

/// Take the ADTS header off an AAC frame that has one: demuxers leave it where the parameters
/// change on the way.
fn strip_adts(d: &mut Vec<u8>) {
    if d.len() > 9 && d[0] == 0xff && d[1] & 0xf6 == 0xf0 {
        let len = ((d[3] as usize & 3) << 11) | ((d[4] as usize) << 3) | (d[5] as usize >> 5);
        if len == d.len() {
            d.drain(..if d[1] & 1 != 0 { 7 } else { 9 });
        }
    }
}

impl CopyRoute {
    /// Stream copy as ffmpeg does it. Returns false when the route is finished.
    ///
    /// Nothing is copied before the first keyframe. With `-ss` on the output, packets
    /// whose *dts* lies before it are dropped (so a keyframe whose dts is just before
    /// the start is not taken, and the copy begins at the next one). With `-ss` on the
    /// input the demuxer has already seeked to the keyframe at or before the position,
    /// and everything from there on is copied, with timestamps below zero: muxers
    /// that can express it (MP4 edit lists) hide the lead-in, others shift the file.
    /// The copy ends at the first packet whose dts reaches the end of the window.
    /// `ts`: the packet's decode time in microseconds.
    fn send(&mut self, pkt: Packet, ts: i64) -> Result<bool> {
        if ts - self.ss_us > self.out_stop.load(Ordering::Relaxed) {
            return Ok(false);
        }
        if self.smart.is_some() {
            return self.send_smart(Some(pkt), ts, true, (0, 0));
        }
        if !self.started {
            if self.need_key && !pkt.key {
                return Ok(true);
            }
            if self.out_ss && ts < self.ss_us {
                return Ok(true);
            }
            if self.cut_prior {
                let pts_us = pkt.pts_or_dts().map(|t| rescale(t, pkt.time_base, Rational::MICROS)).unwrap_or(ts);
                if pts_us < self.ss_us {
                    return Ok(true);
                }
            }
        }
        if let Some(end) = self.end_us {
            if ts >= end + self.ss_us {
                return Ok(false);
            }
        }
        self.started = true;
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
            if from == CodecId::MovText && p.data.len() >= 2 && p.data[..2] == [0, 0] {
                // an empty sample only ends the previous cue: it is not an event of its own
                return Ok(true);
            }
            p.data = convert_subtitle(from, to, &p.data, self.sub_counter)?;
            self.sub_counter += 1;
        }
        if self.fix_sub {
            let next = p.pts.map(|t| (t, p.time_base));
            let Some(mut cue) = self.held.replace(p) else { return Ok(true) };
            if let (Some(at), Some((next, tb))) = (cue.pts, next) {
                let gap = rescale(next, tb, cue.time_base) - at;
                if gap >= 0 && cue.duration > gap {
                    cue.duration = gap;
                }
            }
            p = cue;
        }
        p.skip_samples = std::mem::take(&mut self.skip).max(p.skip_samples);
        if p.skip_samples > 0 && self.skip_hides {
            p.discard = p.pts.is_some_and(|t| t + p.duration <= 0);
        }
        if self.bare_aac {
            strip_adts(&mut p.data);
        }
        p.stream_index = self.out_index;
        self.count += 1;
        Ok(outbox(&self.tx).packet(p, ts))
    }
}

impl CopyRoute {
    /// `-c:v smart`: the cut decides what is kept, and what it writes goes on as copied
    /// packets do. `None` ends the stream. Returns false when the route is finished.
    fn send_smart(&mut self, pkt: Option<Packet>, ts: i64, stored_dts: bool, part: (usize, i64)) -> Result<bool> {
        let Some(cut) = self.smart.as_mut() else { return Ok(false) };
        let more = match pkt {
            Some(p) => cut.push(p, stored_dts, part)?,
            None => {
                cut.finish()?;
                false
            }
        };
        let out = cut.take_output();
        if !more {
            log_info!("{}", cut.summary());
            self.smart = None;
        }
        let mut alive = true;
        for mut p in out {
            if self.ss_us != 0 {
                let d = rescale(self.ss_us, Rational::MICROS, p.time_base);
                p.pts = p.pts.map(|t| t - d);
                p.dts = p.dts.map(|t| t - d);
            }
            let shift = *self.smart_shift.get_or_insert_with(|| {
                let first = p.pts.unwrap_or(0);
                let us = rescale(first, p.time_base, Rational::MICROS);
                if (1..1000).contains(&us) {
                    first
                } else {
                    0
                }
            });
            p.pts = p.pts.map(|t| t - shift);
            p.dts = p.dts.map(|t| t - shift);
            p.stream_index = self.out_index;
            self.count += 1;
            let at = p.dts_or_pts().map_or(ts, |t| rescale(t, p.time_base, Rational::MICROS));
            alive &= outbox(&self.tx).packet(p, at);
        }
        Ok(more && alive)
    }
}

impl Drop for CopyRoute {
    /// The muxer has to learn that a copied stream is over (for `-shortest`, and to stop
    /// waiting for it when it interleaves).
    fn drop(&mut self) {
        if let Some(mut cue) = self.held.take() {
            cue.stream_index = self.out_index;
            outbox(&self.tx).held.push(MuxMsg::Packet(cue));
        }
        let mut tx = outbox(&self.tx);
        tx.held.push(MuxMsg::End(self.out_index, None));
        tx.flush();
    }
}

fn run_demuxer(
    mut inp: InputFile,
    mut routes: Vec<Vec<Route>>,
    balance: &crate::balance::Balance,
    shared: &Shared,
) -> Result<()> {
    let n = inp.streams.len();
    let only_decoded = |(s, r): (&Stream, &Vec<Route>)| {
        s.params.codec_id == CodecId::RawVideo && r.iter().all(|r| matches!(r, Route::Decode(_)))
    };
    if inp.streams.iter().zip(&routes).all(only_decoded) {
        inp.demuxer.split_planes();
    }
    let mut done: Vec<bool> = routes.iter().map(|r| r.is_empty()).collect();
    let mut loop_offset_us = 0i64;
    // the span of the timestamps read so far
    let (mut pass_start_us, mut pass_end_us) = (i64::MAX, i64::MIN);
    // the first timestamp of each stream that is not in front of the seek position
    let mut from_us: Vec<Option<i64>> = vec![None; n];
    let mut loops_left = inp.loops;
    let mut discont = crate::discont::Discontinuity::new(inp.format.name, n);
    let mut clocks: Vec<DecodeClock> = inp.streams.iter().map(DecodeClock::new).collect();
    // `-ss` in a format that is read from any packet on: copies begin right there, not at
    // the keyframe in front of it that decoding needs
    let copy_from = inp.demuxer.seek_landing();
    let mut landed = vec![copy_from.is_none(); n];
    let wall_start = Instant::now();
    let mut pacer =
        (inp.readrate > 0.0).then(|| crate::pace::Pacer::new(inp.readrate, inp.readrate_burst, inp.readrate_catchup));
    // Soft seek: the packets since the last video keyframe, until the position is reached.
    let mut held: Option<Vec<Packet>> = inp.soft_seek.then(Vec::new);
    let has_video = inp.streams.iter().enumerate().any(|(i, s)| s.media_type() == MediaType::Video && !done[i]);
    let mut replay: VecDeque<Packet> = VecDeque::new();
    let mut first_ts: Option<i64> = None;
    let mut spare = 0;
    // (one per output that takes copies)
    let mut boxes: Vec<SharedOutbox> = Vec::new();
    for r in routes.iter().flatten() {
        let Route::Copy(c) = r else { continue };
        if !boxes.iter().any(|b| Arc::ptr_eq(b, &c.tx)) && !outbox(&c.tx).single {
            boxes.push(c.tx.clone());
        }
    }
    let mut turns = 0usize;
    loop {
        // Nothing is kept while this waits, or while other streams are being read.
        turns += 1;
        if !boxes.is_empty() && (balance.must_wait(inp.index) || turns.is_multiple_of(GROUP.0)) {
            for b in &boxes {
                outbox(b).flush();
            }
        }
        balance.wait(inp.index, &mut spare);
        if shared.stop.load(Ordering::Relaxed) || done.iter().all(|d| *d) {
            break;
        }
        let from_replay = !replay.is_empty();
        let mut pkt = match replay.pop_front().map(Ok).unwrap_or_else(|| inp.demuxer.read_packet()) {
            Ok(p) => p,
            Err(Error::Eof) => {
                if loops_left != 0 && inp.demuxer.seek(0).is_ok() {
                    if loops_left > 0 {
                        loops_left -= 1;
                    }
                    if pass_end_us > pass_start_us {
                        loop_offset_us += pass_end_us - pass_start_us;
                    }
                    (pass_start_us, pass_end_us) = (i64::MAX, i64::MIN);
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
        let place = (inp.index, inp.streams[si].media_type(), inp.streams[si].params.codec_id.name());
        let trace = crate::debug_ts::on() && !from_replay;
        if trace {
            crate::debug_ts::demuxed(0, place.0, place.1, place.2, &pkt, 0);
        }
        if !from_replay {
            let off = rescale(inp.ts_offset_us + loop_offset_us, Rational::MICROS, pkt.time_base);
            pkt.pts = pkt.pts.map(|t| t + off);
            pkt.dts = pkt.dts.map(|t| t + off);
            if inp.ts_scale != 1.0 {
                // counted from the start; timestamps only: ffmpeg leaves the durations as they are
                let scale = |v: i64| (v as f64 * inp.ts_scale).round() as i64;
                pkt.pts = pkt.pts.map(scale);
                pkt.dts = pkt.dts.map(scale);
            }
        }
        let cover = inp.streams[si].disposition.attached_pic;
        if cover {
            // a cover belongs to the whole file, wherever reading starts
            let at = Some(rescale(inp.cut_us.max(0), Rational::MICROS, pkt.time_base));
            (pkt.pts, pkt.dts) = (at, at);
        }
        if trace {
            crate::debug_ts::demuxed(1, place.0, place.1, place.2, &pkt, 0);
        }
        if !from_replay {
            discont.apply(&mut pkt, inp.streams[si].media_type());
        }
        if trace {
            let off = inp.ts_offset_us + loop_offset_us + discont.offset_us();
            crate::debug_ts::demuxed(2, place.0, place.1, place.2, &pkt, off);
        }
        let ts_us = pkt.dts_or_pts().map(|t| rescale(t, pkt.time_base, Rational::MICROS));
        if let Some(buf) = &mut held {
            // Not there yet: keep what a seek to the keyframe before the position would deliver.
            let reached = ts_us.is_some_and(|t| t >= inp.cut_us);
            let is_video = inp.streams[si].media_type() == MediaType::Video;
            if !reached {
                if is_video && pkt.key {
                    buf.clear();
                }
                if has_video || is_video {
                    buf.push(pkt);
                } else if ts_us
                    .is_some_and(|t| t + rescale(pkt.duration.max(0), pkt.time_base, Rational::MICROS) > inp.cut_us)
                {
                    replay.push_back(pkt);
                    held = None;
                }
                continue;
            }
            // Audio that ends before the kept video starts was not part of that seek.
            let from = buf
                .iter()
                .find(|p| inp.streams[p.stream_index].media_type() == MediaType::Video)
                .and_then(|p| p.dts_or_pts().map(|t| rescale(t, p.time_base, Rational::MICROS)));
            for p in buf.drain(..) {
                let t = p.dts_or_pts().map(|t| rescale(t, p.time_base, Rational::MICROS));
                if from.is_none() || t >= from {
                    replay.push_back(p);
                }
            }
            replay.push_back(pkt);
            held = None;
            continue;
        }
        let has_ts = ts_us.is_some();
        let stored_dts = pkt.dts;
        let dts_us = clocks[si].next(&mut pkt);
        let guessed_dts = pkt.dts.or_else(|| Some(rescale(dts_us, Rational::MICROS, pkt.time_base)));
        pkt.dts = stored_dts;
        if has_ts {
            let ts = dts_us;
            let first = *first_ts.get_or_insert(ts);
            let shown = rescale(pkt.pts.or(pkt.dts).unwrap_or(0), pkt.time_base, Rational::MICROS);
            let length = rescale(pkt.duration.max(0), pkt.time_base, Rational::MICROS);
            pass_start_us = pass_start_us.min(shown);
            pass_end_us = pass_end_us.max(shown + length);
            if shown >= inp.cut_us {
                from_us[si].get_or_insert(shown);
            }
            if let Some(limit) = inp.end_us {
                // A copied stream ends at the first packet whose dts reaches the limit, as in
                // ffmpeg; decoded ones are cut to the exact time behind the decoder, so that
                // reading only has to go far enough for that. Audio is not cut at all when
                // the limit is less than half a sample (no limit then, see `run_decoder`).
                let st = &inp.streams[si];
                let none = st.media_type() == MediaType::Audio
                    && rescale(limit, Rational::MICROS, Rational::new(1, st.params.sample_rate.max(1) as i64)) == 0;
                let from = if inp.relative_end { first.min(0) } else { inp.copy_from_us };
                let past_copy = !none && ts >= limit + from;
                let past_decode = !none && from_us[si].is_some_and(|from| ts >= limit + from + 2 * length);
                routes[si].retain(|r| match r {
                    Route::Decode(_) => !past_decode,
                    // (a smart cut ends itself: it is cut by presentation times)
                    Route::Copy(c) => !past_copy || c.smart.is_some(),
                });
                if routes[si].is_empty() {
                    done[si] = true;
                    continue;
                }
            }
            if let Some(p) = &mut pacer {
                // in pieces, so that a stop request is not slept through
                let until = Instant::now() + p.wait(ts, wall_start.elapsed());
                loop {
                    let left = until.saturating_duration_since(Instant::now());
                    if left.is_zero() || shared.stop.load(Ordering::Relaxed) {
                        break;
                    }
                    std::thread::sleep(left.min(Duration::from_millis(100)));
                }
            }
        }
        landed[si] |= cover || pkt.pos >= copy_from && pkt.pos.is_some();
        let list = &mut routes[si];
        let mut i = 0;
        // The last consumer gets the packet itself; only fan-out pays for copies.
        let mut pkt = Some(pkt);
        while i < list.len() {
            let Some(p) = (if i + 1 == list.len() { pkt.take() } else { pkt.clone() }) else { break };
            let alive = match &mut list[i] {
                // decoded, it lies in front of a seek position like any frame at zero
                Route::Decode(_) if cover && inp.ss_us > 0 => true,
                Route::Decode(_) if inp.key_only && !p.key && inp.streams[si].media_type() == MediaType::Video => true,
                Route::Decode(tx) => tx.send(Batch::One(p)).is_ok(),
                Route::Copy(c) => {
                    let mut p = p;
                    if !landed[si] && c.smart.is_none() {
                        // (a smart cut is as exact as a re-encode, wherever the seek lands)
                        true
                    } else {
                        let stored = p.dts.is_some();
                        if p.dts.is_none() && c.sub.is_none() {
                            p.dts = guessed_dts;
                        }
                        if c.smart.is_some() {
                            c.send_smart(Some(p), dts_us, stored, inp.demuxer.part())?
                        } else {
                            c.send(p, dts_us)?
                        }
                    }
                }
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
    // What a smart cut still holds: the last group of pictures, and pictures under way.
    for r in routes.iter_mut().flatten() {
        if let Route::Copy(c) = r {
            if c.smart.is_some() && !shared.stop.load(Ordering::Relaxed) {
                c.send_smart(None, i64::MAX, true, (0, 0))?;
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Decoder thread
// ---------------------------------------------------------------------------------------------

/// What is left of the lengths of merged frames (`AudioFrame::blocks`) when `len`
/// samples from `start` on are kept.
fn slice_blocks(blocks: &mut Vec<u32>, start: usize, len: usize) {
    if blocks.is_empty() {
        return;
    }
    let (mut at, end) = (0usize, start + len);
    let mut kept = Vec::with_capacity(blocks.len());
    for &b in blocks.iter() {
        let (lo, hi) = (at.max(start), (at + b as usize).min(end));
        if hi > lo {
            kept.push((hi - lo) as u32);
        }
        at += b as usize;
    }
    *blocks = kept;
}

/// The timestamp `pts`, rounded to `tb`, in the finer `unit`: `expected` if that rounds to
/// it, otherwise the nearest value that does.
fn count_within(pts: i64, tb: Rational, unit: Rational, expected: Option<i64>) -> i64 {
    let ratio = tb.as_f64() / unit.as_f64();
    let (lo, hi) = (((pts as f64 - 0.5) * ratio).floor() as i64, ((pts as f64 + 0.5) * ratio).ceil() as i64);
    match expected {
        Some(e) if lo <= hi => e.clamp(lo, hi),
        _ => rescale(pts, tb, unit),
    }
}

/// A share between 0 and 1 as C's `%g` prints it.
fn six_digits(v: f64) -> String {
    let s = format!("{v:.6}");
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

struct DecJob {
    label: String,
    stream: Stream,
    end_us: Option<i64>,
    trim_start: bool,
    /// Frames before this time are dropped when `trim_start` is set.
    cut_us: i64,
    /// `-xerror`: a packet that cannot be decoded ends the run.
    strict: bool,
    /// `-max_error_rate`: the share of packets that may fail before the run is no success.
    max_error_rate: f64,
    /// `-r` as an input option: frame `n` is shown at `n / rate`.
    force_rate: Option<Rational>,
    /// The container has no lengths of pictures (AVI, a list of images).
    no_lengths: bool,
    /// Where the audio of the stream ends, in samples on the shifted timeline, when
    /// the container knows it better than the packets (see [`stream_end`]).
    audio_end: Option<i64>,
    /// Nothing downstream reads the pictures: the only consumer is a graph of `null`
    /// filters with no format constraint, feeding the rawvideo encoder in `discard`
    /// mode (null output). That path reads format, size and timestamps only, so the
    /// planes are freed here, on the thread that filled them, and the frames travel
    /// on without them.
    drop_pictures: bool,
}

/// The sample behind the last one of a stream whose container says where the
/// encoded sound ends inside the last frames, for a demuxer that counts in samples:
/// MP3 with a LAME tag (the length is reported without the padding). A decoder puts
/// out whole frames; ffmpeg discards what lies behind that end. AAC in MP4 is not
/// cut at the end of its edit list: ffmpeg 8.1 puts out the whole last frame (9.1
/// ends at the edit list).
fn stream_end(st: &Stream, ts_offset_us: i64) -> Option<i64> {
    let p = &st.params;
    let in_samples = st.time_base.num == 1 && st.time_base.den == p.sample_rate as i64;
    let known = match p.codec_id {
        CodecId::Mp3 => st.nb_frames.is_some(),
        _ => false,
    };
    if !known || p.initial_padding == 0 || !in_samples {
        return None;
    }
    Some(st.start_time.unwrap_or(0) + st.duration? + rescale(ts_offset_us, Rational::MICROS, st.time_base))
}

fn run_decoder(
    mut dec: Box<dyn Decoder>,
    job: DecJob,
    mut rx: BatchRx<Packet>,
    mut sinks: Vec<BatchTx<Frame>>,
    shared: &Shared,
) -> Result<()> {
    // what ffmpeg's decoders say about the chroma samples, for the ones that do not themselves
    let chroma_loc = match job.stream.params.codec_id {
        CodecId::H264 | CodecId::Hevc | CodecId::Vp8 | CodecId::Vp9 | CodecId::Mpeg2Video => 1,
        CodecId::Mjpeg => 2,
        _ => 0,
    };
    let mut next_pts: Option<(i64, Rational)> = None;
    // the first audio sample let through, in samples (input `-t` counts from it)
    let mut audio_first: Option<i64> = None;
    let mut video_first: Option<i64> = None;
    let mut video_before: Option<i64> = None;
    let mut errors = 0u64;
    let mut decoded = 0u64;
    let frame_dur_us = if job.stream.params.frame_rate.is_valid() {
        (1e6 / job.stream.params.frame_rate.as_f64()) as i64
    } else {
        40_000
    };

    let mut retimed = 0i64;
    // Format of the frames whose planes are dropped (`drop_pictures`): the first one, which
    // is what the graph is configured for. A frame in another format keeps its planes, as
    // the graph converts it.
    let mut dropped_fmt: Option<PixelFormat> = None;
    let mut handle = |frame: Frame, sinks: &mut Vec<BatchTx<Frame>>| -> bool {
        let mut frame = frame;
        if let (Frame::Video(v), Some(rate)) = (&mut frame, job.force_rate) {
            v.time_base = rate.inv();
            v.pts = Some(retimed);
            v.duration = 1;
            retimed += 1;
        }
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
                let pts = v.pts.unwrap();
                if job.no_lengths {
                    let us = rescale(pts, v.time_base, Rational::MICROS);
                    if let Some(before) = video_before.replace(us).filter(|b| *b < us) {
                        v.hold_us = us - before;
                    }
                }
                next_pts = Some((pts + dur, v.time_base));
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
                if job.trim_start && t_us < job.cut_us {
                    return true;
                }
                // the duration runs from the first picture kept, as in ffmpeg's `trim`
                let from = *video_first.get_or_insert(t_us);
                if job.end_us.is_some_and(|e| t_us - from >= e) {
                    return true;
                }
            }
            Frame::Audio(a) => {
                // Counted in samples like ffmpeg's `atrim`, which is what it puts behind
                // an input with `-ss` / `-t`: the frame begins at its timestamp rounded
                // to a sample, samples before time zero go, and the duration, rounded
                // to a whole number of samples, runs from the first sample kept. (A
                // duration of less than half a sample is no limit there, as in ffmpeg.)
                let n = a.samples() as i64;
                let rate = a.sample_rate.max(1) as i64;
                let per_sample = Rational::new(1, rate);
                let at = rescale(a.pts.unwrap_or(0), a.time_base, per_sample);
                let mut skip = 0i64;
                let mut keep = n;
                let cut = rescale(job.cut_us, Rational::MICROS, per_sample);
                if job.trim_start && at < cut {
                    skip = cut - at;
                    if skip >= n {
                        return true;
                    }
                }
                if let Some(end) = job.audio_end {
                    if end - at <= skip {
                        return true;
                    }
                    keep = keep.min(end - at);
                }
                let first = *audio_first.get_or_insert(at + skip);
                if let Some(e) = job.end_us {
                    let limit = rescale(e, Rational::MICROS, per_sample);
                    if limit > 0 {
                        let left = limit - (at - first);
                        if left <= skip {
                            return true;
                        }
                        keep = keep.min(left);
                    }
                }
                if skip > 0 || keep < n {
                    a.data = a.data.slice(skip as usize, (keep - skip) as usize);
                    slice_blocks(&mut a.blocks, skip as usize, (keep - skip) as usize);
                    if skip > 0 {
                        a.pts = Some(a.pts.unwrap() + rescale(skip, per_sample, a.time_base));
                    }
                }
            }
        }
        if let (Frame::Video(v), 1..) = (&mut frame, chroma_loc) {
            v.chroma_loc = chroma_loc;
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
    let mut pending: Option<Frame> = None;
    // where the next audio frame begins going by the samples so far
    let mut counted: Option<i64> = None;
    #[allow(clippy::type_complexity)]
    fn feed(
        f: Frame,
        pending: &mut Option<Frame>,
        counted: &mut Option<i64>,
        handle: &mut dyn FnMut(Frame, &mut Vec<BatchTx<Frame>>) -> bool,
        sinks: &mut Vec<BatchTx<Frame>>,
    ) -> bool {
        let Frame::Audio(mut a) = f else {
            return handle(f, sinks);
        };
        // A container that counts in milliseconds rounds: as long as the count of the
        // samples agrees with what it says, that is the better timestamp.
        let unit = Rational::new(1, a.sample_rate.max(1) as i64);
        if let Some(pts) = a.pts.filter(|_| a.time_base.is_valid() && a.time_base.as_f64() > unit.as_f64()) {
            let at = count_within(pts, a.time_base, unit, *counted);
            *counted = Some(at + a.samples() as i64);
            a.pts = Some(at);
            a.time_base = unit;
        }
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
            let mut a = a;
            if a.blocks.is_empty() {
                // the first frame of a block: room for the ones that will be joined to it
                a.data.reserve(AUDIO_BLOCK);
            }
            *pending = Some(Frame::Audio(a));
            true
        }
    }

    // Frames that are only decoded because others need them (`Packet::discard`).
    let mut unseen: std::collections::BTreeSet<i64> = Default::default();
    let hidden = |f: &Frame, unseen: &mut std::collections::BTreeSet<i64>| {
        !unseen.is_empty() && f.is_video() && f.pts().is_some_and(|t| unseen.remove(&t))
    };

    // Samples to drop that the decoder does not know of (a later file of a concat list),
    // with the time of the packet they belong to: decoders may hold several packets.
    let mut skips: VecDeque<(Option<f64>, usize)> = VecDeque::new();
    let trimmed = |f: Frame, skips: &mut VecDeque<(Option<f64>, usize)>| {
        let mut a = match f {
            Frame::Audio(a) => a,
            Frame::Video(mut v) => {
                // (what the container says counts)
                let said = fffmpeg_core::Hdr { dovi: None, ..job.stream.params.hdr };
                if said != Default::default() {
                    v.hdr = Some(Arc::new(said.or(&v.hdr.as_deref().copied().unwrap_or_default())));
                }
                return Some(Frame::Video(v));
            }
        };
        while let Some((from, left)) = skips.front_mut() {
            let at = a.pts.map(|t| t as f64 * a.time_base.as_f64());
            // (the last frames of the file before may be later than this one)
            let near = 0.5 / a.sample_rate.max(1) as f64 + 0.5 * a.time_base.as_f64();
            if from.zip(at).is_some_and(|(from, at)| (at - from).abs() > near) {
                break;
            }
            *from = None;
            let n = (*left).min(a.samples());
            *left -= n;
            if *left == 0 {
                skips.pop_front();
            }
            a.data.drain_front(n);
            a.blocks.clear();
            let unit = Rational::new(1, a.sample_rate.max(1) as i64);
            a.pts = a.pts.map(|t| t + rescale(n as i64, unit, a.time_base));
            if a.samples() == 0 {
                return None;
            }
        }
        Some(Frame::Audio(a))
    };

    'outer: while let Ok(pkt) = rx.recv() {
        if let (true, Some(t)) = (pkt.discard, pkt.pts) {
            unseen.insert(t);
        }
        if pkt.skip_samples > 0 {
            let tb = if pkt.time_base.is_valid() { pkt.time_base } else { job.stream.time_base };
            skips.push_back((pkt.pts.map(|t| t as f64 * tb.as_f64()), pkt.skip_samples as usize));
        }
        dec.supplied(!sinks.is_empty() && sinks.iter().all(|s| !s.tx.is_empty()));
        match dec.send_packet_owned(pkt) {
            Ok(()) => {}
            Err(Error::Again) => {}
            Err(e @ (Error::InvalidData(_) | Error::Unsupported(_) | Error::Eof)) => {
                if job.strict {
                    return Err(Error::invalid(format!("[{}] error while decoding: {e}", job.label)));
                }
                errors += 1;
                shared.decode_errors.fetch_add(1, Ordering::Relaxed);
                report_damage(&job.label, &e, errors);
                continue;
            }
            Err(e) => return Err(e),
        }
        loop {
            match dec.receive_frame() {
                Ok(f) => {
                    decoded += 1;
                    if hidden(&f, &mut unseen) {
                        continue;
                    }
                    if crate::debug_ts::on() {
                        crate::debug_ts::decoded(&job.label, &f);
                    }
                    let Some(f) = trimmed(f, &mut skips) else { continue };
                    if !feed(f, &mut pending, &mut counted, &mut handle, &mut sinks) {
                        break 'outer;
                    }
                }
                Err(Error::Again) | Err(Error::Eof) => break,
                Err(e @ (Error::InvalidData(_) | Error::Unsupported(_))) => {
                    if job.strict {
                        return Err(Error::invalid(format!("[{}] error while decoding: {e}", job.label)));
                    }
                    errors += 1;
                    shared.decode_errors.fetch_add(1, Ordering::Relaxed);
                    report_damage(&job.label, &e, errors);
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
                    decoded += 1;
                    if hidden(&f, &mut unseen) {
                        continue;
                    }
                    if crate::debug_ts::on() {
                        crate::debug_ts::decoded(&job.label, &f);
                    }
                    let Some(f) = trimmed(f, &mut skips) else { continue };
                    if !feed(f, &mut pending, &mut counted, &mut handle, &mut sinks) {
                        break;
                    }
                }
                Err(Error::Again) => {
                    guard += 1;
                    if guard > 4 {
                        break;
                    }
                }
                Err(e @ (Error::InvalidData(_) | Error::Unsupported(_))) => {
                    if job.strict {
                        return Err(Error::invalid(format!("[{}] error while decoding: {e}", job.label)));
                    }
                    errors += 1;
                    shared.decode_errors.fetch_add(1, Ordering::Relaxed);
                    report_damage(&job.label, &e, errors);
                    guard += 1;
                    if guard > 1000 {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    }
    if errors > 0 {
        let rate = errors as f64 / (errors + decoded) as f64;
        if rate > job.max_error_rate {
            crate::log::emit(
                crate::log::FATAL,
                &format!(
                    "{} Decode error rate {} exceeds maximum {}",
                    crate::fail::ctx(&job.label),
                    six_digits(rate),
                    six_digits(job.max_error_rate)
                ),
            );
            shared.late_code.store(69, Ordering::SeqCst);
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

/// The sample aspect ratio a stream enters a graph with. Raw pictures (`-f rawvideo`, a
/// pipe from a script) have none, and as in ffmpeg it stays unknown: `scale` then does not
/// invent one to keep a display shape nobody stated. Coded streams without one are square.
fn graph_sar(sar: Rational, stream: &Stream) -> Rational {
    if sar.is_valid() {
        sar
    } else if stream.params.codec_id == CodecId::RawVideo {
        Rational::new(0, 1)
    } else {
        Rational::new(1, 1)
    }
}

fn link_info_from_frame(f: &Frame, stream: &Stream) -> LinkInfo {
    match f {
        Frame::Video(v) => {
            let rate = Some(stream.clock_rate()).filter(|r| r.is_valid()).unwrap_or(Rational::ZERO);
            let mut li = LinkInfo::video(v.width, v.height, v.format, rate, v.time_base);
            li.sar = graph_sar(v.sar, stream);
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
            let mut li = LinkInfo::video(p.width, p.height, p.pix_fmt.unwrap(), stream.clock_rate(), stream.time_base);
            li.sar = graph_sar(p.sar, stream);
            li.color = p.color;
            if li.pix_fmt.is_rgb() {
                // (a mark of what the samples are, not of a YUV picture before)
                (li.color.range, li.color.matrix) = (ColorRange::Unspecified, ColorMatrix::Unspecified);
            }
            Some(li)
        }
        MediaType::Audio if p.sample_rate > 0 && p.channels > 0 => Some(LinkInfo::audio(p.sample_rate, p.channels)),
        _ => None,
    }
}

struct GraphJob {
    graph: Graph,
    /// Its place in the [`crate::balance::Balance`], for the frames it makes itself.
    source: usize,
    complex: bool,
    desc: String,
    in_streams: Vec<Stream>,
    /// `(input file, stream)` of every graph input.
    in_ids: Vec<(usize, usize)>,
    in_rx: Vec<BatchRx<Frame>>,
    out_tx: Vec<BatchTx<EncMsg>>,
    /// Per output with an audio encoder behind it: the requested sample format and
    /// the formats the encoder takes.
    out_fmts: Vec<Option<(Option<SampleFormat>, &'static [SampleFormat])>>,
    /// Per input: build the graph anew when its frames change (`-reinit_filter`).
    reinit: Vec<bool>,
    /// Per output: pictures keep the size of the first one (`-autoscale`).
    autoscale: Vec<bool>,
    reg: &'static Registry,
}

/// Whether a graph that was configured for `known` has to be built anew for frames like `new`.
fn frames_changed(known: &LinkInfo, new: &LinkInfo) -> bool {
    match new.media {
        MediaType::Video => (known.width, known.height, known.pix_fmt) != (new.width, new.height, new.pix_fmt),
        MediaType::Audio => (known.sample_rate, known.channels) != (new.sample_rate, new.channels),
        _ => false,
    }
}

/// `old` for inputs like `infos`, with outputs like those of `old`: what ffmpeg does when
/// the size of the pictures or the kind of sound changes on the way. As there, the filters
/// start from nothing, and what the old ones held back is gone.
fn rebuild_graph(old: &Graph, infos: &[LinkInfo], autoscale: &[bool], reg: &Registry) -> Result<Graph> {
    let mut g = old.renewed(reg)?;
    let formats = old.output_sample_formats();
    for (o, fmt) in &formats {
        g.set_output_sample_format(*o, *fmt);
    }
    g.configure(infos)?;
    let mut tails = Vec::new();
    for (o, (new, first)) in g.outputs.iter().zip(&old.outputs).enumerate() {
        let (Some(new), Some(first)) = (&new.info, &first.info) else { continue };
        match first.media {
            MediaType::Video if (new.width, new.height) != (first.width, first.height) => {
                if autoscale.get(o).copied().unwrap_or(true) {
                    tails.push((o, format!("scale={}:{}", first.width, first.height)));
                }
            }
            MediaType::Audio if (new.sample_rate, new.channels) != (first.sample_rate, first.channels) => {
                let mut desc = Vec::new();
                if new.sample_rate != first.sample_rate {
                    desc.push(format!("aresample={}", first.sample_rate));
                }
                if new.channels != first.channels {
                    let layout = crate::probe::info::default_layout(first.channels);
                    desc.push(format!("aformat=channel_layouts={}", layout.replace(" channels", "c")));
                }
                tails.push((o, desc.join(",")));
            }
            _ => {}
        }
    }
    if !tails.is_empty() {
        g = old.renewed(reg)?;
        for (o, desc) in tails {
            g.extend_output(o, &desc, reg)?;
        }
        for (o, fmt) in &formats {
            g.set_output_sample_format(*o, *fmt);
        }
        g.configure(infos)?;
    }
    for (o, (new, first)) in g.outputs.iter_mut().zip(&old.outputs).enumerate() {
        if !autoscale.get(o).copied().unwrap_or(true) {
            continue;
        }
        // (a later change counts from the first pictures as well)
        match (&mut new.info, &first.info) {
            (Some(n), Some(f)) if f.media == MediaType::Video && (n.width, n.height) != (f.width, f.height) => {
                n.pix_fmt = f.pix_fmt;
            }
            (n, f) => n.clone_from(f),
        }
    }
    Ok(g)
}

fn run_graph(job: GraphJob, balance: &crate::balance::Balance, shared: &Shared) -> Result<()> {
    let GraphJob { mut graph, source, desc, in_streams, in_rx, out_tx, out_fmts, reinit, autoscale, reg, .. } = job;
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
                        let Some(info) = link_info_from_params(&in_streams[i]) else {
                            // Nothing to filter (`-ss` past the end, ...): the outputs stay
                            // empty, which is a warning for ffmpeg and not an error.
                            log_verbose!("filtergraph '{desc}': input stream {i} produced no frames");
                            return Ok(());
                        };
                        infos[i] = Some(info);
                    }
                }
                Err(RecvTimeoutError::Timeout) => {}
            }
        }
        if shared.stop.load(Ordering::Relaxed) && !progressed {
            return Ok(());
        }
    }
    let mut infos: Vec<LinkInfo> = infos.into_iter().map(|i| i.unwrap()).collect();
    // A converter at the end of the graph works towards the format of the encoder,
    // as the conversion ffmpeg inserts there does.
    for (o, f) in out_fmts.iter().enumerate() {
        if let (Some((req, accepted)), Some(src)) = (f, src_fmt) {
            let src = graph.sample_format_at(o, src);
            graph.set_output_sample_format(o, crate::sampfmt::closest(req.unwrap_or(src), accepted));
        }
    }
    graph.configure(&infos)?;
    for (o, tx) in out_tx.iter_mut().enumerate() {
        let info = graph.outputs[o].info.clone().ok_or_else(|| Error::invalid("filtergraph output not configured"))?;
        if let Some(tx) = tx {
            let src_fmt = src_fmt.map(|f| graph.sample_format_at(o, f));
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
            if slot.as_mut().is_some_and(|tx| !tx.flush()) {
                *slot = None;
                graph.outputs[o].closed = true;
            }
        }
    };

    // ---- graphs made only of sources ----
    let mut spare = 0;
    if n_in == 0 {
        loop {
            balance.wait(source, &mut spare);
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
                let now = link_info_from_frame(&frame, &in_streams[i]);
                if frames_changed(&infos[i], &now) && (reinit[i] || !graph.let_sizes_through()) {
                    log_verbose!("Reconfiguring filter graph because the parameters of input {i} changed");
                    dispatch(&mut graph, &mut out_tx);
                    infos[i] = now;
                    graph = rebuild_graph(&graph, &infos, &autoscale, reg)?;
                    for (j, _) in eof.iter().enumerate().filter(|(_, e)| **e) {
                        graph.input_eof(j)?;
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
            graph.abandon();
            break;
        }
    }
    drop(rx);
    for i in 0..n_in {
        graph.input_eof(i)?;
    }
    // filters that go on after their inputs (an endless `apad`): until the consumers stop
    while graph.has_tails() && !graph.all_outputs_done() && !shared.stop.load(Ordering::Relaxed) {
        balance.wait(source, &mut spare);
        graph.pull_sources(None)?;
        dispatch(&mut graph, &mut out_tx);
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
    /// Index of the output file and of the stream in it.
    file_index: usize,
    /// Write `-vstats_file` lines for this (video) stream.
    vstats: bool,
    out_index: usize,
    media: MediaType,
    desc: &'static CodecDesc,
    global_header: bool,
    options: Options,
    bit_rate: u64,
    forced_rate: Option<Rational>,
    force_fps: bool,
    /// `-fpsmax`: an upper bound for the frame rate when `-r` is not given.
    max_rate: Option<Rational>,
    /// `-fps_mode` / `-vsync`, already resolved for the muxer.
    vsync: crate::vsync::Mode,
    /// `-frame_drop_threshold`, 0 = not given.
    drop_threshold: f64,
    /// `-enc_time_base`, when it asks for something else than the default.
    enc_tb: Option<EncTimeBase>,
    src_rate: Rational,
    sample_fmt_req: Option<SampleFormat>,
    ss_us: i64,
    end_us: Option<i64>,
    max_frames: Option<u64>,
    metadata: Metadata,
    /// `-tag`, 0 = none.
    tag: u32,
    /// The container has a field for the range of the samples: ffmpeg's H.264 / HEVC
    /// encoders say "limited" there when nothing is known.
    signal_range: bool,
    /// PCM for a format that lists its packets: keep the frames apart that travelled together.
    per_frame: bool,
    disposition: fffmpeg_core::Disposition,
    threads: usize,
    primary_video: bool,
    /// `-shortest`: tell the muxer how far the encoder's input has got.
    shortest: bool,
    out_stop: Arc<AtomicI64>,
    reg: &'static Registry,
}

/// Where the time base of an encoder comes from.
#[derive(Clone, Copy, Debug, PartialEq)]
enum EncTimeBase {
    Is(Rational),
    /// The one of the frames that leave the filters.
    Filter,
}

/// `-enc_time_base`: `demux` or -1 is the time base of the input stream, `filter` or -2 that
/// of the filters, a positive number itself; everything else is the default.
fn parse_encoder_time_base(value: &str, source: Option<Rational>) -> Option<Option<EncTimeBase>> {
    let demux = source.filter(|r| r.is_valid()).map(EncTimeBase::Is);
    match value.trim() {
        "demux" => return Some(demux),
        "filter" => return Some(Some(EncTimeBase::Filter)),
        _ => {}
    }
    let r = Rational::parse(value)?;
    Some(match r.num.signum() * r.den.signum() {
        1 => Some(EncTimeBase::Is(r)),
        0 => None,
        _ if r.num.abs() == 1 => demux,
        _ if r.num.abs() == 2 => Some(EncTimeBase::Filter),
        _ => None,
    })
}

impl EncJob {
    /// What ffmpeg's messages call the stream.
    fn stream_label(&self) -> String {
        format!("{}ost#{}:{}/{}", self.media.letter(), self.file_index, self.out_index, self.desc.name)
    }

    /// The stream as the muxer gets to see it.
    fn output_stream(&self, params: &CodecParameters, time_base: Rational) -> Stream {
        let mut params = params.clone();
        if self.tag != 0 {
            params.codec_tag = self.tag;
        }
        if self.signal_range
            && matches!(params.codec_id, CodecId::H264 | CodecId::Hevc)
            && params.color.range == ColorRange::Unspecified
        {
            params.color.range = ColorRange::Limited;
        }
        let mut stream = Stream::new(self.out_index, params, time_base);
        stream.metadata = self.metadata.clone();
        stream.disposition = self.disposition;
        stream
    }
}

/// `-strict -2`, by number or by name.
fn is_experimental(strict: &str) -> bool {
    strict == "experimental" || strict.parse::<i32>().is_ok_and(|n| n <= -2)
}

/// Where the audio given to an encoder lies in time. Encoders count samples from the first
/// timestamp on; a gap (or an overlap) in the input has to show in the packets again, or
/// everything behind it would move against the picture.
#[derive(Default)]
struct AudioClock {
    rate: i64,
    /// Timestamp of the first sample, in samples.
    base: Option<i64>,
    /// Samples given to the encoder so far.
    fed: i64,
    /// From which sample on the timestamps are how far off a plain count.
    shifts: std::collections::VecDeque<(i64, i64)>,
}

impl AudioClock {
    fn feed(&mut self, a: &fffmpeg_core::frame::AudioFrame) {
        let n = a.samples() as i64;
        self.rate = a.sample_rate.max(1) as i64;
        if let Some(at) = a.pts.map(|p| rescale(p, a.time_base, Rational::new(1, self.rate))) {
            let base = *self.base.get_or_insert(at - self.fed);
            let shift = at - base - self.fed;
            if shift != self.shifts.back().map_or(0, |s| s.1) {
                self.shifts.push_back((self.fed, shift));
            }
        }
        self.fed += n;
    }

    fn place(&mut self, p: &mut Packet) {
        let (Some(base), Some(pts), false) = (self.base, p.pts, self.shifts.is_empty()) else { return };
        let unit = Rational::new(1, self.rate);
        let at = rescale(pts, p.time_base, unit) - base;
        while self.shifts.len() > 1 && self.shifts[1].0 <= at {
            self.shifts.pop_front();
        }
        if let Some((_, shift)) = self.shifts.front().filter(|s| s.0 <= at) {
            let d = rescale(*shift, unit, p.time_base);
            p.pts = Some(pts + d);
            p.dts = p.dts.map(|t| t + d);
        }
    }
}

struct EncState {
    audio: AudioClock,
    enc: Option<Box<dyn Encoder>>,
    time_base: Rational,
    sample_fmt: SampleFormat,
    last_pts: Option<i64>,
    frames: u64,
    vstats: VStats,
    /// Frame timing in front of a video encoder.
    vs: Option<crate::vsync::VideoSync>,
    /// Frame rate of the filter graph's output (0/1 = unknown).
    link_rate: Rational,
    /// The stream is complete (`-t` reached on the encoder's own clock).
    done: bool,
    /// Constant frame rate: the last frame, not sent yet, with the first tick and the
    /// number of ticks it is shown on. The next frame may add ticks to it (a gap is
    /// filled with the frame before it), which is why it waits here: nothing has to be
    /// copied unless a frame really is repeated.
    held: Option<(Frame, i64, i64)>,
}

/// A frame's timestamp in encoder ticks, with a fraction (ffmpeg keeps up to 16 extra bits).
fn float_pts(pts: i64, from: Rational, to: Rational) -> f64 {
    let log2 = 63 - (to.den.max(1) as u64).leading_zeros() as i64;
    let extra = (29 - log2).clamp(0, 16);
    let fine = Rational::new(to.num, to.den << extra);
    let mut v = rescale(pts, from, fine) as f64 / (1i64 << extra) as f64;
    if v != v.round() {
        v += v.signum() / (1 << 17) as f64;
    }
    v
}

/// Totals behind the `-vstats_file` lines of one video stream.
#[derive(Default)]
struct VStats {
    frames: u64,
    bytes: u64,
}

/// ffmpeg's per-frame statistics line (`-vstats_file`, format version 2).
fn vstats_line(job: &EncJob, p: &Packet, rate: Rational, v: &mut VStats, shared: &Shared) {
    use std::io::Write;
    let mut g = shared.vstats.lock().unwrap();
    let Some(file) = g.as_mut() else { return };
    let time = p.dts_or_pts().map_or(0.0, |t| t as f64 * p.time_base.as_f64()).max(0.01);
    let fps = if rate.is_valid() { rate.as_f64() } else { 25.0 };
    let size = p.size() as f64;
    let _ = writeln!(
        file,
        "out= {:2} st= {:2} frame= {:5} q= {:2.1} f_size= {:6} s_size= {:8.0}KiB time= {:.3} br= {:7.1}kbits/s avg_br= {:7.1}kbits/s type= {}",
        job.file_index,
        job.out_index,
        v.frames,
        -1.0,
        p.size(),
        v.bytes as f64 / 1024.0,
        time,
        size * 8.0 * fps / 1000.0,
        if v.frames == 0 { 0.0 } else { v.bytes as f64 * 8.0 / time / 1000.0 },
        if p.key { 'I' } else { 'P' }
    );
    v.frames += 1;
    v.bytes += p.size() as u64;
}

fn drain_packets(
    enc: &mut dyn Encoder,
    job: &EncJob,
    tb: Rational,
    clock: &mut AudioClock,
    tx: &mut BatchTx<MuxMsg>,
    stats: Option<(&mut VStats, &Shared)>,
) -> Result<bool> {
    let mut stats = stats;
    loop {
        match enc.receive_packet() {
            Ok(mut p) => {
                p.stream_index = job.out_index;
                if !p.time_base.is_valid() {
                    p.time_base = tb;
                }
                clock.place(&mut p);
                if crate::debug_ts::on() {
                    crate::debug_ts::encoder_gives(&job.stream_label(), job.media, &p);
                }
                if let Some((v, shared)) = stats.as_mut() {
                    vstats_line(job, &p, enc.params().frame_rate, v, shared);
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

/// The frame rate of pictures shown for `seconds`, which may be rounded: a whole number or an
/// NTSC rate if one is near.
fn rate_of_duration(seconds: f64) -> Rational {
    let rate = 1.0 / seconds;
    let near = |r: Rational| (r.as_f64() / rate - 1.0).abs() < 2e-4;
    let whole = Rational::new(rate.round().max(1.0) as i64, 1);
    let ntsc = Rational::new((rate * 1.001).round().max(1.0) as i64 * 1000, 1001);
    match (near(whole), near(ntsc)) {
        (true, _) => whole,
        (_, true) => ntsc,
        _ => Rational::from_f64(rate, 1001),
    }
}

/// The sample rate for an encoder that takes only `rates` (empty: any): the next higher one.
fn encoder_rate(rates: &[u32], have: u32) -> u32 {
    if rates.is_empty() || rates.contains(&have) {
        return have;
    }
    let above = rates.iter().copied().filter(|r| *r >= have).min();
    above.or(rates.iter().copied().max()).unwrap_or(have)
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
                    if v.duration > 0 && v.time_base.is_valid() {
                        // what the first frame says
                        return rate_of_duration(v.time_base.as_f64() * v.duration as f64);
                    }
                    let guess = v.time_base.inv();
                    if v.time_base.is_valid() && guess.as_f64() <= 240.0 {
                        guess
                    } else {
                        Rational::new(25, 1)
                    }
                });
            // ffmpeg's rule for the encoder time base: one tick per frame of the frame rate
            // when a rate is known (`-r`, else the rate of the filter graph's output); a
            // constant-rate output without one gets 25 fps; otherwise the frames' own.
            let mut known = job.forced_rate.or(link_rate);
            if let (None, Some(max), Some(r)) = (job.forced_rate, job.max_rate, known) {
                if r.as_f64() > max.as_f64() {
                    known = Some(max);
                }
            }
            if known.is_none() && job.vsync.constant() {
                known = Some(job.max_rate.unwrap_or_else(|| {
                    log_warn!(
                        "No information about the input framerate is available. Falling back to a default value of \
                         25fps for output stream #{}. Use the -r option if you want a different framerate.",
                        job.label.trim_start_matches("out#").split('/').next().unwrap_or("0:0")
                    );
                    Rational::new(25, 1)
                }));
            }
            // (the first of those that are equally near)
            let near = |r: Rational| {
                let distance = |x: &&Rational| (x.as_f64() - r.as_f64()).abs();
                let list = job.desc.frame_rates.iter().filter(|_| !job.force_fps);
                list.min_by(|a, b| distance(a).total_cmp(&distance(b))).copied().unwrap_or(r)
            };
            let (known, rate) = (known.map(near), near(rate));
            p.frame_rate = known.unwrap_or(rate);
            p.sar = v.sar;
            p.color = v.color;
            p.hdr = v.hdr.as_deref().copied().unwrap_or_default();
            if !v.format.is_yuv() {
                // (what the frame remembers of the YUV before)
                (p.color.matrix, p.color.range) = (ColorMatrix::Unspecified, ColorRange::Full);
            }
            p.bit_rate = job.bit_rate;
            // what a frame says of its fields, or an encoder that is told to code them
            let flags = job.options.get("flags").unwrap_or_default();
            let coded = matches!(p.codec_id, CodecId::Mpeg2Video | CodecId::ProRes)
                && (flags.contains("+ildct") || flags.contains("+ilme"));
            p.field_order = match (p.codec_id, v.field) {
                (_, 0) if !coded => 0,
                (CodecId::Mjpeg, 2) => 6,
                (CodecId::Mjpeg, _) => 1,
                (_, 2) | (CodecId::ProRes, 0) => 14,
                _ => 9,
            };
            let tb = match (job.enc_tb, known) {
                (Some(EncTimeBase::Is(tb)), _) => tb,
                (Some(EncTimeBase::Filter), _) if v.time_base.is_valid() => v.time_base,
                (_, Some(r)) => r.inv(),
                (_, None) if v.time_base.is_valid() => v.time_base,
                (_, None) => rate.inv(),
            };
            st.link_rate = link_rate.unwrap_or(Rational::ZERO);
            st.vs = Some(crate::vsync::VideoSync::new(job.vsync).drop_below(job.drop_threshold));
            (p, tb)
        }
        Frame::Audio(a) => {
            let want = job.sample_fmt_req.or(src_fmt).unwrap_or(a.format());
            if let Some(asked) = job.sample_fmt_req {
                // `-sample_fmt` names a format the encoder must take; ffmpeg fails otherwise
                if !job.desc.sample_fmts.is_empty() && !job.desc.sample_fmts.contains(&asked) {
                    let c = crate::fail::ctx;
                    let name = job.desc.name;
                    let list: Vec<String> = job.desc.sample_fmts.iter().map(|f| format!("  {}", f.name())).collect();
                    return Err(Error::arg(format!(
                        "{0} Specified sample format {1} is not supported by the {name} encoder\n{0} Supported sample \
                         formats:\n{0} {2}\n{3} Error while opening encoder - maybe incorrect parameters such as \
                         bit_rate, rate, width or height.",
                        c(name),
                        asked.name(),
                        list.join(&format!("\n{} ", c(name))),
                        c(&format!("aost#{}:{}/{name}", job.file_index, job.out_index)),
                    )));
                }
            }
            let fmt = crate::sampfmt::closest(want, job.desc.sample_fmts);
            st.sample_fmt = fmt;
            let mut p = CodecParameters::audio(id, a.sample_rate, a.channels() as u16, fmt);
            p.bit_rate = job.bit_rate;
            p.channel_mask = a.channel_mask;
            (p, Rational::new(1, a.sample_rate.max(1) as i64))
        }
    };
    let mut cfg = EncoderConfig::new(params, tb);
    cfg.options = job.options.clone();
    cfg.global_header = job.global_header;
    cfg.threads = job.threads;
    let make = job.desc.encoder.ok_or_else(|| Error::not_found("codec has no encoder"))?;
    let open_err = |e: Error| {
        let text = format!("could not open encoder '{}': {e}", job.desc.name);
        match e {
            // (what x265 itself refuses has ffmpeg's status for invalid data)
            Error::InvalidData(_) if job.desc.name == "libfffh265" => Error::InvalidData(text),
            _ => Error::InvalidArgument(text),
        }
    };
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
    let mut stream = job.output_stream(enc.params(), tb);
    (stream.params.field_order, stream.params.hdr) = (cfg.params.field_order, cfg.params.hdr);
    if let Frame::Audio(a) = frame {
        // the speakers, when the filters say which (`channelsplit`)
        let p = &mut stream.params;
        if p.channel_mask == 0 && a.channel_mask.count_ones() == p.channels as u32 {
            p.channel_mask = a.channel_mask;
        }
    }
    st.time_base = tb;
    st.enc = Some(enc);
    let _ = tx.send(MuxMsg::Ready(job.out_index, Box::new(stream)));
    Ok(())
}

/// Hand one frame to the encoder and pass on what it produces. False: the muxer is gone.
fn send_to_encoder(
    job: &EncJob,
    mut frame: Frame,
    st: &mut EncState,
    tx: &mut BatchTx<MuxMsg>,
    shared: &Shared,
) -> Result<bool> {
    if let Frame::Audio(a) = &frame {
        st.audio.feed(a);
    }
    let enc = st.enc.as_mut().unwrap();
    if crate::debug_ts::on() {
        crate::debug_ts::encoder_takes(&job.stream_label(), &frame);
    }
    if let Frame::Video(v) = &mut frame {
        if !v.format.is_yuv() {
            // (the rest is what the picture remembers of the YUV before)
            v.color.range = ColorRange::Full;
        }
    }
    enc.send_frame_owned(frame).map_err(|e| Error::InvalidData(format!("encoder '{}': {e}", job.desc.name)))?;
    st.frames += 1;
    let stats = if job.vstats { Some((&mut st.vstats, shared)) } else { None };
    drain_packets(enc.as_mut(), job, st.time_base, &mut st.audio, tx, stats)
}

/// Send a video frame on `count` consecutive ticks starting at `first`.
fn send_video(
    job: &EncJob,
    frame: Frame,
    first: i64,
    count: i64,
    st: &mut EncState,
    tx: &mut BatchTx<MuxMsg>,
    shared: &Shared,
) -> Result<bool> {
    let mut frame = Some(frame);
    for k in 0..count {
        if job.max_frames.is_some_and(|m| st.frames >= m) {
            break;
        }
        if let Some(end) = job.end_us {
            // ffmpeg's encoders stop at the first frame whose own timestamp reaches `-t`
            if rescale(first + k, st.time_base, Rational::MICROS) >= end {
                st.done = true;
                break;
            }
        }
        if let Some(last) = st.last_pts.filter(|l| first + k <= *l && st.frames > 0) {
            // Only `-fps_mode passthrough` can get here; encoders refuse it in ffmpeg too.
            let c = crate::fail::ctx;
            return Err(Error::arg(format!(
                "{} Invalid pts ({}) <= last ({last})\n{} Error submitting video frame to the encoder",
                c(job.desc.name),
                first + k,
                c(&format!("vost#{}:{}/{}", job.file_index, job.out_index, job.desc.name)),
            )));
        }
        let mut f = if k + 1 == count { frame.take().unwrap() } else { frame.as_ref().unwrap().clone() };
        if let Frame::Video(v) = &mut f {
            v.pts = Some(first + k);
            v.time_base = st.time_base;
        }
        st.last_pts = Some(first + k);
        if !send_to_encoder(job, f, st, tx, shared)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// The end of a video stream: what is still held back, and the repeats a constant rate asks for.
fn finish_video(job: &EncJob, st: &mut EncState, tx: &mut BatchTx<MuxMsg>, shared: &Shared) -> Result<bool> {
    let extra = st.vs.as_mut().map_or(0, |v| v.finish());
    let alive = match st.held.take() {
        Some((frame, first, count)) => send_video(job, frame, first, count + extra, st, tx, shared)?,
        None => true,
    };
    if job.primary_video {
        if let Some(vs) = &st.vs {
            shared.dup_frames.store(vs.dup, Ordering::Relaxed);
            shared.drop_frames.store(vs.drop, Ordering::Relaxed);
        }
    }
    Ok(alive)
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
            // ---- frame timing: which tick of the encoder time base, how many times ----
            let tb_in = if v.time_base.is_valid() { v.time_base } else { st.time_base };
            let ticks = tb_in.as_f64() / st.time_base.as_f64();
            let ipts = match v.pts {
                Some(p) => float_pts(p, tb_in, st.time_base),
                None => st.last_pts.map_or(0.0, |l| (l + 1) as f64),
            };
            let duration = if v.duration > 0 {
                v.duration as f64 * ticks
            } else if st.link_rate.is_valid() {
                1.0 / (st.link_rate.as_f64() * st.time_base.as_f64())
            } else {
                0.0
            };
            let vs = st.vs.as_mut().expect("video encoders have a frame timer");
            let slot = vs.frame(ipts, duration);
            if job.primary_video && (vs.dup != 0 || vs.drop != 0) {
                shared.dup_frames.store(vs.dup, Ordering::Relaxed);
                shared.drop_frames.store(vs.drop, Ordering::Relaxed);
            }
            v.duration = slot.duration;
            if !vs.mode.constant() {
                if slot.count == 0 {
                    return Ok(true);
                }
                // Timestamps must increase for the encoder. ffmpeg's MPEG-family encoders
                // refuse a repeated one (only `passthrough` can produce it); the others get
                // the next tick.
                let strict = vs.mode == crate::vsync::Mode::Passthrough
                    && matches!(job.desc.name, "mjpeg" | "mpeg4" | "mpeg2video" | "mpeg1video" | "h263");
                let pts = match st.last_pts {
                    Some(l) if slot.first_pts <= l && !strict => l + 1,
                    _ => slot.first_pts,
                };
                return send_video(job, frame, pts, 1, st, tx, shared);
            }
            // Constant rate: the frame before this one fills the ticks up to it.
            let before = match st.held.take() {
                Some((prev, first, count)) => send_video(job, prev, first, count + slot.prev, st, tx, shared)?,
                // no frame before it: the frame itself fills them
                None => {
                    st.held = Some((frame, slot.first_pts, slot.count));
                    return Ok(true);
                }
            };
            st.held = Some((frame, slot.first_pts + slot.prev, slot.count - slot.prev));
            return Ok(before);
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
            let blocks = std::mem::take(&mut a.blocks);
            if job.per_frame && blocks.iter().map(|b| *b as usize).sum::<usize>() == a.samples() {
                // One packet for each frame ffmpeg would have seen: these outputs list them.
                let per_sample = Rational::new(1, a.sample_rate.max(1) as i64);
                let mut at = 0usize;
                for len in blocks.into_iter().map(|b| b as usize).filter(|b| *b > 0) {
                    let mut part = a.clone();
                    part.data = a.data.slice(at, len);
                    part.pts = a.pts.map(|t| t + rescale(at as i64, per_sample, a.time_base));
                    if !send_to_encoder(job, Frame::Audio(part), st, tx, shared)? {
                        return Ok(false);
                    }
                    at += len;
                }
                return Ok(true);
            }
        }
    }
    send_to_encoder(job, frame, st, tx, shared)
}

fn run_encoder(job: EncJob, mut rx: BatchRx<EncMsg>, mut tx: BatchTx<MuxMsg>, shared: &Shared) -> Result<()> {
    let mut info: Option<LinkInfo> = None;
    let mut src_fmt: Option<SampleFormat> = None;
    let mut st = EncState {
        audio: AudioClock::default(),
        enc: None,
        time_base: Rational::MICROS,
        sample_fmt: SampleFormat::F32,
        last_pts: None,
        frames: 0,
        vstats: VStats::default(),
        done: false,
        vs: None,
        link_rate: Rational::ZERO,
        held: None,
    };
    let mut audio_frames = 0u64;
    // Audio fix-up chain for encoder constraints (sample rate / channel count).
    let mut tail: Option<Graph> = None;
    let mut tail_checked = false;
    // the first audio sample let through, in samples behind the output's `-ss`
    let mut audio_first: Option<i64> = None;
    let mut alive = true;
    let mut first_video_us: Option<i64> = None;
    let mut failure: Option<Error> = None;
    // where the frames given to the encoder end, on the output's clock
    let mut fed_end: Option<i64> = None;

    'recv: loop {
        // Before waiting for input: hand on whatever is still held.
        if rx.is_empty() && !tx.flush() {
            alive = false;
            break;
        }
        let Ok(msg) = rx.recv() else { break };
        let mut frame = match msg {
            EncMsg::Config { info: i, src_fmt: f } => {
                info = Some(i);
                src_fmt = f;
                continue;
            }
            EncMsg::Frame(f) => f,
        };
        if crate::debug_ts::on() {
            crate::debug_ts::filtered(job.file_index, job.out_index, &frame);
        }
        // ---- output time window (-ss / -t / -to on the output) ----
        let tb = frame.time_base();
        let t_us = rescale(frame.pts().unwrap_or(0), tb, Rational::MICROS);
        if t_us - job.ss_us >= job.out_stop.load(Ordering::Relaxed) {
            // the output has ended (`-shortest`: another stream is over; `-fs`);
            // this stream did not end on its own, so it sets no limit for the others
            fed_end = Some(i64::MAX);
            break;
        }
        match &mut frame {
            Frame::Video(v) => {
                // ffmpeg's `trim`: frames in front of `-ss` go (frames in front of zero
                // stay when there is no `-ss`: an inexact input seek leaves them for the
                // frame timer), and the duration counts from the first frame kept.
                if job.ss_us > 0 && t_us < job.ss_us {
                    continue;
                }
                let first = *first_video_us.get_or_insert(t_us);
                if job.end_us.is_some_and(|e| t_us - first >= e) {
                    break 'recv;
                }
                if job.ss_us != 0 {
                    // (the start may lie between two ticks of a coarse clock)
                    let mut tb = tb;
                    while tb.den < 1 << 20
                        && rescale(rescale(job.ss_us, Rational::MICROS, tb), tb, Rational::MICROS) != job.ss_us
                    {
                        tb.den *= 2;
                        v.pts = v.pts.map(|p| p * 2);
                        v.duration *= 2;
                    }
                    v.time_base = tb;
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
                // Only an `-ss` cuts at the front: audio in front of time zero without
                // one (a negative `-itsoffset`) is kept, as ffmpeg keeps it.
                if start < 0 && job.ss_us > 0 {
                    skip = -start;
                    if skip >= n {
                        continue;
                    }
                }
                // The duration runs from the first sample let through (a stream that
                // begins late is not charged for the gap). One of less than half a
                // sample ends the stream behind its first frame, as ffmpeg does.
                let first = *audio_first.get_or_insert(start + skip);
                if let Some(e) = job.end_us {
                    if e == 0 {
                        break 'recv;
                    }
                    let limit = rescale(e, Rational::MICROS, per_sample);
                    let left = limit - (start - first);
                    if limit == 0 {
                        if start + skip > first {
                            break 'recv;
                        }
                        // the first frame as the decoder made it
                        if let Some(b) = a.blocks.first() {
                            keep = keep.min(skip + *b as i64);
                        }
                    } else {
                        if left <= skip {
                            break 'recv;
                        }
                        keep = keep.min(left);
                    }
                }
                if skip > 0 || keep < n {
                    a.data = a.data.slice(skip as usize, (keep - skip) as usize);
                    slice_blocks(&mut a.blocks, skip as usize, (keep - skip) as usize);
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
                let rate = encoder_rate(job.desc.sample_rates, a.sample_rate);
                if rate != a.sample_rate {
                    parts.push(format!("osr={rate}"));
                }
                if job.desc.max_channels > 0 && a.channels() as u16 > job.desc.max_channels {
                    parts.push(format!("ac={}", job.desc.max_channels));
                }
                if !parts.is_empty() {
                    // one conversion, as in ffmpeg, that knows the format it is for
                    let want = job.sample_fmt_req.or(src_fmt).unwrap_or(a.format());
                    parts.push(format!("osf={}", crate::sampfmt::closest(want, job.desc.sample_fmts).name()));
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
        for mut f in frames {
            // `-frames:a N` counts the frames ffmpeg would have seen, not our merged blocks
            let mut last = false;
            if let (Frame::Audio(a), Some(max)) = (&mut f, job.max_frames) {
                let left = max.saturating_sub(audio_frames) as usize;
                let lens: Vec<usize> = if a.blocks.is_empty() {
                    vec![a.samples()]
                } else {
                    a.blocks.iter().map(|b| *b as usize).collect()
                };
                if lens.len() >= left {
                    let keep: usize = lens[..left].iter().sum();
                    if keep < a.samples() {
                        a.data = a.data.slice(0, keep);
                        a.blocks.truncate(left);
                    }
                    last = true;
                }
                audio_frames += lens.len().min(left) as u64;
                if a.samples() == 0 {
                    break 'recv;
                }
            }
            let tb = f.time_base();
            if let Some(start) = f.pts().map(|p| rescale(p, tb, Rational::MICROS)) {
                let length = match &f {
                    Frame::Audio(a) => a.samples() as i64 * 1_000_000 / a.sample_rate.max(1) as i64,
                    Frame::Video(v) => rescale(v.duration.max(0), tb, Rational::MICROS),
                };
                fed_end = fed_end.max(Some(start + length));
                if job.shortest {
                    let _ = tx.send(MuxMsg::Fed(job.out_index, start + length));
                }
            }
            match encode_frame(&job, f, info.as_ref(), src_fmt, &mut st, &mut tx, shared) {
                Ok(true) => {}
                Ok(false) => {
                    alive = false;
                    break 'recv;
                }
                Err(e) => {
                    // What was encoded so far still goes into the file, as with ffmpeg.
                    failure = Some(e);
                    break 'recv;
                }
            }
            if last || st.done || (job.media == MediaType::Video && job.max_frames.is_some_and(|m| st.frames >= m)) {
                break 'recv;
            }
        }
    }
    drop(rx);
    if alive {
        if let Some(g) = &mut tail {
            if !job.max_frames.is_some_and(|m| st.frames >= m) {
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
    if alive && st.enc.is_some() && job.media == MediaType::Video && !st.done && failure.is_none() {
        alive = finish_video(&job, &mut st, &mut tx, shared)?;
    }
    // (an encoder that has seen nothing has nothing to say at the end)
    let fed = st.enc.is_some();
    if alive && st.enc.is_none() && job.media == MediaType::Audio && !shared.stop.load(Ordering::Relaxed) {
        // No audio arrived (`-ss` past the end, ...). ffmpeg still sets the encoder up from
        // what the filter graph says, and writes a file with an empty stream.
        if let Some(i) = info.as_ref().filter(|i| i.sample_rate > 0 && i.channels > 0) {
            let most = if job.desc.max_channels > 0 { job.desc.max_channels } else { u16::MAX };
            let empty = fffmpeg_core::frame::AudioFrame::silence(
                src_fmt.unwrap_or(SampleFormat::S16),
                i.channels.min(most) as usize,
                0,
                encoder_rate(job.desc.sample_rates, i.sample_rate),
            );
            create_encoder(&job, &Frame::Audio(empty), info.as_ref(), src_fmt, &mut st, &mut tx)?;
        }
    }
    if alive && st.enc.is_none() && job.media == MediaType::Video && !shared.stop.load(Ordering::Relaxed) {
        // the same for a graph that let no picture through (`select=0`, `fps` after one frame)
        if let Some(i) = info.as_ref().filter(|i| i.width > 0 && i.height > 0) {
            let mut empty = fffmpeg_core::VideoFrame::new(i.pix_fmt, i.width, i.height);
            (empty.time_base, empty.sar, empty.color) = (i.time_base, i.sar, i.color);
            // (in the clock of the graph, not of the frame rate)
            let mut i = i.clone();
            if !job.vsync.constant() {
                i.frame_rate = Rational::ZERO;
            }
            create_encoder(&job, &Frame::Video(empty), Some(&i), src_fmt, &mut st, &mut tx)?;
        }
    }
    if let Some(enc) = st.enc.as_mut() {
        if alive && fed {
            enc.flush().map_err(|e| Error::InvalidData(format!("encoder '{}': {e}", job.desc.name)))?;
            let mut guard = 0;
            loop {
                match enc.receive_packet() {
                    Ok(mut p) => {
                        p.stream_index = job.out_index;
                        if !p.time_base.is_valid() {
                            p.time_base = st.time_base;
                        }
                        st.audio.place(&mut p);
                        if job.vstats {
                            vstats_line(&job, &p, enc.params().frame_rate, &mut st.vstats, shared);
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
        let stream = job.output_stream(enc.params(), st.time_base);
        let _ = tx.send(MuxMsg::Ready(job.out_index, Box::new(stream)));
    } else if !shared.stop.load(Ordering::Relaxed) {
        log_warn!("[{}] no frames were produced for this stream", job.label);
    }
    let _ = tx.send(MuxMsg::End(job.out_index, fed_end));
    match failure {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// `-enc_time_base` for an output stream made from `src`.
fn encoder_time_base(
    o: &OutputPlan,
    ident: StreamIdent,
    name: &str,
    index: usize,
    src: Option<&Stream>,
) -> Result<Option<EncTimeBase>> {
    let Some(value) = o.fo.get_for("enc_time_base", ident) else { return Ok(None) };
    let label = || crate::fail::ctx(&format!("{}ost#{}:{index}/{name}", ident.media.letter(), o.index));
    let Some(tb) = parse_encoder_time_base(value, src.map(|s| s.time_base)) else {
        return Err(Error::arg(format!("{} Invalid time base: {value}", label())));
    };
    if ident.media == MediaType::Audio
        && matches!(tb, Some(EncTimeBase::Is(_)))
        && Rational::parse(value).is_some_and(|r| r.as_f64() > 0.0)
    {
        log_warn!("{} -enc_time_base is not applied to audio: its time base is the sample rate", label());
        return Ok(None);
    }
    Ok(tb)
}

/// `-fps_mode` for one video output stream, with ffmpeg's defaults: a constant rate when
/// `-r` is given or the muxer cannot store a timestamp per frame, variable otherwise.
fn video_sync_mode(
    o: &OutputPlan,
    ident: StreamIdent,
    has_rate: bool,
    src: Option<(usize, usize)>,
    inputs: &[InputFile],
    cl: &CommandLine,
) -> Result<crate::vsync::Mode> {
    use crate::vsync::Mode;
    if ident.media != MediaType::Video {
        return Ok(Mode::Passthrough);
    }
    let has_rate = has_rate || o.fo.get_for("fpsmax", ident).is_some();
    // `-vsync` is for all output files, wherever it stands
    let text = o.fo.get_for("fps_mode", ident).or_else(|| cl.global("vsync"));
    let requested = match text {
        Some(t) => Mode::parse(t).map_err(|_| Error::arg(format!("Invalid value '{t}' for option 'fps_mode'")))?,
        None => None,
    };
    if let Some(m) = requested {
        if m == Mode::Drop {
            log_warn!("-vsync/fps_mode drop is deprecated");
        }
        if has_rate && (!m.constant() || m == Mode::Drop) {
            return Err(Error::arg(
                "One of -r/-fpsmax was specified together a non-CFR -vsync/-fps_mode. This is contradictory.",
            ));
        }
        return Ok(m);
    }
    // `fifo` counts as itself, not as the format inside
    let muxer = if o.fo.get("f") == Some("fifo") { "fifo" } else { o.format.name };
    let mut mode = if has_rate { Mode::Cfr } else { Mode::for_format(muxer) };
    if mode == Mode::Cfr {
        // a file with nothing but this stream may start late without the gap being filled
        let alone = src.is_some_and(|(f, _)| inputs[f].streams.len() == 1 && inputs[f].ts_offset_us == 0);
        if alone || cl.global("copyts").is_some() {
            mode = Mode::Vscfr;
        }
    }
    Ok(mode)
}

// ---------------------------------------------------------------------------------------------
// Mux thread
// ---------------------------------------------------------------------------------------------

/// `-avoid_negative_ts`.
#[derive(Clone, Copy, PartialEq)]
enum TsShift {
    /// The muxer's own rule: formats that can express a start below zero keep it.
    Auto,
    /// Shift so that the first timestamp is zero.
    MakeZero,
    /// Shift only when the first timestamp is below zero.
    NonNegative,
    Disabled,
}

/// A whole number that an option of an output gives.
fn number(o: &FileOpts, name: &str, stream: Option<crate::cli::StreamIdent>) -> Result<Option<i64>> {
    let v = match stream {
        Some(s) => o.get_for(name, s),
        None => o.get(name),
    };
    v.map(|v| {
        let n = parse_size(v).map(|n| n as i64).filter(|n| *n >= 0);
        n.ok_or_else(|| Error::arg(format!("invalid value '{v}' for -{name}")))
    })
    .transpose()
}

/// Whether an input can wait.
fn source_kind(i: &InputFile) -> crate::balance::Kind {
    use crate::balance::Kind;
    let scheme = i.url.split_once(':').map_or("", |(s, _)| s);
    let fifo = || {
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileTypeExt;
            let t = std::fs::metadata(i.url.strip_prefix("file:").unwrap_or(&i.url)).map(|m| m.file_type());
            t.is_ok_and(|t| t.is_fifo() || t.is_char_device() || t.is_socket())
        }
        #[cfg(not(unix))]
        false
    };
    if ["udp", "rtp", "srtp", "rtsp", "rtsps", "rtmp", "rtmps", "srt", "tcp", "unix"].contains(&scheme)
        || ["sdp", "whep"].contains(&i.format.name)
    {
        Kind::Live
    } else if fffmpeg_core::io::is_pipe_url(&i.url) || scheme == "pipe" || scheme == "fd" || fifo() {
        Kind::Pipe
    } else if i.readrate > 0.0 {
        Kind::Paced
    } else {
        Kind::File
    }
}

/// The current time as ISO 8601 in UTC, as ffmpeg writes `creation_time`.
fn utc_now() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_micros()) as i64;
    let (days, rest) = (secs.div_euclid(86_400_000_000), secs.rem_euclid(86_400_000_000));
    // civil date from days since 1970-01-01 (Howard Hinnant's algorithm)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!(
        "{year:04}-{month:02}-{day:02}T{:02}:{:02}:{:02}.{:06}Z",
        rest / 3_600_000_000,
        (rest / 60_000_000) % 60,
        (rest / 1_000_000) % 60,
        rest % 1_000_000
    )
}

/// Formats that print the packets, or sums of them, as they come.
fn shows_packets(format: &str) -> bool {
    matches!(format, "framecrc" | "framemd5" | "framehash" | "crc" | "md5" | "hash" | "streamhash")
}

/// The description of all RTP outputs together: into the file of `-sdp_file`, or shown.
struct Sdp {
    file: Option<String>,
    /// One place per output; done when all are taken.
    parts: Mutex<Vec<(usize, Option<String>)>>,
}

impl Sdp {
    fn add(&self, output: usize, text: String) -> Result<()> {
        let mut parts = self.parts.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(p) = parts.iter_mut().find(|(o, _)| *o == output) {
            p.1 = Some(text);
        }
        let Some(all) = parts.iter().map(|(_, t)| t.clone()).collect::<Option<Vec<String>>>() else { return Ok(()) };
        #[cfg(feature = "network")]
        let all = fffmpeg_net::rtsp::join_descriptions(&all);
        #[cfg(not(feature = "network"))]
        let all = all.concat();
        use std::io::Write;
        match &self.file {
            Some(f) => {
                let mut out = fffmpeg_core::Output::create(f)?;
                out.write_all(all.as_bytes())?;
                out.flush()?;
            }
            // as ffmpeg does, for copying (a closed standard output is no reason to stop)
            None => {
                let mut out = std::io::stdout();
                let _ = write!(out, "SDP:\n{all}\n").and_then(|()| out.flush());
            }
        }
        Ok(())
    }
}

struct MuxJob {
    balance: Arc<crate::balance::Balance>,
    /// `-max_interleave_delta` in microseconds, 0 = no limit.
    max_delta: i64,
    /// Per stream: `-max_muxing_queue_size` and `-muxing_queue_data_threshold`. Without the
    /// first there is no limit (ffmpeg's is 128 packets, once they have 50 MB).
    queue_limits: Vec<Option<(usize, usize)>>,
    sdp: Option<Arc<Sdp>>,
    url: String,
    index: usize,
    format_name: &'static str,
    muxer: Box<dyn Muxer>,
    nstreams: usize,
    metadata: Metadata,
    chapters: Vec<Chapter>,
    shortest: bool,
    /// Per stream: the others stop where it ends (`-shortest`, or `-frames` on it).
    limiting: Vec<bool>,
    sparse: Vec<bool>,
    /// Per stream: copied rather than encoded.
    copied: Vec<bool>,
    /// Per stream: `-bsf`.
    bsf: Vec<Option<crate::bsf::Chain>>,
    /// What messages call the streams.
    labels: Vec<String>,
    video_stream: Option<usize>,
    allow_negative_ts: bool,
    shift: TsShift,
    /// `-output_ts_offset` in microseconds, added before the start is looked at.
    ts_offset_us: i64,
    pts_only: bool,
    primary: bool,
    out_stop: Arc<AtomicI64>,
    size_limit: Option<u64>,
    /// How long the output file is so far.
    meter: Arc<std::sync::atomic::AtomicU64>,
    /// `-abort_on empty_output` / `empty_output_stream`.
    abort_empty: bool,
    abort_empty_stream: bool,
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
    /// Added to every timestamp, in ticks of the time base next to it.
    shift: Option<(i64, Rational)>,
    shortest_end: Option<i64>,
    last_dts: Vec<Option<i64>>,
    written: u64,
    bytes: u64,
    size_hit: bool,
    /// Per written stream: 0 video, 1 audio, 2 subtitles, 3 other (for the final summary).
    kinds: Vec<usize>,
    /// No stream produced anything: there is nothing to write, not even a trailer.
    empty: bool,
    /// Per stream: where its last written packet ends (microseconds).
    ends: Vec<Option<i64>>,
    /// `-shortest`: the stream whose end is the limit, and the streams that reached it.
    shortest_owner: Option<usize>,
    cut: Vec<bool>,
    /// `-shortest`: how far each stream's source has got.
    fed: Vec<Option<i64>>,
    /// Per written stream: the muxer's clock, the sample count, what is written.
    clocks: Vec<Option<Rational>>,
    sample_clocks: Vec<SampleClock>,
    params: Vec<CodecParameters>,
    /// Per stream: the packet at the front of the queue is on the muxer's clock already.
    converted: Vec<bool>,
}

impl MuxState {
    /// While streams are missing that the header needs: whether too much waits for them.
    fn check_queue(&self, i: usize) -> Result<()> {
        let Some((packets, bytes)) = self.job.queue_limits[i].filter(|_| !self.header_written) else { return Ok(()) };
        let q = &self.queues[i];
        if q.len() <= packets || q.iter().map(|p| p.size()).sum::<usize>() <= bytes {
            return Ok(());
        }
        let c = crate::fail::ctx(&format!("out#{}/{}", self.job.index, self.job.format_name));
        Err(Error::arg(format!("{c} Too many packets buffered for output stream.")))
    }

    fn try_header(&mut self, force: bool, shared: &Shared) -> Result<()> {
        let n = self.job.nstreams;
        if self.header_written || (!force && !(0..n).all(|i| self.streams[i].is_some() || self.ended[i])) {
            return Ok(());
        }
        let mut list = Vec::new();
        let mut origin = Vec::new();
        for i in 0..n {
            if let Some(s) = &self.streams[i] {
                origin.push(i);
                let mut s = s.clone();
                self.final_idx[i] = Some(list.len());
                self.kinds.push(match s.media_type() {
                    MediaType::Video => 0,
                    MediaType::Audio => 1,
                    MediaType::Subtitle => 2,
                    _ => 3,
                });
                s.index = list.len();
                list.push(s);
            }
        }
        if list.is_empty() && shared.failed.load(Ordering::SeqCst) {
            // the failure is the message
            self.empty = true;
            self.header_written = true;
            return Ok(());
        } else if list.is_empty() && n > 0 {
            // ffmpeg's words and ffmpeg's verdict: a warning, the run succeeds
            log_warn!(
                "{} Output file is empty, nothing was encoded(check -ss / -t / -frames parameters if used)",
                crate::fail::ctx(&format!("out#{}/{}", self.job.index, self.job.format_name))
            );
            if self.job.abort_empty {
                shared.late_code.store(234, Ordering::SeqCst);
            }
            self.empty = true;
            self.header_written = true;
            return Ok(());
        }
        if !self.job.chapters.is_empty() {
            self.job.muxer.set_chapters(&self.job.chapters);
        }
        self.job.muxer.write_header(&list, &self.job.metadata).map_err(|e| match e {
            // ffmpeg's verdict on a stream the container cannot take: ENOSYS from some muxers,
            // EINVAL from the others
            Error::Unsupported(m) if m.ends_with(" is not supported.") || m.ends_with("not compatible with flv") => {
                let c = crate::fail::ctx(&format!("out#{}/{}", self.job.index, self.job.format_name));
                let own = crate::fail::ctx(&self.job.format_name);
                let m = m.replace('\n', &format!("\n{own} "));
                Error::arg(format!(
                    "{own} {m}\n{c} Could not write header (incorrect codec parameters ?): Function not implemented"
                ))
            }
            Error::Unsupported(m) | Error::InvalidArgument(m) | Error::InvalidData(m) => {
                let c = crate::fail::ctx(&format!("out#{}/{}", self.job.index, self.job.format_name));
                let own = crate::fail::ctx(&self.job.format_name);
                Error::arg(format!(
                    "{own} {m}\n{c} Could not write header (incorrect codec parameters ?): Invalid argument"
                ))
            }
            e => annotate(&self.job.url, e),
        })?;
        if let (Some(sdp), Some(text)) = (&self.job.sdp, self.job.muxer.description()) {
            sdp.add(self.job.index, text)?;
        }
        self.header_written = true;
        self.clocks = (0..list.len()).map(|i| self.job.muxer.time_base(i)).collect();
        self.sample_clocks = list.iter().map(|_| SampleClock::default()).collect();
        self.params = list.iter().map(|s| s.params.clone()).collect();
        if crate::log::enabled(crate::log::INFO) {
            // what ffmpeg prints once the output is set up
            let mut text = format!("Output #{}, {}, to '{}':\n", self.job.index, self.job.format_name, self.job.url);
            for st in &list {
                text.push_str(&crate::probe::describe_output_stream(
                    self.job.index,
                    self.job.format_name,
                    st,
                    self.job.copied.get(origin[st.index]).copied().unwrap_or(false),
                    self.clocks[st.index],
                ));
            }
            crate::log::raw(crate::log::INFO, &text);
        }
        Ok(())
    }

    /// Put the next packet of a stream on the clock the muxer stores.
    fn convert_front(&mut self, i: usize) {
        if self.converted[i] {
            return;
        }
        let (Some(p), Some(fi)) = (self.queues[i].front_mut(), self.final_idx[i]) else { return };
        self.converted[i] = true;
        let Some(tb) = self.clocks.get(fi).copied().flatten() else { return };
        let rate = self.params[fi].sample_rate as i64;
        match p.dts_or_pts() {
            Some(d) if self.kinds[fi] == 1 && rate > 0 => {
                let samples = crate::timing::packet_samples(&self.params[fi], p.data.len());
                let d = self.sample_clocks[fi].convert(d, p.time_base, tb, rate, samples);
                p.duration = rescale(p.duration, p.time_base, tb);
                p.time_base = tb;
                (p.pts, p.dts) = (Some(d), Some(d));
            }
            _ => p.rescale_ts(tb),
        }
    }

    /// Whether to write what there is, `total` packets from `lo` on, although the streams
    /// `missing` have not got there. As in ffmpeg after `-max_interleave_delta`, but only where such a stream may
    /// really have nothing to say: what comes from the same source is that far ahead of it, or
    /// it is live. One with an input of its own is waited for: the others do not run away from
    /// it (see [`crate::balance`]).
    fn gives_up_waiting(&self, missing: &[usize], total: usize, lo: i64, hi: i64) -> bool {
        let max = if self.job.max_delta > 0 { self.job.max_delta } else { i64::MAX };
        if hi.saturating_sub(lo) <= max && total <= 8192 {
            return false;
        }
        let have = |i: &usize| !self.job.sparse[*i] && !self.queues[*i].is_empty() && !missing.contains(i);
        let have: Vec<usize> = (0..self.job.nstreams).filter(have).collect();
        let have = self.job.balance.no_reason_to_wait(self.job.index, missing, &have);
        let last = have.iter().filter_map(|i| self.queues[*i].back().and_then(pkt_us)).max();
        let waiting: usize = have.iter().map(|i| self.queues[*i].len()).sum();
        waiting > 8192 || lo != i64::MIN && last.is_some_and(|l| l.saturating_sub(lo) > max)
    }

    fn write_ready(&mut self, force: bool, shared: &Shared) -> Result<()> {
        let n = self.job.nstreams;
        if !self.header_written {
            return Ok(());
        }
        loop {
            // (stream, time in microseconds, the same in nanoseconds: a tick can be shorter)
            let mut best: Option<(usize, i64, i128)> = None;
            let mut missing = Vec::new();
            let mut total = 0usize;
            let (mut lo, mut hi) = (i64::MAX, i64::MIN);
            for i in 0..n {
                self.convert_front(i);
                total += self.queues[i].len();
                match self.queues[i].front() {
                    Some(p) => {
                        let t = pkt_us(p).unwrap_or(i64::MIN);
                        let exact = p.dts_or_pts().map_or(i128::MIN, |d| {
                            d as i128 * p.time_base.num as i128 * 1_000_000_000 / (p.time_base.den as i128).max(1)
                        });
                        if best.is_none_or(|(_, _, b)| exact < b) {
                            best = Some((i, t, exact));
                        }
                        lo = lo.min(t);
                        if let Some(b) = self.queues[i].back().and_then(pkt_us) {
                            hi = hi.max(b);
                        }
                    }
                    None => {
                        if self.final_idx[i].is_some() && !self.ended[i] && !self.job.sparse[i] {
                            missing.push(i);
                        }
                    }
                }
            }
            let Some((i, t, _)) = best else { return Ok(()) };
            if !missing.is_empty() && !force && !self.gives_up_waiting(&missing, total, lo, hi) {
                return Ok(());
            }
            if self.job.shortest && !force {
                // A packet may only go out once it is known that no other stream ends
                // before it: every stream still running must have been fed past it.
                let start = self.queues[i].front().and_then(|p| {
                    p.pts_or_dts().map(|v| rescale(v + p.duration.max(0), p.time_base, Rational::MICROS))
                });
                let behind = |j: &usize| {
                    let j = *j;
                    j != i
                        && self.final_idx[j].is_some()
                        && !self.ended[j]
                        && !self.job.sparse[j]
                        && start.is_some_and(|s| self.fed[j].is_none_or(|f| f < s))
                };
                let behind: Vec<usize> = (0..n).filter(behind).collect();
                if !behind.is_empty() && !self.gives_up_waiting(&behind, total, lo, hi) {
                    return Ok(());
                }
            }
            let mut p = self.queues[i].pop_front().unwrap();
            self.converted[i] = false;
            let Some(fi) = self.final_idx[i] else { continue };
            if self.size_hit {
                continue;
            }
            if let Some(e) = self.shortest_end.filter(|_| self.shortest_owner != Some(i)) {
                // ffmpeg's rule for `-shortest`: nothing may reach past the end of the
                // stream that ended first. Audio goes by where a packet ends, video by
                // where it starts; a copied stream is over at the first packet past it.
                let start = p.pts_or_dts().map_or(t, |v| rescale(v, p.time_base, Rational::MICROS));
                let audio = self.kinds.get(fi) == Some(&1);
                // (where `-frames` ended it, video goes by the end of a picture too)
                let by_count = !self.job.limiting.iter().all(|l| *l);
                let over = if audio || (by_count && self.kinds.get(fi) == Some(&0)) {
                    start + rescale(p.duration.max(0), p.time_base, Rational::MICROS) > e
                } else {
                    start >= e
                };
                if over || self.cut[i] {
                    self.cut[i] |= audio || self.job.copied[i];
                    continue;
                }
            }
            // ffmpeg's `time=` is taken before the muxer moves the timestamps
            let end_us = p.dts_or_pts().map(|t| rescale(t + p.duration.max(0), p.time_base, Rational::MICROS));
            let offset_us = self.job.ts_offset_us;
            if offset_us != 0 {
                let d = rescale(offset_us, Rational::MICROS, p.time_base);
                p.pts = p.pts.map(|v| v + d);
                p.dts = p.dts.map(|v| v + d);
            }
            // shift so that timestamps do not start below zero
            if self.shift.is_none() {
                // Containers that only store pts (Matroska) are shifted by the smallest pts, others by dts;
                // an explicit `-avoid_negative_ts` always goes by dts, as in ffmpeg.
                let by_pts = self.job.pts_only && self.job.shift == TsShift::Auto;
                let mut first = pkt_us(&p).unwrap_or(t);
                if by_pts {
                    let us = |p: &Packet| p.pts.or(p.dts).map(|v| rescale(v, p.time_base, Rational::MICROS));
                    first = us(&p).unwrap_or(t);
                    for q in &self.queues {
                        if let Some(v) = q.front().and_then(us) {
                            first = first.min(v + offset_us);
                        }
                    }
                }
                let known = first != i64::MIN;
                if known && by_pts {
                    // Matroska places the start itself, in whole ticks
                    let us = |p: &Packet| p.pts.or(p.dts).map(|v| rescale(v, p.time_base, Rational::MICROS));
                    let mut firsts: Vec<(usize, i64)> = us(&p).map(|v| (fi, v)).into_iter().collect();
                    for (qi, q) in self.queues.iter().enumerate() {
                        if let (Some(v), Some(idx)) = (q.front().and_then(us), self.final_idx[qi]) {
                            firsts.push((idx, v + offset_us));
                        }
                    }
                    self.job.muxer.first_timestamps(&firsts);
                }
                let wanted = known
                    && match self.job.shift {
                        TsShift::Disabled => false,
                        TsShift::MakeZero => true,
                        TsShift::NonNegative => first < 0,
                        TsShift::Auto => first < 0 && !self.job.allow_negative_ts,
                    };
                // The shift is counted on the clock the first packet is written with, so
                // that the first packet lands on zero exactly.
                let tb = p.time_base;
                self.shift = Some(match (wanted, by_pts) {
                    (false, _) => (0, Rational::MICROS),
                    (true, true) => (-first, Rational::MICROS),
                    (true, false) => (-rescale(p.dts_or_pts().unwrap_or(0), p.time_base, tb), tb),
                });
            }
            let (sh, sh_tb) = self.shift.unwrap();
            if sh != 0 {
                // (the other streams: rounded up, as ffmpeg does)
                let (num, den) = (
                    sh as i128 * sh_tb.num as i128 * p.time_base.den as i128,
                    sh_tb.den as i128 * p.time_base.num as i128,
                );
                let d = -(-num).div_euclid(den.max(1)) as i64;
                p.pts = p.pts.map(|v| v + d);
                p.dts = p.dts.map(|v| v + d);
            }
            if self.job.bsf[i].is_some() {
                // expressions (`setts`) can put them in any order; copied sound has one clock
                if self.job.copied[i] && self.streams[i].as_ref().is_some_and(|s| s.media_type() == MediaType::Audio) {
                    p.pts = p.dts.or(p.pts);
                }
                let after = self.last_dts[i].map(|v| v + 1);
                match (p.dts, p.pts) {
                    (Some(d), Some(v)) if d > v => {
                        log_warn!(
                            "{} Invalid DTS: {d} PTS: {v}, replacing by guess",
                            crate::fail::ctx(&self.job.labels[fi])
                        );
                        let last = after.unwrap_or(1);
                        let middle = v + d + last - v.min(d).min(last) - v.max(d).max(last);
                        (p.pts, p.dts) = (Some(middle), Some(middle));
                    }
                    (None, Some(v)) => p.dts = Some(after.map_or(v, |a| v.min(a))),
                    (Some(d), None) => p.pts = Some(d),
                    _ => {}
                }
            }
            // enforce monotonically increasing dts per stream
            if let (Some(d), Some(prev)) = (p.dts, self.last_dts[i]) {
                // dts must be strictly increasing within a stream; the checksum formats take
                // equal ones
                let equal = matches!(
                    self.job.format_name,
                    "framecrc" | "framemd5" | "framehash" | "crc" | "md5" | "hash" | "streamhash" | "null"
                );
                let least = prev + i64::from(!equal);
                if d < least {
                    p.dts = Some(least);
                    if p.pts.is_some_and(|pp| pp < least) {
                        p.pts = Some(least);
                    }
                }
            }
            if p.dts.is_some() {
                self.last_dts[i] = p.dts;
            }
            p.stream_index = fi;
            if crate::debug_ts::on() {
                crate::debug_ts::muxed(&self.job.labels[fi], &p);
            }
            self.job.muxer.write_packet(&p).map_err(|e| annotate(&self.job.url, e))?;
            self.written += 1;
            self.bytes += p.size() as u64;
            if self.job.primary {
                shared.payload[self.kinds[fi]].fetch_add(p.size() as u64, Ordering::Relaxed);
                shared.bytes.fetch_add(p.size() as u64, Ordering::Relaxed);
                shared.packets_out.fetch_add(1, Ordering::Relaxed);
                if self.job.video_stream == Some(i) {
                    // ffmpeg's `frame=`: packets of the first video stream that were written
                    shared.frames.fetch_add(1, Ordering::Relaxed);
                }
                if end_us.is_some() {
                    // ffmpeg's `time=`: how far every stream has got, i.e. the smallest of
                    // the streams' last decoding timestamps (plus the packet's duration)
                    self.ends[i] = end_us;
                    let reached = (0..n).filter(|&j| !self.job.sparse[j]).filter_map(|j| self.ends[j]).min();
                    if let Some(us) = reached {
                        shared.out_time_us.store(us, Ordering::Relaxed);
                    }
                }
            }
            if let Some(limit) = self.job.size_limit {
                // (the payload, and what the container adds to it once that is written)
                if self.bytes.max(self.job.meter.load(Ordering::Relaxed)) >= limit {
                    self.size_hit = true;
                    self.job.out_stop.store(i64::MIN, Ordering::Relaxed);
                }
            }
        }
    }
}

/// Lets the inputs go that wait for an output, however its muxer ends.
struct Leaves(Arc<crate::balance::Balance>, usize);

impl Drop for Leaves {
    fn drop(&mut self) {
        self.0.closed(self.1);
    }
}

/// A packet that a filter cannot take is left out (as in ffmpeg).
fn bsf_failed(label: &str, e: &Error) -> Vec<Packet> {
    let why = crate::fail::describe(e).0;
    log_error!("{} Error applying bitstream filters to a packet: {why}", crate::fail::ctx(label));
    Vec::new()
}

fn run_muxer(job: MuxJob, mut rx: BatchRx<MuxMsg>, shared: &Shared) -> Result<()> {
    let n = job.nstreams;
    let _leaves = Leaves(job.balance.clone(), job.index);
    let mut m = MuxState {
        job,
        streams: vec![None; n],
        ended: vec![false; n],
        queues: (0..n).map(|_| VecDeque::new()).collect(),
        final_idx: vec![None; n],
        header_written: false,
        shift: None,
        shortest_end: None,
        last_dts: vec![None; n],
        written: 0,
        bytes: 0,
        size_hit: false,
        kinds: Vec::new(),
        empty: false,
        ends: vec![None; n],
        shortest_owner: None,
        cut: vec![false; n],
        fed: vec![None; n],
        clocks: Vec::new(),
        sample_clocks: Vec::new(),
        params: Vec::new(),
        converted: vec![false; n],
    };
    // end (pts + duration, microseconds) of what each stream delivered: with B-frames the
    // last packets in decoding order are not the last pictures
    let mut stream_end: Vec<Option<i64>> = vec![None; n];
    loop {
        if rx.is_empty() {
            m.job.muxer.idle().map_err(|e| annotate(&m.job.url, e))?;
        }
        let Ok(msg) = rx.recv() else { break };
        match msg {
            MuxMsg::Ready(i, mut s) => {
                if !m.header_written {
                    if let Some(bsf) = &mut m.job.bsf[i] {
                        bsf.init(&mut s).map_err(|e| annotate(&m.job.url, e))?;
                    }
                    m.streams[i] = Some(*s);
                }
            }
            MuxMsg::Fed(i, t) => {
                if i < n {
                    m.fed[i] = m.fed[i].max(Some(t));
                }
            }
            MuxMsg::Packet(p) => {
                let i = p.stream_index;
                if i < n && m.job.shortest && m.job.copied[i] {
                    let end = p.pts_or_dts().map(|v| rescale(v + p.duration.max(0), p.time_base, Rational::MICROS));
                    m.fed[i] = m.fed[i].max(end);
                }
                if i < n {
                    m.job.balance.arrived(m.job.index, i, pkt_us(&p));
                    if let Some(t) = p.pts_or_dts() {
                        let end = rescale(t + p.duration.max(0), p.time_base, Rational::MICROS);
                        stream_end[i] = Some(stream_end[i].map_or(end, |e: i64| e.max(end)));
                    }
                    match &mut m.job.bsf[i] {
                        Some(bsf) => {
                            m.queues[i].extend(bsf.run(Some(p)).unwrap_or_else(|e| bsf_failed(&m.job.labels[i], &e)))
                        }
                        None => m.queues[i].push_back(p),
                    }
                    m.check_queue(i)?;
                }
            }
            MuxMsg::End(i, fed_end) => {
                if let Some(bsf) = &mut m.job.bsf[i] {
                    m.queues[i].extend(bsf.run(None).unwrap_or_else(|e| bsf_failed(&m.job.labels[i], &e)));
                }
                m.ended[i] = true;
                m.job.balance.ended(m.job.index, i);
                if m.job.limiting[i] && !m.job.sparse[i] && !m.cut[i] {
                    // where the stream ends: the end of its last pictures / samples
                    let end_of = |p: &Packet| {
                        p.pts_or_dts().map(|t| rescale(t + p.duration.max(0), p.time_base, Rational::MICROS))
                    };
                    let queued = m.queues[i].iter().rev().take(8).filter_map(end_of).max();
                    // `-shortest` compares what went into the encoders, not their padded output
                    let end = fed_end.or(stream_end[i]).or(queued).or(m.ends[i]).or_else(|| {
                        m.last_dts[i]
                            .and_then(|d| m.streams[i].as_ref().map(|s| rescale(d, s.time_base, Rational::MICROS)))
                    });
                    if let Some(b) = end {
                        if m.shortest_end.is_none_or(|a| b < a) {
                            m.shortest_end = Some(b);
                            m.shortest_owner = Some(i);
                        }
                    }
                    // the other streams may go on up to there, and no further
                    m.job.out_stop.fetch_min(m.shortest_end.unwrap_or(i64::MIN), Ordering::Relaxed);
                }
            }
        }
        m.try_header(false, shared)?;
        m.write_ready(false, shared)?;
    }
    for e in m.ended.iter_mut() {
        *e = true;
    }
    if m.job.abort_empty_stream && !shared.failed.load(Ordering::SeqCst) && m.streams.iter().any(|s| s.is_none()) {
        crate::log::emit(
            crate::log::FATAL,
            &format!("{} Empty output stream", crate::fail::ctx(&format!("out#{}/{}", m.job.index, m.job.format_name))),
        );
        shared.late_code.store(234, Ordering::SeqCst);
    }
    m.try_header(true, shared)?;
    m.write_ready(true, shared)?;
    if !m.empty {
        m.job.muxer.write_trailer().map_err(|e| annotate(&m.job.url, e))?;
    }
    if !m.empty && m.written == 0 && !shared.failed.load(Ordering::SeqCst) {
        // streams were set up, but nothing came (a FLAC encoder always closes with a packet
        // of its own in ffmpeg, which is not nothing)
        let c = crate::fail::ctx(&format!("out#{}/{}", m.job.index, m.job.format_name));
        if m.job.copied.iter().all(|c| *c) {
            log_warn!("{c} Output file is empty, nothing was encoded");
        } else if !m.params.iter().any(|p| p.codec_id == CodecId::Flac) {
            log_warn!("{c} Output file is empty, nothing was encoded(check -ss / -t / -frames parameters if used)");
        }
        if m.job.abort_empty {
            shared.late_code.store(234, Ordering::SeqCst);
        }
    }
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

/// Set a tag the way ffmpeg's dictionary does, so that tags come out in the same order:
/// an existing entry is removed by moving the last one into its place, the new value is
/// appended; an empty value only removes.
fn dict_set(md: &mut Metadata, key: &str, value: &str) {
    if let Some(i) = md.0.iter().position(|(k, _)| k.eq_ignore_ascii_case(key)) {
        md.0.swap_remove(i);
    }
    if !value.is_empty() {
        md.0.push((key.to_string(), value.to_string()));
    }
}

/// `-fflags`: takes the option out of `opts` and says whether `bitexact` is set. The flags
/// that describe what happens here anyway are accepted (`genpts`: every packet gets a
/// timestamp; `flush_packets`, `nobuffer`, `autobsf`: no buffering to switch off, bitstream
/// filters are always automatic); any other flag is answered with a warning.
fn take_fflags(opts: &mut Options, input: bool) -> bool {
    let Some(v) = opts.remove("fflags") else { return false };
    let mut bitexact = false;
    if input && fffmpeg_core::options::flag_enabled(&v, "discardcorrupt") {
        // the one flag a demuxer acts on (MPEG-TS drops damaged packets)
        opts.set("fflags", "+discardcorrupt");
    }
    let mut rest = v.as_str();
    while !rest.is_empty() {
        let off = rest.starts_with('-');
        rest = rest.trim_start_matches(['+', '-', ',', '|']);
        let end = rest.find(['+', '-', ',', '|']).unwrap_or(rest.len());
        let name = &rest[..end];
        rest = &rest[end..];
        match name {
            "" => {}
            "bitexact" if !input => bitexact = !off,
            "genpts" | "flush_packets" | "nobuffer" | "autobsf" | "discardcorrupt" => {}
            _ if off => {}
            other => log_warn!("-fflags {other} is not implemented; the flag is ignored."),
        }
    }
    bitexact
}

/// ffmpeg's rule for an output file that exists: `-y` overwrites, `-n` gives up, a
/// terminal is asked, and without one the answer is no. Giving up is not an error for
/// ffmpeg: it exits with status 0.
fn confirm_overwrite(url: &str, cl: &CommandLine) -> std::result::Result<(), crate::fail::Failure> {
    if fffmpeg_core::io::is_pipe_url(url) || url.contains('%') {
        return Ok(());
    }
    let path = url.strip_prefix("file:").unwrap_or(url);
    let exists = std::fs::symlink_metadata(path).is_ok_and(|m| {
        // devices (/dev/null) and pipes are written to, not replaced
        m.file_type().is_file() || m.file_type().is_symlink() || m.file_type().is_dir()
    }) && std::fs::metadata(path).map_or(true, |m| m.file_type().is_file() || m.file_type().is_dir());
    if !exists || cl.global_flag("y") {
        return Ok(());
    }
    let refuse =
        |first: String| crate::fail::Failure { code: 0, text: format!("{first}\nError opening output file {url}.") };
    if cl.global_flag("n") {
        return Err(refuse(format!("File '{url}' already exists. Exiting.")));
    }
    if cl.global("stdin") == Some("0") {
        return Err(refuse(format!("File '{url}' already exists. Exiting.")));
    }
    // ffmpeg asks on stderr and reads the answer from standard input, whatever that is
    // (`echo y | ffmpeg ...` works; nothing to read means no).
    use std::io::Write;
    eprint!("File '{url}' already exists. Overwrite? [y/N] ");
    let _ = std::io::stderr().flush();
    let mut line = String::new();
    let _ = std::io::stdin().read_line(&mut line);
    if line.trim_start().starts_with(['y', 'Y']) {
        return Ok(());
    }
    Err(refuse(String::from("Not overwriting - exiting")))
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
///
/// On failure `shared.failure` holds what ffmpeg would print and its exit status (see
/// [`crate::fail`]); the returned error is the cause in our own words.
pub fn run(cl: &CommandLine, reg: &'static Registry, shared: Arc<Shared>) -> Result<Summary> {
    use crate::fail::Failure;
    let started = Instant::now();
    warn_not_implemented(cl);
    crate::debug_ts::set(cl.global_flag("debug_ts"));
    // Options that are passed on to demuxers, muxers and codecs: remember which of them
    // anybody looks at, to say so when one is not used (ffmpeg warns as well: "has not
    // been used for any stream").
    let mut passed: Vec<String> = Vec::new();
    for (files, known) in [(&cl.inputs, INPUT_KNOWN), (&cl.outputs, OUTPUT_KNOWN)] {
        for o in files.iter().flat_map(|f| f.opts.iter()) {
            if !known.contains(&o.name.as_str()) && !passed.contains(&o.name) {
                passed.push(o.name.clone());
            }
        }
    }
    fffmpeg_core::options::watch_options(&passed);
    let mut inputs = Vec::new();
    for (i, fo) in cl.inputs.iter().enumerate() {
        let inp = open_input(reg, fo, i, cl.global_flag("copyts"), cl.global_flag("start_at_zero")).map_err(|e| {
            shared.give_up(Failure::open_input(i, &fo.url, &e));
            e
        })?;
        // PCM without a channel mask (plain WAV, raw samples): ffmpeg says which layout it assumes
        for st in &inp.streams {
            let p = &st.params;
            if p.media_type == MediaType::Audio
                && p.channel_mask == 0
                && (1..=8).contains(&p.channels)
                && p.codec_id.name().starts_with("pcm_")
                // (a filter graph as input states its layout)
                && fo.get("f") != Some("lavfi")
            {
                log_warn!(
                    "{} Guessed Channel Layout: {}",
                    crate::fail::ctx(&format!("aist#{i}:{}/{}", st.index, p.codec_id.name())),
                    crate::probe::info::default_layout(p.channels)
                );
            }
        }
        if crate::log::enabled(crate::log::INFO) {
            crate::log::raw(crate::log::INFO, &crate::probe::dump_input(i, &inp.url, inp.format, inp.demuxer.as_ref()));
        }
        dump_attachments(&inp, i, cl).map_err(|f| {
            shared.give_up(f);
            Error::arg("")
        })?;
        inputs.push(inp);
    }
    if cl.outputs.is_empty() {
        let e = Error::arg("At least one output file must be specified");
        shared.give_up(Failure { code: 1, text: e.to_string().trim_start_matches("invalid argument: ").to_string() });
        return Err(e);
    }
    let rates: Vec<Rational> =
        inputs.iter().flat_map(|i| &i.streams).filter(|s| s.params.is_video()).map(|s| s.params.frame_rate).collect();
    let expanded = crate::target::expand_targets(cl, &rates).map_err(|f| {
        let e = Error::arg(f.text.lines().next().unwrap_or("").to_string());
        shared.give_up(f);
        e
    })?;
    let cl = expanded.as_ref().unwrap_or(cl);
    let note = std::cell::RefCell::new(PlanNote::default());
    let plan = match build_plan(reg, cl, &inputs, &note) {
        Ok(p) => p,
        Err(e) => {
            shared.give_up(note.into_inner().failure(cl, &e));
            return Err(e);
        }
    };
    let dry_run = cl.global_flag("plan");
    let describes = |o: &OutputPlan| o.format.name == "rtp" && o.fo.get("f") != Some("fifo");
    if cl.global("sdp_file").is_some() && !dry_run && !plan.outputs.iter().any(describes) {
        // a description of RTP outputs, which there are none of
        let line = "No output streams in the SDP.";
        shared.give_up(Failure {
            code: 234,
            text: format!("{line}\n{} Error writing the SDP.", crate::fail::ctx("Scheduler")),
        });
        return Err(Error::arg(line));
    }
    for o in &plan.outputs {
        // The null muxer writes nowhere: its name (`-`, `/dev/null`, `NUL`) is never a file.
        if !dry_run && o.format.name != "null" {
            let same = |a: &str, b: &str| {
                let file = |u: &str| std::fs::canonicalize(u.strip_prefix("file:").unwrap_or(u)).ok();
                file(a).filter(|p| p.is_file()).is_some_and(|p| Some(p) == file(b))
            };
            let twin = cl.inputs.iter().position(|i| i.get("f") != Some("lavfi") && same(&i.url, &o.url));
            let checked = confirm_overwrite(&o.url, cl).and_then(|()| match twin {
                Some(i) => Err(Failure {
                    code: 234,
                    text: format!(
                        "Output {0} same as Input #{i} - exiting\nError opening output file {0}.\nError opening output \
                         files: Invalid argument",
                        o.url
                    ),
                }),
                None => Ok(()),
            });
            if let Err(f) = checked {
                let e = Error::arg(f.text.lines().next().unwrap_or("").to_string());
                shared.give_up(f);
                return Err(e);
            }
        }
    }
    // From here on a failure while setting up belongs to the output it happens in.
    let setup = std::cell::Cell::new(0usize);
    let formats: Vec<&str> = plan.outputs.iter().map(|o| o.format.name).collect();
    let r = run_plan(cl, reg, &shared, inputs, plan, started, &setup);
    if r.is_ok() && !dry_run {
        for name in fffmpeg_core::options::unread_options() {
            log_warn!(
                "Option '{name}' has not been used for any stream or file: nothing in this conversion takes it \
                 (it is an option of an encoder, decoder or format that is not in use, or one FFFmpeg does not \
                 implement). It is ignored."
            );
        }
    }
    fffmpeg_core::options::watch_options(&[]);
    if let Err(e) = &r {
        let lines: Vec<String> = match (e, crate::fail::detail(e)) {
            (_, Some(d)) => vec![d.to_string()],
            (Error::Io(_), None) => {
                let o = cl.outputs.get(setup.get());
                let fmt = o.and_then(|o| o.get("f").map(str::to_string)).unwrap_or_default();
                let name = match formats.get(setup.get()) {
                    _ if !fmt.is_empty() => format!("out#{}/{fmt}", setup.get()),
                    Some(f) => format!("out#{}/{f}", setup.get()),
                    None => format!("out#{}", setup.get()),
                };
                let c = crate::fail::ctx(&name);
                let mut lines: Vec<String> = crate::fail::io_detail(e, o.map_or("", |o| o.url.as_str()))
                    .map(|more| format!("{c} {more}"))
                    .into_iter()
                    .collect();
                lines.push(format!(
                    "{c} Error opening output {}: {}",
                    o.map_or("", |o| o.url.as_str()),
                    crate::fail::describe(e).0
                ));
                lines
            }
            _ => Vec::new(),
        };
        if setup.get() != usize::MAX {
            if let Some(o) = cl.outputs.get(setup.get()) {
                shared.give_up(Failure::open_output(&o.url, e, &lines, false));
            }
        }
    }
    r
}

/// `-c:v smart` of a concat list: the list goes over to cuts that are exact to the picture, and
/// its time line begins at zero, with the in point of its first file.
fn exact_lists(
    inputs: &mut [InputFile],
    outputs: &[OutputPlan],
) -> Result<Vec<Option<Vec<fffmpeg_core::traits::Part>>>> {
    let mut lists = Vec::new();
    for (f, inp) in inputs.iter_mut().enumerate() {
        let smart = |o: &OutputPlan| {
            o.streams.iter().any(|st| {
                st.media == MediaType::Video
                    && matches!(st.source, Source::Stream { file, .. } if file == f)
                    && o.fo.get_for("c", st.ident) == Some("smart")
            })
        };
        if inp.format.name != "concat" || !outputs.iter().any(smart) {
            lists.push(None);
            continue;
        }
        for name in ["ss", "sseof", "t", "to", "itsoffset", "itsscale", "stream_loop", "isync"] {
            if inp.opts.get(name).is_some() {
                return Err(Error::arg(format!(
                    "-{name} in front of a concat list does not go with -c:v smart, which cuts the files where the \
                     inpoint and outpoint lines of the list say."
                )));
            }
        }
        let parts = inp.demuxer.parts()?;
        (inp.ts_offset_us, inp.origin_us, inp.start_us) = (0, 0, 0);
        for s in &mut inp.streams {
            s.start_time = Some(0);
        }
        lists.push(Some(parts));
    }
    Ok(lists)
}

/// The cuts of `-c:v smart`, by output and output stream. What they refuse is refused before a file
/// is opened for writing.
fn smart_cuts(
    inputs: &[InputFile],
    outputs: &[OutputPlan],
    exact_parts: &[Option<Vec<fffmpeg_core::traits::Part>>],
) -> Result<HashMap<(usize, usize), crate::smart::Smart>> {
    let mut cuts = HashMap::new();
    for o in outputs {
        for (si, st) in o.streams.iter().enumerate() {
            let Source::Stream { file, stream } = st.source else { continue };
            if st.media != MediaType::Video || o.fo.get_for("c", st.ident) != Some("smart") {
                continue;
            }
            let src = &inputs[file].streams[stream];
            let max_frames = o.fo.get_for("frames", st.ident);
            let label = format!("[vost#{}:{si}/smart]", o.index);
            if max_frames.is_some() {
                return Err(Error::arg(format!(
                    "{label} -frames does not go with -c:v smart; give the end of the part with -t or -to."
                )));
            }
            let inp = &inputs[file];
            if o.fo.get_for("r", st.ident).is_some() || inp.opts.get("r").is_some() {
                return Err(Error::arg(format!(
                    "{label} -r does not go with -c:v smart, which keeps the times of the pictures."
                )));
            }
            let options = o.fo.private_options(OUTPUT_KNOWN, Some(st.ident));
            let filter = match o.fo.get_for("filter", st.ident).filter(|f| !f.trim().is_empty()) {
                Some(f) => {
                    let size = (src.params.width, src.params.height);
                    Some(crate::smart::range::RangeFilter::new(f, size, src.time_base, &label)?)
                }
                None => None,
            };
            let cut = match &exact_parts[file] {
                Some(parts) => {
                    if o.ss_us != 0 || o.end_us.is_some() {
                        return Err(Error::arg(format!(
                            "{label} -c:v smart cuts a concat list where its inpoint and outpoint lines say; \
                             -ss, -t and -to do not go with it."
                        )));
                    }
                    let mut join = crate::smart::join::SmartJoin::new(parts, stream, src.time_base, options, label)?;
                    join.set_filter(filter);
                    crate::smart::Smart::Join(Box::new(join))
                }
                None => {
                    let window = crate::smart::Window::new(inp.seeking, inp.cut_us, inp.end_us, o.ss_us, o.end_us);
                    crate::smart::Smart::cut(&src.params, src.time_base, options, window, label, filter)?
                }
            };
            cuts.insert((o.index, si), cut);
        }
    }
    Ok(cuts)
}

fn run_plan(
    cl: &CommandLine,
    reg: &'static Registry,
    shared: &Arc<Shared>,
    mut inputs: Vec<InputFile>,
    plan: Plan,
    started: Instant,
    setup: &std::cell::Cell<usize>,
) -> Result<Summary> {
    let dry_run = cl.global_flag("plan");
    let shared = shared.clone();
    let vstats_name = fffmpeg_core::timefmt::strftime_now("vstats_%H%M%S.log");
    let vstats_file = match cl.global("vstats_file") {
        None if cl.global_flag("vstats") => Some(vstats_name.as_str()),
        named => named,
    };
    if let Some(path) = vstats_file {
        *shared.vstats.lock().unwrap() = Some(std::fs::File::create(path)?);
    }
    let Plan { outputs, graphs } = plan;
    let threads_global: usize = cl.global("threads").and_then(|v| v.parse().ok()).unwrap_or(0);

    let exact_parts = exact_lists(&mut inputs, &outputs)?;
    let mut cuts = smart_cuts(&inputs, &outputs, &exact_parts)?;

    // Broadcast formats begin anywhere on their clock: time zero is where the first of the
    // streams that are used begins, not the first of all.
    for (f, inp) in inputs.iter_mut().enumerate() {
        if inp.start_us == 0 || !matches!(inp.format.name, "mpegts" | "mpeg" | "hls") {
            continue;
        }
        let in_graph = |s: usize| graphs.iter().any(|g| g.inputs.contains(&(f, s)));
        let copied = |s: usize| {
            let source = Source::Stream { file: f, stream: s };
            outputs.iter().any(|o| o.streams.iter().any(|st| st.source == source))
        };
        let first = (0..inp.streams.len())
            .filter(|&s| in_graph(s) || copied(s))
            .filter_map(|s| inp.streams[s].start_time.map(|v| rescale(v, inp.streams[s].time_base, Rational::MICROS)))
            .min();
        if let Some(first) = first {
            // (after a seek the position counts from the beginning of the file)
            if inp.ss_us == 0 {
                inp.ts_offset_us += inp.start_us - first;
            }
            inp.origin_us += first - inp.start_us;
        }
    }
    sync_inputs(cl, &mut inputs).map_err(|e| {
        let text = format!("{}\nError : Invalid argument", crate::fail::detail(&e).unwrap_or_default());
        shared.give_up(crate::fail::Failure { code: 234, text });
        e
    })?;

    // ---- channels ----
    let mut routes: Vec<Vec<Vec<Route>>> =
        inputs.iter().map(|i| (0..i.streams.len()).map(|_| Vec::new()).collect()).collect();
    // decoder sinks per input stream
    let mut dec_sinks: Vec<Vec<Vec<BatchTx<Frame>>>> =
        inputs.iter().map(|i| (0..i.streams.len()).map(|_| Vec::new()).collect()).collect();
    let mut handles = Vec::new();
    let mut mux_handles = Vec::new();

    // who has to wait for whom
    let mut balance = crate::balance::Plan::new(inputs.iter().map(source_kind).collect(), outputs.len());
    let graph_sources: Vec<usize> = graphs.iter().map(|_| balance.source()).collect();
    for g in &graphs {
        balance.join(g.inputs.iter().map(|(f, _)| *f));
    }
    for o in &outputs {
        for st in &o.streams {
            let of = match st.source {
                Source::Stream { file, .. } => vec![file],
                Source::Graph { graph, .. } => {
                    graphs[graph].inputs.iter().map(|(f, _)| *f).chain([graph_sources[graph]]).collect()
                }
                Source::File(_) => Vec::new(),
            };
            balance.stream(o.index, !matches!(st.media, MediaType::Video | MediaType::Audio), of);
        }
    }
    let sh = shared.clone();
    let balance = balance.finish(move || sh.stop.load(Ordering::Relaxed));

    // muxers
    let mut mux_tx: Vec<Sender<Batch<MuxMsg>>> = Vec::new();
    let mut out_stops: Vec<Arc<AtomicI64>> = Vec::new();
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
    let abort_on = |flag: &str| cl.globals("abort_on").iter().any(|v| v.split(['+', ',']).any(|f| f.trim() == flag));
    // Streams that end the output for the others: all of them with `-shortest`, and those
    // whose number of frames is limited (`-frames:v 10` keeps the audio of ten pictures).
    let limiting = |o: &OutputPlan| -> Vec<bool> {
        let several = o.streams.iter().filter(|s| s.media != MediaType::Attachment).count() > 1;
        let shortest = o.fo.flag("shortest");
        o.streams.iter().map(|s| shortest || (several && o.fo.get_for("frames", s.ident).is_some())).collect()
    };
    let limited = |o: &OutputPlan| limiting(o).contains(&true);
    let describes = |o: &&OutputPlan| o.format.name == "rtp" && o.fo.get("f") != Some("fifo");
    let sdp = Arc::new(Sdp {
        file: cl.global("sdp_file").map(str::to_string),
        parts: Mutex::new(outputs.iter().filter(describes).map(|o| (o.index, None)).collect()),
    });
    static RUNS: AtomicU64 = AtomicU64::new(0);
    let run = RUNS.fetch_add(1, Ordering::Relaxed);
    let requests_of = |output: usize| format!("{run}:{output}");
    for o in &outputs {
        setup.set(o.index);
        let (tx, rx) = batch_channel::<MuxMsg>(mux_cap);
        // the output takes nothing past this time (`-shortest`, `-fs`); i64::MAX = no limit
        let out_stop = Arc::new(AtomicI64::new(i64::MAX));
        let mut mopts = o.fo.private_options(OUTPUT_KNOWN, None);
        let prompt = mopts.get("fflags").is_some_and(|f| fffmpeg_core::options::flag_enabled(f, "flush_packets"));
        if take_fflags(&mut mopts, false) || o.fo.flag("bitexact") {
            // the muxers know the flag under its own name
            mopts.set("bitexact", "1");
        }
        if prompt && !mopts.contains("flush_packets") {
            mopts.set("flush_packets", "1");
        }
        if let (Some(us), false) =
            (mopts.get("max_delay").and_then(|v| v.parse::<f64>().ok()), mopts.contains("muxdelay"))
        {
            // libavformat's name for the same thing, in microseconds
            mopts.set("muxdelay", (us / 1e6).to_string());
        }
        if let Some(v) = o.fo.get("r") {
            if !mopts.contains("framerate") {
                mopts.set("framerate", v);
            }
        }
        // (whether MP4 may have boxes that are not in the standard)
        let dovi = |s: &OutStreamPlan| {
            s.encoder.is_none()
                && matches!(s.source, Source::Stream { file, stream }
                    if inputs[file].streams[stream].params.hdr.dovi.is_some())
        };
        if o.fo.get("strict").is_some_and(|v| matches!(v, "unofficial" | "experimental" | "-1" | "-2")) {
            mopts.set("strict", "unofficial");
        } else if o.format.name == "mp4" && o.streams.iter().any(dovi) {
            log_warn!("[mp4] Not writing 'dvcC'/'dvvC' box. Requires -strict unofficial.");
        }
        if o.format.name == "ffmetadata" {
            // ffmetadata writes chapter times in the unit of the container they come from.
            let src = match o.fo.get("map_chapters").and_then(|v| v.parse::<usize>().ok()) {
                Some(i) => inputs.get(i),
                None => inputs.iter().find(|inp| !inp.demuxer.chapters().is_empty()),
            };
            if src.is_some_and(|inp| matches!(inp.format.name, "matroska" | "webm")) {
                mopts.set("chapter_timebase_den", "1000000000");
            }
        }
        let bsf: Vec<Option<crate::bsf::Chain>> = o
            .streams
            .iter()
            .map(|s| {
                let spec = o.fo.get_for("bsf", s.ident)?;
                let chain = crate::bsf::Chain::parse(spec, s.codec_id, shows_packets(o.format.name)).ok()?;
                Some(chain).filter(|c| !c.is_empty())
            })
            .collect();
        for (chain, s) in bsf.iter().zip(&o.streams) {
            let Some(chain) = chain else { continue };
            mopts.set("bsf_applied", "1");
            let mp4_form = matches!(s.source, Source::Stream { file, stream }
                if fffmpeg_core::h26x::is_mp4_extradata(&inputs[file].streams[stream].params.extradata));
            if chain.rewrites_extradata(mp4_form) {
                mopts.set("bsf_extradata", "1");
            }
        }
        if takes_requests(o) {
            mopts.set(REQUESTS, requests_of(o.index));
        }
        let live = crate::segmux::fifo::wants_reconnect(o.format.name, &o.url, &mopts)?;
        let (muxer, meter) = if (live || o.fo.get("f") == Some("fifo")) && !dry_run {
            let m = crate::segmux::fifo::FifoMuxer::new(o.format, &o.url, &mopts, live)?;
            let meter = m.meter();
            (Box::new(m) as Box<dyn Muxer>, meter)
        } else {
            let mut output =
                if o.format.no_file || dry_run { Output::null(&o.url) } else { Output::create_with(&o.url, &mopts)? };
            let meter = output.meter();
            (crate::segmux::create_on(o.format, output, &mopts).map_err(|e| annotate(&o.url, e))?, meter)
        };
        // metadata
        let mut metadata = Metadata::new();
        let map_md = o.fo.get("map_metadata");
        let md_src: Option<usize> = match map_md {
            Some(v) => v.split(':').next().and_then(|s| s.parse::<i64>().ok()).and_then(|i| usize::try_from(i).ok()),
            None => Some(0),
        };
        if let Some(inp) = md_src.and_then(|i| inputs.get(i)) {
            // `-map_metadata N:s[:type][:index]` takes the tags of a stream (Ogg keeps its
            // comments there), anything else those of the file
            let stream_spec = map_md.and_then(|v| v.split_once(':')).map(|(_, r)| r).filter(|r| r.starts_with('s'));
            metadata = match stream_spec {
                Some(spec) => {
                    let mut parts = spec.split(':').skip(1);
                    let mut next = parts.next();
                    let media = next.filter(|p| p.len() == 1 && p.as_bytes()[0].is_ascii_alphabetic());
                    if media.is_some() {
                        next = parts.next();
                    }
                    let nth = next.and_then(|p| p.parse::<usize>().ok()).unwrap_or(0);
                    inp.streams
                        .iter()
                        .filter(|st| {
                            media.is_none_or(|m| m.eq_ignore_ascii_case(&st.media_type().letter().to_string()))
                        })
                        .nth(nth)
                        .map(|st| st.metadata.clone())
                        .unwrap_or_default()
                }
                None => inp.demuxer.metadata().clone(),
            };
            if map_md.is_none() {
                // copied unasked: the new file was not made when the old one was
                metadata.swap_remove("creation_time");
            }
        }
        for m in o.fo.all("metadata") {
            if m.spec.is_empty() || m.spec == "g" {
                if let Some((k, v)) = m.value.split_once('=') {
                    // in ffmpeg's dictionary order (tags are written in it)
                    if v.is_empty() {
                        metadata.swap_remove(k);
                    } else {
                        metadata.set_reordering(k, v);
                    }
                }
            }
        }
        if let Some(t) = o.fo.get("timestamp") {
            // `-timestamp now` or a date: the recording time of the file
            metadata.set("creation_time", if t == "now" { utc_now() } else { t.to_string() });
        }
        // The input's `encoder` tag is never carried over (ffmpeg drops it too).
        metadata.swap_remove("encoder");
        // `-bitexact` and `-fflags +bitexact` keep the muxer from naming itself
        let fflags_bitexact = mopts.get("bitexact") == Some("1");
        if !o.fo.flag("bitexact") && !fflags_bitexact {
            dict_set(&mut metadata, "encoder", &crate::ident());
        }
        if let Some(t) = metadata.get_ci("creation_time").map(str::to_string) {
            metadata.set_reordering("creation_time", t);
        }
        let mut chapters = match o.fo.get("map_chapters").and_then(|v| v.parse::<i64>().ok()) {
            Some(i) if i < 0 => Vec::new(),
            Some(i) => inputs.get(i as usize).map(|inp| cut_chapters(inp, o)).unwrap_or_default(),
            None => inputs
                .iter()
                .find(|inp| !inp.demuxer.chapters().is_empty())
                .map(|inp| cut_chapters(inp, o))
                .unwrap_or_default(),
        };
        for m in o.fo.all("metadata") {
            // `-metadata:c:0 title=...`: a tag of one chapter
            let index = m.spec.strip_prefix("c:").and_then(|i| i.parse::<usize>().ok());
            let Some(chapter) = index.and_then(|i| chapters.get_mut(i)) else { continue };
            match m.value.split_once('=') {
                Some((k, v)) if k.eq_ignore_ascii_case("title") => chapter.title = v.to_string(),
                _ => log_warn!("-metadata:{} {}: chapters only have a title here; ignored.", m.spec, m.value),
            }
        }
        let sparse: Vec<bool> =
            o.streams.iter().map(|s| !matches!(s.media, MediaType::Video | MediaType::Audio)).collect();
        mux_jobs.push((
            MuxJob {
                balance: balance.clone(),
                max_delta: number(&o.fo, "max_interleave_delta", None)?.unwrap_or(10_000_000),
                queue_limits: o
                    .streams
                    .iter()
                    .map(|s| {
                        let of = |name| number(&o.fo, name, Some(s.ident)).map(|v| v.map(|v| v as usize));
                        let bytes = of("muxing_queue_data_threshold")?.unwrap_or(50 << 20);
                        Ok(of("max_muxing_queue_size")?.map(|n| (n, bytes)))
                    })
                    .collect::<Result<_>>()?,
                sdp: describes(&o).then(|| sdp.clone()),
                url: o.url.clone(),
                index: o.index,
                format_name: o.format.name,
                muxer,
                nstreams: o.streams.len(),
                metadata,
                chapters,
                shortest: limited(o),
                limiting: limiting(o),
                sparse,
                copied: o.streams.iter().map(|s| s.encoder.is_none()).collect(),
                bsf,
                labels: o
                    .streams
                    .iter()
                    .enumerate()
                    .map(|(i, s)| {
                        let codec = s.encoder.map_or("copy", |e| e.name);
                        format!("{}ost#{}:{i}/{codec}", s.media.letter(), o.index)
                    })
                    .collect(),
                video_stream: o.streams.iter().position(|s| s.media == MediaType::Video),
                // `dash` keeps timestamps below zero (edit lists); `segment`, `hls` and `tee` move
                // them in the time bases of the formats they write. The checksum muxers print
                // timestamps as they come (ffmpeg does not shift them).
                allow_negative_ts: matches!(
                    o.format.name,
                    "mp4"
                        | "ogg"
                        | "oga" | "ogv" | "spx" | "opus"
                        | "lrc"
                        // (Matroska moves a negative start to zero itself, in whole ticks)
                        | "matroska"
                        | "webm"
                        | "mov"
                        | "ipod"
                        | "3gp"
                        | "3g2"
                        | "psp"
                        | "ismv"
                        | "dash"
                        | "tee"
                        | "segment"
                        | "hls"
                        // (its clock has no beginning, and outputs that belong together may
                        // not be shifted one by one)
                        | "rtp"
                        | "framecrc"
                        | "framemd5"
                        | "framehash"
                        | "null"
                        | "hash"
                        | "md5"
                        | "crc"
                        | "streamhash"
                ),
                shift: match o.fo.get("avoid_negative_ts") {
                    Some("make_zero" | "2") => TsShift::MakeZero,
                    Some("make_non_negative" | "1") => TsShift::NonNegative,
                    Some("disabled" | "0") => TsShift::Disabled,
                    // no edit list to hold what lies in front of zero
                    _ if matches!(o.format.name, "mp4" | "mov" | "ipod" | "3gp" | "3g2")
                        && o.fo.get("use_editlist") == Some("0") =>
                    {
                        TsShift::NonNegative
                    }
                    _ => TsShift::Auto,
                },
                ts_offset_us: time_opt(&o.fo, "output_ts_offset")?.unwrap_or(0),
                pts_only: matches!(o.format.name, "matroska" | "webm"),
                primary: o.index == 0,
                out_stop: out_stop.clone(),
                size_limit: o.fo.get("fs").and_then(parse_size),
                meter,
                abort_empty: abort_on("empty_output"),
                abort_empty_stream: abort_on("empty_output_stream"),
            },
            rx,
        ));
        mux_tx.push(tx);
        out_stops.push(out_stop);
    }

    // The stream an output of a simple graph is made of; what comes out of a
    // `-filter_complex` belongs to none.
    let graph_origin: Vec<Option<(usize, usize)>> =
        graphs.iter().map(|g| if g.complex { None } else { g.inputs.first().copied() }).collect();

    // per output stream metadata / disposition helpers
    let stream_meta =
        |o: &OutputPlan, st: &OutStreamPlan, src: Option<&Stream>| -> (Metadata, fffmpeg_core::Disposition) {
            let mut md = src.map(|s| s.metadata.clone()).unwrap_or_default();
            md.swap_remove("creation_time");
            let mut disp = match st.source {
                Source::Graph { graph, .. } if graph_origin[graph].is_none() => Default::default(),
                _ => src.map(|s| s.disposition).unwrap_or_default(),
            };
            if o.fo.get("map_metadata").is_some_and(|v| v.starts_with('-'))
                || matches!(st.source, Source::Graph { graph, .. } if graph_origin[graph].is_none())
            {
                md = Metadata::new();
            }
            let encoder = st.encoder.map(|e| e.name).or(st.sub_from.map(|_| st.codec_id.name()));
            if encoder.is_some() {
                md.remove("encoder");
            }
            for m in o.fo.all("metadata") {
                if let Some(spec) = m.spec.strip_prefix("s") {
                    let spec = spec.trim_start_matches(':');
                    if spec_matches(spec, st.ident) {
                        if let Some((k, v)) = m.value.split_once('=') {
                            // `rotate` is a tag like any other to ffmpeg 8 and turns nothing; in
                            // lower case it stands for the display matrix here
                            let k = match k.eq_ignore_ascii_case("rotate") {
                                true if md.get("rotate").is_some() => continue,
                                true => "ROTATE",
                                false => k,
                            };
                            if v.is_empty() {
                                md.remove(k);
                            } else {
                                md.set(k, v);
                            }
                        }
                    }
                }
            }
            if let Some(name) = encoder.filter(|_| md.get_ci("encoder").is_none()) {
                let bitexact = o.fo.flag("bitexact")
                    || ["flags", "fflags"]
                        .iter()
                        .any(|f| o.fo.get_for(f, st.ident).is_some_and(|v| v.contains("+bitexact")));
                let program = if bitexact { String::from("FFFmpeg") } else { crate::ident() };
                md.set("encoder", format!("{program} {name}"));
            }
            if let Some(d) = o.fo.get_for("disposition", st.ident) {
                // `+flag` / `-flag` change what the source has, `flag+flag` replaces it
                if !d.starts_with(['+', '-']) {
                    disp = Default::default();
                }
                let mut rest = d;
                while !rest.is_empty() {
                    let on = !rest.starts_with('-');
                    rest = rest.trim_start_matches(['+', '-']);
                    let end = rest.find(['+', '-']).unwrap_or(rest.len());
                    disp.set(&rest[..end], on);
                    rest = &rest[end..];
                }
            } else if o.fo.all("disposition").is_empty() && !disp.default && !disp.attached_pic {
                // Of several streams of a kind of which none is marked, the first one is.
                let source = |s: &OutStreamPlan| match s.source {
                    Source::Stream { file, stream } => inputs[file].streams[stream].disposition,
                    Source::Graph { graph, .. } => graph_origin[graph]
                        .map(|(f, i): (usize, usize)| inputs[f].streams[i].disposition)
                        .unwrap_or_default(),
                    Source::File(_) => Default::default(),
                };
                let mut same = o.streams.iter().filter(|s| s.media == st.media);
                let first = same.clone().find(|s| !source(s).attached_pic);
                disp.default = same.clone().count() > 1
                    && !same.any(|s| source(s).default)
                    && first.is_some_and(|f| std::ptr::eq(f, st));
            }
            (md, disp)
        };

    // A live stream runs for days and only has to keep up with the clock: it gets by with
    // less memory. (Files are not treated like that: on a busy machine it cost 1080p
    // transcodes some percent of their speed.)
    let live = inputs.iter().any(|i| i.readrate > 0.0)
        || outputs.iter().any(|o| {
            ["rtmp://", "rtmps://", "srt://", "rtsp://", "rtsps://", "rtp://", "icecast://"]
                .iter()
                .any(|s| o.url.contains(s))
                || o.format.name == "whip"
        });
    // Pictures that go from the decoder to libx264 as they are: decoding takes a small part
    // of the time encoding does, so half of the threads keep up, and every thread less is a
    // picture and its working memory less.
    let slow_consumers = |at: (usize, usize)| {
        let mut to = graphs.iter().filter(|g| g.inputs.contains(&at)).peekable();
        to.peek().is_some()
            && to.all(|g| {
                let x264 = |&(o, s): &(usize, usize)| {
                    let st = &outputs[o].streams[s];
                    // (the fastest presets take not much longer than decoding)
                    let fast = matches!(outputs[o].fo.get_for("preset", st.ident), Some("ultrafast" | "superfast"));
                    st.encoder.is_some_and(|e| e.name == "libx264") && !fast
                };
                !g.complex && g.desc == "null" && g.outputs.iter().all(|t| t.as_ref().is_some_and(x264))
            })
    };
    let half_threads: Vec<Vec<bool>> = inputs
        .iter()
        .enumerate()
        .map(|(f, i)| {
            let h264 = |s: usize| i.streams[s].params.codec_id == CodecId::H264;
            (0..i.streams.len()).map(|s| live && h264(s) && slow_consumers((f, s))).collect()
        })
        .collect();

    // ---- graph plumbing ----
    let mut graph_jobs: Vec<GraphJob> = Vec::new();
    let mut enc_rx: Vec<Vec<Option<BatchRx<EncMsg>>>> = Vec::new();
    // remember which input stream is the (single) source of each graph for metadata
    // How many encoders that take longer than a decoder a stream goes to, as it is.
    let mut held_back: HashMap<(usize, usize), usize> = HashMap::new();
    let mut graph_src: Vec<Option<(usize, usize)>> = Vec::new();
    // Input streams whose decoder is to pass on how the pictures were coded: an encoder
    // asked for it (`-guided`) and gets the pictures as they are decoded.
    let mut guiding: std::collections::HashSet<(usize, usize)> = std::collections::HashSet::new();
    for gp in graphs {
        let GraphPlan { mut graph, complex, desc, inputs: g_inputs, outputs: g_outputs, .. } = gp;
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
            if enc.id == CodecId::H264 && to_browsers(o) && accept.contains(&PixelFormat::Yuv420p) {
                // Browsers play neither High 10 nor High 4:2:2, whatever the source is.
                accept = vec![PixelFormat::Yuv420p];
            }
            if let Some(name) = o.fo.get_for("pix_fmt", st.ident) {
                let (fmt, full) = PixelFormat::parse(if enc.id == CodecId::Png { big_endian(name) } else { name })
                    .ok_or_else(|| Error::arg(format!("unknown pixel format '{name}'")))?;
                graph.outputs[pad].full_range = full;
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
            let asked = o.fo.get_for("color_range", st.ident).and_then(ColorRange::parse);
            if asked == Some(ColorRange::Full) {
                graph.outputs[pad].full_range = true;
            }
            // (what these write has no mark for full range)
            graph.outputs[pad].limited_range = asked == Some(ColorRange::Limited)
                || matches!(enc.id, CodecId::Ffv1 | CodecId::Mpeg1Video | CodecId::Mpeg2Video);
            graph.outputs[pad].full_range &= !graph.outputs[pad].limited_range;
            if !accept.is_empty() {
                graph.outputs[pad].accept = Some(accept);
            }
        }
        // Pictures wait in front of the filters and behind them.
        let picture = |p: &fffmpeg_core::CodecParameters| p.width * p.height * 3 / 2;
        let biggest = g_inputs.iter().map(|&(f, s)| picture(&inputs[f].streams[s].params)).max().unwrap_or(0);
        let pictures = (QUEUE_BYTES / biggest.max(1)).clamp(2, 8);
        let most = if live { (LIVE_QUEUE_BYTES / biggest.max(1)).clamp(3, 8) } else { 8 };
        let mut in_rx = Vec::new();
        let mut in_streams = Vec::new();
        for &(f, s) in &g_inputs {
            let video = inputs[f].streams[s].media_type() == MediaType::Video;
            let (tx, rx) = if video {
                picture_channel(pictures, most)
            } else {
                // blocks of samples, of all channels
                let block = AUDIO_BLOCK * 4 * inputs[f].streams[s].params.channels.max(1) as usize;
                let blocks = (QUEUE_BYTES / block).clamp(4, 32);
                picture_channel(blocks, blocks)
            };
            dec_sinks[f][s].push(tx);
            in_rx.push(rx);
            in_streams.push(inputs[f].streams[s].clone());
        }
        let mut out_tx = Vec::new();
        let mut rxs = Vec::new();
        for _ in 0..g_outputs.len() {
            let (tx, rx) = picture_channel(pictures, most);
            out_tx.push(tx);
            rxs.push(Some(rx));
        }
        graph_src.push(if g_inputs.len() == 1 { Some(g_inputs[0]) } else { None });
        enc_rx.push(rxs);
        let out_fmts = vec![None; out_tx.len()];
        let given = |v: Option<&str>| v.is_none_or(|v| v.trim() != "0");
        let raw = g_outputs
            .iter()
            .flatten()
            .all(|&(oi, si)| outputs[oi].streams[si].encoder.is_some_and(|e| e.name == "rawvideo"));
        let reinit = g_inputs
            .iter()
            .map(|&(f, s)| !raw || given(inputs[f].opts.get_for("reinit_filter", ident_of(&inputs[f].streams, s))))
            .collect();
        let autoscale = g_outputs
            .iter()
            .map(|t| {
                let Some((oi, si)) = *t else { return true };
                let st = &outputs[oi].streams[si];
                let on = given(outputs[oi].fo.get_for("autoscale", st.ident));
                let raw = st.encoder.is_some_and(|e| e.name == "rawvideo");
                if !on && !raw {
                    log_warn!(
                        "-noautoscale: only raw video can change its size on the way; the pictures of stream #{oi}:{si} \
                         are scaled to the size of the first one."
                    );
                }
                on || !raw
            })
            .collect();
        graph_jobs.push(GraphJob {
            source: graph_sources[graph_jobs.len()],
            reinit,
            autoscale,
            reg,
            graph,
            complex,
            desc,
            in_streams,
            in_ids: g_inputs.clone(),
            in_rx,
            out_tx,
            out_fmts,
        });
    }

    // ---- output streams: encoders and copy routes ----
    // `(input file, stream)` of the decoders whose pictures nobody reads.
    let mut drop_pictures: Vec<(usize, usize)> = Vec::new();
    let mut primary_video_assigned = false;
    let mut outboxes: Vec<Vec<Option<SharedOutbox>>> = inputs.iter().map(|_| vec![None; outputs.len()]).collect();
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
                    } else if inputs[file].format.name != o.format.name
                        && !matches!(o.format.name, "avi" | "asf" | "asf_stream")
                    {
                        // (those three keep a tag that means the same codec to them)
                        params.codec_tag = 0;
                    }
                    if let Some(a) = o.fo.get_for("aspect", st.ident).filter(|_| params.is_video()) {
                        let dar = aspect_ratio(a)?;
                        params.sar =
                            Rational::new(dar.num * params.height as i64, dar.den * params.width as i64).reduced();
                    }
                    if o.format.name == "f4v" || (inputs[file].format.name == "concat" && o.format.name != "mp3") {
                        // The first moves everything up to zero, the second (as in ffmpeg)
                        // does not know: what primes the decoder is written like the rest.
                        // (The delay field of an MP3 file is filled all the same.)
                        params.initial_padding = 0;
                    }
                    let smart = cuts.remove(&(o.index, si));
                    if let Some(cut) = &smart {
                        params.extradata = cut.extradata().to_vec();
                    }
                    let mut out_st = Stream::new(si, params, src.time_base);
                    out_st.metadata = md;
                    out_st.disposition = disp;
                    out_st.duration = src.duration;
                    out_st.nb_frames = src.nb_frames;
                    let _ = tx.send(Batch::One(MuxMsg::Ready(si, Box::new(out_st))));
                    let tx = outboxes[file][o.index]
                        .get_or_insert_with(|| {
                            let quick = source_kind(&inputs[file]) == crate::balance::Kind::File
                                && !fffmpeg_core::io::is_network_url(&inputs[file].url);
                            Arc::new(Mutex::new(Outbox::new(tx, !quick)))
                        })
                        .clone();
                    routes[file][stream].push(Route::Copy(Box::new(CopyRoute {
                        tx,
                        out_index: si,
                        ss_us: o.ss_us,
                        end_us: o.end_us,
                        need_key: st.media == MediaType::Video && !o.fo.flag("copyinkf"),
                        out_ss: o.ss_us > 0,
                        cut_prior: o.fo.get("copypriorss") == Some("0"),
                        started: false,
                        out_stop: out_stops[o.index].clone(),
                        max_frames,
                        count: 0,
                        sub: st.sub_from.map(|f| (f, st.codec_id)),
                        sub_counter: 0,
                        fix_sub: st.sub_from.is_some() && inputs[file].opts.flag("fix_sub_duration"),
                        held: None,
                        skip: if matches!(o.format.name, "framecrc" | "framehash" | "framemd5")
                            && inputs[file].ss_us <= 0
                        {
                            src.params.initial_padding
                        } else {
                            0
                        },
                        skip_hides: matches!(inputs[file].format.name, "mp4" | "mov"),
                        bare_aac: src.params.codec_id == CodecId::Aac
                            && !src.params.extradata.is_empty()
                            && !matches!(o.format.name, "adts" | "mpegts" | "hls" | "segment" | "tee"),
                        smart,
                        smart_shift: (!matches!(
                            o.format.name,
                            "mp4" | "mov" | "ipod" | "3gp" | "3g2" | "psp" | "f4v" | "ismv"
                        ))
                        .then_some(0),
                    })));
                }
                Source::File(n) => {
                    let (name, data) = &o.attachments[n];
                    let mut params = CodecParameters::new(CodecId::Unknown);
                    params.media_type = MediaType::Attachment;
                    params.extradata = data.clone();
                    let mut out_st = Stream::new(si, params, Rational::MICROS);
                    out_st.metadata.set("filename", name.clone());
                    for (k, v) in stream_meta(o, st, None).0.iter() {
                        out_st.metadata.set(k, v);
                    }
                    let _ = tx.send(Batch::One(MuxMsg::Ready(si, Box::new(out_st))));
                    let _ = tx.send(Batch::One(MuxMsg::End(si, None)));
                }
                Source::Graph { graph, pad } => {
                    setup.set(o.index);
                    let enc = st.encoder.expect("graph outputs are always encoded");
                    let src = graph_src[graph].map(|(f, s)| &inputs[f].streams[s]);
                    let (mut md, disp) = stream_meta(o, st, src);
                    // An encoded stream carries no rotation: either the picture has been turned
                    // upright, or (`-noautorotate`) ffmpeg 8 encodes it as it is stored and
                    // leaves the display matrix behind.
                    md.remove("rotate");
                    let mut options = o.fo.private_options(OUTPUT_KNOWN, Some(st.ident));
                    if st.media == MediaType::Video && options.get("pass").is_some() && options.get("stats").is_none() {
                        // ffmpeg's name for the statistics of a two-pass encode
                        let prefix = o.fo.get_for("passlogfile", st.ident).unwrap_or("ffmpeg2pass");
                        options.set("stats", format!("{prefix}-{si}.log"));
                    }
                    if let Some(at) = o.fo.get_for("chroma_sample_location", st.ident).filter(|_| enc.name == "libx264")
                    {
                        options.set("chroma_sample_location", at);
                    }
                    if let Some(q) = o.fo.get_for_default("q", st.ident, MediaType::Video) {
                        options.set("q", q);
                    }
                    if st.media == MediaType::Video && takes_requests(o) {
                        options.set(REQUESTS, requests_of(o.index));
                        // WebRTC has no B pictures (ffmpeg wants to be told so)
                        let said = ["x264-params", "x264opts"].iter().filter_map(|k| options.get(k));
                        let said = options.contains("bf") || said.into_iter().any(|p| p.contains("bframes"));
                        if o.format.name == "whip" && !said {
                            options.set("bf", "0");
                        }
                    }
                    let bit_rate =
                        o.fo.get_for_default("b", st.ident, MediaType::Video)
                            .map(|v| parse_size(v).ok_or_else(|| Error::arg(format!("invalid bitrate '{v}'"))))
                            .transpose()?
                            .unwrap_or(0);
                    if takes_requests(o) && o.format.name != "rtsp" {
                        options.set(WISHES, requests_of(o.index));
                        // libx264 can change its rate later only if it has a buffer from the
                        // beginning. This one is so large that nothing else comes of it.
                        let said =
                            ["maxrate", "bufsize", "x264-params", "x264opts"].iter().any(|k| options.contains(k));
                        if enc.name == "libx264" && bit_rate > 0 && !said {
                            options.set("maxrate", bit_rate.saturating_mul(4).to_string());
                            options.set("bufsize", bit_rate.saturating_mul(8).to_string());
                        }
                    }
                    if enc.name.ends_with("_videotoolbox") && o.fo.get_for("c", st.ident) != Some(enc.name) {
                        // Asked for as `libx265` or `hevc`: the defaults are those of a software
                        // encoder, constant quality among them, not VideoToolbox's.
                        if bit_rate == 0
                            && !["q", "crf", "constant_quality", "global_quality"].iter().any(|n| options.contains(n))
                        {
                            options.set("crf", "23");
                        }
                        for (name, value) in [("g", "250"), ("bf", "2")] {
                            if options.get(name).is_none() {
                                options.set(name, value);
                            }
                        }
                    }
                    if enc.name == "aac_at" && o.fo.get_for("c", st.ident) != Some(enc.name) {
                        // The choice of this build, not of the user: the rate is that of `aac`.
                        options.set("by_default", "1");
                    }
                    if enc.name == "flac" && o.fo.get_for("strict", st.ident).is_some_and(is_experimental) {
                        // FLAC of 32 bits; what is known to have no more than 24 stays at that
                        options.set("strict", "experimental");
                        let bits = src
                            .filter(|_| graph_jobs[graph].graph.keeps_samples())
                            .filter(|s| s.params.codec_id.is_pcm() || s.params.codec_id == CodecId::Flac)
                            .map_or(0, |s| s.params.bits_per_sample);
                        if options.get("bits_per_raw_sample").is_none() && bits > 16 {
                            options.set("bits_per_raw_sample", bits.to_string());
                        }
                    }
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
                    if matches!(o.format.name, "yuv4mpegpipe" | "rawvideo")
                        && enc.name == "rawvideo"
                        && o.streams.len() == 1
                    {
                        options.set("split", "1");
                    }
                    if graph_jobs[graph].graph.only_formats() && holds_back(enc.name, options.get("preset")) {
                        if let Some(src) = graph_src[graph] {
                            *held_back.entry(src).or_insert(0) += 1;
                        }
                    }
                    // The hints of the source stream are about its pictures: a filter that makes
                    // others of them (another size, another time, other content) ends that.
                    if enc.name == "libfffh264"
                        && options.get("guided").is_some_and(|v| !matches!(v, "0" | "off"))
                        && graph_jobs[graph].graph.only_formats()
                    {
                        if let Some(src) = graph_src[graph] {
                            guiding.insert(src);
                        }
                    }
                    let mut tx = BatchTx::new(tx);
                    // When this encoder is all that a decoder works for, and the graph in
                    // between only passes frames on, the pictures are dropped at the decoder
                    // (`DecJob::drop_pictures`) and what is left of the frames travels in groups.
                    if discard
                        && max_frames.is_none()
                        && !options.contains("chunks")
                        && graph_jobs[graph].graph.is_passthrough()
                    {
                        let (f, s) = graph_jobs[graph].in_ids[0];
                        if dec_sinks[f][s].len() == 1 {
                            drop_pictures.push((f, s));
                            dec_sinks[f][s][0].limit = BATCH;
                            graph_jobs[graph].out_tx[pad].limit = BATCH;
                            tx.limit = BATCH;
                        }
                    }
                    let job = EncJob {
                        drop_threshold: cl
                            .global("frame_drop_threshold")
                            .and_then(|v| v.trim().parse().ok())
                            .unwrap_or(0.0),
                        label: format!("out#{}:{}/{}", o.index, si, enc.name),
                        file_index: o.index,
                        vstats: st.media == MediaType::Video && vstats_file.is_some(),
                        out_index: si,
                        media: st.media,
                        desc: enc,
                        global_header: o.format.global_header,
                        options,
                        bit_rate,
                        forced_rate,
                        force_fps: o.fo.get_for("force_fps", st.ident).is_some_and(|v| v != "0"),
                        max_rate: o.fo.get_for("fpsmax", st.ident).and_then(Rational::parse).filter(|r| r.is_valid()),
                        vsync: video_sync_mode(o, st.ident, forced_rate.is_some(), graph_src[graph], &inputs, cl)
                            .map_err(|e| match e {
                                Error::InvalidArgument(m) => Error::arg(format!(
                                    "{} {m}",
                                    crate::fail::ctx(&format!("vost#{}:{}/{}", o.index, si, enc.name))
                                )),
                                e => e,
                            })?,
                        enc_tb: encoder_time_base(o, st.ident, enc.name, si, src)?,
                        src_rate: src.map(|s| s.clock_rate()).unwrap_or(Rational::ZERO),
                        sample_fmt_req,
                        ss_us: o.ss_us,
                        end_us: o.end_us,
                        max_frames,
                        metadata: md,
                        disposition: disp,
                        tag: o
                            .fo
                            .get_for("tag", st.ident)
                            .and_then(|t| <&[u8; 4]>::try_from(t.as_bytes()).ok())
                            .map_or(0, fffmpeg_core::fourcc),
                        per_frame: enc.id.is_pcm()
                            && (o.fo.get("fs").is_some()
                                || matches!(
                                    o.format.name,
                                    "framecrc" | "framemd5" | "framehash" | "matroska" | "nut" | "avi" | "flv" | "voc"
                                )),
                        signal_range: matches!(o.format.name, "matroska" | "webm" | "tee"),
                        threads,
                        primary_video,
                        shortest: limited(o),
                        out_stop: out_stops[o.index].clone(),
                        reg,
                    };
                    let mut rx = enc_rx[graph][pad].take().expect("graph output consumed twice");
                    // -frames: hand the frames over one by one, so that the filters see
                    // exactly one frame more than is encoded, like ffmpeg's (what
                    // `metadata=print`, `showinfo` ... print depends on it)
                    if max_frames.is_some() {
                        let (gtx, grx) = batch_channel::<EncMsg>(0);
                        graph_jobs[graph].out_tx[pad] = BatchTx::new(gtx);
                        rx = grx;
                    }
                    let name = format!("enc:{}", job.label);
                    let _ = job.media;
                    handles.push(spawn(name, &shared, move |sh| run_encoder(job, rx, tx, sh)));
                }
            }
        }
    }
    drop(mux_tx);
    drop(outboxes);

    setup.set(usize::MAX);
    if let Some(o) = outputs.first() {
        if let Some(v) = o.streams.iter().find(|s| s.media == MediaType::Video) {
            shared.has_video.store(true, Ordering::Relaxed);
            shared.video_copy.store(v.encoder.is_none(), Ordering::Relaxed);
        }
    }
    let smart_files: Vec<String> = outputs
        .iter()
        .filter(|o| {
            o.streams.iter().any(|st| st.media == MediaType::Video && o.fo.get_for("c", st.ident) == Some("smart"))
        })
        .map(|o| crate::segmux::strip_file_url(&o.url).to_string())
        .collect();
    let first_output: Option<(String, &'static str)> = outputs.first().map(|o| (o.url.clone(), o.format.name));

    // True when every output asks for at most a few frames (`-frames:v 1` and friends).
    let few_frames = !cl.outputs.is_empty()
        && cl.outputs.iter().all(|o| {
            let limits = o.all("frames");
            !limits.is_empty() && limits.iter().all(|l| l.value.parse::<u64>().is_ok_and(|n| n <= 8))
        });

    // ---- print the plan ----
    if dry_run {
        // Dry run: show what would happen and stop (an FFFmpeg extension).
        print!("{}", describe_plan(reg, &inputs, &outputs, &graph_jobs, few_frames));
        // Encoder threads are already waiting for frames: tell them this is a deliberate stop.
        // They are not joined: nothing has been started that could feed them.
        shared.stop.store(true, Ordering::SeqCst);
        return Ok(Summary { frames: 0, bytes: 0, out_time_us: 0, elapsed: started.elapsed(), decode_errors: 0 });
    }

    if crate::log::enabled(crate::log::INFO) {
        crate::log::raw(crate::log::INFO, &describe_plan(reg, &inputs, &outputs, &graph_jobs, few_frames));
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
        let b = balance.clone();
        handles.push(spawn(name, &shared, move |sh| run_graph(job, &b, sh)));
    }
    for (f, inp) in inputs.iter().enumerate() {
        for (s, sinks) in dec_sinks[f].iter_mut().enumerate() {
            if sinks.is_empty() {
                continue;
            }
            let mut stream = inp.streams[s].clone();
            let audio_end = if inp.loops == 0 { stream_end(&stream, inp.ts_offset_us) } else { None };
            // A decoder drops the priming samples of the encoder at the start of its
            // stream, which behind a seek is somewhere else: the samples it would drop
            // are wanted, and those of a stream that is read from its start after all
            // lie before the seek point and go with everything else there.
            // (in MP4 the priming samples are before the time 0, and every seek passes over them or cuts them off)
            let before = inp.seeking && !inp.soft_seek && matches!(inp.format.name, "mp4" | "mov");
            if (inp.ss_us > 0 || before) && stream.media_type() == MediaType::Audio {
                let rate = Rational::new(1, stream.params.sample_rate.max(1) as i64);
                if before || rescale(inp.ss_us, Rational::MICROS, rate) >= stream.params.initial_padding as i64 {
                    stream.params.initial_padding = 0;
                }
            }
            // `-threads N` before `-i` applies to this input's decoders.
            let dec_threads: usize = inp.opts.get("threads").and_then(|v| v.parse().ok()).unwrap_or(threads_global);
            let few_frames = few_frames || stream.nb_frames == Some(1);
            // (the tiles of a picture are decoded next to each other)
            let tile = inp.grids.iter().any(|g| g.tiles.len() > 1 && g.tiles.iter().any(|t| t.0 == s));
            let dec_threads = match dec_threads {
                _ if tile => 1,
                0 if half_threads[f][s] => {
                    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
                    if cores > 2 {
                        (cores / 2).max(2)
                    } else {
                        0
                    }
                }
                n => n,
            };
            let mut dopts = inp.opts.private_options(INPUT_KNOWN, Some(ident_of(&inp.streams, s)));
            dopts.set("threads", dec_threads.to_string());
            // (all that the pictures are for takes longer than decoding them)
            if stream.params.codec_id == CodecId::Av1 && held_back.get(&(f, s)) == Some(&sinks.len()) {
                dopts.set("encoder_follows", "1");
            }
            if stream.params.codec_id == CodecId::H264 && guiding.contains(&(f, s)) {
                dopts.set("export_hints", "1");
            }
            if inp.key_only {
                // handled in front of the decoder
                let _ = dopts.get("skip_frame");
            }
            // Single-threaded software H.264 (OpenH264): decode closed GOPs on several cores.
            // The native "h264" decoder threads by frame itself and takes `threads` directly.
            let gop_parallel = |d: &fffmpeg_core::registry::CodecDesc| {
                dec_threads != 1 && !few_frames && crate::gopdec::is_supported(d.id) && d.name == "libopenh264"
            };
            // Packets of these codecs are independent: decode them on several cores, in order.
            let by_packet = |d: &fffmpeg_core::registry::CodecDesc| {
                dec_threads != 1
                    && crate::pardec::is_independent(d.id)
                    && !(few_frames && d.id == CodecId::ProRes)
                    && !d.name.contains("videotoolbox")
            };
            let dec = match inp.opts.get_for("c", ident_of(&inp.streams, s)) {
                Some(name) => {
                    let d = reg
                        .decoder_by_name(name)
                        .ok_or_else(|| Error::not_found(format!("unknown decoder '{name}'")))?;
                    if gop_parallel(d) {
                        crate::gopdec::GopParallelDecoder::new(d.decoder.unwrap(), &stream.params, &dopts, dec_threads)
                            .map(|p| Box::new(p) as Box<dyn Decoder>)
                    } else if by_packet(d) {
                        crate::pardec::ParallelDecoder::new(d.decoder.unwrap(), &stream.params, &dopts, dec_threads)
                            .map(|p| Box::new(p) as Box<dyn Decoder>)
                    } else {
                        (d.decoder.unwrap())(&stream.params, &dopts)
                    }
                }
                None => match default_decoder(reg, stream.params.codec_id, inp.opts.get("hwaccel")) {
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
                    Some(d) if by_packet(d) => {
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
            let no_lengths = match inp.format.name {
                "avi" => true,
                "concat" => matches!(
                    stream.params.codec_id,
                    CodecId::Png | CodecId::Mjpeg | CodecId::Bmp | CodecId::WebP | CodecId::Tiff
                ),
                _ => false,
            };
            let job = DecJob {
                label: format!("{}ist#{f}:{s}/{}", stream.media_type().letter(), stream.params.codec_id),
                stream,
                end_us: inp.end_us,
                trim_start: inp.seeking,
                cut_us: inp.cut_us,
                strict: cl.global_flag("xerror"),
                max_error_rate: cl.global("max_error_rate").and_then(|v| v.parse().ok()).unwrap_or(2.0 / 3.0),
                force_rate: inp.force_rate,
                no_lengths,
                audio_end,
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
        let b = balance.clone();
        handles.push(spawn(name, &shared, move |sh| run_demuxer(inp, r, &b, sh)));
    }

    crate::keys::watch(cl, &shared);

    // ---- wait, reporting progress ----
    // ffmpeg's rule: the periodic line needs `-stats` (on by default) and is logged at
    // "info", unless `-stats` was given explicitly, which prints it at any log level.
    // The last line is always logged at "info".
    let info = crate::log::enabled(crate::log::INFO);
    let stats_opt = cl.global("stats");
    let shown = crate::log::level() >= crate::log::INFO;
    let periodic = stats_opt.map_or(shown, |v| v != "0");
    let last_line = shown || stats_opt.is_some_and(|v| v != "0");
    let period = cl
        .global("stats_period")
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|v| *v > 0.0)
        .map_or(Duration::from_millis(500), Duration::from_secs_f64);
    let progress_url = cl.global("progress").map(str::to_string);
    let mut progress_out = match &progress_url {
        Some(u) => Some(Output::create(u)?),
        None => None,
    };
    let no_file = first_output.as_ref().is_some_and(|(_, format)| *format == "null");
    let mut last_print = Instant::now();
    drop(mux_alive_tx);
    loop {
        // Disconnects the moment the last muxer finishes; no polling delay at the end of a job.
        if mux_alive_rx.recv_timeout(Duration::from_millis(100).min(period))
            != Err(crossbeam_channel::RecvTimeoutError::Timeout)
        {
            break;
        }
        if last_print.elapsed() >= period {
            last_print = Instant::now();
            let r = Report::take(&shared, started.elapsed(), no_file.then_some(None));
            if periodic {
                eprint!("{}    \r", r.line(false));
            }
            if let Some(p) = &mut progress_out {
                let _ = p.write(r.block(false).as_bytes());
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
    let failed = shared.failed.load(Ordering::SeqCst);
    // The size ffmpeg reports at the end is the size of the file.
    let file_size = first_output.as_ref().and_then(|(url, format)| {
        if *format == "null" {
            return None;
        }
        let path = url.strip_prefix("file:").unwrap_or(url);
        std::fs::metadata(path).ok().filter(|m| m.is_file()).map(|m| m.len())
    });
    let r = Report::take(&shared, elapsed, if no_file { Some(None) } else { file_size.map(Some) });
    if info && !failed {
        if let Some((_, format)) = &first_output {
            crate::log::raw(
                crate::log::INFO,
                &format!("{} {}\n", crate::fail::ctx(&format!("out#0/{format}")), r.summary(*format == "null")),
            );
        }
    }
    if last_line && !failed {
        eprintln!("{}    ", r.line(true));
    }
    if !shown && info && !failed {
        crate::log::raw(crate::log::INFO, &format!("{}\n", r.line(true)));
    }
    if let Some(p) = &mut progress_out {
        let _ = p.write(r.block(true).as_bytes());
        let _ = p.flush();
    }
    if failed {
        let msg = shared.error.lock().unwrap().clone().unwrap_or_else(|| "unknown error".into());
        let code = shared.exit_code.load(Ordering::SeqCst);
        // What `-c:v smart` cannot cut may show only after the header is written: nobody can use that file.
        if msg.contains(" -c:v smart: ") {
            let begun = std::time::SystemTime::now().checked_sub(elapsed);
            for path in &smart_files {
                // (only what this run has written)
                let ours = |m: std::fs::Metadata| m.is_file() && m.modified().ok() >= begun;
                if std::fs::metadata(path).is_ok_and(ours) {
                    let _ = std::fs::remove_file(path);
                }
            }
        }
        shared.give_up(crate::fail::Failure {
            code: if code == 0 { 1 } else { code },
            // (a muxer that refuses its streams has said it all, as in ffmpeg)
            text: if msg.contains("Could not write header") {
                msg.clone()
            } else {
                format!("{msg}\nConversion failed!")
            },
        });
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

/// C's `%4.3g`: three significant digits, exponent form outside 1e-4..1e3.
fn fmt_g3(v: f64) -> String {
    if v == 0.0 || !v.is_finite() {
        return format!("{:>4}", if v == 0.0 { "0" } else { "inf" });
    }
    let mut exp = v.abs().log10().floor() as i32;
    // rounding to three digits may carry into the next decade
    let scaled = v.abs() / 10f64.powi(exp);
    if (scaled * 100.0).round() >= 1000.0 {
        exp += 1;
    }
    let text = if !(-4..3).contains(&exp) {
        let m = v / 10f64.powi(exp);
        let mut digits = format!("{m:.2}");
        if digits.contains('.') {
            digits = digits.trim_end_matches('0').trim_end_matches('.').to_string();
        }
        format!("{digits}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
    } else {
        let decimals = (2 - exp).max(0) as usize;
        let mut t = format!("{v:.decimals$}");
        if t.contains('.') {
            t = t.trim_end_matches('0').trim_end_matches('.').to_string();
        }
        t
    };
    format!("{text:>4}")
}

/// One progress report: the numbers behind ffmpeg's status line and its `-progress` block.
struct Report {
    video: bool,
    copy: bool,
    frames: u64,
    fps: f64,
    /// Bytes written; `None` when there is no file (the null muxer).
    size: Option<u64>,
    payload: [u64; 4],
    time_us: i64,
    dup: u64,
    drop: u64,
    elapsed: Duration,
}

impl Report {
    /// `file_size`: the size of the finished file; `Some(None)` when there is none (null muxer).
    fn take(shared: &Shared, elapsed: Duration, file_size: Option<Option<u64>>) -> Report {
        let frames = shared.frames.load(Ordering::Relaxed);
        let payload: [u64; 4] = std::array::from_fn(|i| shared.payload[i].load(Ordering::Relaxed));
        Report {
            video: shared.has_video.load(Ordering::Relaxed),
            copy: shared.video_copy.load(Ordering::Relaxed),
            frames,
            fps: frames as f64 / elapsed.as_secs_f64().max(1e-6),
            size: match file_size {
                Some(known) => known,
                None => Some(shared.bytes.load(Ordering::Relaxed)),
            },
            payload,
            time_us: shared.out_time_us.load(Ordering::Relaxed).max(0),
            dup: shared.dup_frames.load(Ordering::Relaxed),
            drop: shared.drop_frames.load(Ordering::Relaxed),
            elapsed,
        }
    }

    fn bitrate(&self) -> Option<f64> {
        match self.size {
            Some(bytes) if self.time_us > 0 => Some(bytes as f64 * 8.0 / (self.time_us as f64 / 1e6) / 1000.0),
            _ => None,
        }
    }

    fn speed(&self) -> String {
        let secs = self.elapsed.as_secs_f64();
        if secs <= 0.0 || self.time_us <= 0 {
            return String::from("N/A");
        }
        format!("{}x", fmt_g3(self.time_us as f64 / 1e6 / secs))
    }

    /// `frame=  100 fps=0.0 q=-1.0 Lsize=     883KiB time=00:00:04.00 bitrate=1807.7kbits/s speed=48.6x elapsed=0:00:00.08`
    fn line(&self, last: bool) -> String {
        let mut s = String::new();
        if self.video {
            let q = if self.copy || last { "-1.0" } else { "-0.0" };
            let decimals = usize::from(self.fps < 9.95);
            s.push_str(&format!("frame={:5} fps={:3.decimals$} q={q} ", self.frames, self.fps));
        }
        if last && self.video {
            s.push('L');
        }
        match self.size {
            Some(b) => s.push_str(&format!("size={:8.0}KiB time=", b as f64 / 1024.0)),
            None => s.push_str("size=N/A time="),
        }
        s.push_str(&format_time(self.time_us));
        match self.bitrate() {
            Some(b) => s.push_str(&format!(" bitrate={b:6.1}kbits/s")),
            None => s.push_str(" bitrate=N/A"),
        }
        if self.dup != 0 || self.drop != 0 {
            s.push_str(&format!(" dup={} drop={}", self.dup, self.drop));
        }
        let e = self.elapsed.as_micros() as u64 / 10_000;
        s.push_str(&format!(
            " speed={} elapsed={}:{:02}:{:02}.{:02}",
            self.speed(),
            e / 360_000,
            (e / 6000) % 60,
            (e / 100) % 60,
            e % 100
        ));
        s
    }

    /// The `key=value` block of `-progress`, with ffmpeg's keys in ffmpeg's order.
    fn block(&self, end: bool) -> String {
        let mut s = String::new();
        if self.video {
            s.push_str(&format!(
                "frame={}\nfps={:.2}\nstream_0_0_q={}\n",
                self.frames,
                self.fps,
                if self.copy || end { "-1.0" } else { "-0.0" }
            ));
        }
        match self.bitrate() {
            Some(b) => s.push_str(&format!("bitrate={b:6.1}kbits/s\n")),
            None => s.push_str("bitrate=N/A\n"),
        }
        match self.size {
            Some(b) => s.push_str(&format!("total_size={b}\n")),
            None => s.push_str("total_size=N/A\n"),
        }
        let t = self.time_us;
        // `out_time_ms` holds microseconds in ffmpeg as well; scripts rely on it.
        s.push_str(&format!(
            "out_time_us={t}\nout_time_ms={t}\nout_time={:02}:{:02}:{:02}.{:06}\ndup_frames={}\ndrop_frames={}\nspeed={}\nprogress={}\n",
            t / 3_600_000_000,
            (t / 60_000_000) % 60,
            (t / 1_000_000) % 60,
            t % 1_000_000,
            self.dup,
            self.drop,
            self.speed(),
            if end { "end" } else { "continue" }
        ));
        s
    }

    /// `video:816KiB audio:63KiB subtitle:0KiB other streams:0KiB global headers:0KiB muxing overhead: 0.447981%`
    fn summary(&self, no_file: bool) -> String {
        let [v, a, sub, other] = self.payload;
        let total = v + a + sub + other;
        let overhead = match self.size {
            Some(size) if !no_file && total > 0 && size >= total => {
                format!("{:.6}%", (size - total) as f64 * 100.0 / total as f64)
            }
            _ => String::from("unknown"),
        };
        let kib = |b: u64| (b as f64 / 1024.0).round() as u64;
        format!(
            "video:{}KiB audio:{}KiB subtitle:{}KiB other streams:{}KiB global headers:0KiB muxing overhead: {overhead}",
            kib(v),
            kib(a),
            kib(sub),
            kib(other)
        )
    }
}

/// The decoder for `id` when none is named: `-hwaccel none` keeps to software decoders,
/// `-hwaccel videotoolbox` / `auto` asks for the hardware one; without the option the
/// registry's order decides.
fn default_decoder<'a>(reg: &'a Registry, id: CodecId, hwaccel: Option<&str>) -> Option<&'a CodecDesc> {
    let is_hw = |c: &&CodecDesc| c.name.contains("videotoolbox");
    let all = || reg.codecs.iter().filter(move |c| c.id == id && c.decoder.is_some());
    match hwaccel {
        Some("none") => all().filter(|c| !is_hw(c)).max_by_key(|c| c.priority).or_else(|| reg.decoder(id)),
        Some(_) => all().filter(is_hw).max_by_key(|c| c.priority).or_else(|| reg.decoder(id)),
        None => reg.decoder(id),
    }
}

/// The "Stream mapping:" block, in ffmpeg's form: scripts read which stream went where,
/// and whether it was copied, from these lines.
fn describe_plan(
    reg: &Registry,
    inputs: &[InputFile],
    outputs: &[OutputPlan],
    graphs: &[GraphJob],
    few_frames: bool,
) -> String {
    // `codec (implementation)`; ffmpeg calls its own implementations "native"
    let named = |codec: CodecId, imp: &str| format!("{codec} ({})", if imp == codec.name() { "native" } else { imp });
    // the first and last filter of a description stand for its pads
    let filter_names = |desc: &str| -> (String, String) {
        let names: Vec<String> = desc
            .split([',', ';'])
            .map(|f| {
                let f = f.rsplit(']').find(|p| !p.trim().is_empty() && !p.contains('[')).unwrap_or(f);
                let f = f.split('[').next().unwrap_or(f).trim();
                f.split(['=', '@']).next().unwrap_or(f).trim().to_string()
            })
            .filter(|n| !n.is_empty())
            .collect();
        (names.first().cloned().unwrap_or_default(), names.last().cloned().unwrap_or_default())
    };
    let mut s = String::from("Stream mapping:\n");
    for g in graphs.iter().filter(|g| g.complex) {
        let (first, _) = filter_names(&g.desc);
        for &(f, i) in &g.in_ids {
            s.push_str(&format!("  Stream #{f}:{i} ({}) -> {first}:default\n", inputs[f].streams[i].params.codec_id));
        }
    }
    for o in outputs {
        for (si, st) in o.streams.iter().enumerate() {
            match st.source {
                Source::Stream { file, stream } => {
                    s.push_str(&format!("  Stream #{file}:{stream} -> #{}:{si} (copy)\n", o.index));
                }
                Source::File(n) => {
                    let name = &o.attachments[n].0;
                    s.push_str(&format!("  File {name} -> Stream #{}:{si}\n", o.index));
                }
                Source::Graph { graph, .. } => {
                    let enc = st.encoder.map_or_else(|| String::from("?"), |e| named(e.id, e.name));
                    let g = &graphs[graph];
                    if g.complex {
                        let (_, last) = filter_names(&g.desc);
                        let imp = st.encoder.map_or("?", |e| e.name);
                        s.push_str(&format!("  {last}:default -> Stream #{}:{si} ({imp})\n", o.index));
                    } else if let Some(&(f, i)) = g.in_ids.first() {
                        let (inp, stream) = (&inputs[f], &inputs[f].streams[i]);
                        let id = stream.params.codec_id;
                        let dec = match inp.opts.get_for("c", ident_of(&inp.streams, i)) {
                            Some(name) => reg.decoder_by_name(name),
                            // (a few frames are not worth a session of the hardware)
                            None if few_frames || stream.nb_frames == Some(1) => default_decoder(reg, id, Some("none")),
                            None => default_decoder(reg, id, inp.opts.get("hwaccel")),
                        };
                        s.push_str(&format!(
                            "  Stream #{f}:{i} -> #{}:{si} ({} -> {enc})\n",
                            o.index,
                            named(id, dec.map_or(id.name(), |d| d.name))
                        ));
                    }
                    if g.desc != "null" && g.desc != "anull" {
                        log_verbose!("  filters of #{}:{si}: {}", o.index, g.desc);
                    }
                }
            }
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoders_that_hold_a_decoder_back() {
        assert!(super::holds_back("libx264", None) && super::holds_back("libx264", Some("veryfast")));
        assert!(!super::holds_back("libx264", Some("ultrafast")) && !super::holds_back("rawvideo", None));
        assert!(super::holds_back("libsvtav1", Some("8")) && !super::holds_back("libsvtav1", Some("12")));
    }

    #[test]
    fn encoder_time_bases() {
        let src = Some(Rational::new(1, 12800));
        let get = |v| parse_encoder_time_base(v, src);
        let demux = Some(Some(EncTimeBase::Is(Rational::new(1, 12800))));
        for v in ["demux", "-1", "-1/2", "-0.5"] {
            assert_eq!(get(v), demux, "{v}");
        }
        for v in ["filter", "-2"] {
            assert_eq!(get(v), Some(Some(EncTimeBase::Filter)), "{v}");
        }
        assert_eq!(get("1:100"), Some(Some(EncTimeBase::Is(Rational::new(1, 100)))));
        assert_eq!(get("0"), Some(None));
        assert_eq!(get("-3"), Some(None));
        assert_eq!(get("abc"), None);
        assert_eq!(parse_encoder_time_base("demux", None), Some(None));
    }

    /// Gives a picture for every packet and cannot read the third, which it says at once, with a later packet or
    /// at the end.
    struct Reports {
        /// Packets until it says so.
        late: usize,
        sent: usize,
        flushed: bool,
        out: VecDeque<Frame>,
    }

    impl Decoder for Reports {
        fn send_packet(&mut self, packet: &Packet) -> Result<()> {
            self.sent += 1;
            let mut f = fffmpeg_core::VideoFrame::new(PixelFormat::Gray8, 2, 2);
            (f.pts, f.time_base) = (packet.pts, packet.time_base);
            self.out.push_back(Frame::Video(f));
            if self.late == 0 && self.sent == 3 {
                return Err(Error::invalid("the third"));
            }
            Ok(())
        }
        fn receive_frame(&mut self) -> Result<Frame> {
            if let Some(f) = self.out.pop_front() {
                return Ok(f);
            }
            if self.late > 0 && (self.sent >= 3 + self.late || self.flushed) {
                self.late = 0;
                self.sent += 3;
                return Err(Error::invalid("the third"));
            }
            Err(if self.flushed { Error::Eof } else { Error::Again })
        }
        fn flush(&mut self) -> Result<()> {
            self.flushed = true;
            Ok(())
        }
    }

    /// `-xerror` ends the run whenever the decoder reports an error; without it, all pictures arrive.
    #[test]
    fn errors_that_a_decoder_reports_late() {
        for late in [0, 1, 2, 100] {
            for strict in [false, true] {
                let time_base = Rational::new(1, 25);
                let stream = Stream::new(0, CodecParameters::new(CodecId::Vp9), time_base);
                let job = DecJob {
                    label: "vist#0:0/vp9".into(),
                    stream,
                    end_us: None,
                    trim_start: false,
                    cut_us: 0,
                    strict,
                    max_error_rate: 1.0,
                    force_rate: None,
                    no_lengths: false,
                    audio_end: None,
                    drop_pictures: false,
                };
                let (tx, packets) = batch_channel(16);
                for i in 0..8 {
                    let mut p = Packet::new(0, vec![0]);
                    (p.pts, p.time_base) = (Some(i), time_base);
                    assert!(tx.send(Batch::One(p)).is_ok());
                }
                drop(tx);
                let (pictures, rx) = batch_channel(16);
                let dec = Reports { late, sent: 0, flushed: false, out: VecDeque::new() };
                let shared = Shared::default();
                let result = run_decoder(Box::new(dec), job, packets, vec![BatchTx::new(pictures)], &shared);
                let errors = shared.decode_errors.load(Ordering::SeqCst);
                if strict {
                    let e = result.expect_err("an error ends the run");
                    assert_eq!(crate::fail::describe(&e).1, 183, "{late}: {e}");
                    assert!(e.to_string().contains("the third"), "{late}: {e}");
                } else {
                    assert!(result.is_ok() && errors == 1, "{late}: {errors} errors");
                    assert_eq!(rx.rx.len(), 8, "{late}");
                }
            }
        }
    }

    #[test]
    fn picture_queues_grow() {
        let (mut tx, mut rx) = picture_channel::<usize>(2, 4);
        let sent = Arc::new(AtomicU64::new(0));
        let count = sent.clone();
        let producer = std::thread::spawn(move || {
            // until the other end is gone
            for i in 0.. {
                if !tx.send(i) {
                    break;
                }
                count.fetch_add(1, Ordering::SeqCst);
            }
        });
        let mut taken = 0;
        for room in [2, 3, 4, 4, 4] {
            // the producer fills the queue and has to wait
            let gate = rx.room.as_ref().unwrap();
            while sent.load(Ordering::SeqCst) < taken as u64 + room || !gate.waited.load(Ordering::SeqCst) {
                std::thread::yield_now();
            }
            assert!(rx.is_full());
            assert_eq!(sent.load(Ordering::SeqCst), taken as u64 + room);
            // it is taken empty before the producer runs again: from now on there is room for one more
            for _ in 0..room {
                assert!(matches!(rx.rx.try_recv(), Ok(Batch::One(v)) if v == taken));
                taken += 1;
            }
            rx.grow();
            (0..room).for_each(|_| rx.room.as_ref().unwrap().free.send(()).unwrap());
        }
        drop(rx);
        producer.join().unwrap();
    }
}
