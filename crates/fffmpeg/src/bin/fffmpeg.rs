//! `fffmpeg` — the command line transcoder.
use fffmpeg::cli::CommandLine;
use fffmpeg::pipeline::{self, Shared};
use fffmpeg::{log, registry, VERSION};
use fffmpeg_core::{MediaType, PixelFormat};
use std::process::ExitCode;
use std::sync::atomic::Ordering;
use std::sync::Arc;

// musl's allocator is slow under threads; see Cargo.toml.
#[cfg(target_env = "musl")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

// The system's keeps more memory than decoders with many threads use; see the module.
#[cfg(target_os = "macos")]
#[global_allocator]
static GLOBAL: fffmpeg::blocks::Blocks = fffmpeg::blocks::Blocks::new();

fn banner() -> String {
    format!(
        "{}\n  {} formats, {} codecs, {} filters · {} CPU threads\n",
        version_line(),
        registry().formats.len(),
        registry().codecs.len(),
        registry().filters.len(),
        std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
    )
}

const HELP: &str = "\
The command line is compatible with ffmpeg. Common options:

Global:
  -y / -n                 overwrite / never overwrite output files
  -hide_banner            do not print the banner
  -loglevel, -v LEVEL     quiet | error | warning | info | verbose | debug
  -stats / -nostats       print / hide encoding progress
  -progress URL           write machine readable progress to URL (- for stdout)
  -filter_complex GRAPH   complex filtergraph with labelled inputs/outputs
  -threads N              worker thread budget for codecs (0 = auto)
  -benchmark              print timing information at the end

Per file (place before the file they apply to):
  -f FMT                  force format
  -ss TIME / -t DUR / -to TIME   seek / duration / stop position
  -c[:spec] CODEC         codec (`copy` to stream copy); -c:v, -c:a, -c:s
  -map SPEC               select streams (0:v:0, 1:a, [label], -0:s, 0:a?)
  -vn / -an / -sn / -dn   disable video / audio / subtitles / data
  -b[:spec] RATE          bitrate (e.g. 2M, 128k)
  -q[:spec] Q             quality scale
  -vf / -af GRAPH         video / audio filter chain
  -r FPS, -s WxH, -pix_fmt FMT, -aspect A      video parameters
  -ar HZ, -ac N, -sample_fmt FMT              audio parameters
  -frames[:spec] N        stop after N frames
  -metadata[:s:spec] k=v  set metadata
  -shortest               finish when the shortest stream ends
  -stream_loop N, -re, -itsoffset T           input looping / realtime / offset
  Any other `-option value` is passed to the (de)muxer and codecs (crf, preset, g, movflags ...).

Network input (http://, https://, HLS playlists; before -i):
  -rw_timeout USEC        socket read / write timeout in microseconds (error when exceeded)
  -user_agent STR, -referer URL, -headers \"K: V\\r\\n...\", -cookies STR
  -reconnect 1            reconnect on read errors, including timeouts
  -reconnect_streamed 1   also for streams without range support
  -reconnect_delay_max S  give up when the back-off delay exceeds S seconds
  -seekable -1|0|1        range request seeking: auto / never / always
  -http_persistent 0|1    keep connections alive (default 1)
  -live_start_index N     HLS live: start N segments from the end (default -3)
  -max_reload N           HLS live: idle playlist reloads before giving up (default 3)
  -hls_variant N          HLS: play variant N of the master playlist (default: highest bandwidth)
  -fflags +discardcorrupt drop packets damaged by transport stream errors

Information:
  -version  -formats  -demuxers  -muxers  -codecs  -encoders  -decoders
  -filters  -pix_fmts  -sample_fmts  -protocols  -h

Examples:
  fffmpeg -i in.mov out.mp4
  fffmpeg -i in.mkv -c copy -ss 10 -t 30 clip.mp4
  fffmpeg -i in.mp4 -vf scale=1280:-2 -c:v h264 -b:v 2M -c:a aac -b:a 128k out.mp4
  fffmpeg -f lavfi -i testsrc=d=5:s=1280x720:r=30 -f lavfi -i sine=f=440:d=5 out.mkv
  fffmpeg -i in.wav -af loudnorm,aresample=48000 out.flac
";

/// ffmpeg encoder / decoder names that are other implementations of codecs we have:
/// `-c:v libx264` selects our H.264 encoder, so the listings (which scripts search for
/// these names before they use them) show them too.
const IMPLEMENTATION_NAMES: &[&str] = &[
    "libx264",
    "libx265",
    "libmp3lame",
    "libopus",
    "libvorbis",
    "libvpx",
    "libvpx-vp9",
    "libopenh264",
    "h264_videotoolbox",
    "hevc_videotoolbox",
];

fn media_letter(m: MediaType) -> char {
    match m {
        MediaType::Video => 'V',
        MediaType::Audio => 'A',
        MediaType::Subtitle => 'S',
        MediaType::Data => 'D',
        MediaType::Attachment => 'T',
    }
}

/// `-encoders` / `-decoders` in ffmpeg's layout.
fn list_implementations(encoders: bool) -> String {
    use std::fmt::Write;
    let reg = registry();
    let mut s = String::from(if encoders { "Encoders:\n" } else { "Decoders:\n" });
    s.push_str(" V..... = Video\n A..... = Audio\n S..... = Subtitle\n .F.... = Frame-level multithreading\n ..S... = Slice-level multithreading\n ...X.. = Codec is experimental\n ....B. = Supports draw_horiz_band\n .....D = Supports direct rendering method 1\n ------\n");
    let mut rows: Vec<(char, String, String)> = Vec::new();
    for d in &reg.codecs {
        if (encoders && d.encoder.is_none()) || (!encoders && d.decoder.is_none()) {
            continue;
        }
        let long = if d.name == d.id.name() {
            d.long_name.to_string()
        } else {
            format!("{} (codec {})", d.long_name, d.id.name())
        };
        rows.push((media_letter(d.id.media_type()), d.name.to_string(), long));
    }
    for alias in IMPLEMENTATION_NAMES {
        let found = if encoders { reg.encoder_by_name(alias) } else { reg.decoder_by_name(alias) };
        if let Some(d) = found {
            if rows.iter().all(|r| r.1 != *alias) {
                rows.push((
                    media_letter(d.id.media_type()),
                    alias.to_string(),
                    // not that library: say which implementation answers to the name
                    format!("accepted name, served by {}: {} (codec {})", d.name, d.long_name, d.id.name()),
                ));
            }
        }
    }
    rows.sort_by(|a, b| (a.0 != 'V', a.0 != 'A', &a.1).cmp(&(b.0 != 'V', b.0 != 'A', &b.1)));
    rows.dedup_by(|a, b| a.1 == b.1);
    for (m, name, long) in rows {
        let _ = writeln!(s, " {m}....D {name:<20} {long}");
    }
    s
}

/// `-h encoder=NAME`, `decoder=`, `muxer=`, `demuxer=`, `filter=`: what ffmpeg prints first.
fn topic_help(topic: &str) -> Option<String> {
    let reg = registry();
    let (kind, name) = topic.split_once('=')?;
    let unknown = |what: &str| format!("{what} '{name}' is not recognized by FFmpeg.\n");
    Some(match kind {
        "encoder" | "decoder" => {
            let enc = kind == "encoder";
            match if enc { reg.encoder_by_name(name) } else { reg.decoder_by_name(name) } {
                Some(d) => {
                    let mut s = format!(
                        "{} {name} [{}]:\n    General capabilities: dr1 \n    Threading capabilities: none\n",
                        if enc { "Encoder" } else { "Decoder" },
                        d.long_name
                    );
                    if enc && !d.pix_fmts.is_empty() {
                        let f: Vec<&str> = d.pix_fmts.iter().map(|f| f.desc().name).collect();
                        s.push_str(&format!("    Supported pixel formats: {}\n", f.join(" ")));
                    }
                    if enc && !d.sample_rates.is_empty() {
                        let f: Vec<String> = d.sample_rates.iter().map(|r| r.to_string()).collect();
                        s.push_str(&format!("    Supported sample rates: {}\n", f.join(" ")));
                    }
                    if enc && !d.sample_fmts.is_empty() {
                        let f: Vec<&str> = d.sample_fmts.iter().map(|f| f.name()).collect();
                        s.push_str(&format!("    Supported sample formats: {}\n", f.join(" ")));
                    }
                    s
                }
                None => unknown("Codec"),
            }
        }
        "muxer" | "demuxer" => {
            let mux = kind == "muxer";
            match if mux { reg.muxer_by_name(name) } else { reg.demuxer_by_name(name) } {
                Some(f) => {
                    let mut s = format!("{} {} [{}]:\n", if mux { "Muxer" } else { "Demuxer" }, f.name, f.long_name);
                    if !f.extensions.is_empty() {
                        s.push_str(&format!("    Common extensions: {}.\n", f.extensions.join(",")));
                    }
                    if mux && f.default_video != fffmpeg_core::CodecId::Unknown {
                        s.push_str(&format!("    Default video codec: {}.\n", f.default_video.name()));
                    }
                    if mux && f.default_audio != fffmpeg_core::CodecId::Unknown {
                        s.push_str(&format!("    Default audio codec: {}.\n", f.default_audio.name()));
                    }
                    s
                }
                None => format!("Unknown format '{name}'.\n"),
            }
        }
        "filter" => match reg.filter(name) {
            Some(f) => format!("Filter {}\n  {}\n    Signature: {}\n", f.name, f.description, f.signature),
            None => format!("Unknown filter '{name}'.\n"),
        },
        _ => return None,
    })
}

fn list(cl: &CommandLine) -> Option<String> {
    use std::fmt::Write;
    let reg = registry();
    let mut s = String::new();
    if cl.global_flag("version") {
        return Some(format!(
            "{}\n  {} formats, {} codecs, {} filters\n",
            version_line(),
            reg.formats.len(),
            reg.codecs.len(),
            reg.filters.len()
        ));
    }
    if cl.global_flag("h") || cl.global_flag("help") || cl.global_flag("?") {
        // `-h encoder=libx264`: the topic arrives as what looks like an output file
        if let Some(text) = cl.outputs.first().and_then(|o| topic_help(&o.url)) {
            return Some(text);
        }
        // ffmpeg's first two lines; wrappers look for "usage: ffmpeg" on standard output
        return Some(format!(
            "Universal media converter\nusage: {} [options] [[infile options] -i infile]... {{[outfile options] outfile}}...\n\n{HELP}",
            program_name()
        ));
    }
    if cl.global_flag("L") || cl.global_flag("license") {
        return Some(String::from(
            "FFFmpeg is free software; see the LICENSE file that comes with it for the terms under which it\nmay be used, copied and changed. It is distributed WITHOUT ANY WARRANTY.\n",
        ));
    }
    if cl.global_flag("buildconf") {
        s.push_str("\n  configuration:\n    --pure-rust\n");
        let _ = writeln!(s, "    --formats={}", reg.formats.len());
        let _ = writeln!(s, "    --codecs={}", reg.codecs.len());
        let _ = writeln!(s, "    --filters={}", reg.filters.len());
        return Some(s);
    }
    if cl.global_flag("formats") || cl.global_flag("demuxers") || cl.global_flag("muxers") || cl.global_flag("devices")
    {
        let only_d = cl.global_flag("demuxers");
        let only_m = cl.global_flag("muxers");
        s.push_str(if cl.global_flag("devices") { "Devices:\n" } else { "Formats:\n" });
        s.push_str(" D.. = Demuxing supported\n .E. = Muxing supported\n ..d = Is a device\n ---\n");
        if cl.global_flag("devices") {
            return Some(s);
        }
        // one row per name; a demuxer ffmpeg knows under a list of names (`mov,mp4,m4a,…`,
        // `matroska,webm`) gets its own row, as in ffmpeg's listing
        let mut rows: std::collections::BTreeMap<String, (bool, bool, &str)> = std::collections::BTreeMap::new();
        for d in reg.formats.iter() {
            let (dem, mux) = (d.demuxer.is_some() && !only_m, d.muxer.is_some() && !only_d);
            let (dname, dlong) = fffmpeg::probe::ffmpeg_demuxer_name(d);
            if dem {
                let row = rows.entry(dname.to_string()).or_insert((false, false, dlong));
                row.0 = true;
            }
            if mux {
                let row = rows.entry(d.name.to_string()).or_insert((false, false, d.long_name));
                row.1 = true;
                if dname != d.name {
                    row.2 = match d.name {
                        "matroska" => "Matroska",
                        "mp4" => "MP4 (MPEG-4 Part 14)",
                        _ => d.long_name,
                    };
                }
            }
        }
        for (name, (dem, mux, long)) in rows {
            let _ =
                writeln!(s, " {}{}  {:<15} {}", if dem { 'D' } else { ' ' }, if mux { 'E' } else { ' ' }, name, long);
        }
        return Some(s);
    }
    if cl.global_flag("codecs") {
        s.push_str("Codecs:\n D..... = Decoding supported\n .E.... = Encoding supported\n ..V... = Video codec\n ..A... = Audio codec\n ..S... = Subtitle codec\n ..D... = Data codec\n ..T... = Attachment codec\n ...I.. = Intra frame-only codec\n ....L. = Lossy compression\n .....S = Lossless compression\n -------\n");
        // one line per codec, with the names of its implementations when they differ
        let mut ids: Vec<fffmpeg_core::CodecId> = reg.codecs.iter().map(|c| c.id).collect();
        ids.sort_by_key(|id| id.name());
        ids.dedup();
        for id in ids {
            let imps: Vec<&fffmpeg_core::registry::CodecDesc> = reg.codecs.iter().filter(|c| c.id == id).collect();
            let dec: Vec<&str> = imps.iter().filter(|c| c.decoder.is_some()).map(|c| c.name).collect();
            let enc: Vec<&str> = imps.iter().filter(|c| c.encoder.is_some()).map(|c| c.name).collect();
            let mut long = id.long_name().to_string();
            if dec.iter().any(|n| *n != id.name()) {
                let _ = write!(long, " (decoders: {})", dec.join(" "));
            }
            if enc.iter().any(|n| *n != id.name()) {
                let _ = write!(long, " (encoders: {})", enc.join(" "));
            }
            let video = id.media_type() == MediaType::Video;
            let _ = writeln!(
                s,
                " {}{}{}{}{}{} {:<20} {}",
                if dec.is_empty() { '.' } else { 'D' },
                if enc.is_empty() { '.' } else { 'E' },
                media_letter(id.media_type()),
                if id.is_intra_only() || !video { 'I' } else { '.' },
                if id.is_lossless() { '.' } else { 'L' },
                if id.is_lossless() { 'S' } else { '.' },
                id.name(),
                long
            );
        }
        return Some(s);
    }
    if cl.global_flag("encoders") || cl.global_flag("decoders") {
        return Some(list_implementations(cl.global_flag("encoders")));
    }
    if cl.global_flag("protocols") {
        let mut input = vec!["file", "pipe"];
        input.extend(fffmpeg_core::io::registered_protocols());
        input.sort_unstable();
        s.push_str("Supported file protocols:\nInput:\n");
        for p in input {
            let _ = writeln!(s, "  {p}");
        }
        let mut output = vec!["file", "pipe"];
        output.extend(fffmpeg_core::io::registered_output_protocols());
        output.sort_unstable();
        s.push_str("Output:\n");
        for p in output {
            let _ = writeln!(s, "  {p}");
        }
        return Some(s);
    }
    if cl.global_flag("filters") {
        s.push_str("Filters:\n  T.. = Timeline support\n  .S. = Slice threading\n  A = Audio input/output\n  V = Video input/output\n  N = Dynamic number and/or type of input/output\n  | = Source or sink filter\n  ------\n");
        let mut f: Vec<_> = reg.filters.iter().collect();
        f.sort_by_key(|f| f.name);
        for d in f {
            let _ = writeln!(s, " .. {:<17} {:<10} {}", d.name, d.signature, d.description);
        }
        return Some(s);
    }
    if cl.global_flag("pix_fmts") {
        s.push_str("Pixel formats:\nI.... = Supported Input  format for conversion\n.O... = Supported Output format for conversion\n..H.. = Hardware accelerated format\n...P. = Paletted format\n....B = Bitstream format\nFLAGS NAME            NB_COMPONENTS BITS_PER_PIXEL BIT_DEPTHS\n-----\n");
        for f in PixelFormat::ALL {
            let d = f.desc();
            let depths = vec![d.depth.to_string(); d.components as usize].join("-");
            let paletted = matches!(d.kind, fffmpeg_core::pixfmt::PixelKind::Palette);
            let _ = writeln!(
                s,
                "IO.{}. {:<16}       {}            {:3}      {}",
                if paletted { 'P' } else { '.' },
                d.name,
                d.components,
                d.bpp,
                depths
            );
        }
        return Some(s);
    }
    if cl.global_flag("sample_fmts") {
        s.push_str("name   depth\nu8        8 \ns16      16 \ns32      32 \nflt      32 \ndbl      64 \n");
        return Some(s);
    }
    if cl.global_flag("layouts") {
        s.push_str("Individual channels:\nNAME           DESCRIPTION\nFL             front left\nFR             front right\nFC             front center\nLFE            low frequency\nBL             back left\nBR             back right\nSL             side left\nSR             side right\nBC             back center\n\nStandard channel layouts:\nNAME           DECOMPOSITION\nmono           FC\nstereo         FL+FR\n2.1            FL+FR+LFE\n3.0            FL+FR+FC\n4.0            FL+FR+FC+BC\nquad           FL+FR+BL+BR\n5.0            FL+FR+FC+BL+BR\n5.1            FL+FR+FC+LFE+BL+BR\n6.1            FL+FR+FC+LFE+BC+SL+SR\n7.1            FL+FR+FC+LFE+BL+BR+SL+SR\n");
        return Some(s);
    }
    if cl.global_flag("bsfs") {
        s.push_str("Bitstream filters:\n");
        for name in fffmpeg::bsf::SUPPORTED {
            s.push_str(name);
            s.push('\n');
        }
        return Some(s);
    }
    if cl.global_flag("hwaccels") {
        s.push_str("Hardware acceleration methods:\n");
        if reg.codecs.iter().any(|c| c.name.contains("videotoolbox")) {
            s.push_str("videotoolbox\n");
        }
        s.push('\n');
        return Some(s);
    }
    if cl.global_flag("dispositions") {
        s.push_str("default\nforced\nattached_pic\n");
        return Some(s);
    }
    None
}

/// Keep large blocks in the allocator instead of handing them back to the system.
///
/// Decoded frames are megabytes each, are allocated by the decoder thread and freed by
/// the thread that consumes them. With glibc's defaults the free end of the heap is
/// returned to the kernel whenever it grows past a few frames, and the next frame takes
/// page faults for memory the process had a moment ago (measured on a 1080p decode:
/// several percent of the run in page faults and unmapping, in some runs and not in
/// others). Both thresholds are fixed here, which also stops glibc from adapting them:
/// blocks up to 32 MiB come from the heap, and the heap is only trimmed when 256 MiB at
/// its end are free. Settings given in the environment (`MALLOC_..._`) are left alone.
#[cfg(all(target_os = "linux", target_env = "gnu", target_pointer_width = "64"))]
fn tune_allocator() {
    use std::ffi::c_int;
    // From glibc's <malloc.h>.
    const M_TRIM_THRESHOLD: c_int = -1;
    const M_MMAP_THRESHOLD: c_int = -3;
    extern "C" {
        fn mallopt(param: c_int, value: c_int) -> c_int;
    }
    if ["MALLOC_TRIM_THRESHOLD_", "MALLOC_MMAP_THRESHOLD_"].iter().any(|v| std::env::var_os(v).is_some()) {
        return;
    }
    // SAFETY: `mallopt` only stores the two limits; it is called before any other
    // thread exists, and a value it does not accept is ignored (it returns 0).
    unsafe {
        mallopt(M_MMAP_THRESHOLD, 32 << 20);
        mallopt(M_TRIM_THRESHOLD, 256 << 20);
    }
}

#[cfg(not(all(target_os = "linux", target_env = "gnu", target_pointer_width = "64")))]
fn tune_allocator() {}

/// The name this program was started under, without directory and extension.
fn program_name() -> String {
    std::env::args()
        .next()
        .map(|a| {
            let base = a.rsplit(['/', '\\']).next().unwrap_or("").to_string();
            base.strip_suffix(".exe").map(str::to_string).unwrap_or(base)
        })
        .unwrap_or_default()
}

/// The first line of the banner and of `-version`.
///
/// Scripts read the version from it (`ffmpeg -version | head -1`, a regular expression on
/// `ffmpeg version X.Y`). Started under the name `ffmpeg` (a symlink or a renamed binary)
/// the line therefore has ffmpeg's shape and names the ffmpeg release whose command line
/// FFFmpeg follows, with FFFmpeg's own version behind it; under its own name it is plain.
fn version_line() -> String {
    if program_name() == "ffmpeg" {
        format!("ffmpeg version {}-fffmpeg-{VERSION} Copyright (c) the FFFmpeg developers", fffmpeg::FFMPEG_COMPAT)
    } else {
        format!("fffmpeg version {VERSION} — Fast, Forward, Fearless. Written in Rust.")
    }
}

/// CPU time of this process (user, system) and its peak memory in KiB.
#[cfg(unix)]
fn resources() -> Option<(f64, f64, u64)> {
    #[repr(C)]
    struct Timeval {
        sec: std::ffi::c_long,
        #[cfg(target_os = "macos")]
        usec: i32,
        #[cfg(not(target_os = "macos"))]
        usec: std::ffi::c_long,
    }
    #[repr(C)]
    struct Rusage {
        utime: Timeval,
        stime: Timeval,
        maxrss: std::ffi::c_long,
        rest: [std::ffi::c_long; 13],
    }
    extern "C" {
        fn getrusage(who: std::ffi::c_int, usage: *mut Rusage) -> std::ffi::c_int;
    }
    let mut u = std::mem::MaybeUninit::<Rusage>::zeroed();
    // SAFETY: `getrusage` fills the structure it is given; the layout above is the one of
    // `struct rusage` on Linux and macOS (two timevals followed by fourteen longs), and
    // the value is only read after the call reported success.
    let u = unsafe {
        if getrusage(0, u.as_mut_ptr()) != 0 {
            return None;
        }
        u.assume_init()
    };
    let secs = |t: &Timeval| t.sec as f64 + t.usec as f64 / 1e6;
    // Linux reports kilobytes, macOS bytes.
    let rss = if cfg!(target_os = "macos") { u.maxrss as u64 / 1024 } else { u.maxrss as u64 };
    let _ = u.rest;
    Some((secs(&u.utime), secs(&u.stime), rss))
}

#[cfg(not(unix))]
fn resources() -> Option<(f64, f64, u64)> {
    None
}

fn main() -> ExitCode {
    #[cfg(target_os = "macos")]
    GLOBAL.start();
    let code = transcode();
    #[cfg(target_os = "macos")]
    GLOBAL.report();
    code
}

fn transcode() -> ExitCode {
    tune_allocator();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let cl = match CommandLine::parse(&args) {
        Ok(c) => c,
        Err(e) => {
            // As in ffmpeg the banner comes first, unless it is turned off.
            let level = args
                .windows(2)
                .filter(|w| matches!(w[0].as_str(), "-v" | "-loglevel"))
                .filter_map(|w| log::parse_spec(&w[1]).and_then(|s| s.level))
                .last();
            if !args.iter().any(|a| a == "-hide_banner") && level.is_none_or(|l| l >= log::INFO) {
                eprintln!("{}", version_line());
            }
            let f = fffmpeg::fail::Failure::plain(&e);
            log::emit(log::ERROR, &f.text);
            return ExitCode::from(f.code);
        }
    };
    if let Some(l) = cl.global("loglevel") {
        match log::parse_spec(l) {
            Some(spec) => {
                if let Some(v) = spec.level {
                    log::set_level(v);
                }
                log::set_show_level(spec.show_level);
            }
            None => {
                eprintln!(
                    "Invalid loglevel \"{l}\". Possible levels are numbers or:\n\"quiet\"\n\"panic\"\n\"fatal\"\n\"error\"\n\"warning\"\n\"info\"\n\"verbose\"\n\"debug\"\n\"trace\"\nPossible flags are:\n\"repeat\"\n\"level\"\n\"time\"\n\"datetime\"\nFailed to set value '{l}' for option 'v': Invalid argument\nError parsing global options: Invalid argument"
                );
                return ExitCode::from(234);
            }
        }
    }
    if let Err(e) = log::start_report(cl.global_flag("report"), &program_name(), &args) {
        log::emit(log::ERROR, &e);
    }
    if let Some(text) = list(&cl) {
        // like ffmpeg: the banner on standard error, the answer on standard output
        if !cl.global_flag("hide_banner") && !cl.global_flag("version") && log::enabled(log::INFO) {
            log::raw(log::INFO, &banner());
        }
        print!("{text}");
        return ExitCode::SUCCESS;
    }
    if !cl.global_flag("hide_banner") && log::enabled(log::INFO) {
        log::raw(log::INFO, &banner());
    }
    if cl.inputs.is_empty() && cl.outputs.is_empty() && cl.globals("filter_complex").is_empty() {
        // ffmpeg's answer to being started without anything to do
        eprintln!(
            "Universal media converter\nusage: {} [options] [[infile options] -i infile]... {{[outfile options] outfile}}...\n",
            program_name()
        );
        log::emit(log::WARNING, "Use -h to get full help or, even better, run 'man ffmpeg'");
        return ExitCode::from(1);
    }
    for text in &cl.remarks {
        log::emit(log::WARNING, text);
    }
    if cl.trailing {
        log::emit(log::WARNING, "Trailing option(s) found in the command: may be ignored.");
    }
    let shared = Arc::new(Shared::default());
    {
        let s = shared.clone();
        let stop = move || {
            if s.stop.swap(true, Ordering::SeqCst) {
                // second Ctrl-C: give up immediately
                std::process::exit(130);
            }
            fffmpeg_core::io::interrupt();
            eprintln!("\nStopping: finishing the output files (press Ctrl-C again to abort)...");
        };
        // Not through ctrlc's "termination" feature, which would take SIGHUP too and undo `nohup`.
        #[cfg(unix)]
        if let Ok(mut signals) = signal_hook::iterator::Signals::new([signal_hook::consts::SIGTERM]) {
            let stop = stop.clone();
            std::thread::spawn(move || signals.forever().for_each(|_| stop()));
        }
        let _ = ctrlc::set_handler(stop);
    }
    let result = pipeline::run(&cl, registry(), shared.clone());
    if cl.global_flag("benchmark") {
        // ffmpeg's two lines; scripts read `utime=` and `maxrss=` from them
        let rtime = match &result {
            Ok(sum) => sum.elapsed.as_secs_f64(),
            Err(_) => 0.0,
        };
        let (utime, stime, rss) = resources().unwrap_or((0.0, 0.0, 0));
        log::emit(
            log::INFO,
            &format!("bench: utime={utime:.3}s stime={stime:.3}s rtime={rtime:.3}s\nbench: maxrss={rss}KiB"),
        );
    }
    match result {
        Ok(sum) => {
            if sum.decode_errors > 0 {
                fffmpeg::log_warn!("{} packets could not be decoded", sum.decode_errors);
            }
            // the outputs are written, but not to be called a success
            ExitCode::from(shared.late_code.load(Ordering::SeqCst))
        }
        Err(e) => {
            let f = shared.failure.lock().unwrap().take().unwrap_or_else(|| fffmpeg::fail::Failure::plain(&e));
            log::emit(log::ERROR, &f.text);
            ExitCode::from(f.code)
        }
    }
}
