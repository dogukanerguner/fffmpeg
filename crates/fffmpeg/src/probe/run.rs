//! `fffprobe`: ffprobe's command line and the order of its output.
use super::frames::{self, FrameOut, PacketSide};
use super::info::{self, Media, SideData, StreamInfo, DISPOSITIONS};
use super::writer::{Sec, Selection, Unit, ValueOptions, Writer};
use crate::pipeline::open_demuxer;
use crate::{log, log_error, registry, VERSION};
use fffmpeg_core::traits::Demuxer;
use fffmpeg_core::{Error, MediaType, Options, Packet, Rational};
use std::io::Write as _;

/// The options of libavformat / libavcodec that ffprobe accepts after its own.
const AV_OPTIONS: &str = include_str!("avoptions.txt");

const USAGE: &str = "Simple multimedia streams analyzer\nusage: ffprobe [OPTIONS] INPUT_FILE\n\n";

const HELP: &str = "\
Main options:
-h, -?, -help       show help
-version            show version
-loglevel <loglevel>  set logging level
-v <loglevel>       set logging level
-hide_banner        do not show program banner
-f <format>         force format
-unit               show unit of the displayed values
-prefix             use SI prefixes for the displayed values
-byte_binary_prefix  use binary prefixes for byte units
-sexagesimal        use sexagesimal format HOURS:MM:SS.MICROSECONDS for time units
-pretty             prettify the format of displayed values, make it more human readable
-output_format <format>  set the output printing format (available formats are: default, compact, csv, flat, ini, json, xml)
-print_format       alias for -output_format (deprecated)
-of <format>        alias for -output_format
-select_streams <stream_specifier>  select the specified streams
-show_data          show packets data
-show_data_hash     show packets data hash
-show_error         show probing error
-show_format        show format/container info
-show_frames        show frames info
-show_entries <entry_list>  show a set of specified entries
-show_packets       show packets info
-show_programs      show programs info
-show_stream_groups  show stream groups info
-show_streams       show streams info
-show_chapters      show chapters info
-count_frames       count the number of frames per stream
-count_packets      count the number of packets per stream
-show_program_version  show ffprobe version
-show_library_versions  show library versions
-show_versions      show program and library versions
-show_pixel_formats  show pixel format descriptions
-show_optional_fields  show optional fields
-show_private_data  show private data
-private            same as show_private_data
-bitexact           force bitexact output
-read_intervals <read_intervals>  set read intervals
-i <input_file>     read specified file
-o <output_file>    write to specified output
-print_filename <print_file>  override the printed input filename
-find_stream_info   read and decode the streams to fill missing information with heuristics
";

/// An error with ffmpeg's error number and text.
#[derive(Debug)]
pub struct Failure {
    pub code: i64,
    pub text: String,
    /// What the demuxer or the protocol said beyond ffmpeg's summary of the error
    /// ("HTTP 403", "key is 5 bytes long, expected 16"): printed on a line before it.
    pub detail: Option<String>,
}

impl Failure {
    fn new(code: i64, text: &str) -> Failure {
        Failure { code, text: text.to_string(), detail: None }
    }
    pub fn invalid_data() -> Failure {
        Failure::new(-1094995529, "Invalid data found when processing input")
    }
    fn invalid_argument() -> Failure {
        Failure::new(-22, "Invalid argument")
    }
    pub fn from_error(e: &Error) -> Failure {
        let detail = match e {
            // an error of our own making, not the system's "No such file or directory"
            Error::Io(io) => {
                Some(io.to_string()).filter(|t| io.get_ref().is_some() && !t.contains("(os error ") && !t.is_empty())
            }
            Error::InvalidData(m) | Error::Unsupported(m) => Some(m.clone()).filter(|m| !m.is_empty()),
            _ => None,
        };
        Failure { detail, ..Self::summary(e) }
    }

    /// ffmpeg's status and words for an error.
    fn summary(e: &Error) -> Failure {
        match e {
            Error::Io(io) if io.raw_os_error() == Some(1) => Failure::new(-1, "Operation not permitted"),
            Error::Io(io) => match io.kind() {
                std::io::ErrorKind::NotFound => Failure::new(-2, "No such file or directory"),
                std::io::ErrorKind::PermissionDenied => Failure::new(-13, "Permission denied"),
                std::io::ErrorKind::TimedOut => {
                    Failure::new(if cfg!(target_os = "linux") { -110 } else { -60 }, "Operation timed out")
                }
                std::io::ErrorKind::ConnectionRefused => {
                    Failure::new(if cfg!(target_os = "linux") { -111 } else { -61 }, "Connection refused")
                }
                _ => match io.raw_os_error() {
                    Some(21) => Failure::new(-21, "Is a directory"),
                    Some(n) => {
                        Failure::new(-(n as i64), &io.to_string().split(" (os error").next().unwrap_or("").to_string())
                    }
                    None => Failure::new(-5, "Input/output error"),
                },
            },
            Error::InvalidData(_) | Error::Unsupported(_) => Failure::invalid_data(),
            Error::NotFound(_) => Failure::new(-1296385272, "Demuxer not found"),
            Error::InvalidArgument(_) => Failure::invalid_argument(),
            Error::Eof => Failure::new(-541478725, "End of file"),
            Error::Again => Failure::new(-35, "Resource temporarily unavailable"),
        }
    }
}

#[derive(Default)]
struct Cli {
    input: Option<String>,
    format: Option<String>,
    of: Option<String>,
    select: Option<String>,
    sel: Selection,
    values: ValueOptions,
    show_data: bool,
    show_data_hash: Option<String>,
    show_error: bool,
    count_frames: bool,
    count_packets: bool,
    no_private: bool,
    bitexact: bool,
    report: bool,
    intervals: Option<Vec<Interval>>,
    output: Option<String>,
    print_filename: Option<String>,
    hide_banner: bool,
    av: Options,
}

/// How the command line ends without probing: a message for stdout or an error for stderr.
enum Early {
    Exit(String),
    Fail(String),
}

fn fatal(msg: impl Into<String>) -> Early {
    Early::Fail(msg.into())
}

fn parse_args(args: &[String]) -> Result<Cli, Early> {
    let mut c = Cli::default();
    let mut i = 0;
    while i < args.len() {
        let a = &args[i];
        i += 1;
        if !a.starts_with('-') || a.len() == 1 {
            if let Some(first) = &c.input {
                return Err(fatal(format!(
                    "Argument '{a}' provided as input filename, but '{first}' was already specified."
                )));
            }
            c.input = Some(a.clone());
            continue;
        }
        let name = a[1..].strip_prefix('-').filter(|n| *n == "help").unwrap_or(&a[1..]);
        let (mut name, negated) = match name.strip_prefix("no") {
            Some(n) if is_flag(n) => (n, true),
            _ => (name, false),
        };
        let on = |v: &mut bool| *v = !negated;
        // options with an argument
        let with_arg = matches!(
            name,
            "f" | "output_format"
                | "print_format"
                | "of"
                | "select_streams"
                | "show_data_hash"
                | "show_entries"
                | "show_optional_fields"
                | "read_intervals"
                | "i"
                | "o"
                | "print_filename"
                | "loglevel"
                | "v"
                | "max_alloc"
                | "cpuflags"
                | "cpucount"
                | "data_dump_format"
                | "sources"
                | "sinks"
        );
        if with_arg {
            let Some(v) = args.get(i).cloned() else {
                return Err(fatal(format!("Missing argument for option '{name}'")));
            };
            i += 1;
            let bad = |why: &str| {
                let lead = if why.is_empty() { String::new() } else { format!("{why}\n") };
                fatal(format!("{lead}Failed to set value '{v}' for option '{name}': Invalid argument"))
            };
            match name {
                "f" => {
                    if registry().demuxer_by_name(&v).is_none() && !is_ffmpeg_format_alias(&v) {
                        return Err(fatal(format!(
                            "Unknown input format: {v}\nFailed to set value '{v}' for option 'f': Invalid argument"
                        )));
                    }
                    c.format = Some(v);
                }
                "output_format" | "print_format" | "of" => c.of = Some(v),
                "select_streams" => c.select = Some(v),
                "show_data_hash" => {
                    if !frames::known_hash(&v) {
                        return Err(fatal(format!("Unknown hash algorithm '{v}'\nKnown algorithms: MD5 murmur3 RIPEMD128 RIPEMD160 RIPEMD256 RIPEMD320 SHA160 SHA224 SHA256 SHA512/224 SHA512/256 SHA384 SHA512 CRC32 adler32")));
                    }
                    c.show_data_hash = Some(v)
                }
                "show_entries" => {
                    if let Err(section) = c.sel.parse_entries(&v) {
                        return Err(bad(&format!("No match for section '{section}'")));
                    }
                }
                "show_optional_fields" => {
                    c.values.optional_fields = match v.as_str() {
                        "always" | "1" => Some(true),
                        "never" | "0" => Some(false),
                        "auto" | "-1" => None,
                        _ => return Err(bad("")),
                    }
                }
                "read_intervals" => match parse_intervals(&v) {
                    Ok(list) => c.intervals = Some(list),
                    Err(e) => return Err(bad(&e)),
                },
                "i" => match &c.input {
                    // ffprobe reports this and goes on with the first
                    Some(first) => {
                        log_error!("Argument '{v}' provided as input filename, but '{first}' was already specified.")
                    }
                    None => c.input = Some(v),
                },
                "o" => c.output = Some(v),
                "print_filename" => c.print_filename = Some(v),
                "loglevel" | "v" => match log::parse_level(&v) {
                    Some(l) => log::set_level(l),
                    None => {
                        // ffprobe looks at the log level twice: before anything else, and
                        // again with the other options after its banner
                        let list = format!(
                            "Invalid loglevel \"{v}\". Possible levels are numbers or:\n\"quiet\"\n\"panic\"\n\"fatal\"\n\"error\"\n\"warning\"\n\"info\"\n\"verbose\"\n\"debug\"\n\"trace\"\nPossible flags are:\n\"repeat\"\n\"level\"\n\"time\"\n\"datetime\""
                        );
                        let hide = args.iter().any(|a| a == "-hide_banner");
                        let banner = if hide { String::new() } else { format!("{}\n", banner_line()) };
                        return Err(bad(&format!("{list}\n{banner}{list}")));
                    }
                },
                _ => {}
            }
            continue;
        }
        match name {
            "h" | "?" | "help" => {
                // an optional topic follows
                return Err(Early::Exit(format!("{USAGE}{HELP}")));
            }
            "version" => return Err(Early::Exit(format!("{}\n", version_line()))),
            "L" | "license" => {
                return Err(Early::Exit(
                    "fffprobe is free software, licensed under the MIT license or the Apache License 2.0.\n".into(),
                ))
            }
            "hide_banner" => on(&mut c.hide_banner),
            "unit" => on(&mut c.values.unit),
            "prefix" => on(&mut c.values.prefix),
            "byte_binary_prefix" => on(&mut c.values.byte_binary_prefix),
            "sexagesimal" => on(&mut c.values.sexagesimal),
            "pretty" => {
                c.values.unit = true;
                c.values.prefix = true;
                c.values.sexagesimal = true;
                c.values.byte_binary_prefix = true;
            }
            "show_data" => on(&mut c.show_data),
            "show_error" => {
                on(&mut c.show_error);
                c.sel.show_all(Sec::Error);
            }
            "show_format" => c.sel.show_all(Sec::Format),
            "show_frames" => c.sel.show_all(Sec::Frames),
            "show_packets" => c.sel.show_all(Sec::Packets),
            "show_programs" => c.sel.show_all(Sec::Programs),
            "show_stream_groups" => c.sel.show_all(Sec::StreamGroups),
            "show_streams" => c.sel.show_all(Sec::Streams),
            "show_chapters" => c.sel.show_all(Sec::Chapters),
            "show_program_version" => c.sel.show_all(Sec::ProgramVersion),
            "show_library_versions" => c.sel.show_all(Sec::LibraryVersions),
            "show_versions" => {
                c.sel.show_all(Sec::ProgramVersion);
                c.sel.show_all(Sec::LibraryVersions);
            }
            "show_pixel_formats" => c.sel.show_all(Sec::PixelFormats),
            "count_frames" => on(&mut c.count_frames),
            "count_packets" => on(&mut c.count_packets),
            "show_private_data" | "private" => c.no_private = negated,
            "bitexact" => on(&mut c.bitexact),
            "report" => on(&mut c.report),
            "sections" => return Err(Early::Exit(include_str!("sections.txt").to_string())),
            // the default; `-nofind_stream_info` would need a second, poorer analysis
            "find_stream_info" if !negated => {}
            "find_stream_info" | "show_log" | "analyze_frames" => {
                return Err(fatal(format!("Option '{}' is not supported by fffprobe", &a[1..])));
            }
            _ => {
                // An option of the demuxer or the decoders (`-skip_frame nokey`, `-ar 44100`).
                if negated {
                    name = &a[1..];
                }
                let base = name.split(':').next().unwrap_or(name);
                if matches!(base, "c" | "codec") && !name.contains(':') {
                    let v = args.get(i).cloned().unwrap_or_default();
                    return Err(fatal(format!("No media specifier was specified for '{v}' in option '{base}'. Use -{base}:<media_spec> where <media_spec> can be one of: 'a' (audio), 'v' (video), 's' (subtitle), 'd' (data)\nFailed to set value '{v}' for option '{base}': Invalid argument")));
                }
                let Some(v) = args.get(i).cloned() else {
                    return Err(fatal(format!("Missing argument for option '{name}'")));
                };
                i += 1;
                // (ffprobe's AVOptions, and the one input option FFFmpeg adds)
                if !matches!(base, "c" | "codec" | "hls_variant") && !AV_OPTIONS.lines().any(|l| l == base) {
                    return Err(fatal(format!("Failed to set value '{v}' for option '{name}': Option not found")));
                }
                c.av.set(base, v);
            }
        }
    }
    Ok(c)
}

fn is_flag(name: &str) -> bool {
    matches!(
        name,
        "hide_banner"
            | "unit"
            | "prefix"
            | "byte_binary_prefix"
            | "sexagesimal"
            | "show_data"
            | "show_error"
            | "count_frames"
            | "count_packets"
            | "show_private_data"
            | "private"
            | "bitexact"
            | "find_stream_info"
    )
}

/// Names ffmpeg knows for formats we register under another name.
fn is_ffmpeg_format_alias(name: &str) -> bool {
    matches!(name, "mov" | "m4a" | "3gp" | "3g2" | "mj2" | "webm")
}

fn stdout_writer(path: Option<&str>) -> Result<Box<dyn std::io::Write>, String> {
    match path {
        Some(p) => match std::fs::File::create(p) {
            Ok(f) => Ok(Box::new(std::io::BufWriter::new(f))),
            Err(e) => {
                let text = e.to_string();
                let text = text.split(" (os error").next().unwrap_or(&text);
                Err(format!("Failed to open output '{p}' with error: {text}"))
            }
        },
        None => Ok(Box::new(std::io::BufWriter::with_capacity(1 << 16, std::io::stdout()))),
    }
}

/// Started as `ffprobe` (a symlink or a renamed binary)?
fn runs_as_ffprobe() -> bool {
    std::env::args_os()
        .next()
        .map(std::path::PathBuf::from)
        .and_then(|p| p.file_stem().map(|s| s.to_string_lossy().into_owned()))
        .is_some_and(|name| name == "ffprobe")
}

/// Tools find the version in the first line of `-version` (`ffprobe version X.Y`): under
/// the name `ffprobe` the line has that shape and names the ffmpeg release whose command
/// line fffprobe follows, with its own version behind it.
fn version_line() -> String {
    if runs_as_ffprobe() {
        format!("ffprobe version {}-fffmpeg-{VERSION} Copyright (c) the FFFmpeg developers", crate::FFMPEG_COMPAT)
    } else {
        format!("fffprobe version {VERSION}")
    }
}

fn banner_line() -> String {
    format!("fffprobe version {VERSION} — Fast, Forward, Fearless. Written in Rust.")
}

/// Run `fffprobe` with the arguments after the program name; returns the exit status.
pub fn main(args: &[String]) -> u8 {
    let cli = match parse_args(args) {
        Ok(c) => c,
        Err(Early::Exit(text)) => {
            use std::io::Write;
            let mut out = std::io::stdout().lock();
            return match out.write_all(text.as_bytes()).and_then(|_| out.flush()) {
                Err(e) if e.kind() == std::io::ErrorKind::BrokenPipe => 141,
                _ => 0,
            };
        }
        Err(Early::Fail(msg)) => {
            // ffmpeg logs these as fatal
            if log::enabled(1) {
                eprintln!("{}", fffmpeg_core::redact::redact(&msg));
            }
            return 1;
        }
    };
    if let Err(e) = log::start_report(cli.report, "ffprobe", args) {
        log::emit(log::ERROR, &e);
    }
    if !cli.hide_banner && log::enabled(log::INFO) {
        log::raw(log::INFO, &format!("{}\n", banner_line()));
    }
    let out = match stdout_writer(cli.output.as_deref()) {
        Ok(o) => o,
        Err(e) => {
            log_error!("{e}");
            return 1;
        }
    };
    let mut w = match Writer::new(cli.of.as_deref().unwrap_or("default"), &cli.sel, cli.values, out) {
        Ok(w) => w,
        Err(e) => {
            log_error!("{e}");
            return 1;
        }
    };
    let sel = &cli.sel;
    let (versions, libraries, pixfmts) =
        (sel.wants(Sec::ProgramVersion), sel.wants(Sec::LibraryVersions), sel.wants(Sec::PixelFormats));
    let wants_input = sel.wants(Sec::Format)
        || sel.wants(Sec::Programs)
        || sel.wants(Sec::StreamGroups)
        || sel.wants(Sec::Streams)
        || sel.wants(Sec::Chapters)
        || sel.wants(Sec::Packets)
        || sel.wants(Sec::Frames)
        || cli.show_error;
    w.header(Sec::Root);
    if versions {
        show_program_version(&mut w);
    }
    if libraries {
        show_library_versions(&mut w);
    }
    if pixfmts {
        show_pixel_formats(&mut w);
    }
    let mut failed = false;
    match &cli.input {
        None if wants_input || !(versions || libraries || pixfmts) => {
            if log::enabled(log::INFO) {
                eprint!("{USAGE}");
            }
            log_error!("You have to specify one input file.");
            log_error!("Use -h to get full help or, even better, run 'man ffprobe'.");
            failed = true;
        }
        None => {}
        Some(url) => {
            if let Err(f) = probe_file(&mut w, &cli, url) {
                failed = true;
                if cli.show_error {
                    w.header(Sec::Error);
                    w.int("code", f.code);
                    w.str("string", &f.text);
                    w.footer();
                }
            }
        }
    }
    w.footer();
    w.flush();
    if w.broken_pipe() {
        // what the shell reports for a program killed by SIGPIPE
        return 141;
    }
    failed as u8
}

fn show_program_version(w: &mut Writer) {
    w.header(Sec::ProgramVersion);
    w.str("version", VERSION);
    w.str("copyright", "Copyright (c) the FFFmpeg developers");
    w.str("compiler_ident", "rustc");
    w.str("configuration", "");
    w.footer();
}

/// The libav* interface versions fffprobe's output follows (ffmpeg 8.1).
const LIBRARIES: [(&str, i64, i64, i64, &str); 7] = [
    ("libavutil", 60, 26, 102, "Lavu"),
    ("libavcodec", 62, 28, 102, "Lavc"),
    ("libavformat", 62, 12, 102, "Lavf"),
    ("libavdevice", 62, 3, 102, "Lavd"),
    ("libavfilter", 11, 14, 102, "Lavfi"),
    ("libswscale", 9, 5, 102, "SwS"),
    ("libswresample", 6, 3, 102, "SwR"),
];

fn show_library_versions(w: &mut Writer) {
    w.header(Sec::LibraryVersions);
    for (name, major, minor, micro, ident) in LIBRARIES {
        w.header(Sec::LibraryVersion);
        w.str("name", name);
        w.int("major", major);
        w.int("minor", minor);
        w.int("micro", micro);
        w.int("version", major << 16 | minor << 8 | micro);
        w.str("ident", &format!("{ident}{major}.{minor}.{micro}"));
        w.footer();
    }
    w.footer();
}

fn show_pixel_formats(w: &mut Writer) {
    use fffmpeg_core::pixfmt::PixelKind;
    w.header(Sec::PixelFormats);
    for f in fffmpeg_core::PixelFormat::ALL {
        let d = f.desc();
        w.header(Sec::PixelFormat);
        w.str("name", f.name());
        w.int("nb_components", d.components as i64);
        let rgb = matches!(d.kind, PixelKind::PackedRgb | PixelKind::PlanarRgb);
        let chroma = matches!(d.kind, PixelKind::PlanarYuv | PixelKind::SemiPlanarYuv | PixelKind::PackedYuv);
        if chroma && d.components >= 3 {
            w.int("log2_chroma_w", d.log2_cw as i64);
            w.int("log2_chroma_h", d.log2_ch as i64);
        } else {
            w.opt("log2_chroma_w", "N/A");
            w.opt("log2_chroma_h", "N/A");
        }
        let bpp = d.bpp as i64;
        if bpp > 0 {
            w.int("bits_per_pixel", bpp);
        } else {
            w.opt("bits_per_pixel", "N/A");
        }
        if w.wants(Sec::PixelFormatFlags) {
            w.header(Sec::PixelFormatFlags);
            w.int("big_endian", f.name().ends_with("be") as i64);
            w.int("palette", (d.kind == PixelKind::Palette) as i64);
            w.int("bitstream", (d.kind == PixelKind::Mono) as i64);
            w.int("hwaccel", 0);
            w.int(
                "planar",
                matches!(d.kind, PixelKind::PlanarYuv | PixelKind::SemiPlanarYuv | PixelKind::PlanarRgb) as i64,
            );
            w.int("rgb", rgb as i64);
            w.int("alpha", d.alpha as i64);
            w.footer();
        }
        if w.wants(Sec::PixelFormatComponents) {
            w.header(Sec::PixelFormatComponents);
            for c in 0..d.components {
                w.header(Sec::PixelFormatComponent);
                w.int("index", c as i64 + 1);
                w.int("bit_depth", d.depth as i64);
                w.footer();
            }
            w.footer();
        }
        w.footer();
    }
    w.footer();
}

fn show_tags(w: &mut Writer, sec: Sec, tags: &[(String, String)]) {
    if tags.is_empty() {
        return;
    }
    w.header(sec);
    for (k, v) in tags {
        w.str(k, v);
    }
    w.footer();
}

fn show_side_data(w: &mut Writer, sec: Sec, sd: &SideData, frame: bool) {
    match sd {
        SideData::DisplayMatrix(m) => {
            let name = if frame { "3x3 displaymatrix" } else { "Display Matrix" };
            w.header_typed(sec, name);
            w.str("side_data_type", name);
            w.str("displaymatrix", &info::display_matrix_text(m));
            let r = info::display_rotation(m);
            w.int("rotation", if r.is_nan() { 0 } else { r as i64 });
            w.footer();
        }
        SideData::Icc(_) => {
            w.header_typed(sec, "ICC Profile");
            w.str("side_data_type", "ICC Profile");
            w.footer();
        }
        SideData::Exif(n) => {
            w.header_typed(sec, "EXIF metadata");
            w.str("side_data_type", "EXIF metadata");
            w.int("size", *n as i64);
            w.footer();
        }
        SideData::Cropping(edges) => {
            w.header_typed(sec, "Frame Cropping");
            w.str("side_data_type", "Frame Cropping");
            for (key, n) in ["crop_top", "crop_bottom", "crop_left", "crop_right"].iter().zip(edges) {
                w.int(key, *n as i64);
            }
            w.footer();
        }
        SideData::Light(most, average) => {
            w.header_typed(sec, "Content light level metadata");
            w.str("side_data_type", "Content light level metadata");
            w.int("max_content", *most as i64);
            w.int("max_average", *average as i64);
            w.footer();
        }
        SideData::Mastering(m, reduced) => {
            w.header_typed(sec, "Mastering display metadata");
            w.str("side_data_type", "Mastering display metadata");
            let mut part = |key: &str, n: u32, d: i64| {
                let r = fffmpeg_core::Rational::new(n as i64, d);
                let r = if *reduced { r.reduced() } else { r };
                w.str(key, &format!("{}/{}", r.num, r.den));
            };
            let [green, blue, red] = m.primaries;
            for (name, (x, y)) in [("red", red), ("green", green), ("blue", blue), ("white_point", m.white)] {
                part(&format!("{name}_x"), x as u32, 50000);
                part(&format!("{name}_y"), y as u32, 50000);
            }
            part("min_luminance", m.min, 10000);
            part("max_luminance", m.max, 10000);
            w.footer();
        }
        SideData::Dovi(d) => {
            w.header_typed(sec, "DOVI configuration record");
            w.str("side_data_type", "DOVI configuration record");
            let n = info::dovi(d);
            let keys = [
                "dv_version_major",
                "dv_version_minor",
                "dv_profile",
                "dv_level",
                "rpu_present_flag",
                "el_present_flag",
                "bl_present_flag",
                "dv_bl_signal_compatibility_id",
            ];
            keys.iter().zip(n).for_each(|(key, n)| w.int(key, n as i64));
            w.str("dv_md_compression", ["none", "limited", "reserved", "extended"][n[8] as usize]);
            w.footer();
        }
        SideData::BitRates(most, buffer) => {
            w.header_typed(sec, "CPB properties");
            w.str("side_data_type", "CPB properties");
            w.int("max_bitrate", *most);
            w.int("min_bitrate", 0);
            w.int("avg_bitrate", 0);
            w.int("buffer_size", *buffer);
            w.int("vbv_delay", -1);
            w.footer();
        }
        SideData::Other(name) => {
            w.header_typed(sec, name);
            w.str("side_data_type", name);
            w.footer();
        }
    }
}

fn show_group(
    w: &mut Writer,
    cli: &Cli,
    i: usize,
    g: &info::GroupInfo,
    media: &Media,
    decoded: &dyn Fn(usize) -> bool,
) {
    let (grid, streams) = (&g.grid, g.streams());
    w.header(Sec::StreamGroup);
    w.int("index", i as i64);
    w.str("id", &format!("0x{:x}", grid.id));
    w.int("nb_streams", streams.len() as i64);
    w.str("type", "Tile Grid");
    if w.wants(Sec::StreamGroupComponents) {
        w.header(Sec::StreamGroupComponents);
        w.header_typed(Sec::StreamGroupComponent, "Tile Grid");
        w.int("nb_tiles", grid.tiles.len() as i64);
        w.int("coded_width", grid.coded_width as i64);
        w.int("coded_height", grid.coded_height as i64);
        w.int("horizontal_offset", 0);
        w.int("vertical_offset", 0);
        w.int("width", grid.width as i64);
        w.int("height", grid.height as i64);
        w.header(Sec::StreamGroupSubcomponents);
        for (s, x, y) in &grid.tiles {
            w.header_typed(Sec::StreamGroupSubcomponent, "tile_offset");
            // (its place in the group)
            w.int("stream_index", streams.iter().position(|i| i == s).unwrap_or(0) as i64);
            w.int("tile_horizontal_offset", *x as i64);
            w.int("tile_vertical_offset", *y as i64);
            w.footer();
        }
        w.footer();
        w.footer();
        w.footer();
    }
    if w.wants(Sec::StreamGroupDisposition) {
        show_disposition(w, Sec::StreamGroupDisposition, grid.default as u32);
    }
    if w.wants(Sec::StreamGroupStreams) {
        w.header(Sec::StreamGroupStreams);
        for i in streams {
            if let Some(s) = media.streams.get(i) {
                show_stream(w, cli, s, Within::Group, decoded(i));
            }
        }
        w.footer();
    }
    w.footer();
}

fn show_disposition(w: &mut Writer, sec: Sec, disposition: u32) {
    w.header(sec);
    for (bit, name) in DISPOSITIONS.iter().enumerate() {
        w.int(name, (disposition >> bit & 1) as i64);
    }
    w.footer();
}

/// Where a stream is shown.
#[derive(Clone, Copy)]
enum Within {
    File,
    Program,
    Group,
}

fn show_stream(w: &mut Writer, cli: &Cli, s: &StreamInfo, within: Within, decoded: bool) {
    let (sec, disp_sec, tags_sec) = match within {
        Within::Program => (Sec::ProgramStream, Sec::ProgramStreamDisposition, Sec::ProgramStreamTags),
        Within::File => (Sec::Stream, Sec::StreamDisposition, Sec::StreamTags),
        Within::Group => (Sec::StreamGroupStream, Sec::StreamGroupStreamDisposition, Sec::StreamGroupStreamTags),
    };
    w.header(sec);
    w.int("index", s.index as i64);
    w.str("codec_name", &s.codec_name);
    if !cli.bitexact {
        w.str("codec_long_name", &s.codec_long_name);
    }
    match &s.profile {
        // `-bitexact` prints the number in place of the name
        Some(p) if cli.bitexact => w.str("profile", &profile_number(&s.codec_name, p)),
        Some(p) => w.str("profile", p),
        None => w.opt("profile", "unknown"),
    }
    w.str("codec_type", s.kind());
    w.str("codec_tag_string", &super::fourcc_string(s.codec_tag));
    w.str("codec_tag", &format!("0x{:04x}", s.codec_tag));
    if let Some(m) = &s.mime {
        w.str("mime_codec_string", m);
    }
    match s.media {
        MediaType::Video => {
            w.int("width", s.width as i64);
            w.int("height", s.height as i64);
            let (cw, ch) = match (decoded, s.decoded_size) {
                (true, Some(size)) => size,
                _ => (s.coded_width, s.coded_height),
            };
            w.int("coded_width", cw as i64);
            w.int("coded_height", ch as i64);
            w.int("has_b_frames", s.has_b_frames);
            match (s.sar(), s.dar()) {
                (Some((sn, sd)), Some((dn, dd))) => {
                    w.str("sample_aspect_ratio", &format!("{sn}:{sd}"));
                    w.str("display_aspect_ratio", &format!("{dn}:{dd}"));
                }
                _ => {
                    w.opt("sample_aspect_ratio", "N/A");
                    w.opt("display_aspect_ratio", "N/A");
                }
            }
            match &s.pix_fmt {
                Some(f) => w.str("pix_fmt", f),
                None => w.opt("pix_fmt", "unknown"),
            }
            w.int("level", s.level);
            let named = |w: &mut Writer, key: &str, v: Option<&str>, none: &str| match v {
                Some(v) => w.str(key, v),
                None => w.opt(key, none),
            };
            named(w, "color_range", s.color_range, "unknown");
            named(w, "color_space", s.color_space, "unknown");
            named(w, "color_transfer", s.color_transfer, "unknown");
            named(w, "color_primaries", s.color_primaries, "unknown");
            named(w, "chroma_location", s.chroma_location, "unspecified");
            named(w, "field_order", s.field_order, "unknown");
            if decoded {
                w.int("refs", s.refs.max(1));
            }
        }
        MediaType::Audio => {
            match s.sample_fmt {
                Some(f) => w.str("sample_fmt", f),
                None => w.opt("sample_fmt", "unknown"),
            }
            w.val("sample_rate", s.sample_rate as i64, Unit::Hertz);
            w.int("channels", s.channels as i64);
            match &s.channel_layout {
                Some(l) => w.str("channel_layout", l),
                None => w.opt("channel_layout", "unknown"),
            }
            w.int("bits_per_sample", s.bits_per_sample);
            w.int("initial_padding", s.initial_padding);
        }
        MediaType::Subtitle => {
            if s.width > 0 {
                w.int("width", s.width as i64);
            } else {
                w.opt("width", "N/A");
            }
            if s.height > 0 {
                w.int("height", s.height as i64);
            } else {
                w.opt("height", "N/A");
            }
        }
        _ => {}
    }
    if !cli.no_private {
        for (k, v) in &s.private {
            w.str(k, v);
        }
    }
    match s.id {
        Some(id) => w.str("id", &format!("0x{id:x}")),
        None => w.opt("id", "N/A"),
    }
    w.q("r_frame_rate", s.r_frame_rate, '/');
    w.q("avg_frame_rate", s.avg_frame_rate, '/');
    w.q("time_base", s.time_base, '/');
    w.ts("start_pts", s.start_pts);
    w.time("start_time", s.start_pts, s.time_base);
    w.ts("duration_ts", s.duration_ts);
    w.time("duration", s.duration_ts, s.time_base);
    match s.bit_rate {
        Some(b) => w.val("bit_rate", b, Unit::BitPerSecond),
        None => w.opt("bit_rate", "N/A"),
    }
    w.opt("max_bit_rate", "N/A");
    match s.bits_per_raw_sample {
        Some(b) if b > 0 => w.str("bits_per_raw_sample", &b.to_string()),
        _ => w.opt("bits_per_raw_sample", "N/A"),
    }
    match s.nb_frames {
        Some(n) if n > 0 => w.str("nb_frames", &n.to_string()),
        _ => w.opt("nb_frames", "N/A"),
    }
    match s.nb_read_frames {
        Some(n) => w.str("nb_read_frames", &n.to_string()),
        None => w.opt("nb_read_frames", "N/A"),
    }
    match s.nb_read_packets {
        Some(n) => w.str("nb_read_packets", &n.to_string()),
        None => w.opt("nb_read_packets", "N/A"),
    }
    if cli.show_data {
        w.str("extradata", &hexdump(&s.extradata));
    }
    if s.extradata_size > 0 {
        w.int("extradata_size", s.extradata_size as i64);
        if let Some(h) = cli.show_data_hash.as_deref().and_then(|a| frames::data_hash(a, &s.extradata)) {
            w.str("extradata_hash", &h);
        }
    }
    if w.wants(disp_sec) {
        show_disposition(w, disp_sec, s.disposition);
    }
    if w.wants(tags_sec) {
        show_tags(w, tags_sec, &s.tags);
    }
    if !s.side_data.is_empty() {
        w.header(Sec::StreamSideDataList);
        for sd in &s.side_data {
            show_side_data(w, Sec::StreamSideData, sd, false);
        }
        w.footer();
    }
    w.footer();
}

fn show_format(w: &mut Writer, cli: &Cli, m: &Media) {
    let f = &m.format;
    w.header(Sec::Format);
    w.str("filename", cli.print_filename.as_deref().unwrap_or(&fffmpeg_core::redact::redact(&f.filename)));
    w.int("nb_streams", f.nb_streams as i64);
    w.int("nb_programs", f.nb_programs as i64);
    w.int("nb_stream_groups", m.groups.len() as i64);
    w.str("format_name", &f.format_name);
    if !cli.bitexact {
        w.str("format_long_name", &f.format_long_name);
    }
    w.time("start_time", f.start_time, Rational::new(1, 1_000_000));
    w.time("duration", f.duration, Rational::new(1, 1_000_000));
    match f.size {
        Some(s) => w.val("size", s as i64, Unit::Byte),
        None => w.opt("size", "N/A"),
    }
    match f.bit_rate {
        Some(b) if b > 0 => w.val("bit_rate", b, Unit::BitPerSecond),
        _ => w.opt("bit_rate", "N/A"),
    }
    w.int("probe_score", f.probe_score);
    if w.wants(Sec::FormatTags) {
        show_tags(w, Sec::FormatTags, &f.tags);
    }
    w.footer();
}

fn show_packet(w: &mut Writer, cli: &Cli, p: &Packet, s: &StreamInfo, side: &PacketSide) {
    w.header(Sec::Packet);
    w.str("codec_type", s.kind());
    w.int("stream_index", p.stream_index as i64);
    let tb = s.time_base;
    w.ts("pts", p.pts);
    w.time("pts_time", p.pts, tb);
    w.ts("dts", p.dts);
    w.time("dts_time", p.dts, tb);
    let dur = (p.duration != 0).then_some(p.duration);
    w.ts("duration", dur);
    w.time("duration_time", dur, tb);
    let size = match s.sample_bytes {
        0 => s.packet_size.unwrap_or(p.data.len()),
        n => p.duration.max(0) as usize * n,
    };
    w.val("size", size as i64, Unit::Byte);
    match p.pos {
        Some(pos) => w.str("pos", &pos.to_string()),
        None => w.opt("pos", "N/A"),
    }
    let key = p.key && !s.no_key_flag;
    let flags = format!("{}{}_", if key { 'K' } else { '_' }, if side.discard { 'D' } else { '_' });
    w.str("flags", &flags);
    if cli.show_data {
        w.str("data", &hexdump(&p.data));
    }
    if let Some(algo) = &cli.show_data_hash {
        if let Some(h) = frames::data_hash(algo, &p.data) {
            w.str("data_hash", &h);
        }
    }
    let has_side = side.skip_samples.is_some() || side.ts_stream_id.is_some();
    if has_side {
        w.header(Sec::PacketSideDataList);
        if let Some((skip, discard)) = side.skip_samples {
            w.header_typed(Sec::PacketSideData, "Skip Samples");
            w.str("side_data_type", "Skip Samples");
            w.int("skip_samples", skip);
            w.int("discard_padding", discard);
            w.int("skip_reason", 0);
            w.int("discard_reason", 0);
            w.footer();
        }
        if let Some(id) = side.ts_stream_id {
            w.header_typed(Sec::PacketSideData, "MPEGTS Stream ID");
            w.str("side_data_type", "MPEGTS Stream ID");
            w.int("id", id);
            w.footer();
        }
        w.footer();
    }
    w.footer();
}

/// ffmpeg's hex dump: an empty first line, then 16 bytes per line with their text.
fn hexdump(data: &[u8]) -> String {
    let mut s = String::from("\n");
    for (i, chunk) in data.chunks(16).enumerate() {
        s.push_str(&format!("{:08x}: ", i * 16));
        for k in 0..16 {
            match chunk.get(k) {
                Some(b) => s.push_str(&format!("{b:02x}")),
                None => s.push_str("  "),
            }
            if k % 2 == 1 {
                s.push(' ');
            }
        }
        s.push(' ');
        for b in chunk {
            s.push(if (0x20..0x7f).contains(b) { *b as char } else { '.' });
        }
        s.push('\n');
    }
    s
}

fn show_frame(w: &mut Writer, f: &FrameOut, s: &StreamInfo) {
    if s.media == MediaType::Subtitle {
        w.header(Sec::Subtitle);
        w.str("media_type", "subtitle");
        w.ts("pts", f.pts.map(|t| info::rescale_near(t, s.time_base)));
        w.time("pts_time", f.pts.map(|t| info::rescale_near(t, s.time_base)), Rational::new(1, 1_000_000));
        w.int("format", f.sub_format);
        w.int("start_display_time", 0);
        w.int("end_display_time", f.sub_end_display);
        w.int("num_rects", f.sub_rects);
        w.footer();
        return;
    }
    let tb = s.time_base;
    w.header(Sec::Frame);
    w.str("media_type", s.kind());
    w.int("stream_index", s.index as i64);
    w.int("key_frame", f.key as i64);
    w.ts("pts", f.pts);
    w.time("pts_time", f.pts, tb);
    w.ts("pkt_dts", f.pkt_dts);
    w.time("pkt_dts_time", f.pkt_dts, tb);
    w.ts("best_effort_timestamp", f.best_effort);
    w.time("best_effort_timestamp_time", f.best_effort, tb);
    let dur = (f.duration != 0).then_some(f.duration);
    w.ts("duration", dur);
    w.time("duration_time", dur, tb);
    match f.pkt_pos {
        Some(p) => w.str("pkt_pos", &p.to_string()),
        None => w.opt("pkt_pos", "N/A"),
    }
    if f.pkt_size > 0 {
        let size = match s.sample_bytes {
            0 => s.packet_size.unwrap_or(f.pkt_size),
            n => f.nb_samples.max(0) as usize * n,
        };
        w.val("pkt_size", size as i64, Unit::Byte);
    } else {
        w.opt("pkt_size", "N/A");
    }
    match s.media {
        MediaType::Video => {
            w.int("width", s.width as i64);
            w.int("height", s.height as i64);
            w.int("crop_top", 0);
            w.int("crop_bottom", 0);
            w.int("crop_left", 0);
            w.int("crop_right", 0);
            match &s.pix_fmt {
                Some(p) => w.str("pix_fmt", p),
                None => w.opt("pix_fmt", "unknown"),
            }
            match s.sar() {
                Some((n, d)) => w.str("sample_aspect_ratio", &format!("{n}:{d}")),
                None => w.opt("sample_aspect_ratio", "N/A"),
            }
            w.str("pict_type", &f.pict_type.to_string());
            w.int("interlaced_frame", f.interlaced as i64);
            w.int("top_field_first", f.top_field_first as i64);
            w.int("lossless", 0);
            w.int("repeat_pict", f.repeat_pict);
            let named = |w: &mut Writer, key: &str, v: Option<&str>, none: &str| match v {
                Some(v) => w.str(key, v),
                None => w.opt(key, none),
            };
            let (range, space) = match s.frame_color {
                Some((r, sp)) => (Some(r), Some(sp)),
                None => (s.color_range, s.color_space),
            };
            named(w, "color_range", range, "unknown");
            named(w, "color_space", space, "unknown");
            named(w, "color_primaries", s.color_primaries, "unknown");
            named(w, "color_transfer", s.color_transfer, "unknown");
            named(w, "chroma_location", s.chroma_location, "unspecified");
            let alpha = matches!(s.pix_fmt.as_deref(), Some("rgba" | "rgba64be" | "ya8" | "ya16be"));
            if alpha && matches!(s.codec_id, fffmpeg_core::CodecId::Png | fffmpeg_core::CodecId::Apng) {
                w.str("alpha_mode", "straight");
            } else {
                w.opt("alpha_mode", "unspecified");
            }
        }
        MediaType::Audio => {
            match s.sample_fmt {
                Some(p) => w.str("sample_fmt", p),
                None => w.opt("sample_fmt", "unknown"),
            }
            w.int("nb_samples", f.nb_samples);
            w.int("channels", s.channels as i64);
            match &s.channel_layout {
                Some(l) => w.str("channel_layout", l),
                None => w.opt("channel_layout", "unknown"),
            }
        }
        _ => {}
    }
    if w.wants(Sec::FrameTags) && !f.tags.is_empty() {
        show_tags(w, Sec::FrameTags, &f.tags);
    }
    if !f.side_data.is_empty() {
        w.header(Sec::FrameSideDataList);
        for sd in &f.side_data {
            show_side_data(w, Sec::FrameSideData, sd, true);
        }
        w.footer();
    }
    w.footer();
}

/// One `-read_intervals` interval.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Interval {
    start: Option<i64>,
    start_is_offset: bool,
    end: Option<i64>,
    end_is_offset: bool,
    /// `end` counts packets (`%+#N`).
    end_is_count: bool,
}

/// `%g` of a time in seconds, as ffmpeg prints timestamps in messages.
fn time_text(us: i64) -> String {
    let v = us as f64 / 1e6;
    let s = format!("{v:.6}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s.is_empty() || s == "-" {
        "0".into()
    } else {
        s.to_string()
    }
}

impl Interval {
    fn start_text(&self) -> String {
        match self.start {
            Some(s) => format!("{}{}", if self.start_is_offset { "+" } else { "" }, time_text(s)),
            None => "N/A".into(),
        }
    }
    fn end_text(&self) -> String {
        match self.end {
            Some(e) if self.end_is_count => format!("{}#{e}", if self.end_is_offset { "+" } else { "" }),
            Some(e) => format!("{}{}", if self.end_is_offset { "+" } else { "" }, time_text(e)),
            None => "N/A".into(),
        }
    }
}

fn parse_intervals(spec: &str) -> Result<Vec<Interval>, String> {
    let mut out = Vec::new();
    for (n, part) in spec.split(',').enumerate() {
        if part.is_empty() {
            return Err(format!("Invalid empty interval specification\nError parsing read interval #{n} ''"));
        }
        let failed = |why: String| format!("{why}\nError parsing read interval #{n} '{part}'");
        let mut iv = Interval::default();
        let (start, end) = match part.split_once('%') {
            Some((s, e)) => (s, Some(e)),
            None => (part, None),
        };
        if !start.is_empty() {
            let (s, off) = match start.strip_prefix('+') {
                Some(s) => (s, true),
                None => (start, false),
            };
            iv.start = Some(
                fffmpeg_core::rational::parse_time(s)
                    .ok_or_else(|| failed(format!("Invalid interval start specification '{s}'")))?,
            );
            iv.start_is_offset = off;
        }
        if let Some(e) = end.filter(|e| !e.is_empty()) {
            let (e, off) = match e.strip_prefix('+') {
                Some(e) => (e, true),
                None => (e, false),
            };
            iv.end_is_offset = off;
            if let (true, Some(count)) = (off, e.strip_prefix('#')) {
                iv.end_is_count = true;
                iv.end = Some(match count.parse::<i64>() {
                    Ok(c) if c >= 0 => c,
                    Err(_) if count.is_empty() => 0,
                    // ffprobe reports this and reads nothing in the interval
                    _ => {
                        log_error!("Invalid or negative value '{count}' for duration number of frames");
                        0
                    }
                });
            } else {
                iv.end = Some(
                    fffmpeg_core::rational::parse_time(e)
                        .ok_or_else(|| failed(format!("Invalid interval end/duration specification '{e}'")))?,
                );
            }
        }
        out.push(iv);
    }
    Ok(out)
}

/// Frame a seek to `us` lands on in ffmpeg's YUV4MPEG demuxer: the timestamp is rounded to
/// the frame grid and the frame before it is read.
fn y4m_seek_frame(us: i64, rate: Rational) -> i64 {
    let den = 1_000_000 * rate.den as i128;
    ((us as i128 * rate.num as i128 * 2 + den) / (2 * den)) as i64 - 1
}

/// Index of the event ffmpeg's subtitle queue resumes with for a seek to `ts`: `cues` are
/// (start, duration) in microseconds, in order. Its search never settles on the last event
/// of several, and events still showing at the one found are included.
fn subtitle_seek_index(cues: &[(i64, i64)], ts: i64) -> usize {
    if cues.is_empty() {
        return 0;
    }
    let (mut lo, mut hi) = (0, cues.len() - 1);
    while hi > lo + 1 {
        let mid = (lo + hi) / 2;
        if cues[mid].0 <= ts {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let mut idx = lo;
    let selected = cues[idx].0;
    for i in (0..idx).rev() {
        let (pts, duration) = cues[i];
        if duration <= 0 {
            continue;
        }
        if pts > selected - duration {
            idx = i;
        } else {
            break;
        }
    }
    idx
}

struct Reader<'a> {
    cli: &'a Cli,
    media: &'a mut Media,
    selected: Vec<bool>,
    show_packets: bool,
    show_frames: bool,
    read_frames: bool,
    decoders: Vec<frames::FrameMaker>,
    packet_state: Vec<frames::PacketState>,
    nb_packets: Vec<u64>,
    nb_frames: Vec<u64>,
    cur_ts: Option<i64>,
    skip_packets: usize,
    pcm: bool,
    gif: Option<frames::GifPackets>,
    /// MPEG-TS video packets wait for the next one of their stream, as they do in ffmpeg
    /// where the parser only knows a picture is complete when the next one starts.
    held: Vec<Option<fffmpeg_core::Packet>>,
    hold: bool,
    drained: bool,
    text_subtitles: bool,
    wait_video: bool,
    raw_aac: bool,
    aac_rate: Vec<i64>,
}

impl Reader<'_> {
    fn emit(&mut self, w: &mut Writer, i: usize, out: Vec<FrameOut>) {
        for f in out {
            self.nb_frames[i] += 1;
            if self.show_frames {
                show_frame(w, &f, &self.media.streams[i]);
            }
        }
    }

    fn read(&mut self, d: &mut dyn Demuxer) -> fffmpeg_core::Result<fffmpeg_core::Packet> {
        loop {
            if self.drained {
                return match self.held.iter_mut().find_map(|h| h.take()) {
                    Some(p) => Ok(p),
                    None => Err(Error::Eof),
                };
            }
            match d.read_packet() {
                Ok(mut p) => {
                    if let Some(gif) = &self.gif {
                        gif.repacket(&mut p);
                    }
                    let i = p.stream_index;
                    if self.media.streams.get(i).is_some_and(|s| s.disposition & info::DISP_ATTACHED_PIC != 0) {
                        // a cover picture has no time
                        (p.pts, p.dts, p.duration) = (None, None, 0);
                    }
                    let parsed = self.hold
                        && self.media.streams.get(i).is_some_and(|s| {
                            s.media == MediaType::Video
                                && matches!(
                                    s.codec_id,
                                    fffmpeg_core::CodecId::H264
                                        | fffmpeg_core::CodecId::Hevc
                                        | fffmpeg_core::CodecId::Mpeg2Video
                                        | fffmpeg_core::CodecId::Mpeg1Video
                                )
                        });
                    if !parsed {
                        return Ok(p);
                    }
                    if let Some(prev) = self.held[i].replace(p) {
                        return Ok(prev);
                    }
                }
                Err(Error::Eof) => self.drained = true,
                Err(e) => return Err(e),
            }
        }
    }

    fn interval(&mut self, w: &mut Writer, d: &mut dyn Demuxer, iv: &Interval) -> Result<(), Failure> {
        let mut start = None;
        self.skip_packets = 0;
        if let Some(s) = iv.start {
            let target = if iv.start_is_offset {
                match self.cur_ts {
                    Some(cur) => cur + s,
                    None => {
                        log_error!("Could not seek to relative position since current timestamp is not defined");
                        return Err(Failure::invalid_argument());
                    }
                }
            } else {
                s
            };
            // ffmpeg cannot seek in these: no index and no way to guess a position
            let unseekable = matches!(
                self.media.format.format_name.as_str(),
                "h264" | "hevc" | "m4v" | "mpegvideo" | "image2" | "mjpeg"
            );
            // where the demuxer was really sent
            let mut landed = target;
            let sought = if unseekable {
                Err(Failure { code: -1, text: "Operation not permitted".into(), detail: None })
            } else {
                // PCM is cut at the sample nearest to the target (ffmpeg rounds the timestamp
                // to the time base of the stream first)
                let rate = self.media.streams.first().map_or(0, |s| s.sample_rate as i64);
                let exact = if self.pcm && rate > 0 && target > 0 {
                    let sample = (target * rate + 500_000) / 1_000_000;
                    (sample * 1_000_000 + rate - 1) / rate
                } else {
                    target
                };
                // past the end of an audio file, ffmpeg's index lookup settles on the last frame
                let f = &self.media.format;
                let end = f.start_time.unwrap_or(0) + f.duration.unwrap_or(i64::MAX / 2);
                let audio_only = self.media.streams.iter().all(|s| s.media == MediaType::Audio);
                let last = exact >= end
                    && audio_only
                    && matches!(f.format_name.as_str(), "mp3" | "flac" | "mov,mp4,m4a,3gp,3g2,mj2");
                let rate = self.media.streams.first().map(|s| s.r_frame_rate).filter(|r| r.num > 0 && r.den > 0);
                let go = match (f.format_name.as_str(), rate) {
                    _ if last => end - 1,
                    // frames are counted from the rounded timestamp, one back
                    ("yuv4mpegpipe", Some(r)) => {
                        let frame = (y4m_seek_frame(exact, r)).max(0);
                        frame * 1_000_000 * r.den / r.num
                    }
                    _ => exact,
                };
                if last {
                    landed = go;
                }
                let mut done = d.seek(go).map_err(|e| Failure::from_error(&e));
                match f.format_name.as_str() {
                    // the length of raw AAC is an estimate: past the last packet, ffmpeg's
                    // index gives that packet
                    "aac" if done.is_ok() => {
                        let _ = d.seek(0);
                        let (mut n, mut last_start) = (0usize, 0i64);
                        while let Ok(p) = d.read_packet() {
                            n += 1;
                            last_start = info::rescale_near(p.pts.unwrap_or(0), p.time_base);
                        }
                        if n > 0 && exact >= last_start {
                            self.skip_packets = n - 1;
                            landed = 0;
                            done = d.seek(0).map_err(|e| Failure::from_error(&e));
                        } else {
                            done = d.seek(go).map_err(|e| Failure::from_error(&e));
                        }
                    }
                    // nothing is indexed past the last tag
                    "flv" if exact >= end => self.skip_packets = usize::MAX,
                    _ => {}
                }
                if done.is_ok() && self.text_subtitles {
                    // ffmpeg keeps the events of a text subtitle file in a queue and seeks in it
                    let mut cues = Vec::new();
                    let _ = d.seek(0);
                    while let Ok(p) = d.read_packet() {
                        let us = |t: i64| info::rescale_near(t, p.time_base);
                        cues.push((us(p.pts.unwrap_or(0)), us(p.duration)));
                        if cues.len() > 1_000_000 {
                            break;
                        }
                    }
                    let _ = d.seek(0);
                    self.skip_packets = subtitle_seek_index(&cues, target);
                    landed = i64::MIN;
                }
                done
            };
            if let Err(f) = sought {
                log_error!("Could not seek to position {target}: {}", f.text);
                return Err(f);
            }
            let video = self.media.streams.iter().any(|s| s.media == MediaType::Video && !s.hidden);
            for (i, dec) in self.decoders.iter_mut().enumerate() {
                dec.reset(&self.media.streams[i], &self.media.format.format_name);
                self.packet_state[i].after_seek(&self.media.streams[i], landed, video);
            }
            self.held.iter_mut().for_each(|h| *h = None);
            self.drained = false;
            // ffmpeg's Matroska demuxer resumes at the video key frame the cues point to
            self.wait_video = video && self.media.format.format_name == "matroska,webm";
        }
        let mut end = if iv.end_is_offset { None } else { iv.end };
        let mut count = 0i64;
        loop {
            if w.failed() {
                break;
            }
            let p = match self.read(d) {
                Ok(_) if self.skip_packets > 0 => {
                    self.skip_packets = self.skip_packets.saturating_sub(1);
                    continue;
                }
                Ok(p) => p,
                Err(Error::Again) => continue,
                Err(Error::Eof) => break,
                Err(e) => {
                    log_error!("{}: {e}", self.media.format.filename);
                    break;
                }
            };
            let i = p.stream_index;
            if i >= self.selected.len() {
                continue;
            }
            if self.wait_video {
                if self.media.streams[i].media != MediaType::Video {
                    continue;
                }
                self.wait_video = false;
            }
            if !self.selected[i] {
                continue;
            }
            let (p, side) = self.packet_state[i].next(p, &self.media.streams[i]);
            if self.packet_state[i].before_seek_point(&p) {
                continue;
            }
            let tb = self.media.streams[i].time_base;
            if let Some(t) = p.pts.or(p.dts) {
                self.cur_ts = Some(info::rescale_near(t, tb));
            }
            if start.is_none() {
                start = self.cur_ts;
            }
            if let (Some(s), None, true, false) = (start, end, iv.end_is_offset, iv.end_is_count) {
                end = iv.end.map(|e| s + e);
            }
            if iv.end_is_count {
                if count >= iv.end.unwrap_or(0) {
                    break;
                }
            } else if let (Some(e), Some(cur)) = (end, self.cur_ts) {
                if cur >= e {
                    break;
                }
            }
            count += 1;
            self.nb_packets[i] += 1;
            {
                // what the demuxer learns while the packets go by
                let st = &mut self.media.streams[i];
                if st.media == MediaType::Subtitle && st.start_pts.is_none() && self.text_subtitles {
                    st.start_pts = p.pts;
                }
                if self.raw_aac && st.sample_rate > 0 {
                    let bits = p.data.len() as i64 * 8 * st.sample_rate as i64 / 1024;
                    self.aac_rate[i] += (bits - self.aac_rate[i]) / self.nb_packets[i] as i64;
                    st.bit_rate = Some(self.aac_rate[i]);
                }
            }
            if self.show_packets {
                show_packet(w, self.cli, &p, &self.media.streams[i], &side);
            }
            if self.read_frames {
                let out = self.decoders[i].send(&p, &side, &self.media.streams[i]);
                self.emit(w, i, out);
            }
        }
        if self.read_frames {
            for i in 0..self.decoders.len() {
                if self.selected[i] {
                    let out = self.decoders[i].flush(&self.media.streams[i]);
                    self.emit(w, i, out);
                }
            }
        }
        Ok(())
    }
}

/// The value ffmpeg stores for a profile it names `name`.
fn profile_number(codec: &str, name: &str) -> String {
    let n = match (codec, name) {
        ("h264", "Baseline") => 66,
        ("h264", "Constrained Baseline") => 578,
        ("h264", "Main") => 77,
        ("h264", "Extended") => 88,
        ("h264", "High") => 100,
        ("h264", "High 10") => 110,
        ("h264", "High 10 Intra") => 2158,
        ("h264", "High 4:2:2") => 122,
        ("h264", "High 4:2:2 Intra") => 2170,
        ("h264", "High 4:4:4") => 144,
        ("h264", "High 4:4:4 Predictive") => 244,
        ("h264", "High 4:4:4 Intra") => 2292,
        ("h264", "CAVLC 4:4:4") => 44,
        ("aac", "Main") => 0,
        ("aac", "LC") => 1,
        ("aac", "SSR") => 2,
        ("aac", "LTP") => 3,
        ("aac", "HE-AAC") => 4,
        ("aac", "LD") => 22,
        ("aac", "HE-AACv2") => 28,
        ("aac", "ELD") => 38,
        ("hevc", "Main") => 1,
        ("hevc", "Main 10") => 2,
        ("hevc", "Main Still Picture") => 3,
        ("hevc", "Rext") => 4,
        ("mjpeg", "Baseline") => 192,
        ("mjpeg", "Sequential") => 193,
        ("mjpeg", "Progressive") => 194,
        ("mjpeg", "Lossless") => 195,
        ("mpeg4", "Simple Profile") => 0,
        ("mpeg4", "Simple Scalable Profile") => 1,
        ("mpeg4", "Core Profile") => 2,
        ("mpeg4", "Main Profile") => 3,
        ("mpeg4", "N-bit Profile") => 4,
        ("mpeg4", "Scalable Texture Profile") => 5,
        ("mpeg4", "Simple Face Animation Profile") => 6,
        ("mpeg4", "Basic Animated Texture Profile") => 7,
        ("mpeg4", "Hybrid Profile") => 8,
        ("mpeg4", "Advanced Real Time Simple Profile") => 9,
        ("mpeg4", "Code Scalable Profile") => 10,
        ("mpeg4", "Advanced Coding Profile") => 11,
        ("mpeg4", "Advanced Core Profile") => 12,
        ("mpeg4", "Advanced Scalable Texture Profile") => 13,
        ("mpeg4", "Simple Studio Profile") => 14,
        ("mpeg4", "Advanced Simple Profile") => 15,
        ("mpeg2video", "Simple") => 5,
        ("mpeg2video", "Main") => 4,
        ("mpeg2video", "High") => 1,
        ("eac3", "Dolby Digital Plus + Dolby Atmos") => 30,
        _ => return name.strip_prefix("Profile ").unwrap_or(name).to_string(),
    };
    n.to_string()
}

/// A parsed stream specifier: every part must match, then `index` picks among the matches.
#[derive(Default)]
struct StreamSpec {
    media: Option<MediaType>,
    no_pictures: bool,
    program: Option<i64>,
    id: Option<u64>,
    tag: Option<(String, Option<String>)>,
    index: Option<usize>,
}

fn parse_stream_spec(spec: &str) -> Option<StreamSpec> {
    let mut out = StreamSpec::default();
    let mut rest = spec;
    let number =
        |v: &str| v.strip_prefix("0x").map_or_else(|| v.parse::<u64>().ok(), |h| u64::from_str_radix(h, 16).ok());
    while !rest.is_empty() {
        let (part, tail) = rest.split_once(':').unwrap_or((rest, ""));
        if part.as_bytes()[0].is_ascii_digit() {
            // the index ends the specifier
            out.index = Some(part.parse().ok()?);
            return tail.is_empty().then_some(out);
        }
        rest = tail;
        match part {
            "v" | "V" | "a" | "s" | "d" | "t" if out.media.is_none() => {
                out.media = Some(match part {
                    "v" | "V" => MediaType::Video,
                    "a" => MediaType::Audio,
                    "s" => MediaType::Subtitle,
                    "d" => MediaType::Data,
                    _ => MediaType::Attachment,
                });
                out.no_pictures = part == "V";
            }
            "p" => {
                let (id, tail) = rest.split_once(':').unwrap_or((rest, ""));
                out.program = Some(id.parse().ok()?);
                rest = tail;
            }
            "i" => {
                let (id, tail) = rest.split_once(':').unwrap_or((rest, ""));
                out.id = Some(number(id)?);
                rest = tail;
            }
            "m" => {
                let (key, tail) = rest.split_once(':').unwrap_or((rest, ""));
                if key.is_empty() {
                    return None;
                }
                let (value, tail) = match tail {
                    "" => (None, ""),
                    t => {
                        let (v, t2) = t.split_once(':').unwrap_or((t, ""));
                        (Some(v.to_string()), t2)
                    }
                };
                out.tag = Some((key.to_string(), value));
                rest = tail;
            }
            "u" => {}
            _ if part.starts_with('#') => out.id = Some(number(&part[1..])?),
            _ => return None,
        }
    }
    Some(out)
}

fn select_streams(spec: Option<&str>, media: &Media) -> Result<Vec<bool>, String> {
    let n = media.streams.len();
    let Some(spec) = spec else { return Ok(vec![true; n]) };
    let Some(parsed) = parse_stream_spec(spec) else {
        return Err(format!(
            "[{} @ {:p}] Invalid stream specifier: {spec}.",
            media.format.format_name, media as *const Media
        ));
    };
    let mut out = vec![false; n];
    let mut seen = 0;
    for (i, s) in media.streams.iter().enumerate() {
        let matches = parsed.media.is_none_or(|m| m == s.media)
            && !(parsed.no_pictures && s.disposition & info::DISP_ATTACHED_PIC != 0)
            && parsed.program.is_none_or(|id| media.programs.iter().any(|p| p.id == id && p.streams.contains(&i)))
            && parsed.id.is_none_or(|id| s.id == Some(id))
            && parsed.tag.as_ref().is_none_or(|(k, v)| {
                s.tags.iter().any(|(tk, tv)| tk.eq_ignore_ascii_case(k) && v.as_ref().is_none_or(|v| v == tv))
            });
        if matches {
            out[i] = parsed.index.is_none_or(|want| want == seen);
            seen += 1;
        }
    }
    Ok(out)
}

fn probe_file(w: &mut Writer, cli: &Cli, url: &str) -> Result<(), Failure> {
    let mut options = cli.av.clone();
    for (short, long) in [("ch_layout", "channels")] {
        if let Some(v) = options.get(short).map(str::to_string) {
            if !options.contains(long) {
                let v = if short == "ch_layout" {
                    fffmpeg_core::sample::parse_channel_layout(&v).map_or(v.clone(), |c| c.to_string())
                } else {
                    v
                };
                options.set(long, v);
            }
        }
    }
    // `-ar` is an option of the decoder: a headerless PCM demuxer keeps its own rate
    let demux_options = {
        let mut o = options.clone();
        o.remove("ar");
        o
    };
    let sel = &cli.sel;
    let packets = sel.wants(Sec::Packets) || sel.wants(Sec::Frames) || cli.count_frames || cli.count_packets;
    let opened = super::open::open(url, cli.format.as_deref(), &demux_options, packets);
    let (desc, mut demuxer, probe_url) = match opened {
        Ok(v) => v,
        Err(f) => {
            if let Some(detail) = &f.detail {
                log_error!("{detail}");
            }
            log_error!("{url}: {}", f.text);
            return Err(f);
        }
    };
    let mut media = info::analyze(&probe_url, desc, demuxer.as_ref(), &options);
    // nothing was probed when the format was named
    if cli.format.is_some() && !matches!(media.format.format_name.as_str(), "image2" | "lavfi") {
        media.format.probe_score = 0;
    }
    // ffprobe reads `-` through its fd: protocol
    let fd = url == "-";
    let url = if fd { "fd:" } else { url };
    media.format.filename = url.to_string();
    if probe_url != url && !(fd && super::open::stdin_is_file()) {
        super::quirks::piped(&mut media, fd);
    }
    for (level, text) in &media.warnings {
        if log::enabled(*level) {
            log::raw(*level, &format!("{text}\n"));
        }
    }
    media.warnings.clear();
    if log::enabled(log::INFO) {
        log::raw(log::INFO, &super::dump_media(0, url, &media));
    }
    for s in &media.streams {
        // ffprobe opens a decoder for every stream
        if s.codec_id == fffmpeg_core::CodecId::BinData {
            crate::log_warn!("Unsupported codec with id 98314 for input stream {}", s.index);
        }
    }
    let selected = match select_streams(cli.select.as_deref(), &media) {
        Ok(s) => s,
        Err(e) => {
            log_error!("{e}");
            return Err(Failure::invalid_argument());
        }
    };
    let sel = &cli.sel;
    let show_frames = sel.wants(Sec::Frames);
    let show_packets = sel.wants(Sec::Packets);
    let read_frames = show_frames || cli.count_frames;
    let read_packets = show_packets || cli.count_packets;
    let mut result = Ok(());
    if read_frames || read_packets {
        let intervals = cli.intervals.clone().unwrap_or_else(|| vec![Interval::default()]);
        let n = media.streams.len();
        let skip_nokey = options.get("skip_frame").is_some_and(|v| v == "nokey");
        let mut reader = Reader {
            cli,
            selected: selected.clone(),
            show_packets,
            show_frames,
            read_frames,
            decoders: media.streams.iter().map(|s| frames::FrameMaker::new(s, skip_nokey)).collect(),
            packet_state: media
                .streams
                .iter()
                .map(|s| frames::PacketState::new(s, &media.format.format_name))
                .collect(),
            nb_packets: vec![0; n],
            nb_frames: vec![0; n],
            cur_ts: media.format.start_time,
            skip_packets: 0,
            pcm: desc.name == "wav"
                || media.streams.first().is_some_and(|s| s.codec_name.starts_with("pcm_")) && media.streams.len() == 1,
            held: vec![None; n],
            hold: media.format.format_name == "mpegts",
            drained: false,
            text_subtitles: matches!(desc.name, "srt" | "ass" | "webvtt" | "subviewer" | "microdvd"),
            wait_video: false,
            raw_aac: desc.name == "aac",
            gif: (desc.name == "gif").then(|| frames::GifPackets::read(&probe_url)).flatten(),
            aac_rate: vec![0; n],
            media: &mut media,
        };
        if show_frames || show_packets {
            w.header(if show_frames && show_packets {
                Sec::PacketsAndFrames
            } else if show_packets {
                Sec::Packets
            } else {
                Sec::Frames
            });
        }
        for (n, iv) in intervals.iter().enumerate() {
            if let Err(f) = reader.interval(w, demuxer.as_mut(), iv) {
                log_error!("Could not read packets in interval id:{n} start:{} end:{}", iv.start_text(), iv.end_text());
                result = Err(f);
                break;
            }
        }
        if show_frames || show_packets {
            w.footer();
        }
        let (np, nf) = (reader.nb_packets, reader.nb_frames);
        for (i, s) in media.streams.iter_mut().enumerate() {
            // ffprobe prints N/A for a count of zero
            if read_packets {
                s.nb_read_packets = Some(np[i]).filter(|n| *n > 0);
            }
            if read_frames {
                s.nb_read_frames = Some(nf[i]).filter(|n| *n > 0);
            }
        }
    }
    result?;
    let decoded = |i: usize| read_frames && media.streams[i].nb_read_frames.unwrap_or(0) > 0;
    if sel.wants(Sec::Programs) {
        w.header(Sec::Programs);
        for p in &media.programs {
            w.header(Sec::Program);
            w.int("program_id", p.id);
            w.int("program_num", p.num);
            w.int("nb_streams", p.streams.len() as i64);
            w.int("pmt_pid", p.pmt_pid);
            w.int("pcr_pid", p.pcr_pid);
            if w.wants(Sec::ProgramTags) {
                show_tags(w, Sec::ProgramTags, &p.tags);
            }
            w.header(Sec::ProgramStreams);
            for &i in &p.streams {
                if selected.get(i) == Some(&true) {
                    show_stream(w, cli, &media.streams[i], Within::Program, decoded(i));
                }
            }
            w.footer();
            w.footer();
        }
        w.footer();
    }
    if sel.wants(Sec::StreamGroups) {
        w.header(Sec::StreamGroups);
        for (i, g) in media.groups.iter().enumerate() {
            show_group(w, cli, i, g, &media, &decoded);
        }
        w.footer();
    }
    if sel.wants(Sec::Streams) {
        w.header(Sec::Streams);
        for (i, s) in media.streams.iter().enumerate() {
            if selected[i] {
                show_stream(w, cli, s, Within::File, decoded(i));
            }
        }
        w.footer();
    }
    if sel.wants(Sec::Chapters) {
        w.header(Sec::Chapters);
        for c in &media.chapters {
            w.header(Sec::Chapter);
            w.int("id", c.id);
            w.q("time_base", c.time_base, '/');
            w.int("start", c.start);
            w.time("start_time", Some(c.start), c.time_base);
            w.int("end", c.end);
            w.time("end_time", Some(c.end), c.time_base);
            if w.wants(Sec::ChapterTags) {
                show_tags(w, Sec::ChapterTags, &c.tags);
            }
            w.footer();
        }
        w.footer();
    }
    if sel.wants(Sec::Format) {
        show_format(w, cli, &media);
    }
    let _ = std::io::stderr().flush();
    let _ = open_demuxer;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intervals_parse_like_ffprobe() {
        let one = |s: &str| parse_intervals(s).map(|v| v[0]);
        assert_eq!(one("10").unwrap(), Interval { start: Some(10_000_000), ..Default::default() });
        assert_eq!(
            one("+1.5%+#20").unwrap(),
            Interval {
                start: Some(1_500_000),
                start_is_offset: true,
                end: Some(20),
                end_is_offset: true,
                end_is_count: true
            }
        );
        assert_eq!(one("%0:0:2").unwrap(), Interval { end: Some(2_000_000), ..Default::default() });
        assert_eq!(parse_intervals("1%2,3%+0.5").unwrap().len(), 2);
        assert_eq!(
            parse_intervals("abc").unwrap_err(),
            "Invalid interval start specification 'abc'\nError parsing read interval #0 'abc'"
        );
        assert_eq!(
            parse_intervals("1,2%x").unwrap_err(),
            "Invalid interval end/duration specification 'x'\nError parsing read interval #1 '2%x'"
        );
        assert_eq!(
            parse_intervals("").unwrap_err(),
            "Invalid empty interval specification\nError parsing read interval #0 ''"
        );
        // a count that is not a number is reported, and the interval reads nothing
        assert_eq!(one("%+#x").unwrap().end, Some(0));
    }

    #[test]
    fn seeks_land_where_ffmpeg_lands() {
        // three subtitle events: 0.5 s for 1 s, 2 s for 1.2 s, 3.3 s for 0.6 s
        let cues = [(500_000, 1_000_000), (2_000_000, 1_200_000), (3_300_000, 600_000)];
        let at = |ts| subtitle_seek_index(&cues, ts);
        assert_eq!((at(0), at(1_900_000), at(2_000_000), at(3_400_000), at(99_000_000)), (0, 0, 1, 1, 1));
        assert_eq!(subtitle_seek_index(&[], 5), 0);
        assert_eq!(subtitle_seek_index(&[(7, 1)], 0), 0);
        // an event that still shows when the one found starts is read too
        assert_eq!(subtitle_seek_index(&[(0, 5_000_000), (1_000_000, 500_000), (9_000_000, 1)], 2_000_000), 0);
        // 25 fps: 0.05 s is frame 0, 0.06 s frame 1, 1.01 s frame 24, 1.02 s frame 25
        let fps = Rational::new(25, 1);
        let frame = |us| y4m_seek_frame(us, fps);
        assert_eq!((frame(50_000), frame(60_000), frame(1_010_000), frame(1_020_000)), (0, 1, 24, 25));
        assert_eq!(frame(0), -1);
    }

    #[test]
    fn stream_specifiers_parse_like_ffmpeg() {
        let s = parse_stream_spec("a:m:language:eng").unwrap();
        assert_eq!(s.media, Some(MediaType::Audio));
        assert_eq!(s.tag, Some(("language".to_string(), Some("eng".to_string()))));
        let s = parse_stream_spec("v:1").unwrap();
        assert_eq!((s.media, s.index), (Some(MediaType::Video), Some(1)));
        assert_eq!(parse_stream_spec("#0x1e0").unwrap().id, Some(0x1e0));
        assert_eq!(parse_stream_spec("i:256").unwrap().id, Some(256));
        assert_eq!(parse_stream_spec("p:1:a").unwrap().program, Some(1));
        assert!(parse_stream_spec("V").unwrap().no_pictures);
        assert_eq!(parse_stream_spec("2").unwrap().index, Some(2));
        assert!(parse_stream_spec("x").is_none());
        assert!(parse_stream_spec("0:v").is_none());
        assert!(parse_stream_spec("m:").is_none());
    }

    #[test]
    fn bitexact_profiles_are_numbers() {
        assert_eq!(profile_number("h264", "High"), "100");
        assert_eq!(profile_number("aac", "LC"), "1");
        assert_eq!(profile_number("vp9", "Profile 0"), "0");
        assert_eq!(profile_number("mjpeg", "Baseline"), "192");
    }

    #[test]
    fn arguments_are_checked_like_ffprobe() {
        let parse = |a: &[&str]| parse_args(&a.iter().map(|s| s.to_string()).collect::<Vec<_>>());
        let fail = |a: &[&str]| match parse(a) {
            Err(Early::Fail(m)) => m,
            _ => panic!("{a:?} should be rejected"),
        };
        assert!(parse(&["-v", "error", "in.mp4", "-show_format", "-of", "json"]).is_ok());
        assert_eq!(
            fail(&["a.mp4", "b.mp4"]),
            "Argument 'b.mp4' provided as input filename, but 'a.mp4' was already specified."
        );
        assert_eq!(
            fail(&["-show_entries", "nosuch=1", "a.mp4"]),
            "No match for section 'nosuch'\nFailed to set value 'nosuch=1' for option 'show_entries': Invalid argument"
        );
        assert_eq!(fail(&["-of"]), "Missing argument for option 'of'");
        assert!(fail(&["-read_intervals", "1%2%3", "a.mp4"])
            .starts_with("Invalid interval end/duration specification '2%3'"));
        // nothing is accepted and ignored
        assert!(fail(&["-show_log", "16", "a.mp4"]).contains("not supported"));
    }
}
