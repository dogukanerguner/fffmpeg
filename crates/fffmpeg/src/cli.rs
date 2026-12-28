//! ffmpeg-compatible command line parsing.
//!
//! `fffmpeg [global options] {[input options] -i input}... {[output options] output}...`
use fffmpeg_core::{Error, MediaType, Options, Result};

/// One parsed option: `-c:v:0 libx264` → name `c`, spec `v:0`, value `libx264`.
#[derive(Clone, Debug, PartialEq)]
pub struct Opt {
    pub name: String,
    pub spec: String,
    pub value: String,
}

#[derive(Clone, Debug, Default)]
pub struct FileOpts {
    pub url: String,
    pub opts: Vec<Opt>,
}

#[derive(Clone, Debug, Default)]
pub struct CommandLine {
    pub global: Vec<Opt>,
    pub inputs: Vec<FileOpts>,
    pub outputs: Vec<FileOpts>,
    /// Options were given after the last output file (they apply to nothing).
    pub trailing: bool,
    /// Remarks on old spellings, to be printed as warnings.
    pub remarks: Vec<&'static str>,
}

/// Options that take no argument.
const FLAGS: &[&str] = &[
    "y",
    "n",
    "an",
    "vn",
    "sn",
    "dn",
    "hide_banner",
    "stdin",
    "stats",
    "shortest",
    "copyts",
    "benchmark",
    "benchmark_all",
    "re",
    "accurate_seek",
    "version",
    "formats",
    "codecs",
    "encoders",
    "decoders",
    "filters",
    "pix_fmts",
    "sample_fmts",
    "layouts",
    "h",
    "help",
    "?",
    "L",
    "protocols",
    "bsfs",
    "devices",
    "hwaccels",
    "buildconf",
    "demuxers",
    "muxers",
    "report",
    "ignore_unknown",
    "copy_unknown",
    "autorotate",
    "start_at_zero",
    "bitexact",
    "dump",
    "hex",
    "find_stream_info",
    "xerror",
    "debug_ts",
    "qphist",
    "recast_media",
    "fix_sub_duration",
    "print_graphs",
    "copyinkf",
    "force_fps",
    "autoscale",
    "display_hflip",
    "display_vflip",
    "license",
    "colors",
    "dispositions",
    "vstats",
    "plan",
    "json",
];

/// Options that apply to the whole run rather than to the next file.
const GLOBALS: &[&str] = &[
    "vsync",
    "y",
    "n",
    "hide_banner",
    "loglevel",
    "stats",
    "progress",
    "filter_complex",
    "benchmark",
    "benchmark_all",
    "stdin",
    "filter_threads",
    "filter_complex_threads",
    "version",
    "formats",
    "codecs",
    "encoders",
    "decoders",
    "filters",
    "pix_fmts",
    "sample_fmts",
    "layouts",
    "h",
    "help",
    "?",
    "L",
    "protocols",
    "bsfs",
    "devices",
    "hwaccels",
    "buildconf",
    "demuxers",
    "muxers",
    "report",
    "stats_period",
    "max_alloc",
    "xerror",
    "plan",
    "json",
    "max_error_rate",
    "debug_ts",
    "print_graphs",
    "license",
    "colors",
    "dispositions",
    "ignore_unknown",
    "copy_unknown",
    "sdp_file",
    "frame_drop_threshold",
    "abort_on",
    "copyts",
    "start_at_zero",
    "vstats",
    "vstats_file",
    "cpuflags",
    "cpucount",
];

fn normalize(name: &str, spec: &str) -> (String, String) {
    let with = |n: &str, s: &str| (n.to_string(), if spec.is_empty() { s.to_string() } else { format!("{s}:{spec}") });
    match name {
        "vcodec" => with("c", "v"),
        "acodec" => with("c", "a"),
        "scodec" => with("c", "s"),
        "dcodec" => with("c", "d"),
        "codec" => (String::from("c"), spec.to_string()),
        "vf" => with("filter", "v"),
        "af" => with("filter", "a"),
        "vframes" => with("frames", "v"),
        "aframes" => with("frames", "a"),
        "dframes" => with("frames", "d"),
        "ab" => with("b", "a"),
        "vb" => with("b", "v"),
        "aq" => with("q", "a"),
        "qscale" => (String::from("q"), spec.to_string()),
        "vtag" => with("tag", "v"),
        "atag" => with("tag", "a"),
        "lavfi" | "filter_complex_script" => (String::from("filter_complex"), spec.to_string()),
        "filter_script" => (String::from("filter"), spec.to_string()),
        "v" => (String::from("loglevel"), spec.to_string()),
        "pixel_format" => (String::from("pix_fmt"), spec.to_string()),
        "ss" | "t" | "to" | "f" | "r" | "s" | "ar" | "ac" => (name.to_string(), spec.to_string()),
        _ => (name.to_string(), spec.to_string()),
    }
}

/// Every option name the ffmpeg command line knows (generic options and the private
/// options of its codecs, formats and protocols, as listed by `ffmpeg -h full` of
/// ffmpeg 8.1), plus FFFmpeg's own. Anything else is "Unrecognized option", as in ffmpeg.
fn known_option(name: &str) -> bool {
    static NAMES: std::sync::OnceLock<std::collections::HashSet<&'static str>> = std::sync::OnceLock::new();
    NAMES
        .get_or_init(|| include_str!("ffmpeg_options.txt").lines().map(str::trim).filter(|l| !l.is_empty()).collect())
        .contains(name)
        // (of ffmpeg up to version 4, and in many command lines for cameras; now `timeout`)
        || name == "stimeout"
}

/// The `-fps_mode` that the old `-vsync` asks for: it also takes numbers.
fn vsync_value(v: &str) -> Result<String> {
    let why = match v.trim().parse::<f64>() {
        _ if crate::vsync::Mode::parse(v).is_ok() => return Ok(v.to_string()),
        Err(_) => format!("Expected number for vsync but found: {v}"),
        Ok(n) if !(-1.0..=2.0).contains(&n) => {
            format!("The value for vsync was {v} which is not within -1.000000 - 2.000000")
        }
        Ok(n) if n.fract() != 0.0 => format!("Expected int for vsync but found {v}"),
        Ok(n) => return Ok(["auto", "passthrough", "cfr", "vfr"][(n + 1.0) as usize].to_string()),
    };
    Err(Error::InvalidArgument(format!(
        "{why}\nFailed to set value '{v}' for option 'vsync': Invalid argument\n\
         Error parsing global options: Invalid argument"
    )))
}

/// A command line that cannot be split into options and files: the message ffmpeg prints
/// and its exit status.
fn split_error(first: String, not_found: bool) -> Error {
    if not_found {
        Error::NotFound(format!("{first}\nError splitting the argument list: Option not found"))
    } else {
        Error::InvalidArgument(format!("{first}\nError splitting the argument list: Invalid argument"))
    }
}

impl CommandLine {
    pub fn parse(args: &[String]) -> Result<CommandLine> {
        let mut cl = CommandLine::default();
        let mut pending: Vec<Opt> = Vec::new();
        let mut i = 0;
        while i < args.len() {
            let a = &args[i];
            i += 1;
            if a == "--" {
                // the next argument is a file name, whatever it looks like
                if let Some(url) = args.get(i) {
                    i += 1;
                    cl.outputs.push(FileOpts { url: url.clone(), opts: std::mem::take(&mut pending) });
                }
                continue;
            }
            let is_opt = a.len() > 1 && a.starts_with('-');
            if !is_opt {
                // an output file
                cl.outputs.push(FileOpts { url: a.clone(), opts: std::mem::take(&mut pending) });
                continue;
            }
            let body = &a[1..];
            // `-/opt file`: the value of the option is the content of the file
            let (body, from_file) = match body.strip_prefix('/') {
                Some(b) => (b, true),
                None => (body, false),
            };
            let (raw_name, spec) = match body.split_once(':') {
                Some((n, s)) => (n, s),
                None => (body, ""),
            };
            let from_file = from_file || matches!(raw_name, "filter_complex_script" | "filter_script");
            if raw_name == "i" {
                let Some(url) = args.get(i) else {
                    return Err(split_error(String::from("Missing argument for option 'i'."), false));
                };
                i += 1;
                cl.inputs.push(FileOpts { url: url.clone(), opts: std::mem::take(&mut pending) });
                continue;
            }
            let (name, spec) = normalize(raw_name, spec);
            let is_flag = FLAGS.contains(&name.as_str());
            let value = if is_flag {
                String::from("1")
            } else if let Some(stripped) = name.strip_prefix("no").filter(|s| FLAGS.contains(s)) {
                // -noXXX for boolean options
                let opt = Opt { name: stripped.to_string(), spec, value: String::from("0") };
                if GLOBALS.contains(&stripped) {
                    cl.global.push(opt);
                } else {
                    pending.push(opt);
                }
                continue;
            } else {
                if !known_option(raw_name) && !known_option(&name) {
                    return Err(split_error(format!("Unrecognized option '{body}'."), true));
                }
                let Some(v) = args.get(i) else {
                    return Err(split_error(format!("Missing argument for option '{body}'."), false));
                };
                i += 1;
                if from_file {
                    match std::fs::read_to_string(v) {
                        Ok(text) => text,
                        Err(e) => {
                            return Err(Error::Io(std::io::Error::new(
                                e.kind(),
                                format!("Error reading the value for option '{raw_name}' from file: {v}"),
                            )))
                        }
                    }
                } else {
                    v.clone()
                }
            };
            let value = if raw_name == "vsync" {
                cl.remarks.push("-vsync is deprecated. Use -fps_mode");
                if cl.global("vsync").is_some() && crate::vsync::Mode::parse(&value).is_err() {
                    // (behind another one only the names count, and nothing else is an error)
                    continue;
                }
                if value.trim().parse::<f64>().is_ok() {
                    cl.remarks.push(
                        "Passing a number to -vsync is deprecated, use a string argument as described in the manual.",
                    );
                }
                vsync_value(&value)?
            } else {
                value
            };
            if name == "frame_drop_threshold" && value.trim().parse::<f64>().is_err() {
                return Err(Error::InvalidArgument(format!(
                    "Expected number for {name} but found: {value}\nError parsing global options: Invalid argument"
                )));
            }
            let opt = Opt { name: name.clone(), spec, value };
            if GLOBALS.contains(&name.as_str()) {
                cl.global.push(opt);
            } else {
                pending.push(opt);
            }
        }
        if !pending.is_empty() {
            // Options after the last file apply to nothing. ffmpeg warns and carries on.
            if cl.inputs.is_empty() && cl.outputs.is_empty() {
                cl.global.extend(pending.clone());
            } else {
                cl.trailing = true;
            }
        }
        Ok(cl)
    }

    pub fn global(&self, name: &str) -> Option<&str> {
        self.global.iter().rev().find(|o| o.name == name).map(|o| o.value.as_str())
    }
    pub fn global_flag(&self, name: &str) -> bool {
        self.global(name).map_or(false, |v| v != "0")
    }
    pub fn globals(&self, name: &str) -> Vec<&str> {
        self.global.iter().filter(|o| o.name == name).map(|o| o.value.as_str()).collect()
    }
}

/// Identity of a stream for specifier matching.
#[derive(Clone, Copy, Debug)]
pub struct StreamIdent {
    pub media: MediaType,
    /// Index among all streams of the file.
    pub index: usize,
    /// Index among streams of the same type.
    pub type_index: usize,
}

/// Does a stream specifier (`v`, `a:1`, `2`, `s`, ``) match a stream?
/// What is left of a stream specifier behind the part that makes sense.
pub fn spec_garbage(spec: &str) -> Option<&str> {
    let digits = |s: &str| s.bytes().take_while(u8::is_ascii_digit).count();
    let mut rest = spec;
    let mut kind = false;
    while !rest.is_empty() {
        let n = digits(rest);
        if n > 0 {
            // an index ends it
            return Some(&rest[n..]).filter(|r| !r.is_empty());
        }
        let (head, tail) = rest.split_once(':').unwrap_or((rest, ""));
        match head {
            "v" | "V" | "a" | "s" | "d" | "t" if !kind => {
                kind = true;
                rest = tail;
            }
            "g" | "p" | "i" if digits(tail) > 0 => rest = tail[digits(tail)..].trim_start_matches(':'),
            "m" if !tail.is_empty() => return None,
            "disp" if !tail.is_empty() => rest = tail.split_once(':').map_or("", |t| t.1),
            "u" => rest = tail,
            _ if rest.starts_with('#') && rest.len() > 1 => return None,
            _ => return Some(rest),
        }
    }
    None
}

/// A stream specifier that is right but says more than [`spec_matches`] knows.
pub fn spec_unsupported(spec: &str) -> bool {
    let after_kind = match spec.split_once(':') {
        Some(("v" | "V" | "a" | "s" | "d" | "t", r)) => r,
        _ => spec,
    };
    ["g:", "p:", "i:", "m:", "disp:", "#"].iter().any(|p| after_kind.starts_with(p))
}

pub fn spec_matches(spec: &str, id: StreamIdent) -> bool {
    if spec.is_empty() {
        return true;
    }
    let mut parts = spec.split(':');
    let first = parts.next().unwrap_or("");
    let media = match first {
        "v" | "V" => Some(MediaType::Video),
        "a" => Some(MediaType::Audio),
        "s" => Some(MediaType::Subtitle),
        "d" => Some(MediaType::Data),
        "t" => Some(MediaType::Attachment),
        _ => None,
    };
    match media {
        Some(m) => {
            if m != id.media {
                return false;
            }
            match parts.next() {
                None | Some("" | "u") => true,
                Some(n) => n.parse::<usize>().map_or(false, |n| n == id.type_index),
            }
        }
        None if first == "u" => matches!(id.media, MediaType::Video | MediaType::Audio),
        None => first.parse::<usize>().map_or(false, |n| n == id.index),
    }
}

impl FileOpts {
    /// Last value of a file-level option (any specifier).
    pub fn get(&self, name: &str) -> Option<&str> {
        self.opts.iter().rev().find(|o| o.name == name).map(|o| o.value.as_str())
    }
    pub fn flag(&self, name: &str) -> bool {
        self.get(name).map_or(false, |v| v != "0")
    }
    pub fn all(&self, name: &str) -> Vec<&Opt> {
        self.opts.iter().filter(|o| o.name == name).collect()
    }
    /// Last value of a per-stream option whose specifier matches the stream.
    /// More specific matches given later win (same as ffmpeg: last match).
    pub fn get_for(&self, name: &str, id: StreamIdent) -> Option<&str> {
        self.opts.iter().rev().find(|o| o.name == name && spec_matches(&o.spec, id)).map(|o| o.value.as_str())
    }
    /// Like `get_for` but an option without specifier only applies to `default_media`
    /// (e.g. `-b 1M` means video, `-q 2` means video).
    pub fn get_for_default(&self, name: &str, id: StreamIdent, default_media: MediaType) -> Option<&str> {
        self.opts
            .iter()
            .rev()
            .find(|o| {
                o.name == name && if o.spec.is_empty() { id.media == default_media } else { spec_matches(&o.spec, id) }
            })
            .map(|o| o.value.as_str())
    }
    /// All options not consumed by the front end, as a dictionary for (de)muxers and codecs.
    pub fn private_options(&self, known: &[&str], id: Option<StreamIdent>) -> Options {
        let mut o = Options::new();
        for opt in &self.opts {
            if known.contains(&opt.name.as_str()) {
                continue;
            }
            if let Some(id) = id {
                if !spec_matches(&opt.spec, id) {
                    continue;
                }
            }
            o.set(opt.name.clone(), opt.value.clone());
        }
        o
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn parse(s: &str) -> CommandLine {
        let args: Vec<String> = s.split_whitespace().map(String::from).collect();
        CommandLine::parse(&args).unwrap()
    }
    #[test]
    fn basic() {
        let c = parse("-y -ss 5 -i in.mp4 -c:v libx264 -crf 23 -vf scale=640:-2 -an -b:a 128k out.mp4");
        assert!(c.global_flag("y"));
        assert_eq!(c.inputs.len(), 1);
        assert_eq!(c.inputs[0].url, "in.mp4");
        assert_eq!(c.inputs[0].get("ss"), Some("5"));
        let o = &c.outputs[0];
        assert_eq!(o.url, "out.mp4");
        let v0 = StreamIdent { media: MediaType::Video, index: 0, type_index: 0 };
        let a0 = StreamIdent { media: MediaType::Audio, index: 1, type_index: 0 };
        assert_eq!(o.get_for("c", v0), Some("libx264"));
        assert_eq!(o.get_for("c", a0), None);
        assert_eq!(o.get_for("filter", v0), Some("scale=640:-2"));
        assert_eq!(o.get_for("b", a0), Some("128k"));
        assert!(o.flag("an"));
        assert_eq!(o.get("crf"), Some("23"));
    }
    #[test]
    fn specs() {
        let a1 = StreamIdent { media: MediaType::Audio, index: 2, type_index: 1 };
        assert!(spec_matches("a", a1));
        assert!(spec_matches("a:1", a1));
        assert!(!spec_matches("a:0", a1));
        assert!(spec_matches("2", a1));
        assert!(!spec_matches("v", a1));
        assert!(spec_matches("", a1));
    }
    #[test]
    fn errors() {
        let args: Vec<String> = ["-i"].iter().map(|s| s.to_string()).collect();
        assert!(CommandLine::parse(&args).is_err());
        let args: Vec<String> = ["-i", "a.wav", "-nosuchoption", "1", "b.wav"].iter().map(|s| s.to_string()).collect();
        let e = CommandLine::parse(&args).unwrap_err();
        assert!(e.to_string().contains("Unrecognized option 'nosuchoption'."), "{e}");
        let args: Vec<String> = ["--y", "-i", "a.wav", "b.wav"].iter().map(|s| s.to_string()).collect();
        assert!(CommandLine::parse(&args).is_err());
        let c = parse("-i a.wav -- -b.wav");
        assert_eq!(c.outputs[0].url, "-b.wav");
        let c = parse("-i a.wav b.wav -ar 8000");
        assert!(c.trailing);
        let c = parse("-version");
        assert!(c.global_flag("version"));
        let c = parse("-hide_banner -nostats -i a.wav b.flac");
        assert_eq!(c.global("stats"), Some("0"));
    }
}
