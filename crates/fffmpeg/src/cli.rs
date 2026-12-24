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
    "seek_timestamp",
    "dump",
    "hex",
    "find_stream_info",
    "copytb",
    "xerror",
    "plan",
    "json",
];

/// Options that apply to the whole run rather than to the next file.
const GLOBALS: &[&str] = &[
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
    "filter_complex_script",
    "sdp_file",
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
        "lavfi" => (String::from("filter_complex"), spec.to_string()),
        "v" => (String::from("loglevel"), spec.to_string()),
        "pixel_format" => (String::from("pix_fmt"), spec.to_string()),
        "vsync" => (String::from("fps_mode"), spec.to_string()),
        "ss" | "t" | "to" | "f" | "r" | "s" | "ar" | "ac" => (name.to_string(), spec.to_string()),
        _ => (name.to_string(), spec.to_string()),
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
            let is_opt = a.len() > 1 && a.starts_with('-') && a != "--";
            if !is_opt {
                // an output file
                cl.outputs.push(FileOpts { url: a.clone(), opts: std::mem::take(&mut pending) });
                continue;
            }
            let body = a.trim_start_matches('-');
            let (raw_name, spec) = match body.split_once(':') {
                Some((n, s)) => (n, s),
                None => (body, ""),
            };
            if raw_name == "i" {
                let Some(url) = args.get(i) else {
                    return Err(Error::arg("missing argument for option 'i'"));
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
                let Some(v) = args.get(i) else {
                    return Err(Error::arg(format!("missing argument for option '{raw_name}'")));
                };
                i += 1;
                v.clone()
            };
            let opt = Opt { name: name.clone(), spec, value };
            if GLOBALS.contains(&name.as_str()) {
                cl.global.push(opt);
            } else {
                pending.push(opt);
            }
        }
        if !pending.is_empty() {
            // Trailing options without a file: treat list/help style flags as global, complain otherwise.
            let leftover: Vec<&Opt> = pending.iter().collect();
            if cl.inputs.is_empty() && cl.outputs.is_empty() {
                cl.global.extend(pending.clone());
            } else {
                return Err(Error::arg(format!(
                    "trailing option(s) found in the command: '-{}' may be ignored. \
                     Options must be placed before the file they apply to",
                    leftover[0].name
                )));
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
                None => true,
                Some(n) => n.parse::<usize>().map_or(false, |n| n == id.type_index),
            }
        }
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
        let c = parse("-version");
        assert!(c.global_flag("version"));
        let c = parse("-hide_banner -nostats -i a.wav b.flac");
        assert_eq!(c.global("stats"), Some("0"));
    }
}
