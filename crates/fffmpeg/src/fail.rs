//! How a failed run ends: the lines ffmpeg prints and the exit status it returns.
//!
//! Scripts look at both. ffmpeg's exit status is the low byte of its negated error
//! code: 254 for a missing file (`ENOENT`), 234 for an invalid argument (`EINVAL`), 183
//! for invalid data, 8 for an unknown option, encoder, decoder or filter, and so on.
use fffmpeg_core::Error;
use std::io::ErrorKind;

/// A failure that is ready to be reported: `text` goes to the log at error level.
#[derive(Debug)]
pub struct Failure {
    pub code: u8,
    pub text: String,
}

/// The text ffmpeg prints inside a log context (`[in#0 @ 0x…]`). The address means
/// nothing to anybody; scripts match the bracket with a pattern.
pub fn ctx(name: &str) -> String {
    static ANCHOR: u8 = 0;
    format!("[{name} @ {:p}]", &ANCHOR)
}

fn io_parts(e: &std::io::Error) -> (String, u8) {
    let known = match e.kind() {
        ErrorKind::NotFound => Some(("No such file or directory", 2)),
        ErrorKind::PermissionDenied => Some(("Permission denied", 13)),
        ErrorKind::AlreadyExists => Some(("File exists", 17)),
        ErrorKind::BrokenPipe => Some(("Broken pipe", 32)),
        ErrorKind::InvalidInput => Some(("Invalid argument", 22)),
        ErrorKind::ConnectionRefused => Some(("Connection refused", if cfg!(target_os = "linux") { 111 } else { 61 })),
        ErrorKind::TimedOut => Some(("Operation timed out", if cfg!(target_os = "linux") { 110 } else { 60 })),
        _ => None,
    };
    if let Some((text, errno)) = known {
        return (text.to_string(), (256 - errno) as u8);
    }
    let text = e.to_string();
    let text = match text.rfind(" (os error ") {
        Some(i) => text[..i].to_string(),
        None => text,
    };
    match e.raw_os_error() {
        Some(n) if (1..256).contains(&n) => (text, (256 - n) as u8),
        // EIO
        _ => (if text.is_empty() { String::from("Input/output error") } else { text }, 251),
    }
}

/// ffmpeg's one-line description of an error and the exit status that goes with it.
pub fn describe(e: &Error) -> (String, u8) {
    match e {
        Error::Io(io) => io_parts(io),
        Error::InvalidData(_) => (String::from("Invalid data found when processing input"), 183),
        Error::Unsupported(_) => (String::from("Not yet implemented in FFFmpeg, patches welcome"), 176),
        Error::NotFound(m) => {
            let l = m.to_ascii_lowercase();
            let what = if l.contains("encoder") {
                "Encoder not found"
            } else if l.contains("decoder") {
                "Decoder not found"
            } else if l.contains("filter") {
                "Filter not found"
            } else if l.contains("muxer") || l.contains("output format") {
                return (String::from("Invalid argument"), 234);
            } else if l.contains("demuxer") || l.contains("input format") {
                return (String::from("Invalid argument"), 234);
            } else {
                "Option not found"
            };
            (what.to_string(), 8)
        }
        Error::InvalidArgument(_) => (String::from("Invalid argument"), 234),
        Error::Eof => (String::from("End of file"), 187),
        Error::Again => (String::from("Resource temporarily unavailable"), 221),
    }
}

/// The part of an error that says more than its category (shown before ffmpeg's lines).
pub fn detail(e: &Error) -> Option<&str> {
    match e {
        Error::InvalidData(m) | Error::Unsupported(m) | Error::NotFound(m) | Error::InvalidArgument(m) => {
            Some(m.as_str()).filter(|m| !m.is_empty())
        }
        _ => None,
    }
}

impl Failure {
    /// A failure with our own wording and the exit status of its category.
    pub fn plain(e: &Error) -> Failure {
        let (what, code) = describe(e);
        Failure { code, text: detail(e).map(str::to_string).unwrap_or(what) }
    }

    /// An input that cannot be opened.
    pub fn open_input(index: usize, url: &str, e: &Error) -> Failure {
        let (what, code) = describe(e);
        let c = ctx(&format!("in#{index}"));
        let mut text = String::new();
        if let Some(d) = detail(e) {
            text.push_str(&format!("{c} {d}\n"));
        }
        text.push_str(&format!(
            "{c} Error opening input: {what}\nError opening input file {url}.\nError opening input files: {what}"
        ));
        Failure { code, text }
    }

    /// An output that cannot be set up. `lines` are the specific messages (ours or the
    /// ones ffmpeg prints); `parsing` selects ffmpeg's "Error parsing options for output
    /// file" form, which it uses for bad `-map` values and the like.
    pub fn open_output(url: &str, e: &Error, lines: &[String], parsing: bool) -> Failure {
        let (what, code) = describe(e);
        let mut text = String::new();
        for l in lines {
            text.push_str(l);
            text.push('\n');
        }
        if lines.is_empty() {
            if let Some(d) = detail(e) {
                text.push_str(d);
                text.push('\n');
            } else if let Error::Io(_) = e {
                text.push_str(&format!("{} Error opening output {url}: {what}\n", ctx("out#0")));
            }
        }
        let stage = if parsing { "parsing options for" } else { "opening" };
        text.push_str(&format!("Error {stage} output file {url}.\nError opening output files: {what}"));
        Failure { code, text }
    }
}
