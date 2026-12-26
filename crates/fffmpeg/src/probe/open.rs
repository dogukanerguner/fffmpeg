//! Opening the input of `fffprobe` with ffprobe's error reporting.
use super::run::Failure;
use crate::pipeline::open_demuxer;
use crate::registry;
use fffmpeg_core::registry::FormatDesc;
use fffmpeg_core::traits::Demuxer;
use fffmpeg_core::{Error, Options};
use std::sync::Mutex;

/// Temporary copies of piped input, removed when the process ends.
static SPOOLED: Mutex<Vec<std::path::PathBuf>> = Mutex::new(Vec::new());

/// Remove the temporary files made for piped input.
pub fn cleanup() {
    if let Ok(mut files) = SPOOLED.lock() {
        for f in files.drain(..) {
            let _ = std::fs::remove_file(f);
        }
    }
}

/// Standard input is analyzed from a temporary copy: the stream information needs a second
/// look at the first packets. Like ffprobe, no more of the pipe is read than the answer
/// needs: `take` bytes first, the rest when the file cannot be opened from that much or its
/// packets are asked for.
struct Spool {
    path: String,
    file: std::fs::File,
    done: bool,
}

impl Spool {
    fn new() -> std::io::Result<Spool> {
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.subsec_nanos());
        let path = std::env::temp_dir().join(format!("fffprobe-stdin-{}-{nanos:x}", std::process::id()));
        let file = std::fs::OpenOptions::new().write(true).create_new(true).open(&path)?;
        if let Ok(mut files) = SPOOLED.lock() {
            files.push(path.clone());
        }
        Ok(Spool { path: path.to_string_lossy().into_owned(), file, done: false })
    }

    /// Copy up to `limit` more bytes (all of the rest with `None`).
    fn fill(&mut self, limit: Option<u64>) -> std::io::Result<()> {
        use std::io::{Read, Write};
        if self.done {
            return Ok(());
        }
        let stdin = std::io::stdin();
        let mut input = stdin.lock();
        let mut buf = vec![0u8; 32 * 1024];
        let mut left = limit.unwrap_or(u64::MAX);
        while left > 0 {
            let want = buf.len().min(left.min(usize::MAX as u64) as usize);
            match input.read(&mut buf[..want]) {
                Ok(0) => {
                    self.done = true;
                    break;
                }
                Ok(n) => {
                    self.file.write_all(&buf[..n])?;
                    left -= n as u64;
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(e),
            }
        }
        self.file.flush()
    }
}

/// Is standard input a regular file (`fffprobe - < file`)?
pub fn stdin_is_file() -> bool {
    std::fs::metadata("/dev/stdin").is_ok_and(|m| m.is_file())
}

type Opened = (&'static FormatDesc, Box<dyn Demuxer>, String);

/// Open `url`; the third value is the path that was really opened (a temporary copy for
/// piped input). `packets`: the caller is going to read the packets, not only the headers.
pub fn open(url: &str, format: Option<&str>, options: &Options, packets: bool) -> Result<Opened, Failure> {
    let reg = registry();
    let format = format.map(|f| match f {
        _ if reg.demuxer_by_name(f).is_some() => f,
        "mov" | "m4a" | "3gp" | "3g2" | "mj2" => "mp4",
        "webm" => "matroska",
        other => other,
    });
    let lavfi = format == Some("lavfi");
    let mut spool = None;
    let path = if !lavfi && fffmpeg_core::io::is_pipe_url(url) {
        let mut s = Spool::new().map_err(|e| Failure::from_error(&Error::Io(e)))?;
        // `-` on a redirected file can seek: it is read like the file itself
        let whole = packets || (url == "-" && stdin_is_file());
        s.fill(if whole { None } else { Some(32 * 1024) }).map_err(|e| Failure::from_error(&Error::Io(e)))?;
        fffmpeg_core::flog::set_partial_input(!s.done);
        let path = s.path.clone();
        spool = Some(s);
        path
    } else {
        url.to_string()
    };
    if !lavfi && fffmpeg_core::io::protocol_of(&path).is_none() {
        let p = std::path::Path::new(path.strip_prefix("file:").unwrap_or(&path));
        if p.is_dir() {
            return Err(Failure { code: -21, text: "Is a directory".into(), detail: None });
        }
    }
    let mut opened = open_demuxer(reg, &path, format, options);
    if let Some(s) = &mut spool {
        // a transport stream is analyzed over its first seconds; anything else that does not
        // open from its first bytes (an index at the end) needs all of the input
        let more = match &opened {
            Ok((desc, _)) if matches!(desc.name, "mpegts" | "wav") => Some(Some(5_000_000)),
            Ok(_) => None,
            Err(_) => Some(None),
        };
        if let (Some(limit), false) = (more, s.done) {
            s.fill(limit).map_err(|e| Failure::from_error(&Error::Io(e)))?;
            fffmpeg_core::flog::set_partial_input(!s.done);
            opened = open_demuxer(reg, &path, format, options);
        }
    }
    match opened {
        Ok((desc, d)) => Ok((desc, d, path)),
        Err(e) => {
            let mut f = Failure::from_error(&e);
            // ffmpeg has a demuxer for `.dat` files that reads nothing from a text file
            if matches!(e, Error::InvalidData(_))
                && format.is_none()
                && fffmpeg_core::registry::extension_of(url) == "dat"
            {
                f = Failure { code: -541478725, text: "End of file".into(), detail: None };
            }
            Err(f)
        }
    }
}
