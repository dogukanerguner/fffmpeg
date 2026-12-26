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
/// look at the first packets, and containers with their index at the end need seeking.
fn spool_stdin() -> std::io::Result<String> {
    let dir = std::env::temp_dir();
    let path = dir.join(format!("fffprobe-stdin-{}-{:x}", std::process::id(), {
        let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.subsec_nanos());
        t
    }));
    let mut out = std::fs::OpenOptions::new().write(true).create_new(true).open(&path)?;
    if let Ok(mut files) = SPOOLED.lock() {
        files.push(path.clone());
    }
    std::io::copy(&mut std::io::stdin().lock(), &mut out)?;
    Ok(path.to_string_lossy().into_owned())
}

type Opened = (&'static FormatDesc, Box<dyn Demuxer>, String);

/// Open `url`; the third value is the path that was really opened (a temporary copy for
/// piped input).
pub fn open(url: &str, format: Option<&str>, options: &Options) -> Result<Opened, Failure> {
    let reg = registry();
    let format = format.map(|f| match f {
        _ if reg.demuxer_by_name(f).is_some() => f,
        "mov" | "m4a" | "3gp" | "3g2" | "mj2" => "mp4",
        "webm" => "matroska",
        other => other,
    });
    let lavfi = format == Some("lavfi");
    let path = if !lavfi && fffmpeg_core::io::is_pipe_url(url) {
        spool_stdin().map_err(|e| Failure::from_error(&Error::Io(e)))?
    } else {
        url.to_string()
    };
    if !lavfi && fffmpeg_core::io::protocol_of(&path).is_none() {
        let p = std::path::Path::new(path.strip_prefix("file:").unwrap_or(&path));
        if p.is_dir() {
            return Err(Failure { code: -21, text: "Is a directory".into() });
        }
    }
    match open_demuxer(reg, &path, format, options) {
        Ok((desc, d)) => Ok((desc, d, path)),
        Err(e) => {
            let mut f = Failure::from_error(&e);
            // ffmpeg has a demuxer for `.dat` files that reads nothing from a text file
            if matches!(e, Error::InvalidData(_))
                && format.is_none()
                && fffmpeg_core::registry::extension_of(url) == "dat"
            {
                f = Failure { code: -541478725, text: "End of file".into() };
            }
            Err(f)
        }
    }
}
