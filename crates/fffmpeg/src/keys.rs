//! `q` on standard input ends a live job in good order, as in ffmpeg: programs that run
//! ffmpeg stop a recording or a broadcast by writing `q` to it.
//!
//! ffmpeg reads the keys in every run without `-nostdin`, which is also how it eats the
//! rest of the list in `while read f; do ffmpeg -i "$f" ...; done`. Here standard input is
//! left alone unless the job has something live about it. A terminal is not switched to
//! raw mode: there `q` needs the Enter key.
use crate::cli::CommandLine;
use crate::pipeline::Shared;
use std::sync::atomic::Ordering;
use std::sync::Arc;

/// Is this a job that may run until somebody stops it?
fn live(cl: &CommandLine) -> bool {
    use fffmpeg_core::io::protocol_of;
    let network = |u: &str| protocol_of(u).is_some_and(|p| !matches!(p.as_str(), "http" | "https" | "concat"));
    cl.outputs.iter().any(|o| network(&o.url))
        || cl.inputs.iter().any(|i| {
            network(&i.url) || i.flag("re") || i.get("readrate").is_some() || i.get("stream_loop") == Some("-1")
        })
}

/// Wait until standard input has something for us. False: it cannot be read (any more).
#[cfg(unix)]
fn ready() -> bool {
    use nix::poll::{poll, PollFd, PollFlags, PollTimeout};
    use std::io::IsTerminal;
    use std::os::fd::AsFd;
    let stdin = std::io::stdin();
    loop {
        let mut fds = [PollFd::new(stdin.as_fd(), PollFlags::POLLIN)];
        match poll(&mut fds, PollTimeout::NONE) {
            Ok(_) if fds[0].any() == Some(true) => {}
            Ok(_) | Err(nix::errno::Errno::EINTR) => continue,
            Err(_) => return false,
        }
        // Reading from the terminal in the background would stop the whole process.
        if stdin.is_terminal() && nix::unistd::tcgetpgrp(&stdin).ok() != Some(nix::unistd::getpgrp()) {
            std::thread::sleep(std::time::Duration::from_millis(500));
            continue;
        }
        return true;
    }
}

#[cfg(not(unix))]
fn ready() -> bool {
    true
}

/// Watch standard input on a thread of its own, if this run is one to be stopped that way.
pub fn watch(cl: &CommandLine, shared: &Arc<Shared>) {
    let taken = cl.global("stdin") == Some("0") || cl.inputs.iter().any(|i| fffmpeg_core::io::is_pipe_url(&i.url));
    if taken || !live(cl) {
        return;
    }
    let shared = shared.clone();
    let _ = std::thread::Builder::new().name("keys".into()).spawn(move || {
        use std::io::Read;
        let mut b = [0u8; 64];
        while ready() {
            match std::io::stdin().read(&mut b) {
                Ok(0) | Err(_) => return,
                Ok(n) if b[..n].contains(&b'q') => {
                    fffmpeg_core::io::interrupt();
                    shared.stop.store(true, Ordering::SeqCst);
                    return;
                }
                Ok(_) => {}
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_live_jobs_read_keys() {
        let is = |s: &str| {
            let args: Vec<String> = s.split_whitespace().map(String::from).collect();
            live(&CommandLine::parse(&args).unwrap())
        };
        assert!(is("-re -i a.mp4 -c copy -f flv b.flv"));
        assert!(is("-i a.mp4 -f flv rtmp://h/a/b"));
        assert!(is("-i rtmp://h/a/b -c copy b.flv"));
        assert!(is("-stream_loop -1 -i a.mp4 b.mp4"));
        assert!(!is("-i a.mp4 b.mp4"));
        assert!(!is("-stream_loop 2 -i https://h/a.mp4 b.mp4"));
    }
}
