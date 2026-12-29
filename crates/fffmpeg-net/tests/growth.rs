//! What a connection leaves behind when it is over: nothing. A program that publishes for weeks
//! connects again whenever the server was away.
#![cfg(feature = "sockets")]
#[path = "common/counting.rs"]
mod counting;
#[path = "common/ports.rs"]
mod ports;

use fffmpeg_core::Options;
use fffmpeg_net::srt::{open_input, open_output};
use ports::free_port;
use std::time::Duration;

/// (The only test here: what others allocate meanwhile would count, too.)
#[test]
fn srt_sessions_leave_nothing() {
    let port = free_port();
    let mut o = Options::new();
    o.set("connect_timeout", "20000");
    let session = |n: usize| {
        let (url, opts) = (format!("srt://127.0.0.1:{port}?mode=listener"), o.clone());
        let reader = std::thread::spawn(move || {
            let mut i = open_input(&url, &opts).unwrap();
            let mut b = vec![0u8; 10_000];
            // (every other one goes away in the middle, as a server that is killed)
            let mut left = if n % 2 == 0 { usize::MAX } else { 100_000 };
            while left > 0 {
                match i.read(&mut b) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => left = left.saturating_sub(n),
                }
            }
        });
        let mut out = open_output(&format!("srt://127.0.0.1:{port}"), &o).unwrap();
        for _ in 0..100 {
            if out.write(&[7; 5264]).is_err() {
                break;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        drop(out);
        reader.join().unwrap();
        // nobody there
        let mut o = o.clone();
        o.set("connect_timeout", "50");
        assert!(open_output(&format!("srt://127.0.0.1:{port}"), &o).is_err());
    };
    counting::stays_flat(session);
}
