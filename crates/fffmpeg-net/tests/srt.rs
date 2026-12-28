//! `srt://` both ways on this machine, with a network in between that loses, doubles and
//! swaps datagrams.
#![cfg(feature = "sockets")]
use fffmpeg_core::{Input, Options, Output};
use fffmpeg_net::srt::{open_input, open_output};
use std::net::{SocketAddr, UdpSocket};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

fn free_port() -> u16 {
    UdpSocket::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

fn options(query: &str) -> Options {
    let mut o = Options::new();
    for (k, v) in query.split('&').filter_map(|p| p.split_once('=')) {
        o.set(k, v);
    }
    o
}

fn data(len: usize) -> Vec<u8> {
    let mut x = 1u32;
    let next = |_| {
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (x >> 24) as u8
    };
    (0..len).map(next).collect()
}

/// A bad network between a caller and the listener at `to`.
struct Network {
    port: u16,
    lost: Arc<AtomicU64>,
    stop: Arc<AtomicBool>,
}

impl Network {
    /// Of 1000 datagrams `loss` are lost each way; 10 come twice, 10 late.
    fn new(to: u16, loss: u32) -> Network {
        let s = UdpSocket::bind("127.0.0.1:0").unwrap();
        s.set_read_timeout(Some(Duration::from_millis(1))).unwrap();
        let port = s.local_addr().unwrap().port();
        let (lost, stop) = (Arc::new(AtomicU64::new(0)), Arc::new(AtomicBool::new(false)));
        let (l, e) = (lost.clone(), stop.clone());
        std::thread::spawn(move || {
            let listener = SocketAddr::from(([127, 0, 0, 1], to));
            let mut caller = None;
            let mut late: Vec<(Instant, SocketAddr, Vec<u8>)> = Vec::new();
            let mut buf = [0u8; 2048];
            let mut x = 7u32;
            while !e.load(Ordering::Relaxed) {
                late.retain(|(t, to, d)| {
                    let due = Instant::now() >= *t;
                    if due {
                        let _ = s.send_to(d, to);
                    }
                    !due
                });
                let Ok((n, from)) = s.recv_from(&mut buf) else { continue };
                let to = if from == listener { caller } else { Some(listener) };
                if from != listener {
                    caller = Some(from);
                }
                let Some(to) = to else { continue };
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                match x % 1000 {
                    r if r < loss => {
                        l.fetch_add(1, Ordering::Relaxed);
                    }
                    r if r >= 990 => late.push((Instant::now() + Duration::from_millis(15), to, buf[..n].to_vec())),
                    r => {
                        for _ in 0..1 + (r >= 980) as usize {
                            let _ = s.send_to(&buf[..n], to);
                        }
                    }
                }
            }
        });
        Network { port, lost, stop }
    }
}

impl Drop for Network {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

fn read_all(mut i: Input) -> Vec<u8> {
    let (mut out, mut b) = (Vec::new(), vec![0u8; 10_000]);
    loop {
        match i.read(&mut b).unwrap() {
            0 => return out,
            n => out.extend_from_slice(&b[..n]),
        }
    }
}

/// At `rate` bytes per second.
fn write_all(mut o: Output, data: &[u8], rate: usize) {
    let start = Instant::now();
    for (i, d) in data.chunks(5000).enumerate() {
        let due = start + Duration::from_secs_f64((i * 5000) as f64 / rate as f64);
        std::thread::sleep(due.saturating_duration_since(Instant::now()));
        o.write(d).unwrap();
    }
}

/// What arrives of `data`. `sender_calls`: the other end listens.
fn transfer(data: &[u8], sender_calls: bool, tx: &str, rx: &str, loss: u32, rate: usize) -> Vec<u8> {
    let port = free_port();
    let net = (loss > 0).then(|| Network::new(port, loss));
    let to = net.as_ref().map_or(port, |n| n.port);
    let url = |calls: bool| match calls {
        true => format!("srt://127.0.0.1:{to}"),
        false => format!("srt://127.0.0.1:{port}?mode=listener"),
    };
    let (rx_url, rx) = (url(!sender_calls), options(rx));
    let reader = std::thread::spawn(move || read_all(open_input(&rx_url, &rx).unwrap()));
    write_all(open_output(&url(sender_calls), &options(tx)).unwrap(), data, rate);
    let got = reader.join().unwrap();
    if let Some(n) = net {
        assert!(n.lost.load(Ordering::Relaxed) > 10);
    }
    got
}

#[test]
fn both_ways_with_and_without_encryption() {
    let d = data(300_001);
    for sender_calls in [true, false] {
        for q in ["", "passphrase=correct horse", "passphrase=correct horse&pbkeylen=32&payload_size=1456"] {
            let q = format!("{q}&connect_timeout=20000");
            assert!(transfer(&d, sender_calls, &q, &q, 0, 3_000_000) == d, "{sender_calls} {q}");
        }
    }
}

#[test]
fn nothing_is_missing_after_losses() {
    let d = data(4_000_000);
    let q = "latency=1500000&passphrase=correct horse&connect_timeout=20000&kmrefreshrate=700&kmpreannounce=200";
    for sender_calls in [true, false] {
        assert!(transfer(&d, sender_calls, q, q, 50, 1_500_000) == d, "{sender_calls}");
    }
}

/// More than the receiver has room for: the sender has to wait for it.
#[test]
fn as_fast_as_it_goes() {
    let d = data(20_000_000);
    // (time to send again what the system drops on a busy machine)
    let got = transfer(&d, true, "connect_timeout=20000&latency=2000000", "", 0, usize::MAX / 2);
    assert!(got == d, "{} of {}", got.len(), d.len());
}

#[test]
fn late_packets_are_skipped() {
    // No time to send anything again: holes, but the stream goes on and ends.
    let d = data(2_000_000);
    let got = transfer(&d, true, "latency=0&connect_timeout=20000", "latency=0", 50, 1_500_000);
    assert!(got.len() < d.len() && got.len() > d.len() / 2, "{}", got.len());
    assert_eq!(got.len() % 1316, d.len() % 1316, "whole packets and the last one");
}

#[test]
fn delivery_keeps_the_time_of_sending() {
    let port = free_port();
    let url = format!("srt://127.0.0.1:{port}");
    let listener = format!("{url}?mode=listener&latency=400000");
    let reader = std::thread::spawn(move || {
        let mut i = open_input(&listener, &Options::new()).unwrap();
        let mut b = [0u8; 8];
        i.read_exact(&mut b).unwrap();
        let first = Instant::now();
        i.read_exact(&mut b).unwrap();
        (first, first.elapsed())
    });
    let mut o = open_output(&url, &options("connect_timeout=20000&payload_size=8")).unwrap();
    let sent = Instant::now();
    o.write(&[1; 8]).unwrap();
    std::thread::sleep(Duration::from_millis(300));
    o.write(&[2; 8]).unwrap();
    let (first, gap) = reader.join().unwrap();
    let delay = first - sent;
    assert!(delay >= Duration::from_millis(390) && delay < Duration::from_millis(900), "{delay:?}");
    assert!(gap >= Duration::from_millis(200) && gap < Duration::from_millis(600), "{gap:?}");
}

#[test]
fn connections_that_are_not_made() {
    let why = |r: fffmpeg_core::Result<Output>| r.err().expect("an error").to_string();
    let port = free_port();
    let url = format!("srt://127.0.0.1:{port}");
    let start = Instant::now();
    assert!(why(open_output(&url, &options("connect_timeout=300"))).contains("could not connect"));
    assert!(why(open_output(&url, &options("mode=listener&listen_timeout=300000"))).contains("nobody called"));
    assert!(start.elapsed() < Duration::from_secs(10));

    // A listener turns callers down until one knows the passphrase.
    let listener = format!("{url}?mode=listener&passphrase=correct horse");
    let reader = std::thread::spawn(move || read_all(open_input(&listener, &Options::new()).unwrap()));
    let e = why(open_output(&url, &options("passphrase=wrong horse&connect_timeout=20000")));
    assert!(e.contains("wrong passphrase") && !e.contains("wrong horse"), "{e}");
    let e = why(open_output(&url, &options("connect_timeout=20000")));
    assert!(e.contains("one side has a passphrase"), "{e}");
    let mut o = open_output(&url, &options("passphrase=correct horse&connect_timeout=20000")).unwrap();
    o.write(b"hello").unwrap();
    drop(o);
    assert_eq!(reader.join().unwrap(), b"hello");
}

#[test]
fn a_writer_notices_that_the_reader_left() {
    let port = free_port();
    let listener = format!("srt://127.0.0.1:{port}?mode=listener");
    let reader = std::thread::spawn(move || {
        let mut i = open_input(&listener, &Options::new()).unwrap();
        i.read_exact(&mut [0u8; 100]).unwrap();
    });
    let mut o = open_output(&format!("srt://127.0.0.1:{port}"), &options("connect_timeout=20000")).unwrap();
    let start = Instant::now();
    let e = loop {
        if let Err(e) = o.write(&[7; 1316]) {
            break e.to_string();
        }
        assert!(start.elapsed() < Duration::from_secs(20));
        std::thread::sleep(Duration::from_millis(5));
    };
    assert!(e.contains("closed the connection"), "{e}");
    reader.join().unwrap();
}
