//! `srt://` both ways on this machine, with a network in between that loses, doubles and
//! swaps datagrams.
#![cfg(feature = "sockets")]
use fffmpeg_core::{Input, Options, Output};
use fffmpeg_net::srt::{open_input, open_output};
use std::net::{SocketAddr, TcpListener, UdpSocket};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

/// Each port once, from a block that a TCP socket reserves for this process; see the test of
/// the same name in `fffmpeg`, which takes its blocks from the same range.
fn free_port() -> u16 {
    const BLOCK: u32 = 50;
    const BLOCKS: u32 = 120;
    static NEXT: AtomicU32 = AtomicU32::new(0);
    static BASE: OnceLock<(TcpListener, u32)> = OnceLock::new();
    let (_, base) = BASE.get_or_init(|| {
        let mut blocks = (0..BLOCKS).map(|i| 26_000 + (std::process::id() + i) % BLOCKS * BLOCK);
        blocks.find_map(|b| Some((TcpListener::bind(("127.0.0.1", b as u16)).ok()?, b))).expect("a free block of ports")
    });
    loop {
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        assert!(n < BLOCK, "all ports of the block are used");
        let port = (base + n) as u16;
        if UdpSocket::bind(("127.0.0.1", port)).is_ok() {
            return port;
        }
    }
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
    /// Of 1000 datagrams `loss` are lost each way; 10 come twice, 10 late. All need `way`.
    fn new(to: u16, loss: u32, way: Duration) -> Network {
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
                    r if r >= 990 => {
                        late.push((Instant::now() + way + Duration::from_millis(15), to, buf[..n].to_vec()))
                    }
                    _ if !way.is_zero() => late.push((Instant::now() + way, to, buf[..n].to_vec())),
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
    transfer_over(data, sender_calls, tx, rx, (loss, Duration::ZERO), rate)
}

fn transfer_over(
    data: &[u8],
    sender_calls: bool,
    tx: &str,
    rx: &str,
    (loss, way): (u32, Duration),
    rate: usize,
) -> Vec<u8> {
    let port = free_port();
    let net = (loss > 0).then(|| Network::new(port, loss, way));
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
        for q in [
            "",
            "passphrase=correct horse",
            "passphrase=correct horse&pbkeylen=32&payload_size=1456&cryptomode=ctr",
            "passphrase=correct horse&pbkeylen=24&cryptomode=gcm",
        ] {
            let q = format!("{q}&connect_timeout=20000");
            assert!(transfer(&d, sender_calls, &q, &q, 0, 3_000_000) == d, "{sender_calls} {q}");
        }
    }
}

#[test]
fn nothing_is_missing_after_losses() {
    let d = data(4_000_000);
    let q = "passphrase=correct horse&connect_timeout=20000&kmrefreshrate=700&kmpreannounce=200";
    for (sender_calls, more, loss) in
        [(true, "latency=1500000", 50), (false, "latency=1500000&cryptomode=2", 50), (true, "latency=4000000", 300)]
    {
        let q = format!("{q}&{more}");
        assert!(transfer(&d, sender_calls, &q, &q, loss, 1_500_000) == d, "{q}");
    }
}

#[test]
fn both_ends_call() {
    let d = data(500_001);
    for q in ["", "passphrase=correct horse&pbkeylen=32", "passphrase=correct horse&cryptomode=gcm"] {
        let (a, b) = (free_port(), free_port());
        let url = |from: u16, to: u16| format!("srt://127.0.0.1:{to}?mode=rendezvous&localport={from}");
        let (rx_url, rx) = (url(a, b), options(q));
        let reader = std::thread::spawn(move || read_all(open_input(&rx_url, &rx).unwrap()));
        std::thread::sleep(Duration::from_millis(if q.is_empty() { 300 } else { 0 }));
        write_all(open_output(&url(b, a), &options(q)).unwrap(), &d, 3_000_000);
        assert!(reader.join().unwrap() == d, "{q}");
    }
    let (a, b) = (free_port(), free_port());
    let url = |from: u16, to: u16, p: &str| {
        format!("srt://127.0.0.1:{to}?mode=rendezvous&localport={from}&connect_timeout=1000&passphrase={p}")
    };
    let other = url(a, b, "correct horse");
    let reader = std::thread::spawn(move || open_input(&other, &Options::new()).err().unwrap().to_string());
    let e = open_output(&url(b, a, "another horse"), &Options::new()).err().unwrap().to_string();
    assert!(e.contains("wrong passphrase"), "{e}");
    let e = reader.join().unwrap();
    assert!(e.contains("wrong passphrase"), "{e}");
}

/// Packets of an old key still have to be sent again when the next but one is due: there are
/// only two places for keys.
#[test]
fn keys_change_slowly_enough() {
    let d = data(3_000_000);
    let q = "passphrase=correct horse&connect_timeout=20000&latency=5000000&kmrefreshrate=300&kmpreannounce=100";
    let got = transfer_over(&d, true, q, q, (200, Duration::from_millis(60)), 1_500_000);
    assert!(got == d, "{} of {} bytes", got.len(), d.len());
}

/// Callers come and go while the output runs; every one gets whole packets from then on.
#[test]
fn several_callers() {
    let port = free_port();
    let url = format!("srt://127.0.0.1:{port}");
    let q = "passphrase=correct horse&connect_timeout=20000";
    let reader = |q: &str| {
        let (url, o) = (url.clone(), options(q));
        std::thread::spawn(move || read_all(open_input(&url, &o).unwrap()))
    };
    let first = reader(q);
    let listener = format!("{url}?mode=listener&max_callers=3");
    let mut o = open_output(&listener, &options("passphrase=correct horse")).unwrap();
    let d = data(1316 * 3000);
    let start = Instant::now();
    let (mut second, mut quitter) = (None, None);
    for (i, p) in d.chunks(1316).enumerate() {
        std::thread::sleep((start + Duration::from_millis(i as u64)).saturating_duration_since(Instant::now()));
        match i {
            300 => {
                let (url, o) = (url.clone(), options(q));
                quitter =
                    Some(std::thread::spawn(move || open_input(&url, &o).unwrap().read_exact(&mut [0; 5000]).unwrap()));
            }
            // (the first one listens to the end, the quitter's place is free again)
            1200 => second = Some(reader(&format!("{q}&cryptomode=gcm"))),
            1500 => {
                let e = open_input(&url, &options("passphrase=wrong horse&connect_timeout=3000")).err().unwrap();
                assert!(e.to_string().contains("wrong passphrase"), "{e}");
            }
            _ => {}
        }
        o.write(p).unwrap();
    }
    let extra = reader(q);
    std::thread::sleep(Duration::from_millis(200));
    let e = open_input(&url, &options(q)).err().unwrap().to_string();
    assert!(e.contains("busy"), "{e}");
    drop(o);
    quitter.unwrap().join().unwrap();
    assert!(first.join().unwrap() == d);
    let got = second.unwrap().join().unwrap();
    assert!(got.len() > d.len() / 4 && got.len() < d.len() && got.len() % 1316 == 0, "{}", got.len());
    assert!(d.ends_with(&got));
    assert_eq!(extra.join().unwrap(), b"");
}

/// `lossmaxttl` and `sndbuf` have to change something.
#[test]
fn buffers_and_order() {
    let d = data(3_000_000);
    let q = "latency=1500000&connect_timeout=20000&lossmaxttl=40&sndbuf=100000";
    assert!(transfer(&d, true, q, q, 20, 1_500_000) == d);

    // Nobody reads and nothing is confirmed: a small buffer is full sooner.
    let port = free_port();
    let listener = std::thread::spawn(move || {
        let s = format!("srt://127.0.0.1:{port}?mode=listener&rcvbuf=50000&tlpktdrop=0&latency=5000000");
        let i = open_input(&s, &Options::new()).unwrap();
        std::thread::sleep(Duration::from_secs(2));
        drop(i);
    });
    let q = "connect_timeout=20000&sndbuf=147200&rw_timeout=500000&linger=0&tlpktdrop=0";
    let mut o = open_output(&format!("srt://127.0.0.1:{port}"), &options(q)).unwrap();
    let mut taken = 0;
    let e = loop {
        match o.write(&[1; 1316]) {
            Ok(_) => taken += 1,
            Err(e) => break e.to_string(),
        }
    };
    assert!(e.contains("timed out"), "{e}");
    // 100 packets here and 33 there
    assert!((100..=200).contains(&taken), "{taken}");
    drop(o);
    listener.join().unwrap();
}

/// More than the receiver has room for: the sender has to wait for it.
#[test]
fn as_fast_as_it_goes() {
    let d = data(20_000_000);
    // (time to send again what the system drops on a busy machine)
    let got = transfer(&d, true, "connect_timeout=20000&latency=2000000", "", 0, usize::MAX / 2);
    assert!(got == d, "{} of {}", got.len(), d.len());
}

/// Packets wait for room at the receiver. That does not count as part of the latency, or there
/// would be no time to repeat what gets lost.
#[test]
fn as_fast_as_it_goes_with_losses() {
    let d = data(15_000_000);
    for q in ["", "&passphrase=correct horse&cryptomode=gcm"] {
        let got = transfer(&d, true, &format!("connect_timeout=20000&latency=1000000{q}"), q, 10, usize::MAX / 2);
        assert!(got == d, "{} of {}", got.len(), d.len());
    }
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
