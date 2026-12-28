//! What the timeouts of sockets do to the buffers (for Windows, `waits SECONDS`).
//!
//! A read that ends with its timeout must not leave the system anything to write to. This
//! provokes timeouts that coincide with data, with sending on another thread and with "nobody
//! listens there", counts the errors, and looks at the buffer after each of them: does it
//! change when nobody reads?
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream, UdpSocket};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

const MARK: u8 = 0xa5;

struct Count {
    name: &'static str,
    errors: BTreeMap<String, u64>,
    read: u64,
    /// The buffer changed although the call had returned an error.
    late: u64,
    of: u64,
}

fn watch(name: &'static str, seconds: u64, mut read: impl FnMut(&mut [u8]) -> std::io::Result<usize>) -> Count {
    let mut c = Count { name, errors: BTreeMap::new(), read: 0, late: 0, of: 0 };
    let start = Instant::now();
    let mut buf = vec![MARK; 2048];
    while start.elapsed() < Duration::from_secs(seconds) {
        match read(&mut buf) {
            Ok(_) => {
                c.read += 1;
                buf.fill(MARK);
            }
            Err(e) => {
                let pending = e.raw_os_error() == Some(997);
                *c.errors.entry(format!("{:?} {:?}", e.kind(), e.raw_os_error())).or_default() += 1;
                // (every "pending" one, and some of the others)
                if pending || c.errors.values().sum::<u64>() % 8 == 0 {
                    c.of += 1;
                    std::thread::sleep(Duration::from_millis(if pending { 40 } else { 2 }));
                    if std::hint::black_box(&buf).iter().any(|b| *b != MARK) {
                        c.late += 1;
                        buf.fill(MARK);
                    }
                }
            }
        }
    }
    c
}

fn udp(name: &'static str, seconds: u64, nobody: bool, sends: bool) -> Count {
    let a = UdpSocket::bind("127.0.0.1:0").unwrap();
    let b = UdpSocket::bind("127.0.0.1:0").unwrap();
    a.connect(b.local_addr().unwrap()).unwrap();
    a.set_read_timeout(Some(Duration::from_millis(1))).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let mut threads = Vec::new();
    if sends {
        let (a, stop) = (a.try_clone().unwrap(), stop.clone());
        threads.push(std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                let _ = a.send(&[1; 1200]);
                std::thread::sleep(Duration::from_micros(300));
            }
        }));
    }
    if nobody {
        drop(b);
    } else {
        let (to, stop) = (a.local_addr().unwrap(), stop.clone());
        threads.push(std::thread::spawn(move || {
            let mut x = 7u64;
            while !stop.load(Ordering::Relaxed) {
                x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let _ = b.send_to(&[2; 1200], to);
                std::thread::sleep(Duration::from_micros((x >> 33) % 3000));
            }
        }));
    }
    let c = watch(name, seconds, |b| a.recv_from(b).map(|r| r.0));
    stop.store(true, Ordering::Relaxed);
    threads.into_iter().for_each(|t| t.join().unwrap());
    c
}

fn tcp(name: &'static str, seconds: u64, sends: bool) -> Count {
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let mut a = TcpStream::connect(l.local_addr().unwrap()).unwrap();
    let mut b = l.accept().unwrap().0;
    a.set_read_timeout(Some(Duration::from_millis(1))).unwrap();
    a.set_write_timeout(Some(Duration::from_millis(1))).unwrap();
    b.set_read_timeout(Some(Duration::from_millis(50))).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let mut threads = Vec::new();
    let (mut from, s) = (b.try_clone().unwrap(), stop.clone());
    threads.push(std::thread::spawn(move || {
        let mut x = 7u64;
        while !s.load(Ordering::Relaxed) {
            x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let _ = b.write(&[2; 1200]);
            std::thread::sleep(Duration::from_micros((x >> 33) % 3000));
        }
    }));
    let s = stop.clone();
    threads.push(std::thread::spawn(move || {
        let mut sink = [0; 4096];
        while !s.load(Ordering::Relaxed) {
            let _ = from.read(&mut sink);
        }
    }));
    if sends {
        let (mut a, stop) = (a.try_clone().unwrap(), stop.clone());
        threads.push(std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                let _ = a.write(&[1; 1200]);
                std::thread::sleep(Duration::from_micros(300));
            }
        }));
    }
    let c = watch(name, seconds, |b| a.read(b));
    stop.store(true, Ordering::Relaxed);
    threads.into_iter().for_each(|t| t.join().unwrap());
    c
}

fn main() {
    let seconds = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(5);
    let runs: Vec<Box<dyn FnOnce() -> Count + Send>> = vec![
        Box::new(move || udp("udp", seconds, false, false)),
        Box::new(move || udp("udp, also sends", seconds, false, true)),
        Box::new(move || udp("udp, nobody there", seconds, true, true)),
        Box::new(move || tcp("tcp", seconds, false)),
        Box::new(move || tcp("tcp, also sends", seconds, true)),
    ];
    let runs: Vec<_> = runs.into_iter().map(std::thread::spawn).collect();
    for c in runs.into_iter().map(|t| t.join().unwrap()) {
        println!(
            "WAIT {}: {} reads, {} of {} buffers written late, errors {:?}",
            c.name, c.read, c.late, c.of, c.errors
        );
    }
}
