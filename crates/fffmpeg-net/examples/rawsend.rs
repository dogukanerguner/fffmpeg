//! Throughput sender for the socket protocols: writes raw frames as fast as the receiver
//! takes them.
//!
//! ```text
//! rawsend <target> <frames> [frame_bytes] [sndbuf_bytes]
//!   target: tcp://host:port          connect (retries until the receiver listens)
//!           tcp://host:port?listen   accept one connection
//!           unix:/path               connect (retries)
//!           -                        standard output
//! ```
//! The default frame is 1920x1080 RGBA (8 294 400 bytes). `sndbuf_bytes` sets `SO_SNDBUF` on
//! a connecting socket (0 or absent: the system default), which matters most for Unix
//! sockets on macOS, whose default send buffer is 8 KiB. Each frame starts with its index,
//! so a receiver can check the order. Prints frames, seconds and MB/s on stderr.
use std::io::Write;
use std::time::{Duration, Instant};

fn retry<T>(mut f: impl FnMut() -> std::io::Result<T>) -> T {
    let start = Instant::now();
    loop {
        match f() {
            Ok(v) => return v,
            Err(e) if start.elapsed() > Duration::from_secs(10) => panic!("connect: {e}"),
            Err(_) => std::thread::sleep(Duration::from_millis(2)),
        }
    }
}

fn sized(sock: socket2::Socket, sndbuf: usize) -> socket2::Socket {
    if sndbuf > 0 {
        sock.set_send_buffer_size(sndbuf).expect("SO_SNDBUF");
    }
    sock
}

fn open(target: &str, sndbuf: usize) -> Box<dyn Write> {
    use socket2::{Domain, Socket, Type};
    if target == "-" {
        return Box::new(std::io::stdout().lock());
    }
    if let Some(rest) = target.strip_prefix("tcp://") {
        let (addr, query) = rest.split_once('?').unwrap_or((rest, ""));
        if query.contains("listen") {
            return Box::new(std::net::TcpListener::bind(addr).expect("bind").accept().expect("accept").0);
        }
        let addr: std::net::SocketAddr = addr.parse().expect("address");
        return Box::new(retry(|| {
            let sock = sized(Socket::new(Domain::for_address(addr), Type::STREAM, None)?, sndbuf);
            sock.connect(&addr.into()).map(|()| sock)
        }));
    }
    #[cfg(unix)]
    if let Some(path) = target.strip_prefix("unix:") {
        return Box::new(retry(|| {
            let sock = sized(Socket::new(Domain::UNIX, Type::STREAM, None)?, sndbuf);
            sock.connect(&socket2::SockAddr::unix(path)?).map(|()| sock)
        }));
    }
    panic!("unknown target '{target}'");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: rawsend <tcp://host:port[?listen] | unix:/path | -> <frames> [frame_bytes] [sndbuf_bytes]");
        std::process::exit(2);
    }
    let frames: usize = args[2].parse().expect("frames");
    let size: usize = args.get(3).map_or(1920 * 1080 * 4, |s| s.parse().expect("frame_bytes"));
    // Not all zero, and not the same page over and over.
    let mut frame: Vec<u8> = (0..size).map(|i| (i * 31 >> 3) as u8).collect();
    let sndbuf: usize = args.get(4).map_or(0, |s| s.parse().expect("sndbuf_bytes"));
    let mut out = open(&args[1], sndbuf);
    let start = Instant::now();
    for n in 0..frames {
        frame[..8].copy_from_slice(&(n as u64).to_le_bytes());
        out.write_all(&frame).expect("write");
    }
    out.flush().expect("flush");
    drop(out);
    let secs = start.elapsed().as_secs_f64();
    let mb = (frames * size) as f64 / 1e6;
    eprintln!("rawsend: {frames} frames, {secs:.3} s, {:.0} MB/s, {:.1} frames/s", mb / secs, frames as f64 / secs);
}
