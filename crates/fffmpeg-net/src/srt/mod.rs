//! SRT, `srt://`: a live stream in datagrams, with lost ones sent again and a fixed delay.
//!
//! Written from the protocol's Internet-Draft (draft-sharabayko-srt-01). What is here is the
//! live mode: caller and listener, both of them sending or receiving, encryption with a
//! passphrase and changing keys, retransmission, delivery by timestamp and late packet drop; the
//! rendezvous mode, and a listener that serves several callers at once.
//! Not here: the file and buffer modes, connection groups (bonding), packet filters (FEC) and
//! peers older than SRT 1.3.
//!
//! ```text
//! srt://host:port?streamid=...            call host
//! srt://:port?mode=listener               wait for one caller
//! srt://:port?mode=listener&max_callers=9 (output) serve up to 9, who come and go
//! srt://host:port?mode=rendezvous         both ends call each other, from the same port
//! ```
//!
//! The options have ffmpeg's names, see [`options`]. They are given on the command line or in
//! the URL, which wins.
mod connection;
mod crypto;
mod handshake;
pub mod options;
mod packet;
mod receive;
mod send;

use crate::log::{verbose, warning};
use connection::{Core, End};
use fffmpeg_core::io::interrupted;
use fffmpeg_core::{Error, Input, Options, Output, Result};
use handshake::{establish, Connected, Listener};
use options::{shown, SrtOptions};
use std::collections::VecDeque;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, UdpSocket};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// Data that does not fill a packet waits so long for more.
const PARTIAL: Duration = Duration::from_millis(20);

/// How long [`receive`] waits. Not with the timeout of the socket on Windows: there a call can
/// return at its end although the system still holds the buffer (error 997, "Overlapped I/O
/// operation is in progress") and writes to it later. A socket that never waits has no such
/// operations.
fn set_wait(s: &UdpSocket, time: Duration) -> io::Result<()> {
    if cfg!(windows) {
        s.set_nonblocking(true)
    } else {
        s.set_read_timeout(Some(time))
    }
}

/// The next datagram, if there is one within `time`, which [`set_wait`] knows.
fn receive(s: &UdpSocket, buf: &mut [u8], time: Duration) -> io::Result<(usize, SocketAddr)> {
    let start = Instant::now();
    loop {
        match s.recv_from(buf) {
            Err(e) if cfg!(windows) && e.kind() == io::ErrorKind::WouldBlock && start.elapsed() < time => {
                std::thread::sleep(Duration::from_millis(1))
            }
            r => return r,
        }
    }
}

struct Net {
    socket: UdpSocket,
}

impl Net {
    /// Losing a datagram here is like losing it on the way.
    fn send(&self, packet: &[u8], to: Option<SocketAddr>) {
        for _ in 0..20 {
            let r = match to {
                Some(a) => self.socket.send_to(packet, a),
                None => self.socket.send(packet),
            };
            match r {
                // The queue of the network interface is full (BSD systems do not wait).
                Err(e) if e.kind() == io::ErrorKind::WouldBlock || cfg!(unix) && e.raw_os_error() == Some(55) => {
                    std::thread::sleep(Duration::from_micros(200))
                }
                _ => return,
            }
        }
    }
}

/// The connections of a socket: one, or as many as call a listener with `max_callers`.
struct State {
    cores: Vec<Core>,
    /// Data of an output that does not fill a packet yet, and since when it waits.
    partial: Vec<u8>,
    since: Instant,
    /// The output has ended: nobody can join any more.
    ending: bool,
    /// We are done.
    closed: bool,
}

struct Shared {
    state: Mutex<State>,
    /// Something arrived, there is room, or it is over.
    news: Condvar,
    net: Net,
    name: String,
    options: SrtOptions,
    /// Takes more callers.
    door: Option<Listener>,
}

impl State {
    /// What was written goes out, though the packet may not be full.
    fn finish_packet(&mut self, now: Instant) {
        if !self.partial.is_empty() {
            self.cores.iter_mut().for_each(|c| c.tx.push(&self.partial, now));
            self.partial.clear();
        }
    }
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn wait<'a>(&self, state: MutexGuard<'a, State>, time: Duration) -> MutexGuard<'a, State> {
        self.news.wait_timeout(state, time).unwrap_or_else(|e| e.into_inner()).0
    }

    fn pump(&self, state: &mut State, now: Instant) {
        state.cores.iter_mut().filter(|c| c.end.is_none()).for_each(|c| c.pump(&self.net, now));
    }

    fn receive(&self, bytes: &[u8], from: SocketAddr) {
        let Some(door) = &self.door else {
            if let Some(c) = self.lock().cores.first_mut() {
                c.receive(&self.net, bytes, Instant::now());
            }
            return;
        };
        let to = packet::be32(bytes, 12);
        let full = {
            let mut s = self.lock();
            let known = |c: &&mut Core| c.to == Some(from) && (to == c.own_id || to == 0);
            if to != 0 {
                if let Some(c) = s.cores.iter_mut().find(known) {
                    c.receive(&self.net, bytes, Instant::now());
                    return;
                }
            } else if s
                .cores
                .iter()
                .any(|c| c.to == Some(from) && c.repeats(&self.net, &bytes[packet::HEADER.min(bytes.len())..]))
            {
                return;
            }
            s.ending || s.cores.len() >= self.options.max_callers
        };
        // (without the lock: looking at a passphrase takes a while)
        match door.hear(&self.net.socket, bytes, from, full) {
            Ok(Some(c)) => {
                welcome(&self.name, &c, true);
                self.lock().cores.push(Core::new(&c, &self.options, true));
            }
            Ok(None) => {}
            Err(e) => verbose!("{e}"),
        }
    }

    /// The thread of a socket: it receives, and keeps the timers.
    fn run(&self) {
        let mut buf = vec![0u8; 65_536];
        let mut timeout = Duration::ZERO;
        loop {
            let wanted = {
                let mut s = self.lock();
                let now = Instant::now();
                if now.saturating_duration_since(s.since) > PARTIAL {
                    s.finish_packet(now);
                }
                s.cores.iter_mut().for_each(|c| c.tick(&self.net, now));
                if self.door.is_some() {
                    s.cores.retain(|c| {
                        if c.end.is_some() {
                            verbose!("{}: {} has left", self.name, c.peer);
                            report_sent(&self.name, c);
                        }
                        c.end.is_none()
                    });
                }
                self.news.notify_all();
                if s.closed || self.door.is_none() && s.cores.iter().all(|c| c.end.is_some()) {
                    return;
                }
                Duration::from_millis(if s.cores.iter().any(Core::in_a_hurry) { 1 } else { 5 })
            };
            if wanted != timeout {
                timeout = wanted;
                let _ = set_wait(&self.net.socket, timeout);
            }
            match receive(&self.net.socket, &mut buf, timeout) {
                Ok((n, from)) => self.receive(&buf[..n], from),
                Err(e)
                    if e.kind() == io::ErrorKind::ConnectionRefused || e.kind() == io::ErrorKind::ConnectionReset =>
                {
                    // (with several callers there is no telling which one)
                    if self.door.is_none() {
                        self.lock().cores.iter_mut().for_each(|c| c.refused = true);
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
                Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) => {}
                Err(_) => std::thread::sleep(Duration::from_millis(1)),
            }
        }
    }
}

fn welcome(name: &str, c: &Connected, write_only: bool) {
    let cipher = match &c.keys {
        Some(k) => format!("AES-{}{}", k.key_len() * 8, if k.gcm { " GCM" } else { "" }),
        None => "not encrypted".to_string(),
    };
    let latency = if write_only { c.peer_latency } else { c.rcv_latency };
    verbose!("{name}: connected to {}, latency {} ms, {cipher}", c.peer, latency.as_millis());
}

fn report_sent(name: &str, c: &Core) {
    let t = &c.tx.totals;
    if t.dropped > 0 {
        warning!("{name}: {} of {} packets were not received in time", t.dropped, t.packets);
    }
    if !c.tx.idle() && c.end.is_some() {
        warning!("{name}: the connection ended before everything was received");
    }
    verbose!("{name}: {} packets sent, {} of them again", t.packets + t.again, t.again);
}

/// One end of a connection (or of several), for a reader or a writer.
struct Connection {
    shared: Arc<Shared>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Connection {
    /// `None`: the program was asked to stop before there was a connection.
    fn open(url: &str, o: &SrtOptions, write_only: bool) -> io::Result<Option<Connection>> {
        let name = shown(url).to_string();
        let Some((c, socket, door)) = establish(url, o)? else { return Ok(None) };
        welcome(&name, &c, write_only);
        let state = State {
            cores: vec![Core::new(&c, o, write_only)],
            partial: Vec::with_capacity(o.payload),
            since: Instant::now(),
            ending: false,
            closed: false,
        };
        let shared = Arc::new(Shared {
            state: Mutex::new(state),
            news: Condvar::new(),
            net: Net { socket },
            name,
            options: o.clone(),
            door,
        });
        let s = shared.clone();
        let thread = std::thread::Builder::new().name("srt".into()).spawn(move || s.run())?;
        Ok(Some(Connection { shared, thread: Some(thread) }))
    }

    fn error(&self, kind: io::ErrorKind, what: &str) -> io::Error {
        io::Error::new(kind, format!("{}: {what}", self.shared.name))
    }

    /// The error of a connection that is over, for a writer.
    fn over(&self, end: End) -> io::Error {
        match end {
            End::Shutdown => self.error(io::ErrorKind::BrokenPipe, "the peer closed the connection"),
            End::Silence => self.error(io::ErrorKind::ConnectionReset, "the peer does not answer any more"),
        }
    }

    /// Say goodbye and stop the thread.
    fn close(&mut self) {
        {
            let mut s = self.shared.lock();
            s.cores.iter_mut().for_each(|c| c.leave(&self.shared.net));
            s.closed = true;
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

struct Writer(Connection);

impl Write for Writer {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        let shared = &*self.0.shared;
        let begin = Instant::now();
        let mut s = shared.lock();
        let mut done = 0;
        while done < data.len() {
            let now = Instant::now();
            if shared.door.is_some() {
                // The others do not wait for one whose way is too narrow for the stream.
                s.cores.iter_mut().filter(|c| !c.tx.ready()).for_each(|c| c.tx.catch_up(now));
            } else if let Some(end) = s.cores.first().and_then(|c| c.end) {
                return Err(self.0.over(end));
            }
            if s.cores.iter().all(|c| c.tx.ready()) {
                if s.partial.is_empty() {
                    s.since = now;
                }
                let n = (data.len() - done).min(shared.options.payload - s.partial.len());
                s.partial.extend_from_slice(&data[done..done + n]);
                done += n;
                if s.partial.len() == shared.options.payload {
                    s.finish_packet(now);
                    shared.pump(&mut s, now);
                }
                continue;
            }
            if shared.options.rw_timeout.is_some_and(|t| begin.elapsed() >= t) {
                return Err(self.0.error(io::ErrorKind::TimedOut, "timed out sending data"));
            }
            s = shared.wait(s, Duration::from_millis(1));
            shared.pump(&mut s, Instant::now());
        }
        Ok(done)
    }

    fn flush(&mut self) -> io::Result<()> {
        let now = Instant::now();
        let mut s = self.0.shared.lock();
        s.finish_packet(now);
        self.0.shared.pump(&mut s, now);
        Ok(())
    }
}

impl Drop for Writer {
    /// The peers get everything, and the time to hand it out.
    fn drop(&mut self) {
        let _ = self.flush();
        let shared = self.0.shared.clone();
        let begin = Instant::now();
        let mut s = shared.lock();
        s.ending = true;
        loop {
            let now = Instant::now();
            let limit = shared.options.linger.or(interrupted().then_some(Duration::from_secs(5)));
            let over = limit.is_some_and(|l| now.saturating_duration_since(begin) >= l);
            // (all of them have to be looked at)
            let waiting = s.cores.iter_mut().filter_map(|c| (!c.finished(now)).then_some(())).count();
            if waiting == 0 || over {
                break;
            }
            s = shared.wait(s, Duration::from_millis(5));
        }
        s.cores.iter().for_each(|c| report_sent(&shared.name, c));
        // (the thread could say it again)
        drop(s);
        self.0.close();
    }
}

struct Reader {
    c: Connection,
    data: VecDeque<u8>,
    told: bool,
}

impl Read for Reader {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        let begin = Instant::now();
        let shared = &*self.c.shared;
        let mut s = shared.lock();
        loop {
            if !self.data.is_empty() || out.is_empty() {
                return self.data.read(out);
            }
            let now = Instant::now();
            let Some(core) = s.cores.first_mut() else { return Ok(0) };
            let end = core.end;
            let data = &mut self.data;
            let next = core.rx.deliver(now, end.is_some(), &mut |d| data.extend(d));
            if !self.data.is_empty() {
                continue;
            }
            match end {
                // What came until then is a complete recording.
                Some(End::Silence) if core.rx.totals.packets > 0 => {
                    if !std::mem::replace(&mut self.told, true) {
                        warning!("{}: the peer does not answer any more, ending", shared.name);
                    }
                    return Ok(0);
                }
                Some(End::Shutdown) => return Ok(0),
                Some(e) => return Err(self.c.over(e)),
                None => {}
            }
            if interrupted() {
                return Ok(0);
            }
            if shared.options.rw_timeout.is_some_and(|t| begin.elapsed() >= t) {
                return Err(self.c.error(io::ErrorKind::TimedOut, "timed out waiting for data"));
            }
            let nap = next.map_or(Duration::MAX, |t| t.saturating_duration_since(now));
            s = shared.wait(s, nap.min(Duration::from_millis(100)));
        }
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        self.c.close();
        let s = self.c.shared.lock();
        let Some(core) = s.cores.first() else { return };
        let t = &core.rx.totals;
        let name = &self.c.shared.name;
        if t.lost > 0 {
            warning!("{name}: {} of {} packets were lost", t.lost, t.packets + t.lost);
        }
        if t.unreadable > 0 {
            warning!("{name}: {} packets could not be decrypted", t.unreadable);
        }
        if t.no_room > 0 {
            verbose!("{name}: {} packets found the receive buffer full", t.no_room);
        }
        verbose!("{name}: {} packets received, {} of them sent again", t.packets, t.again);
    }
}

/// A connection that was never made because the program was asked to stop.
struct Nothing;

impl Read for Nothing {
    fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
        Ok(0)
    }
}

pub fn open_input(url: &str, options: &Options) -> Result<Input> {
    let o = SrtOptions::parse(url, options)?;
    if o.max_callers > 1 {
        return Err(Error::arg(format!("{}: max_callers is for outputs, an input has one caller", shown(url))));
    }
    let r: Box<dyn Read + Send + Sync> = match Connection::open(url, &o, false).map_err(Error::Io)? {
        Some(c) => Box::new(Reader { c, data: VecDeque::new(), told: false }),
        None => Box::new(Nothing),
    };
    Ok(Input::from_reader(r, url))
}

pub fn open_output(url: &str, options: &Options) -> Result<Output> {
    let o = SrtOptions::parse(url, options)?;
    match Connection::open(url, &o, true).map_err(Error::Io)? {
        Some(c) => Ok(Output::from_writer(Box::new(Writer(c)), url)),
        None => Err(Error::Io(io::Error::new(io::ErrorKind::Interrupted, format!("{}: interrupted", shown(url))))),
    }
}
