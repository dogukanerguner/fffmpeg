//! SRT, `srt://`: a live stream in datagrams, with lost ones sent again and a fixed delay.
//!
//! Written from the protocol's Internet-Draft (draft-sharabayko-srt-01). What is here is the
//! live mode: caller and listener, both of them sending or receiving, encryption with a
//! passphrase and changing keys, retransmission, delivery by timestamp and late packet drop.
//! Not here: the rendezvous mode, the file and buffer modes, connection groups (bonding),
//! packet filters (FEC), AES-GCM, and peers older than SRT 1.3.
//!
//! ```text
//! srt://host:port?streamid=...            call host
//! srt://:port?mode=listener               wait for one caller
//! ```
//!
//! The options have ffmpeg's names, see [`options`]. They are given on the command line or in
//! the URL, which wins.
mod crypto;
mod handshake;
pub mod options;
mod packet;
mod receive;
mod send;

use crate::log::{verbose, warning};
use crypto::Keys;
use fffmpeg_core::io::interrupted;
use fffmpeg_core::{Error, Input, Options, Output, Result};
use handshake::{establish, flag, Connected};
use options::{shown, SrtOptions};
use packet::{control, Control, Packet};
use receive::Receiver;
use send::Sender;
use std::collections::VecDeque;
use std::io::{self, Read, Write};
use std::net::UdpSocket;
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

const ACK_PERIOD: Duration = Duration::from_millis(10);
const KEEPALIVE: Duration = Duration::from_secs(1);
/// A peer that is silent for so long is gone.
const PEER_TIMEOUT: Duration = Duration::from_secs(5);
/// So long, when its computer says that nobody is there.
const REFUSED_TIMEOUT: Duration = Duration::from_secs(1);
/// Loss reports have to fit a packet: ranges of two words.
const RANGES: usize = 180;

#[derive(Clone, Copy, PartialEq)]
enum End {
    /// The peer has said goodbye.
    Shutdown,
    Silence,
}

struct Core {
    own_id: u32,
    peer_id: u32,
    start: Instant,
    tx: Sender,
    rx: Receiver,
    /// An output does not look at what it receives.
    write_only: bool,
    passphrase: String,
    answer: Option<Vec<u8>>,
    end: Option<End>,
    /// The peer has said goodbye, but that may have overtaken some of its last packets.
    leaving: Option<Instant>,
    /// We are done.
    closed: bool,
    heard: Instant,
    refused: bool,
    said: Instant,
    next_ack: Instant,
}

struct Shared {
    core: Mutex<Core>,
    /// Something arrived, there is room, or it is over.
    news: Condvar,
    socket: UdpSocket,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, Core> {
        self.core.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn wait<'a>(&self, core: MutexGuard<'a, Core>, time: Duration) -> MutexGuard<'a, Core> {
        self.news.wait_timeout(core, time).unwrap_or_else(|e| e.into_inner()).0
    }

    /// Losing a datagram here is like losing it on the way.
    fn send(&self, packet: &[u8]) {
        for _ in 0..20 {
            match self.socket.send(packet) {
                // The queue of the network interface is full (BSD systems do not wait).
                Err(e) if e.kind() == io::ErrorKind::WouldBlock || cfg!(unix) && e.raw_os_error() == Some(55) => {
                    std::thread::sleep(Duration::from_micros(200))
                }
                _ => return,
            }
        }
    }
}

impl Core {
    fn new(c: &Connected, o: &SrtOptions, write_only: bool) -> Core {
        let now = Instant::now();
        let peer = (c.peer_window, c.peer_latency, c.peer_flags & flag::TLPKTDROP != 0);
        Core {
            own_id: c.own_id,
            peer_id: c.peer_id,
            start: c.start,
            tx: Sender::new(o, (c.peer_id, c.send_isn, c.start), c.keys.clone(), peer, now),
            rx: Receiver::new(o, c.receive_isn, c.keys.clone(), c.rcv_latency, c.start, c.peer_time),
            write_only,
            passphrase: o.passphrase.clone().unwrap_or_default(),
            answer: c.answer.clone(),
            end: None,
            leaving: None,
            closed: false,
            heard: now,
            refused: false,
            said: now,
            next_ack: now,
        }
    }

    fn rto(&self) -> Duration {
        Duration::from_micros((self.rx.rtt + 4 * self.rx.rtt_var) as u64 + 20_000)
    }

    fn control(&mut self, s: &Shared, kind: u16, subtype: u16, info: u32, body: &[u8], now: Instant) {
        let time = now.saturating_duration_since(self.start).as_micros() as u32;
        s.send(&packet::control(kind, subtype, info, time, self.peer_id, body));
        self.said = now;
    }

    fn nak(&mut self, s: &Shared, ranges: &[(u32, u32)], now: Instant) {
        for part in ranges.chunks(RANGES) {
            self.control(s, control::NAK, 0, 0, &packet::write_losses(part), now);
        }
    }

    fn receive(&mut self, s: &Shared, bytes: &[u8], now: Instant) {
        match packet::parse(bytes) {
            Some(Packet::Data(d)) if d.to == self.own_id => {
                self.heard = now;
                if let Some(gap) = self.rx.data(&d, now) {
                    self.nak(s, &[gap], now);
                }
                if let Some(seq) = self.rx.light_ack() {
                    self.control(s, control::ACK, 0, 0, &seq.to_be_bytes(), now);
                }
            }
            Some(Packet::Control(c)) if c.to == self.own_id => {
                self.heard = now;
                self.refused = false;
                self.command(s, &c, now);
            }
            // The caller has not got the answer.
            Some(Packet::Control(c)) if c.to == 0 && c.kind == control::HANDSHAKE => {
                if let Some(a) = self.answer.as_ref().filter(|_| packet::be32(c.body, 24) == self.peer_id) {
                    if packet::be32(c.body, 20) == u32::MAX {
                        s.send(a);
                    }
                }
            }
            _ => {}
        }
    }

    fn command(&mut self, s: &Shared, c: &Control, now: Instant) {
        let word = |i: usize| packet::be32(c.body, i * 4);
        match c.kind {
            control::ACK => {
                // (a light one has only the sequence number)
                let window = (c.body.len() >= 16).then(|| word(3));
                if c.body.len() >= 4 {
                    self.tx.acknowledged(word(0), window, now);
                }
                if window.is_some() && c.info != 0 {
                    self.control(s, control::ACKACK, 0, c.info, &[], now);
                    if self.write_only {
                        // Only the receiver measures.
                        (self.rx.rtt, self.rx.rtt_var) =
                            (word(1).min(10_000_000) as i64, word(2).min(10_000_000) as i64);
                    }
                }
            }
            control::NAK => {
                let rtt = Duration::from_micros(self.rx.rtt as u64);
                for (a, b) in self.tx.lost(&packet::read_losses(c.body), rtt, now) {
                    self.control(s, control::DROPREQ, 0, 0, &[a.to_be_bytes(), b.to_be_bytes()].concat(), now);
                }
            }
            control::ACKACK => self.rx.ackack(c.info, c.time, now),
            control::DROPREQ => self.rx.dropped(word(0), word(1)),
            control::SHUTDOWN if self.write_only => self.end = self.end.or(Some(End::Shutdown)),
            control::SHUTDOWN => {
                let wait = Duration::from_micros(self.rx.rtt.clamp(5_000, 100_000) as u64);
                self.leaving = self.leaving.or(Some(now + wait));
            }
            // a new key, or the word that ours has come
            control::USER if c.subtype == 3 => {
                let r = self.rx.keys.get_or_insert_with(Keys::default).read(c.body, &self.passphrase);
                if r.is_ok() {
                    self.control(s, control::USER, 4, 0, c.body, now);
                }
            }
            control::USER if c.subtype == 4 => self.tx.key_confirmed(c.body),
            _ => {}
        }
    }

    /// Everything that depends on the clock.
    fn tick(&mut self, s: &Shared, now: Instant) {
        let silence = now.saturating_duration_since(self.heard);
        if silence > PEER_TIMEOUT || self.refused && silence > REFUSED_TIMEOUT {
            self.end = self.end.or(Some(End::Silence));
        }
        if self.leaving.is_some_and(|t| now >= t) {
            self.end = self.end.or(Some(End::Shutdown));
        }
        // (nobody is there to talk to)
        if self.end.is_some() || self.leaving.is_some() {
            return;
        }
        if now >= self.next_ack {
            self.next_ack = now + ACK_PERIOD;
            if self.write_only {
                self.rx.deliver(now, false, &mut |_| {});
            }
            if let Some(a) = self.rx.ack(now) {
                let (packets, bytes) = self.rx.rates;
                let words = [a.seq, self.rx.rtt as u32, self.rx.rtt_var as u32, a.free, packets, packets, bytes];
                let body: Vec<u8> = words.iter().flat_map(|w| w.to_be_bytes()).collect();
                self.control(s, control::ACK, 0, a.number, &body, now);
            }
            let overdue = self.rx.overdue(now);
            self.nak(s, &overdue, now);
        } else if self.rx.has_unreported() {
            let overdue = self.rx.overdue(now);
            self.nak(s, &overdue, now);
        }
        self.pump(s, now);
        if now.saturating_duration_since(self.said) >= KEEPALIVE {
            self.control(s, control::KEEPALIVE, 0, 0, &[], now);
        }
    }

    fn pump(&mut self, s: &Shared, now: Instant) {
        let rto = self.rto();
        let mut sent = false;
        self.tx.pump(now, rto, &mut |p| {
            s.send(p);
            sent = true;
        });
        if sent {
            self.said = now;
        }
    }
}

/// The thread of a connection: it receives, and keeps the timers.
fn run(s: &Shared) {
    let mut buf = vec![0u8; 65_536];
    let mut timeout = Duration::ZERO;
    loop {
        let wanted = {
            let mut core = s.lock();
            core.tick(s, Instant::now());
            s.news.notify_all();
            if core.closed || core.end.is_some() {
                return;
            }
            Duration::from_millis(if core.tx.waiting() || core.rx.has_unreported() { 1 } else { 5 })
        };
        if wanted != timeout {
            timeout = wanted;
            let _ = s.socket.set_read_timeout(Some(timeout));
        }
        match s.socket.recv(&mut buf) {
            Ok(n) => s.lock().receive(s, &buf[..n], Instant::now()),
            Err(e) if e.kind() == io::ErrorKind::ConnectionRefused || e.kind() == io::ErrorKind::ConnectionReset => {
                s.lock().refused = true;
                std::thread::sleep(Duration::from_millis(1));
            }
            Err(e) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) => {}
            Err(_) => std::thread::sleep(Duration::from_millis(1)),
        }
    }
}

/// One end of a connection, for a reader or a writer.
struct Connection {
    shared: Arc<Shared>,
    thread: Option<std::thread::JoinHandle<()>>,
    name: String,
    rw_timeout: Option<Duration>,
    linger: Option<Duration>,
    peer_latency: Duration,
}

impl Connection {
    /// `None`: the program was asked to stop before there was a connection.
    fn open(url: &str, o: &SrtOptions, write_only: bool) -> io::Result<Option<Connection>> {
        let name = shown(url).to_string();
        let Some(c) = establish(url, o)? else { return Ok(None) };
        let cipher = match &c.keys {
            Some(k) => format!("AES-{}", k.key_len() * 8),
            None => "not encrypted".to_string(),
        };
        let latency = if write_only { c.peer_latency } else { c.rcv_latency };
        verbose!("{name}: connected to {}, latency {} ms, {cipher}", c.peer, latency.as_millis());
        let core = Mutex::new(Core::new(&c, o, write_only));
        let peer_latency = c.peer_latency;
        let shared = Arc::new(Shared { core, news: Condvar::new(), socket: c.socket });
        let s = shared.clone();
        let thread = std::thread::Builder::new().name("srt".into()).spawn(move || run(&s))?;
        let (rw_timeout, linger) = (o.rw_timeout, o.linger);
        Ok(Some(Connection { shared, thread: Some(thread), name, rw_timeout, linger, peer_latency }))
    }

    fn error(&self, kind: io::ErrorKind, what: &str) -> io::Error {
        io::Error::new(kind, format!("{}: {what}", self.name))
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
            let mut core = self.shared.lock();
            if core.end.is_none() && core.leaving.is_none() {
                // (there is no answer to this: once more, in case it gets lost)
                for _ in 0..2 {
                    core.control(&self.shared, control::SHUTDOWN, 0, 0, &[], Instant::now());
                }
            }
            core.closed = true;
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

struct Writer(Connection);

impl Write for Writer {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        let c = &self.0;
        let begin = Instant::now();
        let mut core = c.shared.lock();
        let mut done = 0;
        while done < data.len() {
            if let Some(end) = core.end {
                return Err(c.over(end));
            }
            let now = Instant::now();
            if core.tx.ready() {
                done += core.tx.write(&data[done..], now);
                core.pump(&c.shared, now);
                continue;
            }
            if c.rw_timeout.is_some_and(|t| begin.elapsed() >= t) {
                return Err(c.error(io::ErrorKind::TimedOut, "timed out sending data"));
            }
            core = c.shared.wait(core, Duration::from_millis(1));
            core.pump(&c.shared, Instant::now());
        }
        Ok(done)
    }

    fn flush(&mut self) -> io::Result<()> {
        let now = Instant::now();
        let mut core = self.0.shared.lock();
        core.tx.finish_packet(now);
        core.pump(&self.0.shared, now);
        Ok(())
    }
}

impl Drop for Writer {
    /// The peer gets everything, and the time to hand it out: some receivers forget what
    /// they hold when the connection ends.
    fn drop(&mut self) {
        let _ = self.flush();
        let c = &mut self.0;
        let begin = Instant::now();
        let limit = c.linger.unwrap_or(Duration::from_secs(5));
        let mut arrived = None;
        loop {
            let core = c.shared.lock();
            let now = Instant::now();
            if core.end.is_some() || now.saturating_duration_since(begin) >= limit {
                break;
            }
            if core.tx.idle() {
                let rtt = Duration::from_micros(core.rx.rtt.clamp(0, 1_000_000) as u64);
                let wait = c.peer_latency + rtt + Duration::from_millis(20);
                if now.saturating_duration_since(*arrived.get_or_insert(now)) >= wait {
                    break;
                }
            }
            drop(c.shared.wait(core, Duration::from_millis(5)));
        }
        let core = c.shared.lock();
        let t = &core.tx.totals;
        if t.dropped > 0 {
            warning!("{}: {} of {} packets were not received in time", c.name, t.dropped, t.packets);
        }
        if !core.tx.idle() && core.end.is_some() {
            warning!("{}: the connection ended before everything was received", c.name);
        }
        verbose!("{}: {} packets sent, {} of them again", c.name, t.packets + t.again, t.again);
        drop(core);
        c.close();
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
        let mut core = self.c.shared.lock();
        loop {
            if !self.data.is_empty() || out.is_empty() {
                return self.data.read(out);
            }
            let now = Instant::now();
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
                        warning!("{}: the peer does not answer any more, ending", self.c.name);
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
            if self.c.rw_timeout.is_some_and(|t| begin.elapsed() >= t) {
                return Err(self.c.error(io::ErrorKind::TimedOut, "timed out waiting for data"));
            }
            let nap = next.map_or(Duration::MAX, |t| t.saturating_duration_since(now));
            core = self.c.shared.wait(core, nap.min(Duration::from_millis(100)));
        }
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        self.c.close();
        let core = self.c.shared.lock();
        let t = &core.rx.totals;
        let name = &self.c.name;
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
