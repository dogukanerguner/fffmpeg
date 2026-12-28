//! One connection after the handshake: what comes in, what has to go out, and the timers.
use super::crypto::Keys;
use super::handshake::{flag, Connected, CONCLUSION};
use super::options::SrtOptions;
use super::packet::{self, control, Control, Packet};
use super::receive::Receiver;
use super::send::Sender;
use super::Net;
use std::net::SocketAddr;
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
pub enum End {
    /// The peer has said goodbye.
    Shutdown,
    Silence,
}

pub struct Core {
    pub own_id: u32,
    pub peer_id: u32,
    pub peer: SocketAddr,
    /// `None`: the socket knows the peer.
    pub to: Option<SocketAddr>,
    start: Instant,
    pub tx: Sender,
    pub rx: Receiver,
    /// An output does not look at what it receives.
    write_only: bool,
    passphrase: String,
    answer: Option<Vec<u8>>,
    pub end: Option<End>,
    /// The peer has said goodbye, but that may have overtaken some of its last packets.
    leaving: Option<Instant>,
    pub peer_latency: Duration,
    /// Everything had arrived when we wanted to leave.
    pub arrived: Option<Instant>,
    heard: Instant,
    pub refused: bool,
    said: Instant,
    next_ack: Instant,
}

impl Core {
    pub fn new(c: &Connected, o: &SrtOptions, write_only: bool) -> Core {
        let now = Instant::now();
        let peer = (c.peer_window, c.peer_latency, c.peer_flags & flag::TLPKTDROP != 0);
        Core {
            own_id: c.own_id,
            peer_id: c.peer_id,
            peer: c.peer,
            to: c.to,
            start: c.start,
            tx: Sender::new(o, (c.peer_id, c.send_isn, c.start), c.keys.clone(), peer, now),
            rx: Receiver::new(o, c.receive_isn, c.keys.clone(), c.rcv_latency, c.start, c.peer_time),
            write_only,
            passphrase: o.passphrase.clone().unwrap_or_default(),
            answer: c.answer.clone(),
            end: None,
            leaving: None,
            peer_latency: c.peer_latency,
            arrived: None,
            heard: now,
            refused: false,
            said: now,
            next_ack: now,
        }
    }

    fn rto(&self) -> Duration {
        Duration::from_micros((self.rx.rtt + 4 * self.rx.rtt_var) as u64 + 20_000)
    }

    pub fn control(&mut self, s: &Net, kind: u16, subtype: u16, info: u32, body: &[u8], now: Instant) {
        let time = now.saturating_duration_since(self.start).as_micros() as u32;
        s.send(&packet::control(kind, subtype, info, time, self.peer_id, body), self.to);
        self.said = now;
    }

    fn nak(&mut self, s: &Net, ranges: &[(u32, u32)], now: Instant) {
        for part in ranges.chunks(RANGES) {
            self.control(s, control::NAK, 0, 0, &packet::write_losses(part), now);
        }
    }

    pub fn receive(&mut self, s: &Net, bytes: &[u8], now: Instant) {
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
            Some(Packet::Control(c)) if c.to == 0 && c.kind == control::HANDSHAKE => {
                self.repeats(s, c.body);
            }
            _ => {}
        }
    }

    /// The peer repeats the end of its handshake if it has not got our answer.
    pub fn repeats(&self, s: &Net, body: &[u8]) -> bool {
        let ours = packet::be32(body, 24) == self.peer_id;
        if let Some(a) = self.answer.as_ref().filter(|_| ours && packet::be32(body, 20) == CONCLUSION) {
            s.send(a, self.to);
        }
        ours
    }

    fn command(&mut self, s: &Net, c: &Control, now: Instant) {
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
            control::HANDSHAKE => {
                self.repeats(s, c.body);
            }
            _ => {}
        }
    }

    /// Everything that depends on the clock.
    pub fn tick(&mut self, s: &Net, now: Instant) {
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

    pub fn pump(&mut self, s: &Net, now: Instant) {
        let rto = self.rto();
        let (mut sent, to) = (false, self.to);
        self.tx.pump(now, rto, &mut |p| {
            s.send(p, to);
            sent = true;
        });
        if sent {
            self.said = now;
        }
    }

    /// The goodbye. There is no answer to it: once more, in case it gets lost.
    pub fn leave(&mut self, s: &Net) {
        if self.end.is_none() && self.leaving.is_none() {
            for _ in 0..2 {
                self.control(s, control::SHUTDOWN, 0, 0, &[], Instant::now());
            }
        }
    }

    /// For a sender that is done: has the peer got everything, and the time to hand it out?
    /// Some receivers forget what they hold when the connection ends.
    pub fn finished(&mut self, now: Instant) -> bool {
        if self.end.is_some() {
            return true;
        }
        if !self.tx.idle() {
            self.arrived = None;
            // (as long as something still gets through, there is hope for the rest)
            return now.saturating_duration_since(self.tx.progress) >= PEER_TIMEOUT;
        }
        let rtt = Duration::from_micros(self.rx.rtt.clamp(0, 1_000_000) as u64);
        let wait = self.peer_latency + rtt + Duration::from_millis(20);
        now.saturating_duration_since(*self.arrived.get_or_insert(now)) >= wait
    }

    pub fn in_a_hurry(&self) -> bool {
        self.tx.waiting() || self.rx.has_unreported()
    }
}
