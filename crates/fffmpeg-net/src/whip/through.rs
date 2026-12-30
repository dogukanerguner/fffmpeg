//! The connections to TURN servers, beside the UDP port that is used for everything else.
use super::turn::{self, Place, Relay};
use super::{Port, TICK};
use crate::link::{Link, LinkOptions};
use crate::log::{verbose, warning};
use fffmpeg_core::Options;
use std::io;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// So many servers are tried at the same time.
const MOST: usize = 4;
/// For connecting by TCP, and for what does not go out there.
const LIMIT: Duration = Duration::from_secs(5);

enum Way {
    Udp(SocketAddr),
    Connecting,
    /// What has come so far of the next message.
    Stream(Box<Link>, Vec<u8>),
}

pub struct Through {
    name: String,
    relay: Mutex<Relay>,
    way: Mutex<Way>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Through {
    /// Ask these servers for a way to `peers`.
    pub fn open(places: &[Place], peers: &[SocketAddr], options: &Options, now: Instant) -> Vec<Arc<Through>> {
        // (the address that a server gives us is one of IPv4)
        let peers: Vec<SocketAddr> = peers.iter().filter(|p| p.is_ipv4()).copied().collect();
        let mut all = Vec::new();
        for p in places.iter().take(MOST) {
            let kind = ["UDP", "TCP", "TLS"][p.tcp as usize + p.tls as usize];
            let name = format!("the TURN server {}:{} ({kind})", p.host, p.port);
            let way = match p.tcp {
                true => Way::Connecting,
                false => match crate::udp::resolve("whip", &p.host, p.port) {
                    Ok(a) => Way::Udp(SocketAddr::new(a.ip().to_canonical(), a.port())),
                    Err(e) => {
                        warning!("whip: {name}: {e}");
                        continue;
                    }
                },
            };
            let relay = Mutex::new(Relay::new(p, all.len(), &peers, now));
            let t = Arc::new(Through { name, relay, way: Mutex::new(way) });
            if p.tcp {
                // (nobody waits for that: perhaps it works without)
                let (o, p, t) = (options.clone(), p.clone(), t.clone());
                let _ = std::thread::Builder::new().name("turn".into()).spawn(move || t.connect(o, &p));
            }
            all.push(t);
        }
        all
    }

    fn connect(&self, tls: Options, p: &Place) {
        let o = LinkOptions { rw_timeout: Some(LIMIT), tls, ..LinkOptions::default() };
        match Link::connect(&o, &p.host, p.port, p.tls) {
            Ok(link) => *lock(&self.way) = Way::Stream(link.into(), Vec::new()),
            Err(e) => self.fail(e),
        }
    }

    fn fail(&self, e: io::Error) {
        let mut r = lock(&self.relay);
        if r.failure().is_none() {
            verbose!("whip: {}: {e}", self.name);
            r.fail(e.to_string());
        }
    }

    /// The candidates of the peer with the names that they have here.
    pub fn aliases(&self) -> Vec<(SocketAddr, SocketAddr)> {
        lock(&self.relay).aliases()
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// Our address there, once there is one.
    pub fn own(&self) -> Option<SocketAddr> {
        lock(&self.relay).own()
    }

    pub fn trouble(&self) -> Option<String> {
        lock(&self.relay).failure().map(|f| format!("{}: {f}", self.name))
    }

    fn write(&self, port: &Port, messages: Vec<Vec<u8>>) {
        if messages.is_empty() {
            return;
        }
        let mut way = lock(&self.way);
        let r = match &mut *way {
            Way::Udp(to) => {
                port.send(&messages.into_iter().map(|m| (*to, m)).collect::<Vec<_>>());
                Ok(())
            }
            Way::Connecting => Ok(()),
            Way::Stream(link, _) => messages.iter().try_for_each(|m| link.write_all(m)),
        };
        drop(way);
        r.unwrap_or_else(|e| self.fail(e));
    }

    /// To the peer with this name; false: it is not one of ours.
    pub fn send(&self, port: &Port, alias: SocketAddr, data: &[u8]) -> bool {
        let r = lock(&self.relay);
        if !r.is_ours(alias) {
            return false;
        }
        let message = r.wrap(alias, data);
        drop(r);
        self.write(port, message.into_iter().collect());
        true
    }

    /// Something has come by UDP; `None`: from somebody else. Otherwise what a peer has sent, if
    /// it is that.
    pub fn input<'a>(&self, from: SocketAddr, data: &'a [u8], now: Instant) -> Option<Option<(SocketAddr, &'a [u8])>> {
        matches!(&*lock(&self.way), Way::Udp(server) if *server == from).then(|| lock(&self.relay).input(data, now))
    }

    /// Do what the time asks for, and take what has come by TCP.
    pub fn poll(&self, port: &Port, now: Instant, mut peer: impl FnMut(SocketAddr, &[u8])) {
        let mut messages = Vec::new();
        let mut trouble = None;
        {
            let mut way = lock(&self.way);
            match &mut *way {
                Way::Connecting => return,
                Way::Udp(_) => {}
                Way::Stream(link, got) => {
                    let mut buf = [0; 16_384];
                    let begun = Instant::now();
                    while begun.elapsed() < TICK {
                        match link.poll(&mut buf) {
                            Ok(None) => break,
                            Ok(Some(0)) => trouble = Some(io::Error::other("it has closed the connection")),
                            Ok(Some(n)) => got.extend_from_slice(&buf[..n]),
                            Err(e) => trouble = Some(e),
                        }
                        if trouble.is_some() {
                            break;
                        }
                    }
                    let mut at = 0;
                    while let Some(n) = turn::length(&got[at..]).filter(|n| got.len() - at >= *n) {
                        messages.push(got[at..at + n].to_vec());
                        at += n;
                    }
                    got.drain(..at);
                }
            }
        }
        let mut out = turn::Out::new();
        {
            let mut r = lock(&self.relay);
            let had = r.own();
            let come: Vec<_> = messages.iter().filter_map(|m| r.input(m, now)).collect();
            r.poll(now, &mut out);
            if let Some(own) = r.own().filter(|_| had.is_none()) {
                verbose!("whip: {} gives us {own}", self.name);
            }
            drop(r);
            come.into_iter().for_each(|(from, data)| peer(from, data));
        }
        self.write(port, out);
        if let Some(e) = trouble {
            self.fail(e);
        }
    }

    pub fn close(&self, port: &Port) {
        let mut out = turn::Out::new();
        lock(&self.relay).close(&mut out);
        self.write(port, out);
        if let Way::Stream(link, _) = &mut *lock(&self.way) {
            link.close(Duration::from_millis(100));
        }
    }
}
