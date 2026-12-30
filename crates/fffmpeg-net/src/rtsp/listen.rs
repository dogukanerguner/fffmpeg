//! The serving side of RTSP, as far as one sender needs it: ANNOUNCE says what comes, RECORD
//! that it begins (RFC 2326, 10.3 and 10.11).
use super::client::{Client, Guard, Url};
use super::payload::Payload;
use super::{bind_pair, choose, number_pair, sdp, transport_field, Live, Lower, Opened, Options, Pair, Pump, Track};
use crate::link::Link;
use crate::log::{verbose, warning};
use fffmpeg_core::io::interrupted;
use fffmpeg_core::{Error, Result};
use std::net::SocketAddr;
use std::time::Instant;

pub(super) fn accept(url: Url, o: &Options) -> Result<Opened> {
    let start = Instant::now();
    let mut wait = o.link.clone();
    loop {
        let link = Link::accept(&wait, &url.host, url.port, url.tls)?;
        let mut guard = Guard::new(url.login.clone())?;
        match receive(Client::accepted(url.clone(), link, o), &mut guard, o) {
            // Whoever does not know the password does not keep the others out.
            Err(e) if !guard.passed && !interrupted() => {
                warning!("{e}; still waiting for a sender");
                wait.listen_timeout = o.link.listen_timeout.map(|t| t.saturating_sub(start.elapsed()));
            }
            r => return r,
        }
    }
}

fn receive(mut c: Client, guard: &mut Guard, o: &Options) -> Result<Opened> {
    let peer = c.link.peer()?.ip();
    let (mut tracks, mut params) = (Vec::new(), Vec::new());
    let mut session: Option<sdp::Session> = None;
    let mut udp = false;
    let lower: Vec<Lower> = o.lower.iter().copied().filter(|l| *l != Lower::Multicast).collect();
    loop {
        let r = c.asked().map_err(|e| crate::link::context("rtsp: the sender went before it began", e))?;
        if !guard.lets_in(&mut c, &r).map_err(|e| crate::link::context("rtsp", e))? {
            continue;
        }
        match r.method.as_str() {
            "OPTIONS" => {
                c.reply(&r, "200 OK", "Public: OPTIONS, ANNOUNCE, SETUP, RECORD, TEARDOWN, GET_PARAMETER\r\n")?
            }
            "ANNOUNCE" => {
                let s = sdp::parse(&String::from_utf8_lossy(&r.with.body));
                verbose!("rtsp: {} streams are announced", s.media.len());
                if s.media.is_empty() {
                    c.reply(&r, "400 Bad Request", "")?;
                    return Err(Error::invalid("rtsp: the sender announces nothing"));
                }
                c.reply(&r, "200 OK", "")?;
                session = Some(s);
            }
            "SETUP" => {
                let Some(s) = &session else {
                    c.reply(&r, "455 Method Not Valid in This State", "")?;
                    continue;
                };
                // Which one: its control attribute is the end of the URL.
                let is_it = |m: &sdp::Media| {
                    let name = m.control.as_deref().unwrap_or("").trim_start_matches('/');
                    !name.is_empty() && r.uri.trim_end_matches('/').ends_with(name)
                };
                let Some(m) = s.media.iter().find(|m| is_it(m)).or((s.media.len() == 1).then(|| &s.media[0])) else {
                    c.reply(&r, "404 Not Found", "")?;
                    continue;
                };
                let Some((by, wish)) = r.with.header("Transport").and_then(|t| choose(t, &lower)) else {
                    c.reply(&r, "461 Unsupported Transport", "")?;
                    continue;
                };
                let (tcp, wish) = (by == Lower::Tcp, wish.to_string());
                let ports = transport_field(&wish, "client_port").and_then(number_pair);
                if c.session.is_none() {
                    c.session = Some(format!("{:08x}{:08x}", super::random(), super::random()));
                }
                let (payload, p) = match Payload::new(m) {
                    // (a sender that is told no gives up altogether: what we cannot read is
                    // taken and thrown away)
                    Ok(r) => (Some(r.0), r.1),
                    Err(e) => {
                        warning!("{e} is left out");
                        (None, fffmpeg_core::CodecParameters::new(fffmpeg_core::CodecId::Unknown))
                    }
                };
                let payload = payload.filter(|_| !o.unwanted.contains(&m.kind.as_str()));
                let n = tracks.len() as u8 * 2;
                let (mut channels, mut pair) = ((n, n + 1), None::<Pair>);
                if tcp {
                    channels = transport_field(&wish, "interleaved")
                        .and_then(number_pair)
                        .map_or(channels, |(a, b)| (a.min(255) as u8, b.min(255) as u8));
                    let t = format!(
                        "Transport: RTP/AVP/TCP;unicast;interleaved={}-{};mode=record\r\n",
                        channels.0, channels.1
                    );
                    c.reply(&r, "200 OK", &t)?;
                } else {
                    let (a, b) = ports.unwrap_or_default();
                    let mut own = bind_pair(peer, o)?;
                    own.to = Some((SocketAddr::new(peer, a), SocketAddr::new(peer, b)));
                    let port = own.media.local_addr()?.port();
                    pair = Some(own);
                    udp = true;
                    let t = format!(
                        "Transport: RTP/AVP;unicast;client_port={a}-{b};server_port={port}-{};mode=record\r\n",
                        port + 1
                    );
                    c.reply(&r, "200 OK", &t)?;
                }
                if let Some(payload) = payload {
                    if tracks.len() < 100 {
                        tracks.push(Track::new(m, payload, &p, channels, pair, o));
                        params.push(p);
                    }
                }
            }
            "RECORD" if !tracks.is_empty() => {
                let pump = match udp {
                    false => None,
                    true => {
                        let pairs: Vec<&Pair> = tracks.iter().filter_map(|t| t.pair.as_ref()).collect();
                        if pairs.len() != tracks.len() {
                            return Err(Error::Unsupported("rtsp: some streams over TCP and some over UDP".into()));
                        }
                        Some(Pump::start(&pairs, vec![peer.to_canonical()], Vec::new())?)
                    }
                };
                c.reply(&r, "200 OK", "")?;
                verbose!("rtsp: receiving {} streams", tracks.len());
                let title = session.map(|s| s.name).unwrap_or_default();
                return Ok(Opened { live: Live::new(Some(c), pump, tracks, o.link.rw_timeout), params, title });
            }
            "GET_PARAMETER" | "SET_PARAMETER" => c.reply(&r, "200 OK", "")?,
            "TEARDOWN" => {
                c.reply(&r, "200 OK", "")?;
                return Err(Error::invalid("rtsp: the sender went before it began"));
            }
            "RECORD" => c.reply(&r, "455 Method Not Valid in This State", "")?,
            _ => c.reply(&r, "501 Not Implemented", "Allow: OPTIONS, ANNOUNCE, SETUP, RECORD, TEARDOWN\r\n")?,
        }
    }
}
