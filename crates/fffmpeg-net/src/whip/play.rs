//! `-f whep -i https://server/live/whep`: a stream of a WebRTC server (WHEP,
//! draft-ietf-wish-whep). The options are those of the output, as far as they fit, and
//! `max_delay`: how long something missing is waited for (microseconds, default 400000).
use super::offer::{Format, Track};
use super::receive::{Incoming, Receiver};
use super::{ice, login, trouble, Connection, Out, Settings, Shared, Wishes};
use crate::log::verbose;
use crate::rtsp::{self, sdp, Describe};
use fffmpeg_core::{Demuxer, Input, Options, Result};
use std::io;
use std::sync::Arc;
use std::time::Instant;

/// Packets that wait for a slow reader.
const QUEUE: usize = 16_384;

/// What we can take, the best first.
fn wanted() -> [Track; 2] {
    let h264 = |id| ("H264/90000", format!("level-asymmetry-allowed=1;packetization-mode=1;profile-level-id={id}"));
    let hevc = ("H265/90000", String::from("level-id=180;profile-id=1;tier-flag=0;tx-mode=SRST"));
    let video = [h264("42e01f"), h264("42001f"), h264("4d001f"), h264("64001f"), hevc];
    let video = video.into_iter().zip((96..).step_by(2)).map(|((map, parameters), payload)| Format {
        payload,
        map: map.into(),
        parameters,
        again: Some(payload + 1),
    });
    let audio =
        [(111, "opus/48000/2", "minptime=10;useinbandfec=1;stereo=1"), (0, "PCMU/8000", ""), (8, "PCMA/8000", "")];
    let audio = audio.map(|(payload, map, parameters)| Format {
        payload,
        map: map.into(),
        parameters: parameters.into(),
        again: None,
    });
    [
        Track { video: true, formats: video.collect(), feedback: &["nack", "nack pli", "ccm fir"], ssrc: None },
        Track { video: false, formats: audio.into(), feedback: &["nack"], ssrc: None },
    ]
}

/// Ends the session when the last one who needs it is gone.
struct Session(Arc<Shared>, #[allow(dead_code)] std::sync::Mutex<Connection>);

impl Drop for Session {
    fn drop(&mut self) {
        verbose!("whep: {} packets came when they were asked for again", self.0.session().repaired());
    }
}

/// `-f whep`
pub fn demuxer(input: Input, options: &Options, describe: Describe) -> Result<Box<dyn Demuxer>> {
    let url = input.name().to_string();
    let http = login(&url, options)?;
    let settings = Settings::parse(options)?;
    let own = u32::from_be_bytes(ice::random());
    let (to, data) = std::sync::mpsc::sync_channel(QUEUE);
    let mut media = Vec::new();
    let c = Connection::open(&url, &http, &settings, ("", &wanted()), Wishes::default(), |a, session| {
        let mut streams = Vec::new();
        for (s, m) in a.sections.iter().zip(sdp::parse(&a.text).media) {
            if s.accepted && m.clock > 0 {
                streams.push(Incoming::new(m.payload, s.again(m.payload), m.kind == "video"));
                media.push(m);
            }
        }
        if streams.is_empty() {
            return Err(trouble(io::ErrorKind::InvalidData, "the server offers no stream that we can read"));
        }
        session.receive(Receiver::new(streams, own, to));
        Ok(())
    })?;
    for m in &media {
        verbose!("whep: {} as {}", m.kind, m.encoding);
    }
    let keep = Session(c.shared.clone(), c.into());
    let back = move |report: &[u8]| {
        let mut out = Out::new();
        // (the whole of it is kept, not only the part that is used here)
        let keep = &keep;
        keep.0.session().send(true, report, Instant::now(), &mut out);
        keep.0.port.send(&out);
    };
    rtsp::open_fed(&media, data, Box::new(back), options, describe)
}
