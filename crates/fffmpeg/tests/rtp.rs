//! `-f rtp`, `-sdp_file` and `.sdp` inputs through the `fffmpeg` binary, on the loopback
//! interface, and against the system `ffmpeg` where there is one.
#![cfg(all(feature = "network", feature = "mpegts", feature = "pcm", feature = "matroska"))]
#[path = "../../fffmpeg-net/tests/common/ports.rs"]
mod ports;

use ports::{free_pair, no_sockets};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};

const FFFMPEG: &str = env!("CARGO_BIN_EXE_fffmpeg");

fn spawn(bin: &str, args: &str) -> Child {
    let _lock = no_sockets();
    Command::new(bin)
        .args(["-hide_banner", "-v", "error", "-nostdin", "-y"])
        .args(args.split_whitespace())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| panic!("failed to run {bin}: {e}"))
}

/// (All that these programs print fits into a pipe.)
fn finish(mut child: Child) -> Output {
    let start = Instant::now();
    while child.try_wait().unwrap().is_none() {
        if start.elapsed() > Duration::from_secs(120) {
            let _ = child.kill();
            panic!("still running: {}", String::from_utf8_lossy(&child.wait_with_output().unwrap().stderr));
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    child.wait_with_output().unwrap()
}

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

struct Dir(PathBuf);
impl Dir {
    fn new(name: &str) -> Dir {
        let p = std::env::temp_dir().join(format!("fffmpeg-rtp-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&p).unwrap();
        Dir(p)
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

const TWO: &str = "-f lavfi -i sine=f=440:r=8000:d=2 -f lavfi -i sine=f=880:r=16000:d=2";

fn outputs(a: u16, b: u16) -> String {
    format!("-map 0 -c:a pcm_mulaw -f rtp rtp://127.0.0.1:{a} -map 1 -c:a pcm_alaw -rtpflags send_bye -f rtp rtp://127.0.0.1:{b}?ttl=1")
}

#[test]
fn descriptions() {
    let d = Dir::new("sdp");
    let (a, b) = (free_pair(), free_pair());
    let o = finish(spawn(FFFMPEG, &format!("{TWO} {}", outputs(a, b))));
    let shown = text(&o.stdout);
    assert!(o.status.success() && shown.starts_with("SDP:\nv=0\r\n"), "{shown}{}", text(&o.stderr));
    let file = d.0.join("x.sdp");
    let o = finish(spawn(FFFMPEG, &format!("-sdp_file {} {TWO} {}", file.display(), outputs(a, b))));
    assert!(o.status.success() && o.stdout.is_empty(), "{}", text(&o.stderr));
    let written = std::fs::read_to_string(&file).unwrap();
    assert_eq!(shown, format!("SDP:\n{written}\n"));
    let at = |s: &str| written.find(s).unwrap_or_else(|| panic!("no '{s}' in {written}"));
    assert!(
        at(&format!("m=audio {a} RTP/AVP 0\r\nc=IN IP4 127.0.0.1\r\n")) < at(&format!("m=audio {b} RTP/AVP 97\r\n"))
    );
    assert!(written.contains("a=rtpmap:97 PCMA/16000/1\r\n"), "{written}");
    for (args, want) in [
        (format!("-sdp_file {} {TWO} -f null -", file.display()), "No output streams in the SDP."),
        (format!("{TWO} -map 0 -map 1 -f rtp rtp://127.0.0.1:{a}"), "Only one stream"),
        (format!("{TWO} -c:a flac -f rtp rtp://127.0.0.1:{a}"), "Unsupported codec flac"),
        (format!("{TWO} -f mpegts rtp://127.0.0.1:{a}"), "-f rtp_mpegts"),
        (format!("{TWO} -f rtp there.rtp"), "rtp://host:port"),
        (format!("{TWO} -multicast_address 10.0.0.1 -rtsp_transport udp_multicast -rtsp_flags listen -f rtsp rtsp://127.0.0.1:{a}/x"), "multicast_address"),
        (format!("{TWO} -f rtp srtp://127.0.0.1:{a}"), "-srtp_out_suite"),
        (
            format!("{TWO} -srtp_out_suite AES_CM_128_HMAC_SHA1_80 -srtp_out_params {KEY} -f rtp rtp://127.0.0.1:{a}"),
            "srtp://",
        ),
    ] {
        let o = finish(spawn(FFFMPEG, &args));
        assert!(!o.status.success() && text(&o.stderr).contains(want), "{args}: {}", text(&o.stderr));
    }
}

/// Of a key and a salt that everybody knows.
const KEY: &str = "AAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwd";

/// Both streams, whole, from one program to another. `suite`: encrypted.
fn transfer(tx: &str, rx: &str, suite: Option<&str>) {
    let d = Dir::new(&format!("{}{}{}", tx.len(), rx.len(), suite.map_or(0, |s| s.len())));
    let (sdp, got): (_, PathBuf) = (d.0.join("x.sdp"), d.0.join("got.mkv"));
    let mut outputs = outputs(free_pair(), free_pair());
    if let Some(s) = suite {
        let with = format!("-srtp_out_suite {s} -srtp_out_params {KEY} -f rtp srtp://");
        outputs = outputs.replace("-f rtp rtp://", &with);
    }
    let out = format!("-sdp_file {} {outputs}", sdp.display());
    // once for the description, and then for the receiver that has it
    assert!(finish(spawn(tx, &format!("-t 0.1 {TWO} {out}"))).status.success());
    let args =
        format!("-protocol_whitelist file,udp,rtp,srtp -i {} -map 0 -c copy -t 1.5 {}", sdp.display(), got.display());
    let receiver = spawn(rx, &args);
    std::thread::sleep(Duration::from_millis(1500));
    // (`-re` for each of the two inputs)
    let paced = TWO.replace("-f lavfi", "-re -f lavfi");
    let o = finish(spawn(tx, &format!("{paced} {out}")));
    assert!(o.status.success(), "{}", text(&o.stderr));
    let o = finish(receiver);
    assert!(o.status.success(), "{tx} to {rx}: {}", text(&o.stderr));
    let bytes = |f: &Path, stream: usize| {
        let o = finish(spawn(FFFMPEG, &format!("-i {} -map 0:{stream} -c copy -f data -", f.display())));
        assert!(o.status.success(), "{}", text(&o.stderr));
        o.stdout
    };
    for (stream, (input, codec, rate)) in
        [("440:r=8000", "mulaw", 8000), ("880:r=16000", "alaw", 16_000)].iter().enumerate()
    {
        let args = format!("-f lavfi -i sine=f={input}:d=2 -c:a pcm_{codec} -f {codec} -");
        let (want, got) = (finish(spawn(tx, &args)).stdout, bytes(&got, stream));
        assert!(got.len() > *rate && want.starts_with(&got), "{tx} to {rx}, stream {stream}: {} bytes", got.len());
    }
}

#[test]
fn both_ways() {
    const LONG: Option<&str> = Some("AES_CM_128_HMAC_SHA1_80");
    const SHORT: Option<&str> = Some("AES_CM_128_HMAC_SHA1_32");
    transfer(FFFMPEG, FFFMPEG, None);
    transfer(FFFMPEG, FFFMPEG, LONG);
    if Command::new("ffmpeg").arg("-version").output().is_err() {
        eprintln!("skipped: no ffmpeg");
        return;
    }
    for suite in [None, LONG, SHORT] {
        transfer(FFFMPEG, "ffmpeg", suite);
        transfer("ffmpeg", FFFMPEG, suite);
    }
}
