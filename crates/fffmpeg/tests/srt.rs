//! `srt://` end to end through the `fffmpeg` binary on the loopback interface, with itself
//! and, where it is built with libsrt, with the system `ffmpeg`.
#![cfg(all(feature = "network", feature = "native", feature = "bridges"))]
use std::net::{TcpListener, UdpSocket};
use std::path::PathBuf;
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

const FFFMPEG: &str = env!("CARGO_BIN_EXE_fffmpeg");
/// No test waits longer than this for a child process.
const LIMIT: Duration = Duration::from_secs(120);
/// Both ends start at the same time, on a machine that may be busy.
const PATIENT: &str = "connect_timeout=60000";

fn ffmpeg_has_srt() -> bool {
    static HAVE: OnceLock<bool> = OnceLock::new();
    *HAVE.get_or_init(|| {
        let o = Command::new("ffmpeg").args(["-hide_banner", "-protocols"]).output();
        o.is_ok_and(|o| String::from_utf8_lossy(&o.stdout).lines().any(|l| l.trim() == "srt"))
    })
}

struct Dir(PathBuf);
impl Dir {
    fn new(name: &str) -> Dir {
        let p = std::env::temp_dir().join(format!("fffmpeg-srt-test-{}-{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Dir(p)
    }
    fn path(&self, f: &str) -> String {
        self.0.join(f).to_string_lossy().into_owned()
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Held while a program is started and while a port is tried out.
static SPAWN: Mutex<()> = Mutex::new(());

/// See `sockets.rs`: ports below the range the system hands out, each used once, from a
/// range that no other test has. The block of this process is reserved with a TCP socket on
/// its first port, which UDP does not mind: copies of this program never share one.
fn free_port() -> u16 {
    const BLOCK: u32 = 50;
    const BLOCKS: u32 = 120;
    static NEXT: AtomicU32 = AtomicU32::new(0);
    static BASE: OnceLock<(TcpListener, u32)> = OnceLock::new();
    // a program that another test starts at that moment could inherit a socket, and the port
    // would stay taken for as long as it runs
    let _no_spawn = SPAWN.lock().unwrap_or_else(|e| e.into_inner());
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

fn spawn(bin: &str, level: &str, args: &str) -> Child {
    let _lock = SPAWN.lock().unwrap_or_else(|e| e.into_inner());
    Command::new(bin)
        .args(["-hide_banner", "-v", level, "-nostdin", "-y"])
        .args(args.split_whitespace())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| panic!("failed to run {bin}: {e}"))
}

fn finish(mut child: Child) -> Output {
    let id = child.id();
    let (done, finished) = std::sync::mpsc::channel();
    let (mut out, mut err) = (child.stdout.take().unwrap(), child.stderr.take().unwrap());
    std::thread::spawn(move || {
        use std::io::Read;
        let err = std::thread::spawn(move || {
            let mut b = Vec::new();
            err.read_to_end(&mut b).map(|_| b)
        });
        let mut b = Vec::new();
        let _ = out.read_to_end(&mut b);
        let _ = done.send((b, err.join().unwrap().unwrap_or_default()));
    });
    let Ok((stdout, stderr)) = finished.recv_timeout(LIMIT) else {
        let _ = child.kill();
        let _ = child.wait();
        panic!("process {id} did not finish within {LIMIT:?}");
    };
    Output { status: child.wait().unwrap(), stdout, stderr }
}

fn text(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn ok(o: Output, what: &str) -> Output {
    assert!(o.status.success(), "{what} failed ({}):\n{}", o.status, text(&o));
    o
}

/// Three seconds of H.264 and AAC in a transport stream, made once.
fn source() -> &'static str {
    static SRC: OnceLock<String> = OnceLock::new();
    SRC.get_or_init(|| {
        let p = std::env::temp_dir().join(format!("fffmpeg-srt-src-{}.ts", std::process::id()));
        let p = p.to_string_lossy().into_owned();
        let args = format!(
            "-f lavfi -i testsrc2=s=320x240:r=25:d=3 -f lavfi -i sine=f=440:r=44100:d=3 \
             -c:v libx264 -b:v 400k -g 25 -c:a aac -b:a 96k {p}"
        );
        ok(finish(spawn(FFFMPEG, "error", &args)), "the source");
        p
    })
}

fn hash(file: &str) -> String {
    let args = format!("-i {file} -map 0:v -map 0:a -c copy -f streamhash -");
    let o = ok(finish(spawn(FFFMPEG, "error", &args)), file);
    String::from_utf8(o.stdout).unwrap()
}

/// The checksums of the packets of a stream.
fn frames(file: &str, stream: &str) -> Vec<String> {
    let args = format!("-i {file} -map 0:{stream} -c copy -f framemd5 -");
    let o = ok(finish(spawn(FFFMPEG, "error", &args)), file);
    let lines = String::from_utf8(o.stdout).unwrap();
    lines.lines().filter(|l| !l.starts_with('#')).map(|l| l.rsplit(',').next().unwrap().to_string()).collect()
}

/// From `tx` to `rx` in real time; everything has to arrive.
fn transfer(tx: &str, rx: &str, sender_calls: bool, query: &str) {
    let d = Dir::new(&format!("{}{}{sender_calls}{}", tx.len(), rx.len(), query.len()));
    let (port, got) = (free_port(), d.path("got.ts"));
    let url = |listens: bool| {
        let mode = if listens { "mode=listener".into() } else { format!("mode=caller&{PATIENT}") };
        format!("srt://127.0.0.1:{port}?{mode}&{query}")
    };
    let receiver = spawn(rx, "error", &format!("-i {} -map 0 -c copy {got}", url(sender_calls)));
    let args = format!("-re -i {} -map 0 -c copy -f mpegts {}", source(), url(!sender_calls));
    let sender = spawn(tx, "error", &args);
    ok(finish(sender), "the sender");
    ok(finish(receiver), "the receiver");
    if tx == FFFMPEG {
        assert_eq!(hash(&got), hash(source()), "{tx} to {rx}, {sender_calls} {query}");
        return;
    }
    // ffmpeg closes the connection without waiting for its last packets.
    for (stream, tail) in [("v", 10), ("a", 25)] {
        let (got, want) = (frames(&got, stream), frames(source(), stream));
        assert!(got.len() + tail >= want.len(), "{} of {}, {sender_calls} {query}", got.len(), want.len());
        assert!(got.iter().zip(&want).take(got.len().saturating_sub(4)).all(|(a, b)| a == b), "{sender_calls} {query}");
    }
}

#[test]
fn caller_and_listener() {
    transfer(FFFMPEG, FFFMPEG, true, "");
    transfer(FFFMPEG, FFFMPEG, false, "passphrase=correct%20horse&latency=300000");
}

#[test]
fn with_ffmpeg() {
    if !ffmpeg_has_srt() {
        assert!(std::env::var_os("FFFMPEG_WANT_LIBSRT").is_none(), "no ffmpeg with libsrt");
        eprintln!("skipped: no ffmpeg with libsrt");
        return;
    }
    for sender_calls in [true, false] {
        for query in ["", "passphrase=correcthorse&pbkeylen=16", "passphrase=correcthorse&pbkeylen=32"] {
            transfer(FFFMPEG, "ffmpeg", sender_calls, query);
            transfer("ffmpeg", FFFMPEG, sender_calls, query);
        }
    }
}

/// One encode to two receivers.
#[test]
fn two_outputs() {
    let d = Dir::new("tee");
    let ports = [0, 1].map(|_| free_port());
    let rx = [0, 1].map(|i| {
        let args =
            format!("-i srt://127.0.0.1:{}?mode=listener -map 0 -c copy {}", ports[i], d.path(&format!("{i}.ts")));
        spawn(FFFMPEG, "error", &args)
    });
    let to = ports.map(|p| format!("[f=mpegts]srt://127.0.0.1:{p}?{PATIENT}")).join("|");
    let args = format!("-re -i {} -map 0 -c copy -f tee {to}", source());
    ok(finish(spawn(FFFMPEG, "error", &args)), "the sender");
    for r in rx {
        ok(finish(r), "a receiver");
    }
    for i in 0..2 {
        assert_eq!(hash(&d.path(&format!("{i}.ts"))), hash(source()));
    }
}

/// The receiver goes away and another one comes: with `-reconnect 1` it gets the rest.
#[test]
fn reconnects() {
    let d = Dir::new("reconnect");
    for (n, sender_calls) in [(1, true), (2, false)] {
        let port = free_port();
        let mode = |listens: bool| if listens { "mode=listener" } else { PATIENT };
        let to = format!("srt://127.0.0.1:{port}?{}", mode(!sender_calls));
        let from = format!("srt://127.0.0.1:{port}?{}", mode(sender_calls));
        let first = spawn(FFFMPEG, "error", &format!("-i {from} -t 2 -c copy {}", d.path("1.ts")));
        let args = format!("-re -stream_loop 5 -i {} -map 0 -c copy -f mpegts -reconnect 1 {to}", source());
        let sender = spawn(FFFMPEG, "warning", &args);
        ok(finish(first), "the first receiver");
        let got = d.path(&format!("second{n}.ts"));
        let second = spawn(FFFMPEG, "error", &format!("-i {from} -map 0 -c copy {got}"));
        let o = ok(finish(sender), "the sender");
        assert!(text(&o).contains("Recovery successful"), "{}", text(&o));
        ok(finish(second), "the second receiver");
        assert!(hash(&got).contains("0,v,"));
    }
}

#[test]
fn refusals_and_secrets() {
    let port = free_port();
    let listener = format!("-i srt://127.0.0.1:{port}?mode=listener&passphrase=THESECRET1 -f null -");
    let mut rx = spawn(FFFMPEG, "error", &listener);
    let to = format!("srt://127.0.0.1:{port}?{PATIENT}&passphrase=THESECRET2&streamid=publish:x:joe:PASSWORD");
    let start = Instant::now();
    // (without an end to a wrong passphrase this would run for ever)
    let args = format!("-re -stream_loop -1 -i {} -c copy -f mpegts -reconnect 1 {to}", source());
    let o = finish(spawn(FFFMPEG, "debug", &args));
    assert!(start.elapsed() < LIMIT);
    let all = text(&o);
    assert!(!o.status.success() && all.contains("wrong passphrase") && all.contains("giving up"), "{all}");
    assert!(!all.contains("THESECRET") && !all.contains("PASSWORD"), "{all}");
    let _ = rx.kill();
    let _ = rx.wait();

    let run = |url: &str| finish(spawn(FFFMPEG, "error", &format!("-i {} -c copy -f mpegts {url}", source())));
    let o = run(&format!("srt://127.0.0.1:{}?connect_timeout=300", free_port()));
    assert!(!o.status.success() && text(&o).contains("could not connect"), "{}", text(&o));
    let o = run("srt://127.0.0.1:9?packetfilter=fec,cols:10");
    assert!(!o.status.success() && text(&o).contains("packet filter"), "{}", text(&o));
}
