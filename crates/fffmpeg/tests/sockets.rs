//! `tcp://` and `unix:` input and output, end to end through the `fffmpeg` binary on the
//! loopback interface. Nothing here needs the internet.
//!
//! The interoperability tests exchange streams with the system `ffmpeg` in both directions
//! and skip (pass) when it is not installed.
#![cfg(all(feature = "network", feature = "pcm", feature = "matroska", feature = "image", feature = "jpeg"))]
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::process::{Child, Command, Output, Stdio};
use std::time::{Duration, Instant};

const FFFMPEG: &str = env!("CARGO_BIN_EXE_fffmpeg");
/// No test waits longer than this for a child process; a hang is a failure, not a stuck CI job.
const LIMIT: Duration = Duration::from_secs(120);

const W: usize = 640;
const H: usize = 360;
/// One RGBA frame: larger than the reader's buffer, so frames arrive through the direct path.
const FRAME: usize = W * H * 4;
const RAW: &[&str] = &["-f", "rawvideo", "-pix_fmt", "rgba", "-s", "640x360", "-r", "30"];

fn have_ffmpeg() -> bool {
    Command::new("ffmpeg").arg("-version").output().map(|o| o.status.success()).unwrap_or(false)
}

struct Dir(PathBuf);
impl Dir {
    fn new(name: &str) -> Dir {
        let p = std::env::temp_dir().join(format!("fffmpeg-sock-test-{}-{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Dir(p)
    }
    fn path(&self, f: &str) -> String {
        self.0.join(f).to_string_lossy().into_owned()
    }
    fn read(&self, f: &str) -> Vec<u8> {
        std::fs::read(self.0.join(f)).unwrap_or_else(|e| panic!("{f}: {e}"))
    }
    fn write(&self, f: &str, data: impl AsRef<[u8]>) {
        std::fs::write(self.0.join(f), data).unwrap();
    }
}
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn pattern(len: usize) -> Vec<u8> {
    let mut x = 0x2545_f491u32;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x >> 8) as u8
        })
        .collect()
}

fn args<'a>(parts: &[&[&'a str]]) -> Vec<&'a str> {
    let mut v = vec!["-hide_banner", "-v", "error", "-nostdin", "-y"];
    for p in parts {
        v.extend_from_slice(p);
    }
    v
}

fn spawn(bin: &str, args: &[&str]) -> Child {
    let _lock = SPAWN.lock().unwrap();
    Command::new(bin)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| panic!("failed to run {bin}: {e}"))
}

/// Wait for a child, killing it when it takes longer than [`LIMIT`].
fn finish(mut child: Child) -> Output {
    let (mut out, mut err) = (child.stdout.take().unwrap(), child.stderr.take().unwrap());
    let t_out = std::thread::spawn(move || {
        let mut v = Vec::new();
        let _ = out.read_to_end(&mut v);
        v
    });
    let t_err = std::thread::spawn(move || {
        let mut v = Vec::new();
        let _ = err.read_to_end(&mut v);
        v
    });
    let start = Instant::now();
    let status = loop {
        if let Some(s) = child.try_wait().unwrap() {
            break s;
        }
        if start.elapsed() > LIMIT {
            let _ = child.kill();
            let _ = child.wait();
            panic!("child did not finish within {LIMIT:?}: {}", String::from_utf8_lossy(&t_err.join().unwrap()));
        }
        std::thread::sleep(Duration::from_millis(5));
    };
    Output { status, stdout: t_out.join().unwrap(), stderr: t_err.join().unwrap() }
}

fn stderr(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn finish_ok(child: Child, what: &str) -> Output {
    let o = finish(child);
    assert!(o.status.success(), "{what} failed:\n{}", stderr(&o));
    o
}

fn run_ok(bin: &str, a: &[&str]) -> Output {
    finish_ok(spawn(bin, a), &format!("{bin} {a:?}"))
}

/// Held while a program is started and while a port is tried out.
static SPAWN: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// A port for a listener that is created later (by another thread or process). Ports come
/// from below the range the system hands out for `bind(port 0)` and outgoing connections,
/// and every call gets a different one: two tests running side by side can never be given
/// the same port, which asking the system for a free one and closing it cannot promise.
fn free_port() -> u16 {
    use std::sync::atomic::{AtomicU32, Ordering};
    static NEXT: AtomicU32 = AtomicU32::new(0);
    // programs that run at the same time have ports of their own, too
    let base = std::process::id() % 120 * 50;
    loop {
        let port = (20_000 + base + NEXT.fetch_add(1, Ordering::Relaxed) % 50) as u16;
        // a program that another test starts at that moment could inherit the socket, and the
        // port would stay taken for as long as it runs
        let _no_spawn = SPAWN.lock().unwrap();
        if TcpListener::bind(("127.0.0.1", port)).is_ok() {
            return port;
        }
    }
}

/// Connect to a process that is about to listen.
fn connect_retry(addr: &str) -> TcpStream {
    let start = Instant::now();
    loop {
        match TcpStream::connect(addr) {
            Ok(s) => return s,
            Err(e) if start.elapsed() > Duration::from_secs(30) => panic!("connect {addr}: {e}"),
            Err(_) => std::thread::sleep(Duration::from_millis(5)),
        }
    }
}

/// Run a program that connects to a listener which another process is still setting up:
/// "connection refused" means "not yet", and the program is started again. When the
/// listener `peer` has failed there is nothing to wait for.
fn run_connecting(peer: &mut Child, bin: &str, a: &[&str]) -> Output {
    let start = Instant::now();
    loop {
        let o = finish(spawn(bin, a));
        let refused = stderr(&o).to_ascii_lowercase().contains("refused")
            || stderr(&o).contains("No such file or directory")
            || stderr(&o).contains("os error 2");
        if o.status.success() || !refused || start.elapsed() > Duration::from_secs(30) {
            assert!(o.status.success(), "{bin} {a:?} failed:\n{}", stderr(&o));
            return o;
        }
        if let Some(status) = peer.try_wait().unwrap().filter(|s| !s.success()) {
            let mut said = String::new();
            let _ = peer.stderr.take().unwrap().read_to_string(&mut said);
            panic!("the listener ended with {status}:\n{said}");
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

fn frames(n: usize) -> Vec<u8> {
    pattern(FRAME * n)
}

#[test]
fn protocols_are_listed() {
    let o = run_ok(FFFMPEG, &["-hide_banner", "-protocols"]);
    let text = String::from_utf8_lossy(&o.stdout).into_owned();
    let (input, output) = text.split_once("Output:").expect("an Output: section");
    for p in ["tcp", "unix"] {
        assert!(input.lines().any(|l| l.trim() == p), "input {p}: {text}");
        assert!(output.lines().any(|l| l.trim() == p), "output {p}: {text}");
    }
}

#[test]
fn rawvideo_input_listening() {
    let d = Dir::new("in-listen");
    let data = frames(4);
    let port = free_port();
    let url = format!("tcp://127.0.0.1:{port}?listen");
    let out = d.path("out.raw");
    let child = spawn(FFFMPEG, &args(&[RAW, &["-i", &url, "-c:v", "rawvideo", "-f", "rawvideo", &out]]));
    let mut s = connect_retry(&format!("127.0.0.1:{port}"));
    s.write_all(&data).unwrap();
    drop(s);
    finish_ok(child, "listening receiver");
    assert!(d.read("out.raw") == data, "the frames must arrive unchanged");
}

#[test]
fn rawvideo_input_connecting_and_a_cut_last_frame() {
    let d = Dir::new("in-connect");
    // Three whole frames and a part of the fourth: the peer went away in mid-frame.
    let data = pattern(FRAME * 3 + FRAME / 2 + 17);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("tcp://127.0.0.1:{}", listener.local_addr().unwrap().port());
    let out = d.path("out.raw");
    let child = spawn(FFFMPEG, &args(&[RAW, &["-i", &url, "-c:v", "rawvideo", "-f", "rawvideo", &out]]));
    let (mut s, _) = listener.accept().unwrap();
    // In odd pieces, with pauses: frame boundaries must not depend on how the data arrives.
    for (i, chunk) in data.chunks(333_333).enumerate() {
        s.write_all(chunk).unwrap();
        if i % 3 == 0 {
            std::thread::sleep(Duration::from_millis(10));
        }
    }
    drop(s);
    // As ffmpeg: the whole frames are written, the partial one is dropped, and that is no failure.
    finish_ok(child, "connecting receiver");
    let got = d.read("out.raw");
    assert_eq!(got.len(), FRAME * 3);
    assert!(got == data[..FRAME * 3]);
}

#[test]
fn rawvideo_output_connecting_and_listening() {
    let d = Dir::new("out");
    let data = frames(3);
    d.write("in.raw", &data);
    let input = d.path("in.raw");

    // connect
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("tcp://127.0.0.1:{}", listener.local_addr().unwrap().port());
    let child = spawn(FFFMPEG, &args(&[RAW, &["-i", &input, "-c:v", "rawvideo", "-f", "rawvideo", &url]]));
    let mut got = Vec::new();
    listener.accept().unwrap().0.read_to_end(&mut got).unwrap();
    finish_ok(child, "connecting sender");
    assert!(got == data);

    // listen, with options in the query and on the command line
    let port = free_port();
    let url = format!("tcp://127.0.0.1:{port}?listen=1&send_buffer_size=1048576");
    let child = spawn(
        FFFMPEG,
        &args(&[RAW, &["-i", &input, "-c:v", "rawvideo", "-f", "rawvideo", "-listen_timeout", "60000", &url]]),
    );
    let mut got = Vec::new();
    connect_retry(&format!("127.0.0.1:{port}")).read_to_end(&mut got).unwrap();
    finish_ok(child, "listening sender");
    assert!(got == data);
}

#[test]
fn ipv6_loopback() {
    let Ok(listener) = TcpListener::bind("[::1]:0") else {
        eprintln!("skipped: no IPv6 loopback on this machine");
        return;
    };
    let d = Dir::new("ipv6");
    let data = frames(2);
    let url = format!("tcp://[::1]:{}", listener.local_addr().unwrap().port());
    let out = d.path("out.raw");
    let child = spawn(FFFMPEG, &args(&[RAW, &["-i", &url, "-c:v", "rawvideo", "-f", "rawvideo", &out]]));
    listener.accept().unwrap().0.write_all(&data).unwrap();
    finish_ok(child, "IPv6 receiver");
    assert!(d.read("out.raw") == data);

    let port = free_port();
    let url = format!("tcp://[::1]:{port}?listen");
    let child = spawn(FFFMPEG, &args(&[RAW, &["-i", &out, "-c:v", "rawvideo", "-f", "rawvideo", &url]]));
    let mut got = Vec::new();
    connect_retry(&format!("[::1]:{port}")).read_to_end(&mut got).unwrap();
    finish_ok(child, "IPv6 sender");
    assert!(got == data);
}

/// What `fffmpeg` writes to a socket is what it writes to a pipe, and what it reads from a
/// socket (finding the format by content) is what it reads from a pipe, container by container.
#[test]
fn every_piped_format_also_works_over_tcp() {
    let d = Dir::new("formats");
    // One second of video and of audio, from files: the same input on every run.
    d.write("v.raw", pattern(160 * 120 * 3 * 25).iter().map(|b| b / 3 + 40).collect::<Vec<u8>>());
    let tone: Vec<u8> = (0..44_100)
        .flat_map(|i| ((8000.0 * (i as f64 * 0.05).sin() + 3000.0 * (i as f64 * 0.31).sin()) as i16).to_le_bytes())
        .collect();
    d.write("a.pcm", tone);
    let (v_path, a_path) = (d.path("v.raw"), d.path("a.pcm"));
    let video = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "160x120", "-r", "25", "-i", v_path.as_str()];
    let audio = ["-f", "s16le", "-ar", "44100", "-ac", "1", "-i", a_path.as_str()];
    // One stream per container: the bytes of a file with two streams depend on how the
    // encoder threads happen to interleave, which is not what is tested here.
    let cases: &[(&str, &[&str], &[&str])] = &[
        ("wav", &audio, &["-c:a", "pcm_s16le", "-f", "wav"]),
        ("w64", &audio, &["-c:a", "pcm_s16le", "-f", "w64"]),
        ("aiff", &audio, &["-c:a", "pcm_s16be", "-f", "aiff"]),
        ("au", &audio, &["-c:a", "pcm_s16be", "-f", "au"]),
        ("caf", &audio, &["-c:a", "pcm_s16le", "-f", "caf"]),
        ("matroska", &video, &["-c:v", "mjpeg", "-f", "matroska"]),
        ("avi", &video, &["-c:v", "mjpeg", "-f", "avi"]),
        ("yuv4mpegpipe", &video, &["-pix_fmt", "yuv420p", "-f", "yuv4mpegpipe"]),
        ("mjpeg", &video, &["-c:v", "mjpeg", "-f", "mjpeg"]),
        ("image2pipe", &video, &["-frames:v", "5", "-c:v", "png", "-f", "image2pipe"]),
        ("mp4", &video, &["-c:v", "mjpeg", "-movflags", "frag_keyframe+empty_moov", "-f", "mp4"]),
        ("flac", &audio, &["-c:a", "flac", "-f", "flac"]),
        ("ogg", &audio, &["-c:a", "flac", "-serial_offset", "5", "-f", "ogg"]),
        ("mp3", &audio, &["-c:a", "mp3", "-f", "mp3"]),
        ("flv", &audio, &["-c:a", "mp3", "-f", "flv"]),
        ("mpegts", &audio, &["-c:a", "mp3", "-f", "mpegts"]),
        ("adts", &audio, &["-c:a", "aac", "-f", "adts"]),
    ];
    let mut tested = 0;
    for (name, source, mux) in cases {
        // The reference: the same job writing to standard output.
        let o = finish(spawn(FFFMPEG, &args(&[source, mux, &["pipe:1"]])));
        if !o.status.success() && stderr(&o).contains("not found: unknown") {
            // A build without this encoder or container.
            eprintln!("{name}: skipped ({})", stderr(&o).trim());
            continue;
        }
        assert!(o.status.success(), "{name}: {}", stderr(&o));
        let piped = o.stdout;
        assert!(piped.len() > 1000, "{name}: {} bytes", piped.len());
        tested += 1;

        // Output over tcp: byte for byte what the pipe got.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("tcp://127.0.0.1:{}", listener.local_addr().unwrap().port());
        let child = spawn(FFFMPEG, &args(&[source, mux, &[&url]]));
        let mut got = Vec::new();
        listener.accept().unwrap().0.read_to_end(&mut got).unwrap();
        finish_ok(child, name);
        assert!(got == piped, "{name}: {} bytes over tcp, {} bytes through the pipe", got.len(), piped.len());

        // Input over tcp, format found by probing: decodes to the same samples / pictures
        // as the same bytes read from a pipe.
        let decode: &[&str] = if source[1] == "rawvideo" {
            &["-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"]
        } else {
            &["-f", "s16le", "pipe:1"]
        };
        let _lock = SPAWN.lock().unwrap();
        let mut pipe_reader = Command::new(FFFMPEG)
            .args(args(&[&["-i", "-"], decode]))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        drop(_lock);
        let mut stdin = pipe_reader.stdin.take().unwrap();
        let bytes = piped.clone();
        let feeder = std::thread::spawn(move || {
            let _ = stdin.write_all(&bytes);
        });
        let from_pipe = finish_ok(pipe_reader, name).stdout;
        feeder.join().unwrap();
        assert!(from_pipe.len() > 40_000, "{name}: {} bytes decoded", from_pipe.len());

        let port = free_port();
        let url = format!("tcp://127.0.0.1:{port}?listen");
        let child = spawn(FFFMPEG, &args(&[&["-i", &url], decode]));
        connect_retry(&format!("127.0.0.1:{port}")).write_all(&piped).unwrap();
        let from_tcp = finish_ok(child, name).stdout;
        assert!(
            from_tcp == from_pipe,
            "{name}: {} bytes decoded from tcp, {} from the pipe",
            from_tcp.len(),
            from_pipe.len()
        );
    }
    assert!(tested >= 8, "only {tested} formats were available");
}

/// `fffmpeg` to `fffmpeg` over a socket, sender connecting to a listening receiver.
#[test]
fn fffmpeg_to_fffmpeg() {
    let d = Dir::new("f2f");
    let port = free_port();
    let listen = format!("tcp://127.0.0.1:{port}?listen");
    let connect = format!("tcp://127.0.0.1:{port}");
    let out = d.path("out.raw");
    let source = ["-f", "lavfi", "-i", "testsrc=size=320x240:rate=25", "-frames:v", "30", "-pix_fmt", "rgba"];
    let raw = ["-f", "rawvideo", "-pix_fmt", "rgba", "-s", "320x240", "-r", "25"];
    let mut receiver = spawn(FFFMPEG, &args(&[&raw, &["-i", &listen, "-c:v", "rawvideo", "-f", "rawvideo", &out]]));
    run_connecting(&mut receiver, FFFMPEG, &args(&[&source, &["-f", "rawvideo", &connect]]));
    finish_ok(receiver, "receiver");
    let reference = d.path("ref.raw");
    run_ok(FFFMPEG, &args(&[&source, &["-f", "rawvideo", &reference]]));
    assert_eq!(d.read("ref.raw").len(), 320 * 240 * 4 * 30);
    assert!(d.read("out.raw") == d.read("ref.raw"));
}

#[test]
fn a_slow_stream_is_probed_without_waiting_for_a_large_buffer() {
    let d = Dir::new("probe");
    // 1.5 s of 8 kHz mono audio in a WAV: 24 KiB, a tenth of a full probe buffer.
    let o = run_ok(
        FFFMPEG,
        &args(&[&["-f", "lavfi", "-i", "sine=frequency=300:sample_rate=8000", "-t", "1.5", "-f", "wav", "pipe:1"]]),
    );
    let wav = o.stdout;
    assert!(wav.len() > 20_000 && wav.len() < 30_000, "{}", wav.len());
    let port = free_port();
    let url = format!("tcp://127.0.0.1:{port}?listen");
    let out = d.path("out.pcm");
    let _lock = SPAWN.lock().unwrap();
    let mut child = Command::new(FFFMPEG)
        .args(["-hide_banner", "-nostdin", "-nostats", "-y", "-i", &url, "-f", "s16le", &out])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    drop(_lock);
    let mut s = connect_retry(&format!("127.0.0.1:{port}"));
    s.write_all(&wav).unwrap();
    // The connection stays open and silent. The receiver has to recognise the format from
    // what it has (a full probe buffer of 256 KiB will not arrive) and announce the input.
    let (tx, rx) = std::sync::mpsc::channel();
    let mut log = std::io::BufReader::new(child.stderr.take().unwrap());
    let reader = std::thread::spawn(move || {
        use std::io::BufRead;
        let mut all = String::new();
        let mut line = String::new();
        while log.read_line(&mut line).unwrap_or(0) > 0 {
            if line.starts_with("Input #0") {
                let _ = tx.send(line.clone());
            }
            all.push_str(&line);
            line.clear();
        }
        all
    });
    let announced = rx.recv_timeout(Duration::from_secs(60));
    // Closing the connection ends the stream; only now may the receiver finish.
    drop(s);
    let status = child.wait().unwrap();
    let log = reader.join().unwrap();
    let announced = announced.unwrap_or_else(|_| panic!("the input was not opened while the stream was open:\n{log}"));
    assert!(announced.contains("wav"), "{announced}");
    assert!(status.success(), "{log}");
    assert_eq!(d.read("out.pcm").len(), wav.len() - wav.windows(4).position(|w| w == b"data").unwrap() - 8);
}

#[test]
fn connection_refused_and_listen_timeout() {
    let d = Dir::new("errors");
    let out = d.path("out.raw");
    let url = format!("tcp://127.0.0.1:{}", free_port());
    let start = Instant::now();
    let o = finish(spawn(FFFMPEG, &args(&[RAW, &["-i", &url, "-f", "rawvideo", &out]])));
    assert!(!o.status.success());
    assert!(stderr(&o).to_ascii_lowercase().contains("refused"), "{}", stderr(&o));
    assert!(start.elapsed() < Duration::from_secs(30));

    // Nobody connects: in the URL (milliseconds) ...
    let url = format!("tcp://127.0.0.1:{}?listen&listen_timeout=400", free_port());
    let start = Instant::now();
    let o = finish(spawn(FFFMPEG, &args(&[RAW, &["-i", &url, "-f", "rawvideo", &out]])));
    assert!(!o.status.success());
    assert!(stderr(&o).contains("listen_timeout"), "{}", stderr(&o));
    assert!(start.elapsed() >= Duration::from_millis(390) && start.elapsed() < Duration::from_secs(30));

    // ... and as options, for an output.
    d.write("in.raw", frames(1));
    let url = format!("tcp://127.0.0.1:{}", free_port());
    let o = finish(spawn(
        FFFMPEG,
        &args(&[RAW, &["-i", &d.path("in.raw"), "-f", "rawvideo", "-listen", "1", "-listen_timeout", "400", &url]]),
    ));
    assert!(!o.status.success());
    assert!(stderr(&o).contains("listen_timeout"), "{}", stderr(&o));
}

#[test]
fn rw_timeout_ends_a_stalled_stream() {
    let d = Dir::new("stall");
    let data = pattern(FRAME * 2 + FRAME / 2);
    // -rw_timeout, -timeout and ?timeout= all set the read timeout (microseconds).
    for (pre, query) in
        [(&["-rw_timeout", "500000"][..], ""), (&["-timeout", "500000"][..], ""), (&[][..], "?timeout=500000")]
    {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("tcp://127.0.0.1:{}{query}", listener.local_addr().unwrap().port());
        let out = d.path("out.raw");
        let child = spawn(FFFMPEG, &args(&[RAW, pre, &["-i", &url, "-c:v", "rawvideo", "-f", "rawvideo", &out]]));
        let (mut s, _) = listener.accept().unwrap();
        s.write_all(&data).unwrap();
        // The peer stays connected and sends nothing more.
        let start = Instant::now();
        let o = finish(child);
        let took = start.elapsed();
        drop(s);
        assert!(!o.status.success(), "{pre:?}{query}: a stalled input must fail");
        assert!(stderr(&o).contains("timed out"), "{pre:?}{query}: {}", stderr(&o));
        assert!(took >= Duration::from_millis(450) && took < Duration::from_secs(60), "{pre:?}{query}: {took:?}");
        // What arrived before the stall was written.
        assert!(d.read("out.raw") == data[..FRAME * 2], "{pre:?}{query}");
    }
}

// ---------------------------------------------------------------------------------------------
// Interoperability with ffmpeg
// ---------------------------------------------------------------------------------------------

const TESTSRC: &[&str] = &["-f", "lavfi", "-i", "testsrc=size=320x240:rate=25", "-frames:v", "25", "-pix_fmt", "rgba"];
const RAW_QVGA: &[&str] = &["-f", "rawvideo", "-pix_fmt", "rgba", "-s", "320x240", "-r", "25"];

#[test]
fn ffmpeg_sends_and_fffmpeg_receives() {
    if !have_ffmpeg() {
        return;
    }
    let d = Dir::new("ff-send");
    let reference = d.path("ref.raw");
    run_ok("ffmpeg", &args(&[TESTSRC, &["-f", "rawvideo", &reference]]));
    let reference = d.read("ref.raw");
    assert_eq!(reference.len(), 320 * 240 * 4 * 25);

    // We listen, ffmpeg connects.
    let port = free_port();
    let listen = format!("tcp://127.0.0.1:{port}?listen");
    let connect = format!("tcp://127.0.0.1:{port}");
    let out = d.path("a.raw");
    let mut receiver = spawn(FFFMPEG, &args(&[RAW_QVGA, &["-i", &listen, "-c:v", "rawvideo", "-f", "rawvideo", &out]]));
    run_connecting(&mut receiver, "ffmpeg", &args(&[TESTSRC, &["-f", "rawvideo", &connect]]));
    finish_ok(receiver, "fffmpeg listening");
    assert!(d.read("a.raw") == reference, "ffmpeg -> fffmpeg (we listen)");

    // ffmpeg listens, we connect.
    let port = free_port();
    let listen = format!("tcp://127.0.0.1:{port}?listen");
    let connect = format!("tcp://127.0.0.1:{port}");
    let out = d.path("b.raw");
    let mut sender = spawn("ffmpeg", &args(&[TESTSRC, &["-f", "rawvideo", &listen]]));
    run_connecting(
        &mut sender,
        FFFMPEG,
        &args(&[RAW_QVGA, &["-i", &connect, "-c:v", "rawvideo", "-f", "rawvideo", &out]]),
    );
    finish_ok(sender, "ffmpeg listening");
    assert!(d.read("b.raw") == reference, "ffmpeg -> fffmpeg (ffmpeg listens)");

    // A container, recognised by its content: WAV from ffmpeg.
    let wav_args: &[&str] =
        &["-f", "lavfi", "-i", "sine=frequency=500:sample_rate=48000", "-t", "1", "-c:a", "pcm_s16le"];
    run_ok("ffmpeg", &args(&[wav_args, &["-f", "s16le", &d.path("ref.pcm")]]));
    let port = free_port();
    let listen = format!("tcp://127.0.0.1:{port}?listen");
    let connect = format!("tcp://127.0.0.1:{port}");
    let mut receiver = spawn(FFFMPEG, &args(&[&["-i", &listen, "-f", "s16le", &d.path("c.pcm")]]));
    run_connecting(&mut receiver, "ffmpeg", &args(&[wav_args, &["-f", "wav", &connect]]));
    finish_ok(receiver, "fffmpeg listening for wav");
    assert_eq!(d.read("ref.pcm").len(), 96_000);
    assert!(d.read("c.pcm") == d.read("ref.pcm"), "wav from ffmpeg");
}

#[test]
fn fffmpeg_sends_and_ffmpeg_receives() {
    if !have_ffmpeg() {
        return;
    }
    let d = Dir::new("ff-recv");
    let source = d.path("src.raw");
    run_ok("ffmpeg", &args(&[TESTSRC, &["-f", "rawvideo", &source]]));
    let reference = d.read("src.raw");

    // ffmpeg listens, we connect.
    let port = free_port();
    let listen = format!("tcp://127.0.0.1:{port}?listen");
    let connect = format!("tcp://127.0.0.1:{port}");
    let out = d.path("a.raw");
    let mut receiver =
        spawn("ffmpeg", &args(&[RAW_QVGA, &["-i", &listen, "-c:v", "rawvideo", "-f", "rawvideo", &out]]));
    run_connecting(
        &mut receiver,
        FFFMPEG,
        &args(&[RAW_QVGA, &["-i", &source, "-c:v", "rawvideo", "-f", "rawvideo", &connect]]),
    );
    finish_ok(receiver, "ffmpeg listening");
    assert!(d.read("a.raw") == reference, "fffmpeg -> ffmpeg (ffmpeg listens)");

    // We listen, ffmpeg connects.
    let port = free_port();
    let listen = format!("tcp://127.0.0.1:{port}?listen");
    let connect = format!("tcp://127.0.0.1:{port}");
    let out = d.path("b.raw");
    let mut sender =
        spawn(FFFMPEG, &args(&[RAW_QVGA, &["-i", &source, "-c:v", "rawvideo", "-f", "rawvideo", &listen]]));
    run_connecting(
        &mut sender,
        "ffmpeg",
        &args(&[RAW_QVGA, &["-i", &connect, "-c:v", "rawvideo", "-f", "rawvideo", &out]]),
    );
    finish_ok(sender, "fffmpeg listening");
    assert!(d.read("b.raw") == reference, "fffmpeg -> ffmpeg (we listen)");

    // A container written by us, read by ffmpeg from the socket as from a pipe.
    let mkv_args: &[&str] = &["-c:v", "mjpeg", "-f", "matroska"];
    let piped = run_ok(FFFMPEG, &args(&[RAW_QVGA, &["-i", &source], mkv_args, &["pipe:1"]])).stdout;
    d.write("piped.mkv", &piped);
    run_ok("ffmpeg", &args(&[&["-i", &d.path("piped.mkv"), "-c", "copy", "-f", "framemd5", &d.path("ref.md5")]]));
    let port = free_port();
    let listen = format!("tcp://127.0.0.1:{port}?listen");
    let connect = format!("tcp://127.0.0.1:{port}");
    let mut receiver = spawn("ffmpeg", &args(&[&["-i", &listen, "-c", "copy", "-f", "framemd5", &d.path("c.md5")]]));
    run_connecting(&mut receiver, FFFMPEG, &args(&[RAW_QVGA, &["-i", &source], mkv_args, &[&connect]]));
    finish_ok(receiver, "ffmpeg listening for matroska");
    let packets = String::from_utf8(d.read("ref.md5")).unwrap();
    assert_eq!(packets.lines().filter(|l| !l.starts_with('#')).count(), 25, "{packets}");
    assert_eq!(String::from_utf8(d.read("c.md5")).unwrap(), packets, "matroska to ffmpeg");
}

// ---------------------------------------------------------------------------------------------
// Unix domain sockets
// ---------------------------------------------------------------------------------------------

#[cfg(unix)]
mod unix {
    use super::*;
    use std::os::unix::net::{UnixListener, UnixStream};

    /// Socket paths are limited to about 100 bytes: keep them out of the long temp directory.
    fn sock(name: &str) -> String {
        let p = format!("/tmp/fffsock-{}-{name}.sock", std::process::id());
        let _ = std::fs::remove_file(&p);
        p
    }

    fn connect_retry(path: &str) -> UnixStream {
        let start = Instant::now();
        loop {
            match UnixStream::connect(path) {
                Ok(s) => return s,
                Err(e) if start.elapsed() > Duration::from_secs(30) => panic!("connect {path}: {e}"),
                Err(_) => std::thread::sleep(Duration::from_millis(5)),
            }
        }
    }

    #[test]
    fn rawvideo_over_a_unix_socket() {
        let d = Dir::new("unix");
        let data = pattern(FRAME * 3 + 1000);
        let whole = &data[..FRAME * 3];

        // Input, listening (-listen 1); the socket file is gone afterwards.
        let path = sock("in-listen");
        let url = format!("unix://{path}");
        let out = d.path("a.raw");
        let child =
            spawn(FFFMPEG, &args(&[RAW, &["-listen", "1", "-i", &url, "-c:v", "rawvideo", "-f", "rawvideo", &out]]));
        connect_retry(&path).write_all(&data).unwrap();
        finish_ok(child, "unix listening receiver");
        assert!(d.read("a.raw") == whole);
        assert!(!std::path::Path::new(&path).exists());

        // Input, connecting.
        let path = sock("in-connect");
        let listener = UnixListener::bind(&path).unwrap();
        let url = format!("unix:{path}");
        let out = d.path("b.raw");
        let child = spawn(FFFMPEG, &args(&[RAW, &["-i", &url, "-c:v", "rawvideo", "-f", "rawvideo", &out]]));
        listener.accept().unwrap().0.write_all(&data).unwrap();
        finish_ok(child, "unix connecting receiver");
        assert!(d.read("b.raw") == whole);

        // Output, connecting to the same listener.
        let source = d.path("a.raw");
        let child = spawn(FFFMPEG, &args(&[RAW, &["-i", &source, "-c:v", "rawvideo", "-f", "rawvideo", &url]]));
        let mut got = Vec::new();
        listener.accept().unwrap().0.read_to_end(&mut got).unwrap();
        finish_ok(child, "unix connecting sender");
        assert!(got == whole);
        std::fs::remove_file(&path).unwrap();

        // Output, listening.
        let path = sock("out-listen");
        let url = format!("unix:{path}");
        let child =
            spawn(FFFMPEG, &args(&[RAW, &["-i", &source, "-c:v", "rawvideo", "-f", "rawvideo", "-listen", "1", &url]]));
        let mut got = Vec::new();
        connect_retry(&path).read_to_end(&mut got).unwrap();
        finish_ok(child, "unix listening sender");
        assert!(got == whole);
    }

    #[test]
    fn unix_socket_errors() {
        let d = Dir::new("unix-errors");
        let out = d.path("out.raw");
        // No such socket.
        let url = format!("unix:{}", sock("missing"));
        let o = finish(spawn(FFFMPEG, &args(&[RAW, &["-i", &url, "-f", "rawvideo", &out]])));
        assert!(!o.status.success());
        assert!(stderr(&o).contains("connection failed"), "{}", stderr(&o));
        // Nobody connects (-timeout is in milliseconds for unix sockets, as in ffmpeg).
        let start = Instant::now();
        let o = finish(spawn(
            FFFMPEG,
            &args(&[RAW, &["-listen", "1", "-timeout", "400", "-i", &url, "-f", "rawvideo", &out]]),
        ));
        assert!(!o.status.success());
        assert!(stderr(&o).contains("no connection arrived"), "{}", stderr(&o));
        assert!(start.elapsed() >= Duration::from_millis(390) && start.elapsed() < Duration::from_secs(30));
    }

    #[test]
    fn unix_socket_interop_with_ffmpeg() {
        if !have_ffmpeg() {
            return;
        }
        let d = Dir::new("unix-ff");
        let source = d.path("src.raw");
        run_ok("ffmpeg", &args(&[TESTSRC, &["-f", "rawvideo", &source]]));
        let reference = d.read("src.raw");

        // ffmpeg sends, we listen.
        let path = sock("ff-a");
        let url = format!("unix:{path}");
        let out = d.path("a.raw");
        let mut receiver = spawn(
            FFFMPEG,
            &args(&[RAW_QVGA, &["-listen", "1", "-i", &url, "-c:v", "rawvideo", "-f", "rawvideo", &out]]),
        );
        run_connecting(&mut receiver, "ffmpeg", &args(&[TESTSRC, &["-f", "rawvideo", &url]]));
        finish_ok(receiver, "fffmpeg listening on a unix socket");
        assert!(d.read("a.raw") == reference, "ffmpeg -> fffmpeg");

        // We send, ffmpeg listens.
        let path = sock("ff-b");
        let url = format!("unix:{path}");
        let out = d.path("b.raw");
        let mut receiver = spawn(
            "ffmpeg",
            &args(&[RAW_QVGA, &["-listen", "1", "-i", &url, "-c:v", "rawvideo", "-f", "rawvideo", &out]]),
        );
        run_connecting(
            &mut receiver,
            FFFMPEG,
            &args(&[RAW_QVGA, &["-i", &source, "-c:v", "rawvideo", "-f", "rawvideo", &url]]),
        );
        finish_ok(receiver, "ffmpeg listening on a unix socket");
        assert!(d.read("b.raw") == reference, "fffmpeg -> ffmpeg");
    }
}

#[cfg(not(unix))]
#[test]
fn unix_sockets_are_not_supported_here() {
    let o = finish(spawn(FFFMPEG, &args(&[RAW, &["-i", "unix:/tmp/x.sock", "-f", "null", "-"]])));
    assert!(!o.status.success());
    assert!(stderr(&o).contains("unix sockets are not supported on this platform"), "{}", stderr(&o));
}
