//! `rtmp://` and `rtmps://` end to end through the `fffmpeg` binary on the loopback
//! interface: publishing, listening, serving, playing. Nothing here needs the internet.
//!
//! The interoperability tests exchange streams with the system `ffmpeg` in both directions
//! and skip (pass) when it is not installed.
#![cfg(all(feature = "network", feature = "native", feature = "bridges"))]
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::{Child, Command, Output, Stdio};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

const FFFMPEG: &str = env!("CARGO_BIN_EXE_fffmpeg");
/// No test waits longer than this for a child process.
const LIMIT: Duration = Duration::from_secs(120);

fn have_ffmpeg() -> bool {
    static HAVE: OnceLock<bool> = OnceLock::new();
    *HAVE.get_or_init(|| Command::new("ffmpeg").arg("-version").output().map(|o| o.status.success()).unwrap_or(false))
}

struct Dir(PathBuf);
impl Dir {
    fn new(name: &str) -> Dir {
        let p = std::env::temp_dir().join(format!("fffmpeg-rtmp-test-{}-{}", name, std::process::id()));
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
static SPAWN: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// See `sockets.rs`: ports below the range the system hands out, each used once. The range
/// is another one than there, the two run at the same time.
fn free_port() -> u16 {
    use std::sync::atomic::{AtomicU32, Ordering};
    static NEXT: AtomicU32 = AtomicU32::new(0);
    // programs that run at the same time have ports of their own, too
    let base = std::process::id() % 200 * 50;
    loop {
        let port = (10_000 + base + NEXT.fetch_add(1, Ordering::Relaxed) % 50) as u16;
        // a program that another test starts at that moment could inherit the socket, and the
        // port would stay taken for as long as it runs
        let _no_spawn = SPAWN.lock().unwrap();
        if TcpListener::bind(("127.0.0.1", port)).is_ok() {
            return port;
        }
    }
}

fn spawn(bin: &str, args: &str) -> Child {
    let _lock = SPAWN.lock().unwrap();
    Command::new(bin)
        .args(["-hide_banner", "-v", "error", "-nostdin", "-y"])
        .args(args.split_whitespace())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap_or_else(|e| panic!("failed to run {bin}: {e}"))
}

fn finish(mut child: Child) -> Output {
    let (mut out, mut err) = (child.stdout.take().unwrap(), child.stderr.take().unwrap());
    let read = |r: &mut dyn Read| {
        let mut v = Vec::new();
        let _ = r.read_to_end(&mut v);
        v
    };
    let t_out = std::thread::spawn(move || read(&mut out));
    let t_err = std::thread::spawn(move || read(&mut err));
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

fn text(o: &Output) -> String {
    String::from_utf8_lossy(&o.stderr).into_owned()
}

fn ok(o: Output, what: &str) -> Output {
    assert!(o.status.success(), "{what} failed ({}):\n{}", o.status, text(&o));
    o
}

fn run_ok(bin: &str, args: &str) -> Output {
    ok(finish(spawn(bin, args)), &format!("{bin} {args}"))
}

/// Run the end that connects, again as long as the other one is not listening yet. (Trying
/// out the port with a connection would use up the one connection the listener takes.)
fn connect(bin: &str, args: &str) -> Output {
    let start = Instant::now();
    loop {
        let o = finish(spawn(bin, args));
        // "Connection refused", on Windows "... actively refused it"
        let early = !o.status.success() && text(&o).contains("refused") && !text(&o).contains("server refused");
        if !early || start.elapsed() > Duration::from_secs(30) {
            return o;
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Two and a half seconds of H.264 and AAC in MP4, made once.
fn source() -> &'static str {
    static SRC: OnceLock<String> = OnceLock::new();
    SRC.get_or_init(|| {
        let p = std::env::temp_dir().join(format!("fffmpeg-rtmp-src-{}.mp4", std::process::id()));
        let p = p.to_string_lossy().into_owned();
        run_ok(
            FFFMPEG,
            &format!(
                "-f lavfi -i testsrc2=s=320x240:r=25:d=2.5 -f lavfi -i sine=f=440:r=44100:d=2.5 \
                 -c:v libx264 -b:v 400k -g 25 -c:a aac -b:a 96k {p}"
            ),
        );
        p
    })
}

/// The packets of a file per stream: (dts relative to the first one in ms, size, checksum).
fn packets(file: &str) -> [Vec<(f64, u64, String)>; 2] {
    let o = run_ok(FFFMPEG, &format!("-i {file} -map 0:v -map 0:a -c copy -f framemd5 -"));
    let out = String::from_utf8(o.stdout).unwrap();
    let mut tb = [1.0f64; 2];
    let mut p: [Vec<(f64, u64, String)>; 2] = [Vec::new(), Vec::new()];
    for l in out.lines() {
        if let Some(t) = l.strip_prefix("#tb ") {
            let (i, t) = t.split_once(": ").unwrap();
            let (n, d) = t.split_once('/').unwrap();
            tb[i.parse::<usize>().unwrap()] = n.parse::<f64>().unwrap() / d.parse::<f64>().unwrap();
        } else if !l.starts_with('#') {
            let f: Vec<&str> = l.split(',').map(str::trim).collect();
            let i: usize = f[0].parse().unwrap();
            p[i].push((f[1].parse::<f64>().unwrap() * tb[i] * 1e3, f[4].parse().unwrap(), f[5].to_string()));
        }
    }
    for s in &mut p {
        let first = s.first().map_or(0.0, |x| x.0);
        s.iter_mut().for_each(|x| x.0 -= first);
    }
    p
}

/// The received file has the packets of the source: all of them, unchanged, on time.
fn same_packets(got: &str, src: &str) {
    let (a, b) = (packets(got), packets(src));
    for (i, (a, b)) in a.iter().zip(&b).enumerate() {
        assert!(b.len() > 50, "stream {i}: {} packets in the source", b.len());
        assert_eq!(a.len(), b.len(), "stream {i}: number of packets");
        for (n, (x, y)) in a.iter().zip(b).enumerate() {
            assert_eq!((x.1, &x.2), (y.1, &y.2), "stream {i}, packet {n}");
            assert!((x.0 - y.0).abs() <= 1.01, "stream {i}, packet {n}: at {} instead of {} ms", x.0, y.0);
        }
    }
}

/// `sender` publishes to `receiver`, which listens.
fn publish(name: &str, sender: &str, receiver: &str) {
    let d = Dir::new(name);
    let url = format!("rtmp://127.0.0.1:{}/live/key", free_port());
    let got = d.path("got.flv");
    let rx = spawn(receiver, &format!("-listen 1 -i {url} -c copy {got}"));
    let tx = connect(sender, &format!("-i {} -c copy -f flv {url}", source()));
    let rx = finish(rx);
    ok(tx, "publisher");
    ok(rx, "receiver");
    same_packets(&got, source());
}

/// `server` plays to `player`, which connects.
fn play(name: &str, server: &str, player: &str) {
    let d = Dir::new(name);
    let url = format!("rtmp://127.0.0.1:{}/live/key", free_port());
    let got = d.path("got.flv");
    let tx = spawn(server, &format!("-i {} -c copy -listen 1 -f flv {url}", source()));
    let rx = connect(player, &format!("-i {url} -c copy {got}"));
    let tx = finish(tx);
    ok(rx, "player");
    ok(tx, "server");
    same_packets(&got, source());
}

#[test]
fn publish_to_ourselves() {
    publish("self", FFFMPEG, FFFMPEG);
}

#[test]
fn play_from_ourselves() {
    play("self-play", FFFMPEG, FFFMPEG);
}

#[test]
fn publish_to_ffmpeg() {
    if have_ffmpeg() {
        publish("to-ffmpeg", FFFMPEG, "ffmpeg");
    }
}

#[test]
fn ffmpeg_publishes() {
    if have_ffmpeg() {
        publish("from-ffmpeg", "ffmpeg", FFFMPEG);
    }
}

#[test]
fn ffmpeg_plays() {
    if have_ffmpeg() {
        play("ffmpeg-plays", FFFMPEG, "ffmpeg");
    }
}

/// The command line people use for YouTube, against a local listener.
#[test]
fn live_encode() {
    let d = Dir::new("encode");
    let url = format!("rtmp://127.0.0.1:{}/live2/dummy-key", free_port());
    let got = d.path("got.flv");
    let listener = if have_ffmpeg() { "ffmpeg" } else { FFFMPEG };
    let rx = spawn(listener, &format!("-listen 1 -i {url} -c copy {got}"));
    let start = Instant::now();
    let tx = connect(
        FFFMPEG,
        &format!(
            "-re -i {} -c:v libx264 -preset veryfast -b:v 500k -maxrate 500k -bufsize 1000k -g 50 \
             -c:a aac -b:a 128k -ar 44100 -f flv {url}",
            source()
        ),
    );
    let took = start.elapsed();
    let rx = finish(rx);
    ok(tx, "publisher");
    ok(rx, "receiver");
    // 2.5 seconds, of which the first half second may go out at once
    assert!(took > Duration::from_millis(1700), "-re was not kept: {took:?}");
    let p = packets(&got);
    assert!(p[0].len().abs_diff(62) <= 1, "{} video packets", p[0].len());
    assert!(p[1].len().abs_diff(108) <= 3, "{} audio packets", p[1].len());
    run_ok(FFFMPEG, &format!("-i {got} -f null -"));
}

/// Timestamps that pass 2^24 ms on the way: the extended timestamp field.
#[test]
fn long_running_clock() {
    let d = Dir::new("clock");
    for (i, receiver) in [FFFMPEG, "ffmpeg"].into_iter().enumerate() {
        if i == 1 && !have_ffmpeg() {
            continue;
        }
        let url = format!("rtmp://127.0.0.1:{}/live/key", free_port());
        let got = d.path(&format!("got{i}.flv"));
        let rx = spawn(receiver, &format!("-listen 1 -i {url} -c copy {got}"));
        let tx = connect(FFFMPEG, &format!("-itsoffset 16776 -i {} -c copy -f flv {url}", source()));
        let rx = finish(rx);
        ok(tx, "publisher");
        ok(rx, "receiver");
        same_packets(&got, source());
    }
}

/// The files of a new self-signed certificate for `localhost`, and of its key.
fn certificate(d: &Dir) -> (String, String) {
    let cert = rcgen::generate_simple_self_signed(vec!["localhost".to_string()]).unwrap();
    let (cert_file, key_file) = (d.path("cert.pem"), d.path("key.pem"));
    std::fs::write(&cert_file, cert.cert.pem()).unwrap();
    std::fs::write(&key_file, cert.signing_key.serialize_pem()).unwrap();
    (cert_file, key_file)
}

#[test]
fn tls_with_and_without_verification() {
    let d = Dir::new("tls");
    let (cert_file, key_file) = certificate(&d);
    let got = d.path("got.flv");
    for (options, works) in
        [("-tls_verify 0".to_string(), true), (format!("-ca_file {cert_file}"), true), (String::new(), false)]
    {
        let url = format!("rtmps://localhost:{}/live/key", free_port());
        let rx =
            spawn(FFFMPEG, &format!("-listen 1 -cert_file {cert_file} -key_file {key_file} -i {url} -c copy {got}"));
        let tx = connect(FFFMPEG, &format!("-i {} -c copy {options} -f flv {url}", source()));
        let rx = finish(rx);
        if works {
            ok(tx, "publisher");
            ok(rx, "receiver");
            same_packets(&got, source());
        } else {
            assert!(!tx.status.success() && !rx.status.success());
            assert!(text(&tx).contains("certificate"), "{}", text(&tx));
        }
    }
}

#[test]
fn failures_are_reported() {
    let src = source();
    // nobody there
    let o = finish(spawn(FFFMPEG, &format!("-i {src} -c copy -f flv rtmp://127.0.0.1:{}/live/key", free_port())));
    assert!(!o.status.success() && text(&o).contains("refused"), "{}", text(&o));
    // something that is not an RTMP server
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = l.local_addr().unwrap().port();
    let t = std::thread::spawn(move || {
        let (mut s, _) = l.accept().unwrap();
        let mut b = [0u8; 1537];
        s.read_exact(&mut b).unwrap();
        s.write_all(b"HTTP/1.1 400 Bad Request\r\n\r\n").unwrap();
    });
    let o = finish(spawn(FFFMPEG, &format!("-i {src} -c copy -f flv rtmp://127.0.0.1:{port}/live/key")));
    t.join().unwrap();
    assert!(!o.status.success() && text(&o).contains("HTTP"), "{}", text(&o));
    // both ends want to send
    let url = format!("rtmp://127.0.0.1:{}/live/key", free_port());
    let server = spawn(FFFMPEG, &format!("-i {src} -c copy -listen 1 -f flv {url}"));
    let o = connect(FFFMPEG, &format!("-i {src} -c copy -f flv {url}"));
    assert!(!o.status.success() && text(&o).contains("NetStream.Publish.BadName"), "{}", text(&o));
    assert!(!finish(server).status.success());
    // nobody comes
    let o = finish(spawn(FFFMPEG, &format!("-timeout 1 -i rtmp://127.0.0.1:{}/a/b -f null -", free_port())));
    assert!(!o.status.success() && text(&o).contains("nobody connected"), "{}", text(&o));
}

/// The receiver goes away in the middle: an error, soon, and not a hang.
#[test]
fn receiver_goes_away() {
    let url = format!("rtmp://127.0.0.1:{}/live/key", free_port());
    let mut rx = spawn(FFFMPEG, &format!("-listen 1 -i {url} -t 0.5 -c copy -f null -"));
    let start = Instant::now();
    let o = connect(FFFMPEG, &format!("-re -stream_loop -1 -i {} -c copy -f flv {url}", source()));
    assert!(!o.status.success());
    assert!(text(&o).contains("closed the connection") || text(&o).contains("timed out"), "{}", text(&o));
    assert!(start.elapsed() < Duration::from_secs(60));
    let _ = rx.wait();
}

/// `q` on standard input ends a live job in good order.
#[test]
fn stopped_with_q() {
    let d = Dir::new("q");
    let url = format!("rtmp://127.0.0.1:{}/live/key", free_port());
    let got = d.path("got.mp4");
    let rx = spawn(FFFMPEG, &format!("-listen 1 -i {url} -c copy {got}"));
    let start = Instant::now();
    let o = loop {
        let _lock = SPAWN.lock().unwrap();
        let mut tx = Command::new(FFFMPEG)
            .args(["-v", "error", "-re", "-stream_loop", "-1", "-i", source(), "-c", "copy", "-f", "flv", &url])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        drop(_lock);
        std::thread::sleep(Duration::from_millis(1500));
        let _ = tx.stdin.take().unwrap().write_all(b"q");
        let o = finish(tx);
        if o.status.success() || start.elapsed() > Duration::from_secs(30) {
            break o;
        }
    };
    ok(o, "publisher");
    ok(finish(rx), "receiver");
    let p = packets(&got);
    assert!(p[0].len() > 10 && p[1].len() > 10, "{} and {} packets", p[0].len(), p[1].len());
}

/// Service managers and `docker stop` send SIGTERM: the stream ends in good order.
#[cfg(unix)]
#[test]
fn stopped_with_sigterm() {
    let d = Dir::new("term");
    let url = format!("rtmp://127.0.0.1:{}/live/key", free_port());
    let got = d.path("got.mp4");
    let rx = spawn(FFFMPEG, &format!("-listen 1 -i {url} -c copy {got}"));
    let start = Instant::now();
    let o = loop {
        let mut tx = spawn(FFFMPEG, &format!("-re -stream_loop -1 -i {} -c copy -f flv {url}", source()));
        std::thread::sleep(Duration::from_millis(1500));
        if tx.try_wait().unwrap().is_none() {
            assert!(Command::new("kill").args(["-TERM", &tx.id().to_string()]).status().unwrap().success());
        }
        let o = finish(tx);
        // (the listener may not have been there yet)
        if o.status.success() || start.elapsed() > Duration::from_secs(30) {
            break o;
        }
    };
    ok(o, "publisher");
    ok(finish(rx), "receiver");
    assert!(packets(&got)[0].len() > 10);
}

/// Whatever is printed, at any level and in the report, has neither key nor password in it.
#[test]
fn secrets_are_not_printed() {
    let d = Dir::new("secrets");
    let src = source();
    let run = |args: &str, probe: bool| {
        let bin = if probe { env!("CARGO_BIN_EXE_fffprobe") } else { FFFMPEG };
        let report = d.path("report.log");
        let _lock = SPAWN.lock().unwrap();
        let c = Command::new(bin)
            .args(["-v", "debug"])
            .args(args.split_whitespace())
            // (a colon separates the settings there)
            .env("FFREPORT", format!("file={}:level=56", report.replace('\\', "\\\\").replace(':', "\\:")))
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        drop(_lock);
        let o = finish(c);
        let all = text(&o) + &String::from_utf8_lossy(&o.stdout) + &std::fs::read_to_string(&report).unwrap();
        for secret in ["SECRETKEY", "PASSWORD", "TOKEN"] {
            assert!(!all.contains(secret), "{args}: {all}");
        }
        (o, all)
    };
    let to = |port: u16| format!("rtmp://joe:PASSWORD@127.0.0.1:{port}/live/SECRETKEY?t=TOKEN");
    // nobody there: as an output, twice behind tee, as an input, and for fffprobe
    let nobody = to(free_port());
    for (args, probe) in [
        (format!("-i {src} -c copy -f flv {nobody}"), false),
        (format!("-i {src} -c copy -f tee [f=flv:onfail=ignore]{nobody}|[f=flv]{nobody}"), false),
        (format!("-i {src} -c copy -f flv -reconnect 1 -reconnect_max_retries 1 {nobody}"), false),
        (format!("-i {nobody} -f null -"), false),
        (nobody.clone(), true),
        (format!("-i {src} -c copy -f nosuchformat {nobody}"), false),
        (format!("-i {src} -c copy {nobody}"), false),
    ] {
        let (o, all) = run(&args, probe);
        assert!(!o.status.success(), "{args}");
        assert!(all.contains("***"), "{args}: {all}");
    }
    // runs that work; ffmpeg as the server repeats the key in its answer
    for server in [FFFMPEG, "ffmpeg"] {
        if server == "ffmpeg" && !have_ffmpeg() {
            continue;
        }
        let url = to(free_port());
        let rx = spawn(server, &format!("-listen 1 -i {url} -c copy -f null -"));
        let start = Instant::now();
        while !run(&format!("-y -i {src} -c copy -f flv {url}"), false).0.status.success() {
            assert!(start.elapsed() < Duration::from_secs(30));
            std::thread::sleep(Duration::from_millis(50));
        }
        ok(finish(rx), "the receiver");
    }
}

/// Seconds of the first packet and whether it is a key frame, and seconds of the last one.
fn video_span(file: &str) -> (f64, bool, f64) {
    let args = "-v error -select_streams v -show_entries packet=dts_time,flags -of csv=p=0";
    let o = Command::new(env!("CARGO_BIN_EXE_fffprobe")).args(args.split(' ')).arg(file).output().unwrap();
    let out = String::from_utf8(o.stdout).unwrap();
    let time = |l: &str| l.split(',').next().unwrap().parse::<f64>().unwrap();
    let (first, last) = (out.lines().next().expect("packets"), out.lines().last().unwrap());
    (time(first), first.contains('K'), time(last))
}

/// The receiver goes away and another one takes its place: the stream goes on there, with
/// new headers. `lossless`: the sender waits instead of dropping.
/// `server`: the scheme, and the options the receiver needs for it.
fn another_receiver(name: &str, server: (&str, &str), output: &str, lossless: bool) {
    let (scheme, listen) = server;
    let d = Dir::new(name);
    let port = free_port();
    let url = format!("{scheme}://localhost:{port}/live/key");
    let (one, two) = (d.path("1.flv"), d.path("2.flv"));
    let rx = spawn(FFFMPEG, &format!("-listen 1 {listen} -i {url} -t 2 -c copy {one}"));
    let tx = spawn(FFFMPEG, &format!("-re -stream_loop 4 -i {} -c copy {}", source(), output.replace("URL", &url)));
    ok(finish(rx), "the first receiver");
    std::thread::sleep(Duration::from_millis(1200));
    let rx = spawn(FFFMPEG, &format!("-listen 1 {listen} -i {url} -c copy -copyts {two}"));
    ok(finish(tx), "the sender");
    ok(finish(rx), "the second receiver");
    let (_, key, _) = video_span(&one);
    assert!(key);
    let (from, key, to) = video_span(&two);
    assert!(key || lossless, "starts with a key frame");
    assert!(to > 12.0, "until the end: {to}");
    if lossless {
        assert!(from < 4.0, "goes on where it broke off: {from}");
    } else {
        assert!((2.5..11.0).contains(&from), "goes on in the present: {from}");
    }
}

#[test]
fn reconnects() {
    another_receiver("reconnect", ("rtmp", ""), "-f flv -reconnect 1 -reconnect_delay_max 1 URL", false);
}

/// The certificate is verified for every connection.
#[test]
fn reconnects_over_tls() {
    let d = Dir::new("tlscert");
    let (cert, key) = certificate(&d);
    let listen = format!("-cert_file {cert} -key_file {key}");
    let output = format!("-f flv -ca_file {cert} -reconnect 1 -reconnect_delay_max 1 URL");
    another_receiver("tlsreconnect", ("rtmps", &listen), &output, false);
}

/// A server that shakes hands, reads the first command and then answers with `answer` or, without one, hangs up.
/// Returns how the sender with `-reconnect 1` ended, and the number of connections it made.
fn turned_down(answer: Option<&'static str>) -> (Output, u32) {
    use fffmpeg_net::rtmp::{amf, amf::Amf, chunk::ChunkWriter};
    let l = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = l.local_addr().unwrap().port();
    let url = format!("rtmp://127.0.0.1:{port}/live/key");
    let tx = spawn(FFFMPEG, &format!("-re -stream_loop -1 -i {} -c copy -f flv -reconnect 1 {url}", source()));
    let (done, finished) = std::sync::mpsc::channel::<()>();
    let server = std::thread::spawn(move || {
        let mut n = 0;
        l.set_nonblocking(true).unwrap();
        while finished.try_recv().is_err() {
            let Ok((mut s, _)) = l.accept() else {
                std::thread::sleep(Duration::from_millis(10));
                continue;
            };
            n += 1;
            s.set_nonblocking(false).unwrap();
            s.set_read_timeout(Some(Duration::from_secs(30))).unwrap();
            let mut c1 = [0u8; 1537];
            s.read_exact(&mut c1).unwrap();
            s.write_all(&[&[3u8][..], &[0; 1536], &c1[1..]].concat()).unwrap();
            s.read_exact(&mut c1[..1536]).unwrap();
            let _ = s.read(&mut [0u8; 4096]).unwrap();
            if let Some(code) = answer {
                let info =
                    |v: &[(&str, &str)]| Amf::Object(v.iter().map(|(k, v)| (k.to_string(), Amf::str(*v))).collect());
                let body = amf::encode(&[
                    Amf::str("_error"),
                    Amf::Number(1.0),
                    Amf::Null,
                    info(&[("level", "error"), ("code", code), ("description", "no")]),
                ]);
                let mut out = Vec::new();
                ChunkWriter::new().write(&mut out, 3, 20, 0, 0, &body);
                s.write_all(&out).unwrap();
                // the client reads it and leaves
                let _ = s.read_to_end(&mut Vec::new());
            }
        }
        n
    });
    let o = finish(tx);
    done.send(()).unwrap();
    (o, server.join().unwrap())
}

/// Trying again is no use when the server does not want the stream.
#[test]
fn reconnecting_ends_when_refused() {
    let (o, n) = turned_down(Some("NetConnection.Connect.InvalidApp"));
    assert!(!o.status.success() && text(&o).contains("giving up") && text(&o).contains("InvalidApp"), "{}", text(&o));
    assert_eq!(n, 1);
    let (o, n) = turned_down(None);
    assert!(!o.status.success() && text(&o).contains("5 times in a row"), "{}", text(&o));
    assert_eq!(n, 5);
}

#[test]
fn recovery_of_fifo() {
    let fifo = "-attempt_recovery 1 -recovery_wait_time 0.3";
    another_receiver("fifo", ("rtmp", ""), &format!("-map 0 -f fifo -fifo_format flv {fifo} URL"), true);
}

/// Two servers and a file from one encode; one of the servers goes away.
#[test]
fn several_outputs_from_one_encode() {
    let d = Dir::new("several");
    let url = |p: u16| format!("rtmp://127.0.0.1:{p}/live/key");
    let (a, b) = (url(free_port()), url(free_port()));
    let (fa, fb, file) = (d.path("a.flv"), d.path("b.flv"), d.path("c.mp4"));
    let ra = spawn(FFFMPEG, &format!("-listen 1 -i {a} -t 1 -c copy {fa}"));
    let rb = spawn(FFFMPEG, &format!("-listen 1 -i {b} -c copy {fb}"));
    // (a backslash is an escape character in a tee specification)
    let to_file = file.replace('\\', "/");
    let slave = "f=flv:onfail=ignore:use_fifo=1:fifo_options=attempt_recovery=1\\\\\\:recovery_wait_time=0.2\\\\\\:max_recovery_attempts=40";
    let o = finish(spawn(
        FFFMPEG,
        &format!(
            "-re -f lavfi -i testsrc2=s=320x240:r=25:d=5 -f lavfi -i sine=r=44100:d=5 -c:v libx264 -g 25 -c:a aac \
             -flags +global_header -map 0:v -map 1:a -f tee [{slave}]{a}|[{slave}]{b}|{to_file}"
        ),
    ));
    ok(o, "the sender");
    ok(finish(ra), "receiver a");
    ok(finish(rb), "receiver b");
    assert_eq!(packets(&fb)[0].len(), 125);
    same_packets(&fb, &file);
}
