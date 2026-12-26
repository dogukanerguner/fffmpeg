//! Network input: `http://` URLs and HLS, end to end through the `fffmpeg` / `fffprobe`
//! binaries against an in-process HTTP server. Nothing here needs the internet.
//!
//! The system `ffmpeg` generates the media (HLS with MPEG-TS and fMP4 segments, AES-128,
//! byte ranges) and `ffprobe` / `ffmpeg` read the same URLs from the same server as the
//! reference. Tests skip (pass) when `ffmpeg` is not installed.
#![cfg(all(feature = "network", feature = "mpegts", feature = "mp4", feature = "aac"))]
#[path = "../../fffmpeg-net/tests/common/server.rs"]
mod server;

use server::{Request, Response, Server};
use std::path::PathBuf;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

const FFFMPEG: &str = env!("CARGO_BIN_EXE_fffmpeg");
const FFFPROBE: &str = env!("CARGO_BIN_EXE_fffprobe");

fn have_ffmpeg() -> bool {
    let ok = |t: &str| Command::new(t).arg("-version").output().map(|o| o.status.success()).unwrap_or(false);
    ok("ffmpeg") && ok("ffprobe")
}

struct Dir(PathBuf);
impl Dir {
    fn new(name: &str) -> Dir {
        let p = std::env::temp_dir().join(format!("fffmpeg-net-test-{}-{}", name, std::process::id()));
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
    fn text(&self, f: &str) -> String {
        String::from_utf8(self.read(f)).unwrap()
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

fn run(bin: &str, args: &[&str]) -> Output {
    Command::new(bin).args(args).output().unwrap_or_else(|e| panic!("failed to run {bin}: {e}"))
}

fn ok(bin: &str, args: &[&str]) -> Output {
    let o = run(bin, args);
    assert!(o.status.success(), "{bin} {args:?} failed:\n{}", String::from_utf8_lossy(&o.stderr));
    o
}

fn with_prefix<'a>(args: &[&'a str]) -> Vec<&'a str> {
    let mut a = vec!["-hide_banner", "-v", "error", "-y"];
    a.extend_from_slice(args);
    a
}
fn fff(args: &[&str]) -> Output {
    ok(FFFMPEG, &with_prefix(args))
}
fn ffmpeg(args: &[&str]) -> Output {
    ok("ffmpeg", &with_prefix(args))
}

fn h264_encoder() -> &'static str {
    let o = run("ffmpeg", &["-hide_banner", "-encoders"]);
    if String::from_utf8_lossy(&o.stdout).contains("libx264") {
        "libx264"
    } else {
        "h264_videotoolbox"
    }
}

/// Encode a short test clip into `dir` with the given output arguments.
/// 8 seconds, 25 fps, one keyframe per second, AAC audio.
fn encode(dir: &Dir, size: &str, out_args: &[&str]) {
    let video = format!("testsrc2=s={size}:r=25:d=8");
    let mut a = vec!["-f", "lavfi", "-i", video.as_str(), "-f", "lavfi", "-i", "sine=f=440:d=8"];
    a.extend_from_slice(&["-c:v", h264_encoder(), "-g", "25", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "64k"]);
    a.extend_from_slice(out_args);
    let o = Command::new("ffmpeg").args(with_prefix(&a)).current_dir(&dir.0).output().unwrap();
    assert!(o.status.success(), "ffmpeg {a:?}: {}", String::from_utf8_lossy(&o.stderr));
}

/// HLS with one-second MPEG-TS segments: `<name>.m3u8`, `<name>0.ts` ... `<name>7.ts`.
fn make_hls(dir: &Dir, name: &str, extra: &[&str]) {
    let mut a = vec!["-f", "hls", "-hls_time", "1", "-hls_list_size", "0"];
    a.extend_from_slice(extra);
    let pl = format!("{name}.m3u8");
    a.push(&pl);
    encode(dir, "320x180", &a);
}

#[derive(Debug, Clone, PartialEq)]
struct Pkt {
    pts: i64,
    dts: i64,
    size: usize,
    key: bool,
}

/// `(video packets, audio packets)` as reported by `fffprobe` / `ffprobe`.
fn packets_with(bin: &str, pre: &[&str], url: &str) -> (Vec<Pkt>, Vec<Pkt>) {
    let mut a = vec!["-v", "error"];
    a.extend_from_slice(pre);
    a.extend_from_slice(&["-show_entries", "packet=codec_type,pts,dts,size,flags", "-of", "csv=p=0", url]);
    let o = ok(bin, &a);
    let (mut v, mut au) = (Vec::new(), Vec::new());
    for line in String::from_utf8_lossy(&o.stdout).lines() {
        let f: Vec<&str> = line.split(',').collect();
        if f.len() < 5 {
            continue;
        }
        let p = Pkt {
            pts: f[1].parse().unwrap_or(i64::MIN),
            dts: f[2].parse().unwrap_or(i64::MIN),
            size: f[3].parse().unwrap(),
            key: f[4].starts_with('K'),
        };
        match f[0] {
            "video" => v.push(p),
            "audio" => au.push(p),
            _ => {}
        }
    }
    (v, au)
}
fn packets(bin: &str, url: &str) -> (Vec<Pkt>, Vec<Pkt>) {
    packets_with(bin, &[], url)
}

fn assert_same_packets(ours: &(Vec<Pkt>, Vec<Pkt>), theirs: &(Vec<Pkt>, Vec<Pkt>), what: &str) {
    assert!(!theirs.0.is_empty() || !theirs.1.is_empty(), "{what}: the reference has no packets");
    assert_eq!(ours.0.len(), theirs.0.len(), "{what}: video packet count");
    assert_eq!(ours.1.len(), theirs.1.len(), "{what}: audio packet count");
    for (i, (a, b)) in ours.0.iter().zip(&theirs.0).enumerate() {
        assert_eq!(a, b, "{what}: video packet {i}");
    }
    for (i, (a, b)) in ours.1.iter().zip(&theirs.1).enumerate() {
        // AAC from MPEG-TS: ffprobe reports the ADTS frame, fffprobe the raw AAC frame
        // without its 7 byte header (the configuration is in extradata instead), and the
        // two interpolate the timestamps of frames inside one PES with different rounding
        // (at most one 90 kHz tick apart).
        let same_size = a.size == b.size || a.size + 7 == b.size || a.size == b.size + 7;
        let same_ts = (a.pts - b.pts).abs() <= 1 && (a.dts - b.dts).abs() <= 1;
        assert!(same_ts && a.key == b.key && same_size, "{what}: audio packet {i}: {a:?} vs {b:?}");
    }
}

fn probe_value(bin: &str, pre: &[&str], entries: &str, url: &str) -> String {
    let mut a = vec!["-v", "error"];
    a.extend_from_slice(pre);
    a.extend_from_slice(&["-show_entries", entries, "-of", "csv=p=0", url]);
    // Like ffprobe, `stream=` also names the streams of the programs (HLS and MPEG-TS have
    // one): they follow after an empty line. The streams of the file come first.
    let out = String::from_utf8_lossy(&ok(bin, &a).stdout).into_owned();
    out.split("\n\n").next().unwrap_or("").trim().to_string()
}

fn paths(reqs: &[Request]) -> Vec<String> {
    reqs.iter().map(|r| r.path.clone()).collect()
}

fn no_hook(_: &Request) -> Option<Response> {
    None
}

/// A media playlist listing the given `vod<N>.ts` segments.
fn playlist_of(segments: &[usize], media_sequence: usize, endlist: bool) -> String {
    let mut s = format!("#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:1\n#EXT-X-MEDIA-SEQUENCE:{media_sequence}\n");
    for n in segments {
        s.push_str(&format!("#EXTINF:1.000000,\nvod{n}.ts\n"));
    }
    if endlist {
        s.push_str("#EXT-X-ENDLIST\n");
    }
    s
}

// ---------------------------------------------------------------------------------------------
// HLS: VOD
// ---------------------------------------------------------------------------------------------

#[test]
fn hls_vod_over_http_matches_ffmpeg() {
    if !have_ffmpeg() {
        return;
    }
    let d = Dir::new("vod");
    make_hls(&d, "vod", &[]);
    let srv = Server::serve_dir(&d.0, no_hook);
    let url = srv.url("/vod.m3u8");

    let ours = packets(FFFPROBE, &url);
    // One playlist request, then every segment exactly once, in order, on one connection.
    let want: Vec<String> =
        std::iter::once("/vod.m3u8".to_string()).chain((0..8).map(|i| format!("/vod{i}.ts"))).collect();
    assert_eq!(paths(&srv.requests()), want);
    assert_eq!(srv.connections(), 1, "keep-alive should reuse the connection");

    let theirs = packets("ffprobe", &url);
    assert_eq!((theirs.0.len(), theirs.1.len() > 300), (200, true));
    assert_same_packets(&ours, &theirs, "hls vod over http");

    // Container level facts.
    assert_eq!(probe_value(FFFPROBE, &[], "format=format_name", &url), "hls");
    let dur: f64 = probe_value(FFFPROBE, &[], "format=duration", &url).parse().unwrap();
    assert!((dur - 8.0).abs() < 0.05, "duration {dur}");
    assert_eq!(probe_value(FFFPROBE, &[], "stream=codec_name", &url), "h264\naac");
}

#[test]
fn hls_local_playlist_matches_ffmpeg() {
    if !have_ffmpeg() {
        return;
    }
    let d = Dir::new("local");
    make_hls(&d, "vod", &[]);
    let pl = d.path("vod.m3u8");
    assert_same_packets(&packets(FFFPROBE, &pl), &packets("ffprobe", &pl), "local hls");
    // file: URLs and forced format work as well.
    let ours = packets_with(FFFPROBE, &["-f", "hls"], &format!("file:{pl}"));
    assert_eq!(ours.0.len(), 200);
}

#[test]
fn hls_copy_remux_is_identical_to_ffmpeg() {
    if !have_ffmpeg() {
        return;
    }
    let d = Dir::new("remux");
    make_hls(&d, "vod", &[]);
    let srv = Server::serve_dir(&d.0, no_hook);
    let url = srv.url("/vod.m3u8");
    // Audio for speech-to-text: stream copy to ADTS must be bit-identical.
    fff(&["-i", &url, "-vn", "-c:a", "copy", &d.path("ours.aac")]);
    ffmpeg(&["-i", &url, "-vn", "-c:a", "copy", &d.path("theirs.aac")]);
    let (a, b) = (d.read("ours.aac"), d.read("theirs.aac"));
    assert!(a.len() > 20_000);
    assert!(a == b, "ADTS copy differs from ffmpeg: {} vs {} bytes", a.len(), b.len());
    // Video + audio copy into MP4: same packets as ffmpeg's remux.
    fff(&["-i", &url, "-c", "copy", &d.path("ours.mp4")]);
    ffmpeg(&["-i", &url, "-c", "copy", &d.path("theirs.mp4")]);
    let (o, t) = (packets("ffprobe", &d.path("ours.mp4")), packets("ffprobe", &d.path("theirs.mp4")));
    assert_eq!((o.0.len(), o.1.len()), (t.0.len(), t.1.len()));
    // Audio payloads are identical; video differs only in the in-band parameter sets of
    // keyframes, which this muxer keeps out of band.
    let sizes = |p: &[Pkt], keys: bool| p.iter().filter(|x| keys || !x.key).map(|x| x.size).collect::<Vec<_>>();
    assert_eq!(sizes(&o.0, false), sizes(&t.0, false));
    assert_eq!(sizes(&o.1, true), sizes(&t.1, true));
    // Decoding works too (16 kHz mono WAV, the usual speech-to-text input).
    fff(&["-i", &url, "-vn", "-ac", "1", "-ar", "16000", &d.path("ours.wav")]);
    let dur: f64 = probe_value("ffprobe", &[], "format=duration", &d.path("ours.wav")).parse().unwrap();
    assert!((dur - 8.0).abs() < 0.1, "wav duration {dur}");
}

#[test]
fn hls_aes128_is_decrypted() {
    if !have_ffmpeg() {
        return;
    }
    let d = Dir::new("aes");
    let key: Vec<u8> = (1..=16u8).map(|i| i.wrapping_mul(37)).collect();
    d.write("enc.key", &key);
    // Key info file: key URI (as written into the playlist), key file, IV.
    d.write("with_iv.keyinfo", format!("enc.key\n{}\n00112233445566778899aabbccddeeff\n", d.path("enc.key")));
    d.write("seq_iv.keyinfo", format!("keys/enc.key?id=7\n{}\n", d.path("enc.key")));
    make_hls(&d, "plain", &[]);
    make_hls(&d, "iv", &["-hls_key_info_file", &d.path("with_iv.keyinfo")]);
    make_hls(&d, "seq", &["-hls_key_info_file", &d.path("seq_iv.keyinfo")]);
    assert!(d.text("iv.m3u8").contains("METHOD=AES-128"));
    assert!(d.read("iv0.ts")[0] != 0x47 || d.read("iv0.ts")[188] != 0x47, "segments should be encrypted");

    let key_requests = Arc::new(AtomicUsize::new(0));
    let (k, kr) = (key.clone(), key_requests.clone());
    let srv = Server::serve_dir(&d.0, move |req| {
        (req.path == "/keys/enc.key?id=7").then(|| {
            kr.fetch_add(1, Ordering::SeqCst);
            Response::ok(k.clone())
        })
    });
    let plain = packets(FFFPROBE, &srv.url("/plain.m3u8"));
    for name in ["iv", "seq"] {
        let url = srv.url(&format!("/{name}.m3u8"));
        let ours = packets(FFFPROBE, &url);
        assert_same_packets(&ours, &plain, &format!("aes-128 ({name}) vs unencrypted"));
        let theirs = packets_with("ffprobe", &["-allowed_extensions", "ALL"], &url);
        assert_same_packets(&ours, &theirs, &format!("aes-128 ({name}) vs ffprobe"));
    }
    // The key is fetched once per reader, not once per segment (ffprobe fetched it too).
    assert!(key_requests.load(Ordering::SeqCst) <= 9, "{} key requests", key_requests.load(Ordering::SeqCst));
    assert_eq!(
        srv.requests_for("/enc.key")
            .iter()
            .filter(|r| r.header("user-agent").unwrap_or("").starts_with("fffmpeg/"))
            .count(),
        1
    );
    // Local encrypted playlists work as well.
    assert_same_packets(&packets(FFFPROBE, &d.path("iv.m3u8")), &plain, "local aes-128");

    // A wrong key size is a clear error, as is an unsupported method.
    d.write("short.key", [1u8; 5]);
    d.write("bad.m3u8", d.text("iv.m3u8").replace("enc.key", "short.key"));
    let o = run(FFFPROBE, &["-v", "error", &d.path("bad.m3u8")]);
    assert!(!o.status.success());
    assert!(
        String::from_utf8_lossy(&o.stderr).contains("5 bytes long, expected 16"),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
    d.write("sample.m3u8", d.text("iv.m3u8").replace("METHOD=AES-128", "METHOD=SAMPLE-AES"));
    let o = run(FFFPROBE, &["-v", "error", &d.path("sample.m3u8")]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("SAMPLE-AES"), "{}", String::from_utf8_lossy(&o.stderr));
}

#[test]
fn hls_fmp4_segments_match_ffmpeg() {
    if !have_ffmpeg() {
        return;
    }
    let d = Dir::new("fmp4");
    make_hls(&d, "f", &["-hls_segment_type", "fmp4", "-hls_fmp4_init_filename", "f_init.mp4"]);
    assert!(d.text("f.m3u8").contains("#EXT-X-MAP:URI=\"f_init.mp4\""));
    let srv = Server::serve_dir(&d.0, no_hook);
    let url = srv.url("/f.m3u8");
    let ours = packets(FFFPROBE, &url);
    let reqs = paths(&srv.requests());
    assert_eq!(reqs[..3], ["/f.m3u8", "/f_init.mp4", "/f0.m4s"]);
    assert_eq!(reqs.iter().filter(|p| *p == "/f_init.mp4").count(), 1, "the init section is fetched once");
    let theirs = packets("ffprobe", &url);
    assert_same_packets(&ours, &theirs, "fmp4 hls over http");
    assert_same_packets(&packets(FFFPROBE, &d.path("f.m3u8")), &theirs, "fmp4 hls local");
    let dur: f64 = probe_value(FFFPROBE, &[], "format=duration", &url).parse().unwrap();
    assert!((dur - 8.0).abs() < 0.05, "duration {dur}");

    // Seeking restarts at the right fragment (init section first).
    srv.clear_log();
    fff(&["-ss", "5", "-i", &url, "-t", "2", "-c", "copy", &d.path("cut.mp4")]);
    let reqs = paths(&srv.requests());
    assert!(reqs.contains(&"/f5.m4s".to_string()) && !reqs.contains(&"/f3.m4s".to_string()), "{reqs:?}");
    let cut = packets("ffprobe", &d.path("cut.mp4"));
    assert!((45..=55).contains(&cut.0.len()), "{} video packets in a 2 s cut", cut.0.len());
}

#[test]
fn hls_byterange_segments_match_ffmpeg() {
    if !have_ffmpeg() {
        return;
    }
    let d = Dir::new("byterange");
    make_hls(&d, "single", &["-hls_flags", "single_file"]);
    assert!(d.text("single.m3u8").contains("#EXT-X-BYTERANGE:"));
    let srv = Server::serve_dir(&d.0, no_hook);
    let url = srv.url("/single.m3u8");
    let ours = packets(FFFPROBE, &url);
    let ranged = srv.requests_for("/single.ts");
    assert_eq!(ranged.len(), 8);
    assert!(ranged.iter().all(|r| r.header("range").is_some_and(|v| v.starts_with("bytes=") && !v.ends_with('-'))));
    assert_same_packets(&ours, &packets("ffprobe", &url), "byte range hls over http");
    assert_same_packets(&packets(FFFPROBE, &d.path("single.m3u8")), &ours, "byte range hls local");

    // fMP4 in a single file: byte ranges for the init section and every fragment.
    make_hls(&d, "sf", &["-hls_segment_type", "fmp4", "-hls_flags", "single_file"]);
    let url = srv.url("/sf.m3u8");
    assert_same_packets(&packets(FFFPROBE, &url), &packets("ffprobe", &url), "byte range fmp4 hls");
}

#[test]
fn hls_master_playlist_variant_and_audio_rendition() {
    if !have_ffmpeg() {
        return;
    }
    let d = Dir::new("master");
    let hls = ["-f", "hls", "-hls_time", "1", "-hls_list_size", "0"];
    encode(&d, "320x180", &[&["-an"][..], &hls, &["hi.m3u8"]].concat());
    encode(&d, "160x90", &[&["-an"][..], &hls, &["lo.m3u8"]].concat());
    encode(&d, "160x90", &[&["-vn"][..], &hls, &["au.m3u8"]].concat());
    encode(&d, "160x90", &[&hls[..], &["muxed.m3u8"]].concat());
    d.write(
        "master.m3u8",
        "#EXTM3U\n\
         #EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"aud\",NAME=\"Deutsch\",LANGUAGE=\"de\",DEFAULT=NO,URI=\"missing.m3u8\"\n\
         #EXT-X-MEDIA:TYPE=AUDIO,GROUP-ID=\"aud\",NAME=\"English\",LANGUAGE=\"en\",DEFAULT=YES,AUTOSELECT=YES,URI=\"au.m3u8\"\n\
         #EXT-X-STREAM-INF:BANDWIDTH=200000,RESOLUTION=160x90,CODECS=\"avc1.42c00c,mp4a.40.2\",AUDIO=\"aud\"\nlo.m3u8\n\
         #EXT-X-STREAM-INF:BANDWIDTH=900000,RESOLUTION=320x180,CODECS=\"avc1.42c00d,mp4a.40.2\",AUDIO=\"aud\"\nhi.m3u8\n\
         #EXT-X-STREAM-INF:BANDWIDTH=300000,RESOLUTION=160x90\nmuxed.m3u8\n",
    );
    let srv = Server::serve_dir(&d.0, no_hook);
    let url = srv.url("/master.m3u8");

    // Default: the highest BANDWIDTH variant plus the default rendition of its audio group.
    assert_eq!(probe_value(FFFPROBE, &[], "stream=codec_name,width,height", &url), "h264,320,180\naac");
    assert_eq!(probe_value(FFFPROBE, &[], "stream_tags=language", &url), "en");
    srv.clear_log();
    let ours = packets(FFFPROBE, &url);
    let reqs = paths(&srv.requests());
    assert!(reqs.iter().any(|p| p == "/hi7.ts") && reqs.iter().any(|p| p == "/au7.ts"), "{reqs:?}");
    assert!(
        !reqs.iter().any(|p| p.starts_with("/lo") || p.starts_with("/muxed") || p.starts_with("/missing")),
        "{reqs:?}"
    );
    // Video against ffprobe reading the variant; audio against the rendition playlist read
    // on its own (ffprobe gives an audio-only HLS stream its own timestamp treatment).
    let video = packets("ffprobe", &srv.url("/hi.m3u8"));
    let audio = packets(FFFPROBE, &srv.url("/au.m3u8"));
    assert_eq!(audio.1.len(), packets("ffprobe", &srv.url("/au.m3u8")).1.len());
    assert_same_packets(&ours, &(video.0.clone(), audio.1.clone()), "master: video variant + audio rendition");

    // Both sources are interleaved by timestamp: the copy remux has both streams over the whole clip.
    fff(&["-i", &url, "-c", "copy", &d.path("out.ts")]);
    let out = packets("ffprobe", &d.path("out.ts"));
    assert_eq!((out.0.len(), out.1.len()), (video.0.len(), audio.1.len()));

    // -hls_variant selects another one by its position in the master playlist.
    assert_eq!(
        probe_value(FFFPROBE, &["-hls_variant", "0"], "stream=codec_name,width,height", &url),
        "h264,160,90\naac"
    );
    assert_eq!(
        probe_value(FFFPROBE, &["-hls_variant", "2"], "stream=codec_name,width,height", &url),
        "h264,160,90\naac"
    );
    assert!(!run(FFFPROBE, &["-v", "error", "-hls_variant", "9", &url]).status.success());

    // A master playlist on disk resolves its variants relative to itself.
    let local = packets(FFFPROBE, &d.path("master.m3u8"));
    assert_same_packets(&local, &ours, "local master playlist");
}

#[test]
fn hls_seek_reads_only_the_needed_segments() {
    if !have_ffmpeg() {
        return;
    }
    let d = Dir::new("seek");
    make_hls(&d, "vod", &[]);
    let srv = Server::serve_dir(&d.0, no_hook);
    let url = srv.url("/vod.m3u8");
    fff(&["-ss", "5", "-i", &url, "-t", "2", "-c", "copy", &d.path("ours.ts")]);
    let reqs = paths(&srv.requests());
    // (Opening the stream reads the start of the playlist to find the streams.)
    for skipped in ["/vod2.ts", "/vod3.ts", "/vod4.ts"] {
        assert!(!reqs.contains(&skipped.to_string()), "{skipped} was downloaded for a seek to 5 s: {reqs:?}");
    }
    assert!(reqs.contains(&"/vod5.ts".to_string()) && reqs.contains(&"/vod6.ts".to_string()), "{reqs:?}");
    let ours = packets("ffprobe", &d.path("ours.ts"));
    ffmpeg(&["-ss", "5", "-i", &url, "-t", "2", "-c", "copy", &d.path("theirs.ts")]);
    let theirs = packets("ffprobe", &d.path("theirs.ts"));
    assert!(ours.0[0].key);
    // Two seconds from a keyframe; ffmpeg's stream copy starts one segment earlier.
    assert!((48..=52).contains(&ours.0.len()), "{} video packets in a 2 s cut", ours.0.len());
    assert!(
        (ours.0.len()..=ours.0.len() + 30).contains(&theirs.0.len()),
        "{} vs {} video packets",
        ours.0.len(),
        theirs.0.len()
    );
    assert!((80..=95).contains(&ours.1.len()), "{} audio packets in a 2 s cut", ours.1.len());
    // A decoded frame at the seek point is the right picture.
    fff(&["-ss", "5.2", "-i", &url, "-frames:v", "1", &d.path("ours.png")]);
    ffmpeg(&["-ss", "5.2", "-i", &url, "-frames:v", "1", &d.path("theirs.png")]);
    let o = ffmpeg(&[
        "-i",
        &d.path("ours.png"),
        "-i",
        &d.path("theirs.png"),
        "-lavfi",
        "psnr",
        "-f",
        "null",
        "-",
        "-v",
        "info",
    ]);
    let log = String::from_utf8_lossy(&o.stderr).into_owned();
    let avg = log.split("average:").nth(1).and_then(|s| s.split_whitespace().next()).unwrap_or("0").to_string();
    assert!(avg == "inf" || avg.parse::<f64>().unwrap_or(0.0) > 35.0, "PSNR at the seek point: {avg}\n{log}");
}

// ---------------------------------------------------------------------------------------------
// HLS: live
// ---------------------------------------------------------------------------------------------

/// A hook that serves `/live.m3u8` as a growing (optionally sliding) live playlist over the
/// `vod<N>.ts` segments: `first` segments at the first request, one more per request.
fn live_hook(
    first: usize,
    total: usize,
    window: Option<usize>,
    endlist: bool,
) -> impl Fn(&Request) -> Option<Response> {
    let hits = AtomicUsize::new(0);
    move |req: &Request| {
        if req.path != "/live.m3u8" {
            return None;
        }
        let n = hits.fetch_add(1, Ordering::SeqCst);
        let have = (first + n).min(total);
        let start = window.map_or(0, |w| have.saturating_sub(w));
        let segs: Vec<usize> = (start..have).collect();
        let text = playlist_of(&segs, start + 100, endlist && have == total);
        Some(Response {
            headers: vec![("Content-Type".into(), "application/vnd.apple.mpegurl".into())],
            ..Response::no_ranges(text.into_bytes())
        })
    }
}

#[test]
fn hls_live_playlist_is_followed_until_endlist() {
    if !have_ffmpeg() {
        return;
    }
    let d = Dir::new("live");
    make_hls(&d, "vod", &[]);
    // Reference: segments 2..8 read as a VOD by ffprobe (a live start 3 segments from the
    // end of the first playlist, which lists 5).
    d.write("tail.m3u8", playlist_of(&[2, 3, 4, 5, 6, 7], 0, true));
    let tail = packets("ffprobe", &d.path("tail.m3u8"));
    let all = packets("ffprobe", &d.path("vod.m3u8"));

    // Growing playlist (EVENT style).
    let srv = Server::serve_dir(&d.0, live_hook(5, 8, None, true));
    let t = Instant::now();
    let ours = packets(FFFPROBE, &srv.url("/live.m3u8"));
    let elapsed = t.elapsed();
    assert_same_packets(&ours, &tail, "live hls (growing)");
    let reqs = paths(&srv.requests());
    let reloads = reqs.iter().filter(|p| *p == "/live.m3u8").count();
    assert!((4..=12).contains(&reloads), "{reloads} playlist loads: {reqs:?}");
    let segs: Vec<&String> = reqs.iter().filter(|p| p.ends_with(".ts")).collect();
    assert_eq!(segs, ["/vod2.ts", "/vod3.ts", "/vod4.ts", "/vod5.ts", "/vod6.ts", "/vod7.ts"]);
    // The reader waits for the playlist to grow (about one target duration per segment).
    assert!(elapsed > Duration::from_millis(1500) && elapsed < Duration::from_secs(30), "{elapsed:?}");

    // Sliding window (old segments drop out, the media sequence advances).
    let srv = Server::serve_dir(&d.0, live_hook(5, 8, Some(4), true));
    let ours = packets(FFFPROBE, &srv.url("/live.m3u8"));
    // The first playlist lists 1..5: starting three from the end is segment 2.
    assert_same_packets(&ours, &tail, "live hls (sliding window)");

    // -live_start_index 0 starts at the first listed segment, -1 at the last.
    let srv = Server::serve_dir(&d.0, live_hook(5, 8, None, true));
    let ours = packets_with(FFFPROBE, &["-live_start_index", "0"], &srv.url("/live.m3u8"));
    assert_same_packets(&ours, &all, "live hls from the first segment");
    let srv = Server::serve_dir(&d.0, live_hook(5, 8, None, true));
    packets_with(FFFPROBE, &["-live_start_index", "-1"], &srv.url("/live.m3u8"));
    let segs: Vec<String> = paths(&srv.requests()).into_iter().filter(|p| p.ends_with(".ts")).collect();
    assert_eq!(segs, ["/vod4.ts", "/vod5.ts", "/vod6.ts", "/vod7.ts"]);

    // A live playlist has no duration and cannot be seeked.
    let srv = Server::serve_dir(&d.0, live_hook(5, 8, None, true));
    assert_eq!(probe_value(FFFPROBE, &[], "format=duration", &srv.url("/live.m3u8")), "N/A");
}

#[test]
fn hls_live_stops_with_t_and_when_the_playlist_stalls() {
    if !have_ffmpeg() {
        return;
    }
    let d = Dir::new("livestop");
    make_hls(&d, "vod", &[]);
    // -t ends the capture long before the playlist does.
    let srv = Server::serve_dir(&d.0, live_hook(5, 8, None, false));
    let url = srv.url("/live.m3u8");
    let t = Instant::now();
    fff(&["-i", &url, "-t", "1.5", "-c", "copy", &d.path("cut.ts")]);
    assert!(t.elapsed() < Duration::from_secs(15), "{:?}", t.elapsed());
    let cut = packets("ffprobe", &d.path("cut.ts"));
    assert!((35..=40).contains(&cut.0.len()), "{} video packets for -t 1.5", cut.0.len());

    // No ENDLIST and no new segments: the stream ends after max_reload idle reloads
    // instead of hanging forever (ffmpeg's behaviour).
    let srv = Server::serve_dir(&d.0, live_hook(8, 8, None, false));
    let t = Instant::now();
    let ours = packets_with(FFFPROBE, &["-max_reload", "2"], &srv.url("/live.m3u8"));
    let elapsed = t.elapsed();
    assert_eq!(ours.0.len(), 75, "three segments from the live edge");
    assert!(elapsed > Duration::from_millis(900) && elapsed < Duration::from_secs(20), "{elapsed:?}");
}

#[test]
fn hls_missing_segments_are_skipped() {
    if !have_ffmpeg() {
        return;
    }
    let d = Dir::new("missing");
    make_hls(&d, "vod", &[]);
    let srv = Server::serve_dir(&d.0, |req| (req.path == "/vod3.ts").then(|| Response::status(404)));
    let url = srv.url("/vod.m3u8");
    let o = ok(FFFPROBE, &["-v", "warning", "-show_entries", "packet=codec_type", "-of", "csv=p=0", &url]);
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(err.contains("failed to open segment 3") && err.contains("HTTP 404"), "{err}");
    let video = String::from_utf8_lossy(&o.stdout).lines().filter(|l| l.starts_with("video")).count();
    assert_eq!(video, 175, "seven of eight one-second segments");
    // ffmpeg skips the segment the same way.
    let theirs = packets("ffprobe", &url);
    assert_eq!(theirs.0.len(), 175);
    // The same with a live playlist.
    let srv = Server::serve_dir(&d.0, {
        let live = live_hook(5, 8, None, true);
        move |req| if req.path == "/vod6.ts" { Some(Response::status(503)) } else { live(req) }
    });
    let ours = packets(FFFPROBE, &srv.url("/live.m3u8"));
    assert_eq!(ours.0.len(), 125, "segments 2..7 without 6");

    // When nothing can be read the error says why.
    let srv = Server::serve_dir(&d.0, |req| req.path.ends_with(".ts").then(|| Response::status(403)));
    let o = run(FFFPROBE, &["-v", "error", &srv.url("/vod.m3u8")]);
    assert!(!o.status.success());
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(err.contains("no segment could be read") && err.contains("HTTP 403"), "{err}");
    // A missing playlist reports the status.
    let o = run(FFFMPEG, &["-v", "error", "-i", &srv.url("/nothing.m3u8"), "-f", "null", "-"]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("HTTP 404"), "{}", String::from_utf8_lossy(&o.stderr));
}

#[test]
fn hls_discontinuity_keeps_timestamps_continuous() {
    if !have_ffmpeg() {
        return;
    }
    let d = Dir::new("disc");
    make_hls(&d, "vod", &[]);
    // A second encode whose timestamps start 5000 seconds later (an ad break, a restarted encoder).
    make_hls(&d, "late", &["-output_ts_offset", "5000"]);
    let mut pl = String::from("#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:1\n#EXT-X-MEDIA-SEQUENCE:0\n");
    for n in 0..3 {
        pl.push_str(&format!("#EXTINF:1.0,\nvod{n}.ts\n"));
    }
    pl.push_str("#EXT-X-DISCONTINUITY\n");
    for n in 0..3 {
        pl.push_str(&format!("#EXTINF:1.0,\nlate{n}.ts\n"));
    }
    pl.push_str("#EXT-X-DISCONTINUITY\n#EXTINF:1.0,\nvod6.ts\n#EXT-X-ENDLIST\n");
    d.write("disc.m3u8", pl);
    let srv = Server::serve_dir(&d.0, no_hook);
    let url = srv.url("/disc.m3u8");
    let ours = packets(FFFPROBE, &url);
    assert_eq!(ours.0.len(), 175);
    for (name, list, max_step) in [("video", &ours.0, 9000), ("audio", &ours.1, 9000)] {
        for w in list.windows(2) {
            let step = w[1].dts - w[0].dts;
            assert!(step > 0 && step < max_step, "{name} dts step {step} at {} (not continuous)", w[0].dts);
        }
        let span = (list.last().unwrap().dts - list[0].dts) as f64 / 90000.0;
        assert!((span - 7.0).abs() < 0.2, "{name} spans {span} s instead of 7");
    }
    // The remuxed file plays as 7 continuous seconds, like ffmpeg's.
    fff(&["-i", &url, "-c", "copy", &d.path("ours.mp4")]);
    ffmpeg(&["-i", &url, "-c", "copy", &d.path("theirs.mp4")]);
    let dur = |f: &str| probe_value("ffprobe", &[], "format=duration", &d.path(f)).parse::<f64>().unwrap();
    assert!((dur("ours.mp4") - 7.0).abs() < 0.15, "our duration {}", dur("ours.mp4"));
    assert!((dur("ours.mp4") - dur("theirs.mp4")).abs() < 0.15, "{} vs {}", dur("ours.mp4"), dur("theirs.mp4"));
    let o = packets("ffprobe", &d.path("ours.mp4"));
    let t = packets("ffprobe", &d.path("theirs.mp4"));
    assert_eq!((o.0.len(), o.1.len()), (t.0.len(), t.1.len()));
}

// ---------------------------------------------------------------------------------------------
// Plain HTTP input
// ---------------------------------------------------------------------------------------------

#[test]
fn mp4_with_trailing_moov_over_http() {
    if !have_ffmpeg() {
        return;
    }
    let d = Dir::new("mp4");
    encode(&d, "320x180", &["tail.mp4"]);
    encode(&d, "320x180", &["-movflags", "+faststart", "fast.mp4"]);
    let root = d.0.clone();
    let srv = Server::serve_dir(&d.0, move |req| {
        req.path.starts_with("/noranges/").then(|| {
            let name = req.path.trim_start_matches("/noranges/");
            match std::fs::read(root.join(name)) {
                Ok(b) => Response::no_ranges(b),
                Err(_) => Response::status(404),
            }
        })
    });
    let local = packets(FFFPROBE, &d.path("tail.mp4"));
    assert_eq!(local.0.len(), 200);

    // moov at the end: the reader seeks with range requests instead of downloading twice.
    let url = srv.url("/tail.mp4");
    let ours = packets(FFFPROBE, &url);
    // (our requests only: taken before ffprobe fetches the same URL, whose request count
    // depends on the ffmpeg version)
    let reqs = srv.requests_for("/tail.mp4");
    assert_same_packets(&ours, &local, "mp4 (moov at end) over http vs local");
    assert_same_packets(&ours, &packets("ffprobe", &url), "mp4 over http vs ffprobe");
    assert!(reqs.iter().all(|r| r.header("range").is_some()));
    assert!(
        reqs.len() <= 4,
        "{} requests for a small mp4: {:?}",
        reqs.len(),
        reqs.iter().map(|r| r.header("range")).collect::<Vec<_>>()
    );
    let dur: f64 = probe_value(FFFPROBE, &[], "format=duration", &url).parse().unwrap();
    assert!((dur - 8.0).abs() < 0.1);

    // Cutting a clip: seek + stream copy, compared with the same command on the local file.
    fff(&["-ss", "4", "-i", &url, "-t", "2", "-c", "copy", &d.path("http_cut.mp4")]);
    fff(&["-ss", "4", "-i", &d.path("tail.mp4"), "-t", "2", "-c", "copy", &d.path("local_cut.mp4")]);
    assert_same_packets(
        &packets("ffprobe", &d.path("http_cut.mp4")),
        &packets("ffprobe", &d.path("local_cut.mp4")),
        "clip from http vs local",
    );
    // Transcoding from the URL works like from the file.
    fff(&["-i", &url, "-t", "1", "-vf", "scale=160:90", &d.path("small.mp4")]);
    assert_eq!(probe_value("ffprobe", &[], "stream=width,height", &d.path("small.mp4")).lines().next(), Some("160,90"));

    // A server without range support: a faststart file streams fine...
    let ours = packets(FFFPROBE, &srv.url("/noranges/fast.mp4"));
    assert_same_packets(&ours, &packets(FFFPROBE, &d.path("fast.mp4")), "faststart mp4 without range support");
    // ...and -seekable 0 forces the same forward-only reading on any server.
    let ours = packets_with(FFFPROBE, &["-seekable", "0"], &srv.url("/fast.mp4"));
    assert_eq!(ours.0.len(), 200);
    assert_eq!(srv.requests_for("/fast.mp4").len(), 1);
}

#[test]
fn http_options_reach_every_request() {
    if !have_ffmpeg() {
        return;
    }
    let d = Dir::new("opts");
    d.write("k.key", [7u8; 16]);
    d.write("k.keyinfo", format!("k.key\n{}\n", d.path("k.key")));
    make_hls(&d, "vod", &["-hls_key_info_file", &d.path("k.keyinfo")]);
    let srv = Server::serve_dir(&d.0, no_hook);
    let url = srv.url("/vod.m3u8");
    // Every network option of the ffmpeg command line this was written for, before -i.
    fff(&[
        "-user_agent",
        "TvRecorder/2.1",
        "-headers",
        "X-Session: s3cr3t\r\nX-Channel: 42\r\n",
        "-referer",
        "http://portal.example/watch",
        "-cookies",
        "token=abc; path=/; domain=127.0.0.1",
        "-rw_timeout",
        "5000000",
        "-timeout",
        "5000000",
        "-reconnect",
        "1",
        "-reconnect_streamed",
        "1",
        "-reconnect_delay_max",
        "2",
        "-http_persistent",
        "1",
        "-seekable",
        "1",
        "-live_start_index",
        "-3",
        "-allowed_extensions",
        "ALL",
        "-protocol_whitelist",
        "file,http,https,tcp,tls,crypto",
        "-fflags",
        "+discardcorrupt+genpts+igndts+nobuffer",
        "-err_detect",
        "ignore_err",
        "-i",
        &url,
        "-vn",
        "-c:a",
        "copy",
        &d.path("out.aac"),
    ]);
    assert!(d.read("out.aac").len() > 20_000);
    let reqs = srv.requests();
    assert_eq!(reqs.len(), 1 + 1 + 8, "playlist, key, 8 segments: {:?}", paths(&reqs));
    for r in &reqs {
        assert_eq!(r.header("user-agent"), Some("TvRecorder/2.1"), "{}", r.path);
        assert_eq!(r.header("x-session"), Some("s3cr3t"), "{}", r.path);
        assert_eq!(r.header("x-channel"), Some("42"), "{}", r.path);
        assert_eq!(r.header("referer"), Some("http://portal.example/watch"), "{}", r.path);
        assert_eq!(r.header("cookie"), Some("token=abc"), "{}", r.path);
    }
    // fffprobe takes the same options.
    srv.clear_log();
    ok(FFFPROBE, &["-v", "error", "-user_agent", "Probe/1", "-rw_timeout", "5000000", "-show_format", &url]);
    assert!(srv.requests().iter().all(|r| r.header("user-agent") == Some("Probe/1")));
    // Without options the user agent is the generic default.
    srv.clear_log();
    ok(FFFPROBE, &["-v", "error", &url]);
    assert!(srv.requests().iter().all(|r| r.header("user-agent").is_some_and(|u| u.starts_with("fffmpeg/"))));
}

#[test]
fn rw_timeout_ends_a_stalled_download() {
    if !have_ffmpeg() {
        return;
    }
    let d = Dir::new("stall");
    encode(&d, "320x180", &["-f", "mpegts", "file.ts"]);
    make_hls(&d, "vod", &[]);
    let body = d.read("file.ts");
    let srv = Server::serve_dir(&d.0, move |req| match req.path.as_str() {
        "/stalled.ts" => Some(Response { stall_after: Some(body.len() / 2), ..Response::ok(body.clone()) }),
        "/vod4.ts" => Some(Response { stall_after: Some(2000), ..Response::ok(vec![0x47; 50_000]) }),
        "/never.m3u8" => Some(Response { delay: Duration::from_secs(60), ..Response::ok(Vec::new()) }),
        _ => None,
    });
    // A plain file that stops arriving: an I/O error instead of hanging forever.
    let t = Instant::now();
    let o = run(
        FFFMPEG,
        &["-v", "error", "-y", "-rw_timeout", "700000", "-i", &srv.url("/stalled.ts"), "-c", "copy", &d.path("o.ts")],
    );
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    assert!(t.elapsed() < Duration::from_secs(20), "{:?}", t.elapsed());
    assert!(!o.status.success(), "a stalled input must fail");
    assert!(err.contains("timed out"), "{err}");
    // What arrived before the stall was written.
    assert!(packets("ffprobe", &d.path("o.ts")).0.len() > 20);

    // A server that never answers.
    let t = Instant::now();
    let o = run(FFFPROBE, &["-v", "error", "-rw_timeout", "500000", &srv.url("/never.m3u8")]);
    assert!(!o.status.success());
    assert!(t.elapsed() < Duration::from_secs(10), "{:?}", t.elapsed());
    assert!(String::from_utf8_lossy(&o.stderr).contains("timed out"), "{}", String::from_utf8_lossy(&o.stderr));

    // A stalled HLS segment: given up after the timeout, the rest of the stream continues.
    let t = Instant::now();
    let o = ok(
        FFFPROBE,
        &[
            "-v",
            "warning",
            "-rw_timeout",
            "500000",
            "-show_entries",
            "packet=codec_type",
            "-of",
            "csv=p=0",
            &srv.url("/vod.m3u8"),
        ],
    );
    assert!(t.elapsed() < Duration::from_secs(20), "{:?}", t.elapsed());
    let err = String::from_utf8_lossy(&o.stderr);
    assert!(err.contains("segment 4") && err.contains("timed out"), "{err}");
    let video = String::from_utf8_lossy(&o.stdout).lines().filter(|l| l.starts_with("video")).count();
    assert!((170..=176).contains(&video), "{video} video packets");
}

#[test]
fn dropped_connection_is_resumed() {
    if !have_ffmpeg() {
        return;
    }
    let d = Dir::new("drop");
    encode(&d, "320x180", &["-f", "mpegts", "file.ts"]);
    let body = d.read("file.ts");
    let hits = Arc::new(AtomicUsize::new(0));
    let h = hits.clone();
    let cut = body.len() / 3;
    let srv = Server::serve_dir(&d.0, move |req| {
        (req.path == "/flaky.ts").then(|| {
            let n = h.fetch_add(1, Ordering::SeqCst);
            Response { drop_after: (n % 2 == 0).then_some(cut), ..Response::ok(body.clone()) }
        })
    });
    // Non-seekable style read (forced) so that every byte goes through one stream.
    fff(&["-seekable", "0", "-i", &srv.url("/flaky.ts"), "-c", "copy", &d.path("http.ts")]);
    fff(&["-i", &d.path("file.ts"), "-c", "copy", &d.path("local.ts")]);
    assert!(d.read("http.ts") == d.read("local.ts"), "the resumed download produced a different remux");
    let ranges: Vec<String> =
        srv.requests_for("/flaky.ts").iter().map(|r| r.header("range").unwrap_or("-").to_string()).collect();
    assert!(ranges.len() >= 2 && ranges[1] == format!("bytes={cut}-"), "{ranges:?}");
    // -reconnect 0 turns the drop into an error.
    hits.store(0, Ordering::SeqCst);
    let o = run(
        FFFMPEG,
        &[
            "-v",
            "error",
            "-y",
            "-reconnect",
            "0",
            "-seekable",
            "0",
            "-i",
            &srv.url("/flaky.ts"),
            "-c",
            "copy",
            &d.path("fail.ts"),
        ],
    );
    assert!(!o.status.success());
}

#[test]
fn redirects_and_relative_urls() {
    if !have_ffmpeg() {
        return;
    }
    let d = Dir::new("redir");
    std::fs::create_dir_all(d.0.join("cdn/stream")).unwrap();
    make_hls(&d, "cdn/stream/vod", &[]);
    // The playlist URL redirects to another directory: segments resolve against the final URL.
    let srv = Server::serve_dir(&d.0, |req| {
        (req.path == "/watch?channel=1").then(|| Response::redirect(302, "/cdn/stream/vod.m3u8?token=xyz"))
    });
    let ours = packets_with(FFFPROBE, &["-f", "hls"], &srv.url("/watch?channel=1"));
    assert_eq!(ours.0.len(), 200);
    assert!(paths(&srv.requests()).contains(&"/cdn/stream/vod0.ts".to_string()));
    // Without -f the format is found from the content (the URL has no .m3u8 extension).
    let ours = packets(FFFPROBE, &srv.url("/watch?channel=1"));
    assert_eq!(ours.0.len(), 200);
}

#[test]
fn concat_list_with_http_entries() {
    if !have_ffmpeg() {
        return;
    }
    let d = Dir::new("concat");
    encode(&d, "320x180", &["a.mp4"]);
    let srv = Server::serve_dir(&d.0, no_hook);
    d.write(
        "list.ffconcat",
        format!("ffconcat version 1.0\nfile '{}'\nfile '{}'\n", srv.url("/a.mp4"), srv.url("/a.mp4")),
    );
    // URLs in a list are "unsafe file names" unless `-safe 0` is given, as in ffmpeg.
    let o = run(FFFPROBE, &["-v", "error", &d.path("list.ffconcat")]);
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).contains("Unsafe file name 'http://"));
    let ours = packets_with(FFFPROBE, &["-safe", "0"], &d.path("list.ffconcat"));
    assert_eq!(ours.0.len(), 400);
    // The list itself can be served over HTTP, with entries relative to it.
    d.write("rel.ffconcat", "ffconcat version 1.0\nfile 'a.mp4'\nfile 'a.mp4'\n");
    let ours = packets(FFFPROBE, &srv.url("/rel.ffconcat"));
    assert_eq!(ours.0.len(), 400);
}

// ---------------------------------------------------------------------------------------------
// -fflags +discardcorrupt
// ---------------------------------------------------------------------------------------------

#[test]
fn discardcorrupt_drops_damaged_packets() {
    if !have_ffmpeg() {
        return;
    }
    let d = Dir::new("corrupt");
    encode(&d, "320x180", &["-f", "mpegts", "clean.ts"]);
    let clean = d.read("clean.ts");
    // Find the video PID (the one with the most packets) and damage the stream in three
    // places: lose transport packets twice, and flag one as erroneous.
    let mut counts = std::collections::HashMap::new();
    for p in clean.chunks_exact(188) {
        *counts.entry(((p[1] as u16 & 0x1F) << 8) | p[2] as u16).or_insert(0usize) += 1;
    }
    let (&vpid, &n) = counts.iter().max_by_key(|(_, c)| **c).unwrap();
    let pid_of = |p: &[u8]| ((p[1] as u16 & 0x1F) << 8) | p[2] as u16;
    let mut out = Vec::new();
    let mut seen = 0usize;
    for p in clean.chunks_exact(188) {
        let mut p = p.to_vec();
        if pid_of(&p) == vpid {
            seen += 1;
            let drop = (seen >= n / 4 && seen < n / 4 + 3) || (seen >= n / 2 && seen < n / 2 + 2);
            if drop {
                continue;
            }
            if seen == 3 * n / 4 {
                p[1] |= 0x80; // transport_error_indicator
            }
        }
        out.extend_from_slice(&p);
    }
    d.write("damaged.ts", &out);
    let f = d.path("damaged.ts");

    let clean_pk = packets(FFFPROBE, &d.path("clean.ts"));
    let keep = packets(FFFPROBE, &f);
    let discard = packets_with(FFFPROBE, &["-fflags", "+discardcorrupt"], &f);
    let off = packets_with(FFFPROBE, &["-fflags", "+genpts-discardcorrupt"], &f);
    assert_eq!(clean_pk.0.len(), 200);
    // Without the flag damaged frames are passed on; with it exactly the frames that span
    // a hole disappear (three holes here).
    assert_eq!(keep.0.len(), off.0.len());
    assert!(keep.0.len() >= 198, "{} packets kept by default", keep.0.len());
    let dropped = keep.0.len() - discard.0.len();
    assert!((1..=4).contains(&dropped), "{dropped} video packets dropped: {} -> {}", keep.0.len(), discard.0.len());
    // Audio is untouched.
    assert_eq!(discard.1.len(), clean_pk.1.len());
    // Every packet that is passed on with the flag is intact: it exists byte for byte
    // (same size, same timestamps) in the clean file.
    for p in &discard.0 {
        assert!(clean_pk.0.contains(p), "damaged packet survived -fflags +discardcorrupt: {p:?}");
    }
    assert!(keep.0.iter().any(|p| !clean_pk.0.contains(p)), "the damage should be visible without the flag");
    // ffmpeg drops the same number of packets.
    let theirs_keep = packets("ffprobe", &f);
    let theirs = packets_with("ffprobe", &["-fflags", "+discardcorrupt"], &f);
    let their_dropped = theirs_keep.0.len() as i64 - theirs.0.len() as i64;
    assert!((dropped as i64 - their_dropped).abs() <= 1, "we drop {dropped}, ffmpeg drops {their_dropped}");
    // A clean file loses nothing.
    assert_same_packets(
        &packets_with(FFFPROBE, &["-fflags", "+discardcorrupt"], &d.path("clean.ts")),
        &clean_pk,
        "clean file with discardcorrupt",
    );
    // And the CLI accepts it on a real transcode.
    fff(&["-fflags", "+discardcorrupt", "-err_detect", "ignore_err", "-i", &f, "-c", "copy", &d.path("fixed.ts")]);
    assert_eq!(packets("ffprobe", &d.path("fixed.ts")).0.len(), discard.0.len());
}
