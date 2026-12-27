//! Interoperability tests against the system `ffmpeg` / `ffprobe`. Every test skips
//! (passes trivially) when the tools are not installed.
use fffmpeg_core::h26x::{self, AvcConfig};
use fffmpeg_core::{CodecId, Demuxer, Error, Input, Muxer, Options, Output, Packet, Stream};
use fffmpeg_mp4::{remux, Mp4Demuxer, Mp4Muxer};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

const SRC: &str = "-f lavfi -i testsrc2=size=320x240:rate=30 -f lavfi -i sine=frequency=440:sample_rate=44100 -t 2";
const X264: &str = "-c:v libx264 -preset veryfast -bf 2 -g 30";

fn tools() -> bool {
    let ok = |bin: &str| Command::new(bin).arg("-version").output().map(|o| o.status.success()).unwrap_or(false);
    let have = ok("ffmpeg") && ok("ffprobe");
    if !have {
        eprintln!("ffmpeg / ffprobe not found: skipping");
    }
    have
}

/// Unique temporary directory, removed on drop.
struct Tmp(PathBuf);

impl Tmp {
    fn new(tag: &str) -> Tmp {
        static N: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "fffmpeg-mp4-{}-{}-{}",
            std::process::id(),
            tag,
            N.fetch_add(1, Ordering::SeqCst)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Tmp(dir)
    }
    fn path(&self, name: &str) -> String {
        self.0.join(name).to_str().unwrap().to_string()
    }
}

impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn ffmpeg(args: &[&str]) -> bool {
    let out = Command::new("ffmpeg").args(["-hide_banner", "-loglevel", "error", "-y"]).args(args).output().unwrap();
    out.status.success()
}

/// Encode the standard test source. `None` when the encoder is not available.
fn generate(tmp: &Tmp, name: &str, args: &str) -> Option<String> {
    let path = tmp.path(name);
    let mut all: Vec<&str> = SRC.split_whitespace().collect();
    all.extend(args.split_whitespace());
    all.push(&path);
    if ffmpeg(&all) {
        Some(path)
    } else {
        eprintln!("could not generate {name} ({args}): skipping this case");
        None
    }
}

fn adler32(d: &[u8]) -> u32 {
    let (mut a, mut b) = (1u32, 0u32);
    for chunk in d.chunks(5552) {
        for &x in chunk {
            a += x as u32;
            b += a;
        }
        a %= 65521;
        b %= 65521;
    }
    (b << 16) | a
}

#[derive(Clone, Debug, PartialEq)]
struct Pk {
    stream: usize,
    pts: Option<i64>,
    dts: Option<i64>,
    duration: Option<i64>,
    size: usize,
    key: bool,
    hash: u32,
}

fn read_all(d: &mut Mp4Demuxer) -> Vec<Packet> {
    let mut v = Vec::new();
    loop {
        match d.read_packet() {
            Ok(p) => v.push(p),
            Err(Error::Eof) => break,
            Err(e) => panic!("read_packet: {e}"),
        }
    }
    v
}

fn to_pk(p: &Packet) -> Pk {
    Pk {
        stream: p.stream_index,
        pts: p.pts,
        dts: p.dts,
        duration: Some(p.duration),
        size: p.data.len(),
        key: p.key,
        hash: adler32(&p.data),
    }
}

fn ours(path: &str) -> (Vec<Stream>, Vec<Pk>) {
    let mut d = Mp4Demuxer::new(Input::open(path).unwrap(), &Options::new()).unwrap();
    let pk = read_all(&mut d).iter().map(to_pk).collect();
    (d.streams().to_vec(), pk)
}

fn compact(args: &[&str]) -> Vec<BTreeMap<String, String>> {
    let out = Command::new("ffprobe").args(["-v", "error"]).args(args).output().unwrap();
    assert!(out.status.success(), "ffprobe failed: {}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .map(|l| {
            l.split('|').filter_map(|kv| kv.split_once('=')).map(|(k, v)| (k.to_string(), v.to_string())).collect()
        })
        .collect()
}

fn ffprobe_packets(path: &str) -> Vec<Pk> {
    let rows = compact(&[
        "-show_packets",
        "-show_data_hash",
        "adler32",
        "-show_entries",
        "packet=stream_index,pts,dts,duration,size,flags,data_hash",
        "-of",
        "compact=nk=0:p=0",
        path,
    ]);
    rows.iter()
        .filter(|r| r.contains_key("stream_index"))
        .map(|r| Pk {
            stream: r["stream_index"].parse().unwrap(),
            pts: r.get("pts").and_then(|v| v.parse().ok()),
            dts: r.get("dts").and_then(|v| v.parse().ok()),
            duration: r.get("duration").and_then(|v| v.parse().ok()),
            size: r["size"].parse().unwrap(),
            key: r["flags"].starts_with('K'),
            hash: u32::from_str_radix(r["data_hash"].trim_start_matches("adler32:"), 16).unwrap(),
        })
        .collect()
}

fn ffprobe_streams(path: &str) -> Vec<BTreeMap<String, String>> {
    compact(&[
        "-show_streams",
        "-show_data_hash",
        "adler32",
        "-show_entries",
        "stream=index,codec_name,codec_type,time_base,start_pts,duration_ts,nb_frames,avg_frame_rate,extradata_hash,width,height,sample_rate,channels,pix_fmt,profile,level",
        "-of",
        "compact=nk=0:p=0",
        path,
    ])
    .into_iter()
    .filter(|r| r.contains_key("index"))
    .collect()
}

fn per_stream(p: &[Pk]) -> BTreeMap<usize, Vec<Pk>> {
    let mut m: BTreeMap<usize, Vec<Pk>> = BTreeMap::new();
    for x in p {
        m.entry(x.stream).or_default().push(x.clone());
    }
    m
}

/// Packets with times relative to the second packet of their stream. The first packet
/// keeps only its composition offset: a track that starts late in a fragmented file has
/// its first sample moved to zero.
fn relative(p: &[Pk]) -> Vec<Pk> {
    let mut base: BTreeMap<usize, (usize, i64)> = BTreeMap::new();
    let mut out = Vec::with_capacity(p.len());
    for x in p {
        let e = base.entry(x.stream).or_insert((0, 0));
        e.0 += 1;
        let mut y = x.clone();
        let dts = x.dts.unwrap_or(0);
        if e.0 == 1 {
            y.pts = x.pts.map(|v| v - dts);
            y.dts = Some(0);
        } else {
            if e.0 == 2 {
                e.1 = dts;
            }
            y.pts = x.pts.map(|v| v - e.1);
            y.dts = x.dts.map(|v| v - e.1);
        }
        out.push(y);
    }
    out
}

/// Compare packet lists. `strict`: same global order and durations; otherwise per stream,
/// ignoring durations (ffmpeg runs parsers on some codecs which changes both).
fn assert_packets(what: &str, got: &[Pk], want: &[Pk], strict: bool) {
    if strict {
        assert_eq!(got.len(), want.len(), "{what}: packet count");
        for (i, (a, b)) in got.iter().zip(want).enumerate() {
            let mut a = a.clone();
            if b.duration.is_none() {
                a.duration = None;
            }
            assert_eq!(&a, b, "{what}: packet {i}");
        }
        return;
    }
    let (g, w) = (per_stream(got), per_stream(want));
    assert_eq!(g.keys().collect::<Vec<_>>(), w.keys().collect::<Vec<_>>(), "{what}: streams");
    for (s, a) in &g {
        let b = &w[s];
        assert_eq!(a.len(), b.len(), "{what}: stream {s} packet count");
        // A track that starts late is placed by an edit in milliseconds (the movie time
        // scale ffmpeg uses), so the whole stream may sit a fraction of that off.
        let off = match (a.first().and_then(|p| p.dts), b.first().and_then(|p| p.dts)) {
            (Some(x), Some(y)) if (x - y).abs() <= 96 => x - y,
            _ => 0,
        };
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            let strip = |p: &Pk, off: i64| Pk {
                duration: None,
                pts: p.pts.map(|v| v - off),
                dts: p.dts.map(|v| v - off),
                ..p.clone()
            };
            assert_eq!(strip(x, off), strip(y, 0), "{what}: stream {s} packet {i}");
        }
    }
}

/// Demux with our code and compare against ffprobe, packets and stream parameters.
fn check_demux(path: &str, strict: bool) {
    let (streams, got) = ours(path);
    let want = ffprobe_packets(path);
    assert!(!want.is_empty(), "{path}: ffprobe found no packets");
    assert_packets(path, &got, &want, strict);
    let info = ffprobe_streams(path);
    assert_eq!(streams.len(), info.len(), "{path}: stream count");
    for (st, fi) in streams.iter().zip(&info) {
        let what = format!("{path} stream {}", st.index);
        assert_eq!(st.params.codec_id.name(), fi["codec_name"], "{what}");
        assert_eq!(format!("{}/{}", st.time_base.num, st.time_base.den), fi["time_base"], "{what}");
        // (for hybrid fragmented files ffprobe only counts what the moov describes)
        let fragmented = std::fs::read(path).unwrap().windows(4).any(|w| w == b"moof");
        if let (Ok(n), false) = (fi["nb_frames"].parse::<u64>(), fragmented) {
            assert_eq!(st.nb_frames, Some(n), "{what} nb_frames");
        }
        // (with a sidx ffmpeg takes the duration from it, composition offset included)
        let has_sidx = std::fs::read(path).unwrap().windows(4).any(|w| w == b"sidx");
        if let (Ok(d), true) = (fi["duration_ts"].parse::<i64>(), strict && !has_sidx) {
            assert_eq!(st.duration, Some(d), "{what} duration");
        }
        if let Ok(s) = fi["start_pts"].parse::<i64>() {
            assert_eq!(st.start_time, Some(s), "{what} start");
        }
        if let Some(h) = fi.get("extradata_hash") {
            let h = u32::from_str_radix(h.trim_start_matches("adler32:"), 16).unwrap();
            assert_eq!(adler32(&st.params.extradata), h, "{what} extradata");
        }
        if st.params.is_video() {
            assert_eq!(st.params.width.to_string(), fi["width"], "{what}");
            assert_eq!(st.params.height.to_string(), fi["height"], "{what}");
            assert_eq!(
                format!("{}/{}", st.params.frame_rate.num, st.params.frame_rate.den),
                fi["avg_frame_rate"],
                "{what}"
            );
        }
        if st.params.is_audio() {
            assert_eq!(st.params.sample_rate.to_string(), fi["sample_rate"], "{what}");
            assert_eq!(st.params.channels.to_string(), fi["channels"], "{what}");
        }
    }
}

fn decode_errors(path: &str) -> String {
    let out = Command::new("ffmpeg").args(["-v", "error", "-i", path, "-f", "null", "-"]).output().unwrap();
    String::from_utf8_lossy(&out.stderr).into_owned()
}

fn framemd5(path: &str, stream: usize) -> String {
    let map = format!("0:{stream}");
    let out =
        Command::new("ffmpeg").args(["-v", "error", "-i", path, "-map", &map, "-f", "framemd5", "-"]).output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    String::from_utf8_lossy(&out.stdout).lines().filter(|l| !l.starts_with('#')).collect::<Vec<_>>().join("\n")
}

fn remux_file(src: &str, dst: &str, opts: &[(&str, &str)]) {
    let mut o = Options::new();
    for (k, v) in opts {
        o.set(*k, *v);
    }
    remux(Input::open(src).unwrap(), Output::create(dst).unwrap(), &o)
        .unwrap_or_else(|e| panic!("remux {src} → {dst}: {e}"));
}

/// Remux through our muxer and make sure ffmpeg sees the very same stream.
fn check_remux(tmp: &Tmp, src: &str, tag: &str, opts: &[(&str, &str)], compare_decoded: bool) -> String {
    let ext = src.rsplit('.').next().unwrap();
    let dst = tmp.path(&format!("remux-{tag}.{ext}"));
    remux_file(src, &dst, opts);
    let what = format!("{src} → {tag}");
    assert_eq!(decode_errors(&dst), "", "{what}: ffmpeg reported errors");
    // Fragments without `delay_moov` carry no edit list: like ffmpeg, the muxer moves the
    // whole file so that its first packet starts at zero. Compare such files relative to
    // each stream's own time line.
    let shifted = opts.iter().any(|(k, v)| *k == "frag_duration" || (*k == "movflags" && v.contains("frag")));
    let norm = |p: Vec<Pk>| if shifted { relative(&p) } else { p };
    // ffprobe must see identical packets (timestamps, flags, payload) in both files...
    assert_packets(&what, &norm(ffprobe_packets(&dst)), &norm(ffprobe_packets(src)), false);
    // ...and so must we.
    let (s1, p1) = ours(src);
    let (s2, p2) = ours(&dst);
    assert_packets(&format!("{what} (own demuxer)"), &norm(p2), &norm(p1), false);
    for (a, b) in s1.iter().zip(&s2) {
        assert_eq!(a.params.codec_id, b.params.codec_id, "{what}");
        assert_eq!(a.params.extradata, b.params.extradata, "{what}: extradata of stream {}", a.index);
        assert_eq!(a.time_base, b.time_base, "{what}");
        assert_eq!(
            (a.params.width, a.params.height, a.params.sample_rate, a.params.channels),
            (b.params.width, b.params.height, b.params.sample_rate, b.params.channels)
        );
    }
    if compare_decoded {
        for s in 0..s1.len() {
            assert!(framemd5(src, s) == framemd5(&dst, s), "{what}: decoded frames of stream {s} differ");
        }
    }
    dst
}

const FRAG_MODES: [(&str, &[(&str, &str)]); 4] = [
    ("frag", &[("movflags", "frag_keyframe+empty_moov")]),
    ("fragbase", &[("movflags", "frag_keyframe+empty_moov+default_base_moof")]),
    ("fragsep", &[("movflags", "frag_keyframe+separate_moof")]),
    ("fragdur", &[("frag_duration", "400000")]),
];

fn check_all_modes(tmp: &Tmp, src: &str) {
    check_remux(tmp, src, "plain", &[], true);
    let fast = check_remux(tmp, src, "faststart", &[("movflags", "+faststart")], true);
    let data = std::fs::read(&fast).unwrap();
    let find = |tag: &[u8]| data.windows(4).position(|w| w == tag).unwrap();
    assert!(find(b"moov") < find(b"mdat"), "faststart must put moov first");
    for (tag, opts) in FRAG_MODES {
        check_remux(tmp, src, tag, opts, false);
    }
}

#[test]
fn h264_aac_progressive() {
    if !tools() {
        return;
    }
    let tmp = Tmp::new("h264");
    let Some(src) = generate(&tmp, "a.mp4", &format!("{X264} -c:a aac")) else { return };
    check_demux(&src, true);
    check_all_modes(&tmp, &src);
    // moov-first input also works without seeking
    let Some(fast) = generate(&tmp, "fast.mp4", &format!("{X264} -c:a aac -movflags +faststart")) else { return };
    check_demux(&fast, true);
    let (_, seekable) = ours(&fast);
    let file = std::fs::File::open(&fast).unwrap();
    let mut piped = Mp4Demuxer::new(Input::from_reader(Box::new(file), "pipe:0"), &Options::new()).unwrap();
    let from_pipe: Vec<Pk> = read_all(&mut piped).iter().map(to_pk).collect();
    assert_packets("faststart through a pipe", &from_pipe, &seekable, false);
    // moov-last cannot work on a pipe: clear error, no panic
    let file = std::fs::File::open(&src).unwrap();
    let err = Mp4Demuxer::new(Input::from_reader(Box::new(file), "pipe:0"), &Options::new()).err().expect("must fail");
    assert!(err.to_string().contains("seekable"), "{err}");
}

#[test]
fn fragmented_inputs() {
    if !tools() {
        return;
    }
    let tmp = Tmp::new("frag");
    for (name, flags) in [
        ("f1.mp4", "frag_keyframe+empty_moov"),
        ("f2.mp4", "frag_keyframe+empty_moov+default_base_moof+separate_moof"),
        ("f3.mp4", "frag_keyframe+empty_moov+negative_cts_offsets"),
        ("f4.mp4", "frag_keyframe"),
        ("f5.mp4", "dash"),
        ("f6.mp4", "negative_cts_offsets"),
    ] {
        let Some(src) = generate(&tmp, name, &format!("{X264} -c:a aac -movflags {flags}")) else { continue };
        check_demux(&src, true);
        check_remux(&tmp, &src, &format!("{name}-plain"), &[], false);
        check_remux(
            &tmp,
            &src,
            &format!("{name}-frag"),
            &[("movflags", "frag_keyframe+empty_moov+default_base_moof")],
            false,
        );
        // fragmented files stream through pipes
        if flags.contains("empty_moov") {
            let (_, seekable) = ours(&src);
            let file = std::fs::File::open(&src).unwrap();
            let mut piped = Mp4Demuxer::new(Input::from_reader(Box::new(file), "pipe:0"), &Options::new()).unwrap();
            let from_pipe: Vec<Pk> = read_all(&mut piped).iter().map(to_pk).collect();
            assert_packets("fragments through a pipe", &from_pipe, &seekable, false);
        }
    }
}

#[test]
fn pcm_mov_and_m4a() {
    if !tools() {
        return;
    }
    let tmp = Tmp::new("pcm");
    for (name, args) in [
        ("s16.mov", format!("{X264} -c:a pcm_s16le")),
        ("s24.mov", "-c:v mjpeg -c:a pcm_s24be".to_string()),
        ("f32.mov", "-vn -c:a pcm_f32le -ac 2".to_string()),
        ("s32.mov", "-vn -c:a pcm_s32le".to_string()),
        ("f64.mov", "-vn -c:a pcm_f64be".to_string()),
        ("ulaw.mov", "-vn -c:a pcm_mulaw".to_string()),
        ("ipcm.mp4", "-vn -c:a pcm_s16le".to_string()),
        ("ipcm24.mp4", "-vn -c:a pcm_s24le -ac 2".to_string()),
        ("a.m4a", "-vn -c:a aac".to_string()),
    ] {
        let Some(src) = generate(&tmp, name, &args) else { continue };
        check_demux(&src, true);
        check_remux(&tmp, &src, &format!("{name}-plain"), &[], true);
        check_remux(&tmp, &src, &format!("{name}-fast"), &[("movflags", "+faststart")], true);
        check_remux(&tmp, &src, &format!("{name}-frag"), &[("movflags", "frag_keyframe+empty_moov")], false);
    }
    // brands follow the file extension
    let Some(src) = generate(&tmp, "b.m4a", "-vn -c:a aac") else { return };
    let dst = tmp.path("brand.m4a");
    remux_file(&src, &dst, &[]);
    assert_eq!(&std::fs::read(&dst).unwrap()[8..12], b"M4A ");
    let Some(src) = generate(&tmp, "b.mov", "-vn -c:a pcm_s16le") else { return };
    let dst = tmp.path("brand.mov");
    remux_file(&src, &dst, &[]);
    assert_eq!(&std::fs::read(&dst).unwrap()[8..12], b"qt  ");
}

#[test]
fn other_codecs() {
    if !tools() {
        return;
    }
    let tmp = Tmp::new("codecs");
    // (file, encoder args, strict comparison possible?)
    for (name, args, strict) in [
        ("hevc.mp4", "-c:v libx265 -x265-params log-level=none -tag:v hvc1 -c:a aac", true),
        ("hevc_vt.mp4", "-c:v hevc_videotoolbox -c:a aac", true),
        ("vp9flac.mp4", "-c:v libvpx-vp9 -cpu-used 8 -deadline realtime -c:a flac -strict -2", true),
        ("opus.mp4", "-c:v libx264 -preset veryfast -c:a libopus -ar 48000", true),
        ("av1.mp4", "-c:v libsvtav1 -preset 12 -c:a aac", true),
        ("prores.mov", "-c:v prores_ks -c:a alac", true),
        ("alac.m4a", "-vn -c:a alac", true),
        ("mpeg4.mp4", "-c:v mpeg4 -c:a aac", true),
        ("mjpeg.mov", "-c:v mjpeg -c:a aac", true),
        ("delayed.mp4", "-c:v libx264 -preset veryfast -vf setpts=PTS+1/TB -c:a aac", true),
        // ffmpeg runs parsers on these: order / durations of ffprobe's packets differ
        ("ac3.mp4", "-c:v libx264 -preset veryfast -c:a ac3", false),
        ("eac3.mp4", "-c:v libx264 -preset veryfast -c:a eac3", false),
        ("mp3.mp4", "-c:v libx264 -preset veryfast -c:a libmp3lame", false),
    ] {
        let Some(src) = generate(&tmp, name, args) else { continue };
        // A file ffmpeg cannot decode right after writing it says nothing about the muxer.
        let broken = decode_errors(&src);
        if !broken.is_empty() {
            eprintln!("{name}: ffmpeg's own file is damaged, skipping: {broken}");
            continue;
        }
        check_demux(&src, strict);
        check_remux(&tmp, &src, &format!("{name}-plain"), &[], true);
        check_remux(
            &tmp,
            &src,
            &format!("{name}-frag"),
            &[("movflags", "frag_keyframe+empty_moov+default_base_moof")],
            false,
        );
    }
}

/// VPS / SPS / PPS stored in an hvcC record (other arrays, e.g. SEI, are left out).
fn hvcc_nals(c: &[u8]) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut p = 23;
    for _ in 0..c[22] {
        let ty = c[p] & 0x3f;
        let n = u16::from_be_bytes([c[p + 1], c[p + 2]]);
        p += 3;
        for _ in 0..n {
            let len = u16::from_be_bytes([c[p], c[p + 1]]) as usize;
            if (32..=34).contains(&ty) {
                out.push(c[p + 2..p + 2 + len].to_vec());
            }
            p += 2 + len;
        }
    }
    out
}

/// Feed the muxer what a raw Annex B elementary stream reader would produce.
fn mux_annexb(src: &str, dst: &str, opts: &[(&str, &str)], extradata_in_band: bool) {
    let mut d = Mp4Demuxer::new(Input::open(src).unwrap(), &Options::new()).unwrap();
    let mut streams = d.streams().to_vec();
    let v = streams.iter().position(|s| s.params.is_video()).unwrap();
    let hevc = streams[v].params.codec_id == CodecId::Hevc;
    let sets: Vec<Vec<u8>> = if hevc {
        hvcc_nals(&streams[v].params.extradata)
    } else {
        let c = AvcConfig::parse(&streams[v].params.extradata).unwrap();
        c.sps.into_iter().chain(c.pps).collect()
    };
    let mut annexb_sets = Vec::new();
    for s in &sets {
        annexb_sets.extend_from_slice(&[0, 0, 0, 1]);
        annexb_sets.extend_from_slice(s);
    }
    streams[v].params.extradata = if extradata_in_band { Vec::new() } else { annexb_sets.clone() };
    streams[v].params.width = 0;
    streams[v].params.height = 0;
    streams[v].params.codec_tag = 0;
    let mut o = Options::new();
    for (k, val) in opts {
        o.set(*k, *val);
    }
    let mut m = Mp4Muxer::new(Output::create(dst).unwrap(), &o).unwrap();
    m.write_header(&streams, d.metadata()).unwrap();
    for mut p in read_all(&mut d) {
        if p.stream_index == v {
            let mut data = if p.key && extradata_in_band { annexb_sets.clone() } else { Vec::new() };
            data.extend_from_slice(&h26x::length_prefixed_to_annexb(&p.data, 4).unwrap());
            p.data = data;
        }
        m.write_packet(&p).unwrap();
    }
    m.write_trailer().unwrap();
}

#[test]
fn annexb_h264_and_hevc_are_converted() {
    if !tools() {
        return;
    }
    let tmp = Tmp::new("annexb");
    for (name, args) in [
        ("h264.mp4", format!("{X264} -c:a aac")),
        ("hevc.mp4", "-c:v libx265 -x265-params log-level=none -tag:v hvc1 -c:a aac".to_string()),
        ("hevc_vt.mp4", "-c:v hevc_videotoolbox -tag:v hvc1 -c:a aac".to_string()),
        ("h264_422.mp4", "-c:v libx264 -preset veryfast -pix_fmt yuv422p10le -c:a aac".to_string()),
    ] {
        let Some(src) = generate(&tmp, name, &args) else { continue };
        for (tag, opts, in_band) in [
            ("inband", &[][..], true),
            ("extradata", &[][..], false),
            ("frag", &[("movflags", "frag_keyframe+empty_moov")][..], true),
        ] {
            let dst = tmp.path(&format!("{tag}-{name}"));
            mux_annexb(&src, &dst, opts, in_band);
            let what = format!("{name} {tag}");
            assert_eq!(decode_errors(&dst), "", "{what}");
            let (s1, p1) = ours(&src);
            let (s2, p2) = ours(&dst);
            // Parameter sets moved into the configuration record, samples are identical to
            // what ffmpeg's own muxer stored.
            if tag == "frag" {
                assert_packets(&what, &relative(&p2), &relative(&p1), false);
            } else {
                assert_packets(&what, &p2, &p1, false);
            }
            let (a, b) = (&s1[0].params, &s2[0].params);
            assert_eq!((a.width, a.height), (b.width, b.height), "{what}: dimensions from the SPS");
            if a.codec_id == CodecId::H264 {
                assert_eq!(a.extradata, b.extradata, "{what}: avcC must match ffmpeg's byte for byte");
            } else {
                assert_eq!(hvcc_nals(&a.extradata), hvcc_nals(&b.extradata), "{what}: hvcC parameter sets");
                // general profile / tier / level, chroma format and bit depths
                assert_eq!(a.extradata[1..13], b.extradata[1..13], "{what}: hvcC profile_tier_level");
                assert_eq!(a.extradata[16..19], b.extradata[16..19], "{what}: hvcC chroma / depth");
            }
            let (f1, f2) = (ffprobe_streams(&src), ffprobe_streams(&dst));
            for key in ["codec_name", "profile", "level", "pix_fmt", "width", "height"] {
                assert_eq!(f1[0][key], f2[0][key], "{what}: {key}");
            }
            if tag != "frag" {
                assert!(framemd5(&src, 0) == framemd5(&dst, 0), "{what}: decoded video differs");
            }
        }
    }
}

#[test]
fn av1_config_is_built_from_the_sequence_header() {
    if !tools() {
        return;
    }
    let tmp = Tmp::new("av1");
    let Some(src) = generate(&tmp, "av1.mp4", "-c:v libsvtav1 -preset 12 -an") else { return };
    let mut d = Mp4Demuxer::new(Input::open(&src).unwrap(), &Options::new()).unwrap();
    let mut streams = d.streams().to_vec();
    let original = std::mem::take(&mut streams[0].params.extradata);
    assert_eq!(original[0], 0x81);
    streams[0].params.width = 0;
    streams[0].params.height = 0;
    let dst = tmp.path("rebuilt.mp4");
    let mut m = Mp4Muxer::new(Output::create(&dst).unwrap(), &Options::new()).unwrap();
    m.write_header(&streams, d.metadata()).unwrap();
    let packets = read_all(&mut d);
    for p in &packets {
        // a temporal delimiter in front, as raw OBU streams have it
        let mut q = p.clone();
        q.data = [&[0x12u8, 0x00][..], &p.data].concat();
        m.write_packet(&q).unwrap();
    }
    m.write_trailer().unwrap();
    assert_eq!(decode_errors(&dst), "");
    let (s2, p2) = ours(&dst);
    // Same profile / level / chroma flags as the record ffmpeg wrote, followed by the
    // sequence header OBU exactly as it appears in the stream.
    let built = &s2[0].params.extradata;
    assert_eq!(built[..4], original[..4], "av1C header");
    let first = &packets[0].data;
    assert_eq!(first[0] >> 3 & 0xf, 1, "stream starts with a sequence header");
    let obu_len = 2 + first[1] as usize;
    assert_eq!(built[4..], first[..obu_len], "av1C configOBUs");
    assert_eq!((s2[0].params.width, s2[0].params.height), (320, 240));
    assert_packets("av1", &p2, &packets.iter().map(to_pk).collect::<Vec<_>>(), false);
    assert!(framemd5(&src, 0) == framemd5(&dst, 0));
}

#[test]
fn metadata_chapters_cover_rotation_with_ffmpeg() {
    if !tools() {
        return;
    }
    let tmp = Tmp::new("meta");
    let Some(base) = generate(&tmp, "base.mp4", &format!("{X264} -c:a aac")) else { return };
    // --- files written by ffmpeg, read by us ---
    let ffmeta = tmp.path("meta.txt");
    std::fs::write(&ffmeta, ";FFMETADATA1\ntitle=Chaptered\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=700\ntitle=Intro\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=700\nEND=2000\ntitle=Main Part\n").unwrap();
    let chap = tmp.path("chap.mp4");
    assert!(ffmpeg(&[
        "-i",
        &base,
        "-i",
        &ffmeta,
        "-map_metadata",
        "1",
        "-c",
        "copy",
        "-metadata",
        "artist=Someone",
        "-metadata",
        "track=3/9",
        "-metadata",
        "genre=Rock",
        "-metadata:s:a",
        "language=tur",
        &chap
    ]));
    let d = Mp4Demuxer::new(Input::open(&chap).unwrap(), &Options::new()).unwrap();
    assert_eq!(d.metadata().get("title"), Some("Chaptered"));
    assert_eq!(d.metadata().get("artist"), Some("Someone"));
    assert_eq!(d.metadata().get("track"), Some("3/9"));
    assert_eq!(d.metadata().get("genre"), Some("Rock"));
    assert_eq!(d.metadata().get("major_brand"), Some("isom"));
    let c = d.chapters();
    assert_eq!(c.len(), 2);
    assert_eq!((c[0].start_us, c[0].end_us, c[0].title.as_str()), (0, 700_000, "Intro"));
    assert_eq!((c[1].start_us, c[1].title.as_str()), (700_000, "Main Part"));
    assert_eq!(c[1].end_us, d.duration().unwrap());
    // the chapter text track is a data stream, as in ffprobe
    assert_eq!(d.streams().len(), 3);
    assert_eq!(d.streams()[2].params.codec_id, CodecId::BinData);
    assert_eq!(d.streams()[2].language(), Some("eng"));
    assert_eq!(d.streams()[1].language(), Some("tur"));

    let rotated = tmp.path("rot.mp4");
    assert!(ffmpeg(&["-display_rotation", "90", "-i", &base, "-c", "copy", &rotated]));
    let d = Mp4Demuxer::new(Input::open(&rotated).unwrap(), &Options::new()).unwrap();
    assert_eq!(d.streams()[0].metadata.get("rotate"), Some("270"));

    let png = tmp.path("cover.png");
    assert!(ffmpeg(&["-f", "lavfi", "-i", "testsrc2=size=64x48", "-frames:v", "1", &png]));
    let audio = tmp.path("a.m4a");
    assert!(ffmpeg(&["-i", &base, "-vn", "-c", "copy", &audio]));
    let covered = tmp.path("cover.m4a");
    assert!(ffmpeg(&[
        "-i",
        &audio,
        "-i",
        &png,
        "-map",
        "0",
        "-map",
        "1",
        "-c",
        "copy",
        "-disposition:v",
        "attached_pic",
        &covered
    ]));
    let mut d = Mp4Demuxer::new(Input::open(&covered).unwrap(), &Options::new()).unwrap();
    assert_eq!(d.streams().len(), 2);
    let pic = &d.streams()[1];
    assert!(pic.disposition.attached_pic);
    assert_eq!((pic.params.codec_id, pic.params.width, pic.params.height), (CodecId::Png, 64, 48));
    let pic_index = pic.index;
    let packets = read_all(&mut d);
    let pic_packets: Vec<&Packet> = packets.iter().filter(|p| p.stream_index == pic_index).collect();
    assert_eq!(pic_packets.len(), 1);
    assert_eq!(pic_packets[0].data, std::fs::read(&png).unwrap());

    // --- files written by us, read by ffprobe ---
    for (tag, opts) in [("plain", &[][..]), ("frag", &[("movflags", "frag_keyframe+empty_moov")][..])] {
        let out = tmp.path(&format!("ours-{tag}.mp4"));
        remux_file(&chap, &out, opts);
        let tags = compact(&["-show_entries", "format_tags", "-of", "compact=nk=0:p=0", &out]);
        let t = &tags[0];
        assert_eq!(t["tag:title"], "Chaptered", "{tag}");
        assert_eq!(t["tag:artist"], "Someone");
        assert_eq!(t["tag:track"], "3/9");
        assert_eq!(t["tag:genre"], "Rock");
        let chapters = compact(&["-show_chapters", "-of", "compact=nk=0:p=0", &out]);
        assert_eq!(chapters.len(), 2, "{tag}");
        assert_eq!(chapters[0]["tag:title"], "Intro");
        assert_eq!(chapters[1]["start_time"], "0.700000");
        assert_eq!(chapters[1]["tag:title"], "Main Part");
        let st = compact(&["-show_entries", "stream=index:stream_tags=language", "-of", "compact=nk=0:p=0", &out]);
        assert_eq!(st[1]["tag:language"], "tur", "{tag}");

        let out = tmp.path(&format!("ours-rot-{tag}.mp4"));
        remux_file(&rotated, &out, opts);
        let side = compact(&[
            "-select_streams",
            "v",
            "-show_entries",
            "stream_side_data=rotation",
            "-of",
            "compact=nk=0:p=0",
            &out,
        ]);
        assert!(side.iter().any(|r| r.values().any(|v| v == "90")), "{tag}: rotation lost: {side:?}");

        let out = tmp.path(&format!("ours-cover-{tag}.m4a"));
        remux_file(&covered, &out, opts);
        let st = compact(&[
            "-show_entries",
            "stream=index,codec_name:stream_disposition=attached_pic",
            "-of",
            "compact=nk=0:p=0",
            &out,
        ]);
        assert_eq!(st.len(), 2, "{tag}");
        assert_eq!((st[1]["codec_name"].as_str(), st[1]["disposition:attached_pic"].as_str()), ("png", "1"), "{tag}");
        assert_eq!(decode_errors(&out), "");
    }
}

#[test]
fn subtitles_with_ffmpeg() {
    if !tools() {
        return;
    }
    let tmp = Tmp::new("subs");
    let Some(base) = generate(&tmp, "base.mp4", &format!("{X264} -c:a aac")) else { return };
    let srt = tmp.path("s.srt");
    std::fs::write(&srt, "1\n00:00:00,200 --> 00:00:00,700\nHello world\n\n2\n00:00:01,000 --> 00:00:01,500\nSecond line\n\n3\n00:00:01,500 --> 00:00:01,900\nThird\n").unwrap();
    let src = tmp.path("sub.mp4");
    assert!(ffmpeg(&[
        "-i",
        &base,
        "-i",
        &srt,
        "-c:v",
        "copy",
        "-c:a",
        "copy",
        "-c:s",
        "mov_text",
        "-metadata:s:s",
        "language=eng",
        &src
    ]));
    check_demux(&src, true);
    for (tag, opts) in [("plain", &[][..]), ("frag", &[("movflags", "frag_keyframe+empty_moov")][..])] {
        let dst = tmp.path(&format!("out-{tag}.mp4"));
        remux_file(&src, &dst, opts);
        assert_eq!(decode_errors(&dst), "", "{tag}");
        let text = |f: &str| {
            let out = Command::new("ffmpeg")
                .args(["-v", "error", "-i", f, "-map", "0:s:0", "-f", "srt", "-"])
                .output()
                .unwrap();
            String::from_utf8_lossy(&out.stdout).into_owned()
        };
        let want = text(&src);
        assert!(want.contains("Second line"));
        if tag == "frag" {
            // Fragments start at zero (the video's first decode time moves everything).
            let lines = |s: &str| s.lines().filter(|l| !l.contains("-->")).map(str::to_string).collect::<Vec<_>>();
            assert_eq!(lines(&text(&dst)), lines(&want), "{tag}: subtitle text as ffmpeg decodes it");
        } else {
            assert_eq!(text(&dst), want, "{tag}: subtitles as ffmpeg decodes them");
        }
        let st = compact(&[
            "-show_entries",
            "stream=index,codec_name:stream_tags=language",
            "-of",
            "compact=nk=0:p=0",
            &dst,
        ]);
        assert_eq!((st[2]["codec_name"].as_str(), st[2]["tag:language"].as_str()), ("mov_text", "eng"), "{tag}");
    }
}

#[test]
fn seeking_lands_on_key_frames() {
    if !tools() {
        return;
    }
    let tmp = Tmp::new("seek");
    for flags in ["", "-movflags frag_keyframe+empty_moov"] {
        let Some(src) = generate(&tmp, "s.mp4", &format!("{X264} -c:a aac {flags}")) else { return };
        let mut d = Mp4Demuxer::new(Input::open(&src).unwrap(), &Options::new()).unwrap();
        let all = read_all(&mut d);
        let tb = d.streams()[0].time_base;
        let us = |p: &Packet| (p.pts.unwrap() as i128 * 1_000_000 * tb.num as i128 / tb.den as i128) as i64;
        let keys: Vec<i64> = all.iter().filter(|p| p.stream_index == 0 && p.key).map(us).collect();
        assert!(keys.len() >= 2, "need several key frames");
        for target in [0i64, 400_000, 999_999, 1_000_000, 1_700_000, 10_000_000] {
            d.seek(target).unwrap();
            let want = keys.iter().copied().filter(|k| *k <= target).max().unwrap_or(keys[0]);
            let first = loop {
                let p = d.read_packet().unwrap();
                if p.stream_index == 0 {
                    break p;
                }
            };
            assert!(first.key);
            assert_eq!(us(&first), want, "seek to {target}");
        }
    }
}

#[test]
fn damaged_ffmpeg_files_never_panic() {
    if !tools() {
        return;
    }
    let tmp = Tmp::new("fuzz");
    let src = "-f lavfi -i testsrc2=size=64x48:rate=10 -f lavfi -i sine=frequency=440:sample_rate=8000";
    for (name, args) in [
        ("q.mov", "-t 1 -c:v mjpeg -c:a pcm_s24le -metadata title=T"),
        ("a.mov", "-t 1 -c:v libx264 -bf 2 -c:a aac"),
        ("f.mp4", "-t 1 -c:v libx264 -bf 2 -c:a aac -movflags frag_keyframe+empty_moov+default_base_moof -frag_duration 200000"),
        ("l.m4a", "-t 1 -vn -c:a alac -metadata artist=A -metadata track=1/2"),
        ("o.mp4", "-t 1 -vn -c:a flac -strict -2"),
    ] {
        let path = tmp.path(name);
        let mut all: Vec<&str> = src.split_whitespace().collect();
        all.extend(args.split_whitespace());
        all.push(&path);
        if !ffmpeg(&all) {
            continue;
        }
        let data = std::fs::read(&path).unwrap();
        let read = |bytes: Vec<u8>| {
            if let Ok(mut d) = Mp4Demuxer::new(Input::from_memory(bytes, "m"), &Options::new()) {
                let mut n = 0;
                while d.read_packet().is_ok() {
                    n += 1;
                    assert!(n < 1_000_000);
                }
                let _ = d.seek(300_000);
                let _ = d.read_packet();
                let _ = (d.duration(), d.chapters().len(), d.metadata().len());
            }
        };
        for cut in (0..data.len()).step_by((data.len() / 400).max(1)) {
            read(data[..cut].to_vec());
        }
        let mut seed = 0x9e37_79b9_7f4a_7c15u64 ^ data.len() as u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        // The interesting bytes are the boxes: corrupt around every header box.
        let hot: Vec<usize> = [&b"moov"[..], b"moof", b"stsd", b"stbl", b"udta", b"trak", b"mvex"]
            .iter()
            .flat_map(|t| data.windows(4).enumerate().filter(move |(_, w)| w == t).map(|(i, _)| i).collect::<Vec<_>>())
            .collect();
        for i in 0..4000 {
            let mut d = data.clone();
            for _ in 0..1 + rnd() % 3 {
                let pos = if i % 5 == 0 || hot.is_empty() {
                    rnd() as usize % d.len()
                } else {
                    (hot[rnd() as usize % hot.len()] + rnd() as usize % 1500).min(d.len() - 1)
                };
                d[pos] = match rnd() % 5 {
                    0 => 0xff,
                    1 => 0,
                    2 => d[pos] ^ (1 << (rnd() % 8)),
                    3 => 0x7f,
                    _ => rnd() as u8,
                };
            }
            read(d);
        }
    }
}

#[test]
fn colour_and_aspect_ratio_are_visible_to_ffprobe() {
    if !tools() {
        return;
    }
    let tmp = Tmp::new("colr");
    let Some(src) = generate(&tmp, "c.mp4", "-an -c:v libx264 -preset veryfast") else { return };
    let mut d = Mp4Demuxer::new(Input::open(&src).unwrap(), &Options::new()).unwrap();
    let mut streams = d.streams().to_vec();
    streams[0].params.sar = fffmpeg_core::rational::Rational::new(8, 9);
    streams[0].params.color = fffmpeg_core::ColorInfo {
        range: fffmpeg_core::ColorRange::Limited,
        matrix: fffmpeg_core::ColorMatrix::Bt2020,
        primaries: 9,
        transfer: 16,
    };
    for name in ["c-out.mp4", "c-out.mov"] {
        let dst = tmp.path(name);
        // Like ffmpeg, colour is only spelled out in the container on request.
        let mut o = Options::new();
        o.set("movflags", "write_colr");
        let mut m = Mp4Muxer::new(Output::create(&dst).unwrap(), &o).unwrap();
        m.write_header(&streams, d.metadata()).unwrap();
        d.seek(0).unwrap();
        for p in read_all(&mut d) {
            m.write_packet(&p).unwrap();
        }
        m.write_trailer().unwrap();
        let st = compact(&[
            "-show_entries",
            "stream=sample_aspect_ratio,color_space,color_transfer,color_primaries",
            "-of",
            "compact=nk=0:p=0",
            &dst,
        ]);
        assert_eq!(st[0]["sample_aspect_ratio"], "8:9", "{name}");
        assert_eq!(st[0]["color_space"], "bt2020nc", "{name}");
        assert_eq!(st[0]["color_transfer"], "smpte2084", "{name}");
        assert_eq!(st[0]["color_primaries"], "bt2020", "{name}");
        assert_eq!(decode_errors(&dst), "", "{name}");
    }
}
