//! Interoperability tests against the system ffmpeg / ffprobe. Every test is skipped
//! (passes with a note) when the tools are not installed; single cases are skipped when
//! the local ffmpeg build lacks the needed encoder.
mod common;
use common::*;
use fffmpeg_core::h26x;
use fffmpeg_core::{CodecId, Demuxer, Input, MediaType, Muxer, Options, Output, Packet, Stream};
use fffmpeg_matroska::{remux, MatroskaDemuxer, MatroskaMuxer};

const V: &[&str] = &["-f", "lavfi", "-i", "testsrc2=s=160x120:r=25:d=3"];
const A48: &[&str] = &["-f", "lavfi", "-i", "sine=f=440:r=48000:d=3"];
const A44: &[&str] = &["-f", "lavfi", "-i", "sine=f=330:r=44100:d=3"];

/// Generate a file with ffmpeg; `None` (with a note) when this ffmpeg cannot.
fn generate(dir: &TempDir, name: &str, inputs: &[&[&str]], args: &[&str]) -> Option<String> {
    let path = dir.path(name);
    let mut all: Vec<&str> = Vec::new();
    for i in inputs {
        all.extend_from_slice(i);
    }
    all.extend_from_slice(args);
    all.push(&path);
    match ffmpeg(&all) {
        Ok(_) => Some(path),
        Err(e) => {
            eprintln!("skipping {name}: ffmpeg could not create it: {}", e.lines().next().unwrap_or(""));
            None
        }
    }
}

/// Demux check + stream copy through our muxer + validation of the copy with ffmpeg.
fn check_file(dir: &TempDir, src: &str, tag: &str) {
    let n = assert_same_packets(src);
    assert!(n > 0, "{src}: no packets");
    let webm = src.ends_with(".webm");
    let dst = dir.path(&format!("remux-{tag}.{}", if webm { "webm" } else { "mkv" }));
    let stats = remux(Input::open(src).unwrap(), Output::create(&dst).unwrap(), webm, &Options::new())
        .unwrap_or_else(|e| panic!("{src}: remux failed: {e}"));
    assert_eq!(stats.packets as usize, n);
    // ffmpeg accepts and decodes the copy without complaints
    assert_decodes_like(&dst, src);
    // packet level identity as seen by ffmpeg
    assert_eq!(copy_framemd5(src), copy_framemd5(&dst), "{src}: framemd5 of the stream copy differs");
    // (a BCP 47 language is stored as LanguageBCP47 + its ISO 639-2 code, which is what ffprobe shows)
    let want = stream_info(src).replace("tag:language=pt-BR", "tag:language=por");
    assert_eq!(want, stream_info(&dst), "{src}: stream description differs");
    // and as seen by us
    assert_same_packets(&dst);
    let (mut a, mut b) = (open(src), open(&dst));
    assert_eq!(a.doc_type(), b.doc_type());
    for (x, y) in a.streams().iter().zip(b.streams()) {
        assert_eq!(x.params.codec_id, y.params.codec_id);
        assert!(x.params.extradata == y.params.extradata, "{src}: extradata of stream {}", x.index);
        assert_eq!(x.params.initial_padding, y.params.initial_padding, "{src}: initial padding of stream {}", x.index);
        assert_eq!(x.params.frame_rate, y.params.frame_rate);
        assert_eq!((x.params.sample_rate, x.params.channels), (y.params.sample_rate, y.params.channels));
        // (older ffmpeg (6.1) stores FFV1 in the VfW mapping, whose BITMAPINFOHEADER has a bit
        // count; the native V_FFV1 mapping we write has no such field)
        let vfw_only = x.params.media_type == MediaType::Video
            && x.params.codec_id == CodecId::Ffv1
            && y.params.bits_per_sample == 0;
        if !vfw_only {
            assert_eq!(x.params.bits_per_sample, y.params.bits_per_sample, "{src}: bit depth of stream {}", x.index);
        }
    }
    let (pa, pb) = (read_all(&mut a), read_all(&mut b));
    for (x, y) in pa.iter().zip(&pb) {
        assert_eq!((x.stream_index, x.pts, x.dts, x.key), (y.stream_index, y.pts, y.dts, y.key));
        assert!(x.data == y.data, "{src}: payload changed");
    }
    // the container duration survives (the source may lack one or trim the last frame)
    let d1 = a.duration().unwrap_or(0) as f64 / 1e6;
    let d2 = b.duration().unwrap_or(0) as f64 / 1e6;
    assert!(d2 > 0.0 && (d1 == 0.0 || (d1 - d2).abs() < 0.08), "{src}: duration {d1} vs {d2}");
}

/// `(file name, ffmpeg inputs, ffmpeg output arguments)`
type Case<'a> = (&'a str, &'a [&'a [&'a str]], &'a [&'a str]);

fn run_cases(tag: &str, cases: &[Case]) {
    if !have_ffmpeg() {
        return;
    }
    let dir = TempDir::new(tag);
    let mut done = 0;
    for (name, inputs, args) in cases {
        if let Some(src) = generate(&dir, name, inputs, args) {
            check_file(&dir, &src, name.split('.').next().unwrap());
            done += 1;
        }
    }
    assert!(done > 0, "no case of group {tag} could be generated");
}

#[test]
fn video_codecs() {
    run_cases(
        "video",
        &[
            (
                "h264_aac.mkv",
                &[V, A44],
                &["-c:v", "libx264", "-bf", "2", "-g", "25", "-pix_fmt", "yuv420p", "-c:a", "aac", "-ac", "2"],
            ),
            (
                "hevc_ac3.mkv",
                &[V, A48],
                &["-c:v", "libx265", "-x265-params", "log-level=error", "-bf", "2", "-c:a", "ac3"],
            ),
            ("mpeg4.mkv", &[V], &["-c:v", "mpeg4", "-bf", "2"]),
            ("mpeg2.mkv", &[V], &["-c:v", "mpeg2video", "-bf", "2"]),
            ("mjpeg.mkv", &[V], &["-c:v", "mjpeg", "-q:v", "5"]),
            ("prores.mkv", &[V], &["-c:v", "prores_ks", "-profile:v", "0"]),
            ("ffv1.mkv", &[V], &["-c:v", "ffv1"]),
            ("raw.mkv", &[V], &["-c:v", "rawvideo", "-pix_fmt", "yuv420p", "-t", "0.5"]),
            (
                "sar_color.mkv",
                &[V],
                &["-c:v", "libx264", "-vf", "setsar=4/3", "-colorspace", "bt709", "-color_range", "tv"],
            ),
            ("sar_int.mkv", &[V], &["-c:v", "libx264", "-vf", "setsar=2/1"]),
            ("huffyuv_vfw.mkv", &[V], &["-c:v", "huffyuv", "-t", "0.5"]),
        ],
    );
}

#[test]
fn webm_codecs() {
    run_cases(
        "webm",
        &[
            ("vp9_opus.webm", &[V, A48], &["-c:v", "libvpx-vp9", "-b:v", "200k", "-g", "25", "-c:a", "libopus"]),
            ("vp8_vorbis.webm", &[V, A48], &["-c:v", "libvpx", "-b:v", "200k", "-c:a", "libvorbis", "-ac", "2"]),
            (
                "vp8_vorbis_native.webm",
                &[V, A48],
                &["-c:v", "libvpx", "-b:v", "200k", "-c:a", "vorbis", "-strict", "-2", "-ac", "2"],
            ),
            (
                "av1_opus.mkv",
                &[V, A48],
                &["-c:v", "libsvtav1", "-preset", "12", "-g", "25", "-svtav1-params", "lp=1", "-c:a", "libopus"],
            ),
            ("av1_aom.mkv", &[V], &["-c:v", "libaom-av1", "-cpu-used", "8", "-t", "1"]),
        ],
    );
}

#[test]
fn audio_codecs() {
    run_cases(
        "audio",
        &[
            ("flac.mka", &[A48], &["-c:a", "flac"]),
            ("pcm_s16le.mka", &[A48], &["-c:a", "pcm_s16le", "-ac", "2"]),
            ("pcm_s24le.mka", &[A48], &["-c:a", "pcm_s24le"]),
            ("pcm_s32le.mka", &[A48], &["-c:a", "pcm_s32le"]),
            ("pcm_u8.mka", &[A48], &["-c:a", "pcm_u8"]),
            ("pcm_f32le.mka", &[A48], &["-c:a", "pcm_f32le"]),
            ("pcm_f64le.mka", &[A48], &["-c:a", "pcm_f64le"]),
            ("pcm_s16be.mka", &[A48], &["-c:a", "pcm_s16be"]),
            ("pcm_s24be.mka", &[A48], &["-c:a", "pcm_s24be"]),
            ("mp3.mka", &[A44], &["-c:a", "libmp3lame"]),
            ("mp2.mka", &[A48], &["-c:a", "mp2"]),
            ("ac3.mka", &[A48], &["-c:a", "ac3"]),
            ("eac3.mka", &[A48], &["-c:a", "eac3"]),
            ("aac.mka", &[A44], &["-c:a", "aac"]),
            ("opus.mka", &[A48], &["-c:a", "libopus"]),
            ("vorbis.mka", &[A48], &["-c:a", "vorbis", "-strict", "-2", "-ac", "2"]),
            ("alac.mka", &[A44], &["-c:a", "alac"]),
            ("wavpack.mka", &[A48], &["-c:a", "wavpack"]),
            ("truehd.mka", &[A48], &["-c:a", "truehd", "-strict", "-2", "-ac", "2"]),
            ("dts.mka", &[A48], &["-c:a", "dca", "-strict", "-2", "-ac", "2"]),
            ("adpcm_ms_acm.mka", &[A44], &["-c:a", "adpcm_ms"]),
            ("alaw_acm.mka", &[A48], &["-c:a", "pcm_alaw", "-ar", "8000"]),
        ],
    );
}

const SRT: &str = "1\n00:00:00,500 --> 00:00:01,250\nHello <i>world</i>\n\n2\n00:00:01,500 --> 00:00:02,000\nSecond line\nwith break\n\n3\n00:00:02,200 --> 00:00:02,900\nÜçüncü satır\n";

#[test]
fn subtitles() {
    if !have_ffmpeg() {
        return;
    }
    let dir = TempDir::new("subs");
    let srt = dir.path("in.srt");
    std::fs::write(&srt, SRT).unwrap();
    let sub: &[&str] = &["-i", &srt];
    let cases: &[(&str, &[&str])] = &[
        (
            "srt.mkv",
            &[
                "-c:v",
                "libx264",
                "-bf",
                "2",
                "-c:a",
                "aac",
                "-c:s",
                "srt",
                "-metadata:s:s:0",
                "language=tur",
                "-metadata:s:a:0",
                "title=Main Audio",
                "-disposition:s:0",
                "default+forced",
            ],
        ),
        ("ass.mkv", &["-c:v", "libx264", "-c:a", "aac", "-c:s", "ass", "-metadata:s:s:0", "language=pt-BR"]),
        ("vtt.webm", &["-c:v", "libvpx", "-b:v", "150k", "-c:a", "libopus", "-c:s", "webvtt"]),
        ("vtt.mkv", &["-c:v", "libx264", "-c:a", "aac", "-c:s", "webvtt"]),
    ];
    let mut done = 0;
    for (name, args) in cases {
        let Some(src) = generate(&dir, name, &[V, A48, sub], args) else { continue };
        check_file(&dir, &src, name.split('.').next().unwrap());
        // payload conventions: bare cue text for srt / webvtt, Matroska event form for ass
        let mut d = open(&src);
        let si = d.streams().iter().position(|s| s.media_type() == MediaType::Subtitle).unwrap();
        let codec = d.streams()[si].params.codec_id;
        let subs: Vec<Packet> = read_all(&mut d).into_iter().filter(|p| p.stream_index == si).collect();
        assert_eq!(subs.len(), 3, "{name}");
        assert_eq!((subs[0].pts, subs[0].duration), (Some(500), 750), "{name}");
        assert_eq!((subs[2].pts, subs[2].duration), (Some(2200), 700), "{name}");
        let text = String::from_utf8(subs[2].data.clone()).unwrap();
        match codec {
            CodecId::Subrip | CodecId::WebVtt => {
                assert_eq!(text, "Üçüncü satır", "{name}");
                assert_eq!(subs[0].data, b"Hello <i>world</i>", "{name}");
            }
            CodecId::Ass => {
                assert!(text.starts_with("2,0,Default,,0,0,0,,"), "{name}: {text}");
                let head = String::from_utf8_lossy(&d.streams()[si].params.extradata).into_owned();
                assert!(head.contains("[Script Info]") && head.contains("[Events]"), "{name}");
            }
            other => panic!("{name}: unexpected subtitle codec {other}"),
        }
        done += 1;
    }
    assert!(done > 0);
    // language / title / dispositions of the first case
    let d = open(&dir.path("srt.mkv"));
    assert_eq!(d.streams()[1].metadata.get_ci("title"), Some("Main Audio"));
    assert_eq!(d.streams()[2].language(), Some("tur"));
    assert!(d.streams()[2].disposition.default && d.streams()[2].disposition.forced);
    assert!(!d.streams()[0].disposition.forced);
    if exists(&dir.path("ass.mkv")) {
        assert_eq!(open(&dir.path("ass.mkv")).streams()[2].language(), Some("pt-BR"));
        assert_eq!(open(&dir.path("remux-ass.mkv")).streams()[2].language(), Some("pt-BR"));
    }
}

#[test]
fn chapters_and_tags() {
    if !have_ffmpeg() {
        return;
    }
    let dir = TempDir::new("chapters");
    let meta = dir.path("meta.txt");
    std::fs::write(
        &meta,
        ";FFMETADATA1\ntitle=Test Title\nartist=Some Artist\ncreation_time=2024-02-29T12:34:56.000000Z\n\
         [CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=1000\ntitle=Intro\n\
         [CHAPTER]\nTIMEBASE=1/1000\nSTART=1000\nEND=2500\ntitle=Middle Part\n\
         [CHAPTER]\nTIMEBASE=1/1000\nSTART=2500\nEND=3000\ntitle=End\n",
    )
    .unwrap();
    let Some(src) = generate(
        &dir,
        "chapters.mkv",
        &[V, A44, &["-i", &meta]],
        &["-map", "0", "-map", "1", "-map_metadata", "2", "-map_chapters", "2", "-c:v", "libx264", "-c:a", "aac"],
    ) else {
        return;
    };
    check_file(&dir, &src, "chapters");
    for f in [src, dir.path("remux-chapters.mkv")] {
        let d = open(&f);
        assert_eq!(d.metadata().get_ci("title"), Some("Test Title"), "{f}");
        assert_eq!(d.metadata().get_ci("artist"), Some("Some Artist"), "{f}");
        assert_eq!(d.metadata().get_ci("creation_time"), Some("2024-02-29T12:34:56.000000Z"), "{f}");
        let c = d.chapters();
        assert_eq!(c.len(), 3, "{f}");
        assert_eq!((c[0].start_us, c[0].end_us, c[0].title.as_str()), (0, 1_000_000, "Intro"));
        assert_eq!((c[1].start_us, c[1].end_us, c[1].title.as_str()), (1_000_000, 2_500_000, "Middle Part"));
        assert_eq!((c[2].start_us, c[2].end_us, c[2].title.as_str()), (2_500_000, 3_000_000, "End"));
        assert!(d.streams()[0].metadata.get_ci("DURATION").is_some(), "{f}");
        let dur = d.duration().unwrap();
        assert!((2_900_000..3_200_000).contains(&dur), "{f}: {dur}");
        assert_eq!(d.streams()[0].duration, Some((dur + 500) / 1000));
    }
    // ffprobe sees the same global tags in our file
    let tags = ffprobe(&["-show_entries", "format_tags", "-of", "compact", &dir.path("remux-chapters.mkv")]);
    assert!(tags.contains("tag:title=Test Title") && tags.contains("tag:ARTIST=Some Artist"), "{tags}");
    assert!(tags.contains("tag:creation_time=2024-02-29T12:34:56.000000Z"), "{tags}");
}

/// First packet of every stream after a seek: `(stream, pts or dts, key)`.
fn after_seek(d: &mut MatroskaDemuxer, ts_us: i64) -> Vec<(usize, i64, bool)> {
    d.seek(ts_us).unwrap();
    let n = d.streams().len();
    let mut first: Vec<Option<(usize, i64, bool)>> = vec![None; n];
    while first.iter().any(Option::is_none) {
        match d.read_packet() {
            Ok(p) => {
                if first[p.stream_index].is_none() {
                    first[p.stream_index] = Some((p.stream_index, p.pts.or(p.dts).unwrap(), p.key));
                }
            }
            Err(_) => break,
        }
    }
    first.into_iter().flatten().collect()
}

#[test]
fn seeking() {
    if !have_ffmpeg() {
        return;
    }
    let dir = TempDir::new("seek");
    let v: &[&str] = &["-f", "lavfi", "-i", "testsrc2=s=160x120:r=25:d=20"];
    let a: &[&str] = &["-f", "lavfi", "-i", "sine=f=440:r=44100:d=20"];
    // keyframes every 2 s
    let Some(src) = generate(
        &dir,
        "long.mkv",
        &[v, a],
        &["-c:v", "libx264", "-preset", "ultrafast", "-bf", "2", "-g", "50", "-c:a", "aac"],
    ) else {
        return;
    };
    let ours = dir.path("ours.mkv");
    remux(Input::open(&src).unwrap(), Output::create(&ours).unwrap(), false, &Options::new()).unwrap();
    // variants without Cues: ffmpeg's streaming layouts (known and unknown cluster sizes) and ours
    let piped = dir.path("piped.mkv");
    std::fs::write(&piped, ffmpeg(&["-i", &src, "-c", "copy", "-f", "matroska", "pipe:"]).unwrap()).unwrap();
    let live = dir.path("live.mkv");
    std::fs::write(&live, ffmpeg(&["-i", &src, "-c", "copy", "-f", "matroska", "-live", "1", "pipe:"]).unwrap())
        .unwrap();
    let ours_live = dir.path("ours_live.mkv");
    let mut o = Options::new();
    o.set("live", "1");
    remux(Input::open(&src).unwrap(), Output::create(&ours_live).unwrap(), false, &o).unwrap();
    let ours_reserved = dir.path("ours_reserved.mkv");
    let mut o = Options::new();
    o.set("reserve_index_space", "2k");
    remux(Input::open(&src).unwrap(), Output::create(&ours_reserved).unwrap(), false, &o).unwrap();
    // the Cues must sit in the reserved space, in front of the first cluster
    let bytes = std::fs::read(&ours_reserved).unwrap();
    let find = |pat: &[u8], from: usize| bytes[from..].windows(4).position(|w| w == pat).map(|p| p + from);
    let first_cluster = find(&[0x1F, 0x43, 0xB6, 0x75], 0).unwrap();
    let cues = find(&[0x1C, 0x53, 0xBB, 0x6B], 200).unwrap();
    assert!(cues < first_cluster, "cues at {cues}, first cluster at {first_cluster}");
    assert_same_packets(&ours_reserved);

    for f in [&src, &ours, &piped, &live, &ours_live, &ours_reserved] {
        let mut d = open(f);
        // Key frames of the video stream as ffprobe sees them. ffmpeg 8.1 stores the AAC
        // priming as CodecDelay, so every file starts at 0 and the key frames sit on the
        // 2 s grid of the table below. Older versions (seen with 6.1 and 8.0) store the
        // priming as a negative audio timestamp, which a stream copy to a pipe shifts away:
        // there the whole file (key frames included) is 23 ms late.
        let keys: Vec<i64> =
            ffprobe_packets(f).iter().filter(|p| p.stream == 0 && p.key).filter_map(|p| p.pts).collect();
        let shift = keys[0];
        assert!((0..=24).contains(&shift), "{f}: first key frame at {shift} ms");
        if shift != 0 {
            eprintln!("{f}: starts at {shift} ms (ffmpeg without AAC CodecDelay); expecting shifted key frames");
        }
        assert!(keys.iter().enumerate().all(|(i, k)| *k == i as i64 * 2000 + shift), "{f}: key frames {keys:?}");
        for (target_ms, grid_key_ms) in [
            (0, 0),
            (1, 0),
            (1999, 0),
            (2000, 2000),
            (3700, 2000),
            (11_999, 10_000),
            (12_000, 12_000),
            (19_990, 18_000),
            (500_000, 18_000),
        ] {
            // the last key frame at or before the target (the first one when there is none)
            let want_key_ms = keys.iter().rev().find(|k| **k <= target_ms).copied().unwrap_or(keys[0]);
            if shift == 0 {
                assert_eq!(want_key_ms, grid_key_ms, "{f}: key frame for {target_ms} ms");
            }
            let got = after_seek(&mut d, target_ms * 1000);
            let video =
                got.iter().find(|p| p.0 == 0).unwrap_or_else(|| panic!("{f}: no video after seek to {target_ms}"));
            assert_eq!((video.1, video.2), (want_key_ms, true), "{f}: seek to {target_ms} ms");
            if let Some(audio) = got.iter().find(|p| p.0 == 1) {
                assert!(
                    audio.1 <= target_ms.max(0) && audio.1 >= want_key_ms - 1100,
                    "{f}: audio at {} after seek to {target_ms}",
                    audio.1
                );
            }
        }
        // seeking back to the start replays the whole file
        d.seek(0).unwrap();
        assert_eq!(read_all(&mut d).len(), ffprobe_packets(f).len(), "{f}");
    }
    // ffmpeg seeks in our files exactly like in its own
    for ss in ["1.5", "7.3", "15"] {
        let frame = |f: &str| {
            String::from_utf8(
                ffmpeg(&["-ss", ss, "-i", f, "-map", "0:v", "-frames:v", "1", "-f", "framemd5", "-"]).unwrap(),
            )
            .unwrap()
            .lines()
            .last()
            .unwrap()
            .to_string()
        };
        let want = frame(&src);
        assert_eq!(frame(&ours), want, "-ss {ss}");
        assert_eq!(frame(&ours_reserved), want, "-ss {ss} (reserved index)");
    }
    // audio only: one cue per cluster, a cluster per second
    let Some(asrc) = generate(&dir, "long.mka", &[a], &["-c:a", "libmp3lame"]) else { return };
    let aours = dir.path("ours.mka");
    remux(Input::open(&asrc).unwrap(), Output::create(&aours).unwrap(), false, &Options::new()).unwrap();
    for f in [&asrc, &aours] {
        let mut d = open(f);
        for target_ms in [0i64, 2500, 9999, 19_000] {
            let got = after_seek(&mut d, target_ms * 1000);
            // ffmpeg writes 5 s audio clusters, we write 1 s ones
            let slack = if f == &asrc { 5100 } else { 1100 };
            assert!(got[0].1 <= target_ms && got[0].1 > target_ms - slack, "{f}: {} for {target_ms}", got[0].1);
        }
    }
    assert!(ffmpeg_errors(&["-ss", "12.2", "-i", &aours, "-f", "null", "-"]).is_empty());
}

#[test]
fn live_streams_and_pipes() {
    if !have_ffmpeg() {
        return;
    }
    let dir = TempDir::new("live");
    for (name, fmt, args) in [
        ("live.mkv", "matroska", &["-c:v", "libx264", "-c:a", "aac"][..]),
        ("live.webm", "webm", &["-c:v", "libvpx", "-b:v", "150k", "-c:a", "libopus"][..]),
    ] {
        // ffmpeg's live output: unknown-size Segment and Clusters, no Cues, no duration
        let mut all: Vec<&str> = Vec::new();
        all.extend_from_slice(V);
        all.extend_from_slice(A48);
        all.extend_from_slice(args);
        all.extend_from_slice(&["-f", fmt, "-live", "1", "pipe:"]);
        let data = match ffmpeg(&all) {
            Ok(d) => d,
            Err(e) => {
                eprintln!("skipping {name}: {e}");
                continue;
            }
        };
        let src = dir.path(name);
        std::fs::write(&src, &data).unwrap();
        let n = assert_same_packets(&src);
        // the same bytes through a non-seekable reader
        let reader = Input::from_reader(Box::new(std::io::Cursor::new(data)), "pipe:0");
        assert!(!reader.is_seekable());
        let mut d = MatroskaDemuxer::open(reader, &Options::new()).unwrap();
        assert_eq!(d.doc_type(), fmt);
        assert!(d.duration().is_none());
        let piped = read_all(&mut d);
        let direct = read_all(&mut open(&src));
        assert_eq!(piped.len(), n);
        for (x, y) in piped.iter().zip(&direct) {
            assert_eq!((x.stream_index, x.pts, x.key, &x.data), (y.stream_index, y.pts, y.key, &y.data));
        }
        assert!(d.seek(1_000_000).is_err());
        check_file(&dir, &src, name.split('.').next().unwrap());

        // our own live output (non-seekable writer) is read back by ffmpeg from a pipe
        let shared = SharedBuf::default();
        let out = Output::from_writer(Box::new(shared.clone()), "pipe:1");
        assert!(!out.is_seekable());
        remux(Input::open(&src).unwrap(), out, fmt == "webm", &Options::new()).unwrap();
        let ours = dir.path(&format!("ours-{name}"));
        std::fs::write(&ours, shared.take()).unwrap();
        let bytes = std::fs::read(&ours).unwrap();
        assert!(!bytes.windows(4).any(|w| w == [0x1C, 0x53, 0xBB, 0x6B]), "live output must not contain Cues");
        assert_same_packets(&ours);
        assert_eq!(copy_framemd5(&src), copy_framemd5(&ours));
        use std::io::Write;
        let mut child = std::process::Command::new("ffmpeg")
            .args(["-v", "error", "-i", "pipe:0", "-f", "null", "-"])
            .stdin(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(&bytes).unwrap();
        let res = child.wait_with_output().unwrap();
        // (no complaints, except those this ffmpeg has about its own file: see assert_decodes_like)
        let complaints = strip_addresses(&String::from_utf8_lossy(&res.stderr));
        assert!(res.status.success() && complaints == decode_errors(&src), "{complaints}");
    }
}

#[derive(Clone, Default)]
struct SharedBuf(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

impl SharedBuf {
    fn take(&self) -> Vec<u8> {
        std::mem::take(&mut self.0.lock().unwrap())
    }
}

impl std::io::Write for SharedBuf {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(b);
        Ok(b.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// VPS / SPS / PPS NAL units of an hvcC record as Annex B (SEI arrays are left out).
fn hvcc_to_annexb(hvcc: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 23;
    let arrays = hvcc[22];
    for _ in 0..arrays {
        let nal_type = hvcc[i] & 0x3f;
        let count = u16::from_be_bytes([hvcc[i + 1], hvcc[i + 2]]);
        i += 3;
        for _ in 0..count {
            let len = u16::from_be_bytes([hvcc[i], hvcc[i + 1]]) as usize;
            i += 2;
            if (32..=34).contains(&nal_type) {
                out.extend_from_slice(&[0, 0, 0, 1]);
                out.extend_from_slice(&hvcc[i..i + len]);
            }
            i += len;
        }
    }
    out
}

/// Feed the muxer Annex B H.264 / H.265 the way a raw bitstream demuxer or an encoder
/// without global headers would: it has to convert the payloads and build avcC / hvcC.
#[test]
fn annexb_input_is_converted() {
    if !have_ffmpeg() {
        return;
    }
    let dir = TempDir::new("annexb");
    let cases: &[(&str, &[&str])] = &[
        ("h264.mkv", &["-c:v", "libx264", "-bf", "2", "-g", "12", "-c:a", "aac"]),
        ("hevc.mkv", &["-c:v", "libx265", "-x265-params", "log-level=error", "-bf", "2", "-g", "12", "-c:a", "aac"]),
    ];
    for (name, args) in cases {
        let Some(src) = generate(&dir, name, &[V, A44], args) else { continue };
        let mut d = open(&src);
        let streams: Vec<Stream> = d.streams().to_vec();
        let packets = read_all(&mut d);
        let record = streams[0].params.extradata.clone();
        let params_annexb = match streams[0].params.codec_id {
            CodecId::H264 => h26x::AvcConfig::parse(&record).unwrap().to_annexb(),
            _ => hvcc_to_annexb(&record),
        };
        // mode 0: parameter sets only in-band (header is delayed until the first keyframe)
        // mode 1: Annex B parameter sets in extradata
        for mode in 0..2 {
            let mut st = streams.clone();
            st[0].params.extradata = if mode == 0 { Vec::new() } else { params_annexb.clone() };
            let dst = dir.path(&format!("annexb{mode}-{name}"));
            let mut m = MatroskaMuxer::new(Output::create(&dst).unwrap(), &Options::new(), false).unwrap();
            m.write_header(&st, d.metadata()).unwrap();
            for p in &packets {
                let mut p = p.clone();
                if p.stream_index == 0 {
                    let mut data = if p.key && mode == 0 { params_annexb.clone() } else { Vec::new() };
                    data.extend_from_slice(&h26x::length_prefixed_to_annexb(&p.data, 4).unwrap());
                    p.data = data;
                }
                m.write_packet(&p).unwrap();
            }
            m.write_trailer().unwrap();
            let errors = ffmpeg_errors(&["-i", &dst, "-f", "null", "-"]);
            assert!(errors.is_empty(), "{dst}: {errors}");
            assert_eq!(decoded_video_md5(&src), decoded_video_md5(&dst), "{dst}: decoded video differs");
            assert_eq!(stream_info(&src), stream_info(&dst), "{dst}");
            let back = open(&dst);
            let x = &back.streams()[0].params.extradata;
            assert_eq!(x[0], 1, "{dst}: CodecPrivate must be a configuration record");
            if streams[0].params.codec_id == CodecId::H264 {
                assert!(x == &record, "{dst}: avcC {x:?} vs {record:?}");
            } else {
                // same profile / tier / level bytes and the same parameter sets as ffmpeg's hvcC
                assert_eq!(x[..13], record[..13], "{dst}: hvcC profile-tier-level");
                assert_eq!(x[16..19], record[16..19], "{dst}: hvcC chroma format / bit depths");
                assert_eq!(x[21] & 3, 3);
                assert!(hvcc_to_annexb(x) == params_annexb, "{dst}: hvcC parameter sets");
            }
            // payloads are length-prefixed again
            let mut back = back;
            let got = read_all(&mut back);
            assert_eq!(got.len(), packets.len());
            let v0 = got.iter().find(|p| p.stream_index == 0).unwrap();
            assert!(h26x::length_prefixed_nals(&v0.data, 4).is_ok() && !h26x::is_annexb(&v0.data));
            if mode == 1 {
                for (a, b) in got.iter().zip(&packets) {
                    assert!(a.data == b.data && a.pts == b.pts);
                }
            }
        }
    }
}

/// AV1 from an encoder / raw OBU demuxer: temporal delimiters present, no av1C.
#[test]
fn av1_obu_input_is_converted() {
    if !have_ffmpeg() {
        return;
    }
    let dir = TempDir::new("av1");
    let Some(src) = generate(
        &dir,
        "av1.mkv",
        &[V],
        &["-c:v", "libsvtav1", "-preset", "12", "-g", "25", "-svtav1-params", "lp=1", "-t", "2"],
    ) else {
        return;
    };
    let mut d = open(&src);
    let mut streams: Vec<Stream> = d.streams().to_vec();
    let record = std::mem::take(&mut streams[0].params.extradata);
    assert_eq!(record[0], 0x81);
    let packets = read_all(&mut d);
    let dst = dir.path("av1-obu.mkv");
    let mut m = MatroskaMuxer::new(Output::create(&dst).unwrap(), &Options::new(), false).unwrap();
    m.write_header(&streams, d.metadata()).unwrap();
    for p in &packets {
        let mut p = p.clone();
        let mut data = vec![0x12, 0x00]; // temporal delimiter OBU
        data.extend_from_slice(&p.data);
        p.data = data;
        m.write_packet(&p).unwrap();
    }
    m.write_trailer().unwrap();
    let mut back = open(&dst);
    assert_eq!(back.streams()[0].params.extradata[..4], record[..4], "av1C header");
    let got = read_all(&mut back);
    assert_eq!(got.len(), packets.len());
    for (a, b) in got.iter().zip(&packets) {
        assert!(a.data == b.data, "temporal delimiters must be removed");
    }
    assert!(ffmpeg_errors(&["-i", &dst, "-f", "null", "-"]).is_empty());
    assert_eq!(decoded_video_md5(&src), decoded_video_md5(&dst));
}

/// Files written by our muxer from scratch (not remuxed) are valid for ffmpeg:
/// rescaling from foreign time bases, negative start times, WebM restrictions.
#[test]
fn foreign_time_bases_and_options() {
    if !have_ffmpeg() {
        return;
    }
    let dir = TempDir::new("timebase");
    let Some(src) = generate(&dir, "src.mkv", &[V, A48], &["-c:v", "libvpx", "-b:v", "150k", "-c:a", "libopus"]) else {
        return;
    };
    let mut d = open(&src);
    let streams = d.streams().to_vec();
    let packets = read_all(&mut d);
    let dst = dir.path("rescaled.webm");
    let mut o = Options::new();
    o.set("cluster_time_limit", "400");
    let mut m = MatroskaMuxer::new(Output::create(&dst).unwrap(), &o, true).unwrap();
    m.write_header(&streams, d.metadata()).unwrap();
    for p in &packets {
        // video in a 90 kHz time base, audio in 1/48000
        let mut p = p.clone();
        p.rescale_ts(if p.stream_index == 0 {
            fffmpeg_core::Rational::new(1, 90_000)
        } else {
            fffmpeg_core::Rational::new(1, 48_000)
        });
        m.write_packet(&p).unwrap();
    }
    m.write_trailer().unwrap();
    assert_decodes_like(&dst, &src);
    assert_eq!(copy_framemd5(&src), copy_framemd5(&dst));
    assert_eq!(open(&dst).doc_type(), "webm");
    // clusters are at most 400 ms long: at least 7 of them in 3 s
    let bytes = std::fs::read(&dst).unwrap();
    let clusters = bytes.windows(4).filter(|w| *w == [0x1F, 0x43, 0xB6, 0x75]).count();
    assert!(clusters >= 7, "{clusters} clusters");
    // WebM refuses other codecs
    let mut bad = streams.clone();
    bad[0].params.codec_id = CodecId::H264;
    let mut m = MatroskaMuxer::new(Output::memory(), &Options::new(), true).unwrap();
    assert!(m.write_header(&bad, d.metadata()).is_err());
}

/// Attachments written by ffmpeg are streams for us, and what we write ffprobe lists
/// exactly as it lists ffmpeg's own file.
#[test]
fn attachments() {
    if !have_ffmpeg() {
        return;
    }
    let dir = TempDir::new("attach");
    let font = dir.path("f.ttf");
    std::fs::write(&font, b"\x00\x01\x00\x00not really a font").unwrap();
    let notes = dir.path("notes.txt");
    std::fs::write(&notes, b"plain words").unwrap();
    let Some(src) = generate(
        &dir,
        "att.mkv",
        &[V],
        &[
            "-c:v",
            "mpeg4",
            "-attach",
            &font,
            "-attach",
            &notes,
            "-metadata:s:t:0",
            "mimetype=application/x-truetype-font",
            "-metadata:s:t:1",
            "mimetype=text/plain",
        ],
    ) else {
        return;
    };
    let d = open(&src);
    let st = d.streams();
    assert_eq!(st.len(), 3);
    assert_eq!((st[1].params.codec_id, st[1].params.media_type), (CodecId::Ttf, MediaType::Attachment));
    assert_eq!(st[1].params.extradata, std::fs::read(&font).unwrap());
    assert_eq!(st[1].metadata.get("filename"), Some("f.ttf"));
    assert_eq!(st[2].params.media_type, MediaType::Attachment);
    assert_eq!(st[2].params.extradata, b"plain words");
    assert_eq!(st[2].metadata.get("mimetype"), Some("text/plain"));

    let dst = dir.path("copy.mkv");
    remux(Input::open(&src).unwrap(), Output::create(&dst).unwrap(), false, &Options::new()).unwrap();
    let entries = "stream=index,codec_name,codec_type,extradata_size:stream_tags=filename,mimetype";
    let info = |f: &str| ffprobe(&["-show_entries", entries, "-of", "compact", f]);
    assert_eq!(info(&src), info(&dst));
    assert!(info(&dst).contains("codec_name=ttf|codec_type=attachment"), "{}", info(&dst));
    assert_eq!(decode_errors(&dst), "");
    // ffmpeg extracts the same bytes from our file
    let out = dir.path("dumped.ttf");
    let _ = ffmpeg(&["-dump_attachment:t:0", &out, "-i", &dst, "-t", "0", "-f", "null", "-"]);
    if exists(&out) {
        assert_eq!(std::fs::read(&out).unwrap(), std::fs::read(&font).unwrap());
    }
}
