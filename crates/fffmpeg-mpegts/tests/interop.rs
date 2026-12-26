//! Interoperability with the system ffmpeg / ffprobe. Skipped when they are not installed.
mod common;
use common::*;
use fffmpeg_core::h26x;
use fffmpeg_core::{CodecId, Demuxer, Input, Options, Output, Packet, ProbeData};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::Command;

fn tools() -> bool {
    let ok = have("ffmpeg") && have("ffprobe");
    if !ok {
        eprintln!("ffmpeg / ffprobe not found: skipping interop test");
    }
    ok
}

fn run(cmd: &mut Command) -> (bool, String, String) {
    let o = cmd.output().expect("failed to run command");
    (
        o.status.success(),
        String::from_utf8_lossy(&o.stdout).into_owned(),
        String::from_utf8_lossy(&o.stderr).into_owned(),
    )
}

/// Create a test file with ffmpeg; `None` when this ffmpeg build lacks an encoder.
fn make(dir: &Path, name: &str, args: &[&str]) -> Option<PathBuf> {
    let out = dir.join(name);
    let mut c = Command::new("ffmpeg");
    c.args(["-v", "error", "-y"]).args(args).arg(&out);
    let (ok, _, err) = run(&mut c);
    if !ok || !out.exists() {
        eprintln!("skipping {name}: ffmpeg could not create it ({})", err.lines().next().unwrap_or(""));
        return None;
    }
    Some(out)
}

const VIDEO: [&str; 4] = ["-f", "lavfi", "-i", "testsrc2=s=320x240:r=25:d=4"];
const AUDIO: [&str; 4] = ["-f", "lavfi", "-i", "sine=f=440:d=4:r=48000"];

fn src(extra: &[&'static str]) -> Vec<&'static str> {
    let mut v: Vec<&str> = VIDEO.to_vec();
    v.extend(AUDIO);
    v.extend_from_slice(extra);
    v
}

type Row = BTreeMap<String, String>;

fn ffprobe_packets(path: &Path) -> BTreeMap<usize, Vec<Row>> {
    let (ok, out, err) = run(Command::new("ffprobe")
        .args(["-v", "error", "-show_packets", "-show_data_hash", "adler32", "-of", "compact"])
        .arg(path));
    assert!(ok, "ffprobe failed: {err}");
    let mut res: BTreeMap<usize, Vec<Row>> = BTreeMap::new();
    for line in out.lines().filter(|l| l.starts_with("packet|")) {
        let row: Row = line
            .split('|')
            .skip(1)
            .filter_map(|kv| kv.split_once('='))
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        res.entry(row["stream_index"].parse().unwrap()).or_default().push(row);
    }
    res
}

fn ffprobe_streams(path: &Path) -> Vec<Row> {
    let (ok, out, err) =
        run(Command::new("ffprobe").args(["-v", "error", "-show_streams", "-of", "compact"]).arg(path));
    assert!(ok, "ffprobe failed: {err}");
    out.lines()
        .filter(|l| l.starts_with("stream|"))
        .map(|line| {
            line.split('|')
                .skip(1)
                .filter_map(|kv| kv.split_once('='))
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect()
        })
        .collect()
}

fn open_file(path: &Path) -> Box<dyn Demuxer> {
    let reg = registry();
    let name = path.to_str().unwrap();
    let mut input = Input::open(name).unwrap();
    let head = input.peek(65536).unwrap().to_vec();
    let (desc, score) = reg.probe(&ProbeData { buf: &head, filename: name }).expect("not recognised");
    assert!(score >= 100, "probe score {score} for {name}");
    let input = if desc.no_file { Input::null(name) } else { input };
    (desc.demuxer.unwrap())(input, &Options::new()).unwrap()
}

/// Demux `path` and compare every packet with what ffprobe reports.
fn compare_with_ffprobe(path: &Path) {
    let theirs = ffprobe_packets(path);
    let their_streams = ffprobe_streams(path);
    let mut d = open_file(path);
    let streams = d.streams().to_vec();
    assert_eq!(streams.len(), their_streams.len(), "stream count of {}", path.display());
    for (s, t) in streams.iter().zip(&their_streams) {
        let p = &s.params;
        assert_eq!(p.codec_id.name(), t["codec_name"], "codec of stream {}", s.index);
        assert_eq!(format!("0x{:x}", s.id), t["id"]);
        if p.is_video() {
            assert_eq!(p.width.to_string(), t["width"]);
            assert_eq!(p.height.to_string(), t["height"]);
            // r_frame_rate is ffmpeg's "lowest common" guess (doubled for some codecs).
            let fr = p.frame_rate.to_string();
            assert!(fr == t["r_frame_rate"] || fr == t["avg_frame_rate"], "frame rate {fr} of {}", path.display());
            assert_eq!(s.start_time.map(|v| v.to_string()).as_deref(), Some(t["start_pts"].as_str()));
            // ffprobe's estimate can be off by a fraction of a frame with B-frames.
            let theirs: i64 = t["duration_ts"].parse().unwrap();
            assert!((s.duration.unwrap() - theirs).abs() <= 3600, "duration {:?} vs {theirs}", s.duration);
        } else if p.is_audio() {
            assert_eq!(p.sample_rate.to_string(), t["sample_rate"]);
            assert_eq!(p.channels.to_string(), t["channels"]);
        }
    }
    let mine = read_all(d.as_mut());
    for (idx, rows) in &theirs {
        let st = &streams[*idx];
        let pk: Vec<&Packet> = mine.iter().filter(|p| p.stream_index == *idx).collect();
        assert_eq!(pk.len(), rows.len(), "packet count of stream {idx} in {}", path.display());
        let adts = (st.params.codec_id == CodecId::Aac).then(|| {
            let e = &st.params.extradata;
            (e[0] >> 3, ((e[0] & 7) << 1) | (e[1] >> 7), (e[1] >> 3) & 15)
        });
        for (i, (p, r)) in pk.iter().zip(rows).enumerate() {
            let ctx = format!("packet {i} of stream {idx} in {}", path.display());
            let fmt = |t: Option<i64>| t.map_or("N/A".to_string(), |v| v.to_string());
            assert_eq!(fmt(p.pts), r["pts"], "pts of {ctx}");
            assert_eq!(fmt(p.dts), r["dts"], "dts of {ctx}");
            assert_eq!(p.duration.to_string(), r["duration"], "duration of {ctx}");
            assert_eq!(p.key, r["flags"].starts_with('K'), "key flag of {ctx}");
            assert_eq!(p.pos.map_or("N/A".to_string(), |v| v.to_string()), r["pos"], "pos of {ctx}");
            // ffprobe reports AAC with its ADTS header, we deliver raw frames.
            let data = match adts {
                Some((ot, sri, ch)) => {
                    let mut d = fffmpeg_mpegts::es::make_adts(ot, sri, ch, p.data.len()).to_vec();
                    d.extend_from_slice(&p.data);
                    d
                }
                None => p.data.clone(),
            };
            assert_eq!(data.len().to_string(), r["size"], "size of {ctx}");
            assert_eq!(format!("adler32:{:08x}", adler32(&data)), r["data_hash"].to_lowercase(), "payload of {ctx}");
        }
    }
}

#[test]
fn demux_matches_ffprobe() {
    if !tools() {
        return;
    }
    let dir = temp_dir("interop-demux");
    let cases: Vec<(&str, Vec<&str>)> = vec![
        ("h264_aac.ts", src(&["-c:v", "libx264", "-g", "30", "-bf", "2", "-c:a", "aac", "-ar", "44100"])),
        ("h264_mp3.ts", {
            let mut v = vec!["-f", "lavfi", "-i", "testsrc2=s=320x240:r=30000/1001:d=4"];
            v.extend(AUDIO);
            v.extend(["-c:v", "libx264", "-c:a", "libmp3lame"]);
            v
        }),
        ("hevc_ac3.ts", src(&["-c:v", "libx265", "-x265-params", "log-level=error", "-c:a", "ac3"])),
        ("h264_eac3.ts", src(&["-c:v", "libx264", "-c:a", "eac3"])),
        ("mpeg2_mp2.ts", {
            let mut v = vec!["-f", "lavfi", "-i", "testsrc2=s=352x288:r=25:d=4"];
            v.extend(AUDIO);
            v.extend(["-c:v", "mpeg2video", "-c:a", "mp2"]);
            v
        }),
        ("opus.ts", {
            let mut v: Vec<&str> = AUDIO.to_vec();
            v.extend(["-c:a", "libopus"]);
            v
        }),
        ("dts.ts", {
            let mut v: Vec<&str> = AUDIO.to_vec();
            v.extend(["-ac", "2", "-c:a", "dca", "-strict", "-2"]);
            v
        }),
        ("mpeg4_mp2.ts", src(&["-c:v", "mpeg4", "-bf", "2", "-g", "20", "-c:a", "mp2"])),
        ("mpeg1_mp2.ts", src(&["-c:v", "mpeg1video", "-bf", "2", "-c:a", "mp2"])),
        ("mpeg2_b_ac3.ts", src(&["-c:v", "mpeg2video", "-bf", "2", "-g", "15", "-c:a", "ac3", "-ac", "6"])),
        (
            "opengop.ts",
            src(&[
                "-c:v",
                "libx264",
                "-g",
                "20",
                "-x264-params",
                "open-gop=1:bframes=3",
                "-c:a",
                "aac",
                "-ac",
                "6",
                "-ar",
                "22050",
            ]),
        ),
        (
            "hevc_b.ts",
            src(&[
                "-c:v",
                "libx265",
                "-x265-params",
                "log-level=error:keyint=20:bframes=3",
                "-c:a",
                "libmp3lame",
                "-ar",
                "22050",
            ]),
        ),
        ("dvb.ts", src(&["-c:v", "libx264", "-c:a", "eac3", "-mpegts_flags", "system_b"])),
        ("cbr.ts", src(&["-c:v", "libx264", "-c:a", "aac", "-muxrate", "1500k"])),
        ("programs.ts", {
            let mut v = src(&[]);
            v.extend([
                "-f",
                "lavfi",
                "-i",
                "testsrc=s=160x120:r=30:d=3",
                "-f",
                "lavfi",
                "-i",
                "sine=f=880:d=3:r=44100",
            ]);
            v.extend(["-map", "0", "-map", "1", "-map", "2", "-map", "3", "-c:v", "libx264", "-c:a", "aac"]);
            v.extend(["-program", "title=One:st=0:st=1", "-program", "title=Two:st=2:st=3"]);
            v
        }),
        ("multi.ts", {
            let mut v = src(&[]);
            v.extend(["-f", "lavfi", "-i", "sine=f=880:d=4:r=44100", "-map", "0", "-map", "1", "-map", "2"]);
            v.extend([
                "-c:v",
                "libx264",
                "-c:a",
                "aac",
                "-metadata:s:a:0",
                "language=eng",
                "-metadata:s:a:1",
                "language=tur",
            ]);
            v.extend(["-metadata", "service_name=Deneme", "-metadata", "service_provider=FFF"]);
            v
        }),
    ];
    let mut done = 0;
    for (name, args) in &cases {
        let Some(path) = make(&dir, name, args) else { continue };
        compare_with_ffprobe(&path);
        done += 1;
        if *name == "multi.ts" {
            let d = open_file(&path);
            assert_eq!(d.program_metadata()[0].1.get("service_name"), Some("Deneme"));
            assert_eq!(d.program_metadata()[0].1.get("service_provider"), Some("FFF"));
            assert_eq!(d.streams()[1].language(), Some("eng"));
            assert_eq!(d.streams()[2].language(), Some("tur"));
        }
        if *name == "h264_aac.ts" {
            // The same content as M2TS (192 byte packets, private stream types).
            let m2ts = dir.join("copy.m2ts");
            let (ok, _, err) = run(Command::new("ffmpeg")
                .args(["-v", "error", "-y", "-i"])
                .arg(&path)
                .args(["-c", "copy", "-f", "mpegts", "-mpegts_m2ts_mode", "1"])
                .arg(&m2ts));
            assert!(ok, "{err}");
            compare_with_ffprobe(&m2ts);
        }
    }
    assert!(done > 0, "ffmpeg could not create any test file");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Remux `input` with this crate. `mp4form` converts H.264 to avcC + length-prefixed NALs
/// first (what an MP4 demuxer would deliver); `zero` shifts timestamps to start at 0.
fn remux(input: &Path, fmt: &str, output: &str, opts: &Options, mp4form: bool, zero: bool) {
    let reg = registry();
    let mut d = open_file(input);
    let desc = reg.muxer_by_name(fmt).unwrap();
    let out = if desc.no_file { Output::null(output) } else { Output::create(output).unwrap() };
    let mut m = (desc.muxer.unwrap())(out, opts).unwrap();
    let mut streams = d.streams().to_vec();
    let mut convert = vec![false; streams.len()];
    if mp4form {
        for (i, s) in streams.iter_mut().enumerate() {
            if s.params.codec_id == CodecId::H264 {
                s.params.extradata = h26x::AvcConfig::from_annexb(&s.params.extradata).unwrap().to_avcc();
                convert[i] = true;
            }
        }
    }
    m.write_header(&streams, d.metadata()).unwrap();
    let mut shift = None;
    for mut p in read_all(d.as_mut()) {
        if convert[p.stream_index] {
            let mut data = Vec::with_capacity(p.data.len());
            for nal in h26x::annexb_nals(&p.data) {
                if matches!(nal[0] & 0x1F, 7 | 8 | 9) {
                    continue;
                }
                data.extend_from_slice(&(nal.len() as u32).to_be_bytes());
                data.extend_from_slice(nal);
            }
            p.data = data;
        }
        if zero {
            let s = *shift.get_or_insert(p.dts_or_pts().unwrap());
            p.pts = p.pts.map(|t| t - s);
            p.dts = p.dts.map(|t| t - s);
        }
        m.write_packet(&p).unwrap();
    }
    m.write_trailer().unwrap();
}

fn framemd5(path: &Path, copy: bool, map: &str) -> String {
    let mut c = Command::new("ffmpeg");
    c.args(["-v", "error", "-i"]).arg(path).args(["-map", map]);
    if copy {
        c.args(["-c", "copy"]);
    }
    c.args(["-f", "framemd5", "-"]);
    let (ok, out, err) = run(&mut c);
    assert!(ok && err.trim().is_empty(), "ffmpeg reported: {err}");
    out.lines().filter(|l| !l.starts_with('#')).collect::<Vec<_>>().join("\n")
}

fn decode_errors(path: &Path) -> String {
    let (_, _, err) = run(Command::new("ffmpeg").args(["-v", "error", "-i"]).arg(path).args(["-f", "null", "-"]));
    err
}

fn format_duration(path: &Path) -> f64 {
    let (ok, out, err) = run(Command::new("ffprobe")
        .args(["-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0"])
        .arg(path));
    assert!(ok, "{err}");
    out.trim().parse().unwrap()
}

#[test]
fn remuxed_streams_are_accepted_by_ffmpeg() {
    if !tools() {
        return;
    }
    let dir = temp_dir("interop-mux");
    let cases: Vec<(&str, Vec<&str>)> = vec![
        ("h264_aac.ts", src(&["-c:v", "libx264", "-g", "25", "-bf", "2", "-c:a", "aac"])),
        ("hevc_ac3.ts", src(&["-c:v", "libx265", "-x265-params", "log-level=error", "-c:a", "ac3"])),
        ("mpeg2_mp2.ts", src(&["-c:v", "mpeg2video", "-c:a", "mp2"])),
        ("h264_mp3.ts", src(&["-c:v", "libx264", "-c:a", "libmp3lame"])),
        ("opus.ts", {
            let mut v: Vec<&str> = AUDIO.to_vec();
            v.extend(["-c:a", "libopus"]);
            v
        }),
    ];
    let mut copyts = Options::new();
    copyts.set("mpegts_copyts", "1");
    let mut done = 0;
    for (name, args) in &cases {
        let Some(path) = make(&dir, name, args) else { continue };
        done += 1;
        // TS → TS keeping the timestamps: ffmpeg must see exactly the same packets.
        let out = dir.join(format!("re_{name}"));
        remux(&path, "mpegts", out.to_str().unwrap(), &copyts, false, false);
        assert_eq!(decode_errors(&out), "", "{name}");
        assert_eq!(framemd5(&path, true, "0"), framemd5(&out, true, "0"), "{name}: packets differ after remux");
        // And ffprobe agrees with our own reading of our own file.
        compare_with_ffprobe(&out);
        // Zero based timestamps get the ffmpeg compatible 1.4 s offset back.
        let out2 = dir.join(format!("zero_{name}"));
        remux(&path, "mpegts", out2.to_str().unwrap(), &Options::new(), false, true);
        assert_eq!(framemd5(&path, true, "0"), framemd5(&out2, true, "0"), "{name}: timestamps differ");

        if name.starts_with("h264_aac") {
            // H.264 in MP4 form (avcC, length prefixed, no in-band parameter sets).
            let out3 = dir.join("mp4form.ts");
            remux(&path, "mpegts", out3.to_str().unwrap(), &Options::new(), true, true);
            assert_eq!(decode_errors(&out3), "");
            assert_eq!(framemd5(&path, false, "0:v"), framemd5(&out3, false, "0:v"), "decoded video differs");
            assert_eq!(framemd5(&path, true, "0:a"), framemd5(&out3, true, "0:a"));

            // Constant bit rate.
            let out4 = dir.join("cbr.ts");
            let mut o = Options::new();
            o.set("muxrate", "1M");
            remux(&path, "mpegts", out4.to_str().unwrap(), &o, false, true);
            assert_eq!(decode_errors(&out4), "");
            assert_eq!(framemd5(&path, true, "0"), framemd5(&out4, true, "0"));
            let size = std::fs::metadata(&out4).unwrap().len() as f64;
            assert!((size - 500_000.0).abs() < 30_000.0, "CBR size {size}");

            // HLS: plays in ffmpeg with the right duration and the same packets.
            let hls = dir.join("hls");
            std::fs::create_dir_all(&hls).unwrap();
            let playlist = hls.join("index.m3u8");
            let mut o = Options::new();
            o.set("hls_time", "1");
            o.set("hls_list_size", "0");
            remux(&path, "hls", playlist.to_str().unwrap(), &o, false, true);
            assert_eq!(decode_errors(&playlist), "");
            let text = std::fs::read_to_string(&playlist).unwrap();
            assert_eq!(text.matches("#EXTINF:1.000000,").count(), 4, "{text}");
            assert!((format_duration(&playlist) - 4.0).abs() < 0.05);
            assert_eq!(framemd5(&path, true, "0"), framemd5(&playlist, true, "0"));
            // ... and through our own HLS demuxer.
            let a = read_all(open_file(&path).as_mut());
            let b = read_all(open_file(&playlist).as_mut());
            assert_eq!(a.len(), b.len());
            // Interleaving differs at segment boundaries: compare stream by stream.
            let per_stream = |v: &[Packet], s: usize| -> Vec<(Option<i64>, Option<i64>, bool, Vec<u8>)> {
                v.iter().filter(|p| p.stream_index == s).map(|p| (p.pts, p.dts, p.key, p.data.clone())).collect()
            };
            for s in 0..2 {
                assert_eq!(per_stream(&a, s), per_stream(&b, s), "stream {s} through HLS");
            }

            // A playlist written by ffmpeg reads the same.
            let ref_dir = dir.join("ffhls");
            std::fs::create_dir_all(&ref_dir).unwrap();
            let ref_pl = ref_dir.join("out.m3u8");
            let (ok, _, err) = run(Command::new("ffmpeg")
                .args(["-v", "error", "-y", "-i"])
                .arg(&path)
                .args(["-c", "copy", "-hls_time", "1", "-hls_list_size", "0"])
                .arg(&ref_pl));
            assert!(ok, "{err}");
            assert_eq!(std::fs::read_to_string(&ref_pl).unwrap().replace("out", "index"), text);
            let c = read_all(open_file(&ref_pl).as_mut());
            assert_eq!(a.len(), c.len());
            for s in 0..2 {
                assert_eq!(per_stream(&a, s), per_stream(&c, s), "stream {s} of ffmpeg's HLS output");
            }
        }
    }
    assert!(done > 0, "ffmpeg could not create any test file");
    std::fs::remove_dir_all(&dir).unwrap();
}
