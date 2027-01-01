//! The ALAC, AC-3, FFV1 and MP2 encoders through the `fffmpeg` binary: every container
//! they belong in, decoded by ffmpeg (without a warning) and by ourselves, with ffmpeg's
//! own encode of the same input as the reference for durations and sample counts.
//! Skipped (passing) without `ffmpeg`.
#![cfg(all(feature = "audio", feature = "mp4", feature = "matroska"))]
use std::path::PathBuf;
use std::process::Command;

const FFFMPEG: &str = env!("CARGO_BIN_EXE_fffmpeg");
const FFFPROBE: &str = env!("CARGO_BIN_EXE_fffprobe");

struct Dir(PathBuf);

impl Dir {
    /// A fresh directory, or `None` when there is no ffmpeg to compare with.
    fn new(name: &str) -> Option<Dir> {
        if !Command::new("ffmpeg").arg("-version").output().is_ok_and(|o| o.status.success()) {
            eprintln!("ffmpeg not found: skipped");
            return None;
        }
        let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("encoders-{name}"));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        Some(Dir(d))
    }
    fn p(&self, f: &str) -> String {
        self.0.join(f).to_string_lossy().into_owned()
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

/// Runs a tool; returns what it wrote to standard output and standard error.
fn run(bin: &str, args: &[&str]) -> (Vec<u8>, String) {
    let o = Command::new(bin).args(args).output().unwrap();
    let err = String::from_utf8_lossy(&o.stderr).into_owned();
    assert!(o.status.success(), "{bin} {args:?}: {err}");
    (o.stdout, err)
}

fn ffmpeg(args: &[&str]) {
    run("ffmpeg", &[&["-v", "error", "-y"], args].concat());
}

fn fffmpeg(args: &[&str]) {
    run(FFFMPEG, &[&["-v", "error", "-y"], args].concat());
}

/// Decodes `file` to raw data in `format`; ffmpeg must have nothing to complain about.
fn decode(bin: &str, file: &str, format: &[&str]) -> Vec<u8> {
    // (a WAV without a channel mask has ffmpeg guess the layout, with a warning)
    let level = if file.ends_with(".wav") { "error" } else { "warning" };
    let (out, mut err) = run(bin, &[&["-v", level, "-i", file], format, &["-"]].concat());
    if bin == "ffmpeg" {
        // said about every elementary stream
        err = err.lines().filter(|l| !l.contains("Estimating duration from bitrate")).collect();
        assert!(err.trim().is_empty(), "{file}: ffmpeg warns: {err}");
    }
    assert!(!out.is_empty(), "{file}: nothing decoded");
    out
}

fn probe(bin: &str, file: &str, entries: &str) -> String {
    let (out, _) = run(bin, &["-v", "error", "-show_entries", entries, "-of", "default", file]);
    String::from_utf8_lossy(&out).replace("\r\n", "\n")
}

const ALL: [&str; 2] = ["ffmpeg", FFFMPEG];

#[test]
fn alac_is_lossless_in_every_container() {
    let Some(d) = Dir::new("alac") else { return };
    let src = "aevalsrc='0.4*sin(2*PI*(100+1500*t)*t)+0.05*random(0)|0.3*sin(2*PI*1000*t)+0.02*random(1)|\
               0.2*sin(2*PI*3000*t)|0.3*sin(2*PI*60*t)|0.3*sin(2*PI*700*t)|0.2*sin(2*PI*5000*t)':c=5.1:s=44100:d=1.3";
    for (layout, depth) in [("mono", 16), ("stereo", 16), ("stereo", 24), ("3.0", 24), ("5.1", 16), ("5.1", 24)] {
        let wav = d.p("in.wav");
        let af = format!("aformat=channel_layouts={layout}");
        let pcm = format!("pcm_s{depth}le");
        ffmpeg(&["-f", "lavfi", "-i", src, "-af", &af, "-c:a", &pcm, &wav]);
        let raw = ["-c:a", pcm.as_str(), "-f", if depth == 16 { "s16le" } else { "s24le" }];
        let want = decode("ffmpeg", &wav, &raw);
        for ext in ["m4a", "mov", "mp4", "mkv", "caf"] {
            let (ours, theirs) = (d.p(&format!("ours.{ext}")), d.p(&format!("theirs.{ext}")));
            fffmpeg(&["-i", &wav, "-c:a", "alac", &ours]);
            ffmpeg(&["-i", &wav, "-c:a", "alac", &theirs]);
            assert!(decode(FFFMPEG, &ours, &raw) == want, "{layout} {depth} {ext}: our decoder");
            assert!(decode(FFFMPEG, &theirs, &raw) == want, "{layout} {depth} {ext}: ffmpeg's file");
            let got = decode("ffmpeg", &ours, &raw);
            // ffmpeg's CAF demuxer takes the padding of the last packet off a second time
            // (its own files lose their end too)
            let want = if ext == "caf" { &want[..got.len()] } else { &want[..] };
            assert!(got == want, "{layout} {depth} {ext}: ffmpeg's decoder");
            assert!(ext != "caf" || got.len() >= decode("ffmpeg", &theirs, &raw).len());
            // (the frame count ffprobe reports for CAF is of no use)
            let entries = "stream=codec_name,codec_tag_string,sample_fmt,sample_rate,channels,channel_layout,\
                           bits_per_raw_sample,start_pts,duration_ts,extradata_size:format=duration";
            assert_eq!(probe("ffprobe", &ours, entries), probe("ffprobe", &theirs, entries), "{layout} {depth} {ext}");
        }
    }
}

#[test]
fn alac_options() {
    let Some(d) = Dir::new("alac-options") else { return };
    let wav = d.p("in.wav");
    let src = "aevalsrc='0.5*sin(2*PI*440*t)+0.01*random(0)|0.5*sin(2*PI*445*t)+0.01*random(1)':s=48000:d=2";
    ffmpeg(&["-f", "lavfi", "-i", src, "-c:a", "pcm_s32le", &wav]);
    let raw = ["-f", "s32le", "-c:a", "pcm_s32le"];
    let want: Vec<i32> = decode("ffmpeg", &wav, &raw).as_chunks().0.iter().map(|&b| i32::from_le_bytes(b)).collect();
    for bits in [20u32, 24, 32] {
        let out = d.p(&format!("{bits}.m4a"));
        fffmpeg(&["-i", &wav, "-c:a", "alac", "-bits_per_raw_sample", &bits.to_string(), &out]);
        for bin in ALL {
            let got = decode(bin, &out, &raw);
            let got: Vec<i32> = got.as_chunks().0.iter().map(|&b| i32::from_le_bytes(b)).collect();
            let shift = 32 - bits;
            assert_eq!(got.len(), want.len());
            assert!(got.iter().zip(&want).all(|(g, w)| *g == w >> shift << shift), "{bin}, {bits} bits");
        }
    }
    let mut sizes = Vec::new();
    for level in ["0", "1", "2", "6"] {
        let out = d.p(&format!("l{level}.m4a"));
        fffmpeg(&["-i", &wav, "-c:a", "alac", "-compression_level", level, &out]);
        sizes.push(std::fs::metadata(&out).unwrap().len());
    }
    assert!(sizes.windows(2).all(|w| w[1] <= w[0]), "{sizes:?}");
    let theirs = d.p("ff.m4a");
    ffmpeg(&["-i", &wav, "-c:a", "alac", &theirs]);
    let theirs = std::fs::metadata(&theirs).unwrap().len();
    assert!(sizes[2] < theirs * 102 / 100, "{} bytes, ffmpeg {theirs}", sizes[2]);
    // the same packets whatever the number of threads
    let (a, b) = (d.p("t1.caf"), d.p("t4.caf"));
    fffmpeg(&["-i", &wav, "-c:a", "alac", "-threads", "1", &a]);
    fffmpeg(&["-i", &wav, "-c:a", "alac", "-threads", "4", &b]);
    assert!(std::fs::read(a).unwrap() == std::fs::read(b).unwrap());
    for bad in [["-min_prediction_order", "31"], ["-bits_per_raw_sample", "19"], ["-no_such_option", "1"]] {
        let out = d.p("bad.m4a");
        let o = Command::new(FFFMPEG).args(["-y", "-i", &wav, "-c:a", "alac", bad[0], bad[1], &out]).output().unwrap();
        assert!(!o.status.success(), "{bad:?} is accepted");
    }
    assert!(probe(FFFPROBE, &d.p("24.m4a"), "stream=bits_per_raw_sample").contains("bits_per_raw_sample=24"));
}

/// 32-bit float samples of a file, all channels interleaved.
fn floats(bin: &str, file: &str) -> Vec<f32> {
    let raw = decode(bin, file, &["-f", "f32le", "-c:a", "pcm_f32le"]);
    raw.as_chunks().0.iter().map(|&b| f32::from_le_bytes(b)).collect()
}

/// Signal to noise ratio in dB of `got`, which starts `delay` samples (times channels) late.
fn snr(want: &[f32], got: &[f32], delay: usize) -> f64 {
    assert!(got.len() >= want.len() + delay, "{} samples, {} + {delay} expected", got.len(), want.len());
    let (mut s, mut n) = (0f64, 0f64);
    for (&a, &b) in want.iter().zip(&got[delay..]) {
        s += (a as f64).powi(2);
        n += (a as f64 - b as f64).powi(2);
    }
    10.0 * (s / n.max(1e-20)).log10()
}

/// Something between a tone and noise in every channel, with a few attacks.
const MIXTURE: &str = "aevalsrc='0.25*sin(2*PI*(100+900*t)*t)+0.1*random(0)*gt(mod(t,0.4),0.3)|\
     0.25*sin(2*PI*(100+900*t)*t)+0.1*sin(2*PI*2500*t)|0.2*sin(2*PI*3000*t)*lt(mod(t,0.5),0.1)|\
     0.3*sin(2*PI*60*t)|0.2*sin(2*PI*700*t)+0.02*random(1)|0.2*sin(2*PI*5000*t)':c=5.1:s=48000:d=1.7";

#[test]
fn ac3_in_every_container() {
    let Some(d) = Dir::new("ac3") else { return };
    for (layout, rate, channels) in
        [("mono", "48000", 1), ("stereo", "44100", 2), ("stereo", "32000", 2), ("5.1", "48000", 6), ("4.1", "48000", 5)]
    {
        let wav = d.p("in.wav");
        let af = format!("aformat=channel_layouts={layout}");
        ffmpeg(&["-f", "lavfi", "-i", MIXTURE, "-af", &af, "-ar", rate, &wav]);
        let want = floats("ffmpeg", &wav);
        for ext in ["ac3", "mp4", "mov", "mkv", "ts", "avi", "nut", "wav"] {
            let what = format!("{layout} {rate} {ext}");
            let (ours, theirs) = (d.p(&format!("ours.{ext}")), d.p(&format!("theirs.{ext}")));
            fffmpeg(&["-i", &wav, "-c:a", "ac3", &ours]);
            ffmpeg(&["-i", &wav, "-c:a", "ac3", &theirs]);
            // containers that can signal the encoder delay have it removed
            let delay = if ["mp4", "mov", "mkv"].contains(&ext) { 0 } else { 256 * channels };
            // (white noise up to 24 kHz makes this a comparison of bandwidths: hence the margin;
            // ffmpeg 6 leaves the delay of some containers in place, for its own files too)
            let decoded = floats("ffmpeg", &theirs);
            let late = [delay, 256 * channels].into_iter().filter(|d| decoded.len() >= want.len() + d);
            let (reference, late) =
                late.map(|d| (snr(&want, &decoded, d), d)).max_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
            for bin in ALL {
                let got = snr(&want, &floats(bin, &ours), if bin == FFFMPEG { delay } else { late });
                assert!(got > reference - 2.5 && got > 14.0, "{what}, {bin}: {got:.1} dB, ffmpeg {reference:.1} dB");
            }
            // sizes and times; the end of the last packet is where the input ends, which
            // ffmpeg gets wrong by the delay in some containers
            let entries = "stream=codec_name,codec_tag_string,sample_fmt,sample_rate,channels,channel_layout,\
                           bit_rate,start_pts";
            assert_eq!(probe("ffprobe", &ours, entries), probe("ffprobe", &theirs, entries), "{what}");
            // (90 kHz ticks are rounded differently when a frame is not a whole number of them)
            let times = |f| probe("ffprobe", f, if ext == "ts" { "packet=flags" } else { "packet=pts,dts,flags" });
            assert_eq!(times(&ours), times(&theirs), "{what}");
        }
        let entries = "format=duration";
        let seconds = |ext: &str| -> f64 {
            let out = probe("ffprobe", &d.p(&format!("ours.{ext}")), entries);
            out.lines().find_map(|l| l.strip_prefix("duration=")).unwrap().parse().unwrap()
        };
        assert!((seconds("mp4") - 1.7).abs() < 0.0011, "{layout} mp4: {} s", seconds("mp4"));
        assert!((seconds("mkv") - 1.7).abs() < 0.01, "{layout} mkv: {} s", seconds("mkv"));
    }
}

#[test]
fn ac3_options() {
    let Some(d) = Dir::new("ac3-options") else { return };
    let wav = d.p("in.wav");
    ffmpeg(&["-f", "lavfi", "-i", MIXTURE, &wav]);
    // the header is the same as ffmpeg's with the same options
    for options in [
        &["-dialnorm", "-24", "-copyright", "1", "-original", "0"][..],
        &["-center_mixlev", "0.707", "-surround_mixlev", "0"],
        &["-dmix_mode", "ltrt", "-ltrt_cmixlev", "1.0", "-loro_surmixlev", "0.5"],
        &["-dsurex_mode", "on", "-ad_conv_type", "hdcd"],
        &["-mixing_level", "95", "-room_type", "large"],
        &["-b:a", "640k"],
        &["-b:a", "300k"],
    ] {
        let (ours, theirs) = (d.p("ours.ac3"), d.p("theirs.ac3"));
        fffmpeg(&[&["-i", &wav, "-c:a", "ac3"], options, &[&ours]].concat());
        ffmpeg(&[&["-i", &wav, "-c:a", "ac3"], options, &[&theirs]].concat());
        let (a, b) = (std::fs::read(&ours).unwrap(), std::fs::read(&theirs).unwrap());
        assert_eq!(a.len(), b.len(), "{options:?}");
        // without the check word; the bit stream information ends in byte 8 at the latest
        assert_eq!((&a[..2], &a[4..8]), (&b[..2], &b[4..8]), "{options:?}");
    }
    for options in [["-dialnorm", "-40"], ["-room_type", "small"], ["-channel_coupling", "7"], ["-no_such", "1"]] {
        let out = d.p("bad.ac3");
        let args = [&["-v", "error", "-y", "-i", &wav, "-c:a", "ac3"][..], &options, &[&out]].concat();
        let o = Command::new(FFFMPEG).args(args).output().unwrap();
        assert!(!o.status.success(), "{options:?} accepted");
    }
}

/// Moving gradients and shapes with some noise.
const PICTURE: &str = "testsrc2=s=256x192:r=10:d=1.5,noise=alls=6:allf=t";

#[test]
fn ffv1_is_lossless_in_every_container() {
    let Some(d) = Dir::new("ffv1") else { return };
    for (format, options) in [
        ("yuv420p", &["-level", "3", "-slices", "4", "-slicecrc", "1"][..]),
        ("yuv422p", &["-coder", "range_def", "-context", "1", "-g", "1"]),
        ("yuv444p10le", &["-g", "4"]),
        ("yuv420p", &["-level", "1"]),
        ("gray", &["-coder", "range_tab"]),
        ("gray16le", &["-slicecrc", "0", "-slices", "6"]),
        ("bgr0", &["-context", "1"]),
        ("bgra", &["-coder", "1", "-threads", "1"]),
    ] {
        let src = d.p("in.nut");
        ffmpeg(&["-f", "lavfi", "-i", PICTURE, "-pix_fmt", format, "-c:v", "rawvideo", &src]);
        // (the unused byte of bgr0 is not coded)
        let raw = ["-pix_fmt", if format == "bgr0" { "bgr24" } else { format }, "-f", "rawvideo"];
        let want = decode("ffmpeg", &src, &raw);
        for ext in ["mkv", "avi", "mov", "mp4", "nut"] {
            let (ours, theirs) = (d.p(&format!("ours.{ext}")), d.p(&format!("theirs.{ext}")));
            fffmpeg(&[&["-i", &src, "-c:v", "ffv1"], options, &[&ours]].concat());
            ffmpeg(&[&["-i", &src, "-c:v", "ffv1"], options, &[&theirs]].concat());
            for bin in ALL {
                assert!(decode(bin, &ours, &raw) == want, "{format} {ext}: our file, {bin}");
            }
            assert!(decode(FFFMPEG, &theirs, &raw) == want, "{format} {ext}: ffmpeg's file");
            let entries = "stream=codec_name,codec_tag_string,width,height,pix_fmt,start_pts,duration_ts,r_frame_rate,\
                           nb_frames,bits_per_raw_sample,color_range:format=duration:packet=pts,duration,flags";
            assert_eq!(probe("ffprobe", &ours, entries), probe("ffprobe", &theirs, entries), "{format} {ext}");
            let size = |f: &str| std::fs::metadata(f).unwrap().len();
            assert!(size(&ours) <= size(&theirs) * 101 / 100, "{format} {ext}: {} {}", size(&ours), size(&theirs));
        }
    }
}

#[test]
fn ffv1_options() {
    let Some(d) = Dir::new("ffv1-options") else { return };
    let bad = |args: &[&str]| {
        let out = d.p("bad.mkv");
        let args = [&["-v", "error", "-y", "-f", "lavfi", "-i", PICTURE, "-c:v", "ffv1"], args, &[&out]].concat();
        assert!(!Command::new(FFFMPEG).args(&args).output().unwrap().status.success(), "{args:?} is accepted");
    };
    bad(&["-slices", "5"]);
    bad(&["-level", "4"]);
    bad(&["-coder", "7"]);
    bad(&["-no_such_option", "1"]);
    // other pixel formats are converted, and seeking lands on a key frame
    let out = d.p("out.mkv");
    fffmpeg(&["-f", "lavfi", "-i", PICTURE, "-pix_fmt", "nv12", "-c:v", "ffv1", "-g", "5", &out]);
    let all = decode(FFFMPEG, &out, &["-f", "rawvideo"]);
    let (late, _) = run(FFFMPEG, &["-v", "error", "-ss", "0.7", "-i", &out, "-f", "rawvideo", "-"]);
    assert!(all.ends_with(&late) && late.len() == all.len() / 15 * 8, "{} of {}", late.len(), all.len());
}

#[test]
fn mp2_in_every_container() {
    let Some(d) = Dir::new("mp2") else { return };
    for (layout, rate, bits) in [
        ("stereo", "44100", "192k"),
        ("mono", "48000", "96k"),
        ("stereo", "32000", "384k"),
        ("stereo", "24000", "128k"),
        ("mono", "16000", "32k"),
    ] {
        let wav = d.p("in.wav");
        ffmpeg(&["-f", "lavfi", "-i", MIXTURE, "-af", &format!("aformat=channel_layouts={layout}"), "-ar", rate, &wav]);
        let want = floats("ffmpeg", &wav);
        let channels = if layout == "mono" { 1 } else { 2 };
        for ext in ["mp2", "mp4", "mov", "mkv", "ts", "avi", "nut", "wav"] {
            let what = format!("{layout} {rate} {ext}");
            let (ours, theirs) = (d.p(&format!("ours.{ext}")), d.p(&format!("theirs.{ext}")));
            fffmpeg(&["-i", &wav, "-c:a", "mp2", "-b:a", bits, &ours]);
            ffmpeg(&["-i", &wav, "-c:a", "mp2", "-b:a", bits, &theirs]);
            let delay = if ["mp4", "mov", "mkv"].contains(&ext) { 0 } else { 481 * channels };
            // (ffmpeg 6 leaves the delay of some containers in place, for its own files too)
            let decoded = floats("ffmpeg", &theirs);
            let heard = &want[..want.len() - 481 * channels];
            let late = [delay, 481 * channels].into_iter().filter(|d| decoded.len() >= heard.len() + d);
            let (reference, late) =
                late.map(|d| (snr(heard, &decoded, d), d)).max_by(|a, b| a.0.total_cmp(&b.0)).unwrap();
            assert!(floats(FFFMPEG, &ours).len() >= want.len() + delay, "{what}: the end is missing");
            for bin in ALL {
                let got = snr(&want, &floats(bin, &ours), if bin == FFFMPEG { delay } else { late });
                assert!(got > reference - 0.5 && got > 12.0, "{what}, {bin}: {got:.1} dB, ffmpeg {reference:.1} dB");
            }
            // (computed from the length in MP4, where ffmpeg's is short)
            let rate = if ext.starts_with('m') && ext != "mp2" { "" } else { ",bit_rate" };
            let entries = "stream=codec_name,codec_tag_string,sample_rate,channels,channel_layout,start_pts";
            let entries = &format!("{entries}{rate}");
            assert_eq!(probe("ffprobe", &ours, entries), probe("ffprobe", &theirs, entries), "{what}");
            let times = |f| probe("ffprobe", f, if ext == "ts" { "packet=flags" } else { "packet=pts,dts,size,flags" });
            // (ffmpeg loses the end of the input when the delay needs a packet of its own)
            assert!(times(&ours).starts_with(&times(&theirs)), "{what}");
        }
    }
    let bad = |args: &[&str]| {
        let (wav, out) = (d.p("in.wav"), d.p("bad.mp2"));
        let args = [&["-v", "error", "-y", "-i", &wav, "-c:a", "mp2"], args, &[&out]].concat();
        assert!(!Command::new(FFFMPEG).args(&args).output().unwrap().status.success(), "{args:?} is accepted");
    };
    bad(&["-b:a", "100k"]);
    bad(&["-no_such_option", "1"]);
}

/// ProRes from us and from ffmpeg, decoded by both; and what the files say of themselves.
#[test]
#[cfg(feature = "prores")]
fn prores() {
    let Some(d) = Dir::new("prores") else { return };
    let source = ["-f", "lavfi", "-i", "testsrc2=s=330x182:r=25:d=0.2,format=yuva444p10le"];
    let version = Command::new("ffprobe").arg("-version").output().unwrap().stdout;
    let version = String::from_utf8_lossy(&version).replace("ffprobe version ", "");
    let mut numbers = version.trim_start_matches('n').split(|c: char| !c.is_ascii_digit()).map(str::parse::<u32>);
    let recent =
        matches!((numbers.next(), numbers.next()), (Some(Ok(major)), Some(Ok(minor))) if (major, minor) >= (8, 1));
    let mut wrong = Vec::new();
    for (name, options, pixels) in [
        ("hq", "-c:v prores_ks -profile:v 3 -vendor apl0 -pix_fmt yuv422p10le", "yuv422p10le"),
        ("alpha", "-c:v prores_ks -profile:v 4444 -vendor apl0 -pix_fmt yuva444p10le", "yuva444p12le"),
        ("alpha8", "-c:v prores_ks -alpha_bits 8 -flags +ildct -pix_fmt yuva444p10le", "yuva444p12le"),
        ("proxy", "-c:v prores_ks -profile:v proxy -pix_fmt yuv422p10le", "yuv422p10le"),
        ("aw", "-c:v prores -pix_fmt yuv422p10le", "yuv422p10le"),
        ("fields", "-c:v prores_ks -flags +ildct -pix_fmt yuv422p10le", "yuv422p10le"),
    ] {
        let mut told = Vec::new();
        for (i, bin) in ALL.iter().enumerate() {
            let file = d.p(&format!("{name}{i}.mov"));
            let options: Vec<&str> = options.split(' ').collect();
            run(bin, &[&["-v", "error", "-y"], &source[..], &options, &[&file]].concat());
            // (both decoders calculate alike on AArch64; elsewhere it has not been tried)
            let format = ["-f", "rawvideo", "-pix_fmt", pixels];
            let [a, b] = ALL.map(|bin| decode(bin, &file, &format));
            if a.len() != b.len() {
                wrong.push(format!("{file}: {} and {} bytes", a.len(), b.len()));
            }
            let off = a
                .chunks_exact(2)
                .zip(b.chunks_exact(2))
                .map(|(a, b)| u16::from_le_bytes([a[0], a[1]]).abs_diff(u16::from_le_bytes([b[0], b[1]])));
            let off = off.max();
            if !matches!(off, Some(0 | 1)) {
                wrong.push(format!("{file}: samples differ by {off:?}"));
            }
            let entries =
                "stream=codec_name,codec_long_name,profile,codec_tag_string,pix_fmt,width,height,field_order,\
                           sample_aspect_ratio,bits_per_raw_sample,nb_frames,color_range";
            // (8.0 does not name the range of ProRes)
            if recent {
                told.push(probe("ffprobe", &file, entries));
            }
            told.push(probe(FFFPROBE, &file, entries));
        }
        if told.windows(2).any(|t| t[0] != t[1]) {
            wrong.push(format!("{name}: {told:#?}"));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
