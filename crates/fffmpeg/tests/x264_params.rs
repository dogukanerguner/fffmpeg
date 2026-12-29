//! What a command line tells libx264, ours against the system ffmpeg.
//!
//! x264 writes every parameter it runs with as text into an SEI of the stream
//! (`x264 - core 165 ... options: cabac=1 ref=3 ...`). For each command line below, both
//! programs encode the same raw pictures; the text must be the same and so must every
//! byte of the stream, which also covers what the text leaves out (VUI, HRD, slices).
//! Command lines ffmpeg rejects must be rejected here too.
//!
//! Skips (passes, with a note) without the libx264 bridge or without an ffmpeg that has
//! libx264 and is at least version 8, whose behaviour this describes. Where a VBV is involved x264 only repeats itself single threaded.
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const FFFMPEG: &str = env!("CARGO_BIN_EXE_fffmpeg");

fn has_libx264(bin: &str) -> bool {
    Command::new(bin).args(["-hide_banner", "-encoders"]).output().is_ok_and(|o| {
        String::from_utf8_lossy(&o.stdout).lines().any(|l| {
            // (without the bridge the name stands for another encoder, and says so)
            let mut words = l.split_whitespace().skip(1);
            words.next() == Some("libx264") && words.next() == Some("libx264")
        })
    })
}

/// The system ffmpeg is version 8 or later, or a snapshot of its development branch.
fn recent_ffmpeg() -> bool {
    let Ok(o) = Command::new("ffmpeg").arg("-version").output() else {
        return false;
    };
    let text = String::from_utf8_lossy(&o.stdout);
    let version = text.strip_prefix("ffmpeg version ").unwrap_or("").trim_start_matches('n');
    let major = version.split(|c: char| !c.is_ascii_digit()).next().and_then(|n| n.parse::<u32>().ok());
    version.starts_with('N') || major.is_some_and(|n| n >= 8)
}

struct Dir(PathBuf);
impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The stream `bin` makes of the clip with these options; `None` if it refuses.
fn encode(bin: &str, dir: &Path, who: &str, options: &str) -> Option<Vec<u8>> {
    // Each program has a directory of its own for the files of a two-pass encode.
    let dir = dir.join(who);
    let out = dir.join("out.h264");
    let _ = std::fs::remove_file(&out);
    let status = Command::new(bin)
        .args(["-nostdin", "-hide_banner", "-v", "error", "-y"])
        .args(["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "192x144", "-r", "25", "-i", "../clip.yuv"])
        .args(["-c:v", "libx264"])
        .args(options.split_whitespace())
        .args(["-f", "h264", "out.h264"])
        .current_dir(&dir)
        .stderr(Stdio::null())
        .status()
        .unwrap_or_else(|e| panic!("cannot run {bin}: {e}"));
    status.success().then(|| std::fs::read(&out).expect("the stream"))
}

/// The parameters x264 wrote into the stream.
fn parameters(stream: &[u8]) -> String {
    let marker = b"options: ";
    let Some(at) = stream.windows(marker.len()).position(|w| w == marker) else {
        return String::new();
    };
    let text = &stream[at + marker.len()..];
    let end = text.iter().position(|b| *b == 0).unwrap_or(text.len());
    String::from_utf8_lossy(&text[..end]).into_owned()
}

fn compare(name: &str, lines: &str) {
    if !has_libx264(FFFMPEG) || !has_libx264("ffmpeg") || !recent_ffmpeg() {
        eprintln!("no libx264 in this build or no system ffmpeg 8 with it: skipping");
        return;
    }
    let dir = Dir(std::env::temp_dir().join(format!("fffmpeg-x264-params-{name}-{}", std::process::id())));
    for who in ["ours", "theirs"] {
        std::fs::create_dir_all(dir.0.join(who)).expect("a directory");
    }
    let made = Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=192x144:r=25,format=yuv420p"])
        .args(["-frames:v", "12", "-f", "rawvideo"])
        .arg(dir.0.join("clip.yuv"))
        .status()
        .expect("ffmpeg runs");
    assert!(made.success(), "the test clip");

    // `-an` stands for a command line without any option for the encoder. That one has to
    // work, or "both refuse" below would mean nothing.
    let plain = encode("ffmpeg", &dir.0, "theirs", "-an").expect("ffmpeg encodes the clip");
    assert!(parameters(&plain).starts_with("cabac=1 "), "no parameters in ffmpeg's stream");

    let mut wrong = Vec::new();
    for options in lines.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let ours = encode(FFFMPEG, &dir.0, "ours", options);
        let theirs = encode("ffmpeg", &dir.0, "theirs", options);
        match (ours, theirs) {
            (None, None) => {}
            (Some(_), None) => wrong.push(format!("{options}: ffmpeg rejects this")),
            (None, Some(_)) => wrong.push(format!("{options}: rejected, but ffmpeg takes it")),
            (Some(o), Some(t)) if o != t => {
                let (po, pt) = (parameters(&o), parameters(&t));
                let differing: Vec<_> = po
                    .split(' ')
                    .filter(|w| !pt.split(' ').any(|x| x == *w))
                    .chain(["| ffmpeg:"])
                    .chain(pt.split(' ').filter(|w| !po.split(' ').any(|x| x == *w)))
                    .collect();
                wrong.push(format!("{options}: {} / {} bytes, ours: {}", o.len(), t.len(), differing.join(" ")));
            }
            _ => {}
        }
    }
    assert!(wrong.is_empty(), "{} command lines differ:\n{}", wrong.len(), wrong.join("\n"));
}

#[test]
fn presets_tunes_and_profiles() {
    compare(
        "presets",
        "
        -an
        -preset ultrafast
        -preset superfast
        -preset veryfast
        -preset faster
        -preset fast
        -preset slow
        -preset slower
        -preset veryslow
        -preset placebo
        -preset 5
        -preset MEDIUM
        -preset foo
        -tune film
        -tune animation
        -tune grain
        -tune stillimage
        -tune psnr
        -tune ssim
        -tune fastdecode
        -tune zerolatency
        -tune film,zerolatency
        -tune foo
        -preset ultrafast -tune zerolatency
        -preset veryfast -tune film -crf 20
        -tune animation -bf 2
        -tune grain -psy-rd 1:0
        -preset slow -refs 2
        -preset ultrafast -8x8dct 1
        -preset ultrafast -bf 2
        -preset ultrafast -refs 3
        -preset ultrafast -coder ac
        -preset ultrafast -mbtree 1
        -preset ultrafast -aq-mode 1
        -preset placebo -fast-pskip 1
        -profile:v baseline
        -profile:v main
        -profile:v Main
        -profile:v high
        -profile:v high10
        -profile:v high422
        -profile:v high444
        -profile:v 100
        -profile:v constrained_baseline
        -profile:v baseline -bf 3 -coder ac
        -profile:v baseline -x264-params bframes=3
        -profile:v main -x264opts 8x8dct=1
        -profile:v main -preset veryfast -level 3 -g 10 -x264-params bframes=2:b-adapt=0:direct=none:me=umh
        -level 3.1
        -level 31
        -level 4
        -level 1b
        -level 9
        -level -1
        -level 0
        -level 100
        -level foo
        -level 3 -refs 16
        -level 3.1 -s 1920x1080
        -level 3.1 -s 1920x1080 -refs 5
        -level 4.1 -s 1280x720 -preset veryslow
        -level 1 -s 352x288 -preset slow
        -level 3 -s 722x578 -preset slower
        -level 3 -s 720x576 -preset slower -refs -1
        -x264opts level=31 -s 1280x720 -preset slower
        ",
    );
}

#[test]
fn rate_control() {
    compare(
        "rate",
        "
        -crf 18
        -crf 23.456
        -crf 0
        -crf 60
        -crf -1
        -crf -5
        -qp 30
        -qp 0
        -qp 80
        -qp -5
        -b:v 500k
        -b:v 500499
        -b:v 999
        -b:v 1500
        -crf 20 -qp 30
        -crf 20 -b:v 500k
        -qp 30 -b:v 500k
        -b:v 500k -bt 100k
        -b:v 500k -maxrate 600k -bufsize 1000k -threads 1
        -b:v 500k -maxrate 500k -bufsize 500k -threads 1
        -b:v 500k -minrate 500k -maxrate 500k -bufsize 500k -threads 1
        -crf 20 -maxrate 300999 -bufsize 600999 -threads 1
        -crf 20 -crf_max 25.5 -maxrate 100k -bufsize 60k -threads 1
        -crf 20 -crf_max 0 -maxrate 100k -bufsize 60k -threads 1
        -maxrate 500k -threads 1
        -bufsize 500k -threads 1
        -qp 30 -maxrate 500k -bufsize 500k -threads 1
        -b:v 500k -maxrate 500k -bufsize 500k -rc_init_occupancy 0 -threads 1
        -b:v 500k -maxrate 500k -bufsize 500k -rc_init_occupancy 1 -threads 1
        -b:v 500k -maxrate 500k -bufsize 500k -rc_init_occupancy 123456 -threads 1
        -b:v 500k -maxrate 500k -bufsize 500k -rc_init_occupancy 500k -threads 1
        -b:v 500k -maxrate 500k -bufsize 500k -rc_init_occupancy 600k -threads 1
        -b:v 500k -maxrate 500k -bufsize 500k -nal-hrd cbr -threads 1
        -b:v 500k -maxrate 600k -bufsize 500k -nal-hrd vbr -threads 1
        -b:v 500k -maxrate 600k -bufsize 500k -nal-hrd 1 -threads 1
        -crf 20 -maxrate 500k -bufsize 500k -nal-hrd vbr -rc_init_occupancy 100k -threads 1
        -nal-hrd cbr
        -nal-hrd foo
        -tune zerolatency -crf 20 -maxrate 1M -bufsize 1M -threads 1
        -qmin 10 -qmax 40
        -qmin 35 -qmax 30
        -qmin 70
        -qdiff 0
        -qdiff 3
        -qcomp 0.7
        -qcomp 0
        -qcomp -1
        -i_qfactor 0.71
        -i_qfactor -0.8
        -mbtree 0
        -mbtree 0 -b_qfactor 1.1
        -mbtree auto
        -mbtree 5
        -aq-mode 0
        -aq-mode 2 -aq-strength 0.5
        -aq-mode autovariance-biased
        -aq-strength -2
        -rc-lookahead 20
        -rc-lookahead 0
        -rc-lookahead 400
        -pass 1 -b:v 300k -passlogfile a
        -pass 2 -b:v 300k -passlogfile a
        -pass 2 -b:v 300k -passlogfile a -qblur 0.3 -cplxblur 10
        -pass 3 -b:v 300k -passlogfile a
        -pass 2 -b:v 300k -passlogfile nosuch
        -pass 2 -crf 20 -passlogfile a
        -pass 1 -b:v 300k -passlogfile b -fastfirstpass 0
        -pass 1 -b:v 300k -passlogfile b -preset placebo
        -pass 1 -b:v 300k -passlogfile b -subq 8 -refs 4 -trellis 2 -partitions all -8x8dct 1
        -pass 1 -b:v 300k -passlogfile b -me_method umh
        -pass 1 -b:v 300k -passlogfile b -x264opts subme=8
        -pass 1 -b:v 300k -passlogfile b -profile:v high -x264opts 8x8dct=1
        -pass 1 -crf 20 -passlogfile b
        ",
    );
}

#[test]
fn structure_and_analysis() {
    compare(
        "analysis",
        "
        -g 5
        -g 0
        -g -5
        -g 5 -keyint_min 1000
        -keyint_min 1000
        -keyint_min 5
        -bf 0
        -bf 5 -b_strategy 2
        -bf 100
        -bf -5
        -b_strategy 0
        -b_strategy 5
        -b-pyramid none
        -b-pyramid strict
        -b-pyramid 5
        -b-bias 20
        -b-bias -20
        -refs 0
        -refs 1
        -refs 20
        -refs -5
        -refs 2.7
        -refs foo
        -sc_threshold 0
        -sc_threshold -5
        -intra-refresh 1 -g 20
        -bluray-compat 1
        -bluray-compat 0
        -flags -cgop
        -flags psnr
        -flags +psnr -tune psnr
        -ssim 1 -tune ssim
        -force_key_frames 0.2
        -force_key_frames 0.2 -forced-idr 1
        -flags -cgop -force_key_frames 0.2
        -flags -cgop -force_key_frames 0.2 -forced-idr 1
        -coder vlc
        -coder cavlc
        -coder ac
        -coder 5
        -deblock 1:2
        -deblock -1,-1
        -deblock 1
        -deblock foo
        -partitions all
        -partitions none
        -partitions p8x8,i4x4
        -8x8dct 0
        -weightb 0
        -weightp 0
        -weightp simple
        -wpredp 1
        -wpredp 1 -weightp 0
        -wpredp simple
        -direct-pred none
        -direct-pred temporal
        -direct-pred auto
        -direct-pred 7
        -chromaoffset 3
        -chromaoffset -3
        -me_method dia
        -me_method umh -me_range 24
        -motion-est esa
        -me_method 4
        -me_method 5
        -me_method epzs
        -motion-est umh -me_method dia
        -me_method dia -motion-est umh
        -me_range 0
        -subq 0
        -subq 9
        -subq 20
        -trellis 0
        -trellis 2
        -mixed-refs 0
        -fast-pskip 0
        -noise_reduction 100
        -psy 0
        -psy-rd 0.5
        -psy-rd 0.5:0.2
        -psy-rd 0.5,0.2
        -cmp chroma
        -cmp sad
        -cmp sad+chroma
        -cmp 257
        -cmp foo
        ",
    );
}

#[test]
fn pictures_and_packaging() {
    compare(
        "pictures",
        "
        -pix_fmt yuv422p
        -pix_fmt yuv444p
        -pix_fmt yuv444p -chromaoffset 2
        -pix_fmt nv12
        -pix_fmt gray
        -pix_fmt yuv420p10le
        -pix_fmt yuv422p10le
        -pix_fmt yuv444p10le
        -pix_fmt gray10le
        -pix_fmt yuv420p10le -qmax 51 -preset slow
        -pix_fmt yuv420p10le -crf 0
        -pix_fmt yuv420p10le -profile:v high
        -pix_fmt yuv444p -profile:v high
        -avcintra-class 100
        -avcintra-class 100 -pix_fmt yuv422p10le -s 1920x1080 -frames:v 2
        -avcintra-class 300 -pix_fmt yuv422p10le -s 3840x2160 -frames:v 1
        -avcintra-class 50 -pix_fmt yuv420p10le -s 1440x1080 -frames:v 2
        -s 1920x1080 -frames:v 3
        -s 128x96 -r 60 -preset fast
        -r 30
        -r 30000/1001
        -r 12.5
        -enc_time_base 1/1000
        -enc_time_base 1/1000 -b:v 200k
        -aspect 16:9
        -aspect 1.5
        -aspect 1.5 -x264opts sar=2/1
        -vf setsar=1
        -vf setsar=40/33
        -vf setsar=5000/4999:max=1000000
        -vf setsar=12345/6789:max=1000000
        -vf setsar=65535/65534:max=1000000
        -vf setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709
        -vf setparams=color_primaries=bt2020:color_trc=smpte2084:colorspace=bt2020nc
        -vf setparams=color_trc=arib-std-b67
        -vf setparams=color_primaries=smpte432
        -vf setparams=colorspace=smpte170m
        -vf setparams=colorspace=bt470bg
        -vf setparams=range=pc
        -vf setparams=range=tv:colorspace=bt709
        -pix_fmt gray -vf setparams=range=tv
        -chroma_sample_location left
        -chroma_sample_location center
        -chroma_sample_location bottom
        -flags +ildct
        -flags ildct
        -flags +ildct -vf setfield=tff
        -flags +ildct -vf setfield=bff
        -flags +ildct -vf setfield=bff -top 1
        -flags +ildct -vf setfield=tff -top 0
        -vf setfield=tff
        -aud 1
        -slices 0
        -slices 1
        -slices 4
        -slices 100
        -slices -1
        -slice-max-size 500
        -slice-max-size 0
        -threads 1
        -threads 2
        -threads 6
        -threads 4 -thread_type slice
        -thread_type foo
        -tune zerolatency -thread_type frame
        -tune zerolatency -thread_type slice+frame
        -tune zerolatency -thread_type slice
        -tune zerolatency -threads 1
        -slices 3 -tune zerolatency
        ",
    );
}

#[test]
fn parameters_by_their_x264_names() {
    compare(
        "names",
        "
        -x264opts bframes=0:no-mbtree:ref=5
        -x264opts ref=2:ref=4
        -x264opts foo=1
        -x264opts ref=abc
        -x264opts ref=:cabac=
        -x264opts ref=2:
        -x264opts :ref=2
        -x264opts profile=baseline
        -x264opts no-cabac
        -x264opts aq_mode=2
        -x264opts deblock=1:1
        -x264opts deblock=1,1 -deblock 2:2
        -x264-params ref=5:bframes=1:
        -x264-params ref=5:mbtree
        -x264-params ref=5\\:mbtree=0
        -x264-params ref='5'
        -x264-params ref=5::bframes=1
        -x264-params ref=5::
        -x264-params ref=
        -x264-params :ref=2
        -x264-params foo=1:ref=5
        -x264-params ref=abc
        -x264-params deblock=1\\:2
        -x264-params preset=slow
        -x264-params keyint=infinite
        -x264-params threads=2
        -x264-params aud=1:slices=3
        -x264-params sar=4/3
        -x264-params cqm=jvt
        -x264-params zones=0,5,q=20
        -x264-params frame-packing=3
        -x264-params stitchable=1
        -x264-params force-cfr=1
        -x264-params fps=30/1 -tune zerolatency
        -x264-params overscan=show:videoformat=pal
        -x264-params colorprim=bt709:transfer=bt709:colormatrix=bt709
        -x264-params tff=1
        -x264-params vbv-maxrate=300:vbv-bufsize=600:nal-hrd=cbr:bitrate=300 -threads 1
        # Against an option for the same parameter the list wins ...
        -x264opts ref=2 -x264-params ref=6
        -x264opts ref=1 -refs 2
        -x264opts subme=3 -subq 5
        -x264opts scenecut=0:keyint=60 -g 30
        -x264opts mbtree=1 -mbtree 0
        -x264opts open-gop=1 -flags +cgop
        -x264opts level=31 -level 4.1
        -x264opts threads=2 -threads 3
        -x264opts chromaloc=2 -chroma_sample_location top
        -x264opts qp=20 -crf 30
        -x264opts crf=20 -qp 30
        -x264opts bitrate=300 -crf 20
        -x264opts bitrate=300 -b:v 500k
        # ... except for what x264 can change while it runs.
        -x264opts crf=20 -crf 30
        -x264-params crf=20 -crf 30
        -x264-params crf=20
        -x264opts crf=0 -crf 20
        -x264opts crf-max=35 -crf 20 -crf_max 30 -maxrate 300k -bufsize 600k -threads 1
        -x264opts vbv-maxrate=400 -crf 20 -maxrate 300k -bufsize 600k -threads 1
        -x264opts vbv-maxrate=400:vbv-bufsize=500 -bufsize 700k -threads 1
        -x264-params vbv-maxrate=400:vbv-bufsize=500 -b:v 500k -maxrate 600k -bufsize 1000k -threads 1
        -x264-params vbv-init=0.3 -b:v 500k -maxrate 500k -bufsize 500k -rc_init_occupancy 100k -threads 1
        ",
    );
}
