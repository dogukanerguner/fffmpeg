//! Streams of the encoder through our decoder, and through ffmpeg where it is installed.
use fffmpeg_core::{
    CodecId, CodecParameters, EncoderConfig, Error, Frame, Options, Packet, PixelFormat, Rational, VideoFrame,
};

/// A moving, textured picture: gradients, a drifting pattern, a box and a little noise.
fn picture(format: PixelFormat, w: usize, h: usize, n: usize) -> VideoFrame {
    let deep = format == PixelFormat::Yuv420p10le;
    let mut seed = 0x1234_5678u32.wrapping_add(n as u32 * 7919);
    let mut out = Vec::new();
    let mut put = |v: i32| {
        if deep {
            out.extend_from_slice(&((v.clamp(0, 255) as u16) * 4 + (v & 3) as u16).to_le_bytes());
        } else {
            out.push(v.clamp(0, 255) as u8);
        }
    };
    for y in 0..h {
        for x in 0..w {
            let (sx, sy) = (x + 2 * n, y + n / 2);
            let mut v = ((sx * 3 + sy * 2) % 256) as i32 / 2 + 40;
            v += if (sx / 16 + sy / 16) % 2 == 0 { 30 } else { 0 };
            let (bx, by) = ((20 + 5 * n) % w, (10 + 3 * n) % h);
            if x >= bx && x < bx + 24 && y >= by && y < by + 20 {
                v = 220 - ((x - bx) * 4) as i32;
            }
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            put(v + (seed >> 24) as i32 % 5 - 2);
        }
    }
    let (planes, by) = match format {
        PixelFormat::Gray8 => (0, 1),
        PixelFormat::Yuv444p => (2, 1),
        _ => (2, 2),
    };
    for k in 0..planes {
        for y in 0..h.div_ceil(by) {
            for x in 0..w.div_ceil(by) {
                put(if k == 0 { 96 + ((x + n) % 64) as i32 } else { 104 + ((y + 2 * n) % 48) as i32 });
            }
        }
    }
    let mut f = VideoFrame::from_packed_bytes(format, w, h, &out).unwrap();
    f.pts = Some(n as i64);
    f.time_base = Rational::new(1, 25);
    f
}

fn config(format: PixelFormat, w: usize, h: usize, options: &[(&str, &str)]) -> EncoderConfig {
    let mut p = CodecParameters::video(CodecId::Hevc, w, h, format);
    p.frame_rate = Rational::new(25, 1);
    let mut c = EncoderConfig::new(p, Rational::new(1, 25));
    for (k, v) in options {
        c.options.set(*k, *v);
    }
    c
}

struct Clip {
    source: Vec<VideoFrame>,
    packets: Vec<Packet>,
    extradata: Vec<u8>,
}

fn encode(format: PixelFormat, (w, h): (usize, usize), frames: usize, options: &[(&str, &str)]) -> Clip {
    encode_with(&config(format, w, h, options), frames)
}

fn encode_with(c: &EncoderConfig, frames: usize) -> Clip {
    let (format, w, h) = (c.params.pix_fmt.unwrap(), c.params.width, c.params.height);
    let mut e = fffmpeg_hevcenc::make_encoder(c).unwrap();
    let mut clip = Clip { source: Vec::new(), packets: Vec::new(), extradata: e.params().extradata.clone() };
    for n in 0..=frames {
        if n < frames {
            let f = picture(format, w, h, n);
            e.send_frame(&Frame::Video(f.clone())).unwrap();
            clip.source.push(f);
        } else {
            e.flush().unwrap();
        }
        loop {
            match e.receive_packet() {
                Ok(p) => clip.packets.push(p),
                Err(Error::Again | Error::Eof) => break,
                Err(e) => panic!("{e}"),
            }
        }
    }
    clip
}

fn decode(clip: &Clip) -> Vec<VideoFrame> {
    let mut o = Options::new();
    o.set("threads", "2");
    let first = &clip.source[0];
    let mut p = CodecParameters::video(CodecId::Hevc, first.width, first.height, first.format);
    p.extradata = clip.extradata.clone();
    let mut d = fffmpeg_hevc::make_decoder(&p, &o).unwrap();
    let mut out = Vec::new();
    for p in clip.packets.iter().map(Some).chain([None]) {
        match p {
            Some(p) => d.send_packet(p).unwrap(),
            None => d.flush().unwrap(),
        }
        while let Ok(Frame::Video(f)) = d.receive_frame() {
            out.push(f);
        }
    }
    out
}

/// PSNR over all planes and pictures, on the scale of the samples' bytes.
fn psnr(a: &[VideoFrame], b: &[VideoFrame]) -> f64 {
    let (mut sum, mut n) = (0f64, 0usize);
    for (a, b) in a.iter().zip(b) {
        assert_eq!((a.width, a.height, a.format), (b.width, b.height, b.format));
        let (a, b) = (a.to_packed_bytes(), b.to_packed_bytes());
        sum += a.iter().zip(&b).map(|(a, b)| (*a as f64 - *b as f64).powi(2)).sum::<f64>();
        n += a.len();
    }
    10.0 * (255.0f64.powi(2) * n as f64 / sum.max(1e-9)).log10()
}

const YUV: PixelFormat = PixelFormat::Yuv420p;
const DEEP: PixelFormat = PixelFormat::Yuv420p10le;

fn bytes(c: &Clip) -> usize {
    c.packets.iter().map(|p| p.data.len()).sum()
}
/// The types of the NAL units of a packet with start codes.
fn units(data: &[u8]) -> Vec<u8> {
    (0..data.len().saturating_sub(4)).filter(|i| data[*i..][..4] == [0, 0, 0, 1]).map(|i| data[i + 4] >> 1).collect()
}

/// Every picture comes once, in an order that can be decoded.
fn check_order(c: &Clip) {
    let mut pts: Vec<i64> = c.packets.iter().map(|p| p.pts.unwrap()).collect();
    pts.sort();
    assert_eq!(pts, (0..c.source.len() as i64).collect::<Vec<_>>());
    assert!(c.packets.windows(2).all(|p| p[0].dts < p[1].dts));
    assert!(c.packets.iter().all(|p| p.dts <= p.pts && p.duration == 1));
    assert!(c.packets[0].key);
}

#[test]
fn quality_and_order() {
    for (format, size) in [(YUV, (176, 144)), (DEEP, (160, 96))] {
        let c = encode(format, size, 40, &[("crf", "24")]);
        check_order(&c);
        let out = decode(&c);
        assert_eq!(out.len(), 40);
        let least = if format == YUV { 33.0 } else { 19.5 };
        assert!(psnr(&c.source, &out) > least, "{}", psnr(&c.source, &out));
        // parameter sets in front of the first picture, which is an IDR picture
        assert_eq!(units(&c.packets[0].data), [32, 33, 34, 20]);
        assert!(c.extradata.is_empty());
    }
}

#[test]
fn any_size() {
    for size in [(2, 2), (8, 8), (10, 6), (16, 130), (66, 64), (70, 18)] {
        for preset in ["0", "5"] {
            let c = encode(YUV, size, 5, &[("preset", preset), ("crf", "20")]);
            check_order(&c);
            let out = decode(&c);
            assert_eq!(out.len(), 5, "{size:?}");
            assert_eq!((out[0].width, out[0].height), size);
        }
    }
}

/// Where chroma does not halve it every size will do, and the decoder cuts to that size.
#[test]
fn any_size_without_halves() {
    for format in [PixelFormat::Gray8, PixelFormat::Yuv444p] {
        for size in [(1, 1), (7, 3), (33, 65), (200, 100)] {
            let c = encode(format, size, 4, &[("preset", "3"), ("crf", "16")]);
            let d = decode(&c);
            assert_eq!(d.len(), 4);
            // (it looks at the sizes as well)
            let quality = psnr(&c.source, &d);
            assert!(quality > 36.0 || size.0 < 8, "{format:?} {size:?}: {quality}");
        }
    }
}

/// 4:2:0 has no odd sizes; x265 refuses them as well.
#[test]
fn odd_sizes() {
    let open = |w, h| fffmpeg_hevcenc::make_encoder(&config(YUV, w, h, &[])).err();
    assert!(matches!(open(65, 64), Some(Error::InvalidData(_))));
    assert!(matches!(open(1, 1), Some(Error::InvalidArgument(_))));
}

#[test]
fn headers_for_containers() {
    let mut cfg = config(YUV, 96, 80, &[("crf", "30")]);
    cfg.global_header = true;
    let c = encode_with(&cfg, 12);
    assert_eq!((c.extradata[0], c.extradata[1] & 31, c.extradata[21] & 3), (1, 1, 3));
    for p in &c.packets {
        // sizes instead of start codes, and no parameter sets
        let mut rest = &p.data[..];
        while !rest.is_empty() {
            let n = u32::from_be_bytes(rest[..4].try_into().unwrap()) as usize;
            assert!(rest[4] >> 1 < 32);
            rest = &rest[4 + n..];
        }
    }
    assert_eq!(decode(&c).len(), 12);
}

#[test]
fn key_pictures() {
    let keys = |o: &[(&str, &str)]| -> Vec<(i64, u8)> {
        let c = encode(YUV, (64, 64), 50, o);
        check_order(&c);
        assert_eq!(decode(&c).len(), 50);
        let of = |p: &Packet| (p.pts.unwrap(), *units(&p.data).last().unwrap());
        c.packets.iter().filter(|p| p.key).map(of).collect()
    };
    assert_eq!(keys(&[("g", "20"), ("sc_threshold", "0")]).iter().map(|k| k.0).collect::<Vec<_>>(), [0, 20, 40]);
    // (an open group begins with a CRA picture)
    assert_eq!(keys(&[("g", "20")])[1].1, 21);
    assert_eq!(keys(&[("g", "20"), ("flags", "+cgop")])[1].1, 20);
    assert_eq!(keys(&[("force_key_frames", "0.52,1")]), [(0, 20), (13, 20), (25, 20)]);
    assert_eq!(keys(&[("g", "1")]).len(), 50);
}

#[test]
fn messages() {
    let c = encode(
        YUV,
        (64, 64),
        3,
        &[(
            "x265-params",
            "aud=1:master-display=G(13250,34500)B(7500,3000)R(34000,16000)WP(15635,16450)L(10000000,1):max-cll=1000,400",
        )],
    );
    assert_eq!(units(&c.packets[0].data), [35, 32, 33, 34, 39, 39, 20]);
    assert!(units(&c.packets[1].data)[0] == 35);
    assert_eq!(decode(&c).len(), 3);
}

#[test]
fn lossless() {
    for (format, size) in [(YUV, (178, 98)), (DEEP, (96, 80))] {
        for more in ["lossless=1", "lossless=1:crf=30:vbv-maxrate=100:vbv-bufsize=100:bframes=2:psy-rd=3"] {
            let c = encode(format, size, 12, &[("x265-params", more), ("preset", "superfast")]);
            check_order(&c);
            let d = decode(&c);
            assert_eq!(d.len(), c.source.len());
            for (a, b) in c.source.iter().zip(&d) {
                assert!(a.to_packed_bytes() == b.to_packed_bytes(), "{format} {more}");
            }
        }
    }
}

/// Hashes, the buffer and fields: each message is there, and no picture changes (but at a bitrate, as messages
/// take bits).
#[test]
fn messages_about_pictures() {
    let params = "hrd=1:hash=2:interlace=tff:keyint=8:min-keyint=8:scenecut=0";
    let rate = [("b", "400k"), ("maxrate", "500k"), ("bufsize", "300k"), ("preset", "superfast")];
    let with = encode(YUV, (128, 96), 20, &[&rate[..], &[("x265-params", params)]].concat());
    let plain = "keyint=8:min-keyint=8:scenecut=0";
    let without = encode(YUV, (128, 96), 20, &[&rate[..], &[("x265-params", plain)]].concat());
    for (a, b) in with.packets.iter().zip(&without.packets) {
        let (a_, b_) = (units(&a.data), units(&b.data));
        let count = |kind: u8| a_.iter().filter(|u| **u == kind).count();
        assert_eq!(count(40), 1);
        assert_eq!(count(39), b_.iter().filter(|u| **u == 39).count() + 1 + a.key as usize);
        assert_eq!(a.pts, b.pts);
    }
    let [with, without] =
        ["hash=1:interlace=bff", "hash=0"].map(|p| encode(YUV, (128, 96), 9, &[("crf", "30"), ("x265-params", p)]));
    assert!(bytes(&with) > bytes(&without));
    assert!(decode(&with).iter().zip(&decode(&without)).all(|(a, b)| a.to_packed_bytes() == b.to_packed_bytes()));
}

#[test]
fn rates() {
    let size = (320, 192);
    let c = encode(YUV, size, 100, &[("b", "300k")]);
    let rate = bytes(&c) as f64 * 8.0 / 4.0;
    assert!((rate / 3e5 - 1.0).abs() < 0.15, "{rate}");
    // a constant rate is filled up, and the buffer of a decoder neither runs dry nor over
    let c = encode(YUV, size, 100, &[("x265-params", "bitrate=400:vbv-maxrate=400:vbv-bufsize=400:strict-cbr=1")]);
    let mut fill = 0.9 * 4e5;
    for (i, p) in c.packets.iter().enumerate() {
        fill -= p.data.len() as f64 * 8.0;
        assert!(fill >= 0.0, "picture {i}: {fill}");
        fill += 4e5 / 25.0;
        assert!(fill < 4e5 + 100.0, "picture {i}: {fill}");
    }
    assert_eq!(decode(&c).len(), 100);
}

/// A buffer with every size of tree blocks.
#[test]
fn buffer_at_every_preset() {
    let buffer = [("crf", "20"), ("maxrate", "300k"), ("bufsize", "200k")];
    for more in [("preset", "ultrafast"), ("preset", "superfast"), ("x265-params", "ctu=16"), ("preset", "slow")] {
        let c = encode(YUV, (256, 200), 30, &[&buffer[..], &[more]].concat());
        let mut fill = 0.9 * 2e5;
        for (i, p) in c.packets.iter().enumerate() {
            fill -= p.data.len() as f64 * 8.0;
            assert!(fill >= 0.0, "{more:?}, picture {i}: {fill}");
            fill = (fill + 3e5 / 25.0).min(2e5);
        }
    }
}

#[test]
fn two_passes() {
    let file = std::env::temp_dir().join(format!("libfffh265-{}.log", std::process::id()));
    let stats = file.to_str().unwrap();
    let pass = |n: &str| encode(YUV, (320, 192), 100, &[("b", "300k"), ("pass", n), ("stats", stats)]);
    pass("1");
    let c = pass("2");
    let rate = bytes(&c) as f64 * 8.0 / 4.0;
    std::fs::write(&file, "nonsense").unwrap();
    let broken =
        fffmpeg_hevcenc::make_encoder(&config(YUV, 320, 192, &[("b", "300k"), ("pass", "2"), ("stats", stats)]));
    std::fs::remove_file(&file).unwrap();
    assert!(matches!(broken, Err(Error::InvalidData(_))));
    assert!((rate / 3e5 - 1.0).abs() < 0.08, "{rate}");
    assert_eq!(decode(&c).len(), 100);
}

/// The look-ahead, the filter of anchors and the control of the rate do not see how many threads there are.
#[test]
fn threads() {
    for o in [&[("crf", "28")][..], &[("b", "400k")], &[("crf", "24"), ("maxrate", "300k"), ("bufsize", "300k")]] {
        let run = |n| {
            let c = encode(YUV, (352, 288), 50, &[o, &[("preset", "3"), ("threads", n)]].concat());
            c.packets.iter().map(|p| p.data.to_vec()).collect::<Vec<_>>()
        };
        let one = run("1");
        assert!(["2", "7"].iter().all(|n| run(n) == one), "{o:?}");
    }
}

/// The slow presets ask for more steps of smaller transforms than there are in a small tree block.
#[test]
fn small_tree_blocks() {
    for preset in ["slower", "placebo"] {
        for params in ["ctu=16", "ctu=32", "ctu=16:tu-intra-depth=4:tu-inter-depth=4", "ctu=32:lossless=1"] {
            let clip = encode(YUV, (80, 48), 4, &[("preset", preset), ("crf", "24"), ("x265-params", params)]);
            let seen = decode(&clip);
            assert_eq!(seen.len(), 4, "{preset} {params}");
            assert!(psnr(&clip.source, &seen) > 30.0, "{preset} {params}");
        }
    }
}

/// A page of text that scrolls up and down by so much that blocks look as far into pictures under way as they
/// may: nothing may be read there before it is finished, whatever the size of tree blocks is.
#[test]
fn threads_and_scrolling() {
    let (w, h) = (640, 720);
    let page = |x: usize, y: usize| {
        let (cx, cy) = (x / 8, y / 12);
        let letter = (cx * 7919 + cy * 104729 + cx * cy * 31) % 64;
        let ink = y % 12 < 9 && x % 8 < 6 && ((letter * 2654435761) >> (x % 8 / 2 + y % 12 / 3 * 3)) & 1 == 1;
        if ink && cy % 5 != 4 {
            30u8
        } else {
            225
        }
    };
    let frames: Vec<VideoFrame> = (0..24usize)
        .map(|n| {
            let at = [0, 52, 104, 30, 96, 8][n % 6] + n * 3;
            let mut data: Vec<u8> = (0..w * h).map(|i| page(i % w, i / w + at)).collect();
            data.resize(w * h * 3 / 2, 128);
            let mut f = VideoFrame::from_packed_bytes(YUV, w, h, &data).unwrap();
            (f.pts, f.time_base) = (Some(n as i64), Rational::new(1, 25));
            f
        })
        .collect();
    let run = |threads, more: (&str, &str)| {
        let c = config(YUV, w, h, &[("crf", "28"), ("threads", threads), more]);
        let mut e = fffmpeg_hevcenc::make_encoder(&c).unwrap();
        let mut out = Vec::new();
        for f in frames.iter().map(Some).chain([None]) {
            match f {
                Some(f) => e.send_frame(&Frame::Video(f.clone())).unwrap(),
                None => e.flush().unwrap(),
            }
            while let Ok(p) = e.receive_packet() {
                out.push(p.data.to_vec());
            }
        }
        out
    };
    let presets = ["0", "1", "2", "3", "4"].map(|p| ("preset", p));
    for o in presets.into_iter().chain([("x265-params", "ctu=32"), ("x265-params", "ctu=16")]) {
        let one = run("1", o);
        assert_eq!(one.len(), frames.len());
        for i in 0..4 {
            assert!(run("10", o) == one, "{o:?}, run {i}");
        }
    }
}

/// Codes gray pictures given by their luma. Returns the sizes of the packets, and the quality of what is decoded.
fn drawn(w: usize, h: usize, frames: usize, luma: &dyn Fn(usize, usize, usize) -> u8, qp: &str) -> (Vec<usize>, f64) {
    let c = config(YUV, w, h, &[("qp", qp), ("x265-params", "info=0:bframes=0:scenecut=0")]);
    let mut e = fffmpeg_hevcenc::make_encoder(&c).unwrap();
    let mut clip = Clip { source: Vec::new(), packets: Vec::new(), extradata: Vec::new() };
    for n in 0..=frames {
        if n < frames {
            let mut data: Vec<u8> = (0..w * h).map(|i| luma(n, i % w, i / w)).collect();
            data.resize(w * h * 3 / 2, 128);
            let mut f = VideoFrame::from_packed_bytes(YUV, w, h, &data).unwrap();
            (f.pts, f.time_base) = (Some(n as i64), Rational::new(1, 25));
            clip.source.push(f.clone());
            e.send_frame(&Frame::Video(f)).unwrap();
        } else {
            e.flush().unwrap();
        }
        while let Ok(p) = e.receive_packet() {
            clip.packets.push(p);
        }
    }
    (clip.packets.iter().map(|p| p.data.len()).collect(), psnr(&clip.source, &decode(&clip)))
}

/// Surfaces with hard edges cost one level each, and not more with a finer quantiser.
#[test]
fn squares() {
    for (a, b, most) in [(8, 8, 7000), (16, 8, 5000), (16, 16, 2000)] {
        let (sizes, quality) = drawn(384, 288, 1, &|_, x, y| if (x / a + y / b) % 2 == 0 { 16 } else { 235 }, "16");
        assert!(sizes[0] < most && quality > 60.0, "{a}x{b}: {sizes:?} {quality:.1}");
    }
}

/// A window that is dragged far is found again, and letters cost less without a transform.
#[test]
fn letters() {
    let letter = |x: usize, y: usize| {
        let n = ((x / 2) as u32).wrapping_mul(0x9e37_79b1) ^ ((y / 2) as u32).wrapping_mul(0x85eb_ca77);
        if n.wrapping_mul(0xc2b2_ae3d) >> 30 == 0 {
            20
        } else {
            235
        }
    };
    let window = |n: usize, x: usize, y: usize| {
        let (left, top) = (20 + 211 * n, 30 + 77 * n);
        if (left..left + 256).contains(&x) && (top..top + 192).contains(&y) {
            letter(x - left, y - top)
        } else {
            90
        }
    };
    let (sizes, quality) = drawn(640, 360, 2, &window, "27");
    assert!(sizes[1] * 8 < sizes[0] && quality > 40.0, "{sizes:?} {quality:.1}");
}

/// Bit for bit what ffmpeg decodes, where there is one.
#[test]
fn ffmpeg_agrees() {
    for (format, name) in [(YUV, "yuv420p"), (DEEP, "yuv420p10le")] {
        for o in [
            "preset=0",
            "preset=3:tune=grain",
            "preset=5",
            "preset=8",
            "qp=12",
            "g=10:bf=3",
            "x265-params=ctu=16:qg-size=8",
        ] {
            let options: Vec<(&str, &str)> = match o.strip_prefix("x265-params=") {
                Some(p) => vec![("x265-params", p)],
                None => o.split(':').map(|o| o.split_once('=').unwrap()).collect(),
            };
            let c = encode(format, (176, 100), 24, &options);
            let file = std::env::temp_dir().join(format!("libfffh265-{}.hevc", std::process::id()));
            std::fs::write(&file, c.packets.iter().flat_map(|p| p.data.clone()).collect::<Vec<u8>>()).unwrap();
            let run = std::process::Command::new("ffmpeg")
                .args(["-v", "error", "-i"])
                .arg(&file)
                .args(["-f", "rawvideo", "-pix_fmt", name, "-"])
                .output();
            std::fs::remove_file(&file).unwrap();
            let Ok(run) = run else { return };
            let ours: Vec<u8> = decode(&c).iter().flat_map(|f| f.to_packed_bytes()).collect();
            assert!(run.stderr.is_empty() && run.stdout == ours, "{name} {o}");
        }
    }
}
