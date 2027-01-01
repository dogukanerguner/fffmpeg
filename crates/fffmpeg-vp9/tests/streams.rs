//! Streams that libvpx made (from ffmpeg's test pictures) against the MD5 of all of ffmpeg's frames, and
//! damaged ones.
use fffmpeg_core::{CodecParameters, Decoder, Error, Frame, Input, Options, Packet, PixelFormat, Registry, VideoFrame};
use fffmpeg_formats::hash::md5;
use std::path::Path;

/// File, frames, format, MD5.
const STREAMS: [(&str, usize, PixelFormat, &str); 11] = [
    ("alpha", 5, PixelFormat::Yuva420p, "34180a2f38cebb41e6e540e3c0b78f9c"),
    // hidden pictures and prediction from two
    ("compound", 30, PixelFormat::Yuv420p, "a6c1dc22d99407bca4025476038ac822"),
    ("deep422", 5, PixelFormat::Yuv422p10le, "4795cccae009206d7f8c5fcd065b5413"),
    ("deep440", 5, PixelFormat::Yuv440p12le, "8c23068601f74a063d6919184dfe4230"),
    ("dropped", 0, PixelFormat::Yuv420p, "56b77c4fb1ec1e40f3d90de3edd0f612"),
    ("lossless-gbr", 5, PixelFormat::Gbrp, "2b9f09669498053a6cf792811af88183"),
    // directions of references in frames with error resilience, which decoders do not look at (made by our encoder)
    ("resilient", 9, PixelFormat::Yuv420p, "03c906f8e204d17e09671e81b7a8a67b"),
    ("segments444", 5, PixelFormat::Yuv444p, "ca70dcdd269cdb0939b17bf74b11a1d7"),
    ("size-34x34", 10, PixelFormat::Yuv420p, "a6db081c2f8517e4ae989ef9b645d103"),
    ("size-9x7", 10, PixelFormat::Yuv420p, "ab2ff5170ee7fe6cf870a72386c29dd9"),
    ("tiles", 5, PixelFormat::Yuv420p, "ab0c9c182c3bfe6af940fb6fb3a3eb3d"),
];

fn packets(path: &Path) -> (CodecParameters, Vec<Packet>) {
    let mut reg = Registry::new();
    fffmpeg_matroska::register(&mut reg);
    fffmpeg_formats::register(&mut reg);
    let name = if path.extension().is_some_and(|e| e == "ivf") { "ivf" } else { "matroska" };
    let open = reg.demuxer_by_name(name).unwrap().demuxer.unwrap();
    let mut demux = open(Input::open(path.to_str().unwrap()).unwrap(), &Options::new()).unwrap();
    let params = demux.streams()[0].params.clone();
    let packets = std::iter::from_fn(|| demux.read_packet().ok()).collect();
    (params, packets)
}

fn stream(name: &str) -> (CodecParameters, Vec<Packet>) {
    packets(&Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/data/{name}.webm")))
}

/// All frames, and how many errors there were.
fn decode(params: &CodecParameters, packets: &[Packet], threads: &str) -> (Vec<VideoFrame>, usize) {
    let (frames, errors) = decode_all(params, packets, threads);
    (frames, errors.len())
}

/// All frames, and the errors.
fn decode_all(params: &CodecParameters, packets: &[Packet], threads: &str) -> (Vec<VideoFrame>, Vec<String>) {
    let mut o = Options::new();
    o.set("threads", threads);
    let mut d: Box<dyn Decoder> = fffmpeg_vp9::make_library_decoder(params, &o).unwrap();
    let (mut frames, mut errors) = (Vec::new(), Vec::new());
    for p in packets.iter().map(Some).chain([None]) {
        match p {
            Some(p) => errors.extend(d.send_packet(p).err().map(|e| e.to_string())),
            None => d.flush().unwrap(),
        }
        loop {
            match d.receive_frame() {
                Ok(Frame::Video(f)) => frames.push(f),
                Ok(_) => {}
                Err(Error::Again | Error::Eof) => break,
                Err(e) => errors.push(e.to_string()),
            }
        }
    }
    (frames, errors)
}

fn hex(data: &[u8]) -> String {
    md5(data).iter().map(|b| format!("{b:02x}")).collect()
}

#[test]
fn equal_to_ffmpeg() {
    for (name, count, format, sum) in STREAMS {
        let (params, packets) = stream(name);
        for threads in ["1", "2", "7"] {
            let (frames, errors) = decode(&params, &packets, threads);
            assert_eq!(errors, 0, "{name}");
            assert!(count == 0 || frames.len() == count, "{name}: {} frames", frames.len());
            assert!(frames.iter().all(|f| f.format == format), "{name}: {:?}", frames[0].format);
            let all: Vec<u8> = frames.iter().flat_map(|f| f.to_packed_bytes()).collect();
            assert_eq!(hex(&all), sum, "{name} with {threads} threads");
        }
    }
}

/// Damaged packets may be refused or give wrong pictures, and threads make no difference to either.
#[test]
fn damaged_streams() {
    // (a panic in a thread of the decoder, as of the check of `watch`, looks like damage from outside)
    static PANICS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let old = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |i| {
        if std::thread::current().name().is_some_and(|n| n.starts_with("vp9-")) {
            PANICS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
        old(i)
    }));
    let mut seed = 1u32;
    let mut random = |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as usize % n.max(1)
    };
    let mut errors = 0;
    for (name, ..) in STREAMS {
        let (params, good) = stream(name);
        for round in 0..24 {
            let mut bad = good.clone();
            for p in bad.iter_mut().skip(round % 2) {
                let length = p.data.len();
                match random(4) {
                    0 => p.data.truncate(random(length)),
                    1 if length > 0 => p.data[random(length.min(16))] ^= 1 << random(8),
                    2 if length > 0 => (0..4).for_each(|_| p.data[random(length)] = random(256) as u8),
                    _ => {}
                }
            }
            let one = decode(&params, &bad, "1");
            let threads = ["2", "4", "10"][round % 3];
            let many = decode(&params, &bad, threads);
            let sums = |v: &[VideoFrame]| v.iter().map(|f| hex(&f.to_packed_bytes())).collect::<Vec<_>>();
            assert_eq!(one.1, many.1, "errors of {name}, round {round}, {threads} threads");
            assert!(sums(&one.0) == sums(&many.0), "{name}, round {round}, {threads} threads");
            errors += one.1;
        }
    }
    assert!(errors > 100);
    assert_eq!(PANICS.load(std::sync::atomic::Ordering::SeqCst), 0);
}

/// A tile that ends too early gives a picture, from zeros, and one error, by any number of threads.
#[test]
fn tiles_that_end_too_early() {
    const SAID: &str = "invalid data: vp9: a tile ends too early";
    let bytes = |v: &[VideoFrame]| v.iter().map(|f| f.to_packed_bytes()).collect::<Vec<_>>();
    for name in ["segments444", "size-34x34", "tiles"] {
        let (params, good) = stream(name);
        let cut = |p: &mut Packet| p.data.truncate(p.data.len() - p.data.len() / 3);
        let whole = bytes(&decode(&params, &good, "1").0);
        // the last one only, and many: those behind them go wrong as well, as the probabilities are others
        let (mut last, mut many) = (good.clone(), good.clone());
        last.last_mut().into_iter().for_each(cut);
        many.iter_mut().skip(1).step_by(2).for_each(cut);
        let n = good.len() - 1;
        let mut before = None;
        for threads in ["1", "2", "4", "10"] {
            let (frames, errors) = decode_all(&params, &last, threads);
            let frames = bytes(&frames);
            assert_eq!(errors, [SAID], "{name}, {threads} threads");
            assert_eq!(frames.len(), n + 1, "{name}, {threads} threads");
            assert!(frames[..n] == whole[..n] && frames[n] != whole[n], "{name}, {threads} threads");
            let (others, errors) = decode_all(&params, &many, threads);
            assert!(others.len() == n + 1 && errors.len() >= n / 2, "{name}, {threads} threads: {errors:?}");
            assert!(errors.iter().all(|e| e == SAID), "{name}, {threads} threads: {errors:?}");
            let all = (frames, bytes(&others), errors);
            assert!(*before.get_or_insert(all.clone()) == all, "{name}, {threads} threads");
        }
    }
    // the same for the picture with the alpha
    let (params, mut bad) = stream("alpha");
    let alpha = bad[0].alpha.as_mut().expect("alpha");
    alpha.truncate(alpha.len() - alpha.len() / 3);
    for threads in ["1", "4"] {
        let (frames, errors) = decode_all(&params, &bad, threads);
        assert_eq!((frames.len(), errors), (5, vec![SAID.to_string()]), "{threads}");
    }
}

/// A frame comes out as soon as it is done: with one thread at once, with several without another packet.
#[test]
fn no_delay() {
    for (name, threads) in [("tiles", "1"), ("tiles", "4"), ("size-34x34", "1"), ("size-34x34", "10")] {
        let (params, packets) = stream(name);
        let mut o = Options::new();
        o.set("threads", threads);
        let mut d = fffmpeg_vp9::make_decoder(&params, &o).unwrap();
        for p in &packets {
            d.send_packet(p).unwrap();
            let start = std::time::Instant::now();
            loop {
                match d.receive_frame() {
                    Ok(Frame::Video(f)) => break assert_eq!(f.pts, p.pts, "{name}"),
                    Err(Error::Again) if threads != "1" && start.elapsed().as_secs() < 20 => std::thread::yield_now(),
                    _ => panic!("{name}: no frame with {threads} threads"),
                }
            }
        }
    }
}

/// The public test vectors of libvpx (`vp90-2-*.webm`, `vp91-2-*.webm` with the `.md5` files next to them) in
/// the directory that `FFFMPEG_VP9_VECTORS_DIR` names. They are not part of the repository.
#[test]
fn public_test_vectors() {
    let Ok(dir) = std::env::var("FFFMPEG_VP9_VECTORS_DIR") else { return };
    // sums of the largest layer only, an old kind of 4:4:4 (ffmpeg refuses it as well), a WebM file by the name of .ivf
    const OTHER: [&str; 3] = ["vp90-2-22-svc_1280x720_3.ivf", "vp91-2-04-yv444.webm", "vp90-2-13-largescaling.ivf"];
    let (mut good, mut bad) = (0, Vec::new());
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let Ok(sums) = std::fs::read_to_string(path.with_file_name(format!("{name}.md5"))) else { continue };
        if OTHER.contains(&name.as_str()) {
            continue;
        }
        let (params, packets) = packets(&path);
        let (frames, _) = decode(&params, &packets, "4");
        let equal = frames
            .iter()
            .map(|f| hex(&f.to_packed_bytes()))
            .eq(sums.lines().filter_map(|l| l.split_whitespace().next().map(String::from)));
        if equal {
            good += 1;
        } else {
            bad.push(name);
        }
    }
    println!("{good} equal");
    assert!(bad.is_empty() && good > 0, "{bad:?}");
}
