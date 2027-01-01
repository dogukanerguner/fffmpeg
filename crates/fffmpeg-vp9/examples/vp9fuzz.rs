//! Feeds damaged versions of the given files to the decoder: it may refuse them, but not panic or hang, and
//! several threads have to give the frames and errors that one gives.
//! `vp9fuzz ROUNDS FILE...`; the first 12 packets of each file, or as many as `VP9_PACKETS` says.
use fffmpeg_core::{CodecParameters, Error, Frame, Input, Options, Packet, Registry};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// Seconds a stream of 12 packets may take.
const LIMIT: u64 = 60;

fn packets(path: &str) -> (fffmpeg_core::CodecParameters, Vec<Packet>) {
    let mut reg = Registry::new();
    fffmpeg_matroska::register(&mut reg);
    fffmpeg_formats::register(&mut reg);
    let name = if path.ends_with(".ivf") { "ivf" } else { "matroska" };
    let open = reg.demuxer_by_name(name).unwrap().demuxer.unwrap();
    let mut demux = open(Input::open(path).unwrap(), &Options::new()).unwrap();
    let params = demux.streams()[0].params.clone();
    let most = std::env::var("VP9_PACKETS").ok().and_then(|v| v.parse().ok()).unwrap_or(12);
    let mut v = Vec::new();
    while let Ok(p) = demux.read_packet() {
        v.push(p);
        if v.len() >= most {
            break;
        }
    }
    (params, v)
}

/// What comes out: a hash of every frame, and how many errors.
fn decode(params: &CodecParameters, packets: &[Packet], threads: usize) -> (Vec<u64>, usize) {
    let mut o = Options::new();
    o.set("threads", threads.to_string());
    let mut d = fffmpeg_vp9::make_library_decoder(params, &o).unwrap();
    let (mut frames, mut errors) = (Vec::new(), 0);
    for p in packets.iter().map(Some).chain([None]) {
        match p {
            Some(p) => errors += d.send_packet(p).is_err() as usize,
            None => d.flush().unwrap(),
        }
        loop {
            match d.receive_frame() {
                Ok(Frame::Video(f)) => {
                    let bytes = f.to_packed_bytes();
                    let size = (f.width * 65536 + f.height) as u64;
                    frames.push(bytes.iter().fold(size, |h, b| (h ^ *b as u64).wrapping_mul(0x100000001b3)));
                }
                Ok(_) => {}
                Err(Error::Again | Error::Eof) => break,
                Err(_) => errors += 1,
            }
        }
    }
    (frames, errors)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let rounds: usize = args[1].parse().unwrap();
    let mut seed = 1u32;
    let mut random = |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as usize % n.max(1)
    };
    // a panic in a worker thread only ends a picture early: count those as well
    static PANICS: AtomicUsize = AtomicUsize::new(0);
    let old = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |i| {
        PANICS.fetch_add(1, Ordering::Relaxed);
        old(i)
    }));
    // ends the program if a stream hangs
    static STREAM: AtomicUsize = AtomicUsize::new(0);
    std::thread::spawn(|| {
        let (mut last, mut since) = (0, Instant::now());
        loop {
            std::thread::sleep(Duration::from_millis(200));
            let now = STREAM.load(Ordering::Relaxed);
            if now != last {
                (last, since) = (now, Instant::now());
            } else if since.elapsed().as_secs() > LIMIT {
                println!("HANG in stream {now}");
                std::process::exit(2);
            }
        }
    });
    let (mut frames, mut errors, mut different) = (0, 0, 0);
    for path in &args[2..] {
        let (params, good) = packets(path);
        for round in 0..rounds {
            let mut bad = good.clone();
            for p in bad.iter_mut().skip(1 - round % 2) {
                match random(6) {
                    0 => {
                        let l = random(p.data.len());
                        p.data.truncate(l);
                    }
                    1 | 2 => {
                        // in the header
                        let i = random(p.data.len().min(20));
                        if let Some(b) = p.data.get_mut(i) {
                            *b ^= 1 << random(8);
                        }
                    }
                    3 | 4 => {
                        for _ in 0..1 + random(5) {
                            let i = random(p.data.len());
                            if let Some(b) = p.data.get_mut(i) {
                                *b = random(256) as u8;
                            }
                        }
                    }
                    _ => {}
                }
            }
            let one = decode(&params, &bad, 1);
            STREAM.fetch_add(1, Ordering::Relaxed);
            let threads = [2, 3, 4, 10][round % 4];
            let many = decode(&params, &bad, threads);
            STREAM.fetch_add(1, Ordering::Relaxed);
            if one != many {
                different += 1;
                let first = one.0.iter().zip(&many.0).position(|(a, b)| a != b);
                let (a, b) = ((one.0.len(), one.1), (many.0.len(), many.1));
                println!("DIFFERENT: {path} round {round}: {a:?}, with {threads} threads {b:?}, frame {first:?}");
            }
            frames += one.0.len() + many.0.len();
            errors += one.1 + many.1;
        }
    }
    let panics = PANICS.load(Ordering::Relaxed);
    println!("{frames} frames, {errors} errors, {panics} panics, {different} different");
}
