//! Feeds damaged versions of the given files to the decoder: it may refuse them, but not panic or hang.
//! `vp9fuzz ROUNDS FILE...`
use fffmpeg_core::{Error, Input, Options, Packet, Registry};
use std::time::Instant;

fn packets(path: &str) -> (fffmpeg_core::CodecParameters, Vec<Packet>) {
    let mut reg = Registry::new();
    fffmpeg_matroska::register(&mut reg);
    fffmpeg_formats::register(&mut reg);
    let name = if path.ends_with(".ivf") { "ivf" } else { "matroska" };
    let open = reg.demuxer_by_name(name).unwrap().demuxer.unwrap();
    let mut demux = open(Input::open(path).unwrap(), &Options::new()).unwrap();
    let params = demux.streams()[0].params.clone();
    let mut v = Vec::new();
    while let Ok(p) = demux.read_packet() {
        v.push(p);
        if v.len() >= 12 {
            break;
        }
    }
    (params, v)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let rounds: u32 = args[1].parse().unwrap();
    let mut seed = 1u32;
    let mut random = |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as usize % n.max(1)
    };
    // a panic in a worker thread only ends a picture early: count those as well
    static PANICS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let old = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |i| {
        PANICS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        old(i)
    }));
    let (mut frames, mut errors) = (0, 0);
    for path in &args[2..] {
        let (params, good) = packets(path);
        for round in 0..rounds {
            let start = Instant::now();
            let mut o = Options::new();
            o.set("threads", if round % 3 == 0 { "4" } else { "1" });
            let mut d = fffmpeg_vp9::make_library_decoder(&params, &o).unwrap();
            for (n, p) in good.iter().enumerate() {
                let mut p = p.clone();
                if n > 0 || round % 2 == 1 {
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
                errors += d.send_packet(&p).is_err() as u32;
                while d.receive_frame().is_ok() {
                    frames += 1;
                }
            }
            d.flush().unwrap();
            loop {
                match d.receive_frame() {
                    Ok(_) => frames += 1,
                    Err(Error::Eof) => break,
                    Err(_) => errors += 1,
                }
            }
            if start.elapsed().as_secs() > 5 {
                println!("slow: {path} round {round}: {:?}", start.elapsed());
            }
        }
    }
    println!("{frames} frames, {errors} errors, {} panics", PANICS.load(std::sync::atomic::Ordering::Relaxed));
}
