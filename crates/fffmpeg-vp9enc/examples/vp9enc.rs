//! `vp9enc IN.y4m OUT.ivf [key=value ...]`: codes a file with the numbers of [`Tune`] changed; prints
//! what the encoder thinks of it.
use fffmpeg_vp9enc::engine::*;
use fffmpeg_vp9enc::search::Effort;
use std::io::{BufRead, Read, Write};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| args[3..].iter().find_map(|a| a.strip_prefix(k)?.strip_prefix('=').map(str::to_string));
    let num = |k: &str, d: f64| get(k).map_or(d, |v| v.parse().unwrap());
    let mut input = std::io::BufReader::with_capacity(1 << 20, std::fs::File::open(&args[1]).unwrap());
    let mut line = String::new();
    input.read_line(&mut line).unwrap();
    let field = |c: char| line.split_whitespace().find_map(|f| f.strip_prefix(c).map(str::to_string));
    let (w, h): (usize, usize) = (field('W').unwrap().parse().unwrap(), field('H').unwrap().parse().unwrap());
    let rate = field('F').unwrap();
    let (n, d) = rate.split_once(':').unwrap();
    let mut tune = Tune::default();
    tune.lambda = num("lambda", tune.lambda);
    tune.group = num("group", tune.group as f64) as usize;
    tune.worth = num("worth", tune.worth);
    tune.local = num("local", tune.local);
    for (name, to) in [("levels", &mut tune.levels[..]), ("flat", &mut tune.flat[..])] {
        for (t, v) in to.iter_mut().zip(get(name).unwrap_or_default().split(',')) {
            *t = v.parse().unwrap_or(*t);
        }
    }
    tune.chroma = num("chroma", tune.chroma);
    tune.finer_chroma = num("uvq", tune.finer_chroma as f64) as u8;
    for (t, v) in tune.flat_change.iter_mut().zip(get("fchange").unwrap_or_default().split(',')) {
        *t = v.parse().unwrap_or(*t);
    }
    for (t, v) in tune.share.iter_mut().zip(get("share").unwrap_or_default().split(',')) {
        *t = v.parse().unwrap_or(*t);
    }
    tune.pairs = num("pairs", 1.0) > 0.0;
    tune.flat_worth = num("fworth", tune.flat_worth);
    let of = Effort::of(num("speed", 2.0) as usize, num("reorder", 1.0) > 0.0);
    let effort = Effort {
        range: num("range", of.range as f64) as u8,
        drop: [num("drop", of.drop[0] as f64) as u64, num("dropall", of.drop[1] as f64) as u64],
        close: num("close", of.close as f64) as u64,
        enough: num("enough", of.enough as f64) as u64,
        still: num("still", of.still as f64) as u32,
        both: num("both", of.both as f64) as u64,
        finalists: num("finalists", of.finalists as f64) as usize,
        tx_depth: [num("ktx", of.tx_depth[0] as f64) as u8, num("tx", of.tx_depth[1] as f64) as u8],
        intra: [num("ki", of.intra[0] as f64) as usize, num("ii", of.intra[1] as f64) as usize],
        halves: num("halves", of.halves as f64) as u8,
        quarters: num("quarters", 1.0) > 0.0,
        eighths: num("eighths", of.eighths as u8 as f64) > 0.0,
    };
    let cfg = Config {
        width: w,
        height: h,
        bit_depth: 8,
        threads: num("threads", 1.0) as usize,
        rate: if num("lossless", 0.0) > 0.0 {
            RateControl::Lossless
        } else if num("b", 0.0) > 0.0 {
            let fps = n.parse::<f64>().unwrap() / d.parse::<f64>().unwrap();
            RateControl::Bitrate { bits: num("b", 0.0) * 1000.0 / fps, finest: 1.0 }
        } else {
            RateControl::Quality(step_of(num("crf", 30.0)))
        },
        scene_cuts: num("cuts", 1.0) > 0.0,
        fps: n.parse::<f64>().unwrap() / d.parse::<f64>().unwrap(),
        gop: num("g", 128.0) as usize,
        lag: num("lag", 25.0) as usize,
        reorder: num("reorder", 1.0) > 0.0,
        color: (0, false),
        effort,
        tile_cols_log2: num("tc", 0.0) as u8,
        tile_rows_log2: num("tr", 0.0) as u8,
        error_resilient: num("er", 0.0) > 0.0,
        sharpness: 0,
        tune,
    };
    let mut e = Engine::<u8>::new(cfg);
    let frames = num("n", 1e9) as usize;
    let mut out = std::io::BufWriter::new(std::fs::File::create(&args[2]).unwrap());
    let mut head = b"DKIF\0\0\x20\0VP90".to_vec();
    head.extend_from_slice(&(w as u16).to_le_bytes());
    head.extend_from_slice(&(h as u16).to_le_bytes());
    head.extend_from_slice(&n.parse::<u32>().unwrap().to_le_bytes());
    head.extend_from_slice(&d.parse::<u32>().unwrap().to_le_bytes());
    head.resize(32, 0);
    out.write_all(&head).unwrap();
    let start = std::time::Instant::now();
    let mut bytes = 0;
    let mut count = 0;
    let mut write = |e: &mut Engine<u8>| {
        while let Some(p) = e.out.pop_front() {
            bytes += p.data.len();
            count += 1;
            out.write_all(&(p.data.len() as u32).to_le_bytes()).unwrap();
            out.write_all(&p.shown.to_le_bytes()).unwrap();
            out.write_all(&p.data).unwrap();
        }
    };
    // the sizes of the packets of a file whose transparency this is
    let mut beside = get("beside").map(|n| std::fs::read(n).unwrap()).unwrap_or_default().into_iter().skip(32);
    for _ in 0..frames {
        line.clear();
        if input.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let head: Vec<u8> = beside.by_ref().take(12).collect();
        let size = head.first_chunk::<4>().map_or(0, |b| u32::from_le_bytes(*b) as usize);
        beside.by_ref().take(size).for_each(drop);
        e.push_beside(false, size, |p| {
            for i in 0..3 {
                for y in 0..p.planes[i].height {
                    input.read_exact(p.planes[i].row_mut(y)).unwrap();
                }
            }
        });
        write(&mut e);
    }
    e.finish();
    write(&mut e);
    if num("v", 0.0) > 0.0 {
        for l in &e.log {
            println!("{l:?}");
        }
        e.rate.log.iter().for_each(|l| println!("{l:?}"));
    }
    println!("{count} frames, {bytes} bytes, {:.2} s", start.elapsed().as_secs_f64());
}
