//! `hevcenc IN.y4m OUT.hevc [key=value ...]`: codes a file with a fixed quantiser and prints what came
//! out; with `crf=N` or `kbps=N` with look-ahead and rate control. `rec=FILE` writes what decoders should make of it.
use fffmpeg_hevcenc::config::{Buffer, Params, Rate};
use fffmpeg_hevcenc::dsp::Px;
use fffmpeg_hevcenc::engine::{Config, Engine, Fixed};
use fffmpeg_hevcenc::frame::Tune;
use fffmpeg_hevcenc::headers::{Stream, Vui};
use fffmpeg_hevcenc::plan::{Done, Planner, View};
use fffmpeg_hevcenc::planner::Look;
use fffmpeg_hevcenc::search::Effort;
use std::io::{BufRead, Write};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut input = std::io::BufReader::with_capacity(1 << 20, std::fs::File::open(&args[1]).unwrap());
    let mut line = String::new();
    input.read_line(&mut line).unwrap();
    if line.contains("p10") || line.contains("mono10") {
        run::<u16>(&args, input, &line, 10)
    } else if line.contains("p12") || line.contains("mono12") {
        run::<u16>(&args, input, &line, 12)
    } else {
        run::<u8>(&args, input, &line, 8)
    }
}

fn run<P: Px>(args: &[String], mut input: impl BufRead, head: &str, depth: u32) {
    let get = |k: &str| args[3..].iter().find_map(|a| a.strip_prefix(k)?.strip_prefix('=').map(str::to_string));
    let num = |k: &str, d: f64| get(k).map_or(d, |v| v.parse().unwrap());
    let set = |k: &str, to: &mut [f64]| {
        for (t, v) in to.iter_mut().zip(get(k).unwrap_or_default().split(',')) {
            *t = v.parse().unwrap_or(*t);
        }
    };
    let field = |c: char| head.split_whitespace().find_map(|f| f.strip_prefix(c).map(str::to_string));
    let (w, h): (usize, usize) = (field('W').unwrap().parse().unwrap(), field('H').unwrap().parse().unwrap());
    let rate = field('F').unwrap();
    let (fps_n, fps_d) = rate.split_once(':').unwrap();
    let (fps_n, fps_d): (u32, u32) = (fps_n.parse().unwrap(), fps_d.parse().unwrap());
    let space = field('C').unwrap_or_default();
    let (format, shift) = match &space[..space.len().min(3)] {
        "mon" => (0, (0, 0)),
        "422" => (2, (1, 0)),
        "444" => (3, (0, 0)),
        _ => (1, (1, 1)),
    };
    let planes = if format == 0 { 1 } else { 3 };
    let preset = num("preset", 5.0) as usize;
    let of = fffmpeg_hevcenc::options::effort(preset);
    let mut worth = of.worth.map(|v| v as f64);
    set("ask", &mut worth);
    let worth = worth.map(|v| v as f32);
    let mut by = of.worth_by.map(|v| v as f64);
    set("askby", &mut by);
    let worth_by = by.map(|v| v as f32);
    let mut lost = of.lost;
    set("lost", &mut lost);
    let effort = Effort {
        max_merge: num("mm", of.max_merge as f64) as usize,
        merges: num("merges", of.merges as f64) as usize,
        halves: num("halves", of.halves as f64) as u32,
        quarters: num("quarters", of.quarters as f64) as u32,
        intra: get("intra").map_or(of.intra, |v| {
            let v: Vec<usize> = v.split(',').map(|v| v.parse().unwrap()).collect();
            std::array::from_fn(|i| v[i.min(v.len() - 1)])
        }),
        chroma: num("chroma", of.chroma as f64) as usize,
        intra_inter: num("ii", of.intra_inter),
        intra_quarters: num("nxn", of.intra_quarters as u8 as f64) > 0.0,
        quarters_near: num("qn", of.quarters_near),
        both_near: num("bn", of.both_near),
        pair_near: num("pn", of.pair_near),
        heavy: num("heavy", of.heavy),
        sure: num("sure", of.sure),
        calm: [num("calm0", of.calm[0]), num("calm1", of.calm[1])],
        both: num("both", of.both as f64) as usize,
        tries: num("tries", of.tries as f64) as usize,
        near: num("near", of.near),
        parts: num("parts", of.parts),
        exact: num("exact", of.exact as u8 as f64) > 0.0,
        means: num("means", of.means as f64) as f32,
        worth,
        worth_by,
        lost,
        divide_best: num("divbest", of.divide_best as u8 as f64) > 0.0,
        around: num("around", of.around as f64) as usize,
        stripes: num("stripes", of.stripes as f64) as usize,
        corners: num("corners", of.corners as u8 as f64) > 0.0,
        brief: num("brief", of.brief as u8 as f64) > 0.0,
        bent: num("bent", of.bent as u8 as f64) > 0.0,
        plain_halves: num("ph", of.plain_halves as f64) as usize,
        same_lists: num("lists", of.same_lists as u8 as f64) > 0.0,
        sparse: num("sparse", of.sparse as f64) as usize,
        same_refs: num("same", of.same_refs as u8 as f64) > 0.0,
        finer_refs: num("finer", of.finer_refs),
        range: num("range", of.range as f64) as i32,
        plain: num("plain", of.plain as u8 as f64) > 0.0,
    };
    let mut tune = Tune::default();
    set("lambda", &mut tune.lambda);
    tune.psy = [num("psy", 0.8) as f32, num("psyq", 2.5) as f32];
    let mut noise = tune.noise.map(|v| v as f64);
    set("noise", &mut noise);
    tune.noise = noise.map(|v| v as f32);
    let mut by = tune.psy_by.map(|v| v as f64);
    set("psyby", &mut by);
    tune.psy_by = by.map(|v| v as f32);
    let look = get("crf").is_some() || get("kbps").is_some();
    let stream = Stream {
        width: w,
        height: h,
        format,
        depth,
        level: 0,
        high_tier: false,
        rate: fps_n as f64 / fps_d as f64,
        max_bits: 0.0,
        pictures: 1,
        reorder: 0,
        log2_ctb: num("ctb", 6.0) as u32,
        depth_inter: num("ti", 1.0) as u32,
        depth_intra: num("tu", 1.0) as u32,
        amp: effort.quarters < 7,
        sao: num("sao", 1.0) > 0.0,
        temporal_mvp: num("tmvp", 1.0) > 0.0,
        strong_smoothing: true,
        sign_hiding: num("sdh", 1.0) > 0.0,
        transform_skip: num("tskip", 1.0) > 0.0,
        weighted: look,
        adaptive_qp: look,
        qp_depth: if look { num("qg", 2.0) as u32 } else { 0 },
        chroma_qp: [num("cqp", 0.0) as i8; 2],
        deblock: num("deblock", 1.0) > 0.0,
        lossless: false,
        deblock_offsets: (num("beta", 0.0) as i8, num("tc", 0.0) as i8),
        sets: Vec::new(),
        ids: [0; 3],
        room: (0, 0),
        least: (0, 0),
        profile: None,
        layers: (1, true),
        vui: Vui { video_format: 5, timing: Some((fps_d, fps_n)), ..Vui::default() },
    };
    let mut plan = Fixed::new(num("qp", 30.0) as f32, num("group", 16.0) as i64, num("g", 250.0) as i64);
    let mut layers = plan.layers.map(|v| v as f64);
    set("layers", &mut layers);
    plan.layers = layers.map(|v| v as f32);
    plan.intra = num("iqp", plan.intra as f64) as f32;
    plan.refs = [num("refs", 2.0) as usize; 2];
    let mut params = Params::preset(w, h, preset);
    (params.fps, params.depth) = (fps_n as f64 / fps_d as f64, depth);
    params.rate = match get("kbps") {
        Some(v) => Rate::Average(v.parse::<f64>().unwrap() * 1000.0),
        None => Rate::Crf(num("crf", 28.0) as f32),
    };
    if let Some(size) = get("bufsize") {
        // kbit
        let size = size.parse::<f64>().unwrap() * 1000.0;
        params.buffer = Some(Buffer { size, rate: num("maxrate", 0.0) * 1000.0, start: num("init", 0.9) });
    }
    params.filler = num("filler", 0.0) > 0.0;
    let real = |k: &str, to: &mut f32| *to = num(k, *to as f64) as f32;
    real("crfo", &mut params.crf_offset);
    real("iqp", &mut params.intra_qp);
    real("aqs", &mut params.aq_strength);
    real("tree", &mut params.tree_strength);
    real("mid", &mut params.mid_cost);
    real("join", &mut params.join_cost);
    real("flat", &mut params.flat_qp);
    if num("calmqp", 1.0) == 0.0 {
        params.calm_qp = None;
    }
    let mut list = params.layer_qp.map(|v| v as f64);
    set("lqp", &mut list);
    params.layer_qp = list.map(|v| v as f32);
    let mut list = params.worth.map(|v| v as f64);
    set("lworth", &mut list);
    params.worth = list.map(|v| v as f32);
    (params.aq, params.tree) = (params.aq_strength > 0.0, params.tree_strength > 0.0);
    let mut list = params.aq_sides.map(|v| v as f64);
    set("sides", &mut list);
    params.aq_sides = list.map(|v| v as f32);
    let mut list = params.steady.map(|v| v as f64);
    set("steady", &mut list);
    params.steady = list.map(|v| v as f32);
    params.group = num("group", params.group as f64) as usize;
    params.adapt = num("adapt", params.adapt as u8 as f64) > 0.0;
    params.past_b = num("pastb", 1.0) > 0.0;
    params.refs = num("refs", params.refs as f64) as usize;
    if get("brefs").is_some() {
        params.b_refs = [num("brefs", 2.0) as usize; 2];
    }
    params.pictures = num("dpb", params.pictures as f64) as usize;
    params.lookahead = num("la", params.lookahead as f64) as usize;
    params.keyint = num("g", 250.0) as usize;
    params.open_gop = num("open", 1.0) > 0.0;
    params.weights = num("weights", 1.0) > 0.0;
    let (only, mut alone) = (num("only", 0.0) > 0.0, Look::new(params.clone(), None));
    let planner: Box<dyn Planner<P>> = if look { Box::new(Look::new(params, None)) } else { Box::new(plan) };
    let keep = get("rec");
    let cfg = Config {
        stream,
        effort,
        tune,
        annexb: true,
        repeat: true,
        delimiters: false,
        messages: Vec::new(),
        hash: None,
        fill: 0.0,
        keep_output: keep.is_some(),
        threads: num("threads", 1.0) as usize,
    };
    let mut e = Engine::<P>::new(cfg, planner);
    let mut out = std::io::BufWriter::new(std::fs::File::create(&args[2]).unwrap());
    let mut rec = keep.map(|n| std::io::BufWriter::new(std::fs::File::create(n).unwrap()));
    let start = std::time::Instant::now();
    let (mut bytes, mut count, mut next) = (0, 0, 0);
    let mut sse = [0u64; 3];
    let verbose = num("v", 0.0) > 0.0;
    let mut drain = |e: &mut Engine<P>| {
        while let Some(p) = e.out.pop_front() {
            bytes += p.data.len();
            count += 1;
            for c in 0..3 {
                sse[c] += p.sse[c];
            }
            if verbose {
                println!("{} {:?} qp {:.1} {} bytes sse {:?}", p.display, p.kind, p.qp, p.data.len(), p.sse);
            }
            out.write_all(&p.data).unwrap();
        }
        while let Some(i) = e.output.iter().position(|o| o.0 == next) {
            let (_, pic) = e.output.swap_remove(i);
            next += 1;
            for (c, p) in pic.planes.planes.iter().enumerate() {
                // (odd sizes cannot be told to decoders)
                let (sx, sy) = if c > 0 { shift } else { (0, 0) };
                for y in 0..h.next_multiple_of(1 << shift.1) >> sy {
                    for v in unsafe { p.row(0, y, w.next_multiple_of(1 << shift.0) >> sx) } {
                        let v = v.get() as u16;
                        rec.as_mut().unwrap().write_all(&v.to_le_bytes()[..if depth > 8 { 2 } else { 1 }]).unwrap();
                    }
                }
            }
        }
    };
    let (cw, ch) = if planes > 1 { (w.div_ceil(1 << shift.0), h.div_ceil(1 << shift.1)) } else { (0, 0) };
    let size = if depth > 8 { 2 } else { 1 };
    let mut raw = vec![0u8; (w * h + 2 * cw * ch) * size];
    let mut line = String::new();
    for _ in 0..num("n", 1e9) as usize {
        line.clear();
        if input.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        input.read_exact(&mut raw).unwrap();
        let v: Vec<P> = match size {
            1 => raw.iter().map(|v| P::new(*v as i32)).collect(),
            _ => raw.chunks(2).map(|v| P::new(u16::from_le_bytes([v[0], v[1]]) as i32)).collect(),
        };
        let (y, c) = v.split_at(w * h);
        let (u, v) = c.split_at(cw * ch);
        let view = View { planes: [y, u, v], stride: [w, cw, cw], width: w, height: h, shift, count: planes, depth };
        if only {
            // the look-ahead without an encoder, for its time
            Planner::<P>::push(&mut alone, view, false);
            while let Some(p) = Planner::<P>::next(&mut alone) {
                let _ = Planner::<P>::done(&mut alone, Done { coding: p.coding, bits: 1000, ..Done::default() });
            }
            continue;
        }
        e.push(view, false);
        drain(&mut e);
    }
    e.finish();
    drain(&mut e);
    let peak = (((1 << depth) - 1) as f64).powi(2);
    let psnr = |sse: u64, n: usize| 10.0 * (peak * (n * count) as f64 / sse.max(1) as f64).log10();
    println!(
        "{count} frames, {bytes} bytes, {:.2} s, psnr {:.3} {:.3} {:.3}",
        start.elapsed().as_secs_f64(),
        psnr(sse[0], w * h),
        psnr(sse[1], cw * ch),
        psnr(sse[2], cw * ch)
    );
}
