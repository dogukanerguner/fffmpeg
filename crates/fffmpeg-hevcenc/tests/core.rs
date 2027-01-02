//! What decoders make of the streams is what the encoder predicts from, bit for bit.
use fffmpeg_core::{CodecId, CodecParameters, Frame, Options, Packet, PixelFormat, VideoFrame};
use fffmpeg_hevcenc::config::{Params, Rate};
use fffmpeg_hevcenc::dsp::Px;
use fffmpeg_hevcenc::engine::{Config, Engine, Fixed};
use fffmpeg_hevcenc::frame::{Picture, Tune};
use fffmpeg_hevcenc::headers::{Stream, Vui};
use fffmpeg_hevcenc::plan::{Planner, View};
use fffmpeg_hevcenc::planner::Look;
use fffmpeg_hevcenc::search::Effort;
use std::sync::Arc;

/// Samples of a picture: noise, shapes that move, or both side by side.
fn samples<P: Px>(w: usize, h: usize, n: usize, depth: u32, c: usize, kind: usize) -> Vec<P> {
    let max = (1 << depth) - 1;
    let mut seed = (n * 7 + c + 1) as u32;
    (0..w * h)
        .map(|i| {
            let (x, y) = ((i % w) as i32, (i / w) as i32);
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            let (mx, my) = (x + 3 * n as i32, y - n as i32);
            let shape = if (mx / 11 + my / 7) % 3 == 0 { max * 7 / 8 } else { (mx * 5 + my * 3) & (max / 3) };
            let v = match kind {
                0 => seed as i32 & max,
                1 => shape,
                _ if x < w as i32 / 2 => shape,
                _ => (shape + (seed as i32 & 31)).min(max),
            };
            P::new(v)
        })
        .collect()
}

struct Case {
    size: (usize, usize),
    frames: usize,
    depth: u32,
    qp: f32,
    kind: usize,
    threads: usize,
    effort: Effort,
    /// Quantisers from the look-ahead, for groups of tree blocks halved so often.
    groups: Option<u32>,
}

type Coded<P> = (Vec<(i64, bool, Vec<u8>)>, Vec<(i64, Arc<Picture<P>>)>);

fn encode<P: Px>(c: &Case) -> Coded<P> {
    let (w, h) = c.size;
    let stream = Stream {
        width: w,
        height: h,
        format: 1,
        depth: c.depth,
        level: 0,
        high_tier: false,
        rate: 25.0,
        max_bits: 0.0,
        pictures: 1,
        reorder: 0,
        log2_ctb: 6,
        depth_inter: 1,
        depth_intra: 1,
        amp: true,
        sao: true,
        temporal_mvp: true,
        strong_smoothing: true,
        sign_hiding: true,
        transform_skip: c.effort.plain,
        weighted: false,
        adaptive_qp: c.groups.is_some(),
        qp_depth: c.groups.unwrap_or(0),
        chroma_qp: [0; 2],
        deblock: true,
        lossless: false,
        deblock_offsets: (0, 0),
        sets: Vec::new(),
        ids: [0; 3],
        room: (0, 0),
        least: (0, 0),
        profile: None,
        layers: (1, true),
        vui: Vui::default(),
    };
    let cfg = Config {
        stream,
        effort: c.effort,
        tune: Tune::default(),
        annexb: true,
        repeat: true,
        delimiters: false,
        messages: Vec::new(),
        hash: None,
        fill: 0.0,
        keep_output: true,
        threads: c.threads,
    };
    let planner: Box<dyn Planner<P>> = match c.groups {
        Some(_) => Box::new(Look::new(
            Params { depth: c.depth, rate: Rate::Crf(c.qp), group: 4, weights: false, ..Params::new(w, h) },
            None,
        )),
        None => Box::new(Fixed::new(c.qp, 4, 7)),
    };
    let mut e = Engine::<P>::new(cfg, planner);
    for n in 0..c.frames {
        let (cw, ch) = (w / 2, h / 2);
        let y = samples::<P>(w, h, n, c.depth, 0, c.kind);
        let [u, v] = [1, 2].map(|p| samples::<P>(cw, ch, n, c.depth, p, c.kind));
        let view = View {
            planes: [&y, &u, &v],
            stride: [w, cw, cw],
            width: w,
            height: h,
            shift: (1, 1),
            count: 3,
            depth: c.depth,
        };
        e.push(view, false);
    }
    e.finish();
    e.output.sort_by_key(|o| o.0);
    (e.out.into_iter().map(|p| (p.display, p.key, p.data)).collect(), e.output)
}

fn decode(c: &Case, packets: &[(i64, bool, Vec<u8>)]) -> Vec<VideoFrame> {
    let format = if c.depth > 8 { PixelFormat::Yuv420p10le } else { PixelFormat::Yuv420p };
    let p = CodecParameters::video(CodecId::Hevc, c.size.0, c.size.1, format);
    let mut d = fffmpeg_hevc::make_decoder(&p, &Options::new()).unwrap();
    let mut out = Vec::new();
    for p in packets.iter().map(Some).chain([None]) {
        match p {
            Some((pts, key, data)) => {
                let p = Packet { data: data.clone(), pts: Some(*pts), key: *key, ..Default::default() };
                d.send_packet(&p).unwrap()
            }
            None => d.flush().unwrap(),
        }
        while let Ok(Frame::Video(f)) = d.receive_frame() {
            out.push(f);
        }
    }
    out
}

fn check<P: Px>(c: &Case) -> Coded<P> {
    let what = format!("{:?} {} bits, {} pictures, QP {}, kind {}", c.size, c.depth, c.frames, c.qp, c.kind);
    let coded = encode::<P>(c);
    let frames = decode(c, &coded.0);
    assert_eq!(frames.len(), c.frames, "{what}");
    for (f, (display, ours)) in frames.iter().zip(&coded.1) {
        for (i, p) in f.planes.iter().enumerate() {
            let s = (i > 0) as usize;
            let (w, h) = (c.size.0 >> s, c.size.1 >> s);
            for y in 0..h {
                // SAFETY: nobody writes the picture any more.
                let row = unsafe { ours.planes.planes[i].row(0, y, w) };
                let size = std::mem::size_of::<P>();
                let theirs = &p.data[y * p.stride..][..w * size];
                let same = row.iter().zip(theirs.chunks(size)).all(|(a, b)| {
                    a.get() == if size == 1 { b[0] as i32 } else { u16::from_le_bytes([b[0], b[1]]) as i32 }
                });
                assert!(same, "{what}: picture {display}, plane {i}, row {y}");
            }
        }
    }
    coded
}

const CASE: Case =
    Case { size: (144, 80), frames: 9, depth: 8, qp: 27.0, kind: 2, threads: 1, effort: Effort::MEDIUM, groups: None };

#[test]
fn all_quantisers() {
    for qp in 0..=51 {
        let kind = qp % 3;
        check::<u8>(&Case { size: (72, 72), frames: 5, qp: qp as f32, kind, ..CASE });
        check::<u16>(&Case { size: (72, 72), frames: 3, qp: qp as f32, kind, depth: 10, ..CASE });
    }
}

#[test]
fn all_sizes() {
    for size in [(2, 2), (8, 8), (16, 130), (64, 64), (66, 62), (200, 10), (130, 70)] {
        for frames in [1, 2, 9] {
            check::<u8>(&Case { size, frames, ..CASE });
        }
    }
}

#[test]
fn threads_change_nothing() {
    for (size, effort) in [((208, 272), Effort::MEDIUM), ((64, 300), fffmpeg_hevcenc::options::effort(2))] {
        let c = Case { size, frames: 12, effort, ..CASE };
        let one = check::<u8>(&c).0;
        for threads in [2, 5] {
            assert!(one == encode::<u8>(&Case { threads, ..c }).0, "{threads} threads");
        }
    }
}

#[test]
fn presets() {
    for preset in 0..10 {
        check::<u8>(&Case { effort: fffmpeg_hevcenc::options::effort(preset), frames: 6, ..CASE });
    }
}

#[test]
fn groups_of_quantisers() {
    for preset in [0, 2, 5] {
        for groups in 0..=3 {
            let effort = fffmpeg_hevcenc::options::effort(preset);
            check::<u8>(&Case { groups: Some(groups), effort, frames: 6, ..CASE });
        }
    }
}
