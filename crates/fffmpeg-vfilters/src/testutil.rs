//! In-crate test harness: instantiates filters through a `Registry` and drives them.
use crate::util;
use fffmpeg_core::{ColorInfo, Filter, Frame, LinkInfo, PixelFormat, Rational, Registry, VideoFrame};

pub fn reg() -> Registry {
    let mut r = Registry::new();
    crate::register(&mut r);
    r
}

/// Deterministic pseudo-random picture; `seed` is also used as its pts (time base 1/25).
pub fn pattern(fmt: PixelFormat, w: usize, h: usize, seed: i64) -> VideoFrame {
    let mut f = VideoFrame::new(fmt, w, h);
    let depth = fmt.desc().depth as u32;
    let wide = fmt.bytes_per_sample() == 2;
    for (p, plane) in f.planes.iter_mut().enumerate() {
        let mut s = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ ((p as u64 + 1) << 32) ^ 0xABCD;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 40) as u32
        };
        if wide {
            for c in plane.data.chunks_exact_mut(2) {
                let v = (next() & ((1 << depth) - 1)) as u16;
                c.copy_from_slice(&v.to_le_bytes());
            }
        } else {
            for b in plane.data.iter_mut() {
                *b = next() as u8;
            }
        }
    }
    f.pts = Some(seed);
    f.duration = 1;
    f.time_base = Rational::new(1, 25);
    f
}

/// A single-colour picture.
pub fn flat(fmt: PixelFormat, w: usize, h: usize, rgba: [u8; 4]) -> VideoFrame {
    let mut f = VideoFrame::new(fmt, w, h);
    let fill = util::fill_color(fmt, &ColorInfo::UNSPECIFIED, rgba);
    util::fill_frame(&mut f, &fill);
    f.pts = Some(0);
    f.duration = 1;
    f.time_base = Rational::new(1, 25);
    f
}

/// A tiny Gray8 picture from explicit rows.
pub fn gray(rows: &[&[u8]], pts: i64) -> VideoFrame {
    let (w, h) = (rows[0].len(), rows.len());
    let mut f = VideoFrame::new(PixelFormat::Gray8, w, h);
    for (y, r) in rows.iter().enumerate() {
        f.planes[0].data[y * w..(y + 1) * w].copy_from_slice(r);
    }
    f.pts = Some(pts);
    f.duration = 1;
    f.time_base = Rational::new(1, 25);
    f
}

pub fn link_of(f: &VideoFrame) -> LinkInfo {
    let mut l = LinkInfo::video(f.width, f.height, f.format, Rational::new(25, 1), f.time_base);
    l.color = f.color;
    l.sar = f.sar;
    l
}

/// Configure a filter for the given inputs and push everything through:
/// frames are fed round-robin over the pads, then every pad gets EOF, then `flush`.
pub fn run_filter(
    filter: &mut Box<dyn Filter>,
    links: &[LinkInfo],
    inputs: Vec<Vec<Frame>>,
) -> (Vec<LinkInfo>, Vec<(usize, Frame)>) {
    let outs = filter.configure(links).expect("configure");
    let mut out = Vec::new();
    let mut iters: Vec<_> = inputs.into_iter().map(|v| v.into_iter()).collect();
    let mut live = vec![true; iters.len()];
    while live.iter().any(|l| *l) {
        for (pad, it) in iters.iter_mut().enumerate() {
            if !live[pad] {
                continue;
            }
            match it.next() {
                Some(f) => {
                    if !filter.is_done() {
                        filter.push(pad, f, &mut out).expect("push");
                    }
                }
                None => {
                    live[pad] = false;
                    filter.input_eof(pad, &mut out).expect("input_eof");
                }
            }
        }
    }
    filter.flush(&mut out).expect("flush");
    (outs, out)
}

/// Run a single-input, single-output video filter.
pub fn run1(name: &str, args: &str, frames: &[VideoFrame]) -> (LinkInfo, Vec<VideoFrame>) {
    let mut f = reg().make_filter(name, args).unwrap_or_else(|e| panic!("make {name}={args}: {e}"));
    let link = link_of(&frames[0]);
    let (outs, out) = run_filter(&mut f, &[link], vec![frames.iter().cloned().map(Frame::Video).collect()]);
    (outs[0].clone(), out.into_iter().map(|(_, f)| f.into_video().unwrap()).collect())
}

/// Run a multi-input video filter; returns the frames of every output pad.
pub fn run_n(name: &str, args: &str, inputs: &[Vec<VideoFrame>]) -> (Vec<LinkInfo>, Vec<(usize, VideoFrame)>) {
    let mut f = reg().make_filter(name, args).unwrap_or_else(|e| panic!("make {name}={args}: {e}"));
    let links: Vec<LinkInfo> = inputs.iter().map(|v| link_of(&v[0])).collect();
    let ins = inputs.iter().map(|v| v.iter().cloned().map(Frame::Video).collect()).collect();
    let (outs, out) = run_filter(&mut f, &links, ins);
    (outs, out.into_iter().map(|(p, f)| (p, f.into_video().unwrap())).collect())
}

/// Pull up to `max` frames from a source filter.
pub fn pull_all(name: &str, args: &str, max: usize) -> (LinkInfo, Vec<VideoFrame>) {
    let mut f = reg().make_filter(name, args).unwrap_or_else(|e| panic!("make {name}={args}: {e}"));
    let outs = f.configure(&[]).expect("configure");
    let mut frames = Vec::new();
    let mut out = Vec::new();
    while frames.len() < max {
        match f.pull(&mut out) {
            Ok(()) => frames.extend(out.drain(..).map(|(_, f)| f.into_video().unwrap())),
            Err(e) if e.is_eof() => break,
            Err(e) => panic!("pull: {e}"),
        }
    }
    (outs[0].clone(), frames)
}

pub fn pts_of(frames: &[VideoFrame]) -> Vec<i64> {
    frames.iter().map(|f| f.pts.unwrap_or(i64::MIN)).collect()
}
