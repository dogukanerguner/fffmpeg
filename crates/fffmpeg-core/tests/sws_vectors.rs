//! The scaler and the format conversions against hashes of ffmpeg's output
//! (`scripts/sws_vectors.py` writes them).
use fffmpeg_core::sws::{Kernel, Params, Scaler};
use fffmpeg_core::{pixconv, ColorInfo, PixelFormat, VideoFrame};

fn noise(n: usize) -> Vec<u8> {
    let mut x = 12345u32;
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1664525).wrapping_add(1013904223);
            (x >> 24) as u8
        })
        .collect()
}

/// The picture of the vectors: noise in all bits that count.
fn picture(f: PixelFormat, w: usize, h: usize) -> VideoFrame {
    let mut data = noise(f.image_size(w, h));
    let mask = match f {
        PixelFormat::P010le => 0xffc0,
        _ => ((1u32 << f.desc().depth) - 1) as u16,
    };
    if f.bytes_per_sample() == 2 {
        for p in data.chunks_exact_mut(2) {
            p.copy_from_slice(&(u16::from_le_bytes([p[0], p[1]]) & mask).to_le_bytes());
        }
    }
    VideoFrame::from_packed_bytes(f, w, h, &data).expect("picture")
}

fn fnv(data: &[u8]) -> u64 {
    data.iter().fold(0xcbf29ce484222325, |h, b| (h ^ *b as u64).wrapping_mul(0x100000001b3))
}

fn params(flags: &str) -> Params {
    if flags == "bicublin" {
        return Params { chroma_kernel: Some(Kernel::Bilinear), ..Params::default() };
    }
    Params { kernel: Kernel::from_name(flags).expect("kernel"), ..Params::default() }
}

#[test]
fn pictures_are_those_of_swscale() {
    let text = include_str!("data/sws_vectors.txt");
    let mut bad = Vec::new();
    let mut n = 0;
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        let f: Vec<&str> = line.split(' ').collect();
        let num = |i: usize| f[i].parse::<usize>().expect("number");
        let fmt = |i: usize| PixelFormat::from_name(f[i]).expect("format");
        let (sf, sw, sh, df, dw, dh) = (fmt(0), num(1), num(2), fmt(3), num(4), num(5));
        let src = picture(sf, sw, sh);
        let out = if f[6] == "-" {
            pixconv::convert(&src, df).expect("conversion")
        } else {
            let c = ColorInfo::UNSPECIFIED;
            let s = Scaler::new((sf, sw, sh, c), (df, dw, dh, c), &params(f[6])).expect("scaler");
            let mut out = VideoFrame::new(df, dw, dh);
            assert!(s.run(&src, &mut out));
            out
        };
        n += 1;
        if format!("{:016x}", fnv(&out.to_packed_bytes())) != f[7] {
            bad.push(line);
        }
    }
    assert!(n > 1900);
    assert!(bad.is_empty(), "{} of {n} differ:\n{}", bad.len(), bad.join("\n"));
}

/// Whatever the size, the scaler neither panics nor leaves a part of the output unwritten.
#[test]
fn odd_geometries() {
    let c = ColorInfo::UNSPECIFIED;
    for (sf, df) in [("yuv420p", "yuv420p"), ("yuv420p", "rgb24"), ("bgr24", "yuv420p"), ("nv12", "rgba")] {
        let (sf, df) = (PixelFormat::from_name(sf).unwrap(), PixelFormat::from_name(df).unwrap());
        for (sw, sh) in [(1, 1), (2, 2), (3, 5), (17, 1), (1, 40), (250, 3)] {
            for (dw, dh) in [(1, 1), (2, 3), (5, 2), (40, 40), (3, 250)] {
                for k in [Kernel::DEFAULT, Kernel::Point, Kernel::Area, Kernel::Lanczos(3.0), Kernel::FastBilinear] {
                    let p = Params { kernel: k, ..Params::default() };
                    let mut src = VideoFrame::new(sf, sw, sh);
                    src.planes.iter_mut().for_each(|p| p.data.fill(128));
                    let Some(s) = Scaler::new((sf, sw, sh, c), (df, dw, dh, c), &p) else {
                        panic!("{sf} {sw}x{sh} -> {df} {dw}x{dh} {k:?}")
                    };
                    let mut out = VideoFrame::new(df, dw, dh);
                    assert!(s.run(&src, &mut out));
                    for (i, p) in out.planes.iter().enumerate() {
                        assert!(p.data.iter().all(|v| *v != 0), "{sf} {sw}x{sh} -> {df} {dw}x{dh} {k:?} plane {i}");
                    }
                    let mut other = VideoFrame::new(df, dw + 1, dh);
                    assert!(!s.run(&src, &mut other));
                }
            }
        }
    }
}
