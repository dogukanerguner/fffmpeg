//! Times the kernels against the scalar code: `kernels [name]`. Nanoseconds by call.
use fffmpeg_hevcenc::dsp::{self, scalar, Edges, Px};
use std::hint::black_box;
use std::time::Instant;

const S: usize = 160;
const AT: usize = 20 * S + 20;

/// The best of several runs.
fn time(mut f: impl FnMut()) -> f64 {
    let mut best = f64::MAX;
    let mut n = 1;
    for _ in 0..12 {
        let t = Instant::now();
        for _ in 0..n {
            f();
        }
        let s = t.elapsed().as_secs_f64();
        if s > 2e-4 {
            best = best.min(s / n as f64);
        } else {
            n *= 4;
        }
    }
    best * 1e9
}

fn run<P: Px>(depth: u32, only: &str) {
    let mut seed = 1u32;
    let mut random = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 12) as i32
    };
    let max = (1 << depth) - 1;
    // (differences as of a fair prediction)
    let a: Vec<P> = (0..S * 120).map(|i| P::new((i as i32 % 97 + random() % 32).min(max))).collect();
    let b: Vec<P> = a.iter().map(|v| P::new((v.get() + random() % 9 - 4).clamp(0, max))).collect();
    let (p, q) = (a[AT..].as_ptr(), b[AT + 1..].as_ptr());
    let mut out = vec![P::default(); S * S];
    let d = out.as_mut_ptr();
    let mut r = vec![0i16; 4096];
    let rp = r.as_mut_ptr();
    let mut e = Edges { left: [0; 129], top: [0; 129] };
    for i in 0..129 {
        (e.left[i], e.top[i]) = (a[i].get() as u16, a[200 + i].get() as u16);
    }
    e.top[0] = e.left[0];
    let show = |name: &str, one: &mut dyn FnMut(), two: &mut dyn FnMut()| {
        if name.contains(only) {
            let (s, n) = (time(one), time(two));
            println!("{depth:2} bits {name:22}{s:9.1}{n:9.1}  x{:.1}", s / n);
        }
    };
    macro_rules! bench {
        ($name:ident($($arg:expr),*), $what:expr) => {
            show(&format!("{} {}", stringify!($name), $what),
                // SAFETY: the blocks are inside the buffers.
                &mut || unsafe { let _ = black_box(scalar::$name($(black_box($arg)),*)); },
                // SAFETY: as above.
                &mut || unsafe { let _ = black_box(dsp::$name($(black_box($arg)),*)); })
        };
    }
    for (w, h) in [(4, 4), (8, 8), (16, 16), (32, 32), (64, 64)] {
        bench!(sad(p, S, q, S, w, h), w);
        bench!(sad_x4(p, S, [q, q, q, q], S, w, h), w);
        bench!(sad_mean(p, S, [q, q], [S, S], w, h), w);
        bench!(satd(p, S, q, S, w, h), w);
        bench!(sse(p, S, q, S, w, h), w);
        bench!(residual(p, S, q, S, rp, 64, w, h), w);
        bench!(add(p, S, rp.cast_const(), 64, d, S, w, h, depth), w);
        bench!(mean(p, S, q, S, d, S, w, h), w);
        bench!(twice_less(p, S, q, S, d, S, w, h, depth), w);
        bench!(moments(p, S, w, h), w);
        if w > 4 {
            bench!(texture(p, S, w, h), w);
            bench!(psy(p, S, q, S, w, h), w);
        }
        if w > 16 {
            bench!(sao_edge(p, S, q, S, w, h, 1), w);
            bench!(sao_band(p, S, q, S, w, h, depth), w);
        }
    }
    let (mut one, mut two) = ([0u8; 64], [0u8; 64]);
    show(
        "halve 64",
        // SAFETY: the rows are inside the buffers.
        &mut || unsafe { scalar::halve(black_box(p), S, black_box(&mut one), depth) },
        // SAFETY: as above.
        &mut || unsafe { dsp::halve(black_box(p), S, black_box(&mut two), depth) },
    );
    let mut c = [0i16; 1024];
    let (mut l, mut l2) = ([0i16; 1024], [0i16; 1024]);
    for log2 in 2..6u32 {
        let n = 1usize << log2;
        // SAFETY: the blocks are inside the buffers.
        unsafe { dsp::residual(p, S, q, S, rp, 64, n, n) };
        let k = n * n;
        show(&format!("dct {n}"), &mut || scalar::dct(black_box(&r), 64, black_box(&mut c), log2, depth), &mut || {
            dsp::dct(black_box(&r), 64, black_box(&mut l), log2, depth)
        });
        show(
            &format!("quantise {n}"),
            &mut || _ = black_box(scalar::quantise(black_box(&c[..k]), &mut l[..k], 20560, 1 << 16, 18)),
            &mut || _ = black_box(dsp::quantise(black_box(&c[..k]), &mut l2[..k], 20560, 1 << 16, 18)),
        );
        show(
            &format!("dequantise {n}"),
            &mut || scalar::dequantise(black_box(&c[..k]), black_box(&mut l[..k]), 51, 1),
            &mut || dsp::dequantise(black_box(&c[..k]), black_box(&mut l2[..k]), 30, log2, depth),
        );
        show(&format!("sse_i16 {n}"), &mut || _ = black_box(scalar::sse_i16(black_box(&c[..k]), &r[..k])), &mut || {
            _ = black_box(dsp::sse_i16(black_box(&c[..k]), &r[..k]))
        });
        let mut costs = [0; 35];
        show(
            &format!("35 intra modes {n}"),
            &mut || {
                let mut t = [P::default(); 1024];
                for m in 0..35 {
                    // SAFETY: as above.
                    unsafe {
                        dsp::intra(t.as_mut_ptr(), n, black_box(&e), log2, m, n < 32, depth);
                        black_box(scalar::satd(p, S, t.as_ptr(), n, n, n));
                    }
                }
            },
            // SAFETY: as above.
            &mut || unsafe { dsp::intra_costs(p, S, black_box(&e), &e, log2, (1 << 35) - 1, depth, &mut costs) },
        );
    }
}

fn main() {
    let only = std::env::args().nth(1).unwrap_or_default();
    println!("                              scalar  vectors");
    run::<u8>(8, &only);
    run::<u16>(10, &only);
}
