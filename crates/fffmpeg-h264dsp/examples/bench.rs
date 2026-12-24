//! Micro-benchmark: ns per call for the scalar reference and the best
//! implementation of every kernel.
//!
//! ```text
//! cargo run --release -p fffmpeg-h264dsp --example bench [filter]
//! ```
//!
//! When compiled with `--cfg ffneon` (see `tests/support/ffneon.rs`) a third
//! column times FFmpeg's hand-written NEON kernels on the same data.

use fffmpeg_h264dsp::Dsp;
use std::hint::black_box;
use std::time::Instant;

#[cfg(all(ffneon, target_arch = "aarch64"))]
#[path = "../tests/support/ffneon.rs"]
mod ffneon;

const S: usize = 64;
const ROWS: usize = 128;
const OFF: usize = 16 * S + 16;
/// Number of destinations the kernels rotate over. Writing the same block
/// on every call would chain consecutive calls through store-to-load
/// forwarding and measure latency instead of throughput.
const K: usize = 8;

/// Offset of destination `i` (16x16 blocks with room for filter margins).
#[inline(always)]
fn at(i: usize) -> usize {
    let i = i % K;
    (i / 2) * 24 * S + (i % 2) * 24
}

/// Best-of-N time of one call of `f`, in nanoseconds. `f` receives the call
/// index so that it can rotate over several destinations.
fn time(f: &mut dyn FnMut(usize)) -> f64 {
    let mut n = 256usize;
    loop {
        let t = Instant::now();
        for i in 0..n {
            f(i);
        }
        if t.elapsed().as_micros() >= 300 {
            break;
        }
        n *= 2;
    }
    let mut best = f64::MAX;
    for _ in 0..25 {
        let t = Instant::now();
        for i in 0..n {
            f(i);
        }
        best = best.min(t.elapsed().as_nanos() as f64 / n as f64);
    }
    best
}

struct Table {
    filter: Option<String>,
}

impl Table {
    fn row(&self, name: &str, cols: [Option<&mut dyn FnMut(usize)>; 3]) {
        if let Some(f) = &self.filter {
            if !name.contains(f.as_str()) {
                return;
            }
        }
        let mut t = [f64::NAN; 3];
        for (slot, c) in t.iter_mut().zip(cols) {
            if let Some(c) = c {
                *slot = time(c);
            }
        }
        let fmt = |v: f64| if v.is_nan() { "      -".to_string() } else { format!("{v:7.2}") };
        let ratio = |a: f64, b: f64| {
            if a.is_nan() || b.is_nan() {
                "     -".to_string()
            } else {
                format!("{:5.2}x", a / b)
            }
        };
        println!(
            "{name:<28} {} {} {}   {}   {}",
            fmt(t[0]),
            fmt(t[1]),
            fmt(t[2]),
            ratio(t[0], t[1]),
            ratio(t[2], t[1]),
        );
    }
}

fn image(seed: u32, smooth: bool) -> Vec<u8> {
    let mut s = seed;
    let mut v = 128i32;
    (0..S * ROWS)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            if smooth {
                v = (v + ((s >> 28) as i32 % 3) - 1).clamp(0, 255);
                v as u8
            } else {
                (s >> 24) as u8
            }
        })
        .collect()
}

#[cfg(all(ffneon, target_arch = "aarch64"))]
macro_rules! ff {
    ($e:expr) => {
        Some($e as &mut dyn FnMut(usize))
    };
}
#[cfg(not(all(ffneon, target_arch = "aarch64")))]
macro_rules! ff {
    ($e:expr) => {
        None
    };
}

fn main() {
    let table = Table { filter: std::env::args().nth(1) };
    let s = black_box(Dsp::scalar());
    let n = black_box(Dsp::best());
    let src = image(1, false);
    let mut dst = image(2, false);
    let mut pic = image(3, true);
    let sp = unsafe { src.as_ptr().add(OFF) };
    let dp = unsafe { dst.as_mut_ptr().add(OFF) };
    let pp = unsafe { pic.as_mut_ptr().add(OFF) };
    let st = S as isize;
    let mut blk = [0i16; 64];
    let bp = blk.as_mut_ptr();

    println!(
        "{:<28} {:>7} {:>7} {:>7}   {:>6}   {:>6}",
        "kernel (ns/call)", "scalar", "best", "ffmpeg", "sc/bst", "ff/bst"
    );

    // --- inverse transforms ---
    macro_rules! idct {
        ($name:literal, $field:ident, $ffn:ident) => {
            table.row(
                $name,
                [
                    Some(&mut |k: usize| unsafe { (s.$field)(dp.add(at(k)), st, black_box(bp)) }),
                    Some(&mut |k: usize| unsafe { (n.$field)(dp.add(at(k)), st, black_box(bp)) }),
                    ff!(&mut |k: usize| unsafe { ffneon::$ffn(dp.add(at(k)), black_box(bp), S as i32) }),
                ],
            );
        };
    }
    idct!("idct4_add", idct4_add, ff_h264_idct_add_neon);
    idct!("idct4_add_tr", idct4_add_tr, ff_h264_idct_add_neon);
    idct!("idct4_dc_add", idct4_dc_add, ff_h264_idct_dc_add_neon);
    idct!("idct8_add", idct8_add, ff_h264_idct8_add_neon);
    idct!("idct8_add_tr", idct8_add_tr, ff_h264_idct8_add_neon);
    idct!("idct8_dc_add", idct8_dc_add, ff_h264_idct8_dc_add_neon);

    // --- luma MC ---
    let names = ["16x16", "8x8", "4x4"];
    for (op, st_tab, nt_tab) in [("put", &s.put_qpel, &n.put_qpel), ("avg", &s.avg_qpel, &n.avg_qpel)] {
        for size in 0..3 {
            for pos in 0..16 {
                let (mx, my) = (pos & 3, pos >> 2);
                let (sf, nf) = (black_box(st_tab[size][pos]), black_box(nt_tab[size][pos]));
                #[cfg(all(ffneon, target_arch = "aarch64"))]
                let fff = if size < 2 {
                    Some(black_box(if op == "put" { ffneon::PUT_QPEL[size][pos] } else { ffneon::AVG_QPEL[size][pos] }))
                } else {
                    None
                };
                #[cfg(all(ffneon, target_arch = "aarch64"))]
                let mut ffc = |k: usize| unsafe { (fff.unwrap())(dp.add(at(k)), sp, st) };
                #[cfg(all(ffneon, target_arch = "aarch64"))]
                let third: Option<&mut dyn FnMut(usize)> = if fff.is_some() { Some(&mut ffc) } else { None };
                #[cfg(not(all(ffneon, target_arch = "aarch64")))]
                let third: Option<&mut dyn FnMut(usize)> = None;
                table.row(
                    &format!("{op}_qpel {} mc{mx}{my}", names[size]),
                    [
                        Some(&mut |k: usize| unsafe { sf(dp.add(at(k)), sp, st) }),
                        Some(&mut |k: usize| unsafe { nf(dp.add(at(k)), sp, st) }),
                        third,
                    ],
                );
            }
        }
    }
    let rect = ["16x8", "8x16", "8x4", "4x8"];
    for (shape, name) in rect.iter().enumerate() {
        for pos in [0usize, 2, 8, 10, 5, 9] {
            let (sf, nf) = (black_box(s.put_qpel_rect[shape][pos]), black_box(n.put_qpel_rect[shape][pos]));
            table.row(
                &format!("put_qpel {name} mc{}{}", pos & 3, pos >> 2),
                [
                    Some(&mut |k: usize| unsafe { sf(dp.add(at(k)), sp, st) }),
                    Some(&mut |k: usize| unsafe { nf(dp.add(at(k)), sp, st) }),
                    None,
                ],
            );
        }
    }

    // --- chroma MC ---
    for (i, (w, h)) in [(8, 8), (4, 4), (2, 2)].iter().enumerate() {
        for (mx, my) in [(0, 0), (4, 0), (0, 4), (3, 5)] {
            for avg in [false, true] {
                let (sf, nf) =
                    if avg { (s.avg_chroma[i], n.avg_chroma[i]) } else { (s.put_chroma[i], n.put_chroma[i]) };
                #[cfg(all(ffneon, target_arch = "aarch64"))]
                let fff = black_box(if avg { ffneon::AVG_CHROMA[i] } else { ffneon::PUT_CHROMA[i] });
                let (mx, my, h) = (black_box(mx), black_box(my), black_box(*h));
                table.row(
                    &format!("{}_chroma{w} h={h} ({mx},{my})", if avg { "avg" } else { "put" }),
                    [
                        Some(&mut |k: usize| unsafe { sf(dp.add(at(k)), sp, st, h, mx, my) }),
                        Some(&mut |k: usize| unsafe { nf(dp.add(at(k)), sp, st, h, mx, my) }),
                        ff!(&mut |k: usize| unsafe { fff(dp.add(at(k)), sp, st, h, mx, my) }),
                    ],
                );
            }
        }
    }

    // --- weighted prediction ---
    #[cfg(all(ffneon, target_arch = "aarch64"))]
    let fw: [ffneon::Weight; 3] = [
        ffneon::ff_weight_h264_pixels_16_neon,
        ffneon::ff_weight_h264_pixels_8_neon,
        ffneon::ff_weight_h264_pixels_4_neon,
    ];
    #[cfg(all(ffneon, target_arch = "aarch64"))]
    let fb: [ffneon::Biweight; 3] = [
        ffneon::ff_biweight_h264_pixels_16_neon,
        ffneon::ff_biweight_h264_pixels_8_neon,
        ffneon::ff_biweight_h264_pixels_4_neon,
    ];
    for (i, (w, h, o)) in [(16, 16, 0), (16, 16, -2), (8, 8, 0), (8, 8, 3), (4, 4, 0)].iter().enumerate() {
        let i = [0, 0, 1, 1, 2][i];
        let (h, ld, wt, o) = (black_box(*h), black_box(5), black_box(33), black_box(*o));
        #[cfg(all(ffneon, target_arch = "aarch64"))]
        let (fwf, fbf) = (black_box(fw[i]), black_box(fb[i]));
        table.row(
            &format!("weight{w} h={h} o={o}"),
            [
                Some(&mut |k: usize| unsafe { (s.weight[i])(dp.add(at(k)), st, h, ld, wt, o) }),
                Some(&mut |k: usize| unsafe { (n.weight[i])(dp.add(at(k)), st, h, ld, wt, o) }),
                ff!(&mut |k: usize| unsafe { fwf(dp.add(at(k)), st, h, ld, wt, o) }),
            ],
        );
        table.row(
            &format!("biweight{w} h={h} o={o}"),
            [
                Some(&mut |k: usize| unsafe { (s.biweight[i])(dp.add(at(k)), sp, st, h, ld, wt, 64 - wt, o) }),
                Some(&mut |k: usize| unsafe { (n.biweight[i])(dp.add(at(k)), sp, st, h, ld, wt, 64 - wt, o) }),
                ff!(&mut |k: usize| unsafe { fbf(dp.add(at(k)), sp as *mut u8, st, h, ld, wt, 64 - wt, 2 * o) }),
            ],
        );
    }

    // --- deblocking ---
    let mut tc0 = black_box([1i8, 2, 0, 3]);
    let mut tc1 = black_box([2i8, 3, 1, 4]);
    let (alpha, beta) = (black_box(40), black_box(8));
    let _ = (&mut tc0, &mut tc1);
    // Every call first restores the samples around the edge from a pristine
    // copy, so all implementations filter the same, realistic data; the
    // "restore only" rows give the cost of that step.
    let pristine = pic.clone();
    let qp = unsafe { pristine.as_ptr().add(OFF) };
    #[inline(always)]
    unsafe fn restore(dst: *mut u8, src: *const u8, vertical_edge: bool) {
        if vertical_edge {
            for r in 0..16 {
                let o = r * S as isize - 4;
                (dst.offset(o) as *mut u64).write_unaligned((src.offset(o) as *const u64).read_unaligned());
            }
        } else {
            for r in -4..4 {
                let o = r * S as isize;
                (dst.offset(o) as *mut u128).write_unaligned((src.offset(o) as *const u128).read_unaligned());
            }
        }
    }
    for vert in [false, true] {
        table.row(
            if vert { "restore only (h rows)" } else { "restore only (v rows)" },
            [None, Some(&mut |k: usize| unsafe { restore(black_box(pp.add(at(k))), qp.add(at(k)), vert) }), None],
        );
    }
    macro_rules! lf {
        ($name:literal, $vert:literal, $field:ident, $ffn:ident, $tc:ident) => {
            table.row(
                $name,
                [
                    Some(&mut |k: usize| unsafe {
                        let p = pp.add(at(k));
                        restore(p, qp.add(at(k)), $vert);
                        (s.$field)(p, st, alpha, beta, tc0.as_ptr())
                    }),
                    Some(&mut |k: usize| unsafe {
                        let p = pp.add(at(k));
                        restore(p, qp.add(at(k)), $vert);
                        (n.$field)(p, st, alpha, beta, tc0.as_ptr())
                    }),
                    ff!(&mut |k: usize| unsafe {
                        let p = pp.add(at(k));
                        restore(p, qp.add(at(k)), $vert);
                        ffneon::$ffn(p, st, alpha, beta, $tc.as_ptr() as *mut i8)
                    }),
                ],
            );
        };
    }
    macro_rules! lfi {
        ($name:literal, $vert:literal, $field:ident, $ffn:ident) => {
            table.row(
                $name,
                [
                    Some(&mut |k: usize| unsafe {
                        let p = pp.add(at(k));
                        restore(p, qp.add(at(k)), $vert);
                        (s.$field)(p, st, alpha, beta)
                    }),
                    Some(&mut |k: usize| unsafe {
                        let p = pp.add(at(k));
                        restore(p, qp.add(at(k)), $vert);
                        (n.$field)(p, st, alpha, beta)
                    }),
                    ff!(&mut |k: usize| unsafe {
                        let p = pp.add(at(k));
                        restore(p, qp.add(at(k)), $vert);
                        ffneon::$ffn(p, st, alpha, beta)
                    }),
                ],
            );
        };
    }
    lf!("loop_luma_v", false, loop_luma_v, ff_h264_v_loop_filter_luma_neon, tc0);
    lf!("loop_luma_h", true, loop_luma_h, ff_h264_h_loop_filter_luma_neon, tc0);
    lfi!("loop_luma_intra_v", false, loop_luma_intra_v, ff_h264_v_loop_filter_luma_intra_neon);
    lfi!("loop_luma_intra_h", true, loop_luma_intra_h, ff_h264_h_loop_filter_luma_intra_neon);
    lf!("loop_chroma_v", false, loop_chroma_v, ff_h264_v_loop_filter_chroma_neon, tc1);
    lf!("loop_chroma_h", true, loop_chroma_h, ff_h264_h_loop_filter_chroma_neon, tc1);
    lfi!("loop_chroma_intra_v", false, loop_chroma_intra_v, ff_h264_v_loop_filter_chroma_intra_neon);
    lfi!("loop_chroma_intra_h", true, loop_chroma_intra_h, ff_h264_h_loop_filter_chroma_intra_neon);
}
