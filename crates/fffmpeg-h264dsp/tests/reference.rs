//! Hand-computed vectors for the scalar reference, derived from the formulas
//! of the standard. These make the reference trustworthy on its own; the
//! SIMD kernels are then compared against it in `neon_vs_scalar.rs`.

#![allow(clippy::needless_range_loop)]

use fffmpeg_h264dsp::{scalar, Dsp, RECT_16X8, RECT_4X8, RECT_8X16, RECT_8X4};

const S: usize = 32;

fn flat(v: u8) -> Vec<u8> {
    vec![v; S * S]
}

fn block(buf: &[u8], x: usize, y: usize, w: usize, h: usize) -> Vec<Vec<u8>> {
    (0..h).map(|r| buf[(y + r) * S + x..(y + r) * S + x + w].to_vec()).collect()
}

#[test]
fn idct4_vectors() {
    unsafe {
        // DC only: constant (64 + 32) >> 6 = 1.
        let mut d = flat(100);
        let mut b = [0i16; 16];
        b[0] = 64;
        scalar::idct4_add(d.as_mut_ptr().add(S + 1), S as isize, b.as_mut_ptr());
        assert_eq!(block(&d, 1, 1, 4, 4), vec![vec![101u8; 4]; 4]);
        assert_eq!(b, [0; 16]);
        // Nothing outside the block is written.
        assert_eq!(d.iter().filter(|&&v| v != 100).count(), 16);

        // DC 320 + first horizontal AC 128: row = [448, 384, 256, 192],
        // columns constant, (x + 32) >> 6 = [7, 6, 4, 3].
        let mut d = flat(100);
        let mut b = [0i16; 16];
        b[0] = 320;
        b[1] = 128;
        scalar::idct4_add(d.as_mut_ptr(), S as isize, b.as_mut_ptr());
        assert_eq!(block(&d, 0, 0, 4, 4), vec![vec![107u8, 106, 104, 103]; 4]);

        // Single coefficient at row 1, column 0 (raster index 4), value 64:
        // rows get (64, 32, -32, -64) -> +1, +1, 0, -1.
        let mut d = flat(100);
        let mut b = [0i16; 16];
        b[4] = 64;
        scalar::idct4_add(d.as_mut_ptr(), S as isize, b.as_mut_ptr());
        assert_eq!(block(&d, 0, 0, 4, 4), vec![vec![101u8; 4], vec![101; 4], vec![100; 4], vec![99; 4]]);

        // The transposed entry treats index 1 as row 1, column 0.
        let mut d = flat(100);
        let mut b = [0i16; 16];
        b[1] = 64;
        scalar::idct4_add_tr(d.as_mut_ptr(), S as isize, b.as_mut_ptr());
        assert_eq!(block(&d, 0, 0, 4, 4), vec![vec![101u8; 4], vec![101; 4], vec![100; 4], vec![99; 4]]);

        // Clipping.
        let mut d = flat(250);
        let mut b = [0i16; 16];
        b[0] = 320;
        b[1] = 128;
        scalar::idct4_add(d.as_mut_ptr(), S as isize, b.as_mut_ptr());
        assert_eq!(block(&d, 0, 0, 4, 1), vec![vec![255u8, 255, 254, 253]]);

        // DC shortcut: (-100 + 32) >> 6 = -2.
        let mut d = flat(1);
        let mut b = [0i16; 16];
        b[0] = -100;
        scalar::idct4_dc_add(d.as_mut_ptr(), S as isize, b.as_mut_ptr());
        assert_eq!(block(&d, 0, 0, 4, 4), vec![vec![0u8; 4]; 4]);
        assert_eq!(b[0], 0);
    }
}

#[test]
fn idct8_vectors() {
    unsafe {
        let mut d = flat(100);
        let mut b = [0i16; 64];
        b[0] = 64;
        scalar::idct8_add(d.as_mut_ptr().add(S + 1), S as isize, b.as_mut_ptr());
        assert_eq!(block(&d, 1, 1, 8, 8), vec![vec![101u8; 8]; 8]);
        assert_eq!(d.iter().filter(|&&v| v != 100).count(), 64);
        assert_eq!(b, [0; 64]);

        // Coefficient (row 0, column 1) = 64. Row transform:
        // e3 = 64, e5 = -64, e7 = 96, e1 = 0; f1 = 24, f3 = 48, f5 = 80,
        // f7 = 96; g = [96, 80, 48, 24, -24, -48, -80, -96].
        // (g + 32) >> 6 = [2, 1, 1, 0, 0, -1, -1, -1].
        let mut d = flat(100);
        let mut b = [0i16; 64];
        b[1] = 64;
        scalar::idct8_add(d.as_mut_ptr(), S as isize, b.as_mut_ptr());
        let row = vec![102u8, 101, 101, 100, 100, 99, 99, 99];
        assert_eq!(block(&d, 0, 0, 8, 8), vec![row.clone(); 8]);

        // Same coefficient through the transposed entry: pattern goes down.
        let mut d = flat(100);
        let mut b = [0i16; 64];
        b[1] = 64;
        scalar::idct8_add_tr(d.as_mut_ptr(), S as isize, b.as_mut_ptr());
        let got = block(&d, 0, 0, 8, 8);
        for (y, r) in got.iter().enumerate() {
            assert_eq!(r, &vec![row[y]; 8]);
        }

        let mut d = flat(100);
        let mut b = [0i16; 64];
        b[0] = 1000; // (1000 + 32) >> 6 = 16
        scalar::idct8_dc_add(d.as_mut_ptr(), S as isize, b.as_mut_ptr());
        assert_eq!(block(&d, 0, 0, 8, 8), vec![vec![116u8; 8]; 8]);
    }
}

unsafe fn put(size: usize, mx: usize, my: usize, src: &[u8], x: usize, y: usize) -> Vec<u8> {
    let mut d = flat(0xAA);
    (scalar::PUT_QPEL[size][my * 4 + mx])(d.as_mut_ptr().add(8 * S + 8), src.as_ptr().add(y * S + x), S as isize);
    d
}

#[test]
fn qpel_flat_is_identity() {
    let src = flat(77);
    for size in 0..3 {
        let n = 16 >> size;
        for pos in 0..16 {
            unsafe {
                let d = put(size, pos & 3, pos >> 2, &src, 8, 8);
                assert_eq!(block(&d, 8, 8, n, n), vec![vec![77u8; n]; n]);
                assert_eq!(d.iter().filter(|&&v| v != 0xAA).count(), n * n);
            }
        }
    }
}

#[test]
fn qpel_horizontal_impulse() {
    // One column of value 32 at x = 13: b(x) = tap[15 - x] * 32 rounded.
    let mut src = flat(0);
    for y in 0..S {
        src[y * S + 13] = 32;
    }
    unsafe {
        // Block starts at x = 8: columns 8..16.
        let d = put(1, 2, 0, &src, 8, 8);
        assert_eq!(block(&d, 8, 8, 8, 1)[0], vec![0u8, 0, 1, 0, 20, 20, 0, 1]);
        // a = avg(G, b), c = avg(H, b).
        let d = put(1, 1, 0, &src, 8, 8);
        assert_eq!(block(&d, 8, 8, 8, 1)[0], vec![0u8, 0, 1, 0, 10, 26, 0, 1]);
        let d = put(1, 3, 0, &src, 8, 8);
        assert_eq!(block(&d, 8, 8, 8, 1)[0], vec![0u8, 0, 1, 0, 26, 10, 0, 1]);
        // Columns are constant vertically: h == G and j == b.
        let d = put(1, 0, 2, &src, 8, 8);
        assert_eq!(block(&d, 8, 8, 8, 1)[0], vec![0u8, 0, 0, 0, 0, 32, 0, 0]);
        let d = put(1, 2, 2, &src, 8, 8);
        assert_eq!(block(&d, 8, 8, 8, 8), vec![vec![0u8, 0, 1, 0, 20, 20, 0, 1]; 8]);
    }
}

#[test]
fn qpel_centre_impulse() {
    // Single sample of 64 at (13, 13): j1 = tapx * tapy * 64,
    // j = clip((j1 + 512) >> 10).
    let mut src = flat(0);
    src[13 * S + 13] = 64;
    let tap = [1i32, -5, 20, 20, -5, 1];
    unsafe {
        let d = put(1, 2, 2, &src, 8, 8);
        let got = block(&d, 8, 8, 8, 8);
        for y in 0..8usize {
            for x in 0..8usize {
                // Output (x, y) is at absolute (8 + x, 8 + y); the tap index
                // k satisfies pos - 2 + k = 13.
                let kx = 7 - x as i32;
                let ky = 7 - y as i32;
                let want = if (0..6).contains(&kx) && (0..6).contains(&ky) {
                    ((tap[kx as usize] * tap[ky as usize] * 64 + 512) >> 10).clamp(0, 255)
                } else {
                    0
                };
                assert_eq!(got[y][x] as i32, want, "x={x} y={y}");
            }
        }
        // Spot values computed by hand.
        assert_eq!(got[4][4], 25); // 20*20*64 = 25600
        assert_eq!(got[3][3], 2); // (-5)*(-5)*64 = 1600
        assert_eq!(got[2][4], 1); // 1*20*64 = 1280
        assert_eq!(got[3][4], 0); // negative
    }
}

fn lcg_image(seed: u32) -> Vec<u8> {
    let mut s = seed;
    (0..S * S)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            (s >> 24) as u8
        })
        .collect()
}

#[test]
fn qpel_transpose_symmetry() {
    // Interpolating the transposed image at (my, mx) must give the transpose
    // of interpolating the image at (mx, my): the sample table of the
    // standard is symmetric under exchanging the axes.
    let img = lcg_image(1);
    let mut tr = vec![0u8; S * S];
    for y in 0..S {
        for x in 0..S {
            tr[x * S + y] = img[y * S + x];
        }
    }
    for size in 0..3 {
        let n = 16 >> size;
        for my in 0..4 {
            for mx in 0..4 {
                unsafe {
                    let a = block(&put(size, mx, my, &img, 8, 8), 8, 8, n, n);
                    let b = block(&put(size, my, mx, &tr, 8, 8), 8, 8, n, n);
                    for y in 0..n {
                        for x in 0..n {
                            assert_eq!(a[y][x], b[x][y], "size={size} mx={mx} my={my}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn qpel_quarter_positions_are_averages() {
    // Each quarter position is the rounding average of two samples given by
    // Figure 8-4; rebuild them from the integer / half-sample outputs.
    let img = lcg_image(7);
    let get = |mx: usize, my: usize, x: usize, y: usize| unsafe { block(&put(0, mx, my, &img, x, y), 8, 8, 16, 16) };
    let avg = |a: &Vec<Vec<u8>>, b: &Vec<Vec<u8>>| -> Vec<Vec<u8>> {
        a.iter()
            .zip(b)
            .map(|(r, s)| r.iter().zip(s).map(|(&p, &q)| ((p as u16 + q as u16 + 1) >> 1) as u8).collect())
            .collect()
    };
    let (x, y) = (8, 8);
    let g = get(0, 0, x, y);
    let g_right = get(0, 0, x + 1, y);
    let g_down = get(0, 0, x, y + 1);
    let b = get(2, 0, x, y);
    let h = get(0, 2, x, y);
    let j = get(2, 2, x, y);
    let m = get(0, 2, x + 1, y);
    let s = get(2, 0, x, y + 1);
    assert_eq!(get(1, 0, x, y), avg(&g, &b));
    assert_eq!(get(3, 0, x, y), avg(&g_right, &b));
    assert_eq!(get(0, 1, x, y), avg(&g, &h));
    assert_eq!(get(0, 3, x, y), avg(&g_down, &h));
    assert_eq!(get(1, 1, x, y), avg(&b, &h));
    assert_eq!(get(3, 1, x, y), avg(&b, &m));
    assert_eq!(get(1, 3, x, y), avg(&h, &s));
    assert_eq!(get(3, 3, x, y), avg(&m, &s));
    assert_eq!(get(2, 1, x, y), avg(&b, &j));
    assert_eq!(get(2, 3, x, y), avg(&j, &s));
    assert_eq!(get(1, 2, x, y), avg(&h, &j));
    assert_eq!(get(3, 2, x, y), avg(&j, &m));
}

#[test]
fn qpel_rect_and_avg_match_square() {
    let img = lcg_image(3);
    let dsp = Dsp::scalar();
    let shapes = [(RECT_16X8, 16, 8), (RECT_8X16, 8, 16), (RECT_8X4, 8, 4), (RECT_4X8, 4, 8)];
    for pos in 0..16 {
        unsafe {
            // Reference picture: 16x16 put.
            let full = put(0, pos & 3, pos >> 2, &img, 8, 8);
            for &(idx, w, h) in &shapes {
                let mut d = flat(0xAA);
                (dsp.put_qpel_rect[idx][pos])(d.as_mut_ptr().add(8 * S + 8), img.as_ptr().add(8 * S + 8), S as isize);
                assert_eq!(block(&d, 8, 8, w, h), block(&full, 8, 8, w, h));
                assert!(d.iter().filter(|&&v| v != 0xAA).count() <= w * h);
                let mut d = flat(0xAA);
                (dsp.avg_qpel_rect[idx][pos])(d.as_mut_ptr().add(8 * S + 8), img.as_ptr().add(8 * S + 8), S as isize);
                for (r, f) in block(&d, 8, 8, w, h).iter().zip(block(&full, 8, 8, w, h)) {
                    for (&a, &b) in r.iter().zip(&f) {
                        assert_eq!(a as u16, (0xAA + b as u16 + 1) >> 1);
                    }
                }
            }
            for size in 0..3 {
                let n = 16 >> size;
                let mut d = flat(0x11);
                (dsp.avg_qpel[size][pos])(d.as_mut_ptr().add(8 * S + 8), img.as_ptr().add(8 * S + 8), S as isize);
                for (r, f) in block(&d, 8, 8, n, n).iter().zip(block(&full, 8, 8, n, n)) {
                    for (&a, &b) in r.iter().zip(&f) {
                        assert_eq!(a as u16, (0x11 + b as u16 + 1) >> 1);
                    }
                }
            }
        }
    }
}

#[test]
fn chroma_vectors() {
    // A = 10, B = 20, C = 30, D = 40 repeated.
    let mut src = flat(0);
    for y in 0..S {
        for x in 0..S {
            src[y * S + x] = (10 + 10 * (x % 2) + 20 * (y % 2)) as u8;
        }
    }
    let dsp = Dsp::scalar();
    unsafe {
        let run = |f: fffmpeg_h264dsp::ChromaFn, mx: i32, my: i32| {
            let mut d = flat(0xAA);
            f(d.as_mut_ptr(), src.as_ptr(), S as isize, 2, mx, my);
            d[0]
        };
        for i in 0..3 {
            // (5*3*10 + 3*3*20 + 5*5*30 + 3*5*40 + 32) >> 6 = 1712 >> 6 = 26
            assert_eq!(run(dsp.put_chroma[i], 3, 5), 26);
            assert_eq!(run(dsp.put_chroma[i], 0, 0), 10);
            // (4*8*10 + 4*8*20 + 32) >> 6 = 15
            assert_eq!(run(dsp.put_chroma[i], 4, 0), 15);
            // (8*6*10 + 8*2*30 + 32) >> 6 = 15
            assert_eq!(run(dsp.put_chroma[i], 0, 2), 15);
            // avg with 0xAA = 170: (170 + 26 + 1) >> 1 = 98
            assert_eq!(run(dsp.avg_chroma[i], 3, 5), 98);
        }
    }
}

#[test]
fn weight_vectors() {
    let dsp = Dsp::scalar();
    unsafe {
        for i in 0..4 {
            let mut d = flat(100);
            // ((100*40 + 16) >> 5) - 3 = 125 - 3
            (dsp.weight[i])(d.as_mut_ptr(), S as isize, 2, 5, 40, -3);
            assert_eq!(d[0], 122);
            assert_eq!(d[S + 1], 122);
            let w = 16 >> i;
            assert_eq!(d.iter().filter(|&&v| v != 100).count(), 2 * w);
            // log2_denom 0: 100 * 2 + 10
            let mut d = flat(100);
            (dsp.weight[i])(d.as_mut_ptr(), S as isize, 1, 0, 2, 10);
            assert_eq!(d[0], 210);
            // Negative weight clips at 0.
            let mut d = flat(100);
            (dsp.weight[i])(d.as_mut_ptr(), S as isize, 1, 0, -1, 10);
            assert_eq!(d[0], 0);

            // ((100*20 + 200*44 + 32) >> 6) + 2 = 169 + 2
            let mut d = flat(100);
            let s = flat(200);
            (dsp.biweight[i])(d.as_mut_ptr(), s.as_ptr(), S as isize, 2, 5, 20, 44, 2);
            assert_eq!(d[0], 171);
            assert_eq!(d.iter().filter(|&&v| v != 100).count(), 2 * w);
            // Default-like weights (32, 32, ld 5): plain rounding average.
            let mut d = flat(101);
            (dsp.biweight[i])(d.as_mut_ptr(), s.as_ptr(), S as isize, 1, 5, 32, 32, 0);
            assert_eq!(d[0], 151);
        }
    }
}

/// Builds a picture whose rows (or columns) across the edge at index 8 are
/// `p3 p2 p1 p0 | q0 q1 q2 q3`.
fn edge_picture(vals: [u8; 8], vertical_edge: bool) -> Vec<u8> {
    let mut d = flat(0);
    for y in 0..S {
        for x in 0..S {
            let k = if vertical_edge { x } else { y };
            d[y * S + x] = vals[(k + 8 - 4).clamp(8, 15) - 8];
        }
    }
    d
}

fn across(d: &[u8], vertical_edge: bool, line: usize) -> Vec<u8> {
    (4..12).map(|k| if vertical_edge { d[line * S + k] } else { d[k * S + line] }).collect()
}

#[test]
fn deblock_vectors() {
    let dsp = Dsp::scalar();
    let vals = [100u8, 100, 100, 100, 110, 110, 110, 110];
    unsafe {
        for vert in [false, true] {
            let at = |d: &mut Vec<u8>| d.as_mut_ptr().add(if vert { 8 } else { 8 * S });
            // bS < 4, tc0 = 2, ap and aq true -> tc = 4.
            // delta = (40 - 10 + 4) >> 3 = 4; p1 += clip(2, +-2); q1 += clip(-3, +-2).
            let mut d = edge_picture(vals, vert);
            let tc0 = [2i8, -1, 0, 2];
            let f = if vert { dsp.loop_luma_h } else { dsp.loop_luma_v };
            f(at(&mut d), S as isize, 20, 5, tc0.as_ptr());
            assert_eq!(across(&d, vert, 0), [100, 100, 102, 104, 106, 108, 110, 110]);
            // Segment 1 is skipped.
            assert_eq!(across(&d, vert, 5), vals);
            // Segment 2 has tc0 = 0: p1/q1 unchanged, tc = 2 -> delta = 2.
            assert_eq!(across(&d, vert, 9), [100, 100, 100, 102, 108, 110, 110, 110]);
            assert_eq!(across(&d, vert, 15), [100, 100, 102, 104, 106, 108, 110, 110]);
            // Lines beyond the 16 filtered ones are untouched.
            assert_eq!(across(&d, vert, 16), vals);

            // bS == 4, strong on both sides: |p0 - q0| = 10 < (40 >> 2) + 2.
            let mut d = edge_picture(vals, vert);
            let f = if vert { dsp.loop_luma_intra_h } else { dsp.loop_luma_intra_v };
            f(at(&mut d), S as isize, 40, 5);
            assert_eq!(across(&d, vert, 3), [100, 101, 103, 104, 106, 108, 109, 110]);
            // bS == 4, weak: 10 >= (20 >> 2) + 2.
            let mut d = edge_picture(vals, vert);
            f(at(&mut d), S as isize, 20, 5);
            assert_eq!(across(&d, vert, 3), [100, 100, 100, 103, 108, 110, 110, 110]);
            // Not filtered: alpha too small.
            let mut d = edge_picture(vals, vert);
            f(at(&mut d), S as isize, 10, 5);
            assert_eq!(across(&d, vert, 3), vals);

            // Chroma bS < 4: tc = tc0 + 1 = 3 -> delta = 3.
            let mut d = edge_picture(vals, vert);
            let f = if vert { dsp.loop_chroma_h } else { dsp.loop_chroma_v };
            f(at(&mut d), S as isize, 20, 5, tc0.as_ptr());
            assert_eq!(across(&d, vert, 1), [100, 100, 100, 103, 107, 110, 110, 110]);
            assert_eq!(across(&d, vert, 2), vals);
            // tc0 = 0 -> tc = 1.
            assert_eq!(across(&d, vert, 4), [100, 100, 100, 101, 109, 110, 110, 110]);
            assert_eq!(across(&d, vert, 8), vals);

            // Chroma bS == 4: (2*100 + 100 + 110 + 2) >> 2 = 103, 108.
            let mut d = edge_picture(vals, vert);
            let f = if vert { dsp.loop_chroma_intra_h } else { dsp.loop_chroma_intra_v };
            f(at(&mut d), S as isize, 20, 5);
            assert_eq!(across(&d, vert, 7), [100, 100, 100, 103, 108, 110, 110, 110]);
            assert_eq!(across(&d, vert, 8), vals);
        }
    }
}

#[test]
fn extend_edges_and_clear() {
    let (w, h, px, py) = (5usize, 3usize, 4usize, 2usize);
    let stride = w + 2 * px + 3;
    let mut buf = vec![0xEEu8; stride * (h + 2 * py + 2)];
    let origin = (py + 1) * stride + px;
    for y in 0..h {
        for x in 0..w {
            buf[origin + y * stride + x] = (y * 10 + x) as u8;
        }
    }
    unsafe {
        fffmpeg_h264dsp::extend_edges(buf.as_mut_ptr().add(origin), stride as isize, w, h, px, py);
    }
    for y in -(py as isize)..(h + py) as isize {
        for x in -(px as isize)..(w + px) as isize {
            let cy = y.clamp(0, h as isize - 1);
            let cx = x.clamp(0, w as isize - 1);
            let got = buf[(origin as isize + y * stride as isize + x) as usize];
            assert_eq!(got as isize, cy * 10 + cx, "x={x} y={y}");
        }
    }
    // Exactly the padded rectangle was written.
    let written = buf.iter().filter(|&&v| v != 0xEE).count();
    assert_eq!(written, (w + 2 * px) * (h + 2 * py));

    let mut c = [7i16; 40];
    unsafe { fffmpeg_h264dsp::clear_blocks(c.as_mut_ptr().add(4), 32) };
    assert!(c[4..36].iter().all(|&v| v == 0));
    assert!(c[..4].iter().chain(&c[36..]).all(|&v| v == 7));
}
