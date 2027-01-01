//! `clip OUT.y4m [WIDTH HEIGHT FRAMES DEPTH]`: writes a clip that is the same on every machine (integers
//! only): texture that moves by fractions of a sample, objects before it, grain and a scene cut.
use std::io::Write;

/// A number of 16 bits that depends on a place.
fn hash(x: i32, y: i32, seed: u32) -> i32 {
    let mut v =
        (x as u32).wrapping_mul(0x9e37_79b1) ^ (y as u32).wrapping_mul(0x85eb_ca77) ^ seed.wrapping_mul(0xc2b2_ae3d);
    v = (v ^ v >> 15).wrapping_mul(0x2c1b_3c6d);
    v = (v ^ v >> 12).wrapping_mul(0x297a_2d39);
    ((v ^ v >> 15) >> 16) as i32
}

/// Smooth noise of 16 bits at a place in 1/16 samples, with a grid of `1 << size` samples.
fn smooth(x: i32, y: i32, size: u32, seed: u32) -> i32 {
    let s = size + 4;
    let (i, j) = (x >> s, y >> s);
    let (fx, fy) = (
        (x & ((1 << s) - 1)) << (8 - s.min(8)) >> (s - s.min(8)),
        (y & ((1 << s) - 1)) << (8 - s.min(8)) >> (s - s.min(8)),
    );
    let mix = |a: i32, b: i32, f: i32| a + (((b - a) * f) >> 8);
    mix(mix(hash(i, j, seed), hash(i + 1, j, seed), fx), mix(hash(i, j + 1, seed), hash(i + 1, j + 1, seed), fx), fy)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let num = |i: usize, d: usize| args.get(i).map_or(d, |v| v.parse().unwrap());
    let (w, h, frames, depth) = (num(2, 416), num(3, 240), num(4, 40), num(5, 8));
    let mut out = std::io::BufWriter::new(std::fs::File::create(&args[1]).unwrap());
    let format = if depth > 8 { " C420p10 XYSCSS=420P10" } else { " C420mpeg2" };
    writeln!(out, "YUV4MPEG2 W{w} H{h} F30:1 Ip A1:1{format}").unwrap();
    for t in 0..frames as i32 {
        writeln!(out, "FRAME").unwrap();
        let scene = (t as usize * 2 >= frames) as u32 * 7;
        for c in 0..3u32 {
            let sub = (c > 0) as i32;
            for y in 0..(h as i32 + sub) >> sub {
                for x in 0..(w as i32 + sub) >> sub {
                    let (x, y) = (x << sub, y << sub);
                    // objects: each goes its own way
                    let inside = (0..5).find(|k| {
                        let (cx, cy) = (40 + 70 * k + t * (k - 2), 30 + 40 * k - t * (k % 3 - 1));
                        (x - cx).pow(2) + (y - cy).pow(2) < (14 + 5 * k).pow(2)
                    });
                    let (px, py, seed) = match inside {
                        Some(k) => (16 * x - 16 * t * (k - 2), 16 * y + 16 * t * (k % 3 - 1), 11 + k as u32),
                        None => (16 * x + 21 * t, 16 * y - 5 * t, 1),
                    };
                    let seed = seed + 20 * c + 100 * scene;
                    let fine = smooth(px, py, 2, seed) - 32768;
                    let v = smooth(px, py, 5, seed + 1) / 2 + 16384 + if c == 0 { fine / 5 } else { fine / 40 };
                    let grain = (hash(x, y, 9999 + t as u32 * 3 + c) - 32768) / if y * 2 > h as i32 { 64 } else { 400 };
                    let v = ((v + grain).clamp(4096, 60000) >> (16 - depth)) as u16;
                    out.write_all(&v.to_le_bytes()[..if depth > 8 { 2 } else { 1 }]).unwrap();
                }
            }
        }
    }
}
