//! Micro benchmark of the DCT kernels.
use fffmpeg_jpeg::dct::{fdct_block, idct_block};
use std::time::Instant;

fn main() {
    let mut st = 7u64;
    let mut rng = move || {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (st >> 33) as u32
    };
    let n = 4096;
    let mut blocks = vec![[0i16; 64]; n];
    for b in blocks.iter_mut() {
        for k in 0..12 {
            b[(rng() % 64) as usize] = (rng() % 61) as i16 - 30;
            let _ = k;
        }
        b[0] = (rng() % 400) as i16;
        b[1] = 3;
    }
    let q = fffmpeg_jpeg::dct::idct_multipliers(&[8u16; 64]);
    let mut out = vec![0u8; 64 * n];
    let mut best = f64::MAX;
    for _ in 0..30 {
        let t = Instant::now();
        for _ in 0..20 {
            for (b, o) in blocks.iter().zip(out.chunks_exact_mut(64)) {
                idct_block(b, &q, o, 8);
            }
        }
        best = best.min(t.elapsed().as_secs_f64() / (20 * n) as f64);
    }
    println!("idct: {:.2} ns/block (sum {})", best * 1e9, out.iter().map(|&x| x as u64).sum::<u64>());
    for b in blocks.iter_mut() {
        let dc = b[0];
        *b = [0; 64];
        b[0] = dc;
    }
    let mut best = f64::MAX;
    for _ in 0..30 {
        let t = Instant::now();
        for _ in 0..20 {
            for (b, o) in blocks.iter().zip(out.chunks_exact_mut(64)) {
                idct_block(b, &q, o, 8);
            }
        }
        best = best.min(t.elapsed().as_secs_f64() / (20 * n) as f64);
    }
    println!("idct dc-only: {:.2} ns/block (sum {})", best * 1e9, out.iter().map(|&x| x as u64).sum::<u64>());
    let px: Vec<[[f32; 8]; 8]> = (0..n)
        .map(|_| {
            let mut p = [[0f32; 8]; 8];
            for r in p.iter_mut() {
                for v in r.iter_mut() {
                    *v = (rng() % 256) as f32 - 128.0;
                }
            }
            p
        })
        .collect();
    let mut best = f64::MAX;
    let mut acc = 0f32;
    for _ in 0..30 {
        let t = Instant::now();
        for _ in 0..20 {
            for p in px.iter() {
                let f = fdct_block(p);
                for r in f.iter() {
                    for v in r.iter() {
                        acc += *v;
                    }
                }
            }
        }
        best = best.min(t.elapsed().as_secs_f64() / (20 * n) as f64);
    }
    println!("fdct: {:.2} ns/block ({acc})", best * 1e9);
    // The encoder's block kernel (load + transform + quantise + bitmap).
    use fffmpeg_jpeg::kernel::{fdct_quant_fast, fdct_quant_scalar, RawBlock};
    let raw: Vec<RawBlock> = px.iter().map(|p| p.map(|r| r.map(|v| (v + 128.0) as u8))).collect();
    let mut recip = [0f32; 64];
    for (i, r) in recip.iter_mut().enumerate() {
        *r = 1.0 / (8.0 * (3 + i % 7) as f32);
    }
    for (name, fast) in [("neon/fast", true), ("scalar", false)] {
        let mut best = f64::MAX;
        let mut sum = 0u64;
        let mut q = [0i16; 64];
        for _ in 0..30 {
            let t = Instant::now();
            for _ in 0..20 {
                for b in raw.iter() {
                    let (dc, zz) = if fast {
                        fdct_quant_fast(b, &recip, 2.5, 0.37, &mut q)
                    } else {
                        fdct_quant_scalar(b, &recip, 2.5, 0.37, &mut q)
                    };
                    sum = sum.wrapping_add(dc as u64 ^ zz ^ q[5] as u64);
                }
            }
            best = best.min(t.elapsed().as_secs_f64() / (20 * n) as f64);
        }
        println!("block kernel ({name}): {:.2} ns/block ({sum})", best * 1e9);
    }
}
