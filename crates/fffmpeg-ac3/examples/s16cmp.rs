//! `s16cmp a b`: largest difference between two raw 16-bit little endian PCM files.
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let load = |p: &str| -> Vec<i16> {
        std::fs::read(p).unwrap_or_default().chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect()
    };
    let (a, b) = (load(&args[1]), load(&args[2]));
    let max = a.iter().zip(&b).map(|(x, y)| (*x as i32 - *y as i32).abs()).max().unwrap_or(-1);
    let off = a.iter().zip(&b).filter(|(x, y)| x != y).count();
    println!("len {}/{} max diff {max} LSB, {off} differ", a.len(), b.len());
}
