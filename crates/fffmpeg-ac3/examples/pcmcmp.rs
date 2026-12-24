//! Compare two interleaved f32le PCM files: `pcmcmp <reference> <test> <channels>`.
//! Prints, per channel, the largest absolute difference and the SNR of the test file.
fn read(path: &str) -> Vec<f32> {
    let b = std::fs::read(path).expect("read");
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (a, b) = (read(&args[1]), read(&args[2]));
    let ch: usize = args[3].parse().expect("channels");
    let n = a.len().min(b.len()) / ch;
    print!("samples ref={} test={} ", a.len() / ch, b.len() / ch);
    let (mut worst_max, mut worst_snr) = (0.0f64, f64::INFINITY);
    for c in 0..ch {
        let (mut max, mut err, mut pow) = (0.0f64, 0.0f64, 0.0f64);
        for i in 0..n {
            let (x, y) = (a[i * ch + c] as f64, b[i * ch + c] as f64);
            let d = (x - y).abs();
            max = max.max(d);
            err += d * d;
            pow += x * x;
        }
        let snr = if err > 0.0 && pow > 0.0 { 10.0 * (pow / err).log10() } else { f64::INFINITY };
        worst_max = worst_max.max(max);
        if pow > 0.0 {
            worst_snr = worst_snr.min(snr);
        }
        print!("[ch{c} max={max:.2e} snr={snr:.1}dB rms={:.4}] ", (pow / n.max(1) as f64).sqrt());
    }
    println!("\nWORST max={worst_max:.3e} snr={worst_snr:.1}");
}
