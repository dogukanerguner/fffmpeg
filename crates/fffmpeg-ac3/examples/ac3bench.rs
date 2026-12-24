//! Decoder-only timing: decode the first access units of a raw AC-3 / E-AC-3 stream
//! over and over and print the fastest pass (robust against a busy machine).
//!
//! `ac3bench <in> [units = 2000] [passes = 40]`
use fffmpeg_ac3::decoder::Ac3Decoder;
use fffmpeg_ac3::verify::split_units;
use fffmpeg_core::Options;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&args[1]).expect("read input");
    let count: usize = args.get(2).map_or(2000, |v| v.parse().expect("units"));
    let passes: usize = args.get(3).map_or(40, |v| v.parse().expect("passes"));
    let units = split_units(&data);
    let units = &units[..count.min(units.len())];
    let mut dec = Ac3Decoder::new(&Options::new());
    let (mut best, mut samples) = (f64::MAX, 0usize);
    for _ in 0..passes {
        dec.reset_state();
        samples = 0;
        let start = Instant::now();
        for (i, &(a, b)) in units.iter().enumerate() {
            let d = dec.decode_packet(&data[a..b], i as u64);
            samples += d.blocks.iter().map(|(b, _)| b.samples()).sum::<usize>();
        }
        best = best.min(start.elapsed().as_secs_f64());
    }
    let audio = samples as f64 / 48000.0;
    println!(
        "{} units, {:.1} s of audio: best {:.2} ms ({:.0} x realtime)",
        units.len(),
        audio,
        best * 1e3,
        audio / best
    );
}
