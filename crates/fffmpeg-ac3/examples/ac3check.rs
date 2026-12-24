//! Compare this decoder with reference PCM in the transform domain.
//!
//! `ac3check <stream.ac3|.eac3> <reference.f32> [--no-quirk] [--stats]`: the reference is
//! interleaved 32-bit float PCM of the same stream (`ffmpeg -i stream -f f32le ref.f32`).
use fffmpeg_ac3::verify::compare;
use fffmpeg_core::Options;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&args[1]).expect("read stream");
    let reference: Vec<f32> = std::fs::read(&args[2])
        .expect("read reference")
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let mut opts = Options::new();
    if !args.iter().any(|a| a == "--no-quirk") {
        opts.set("ffmpeg_quirks", "1");
    }
    let rep = compare(&data, &reference, &opts);
    println!("{rep}");
    if args.iter().any(|a| a == "--where") {
        println!("  worst exact bin at (ch, block, bin) {:?}, worst noise bin at {:?}", rep.exact_at, rep.noise_at);
    }
    for e in rep.errors.iter().take(3) {
        println!("  {e}");
    }
    if args.iter().any(|a| a == "--stats") {
        println!("  independent: {:?}", rep.stats.0);
        if rep.stats.1.frames > 0 {
            println!("  dependent: {:?}", rep.stats.1);
        }
    }
}
