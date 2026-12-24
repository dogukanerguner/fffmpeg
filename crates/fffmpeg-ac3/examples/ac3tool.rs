//! Bitstream surgery for tests.
//!
//! `ac3tool nodither <in> <out>`: clear every dither flag (and fix the CRC), so that
//! decoders with different noise generators produce the same output.
//! `ac3tool merge <independent.eac3> <out> <dependent.eac3> <chanmap hex>`: make a
//! programme with a dependent substream out of two E-AC-3 streams.
//! `ac3tool surgery <in.eac3> <out> <letters>`: switch on syntax elements of an
//! E-AC-3 stream: `s` short blocks, `n` no dither, `p` phase flags, `d` delta bit
//! allocation.
//! `ac3tool blksw <in.ac3> <out>`: set block switch flags at random.
use fffmpeg_ac3::verify::{clear_dither_flags, merge_dependent, randomize_block_switch, rewrite_eac3, Surgery};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut data = std::fs::read(&args[2]).expect("read input");
    match args[1].as_str() {
        "nodither" => {
            let cleared = clear_dither_flags(&mut data);
            eprintln!("{cleared} dither flags cleared");
        }
        "merge" => {
            let dependent = std::fs::read(&args[4]).expect("read dependent stream");
            let chanmap = u16::from_str_radix(&args[5], 16).expect("chanmap");
            data = merge_dependent(&data, &dependent, chanmap).expect("streams cannot be merged");
        }
        "surgery" => {
            let what = Surgery {
                short_blocks: args[4].contains('s'),
                no_dither: args[4].contains('n'),
                phase_flags: args[4].contains('p'),
                dba: args[4].contains('d'),
            };
            let (out, frames) = rewrite_eac3(&data, &what, 1);
            eprintln!("{frames} frames rewritten");
            data = out;
        }
        "blksw" => {
            let set = randomize_block_switch(&mut data, 1);
            eprintln!("{set} block switch flags set");
        }
        other => panic!("unknown command {other}"),
    }
    std::fs::write(&args[3], data).expect("write output");
}
