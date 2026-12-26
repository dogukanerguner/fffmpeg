//! The first quadrant of the `sine` source's wave table, at the fixed output amplitude.
//!
//! ffmpeg's `sine` is an integer oscillator whose 32768-entry table is not a rounded
//! mathematical sine: it deviates by up to 0.66 LSB of 16-bit output. To be sample
//! identical this table was measured from the reference tool's output (one run of
//! `sine=f=1:r=65536`, which visits every entry). It is stored as steps between
//! neighbouring entries: a set bit `j` means `table[j + 1] != table[j]`; every step is
//! +1 except the two listed in [`SINE_NEGATIVE_STEPS`].
#[rustfmt::skip]
pub(crate) const SINE_QUADRANT_STEPS: [u64; 128] = [
    0xbddeef7bbdeef7bb, 0xfbbddeef7bddeef7, 0xeef7bddeef7bbdee, 0xdeef7bbdeef7bbdd,
    0xbdeef7bbdeef7bbd, 0xbbddeef7bbddef7b, 0x7bbddeef7bddeef7, 0x7bbddeef7bbddeef,
    0x7bbddeef7bbddeef, 0xbbdddeef7bbddeef, 0xbddeef77bbddeef7, 0xdeeef7bbddeef7bb,
    0xf7bbbdddeef77bbd, 0xbdddeef77bbbddee, 0xf7bbbbdddeeef7bb, 0xdeeef777bbdddeee,
    0xbbddeeeef7bbbbdd, 0xbbbbddddeeeef7bb, 0xbbbbddddeeeef777, 0xddddddeeeef77777,
    0xeeeef77777bbbbbb, 0xbbbbbbbbdddddddd, 0xeeeef77777777777, 0xddddddddeeeeeeee,
    0xdddddddddddddddd, 0xeeeeeeeedddddddd, 0x77777776eeeeeeee, 0xeeeeddddddddbbbb,
    0xddddbbbb777776ee, 0xdddbbb7776eeeedd, 0xeeddddbb7776eeed, 0xbb76eeedddbb776e,
    0x76eeddbb776eeddb, 0xeeddbb76eeeddbb7, 0x76eddbb76eedbb76, 0xdbb6eedbb76eedbb,
    0xb6eddbb6eedbb6ed, 0xb6eddb76edbb6edb, 0xdb6edbb6eddb76db, 0x6edb76dbb6edbb6d,
    0xedb6edb6edbb6dbb, 0x6dbb6dbaedb6edb6, 0xb6edb6db6edb6edb, 0x6dbaedb6db6dbb6d,
    0x6dbaedb6db6db6db, 0xdaedadb6db6dbadb, 0xb6daeb6db6db6db6, 0xb6d6db6daedadb6d,
    0xdb6b6db5b6db6b6d, 0xb6d6daeb6dadb6d6, 0xb6d6dadaeb6dadb5, 0x6b6b6d6d6dadb6b6,
    0xdadadadadb5b5b5b, 0x5b5b5b5adadadada, 0xb6b6b5ad6d6d6b6b, 0xb5ad6d6b5b5ad6d6,
    0xdad6b5ad6b5ad6d6, 0xb5ad6adab6ad6d6a, 0xd6ad6adab6ad6ad6, 0x6b5ad5ab5ad5ad6a,
    0x6ad6ad6ad6ab5ab5, 0xb5aad5aad6ad6ab5, 0xad56ad5aad5ab56a, 0xb56ab56aad5aad5a,
    0x9aad56ab556ab55a, 0xaab556aad55aab55, 0x555aab555aaab556, 0x559aaab5555aaab5,
    0xaaab555555aaaab5, 0xaaaaaab5555555aa, 0x55555555555559aa, 0xaaaaaaaaaaaaaaab,
    0x555555552cb2aaaa, 0x552aaaaaaa555555, 0x55552aaaaa555555, 0x552aaa55552aaaa5,
    0x9552aaa5552aaa55, 0x552a9552aa5552aa, 0x954aa554aa554aa5, 0x552a552a552a554a,
    0xa54a952a952a552a, 0x952952954a94a954, 0x2952952952952952, 0x294a5295294a52a5,
    0x4a9294a92a525295, 0x4a4a52949525294a, 0xa4a4a4a525292949, 0xa494949494949494,
    0x4a492929252524a4, 0x5249292524949252, 0x4524925249252492, 0x492492524524924a,
    0x4492492492492492, 0x9124924512492492, 0x4912492449244924, 0x2244912489244924,
    0x2244912248922489, 0x8912244891224489, 0x1112244889122244, 0x8889111222444889,
    0x1111222222444448, 0x1111111111111111, 0x4422222221111111, 0x4422221111088844,
    0x2210884422211088, 0x4221084421108842, 0x4210842108422108, 0x0841084210842104,
    0x0841084104210841, 0x8208210410841042, 0x0810410410410420, 0x0208104102082082,
    0x2040810208102081, 0x2040808102020810, 0x0808080810101010, 0x2020101008080808,
    0x1008040201004040, 0x0100200802010020, 0x0100200400801004, 0x0010010008010010,
    0x0100040010004002, 0x0040004000400080, 0x0000200004000100, 0x0000400001000004,
    0x0000001000000100, 0x0000e000000000e0, 0x0000010000000000, 0x0000000000000000,
];

/// Entries `j` of the quadrant where `table[j + 1] == table[j] - 1`.
pub(crate) const SINE_NEGATIVE_STEPS: [usize; 2] = [8006, 8046];
