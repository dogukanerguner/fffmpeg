//! `vp9blocks FILE.ivf`: what the blocks of every frame are like, as parts of its area in percent, and
//! a line for all frames that are predicted from others.
use fffmpeg_vp9::block::*;
use fffmpeg_vp9::decoder::FrameDecoder;
use std::collections::BTreeMap;

fn main() {
    let d = std::fs::read(std::env::args().nth(1).expect("a file")).unwrap();
    let quiet = std::env::args().nth(2).is_some();
    let mut dec = FrameDecoder::default();
    let (mut p, mut n, mut inter) = (32, 0, 0.0);
    let mut all: BTreeMap<String, f64> = BTreeMap::new();
    while p + 12 <= d.len() {
        let size = u32::from_le_bytes(d[p..p + 4].try_into().unwrap()) as usize;
        for f in fffmpeg_vp9::header::split_superframe(&d[p + 12..p + 12 + size]) {
            dec.decode(f).unwrap();
            dec.finish();
            if f.len() < 2 {
                continue;
            }
            let g = dec.blocks().unwrap();
            let part = 100.0 / (g.rows * g.cols) as f64;
            let mut m: BTreeMap<String, f64> = BTreeMap::new();
            for r in 0..g.rows {
                for c in 0..g.cols {
                    // SAFETY: the frame is finished.
                    let b = unsafe { g.at(r, c) };
                    let mut add = |k: String| *m.entry(k).or_default() += part;
                    let (w, h) = (W8[b.size as usize] * 8, H8[b.size as usize] * 8);
                    add(if b.size < BLOCK_8X8 {
                        format!("size below 8: {}", b.size)
                    } else {
                        format!("size {w:02}x{h:02}")
                    });
                    add(format!("tx {}", b.tx));
                    add(format!("skip {}", b.skip));
                    add(format!("refs {:?}", b.refs.map(|r| r.max(0))));
                    if b.is_inter() {
                        add(format!("mode {}", ["nearest", "near", "zero", "new"][b.mode as usize - 10]));
                        add(format!("filter {}", b.filter));
                        let v = b.mvs[3][0];
                        add(format!(
                            "part of a sample {}",
                            [0, 4, 2, 6]
                                .iter()
                                .position(|s| (v.row | v.col) & 7 == *s)
                                .map_or("odd", |i| ["none", "half", "quarter", "quarter"][i])
                        ));
                    }
                }
            }
            if !quiet {
                println!("{n}: {}", m.iter().map(|(k, v)| format!("{k} {v:.0}")).collect::<Vec<_>>().join(", "));
            }
            if n > 0 {
                inter += 1.0;
                m.into_iter().for_each(|(k, v)| *all.entry(k).or_default() += v);
            }
            n += 1;
        }
        p += 12 + size;
    }
    all.iter().for_each(|(k, v)| println!("{k:24} {:5.1}", v / inter));
}
