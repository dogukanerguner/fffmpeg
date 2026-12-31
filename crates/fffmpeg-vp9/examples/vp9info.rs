//! `vp9info FILE`: a line for every frame, with what its uncompressed header says.
use fffmpeg_core::{Input, Options, Registry};
use fffmpeg_vp9::header::*;

fn main() {
    let path = std::env::args().nth(1).expect("a file");
    let mut reg = Registry::new();
    fffmpeg_matroska::register(&mut reg);
    fffmpeg_formats::register(&mut reg);
    let name = if path.ends_with(".ivf") { "ivf" } else { "matroska" };
    let open = reg.demuxer_by_name(name).unwrap().demuxer.unwrap();
    let mut demux = open(Input::open(&path).unwrap(), &Options::new()).unwrap();
    let mut state = Persistent::default();
    let mut n = 0;
    while let Ok(p) = demux.read_packet() {
        for f in split_superframe(&p.data) {
            match state.parse(f) {
                Ok(Header::Frame(h, _)) => {
                    (0..REFS)
                        .filter(|i| h.refresh >> i & 1 == 1)
                        .for_each(|i| state.sizes[i] = Some((h.width, h.height)));
                    println!(
                    "{n:4} {:7} bytes {}{}{} q {:3} {:?} lf {:2}/{} {:?} refresh {:08b} refs {:?} bias {:?} hp {} filter {} ctx {} upd {} par {} seg {} tiles {}x{}",
                    f.len(),
                    if h.key { "KEY " } else { "" },
                    if h.show { "" } else { "hidden " },
                    if h.error_resilient { "resilient " } else { "" },
                    h.quant.base,
                    (h.quant.y_dc, h.quant.uv_dc, h.quant.uv_ac),
                    h.lf.level,
                    h.lf.sharpness,
                    (h.lf.ref_deltas, h.lf.mode_deltas),
                    h.refresh,
                    h.ref_idx,
                    &h.sign_bias[1..],
                    h.high_precision,
                    h.filter,
                    h.context,
                    h.refresh_context,
                    h.parallel,
                    h.seg.enabled,
                    1 << h.tile_cols_log2,
                    1 << h.tile_rows_log2
                )
                }
                Ok(_) => println!("{n:4} show existing"),
                Err(e) => println!("{n:4} {e}"),
            }
        }
        n += 1;
    }
}
