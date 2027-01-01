//! MD5 of every decoded frame of a file, one per line, as `vpxdec --md5 --i420` prints them for test vectors.
use fffmpeg_core::{Error, Frame, Input, Options, Registry};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let threads = args.get(2).map_or("1", |v| v.as_str());
    let mut reg = Registry::new();
    fffmpeg_matroska::register(&mut reg);
    fffmpeg_formats::register(&mut reg);
    let name = if args[1].ends_with(".ivf") { "ivf" } else { "matroska" };
    let open = reg.demuxer_by_name(name).unwrap().demuxer.unwrap();
    let mut demux = open(Input::open(&args[1]).unwrap(), &Options::new()).unwrap();
    let mut opts = Options::new();
    opts.set("threads", threads);
    let params = demux.streams()[0].params.clone();
    let mut dec = fffmpeg_vp9::make_decoder(&params, &opts).unwrap();
    let mut n = 0;
    let quiet = args.len() > 3;
    let mut drain = |dec: &mut Box<dyn fffmpeg_core::Decoder>| loop {
        match dec.receive_frame() {
            Ok(Frame::Video(f)) => {
                n += 1;
                if let Ok(to) = std::env::var("VP9_DUMP") {
                    use std::io::Write;
                    let mut file = std::fs::OpenOptions::new().append(true).create(true).open(to).unwrap();
                    file.write_all(&f.to_packed_bytes()).unwrap();
                }
                if !quiet {
                    let md5 = fffmpeg_formats::hash::md5(&f.to_packed_bytes());
                    let hex: String = md5.iter().map(|b| format!("{b:02x}")).collect();
                    println!("{hex} {}x{} {} {}", f.width, f.height, f.format.name(), n);
                }
            }
            Ok(_) => {}
            Err(Error::Again | Error::Eof) => break,
            Err(e) => {
                println!("error {e}");
                break;
            }
        }
    };
    loop {
        match demux.read_packet() {
            Ok(p) => {
                if let Err(e) = dec.send_packet(&p) {
                    println!("error {e}");
                }
                drain(&mut dec);
            }
            Err(Error::Eof) => break,
            Err(e) => {
                println!("error {e}");
                break;
            }
        }
    }
    dec.flush().unwrap();
    drain(&mut dec);
}
