//! Time the AV1 decoder on an IVF file: `av1_time FILE [option=value …]`.
use fffmpeg_core::{CodecId, CodecParameters, Error, Options, Packet, Registry};
fn main() {
    let mut args = std::env::args().skip(1);
    let data = std::fs::read(args.next().expect("file")).expect("read");
    let mut o = Options::default();
    for a in args {
        let (k, v) = a.split_once('=').expect("option=value");
        o.set(k, v.to_string());
    }
    let mut reg = Registry::new();
    fffmpeg_codecs_video::register(&mut reg);
    let mut d = reg.make_decoder(&CodecParameters::new(CodecId::Av1), &o).unwrap();
    let (mut at, mut n) = (32, 0);
    let t = std::time::Instant::now();
    let mut take = |d: &mut Box<dyn fffmpeg_core::Decoder>| loop {
        match d.receive_frame() {
            Ok(_) => n += 1,
            Err(Error::Again | Error::Eof) => break,
            Err(e) => panic!("{e}"),
        }
    };
    while at + 12 <= data.len() {
        let size = u32::from_le_bytes(data[at..at + 4].try_into().unwrap()) as usize;
        let p = Packet::new(0, data[at + 12..at + 12 + size].to_vec());
        d.send_packet(&p).unwrap();
        take(&mut d);
        at += 12 + size;
    }
    d.flush().unwrap();
    take(&mut d);
    println!("{n} frames {:.3} s", t.elapsed().as_secs_f64());
}
