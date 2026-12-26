//! ALAC packets in CAF: the packet table, the cookie, seeking and damaged files.
use fffmpeg_core::{
    CodecId, CodecParameters, Error, Input, Metadata, Options, Output, Packet, Rational, Registry, SampleFormat, Stream,
};

fn cookie() -> Vec<u8> {
    let mut c = vec![0, 0, 0, 36, b'a', b'l', b'a', b'c', 0, 0, 0, 0];
    c.extend_from_slice(&[0, 0, 0x10, 0, 0, 24, 40, 10, 14, 2, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xac, 0x44]);
    c
}

/// Payload sizes around the borders of the variable length coding.
const SIZES: [usize; 6] = [1, 127, 128, 16383, 16384, 300];

fn file(reg: &Registry, path: &str) -> Vec<u8> {
    let mut p = CodecParameters::audio(CodecId::Alac, 44100, 2, SampleFormat::S32);
    p.extradata = cookie();
    p.bits_per_sample = 24;
    p.frame_size = 4096;
    let tb = Rational::new(1, 44100);
    let out = Output::create(path).unwrap();
    let mut mux = (reg.muxer_by_name("caf").unwrap().muxer.unwrap())(out, &Options::new()).unwrap();
    mux.write_header(&[Stream::new(0, p, tb)], &Metadata::new()).unwrap();
    for (i, n) in SIZES.iter().enumerate() {
        let mut k = Packet::new(0, vec![i as u8 + 1; *n]);
        k.time_base = tb;
        k.pts = Some(i as i64 * 4096);
        k.duration = if i + 1 == SIZES.len() { 1000 } else { 4096 };
        mux.write_packet(&k).unwrap();
    }
    mux.write_trailer().unwrap();
    drop(mux);
    std::fs::read(path).unwrap()
}

#[test]
fn packets_round_trip() {
    let mut reg = Registry::new();
    fffmpeg_pcm::register(&mut reg);
    let path = std::env::temp_dir().join(format!("fffmpeg-caf-alac-{}.caf", std::process::id()));
    let bytes = file(&reg, path.to_str().unwrap());
    let _ = std::fs::remove_file(&path);
    let open = reg.demuxer_by_name("caf").unwrap().demuxer.unwrap();
    let mut d = open(Input::from_memory(bytes.clone(), "a.caf"), &Options::new()).unwrap();
    let s = &d.streams()[0];
    assert_eq!((s.params.codec_id, s.params.sample_rate, s.params.channels), (CodecId::Alac, 44100, 2));
    assert_eq!((&s.params.extradata, s.params.bits_per_sample), (&cookie(), 24));
    assert_eq!(s.duration, Some(5 * 4096 + 1000));
    for (i, n) in SIZES.iter().enumerate() {
        let p = d.read_packet().unwrap();
        assert_eq!(p.data, vec![i as u8 + 1; *n]);
        assert_eq!(p.pts, Some(i as i64 * 4096));
        assert_eq!(p.duration, if i == 5 { 1000 } else { 4096 });
    }
    assert!(matches!(d.read_packet(), Err(Error::Eof)));
    // 0.25 s is sample 11025, in the third packet
    d.seek(250_000).unwrap();
    assert_eq!(d.read_packet().unwrap().pts, Some(8192));

    // cut short or damaged: an error or fewer packets, never a panic
    for cut in 0..bytes.len().min(400) {
        for data in [bytes[..cut].to_vec(), bytes[..bytes.len() - cut].to_vec()] {
            if let Ok(mut d) = open(Input::from_memory(data, "a.caf"), &Options::new()) {
                while d.read_packet().is_ok() {}
            }
        }
    }
    let tail = bytes.len() - 60;
    for i in (0..200).chain(tail..bytes.len()) {
        for v in [0u8, 0x7f, 0xff] {
            let mut data = bytes.clone();
            data[i] = v;
            if let Ok(mut d) = open(Input::from_memory(data, "a.caf"), &Options::new()) {
                for _ in 0..100 {
                    if d.read_packet().is_err() {
                        break;
                    }
                }
            }
        }
    }
}
