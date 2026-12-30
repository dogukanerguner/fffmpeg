//! Small streams in which every choice of the syntax is made by chance (`data/`), and the CRC of what
//! ffmpeg makes of them. They say that they are from Xvid: its transform is the same everywhere.
use super::*;

const STREAMS: [(&[u8], u32); 8] = [
    (include_bytes!("data/plain.m4v"), 0x86aa53a1),          // plain
    (include_bytes!("data/matrices.m4v"), 0xbb9a6af8),       // matrices
    (include_bytes!("data/quarter.m4v"), 0x3c6d9f06),        // quarter
    (include_bytes!("data/fields.m4v"), 0x803e0148),         // fields
    (include_bytes!("data/fields_quarter.m4v"), 0xb920ce08), // fields_quarter
    (include_bytes!("data/gmc1.m4v"), 0x16d02f45),           // gmc1
    (include_bytes!("data/gmc2.m4v"), 0xd3822a62),           // gmc2
    (include_bytes!("data/gmc3.m4v"), 0x325be39a),           // gmc3
];

/// One packet for each picture, with the headers before it.
fn packets(data: &[u8]) -> Vec<Vec<u8>> {
    let mut all = Vec::new();
    let mut from = 0;
    for (code, _, to) in units(data) {
        if code == PICTURE {
            all.push(data[from..to].to_vec());
            from = to;
        }
    }
    all
}

fn decoder(threads: &str) -> Mpeg4Decoder {
    let mut opts = Options::default();
    opts.set("threads", threads);
    Mpeg4Decoder::new(&CodecParameters::new(fffmpeg_core::CodecId::Mpeg4), &opts).unwrap()
}

/// The pictures one after the other, without padding.
fn decode(packets: &[Vec<u8>], threads: &str) -> Vec<u8> {
    let mut d = decoder(threads);
    let mut out = Vec::new();
    let mut take = |d: &mut Mpeg4Decoder| loop {
        match d.receive_frame() {
            Ok(Frame::Video(f)) => {
                for (i, p) in f.planes.iter().enumerate() {
                    let (w, h) = if i == 0 { (f.width, f.height) } else { (f.width.div_ceil(2), f.height.div_ceil(2)) };
                    (0..h).for_each(|y| out.extend_from_slice(&p.data[y * p.stride..][..w]));
                }
            }
            Ok(_) => {}
            Err(Error::Again | Error::Eof) => break,
            Err(_) => {}
        }
    };
    for p in packets {
        let _ = d.send_packet(&Packet::new(0, p.clone()));
        take(&mut d);
    }
    let _ = d.flush();
    take(&mut d);
    out
}

fn crc(data: &[u8]) -> u32 {
    !data
        .iter()
        .fold(!0, |c, &b| (0..8).fold(c ^ u32::from(b), |c, _| if c & 1 == 1 { c >> 1 ^ 0xedb8_8320 } else { c >> 1 }))
}

#[test]
fn pictures_are_those_of_ffmpeg() {
    for (i, (data, want)) in STREAMS.iter().enumerate() {
        for threads in ["1", "3"] {
            assert_eq!(crc(&decode(&packets(data), threads)), *want, "stream {i}, {threads} threads");
        }
    }
}

#[test]
fn damaged_streams_do_no_harm() {
    let mut state = 1u32;
    let mut chance = |n: usize| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as usize % n
    };
    for (data, _) in STREAMS {
        let whole = packets(data);
        for _ in 0..60 {
            let mut broken = whole.clone();
            for _ in 0..1 + chance(4) {
                let n = chance(broken.len());
                let p = &mut broken[n];
                if chance(4) == 0 {
                    p.truncate(chance(p.len().max(1)));
                } else if !p.is_empty() {
                    let at = chance(p.len());
                    p[at] ^= 1 << chance(8);
                }
            }
            decode(&broken, "1");
        }
    }
}

#[test]
fn headers_are_described() {
    let h = mpeg4_headers(&[STREAMS[2].0]).unwrap();
    assert_eq!((h.profile, h.reorders, h.quarter, h.packed), (Some(0xf5), true, true, false));
    assert!(mpeg4_headers(&[b"no header"]).is_none());
}

#[test]
fn what_would_differ_is_refused() {
    let data = STREAMS[0].0;
    let (_, from, to) = *units(data).iter().find(|u| (0x20..=0x2f).contains(&u.0)).unwrap();
    let plain = Layer::parse(&mut Bits::new(&data[from + 4..to])).unwrap();
    let layer = |width, height, interlaced, sprite| Layer { width, height, interlaced, sprite, ..plain.clone() };
    let refused = |user: &[u8], tag: &[u8; 4], l: Layer| {
        Habits::of(user).unwrap_or_default().check(u32::from_le_bytes(*tag), &l).is_err()
    };
    for old in [&b"XviD0012"[..], b"DivX413b1"] {
        assert!(refused(old, b"XVID", layer(63, 48, false, None)));
        assert!(refused(old, b"XVID", layer(64, 47, false, None)));
        assert!(refused(old, b"XVID", layer(64, 46, true, None)));
        assert!(!refused(old, b"XVID", layer(64, 46, false, None)));
    }
    for new in [&b"XviD0062"[..], b"DivX503b1009", b"Lavc60.1", b""] {
        assert!(!refused(new, b"XVID", layer(63, 47, true, Some((1, 2)))));
    }
    assert!(refused(b"DivX500b413", b"DX50", layer(64, 48, false, Some((1, 2)))));
    assert!(!refused(b"DivX500b413", b"DX50", layer(64, 48, false, None)));
    assert!(!refused(b"DivX500b481", b"DX50", layer(64, 48, false, Some((1, 2)))));
    assert!(refused(b"", b"xvix", layer(64, 48, true, None)));
}
