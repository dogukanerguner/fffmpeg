//! Program streams (`mpeg`, `vob`, `dvd`, `svcd`, `vcd`), written and read again.
mod common;
use common::*;
use fffmpeg_core::{CodecId, CodecParameters, Input, Metadata, Options, Packet, ProbeData, Stream};

/// Pictures with the headers of MPEG-2 (352x288, 25 per second), I and P only, and MP2.
fn programme(frames: u32) -> (Vec<Stream>, Vec<Packet>) {
    let mut v = CodecParameters::new(CodecId::Mpeg2Video);
    (v.width, v.height) = (352, 288);
    v.frame_rate = fffmpeg_core::Rational::new(25, 1);
    let mut a = CodecParameters::new(CodecId::Mp2);
    (a.sample_rate, a.channels) = (48_000, 2);
    let tb = fffmpeg_core::Rational::new(1, 90_000);
    let streams = vec![Stream::new(0, v, tb), Stream::new(1, a, tb)];
    let mut packets = Vec::new();
    let mut sound = 0;
    for n in 0..frames {
        let key = n % 12 == 0;
        let mut d = Vec::new();
        if key {
            d.extend_from_slice(&[0, 0, 1, 0xb3, 0x16, 0x01, 0x20, 0x13, 0xff, 0xff, 0xe0, 0x18]);
            d.extend_from_slice(&[0, 0, 1, 0xb5, 0x14, 0x8a, 0, 1, 0, 0]);
            d.extend_from_slice(&[0, 0, 1, 0xb8, 0, 8, 0, 0x40]);
        }
        let shown = n % 12;
        d.extend_from_slice(&[
            0,
            0,
            1,
            0,
            (shown >> 2) as u8,
            (shown << 6) as u8 | if key { 8 } else { 16 },
            0xff,
            0xf8,
        ]);
        d.extend_from_slice(&[0, 0, 1, 0xb5, 0x81, 0x1f, 0xf3, 0x41, 0x80, 0, 0, 1, 1]);
        d.extend(noise(n, if key { 9000 } else { 1500 }).iter().map(|b| b | 2));
        let t = i64::from(n) * 3600;
        packets.push(packet(0, d, t, t, 3600, key));
        while sound * 2160 < t + 3600 {
            packets.push(packet(1, mpa_frame(2, sound as u32), sound * 2160, sound * 2160, 2160, true));
            sound += 1;
        }
    }
    (streams, packets)
}

fn open(data: Vec<u8>) -> fffmpeg_core::Result<Box<dyn fffmpeg_core::Demuxer>> {
    let reg = registry();
    (reg.demuxer_by_name("mpeg").unwrap().demuxer.unwrap())(Input::from_memory(data, "a.mpg"), &Options::new())
}

#[test]
fn what_is_written_is_read() {
    let (streams, packets) = programme(75);
    for (name, sector, first) in
        [("mpeg", 2048, 0x21), ("vcd", 2324, 0x21), ("vob", 2048, 0x44), ("svcd", 2324, 0x44), ("dvd", 2048, 0x44)]
    {
        let mut o = Options::new();
        o.set("packetsize", &sector.to_string());
        let data = mux_to_memory(name, &streams, &Metadata::new(), &o, &packets);
        assert_eq!(data.len() % sector, 0, "{name}");
        for s in data.chunks(sector) {
            // (MPEG-1 has packs only now and then)
            assert!(s.starts_with(&[0, 0, 1]) && s[3] >= 0xba, "{name}");
            assert!(
                s[3] == 0xba && s[4] & 0xf4 == first & 0xf4 || s[3] != 0xba && name == "mpeg",
                "{name} {:x?}",
                &s[..5]
            );
        }
        if name == "vcd" {
            // a system header for each stream, and zeros behind the sound
            let headers: Vec<&[u8]> = data.chunks(sector).filter(|s| s[15] == 0xbb).map(|s| &s[21..25]).collect();
            assert_eq!(headers, [[1, 0xe1, 0xff, 0xe0], [5, 0xe0, 0xff, 0xc0]]);
            let mut sound = data.chunks(sector).filter(|s| s[15] == 0xc0);
            assert!(sound.all(|s| s[sector - 20..].iter().all(|b| *b == 0)));
        }
        let reg = registry();
        let probe = reg.demuxer_by_name("mpeg").unwrap().probe.unwrap();
        assert!(probe(&ProbeData { buf: &data[..data.len().min(65536)], filename: "" }) >= 50, "{name}");
        let mut d = open(data).unwrap();
        let find = |c: CodecId| d.streams().iter().position(|s| s.params.codec_id == c).unwrap();
        let (v, a) = (find(CodecId::Mpeg2Video), find(CodecId::Mp2));
        assert_eq!((d.streams()[v].params.width, d.streams()[v].params.height), (352, 288));
        assert_eq!((d.streams()[v].id, d.streams()[a].id), (0x1e0, 0x1c0));
        // (the navigation of a DVD is a stream of its own)
        assert_eq!(d.streams().len(), if name == "dvd" { 3 } else { 2 });
        let got = read_all(d.as_mut());
        for (theirs, ours) in [(v, 0), (a, 1)] {
            let x: Vec<&Packet> = packets.iter().filter(|p| p.stream_index == ours).collect();
            let y: Vec<&Packet> = got.iter().filter(|p| p.stream_index == theirs).collect();
            assert_eq!(x.len(), y.len(), "{name} {ours}");
            for (x, y) in x.iter().zip(&y) {
                assert!(x.data == y.data, "{name} {ours}");
                assert_eq!((x.pts.map(|t| t + 45_000), x.key), (y.pts, y.key), "{name} {ours}");
            }
        }
        d.seek(2_100_000).unwrap();
        let p = std::iter::from_fn(|| d.read_packet().ok()).find(|p| p.stream_index == v).unwrap();
        // (in the large sectors that key picture begins in a packet whose timestamps are another's)
        let group = if name == "svcd" { 24 } else { 36 };
        assert!(p.key && p.pts == Some(group * 3600 + 45_000), "{name} {:?}", p.pts);
    }
}

#[test]
fn options_and_refusals() {
    let (streams, packets) = programme(10);
    let mut o = Options::new();
    o.set("packetsize", "1024");
    o.set("muxpreload", "1");
    let data = mux_to_memory("vob", &streams, &Metadata::new(), &o, &packets);
    assert!(data.chunks(1024).all(|s| s.starts_with(&[0, 0, 1, 0xba])));
    let mut d = open(data).unwrap();
    assert_eq!(read_all(d.as_mut())[0].dts, Some(90_000));

    let reg = registry();
    let make = reg.muxer_by_name("mpeg").unwrap().muxer.unwrap();
    let aac = [aac_stream(0, 48_000, 2)];
    let mut m = make(fffmpeg_core::Output::null("a.mpg"), &Options::new()).unwrap();
    assert!(m.write_header(&aac, &Metadata::new()).is_err());
    o.set("packetsize", "3");
    assert!(make(fffmpeg_core::Output::null("a.mpg"), &o).is_err());
}

#[test]
fn damaged_files_do_no_harm() {
    let (streams, packets) = programme(30);
    let data = mux_to_memory("dvd", &streams, &Metadata::new(), &Options::new(), &packets);
    let mut x = 1u32;
    for round in 0..200 {
        let mut b = data.clone();
        for _ in 0..20 {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let at = (x >> 8) as usize % if round % 2 == 0 { 6000 } else { b.len() };
            b[at] = x as u8;
        }
        b.truncate(b.len() - (round * 977) % data.len());
        if let Ok(mut d) = open(b) {
            read_all(d.as_mut());
            let _ = d.seek(500_000);
            while d.read_packet().is_ok() {}
        }
    }
}
