//! Small streams made with x265 from synthetic pictures, each picture with its hash in the
//! stream; and what damage may not do: end in a panic or go on for ever.
use fffmpeg_core::h26x::annexb_nals;
use fffmpeg_core::{CodecId, CodecParameters, Decoder, Error, Frame, Packet, PixelFormat, VideoFrame};
use fffmpeg_formats::hash::md5;
use fffmpeg_hevc::HevcDecoder;

/// Slices, 4 reference pictures, weighted prediction, transform skip, open GOPs.
const TOOLS_8: &[u8] = include_bytes!("data/tools8.hevc");
/// 10 bits, scaling lists, lossless blocks, constrained intra prediction, chroma QP offsets.
const TOOLS_10: &[u8] = include_bytes!("data/tools10.hevc");
/// Small blocks without wavefronts.
const SMALL: &[u8] = include_bytes!("data/small16.hevc");

fn decoder(extradata: &[u8]) -> HevcDecoder {
    let mut p = CodecParameters::video(CodecId::Hevc, 0, 0, PixelFormat::Yuv420p);
    p.extradata = extradata.to_vec();
    HevcDecoder::new(&p).expect("decoder")
}

/// Send the NAL units one picture after the other; the frames and the number of errors.
fn decode(dec: &mut HevcDecoder, nals: &[Vec<u8>]) -> (Vec<VideoFrame>, usize) {
    let (mut frames, mut errors) = (Vec::new(), 0);
    let mut drain = |dec: &mut HevcDecoder| loop {
        match dec.receive_frame() {
            Ok(Frame::Video(f)) => frames.push(f),
            Err(Error::Again | Error::Eof) => break,
            other => panic!("{other:?}"),
        }
    };
    let mut packets: Vec<Vec<u8>> = vec![Vec::new()];
    for n in nals {
        let first = n.len() > 2 && n[0] >> 1 & 63 < 32 && n[2] & 0x80 != 0;
        if first && packets.last().is_some_and(|p| !p.is_empty()) {
            packets.push(Vec::new());
        }
        let p = packets.last_mut().expect("a packet");
        p.extend_from_slice(&[0, 0, 0, 1]);
        p.extend_from_slice(n);
    }
    for (i, data) in packets.into_iter().enumerate() {
        let packet = Packet { data, pts: Some(i as i64), ..Default::default() };
        errors += dec.send_packet(&packet).is_err() as usize;
        drain(dec);
    }
    errors += dec.flush().is_err() as usize;
    drain(dec);
    (frames, errors)
}

fn nals(data: &[u8]) -> Vec<Vec<u8>> {
    annexb_nals(data).into_iter().map(|n| n.to_vec()).collect()
}

#[test]
fn pictures_have_the_hashes_of_the_encoder() {
    let cases = [
        (TOOLS_8, 14, (234, 130), PixelFormat::Yuv420p),
        (TOOLS_10, 10, (200, 120), PixelFormat::Yuv420p10le),
        (SMALL, 10, (176, 112), PixelFormat::Yuv420p),
        (include_bytes!("data/gray8.hevc"), 6, (152, 88), PixelFormat::Gray8),
        (include_bytes!("data/s422_10.hevc"), 6, (154, 90), PixelFormat::Yuv422p10le),
        (include_bytes!("data/s444_12.hevc"), 6, (152, 90), PixelFormat::Yuv444p12le),
        (include_bytes!("data/gbr8.hevc"), 6, (136, 72), PixelFormat::Gbrp),
    ];
    for (data, count, size, format) in cases {
        let mut first = None;
        for threads in [1, 2, 5, 16] {
            let mut dec = decoder(&[]);
            dec.set_threads(threads);
            dec.check_hashes(md5);
            let (frames, errors) = decode(&mut dec, &nals(data));
            assert_eq!((frames.len(), errors, dec.checked()), (count, 0, (count, 0)));
            assert!(frames.iter().all(|f| ((f.width, f.height), f.format) == (size, format)), "{:?}", frames[0].format);
            assert!(frames[0].key);
            // frames, order and time stamps do not depend on the threads
            let all: Vec<_> = frames.into_iter().map(|f| (f.pts, f.planes.into_iter().map(|p| p.data))).collect();
            let all: Vec<(_, Vec<_>)> = all.into_iter().map(|(t, p)| (t, p.collect())).collect();
            assert!(*first.get_or_insert_with(|| all.clone()) == all);
        }
    }
}

/// Pictures are used again, but not for a stream of another size or depth.
#[test]
fn a_stream_changes_its_size_and_depth() {
    let one: Vec<_> = [TOOLS_8, SMALL, TOOLS_10].iter().flat_map(|d| nals(d)).collect();
    let all: Vec<_> = (0..12).flat_map(|_| one.clone()).collect();
    for threads in [1, 6] {
        let mut dec = decoder(&[]);
        dec.set_threads(threads);
        dec.check_hashes(md5);
        let (frames, errors) = decode(&mut dec, &all);
        assert_eq!((frames.len(), errors, dec.checked()), (12 * 34, 0, (12 * 34, 0)));
    }
}

#[test]
fn length_prefixed_packets_with_parameter_sets_in_the_extradata() {
    let all = nals(SMALL);
    let (sets, slices): (Vec<_>, Vec<_>) = all.iter().cloned().partition(|n| (32..=34).contains(&(n[0] >> 1 & 63)));
    let mut hvcc = vec![1u8; 21];
    hvcc.extend([0xff, 3]);
    for kind in 32..35u8 {
        let n = sets.iter().find(|n| n[0] >> 1 & 63 == kind).expect("parameter set");
        hvcc.extend([0x80 | kind, 0, 1]);
        hvcc.extend((n.len() as u16).to_be_bytes());
        hvcc.extend(n);
    }
    let mut dec = decoder(&hvcc);
    dec.check_hashes(md5);
    for n in slices {
        let mut data = (n.len() as u32).to_be_bytes().to_vec();
        data.extend(n);
        // (SEI messages come in packets of their own here, behind their picture)
        let _ = dec.send_packet(&Packet { data, ..Default::default() });
    }
    dec.flush().unwrap();
    let mut n = 0;
    while let Ok(Frame::Video(_)) = dec.receive_frame() {
        n += 1;
    }
    assert_eq!(n, 10);
}

#[test]
fn a_lost_picture_takes_those_that_refer_to_it_along() {
    let mut all = nals(SMALL);
    // the second picture in coding order, others refer to it
    let second = all.iter().enumerate().filter(|(_, n)| n[0] >> 1 & 63 < 32).nth(1).map(|(i, _)| i).unwrap();
    // (and the hash behind it)
    all.drain(second..second + 2);
    let mut dec = decoder(&[]);
    dec.check_hashes(md5);
    let (frames, errors) = decode(&mut dec, &all);
    assert!(errors > 0 && (5..9).contains(&frames.len()), "{} frames, {errors} errors", frames.len());
    // what comes out is right
    assert_eq!(dec.checked().0, frames.len());
}

#[test]
fn starts_at_the_first_key_picture() {
    let mut all = nals(SMALL);
    let first = all.iter().position(|n| n[0] >> 1 & 63 < 32).unwrap();
    all.remove(first);
    let (frames, _) = decode(&mut decoder(&[]), &all);
    assert_eq!(frames.len(), 5);
}

#[test]
fn damage_is_survived() {
    // xorshift
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut random = move |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % n as u64) as usize
    };
    let rounds = std::env::var("FFFMPEG_FUZZ_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(120);
    for round in 0..rounds {
        for data in [TOOLS_8, TOOLS_10, SMALL] {
            let mut all = nals(data);
            for _ in 0..1 + random(4) {
                let i = random(all.len());
                let n = &mut all[i];
                match random(5) {
                    0 => n.truncate(random(n.len()).max(1)),
                    1 => {
                        all.remove(i);
                    }
                    2 => {
                        let other = random(all.len());
                        all.swap(i, other);
                    }
                    _ => {
                        for _ in 0..1 + random(6) {
                            // (the header fields at the start are worth more damage)
                            let at = if random(2) == 0 { random(n.len().min(24)) } else { random(n.len()) };
                            n[at] ^= 1 << random(8);
                        }
                    }
                }
            }
            // damage does the same whatever the number of threads
            let results = [1, 4].map(|threads| {
                let mut dec = decoder(&[]);
                dec.set_threads(threads);
                let (frames, _) = decode(&mut dec, &all);
                assert!(frames.len() <= 40, "round {round}");
                frames.into_iter().map(|f| f.planes.into_iter().map(|p| p.data).collect::<Vec<_>>()).collect::<Vec<_>>()
            });
            assert!(results[0] == results[1], "round {round}: threads differ");
        }
    }
}
