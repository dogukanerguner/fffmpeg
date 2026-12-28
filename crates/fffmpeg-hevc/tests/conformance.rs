//! The JCT-VC conformance streams (HEVC_v1) against the MD5 of the reference decoder's output
//! and the picture hashes in the streams.
//!
//! They are not part of the repository: `scripts/hevc-conformance.py DIR` fetches them, and
//! `FFFMPEG_HEVC_CONFORMANCE_DIR=DIR` turns the test on.
use fffmpeg_core::h26x::annexb_nals;
use fffmpeg_core::{CodecId, CodecParameters, Decoder, Error, Frame, Packet, PixelFormat};
use fffmpeg_formats::hash::{md5, Md5};
use fffmpeg_hevc::HevcDecoder;

/// Cut a stream into packets of one picture each.
fn pictures(data: &[u8]) -> Vec<Vec<u8>> {
    let mut out = vec![Vec::new()];
    let mut coded = false;
    for nal in annexb_nals(data) {
        let kind = nal[0] >> 1 & 63;
        let begins = if kind < 32 { nal.get(2).is_some_and(|b| b & 0x80 != 0) } else { matches!(kind, 32..=35 | 39) };
        if begins && coded {
            out.push(Vec::new());
            coded = false;
        }
        coded |= kind < 32;
        let p = out.last_mut().expect("a packet");
        p.extend_from_slice(&[0, 0, 0, 1]);
        p.extend_from_slice(nal);
    }
    out
}

/// The MD5 of all frames, and the picture hashes that were right and wrong.
fn decode(name: &str, data: &[u8], threads: usize) -> (String, (usize, usize)) {
    let mut dec = HevcDecoder::new(&CodecParameters::video(CodecId::Hevc, 0, 0, PixelFormat::Yuv420p)).unwrap();
    dec.set_threads(threads);
    dec.check_hashes(md5);
    let mut sum = Md5::new();
    let mut drain = |dec: &mut HevcDecoder| loop {
        match dec.receive_frame() {
            Ok(Frame::Video(f)) => {
                for (i, p) in f.planes.iter().enumerate() {
                    if i > 0 && name.starts_with("TSUNEQBD") {
                        // chroma of 9 bits next to luma of 10: frames have it at 10 bits
                        let v = p.data.chunks_exact(2).map(|v| u16::from_le_bytes([v[0], v[1]]) >> 1);
                        sum.update(&v.flat_map(u16::to_le_bytes).collect::<Vec<u8>>());
                    } else {
                        sum.update(&p.data);
                    }
                }
            }
            Err(Error::Again | Error::Eof) => break,
            other => panic!("{name}: {other:?}"),
        }
    };
    for data in pictures(data) {
        dec.send_packet(&Packet { data, ..Default::default() }).unwrap_or_else(|e| panic!("{name}: {e}"));
        drain(&mut dec);
    }
    dec.flush().unwrap();
    drain(&mut dec);
    (sum.finish().iter().map(|b| format!("{b:02x}")).collect(), dec.checked())
}

#[test]
fn conformance_streams_are_bit_exact() {
    let Ok(dir) = std::env::var("FFFMPEG_HEVC_CONFORMANCE_DIR") else {
        println!("skipping: FFFMPEG_HEVC_CONFORMANCE_DIR is not set");
        return;
    };
    let mut files: Vec<_> =
        std::fs::read_dir(&dir).expect("conformance directory").flatten().map(|e| e.path()).collect();
    files.retain(|p| p.extension().is_some_and(|e| e == "bit"));
    files.sort();
    let mut wrong = Vec::new();
    for f in &files {
        let name = f.file_stem().unwrap().to_string_lossy().to_string();
        let data = std::fs::read(f).unwrap();
        let (sum, (good, bad)) = decode(&name, &data, 1);
        // the same with several pictures at a time
        let same = decode(&name, &data, 5) == (sum.clone(), (good, bad));
        let want = std::fs::read_to_string(f.with_extension("md5")).unwrap_or_default().to_lowercase();
        let ok = want.contains(&sum) && bad == 0 && same;
        println!(
            "{} {name}: {sum}, {good} picture hashes right, {bad} wrong{}",
            if ok { "ok  " } else { "FAIL" },
            if same { "" } else { "; threads differ" }
        );
        if !ok {
            wrong.push(name);
        }
    }
    println!("{} of {} streams bit-exact", files.len() - wrong.len(), files.len());
    assert!(!files.is_empty() && wrong.is_empty(), "not bit-exact: {wrong:?}");
}
