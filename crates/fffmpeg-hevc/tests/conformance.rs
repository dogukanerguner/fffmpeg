//! The JCT-VC conformance streams (HEVC_v1, RExt) against the MD5 of the reference decoder's output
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

/// The MD5 of all frames, and the picture hashes that were right and wrong; `None` if the
/// decoder says that it does not do such streams.
fn decode(name: &str, data: &[u8], threads: usize) -> Option<(String, (usize, usize))> {
    let mut dec = HevcDecoder::new(&CodecParameters::video(CodecId::Hevc, 0, 0, PixelFormat::Yuv420p)).unwrap();
    dec.set_threads(threads);
    dec.check_hashes(md5);
    let mut sum = Md5::new();
    let mut drain = |dec: &mut HevcDecoder| loop {
        match dec.receive_frame() {
            Ok(Frame::Video(f)) => {
                for (i, p) in f.planes.iter().enumerate() {
                    // luma and chroma of different depths: frames have both at the larger one
                    let down = match (&name.split('_').take(2).collect::<Vec<_>>()[..], i) {
                        (["TSUNEQBD", _], 1..) => 1,
                        (["Bitdepth", "A"], 1..) | (["Bitdepth", "B"], 0) => 4,
                        _ => 0,
                    };
                    if down > 0 {
                        let v = p.data.chunks_exact(2).map(|v| u16::from_le_bytes([v[0], v[1]]) >> down);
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
        match dec.send_packet(&Packet { data, ..Default::default() }) {
            Err(Error::Unsupported(what)) => {
                println!("     {name}: {what}");
                return None;
            }
            r => r.unwrap_or_else(|e| panic!("{name}: {e}")),
        }
        drain(&mut dec);
    }
    dec.flush().unwrap();
    drain(&mut dec);
    Some((sum.finish().iter().map(|b| format!("{b:02x}")).collect(), dec.checked()))
}

/// Streams with extended precision, more than 12 bits, or aligned bypass decoding.
const REFUSED: [&str; 14] = [
    "EXTPREC_HIGHTHROUGHPUT_444_16_INTRA_10BIT_RExt_Sony_1",
    "EXTPREC_HIGHTHROUGHPUT_444_16_INTRA_12BIT_RExt_Sony_1",
    "EXTPREC_HIGHTHROUGHPUT_444_16_INTRA_16BIT_RExt_Sony_1",
    "EXTPREC_HIGHTHROUGHPUT_444_16_INTRA_8BIT_RExt_Sony_1",
    "EXTPREC_MAIN_444_16_INTRA_10BIT_RExt_Sony_1",
    "EXTPREC_MAIN_444_16_INTRA_12BIT_RExt_Sony_1",
    "EXTPREC_MAIN_444_16_INTRA_16BIT_RExt_Sony_1",
    "EXTPREC_MAIN_444_16_INTRA_8BIT_RExt_Sony_1",
    "GENERAL_16b_400_RExt_Sony_1",
    "GENERAL_16b_444_RExt_Sony_2",
    "GENERAL_16b_444_highThroughput_RExt_Sony_2",
    "WAVETILES_RExt_Sony_2",
    "WPP_AND_TILE_AND_CABAC_BYPASS_ALIGN_1_HIGH_TP_444_14BIT_RExt_Apple_2",
    "WPP_AND_TILE_AND_CABAC_EXT_PREC_1_HIGH_TP_444_14BIT_RExt_Apple_2",
];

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
    let (mut wrong, mut refused) = (Vec::new(), 0);
    for f in &files {
        let name = f.file_stem().unwrap().to_string_lossy().to_string();
        let data = std::fs::read(f).unwrap();
        let Some((sum, (good, bad))) = decode(&name, &data, 1) else {
            refused += 1;
            if !REFUSED.contains(&name.as_str()) {
                wrong.push(name);
            }
            continue;
        };
        // the same with several pictures at a time
        let same = decode(&name, &data, 5) == Some((sum.clone(), (good, bad)));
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
    println!("{} of {} streams bit-exact, {refused} refused", files.len() - wrong.len() - refused, files.len());
    assert!(!files.is_empty() && wrong.is_empty(), "not bit-exact: {wrong:?}");
}
