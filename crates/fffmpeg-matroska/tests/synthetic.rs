//! Tests that need no external tools: hand-built Matroska files exercising the rarer
//! parts of the format, mux → demux round trips for every supported codec mapping, and
//! robustness against damaged input.
mod common;
use common::*;
use fffmpeg_core::{
    Chapter, CodecId, CodecParameters, ColorMatrix, ColorRange, Demuxer, Hdr, Input, Mastering, MediaType, Metadata,
    Muxer, Options, Output, Packet, PixelFormat, Rational, SampleFormat, Stream,
};
use fffmpeg_matroska::ebml::{self, id};
use fffmpeg_matroska::{MatroskaDemuxer, MatroskaMuxer};

fn open_mem(data: Vec<u8>) -> MatroskaDemuxer {
    MatroskaDemuxer::open(Input::from_memory(data, "mem"), &Options::new()).unwrap()
}

fn ebml_header(doc_type: &str) -> Vec<u8> {
    let mut b = Vec::new();
    ebml::put_master(&mut b, id::EBML, |h| {
        ebml::put_uint(h, id::EBML_VERSION, 1);
        ebml::put_uint(h, id::EBML_READ_VERSION, 1);
        ebml::put_uint(h, id::EBML_MAX_ID_LENGTH, 4);
        ebml::put_uint(h, id::EBML_MAX_SIZE_LENGTH, 8);
        ebml::put_string(h, id::DOC_TYPE, doc_type);
        ebml::put_uint(h, id::DOC_TYPE_VERSION, 4);
        ebml::put_uint(h, id::DOC_TYPE_READ_VERSION, 2);
    });
    b
}

fn simple_block(track: u8, rel: i16, flags: u8, payload: &[u8]) -> Vec<u8> {
    let mut body = vec![0x80 | track];
    body.extend_from_slice(&rel.to_be_bytes());
    body.push(flags);
    body.extend_from_slice(payload);
    let mut b = Vec::new();
    ebml::put_binary(&mut b, id::SIMPLE_BLOCK, &body);
    b
}

fn block_group(track: u8, rel: i16, payload: &[u8], duration: Option<u64>, reference: Option<i64>) -> Vec<u8> {
    let mut b = Vec::new();
    ebml::put_master(&mut b, id::BLOCK_GROUP, |g| {
        let mut body = vec![0x80 | track];
        body.extend_from_slice(&rel.to_be_bytes());
        body.push(0);
        body.extend_from_slice(payload);
        ebml::put_binary(g, id::BLOCK, &body);
        if let Some(d) = duration {
            ebml::put_uint(g, id::BLOCK_DURATION, d);
        }
        if let Some(r) = reference {
            ebml::put_sint(g, id::REFERENCE_BLOCK, r);
        }
    });
    b
}

struct Hand {
    file: Vec<u8>,
    /// (stream, pts, duration, key, payload)
    expect: Vec<(usize, i64, i64, bool, Vec<u8>)>,
}

/// A file using everything ffmpeg's muxer never writes: all three lacing modes, zlib
/// and header-stripping content encodings, BlockGroups with ReferenceBlock, Void and
/// CRC-32 elements, unknown elements, negative relative timestamps, blocks of unknown
/// tracks and an unknown-size Segment / Cluster.
fn handcrafted() -> Hand {
    let pcm =
        |n: usize, seed: u8| -> Vec<u8> { (0..n).map(|i| (i as u8).wrapping_mul(7).wrapping_add(seed)).collect() };
    let mut f = ebml_header("matroska");
    ebml::put_void(&mut f, 17);
    ebml::put_id(&mut f, id::SEGMENT);
    f.push(0xff); // unknown size
    ebml::put_binary(&mut f, id::CRC32, &[1, 2, 3, 4]);
    ebml::put_master(&mut f, id::INFO, |i| {
        ebml::put_uint(i, id::TIMESTAMP_SCALE, 1_000_000);
        ebml::put_string(i, id::TITLE, "Hand made");
        ebml::put_string(i, id::MUXING_APP, "test");
        ebml::put_float(i, id::DURATION, 3000.0);
        ebml::put_binary(i, 0x7FFE, b"unknown element"); // not a Matroska id
    });
    let audio = |t: &mut Vec<u8>, num: u64, codec: &str, rate: f64, bits: u64, extra: &dyn Fn(&mut Vec<u8>)| {
        ebml::put_master(t, id::TRACK_ENTRY, |e| {
            ebml::put_uint(e, id::TRACK_NUMBER, num);
            ebml::put_uint(e, id::TRACK_UID, 1000 + num);
            ebml::put_uint(e, id::TRACK_TYPE, 2);
            ebml::put_string(e, id::CODEC_ID, codec);
            ebml::put_master(e, id::AUDIO, |a| {
                ebml::put_float(a, id::SAMPLING_FREQUENCY, rate);
                ebml::put_uint(a, id::CHANNELS, 1);
                ebml::put_uint(a, id::BIT_DEPTH, bits);
            });
            extra(e);
        });
    };
    ebml::put_master(&mut f, id::TRACKS, |t| {
        audio(t, 1, "A_PCM/INT/LIT", 48000.0, 16, &|_| {});
        audio(t, 2, "A_PCM/INT/LIT", 48000.0, 16, &|e| ebml::put_uint(e, id::DEFAULT_DURATION, 10_000_000));
        audio(t, 3, "A_PCM/INT/LIT", 8000.0, 8, &|e| {
            ebml::put_master(e, id::CONTENT_ENCODINGS, |c| {
                ebml::put_master(c, id::CONTENT_ENCODING, |c| {
                    ebml::put_master(c, id::CONTENT_COMPRESSION, |c| ebml::put_uint(c, id::CONTENT_COMP_ALGO, 0));
                });
            });
        });
        ebml::put_master(t, id::TRACK_ENTRY, |e| {
            ebml::put_uint(e, id::TRACK_NUMBER, 4);
            ebml::put_uint(e, id::TRACK_UID, 1004);
            ebml::put_uint(e, id::TRACK_TYPE, 0x11);
            ebml::put_string(e, id::CODEC_ID, "S_TEXT/UTF8");
            ebml::put_string(e, id::LANGUAGE, "ger");
            ebml::put_uint(e, id::FLAG_DEFAULT, 0);
            ebml::put_uint(e, id::FLAG_FORCED, 1);
            ebml::put_master(e, id::CONTENT_ENCODINGS, |c| {
                ebml::put_master(c, id::CONTENT_ENCODING, |c| {
                    ebml::put_uint(c, id::CONTENT_ENCODING_SCOPE, 1);
                    ebml::put_uint(c, id::CONTENT_ENCODING_TYPE, 0);
                    ebml::put_master(c, id::CONTENT_COMPRESSION, |c| {
                        ebml::put_uint(c, id::CONTENT_COMP_ALGO, 3);
                        ebml::put_binary(c, id::CONTENT_COMP_SETTINGS, b"Hello ");
                    });
                });
            });
        });
        ebml::put_master(t, id::TRACK_ENTRY, |e| {
            ebml::put_uint(e, id::TRACK_NUMBER, 5);
            ebml::put_uint(e, id::TRACK_UID, 1005);
            ebml::put_uint(e, id::TRACK_TYPE, 1);
            ebml::put_string(e, id::CODEC_ID, "V_VP8");
            ebml::put_string(e, id::NAME, "The Video");
            ebml::put_uint(e, id::DEFAULT_DURATION, 40_000_000);
            ebml::put_master(e, id::VIDEO, |v| {
                ebml::put_uint(v, id::PIXEL_WIDTH, 160);
                ebml::put_uint(v, id::PIXEL_HEIGHT, 120);
                ebml::put_uint(v, id::DISPLAY_WIDTH, 320);
                ebml::put_uint(v, id::DISPLAY_HEIGHT, 120);
            });
        });
        audio(t, 6, "A_PCM/INT/LIT", 8000.0, 8, &|_| {});
    });
    let mut expect = Vec::new();
    // ---- cluster A: known size ----
    let mut c = Vec::new();
    ebml::put_binary(&mut c, id::CRC32, &[0; 4]);
    ebml::put_uint(&mut c, id::TIMESTAMP, 1000);
    ebml::put_uint(&mut c, id::POSITION, 0);
    // video: key frame, then a frame referencing it
    let key: Vec<u8> = vec![0x10, 0x02, 0x00, 0x9d, 0x01, 0x2a, 160, 0, 120, 0, 1, 2, 3, 4];
    let inter: Vec<u8> = vec![0x11, 0x02, 0x00, 9, 8, 7];
    c.extend(block_group(5, 0, &key, None, None));
    expect.push((4, 1000, 40, true, key.clone()));
    // Xiph lacing, no DefaultDuration: 1 ms, 5 ms, 2 ms of 48 kHz s16 mono
    let (a, b, d) = (pcm(96, 1), pcm(480, 2), pcm(192, 3));
    let mut laced = vec![2u8, 96, 255, 225];
    laced.extend_from_slice(&a);
    laced.extend_from_slice(&b);
    laced.extend_from_slice(&d);
    c.extend(simple_block(1, 0, 0x80 | 0x02, &laced));
    expect.push((0, 1000, 1, true, a));
    expect.push((0, 1001, 5, true, b));
    expect.push((0, 1006, 2, true, d));
    // EBML lacing with DefaultDuration 10 ms: sizes 960, 480 (-480), 1440 (+960), rest 960
    let frames = [pcm(960, 4), pcm(480, 5), pcm(1440, 6), pcm(960, 7)];
    let mut laced = vec![3u8, 0x43, 0xc0, 0x5e, 0x1f, 0x63, 0xbf];
    for fr in &frames {
        laced.extend_from_slice(fr);
    }
    c.extend(simple_block(2, 5, 0x80 | 0x06, &laced));
    for (i, fr) in frames.iter().enumerate() {
        expect.push((1, 1005 + 10 * i as i64, 10, true, fr.clone()));
    }
    ebml::put_void(&mut c, 40);
    // fixed lacing: 3 x 10 ms of 8 kHz u8 mono
    let frames = [pcm(80, 8), pcm(80, 9), pcm(80, 10)];
    let mut laced = vec![2u8];
    for fr in &frames {
        laced.extend_from_slice(fr);
    }
    c.extend(simple_block(6, 20, 0x80 | 0x04, &laced));
    for (i, fr) in frames.iter().enumerate() {
        expect.push((5, 1020 + 10 * i as i64, 10, true, fr.clone()));
    }
    // zlib compressed frame: 20 ms of 8 kHz u8 mono
    let raw = pcm(160, 11);
    c.extend(simple_block(3, 30, 0x80, &miniz_oxide::deflate::compress_to_vec_zlib(&raw, 6)));
    expect.push((2, 1030, 20, true, raw));
    c.extend(block_group(5, 40, &inter, None, Some(-40)));
    expect.push((4, 1040, 40, false, inter));
    // header-stripped subtitle with a duration
    c.extend(block_group(4, 40, b"world", Some(500), None));
    expect.push((3, 1040, 500, true, b"Hello world".to_vec()));
    ebml::put_binary(&mut f, id::CLUSTER, &c);
    // ---- cluster B: unknown size, ended by the next level 1 element ----
    ebml::put_id(&mut f, id::CLUSTER);
    f.extend_from_slice(&[0x01, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]);
    ebml::put_uint(&mut f, id::TIMESTAMP, 2000);
    let early = pcm(96, 12);
    f.extend(simple_block(1, -5, 0x80, &early)); // negative relative timestamp
    expect.push((0, 1995, 1, true, early));
    f.extend(simple_block(99, 0, 0x80, b"block of a track that does not exist"));
    ebml::put_binary(&mut f, id::ENCRYPTED_BLOCK, b"ignored");
    let last = pcm(480, 13);
    f.extend(simple_block(1, 100, 0x80, &last));
    expect.push((0, 2100, 5, true, last));
    ebml::put_master(&mut f, id::TAGS, |t| {
        ebml::put_master(t, id::TAG, |t| {
            ebml::put_master(t, id::TARGETS, |x| ebml::put_uint(x, id::TAG_TRACK_UID, 1005));
            ebml::put_master(t, id::SIMPLE_TAG, |s| {
                ebml::put_string(s, id::TAG_NAME, "COMMENT");
                ebml::put_string(s, id::TAG_STRING, "per track");
                ebml::put_master(s, id::SIMPLE_TAG, |s| {
                    ebml::put_string(s, id::TAG_NAME, "NESTED");
                    ebml::put_string(s, id::TAG_STRING, "inner");
                });
            });
        });
        ebml::put_master(t, id::TAG, |t| {
            ebml::put_master(t, id::TARGETS, |x| ebml::put_uint(x, id::TARGET_TYPE_VALUE, 50));
            ebml::put_master(t, id::SIMPLE_TAG, |s| {
                ebml::put_string(s, id::TAG_NAME, "ARTIST");
                ebml::put_string(s, id::TAG_STRING, "Somebody");
            });
        });
        ebml::put_master(t, id::TAG, |t| {
            ebml::put_master(t, id::TARGETS, |x| ebml::put_uint(x, id::TAG_CHAPTER_UID, 7));
            ebml::put_master(t, id::SIMPLE_TAG, |s| {
                ebml::put_string(s, id::TAG_NAME, "CHAPTERONLY");
                ebml::put_string(s, id::TAG_STRING, "x");
            });
        });
    });
    ebml::put_master(&mut f, id::CHAPTERS, |c| {
        ebml::put_master(c, id::EDITION_ENTRY, |e| {
            let atom = |e: &mut Vec<u8>,
                        start: u64,
                        end: Option<u64>,
                        title: &str,
                        hidden: bool,
                        nested: &dyn Fn(&mut Vec<u8>)| {
                ebml::put_master(e, id::CHAPTER_ATOM, |a| {
                    ebml::put_uint(a, id::CHAPTER_UID, start + 1);
                    ebml::put_uint(a, id::CHAPTER_TIME_START, start);
                    if let Some(end) = end {
                        ebml::put_uint(a, id::CHAPTER_TIME_END, end);
                    }
                    if hidden {
                        ebml::put_uint(a, id::CHAPTER_FLAG_HIDDEN, 1);
                    }
                    ebml::put_master(a, id::CHAPTER_DISPLAY, |d| {
                        ebml::put_string(d, id::CHAP_STRING, title);
                        ebml::put_string(d, id::CHAP_LANGUAGE, "eng");
                    });
                    nested(a);
                });
            };
            atom(e, 0, None, "One", false, &|_| {});
            atom(e, 1_000_000_000, Some(1_500_000_000), "Two", false, &|a| {
                ebml::put_master(a, id::CHAPTER_ATOM, |n| {
                    ebml::put_uint(n, id::CHAPTER_TIME_START, 1_200_000_000);
                    ebml::put_master(n, id::CHAPTER_DISPLAY, |d| ebml::put_string(d, id::CHAP_STRING, "Two and a bit"));
                });
            });
            atom(e, 1_700_000_000, None, "Hidden", true, &|_| {});
            atom(e, 2_000_000_000, None, "Three", false, &|_| {});
        });
    });
    Hand { file: f, expect }
}

fn check_hand(d: &mut MatroskaDemuxer, expect: &[(usize, i64, i64, bool, Vec<u8>)]) {
    let got = read_all(d);
    assert_eq!(got.len(), expect.len());
    for (i, (p, e)) in got.iter().zip(expect).enumerate() {
        assert_eq!((p.stream_index, p.pts, p.duration, p.key), (e.0, Some(e.1), e.2, e.3), "packet {i}");
        assert_eq!(p.dts, p.pts, "packet {i}");
        assert!(p.data == e.4, "packet {i}: payload");
        assert_eq!(p.time_base, Rational::new(1, 1000));
    }
}

#[test]
fn handcrafted_file() {
    let hand = handcrafted();
    let mut d = open_mem(hand.file.clone());
    assert_eq!(d.doc_type(), "matroska");
    assert_eq!(d.duration(), Some(3_000_000));
    let s = d.streams().to_vec();
    assert_eq!(s.len(), 6);
    assert_eq!(s[0].params.codec_id, CodecId::PcmS16le);
    assert_eq!((s[0].params.sample_rate, s[0].params.channels, s[0].params.bits_per_sample), (48000, 1, 16));
    assert_eq!(s[0].params.block_align, 2);
    assert_eq!(s[0].params.sample_fmt, Some(SampleFormat::S16));
    assert_eq!(s[2].params.codec_id, CodecId::PcmU8);
    assert_eq!(s[3].params.codec_id, CodecId::Subrip);
    assert_eq!(s[3].language(), Some("ger"));
    assert!(s[3].disposition.forced && !s[3].disposition.default);
    assert!(s[0].disposition.default, "FlagDefault defaults to 1");
    assert_eq!(s[0].language(), Some("eng"), "Language defaults to eng");
    assert_eq!(s[4].params.codec_id, CodecId::Vp8);
    assert_eq!((s[4].params.width, s[4].params.height), (160, 120));
    assert_eq!(s[4].params.sar, Rational::new(2, 1));
    assert_eq!(s[4].params.frame_rate, Rational::new(25, 1));
    assert_eq!(s[4].metadata.get_ci("title"), Some("The Video"));
    assert_eq!(s[4].id, 5);
    assert_eq!(s[1].duration, Some(3000));
    assert_eq!(d.metadata().get_ci("title"), Some("Hand made"));
    assert_eq!(d.metadata().get_ci("encoder"), Some("test"));
    // Tags and Chapters sit behind the clusters: not known yet without a SeekHead ...
    assert!(d.chapters().is_empty());
    check_hand(&mut d, &hand.expect);
    // ... but picked up when the reader gets there.
    assert_eq!(d.metadata().get_ci("ARTIST"), Some("Somebody"));
    assert!(d.metadata().get_ci("CHAPTERONLY").is_none());
    assert_eq!(d.streams()[4].metadata.get_ci("COMMENT"), Some("per track"));
    assert_eq!(d.streams()[4].metadata.get_ci("COMMENT/NESTED"), Some("inner"));
    let c: Vec<(i64, i64, &str)> = d.chapters().iter().map(|c| (c.start_us, c.end_us, c.title.as_str())).collect();
    assert_eq!(
        c,
        vec![
            (0, 1_000_000, "One"),
            (1_000_000, 1_500_000, "Two"),
            (1_200_000, 2_000_000, "Two and a bit"),
            (2_000_000, 3_000_000, "Three")
        ]
    );
    // seeking without Cues and without a known Segment size
    d.seek(0).unwrap();
    check_hand(&mut d, &hand.expect);
    d.seek(2_050_000).unwrap();
    // the file has a video track, so the entry point is the cluster with its last keyframe
    let p = d.read_packet().unwrap();
    assert_eq!((p.stream_index, p.pts, p.key), (4, Some(1000), true));

    // identical through a non-seekable reader
    let mut d = MatroskaDemuxer::open(
        Input::from_reader(Box::new(std::io::Cursor::new(hand.file.clone())), "pipe"),
        &Options::new(),
    )
    .unwrap();
    check_hand(&mut d, &hand.expect);
    assert_eq!(d.chapters().len(), 4);

    // and ffprobe agrees on every packet of this file
    if have("ffprobe") {
        let dir = TempDir::new("hand");
        let path = dir.path("hand.mkv");
        std::fs::write(&path, &hand.file).unwrap();
        // (ffmpeg gives up on the last cluster at the block of the unknown track, so it
        // misses the final packet that we still deliver)
        let theirs = ffprobe_packets(&path);
        assert_eq!(theirs.len(), hand.expect.len() - 1);
        for (t, e) in theirs.iter().zip(&hand.expect) {
            let what = format!("ffprobe packet at {}: {t:?}", e.1);
            assert_eq!((t.stream, t.pts, t.dts, t.duration, t.key), (e.0, Some(e.1), Some(e.1), e.2, e.3), "{what}");
            assert_eq!((t.size, t.crc), (e.4.len(), crc32(&e.4)), "{what}");
        }
    }
}

// -------------------------------------------------------------------------------------
// mux → demux
// -------------------------------------------------------------------------------------

fn video(codec: CodecId, extradata: &[u8]) -> Stream {
    let mut p = CodecParameters::video(codec, 320, 240, PixelFormat::Yuv420p);
    p.extradata = extradata.to_vec();
    p.frame_rate = Rational::new(30000, 1001);
    Stream::new(0, p, Rational::new(1, 30000))
}

fn audio(codec: CodecId, rate: u32, channels: u16, extradata: &[u8]) -> Stream {
    let mut p = CodecParameters::audio(codec, rate, channels, SampleFormat::F32);
    p.extradata = extradata.to_vec();
    if let Some(b) = codec.pcm_bits() {
        p.bits_per_sample = b;
    }
    Stream::new(0, p, Rational::new(1, rate as i64))
}

fn subtitle(codec: CodecId, extradata: &[u8]) -> Stream {
    let mut p = CodecParameters::new(codec);
    p.extradata = extradata.to_vec();
    Stream::new(0, p, Rational::MILLIS)
}

fn wavpack_block(samples: u32, body: &[u8]) -> Vec<u8> {
    let mut b = b"wvpk".to_vec();
    b.extend_from_slice(&(body.len() as u32 + 24).to_le_bytes());
    b.extend_from_slice(&0x410u16.to_le_bytes());
    b.extend_from_slice(&[0; 10]);
    b.extend_from_slice(&samples.to_le_bytes());
    b.extend_from_slice(&0x1800u32.to_le_bytes());
    b.extend_from_slice(&0x1234_5678u32.to_le_bytes());
    b.extend_from_slice(body);
    b
}

fn mux(
    streams: &[Stream],
    meta: &Metadata,
    chapters: &[Chapter],
    packets: &[Packet],
    webm: bool,
    opts: &Options,
) -> Vec<u8> {
    let mut m = MatroskaMuxer::new(Output::memory(), opts, webm).unwrap();
    m.set_chapters(chapters);
    m.write_header(streams, meta).unwrap();
    for p in packets {
        m.write_packet(p).unwrap();
    }
    m.write_trailer().unwrap();
    m.into_output().into_memory().unwrap()
}

fn packet(stream: usize, pts: i64, duration: i64, tb: Rational, key: bool, data: Vec<u8>) -> Packet {
    Packet {
        stream_index: stream,
        data,
        pts: Some(pts),
        dts: Some(pts),
        duration,
        time_base: tb,
        key,
        pos: None,
        ..Default::default()
    }
}

#[test]
fn every_codec_mapping_round_trips() {
    let avcc = [1u8, 66, 0, 30, 0xff, 0xe1, 0, 4, 0x67, 66, 0, 30, 1, 0, 2, 0x68, 0xce];
    let mut hvcc = vec![1u8; 23];
    hvcc[22] = 0;
    let av1c = [0x81u8, 0x05, 0x0c, 0x00, 0x0a, 0x01, 0x00];
    let xiph = {
        let mut x = vec![2u8, 30, 20];
        x.extend_from_slice(&[1; 30]);
        x.extend_from_slice(&[3; 20]);
        x.extend_from_slice(&[5; 40]);
        x
    };
    let mut opus_head = b"OpusHead".to_vec();
    opus_head.extend_from_slice(&[1, 2, 0x38, 0x01, 0x80, 0xbb, 0, 0, 0, 0, 0]);
    let streaminfo: Vec<u8> = (0..34).collect();
    let mut alac = vec![0, 0, 0, 36];
    alac.extend_from_slice(b"alac");
    alac.extend_from_slice(&[0; 4]);
    alac.extend_from_slice(&[0, 0, 0x10, 0, 0, 16, 40, 10, 14, 2, 0, 255, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xac, 0x44]);
    let mut prores_frame = vec![0, 0, 0, 20];
    prores_frame.extend_from_slice(b"icpf");
    prores_frame.extend_from_slice(&[7; 12]);
    let ass_header =
        b"[Script Info]\nScriptType: v4.00+\n\n[V4+ Styles]\n\n[Events]\nFormat: Layer, Start, End, Text\n";

    // (stream template, payload, expected Matroska independent key flag)
    let mut cases: Vec<(Stream, Vec<u8>)> = vec![
        (video(CodecId::H264, &avcc), vec![0, 0, 0, 2, 0x65, 0x88]),
        (video(CodecId::Hevc, &hvcc), vec![0, 0, 0, 3, 0x26, 0x01, 0xaf]),
        (video(CodecId::Vp8, &[]), vec![0x10, 2, 0, 0x9d, 1, 0x2a]),
        (video(CodecId::Vp9, &[]), vec![0x82, 0x49, 0x83, 0x42]),
        (video(CodecId::Av1, &av1c), vec![0x32, 0x02, 0xaa, 0xbb]),
        (video(CodecId::Mpeg4, &[0, 0, 1, 0xb0, 1]), vec![0, 0, 1, 0xb6, 0x10]),
        (video(CodecId::Mpeg2Video, &[0, 0, 1, 0xb3, 9]), vec![0, 0, 1, 0, 0x0f]),
        (video(CodecId::Mpeg1Video, &[0, 0, 1, 0xb3, 8]), vec![0, 0, 1, 0, 0x0e]),
        (video(CodecId::Theora, &xiph), vec![0x3c, 1, 2]),
        (video(CodecId::Mjpeg, &[]), vec![0xff, 0xd8, 0xff, 0xd9]),
        (video(CodecId::ProRes, &[]), prores_frame),
        (video(CodecId::Ffv1, &[9, 8, 7]), vec![1, 2, 3, 4, 5]),
        (video(CodecId::RawVideo, &[]), vec![128; 320 * 240 * 3 / 2]),
        (video(CodecId::HuffYuv, &[4, 5, 6, 7]), vec![6; 33]),
        (video(CodecId::UtVideo, &[1; 16]), vec![7; 21]),
        (video(CodecId::DnxHd, &[]), vec![0, 0, 2, 0x80, 1]),
        (video(CodecId::Fffv, &[]), vec![b'F'; 9]),
        (audio(CodecId::Aac, 44100, 2, &[0x12, 0x10]), vec![0x21, 0x10, 5]),
        (audio(CodecId::Mp3, 44100, 2, &[]), vec![0xff, 0xfb, 0x90, 0x00, 1, 2]),
        (audio(CodecId::Mp2, 48000, 2, &[]), vec![0xff, 0xfd, 0x84, 0x00, 1]),
        (audio(CodecId::Ac3, 48000, 6, &[]), vec![0x0b, 0x77, 1, 2, 3]),
        (audio(CodecId::Eac3, 48000, 6, &[]), vec![0x0b, 0x77, 1, 2, 0x30]),
        (audio(CodecId::Dts, 48000, 6, &[]), vec![0x7f, 0xfe, 0x80, 0x01]),
        (audio(CodecId::TrueHd, 48000, 8, &[]), vec![1, 2, 3, 4, 0xf8, 0x72, 0x6f, 0xba]),
        (audio(CodecId::Vorbis, 48000, 2, &xiph), vec![0x0a, 1, 2]),
        (audio(CodecId::Opus, 48000, 2, &opus_head), vec![0xf8, 1, 2, 3]),
        (audio(CodecId::Flac, 48000, 2, &streaminfo), vec![0xff, 0xf8, 0xc9, 0x18, 0, 1]),
        (audio(CodecId::Alac, 44100, 2, &alac), vec![0x20, 0, 1]),
        (audio(CodecId::WavPack, 44100, 2, &[0x10, 0x04]), wavpack_block(4410, b"wavpack payload")),
        (audio(CodecId::PcmU8, 8000, 1, &[]), vec![128; 80]),
        (audio(CodecId::PcmS16le, 48000, 2, &[]), vec![1; 192]),
        (audio(CodecId::PcmS24le, 48000, 2, &[]), vec![2; 288]),
        (audio(CodecId::PcmS32le, 48000, 2, &[]), vec![3; 384]),
        (audio(CodecId::PcmS16be, 48000, 2, &[]), vec![4; 192]),
        (audio(CodecId::PcmS24be, 48000, 2, &[]), vec![5; 288]),
        (audio(CodecId::PcmS32be, 48000, 2, &[]), vec![6; 384]),
        (audio(CodecId::PcmF32le, 48000, 2, &[]), vec![7; 384]),
        (audio(CodecId::PcmF64le, 48000, 2, &[]), vec![8; 768]),
        (audio(CodecId::PcmAlaw, 8000, 1, &[]), vec![0xd5; 160]),
        (audio(CodecId::PcmMulaw, 8000, 1, &[]), vec![0xff; 160]),
        (audio(CodecId::AdpcmMs, 22050, 1, &[1, 2, 3, 4]), vec![9; 256]),
        (audio(CodecId::Wmav2, 44100, 2, &[0, 0, 0, 0, 1, 0]), vec![3; 100]),
        (subtitle(CodecId::Subrip, &[]), "Merhaba <b>dünya</b>".as_bytes().to_vec()),
        (subtitle(CodecId::Ass, ass_header), b"0,0,Default,,0,0,0,,Hello".to_vec()),
        (subtitle(CodecId::WebVtt, &[]), b"Cue text\nsecond line".to_vec()),
        (subtitle(CodecId::DvdSubtitle, b"size: 720x576\npalette: 000000\n"), vec![0, 9, 0, 4, 1, 2, 3, 4, 5]),
        (subtitle(CodecId::HdmvPgs, &[]), vec![0x16, 0, 3, 1, 2, 3]),
        (subtitle(CodecId::DvbSubtitle, &[0, 1, 0, 2]), vec![0x20, 0, 0x0f, 0x10]),
    ];
    for (i, (s, _)) in cases.iter_mut().enumerate() {
        s.index = i;
    }
    assert!(cases.len() < 127);
    let streams: Vec<Stream> = cases.iter().map(|c| c.0.clone()).collect();
    let mut packets = Vec::new();
    for round in 0..3i64 {
        for (i, (s, data)) in cases.iter().enumerate() {
            // each stream in its own time base
            let tb = s.time_base;
            let pts = fffmpeg_core::rescale(round * 1000, Rational::MILLIS, tb);
            let dur = fffmpeg_core::rescale(1000, Rational::MILLIS, tb);
            let key = s.media_type() != MediaType::Video || round == 0;
            packets.push(packet(i, pts, dur, tb, key, data.clone()));
        }
    }
    let file = mux(&streams, &Metadata::new(), &[], &packets, false, &Options::new());
    let mut d = open_mem(file);
    assert_eq!(d.streams().len(), cases.len());
    for (out, (inp, _)) in d.streams().iter().zip(&cases) {
        let (a, b) = (&out.params, &inp.params);
        let what = format!("stream {} ({})", inp.index, b.codec_id);
        assert_eq!(a.codec_id, b.codec_id, "{what}");
        assert_eq!(a.media_type, b.media_type, "{what}");
        if b.codec_id == CodecId::WavPack {
            assert_eq!(a.extradata, [0x10, 0x04], "{what}");
        } else {
            assert!(a.extradata == b.extradata, "{what}: extradata {:?} vs {:?}", a.extradata, b.extradata);
        }
        match b.media_type {
            MediaType::Video => {
                assert_eq!((a.width, a.height), (320, 240), "{what}");
                assert_eq!(a.frame_rate, Rational::new(30000, 1001), "{what}");
                if b.codec_id == CodecId::RawVideo {
                    assert_eq!(a.pix_fmt, Some(PixelFormat::Yuv420p));
                }
            }
            MediaType::Audio => {
                assert_eq!((a.sample_rate, a.channels), (b.sample_rate, b.channels), "{what}");
                if let Some(bits) = b.codec_id.pcm_bits() {
                    assert_eq!(a.bits_per_sample, bits, "{what}");
                }
            }
            _ => {}
        }
        assert_eq!(out.id, inp.index as u64 + 1);
        assert_eq!(out.time_base, Rational::new(1, 1000));
    }
    let got = read_all(&mut d);
    assert_eq!(got.len(), packets.len());
    // packets come back grouped per round; order inside a round is the write order
    for (g, p) in got.iter().zip(&packets) {
        let s = &streams[p.stream_index];
        let what = format!("stream {} ({})", p.stream_index, s.params.codec_id);
        assert_eq!(g.stream_index, p.stream_index, "{what}");
        assert!(
            g.data == p.data,
            "{what}: payload {:?} vs {:?}",
            &g.data[..g.data.len().min(16)],
            &p.data[..p.data.len().min(16)]
        );
        let ms = fffmpeg_core::rescale(p.pts.unwrap(), p.time_base, Rational::MILLIS);
        let reorder = matches!(
            s.params.codec_id,
            CodecId::H264 | CodecId::Hevc | CodecId::Mpeg4 | CodecId::Mpeg2Video | CodecId::Mpeg1Video
        );
        if s.params.codec_id == CodecId::Opus {
            assert_eq!(g.pts, Some(ms), "{what}: codec delay must cancel out");
        } else if s.params.codec_id.media_type() == MediaType::Video
            && s.params.codec_id != CodecId::Vp8
            && fourcc_mode(s.params.codec_id)
        {
            // VfW compatibility mode stores decode timestamps
            assert_eq!(g.pts.or(g.dts), Some(ms), "{what}");
        } else {
            assert_eq!(g.pts, Some(ms), "{what}");
            assert_eq!(g.dts, if reorder { None } else { Some(ms) }, "{what}");
        }
        assert_eq!(g.key, p.key, "{what}");
        if s.media_type() == MediaType::Subtitle {
            assert_eq!(g.duration, 1000, "{what}");
        }
    }
    assert_eq!(d.streams()[25].params.initial_padding, 312, "opus pre-skip becomes CodecDelay");
    assert_eq!(d.duration(), Some(3_007_000));
}

fn fourcc_mode(c: CodecId) -> bool {
    matches!(c, CodecId::HuffYuv | CodecId::UtVideo | CodecId::DnxHd | CodecId::Fffv)
}

#[test]
fn metadata_chapters_dispositions_and_video_properties() {
    let mut v = video(CodecId::Vp9, &[]);
    v.params.sar = Rational::new(4, 3);
    v.params.color.matrix = ColorMatrix::Bt709;
    v.params.color.range = ColorRange::Limited;
    v.params.color.primaries = 1;
    v.params.color.transfer = 1;
    v.params.frame_rate = Rational::new(25, 1);
    v.metadata.set("title", "Main video");
    v.disposition.default = true;
    let mut a = audio(CodecId::Opus, 48000, 2, &[]);
    a.index = 1;
    a.metadata.set("language", "tur");
    a.metadata.set("handler_name", "Sound Handler");
    a.metadata.set("DURATION", "stale value that must be replaced");
    a.params.initial_padding = 312;
    let mut s = subtitle(CodecId::WebVtt, &[]);
    s.index = 2;
    s.metadata.set("language", "zh-Hant-TW");
    s.disposition.forced = true;
    let mut meta = Metadata::new();
    meta.set("title", "The Title");
    meta.set("artist", "The Artist");
    meta.set("creation_time", "2020-05-06T07:08:09.000000Z");
    meta.set("major brand", "isom");
    let chapters = vec![
        Chapter { start_us: 0, end_us: 1_500_000, title: "Açılış".into() },
        Chapter { start_us: 1_500_000, end_us: 4_000_000, title: "Rest".into() },
    ];
    let tbv = Rational::new(1, 25);
    let tba = Rational::new(1, 48000);
    let mut packets = Vec::new();
    for i in 0..100i64 {
        packets.push(packet(0, i, 1, tbv, i % 25 == 0, vec![i as u8; 50]));
        // 20 ms opus packets, starting at -pre_skip like an encoder would
        for j in 0..2 {
            let n = i * 2 + j;
            packets.push(packet(1, n * 960 - 312, 960, tba, true, vec![0xf8, n as u8]));
        }
        if i % 40 == 10 {
            packets.push(packet(2, i * 40, 800, Rational::MILLIS, true, format!("cue {i}").into_bytes()));
        }
    }
    for webm in [false, true] {
        let file = mux(&[v.clone(), a.clone(), s.clone()], &meta, &chapters, &packets, webm, &Options::new());
        let mut d = open_mem(file.clone());
        assert_eq!(d.doc_type(), if webm { "webm" } else { "matroska" });
        assert_eq!(d.metadata().get_ci("title"), Some("The Title"));
        assert_eq!(d.metadata().get_ci("artist"), Some("The Artist"));
        assert_eq!(d.metadata().get("ARTIST"), Some("The Artist"), "tag names are upper-cased");
        assert_eq!(d.metadata().get("MAJOR_BRAND"), Some("isom"));
        assert_eq!(d.metadata().get_ci("creation_time"), Some("2020-05-06T07:08:09.000000Z"));
        assert!(d.metadata().get_ci("encoder").unwrap().starts_with("FFFmpeg"));
        assert_eq!(d.chapters(), &chapters[..]);
        let st = d.streams();
        assert_eq!(st[0].params.sar, Rational::new(4, 3));
        assert_eq!(st[0].params.color, v.params.color);
        assert_eq!(st[0].params.frame_rate, Rational::new(25, 1));
        assert_eq!(st[0].metadata.get_ci("title"), Some("Main video"));
        assert!(st[0].disposition.default && !st[1].disposition.default);
        assert!(st[2].disposition.forced);
        assert_eq!(st[0].language(), None);
        assert_eq!(st[1].language(), Some("tur"));
        assert_eq!(st[2].language(), Some("zh-Hant-TW"));
        assert_eq!(st[1].metadata.get("HANDLER_NAME"), Some("Sound Handler"));
        assert_eq!(st[1].params.initial_padding, 312);
        assert!(st[1].params.extradata.starts_with(b"OpusHead"));
        // the muxer's own statistics replace stale DURATION tags
        assert_eq!(st[0].metadata.get("DURATION"), Some("00:00:04.000000000"));
        // (audio: every timestamp is rounded to a tick before the codec delay, itself in
        // whole ticks, is added, as ffmpeg does: the last packet ends at 4001 ms)
        assert_eq!(st[1].metadata.get("DURATION"), Some("00:00:04.001000000"));
        assert_eq!(st[2].metadata.get("DURATION"), Some("00:00:04.400000000"));
        assert_eq!(d.duration(), Some(4_400_000));
        let got = read_all(&mut d);
        assert_eq!(got.len(), packets.len());
        let audio: Vec<&Packet> = got.iter().filter(|p| p.stream_index == 1).collect();
        assert_eq!(audio[0].pts, Some(-7), "CodecDelay is subtracted again");
        assert_eq!(audio[1].pts, Some(14), "13.5 ms is rounded to a tick, then the delay of 6 ticks goes on top");
        assert_eq!(audio[0].duration, 20);
        let subs: Vec<&Packet> = got.iter().filter(|p| p.stream_index == 2).collect();
        assert_eq!(subs.len(), 3);
        assert_eq!((subs[1].pts, subs[1].duration, subs[1].data.as_slice()), (Some(2000), 800, &b"cue 50"[..]));
        let video: Vec<&Packet> = got.iter().filter(|p| p.stream_index == 0).collect();
        assert!(video
            .iter()
            .enumerate()
            .all(|(i, p)| p.pts == Some(i as i64 * 40) && p.key == (i % 25 == 0) && p.duration == 40));

        // Cues: every video keyframe is reachable
        for (target, want) in [(0i64, 0i64), (999, 0), (1000, 1000), (2500, 2000), (3999, 3000), (90_000, 3000)] {
            d.seek(target * 1000).unwrap();
            let first_video = loop {
                let p = d.read_packet().unwrap();
                if p.stream_index == 0 {
                    break p;
                }
            };
            assert_eq!((first_video.pts, first_video.key), (Some(want), true), "seek to {target} ms");
        }
        // the same file without its index (cut off before the Cues) still seeks
        let cues_at = file.windows(4).rposition(|w| w == [0x1C, 0x53, 0xBB, 0x6B]).unwrap();
        let mut d = open_mem(file[..cues_at].to_vec());
        d.seek(2_500_000).unwrap();
        let first_video = loop {
            let p = d.read_packet().unwrap();
            if p.stream_index == 0 {
                break p;
            }
        };
        assert_eq!((first_video.pts, first_video.key), (Some(2000), true));
    }
}

#[test]
fn live_layout_and_cluster_rules() {
    let a = audio(CodecId::PcmS16le, 8000, 1, &[]);
    let tb = Rational::new(1, 8000);
    // 100 ms packets for 10 s, then a jump of 40 s (beyond the 16 bit relative range)
    let mut packets: Vec<Packet> = (0..100).map(|i| packet(0, i * 800, 800, tb, true, vec![i as u8; 1600])).collect();
    packets.push(packet(0, 50 * 8000, 800, tb, true, vec![0xee; 1600]));
    let count_clusters = |f: &[u8]| f.windows(4).filter(|w| *w == [0x1F, 0x43, 0xB6, 0x75]).count();

    let file = mux(std::slice::from_ref(&a), &Metadata::new(), &[], &packets, false, &Options::new());
    // audio only: a cluster per second, plus the one after the jump; SeekHead entries hold the id too
    let mut d = open_mem(file.clone());
    let got = read_all(&mut d);
    assert_eq!(got.len(), 101);
    assert_eq!(got[100].pts, Some(50_000));
    assert_eq!(got[37].pts, Some(3700));
    assert_eq!(d.duration(), Some(50_100_000));
    d.seek(49_000_000).unwrap();
    // (every audio packet is a place to start: the last one at or before the target)
    assert_eq!(d.read_packet().unwrap().pts, Some(9900));
    d.seek(50_050_000).unwrap();
    assert_eq!(d.read_packet().unwrap().pts, Some(50_000));

    let mut o = Options::new();
    o.set("cluster_time_limit", "250");
    let small = mux(std::slice::from_ref(&a), &Metadata::new(), &[], &packets, false, &o);
    assert!(count_clusters(&small) > count_clusters(&file) * 2);
    let mut o = Options::new();
    o.set("cluster_size_limit", "4000");
    let tiny = mux(std::slice::from_ref(&a), &Metadata::new(), &[], &packets, false, &o);
    assert!(count_clusters(&tiny) >= 50);
    assert_eq!(read_all(&mut open_mem(tiny)).len(), 101);

    // live: unknown sizes, no SeekHead / Cues / Duration, still the same packets
    let mut o = Options::new();
    o.set("live", "true");
    let live = mux(std::slice::from_ref(&a), &Metadata::new(), &[], &packets, false, &o);
    assert!(!live.windows(4).any(|w| w == [0x1C, 0x53, 0xBB, 0x6B]));
    assert!(!live.windows(4).any(|w| w == [0x11, 0x4D, 0x9B, 0x74]));
    let mut d = MatroskaDemuxer::open(
        Input::from_reader(Box::new(std::io::Cursor::new(live.clone())), "pipe"),
        &Options::new(),
    )
    .unwrap();
    assert_eq!(d.duration(), None);
    let got_live = read_all(&mut d);
    assert_eq!(got_live.len(), 101);
    for (x, y) in got_live.iter().zip(&got) {
        assert!(x.pts == y.pts && x.data == y.data);
    }
    // a seekable copy of the live stream seeks by cluster bisection
    let mut d = open_mem(live);
    d.seek(7_350_000).unwrap();
    let p = d.read_packet().unwrap().pts.unwrap();
    assert!((6400..=7300).contains(&p), "{p}");

    // a finer timestamp scale keeps sample accurate audio timestamps
    let mut o = Options::new();
    o.set("timestamp_scale", "125000");
    let fine = mux(&[a], &Metadata::new(), &[], &packets[..50], false, &o);
    let mut d = open_mem(fine);
    assert_eq!(d.streams()[0].time_base, Rational::new(1, 8000));
    let got = read_all(&mut d);
    assert!(got.iter().enumerate().all(|(i, p)| p.pts == Some(i as i64 * 800) && p.duration == 800));
}

#[test]
fn timestamps_without_pts_and_negative_start() {
    let v = video(CodecId::Vp8, &[]);
    let tb = Rational::new(1, 1000);
    // starts before zero: everything is shifted so the first packet lands on 0
    let mut packets: Vec<Packet> =
        (0..10).map(|i| packet(0, -100 + i * 40, 40, tb, i == 0, vec![i as u8; 10])).collect();
    // packets without timestamps continue after the previous one
    packets.push(Packet {
        stream_index: 0,
        data: vec![0xaa; 10],
        pts: None,
        dts: None,
        duration: 40,
        time_base: tb,
        key: false,
        pos: None,
        ..Default::default()
    });
    packets.push(Packet {
        stream_index: 0,
        data: vec![0xbb; 10],
        pts: None,
        dts: Some(380),
        duration: 40,
        time_base: tb,
        key: false,
        pos: None,
        ..Default::default()
    });
    let file = mux(&[v], &Metadata::new(), &[], &packets, false, &Options::new());
    let got = read_all(&mut open_mem(file));
    let pts: Vec<i64> = got.iter().map(|p| p.pts.unwrap()).collect();
    assert_eq!(pts, vec![0, 40, 80, 120, 160, 200, 240, 280, 320, 360, 400, 480]);
    // a packet for an undeclared stream is refused
    let mut m = MatroskaMuxer::new(Output::memory(), &Options::new(), false).unwrap();
    m.write_header(&[video(CodecId::Vp8, &[])], &Metadata::new()).unwrap();
    assert!(m.write_packet(&packet(3, 0, 1, tb, true, vec![1])).is_err());
}

#[test]
fn many_tracks_use_two_byte_track_numbers() {
    let streams: Vec<Stream> = (0..200)
        .map(|i| {
            let mut s = audio(CodecId::PcmU8, 8000, 1, &[]);
            s.index = i;
            s
        })
        .collect();
    let tb = Rational::new(1, 8000);
    let packets: Vec<Packet> =
        (0..400).map(|i| packet(i % 200, (i / 200) as i64 * 80, 80, tb, true, vec![(i % 200) as u8; 80])).collect();
    let file = mux(&streams, &Metadata::new(), &[], &packets, false, &Options::new());
    let mut d = open_mem(file);
    assert_eq!(d.streams().len(), 200);
    let got = read_all(&mut d);
    assert_eq!(got.len(), 400);
    for (g, p) in got.iter().zip(&packets) {
        assert_eq!((g.stream_index, g.pts), (p.stream_index, Some(p.pts.unwrap() / 8)));
        assert_eq!(g.data[0] as usize, p.stream_index);
    }
}

#[test]
fn unsupported_and_invalid_input() {
    // EBML limits
    for (eid, val) in [(id::EBML_MAX_ID_LENGTH, 5u64), (id::EBML_MAX_SIZE_LENGTH, 9), (id::EBML_READ_VERSION, 2)] {
        let mut f = Vec::new();
        ebml::put_master(&mut f, id::EBML, |h| {
            ebml::put_uint(h, eid, val);
            ebml::put_string(h, id::DOC_TYPE, "matroska");
        });
        assert!(MatroskaDemuxer::open(Input::from_memory(f, "m"), &Options::new()).is_err());
    }
    // no Segment / no Tracks
    assert!(MatroskaDemuxer::open(Input::from_memory(ebml_header("matroska"), "m"), &Options::new()).is_err());
    let mut f = ebml_header("webm");
    ebml::put_master(&mut f, id::SEGMENT, |s| {
        ebml::put_master(s, id::INFO, |i| ebml::put_uint(i, id::TIMESTAMP_SCALE, 1_000_000))
    });
    assert!(MatroskaDemuxer::open(Input::from_memory(f, "m"), &Options::new()).is_err());
    // muxer: codecs that have no Matroska mapping, WebM restrictions, missing headers
    let mut m = MatroskaMuxer::new(Output::memory(), &Options::new(), false).unwrap();
    assert!(m.write_header(&[subtitle(CodecId::MovText, &[])], &Metadata::new()).is_err());
    let mut m = MatroskaMuxer::new(Output::memory(), &Options::new(), false).unwrap();
    assert!(m.write_header(&[audio(CodecId::Flac, 48000, 2, &[1, 2, 3])], &Metadata::new()).is_err());
    let mut m = MatroskaMuxer::new(Output::memory(), &Options::new(), false).unwrap();
    assert!(m.write_header(&[audio(CodecId::Vorbis, 48000, 2, &[])], &Metadata::new()).is_err());
    for c in [CodecId::H264, CodecId::Aac, CodecId::Subrip, CodecId::Flac] {
        let st = match c.media_type() {
            MediaType::Video => video(c, &[1, 2, 3, 4, 5, 6, 7, 8]),
            MediaType::Audio => audio(c, 48000, 2, &(0..34).collect::<Vec<u8>>()),
            _ => subtitle(c, &[]),
        };
        let mut m = MatroskaMuxer::new(Output::memory(), &Options::new(), true).unwrap();
        assert!(m.write_header(&[st], &Metadata::new()).is_err(), "{c} must be refused by webm");
    }
}

#[test]
fn legacy_and_compat_codec_ids() {
    // BITMAPINFOHEADER / WAVEFORMATEX / legacy AAC ids written by old muxers
    let mut bih = Vec::new();
    bih.extend_from_slice(&44u32.to_le_bytes());
    bih.extend_from_slice(&640u32.to_le_bytes());
    bih.extend_from_slice(&480u32.to_le_bytes());
    bih.extend_from_slice(&1u16.to_le_bytes());
    bih.extend_from_slice(&24u16.to_le_bytes());
    bih.extend_from_slice(b"XVID");
    bih.extend_from_slice(&[0; 20]);
    bih.extend_from_slice(&[0, 0, 1, 0xb0]);
    let mut wfx = Vec::new();
    wfx.extend_from_slice(&0x55u16.to_le_bytes());
    wfx.extend_from_slice(&2u16.to_le_bytes());
    wfx.extend_from_slice(&44100u32.to_le_bytes());
    wfx.extend_from_slice(&16000u32.to_le_bytes());
    wfx.extend_from_slice(&1u16.to_le_bytes());
    wfx.extend_from_slice(&0u16.to_le_bytes());
    wfx.extend_from_slice(&0u16.to_le_bytes());
    let mut flac_private = b"fLaC".to_vec();
    flac_private.extend_from_slice(&[0x00, 0, 0, 34]);
    flac_private.extend((0..34).map(|i| i as u8));
    flac_private.extend_from_slice(&[0x84, 0, 0, 4, 1, 2, 3, 4]);

    let mut f = ebml_header("matroska");
    let mut seg = Vec::new();
    ebml::put_master(&mut seg, id::INFO, |i| {
        ebml::put_uint(i, id::TIMESTAMP_SCALE, 100_000); // 0.1 ms ticks
        ebml::put_float(i, id::DURATION, 12_345.0);
    });
    ebml::put_master(&mut seg, id::TRACKS, |t| {
        let entry =
            |t: &mut Vec<u8>, num: u64, ty: u64, codec: &str, private: &[u8], audio: Option<(f64, f64, u64, u64)>| {
                ebml::put_master(t, id::TRACK_ENTRY, |e| {
                    ebml::put_uint(e, id::TRACK_NUMBER, num);
                    ebml::put_uint(e, id::TRACK_UID, num);
                    ebml::put_uint(e, id::TRACK_TYPE, ty);
                    ebml::put_string(e, id::CODEC_ID, codec);
                    if !private.is_empty() {
                        ebml::put_binary(e, id::CODEC_PRIVATE, private);
                    }
                    if let Some((sf, osf, ch, bits)) = audio {
                        ebml::put_master(e, id::AUDIO, |a| {
                            ebml::put_float(a, id::SAMPLING_FREQUENCY, sf);
                            if osf > 0.0 {
                                ebml::put_float(a, id::OUTPUT_SAMPLING_FREQUENCY, osf);
                            }
                            ebml::put_uint(a, id::CHANNELS, ch);
                            if bits > 0 {
                                ebml::put_uint(a, id::BIT_DEPTH, bits);
                            }
                        });
                    }
                });
            };
        entry(t, 1, 1, "V_MS/VFW/FOURCC", &bih, None);
        entry(t, 2, 2, "A_MS/ACM", &wfx, Some((8000.0, 0.0, 1, 0)));
        entry(t, 3, 2, "A_AAC/MPEG4/LC/SBR", &[], Some((24000.0, 48000.0, 2, 0)));
        entry(t, 4, 2, "A_AAC/MPEG2/LC", &[], Some((44100.0, 0.0, 2, 0)));
        entry(t, 5, 2, "A_FLAC", &flac_private, Some((48000.0, 0.0, 2, 16)));
        entry(t, 6, 2, "A_PCM/FLOAT/IEEE", &[], Some((96000.0, 0.0, 2, 64)));
        entry(t, 7, 2, "A_REAL/COOK", &[1, 2, 3], Some((44100.0, 0.0, 2, 0)));
        entry(t, 8, 0x11, "S_TEXT/SSA", b"[Script Info]\n", None);
        entry(t, 9, 0x21, "D_SOMETHING", &[], None);
        entry(t, 10, 1, "V_PRORES", b"apcn", None);
    });
    ebml::put_master(&mut seg, id::CLUSTER, |c| {
        ebml::put_uint(c, id::TIMESTAMP, 10_000);
        c.extend(simple_block(1, 5, 0x80, &[0, 0, 1, 0xb6]));
        c.extend(simple_block(3, 0, 0x80, &[1, 2, 3]));
        c.extend(simple_block(10, 7, 0x80, &[9; 12]));
        c.extend(simple_block(7, 0, 0x80, &[4, 4]));
    });
    ebml::put_binary(&mut f, id::SEGMENT, &seg);
    let mut d = open_mem(f);
    let s = d.streams().to_vec();
    assert_eq!(s.len(), 10);
    assert_eq!(s[0].time_base, Rational::new(1, 10_000));
    assert_eq!(s[0].params.codec_id, CodecId::Mpeg4);
    assert_eq!((s[0].params.width, s[0].params.height), (640, 480));
    assert_eq!(s[0].params.extradata, [0, 0, 1, 0xb0]);
    assert_eq!(s[0].params.codec_tag, fffmpeg_core::fourcc(b"XVID"));
    assert_eq!(s[1].params.codec_id, CodecId::Mp3);
    assert_eq!((s[1].params.sample_rate, s[1].params.channels, s[1].params.bit_rate), (44100, 2, 128_000));
    assert_eq!(s[2].params.codec_id, CodecId::Aac);
    assert_eq!(s[2].params.extradata, [0x13, 0x10, 0x56, 0xe5, 0x98]);
    assert_eq!(s[2].params.sample_rate, 48000);
    assert_eq!(s[3].params.extradata, [0x12, 0x10]);
    assert_eq!(s[4].params.codec_id, CodecId::Flac);
    assert_eq!(s[4].params.extradata, (0..34).collect::<Vec<u8>>());
    assert_eq!(s[5].params.codec_id, CodecId::PcmF64le);
    assert_eq!(s[5].params.block_align, 16);
    assert_eq!((s[6].params.codec_id, s[6].params.media_type), (CodecId::Unknown, MediaType::Audio));
    assert_eq!(s[7].params.codec_id, CodecId::Ass);
    assert_eq!((s[8].params.codec_id, s[8].params.media_type), (CodecId::Unknown, MediaType::Data));
    assert_eq!(s[9].params.codec_id, CodecId::ProRes);
    assert_eq!(s[9].params.codec_tag, fffmpeg_core::fourcc(b"apcn"));
    assert_eq!(d.duration(), Some(1_234_500));
    let p = read_all(&mut d);
    assert_eq!(p.len(), 4);
    // VfW mode: the block timestamp is a decode timestamp
    assert_eq!((p[0].pts, p[0].dts), (None, Some(10_005)));
    // AAC-LC + SBR at 24 kHz core rate: 1024 samples = 42.67 ms = 427 ticks
    assert_eq!((p[1].pts, p[1].duration), (Some(10_000), 427));
    // ProRes frames get their atom header back
    assert_eq!(&p[2].data[..8], &[0, 0, 0, 20, b'i', b'c', b'p', b'f']);
    assert_eq!(p[2].data.len(), 20);
    assert_eq!(p[3].stream_index, 6);
}

/// Damaged files must never panic or hang: truncations and random byte corruption of
/// two structurally different files, through seekable and non-seekable readers.
#[test]
fn damaged_input_never_panics() {
    let hand = handcrafted().file;
    let v = video(CodecId::Vp8, &[]);
    let mut a = audio(CodecId::PcmS16le, 8000, 1, &[]);
    a.index = 1;
    let mut packets = Vec::new();
    for i in 0..60i64 {
        packets.push(packet(0, i * 40, 40, Rational::MILLIS, i % 15 == 0, vec![i as u8; 30 + (i as usize % 7) * 11]));
        packets.push(packet(1, i * 320, 320, Rational::new(1, 8000), true, vec![(i * 3) as u8; 640]));
    }
    let mut meta = Metadata::new();
    meta.set("title", "t");
    let muxed = mux(
        &[v, a],
        &meta,
        &[Chapter { start_us: 0, end_us: 1000, title: "c".into() }],
        &packets,
        false,
        &Options::new(),
    );

    let exercise = |data: Vec<u8>, seekable: bool| {
        let input = if seekable {
            Input::from_memory(data, "mem")
        } else {
            Input::from_reader(Box::new(std::io::Cursor::new(data)), "pipe")
        };
        let Ok(mut d) = MatroskaDemuxer::open(input, &Options::new()) else { return };
        let mut n = 0;
        while d.read_packet().is_ok() {
            n += 1;
            assert!(n < 100_000, "demuxer does not terminate");
        }
        if seekable {
            for ts in [0, 700_000, 1_900_000, i64::MAX / 2000, -5] {
                if d.seek(ts).is_ok() {
                    for _ in 0..5 {
                        if d.read_packet().is_err() {
                            break;
                        }
                    }
                }
            }
        }
        let _ = (d.duration(), d.chapters().len(), d.metadata().len());
    };
    let mut rng = 0x2545_F491_4F6C_DD1Du64;
    let mut next = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    for base in [&hand, &muxed] {
        // every truncation point in the header area, then coarser steps
        let mut cut = 0;
        while cut < base.len() {
            exercise(base[..cut].to_vec(), true);
            exercise(base[..cut].to_vec(), false);
            cut += if cut < 700 { 1 } else { 97 };
        }
        for round in 0..1500 {
            let mut data = base.clone();
            let flips = 1 + (next() % 4) as usize;
            for _ in 0..flips {
                // concentrate half of the damage on the headers
                let range = if round % 2 == 0 { data.len().min(900) } else { data.len() };
                let pos = (next() % range as u64) as usize;
                data[pos] = match next() % 4 {
                    0 => 0xff,
                    1 => 0x00,
                    2 => data[pos] ^ (1 << (next() % 8)),
                    _ => next() as u8,
                };
            }
            exercise(data, round % 3 != 0);
        }
    }
}

/// Attached files: a font is an attachment stream (the file is its extradata), a picture
/// a video stream with one packet; both survive mux → demux.
#[test]
fn attachments_round_trip() {
    let v = video(CodecId::Vp8, &[]);
    let mut font = Stream::new(1, CodecParameters::new(CodecId::Ttf), Rational::new(1, 90_000));
    font.params.media_type = MediaType::Attachment;
    font.params.extradata = b"\x00\x01\x00\x00not really a font".to_vec();
    font.metadata.set("filename", "Some Font.ttf");
    let mut other = Stream::new(2, CodecParameters::new(CodecId::Unknown), Rational::new(1, 90_000));
    other.params.media_type = MediaType::Attachment;
    other.params.extradata = vec![7; 300];
    other.metadata.set("filename", "notes.xyz");
    other.metadata.set("mimetype", "application/x-notes");
    other.metadata.set("title", "Liner notes");
    let tb = Rational::new(1, 1000);
    let packets: Vec<Packet> = (0..5).map(|i| packet(0, i * 40, 40, tb, i == 0, vec![i as u8 + 1; 50])).collect();
    let bytes = mux(&[v.clone(), font.clone(), other.clone()], &Metadata::new(), &[], &packets, false, &Options::new());

    let mut d = open_mem(bytes);
    let st = d.streams().to_vec();
    assert_eq!(st.len(), 3);
    assert_eq!(st[0].params.codec_id, CodecId::Vp8);
    assert_eq!((st[1].params.codec_id, st[1].params.media_type), (CodecId::Ttf, MediaType::Attachment));
    assert_eq!(st[1].params.extradata, font.params.extradata);
    assert_eq!(st[1].metadata.get("filename"), Some("Some Font.ttf"));
    assert_eq!(st[1].metadata.get("mimetype"), Some("application/x-truetype-font"));
    assert_eq!((st[2].params.codec_id, st[2].params.media_type), (CodecId::Unknown, MediaType::Attachment));
    assert_eq!(st[2].params.extradata, other.params.extradata);
    assert_eq!(st[2].metadata.get("mimetype"), Some("application/x-notes"));
    assert_eq!(st[2].metadata.get("title"), Some("Liner notes"));
    // only the video track has packets
    let got = read_all(&mut d);
    assert_eq!(got.len(), 5);
    assert!(got.iter().all(|p| p.stream_index == 0));

    // an attachment needs a name, and a type that is given or implied
    let mut m = MatroskaMuxer::new(Output::memory(), &Options::new(), false).unwrap();
    let mut nameless = font.clone();
    nameless.metadata = Metadata::new();
    assert!(m.write_header(&[v.clone(), nameless], &Metadata::new()).is_err());
    let mut m = MatroskaMuxer::new(Output::memory(), &Options::new(), false).unwrap();
    let mut untyped = other.clone();
    untyped.metadata.remove("mimetype");
    assert!(m.write_header(&[v.clone(), untyped], &Metadata::new()).is_err());
    // and WebM has none
    let mut m = MatroskaMuxer::new(Output::memory(), &Options::new(), true).unwrap();
    assert!(m.write_header(&[v, font], &Metadata::new()).is_err());
}

/// A picture attachment is exposed like a cover: a video stream marked `attached_pic`
/// whose single packet is the file.
#[test]
fn attached_picture_is_a_stream() {
    let mut png = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR".to_vec();
    png.extend_from_slice(&[0, 0, 0, 32, 0, 0, 0, 16, 8, 2, 0, 0, 0]);
    png.extend_from_slice(&[0; 12]);
    let mut seg = Vec::new();
    ebml::put_master(&mut seg, id::INFO, |b| ebml::put_uint(b, id::TIMESTAMP_SCALE, 1_000_000));
    ebml::put_master(&mut seg, id::TRACKS, |b| {
        ebml::put_master(b, id::TRACK_ENTRY, |t| {
            ebml::put_uint(t, id::TRACK_NUMBER, 1);
            ebml::put_uint(t, id::TRACK_UID, 77);
            ebml::put_uint(t, id::TRACK_TYPE, 2);
            ebml::put_string(t, id::CODEC_ID, "A_PCM/INT/LIT");
            ebml::put_master(t, id::AUDIO, |a| {
                ebml::put_float(a, id::SAMPLING_FREQUENCY, 8000.0);
                ebml::put_uint(a, id::CHANNELS, 1);
                ebml::put_uint(a, id::BIT_DEPTH, 16);
            });
        });
    });
    ebml::put_master(&mut seg, id::ATTACHMENTS, |b| {
        ebml::put_master(b, id::ATTACHED_FILE, |f| {
            ebml::put_string(f, id::FILE_NAME, "cover.png");
            ebml::put_string(f, id::FILE_MIME_TYPE, "image/png");
            ebml::put_binary(f, id::FILE_DATA, &png);
            ebml::put_uint(f, id::FILE_UID, 5);
        });
        // without a name: ignored
        ebml::put_master(b, id::ATTACHED_FILE, |f| {
            ebml::put_string(f, id::FILE_MIME_TYPE, "image/png");
            ebml::put_binary(f, id::FILE_DATA, &png);
        });
    });
    ebml::put_master(&mut seg, id::CLUSTER, |c| {
        ebml::put_uint(c, id::TIMESTAMP, 0);
        c.extend_from_slice(&simple_block(1, 0, 0x80, &[1, 2, 3, 4]));
    });
    let mut file = ebml_header("matroska");
    ebml::put_binary(&mut file, id::SEGMENT, &seg);
    let mut d = open_mem(file);
    let st = d.streams().to_vec();
    assert_eq!(st.len(), 2);
    assert_eq!((st[1].params.codec_id, st[1].params.media_type), (CodecId::Png, MediaType::Video));
    assert!(st[1].disposition.attached_pic);
    assert_eq!((st[1].params.width, st[1].params.height), (32, 16));
    assert_eq!(st[1].metadata.get("filename"), Some("cover.png"));
    let got = read_all(&mut d);
    let pic: Vec<&Packet> = got.iter().filter(|p| p.stream_index == 1).collect();
    assert_eq!(pic.len(), 1);
    assert_eq!(pic[0].data, png);
    assert!(pic[0].key);
    assert_eq!(got.iter().filter(|p| p.stream_index == 0).count(), 1);
}

/// Streams start at their first packet; one without packets in sight starts with the file.
/// Timestamps are rounded to ticks one by one (not after adding the codec delay).
#[test]
fn start_times_and_tick_rounding() {
    let v = video(CodecId::Vp8, &[]);
    let a = audio(CodecId::Vorbis, 44_100, 2, &[2, 1, 1, 0, 1, 2]);
    let s = subtitle(CodecId::Subrip, &[]);
    let ms = Rational::new(1, 1000);
    let atb = Rational::new(1, 44_100);
    let mut packets = Vec::new();
    for i in 0..6i64 {
        packets.push(packet(0, 80 + i * 40, 40, ms, i == 0, vec![1; 20]));
        // 3087/44100 s = 70 ms; 3087 + 1024 i samples
        packets.push(packet(1, 3087 + i * 1024, 1024, atb, true, vec![2; 20]));
    }
    let bytes = mux(&[v, a, s], &Metadata::new(), &[], &packets, false, &Options::new());
    let mut d = open_mem(bytes);
    let st = d.streams().to_vec();
    assert_eq!(st[0].start_time, Some(80));
    assert_eq!(st[1].start_time, Some(70));
    assert_eq!(st[2].start_time, Some(70), "a silent stream starts with the file");
    let got = read_all(&mut d);
    assert_eq!(got.len(), 12, "the packets read ahead are all delivered");
    let audio_pts: Vec<i64> = got.iter().filter(|p| p.stream_index == 1).filter_map(|p| p.pts).collect();
    let expect: Vec<i64> = (0..6i64).map(|i| ((3087 + i * 1024) * 1000 + 22_050) / 44_100).collect();
    assert_eq!(audio_pts, expect);
}

/// What an HDR10 and Dolby Vision (profile 8.1) stream says of itself.
fn hdr() -> Hdr {
    Hdr {
        mastering: Some(Mastering {
            primaries: [(13250, 34500), (7500, 3000), (34000, 16000)],
            white: (15635, 16450),
            max: 10_000_000,
            min: 1,
        }),
        light: Some((1000, 400)),
        dovi: Some([1, 0, 0x10, 0x15, 0x10]),
    }
}

#[test]
fn hdr_elements() {
    for (webm, want) in [(false, hdr()), (true, Hdr { dovi: None, ..hdr() })] {
        let mut p = CodecParameters::video(CodecId::Vp9, 320, 240, PixelFormat::Yuv420p);
        p.hdr = hdr();
        let mut m = MatroskaMuxer::new(Output::memory(), &Options::new(), webm).unwrap();
        m.write_header(&[Stream::new(0, p, Rational::new(1, 25))], &Metadata::default()).unwrap();
        let (pts, time_base) = (Some(0), Rational::new(1, 25));
        m.write_packet(&Packet { data: vec![1, 2, 3], pts, dts: pts, time_base, key: true, ..Default::default() })
            .unwrap();
        m.write_trailer().unwrap();
        let d = open_mem(m.into_output().into_memory().unwrap());
        assert_eq!(d.streams()[0].params.hdr, want, "webm {webm}");
    }
}
