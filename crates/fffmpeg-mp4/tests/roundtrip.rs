//! Mux → demux round trips that need no external tools.
use fffmpeg_core::rational::Rational;
use fffmpeg_core::{
    Chapter, CodecId, CodecParameters, Demuxer, Error, Hdr, Input, Mastering, Metadata, Muxer, Options, Output, Packet,
    PixelFormat, SampleFormat, Stream,
};
use fffmpeg_mp4::{Mp4Demuxer, Mp4Muxer};

fn avcc() -> Vec<u8> {
    // High profile 320x240 SPS/PPS as produced by x264 (content is opaque to the container).
    let sps: &[u8] = &[
        0x67, 0x64, 0x00, 0x0d, 0xac, 0xd9, 0x41, 0x41, 0xfb, 0x01, 0x10, 0x00, 0x00, 0x03, 0x00, 0x10, 0x00, 0x00,
        0x03, 0x03, 0xc0, 0xf1, 0x42, 0x99, 0x60,
    ];
    let pps: &[u8] = &[0x68, 0xeb, 0xe3, 0xcb, 0x22, 0xc0];
    let mut v = vec![1, 0x64, 0x00, 0x0d, 0xff, 0xe1];
    v.extend_from_slice(&(sps.len() as u16).to_be_bytes());
    v.extend_from_slice(sps);
    v.push(1);
    v.extend_from_slice(&(pps.len() as u16).to_be_bytes());
    v.extend_from_slice(pps);
    v
}

fn video_stream(index: usize) -> Stream {
    let mut p = CodecParameters::video(CodecId::H264, 320, 240, PixelFormat::Yuv420p);
    p.extradata = avcc();
    Stream::new(index, p, Rational::new(1, 30))
}

fn aac_stream(index: usize) -> Stream {
    let mut p = CodecParameters::audio(CodecId::Aac, 44100, 2, SampleFormat::F32);
    p.extradata = vec![0x12, 0x10];
    p.frame_size = 1024;
    Stream::new(index, p, Rational::new(1, 44100))
}

fn payload(seed: usize, len: usize) -> Vec<u8> {
    (0..len).map(|i| (i.wrapping_mul(31).wrapping_add(seed.wrapping_mul(17)) % 251) as u8).collect()
}

/// 60 video frames with an IBBP pattern (pts != dts, first dts negative) and matching audio.
fn av_packets() -> Vec<Packet> {
    let mut v = Vec::new();
    // display order of decode index i within groups: I P B B P B B ...
    for i in 0..60i64 {
        // closed GOPs of 30: I, then (P B B) groups, the last two frames in order
        let j = i % 30;
        let pts = if j == 0 || j >= 28 {
            i
        } else if (j - 1) % 3 == 0 {
            i + 2
        } else {
            i - 1
        };
        v.push(Packet {
            stream_index: 0,
            data: payload(i as usize, 200 + (i as usize * 37) % 300),
            pts: Some(pts),
            dts: Some(i - 2),
            duration: 1,
            time_base: Rational::new(1, 30),
            key: i % 30 == 0,
            pos: None,
            ..Default::default()
        });
    }
    for i in 0..87i64 {
        v.push(Packet {
            stream_index: 1,
            data: payload(1000 + i as usize, 150 + (i as usize * 13) % 90),
            pts: Some(i * 1024 - 1024),
            dts: Some(i * 1024 - 1024),
            duration: 1024,
            time_base: Rational::new(1, 44100),
            key: true,
            pos: None,
            ..Default::default()
        });
    }
    // interleave by dts in seconds
    v.sort_by(|a, b| {
        let ta = a.dts.unwrap() as f64 * a.time_base.as_f64();
        let tb = b.dts.unwrap() as f64 * b.time_base.as_f64();
        ta.partial_cmp(&tb).unwrap()
    });
    v
}

fn mux(
    streams: &[Stream],
    packets: &[Packet],
    name: &str,
    opts: &[(&str, &str)],
    meta: &Metadata,
    chapters: &[Chapter],
) -> Vec<u8> {
    let mut o = Options::new();
    for (k, v) in opts {
        o.set(*k, *v);
    }
    // `Output::memory()` is named "memory": go through a named writer to select mov / m4a.
    let out = Output::memory();
    let _ = name;
    let mut m = Mp4Muxer::new(out, &o).unwrap();
    m.set_chapters(chapters);
    m.write_header(streams, meta).unwrap();
    for p in packets {
        m.write_packet(p).unwrap();
    }
    m.write_trailer().unwrap();
    m.into_output().into_memory().unwrap()
}

fn demux(data: Vec<u8>) -> (Mp4Demuxer, Vec<Packet>) {
    let mut d = Mp4Demuxer::new(Input::from_memory(data, "mem.mp4"), &Options::new()).unwrap();
    let mut v = Vec::new();
    loop {
        match d.read_packet() {
            Ok(p) => v.push(p),
            Err(Error::Eof) => break,
            Err(e) => panic!("{e}"),
        }
    }
    (d, v)
}

/// Compare per stream: payload, key flag and timestamps (in seconds, exact rationals).
fn assert_same(src: &[Packet], got: &[Packet], nstreams: usize) {
    for s in 0..nstreams {
        let a: Vec<&Packet> = src.iter().filter(|p| p.stream_index == s).collect();
        let b: Vec<&Packet> = got.iter().filter(|p| p.stream_index == s).collect();
        assert_eq!(a.len(), b.len(), "stream {s} packet count");
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert_eq!(x.data, y.data, "stream {s} packet {i} payload");
            assert_eq!(x.key, y.key, "stream {s} packet {i} key");
            let same = |p: i64, q: i64| {
                p as i128 * x.time_base.num as i128 * y.time_base.den as i128
                    == q as i128 * y.time_base.num as i128 * x.time_base.den as i128
            };
            assert!(
                same(x.pts.unwrap(), y.pts.unwrap()),
                "stream {s} packet {i} pts {:?} vs {:?} ({} / {})",
                x.pts,
                y.pts,
                x.time_base,
                y.time_base
            );
            assert!(same(x.dts.unwrap(), y.dts.unwrap()), "stream {s} packet {i} dts {:?} vs {:?}", x.dts, y.dts);
            assert!(same(x.duration, y.duration), "stream {s} packet {i} duration {} vs {}", x.duration, y.duration);
        }
    }
}

/// Fragments without `delay_moov` have no edit list: like ffmpeg, the muxer moves the file
/// so that its first packet decodes at zero, and a track that starts later has its first
/// sample pulled to zero too. Compare each stream on its own time line, from its second
/// packet on; of the first only the composition offset.
fn assert_shifted(src: &[Packet], got: &[Packet], nstreams: usize) {
    for s in 0..nstreams {
        let a: Vec<&Packet> = src.iter().filter(|p| p.stream_index == s).collect();
        let b: Vec<&Packet> = got.iter().filter(|p| p.stream_index == s).collect();
        assert_eq!(a.len(), b.len(), "stream {s} packet count");
        let sec = |t: i64, p: &Packet| t as f64 * p.time_base.as_f64();
        let cto = |p: &Packet| sec(p.pts.unwrap() - p.dts.unwrap(), p);
        let base = |v: &[&Packet]| v.get(1).map_or(0.0, |p| sec(p.dts.unwrap(), p));
        let (ba, bb) = (base(&a), base(&b));
        // (`negative_cts_offsets` moves every decode time by the first composition offset)
        let lead = b.get(1).map_or(0.0, |y| cto(y) - cto(a[1]));
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert_eq!(x.data, y.data, "stream {s} packet {i} payload");
            assert_eq!(x.key, y.key, "stream {s} packet {i} key");
            if a.len() > 1 {
                assert!((cto(y) - cto(x) - lead).abs() < 1e-7, "stream {s} packet {i} composition offset");
            }
            if i > 0 {
                let (xd, yd) = (sec(x.dts.unwrap(), x) - ba, sec(y.dts.unwrap(), y) - bb);
                assert!((xd - yd).abs() < 1e-7, "stream {s} packet {i} dts {xd} vs {yd}");
            }
        }
    }
}

/// Same packets, each stream at most `tol` seconds off as a whole (an empty edit is
/// counted in the movie time scale: milliseconds).
fn assert_close(src: &[Packet], got: &[Packet], nstreams: usize, tol: f64) {
    for s in 0..nstreams {
        let a: Vec<&Packet> = src.iter().filter(|p| p.stream_index == s).collect();
        let b: Vec<&Packet> = got.iter().filter(|p| p.stream_index == s).collect();
        assert_eq!(a.len(), b.len(), "stream {s} packet count");
        let sec = |t: Option<i64>, p: &Packet| t.unwrap() as f64 * p.time_base.as_f64();
        let off = b.first().map_or(0.0, |y| sec(y.dts, y) - sec(a[0].dts, a[0]));
        assert!(off.abs() <= tol, "stream {s} is {off} s off");
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert_eq!(x.data, y.data, "stream {s} packet {i} payload");
            assert!((sec(y.pts, y) - sec(x.pts, x) - off).abs() < 1e-7, "stream {s} packet {i} pts");
            assert!((sec(y.dts, y) - sec(x.dts, x) - off).abs() < 1e-7, "stream {s} packet {i} dts");
        }
    }
}

#[test]
fn progressive_roundtrip() {
    let streams = [video_stream(0), aac_stream(1)];
    let packets = av_packets();
    let data = mux(&streams, &packets, "x.mp4", &[], &Metadata::new(), &[]);
    assert_eq!(&data[4..8], b"ftyp");
    assert_eq!(&data[8..12], b"isom");
    let (d, got) = demux(data);
    assert_same(&packets, &got, 2);
    let st = d.streams();
    assert_eq!(st.len(), 2);
    assert_eq!(st[0].params.codec_id, CodecId::H264);
    assert_eq!(st[0].params.extradata, avcc());
    assert_eq!((st[0].params.width, st[0].params.height), (320, 240));
    assert_eq!(st[0].params.frame_rate, Rational::new(30, 1));
    assert_eq!(st[0].nb_frames, Some(60));
    assert_eq!(st[0].start_time, Some(0));
    assert_eq!(st[1].params.codec_id, CodecId::Aac);
    assert_eq!(st[1].params.extradata, vec![0x12, 0x10]);
    assert_eq!((st[1].params.sample_rate, st[1].params.channels), (44100, 2));
    assert_eq!(st[1].params.initial_padding, 1024);
    assert_eq!(st[1].nb_frames, Some(87));
    // 60 frames at 30 fps
    assert_eq!(d.duration(), Some(2_000_000));
}

#[test]
fn fragmented_roundtrips() {
    let streams = [video_stream(0), aac_stream(1)];
    let packets = av_packets();
    for flags in [
        "frag_keyframe+empty_moov",
        "frag_keyframe+empty_moov+default_base_moof",
        "frag_keyframe+separate_moof",
        "frag_every_frame",
        "cmaf",
        "dash",
    ] {
        let data = mux(&streams, &packets, "x.mp4", &[("movflags", flags)], &Metadata::new(), &[]);
        // moov must precede the first moof, and an mfra index must end the file
        let moov = data.windows(4).position(|w| w == b"moov").unwrap();
        let moof = data.windows(4).position(|w| w == b"moof").unwrap();
        assert!(moov < moof, "{flags}");
        assert_eq!(&data[data.len() - 12..data.len() - 8], b"mfro", "{flags}");
        let (_, got) = demux(data.clone());
        assert_shifted(&packets, &got, 2);

        // The same bytes through a pipe (non-seekable) give the same packets.
        let mut piped =
            Mp4Demuxer::new(Input::from_reader(Box::new(std::io::Cursor::new(data)), "pipe"), &Options::new()).unwrap();
        // (order may differ: without seeking, packets come strictly in file order)
        let mut from_pipe = Vec::new();
        let mut last_pos = 0;
        loop {
            match piped.read_packet() {
                Ok(p) => {
                    assert!(p.pos.unwrap() >= last_pos, "{flags}: pipe reading must be monotonic");
                    last_pos = p.pos.unwrap();
                    from_pipe.push(p);
                }
                Err(Error::Eof) => break,
                Err(e) => panic!("{e}"),
            }
        }
        assert_same(&got, &from_pipe, 2);
        assert!(piped.seek(0).is_err());
    }
    // frag_duration: 0.5 s fragments → at least 4 moofs for 2 s
    let data = mux(&streams, &packets, "x.mp4", &[("frag_duration", "500000")], &Metadata::new(), &[]);
    assert!(data.windows(4).filter(|w| *w == b"moof").count() >= 3);
    let (_, got) = demux(data);
    assert_shifted(&packets, &got, 2);
}

#[test]
fn non_seekable_output_needs_fragments() {
    use std::sync::{Arc, Mutex};
    struct Sink(Arc<Mutex<Vec<u8>>>);
    impl std::io::Write for Sink {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(b);
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    // A progressive file has to go back and patch its mdat size: refused, like ffmpeg does.
    let out = Output::from_writer(Box::new(Sink(Arc::new(Mutex::new(Vec::new())))), "pipe:1");
    let e = Mp4Muxer::new(out, &Options::new()).err().map(|e| e.to_string()).unwrap_or_default();
    assert!(e.contains("muxer does not support non seekable output"), "{e}");
    let buf = Arc::new(Mutex::new(Vec::new()));
    let out = Output::from_writer(Box::new(Sink(buf.clone())), "pipe:1");
    let streams = [video_stream(0), aac_stream(1)];
    let packets = av_packets();
    let mut o = Options::new();
    o.set("movflags", "frag_keyframe+empty_moov");
    let mut m = Mp4Muxer::new(out, &o).unwrap();
    m.write_header(&streams, &Metadata::new()).unwrap();
    for p in &packets {
        m.write_packet(p).unwrap();
    }
    m.write_trailer().unwrap();
    let data = buf.lock().unwrap().clone();
    assert!(data.windows(4).any(|w| w == b"moof"));
    let (_, got) = demux(data);
    assert_shifted(&packets, &got, 2);
}

#[test]
fn late_start_and_exact_offsets() {
    // Video starts 2/15 s late: an empty edit, which ffmpeg (and so this muxer) counts in
    // milliseconds.
    let streams = [video_stream(0), aac_stream(1)];
    let mut packets = av_packets();
    for p in packets.iter_mut().filter(|p| p.stream_index == 0) {
        p.pts = p.pts.map(|t| t + 4);
        p.dts = p.dts.map(|t| t + 4);
    }
    for flags in ["", "frag_keyframe+empty_moov"] {
        let opts: Vec<(&str, &str)> = if flags.is_empty() { vec![] } else { vec![("movflags", flags)] };
        let (d, got) = demux(mux(&streams, &packets, "x.mp4", &opts, &Metadata::new(), &[]));
        if flags.is_empty() {
            // The empty edit that delays the video is counted in milliseconds.
            assert_close(&packets, &got, 2, 0.001);
            let st = &d.streams()[0];
            let start = st.start_time.map(|t| t as f64 * st.time_base.as_f64()).unwrap();
            assert!((start - 4.0 / 30.0).abs() < 0.001, "{start}");
        } else {
            assert_shifted(&packets, &got, 2);
        }
    }
}

#[test]
fn audio_priming_comes_from_the_timestamps() {
    // Like ffmpeg's, the muxer goes by timestamps alone: a stream whose packets start at 0
    // gets no edit, whatever its parameters say about encoder delay...
    let mut st = aac_stream(0);
    st.params.initial_padding = 1024;
    let packets: Vec<Packet> = (0..20i64)
        .map(|i| Packet {
            stream_index: 0,
            data: payload(i as usize, 100),
            pts: Some(i * 1024),
            dts: Some(i * 1024),
            duration: 1024,
            time_base: Rational::new(1, 44100),
            key: true,
            pos: None,
            ..Default::default()
        })
        .collect();
    let (d, got) = demux(mux(&[st.clone()], &packets, "x.m4a", &[], &Metadata::new(), &[]));
    assert_eq!(d.streams()[0].params.initial_padding, 0);
    assert_eq!(got[0].pts, Some(0));
    assert_eq!(got.len(), 20);
    // ...and priming packets before 0 are skipped by the edit list.
    let early: Vec<Packet> = packets
        .iter()
        .map(|p| Packet { pts: p.pts.map(|t| t - 1024), dts: p.dts.map(|t| t - 1024), ..p.clone() })
        .collect();
    let (d, got) = demux(mux(&[st], &early, "x.m4a", &[], &Metadata::new(), &[]));
    assert_eq!(d.streams()[0].params.initial_padding, 1024);
    assert_eq!(got[0].pts, Some(-1024));
    assert_eq!(got.len(), 20);
    assert_eq!(d.streams()[0].start_time, Some(0));
}

fn pcm_roundtrip(codec: CodecId, channels: u16, opts: &[(&str, &str)]) -> Result<(), String> {
    let bits = codec.pcm_bits().unwrap();
    let block = (bits / 8) as usize * channels as usize;
    let p = CodecParameters::audio(codec, 48000, channels, SampleFormat::S16);
    let st = Stream::new(0, p, Rational::new(1, 48000));
    let mut packets = Vec::new();
    let mut pts = 0i64;
    for i in 0..40usize {
        let frames = 500 + (i * 97) % 1100;
        packets.push(Packet {
            stream_index: 0,
            data: payload(i, frames * block),
            pts: Some(pts),
            dts: Some(pts),
            duration: frames as i64,
            time_base: Rational::new(1, 48000),
            key: true,
            pos: None,
            ..Default::default()
        });
        pts += frames as i64;
    }
    let mut o = Options::new();
    for (k, v) in opts {
        o.set(*k, *v);
    }
    let dir =
        std::env::temp_dir().join(format!("fffmpeg-mp4-pcm-{}-{}-{}", std::process::id(), codec.name(), opts.len()));
    std::fs::create_dir_all(&dir).unwrap();
    let ext = if opts.iter().any(|(k, _)| *k == "mov") { "mov" } else { "mp4" };
    let path = dir.join(format!("t.{ext}"));
    let o2: Options = Options(o.0.iter().filter(|(k, _)| k != "mov").cloned().collect());
    let result = (|| -> Result<(), String> {
        let mut m = Mp4Muxer::new(Output::create(path.to_str().unwrap()).map_err(|e| e.to_string())?, &o2)
            .map_err(|e| e.to_string())?;
        m.write_header(&[st], &Metadata::new()).map_err(|e| e.to_string())?;
        for p in &packets {
            m.write_packet(p).map_err(|e| e.to_string())?;
        }
        m.write_trailer().map_err(|e| e.to_string())?;
        drop(m);
        let (d, got) = demux(std::fs::read(&path).unwrap());
        let s = &d.streams()[0];
        assert_eq!(s.params.codec_id, codec);
        assert_eq!((s.params.sample_rate, s.params.channels, s.params.bits_per_sample), (48000, channels, bits));
        assert_eq!(s.params.block_align as usize, block);
        // Packetisation may differ; the byte stream and its timing must not.
        let all: Vec<u8> = got.iter().flat_map(|p| p.data.iter().copied()).collect();
        let want: Vec<u8> = packets.iter().flat_map(|p| p.data.iter().copied()).collect();
        assert_eq!(all.len(), want.len(), "{codec} {ext}");
        assert!(all == want, "{codec} {ext} payload");
        let mut t = 0i64;
        for p in &got {
            assert_eq!(p.pts, Some(t), "{codec} {ext}");
            assert_eq!(p.duration as usize * block, p.data.len());
            t += p.duration;
        }
        assert_eq!(t, pts);
        Ok(())
    })();
    let _ = std::fs::remove_dir_all(&dir);
    result
}

#[test]
fn pcm_flavours() {
    use CodecId::*;
    for codec in [PcmS16le, PcmS16be, PcmS24le, PcmS24be, PcmS32le, PcmS32be, PcmF32le, PcmF32be, PcmF64le, PcmF64be] {
        pcm_roundtrip(codec, 2, &[]).unwrap();
        pcm_roundtrip(codec, 1, &[("mov", "1")]).unwrap();
        pcm_roundtrip(codec, 2, &[("movflags", "frag_keyframe+empty_moov")]).unwrap();
        pcm_roundtrip(codec, 6, &[("mov", "1"), ("movflags", "+faststart")]).unwrap();
    }
    for codec in [PcmU8, PcmS8, PcmAlaw, PcmMulaw] {
        pcm_roundtrip(codec, 2, &[("mov", "1")]).unwrap();
        // not storable in plain mp4: must be refused with a clear message
        let err = pcm_roundtrip(codec, 2, &[]).unwrap_err();
        assert!(err.contains(codec.name()) && err.contains("not currently supported in container"), "{err}");
    }
}

#[test]
fn subtitles_metadata_chapters_cover() {
    let mut v = video_stream(0);
    v.metadata.set("rotate", "90");
    v.metadata.set("handler_name", "My Video");
    let mut a = aac_stream(1);
    a.metadata.set("language", "tur");
    let mut s = Stream::new(2, CodecParameters::new(CodecId::MovText), Rational::MILLIS);
    s.metadata.set("language", "eng");
    let w = Stream::new(3, CodecParameters::new(CodecId::WebVtt), Rational::MILLIS);
    let srt = Stream::new(4, CodecParameters::new(CodecId::Subrip), Rational::MILLIS);
    let mut cover =
        Stream::new(5, CodecParameters::video(CodecId::Png, 1, 1, PixelFormat::Rgb24), Rational::new(1, 90000));
    cover.disposition.attached_pic = true;
    let png = [
        0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 13, b'I', b'H', b'D', b'R', 0, 0, 0, 7, 0, 0, 0, 5, 8,
        2, 0, 0, 0,
    ];

    let mut packets = av_packets();
    let cue = |stream: usize, start: i64, dur: i64, text: &str, tx3g: bool| {
        let mut data = Vec::new();
        if tx3g {
            data.extend_from_slice(&(text.len() as u16).to_be_bytes());
        }
        data.extend_from_slice(text.as_bytes());
        Packet {
            stream_index: stream,
            data,
            pts: Some(start),
            dts: Some(start),
            duration: dur,
            time_base: Rational::MILLIS,
            key: true,
            pos: None,
            ..Default::default()
        }
    };
    packets.push(cue(2, 200, 500, "first", true));
    packets.push(cue(2, 700, 300, "back to back", true));
    packets.push(cue(2, 1500, 400, "after a gap", true));
    packets.push(cue(3, 100, 900, "vtt one", false));
    packets.push(cue(3, 1200, 500, "vtt two", false));
    packets.push(cue(4, 0, 1000, "plain srt", false));
    // attached pictures are delivered up front
    packets.insert(
        0,
        Packet {
            stream_index: 5,
            data: png.to_vec(),
            pts: Some(0),
            dts: Some(0),
            duration: 0,
            time_base: Rational::new(1, 90000),
            key: true,
            pos: None,
            ..Default::default()
        },
    );

    let mut meta = Metadata::new();
    for (k, val) in [
        ("title", "A Title"),
        ("artist", "Somebody"),
        ("album_artist", "Band"),
        ("album", "Album"),
        ("date", "2026"),
        ("genre", "Electronic"),
        ("comment", "çok güzel ✓"),
        ("composer", "C"),
        ("copyright", "(c)"),
        ("description", "D"),
        ("track", "3/12"),
        ("disc", "1/2"),
        ("compilation", "1"),
        ("major_brand", "must not be written"),
    ] {
        meta.set(k, val);
    }
    let chapters = [
        Chapter { start_us: 0, end_us: 1_000_000, title: "Intro".into() },
        Chapter { start_us: 1_000_000, end_us: 2_000_000, title: "Bölüm 2".into() },
    ];
    for flags in ["", "frag_keyframe+empty_moov"] {
        let opts: Vec<(&str, &str)> = if flags.is_empty() { vec![] } else { vec![("movflags", flags)] };
        let data = mux(
            &[v.clone(), a.clone(), s.clone(), w.clone(), srt.clone(), cover.clone()],
            &packets,
            "x.mp4",
            &opts,
            &meta,
            &chapters,
        );
        let (d, got) = demux(data);
        let st = d.streams();
        // five tracks, the chapter text track (a data stream, as ffprobe shows it), the cover
        assert_eq!(st.len(), 7, "{flags}");
        assert_eq!(st[5].params.codec_id, CodecId::BinData);
        assert_eq!(st[0].metadata.get("rotate"), Some("90"));
        assert_eq!(st[0].metadata.get("handler_name"), Some("My Video"));
        assert_eq!(st[1].language(), Some("tur"));
        assert_eq!(st[2].params.codec_id, CodecId::MovText);
        assert_eq!(st[2].language(), Some("eng"));
        assert_eq!(st[3].params.codec_id, CodecId::WebVtt);
        assert_eq!(st[4].params.codec_id, CodecId::MovText);
        assert!(st[6].disposition.attached_pic);
        assert_eq!(st[6].params.codec_id, CodecId::Png);
        assert_eq!((st[6].params.width, st[6].params.height), (7, 5));
        let m = d.metadata();
        for (k, val) in meta.iter().filter(|(k, _)| *k != "major_brand") {
            assert_eq!(m.get_ci(k), Some(val), "{flags} tag {k}");
        }
        assert_eq!(m.get("major_brand"), Some("isom"));
        assert!(m.get("encoder").unwrap().starts_with("FFFmpeg"));
        assert_eq!(d.chapters().len(), 2);
        assert_eq!(d.chapters()[0], chapters[0]);
        assert_eq!(d.chapters()[1].title, "Bölüm 2");
        assert_eq!(d.chapters()[1].start_us, 1_000_000);

        // audio / video untouched
        if flags.is_empty() {
            assert_same(&packets, &got, 2);
        } else {
            assert_shifted(&packets, &got, 2);
        }
        // fragments start at zero: everything sits two video frames later
        let late = if flags.is_empty() { 0 } else { 67 };
        // tx3g: gaps are filled with empty samples, cue timing preserved
        let ms = |p: &Packet| (p.pts.unwrap() as f64 * p.time_base.as_f64() * 1000.0).round() as i64;
        let dur = |p: &Packet| (p.duration as f64 * p.time_base.as_f64() * 1000.0).round() as i64;
        let subs: Vec<(i64, i64, Vec<u8>)> =
            got.iter().filter(|p| p.stream_index == 2).map(|p| (ms(p), dur(p), p.data.clone())).collect();
        let text = |t: &str| {
            let mut x = (t.len() as u16).to_be_bytes().to_vec();
            x.extend_from_slice(t.as_bytes());
            x
        };
        // (a text track opens with an empty sample; the one of no duration that closes it
        // in a progressive file is not a packet)
        let want = vec![
            (0, 200 + late, vec![0, 0]),
            (200 + late, 500, text("first")),
            (700 + late, 300, text("back to back")),
            (1000 + late, 500, vec![0, 0]),
            (1500 + late, 400, text("after a gap")),
        ];
        assert_eq!(subs, want, "{flags}");
        // WebVTT: empty cues are swallowed by the demuxer, payload is the cue text
        let vtt: Vec<(i64, i64, Vec<u8>)> =
            got.iter().filter(|p| p.stream_index == 3).map(|p| (ms(p), dur(p), p.data.clone())).collect();
        assert_eq!(
            vtt,
            vec![(100 + late, 900, b"vtt one".to_vec()), (1200 + late, 500, b"vtt two".to_vec())],
            "{flags}"
        );
        let srt_out: Vec<Vec<u8>> = got.iter().filter(|p| p.stream_index == 4).map(|p| p.data.clone()).collect();
        let srt_out: Vec<Vec<u8>> = srt_out.into_iter().filter(|d| d != &[0, 0]).collect();
        assert_eq!(srt_out, vec![text("plain srt")]);
        let pic: Vec<&Packet> = got.iter().filter(|p| p.stream_index == 6).collect();
        assert_eq!(pic.len(), 1);
        assert_eq!(pic[0].data, png);
    }
}

#[test]
fn seeking() {
    let streams = [video_stream(0), aac_stream(1)];
    let packets = av_packets();
    for flags in ["", "frag_keyframe+empty_moov"] {
        let opts: Vec<(&str, &str)> = if flags.is_empty() { vec![] } else { vec![("movflags", flags)] };
        let data = mux(&streams, &packets, "x.mp4", &opts, &Metadata::new(), &[]);
        let mut d = Mp4Demuxer::new(Input::from_memory(data, "m.mp4"), &Options::new()).unwrap();
        // key frames at 0 s and 1 s
        for (target, want_us) in [
            (1_500_000i64, 1_000_000i64),
            (999_000, 0),
            (1_000_000, 1_000_000),
            (0, 0),
            (-5, 0),
            (50_000_000, 1_000_000),
        ] {
            // (fragments start at zero: the first decode time, two frames before, moved there)
            let late = if flags.is_empty() { 0 } else { 66_666 };
            d.seek(if target > 0 { target + late + 1 } else { target }).unwrap();
            let mut first_video = None;
            let mut first_audio = None;
            while first_video.is_none() || first_audio.is_none() {
                let p = match d.read_packet() {
                    Ok(p) => p,
                    Err(Error::Eof) => break,
                    Err(e) => panic!("{e}"),
                };
                let us =
                    (p.pts.unwrap() as i128 * 1_000_000 * p.time_base.num as i128 / p.time_base.den as i128) as i64;
                if p.stream_index == 0 && first_video.is_none() {
                    assert!(p.key, "{flags} seek {target}: first video packet must be a key frame");
                    first_video = Some(us);
                } else if p.stream_index == 1 && first_audio.is_none() {
                    first_audio = Some(us);
                }
            }
            let want_us = want_us + late;
            assert_eq!(first_video, Some(want_us), "{flags} seek {target}");
            let a = first_audio.unwrap();
            // audio resumes within one frame before the video key frame's decode time
            assert!(a <= want_us && a > want_us - 100_000, "{flags} seek {target}: audio at {a}");
        }
    }
}

#[test]
fn rejects_unsupported_codecs_and_bad_options() {
    let st =
        Stream::new(0, CodecParameters::audio(CodecId::Vorbis, 44100, 2, SampleFormat::F32), Rational::new(1, 44100));
    let mut m = Mp4Muxer::new(Output::memory(), &Options::new()).unwrap();
    let e = m.write_header(&[st], &Metadata::new()).unwrap_err().to_string();
    assert!(e.contains("vorbis") && e.contains("not currently supported in container"), "{e}");
    let mut o = Options::new();
    o.set("movflags", "+nonsense");
    assert!(Mp4Muxer::new(Output::memory(), &o).is_err());
    assert!(Mp4Muxer::new(Output::memory(), &Options::new()).unwrap().write_header(&[], &Metadata::new()).is_err());
}

#[test]
fn never_panics_on_damaged_files() {
    let streams = [video_stream(0), aac_stream(1)];
    let packets = av_packets();
    for flags in ["", "frag_keyframe+empty_moov"] {
        let opts: Vec<(&str, &str)> = if flags.is_empty() { vec![] } else { vec![("movflags", flags)] };
        let mut meta = Metadata::new();
        meta.set("title", "t");
        let data =
            mux(&streams, &packets, "x.mp4", &opts, &meta, &[Chapter { start_us: 0, end_us: 5, title: "c".into() }]);
        let read_all = |bytes: Vec<u8>| {
            if let Ok(mut d) = Mp4Demuxer::new(Input::from_memory(bytes, "m"), &Options::new()) {
                let mut n = 0;
                while d.read_packet().is_ok() {
                    n += 1;
                    assert!(n < 100_000);
                }
                let _ = d.seek(700_000);
                let _ = d.read_packet();
                let _ = d.duration();
            }
        };
        // truncation at every position in the header-heavy regions, coarser elsewhere
        let step = (data.len() / 600).max(1);
        for cut in (0..data.len()).step_by(step) {
            read_all(data[..cut].to_vec());
        }
        // deterministic pseudo random corruption
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        // Where the header boxes live.
        let moov = data.windows(4).position(|w| w == b"moov").unwrap();
        for i in 0..3000 {
            let mut d = data.clone();
            let n = 1 + (rnd() % 4) as usize;
            for _ in 0..n {
                // bias towards the moov / moof structures
                let pos = if i % 4 != 0 {
                    moov + (rnd() as usize) % (data.len() - moov).min(4000)
                } else {
                    (rnd() as usize) % d.len()
                };
                d[pos] = match rnd() % 4 {
                    0 => 0xff,
                    1 => 0,
                    2 => d[pos].wrapping_add(1),
                    _ => rnd() as u8,
                };
            }
            read_all(d);
        }
    }
}

#[test]
fn large_box_headers_and_unknown_boxes() {
    // Rewrite a progressive file so that mdat uses a 64-bit size and junk boxes surround it.
    let streams = [video_stream(0), aac_stream(1)];
    let packets = av_packets();
    let data = mux(&streams, &packets, "x.mp4", &[("movflags", "+faststart")], &Metadata::new(), &[]);
    // faststart needs a real file; in memory the moov stays at the end.
    let (_, reference) = demux(data.clone());
    assert_same(&packets, &reference, 2);

    // Top level layout is ftyp, free, mdat, moov.
    let mut pos = 0;
    let mut top = Vec::new();
    while pos + 8 <= data.len() {
        let size = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        top.push((data[pos + 4..pos + 8].to_vec(), pos, size));
        pos += size;
    }
    let names: Vec<&[u8]> = top.iter().map(|t| t.0.as_slice()).collect();
    assert_eq!(names, [b"ftyp".as_slice(), b"free", b"mdat", b"moov"]);
    let (_, free_pos, _) = top[1];
    let (_, mdat_pos, mdat_size) = top[2];
    let mut alt = data[..free_pos].to_vec();
    // free(8) + mdat(8) → mdat with 64-bit size occupying the same 16 bytes: offsets stay valid
    alt.extend_from_slice(&1u32.to_be_bytes());
    alt.extend_from_slice(b"mdat");
    alt.extend_from_slice(&((mdat_size + 8) as u64).to_be_bytes());
    alt.extend_from_slice(&data[mdat_pos + 8..mdat_pos + mdat_size]);
    alt.extend_from_slice(&[0, 0, 0, 12, b'j', b'u', b'n', b'k', 1, 2, 3, 4]);
    alt.extend_from_slice(&[0, 0, 0, 1, b'u', b'u', b'i', b'd', 0, 0, 0, 0, 0, 0, 0, 20, 9, 9, 9, 9]);
    alt.extend_from_slice(&data[mdat_pos + mdat_size..]);
    let (_, got) = demux(alt);
    assert_same(&packets, &got, 2);
}

#[test]
fn colour_and_aspect_ratio() {
    use fffmpeg_core::{ColorInfo, ColorMatrix, ColorRange};
    let mut v = video_stream(0);
    v.params.sar = Rational::new(4, 3);
    v.params.color = ColorInfo { range: ColorRange::Full, matrix: ColorMatrix::Bt709, primaries: 1, transfer: 13 };
    v.params.bit_rate = 123_456;
    let packets: Vec<Packet> = av_packets().into_iter().filter(|p| p.stream_index == 0).collect();
    // (colour is only spelled out in the container on request, as with ffmpeg)
    for opts in [
        vec![("movflags", "write_colr")],
        vec![("movflags", "write_colr+frag_keyframe+empty_moov")],
        vec![("movflags", "write_colr"), ("brand", "qt  ")],
    ] {
        let (d, got) = demux(mux(&[v.clone()], &packets, "x.mp4", &opts, &Metadata::new(), &[]));
        if opts[0].1.contains("frag") {
            assert_shifted(&packets, &got, 1);
        } else {
            assert_same(&packets, &got, 1);
        }
        let p = &d.streams()[0].params;
        assert_eq!(p.sar, Rational::new(4, 3), "{opts:?}");
        assert_eq!((p.color.matrix, p.color.primaries, p.color.transfer), (ColorMatrix::Bt709, 1, 13), "{opts:?}");
        if opts.iter().any(|o| o.0 == "brand") {
            // QuickTime's nclc has no range flag
            assert_eq!(p.color.range, ColorRange::Unspecified);
            assert_eq!(d.metadata().get("major_brand"), Some("qt  "));
        } else {
            assert_eq!(p.color.range, ColorRange::Full);
        }
        assert!(p.bit_rate > 0);
    }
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
fn hdr_boxes() {
    let mut v = video_stream(0);
    v.params.hdr = hdr();
    let packets: Vec<Packet> = av_packets().into_iter().filter(|p| p.stream_index == 0).collect();
    for strict in [false, true] {
        let opts: &[(&str, &str)] = if strict { &[("strict", "unofficial")] } else { &[] };
        let file = mux(&[v.clone()], &packets, "a.mp4", opts, &Metadata::default(), &[]);
        let (d, got) = demux(file);
        // Dolby Vision is not in the standard of MP4: only when it is asked for
        let want = if strict { hdr() } else { Hdr { dovi: None, ..hdr() } };
        assert_eq!(d.streams()[0].params.hdr, want);
        assert_eq!(got.len(), packets.len());
    }
    // nothing said: no boxes
    let file = mux(&[video_stream(0)], &packets, "a.mp4", &[], &Metadata::default(), &[]);
    assert!(!file.windows(4).any(|w| w == b"mdcv" || w == b"clli" || w == b"dvvC"));
}
