//! Mux → demux round trips and robustness tests that need no external tools.
mod common;
use common::*;
use fffmpeg_core::h26x;
use fffmpeg_core::{CodecId, CodecParameters, Input, MediaType, Metadata, Options, Packet, SampleFormat, Stream};

fn opts(pairs: &[(&str, &str)]) -> Options {
    let mut o = Options::new();
    for (k, v) in pairs {
        o.set(*k, *v);
    }
    o
}

fn by_stream(pkts: &[Packet], s: usize) -> Vec<&Packet> {
    pkts.iter().filter(|p| p.stream_index == s).collect()
}

/// Compare demuxed packets with the muxed ones; `offset` is the timestamp shift.
fn assert_same(src: &[Packet], got: &[Packet], stream: usize, offset: i64) {
    let a = by_stream(src, stream);
    let b = by_stream(got, stream);
    assert_eq!(a.len(), b.len(), "packet count of stream {stream}");
    for (i, (x, y)) in a.iter().zip(&b).enumerate() {
        assert_eq!(x.data, y.data, "payload of packet {i} of stream {stream}");
        assert_eq!(x.pts.map(|t| t + offset), y.pts, "pts of packet {i} of stream {stream}");
        assert_eq!(x.dts.map(|t| t + offset), y.dts, "dts of packet {i} of stream {stream}");
        assert_eq!(x.key, y.key, "key flag of packet {i} of stream {stream}");
        assert_eq!(y.time_base, TB);
    }
}

#[test]
fn h264_aac_roundtrip() {
    let (streams, packets) = av_programme(100, 25);
    let mut meta = Metadata::new();
    meta.set("service_name", "Kanal Bir");
    meta.set("service_provider", "FFFmpeg Test");
    let data = mux_to_memory("mpegts", &streams, &meta, &Options::new(), &packets);
    assert_eq!(data.len() % 188, 0);
    assert!(data.chunks(188).all(|p| p[0] == 0x47));

    let mut d = open_memory(data);
    assert_eq!(d.metadata().get("service_name"), None, "service tags are program tags");
    assert_eq!(d.program_metadata()[0].1.get("service_name"), Some("Kanal Bir"));
    assert_eq!(d.program_metadata()[0].1.get("service_provider"), Some("FFFmpeg Test"));
    let st = d.streams().to_vec();
    assert_eq!(st.len(), 2);
    assert_eq!(st[0].params.codec_id, CodecId::H264);
    assert_eq!((st[0].params.width, st[0].params.height), (320, 240));
    assert_eq!(st[0].params.frame_rate, fffmpeg_core::Rational::new(25, 1));
    assert_eq!(st[0].id, 0x100);
    assert!(h26x::is_annexb(&st[0].params.extradata));
    assert_eq!(h26x::AvcConfig::from_annexb(&st[0].params.extradata).unwrap().sps[0], h264_sps(320, 240, 25));
    assert_eq!(st[1].params.codec_id, CodecId::Aac);
    assert_eq!((st[1].params.sample_rate, st[1].params.channels), (48000, 2));
    assert_eq!(st[1].params.extradata, streams[1].params.extradata);
    assert_eq!(st[1].id, 0x101);
    // ffmpeg compatible start offset of 1.4 s.
    assert_eq!(st[0].start_time, Some(126000));
    assert_eq!(st[0].duration, Some(100 * 3600));
    let dur = d.duration().unwrap();
    assert!((3_990_000..=4_050_000).contains(&dur), "duration {dur}");

    let got = read_all(d.as_mut());
    assert_same(&packets, &got, 0, 126000);
    assert_same(&packets, &got, 1, 126000);
    assert!(by_stream(&got, 0).iter().all(|p| p.duration == 3600 && p.pos.is_some()));
    assert!(by_stream(&got, 1).iter().all(|p| p.duration == 1920));
}

#[test]
fn copyts_and_33_bit_wrap() {
    let (streams, mut packets) = av_programme(150, 25);
    // Start 2 seconds before the 33-bit wrap.
    let base = (1i64 << 33) - 180000;
    for p in packets.iter_mut() {
        p.pts = p.pts.map(|t| t + base);
        p.dts = p.dts.map(|t| t + base);
    }
    let data = mux_to_memory("mpegts", &streams, &Metadata::new(), &opts(&[("mpegts_copyts", "1")]), &packets);
    let mut d = open_memory(data);
    let got = read_all(d.as_mut());
    // as ffmpeg reads it: the first minute before the counter starts over lies before zero
    assert_same(&packets, &got, 0, -(1 << 33));
    assert_same(&packets, &got, 1, -(1 << 33));
    assert!(got.iter().any(|p| p.pts.unwrap() > 0));
    assert_eq!(d.streams()[0].duration, Some(150 * 3600));
}

#[test]
fn mp4_form_input_is_converted_to_annexb() {
    let sps = h264_sps(320, 240, 25);
    let cfg = h26x::AvcConfig {
        profile: 66,
        compat: 0,
        level: 30,
        nal_length_size: 4,
        sps: vec![sps.clone()],
        pps: vec![h264_pps()],
    };
    let mut st = video_stream(0, &sps);
    st.params.extradata = cfg.to_avcc();
    let mut packets = Vec::new();
    let mut expect = Vec::new();
    for n in 0..30u32 {
        let key = n % 10 == 0;
        let mut slice = vec![if key { 0x65 } else { 0x41 }, 0x88];
        slice.extend(noise(n, 500));
        let mut data = (slice.len() as u32).to_be_bytes().to_vec();
        data.extend_from_slice(&slice);
        // B-frame like reordering: pts = dts + 2 frames.
        packets.push(packet(0, data, n as i64 * 3600 + 7200, n as i64 * 3600, 3600, key));
        let mut nals: Vec<Vec<u8>> = vec![vec![0x09, 0xF0]];
        if key {
            nals.push(sps.clone());
            nals.push(h264_pps());
        }
        nals.push(slice);
        expect.push(nals);
    }
    let data = mux_to_memory("mpegts", &[st], &Metadata::new(), &Options::new(), &packets);
    let mut d = open_memory(data);
    assert_eq!(d.streams()[0].params.width, 320);
    let got = read_all(d.as_mut());
    assert_eq!(got.len(), 30);
    for (i, p) in got.iter().enumerate() {
        assert!(h26x::is_annexb(&p.data));
        let nals: Vec<Vec<u8>> = h26x::annexb_nals(&p.data).into_iter().map(|n| n.to_vec()).collect();
        assert_eq!(nals, expect[i], "access unit {i}");
        assert_eq!(p.key, i % 10 == 0);
        assert_eq!(p.dts, Some(126000 + i as i64 * 3600));
        assert_eq!(p.pts, Some(126000 + i as i64 * 3600 + 7200));
    }
}

#[test]
fn negative_first_dts_is_shifted() {
    let sps = h264_sps(320, 240, 25);
    let st = video_stream(0, &sps);
    let packets: Vec<Packet> = (0..10)
        .map(|n| packet(0, h264_au(n, n == 0, 300, &sps), n as i64 * 3600, n as i64 * 3600 - 7200, 3600, n == 0))
        .collect();
    let data = mux_to_memory("mpegts", &[st], &Metadata::new(), &Options::new(), &packets);
    let got = read_all(open_memory(data).as_mut());
    assert_eq!(got[0].dts, Some(126000));
    assert_eq!(got[0].pts, Some(126000 + 7200));
}

#[test]
fn audio_codecs_roundtrip() {
    let mut mp2 = Stream::new(0, CodecParameters::audio(CodecId::Mp2, 48000, 2, SampleFormat::S16), TB);
    mp2.metadata.set("language", "tur");
    let mp3 = Stream::new(1, CodecParameters::audio(CodecId::Mp3, 48000, 2, SampleFormat::F32), TB);
    let mut ac3 = Stream::new(2, CodecParameters::audio(CodecId::Ac3, 48000, 2, SampleFormat::F32), TB);
    ac3.metadata.set("language", "eng");
    let mut packets = Vec::new();
    for n in 0..60u32 {
        let t = n as i64 * 2160;
        packets.push(packet(0, mpa_frame(2, n), t, t, 2160, true));
        packets.push(packet(1, mpa_frame(3, n), t, t, 2160, true));
    }
    for n in 0..45u32 {
        let t = n as i64 * 2880;
        packets.push(packet(2, ac3_frame(n), t, t, 2880, true));
    }
    packets.sort_by_key(|p| p.dts);
    let data = mux_to_memory("mpegts", &[mp2, mp3, ac3], &Metadata::new(), &Options::new(), &packets);
    let mut d = open_memory(data);
    let st = d.streams().to_vec();
    assert_eq!(
        st.iter().map(|s| s.params.codec_id).collect::<Vec<_>>(),
        vec![CodecId::Mp2, CodecId::Mp3, CodecId::Ac3]
    );
    assert!(st.iter().all(|s| s.params.sample_rate == 48000 && s.params.channels == 2));
    assert_eq!(st[0].language(), Some("tur"));
    assert_eq!(st[1].language(), None);
    assert_eq!(st[2].language(), Some("eng"));
    assert_eq!(st[0].params.frame_size, 1152);
    assert_eq!(st[2].params.bit_rate, 192000);
    let got = read_all(d.as_mut());
    for s in 0..3 {
        assert_same(&packets, &got, s, 126000);
    }
}

#[test]
fn opus_roundtrip() {
    let mut p = CodecParameters::audio(CodecId::Opus, 48000, 2, SampleFormat::F32);
    p.extradata = fffmpeg_mpegts::es::opus_head(2, 312);
    let st = Stream::new(0, p, TB);
    // TOC 0xFC: CELT fullband 20 ms, stereo, one frame. One packet is longer than 255 bytes.
    let packets: Vec<Packet> = (0..50u32)
        .map(|n| {
            let mut data = vec![0xFC];
            data.extend(noise(n, if n == 7 { 600 } else { 100 + n as usize }));
            packet(0, data, n as i64 * 1800, n as i64 * 1800, 1800, true)
        })
        .collect();
    let data = mux_to_memory("mpegts", &[st], &Metadata::new(), &Options::new(), &packets);
    let mut d = open_memory(data);
    let s = &d.streams()[0];
    assert_eq!(s.params.codec_id, CodecId::Opus);
    assert_eq!((s.params.sample_rate, s.params.channels), (48000, 2));
    assert!(s.params.extradata.starts_with(b"OpusHead"));
    let got = read_all(d.as_mut());
    assert_same(&packets, &got, 0, 126000);
    assert!(got.iter().all(|p| p.duration == 1800));
}

#[test]
fn several_access_units_in_one_pes_are_split() {
    let sps = h264_sps(320, 240, 25);
    let st = video_stream(0, &sps);
    let mut packets = Vec::new();
    let mut aus = Vec::new();
    for n in 0..20u32 {
        // Two access units per packet / PES.
        let a = h264_au(2 * n, n % 5 == 0, 400, &sps);
        let b = h264_au(2 * n + 1, false, 350, &sps);
        let mut both = a.clone();
        both.extend_from_slice(&b);
        aus.push(a);
        aus.push(b);
        packets.push(packet(0, both, n as i64 * 7200, n as i64 * 7200, 7200, n % 5 == 0));
    }
    let data = mux_to_memory("mpegts", &[st], &Metadata::new(), &Options::new(), &packets);
    let got = read_all(open_memory(data).as_mut());
    assert_eq!(got.len(), 40);
    for (i, p) in got.iter().enumerate() {
        assert_eq!(p.data, aus[i], "access unit {i}");
        assert_eq!(p.key, i % 10 == 0);
        // The second unit of each PES has no coded timestamp: dts is interpolated.
        assert_eq!(p.dts, Some(126000 + i as i64 * 3600));
        assert_eq!(p.pts, if i % 2 == 0 { Some(126000 + i as i64 * 3600) } else { None });
    }
}

#[test]
fn non_seekable_input_gives_the_same_packets() {
    let (streams, packets) = av_programme(120, 30);
    let data = mux_to_memory("mpegts", &streams, &Metadata::new(), &Options::new(), &packets);
    let a = read_all(open_memory(data.clone()).as_mut());
    let input = Input::from_reader(Box::new(std::io::Cursor::new(data)), "pipe:0");
    let mut d = fffmpeg_mpegts::demux::open(input, &Options::new()).unwrap();
    assert_eq!(d.duration(), None);
    assert_eq!(d.streams()[0].params.width, 320);
    assert!(d.seek(0).is_err());
    let b = read_all(d.as_mut());
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(&b) {
        assert_eq!((x.stream_index, x.pts, x.dts, x.key, &x.data), (y.stream_index, y.pts, y.dts, y.key, &y.data));
    }
}

fn repacket(data: &[u8], prefix: usize, suffix: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for (i, p) in data.chunks(188).enumerate() {
        out.extend((0..prefix).map(|k| (i + k) as u8 | 0x80));
        out.extend_from_slice(p);
        out.extend(std::iter::repeat(0xA5).take(suffix));
    }
    out
}

#[test]
fn m2ts_and_204_byte_packets() {
    let (streams, packets) = av_programme(60, 20);
    let data = mux_to_memory("mpegts", &streams, &Metadata::new(), &Options::new(), &packets);
    let reference = read_all(open_memory(data.clone()).as_mut());
    assert_eq!(reference.len(), packets.len());
    for (prefix, suffix) in [(4usize, 0usize), (0, 16)] {
        let alt = repacket(&data, prefix, suffix);
        let reg = registry();
        let (desc, score) =
            reg.probe(&fffmpeg_core::ProbeData { buf: &alt[..65536.min(alt.len())], filename: "x" }).unwrap();
        assert_eq!(desc.name, "mpegts");
        assert!(score >= 100);
        let got = read_all(open_memory(alt).as_mut());
        assert_eq!(got.len(), reference.len());
        for (x, y) in reference.iter().zip(&got) {
            assert_eq!((x.stream_index, x.pts, x.dts, x.key, &x.data), (y.stream_index, y.pts, y.dts, y.key, &y.data));
        }
    }
}

#[test]
fn resync_after_garbage_and_corruption() {
    let (streams, packets) = av_programme(200, 25);
    let data = mux_to_memory("mpegts", &streams, &Metadata::new(), &Options::new(), &packets);
    let clean = read_all(open_memory(data.clone()).as_mut()).len();
    // Leading junk, a hole of 1000 bytes and a burst of garbage in the middle.
    let mut bad = noise(9, 777);
    let mid = data.len() / 2 / 188 * 188;
    bad.extend_from_slice(&data[..mid]);
    bad.extend(noise(10, 333));
    bad.extend_from_slice(&data[mid + 188 * 5 + 1000..]);
    let mut d = open_memory(bad);
    assert_eq!(d.streams().len(), 2);
    let got = read_all(d.as_mut());
    assert!(got.len() > clean * 9 / 10 && got.len() <= clean, "{} of {clean}", got.len());
}

#[test]
fn malformed_input_never_panics() {
    let (streams, packets) = av_programme(40, 10);
    let data = mux_to_memory("mpegts", &streams, &Metadata::new(), &Options::new(), &packets);
    // Truncations at odd places.
    for cut in [0usize, 1, 187, 188, 189, 600, 4000, data.len() - 1, data.len() - 100] {
        if let Ok(mut d) =
            fffmpeg_mpegts::demux::open(Input::from_memory(data[..cut].to_vec(), "t.ts"), &Options::new())
        {
            while d.read_packet().is_ok() {}
        }
    }
    // Deterministic bit flips everywhere except the sync bytes.
    for round in 0..40u32 {
        let mut d2 = data.clone();
        let rnd = noise(round, 400);
        for (k, w) in rnd.chunks(4).enumerate() {
            let pos = (u32::from_le_bytes([w[0], w[1], w[2], w[3]]) as usize).wrapping_mul(k + 1) % d2.len();
            if pos % 188 != 0 {
                d2[pos] ^= w[0];
            }
        }
        if let Ok(mut d) = fffmpeg_mpegts::demux::open(Input::from_memory(d2, "t.ts"), &Options::new()) {
            let mut n = 0;
            while d.read_packet().is_ok() {
                n += 1;
                assert!(n < 100_000);
            }
            let _ = d.seek(500_000);
            while d.read_packet().is_ok() {}
        }
    }
    // Pure noise with sync bytes.
    let mut junk = noise(77, 188 * 300);
    for p in junk.chunks_mut(188) {
        p[0] = 0x47;
    }
    assert!(fffmpeg_mpegts::demux::open(Input::from_memory(junk, "t.ts"), &Options::new()).is_err());
    assert!(fffmpeg_mpegts::demux::open(Input::from_memory(vec![0; 5000], "t.ts"), &Options::new()).is_err());
}

#[test]
fn seek_lands_on_keyframe_at_or_before_target() {
    let (streams, packets) = av_programme(500, 25);
    let data = mux_to_memory("mpegts", &streams, &Metadata::new(), &Options::new(), &packets);
    let mut d = open_memory(data);
    // Keyframes are at 1.4 s + n seconds.
    for (target_us, expect_pts) in [
        (0i64, 126000i64),
        (1_400_000, 126000),
        (2_399_900, 126000),
        (2_400_000, 216000),
        (9_950_000, 126000 + 8 * 90000),
        (15_400_000, 126000 + 14 * 90000),
        (3_000_000, 126000 + 90000),
        (1_000_000_000, 126000 + 19 * 90000),
    ] {
        d.seek(target_us).unwrap();
        let first_video = loop {
            let p = d.read_packet().unwrap();
            if p.stream_index == 0 {
                break p;
            }
        };
        assert!(first_video.key, "seek to {target_us}");
        assert_eq!(first_video.pts, Some(expect_pts), "seek to {target_us}");
        // The access unit is complete and starts with its delimiter.
        assert_eq!(&first_video.data[..6], &[0, 0, 0, 1, 0x09, 0xF0]);
    }
    // After a seek the stream plays to the end.
    d.seek(18_000_000).unwrap();
    let rest = read_all(d.as_mut());
    assert_eq!(rest.iter().filter(|p| p.stream_index == 0).count(), 500 - 16 * 25);
    assert!(rest.iter().filter(|p| p.stream_index == 1).count() > 100);
}

#[test]
fn muxer_options() {
    let (streams, packets) = av_programme(30, 10);
    let o = opts(&[
        ("mpegts_service_id", "0x321"),
        ("mpegts_pmt_start_pid", "0x200"),
        ("mpegts_start_pid", "0x300"),
        ("mpegts_flags", "initial_discontinuity"),
        ("pat_period", "0.2"),
    ]);
    let data = mux_to_memory("mpegts", &streams, &Metadata::new(), &o, &packets);
    let pid = |p: &[u8]| ((p[1] as u16 & 0x1F) << 8) | p[2] as u16;
    let pids: std::collections::BTreeSet<u16> = data.chunks(188).map(pid).collect();
    assert_eq!(pids.into_iter().collect::<Vec<_>>(), vec![0, 0x11, 0x200, 0x300, 0x301]);
    // PAT points at the PMT with the requested program number.
    let pat = data.chunks(188).find(|p| pid(p) == 0).unwrap();
    assert_eq!(&pat[13..17], &[0x03, 0x21, 0xE2, 0x00]);
    // First packet of each elementary stream carries the discontinuity indicator.
    for want in [0x300u16, 0x301] {
        let first = data.chunks(188).find(|p| pid(p) == want).unwrap();
        assert!(first[3] & 0x20 != 0 && first[5] & 0x80 != 0);
    }
    let d = open_memory(data);
    assert_eq!(d.streams().iter().map(|s| s.id).collect::<Vec<_>>(), vec![0x300, 0x301]);

    assert!(fffmpeg_mpegts::TsWriter::new(&streams, &Metadata::new(), &opts(&[("mpegts_start_pid", "5")])).is_err());
    assert!(fffmpeg_mpegts::TsWriter::new(&streams, &Metadata::new(), &opts(&[("muxrate", "abc")])).is_err());
    assert!(fffmpeg_mpegts::TsWriter::new(&[], &Metadata::new(), &Options::new()).is_err());
}

/// Continuity counters, PCR spacing and table repetition of the muxer output.
#[test]
fn transport_layer_is_well_formed() {
    let (streams, packets) = av_programme(250, 25);
    for cbr in [false, true] {
        let o = if cbr { opts(&[("muxrate", "2M")]) } else { Options::new() };
        let data = mux_to_memory("mpegts", &streams, &Metadata::new(), &o, &packets);
        let mut cc = std::collections::HashMap::new();
        let mut last_pcr: Option<i64> = None;
        let mut max_gap = 0;
        let (mut pat, mut pmt, mut sdt, mut null, mut rai) = (0, 0, 0, 0, 0);
        for p in data.chunks(188) {
            assert_eq!(p[0], 0x47);
            let pid = ((p[1] as u16 & 0x1F) << 8) | p[2] as u16;
            let afc = (p[3] >> 4) & 3;
            let c = p[3] & 15;
            match pid {
                0 => pat += 1,
                0x1000 => pmt += 1,
                0x11 => sdt += 1,
                0x1FFF => {
                    null += 1;
                    continue;
                }
                _ => {}
            }
            if afc & 1 != 0 {
                if let Some(prev) = cc.insert(pid, c) {
                    assert_eq!((prev + 1) & 15, c, "continuity of pid {pid:#x}");
                }
            } else if let Some(prev) = cc.get(&pid) {
                assert_eq!(*prev, c);
            }
            if afc & 2 != 0 && p[4] > 0 {
                if p[5] & 0x40 != 0 {
                    rai += 1;
                }
                if p[5] & 0x10 != 0 {
                    assert_eq!(pid, 0x100, "PCR must be on the video PID");
                    let b = &p[6..12];
                    let base = (b[0] as i64) << 25
                        | (b[1] as i64) << 17
                        | (b[2] as i64) << 9
                        | (b[3] as i64) << 1
                        | (b[4] >> 7) as i64;
                    let pcr = base * 300 + (((b[4] & 1) as i64) << 8 | b[5] as i64);
                    if let Some(l) = last_pcr {
                        assert!(pcr > l, "PCR must increase");
                        max_gap = max_gap.max(pcr - l);
                    }
                    last_pcr = Some(pcr);
                }
            }
        }
        // (at most 100 ms apart in MPEG-2 Systems; at 25 fps ffmpeg puts one into every other frame)
        assert!(max_gap <= 100 * 27000, "PCR gap {} ms", max_gap / 27000);
        // 10 s of video: tables about every 100 ms and at every keyframe.
        assert!((80..=140).contains(&pat) && pat == pmt, "pat {pat} pmt {pmt}");
        assert!((15..=25).contains(&sdt), "sdt {sdt}");
        assert!(rai >= 10);
        if cbr {
            assert!(null > 0);
            let expect = 2_000_000.0 / 8.0 * 10.0;
            let size = data.len() as f64;
            assert!((size - expect).abs() / expect < 0.05, "CBR size {size} vs {expect}");
        } else {
            assert_eq!(null, 0);
        }
        // And it still demuxes to the same packets.
        let got = read_all(open_memory(data).as_mut());
        assert_same(&packets, &got, 0, 126000);
        assert_same(&packets, &got, 1, 126000);
    }
}

#[test]
fn hls_roundtrip_and_playlist() {
    let dir = temp_dir("hls");
    let (streams, packets) = av_programme(260, 25); // 10.4 s, keyframe every second
    let reg = registry();
    let desc = reg.muxer_by_name("hls").unwrap();
    assert!(desc.no_file);
    assert_eq!(reg.muxer_for_filename("x/y.m3u8").unwrap().name, "hls");
    let playlist = dir.join("live.m3u8");
    let o = opts(&[("hls_time", "4"), ("hls_list_size", "0"), ("hls_flags", "independent_segments")]);
    let mut m = (desc.muxer.unwrap())(fffmpeg_core::Output::null(playlist.to_str().unwrap()), &o).unwrap();
    m.write_header(&streams, &Metadata::new()).unwrap();
    for p in &packets {
        m.write_packet(p).unwrap();
    }
    m.write_trailer().unwrap();
    let text = std::fs::read_to_string(&playlist).unwrap();
    let expect = "#EXTM3U\n#EXT-X-VERSION:6\n#EXT-X-TARGETDURATION:4\n#EXT-X-MEDIA-SEQUENCE:0\n#EXT-X-INDEPENDENT-SEGMENTS\n\
                  #EXTINF:4.000000,\nlive0.ts\n#EXTINF:4.000000,\nlive1.ts\n#EXTINF:2.400000,\nlive2.ts\n#EXT-X-ENDLIST\n";
    assert_eq!(text, expect);
    assert!(!dir.join("live.m3u8.tmp").exists());
    // Every segment is independently readable and starts with PAT/PMT and a keyframe.
    for i in 0..3 {
        let seg = std::fs::read(dir.join(format!("live{i}.ts"))).unwrap();
        let pids: Vec<u16> = seg.chunks(188).take(3).map(|p| ((p[1] as u16 & 0x1F) << 8) | p[2] as u16).collect();
        assert_eq!(pids, vec![0x11, 0, 0x1000]);
        let mut d = open_memory(seg);
        let first = loop {
            let p = d.read_packet().unwrap();
            if p.stream_index == 0 {
                break p;
            }
        };
        assert!(first.key);
        assert_eq!(first.pts, Some(126000 + i as i64 * 4 * 90000));
    }

    // Read the playlist back through the hls demuxer.
    let head = std::fs::read(&playlist).unwrap();
    let (pd, score) = reg.probe(&fffmpeg_core::ProbeData { buf: &head, filename: playlist.to_str().unwrap() }).unwrap();
    assert_eq!((pd.name, score >= 100), ("hls", true));
    let mut d = (pd.demuxer.unwrap())(Input::null(playlist.to_str().unwrap()), &Options::new()).unwrap();
    assert_eq!(d.duration(), Some(10_400_000));
    assert_eq!(d.streams().len(), 2);
    let got = read_all(d.as_mut());
    assert_same(&packets, &got, 0, 126000);
    assert_same(&packets, &got, 1, 126000);
    // Seeking jumps to the segment containing the target.
    d.seek(1_400_000 + 9_000_000).unwrap();
    let p = loop {
        let p = d.read_packet().unwrap();
        if p.stream_index == 0 {
            break p;
        }
    };
    assert!(p.key);
    assert_eq!(p.pts, Some(126000 + 8 * 90000));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn hls_sliding_window_deletes_segments() {
    let dir = temp_dir("hlswin");
    let (streams, packets) = av_programme(500, 25); // 20 s → 10 segments of 2 s
    let reg = registry();
    let playlist = dir.join("win.m3u8");
    let pattern = dir.join("part_%03d.ts");
    let o = opts(&[
        ("hls_list_size", "3"),
        ("hls_flags", "delete_segments"),
        ("start_number", "7"),
        ("hls_segment_filename", pattern.to_str().unwrap()),
        ("hls_base_url", "http://cdn.example/x/"),
    ]);
    let mut m =
        (reg.muxer_by_name("hls").unwrap().muxer.unwrap())(fffmpeg_core::Output::null(playlist.to_str().unwrap()), &o)
            .unwrap();
    m.write_header(&streams, &Metadata::new()).unwrap();
    for (i, p) in packets.iter().enumerate() {
        m.write_packet(p).unwrap();
        if i == packets.len() / 2 {
            // Mid-stream the playlist is live (no end marker) and already valid.
            let t = std::fs::read_to_string(&playlist).unwrap();
            assert!(t.starts_with("#EXTM3U\n") && !t.contains("ENDLIST") && t.matches("#EXTINF").count() == 3);
        }
    }
    m.write_trailer().unwrap();
    let text = std::fs::read_to_string(&playlist).unwrap();
    assert!(text.contains("#EXT-X-MEDIA-SEQUENCE:14\n"), "{text}");
    assert!(text.contains("#EXT-X-TARGETDURATION:2\n"));
    assert!(text.ends_with("#EXTINF:2.000000,\nhttp://cdn.example/x/part_016.ts\n#EXT-X-ENDLIST\n"), "{text}");
    let mut files: Vec<String> =
        std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name().to_string_lossy().into_owned()).collect();
    files.sort();
    // The window (3 segments) plus one grace segment survive.
    assert_eq!(files, vec!["part_013.ts", "part_014.ts", "part_015.ts", "part_016.ts", "win.m3u8"]);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn hls_audio_only_and_vod() {
    let dir = temp_dir("hlsaudio");
    let st = aac_stream(0, 48000, 2);
    let packets: Vec<Packet> =
        (0..500u32).map(|n| packet(0, noise(n, 200), n as i64 * 1920, n as i64 * 1920, 1920, true)).collect();
    let playlist = dir.join("a.m3u8");
    let reg = registry();
    let o = opts(&[("hls_time", "3"), ("hls_playlist_type", "vod")]);
    let mut m =
        (reg.muxer_by_name("hls").unwrap().muxer.unwrap())(fffmpeg_core::Output::null(playlist.to_str().unwrap()), &o)
            .unwrap();
    m.write_header(&[st], &Metadata::new()).unwrap();
    for p in &packets {
        m.write_packet(p).unwrap();
    }
    m.write_trailer().unwrap();
    let text = std::fs::read_to_string(&playlist).unwrap();
    assert!(text.contains("#EXT-X-PLAYLIST-TYPE:VOD\n"));
    let durs: Vec<f64> = text
        .lines()
        .filter_map(|l| l.strip_prefix("#EXTINF:"))
        .map(|l| l.trim_end_matches(',').parse().unwrap())
        .collect();
    assert_eq!(durs.len(), 4);
    assert!((durs.iter().sum::<f64>() - 500.0 * 1920.0 / 90000.0).abs() < 1e-3);
    assert!(durs[..3].iter().all(|d| (*d - 3.0).abs() < 0.03));
    let mut d = (reg.demuxer_by_name("hls").unwrap().demuxer.unwrap())(
        Input::null(playlist.to_str().unwrap()),
        &Options::new(),
    )
    .unwrap();
    let got = read_all(d.as_mut());
    assert_same(&packets, &got, 0, 126000);
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn segment_muxer() {
    let dir = temp_dir("segment");
    let (streams, packets) = av_programme(250, 25);
    let reg = registry();
    let pattern = dir.join("out%03d.ts");
    let list = dir.join("list.m3u8");
    let o = opts(&[("segment_time", "4"), ("segment_list", list.to_str().unwrap())]);
    let mut m = (reg.muxer_by_name("segment").unwrap().muxer.unwrap())(
        fffmpeg_core::Output::null(pattern.to_str().unwrap()),
        &o,
    )
    .unwrap();
    m.write_header(&streams, &Metadata::new()).unwrap();
    for p in &packets {
        m.write_packet(p).unwrap();
    }
    m.write_trailer().unwrap();
    let mut all = Vec::new();
    for i in 0..3 {
        all.extend(std::fs::read(dir.join(format!("out{i:03}.ts"))).unwrap());
    }
    assert!(!dir.join("out003.ts").exists());
    let got = read_all(open_memory(all).as_mut());
    assert_same(&packets, &got, 0, 126000);
    assert_same(&packets, &got, 1, 126000);
    assert_eq!(std::fs::read_to_string(&list).unwrap().matches("#EXTINF").count(), 3);
    // Bad arguments are rejected up front.
    assert!((reg.muxer_by_name("segment").unwrap().muxer.unwrap())(
        fffmpeg_core::Output::null("plain.ts"),
        &Options::new()
    )
    .is_err());
    assert!((reg.muxer_by_name("segment").unwrap().muxer.unwrap())(
        fffmpeg_core::Output::null("x%d.mp4"),
        &Options::new()
    )
    .is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn data_and_unknown_streams() {
    // A private data stream is carried as one packet per PES.
    let mut p = CodecParameters::new(CodecId::BinData);
    p.media_type = MediaType::Data;
    let st = Stream::new(0, p, TB);
    let packets: Vec<Packet> = (0..20u32)
        .map(|n| {
            let mut data = vec![0x01, 0x02];
            data.extend(noise(n, 50 + n as usize * 40));
            packet(0, data, n as i64 * 9000, n as i64 * 9000, 0, true)
        })
        .collect();
    let data = mux_to_memory("mpegts", &[st], &Metadata::new(), &Options::new(), &packets);
    let mut d = open_memory(data);
    assert_eq!(d.streams()[0].params.codec_id, CodecId::BinData);
    let got = read_all(d.as_mut());
    assert_same(&packets, &got, 0, 126000);
}
