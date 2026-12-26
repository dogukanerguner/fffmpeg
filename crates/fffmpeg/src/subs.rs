//! Reads the subtitle streams of media files for the `subtitles` filter
//! (`-vf subtitles=movie.mkv`, `subtitles=movie.mkv:si=1`).
use fffmpeg_core::rational::rescale;
use fffmpeg_core::{Error, MediaType, Options, Rational, Result};
use fffmpeg_vfx::subtitles::StreamCues;

/// The `index`-th subtitle stream of `path` (`None`: the first one), read to the end.
pub fn load(path: &str, index: Option<usize>) -> Result<StreamCues> {
    let (_, mut demuxer) = crate::pipeline::open_demuxer(crate::registry(), path, None, &Options::new())?;
    let subs: Vec<usize> = demuxer
        .streams()
        .iter()
        .filter(|s| s.params.codec_id.media_type() == MediaType::Subtitle)
        .map(|s| s.index)
        .collect();
    let Some(&stream) = subs.get(index.unwrap_or(0)) else {
        return Err(Error::arg(format!("subtitles: Unable to locate subtitle stream in {path}")));
    };
    let (codec, extradata) = {
        let s = &demuxer.streams()[stream];
        (s.params.codec_id.name().to_string(), s.params.extradata.clone())
    };
    let ms = Rational::new(1, 1000);
    let mut packets = Vec::new();
    loop {
        match demuxer.read_packet() {
            Ok(p) if p.stream_index == stream => {
                let Some(pts) = p.pts.or(p.dts) else { continue };
                packets.push((rescale(pts, p.time_base, ms), rescale(p.duration, p.time_base, ms), p.data));
            }
            Ok(_) => {}
            Err(Error::Eof) => break,
            Err(e) => return Err(e),
        }
    }
    // Formats without packet durations (MP4 text tracks end a cue with an empty
    // sample): a cue lasts until the next packet.
    for i in 0..packets.len() {
        if packets[i].1 <= 0 {
            packets[i].1 = packets.get(i + 1).map_or(5000, |n| (n.0 - packets[i].0).max(0));
        }
    }
    Ok(StreamCues { codec, extradata, packets })
}
