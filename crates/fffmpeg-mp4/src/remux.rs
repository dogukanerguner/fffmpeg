//! Stream-copy helper: demux a file with this crate and mux it again.
use crate::{demux::Mp4Demuxer, mux::Mp4Muxer};
use fffmpeg_core::{Demuxer, Error, Input, MediaType, Muxer, Options, Output, Result, Stream};

/// What a [`remux`] run copied.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RemuxStats {
    /// Streams written (index in the output → index in the input).
    pub streams: Vec<usize>,
    pub packets: u64,
    pub bytes: u64,
}

/// Copy every video / audio / subtitle stream (and cover art) of an MP4 / MOV input
/// into a new MP4 / MOV output without re-encoding. `mux_opts` are the muxer options
/// (`movflags`, `frag_duration`, ...).
pub fn remux(input: Input, output: Output, mux_opts: &Options) -> Result<RemuxStats> {
    let mut demuxer = Mp4Demuxer::new(input, &Options::new())?;
    let mut muxer = Mp4Muxer::new(output, mux_opts)?;
    let mut map: Vec<Option<usize>> = Vec::new();
    let mut out_streams: Vec<Stream> = Vec::new();
    let mut stats = RemuxStats::default();
    for st in demuxer.streams() {
        let keep = matches!(st.media_type(), MediaType::Video | MediaType::Audio | MediaType::Subtitle)
            && st.params.codec_id != fffmpeg_core::CodecId::Unknown;
        if keep {
            map.push(Some(out_streams.len()));
            stats.streams.push(st.index);
            let mut s = st.clone();
            s.index = out_streams.len();
            out_streams.push(s);
        } else {
            map.push(None);
        }
    }
    muxer.set_chapters(demuxer.chapters());
    muxer.write_header(&out_streams, demuxer.metadata())?;
    loop {
        let mut pkt = match demuxer.read_packet() {
            Ok(p) => p,
            Err(Error::Eof) => break,
            Err(e) => return Err(e),
        };
        let Some(out_index) = map.get(pkt.stream_index).copied().flatten() else { continue };
        pkt.stream_index = out_index;
        stats.packets += 1;
        stats.bytes += pkt.data.len() as u64;
        muxer.write_packet(&pkt)?;
    }
    muxer.write_trailer()?;
    Ok(stats)
}
