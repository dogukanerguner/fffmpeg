//! Raw video codec, YUV4MPEG2 and raw video containers.
use fffmpeg_core::{CodecDesc, CodecId, FormatDesc, Registry};

pub mod rawvideo;
pub mod y4m;

/// Register everything this crate provides.
pub fn register(reg: &mut Registry) {
    reg.add_codec(CodecDesc {
        decoder: Some(rawvideo::make_decoder),
        encoder: Some(rawvideo::make_encoder),
        ..CodecDesc::new(CodecId::RawVideo, "rawvideo", "raw video")
    });
    reg.add_format(FormatDesc {
        extensions: &["yuv", "rgb", "raw"],
        demuxer: Some(rawvideo::open),
        muxer: Some(rawvideo::create),
        default_video: CodecId::RawVideo,
        // like ffmpeg's: the packets of one stream as they are, whatever the codec
        // (`-vcodec png -f rawvideo out.png` is a common way to write one picture)
        codecs: &[],
        ..FormatDesc::new("rawvideo", "raw video")
    });
    reg.add_format(FormatDesc {
        aliases: &["y4m", "yuv4mpeg"],
        extensions: &["y4m"],
        probe: Some(y4m::probe),
        demuxer: Some(y4m::open),
        muxer: Some(y4m::create),
        default_video: CodecId::RawVideo,
        codecs: &[CodecId::RawVideo],
        ..FormatDesc::new("yuv4mpegpipe", "YUV4MPEG pipe")
    });
}
