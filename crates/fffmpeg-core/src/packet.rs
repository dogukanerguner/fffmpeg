//! Compressed data units and stream descriptions.
use crate::codec_id::{CodecId, MediaType};
use crate::options::Metadata;
use crate::pixfmt::{ColorInfo, PixelFormat};
use crate::rational::{rescale, Rational};
use crate::sample::SampleFormat;

/// A chunk of compressed data belonging to one stream (usually one frame).
#[derive(Clone, Debug, Default)]
pub struct Packet {
    pub stream_index: usize,
    pub data: Vec<u8>,
    /// Raw pictures on their way from or to a file: the planes after the first, which
    /// then is all that `data` holds. Empty but between demuxers that were asked for it
    /// ([`crate::Demuxer::split_planes`]) and the decoder, and between the raw video encoder
    /// with the option `split` and the raw video muxers.
    pub rest: Vec<Vec<u8>>,
    /// Presentation timestamp in `time_base` units.
    pub pts: Option<i64>,
    /// Decode timestamp in `time_base` units.
    pub dts: Option<i64>,
    /// Duration in `time_base` units (0 = unknown).
    pub duration: i64,
    pub time_base: Rational,
    /// Keyframe / sync sample.
    pub key: bool,
    /// Byte position in the source, when known.
    pub pos: Option<u64>,
    /// Samples to drop from the end of this audio packet's decoded output (at the stream's
    /// sample rate; 48 kHz for Opus), 0 = none: Matroska `DiscardPadding`, the end padding
    /// of an MP3 LAME tag, the final granule position of an Ogg stream. `duration` is
    /// shortened as well, but a coarse time base (Matroska: 1 ms) cannot say it exactly.
    /// Construct packets with `..Default::default()` so that new fields do not break.
    pub discard_padding: u32,
    /// Samples to drop from the start (encoder priming), 0 = none. Decoders know them from
    /// the stream parameters; this is for outputs that list packets.
    pub skip_samples: u32,
    /// Needed to decode what follows, but not to be shown: a frame in front of (or behind)
    /// the part of the track that an MP4 edit list plays.
    pub discard: bool,
    /// A second coded picture beside `data`: the alpha of VP8 and VP9 in Matroska and WebM
    /// (the `BlockAdditional` with the identifier 1).
    pub alpha: Option<Vec<u8>>,
}

impl Packet {
    pub fn new(stream_index: usize, data: Vec<u8>) -> Packet {
        Packet { stream_index, data, time_base: Rational::MICROS, ..Default::default() }
    }
    /// The bytes of the payload.
    pub fn size(&self) -> usize {
        self.data.len() + self.rest.iter().map(Vec::len).sum::<usize>()
    }
    /// Rescale all timestamps to a new time base.
    pub fn rescale_ts(&mut self, to: Rational) {
        if self.time_base.den == 0 || (self.time_base.num == to.num && self.time_base.den == to.den) {
            self.time_base = to;
            return;
        }
        self.pts = self.pts.map(|t| rescale(t, self.time_base, to));
        self.dts = self.dts.map(|t| rescale(t, self.time_base, to));
        self.duration = rescale(self.duration, self.time_base, to);
        self.time_base = to;
    }
    /// dts if present, otherwise pts.
    pub fn dts_or_pts(&self) -> Option<i64> {
        self.dts.or(self.pts)
    }
    pub fn pts_or_dts(&self) -> Option<i64> {
        self.pts.or(self.dts)
    }
}

/// Everything needed to open a decoder for a stream, or describing an encoder's output.
#[derive(Clone, Debug)]
pub struct CodecParameters {
    pub media_type: MediaType,
    pub codec_id: CodecId,
    /// Container specific FourCC / tag (0 = none).
    pub codec_tag: u32,
    /// Out-of-band codec configuration (avcC, AudioSpecificConfig, STREAMINFO, ...).
    pub extradata: Vec<u8>,
    /// Bits per second, 0 if unknown.
    pub bit_rate: u64,
    pub profile: Option<i32>,
    pub level: Option<i32>,
    // ---- video ----
    pub width: usize,
    pub height: usize,
    pub pix_fmt: Option<PixelFormat>,
    /// Nominal frame rate (0/1 = unknown / variable).
    pub frame_rate: Rational,
    pub sar: Rational,
    pub color: ColorInfo,
    // ---- audio ----
    pub sample_rate: u32,
    pub channels: u16,
    /// Speaker positions as an ffmpeg channel mask; 0 = the default layout of `channels`.
    pub channel_mask: u64,
    pub sample_fmt: Option<SampleFormat>,
    /// Bits per coded sample (PCM depth, FLAC depth, ...), 0 if not applicable.
    pub bits_per_sample: u32,
    /// Bytes per block for block based audio (WAV nBlockAlign), 0 if n/a.
    pub block_align: u32,
    /// Samples per packet for fixed-frame codecs, 0 if variable / unknown.
    pub frame_size: u32,
    /// Samples to discard at the start of the decoded stream (encoder delay).
    pub initial_padding: u32,
    /// How the source signalled `initial_padding` (and a shortened last packet).
    pub padding_source: PaddingSource,
    /// Order of the fields as Matroska's `FieldOrder` and QuickTime's `fiel` number it: 1 top
    /// field first, 6 bottom, 9 top stored and bottom shown first, 14 the reverse; 0 progressive
    /// or not known.
    pub field_order: u8,
    /// The demuxer saw B pictures in an MPEG-4 stream (whose header need not tell).
    pub b_pictures: bool,
    /// What the container, or the pictures an encoder gets, say of the screen they are made for.
    pub hdr: Hdr,
}

/// What a stream says of its brightness and of the screen it was made on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Hdr {
    pub mastering: Option<Mastering>,
    /// The brightest sample, and the average of the brightest picture (cd/m2).
    pub light: Option<(u16, u16)>,
    /// The first five bytes of a Dolby Vision configuration record (no other has a meaning).
    pub dovi: Option<[u8; 5]>,
}

impl Hdr {
    /// With what `other` says in the places that are empty here.
    pub fn or(self, other: &Hdr) -> Hdr {
        Hdr {
            mastering: self.mastering.or(other.mastering),
            light: self.light.or(other.light),
            dovi: self.dovi.or(other.dovi),
        }
    }

    /// Takes over what is in the SEI messages of an H.264 or H.265 NAL unit: `data` is without the header of
    /// the unit and without escapes.
    pub fn messages(&mut self, data: &[u8]) {
        let mut at = 0;
        while at + 2 < data.len() {
            let mut value = || {
                let mut v = 0;
                while data.get(at) == Some(&255) {
                    v += 255;
                    at += 1;
                }
                v += *data.get(at).unwrap_or(&0) as usize;
                at += 1;
                v
            };
            let (kind, size) = (value(), value());
            let Some(body) = data.get(at..at + size) else { return };
            self.sei(kind, body);
            at += size;
        }
    }

    /// Takes over an SEI message of H.264 or H.265. False: not one of these.
    pub fn sei(&mut self, kind: usize, body: &[u8]) -> bool {
        match (kind, body) {
            (137, _) => self.mastering = Mastering::parse(body).or(self.mastering),
            (144, [a, b, c, d, ..]) => self.light = Some((u16::from_be_bytes([*a, *b]), u16::from_be_bytes([*c, *d]))),
            _ => return false,
        }
        true
    }
}

/// The colours and the brightness of the screen a video was made on (SMPTE ST 2086), in the units and
/// the order of H.265: green, blue, red and white as (x, y) in steps of 0.00002, light in 0.0001 cd/m2.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Mastering {
    pub primaries: [(u16, u16); 3],
    pub white: (u16, u16),
    pub max: u32,
    pub min: u32,
}

impl Mastering {
    /// The payload of the SEI message, which is that of the MP4 box `mdcv` too.
    pub fn bytes(&self) -> Vec<u8> {
        let points = self.primaries.iter().chain([&self.white]);
        let mut p: Vec<u8> = points.flat_map(|(x, y)| [x.to_be_bytes(), y.to_be_bytes()]).flatten().collect();
        p.extend(self.max.to_be_bytes());
        p.extend(self.min.to_be_bytes());
        p
    }

    pub fn parse(b: &[u8]) -> Option<Mastering> {
        let b = b.get(..24)?;
        let point = |i: usize| (u16::from_be_bytes([b[i], b[i + 1]]), u16::from_be_bytes([b[i + 2], b[i + 3]]));
        let light = |i: usize| u32::from_be_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]);
        Some(Mastering { primaries: [point(0), point(4), point(8)], white: point(12), max: light(16), min: light(20) })
    }
}

/// Where the encoder delay of a stream is stored. Decoders do not care (they drop
/// `initial_padding` samples either way); muxers do when a stream is copied: ffmpeg only
/// writes codec level delay elements (Matroska `CodecDelay`) for [`PaddingSource::Codec`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PaddingSource {
    /// A property of the coded stream: an encoder's delay, the Opus pre-skip, Matroska
    /// `CodecDelay`.
    #[default]
    Codec,
    /// An MP4 edit list: the priming packets have negative timestamps and the last packet
    /// a shortened duration; nothing else says so.
    EditList,
    /// Per-file gapless information of an elementary stream (the Xing/LAME header of an
    /// MP3 file): the first packet starts at 0 and the stream start time is the delay.
    FrameHeader,
}

impl CodecParameters {
    pub fn new(codec_id: CodecId) -> CodecParameters {
        CodecParameters {
            media_type: codec_id.media_type(),
            codec_id,
            codec_tag: 0,
            extradata: Vec::new(),
            bit_rate: 0,
            profile: None,
            level: None,
            width: 0,
            height: 0,
            pix_fmt: None,
            frame_rate: Rational::ZERO,
            sar: Rational::new(1, 1),
            color: ColorInfo::UNSPECIFIED,
            sample_rate: 0,
            channels: 0,
            channel_mask: 0,
            sample_fmt: None,
            bits_per_sample: 0,
            block_align: 0,
            frame_size: 0,
            initial_padding: 0,
            padding_source: PaddingSource::Codec,
            field_order: 0,
            b_pictures: false,
            hdr: Hdr::default(),
        }
    }
    pub fn video(codec_id: CodecId, width: usize, height: usize, pix_fmt: PixelFormat) -> CodecParameters {
        let mut p = CodecParameters::new(codec_id);
        p.media_type = MediaType::Video;
        p.width = width;
        p.height = height;
        p.pix_fmt = Some(pix_fmt);
        p
    }
    pub fn audio(codec_id: CodecId, sample_rate: u32, channels: u16, sample_fmt: SampleFormat) -> CodecParameters {
        let mut p = CodecParameters::new(codec_id);
        p.media_type = MediaType::Audio;
        p.sample_rate = sample_rate;
        p.channels = channels;
        p.sample_fmt = Some(sample_fmt);
        p
    }
    pub fn is_video(&self) -> bool {
        self.media_type == MediaType::Video
    }
    pub fn is_audio(&self) -> bool {
        self.media_type == MediaType::Audio
    }
}

/// Stream disposition flags.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Disposition {
    pub default: bool,
    pub forced: bool,
    /// Cover art / single attached picture.
    pub attached_pic: bool,
    /// The flags without a field of their own: bit `n` stands for `Disposition::NAMES[n]`.
    pub other: u32,
}

impl Disposition {
    /// ffmpeg's names of the dispositions, in the order ffprobe lists them.
    pub const NAMES: [&'static str; 19] = [
        "default",
        "dub",
        "original",
        "comment",
        "lyrics",
        "karaoke",
        "forced",
        "hearing_impaired",
        "visual_impaired",
        "clean_effects",
        "attached_pic",
        "timed_thumbnails",
        "non_diegetic",
        "captions",
        "descriptions",
        "metadata",
        "dependent",
        "still_image",
        "multilayer",
    ];

    /// Set or clear a flag by its name. False: there is no such flag.
    pub fn set(&mut self, name: &str, on: bool) -> bool {
        match name {
            "default" => self.default = on,
            "forced" => self.forced = on,
            "attached_pic" => self.attached_pic = on,
            _ => {
                let Some(bit) = Self::NAMES.iter().position(|n| *n == name) else { return false };
                self.other = if on { self.other | 1 << bit } else { self.other & !(1 << bit) };
            }
        }
        true
    }

    pub fn has(&self, name: &str) -> bool {
        match name {
            "default" => self.default,
            "forced" => self.forced,
            "attached_pic" => self.attached_pic,
            _ => Self::NAMES.iter().position(|n| *n == name).is_some_and(|bit| self.other >> bit & 1 != 0),
        }
    }

    /// The names of the flags that are set.
    pub fn names(&self) -> impl Iterator<Item = &'static str> + '_ {
        Self::NAMES.into_iter().filter(|n| self.has(n))
    }
}

/// One elementary stream of a container.
#[derive(Clone, Debug)]
pub struct Stream {
    pub index: usize,
    /// Container level stream id (track id, PID, ...).
    pub id: u64,
    pub params: CodecParameters,
    /// Unit of packet timestamps for this stream.
    pub time_base: Rational,
    /// First timestamp in `time_base` units.
    pub start_time: Option<i64>,
    /// Duration in `time_base` units.
    pub duration: Option<i64>,
    pub nb_frames: Option<u64>,
    /// The slowest frame rate with a tick for every frame, where it is not the average one
    /// (`params.frame_rate`); see [`crate::rate`].
    pub base_rate: Option<Rational>,
    pub metadata: Metadata,
    pub disposition: Disposition,
    /// Samples at the edges of every picture that the container says not to show: top,
    /// bottom, left, right.
    pub crop: [usize; 4],
    pub attached: Attached,
    /// The frame rate that the pictures themselves name, for streams without a container.
    pub told_rate: Option<Rational>,
}

/// What a still picture (HEIC, AVIF) brings along.
#[derive(Clone, Copy, Debug, Default)]
pub struct Attached {
    /// Bytes of the ICC profile and of the EXIF metadata, 0 for none.
    pub icc: usize,
    pub exif: usize,
    /// The brightest sample, and the average of the brightest picture (cd/m²).
    pub light: Option<(u16, u16)>,
}

/// Streams whose pictures are the tiles of one (HEIC and AVIF).
#[derive(Clone, Debug)]
pub struct TileGrid {
    pub id: u64,
    /// The picture: the upper left part of the tiles put together.
    pub width: usize,
    pub height: usize,
    pub coded_width: usize,
    pub coded_height: usize,
    /// Stream, and the place of its upper left corner.
    pub tiles: Vec<(usize, usize, usize)>,
    /// The picture of the file that is meant to be shown.
    pub default: bool,
    pub orientation: crate::Orientation,
    /// As [`Stream::crop`], of the whole picture.
    pub crop: [usize; 4],
    pub attached: Attached,
}

impl Stream {
    pub fn new(index: usize, params: CodecParameters, time_base: Rational) -> Stream {
        Stream {
            index,
            id: index as u64,
            params,
            time_base,
            start_time: None,
            duration: None,
            nb_frames: None,
            base_rate: None,
            metadata: Metadata::new(),
            disposition: Disposition::default(),
            crop: [0; 4],
            attached: Attached::default(),
            told_rate: None,
        }
    }
    pub fn media_type(&self) -> MediaType {
        self.params.media_type
    }
    /// The frame rate that filters and encoders of this stream count in.
    pub fn clock_rate(&self) -> Rational {
        crate::rate::clock_rate(self.base_rate.unwrap_or(Rational::ZERO), self.params.frame_rate)
    }
    pub fn duration_secs(&self) -> Option<f64> {
        self.duration.map(|d| d as f64 * self.time_base.as_f64())
    }
    pub fn language(&self) -> Option<&str> {
        self.metadata.get_ci("language")
    }
}
