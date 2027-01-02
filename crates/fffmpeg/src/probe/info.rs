//! Stream analysis: what ffmpeg's `avformat_find_stream_info` knows about a file, in the
//! terms ffprobe prints. Works from the demuxer's streams, the first packets of the file and,
//! where a demuxer does not carry a detail, the file itself.
use super::h264;
use fffmpeg_core::registry::FormatDesc;
use fffmpeg_core::traits::Demuxer;
use fffmpeg_core::{CodecId, ColorRange, MediaType, Packet, Rational, Stream};

/// Dispositions in ffprobe's order.
pub const DISPOSITIONS: [&str; 19] = fffmpeg_core::Disposition::NAMES;

pub const DISP_DEFAULT: u32 = 1 << 0;
pub const DISP_FORCED: u32 = 1 << 6;
pub const DISP_ATTACHED_PIC: u32 = 1 << 10;

#[derive(Clone, Debug, PartialEq)]
pub enum SideData {
    /// 3x3 matrix in 16.16 / 2.30 fixed point.
    DisplayMatrix([i32; 9]),
    /// Bytes of an ICC profile.
    Icc(usize),
    /// Bytes of EXIF metadata.
    Exif(usize),
    /// Samples not to be shown: top, bottom, left, right.
    Cropping([usize; 4]),
    /// `MaxCLL`, `MaxFALL`.
    Light(u16, u16),
    /// The screen a video was made on; whether its numbers are reduced fractions.
    Mastering(fffmpeg_core::Mastering, bool),
    Dovi([u8; 5]),
    /// The buffer of the decoder: most bit/s (0: not said), bits.
    BitRates(i64, i64),
    /// Any other side data: only its type is known.
    Other(String),
}

/// Version (2), profile, level, the flags of the metadata, enhancement and base layer, compatibility
/// and compression of a Dolby Vision configuration record.
pub fn dovi(d: &[u8; 5]) -> [u8; 9] {
    let level = (d[2] & 1) << 5 | d[3] >> 3;
    [d[0], d[1], d[2] >> 1, level, d[3] >> 2 & 1, d[3] >> 1 & 1, d[3] & 1, d[4] >> 4, d[4] >> 2 & 3]
}

#[derive(Clone, Debug)]
pub struct StreamInfo {
    pub index: usize,
    pub codec_id: CodecId,
    pub media: MediaType,
    pub codec_name: String,
    pub codec_long_name: String,
    pub profile: Option<String>,
    pub codec_tag: u32,
    pub mime: Option<String>,
    pub width: usize,
    pub height: usize,
    pub coded_width: usize,
    pub coded_height: usize,
    pub has_b_frames: i64,
    /// Sample aspect ratio of the codec (not reduced), when the bitstream has one.
    pub codec_sar: Option<(i64, i64)>,
    /// Sample aspect ratio of the container.
    pub stream_sar: Option<(i64, i64)>,
    pub pix_fmt: Option<String>,
    pub level: i64,
    pub color_range: Option<&'static str>,
    pub color_space: Option<&'static str>,
    pub color_transfer: Option<&'static str>,
    pub color_primaries: Option<&'static str>,
    pub chroma_location: Option<&'static str>,
    pub field_order: Option<&'static str>,
    /// Colour range and space of the decoded frames where they differ from the stream's.
    pub frame_color: Option<(&'static str, &'static str)>,
    /// Size of a packet as ffmpeg's demuxer makes it, when it is not the payload's.
    pub packet_size: Option<usize>,
    /// Bytes of one sample of all channels when packets hold PCM in another form than ours.
    pub sample_bytes: usize,
    /// The demuxer marks no packet as a key frame.
    pub no_key_flag: bool,
    /// Reference frames, printed once the stream has been decoded.
    pub refs: i64,
    pub sample_fmt: Option<&'static str>,
    pub sample_rate: u32,
    pub channels: u16,
    pub channel_layout: Option<String>,
    pub bits_per_sample: i64,
    pub initial_padding: i64,
    pub private: Vec<(&'static str, String)>,
    pub id: Option<u64>,
    pub r_frame_rate: Rational,
    /// The demuxer has found the base rate.
    pub base_known: bool,
    /// Not even the kind of the stream is known.
    pub untyped: bool,
    pub avg_frame_rate: Rational,
    pub time_base: Rational,
    pub start_pts: Option<i64>,
    pub duration_ts: Option<i64>,
    pub bit_rate: Option<i64>,
    pub bits_per_raw_sample: Option<i64>,
    pub nb_frames: Option<i64>,
    pub extradata_size: usize,
    pub disposition: u32,
    pub tags: Vec<(String, String)>,
    pub side_data: Vec<SideData>,
    /// Name of ffmpeg's decoder when it differs from the codec name (`mp3float`).
    pub decoder_name: &'static str,
    /// Coded size once frames were decoded (H.264: whole macroblocks).
    pub decoded_size: Option<(usize, usize)>,
    pub nb_read_frames: Option<u64>,
    pub nb_read_packets: Option<u64>,
    /// The codec configuration as ffmpeg holds it (`-show_data`).
    pub extradata: Vec<u8>,
    /// Samples the decoder drops at the start of the stream (`Skip Samples`).
    pub start_skip: i64,
    /// Where the audio ends, in `time_base` units, when the container trims the last frame.
    pub audio_end: Option<i64>,
    /// The last packet says how many samples to drop.
    pub discard_at_end: bool,
    /// Samples the container says to drop from the end (Matroska DiscardPadding), exactly.
    pub end_discard: Option<i64>,
    /// ... and its duration covers only the samples that stay.
    pub trim_last_duration: bool,
    /// Samples per frame when fixed (0 = from the packet).
    pub frame_samples: i64,
    /// A stream ffmpeg lists and our demuxer does not deliver.
    pub hidden: bool,
    /// A stream of an output: the quantizer range is part of its line.
    pub output: bool,
}

impl StreamInfo {
    /// A data stream ffmpeg lists and our demuxer does not deliver.
    pub fn data(index: usize, format: &FormatDesc) -> StreamInfo {
        let par = fffmpeg_core::CodecParameters::new(CodecId::BinData);
        let st = Stream::new(index, par, Rational::new(1, 1000));
        let mut info = base_info(&st, format, true);
        info.disposition = 0;
        info.hidden = true;
        info
    }
    /// The aspect ratio ffprobe prints: the container's, else the codec's, reduced.
    pub fn sar(&self) -> Option<(i64, i64)> {
        let (n, d) = self.stream_sar.or(self.codec_sar)?;
        if n <= 0 || d <= 0 {
            return None;
        }
        let r = Rational::new(n, d).reduced();
        Some((r.num, r.den))
    }
    pub fn dar(&self) -> Option<(i64, i64)> {
        let (n, d) = self.sar()?;
        if self.height == 0 {
            return None;
        }
        let r = Rational::new(self.width as i64 * n, self.height as i64 * d).reduced();
        Some((r.num, r.den))
    }
    pub fn start_us(&self) -> Option<i64> {
        self.start_pts.map(|t| rescale_near(t, self.time_base))
    }
}

#[derive(Clone, Debug, Default)]
pub struct FormatInfo {
    pub filename: String,
    pub nb_streams: usize,
    pub nb_programs: usize,
    pub format_name: String,
    pub format_long_name: String,
    /// Microseconds.
    pub start_time: Option<i64>,
    pub duration: Option<i64>,
    pub size: Option<u64>,
    pub bit_rate: Option<i64>,
    pub probe_score: i64,
    pub tags: Vec<(String, String)>,
    /// Stream ids are meaningful in this container (`[0x1]`).
    pub show_ids: bool,
    /// `bit_rate` is final even when it is unknown.
    pub bit_rate_fixed: bool,
}

#[derive(Clone, Debug, Default)]
pub struct ProgramInfo {
    pub id: i64,
    pub num: i64,
    pub pmt_pid: i64,
    pub pcr_pid: i64,
    pub tags: Vec<(String, String)>,
    pub streams: Vec<usize>,
}

#[derive(Clone, Debug)]
pub struct ChapterInfo {
    pub id: i64,
    pub time_base: Rational,
    pub start: i64,
    pub end: i64,
    pub tags: Vec<(String, String)>,
}

#[derive(Clone, Debug, Default)]
pub struct Media {
    /// What ffmpeg's demuxer says while it analyzes the file.
    pub warnings: Vec<(u8, String)>,
    pub format: FormatInfo,
    pub streams: Vec<StreamInfo>,
    pub programs: Vec<ProgramInfo>,
    pub groups: Vec<GroupInfo>,
    pub chapters: Vec<ChapterInfo>,
}

/// Tiles that make one picture, as a stream of their own.
#[derive(Clone, Debug)]
pub struct GroupInfo {
    pub grid: fffmpeg_core::TileGrid,
    pub side_data: Vec<SideData>,
}

impl GroupInfo {
    fn new(grid: &fffmpeg_core::TileGrid) -> GroupInfo {
        let mut md = fffmpeg_core::Metadata::new();
        grid.orientation.store(&mut md);
        let mut side_data = Vec::new();
        if grid.attached.exif > 0 {
            side_data.push(SideData::Exif(grid.attached.exif));
        }
        if md.get("rotate").is_some() {
            side_data.push(SideData::DisplayMatrix(grid.orientation.matrix()));
        }
        if grid.attached.icc > 0 {
            side_data.push(SideData::Icc(grid.attached.icc));
        }
        GroupInfo { grid: grid.clone(), side_data }
    }
    /// The streams, each once, in the order of their first use.
    pub fn streams(&self) -> Vec<usize> {
        let mut all = Vec::new();
        for (s, _, _) in &self.grid.tiles {
            if !all.contains(s) {
                all.push(*s);
            }
        }
        all
    }
}

impl StreamInfo {
    /// `video`, `audio`, ...
    pub fn kind(&self) -> &'static str {
        if self.untyped {
            "unknown"
        } else {
            self.media.name()
        }
    }
}

/// Rotation in degrees of a display matrix (counter-clockwise positive), NaN when singular.
pub fn display_rotation(m: &[i32; 9]) -> f64 {
    let fp = |v: i32| v as f64 / 65536.0;
    let s0 = fp(m[0]).hypot(fp(m[3]));
    let s1 = fp(m[1]).hypot(fp(m[4]));
    if s0 == 0.0 || s1 == 0.0 {
        return f64::NAN;
    }
    -(fp(m[1]) / s1).atan2(fp(m[0]) / s0).to_degrees()
}

/// The text ffprobe prints for a display matrix.
pub fn display_matrix_text(m: &[i32; 9]) -> String {
    let mut s = String::from("\n");
    for row in 0..3 {
        s.push_str(&format!("{row:08x}:  {:11} {:11} {:11}\n", m[row * 3], m[row * 3 + 1], m[row * 3 + 2]));
    }
    s
}

/// Round to nearest microsecond, halves away from zero, like `av_rescale_q`.
pub fn rescale_near(ts: i64, tb: Rational) -> i64 {
    if tb.den == 0 {
        return 0;
    }
    let num = ts as i128 * tb.num as i128 * 1_000_000;
    let den = tb.den as i128;
    let half = den / 2;
    (if num >= 0 { (num + half) / den } else { -((-num + half) / den) }) as i64
}

/// ffmpeg's name, long name, id flag and probe score for one of our demuxers.
fn ff_format(desc: &FormatDesc, url: &str, first: Option<CodecId>) -> (String, String, bool, i64) {
    let ext = fffmpeg_core::registry::extension_of(url);
    let (name, long, ids, score): (&str, &str, bool, i64) = match desc.name {
        "mp4" | "mov" => ("mov,mp4,m4a,3gp,3g2,mj2", "QuickTime / MOV", true, 100),
        "matroska" | "webm" => ("matroska,webm", "Matroska / WebM", false, 100),
        "mpegts" => ("mpegts", desc.long_name, true, 50),
        "mpeg" => ("mpeg", desc.long_name, true, 26),
        "wav" => ("wav", desc.long_name, false, 99),
        "mp3" => ("mp3", desc.long_name, false, 51),
        "aac" => ("aac", desc.long_name, false, 51),
        "h264" | "hevc" | "ac3" | "eac3" | "m4v" | "mpegvideo" | "mjpeg" => (desc.name, desc.long_name, false, 51),
        "image2" => {
            // A single still image is read by ffmpeg's per-codec pipe demuxers, except JPEG.
            let pattern = url.contains('%') || url.contains('*') || url.contains('?');
            let pipe = match first {
                _ if pattern => None,
                Some(CodecId::Png) if ext == "png" || ext.is_empty() => Some(("png_pipe", "piped png sequence")),
                Some(CodecId::Mjpeg) if ext.is_empty() => Some(("jpeg_pipe", "piped jpeg sequence")),
                Some(CodecId::Bmp) => Some(("bmp_pipe", "piped bmp sequence")),
                Some(CodecId::WebP) => Some(("webp_pipe", "piped webp sequence")),
                Some(CodecId::Tiff) => Some(("tiff_pipe", "piped tiff sequence")),
                Some(CodecId::Ppm) => Some(("ppm_pipe", "piped ppm sequence")),
                Some(CodecId::Pgm) => Some(("pgm_pipe", "piped pgm sequence")),
                Some(CodecId::Pbm) => Some(("pbm_pipe", "piped pbm sequence")),
                Some(CodecId::Pam) => Some(("pam_pipe", "piped pam sequence")),
                Some(CodecId::Qoi) => Some(("qoi_pipe", "piped qoi sequence")),
                _ => None,
            };
            match pipe {
                Some(("jpeg_pipe", l)) => ("jpeg_pipe", l, false, 26),
                Some((n, l)) => (n, l, false, 99),
                None => ("image2", "image2 sequence", false, 50),
            }
        }
        "lavfi" => ("lavfi", "Libavfilter virtual input device", false, 100),
        "ivf" => ("ivf", desc.long_name, false, 98),
        "sbc" | "g722" => (desc.name, desc.long_name, false, 50),
        other => (other, desc.long_name, false, 100),
    };
    (name.to_string(), long.to_string(), ids, score)
}

/// The packets of a file ffmpeg looks at while it analyzes it, read through a second
/// demuxer: the first of every stream, and for small files of some containers all of them.
#[derive(Default)]
pub struct Scan {
    /// The whole file was read.
    pub full: bool,
    /// First packet of every stream.
    pub first: Vec<Option<Packet>>,
    /// Smallest pts among the scanned packets of every stream.
    pub min_pts: Vec<Option<i64>>,
    /// Largest number of later-decoded frames shown before an earlier-decoded one.
    pub reorder: Vec<i64>,
    pub packets: Vec<u64>,
    /// Sum of the sizes of the scanned packets of every stream.
    pub bytes: Vec<u64>,
    /// Sum of their durations.
    pub duration: Vec<i64>,
    /// Largest pts + duration.
    pub end: Vec<Option<i64>>,
    /// The same among the packets that start at a new position in the file.
    pub end_at_pos: Vec<Option<i64>>,
    /// Running average of the bit rate of the AAC frames, as ffmpeg's parser keeps it,
    /// after the first 50 frames and after all scanned frames.
    pub aac_rate_50: Vec<i64>,
    pub aac_rate: Vec<i64>,
    /// Greatest common divisor of the steps between decode timestamps (0: fewer than two).
    pub dts_step: Vec<i64>,
}

const SCAN_PACKETS_PER_STREAM: u64 = 12;
const SCAN_PACKETS: usize = 600;
/// Files up to this size are read whole where ffmpeg's numbers depend on every packet.
const FULL_SCAN_BYTES: u64 = 48 << 20;

fn scan(url: &str, format: &FormatDesc, streams: &[Stream], options: &fffmpeg_core::Options) -> Option<Scan> {
    let n = streams.len();
    let path = std::path::Path::new(url.strip_prefix("file:").unwrap_or(url));
    if n == 0 || !path.is_file() {
        return None;
    }
    let size = std::fs::metadata(path).map_or(u64::MAX, |m| m.len());
    let full = matches!(format.name, "mpegts" | "avi") && size <= FULL_SCAN_BYTES;
    let per_stream = match format.name {
        "aac" | "mpegts" => 64,
        _ => SCAN_PACKETS_PER_STREAM,
    };
    let (_, mut d) = crate::pipeline::open_demuxer(crate::registry(), url, Some(format.name), options).ok()?;
    let mut s = Scan {
        full,
        first: vec![None; n],
        min_pts: vec![None; n],
        reorder: vec![0; n],
        packets: vec![0; n],
        bytes: vec![0; n],
        duration: vec![0; n],
        end: vec![None; n],
        end_at_pos: vec![None; n],
        aac_rate_50: vec![0; n],
        aac_rate: vec![0; n],
        dts_step: vec![0; n],
    };
    let mut last_dts: Vec<Option<i64>> = vec![None; n];
    let mut seen: Vec<Vec<i64>> = vec![Vec::new(); n];
    let mut last_pos: Vec<Option<u64>> = vec![None; n];
    let mut count = 0usize;
    loop {
        if !full && (count >= SCAN_PACKETS * per_stream as usize / 12 || s.packets.iter().all(|c| *c >= per_stream)) {
            break;
        }
        count += 1;
        let p = match d.read_packet() {
            Ok(p) => p,
            Err(fffmpeg_core::Error::Again) => continue,
            Err(_) => break,
        };
        let i = p.stream_index;
        if i >= n {
            continue;
        }
        if let Some(dts) = p.dts.or(p.pts) {
            if let Some(step) = last_dts[i].map(|l| (dts - l).abs()).filter(|d| *d > 0) {
                let (mut a, mut b) = (s.dts_step[i], step);
                while b != 0 {
                    (a, b) = (b, a % b);
                }
                s.dts_step[i] = a;
            }
            last_dts[i] = Some(dts);
        }
        s.packets[i] += 1;
        s.bytes[i] += p.data.len() as u64;
        s.duration[i] += p.duration.max(0);
        if streams[i].params.codec_id == CodecId::Aac && streams[i].params.sample_rate > 0 {
            let adts = if p.data.len() > 2 && p.data[0] == 0xff && p.data[1] & 0xf0 == 0xf0 { 0 } else { 7 };
            let bits = (p.data.len() as i64 + adts) * 8 * streams[i].params.sample_rate as i64 / 1024;
            s.aac_rate[i] += (bits - s.aac_rate[i]) / s.packets[i] as i64;
            if s.packets[i] <= 50 {
                s.aac_rate_50[i] = s.aac_rate[i];
            }
        }
        if let Some(pts) = p.pts {
            if s.min_pts[i].is_none_or(|m| pts < m) {
                s.min_pts[i] = Some(pts);
            }
            let end = pts + p.duration.max(0);
            if s.end[i].is_none_or(|m| end > m) {
                s.end[i] = Some(end);
            }
            if p.pos.is_some() && p.pos != last_pos[i] && s.end_at_pos[i].is_none_or(|m| end > m) {
                s.end_at_pos[i] = Some(end);
            }
            if seen[i].len() < 64 {
                // frames decoded before this one but shown after it
                let later = seen[i].iter().filter(|t| **t > pts).count() as i64;
                s.reorder[i] = s.reorder[i].max(later);
                seen[i].push(pts);
            }
        }
        last_pos[i] = p.pos;
        if s.first[i].is_none() {
            s.first[i] = Some(p);
        }
    }
    Some(s)
}

fn color_name(table: &[(u32, &'static str)], v: u32) -> Option<&'static str> {
    table.iter().find(|(k, _)| *k == v).map(|(_, n)| *n)
}

const PRIMARIES: [(u32, &str); 12] = [
    (1, "bt709"),
    (4, "bt470m"),
    (5, "bt470bg"),
    (6, "smpte170m"),
    (7, "smpte240m"),
    (8, "film"),
    (9, "bt2020"),
    (10, "smpte428"),
    (11, "smpte431"),
    (12, "smpte432"),
    (22, "ebu3213"),
    (0, "reserved"),
];
const TRANSFERS: [(u32, &str); 17] = [
    (1, "bt709"),
    (4, "gamma22"),
    (5, "gamma28"),
    (6, "smpte170m"),
    (7, "smpte240m"),
    (8, "linear"),
    (9, "log100"),
    (10, "log316"),
    (11, "iec61966-2-4"),
    (12, "bt1361e"),
    (13, "iec61966-2-1"),
    (14, "bt2020-10"),
    (15, "bt2020-12"),
    (16, "smpte2084"),
    (17, "smpte428"),
    (18, "arib-std-b67"),
    (0, "reserved"),
];
const MATRICES: [(u32, &str); 14] = [
    (0, "gbr"),
    (1, "bt709"),
    (4, "fcc"),
    (5, "bt470bg"),
    (6, "smpte170m"),
    (7, "smpte240m"),
    (8, "ycgco"),
    (9, "bt2020nc"),
    (10, "bt2020c"),
    (11, "smpte2085"),
    (12, "chroma-derived-nc"),
    (13, "chroma-derived-c"),
    (14, "ictcp"),
    (3, "reserved"),
];
const CHROMA_LOCATIONS: [&str; 7] = ["unspecified", "left", "center", "topleft", "top", "bottomleft", "bottom"];

/// ffmpeg's default layout name for a channel count.
pub fn default_layout(channels: u16) -> String {
    match channels {
        1 => "mono".into(),
        2 => "stereo".into(),
        3 => "2.1".into(),
        4 => "4.0".into(),
        5 => "5.0".into(),
        6 => "5.1".into(),
        7 => "6.1".into(),
        8 => "7.1".into(),
        n => format!("{n} channels"),
    }
}

fn sample_fmt_of(s: &Stream) -> Option<&'static str> {
    use CodecId::*;
    let p = &s.params;
    Some(match p.codec_id {
        Aac | Mp3 | Mp1 | Opus | Vorbis | Ac3 | Eac3 | Dts | Wmav1 | Wmav2 => "fltp",
        Mp2 => "s16p",
        WavPack => match p.sample_fmt {
            Some(fffmpeg_core::SampleFormat::F32) => "fltp",
            _ if p.bits_per_sample > 16 => "s32p",
            _ => "s16p",
        },
        Sbc => "s16p",
        Flac | TrueHd => {
            if p.bits_per_sample > 16 {
                "s32"
            } else {
                "s16"
            }
        }
        Alac => {
            if p.bits_per_sample > 16 {
                "s32p"
            } else {
                "s16p"
            }
        }
        PcmU8 => "u8",
        PcmS8 | PcmS16le | PcmS16be | PcmU16le | PcmU16be | PcmAlaw | PcmMulaw | AdpcmMs | AdpcmG722 | Gsm | Speex => {
            "s16"
        }
        AdpcmImaWav | AdpcmImaQt => "s16p",
        PcmS24le | PcmS24be | PcmS32le | PcmS32be | PcmU24le | PcmU24be | PcmU32le | PcmU32be => "s32",
        PcmF32le | PcmF32be | AmrNb | AmrWb => "flt",
        PcmF64le | PcmF64be => "dbl",
        _ => return p.sample_fmt.map(|f| f.name()),
    })
}

fn aac_profile(profile: i32) -> Option<(&'static str, u32)> {
    Some(match profile {
        0 => ("Main", 1),
        1 => ("LC", 2),
        2 => ("SSR", 3),
        3 => ("LTP", 4),
        4 => ("HE-AAC", 5),
        28 => ("HE-AACv2", 29),
        22 => ("LD", 23),
        38 => ("ELD", 39),
        _ => return None,
    })
}

/// Fills the codec level details of a video stream from its headers.
fn video_details(info: &mut StreamInfo, s: &Stream, first: Option<&Packet>, scan_reorder: i64) {
    let p = &s.params;
    let data: &[u8] = first.map(|f| f.data.as_slice()).unwrap_or(&[]);
    match p.codec_id {
        CodecId::H264 => h264_details(info, s, data, scan_reorder),
        CodecId::Hevc => hevc_details(info, s, data),
        #[cfg(feature = "mp4")]
        CodecId::Av1 => av1_details(info, s, data),
        CodecId::Mpeg1Video | CodecId::Mpeg2Video => mpeg12_details(info, s, data),
        #[cfg(feature = "mpeg12")]
        CodecId::Mpeg4 => mpeg4_details(info, s, data),
        CodecId::Mjpeg => mjpeg_details(info, data),
        CodecId::Png | CodecId::Apng => png_details(info, data),
        #[cfg(feature = "image")]
        CodecId::Tiff => info.codec_sar = fffmpeg_image::tiff_sar(data).map(|r| (r.num, r.den)),
        CodecId::Gif => {
            info.pix_fmt = Some("bgra".into());
            if data.len() > 12 && data.starts_with(b"GIF") && data[12] != 0 {
                info.codec_sar = Some((data[12] as i64 + 15, 64));
            }
        }
        CodecId::Vp9 => {
            if info.pix_fmt.is_none() {
                info.pix_fmt = Some("yuv420p".into());
            }
            // uncompressed header: frame marker (2), profile low, profile high
            let profile = match data.first() {
                Some(b) if b >> 6 == 2 => ((b >> 5) & 1) | (((b >> 4) & 1) << 1),
                _ => p.profile.unwrap_or(0) as u8,
            };
            info.profile = Some(format!("Profile {profile}"));
            info.field_order = Some("progressive");
            if info.color_range.is_none() {
                info.color_range = Some("tv");
            }
            info.chroma_location = Some("left");
            let depth = if profile >= 2 { 10 } else { 8 };
            let chroma = match info.pix_fmt.as_deref() {
                Some(f) if f.contains("444") => 3,
                Some(f) if f.contains("422") => 2,
                _ => 1,
            };
            info.mime = Some(format!("vp09.{profile:02}.{:02}.{depth:02}", vp9_level(p.width, p.height, p.frame_rate)));
            let _ = chroma;
        }
        CodecId::Vp8 => {
            info.pix_fmt = Some("yuv420p".into());
            info.profile = Some(format!("{}", data.first().map_or(0, |b| (b >> 1) & 7)));
            info.field_order = Some("progressive");
            info.mime = Some("vp8".into());
        }
        CodecId::RawVideo => {
            info.field_order = Some("progressive");
        }
        #[cfg(feature = "prores")]
        CodecId::ProRes => {
            if let Some(d) = fffmpeg_prores::describe(p.codec_tag, data) {
                info.pix_fmt = Some(d.pix_fmt.name().into());
                info.bits_per_raw_sample = Some(d.bits.into());
                info.profile = d.profile.map(String::from);
                info.codec_sar = info.codec_sar.or(Some((1, 1)));
                info.field_order = info.field_order.or(Some("progressive"));
                info.color_range = info.color_range.or(Some("tv"));
            }
        }
        #[cfg(feature = "ffv1")]
        CodecId::Ffv1 => {
            info.field_order = Some("progressive");
            if let Some(d) = fffmpeg_ffv1::describe(p, data) {
                info.pix_fmt = Some(d.pix_fmt.into());
                info.bits_per_raw_sample = Some(d.bits as i64);
                info.codec_sar = d.sar;
                if d.rgb {
                    info.color_range = Some("pc");
                    info.color_space = Some("gbr".into());
                }
            }
        }
        _ => {}
    }
}

/// The lowest VP9 level that fits the picture size and rate (ffmpeg's guess for `vp09.`).
fn vp9_level(w: usize, h: usize, rate: Rational) -> u32 {
    let size = (w * h) as u64;
    let fps = if rate.is_valid() && rate.num > 0 { rate.as_f64() } else { 30.0 };
    let sample_rate = (size as f64 * fps) as u64;
    const LEVELS: [(u32, u64, u64, usize); 14] = [
        (10, 829440, 36864, 512),
        (11, 2764800, 73728, 768),
        (20, 4608000, 122880, 960),
        (21, 9216000, 245760, 1344),
        (30, 20736000, 552960, 2048),
        (31, 36864000, 983040, 2752),
        (40, 83558400, 2228224, 4160),
        (41, 160432128, 2228224, 4160),
        (50, 311951360, 8912896, 8384),
        (51, 588251136, 8912896, 8384),
        (52, 1176502272, 8912896, 8384),
        (60, 1176502272, 35651584, 16832),
        (61, 2353004544, 35651584, 16832),
        (62, 4706009088, 35651584, 16832),
    ];
    for (level, max_rate, max_size, max_dim) in LEVELS {
        if sample_rate <= max_rate && size <= max_size && w.max(h) <= max_dim {
            return level;
        }
    }
    0
}

fn h264_details(info: &mut StreamInfo, s: &Stream, first: &[u8], scan_reorder: i64) {
    let p = &s.params;
    let avc = p.extradata.first() == Some(&1) && p.extradata.len() >= 7;
    let mut sps_nal: Option<Vec<u8>> = None;
    if avc {
        if let Ok(cfg) = fffmpeg_core::h26x::AvcConfig::parse(&p.extradata) {
            sps_nal = cfg.sps.first().cloned();
        }
        info.private.push(("is_avc", "true".into()));
        info.private.push(("nal_length_size", ((p.extradata[4] & 3) + 1).to_string()));
    } else {
        info.private.push(("is_avc", "false".into()));
        info.private.push(("nal_length_size", "0".into()));
        // Parameter sets travel in the stream: ffmpeg collects them as extradata, each with a
        // three byte start code and the zero bytes that follow it.
        let source = if first.is_empty() { p.extradata.as_slice() } else { first };
        let mut size = 0;
        let mut collected = Vec::new();
        let mut collect = |nal: &[u8], raw: usize| {
            collected.extend_from_slice(&[0, 0, 1]);
            collected.extend_from_slice(nal);
            collected.resize(collected.len() + raw.saturating_sub(nal.len()), 0);
        };
        for (nal, raw) in h264::annexb_raw_nals(source) {
            match nal[0] & 0x1f {
                7 => {
                    if sps_nal.is_none() {
                        sps_nal = Some(nal.to_vec());
                    }
                    size += 3 + raw;
                    collect(nal, raw);
                }
                8 => {
                    size += 3 + raw;
                    collect(nal, raw);
                }
                _ => {}
            }
        }
        if sps_nal.is_none() {
            for (nal, _) in h264::annexb_raw_nals(&p.extradata) {
                if nal[0] & 0x1f == 7 {
                    sps_nal = Some(nal.to_vec());
                    break;
                }
            }
        }
        if size > 0 {
            info.extradata_size = size;
            info.extradata = collected;
        }
    }
    info.field_order = Some("progressive");
    info.chroma_location = Some("left");
    let Some(sps) = sps_nal.and_then(|n| h264::parse_sps(&n).ok()) else {
        if let Some(l) = p.level {
            info.level = l as i64;
        }
        return;
    };
    info.profile = sps.profile_name().map(str::to_string);
    info.level = sps.level() as i64;
    info.mime = Some(format!("avc1.{:02x}{:02x}{:02x}", sps.profile_idc, sps.constraints, sps.level_idc));
    info.pix_fmt = sps.pix_fmt();
    info.bits_per_raw_sample = Some(sps.bit_depth as i64);
    info.refs = sps.refs as i64;
    if sps.width > 0 && sps.height > 0 {
        info.decoded_size = Some((sps.coded_width, sps.coded_height));
    }
    info.has_b_frames = match sps.reorder_frames {
        Some(n) => n as i64,
        None => scan_reorder,
    };
    if let Some((n, d)) = sps.sar {
        info.codec_sar = Some((n as i64, d as i64));
    }
    if let Some(full) = sps.full_range {
        info.color_range = Some(if full { "pc" } else { "tv" });
    }
    if let Some(n) = color_name(&PRIMARIES, sps.primaries) {
        info.color_primaries = Some(n);
    }
    if let Some(n) = color_name(&TRANSFERS, sps.transfer) {
        info.color_transfer = Some(n);
    }
    if let Some(n) = color_name(&MATRICES, sps.matrix) {
        info.color_space = Some(n);
    }
    // (left is what a stream with usability information means when it does not say)
    let loc = sps.chroma_loc.map_or(1, |l| l as usize + 1);
    info.chroma_location = CHROMA_LOCATIONS.get(loc).copied().filter(|_| sps.vui);
    if !sps.frame_mbs_only {
        info.field_order = Some("tt");
    }
}

/// MPEG-1 and MPEG-2 video: what the headers of the first picture say.
fn mpeg12_details(info: &mut StreamInfo, s: &Stream, first: &[u8]) {
    let mpeg2 = s.params.codec_id == CodecId::Mpeg2Video;
    info.has_b_frames = 1;
    info.color_range = info.color_range.or(Some("tv"));
    info.field_order = info.field_order.or(Some("progressive"));
    info.chroma_location = Some(match info.pix_fmt.as_deref() {
        Some("yuv420p") | None if mpeg2 => "left",
        Some("yuv420p") | None => "center",
        _ => "topleft",
    });
    (info.coded_width, info.coded_height) = (0, 0);
    // (a copy that is described before it is made has no picture yet)
    let data = if first.is_empty() { &s.params.extradata } else { first };
    let mut limits = None;
    let mut progressive = true;
    let mut at = 0;
    while let Some(i) = data[at..].windows(3).position(|w| w == [0, 0, 1]) {
        at += i + 3;
        let mut v = [0u8; 9];
        let n = (data.len() - at).min(9);
        v[..n].copy_from_slice(&data[at..at + n]);
        match (v[0], v[1] >> 4) {
            (0xb3, _) => {
                let rate = i64::from(v[5]) << 10 | i64::from(v[6]) << 2 | i64::from(v[7]) >> 6;
                let size = i64::from(v[7] & 0x1f) << 5 | i64::from(v[8]) >> 3;
                limits = Some((rate, size));
                if info.codec_sar.is_none() {
                    let sar = if mpeg2 { s.params.sar } else { fffmpeg_core::mpeg::pel_shape(v[4] >> 4) };
                    let sar = if sar.is_valid() && sar.num > 0 { sar.reduced() } else { Rational::new(1, 1) };
                    info.codec_sar = Some((sar.num, sar.den));
                }
            }
            (0xb5, 1) => {
                let profile = usize::from(v[1] & 7);
                info.profile = match (v[1] & 8 != 0, profile) {
                    (true, _) => Some("4:2:2"),
                    (_, n) => ["4:2:2", "High", "Spatially Scalable", "SNR Scalable", "Main", "Simple"].get(n).copied(),
                }
                .map(str::to_string);
                info.level = i64::from(v[2] >> 4);
                progressive = v[2] & 8 != 0;
                info.has_b_frames = i64::from(v[6] & 0x80 == 0);
                limits = limits.map(|(rate, size)| {
                    (rate | (i64::from(v[3] & 0x1f) << 7 | i64::from(v[4]) >> 1) << 18, size | i64::from(v[5]) << 10)
                });
            }
            (0xb5, 8) if !progressive && v[5] & 0x80 == 0 => {
                // interlaced; a container may have said so already, in its way
                if info.field_order == Some("progressive") {
                    info.field_order = Some(if v[4] & 0x80 != 0 { "tt" } else { "bb" });
                }
            }
            (1..=0xaf, _) => break,
            _ => {}
        }
    }
    if let Some((rate, size)) = limits {
        // (all ones: not said)
        let known = rate != 0x3ffff && rate != 0;
        info.side_data.push(SideData::BitRates(if known { rate * 400 } else { 0 }, size * 16384));
        if !mpeg2 {
            info.bit_rate = Some(rate * 400);
        }
    }
}

/// MPEG-4 part 2: the headers are in the configuration of the container, in the first packet, or
/// in both.
#[cfg(feature = "mpeg12")]
fn mpeg4_details(info: &mut StreamInfo, s: &Stream, first: &[u8]) {
    let Some(h) = fffmpeg_mpeg12::mpeg4_headers(&[&s.params.extradata, first]) else {
        info.has_b_frames = i64::from(s.params.b_pictures);
        return;
    };
    info.has_b_frames = i64::from(h.reorders || s.params.b_pictures);
    info.pix_fmt = info.pix_fmt.take().or(Some("yuv420p".into()));
    info.chroma_location = Some("left");
    if info.codec_sar.is_none() {
        info.codec_sar = Some(h.sar.map_or((1, 1), |r| (r.num, r.den)));
    }
    info.private.push(("quarter_sample", h.quarter.to_string()));
    info.private.push(("divx_packed", h.packed.to_string()));
    const PROFILES: [&str; 16] = [
        "Simple Profile",
        "Simple Scalable Profile",
        "Core Profile",
        "Main Profile",
        "N-bit Profile",
        "Scalable Texture Profile",
        "Simple Face Animation Profile",
        "Basic Animated Texture Profile",
        "Hybrid Profile",
        "Advanced Real Time Simple Profile",
        "Code Scalable Profile",
        "Advanced Coding Profile",
        "Advanced Core Profile",
        "Advanced Scalable Texture Profile",
        "Simple Studio Profile",
        "Advanced Simple Profile",
    ];
    // (two numbers that are not given to any level)
    if let Some(v) = h.profile.filter(|v| !matches!(v, 0x20 | 0x48)) {
        info.profile = Some(PROFILES[usize::from(v >> 4)].into());
        info.level = if v == 8 { 0 } else { i64::from(v & 15) };
        info.mime = Some("mp4v.20".into());
    }
}

/// HEVC: everything ffprobe shows comes from the sequence parameter set, which is in the
/// `hvcC` record of the container or, for a raw or transport stream, in the first packet.
fn hevc_details(info: &mut StreamInfo, s: &Stream, first: &[u8]) {
    use super::hevc;
    let p = &s.params;
    let config = hevc::Config::parse(&p.extradata);
    let configured = config.is_some();
    let mut nals: Vec<Vec<u8>> = match config {
        Some(cfg) => cfg.nals,
        None => h264::annexb_raw_nals(&p.extradata).into_iter().map(|(n, _)| n.to_vec()).collect(),
    };
    if !nals.iter().any(|n| hevc::nal_type(n) == hevc::NAL_SPS) {
        nals = h264::annexb_raw_nals(first).into_iter().map(|(n, _)| n.to_vec()).collect();
    }
    info.private.push(("view_ids_available", String::new()));
    info.private.push(("view_pos_available", String::new()));
    let sps = nals.iter().find(|n| hevc::nal_type(n) == hevc::NAL_SPS).and_then(|n| hevc::parse_sps(n).ok());
    let Some(sps) = sps else { return };
    info.profile = sps.profile_name().map(str::to_string);
    info.level = sps.level_idc as i64;
    info.pix_fmt = sps.pix_fmt();
    info.has_b_frames = sps.reorder as i64;
    // the field order is only set from a configuration record
    info.field_order = match (configured, sps.field_seq) {
        (false, _) => None,
        (true, true) => Some("tt"),
        (true, false) => Some("progressive"),
    };
    if sps.coded_width > 0 && sps.coded_height > 0 {
        info.coded_width = sps.coded_width;
        info.coded_height = sps.coded_height;
    }
    if let Some((n, d)) = sps.sar {
        info.codec_sar = Some((n as i64, d as i64));
    }
    info.color_range = Some(if sps.full_range { "pc" } else { "tv" });
    if let Some(n) = color_name(&PRIMARIES, sps.primaries) {
        info.color_primaries = Some(n);
    }
    if let Some(n) = color_name(&TRANSFERS, sps.transfer) {
        info.color_transfer = Some(n);
    }
    if let Some(n) = color_name(&MATRICES, sps.matrix) {
        info.color_space = Some(n);
    }
    info.chroma_location = if sps.chroma_format_idc == 1 {
        let loc = sps.chroma_loc.map_or(1, |l| l as usize + 1);
        CHROMA_LOCATIONS.get(loc).copied().filter(|_| loc > 0)
    } else {
        None
    };
}

#[cfg(feature = "mp4")]
fn av1_details(info: &mut StreamInfo, s: &Stream, first: &[u8]) {
    use fffmpeg_mp4::codec::{av1_obus, av1c_from_obus, parse_av1_sequence_header};
    let own = &s.params.extradata;
    let configured = own.len() >= 4 && own[0] == 0x81;
    let header = |data: &[u8]| {
        let obu = av1_obus(data).into_iter().find(|o| o.ty == 1)?;
        parse_av1_sequence_header(&data[obu.payload..obu.end]).ok()
    };
    let told = if configured { header(&own[4..]) } else { header(own) };
    let Some(seq) = told.or_else(|| header(first)) else { return };
    if !configured {
        // without a container's record the header itself is what the decoder is set up with
        if let (true, Some((c, _))) = (own.is_empty(), av1c_from_obus(first)) {
            info.extradata = c[4..].to_vec();
            info.extradata_size = info.extradata.len();
        }
    }
    info.profile = ["Main", "High", "Professional"].get(seq.profile as usize).map(|p| p.to_string());
    info.level = seq.level as i64;
    let depth = 8 + 2 * (seq.high_bitdepth as u32 + seq.twelve_bit as u32);
    let [primaries, transfer, matrix] = seq.color.unwrap_or([2; 3]).map(u32::from);
    let layout = match (seq.monochrome, seq.ss_x, seq.ss_y) {
        (true, ..) => "gray",
        (_, true, true) => "yuv420p",
        (_, true, false) => "yuv422p",
        _ if matrix == 0 => "gbrp",
        _ => "yuv444p",
    };
    info.pix_fmt = Some(if depth > 8 { format!("{layout}{depth}le") } else { layout.to_string() });
    let tier = if seq.tier > 0 { 'H' } else { 'M' };
    let mut mime = format!("av01.{}.{:02}{tier}.{depth:02}", seq.profile, seq.level);
    if let (Some([p, t, m]), true) = (seq.color, told.is_some() || !configured) {
        let place = if seq.ss_x && seq.ss_y { seq.chroma_pos } else { 0 };
        mime += &format!(
            ".{}.{}{}{place}.{p:02}.{t:02}.{m:02}.{}",
            seq.monochrome as u8, seq.ss_x as u8, seq.ss_y as u8, seq.full_range as u8
        );
    }
    info.mime = Some(mime);
    info.coded_width = seq.width;
    info.coded_height = seq.height;
    info.codec_sar = Some((1, 1));
    info.color_range = Some(if seq.full_range { "pc" } else { "tv" });
    if let Some(n) = color_name(&PRIMARIES, primaries) {
        info.color_primaries = Some(n);
    }
    if let Some(n) = color_name(&TRANSFERS, transfer) {
        info.color_transfer = Some(n);
    }
    if let Some(n) = color_name(&MATRICES, matrix) {
        info.color_space = Some(n);
    }
    info.chroma_location = match seq.chroma_pos {
        1 => Some("left"),
        2 => Some("topleft"),
        _ => None,
    };
    info.field_order = configured.then_some("progressive");
}

fn mjpeg_details(info: &mut StreamInfo, data: &[u8]) {
    info.color_range = Some("pc");
    info.color_space = Some("bt470bg");
    info.chroma_location = Some("center");
    let mut i = 2;
    if data.len() < 4 || data[0] != 0xff || data[1] != 0xd8 {
        return;
    }
    while i + 4 <= data.len() {
        if data[i] != 0xff {
            i += 1;
            continue;
        }
        let marker = data[i + 1];
        if marker == 0xff {
            i += 1;
            continue;
        }
        if marker == 0xd9 || marker == 0xda {
            break;
        }
        let len = u16::from_be_bytes([data[i + 2], data[i + 3]]) as usize;
        let body = data.get(i + 4..i + 2 + len).unwrap_or(&[]);
        match marker {
            0xe0 if body.len() >= 12 && body.starts_with(b"JFIF\0") => {
                let x = u16::from_be_bytes([body[8], body[9]]) as i64;
                let y = u16::from_be_bytes([body[10], body[11]]) as i64;
                if x > 0 && y > 0 {
                    info.codec_sar = Some((x, y));
                }
            }
            0xc0 | 0xc1 | 0xc2 | 0xc3 | 0xf7 if body.len() >= 6 => {
                info.profile = Some(
                    match marker {
                        0xc0 => "Baseline",
                        0xc1 => "Sequential",
                        0xc2 => "Progressive",
                        0xc3 => "Lossless",
                        _ => "JPEG-LS",
                    }
                    .into(),
                );
                info.bits_per_raw_sample = Some(body[0] as i64);
                let comps = body[5] as usize;
                let samp: Vec<(u8, u8)> =
                    (0..comps).filter_map(|c| body.get(6 + c * 3 + 1)).map(|b| (b >> 4, b & 15)).collect();
                info.pix_fmt = Some(
                    match (comps, samp.first().copied()) {
                        (1, _) => "gray",
                        (3, Some((2, 2))) => "yuvj420p",
                        (3, Some((2, 1))) => "yuvj422p",
                        (3, Some((1, 2))) => "yuvj440p",
                        (3, Some((4, 1))) => "yuvj411p",
                        (3, _) => "yuvj444p",
                        (4, _) => "cmyk",
                        _ => "yuvj420p",
                    }
                    .into(),
                );
            }
            _ => {}
        }
        i += 2 + len.max(2);
    }
}

fn png_details(info: &mut StreamInfo, data: &[u8]) {
    info.color_range = Some("pc");
    info.color_space = Some("gbr");
    if data.len() < 33 || &data[..8] != b"\x89PNG\r\n\x1a\n" {
        return;
    }
    let depth = data[24];
    let color = data[25];
    let fmt = match (color, depth) {
        (0, 1) => "monob",
        (0, 16) => "gray16be",
        (0, _) => "gray",
        (2, 16) => "rgb48be",
        (2, _) => "rgb24",
        (3, _) => "pal8",
        (4, 16) => "ya16be",
        (4, _) => "ya8",
        (6, 16) => "rgba64be",
        _ => "rgba",
    };
    info.pix_fmt = Some(fmt.into());
    // chunks before the image data: pHYs carries the pixel aspect
    let mut i = 8;
    while i + 12 <= data.len() {
        let len = u32::from_be_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]) as usize;
        let kind = &data[i + 4..i + 8];
        if kind == b"IDAT" || kind == b"IEND" {
            break;
        }
        if kind == b"pHYs" && len >= 9 && i + 8 + 9 <= data.len() {
            let b = &data[i + 8..];
            let x = u32::from_be_bytes([b[0], b[1], b[2], b[3]]) as i64;
            let y = u32::from_be_bytes([b[4], b[5], b[6], b[7]]) as i64;
            if x > 0 && y > 0 {
                info.codec_sar = Some((x, y));
            }
        }
        if kind == b"tRNS" && fmt == "pal8" {
            // ffmpeg keeps pal8
        }
        i = i.saturating_add(12 + len);
    }
}

/// Channel layout as ffprobe names it; `None` prints `unknown`.
fn layout_of(s: &Stream, format: &str) -> Option<String> {
    let p = &s.params;
    if p.channels == 0 {
        return None;
    }
    if p.channel_mask != 0 && p.channel_mask.count_ones() == p.channels as u32 {
        return Some(fffmpeg_core::sample::channel_mask_layout_name(p.channel_mask));
    }
    if p.codec_id == CodecId::Alac && (1..=8).contains(&p.channels) {
        return Some(super::layout_name(p));
    }
    // Uncompressed audio has no layout of its own: the container must say.
    let raw = p.codec_id.is_pcm() || matches!(p.codec_id, CodecId::AdpcmImaWav | CodecId::AdpcmMs);
    if raw && !matches!(format, "mp4" | "mov" | "matroska" | "webm" | "lavfi" | "caf") {
        return None;
    }
    Some(default_layout(p.channels))
}

/// Does ffmpeg's demuxer for this container count the frames of a stream?
fn has_nb_frames(format: &str) -> bool {
    matches!(format, "mp4" | "mov" | "avi" | "gif" | "ivf")
}

fn base_info(s: &Stream, format: &FormatDesc, show_ids: bool) -> StreamInfo {
    let p = &s.params;
    let mut disposition = 0;
    if s.disposition.default {
        disposition |= DISP_DEFAULT;
    }
    if s.disposition.forced {
        disposition |= DISP_FORCED;
    }
    if s.disposition.attached_pic {
        disposition |= DISP_ATTACHED_PIC;
    }
    disposition |= s.disposition.other;
    let rate =
        if p.frame_rate.is_valid() && p.frame_rate.num > 0 { p.frame_rate.reduced() } else { Rational::new(0, 0) };
    let mut info = StreamInfo {
        index: s.index,
        codec_id: p.codec_id,
        media: p.media_type,
        codec_name: p.codec_id.name().to_string(),
        codec_long_name: p.codec_id.long_name().to_string(),
        profile: None,
        codec_tag: p.codec_tag,
        mime: None,
        width: p.width,
        height: p.height,
        coded_width: p.width,
        coded_height: p.height,
        has_b_frames: 0,
        codec_sar: None,
        stream_sar: None,
        pix_fmt: p.pix_fmt.map(|f| f.name().to_string()),
        level: p.level.map_or(-99, |l| l as i64),
        color_range: match p.color.range {
            ColorRange::Unspecified => None,
            ColorRange::Limited => Some("tv"),
            ColorRange::Full => Some("pc"),
        },
        color_space: None,
        color_transfer: color_name(&TRANSFERS, p.color.transfer as u32),
        color_primaries: color_name(&PRIMARIES, p.color.primaries as u32),
        chroma_location: None,
        field_order: None,
        frame_color: None,
        packet_size: None,
        sample_bytes: 0,
        no_key_flag: false,
        refs: 0,
        sample_fmt: None,
        sample_rate: p.sample_rate,
        channels: p.channels,
        channel_layout: None,
        bits_per_sample: 0,
        initial_padding: 0,
        private: Vec::new(),
        id: show_ids.then_some(s.id),
        r_frame_rate: s.base_rate.unwrap_or(rate),
        base_known: s.base_rate.is_some(),
        untyped: false,
        avg_frame_rate: rate,
        time_base: s.time_base,
        start_pts: s.start_time,
        duration_ts: s.duration,
        bit_rate: (p.bit_rate > 0).then_some(p.bit_rate as i64),
        bits_per_raw_sample: None,
        nb_frames: if has_nb_frames(format.name) { s.nb_frames.map(|n| n as i64) } else { None },
        extradata_size: p.extradata.len(),
        disposition,
        tags: s.metadata.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
        side_data: Vec::new(),
        decoder_name: match p.codec_id {
            CodecId::Mp3 => "mp3float",
            CodecId::Mp1 => "mp1float",
            CodecId::Subrip => "srt",
            CodecId::Ass => "ssa",
            CodecId::Dts => "dca",
            CodecId::Av1 => "libdav1d",
            _ => "",
        },
        decoded_size: None,
        nb_read_frames: None,
        nb_read_packets: None,
        extradata: p.extradata.clone(),
        start_skip: if p.media_type == MediaType::Audio
            && matches!(format.name, "mp4" | "mov" | "ogg" | "matroska" | "webm")
        {
            p.initial_padding as i64
        } else {
            0
        },
        audio_end: None,
        discard_at_end: p.codec_id == CodecId::Opus && matches!(format.name, "matroska" | "webm"),
        trim_last_duration: false,
        end_discard: None,
        frame_samples: if p.codec_id == CodecId::Aac && p.profile.is_some_and(|x| x == 4 || x == 28) {
            2048
        } else {
            0
        },
        hidden: false,
        output: false,
    };
    match p.media_type {
        MediaType::Video => {
            info.color_space = match p.color.matrix {
                fffmpeg_core::ColorMatrix::Unspecified => None,
                m => Some(m.name()),
            };
            // Containers that always state the display size.
            let container_sar = matches!(format.name, "matroska" | "webm" | "yuv4mpegpipe" | "avi" | "lavfi");
            if p.sar.is_valid() && p.sar.num > 0 && (container_sar || p.sar.num != p.sar.den) {
                info.stream_sar = Some((p.sar.num, p.sar.den));
            }
        }
        MediaType::Audio => {
            info.sample_fmt = sample_fmt_of(s);
            info.channel_layout = layout_of(s, format.name);
            info.bits_per_sample = match p.codec_id {
                c if c.is_pcm() => c.pcm_bits().unwrap_or(0) as i64,
                CodecId::AdpcmImaWav
                | CodecId::AdpcmMs
                | CodecId::AdpcmImaQt
                | CodecId::AdpcmG726
                | CodecId::AdpcmG722 => p.bits_per_sample.min(8) as i64,
                _ => 0,
            };
            info.initial_padding = match p.codec_id {
                CodecId::Mp2 if matches!(format.name, "matroska" | "webm") => p.initial_padding as i64,
                CodecId::Mp3 | CodecId::Mp2 | CodecId::Mp1 => 0,
                CodecId::Aac if matches!(format.name, "mp4" | "mov") => 0,
                _ => p.initial_padding as i64,
            };
            match p.codec_id {
                CodecId::Aac => {
                    if let Some((name, aot)) = aac_profile(p.profile.unwrap_or(1)) {
                        info.profile = Some(name.into());
                        info.mime = Some(format!("mp4a.40.{aot}"));
                    }
                }
                CodecId::Mp3 => info.mime = Some("mp4a.40.34".into()),
                CodecId::Mp2 => info.mime = Some("mp4a.40.33".into()),
                CodecId::Flac => {
                    info.mime = Some("flac".into());
                    if p.bits_per_sample > 0 {
                        info.bits_per_raw_sample = Some(p.bits_per_sample as i64);
                    }
                }
                CodecId::WavPack | CodecId::Tta => info.bits_per_raw_sample = Some(p.bits_per_sample as i64),
                CodecId::Alac => {
                    // the depth is in the magic cookie
                    info.bits_per_raw_sample = p.extradata.get(17).filter(|b| **b > 0).map(|b| *b as i64);
                }
                CodecId::Opus => info.mime = Some("opus".into()),
                CodecId::Vorbis => info.mime = Some("vorbis".into()),
                CodecId::Ac3 => info.mime = Some("ac-3".into()),
                CodecId::Eac3 => {
                    info.mime = Some("ec-3".into());
                    if p.profile == Some(30) {
                        info.profile = Some("Dolby Digital Plus + Dolby Atmos".into());
                    }
                }
                c if c.is_pcm() && info.sample_fmt == Some("s32") => {
                    info.bits_per_raw_sample = c.pcm_bits().map(|b| b as i64)
                }
                _ => {}
            }
        }
        _ => {}
    }
    info
}

/// What the banner says about a stream of an output. `copied`: the packets are the input's,
/// so the headers of the codec are there to be read; `clock`: what the muxer counts in.
pub fn output_info(s: &Stream, format: &str, copied: bool, clock: Option<Rational>) -> StreamInfo {
    let known = crate::registry().formats.iter().find(|f| f.name == format);
    let fallback = FormatDesc { name: "", ..*known.unwrap_or(&crate::registry().formats[0]) };
    let mut info = base_info(s, &fallback, false);
    let p = &s.params;
    info.output = true;
    info.decoder_name = "";
    info.start_pts = None;
    if let Some(tb) = clock {
        info.time_base = tb;
    }
    if p.sar.is_valid() && p.sar.num > 0 {
        let r = p.sar.reduced();
        info.codec_sar = Some((r.num, r.den));
        info.stream_sar = None;
    }
    if copied {
        video_details(&mut info, s, None, 0);
    } else {
        info.r_frame_rate = Rational::new(0, 0);
        if p.media_type == MediaType::Video {
            info.field_order = Some("progressive");
            // the matrix, where the encoder is told: colours of RGB are no matrix at all
            if p.pix_fmt.is_some_and(|f| f.is_rgb()) {
                info.color_space = Some("gbr");
            } else if p.codec_id == CodecId::Mjpeg {
                info.color_space = None;
            }
        }
    }
    if p.media_type == MediaType::Audio {
        info.sample_fmt = sample_fmt_of(s);
        info.channel_layout = Some(super::layout_name(p));
        if p.codec_id.is_pcm() {
            info.bits_per_raw_sample = p.codec_id.pcm_bits().map(|b| b as i64);
        }
    }
    let own = match (p.codec_tag, p.codec_id) {
        // out of an MP4 or Matroska file: length-prefixed units with a configuration record
        (0, CodecId::H264) if copied && p.extradata.first() == Some(&1) => fffmpeg_core::fourcc(b"avc1"),
        (0, CodecId::Aac) if copied && !p.extradata.is_empty() => fffmpeg_core::fourcc(b"mp4a"),
        (t, _) => t,
    };
    info.codec_tag = super::quirks::output_tag(format, &info, own);
    info
}

/// Everything ffprobe prints about an open input.
pub fn analyze(url: &str, format: &FormatDesc, d: &dyn Demuxer, options: &fffmpeg_core::Options) -> Media {
    let streams = super::refined_streams(url, format, d, options);
    let first_codec = streams.first().map(|s| s.params.codec_id);
    let (format_name, format_long_name, show_ids, probe_score) = ff_format(format, url, first_codec);
    let scanned = scan(url, format, &streams, options);
    let mut infos = Vec::with_capacity(streams.len());
    for (i, s) in streams.iter().enumerate() {
        let mut info = base_info(s, format, show_ids);
        let first = scanned.as_ref().and_then(|sc| sc.first[i].as_ref());
        let reorder = scanned.as_ref().map_or(0, |sc| sc.reorder[i]);
        if s.params.media_type == MediaType::Video {
            video_details(&mut info, s, first, reorder);
            info.field_order = match s.params.field_order {
                1 => Some("tt"),
                6 => Some("bb"),
                9 => Some("tb"),
                14 => Some("bt"),
                _ => info.field_order,
            };
            if info.codec_sar.is_none() && info.stream_sar.is_none() && matches!(format.name, "mp4" | "mov") {
                // a `pasp` of 1:1
                let _ = &info;
            }
        }
        infos.push(info);
    }
    let size =
        std::fs::metadata(url.strip_prefix("file:").unwrap_or(url)).ok().filter(|m| m.is_file()).map(|m| m.len());
    let mut media = Media {
        warnings: Vec::new(),
        format: FormatInfo {
            filename: url.to_string(),
            nb_streams: infos.len(),
            nb_programs: 0,
            format_name,
            format_long_name,
            start_time: None,
            duration: d.duration(),
            size,
            bit_rate: None,
            probe_score,
            tags: d.metadata().iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
            show_ids,
            bit_rate_fixed: false,
        },
        streams: infos,
        programs: Vec::new(),
        groups: d.tile_grids().iter().map(GroupInfo::new).collect(),
        chapters: d
            .chapters()
            .iter()
            .enumerate()
            .map(|(i, c)| ChapterInfo {
                id: i as i64,
                time_base: Rational::new(1, 1_000_000),
                start: c.start_us,
                end: c.end_us,
                tags: if c.title.is_empty() { Vec::new() } else { vec![("title".into(), c.title.clone())] },
            })
            .collect(),
    };
    super::quirks::apply(&mut media, url, format, d, &streams, scanned.as_ref(), options);
    let f = &mut media.format;
    if f.start_time.is_none() {
        f.start_time = media.streams.iter().filter_map(|s| s.start_us()).min();
    }
    if f.bit_rate.is_none() && !f.bit_rate_fixed {
        f.bit_rate = match (f.size, f.duration) {
            (Some(size), Some(dur)) if dur > 0 => Some((size as f64 * 8.0 * 1e6 / dur as f64) as i64),
            _ => None,
        };
    }
    f.nb_programs = media.programs.len();
    media
}
