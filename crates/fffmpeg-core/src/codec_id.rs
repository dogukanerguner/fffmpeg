//! Codec identifiers.
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MediaType {
    Video,
    Audio,
    Subtitle,
    Data,
    Attachment,
}

impl MediaType {
    pub fn name(self) -> &'static str {
        match self {
            MediaType::Video => "video",
            MediaType::Audio => "audio",
            MediaType::Subtitle => "subtitle",
            MediaType::Data => "data",
            MediaType::Attachment => "attachment",
        }
    }
    /// The single letter used in stream specifiers (`v`, `a`, `s`, `d`, `t`).
    pub fn letter(self) -> char {
        match self {
            MediaType::Video => 'v',
            MediaType::Audio => 'a',
            MediaType::Subtitle => 's',
            MediaType::Data => 'd',
            MediaType::Attachment => 't',
        }
    }
}

macro_rules! codec_ids {
    ($( $variant:ident, $name:literal, $mt:ident, $long:literal; )*) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        #[non_exhaustive]
        pub enum CodecId {
            Unknown,
            $( $variant, )*
        }

        impl CodecId {
            pub const ALL: &'static [CodecId] = &[ $( CodecId::$variant, )* ];

            /// The canonical (ffmpeg compatible) codec name.
            pub fn name(self) -> &'static str {
                match self {
                    CodecId::Unknown => "unknown",
                    $( CodecId::$variant => $name, )*
                }
            }
            pub fn long_name(self) -> &'static str {
                match self {
                    CodecId::Unknown => "unknown codec",
                    $( CodecId::$variant => $long, )*
                }
            }
            pub fn media_type(self) -> MediaType {
                match self {
                    CodecId::Unknown => MediaType::Data,
                    $( CodecId::$variant => MediaType::$mt, )*
                }
            }
            pub fn from_name(name: &str) -> Option<CodecId> {
                match name {
                    $( $name => Some(CodecId::$variant), )*
                    _ => None,
                }
            }
        }
    };
}

codec_ids! {
    // ---- video ----
    RawVideo, "rawvideo", Video, "raw video";
    Mjpeg, "mjpeg", Video, "Motion JPEG";
    Png, "png", Video, "PNG (Portable Network Graphics) image";
    Apng, "apng", Video, "APNG (Animated Portable Network Graphics) image";
    Gif, "gif", Video, "CompuServe GIF (Graphics Interchange Format)";
    Bmp, "bmp", Video, "BMP (Windows and OS/2 bitmap)";
    Ppm, "ppm", Video, "PPM (Portable PixelMap) image";
    Pgm, "pgm", Video, "PGM (Portable GrayMap) image";
    Pbm, "pbm", Video, "PBM (Portable BitMap) image";
    Pam, "pam", Video, "PAM (Portable AnyMap) image";
    Tga, "targa", Video, "Truevision Targa image";
    Tiff, "tiff", Video, "TIFF image";
    Qoi, "qoi", Video, "QOI (Quite OK Image)";
    WebP, "webp", Video, "WebP";
    H264, "h264", Video, "H.264 / AVC / MPEG-4 AVC / MPEG-4 part 10";
    Hevc, "hevc", Video, "H.265 / HEVC (High Efficiency Video Coding)";
    Vvc, "vvc", Video, "H.266 / VVC (Versatile Video Coding)";
    Av1, "av1", Video, "Alliance for Open Media AV1";
    Vp8, "vp8", Video, "On2 VP8";
    Vp9, "vp9", Video, "Google VP9";
    Mpeg1Video, "mpeg1video", Video, "MPEG-1 video";
    Mpeg2Video, "mpeg2video", Video, "MPEG-2 video";
    Mpeg4, "mpeg4", Video, "MPEG-4 part 2";
    H263, "h263", Video, "H.263";
    Theora, "theora", Video, "Theora";
    ProRes, "prores", Video, "Apple ProRes (iCodec Pro)";
    DnxHd, "dnxhd", Video, "VC3/DNxHD";
    HuffYuv, "huffyuv", Video, "HuffYUV";
    FfvHuff, "ffvhuff", Video, "Huffyuv FFmpeg variant";
    Ffv1, "ffv1", Video, "FFmpeg video codec #1";
    UtVideo, "utvideo", Video, "Ut Video";
    Msmpeg4v2, "msmpeg4v2", Video, "MPEG-4 part 2 Microsoft variant version 2";
    Msmpeg4v3, "msmpeg4v3", Video, "MPEG-4 part 2 Microsoft variant version 3";
    Wmv1, "wmv1", Video, "Windows Media Video 7";
    Wmv2, "wmv2", Video, "Windows Media Video 8";
    Wmv3, "wmv3", Video, "Windows Media Video 9";
    Vc1, "vc1", Video, "SMPTE VC-1";
    Flv1, "flv1", Video, "FLV / Sorenson Spark";
    DvVideo, "dvvideo", Video, "DV (Digital Video)";
    Cinepak, "cinepak", Video, "Cinepak";
    Msrle, "msrle", Video, "Microsoft RLE";
    Qtrle, "qtrle", Video, "QuickTime Animation (RLE) video";
    Fffv, "fffv", Video, "FFFmpeg fast lossless video";
    // ---- audio: PCM ----
    PcmU8, "pcm_u8", Audio, "PCM unsigned 8-bit";
    PcmS8, "pcm_s8", Audio, "PCM signed 8-bit";
    PcmS16le, "pcm_s16le", Audio, "PCM signed 16-bit little-endian";
    PcmS16be, "pcm_s16be", Audio, "PCM signed 16-bit big-endian";
    PcmU16le, "pcm_u16le", Audio, "PCM unsigned 16-bit little-endian";
    PcmU16be, "pcm_u16be", Audio, "PCM unsigned 16-bit big-endian";
    PcmU24le, "pcm_u24le", Audio, "PCM unsigned 24-bit little-endian";
    PcmU24be, "pcm_u24be", Audio, "PCM unsigned 24-bit big-endian";
    PcmU32le, "pcm_u32le", Audio, "PCM unsigned 32-bit little-endian";
    PcmU32be, "pcm_u32be", Audio, "PCM unsigned 32-bit big-endian";
    PcmS24le, "pcm_s24le", Audio, "PCM signed 24-bit little-endian";
    PcmS24be, "pcm_s24be", Audio, "PCM signed 24-bit big-endian";
    PcmS32le, "pcm_s32le", Audio, "PCM signed 32-bit little-endian";
    PcmS32be, "pcm_s32be", Audio, "PCM signed 32-bit big-endian";
    PcmF32le, "pcm_f32le", Audio, "PCM 32-bit floating point little-endian";
    PcmF32be, "pcm_f32be", Audio, "PCM 32-bit floating point big-endian";
    PcmF64le, "pcm_f64le", Audio, "PCM 64-bit floating point little-endian";
    PcmF64be, "pcm_f64be", Audio, "PCM 64-bit floating point big-endian";
    PcmAlaw, "pcm_alaw", Audio, "PCM A-law / G.711 A-law";
    PcmMulaw, "pcm_mulaw", Audio, "PCM mu-law / G.711 mu-law";
    // ---- audio: ADPCM ----
    AdpcmImaWav, "adpcm_ima_wav", Audio, "ADPCM IMA WAV";
    AdpcmImaQt, "adpcm_ima_qt", Audio, "ADPCM IMA QuickTime";
    AdpcmMs, "adpcm_ms", Audio, "ADPCM Microsoft";
    AdpcmG722, "adpcm_g722", Audio, "G.722 ADPCM";
    AdpcmG726, "adpcm_g726", Audio, "G.726 ADPCM";
    // ---- audio: compressed ----
    Mp1, "mp1", Audio, "MP1 (MPEG audio layer 1)";
    Mp2, "mp2", Audio, "MP2 (MPEG audio layer 2)";
    Mp3, "mp3", Audio, "MP3 (MPEG audio layer 3)";
    Aac, "aac", Audio, "AAC (Advanced Audio Coding)";
    Ac3, "ac3", Audio, "ATSC A/52A (AC-3)";
    Eac3, "eac3", Audio, "ATSC A/52B (AC-3, E-AC-3)";
    Dts, "dts", Audio, "DCA (DTS Coherent Acoustics)";
    TrueHd, "truehd", Audio, "TrueHD";
    Flac, "flac", Audio, "FLAC (Free Lossless Audio Codec)";
    Alac, "alac", Audio, "ALAC (Apple Lossless Audio Codec)";
    Vorbis, "vorbis", Audio, "Vorbis";
    Opus, "opus", Audio, "Opus (Opus Interactive Audio Codec)";
    Speex, "speex", Audio, "Speex";
    WavPack, "wavpack", Audio, "WavPack";
    Sbc, "sbc", Audio, "SBC (low-complexity subband codec)";
    Tta, "tta", Audio, "TTA (True Audio)";
    Wmav1, "wmav1", Audio, "Windows Media Audio 1";
    Wmav2, "wmav2", Audio, "Windows Media Audio 2";
    AmrNb, "amr_nb", Audio, "AMR-NB (Adaptive Multi-Rate NarrowBand)";
    AmrWb, "amr_wb", Audio, "AMR-WB (Adaptive Multi-Rate WideBand)";
    Gsm, "gsm", Audio, "GSM";
    // ---- subtitles ----
    Subrip, "subrip", Subtitle, "SubRip subtitle";
    Ass, "ass", Subtitle, "ASS (Advanced SSA) subtitle";
    WebVtt, "webvtt", Subtitle, "WebVTT subtitle";
    MovText, "mov_text", Subtitle, "MOV text";
    Text, "text", Subtitle, "raw UTF-8 text";
    DvdSubtitle, "dvd_subtitle", Subtitle, "DVD subtitles";
    DvbSubtitle, "dvb_subtitle", Subtitle, "DVB subtitles";
    HdmvPgs, "hdmv_pgs_subtitle", Subtitle, "HDMV Presentation Graphic Stream subtitles";
    // ---- data ----
    BinData, "bin_data", Data, "binary data";
    Timecode, "tmcd", Data, "timecode";
    DvdNav, "dvd_nav_packet", Data, "DVD Nav packet";
    // ---- attachments ----
    Ttf, "ttf", Attachment, "TrueType font";
    Otf, "otf", Attachment, "OpenType font";
}

impl CodecId {
    /// Like [`CodecId::from_name`] but also accepts common aliases and encoder names
    /// (`libx264`, `jpeg`, `h265`, `pcm`, ...).
    pub fn from_alias(name: &str) -> Option<CodecId> {
        if let Some(id) = CodecId::from_name(name) {
            return Some(id);
        }
        Some(match name.to_ascii_lowercase().as_str() {
            "libx264" | "libx264rgb" | "libopenh264" | "libfffh264" | "avc" | "avc1" | "h264_videotoolbox" => {
                CodecId::H264
            }
            "prores_ks" | "prores_aw" | "prores_videotoolbox" => CodecId::ProRes,
            "libx265" | "libfffh265" | "h265" | "hvc1" | "hev1" | "hevc_videotoolbox" => CodecId::Hevc,
            "libaom-av1" | "libsvtav1" | "librav1e" | "rav1e" | "libdav1d" | "av01" => CodecId::Av1,
            "libvpx" => CodecId::Vp8,
            "libvpx-vp9" | "libfffvp9" => CodecId::Vp9,
            "jpeg" | "jpg" | "mjpg" => CodecId::Mjpeg,
            "libmp3lame" | "mp3float" => CodecId::Mp3,
            "libfdk_aac" | "aac_at" | "mp4a" => CodecId::Aac,
            "libopus" => CodecId::Opus,
            "libvorbis" => CodecId::Vorbis,
            "tga" => CodecId::Tga,
            "srt" => CodecId::Subrip,
            "ssa" => CodecId::Ass,
            "vtt" => CodecId::WebVtt,
            "pcm" => CodecId::PcmS16le,
            "g722" => CodecId::AdpcmG722,
            "raw" | "yuv" => CodecId::RawVideo,
            _ => return None,
        })
    }

    pub fn is_pcm(self) -> bool {
        self.pcm_bits().is_some()
    }

    /// Bits per coded sample for fixed-size PCM-like codecs.
    pub fn pcm_bits(self) -> Option<u32> {
        use CodecId::*;
        Some(match self {
            PcmU8 | PcmS8 | PcmAlaw | PcmMulaw => 8,
            PcmS16le | PcmS16be | PcmU16le | PcmU16be => 16,
            PcmS24le | PcmS24be | PcmU24le | PcmU24be => 24,
            PcmS32le | PcmS32be | PcmU32le | PcmU32be | PcmF32le | PcmF32be => 32,
            PcmF64le | PcmF64be => 64,
            _ => return None,
        })
    }

    /// Every frame is independently decodable.
    pub fn is_intra_only(self) -> bool {
        use CodecId::*;
        match self.media_type() {
            MediaType::Audio | MediaType::Subtitle | MediaType::Data | MediaType::Attachment => true,
            MediaType::Video => matches!(
                self,
                RawVideo
                    | Mjpeg
                    | Png
                    | Bmp
                    | Ppm
                    | Pgm
                    | Pbm
                    | Pam
                    | Tga
                    | Tiff
                    | Qoi
                    | ProRes
                    | DnxHd
                    | HuffYuv
                    | FfvHuff
                    | UtVideo
                    | DvVideo
                    | Fffv
            ),
        }
    }

    pub fn is_lossless(self) -> bool {
        use CodecId::*;
        self.is_pcm() && !matches!(self, PcmAlaw | PcmMulaw)
            || matches!(
                self,
                RawVideo
                    | Png
                    | Apng
                    | Bmp
                    | Ppm
                    | Pgm
                    | Pbm
                    | Pam
                    | Tga
                    | Qoi
                    | HuffYuv
                    | FfvHuff
                    | Ffv1
                    | UtVideo
                    | Flac
                    | Alac
                    | WavPack
                    | Tta
                    | TrueHd
                    | Fffv
            )
    }
}

impl fmt::Display for CodecId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}
