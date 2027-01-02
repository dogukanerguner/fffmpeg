//! Pixel formats and their layout descriptors.
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PixelFormat {
    // planar YUV, 8-bit
    Yuv420p,
    Yuv422p,
    Yuv444p,
    Yuv410p,
    Yuv411p,
    Yuv440p,
    Yuva420p,
    Yuva422p,
    Yuva444p,
    // planar YUV, 10/12/16-bit little endian (samples stored as u16 LE)
    Yuv420p10le,
    Yuv422p10le,
    Yuv444p10le,
    Yuv420p12le,
    Yuv422p12le,
    Yuv444p12le,
    Yuv440p10le,
    Yuv440p12le,
    Yuv420p16le,
    Yuv422p16le,
    Yuv444p16le,
    Yuva420p10le,
    Yuva422p10le,
    Yuva444p10le,
    Yuva422p12le,
    Yuva444p12le,
    // semi-planar
    Nv12,
    Nv21,
    P010le,
    // packed YUV
    Yuyv422,
    Uyvy422,
    // gray
    Gray8,
    Gray10le,
    Gray12le,
    Gray16le,
    Ya8,
    // packed RGB
    Rgb24,
    Bgr24,
    Rgba,
    Bgra,
    Argb,
    Abgr,
    /// `Bgra` without a meaning of the fourth byte.
    Bgr0,
    /// `Rgba` without a meaning of the fourth byte.
    Rgb0,
    Rgb48le,
    Rgba64le,
    /// One byte per pixel: three bits of red (the highest), three of green, two of blue.
    Rgb8,
    /// The same with blue in the highest bits.
    Bgr8,
    // planar RGB (plane order G, B, R [, A])
    Gbrp,
    Gbrap,
    Gbrp10le,
    Gbrap10le,
    Gbrp12le,
    Gbrap12le,
    // palettised: plane 0 = indices, plane 1 = 256 * 4 bytes B,G,R,A (little-endian ARGB32, like ffmpeg)
    Pal8,
    // 1 bit per pixel, 0 = white
    MonoWhite,
    MonoBlack,
}

/// Family of a pixel format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PixelKind {
    PlanarYuv,
    SemiPlanarYuv,
    PackedYuv,
    Gray,
    PackedRgb,
    PlanarRgb,
    Palette,
    Mono,
}

/// Static layout description of a [`PixelFormat`].
#[derive(Clone, Copy, Debug)]
pub struct PixelDesc {
    pub name: &'static str,
    pub kind: PixelKind,
    /// Number of data planes.
    pub planes: u8,
    /// Number of components (1 gray, 2 gray+alpha, 3, 4).
    pub components: u8,
    /// Bits per component.
    pub depth: u8,
    /// log2 horizontal chroma subsampling.
    pub log2_cw: u8,
    /// log2 vertical chroma subsampling.
    pub log2_ch: u8,
    pub alpha: bool,
    /// Average bits per pixel.
    pub bpp: u8,
}

impl PixelFormat {
    pub const ALL: &'static [PixelFormat] = {
        use PixelFormat::*;
        &[
            Yuv420p,
            Yuv422p,
            Yuv444p,
            Yuv410p,
            Yuv411p,
            Yuv440p,
            Yuva420p,
            Yuva422p,
            Yuva444p,
            Yuv420p10le,
            Yuv422p10le,
            Yuv444p10le,
            Yuv420p12le,
            Yuv422p12le,
            Yuv444p12le,
            Yuv440p10le,
            Yuv440p12le,
            Yuv420p16le,
            Yuv422p16le,
            Yuv444p16le,
            Yuva420p10le,
            Yuva422p10le,
            Yuva444p10le,
            Yuva422p12le,
            Yuva444p12le,
            Nv12,
            Nv21,
            P010le,
            Yuyv422,
            Uyvy422,
            Gray8,
            Gray10le,
            Gray12le,
            Gray16le,
            Ya8,
            Rgb24,
            Bgr24,
            Rgba,
            Bgra,
            Argb,
            Abgr,
            Bgr0,
            Rgb0,
            Rgb48le,
            Rgba64le,
            Rgb8,
            Bgr8,
            Gbrp,
            Gbrap,
            Gbrp10le,
            Gbrap10le,
            Gbrp12le,
            Gbrap12le,
            Pal8,
            MonoWhite,
            MonoBlack,
        ]
    };

    pub const fn desc(self) -> PixelDesc {
        use PixelFormat::*;
        use PixelKind::*;
        const fn d(
            name: &'static str,
            kind: PixelKind,
            planes: u8,
            components: u8,
            depth: u8,
            log2_cw: u8,
            log2_ch: u8,
            alpha: bool,
            bpp: u8,
        ) -> PixelDesc {
            PixelDesc { name, kind, planes, components, depth, log2_cw, log2_ch, alpha, bpp }
        }
        match self {
            Yuv420p => d("yuv420p", PlanarYuv, 3, 3, 8, 1, 1, false, 12),
            Yuv422p => d("yuv422p", PlanarYuv, 3, 3, 8, 1, 0, false, 16),
            Yuv444p => d("yuv444p", PlanarYuv, 3, 3, 8, 0, 0, false, 24),
            Yuv410p => d("yuv410p", PlanarYuv, 3, 3, 8, 2, 2, false, 9),
            Yuv411p => d("yuv411p", PlanarYuv, 3, 3, 8, 2, 0, false, 12),
            Yuv440p => d("yuv440p", PlanarYuv, 3, 3, 8, 0, 1, false, 16),
            Yuva420p => d("yuva420p", PlanarYuv, 4, 4, 8, 1, 1, true, 20),
            Yuva422p => d("yuva422p", PlanarYuv, 4, 4, 8, 1, 0, true, 24),
            Yuva444p => d("yuva444p", PlanarYuv, 4, 4, 8, 0, 0, true, 32),
            Yuv420p10le => d("yuv420p10le", PlanarYuv, 3, 3, 10, 1, 1, false, 15),
            Yuv422p10le => d("yuv422p10le", PlanarYuv, 3, 3, 10, 1, 0, false, 20),
            Yuv444p10le => d("yuv444p10le", PlanarYuv, 3, 3, 10, 0, 0, false, 30),
            Yuv420p12le => d("yuv420p12le", PlanarYuv, 3, 3, 12, 1, 1, false, 18),
            Yuv422p12le => d("yuv422p12le", PlanarYuv, 3, 3, 12, 1, 0, false, 24),
            Yuv444p12le => d("yuv444p12le", PlanarYuv, 3, 3, 12, 0, 0, false, 36),
            Yuv440p10le => d("yuv440p10le", PlanarYuv, 3, 3, 10, 0, 1, false, 20),
            Yuv440p12le => d("yuv440p12le", PlanarYuv, 3, 3, 12, 0, 1, false, 24),
            Yuv420p16le => d("yuv420p16le", PlanarYuv, 3, 3, 16, 1, 1, false, 24),
            Yuv422p16le => d("yuv422p16le", PlanarYuv, 3, 3, 16, 1, 0, false, 32),
            Yuv444p16le => d("yuv444p16le", PlanarYuv, 3, 3, 16, 0, 0, false, 48),
            Yuva420p10le => d("yuva420p10le", PlanarYuv, 4, 4, 10, 1, 1, true, 25),
            Yuva422p10le => d("yuva422p10le", PlanarYuv, 4, 4, 10, 1, 0, true, 30),
            Yuva444p10le => d("yuva444p10le", PlanarYuv, 4, 4, 10, 0, 0, true, 40),
            Yuva422p12le => d("yuva422p12le", PlanarYuv, 4, 4, 12, 1, 0, true, 36),
            Yuva444p12le => d("yuva444p12le", PlanarYuv, 4, 4, 12, 0, 0, true, 48),
            Nv12 => d("nv12", SemiPlanarYuv, 2, 3, 8, 1, 1, false, 12),
            Nv21 => d("nv21", SemiPlanarYuv, 2, 3, 8, 1, 1, false, 12),
            P010le => d("p010le", SemiPlanarYuv, 2, 3, 10, 1, 1, false, 24),
            Yuyv422 => d("yuyv422", PackedYuv, 1, 3, 8, 1, 0, false, 16),
            Uyvy422 => d("uyvy422", PackedYuv, 1, 3, 8, 1, 0, false, 16),
            Gray8 => d("gray", Gray, 1, 1, 8, 0, 0, false, 8),
            Gray10le => d("gray10le", Gray, 1, 1, 10, 0, 0, false, 10),
            Gray12le => d("gray12le", Gray, 1, 1, 12, 0, 0, false, 12),
            Gray16le => d("gray16le", Gray, 1, 1, 16, 0, 0, false, 16),
            Ya8 => d("ya8", Gray, 1, 2, 8, 0, 0, true, 16),
            Rgb24 => d("rgb24", PackedRgb, 1, 3, 8, 0, 0, false, 24),
            Bgr24 => d("bgr24", PackedRgb, 1, 3, 8, 0, 0, false, 24),
            Rgba => d("rgba", PackedRgb, 1, 4, 8, 0, 0, true, 32),
            Bgra => d("bgra", PackedRgb, 1, 4, 8, 0, 0, true, 32),
            Argb => d("argb", PackedRgb, 1, 4, 8, 0, 0, true, 32),
            Abgr => d("abgr", PackedRgb, 1, 4, 8, 0, 0, true, 32),
            Bgr0 => d("bgr0", PackedRgb, 1, 3, 8, 0, 0, false, 32),
            Rgb0 => d("rgb0", PackedRgb, 1, 3, 8, 0, 0, false, 32),
            Rgb48le => d("rgb48le", PackedRgb, 1, 3, 16, 0, 0, false, 48),
            Rgba64le => d("rgba64le", PackedRgb, 1, 4, 16, 0, 0, true, 64),
            Gbrp => d("gbrp", PlanarRgb, 3, 3, 8, 0, 0, false, 24),
            Gbrap => d("gbrap", PlanarRgb, 4, 4, 8, 0, 0, true, 32),
            Gbrp10le => d("gbrp10le", PlanarRgb, 3, 3, 10, 0, 0, false, 30),
            Gbrap10le => d("gbrap10le", PlanarRgb, 4, 4, 10, 0, 0, true, 40),
            Gbrp12le => d("gbrp12le", PlanarRgb, 3, 3, 12, 0, 0, false, 36),
            Gbrap12le => d("gbrap12le", PlanarRgb, 4, 4, 12, 0, 0, true, 48),
            Rgb8 => d("rgb8", PackedRgb, 1, 3, 3, 0, 0, false, 8),
            Bgr8 => d("bgr8", PackedRgb, 1, 3, 3, 0, 0, false, 8),
            Pal8 => d("pal8", Palette, 2, 4, 8, 0, 0, true, 8),
            MonoWhite => d("monow", Mono, 1, 1, 1, 0, 0, false, 1),
            MonoBlack => d("monob", Mono, 1, 1, 1, 0, 0, false, 1),
        }
    }

    pub fn name(self) -> &'static str {
        self.desc().name
    }

    /// Parse an ffmpeg pixel format name. Returns the format and, for the `yuvjXXXp`
    /// names, `true` to signal full ("JPEG") range.
    pub fn parse(name: &str) -> Option<(PixelFormat, bool)> {
        let n = name.trim();
        match n {
            "yuvj420p" => return Some((PixelFormat::Yuv420p, true)),
            "yuvj422p" => return Some((PixelFormat::Yuv422p, true)),
            "yuvj444p" => return Some((PixelFormat::Yuv444p, true)),
            "yuvj440p" => return Some((PixelFormat::Yuv440p, true)),
            "yuvj411p" => return Some((PixelFormat::Yuv411p, true)),
            "gray8" | "y8" => return Some((PixelFormat::Gray8, false)),
            "gray16" => return Some((PixelFormat::Gray16le, false)),
            "yuv420p10" => return Some((PixelFormat::Yuv420p10le, false)),
            "yuv422p10" => return Some((PixelFormat::Yuv422p10le, false)),
            "yuv444p10" => return Some((PixelFormat::Yuv444p10le, false)),
            "yuv420p12" => return Some((PixelFormat::Yuv420p12le, false)),
            "yuv422p12" => return Some((PixelFormat::Yuv422p12le, false)),
            "yuv444p12" => return Some((PixelFormat::Yuv444p12le, false)),
            "yuv420p16" => return Some((PixelFormat::Yuv420p16le, false)),
            "yuv422p16" => return Some((PixelFormat::Yuv422p16le, false)),
            "yuv444p16" => return Some((PixelFormat::Yuv444p16le, false)),
            "yuva420p10" => return Some((PixelFormat::Yuva420p10le, false)),
            "yuva422p10" => return Some((PixelFormat::Yuva422p10le, false)),
            "yuva444p10" => return Some((PixelFormat::Yuva444p10le, false)),
            "yuva422p12" => return Some((PixelFormat::Yuva422p12le, false)),
            "yuva444p12" => return Some((PixelFormat::Yuva444p12le, false)),
            "gray10" => return Some((PixelFormat::Gray10le, false)),
            "gray12" => return Some((PixelFormat::Gray12le, false)),
            "gbrp10" => return Some((PixelFormat::Gbrp10le, false)),
            "gbrap10" => return Some((PixelFormat::Gbrap10le, false)),
            "gbrp12" => return Some((PixelFormat::Gbrp12le, false)),
            "gbrap12" => return Some((PixelFormat::Gbrap12le, false)),
            "p010" => return Some((PixelFormat::P010le, false)),
            "rgb48" => return Some((PixelFormat::Rgb48le, false)),
            "rgba64" => return Some((PixelFormat::Rgba64le, false)),
            "rgb32" => return Some((PixelFormat::Bgra, false)),
            "bgr32" => return Some((PixelFormat::Rgba, false)),
            "yuy2" => return Some((PixelFormat::Yuyv422, false)),
            _ => {}
        }
        PixelFormat::ALL.iter().copied().find(|f| f.name() == n).map(|f| (f, false))
    }

    pub fn from_name(name: &str) -> Option<PixelFormat> {
        Self::parse(name).map(|(f, _)| f)
    }

    pub fn is_yuv(self) -> bool {
        matches!(self.desc().kind, PixelKind::PlanarYuv | PixelKind::SemiPlanarYuv | PixelKind::PackedYuv)
    }
    pub fn is_rgb(self) -> bool {
        matches!(self.desc().kind, PixelKind::PackedRgb | PixelKind::PlanarRgb | PixelKind::Palette)
    }
    pub fn is_gray(self) -> bool {
        matches!(self.desc().kind, PixelKind::Gray | PixelKind::Mono)
    }
    pub fn has_alpha(self) -> bool {
        self.desc().alpha
    }
    /// Bytes used to store one component sample (1 or 2).
    pub fn bytes_per_sample(self) -> usize {
        if self.desc().depth > 8 {
            2
        } else {
            1
        }
    }

    /// Width in pixels of plane `plane` for a picture `width` wide.
    pub fn plane_width(self, plane: usize, width: usize) -> usize {
        let d = self.desc();
        match d.kind {
            PixelKind::PlanarYuv if plane == 1 || plane == 2 => (width + (1 << d.log2_cw) - 1) >> d.log2_cw,
            PixelKind::SemiPlanarYuv if plane == 1 => (width + 1) >> 1,
            PixelKind::Palette if plane == 1 => 256,
            _ => width,
        }
    }

    /// Height in rows of plane `plane` for a picture `height` high.
    pub fn plane_height(self, plane: usize, height: usize) -> usize {
        let d = self.desc();
        match d.kind {
            PixelKind::PlanarYuv if plane == 1 || plane == 2 => (height + (1 << d.log2_ch) - 1) >> d.log2_ch,
            PixelKind::SemiPlanarYuv if plane == 1 => (height + 1) >> 1,
            PixelKind::Palette if plane == 1 => 1,
            _ => height,
        }
    }

    /// Minimum number of bytes per row of plane `plane` (the tight "linesize").
    pub fn plane_row_bytes(self, plane: usize, width: usize) -> usize {
        use PixelFormat::*;
        let d = self.desc();
        let pw = self.plane_width(plane, width);
        match d.kind {
            PixelKind::PlanarYuv | PixelKind::PlanarRgb => pw * self.bytes_per_sample(),
            PixelKind::SemiPlanarYuv => {
                if plane == 0 {
                    pw * self.bytes_per_sample()
                } else {
                    pw * 2 * self.bytes_per_sample()
                }
            }
            PixelKind::PackedYuv => ((width + 1) / 2) * 4,
            PixelKind::Gray => match self {
                Gray10le | Gray12le | Gray16le | Ya8 => width * 2,
                _ => width,
            },
            PixelKind::PackedRgb => width * (d.bpp as usize / 8),
            PixelKind::Palette => {
                if plane == 0 {
                    width
                } else {
                    1024
                }
            }
            PixelKind::Mono => (width + 7) / 8,
        }
    }

    /// Total bytes of a tightly packed picture (all planes, no padding), as used by rawvideo.
    pub fn image_size(self, width: usize, height: usize) -> usize {
        (0..self.desc().planes as usize).map(|p| self.plane_row_bytes(p, width) * self.plane_height(p, height)).sum()
    }
}

impl fmt::Display for PixelFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Hash)]
pub enum ColorRange {
    #[default]
    Unspecified,
    /// "TV" / MPEG range: luma 16..235.
    Limited,
    /// "PC" / JPEG range: 0..255.
    Full,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Hash)]
pub enum ColorMatrix {
    #[default]
    Unspecified,
    /// BT.601 as code 5 (`bt470bg`), what ffmpeg calls it.
    Bt601,
    /// The same matrix as code 6 (`smpte170m`).
    Smpte170m,
    Bt709,
    Bt2020,
}

impl ColorRange {
    pub fn name(self) -> &'static str {
        match self {
            ColorRange::Unspecified => "unknown",
            ColorRange::Limited => "tv",
            ColorRange::Full => "pc",
        }
    }
    pub fn parse(s: &str) -> Option<ColorRange> {
        Some(match s {
            "tv" | "mpeg" | "limited" => ColorRange::Limited,
            "pc" | "jpeg" | "full" => ColorRange::Full,
            "unknown" | "unspecified" => ColorRange::Unspecified,
            _ => return None,
        })
    }
}

impl ColorMatrix {
    pub fn name(self) -> &'static str {
        match self {
            ColorMatrix::Unspecified => "unknown",
            ColorMatrix::Bt601 => "bt470bg",
            ColorMatrix::Smpte170m => "smpte170m",
            ColorMatrix::Bt709 => "bt709",
            ColorMatrix::Bt2020 => "bt2020nc",
        }
    }
    pub fn parse(s: &str) -> Option<ColorMatrix> {
        Some(match s {
            "bt601" | "bt470bg" | "bt470" | "601" => ColorMatrix::Bt601,
            "smpte170m" => ColorMatrix::Smpte170m,
            "bt709" | "709" => ColorMatrix::Bt709,
            "bt2020" | "bt2020nc" | "bt2020ncl" | "2020" => ColorMatrix::Bt2020,
            "unknown" | "unspecified" => ColorMatrix::Unspecified,
            _ => return None,
        })
    }
    /// (Kr, Kb) luma coefficients. Unspecified is treated as BT.601 (the swscale default).
    pub fn coefficients(self) -> (f64, f64) {
        match self {
            ColorMatrix::Unspecified | ColorMatrix::Bt601 | ColorMatrix::Smpte170m => (0.299, 0.114),
            ColorMatrix::Bt709 => (0.2126, 0.0722),
            ColorMatrix::Bt2020 => (0.2627, 0.0593),
        }
    }
}

/// Colorimetry attached to video frames and streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default, Hash)]
pub struct ColorInfo {
    /// In a frame of RGB or gray, whose samples are always full range: the range of the YUV
    /// picture that it was made of, like `matrix`.
    pub range: ColorRange,
    /// In a frame of RGB or gray: the matrix of the YUV picture that it was made of. It says how to
    /// go back, and is no property of the samples: encoders and muxers do not write it.
    pub matrix: ColorMatrix,
    /// ISO/IEC 23091-2 colour primaries code (2 = unspecified).
    pub primaries: u8,
    /// ISO/IEC 23091-2 transfer characteristics code (2 = unspecified).
    pub transfer: u8,
}

impl ColorInfo {
    pub const UNSPECIFIED: ColorInfo =
        ColorInfo { range: ColorRange::Unspecified, matrix: ColorMatrix::Unspecified, primaries: 2, transfer: 2 };
    /// What the video signal type of an H.264 or H.265 stream says: the flag of the range, and primaries,
    /// transfer and matrix in 24 bits, where they are there.
    pub fn of_signal(full: bool, codes: Option<u32>) -> ColorInfo {
        let [_, primaries, transfer, matrix] = codes.unwrap_or(0x02_02_02).to_be_bytes();
        ColorInfo {
            range: if full { ColorRange::Full } else { ColorRange::Limited },
            matrix: match matrix {
                1 => ColorMatrix::Bt709,
                5 => ColorMatrix::Bt601,
                6 => ColorMatrix::Smpte170m,
                9 | 10 => ColorMatrix::Bt2020,
                _ => ColorMatrix::Unspecified,
            },
            primaries,
            transfer,
        }
    }
    pub fn full_range() -> ColorInfo {
        ColorInfo { range: ColorRange::Full, ..ColorInfo::UNSPECIFIED }
    }
    /// Is the YUV data full range? (Unspecified counts as limited.)
    pub fn is_full(&self) -> bool {
        self.range == ColorRange::Full
    }
}
