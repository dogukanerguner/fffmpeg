//! Decoded media: video pictures and audio sample blocks.
use crate::error::{Error, Result};
use crate::options::Metadata;
use crate::pixfmt::{ColorInfo, PixelFormat};
use crate::rational::Rational;
use crate::sample::{AudioData, SampleFormat};
use crate::samples::Samples;

/// One plane of a picture. Rows are `stride` bytes apart; `stride` may exceed the
/// visible row size.
#[derive(Clone, Debug, PartialEq)]
pub struct Plane {
    pub data: Samples,
    pub stride: usize,
}

impl Plane {
    #[inline]
    pub fn row(&self, y: usize) -> &[u8] {
        &self.data[y * self.stride..(y + 1) * self.stride]
    }
    #[inline]
    pub fn row_mut(&mut self, y: usize) -> &mut [u8] {
        &mut self.data[y * self.stride..(y + 1) * self.stride]
    }
    pub fn rows(&self) -> std::slice::ChunksExact<'_, u8> {
        self.data.chunks_exact(self.stride.max(1))
    }
    pub fn rows_mut(&mut self) -> std::slice::ChunksExactMut<'_, u8> {
        self.data.chunks_exact_mut(self.stride.max(1))
    }
}

/// `n` bytes with unspecified contents, for buffers that are overwritten completely
/// before anything reads them. Skipping the zero fill matters for full frames: zeroed
/// megabyte-sized blocks come back from the allocator as untouched pages and every
/// one of them faults on first use.
pub fn bytes_for_overwrite(n: usize) -> Vec<u8> {
    bytes_for_overwrite_in(n, n)
}

/// [`bytes_for_overwrite`] with room for `capacity` bytes in all.
pub fn bytes_for_overwrite_in(n: usize, capacity: usize) -> Vec<u8> {
    let mut v: Vec<u8> = Vec::with_capacity(capacity.max(n));
    // SAFETY: the capacity is at least `n` and `u8` has no invalid values or destructor; callers
    // write every byte before the buffer is read (see the call sites).
    #[allow(clippy::uninit_vec)]
    unsafe {
        v.set_len(n)
    };
    v
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PictureType {
    #[default]
    Unknown,
    I,
    P,
    B,
    /// P with global motion (MPEG-4 part 2).
    S,
}

/// What the colours of a picture with transparency are (ffmpeg's `alpha_mode`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AlphaMode {
    /// Nobody said so: the filters take it for what they need.
    #[default]
    Unspecified,
    Premultiplied,
    Straight,
}

#[derive(Clone, Debug)]
pub struct VideoFrame {
    pub format: PixelFormat,
    pub width: usize,
    pub height: usize,
    pub planes: Vec<Plane>,
    /// Presentation timestamp in `time_base` units.
    pub pts: Option<i64>,
    /// Duration in `time_base` units (0 = unknown).
    pub duration: i64,
    pub time_base: Rational,
    pub key: bool,
    pub pict_type: PictureType,
    pub color: ColorInfo,
    /// Whether the colours are multiplied by the alpha plane.
    pub alpha: AlphaMode,
    /// Where the chroma samples sit: 0 unknown, 1 left, 2 center (ffmpeg's numbers).
    pub chroma_loc: u8,
    /// Field order of an interlaced frame: 0 progressive, 1 top field first, 2 bottom.
    pub field: u8,
    /// How long the picture stands, in microseconds, if none follows it and the container
    /// does not say (0: `duration` counts): the time between the two frames before.
    pub hold_us: i64,
    /// Sample (pixel) aspect ratio; 0/1 or 1/1 = square.
    pub sar: Rational,
    /// Per-frame metadata set by analysis filters (`lavfi.scene_score`, ...). `None`
    /// for the usual frame without any.
    pub metadata: Option<Box<Metadata>>,
    /// How the source stream coded this picture, when the decoder was asked to tell
    /// (see [`crate::hints`]). A filter that builds new frames leaves this empty.
    pub hints: Option<std::sync::Arc<crate::hints::MbHints>>,
    /// What the stream says of the screen the picture is made for.
    pub hdr: Option<std::sync::Arc<crate::Hdr>>,
}

impl VideoFrame {
    /// Allocate a zero-filled frame with tight strides.
    pub fn new(format: PixelFormat, width: usize, height: usize) -> VideoFrame {
        let n = format.desc().planes as usize;
        let planes = (0..n)
            .map(|p| {
                let stride = format.plane_row_bytes(p, width);
                Plane { data: vec![0u8; stride * format.plane_height(p, height)].into(), stride }
            })
            .collect();
        VideoFrame {
            alpha: AlphaMode::Unspecified,
            format,
            width,
            height,
            planes,
            pts: None,
            duration: 0,
            time_base: Rational::new(1, 25),
            key: true,
            pict_type: PictureType::Unknown,
            color: ColorInfo::UNSPECIFIED,
            chroma_loc: 0,
            field: 0,
            hold_us: 0,
            sar: Rational::new(1, 1),
            metadata: None,
            hints: None,
            hdr: None,
        }
    }

    /// [`VideoFrame::new`] with unspecified pixels: the caller must overwrite every plane
    /// completely.
    pub fn for_overwrite(format: PixelFormat, width: usize, height: usize) -> VideoFrame {
        let mut f = VideoFrame::new(format, 0, 0);
        (f.width, f.height) = (width, height);
        for (i, p) in f.planes.iter_mut().enumerate() {
            p.stride = format.plane_row_bytes(i, width);
            let n = p.stride * format.plane_height(i, height);
            // the other planes may end up behind the first (`into_packed_bytes`)
            let room = if i == 0 { format.image_size(width, height) } else { n };
            p.data = bytes_for_overwrite_in(n, room).into();
        }
        f
    }

    /// Allocate a black frame (correct black for YUV formats).
    pub fn black(format: PixelFormat, width: usize, height: usize) -> VideoFrame {
        let mut f = VideoFrame::new(format, width, height);
        f.fill_black();
        f
    }

    pub fn fill_black(&mut self) {
        use crate::pixfmt::PixelKind::*;
        let d = self.format.desc();
        let full = self.color.is_full();
        let shift = d.depth.saturating_sub(8) as u32;
        let y_black: u16 = if full { 0 } else { 16 << shift };
        let c_mid: u16 = 128 << shift;
        let a_max: u16 = ((1u32 << d.depth) - 1) as u16;
        let fill = |p: &mut Plane, v: u16, wide: bool| {
            if wide {
                for c in p.data.chunks_exact_mut(2) {
                    c.copy_from_slice(&v.to_le_bytes());
                }
            } else {
                p.data.fill(v as u8);
            }
        };
        let wide = d.depth > 8;
        match d.kind {
            PlanarYuv => {
                for (i, p) in self.planes.iter_mut().enumerate() {
                    let v = match i {
                        0 => y_black,
                        3 => a_max,
                        _ => c_mid,
                    };
                    fill(p, v, wide);
                }
            }
            SemiPlanarYuv => {
                let (y_v, c_v) =
                    if self.format == PixelFormat::P010le { (y_black << 6, c_mid << 6) } else { (y_black, c_mid) };
                fill(&mut self.planes[0], y_v, wide);
                fill(&mut self.planes[1], c_v, wide);
            }
            PackedYuv => {
                let (yo, _) = if self.format == PixelFormat::Yuyv422 { (0, 1) } else { (1, 0) };
                for c in self.planes[0].data.chunks_exact_mut(2) {
                    c[yo] = y_black as u8;
                    c[1 - yo] = 128;
                }
            }
            Gray => {
                self.planes[0].data.fill(0);
                if self.format == PixelFormat::Ya8 {
                    for c in self.planes[0].data.chunks_exact_mut(2) {
                        c[1] = 255;
                    }
                }
            }
            PackedRgb => {
                self.planes[0].data.fill(0);
                if d.alpha {
                    let bps = self.format.bytes_per_sample();
                    let comps = d.components as usize;
                    let a_idx = match self.format {
                        PixelFormat::Argb | PixelFormat::Abgr => 0,
                        _ => comps - 1,
                    };
                    for px in self.planes[0].data.chunks_exact_mut(comps * bps) {
                        for b in &mut px[a_idx * bps..(a_idx + 1) * bps] {
                            *b = 0xff;
                        }
                    }
                }
            }
            PlanarRgb => {
                for (i, p) in self.planes.iter_mut().enumerate() {
                    p.data.fill(if i == 3 { 255 } else { 0 });
                }
            }
            Palette => {
                self.planes[0].data.fill(0);
                self.planes[1].data.fill(0);
                self.planes[1].data[3] = 255;
            }
            Mono => {
                let v = if self.format == PixelFormat::MonoWhite { 0xff } else { 0 };
                self.planes[0].data.fill(v);
            }
        }
    }

    /// Copy timing / colour properties (not the pixels) from another frame.
    pub fn copy_props(&mut self, src: &VideoFrame) {
        self.pts = src.pts;
        self.duration = src.duration;
        self.time_base = src.time_base;
        self.key = src.key;
        self.pict_type = src.pict_type;
        self.sar = src.sar;
        self.field = src.field;
        self.hold_us = src.hold_us;
        self.chroma_loc = if self.format == src.format { src.chroma_loc } else { 0 };
        if src.metadata.is_some() || self.metadata.is_some() {
            self.metadata = src.metadata.clone();
        }
        self.color = src.color;
        self.alpha = src.alpha;
        self.hdr = src.hdr.clone();
    }

    /// Serialise as tightly packed planes (the rawvideo / yuv4mpeg layout).
    pub fn to_packed_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.format.image_size(self.width, self.height));
        self.write_packed(&mut out);
        out
    }

    /// [`VideoFrame::to_packed_bytes`] that consumes the frame: the first plane's buffer
    /// becomes the result and only the other planes are appended.
    pub fn into_packed_bytes(mut self) -> Vec<u8> {
        let total = self.format.image_size(self.width, self.height);
        let rb0 = self.format.plane_row_bytes(0, self.width);
        let size0 = rb0 * self.format.plane_height(0, self.height);
        if self.planes.is_empty() || self.planes[0].stride != rb0 || self.planes[0].data.len() < size0 {
            return self.to_packed_bytes();
        }
        if self.planes[0].data.is_lent() {
            return self.to_packed_bytes();
        }
        let mut out = std::mem::take(&mut self.planes[0].data).into_vec();
        out.truncate(size0);
        out.reserve_exact(total.saturating_sub(size0));
        for (i, p) in self.planes.iter().enumerate().skip(1) {
            let rb = self.format.plane_row_bytes(i, self.width);
            let h = self.format.plane_height(i, self.height);
            if p.stride == rb {
                out.extend_from_slice(&p.data[..rb * h]);
            } else {
                for y in 0..h {
                    out.extend_from_slice(&p.data[y * p.stride..y * p.stride + rb]);
                }
            }
        }
        out
    }

    /// The planes themselves if they are tightly packed, otherwise the frame again.
    pub fn into_plane_vecs(mut self) -> std::result::Result<Vec<Vec<u8>>, VideoFrame> {
        let packed = |(i, p): (usize, &Plane)| {
            p.stride == self.format.plane_row_bytes(i, self.width)
                && p.data.len() >= p.stride * self.format.plane_height(i, self.height)
        };
        if self.planes.is_empty() || !self.planes.iter().enumerate().all(packed) {
            return Err(self);
        }
        let size = |i| self.format.plane_row_bytes(i, self.width) * self.format.plane_height(i, self.height);
        for (i, p) in self.planes.iter_mut().enumerate() {
            p.data.truncate(size(i));
        }
        Ok(self.planes.into_iter().map(|p| p.data.into_vec()).collect())
    }

    pub fn write_packed(&self, out: &mut Vec<u8>) {
        for (i, p) in self.planes.iter().enumerate() {
            let rb = self.format.plane_row_bytes(i, self.width);
            let h = self.format.plane_height(i, self.height);
            if p.stride == rb {
                out.extend_from_slice(&p.data[..rb * h]);
            } else {
                for y in 0..h {
                    out.extend_from_slice(&p.data[y * p.stride..y * p.stride + rb]);
                }
            }
        }
    }

    /// Build a frame from tightly packed planes (inverse of [`VideoFrame::to_packed_bytes`]).
    pub fn from_packed_bytes(format: PixelFormat, width: usize, height: usize, data: &[u8]) -> Result<VideoFrame> {
        let need = format.image_size(width, height);
        if data.len() < need {
            return Err(Error::invalid(format!("raw picture too small: {} < {}", data.len(), need)));
        }
        let mut off = 0;
        let n = format.desc().planes as usize;
        let mut planes = Vec::with_capacity(n);
        for p in 0..n {
            let stride = format.plane_row_bytes(p, width);
            let size = stride * format.plane_height(p, height);
            planes.push(Plane { data: data[off..off + size].to_vec().into(), stride });
            off += size;
        }
        let mut f = VideoFrame::new(PixelFormat::Gray8, 0, 0);
        f.format = format;
        f.width = width;
        f.height = height;
        f.planes = planes;
        Ok(f)
    }

    /// A frame around tightly packed planes, taken over as they are.
    pub fn from_plane_vecs(format: PixelFormat, width: usize, height: usize, data: Vec<Vec<u8>>) -> Result<VideoFrame> {
        let mut f = VideoFrame::new(format, 0, 0);
        (f.width, f.height) = (width, height);
        if data.len() != f.planes.len() {
            return Err(Error::invalid(format!("raw picture of {} planes instead of {}", data.len(), f.planes.len())));
        }
        for (i, (p, data)) in f.planes.iter_mut().zip(data).enumerate() {
            p.stride = format.plane_row_bytes(i, width);
            if data.len() != p.stride * format.plane_height(i, height) {
                return Err(Error::invalid(format!("raw picture: wrong size of plane {i}")));
            }
            p.data = data.into();
        }
        Ok(f)
    }

    /// Like [`VideoFrame::from_packed_bytes`], but takes the buffer: the first plane keeps
    /// its allocation, so only the remaining planes are copied.
    pub fn from_packed_vec(format: PixelFormat, width: usize, height: usize, mut data: Vec<u8>) -> Result<VideoFrame> {
        let need = format.image_size(width, height);
        if data.len() < need {
            return Err(Error::invalid(format!("raw picture too small: {} < {}", data.len(), need)));
        }
        let n = format.desc().planes as usize;
        let size0 = format.plane_row_bytes(0, width) * format.plane_height(0, height);
        let mut rest = Vec::with_capacity(n.saturating_sub(1));
        let mut off = size0;
        for p in 1..n {
            let stride = format.plane_row_bytes(p, width);
            let size = stride * format.plane_height(p, height);
            rest.push(Plane { data: data[off..off + size].to_vec().into(), stride });
            off += size;
        }
        data.truncate(size0);
        let mut planes = Vec::with_capacity(n);
        planes.push(Plane { data: data.into(), stride: format.plane_row_bytes(0, width) });
        planes.extend(rest);
        let mut f = VideoFrame::new(PixelFormat::Gray8, 0, 0);
        f.format = format;
        f.width = width;
        f.height = height;
        f.planes = planes;
        Ok(f)
    }
}

#[derive(Clone, Debug)]
pub struct AudioFrame {
    pub data: AudioData,
    pub sample_rate: u32,
    /// Timestamp of the first sample in `time_base` units.
    pub pts: Option<i64>,
    pub time_base: Rational,
    /// Speaker positions as an ffmpeg channel mask (see `sample::channel_mask_names`);
    /// 0 = unknown, the default layout of the channel count is assumed.
    pub channel_mask: u64,
    /// Mix levels the stream recommends for a downmix: centre, surround, LFE (AC-3).
    pub downmix: Option<[f32; 3]>,
    /// Gain that is still to be applied if the samples pass through an integer sample
    /// format: the normalisation of a channel mixing matrix, which (like ffmpeg) is
    /// only applied then. 1.0 = none.
    pub int_gain: f32,
    /// When not empty: the frame is several frames merged into one, and these are
    /// their lengths in samples, in order. ffmpeg would have passed them on one by
    /// one, which matters where its processing depends on the frame boundaries (the
    /// output blocks of `aresample`, and the conversion of floating point to 16-bit
    /// integers, see [`AudioData::convert_swr_blocks`]). A filter that builds new
    /// frames simply leaves this empty.
    pub blocks: Vec<u32>,
    /// ffmpeg would hold these samples in a *planar* floating-point format at this
    /// point: they come from a decoder that produces one (MP3, AAC, AC-3 ...) or from
    /// the resampler. Its conversion to 16-bit integers depends on that on AArch64
    /// (see [`AudioData::convert_swr_blocks`]).
    pub planar_float: bool,
    /// Per-frame metadata set by analysis filters (`lavfi.astats...`); usually `None`.
    pub metadata: Option<Box<Metadata>>,
}

impl AudioFrame {
    pub fn new(data: AudioData, sample_rate: u32) -> AudioFrame {
        AudioFrame {
            data,
            sample_rate,
            pts: None,
            time_base: Rational::new(1, sample_rate.max(1) as i64),
            channel_mask: 0,
            downmix: None,
            int_gain: 1.0,
            blocks: Vec::new(),
            planar_float: false,
            metadata: None,
        }
    }
    pub fn silence(format: SampleFormat, channels: usize, samples: usize, sample_rate: u32) -> AudioFrame {
        AudioFrame::new(AudioData::new(format, channels, samples), sample_rate)
    }
    /// The `len` samples from `at` on as a frame of their own.
    pub fn part(&self, at: usize, len: usize) -> AudioFrame {
        let unit = Rational::new(1, self.sample_rate.max(1) as i64);
        let mut blocks = Vec::new();
        let mut from = 0usize;
        for b in self.blocks.iter().map(|b| *b as usize) {
            let (lo, hi) = (from.max(at), (from + b).min(at + len));
            if hi > lo {
                blocks.push((hi - lo) as u32);
            }
            from += b;
        }
        AudioFrame {
            data: self.data.slice(at, len),
            pts: self.pts.map(|p| p + crate::rational::rescale(at as i64, unit, self.time_base)),
            blocks,
            metadata: self.metadata.clone(),
            ..*self
        }
    }
    pub fn format(&self) -> SampleFormat {
        self.data.format()
    }
    pub fn channels(&self) -> usize {
        self.data.channels()
    }
    /// Samples per channel.
    pub fn samples(&self) -> usize {
        self.data.samples()
    }
    /// Duration in `time_base` units.
    pub fn duration(&self) -> i64 {
        crate::rational::rescale(
            self.samples() as i64,
            Rational::new(1, self.sample_rate.max(1) as i64),
            self.time_base,
        )
    }
}

#[derive(Clone, Debug)]
pub enum Frame {
    Video(VideoFrame),
    Audio(AudioFrame),
}

/// Set `key` in a frame's metadata dictionary (creating it on first use).
pub fn meta_set(slot: &mut Option<Box<Metadata>>, key: &str, value: impl Into<String>) {
    let m = slot.get_or_insert_with(Default::default);
    let value = value.into();
    if let Some(e) = m.0.iter_mut().find(|(k, _)| k == key) {
        e.1 = value;
    } else {
        m.0.push((key.to_string(), value));
    }
}

impl Frame {
    /// The frame's metadata dictionary, if it has one.
    pub fn metadata(&self) -> Option<&Metadata> {
        match self {
            Frame::Video(v) => v.metadata.as_deref(),
            Frame::Audio(a) => a.metadata.as_deref(),
        }
    }
    pub fn metadata_slot(&mut self) -> &mut Option<Box<Metadata>> {
        match self {
            Frame::Video(v) => &mut v.metadata,
            Frame::Audio(a) => &mut a.metadata,
        }
    }
    /// Set one metadata entry (exact key match; an existing entry is replaced in place).
    pub fn set_meta(&mut self, key: &str, value: impl Into<String>) {
        meta_set(self.metadata_slot(), key, value)
    }
    pub fn pts(&self) -> Option<i64> {
        match self {
            Frame::Video(v) => v.pts,
            Frame::Audio(a) => a.pts,
        }
    }
    pub fn set_pts(&mut self, pts: Option<i64>) {
        match self {
            Frame::Video(v) => v.pts = pts,
            Frame::Audio(a) => a.pts = pts,
        }
    }
    pub fn time_base(&self) -> Rational {
        match self {
            Frame::Video(v) => v.time_base,
            Frame::Audio(a) => a.time_base,
        }
    }
    /// Change the time base, rescaling pts (and video duration).
    pub fn rescale_ts(&mut self, tb: Rational) {
        use crate::rational::rescale;
        match self {
            Frame::Video(v) => {
                v.pts = v.pts.map(|p| rescale(p, v.time_base, tb));
                v.duration = rescale(v.duration, v.time_base, tb);
                v.time_base = tb;
            }
            Frame::Audio(a) => {
                a.pts = a.pts.map(|p| rescale(p, a.time_base, tb));
                a.time_base = tb;
            }
        }
    }
    pub fn is_video(&self) -> bool {
        matches!(self, Frame::Video(_))
    }
    pub fn is_audio(&self) -> bool {
        matches!(self, Frame::Audio(_))
    }
    pub fn into_video(self) -> Result<VideoFrame> {
        match self {
            Frame::Video(v) => Ok(v),
            _ => Err(Error::invalid("expected a video frame")),
        }
    }
    pub fn into_audio(self) -> Result<AudioFrame> {
        match self {
            Frame::Audio(a) => Ok(a),
            _ => Err(Error::invalid("expected an audio frame")),
        }
    }
}
