//! The registry of formats, codecs and filters. Each crate contributes through a
//! `pub fn register(reg: &mut Registry)` function.
use crate::codec_id::{CodecId, MediaType};
use crate::error::{Error, Result};
use crate::io::{Input, Output};
use crate::options::Options;
use crate::packet::CodecParameters;
use crate::pixfmt::PixelFormat;
use crate::rational::Rational;
use crate::sample::SampleFormat;
use crate::traits::{Decoder, Demuxer, Encoder, EncoderConfig, Filter, Muxer};

/// Data handed to format probes.
pub struct ProbeData<'a> {
    /// The first bytes of the input (up to ~64 KiB; may be empty).
    pub buf: &'a [u8],
    pub filename: &'a str,
}

impl ProbeData<'_> {
    /// Lower-cased file extension without the dot.
    pub fn extension(&self) -> String {
        extension_of(self.filename)
    }
}

/// Lower-cased file extension of a path / URL (without the dot, empty when none).
pub fn extension_of(name: &str) -> String {
    let base = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let base = base.split(['?', '#']).next().unwrap_or(base);
    match base.rsplit_once('.') {
        Some((stem, ext)) if !stem.is_empty() => ext.to_ascii_lowercase(),
        _ => String::new(),
    }
}

/// Probe scores (same scale as ffmpeg).
pub const PROBE_MAX: u32 = 100;
/// Score to return when only the file extension matched.
pub const PROBE_EXTENSION: u32 = 50;

pub type ProbeFn = fn(&ProbeData) -> u32;
pub type OpenDemuxerFn = fn(Input, &Options) -> Result<Box<dyn Demuxer>>;
pub type CreateMuxerFn = fn(Output, &Options) -> Result<Box<dyn Muxer>>;
pub type MakeDecoderFn = fn(&CodecParameters, &Options) -> Result<Box<dyn Decoder>>;
pub type MakeEncoderFn = fn(&EncoderConfig) -> Result<Box<dyn Encoder>>;
pub type MakeFilterFn = fn(&Options) -> Result<Box<dyn Filter>>;

/// A container format: a demuxer, a muxer or both.
#[derive(Clone)]
pub struct FormatDesc {
    /// Short name (`mp4`, `matroska`, `wav`, ...). ffmpeg compatible where one exists.
    pub name: &'static str,
    /// Other names accepted by `-f` (e.g. `mov`, `m4a` for mp4).
    pub aliases: &'static [&'static str],
    pub long_name: &'static str,
    /// File extensions (lower-case, no dot) that select this format for output and
    /// boost the probe score for input.
    pub extensions: &'static [&'static str],
    /// Content sniffing. Return 0..=100.
    pub probe: Option<ProbeFn>,
    pub demuxer: Option<OpenDemuxerFn>,
    pub muxer: Option<CreateMuxerFn>,
    /// Encoder chosen when the user gives no `-c:v` (Unknown = no video).
    pub default_video: CodecId,
    /// Encoder chosen when the user gives no `-c:a` (Unknown = no audio).
    pub default_audio: CodecId,
    pub default_subtitle: CodecId,
    /// Codecs the muxer can store. Empty = no restriction.
    pub codecs: &'static [CodecId],
    /// The (de)muxer handles its own files (image sequences, lavfi, HLS): it is given
    /// `Input::null(url)` / `Output::null(url)` and uses `name()` as its URL.
    pub no_file: bool,
    /// Muxer wants codec headers out-of-band in `extradata` (mp4, matroska).
    pub global_header: bool,
    /// Optional: pick the default encoder from the output file name (image2: `.png` → png).
    pub guess_codec: Option<fn(filename: &str, media: MediaType) -> Option<CodecId>>,
}

impl FormatDesc {
    pub const fn new(name: &'static str, long_name: &'static str) -> FormatDesc {
        FormatDesc {
            name,
            aliases: &[],
            long_name,
            extensions: &[],
            probe: None,
            demuxer: None,
            muxer: None,
            default_video: CodecId::Unknown,
            default_audio: CodecId::Unknown,
            default_subtitle: CodecId::Unknown,
            codecs: &[],
            no_file: false,
            global_header: false,
            guess_codec: None,
        }
    }
    pub fn matches_name(&self, name: &str) -> bool {
        self.name == name || self.aliases.contains(&name)
    }
    pub fn supports_codec(&self, id: CodecId) -> bool {
        self.codecs.is_empty() || self.codecs.contains(&id)
    }
}

/// A codec implementation: a decoder, an encoder or both.
#[derive(Clone)]
pub struct CodecDesc {
    pub id: CodecId,
    /// Implementation name (usually `id.name()`; differs for alternative implementations).
    pub name: &'static str,
    pub long_name: &'static str,
    pub decoder: Option<MakeDecoderFn>,
    pub encoder: Option<MakeEncoderFn>,
    /// Pixel formats the encoder accepts, preferred first. Empty = any.
    pub pix_fmts: &'static [PixelFormat],
    /// Sample formats the encoder accepts, preferred first. Empty = any.
    pub sample_fmts: &'static [SampleFormat],
    /// Sample rates the encoder accepts. Empty = any.
    pub sample_rates: &'static [u32],
    /// Frame rates the encoder accepts; the nearest is taken unless `-force_fps` is given.
    /// Empty = any.
    pub frame_rates: &'static [Rational],
    /// Maximum channel count the encoder accepts (0 = unlimited).
    pub max_channels: u16,
    /// Higher wins when several implementations exist for one codec id.
    pub priority: i32,
}

impl CodecDesc {
    pub const fn new(id: CodecId, name: &'static str, long_name: &'static str) -> CodecDesc {
        CodecDesc {
            id,
            name,
            long_name,
            decoder: None,
            encoder: None,
            pix_fmts: &[],
            sample_fmts: &[],
            sample_rates: &[],
            frame_rates: &[],
            max_channels: 0,
            priority: 0,
        }
    }
    pub fn media_type(&self) -> MediaType {
        self.id.media_type()
    }
}

#[derive(Clone)]
pub struct FilterDesc {
    pub name: &'static str,
    pub description: &'static str,
    /// Names of the positional arguments, in order (`scale=640:480` → `w`, `h`).
    pub positional: &'static [&'static str],
    pub make: MakeFilterFn,
    /// `"V->V"`, `"A->A"`, `"VV->V"`, `"|->V"` (source), `"N->V"` (dynamic) ... for listings.
    pub signature: &'static str,
}

#[derive(Default, Clone)]
pub struct Registry {
    pub formats: Vec<FormatDesc>,
    pub codecs: Vec<CodecDesc>,
    pub filters: Vec<FilterDesc>,
}

impl Registry {
    pub fn new() -> Registry {
        Registry::default()
    }
    pub fn add_format(&mut self, f: FormatDesc) {
        self.formats.push(f);
    }
    pub fn add_codec(&mut self, c: CodecDesc) {
        self.codecs.push(c);
    }
    pub fn add_filter(&mut self, f: FilterDesc) {
        self.filters.push(f);
    }

    /// Find a demuxer by `-f` name.
    pub fn demuxer_by_name(&self, name: &str) -> Option<&FormatDesc> {
        self.formats.iter().find(|f| f.demuxer.is_some() && f.matches_name(name))
    }
    /// Find a muxer by `-f` name.
    pub fn muxer_by_name(&self, name: &str) -> Option<&FormatDesc> {
        self.formats.iter().find(|f| f.muxer.is_some() && f.matches_name(name))
    }
    /// Guess the output format from a file name.
    pub fn muxer_for_filename(&self, filename: &str) -> Option<&FormatDesc> {
        let ext = extension_of(filename);
        if ext.is_empty() {
            return None;
        }
        self.formats.iter().find(|f| f.muxer.is_some() && f.extensions.contains(&ext.as_str()))
    }
    /// Pick the best matching demuxer for some content.
    pub fn probe(&self, data: &ProbeData) -> Option<(&FormatDesc, u32)> {
        let ext = data.extension();
        let mut best: Option<(&FormatDesc, u32)> = None;
        for f in self.formats.iter().filter(|f| f.demuxer.is_some()) {
            let mut score = f.probe.map_or(0, |p| p(data)).min(PROBE_MAX);
            let ext_match = !ext.is_empty() && f.extensions.contains(&ext.as_str());
            if ext_match {
                // An extension match alone is a weak hint; together with content it wins ties.
                score = if score == 0 {
                    if f.probe.is_none() || data.buf.is_empty() {
                        PROBE_EXTENSION
                    } else {
                        PROBE_EXTENSION / 2
                    }
                } else {
                    score + 1
                };
            }
            if score > 0 && best.is_none_or(|(_, s)| score > s) {
                best = Some((f, score));
            }
        }
        best
    }

    /// Best decoder for a codec id.
    pub fn decoder(&self, id: CodecId) -> Option<&CodecDesc> {
        self.codecs.iter().filter(|c| c.id == id && c.decoder.is_some()).max_by_key(|c| c.priority)
    }
    /// Best encoder for a codec id.
    pub fn encoder(&self, id: CodecId) -> Option<&CodecDesc> {
        self.codecs.iter().filter(|c| c.id == id && c.encoder.is_some()).max_by_key(|c| c.priority)
    }
    /// Find an encoder by implementation name, codec name or alias (`libx264` → h264).
    pub fn encoder_by_name(&self, name: &str) -> Option<&CodecDesc> {
        if let Some(c) = self.codecs.iter().find(|c| c.encoder.is_some() && c.name == name) {
            return Some(c);
        }
        if let Some(c) = self.codecs.iter().find(|c| c.encoder.is_some() && served_by(name) == Some(c.name)) {
            return Some(c);
        }
        let id = CodecId::from_alias(name)?;
        // The name of a software library (`libx264`, `libx265`, ...) asks for a software
        // encoder with that library's kind of options (`-crf`, `-preset`): a hardware codec is
        // the answer only when nothing else encodes the codec.
        if name.starts_with("lib") {
            let hardware = |c: &&CodecDesc| c.name.ends_with("_videotoolbox") || c.name.ends_with("_at");
            let software = self
                .codecs
                .iter()
                .filter(|c| c.id == id && c.encoder.is_some() && !hardware(c))
                .max_by_key(|c| c.priority);
            if software.is_some() {
                return software;
            }
        }
        self.encoder(id)
    }
    pub fn decoder_by_name(&self, name: &str) -> Option<&CodecDesc> {
        if let Some(c) = self.codecs.iter().find(|c| c.decoder.is_some() && c.name == name) {
            return Some(c);
        }
        if let Some(c) = self.codecs.iter().find(|c| c.decoder.is_some() && served_by(name) == Some(c.name)) {
            return Some(c);
        }
        // The name of a library (`libdav1d`) asks for a decoder in software, as in ffmpeg, whose
        // hardware decoders all have names of their own.
        let id = CodecId::from_alias(name)?;
        let software = |c: &&CodecDesc| c.id == id && c.decoder.is_some() && !c.name.contains("videotoolbox");
        self.codecs.iter().filter(software).max_by_key(|c| c.priority).or_else(|| self.decoder(id))
    }
    pub fn filter(&self, name: &str) -> Option<&FilterDesc> {
        self.filters.iter().find(|f| f.name == name)
    }

    pub fn make_decoder(&self, params: &CodecParameters, opts: &Options) -> Result<Box<dyn Decoder>> {
        // Highest priority first; fall through to the next decoder when one cannot handle this
        // particular stream (e.g. a profile it does not implement).
        let mut cands: Vec<&CodecDesc> =
            self.codecs.iter().filter(|c| c.id == params.codec_id && c.decoder.is_some()).collect();
        cands.sort_by_key(|c| std::cmp::Reverse(c.priority));
        let mut first_err = None;
        for desc in cands {
            match (desc.decoder.unwrap())(params, opts) {
                Ok(d) => return Ok(d),
                Err(e @ Error::Unsupported(_)) => {
                    first_err.get_or_insert(e);
                }
                Err(e) => return Err(e),
            }
        }
        Err(first_err.unwrap_or_else(|| Error::not_found(format!("no decoder for codec '{}'", params.codec_id))))
    }

    /// Instantiate a filter from its name and argument string (`"640:480:flags=lanczos"`).
    pub fn make_filter(&self, name: &str, args: &str) -> Result<Box<dyn Filter>> {
        let desc = self.filter(name).ok_or_else(|| Error::not_found(format!("no such filter: '{name}'")))?;
        let opts = parse_filter_args(args, desc.positional);
        (desc.make)(&opts)
    }
}

/// The codec that answers to the name of a library because it takes the options of that library
/// and does with alpha what it does.
fn served_by(name: &str) -> Option<&'static str> {
    (name == "libvpx-vp9").then_some("libfffvp9")
}

/// Parse filter arguments: `:` separated, `key=value` or positional.
pub fn parse_filter_args(args: &str, positional: &[&str]) -> Options {
    let mut out = Options::new();
    if args.trim().is_empty() {
        return out;
    }
    let mut pos = 0;
    let mut named_seen = false;
    for part in crate::options::split_escaped(args, ':') {
        let is_named = match part.find('=') {
            Some(i) => {
                let key = &part[..i];
                // keys may start with a digit (`0m`) and contain '-' (`soft-knee`), but not start with '-'
                !key.is_empty()
                    && !key.starts_with('-')
                    && key.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
            }
            None => false,
        };
        if is_named {
            let (k, v) = part.split_once('=').unwrap();
            out.0.push((k.to_string(), crate::options::unescape(v)));
            named_seen = true;
        } else if !named_seen && pos < positional.len() {
            out.0.push((positional[pos].to_string(), crate::options::unescape(&part)));
            pos += 1;
        } else if let Some(last) = positional.last() {
            // Extra positional pieces belong to the last positional (e.g. expressions containing ':').
            if let Some(e) = out.0.iter_mut().rev().find(|(k, _)| k == last) {
                e.1.push(':');
                e.1.push_str(&crate::options::unescape(&part));
            } else {
                out.0.push((part.trim().to_string(), String::new()));
            }
        } else {
            // Flag style argument without a value.
            out.0.push((part.trim().to_string(), String::new()));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_name_of_a_library_is_a_decoder_in_software() {
        let desc = |id, name, priority| CodecDesc {
            id,
            name,
            long_name: name,
            decoder: Some(|_, _| Err(Error::Eof)),
            encoder: None,
            pix_fmts: &[],
            sample_fmts: &[],
            sample_rates: &[],
            frame_rates: &[],
            max_channels: 0,
            priority,
        };
        let mut r = Registry::default();
        r.codecs.push(desc(CodecId::Av1, "av1_videotoolbox", 10));
        r.codecs.push(desc(CodecId::Av1, "av1", 0));
        r.codecs.push(desc(CodecId::Vp9, "vp9_videotoolbox", 10));
        let name = |n: &str| r.decoder_by_name(n).map(|d| d.name);
        assert_eq!(name("libdav1d"), Some("av1"));
        assert_eq!(name("av1_videotoolbox"), Some("av1_videotoolbox"));
        // (better the system's decoder than none)
        assert_eq!(name("libvpx-vp9"), Some("vp9_videotoolbox"));
        assert_eq!(r.decoder(CodecId::Av1).unwrap().name, "av1_videotoolbox");
    }

    #[test]
    fn filter_args() {
        let o = parse_filter_args("0m=1 2 1:soft-knee=6:x=-1", &[]);
        assert_eq!((o.get("0m"), o.get("soft-knee"), o.get("x")), (Some("1 2 1"), Some("6"), Some("-1")));
        let o = parse_filter_args("640:480:flags=lanczos", &["w", "h"]);
        assert_eq!(o.get("w"), Some("640"));
        assert_eq!(o.get("h"), Some("480"));
        assert_eq!(o.get("flags"), Some("lanczos"));
        let o = parse_filter_args("w=iw/2:h=-1", &["w", "h"]);
        assert_eq!(o.get("w"), Some("iw/2"));
        assert_eq!(extension_of("/a/b/Movie.MP4"), "mp4");
        assert_eq!(extension_of(".hidden"), "");
    }
}
