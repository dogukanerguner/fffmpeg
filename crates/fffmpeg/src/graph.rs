//! Filter graph: parsing of ffmpeg filtergraph descriptions and a push based executor.
use fffmpeg_core::expr::Expr;
use fffmpeg_core::flog;
use fffmpeg_core::pixconv;
use fffmpeg_core::pixfmt::PixelKind;
use fffmpeg_core::traits::{Filter, FilterOutput, LinkInfo};
use fffmpeg_core::{
    AudioData, ColorInfo, ColorMatrix, ColorRange, Error, Frame, MediaType, PixelFormat, Registry, Result, SampleFormat,
};
use std::collections::VecDeque;
use std::sync::Arc;

/// One filter instance in a parsed description.
#[derive(Debug, Clone, PartialEq)]
pub struct ParsedFilter {
    pub name: String,
    /// The name given to the instance: `a` in `scale@a=...`.
    pub instance: Option<String>,
    pub args: String,
    pub in_labels: Vec<String>,
    pub out_labels: Vec<String>,
}

/// The description from the chain that holds position `at` on, for a message about it.
fn chain_start(s: &[char], at: usize) -> String {
    let start = s[..at].iter().rposition(|&c| c == ';').map_or(0, |p| p + 1);
    s[start..].iter().collect()
}

/// Parse a filtergraph description into chains of filters.
pub fn parse_graph(desc: &str) -> Result<Vec<Vec<ParsedFilter>>> {
    let s: Vec<char> = desc.chars().collect();
    let mut i = 0;
    let mut chains = Vec::new();
    let mut chain: Vec<ParsedFilter> = Vec::new();
    let skip_ws = |i: &mut usize| {
        while *i < s.len() && s[*i].is_whitespace() {
            *i += 1;
        }
    };
    let read_labels = |i: &mut usize| -> Result<Vec<String>> {
        let mut labels = Vec::new();
        loop {
            while *i < s.len() && s[*i].is_whitespace() {
                *i += 1;
            }
            if *i < s.len() && s[*i] == '[' {
                let start = *i + 1;
                let Some(end) = s[start..].iter().position(|&c| c == ']') else {
                    let (c, open) = (crate::fail::ctx("AVFilterGraph"), s[start - 1..].iter().collect::<String>());
                    let chain = chain_start(&s, start - 1);
                    return Err(Error::arg(format!(
                        "{c} Mismatched '[' found in the following: \"{open}\".\n\
                         {c} Error parsing a filter description around: \n\
                         {c} Error parsing filterchain '{chain}' around: "
                    )));
                };
                labels.push(s[start..start + end].iter().collect::<String>().trim().to_string());
                *i = start + end + 1;
            } else {
                return Ok(labels);
            }
        }
    };
    loop {
        skip_ws(&mut i);
        if i >= s.len() {
            break;
        }
        let in_labels = read_labels(&mut i)?;
        skip_ws(&mut i);
        // name
        let start = i;
        while i < s.len() && !matches!(s[i], '=' | ',' | ';' | '[') && !s[i].is_whitespace() {
            i += 1;
        }
        let mut name: String = s[start..i].iter().collect();
        let mut instance = None;
        if let Some(at) = name.find('@') {
            instance = Some(name.split_off(at).split_off(1));
        }
        if name.is_empty() {
            return Err(Error::not_found("no such filter: ''"));
        }
        skip_ws(&mut i);
        let mut args = String::new();
        if i < s.len() && s[i] == '=' {
            i += 1;
            // The graph takes off one level of quotes and escapes, the filter's option
            // string is parsed with a second one. White space at the ends does not count
            // unless it is quoted or escaped.
            skip_ws(&mut i);
            let mut kept = 0;
            while i < s.len() && !matches!(s[i], ',' | ';' | '[') {
                match s[i] {
                    '\\' if i + 1 < s.len() => {
                        args.push(s[i + 1]);
                        i += 2;
                        kept = args.len();
                    }
                    '\'' => {
                        i += 1;
                        while i < s.len() && s[i] != '\'' {
                            args.push(s[i]);
                            i += 1;
                        }
                        i += 1;
                        kept = args.len();
                    }
                    c => {
                        args.push(c);
                        i += 1;
                        if !c.is_whitespace() {
                            kept = args.len();
                        }
                    }
                }
            }
            args.truncate(kept);
        }
        let out_labels = read_labels(&mut i)?;
        chain.push(ParsedFilter { name, instance, args, in_labels, out_labels });
        skip_ws(&mut i);
        if i >= s.len() {
            break;
        }
        match s[i] {
            ',' => i += 1,
            ';' => {
                i += 1;
                chains.push(std::mem::take(&mut chain));
            }
            _ => {
                let c = crate::fail::ctx("AVFilterGraph");
                let (chain, rest) = (chain_start(&s, i), s[i..].iter().collect::<String>());
                return Err(Error::arg(format!(
                    "{c} Trailing garbage after a filter: {rest}\n\
                     {c} Error parsing filterchain '{chain}' around: {rest}"
                )));
            }
        }
    }
    if !chain.is_empty() {
        chains.push(chain);
    }
    if chains.is_empty() {
        return Err(Error::arg(format!(
            "{} No filters specified in the graph description",
            crate::fail::ctx("AVFilterGraph")
        )));
    }
    Ok(chains)
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Target {
    None,
    Node(usize, usize),
    Output(usize),
}

struct Node {
    name: String,
    filter: Box<dyn Filter>,
    in_media: Vec<MediaType>,
    out_media: Vec<MediaType>,
    in_info: Vec<Option<LinkInfo>>,
    /// What the links carry before the conversion to `in_info`.
    fed: Vec<Option<LinkInfo>>,
    /// The colour range the pictures of a pad are converted to.
    in_range: Vec<Option<ColorRange>>,
    /// The matrix that the pictures of an input are converted to (several video inputs).
    in_matrix: Vec<Option<ColorMatrix>>,
    /// The scalers in front of this node were asked for full range already.
    asked_range: bool,
    in_connected: Vec<bool>,
    in_eof: Vec<bool>,
    out_links: Vec<Target>,
    out_info: Vec<LinkInfo>,
    configured: bool,
    finished: bool,
    /// Presentation time (seconds) of the last frame a source produced.
    source_time: f64,
    /// Log prefix of this instance (`Parsed_scale_0 @ 0x…`).
    log_ctx: Arc<str>,
    /// Timeline editing: the `enable` expression and the number of frames seen.
    enable: Option<Expr>,
    frames_in: u64,
    /// The inputs have ended but the filter goes on producing (see `Filter::has_tail`).
    tail: bool,
    /// An inserted converter that keeps the sample format of its input: told on the
    /// first frame.
    adopt_fmt: bool,
    /// The filter goes by ffmpeg's audio frames (`Filter::wants_source_frames`).
    split_blocks: bool,
    /// The sample formats that ffmpeg's filter takes (nothing: any).
    sample_fmts: Vec<SampleFormat>,
}

/// Filters that support timeline editing (`enable=`) in ffmpeg.
const TIMELINE: &[&str] = &[
    "=",
    "aap",
    "acrusher",
    "adeclick",
    "adeclip",
    "adecorrelate",
    "adelay",
    "adenorm",
    "aderivative",
    "adrc",
    "adynamicequalizer",
    "adynamicsmooth",
    "aemphasis",
    "aeval",
    "aexciter",
    "afade",
    "afftdn",
    "afftfilt",
    "afir",
    "afreqshift",
    "afwtdn",
    "agate",
    "aintegral",
    "alatency",
    "alimiter",
    "allpass",
    "ametadata",
    "anequalizer",
    "anlmf",
    "anlms",
    "apad",
    "aperms",
    "aphaseshift",
    "apsnr",
    "apsyclip",
    "arls",
    "arnndn",
    "asdr",
    "asetnsamples",
    "asidedata",
    "asisdr",
    "asoftclip",
    "asubcut",
    "asupercut",
    "asuperpass",
    "asuperstop",
    "atilt",
    "bandpass",
    "bandreject",
    "bass",
    "biquad",
    "compensationdelay",
    "crossfeed",
    "crystalizer",
    "dcshift",
    "dialoguenhance",
    "dynaudnorm",
    "equalizer",
    "extrastereo",
    "highpass",
    "highshelf",
    "lowpass",
    "lowshelf",
    "sidechaingate",
    "silenceremove",
    "stereotools",
    "stereowiden",
    "tiltshelf",
    "treble",
    "tremolo",
    "vibrato",
    "virtualbass",
    "volume",
    "alphamerge",
    "amplify",
    "atadenoise",
    "avgblur",
    "backgroundkey",
    "bbox",
    "bilateral",
    "blend",
    "bm3d",
    "boxblur",
    "bwdif",
    "cas",
    "chromahold",
    "chromakey",
    "chromanr",
    "chromashift",
    "codecview",
    "colorbalance",
    "colorchannelmixer",
    "colorcontrast",
    "colorcorrect",
    "colorize",
    "colorkey",
    "colorhold",
    "colorlevels",
    "colormap",
    "colormatrix",
    "colorspace",
    "colortemperature",
    "convolution",
    "convolve",
    "corr",
    "cropdetect",
    "curves",
    "dblur",
    "dctdnoiz",
    "deband",
    "deblock",
    "deconvolve",
    "dedot",
    "deflate",
    "delogo",
    "despill",
    "dilation",
    "displace",
    "drawbox",
    "drawgrid",
    "drawtext",
    "edgedetect",
    "eq",
    "erosion",
    "estdif",
    "exposure",
    "fade",
    "feedback",
    "fftdnoiz",
    "fftfilt",
    "fieldorder",
    "fillborders",
    "floodfill",
    "framestep",
    "fspp",
    "gblur",
    "geq",
    "gradfun",
    "grayworld",
    "greyedge",
    "guided",
    "haldclut",
    "hflip",
    "histeq",
    "hqdn3d",
    "hsvhold",
    "hsvkey",
    "hue",
    "huesaturation",
    "hysteresis",
    "il",
    "inflate",
    "kirsch",
    "lagfun",
    "latency",
    "lenscorrection",
    "limitdiff",
    "limiter",
    "lumakey",
    "lut",
    "lut1d",
    "lut2",
    "lut3d",
    "lutrgb",
    "lutyuv",
    "maskedclamp",
    "maskedmax",
    "maskedmerge",
    "maskedmin",
    "maskedthreshold",
    "maskfun",
    "median",
    "metadata",
    "midequalizer",
    "mix",
    "monochrome",
    "morpho",
    "msad",
    "multiply",
    "negate",
    "nlmeans",
    "nnedi",
    "noise",
    "normalize",
    "oscilloscope",
    "overlay",
    "owdenoise",
    "perms",
    "perspective",
    "phase",
    "pixelize",
    "pixscope",
    "pp7",
    "premultiply",
    "prewitt",
    "pseudocolor",
    "psnr",
    "qp",
    "readeia608",
    "removegrain",
    "removelogo",
    "rgbashift",
    "roberts",
    "rotate",
    "sab",
    "scharr",
    "scroll",
    "selectivecolor",
    "shear",
    "shuffleframes",
    "shufflepixels",
    "shuffleplanes",
    "sidedata",
    "smartblur",
    "sobel",
    "spp",
    "ssim",
    "swaprect",
    "swapuv",
    "tblend",
    "threshold",
    "thumbnail",
    "tlut2",
    "tmedian",
    "tmidequalizer",
    "tmix",
    "unpremultiply",
    "unsharp",
    "uspp",
    "vaguedenoiser",
    "varblur",
    "vflip",
    "vibrance",
    "vif",
    "vignette",
    "w3fdif",
    "xcorrelate",
    "xmedian",
    "xpsnr",
    "yadif",
    "yadif_videotoolbox",
    "yaepblur",
];

/// Variables of an `enable` expression.
const ENABLE_VARS: &[&str] = &["t", "n", "pos", "w", "h"];

/// Run `f` with the log prefix of a filter instance installed (see `fffmpeg_core::flog`).
#[inline]
fn in_ctx<R>(ctx: &Arc<str>, f: impl FnOnce() -> R) -> R {
    let prev = flog::set_context(Some(ctx.clone()));
    let r = f();
    flog::set_context(prev);
    r
}

/// An unconnected input pad of the graph.
pub struct GraphInput {
    pub label: Option<String>,
    /// How ffmpeg's messages name the pad.
    pub pad_name: String,
    pub media: MediaType,
    target: Target,
    info: Option<LinkInfo>,
    eof: bool,
}

/// An unconnected output pad of the graph.
pub struct GraphOutput {
    pub label: Option<String>,
    /// The filter it belongs to, and which of its outputs it is.
    pub from: (String, usize),
    pub media: MediaType,
    /// Format of the frames delivered on this output; valid after `configure`.
    pub info: Option<LinkInfo>,
    /// Restrict the pixel format of this output (encoder constraint).
    pub accept: Option<Vec<PixelFormat>>,
    /// YUV pictures leave this output in full range (`-pix_fmt yuvj420p`).
    pub full_range: bool,
    /// YUV pictures leave it in limited range: the encoder has nothing else.
    pub limited_range: bool,
    pub eof: bool,
    /// Set by the consumer when it wants no more frames.
    pub closed: bool,
}

enum Item {
    Frame(Target, Frame),
    Eof(Target),
}

pub struct Graph {
    nodes: Vec<Node>,
    pub inputs: Vec<GraphInput>,
    pub outputs: Vec<GraphOutput>,
    queue: VecDeque<Item>,
    ready: Vec<(usize, Frame)>,
    configured: bool,
    scratch: FilterOutput,
    /// How to make the `aresample` that is inserted between mismatched audio links.
    aresample: Option<fffmpeg_core::FilterDesc>,
    auto_inserted: usize,
    /// Number of nodes that turned into sources after their inputs ended.
    tails: usize,
    /// Pictures of another size than expected are let through (`-reinit_filter 0`).
    loose: bool,
    /// Conversions to formats that remember the picture before, per link.
    converters: Vec<(Target, pixconv::Converter)>,
    /// What the graph was made from.
    recipe: Vec<Step>,
    /// What [`Graph::set_output_sample_format`] was told.
    formats: Vec<(usize, SampleFormat)>,
}

/// A step of making a [`Graph`].
enum Step {
    Parse(String),
    /// A chain in front of an input.
    Input(usize, String),
    /// A chain behind an output.
    Output(usize, String),
}

/// The format in which `overlay` composes a main picture in `main` with a picture in `logo`
/// (measured on ffmpeg 8.1). `mains` and `logos` is what its `format` option allows.
fn overlay_main_format(
    main: PixelFormat,
    logo: PixelFormat,
    mains: &[PixelFormat],
    logos: &[PixelFormat],
) -> PixelFormat {
    use PixelFormat::*;
    let auto = mains.len() > 2 && mains.contains(&Yuv420p);
    if mains.len() <= 2 {
        // One family: a picture that has to be converted gets an alpha channel. (NV12 is what
        // hardware decoders have for ffmpeg's yuv420p)
        let as_is = mains.contains(&main) || (main == Nv12 && mains.contains(&Yuv420p));
        return if as_is { choose_pix_fmt(main, mains) } else { mains[mains.len() - 1] };
    }
    if main.desc().alpha && mains.contains(&main) || !auto && mains.contains(&main) {
        return main;
    }
    if logos.contains(&logo) {
        return logo;
    }
    if !auto {
        return if main.desc().alpha && main != Pal8 { Argb } else { Rgb24 };
    }
    let d = main.desc();
    if (d.kind == PixelKind::PlanarYuv && d.depth > 8) || main == P010le {
        return match (d.log2_cw, d.log2_ch) {
            (1, 1) => Yuva420p10le,
            (1, 0) => Yuva422p10le,
            _ => Yuva444p10le,
        };
    }
    if d.depth > 8 && matches!(d.kind, PixelKind::PlanarRgb | PixelKind::Gray) {
        return Yuva444p10le;
    }
    match (d.kind, d.log2_cw, d.log2_ch) {
        (PixelKind::PlanarYuv | PixelKind::SemiPlanarYuv, 1, 1) => Yuva420p,
        (PixelKind::PlanarYuv | PixelKind::SemiPlanarYuv, 1, 0) => Yuva422p,
        (PixelKind::PlanarYuv | PixelKind::SemiPlanarYuv, ..) => Yuva444p,
        _ => Argb,
    }
}

/// The alpha-carrying format that `overlay` wants of the picture for a main one in `main`.
fn overlay_logo_format(main: PixelFormat) -> PixelFormat {
    use PixelFormat::*;
    match main {
        Yuv420p => Yuva420p,
        Yuv422p => Yuva422p,
        Yuv444p => Yuva444p,
        Yuv420p10le => Yuva420p10le,
        Yuv422p10le => Yuva422p10le,
        Yuv444p10le => Yuva444p10le,
        Gbrp => Gbrap,
        Rgb24 | Bgr24 => Rgba,
        m => m,
    }
}

/// Filters without a path for gray in ffmpeg that name the full range formats (`yuvj444p`)
/// among theirs: they get gray pictures as YUV with that range.
const FULL_GRAY: &[&str] = &[
    "chromashift",
    "colorize",
    "framerate",
    "hqdn3d",
    "lutyuv",
    "monochrome",
    "mpdecimate",
    "noise",
    "signalstats",
    "siti",
    "swapuv",
    "unsharp",
];

/// Pick the accepted pixel format that loses the least information.
pub fn choose_pix_fmt(src: PixelFormat, accepted: &[PixelFormat]) -> PixelFormat {
    if accepted.is_empty() || accepted.contains(&src) {
        return src;
    }
    let s = src.desc();
    if accepted == [PixelFormat::Yuv420p, PixelFormat::Yuv422p] {
        // (the MPEG-2 encoder) ffmpeg takes 4:2:2 only where no chroma is lost with it
        let kept = !src.is_gray() && !src.is_rgb() && s.log2_cw > 0 && s.log2_ch == 0;
        return accepted[usize::from(kept)];
    }
    let mut best = accepted[0];
    let mut best_score = i32::MAX;
    for &a in accepted {
        let d = a.desc();
        let mut score = 0;
        if a.is_gray() && !src.is_gray() {
            score += 400;
        }
        if s.alpha && !d.alpha {
            score += 150;
        }
        if !s.alpha && d.alpha {
            score += 6;
        }
        if d.depth < s.depth {
            score += 60 + (s.depth - d.depth) as i32;
        } else if d.depth > s.depth {
            score += 8;
        }
        if !src.is_gray() && !a.is_gray() && a.is_rgb() != src.is_rgb() {
            score += 25;
        }
        if a == PixelFormat::Pal8 || matches!(a, PixelFormat::MonoBlack | PixelFormat::MonoWhite) {
            score += 300;
        }
        let (sw, sh) = (s.log2_cw as i32, s.log2_ch as i32);
        let (dw, dh) = (d.log2_cw as i32, d.log2_ch as i32);
        score += (dw - sw).max(0) * 30 + (dh - sh).max(0) * 30;
        score += (sw - dw).max(0) * 3 + (sh - dh).max(0) * 3;
        // (packed 4:2:2 is as good as planar 4:2:2; the filter lists first what it prefers)
        if d.kind != s.kind && d.kind != fffmpeg_core::pixfmt::PixelKind::PackedYuv {
            score += 1;
        }
        if score < best_score {
            best_score = score;
            best = a;
        }
    }
    best
}

/// ffmpeg's default layout for a channel count, as `aresample` takes it.
fn default_layout_name(channels: u16) -> String {
    match channels {
        1 => "mono".into(),
        2 => "stereo".into(),
        3 => "2.1".into(),
        4 => "4.0".into(),
        5 => "5.0".into(),
        6 => "5.1".into(),
        7 => "6.1".into(),
        8 => "7.1".into(),
        n => format!("{n}c"),
    }
}

/// The frames ffmpeg would have seen where we carry several merged into one.
fn split_blocks(a: &fffmpeg_core::AudioFrame) -> Vec<fffmpeg_core::AudioFrame> {
    let mut parts = Vec::with_capacity(a.blocks.len());
    let total = a.samples();
    let mut at = 0usize;
    let rate_tb = fffmpeg_core::Rational::new(1, a.sample_rate.max(1) as i64);
    for (i, &len) in a.blocks.iter().enumerate() {
        let mut len = (len as usize).min(total - at);
        if i + 1 == a.blocks.len() {
            len = total - at;
        }
        if len == 0 {
            continue;
        }
        let mut part = a.clone();
        part.data = a.data.slice(at, len);
        part.blocks = Vec::new();
        part.pts = a.pts.map(|p| p + fffmpeg_core::rescale(at as i64, rate_tb, a.time_base));
        parts.push(part);
        at += len;
    }
    parts
}

/// Until when a frame from a source lasts: the end of an audio frame (less a hair, so
/// that frames that end together compare equal), the timestamp of a video frame.
fn frame_end_secs(f: &Frame) -> Option<f64> {
    match f {
        Frame::Audio(a) => {
            a.pts.map(|p| p as f64 * a.time_base.as_f64() + a.samples() as f64 / a.sample_rate.max(1) as f64 - 1e-7)
        }
        Frame::Video(_) => frame_secs(f),
    }
}

fn frame_secs(f: &Frame) -> Option<f64> {
    f.pts().map(|p| p as f64 * f.time_base().as_f64())
}

/// The options of ffmpeg's filters in their order, one filter to a line:
/// `name option option/alias ...`.
const FILTER_OPTIONS: &str = include_str!("filter_options.txt");

fn filter_options(filter: &str) -> Option<impl Iterator<Item = &'static str>> {
    let mut lines = FILTER_OPTIONS.lines().map(|l| l.split(' '));
    lines.find_map(|mut l| (l.next() == Some(filter)).then_some(l))
}

/// The options of a filter as its arguments give them, those without a name under ffmpeg's.
pub(crate) fn filter_args(filter: &str, args: &str) -> fffmpeg_core::Options {
    fffmpeg_core::registry::parse_filter_args(args, &positional_names(filter, &[]))
}

/// What arguments without a name stand for, one after the other: ffmpeg's order, with the
/// spelling the filter here knows where it says so (`known`).
fn positional_names(filter: &str, known: &'static [&'static str]) -> Vec<&'static str> {
    match filter_options(filter) {
        Some(all) => all
            .map(|group| group.split('/').find(|n| known.contains(n)).or(group.split('/').next()).unwrap_or(group))
            .collect(),
        None => known.to_vec(),
    }
}

/// An option the filter did not ask for: an error, as in ffmpeg, unless ffmpeg's filter has
/// it. Then it is something missing here, which must not pass in silence either.
fn check_options(filter: &str, opts: &fffmpeg_core::Options, read: &[String]) -> Result<()> {
    let given: Vec<String> = opts.iter().map(|(k, _)| k.to_string()).collect();
    let unread = given.iter().filter(|k| !read.contains(k));
    for key in unread {
        let Some(mut known) = filter_options(filter) else { continue };
        if !known.any(|group| group.split('/').any(|k| k == key)) {
            return Err(Error::not_found(format!(
                "{} Error applying option '{key}' to filter '{filter}': Option not found",
                crate::fail::ctx("fc#-1")
            )));
        }
        crate::log_warn!("Option '{key}' of filter '{filter}' is not implemented: it is ignored.");
    }
    Ok(())
}

/// Arguments without a name need a filter that has names for them: ffmpeg finds that out
/// before it looks whether there is such a filter.
pub(crate) fn unnamed_option(graph: &str, pf: &ParsedFilter, positional: Option<&[&str]>) -> Option<Error> {
    let first = pf.args.split(':').next().unwrap_or("");
    if first.is_empty() || first.contains('=') || !positional.is_none_or(|p| p.is_empty()) {
        return None;
    }
    let rest = graph.split_once(&format!("{}={}", pf.name, pf.args)).map_or("", |(_, r)| r);
    let c = crate::fail::ctx("AVFilterGraph");
    Some(Error::arg(format!(
        "{c} No option name near '{}'\n{c} Error parsing a filter description around: {rest}\n{c} Error parsing \
         filterchain '{graph}' around: {rest}",
        pf.args
    )))
}

impl Graph {
    /// Build an (unconfigured) graph from a description.
    pub fn parse(desc: &str, reg: &Registry) -> Result<Graph> {
        let chains = parse_graph(desc)?;
        let whole = desc;
        let mut g = Graph {
            nodes: Vec::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            queue: VecDeque::new(),
            ready: Vec::new(),
            configured: false,
            scratch: Vec::new(),
            aresample: reg.filter("aresample").cloned(),
            auto_inserted: 0,
            tails: 0,
            loose: false,
            converters: Vec::new(),
            formats: Vec::new(),
            recipe: vec![Step::Parse(desc.to_string())],
        };
        // (label, node, out pad)
        let mut open_outs: Vec<(String, usize, usize)> = Vec::new();
        // (label, node, in pad)
        let mut open_ins: Vec<(String, usize, usize)> = Vec::new();
        let mut unlabeled_ins: Vec<(usize, usize)> = Vec::new();
        let mut unlabeled_outs: Vec<(usize, usize)> = Vec::new();

        for chain in &chains {
            // output pads of the previous filter in this chain that are still free
            let mut prev_free: Vec<(usize, usize)> = Vec::new();
            for (ci, pf) in chain.iter().enumerate() {
                let desc = reg.filter(&pf.name).ok_or_else(|| {
                    unnamed_option(whole, pf, None)
                        .unwrap_or_else(|| Error::not_found(format!("no such filter: '{}'", pf.name)))
                })?;
                let positional = positional_names(&pf.name, desc.positional);
                if let Some(e) = unnamed_option(whole, pf, Some(&positional)) {
                    return Err(e);
                }
                let mut opts = fffmpeg_core::registry::parse_filter_args(&pf.args, &positional);
                // timeline editing is the graph's business
                let enable = match opts.remove("enable") {
                    Some(e) => {
                        if !TIMELINE.contains(&pf.name.as_str()) {
                            return Err(Error::unsupported(format!(
                                "Timeline ('enable' option) not supported with filter '{}'",
                                pf.name
                            )));
                        }
                        Some(Expr::parse(&e, ENABLE_VARS).map_err(|err| {
                            Error::arg(format!("filter '{}': invalid enable expression '{e}': {err}", pf.name))
                        })?)
                    }
                    None => None,
                };
                let (filter, read) = fffmpeg_core::options::record_options(|| (desc.make)(&opts));
                if let Some(read) = read {
                    check_options(&pf.name, &opts, &read)?;
                }
                let filter = filter.map_err(|e| match e {
                    Error::NotFound(m) => Error::NotFound(m),
                    other => Error::arg(format!("filter '{}': {}", pf.name, other)),
                })?;
                let in_media = filter.inputs();
                let out_media = filter.outputs();
                let idx = g.nodes.len();
                if pf.in_labels.len() > in_media.len() {
                    return Err(Error::arg(format!(
                        "filter '{}' has {} input(s) but {} label(s) were given",
                        pf.name,
                        in_media.len(),
                        pf.in_labels.len()
                    )));
                }
                if pf.out_labels.len() > out_media.len() {
                    return Err(Error::arg(format!(
                        "filter '{}' has {} output(s) but {} label(s) were given",
                        pf.name,
                        out_media.len(),
                        pf.out_labels.len()
                    )));
                }
                g.nodes.push(Node {
                    name: pf.name.clone(),
                    filter,
                    in_info: vec![None; in_media.len()],
                    fed: vec![None; in_media.len()],
                    in_range: vec![None; in_media.len()],
                    in_matrix: vec![None; in_media.len()],
                    asked_range: false,
                    in_connected: vec![false; in_media.len()],
                    in_eof: vec![false; in_media.len()],
                    out_links: vec![Target::None; out_media.len()],
                    out_info: Vec::new(),
                    in_media,
                    out_media,
                    configured: false,
                    finished: false,
                    source_time: f64::NEG_INFINITY,
                    log_ctx: match &pf.instance {
                        Some(i) => flog::instance_prefix(&format!("{}@{i}", pf.name), idx, false),
                        None => flog::instance_prefix(&pf.name, idx, true),
                    },
                    enable,
                    frames_in: 0,
                    tail: false,
                    adopt_fmt: false,
                    split_blocks: false,
                    sample_fmts: crate::sampfmt::of_filter(&pf.name, &opts),
                });
                g.nodes[idx].split_blocks = g.nodes[idx].filter.wants_source_frames();
                for (pad, l) in pf.in_labels.iter().enumerate() {
                    open_ins.push((l.clone(), idx, pad));
                }
                // remaining input pads take the previous filter's free outputs
                let mut free_iter = std::mem::take(&mut prev_free).into_iter();
                for pad in pf.in_labels.len()..g.nodes[idx].in_media.len() {
                    match free_iter.next() {
                        Some((pn, pp)) => g.link(pn, pp, idx, pad)?,
                        None => unlabeled_ins.push((idx, pad)),
                    }
                }
                unlabeled_outs.extend(free_iter);
                for (pad, l) in pf.out_labels.iter().enumerate() {
                    open_outs.push((l.clone(), idx, pad));
                }
                let free: Vec<(usize, usize)> =
                    (pf.out_labels.len()..g.nodes[idx].out_media.len()).map(|p| (idx, p)).collect();
                if ci + 1 == chain.len() {
                    unlabeled_outs.extend(free);
                } else {
                    prev_free = free;
                }
            }
        }
        // connect labels
        let mut remaining_ins = Vec::new();
        for (label, node, pad) in open_ins {
            if let Some(pos) = open_outs.iter().position(|(l, _, _)| *l == label) {
                let (_, on, op) = open_outs.remove(pos);
                g.link(on, op, node, pad)?;
            } else {
                remaining_ins.push((label, node, pad));
            }
        }
        for (label, node, pad) in remaining_ins {
            g.nodes[node].in_connected[pad] = true;
            g.inputs.push(GraphInput {
                label: Some(label),
                pad_name: String::new(),
                media: g.nodes[node].in_media[pad],
                target: Target::Node(node, pad),
                info: None,
                eof: false,
            });
        }
        for (node, pad) in unlabeled_ins {
            g.nodes[node].in_connected[pad] = true;
            g.inputs.push(GraphInput {
                label: None,
                pad_name: match (g.nodes[node].in_media.len(), g.nodes[node].name.as_str()) {
                    (1, name) => format!("{name}:default"),
                    (_, "overlay") => ["main", "overlay"][pad.min(1)].to_string(),
                    (_, name) => name.to_string(),
                },
                media: g.nodes[node].in_media[pad],
                target: Target::Node(node, pad),
                info: None,
                eof: false,
            });
        }
        for (label, node, pad) in open_outs {
            let oi = g.outputs.len();
            g.nodes[node].out_links[pad] = Target::Output(oi);
            g.outputs.push(GraphOutput {
                label: Some(label),
                from: (
                    // (a filter with one output is shown with the name of its pad)
                    match g.nodes[node].out_media.len() {
                        1 => format!("{}:default", g.nodes[node].name),
                        _ => g.nodes[node].name.clone(),
                    },
                    pad,
                ),
                media: g.nodes[node].out_media[pad],
                info: None,
                accept: None,
                full_range: false,
                limited_range: false,
                eof: false,
                closed: false,
            });
        }
        for (node, pad) in unlabeled_outs {
            let oi = g.outputs.len();
            g.nodes[node].out_links[pad] = Target::Output(oi);
            g.outputs.push(GraphOutput {
                label: None,
                from: (
                    // (a filter with one output is shown with the name of its pad)
                    match g.nodes[node].out_media.len() {
                        1 => format!("{}:default", g.nodes[node].name),
                        _ => g.nodes[node].name.clone(),
                    },
                    pad,
                ),
                media: g.nodes[node].out_media[pad],
                info: None,
                accept: None,
                full_range: false,
                limited_range: false,
                eof: false,
                closed: false,
            });
        }
        Ok(g)
    }

    fn link(&mut self, from: usize, from_pad: usize, to: usize, to_pad: usize) -> Result<()> {
        if self.nodes[from].out_media[from_pad] != self.nodes[to].in_media[to_pad] {
            return Err(Error::arg(format!(
                "cannot link {} output of '{}' to {} input of '{}'",
                self.nodes[from].out_media[from_pad].name(),
                self.nodes[from].name,
                self.nodes[to].in_media[to_pad].name(),
                self.nodes[to].name
            )));
        }
        self.nodes[from].out_links[from_pad] = Target::Node(to, to_pad);
        self.nodes[to].in_connected[to_pad] = true;
        Ok(())
    }

    /// Put a chain of filters behind output `o`: what the options of an output file
    /// (`-s`, `-ar`, ...) ask for on top of a `-filter_complex`.
    pub fn extend_output(&mut self, o: usize, desc: &str, reg: &Registry) -> Result<()> {
        let tail = Graph::parse(desc, reg)?;
        let (&[Target::Node(first, pad)], 1) =
            (tail.inputs.iter().map(|i| i.target).collect::<Vec<_>>().as_slice(), tail.outputs.len())
        else {
            return Err(Error::arg(format!("'{desc}' is not a simple chain of filters")));
        };
        let base = self.nodes.len();
        for mut n in tail.nodes {
            for t in &mut n.out_links {
                *t = match *t {
                    Target::Node(i, p) => Target::Node(base + i, p),
                    Target::Output(_) => Target::Output(o),
                    Target::None => Target::None,
                };
            }
            self.nodes.push(n);
        }
        for t in self.nodes[..base].iter_mut().flat_map(|n| n.out_links.iter_mut()) {
            if matches!(t, Target::Output(x) if *x == o) {
                *t = Target::Node(base + first, pad);
            }
        }
        self.recipe.push(Step::Output(o, desc.to_string()));
        Ok(())
    }

    /// Put a chain of filters in front of input `i`.
    pub fn extend_input(&mut self, i: usize, desc: &str, reg: &Registry) -> Result<()> {
        let head = Graph::parse(desc, reg)?;
        let (&[Target::Node(first, pad)], 1) =
            (head.inputs.iter().map(|i| i.target).collect::<Vec<_>>().as_slice(), head.outputs.len())
        else {
            return Err(Error::arg(format!("'{desc}' is not a simple chain of filters")));
        };
        let base = self.nodes.len();
        let old = std::mem::replace(&mut self.inputs[i].target, Target::Node(base + first, pad));
        for mut n in head.nodes {
            for t in &mut n.out_links {
                *t = match *t {
                    Target::Node(i, p) => Target::Node(base + i, p),
                    Target::Output(_) => old,
                    Target::None => Target::None,
                };
            }
            self.nodes.push(n);
        }
        self.recipe.push(Step::Input(i, desc.to_string()));
        Ok(())
    }

    /// The sample formats that the audio outputs were told of.
    pub fn output_sample_formats(&self) -> Vec<(usize, SampleFormat)> {
        self.formats.clone()
    }

    /// The same graph as it was before [`Graph::configure`], for pictures or sound of another
    /// kind than this one was configured for.
    pub fn renewed(&self, reg: &Registry) -> Result<Graph> {
        let mut g = Graph::parse("null", reg)?;
        for step in &self.recipe {
            match step {
                Step::Parse(desc) => g = Graph::parse(desc, reg)?,
                Step::Input(i, desc) => g.extend_input(*i, desc, reg)?,
                Step::Output(o, desc) => g.extend_output(*o, desc, reg)?,
            }
        }
        for (new, old) in g.outputs.iter_mut().zip(&self.outputs) {
            new.accept = old.accept.clone();
            (new.full_range, new.limited_range, new.closed) = (old.full_range, old.limited_range, old.closed);
        }
        Ok(g)
    }

    /// Tell the filter that feeds audio output `o` which sample format its frames
    /// will be converted to. Call before [`Graph::configure`].
    pub fn set_output_sample_format(&mut self, o: usize, fmt: SampleFormat) {
        self.formats.push((o, fmt));
        for n in &mut self.nodes {
            if n.out_links.iter().any(|t| matches!(t, Target::Output(x) if *x == o)) {
                n.filter.set_output_sample_format(fmt);
            }
        }
    }

    /// The sample format that audio output `o` has in ffmpeg when the first input has `src`.
    pub fn sample_format_at(&self, o: usize, src: SampleFormat) -> SampleFormat {
        let feeds = |to: Target| self.nodes.iter().position(|n| n.out_links.contains(&to));
        let mut way = Vec::new();
        let mut at = feeds(Target::Output(o));
        while let Some(n) = at.filter(|_| way.len() < self.nodes.len()) {
            way.push(n);
            at = feeds(Target::Node(n, 0));
        }
        way.iter().rev().fold(src, |f, &n| crate::sampfmt::closest(f, &self.nodes[n].sample_fmts))
    }

    pub fn is_configured(&self) -> bool {
        self.configured
    }

    /// True when the graph hands the frames of its one input to its one output as they
    /// are: only `null` filters, and no pixel format asked for at the output. Such a graph
    /// reads the format, size and timestamps of a frame and never its samples.
    pub fn is_passthrough(&self) -> bool {
        self.inputs.len() == 1
            && self.outputs.len() == 1
            && self.outputs[0].accept.is_none()
            && !self.outputs[0].full_range
            && !(self.outputs[0].limited_range && self.inputs[0].info.as_ref().is_some_and(|i| i.color.is_full()))
            && self.nodes.iter().all(|n| n.name == "null")
    }

    /// Do the samples that come in go out as they are, at most fewer of them or at other times?
    pub fn keeps_samples(&self) -> bool {
        let one = self.inputs.len() == 1 && self.outputs.len() == 1;
        one && self.nodes.iter().all(|n| matches!(n.name.as_str(), "anull" | "atrim" | "asetpts" | "aformat"))
    }

    /// Does every picture that comes in go out in its size, at most in another pixel format?
    pub fn only_formats(&self) -> bool {
        let one = self.inputs.len() == 1 && self.outputs.len() == 1;
        one && self.nodes.iter().all(|n| matches!(n.name.as_str(), "null" | "format"))
    }

    /// Pass on pictures of any size, if there is no filter that looks at them.
    pub fn let_sizes_through(&mut self) -> bool {
        self.loose = self.nodes.iter().all(|n| n.name == "null");
        self.loose
    }

    /// Number of source filters (nodes without inputs).
    pub fn has_sources(&self) -> bool {
        self.nodes.iter().any(|n| n.in_media.is_empty())
    }

    /// True while a filter that outlives its inputs (an endless `apad`, `loop=-1`)
    /// still has frames to give: keep calling [`Graph::pull_sources`] until every
    /// output is closed.
    pub fn has_tails(&self) -> bool {
        self.nodes.iter().enumerate().any(|(i, n)| {
            !n.finished && (n.tail || (n.in_media.is_empty() && n.filter.is_finite_source())) && !self.node_done(i, 0)
        })
    }

    /// The formats that input `pad` of node `n` takes for pictures in `have`.
    fn node_accepts(&self, n: usize, pad: usize, have: PixelFormat) -> Option<Vec<PixelFormat>> {
        let node = &self.nodes[n];
        let mut accept = node.filter.accepted_pix_fmts(pad)?;
        if have.is_gray() && FULL_GRAY.contains(&&*node.name) {
            accept.retain(|f| !f.is_gray());
        }
        if node.name == "siti" && have.desc().log2_cw == 0 {
            // (4:4:4, gray and RGB alike)
            accept.retain(|f| f.desc().log2_ch == 1);
        }
        if node.name != "overlay" || node.in_media.len() != 2 {
            return Some(accept);
        }
        let logos = node.filter.accepted_pix_fmts(1)?;
        let mains = node.filter.accepted_pix_fmts(0)?;
        let pick = |main, logo| overlay_main_format(main, logo, &mains, &logos);
        if pad == 0 {
            // (without the other picture's format: as if it had no alpha channel)
            let logo = self.format_at(n, 1).unwrap_or(PixelFormat::Rgb24);
            return Some(vec![pick(have, logo)]);
        }
        let Some(main) = self.format_at(n, 0) else { return Some(accept) };
        Some(vec![overlay_logo_format(pick(main, have))])
    }

    /// The format of the pictures for input `pad` of node `n`: what arrives there, or what the
    /// scaler in front of it gets, which can deliver any format.
    fn format_at(&self, n: usize, pad: usize) -> Option<PixelFormat> {
        if let Some(l) = &self.nodes[n].fed[pad] {
            return Some(l.pix_fmt);
        }
        let mut t = Target::Node(n, pad);
        for _ in 0..64 {
            let from = self.nodes.iter().find(|x| x.out_links.contains(&t))?;
            if from.configured || from.in_media.len() != 1 {
                return None;
            }
            if let Some(l) = from.fed[0].as_ref().filter(|_| from.name == "scale") {
                return Some(l.pix_fmt);
            }
            if from.filter.accepted_pix_fmts(0).is_some() {
                return None;
            }
            t = self.inputs_target(from)?;
        }
        None
    }

    /// Input 0 of `node` as a link target.
    fn inputs_target(&self, node: &Node) -> Option<Target> {
        self.nodes.iter().position(|x| std::ptr::eq(x, node)).map(|i| Target::Node(i, 0))
    }

    /// Whether node `i` is a scaler in front of an `overlay` whose other input is not known
    /// yet: that one has a say in the format to scale to.
    fn waits_for_overlay(&self, i: usize) -> bool {
        if self.nodes[i].name != "scale" {
            return false;
        }
        let mut t = self.nodes[i].out_links.first().copied().unwrap_or(Target::None);
        for _ in 0..64 {
            let Target::Node(n, pad) = t else { return false };
            let node = &self.nodes[n];
            if node.name == "overlay" && node.in_media.len() == 2 {
                return self.format_at(n, 1 - pad).is_none();
            }
            if node.in_media.len() != 1 || node.out_links.len() != 1 {
                return false;
            }
            t = node.out_links[0];
        }
        false
    }

    /// Settle the formats of an `overlay` once both of its inputs are known.
    fn settle_overlay(&mut self, i: usize) {
        if self.nodes[i].name != "overlay" || self.nodes[i].in_media.len() != 2 {
            return;
        }
        for pad in 0..2 {
            let Some(have) = self.nodes[i].fed[pad].as_ref().map(|l| l.pix_fmt) else { return };
            let want = self.node_accepts(i, pad, have).map(|a| choose_pix_fmt(have, &a));
            if let (Some(want), Some(l)) = (want, &mut self.nodes[i].in_info[pad]) {
                l.pix_fmt = want;
            }
        }
    }

    /// Adapt `info` to what `target` accepts and record it.
    fn set_link_info(&mut self, target: Target, mut info: LinkInfo) -> Result<()> {
        match target {
            Target::None => {}
            Target::Node(n, pad) => {
                self.nodes[n].fed[pad] = Some(info.clone());
                if info.media == MediaType::Video {
                    if let Some(acc) = self.node_accepts(n, pad, info.pix_fmt) {
                        let gray = info.pix_fmt.is_gray();
                        info.pix_fmt = choose_pix_fmt(info.pix_fmt, &acc);
                        if gray
                            && info.pix_fmt.is_yuv()
                            && info.pix_fmt.desc().depth == 8
                            && FULL_GRAY.contains(&&*self.nodes[n].name)
                        {
                            info.color.range = ColorRange::Full;
                            self.nodes[n].in_range[pad] = Some(ColorRange::Full);
                        }
                    }
                }
                self.nodes[n].in_info[pad] = Some(info);
            }
            Target::Output(o) => {
                if info.media == MediaType::Video {
                    if let Some(acc) = &self.outputs[o].accept {
                        info.pix_fmt = self.choose_for_output(target, info.pix_fmt, acc);
                    }
                    if self.outputs[o].full_range && info.pix_fmt.is_yuv() {
                        info.color.range = ColorRange::Full;
                    } else if self.outputs[o].limited_range && info.color.is_full() {
                        info.color.range = ColorRange::Limited;
                    }
                }
                self.outputs[o].info = Some(info);
            }
        }
        Ok(())
    }

    /// The format of `accept` for pictures that leave the graph as `have`. ffmpeg would have run
    /// the last filter in it, and these take BGRA but not BGR0.
    fn choose_for_output(&self, target: Target, have: PixelFormat, accept: &[PixelFormat]) -> PixelFormat {
        const NO_BGR0: &[&str] = &["lut", "lutrgb", "fade", "epx", "colorhold", "overlay"];
        let last = self.nodes.iter().find(|n| n.out_links.contains(&target));
        if have.is_rgb() && accept.contains(&PixelFormat::Bgra) && last.is_some_and(|n| NO_BGR0.contains(&&*n.name)) {
            let rest: Vec<PixelFormat> = accept.iter().copied().filter(|f| *f != PixelFormat::Bgr0).collect();
            return choose_pix_fmt(have, &rest);
        }
        choose_pix_fmt(have, accept)
    }

    /// Configure every filter. `input_infos[i]` describes graph input `i`.
    pub fn configure(&mut self, input_infos: &[LinkInfo]) -> Result<()> {
        if input_infos.len() != self.inputs.len() {
            return Err(Error::arg(format!(
                "filtergraph has {} input(s) but {} stream(s) were supplied",
                self.inputs.len(),
                input_infos.len()
            )));
        }
        for (i, info) in input_infos.iter().enumerate() {
            if info.media != self.inputs[i].media {
                return Err(Error::arg(format!(
                    "filtergraph input {} expects {} but got {}",
                    self.inputs[i].label.clone().unwrap_or_else(|| i.to_string()),
                    self.inputs[i].media.name(),
                    info.media.name()
                )));
            }
            let t = self.inputs[i].target;
            self.set_link_info(t, info.clone())?;
        }
        for n in &self.nodes {
            if let Some(p) = n.in_connected.iter().position(|c| !c) {
                return Err(Error::arg(format!("input pad {} of filter '{}' is not connected", p, n.name)));
            }
        }
        let mut patient = true;
        loop {
            let mut progress = false;
            for i in 0..self.nodes.len() {
                if self.nodes[i].configured || self.nodes[i].in_info.iter().any(|x| x.is_none()) {
                    continue;
                }
                if patient && self.waits_for_overlay(i) {
                    continue;
                }
                self.settle_overlay(i);
                if self.insert_audio_converters(i)? || self.unify_ranges(i) {
                    progress = true;
                    continue;
                }
                let infos: Vec<LinkInfo> = self.nodes[i].in_info.iter().map(|x| x.clone().unwrap()).collect();
                self.negotiate_pix_fmt(i, &infos);
                let name = self.nodes[i].name.clone();
                let node = &mut self.nodes[i];
                let outs = in_ctx(&node.log_ctx, || node.filter.configure(&infos))
                    .map_err(|e| Error::arg(format!("filter '{name}': {e}")))?;
                if outs.len() != self.nodes[i].out_media.len() {
                    return Err(Error::invalid(format!("filter '{name}' returned a wrong number of outputs")));
                }
                self.nodes[i].out_info = outs.clone();
                self.nodes[i].configured = true;
                progress = true;
                for (pad, info) in outs.into_iter().enumerate() {
                    let t = self.nodes[i].out_links[pad];
                    self.set_link_info(t, info)?;
                }
            }
            if !progress && !patient {
                break;
            }
            patient = progress;
        }
        if let Some(n) = self.nodes.iter().find(|n| !n.configured) {
            return Err(Error::arg(format!("filter '{}' could not be configured (cycle in the graph?)", n.name)));
        }
        // remember the (possibly converted) format the first node expects
        for i in 0..self.inputs.len() {
            if let Target::Node(n, pad) = self.inputs[i].target {
                self.inputs[i].info = self.nodes[n].in_info[pad].clone();
            }
        }
        self.configured = true;
        Ok(())
    }

    /// ffmpeg lets a scaler do the pixel format conversion that its chain needs anyway:
    /// when the frames of node `i` (one video input, one output) would be converted
    /// at a link further down and every filter in between takes the new format too,
    /// the node is asked to deliver that format itself.
    fn negotiate_pix_fmt(&mut self, i: usize, infos: &[LinkInfo]) {
        if let Some(can) = self.nodes[i].filter.source_pix_fmts().filter(|_| infos.is_empty()) {
            return self.negotiate_source(i, can);
        }
        let node = &self.nodes[i];
        if infos.len() != 1 || infos[0].media != MediaType::Video || node.out_links.len() != 1 {
            return;
        }
        let have = infos[0].pix_fmt;
        let mut between: Vec<(usize, usize)> = Vec::new();
        let mut t = node.out_links[0];
        let mut full = false;
        let want = loop {
            if let Target::Output(o) = t {
                full = self.outputs[o].full_range;
            }
            let accept: Option<Vec<PixelFormat>> = match t {
                Target::None => return,
                Target::Output(o) => self.outputs[o].accept.clone(),
                Target::Node(n, pad) => self.node_accepts(n, pad, have),
            };
            if let Some(acc) = &accept {
                let c = choose_pix_fmt(have, acc);
                if c != have {
                    break c;
                }
            }
            match t {
                Target::Node(n, _) if self.nodes[n].name == "split" => match self.wanted_by_all(n, have, 0) {
                    Some(f) => break f,
                    None => return,
                },
                Target::Node(n, pad) if self.nodes[n].out_links.len() == 1 && self.nodes[n].in_media.len() == 1 => {
                    if between.len() > 64 {
                        return;
                    }
                    between.push((n, pad));
                    t = self.nodes[n].out_links[0];
                }
                _ if full => break have,
                _ => return,
            }
        };
        let passes = between
            .iter()
            .all(|&(n, pad)| self.nodes[n].filter.accepted_pix_fmts(pad).is_none_or(|a| a.contains(&want)));
        if passes {
            if full && want.is_yuv() {
                self.nodes[i].filter.negotiate_full_range();
            }
            if want != have {
                self.nodes[i].filter.negotiate_output_pix_fmt(have, want);
            }
        }
    }

    /// The format that pictures in `have` are converted to right behind every output of the
    /// `split` node `n`, when it is the same for all.
    fn wanted_by_all(&self, n: usize, have: PixelFormat, depth: usize) -> Option<PixelFormat> {
        let mut common = None;
        for t in &self.nodes[n].out_links {
            let Target::Node(n, pad) = *t else { return None };
            let want = if self.nodes[n].name == "split" && depth < 8 {
                self.wanted_by_all(n, have, depth + 1)?
            } else {
                choose_pix_fmt(have, &self.node_accepts(n, pad, have)?)
            };
            if want == have || common.is_some_and(|c| c != want) {
                return None;
            }
            common = Some(want);
        }
        common
    }

    /// Pick the format of a source that can draw in any of `can`: the first one that every
    /// filter takes up to the next scaler or the next filter with several inputs.
    fn negotiate_source(&mut self, i: usize, mut can: Vec<PixelFormat>) {
        let Some(&have) = can.first() else { return };
        let Some(&(mut t)) = self.nodes[i].out_links.first() else { return };
        for _ in 0..64 {
            let accept = match t {
                Target::None => None,
                Target::Output(o) => self.outputs[o].accept.clone(),
                Target::Node(n, pad) => self.nodes[n].filter.accepted_pix_fmts(pad),
            };
            if let Some(acc) = accept {
                let both: Vec<PixelFormat> = can.iter().copied().filter(|f| acc.contains(f)).collect();
                if both.is_empty() {
                    break;
                }
                can = both;
            }
            match t {
                Target::Node(n, _)
                    if self.nodes[n].out_links.len() == 1
                        && self.nodes[n].in_media.len() == 1
                        && self.nodes[n].name != "scale" =>
                {
                    t = self.nodes[n].out_links[0];
                }
                _ => break,
            }
        }
        if can[0] != have {
            self.nodes[i].filter.negotiate_output_pix_fmt(have, can[0]);
        }
    }

    /// The pixel format that pictures in `have` are converted to behind node `i`.
    fn wanted_behind(&self, i: usize, have: PixelFormat) -> PixelFormat {
        let mut t = self.nodes[i].out_links.first().copied().unwrap_or(Target::None);
        for _ in 0..64 {
            let accept = match t {
                Target::None => None,
                Target::Output(o) => self.outputs[o].accept.clone(),
                Target::Node(n, pad) => self.node_accepts(n, pad, have),
            };
            if let Some(f) = accept.map(|a| choose_pix_fmt(have, &a)).filter(|f| *f != have) {
                return f;
            }
            match t {
                Target::Node(n, _) if self.nodes[n].out_links.len() == 1 && self.nodes[n].name != "scale" => {
                    t = self.nodes[n].out_links[0];
                }
                _ => break,
            }
        }
        have
    }

    /// The scaler that the pictures on input `pad` of node `n` come out of (through filters
    /// with one input), and the nodes between: their range is the scaler's to choose.
    fn scaler_before(&self, n: usize, pad: usize) -> Option<Vec<usize>> {
        let mut t = Target::Node(n, pad);
        let mut chain = Vec::new();
        while chain.len() < 64 {
            let (from, node) = self.nodes.iter().enumerate().find(|(_, x)| x.out_links.contains(&t))?;
            chain.push(from);
            if node.name == "scale" {
                return (node.out_links.len() == 1).then_some(chain);
            }
            if node.in_media.len() != 1 || node.out_links.len() != 1 {
                return None;
            }
            t = Target::Node(from, 0);
        }
        None
    }

    /// ffmpeg's colour range negotiation for a filter with several video inputs: they
    /// come in one range, that of the first YUV input that has a say in it (full range
    /// wins among pictures from scalers), and the others are converted. Without it a
    /// JPEG next to a video would show wrong levels. True when nodes in front of this
    /// one have to be configured again.
    fn unify_ranges(&mut self, i: usize) -> bool {
        let node = &self.nodes[i];
        let pads: Vec<usize> = (0..node.in_media.len()).filter(|p| node.in_media[*p] == MediaType::Video).collect();
        if pads.len() < 2 || matches!(node.name.as_str(), "alphamerge" | "paletteuse") {
            return false;
        }
        let info = |v: &[Option<LinkInfo>], p: usize| v.get(p).cloned().flatten();
        // They come in one matrix as well, that of the first input that has one: an RGB logo on a
        // BT.709 video is made BT.709. (RGB made of YUV remembers its matrix and range.)
        let known = |l: &LinkInfo| {
            l.pix_fmt.is_yuv() || (l.color.matrix, l.color.range) != (ColorMatrix::Unspecified, ColorRange::Unspecified)
        };
        let lead = pads.iter().find_map(|p| info(&node.fed, *p).filter(known));
        if let Some(l) = &lead {
            for &p in &pads {
                self.nodes[i].in_matrix[p] = Some(l.color.matrix);
            }
        }
        let node = &self.nodes[i];
        let yuv = |p: usize| info(&node.fed, p).filter(|l| l.pix_fmt.is_yuv());
        if !pads.iter().any(|p| yuv(*p).is_some_and(|l| l.color.is_full())) {
            // what is not marked joins what is, and RGB made of full range joins the others
            let ranges: Vec<_> = pads.iter().filter_map(|p| info(&node.fed, *p)).map(|l| l.color.range).collect();
            let full = lead.is_some_and(|l| l.color.is_full());
            if ranges.iter().any(|r| *r != ColorRange::Unspecified) {
                let to = if full { ColorRange::Full } else { ColorRange::Limited };
                for &p in &pads {
                    self.nodes[i].in_range[p] = Some(to);
                    if let Some(l) = &mut self.nodes[i].in_info[p] {
                        l.color.range = to;
                    }
                }
            }
            return false;
        }
        let open: Vec<Option<Vec<usize>>> = pads.iter().map(|p| self.scaler_before(i, *p)).collect();
        let full = match pads.iter().zip(&open).find(|(p, o)| o.is_none() && yuv(**p).is_some()) {
            Some((p, _)) => yuv(*p).is_some_and(|l| l.color.is_full()),
            None => true,
        };
        let first = info(&node.in_info, pads[0])
            .map(|l| if l.pix_fmt.is_yuv() { l.pix_fmt } else { self.wanted_behind(i, l.pix_fmt) })
            .filter(|f| f.is_yuv());
        let mut todo = Vec::new();
        for (&p, chain) in pads.iter().zip(open) {
            let (Some(have), Some(want)) = (info(&node.fed, p), info(&node.in_info, p)) else { continue };
            let to = match (have.pix_fmt.is_yuv(), want.pix_fmt.is_yuv()) {
                (true, true) if have.color.is_full() != full => want.pix_fmt,
                (false, true) if full && !have.pix_fmt.is_gray() => want.pix_fmt,
                (false, false) if full && have.pix_fmt.is_rgb() => match (first, node.filter.accepted_pix_fmts(p)) {
                    (Some(f), Some(a)) if a.contains(&f) => f,
                    (Some(f), None) => f,
                    _ => continue,
                },
                _ => continue,
            };
            todo.push((p, have.pix_fmt, to, chain));
        }
        if full && !self.nodes[i].asked_range {
            self.nodes[i].asked_range = true;
            let mut again = false;
            for (p, have, to, chain) in &todo {
                let Some(chain) = chain else { continue };
                let scaler = &mut self.nodes[*chain.last().expect("a chain ends with its scaler")];
                scaler.filter.negotiate_full_range();
                if have != to {
                    scaler.filter.negotiate_output_pix_fmt(*have, *to);
                }
                for &n in chain {
                    self.nodes[n].configured = false;
                    if n != chain[chain.len() - 1] {
                        self.nodes[n].in_info = vec![None];
                    }
                }
                self.nodes[i].in_info[*p] = None;
                again = true;
            }
            if again {
                return true;
            }
        }
        let range = if full { ColorRange::Full } else { ColorRange::Limited };
        for (p, _, to, _) in todo {
            self.nodes[i].in_range[p] = Some(range);
            if let Some(l) = &mut self.nodes[i].in_info[p] {
                l.pix_fmt = to;
                l.color.range = range;
            }
        }
        false
    }

    /// ffmpeg's format negotiation for a filter with several audio inputs: where an
    /// input's sample rate or channel count differs from the input it has to agree
    /// with, an `aresample` is put in front of it. True when a filter was inserted.
    fn insert_audio_converters(&mut self, i: usize) -> Result<bool> {
        let n_audio = self.nodes[i].in_media.iter().filter(|m| **m == MediaType::Audio).count();
        let fixed = self.nodes[i].filter.fixed_audio_input();
        if (n_audio < 2 && fixed == (None, None)) || self.aresample.is_none() {
            return Ok(false);
        }
        let mut inserted = false;
        for pad in 0..self.nodes[i].in_media.len() {
            if self.nodes[i].in_media[pad] != MediaType::Audio {
                continue;
            }
            let Some(Some(have)) = self.nodes[i].in_info.get(pad) else { continue };
            let (rate, channels) = if fixed != (None, None) {
                (fixed.0.unwrap_or(have.sample_rate), fixed.1.unwrap_or(have.channels))
            } else {
                let Some((r, same_layout)) = self.nodes[i].filter.audio_input_ref(pad) else { continue };
                let Some(Some(want)) = self.nodes[i].in_info.get(r) else { continue };
                if want.media != MediaType::Audio || r == pad {
                    continue;
                }
                (want.sample_rate, if same_layout { want.channels } else { have.channels })
            };
            if rate == have.sample_rate && channels == have.channels {
                continue;
            }
            let mut args = format!("{rate}");
            if channels != have.channels {
                args.push_str(&format!(":ochl={}", default_layout_name(channels)));
            }
            // a filter that works in floating point gets it straight from the converter
            // (to a planar integer format swresample goes through floating point, which
            // is what the converter does when it is told nothing)
            let pref = self.nodes[i].filter.audio_format_pref();
            let only = match self.nodes[i].sample_fmts[..] {
                [f @ (SampleFormat::F32 | SampleFormat::F64)] => Some(f),
                _ => None,
            };
            let keep_fmt = only.is_none() && pref == fffmpeg_core::AudioFormatPref::Input;
            if let Some(f) = only {
                args.push_str(&format!(":osf={}", f.name()));
            } else if pref == fffmpeg_core::AudioFormatPref::Float {
                args.push_str(":osf=flt");
            }
            let have = have.clone();
            let desc = self.aresample.clone().expect("checked above");
            let opts = fffmpeg_core::registry::parse_filter_args(&args, desc.positional);
            let filter = (desc.make)(&opts)?;
            self.insert_before(i, pad, "aresample", filter, have, keep_fmt);
            inserted = true;
        }
        Ok(inserted)
    }

    /// Put a converter for frames as `have` describes in front of input `pad` of node `i`.
    fn insert_before(
        &mut self,
        i: usize,
        pad: usize,
        kind: &str,
        filter: Box<dyn Filter>,
        have: LinkInfo,
        adopt_fmt: bool,
    ) {
        let media = have.media;
        let new = self.nodes.len();
        let target = Target::Node(i, pad);
        let name = format!("auto_{kind}_{}", self.auto_inserted);
        flog::log(
            flog::VERBOSE,
            &self.nodes[i].name,
            &format!("auto-inserting filter '{name}' in front of input {pad} of the filter '{}'", self.nodes[i].name),
        );
        // whoever fed the pad now feeds the converter
        for node in &mut self.nodes {
            for l in &mut node.out_links {
                if *l == target {
                    *l = Target::Node(new, 0);
                }
            }
        }
        for inp in &mut self.inputs {
            if inp.target == target {
                inp.target = Target::Node(new, 0);
            }
        }
        self.nodes.push(Node {
            name: kind.to_string(),
            filter,
            in_media: vec![media],
            out_media: vec![media],
            fed: vec![Some(have.clone())],
            in_range: vec![None],
            in_matrix: vec![None],
            asked_range: false,
            in_info: vec![Some(have)],
            in_connected: vec![true],
            in_eof: vec![false],
            out_links: vec![target],
            out_info: Vec::new(),
            configured: false,
            finished: false,
            source_time: f64::NEG_INFINITY,
            log_ctx: flog::instance_prefix(&name, new, false),
            enable: None,
            frames_in: 0,
            tail: false,
            adopt_fmt,
            split_blocks: false,
            sample_fmts: Vec::new(),
        });
        self.auto_inserted += 1;
        self.nodes[i].in_info[pad] = None;
    }

    fn expected(&self, t: Target) -> Option<&LinkInfo> {
        match t {
            Target::None => None,
            Target::Node(n, pad) => self.nodes[n].in_info[pad].as_ref(),
            Target::Output(o) => self.outputs[o].info.as_ref(),
        }
    }

    /// Convert a frame to what the link expects.
    fn adapt(&mut self, t: Target, frame: Frame) -> Result<Frame> {
        let mut converters = std::mem::take(&mut self.converters);
        let r = self.adapt_with(&mut converters, t, frame);
        self.converters = converters;
        r
    }

    fn adapt_with(&self, converters: &mut Vec<(Target, pixconv::Converter)>, t: Target, frame: Frame) -> Result<Frame> {
        let Some(exp) = self.expected(t) else { return Ok(frame) };
        match frame {
            Frame::Video(mut v) => {
                if self.loose && (v.width, v.height) != (exp.width, exp.height) {
                    return Ok(Frame::Video(v));
                }
                if v.width != exp.width || v.height != exp.height {
                    return Err(Error::unsupported(format!(
                        "video size changed mid-stream ({}x{} -> {}x{}); insert a scale filter",
                        exp.width, exp.height, v.width, v.height
                    )));
                }
                let mark = match t {
                    Target::Node(n, pad) => self.nodes[n].in_range[pad],
                    _ => None,
                };
                let range = match t {
                    Target::Output(o) if self.outputs[o].full_range => Some(ColorRange::Full),
                    Target::Output(o) if self.outputs[o].limited_range => Some(ColorRange::Limited),
                    Target::Node(n, pad) => self.nodes[n].in_range[pad],
                    _ => None,
                }
                .filter(|r| exp.pix_fmt.is_yuv() && v.color.is_full() != (*r == ColorRange::Full));
                let joint = match t {
                    Target::Node(n, pad) => self.nodes[n].in_matrix[pad],
                    _ => None,
                };
                if let (Some(m), false) = (joint, v.format.is_yuv()) {
                    // (RGB goes back in the matrix of the first input that has one)
                    v.color.matrix = m;
                }
                let matrix = joint.filter(|m| {
                    exp.pix_fmt.is_yuv() && !exp.pix_fmt.is_gray() && m.coefficients() != v.color.matrix.coefficients()
                });
                let mut v = if range.is_some() || matrix.is_some() {
                    // (what is not marked counts as BT.601, and is not marked afterwards either)
                    let to = matrix.map_or(ColorMatrix::Unspecified, |m| match m {
                        ColorMatrix::Unspecified => ColorMatrix::Smpte170m,
                        m => m,
                    });
                    let color = ColorInfo {
                        range: range.unwrap_or(ColorRange::Unspecified),
                        matrix: to,
                        ..ColorInfo::UNSPECIFIED
                    };
                    let mut v = pixconv::convert_with(&v, exp.pix_fmt, color)?;
                    if let Some(m) = matrix {
                        v.color.matrix = m;
                    }
                    v
                } else if v.format != exp.pix_fmt {
                    if pixconv::Converter::remembers(exp.pix_fmt) {
                        let i = converters.iter().position(|(o, _)| *o == t).unwrap_or_else(|| {
                            converters.push((t, pixconv::Converter::default()));
                            converters.len() - 1
                        });
                        converters[i].1.convert(&v, exp.pix_fmt)?
                    } else {
                        pixconv::convert_owned(v, exp.pix_fmt)?
                    }
                } else {
                    v
                };
                if let Some(r) = mark {
                    v.color.range = r;
                }
                Ok(Frame::Video(v))
            }
            Frame::Audio(mut a) => {
                // Filters work on planar f32 unless they ask for the frames as they are;
                // what leaves the graph keeps its format (the encoder converts it).
                let keep = match t {
                    Target::Node(n, _) => self.nodes[n].filter.takes_any_sample_format(),
                    _ => true,
                };
                if !keep && a.format() != SampleFormat::F32 {
                    a.data = AudioData::F32(a.data.to_f32());
                }
                Ok(Frame::Audio(a))
            }
        }
    }

    fn node_done(&self, n: usize, depth: usize) -> bool {
        let node = &self.nodes[n];
        if node.finished || node.filter.is_done() {
            return true;
        }
        if depth > 64 || node.out_links.is_empty() {
            return false;
        }
        node.out_links.iter().all(|t| match *t {
            Target::None => true,
            Target::Node(m, _) => self.node_done(m, depth + 1),
            Target::Output(o) => self.outputs[o].closed,
        })
    }

    /// True when frames pushed into graph input `i` can no longer influence any output.
    pub fn input_done(&self, i: usize) -> bool {
        match self.inputs[i].target {
            Target::Node(n, _) => self.node_done(n, 0),
            Target::Output(o) => self.outputs[o].closed,
            Target::None => true,
        }
    }

    /// True when every output is finished or closed.
    pub fn all_outputs_done(&self) -> bool {
        self.outputs.iter().all(|o| o.eof || o.closed)
    }

    fn run(&mut self) -> Result<()> {
        while let Some(item) = self.queue.pop_front() {
            match item {
                Item::Frame(t, frame) => match t {
                    Target::None => {}
                    Target::Output(o) => {
                        if !self.outputs[o].closed {
                            let f = self.adapt(t, frame)?;
                            self.ready.push((o, f));
                        }
                    }
                    Target::Node(n, pad) => {
                        if self.nodes[n].finished {
                            continue;
                        }
                        // timeline editing goes by ffmpeg's frames: take a merged one apart
                        if self.nodes[n].enable.is_some() || self.nodes[n].split_blocks {
                            if let Frame::Audio(a) = &frame {
                                if a.blocks.len() > 1 {
                                    let parts = split_blocks(a);
                                    for part in parts.into_iter().rev() {
                                        self.queue.push_front(Item::Frame(t, Frame::Audio(part)));
                                    }
                                    continue;
                                }
                            }
                        }
                        let f = self.adapt(t, frame)?;
                        let mut out = std::mem::take(&mut self.scratch);
                        let node = &mut self.nodes[n];
                        if node.adopt_fmt {
                            node.adopt_fmt = false;
                            if let Frame::Audio(a) = &f {
                                node.filter.set_output_sample_format(a.format());
                            }
                        }
                        if let Some(e) = &node.enable {
                            let (w, h) = match &f {
                                Frame::Video(v) => (v.width as f64, v.height as f64),
                                Frame::Audio(_) => (f64::NAN, f64::NAN),
                            };
                            let on = if pad == 0 {
                                let t = frame_secs(&f).unwrap_or(f64::NAN);
                                let on = e.eval(&[t, node.frames_in as f64, f64::NAN, w, h]) != 0.0;
                                node.frames_in += 1;
                                Some(on)
                            } else {
                                None
                            };
                            if let Some(on) = on {
                                if !node.filter.set_enabled(on) && !on {
                                    // disabled: the frame goes on untouched
                                    out.push((0, f));
                                    self.emit(n, &mut out);
                                    self.scratch = out;
                                    continue;
                                }
                            }
                        }
                        let node = &mut self.nodes[n];
                        let r = in_ctx(&node.log_ctx, || node.filter.push(pad, f, &mut out));
                        if let Err(e) = r {
                            let name = self.nodes[n].name.clone();
                            return Err(match e {
                                Error::Eof | Error::Again => Error::invalid(format!("filter '{name}' failed")),
                                other => Error::InvalidData(format!("filter '{name}': {other}")),
                            });
                        }
                        self.emit(n, &mut out);
                        self.scratch = out;
                    }
                },
                Item::Eof(t) => match t {
                    Target::None => {}
                    Target::Output(o) => self.outputs[o].eof = true,
                    Target::Node(n, pad) => {
                        if self.nodes[n].in_eof[pad] {
                            continue;
                        }
                        self.nodes[n].in_eof[pad] = true;
                        let mut out = std::mem::take(&mut self.scratch);
                        let node = &mut self.nodes[n];
                        in_ctx(&node.log_ctx, || node.filter.input_eof(pad, &mut out))?;
                        self.emit(n, &mut out);
                        if self.nodes[n].in_eof.iter().all(|e| *e) {
                            if self.nodes[n].filter.has_tail() {
                                self.nodes[n].tail = true;
                                self.tails += 1;
                            } else {
                                self.finish_node(n, &mut out)?;
                            }
                        }
                        self.scratch = out;
                    }
                },
            }
        }
        Ok(())
    }

    fn emit(&mut self, n: usize, out: &mut FilterOutput) {
        for (pad, f) in out.drain(..) {
            if let Some(&t) = self.nodes[n].out_links.get(pad) {
                self.queue.push_back(Item::Frame(t, f));
            }
        }
    }

    fn finish_node(&mut self, n: usize, out: &mut FilterOutput) -> Result<()> {
        if self.nodes[n].finished {
            return Ok(());
        }
        let node = &mut self.nodes[n];
        in_ctx(&node.log_ctx, || node.filter.flush(out))?;
        self.emit(n, out);
        self.nodes[n].finished = true;
        for i in 0..self.nodes[n].out_links.len() {
            let t = self.nodes[n].out_links[i];
            self.queue.push_back(Item::Eof(t));
        }
        Ok(())
    }

    /// Feed one frame into graph input `i`.
    pub fn push(&mut self, i: usize, mut frame: Frame) -> Result<()> {
        if self.inputs[i].eof {
            return Ok(());
        }
        // (a file with transparency has its colours as they are)
        if let Frame::Video(v) = &mut frame {
            if v.alpha == fffmpeg_core::AlphaMode::Unspecified && v.format.has_alpha() {
                v.alpha = fffmpeg_core::AlphaMode::Straight;
            }
        }
        let t = self.inputs[i].target;
        // filters that outlived their own inputs keep up with the inputs still running
        // ... and sources cover the whole of an audio frame, not only its start
        if self.tails > 0 || (matches!(frame, Frame::Audio(_)) && self.has_sources()) {
            if let Some(secs) = frame_end_secs(&frame) {
                self.pull_sources_until(secs)?;
            }
        }
        self.queue.push_back(Item::Frame(t, frame));
        self.run()
    }

    /// Every consumer is gone: filters drop what they hold back.
    pub fn abandon(&mut self) {
        for n in self.nodes.iter_mut().filter(|n| !n.finished) {
            n.filter.abandon();
        }
    }

    /// Signal the end of graph input `i`.
    pub fn input_eof(&mut self, i: usize) -> Result<()> {
        if self.inputs[i].eof {
            return Ok(());
        }
        self.inputs[i].eof = true;
        let t = self.inputs[i].target;
        self.queue.push_back(Item::Eof(t));
        self.run()
    }

    /// Run every active source filter once. Returns false when no source is active any more.
    /// With `until`, sources that already produced frames up to that time (seconds) are skipped.
    pub fn pull_sources(&mut self, until: Option<f64>) -> Result<bool> {
        let mut active = false;
        for n in 0..self.nodes.len() {
            if !(self.nodes[n].in_media.is_empty() || self.nodes[n].tail) || self.nodes[n].finished {
                continue;
            }
            if self.node_done(n, 0) {
                let mut out = std::mem::take(&mut self.scratch);
                self.finish_node(n, &mut out)?;
                self.scratch = out;
                self.run()?;
                continue;
            }
            if let Some(t) = until {
                if self.nodes[n].source_time >= t {
                    active = true;
                    continue;
                }
            }
            let mut out = std::mem::take(&mut self.scratch);
            let node = &mut self.nodes[n];
            match in_ctx(&node.log_ctx, || node.filter.pull(&mut out)) {
                Ok(()) => {
                    if let Some(ts) = out.iter().filter_map(|(_, f)| frame_end_secs(f)).reduce(f64::max) {
                        self.nodes[n].source_time = ts;
                    }
                    self.emit(n, &mut out);
                    active = true;
                }
                Err(Error::Eof) => {
                    self.emit(n, &mut out);
                    self.finish_node(n, &mut out)?;
                }
                Err(e) => return Err(e),
            }
            self.scratch = out;
            self.run()?;
        }
        Ok(active)
    }

    /// Pull sources until each has produced frames up to `t` seconds (or ended).
    pub fn pull_sources_until(&mut self, t: f64) -> Result<()> {
        let mut guard = 0;
        loop {
            let pending = self.nodes.iter().enumerate().any(|(i, n)| {
                (n.in_media.is_empty() || n.tail) && !n.finished && n.source_time < t && !self.node_done(i, 0)
            });
            if !pending || guard > 100_000 {
                return Ok(());
            }
            self.pull_sources(Some(t))?;
            guard += 1;
        }
    }

    /// Terminate every source filter (used when all real inputs have ended).
    pub fn finish_sources(&mut self) -> Result<()> {
        for n in 0..self.nodes.len() {
            if (self.nodes[n].in_media.is_empty() || self.nodes[n].tail) && !self.nodes[n].finished {
                let mut out = std::mem::take(&mut self.scratch);
                self.finish_node(n, &mut out)?;
                self.scratch = out;
            }
        }
        self.run()
    }

    /// Frames produced so far: `(output index, frame)`.
    pub fn take_outputs(&mut self) -> Vec<(usize, Frame)> {
        std::mem::take(&mut self.ready)
    }

    pub fn has_output(&self) -> bool {
        !self.ready.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_simple_chain() {
        let c = parse_graph("scale=640:480,format=yuv420p").unwrap();
        assert_eq!(c.len(), 1);
        assert_eq!(c[0][0].name, "scale");
        assert_eq!(c[0][0].args, "640:480");
        assert_eq!(c[0][1].args, "yuv420p");
    }

    #[test]
    fn parse_complex() {
        let c = parse_graph("[0:v]scale=320:-1[a];[a][1:v]overlay=x='if(gt(t,1),10,0)':y=5[out]").unwrap();
        assert_eq!(c.len(), 2);
        assert_eq!(c[0][0].in_labels, vec!["0:v"]);
        assert_eq!(c[0][0].out_labels, vec!["a"]);
        assert_eq!(c[1][0].in_labels, vec!["a", "1:v"]);
        assert_eq!(c[1][0].args, "x=if(gt(t,1),10,0):y=5");
        assert_eq!(c[1][0].out_labels, vec!["out"]);
        assert!(parse_graph("[a").is_err());
        assert!(parse_graph("").is_err());
    }

    // ---- executor tests with tiny fake filters ----
    use fffmpeg_core::{FilterDesc, Options, Rational, VideoFrame};

    struct Dup;
    impl Filter for Dup {
        fn inputs(&self) -> Vec<MediaType> {
            vec![MediaType::Video]
        }
        fn outputs(&self) -> Vec<MediaType> {
            vec![MediaType::Video]
        }
        fn accepted_pix_fmts(&self, _pad: usize) -> Option<Vec<PixelFormat>> {
            Some(vec![PixelFormat::Gray8])
        }
        fn configure(&mut self, i: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
            assert_eq!(i[0].pix_fmt, PixelFormat::Gray8);
            Ok(i.to_vec())
        }
        fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
            out.push((0, frame.clone()));
            out.push((0, frame));
            Ok(())
        }
    }
    struct Split2;
    impl Filter for Split2 {
        fn inputs(&self) -> Vec<MediaType> {
            vec![MediaType::Video]
        }
        fn outputs(&self) -> Vec<MediaType> {
            vec![MediaType::Video, MediaType::Video]
        }
        fn configure(&mut self, i: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
            Ok(vec![i[0].clone(), i[0].clone()])
        }
        fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
            out.push((0, frame.clone()));
            out.push((1, frame));
            Ok(())
        }
    }
    /// Emits one frame per pair of inputs; holds unmatched frames until flush.
    struct Pair {
        a: VecDeque<Frame>,
        b: VecDeque<Frame>,
    }
    impl Filter for Pair {
        fn inputs(&self) -> Vec<MediaType> {
            vec![MediaType::Video, MediaType::Video]
        }
        fn outputs(&self) -> Vec<MediaType> {
            vec![MediaType::Video]
        }
        fn configure(&mut self, i: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
            Ok(vec![i[0].clone()])
        }
        fn push(&mut self, pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
            if pad == 0 {
                self.a.push_back(frame)
            } else {
                self.b.push_back(frame)
            }
            while !self.a.is_empty() && !self.b.is_empty() {
                self.b.pop_front();
                out.push((0, self.a.pop_front().unwrap()));
            }
            Ok(())
        }
        fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
            for f in self.a.drain(..) {
                out.push((0, f));
            }
            Ok(())
        }
    }
    struct Counter {
        n: i64,
        max: i64,
    }
    impl Filter for Counter {
        fn inputs(&self) -> Vec<MediaType> {
            vec![]
        }
        fn outputs(&self) -> Vec<MediaType> {
            vec![MediaType::Video]
        }
        fn configure(&mut self, _i: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
            Ok(vec![LinkInfo::video(4, 4, PixelFormat::Rgb24, Rational::new(10, 1), Rational::new(1, 10))])
        }
        fn push(&mut self, _pad: usize, _frame: Frame, _out: &mut FilterOutput) -> Result<()> {
            unreachable!()
        }
        fn pull(&mut self, out: &mut FilterOutput) -> Result<()> {
            if self.n >= self.max {
                return Err(Error::Eof);
            }
            out.push((0, frame(self.n)));
            self.n += 1;
            Ok(())
        }
    }

    fn frame(pts: i64) -> Frame {
        let mut f = VideoFrame::new(PixelFormat::Rgb24, 4, 4);
        f.pts = Some(pts);
        f.time_base = Rational::new(1, 10);
        Frame::Video(f)
    }

    fn test_registry() -> Registry {
        let mut r = Registry::new();
        let mut add = |name: &'static str, make: fn(&Options) -> Result<Box<dyn Filter>>| {
            r.add_filter(FilterDesc { name, description: "", positional: &["n"], make, signature: "" });
        };
        add("dup", |_| Ok(Box::new(Dup)));
        add("split2", |_| Ok(Box::new(Split2)));
        add("pair", |_| Ok(Box::new(Pair { a: VecDeque::new(), b: VecDeque::new() })));
        add("counter", |o| Ok(Box::new(Counter { n: 0, max: o.get_or("n", 3) })));
        r
    }

    fn info() -> LinkInfo {
        LinkInfo::video(4, 4, PixelFormat::Rgb24, Rational::new(10, 1), Rational::new(1, 10))
    }

    #[test]
    fn chain_with_auto_conversion() {
        let reg = test_registry();
        let mut g = Graph::parse("dup,dup", &reg).unwrap();
        assert_eq!((g.inputs.len(), g.outputs.len()), (1, 1));
        g.outputs[0].accept = Some(vec![PixelFormat::Yuv420p]);
        g.configure(&[info()]).unwrap();
        assert_eq!(g.outputs[0].info.as_ref().unwrap().pix_fmt, PixelFormat::Yuv420p);
        g.push(0, frame(0)).unwrap();
        let out = g.take_outputs();
        assert_eq!(out.len(), 4);
        for (_, f) in &out {
            let Frame::Video(v) = f else { panic!() };
            assert_eq!(v.format, PixelFormat::Yuv420p);
        }
        g.input_eof(0).unwrap();
        assert!(g.outputs[0].eof && g.all_outputs_done());
    }

    #[test]
    fn labels_split_and_join() {
        let reg = test_registry();
        let mut g = Graph::parse("[in]split2[a][b];[a]dup[c];[c][b]pair[out]", &reg).unwrap();
        assert_eq!(g.inputs[0].label.as_deref(), Some("in"));
        assert_eq!(g.outputs[0].label.as_deref(), Some("out"));
        g.configure(&[info()]).unwrap();
        for i in 0..3 {
            g.push(0, frame(i)).unwrap();
        }
        // dup doubles branch a (6 frames), branch b has 3 → 3 pairs so far
        assert_eq!(g.take_outputs().len(), 3);
        g.input_eof(0).unwrap();
        // flush releases the 3 unmatched frames of branch a
        assert_eq!(g.take_outputs().len(), 3);
        assert!(g.outputs[0].eof);
    }

    #[test]
    fn sources_and_early_close() {
        let reg = test_registry();
        let mut g = Graph::parse("counter=5", &reg).unwrap();
        assert!(g.inputs.is_empty() && g.has_sources());
        g.configure(&[]).unwrap();
        let mut n = 0;
        while g.pull_sources(None).unwrap() {
            n += g.take_outputs().len();
        }
        n += g.take_outputs().len();
        assert_eq!(n, 5);
        assert!(g.outputs[0].eof);

        // a source mixed with a real input is pulled up to the input's timestamps
        let mut g = Graph::parse("counter=100[s];[s][0:v]pair", &reg).unwrap();
        g.configure(&[info()]).unwrap();
        g.pull_sources_until(0.25).unwrap();
        g.push(0, frame(2)).unwrap();
        assert_eq!(g.take_outputs().len(), 1);
        // closing the output makes the input "done" so upstream can stop
        assert!(!g.input_done(0));
        g.outputs[0].closed = true;
        assert!(g.input_done(0));
    }

    /// Passes frames on, darkened: to see whether the filter ran.
    struct Mark;
    impl Filter for Mark {
        fn inputs(&self) -> Vec<MediaType> {
            vec![MediaType::Video]
        }
        fn outputs(&self) -> Vec<MediaType> {
            vec![MediaType::Video]
        }
        fn configure(&mut self, i: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
            Ok(i.to_vec())
        }
        fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
            let Frame::Video(mut v) = frame else { return Err(Error::invalid("video")) };
            v.planes[0].data.fill(9);
            out.push((0, Frame::Video(v)));
            Ok(())
        }
    }
    /// Repeats its last frame for ever once the input is over.
    struct Hold {
        last: Option<Frame>,
        ended: bool,
    }
    impl Filter for Hold {
        fn inputs(&self) -> Vec<MediaType> {
            vec![MediaType::Video]
        }
        fn outputs(&self) -> Vec<MediaType> {
            vec![MediaType::Video]
        }
        fn configure(&mut self, i: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
            Ok(i.to_vec())
        }
        fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
            self.last = Some(frame.clone());
            out.push((0, frame));
            Ok(())
        }
        fn input_eof(&mut self, _pad: usize, _out: &mut FilterOutput) -> Result<()> {
            self.ended = true;
            Ok(())
        }
        fn has_tail(&self) -> bool {
            self.ended && self.last.is_some()
        }
        fn pull(&mut self, out: &mut FilterOutput) -> Result<()> {
            let mut f = self.last.clone().ok_or(Error::Eof)?;
            f.set_pts(f.pts().map(|p| p + 1));
            self.last = Some(f.clone());
            out.push((0, f));
            Ok(())
        }
    }

    #[test]
    fn timeline_enable() {
        let mut reg = test_registry();
        // only filters with timeline support in ffmpeg take `enable`
        reg.add_filter(FilterDesc {
            name: "negate",
            description: "",
            positional: &[],
            make: |_| Ok(Box::new(Mark)),
            signature: "",
        });
        reg.add_filter(FilterDesc {
            name: "scale",
            description: "",
            positional: &[],
            make: |_| Ok(Box::new(Mark)),
            signature: "",
        });
        assert!(matches!(Graph::parse("scale=enable='gt(t,1)'", &reg), Err(Error::Unsupported(_))));
        assert!(Graph::parse("negate=enable='gt(t,'", &reg).is_err());
        let mut g = Graph::parse("negate=enable='between(t,0.15,0.35)+eq(n,6)'", &reg).unwrap();
        g.configure(&[info()]).unwrap();
        for i in 0..8 {
            g.push(0, frame(i)).unwrap();
        }
        let ran: Vec<bool> = g
            .take_outputs()
            .into_iter()
            .map(|(_, f)| matches!(&f, Frame::Video(v) if v.planes[0].data[0] == 9))
            .collect();
        assert_eq!(ran, [false, false, true, true, false, false, true, false]);
    }

    #[test]
    fn endless_tail_runs_until_the_output_closes() {
        let mut reg = test_registry();
        reg.add_filter(FilterDesc {
            name: "hold",
            description: "",
            positional: &[],
            make: |_| Ok(Box::new(Hold { last: None, ended: false })),
            signature: "",
        });
        let mut g = Graph::parse("hold", &reg).unwrap();
        g.configure(&[info()]).unwrap();
        g.push(0, frame(0)).unwrap();
        assert!(!g.has_tails());
        g.input_eof(0).unwrap();
        assert!(g.has_tails() && !g.outputs[0].eof);
        assert_eq!(g.take_outputs().len(), 1);
        for _ in 0..5 {
            assert!(g.pull_sources(None).unwrap());
        }
        let out = g.take_outputs();
        assert_eq!(out.len(), 5);
        assert_eq!(out[4].1.pts(), Some(5));
        // the consumer has enough
        g.outputs[0].closed = true;
        assert!(!g.has_tails());
        assert!(!g.pull_sources(None).unwrap());
        assert!(g.all_outputs_done());
    }

    /// Audio with a fixed format, and a mixer that insists on equal inputs.
    struct Tone(u32, u16);
    impl Filter for Tone {
        fn inputs(&self) -> Vec<MediaType> {
            vec![]
        }
        fn outputs(&self) -> Vec<MediaType> {
            vec![MediaType::Audio]
        }
        fn configure(&mut self, _i: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
            Ok(vec![LinkInfo::audio(self.0, self.1)])
        }
        fn push(&mut self, _pad: usize, _frame: Frame, _out: &mut FilterOutput) -> Result<()> {
            Err(Error::invalid("source"))
        }
    }
    struct Rate(u32, u16);
    impl Filter for Rate {
        fn inputs(&self) -> Vec<MediaType> {
            vec![MediaType::Audio]
        }
        fn outputs(&self) -> Vec<MediaType> {
            vec![MediaType::Audio]
        }
        fn configure(&mut self, _i: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
            Ok(vec![LinkInfo::audio(self.0, self.1)])
        }
        fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
            out.push((0, frame));
            Ok(())
        }
    }
    struct Mix2(bool);
    impl Filter for Mix2 {
        fn inputs(&self) -> Vec<MediaType> {
            vec![MediaType::Audio, MediaType::Audio]
        }
        fn outputs(&self) -> Vec<MediaType> {
            vec![MediaType::Audio]
        }
        fn audio_input_ref(&self, pad: usize) -> Option<(usize, bool)> {
            (pad != 0).then_some((0, self.0))
        }
        fn configure(&mut self, i: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
            if i[0].sample_rate != i[1].sample_rate || (self.0 && i[0].channels != i[1].channels) {
                return Err(Error::arg("inputs differ"));
            }
            Ok(vec![LinkInfo::audio(i[0].sample_rate, i[0].channels + if self.0 { 0 } else { i[1].channels })])
        }
        fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
            out.push((0, frame));
            Ok(())
        }
    }

    #[test]
    fn mismatched_audio_inputs_get_a_converter() {
        let mut reg = test_registry();
        reg.add_filter(FilterDesc {
            name: "a44",
            description: "",
            positional: &[],
            make: |_| Ok(Box::new(Tone(44100, 2))),
            signature: "",
        });
        reg.add_filter(FilterDesc {
            name: "a16",
            description: "",
            positional: &[],
            make: |_| Ok(Box::new(Tone(16000, 1))),
            signature: "",
        });
        reg.add_filter(FilterDesc {
            name: "mix",
            description: "",
            positional: &[],
            make: |_| Ok(Box::new(Mix2(true))),
            signature: "",
        });
        reg.add_filter(FilterDesc {
            name: "merge",
            description: "",
            positional: &[],
            make: |_| Ok(Box::new(Mix2(false))),
            signature: "",
        });
        // without an `aresample` in the registry the filter's own check decides
        let mut g = Graph::parse("a44[a];a16[b];[a][b]mix", &reg).unwrap();
        assert!(g.configure(&[]).is_err());
        // a stand-in converter: `aresample=<rate>[:ochl=<layout>][:osf=flt]`
        reg.add_filter(FilterDesc {
            name: "aresample",
            description: "",
            positional: &["sample_rate"],
            make: |o| {
                let ch = match o.get("ochl") {
                    Some("stereo") => 2,
                    Some("mono") => 1,
                    Some(_) => 6,
                    None => 0,
                };
                Ok(Box::new(Rate(o.get_or("sample_rate", 0), ch)))
            },
            signature: "",
        });
        // the first input decides: rate and layout for a mixer ...
        let mut g = Graph::parse("a44[a];a16[b];[a][b]mix", &reg).unwrap();
        g.configure(&[]).unwrap();
        let o = g.outputs[0].info.clone().unwrap();
        assert_eq!((o.sample_rate, o.channels), (44100, 2));
        assert_eq!(g.nodes.len(), 4);
        let mut g = Graph::parse("a16[a];a44[b];[a][b]mix", &reg).unwrap();
        g.configure(&[]).unwrap();
        let o = g.outputs[0].info.clone().unwrap();
        assert_eq!((o.sample_rate, o.channels), (16000, 1));
        // ... only the rate where the layouts may differ (the stand-in keeps 0 channels then)
        let mut g = Graph::parse("a44[a];a16[b];[a][b]merge", &reg).unwrap();
        g.configure(&[]).unwrap();
        assert_eq!(g.outputs[0].info.clone().unwrap().sample_rate, 44100);
        // equal inputs are left alone
        let mut g = Graph::parse("a44[a];a44[b];[a][b]mix", &reg).unwrap();
        g.configure(&[]).unwrap();
        assert_eq!(g.nodes.len(), 3);
    }

    #[test]
    fn errors() {
        let reg = test_registry();
        assert!(matches!(Graph::parse("nope", &reg), Err(Error::NotFound(_))));
        assert!(Graph::parse("[a][b][c]dup", &reg).is_err());
        let mut g = Graph::parse("dup", &reg).unwrap();
        assert!(g.configure(&[]).is_err());
    }

    #[test]
    fn pix_fmt_choice() {
        use PixelFormat::*;
        assert_eq!(choose_pix_fmt(Rgba, &[Yuv420p, Yuva420p, Rgb24]), Yuva420p);
        assert_eq!(choose_pix_fmt(Yuv444p, &[Yuv420p, Yuv422p, Yuv444p]), Yuv444p);
        assert_eq!(choose_pix_fmt(Nv12, &[Yuv444p, Yuv420p, Rgb24]), Yuv420p);
        assert_eq!(choose_pix_fmt(Yuv420p10le, &[Yuv420p, Yuv444p16le]), Yuv444p16le);
        assert_eq!(choose_pix_fmt(Gray8, &[Rgb24, Yuv420p]), Rgb24);
    }
}
