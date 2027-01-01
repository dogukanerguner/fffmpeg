//! Encoder parameters.
use fffmpeg_core::options::parse_size;
use fffmpeg_core::{ColorMatrix, ColorRange, EncoderConfig, Error, Options, PixelFormat, Rational, Result};

/// Bits per sample of the stream for pictures in this format.
pub fn depth(format: Option<PixelFormat>) -> u32 {
    match format {
        Some(
            PixelFormat::Yuv420p10le | PixelFormat::Yuv422p10le | PixelFormat::Yuv444p10le | PixelFormat::Gray10le,
        ) => 10,
        _ => 8,
    }
}

/// Columns and rows of a macroblock's chroma blocks for pictures in this format.
fn chroma_block(format: Option<PixelFormat>) -> [usize; 2] {
    match format {
        Some(PixelFormat::Yuv444p | PixelFormat::Yuv444p10le) => [16, 16],
        Some(PixelFormat::Yuv422p | PixelFormat::Yuv422p10le) => [8, 16],
        _ => [8, 8],
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    Baseline,
    Main,
    High,
    High10,
    High422,
    /// High 4:4:4 Predictive.
    High444,
}

impl Profile {
    pub fn idc(self) -> u8 {
        match self {
            Profile::Baseline => 66,
            Profile::Main => 77,
            Profile::High => 100,
            Profile::High10 => 110,
            Profile::High422 => 122,
            Profile::High444 => 244,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RateControl {
    /// Constant quantiser (the QP of P pictures).
    Cqp(i32),
    /// Constant rate factor.
    Crf(f32),
    /// Average bitrate in bits per second.
    Abr(u64),
}

/// Hypothetical reference decoder signalling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hrd {
    None,
    /// The bitrate stays below the signalled one.
    Vbr,
    /// The bitrate is the signalled one, with filler data where the pictures need less.
    Cbr,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum MeMethod {
    Dia,
    Hex,
    Umh,
}

#[derive(Clone, Debug)]
pub struct Params {
    pub width: usize,
    pub height: usize,
    pub mb_w: usize,
    pub mb_h: usize,
    pub fps: Rational,
    pub time_base: Rational,
    pub sar: Rational,
    pub profile: Profile,
    /// Bits per sample. Quantisers are those of the standard here: with more than 8 bits they
    /// go below 0, by [`Params::qp_bd`].
    pub depth: u32,
    /// The levels are the residual itself (`-qp 0`).
    pub lossless: bool,
    /// Columns of a macroblock's chroma blocks: 8, or 16 with 4:4:4.
    pub mb_cw: usize,
    /// Rows of a macroblock's chroma blocks: 8 with 4:2:0, 16 with 4:2:2 and 4:4:4.
    pub mb_ch: usize,
    pub level_idc: u8,
    pub cabac: bool,
    pub t8x8: bool,
    pub refs: usize,
    pub bframes: usize,
    pub b_adapt: bool,
    pub b_pyramid: bool,
    /// Weight bi-prediction by picture distance.
    pub weightb: bool,
    /// Explicit weights in P pictures where the brightness changes.
    pub weightp: bool,
    pub keyint: usize,
    /// Instead of key pictures, a column of intra macroblocks passes through the P pictures
    /// every this many pictures (0: off).
    pub refresh: usize,
    pub min_keyint: usize,
    /// Scene cut sensitivity (0 = off).
    pub scenecut: i32,
    pub rc: RateControl,
    pub vbv_maxrate: u64,
    /// Two-pass encoding: bit 0 writes the statistics file, bit 1 reads it.
    pub pass: u8,
    pub stats: Option<String>,
    pub vbv_bufsize: u64,
    /// Share of the buffer that is full at the start.
    pub vbv_init: f64,
    /// Buffer parameters in the stream.
    pub hrd: Hrd,
    /// Pad the stream so that the buffer never runs over.
    pub filler: bool,
    pub qmin: i32,
    pub qmax: i32,
    pub ip_factor: f32,
    pub pb_factor: f32,
    pub qcomp: f32,
    pub aq_strength: f32,
    /// The macroblocks of a picture that is a gradient are quantised finer by at least the first of
    /// these, see [`crate::lookahead::finer`], and by the second on top of that (none: like any other).
    pub calm_qp: Option<[f32; 2]>,
    pub chroma_qp_offset: i32,
    pub me: MeMethod,
    pub me_range: i32,
    /// Sub-sample refinement effort, 0..=9.
    pub subme: u8,
    /// SAD per sample of the best starting point above which a block gets a wide search.
    pub me_wide: u32,
    /// Where it has gained nothing in the blocks around only one macroblock in so many of a
    /// row gets it.
    pub me_wide_every: usize,
    /// A search ends with the whole-sample vectors when their SAD is not within one part in so
    /// many of the best so far (0: never).
    pub sad_near: u32,
    pub p8x8: bool,
    pub i4x4: bool,
    pub i8x8: bool,
    pub b8x8: bool,
    /// 0 off, 1 final encode, 2 everywhere.
    pub trellis: u8,
    /// Without it, still for noise, which is all residual.
    pub trellis_noise: bool,
    /// Search partitions only around the vectors found for the macroblock.
    pub part_quick: bool,
    /// Half-sample refinement by SAD.
    pub hpel_sad: bool,
    /// B partitions use a list when its 16x16 cost is within this many 64ths of the better one's.
    pub list_slack: u32,
    /// The search in the second list ends when its cost is not within one part in so many of the
    /// first one's (0: never).
    pub list_near: u32,
    /// 16x8 and 8x16 are tried when the 8x8 cost is below this many 64ths of the best cost
    /// (0: never).
    pub rect_slack: u32,
    /// Blocks of a P macroblock only try the references whose cost for the whole macroblock
    /// is within this many 64ths of the best one's.
    pub ref_slack: u32,
    /// Partitions are only searched when the 16x16 cost is above this many lambdas, in P
    /// and in B pictures: below there is nothing for their extra bits to gain.
    pub part_min: [u32; 2],
    /// Intra 8x8 is only tried in P and B pictures when the Intra 16x16 cost is above
    /// this many lambdas.
    pub i8_min: u32,
    /// Intra 8x8 goes first, and Intra 4x4 is only tried when the best intra cost is still
    /// above this many lambdas (`None`: 4x4 first, always).
    pub i4_min: Option<u32>,
    /// Intra macroblocks of P pictures are only split where Intra 16x16 costs a good deal,
    /// and plane prediction is left out: hardly any bits, and noticeably less time.
    pub quick_intra: bool,
    /// Intra 4x4 is a choice in P and B pictures, too.
    pub i4_inter: bool,
    /// Intra coding is not tried where the look-ahead's cost of inter coding is below that of intra coding
    /// by more than 64 to this (0: always tried).
    pub intra_look: u32,
    /// Candidates whose SATD cost is within 1/this of the best are compared by
    /// rate-distortion cost.
    pub rd_near: u32,
    /// From this many lambdas on they have to come much nearer.
    pub rd_hot: u32,
    /// The other transform size is tried when the first one's cost is within one part in so many
    /// of the least.
    pub t8_near: u64,
    /// Skipping competes by rate-distortion cost when its SATD is within this many 64ths
    /// of the best candidate's cost.
    pub skip_near: u32,
    /// The early skip test takes the residual of a 4x4 block for nothing when its SAD
    /// is this many times the one that surely quantises to zero, and ...
    pub skip_sad: u32,
    /// ... of the macroblock when its decimation score is below this.
    pub skip_score: u32,
    /// What rounds up in it, in 64ths of a quantiser step: 16 is the plain quantiser.
    pub skip_bias: u32,
    /// Without a residual the macroblock is skipped if its error is worth less than so many bits
    /// (0: whatever it is), ...
    pub skip_bits: u32,
    /// ... and so many in a macroblock without texture, where errors show and add up, ...
    pub soft_bits: u32,
    /// Range of the search for these, if they are smooth and the picture is a gradient (0: the usual search).
    pub soft_range: i32,
    /// ... or if another vector for all of it does not lower the SATD by one part in so many (0:
    /// it is decided like any other macroblock).
    pub skip_gain: u32,
    /// It gives up at once when the SAD of an 8x8 block is this many times the one that surely
    /// quantises to zero.
    pub skip_limit: u32,
    /// How much of the mode decision is made by rate-distortion cost (with `rd`):
    /// 1 skip, intra or the best inter candidate; 2 all near inter candidates with both
    /// transform sizes; 3 also the motion vectors.
    pub rd_level: u8,
    /// The modes of intra blocks compete by rate-distortion cost: 0 never, 1 in I pictures, 2
    /// always.
    pub modes_rd: u8,
    /// Intra coding is tried when its SATD cost is at most that of inter coding and one part in
    /// so many.
    pub intra_near: u32,
    /// Candidates within one part in so many of the best get the better quantisation, too
    /// (0: only the best).
    pub second_look: u64,
    /// Try only the quarter-sample steps to the side of the cheaper half-sample ones first.
    pub qpel_side: bool,
    /// Chroma counts when vectors of P pictures are compared.
    pub chroma_me: bool,
    /// Rate estimates follow the context states through the picture.
    pub adapt: bool,
    pub deblock: bool,
    pub deblock_alpha: i32,
    pub deblock_beta: i32,
    pub fast_pskip: bool,
    /// Decide between skip, intra and inter by rate-distortion cost.
    pub rd: bool,
    /// Pictures may be coded while their references are, see [`Params::reach`].
    pub flow: bool,
    pub threads: usize,
    /// Frames of look-ahead used for frame type decisions and rate control.
    pub lookahead: usize,
    /// Look at every other macroblock only, and not as closely, when there is no macroblock tree.
    pub sparse_look: bool,
    pub mbtree: bool,
    /// Strength of the macroblock tree, 1 being the usual one.
    pub tree_strength: f32,
    /// Added to CRF to put it on libx264's scale (measured per preset).
    pub crf_offset: f64,
    pub psy: bool,
    /// Packets are Annex B with in-band parameter sets (else length-prefixed NALs).
    pub annexb: bool,
    pub aud: bool,
    pub zerolatency: bool,
    pub colour_primaries: u8,
    pub transfer: u8,
    pub matrix: u8,
    pub full_range: bool,
    /// Decode every packet with the native decoder and compare with the encoder's
    /// reconstruction (debugging aid).
    pub verify: bool,
    /// Write the reconstructed pictures (display order) to this file.
    pub dump_recon: Option<String>,
    /// What is taken from the hints of the source stream (`guided`), when the frames carry any
    /// ([`fffmpeg_core::hints`]): a sum of the `GUIDE_*` flags. 0: nothing, the frames'
    /// hints are not looked at.
    pub guided: u32,
    /// `seq_parameter_set_id` and `pic_parameter_set_id` of the sets written (`sps-id`, `pps-id`):
    /// other than zero where the stream is put between pictures of another encoder, whose
    /// sets stay valid beside these.
    pub sps_id: u32,
    pub pps_id: u32,
    /// `idr_pic_id` of the first IDR picture (`idr-pic-id`).
    pub first_idr_pic_id: u32,
    /// Lower bounds for `max_num_reorder_frames` and `max_dec_frame_buffering` as they are
    /// signalled (`reorder-frames`, `dpb-frames`): a decoder that goes on with a stream that
    /// reorders more keeps one output delay.
    pub signal_reorder: u32,
    pub signal_dpb: u32,
    /// Without B pictures: headers as with them, so that both make one stream (`b-headers`; 1: B pictures
    /// are no references, 2: they are).
    pub b_headers: u32,
    /// The colour description and the place of the chroma samples exactly as another stream
    /// gives them (`vui-signal`, `vui-chroma-loc`): `video_format`, full range, codes of
    /// primaries, transfer and matrix; types of the top and bottom field. `Some(None)`: not given.
    pub vui_signal: Option<Option<(u8, bool, Option<[u8; 3]>)>>,
    pub vui_chroma_loc: Option<[u32; 2]>,
}

/// The source's vectors are starting points of the motion search.
pub const GUIDE_MV: u32 = 1;
/// ... and where there are any, the search only looks around the best starting point.
pub const GUIDE_QUICK: u32 = 2;
/// Macroblocks the source coded in one piece (or skipped) are not split.
pub const GUIDE_PART: u32 = 4;
/// Macroblocks the source predicted from other pictures are not tried intra coded.
pub const GUIDE_INTER: u32 = 8;
/// Picture types are the source's.
pub const GUIDE_TYPES: u32 = 16;
/// Intra macroblocks of I pictures are coded the way the source's were (16x16, 8x8, 4x4).
pub const GUIDE_INTRA: u32 = 32;
/// Only the first reference and those the source's macroblock used are searched.
pub const GUIDE_REFS: u32 = 64;
/// Hints of larger pictures are taken for those of these pictures before they were scaled
/// down (which the caller has to know: whoever scales passes the hints on).
pub const GUIDE_SCALED: u32 = 128;
/// As [`GUIDE_PART`], only for macroblocks the source skipped.
pub const GUIDE_PART_SKIP: u32 = 256;
/// As [`GUIDE_INTER`], only for macroblocks the source skipped.
pub const GUIDE_INTER_SKIP: u32 = 512;

/// Conditions on the others. The source's picture types ([`GUIDE_TYPES`]) are taken only
/// where its quantiser is not much finer than the one here, and by so much coarser as its
/// structure costs more than ours: then its pictures are close to what their references
/// predict, and it pays to have ours in the same places; a fine source is like any other. And
/// in a picture of another type than the source's, or where the source's macroblock refers to
/// pictures that are no references here, only the vectors ([`GUIDE_MV`]) are used: the rest
/// says nothing about it.
pub const GUIDE_FIT: u32 = 1024;
/// `-guided auto`: the combination that was measured (docs/COMMAND-LINE.md). No clip of the
/// confirmation set took more bits at equal quality over CRF 20 to 32 than +1.5 %.
pub const GUIDE_AUTO: u32 =
    GUIDE_MV | GUIDE_QUICK | GUIDE_PART | GUIDE_TYPES | GUIDE_REFS | GUIDE_INTER_SKIP | GUIDE_FIT;

impl Params {
    /// `QpBdOffset`: how far quantisers go below 0.
    pub fn qp_bd(&self) -> i32 {
        6 * (self.depth as i32 - 8)
    }

    pub fn log2_max_frame_num(&self) -> u32 {
        8
    }
    /// Pictures an intra refresh takes: all there are until the next one, if the picture is
    /// wide enough.
    pub fn refresh_len(&self) -> usize {
        self.refresh.min(self.mb_w).min(1 << (self.log2_max_frame_num() - 1))
    }
    pub fn log2_max_poc_lsb(&self) -> u32 {
        8
    }
    pub fn poc_type(&self) -> u32 {
        if self.bframes > 0 || self.b_headers > 0 {
            0
        } else {
            2
        }
    }
}

/// `(level_idc, MaxMBPS, MaxFS, MaxDpbMbs, MaxBR in kbit/s, vertical MV range in samples,
/// MaxCPB in kbit)` (Table A-1).
pub static LEVELS: [(u8, u32, u32, u32, u32, i32, u32); 19] = [
    (10, 1485, 99, 396, 64, 64, 175),
    (11, 3000, 396, 900, 192, 128, 500),
    (12, 6000, 396, 2376, 384, 128, 1000),
    (13, 11880, 396, 2376, 768, 128, 2000),
    (20, 11880, 396, 2376, 2000, 128, 2000),
    (21, 19800, 792, 4752, 4000, 256, 4000),
    (22, 20250, 1620, 8100, 4000, 256, 4000),
    (30, 40500, 1620, 8100, 10000, 256, 10000),
    (31, 108000, 3600, 18000, 14000, 512, 14000),
    (32, 216000, 5120, 20480, 20000, 512, 20000),
    (40, 245760, 8192, 32768, 20000, 512, 25000),
    (41, 245760, 8192, 32768, 50000, 512, 62500),
    (42, 522240, 8704, 34816, 50000, 512, 62500),
    (50, 589824, 22080, 110400, 135000, 512, 135000),
    (51, 983040, 36864, 184320, 240000, 512, 240000),
    (52, 2073600, 36864, 184320, 240000, 512, 240000),
    (60, 4177920, 139264, 696320, 240000, 512, 240000),
    (61, 8355840, 139264, 696320, 480000, 512, 480000),
    (62, 16711680, 139264, 696320, 800000, 512, 800000),
];

fn opt<'a>(o: &'a Options, names: &[&str]) -> Option<&'a str> {
    names.iter().find_map(|n| o.get(n)).map(str::trim).filter(|v| !v.is_empty())
}

fn num<T: std::str::FromStr>(o: &Options, names: &[&str]) -> Result<Option<T>> {
    match opt(o, names) {
        None => Ok(None),
        Some(v) => v
            .parse::<T>()
            .map(Some)
            .map_err(|_| Error::arg(format!("libfffh264: invalid value '{v}' for option '{}'", names[0]))),
    }
}

fn flag(o: &Options, names: &[&str]) -> Result<Option<bool>> {
    match opt(o, names) {
        None => Ok(None),
        Some(v) => match v.to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => Ok(Some(true)),
            "0" | "false" | "no" | "off" => Ok(Some(false)),
            _ => Err(Error::arg(format!("libfffh264: invalid value '{v}' for option '{}'", names[0]))),
        },
    }
}

fn bitrate(o: &Options, names: &[&str]) -> Result<Option<u64>> {
    match opt(o, names) {
        None => Ok(None),
        Some(v) => parse_size(v)
            .map(Some)
            .ok_or_else(|| Error::arg(format!("libfffh264: invalid bitrate '{v}' for option '{}'", names[0]))),
    }
}

/// Say something once per process (an encoder is opened several times by some callers).
fn warn_once(line: String) {
    static SEEN: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if seen.len() < 64 && !seen.contains(&line) {
        eprintln!("{line}");
        seen.push(line);
    }
}

/// ffmpeg names of libx264 options for tools this encoder does not have.
const NO_EFFECT: [&str; 11] = [
    "slices",
    "slice-max-size",
    "psy-rd",
    "cplxblur",
    "b-bias",
    "noise_reduction",
    "crf_max",
    "bluray-compat",
    "avcintra-class",
    "ssim",
    "qblur",
];

/// Parameter names of `x264-params` / `x264opts` that name one of our options, and
/// their ffmpeg spelling.
const X264_NAMES: [(&str, &str); 57] = [
    ("chroma-me", "chroma-me"),
    ("nal-hrd", "nal-hrd"),
    ("filler", "filler"),
    ("vbv-init", "vbv-init"),
    ("intra-refresh", "intra-refresh"),
    ("weightp", "weightp"),
    ("keyint", "g"),
    ("min-keyint", "keyint_min"),
    ("scenecut", "sc_threshold"),
    ("bframes", "bf"),
    ("b-adapt", "b_strategy"),
    ("b-pyramid", "b-pyramid"),
    ("weightb", "weightb"),
    ("ref", "refs"),
    ("frameref", "refs"),
    ("deblock", "deblock"),
    ("filter", "deblock"),
    ("qp", "qp"),
    ("crf", "crf"),
    ("bitrate", "bitrate"),
    ("vbv-maxrate", "maxrate"),
    ("vbv-bufsize", "bufsize"),
    ("rc-lookahead", "rc-lookahead"),
    ("ipratio", "ipratio"),
    ("ip-factor", "ipratio"),
    ("pbratio", "pbratio"),
    ("pb-factor", "pbratio"),
    ("qcomp", "qcomp"),
    ("qpmin", "qmin"),
    ("qp-min", "qmin"),
    ("qpmax", "qmax"),
    ("qp-max", "qmax"),
    ("aq-mode", "aq-mode"),
    ("aq-strength", "aq-strength"),
    ("partitions", "partitions"),
    ("analyse", "partitions"),
    ("me", "motion-est"),
    ("merange", "me_range"),
    ("me-range", "me_range"),
    ("subme", "subq"),
    ("subq", "subq"),
    ("trellis", "trellis"),
    ("8x8dct", "8x8dct"),
    ("mbtree", "mbtree"),
    ("psy", "psy"),
    ("fast-pskip", "fast-pskip"),
    ("chroma-qp-offset", "chromaoffset"),
    ("aud", "aud"),
    ("threads", "threads"),
    ("level", "level"),
    ("profile", "profile"),
    ("preset", "preset"),
    ("tune", "tune"),
    ("colorprim", "color_primaries"),
    ("transfer", "color_trc"),
    ("colormatrix", "colorspace"),
    ("force-cfr", ""),
];

/// Parameters x264 knows and this encoder has no counterpart for.
const X264_NO_EFFECT: [&str; 29] = [
    "annexb",
    "b-bias",
    "bluray-compat",
    "chromaloc",
    "constrained-intra",
    "cplxblur",
    "crf-max",
    "cqm",
    "deadzone-inter",
    "deadzone-intra",
    "dct-decimate",
    "direct",
    "fps",
    "log",
    "lookahead-threads",
    "mixed-refs",
    "mvrange",
    "nr",
    "open-gop",
    "overscan",
    "psy-rd",
    "qblur",
    "qpstep",
    "ratetol",
    "sliced-threads",
    "slices",
    "stitchable",
    "sync-lookahead",
    "videoformat",
];

/// Merge `x264opts` and `x264-params` (`key=value:key=value`) over the other options:
/// as in ffmpeg, what these strings say wins. A name x264 does not have is an error.
fn merge_x264_strings(from: &Options, to: &mut Options) -> Result<()> {
    for list in ["x264opts", "x264-params", "x264_params"].iter().filter_map(|k| from.get(k)) {
        for item in list.split(':').map(str::trim).filter(|s| !s.is_empty()) {
            // A bare name is a switch.
            let (key, value) = item.split_once('=').map_or((item, "1"), |(k, v)| (k.trim(), v.trim()));
            let key = key.replace('_', "-");
            let (key, value) = match key.strip_prefix("no-") {
                Some("deblock") => ("no-deblock", if value == "0" { "0" } else { "1" }),
                Some(k) => (k, if value == "0" { "1" } else { "0" }),
                None => (key.as_str(), value),
            };
            match key {
                "no-deblock" => to.set("no-deblock", value),
                "nf" => to.set("no-deblock", value),
                "fullrange" => to.set("color_range", if matches!(value, "1" | "on" | "true") { "pc" } else { "tv" }),
                "cabac" => to.set("coder", if matches!(value, "0" | "false" | "no") { "cavlc" } else { "cabac" }),
                "keyint" if value == "infinite" => to.set("g", "1000000000"),
                "min-keyint" | "scenecut" | "level" if value == "auto" => {}
                _ => {
                    if let Some((_, name)) = X264_NAMES.iter().find(|(k, _)| *k == key) {
                        // These are in kbit/s there.
                        let kilo = matches!(key, "bitrate" | "vbv-maxrate" | "vbv-bufsize");
                        if !name.is_empty() {
                            to.set(*name, if kilo { format!("{value}k") } else { value.to_string() });
                        }
                        // The last rate control mode that is named counts.
                        for other in ["qp", "crf", "bitrate"] {
                            if matches!(key, "qp" | "crf" | "bitrate") && other != key {
                                to.remove(other);
                            }
                        }
                    } else if X264_NO_EFFECT.contains(&key) {
                        warn_once(format!("[libfffh264] x264 parameter '{key}' has no effect with this encoder."));
                    } else {
                        return Err(Error::arg(format!("libfffh264: unknown x264 parameter '{key}'")));
                    }
                }
            }
        }
    }
    Ok(())
}

pub const PRESETS: [&str; 10] =
    ["ultrafast", "superfast", "veryfast", "faster", "fast", "medium", "slow", "slower", "veryslow", "placebo"];

impl Params {
    /// Build the parameters from an encoder configuration (option names follow ffmpeg's libx264).
    pub fn from_config(cfg: &EncoderConfig) -> Result<Params> {
        let (width, height) = (cfg.params.width, cfg.params.height);
        if width == 0 || height == 0 {
            return Err(Error::arg("libfffh264: picture size is not set"));
        }
        let [mb_cw, mb_ch] = chroma_block(cfg.params.pix_fmt);
        if width % (16 / mb_cw) != 0 || height % (16 / mb_ch) != 0 {
            let (what, fix) = match mb_ch {
                16 => ("width must be even for 4:2:2", "trunc(iw/2)*2:ih"),
                _ => ("width and height must be even for 4:2:0", "trunc(iw/2)*2:trunc(ih/2)*2"),
            };
            return Err(Error::arg(format!(
                "libfffh264: {what} H.264 (got {width}x{height}); add e.g. -vf scale={fix}"
            )));
        }
        if width > 8192 || height > 8192 {
            return Err(Error::unsupported(format!("libfffh264: {width}x{height} is larger than 8192x8192")));
        }
        let depth = depth(cfg.params.pix_fmt);
        let qp_bd = 6 * (depth as i32 - 8);
        match cfg.params.pix_fmt {
            None
            | Some(
                PixelFormat::Yuv420p
                | PixelFormat::Yuv420p10le
                | PixelFormat::Yuv422p
                | PixelFormat::Yuv422p10le
                | PixelFormat::Yuv444p
                | PixelFormat::Yuv444p10le
                | PixelFormat::Gray8
                | PixelFormat::Gray10le,
            ) => {}
            Some(f) => {
                return Err(Error::unsupported(format!(
                    "libfffh264: pixel format {f} is not supported (only yuv420p, yuv422p and yuv444p, these with 10 bits, and gray coded as 4:2:0); add -pix_fmt yuv420p"
                )))
            }
        }
        let mut merged = cfg.options.clone();
        merge_x264_strings(&cfg.options, &mut merged)?;
        for name in NO_EFFECT {
            if merged.get(name).is_some_and(|v| !matches!(v.trim(), "" | "0" | "-1" | "none" | "auto")) {
                warn_once(format!("[libfffh264] Option '{name}' has no effect with this encoder."));
            }
        }
        let o = &merged;

        let fps = {
            let fr = cfg.params.frame_rate;
            let tb = cfg.time_base;
            if fr.num > 0 && fr.den > 0 {
                fr.reduced()
            } else if tb.num > 0 && tb.den > 0 && (1.0..=240.0).contains(&(tb.den as f64 / tb.num as f64)) {
                Rational::new(tb.den, tb.num).reduced()
            } else {
                Rational::new(25, 1)
            }
        };
        let time_base = if cfg.time_base.num > 0 && cfg.time_base.den > 0 {
            cfg.time_base
        } else {
            Rational::new(fps.den, fps.num)
        };

        // As with libx264.
        let preset = opt(o, &["preset"]).unwrap_or("medium").to_ascii_lowercase();
        let pi = PRESETS
            .iter()
            .position(|p| *p == preset)
            .ok_or_else(|| Error::arg(format!("libfffh264: unknown preset '{preset}' ({})", PRESETS.join(", "))))?;
        let tune = opt(o, &["tune"]).unwrap_or("").to_ascii_lowercase();
        let mut zerolatency = false;
        let mut psy = true;
        let mut tune_aq = None;
        let mut tune_ssim = false;
        for t in tune.split([',', '+']).filter(|t| !t.is_empty()) {
            match t {
                "zerolatency" => zerolatency = true,
                "psnr" => {
                    psy = false;
                    tune_aq = Some(0.0);
                }
                // More adaptive quantisation pays in this measure.
                "ssim" => (psy, tune_ssim, tune_aq) = (false, true, Some(1.3)),
                "film" | "animation" | "grain" | "stillimage" | "fastdecode" => {}
                other => {
                    return Err(Error::arg(format!(
                        "libfffh264: unknown tune '{other}' (zerolatency, psnr, ssim, film, animation, grain, stillimage, fastdecode)"
                    )))
                }
            }
        }

        // ---- preset defaults
        let thorough = !psy || pi >= 8;
        let mut p = Params {
            width,
            height,
            mb_w: width.div_ceil(16),
            mb_h: height.div_ceil(16),
            fps,
            time_base,
            sar: cfg.params.sar,
            profile: if mb_cw == 16 {
                Profile::High444
            } else if mb_ch == 16 {
                Profile::High422
            } else if depth > 8 {
                Profile::High10
            } else {
                Profile::High
            },
            depth,
            lossless: false,
            mb_cw,
            mb_ch,
            level_idc: 0,
            // ultrafast is a Constrained Baseline stream, as libx264's is.
            cabac: pi > 0,
            t8x8: pi > 0,
            refs: [1, 1, 1, 2, 2, if thorough { 4 } else { 3 }, 4, 6, 12, 15][pi],
            bframes: [0, 3, 3, 3, 3, 3, 3, 3, 4, 4][pi],
            // `veryfast` can do without: comparing structures costs 5 % and saves 0.1 % of the bits.
            b_adapt: pi >= 3,
            b_pyramid: true,
            weightb: true,
            weightp: pi > 0,
            keyint: 250,
            refresh: 0,
            min_keyint: 25,
            scenecut: if pi == 0 { 0 } else { 40 },
            rc: RateControl::Crf(23.0),
            vbv_maxrate: 0,
            pass: 0,
            stats: None,
            vbv_bufsize: 0,
            vbv_init: 0.9,
            hrd: Hrd::None,
            filler: false,
            qmin: -qp_bd,
            qmax: 51,
            ip_factor: 1.4,
            // (measured: with the slower presets it costs camera clips more than it gains)
            pb_factor: if pi < 5 { 1.35 } else { 1.3 },
            qcomp: 0.6,
            aq_strength: if pi == 0 { 0.0 } else { 1.0 },
            chroma_qp_offset: if psy && pi >= 4 { -2 } else { 0 },
            me: match pi {
                0..=2 => MeMethod::Dia,
                3..=6 => MeMethod::Hex,
                _ => MeMethod::Umh,
            },
            me_range: [8, 16, 16, 12, 16, 12, 12, 16, 24, 24][pi],
            subme: [1, 1, 2, 4, 6, 7, 8, 9, 9, 9][pi],
            part_quick: pi < 6,
            hpel_sad: pi < 9,
            list_slack: if pi == 1 {
                64
            } else if pi == 2 {
                70
            } else if pi < 5 {
                77
            } else if pi == 5 {
                96
            } else {
                1 << 20
            },
            ref_slack: if pi == 6 { 80 } else { 1 << 20 },
            rect_slack: [0, 0, 66, 66, 66, 66, 72, 80, 80, 80][pi],
            me_wide: [255, 255, 12, 14, 5, 5, 8, 5, 5, 5][pi],
            p8x8: pi > 0,
            i4x4: true,
            i8x8: true,
            b8x8: pi >= 2,
            trellis: [0, 0, 0, 0, 1, 1, 1, 2, 2, 2][pi],
            trellis_noise: pi == 2 || pi == 3,
            part_min: match pi {
                0 => [400, 24],
                1 => [600, 24],
                2 => [230, 230],
                5 => [100, 100],
                _ => [0, 24],
            },
            rd_near: [8, 8, 8, 8, 8, 24, 16, if thorough { 8 } else { 16 }, 4, 4][pi],
            // Where the picture is hard to predict every candidate costs a lot, and libx264 gives up
            // earlier, too.
            rd_hot: if !thorough && (pi == 5 || pi == 6) { 250 } else { u32::MAX },
            t8_near: if pi == 5 || !thorough && pi == 6 { 32 } else { 8 },
            me_wide_every: if pi >= 3 { 16 } else { 1 },
            sad_near: [0, 0, 0, 8, 8, 4, 8, 4, 4, 4][pi],
            list_near: if pi >= 3 { 8 } else { 0 },
            i8_min: if pi == 1 || pi == 2 { 200 } else { 0 },
            quick_intra: pi == 0,
            i4_inter: pi > 0,
            intra_look: if pi < 2 { 192 } else { 0 },
            i4_min: if pi > 0 { Some(600) } else { None },
            skip_near: if pi < 6 { 72 } else { u32::MAX },
            skip_sad: [4, 5, 1, 1, 1, 1, 1, 1, 1, 1][pi],
            // Without psychovisual tuning small residuals count for what they are.
            skip_bias: if !psy && pi >= 3 { 26 } else { 16 },
            skip_bits: match pi {
                0 | 1 => 0,
                2 => 80,
                _ => 40,
            },
            calm_qp: match pi {
                0 | 1 => None,
                2 => Some([2.0, 0.0]),
                3 => Some([2.0, 1.8]),
                4 => Some([1.5, 1.0]),
                _ => Some([1.2, 0.0]),
            },
            soft_bits: match pi {
                0..=2 => 80,
                3 => 25,
                _ => 10,
            },
            soft_range: if pi >= 4 { 32 } else { 0 },
            skip_gain: 32,
            skip_limit: if pi < 2 { 8 } else { u32::MAX },
            skip_score: [6, 6, 3, 3, 3, 1, 1, 1, 1, 1][pi],
            deblock: true,
            deblock_alpha: 0,
            deblock_beta: 0,
            fast_pskip: true,
            rd: pi >= 2,
            rd_level: [0, 0, 1, 1, 1, 2, 3, 3, 3, 3][pi],
            // What costs more time than it is worth is left to the slowest presets, and to the tunings
            // that ask for nothing but quality.
            modes_rd: if thorough && pi > 5 { 2 } else { (pi >= 5) as u8 },
            intra_near: match pi {
                0..=2 => 5,
                5 | 7 if !thorough => 4,
                _ => 2,
            },
            second_look: if (pi == 5 || pi == 6) && !thorough { 0 } else { 64 },
            qpel_side: pi == 5 || !thorough && pi > 5,
            chroma_me: pi >= 5,
            adapt: pi >= 4,
            flow: false,
            threads: 0,
            // `veryfast` looks further ahead than libx264's, which costs next to nothing, and has
            // a gentler tree in return so that still pictures do not gain too much.
            lookahead: [5, 10, 20, 20, 30, 40, 50, 60, 60, 60][pi],
            sparse_look: pi < 2,
            mbtree: pi > 1,
            tree_strength: if pi == 2 { 0.875 } else { 1.0 },
            crf_offset: [5.8, 5.8, 5.8, 4.85, 4.9, 5.05, 5.2, 5.3, 5.6, 5.6][pi],
            psy,
            annexb: !cfg.global_header,
            aud: false,
            zerolatency,
            colour_primaries: 2,
            transfer: 2,
            matrix: 2,
            full_range: false,
            verify: false,
            dump_recon: None,
            guided: 0,
            sps_id: 0,
            pps_id: 0,
            first_idr_pic_id: 0,
            signal_reorder: 0,
            signal_dpb: 0,
            b_headers: 0,
            vui_signal: None,
            vui_chroma_loc: None,
        };
        if let Some(a) = tune_aq {
            p.aq_strength = if pi == 0 { 0.0 } else { a };
        }

        // ---- explicit options
        if let Some(v) = num::<usize>(o, &["refs", "ref"])? {
            p.refs = v.clamp(1, 16);
        }
        if let Some(v) = num::<usize>(o, &["bf", "bframes"])? {
            p.bframes = v.min(16);
        }
        if let Some(v) = num::<i32>(o, &["b_strategy", "b-adapt", "b_adapt"])? {
            p.b_adapt = v != 0;
        }
        if let Some(v) = opt(o, &["b-pyramid", "b_pyramid"]) {
            p.b_pyramid = !matches!(v, "none" | "0" | "false");
        }
        if let Some(v) = flag(o, &["chroma-me"])? {
            p.chroma_me = v;
        }
        if let Some(v) = flag(o, &["weightb"])? {
            p.weightb = v;
        }
        // libx264's 1 and 2 differ in how references are weighted; here there is one way.
        if let Some(v) = num::<i32>(o, &["weightp", "wpredp"])? {
            p.weightp = v > 0;
        }
        if let Some(v) = num::<usize>(o, &["g", "keyint"])? {
            p.keyint = v.max(1);
        }
        p.min_keyint =
            num::<usize>(o, &["keyint_min", "min-keyint"])?.unwrap_or((p.keyint / 10).max(1)).clamp(1, p.keyint);
        if let Some(v) = num::<i32>(o, &["sc_threshold", "scenecut"])? {
            p.scenecut = v.clamp(0, 100);
        }
        if flag(o, &["intra-refresh", "intra_refresh"])?.unwrap_or(false) && p.keyint > 1 {
            // The only key pictures are the first one and forced ones.
            p.refresh = p.keyint;
            p.keyint = 1 << 40;
            p.scenecut = 0;
            if p.bframes > 0 && opt(o, &["bf", "bframes"]).is_some() {
                warn_once(String::from("[libfffh264] -intra-refresh works without B pictures: -bf is ignored."));
            }
            p.bframes = 0;
        }
        if let Some(v) = num::<i32>(o, &["qmin"])? {
            p.qmin = (v - qp_bd).clamp(-qp_bd, 51);
        }
        if let Some(v) = num::<i32>(o, &["qmax"])? {
            p.qmax = (v - qp_bd).clamp(p.qmin, 51);
        }
        if let Some(v) = num::<f32>(o, &["i_qfactor", "ipratio"])? {
            // ffmpeg's i_qfactor is the inverse of x264's ipratio
            p.ip_factor = if o.contains("ipratio") { v } else { 1.0 / v.max(0.01) }.clamp(1.0, 10.0);
        }
        if let Some(v) = num::<f32>(o, &["b_qfactor", "pbratio"])? {
            p.pb_factor = v.clamp(1.0, 10.0);
        }
        if let Some(v) = num::<f32>(o, &["qcomp"])? {
            p.qcomp = v.clamp(0.0, 1.0);
        }
        if let Some(v) = num::<i32>(o, &["aq-mode", "aq_mode"])? {
            // Where the preset has it off, a mode switches it on.
            p.aq_strength = if v == 0 {
                0.0
            } else if p.aq_strength == 0.0 {
                1.0
            } else {
                p.aq_strength
            };
        }
        if let Some(v) = num::<f32>(o, &["aq-strength", "aq_strength"])? {
            p.aq_strength = v.clamp(0.0, 3.0);
        }
        if let Some(v) = num::<i32>(o, &["chromaoffset", "chroma-qp-offset"])? {
            p.chroma_qp_offset = v.clamp(-12, 12);
        }
        if let Some(v) = opt(o, &["me_method", "motion-est", "me"]) {
            p.me = match v.to_ascii_lowercase().as_str() {
                "dia" | "epzs" => MeMethod::Dia,
                "hex" => MeMethod::Hex,
                "umh" | "esa" | "tesa" | "full" => MeMethod::Umh,
                other => {
                    return Err(Error::arg(format!(
                        "libfffh264: unknown motion estimation method '{other}' (dia, hex, umh)"
                    )))
                }
            };
        }
        if let Some(v) = num::<i32>(o, &["me_range", "merange"])? {
            p.me_range = v.clamp(4, 64);
        }
        if let Some(v) = num::<u8>(o, &["subq", "subme"])? {
            p.subme = v.min(9);
        }
        if let Some(v) = num::<u8>(o, &["trellis"])? {
            p.trellis = v.min(2);
            p.trellis_noise = false;
        }
        if let Some(v) = flag(o, &["8x8dct"])? {
            p.t8x8 = v;
        }
        if let Some(v) = flag(o, &["mbtree"])? {
            p.mbtree = v;
        }
        if let Some(v) = flag(o, &["rd", "rdo"])? {
            p.rd = v;
        }
        if let Some(v) = flag(o, &["fast-pskip", "fast_pskip"])? {
            p.fast_pskip = v;
        }
        if let Some(v) = flag(o, &["psy"])? {
            p.psy = v;
        }
        if let Some(v) = num::<usize>(o, &["rc-lookahead", "rc_lookahead"])? {
            p.lookahead = v.min(250);
        }
        if let Some(v) = opt(o, &["partitions"]) {
            let v = v.to_ascii_lowercase();
            let all = v == "all";
            p.p8x8 = all || v.contains("p8x8");
            p.b8x8 = all || v.contains("b8x8");
            p.i4x4 = all || v.contains("i4x4");
            p.i4_inter |= p.i4x4;
            p.i8x8 = all || v.contains("i8x8");
        }
        if let Some(v) = opt(o, &["deblock"]) {
            let mut it = v.split([':', ',']);
            let a = it.next().and_then(|s| s.trim().parse::<i32>().ok());
            let b = it.next().and_then(|s| s.trim().parse::<i32>().ok());
            match (a, b) {
                (Some(a), b) => {
                    p.deblock_alpha = a.clamp(-6, 6);
                    p.deblock_beta = b.unwrap_or(a).clamp(-6, 6);
                }
                _ => return Err(Error::arg(format!("libfffh264: invalid deblock setting '{v}' (alpha:beta)"))),
            }
        }
        if let Some(v) = flag(o, &["no-deblock", "nodeblock"])? {
            p.deblock = !v;
        }
        if let Some(v) = flag(o, &["aud"])? {
            p.aud = v;
        }
        p.verify = flag(o, &["verify"])?.unwrap_or(false);
        p.dump_recon = opt(o, &["dump_recon"]).map(str::to_string);
        p.guided = match opt(o, &["guided"]) {
            None | Some("off") => 0,
            Some("auto") => GUIDE_AUTO,
            // A sum of flags, for experiments.
            Some(v) => v
                .parse()
                .map_err(|_| Error::arg(format!("libfffh264: invalid value '{v}' for option 'guided' (auto, off)")))?,
        };
        p.sps_id = num::<u32>(o, &["sps-id"])?.unwrap_or(0);
        p.pps_id = num::<u32>(o, &["pps-id"])?.unwrap_or(0);
        if p.sps_id > 31 || p.pps_id > 255 {
            return Err(Error::arg("libfffh264: sps-id is at most 31, pps-id at most 255"));
        }
        p.first_idr_pic_id = num::<u32>(o, &["idr-pic-id"])?.unwrap_or(0) & 0xffff;
        p.signal_reorder = num::<u32>(o, &["reorder-frames"])?.unwrap_or(0).min(16);
        p.signal_dpb = num::<u32>(o, &["dpb-frames"])?.unwrap_or(0).min(16);
        p.b_headers = num::<u32>(o, &["b-headers"])?.unwrap_or(0).min(2);
        let numbers = |v: &str| -> Result<Vec<u32>> {
            v.split(':')
                .map(|n| n.parse().map_err(|_| Error::arg(format!("libfffh264: '{v}' is not a list of numbers"))))
                .collect()
        };
        if let Some(v) = opt(o, &["vui-signal"]) {
            p.vui_signal = Some(match numbers(v)?[..] {
                [f, r] => Some((f as u8 & 7, r != 0, None)),
                [f, r, a, b, c] => Some((f as u8 & 7, r != 0, Some([a as u8, b as u8, c as u8]))),
                _ => None,
            });
        }
        if let Some(v) = opt(o, &["vui-chroma-loc"]) {
            if let [a, b] = numbers(v)?[..] {
                p.vui_chroma_loc = Some([a.min(5), b.min(5)]);
            }
        }
        if p.signal_dpb > 0 && opt(o, &["refs", "ref"]).is_none() {
            // No picture more than the buffer of the stream around these pictures holds.
            p.refs = p.refs.min(p.signal_dpb as usize);
        }

        // ---- entropy coder and profile
        let coder = match opt(o, &["coder"]).map(|s| s.to_ascii_lowercase()).as_deref() {
            Some("cabac") | Some("ac") | Some("1") => Some(true),
            Some("cavlc") | Some("vlc") | Some("0") => Some(false),
            Some(other) => return Err(Error::arg(format!("libfffh264: unknown coder '{other}' (cabac, cavlc)"))),
            None => None,
        };
        if let Some(c) = coder {
            p.cabac = c;
        }
        if let Some(v) = opt(o, &["profile"]) {
            let v = v.to_ascii_lowercase();
            if mb_cw == 16 && !matches!(&v[..], "high444" | "high444p" | "244") {
                return Err(Error::arg(format!(
                    "libfffh264: profile '{v}' has no 4:4:4 video; use -profile:v high444 or -pix_fmt yuv420p"
                )));
            }
            if mb_ch == 16 && !matches!(&v[..], "high422" | "122" | "high444" | "high444p" | "244") {
                return Err(Error::arg(format!(
                    "libfffh264: profile '{v}' has no 4:2:2 video; use -profile:v high422 or -pix_fmt yuv420p"
                )));
            }
            if depth > 8
                && matches!(
                    &v[..],
                    "baseline"
                        | "constrained_baseline"
                        | "constrained-baseline"
                        | "main"
                        | "high"
                        | "66"
                        | "77"
                        | "100"
                )
            {
                return Err(Error::arg(format!(
                    "libfffh264: profile '{v}' has no {depth}-bit video; use -profile:v high10 or -pix_fmt yuv420p"
                )));
            }
            p.profile = match v.as_str() {
                "baseline" | "constrained_baseline" | "constrained-baseline" | "66" => Profile::Baseline,
                "main" | "77" => Profile::Main,
                "high" | "100" => Profile::High,
                // (the stream says what it needs: 8 bits stay High)
                "high444" | "high444p" | "244" if mb_cw == 16 => Profile::High444,
                "high422" | "122" | "high444" | "high444p" | "244" if mb_ch == 16 => Profile::High422,
                "high10" | "110" | "high422" | "122" | "high444" | "high444p" | "244" if depth > 8 => Profile::High10,
                "high10" | "110" | "high422" | "122" | "high444" | "high444p" | "244" => Profile::High,
                other => {
                    return Err(Error::unsupported(format!(
                    "libfffh264: profile '{other}' is not supported (baseline, main, high, high10, high422, high444)"
                )))
                }
            };
        }
        match p.profile {
            Profile::Baseline => {
                if coder == Some(true) {
                    return Err(Error::arg("libfffh264: CABAC is not available in the baseline profile"));
                }
                p.cabac = false;
                p.bframes = 0;
                p.t8x8 = false;
            }
            Profile::Main => p.t8x8 = false,
            Profile::High | Profile::High10 | Profile::High422 | Profile::High444 => {}
        }
        if !p.t8x8 {
            p.i8x8 = false;
        }
        if zerolatency {
            p.bframes = 0;
            p.lookahead = 0;
            p.mbtree = false;
        }
        if p.keyint == 1 {
            p.bframes = 0;
        }
        p.b_pyramid &= p.bframes >= 2;
        // The decoded picture buffer holds 16 pictures, one of them the referenced B.
        p.refs = p.refs.min(16 - p.b_pyramid as usize);
        p.weightb &= p.bframes > 0;
        p.weightp &= p.profile != Profile::Baseline && p.keyint > 1;
        if !p.mbtree {
            // Measured with superfast and ultrafast, and with zerolatency (no B pictures).
            p.crf_offset = match (p.aq_strength > 0.0, p.bframes > 0) {
                (true, true) => 0.1,
                (true, false) if pi < 2 => 1.2,
                (true, false) => 2.5,
                (false, true) => 2.8,
                (false, false) => 3.85,
            };
        }
        // libx264's CRF gives more with these tunings (measured, `veryfast` to `slow`).
        if tune_ssim {
            p.crf_offset -= 1.55;
        } else if !psy && p.mbtree {
            p.crf_offset -= 0.45;
        }
        if mb_cw == 16 {
            // With as many chroma samples as luma samples their errors show less, and the default is
            // meant for 4:2:0 (measured; libx264 does the same).
            p.chroma_qp_offset = (p.chroma_qp_offset + 5).min(12);
        }
        // Signal the lowest profile that has the tools in use, like libx264.
        if !p.t8x8 && depth == 8 && mb_ch == 8 {
            p.profile = if p.cabac || p.bframes > 0 { Profile::Main } else { Profile::Baseline };
        }

        // ---- rate control
        let crf = num::<f32>(o, &["crf"])?;
        let qp = num::<i32>(o, &["qp"])?;
        p.rc = if let Some(q) = qp {
            // As libx264 counts it: from 0 for every depth.
            let most = 51 + qp_bd;
            if !(0..=most).contains(&q) {
                return Err(Error::arg(format!("libfffh264: qp must be within 0..{most} (got {q})")));
            }
            RateControl::Cqp(q - qp_bd)
        } else if let Some(c) = crf {
            if !(-qp_bd as f32..=51.0).contains(&c) {
                return Err(Error::arg(format!("libfffh264: crf must be within {}..51 (got {c})", -qp_bd)));
            }
            RateControl::Crf(c)
        } else if let Some(b) = bitrate(o, &["bitrate"])?.filter(|&b| b > 0) {
            RateControl::Abr(b)
        } else if cfg.params.bit_rate > 0 {
            RateControl::Abr(cfg.params.bit_rate)
        } else {
            RateControl::Crf(23.0)
        };
        // As with libx264, whose CRF 0 is this with 8 bits only.
        let finest = match p.rc {
            RateControl::Cqp(q) => q == -qp_bd,
            RateControl::Crf(c) => c < 1.0 - qp_bd as f32,
            RateControl::Abr(_) => false,
        };
        if finest {
            if let Some(v) =
                opt(o, &["profile"]).filter(|v| !matches!(&v.to_ascii_lowercase()[..], "high444" | "high444p" | "244"))
            {
                return Err(Error::arg(format!(
                    "libfffh264: profile '{v}' has no lossless coding, which -qp 0 and -crf 0 ask for; use -profile:v high444 or a higher -crf"
                )));
            }
            p.lossless = true;
            p.profile = Profile::High444;
            p.rc = RateControl::Cqp(-qp_bd);
            (p.qmin, p.qmax) = (-qp_bd, -qp_bd);
            p.chroma_qp_offset = 0;
            p.aq_strength = 0.0;
            p.trellis = 0;
            p.mbtree = false;
            p.deblock = false;
            p.fast_pskip = true;
            // More comparisons save 1 % here and take half as long again (measured).
            p.rd_level = p.rd_level.min(1);
            p.modes_rd = 0;
        }
        p.vbv_maxrate = bitrate(o, &["maxrate", "vbv-maxrate"])?.unwrap_or(0);
        p.vbv_bufsize = bitrate(o, &["bufsize", "vbv-bufsize"])?.unwrap_or(0);
        if (p.vbv_maxrate > 0) != (p.vbv_bufsize > 0) {
            let (given, missing) = if p.vbv_maxrate > 0 { ("maxrate", "bufsize") } else { ("bufsize", "maxrate") };
            warn_once(format!("[libfffh264] -{given} without -{missing} is ignored: the rate limit needs both."));
            (p.vbv_maxrate, p.vbv_bufsize) = (0, 0);
        }
        if p.vbv_maxrate > 0 {
            // A buffer that does not hold one picture's share cannot be honoured.
            p.vbv_bufsize = p.vbv_bufsize.max((p.vbv_maxrate as f64 / fps.as_f64().max(1.0)).ceil() as u64);
            match &mut p.rc {
                RateControl::Abr(b) => *b = (*b).min(p.vbv_maxrate),
                RateControl::Cqp(_) => {
                    warn_once(String::from("[libfffh264] -maxrate / -bufsize are ignored with a constant -qp."));
                }
                RateControl::Crf(_) => {}
            }
        }
        let vbv = p.vbv_maxrate > 0 && !matches!(p.rc, RateControl::Cqp(_));
        if let Some(v) = num::<f64>(o, &["vbv-init", "vbv_init"])? {
            // Above 1 it is an amount in kbit.
            let share = if v > 1.0 { v * 1000.0 / p.vbv_bufsize.max(1) as f64 } else { v };
            p.vbv_init = share.clamp(0.0, 1.0);
        }
        p.hrd = match opt(o, &["nal-hrd", "nal_hrd"]).map(|s| s.to_ascii_lowercase()).as_deref() {
            None | Some("none" | "0" | "-1" | "false") => Hrd::None,
            Some("vbr" | "1") => Hrd::Vbr,
            Some("cbr" | "2") => Hrd::Cbr,
            Some(other) => return Err(Error::arg(format!("libfffh264: unknown nal-hrd '{other}' (none, vbr, cbr)"))),
        };
        p.filler = flag(o, &["filler"])?.unwrap_or(false) || p.hrd == Hrd::Cbr;
        let constant = matches!(p.rc, RateControl::Abr(b) if b == p.vbv_maxrate);
        if (p.hrd != Hrd::None || p.filler) && !vbv {
            warn_once(String::from("[libfffh264] nal-hrd and filler need -maxrate and -bufsize: ignored."));
            (p.hrd, p.filler) = (Hrd::None, false);
        } else if p.filler && !constant {
            warn_once(String::from("[libfffh264] A constant bitrate needs -b:v equal to -maxrate: no filler data."));
            p.filler = false;
            p.hrd = if p.hrd == Hrd::Cbr { Hrd::Vbr } else { p.hrd };
        }
        if p.hrd != Hrd::None {
            // As the stream can express them.
            p.vbv_maxrate = (p.vbv_maxrate & !63).max(64);
            p.vbv_bufsize = (p.vbv_bufsize & !15)
                .max(((p.vbv_maxrate as f64 / fps.as_f64().max(1.0)).ceil() as u64).next_multiple_of(16));
            if constant {
                p.rc = RateControl::Abr(p.vbv_maxrate);
            }
        }
        if let Some(v) = num::<u8>(o, &["pass"])? {
            if !(1..=3).contains(&v) {
                return Err(Error::arg(format!("libfffh264: pass must be 1, 2 or 3 (got {v})")));
            }
            if v & 2 != 0 && !matches!(p.rc, RateControl::Abr(_)) {
                return Err(Error::arg("libfffh264: the second pass needs a bitrate (-b:v)"));
            }
            p.pass = v;
            p.stats = Some(opt(o, &["stats"]).unwrap_or("ffmpeg2pass-0.log").to_string());
            if v == 1 && flag(o, &["fastfirstpass", "fast-firstpass"])?.unwrap_or(true) {
                // The first pass is there for the relative sizes of the pictures.
                p.refs = 1;
                p.subme = p.subme.min(2);
                p.trellis = 0;
                p.rd_level = p.rd_level.min(1);
                p.modes_rd = 0;
                p.me = if p.me == MeMethod::Umh { MeMethod::Hex } else { p.me };
                p.me_wide = p.me_wide.max(12);
                p.skip_score = p.skip_score.max(3);
            }
        }

        // ---- colour
        // The picture's own description, unless the caller states one.
        let mut c = cfg.params.color;
        let h273 = |v: &str, what: &str| -> Result<u8> {
            Ok(match v.to_ascii_lowercase().as_str() {
                "bt709" => 1,
                "unknown" | "unspecified" => 2,
                "bt470m" | "gamma22" => 4,
                "bt470bg" | "gamma28" => 5,
                "smpte170m" => 6,
                "smpte240m" => 7,
                "linear" if what == "color_trc" => 8,
                "film" if what == "color_primaries" => 8,
                "bt2020" if what == "color_primaries" => 9,
                "iec61966-2-1" | "srgb" => 13,
                "bt2020-10" => 14,
                "bt2020-12" => 15,
                "smpte2084" => 16,
                "arib-std-b67" => 18,
                "smpte432" => 12,
                other => {
                    other.parse::<u8>().map_err(|_| Error::arg(format!("libfffh264: unknown {what} '{other}'")))?
                }
            })
        };
        if let Some(v) = opt(o, &["color_primaries"]) {
            c.primaries = h273(v, "color_primaries")?;
        }
        if let Some(v) = opt(o, &["color_trc"]) {
            c.transfer = h273(v, "color_trc")?;
        }
        if let Some(v) = opt(o, &["colorspace"]) {
            c.matrix =
                ColorMatrix::parse(v).ok_or_else(|| Error::arg(format!("libfffh264: unknown colorspace '{v}'")))?;
        }
        if let Some(v) = opt(o, &["color_range"]) {
            c.range =
                ColorRange::parse(v).ok_or_else(|| Error::arg(format!("libfffh264: unknown color_range '{v}'")))?;
        }
        p.colour_primaries = if c.primaries == 0 { 2 } else { c.primaries };
        p.transfer = if c.transfer == 0 { 2 } else { c.transfer };
        p.matrix = match c.matrix {
            ColorMatrix::Bt709 => 1,
            ColorMatrix::Bt601 => 5,
            ColorMatrix::Smpte170m => 6,
            ColorMatrix::Bt2020 => 9,
            ColorMatrix::Unspecified => 2,
        };
        // Gray is full range unless it says otherwise.
        p.full_range = c.range == ColorRange::Full
            || (matches!(cfg.params.pix_fmt, Some(PixelFormat::Gray8 | PixelFormat::Gray10le))
                && c.range == ColorRange::Unspecified);

        // ---- threads
        let threads = num::<usize>(o, &["threads"])?.unwrap_or(cfg.threads);
        p.threads = if threads == 0 { std::thread::available_parallelism().map_or(1, |n| n.get()) } else { threads }
            .clamp(1, 64);

        // ---- level
        let explicit_level = match opt(o, &["level"]) {
            None | Some("auto") | Some("0") | Some("-99") => None,
            Some(v) => {
                let idc = match v.parse::<f32>() {
                    Ok(f) if f < 7.0 => (f * 10.0).round() as u8,
                    Ok(f) => f as u8,
                    Err(_) => return Err(Error::arg(format!("libfffh264: unknown level '{v}'"))),
                };
                let l = LEVELS.iter().find(|l| l.0 == idc);
                Some(l.ok_or_else(|| Error::arg(format!("libfffh264: unknown level '{v}'")))?)
            }
        };
        if let Some(l) = explicit_level {
            // The preset's reference pictures give way to what the level's buffer holds.
            if opt(o, &["refs", "ref"]).is_none() {
                p.refs = p.refs.min((l.3 as usize / (p.mb_w * p.mb_h)).max(1));
            }
        }
        let fs = (p.mb_w * p.mb_h) as u32;
        let mbps = (fs as f64 * fps.as_f64()).ceil() as u32;
        let dpb = fs * crate::headers::dpb_frames(&p);
        // The limits are for the NAL units of a stream; High has a quarter more, High 10 three times as much,
        // High 4:2:2 and 4:4:4 four times.
        let kilo = match p.profile {
            Profile::High422 | Profile::High444 => 4800,
            Profile::High10 => 3600,
            Profile::High => 1500,
            _ => 1200,
        };
        let (rate, size) = if vbv { (p.vbv_maxrate, p.vbv_bufsize) } else { (0, 0) };
        let fits = |l: &(u8, u32, u32, u32, u32, i32, u32)| rate <= l.4 as u64 * kilo && size <= l.6 as u64 * kilo;
        let auto = LEVELS.iter().find(|l| mbps <= l.1 && fs <= l.2 && dpb <= l.3 && fits(l)).map_or(62, |l| l.0);
        p.level_idc = match explicit_level {
            None => auto,
            Some(l) => {
                if mbps > l.1 || fs > l.2 || dpb > l.3 {
                    warn_once(format!(
                        "[libfffh264] {width}x{height} at {:.2} pictures/s with {} reference pictures needs level {:.1}, not {:.1}.",
                        fps.as_f64(),
                        crate::headers::dpb_frames(&p),
                        auto as f32 / 10.0,
                        l.0 as f32 / 10.0
                    ));
                } else if !fits(l) {
                    warn_once(format!(
                        "[libfffh264] -maxrate {rate} with -bufsize {size} needs level {:.1}, not {:.1}.",
                        auto as f32 / 10.0,
                        l.0 as f32 / 10.0
                    ));
                }
                l.0
            }
        };
        // (Where the size of a picture decides about the next one it has to be known.)
        p.flow = !p.zerolatency && p.vbv_maxrate == 0 && !matches!(p.rc, RateControl::Abr(_));
        if p.flow && !p.mbtree && p.sparse_look {
            // The short look-ahead makes more of what the pictures cost (measured).
            p.crf_offset -= if pi == 0 { 0.5 } else { 0.25 };
        }
        Ok(p)
    }

    /// Width and height of the chroma planes.
    pub fn chroma_size(&self) -> (usize, usize) {
        (self.width * self.mb_cw / 16, self.height * self.mb_ch / 16)
    }

    /// Columns and rows of a macroblock's chroma blocks.
    pub fn mb_c(&self) -> [usize; 2] {
        [self.mb_cw, self.mb_ch]
    }

    /// Is the video 4:4:4, with chroma planes that are coded as luma is?
    #[inline(always)]
    pub fn full(&self) -> bool {
        self.mb_cw == 16
    }

    /// Vertical motion vector limit of the level, in whole samples.
    pub fn mv_range_v(&self) -> i32 {
        LEVELS.iter().find(|l| l.0 == self.level_idc).map_or(512, |l| l.5) - 4
    }

    /// How many macroblock rows below its own a macroblock may look at in its references where
    /// the motion of the picture does not ask for more (all: `mb_h`). Several pictures in a row can be
    /// coded at the same time then, each some rows behind its references. Vectors are
    /// limited to this however many threads there are.
    pub fn reach(&self, b: bool) -> usize {
        if self.flow {
            (self.mb_h / 11).clamp(3, 12) << b as u8
        } else {
            self.mb_h
        }
    }
}
