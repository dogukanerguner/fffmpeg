//! `-bsf`: filters for the packets of an output stream, between the encoder (or the
//! demuxer, with `-c copy`) and the muxer. Behaviour as documented in ffmpeg-bitstream-filters
//! and observed on its output.
use crate::log_warn;
use fffmpeg_core::expr::{Expr, ExprState};
use fffmpeg_core::{h26x, CodecId, Error, Packet, Rational, Result, Stream};

/// Filters whose work the muxers do by themselves where it is needed, or that have nothing
/// to do on the packets of this program.
const AUTOMATIC: &[&str] = &["aac_adtstoasc", "av1_frame_merge", "extract_extradata", "null", "vp9_superframe"];
/// Filters that only print.
const PRINTING: &[&str] = &["showinfo", "trace_headers"];
/// What this module does, and [`AUTOMATIC`].
pub const SUPPORTED: &[&str] = &[
    "aac_adtstoasc",
    "av1_frame_merge",
    "chomp",
    "dump_extra",
    "extract_extradata",
    "filter_units",
    "h264_mp4toannexb",
    "hevc_mp4toannexb",
    "noise",
    "null",
    "remove_extra",
    "setts",
    "vp9_superframe",
];
/// The others that ffmpeg has.
const KNOWN: &[&str] = &[
    "ahx_to_mp2",
    "apv_metadata",
    "av1_frame_split",
    "av1_metadata",
    "dca_core",
    "dovi_rpu",
    "dts2pts",
    "dv_error_marker",
    "eac3_core",
    "eia608_to_smpte436m",
    "evc_frame_merge",
    "h264_metadata",
    "h264_redundant_pps",
    "hapqa_extract",
    "hevc_metadata",
    "imxdump",
    "lcevc_metadata",
    "media100_to_mjpegb",
    "mjpeg2jpeg",
    "mjpegadump",
    "mov2textsub",
    "mpeg2_metadata",
    "mpeg4_unpack_bframes",
    "opus_metadata",
    "pcm_rechunk",
    "pgs_frame_merge",
    "prores_metadata",
    "smpte436m_to_eia608",
    "text2movsub",
    "truehd_core",
    "vp9_metadata",
    "vp9_raw_reorder",
    "vp9_superframe_split",
    "vvc_metadata",
    "vvc_mp4toannexb",
];

/// Why a chain cannot be used: the lines to print in the context of the stream and in that
/// of the filter, and the error that decides the exit status.
#[derive(Debug)]
pub struct Refusal {
    /// (context, line); no context: that of the stream.
    pub lines: Vec<(Option<String>, String)>,
    pub error: Error,
}

/// What a filter does with one packet: any number of packets come out.
trait Filter: Send {
    /// The stream as it goes into the filter; what comes out of it is left there.
    fn init(&mut self, _st: &mut Stream) -> Result<()> {
        Ok(())
    }
    fn filter(&mut self, p: Packet, out: &mut Vec<Packet>) -> Result<()>;
    fn flush(&mut self, _out: &mut Vec<Packet>) {}
}

/// The filters of one output stream.
pub struct Chain(Vec<Box<dyn Filter>>, Extradata);

/// Does the chain write the parameter sets of the stream anew?
#[derive(Clone, Copy, PartialEq)]
enum Extradata {
    Kept,
    FromMp4,
    Always,
}

fn is_nal_codec(c: CodecId) -> bool {
    matches!(c, CodecId::H264 | CodecId::Hevc)
}

fn has_headers(c: CodecId) -> bool {
    is_nal_codec(c) || matches!(c, CodecId::Mpeg1Video | CodecId::Mpeg2Video | CodecId::Mpeg4)
}

fn not_for(name: &str, codec: CodecId) -> Refusal {
    let line = format!("Bitstream filter '{name}' is not implemented for {} in FFFmpeg.", codec.name());
    Refusal { lines: vec![(None, line)], error: Error::unsupported("") }
}

impl Chain {
    /// Parse `name[=options][,...]` for a stream of `codec`. `checksums`: the output shows
    /// the packets as they are (`framecrc`, `md5` and so on), no muxer converts them.
    pub fn parse(spec: &str, codec: CodecId, checksums: bool) -> std::result::Result<Chain, Refusal> {
        let sequence = |error: Error, what: &str, mut lines: Vec<(Option<String>, String)>| {
            lines.push((None, format!("Error parsing bitstream filter sequence '{spec}': {what}")));
            Refusal { lines, error }
        };
        let mut items = Vec::new();
        for item in fffmpeg_core::options::split_escaped(spec, ',').iter().filter(|_| !spec.is_empty()) {
            let (name, args) = item.split_once('=').map_or((item.as_str(), ""), |(n, a)| (n, a));
            let name = name.trim();
            if name.is_empty() {
                return Err(sequence(Error::arg(""), "Invalid argument", Vec::new()));
            }
            if KNOWN.contains(&name) {
                let e = Error::unsupported(format!("the bitstream filter '{name}'"));
                return Err(Refusal {
                    lines: vec![(None, format!("Bitstream filter '{name}' is not implemented in FFFmpeg."))],
                    error: e,
                });
            }
            if !SUPPORTED.contains(&name) && !PRINTING.contains(&name) {
                let e = Error::not_found("bitstream filter");
                return Err(sequence(e, "Bitstream filter not found", Vec::new()));
            }
            items.push((name.to_string(), args.to_string()));
        }
        // the conversions the muxers do anyway count where nothing else would do them
        let working = |n: &str| !AUTOMATIC.contains(&n) && !PRINTING.contains(&n) && !n.ends_with("_mp4toannexb");
        let mut filters: Vec<Box<dyn Filter>> = Vec::new();
        for (i, (name, args)) in items.iter().enumerate() {
            let context = Some(name.clone());
            let init = |line: String| Refusal {
                lines: vec![(context.clone(), line), (None, format!("Error initializing bitstream filter: {name}"))],
                error: Error::arg(""),
            };
            let codecs: &[CodecId] = match name.as_str() {
                "h264_mp4toannexb" => &[CodecId::H264],
                "hevc_mp4toannexb" => &[CodecId::Hevc],
                "aac_adtstoasc" => &[CodecId::Aac],
                "filter_units" => {
                    &[CodecId::H264, CodecId::Hevc, CodecId::Mpeg2Video, CodecId::Av1, CodecId::Vp8, CodecId::Vp9]
                }
                "extract_extradata" => &[
                    CodecId::H264,
                    CodecId::Hevc,
                    CodecId::Mpeg1Video,
                    CodecId::Mpeg2Video,
                    CodecId::Mpeg4,
                    CodecId::Vc1,
                    CodecId::Av1,
                ],
                "vp9_superframe" => &[CodecId::Vp9],
                "av1_frame_merge" => &[CodecId::Av1],
                _ => &[],
            };
            if !codecs.is_empty() && !codecs.contains(&codec) {
                let list: Vec<&str> = codecs.iter().map(|c| c.name()).collect();
                return Err(init(format!(
                    "Codec '{}' is not supported by the bitstream filter '{name}'. Supported codecs are: {}",
                    codec.name(),
                    list.join(" ")
                )));
            }
            let names: &[&str] = match name.as_str() {
                "noise" => &["amount", "drop", "dropamount"],
                "setts" => &["ts", "pts", "dts", "duration", "time_base", "prescale"],
                "dump_extra" | "remove_extra" => &["freq"],
                "filter_units" => &["pass_types", "remove_types", "discard", "discard_flags"],
                "extract_extradata" => &["remove"],
                _ => &[],
            };
            let opts = match options(args, names) {
                Ok(o) => o,
                Err(bad) => {
                    let line = (context.clone(), format!("Option '{bad}' not found"));
                    return Err(sequence(Error::not_found("option not found"), "Option not found", vec![line]));
                }
            };
            let get = |k: &str| opts.iter().rev().find(|(n, _)| *n == k).map(|(_, v)| v.as_str());
            let bad_value = |k: &str| {
                let v = get(k).unwrap_or("");
                let line = (context.clone(), format!("Unable to parse \"{k}\" option value \"{v}\""));
                sequence(Error::arg(""), "Invalid argument", vec![line])
            };
            let expr = |k: &str, vars: &[&str]| match get(k) {
                None => Ok(None),
                Some(v) => Expr::parse(v, vars).map(Some).map_err(|_| match name.as_str() {
                    "noise" => init(format!("Error in parsing expr for {k}: {v}")),
                    _ => init(format!("Error while parsing {k} expression '{v}'")),
                }),
            };
            match name.as_str() {
                "noise" => {
                    let dropamount = match get("dropamount") {
                        None => 0,
                        Some(v) => v.parse::<u32>().map_err(|_| bad_value("dropamount"))?,
                    };
                    let (amount, drop) = (expr("amount", NOISE_VARS)?, expr("drop", NOISE_VARS)?);
                    let always = amount.is_none() && drop.is_none() && dropamount == 0;
                    filters.push(Box::new(Noise {
                        amount,
                        drop,
                        dropamount,
                        always,
                        state: 0,
                        n: 0,
                        start: (None, None),
                        expr_state: Default::default(),
                    }));
                }
                "setts" => {
                    let time_base = match get("time_base") {
                        None => None,
                        Some(v) => Some(
                            Rational::parse(v)
                                .filter(|r| r.den != 0 && r.num >= 0)
                                .ok_or_else(|| bad_value("time_base"))?,
                        )
                        .filter(|r| r.num != 0),
                    };
                    let prescale = get("prescale").is_some_and(|v| matches!(v, "1" | "true" | "yes" | "on"));
                    filters.push(Box::new(SetTs {
                        ts: expr("ts", SETTS_VARS)?,
                        pts: expr("pts", SETTS_VARS)?,
                        dts: expr("dts", SETTS_VARS)?,
                        duration: expr("duration", SETTS_VARS)?,
                        time_base,
                        prescale,
                        rate: f64::NAN,
                        n: 0,
                        start: None,
                        held: None,
                        before: None,
                        expr_state: Default::default(),
                    }));
                }
                "dump_extra" | "remove_extra" => {
                    let dump = name == "dump_extra";
                    let freq = match get("freq").unwrap_or("keyframe") {
                        "all" | "e" | "1" => Freq::All,
                        "keyframe" | "0" => Freq::Key,
                        "k" if dump => Freq::Key,
                        "k" | "2" if !dump => Freq::Other,
                        _ => return Err(bad_value("freq")),
                    };
                    if dump {
                        filters.push(Box::new(DumpExtra { freq, extradata: Vec::new() }));
                    } else if has_headers(codec) {
                        filters.push(Box::new(RemoveExtra { freq, codec }));
                    } else if matches!(codec, CodecId::Vc1 | CodecId::Av1) {
                        return Err(not_for(name, codec));
                    }
                }
                "chomp" => filters.push(Box::new(Chomp)),
                "filter_units" => {
                    if get("discard").is_some_and(|v| !matches!(v, "none" | "default" | "-16" | "0")) {
                        return Err(Refusal {
                            lines: vec![(None, "filter_units: the option 'discard' is not implemented.".into())],
                            error: Error::unsupported(""),
                        });
                    }
                    let (pass, remove) = (get("pass_types"), get("remove_types"));
                    let (key, list, keep) = match (pass, remove) {
                        (Some(_), Some(_)) => {
                            return Err(init("Exactly one of pass_types or remove_types is required.".into()))
                        }
                        (Some(l), None) => ("pass_types", l, true),
                        (None, Some(l)) => ("remove_types", l, false),
                        (None, None) => continue,
                    };
                    if !is_nal_codec(codec) && codec != CodecId::Mpeg2Video {
                        return Err(not_for(name, codec));
                    }
                    let types = unit_types(list).ok_or_else(|| init(format!("Failed to parse {key}.")))?;
                    filters.push(Box::new(FilterUnits { codec, types, keep, nal_length: None }));
                }
                "h264_mp4toannexb" | "hevc_mp4toannexb" => {
                    if checksums || items[i + 1..].iter().any(|(n, _)| working(n)) {
                        #[cfg(feature = "formats")]
                        filters.push(Box::new(AnnexB { codec, to: None }));
                    }
                }
                "extract_extradata" if get("remove").is_some_and(|v| v != "0") => {
                    return Err(Refusal {
                        lines: vec![(None, "extract_extradata: the option 'remove' is not implemented.".into())],
                        error: Error::unsupported(""),
                    });
                }
                n if PRINTING.contains(&n) => {
                    log_warn!("Bitstream filter '{n}' prints nothing here; the packets pass.");
                }
                _ => {}
            }
        }
        let units = items.iter().any(|(n, a)| n == "filter_units" && !a.is_empty()) && is_nal_codec(codec);
        let annexb = items.iter().any(|(n, _)| n.ends_with("_mp4toannexb")) && !filters.is_empty();
        let extradata = match (units, annexb) {
            (true, _) => Extradata::Always,
            (_, true) => Extradata::FromMp4,
            _ => Extradata::Kept,
        };
        Ok(Chain(filters, extradata))
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Do parameter sets come out written anew (from a stream in MP4 form or not)?
    pub fn rewrites_extradata(&self, mp4_form: bool) -> bool {
        self.1 == Extradata::Always || self.1 == Extradata::FromMp4 && mp4_form
    }

    /// Look at the stream, and turn it into what comes out.
    pub fn init(&mut self, st: &mut Stream) -> Result<()> {
        // headers that were collected from the stream begin with a short start code
        let e = &mut st.params.extradata;
        if is_nal_codec(st.params.codec_id) && e.starts_with(&[0, 0, 0, 1]) {
            e.remove(0);
        }
        self.0.iter_mut().try_for_each(|f| f.init(st))
    }

    /// Send one packet through (`None`: the stream has ended).
    pub fn run(&mut self, p: Option<Packet>) -> Result<Vec<Packet>> {
        let last = p.is_none();
        let mut list: Vec<Packet> = p.into_iter().collect();
        for f in &mut self.0 {
            let mut out = Vec::with_capacity(1);
            for mut p in list {
                for r in std::mem::take(&mut p.rest) {
                    p.data.extend_from_slice(&r);
                }
                f.filter(p, &mut out)?;
            }
            if last {
                f.flush(&mut out);
            }
            list = out;
        }
        Ok(list)
    }
}

/// `a:b:name=value`: values without a name are for the options in order.
fn options<'a>(args: &str, names: &[&'a str]) -> std::result::Result<Vec<(&'a str, String)>, String> {
    let mut out = Vec::new();
    if args.is_empty() {
        return Ok(out);
    }
    for (i, item) in fffmpeg_core::options::split_escaped(args, ':').iter().enumerate() {
        let named = item
            .split_once('=')
            .filter(|(k, _)| !k.is_empty() && k.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_'));
        let (k, v) = match named {
            Some((k, v)) => (*names.iter().find(|n| **n == k).ok_or_else(|| k.to_string())?, v),
            None => (*names.get(i).ok_or_else(|| item.clone())?, item.as_str()),
        };
        out.push((k, fffmpeg_core::options::unescape(v)));
    }
    Ok(out)
}

/// AV_NOPTS_VALUE in an expression.
const NOPTS: f64 = i64::MIN as f64;

fn ts(v: Option<i64>) -> f64 {
    v.map_or(NOPTS, |v| v as f64)
}

// ---------------------------------------------------------------------------------
// noise
// ---------------------------------------------------------------------------------

const NOISE_VARS: &[&str] =
    &["n", "tb", "pts", "dts", "nopts", "startpts", "startdts", "duration", "d", "pos", "size", "key", "state"];

/// Damages bytes, or drops packets. All of it hangs on one counter that every byte moves on.
struct Noise {
    amount: Option<Expr>,
    drop: Option<Expr>,
    dropamount: u32,
    /// No option was given.
    always: bool,
    state: u32,
    n: u64,
    start: (Option<i64>, Option<i64>),
    expr_state: (ExprState, ExprState),
}

impl Filter for Noise {
    fn filter(&mut self, mut p: Packet, out: &mut Vec<Packet>) -> Result<()> {
        if self.n == 0 {
            self.start = (p.pts, p.dts);
        }
        let vars = [
            self.n as f64,
            p.time_base.as_f64(),
            ts(p.pts),
            ts(p.dts),
            NOPTS,
            ts(self.start.0),
            ts(self.start.1),
            p.duration as f64,
            p.duration as f64,
            p.pos.map_or(-1.0, |v| v as f64),
            p.data.len() as f64,
            p.key as u8 as f64,
            self.state as f64,
        ];
        self.n += 1;
        let amount = match &self.amount {
            Some(e) => e.eval_state(&vars, &mut self.expr_state.0) as i64,
            None => -i64::from(self.always),
        };
        let drop = self.drop.as_ref().map(|e| e.eval_state(&vars, &mut self.expr_state.1));
        let hit = |every: u32| every != 0 && self.state % every == 0;
        let gone = match drop {
            Some(d) if d < 0.0 => hit((-d) as u32),
            Some(d) => d != 0.0,
            None => hit(self.dropamount),
        };
        if gone {
            self.state = self.state.wrapping_add(1);
            return Ok(());
        }
        let every = if amount < 0 { self.state % 10_001 + 1 } else { amount as u32 };
        for b in p.data.iter_mut() {
            self.state = self.state.wrapping_add(*b as u32 + 1);
            if every != 0 && self.state % every == 0 {
                *b = self.state as u8;
            }
        }
        out.push(p);
        Ok(())
    }
}

// ---------------------------------------------------------------------------------
// setts
// ---------------------------------------------------------------------------------

const SETTS_VARS: &[&str] = &[
    "N",
    "TS",
    "POS",
    "DTS",
    "PREV_INDTS",
    "PREV_INPTS",
    "PREV_INDURATION",
    "PREV_OUTDTS",
    "PREV_OUTPTS",
    "PREV_OUTDURATION",
    "NEXT_DTS",
    "NEXT_PTS",
    "NEXT_DURATION",
    "PTS",
    "DURATION",
    "STARTDTS",
    "STARTPTS",
    "TB",
    "TB_OUT",
    "SR",
    "NOPTS",
];

#[derive(Clone, Copy)]
struct Times {
    dts: Option<i64>,
    pts: Option<i64>,
    duration: i64,
}

fn times(p: &Packet) -> Times {
    Times { dts: p.dts, pts: p.pts, duration: p.duration }
}

/// New timestamps from expressions.
struct SetTs {
    ts: Option<Expr>,
    pts: Option<Expr>,
    dts: Option<Expr>,
    duration: Option<Expr>,
    time_base: Option<Rational>,
    prescale: bool,
    rate: f64,
    n: u64,
    start: Option<Times>,
    /// A packet waits for the one after it (`NEXT_PTS`).
    held: Option<Packet>,
    /// The packet before: as it came, and as it went on.
    before: Option<(Times, Times)>,
    expr_state: [ExprState; 4],
}

impl SetTs {
    fn set(&mut self, mut p: Packet, next: Option<Times>) -> Packet {
        let tb_out = self.time_base.unwrap_or(p.time_base);
        let (now, start) = (times(&p), *self.start.get_or_insert(times(&p)));
        let none = Times { dts: None, pts: None, duration: 0 };
        let (was, went) = self.before.unwrap_or((none, none));
        let next = next.unwrap_or(none);
        let vars = |t: Option<i64>| {
            [
                self.n as f64,
                ts(t),
                p.pos.map_or(-1.0, |v| v as f64),
                ts(now.dts),
                ts(was.dts),
                ts(was.pts),
                was.duration as f64,
                ts(went.dts),
                ts(went.pts),
                went.duration as f64,
                ts(next.dts),
                ts(next.pts),
                next.duration as f64,
                ts(now.pts),
                now.duration as f64,
                ts(start.dts),
                ts(start.pts),
                p.time_base.as_f64(),
                tb_out.as_f64(),
                self.rate,
                NOPTS,
            ]
        };
        let whole = |v: f64| if v.is_nan() { 0 } else { v.round_ties_even() as i64 };
        let stamp = |v: f64| Some(whole(v)).filter(|v| *v != i64::MIN);
        let [s0, s1, s2, s3] = &mut self.expr_state;
        // `ts` stands for both, and starts from the dts: without it pictures that are
        // reordered lose their pts unless there is an expression for it
        let common = match &self.ts {
            Some(e) => stamp(e.eval_state(&vars(now.dts), s3)),
            None => now.dts,
        };
        let new = Times {
            pts: match &self.pts {
                Some(e) => stamp(e.eval_state(&vars(now.pts), s0)),
                None => common,
            },
            dts: match &self.dts {
                Some(e) => stamp(e.eval_state(&vars(now.dts), s1)),
                None => common,
            },
            duration: match &self.duration {
                Some(e) => whole(e.eval_state(&vars(now.dts), s2)),
                None => now.duration,
            },
        };
        self.n += 1;
        self.before = Some((now, new));
        (p.pts, p.dts, p.duration) = (new.pts, new.dts, new.duration.max(0));
        p.rescale_ts(tb_out);
        p
    }
}

impl Filter for SetTs {
    fn init(&mut self, st: &mut Stream) -> Result<()> {
        self.rate = st.params.sample_rate as f64;
        if let Some(tb) = self.time_base {
            st.time_base = tb;
        }
        Ok(())
    }
    fn filter(&mut self, mut p: Packet, out: &mut Vec<Packet>) -> Result<()> {
        if let Some(tb) = self.time_base.filter(|_| self.prescale) {
            p.rescale_ts(tb);
        }
        let next = times(&p);
        if let Some(held) = self.held.replace(p) {
            out.push(self.set(held, Some(next)));
        }
        Ok(())
    }
    fn flush(&mut self, out: &mut Vec<Packet>) {
        if let Some(held) = self.held.take() {
            out.push(self.set(held, None));
        }
    }
}

// ---------------------------------------------------------------------------------
// extradata
// ---------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum Freq {
    Key,
    Other,
    All,
}

impl Freq {
    fn hits(self, key: bool) -> bool {
        match self {
            Freq::Key => key,
            Freq::Other => !key,
            Freq::All => true,
        }
    }
}

/// Puts the headers of the stream in front of packets that do not begin with them.
struct DumpExtra {
    freq: Freq,
    extradata: Vec<u8>,
}

impl Filter for DumpExtra {
    fn init(&mut self, st: &mut Stream) -> Result<()> {
        self.extradata = st.params.extradata.clone();
        Ok(())
    }
    fn filter(&mut self, mut p: Packet, out: &mut Vec<Packet>) -> Result<()> {
        if self.freq.hits(p.key) && !p.data.starts_with(&self.extradata) {
            p.data.splice(0..0, self.extradata.iter().copied());
        }
        out.push(p);
        Ok(())
    }
}

/// Takes the headers in front of the first picture away.
struct RemoveExtra {
    freq: Freq,
    codec: CodecId,
}

/// Where the headers at the start of an Annex B or MPEG-4 packet end (0: there are none).
fn headers_end(d: &[u8], codec: CodecId) -> usize {
    let mut found = false;
    let mut i = 0;
    while let Some(at) = d.get(i..).and_then(|r| r.windows(3).position(|w| w == [0, 0, 1])).map(|p| i + p) {
        let Some(&b) = d.get(at + 3) else { break };
        let (header, begins) = match codec {
            CodecId::H264 => (matches!(b & 31, 6..=9), b & 31 == 7),
            CodecId::Hevc => (matches!(b >> 1 & 63, 32..=35 | 39 | 40), b >> 1 & 63 == 33),
            CodecId::Mpeg4 => (!matches!(b, 0xb3 | 0xb6), true),
            // up to the group or the picture
            _ => (!matches!(b, 0xb8 | 0x00), b == 0xb3),
        };
        found |= begins;
        if !header {
            // a long start code belongs to the unit in H.26x
            return if found { at } else { 0 };
        }
        i = at + 3;
    }
    0
}

impl Filter for RemoveExtra {
    fn filter(&mut self, mut p: Packet, out: &mut Vec<Packet>) -> Result<()> {
        if self.freq.hits(p.key) && (!is_nal_codec(self.codec) || h26x::is_annexb(&p.data)) {
            let mut end = headers_end(&p.data, self.codec);
            if is_nal_codec(self.codec) {
                while end > 0 && p.data[end - 1] == 0 {
                    end -= 1;
                }
            }
            p.data.drain(..end);
        }
        out.push(p);
        Ok(())
    }
}

/// Zeros at the end of a packet.
struct Chomp;

impl Filter for Chomp {
    fn filter(&mut self, mut p: Packet, out: &mut Vec<Packet>) -> Result<()> {
        let n = p.data.iter().rposition(|b| *b != 0).map_or(0, |i| i + 1);
        p.data.truncate(n);
        out.push(p);
        Ok(())
    }
}

// ---------------------------------------------------------------------------------
// H.264 and HEVC
// ---------------------------------------------------------------------------------

/// `6`, `1-5`, `7|8`.
fn unit_types(list: &str) -> Option<Vec<std::ops::RangeInclusive<u32>>> {
    list.split('|')
        .map(|r| {
            let (a, b) = r.split_once('-').unwrap_or((r, r));
            Some(a.trim().parse().ok()?..=b.trim().parse().ok()?)
        })
        .collect()
}

/// Units with start codes, long ones for the first and for parameter sets.
fn join(codec: CodecId, units: &[&[u8]]) -> Vec<u8> {
    let mut o = Vec::with_capacity(units.iter().map(|u| u.len() + 4).sum());
    for u in units {
        let (t, sets) = unit_type(codec, u);
        o.extend_from_slice(if o.is_empty() || sets.contains(&t) { &[0, 0, 0, 1] } else { &[0, 0, 1] });
        o.extend_from_slice(u);
    }
    o
}

/// The type of a unit, and the types of parameter sets.
fn unit_type(codec: CodecId, unit: &[u8]) -> (u8, std::ops::RangeInclusive<u8>) {
    match codec {
        CodecId::H264 => (unit[0] & 31, 7..=8),
        _ => (unit[0] >> 1 & 63, 32..=34),
    }
}

/// The units of an MPEG-1/2 packet: from start code to start code.
fn mpeg_units(d: &[u8]) -> Vec<&[u8]> {
    let mut at: Vec<usize> = d.windows(3).enumerate().filter(|(_, w)| *w == [0, 0, 1]).map(|(i, _)| i).collect();
    at.push(d.len());
    at.windows(2).map(|w| &d[w[0]..w[1]]).filter(|u| u.len() > 3).collect()
}

/// The parameter sets of an `avcC` / `hvcC` record with start codes, and its length size.
fn record(codec: CodecId, extradata: &[u8]) -> Option<(Vec<u8>, usize)> {
    if !h26x::is_mp4_extradata(extradata) {
        return None;
    }
    if codec == CodecId::H264 {
        return h26x::AvcConfig::parse(extradata).ok().map(|c| (c.to_annexb(), c.nal_length_size));
    }
    #[cfg(feature = "formats")]
    return fffmpeg_formats::nalu::HvccConfig::parse(extradata).ok().map(|c| (c.to_annexb(), c.nal_length_size));
    #[cfg(not(feature = "formats"))]
    None
}

/// Lets units through by their type. The packets come out in Annex B form.
struct FilterUnits {
    codec: CodecId,
    types: Vec<std::ops::RangeInclusive<u32>>,
    keep: bool,
    /// The packets are in MP4 form, with lengths of so many bytes.
    nal_length: Option<usize>,
}

impl Filter for FilterUnits {
    fn init(&mut self, st: &mut Stream) -> Result<()> {
        if let Some((sets, len)) = record(self.codec, &st.params.extradata) {
            self.nal_length = Some(len);
            st.params.extradata = sets;
        }
        if is_nal_codec(self.codec) && !st.params.extradata.is_empty() {
            st.params.extradata = join(self.codec, &units(&st.params.extradata, None)?);
        }
        Ok(())
    }
    fn filter(&mut self, mut p: Packet, out: &mut Vec<Packet>) -> Result<()> {
        let passes = |t: u8| self.types.iter().any(|r| r.contains(&(t as u32))) == self.keep;
        p.data = if is_nal_codec(self.codec) {
            let mut nals = units(&p.data, self.nal_length)?;
            nals.retain(|n| passes(unit_type(self.codec, n).0));
            join(self.codec, &nals)
        } else {
            mpeg_units(&p.data).into_iter().filter(|u| passes(u[3])).flatten().copied().collect()
        };
        if !p.data.is_empty() {
            out.push(p);
        }
        Ok(())
    }
}

/// The units of a packet in Annex B form, or in MP4 form with lengths of so many bytes.
fn units(d: &[u8], nal_length: Option<usize>) -> Result<Vec<&[u8]>> {
    let mut list = match nal_length {
        Some(n) if !h26x::is_annexb(d) => h26x::length_prefixed_nals(d, n)?,
        _ => h26x::annexb_nals(d),
    };
    list.retain(|n| !n.is_empty());
    Ok(list)
}

/// `h264_mp4toannexb` where no muxer does it.
#[cfg(feature = "formats")]
struct AnnexB {
    codec: CodecId,
    to: Option<fffmpeg_formats::nalu::ToAnnexB>,
}

#[cfg(feature = "formats")]
impl Filter for AnnexB {
    fn init(&mut self, st: &mut Stream) -> Result<()> {
        if let Some((sets, _)) = record(self.codec, &st.params.extradata) {
            self.to = fffmpeg_formats::nalu::ToAnnexB::new(self.codec, &st.params.extradata).ok();
            st.params.extradata = sets;
        }
        Ok(())
    }
    fn filter(&mut self, mut p: Packet, out: &mut Vec<Packet>) -> Result<()> {
        if let Some(to) = self.to.as_mut().filter(|_| !h26x::is_annexb(&p.data)) {
            p.data = to.convert(&p.data, p.key)?;
        }
        out.push(p);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(spec: &str, data: &[&[u8]]) -> Vec<Packet> {
        let mut c = Chain::parse(spec, CodecId::RawVideo, false).unwrap();
        let mut out = Vec::new();
        for (i, d) in data.iter().enumerate() {
            let mut p = Packet::new(0, d.to_vec());
            (p.pts, p.dts, p.duration) = (Some(i as i64 * 10), Some(i as i64 * 10), 10);
            p.time_base = Rational::new(1, 100);
            out.extend(c.run(Some(p)).unwrap());
        }
        out.extend(c.run(None).unwrap());
        out
    }

    #[test]
    fn noise_as_observed() {
        let zeros = [0u8; 8];
        let got = run("noise=amount=n+2", &[&zeros, &zeros]);
        assert_eq!(got[0].data, [0, 2, 0, 4, 0, 6, 0, 8]);
        assert_eq!(got[1].data, [9, 0, 0, 12, 0, 0, 15, 0]);
        let sevens = [7u8; 4];
        assert_eq!(run("noise", &[&sevens])[0].data, [8, 16, 24, 32]);
        // a packet that is dropped counts one, one that is kept its bytes
        let one: &[u8] = &[0; 3];
        let got: Vec<_> = run("noise=dropamount=5", &[one; 9]).iter().map(|p| p.pts.unwrap() / 10).collect();
        assert_eq!(got, [1, 2, 3, 5, 6, 7]);
        assert_eq!(run("noise=drop=eq(n\\,1)", &[one; 3]).len(), 2);
    }

    #[test]
    fn setts_expressions() {
        let d: &[u8] = &[0];
        let got = |spec: &str| -> Vec<_> { run(spec, &[d; 3]).iter().map(|p| (p.pts, p.dts, p.duration)).collect() };
        assert_eq!(got("setts=ts=TS+5")[1], (Some(15), Some(15), 10));
        assert_eq!(got("setts=pts=N*2.5")[1], (Some(2), Some(10), 10));
        assert_eq!(
            got("setts=pts=NEXT_PTS:dts=PREV_INDTS"),
            [(Some(10), None, 10), (Some(20), Some(0), 10), (None, Some(10), 10)]
        );
        assert_eq!(got("setts=duration=DURATION*2:time_base=1/1000")[2], (Some(200), Some(200), 200));
        assert_eq!(got("setts=pts=TB_OUT*1000:time_base=1/10:prescale=1")[2], (Some(100), Some(2), 1));
    }

    #[test]
    fn units_and_headers() {
        let mut c = Chain::parse("filter_units=remove_types=6|9", CodecId::H264, false).unwrap();
        let au = [0u8, 0, 0, 1, 9, 0xf0, 0, 0, 1, 6, 1, 2, 0, 0, 0, 1, 0x67, 5, 0, 0, 0, 1, 0x68, 6, 0, 0, 1, 0x65, 7];
        let got = c.run(Some(Packet::new(0, au.to_vec()))).unwrap();
        assert_eq!(got[0].data, au[12..]);
        let mut c = Chain::parse("remove_extra=all", CodecId::H264, false).unwrap();
        assert_eq!(c.run(Some(Packet::new(0, au.to_vec()))).unwrap()[0].data, au[24..]);
        assert_eq!(run("chomp", &[&[1, 0, 2, 0, 0]])[0].data, [1, 0, 2]);
    }

    #[test]
    fn refusals() {
        let code = |s: &str, c| Chain::parse(s, c, false).err().map(|r| crate::fail::describe(&r.error).1);
        assert_eq!(code("null", CodecId::H264), None);
        assert_eq!(code("nosuch", CodecId::H264), Some(8));
        assert_eq!(code("noise=nope=1", CodecId::H264), Some(8));
        assert_eq!(code("noise=amount=x", CodecId::H264), Some(234));
        assert_eq!(code("h264_mp4toannexb", CodecId::Aac), Some(234));
        assert_eq!(code("h264_metadata=level=4", CodecId::H264), Some(176));
        assert_eq!(code("null,,null", CodecId::H264), Some(234));
    }
}
