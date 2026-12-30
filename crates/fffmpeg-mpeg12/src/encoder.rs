//! Pictures in, packets out: the types and the order of the pictures, and the headers.
use crate::bits::Writer;
use crate::code::{frame, plan, Found, Settings};
use crate::header::{Matrices, Picture, Scan, Sequence, FRAME};
use crate::passes::{self, Limits, Plan, Seen};
use crate::rate::{Rate, Wishes};
use crate::slice::{shifts, Planes};
use crate::tables::{FRAME_RATES, ZIGZAG};
use fffmpeg_core::force_key::ForcedKeys;
use fffmpeg_core::options::parse_size;
use fffmpeg_core::{
    rescale, CodecId, CodecParameters, ColorMatrix, Encoder, EncoderConfig, Error, Frame, Options, Packet, PixelFormat,
    Rational, Result, VideoFrame,
};
use std::collections::VecDeque;
use std::io::Write;
use std::sync::Arc;

pub static FORMATS: &[PixelFormat] = &[PixelFormat::Yuv420p, PixelFormat::Yuv422p];
pub static FORMATS_1: &[PixelFormat] = &[PixelFormat::Yuv420p];

macro_rules! rates {
    ($($n:literal / $d:literal),*) => { &[$(Rational { num: $n, den: $d }),*] };
}
/// What `-r` is rounded to: ffmpeg's lists.
#[rustfmt::skip]
pub static RATES: &[Rational] = rates![
    1/1, 2/1, 3/1, 4/1, 5/1, 6/1, 8/1, 9/1, 10/1, 12/1, 15/1, 16/1, 18/1, 20/1, 24/1, 25/1, 30/1, 32/1, 36/1, 40/1,
    45/1, 48/1, 50/1, 60/1, 72/1, 75/1, 80/1, 90/1, 96/1, 100/1, 120/1, 150/1, 180/1, 200/1, 240/1, 750/1001,
    800/1001, 960/1001, 1000/1001, 1200/1001, 1250/1001, 1500/1001, 1600/1001, 1875/1001, 2000/1001, 2400/1001,
    2500/1001, 3000/1001, 3750/1001, 4000/1001, 4800/1001, 5000/1001, 6000/1001, 7500/1001, 8000/1001, 10000/1001,
    12000/1001, 15000/1001, 20000/1001, 24000/1001, 30000/1001, 60000/1001
];
/// (The last four have no code in the standard: they end in an error.)
#[rustfmt::skip]
pub static RATES_1: &[Rational] = rates![
    24000/1001, 24/1, 25/1, 30000/1001, 30/1, 50/1, 60000/1001, 60/1, 15/1, 5/1, 10/1, 12/1
];

pub fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    Ok(Box::new(Mpeg12Encoder::new(cfg)?))
}

/// About the most that stands before the slices of a picture (bytes).
const HEADERS: usize = 64;

/// A picture that waits for its turn.
struct Waiting {
    planes: Planes,
    pts: i64,
    duration: i64,
    /// Its place in the order they are shown.
    number: u64,
}

pub struct Mpeg12Encoder {
    /// `-sc_threshold`, in macroblocks: a picture of which more than half and this are intra
    /// begins a group.
    cut: f64,
    params: CodecParameters,
    seq: Sequence,
    /// As the pictures begin.
    pic: Picture,
    matrices: Matrices,
    own_matrices: [bool; 2],
    scan: Scan,
    headers: Headers,
    settings: Settings,
    rate: Rate,
    /// Where the first of two passes writes to.
    notes: Option<std::io::BufWriter<std::fs::File>>,
    time_base: Rational,
    frame_duration: i64,
    /// Distance of the key pictures, B pictures between two others.
    distance: u64,
    between: usize,
    closed: bool,
    forced: ForcedKeys,
    waiting: VecDeque<Waiting>,
    /// Pictures that are done with, to use again.
    spare: Vec<Planes>,
    refs: [Option<Arc<Planes>>; 2],
    /// The choices of the last P and of the last B picture.
    before: [Found; 2],
    /// The numbers of the pictures in `refs`.
    numbers: [i64; 2],
    /// Whether the last one of `refs` is a P picture.
    moved: bool,
    /// Pictures that came in, and where the last key picture was.
    count: u64,
    key: Option<u64>,
    /// The number of the first picture shown of the group.
    group: u64,
    stamps: VecDeque<i64>,
    next_pts: i64,
    first: bool,
    pool: Option<rayon::ThreadPool>,
    out: VecDeque<Packet>,
    /// What went wrong with the notes.
    failed: Option<std::io::Error>,
    eof: bool,
    /// What the pictures look like to a decoder.
    #[cfg(test)]
    seen: std::collections::BTreeMap<u64, Planes>,
}

/// What the sequence header says beyond [`Sequence`].
struct Headers {
    rate_code: u32,
    rate_extension: (u32, u32),
    /// In units of 400 bit/s and of 16384 bits.
    bit_rate: u32,
    buffer: u32,
    profile_level: u32,
    display: bool,
    video_format: u32,
    /// The first picture's number in the time code, and the pictures a second counts.
    time_code: u64,
    per_second: u64,
    drop: bool,
    /// Room in every picture for the pointers of a Super Video CD.
    scan_offset: bool,
}

/// The number of the picture with the label `hh:mm:ss:ff`, and whether labels are left out
/// (written with `;` or `.` in front of the last part).
fn time_code(text: &str, per_second: u64) -> Option<(u64, bool)> {
    let drop = text.contains([';', '.']);
    let parts: Vec<u64> = text.split([':', ';', '.']).map(|p| p.trim().parse().ok()).collect::<Option<_>>()?;
    let [h, m, s, f] = parts[..] else { return None };
    if h > 999 || m > 59 || s > 59 || f >= per_second {
        return None;
    }
    let minutes = h * 60 + m;
    let n = (minutes * 60 + s) * per_second + f;
    Some((if drop { n - (minutes - minutes / 10) * (per_second / 15) } else { n }, drop))
}

impl Mpeg12Encoder {
    pub fn new(cfg: &EncoderConfig) -> Result<Mpeg12Encoder> {
        let (p, o) = (&cfg.params, &cfg.options);
        let mpeg2 = p.codec_id != CodecId::Mpeg1Video;
        let name = if mpeg2 { "mpeg2video" } else { "mpeg1video" };
        let bad = |what: String| Error::arg(format!("{name}: {what}"));
        let format = p.pix_fmt.unwrap_or(PixelFormat::Yuv420p);
        let chroma = match format {
            PixelFormat::Yuv420p => 1,
            PixelFormat::Yuv422p if mpeg2 => 2,
            _ => return Err(bad(format!("pixel format {} is not supported", format.name()))),
        };
        let (width, height) = (p.width, p.height);
        let most = if mpeg2 { 16383 } else { 4095 };
        if width == 0 || height == 0 || width > most || height > most || height.div_ceil(16) > 175 && !mpeg2 {
            return Err(bad(format!("invalid picture size {width}x{height}")));
        }
        if width % 4096 == 0 || height % 4096 == 0 {
            return Err(bad("Width or Height are not allowed to be multiples of 4096".into()));
        }
        let rate =
            if p.frame_rate.num > 0 && p.frame_rate.den > 0 { p.frame_rate.reduced() } else { Rational::new(25, 1) };
        let (rate_code, rate_extension) = rate_code(rate, mpeg2)
            .ok_or_else(|| bad(format!("MPEG-1/2 does not support {}/{} fps", rate.num, rate.den)))?;

        let flags = o.get("flags").unwrap_or("");
        let has = |flag: &str| flags.split(['+', '-']).any(|f| f == flag) && !flags.contains(&format!("-{flag}"));
        let number = |key: &str, range: std::ops::RangeInclusive<i64>, default: i64| -> Result<i64> {
            match o.get_parsed::<i64>(key)? {
                Some(v) if range.contains(&v) => Ok(v),
                Some(v) => Err(bad(format!("{key} {v} is not in the range {} - {}", range.start(), range.end()))),
                None => Ok(default),
            }
        };
        let closed = has("cgop");
        let cut = number("sc_threshold", i64::MIN..=i64::MAX, 0)?;
        if closed && cut < 1_000_000_000 {
            return Err(Error::unsupported(format!(
                "{name}: closed gop with scene change detection are not supported yet, set threshold to 1000000000"
            )));
        }
        let interlaced = mpeg2 && (has("ildct") || has("ilme"));
        let on = |key: &str| -> Result<bool> { Ok(mpeg2 && number(key, 0..=1, 0)? != 0) };
        let coarse = on("non_linear_quant")?;
        let dc_precision = match number("intra_dc_precision", -1..=3, -1)? {
            -1 => (number("dc", 8..=11, 8)? - 8) as u8,
            v => v as u8,
        };
        let size = |key: &str| -> Result<Option<f64>> {
            match o.get(key) {
                Some(v) => parse_size(v).map(|v| Some(v as f64)).ok_or_else(|| bad(format!("invalid {key} '{v}'"))),
                None => Ok(None),
            }
        };
        let bit_rate = if p.bit_rate > 0 { p.bit_rate as f64 } else { 200_000.0 };
        let (max_rate, min_rate, buffer) = (size("maxrate")?, size("minrate")?, size("bufsize")?);
        let max_rate = max_rate.filter(|v| *v > 0.0);
        if buffer.is_some_and(|b| b > 0.0) && max_rate.is_none() {
            return Err(bad("Either both buffer size and max rate or neither must be specified".into()));
        }
        let buffer = match (buffer.filter(|b| *b > 0.0), max_rate) {
            (Some(b), _) => (b / 16384.0).ceil(),
            (None, Some(m)) => (m * 112.0 / 15e6).round().max(112.0),
            (None, None) => (bit_rate * 64.0 / 225.0 / 16384.0).round(),
        };
        let constant = max_rate.is_some() && min_rate == max_rate && max_rate == Some(bit_rate);

        let mut seq = Sequence {
            mpeg2,
            width,
            height,
            aspect: 1,
            rate,
            chroma,
            progressive: !interlaced,
            low_delay: false,
            color: p.color,
            display: Some((width as u32, height as u32)),
        };
        seq.aspect = aspect(&seq, p.sar);
        let pic = Picture {
            kind: 1,
            full_pel: [false; 2],
            f_code: [[15; 2]; 2],
            dc_precision: if mpeg2 { dc_precision } else { 0 },
            structure: FRAME,
            top_first: false,
            plain: !interlaced,
            concealment: false,
            coarse,
            intra_vlc: on("intra_vlc")?,
            alternate: on("alternate_scan")?,
            repeat: false,
            progressive: !interlaced,
        };
        let mut matrices = Matrices::default();
        let mut own_matrices = [false; 2];
        for (i, key) in ["intra_matrix", "inter_matrix"].iter().enumerate() {
            if let Some(list) = o.get(key) {
                let m: Vec<u8> = list
                    .split(',')
                    .map(|v| v.trim().parse().ok().filter(|v| *v > 0))
                    .collect::<Option<_>>()
                    .ok_or_else(|| bad(format!("invalid {key}")))?;
                let m: [u8; 64] = m.try_into().map_err(|_| bad(format!("{key} needs 64 values")))?;
                (matrices.0[i], matrices.0[i + 2]) = (m, m);
                own_matrices[i] = true;
            }
        }
        let fixed = quality(o)?;
        let limit = |key: &str, default: f64| -> Result<f64> {
            Ok(o.get_parsed::<f64>(key)?.filter(|v| *v >= 0.0).unwrap_or(default).clamp(1.0, 31.0))
        };
        let qmin = limit("qmin", 2.0)?;
        let qmax = limit("qmax", 31.0)?.max(qmin);
        let fps = rate.as_f64();
        let wishes = Wishes {
            fixed: fixed.map(|q| q.clamp(qmin, qmax)),
            bit_rate,
            frame_rate: fps,
            qmin,
            qmax,
            step: o.get_parsed::<f64>("qdiff")?.unwrap_or(3.0).max(0.0),
            buffer: max_rate.map(|m| (m, buffer * 16384.0)),
            constant,
            whole: !coarse,
        };
        let pass = number("pass", 0..=i64::MAX, 0)?;
        let file = o.get("stats").unwrap_or("ffmpeg2pass-0.log");
        let mut plan = None;
        if pass & 2 != 0 {
            let text = std::fs::read(file)
                .map_err(|e| bad(format!("error reading log file '{file}' for pass-2 encoding: {e}")))?;
            let even = o.get_parsed::<f64>("qcomp")?.unwrap_or(0.5).clamp(0.0, 1.0);
            let each = bit_rate.min(max_rate.unwrap_or(bit_rate)) / fps;
            let limits = Limits { each, qmin, qmax, even };
            plan = Some(Plan::new(&String::from_utf8_lossy(&text), limits).map_err(|e| bad(format!("{file}: {e}")))?);
        }
        let notes = if pass & 1 != 0 {
            let f = std::fs::File::create(file).map_err(|e| bad(format!("cannot write log file '{file}': {e}")))?;
            let mut f = std::io::BufWriter::new(f);
            f.write_all(passes::title().as_bytes())?;
            Some(f)
        } else {
            None
        };
        let books = Rate::new(wishes, plan);
        let per_second = (fps.round() as u64).max(1);
        let label = o.get("gop_timecode").or_else(|| o.get("timecode"));
        let (time_code, drop) = match label {
            None => (0, number("drop_frame_timecode", 0..=1, 0)? != 0),
            Some(t) => time_code(t, per_second)
                .ok_or_else(|| bad(format!("unable to parse timecode '{t}', syntax: hh:mm:ss[:;.]ff")))?,
        };
        if drop && !(rate.den == 1001 && rate.num % 30000 == 0) {
            return Err(bad(String::from("drop frame is only allowed with multiples of 30000/1001 FPS")));
        }
        let threads = match o.get_parsed::<i64>("threads")? {
            Some(n) if n > 0 => n.min(256) as usize,
            _ => cfg.threads,
        };
        let (across, down) = seq.blocks();
        let workers = if threads > 0 { threads } else { rayon::current_num_threads() };
        let time_base = if cfg.time_base.num > 0 && cfg.time_base.den > 0 {
            cfg.time_base
        } else {
            Rational::new(rate.den, rate.num)
        };
        let limit_400 = |b: f64| (b / 400.0).ceil().min(f64::from(0x3fff_ffff)) as u32;
        let mut params = CodecParameters::video(p.codec_id, width, height, format);
        params.frame_rate = rate;
        params.sar = p.sar;
        params.color = p.color;
        params.bit_rate = bit_rate as u64;
        let (profile, level) = profile_level(&seq);
        if mpeg2 {
            (params.profile, params.level) = (Some(profile), Some(level));
        }
        let distance = number("g", i64::MIN..=i64::MAX, 12)?.max(1) as u64;
        // (an odd number of pictures or none between the others: `-bf` goes up to 16)
        let between = if distance > 1 { number("bf", 0..=16, 0)? as usize } else { 0 };
        let far = if mpeg2 { [1023, 255] } else { [127, 127] };
        let mut e = Mpeg12Encoder {
            cut: cut as f64 / 30.0,
            headers: Headers {
                rate_code,
                rate_extension,
                bit_rate: max_rate.map_or(0x3ffff, limit_400),
                buffer: buffer as u32,
                profile_level: (((profile as u32) & 7) << 4 | level as u32) | if chroma == 2 { 0x80 } else { 0 },
                display: match number("seq_disp_ext", -1..=1, -1)? {
                    -1 => {
                        p.color.primaries != 2
                            || p.color.transfer != 2
                            || p.color.matrix != ColorMatrix::Unspecified
                            || o.contains("video_format")
                    }
                    v => v == 1,
                } && mpeg2,
                video_format: number("video_format", 0..=7, 5)? as u32,
                time_code,
                per_second,
                drop,
                scan_offset: on("scan_offset")?,
            },
            scan: Scan::new(pic.alternate, &matrices),
            settings: Settings {
                quantiser: 1,
                rounding: [3.0 / 8.0, 0.0],
                fields: interlaced,
                reach: far,
                variance: books.looks(),
                parallel: workers > 1 && across * down >= 200,
            },
            rate: books,
            notes,
            frame_duration: rescale(1, Rational::new(rate.den, rate.num), time_base).max(1),
            time_base,
            distance,
            between,
            closed,
            forced: ForcedKeys::parse(o, name)?,
            waiting: VecDeque::new(),
            spare: Vec::new(),
            refs: [None, None],
            before: Default::default(),
            numbers: [0; 2],
            moved: false,
            count: 0,
            key: None,
            group: 0,
            stamps: VecDeque::new(),
            next_pts: 0,
            first: true,
            pool: (threads > 1).then(|| rayon::ThreadPoolBuilder::new().num_threads(threads).build().ok()).flatten(),
            out: VecDeque::new(),
            failed: None,
            eof: false,
            #[cfg(test)]
            seen: Default::default(),
            params,
            seq,
            pic,
            matrices,
            own_matrices,
        };
        if cfg.global_header {
            let mut w = Writer::default();
            e.sequence_header(&mut w);
            e.params.extradata = w.finish();
        }
        Ok(e)
    }

    fn sequence_header(&self, w: &mut Writer) {
        let (h, s) = (&self.headers, &self.seq);
        w.start_code(0xb3);
        w.put(s.width as u32 & 0xfff, 12);
        w.put(s.height as u32 & 0xfff, 12);
        w.put(u32::from(s.aspect), 4);
        w.put(h.rate_code, 4);
        w.put(h.bit_rate & 0x3ffff, 18);
        w.put(1, 1);
        w.put(h.buffer & 0x3ff, 10);
        w.put(0, 1);
        for i in 0..2 {
            w.put(u32::from(self.own_matrices[i]), 1);
            if self.own_matrices[i] {
                for at in ZIGZAG {
                    w.put(u32::from(self.matrices.0[i][usize::from(at)]), 8);
                }
            }
        }
        if !s.mpeg2 {
            return;
        }
        w.start_code(0xb5);
        w.put(1, 4);
        w.put(h.profile_level, 8);
        w.put(u32::from(s.progressive), 1);
        w.put(u32::from(s.chroma), 2);
        w.put(s.width as u32 >> 12, 2);
        w.put(s.height as u32 >> 12, 2);
        w.put(h.bit_rate >> 18, 12);
        w.put(1, 1);
        w.put(h.buffer >> 10 & 0xff, 8);
        w.put(0, 1);
        w.put(h.rate_extension.0, 2);
        w.put(h.rate_extension.1, 5);
        if h.display {
            w.start_code(0xb5);
            w.put(2, 4);
            w.put(h.video_format, 3);
            w.put(1, 1);
            w.put(u32::from(s.color.primaries), 8);
            w.put(u32::from(s.color.transfer), 8);
            w.put(matrix_code(s.color.matrix), 8);
            w.put(s.width as u32 & 0x3fff, 14);
            w.put(1, 1);
            w.put(s.height as u32 & 0x3fff, 14);
        }
    }

    fn group_header(&self, w: &mut Writer, closed: bool) {
        let h = &self.headers;
        let mut n = h.time_code + self.group;
        if h.drop {
            // two (four) numbers are left out every minute but the tenth
            let gone = h.per_second / 15;
            let ten = h.per_second * 600 - gone * 9;
            let (tens, rest) = (n / ten, n % ten);
            let minutes = rest.saturating_sub(gone) / (h.per_second * 60 - gone);
            n += tens * gone * 9 + minutes * gone;
        }
        let seconds = n / h.per_second;
        w.start_code(0xb8);
        w.put(u32::from(h.drop), 1);
        w.put((seconds / 3600 % 24) as u32, 5);
        w.put((seconds / 60 % 60) as u32, 6);
        w.put(1, 1);
        w.put((seconds % 60) as u32, 6);
        w.put((n % h.per_second) as u32 & 63, 6);
        w.put(u32::from(closed), 1);
        w.put(0, 1);
    }

    fn picture_header(&self, w: &mut Writer, pic: &Picture, reference: u64) {
        let mpeg2 = self.seq.mpeg2;
        w.start_code(0);
        w.put(reference as u32 & 1023, 10);
        w.put(u32::from(pic.kind), 3);
        w.put(u32::from(self.rate.delay()), 16);
        for s in 0..usize::from(pic.kind) - 1 {
            w.put(0, 1);
            w.put(if mpeg2 { 7 } else { u32::from(pic.f_code[s][0]) }, 3);
        }
        w.put(0, 1);
        if !mpeg2 {
            return;
        }
        w.start_code(0xb5);
        w.put(8, 4);
        for f in pic.f_code.iter().flatten() {
            w.put(u32::from(*f), 4);
        }
        w.put(u32::from(pic.dc_precision), 2);
        w.put(u32::from(pic.structure), 2);
        for flag in [
            pic.top_first,
            pic.plain,
            pic.concealment,
            pic.coarse,
            pic.intra_vlc,
            pic.alternate,
            pic.repeat,
            pic.progressive,
            pic.progressive,
            false,
        ] {
            w.put(u32::from(flag), 1);
        }
        if self.headers.scan_offset {
            // user data: tag, length, two empty pairs of pointers (to be filled in when the
            // disc is written), and padding
            w.start_code(0xb2);
            for b in [0x10, 0x0e, 0, 0x80, 0x81, 0, 0x80, 0x81, 255, 255, 255, 255, 255, 255] {
                w.put(b, 8);
            }
        }
    }

    /// A picture came in, or (with `None`) the last one has.
    fn arrive(&mut self, new: Option<(Waiting, bool)>) {
        let Some((new, forced)) = new else {
            if let Some(last) = self.waiting.pop_back() {
                self.code(last, 2);
                self.code_waiting();
            }
            return;
        };
        let n = new.number;
        // the second of two passes does as the first one
        let planned = self.rate.plan().and_then(|p| p.kind(n));
        if planned == Some(3) {
            return self.waiting.push_back(new);
        }
        let forced = planned.map_or(forced, |k| k == 1);
        let due = planned.is_none() && self.key.is_none_or(|k| n >= k + self.distance);
        if forced || due && (self.waiting.len() == self.between || self.key.is_none()) {
            if self.closed {
                // nothing is predicted across the border
                if let Some(last) = self.waiting.pop_back() {
                    self.code(last, 2);
                    self.code_waiting();
                }
            }
            self.key = Some(n);
            self.group = self.waiting.front().map_or(n, |w| w.number);
            self.code(new, 1);
            self.code_waiting();
        } else if planned.is_some() || self.waiting.len() == self.between {
            self.code(new, 2);
            self.code_waiting();
        } else {
            self.waiting.push_back(new);
        }
    }

    fn code_waiting(&mut self) {
        while let Some(b) = self.waiting.pop_front() {
            self.code(b, 3);
        }
    }

    fn code(&mut self, new: Waiting, kind: u8) {
        let mut room = self.room();
        let mut pic = Picture { kind, ..self.pic };
        let refs = [self.refs[if kind == 3 { 0 } else { 1 }].clone(), self.refs[1].clone().filter(|_| kind == 3)];
        let mut set = self.settings;
        // the search weighs its vectors with the quantiser that is likely
        set.quantiser = code_of(self.rate.likely(new.number, kind), pic.coarse);
        // (a P picture looks at the last one of its kind only)
        let none = Found::default();
        let before = match kind {
            1 => [&none; 2],
            2 => [&self.before[0], &none],
            // (the next picture, if it is not a key picture)
            _ if self.moved => [&self.before[1], &self.before[0]],
            _ => [&self.before[1], &none],
        };
        let number = new.number as i64;
        let apart = [if kind == 3 { 0 } else { 1 }, 1].map(|i| number - self.numbers[i]);
        let (across, down) = self.seq.blocks();
        let limit = self.cut + (across * down) as f64 / 2.0;
        let run = || {
            let refs = [refs[0].as_deref(), refs[1].as_deref()];
            let (choices, variance) = plan(&self.seq, &pic, &self.scan, &new.planes, refs, before, apart, &set);
            if kind == 2 && self.rate.plan().is_none() && choices.iter().filter(|c| c.strange).count() as f64 > limit {
                return None;
            }
            let mut q = self.rate.quantiser(new.number, kind, variance);
            loop {
                let set = Settings { quantiser: code_of(q, pic.coarse), ..set };
                let coded = frame(&self.seq, &pic, &self.scan, &new.planes, refs, choices.clone(), &set, room);
                let Some(next) = self.rate.again(q, (coded.data.len() + HEADERS) as f64 * 8.0) else {
                    return Some((coded, q, variance));
                };
                room = coded.recon;
                q = next;
            }
        };
        let done = match &self.pool {
            Some(p) => p.install(run),
            None => run(),
        };
        let Some((coded, q, variance)) = done else {
            // another scene: most of it has nothing to do with the picture before
            self.key = Some(new.number);
            self.group = self.waiting.front().map_or(new.number, |w| w.number);
            return self.code(new, 1);
        };
        pic = coded.picture;
        let mut w = Writer::default();
        if kind == 1 {
            self.sequence_header(&mut w);
            self.group_header(&mut w, self.closed || self.first);
            self.first = false;
        }
        self.picture_header(&mut w, &pic, new.number - self.group);
        w.bytes(&coded.data);
        let mut data = w.finish();
        let quantiser = if pic.coarse { q } else { f64::from(code_of(q, false)) };
        let bits = data.len() as f64 * 8.0;
        let seen = Seen { number: new.number, kind, quantiser, bits, texture: coded.texture as f64 };
        if let Some(f) = &mut self.notes {
            if let Err(e) = f.write_all(passes::line(&seen).as_bytes()) {
                self.failed.get_or_insert(e);
            }
        }
        let fill = self.rate.coded(&seen, variance);
        // (zeros may stand before any start code)
        data.resize(data.len() + (fill / 8.0).ceil() as usize, 0);
        // (one picture earlier than it is shown even without B pictures, as from ffmpeg)
        let dts = self.stamps.pop_front().unwrap_or(new.pts);
        self.out.push_back(Packet {
            data,
            pts: Some(new.pts),
            dts: Some(dts),
            duration: new.duration,
            time_base: self.time_base,
            key: kind == 1,
            ..Default::default()
        });
        #[cfg(test)]
        self.seen.insert(new.number, coded.recon.clone());
        if kind > 1 {
            self.before[usize::from(kind) - 2] = Found { choices: coded.choices, apart };
        }
        if kind < 3 {
            self.moved = kind == 2;
            self.numbers = [self.numbers[1], number];
            drop(refs);
            let before = std::mem::replace(&mut self.refs[1], Some(Arc::new(coded.recon)));
            let oldest = std::mem::replace(&mut self.refs[0], before);
            self.spare.extend(oldest.and_then(Arc::into_inner));
        } else {
            self.spare.push(coded.recon);
        }
        self.spare.push(new.planes);
    }

    /// Room for a picture, with anything in it.
    fn room(&mut self) -> Planes {
        let (across, down) = self.seq.blocks();
        self.spare.pop().unwrap_or_else(|| Planes::new(across, down, self.seq.chroma))
    }

    fn load(&mut self, v: &VideoFrame) -> Result<Planes> {
        let s = &self.seq;
        if v.width != s.width || v.height != s.height || v.format != s.format() {
            return Err(Error::arg(format!(
                "mpeg2video: picture of {}x{} {} in a stream of {}x{} {}",
                v.width,
                v.height,
                v.format.name(),
                s.width,
                s.height,
                s.format().name()
            )));
        }
        let mut p = self.room();
        let s = &self.seq;
        let (sx, sy) = shifts(s.chroma);
        for i in 0..3 {
            let (w, h) =
                if i == 0 { (s.width, s.height) } else { (s.width.div_ceil(1 << sx), s.height.div_ceil(1 << sy)) };
            let stride = p.stride[i];
            let from = &v.planes[i];
            for (y, line) in p.data[i].chunks_mut(stride).enumerate() {
                // below the picture the last line goes on, of each field if there are two
                let y = match y {
                    _ if y < h => y,
                    _ if s.progressive || h < 2 => h - 1,
                    _ => h - 2 + ((y ^ h) & 1),
                };
                let row = from.data.get(y * from.stride..y * from.stride + w);
                let row = row.ok_or_else(|| Error::invalid("mpeg2video: a picture is too short"))?;
                line[..w].copy_from_slice(row);
                line[w..].fill(row[w - 1]);
            }
        }
        Ok(p)
    }
}

/// `-q:v` and its other names.
fn quality(o: &Options) -> Result<Option<f64>> {
    for key in ["q", "qscale"] {
        if let Some(q) = o.get_parsed::<f64>(key)? {
            return Ok(Some(q));
        }
    }
    let has = o.get("flags").is_some_and(|f| f.contains("qscale"));
    Ok(o.get_parsed::<f64>("global_quality")?.filter(|_| has).map(|q| q / 118.0))
}

/// quantiser_scale_code for a quantiser on the linear scale.
fn code_of(q: f64, coarse: bool) -> u8 {
    if !coarse {
        return q.round().clamp(1.0, 31.0) as u8;
    }
    let near = |c: &u8| (f64::from(crate::tables::COARSE_SCALE[usize::from(*c)]) - q * 2.0).abs();
    (1..32u8).min_by(|a, b| near(a).total_cmp(&near(b))).unwrap_or(1)
}

/// frame_rate_code, and frame_rate_extension_n and _d.
fn rate_code(rate: Rational, mpeg2: bool) -> Option<(u32, (u32, u32))> {
    let (n, d) = if mpeg2 { (4, 32) } else { (1, 1) };
    for (i, &(num, den)) in FRAME_RATES.iter().enumerate() {
        for a in 1..=n {
            for b in 1..=d {
                if i128::from(num * a) * i128::from(rate.den) == i128::from(rate.num) * i128::from(den * b) {
                    return Some((i as u32 + 1, (a as u32 - 1, b as u32 - 1)));
                }
            }
        }
    }
    None
}

/// The code whose picture shape is nearest.
fn aspect(seq: &Sequence, sar: Rational) -> u8 {
    if sar.num <= 0 || sar.den <= 0 {
        return 1;
    }
    let size = seq.width as f64 / seq.height as f64;
    let wanted = sar.as_f64() * size;
    let shapes: Vec<f64> = if seq.mpeg2 {
        vec![size, 4.0 / 3.0, 16.0 / 9.0, 2.21]
    } else {
        fffmpeg_core::mpeg::PEL_SHAPES.iter().map(|s| s.0 as f64 / s.1 as f64 * size).collect()
    };
    let distance = |i: &usize| (shapes[*i] - wanted).abs();
    (0..shapes.len()).min_by(|a, b| distance(a).total_cmp(&distance(b))).unwrap_or(0) as u8 + 1
}

/// As ffmpeg writes them: Main or 4:2:2 profile, the level from the size of the picture.
fn profile_level(seq: &Sequence) -> (i32, i32) {
    let small = seq.width <= 720 && seq.height <= 576;
    match seq.chroma {
        1 if small => (4, 8),
        1 if seq.width <= 1440 => (4, 6),
        1 => (4, 4),
        _ if small => (0, 5),
        _ => (0, 2),
    }
}

fn matrix_code(m: ColorMatrix) -> u32 {
    match m {
        ColorMatrix::Unspecified => 2,
        ColorMatrix::Bt601 => 5,
        ColorMatrix::Smpte170m => 6,
        ColorMatrix::Bt709 => 1,
        ColorMatrix::Bt2020 => 9,
    }
}

impl Encoder for Mpeg12Encoder {
    fn params(&self) -> &CodecParameters {
        &self.params
    }

    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        let Frame::Video(v) = frame else {
            return Err(Error::arg("mpeg2video: expected a video frame"));
        };
        if self.rate.plan().is_some_and(|p| p.kind(self.count).is_none()) {
            return Err(Error::arg("mpeg2video: Input is longer than 2-pass log file"));
        }
        let planes = self.load(v)?;
        let known = v.time_base.num > 0 && v.time_base.den > 0;
        let pts = match v.pts {
            Some(p) if known => rescale(p, v.time_base, self.time_base),
            Some(p) => p,
            None => self.next_pts,
        };
        let duration = if v.duration > 0 && known {
            rescale(v.duration, v.time_base, self.time_base).max(1)
        } else {
            self.frame_duration
        };
        self.next_pts = pts.saturating_add(duration);
        if self.count == 0 {
            self.stamps.push_back(pts - self.frame_duration);
            if self.pic.plain {
                // no fields
            } else {
                // (ffmpeg takes the bottom field when it does not know)
                self.pic.top_first = v.field == 1;
            }
        }
        self.stamps.push_back(pts);
        let forced = self.forced.wants_key(pts, self.time_base);
        let new = Waiting { planes, pts, duration, number: self.count };
        self.count += 1;
        self.arrive(Some((new, forced)));
        self.failed.take().map_or(Ok(()), |e| Err(e.into()))
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        match self.out.pop_front() {
            Some(p) => Ok(p),
            None if self.eof => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }

    fn flush(&mut self) -> Result<()> {
        if !self.eof {
            self.arrive(None);
            self.eof = true;
            if let Some(mut f) = self.notes.take() {
                f.flush()?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fffmpeg_core::Plane;

    /// Hills that move, with noise in a corner and a bright box that jumps.
    fn picture(format: PixelFormat, w: usize, h: usize, n: usize) -> VideoFrame {
        let mut f = VideoFrame::new(format, w, h);
        let mut noise = 12345u32 + n as u32;
        for (i, Plane { data, stride }) in f.planes.iter_mut().enumerate() {
            for (at, v) in data.iter_mut().enumerate() {
                let (x, y) = ((at % *stride) as f32, (at / *stride) as f32);
                let t = n as f32 * if (y as usize) & 1 == 0 { 1.5 } else { 2.0 };
                noise = noise.wrapping_mul(1664525).wrapping_add(1013904223);
                *v = (128.0 + 70.0 * ((x + t) / 7.0).sin() + 50.0 * ((y - t) / 5.0 + i as f32).cos()) as u8;
                if x > 40.0 && y > 40.0 {
                    *v = if noise >> 31 == 0 { 0 } else { 255 };
                }
                if (x as usize / 16 + n) % 9 == 0 && y < 16.0 {
                    *v = 235;
                }
            }
        }
        f.pts = Some(n as i64);
        f.time_base = Rational::new(1, 25);
        f
    }

    fn encoder(codec: CodecId, format: PixelFormat, w: usize, h: usize, options: &str) -> Result<Mpeg12Encoder> {
        let mut params = CodecParameters::video(codec, w, h, format);
        params.frame_rate = Rational::new(25, 1);
        let mut cfg = EncoderConfig::new(params, Rational::new(1, 25));
        for o in options.split_whitespace() {
            let (k, v) = o.split_once('=').unwrap();
            if k == "b" {
                cfg.params.bit_rate = parse_size(v).unwrap() as u64;
            }
            cfg.options.set(k, v);
        }
        Mpeg12Encoder::new(&cfg)
    }

    fn round_trip(codec: CodecId, format: PixelFormat, w: usize, h: usize, options: &str) -> Vec<Packet> {
        let what = format!("{codec:?} {w}x{h} {options}");
        let mut e = encoder(codec, format, w, h, options).unwrap();
        let mut packets = Vec::new();
        for n in 0..15 {
            e.send_frame(&Frame::Video(picture(format, w, h, n))).unwrap();
            while let Ok(p) = e.receive_packet() {
                packets.push(p);
            }
        }
        e.flush().unwrap();
        while let Ok(p) = e.receive_packet() {
            packets.push(p);
        }
        assert_eq!(packets.len(), 15, "{what}");
        let mut d = crate::decoder::make_decoder(&e.params, &Options::new()).unwrap();
        let mut shown = Vec::new();
        for p in &packets {
            d.send_packet(p).unwrap();
            while let Ok(f) = d.receive_frame() {
                shown.push(f);
            }
        }
        d.flush().unwrap();
        while let Ok(f) = d.receive_frame() {
            shown.push(f);
        }
        assert_eq!(shown.len(), 15, "{what}");
        for (n, f) in shown.iter().enumerate() {
            let Frame::Video(f) = f else { panic!("no picture") };
            let recon = &e.seen[&(n as u64)];
            assert_eq!(f.pts, Some(n as i64), "{what}");
            for (i, p) in f.planes.iter().enumerate() {
                let (sx, sy) = if i == 0 { (0, 0) } else { shifts(e.seq.chroma) };
                let (pw, ph) = (w.div_ceil(1 << sx), h.div_ceil(1 << sy));
                for y in 0..ph {
                    let (a, b) = (&p.data[y * p.stride..][..pw], &recon.data[i][y * recon.stride[i]..][..pw]);
                    assert!(a == b, "{what}: picture {n}, plane {i}, line {y}");
                }
            }
        }
        packets
    }

    #[test]
    fn labels_of_the_first_picture() {
        assert_eq!(time_code("01:02:03:04", 25), Some((93079, false)));
        assert_eq!(time_code("00:01:00;02", 30), Some((1800, true)));
        assert_eq!(time_code("00:10:00;00", 30), Some((17982, true)));
        assert_eq!(time_code("bad", 25), None);
        assert_eq!(time_code("00:00:00:25", 25), None);
    }

    #[test]
    fn a_decoder_sees_what_the_encoder_saw() {
        use CodecId::{Mpeg1Video, Mpeg2Video};
        use PixelFormat::{Yuv420p, Yuv422p};
        for options in
            ["q=2", "q=1 qmin=1 bf=2", "q=5 bf=1 g=5", "q=31 bf=3", "g=1 q=3", "threads=3 q=4 bf=2", "b=100000"]
        {
            round_trip(Mpeg1Video, Yuv420p, 176, 144, options);
            round_trip(Mpeg2Video, Yuv420p, 176, 144, options);
            round_trip(Mpeg2Video, Yuv422p, 176, 144, options);
        }
        for options in [
            "q=3 flags=+ildct+ilme",
            "q=3 bf=2 flags=+ildct+ilme alternate_scan=1",
            "q=3 bf=2 intra_vlc=1 non_linear_quant=1",
            "q=2 intra_dc_precision=2",
            "q=1 qmin=1 intra_dc_precision=3 non_linear_quant=1",
            "q=4 bf=2 flags=+cgop sc_threshold=1000000000 g=6",
            "q=4 bf=2 force_key_frames=0.2,0.36",
        ] {
            round_trip(Mpeg2Video, Yuv420p, 180, 100, options);
            round_trip(Mpeg2Video, Yuv422p, 180, 100, options);
        }
        // smaller than a macroblock, and wider than a skip can reach
        round_trip(Mpeg1Video, Yuv420p, 5, 3, "q=2 bf=2");
        round_trip(Mpeg2Video, Yuv420p, 1000, 18, "q=20 bf=2 flags=+ildct+ilme");
    }

    #[test]
    fn the_second_pass_does_as_the_first() {
        use {CodecId::Mpeg2Video, PixelFormat::Yuv420p};
        let file = std::env::temp_dir().join(format!("fffmpeg-mpeg12-passes-{}", std::process::id()));
        let stats = format!("stats={}", file.to_str().unwrap());
        let kinds =
            |packets: Vec<Packet>| -> Vec<(Option<i64>, bool)> { packets.iter().map(|p| (p.pts, p.key)).collect() };
        let one = "q=3 bf=2 force_key_frames=0.2";
        let first = kinds(round_trip(Mpeg2Video, Yuv420p, 176, 144, one));
        assert_eq!(kinds(round_trip(Mpeg2Video, Yuv420p, 176, 144, &format!("{one} pass=1 {stats}"))), first);
        // (the types come from the file, whatever the options say)
        assert_eq!(kinds(round_trip(Mpeg2Video, Yuv420p, 176, 144, &format!("pass=2 {stats} b=2M"))), first);
        let mut e = encoder(Mpeg2Video, Yuv420p, 176, 144, &format!("pass=3 {stats} b=2M")).unwrap();
        for n in 0..15 {
            e.send_frame(&Frame::Video(picture(Yuv420p, 176, 144, n))).unwrap();
        }
        assert!(e.send_frame(&Frame::Video(picture(Yuv420p, 176, 144, 15))).is_err());
        drop(e);
        std::fs::write(&file, "something else\n").unwrap();
        assert!(encoder(Mpeg2Video, Yuv420p, 176, 144, &format!("pass=2 {stats} b=2M")).is_err());
        std::fs::remove_file(&file).unwrap();
        assert!(encoder(Mpeg2Video, Yuv420p, 176, 144, &format!("pass=2 {stats} b=2M")).is_err());
    }

    #[test]
    fn order_of_the_pictures() {
        let kinds = |options: &str| -> String {
            let packets = round_trip(CodecId::Mpeg2Video, PixelFormat::Yuv420p, 64, 48, options);
            assert!(packets.windows(2).all(|p| p[0].dts < p[1].dts));
            assert!(packets.iter().all(|p| p.dts <= p.pts));
            let kind = |p: &Packet| {
                let at = p.data.windows(4).position(|w| w == [0, 0, 1, 0]).unwrap();
                b" IPB"[usize::from(p.data[at + 5] >> 3 & 7)]
            };
            packets.iter().map(|p| char::from(kind(p))).collect()
        };
        assert_eq!(kinds("q=4"), "IPPPPPPPPPPPIPP");
        assert_eq!(kinds("q=4 bf=2 g=10"), "IPBBPBBPBBIBBPB");
        assert_eq!(kinds("q=4 g=1 bf=2"), "IIIIIIIIIIIIIII");
        assert_eq!(kinds("q=4 bf=2 force_key_frames=0.2"), "IPBBIBPBBPBBPBB");
    }

    #[test]
    fn what_cannot_be_coded_is_refused() {
        let refused = |codec, format, w, h, options: &str| encoder(codec, format, w, h, options).is_err();
        use PixelFormat::{Yuv420p, Yuv422p, Yuv444p};
        assert!(refused(CodecId::Mpeg1Video, Yuv422p, 64, 64, ""));
        assert!(refused(CodecId::Mpeg2Video, Yuv444p, 64, 64, ""));
        assert!(refused(CodecId::Mpeg2Video, Yuv420p, 0, 64, ""));
        assert!(refused(CodecId::Mpeg2Video, Yuv420p, 4096, 64, ""));
        assert!(refused(CodecId::Mpeg1Video, Yuv420p, 5000, 64, ""));
        for options in ["bufsize=1M", "flags=+cgop", "bf=17", "intra_dc_precision=4", "intra_matrix=1,2,3", "maxrate=x"]
        {
            assert!(refused(CodecId::Mpeg2Video, Yuv420p, 64, 64, options), "{options}");
        }
        assert_eq!(rate_code(Rational::new(15, 1), false), None);
        assert_eq!(rate_code(Rational::new(30000, 1001), false), Some((4, (0, 0))));
        assert_eq!(rate_code(Rational::new(48, 1), true), Some((2, (1, 0))));
        assert_eq!(rate_code(Rational::new(15, 1), true), Some((3, (2, 4))));
    }
}
