//! MPEG-2 transport stream muxer.
use crate::demux::TS_TIME_BASE;
use crate::es;
use crate::psi::{self, Pmt, PmtStream};
use fffmpeg_core::h26x;
use fffmpeg_core::{rescale, CodecId, Error, MediaType, Metadata, Muxer, Options, Output, Packet, Result, Stream};

const TS_SIZE: usize = 188;
const WRAP_MASK: i64 = (1 << 33) - 1;
/// PCR ticks (27 MHz) per 90 kHz tick.
const PCR_PER_TICK: i64 = 300;

/// Codecs the muxer can carry.
pub const CODECS: &[CodecId] = &[
    CodecId::H264,
    CodecId::Hevc,
    CodecId::Vvc,
    CodecId::Mpeg1Video,
    CodecId::Mpeg2Video,
    CodecId::Mpeg4,
    CodecId::Mp1,
    CodecId::Mp2,
    CodecId::Mp3,
    CodecId::Aac,
    CodecId::Ac3,
    CodecId::Eac3,
    CodecId::Dts,
    CodecId::Opus,
    CodecId::DvbSubtitle,
    CodecId::HdmvPgs,
    CodecId::BinData,
];

/// Parse a decimal or `0x` hexadecimal integer option.
fn int_opt(opts: &Options, key: &str, default: i64) -> Result<i64> {
    match opts.get(key) {
        None => Ok(default),
        Some(v) => {
            let v = v.trim();
            let parsed = match v.strip_prefix("0x").or_else(|| v.strip_prefix("0X")) {
                Some(h) => i64::from_str_radix(h, 16).ok(),
                None => v.parse::<i64>().ok(),
            };
            parsed.ok_or_else(|| Error::arg(format!("invalid value '{v}' for option '{key}'")))
        }
    }
}

fn float_opt(opts: &Options, key: &str, default: f64) -> Result<f64> {
    match opts.get(key) {
        None => Ok(default),
        Some(v) => v
            .trim()
            .parse::<f64>()
            .ok()
            .filter(|f| f.is_finite())
            .ok_or_else(|| Error::arg(format!("invalid value '{v}' for option '{key}'"))),
    }
}

// ---------------------------------------------------------------------------------
// H.264 / HEVC bitstream preparation
// ---------------------------------------------------------------------------------

/// Converts access units to Annex B with an access unit delimiter and, on keyframes,
/// parameter sets.
pub(crate) struct NalConv {
    hevc: bool,
    mp4: bool,
    nal_len: usize,
    /// Parameter sets with start codes.
    ps: Vec<u8>,
}

impl NalConv {
    pub(crate) fn new(codec: CodecId, extradata: &[u8]) -> NalConv {
        let hevc = codec == CodecId::Hevc;
        let mut c = NalConv { hevc, mp4: false, nal_len: 4, ps: Vec::new() };
        if h26x::is_mp4_extradata(extradata) {
            c.mp4 = true;
            if hevc {
                // HEVCDecoderConfigurationRecord
                if extradata.len() >= 23 {
                    c.nal_len = (extradata[21] & 3) as usize + 1;
                    let mut i = 23;
                    for _ in 0..extradata[22] {
                        if i + 3 > extradata.len() {
                            break;
                        }
                        let count = u16::from_be_bytes([extradata[i + 1], extradata[i + 2]]);
                        i += 3;
                        for _ in 0..count {
                            if i + 2 > extradata.len() {
                                break;
                            }
                            let len = u16::from_be_bytes([extradata[i], extradata[i + 1]]) as usize;
                            i += 2;
                            if i + len > extradata.len() {
                                i = extradata.len();
                                break;
                            }
                            c.ps.extend_from_slice(&[0, 0, 0, 1]);
                            c.ps.extend_from_slice(&extradata[i..i + len]);
                            i += len;
                        }
                    }
                }
            } else if let Ok(cfg) = h26x::AvcConfig::parse(extradata) {
                c.nal_len = cfg.nal_length_size;
                c.ps = cfg.to_annexb();
            }
        } else if h26x::is_annexb(extradata) {
            for nal in h26x::annexb_nals(extradata) {
                if c.is_param_set(nal[0]) {
                    c.ps.extend_from_slice(&[0, 0, 0, 1]);
                    c.ps.extend_from_slice(nal);
                }
            }
        }
        c
    }

    #[inline]
    fn nal_type(&self, b: u8) -> u8 {
        if self.hevc {
            (b >> 1) & 0x3F
        } else {
            b & 0x1F
        }
    }
    fn is_aud(&self, b: u8) -> bool {
        self.nal_type(b) == if self.hevc { 35 } else { 9 }
    }
    fn is_param_set(&self, b: u8) -> bool {
        let t = self.nal_type(b);
        if self.hevc {
            (32..=34).contains(&t)
        } else {
            t == 7 || t == 8
        }
    }
    fn is_sps(&self, b: u8) -> bool {
        self.nal_type(b) == if self.hevc { 33 } else { 7 }
    }
    fn is_vcl(&self, b: u8) -> bool {
        let t = self.nal_type(b);
        if self.hevc {
            t < 32
        } else {
            (1..=5).contains(&t)
        }
    }
    fn push_aud(&self, out: &mut Vec<u8>) {
        if self.hevc {
            out.extend_from_slice(&[0, 0, 0, 1, 0x46, 0x01, 0x50]);
        } else {
            out.extend_from_slice(&[0, 0, 0, 1, 0x09, 0xF0]);
        }
    }

    /// Length-prefixed NAL units of `data` as `(start, end)` ranges, `None` when malformed.
    fn mp4_nals(&self, data: &[u8], ranges: &mut Vec<(usize, usize)>) -> bool {
        ranges.clear();
        let ls = self.nal_len;
        let mut i = 0;
        while i + ls <= data.len() {
            let mut len = 0usize;
            for b in &data[i..i + ls] {
                len = (len << 8) | *b as usize;
            }
            i += ls;
            if len > data.len() - i {
                return false;
            }
            if len > 0 {
                ranges.push((i, i + len));
            }
            i += len;
        }
        i == data.len() && !ranges.is_empty()
    }

    /// The stream went over to other sets (joined files): those are the ones to repeat.
    fn follow_sets<'a>(&mut self, nals: impl Iterator<Item = &'a [u8]>) {
        let mut sets = Vec::new();
        let mut new = false;
        for nal in nals.filter(|n| self.is_param_set(n[0])) {
            new |= !h26x::annexb_nals(&self.ps).contains(&nal);
            sets.extend_from_slice(&[0, 0, 0, 1]);
            sets.extend_from_slice(nal);
        }
        if new {
            self.ps = sets;
        }
    }

    pub(crate) fn convert(&mut self, data: &[u8], key: bool, out: &mut Vec<u8>, ranges: &mut Vec<(usize, usize)>) {
        out.clear();
        out.reserve(data.len() + self.ps.len() + 16);
        if self.mp4 && self.mp4_nals(data, ranges) {
            // The delimiter comes first (H.264 7.4.1.2.3); MP4 files of x264 streams may have the
            // encoder's own message in front of it.
            if let Some(k) = ranges.iter().position(|r| self.is_aud(data[r.0])).filter(|&k| k > 0) {
                ranges[..=k].rotate_right(1);
            }
            let has_aud = self.is_aud(data[ranges[0].0]);
            let has_sps = ranges.iter().any(|r| self.is_sps(data[r.0]));
            if has_sps {
                self.follow_sets(ranges.iter().map(|r| &data[r.0..r.1]));
            }
            let add_ps = key && !has_sps && !self.ps.is_empty();
            if !self.hevc {
                // As ffmpeg lays it out: the parameter sets stand right in front of the
                // first IDR slice, and only the first unit has a long start code. A message that
                // starts a buffering period needs its set before it, though (H.264 D.2.2).
                let period = ranges.iter().position(|r| {
                    let nal = &data[r.0..r.1];
                    self.nal_type(nal[0]) == 6 && nal.get(1) == Some(&0)
                });
                let mut add_ps = add_ps;
                if !has_aud {
                    self.push_aud(out);
                }
                if add_ps && !ranges.iter().any(|r| self.nal_type(data[r.0]) == 5) {
                    out.extend_from_slice(&self.ps);
                    add_ps = false;
                }
                for (k, r) in ranges.iter().enumerate() {
                    let t = self.nal_type(data[r.0]);
                    let mut long = k == 0 || t == 7 || t == 8;
                    if add_ps && (t == 5 || period == Some(k)) {
                        out.extend_from_slice(&self.ps);
                        (add_ps, long) = (false, false);
                    }
                    if long {
                        out.push(0);
                    }
                    out.extend_from_slice(&[0, 0, 1]);
                    out.extend_from_slice(&data[r.0..r.1]);
                }
                return;
            }
            if !has_aud {
                self.push_aud(out);
                if add_ps {
                    out.extend_from_slice(&self.ps);
                }
            }
            for (k, r) in ranges.iter().enumerate() {
                out.extend_from_slice(&[0, 0, 0, 1]);
                out.extend_from_slice(&data[r.0..r.1]);
                if k == 0 && has_aud && add_ps {
                    out.extend_from_slice(&self.ps);
                }
            }
            return;
        }
        if !h26x::is_annexb(data) {
            // Unknown layout: pass through untouched.
            out.extend_from_slice(data);
            return;
        }
        // Annex B: look at the NAL units up to the first slice.
        let first = es::find_start_code(data, 0).unwrap_or(0);
        let has_aud = data.get(first + 3).is_some_and(|&b| self.is_aud(b));
        let mut has_sps = false;
        let mut second = None;
        if key && !self.ps.is_empty() {
            let mut from = first;
            let mut n = 0;
            while let Some(i) = es::find_start_code(data, from) {
                from = i + 3;
                let Some(&b) = data.get(i + 3) else { break };
                if n == 1 {
                    second = Some(if i > 0 && data[i - 1] == 0 { i - 1 } else { i });
                }
                n += 1;
                if self.is_sps(b) {
                    has_sps = true;
                    break;
                }
                if self.is_vcl(b) {
                    break;
                }
            }
        }
        if has_sps {
            self.follow_sets(h26x::annexb_nals(data).into_iter());
        }
        let add_ps = key && !has_sps && !self.ps.is_empty();
        if !has_aud {
            self.push_aud(out);
            if add_ps {
                out.extend_from_slice(&self.ps);
            }
            out.extend_from_slice(data);
        } else if add_ps {
            let cut = second.unwrap_or(data.len());
            out.extend_from_slice(&data[..cut]);
            out.extend_from_slice(&self.ps);
            out.extend_from_slice(&data[cut..]);
        } else {
            out.extend_from_slice(data);
        }
    }
}

// ---------------------------------------------------------------------------------
// The writer
// ---------------------------------------------------------------------------------

struct MuxStream {
    pid: u16,
    codec: CodecId,
    media: MediaType,
    stream_id: u8,
    cc: u8,
    time_base: fffmpeg_core::Rational,
    conv: Option<NalConv>,
    /// AAC: (object type, sample rate index, channel configuration).
    adts: Option<(u8, u8, u8)>,
    /// The channels of AAC with channel configuration 0, for its first frame.
    pce: Option<h26x::AacPce>,
    /// Aggregated audio frames waiting to be written as one PES packet.
    payload: Vec<u8>,
    payload_pts: Option<i64>,
    payload_dts: i64,
    payload_key: bool,
    opus_samples: u32,
    opus_trim: u16,
    last_dts: Option<i64>,
    discontinuity: bool,
}

/// Transport stream packetiser writing into any [`Output`] (shared by the `mpegts`,
/// `hls` and `segment` muxers).
pub struct TsWriter {
    streams: Vec<MuxStream>,
    obuf: Vec<u8>,
    scratch: Vec<u8>,
    ranges: Vec<(usize, usize)>,
    pat: Vec<u8>,
    pmt: Vec<u8>,
    sdt: Vec<u8>,
    pat_cc: u8,
    pmt_cc: u8,
    sdt_cc: u8,
    pmt_pid: u16,
    pcr_stream: usize,
    pat_period: i64,
    sdt_period: i64,
    /// Minimum PCR distance in 27 MHz ticks.
    pcr_period: i64,
    last_pat: Option<i64>,
    last_sdt: Option<i64>,
    last_pcr: Option<i64>,
    /// Added to every timestamp; fixed by the first packet.
    offset: Option<i64>,
    base_offset: i64,
    /// PCR runs this far (90 kHz) behind the DTS.
    delay: i64,
    copyts: bool,
    tables_at_keyframes: bool,
    pes_payload_size: usize,
    max_audio_delay: i64,
    // constant bit rate
    muxrate: u64,
    packets: u64,
    first_pcr: Option<i64>,
}

impl TsWriter {
    pub fn new(streams: &[Stream], metadata: &Metadata, opts: &Options) -> Result<TsWriter> {
        if streams.is_empty() {
            return Err(Error::arg("mpegts: no streams to mux"));
        }
        let service_id = int_opt(opts, "mpegts_service_id", 1)?;
        let pmt_pid = int_opt(opts, "mpegts_pmt_start_pid", 0x1000)?;
        let start_pid = int_opt(opts, "mpegts_start_pid", 0x100)?;
        let tsid = int_opt(opts, "mpegts_transport_stream_id", 1)?;
        let onid = int_opt(opts, "mpegts_original_network_id", 0xFF01)?;
        if !(1..=0xFFFF).contains(&service_id) {
            return Err(Error::arg("mpegts_service_id must be in 1..65535"));
        }
        if !(0x20..0x1FFF).contains(&pmt_pid) {
            return Err(Error::arg("mpegts_pmt_start_pid must be in 0x20..0x1ffe"));
        }
        if !(0x20..0x1FFF).contains(&start_pid) || start_pid + streams.len() as i64 > 0x1FFF {
            return Err(Error::arg("mpegts_start_pid must be in 0x20..0x1ffe"));
        }
        let pat_period = (float_opt(opts, "pat_period", 0.1)? * 90000.0).clamp(0.0, 3.6e9) as i64;
        let sdt_period = (float_opt(opts, "sdt_period", 0.5)? * 90000.0).clamp(0.0, 3.6e9) as i64;
        let pcr_ms = int_opt(opts, "pcr_period", -1)?;
        let muxdelay = float_opt(opts, "muxdelay", 0.7)?.clamp(0.0, 10.0);
        let delay = (muxdelay * 90000.0).round() as i64;
        let copyts = opts.get_bool("mpegts_copyts", false);
        let flags = opts.get("mpegts_flags").unwrap_or("");
        let has_flag = |f: &str| flags.split(['+', '|', ',']).any(|x| x.trim() == f);
        let muxrate = match opts.get("muxrate") {
            None => 0,
            Some(v) => fffmpeg_core::options::parse_size(v)
                .ok_or_else(|| Error::arg(format!("invalid value '{v}' for option 'muxrate'")))?,
        };
        let pes_payload_size = int_opt(opts, "pes_payload_size", 2930)?.clamp(0, 65000) as usize;

        let mut out = Vec::with_capacity(streams.len());
        let mut pmt = Pmt { program: service_id as u16, ..Default::default() };
        let mut next_pid = start_pid as u16;
        for st in streams {
            let p = &st.params;
            let mut desc = Vec::new();
            let lang = st.language().unwrap_or("");
            let lang3: Option<[u8; 3]> = {
                let first = lang.split(',').next().unwrap_or("").trim();
                (first.len() == 3 && first.is_ascii()).then(|| {
                    let b = first.as_bytes();
                    [b[0], b[1], b[2]]
                })
            };
            let push_lang = |desc: &mut Vec<u8>| {
                if let Some(l) = lang3 {
                    desc.extend_from_slice(&[0x0A, 4, l[0], l[1], l[2], 0]);
                }
            };
            let mut conv = None;
            let mut adts = None;
            let (stream_type, stream_id) = match p.codec_id {
                CodecId::H264 => {
                    conv = Some(NalConv::new(p.codec_id, &p.extradata));
                    (0x1B, 0xE0)
                }
                CodecId::Hevc => {
                    conv = Some(NalConv::new(p.codec_id, &p.extradata));
                    desc.extend_from_slice(&[0x05, 4, b'H', b'E', b'V', b'C']);
                    (0x24, 0xE0)
                }
                CodecId::Vvc => (0x33, 0xE0),
                CodecId::Mpeg1Video => (0x01, 0xE0),
                CodecId::Mpeg2Video => (0x02, 0xE0),
                CodecId::Mpeg4 => (0x10, 0xE0),
                CodecId::Mp1 | CodecId::Mp2 | CodecId::Mp3 => {
                    push_lang(&mut desc);
                    (if p.sample_rate != 0 && p.sample_rate < 32000 { 0x04 } else { 0x03 }, 0xC0)
                }
                CodecId::Aac => {
                    if !p.extradata.is_empty() {
                        let (ot, rate, _) = h26x::aac_parse_asc(&p.extradata)
                            .map_err(|_| Error::invalid("mpegts: invalid AAC AudioSpecificConfig"))?;
                        let sri = h26x::AAC_SAMPLE_RATES.iter().position(|&r| r == rate).ok_or_else(|| {
                            Error::unsupported(format!("mpegts: AAC sample rate {rate} cannot be signalled in ADTS"))
                        })?;
                        // The channel configuration field itself (7 = 7.1).
                        let mut r = fffmpeg_core::bits::BitReader::new(&p.extradata);
                        let chan = (|| -> Result<u32> {
                            if r.read(5)? == 31 {
                                r.skip(6);
                            }
                            if r.read(4)? == 15 {
                                r.skip(24);
                            }
                            r.read(4)
                        })()
                        .unwrap_or(2) as u8;
                        // Explicit SBR / PS signalling wraps an AAC-LC core.
                        let ot = if matches!(ot, 5 | 29) { 2 } else { ot };
                        if !(1..=4).contains(&ot) {
                            return Err(Error::unsupported(format!(
                                "mpegts: AAC object type {ot} cannot be carried in ADTS"
                            )));
                        }
                        adts = Some((ot, sri as u8, chan & 7));
                    }
                    push_lang(&mut desc);
                    (0x0F, 0xC0)
                }
                CodecId::Ac3 => {
                    desc.extend_from_slice(&[0x05, 4, b'A', b'C', b'-', b'3']);
                    push_lang(&mut desc);
                    (0x81, 0xBD)
                }
                CodecId::Eac3 => {
                    desc.extend_from_slice(&[0x05, 4, b'E', b'A', b'C', b'3']);
                    push_lang(&mut desc);
                    (0x87, 0xBD)
                }
                CodecId::Dts => {
                    desc.extend_from_slice(&[0x05, 4, b'D', b'T', b'S', b'1']);
                    push_lang(&mut desc);
                    (0x82, 0xBD)
                }
                CodecId::Opus => {
                    let ch = p.channels.clamp(1, 8) as u8;
                    desc.extend_from_slice(&[0x05, 4, b'O', b'p', b'u', b's', 0x7F, 2, 0x80, ch]);
                    push_lang(&mut desc);
                    (0x06, 0xBD)
                }
                CodecId::DvbSubtitle => {
                    let l = lang3.unwrap_or(*b"und");
                    let e = &p.extradata;
                    let (comp, anc) = if e.len() >= 4 { ([e[0], e[1]], [e[2], e[3]]) } else { ([0, 1], [0, 1]) };
                    let ty = if e.len() >= 5 { e[4] } else { 0x10 };
                    desc.extend_from_slice(&[0x59, 8, l[0], l[1], l[2], ty, comp[0], comp[1], anc[0], anc[1]]);
                    (0x06, 0xBD)
                }
                CodecId::HdmvPgs => {
                    push_lang(&mut desc);
                    (0x90, 0xBD)
                }
                CodecId::BinData => (0x06, 0xBD),
                other => {
                    // stored all the same, as by ffmpeg; few readers will know what it is
                    fffmpeg_core::flog::warning(
                        "mpegts",
                        &format!(
                            "Stream {}, codec {other}, is muxed as a private data stream and may not be recognized upon reading.",
                            st.index
                        ),
                    );
                    (0x06, if p.media_type == MediaType::Video { 0xE0 } else { 0xBD })
                }
            };
            // Opus pre-skip goes into the first control header.
            let mut opus_trim = 0;
            if p.codec_id == CodecId::Opus {
                if p.extradata.len() >= 12 && p.extradata.starts_with(b"OpusHead") {
                    opus_trim = u16::from_le_bytes([p.extradata[10], p.extradata[11]]);
                } else if p.initial_padding > 0 {
                    opus_trim = p.initial_padding.min(u16::MAX as u32) as u16;
                }
            }
            pmt.streams.push(PmtStream { stream_type, pid: next_pid, descriptors: desc });
            out.push(MuxStream {
                pid: next_pid,
                codec: p.codec_id,
                media: p.media_type,
                stream_id,
                cc: 0,
                time_base: st.time_base,
                conv,
                adts,
                pce: (p.codec_id == CodecId::Aac).then(|| h26x::AacPce::of_config(&p.extradata)).flatten(),
                payload: Vec::new(),
                payload_pts: None,
                payload_dts: 0,
                payload_key: false,
                opus_samples: 0,
                opus_trim,
                last_dts: None,
                discontinuity: has_flag("initial_discontinuity"),
            });
            next_pid += 1;
        }
        if out.iter().any(|s| s.pid == pmt_pid as u16) {
            return Err(Error::arg("mpegts: the PMT PID collides with an elementary stream PID"));
        }
        let pcr_stream = out
            .iter()
            .position(|s| s.media == MediaType::Video)
            .or_else(|| out.iter().position(|s| s.media == MediaType::Audio))
            .unwrap_or(0);
        pmt.pcr_pid = out[pcr_stream].pid;
        // Without a period of its own the clock is sent with as many whole frames in
        // between as fit into 100 ms; at a constant bit rate every 20 ms.
        let pcr_period = if pcr_ms >= 0 {
            pcr_ms.min(100_000) * 27_000
        } else if muxrate > 1 {
            20 * 27_000
        } else {
            let p = &streams[pcr_stream].params;
            let (num, den) = if p.is_video() {
                (p.frame_rate.den, p.frame_rate.num)
            } else {
                (p.frame_size as i64, p.sample_rate as i64)
            };
            let frame = if num > 0 && den > 0 { num as i128 * 27_000_000 / den as i128 } else { 0 };
            if frame > 0 && frame <= 2_700_000 {
                (frame * (2_700_000 / frame)) as i64
            } else {
                1
            }
        };
        let name = metadata.get_ci("service_name").or_else(|| metadata.get_ci("title")).unwrap_or("Service01");
        let provider = metadata.get_ci("service_provider").unwrap_or("FFFmpeg");
        Ok(TsWriter {
            streams: out,
            obuf: Vec::with_capacity(64 * 1024),
            scratch: Vec::new(),
            ranges: Vec::new(),
            pat: psi::make_pat(tsid as u16, 0, &[(service_id as u16, pmt_pid as u16)]),
            pmt: psi::make_pmt(&pmt),
            sdt: psi::make_sdt(tsid as u16, onid as u16, service_id as u16, provider, name),
            pat_cc: 0,
            pmt_cc: 0,
            sdt_cc: 0,
            pmt_pid: pmt_pid as u16,
            pcr_stream,
            pat_period,
            sdt_period,
            pcr_period,
            last_pat: None,
            last_sdt: None,
            last_pcr: None,
            offset: None,
            base_offset: if copyts { 0 } else { 2 * delay },
            delay,
            copyts,
            tables_at_keyframes: !has_flag("no_pat_pmt_at_keyframes"),
            pes_payload_size,
            // ffmpeg flushes audio after half the mux delay (0.35 s by default).
            max_audio_delay: (delay / 2).max(1),
            muxrate,
            packets: 0,
            first_pcr: None,
        })
    }

    /// Where time zero is on the clock of the stream (90 kHz), once a packet has gone out.
    pub fn zero(&self) -> Option<i64> {
        self.offset
    }

    /// Make the next packet start with PAT / PMT / SDT (new HLS segment).
    pub fn request_tables(&mut self) {
        self.last_pat = None;
        self.last_sdt = None;
    }

    /// The timestamp offset (90 kHz) applied to packets, once known.
    pub fn ts_offset(&self) -> Option<i64> {
        self.offset
    }

    // ---- low level packet writing ----

    fn push_section(obuf: &mut Vec<u8>, pid: u16, cc: &mut u8, section: &[u8]) -> u64 {
        let mut first = true;
        let mut rest = section;
        let mut n = 0;
        while first || !rest.is_empty() {
            let start = obuf.len();
            obuf.push(0x47);
            obuf.push(if first { 0x40 } else { 0 } | (pid >> 8) as u8);
            obuf.push(pid as u8);
            obuf.push(0x10 | *cc);
            *cc = (*cc + 1) & 0x0F;
            if first {
                obuf.push(0);
            }
            let room = TS_SIZE - (obuf.len() - start);
            let take = room.min(rest.len());
            obuf.extend_from_slice(&rest[..take]);
            rest = &rest[take..];
            obuf.resize(start + TS_SIZE, 0xFF);
            first = false;
            n += 1;
        }
        n
    }

    fn push_tables(&mut self, dts: i64, key_video: bool) {
        let due = |last: Option<i64>, period: i64| last.is_none_or(|l| dts - l >= period || dts < l - 10 * 90000);
        let at_key = key_video && self.tables_at_keyframes && self.last_pat.is_some_and(|l| dts - l >= 2250);
        if due(self.last_sdt, self.sdt_period) {
            self.last_sdt = Some(dts);
            self.packets += Self::push_section(&mut self.obuf, psi::PID_SDT, &mut self.sdt_cc, &self.sdt);
        }
        if due(self.last_pat, self.pat_period) || at_key {
            self.last_pat = Some(dts);
            self.packets += Self::push_section(&mut self.obuf, psi::PID_PAT, &mut self.pat_cc, &self.pat);
            self.packets += Self::push_section(&mut self.obuf, self.pmt_pid, &mut self.pmt_cc, &self.pmt);
        }
    }

    fn put_pcr(dst: &mut Vec<u8>, pcr: i64) {
        let base = (pcr / PCR_PER_TICK) & WRAP_MASK;
        let ext = pcr % PCR_PER_TICK;
        dst.push((base >> 25) as u8);
        dst.push((base >> 17) as u8);
        dst.push((base >> 9) as u8);
        dst.push((base >> 1) as u8);
        dst.push((((base & 1) << 7) as u8) | 0x7E | ((ext >> 8) as u8 & 1));
        dst.push(ext as u8);
    }

    /// Position based clock for constant bit rate output (27 MHz).
    fn cbr_pcr(&self) -> i64 {
        let first = self.first_pcr.unwrap_or(0);
        first + (self.packets as i128 * (TS_SIZE as i128 * 8 * 27_000_000) / self.muxrate.max(1) as i128) as i64
    }

    fn push_null(&mut self) {
        self.obuf.extend_from_slice(&[0x47, 0x1F, 0xFF, 0x10]);
        self.obuf.resize(self.obuf.len() + 184, 0xFF);
        self.packets += 1;
    }

    fn pcr_only(obuf: &mut Vec<u8>, pid: u16, next_cc: u8, pcr: i64) {
        let start = obuf.len();
        // Without payload the continuity counter does not advance.
        obuf.extend_from_slice(&[
            0x47,
            (pid >> 8) as u8,
            pid as u8,
            0x20 | (next_cc.wrapping_sub(1) & 0x0F),
            183,
            0x10,
        ]);
        Self::put_pcr(obuf, pcr.max(0));
        obuf.resize(start + TS_SIZE, 0xFF);
    }

    /// A packet on the PCR PID that only carries a PCR.
    fn push_pcr_only(&mut self, pcr: i64) {
        let s = &self.streams[self.pcr_stream];
        Self::pcr_only(&mut self.obuf, s.pid, s.cc, pcr);
        self.last_pcr = Some(pcr);
        self.packets += 1;
    }

    /// Constant bit rate: emit PCR / null packets until the stream clock reaches `until`.
    fn cbr_fill(&mut self, until: i64) {
        // A gap this long is a discontinuity, not something to pad through.
        if until - self.cbr_pcr() > 10 * 27_000_000 {
            let behind = until - self.cbr_pcr();
            self.first_pcr = Some(self.first_pcr.unwrap_or(0) + behind);
        }
        loop {
            let now = self.cbr_pcr();
            if self.last_pcr.is_none_or(|l| now - l >= self.pcr_period) {
                self.push_pcr_only(now);
                continue;
            }
            if now >= until {
                break;
            }
            self.push_null();
        }
    }

    /// Packetise one PES packet into `self.obuf`.
    fn push_pes(&mut self, idx: usize, data: &[u8], pts: Option<i64>, dts: i64, key: bool) {
        let is_video = self.streams[idx].media == MediaType::Video;
        let cbr = self.muxrate > 0;
        if cbr && self.first_pcr.is_none() {
            self.first_pcr = Some(((dts - self.delay) * PCR_PER_TICK).max(0));
        }
        self.push_tables(dts, key && is_video);
        if cbr {
            self.cbr_fill((dts - self.delay) * PCR_PER_TICK);
        }

        // PES header
        let mut hdr = [0u8; 19];
        let stream_id = self.streams[idx].stream_id;
        let ts_bytes = |t: i64, prefix: u8| -> [u8; 5] {
            let t = t & WRAP_MASK;
            [
                (prefix << 4) | (((t >> 30) & 7) as u8) << 1 | 1,
                (t >> 22) as u8,
                ((((t >> 15) & 0x7F) as u8) << 1) | 1,
                (t >> 7) as u8,
                (((t & 0x7F) as u8) << 1) | 1,
            ]
        };
        let (flags, hl) = match pts {
            Some(p) if p != dts => (0xC0u8, 10usize),
            Some(_) => (0x80, 5),
            None => (0x00, 0),
        };
        hdr[2] = 1;
        hdr[3] = stream_id;
        let pes_len = 3 + hl + data.len();
        let len_field = if is_video || pes_len > 0xFFFF { 0 } else { pes_len };
        hdr[4] = (len_field >> 8) as u8;
        hdr[5] = len_field as u8;
        hdr[6] = 0x80;
        hdr[7] = flags;
        hdr[8] = hl as u8;
        if let Some(p) = pts {
            if p != dts {
                hdr[9..14].copy_from_slice(&ts_bytes(p, 3));
                hdr[14..19].copy_from_slice(&ts_bytes(dts, 1));
            } else {
                hdr[9..14].copy_from_slice(&ts_bytes(p, 2));
            }
        }
        let hdr = &hdr[..9 + hl];

        // PCR for this PES?
        let mut pcr = None;
        if idx == self.pcr_stream {
            let now = if cbr { self.cbr_pcr() } else { (dts - self.delay) * PCR_PER_TICK };
            let due = match self.last_pcr {
                None => true,
                Some(l) => now - l >= self.pcr_period,
            };
            if due {
                pcr = Some(now);
                // on the grid of the period, so that rounded timestamps do not skip a beat
                self.last_pcr = Some(match self.last_pcr {
                    Some(l) if !cbr => (now - self.pcr_period).max(l + self.pcr_period),
                    _ => now,
                });
            } else if key && !cbr && self.streams[idx].media == MediaType::Video {
                // a place to start reading has a clock of its own
                pcr = Some(now);
            }
        }

        let pid = self.streams[idx].pid;
        let mut cc = self.streams[idx].cc;
        let mut discontinuity = std::mem::take(&mut self.streams[idx].discontinuity);
        let (pcr_pid, other_cc) = (self.streams[self.pcr_stream].pid, self.streams[self.pcr_stream].cc);
        let mut first = true;
        let mut hdr_left = hdr;
        let mut rest = data;
        self.obuf.reserve(((hdr.len() + data.len()) / 184 + 2) * TS_SIZE);
        while !hdr_left.is_empty() || !rest.is_empty() {
            let start = self.obuf.len();
            let remaining = hdr_left.len() + rest.len();
            // Adaptation field content (after its length byte).
            let mut af_flags = 0u8;
            let mut af_body = 0usize;
            if first {
                if key && pts.is_some() {
                    af_flags |= 0x40;
                }
                if discontinuity {
                    af_flags |= 0x80;
                    discontinuity = false;
                }
                if pcr.is_some() {
                    af_flags |= 0x10;
                    af_body = 7;
                } else if af_flags != 0 {
                    af_body = 1;
                }
            }
            let mut af_total = if af_body > 0 { 1 + af_body } else { 0 };
            let mut stuffing = 0;
            if remaining < 184 - af_total {
                let pad = 184 - af_total - remaining;
                if af_total == 0 {
                    af_total = pad;
                    if pad >= 2 {
                        af_body = 1;
                        stuffing = pad - 2;
                    }
                } else {
                    stuffing = pad;
                    af_total += pad;
                }
            }
            self.obuf.push(0x47);
            self.obuf.push(if first { 0x40 } else { 0 } | (pid >> 8) as u8);
            self.obuf.push(pid as u8);
            self.obuf.push(if af_total > 0 { 0x30 } else { 0x10 } | cc);
            cc = (cc + 1) & 0x0F;
            if af_total > 0 {
                self.obuf.push((af_total - 1) as u8);
                if af_body > 0 {
                    self.obuf.push(af_flags);
                    if af_flags & 0x10 != 0 {
                        Self::put_pcr(&mut self.obuf, pcr.unwrap_or(0).max(0));
                    }
                    let n = self.obuf.len();
                    self.obuf.resize(n + stuffing, 0xFF);
                }
            }
            let mut room = TS_SIZE - (self.obuf.len() - start);
            if !hdr_left.is_empty() {
                let take = room.min(hdr_left.len());
                self.obuf.extend_from_slice(&hdr_left[..take]);
                hdr_left = &hdr_left[take..];
                room -= take;
            }
            let take = room.min(rest.len());
            self.obuf.extend_from_slice(&rest[..take]);
            rest = &rest[take..];
            debug_assert_eq!(self.obuf.len() - start, TS_SIZE);
            first = false;
            self.packets += 1;
            if cbr && (idx != self.pcr_stream || !rest.is_empty()) {
                // Keep the PCR interval inside long PES packets.
                let now = self.cbr_pcr();
                if self.last_pcr.is_none_or(|l| now - l >= self.pcr_period) {
                    let next_cc = if idx == self.pcr_stream { cc } else { other_cc };
                    Self::pcr_only(&mut self.obuf, pcr_pid, next_cc, now);
                    self.last_pcr = Some(now);
                    self.packets += 1;
                }
            }
        }
        self.streams[idx].cc = cc;
    }

    fn drain(&mut self, out: &mut Output) -> Result<()> {
        if !self.obuf.is_empty() {
            out.write(&self.obuf)?;
            self.obuf.clear();
        }
        Ok(())
    }

    fn flush_stream(&mut self, idx: usize, out: &mut Output) -> Result<()> {
        if self.streams[idx].payload.is_empty() {
            return Ok(());
        }
        let payload = std::mem::take(&mut self.streams[idx].payload);
        let (pts, dts, key) = {
            let s = &self.streams[idx];
            (s.payload_pts, s.payload_dts, s.payload_key)
        };
        self.push_pes(idx, &payload, pts, dts, key);
        let s = &mut self.streams[idx];
        s.payload = payload;
        s.payload.clear();
        s.opus_samples = 0;
        self.drain(out)
    }

    /// Write out all buffered audio (before closing a segment or the file).
    pub fn flush(&mut self, out: &mut Output) -> Result<()> {
        for i in 0..self.streams.len() {
            self.flush_stream(i, out)?;
        }
        Ok(())
    }

    pub fn write_packet(&mut self, pkt: &Packet, out: &mut Output) -> Result<()> {
        let idx = pkt.stream_index;
        if idx >= self.streams.len() {
            return Err(Error::arg(format!("mpegts: packet for unknown stream {idx}")));
        }
        if pkt.data.is_empty() {
            return Ok(());
        }
        // Timestamps in 90 kHz.
        let tb =
            if pkt.time_base.den != 0 && pkt.time_base.num != 0 { pkt.time_base } else { self.streams[idx].time_base };
        let conv = |t: i64| rescale(t, tb, TS_TIME_BASE);
        let pts = pkt.pts.map(conv);
        let raw_dts = pkt.dts.map(conv).or(pts);
        let offset = match self.offset {
            Some(o) => o,
            None => {
                // Like ffmpeg: start at 2 * muxdelay, and never below it.
                let first = raw_dts.unwrap_or(0);
                let o = self.base_offset + if !self.copyts && first < 0 { -first } else { 0 };
                self.offset = Some(o);
                o
            }
        };
        let pts = pts.map(|p| p + offset);
        let dts = match raw_dts {
            Some(d) => d + offset,
            // No timestamps at all: continue after the previous packet of the stream.
            None => self.streams[idx].last_dts.map_or(offset, |d| d + rescale(pkt.duration, tb, TS_TIME_BASE)),
        };
        self.streams[idx].last_dts = Some(dts);

        let st = &self.streams[idx];
        let codec = st.codec;
        if st.media != MediaType::Audio {
            // Video, subtitles and data: one PES packet each.
            if let Some(c) = &mut self.streams[idx].conv {
                let mut scratch = std::mem::take(&mut self.scratch);
                let mut ranges = std::mem::take(&mut self.ranges);
                c.convert(&pkt.data, pkt.key, &mut scratch, &mut ranges);
                self.push_pes(idx, &scratch, pts, dts, pkt.key);
                self.scratch = scratch;
                self.ranges = ranges;
            } else {
                self.push_pes(idx, &pkt.data, pts, dts, pkt.key);
            }
            return self.drain(out);
        }

        // Audio: aggregate several frames into one PES packet.
        let mut frame_extra = 0usize;
        let mut opus_samples = 0;
        match codec {
            CodecId::Aac if st.adts.is_some() && !es::is_adts_frame(&pkt.data) => {
                if pkt.data.len() + 7 > 0x1FFF {
                    return Err(Error::invalid("mpegts: AAC frame too large for ADTS"));
                }
                frame_extra = 7;
            }
            CodecId::Opus => {
                opus_samples = es::opus_packet_samples(&pkt.data);
                frame_extra = 2 + pkt.data.len() / 255 + 1 + 2;
            }
            _ => {}
        }
        let size = pkt.data.len() + frame_extra;
        let pending = st.payload.len();
        if pending > 0
            && (pending + size > self.pes_payload_size
                || dts - st.payload_dts >= self.max_audio_delay
                || dts < st.payload_dts
                // (like ffmpeg: a PES packet stays below 120 ms of Opus, i.e. five 20 ms frames)
                || (codec == CodecId::Opus && st.opus_samples + opus_samples >= 5760))
        {
            self.flush_stream(idx, out)?;
        }
        let st = &mut self.streams[idx];
        if st.payload.is_empty() {
            st.payload_pts = pts.or(Some(dts));
            st.payload_dts = dts;
            st.payload_key = true;
        }
        match codec {
            CodecId::Aac => {
                if let Some((ot, sri, ch)) = st.adts.filter(|_| !es::is_adts_frame(&pkt.data)) {
                    let pce = st.pce.take().filter(|_| h26x::AacPce::of_frame(&pkt.data).is_none());
                    let pce = pce.map_or(Vec::new(), |p| p.frame_start());
                    st.payload.extend_from_slice(&es::make_adts(ot, sri, ch, pce.len() + pkt.data.len()));
                    st.payload.extend_from_slice(&pce);
                }
                st.payload.extend_from_slice(&pkt.data);
            }
            CodecId::Opus => {
                // opus_control_header (ETSI TS 103 491 / "Opus in MPEG-TS")
                let trim = std::mem::take(&mut st.opus_trim);
                st.payload.push(0x7F);
                // (in the unit of the format: 48 kHz)
                let end_trim = pkt.discard_padding.min(u16::MAX as u32) as u16;
                st.payload.push(0xE0 | if trim > 0 { 0x10 } else { 0 } | if end_trim > 0 { 0x08 } else { 0 });
                let mut n = pkt.data.len();
                while n >= 255 {
                    st.payload.push(0xFF);
                    n -= 255;
                }
                st.payload.push(n as u8);
                if trim > 0 {
                    st.payload.extend_from_slice(&trim.to_be_bytes());
                }
                if end_trim > 0 {
                    st.payload.extend_from_slice(&end_trim.to_be_bytes());
                }
                st.payload.extend_from_slice(&pkt.data);
                st.opus_samples += opus_samples;
            }
            _ => st.payload.extend_from_slice(&pkt.data),
        }
        if st.payload.len() > self.pes_payload_size {
            self.flush_stream(idx, out)?;
        }
        Ok(())
    }

    /// Flush everything; the stream ends here.
    pub fn finish(&mut self, out: &mut Output) -> Result<()> {
        self.flush(out)?;
        out.flush()
    }
}

// ---------------------------------------------------------------------------------
// The `mpegts` muxer
// ---------------------------------------------------------------------------------

pub struct TsMuxer {
    out: Output,
    opts: Options,
    writer: Option<TsWriter>,
}

pub fn create(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    Ok(Box::new(TsMuxer { out, opts: opts.clone(), writer: None }))
}

impl Muxer for TsMuxer {
    fn time_base(&self, _stream: usize) -> Option<fffmpeg_core::Rational> {
        Some(fffmpeg_core::Rational::new(1, 90_000))
    }
    fn write_header(&mut self, streams: &[Stream], metadata: &Metadata) -> Result<()> {
        self.writer = Some(TsWriter::new(streams, metadata, &self.opts)?);
        Ok(())
    }
    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        let w = self.writer.as_mut().ok_or_else(|| Error::arg("mpegts: write_packet before write_header"))?;
        w.write_packet(packet, &mut self.out)
    }
    fn write_trailer(&mut self) -> Result<()> {
        let w = self.writer.as_mut().ok_or_else(|| Error::arg("mpegts: write_trailer before write_header"))?;
        w.finish(&mut self.out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nal_conversion() {
        let sps = [0x67u8, 0x64, 0, 0x0D, 0xAC];
        let pps = [0x68u8, 0xEE, 0x3C, 0x80];
        let cfg = h26x::AvcConfig {
            profile: 100,
            compat: 0,
            level: 13,
            nal_length_size: 4,
            sps: vec![sps.to_vec()],
            pps: vec![pps.to_vec()],
        };
        let mut c = NalConv::new(CodecId::H264, &cfg.to_avcc());
        assert!(c.mp4);
        let idr = [0x65u8, 0x88, 0x84, 0x21];
        let mut au = Vec::new();
        au.extend_from_slice(&(idr.len() as u32).to_be_bytes());
        au.extend_from_slice(&idr);
        let (mut out, mut ranges) = (Vec::new(), Vec::new());
        c.convert(&au, true, &mut out, &mut ranges);
        let nals = h26x::annexb_nals(&out);
        assert_eq!(nals, vec![&[0x09u8, 0xF0][..], &sps[..], &pps[..], &idr[..]]);
        // Non-key frames only get the delimiter.
        c.convert(&au, false, &mut out, &mut ranges);
        assert_eq!(h26x::annexb_nals(&out).len(), 2);
        // A delimiter behind another unit goes to the front, and a buffering period has its set.
        let mut late = Vec::new();
        for nal in [&[0x06u8, 5, 1, 0, 0x80][..], &[0x09, 0x10], &[0x06, 0, 1, 0x80, 0x80], &idr] {
            late.extend_from_slice(&(nal.len() as u32).to_be_bytes());
            late.extend_from_slice(nal);
        }
        let mut odd = Vec::new();
        c.convert(&late, true, &mut odd, &mut ranges);
        let kinds: Vec<_> = h26x::annexb_nals(&odd).iter().map(|n| (n[0] & 31, n[1])).collect();
        assert_eq!(kinds, [(9, 0x10), (6, 5), (7, 0x64), (8, 0xEE), (6, 0), (5, 0x88)]);
        // Annex B input that already has everything is passed through unchanged.
        let complete = out.clone();
        let mut b = NalConv::new(CodecId::H264, &cfg.to_annexb());
        b.convert(&complete, false, &mut out, &mut ranges);
        assert_eq!(out, complete);
        // Annex B keyframe with a delimiter but without parameter sets.
        b.convert(&complete, true, &mut out, &mut ranges);
        assert_eq!(h26x::annexb_nals(&out), vec![&[0x09u8, 0xF0][..], &sps[..], &pps[..], &idr[..]]);
    }

    #[test]
    fn unsupported_codec_is_private_data() {
        let st = Stream::new(0, fffmpeg_core::CodecParameters::new(CodecId::Vp9), TS_TIME_BASE);
        // like ffmpeg: what MPEG-TS has no stream type for goes in as private data
        assert!(TsWriter::new(&[st], &Metadata::new(), &Options::new()).is_ok());
    }
}
