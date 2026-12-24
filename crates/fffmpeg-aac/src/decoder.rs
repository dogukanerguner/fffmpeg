//! AAC-LC decoder (ISO/IEC 14496-3 subpart 4): raw_data_block parsing with SCE, CPE,
//! LFE, CCE (parsed, coupling not applied), DSE, PCE and FIL elements; section,
//! scalefactor and spectral decoding; pulse data, M/S, intensity stereo, perceptual
//! noise substitution, TNS; IMDCT with block switching and sine / KBD windows.
//!
//! Packets are raw AAC frames (AudioSpecificConfig in `extradata`) or ADTS frames.
//! HE-AAC (SBR / PS), Main, SSR, LTP and 960-sample framing are reported as
//! `Unsupported`.

use crate::adts::parse_adts;
use crate::mdct::{kbd_window, sine_window, Mdct};
use crate::tables::{SWB_LONG, SWB_SHORT};
use crate::vlc::{decode_tables, DecodeTables};
use fffmpeg_core::bits::BitReader;
use fffmpeg_core::h26x::AAC_SAMPLE_RATES;
use fffmpeg_core::{
    rescale, AudioData, AudioFrame, CodecParameters, Decoder, Error, Frame, Options, Packet, Rational, Result,
};
use std::collections::VecDeque;
use std::sync::OnceLock;

const FRAME: usize = 1024;
const SEQ_START: u8 = 1;
const SEQ_SHORT: u8 = 2;
const SEQ_STOP: u8 = 3;

const ZERO_HCB: u8 = 0;
const ESC_HCB: u8 = 11;
const NOISE_HCB: u8 = 13;
const INTENSITY_HCB2: u8 = 14;
const INTENSITY_HCB: u8 = 15;

const ID_SCE: u32 = 0;
const ID_CPE: u32 = 1;
const ID_CCE: u32 = 2;
const ID_LFE: u32 = 3;
const ID_DSE: u32 = 4;
const ID_PCE: u32 = 5;
const ID_END: u32 = 7;

const EXT_SBR_DATA: u32 = 0xd;
const EXT_SBR_DATA_CRC: u32 = 0xe;

/// Highest scalefactor band TNS may touch, by sampling frequency index (AAC-LC).
const TNS_MAX_BANDS_LONG: [usize; 13] = [31, 31, 34, 40, 42, 51, 46, 46, 42, 42, 42, 39, 39];
const TNS_MAX_BANDS_SHORT: [usize; 13] = [9, 9, 10, 14, 14, 14, 14, 14, 14, 14, 14, 14, 14];
const TNS_MAX_ORDER_LONG: usize = 12;
const TNS_MAX_ORDER_SHORT: usize = 7;

struct Dequant {
    /// `q^(4/3)` for q in 0..8192.
    pow43: Vec<f32>,
    /// `2^(n/4)` for n in -200..=200 (index n + 200).
    pow2: Vec<f32>,
}

fn dequant() -> &'static Dequant {
    static T: OnceLock<Dequant> = OnceLock::new();
    T.get_or_init(|| Dequant {
        pow43: (0..8192).map(|q| (q as f64).powf(4.0 / 3.0) as f32).collect(),
        pow2: (-200..=200).map(|n| 2f64.powf(n as f64 / 4.0) as f32).collect(),
    })
}

#[inline]
fn pow2_quarter(n: i32) -> f32 {
    dequant().pow2[(n.clamp(-200, 200) + 200) as usize]
}

#[derive(Clone, Copy, Default)]
struct IcsInfo {
    seq: u8,
    shape: u8,
    max_sfb: usize,
    num_windows: usize,
    num_groups: usize,
    group_len: [u8; 8],
}

#[derive(Clone, Copy, Default)]
struct TnsFilter {
    length: u8,
    order: u8,
    direction: bool,
    /// LPC coefficients a[1..=order].
    lpc: [f32; TNS_MAX_ORDER_LONG],
}

#[derive(Clone, Copy, Default)]
struct Tns {
    present: bool,
    n_filt: [u8; 8],
    filt: [[TnsFilter; 3]; 8],
}

#[derive(Clone, Copy, Default)]
struct Pulse {
    present: bool,
    count: usize,
    start_sfb: usize,
    offset: [u8; 4],
    amp: [u8; 4],
}

/// Decoding state of one audio channel.
struct Channel {
    info: IcsInfo,
    /// Codebook per band, index `g * 16 + sfb` (short) or `sfb` (long).
    cb: [u8; 128],
    /// Scalefactor, intensity position or noise energy per band.
    sf: [i16; 128],
    /// Noise generator state at the start of each noise band.
    noise_seed: [u32; 128],
    quant: Vec<i32>,
    coef: Vec<f32>,
    pulse: Pulse,
    tns: Tns,
    overlap: Vec<f32>,
    prev_shape: u8,
    out: Vec<f32>,
    /// The channel was written by an element of the current frame.
    touched: bool,
}

impl Channel {
    fn new() -> Channel {
        Channel {
            info: IcsInfo::default(),
            cb: [0; 128],
            sf: [0; 128],
            noise_seed: [0; 128],
            quant: vec![0; FRAME],
            coef: vec![0.0; FRAME],
            pulse: Pulse::default(),
            tns: Tns::default(),
            overlap: vec![0.0; FRAME],
            prev_shape: 0,
            out: vec![0.0; FRAME],
            touched: false,
        }
    }

    #[inline]
    fn band_index(&self, g: usize, sfb: usize) -> usize {
        if self.info.seq == SEQ_SHORT {
            g * 16 + sfb
        } else {
            sfb
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Sce,
    Cpe,
    Lfe,
}

/// Output channel assignment of the elements of a channel configuration.
#[derive(Clone, Default)]
struct ChannelMap {
    channels: usize,
    sce: Vec<usize>,
    cpe: Vec<(usize, usize)>,
    lfe: Vec<usize>,
    /// For program-config streams: `(kind, instance tag, first channel)`.
    by_tag: Vec<(Kind, u32, usize)>,
}

impl ChannelMap {
    fn for_config(cfg: u8) -> Option<ChannelMap> {
        let m = |channels, sce: &[usize], cpe: &[(usize, usize)], lfe: &[usize]| ChannelMap {
            channels,
            sce: sce.to_vec(),
            cpe: cpe.to_vec(),
            lfe: lfe.to_vec(),
            by_tag: Vec::new(),
        };
        // Output order follows FFmpeg: FL FR FC LFE BL BR (SL SR | BC ...).
        Some(match cfg {
            1 => m(1, &[0], &[], &[]),
            2 => m(2, &[], &[(0, 1)], &[]),
            3 => m(3, &[2], &[(0, 1)], &[]),
            4 => m(4, &[2, 3], &[(0, 1)], &[]),
            5 => m(5, &[2], &[(0, 1), (3, 4)], &[]),
            6 => m(6, &[2], &[(0, 1), (4, 5)], &[3]),
            // Config 7 is treated like the 7.1 layout nearly all encoders mean by it.
            7 | 12 => m(8, &[2], &[(0, 1), (6, 7), (4, 5)], &[3]),
            11 => m(7, &[2, 6], &[(0, 1), (4, 5)], &[3]),
            14 => m(8, &[2], &[(0, 1), (4, 5), (6, 7)], &[3]),
            _ => return None,
        })
    }
}

/// Parsed AudioSpecificConfig.
struct Config {
    sample_rate: u32,
    sr_idx: usize,
    map: ChannelMap,
}

fn sr_index_for(rate: u32) -> usize {
    const LIMITS: [u32; 11] = [92017, 75132, 55426, 46009, 37566, 27713, 23004, 18783, 13856, 11502, 9391];
    LIMITS.iter().position(|&l| rate >= l).unwrap_or(11)
}

/// Parse a program_config_element (after its 3-bit id when in-band).
fn parse_pce(r: &mut BitReader) -> Result<ChannelMap> {
    r.read(4)?; // element_instance_tag
    r.read(2)?; // object_type
    r.read(4)?; // sampling_frequency_index
    let num_front = r.read(4)? as usize;
    let num_side = r.read(4)? as usize;
    let num_back = r.read(4)? as usize;
    let num_lfe = r.read(2)? as usize;
    let num_assoc = r.read(3)? as usize;
    let num_cc = r.read(4)? as usize;
    if r.read(1)? != 0 {
        r.read(4)?; // mono_mixdown_element_number
    }
    if r.read(1)? != 0 {
        r.read(4)?; // stereo_mixdown_element_number
    }
    if r.read(1)? != 0 {
        r.read(3)?; // matrix_mixdown_idx, pseudo_surround_enable
    }
    let mut map = ChannelMap::default();
    let mut next = 0usize;
    for _ in 0..num_front + num_side + num_back {
        let is_cpe = r.read(1)? != 0;
        let tag = r.read(4)?;
        if is_cpe {
            map.by_tag.push((Kind::Cpe, tag, next));
            next += 2;
        } else {
            map.by_tag.push((Kind::Sce, tag, next));
            next += 1;
        }
    }
    for _ in 0..num_lfe {
        let tag = r.read(4)?;
        map.by_tag.push((Kind::Lfe, tag, next));
        next += 1;
    }
    for _ in 0..num_assoc {
        r.read(4)?;
    }
    for _ in 0..num_cc {
        r.read(5)?;
    }
    r.align();
    let comment = r.read(8)? as usize;
    if r.bits_left() < comment * 8 {
        return Err(Error::invalid("aac: truncated program config element"));
    }
    r.skip(comment * 8);
    map.channels = next;
    Ok(map)
}

fn parse_asc(asc: &[u8], ignore_sbr: bool) -> Result<Config> {
    let mut r = BitReader::new(asc);
    let read_aot = |r: &mut BitReader| -> Result<u32> {
        let a = r.read(5)?;
        Ok(if a == 31 { 32 + r.read(6)? } else { a })
    };
    let read_rate = |r: &mut BitReader| -> Result<u32> {
        let idx = r.read(4)? as usize;
        if idx == 15 {
            r.read(24)
        } else {
            AAC_SAMPLE_RATES.get(idx).copied().ok_or_else(|| Error::invalid("aac: reserved sampling frequency index"))
        }
    };
    let mut aot = read_aot(&mut r)?;
    let mut rate = read_rate(&mut r)?;
    let chan_config = r.read(4)? as u8;
    if aot == 5 || aot == 29 {
        // explicit hierarchical signalling: the extension rate and the core object follow
        if !ignore_sbr {
            return Err(Error::unsupported("aac: HE-AAC (SBR/PS) is not supported by the native decoder"));
        }
        let _ext_rate = read_rate(&mut r)?;
        aot = read_aot(&mut r)?;
    }
    if aot != 2 {
        return Err(Error::unsupported(format!("aac: audio object type {aot} is not supported (AAC-LC only)")));
    }
    if rate == 0 {
        return Err(Error::invalid("aac: zero sample rate"));
    }
    // GASpecificConfig; some muxers cut the config short, missing flags read as 0
    if r.bits_left() >= 3 {
        if r.read(1)? != 0 {
            return Err(Error::unsupported("aac: 960-sample frames are not supported"));
        }
        if r.read(1)? != 0 {
            r.read(14)?; // core_coder_delay
        }
        let _extension_flag = r.read(1)?;
    }
    let map = if chan_config == 0 {
        parse_pce(&mut r)?
    } else {
        ChannelMap::for_config(chan_config)
            .ok_or_else(|| Error::unsupported(format!("aac: channel configuration {chan_config} is not supported")))?
    };
    if map.channels == 0 || map.channels > 64 {
        return Err(Error::invalid("aac: invalid channel count"));
    }
    // backward compatible SBR signalling
    if r.bits_left() >= 16 && r.peek(11) == 0x2b7 {
        r.skip(11);
        if read_aot(&mut r)? == 5 && r.read(1)? != 0 && !ignore_sbr {
            return Err(Error::unsupported("aac: HE-AAC (SBR) is not supported by the native decoder"));
        }
    }
    if rate > 192_000 {
        rate = 192_000;
    }
    Ok(Config { sample_rate: rate, sr_idx: sr_index_for(rate), map })
}

/// Counters of the coding tools met while decoding (diagnostics and tests).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ToolStats {
    pub frames: u64,
    pub short_blocks: u64,
    pub kbd_windows: u64,
    pub ms_bands: u64,
    pub intensity_bands: u64,
    pub noise_bands: u64,
    pub tns_filters: u64,
    pub pulse_blocks: u64,
    pub fill_elements: u64,
    pub data_elements: u64,
    pub coupling_elements: u64,
}

pub struct AacDecoder {
    /// Coding tools seen so far.
    pub stats: ToolStats,
    cfg: Option<Config>,
    /// Configuration came from `extradata` (ADTS headers are then ignored).
    cfg_from_extradata: bool,
    fallback: (u32, u16),
    ignore_sbr: bool,
    tabs: &'static DecodeTables,
    chans: Vec<Channel>,
    mdct_long: Mdct,
    mdct_short: Mdct,
    /// Rising window halves: [shape][0 = long, 1 = short].
    windows: [[Vec<f32>; 2]; 2],
    scratch: Vec<f32>,
    scratch2: Vec<f32>,
    tmp: Vec<f32>,
    random: u32,
    /// Size of the raw_data_block being decoded.
    total_bits: usize,
    // output
    frames: VecDeque<Frame>,
    skip: usize,
    initial_padding: usize,
    base_pts: i64,
    since: i64,
    tb: Rational,
    anchored: bool,
    first_pts: Option<i64>,
    after_reset: bool,
    flushed: bool,
}

pub fn make_decoder(params: &CodecParameters, opts: &Options) -> Result<Box<dyn Decoder>> {
    Ok(Box::new(AacDecoder::new(params, opts)?))
}

impl AacDecoder {
    pub fn new(params: &CodecParameters, opts: &Options) -> Result<AacDecoder> {
        let ignore_sbr = opts.get_bool("ignore_sbr", false);
        let mut d = AacDecoder {
            stats: ToolStats::default(),
            cfg: None,
            cfg_from_extradata: false,
            fallback: (params.sample_rate, params.channels),
            ignore_sbr,
            tabs: decode_tables(),
            chans: Vec::new(),
            mdct_long: Mdct::new(1024),
            mdct_short: Mdct::new(128),
            windows: [[sine_window(1024), sine_window(128)], [kbd_window(1024, 4.0), kbd_window(128, 6.0)]],
            scratch: vec![0.0; 2 * FRAME],
            scratch2: vec![0.0; 2 * FRAME],
            tmp: vec![0.0; FRAME],
            random: 0x1f2e3d4c,
            total_bits: 0,
            frames: VecDeque::new(),
            skip: params.initial_padding as usize,
            initial_padding: params.initial_padding as usize,
            base_pts: 0,
            since: 0,
            tb: Rational::new(0, 1),
            anchored: false,
            first_pts: None,
            after_reset: false,
            flushed: false,
        };
        if params.extradata.len() >= 2 {
            let cfg = parse_asc(&params.extradata, ignore_sbr)?;
            d.set_config(cfg);
            d.cfg_from_extradata = true;
        }
        Ok(d)
    }

    fn set_config(&mut self, cfg: Config) {
        self.chans = (0..cfg.map.channels).map(|_| Channel::new()).collect();
        self.cfg = Some(cfg);
    }

    /// Configure from stream parameters or an ADTS header when no extradata exists.
    fn configure_basic(&mut self, sample_rate: u32, chan_config: u8) -> Result<()> {
        if let Some(c) = &self.cfg {
            if c.sample_rate == sample_rate
                && c.map.channels == ChannelMap::for_config(chan_config).map_or(0, |m| m.channels)
            {
                return Ok(());
            }
        }
        if sample_rate == 0 {
            return Err(Error::invalid("aac: no AudioSpecificConfig, ADTS header or stream parameters"));
        }
        let map = ChannelMap::for_config(chan_config)
            .ok_or_else(|| Error::unsupported(format!("aac: channel configuration {chan_config} is not supported")))?;
        self.set_config(Config { sample_rate, sr_idx: sr_index_for(sample_rate), map });
        Ok(())
    }

    // ------------------------------------------------------------------ parsing

    fn parse_ics_info(&self, r: &mut BitReader) -> Result<IcsInfo> {
        let cfg = self.cfg.as_ref().unwrap();
        r.read(1)?; // ics_reserved_bit
        let seq = r.read(2)? as u8;
        let shape = r.read(1)? as u8;
        let mut info = IcsInfo { seq, shape, ..Default::default() };
        if seq == SEQ_SHORT {
            info.max_sfb = r.read(4)? as usize;
            let grouping = r.read(7)?;
            info.num_windows = 8;
            info.num_groups = 1;
            info.group_len[0] = 1;
            for i in 0..7 {
                if grouping & (0x40 >> i) != 0 {
                    info.group_len[info.num_groups - 1] += 1;
                } else {
                    info.num_groups += 1;
                    info.group_len[info.num_groups - 1] = 1;
                }
            }
            if info.max_sfb > SWB_SHORT[cfg.sr_idx].len() - 1 {
                return Err(Error::invalid("aac: max_sfb exceeds the number of short bands"));
            }
        } else {
            info.max_sfb = r.read(6)? as usize;
            info.num_windows = 1;
            info.num_groups = 1;
            info.group_len[0] = 1;
            if r.read(1)? != 0 {
                return Err(Error::unsupported("aac: prediction is not part of AAC-LC"));
            }
            if info.max_sfb > SWB_LONG[cfg.sr_idx].len() - 1 {
                return Err(Error::invalid("aac: max_sfb exceeds the number of long bands"));
            }
        }
        Ok(info)
    }

    /// individual_channel_stream() into channel `c`. `shared` is the ics_info of a
    /// common-window pair.
    fn parse_ics(&mut self, r: &mut BitReader, c: usize, shared: Option<IcsInfo>) -> Result<()> {
        let global_gain = r.read(8)? as i32;
        let info = match shared {
            Some(i) => i,
            None => self.parse_ics_info(r)?,
        };
        let sr_idx = self.cfg.as_ref().unwrap().sr_idx;
        let tabs = self.tabs;
        let ch = &mut self.chans[c];
        ch.info = info;
        let short = info.seq == SEQ_SHORT;
        let swb: &[u16] = if short { SWB_SHORT[sr_idx] } else { SWB_LONG[sr_idx] };
        let num_swb = swb.len() - 1;
        let max_sfb = info.max_sfb;

        // section_data
        let (sect_bits, sect_esc) = if short { (3, 7) } else { (5, 31) };
        for g in 0..info.num_groups {
            let mut k = 0;
            while k < max_sfb {
                let cb = r.read(4)? as u8;
                if cb == 12 {
                    return Err(Error::invalid("aac: reserved codebook"));
                }
                let mut len = 0usize;
                loop {
                    let incr = r.read(sect_bits)? as usize;
                    len += incr;
                    if incr != sect_esc {
                        break;
                    }
                }
                if len == 0 || k + len > max_sfb {
                    return Err(Error::invalid("aac: invalid section length"));
                }
                for sfb in k..k + len {
                    let bi = ch.band_index(g, sfb);
                    ch.cb[bi] = cb;
                }
                k += len;
            }
        }

        // scale_factor_data
        let sf_book = &tabs.books[0];
        let mut sf = global_gain;
        let mut is_pos = 0i32;
        let mut noise = global_gain - 90;
        let mut noise_pcm = true;
        for g in 0..info.num_groups {
            for sfb in 0..max_sfb {
                let bi = ch.band_index(g, sfb);
                match ch.cb[bi] {
                    ZERO_HCB => ch.sf[bi] = 0,
                    INTENSITY_HCB | INTENSITY_HCB2 => {
                        is_pos += sf_book.decode(r) as i32 - 60;
                        ch.sf[bi] = is_pos.clamp(-155, 100) as i16;
                    }
                    NOISE_HCB => {
                        if noise_pcm {
                            noise_pcm = false;
                            noise += r.read(9)? as i32 - 256;
                        } else {
                            noise += sf_book.decode(r) as i32 - 60;
                        }
                        ch.sf[bi] = noise.clamp(-100, 155) as i16;
                    }
                    _ => {
                        sf += sf_book.decode(r) as i32 - 60;
                        if !(0..=255).contains(&sf) {
                            return Err(Error::invalid("aac: scalefactor out of range"));
                        }
                        ch.sf[bi] = sf as i16;
                    }
                }
            }
        }
        if r.bits_left() == 0 {
            return Err(Error::invalid("aac: truncated frame"));
        }

        // pulse_data
        ch.pulse.present = r.read(1)? != 0;
        if ch.pulse.present {
            if short {
                return Err(Error::invalid("aac: pulse data in a short block"));
            }
            ch.pulse.count = r.read(2)? as usize + 1;
            ch.pulse.start_sfb = r.read(6)? as usize;
            if ch.pulse.start_sfb >= num_swb {
                return Err(Error::invalid("aac: pulse start band out of range"));
            }
            for i in 0..ch.pulse.count {
                ch.pulse.offset[i] = r.read(5)? as u8;
                ch.pulse.amp[i] = r.read(4)? as u8;
            }
        }

        // tns_data
        ch.tns.present = r.read(1)? != 0;
        if ch.tns.present {
            let (nfilt_bits, len_bits, order_bits, max_order) =
                if short { (1, 4, 3, TNS_MAX_ORDER_SHORT) } else { (2, 6, 5, TNS_MAX_ORDER_LONG) };
            for w in 0..info.num_windows {
                let n_filt = r.read(nfilt_bits)? as usize;
                ch.tns.n_filt[w] = n_filt as u8;
                if n_filt == 0 {
                    continue;
                }
                let coef_res = r.read(1)?;
                for f in 0..n_filt {
                    let length = r.read(len_bits)? as u8;
                    let order = r.read(order_bits)? as usize;
                    if order > max_order {
                        return Err(Error::invalid("aac: TNS filter order too large"));
                    }
                    let mut filt = TnsFilter { length, order: order as u8, ..Default::default() };
                    if order > 0 {
                        filt.direction = r.read(1)? != 0;
                        let compress = r.read(1)?;
                        let res_bits = coef_res + 3;
                        let coef_bits = res_bits - compress;
                        let iqfac = ((1 << (res_bits - 1)) as f32 - 0.5) / std::f32::consts::FRAC_PI_2;
                        let iqfac_m = ((1 << (res_bits - 1)) as f32 + 0.5) / std::f32::consts::FRAC_PI_2;
                        let mut refl = [0.0f32; TNS_MAX_ORDER_LONG];
                        for rc in refl.iter_mut().take(order) {
                            let v = r.read_signed(coef_bits)?;
                            *rc = (v as f32 / if v >= 0 { iqfac } else { iqfac_m }).sin();
                        }
                        // reflection coefficients -> direct form
                        let mut a = [0.0f32; TNS_MAX_ORDER_LONG + 1];
                        let mut b = [0.0f32; TNS_MAX_ORDER_LONG + 1];
                        a[0] = 1.0;
                        for m in 1..=order {
                            for i in 1..m {
                                b[i] = a[i] + refl[m - 1] * a[m - i];
                            }
                            a[1..m].copy_from_slice(&b[1..m]);
                            a[m] = refl[m - 1];
                        }
                        filt.lpc[..order].copy_from_slice(&a[1..=order]);
                    }
                    ch.tns.filt[w][f] = filt;
                }
            }
        }

        if r.read(1)? != 0 {
            return Err(Error::unsupported("aac: gain control (SSR) is not supported"));
        }

        // spectral_data
        ch.quant.fill(0);
        let mut w0 = 0usize;
        for g in 0..info.num_groups {
            let gl = info.group_len[g] as usize;
            for sfb in 0..max_sfb {
                let cb = ch.cb[ch.band_index(g, sfb)];
                if cb == ZERO_HCB || cb > ESC_HCB {
                    continue;
                }
                let (lo, hi) = (swb[sfb] as usize, swb[sfb + 1] as usize);
                let book = &tabs.books[cb as usize];
                for w in w0..w0 + gl {
                    let base = if short { w * 128 } else { 0 };
                    let out = &mut ch.quant[base + lo..base + hi];
                    match cb {
                        1 | 2 => {
                            for q in out.chunks_exact_mut(4) {
                                let s = book.decode(r) as i32;
                                q[0] = s / 27 - 1;
                                q[1] = (s / 9) % 3 - 1;
                                q[2] = (s / 3) % 3 - 1;
                                q[3] = s % 3 - 1;
                            }
                        }
                        3 | 4 => {
                            for q in out.chunks_exact_mut(4) {
                                let s = book.decode(r) as i32;
                                let v = [s / 27, (s / 9) % 3, (s / 3) % 3, s % 3];
                                for (d, &x) in q.iter_mut().zip(&v) {
                                    if x != 0 {
                                        *d = if r.peek(1) != 0 { -x } else { x };
                                        r.skip(1);
                                    } else {
                                        *d = 0;
                                    }
                                }
                            }
                        }
                        5 | 6 => {
                            for q in out.chunks_exact_mut(2) {
                                let s = book.decode(r) as i32;
                                q[0] = s / 9 - 4;
                                q[1] = s % 9 - 4;
                            }
                        }
                        _ => {
                            let m = match cb {
                                7 | 8 => 8,
                                9 | 10 => 13,
                                _ => 17,
                            };
                            for q in out.chunks_exact_mut(2) {
                                let s = book.decode(r) as i32;
                                let mut v = [s / m, s % m];
                                let mut neg = [false; 2];
                                for i in 0..2 {
                                    if v[i] != 0 {
                                        neg[i] = r.peek(1) != 0;
                                        r.skip(1);
                                    }
                                }
                                if cb == ESC_HCB {
                                    for x in v.iter_mut() {
                                        if *x == 16 {
                                            let mut n = 0u32;
                                            while r.peek(1) != 0 {
                                                r.skip(1);
                                                n += 1;
                                                if n > 8 {
                                                    return Err(Error::invalid("aac: invalid escape sequence"));
                                                }
                                            }
                                            r.skip(1);
                                            *x = (1 << (n + 4)) + r.peek(n + 4) as i32;
                                            r.skip(n as usize + 4);
                                        }
                                    }
                                }
                                q[0] = if neg[0] { -v[0] } else { v[0] };
                                q[1] = if neg[1] { -v[1] } else { v[1] };
                            }
                        }
                    }
                }
                // peeking pads with zeros past the end; detect the overrun here
                if r.position() > self.total_bits {
                    return Err(Error::invalid("aac: frame data exhausted"));
                }
            }
            w0 += gl;
        }

        // pulses act on the quantised values
        if ch.pulse.present {
            let mut k = swb[ch.pulse.start_sfb] as usize;
            for i in 0..ch.pulse.count {
                k += ch.pulse.offset[i] as usize;
                if k >= FRAME {
                    return Err(Error::invalid("aac: pulse position out of range"));
                }
                let a = ch.pulse.amp[i] as i32;
                if ch.quant[k] > 0 {
                    ch.quant[k] += a;
                } else {
                    ch.quant[k] -= a;
                }
            }
        }
        Ok(())
    }

    /// Inverse quantisation and noise substitution of channel `c`. `partner` is the
    /// first channel of the pair with its M/S flags when `c` is a second channel.
    fn dequantise(&mut self, c: usize, partner: Option<(usize, &[bool; 128], u32)>) {
        let sr_idx = self.cfg.as_ref().unwrap().sr_idx;
        let dq = dequant();
        // noise seeds of the partner channel for correlated noise
        let mut partner_seed = [0u32; 128];
        let mut partner_noise = [false; 128];
        if let Some((p, ms_used, ms_present)) = partner {
            let pch = &self.chans[p];
            if ms_present != 0 {
                for bi in 0..128 {
                    partner_noise[bi] = pch.cb[bi] == NOISE_HCB && ms_used[bi];
                    partner_seed[bi] = pch.noise_seed[bi];
                }
            }
        }
        let ch = &mut self.chans[c];
        let info = ch.info;
        let short = info.seq == SEQ_SHORT;
        let swb: &[u16] = if short { SWB_SHORT[sr_idx] } else { SWB_LONG[sr_idx] };
        ch.coef.fill(0.0);
        let mut w0 = 0usize;
        for g in 0..info.num_groups {
            let gl = info.group_len[g] as usize;
            for sfb in 0..info.max_sfb {
                let bi = ch.band_index(g, sfb);
                let cb = ch.cb[bi];
                let (lo, hi) = (swb[sfb] as usize, swb[sfb + 1] as usize);
                if cb == NOISE_HCB {
                    self.stats.noise_bands += 1;
                    let mut state = if partner_noise[bi] { partner_seed[bi] } else { self.random };
                    ch.noise_seed[bi] = state;
                    let target = pow2_quarter(ch.sf[bi] as i32);
                    for w in w0..w0 + gl {
                        let base = if short { w * 128 } else { 0 };
                        let out = &mut ch.coef[base + lo..base + hi];
                        let mut energy = 0.0f32;
                        for v in out.iter_mut() {
                            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                            *v = state as i32 as f32;
                            energy += *v * *v;
                        }
                        let scale = if energy > 0.0 { target / energy.sqrt() } else { 0.0 };
                        for v in out.iter_mut() {
                            *v *= scale;
                        }
                    }
                    if !partner_noise[bi] {
                        self.random = state;
                    }
                } else if cb != ZERO_HCB && cb <= ESC_HCB {
                    let gain = pow2_quarter(ch.sf[bi] as i32 - 100);
                    for w in w0..w0 + gl {
                        let base = if short { w * 128 } else { 0 };
                        for (v, &q) in ch.coef[base + lo..base + hi].iter_mut().zip(&ch.quant[base + lo..base + hi]) {
                            let a = q.unsigned_abs() as usize;
                            let m = if a < 8192 { dq.pow43[a] } else { (a as f32).powf(4.0 / 3.0) };
                            *v = if q < 0 { -m * gain } else { m * gain };
                        }
                    }
                }
            }
            w0 += gl;
        }
        // Pulses may sit in bands that carry no codebook data; those have
        // scalefactor 0 by definition.
        if ch.pulse.present && !short {
            let gain = pow2_quarter(-100);
            for sfb in 0..swb.len() - 1 {
                if sfb < info.max_sfb && ch.cb[sfb] != ZERO_HCB {
                    continue;
                }
                for k in swb[sfb] as usize..swb[sfb + 1] as usize {
                    let q = ch.quant[k];
                    if q != 0 {
                        let m = (q.unsigned_abs() as f32).powf(4.0 / 3.0) * gain;
                        ch.coef[k] = if q < 0 { -m } else { m };
                    }
                }
            }
        }
    }

    /// M/S and intensity stereo of the pair `(a, b)`.
    fn stereo(&mut self, a: usize, b: usize, common_window: bool, ms_present: u32, ms_used: &[bool; 128]) {
        let sr_idx = self.cfg.as_ref().unwrap().sr_idx;
        let stats = &mut self.stats;
        let (l, r) = if a < b {
            let (x, y) = self.chans.split_at_mut(b);
            (&mut x[a], &mut y[0])
        } else {
            let (x, y) = self.chans.split_at_mut(a);
            (&mut y[0], &mut x[b])
        };
        let info = r.info;
        let short = info.seq == SEQ_SHORT;
        let swb: &[u16] = if short { SWB_SHORT[sr_idx] } else { SWB_LONG[sr_idx] };
        let mut w0 = 0usize;
        for g in 0..info.num_groups {
            let gl = info.group_len[g] as usize;
            for sfb in 0..info.max_sfb {
                let bi = r.band_index(g, sfb);
                let cb_r = r.cb[bi];
                let (lo, hi) = (swb[sfb] as usize, swb[sfb + 1] as usize);
                if cb_r == INTENSITY_HCB || cb_r == INTENSITY_HCB2 {
                    let mut sign = if cb_r == INTENSITY_HCB { 1.0f32 } else { -1.0 };
                    if ms_present == 1 && ms_used[bi] {
                        sign = -sign;
                    }
                    stats.intensity_bands += 1;
                    let scale = sign * pow2_quarter(-(r.sf[bi] as i32));
                    for w in w0..w0 + gl {
                        let base = if short { w * 128 } else { 0 };
                        for (d, &s) in r.coef[base + lo..base + hi].iter_mut().zip(&l.coef[base + lo..base + hi]) {
                            *d = s * scale;
                        }
                    }
                } else if common_window && ms_present != 0 && ms_used[bi] && l.cb[bi] <= ESC_HCB && cb_r <= ESC_HCB {
                    stats.ms_bands += 1;
                    for w in w0..w0 + gl {
                        let base = if short { w * 128 } else { 0 };
                        for (x, y) in
                            l.coef[base + lo..base + hi].iter_mut().zip(r.coef[base + lo..base + hi].iter_mut())
                        {
                            let (m, s) = (*x, *y);
                            *x = m + s;
                            *y = m - s;
                        }
                    }
                }
            }
            w0 += gl;
        }
    }

    /// Temporal noise shaping: all-pole filtering along frequency.
    fn apply_tns(&mut self, c: usize) {
        let sr_idx = self.cfg.as_ref().unwrap().sr_idx;
        let ch = &mut self.chans[c];
        if !ch.tns.present {
            return;
        }
        let info = ch.info;
        let short = info.seq == SEQ_SHORT;
        let swb: &[u16] = if short { SWB_SHORT[sr_idx] } else { SWB_LONG[sr_idx] };
        let num_swb = swb.len() - 1;
        let max_bands = if short { TNS_MAX_BANDS_SHORT[sr_idx] } else { TNS_MAX_BANDS_LONG[sr_idx] };
        let limit = max_bands.min(info.max_sfb).min(num_swb);
        for w in 0..info.num_windows {
            let base = if short { w * 128 } else { 0 };
            let mut bottom = num_swb;
            for f in 0..ch.tns.n_filt[w] as usize {
                let filt = ch.tns.filt[w][f];
                let top = bottom;
                bottom = top.saturating_sub(filt.length as usize);
                let order = filt.order as usize;
                if order == 0 {
                    continue;
                }
                self.stats.tns_filters += 1;
                let start = swb[bottom.min(limit)] as usize;
                let end = swb[top.min(limit)] as usize;
                if end <= start {
                    continue;
                }
                let size = end - start;
                let lpc = &filt.lpc[..order];
                let spec = &mut ch.coef[base + start..base + end];
                let mut state = [0.0f32; TNS_MAX_ORDER_LONG];
                // y[n] = x[n] - sum(lpc[k] * y[n-1-k]); `state` holds the last outputs,
                // most recent first.
                let mut run = |x: &mut f32| {
                    let mut y = *x;
                    for k in 0..order {
                        y -= lpc[k] * state[k];
                    }
                    for k in (1..order).rev() {
                        state[k] = state[k - 1];
                    }
                    state[0] = y;
                    *x = y;
                };
                if filt.direction {
                    for i in (0..size).rev() {
                        run(&mut spec[i]);
                    }
                } else {
                    for v in spec.iter_mut() {
                        run(v);
                    }
                }
            }
        }
    }

    /// IMDCT, windowing and overlap-add of channel `c` into `out`.
    fn synthesise(&mut self, c: usize) {
        let ch = &mut self.chans[c];
        let seq = ch.info.seq;
        let shape = (ch.info.shape & 1) as usize;
        let prev = (ch.prev_shape & 1) as usize;
        let y = &mut self.scratch;
        let out = &mut ch.out;
        let ov = &mut ch.overlap;
        if seq == SEQ_SHORT {
            let buf = &mut self.scratch2;
            buf.fill(0.0);
            let ws_cur = &self.windows[shape][1];
            let ws_prev = &self.windows[prev][1];
            for w in 0..8 {
                self.mdct_short.inverse(&ch.coef[w * 128..(w + 1) * 128], &mut y[..256], &mut self.tmp);
                let left = if w == 0 { ws_prev } else { ws_cur };
                let o = 448 + 128 * w;
                for n in 0..128 {
                    buf[o + n] += y[n] * left[n];
                    buf[o + 128 + n] += y[128 + n] * ws_cur[127 - n];
                }
            }
            for n in 0..FRAME {
                out[n] = ov[n] + buf[n];
                ov[n] = buf[FRAME + n];
            }
        } else {
            self.mdct_long.inverse(&ch.coef, y, &mut self.tmp);
            let wl_cur = &self.windows[shape][0];
            let wl_prev = &self.windows[prev][0];
            let ws_cur = &self.windows[shape][1];
            let ws_prev = &self.windows[prev][1];
            if seq == SEQ_STOP {
                out[..448].copy_from_slice(&ov[..448]);
                for n in 0..128 {
                    out[448 + n] = ov[448 + n] + y[448 + n] * ws_prev[n];
                }
                for n in 576..FRAME {
                    out[n] = ov[n] + y[n];
                }
            } else {
                for n in 0..FRAME {
                    out[n] = ov[n] + y[n] * wl_prev[n];
                }
            }
            if seq == SEQ_START {
                ov[..448].copy_from_slice(&y[FRAME..FRAME + 448]);
                for n in 0..128 {
                    ov[448 + n] = y[FRAME + 448 + n] * ws_cur[127 - n];
                }
                ov[576..].fill(0.0);
            } else {
                for n in 0..FRAME {
                    ov[n] = y[FRAME + n] * wl_cur[FRAME - 1 - n];
                }
            }
        }
        ch.prev_shape = ch.info.shape;
        ch.touched = true;
        self.stats.short_blocks += (seq == SEQ_SHORT) as u64;
        self.stats.kbd_windows += shape as u64;
        self.stats.pulse_blocks += ch.pulse.present as u64;
    }

    /// Skip a coupling channel element (its gains are not applied).
    fn skip_cce(&mut self, r: &mut BitReader) -> Result<()> {
        // A scratch channel keeps the element from disturbing real channel state.
        let scratch = self.chans.len();
        self.chans.push(Channel::new());
        let result = (|| -> Result<()> {
            let ind_sw = r.read(1)? != 0;
            let num_coupled = r.read(3)? as usize;
            let mut gain_lists = 0;
            for _ in 0..=num_coupled {
                gain_lists += 1;
                let is_cpe = r.read(1)? != 0;
                r.read(4)?;
                if is_cpe {
                    let l = r.read(1)?;
                    let rr = r.read(1)?;
                    if l != 0 && rr != 0 {
                        gain_lists += 1;
                    }
                }
            }
            r.read(4)?; // cc_domain, gain_element_sign, gain_element_scale
            self.parse_ics(r, scratch, None)?;
            let ch = &self.chans[scratch];
            let sf_book = &self.tabs.books[0];
            for _ in 1..gain_lists {
                let common = if ind_sw { true } else { r.read(1)? != 0 };
                if common {
                    sf_book.decode(r);
                } else {
                    for g in 0..ch.info.num_groups {
                        for sfb in 0..ch.info.max_sfb {
                            if ch.cb[ch.band_index(g, sfb)] != ZERO_HCB {
                                sf_book.decode(r);
                            }
                        }
                    }
                }
            }
            Ok(())
        })();
        self.chans.truncate(scratch);
        result
    }

    /// Decode one raw_data_block into the channel output buffers.
    fn decode_raw(&mut self, data: &[u8]) -> Result<()> {
        // a truncated frame is corrupt data, not the end of the stream
        self.decode_block(data).map_err(|e| match e {
            Error::Eof => Error::invalid("aac: truncated frame"),
            e => e,
        })
    }

    fn decode_block(&mut self, data: &[u8]) -> Result<()> {
        let mut r = BitReader::new(data);
        let total = data.len() * 8;
        self.total_bits = total;
        let (mut n_sce, mut n_cpe, mut n_lfe) = (0usize, 0usize, 0usize);
        let nch = self.cfg.as_ref().unwrap().map.channels;
        for ch in self.chans.iter_mut() {
            ch.touched = false;
        }
        let mut mono_to_stereo = None;
        loop {
            if r.bits_left() < 3 {
                // tolerate a missing END element
                break;
            }
            let id = r.read(3)?;
            match id {
                ID_END => break,
                ID_SCE | ID_LFE => {
                    let tag = r.read(4)?;
                    let map = &self.cfg.as_ref().unwrap().map;
                    let kind = if id == ID_SCE { Kind::Sce } else { Kind::Lfe };
                    let mut target = if !map.by_tag.is_empty() {
                        map.by_tag.iter().find(|e| e.0 == kind && e.1 == tag).map(|e| e.2)
                    } else if id == ID_SCE {
                        map.sce.get(n_sce).copied()
                    } else {
                        map.lfe.get(n_lfe).copied()
                    };
                    if id == ID_SCE && target.is_none() && map.by_tag.is_empty() && nch == 2 && n_sce == 0 && n_cpe == 0
                    {
                        // mono frame in a stream declared stereo: play it on both
                        target = Some(0);
                        mono_to_stereo = Some(());
                    }
                    if id == ID_SCE {
                        n_sce += 1;
                    } else {
                        n_lfe += 1;
                    }
                    // unknown elements are decoded into a scratch channel and dropped
                    let scratch = target.is_none() || target.unwrap() >= nch;
                    let c = if scratch {
                        self.chans.push(Channel::new());
                        self.chans.len() - 1
                    } else {
                        target.unwrap()
                    };
                    let res = self.parse_ics(&mut r, c, None);
                    if res.is_ok() && !scratch {
                        self.dequantise(c, None);
                        self.apply_tns(c);
                        self.synthesise(c);
                    }
                    if scratch {
                        self.chans.pop();
                    }
                    res?;
                }
                ID_CPE => {
                    let tag = r.read(4)?;
                    let map = &self.cfg.as_ref().unwrap().map;
                    let target = if !map.by_tag.is_empty() {
                        map.by_tag.iter().find(|e| e.0 == Kind::Cpe && e.1 == tag).map(|e| (e.2, e.2 + 1))
                    } else {
                        map.cpe.get(n_cpe).copied()
                    };
                    n_cpe += 1;
                    let scratch = match target {
                        Some((a, b)) => a >= nch || b >= nch,
                        None => true,
                    };
                    let (a, b) = if scratch {
                        self.chans.push(Channel::new());
                        self.chans.push(Channel::new());
                        (self.chans.len() - 2, self.chans.len() - 1)
                    } else {
                        target.unwrap()
                    };
                    let res = self.decode_cpe(&mut r, a, b);
                    if scratch {
                        self.chans.truncate(self.chans.len() - 2);
                    }
                    res?;
                }
                ID_CCE => {
                    self.stats.coupling_elements += 1;
                    r.read(4)?;
                    self.skip_cce(&mut r)?;
                }
                ID_DSE => {
                    self.stats.data_elements += 1;
                    r.read(4)?;
                    let align = r.read(1)? != 0;
                    let mut count = r.read(8)? as usize;
                    if count == 255 {
                        count += r.read(8)? as usize;
                    }
                    if align {
                        r.align();
                    }
                    if r.bits_left() < count * 8 {
                        return Err(Error::invalid("aac: truncated data stream element"));
                    }
                    r.skip(count * 8);
                }
                ID_PCE => {
                    // An in-band program config is parsed for syntax only.
                    parse_pce(&mut r)?;
                }
                _ => {
                    if r.bits_left() < 8 {
                        return Err(Error::invalid("aac: truncated fill element"));
                    }
                    self.stats.fill_elements += 1;
                    let mut count = r.read(4)? as usize;
                    if count == 15 {
                        count += (r.read(8)? as usize).saturating_sub(1);
                    }
                    if count > 0 {
                        if r.bits_left() < count * 8 {
                            return Err(Error::invalid("aac: truncated fill element"));
                        }
                        let ext = r.peek(4);
                        if (ext == EXT_SBR_DATA || ext == EXT_SBR_DATA_CRC) && !self.ignore_sbr {
                            return Err(Error::unsupported("aac: HE-AAC (SBR) is not supported by the native decoder"));
                        }
                        r.skip(count * 8);
                    }
                }
            }
            if r.position() > total {
                return Err(Error::invalid("aac: frame data exhausted"));
            }
        }
        if mono_to_stereo.is_some() && self.chans.len() >= 2 && !self.chans[1].touched {
            let (a, b) = self.chans.split_at_mut(1);
            b[0].out.copy_from_slice(&a[0].out);
            b[0].touched = true;
        }
        // channels without an element in this frame play silence
        for ch in self.chans.iter_mut() {
            if !ch.touched {
                ch.out.copy_from_slice(&ch.overlap);
                ch.overlap.fill(0.0);
            }
        }
        Ok(())
    }

    fn decode_cpe(&mut self, r: &mut BitReader, a: usize, b: usize) -> Result<()> {
        let common_window = r.read(1)? != 0;
        let mut ms_used = [false; 128];
        let mut ms_present = 0;
        let mut shared = None;
        if common_window {
            let info = self.parse_ics_info(r)?;
            ms_present = r.read(2)?;
            let short = info.seq == SEQ_SHORT;
            match ms_present {
                1 => {
                    for g in 0..info.num_groups {
                        for sfb in 0..info.max_sfb {
                            let bi = if short { g * 16 + sfb } else { sfb };
                            ms_used[bi] = r.read(1)? != 0;
                        }
                    }
                }
                2 => ms_used = [true; 128],
                3 => return Err(Error::invalid("aac: reserved ms_mask_present value")),
                _ => {}
            }
            shared = Some(info);
        }
        self.parse_ics(r, a, shared)?;
        self.parse_ics(r, b, shared)?;
        self.dequantise(a, None);
        self.dequantise(b, if common_window { Some((a, &ms_used, ms_present)) } else { None });
        self.stereo(a, b, common_window, ms_present, &ms_used);
        self.apply_tns(a);
        self.apply_tns(b);
        self.synthesise(a);
        self.synthesise(b);
        Ok(())
    }

    /// Quantised spectrum, codebooks and scalefactors of a channel as left by the
    /// last decoded frame.
    #[cfg(test)]
    pub(crate) fn debug_channel(&self, c: usize) -> (&[i32], &[u8; 128], &[i16; 128]) {
        (&self.chans[c].quant, &self.chans[c].cb, &self.chans[c].sf)
    }

    // ------------------------------------------------------------------ output

    fn begin_packet(&mut self, packet: &Packet) {
        if self.after_reset {
            self.after_reset = false;
            if let (Some(p), Some(first)) = (packet.pts, self.first_pts) {
                self.skip = if p <= first { self.initial_padding } else { 0 };
            }
        }
        match packet.pts {
            Some(pts) => {
                if self.first_pts.is_none() {
                    self.first_pts = Some(pts);
                }
                self.base_pts = pts;
                self.since = 0;
                self.tb = packet.time_base;
                self.anchored = true;
            }
            None if !self.anchored => {
                self.base_pts = 0;
                self.since = 0;
                self.tb = packet.time_base;
                self.anchored = true;
            }
            None => {}
        }
    }

    /// Queue the frame held in the channel output buffers.
    fn emit(&mut self) {
        let cfg = self.cfg.as_ref().unwrap();
        let rate = cfg.sample_rate;
        let n = FRAME;
        let drop = self.skip.min(n);
        self.skip -= drop;
        let start = self.since + drop as i64;
        self.since += n as i64;
        if drop == n {
            return;
        }
        let planes: Vec<Vec<f32>> = self.chans[..cfg.map.channels]
            .iter()
            .map(|ch| ch.out[drop..].iter().map(|&v| v * (1.0 / 32768.0)).collect())
            .collect();
        let rate_tb = Rational::new(1, rate as i64);
        let tb = if self.tb.num > 0 && self.tb.den > 0 { self.tb } else { rate_tb };
        let mut frame = AudioFrame::new(AudioData::F32(planes), rate);
        frame.pts = Some(self.base_pts + rescale(start, rate_tb, tb));
        frame.time_base = tb;
        self.frames.push_back(Frame::Audio(frame));
    }
}

impl Decoder for AacDecoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        let data = &packet.data[..];
        if data.is_empty() {
            return Ok(());
        }
        self.begin_packet(packet);
        // ADTS framed? The frame lengths must tile the packet exactly.
        let mut adts = Vec::new();
        let mut off = 0;
        while off < data.len() {
            match parse_adts(&data[off..]) {
                Some(h) if off + h.frame_len <= data.len() => {
                    adts.push((h, off));
                    off += h.frame_len;
                }
                _ => {
                    adts.clear();
                    break;
                }
            }
        }
        if adts.is_empty() {
            if self.cfg.is_none() {
                let (rate, channels) = self.fallback;
                let cfg = match channels {
                    1..=6 => channels as u8,
                    8 => 7,
                    _ => 0,
                };
                self.configure_basic(rate, cfg)?;
            }
            self.decode_raw(data)?;
            self.stats.frames += 1;
            self.emit();
            return Ok(());
        }
        let mut failure = None;
        for (h, off) in adts {
            if !self.cfg_from_extradata {
                if h.object_type != 2 {
                    return Err(Error::unsupported(format!(
                        "aac: audio object type {} is not supported (AAC-LC only)",
                        h.object_type
                    )));
                }
                self.configure_basic(h.sample_rate, h.channel_config)?;
            }
            match self.decode_raw(&data[off + h.header_len..off + h.frame_len]) {
                Ok(()) => {
                    self.stats.frames += 1;
                    self.emit()
                }
                Err(e) => failure = Some(e),
            }
        }
        failure.map_or(Ok(()), Err)
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        match self.frames.pop_front() {
            Some(f) => Ok(f),
            None if self.flushed => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }

    fn flush(&mut self) -> Result<()> {
        self.flushed = true;
        Ok(())
    }

    fn reset(&mut self) {
        for ch in self.chans.iter_mut() {
            ch.overlap.fill(0.0);
            ch.prev_shape = 0;
        }
        self.frames.clear();
        self.anchored = false;
        self.since = 0;
        self.flushed = false;
        self.after_reset = true;
    }
}
