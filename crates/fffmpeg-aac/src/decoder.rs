//! AAC decoder (ISO/IEC 14496-3 subpart 4): raw_data_block parsing with SCE, CPE,
//! LFE, CCE (parsed, coupling not applied), DSE, PCE and FIL elements; section,
//! scalefactor and spectral decoding; pulse data, M/S, intensity stereo, perceptual
//! noise substitution, TNS; IMDCT with block switching and sine / KBD windows.
//!
//! HE-AAC: the SBR payload of every element is taken from the fill elements and
//! rendered by [`crate::sbr_dsp`] at twice the core rate, a mono core with parametric
//! stereo ([`crate::ps`]) as two channels. SBR is signalled by the
//! AudioSpecificConfig (object types 5 and 29, or the backward compatible extension)
//! or found in the first frame (implicit signalling, as in ADTS). A stream with a
//! single channel and SBR is played as stereo whether it carries parametric stereo
//! or not, as ffmpeg plays it.
//!
//! Packets are raw AAC frames (AudioSpecificConfig in `extradata`), ADTS frames or
//! LOAS frames (LATM, as in MPEG-TS). Main, SSR, LTP, 960-sample framing and
//! down-sampled SBR are reported as `Unsupported`.
//!
//! [`AacDecoder`] is the sequential decoder. [`make_decoder`] wraps it in
//! [`fffmpeg_audio::chunkdec`], which decodes chunks of the stream on several cores:
//! the only state an AAC-LC frame inherits is the overlap-add tail (and window shape)
//! of the frame before it, so a decoder primed with one frame continues bit-exactly.
//! The one thing that runs through the whole stream is the noise substitution
//! generator; how far a frame advances it is known after parsing, so the bitstream pass
//! ([`ParsedPacket`]) is separate from the synthesis and the generator state at the
//! start of every chunk is computed by skipping ahead.
//!
//! SBR adds state that runs through the stream in the bitstream (delta coded
//! envelopes, headers). That part is a third pass between the two, the [`Linker`]:
//! every packet is linked once, in stream order, by whichever chunk decoder gets to
//! it, and the result travels with the parsed packet. The signal state of SBR reaches
//! a few frames back and no further, so chunks primed with four frames continue
//! bit-exactly. Parametric stereo does not have that property (see [`AutoDecoder`]).

use crate::adts::parse_adts;
use crate::bits::BitReader;
use crate::latm::{self, copy_bits, LatmState};
use crate::mdct::{kbd_window, sine_window, Mdct};
use crate::sbr::{self, SbrBits, SbrFrame, SbrPayload};
use crate::sbr_dsp::{SbrSynth, StereoBack, StereoJob, StereoOut};
use crate::tables::{SWB_LONG, SWB_SHORT};
use crate::vlc::{decode_tables, DecodeTables};
use fffmpeg_audio::chunkdec::{self, ChunkConfig, ChunkedDecoder, Decoded, Kernel, Stage};
use fffmpeg_core::h26x::AAC_SAMPLE_RATES;
use fffmpeg_core::{
    rescale, AudioData, AudioFrame, CodecParameters, Decoder, Error, Frame, Options, Packet, Rational, Result,
};
use std::any::Any;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, OnceLock};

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

const EXT_DYNAMIC_RANGE: u32 = 0xb;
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

/// Bitstream contents of one individual_channel_stream.
struct IcsData {
    info: IcsInfo,
    /// Codebook per band, index `g * 16 + sfb` (short) or `sfb` (long).
    cb: [u8; 128],
    /// Scalefactor, intensity position or noise energy per band.
    sf: [i16; 128],
    /// Quantised spectrum (pulses applied).
    quant: Vec<i32>,
    pulse: Pulse,
    tns: Tns,
}

impl IcsData {
    fn new() -> Box<IcsData> {
        Box::new(IcsData {
            info: IcsInfo::default(),
            cb: [0; 128],
            sf: [0; 128],
            quant: vec![0; FRAME],
            pulse: Pulse::default(),
            tns: Tns::default(),
        })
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

/// Synthesis state of one audio channel.
struct Channel {
    /// Noise generator state at the start of each noise band.
    noise_seed: [u32; 128],
    coef: Vec<f32>,
    overlap: Vec<f32>,
    prev_shape: u8,
    out: Vec<f32>,
    /// The channel was written by an element of the current frame.
    touched: bool,
}

impl Channel {
    fn new() -> Channel {
        Channel {
            noise_seed: [0; 128],
            coef: vec![0.0; FRAME],
            overlap: vec![0.0; FRAME],
            prev_shape: 0,
            out: vec![0.0; FRAME],
            touched: false,
        }
    }
}

/// A syntactic element that produces audio.
enum Element {
    /// SCE or LFE (`.2`) into channel `.0`.
    Single(usize, Box<IcsData>, bool),
    Pair(Box<PairData>),
}

struct PairData {
    /// Output channels; `None` for a pair the channel configuration has no room for
    /// (it is decoded into scratch channels and dropped).
    target: Option<(usize, usize)>,
    common_window: bool,
    ms_present: u32,
    ms_used: [bool; 128],
    a: Box<IcsData>,
    b: Box<IcsData>,
}

/// One parsed raw_data_block.
struct ParsedBlock {
    /// Sample rate and channel configuration announced by an ADTS header.
    adts: Option<(u32, u8)>,
    /// The elements parsed before `error` (if any) struck.
    elements: Vec<Element>,
    /// The SBR extension payload that follows each element.
    sbr: Vec<Option<SbrPayload>>,
    /// The stream configuration the block was parsed with.
    stream: StreamKey,
    /// A mono frame in a stream declared stereo: play it on both channels.
    mono_to_stereo: bool,
    error: Option<Error>,
    /// Steps the noise generator takes while the block is synthesised.
    noise_steps: u64,
}

/// The first decoding pass over one packet: everything read from the bitstream.
#[derive(Default)]
pub struct ParsedPacket {
    blocks: Vec<ParsedBlock>,
    /// The packet cannot be decoded beyond `blocks`.
    error: Option<Error>,
    /// Hash of the SBR payloads (identifies the packet to the linker).
    fingerprint: u64,
    linker: Option<Arc<Linker>>,
    /// The SBR parameters of the packet, once its place in the stream is known.
    linked: OnceLock<Arc<Linked>>,
}

/// What the SBR bitstream state depends on besides the payloads.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
struct StreamKey {
    core_rate: u32,
    core_channels: usize,
    /// Signalling of the AudioSpecificConfig: -1 unknown, 0 absent, 1 present.
    sbr: i8,
    ps: i8,
    ext_rate: u32,
}

/// SBR state of one block after linking.
struct LinkedBlock {
    /// The block is rendered through the SBR tool (twice the samples).
    sbr: bool,
    /// The single channel of the stream is played as (parametric) stereo.
    stereo: bool,
    /// Per element of the block.
    frames: Vec<Option<SbrFrame>>,
}

#[derive(Default)]
pub struct Linked {
    blocks: Vec<LinkedBlock>,
}

/// The sequential part of SBR decoding: the bitstream state of every element, and
/// whether the stream uses SBR at all. Packets are linked in stream order, each one
/// once; the results of the most recent ones are kept for decoders that are primed
/// with packets right before their chunk.
pub struct Linker {
    state: Mutex<LinkState>,
}

struct LinkState {
    next_seq: u32,
    recent: VecDeque<(u32, u64, Arc<Linked>)>,
    ignore_sbr: bool,
    /// A stream that started without SBR may switch it on after a configuration change.
    rearm: bool,
    key: Option<StreamKey>,
    sbr: i8,
    ps: i8,
    ext_rate: u32,
    /// The first frame with audio has been seen: implicit signalling is settled.
    locked: bool,
    /// By first output channel of the element.
    slots: Vec<Option<Box<SbrBits>>>,
}

const RECENT_LINKS: usize = 512;

impl Linker {
    fn new(ignore_sbr: bool, rearm: bool) -> Linker {
        Linker {
            state: Mutex::new(LinkState {
                next_seq: 0,
                recent: VecDeque::new(),
                ignore_sbr,
                rearm,
                key: None,
                sbr: -1,
                ps: -1,
                ext_rate: 0,
                locked: false,
                slots: Vec::new(),
            }),
        }
    }

    /// The SBR parameters of the packet with sequence number `seq`.
    fn link(&self, seq: u32, parsed: &ParsedPacket) -> Arc<Linked> {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(hit) = st.recent.iter().rev().find(|r| r.0 == seq && r.1 == parsed.fingerprint) {
            return hit.2.clone();
        }
        let behind = st.next_seq.wrapping_sub(seq);
        if behind != 0 && behind <= 64 {
            // An old packet whose result is gone (it is being decoded for priming
            // only): leave the stream state alone.
            let blocks = parsed.blocks.iter().map(|b| st.concealed(b)).collect();
            return Arc::new(Linked { blocks });
        }
        if behind != 0 {
            st.recent.clear();
        }
        let linked = Arc::new(Linked { blocks: parsed.blocks.iter().map(|b| st.link_block(b)).collect() });
        st.recent.push_back((seq, parsed.fingerprint, linked.clone()));
        if st.recent.len() > RECENT_LINKS {
            st.recent.pop_front();
        }
        st.next_seq = seq.wrapping_add(1);
        linked
    }
}

impl LinkState {
    fn configure(&mut self, key: StreamKey) {
        if self.key == Some(key) {
            return;
        }
        let first = self.key.is_none();
        self.key = Some(key);
        self.slots.clear();
        if !first && !self.rearm && self.sbr != 1 {
            // settled without SBR for good
            return;
        }
        self.sbr = if self.ignore_sbr { 0 } else { key.sbr };
        self.ext_rate = key.ext_rate;
        self.ps = if key.core_channels > 1 || self.sbr == 0 {
            0
        } else if self.sbr == 1 && key.ps == -1 {
            1
        } else {
            key.ps
        };
        self.locked = false;
    }

    fn slot(&mut self, c: usize, rate: u32) -> &mut SbrBits {
        if self.slots.len() <= c {
            self.slots.resize_with(c + 1, || None);
        }
        let slot = &mut self.slots[c];
        if slot.as_ref().is_none_or(|s| s.sample_rate() != rate) {
            *slot = Some(Box::new(SbrBits::new(rate)));
        }
        slot.as_mut().unwrap()
    }

    fn link_block(&mut self, b: &ParsedBlock) -> LinkedBlock {
        self.configure(b.stream);
        let key = b.stream;
        let rate = 2 * key.core_rate;
        for (el, payload) in b.elements.iter().zip(&b.sbr) {
            let (Some(payload), Some((c, id))) = (payload, el.sbr_slot()) else { continue };
            if self.ignore_sbr || self.sbr == 0 {
                continue;
            }
            if self.sbr == -1 && self.locked {
                // implicit SBR that first shows up after the first frame is not used
                continue;
            }
            if self.ps == -1 && !self.locked && key.core_channels == 1 {
                self.ps = 1;
            }
            self.sbr = 1;
            if self.ext_rate == 0 {
                self.ext_rate = rate;
            }
            let ps_allowed = self.ps != 0;
            self.slot(c, rate).extension(payload, id, ps_allowed);
        }
        let on = self.sbr == 1;
        let stereo = on && self.ps == 1 && key.core_channels == 1;
        let frames = b
            .elements
            .iter()
            .map(|el| match el.sbr_slot() {
                Some((c, id)) if on => Some(self.slot(c, rate).frame(id, stereo)),
                _ => None,
            })
            .collect();
        if !b.elements.is_empty() {
            self.locked = true;
        }
        LinkedBlock { sbr: on, stereo, frames }
    }

    /// A block whose SBR data is not available: upsampling only.
    fn concealed(&self, b: &ParsedBlock) -> LinkedBlock {
        let on = self.sbr == 1 && self.key == Some(b.stream);
        let stereo = on && self.ps == 1 && b.stream.core_channels == 1;
        let frames =
            b.elements.iter().map(|el| el.sbr_slot().filter(|_| on).map(|_| sbr::off_frame().clone())).collect();
        LinkedBlock { sbr: on, stereo, frames }
    }
}

impl Element {
    /// First output channel and element type, for elements that are played.
    fn sbr_slot(&self) -> Option<(usize, i8)> {
        match self {
            Element::Single(c, _, lfe) => Some((*c, if *lfe { sbr::ID_LFE } else { sbr::ID_SCE })),
            Element::Pair(p) => p.target.map(|(a, _)| (a, sbr::ID_CPE)),
        }
    }
}

/// Errors are not `Clone`; the decoder only raises these two kinds.
fn same_error(e: &Error) -> Error {
    match e {
        Error::Unsupported(m) => Error::unsupported(m.clone()),
        Error::InvalidData(m) => Error::invalid(m.clone()),
        other => Error::invalid(other.to_string()),
    }
}

const NOISE_SEED: u32 = 0x1f2e3d4c;

/// The spectrum is in 16 bit sample units; the IMDCT scales the output to ±1.0 (a
/// power of two, so exactly the samples a separate scaling pass would give).
const OUTPUT_GAIN: f32 = 1.0 / 32768.0;

#[inline]
fn noise_next(state: u32) -> u32 {
    state.wrapping_mul(1664525).wrapping_add(1013904223)
}

/// The noise generator state after `n` more steps.
fn noise_skip(mut state: u32, mut n: u64) -> u32 {
    let (mut mul, mut add) = (1664525u32, 1013904223u32);
    while n > 0 {
        if n & 1 == 1 {
            state = state.wrapping_mul(mul).wrapping_add(add);
        }
        add = add.wrapping_mul(mul.wrapping_add(1));
        mul = mul.wrapping_mul(mul);
        n >>= 1;
    }
    state
}

#[cfg(test)]
pub(crate) fn noise_skip_for_tests(state: u32, n: u64) -> u32 {
    noise_skip(state, n)
}

/// Is band `bi` of the second channel of a pair filled with the first channel's noise?
#[inline]
fn noise_is_correlated(first: &IcsData, ms_present: u32, ms_used: &[bool; 128], bi: usize) -> bool {
    ms_present != 0 && first.cb[bi] == NOISE_HCB && ms_used[bi]
}

/// Steps the noise generator takes for one channel. `partner` is the first channel of
/// a common-window pair with its M/S flags when `d` is the second one.
fn noise_steps(d: &IcsData, sr_idx: usize, partner: Option<(&IcsData, u32, &[bool; 128])>) -> u64 {
    let info = d.info;
    let swb: &[u16] = if info.seq == SEQ_SHORT { SWB_SHORT[sr_idx] } else { SWB_LONG[sr_idx] };
    let mut steps = 0u64;
    for g in 0..info.num_groups {
        for sfb in 0..info.max_sfb {
            let bi = d.band_index(g, sfb);
            if d.cb[bi] == NOISE_HCB
                && !partner.is_some_and(|(p, present, used)| noise_is_correlated(p, present, used, bi))
            {
                steps += info.group_len[g] as u64 * (swb[sfb + 1] - swb[sfb]) as u64;
            }
        }
    }
    steps
}

/// Read one sign bit for every non-zero magnitude in `mags` and store the signed
/// values in `out`.
#[inline(always)]
fn apply_signs<const N: usize>(r: &mut BitReader, mags: &[i32; N], out: &mut [i32]) {
    let count = mags.iter().map(|&m| (m != 0) as u32).sum::<u32>();
    // the sign bits, first one in bit 31
    let mut bits = ((r.peek(count) as u64) << (32 - count)) as u32;
    r.consume(count);
    for (o, &m) in out.iter_mut().zip(mags) {
        let nz = (m != 0) as u32;
        let neg = ((bits >> 31) & nz) as i32;
        *o = (m ^ -neg) + neg;
        bits <<= nz;
    }
}

/// What the bitstream parser needs to know about the stream.
#[derive(Clone, Copy)]
struct ParseCtx {
    sr_idx: usize,
    tabs: &'static DecodeTables,
    /// Size of the raw_data_block being decoded.
    total_bits: usize,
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
    /// Rate of the AAC-LC core.
    sample_rate: u32,
    sr_idx: usize,
    map: ChannelMap,
    /// SBR / PS signalling of the AudioSpecificConfig: -1 unknown, 0 absent, 1 present.
    sbr: i8,
    ps: i8,
    /// Output rate with SBR, when signalled.
    ext_rate: u32,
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
    parse_asc_bits(&mut BitReader::new(asc), true, ignore_sbr)
}

/// Read an AudioSpecificConfig of unknown length (as LATM embeds it), leaving the
/// reader right after it.
pub(crate) fn audio_specific_config_bits(r: &mut BitReader) -> Result<()> {
    parse_asc_bits(r, false, false).map(|_| ())
}

/// `sync_extension`: the config ends with the data, so backward compatible SBR / PS
/// signalling may follow the core configuration.
fn parse_asc_bits(r: &mut BitReader, sync_extension: bool, ignore_sbr: bool) -> Result<Config> {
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
    let mut aot = read_aot(r)?;
    let mut rate = read_rate(r)?;
    let chan_config = r.read(4)? as u8;
    let (mut sbr, mut ps, mut ext_rate) = (-1i8, -1i8, 0u32);
    // (object type 29 followed by this bit pattern is an old MP3onMP4 draft, not PS)
    if aot == 5 || (aot == 29 && !(r.peek(3) & 0x03 != 0 && r.peek(9) & 0x3f == 0)) {
        // explicit hierarchical signalling: the extension rate and the core object follow
        if aot == 29 {
            ps = 1;
        }
        sbr = 1;
        ext_rate = read_rate(r)?;
        aot = read_aot(r)?;
    }
    if aot != 2 {
        return Err(Error::unsupported(format!("aac: audio object type {aot} is not supported (AAC-LC, HE-AAC)")));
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
        parse_pce(r)?
    } else {
        ChannelMap::for_config(chan_config)
            .ok_or_else(|| Error::unsupported(format!("aac: channel configuration {chan_config} is not supported")))?
    };
    if map.channels == 0 || map.channels > 64 {
        return Err(Error::invalid("aac: invalid channel count"));
    }
    // backward compatible explicit signalling: a sync extension after the core config
    if sbr != 1 && sync_extension {
        while r.bits_left() > 15 {
            if r.peek(11) != 0x2b7 {
                r.skip(1);
                continue;
            }
            r.skip(11);
            if read_aot(r)? == 5 {
                sbr = r.read(1)? as i8;
                if sbr == 1 {
                    ext_rate = read_rate(r)?;
                    if ext_rate == rate {
                        sbr = -1;
                    }
                }
            }
            if r.bits_left() > 11 && r.read(11)? == 0x548 {
                ps = r.read(1)? as i8;
            }
            break;
        }
    }
    if sbr == 0 || map.channels > 1 {
        ps = 0;
    }
    if ignore_sbr {
        sbr = 0;
        ps = 0;
    }
    if sbr == 1 && ext_rate <= rate {
        return Err(Error::unsupported("aac: down-sampled SBR is not supported"));
    }
    if rate > 192_000 {
        rate = 192_000;
    }
    Ok(Config { sample_rate: rate, sr_idx: sr_index_for(rate), map, sbr, ps, ext_rate })
}

/// Skip dynamic_range_info() (after the extension type).
fn skip_dynamic_range(r: &mut BitReader) -> Result<()> {
    let mut bands = 1;
    if r.read(1)? != 0 {
        r.read(8)?; // pce_instance_tag, reserved
    }
    if r.read(1)? != 0 {
        // excluded channels, 7 at a time
        let mut n = 0;
        loop {
            r.read(7)?;
            n += 7;
            if n >= 57 || r.read(1)? == 0 {
                break;
            }
        }
    }
    if r.read(1)? != 0 {
        bands += r.read(4)?;
        r.read(4)?; // interpolation scheme
        for _ in 0..bands {
            r.read(8)?;
        }
    }
    if r.read(1)? != 0 {
        r.read(8)?; // program reference level
    }
    for _ in 0..bands {
        r.read(8)?;
    }
    Ok(())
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
    /// Frames rendered through the SBR tool, and those of them with parametric stereo.
    pub sbr_frames: u64,
    pub ps_frames: u64,
    /// Elements whose high band was reconstructed (not just upsampled).
    pub sbr_hf_elements: u64,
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
    tabs: &'static DecodeTables,
    chans: Vec<Channel>,
    mdct_long: Mdct,
    mdct_short: Mdct,
    /// Rising window halves: [shape][0 = long, 1 = short].
    windows: [[Vec<f32>; 2]; 2],
    scratch: Vec<f32>,
    scratch2: Vec<f32>,
    random: u32,
    linker: Arc<Linker>,
    /// Packets linked by this decoder itself (sequential use).
    seq: u32,
    /// SBR signal state by first output channel of the element.
    sbr_synth: Vec<Option<Box<SbrSynth>>>,
    /// Output of the SBR tool: 2048 samples per channel.
    sbr_out: Vec<Vec<f32>>,
    /// Leave the second half of rendering a mono channel as stereo (parametric stereo,
    /// synthesis) to the [`AacStage`]: no priming restores the state of that half, so a
    /// decoder that works on a chunk of the stream must not run it.
    defer_stereo: bool,
    /// The block being rendered is finished by the stage, from this if there is one.
    stereo_job: Option<Option<StereoJob>>,
    /// What the last packet parsed to.
    #[cfg(test)]
    last: ParsedPacket,
    // output
    frames: VecDeque<Frame>,
    stage: AacStage,
    flushed: bool,
}

/// Timestamps and removal of the encoder delay (`CodecParameters::initial_padding`).
struct AacStage {
    skip: usize,
    /// `skip` still counts samples at the rate of the stream parameters.
    skip_at_param_rate: bool,
    /// Sample rate the container announced (0 = unknown); the encoder delay is given
    /// in samples at that rate, which for SBR streams may be the core coder's.
    param_rate: u32,
    initial_padding: usize,
    base_pts: i64,
    since: i64,
    tb: Rational,
    anchored: bool,
    first_pts: Option<i64>,
    after_reset: bool,
    /// Finishes the frames a decoder with [`AacDecoder::defer_stereo`] left open.
    stereo: Option<Box<StereoBack>>,
    /// Its output; a frame without an SBR element repeats it.
    stereo_out: StereoOut,
}

/// One frame of priming restores the overlap-add state of AAC-LC.
const CHUNKS_LC: ChunkConfig = ChunkConfig { max_warmup: 1, warmup: |context| context.len(), min_chunk: 8 };

/// With SBR the state reaches further back: the envelope adjuster of a frame uses the
/// subband samples and gains of the frame before it, whose analysis needs the core
/// output of the one before that, which overlaps with a third. Four frames of priming
/// leave one to spare.
const CHUNKS_SBR: ChunkConfig = ChunkConfig { max_warmup: 4, warmup: |context| context.len(), min_chunk: 12 };

pub fn make_decoder(params: &CodecParameters, opts: &Options) -> Result<Box<dyn Decoder>> {
    // fails here for configurations the decoder does not support
    let probe = AacDecoder::new(params, opts)?;
    Ok(Box::new(AutoDecoder {
        params: params.clone(),
        opts: opts.clone(),
        probe: Some(probe),
        probe_seq: 0,
        inner: None,
        latm: None,
        started: false,
        original: None,
        retired: VecDeque::new(),
        flushed: false,
    }))
}

/// Picks the decoding strategy when the stream shows what it is:
///
/// * AAC-LC: chunks on all cores, primed with one frame;
/// * HE-AAC: the same with four frames of priming;
/// * HE-AAC with a single core channel, which may carry parametric stereo (its
///   configuration rarely says, and the data may start with any SBR header): chunks
///   up to the subband samples of the mono signal, then in stream order on the
///   caller's thread. The decorrelator of that tool is a recursive filter; no finite
///   priming restores its state exactly, and chunked output must not differ from
///   sequential output. So the chunks stop in front of it
///   ([`AacDecoder::defer_stereo`]) and the stage runs it and the synthesis
///   filterbanks over the whole stream.
///
/// It also takes LOAS / LATM framing apart (MPEG-TS stream type 0x11), whose stream
/// configuration travels in band.
struct AutoDecoder {
    params: CodecParameters,
    opts: Options,
    probe: Option<AacDecoder>,
    probe_seq: u32,
    inner: Option<Box<dyn Decoder>>,
    /// `Some` for a LOAS stream.
    latm: Option<LatmState>,
    started: bool,
    /// The configuration the stream came with, while frames with their own headers have
    /// replaced it.
    original: Option<CodecParameters>,
    /// Frames of a decoder that was replaced after a configuration change.
    retired: VecDeque<Frame>,
    flushed: bool,
}

/// How a stream is decoded: with the SBR tool, and with its stereo half in stream order.
struct Plan {
    sbr: bool,
    ordered: bool,
}

impl AutoDecoder {
    /// Look at the first packet of a stream whose decoder is not built yet.
    fn plan(&mut self, packet: &Packet) -> Result<Plan> {
        let ignore_sbr = self.opts.get_bool("ignore_sbr", false);
        if self.probe.is_none() {
            self.probe = Some(AacDecoder::new(&self.params, &self.opts)?);
            self.probe_seq = 0;
        }
        let probe = self.probe.as_mut().unwrap();
        let parsed = probe.parse_packet(&packet.data);
        probe.link(&parsed, self.probe_seq);
        self.probe_seq = self.probe_seq.wrapping_add(1);
        let Some(cfg) = &probe.cfg else {
            return Ok(Plan { sbr: false, ordered: false });
        };
        let sbr = !ignore_sbr && (cfg.sbr == 1 || parsed.blocks.iter().any(|b| b.sbr.iter().any(|p| p.is_some())));
        Ok(Plan { sbr, ordered: sbr && cfg.map.channels == 1 })
    }

    /// Build the decoder.
    fn build(&mut self, Plan { sbr, ordered }: Plan) -> Result<()> {
        let ignore_sbr = self.opts.get_bool("ignore_sbr", false);
        self.probe = None;
        let threads = chunkdec::thread_budget(&self.opts);
        let chunks = if sbr { CHUNKS_SBR } else { CHUNKS_LC };
        // A stream that starts as AAC-LC is primed for AAC-LC only: it stays that.
        let linker = Arc::new(Linker::new(ignore_sbr, sbr));
        let (params, opts) = (self.params.clone(), self.opts.clone());
        let stage = AacStage::new(&params);
        let make = move || {
            let mut d = AacDecoder::with_linker(&params, &opts, linker.clone())?;
            d.defer_stereo = ordered;
            Ok(d)
        };
        self.inner = Some(Box::new(ChunkedDecoder::new(make, stage, chunks, threads)?));
        Ok(())
    }

    /// A stream may go on with another rate or other channels (a broadcast, files joined end
    /// to end). Demuxers then leave the frames their ADTS headers; frames without one are
    /// like the start of the stream.
    fn follow_header(&mut self, data: &[u8]) {
        let base = self.original.as_ref().unwrap_or(&self.params);
        // (nothing to compare with, or a configuration that a header cannot express)
        if base.extradata.len() < 2 || !(2..=4).contains(&(base.extradata[0] >> 3)) {
            return;
        }
        let header = parse_adts(data).filter(|h| h.frame_len == data.len() && h.channel_config != 0);
        let asc = header.map(|h| {
            let rate = AAC_SAMPLE_RATES.iter().position(|r| *r == h.sample_rate).unwrap_or(4) as u8;
            vec![(h.object_type << 3) | (rate >> 1), (rate << 7) | (h.channel_config << 3)]
        });
        let like_base = asc.as_ref().is_none_or(|a| a[0] == base.extradata[0] && a[1] == base.extradata[1] & 0xf8);
        if like_base {
            if let Some(p) = self.original.take() {
                self.retire();
                self.params = p;
            }
            return;
        }
        let (Some(h), Some(asc)) = (header, asc) else { return };
        if self.params.extradata != asc {
            self.retire();
            self.original.get_or_insert_with(|| self.params.clone());
            self.params.extradata = asc;
            self.params.sample_rate = h.sample_rate;
            self.params.channels = if h.channel_config == 7 { 8 } else { h.channel_config as u16 };
            self.params.channel_mask = 0;
        }
    }

    fn send_raw(&mut self, packet: &Packet) -> Result<()> {
        if self.inner.is_none() {
            let plan = self.plan(packet)?;
            self.build(plan)?;
        }
        self.inner.as_mut().unwrap().send_packet(packet)
    }

    /// Let the current decoder finish and keep its frames.
    fn retire(&mut self) {
        if let Some(mut old) = self.inner.take() {
            let _ = old.flush();
            while let Ok(f) = old.receive_frame() {
                self.retired.push_back(f);
            }
        }
        self.probe = None;
    }

    fn send_loas(&mut self, packet: &Packet) -> Result<()> {
        let Some(elements) = latm::loas_frames(&packet.data) else {
            return Err(Error::invalid("aac: broken LOAS framing"));
        };
        let mut result = Ok(());
        let mut first = true;
        for element in elements {
            let state = self.latm.as_mut().unwrap();
            let frames = match state.mux_element(element) {
                Ok(f) => f,
                Err(e) => {
                    result = Err(e);
                    continue;
                }
            };
            if !state.asc.is_empty() && state.asc != self.params.extradata {
                let asc = state.asc.clone();
                self.retire();
                self.params.extradata = asc;
            }
            for data in frames {
                if data.is_empty() {
                    continue;
                }
                let mut raw = packet.clone();
                raw.data = data;
                if !first {
                    // the frames of one packet follow each other
                    raw.pts = None;
                    raw.dts = None;
                }
                first = false;
                if let Err(e) = self.send_raw(&raw) {
                    result = Err(e);
                }
            }
        }
        result
    }
}

impl Decoder for AutoDecoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        if packet.data.is_empty() {
            return Ok(());
        }
        if !self.started {
            self.started = true;
            if latm::loas_frames(&packet.data).is_some() {
                self.latm = Some(LatmState::default());
            }
        }
        if self.latm.is_some() {
            self.send_loas(packet)
        } else {
            self.follow_header(&packet.data);
            self.send_raw(packet)
        }
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        if let Some(f) = self.retired.pop_front() {
            return Ok(f);
        }
        match &mut self.inner {
            Some(inner) => inner.receive_frame(),
            None if self.flushed => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }

    fn flush(&mut self) -> Result<()> {
        self.flushed = true;
        match &mut self.inner {
            Some(inner) => inner.flush(),
            None => Ok(()),
        }
    }

    fn reset(&mut self) {
        self.flushed = false;
        self.retired.clear();
        if self.inner.is_none() {
            self.probe = None;
        }
        if let Some(inner) = &mut self.inner {
            inner.reset();
        }
    }
}

/// What a stream is, as far as its configuration and first packet tell: the facts a
/// prober reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamInfo {
    /// MPEG-4 audio object type of the stream minus one: 1 = LC, 4 = HE-AAC,
    /// 28 = HE-AAC v2.
    pub profile: i32,
    /// Output sample rate.
    pub sample_rate: u32,
    /// Output channels.
    pub channels: u16,
}

/// Inspect a stream the way the decoder will treat it. `extradata` is the
/// AudioSpecificConfig (may be empty for ADTS and LOAS), `first_packet` the first
/// packet of the stream. Implicitly signalled SBR only shows in the packet.
pub fn stream_info(params: &CodecParameters, first_packet: &[u8]) -> Result<StreamInfo> {
    let mut params = params.clone();
    let mut packet = first_packet.to_vec();
    if let Some(elements) = latm::loas_frames(first_packet) {
        let mut state = LatmState::default();
        let frames = state.mux_element(elements[0])?;
        if state.asc.is_empty() {
            return Err(Error::invalid("aac: no LATM stream configuration in the first packet"));
        }
        params.extradata = state.asc;
        packet = frames.into_iter().next().unwrap_or_default();
    }
    let mut dec = AacDecoder::new(&params, &Options::new())?;
    let parsed = dec.parse_packet(&packet);
    let cfg = dec.cfg.as_ref().ok_or_else(|| Error::invalid("aac: no stream configuration"))?;
    dec.link(&parsed, 0);
    let block = parsed.linked.get().and_then(|l| l.blocks.first());
    let sbr = block.map_or(cfg.sbr == 1, |b| b.sbr);
    let stereo = block.map_or(cfg.sbr == 1 && cfg.map.channels == 1 && cfg.ps != 0, |b| b.stereo);
    let ps_data = block.is_some_and(|b| b.frames.iter().flatten().any(|f| f.ps.is_some()));
    let profile = if !sbr {
        1
    } else if cfg.ps == 1 || ps_data || (stereo && cfg.sbr != 1) {
        28
    } else {
        4
    };
    Ok(StreamInfo {
        profile,
        sample_rate: if sbr { 2 * cfg.sample_rate } else { cfg.sample_rate },
        channels: if stereo { 2 } else { cfg.map.channels as u16 },
    })
}

impl AacDecoder {
    pub fn new(params: &CodecParameters, opts: &Options) -> Result<AacDecoder> {
        let ignore_sbr = opts.get_bool("ignore_sbr", false);
        Self::with_linker(params, opts, Arc::new(Linker::new(ignore_sbr, true)))
    }

    fn with_linker(params: &CodecParameters, opts: &Options, linker: Arc<Linker>) -> Result<AacDecoder> {
        let ignore_sbr = opts.get_bool("ignore_sbr", false);
        let mut d = AacDecoder {
            stats: ToolStats::default(),
            cfg: None,
            cfg_from_extradata: false,
            fallback: (params.sample_rate, params.channels),
            tabs: decode_tables(),
            chans: Vec::new(),
            mdct_long: Mdct::new(1024),
            mdct_short: Mdct::new(128),
            windows: [[sine_window(1024), sine_window(128)], [kbd_window(1024, 4.0), kbd_window(128, 6.0)]],
            scratch: vec![0.0; 2 * FRAME],
            scratch2: vec![0.0; 2 * FRAME],
            random: NOISE_SEED,
            linker,
            seq: 0,
            sbr_synth: Vec::new(),
            sbr_out: Vec::new(),
            defer_stereo: false,
            stereo_job: None,
            #[cfg(test)]
            last: ParsedPacket::default(),
            frames: VecDeque::new(),
            stage: AacStage::new(params),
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
        self.set_config(Config { sample_rate, sr_idx: sr_index_for(sample_rate), map, sbr: -1, ps: -1, ext_rate: 0 });
        Ok(())
    }
}

impl ParseCtx {
    fn ics_info(&self, r: &mut BitReader) -> Result<IcsInfo> {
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
            if info.max_sfb > SWB_SHORT[self.sr_idx].len() - 1 {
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
            if info.max_sfb > SWB_LONG[self.sr_idx].len() - 1 {
                return Err(Error::invalid("aac: max_sfb exceeds the number of long bands"));
            }
        }
        Ok(info)
    }

    /// individual_channel_stream() into `ch`. `shared` is the ics_info of a
    /// common-window pair.
    fn ics(&self, r: &mut BitReader, ch: &mut IcsData, shared: Option<IcsInfo>) -> Result<()> {
        let global_gain = r.read(8)? as i32;
        let info = match shared {
            Some(i) => i,
            None => self.ics_info(r)?,
        };
        let sr_idx = self.sr_idx;
        let tabs = self.tabs;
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

        // spectral_data (`ch.quant` starts out zeroed)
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
                                let s = book.decode(r) as usize;
                                q.copy_from_slice(&tabs.quad_signed[s.min(80)]);
                            }
                        }
                        3 | 4 => {
                            for q in out.chunks_exact_mut(4) {
                                let s = book.decode(r) as usize;
                                apply_signs(r, &tabs.quad_unsigned[s.min(80)], q);
                            }
                        }
                        5 | 6 => {
                            for q in out.chunks_exact_mut(2) {
                                let s = book.decode(r) as usize;
                                q.copy_from_slice(&tabs.pair_signed[s.min(80)]);
                            }
                        }
                        7 | 8 => {
                            for q in out.chunks_exact_mut(2) {
                                let s = book.decode(r) as i32;
                                apply_signs(r, &[s >> 3, s & 7], q);
                            }
                        }
                        9 | 10 => {
                            for q in out.chunks_exact_mut(2) {
                                let s = book.decode(r) as i32;
                                apply_signs(r, &[s / 13, s % 13], q);
                            }
                        }
                        _ => {
                            for q in out.chunks_exact_mut(2) {
                                let s = book.decode(r) as i32;
                                let v = [s / 17, s % 17];
                                apply_signs(r, &v, q);
                                for (x, &m) in q.iter_mut().zip(&v) {
                                    if m == 16 {
                                        // escape: N ones, a zero, then N + 4 bits
                                        let n = (!(r.peek(9) << 23)).leading_zeros();
                                        if n > 8 {
                                            return Err(Error::invalid("aac: invalid escape sequence"));
                                        }
                                        r.consume(n + 1);
                                        let e = (1 << (n + 4)) + r.peek(n + 4) as i32;
                                        r.consume(n + 4);
                                        *x = if *x < 0 { -e } else { e };
                                    }
                                }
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

    /// Skip a coupling channel element (its gains are not applied).
    fn skip_cce(&self, r: &mut BitReader) -> Result<()> {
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
        let mut ch = IcsData::new();
        self.ics(r, &mut ch, None)?;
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
    }

    /// channel_pair_element() after its instance tag.
    fn pair(&self, r: &mut BitReader, target: Option<(usize, usize)>) -> Result<Box<PairData>> {
        let mut pair = Box::new(PairData {
            target,
            common_window: r.read(1)? != 0,
            ms_present: 0,
            ms_used: [false; 128],
            a: IcsData::new(),
            b: IcsData::new(),
        });
        let mut shared = None;
        if pair.common_window {
            let info = self.ics_info(r)?;
            pair.ms_present = r.read(2)?;
            let short = info.seq == SEQ_SHORT;
            match pair.ms_present {
                1 => {
                    for g in 0..info.num_groups {
                        for sfb in 0..info.max_sfb {
                            let bi = if short { g * 16 + sfb } else { sfb };
                            pair.ms_used[bi] = r.read(1)? != 0;
                        }
                    }
                }
                2 => pair.ms_used = [true; 128],
                3 => return Err(Error::invalid("aac: reserved ms_mask_present value")),
                _ => {}
            }
            shared = Some(info);
        }
        self.ics(r, &mut pair.a, shared)?;
        self.ics(r, &mut pair.b, shared)?;
        Ok(pair)
    }
}

impl AacDecoder {
    // ------------------------------------------------------------------ parsing

    /// Parse one raw_data_block. Parsing stops at the first error; the elements before
    /// it are kept (they are synthesised, as a sequential decoder would have done).
    fn parse_block(&mut self, data: &[u8], adts: Option<(u32, u8)>) -> ParsedBlock {
        let cfg = self.cfg.as_ref().unwrap();
        let stream = StreamKey {
            core_rate: cfg.sample_rate,
            core_channels: cfg.map.channels,
            sbr: cfg.sbr,
            ps: cfg.ps,
            ext_rate: cfg.ext_rate,
        };
        let mut block = ParsedBlock {
            adts,
            elements: Vec::new(),
            sbr: Vec::new(),
            stream,
            mono_to_stereo: false,
            error: None,
            noise_steps: 0,
        };
        // a truncated frame is corrupt data, not the end of the stream
        block.error = self.parse_elements(data, &mut block).err().map(|e| match e {
            Error::Eof => Error::invalid("aac: truncated frame"),
            e => e,
        });
        let sr_idx = self.cfg.as_ref().unwrap().sr_idx;
        block.noise_steps = block
            .elements
            .iter()
            .map(|e| match e {
                Element::Single(_, d, _) => noise_steps(d, sr_idx, None),
                Element::Pair(p) => {
                    let partner = if p.common_window { Some((&*p.a, p.ms_present, &p.ms_used)) } else { None };
                    noise_steps(&p.a, sr_idx, None) + noise_steps(&p.b, sr_idx, partner)
                }
            })
            .sum();
        block
    }

    fn parse_elements(&mut self, data: &[u8], block: &mut ParsedBlock) -> Result<()> {
        let mut r = BitReader::new(data);
        let total = data.len() * 8;
        let cfg = self.cfg.as_ref().unwrap();
        let ctx = ParseCtx { sr_idx: cfg.sr_idx, tabs: self.tabs, total_bits: total };
        let map = &cfg.map;
        let nch = map.channels;
        let (mut n_sce, mut n_cpe, mut n_lfe) = (0usize, 0usize, 0usize);
        // the element an SBR payload belongs to: the one right before it
        let mut last_element: Option<usize> = None;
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
                        block.mono_to_stereo = true;
                    }
                    if id == ID_SCE {
                        n_sce += 1;
                    } else {
                        n_lfe += 1;
                    }
                    let mut ics = IcsData::new();
                    ctx.ics(&mut r, &mut ics, None)?;
                    // elements the configuration has no channel for are dropped
                    if let Some(c) = target.filter(|&c| c < nch) {
                        block.elements.push(Element::Single(c, ics, id == ID_LFE));
                        block.sbr.push(None);
                        last_element = Some(block.elements.len() - 1);
                    } else {
                        last_element = None;
                    }
                }
                ID_CPE => {
                    let tag = r.read(4)?;
                    let target = if !map.by_tag.is_empty() {
                        map.by_tag.iter().find(|e| e.0 == Kind::Cpe && e.1 == tag).map(|e| (e.2, e.2 + 1))
                    } else {
                        map.cpe.get(n_cpe).copied()
                    };
                    n_cpe += 1;
                    let pair = ctx.pair(&mut r, target.filter(|&(a, b)| a < nch && b < nch))?;
                    last_element = pair.target.map(|_| block.elements.len());
                    block.elements.push(Element::Pair(pair));
                    block.sbr.push(None);
                }
                ID_CCE => {
                    self.stats.coupling_elements += 1;
                    r.read(4)?;
                    ctx.skip_cce(&mut r)?;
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
                    self.stats.fill_elements += 1;
                    let mut count = r.read(4)? as usize;
                    if count == 15 {
                        count += (r.read(8)? as usize).saturating_sub(1);
                    }
                    if count > 0 {
                        if r.bits_left() < count * 8 {
                            return Err(Error::invalid("aac: truncated fill element"));
                        }
                        // extension payloads; only dynamic range data can be followed by another
                        let end = r.position() + count * 8;
                        while r.position() + 4 <= end {
                            let ext = r.read(4)?;
                            if ext == EXT_DYNAMIC_RANGE {
                                skip_dynamic_range(&mut r)?;
                                if r.position() > end {
                                    break;
                                }
                                continue;
                            }
                            if ext == EXT_SBR_DATA || ext == EXT_SBR_DATA_CRC {
                                if let Some(i) = last_element {
                                    let bits = end - r.position();
                                    block.sbr[i] = Some(SbrPayload {
                                        data: copy_bits(data, r.position(), bits),
                                        bits,
                                        crc: ext == EXT_SBR_DATA_CRC,
                                    });
                                }
                            }
                            break;
                        }
                        r.seek(end);
                    }
                }
            }
            if r.position() > total {
                return Err(Error::invalid("aac: frame data exhausted"));
            }
        }
        Ok(())
    }

    /// The configuration for packets without an ADTS header when there is no extradata.
    fn configure_fallback(&mut self) -> Result<()> {
        if self.cfg.is_some() {
            return Ok(());
        }
        let (rate, channels) = self.fallback;
        let cfg = match channels {
            1..=6 => channels as u8,
            8 => 7,
            _ => 0,
        };
        self.configure_basic(rate, cfg)
    }

    /// First pass: read everything the packet's bitstream holds.
    pub fn parse_packet(&mut self, data: &[u8]) -> ParsedPacket {
        let mut out = self.parse_blocks(data);
        let mut hash = 0xcbf2_9ce4_8422_2325u64 ^ data.len() as u64;
        for payload in out.blocks.iter().flat_map(|b| b.sbr.iter().flatten()) {
            for &byte in &payload.data {
                hash = (hash ^ byte as u64).wrapping_mul(0x0100_0000_01b3);
            }
        }
        out.fingerprint = hash;
        out.linker = Some(self.linker.clone());
        out
    }

    fn parse_blocks(&mut self, data: &[u8]) -> ParsedPacket {
        let mut out = ParsedPacket::default();
        // ADTS framed? The frame lengths must tile the packet exactly.
        let mut adts = false;
        let mut off = 0;
        while off < data.len() {
            match parse_adts(&data[off..]) {
                Some(h) if off + h.frame_len <= data.len() => {
                    adts = true;
                    off += h.frame_len;
                }
                _ => {
                    adts = false;
                    break;
                }
            }
        }
        if !adts {
            match self.configure_fallback() {
                Ok(()) => out.blocks.push(self.parse_block(data, None)),
                Err(e) => out.error = Some(e),
            }
            return out;
        }
        let mut off = 0;
        while let Some(h) = parse_adts(&data[off.min(data.len())..]) {
            let mut announced = None;
            if !self.cfg_from_extradata {
                if h.object_type != 2 {
                    out.error = Some(Error::unsupported(format!(
                        "aac: audio object type {} is not supported (AAC-LC only)",
                        h.object_type
                    )));
                    return out;
                }
                if let Err(e) = self.configure_basic(h.sample_rate, h.channel_config) {
                    out.error = Some(e);
                    return out;
                }
                announced = Some((h.sample_rate, h.channel_config));
            }
            out.blocks.push(self.parse_block(&data[off + h.header_len..off + h.frame_len], announced));
            off += h.frame_len;
        }
        out
    }

    // ------------------------------------------------------------------ synthesis

    /// Inverse quantisation and noise substitution of channel `c`. `partner` is the
    /// first channel of a common-window pair with its M/S flags when `c` is the second.
    fn dequantise(&mut self, c: usize, d: &IcsData, partner: Option<(usize, &IcsData, u32, &[bool; 128])>) {
        let sr_idx = self.cfg.as_ref().unwrap().sr_idx;
        let dq = dequant();
        // noise seeds of the partner channel for correlated noise
        let mut partner_seed = [0u32; 128];
        let mut partner_noise = [false; 128];
        if let Some((p, first, ms_present, ms_used)) = partner {
            for bi in 0..128 {
                partner_noise[bi] = noise_is_correlated(first, ms_present, ms_used, bi);
            }
            partner_seed = self.chans[p].noise_seed;
        }
        let ch = &mut self.chans[c];
        let info = d.info;
        let short = info.seq == SEQ_SHORT;
        let swb: &[u16] = if short { SWB_SHORT[sr_idx] } else { SWB_LONG[sr_idx] };
        ch.coef.fill(0.0);
        let mut w0 = 0usize;
        for g in 0..info.num_groups {
            let gl = info.group_len[g] as usize;
            for sfb in 0..info.max_sfb {
                let bi = d.band_index(g, sfb);
                let cb = d.cb[bi];
                let (lo, hi) = (swb[sfb] as usize, swb[sfb + 1] as usize);
                if cb == NOISE_HCB {
                    self.stats.noise_bands += 1;
                    let mut state = if partner_noise[bi] { partner_seed[bi] } else { self.random };
                    ch.noise_seed[bi] = state;
                    let target = pow2_quarter(d.sf[bi] as i32);
                    for w in w0..w0 + gl {
                        let base = if short { w * 128 } else { 0 };
                        let out = &mut ch.coef[base + lo..base + hi];
                        let mut energy = 0.0f32;
                        for v in out.iter_mut() {
                            state = noise_next(state);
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
                    let gain = pow2_quarter(d.sf[bi] as i32 - 100);
                    for w in w0..w0 + gl {
                        let base = if short { w * 128 } else { 0 };
                        for (v, &q) in ch.coef[base + lo..base + hi].iter_mut().zip(&d.quant[base + lo..base + hi]) {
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
        if d.pulse.present && !short {
            let gain = pow2_quarter(-100);
            for sfb in 0..swb.len() - 1 {
                if sfb < info.max_sfb && d.cb[sfb] != ZERO_HCB {
                    continue;
                }
                for k in swb[sfb] as usize..swb[sfb + 1] as usize {
                    let q = d.quant[k];
                    if q != 0 {
                        let m = (q.unsigned_abs() as f32).powf(4.0 / 3.0) * gain;
                        ch.coef[k] = if q < 0 { -m } else { m };
                    }
                }
            }
        }
    }

    /// M/S and intensity stereo of the pair `(a, b)`.
    fn stereo(&mut self, (a, b): (usize, usize), pair: &PairData) {
        let (da, db) = (&*pair.a, &*pair.b);
        let (common_window, ms_present, ms_used) = (pair.common_window, pair.ms_present, &pair.ms_used);
        let sr_idx = self.cfg.as_ref().unwrap().sr_idx;
        let stats = &mut self.stats;
        let (l, r) = if a < b {
            let (x, y) = self.chans.split_at_mut(b);
            (&mut x[a], &mut y[0])
        } else {
            let (x, y) = self.chans.split_at_mut(a);
            (&mut y[0], &mut x[b])
        };
        let info = db.info;
        let short = info.seq == SEQ_SHORT;
        let swb: &[u16] = if short { SWB_SHORT[sr_idx] } else { SWB_LONG[sr_idx] };
        let mut w0 = 0usize;
        for g in 0..info.num_groups {
            let gl = info.group_len[g] as usize;
            for sfb in 0..info.max_sfb {
                let bi = db.band_index(g, sfb);
                let cb_r = db.cb[bi];
                let (lo, hi) = (swb[sfb] as usize, swb[sfb + 1] as usize);
                if cb_r == INTENSITY_HCB || cb_r == INTENSITY_HCB2 {
                    let mut sign = if cb_r == INTENSITY_HCB { 1.0f32 } else { -1.0 };
                    if ms_present == 1 && ms_used[bi] {
                        sign = -sign;
                    }
                    stats.intensity_bands += 1;
                    let scale = sign * pow2_quarter(-(db.sf[bi] as i32));
                    for w in w0..w0 + gl {
                        let base = if short { w * 128 } else { 0 };
                        for (d, &s) in r.coef[base + lo..base + hi].iter_mut().zip(&l.coef[base + lo..base + hi]) {
                            *d = s * scale;
                        }
                    }
                } else if common_window && ms_present != 0 && ms_used[bi] && da.cb[bi] <= ESC_HCB && cb_r <= ESC_HCB {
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
    fn apply_tns(&mut self, c: usize, d: &IcsData) {
        if !d.tns.present {
            return;
        }
        let sr_idx = self.cfg.as_ref().unwrap().sr_idx;
        let ch = &mut self.chans[c];
        let info = d.info;
        let short = info.seq == SEQ_SHORT;
        let swb: &[u16] = if short { SWB_SHORT[sr_idx] } else { SWB_LONG[sr_idx] };
        let num_swb = swb.len() - 1;
        let max_bands = if short { TNS_MAX_BANDS_SHORT[sr_idx] } else { TNS_MAX_BANDS_LONG[sr_idx] };
        let limit = max_bands.min(info.max_sfb).min(num_swb);
        for w in 0..info.num_windows {
            let base = if short { w * 128 } else { 0 };
            let mut bottom = num_swb;
            for f in 0..d.tns.n_filt[w] as usize {
                let filt = d.tns.filt[w][f];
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
    fn synthesise(&mut self, c: usize, d: &IcsData) {
        /// `out[n] = ov[n] + y[n] · w[n]`
        fn overlap_add(out: &mut [f32], ov: &[f32], y: &[f32], w: &[f32]) {
            for (((o, &v), &y), &w) in out.iter_mut().zip(ov).zip(y).zip(w) {
                *o = v + y * w;
            }
        }
        /// `ov[n] = y[n] · w[len-1-n]`
        fn falling(ov: &mut [f32], y: &[f32], w: &[f32]) {
            for ((o, &y), &w) in ov.iter_mut().zip(y).zip(w.iter().rev()) {
                *o = y * w;
            }
        }
        let ch = &mut self.chans[c];
        let seq = d.info.seq;
        let shape = (d.info.shape & 1) as usize;
        let prev = (ch.prev_shape & 1) as usize;
        let y = &mut self.scratch[..2 * FRAME];
        let out = &mut ch.out[..FRAME];
        let ov = &mut ch.overlap[..FRAME];
        let coef = &ch.coef[..FRAME];
        if seq == SEQ_SHORT {
            let buf = &mut self.scratch2[..2 * FRAME];
            buf.fill(0.0);
            let ws_cur = &self.windows[shape][1][..128];
            let ws_prev = &self.windows[prev][1][..128];
            for w in 0..8 {
                self.mdct_short.inverse_scaled(&coef[w * 128..(w + 1) * 128], &mut y[..256], OUTPUT_GAIN);
                let left = if w == 0 { ws_prev } else { ws_cur };
                let o = 448 + 128 * w;
                let (rise, fall) = buf[o..o + 256].split_at_mut(128);
                for ((b, &y), &w) in rise.iter_mut().zip(&y[..128]).zip(left) {
                    *b += y * w;
                }
                for ((b, &y), &w) in fall.iter_mut().zip(&y[128..256]).zip(ws_cur.iter().rev()) {
                    *b += y * w;
                }
            }
            let (first, second) = buf.split_at(FRAME);
            for ((o, v), &b) in out.iter_mut().zip(ov.iter()).zip(first) {
                *o = v + b;
            }
            ov.copy_from_slice(second);
        } else {
            self.mdct_long.inverse_scaled(coef, y, OUTPUT_GAIN);
            let (y0, y1) = y.split_at(FRAME);
            let wl_cur = &self.windows[shape][0][..FRAME];
            let wl_prev = &self.windows[prev][0][..FRAME];
            let ws_cur = &self.windows[shape][1][..128];
            let ws_prev = &self.windows[prev][1][..128];
            if seq == SEQ_STOP {
                out[..448].copy_from_slice(&ov[..448]);
                overlap_add(&mut out[448..576], &ov[448..576], &y0[448..576], ws_prev);
                for ((o, &v), &y) in out[576..].iter_mut().zip(&ov[576..]).zip(&y0[576..]) {
                    *o = v + y;
                }
            } else {
                overlap_add(out, ov, y0, wl_prev);
            }
            if seq == SEQ_START {
                ov[..448].copy_from_slice(&y1[..448]);
                falling(&mut ov[448..576], &y1[448..576], ws_cur);
                ov[576..].fill(0.0);
            } else {
                falling(ov, y1, wl_cur);
            }
        }
        ch.prev_shape = d.info.shape;
        ch.touched = true;
        self.stats.short_blocks += (seq == SEQ_SHORT) as u64;
        self.stats.kbd_windows += shape as u64;
        self.stats.pulse_blocks += d.pulse.present as u64;
    }

    /// Synthesise one parsed block into the channel output buffers.
    fn render_block(&mut self, block: &ParsedBlock, linked: Option<&LinkedBlock>) -> Result<()> {
        match block.adts {
            Some((rate, chan_config)) => self.configure_basic(rate, chan_config)?,
            None => self.configure_fallback()?,
        }
        for ch in self.chans.iter_mut() {
            ch.touched = false;
        }
        let nch = self.cfg.as_ref().unwrap().map.channels;
        for element in &block.elements {
            match element {
                Element::Single(c, d, _) => {
                    if *c >= self.chans.len() {
                        continue;
                    }
                    self.dequantise(*c, d, None);
                    self.apply_tns(*c, d);
                    self.synthesise(*c, d);
                }
                Element::Pair(pair) => {
                    // A pair without a place decodes into scratch channels (and still
                    // steps the noise generator).
                    let target = pair.target.filter(|&(a, b)| a < nch && b < nch);
                    let (a, b) = target.unwrap_or_else(|| {
                        self.chans.push(Channel::new());
                        self.chans.push(Channel::new());
                        (self.chans.len() - 2, self.chans.len() - 1)
                    });
                    self.dequantise(a, &pair.a, None);
                    let partner =
                        if pair.common_window { Some((a, &*pair.a, pair.ms_present, &pair.ms_used)) } else { None };
                    self.dequantise(b, &pair.b, partner);
                    self.stereo((a, b), pair);
                    self.apply_tns(a, &pair.a);
                    self.apply_tns(b, &pair.b);
                    self.synthesise(a, &pair.a);
                    self.synthesise(b, &pair.b);
                    if target.is_none() {
                        self.chans.truncate(self.chans.len() - 2);
                    }
                }
            }
        }
        if let Some(e) = &block.error {
            return Err(same_error(e));
        }
        if block.mono_to_stereo && self.chans.len() >= 2 && !self.chans[1].touched {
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
        if let Some(linked) = linked.filter(|l| l.sbr) {
            self.render_sbr(block, linked);
        }
        Ok(())
    }

    /// Run the channel outputs of a block through the SBR tool into `sbr_out`.
    fn render_sbr(&mut self, block: &ParsedBlock, linked: &LinkedBlock) {
        let nch = self.chans.len();
        let planes = if linked.stereo { 2 } else { nch };
        let defer = self.defer_stereo && linked.stereo;
        if defer {
            self.stereo_job = Some(None);
        } else if self.sbr_out.len() != planes {
            self.sbr_out = vec![vec![0.0; 2 * FRAME]; planes];
        }
        if self.sbr_synth.len() < nch {
            self.sbr_synth.resize_with(nch, || None);
        }
        let mut done = [false; 64];
        for (element, frame) in block.elements.iter().zip(&linked.frames) {
            let Some(frame) = frame else { continue };
            self.stats.sbr_hf_elements += frame.start as u64;
            match element {
                Element::Single(c, _, _) => {
                    let c = *c;
                    if c >= nch || done[c] {
                        continue;
                    }
                    let synth = self.sbr_synth[c].get_or_insert_with(|| Box::new(SbrSynth::new()));
                    if defer {
                        // a later element of the block takes the place of this one,
                        // as its output would
                        self.stereo_job = Some(Some(synth.mono_to_stereo_front(frame, &self.chans[c].out)));
                        self.stats.ps_frames += frame.ps.is_some() as u64;
                    } else if linked.stereo {
                        let (l, r) = self.sbr_out.split_at_mut(1);
                        synth.mono_to_stereo(frame, &self.chans[c].out, [&mut l[0], &mut r[0]]);
                        self.stats.ps_frames += frame.ps.is_some() as u64;
                    } else {
                        synth.mono(frame, &self.chans[c].out, &mut self.sbr_out[c]);
                    }
                    done[c] = true;
                }
                Element::Pair(pair) => {
                    let Some((a, b)) = pair.target.filter(|&(a, b)| a < nch && b < nch && a != b) else { continue };
                    if linked.stereo || done[a] || done[b] {
                        continue;
                    }
                    let synth = self.sbr_synth[a].get_or_insert_with(|| Box::new(SbrSynth::new()));
                    let (lo, hi) = (a.min(b), a.max(b));
                    let (x, y) = self.sbr_out.split_at_mut(hi);
                    let (out_lo, out_hi) = (&mut x[lo], &mut y[0]);
                    let out: [&mut [f32]; 2] = if a < b { [out_lo, out_hi] } else { [out_hi, out_lo] };
                    synth.pair(frame, [&self.chans[a].out, &self.chans[b].out], out);
                    done[a] = true;
                    done[b] = true;
                }
            }
        }
        if linked.stereo {
            return;
        }
        // channels no element wrote are upsampled
        for c in 0..nch {
            if done[c] {
                continue;
            }
            if c == 1 && block.mono_to_stereo && done[0] {
                let (a, b) = self.sbr_out.split_at_mut(1);
                b[0].copy_from_slice(&a[0]);
                continue;
            }
            let synth = self.sbr_synth[c].get_or_insert_with(|| Box::new(SbrSynth::new()));
            synth.mono(sbr::off_frame(), &self.chans[c].out, &mut self.sbr_out[c]);
        }
    }

    /// Second pass: synthesise a parsed packet. `noise` is the noise generator state
    /// before it.
    pub fn render_packet(&mut self, parsed: &ParsedPacket, noise: u32) -> Decoded {
        self.random = noise;
        let mut out = Decoded::default();
        let linked = parsed.linked.get().cloned();
        for (i, block) in parsed.blocks.iter().enumerate() {
            let linked = linked.as_ref().and_then(|l| l.blocks.get(i));
            self.stereo_job = None;
            match self.render_block(block, linked) {
                Ok(()) => {
                    self.stats.frames += 1;
                    let sbr = linked.is_some_and(|l| l.sbr);
                    self.stats.sbr_frames += sbr as u64;
                    match self.stereo_job.take() {
                        Some(job) => {
                            // a block without channels stands for what the stage makes
                            let rate = 2 * self.cfg.as_ref().map_or(0, |c| c.sample_rate);
                            out.blocks.push((AudioData::F32(Vec::new()), rate));
                            out.deferred.push(Box::new(job));
                        }
                        None => out.blocks.push(self.take_block(sbr)),
                    }
                }
                Err(e) => out.error = Some(e),
            }
        }
        if let Some(e) = &parsed.error {
            out.error = Some(same_error(e));
        }
        out
    }

    /// The noise generator state after `parsed`, given the state before it.
    pub fn noise_after(noise: u32, parsed: &ParsedPacket) -> u32 {
        noise_skip(noise, parsed.blocks.iter().map(|b| b.noise_steps).sum())
    }

    /// Quantised spectrum, codebooks and scalefactors of a channel as left by the
    /// last decoded frame.
    #[cfg(test)]
    pub(crate) fn debug_channel(&self, c: usize) -> (&[i32], &[u8; 128], &[i16; 128]) {
        let block = self.last.blocks.last().expect("a decoded frame");
        for e in &block.elements {
            match e {
                Element::Single(t, d, _) if *t == c => return (&d.quant, &d.cb, &d.sf),
                Element::Pair(p) if p.target.is_some_and(|t| t.0 == c) => return (&p.a.quant, &p.a.cb, &p.a.sf),
                Element::Pair(p) if p.target.is_some_and(|t| t.1 == c) => return (&p.b.quant, &p.b.cb, &p.b.sf),
                _ => {}
            }
        }
        panic!("channel {c} was not coded in the last frame");
    }

    // ------------------------------------------------------------------ output

    /// The frame held in the channel output buffers (already scaled to ±1.0).
    fn take_block(&self, sbr: bool) -> (AudioData, u32) {
        let cfg = self.cfg.as_ref().unwrap();
        if sbr {
            return (AudioData::F32(self.sbr_out.clone()), 2 * cfg.sample_rate);
        }
        let planes: Vec<Vec<f32>> = self.chans[..cfg.map.channels].iter().map(|ch| ch.out.clone()).collect();
        (AudioData::F32(planes), cfg.sample_rate)
    }

    /// Forget the overlap-add state.
    fn reset_state(&mut self) {
        for ch in self.chans.iter_mut() {
            ch.overlap.fill(0.0);
            ch.prev_shape = 0;
        }
        self.sbr_synth.clear();
    }

    /// Give `parsed` its place in the stream: the SBR parameters of a packet depend on
    /// the packets before it.
    fn link(&self, parsed: &ParsedPacket, seq: u32) {
        parsed.linked.get_or_init(|| self.linker.link(seq, parsed));
    }
}

impl AacStage {
    fn new(params: &CodecParameters) -> AacStage {
        let initial_padding = params.initial_padding as usize;
        AacStage {
            skip: initial_padding,
            skip_at_param_rate: true,
            param_rate: params.sample_rate,
            initial_padding,
            base_pts: 0,
            since: 0,
            tb: Rational::new(0, 1),
            anchored: false,
            first_pts: None,
            after_reset: false,
            stereo: None,
            stereo_out: [vec![0.0; 2 * FRAME], vec![0.0; 2 * FRAME]],
        }
    }

    fn begin_packet(&mut self, packet: &Packet) {
        if self.after_reset {
            self.after_reset = false;
            if let (Some(p), Some(first)) = (packet.pts, self.first_pts) {
                self.skip = if p <= first { self.initial_padding } else { 0 };
                self.skip_at_param_rate = true;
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
}

impl AacStage {
    /// Timestamp one decoded block and queue it.
    fn push(&mut self, mut data: AudioData, rate: u32, out: &mut VecDeque<Frame>) {
        if self.skip_at_param_rate {
            self.skip_at_param_rate = false;
            if self.param_rate > 0 && rate != self.param_rate {
                self.skip = (self.skip as u64 * rate as u64 / self.param_rate as u64) as usize;
            }
        }
        let n = data.samples();
        let drop = self.skip.min(n);
        self.skip -= drop;
        let start = self.since + drop as i64;
        self.since += n as i64;
        if drop == n {
            return;
        }
        if drop > 0 {
            data.drain_front(drop);
        }
        let rate_tb = Rational::new(1, rate as i64);
        let tb = if self.tb.num > 0 && self.tb.den > 0 { self.tb } else { rate_tb };
        let mut frame = AudioFrame::new(data, rate);
        frame.pts = Some(self.base_pts + rescale(start, rate_tb, tb));
        frame.time_base = tb;
        out.push_back(Frame::Audio(frame));
    }

    /// The second half of a frame a decoder with `defer_stereo` left open.
    fn finish_stereo(&mut self, job: Option<StereoJob>) -> AudioData {
        if let Some(job) = job {
            let back = self.stereo.get_or_insert_with(|| Box::new(StereoBack::new()));
            back.finish(job, &mut self.stereo_out);
        }
        AudioData::F32(self.stereo_out.to_vec())
    }
}

impl Stage for AacStage {
    /// The second half of the frames of a batch, on all cores: afterwards the blocks of
    /// `decoded` are complete.
    fn finish_batch(&mut self, decoded: &mut [Decoded]) {
        // the open blocks, and for each whether it has a frame of its own
        let mut open: Vec<(&mut AudioData, bool)> = Vec::new();
        let mut jobs = Vec::new();
        for d in decoded.iter_mut() {
            let mut deferred = std::mem::take(&mut d.deferred).into_iter();
            for (data, _) in d.blocks.iter_mut().filter(|(data, _)| data.channels() == 0) {
                let Some(job) = deferred.next().and_then(|d| d.downcast::<Option<StereoJob>>().ok()) else { continue };
                open.push((data, job.is_some()));
                jobs.extend(*job);
            }
        }
        if open.is_empty() {
            return;
        }
        let mut out = if jobs.is_empty() {
            Vec::new().into_iter()
        } else {
            self.stereo.get_or_insert_with(|| Box::new(StereoBack::new())).finish_all(jobs).into_iter()
        };
        let mut open = open.into_iter().peekable();
        while let Some((data, own)) = open.next() {
            if own {
                self.stereo_out = out.next().unwrap_or_default();
            }
            // kept only where the next frame repeats it, or for the next batch
            *data = AudioData::F32(match open.peek() {
                Some((_, true)) => std::mem::take(&mut self.stereo_out).into(),
                _ => self.stereo_out.to_vec(),
            });
        }
    }

    fn emit(&mut self, packet: &Packet, blocks: Vec<(AudioData, u32)>, out: &mut VecDeque<Frame>) {
        self.emit_deferred(packet, blocks, Vec::new(), out)
    }

    fn emit_deferred(
        &mut self,
        packet: &Packet,
        blocks: Vec<(AudioData, u32)>,
        deferred: Vec<Box<dyn Any + Send>>,
        out: &mut VecDeque<Frame>,
    ) {
        self.begin_packet(packet);
        let mut deferred = deferred.into_iter();
        for (mut data, rate) in blocks {
            if data.channels() == 0 {
                // the stand-in for a frame this stage finishes
                let Some(job) = deferred.next().and_then(|d| d.downcast::<Option<StereoJob>>().ok()) else { continue };
                data = self.finish_stereo(*job);
            }
            self.push(data, rate, out);
        }
    }

    fn reset(&mut self) {
        self.anchored = false;
        self.since = 0;
        self.after_reset = true;
        // as the decoders forget their SBR signal state
        self.stereo = None;
    }
}

impl Kernel for AacDecoder {
    type Parsed = ParsedPacket;
    const HAS_CARRY: bool = true;
    const INITIAL_CARRY: u64 = NOISE_SEED as u64;

    fn reset(&mut self) {
        self.reset_state();
    }

    fn parse(&mut self, packet: &Packet) -> ParsedPacket {
        self.parse_packet(&packet.data)
    }

    /// The carry is the packet's sequence number (high half) and the noise generator
    /// state (low half).
    fn carry_after(carry: u64, parsed: &ParsedPacket) -> u64 {
        let seq = (carry >> 32) as u32;
        if let Some(linker) = &parsed.linker {
            parsed.linked.get_or_init(|| linker.link(seq, parsed));
        }
        (seq.wrapping_add(1) as u64) << 32 | AacDecoder::noise_after(carry as u32, parsed) as u64
    }

    fn render(&mut self, _packet: &Packet, parsed: &ParsedPacket, carry: u64) -> Decoded {
        self.link(parsed, (carry >> 32) as u32);
        self.render_packet(parsed, carry as u32)
    }
}

impl Decoder for AacDecoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        if packet.data.is_empty() {
            return Ok(());
        }
        let parsed = self.parse_packet(&packet.data);
        self.link(&parsed, self.seq);
        self.seq = self.seq.wrapping_add(1);
        let noise = self.random;
        let d = self.render_packet(&parsed, noise);
        debug_assert_eq!(self.random, Self::noise_after(noise, &parsed));
        self.random = Self::noise_after(noise, &parsed);
        #[cfg(test)]
        {
            self.last = parsed;
        }
        self.stage.emit_deferred(packet, d.blocks, d.deferred, &mut self.frames);
        d.error.map_or(Ok(()), Err)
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
        self.reset_state();
        self.frames.clear();
        self.stage.reset();
        self.flushed = false;
    }
}
