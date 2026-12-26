//! The packet level decoder: syncframes of a packet, independent and dependent
//! substreams, output channel order, timestamps, and the chunk-parallel wrapper.
//!
//! AC-3 and E-AC-3 frames carry no bitstream state from one frame to the next; the
//! only thing a frame inherits is the overlap-add tail of the frame before it. So
//! [`make_decoder`] wraps [`Ac3Decoder`] in [`fffmpeg_audio::chunkdec`]: chunks of
//! the stream are decoded on several cores, each primed with the one packet before
//! it, and the result equals the sequential decode sample for sample. The noise
//! generator (dither, spectral extension) is seeded per packet from the packet
//! number, which is the only state carried through the stream.
use crate::bits::Bits;
use crate::header::{crc16, parse_header, parse_header_bytes, Header, STREAM_DEPENDENT};
use crate::mdct::Imdct;
use crate::substream::{Noise, Stats, Substream, BLOCK};
use crate::tables::tabs;
use fffmpeg_audio::chunkdec::{self, ChunkConfig, ChunkedDecoder, Decoded, Kernel, Stage};
use fffmpeg_core::{
    rescale, AudioData, AudioFrame, CodecParameters, Decoder, Error, Frame, Options, Packet, Rational, Result,
};
use std::collections::VecDeque;

/// Output channel identifiers, ordered like the channel layouts of ffmpeg: the decoded
/// channels are emitted sorted by this value.
mod chan {
    pub const FL: u8 = 0;
    pub const FR: u8 = 1;
    pub const FC: u8 = 2;
    pub const LFE: u8 = 3;
    pub const BL: u8 = 4;
    pub const BR: u8 = 5;
    pub const FLC: u8 = 6;
    pub const FRC: u8 = 7;
    pub const BC: u8 = 8;
    pub const SL: u8 = 9;
    pub const SR: u8 = 10;
    pub const TC: u8 = 11;
    pub const TFL: u8 = 12;
    pub const TFC: u8 = 13;
    pub const TFR: u8 = 14;
    pub const WL: u8 = 31;
    pub const WR: u8 = 32;
    pub const SDL: u8 = 33;
    pub const SDR: u8 = 34;
    pub const LFE2: u8 = 35;
    pub const TSL: u8 = 36;
    pub const TSR: u8 = 37;
}

/// Speaker positions of the coded channels of every `acmod` (Table 4.3).
const ACMOD_CHANNELS: [&[u8]; 8] = [
    &[chan::FL, chan::FR],
    &[chan::FC],
    &[chan::FL, chan::FR],
    &[chan::FL, chan::FC, chan::FR],
    &[chan::FL, chan::FR, chan::BC],
    &[chan::FL, chan::FC, chan::FR, chan::BC],
    &[chan::FL, chan::FR, chan::SL, chan::SR],
    &[chan::FL, chan::FC, chan::FR, chan::SL, chan::SR],
];

/// Speaker positions of the custom channel map bits, MSB first (Table E.1.4).
const CHANMAP_LOCATIONS: [&[u8]; 16] = [
    &[chan::FL],
    &[chan::FC],
    &[chan::FR],
    &[chan::SL],
    &[chan::SR],
    &[chan::FLC, chan::FRC],
    &[chan::BL, chan::BR],
    &[chan::BC],
    &[chan::TC],
    &[chan::SDL, chan::SDR],
    &[chan::WL, chan::WR],
    &[chan::TFL, chan::TFR],
    &[chan::TFC],
    &[chan::TSL, chan::TSR],
    &[chan::LFE2],
    &[chan::LFE],
];

/// Speaker positions of the coded channels of a frame (full bandwidth, then LFE).
fn frame_positions(h: &Header) -> Vec<u8> {
    let mut v = Vec::with_capacity(8);
    match h.chanmap {
        Some(map) => {
            for (bit, locations) in CHANMAP_LOCATIONS.iter().enumerate() {
                if map & (0x8000 >> bit) != 0 {
                    v.extend_from_slice(locations);
                }
            }
        }
        None => {
            v.extend_from_slice(ACMOD_CHANNELS[h.acmod as usize]);
            if h.lfe {
                v.push(chan::LFE);
            }
        }
    }
    v
}

/// Where every output channel comes from: `(substream, coded channel)` with substream
/// 0 = independent, 1 = dependent, in output order.
pub fn channel_plan(independent: &Header, dependent: Option<&Header>) -> Vec<(usize, usize)> {
    let mut tagged: Vec<(u8, (usize, usize))> =
        frame_positions(independent).into_iter().enumerate().map(|(i, p)| (p, (0, i))).collect();
    if let Some(d) = dependent {
        let positions = frame_positions(d);
        if positions.len() == d.channels {
            for (i, pos) in positions.into_iter().enumerate() {
                // channels of the dependent substream replace those of the 5.1 downmix
                match tagged.iter_mut().find(|(p, _)| *p == pos) {
                    Some(slot) => slot.1 = (1, i),
                    None => tagged.push((pos, (1, i))),
                }
            }
        }
    }
    // stable: dual mono keeps its coded order
    tagged.sort_by_key(|(p, _)| *p);
    tagged.into_iter().map(|(_, src)| src).collect()
}

/// One access unit being assembled: the independent frame and its dependent frame.
struct Unit {
    header: Header,
    channels: Vec<Vec<f32>>,
    dependent: Option<(Header, Vec<Vec<f32>>)>,
}

impl Unit {
    /// The channels in output order.
    fn finish(self) -> (AudioData, u32) {
        let rate = self.header.sample_rate;
        let plan = channel_plan(&self.header, self.dependent.as_ref().map(|(h, _)| h));
        let mut sources = [self.channels, self.dependent.map(|(_, c)| c).unwrap_or_default()];
        let planes = plan.into_iter().map(|(sub, ch)| std::mem::take(&mut sources[sub][ch])).collect();
        (AudioData::F32(planes), rate)
    }
}

/// AC-3 / E-AC-3 decoder for whole packets (one or more syncframes each).
pub struct Ac3Decoder {
    /// Independent substream 0 and its first dependent substream.
    subs: [Box<Substream>; 2],
    imdct: Imdct,
    /// Zero-mantissa dither and spectral extension noise (on unless `dither=0`).
    dither: bool,
    check_crc: bool,
    swapped: Vec<u8>,
}

impl Ac3Decoder {
    pub fn new(opts: &Options) -> Ac3Decoder {
        let mut subs = [Substream::new(), Substream::new()];
        if opts.get_bool("ffmpeg_quirks", false) {
            for s in &mut subs {
                s.emulate_ffmpeg_quirks();
            }
        }
        Ac3Decoder {
            subs,
            // Coefficients are scaled by 2^-24 (mantissas are fractions of 2^23, the
            // transform of clause 6.9 has a gain of 2).
            imdct: Imdct::new(&tabs().window, IMDCT_SCALE),
            dither: opts.get_bool("dither", true),
            check_crc: opts.get_bool("crccheck", true),
            swapped: Vec::new(),
        }
    }

    /// Coding tools seen so far, over both substreams.
    pub fn stats(&self) -> (Stats, Stats) {
        (self.subs[0].stats, self.subs[1].stats)
    }

    /// The substream states (independent, dependent), for diagnostics.
    pub fn substreams(&mut self) -> &mut [Box<Substream>; 2] {
        &mut self.subs
    }

    pub fn reset_state(&mut self) {
        for s in &mut self.subs {
            s.reset();
        }
    }

    /// Decode all syncframes of a packet. `seed` selects the noise sequence.
    pub fn decode_packet(&mut self, data: &[u8], seed: u64) -> Decoded {
        // 16-bit byte-swapped streams (sync word 0x770B)
        if data.len() >= 2 && data[0] == 0x77 && data[1] == 0x0b {
            let mut swapped = std::mem::take(&mut self.swapped);
            swapped.clear();
            swapped.extend_from_slice(data);
            for pair in swapped.chunks_exact_mut(2) {
                pair.swap(0, 1);
            }
            let d = self.decode_frames(&swapped, seed);
            self.swapped = swapped;
            return d;
        }
        self.decode_frames(data, seed)
    }

    fn decode_frames(&mut self, data: &[u8], seed: u64) -> Decoded {
        let mut d = Decoded::default();
        let mut noise = Noise::seeded(seed);
        let fail = |d: &mut Decoded, msg: &str| {
            if d.error.is_none() {
                d.error = Some(Error::invalid(format!("ac3: {msg}")));
            }
        };
        let mut unit: Option<Unit> = None;
        let mut pos = 0;
        while pos < data.len() {
            let buf = &data[pos..];
            let mut r = Bits::new(buf);
            let h = match parse_header(&mut r, buf) {
                Ok(h) => h,
                Err(e) => {
                    // trailing bytes after a complete frame are padding
                    if pos == 0 || buf.len() >= 8 {
                        fail(&mut d, e.message());
                    }
                    break;
                }
            };
            let header_bits = r.pos();
            let complete = h.frame_size <= buf.len();
            let frame = &buf[..h.frame_size.min(buf.len())];
            pos += frame.len();
            let dependent = h.eac3 && h.strmtyp == STREAM_DEPENDENT;
            // other programmes and further dependent substreams are not decoded
            let wanted = if dependent {
                h.substreamid == 0
                    && unit.as_ref().is_some_and(|u| {
                        u.dependent.is_none()
                            && u.header.num_blocks == h.num_blocks
                            && u.header.sample_rate == h.sample_rate
                    })
            } else {
                !h.eac3 || h.substreamid == 0
            };
            if !wanted {
                continue;
            }
            let crc_ok = complete && (!self.check_crc || crc16(&frame[2..]) == 0);
            let mut r = Bits::new(frame);
            r.skip(header_bits);
            let mut channels: Vec<Vec<f32>> = (0..h.channels).map(|_| vec![0.0f32; h.num_blocks * BLOCK]).collect();
            let sub = &mut self.subs[dependent as usize];
            let result = sub.decode_frame(&mut r, &h, crc_ok, &mut channels, &mut self.imdct, &mut noise, self.dither);
            if let Err(msg) = result {
                fail(&mut d, if complete { msg } else { "incomplete frame" });
            }
            if dependent {
                self.subs[1].stats.dependent_frames += 1;
                if let Some(u) = unit.as_mut() {
                    u.dependent = Some((h, channels));
                }
            } else {
                if let Some(u) = unit.take() {
                    d.blocks.push(u.finish());
                }
                unit = Some(Unit { header: h, channels, dependent: None });
            }
        }
        if let Some(u) = unit.take() {
            d.blocks.push(u.finish());
        }
        if d.blocks.is_empty() && d.error.is_none() {
            fail(&mut d, "no syncframe in packet");
        }
        d
    }
}

/// Output scale of the inverse transform, see [`Ac3Decoder::new`].
const IMDCT_SCALE: f32 = -4.0;

impl Kernel for Ac3Decoder {
    type Parsed = ();
    const HAS_CARRY: bool = true;
    const INITIAL_CARRY: u64 = 0;

    fn reset(&mut self) {
        self.reset_state();
    }

    fn parse(&mut self, _packet: &Packet) {}

    /// The carry is the packet number: it seeds the noise of the packet.
    fn carry_after(carry: u64, _parsed: &()) -> u64 {
        carry.wrapping_add(1)
    }

    fn render(&mut self, packet: &Packet, _parsed: &(), carry: u64) -> Decoded {
        self.decode_packet(&packet.data, carry)
    }
}

/// What the headers of one access unit say about its output.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StreamInfo {
    pub eac3: bool,
    pub sample_rate: u32,
    /// Output channels (independent substream plus dependent substream 0).
    pub channels: usize,
    /// Speaker positions as an ffmpeg channel mask.
    pub channel_mask: u64,
    /// Bit rate of all the frames of the access unit.
    pub bit_rate: u32,
    /// Mix levels for a downmix: centre, surround, LFE.
    pub downmix: [f32; 3],
    /// Samples per channel.
    pub samples: u32,
    /// Dolby Atmos is signalled (ffmpeg's profile "Dolby Digital Plus + Dolby Atmos").
    pub atmos: bool,
    /// The access unit has a dependent substream that adds channels.
    pub dependent: bool,
}

/// Parse the headers of an access unit (a packet): the first independent frame of
/// programme 0 and, if present, its dependent frame.
pub fn stream_info(data: &[u8]) -> Option<StreamInfo> {
    let first = parse_header_bytes(data).ok()?;
    if first.eac3 && (first.strmtyp == STREAM_DEPENDENT || first.substreamid != 0) {
        return None;
    }
    let mut dependent = None;
    let mut atmos = first.atmos;
    let mut bit_rate = first.bit_rate;
    let mut pos = first.frame_size;
    while pos + 8 <= data.len() {
        let Ok(h) = parse_header_bytes(&data[pos..]) else { break };
        if !h.eac3 || h.strmtyp != STREAM_DEPENDENT {
            break;
        }
        bit_rate += h.bit_rate;
        atmos |= h.atmos;
        if h.substreamid == 0 && dependent.is_none() {
            dependent = Some(h);
        }
        pos += h.frame_size;
    }
    let mut positions: Vec<u8> = frame_positions(&first);
    if let Some(d) = dependent.as_ref() {
        let extra = frame_positions(d);
        if extra.len() == d.channels {
            for p in extra {
                if !positions.contains(&p) {
                    positions.push(p);
                }
            }
        }
    }
    let channel_mask = positions.iter().fold(0u64, |m, &p| m | 1 << p);
    // dual mono is two channels on one position
    let channels = if first.acmod == 0 { positions.len().max(2) } else { positions.len() };
    Some(StreamInfo {
        eac3: first.eac3,
        sample_rate: first.sample_rate,
        channels,
        channel_mask: if channel_mask.count_ones() as usize == channels { channel_mask } else { 0 },
        bit_rate,
        downmix: first.downmix,
        samples: first.num_blocks as u32 * 256,
        atmos,
        dependent: dependent.is_some(),
    })
}

/// Timestamps: frames continue from the last packet that had a pts.
pub struct Ac3Stage {
    /// Encoder delay the container signals, and how much of it is still to be dropped.
    padding: usize,
    skip: usize,
    /// pts of the first packet: a seek back to it brings the delay back.
    first_pts: Option<i64>,
    after_reset: bool,
    base_pts: i64,
    since: i64,
    tb: Rational,
    anchored: bool,
    /// Layout of the last access unit that had a dependent substream, and how many
    /// units since then came without one (see [`Ac3Stage::pad_lost_extension`]).
    extended: Option<u64>,
    lost: u32,
}

/// For how many access units in a row a lost dependent substream is concealed before
/// the smaller layout is taken as a real change of the stream.
const MAX_LOST_EXTENSION: u32 = 8;

impl Ac3Stage {
    /// `padding`: samples of encoder delay at the start of the stream.
    pub fn new(padding: usize) -> Ac3Stage {
        Ac3Stage {
            padding,
            skip: padding,
            first_pts: None,
            after_reset: false,
            base_pts: 0,
            since: 0,
            tb: Rational::new(0, 1),
            anchored: false,
            extended: None,
            lost: 0,
        }
    }

    /// A 7.1 stream whose dependent frame was lost (damaged or cut off) decodes to its
    /// 5.1 core for that access unit. Keep the layout of the stream: the channels the
    /// core has stay where they are, the others are silent.
    fn pad_lost_extension(&mut self, frame: &mut AudioFrame, has_dependent: bool) {
        let mask = frame.channel_mask;
        if has_dependent || mask == 0 {
            if has_dependent && mask != 0 {
                self.extended = Some(mask);
            }
            self.lost = 0;
            return;
        }
        let Some(full) = self.extended else { return };
        self.lost += 1;
        if mask & !full != 0 || mask == full || self.lost > MAX_LOST_EXTENSION {
            self.extended = None;
            return;
        }
        let AudioData::F32(planes) = &mut frame.data else { return };
        let samples = planes.first().map_or(0, |p| p.len());
        let mut have = std::mem::take(planes).into_iter();
        for bit in 0..64 {
            if full >> bit & 1 == 0 {
                continue;
            }
            let plane = if mask >> bit & 1 != 0 { have.next() } else { None };
            planes.push(plane.unwrap_or_else(|| vec![0.0; samples]));
        }
        frame.channel_mask = full;
    }
}

impl Default for Ac3Stage {
    fn default() -> Self {
        Self::new(0)
    }
}

impl Stage for Ac3Stage {
    fn emit(&mut self, packet: &Packet, blocks: Vec<(AudioData, u32)>, out: &mut VecDeque<Frame>) {
        if let Some(pts) = packet.pts {
            let first = *self.first_pts.get_or_insert(pts);
            if std::mem::take(&mut self.after_reset) {
                self.skip = if pts <= first { self.padding } else { 0 };
            }
            self.base_pts = pts;
            self.since = 0;
            self.tb = packet.time_base;
            self.anchored = true;
        } else if !self.anchored {
            self.base_pts = 0;
            self.since = 0;
            self.tb = packet.time_base;
            self.anchored = true;
        }
        let info = stream_info(&packet.data);
        for (mut data, rate) in blocks {
            let n = data.samples() as i64;
            let drop = self.skip.min(n as usize);
            self.skip -= drop;
            if drop as i64 == n {
                self.since += n;
                continue;
            }
            if drop > 0 {
                data.drain_front(drop);
            }
            let rate_tb = Rational::new(1, rate.max(1) as i64);
            let tb = if self.tb.num > 0 && self.tb.den > 0 { self.tb } else { rate_tb };
            let mut frame = AudioFrame::new(data, rate);
            if let Some(info) = info.filter(|i| i.channels == frame.channels()) {
                frame.channel_mask = info.channel_mask;
                frame.downmix = Some(info.downmix);
                self.pad_lost_extension(&mut frame, info.dependent);
            }
            frame.pts = Some(self.base_pts + rescale(self.since + drop as i64, rate_tb, tb));
            frame.time_base = tb;
            self.since += n;
            out.push_back(Frame::Audio(frame));
        }
    }

    fn reset(&mut self) {
        self.anchored = false;
        self.after_reset = true;
        self.since = 0;
        self.lost = 0;
    }
}

/// One packet of priming restores the overlap-add state.
const CHUNKS: ChunkConfig = ChunkConfig { max_warmup: 1, warmup: |context| context.len(), min_chunk: 8 };

/// Decoder factory for both `ac3` and `eac3`.
///
/// Options: `threads` (0 = all cores, 1 = sequential), `dither` (default on),
/// `crccheck` (default on: frames with a bad CRC are concealed).
pub fn make_decoder(params: &CodecParameters, opts: &Options) -> Result<Box<dyn Decoder>> {
    let opts = opts.clone();
    let threads = chunkdec::thread_budget(&opts);
    Ok(Box::new(ChunkedDecoder::new(
        move || Ok(Ac3Decoder::new(&opts)),
        Ac3Stage::new(params.initial_padding as usize),
        CHUNKS,
        threads,
    )?))
}
