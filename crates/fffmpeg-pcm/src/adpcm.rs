//! IMA (DVI) WAV ADPCM and Microsoft ADPCM, 4 bits per sample.
//!
//! One packet holds one or more whole blocks of `block_align` bytes.
use crate::pcm::{audio_params_check, DecClock, EncClock};
use fffmpeg_core::{
    AudioData, AudioFrame, CodecId, CodecParameters, Decoder, Encoder, EncoderConfig, Error, Frame, MediaType, Options,
    Packet, Result, SampleFormat,
};
use std::collections::VecDeque;

/// Default block size in bytes (same as ffmpeg's `block_size` default).
pub const DEFAULT_BLOCK: u32 = 1024;

// ---------------------------------------------------------------------------------
// tables
// ---------------------------------------------------------------------------------

static IMA_STEP: [i32; 89] = [
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66, 73, 80, 88, 97, 107,
    118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449, 494, 544, 598, 658, 724, 796, 876, 963,
    1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894,
    6484, 7132, 7845, 8630, 9493, 10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794,
    32767,
];
static IMA_INDEX: [i32; 8] = [-1, -1, -1, -1, 2, 4, 6, 8];

static MS_ADAPT: [i32; 16] = [230, 230, 230, 230, 307, 409, 512, 614, 768, 614, 512, 409, 307, 230, 230, 230];
/// The seven standard predictor coefficient pairs (fixed point, base 256).
pub static MS_COEFFS: [(i32, i32); 7] = [(256, 0), (512, -256), (0, 0), (192, 64), (240, 0), (460, -208), (392, -232)];
const MS_DELTA_MAX: i32 = i32::MAX / 768;

/// Samples per channel in one IMA WAV block.
pub fn ima_block_samples(block_align: usize, channels: usize) -> usize {
    let hdr = 4 * channels;
    if channels == 0 || block_align < hdr {
        return 0;
    }
    (block_align - hdr) / hdr * 8 + 1
}

/// Samples per channel in one MS ADPCM block.
pub fn ms_block_samples(block_align: usize, channels: usize) -> usize {
    let hdr = 7 * channels;
    if channels == 0 || block_align < hdr {
        return 0;
    }
    (block_align - hdr) * 2 / channels + 2
}

/// Samples per channel of a block for either codec (0 for other codecs).
pub fn block_samples(id: CodecId, block_align: usize, channels: usize) -> usize {
    match id {
        CodecId::AdpcmImaWav => ima_block_samples(block_align, channels),
        CodecId::AdpcmMs => ms_block_samples(block_align, channels),
        _ => 0,
    }
}

/// The `WAVEFORMATEX` extension of MS ADPCM: samples per block, coefficient count, coefficients.
pub fn ms_extradata(samples_per_block: u32) -> Vec<u8> {
    let mut e = Vec::with_capacity(32);
    e.extend_from_slice(&(samples_per_block.min(65535) as u16).to_le_bytes());
    e.extend_from_slice(&7u16.to_le_bytes());
    for (a, b) in MS_COEFFS {
        e.extend_from_slice(&(a as i16).to_le_bytes());
        e.extend_from_slice(&(b as i16).to_le_bytes());
    }
    e
}

// ---------------------------------------------------------------------------------
// IMA
// ---------------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
struct ImaState {
    pred: i32,
    index: i32,
}

impl ImaState {
    #[inline(always)]
    fn expand(&mut self, nibble: u8) -> i16 {
        let step = IMA_STEP[self.index as usize];
        let mag = (nibble & 7) as i32;
        // step * (mag + 0.5) / 4 with every partial product truncated, as in the IMA reference
        let diff =
            (step >> 3) + (step & -((mag >> 2) & 1)) + ((step >> 1) & -((mag >> 1) & 1)) + ((step >> 2) & -(mag & 1));
        self.pred = if nibble & 8 != 0 { self.pred - diff } else { self.pred + diff }.clamp(-32768, 32767);
        self.index = (self.index + IMA_INDEX[mag as usize]).clamp(0, 88);
        self.pred as i16
    }
    #[inline(always)]
    fn compress(&mut self, sample: i16) -> u8 {
        let step = IMA_STEP[self.index as usize];
        let delta = sample as i32 - self.pred;
        // Successive approximation against step, step/2, step/4, written without branches
        // (the decisions are data dependent and badly predicted). `diff` accumulates exactly
        // what `expand` reconstructs for the chosen nibble.
        let neg = delta < 0;
        let mut d = delta.abs();
        let mut diff = step >> 3;
        let m4 = -((d >= step) as i32);
        d -= step & m4;
        diff += step & m4;
        let half = step >> 1;
        let m2 = -((d >= half) as i32);
        d -= half & m2;
        diff += half & m2;
        let quarter = step >> 2;
        let m1 = -((d >= quarter) as i32);
        diff += quarter & m1;
        let mag = (m4 & 4) | (m2 & 2) | (m1 & 1);
        self.pred = (if neg { self.pred - diff } else { self.pred + diff }).clamp(-32768, 32767);
        self.index = (self.index + IMA_INDEX[mag as usize]).clamp(0, 88);
        mag as u8 | ((neg as u8) << 3)
    }
}

/// Decode one (possibly truncated) IMA WAV block, appending to `out`.
fn ima_decode_block(block: &[u8], ch: usize, out: &mut [Vec<i16>]) {
    let hdr = 4 * ch;
    if block.len() < hdr {
        return;
    }
    let groups = (block.len() - hdr) / hdr;
    if ch == 2 {
        // Two independent predictor chains: advance them side by side so the CPU can overlap them.
        let (l, r) = out.split_at_mut(1);
        let (l, r) = (&mut l[0], &mut r[0]);
        let mut sl = ImaState { pred: le16(block, 0), index: (block[2] as i32).min(88) };
        let mut sr = ImaState { pred: le16(block, 4), index: (block[6] as i32).min(88) };
        let base = l.len().min(r.len());
        l.truncate(base);
        r.truncate(base);
        l.resize(base + groups * 8 + 1, 0);
        r.resize(base + groups * 8 + 1, 0);
        l[base] = sl.pred as i16;
        r[base] = sr.pred as i16;
        let body = &block[hdr..hdr + groups * 8];
        for ((g, lo), ro) in
            body.chunks_exact(8).zip(l[base + 1..].chunks_exact_mut(8)).zip(r[base + 1..].chunks_exact_mut(8))
        {
            for k in 0..4 {
                let (a, b) = (g[k], g[4 + k]);
                lo[2 * k] = sl.expand(a & 15);
                ro[2 * k] = sr.expand(b & 15);
                lo[2 * k + 1] = sl.expand(a >> 4);
                ro[2 * k + 1] = sr.expand(b >> 4);
            }
        }
        return;
    }
    for (c, plane) in out.iter_mut().enumerate() {
        let h = &block[4 * c..4 * c + 4];
        let mut st = ImaState { pred: i16::from_le_bytes([h[0], h[1]]) as i32, index: (h[2] as i32).min(88) };
        plane.reserve(groups * 8 + 1);
        plane.push(st.pred as i16);
        for g in 0..groups {
            let at = hdr + g * hdr + 4 * c;
            for &b in &block[at..at + 4] {
                plane.push(st.expand(b & 15));
                plane.push(st.expand(b >> 4));
            }
        }
    }
}

// ---------------------------------------------------------------------------------
// MS
// ---------------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct MsState {
    c1: i32,
    c2: i32,
    s1: i32,
    s2: i32,
    delta: i32,
}

impl MsState {
    #[inline(always)]
    fn predict(&self) -> i32 {
        (self.s1 * self.c1 + self.s2 * self.c2) / 256
    }
    #[inline(always)]
    fn expand(&mut self, nibble: u8) -> i16 {
        let signed = if nibble & 8 != 0 { nibble as i32 - 16 } else { nibble as i32 };
        let v = (self.predict() + signed * self.delta).clamp(-32768, 32767);
        self.s2 = self.s1;
        self.s1 = v;
        self.delta = ((MS_ADAPT[nibble as usize] * self.delta) >> 8).clamp(16, MS_DELTA_MAX);
        v as i16
    }
    #[inline(always)]
    fn compress(&mut self, sample: i16) -> u8 {
        let err = sample as i32 - self.predict();
        let half = self.delta / 2;
        let q = if err >= 0 { (err + half) / self.delta } else { (err - half) / self.delta };
        let nibble = (q.clamp(-8, 7) & 15) as u8;
        self.expand(nibble);
        nibble
    }
}

fn le16(b: &[u8], at: usize) -> i32 {
    i16::from_le_bytes([b[at], b[at + 1]]) as i32
}

/// Decode one (possibly truncated) MS ADPCM block, appending to `out`.
fn ms_decode_block(block: &[u8], ch: usize, out: &mut [Vec<i16>]) {
    let hdr = 7 * ch;
    if block.len() < hdr {
        return;
    }
    let mut st = [MsState { c1: 0, c2: 0, s1: 0, s2: 0, delta: 16 }; 2];
    let mut many: Vec<MsState>;
    let states: &mut [MsState] = if ch <= 2 {
        &mut st[..ch]
    } else {
        many = vec![st[0]; ch];
        &mut many
    };
    for (c, s) in states.iter_mut().enumerate() {
        let (c1, c2) = MS_COEFFS[(block[c] as usize).min(6)];
        *s = MsState {
            c1,
            c2,
            delta: le16(block, ch + 2 * c).clamp(-MS_DELTA_MAX, MS_DELTA_MAX),
            s1: le16(block, 3 * ch + 2 * c),
            s2: le16(block, 5 * ch + 2 * c),
        };
        out[c].push(s.s2 as i16);
        out[c].push(s.s1 as i16);
    }
    let body = &block[hdr..];
    match ch {
        1 => {
            let (s, plane) = (&mut states[0], &mut out[0]);
            plane.reserve(body.len() * 2);
            for &b in body {
                plane.push(s.expand(b >> 4));
                plane.push(s.expand(b & 15));
            }
        }
        2 => {
            let (l, r) = out.split_at_mut(1);
            let (sl, sr) = states.split_at_mut(1);
            l[0].reserve(body.len());
            r[0].reserve(body.len());
            for &b in body {
                l[0].push(sl[0].expand(b >> 4));
                r[0].push(sr[0].expand(b & 15));
            }
        }
        _ => {
            let frames = body.len() * 2 / ch;
            for k in 0..frames * ch {
                let b = body[k / 2];
                let nib = if k & 1 == 0 { b >> 4 } else { b & 15 };
                let c = k % ch;
                out[c].push(states[c].expand(nib));
            }
        }
    }
}

// ---------------------------------------------------------------------------------
// decoder
// ---------------------------------------------------------------------------------

pub struct AdpcmDecoder {
    id: CodecId,
    channels: usize,
    sample_rate: u32,
    /// 0 = every packet is exactly one block.
    block_align: usize,
    leftover: Vec<u8>,
    clock: DecClock,
    queue: VecDeque<Frame>,
    flushed: bool,
}

pub fn make_decoder(params: &CodecParameters, _opts: &Options) -> Result<Box<dyn Decoder>> {
    let id = params.codec_id;
    if !matches!(id, CodecId::AdpcmImaWav | CodecId::AdpcmMs) {
        return Err(Error::unsupported(format!("no ADPCM decoder for '{id}'")));
    }
    let (channels, sample_rate) = audio_params_check(params)?;
    if params.bits_per_sample != 0 && params.bits_per_sample != 4 {
        return Err(Error::unsupported(format!(
            "{id}: {} bits per sample (only 4 is supported)",
            params.bits_per_sample
        )));
    }
    let block_align = params.block_align as usize;
    if block_align != 0 && block_samples(id, block_align, channels) < 2 {
        return Err(Error::invalid(format!("{id}: block size {block_align} is too small for {channels} channels")));
    }
    Ok(Box::new(AdpcmDecoder {
        id,
        channels,
        sample_rate,
        block_align,
        leftover: Vec::new(),
        clock: DecClock::new(sample_rate),
        queue: VecDeque::new(),
        flushed: false,
    }))
}

impl AdpcmDecoder {
    fn decode_blocks(&self, data: &[u8], block: usize) -> Vec<Vec<i16>> {
        let ch = self.channels;
        let per = block_samples(self.id, block.min(data.len().max(1)), ch);
        let mut out: Vec<Vec<i16>> =
            (0..ch).map(|_| Vec::with_capacity(per * data.len().div_ceil(block.max(1)))).collect();
        for b in data.chunks(block.max(1)) {
            match self.id {
                CodecId::AdpcmImaWav => ima_decode_block(b, ch, &mut out),
                _ => ms_decode_block(b, ch, &mut out),
            }
        }
        out
    }
    fn emit(&mut self, planes: Vec<Vec<i16>>) {
        let n = planes.first().map_or(0, |p| p.len());
        if n == 0 {
            return;
        }
        let mut frame = AudioFrame::new(AudioData::S16(planes), self.sample_rate);
        self.clock.stamp(&mut frame, n);
        self.queue.push_back(Frame::Audio(frame));
    }
}

impl Decoder for AdpcmDecoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        self.clock.packet(packet, self.leftover.is_empty());
        let ba = self.block_align;
        if ba == 0 {
            let planes = self.decode_blocks(&packet.data, packet.data.len());
            self.emit(planes);
            return Ok(());
        }
        if self.leftover.is_empty() {
            let whole = packet.data.len() - packet.data.len() % ba;
            if whole > 0 {
                let planes = self.decode_blocks(&packet.data[..whole], ba);
                self.emit(planes);
            }
            self.leftover.extend_from_slice(&packet.data[whole..]);
        } else {
            self.leftover.extend_from_slice(&packet.data);
            let whole = self.leftover.len() - self.leftover.len() % ba;
            if whole > 0 {
                let planes = self.decode_blocks(&self.leftover[..whole], ba);
                self.leftover.drain(..whole);
                self.emit(planes);
            }
        }
        Ok(())
    }
    fn receive_frame(&mut self) -> Result<Frame> {
        match self.queue.pop_front() {
            Some(f) => Ok(f),
            None if self.flushed => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }
    fn flush(&mut self) -> Result<()> {
        if !self.flushed && !self.leftover.is_empty() {
            // A truncated final block still carries a valid header and some samples.
            let rest = std::mem::take(&mut self.leftover);
            let planes = self.decode_blocks(&rest, self.block_align.max(rest.len()));
            self.emit(planes);
        }
        self.flushed = true;
        Ok(())
    }
    fn reset(&mut self) {
        self.leftover.clear();
        self.queue.clear();
        self.clock.reset();
        self.flushed = false;
    }
}

// ---------------------------------------------------------------------------------
// encoder
// ---------------------------------------------------------------------------------

pub struct AdpcmEncoder {
    id: CodecId,
    params: CodecParameters,
    channels: usize,
    block_align: usize,
    frame_size: usize,
    pending: Vec<Vec<i16>>,
    ima: Vec<ImaState>,
    ms_delta: Vec<i32>,
    first_block: bool,
    clock: EncClock,
    queue: VecDeque<Packet>,
    flushed: bool,
}

pub fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    let id = cfg.params.codec_id;
    if !matches!(id, CodecId::AdpcmImaWav | CodecId::AdpcmMs) {
        return Err(Error::unsupported(format!("no ADPCM encoder for '{id}'")));
    }
    let (channels, sample_rate) = audio_params_check(&cfg.params)?;
    if id == CodecId::AdpcmMs && channels > 2 {
        return Err(Error::arg("adpcm_ms supports at most 2 channels"));
    }
    if channels > 16 {
        return Err(Error::arg(format!("{id}: too many channels ({channels})")));
    }
    let requested = match cfg.options.get_parsed::<u32>("block_size")? {
        Some(v) => v,
        None if cfg.params.block_align != 0 => cfg.params.block_align,
        None => DEFAULT_BLOCK,
    };
    if !(32..=8192).contains(&requested) {
        return Err(Error::arg(format!("{id}: block_size {requested} is out of range (32..8192)")));
    }
    let mut block_align = requested as usize;
    if id == CodecId::AdpcmImaWav {
        // header + a whole number of 8-sample groups for every channel
        block_align -= block_align % (4 * channels);
    } else if (block_align - (7 * channels).min(block_align)) % channels != 0 {
        block_align -= 1;
    }
    let frame_size = block_samples(id, block_align, channels);
    if frame_size < 3 {
        return Err(Error::arg(format!("{id}: block_size {requested} is too small for {channels} channels")));
    }
    let mut params = cfg.params.clone();
    params.media_type = MediaType::Audio;
    params.sample_fmt = Some(SampleFormat::S16);
    params.bits_per_sample = 4;
    params.block_align = block_align as u32;
    params.frame_size = frame_size as u32;
    params.bit_rate = sample_rate as u64 * block_align as u64 * 8 / frame_size as u64;
    params.initial_padding = 0;
    params.extradata = if id == CodecId::AdpcmMs { ms_extradata(frame_size as u32) } else { Vec::new() };
    Ok(Box::new(AdpcmEncoder {
        id,
        params,
        channels,
        block_align,
        frame_size,
        pending: vec![Vec::new(); channels],
        ima: vec![ImaState::default(); channels],
        ms_delta: vec![16; channels],
        first_block: true,
        clock: EncClock::new(sample_rate, cfg.time_base),
        queue: VecDeque::new(),
        flushed: false,
    }))
}

impl AdpcmEncoder {
    /// Encode `frame_size` samples starting at `at` in `pending`.
    fn encode_block(&mut self, at: usize) -> Vec<u8> {
        let mut out = vec![0u8; self.block_align];
        let ch = self.channels;
        let n = self.frame_size;
        match self.id {
            CodecId::AdpcmImaWav => {
                let hdr = 4 * ch;
                if self.first_block {
                    // start with a step close to the first difference
                    for c in 0..ch {
                        let s = &self.pending[c][at..at + n];
                        let d = (s[1] as i32 - s[0] as i32).abs();
                        self.ima[c].index = IMA_STEP.iter().position(|&x| x >= d).unwrap_or(88) as i32;
                    }
                }
                if ch == 2 {
                    // both channels side by side: two independent dependency chains
                    let l = &self.pending[0][at..at + n];
                    let r = &self.pending[1][at..at + n];
                    let (sl, sr) = self.ima.split_at_mut(1);
                    let (sl, sr) = (&mut sl[0], &mut sr[0]);
                    sl.pred = l[0] as i32;
                    sr.pred = r[0] as i32;
                    out[0..2].copy_from_slice(&l[0].to_le_bytes());
                    out[2] = sl.index as u8;
                    out[4..6].copy_from_slice(&r[0].to_le_bytes());
                    out[6] = sr.index as u8;
                    for ((o, lg), rg) in
                        out[hdr..].chunks_exact_mut(8).zip(l[1..].chunks_exact(8)).zip(r[1..].chunks_exact(8))
                    {
                        for k in 0..4 {
                            let a0 = sl.compress(lg[2 * k]);
                            let b0 = sr.compress(rg[2 * k]);
                            let a1 = sl.compress(lg[2 * k + 1]);
                            let b1 = sr.compress(rg[2 * k + 1]);
                            o[k] = a0 | (a1 << 4);
                            o[4 + k] = b0 | (b1 << 4);
                        }
                    }
                }
                for c in 0..if ch == 2 { 0 } else { ch } {
                    let s = &self.pending[c][at..at + n];
                    let st = &mut self.ima[c];
                    st.pred = s[0] as i32;
                    out[4 * c..4 * c + 2].copy_from_slice(&s[0].to_le_bytes());
                    out[4 * c + 2] = st.index as u8;
                    for (g, grp) in s[1..].chunks_exact(8).enumerate() {
                        let o = &mut out[hdr + g * hdr + 4 * c..][..4];
                        for (b, pair) in o.iter_mut().zip(grp.chunks_exact(2)) {
                            let lo = st.compress(pair[0]);
                            let hi = st.compress(pair[1]);
                            *b = lo | (hi << 4);
                        }
                    }
                }
            }
            _ => {
                let mut states = [MsState { c1: 0, c2: 0, s1: 0, s2: 0, delta: 16 }; 2];
                for c in 0..ch {
                    let s = &self.pending[c][at..at + n];
                    // pick the predictor with the smallest open-loop error
                    let mut best = (0usize, u64::MAX);
                    for (i, &(c1, c2)) in MS_COEFFS.iter().enumerate() {
                        let e: u64 = s
                            .windows(3)
                            .map(|w| (w[2] as i32 - (w[1] as i32 * c1 + w[0] as i32 * c2) / 256).unsigned_abs() as u64)
                            .sum();
                        if e < best.1 {
                            best = (i, e);
                        }
                    }
                    if self.first_block {
                        let avg = best.1 / (n as u64 - 2).max(1);
                        self.ms_delta[c] = (avg / 2).clamp(16, 32767) as i32;
                    }
                    let (c1, c2) = MS_COEFFS[best.0];
                    let delta = self.ms_delta[c].clamp(16, 32767);
                    states[c] = MsState { c1, c2, s1: s[1] as i32, s2: s[0] as i32, delta };
                    out[c] = best.0 as u8;
                    out[ch + 2 * c..ch + 2 * c + 2].copy_from_slice(&(delta as i16).to_le_bytes());
                    out[3 * ch + 2 * c..3 * ch + 2 * c + 2].copy_from_slice(&s[1].to_le_bytes());
                    out[5 * ch + 2 * c..5 * ch + 2 * c + 2].copy_from_slice(&s[0].to_le_bytes());
                }
                let body = &mut out[7 * ch..];
                if ch == 1 {
                    let s = &self.pending[0][at + 2..at + n];
                    for (b, pair) in body.iter_mut().zip(s.chunks_exact(2)) {
                        let hi = states[0].compress(pair[0]);
                        let lo = states[0].compress(pair[1]);
                        *b = (hi << 4) | lo;
                    }
                } else {
                    let l = &self.pending[0][at + 2..at + n];
                    let r = &self.pending[1][at + 2..at + n];
                    for ((b, &x), &y) in body.iter_mut().zip(l).zip(r) {
                        let hi = states[0].compress(x);
                        let lo = states[1].compress(y);
                        *b = (hi << 4) | lo;
                    }
                }
                for c in 0..ch {
                    self.ms_delta[c] = states[c].delta;
                }
            }
        }
        self.first_block = false;
        out
    }

    fn drain_full_blocks(&mut self) {
        let n = self.frame_size;
        let mut at = 0;
        while self.pending[0].len() - at >= n {
            let data = self.encode_block(at);
            let pkt = self.clock.packet(data, n);
            self.queue.push_back(pkt);
            at += n;
        }
        if at > 0 {
            for p in &mut self.pending {
                p.drain(..at);
            }
        }
    }
}

impl Encoder for AdpcmEncoder {
    fn params(&self) -> &CodecParameters {
        &self.params
    }
    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        let Frame::Audio(a) = frame else {
            return Err(Error::invalid("ADPCM encoder needs audio frames"));
        };
        if a.channels() != self.channels {
            return Err(Error::invalid(format!(
                "{}: frame has {} channels, encoder was configured for {}",
                self.id,
                a.channels(),
                self.channels
            )));
        }
        self.clock.anchor(a);
        match &a.data {
            AudioData::S16(p) => {
                for (dst, src) in self.pending.iter_mut().zip(p) {
                    dst.extend_from_slice(src);
                }
            }
            other => {
                for (dst, src) in self.pending.iter_mut().zip(other.to_s16()) {
                    dst.extend_from_slice(&src);
                }
            }
        }
        // keep the planes the same length even if the frame was ragged
        let n = self.pending.iter().map(|p| p.len()).min().unwrap_or(0);
        for p in &mut self.pending {
            p.truncate(n);
        }
        self.drain_full_blocks();
        Ok(())
    }
    fn receive_packet(&mut self) -> Result<Packet> {
        match self.queue.pop_front() {
            Some(p) => Ok(p),
            None if self.flushed => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }
    fn flush(&mut self) -> Result<()> {
        if !self.flushed {
            let have = self.pending[0].len();
            if have > 0 {
                // Pad the final block by holding the last sample (silent difference signal).
                for p in &mut self.pending {
                    let last = *p.last().unwrap_or(&0);
                    p.resize(self.frame_size, last);
                }
                let data = self.encode_block(0);
                let pkt = self.clock.packet(data, have);
                self.queue.push_back(pkt);
                for p in &mut self.pending {
                    p.clear();
                }
            }
        }
        self.flushed = true;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fffmpeg_core::Rational;

    fn tone(ch: usize, n: usize) -> Vec<Vec<i16>> {
        (0..ch)
            .map(|c| {
                (0..n)
                    .map(|i| {
                        let t = i as f64 / 44100.0;
                        let f = 440.0 * (c + 1) as f64;
                        ((t * f * std::f64::consts::TAU).sin() * 12000.0
                            + (t * 97.0 * std::f64::consts::TAU).sin() * 6000.0) as i16
                    })
                    .collect()
            })
            .collect()
    }

    fn snr_db(a: &[i16], b: &[i16]) -> f64 {
        let sig: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum();
        let err: f64 = a.iter().zip(b).map(|(&x, &y)| (x as f64 - y as f64).powi(2)).sum();
        10.0 * (sig / err.max(1.0)).log10()
    }

    fn roundtrip(
        id: CodecId,
        ch: usize,
        n: usize,
        chunk: usize,
    ) -> (Vec<Vec<i16>>, Vec<Vec<i16>>, Vec<Packet>, CodecParameters) {
        let src = tone(ch, n);
        let cfg = EncoderConfig::new(
            CodecParameters::audio(id, 44100, ch as u16, SampleFormat::S16),
            Rational::new(1, 44100),
        );
        let mut enc = make_encoder(&cfg).unwrap();
        let mut pkts = Vec::new();
        let mut at = 0;
        while at < n {
            let len = chunk.min(n - at);
            let mut f = AudioFrame::new(AudioData::S16(src.iter().map(|p| p[at..at + len].to_vec()).collect()), 44100);
            f.pts = Some(at as i64);
            enc.send_frame(&Frame::Audio(f)).unwrap();
            while let Ok(p) = enc.receive_packet() {
                pkts.push(p);
            }
            at += len;
        }
        enc.flush().unwrap();
        loop {
            match enc.receive_packet() {
                Ok(p) => pkts.push(p),
                Err(e) => {
                    assert!(e.is_eof());
                    break;
                }
            }
        }
        let params = enc.params().clone();
        let mut dec = make_decoder(&params, &Options::new()).unwrap();
        let mut out = vec![Vec::new(); ch];
        let mut pts = 0i64;
        for p in &pkts {
            assert_eq!(p.data.len(), params.block_align as usize);
            assert_eq!(p.pts, Some(pts));
            pts += p.duration;
            dec.send_packet(p).unwrap();
            while let Ok(f) = dec.receive_frame() {
                let f = f.into_audio().unwrap();
                let AudioData::S16(d) = f.data else { panic!() };
                assert_eq!(f.pts, Some(out[0].len() as i64));
                for (o, d) in out.iter_mut().zip(d) {
                    o.extend(d);
                }
            }
        }
        assert_eq!(pts, n as i64);
        (src, out, pkts, params)
    }

    #[test]
    fn ima_roundtrip_quality() {
        for ch in [1usize, 2, 3] {
            let (src, out, pkts, params) = roundtrip(CodecId::AdpcmImaWav, ch, 30000, 777);
            let fs = params.frame_size as usize;
            assert_eq!(fs, ima_block_samples(params.block_align as usize, ch));
            assert_eq!(pkts.len(), 30000usize.div_ceil(fs));
            assert_eq!(out[0].len(), pkts.len() * fs);
            for c in 0..ch {
                let snr = snr_db(&src[c], &out[c][..30000]);
                assert!(snr > 30.0, "ima ch{c}: snr {snr}");
                // block boundaries carry exact samples
                assert_eq!(src[c][fs], out[c][fs]);
            }
        }
    }

    #[test]
    fn ms_roundtrip_quality() {
        for ch in [1usize, 2] {
            let (src, out, pkts, params) = roundtrip(CodecId::AdpcmMs, ch, 30000, 1000);
            let fs = params.frame_size as usize;
            assert_eq!(fs, ms_block_samples(1024, ch));
            assert_eq!(params.extradata.len(), 32);
            assert_eq!(out[0].len(), pkts.len() * fs);
            for c in 0..ch {
                let snr = snr_db(&src[c], &out[c][..30000]);
                assert!(snr > 35.0, "ms ch{c}: snr {snr}");
                assert_eq!(&src[c][fs..fs + 2], &out[c][fs..fs + 2]);
            }
        }
    }

    #[test]
    fn block_size_option() {
        let mut cfg = EncoderConfig::new(
            CodecParameters::audio(CodecId::AdpcmImaWav, 8000, 1, SampleFormat::S16),
            Rational::new(1, 8000),
        );
        cfg.options.set("block_size", "256");
        let enc = make_encoder(&cfg).unwrap();
        assert_eq!((enc.params().block_align, enc.params().frame_size), (256, 505));
        cfg.options.set("block_size", "8");
        assert!(make_encoder(&cfg).is_err());
    }

    #[test]
    fn decoder_survives_garbage() {
        for id in [CodecId::AdpcmImaWav, CodecId::AdpcmMs] {
            for ch in [1u16, 2] {
                let mut p = CodecParameters::audio(id, 8000, ch, SampleFormat::S16);
                p.block_align = 64;
                let mut dec = make_decoder(&p, &Options::new()).unwrap();
                let junk: Vec<u8> = (0..1000u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
                for chunk in junk.chunks(37) {
                    dec.send_packet(&Packet::new(0, chunk.to_vec())).unwrap();
                    while dec.receive_frame().is_ok() {}
                }
                dec.send_packet(&Packet::new(0, vec![0xff; 3])).unwrap();
                dec.flush().unwrap();
                while dec.receive_frame().is_ok() {}
            }
        }
    }
}
