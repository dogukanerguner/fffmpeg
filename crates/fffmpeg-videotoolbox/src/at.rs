//! AudioToolbox codecs through `AudioConverter`: the `aac_at` encoder and the `aac_at`,
//! `alac_at` and `mp3_at` decoders.
//!
//! Both directions use the pull model of `AudioConverterFillComplexBuffer`: the converter
//! calls back for input, which is served from an internal FIFO. A buffer handed to the
//! converter stays alive (owned by the callback context) until the converter asks for
//! the next one, as the API requires.
use crate::bitstream::{asc_from_cookie, esds_cookie, parse_asc};
use crate::cf::{check, os_error};
use crate::ffi::*;
use fffmpeg_core::h26x::aac_make_asc;
use fffmpeg_core::{
    rescale, AudioData, AudioFrame, CodecId, CodecParameters, Decoder, Encoder, EncoderConfig, Error, Frame, Options,
    Packet, Rational, Result, SampleFormat,
};
use std::collections::VecDeque;
use std::ffi::c_void;
use std::ptr;

/// Sample rates the AAC-LC encoder accepts.
pub(crate) const AAC_ENCODE_RATES: &[u32] = &[48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000];

/// Returned by the input callbacks when the FIFO is empty but more data will come.
const NEED_MORE_INPUT: OSStatus = 0x6e_6d_6f_72; // 'nmor'

const fn layout(tag: u32, channels: u32) -> u32 {
    (tag << 16) | channels
}

/// Channel order used on our side (ffmpeg's default layouts) expressed as an
/// AudioToolbox layout tag, plus the permutation `at[i] = ours[perm[i]]`.
fn pcm_layout(channels: usize) -> Option<(u32, &'static [usize])> {
    Some(match channels {
        1 => (layout(100, 1), &[0]),
        2 => (layout(101, 2), &[0, 1]),
        3 => (layout(113, 3), &[0, 1, 2]),                // L R C
        4 => (layout(115, 4), &[0, 1, 2, 3]),             // L R C Cs
        5 => (layout(117, 5), &[0, 1, 2, 3, 4]),          // L R C Ls Rs
        6 => (layout(121, 6), &[0, 1, 2, 3, 4, 5]),       // L R C LFE Ls Rs
        7 => (layout(125, 7), &[0, 1, 2, 3, 5, 6, 4]),    // L R C LFE Ls Rs Cs   <- FL FR FC LFE BC SL SR
        8 => (layout(128, 8), &[0, 1, 2, 3, 6, 7, 4, 5]), // L R C LFE Ls Rs Rls Rrs <- FL FR FC LFE BL BR SL SR
        _ => return None,
    })
}

/// The layout AAC bitstreams use for a channel count.
fn aac_layout(channels: usize) -> Option<u32> {
    Some(match channels {
        1 => layout(100, 1),
        2 => layout(101, 2),
        3 => layout(114, 3), // C L R
        4 => layout(116, 4), // C L R Cs
        5 => layout(120, 5), // C L R Ls Rs
        6 => layout(124, 6), // C L R Ls Rs LFE
        7 => layout(142, 7), // C L R Ls Rs Cs LFE
        8 => layout(183, 8), // C L R Ls Rs Rls Rrs LFE
        _ => return None,
    })
}

/// RAII owner of an `AudioConverterRef`.
struct Converter(AudioConverterRef);

// SAFETY: an AudioConverter may be used from any thread as long as calls are not
// concurrent; `&mut self` access of the owning codec guarantees that.
unsafe impl Send for Converter {}

impl Converter {
    fn new(input: &AudioStreamBasicDescription, output: &AudioStreamBasicDescription, what: &str) -> Result<Converter> {
        let mut c: AudioConverterRef = ptr::null_mut();
        // SAFETY: valid descriptions and out pointer.
        let st = unsafe { AudioConverterNew(input, output, &mut c) };
        check(st, &format!("{what}: AudioConverterNew"))?;
        if c.is_null() {
            return Err(Error::unsupported(format!("{what}: no converter")));
        }
        Ok(Converter(c))
    }
    fn set<T: Copy>(&self, id: u32, value: &T) -> OSStatus {
        // SAFETY: `value` is a plain-old-data struct of the size we pass.
        unsafe {
            AudioConverterSetProperty(self.0, id, std::mem::size_of::<T>() as u32, value as *const T as *const c_void)
        }
    }
    fn set_bytes(&self, id: u32, bytes: &[u8]) -> OSStatus {
        // SAFETY: pointer / length describe a live byte slice.
        unsafe { AudioConverterSetProperty(self.0, id, bytes.len() as u32, bytes.as_ptr() as *const c_void) }
    }
    fn get<T: Copy + Default>(&self, id: u32) -> Option<T> {
        let mut v = T::default();
        let mut size = std::mem::size_of::<T>() as u32;
        // SAFETY: `v` is plain-old-data with room for `size` bytes.
        let st = unsafe { AudioConverterGetProperty(self.0, id, &mut size, &mut v as *mut T as *mut c_void) };
        (st == 0 && size as usize == std::mem::size_of::<T>()).then_some(v)
    }
    fn get_bytes(&self, id: u32) -> Vec<u8> {
        let mut size = 0u32;
        // SAFETY: valid out pointer; writability is not needed.
        if unsafe { AudioConverterGetPropertyInfo(self.0, id, &mut size, ptr::null_mut()) } != 0
            || size == 0
            || size > 1 << 20
        {
            return Vec::new();
        }
        let mut buf = vec![0u8; size as usize];
        // SAFETY: `buf` has `size` bytes.
        if unsafe { AudioConverterGetProperty(self.0, id, &mut size, buf.as_mut_ptr() as *mut c_void) } != 0 {
            return Vec::new();
        }
        buf.truncate(size as usize);
        buf
    }
    fn reset(&self) {
        // SAFETY: valid converter.
        unsafe { AudioConverterReset(self.0) };
    }
    /// One `AudioConverterFillComplexBuffer` call writing into `out`.
    /// Returns (status, packets produced, bytes produced, packet description).
    ///
    /// `compressed_output`: the output is a compressed format, in which case exactly one
    /// packet may be requested (there is room for one packet description). For PCM
    /// output no description array is passed at all — the converter would otherwise
    /// treat it as an array with one entry per requested frame.
    fn fill(
        &self,
        callback: AudioConverterComplexInputDataProc,
        ctx: *mut c_void,
        packets: u32,
        out: &mut [u8],
        channels: u32,
        compressed_output: bool,
    ) -> (OSStatus, u32, usize, AudioStreamPacketDescription) {
        let mut n = if compressed_output { packets.min(1) } else { packets };
        let mut list = AudioBufferList {
            mNumberBuffers: 1,
            mBuffers: [AudioBuffer {
                mNumberChannels: channels,
                mDataByteSize: out.len() as u32,
                mData: out.as_mut_ptr() as *mut c_void,
            }],
        };
        let mut desc = AudioStreamPacketDescription::default();
        let desc_ptr = if compressed_output { &mut desc as *mut AudioStreamPacketDescription } else { ptr::null_mut() };
        // SAFETY: `list` describes the writable `out` slice; `ctx` is the context the
        // callback expects and outlives this call; `desc_ptr` is NULL or points at one
        // description, matching the single packet requested for compressed output.
        let st = unsafe { AudioConverterFillComplexBuffer(self.0, callback, ctx, &mut n, &mut list, desc_ptr) };
        (st, n, list.mBuffers[0].mDataByteSize as usize, desc)
    }
}

impl Drop for Converter {
    fn drop(&mut self) {
        // SAFETY: we own the converter.
        unsafe { AudioConverterDispose(self.0) };
    }
}

fn pcm_description(rate: u32, channels: u32, fmt: SampleFormat) -> AudioStreamBasicDescription {
    let (flags, bytes) = match fmt {
        SampleFormat::F32 => (kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked, 4),
        SampleFormat::S16 => (kAudioFormatFlagIsSignedInteger | kAudioFormatFlagIsPacked, 2),
        _ => (kAudioFormatFlagIsSignedInteger | kAudioFormatFlagIsPacked, 4),
    };
    AudioStreamBasicDescription {
        mSampleRate: rate as f64,
        mFormatID: kAudioFormatLinearPCM,
        mFormatFlags: flags,
        mBytesPerPacket: bytes * channels,
        mFramesPerPacket: 1,
        mBytesPerFrame: bytes * channels,
        mChannelsPerFrame: channels,
        mBitsPerChannel: bytes * 8,
        mReserved: 0,
    }
}

// ----------------------------------------------------------------------- encoder

/// Callback context of the encoder: interleaved f32 chunks waiting to be consumed.
struct PcmFifo {
    chunks: VecDeque<Vec<f32>>,
    /// The chunk currently lent to the converter and the frames of it already handed out.
    current: Vec<f32>,
    offset: usize,
    channels: usize,
    eof: bool,
}

extern "C" fn pcm_input(
    _conv: AudioConverterRef,
    io_packets: *mut u32,
    io_data: *mut AudioBufferList,
    _out_desc: *mut *mut AudioStreamPacketDescription,
    user: *mut c_void,
) -> OSStatus {
    if io_packets.is_null() || io_data.is_null() || user.is_null() {
        return -50;
    }
    // SAFETY: `user` is the `PcmFifo` boxed inside the encoder that is currently inside
    // `AudioConverterFillComplexBuffer`; the out-pointers are valid per the API contract.
    unsafe {
        let fifo = &mut *(user as *mut PcmFifo);
        let ch = fifo.channels.max(1);
        if fifo.offset * ch >= fifo.current.len() {
            // The previous chunk is no longer referenced by the converter.
            match fifo.chunks.pop_front() {
                Some(next) => {
                    fifo.current = next;
                    fifo.offset = 0;
                }
                None => {
                    *io_packets = 0;
                    (*io_data).mBuffers[0].mData = ptr::null_mut();
                    (*io_data).mBuffers[0].mDataByteSize = 0;
                    return if fifo.eof { 0 } else { NEED_MORE_INPUT };
                }
            }
        }
        let avail = fifo.current.len() / ch - fifo.offset;
        let n = (*io_packets as usize).min(avail);
        (*io_data).mNumberBuffers = 1;
        (*io_data).mBuffers[0].mNumberChannels = ch as u32;
        (*io_data).mBuffers[0].mData = fifo.current.as_mut_ptr().add(fifo.offset * ch) as *mut c_void;
        (*io_data).mBuffers[0].mDataByteSize = (n * ch * 4) as u32;
        fifo.offset += n;
        *io_packets = n as u32;
    }
    0
}

pub(crate) struct AacEncoder {
    conv: Converter,
    fifo: Box<PcmFifo>,
    params: CodecParameters,
    time_base: Rational,
    sample_rate: u32,
    channels: usize,
    perm: &'static [usize],
    frame_size: u32,
    priming: i64,
    max_packet: usize,
    /// pts of the first input sample, in samples.
    anchor: Option<i64>,
    packets_out: i64,
    out: VecDeque<Packet>,
    flushed: bool,
    finished: bool,
}

impl AacEncoder {
    pub(crate) fn new(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
        let p = &cfg.params;
        let o = &cfg.options;
        let rate = p.sample_rate;
        let channels = p.channels as usize;
        if rate == 0 || channels == 0 {
            return Err(Error::arg("aac_at: sample rate and channel count are required"));
        }
        let (in_layout, perm) = pcm_layout(channels)
            .ok_or_else(|| Error::unsupported(format!("aac_at: {channels} channels are not supported")))?;
        let out_layout = aac_layout(channels).unwrap();
        let (format_id, profile) = match o.get("profile").map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            None | Some("aac_low") | Some("lc") | Some("aac_lc") | Some("1") => (kAudioFormatMPEG4AAC, 1),
            Some("aac_he") | Some("he") | Some("he_aac") | Some("4") => (kAudioFormatMPEG4AAC_HE, 4),
            Some("aac_he_v2") | Some("he_v2") | Some("hev2") | Some("28") => (kAudioFormatMPEG4AAC_HE_V2, 28),
            Some("aac_ld") | Some("ld") | Some("22") => (kAudioFormatMPEG4AAC_LD, 22),
            Some("aac_eld") | Some("eld") | Some("38") => (kAudioFormatMPEG4AAC_ELD, 38),
            Some(other) => return Err(Error::arg(format!("aac_at: unknown profile '{other}'"))),
        };
        // (parametric stereo of one channel is none: ffmpeg makes HE-AAC, too)
        let (format_id, profile): (u32, i32) =
            if (profile, channels) == (28, 1) { (kAudioFormatMPEG4AAC_HE, 4) } else { (format_id, profile) };
        if format_id == kAudioFormatMPEG4AAC_HE_V2 && channels != 2 {
            return Err(Error::arg("aac_at: HE-AAC v2 needs stereo input"));
        }
        let input = pcm_description(rate, channels as u32, SampleFormat::F32);
        let output = AudioStreamBasicDescription {
            mSampleRate: rate as f64,
            mFormatID: format_id,
            mChannelsPerFrame: channels as u32,
            ..Default::default()
        };
        let conv = Converter::new(&input, &output, "aac_at").map_err(|e| match e {
            Error::InvalidData(m) | Error::Unsupported(m) => {
                Error::Unsupported(format!("{m} ({rate} Hz, {channels} channels is not supported by this AAC profile)"))
            }
            other => other,
        })?;
        if channels > 2 {
            let il = AudioChannelLayout { mChannelLayoutTag: in_layout, ..Default::default() };
            let ol = AudioChannelLayout { mChannelLayoutTag: out_layout, ..Default::default() };
            check(conv.set(kAudioConverterInputChannelLayout, &il), "aac_at: input channel layout")?;
            check(conv.set(kAudioConverterOutputChannelLayout, &ol), "aac_at: output channel layout")?;
        }

        // ---- rate control
        let q = match o.get("q").or_else(|| o.get("global_quality")).or_else(|| o.get("qscale")) {
            Some(v) => Some(
                v.trim()
                    .parse::<f64>()
                    .map_err(|_| Error::arg(format!("aac_at: invalid quality '{v}'")))?
                    .clamp(0.0, 14.0),
            ),
            None => None,
        };
        let mode_opt = o.get("aac_at_mode").or_else(|| o.get("mode")).map(|s| s.trim().to_ascii_lowercase());
        let mode = match mode_opt.as_deref() {
            None | Some("auto") | Some("-1") => {
                if q.is_some() {
                    kAudioCodecBitRateControlMode_Variable
                } else {
                    // as in ffmpeg: constant unless a quality is asked for
                    kAudioCodecBitRateControlMode_Constant
                }
            }
            Some("cbr") | Some("0") => kAudioCodecBitRateControlMode_Constant,
            Some("abr") | Some("1") => kAudioCodecBitRateControlMode_LongTermAverage,
            Some("cvbr") | Some("2") => kAudioCodecBitRateControlMode_VariableConstrained,
            Some("vbr") | Some("3") => kAudioCodecBitRateControlMode_Variable,
            Some(other) => return Err(Error::arg(format!("aac_at: unknown mode '{other}' (auto|cbr|abr|cvbr|vbr)"))),
        };
        let st = conv.set(kAudioCodecPropertyBitRateControlMode, &mode);
        if st != 0 && mode_opt.is_some() {
            return Err(os_error(st, "aac_at: selecting the rate control mode"));
        }
        let mode = if st == 0 {
            mode
        } else {
            conv.get::<u32>(kAudioCodecPropertyBitRateControlMode)
                .unwrap_or(kAudioCodecBitRateControlMode_LongTermAverage)
        };
        let mut bit_rate = 0u64;
        if mode == kAudioCodecBitRateControlMode_Variable {
            // ffmpeg scale: 0 (best) .. 14 (worst); AudioToolbox: 127 (best) .. 0.
            let quality = (127.0 - q.unwrap_or(4.0) * 9.0).round().clamp(0.0, 127.0) as u32;
            check(conv.set(kAudioCodecPropertySoundQualityForVBR, &quality), "aac_at: VBR quality")?;
        } else {
            // ffmpeg's default for `aac_at` is 128 kbit/s whatever the rate, the channels and the
            // profile, or what the encoder accepts next to it. In place of the native encoder
            // (nobody asked for `aac_at`) it is the default of that one: 69 kbit/s for a single
            // channel, 128 for a pair and 16 for the LFE channel.
            let native = match channels {
                1 => 69_000,
                2 => 128_000,
                3 => 197_000,
                4 => 266_000,
                5 => 325_000,
                _ => 341_000,
            };
            let mut want = match p.bit_rate {
                0 if o.get_bool("by_default", false) => native,
                0 => 128_000,
                asked => asked,
            };
            // Snap to what the encoder accepts for this rate / layout.
            let raw = conv.get_bytes(kAudioConverterApplicableEncodeBitRates);
            let ranges: Vec<(f64, f64)> = raw
                .chunks_exact(16)
                .map(|c| {
                    (f64::from_ne_bytes(c[..8].try_into().unwrap()), f64::from_ne_bytes(c[8..].try_into().unwrap()))
                })
                .filter(|r| r.0 > 0.0 && r.1 >= r.0)
                .collect();
            let w = want as f64;
            if !ranges.is_empty() && !ranges.iter().any(|r| w >= r.0 && w <= r.1) {
                let mut best = ranges[0].0;
                for r in &ranges {
                    for cand in [r.0, r.1] {
                        if (cand - w).abs() < (best - w).abs() {
                            best = cand;
                        }
                    }
                }
                want = best as u64;
            }
            let br = want.min(u32::MAX as u64) as u32;
            check(conv.set(kAudioConverterEncodeBitRate, &br), "aac_at: bit rate")?;
            bit_rate = conv.get::<u32>(kAudioConverterEncodeBitRate).unwrap_or(br) as u64;
        }
        // 0 (fastest) .. 127 (best); ffmpeg's `aac_at_quality` 0 (best) .. 2 (fast).
        let codec_quality: u32 = match o.get_parsed::<u32>("aac_at_quality")? {
            None | Some(0) => 127,
            Some(1) => 64,
            Some(_) => 0,
        };
        conv.set(kAudioConverterCodecQuality, &codec_quality);

        // ---- what the encoder settled on
        let actual: AudioStreamBasicDescription = conv
            .get(kAudioConverterCurrentOutputStreamDescription)
            .ok_or_else(|| Error::invalid("aac_at: cannot query the output format"))?;
        let frame_size = if actual.mFramesPerPacket > 0 { actual.mFramesPerPacket } else { 1024 };
        let prime: AudioConverterPrimeInfo = conv
            .get(kAudioConverterPrimeInfo)
            .unwrap_or(AudioConverterPrimeInfo { leadingFrames: 2112, trailingFrames: 0 });
        let max_packet =
            conv.get::<u32>(kAudioConverterPropertyMaximumOutputPacketSize).unwrap_or(0).max(768 * channels as u32)
                as usize;
        let cookie = conv.get_bytes(kAudioConverterCompressionMagicCookie);
        let mut asc = asc_from_cookie(&cookie);
        if asc.len() < 2 {
            asc = aac_make_asc(2, rate, channels.min(7) as u8);
        }

        let mut params = p.clone();
        params.media_type = fffmpeg_core::MediaType::Audio;
        params.codec_id = CodecId::Aac;
        params.extradata = asc;
        params.bit_rate = bit_rate;
        params.profile = Some(profile);
        params.frame_size = frame_size;
        params.initial_padding = prime.leadingFrames;
        params.sample_fmt = Some(p.sample_fmt.unwrap_or(SampleFormat::F32));
        params.bits_per_sample = 0;
        params.block_align = 0;
        let time_base =
            if cfg.time_base.num > 0 && cfg.time_base.den > 0 { cfg.time_base } else { Rational::new(1, rate as i64) };
        Ok(Box::new(AacEncoder {
            conv,
            fifo: Box::new(PcmFifo { chunks: VecDeque::new(), current: Vec::new(), offset: 0, channels, eof: false }),
            params,
            time_base,
            sample_rate: rate,
            channels,
            perm,
            frame_size,
            priming: prime.leadingFrames as i64,
            max_packet,
            anchor: None,
            packets_out: 0,
            out: VecDeque::new(),
            flushed: false,
            finished: false,
        }))
    }

    /// Pull packets out of the converter until it wants more input (or is done).
    fn drain(&mut self) -> Result<()> {
        if self.finished {
            return Ok(());
        }
        let sr = Rational::new(1, self.sample_rate as i64);
        loop {
            let mut buf = vec![0u8; self.max_packet];
            let ctx = &mut *self.fifo as *mut PcmFifo as *mut c_void;
            let (st, n, bytes, desc) = self.conv.fill(pcm_input, ctx, 1, &mut buf, self.channels as u32, true);
            if n > 0 {
                let size = if desc.mDataByteSize > 0 { desc.mDataByteSize as usize } else { bytes };
                let start = desc.mStartOffset.max(0) as usize;
                if start + size > buf.len() {
                    return Err(Error::invalid("aac_at: packet exceeds the output buffer"));
                }
                let data = if start == 0 {
                    buf.truncate(size);
                    buf
                } else {
                    buf[start..start + size].to_vec()
                };
                let first = self.anchor.unwrap_or(0) - self.priming + self.packets_out * self.frame_size as i64;
                self.packets_out += 1;
                let mut pkt = Packet::new(0, data);
                let pts = rescale(first, sr, self.time_base);
                pkt.pts = Some(pts);
                pkt.dts = Some(pts);
                pkt.duration = rescale(first + self.frame_size as i64, sr, self.time_base) - pts;
                pkt.time_base = self.time_base;
                pkt.key = true;
                self.out.push_back(pkt);
            }
            if st == NEED_MORE_INPUT {
                return Ok(());
            }
            if st != 0 {
                return Err(os_error(st, "aac_at: AudioConverterFillComplexBuffer"));
            }
            if n == 0 {
                // End of stream reached (only happens after `flush`).
                self.finished = true;
                return Ok(());
            }
        }
    }
}

impl Encoder for AacEncoder {
    fn params(&self) -> &CodecParameters {
        &self.params
    }

    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        let Frame::Audio(a) = frame else { return Err(Error::arg("aac_at: expected an audio frame")) };
        if a.channels() != self.channels {
            return Err(Error::arg(format!(
                "aac_at: frame has {} channels, encoder was opened with {}",
                a.channels(),
                self.channels
            )));
        }
        if a.sample_rate != self.sample_rate {
            return Err(Error::arg(format!(
                "aac_at: frame sample rate {} does not match the encoder ({})",
                a.sample_rate, self.sample_rate
            )));
        }
        if self.flushed {
            return Err(Error::arg("aac_at: frame sent after flush"));
        }
        let n = a.samples();
        if n == 0 {
            return Ok(());
        }
        if self.anchor.is_none() {
            self.anchor = Some(a.pts.map_or(0, |p| rescale(p, a.time_base, Rational::new(1, self.sample_rate as i64))));
        }
        let ch = self.channels;
        let mut chunk = vec![0f32; n * ch];
        let planes_f32;
        let planes: &[Vec<f32>] = match &a.data {
            AudioData::F32(p) => p,
            other => {
                planes_f32 = other.to_f32();
                &planes_f32
            }
        };
        for (slot, &src) in self.perm.iter().enumerate() {
            let plane = &planes[src];
            for (frame, s) in chunk.chunks_exact_mut(ch).zip(plane.iter()) {
                frame[slot] = *s;
            }
        }
        self.fifo.chunks.push_back(chunk);
        self.drain()
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        match self.out.pop_front() {
            Some(p) => Ok(p),
            None if self.flushed => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }

    fn flush(&mut self) -> Result<()> {
        if self.flushed {
            return Ok(());
        }
        self.flushed = true;
        self.fifo.eof = true;
        if self.anchor.is_none() {
            // Nothing was ever sent: produce no packets.
            self.finished = true;
            return Ok(());
        }
        self.drain()
    }
}

pub(crate) fn make_aac_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    AacEncoder::new(cfg)
}

// ----------------------------------------------------------------------- decoders

/// Callback context of the decoders: compressed packets waiting to be consumed.
struct PacketFifo {
    packets: VecDeque<Vec<u8>>,
    current: Vec<u8>,
    desc: AudioStreamPacketDescription,
    channels: u32,
    eof: bool,
}

extern "C" fn packet_input(
    _conv: AudioConverterRef,
    io_packets: *mut u32,
    io_data: *mut AudioBufferList,
    out_desc: *mut *mut AudioStreamPacketDescription,
    user: *mut c_void,
) -> OSStatus {
    if io_packets.is_null() || io_data.is_null() || user.is_null() {
        return -50;
    }
    // SAFETY: `user` is the `PacketFifo` boxed inside the decoder that is currently inside
    // `AudioConverterFillComplexBuffer`; the out-pointers are valid per the API contract.
    // `current` and `desc` stay untouched until the next invocation of this callback.
    unsafe {
        let fifo = &mut *(user as *mut PacketFifo);
        match fifo.packets.pop_front() {
            Some(p) => {
                fifo.current = p;
                fifo.desc = AudioStreamPacketDescription {
                    mStartOffset: 0,
                    mVariableFramesInPacket: 0,
                    mDataByteSize: fifo.current.len() as u32,
                };
                (*io_data).mNumberBuffers = 1;
                (*io_data).mBuffers[0].mNumberChannels = fifo.channels;
                (*io_data).mBuffers[0].mData = fifo.current.as_mut_ptr() as *mut c_void;
                (*io_data).mBuffers[0].mDataByteSize = fifo.current.len() as u32;
                if !out_desc.is_null() {
                    *out_desc = &mut fifo.desc;
                }
                *io_packets = 1;
                0
            }
            None => {
                *io_packets = 0;
                (*io_data).mBuffers[0].mData = ptr::null_mut();
                (*io_data).mBuffers[0].mDataByteSize = 0;
                if fifo.eof {
                    0
                } else {
                    NEED_MORE_INPUT
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AtCodec {
    Aac,
    Alac,
    Mp3,
}

impl AtCodec {
    fn name(self) -> &'static str {
        match self {
            AtCodec::Aac => "aac_at",
            AtCodec::Alac => "alac_at",
            AtCodec::Mp3 => "mp3_at",
        }
    }
}

struct Open {
    conv: Converter,
    sample_rate: u32,
    channels: usize,
    out_fmt: SampleFormat,
    /// `ours[perm[i]] = at[i]` (inverse of the encoder's permutation is applied on output).
    perm: &'static [usize],
    frames_per_packet: usize,
}

pub(crate) struct AtDecoder {
    codec: AtCodec,
    params: CodecParameters,
    open: Option<Open>,
    fifo: Box<PacketFifo>,
    out: VecDeque<AudioFrame>,
    /// Anchor pts (in `time_base`) and the samples emitted since.
    anchor: Option<i64>,
    time_base: Rational,
    emitted: i64,
    /// Silent samples still to put in front of the output so that it lines up with the
    /// packet timeline (see [`MP3_DECODER_DELAY`]).
    lead: usize,
    packets_in: i64,
    flushed: bool,
    finished: bool,
}

/// AudioToolbox's MP3 decoder removes its own 529 sample delay (and returns the tail on
/// flush instead). Every other MP3 decoder — ffmpeg's included — emits exactly 1152 / 576
/// samples per packet with that delay in front, and containers count their
/// `initial_padding` accordingly, so the same alignment is restored here.
const MP3_DECODER_DELAY: usize = 529;

/// (sample rate, channels, samples per frame, layer) from an MPEG audio frame header.
fn parse_mpa_header(d: &[u8]) -> Option<(u32, u32, u32, u32)> {
    if d.len() < 4 || d[0] != 0xff || d[1] & 0xe0 != 0xe0 {
        return None;
    }
    let version = (d[1] >> 3) & 3; // 0 = 2.5, 2 = 2, 3 = 1
    let layer = 4 - ((d[1] >> 1) & 3) as u32;
    let rate_idx = ((d[2] >> 2) & 3) as usize;
    if version == 1 || layer == 4 || rate_idx == 3 {
        return None;
    }
    let base = [44100u32, 48000, 32000][rate_idx];
    let rate = match version {
        3 => base,
        2 => base / 2,
        _ => base / 4,
    };
    let channels = if d[3] >> 6 == 3 { 1 } else { 2 };
    let spf = match (layer, version) {
        (1, _) => 384,
        (2, _) => 1152,
        (_, 3) => 1152,
        _ => 576,
    };
    Some((rate, channels, spf, layer))
}

impl AtDecoder {
    fn new(codec: AtCodec, params: &CodecParameters, _opts: &Options) -> Result<Box<dyn Decoder>> {
        let mut d = AtDecoder {
            codec,
            params: params.clone(),
            open: None,
            fifo: Box::new(PacketFifo {
                packets: VecDeque::new(),
                current: Vec::new(),
                desc: Default::default(),
                channels: 0,
                eof: false,
            }),
            out: VecDeque::new(),
            anchor: None,
            time_base: Rational::new(1, params.sample_rate.max(1) as i64),
            emitted: 0,
            lead: 0,
            packets_in: 0,
            flushed: false,
            finished: false,
        };
        // MP3 is self-describing: wait for the first frame header.
        if codec != AtCodec::Mp3 {
            d.open(&[])?;
        }
        Ok(Box::new(d))
    }

    fn open(&mut self, first_packet: &[u8]) -> Result<()> {
        let name = self.codec.name();
        let p = &self.params;
        let mut cookie: Vec<u8> = Vec::new();
        let mut out_fmt = SampleFormat::F32;
        let mut input = AudioStreamBasicDescription::default();
        match self.codec {
            AtCodec::Aac => {
                let asc = if p.extradata.len() >= 2 {
                    p.extradata.clone()
                } else if p.sample_rate > 0 && p.channels > 0 {
                    aac_make_asc(2, p.sample_rate, p.channels.min(7) as u8)
                } else {
                    return Err(Error::invalid("aac_at: missing AudioSpecificConfig"));
                };
                let info = parse_asc(&asc)?;
                let mut channels = match info.channel_config {
                    0 => p.channels as u32,
                    c @ 1..=6 => c as u32,
                    11 => 7,
                    7 | 12 | 14 => 8,
                    c => return Err(Error::unsupported(format!("aac_at: channel configuration {c} is not supported"))),
                };
                input.mFormatID = match (info.object_type, info.sbr) {
                    (2, 0) | (1, 0) | (3, 0) | (4, 0) => kAudioFormatMPEG4AAC,
                    (2, 1) => kAudioFormatMPEG4AAC_HE,
                    (2, _) => kAudioFormatMPEG4AAC_HE_V2,
                    (23, _) => kAudioFormatMPEG4AAC_LD,
                    (39, _) => kAudioFormatMPEG4AAC_ELD,
                    (ot, _) => {
                        return Err(Error::unsupported(format!("aac_at: audio object type {ot} is not supported")))
                    }
                };
                if info.sbr == 2 {
                    channels = 2;
                }
                if channels == 0 || channels > 8 {
                    return Err(Error::unsupported("aac_at: unsupported channel configuration"));
                }
                let base = if info.frame_length_960 { 960 } else { 1024 };
                input.mSampleRate = if info.sbr > 0 { info.ext_sample_rate } else { info.sample_rate } as f64;
                input.mFramesPerPacket =
                    if info.sbr > 0 && info.ext_sample_rate == info.sample_rate * 2 { base * 2 } else { base };
                input.mChannelsPerFrame = channels;
                cookie = esds_cookie(&asc);
            }
            AtCodec::Alac => {
                // 36 byte form: atom header + 24 byte ALACSpecificConfig.
                let cfg: &[u8] = match p.extradata.len() {
                    n if n >= 36 && &p.extradata[4..8] == b"alac" => &p.extradata[12..36],
                    24 => &p.extradata,
                    _ => return Err(Error::invalid("alac_at: missing ALAC magic cookie")),
                };
                let frame_len = u32::from_be_bytes([cfg[0], cfg[1], cfg[2], cfg[3]]);
                let depth = cfg[5];
                let channels = cfg[9] as u32;
                let rate = u32::from_be_bytes([cfg[20], cfg[21], cfg[22], cfg[23]]);
                if frame_len == 0 || frame_len > 1 << 16 || channels == 0 || channels > 8 || rate == 0 {
                    return Err(Error::invalid("alac_at: invalid ALAC configuration"));
                }
                input.mFormatID = kAudioFormatAppleLossless;
                input.mFormatFlags = match depth {
                    16 => 1,
                    20 => 2,
                    24 => 3,
                    32 => 4,
                    _ => return Err(Error::unsupported(format!("alac_at: unsupported bit depth {depth}"))),
                };
                input.mSampleRate = rate as f64;
                input.mFramesPerPacket = frame_len;
                input.mChannelsPerFrame = channels;
                out_fmt = if depth == 16 { SampleFormat::S16 } else { SampleFormat::S32 };
                cookie = cfg.to_vec();
            }
            AtCodec::Mp3 => {
                let (rate, channels, spf, layer) =
                    parse_mpa_header(first_packet).ok_or_else(|| Error::invalid("mp3_at: not an MPEG audio frame"))?;
                if layer != 3 {
                    return Err(Error::unsupported(format!("mp3_at: MPEG audio layer {layer} is not supported")));
                }
                input.mFormatID = kAudioFormatMPEGLayer3;
                self.lead = MP3_DECODER_DELAY;
                input.mSampleRate = rate as f64;
                input.mFramesPerPacket = spf;
                input.mChannelsPerFrame = channels;
            }
        }
        let rate = input.mSampleRate as u32;
        let channels = input.mChannelsPerFrame as usize;
        let output = pcm_description(rate, channels as u32, out_fmt);
        let conv = Converter::new(&input, &output, name)?;
        if !cookie.is_empty() {
            let st = conv.set_bytes(kAudioConverterDecompressionMagicCookie, &cookie);
            check(st, &format!("{name}: setting the magic cookie"))?;
        }
        let mut perm: &'static [usize] = &[0, 1, 2, 3, 4, 5, 6, 7];
        if channels > 2 && self.codec == AtCodec::Aac {
            if let Some((tag, p)) = pcm_layout(channels) {
                let l = AudioChannelLayout { mChannelLayoutTag: tag, ..Default::default() };
                if conv.set(kAudioConverterOutputChannelLayout, &l) == 0 {
                    perm = p;
                }
            }
        }
        self.fifo.channels = channels as u32;
        self.time_base = Rational::new(1, rate as i64);
        self.open = Some(Open {
            conv,
            sample_rate: rate,
            channels,
            out_fmt,
            perm,
            frames_per_packet: input.mFramesPerPacket.max(1) as usize,
        });
        Ok(())
    }

    fn drain(&mut self) -> Result<()> {
        let Some(open) = &self.open else { return Ok(()) };
        if self.finished {
            return Ok(());
        }
        let bytes_per_frame = open.out_fmt.bytes() * open.channels;
        let cap_frames = open.frames_per_packet.max(1024) * 2;
        let mut buf = vec![0u8; cap_frames * bytes_per_frame];
        loop {
            let ctx = &mut *self.fifo as *mut PacketFifo as *mut c_void;
            let (st, frames, _bytes, _) =
                open.conv.fill(packet_input, ctx, cap_frames as u32, &mut buf, open.channels as u32, false);
            let got = (frames as usize).min(cap_frames);
            let mut frames = got;
            // Leading silence that restores the decoder delay AudioToolbox removed.
            let lead = if frames > 0 { std::mem::take(&mut self.lead) } else { 0 };
            if self.codec == AtCodec::Mp3 {
                // ...and the matching cut at the end: never more than the packets hold.
                let room =
                    (self.packets_in * open.frames_per_packet as i64 - self.emitted - lead as i64).max(0) as usize;
                frames = frames.min(room);
            }
            if frames + lead > 0 {
                let raw = &buf[..frames * bytes_per_frame];
                let ch = open.channels;
                let data = match open.out_fmt {
                    SampleFormat::S16 => {
                        let mut planes = vec![Vec::with_capacity(frames); ch];
                        for f in raw.chunks_exact(bytes_per_frame) {
                            for (i, s) in f.chunks_exact(2).enumerate() {
                                planes[open.perm[i]].push(i16::from_ne_bytes([s[0], s[1]]));
                            }
                        }
                        AudioData::S16(planes)
                    }
                    SampleFormat::S32 => {
                        let mut planes = vec![Vec::with_capacity(frames); ch];
                        for f in raw.chunks_exact(bytes_per_frame) {
                            for (i, s) in f.chunks_exact(4).enumerate() {
                                planes[open.perm[i]].push(i32::from_ne_bytes([s[0], s[1], s[2], s[3]]));
                            }
                        }
                        AudioData::S32(planes)
                    }
                    _ => {
                        let mut planes = vec![Vec::with_capacity(frames + lead); ch];
                        for p in planes.iter_mut() {
                            p.resize(lead, 0.0);
                        }
                        for f in raw.chunks_exact(bytes_per_frame) {
                            for (i, s) in f.chunks_exact(4).enumerate() {
                                planes[open.perm[i]].push(f32::from_ne_bytes([s[0], s[1], s[2], s[3]]));
                            }
                        }
                        AudioData::F32(planes)
                    }
                };
                let mut af = AudioFrame::new(data, open.sample_rate);
                let sr = Rational::new(1, open.sample_rate as i64);
                af.time_base = self.time_base;
                af.pts = Some(self.anchor.unwrap_or(0) + rescale(self.emitted, sr, self.time_base));
                self.emitted += (frames + lead) as i64;
                self.out.push_back(af);
            }
            if st == NEED_MORE_INPUT {
                return Ok(());
            }
            if st != 0 {
                // Drop whatever the converter still holds and carry on with the next packet.
                open.conv.reset();
                self.fifo.packets.clear();
                return Err(os_error(st, &format!("{}: AudioConverterFillComplexBuffer", self.codec.name())));
            }
            if got == 0 {
                self.finished = true;
                return Ok(());
            }
        }
    }
}

impl Decoder for AtDecoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        if packet.data.is_empty() {
            return Ok(());
        }
        if self.flushed {
            return Err(Error::arg(format!("{}: packet sent after flush (call reset first)", self.codec.name())));
        }
        if self.open.is_none() {
            self.open(&packet.data)?;
        }
        if self.anchor.is_none() {
            if packet.time_base.num > 0 && packet.time_base.den > 0 {
                self.time_base = packet.time_base;
            }
            self.anchor = Some(packet.pts.or(packet.dts).unwrap_or(0));
            self.emitted = 0;
        }
        self.fifo.packets.push_back(packet.data.clone());
        self.packets_in += 1;
        self.drain()
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        match self.out.pop_front() {
            Some(f) => Ok(Frame::Audio(f)),
            None if self.flushed => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }

    fn flush(&mut self) -> Result<()> {
        if self.flushed {
            return Ok(());
        }
        self.flushed = true;
        self.fifo.eof = true;
        self.drain()
    }

    fn reset(&mut self) {
        if let Some(o) = &self.open {
            o.conv.reset();
        }
        self.fifo.packets.clear();
        self.fifo.eof = false;
        self.out.clear();
        self.anchor = None;
        self.emitted = 0;
        self.lead = if self.codec == AtCodec::Mp3 { MP3_DECODER_DELAY } else { 0 };
        self.packets_in = 0;
        self.flushed = false;
        self.finished = false;
    }
}

pub(crate) fn make_aac_decoder(p: &CodecParameters, o: &Options) -> Result<Box<dyn Decoder>> {
    AtDecoder::new(AtCodec::Aac, p, o)
}
pub(crate) fn make_alac_decoder(p: &CodecParameters, o: &Options) -> Result<Box<dyn Decoder>> {
    AtDecoder::new(AtCodec::Alac, p, o)
}
pub(crate) fn make_mp3_decoder(p: &CodecParameters, o: &Options) -> Result<Box<dyn Decoder>> {
    AtDecoder::new(AtCodec::Mp3, p, o)
}
