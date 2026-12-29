//! Decoding of one substream: audio frame and audio block syntax of AC-3 (clause 4.3)
//! and E-AC-3 (clause E.1.2), exponents, bit allocation, mantissas, coupling,
//! rematrixing, spectral extension and the inverse transform.
use crate::bitalloc::{calc_bap, calc_mask, calc_psd, BitAllocParams, Dba};
use crate::bits::Bits;
use crate::header::{Header, STREAM_INDEPENDENT};
use crate::mdct::Imdct;
use crate::tables::*;
use crate::vq;

/// Index of the coupling channel; full bandwidth channels are 1..=fbw, the LFE follows.
const CPL: usize = 0;
const MAX_CH: usize = 7;
const EXP_REUSE: u8 = 0;
pub const BLOCK: usize = 256;

type Res = Result<(), &'static str>;

/// Pseudo random numbers for the zero-mantissa dither and the spectral extension noise:
/// a counter put through an integer hash. The numbers do not depend on one another, so
/// a run of dither values is computed several at a time.
#[derive(Clone, Copy)]
pub struct Noise(pub u32);

impl Noise {
    pub fn seeded(seed: u64) -> Noise {
        // splitmix64 finalizer: decorrelates consecutive frame numbers
        let mut z = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        Noise((z ^ (z >> 31)) as u32)
    }

    /// The `lowbias32` hash: a bijection of the 32-bit numbers without visible structure.
    #[inline(always)]
    fn hash(mut x: u32) -> u32 {
        x ^= x >> 16;
        x = x.wrapping_mul(0x7feb_352d);
        x ^= x >> 15;
        x = x.wrapping_mul(0x846c_a68b);
        x ^ (x >> 16)
    }

    #[inline(always)]
    pub fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(1);
        Noise::hash(self.0)
    }

    /// The dither of a zero-bit mantissa: uniform in ±0.707 (clause 6.3.4), in units of 2^-23.
    #[inline(always)]
    fn dither_value(n: u32) -> i32 {
        ((((n >> 8) * 181) >> 8) as i32) - 5931008
    }

    /// Dither for a run of zero-bit mantissas, scaled by their exponents: the same
    /// values as one [`Noise::next`] per mantissa.
    #[inline(always)]
    fn dither(&mut self, fixed: &mut [i32], exps: &[u8]) {
        let base = self.0;
        for (i, (f, &e)) in fixed.iter_mut().zip(exps).enumerate() {
            *f = Noise::dither_value(Noise::hash(base.wrapping_add(i as u32 + 1))) >> (e & 31);
        }
        self.0 = base.wrapping_add(fixed.len() as u32);
    }
}

/// Coding tools met while decoding (diagnostics and test coverage).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub frames: u64,
    pub blocks: u64,
    pub short_blocks: u64,
    pub coupled_blocks: u64,
    pub phase_flag_blocks: u64,
    pub rematrixed_bands: u64,
    pub dba_segments: u64,
    pub d15: u64,
    pub d25: u64,
    pub d45: u64,
    /// Blocks with a `dynrng` word other than unity gain.
    pub drc_blocks: u64,
    /// Mantissas per bap value.
    pub bap: [u64; 16],
    /// Zero-bit mantissas that received dither.
    pub dithered: u64,
    pub skip_bytes: u64,
    pub aht_channels: u64,
    pub aht_vq: u64,
    /// GAQ coded bins per gain mode.
    pub aht_gaq: [u64; 4],
    pub aht_gaq_large: u64,
    pub spx_blocks: u64,
    pub spx_atten: u64,
    pub transient_proc: u64,
    pub dependent_frames: u64,
    pub crc_errors: u64,
    pub concealed_blocks: u64,
    pub ecpl_frames: u64,
}

/// What a test needs to know about one decoded block to compare it with another
/// decoder in the transform domain.
#[derive(Clone, Debug)]
pub struct BlockTrace {
    /// Channels (coded order) that used the short transforms.
    pub short: [bool; 6],
    /// The overlap-add buffers were rearranged before this block
    /// ([`Substream::emulate_ffmpeg_quirks`]): it and the block before it cannot be
    /// compared in the transform domain.
    pub rearranged: bool,
    /// Per coded channel and bin: the largest magnitude that decoder noise (dither,
    /// spectral extension noise) can add to the coefficient, in output units
    /// (coefficients as fed to the inverse transform). Zero for bins that every
    /// conforming decoder reconstructs identically; infinite for concealed blocks.
    pub bound: Vec<[f32; 256]>,
}

/// A place in a syncframe that bitstream surgery (`verify`) can use to switch on
/// syntax elements that an encoder at hand never produces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mark {
    /// The `blkswe`, `dithflage` and `dbaflde` bits of an E-AC-3 audio frame.
    BlockSwitchEnable,
    DitherEnable,
    DbaEnable,
    /// Start of an audio block: where block switch and dither flags are coded.
    BlockStart,
    /// A coded block switch flag.
    BlockSwitchBit,
    /// The `phsflginu` bit.
    PhaseInUse,
    /// Where the phase flags of this many coupling bands would be coded.
    PhaseSlot(u8),
    /// Where `deltbaie` would be coded in a frame without delta bit allocation; with
    /// the block number, whether a coupling channel exists and the number of full
    /// bandwidth channels.
    DbaSlot(u8, bool, u8),
    /// A mantissa code of the last block: its width and the number of valid values
    /// (0: all).
    Mantissa(u8, u8),
}

/// Largest dither magnitude of a zero-bit mantissa, in 2^-23 units (±0.707).
const DITHER_AMPLITUDE: f32 = 5931009.0;
/// The same for AHT channels, where ±0.5 is added before the inverse DCT whose rows
/// have an absolute sum of at most 1 + 5 sqrt(2).
const AHT_DITHER_AMPLITUDE: f32 = 4194304.0 * 8.08;

/// State of the grouped mantissa codes of one block (clause 6.3.3): values still
/// pending from the last 3-level, 5-level and 11-level group.
#[derive(Default)]
struct Groups {
    b1: [i32; 2],
    b1_left: u8,
    b2: [i32; 2],
    b2_left: u8,
    b4: i32,
    b4_left: u8,
}

pub struct Substream {
    // ---- state kept between frames
    pub delay: [[f32; BLOCK]; 6],
    /// Last output block of every channel (repeated to conceal errors).
    last: [[f32; BLOCK]; 6],
    last_channels: usize,

    // ---- frame syntax
    eac3: bool,
    block_switch_syntax: bool,
    dither_flag_syntax: bool,
    bit_allocation_syntax: bool,
    fast_gain_syntax: bool,
    dba_syntax: bool,
    skip_syntax: bool,
    /// 0: per frame, 1: per block (one fine offset), 2: per block and channel.
    snr_offset_strategy: u8,
    cpl_strategy_exists: [bool; 6],
    cpl_in_use: [bool; 6],
    exp_strategy: [[u8; MAX_CH]; 6],
    channel_uses_aht: [bool; MAX_CH],
    first_cpl_coords: [bool; MAX_CH],
    first_cpl_leak: bool,
    first_spx_coords: [bool; MAX_CH],
    spx_atten_code: [Option<u8>; MAX_CH],

    // ---- block state
    block_switch: [bool; MAX_CH],
    dither_flag: [bool; MAX_CH],
    dynrng: [f32; 2],
    channel_in_cpl: [bool; MAX_CH],
    phase_flags_in_use: bool,
    phase_flags: [bool; 18],
    cpl_begin: usize,
    num_cpl_bands: usize,
    cpl_band_sizes: [u8; 18],
    cpl_band_struct: [u8; 18],
    cpl_coords: [[i32; 18]; MAX_CH],
    num_rematrix_bands: usize,
    rematrix_flags: [bool; 4],
    start_freq: [usize; MAX_CH],
    end_freq: [usize; MAX_CH],
    num_exp_groups: [usize; MAX_CH],
    exps: [[u8; 256]; MAX_CH],
    ba: BitAllocParams,
    snr_offset: [i32; MAX_CH],
    fast_gain: [i32; MAX_CH],
    cpl_fast_leak: i32,
    cpl_slow_leak: i32,
    dba: [Dba; MAX_CH],
    psd: [[i16; 256]; MAX_CH],
    band_psd: [[i16; BANDS]; MAX_CH],
    mask: [[i16; BANDS]; MAX_CH],
    bap: [[u8; 256]; MAX_CH],
    fixed: [[i32; 256]; MAX_CH],
    coeffs: [f32; 256],

    // ---- spectral extension
    spx_in_use: bool,
    channel_uses_spx: [bool; MAX_CH],
    spx_begf: usize,
    spx_src_start: usize,
    spx_dst_start: usize,
    spx_dst_end: usize,
    spx_begin_subbnd: usize,
    num_spx_bands: usize,
    spx_band_sizes: [u8; 17],
    spx_band_struct: [u8; 17],
    spx_noise_blend: [[f32; 17]; MAX_CH],
    spx_signal_blend: [[f32; 17]; MAX_CH],

    // ---- adaptive hybrid transform: [channel][block][bin]
    pre_mantissa: Vec<[[i32; 256]; 6]>,

    pub stats: Stats,
    /// Test aids, see [`Substream::emulate_ffmpeg_quirks`].
    upmix_quirk: bool,
    ffmpeg_quirks: bool,
    /// When set, a [`BlockTrace`] is appended for every block.
    pub trace: Option<Vec<BlockTrace>>,
    /// When set, collects the bit position (within the frame) of every dither flag read.
    pub dither_flag_bits: Option<Vec<usize>>,
    /// When set, collects `(bit position, length)` of the fields that only independent
    /// E-AC-3 substreams carry (converter exponent strategies and SNR offsets).
    pub independent_only_bits: Option<Vec<(usize, usize)>>,
    /// When set, collects the [`Mark`]s of the frame with their bit positions.
    pub marks: Option<Vec<(Mark, usize)>>,
    /// Count the mantissas per bit allocation pointer in [`Stats::bap`] (diagnostics;
    /// the decoder then reads the mantissas one at a time).
    pub count_baps: bool,
}

/// Inverse DCT matrix of the AHT (clause E.2.4.5) in 2^-23 units:
/// `c[m][j] = sqrt(2) R_j cos(j (2m + 1) π / 12)`.
fn aht_idct_matrix() -> &'static [[i64; 6]; 6] {
    static M: std::sync::OnceLock<[[i64; 6]; 6]> = std::sync::OnceLock::new();
    M.get_or_init(|| {
        let mut c = [[0i64; 6]; 6];
        for (m, row) in c.iter_mut().enumerate() {
            for (j, v) in row.iter_mut().enumerate() {
                let x = if j == 0 {
                    1.0
                } else {
                    std::f64::consts::SQRT_2 * ((j * (2 * m + 1)) as f64 * std::f64::consts::PI / 12.0).cos()
                };
                *v = (x * (1u64 << 23) as f64).round() as i64;
            }
        }
        c
    })
}

impl Substream {
    pub fn new() -> Box<Substream> {
        Box::new(Substream {
            delay: [[0.0; BLOCK]; 6],
            last: [[0.0; BLOCK]; 6],
            last_channels: 0,
            eac3: false,
            block_switch_syntax: true,
            dither_flag_syntax: true,
            bit_allocation_syntax: true,
            fast_gain_syntax: false,
            dba_syntax: true,
            skip_syntax: true,
            snr_offset_strategy: 2,
            cpl_strategy_exists: [false; 6],
            cpl_in_use: [false; 6],
            exp_strategy: [[0; MAX_CH]; 6],
            channel_uses_aht: [false; MAX_CH],
            first_cpl_coords: [false; MAX_CH],
            first_cpl_leak: false,
            first_spx_coords: [false; MAX_CH],
            spx_atten_code: [None; MAX_CH],
            block_switch: [false; MAX_CH],
            dither_flag: [false; MAX_CH],
            dynrng: [1.0; 2],
            channel_in_cpl: [false; MAX_CH],
            phase_flags_in_use: false,
            phase_flags: [false; 18],
            cpl_begin: 0,
            num_cpl_bands: 0,
            cpl_band_sizes: [0; 18],
            cpl_band_struct: [0; 18],
            cpl_coords: [[0; 18]; MAX_CH],
            num_rematrix_bands: 0,
            rematrix_flags: [false; 4],
            start_freq: [0; MAX_CH],
            end_freq: [0; MAX_CH],
            num_exp_groups: [0; MAX_CH],
            exps: [[0; 256]; MAX_CH],
            ba: BitAllocParams::default(),
            snr_offset: [0; MAX_CH],
            fast_gain: [0; MAX_CH],
            cpl_fast_leak: 0,
            cpl_slow_leak: 0,
            dba: [Dba::default(); MAX_CH],
            psd: [[0; 256]; MAX_CH],
            band_psd: [[0; BANDS]; MAX_CH],
            mask: [[0; BANDS]; MAX_CH],
            bap: [[0; 256]; MAX_CH],
            fixed: [[0; 256]; MAX_CH],
            coeffs: [0.0; 256],
            spx_in_use: false,
            channel_uses_spx: [false; MAX_CH],
            spx_begf: 0,
            spx_src_start: 0,
            spx_dst_start: 0,
            spx_dst_end: 0,
            spx_begin_subbnd: 0,
            num_spx_bands: 0,
            spx_band_sizes: [0; 17],
            spx_band_struct: [0; 17],
            spx_noise_blend: [[0.0; 17]; MAX_CH],
            spx_signal_blend: [[0.0; 17]; MAX_CH],
            pre_mantissa: Vec::new(),
            stats: Stats::default(),
            upmix_quirk: false,
            ffmpeg_quirks: false,
            trace: None,
            dither_flag_bits: None,
            independent_only_bits: None,
            marks: None,
            count_baps: false,
        })
    }

    /// Reproduce two defects of ffmpeg's decoder (as of 8.1) so that outputs can be
    /// compared sample for sample:
    ///
    /// * at the first block of a stream in which the channels use different transform
    ///   lengths it "un-downmixes" the overlap-add buffers although nothing was
    ///   downmixed, which moves or clears the tails of some channels for that one block;
    /// * its AHT vector table for hebap 4 lacks the first vector of Table E.3.4: index
    ///   `i` selects vector `i + 1` and index 31 an all-zero vector.
    pub fn emulate_ffmpeg_quirks(&mut self) {
        self.upmix_quirk = true;
        self.ffmpeg_quirks = true;
    }

    fn apply_upmix_quirk(&mut self, acmod: u8) {
        let d = &mut self.delay;
        match acmod {
            2 => d[1] = d[0],
            4 => d[2] = [0.0; BLOCK],
            6 => {
                d[3] = [0.0; BLOCK];
                d[2] = [0.0; BLOCK];
            }
            3 | 5 | 7 => {
                if acmod == 7 {
                    d[4] = [0.0; BLOCK];
                }
                if acmod >= 5 {
                    d[3] = [0.0; BLOCK];
                }
                d[2] = d[1];
                d[1] = [0.0; BLOCK];
            }
            _ => {}
        }
    }

    /// Forget the overlap-add and concealment history (seek).
    pub fn reset(&mut self) {
        self.delay = [[0.0; BLOCK]; 6];
        self.last = [[0.0; BLOCK]; 6];
    }

    /// Decode one syncframe into `out[channel][..256 * num_blocks]` (coded channel
    /// order: full bandwidth channels, then the LFE). `r` is positioned after `bsi`.
    /// On errors the remaining blocks repeat the last good block and the error is
    /// returned.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_frame(
        &mut self,
        r: &mut Bits,
        h: &Header,
        crc_ok: bool,
        out: &mut [Vec<f32>],
        imdct: &mut Imdct,
        noise: &mut Noise,
        dither: bool,
    ) -> Res {
        let t = tabs();
        if self.last_channels != h.channels {
            self.reset();
            self.last_channels = h.channels;
        }
        self.stats.frames += 1;
        let mut result = if crc_ok {
            self.frame_init(r, h)
        } else {
            self.stats.crc_errors += 1;
            Err("frame CRC mismatch")
        };
        for blk in 0..h.num_blocks {
            if result.is_ok() {
                result = self.decode_block(r, h, blk, out, imdct, noise, dither, t);
                if result.is_ok() && r.overrun() {
                    result = Err("audio block overruns the frame");
                }
            }
            if result.is_err() {
                self.stats.concealed_blocks += 1;
                if let Some(trace) = self.trace.as_mut() {
                    trace.push(BlockTrace {
                        short: [false; 6],
                        rearranged: false,
                        bound: vec![[f32::INFINITY; 256]; h.channels],
                    });
                }
                for (ch, o) in out.iter_mut().enumerate().take(h.channels) {
                    if blk == 0 {
                        o[..BLOCK].copy_from_slice(&self.last[ch]);
                    } else {
                        o.copy_within((blk - 1) * BLOCK..blk * BLOCK, blk * BLOCK);
                    }
                }
            }
        }
        let tail = (h.num_blocks - 1) * BLOCK;
        for (ch, o) in out.iter().enumerate().take(h.channels) {
            self.last[ch].copy_from_slice(&o[tail..tail + BLOCK]);
        }
        result
    }

    /// Per-frame set-up: defaults for AC-3, `audfrm` for E-AC-3.
    fn frame_init(&mut self, r: &mut Bits, h: &Header) -> Res {
        let fbw = h.fbw;
        let lfe_ch = fbw + 1;
        self.eac3 = h.eac3;
        self.channel_uses_aht = [false; MAX_CH];
        self.channel_uses_spx = [false; MAX_CH];
        self.spx_in_use = false;
        self.spx_atten_code = [None; MAX_CH];
        self.channel_in_cpl = [false; MAX_CH];
        self.block_switch = [false; MAX_CH];
        self.dither_flag = [true; MAX_CH];
        self.first_cpl_leak = false;
        self.first_cpl_coords = [false; MAX_CH];
        self.ba.sr_code = h.sr_code;
        if h.lfe {
            self.start_freq[lfe_ch] = 0;
            self.end_freq[lfe_ch] = 7;
            self.num_exp_groups[lfe_ch] = 2;
        }
        if !h.eac3 {
            self.block_switch_syntax = true;
            self.dither_flag_syntax = true;
            self.bit_allocation_syntax = true;
            self.fast_gain_syntax = false;
            self.dba_syntax = true;
            self.skip_syntax = true;
            self.snr_offset_strategy = 2;
            return Ok(());
        }

        // ---- audfrm (clause E.1.2.3)
        let nblk = h.num_blocks;
        let (expstre, ahte) = if nblk == 6 { (r.bit(), r.bit()) } else { (true, false) };
        self.snr_offset_strategy = r.read(2) as u8;
        if self.snr_offset_strategy == 3 {
            return Err("reserved SNR offset strategy");
        }
        let transproce = r.bit();
        self.mark(Mark::BlockSwitchEnable, r);
        self.block_switch_syntax = r.bit();
        self.mark(Mark::DitherEnable, r);
        self.dither_flag_syntax = r.bit();
        self.bit_allocation_syntax = r.bit();
        self.fast_gain_syntax = r.bit();
        self.mark(Mark::DbaEnable, r);
        self.dba_syntax = r.bit();
        self.skip_syntax = r.bit();
        let spxattene = r.bit();

        // coupling strategy per block
        let mut ncplblks = 0;
        if h.acmod > 1 {
            self.cpl_strategy_exists[0] = true;
            self.cpl_in_use[0] = r.bit();
            ncplblks += self.cpl_in_use[0] as usize;
            for blk in 1..nblk {
                self.cpl_strategy_exists[blk] = r.bit();
                self.cpl_in_use[blk] = if self.cpl_strategy_exists[blk] { r.bit() } else { self.cpl_in_use[blk - 1] };
                ncplblks += self.cpl_in_use[blk] as usize;
            }
        } else {
            self.cpl_strategy_exists = [false; 6];
            self.cpl_strategy_exists[0] = true;
            self.cpl_in_use = [false; 6];
        }

        // exponent strategies
        if expstre {
            for blk in 0..nblk {
                let first = !self.cpl_in_use[blk] as usize;
                for ch in first..=fbw {
                    self.exp_strategy[blk][ch] = r.read(2) as u8;
                }
            }
        } else {
            let first = !(h.acmod > 1 && ncplblks > 0) as usize;
            for ch in first..=fbw {
                let code = r.read(5) as usize;
                for blk in 0..6 {
                    self.exp_strategy[blk][ch] = FRAME_EXP_STRATEGY[code][blk];
                }
            }
        }
        if h.lfe {
            for blk in 0..nblk {
                self.exp_strategy[blk][lfe_ch] = r.read(1) as u8;
            }
        }
        // converter exponent strategies (for transcoding to AC-3 only)
        if h.strmtyp == STREAM_INDEPENDENT {
            let start = r.pos();
            if nblk == 6 || r.bit() {
                r.skip(5 * fbw);
            }
            if let Some(trace) = self.independent_only_bits.as_mut() {
                trace.push((start, r.pos() - start));
            }
        }

        // adaptive hybrid transform
        if ahte {
            // only channels whose exponents are sent once per frame may use the AHT
            let once = |s: &Substream, ch: usize| (1..6).all(|blk| s.exp_strategy[blk][ch] == EXP_REUSE);
            let cpl_once = ncplblks == 6 && once(self, CPL) && (1..6).all(|blk| !self.cpl_strategy_exists[blk]);
            self.channel_uses_aht[CPL] = cpl_once && r.bit();
            for ch in 1..=fbw {
                self.channel_uses_aht[ch] = once(self, ch) && r.bit();
            }
            if h.lfe {
                self.channel_uses_aht[lfe_ch] = once(self, lfe_ch) && r.bit();
            }
            if self.pre_mantissa.is_empty() {
                self.pre_mantissa = vec![[[0; 256]; 6]; MAX_CH];
            }
            self.stats.aht_channels += self.channel_uses_aht.iter().filter(|&&a| a).count() as u64;
        }

        // per-frame SNR offset
        if self.snr_offset_strategy == 0 {
            let csnr = (r.read(6) as i32 - 15) << 4;
            let snr = (csnr + r.read(4) as i32) << 2;
            self.snr_offset = [snr; MAX_CH];
        }

        // transient pre-noise processing (not applied, like most decoders)
        if transproce {
            for _ in 1..=fbw {
                if r.bit() {
                    r.skip(10 + 8);
                    self.stats.transient_proc += 1;
                }
            }
        }

        // spectral extension attenuation
        if spxattene {
            for ch in 1..=fbw {
                if r.bit() {
                    self.spx_atten_code[ch] = Some(r.read(5) as u8);
                }
            }
        }

        // block start information
        if nblk > 1 && r.bit() {
            let words = h.frame_size / 2;
            let bits = usize::BITS - (words - 1).leading_zeros(); // ceil(log2(words))
            r.skip((nblk - 1) * (4 + bits as usize));
        }

        // syntax state
        self.first_spx_coords = [true; MAX_CH];
        self.first_cpl_coords = [true; MAX_CH];
        self.first_cpl_leak = true;
        self.cpl_band_struct = DEFAULT_CPL_BAND_STRUCT;
        self.spx_band_struct = DEFAULT_SPX_BAND_STRUCT;
        if !self.bit_allocation_syntax {
            self.ba.slow_decay = SLOW_DECAY[2] >> h.sr_shift;
            self.ba.fast_decay = FAST_DECAY[1] >> h.sr_shift;
            self.ba.slow_gain = SLOW_GAIN[1];
            self.ba.db_per_bit = DB_PER_BIT[2];
            self.ba.floor = FLOOR[7];
        }
        if r.overrun() {
            return Err("audio frame header overruns the frame");
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_block(
        &mut self,
        r: &mut Bits,
        h: &Header,
        blk: usize,
        out: &mut [Vec<f32>],
        imdct: &mut Imdct,
        noise: &mut Noise,
        dither: bool,
        t: &Tabs,
    ) -> Res {
        #[cfg(target_arch = "x86_64")]
        if crate::simd::avx() {
            // SAFETY: the tier has these features.
            return unsafe { self.decode_block_avx2(r, h, blk, out, imdct, noise, dither, t) };
        }
        self.decode_block_with::<false>(r, h, blk, out, imdct, noise, dither, t)
    }

    /// The same code compiled for newer CPUs: shifts by a variable amount without flags,
    /// 256-bit vectors for the dither, the bit allocation and the conversion to `f32`. (No
    /// operation is fused, the samples are the same.)
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi1,bmi2")]
    #[allow(clippy::too_many_arguments)]
    fn decode_block_avx2(
        &mut self,
        r: &mut Bits,
        h: &Header,
        blk: usize,
        out: &mut [Vec<f32>],
        imdct: &mut Imdct,
        noise: &mut Noise,
        dither: bool,
        t: &Tabs,
    ) -> Res {
        self.decode_block_with::<true>(r, h, blk, out, imdct, noise, dither, t)
    }

    /// `WIDE`: inside a function compiled for AVX2 and BMI.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn decode_block_with<const WIDE: bool>(
        &mut self,
        r: &mut Bits,
        h: &Header,
        blk: usize,
        out: &mut [Vec<f32>],
        imdct: &mut Imdct,
        noise: &mut Noise,
        dither: bool,
        t: &Tabs,
    ) -> Res {
        let fbw = h.fbw;
        let lfe_ch = fbw + 1;
        let channels = h.channels;
        let acmod = h.acmod;
        let eac3 = self.eac3;
        // 0: nothing to redo, 1: bap, 2: mask and bap, 3: psd, mask and bap
        let mut stages = [if blk == 0 { 3u8 } else { 0 }; MAX_CH];
        self.stats.blocks += 1;

        // ---- block switch and dither flags
        self.mark(Mark::BlockStart, r);
        if self.block_switch_syntax {
            for ch in 1..=fbw {
                self.mark(Mark::BlockSwitchBit, r);
                self.block_switch[ch] = r.bit();
            }
        }
        if self.dither_flag_syntax {
            for ch in 1..=fbw {
                if let Some(trace) = self.dither_flag_bits.as_mut() {
                    trace.push(r.pos());
                }
                self.dither_flag[ch] = r.bit();
            }
        }

        // ---- dynamic range control
        for i in (0..1 + (acmod == 0) as usize).rev() {
            if r.bit() {
                let word = r.read(8) as usize;
                self.dynrng[i] = t.dynrng[word];
                self.stats.drc_blocks += (word != 0) as u64;
            } else if blk == 0 {
                self.dynrng[i] = 1.0;
            }
        }

        // ---- spectral extension strategy and coordinates
        if eac3 && (blk == 0 || r.bit()) {
            self.spx_in_use = r.bit();
            if self.spx_in_use {
                self.parse_spx_strategy(r, h)?;
            } else {
                for ch in 1..=fbw {
                    self.channel_uses_spx[ch] = false;
                    self.first_spx_coords[ch] = true;
                }
            }
        }
        if self.spx_in_use {
            self.parse_spx_coords(r, fbw);
        }

        // ---- coupling strategy
        let cplstre = if eac3 { self.cpl_strategy_exists[blk] } else { r.bit() };
        if cplstre {
            stages = [3; MAX_CH];
            if !eac3 {
                self.cpl_in_use[blk] = r.bit();
            }
            if self.cpl_in_use[blk] {
                if acmod < 2 {
                    return Err("coupling not allowed in mono or dual-mono");
                }
                if eac3 && r.bit() {
                    self.stats.ecpl_frames += 1;
                    return Err("enhanced coupling is not supported");
                }
                if eac3 && acmod == 2 {
                    self.channel_in_cpl[1] = true;
                    self.channel_in_cpl[2] = true;
                } else {
                    for ch in 1..=fbw {
                        self.channel_in_cpl[ch] = r.bit();
                    }
                }
                if acmod == 2 {
                    self.mark(Mark::PhaseInUse, r);
                    self.phase_flags_in_use = r.bit();
                }
                let begin = r.read(4) as usize;
                let end = if self.spx_in_use { (self.spx_dst_start - 37) / 12 } else { r.read(4) as usize + 3 };
                if begin >= end {
                    return Err("invalid coupling range");
                }
                self.cpl_begin = begin;
                self.start_freq[CPL] = begin * 12 + 37;
                self.end_freq[CPL] = end * 12 + 37;
                if !eac3 || r.bit() {
                    for sb in begin + 1..end {
                        self.cpl_band_struct[sb] = r.read(1) as u8;
                    }
                }
                let mut nb = 1;
                self.cpl_band_sizes[0] = 12;
                for sb in begin + 1..end {
                    if self.cpl_band_struct[sb] != 0 {
                        self.cpl_band_sizes[nb - 1] += 12;
                    } else {
                        self.cpl_band_sizes[nb] = 12;
                        nb += 1;
                    }
                }
                self.num_cpl_bands = nb;
            } else {
                for ch in 1..=fbw {
                    self.channel_in_cpl[ch] = false;
                    self.first_cpl_coords[ch] = true;
                }
                self.first_cpl_leak = eac3;
                self.phase_flags_in_use = false;
            }
        } else if !eac3 {
            if blk == 0 {
                return Err("new coupling strategy must be present in block 0");
            }
            self.cpl_in_use[blk] = self.cpl_in_use[blk - 1];
        }
        let cpl_in_use = self.cpl_in_use[blk];
        let first = !cpl_in_use as usize;

        // ---- coupling coordinates
        if cpl_in_use {
            self.stats.coupled_blocks += 1;
            let mut coords_exist = false;
            for ch in 1..=fbw {
                if self.channel_in_cpl[ch] {
                    if (eac3 && self.first_cpl_coords[ch]) || r.bit() {
                        self.first_cpl_coords[ch] = false;
                        coords_exist = true;
                        let master = 3 * r.read(2);
                        for bnd in 0..self.num_cpl_bands {
                            let exp = r.read(4);
                            let mant = r.read(4) as i32;
                            let mant = if exp == 15 { mant << 22 } else { (mant + 16) << 21 };
                            self.cpl_coords[ch][bnd] = mant >> (exp + master);
                        }
                    } else if blk == 0 {
                        return Err("new coupling coordinates must be present in block 0");
                    }
                } else {
                    self.first_cpl_coords[ch] = true;
                }
            }
            if acmod == 2 && coords_exist {
                if !self.phase_flags_in_use {
                    self.mark(Mark::PhaseSlot(self.num_cpl_bands as u8), r);
                }
                for bnd in 0..self.num_cpl_bands {
                    self.phase_flags[bnd] = self.phase_flags_in_use && r.bit();
                }
            }
            self.stats.phase_flag_blocks += self.phase_flags[..self.num_cpl_bands].iter().any(|&f| f) as u64;
        }

        // ---- rematrixing strategy (2/0 mode)
        if acmod == 2 {
            if (eac3 && blk == 0) || r.bit() {
                let nb = if cpl_in_use {
                    match self.cpl_begin {
                        0 => 2,
                        1 | 2 => 3,
                        _ => 4,
                    }
                } else if self.spx_in_use && self.spx_begf < 2 {
                    3
                } else {
                    4
                };
                for bnd in 0..nb {
                    self.rematrix_flags[bnd] = r.bit();
                }
                self.num_rematrix_bands = nb;
            } else if blk == 0 {
                self.num_rematrix_bands = 0;
            }
        }

        // ---- exponent strategies
        if !eac3 {
            for ch in first..=fbw {
                self.exp_strategy[blk][ch] = r.read(2) as u8;
            }
            if h.lfe {
                self.exp_strategy[blk][lfe_ch] = r.read(1) as u8;
            }
        }
        for ch in first..=channels {
            if self.exp_strategy[blk][ch] != EXP_REUSE {
                stages[ch] = 3;
            } else if blk == 0 {
                return Err("new exponents must be present in block 0");
            }
        }

        // ---- channel bandwidth
        for ch in 1..=fbw {
            self.start_freq[ch] = 0;
            let strategy = self.exp_strategy[blk][ch];
            if strategy != EXP_REUSE {
                let prev = self.end_freq[ch];
                self.end_freq[ch] = if self.channel_in_cpl[ch] {
                    self.start_freq[CPL]
                } else if self.channel_uses_spx[ch] {
                    self.spx_dst_start
                } else {
                    let bw = r.read(6) as usize;
                    if bw > 60 {
                        return Err("invalid channel bandwidth code");
                    }
                    bw * 3 + 73
                };
                let group = 3usize << (strategy - 1);
                self.num_exp_groups[ch] = (self.end_freq[ch] + group - 4) / group;
                if blk > 0 && self.end_freq[ch] != prev {
                    stages = [3; MAX_CH];
                }
            }
        }
        if cpl_in_use && self.exp_strategy[blk][CPL] != EXP_REUSE {
            let group = 3usize << (self.exp_strategy[blk][CPL] - 1);
            self.num_exp_groups[CPL] = (self.end_freq[CPL] - self.start_freq[CPL]) / group;
        }

        // ---- exponents
        for ch in first..=channels {
            let strategy = self.exp_strategy[blk][ch];
            if strategy == EXP_REUSE {
                continue;
            }
            match strategy {
                1 => self.stats.d15 += 1,
                2 => self.stats.d25 += 1,
                _ => self.stats.d45 += 1,
            }
            let absexp = (r.read(4) as u8) << (ch == CPL) as u8;
            let start = self.start_freq[ch] + (ch != CPL) as usize;
            if !decode_exponents(r, strategy, self.num_exp_groups[ch], absexp, &mut self.exps[ch][start..]) {
                return Err("exponent out of range");
            }
            if ch != CPL {
                self.exps[ch][0] = absexp;
                if ch != lfe_ch {
                    r.skip(2); // gainrng
                }
            }
        }

        // ---- bit allocation information
        if self.bit_allocation_syntax {
            if r.bit() {
                let ba = BitAllocParams {
                    slow_decay: SLOW_DECAY[r.read(2) as usize] >> h.sr_shift,
                    fast_decay: FAST_DECAY[r.read(2) as usize] >> h.sr_shift,
                    slow_gain: SLOW_GAIN[r.read(2) as usize],
                    db_per_bit: DB_PER_BIT[r.read(2) as usize],
                    floor: FLOOR[r.read(3) as usize],
                    sr_code: h.sr_code,
                };
                if ba != self.ba || blk == 0 {
                    self.ba = ba;
                    for s in &mut stages[first..=channels] {
                        *s = (*s).max(2);
                    }
                }
            } else if blk == 0 {
                return Err("new bit allocation info must be present in block 0");
            }
        }

        // ---- SNR offsets and fast gains
        if !eac3 || self.snr_offset_strategy != 0 {
            if (eac3 && blk == 0) || r.bit() {
                let csnr = (r.read(6) as i32 - 15) << 4;
                let mut snr = 0;
                for ch in first..=channels {
                    if ch == first || self.snr_offset_strategy == 2 {
                        snr = (csnr + r.read(4) as i32) << 2;
                    }
                    if self.snr_offset[ch] != snr {
                        stages[ch] = stages[ch].max(1);
                    }
                    self.snr_offset[ch] = snr;
                    if !eac3 {
                        let gain = FAST_GAIN[r.read(3) as usize];
                        if self.fast_gain[ch] != gain {
                            stages[ch] = stages[ch].max(2);
                        }
                        self.fast_gain[ch] = gain;
                    }
                }
            } else if blk == 0 {
                return Err("new SNR offsets must be present in block 0");
            }
        }
        if eac3 {
            if self.fast_gain_syntax && r.bit() {
                for ch in first..=channels {
                    let gain = FAST_GAIN[r.read(3) as usize];
                    if self.fast_gain[ch] != gain {
                        stages[ch] = stages[ch].max(2);
                    }
                    self.fast_gain[ch] = gain;
                }
            } else if blk == 0 {
                self.fast_gain = [FAST_GAIN[4]; MAX_CH];
            }
            // converter SNR offset
            if h.strmtyp == STREAM_INDEPENDENT {
                let start = r.pos();
                if r.bit() {
                    r.skip(10);
                }
                if let Some(trace) = self.independent_only_bits.as_mut() {
                    trace.push((start, r.pos() - start));
                }
            }
        }

        // ---- coupling leak
        if cpl_in_use {
            if self.first_cpl_leak || r.bit() {
                let fl = r.read(3) as i32;
                let sl = r.read(3) as i32;
                if fl != self.cpl_fast_leak || sl != self.cpl_slow_leak {
                    stages[CPL] = stages[CPL].max(2);
                }
                self.cpl_fast_leak = fl;
                self.cpl_slow_leak = sl;
                self.first_cpl_leak = false;
            } else if !eac3 && blk == 0 {
                return Err("new coupling leak info must be present in block 0");
            }
        }

        // ---- delta bit allocation
        if !self.dba_syntax {
            self.mark(Mark::DbaSlot(blk as u8, first == CPL, fbw as u8), r);
        }
        if self.dba_syntax && r.bit() {
            for ch in first..=fbw {
                let mode = r.read(2) as u8;
                if mode == 3 {
                    return Err("delta bit allocation strategy reserved");
                }
                self.dba[ch].mode = mode;
                stages[ch] = stages[ch].max(2);
            }
            for ch in first..=fbw {
                if self.dba[ch].mode == 1 {
                    let n = r.read(3) as usize + 1;
                    self.dba[ch].nsegs = n as u8;
                    for seg in 0..n {
                        self.dba[ch].offsets[seg] = r.read(5) as u8;
                        self.dba[ch].lengths[seg] = r.read(4) as u8;
                        self.dba[ch].values[seg] = r.read(3) as u8;
                    }
                    self.stats.dba_segments += n as u64;
                }
            }
        } else if blk == 0 {
            for d in &mut self.dba {
                d.mode = 2;
            }
        }

        // ---- bit allocation
        for ch in first..=channels {
            let (start, end) = (self.start_freq[ch], self.end_freq[ch]);
            if stages[ch] > 2 {
                calc_psd(&self.exps[ch], start, end, &mut self.psd[ch], &mut self.band_psd[ch]);
            }
            if stages[ch] > 1 {
                let (fl, sl) =
                    if ch == CPL { ((self.cpl_fast_leak << 8) + 768, (self.cpl_slow_leak << 8) + 768) } else { (0, 0) };
                let ok = calc_mask(
                    &self.ba,
                    &self.band_psd[ch],
                    start,
                    end,
                    self.fast_gain[ch],
                    ch == lfe_ch && h.lfe,
                    &self.dba[ch],
                    fl,
                    sl,
                    &mut self.mask[ch],
                );
                if !ok {
                    return Err("error in bit allocation");
                }
            }
            if stages[ch] > 0 {
                let aht = self.channel_uses_aht[ch];
                if !aht || blk == 0 {
                    let tab = if aht { &HEBAP_TAB } else { &BAP_TAB };
                    calc_bap(
                        &self.mask[ch],
                        &self.psd[ch],
                        start,
                        end,
                        self.snr_offset[ch],
                        self.ba.floor,
                        tab,
                        &mut self.bap[ch],
                    );
                }
            }
        }

        // ---- unused dummy data
        if self.skip_syntax && r.bit() {
            let n = r.read(9) as usize;
            self.stats.skip_bytes += n as u64;
            r.skip(8 * n);
        }
        if r.overrun() {
            return Err("audio block overruns the frame");
        }

        // ---- quantized mantissas
        let mut groups = Groups::default();
        let mut got_cpl = !cpl_in_use;
        for ch in 1..=channels {
            self.read_channel::<WIDE>(r, ch, blk, ch <= fbw && self.dither_flag[ch] && dither, &mut groups, noise, t);
            let mut end = self.end_freq[ch];
            if ch <= fbw && self.channel_in_cpl[ch] {
                if !got_cpl {
                    self.read_channel::<WIDE>(r, CPL, blk, dither, &mut groups, noise, t);
                    got_cpl = true;
                }
                end = self.end_freq[CPL];
            }
            self.fixed[ch][end..].fill(0);
        }

        // ---- coupling
        if cpl_in_use {
            let (cpl, chans) = self.fixed.split_at_mut(1);
            let cpl = &cpl[0];
            for ch in 1..=fbw {
                if !self.channel_in_cpl[ch] {
                    continue;
                }
                let dst = &mut chans[ch - 1];
                let keep_dither = self.dither_flag[ch];
                let mut bin = self.start_freq[CPL];
                for band in 0..self.num_cpl_bands {
                    let coord = self.cpl_coords[ch][band] as i64;
                    let negate = ch == 2 && self.phase_flags[band];
                    let band_end = bin + self.cpl_band_sizes[band] as usize;
                    for b in bin..band_end {
                        // channels without dither get no noise from the coupling channel either
                        if !keep_dither && self.bap[CPL][b] == 0 {
                            dst[b] = 0;
                            continue;
                        }
                        let v = ((cpl[b] as i64 * coord) >> 23) as i32;
                        dst[b] = if negate { -v } else { v };
                    }
                    bin = band_end;
                }
            }
        }

        // ---- rematrixing
        if acmod == 2 {
            let end = self.end_freq[1].min(self.end_freq[2]);
            let (l, r2) = self.fixed.split_at_mut(2);
            let (l, rr) = (&mut l[1], &mut r2[0]);
            for bnd in 0..self.num_rematrix_bands {
                if self.rematrix_flags[bnd] {
                    self.stats.rematrixed_bands += 1;
                    let stop = end.min(REMATRIX_BANDS[bnd + 1]);
                    for bin in REMATRIX_BANDS[bnd]..stop {
                        let (a, b) = (l[bin], rr[bin]);
                        l[bin] = a + b;
                        rr[bin] = a - b;
                    }
                }
            }
        }

        // ---- inverse transform
        let mut rearranged = false;
        if self.upmix_quirk && (2..=fbw).any(|ch| self.block_switch[ch] != self.block_switch[1]) {
            self.upmix_quirk = false;
            self.apply_upmix_quirk(acmod);
            rearranged = true;
        }
        self.stats.spx_blocks += self.spx_in_use as u64;
        let mut trace = self.trace.is_some().then(|| {
            (self.noise_bounds(h, cpl_in_use), BlockTrace { short: [false; 6], rearranged, bound: Vec::new() })
        });
        for ch in 1..=channels {
            let gain = if acmod == 0 && ch <= 2 { self.dynrng[2 - ch] } else { self.dynrng[0] };
            let gain = gain * (1.0 / (1u32 << 24) as f32);
            for (c, &f) in self.coeffs.iter_mut().zip(self.fixed[ch].iter()) {
                *c = f as f32 * gain;
            }
            let spx = ch <= fbw && self.channel_uses_spx[ch];
            let mut rms = [0.0; 17];
            if spx {
                rms = self.apply_spx(ch, noise, dither, t);
            }
            let short = ch <= fbw && self.block_switch[ch];
            if let Some((bounds, tr)) = trace.as_mut() {
                let mut b = bounds[ch];
                for v in &mut b {
                    *v *= gain;
                }
                if spx {
                    self.spx_noise_bound(ch, &mut b, &rms);
                }
                tr.short[ch - 1] = short;
                tr.bound.push(b);
            }
            let o = &mut out[ch - 1][blk * BLOCK..(blk + 1) * BLOCK];
            if short {
                self.stats.short_blocks += 1;
                imdct.short(&self.coeffs, o, &mut self.delay[ch - 1]);
            } else {
                imdct.long(&self.coeffs, o, &mut self.delay[ch - 1]);
            }
        }
        if let (Some((_, tr)), Some(list)) = (trace, self.trace.as_mut()) {
            list.push(tr);
        }
        Ok(())
    }

    /// Per channel and bin, how much decoder noise can be in `fixed` (2^-23 units): see
    /// [`BlockTrace::bound`]. Follows the bitstream's dither flags, not the `dither` option.
    fn noise_bounds(&self, h: &Header, cpl_in_use: bool) -> Box<[[f32; 256]; MAX_CH]> {
        let mut nb = Box::new([[0.0f32; 256]; MAX_CH]);
        let amplitude = |s: &Substream, ch: usize, bin: usize| -> f32 {
            if s.bap[ch][bin] != 0 {
                return 0.0;
            }
            let a = if s.channel_uses_aht[ch] { AHT_DITHER_AMPLITUDE } else { DITHER_AMPLITUDE };
            a / (1u32 << s.exps[ch][bin]) as f32 + 1.0
        };
        for ch in 1..=h.channels {
            let dithered = (ch <= h.fbw && self.dither_flag[ch]) || self.channel_uses_aht[ch];
            if dithered {
                for bin in self.start_freq[ch]..self.end_freq[ch] {
                    nb[ch][bin] = amplitude(self, ch, bin);
                }
            }
            if cpl_in_use && ch <= h.fbw && self.channel_in_cpl[ch] && self.dither_flag[ch] {
                let mut bin = self.start_freq[CPL];
                for band in 0..self.num_cpl_bands {
                    let coord = self.cpl_coords[ch][band] as f32 / (1u32 << 23) as f32;
                    for _ in 0..self.cpl_band_sizes[band] {
                        let a = amplitude(self, CPL, bin);
                        nb[ch][bin] = if a > 0.0 { a * coord + 1.0 } else { 0.0 };
                        bin += 1;
                    }
                }
            }
        }
        if h.acmod == 2 {
            let end = self.end_freq[1].min(self.end_freq[2]);
            for bnd in 0..self.num_rematrix_bands {
                if self.rematrix_flags[bnd] {
                    for bin in REMATRIX_BANDS[bnd]..end.min(REMATRIX_BANDS[bnd + 1]) {
                        let sum = nb[1][bin] + nb[2][bin];
                        nb[1][bin] = sum;
                        nb[2][bin] = sum;
                    }
                }
            }
        }
        nb
    }

    /// Carry a noise bound through the spectral extension: translated dither plus the
    /// blended noise. `rms` is the banded energy [`Substream::apply_spx`] measured.
    fn spx_noise_bound(&self, ch: usize, b: &mut [f32; 256], rms: &[f32; 17]) {
        spx_translate(b, self.spx_src_start, self.spx_dst_start, &self.spx_band_sizes[..self.num_spx_bands]);
        let mut bin = self.spx_dst_start;
        for bnd in 0..self.num_spx_bands {
            let size = self.spx_band_sizes[bnd] as usize;
            let band = &mut b[bin..bin + size];
            let rms_noise = (band.iter().map(|v| v * v).sum::<f32>() / size as f32).sqrt();
            let noise = self.spx_noise_blend[ch][bnd] * (rms[bnd] + rms_noise);
            for v in band {
                *v = *v * self.spx_signal_blend[ch][bnd] + noise;
            }
            bin += size;
        }
    }

    #[inline]
    fn mark(&mut self, mark: Mark, r: &Bits) {
        if let Some(marks) = self.marks.as_mut() {
            marks.push((mark, r.pos()));
        }
    }

    /// Mantissas of one channel for block `blk` into `fixed[ch]`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn read_channel<const WIDE: bool>(
        &mut self,
        r: &mut Bits,
        ch: usize,
        blk: usize,
        dither: bool,
        groups: &mut Groups,
        noise: &mut Noise,
        t: &Tabs,
    ) {
        #[cfg(target_arch = "x86_64")]
        if WIDE {
            // SAFETY: `WIDE` says that the CPU has these features.
            return unsafe { self.read_channel_avx2(r, ch, blk, dither, groups, noise, t) };
        }
        self.read_channel_any(r, ch, blk, dither, groups, noise, t);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi1,bmi2")]
    #[allow(clippy::too_many_arguments)]
    fn read_channel_avx2(
        &mut self,
        r: &mut Bits,
        ch: usize,
        blk: usize,
        dither: bool,
        groups: &mut Groups,
        noise: &mut Noise,
        t: &Tabs,
    ) {
        self.read_channel_with(r, ch, blk, dither, groups, noise, t);
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn read_channel_any(
        &mut self,
        r: &mut Bits,
        ch: usize,
        blk: usize,
        dither: bool,
        groups: &mut Groups,
        noise: &mut Noise,
        t: &Tabs,
    ) {
        self.read_channel_with(r, ch, blk, dither, groups, noise, t);
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn read_channel_with(
        &mut self,
        r: &mut Bits,
        ch: usize,
        blk: usize,
        dither: bool,
        groups: &mut Groups,
        noise: &mut Noise,
        t: &Tabs,
    ) {
        let (start, end) = (self.start_freq[ch], self.end_freq[ch]);
        if self.channel_uses_aht[ch] {
            if blk == 0 {
                self.read_aht(r, ch, noise, dither || ch == CPL);
            }
            let pre = &self.pre_mantissa[ch][blk];
            for bin in start..end {
                self.fixed[ch][bin] = pre[bin] >> self.exps[ch][bin];
            }
            return;
        }
        if self.count_baps || (self.marks.is_some() && blk == 5) {
            return self.read_channel_traced(r, ch, blk, dither, groups, noise, t);
        }
        let (bap, exps, fixed) = (&self.bap[ch], &self.exps[ch], &mut self.fixed[ch]);
        let end = end.min(256);
        let mut g = std::mem::take(groups);
        let mut bin = start;
        while bin < end {
            let b = bap[bin] as usize & 15;
            if b == 0 {
                // zero-bit mantissas come in runs (the top of the spectrum)
                let mut stop = bin + 1;
                while stop < end && bap[stop] == 0 {
                    stop += 1;
                }
                if dither {
                    noise.dither(&mut fixed[bin..stop], &exps[bin..stop]);
                } else {
                    fixed[bin..stop].fill(0);
                }
                bin = stop;
                continue;
            }
            let mantissa = match b {
                1 => {
                    if g.b1_left > 0 {
                        g.b1_left -= 1;
                        g.b1[g.b1_left as usize & 1]
                    } else {
                        let v = t.b1[r.read(5) as usize];
                        g.b1 = [v[2], v[1]];
                        g.b1_left = 2;
                        v[0]
                    }
                }
                2 => {
                    if g.b2_left > 0 {
                        g.b2_left -= 1;
                        g.b2[g.b2_left as usize & 1]
                    } else {
                        let v = t.b2[r.read(7) as usize];
                        g.b2 = [v[2], v[1]];
                        g.b2_left = 2;
                        v[0]
                    }
                }
                4 => {
                    if g.b4_left > 0 {
                        g.b4_left = 0;
                        g.b4
                    } else {
                        let v = t.b4[r.read(7) as usize];
                        g.b4 = v[1];
                        g.b4_left = 1;
                        v[0]
                    }
                }
                _ => {
                    // 3 and 5 are table look-ups, 6 and up two's complement numbers:
                    // both are computed and one is selected, without a branch
                    let bits = BAP_BITS[b] as u32;
                    let code = r.read_signed(bits);
                    let linear = code << (24 - bits);
                    let symmetric = t.b35[(b >> 2) & 1][code as usize & 15];
                    let pick = -((b < 6) as i32);
                    (symmetric & pick) | (linear & !pick)
                }
            };
            fixed[bin] = mantissa >> exps[bin];
            bin += 1;
        }
        *groups = g;
    }

    /// [`Substream::read_channel`] one mantissa at a time, with the bookkeeping of the
    /// test hooks.
    #[allow(clippy::too_many_arguments)]
    fn read_channel_traced(
        &mut self,
        r: &mut Bits,
        ch: usize,
        blk: usize,
        dither: bool,
        groups: &mut Groups,
        noise: &mut Noise,
        t: &Tabs,
    ) {
        let (start, end) = (self.start_freq[ch], self.end_freq[ch]);
        let (bap, exps, fixed) = (&self.bap[ch], &self.exps[ch], &mut self.fixed[ch]);
        let mut marks = self.marks.as_mut().filter(|_| blk == 5);
        let mut counts = [0u32; 16];
        for bin in start..end {
            let b = bap[bin] as usize;
            counts[b] += 1;
            if let Some(marks) = marks.as_mut() {
                let fresh = match b {
                    0 => false,
                    1 => groups.b1_left == 0,
                    2 => groups.b2_left == 0,
                    4 => groups.b4_left == 0,
                    _ => true,
                };
                if fresh {
                    let (bits, valid) = match b {
                        1 => (5, 27),
                        2 => (7, 125),
                        3 => (3, 7),
                        4 => (7, 121),
                        5 => (4, 15),
                        _ => (BAP_BITS[b], 0),
                    };
                    marks.push((Mark::Mantissa(bits, valid), r.pos()));
                }
            }
            let mantissa = match b {
                0 => {
                    if dither {
                        Noise::dither_value(noise.next())
                    } else {
                        0
                    }
                }
                1 => {
                    if groups.b1_left > 0 {
                        groups.b1_left -= 1;
                        groups.b1[groups.b1_left as usize]
                    } else {
                        let v = t.b1[r.read(5) as usize];
                        groups.b1 = [v[2], v[1]];
                        groups.b1_left = 2;
                        v[0]
                    }
                }
                2 => {
                    if groups.b2_left > 0 {
                        groups.b2_left -= 1;
                        groups.b2[groups.b2_left as usize]
                    } else {
                        let v = t.b2[r.read(7) as usize];
                        groups.b2 = [v[2], v[1]];
                        groups.b2_left = 2;
                        v[0]
                    }
                }
                3 => t.b3[r.read(3) as usize],
                4 => {
                    if groups.b4_left > 0 {
                        groups.b4_left = 0;
                        groups.b4
                    } else {
                        let v = t.b4[r.read(7) as usize];
                        groups.b4 = v[1];
                        groups.b4_left = 1;
                        v[0]
                    }
                }
                5 => t.b5[r.read(4) as usize],
                _ => {
                    let bits = BAP_BITS[b] as u32;
                    r.read_signed(bits) << (24 - bits)
                }
            };
            fixed[bin] = mantissa >> exps[bin];
        }
        for (total, n) in self.stats.bap.iter_mut().zip(counts) {
            *total += n as u64;
        }
        if dither {
            self.stats.dithered += counts[0] as u64;
        }
    }

    /// Mantissas of all six blocks of an AHT channel (clause E.2.4): gain adaptive and
    /// vector quantization, then the inverse DCT across the blocks.
    fn read_aht(&mut self, r: &mut Bits, ch: usize, noise: &mut Noise, dither: bool) {
        let (start, end) = (self.start_freq[ch], self.end_freq[ch]);
        let bap = &self.bap[ch];
        let gaq_mode = r.read(2) as usize;
        let end_bap: u8 = if gaq_mode < 2 { 12 } else { 17 };

        // gain words
        let mut gains = [0u8; 256];
        let mut n = 0;
        if gaq_mode == 1 || gaq_mode == 2 {
            for bin in start..end {
                if bap[bin] > 7 && bap[bin] < end_bap {
                    gains[n] = (r.read(1) as u8) << (gaq_mode - 1);
                    n += 1;
                }
            }
        } else if gaq_mode == 3 {
            let mut triplet = [0u8; 3];
            for bin in start..end {
                if bap[bin] > 7 && bap[bin] < 17 {
                    if n % 3 == 0 {
                        let code = (r.read(5) as u8).min(26);
                        triplet = [code / 9, (code % 9) / 3, code % 3];
                    }
                    gains[n] = triplet[n % 3];
                    n += 1;
                }
            }
        }

        let idct = aht_idct_matrix();
        let pre = &mut self.pre_mantissa[ch];
        let mut gain_index = 0;
        for bin in start..end {
            let hebap = bap[bin] as usize;
            let bits = HEBAP_BITS[hebap] as u32;
            let mut x = [0i32; 6];
            if hebap == 0 {
                if dither {
                    for v in &mut x {
                        *v = (noise.next() >> 9) as i32 - 0x40_0000;
                    }
                }
            } else if hebap < 8 {
                let index = r.read(bits) as usize;
                let vector = match hebap {
                    1 => &vq::VQ_HEBAP1[index],
                    2 => &vq::VQ_HEBAP2[index],
                    3 => &vq::VQ_HEBAP3[index],
                    4 if self.ffmpeg_quirks => {
                        if index == 31 {
                            &[0; 6]
                        } else {
                            &vq::VQ_HEBAP4[index + 1]
                        }
                    }
                    4 => &vq::VQ_HEBAP4[index],
                    5 => &vq::VQ_HEBAP5[index],
                    6 => &vq::VQ_HEBAP6[index],
                    _ => &vq::VQ_HEBAP7[index],
                };
                for (v, &q) in x.iter_mut().zip(vector) {
                    *v = (q as i32) << 8;
                }
                self.stats.aht_vq += 1;
            } else {
                let log_gain = if gaq_mode != 0 && hebap < end_bap as usize {
                    gain_index += 1;
                    gains[gain_index - 1] as u32
                } else {
                    0
                };
                self.stats.aht_gaq[gaq_mode] += 1;
                let small_bits = bits - log_gain;
                for v in &mut x {
                    let m = r.read_signed(small_bits);
                    *v = if log_gain != 0 && m == -(1 << (small_bits - 1)) {
                        // tag: a large mantissa follows
                        let large_bits = bits - (2 - log_gain);
                        let m = r.read_signed(large_bits) << (24 - large_bits);
                        let (a, b_neg) = GAQ_REMAP_2_4[hebap - 8][log_gain as usize - 1];
                        let b = if m >= 0 { 0x8000 >> log_gain } else { b_neg as i32 };
                        self.stats.aht_gaq_large += 1;
                        m + ((a as i64 * m as i64) >> 15) as i32 + (b << 8)
                    } else {
                        let m = m << (24 - bits);
                        if log_gain == 0 {
                            m + ((GAQ_REMAP_1[hebap - 8] as i64 * m as i64) >> 15) as i32
                        } else {
                            m
                        }
                    };
                }
            }
            for (m, row) in idct.iter().enumerate() {
                let mut acc = 1i64 << 22;
                for j in 0..6 {
                    acc += row[j] * x[j] as i64;
                }
                pre[m][bin] = (acc >> 23) as i32;
            }
        }
    }

    /// `spxstrtf` … `spxbndstrc` (clause E.1.2.4).
    fn parse_spx_strategy(&mut self, r: &mut Bits, h: &Header) -> Res {
        if h.acmod == 1 {
            self.channel_uses_spx[1] = true;
        } else {
            for ch in 1..=h.fbw {
                self.channel_uses_spx[ch] = r.bit();
            }
        }
        let strtf = r.read(2) as usize;
        let begf = r.read(3) as usize;
        let endf = r.read(3) as usize;
        let begin = if begf < 6 { begf + 2 } else { begf * 2 - 3 };
        let end = if endf < 3 { endf + 5 } else { endf * 2 + 3 };
        if begin >= end {
            return Err("invalid spectral extension range");
        }
        self.spx_begf = begf;
        self.spx_begin_subbnd = begin;
        self.spx_src_start = 25 + 12 * strtf;
        self.spx_dst_start = 25 + 12 * begin;
        self.spx_dst_end = 25 + 12 * end;
        if self.spx_src_start >= self.spx_dst_start {
            return Err("invalid spectral extension copy start");
        }
        if r.bit() {
            for bnd in begin + 1..end {
                self.spx_band_struct[bnd] = r.read(1) as u8;
            }
        }
        let mut nb = 1;
        self.spx_band_sizes[0] = 12;
        for bnd in begin + 1..end {
            if self.spx_band_struct[bnd] != 0 {
                self.spx_band_sizes[nb - 1] += 12;
            } else {
                self.spx_band_sizes[nb] = 12;
                nb += 1;
            }
        }
        self.num_spx_bands = nb;
        Ok(())
    }

    /// Spectral extension coordinates and blend factors (clauses E.2.6.3, E.2.6.4.2.1).
    fn parse_spx_coords(&mut self, r: &mut Bits, fbw: usize) {
        for ch in 1..=fbw {
            if !self.channel_uses_spx[ch] {
                self.first_spx_coords[ch] = true;
                continue;
            }
            if !(self.first_spx_coords[ch] || r.bit()) {
                continue;
            }
            self.first_spx_coords[ch] = false;
            let blend = r.read(5) as f32 / 32.0;
            let master = 3 * r.read(2);
            let mut bin = self.spx_dst_start;
            for bnd in 0..self.num_spx_bands {
                let size = self.spx_band_sizes[bnd] as usize;
                let nratio = ((bin as f32 + 0.5 * size as f32) / self.spx_dst_end as f32 - blend).clamp(0.0, 1.0);
                // the noise is uniform in ±1: sqrt(3) gives it unit variance
                let nblend = (3.0 * nratio).sqrt();
                let sblend = (1.0 - nratio).sqrt();
                bin += size;
                let exp = r.read(4);
                let mant = r.read(2);
                let mant = if exp == 15 { mant as f32 / 4.0 } else { (mant + 4) as f32 / 8.0 };
                let coord = mant * 32.0 / (1u64 << (exp + master)) as f32;
                self.spx_noise_blend[ch][bnd] = nblend * coord;
                self.spx_signal_blend[ch][bnd] = sblend * coord;
            }
        }
    }

    /// High frequency synthesis of `self.coeffs` for channel `ch` (clause E.2.6.4).
    /// Returns the banded RMS energy of the translated coefficients.
    fn apply_spx(&mut self, ch: usize, noise: &mut Noise, blend_noise: bool, t: &Tabs) -> [f32; 17] {
        let c = &mut self.coeffs;
        let src_end = self.spx_dst_start;
        let nb = self.num_spx_bands;
        let wrap = spx_translate(c, self.spx_src_start, src_end, &self.spx_band_sizes[..nb]);
        // banded RMS energy
        let mut rms = [0.0f32; 17];
        let mut bin = src_end;
        for bnd in 0..nb {
            let size = self.spx_band_sizes[bnd] as usize;
            let accum: f32 = c[bin..bin + size].iter().map(|v| v * v).sum();
            rms[bnd] = (accum / size as f32).sqrt();
            bin += size;
        }
        // notch filter at the baseband border and at the wrap points
        if let Some(code) = self.spx_atten_code[ch] {
            self.stats.spx_atten += 1;
            let atten = &t.spx_atten[code as usize];
            let mut bin = src_end - 2;
            for bnd in 0..nb {
                if bnd == 0 || wrap[bnd] {
                    c[bin] *= atten[0];
                    c[bin + 1] *= atten[1];
                    c[bin + 2] *= atten[2];
                    c[bin + 3] *= atten[1];
                    c[bin + 4] *= atten[0];
                }
                bin += self.spx_band_sizes[bnd] as usize;
            }
        }
        // noise blending and scaling by the coordinates
        let mut bin = src_end;
        for bnd in 0..nb {
            let size = self.spx_band_sizes[bnd] as usize;
            let sscale = self.spx_signal_blend[ch][bnd];
            if blend_noise {
                let nscale = self.spx_noise_blend[ch][bnd] * rms[bnd] * (1.0 / (1u32 << 31) as f32);
                for v in &mut c[bin..bin + size] {
                    *v = *v * sscale + (noise.next() as i32) as f32 * nscale;
                }
            } else {
                for v in &mut c[bin..bin + size] {
                    *v *= sscale;
                }
            }
            bin += size;
        }
        rms
    }
}

/// Transform coefficient translation (clause E.2.6.4.1): copy the bands starting at
/// `src_start` to `src_end` and up, wrapping the read position. Returns the wrap flags.
fn spx_translate(c: &mut [f32; 256], src_start: usize, src_end: usize, sizes: &[u8]) -> [bool; 17] {
    let mut wrap = [false; 17];
    let mut copy = src_start;
    let mut insert = src_end;
    for (bnd, &size) in sizes.iter().enumerate() {
        let size = size as usize;
        if copy + size > src_end {
            copy = src_start;
            wrap[bnd] = true;
        }
        for _ in 0..size {
            if copy == src_end {
                copy = src_start;
            }
            c[insert] = c[copy];
            insert += 1;
            copy += 1;
        }
    }
    wrap
}

/// Decode `ngrps` grouped differential exponents (clause 6.1.3) into `out`. Returns
/// `false` when an exponent leaves 0..=24.
fn decode_exponents(r: &mut Bits, strategy: u8, ngrps: usize, absexp: u8, out: &mut [u8]) -> bool {
    let size = 1usize << (strategy - 1);
    if ngrps * 3 * size > out.len() {
        return false;
    }
    let mut exp = absexp as i32;
    let mut ok = true;
    for dst in out.chunks_exact_mut(3 * size).take(ngrps) {
        let code = r.read(7) as i32;
        for (i, d) in [code / 25, (code % 25) / 5, code % 5].into_iter().enumerate() {
            exp += d - 2;
            ok &= (0..=24).contains(&exp);
            dst[i * size..(i + 1) * size].fill(exp.clamp(0, 24) as u8);
        }
    }
    ok
}
