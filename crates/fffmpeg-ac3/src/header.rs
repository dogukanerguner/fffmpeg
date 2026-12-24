//! Syncframe header parsing: `syncinfo` + `bsi` of AC-3 (clause 4.3) and E-AC-3
//! (clause E.1.2).
use crate::bits::Bits;
use crate::tables::{BITRATES, FBW_CHANNELS, SAMPLE_RATES};

/// E-AC-3 stream types (Table E.1.1).
/// Mix level codes of the extended syntax: +3 dB down to -6 dB in 1.5 dB steps, then off.
const GAIN_LEVELS: [f32; 8] =
    [std::f32::consts::SQRT_2, 1.189_207_1, 1.0, 0.840_896_4, std::f32::consts::FRAC_1_SQRT_2, 0.594_603_56, 0.5, 0.0];

pub const STREAM_INDEPENDENT: u8 = 0;
pub const STREAM_DEPENDENT: u8 = 1;
pub const STREAM_AC3_CONVERT: u8 = 2;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Header {
    pub eac3: bool,
    pub bsid: u8,
    pub strmtyp: u8,
    pub substreamid: u8,
    /// Whole syncframe in bytes.
    pub frame_size: usize,
    /// Sample rate code selecting the bit allocation tables (0 = 48, 1 = 44.1, 2 = 32 kHz).
    pub sr_code: usize,
    /// 1 / 2 for half / quarter sample rates.
    pub sr_shift: u32,
    pub sample_rate: u32,
    pub num_blocks: usize,
    pub acmod: u8,
    pub lfe: bool,
    /// Full bandwidth channels.
    pub fbw: usize,
    /// Full bandwidth channels plus LFE.
    pub channels: usize,
    pub bit_rate: u32,
    /// Custom channel map of a dependent substream.
    pub chanmap: Option<u16>,
    pub dialnorm: u8,
    /// Centre / surround downmix levels as mix level codes (clause 4.4.2.4 / Annex D).
    pub center_mix: u8,
    pub surround_mix: u8,
    /// Linear mix levels for a downmix as ffmpeg derives them from the stream (its
    /// `AVDownmixInfo`): centre, surround, LFE (0 when not coded).
    pub downmix: [f32; 3],
    pub bsmod: u8,
    /// E-AC-3 with Dolby Atmos content (the decoder plays the channel bed).
    pub atmos: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeaderError {
    Sync,
    Bsid,
    SampleRate,
    FrameSize,
    StreamType,
    Truncated,
}

impl HeaderError {
    pub fn message(self) -> &'static str {
        match self {
            HeaderError::Sync => "frame sync error",
            HeaderError::Bsid => "invalid bitstream id",
            HeaderError::SampleRate => "invalid sample rate",
            HeaderError::FrameSize => "invalid frame size",
            HeaderError::StreamType => "invalid frame type",
            HeaderError::Truncated => "truncated header",
        }
    }
}

/// Parse `syncinfo` and `bsi`. The reader is left at the first bit after `bsi`
/// (`audfrm` for E-AC-3, the first audio block for AC-3).
pub fn parse_header(r: &mut Bits, data: &[u8]) -> Result<Header, HeaderError> {
    if data.len() < 8 {
        return Err(HeaderError::Truncated);
    }
    if data[0] != 0x0b || data[1] != 0x77 {
        return Err(HeaderError::Sync);
    }
    let bsid = data[5] >> 3;
    if bsid > 16 {
        return Err(HeaderError::Bsid);
    }
    let mut h = Header { bsid, ..Header::default() };
    r.skip(16);
    if bsid <= 10 {
        r.skip(16); // crc1
        let fscod = r.read(2) as usize;
        let frmsizecod = r.read(6) as usize;
        if fscod == 3 {
            return Err(HeaderError::SampleRate);
        }
        if frmsizecod > 37 {
            return Err(HeaderError::FrameSize);
        }
        r.skip(5); // bsid
        h.bsmod = r.read(3) as u8;
        h.acmod = r.read(3) as u8;
        h.center_mix = 1;
        h.surround_mix = 1;
        if h.acmod & 1 != 0 && h.acmod != 1 {
            h.center_mix = r.read(2) as u8;
        }
        if h.acmod & 4 != 0 {
            h.surround_mix = r.read(2) as u8;
        }
        let mut levels = ([4usize, 5, 6, 5][h.center_mix as usize & 3], [4usize, 6, 7, 6][h.surround_mix as usize & 3]);
        if h.acmod == 2 {
            r.skip(2); // dsurmod
        }
        h.lfe = r.bit();
        h.sr_shift = bsid.max(8) as u32 - 8;
        h.sr_code = fscod;
        h.sample_rate = SAMPLE_RATES[fscod] >> h.sr_shift;
        let kbps = BITRATES[frmsizecod >> 1] as usize;
        h.bit_rate = (kbps as u32 * 1000) >> h.sr_shift;
        let words = match fscod {
            0 => 2 * kbps,
            1 => kbps * 320 / 147 + (frmsizecod & 1),
            _ => 3 * kbps,
        };
        h.frame_size = words * 2;
        h.num_blocks = 6;
        h.fbw = FBW_CHANNELS[h.acmod as usize] as usize;
        h.channels = h.fbw + h.lfe as usize;
        // rest of bsi
        let dual = h.acmod == 0;
        for i in 0..1 + dual as usize {
            let dialnorm = r.read(5) as u8;
            if i == 0 {
                h.dialnorm = dialnorm;
            }
            if r.bit() {
                r.skip(8); // compr
            }
            if r.bit() {
                r.skip(8); // langcod
            }
            if r.bit() {
                r.skip(7); // mixlevel, roomtyp
            }
        }
        r.skip(2); // copyrightb, origbs
        if bsid == 6 {
            // alternate bit stream syntax (Annex D)
            if r.bit() {
                let dmixmod = r.read(2);
                let ltrt = (r.read(3) as usize, (r.read(3) as usize).clamp(3, 7));
                let loro = (r.read(3) as usize, (r.read(3) as usize).clamp(3, 7));
                levels = if dmixmod == 1 || dmixmod == 3 { ltrt } else { loro };
            }
            if r.bit() {
                r.skip(14);
            }
        } else {
            if r.bit() {
                r.skip(14); // timecod1
            }
            if r.bit() {
                r.skip(14); // timecod2
            }
        }
        h.downmix = [GAIN_LEVELS[levels.0], GAIN_LEVELS[levels.1], 0.0];
        if r.bit() {
            let n = r.read(6) as usize + 1;
            r.skip(8 * n);
        }
    } else {
        h.eac3 = true;
        h.strmtyp = r.read(2) as u8;
        if h.strmtyp == 3 {
            return Err(HeaderError::StreamType);
        }
        h.substreamid = r.read(3) as u8;
        h.frame_size = (r.read(11) as usize + 1) * 2;
        let fscod = r.read(2) as usize;
        let numblkscod;
        if fscod == 3 {
            let fscod2 = r.read(2) as usize;
            if fscod2 == 3 {
                return Err(HeaderError::SampleRate);
            }
            h.sr_code = fscod2;
            h.sr_shift = 1;
            numblkscod = 3;
        } else {
            h.sr_code = fscod;
            numblkscod = r.read(2) as usize;
        }
        h.sample_rate = SAMPLE_RATES[h.sr_code] >> h.sr_shift;
        h.num_blocks = [1, 2, 3, 6][numblkscod];
        h.acmod = r.read(3) as u8;
        h.lfe = r.bit();
        r.skip(5); // bsid
        h.fbw = FBW_CHANNELS[h.acmod as usize] as usize;
        h.channels = h.fbw + h.lfe as usize;
        h.bit_rate = (8 * h.frame_size as u64 * h.sample_rate as u64 / (h.num_blocks as u64 * 256)) as u32;
        h.center_mix = 1;
        h.surround_mix = 1;
        let dual = h.acmod == 0;
        for i in 0..1 + dual as usize {
            let dialnorm = r.read(5) as u8;
            if i == 0 {
                h.dialnorm = dialnorm;
            }
            if r.bit() {
                r.skip(8); // compr
            }
        }
        if h.strmtyp == STREAM_DEPENDENT && r.bit() {
            h.chanmap = Some(r.read(16) as u16);
        }
        // mixing metadata
        h.downmix = [GAIN_LEVELS[5], GAIN_LEVELS[6], 0.0];
        if r.bit() {
            let mut dmixmod = 0;
            if h.acmod > 2 {
                dmixmod = r.read(2);
            }
            let ltrt_preferred = dmixmod == 1 || dmixmod == 3;
            if h.acmod & 1 != 0 && h.acmod > 2 {
                let ltrt = r.read(3) as usize;
                let loro = r.read(3) as usize;
                h.center_mix = loro as u8 | 0x80;
                h.downmix[0] = GAIN_LEVELS[if ltrt_preferred { ltrt } else { loro }];
            }
            if h.acmod & 4 != 0 {
                let ltrt = (r.read(3) as usize).clamp(3, 7);
                let loro = r.read(3) as usize;
                h.surround_mix = loro as u8 | 0x80;
                h.downmix[1] = GAIN_LEVELS[if ltrt_preferred { ltrt } else { loro.clamp(3, 7) }];
            }
            if h.lfe && r.bit() {
                // +10 dB downwards in 1 dB steps
                h.downmix[2] = 10f32.powf((10.0 - r.read(5) as f32) / 20.0);
            }
            if h.strmtyp == STREAM_INDEPENDENT {
                for _ in 0..1 + dual as usize {
                    if r.bit() {
                        r.skip(6); // pgmscl
                    }
                }
                if r.bit() {
                    r.skip(6); // extpgmscl
                }
                match r.read(2) {
                    1 => r.skip(5),
                    2 => r.skip(12),
                    3 => {
                        let n = r.read(5) as usize;
                        r.skip(8 * (n + 2)); // mixdata
                    }
                    _ => {}
                }
                if h.acmod < 2 {
                    for _ in 0..1 + dual as usize {
                        if r.bit() {
                            r.skip(14); // panmean, paninfo
                        }
                    }
                }
                if r.bit() {
                    // frmmixcfginfoe
                    if numblkscod == 0 {
                        r.skip(5);
                    } else {
                        for _ in 0..h.num_blocks {
                            if r.bit() {
                                r.skip(5);
                            }
                        }
                    }
                }
            }
        }
        // informational metadata
        if r.bit() {
            h.bsmod = r.read(3) as u8;
            r.skip(2); // copyrightb, origbs
            if h.acmod == 2 {
                r.skip(4); // dsurmod, dheadphonmod
            }
            if h.acmod >= 6 {
                r.skip(2); // dsurexmod
            }
            for _ in 0..1 + dual as usize {
                if r.bit() {
                    r.skip(8); // mixlevel, roomtyp, adconvtyp
                }
            }
            if fscod != 3 {
                r.skip(1); // sourcefscod
            }
        }
        if h.strmtyp == STREAM_INDEPENDENT && numblkscod != 3 {
            r.skip(1); // convsync
        }
        if h.strmtyp == STREAM_AC3_CONVERT && (numblkscod == 3 || r.bit()) {
            r.skip(6); // frmsizecod
        }
        if r.bit() {
            let n = r.read(6) as usize + 1;
            let end = r.pos() + 8 * n;
            // Dolby Atmos (joint object coding) is announced in the additional bit
            // stream information: 7 reserved bits, a flag, the complexity index
            if n >= 2 {
                r.skip(7);
                h.atmos = r.bit();
            }
            r.skip(end - r.pos());
        }
    }
    if h.frame_size < 8 || r.pos() > h.frame_size.min(data.len()) * 8 {
        return Err(if h.frame_size < 8 { HeaderError::FrameSize } else { HeaderError::Truncated });
    }
    Ok(h)
}

/// [`parse_header`] for callers that only need the header.
pub fn parse_header_bytes(data: &[u8]) -> Result<Header, HeaderError> {
    parse_header(&mut Bits::new(data), data)
}

/// CRC-16 (polynomial x^16 + x^15 + x^2 + 1, MSB first, initial value 0) of `data`.
pub fn crc16(data: &[u8]) -> u16 {
    static TABLE: std::sync::OnceLock<[[u16; 256]; 4]> = std::sync::OnceLock::new();
    let t = TABLE.get_or_init(|| {
        let mut t = [[0u16; 256]; 4];
        for i in 0..256usize {
            let mut c = (i as u16) << 8;
            for _ in 0..8 {
                c = if c & 0x8000 != 0 { (c << 1) ^ 0x8005 } else { c << 1 };
            }
            t[0][i] = c;
        }
        for i in 0..256usize {
            for k in 1..4 {
                let p = t[k - 1][i];
                t[k][i] = (p << 8) ^ t[0][(p >> 8) as usize];
            }
        }
        t
    });
    let mut crc = 0u16;
    let mut chunks = data.chunks_exact(4);
    for c in &mut chunks {
        let a = (crc >> 8) as u8 ^ c[0];
        let b = (crc & 0xff) as u8 ^ c[1];
        crc = t[3][a as usize] ^ t[2][b as usize] ^ t[1][c[2] as usize] ^ t[0][c[3] as usize];
    }
    for &b in chunks.remainder() {
        crc = (crc << 8) ^ t[0][((crc >> 8) as u8 ^ b) as usize];
    }
    crc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc_slicing_matches_bitwise() {
        let data: Vec<u8> = (0..1000u32).map(|i| (i.wrapping_mul(2654435761) >> 13) as u8).collect();
        for len in [0, 1, 2, 3, 4, 5, 7, 8, 9, 63, 64, 1000] {
            let mut want = 0u16;
            for &b in &data[..len] {
                want ^= (b as u16) << 8;
                for _ in 0..8 {
                    want = if want & 0x8000 != 0 { (want << 1) ^ 0x8005 } else { want << 1 };
                }
            }
            assert_eq!(crc16(&data[..len]), want, "len {len}");
        }
    }
}
