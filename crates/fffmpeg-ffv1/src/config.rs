//! Stream parameters: the configuration record and the slice raster (RFC 9043, 4.1–4.3).
use crate::range::{Context, RangeDecoder, RangeEncoder, Transitions, DEFAULT_ONE, FRESH};
use fffmpeg_core::{Error, PixelFormat, Result};

/// The five quantisers that turn the differences around a sample into its context.
#[derive(Clone, Debug, PartialEq)]
pub struct QuantSet {
    /// For each input the smallest magnitude of each step from 1 on.
    pub steps: [Vec<u8>; 5],
    /// What a step counts for each input.
    pub scale: [i32; 5],
    /// `scale * step` by the low eight bits of the difference.
    pub table: Box<[[i16; 256]; 5]>,
    pub contexts: usize,
}

impl QuantSet {
    pub fn new(steps: [Vec<u8>; 5]) -> Option<QuantSet> {
        let mut table = Box::new([[0i16; 256]; 5]);
        let mut scale = [1; 5];
        let mut total = 1;
        for ((steps, table), scale) in steps.iter().zip(table.iter_mut()).zip(&mut scale) {
            *scale = total;
            total *= 2 * steps.len() as i32 + 1;
            if total > 65536 {
                return None;
            }
            for k in 0..128 {
                let v = (steps.iter().filter(|&&s| s as usize <= k).count() as i32 * *scale) as i16;
                table[k] = v;
                if k > 0 {
                    table[256 - k] = -v;
                }
            }
            table[128] = -table[127];
        }
        Some(QuantSet { steps, scale, table, contexts: (total as usize).div_ceil(2) })
    }

    /// Do the two outer inputs (`L - l` and `T - t`) matter?
    pub fn five(&self) -> bool {
        !self.steps[3].is_empty() || !self.steps[4].is_empty()
    }
}

/// The sets encoders use: for each kind of content (clean 8 bit material first, then
/// noisy or deeper) one with three and one with five inputs.
pub fn standard_sets(kind: usize) -> Vec<QuantSet> {
    let (fine, coarse): (&[u8], &[u8]) =
        if kind == 0 { (&[5, 13, 27, 56], &[11, 50]) } else { (&[1, 2, 5, 12, 35], &[1, 4]) };
    let (f, c) = (|| fine.to_vec(), || coarse.to_vec());
    [[f(), f(), f(), vec![], vec![]], [f(), f(), c(), c(), c()]].into_iter().filter_map(QuantSet::new).collect()
}

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub version: u32,
    pub micro_version: u32,
    /// 0: Golomb-Rice, 1: range coder, 2: range coder with its own transitions.
    pub coder: u32,
    pub one_state: [u8; 256],
    /// RGB, coded with the reversible colour transform.
    pub rgb: bool,
    pub bits: u32,
    pub chroma: bool,
    pub hshift: u32,
    pub vshift: u32,
    pub alpha: bool,
    pub h_slices: u32,
    pub v_slices: u32,
    pub sets: Vec<QuantSet>,
    /// Initial states of the contexts of each set, where sent.
    pub initial: Vec<Option<Vec<Context>>>,
    pub crc: bool,
    pub intra: bool,
}

impl Config {
    /// The parameters of a pixel format; the rest at its defaults.
    pub fn for_format(f: PixelFormat) -> Option<Config> {
        use PixelFormat::*;
        let d = f.desc();
        let rgb = matches!(f, Bgr0 | Bgra | Rgb48le | Rgba64le | Gbrp10le | Gbrp12le | Gbrap10le | Gbrap12le);
        let yuv = f.is_yuv() && !matches!(f, Nv12 | Nv21 | P010le | Yuyv422 | Uyvy422);
        if !(rgb || yuv || matches!(f, Gray8 | Gray10le | Gray12le | Gray16le | Ya8)) {
            return None;
        }
        let set_kind = if d.depth > 8 { 0 } else { 1 };
        Some(Config {
            version: 3,
            micro_version: 4,
            coder: 0,
            one_state: DEFAULT_ONE,
            rgb,
            bits: d.depth as u32,
            chroma: rgb || yuv,
            hshift: d.log2_cw as u32,
            vshift: d.log2_ch as u32,
            alpha: d.alpha,
            h_slices: 1,
            v_slices: 1,
            sets: standard_sets(set_kind),
            initial: vec![None, None],
            crc: true,
            intra: false,
        })
    }

    pub fn pixel_format(&self) -> Result<PixelFormat> {
        FORMATS
            .iter()
            .copied()
            .find(|&f| {
                Config::for_format(f).is_some_and(|c| {
                    (c.rgb, c.bits, c.chroma, c.alpha) == (self.rgb, self.bits, self.chroma, self.alpha)
                        && (!c.chroma || (c.hshift, c.vshift) == (self.hshift, self.vshift))
                })
            })
            .ok_or_else(|| {
                Error::unsupported(format!(
                    "ffv1: no pixel format for {} with {} bits{}{}, chroma shifts {} and {}",
                    match (self.rgb, self.chroma) {
                        (true, _) => "RGB",
                        (_, true) => "YCbCr",
                        _ => "gray",
                    },
                    self.bits,
                    if self.alpha { " and alpha" } else { "" },
                    if self.chroma { "" } else { " without chroma" },
                    self.hshift,
                    self.vshift
                ))
            })
    }

    /// Number of quantisation table indexes in a slice header, which is also the number
    /// of sets of contexts a slice has.
    pub fn context_sets(&self) -> usize {
        1 + (self.chroma || self.version <= 3) as usize + self.alpha as usize
    }

    /// The `Parameters` element.
    pub fn write(&self, r: &mut RangeEncoder, t: &Transitions) {
        let mut s = FRESH;
        r.put_unsigned(t, &mut s, self.version);
        if self.version >= 3 {
            r.put_unsigned(t, &mut s, self.micro_version);
        }
        r.put_unsigned(t, &mut s, self.coder);
        if self.coder > 1 {
            for (&a, &b) in self.one_state.iter().zip(&DEFAULT_ONE).skip(1) {
                r.put_symbol(t, &mut s, a as i32 - b as i32, true);
            }
        }
        r.put_unsigned(t, &mut s, self.rgb as u32);
        if self.version >= 1 {
            r.put_unsigned(t, &mut s, self.bits);
        }
        r.put(t, &mut s[0], self.chroma);
        r.put_unsigned(t, &mut s, self.hshift);
        r.put_unsigned(t, &mut s, self.vshift);
        r.put(t, &mut s[0], self.alpha);
        let sets = if self.version >= 3 {
            r.put_unsigned(t, &mut s, self.h_slices - 1);
            r.put_unsigned(t, &mut s, self.v_slices - 1);
            r.put_unsigned(t, &mut s, self.sets.len() as u32);
            &self.sets[..]
        } else {
            &self.sets[..1]
        };
        for set in sets {
            for steps in &set.steps {
                let mut s = FRESH;
                let mut from = 0;
                for to in steps.iter().map(|&x| x as u32).chain([128]) {
                    r.put_unsigned(t, &mut s, to - from - 1);
                    from = to;
                }
            }
        }
        if self.version >= 3 {
            for _ in sets {
                r.put(t, &mut s[0], false); // initial states
            }
            r.put_unsigned(t, &mut s, self.crc as u32);
            r.put_unsigned(t, &mut s, self.intra as u32);
        }
    }

    pub fn read(r: &mut RangeDecoder, t: &Transitions) -> Result<Config> {
        let bad = |what: &str| Error::invalid(format!("ffv1: {what}"));
        let mut s = FRESH;
        let version = r.get_unsigned(t, &mut s);
        if !matches!(version, 0 | 1 | 3) {
            return Err(Error::unsupported(format!("ffv1: version {version}")));
        }
        let mut c = Config {
            version,
            micro_version: 0,
            coder: 0,
            one_state: DEFAULT_ONE,
            rgb: false,
            bits: 8,
            chroma: false,
            hshift: 0,
            vshift: 0,
            alpha: false,
            h_slices: 1,
            v_slices: 1,
            sets: vec![],
            initial: vec![],
            crc: false,
            intra: false,
        };
        if version >= 3 {
            c.micro_version = r.get_unsigned(t, &mut s);
            if c.micro_version < 4 {
                return Err(Error::unsupported("ffv1: experimental variant of version 3"));
            }
        }
        c.coder = r.get_unsigned(t, &mut s);
        if c.coder > 2 {
            return Err(bad("unknown coder"));
        }
        if c.coder == 2 {
            for v in &mut c.one_state[1..] {
                *v = v.wrapping_add(r.get_symbol(t, &mut s, true) as u8);
            }
        }
        c.rgb = match r.get_unsigned(t, &mut s) {
            0 => false,
            1 => true,
            _ => return Err(bad("unknown colour space")),
        };
        if version >= 1 {
            c.bits = match r.get_unsigned(t, &mut s) {
                0 => 8,
                b @ 1..=16 => b,
                _ => return Err(bad("too many bits per sample")),
            };
        }
        c.chroma = r.get(t, &mut s[0]);
        c.hshift = r.get_unsigned(t, &mut s);
        c.vshift = r.get_unsigned(t, &mut s);
        c.alpha = r.get(t, &mut s[0]);
        if c.hshift > 4 || c.vshift > 4 || (c.rgb && (!c.chroma || c.hshift + c.vshift > 0)) {
            return Err(bad("invalid chroma format"));
        }
        if c.coder == 0 && c.bits > 8 {
            return Err(Error::unsupported("ffv1: Golomb-Rice coding of more than 8 bits"));
        }
        let mut sets = 1;
        if version >= 3 {
            c.h_slices = r.get_unsigned(t, &mut s).wrapping_add(1);
            c.v_slices = r.get_unsigned(t, &mut s).wrapping_add(1);
            if !(1..=MAX_SLICES).contains(&c.h_slices) || !(1..=MAX_SLICES / c.h_slices).contains(&c.v_slices) {
                return Err(bad("too many slices"));
            }
            sets = r.get_unsigned(t, &mut s);
            if !(1..=8).contains(&sets) {
                return Err(bad("invalid number of quantisation tables"));
            }
        }
        for _ in 0..sets {
            let mut steps: [Vec<u8>; 5] = Default::default();
            for steps in &mut steps {
                let mut s = FRESH;
                let mut at = 0;
                loop {
                    let n = r.get_unsigned(t, &mut s);
                    if n > 127 - at {
                        return Err(bad("invalid quantisation table"));
                    }
                    at += n + 1;
                    if at == 128 {
                        break;
                    }
                    steps.push(at as u8);
                }
            }
            c.sets.push(QuantSet::new(steps).ok_or_else(|| bad("too many contexts"))?);
        }
        c.initial = vec![None; c.sets.len()];
        if version >= 3 {
            let mut own = [FRESH; crate::range::CONTEXT_SIZE];
            for (set, initial) in c.sets.iter().zip(&mut c.initial) {
                if r.get(t, &mut s[0]) {
                    let mut last = FRESH;
                    let states = (0..set.contexts).map(|_| {
                        for (v, own) in last.iter_mut().zip(&mut own) {
                            *v = v.wrapping_add(r.get_symbol(t, own, true) as u8);
                        }
                        last
                    });
                    *initial = Some(states.collect());
                }
            }
            c.crc = match r.get_unsigned(t, &mut s) {
                0 => false,
                1 => true,
                _ => return Err(Error::unsupported("ffv1: unknown error detection")),
            };
            c.intra = r.get_unsigned(t, &mut s) != 0;
        }
        Ok(c)
    }

    /// The configuration record that goes into the container.
    pub fn to_extradata(&self) -> Vec<u8> {
        let t = Transitions::new(&DEFAULT_ONE);
        let mut r = RangeEncoder::new(Vec::new());
        self.write(&mut r, &t);
        // Unless the interval is so narrow that the byte behind it matters.
        let sentinel = (!r.is_wide()).then_some(&t);
        let mut x = r.finish(sentinel);
        x.extend(crc(&x).to_be_bytes());
        x
    }

    pub fn from_extradata(x: &[u8]) -> Result<Config> {
        if x.len() < 6 || crc(x) != 0 {
            return Err(Error::invalid("ffv1: damaged configuration record"));
        }
        let c = Config::read(&mut RangeDecoder::new(&x[..x.len() - 4]), &Transitions::new(&DEFAULT_ONE))?;
        if c.version < 3 {
            return Err(Error::invalid("ffv1: configuration record in a stream of an old version"));
        }
        Ok(c)
    }
}

/// The pixel formats that can be coded, in the order of ffmpeg's list.
pub const FORMATS: &[PixelFormat] = {
    use PixelFormat::*;
    &[
        Yuv420p,
        Yuva420p,
        Yuva422p,
        Yuv444p,
        Yuva444p,
        Yuv440p,
        Yuv422p,
        Yuv411p,
        Yuv410p,
        Bgr0,
        Bgra,
        Yuv420p16le,
        Yuv422p16le,
        Yuv444p16le,
        Yuv420p10le,
        Yuv422p10le,
        Yuv444p10le,
        Yuv420p12le,
        Yuv422p12le,
        Yuv444p12le,
        Yuva444p10le,
        Yuva422p10le,
        Yuva420p10le,
        Gray16le,
        Gray8,
        Gbrp10le,
        Gbrp12le,
        Gbrap10le,
        Gbrap12le,
        Ya8,
        Gray10le,
        Gray12le,
        Rgb48le,
        Rgba64le,
    ]
};

pub const MAX_SLICES: u32 = 1024;

/// Above this size (that of a CIF picture) a slice may cover at most a quarter.
const SMALL: usize = 352 * 288;

/// Do `n` slices along an edge of `size` pixels cover all samples of a plane subsampled
/// by `shift`? The rounding of the format leaves gaps where slices begin between chroma
/// samples and end at such a place too.
fn covers(n: u32, size: usize, shift: u32) -> bool {
    let at = |i: u32| (i as u64 * size as u64 / n as u64) as usize;
    let end = |i: u32| (at(i) >> shift) + (at(i + 1) - at(i)).div_ceil(1 << shift);
    (0..n).all(|i| end(i) >= if i + 1 < n { at(i + 1) >> shift } else { size.div_ceil(1 << shift) })
}

/// The raster for `want` slices, or for a number that suits the picture if 0. Rasters
/// that would lose samples are passed over.
pub fn slice_raster(c: &Config, width: usize, height: usize, want: u32) -> Option<(u32, u32)> {
    let (w, h) = (width.div_ceil(1 << c.hshift), height.div_ceil(1 << c.vshift));
    let least = if width * height > SMALL { 4 } else { 1 };
    let fits = |(x, y): &(u32, u32)| {
        x * y <= MAX_SLICES
            && *x as usize <= w
            && *y as usize <= h
            && covers(*x, width, c.hshift)
            && covers(*y, height, c.vshift)
    };
    let mut all = (1..=32u32).flat_map(|y| (y..=2 * y).map(move |x| (x, y))).filter(fits);
    if want > 0 {
        return all.find(|(x, y)| x * y == want && want >= least);
    }
    let want = (width * height / 102_400).clamp(4, MAX_SLICES as usize) as u32;
    all.clone().find(|(x, y)| x * y >= want).or_else(|| all.max_by_key(|(x, y)| x * y)).or(Some((1, 1)))
}

const CRC: [[u32; 256]; 8] = {
    let mut t = [[0u32; 256]; 8];
    let mut i = 0;
    while i < 256 {
        let mut v = (i as u32) << 24;
        let mut k = 0;
        while k < 8 {
            v = if v >> 31 != 0 { v << 1 ^ 0x04c1_1db7 } else { v << 1 };
            k += 1;
        }
        t[0][i] = v;
        i += 1;
    }
    let mut j = 1;
    while j < 8 {
        let mut i = 0;
        while i < 256 {
            let v = t[j - 1][i];
            t[j][i] = v << 8 ^ t[0][(v >> 24) as usize];
            i += 1;
        }
        j += 1;
    }
    t
};

/// The CRC of slices and configuration records: IEEE polynomial, most significant bit
/// first, no inversions. 0 over data that ends with its own CRC.
pub fn crc(data: &[u8]) -> u32 {
    let mut crc = 0u32;
    let (chunks, rest) = data.as_chunks::<8>();
    for c in chunks {
        let a = crc ^ u32::from_be_bytes([c[0], c[1], c[2], c[3]]);
        crc = CRC[7][(a >> 24) as usize]
            ^ CRC[6][(a >> 16 & 255) as usize]
            ^ CRC[5][(a >> 8 & 255) as usize]
            ^ CRC[4][(a & 255) as usize]
            ^ CRC[3][c[4] as usize]
            ^ CRC[2][c[5] as usize]
            ^ CRC[1][c[6] as usize]
            ^ CRC[0][c[7] as usize];
    }
    for &b in rest {
        crc = crc << 8 ^ CRC[0][(crc >> 24 ^ b as u32) as usize];
    }
    crc
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::range::CUSTOM_ONE;

    #[test]
    fn crc_of_known_data() {
        // CRC-32/MPEG-2 without its preset
        let mut slow = 0u32;
        let data: Vec<u8> = (0..100u8).map(|x| x.wrapping_mul(37)).collect();
        for &b in &data {
            slow ^= (b as u32) << 24;
            for _ in 0..8 {
                slow = if slow >> 31 != 0 { slow << 1 ^ 0x04c1_1db7 } else { slow << 1 };
            }
        }
        assert_eq!(crc(&data), slow);
    }

    #[test]
    fn records_round_trip() {
        for &f in FORMATS {
            for coder in 0..3 {
                let mut c = Config::for_format(f).unwrap();
                if coder == 0 && c.bits > 8 {
                    continue;
                }
                c.coder = coder;
                if coder == 2 {
                    c.one_state = CUSTOM_ONE;
                }
                (c.h_slices, c.v_slices, c.crc, c.intra) = (5, 4, coder == 1, coder == 2);
                let x = c.to_extradata();
                assert_eq!(Config::from_extradata(&x).unwrap(), c);
                assert_eq!(c.pixel_format().unwrap(), f);
                for i in 0..x.len() {
                    let mut y = x.clone();
                    y[i] ^= 4;
                    assert!(Config::from_extradata(&y).is_err());
                }
            }
        }
    }

    /// The records ffmpeg 8 wrote for yuv420p at 1920x1080 and yuv420p10le.
    #[test]
    fn rasters() {
        let c = Config::for_format(PixelFormat::Yuv420p).unwrap();
        for (w, h, want) in [
            (1920, 1080, (5, 4)),
            (1280, 720, (3, 3)),
            (3840, 2160, (12, 7)),
            (4096, 2160, (13, 7)),
            (2560, 1440, (8, 5)),
            (7680, 4320, (25, 13)),
            (1440, 1080, (5, 3)),
            (1024, 768, (4, 2)),
            (640, 480, (2, 2)),
            (352, 288, (2, 2)),
            (100, 6000, (3, 2)),
            (16, 16, (2, 2)),
            (3, 3, (1, 1)),
            (2, 2, (1, 1)),
            (1, 1, (1, 1)),
        ] {
            assert_eq!(slice_raster(&c, w, h, 0), Some(want), "{w}x{h}");
        }
        for (n, want) in [(4, (2, 2)), (6, (3, 2)), (24, (6, 4)), (84, (12, 7)), (1000, (40, 25)), (1023, (33, 31))] {
            assert_eq!(slice_raster(&c, 1920, 1080, n), Some(want));
        }
        for n in [1, 2, 3, 5, 7, 10, 78] {
            assert_eq!(slice_raster(&c, 1920, 1080, n), None);
        }
        // where ffmpeg takes 2x2 and loses a column of chroma samples
        let c = Config::for_format(PixelFormat::Yuv411p).unwrap();
        assert_eq!(slice_raster(&c, 510, 300, 0), Some((3, 2)));
        assert_eq!(slice_raster(&c, 1022, 1020, 0), Some((5, 3)));
        assert_eq!(slice_raster(&c, 510, 300, 4), None);
        assert_eq!(slice_raster(&c, 64, 64, 2), Some((2, 1)));
        assert_eq!(slice_raster(&c, 64, 64, 1), Some((1, 1)));
    }
}
