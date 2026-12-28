//! Pictures: sample planes and the motion that later pictures refer to.
use crate::ps::Sps;

/// A sample of 8 bits, or of up to 16.
pub trait Pixel: Copy + Default + Send + Sync + 'static {
    fn new(v: i32) -> Self;
    fn get(self) -> i32;
}

impl Pixel for u8 {
    #[inline(always)]
    fn new(v: i32) -> u8 {
        v as u8
    }
    #[inline(always)]
    fn get(self) -> i32 {
        self as i32
    }
}

impl Pixel for u16 {
    #[inline(always)]
    fn new(v: i32) -> u16 {
        v as u16
    }
    #[inline(always)]
    fn get(self) -> i32 {
        self as i32
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Mv {
    pub x: i16,
    pub y: i16,
}

/// Motion of a 4x4 block; a list without a reference has index -1, an intra block two.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Motion {
    pub mv: [Mv; 2],
    pub ref_idx: [i8; 2],
}

impl Motion {
    pub const NONE: Motion = Motion { mv: [Mv { x: 0, y: 0 }; 2], ref_idx: [-1; 2] };
}

/// The reference pictures of a slice, as far as later pictures need them: POC, long-term.
#[derive(Clone, Debug, Default)]
pub struct SliceRefs(pub [Vec<(i32, bool)>; 2]);

pub enum Samples {
    Eight([Vec<u8>; 3]),
    High([Vec<u16>; 3]),
}

/// Planes without padding; the width of the picture is the distance of the rows.
pub struct Picture {
    pub samples: Samples,
    /// Width and height of the planes.
    pub size: [(usize, usize); 3],
    pub motion: Vec<Motion>,
    /// Width of `motion`.
    pub motion_w: usize,
    /// The slice of every coding tree block, and the references of those slices.
    pub slice_of: Vec<u16>,
    pub slices: Vec<SliceRefs>,
    pub log2_ctb: u32,
    pub ctb_w: usize,
}

impl Picture {
    pub fn new(s: &Sps) -> Picture {
        let chroma = (s.width / 2, s.height / 2);
        let size = [(s.width, s.height), chroma, chroma];
        let samples = if s.bit_depth_luma == 8 && s.bit_depth_chroma == 8 {
            Samples::Eight(size.map(|(w, h)| vec![0; w * h]))
        } else {
            Samples::High(size.map(|(w, h)| vec![0; w * h]))
        };
        let motion_w = s.width.div_ceil(4);
        Picture {
            samples,
            size,
            motion: vec![Motion::NONE; motion_w * s.height.div_ceil(4)],
            motion_w,
            slice_of: vec![0; s.ctb_w * s.ctb_h],
            slices: Vec::new(),
            log2_ctb: s.log2_ctb,
            ctb_w: s.ctb_w,
        }
    }

    /// Mid grey without motion: what stands in for a picture that is missing.
    pub fn fill_grey(&mut self, luma: u32, chroma: u32) {
        match &mut self.samples {
            Samples::Eight(p) => p.iter_mut().for_each(|p| p.fill(128)),
            Samples::High(p) => {
                for (c, p) in p.iter_mut().enumerate() {
                    p.fill(1 << (if c == 0 { luma } else { chroma } - 1));
                }
            }
        }
        self.motion.fill(Motion::NONE);
        self.slices = vec![SliceRefs::default()];
        self.slice_of.fill(0);
    }
}

impl Picture {
    /// The hash of a "decoded picture hash" SEI message (D.3.19) of the picture.
    pub fn hash(&self, method: u8, s: &Sps, md5: fn(&[u8]) -> [u8; 16]) -> Option<Vec<u8>> {
        let mut out = Vec::new();
        for c in 0..3 {
            let wide = if c == 0 { s.bit_depth_luma } else { s.bit_depth_chroma } > 8;
            let v: Vec<u16> = match &self.samples {
                Samples::Eight(p) => p[c].iter().map(|v| *v as u16).collect(),
                Samples::High(p) => p[c].clone(),
            };
            match method {
                0 if wide => out.extend(md5(&v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())),
                0 => out.extend(md5(&v.iter().map(|v| *v as u8).collect::<Vec<u8>>())),
                1 => {
                    let mut crc = 0xffffu32;
                    let mut feed = |byte: u32| {
                        for i in (0..8).rev() {
                            let top = crc >> 15 & 1;
                            crc = (crc << 1 | byte >> i & 1) & 0xffff ^ top * 0x1021;
                        }
                    };
                    for v in &v {
                        feed(*v as u32 & 255);
                        if wide {
                            feed(*v as u32 >> 8);
                        }
                    }
                    feed(0);
                    feed(0);
                    out.extend((crc as u16).to_be_bytes());
                }
                2 => {
                    let mut sum = 0u32;
                    for (i, v) in v.iter().enumerate() {
                        let (x, y) = (i % self.size[c].0, i / self.size[c].0);
                        let mask = ((x ^ y ^ (x >> 8) ^ (y >> 8)) & 255) as u32;
                        sum = sum.wrapping_add(*v as u32 & 255 ^ mask);
                        if wide {
                            sum = sum.wrapping_add(*v as u32 >> 8 ^ mask);
                        }
                    }
                    out.extend(sum.to_be_bytes());
                }
                _ => return None,
            }
        }
        Some(out)
    }
}
