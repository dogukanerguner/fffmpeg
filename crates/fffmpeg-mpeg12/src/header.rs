//! The headers in front of the slices (6.2.2, 6.2.3).
use crate::bits::Bits;
use crate::tables::{ALTERNATE, FRAME_RATES, INTRA_MATRIX, ZIGZAG};
use fffmpeg_core::{ColorInfo, ColorMatrix, Error, PixelFormat, Rational, Result};

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Sequence {
    pub mpeg2: bool,
    pub width: usize,
    pub height: usize,
    pub aspect: u8,
    pub rate: Rational,
    /// 1: 4:2:0, 2: 4:2:2, 3: 4:4:4.
    pub chroma: u8,
    pub progressive: bool,
    pub low_delay: bool,
    pub color: ColorInfo,
    pub display: Option<(u32, u32)>,
}

impl Sequence {
    pub fn parse(b: &mut Bits, m: &mut Matrices) -> Result<Sequence> {
        let width = b.get(12) as usize;
        let height = b.get(12) as usize;
        let aspect = b.get(4) as u8;
        let rate = b.get(4) as usize;
        b.skip(18 + 1 + 10 + 1);
        *m = Matrices::default();
        if b.flag() {
            m.read(b, &[0, 2]);
        }
        if b.flag() {
            m.read(b, &[1, 3]);
        }
        if width == 0 || height == 0 || b.overrun() {
            return Err(Error::invalid("mpegvideo: damaged sequence header"));
        }
        Ok(Sequence {
            mpeg2: false,
            width,
            height,
            aspect,
            rate: rate
                .checked_sub(1)
                .and_then(|i| FRAME_RATES.get(i))
                .map_or(Rational::ZERO, |r| Rational::new(r.0, r.1)),
            chroma: 1,
            progressive: true,
            low_delay: false,
            color: ColorInfo::UNSPECIFIED,
            display: None,
        })
    }

    /// sequence_extension, behind its identifier.
    pub fn extend(&mut self, b: &mut Bits) -> Result<()> {
        self.mpeg2 = true;
        b.skip(8);
        self.progressive = b.flag();
        self.chroma = b.get(2) as u8;
        self.width |= (b.get(2) as usize) << 12;
        self.height |= (b.get(2) as usize) << 12;
        b.skip(12 + 1 + 8);
        self.low_delay = b.flag();
        let (n, d) = (b.get(2), b.get(5));
        self.rate = Rational::new(self.rate.num * i64::from(n + 1), self.rate.den * i64::from(d + 1)).reduced();
        if self.chroma == 0 || b.overrun() {
            return Err(Error::invalid("mpeg2video: damaged sequence extension"));
        }
        Ok(())
    }

    /// sequence_display_extension, behind its identifier.
    pub fn display(&mut self, b: &mut Bits) {
        b.skip(3);
        if b.flag() {
            self.color.primaries = b.get(8) as u8;
            self.color.transfer = b.get(8) as u8;
            self.color.matrix = match b.get(8) {
                1 => ColorMatrix::Bt709,
                5 => ColorMatrix::Bt601,
                6 => ColorMatrix::Smpte170m,
                9 | 10 => ColorMatrix::Bt2020,
                _ => ColorMatrix::Unspecified,
            };
        }
        let w = b.get(14);
        b.skip(1);
        let h = b.get(14);
        if !b.overrun() && w > 0 && h > 0 {
            self.display = Some((w, h));
        }
    }

    pub fn format(&self) -> PixelFormat {
        match self.chroma {
            2 => PixelFormat::Yuv422p,
            3 => PixelFormat::Yuv444p,
            _ => PixelFormat::Yuv420p,
        }
    }

    /// Slices carry three more bits of their row.
    pub fn tall(&self) -> bool {
        self.mpeg2 && self.height > 2800
    }

    /// Macroblocks across and down (of a frame).
    pub fn blocks(&self) -> (usize, usize) {
        let down = if self.progressive { self.height.div_ceil(16) } else { self.height.div_ceil(32) * 2 };
        (self.width.div_ceil(16), down)
    }

    pub fn sar(&self) -> Rational {
        let square = Rational::new(1, 1);
        if !self.mpeg2 {
            let shape = usize::from(self.aspect).checked_sub(1).and_then(|i| crate::encoder::SHAPES.get(i));
            return shape.map_or(square, |s| Rational::new(s.0, s.1));
        }
        let (n, d) = match self.aspect {
            2 => (4, 3),
            3 => (16, 9),
            4 => (221, 100),
            _ => return square,
        };
        Rational::new(n * self.height as i64, d * self.width as i64).reduced()
    }
}

/// Weights by column and row: intra, other, and both for the chroma of 4:2:2 and 4:4:4.
#[derive(Clone, PartialEq)]
pub(crate) struct Matrices(pub [[u8; 64]; 4]);

impl Default for Matrices {
    fn default() -> Self {
        Matrices([INTRA_MATRIX, [16; 64], INTRA_MATRIX, [16; 64]])
    }
}

impl Matrices {
    fn read(&mut self, b: &mut Bits, which: &[usize]) {
        for at in ZIGZAG {
            let v = b.get(8) as u8;
            for &w in which {
                self.0[w][usize::from(at)] = v;
            }
        }
    }

    /// quant_matrix_extension, behind its identifier.
    pub fn extend(&mut self, b: &mut Bits) {
        for which in [&[0, 2][..], &[1, 3], &[2], &[3]] {
            if b.flag() {
                self.read(b, which);
            }
        }
    }
}

/// The matrices and the scan of a picture, in the order the coefficients come in.
pub(crate) struct Scan {
    /// Place of a coefficient in a block, which is stored by columns.
    pub place: [u8; 64],
    pub weight: [[u16; 64]; 4],
}

impl Scan {
    pub fn new(alternate: bool, m: &Matrices) -> Scan {
        let order = if alternate { &ALTERNATE } else { &ZIGZAG };
        Scan {
            place: std::array::from_fn(|n| (order[n] & 7) << 3 | order[n] >> 3),
            weight: std::array::from_fn(|w| std::array::from_fn(|n| u16::from(m.0[w][usize::from(order[n])]))),
        }
    }
}

pub(crate) const TOP: u8 = 1;
pub(crate) const BOTTOM: u8 = 2;
pub(crate) const FRAME: u8 = 3;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Picture {
    /// 1: I, 2: P, 3: B.
    pub kind: u8,
    pub full_pel: [bool; 2],
    pub f_code: [[u8; 2]; 2],
    pub dc_precision: u8,
    /// [`TOP`], [`BOTTOM`] or [`FRAME`].
    pub structure: u8,
    pub top_first: bool,
    /// Frame prediction and frame DCT only.
    pub plain: bool,
    pub concealment: bool,
    pub coarse: bool,
    pub intra_vlc: bool,
    pub alternate: bool,
    pub repeat: bool,
    pub progressive: bool,
}

impl Picture {
    pub fn parse(b: &mut Bits) -> Result<Picture> {
        b.skip(10);
        let kind = b.get(3) as u8;
        b.skip(16);
        let mut full_pel = [false; 2];
        let mut f_code = [[1u8; 2]; 2];
        for s in 0..usize::from(kind.saturating_sub(1).min(2)) {
            full_pel[s] = b.flag();
            f_code[s] = [b.get(3) as u8; 2];
        }
        if !(1..=3).contains(&kind) || b.overrun() || f_code.iter().any(|f| f[0] == 0) {
            return Err(Error::invalid(format!("mpegvideo: picture of type {kind}")));
        }
        Ok(Picture {
            kind,
            full_pel,
            f_code,
            dc_precision: 0,
            structure: FRAME,
            top_first: true,
            plain: true,
            concealment: false,
            coarse: false,
            intra_vlc: false,
            alternate: false,
            repeat: false,
            progressive: true,
        })
    }

    /// picture_coding_extension, behind its identifier.
    pub fn extend(&mut self, b: &mut Bits) -> Result<()> {
        self.full_pel = [false; 2];
        for s in 0..2 {
            for t in 0..2 {
                self.f_code[s][t] = b.get(4) as u8;
            }
        }
        self.dc_precision = b.get(2) as u8;
        self.structure = b.get(2) as u8;
        self.top_first = b.flag();
        self.plain = b.flag();
        self.concealment = b.flag();
        self.coarse = b.flag();
        self.intra_vlc = b.flag();
        self.alternate = b.flag();
        self.repeat = b.flag();
        b.skip(1);
        self.progressive = b.flag();
        if self.structure == 0 || b.overrun() {
            return Err(Error::invalid("mpeg2video: damaged picture coding extension"));
        }
        // 10 to 14 are reserved, 15 is for a direction that is not used
        for f in self.f_code.iter_mut().flatten() {
            if !(1..=9).contains(f) {
                *f = 1;
            }
        }
        Ok(())
    }
}
