//! How to encode.

/// What holds the size of the stream.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rate {
    Crf(f32),
    Qp(i32),
    /// Bits per second.
    Average(f64),
}

/// A buffer of a decoder that fills at `rate` bits per second.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Buffer {
    pub size: f64,
    pub rate: f64,
    /// How full it is at the beginning, 0 to 1.
    pub start: f64,
}

#[derive(Clone, Debug)]
pub struct Params {
    pub width: usize,
    pub height: usize,
    /// The side of tree blocks: a picture that must keep to a size is watched by their rows.
    pub ctb: usize,
    /// Pictures per second.
    pub fps: f64,
    pub depth: u32,
    /// 0 ultrafast to 9 placebo; 5 is medium.
    pub preset: usize,

    pub rate: Rate,
    pub buffer: Option<Buffer>,
    /// Limits of the quantiser. Above 51 only the price of bits rises: levels become rarer.
    pub qmin: f32,
    pub qmax: f32,
    /// 1: constant quantiser, 0: constant size.
    pub qcomp: f32,
    /// QP of intra pictures against that of anchors, and of the layers of the pyramid.
    pub intra_qp: f32,
    pub layer_qp: [f32; 4],
    /// Moves CRF so that it means what it does with x265.
    pub crf_offset: f32,
    /// The same for pictures full of noise.
    pub noise_offset: f32,

    /// Fills up what a constant rate leaves unused.
    pub filler: bool,
    /// Pictures that are coded at the same time at the most; rate control does not know their sizes yet.
    pub under_way: usize,

    /// Adaptive quantisation by what a block looks like.
    pub aq: bool,
    pub aq_strength: f32,
    /// Of that: how much finer flat blocks are, and how much coarser busy ones.
    pub aq_sides: [f32; 2],
    /// How much finer blocks of a gradient are at least, and more than that.
    pub calm_qp: Option<[f32; 2]>,
    /// How much finer smooth blocks of anchors and key pictures are at least.
    pub flat_qp: f32,
    /// What is predicted from is quantised finer.
    pub tree: bool,
    pub tree_strength: f32,
    /// What a picture of a layer itself is worth there.
    pub worth: [f32; 5],

    /// Pictures the look-ahead holds.
    pub lookahead: usize,
    /// Pictures that come after these before something is decided with them: so many can be looked at while
    /// others are coded. The same for any number of threads.
    pub behind: usize,
    /// It looks at every other block only.
    pub sparse: bool,
    pub keyint: usize,
    pub min_keyint: usize,
    /// 0: none.
    pub scenecut: f32,
    /// Pictures before a key picture may refer to it and to those of the group before.
    pub open_gop: bool,
    /// Pictures in a group at the most: B pictures in a row, and an anchor. 1 to 16.
    pub group: usize,
    /// Pictures inside a group refer to each other.
    pub pyramid: bool,
    /// Groups are shorter where that is better.
    pub adapt: bool,
    /// Weight of the cost of a B picture, and how much more a longer group may cost.
    pub mid_cost: f32,
    pub join_cost: f32,
    /// Anchors are B pictures with both references in the past.
    pub past_b: bool,
    /// References of anchors, and of B pictures by list.
    pub refs: usize,
    pub b_refs: [usize; 2],
    /// Pictures a decoder holds, the one it decodes included.
    pub pictures: usize,
    /// Explicit weights for fades.
    pub weights: bool,
    /// Noise is taken out of pictures that others are predicted from: strength for anchors and key pictures,
    /// and for the first layers of the pyramid.
    pub steady: [f32; 3],
}

impl Params {
    /// The defaults for pictures of this size.
    pub fn new(width: usize, height: usize) -> Params {
        Params {
            width,
            height,
            ctb: 64,
            fps: 25.0,
            depth: 8,
            preset: 5,
            rate: Rate::Crf(28.0),
            buffer: None,
            qmin: 0.0,
            qmax: 69.0,
            qcomp: 0.6,
            intra_qp: -2.9,
            layer_qp: [1.5, 2.5, 3.5, 4.5],
            crf_offset: 3.0,
            noise_offset: 3.6,
            filler: false,
            under_way: 0,
            aq: true,
            aq_strength: 1.0,
            aq_sides: [0.8, 0.5],
            calm_qp: Some([1.2, 0.0]),
            flat_qp: 2.0,
            tree: true,
            tree_strength: 1.0,
            worth: [1.0; 5],
            lookahead: 32,
            behind: 0,
            sparse: false,
            keyint: 250,
            min_keyint: 25,
            scenecut: 40.0,
            open_gop: true,
            group: 8,
            pyramid: true,
            adapt: true,
            mid_cost: 0.6,
            join_cost: 1.0,
            past_b: true,
            refs: 3,
            b_refs: [2, 2],
            pictures: 6,
            weights: true,
            steady: [1.0, 0.0, 0.0],
        }
    }

    /// The defaults of a preset, 0 to 9.
    pub fn preset(width: usize, height: usize, preset: usize) -> Params {
        let n = preset.min(9);
        Params {
            preset: n,
            lookahead: [8, 12, 20, 24, 28, 32, 40, 48, 60, 60][n],
            sparse: n < 2,
            adapt: n > 0,
            // (at the same CRF the presets of x265 are not equally good; the last three are not compared)
            crf_offset: [8.5, 5.8, 4.9, 5.2, 4.5, 4.6, 3.0, 3.0, 3.0, 3.0][n],
            noise_offset: [5.2, 4.6, 4.0, 3.9, 3.7, 3.5, 3.6, 3.6, 3.6, 3.6][n],
            refs: [1, 2, 2, 3, 3, 4, 4, 4, 4, 5][n],
            b_refs: [[1, 1], [1, 1], [2, 1], [2, 2], [2, 2], [3, 3], [3, 3], [3, 3], [3, 3], [4, 3]][n],
            flat_qp: if n < 3 { 1.0 } else { 2.0 },
            steady: [if n > 5 { 1.5 } else { 1.0 }, 0.0, 0.0],
            // (flat areas have bits enough at these; SSIM gains by more of it, all else loses)
            aq_strength: if n > 5 { 0.7 } else { 1.0 },
            ..Params::new(width, height)
        }
    }

    /// Rate control needs to know what comes.
    pub fn wants_ahead(&self) -> bool {
        matches!(self.rate, Rate::Average(_)) || self.buffer.is_some()
    }

    /// Pictures that are coded before another one and shown after it, at the most.
    pub fn reorder(&self) -> usize {
        (usize::BITS - (self.group.max(1) - 1).leading_zeros()) as usize
    }
}
