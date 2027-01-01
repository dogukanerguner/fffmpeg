//! What the look-ahead and rate control tell the part that codes pictures, and what they want to hear
//! from it.
//!
//! Pictures are pushed in display order into a planner, which hands out [`Plan`]s in coding order. A
//! picture is named by its number in display order from the start of the stream (`display`); its POC
//! is that minus the number of the last IDR picture.
use crate::dsp::Px;
use crate::pic::Planes;
use std::sync::Arc;

/// A source picture: what is seen of it. Rows are `stride` samples apart.
#[derive(Clone, Copy)]
pub struct View<'a, P> {
    /// Luma, then chroma; no chroma for gray.
    pub planes: [&'a [P]; 3],
    pub stride: [usize; 3],
    pub width: usize,
    pub height: usize,
    /// Chroma is smaller by these powers of two: (1, 1) for 4:2:0.
    pub shift: (u32, u32),
    /// How many planes there are, 1 or 3.
    pub count: usize,
    pub depth: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Everything begins anew.
    Idr,
    /// An intra picture where decoding can start; pictures displayed before it may still refer to
    /// what came earlier (open GOP).
    Cra,
    /// An intra picture as any other (a change of scene shortly after a key picture).
    I,
    P,
    /// Predicted from pictures before and behind. Also one whose references all lie before it
    /// (the anchor of a low delay or "generalised P and B" group).
    B,
}

impl Kind {
    pub fn intra(self) -> bool {
        matches!(self, Kind::Idr | Kind::Cra | Kind::I)
    }
    /// A key picture, where decoding can start.
    pub fn key(self) -> bool {
        matches!(self, Kind::Idr | Kind::Cra)
    }
}

/// Explicit weights of a reference: prediction = `((sample * scale) >> shift) + offset`, by plane.
/// Offsets are on the scale of 8 bits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Weight {
    /// log2 of the denominators of luma and chroma: the same for all references of a picture.
    pub shift: [u8; 2],
    pub scale: [i16; 3],
    pub offset: [i16; 3],
}

/// A reference picture of a list.
#[derive(Clone, Debug)]
pub struct Ref {
    pub display: i64,
    pub weight: Option<Weight>,
    /// What the look-ahead found for blocks of 16x16: vectors in quarters of a sample. They are good
    /// places to start a search. Empty if it did not look.
    pub vectors: Arc<Vec<[i16; 2]>>,
}

/// How to code the next picture.
#[derive(Clone, Debug)]
pub struct Plan {
    pub display: i64,
    /// Number in coding order from the start of the stream.
    pub coding: u64,
    pub kind: Kind,
    /// Display number of the last IDR picture (its own for one): POC = `display - base`.
    pub base: i64,
    /// Place in the pyramid: 0 for anchors, 1 for the B picture between two of them, and so on.
    /// Pictures only refer to those of lower layers, or of the same one where `reference` says so:
    /// it can serve as the temporal layer.
    pub layer: u8,
    /// How many layers the pyramid around it has below 0.
    pub depth: u8,
    /// Later pictures refer to this one.
    pub reference: bool,
    /// List 0 and list 1, in the order of their indices. A P picture has only list 0.
    pub refs: [Vec<Ref>; 2],
    /// Pictures (by display number) that must stay although this one does not refer to them. With the
    /// references they are the reference picture set; all others can go.
    pub keep: Vec<i64>,
    /// Quantiser of the picture, with the offset of its layer and type in it, on the scale of 8 bits
    /// (at 10 bits it can go down to -12). To be rounded where a whole number is needed.
    pub qp: f32,
    /// The part of `qp` that comes from the layer: 0 for anchors.
    pub layer_qp: f32,
    /// What to add to it by blocks of 16x16 (rows of `width / 16` rounded up): adaptive quantisation
    /// and what later pictures take from here. Larger blocks use the mean. Empty: nothing.
    pub offsets: Arc<Vec<f32>>,
    /// Estimates for blocks of 16x16 on the scale of a SATD of luma at full size: intra, and the best of
    /// inter and intra prediction. Empty if there are none.
    pub intra_cost: Arc<Vec<u32>>,
    pub inter_cost: Arc<Vec<u32>>,
    /// The picture is a gradient without dither (0 to 1): its errors of the mean are seen as steps.
    pub gradient: f32,
    /// How much of it is grain or noise (0 to 1), which costs bits that are not seen.
    pub noise: f32,
    /// The sizes that CTU rows should come to, if the buffer of the decoder is at stake.
    pub rows: Option<Arc<Rows>>,
    /// How much noise is taken out of the picture before it is coded (see [`crate::steady`]); 0: none.
    pub steady: f32,
}

/// Limits of the size of a picture under way, see [`Plan::rows`]. The QP of a row can answer to the bits
/// of those that are at least `lag` rows above it, whatever is finished besides: so the stream does not
/// depend on the number of threads.
#[derive(Clone, Debug)]
pub struct Rows {
    pub lag: usize,
    /// Bits expected of each CTU row at [`Plan::qp`].
    pub expect: Vec<f64>,
    pub least: f64,
    pub most: f64,
}

/// What became of a picture, to be told in coding order.
#[derive(Clone, Copy, Debug, Default)]
pub struct Done {
    pub coding: u64,
    /// Size of the access unit, without what rate control asked to fill it up with.
    pub bits: u64,
    /// Sums of squared errors of what is seen, by plane.
    pub sse: [u64; 3],
    /// Mean of the quantisers that were used.
    pub qp: f32,
}

/// The two sides. A frame engine calls `push` for every picture, and then `next` as long as there is
/// something; before each `next` it has told (`done`) at least all pictures up to the one `needs` names.
pub trait Planner<P: Px>: Send {
    /// Sets of reference pictures that plans will often have (see [`crate::headers::relative`]).
    fn sets(&self) -> Vec<Vec<(i32, bool)>> {
        Vec::new()
    }

    fn push(&mut self, picture: View<P>, key: bool);
    /// [`Planner::push`] of a picture that is there for longer: `kept` has the samples of `picture`.
    fn push_kept(&mut self, _kept: &Arc<Planes<P>>, picture: View<P>, key: bool) {
        self.push(picture, key);
    }
    /// No more pictures will come.
    fn finish(&mut self);
    /// `next` must know the sizes of all pictures up to this one in coding order. The same for any number
    /// of threads.
    fn needs(&self) -> Option<u64>;
    fn next(&mut self) -> Option<Plan>;
    /// A picture is finished, in coding order. Gives the bytes it has to be filled up with, for a constant rate.
    fn done(&mut self, done: Done) -> usize;
    /// The most pictures that are kept at once, including the one being coded, and the most that go
    /// before one in coding order but follow it in display order: for the SPS, and for the decoding times.
    fn limits(&self) -> Limits;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Limits {
    pub pictures: usize,
    pub reorder: usize,
}
