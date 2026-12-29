//! What the parsers and the codec of MPEG-1 and MPEG-2 video share.
use crate::rational::Rational;

/// Shapes of a sample in MPEG-1 (pel_aspect_ratio 1 to 14), as ffprobe names them.
pub static PEL_SHAPES: [(i64, i64); 14] = [
    (1, 1),
    (49, 33),
    (64, 45),
    (239, 182),
    (36, 29),
    (32, 27),
    (169, 151),
    (178, 163),
    (54, 53),
    (196, 201),
    (187, 200),
    (200, 219),
    (127, 147),
    (134, 161),
];

/// The shape of a sample from the code in a sequence header of MPEG-1.
pub fn pel_shape(code: u8) -> Rational {
    let shape = usize::from(code).checked_sub(1).and_then(|i| PEL_SHAPES.get(i));
    shape.map_or(Rational::new(1, 1), |s| Rational::new(s.0, s.1))
}
