//! Channel mixing with the arithmetic of libswresample's rematrix stage, the companion
//! of [`crate::swr`]: what `ffmpeg -ac`, `aresample=ochl=…` and `aformat=channel_layouts=…`
//! compute, in the sample format swresample would work in.
//!
//! # What is reproduced
//!
//! * **Normalisation.** When the result is headed for an integer format the matrix is
//!   divided by its largest row sum if that exceeds one, in double precision, before
//!   it is rounded to the working format.
//! * **Coefficients.** `f32` and `f64` are plain casts. 16-bit integers are Q15, rounded
//!   with the error of each coefficient carried into the next one of the row; the
//!   general loop (three or more inputs per output) rounds each on its own.
//! * **Kernels.** An output fed by one input is that input (gain exactly one) or a
//!   scaled copy; by two inputs their weighted sum; by more a running sum in input
//!   order. 5.1 and 7.1 to stereo with a symmetric matrix share the centre + LFE term
//!   between the two outputs.
//! * **Rounding.** Integers: `(sum + 2^14) >> 15`, clipped only when the row sums allow
//!   an overflow. Floating point depends on how the C code was compiled for the CPU,
//!   see [`MixOrder`].
use fffmpeg_core::AudioData;

/// How the floating-point sums of the mixer round, and which integer kernel runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixOrder {
    /// swresample's C code as clang compiles it for AArch64 (Apple silicon): `a*b + c`
    /// contracted into fused multiply-adds.
    Contracted,
    /// The C code without contraction, as GCC compiles it (AArch64 Linux): separate
    /// multiplications and additions.
    Plain,
    /// x86-64: separate multiplications and additions too (its SSE / AVX kernels and
    /// the C code agree), and for 16-bit integers the SSE2 kernel on the samples up to
    /// the last multiple of 16 of each block.
    X86,
}

/// For a matrix that only copies channels (every output is one input with a gain of
/// exactly one, or silent): the input of each output. swresample (from ffmpeg 9.1)
/// does not count such a matrix as mixing when it chooses its working format, and
/// `pan` turns it into a channel map.
pub fn copy_only(matrix: &[Vec<f64>]) -> Option<Vec<Option<usize>>> {
    let mut map = Vec::with_capacity(matrix.len());
    for row in matrix {
        if row.iter().any(|g| *g != 0.0 && *g != 1.0) || row.iter().filter(|g| **g != 0.0).count() > 1 {
            return None;
        }
        map.push(row.iter().position(|g| *g != 0.0));
    }
    Some(map)
}

impl MixOrder {
    /// The order ffmpeg's swresample uses on this CPU.
    pub fn host() -> MixOrder {
        if cfg!(target_arch = "x86_64") {
            MixOrder::X86
        } else if cfg!(all(target_arch = "aarch64", target_vendor = "apple")) {
            MixOrder::Contracted
        } else {
            MixOrder::Plain
        }
    }
}

/// The sample format the mixer works in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixFormat {
    S16,
    F32,
    F64,
}

/// Scale `matrix[out][in]` like swresample does for integer formats: by the largest
/// sum of absolute values of a row, when that is above one.
pub fn normalize(matrix: &mut [Vec<f64>]) {
    let mut maxcoef = 0.0f64;
    for row in matrix.iter() {
        let mut sum = 0.0f64;
        for g in row {
            sum += g.abs();
        }
        maxcoef = maxcoef.max(sum);
    }
    if maxcoef > 1.0 {
        for g in matrix.iter_mut().flatten() {
            *g /= maxcoef;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Special {
    None,
    /// 5.1 (back or side) to stereo.
    SixToTwo,
    /// 7.1 to stereo.
    EightToTwo,
}

/// What feeds one output channel.
#[derive(Clone, Debug, PartialEq)]
enum Row {
    Silence,
    Copy(usize),
    One(usize),
    Two(usize, usize),
    Many(Vec<usize>),
}

/// A mixing matrix prepared for one working format.
#[derive(Clone, Debug)]
pub struct SwrMixer {
    nb_in: usize,
    nb_out: usize,
    fmt: MixFormat,
    order: MixOrder,
    special: Special,
    rows: Vec<Row>,
    /// `[out * nb_in + in]`.
    flt: Vec<f32>,
    dbl: Vec<f64>,
    /// Q15 with the rounding error carried along the row.
    native: Vec<i32>,
    /// Q15, each rounded on its own (the general loop).
    plain: Vec<i32>,
    /// The SSE2 kernel's coefficient and shift of every entry.
    simd: Vec<(i16, u32)>,
    clip: bool,
}

/// `lrintf` of a double: to single precision first, then to the nearest integer.
fn lrintf(v: f64) -> i32 {
    (v as f32).round_ties_even() as i32
}

impl SwrMixer {
    /// A mixer for `matrix[out][in]` (already normalised where swresample would) from
    /// the layout `in_names` to `out_names` (channel names; they only select the
    /// shared-centre kernels for 5.1 / 7.1 to stereo).
    pub fn new(matrix: &[Vec<f64>], in_names: &[String], out_names: &[String], fmt: MixFormat) -> SwrMixer {
        Self::with_order(matrix, in_names, out_names, fmt, MixOrder::host())
    }

    /// [`SwrMixer::new`] with an explicit arithmetic.
    pub fn with_order(
        matrix: &[Vec<f64>],
        in_names: &[String],
        out_names: &[String],
        fmt: MixFormat,
        order: MixOrder,
    ) -> SwrMixer {
        let nb_out = matrix.len();
        let nb_in = in_names.len().max(matrix.iter().map(|r| r.len()).max().unwrap_or(0));
        let m = |o: usize, i: usize| matrix[o].get(i).copied().unwrap_or(0.0);
        let mut dbl = vec![0.0f64; nb_out * nb_in];
        for o in 0..nb_out {
            for i in 0..nb_in {
                dbl[o * nb_in + i] = m(o, i);
            }
        }
        let flt: Vec<f32> = dbl.iter().map(|v| *v as f32).collect();
        let plain: Vec<i32> = dbl.iter().map(|v| lrintf(v * 32768.0)).collect();
        let mut native = vec![0i32; nb_out * nb_in];
        let mut maxsum = 0i64;
        for o in 0..nb_out {
            let (mut rem, mut sum) = (0.0f64, 0i64);
            for i in 0..nb_in {
                let target = m(o, i) * 32768.0 + rem;
                let n = lrintf(target);
                native[o * nb_in + i] = n;
                rem += target - n as f64;
                sum += (n as i64).abs();
            }
            maxsum = maxsum.max(sum);
        }
        let mut simd = vec![(0i16, 15u32); nb_out * nb_in];
        for o in 0..nb_out {
            let big = (0..nb_in).map(|i| native[o * nb_in + i].unsigned_abs()).max().unwrap_or(0);
            let sh = (big.max(1).ilog2() as i32 - 14).max(0) as u32;
            for i in 0..nb_in {
                let c = (native[o * nb_in + i] + ((1 << sh) >> 1)) >> sh;
                simd[o * nb_in + i] = (c as i16, 15 - sh);
            }
        }
        let rows = (0..nb_out)
            .map(|o| {
                let nz: Vec<usize> = (0..nb_in).filter(|&i| m(o, i) != 0.0).collect();
                match nz.len() {
                    0 => Row::Silence,
                    1 if m(o, nz[0]) == 1.0 => Row::Copy(nz[0]),
                    1 => Row::One(nz[0]),
                    2 => Row::Two(nz[0], nz[1]),
                    _ => Row::Many(nz),
                }
            })
            .collect();
        let is = |l: &[String], want: &[&str]| l.len() == want.len() && l.iter().zip(want).all(|(a, b)| a == b);
        let mut special = Special::None;
        if is(out_names, &["FL", "FR"]) && nb_out == 2 && nb_in >= 6 {
            let sym = m(0, 2) == m(1, 2)
                && m(0, 3) == m(1, 3)
                && m(0, 1) == 0.0
                && m(0, 5) == 0.0
                && m(1, 0) == 0.0
                && m(1, 4) == 0.0;
            if sym
                && (is(in_names, &["FL", "FR", "FC", "LFE", "BL", "BR"])
                    || is(in_names, &["FL", "FR", "FC", "LFE", "SL", "SR"]))
            {
                special = Special::SixToTwo;
            } else if sym
                && is(in_names, &["FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR"])
                && m(0, 7) == 0.0
                && m(1, 6) == 0.0
            {
                special = Special::EightToTwo;
            }
        }
        SwrMixer { nb_in, nb_out, fmt, order, special, rows, flt, dbl, native, plain, simd, clip: maxsum > 32768 }
    }

    pub fn inputs(&self) -> usize {
        self.nb_in
    }
    pub fn outputs(&self) -> usize {
        self.nb_out
    }
    pub fn format(&self) -> MixFormat {
        self.fmt
    }

    /// Mix one block (what one `swr_convert` call hands to the stage). `data` must be
    /// in the working format of the mixer and have its input channels.
    /// Is a mixed sample the same wherever the block handed to [`mix`](Self::mix)
    /// ends? Not with x86's 16-bit kernels, which leave the last samples of a block
    /// (fewer than sixteen) to code that rounds differently.
    pub fn blocks_do_not_matter(&self) -> bool {
        self.fmt != MixFormat::S16 || self.order != MixOrder::X86 || self.special != Special::None
    }

    pub fn mix(&self, data: &AudioData) -> AudioData {
        match (data, self.fmt) {
            (AudioData::S16(p), MixFormat::S16) if p.len() >= self.nb_in => AudioData::S16(self.mix_s16(p)),
            (AudioData::F32(p), MixFormat::F32) if p.len() >= self.nb_in => AudioData::F32(self.mix_f32(p)),
            (AudioData::F64(p), MixFormat::F64) if p.len() >= self.nb_in => AudioData::F64(self.mix_f64(p)),
            // not what the mixer was built for: pad with silence and convert
            (other, _) => {
                let n = other.samples();
                match self.fmt {
                    MixFormat::S16 => {
                        let AudioData::S16(mut p) = other.convert(fffmpeg_core::SampleFormat::S16) else {
                            unreachable!()
                        };
                        p.resize(self.nb_in.max(p.len()), vec![0; n]);
                        AudioData::S16(self.mix_s16(&p))
                    }
                    MixFormat::F32 => {
                        let mut p = other.to_f32();
                        p.resize(self.nb_in.max(p.len()), vec![0.0; n]);
                        AudioData::F32(self.mix_f32(&p))
                    }
                    MixFormat::F64 => {
                        let AudioData::F64(mut p) = other.convert(fffmpeg_core::SampleFormat::F64) else {
                            unreachable!()
                        };
                        p.resize(self.nb_in.max(p.len()), vec![0.0; n]);
                        AudioData::F64(self.mix_f64(&p))
                    }
                }
            }
        }
    }

    fn mix_s16(&self, p: &[Vec<i16>]) -> Vec<Vec<i16>> {
        let n = p.first().map_or(0, |c| c.len());
        let ni = self.nb_in;
        let clip = self.clip;
        let r = |x: i32| -> i16 {
            let v = x.wrapping_add(16384) >> 15;
            if clip {
                v.clamp(-32768, 32767) as i16
            } else {
                v as i16
            }
        };
        let c = |o: usize, i: usize| self.native[o * ni + i];
        match self.special {
            Special::SixToTwo => {
                let (mut l, mut rr) = (Vec::with_capacity(n), Vec::with_capacity(n));
                for k in 0..n {
                    let t = (p[2][k] as i32).wrapping_mul(c(0, 2)).wrapping_add((p[3][k] as i32).wrapping_mul(c(0, 3)));
                    l.push(r(t
                        .wrapping_add((p[0][k] as i32).wrapping_mul(c(0, 0)))
                        .wrapping_add((p[4][k] as i32).wrapping_mul(c(0, 4)))));
                    rr.push(r(t
                        .wrapping_add((p[1][k] as i32).wrapping_mul(c(1, 1)))
                        .wrapping_add((p[5][k] as i32).wrapping_mul(c(1, 5)))));
                }
                return vec![l, rr];
            }
            Special::EightToTwo => {
                let (mut l, mut rr) = (Vec::with_capacity(n), Vec::with_capacity(n));
                for k in 0..n {
                    let t = (p[2][k] as i32).wrapping_mul(c(0, 2)).wrapping_add((p[3][k] as i32).wrapping_mul(c(0, 3)));
                    l.push(r(t
                        .wrapping_add((p[0][k] as i32).wrapping_mul(c(0, 0)))
                        .wrapping_add((p[4][k] as i32).wrapping_mul(c(0, 4)))
                        .wrapping_add((p[6][k] as i32).wrapping_mul(c(0, 6)))));
                    rr.push(r(t
                        .wrapping_add((p[1][k] as i32).wrapping_mul(c(1, 1)))
                        .wrapping_add((p[5][k] as i32).wrapping_mul(c(1, 5)))
                        .wrapping_add((p[7][k] as i32).wrapping_mul(c(1, 7)))));
                }
                return vec![l, rr];
            }
            Special::None => {}
        }
        // the SSE2 kernel takes the first `n & !15` samples of a block
        let vec = if self.order == MixOrder::X86 { n & !15 } else { 0 };
        let sat = |x: i32| x.clamp(-32768, 32767) as i16;
        self.rows
            .iter()
            .enumerate()
            .map(|(o, row)| match row {
                Row::Silence => vec![0; n],
                Row::Copy(i) => p[*i].clone(),
                Row::One(i) => {
                    let (cs, sh) = self.simd[o * ni + i];
                    let round = (1i32 << sh) >> 1;
                    let mut out = Vec::with_capacity(n);
                    out.extend(p[*i][..vec].iter().map(|&s| sat((s as i32 * cs as i32 + round) >> sh)));
                    let cc = c(o, *i);
                    out.extend(p[*i][vec..].iter().map(|&s| r(cc.wrapping_mul(s as i32))));
                    out
                }
                Row::Two(a, b) => {
                    let ((ca, sh), (cb, _)) = (self.simd[o * ni + a], self.simd[o * ni + b]);
                    let round = (1i32 << sh) >> 1;
                    let mut out = Vec::with_capacity(n);
                    out.extend(p[*a][..vec].iter().zip(&p[*b][..vec]).map(|(&x, &y)| {
                        let s = (x as i32 * ca as i32).wrapping_add(y as i32 * cb as i32);
                        sat(s.wrapping_add(round) >> sh)
                    }));
                    let (c1, c2) = (c(o, *a), c(o, *b));
                    out.extend(
                        p[*a][vec..]
                            .iter()
                            .zip(&p[*b][vec..])
                            .map(|(&x, &y)| r(c1.wrapping_mul(x as i32).wrapping_add(c2.wrapping_mul(y as i32)))),
                    );
                    out
                }
                Row::Many(ix) => (0..n)
                    .map(|k| {
                        let mut v = 0i32;
                        for &i in ix {
                            v = v.wrapping_add((p[i][k] as i32).wrapping_mul(self.plain[o * ni + i]));
                        }
                        (v.wrapping_add(16384) >> 15) as i16
                    })
                    .collect(),
            })
            .collect()
    }
}

/// The floating-point kernels, identical for `f32` and `f64` but for the type.
macro_rules! float_mix {
    ($name:ident, $with:ident, $t:ty, $coef:ident) => {
        impl SwrMixer {
            fn $name(&self, p: &[Vec<$t>]) -> Vec<Vec<$t>> {
                // one copy of the loops per way of multiplying and adding, so that
                // each is straight-line code the compiler can vectorise
                if self.order == MixOrder::Contracted {
                    self.$with::<true>(p)
                } else {
                    self.$with::<false>(p)
                }
            }

            fn $with<const FUSED: bool>(&self, p: &[Vec<$t>]) -> Vec<Vec<$t>> {
                let n = p.first().map_or(0, |c| c.len());
                let ni = self.nb_in;
                let c = |o: usize, i: usize| self.$coef[o * ni + i];
                // `acc + a*b` as the compiler emits it
                let madd = |acc: $t, a: $t, b: $t| if FUSED { a.mul_add(b, acc) } else { acc + a * b };
                match self.special {
                    Special::SixToTwo | Special::EightToTwo => {
                        let eight = self.special == Special::EightToTwo;
                        let ch = |i: usize| &p[i][..n];
                        let (fl, fr, fc, lfe, bl, br) = (ch(0), ch(1), ch(2), ch(3), ch(4), ch(5));
                        let (c00, c11, c02, c03, c04, c15) = (c(0, 0), c(1, 1), c(0, 2), c(0, 3), c(0, 4), c(1, 5));
                        // One output at a time: a loop that writes one array from a few
                        // is one the compiler vectorises. The centre and LFE term is
                        // computed for both, with the same result.
                        let side = |x: &[$t], cx: $t, y: &[$t], cy: $t| {
                            let mut v: Vec<$t> = vec![0.0; n];
                            for k in 0..n {
                                let t = madd(lfe[k] * c03, fc[k], c02);
                                v[k] = madd(madd(t, x[k], cx), y[k], cy);
                            }
                            v
                        };
                        let (mut l, mut r) = (side(fl, c00, bl, c04), side(fr, c11, br, c15));
                        if eight {
                            for (o, i, g) in [(&mut l, 6, c(0, 6)), (&mut r, 7, c(1, 7))] {
                                for (v, &s) in o.iter_mut().zip(ch(i)) {
                                    *v = madd(*v, s, g);
                                }
                            }
                        }
                        return vec![l, r];
                    }
                    Special::None => {}
                }
                self.rows
                    .iter()
                    .enumerate()
                    .map(|(o, row)| match row {
                        Row::Silence => vec![0.0; n],
                        Row::Copy(i) => p[*i].clone(),
                        Row::One(i) => {
                            let g = c(o, *i);
                            p[*i].iter().map(|&s| g * s).collect()
                        }
                        Row::Two(a, b) => {
                            let (g1, g2) = (c(o, *a), c(o, *b));
                            p[*a].iter().zip(&p[*b]).map(|(&x, &y)| madd(g2 * y, g1, x)).collect()
                        }
                        Row::Many(ix) => {
                            // input by input: every sample still sums its terms in order
                            let mut v: Vec<$t> = vec![0.0; n];
                            for &i in ix {
                                let g = c(o, i);
                                for (v, &s) in v.iter_mut().zip(&p[i][..n]) {
                                    *v = madd(*v, s, g);
                                }
                            }
                            v
                        }
                    })
                    .collect()
            }
        }
    };
}
float_mix!(mix_f32, mix_f32_with, f32, flt);
float_mix!(mix_f64, mix_f64_with, f64, dbl);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    fn names(l: &[&str]) -> Vec<String> {
        l.iter().map(|s| s.to_string()).collect()
    }
    fn s16(x: &[f32]) -> Vec<i16> {
        x.iter().map(|v| (v * 32767.0) as i16).collect()
    }
    const ST: [&str; 2] = ["FL", "FR"];
    const MONO: [&str; 1] = ["FC"];
    const L51: [&str; 6] = ["FL", "FR", "FC", "LFE", "BL", "BR"];

    #[test]
    fn normalisation_is_by_the_largest_row() {
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let mut m = vec![vec![h, h]];
        normalize(&mut m);
        assert_eq!(m, vec![vec![0.5, 0.5]]);
        let mut m = vec![vec![1.0, 0.0, h, 0.0, h, 0.0], vec![0.0, 0.5, 0.0, 0.0, 0.0, 0.0]];
        normalize(&mut m);
        assert_eq!(m[0][0], 1.0 / (1.0 + h + h));
        assert_eq!(m[1][1], 0.5 / (1.0 + h + h));
        // nothing to do below one
        let mut m = vec![vec![h, 0.0], vec![0.0, h]];
        normalize(&mut m);
        assert_eq!(m[0][0], h);
    }

    #[test]
    fn matrices_that_only_copy() {
        assert_eq!(copy_only(&[vec![0.0, 1.0], vec![1.0, 0.0], vec![0.0, 0.0]]), Some(vec![Some(1), Some(0), None]));
        assert_eq!(copy_only(&[vec![1.0, 1.0]]), None);
        assert_eq!(copy_only(&[vec![0.5, 0.0]]), None);
    }

    /// Q15 coefficients: the rounding error of one is carried into the next of the row.
    #[test]
    fn integer_coefficients_carry_their_error() {
        let m = vec![vec![1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]];
        let x = SwrMixer::new(&m, &names(&["FL", "FR", "FC"]), &names(&MONO), MixFormat::S16);
        // 10922.67 each: 10923, then the error of -0.33 makes 10922.33 -> 10922, then 10923
        assert_eq!(x.native, vec![10923, 10922, 10923]);
        assert_eq!(x.plain, vec![10923, 10923, 10923]);
        assert!(!x.clip);
        let x = SwrMixer::new(&[vec![0.9, 0.9]], &names(&ST), &names(&MONO), MixFormat::S16);
        assert!(x.clip, "row sums above one can overflow");
    }

    #[test]
    fn integer_kernels() {
        let (a, b) = (s16(&noise(1, 100, 0.9)), s16(&noise(2, 100, 0.9)));
        let data = AudioData::S16(vec![a.clone(), b.clone()]);
        for order in [MixOrder::Contracted, MixOrder::Plain, MixOrder::X86] {
            // two inputs: (c1 a + c2 b + 2^14) >> 15
            let x = SwrMixer::with_order(&[vec![0.5, 0.5]], &names(&ST), &names(&MONO), MixFormat::S16, order);
            let AudioData::S16(y) = x.mix(&data) else { panic!() };
            for k in 0..100 {
                assert_eq!(y[0][k] as i32, (16384 * a[k] as i32 + 16384 * b[k] as i32 + 16384) >> 15, "{order:?} {k}");
            }
            // one input with gain one is the input; with another gain a scaled copy; none is silence
            let m = vec![vec![0.0, 1.0], vec![0.25, 0.0], vec![0.0, 0.0]];
            let x = SwrMixer::with_order(&m, &names(&ST), &names(&["FL", "FR", "FC"]), MixFormat::S16, order);
            let AudioData::S16(y) = x.mix(&data) else { panic!() };
            assert_eq!(y[0], b);
            assert!(y[1].iter().zip(&a).all(|(o, i)| *o as i32 == (8192 * *i as i32 + 16384) >> 15));
            assert!(y[2].iter().all(|v| *v == 0));
            // sums that overflow are clipped
            let x = SwrMixer::with_order(&[vec![0.9, 0.9]], &names(&ST), &names(&MONO), MixFormat::S16, order);
            let loud = AudioData::S16(vec![vec![30000; 40], vec![30000; 40]]);
            let AudioData::S16(y) = x.mix(&loud) else { panic!() };
            assert!(y[0].iter().all(|v| *v == 32767), "{order:?}");
        }
    }

    /// The SSE2 kernel of x86 keeps one bit less of a coefficient of one or more, on
    /// the samples up to the last multiple of 16 of a block.
    #[test]
    fn large_integer_gains_follow_the_x86_kernel() {
        let a = s16(&noise(3, 37, 0.2));
        let data = AudioData::S16(vec![a.clone()]);
        let m = vec![vec![1.2999]];
        let c = lrintf(1.2999 * 32768.0);
        assert_eq!(c % 2, 1, "an odd coefficient loses its last bit");
        let x = SwrMixer::with_order(&m, &names(&MONO), &names(&MONO), MixFormat::S16, MixOrder::Contracted);
        let AudioData::S16(y) = x.mix(&data) else { panic!() };
        let portable = |s: i16| ((c * s as i32 + 16384) >> 15).clamp(-32768, 32767) as i16;
        assert!(y[0].iter().zip(&a).all(|(o, i)| *o == portable(*i)));
        let x = SwrMixer::with_order(&m, &names(&MONO), &names(&MONO), MixFormat::S16, MixOrder::X86);
        let AudioData::S16(y) = x.mix(&data) else { panic!() };
        let simd = |s: i16| ((((c + 1) >> 1) as i16 as i32 * s as i32 + 8192) >> 14).clamp(-32768, 32767) as i16;
        for k in 0..37 {
            assert_eq!(y[0][k], if k < 32 { simd(a[k]) } else { portable(a[k]) }, "sample {k}");
        }
        assert!((0..32).any(|k| simd(a[k]) != portable(a[k])), "the two kernels differ somewhere");
    }

    /// 5.1 to stereo with a symmetric matrix takes the kernel that shares the centre
    /// and LFE term; the general loop gives the same within rounding.
    #[test]
    fn surround_to_stereo() {
        let h = std::f64::consts::FRAC_1_SQRT_2;
        let mut m = vec![vec![1.0, 0.0, h, 0.3, h, 0.0], vec![0.0, 1.0, h, 0.3, 0.0, h]];
        normalize(&mut m);
        let p: Vec<Vec<f32>> = (0..6).map(|c| noise(10 + c, 500, 0.5)).collect();
        for order in [MixOrder::Contracted, MixOrder::Plain, MixOrder::X86] {
            let x = SwrMixer::with_order(&m, &names(&L51), &names(&ST), MixFormat::F32, order);
            assert_eq!(x.special, Special::SixToTwo);
            // the same matrix for a layout without the special kernel
            let y = SwrMixer::with_order(
                &m,
                &names(&["FL", "FR", "FC", "LFE", "BC", "SL"]),
                &names(&ST),
                MixFormat::F32,
                order,
            );
            assert_eq!(y.special, Special::None);
            let (AudioData::F32(a), AudioData::F32(b)) =
                (x.mix(&AudioData::F32(p.clone())), y.mix(&AudioData::F32(p.clone())))
            else {
                panic!()
            };
            for c in 0..2 {
                assert!(max_abs_diff(&a[c], &b[c]) < 1e-6);
                let want: Vec<f32> =
                    (0..500).map(|k| (0..6).map(|i| m[c][i] * p[i][k] as f64).sum::<f64>() as f32).collect();
                assert!(max_abs_diff(&a[c], &want) < 1e-6, "{order:?}");
            }
            // doubles and integers take it too
            let d: Vec<Vec<f64>> = p.iter().map(|c| c.iter().map(|v| *v as f64).collect()).collect();
            let x = SwrMixer::with_order(&m, &names(&L51), &names(&ST), MixFormat::F64, order);
            let AudioData::F64(a) = x.mix(&AudioData::F64(d.clone())) else { panic!() };
            let want: Vec<f64> = (0..500).map(|k| (0..6).map(|i| m[0][i] * d[i][k]).sum()).collect();
            assert!(a[0].iter().zip(&want).all(|(x, y)| (x - y).abs() < 1e-14));
            let i: Vec<Vec<i16>> = p.iter().map(|c| s16(c)).collect();
            let x = SwrMixer::with_order(&m, &names(&L51), &names(&ST), MixFormat::S16, order);
            let AudioData::S16(a) = x.mix(&AudioData::S16(i.clone())) else { panic!() };
            let want: Vec<f64> = (0..500).map(|k| (0..6).map(|c| m[0][c] * i[c][k] as f64).sum()).collect();
            assert!(a[0].iter().zip(&want).all(|(x, y)| (*x as f64 - y).abs() <= 1.5));
        }
    }

    /// The two arithmetics are roundings of the same sums, and data in another format
    /// or with missing channels is converted rather than refused.
    #[test]
    fn orders_agree_and_odd_input_is_handled() {
        let p: Vec<Vec<f32>> = (0..2).map(|c| noise(20 + c, 300, 0.7)).collect();
        let m = vec![vec![0.3, 0.9]];
        let run = |order| {
            let x = SwrMixer::with_order(&m, &names(&ST), &names(&MONO), MixFormat::F32, order);
            match x.mix(&AudioData::F32(p.clone())) {
                AudioData::F32(y) => y,
                _ => panic!(),
            }
        };
        let (a, b) = (run(MixOrder::Contracted), run(MixOrder::X86));
        assert!(max_abs_diff(&a[0], &b[0]) < 2e-7);
        let x = SwrMixer::new(&m, &names(&ST), &names(&MONO), MixFormat::F32);
        assert_eq!((x.inputs(), x.outputs(), x.format()), (2, 1, MixFormat::F32));
        let AudioData::F32(y) = x.mix(&AudioData::S16(vec![s16(&p[0])])) else { panic!() };
        assert_eq!(y[0].len(), 300);
        assert!(y[0].iter().zip(&p[0]).all(|(o, i)| (o - 0.3 * i).abs() < 1e-4));
    }

    /// Against ffmpeg: float in, float out through `aresample=ochl=…`, bit for bit
    /// where that is verified.
    #[test]
    fn matches_ffmpeg() {
        let exact = swr_bit_exact();
        for (nin, out, args) in [
            (2usize, 1usize, "ochl=mono"),
            (6, 2, "ochl=stereo"),
            (6, 2, "ochl=stereo:lfe_mix_level=0.5:clev=0.6"),
            (6, 1, "ochl=mono"),
            (8, 2, "ochl=stereo"),
            (8, 6, "ochl=5.1"),
            (1, 2, "ochl=stereo"),
            (2, 6, "ochl=5.1"),
            (6, 2, "44100:ochl=stereo"),
            (2, 1, "16000:ochl=mono"),
        ] {
            let x: Vec<Vec<f32>> = (0..nin).map(|c| program(30 + c as u64, 48000, 9000)).collect();
            let Some(theirs) = ffmpeg_filter(&format!("aresample={args}"), &[(48000, &x)], out, &[]) else {
                eprintln!("ffmpeg not found: skipped");
                return;
            };
            let ours = run("aresample", args, 48000, &x, Chunk::Fixed(4096));
            assert_eq!(ours.samples(), theirs.planes[0].len(), "{args} from {nin} channels: sample count");
            for (c, (o, t)) in ours.planes.iter().zip(&theirs.planes).enumerate() {
                let same = o.iter().zip(t).all(|(x, y)| x.to_bits() == y.to_bits());
                let p = psnr_db(o, t);
                report(&format!("aresample={args} from {nin} channels, channel {c}"), same, p);
                if exact {
                    assert!(same, "{args} from {nin} channels, channel {c}: not the bits of ffmpeg ({p:.1} dB)");
                } else {
                    assert!(p >= 120.0, "{args} from {nin} channels, channel {c}: PSNR {p:.1} dB");
                }
            }
        }
    }
}
