//! Logarithm and power functions made of basic arithmetic only.
//!
//! `f64::log2` and friends come from the platform's C library and differ in their last
//! bit between systems. Rate control and adaptive quantisation round their results, so
//! such a difference could change a stream; these give the same bits everywhere.

/// Base-2 logarithm of a positive, normal number (error below 1e-14 relative to 1).
pub fn log2(x: f64) -> f64 {
    debug_assert!(x.is_normal() && x > 0.0);
    let bits = x.to_bits();
    let mut e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mut m = f64::from_bits((bits & ((1 << 52) - 1)) | (1023 << 52));
    if m > std::f64::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    // ln m = 2 atanh((m - 1) / (m + 1)), |s| < 0.172
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    let mut sum = 0.0;
    for k in (0..10).rev() {
        sum = sum * s2 + 1.0 / (2 * k + 1) as f64;
    }
    e as f64 + 2.0 * s * sum * std::f64::consts::LOG2_E
}

/// `2^x`, for `x` within +-1000.
pub fn exp2(x: f64) -> f64 {
    /// 1 / k!
    const C: [f64; 15] = {
        let mut c = [1.0; 15];
        let (mut k, mut all) = (1, 1u64);
        while k < 15 {
            all *= k as u64;
            c[k] = 1.0 / all as f64;
            k += 1;
        }
        c
    };
    let x = x.clamp(-1000.0, 1000.0);
    // (`round` is a call on x86 without SSE4.1)
    let n = (x + if x < 0.0 { -0.5 } else { 0.5 }) as i64;
    let t = (x - n as f64) * std::f64::consts::LN_2;
    // (by pairs of pairs, so that additions need not wait for each other)
    let (t2, t4) = (t * t, (t * t) * (t * t));
    let four = |k: usize| (C[k] + C[k + 1] * t) + (C[k + 2] + C[k + 3] * t) * t2;
    let high = four(8) + ((C[12] + C[13] * t) + C[14] * t2) * t4;
    let sum = four(0) + (four(4) + high * t4) * t4;
    sum * f64::from_bits(((n + 1023) as u64) << 52)
}

/// `x^y` for positive `x`.
pub fn pow(x: f64, y: f64) -> f64 {
    exp2(y * log2(x))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn close_to_the_library_functions() {
        let mut x = 1e-9f64;
        while x < 1e12 {
            assert!((log2(x) - x.log2()).abs() < 1e-13, "log2({x})");
            x *= 1.0137;
        }
        for i in -4000..4000 {
            let x = i as f64 / 97.0;
            assert!((exp2(x) / x.exp2() - 1.0).abs() < 1e-13, "exp2({x})");
        }
        assert_eq!((log2(8.0), exp2(5.0), exp2(0.0), log2(1.0)), (3.0, 32.0, 1.0, 0.0));
        assert!((pow(7.5, 0.4) - 7.5f64.powf(0.4)).abs() < 1e-13);
    }
}
