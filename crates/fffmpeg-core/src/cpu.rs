//! Run-time selection of the SIMD tier for the hand written kernels.
//!
//! AArch64 kernels are selected at compile time (NEON is part of the baseline). On
//! x86-64 only SSE2 is guaranteed, so every kernel that profits from a later extension
//! exists once per [`Tier`] and the best tier of the running CPU is picked here. The
//! detection runs once; afterwards [`tier`] is one relaxed load of an atomic byte.
//!
//! Every tier of a kernel produces the same bits as its portable twin, so the tier
//! never changes the output, only the speed. The environment variable `FFFMPEG_SIMD`
//! (`scalar`, `sse2`, `ssse3`, `sse4.1`, `avx2`) caps the tier, which is useful to
//! reproduce what an older CPU runs. It can only lower the tier, never raise it above
//! what the CPU supports.
use std::sync::atomic::{AtomicU8, Ordering};

/// Instruction set tiers of the x86-64 kernels, in ascending order. Each tier includes
/// the ones before it. On other architectures [`tier`] always returns [`Tier::Scalar`]
/// (their kernels do not dispatch at run time).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum Tier {
    /// Portable code only.
    Scalar = 1,
    /// SSE2 (the x86-64 baseline).
    Sse2 = 2,
    /// SSSE3 (`pshufb`, `pmulhrsw`, `pmaddubsw`).
    Ssse3 = 3,
    /// SSE4.1 (`pblendvb`, `pmovzx`, `pminud` ...). Kernels that need another
    /// extension of that era (PCLMULQDQ) check it themselves.
    Sse41 = 4,
    /// AVX2 together with FMA and BMI2 (every AVX2 CPU in practice; a CPU that has
    /// AVX2 without them stays on [`Tier::Sse41`]).
    Avx2 = 5,
}

impl Tier {
    /// All tiers, ascending.
    pub const ALL: [Tier; 5] = [Tier::Scalar, Tier::Sse2, Tier::Ssse3, Tier::Sse41, Tier::Avx2];

    /// Name as accepted by `FFFMPEG_SIMD`.
    pub fn name(self) -> &'static str {
        match self {
            Tier::Scalar => "scalar",
            Tier::Sse2 => "sse2",
            Tier::Ssse3 => "ssse3",
            Tier::Sse41 => "sse4.1",
            Tier::Avx2 => "avx2",
        }
    }

    fn parse(s: &str) -> Option<Tier> {
        let s = s.trim().to_ascii_lowercase();
        Tier::ALL.into_iter().find(|t| t.name() == s).or(match s.as_str() {
            "none" | "off" | "0" => Some(Tier::Scalar),
            "sse41" | "sse4" => Some(Tier::Sse41),
            _ => None,
        })
    }

    fn from_u8(v: u8) -> Tier {
        Tier::ALL.into_iter().find(|t| *t as u8 == v).unwrap_or(Tier::Scalar)
    }
}

/// The best tier the running CPU supports, ignoring `FFFMPEG_SIMD`.
pub fn detected() -> Tier {
    #[cfg(target_arch = "x86_64")]
    {
        if !std::arch::is_x86_feature_detected!("ssse3") {
            return Tier::Sse2;
        }
        if !std::arch::is_x86_feature_detected!("sse4.1") {
            return Tier::Ssse3;
        }
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
            && std::arch::is_x86_feature_detected!("bmi2")
        {
            return Tier::Avx2;
        }
        Tier::Sse41
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        Tier::Scalar
    }
}

/// Tiers the running CPU can execute, ascending (always starts with [`Tier::Scalar`]).
/// Meant for tests that compare every tier with the portable code.
pub fn available() -> impl Iterator<Item = Tier> {
    let best = detected();
    Tier::ALL.into_iter().filter(move |t| *t <= best)
}

static TIER: AtomicU8 = AtomicU8::new(0);

#[cold]
fn init() -> Tier {
    let mut t = detected();
    if let Some(cap) = std::env::var("FFFMPEG_SIMD").ok().as_deref().and_then(Tier::parse) {
        t = t.min(cap);
    }
    TIER.store(t as u8, Ordering::Relaxed);
    t
}

/// The tier the kernels of this process use: [`detected`], capped by `FFFMPEG_SIMD`.
#[inline(always)]
pub fn tier() -> Tier {
    match TIER.load(Ordering::Relaxed) {
        0 => init(),
        v => Tier::from_u8(v),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiers_are_ordered_and_named() {
        assert!(Tier::ALL.windows(2).all(|w| w[0] < w[1]));
        for t in Tier::ALL {
            assert_eq!(Tier::parse(t.name()), Some(t));
            assert_eq!(Tier::from_u8(t as u8), t);
        }
        assert_eq!(Tier::parse(" AVX2 "), Some(Tier::Avx2));
        assert_eq!(Tier::parse("bogus"), None);
        assert!(tier() <= detected());
        assert_eq!(available().next(), Some(Tier::Scalar));
        assert_eq!(available().last(), Some(detected()));
        #[cfg(target_arch = "x86_64")]
        assert!(detected() >= Tier::Sse2);
        #[cfg(not(target_arch = "x86_64"))]
        assert_eq!(detected(), Tier::Scalar);
    }
}
