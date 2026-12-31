//! Where the time of the macroblock analysis goes (feature `prof`, a development aid): wall
//! clock time per part, inclusive of what the part calls, printed when the encoder is flushed.
//! Without the feature nothing of it is compiled.

/// The parts that are told apart.
pub const NAMES: [&str; 8] = [
    "macroblocks (all)",
    "motion search (whole + sub-sample, all partitions)",
    "intra: 16x16 mode + intra coding trials",
    "rate-distortion decision (all of it)",
    "  inter candidates coded for it",
    "  vector refinement by RD cost",
    "early skip test",
    "bi-prediction cost",
];
pub const MB: usize = 0;
pub const ME: usize = 1;
pub const INTRA: usize = 2;
pub const RD: usize = 3;
pub const RD_INTER: usize = 4;
pub const RD_REFINE: usize = 5;
pub const SKIP: usize = 6;
pub const BI: usize = 7;

#[cfg(feature = "prof")]
mod on {
    use std::sync::atomic::{AtomicU64, Ordering};
    pub static NANOS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
    pub static CALLS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
    pub struct Guard(usize, std::time::Instant);
    impl Drop for Guard {
        fn drop(&mut self) {
            NANOS[self.0].fetch_add(self.1.elapsed().as_nanos() as u64, Ordering::Relaxed);
            CALLS[self.0].fetch_add(1, Ordering::Relaxed);
        }
    }
    #[inline(always)]
    pub fn guard(k: usize) -> Guard {
        Guard(k, std::time::Instant::now())
    }
    pub fn report() {
        let all = NANOS[0].load(Ordering::Relaxed).max(1) as f64;
        for (k, name) in super::NAMES.iter().enumerate() {
            let (n, c) = (NANOS[k].load(Ordering::Relaxed) as f64, CALLS[k].load(Ordering::Relaxed));
            eprintln!("libfffh264 prof: {:5.1} %  {:9.0} ms  {:9} calls  {name}", 100.0 * n / all, n / 1e6, c);
        }
    }
}
#[cfg(feature = "prof")]
pub use on::{guard, report};

#[cfg(not(feature = "prof"))]
#[inline(always)]
pub fn guard(_k: usize) {}
#[cfg(not(feature = "prof"))]
pub fn report() {}
