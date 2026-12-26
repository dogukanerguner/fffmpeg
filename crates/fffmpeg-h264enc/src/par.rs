//! Wavefront scheduling: macroblock rows run on several threads, every row staying
//! at least `LAG` macroblocks behind the row above it.
use rayon::ThreadPool;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

/// How far a row stays behind the row above: the above-right neighbour must be done.
const LAG: usize = 2;

struct Abort<'a>(&'a AtomicBool);

impl Drop for Abort<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.store(true, Ordering::Release);
        }
    }
}

/// Call `f(ctx, x, y)` for every macroblock of a `w`x`h` grid such that `(x, y)` only
/// runs after `(x - 1, y)` and `(x + 1, y - 1)` (and everything before those) are
/// done. Every worker makes its own context with `init` and hands it to `done` when
/// it has no more rows. Without a pool everything runs on the calling thread.
///
/// The order of the calls differs between runs, the set of calls and what each of
/// them may observe do not.
pub fn wavefront<C>(
    pool: Option<&ThreadPool>,
    w: usize,
    h: usize,
    init: impl Fn() -> C + Sync,
    f: impl Fn(&mut C, usize, usize) + Sync,
    done: impl Fn(C) + Sync,
) {
    let workers = pool.map_or(1, |p| p.current_num_threads()).min(h.div_ceil(2)).max(1);
    if workers <= 1 || pool.is_none() {
        let mut c = init();
        for y in 0..h {
            for x in 0..w {
                f(&mut c, x, y);
            }
        }
        done(c);
        return;
    }
    let progress: Vec<AtomicUsize> = (0..h).map(|_| AtomicUsize::new(0)).collect();
    let next = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let work = || {
        let _guard = Abort(&failed);
        let mut c = init();
        loop {
            let y = next.fetch_add(1, Ordering::Relaxed);
            if y >= h {
                break;
            }
            for x in 0..w {
                if y > 0 {
                    let need = (x + LAG).min(w);
                    let mut spins = 0u32;
                    while progress[y - 1].load(Ordering::Acquire) < need {
                        if failed.load(Ordering::Acquire) {
                            return;
                        }
                        spins += 1;
                        if spins < 64 {
                            std::hint::spin_loop();
                        } else {
                            std::thread::yield_now();
                        }
                    }
                }
                f(&mut c, x, y);
                progress[y].store(x + 1, Ordering::Release);
            }
        }
        done(c);
    };
    pool.unwrap().scope(|s| {
        for _ in 0..workers {
            s.spawn(|_| work());
        }
    });
}

/// Call `f(i)` for `i` in `0..n`, on the pool when there is one.
pub fn for_each(pool: Option<&ThreadPool>, n: usize, f: impl Fn(usize) + Sync) {
    match pool {
        Some(p) if n > 1 => {
            let next = AtomicUsize::new(0);
            let work = || loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= n {
                    break;
                }
                f(i);
            };
            p.scope(|s| {
                for _ in 0..p.current_num_threads().min(n) {
                    s.spawn(|_| work());
                }
            });
        }
        _ => (0..n).for_each(f),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn wavefront_respects_dependencies() {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let (w, h) = (13, 9);
        let seen = Mutex::new(vec![false; w * h]);
        wavefront(
            Some(&pool),
            w,
            h,
            || 0usize,
            |n, x, y| {
                let mut s = seen.lock().unwrap();
                assert!(x == 0 || s[y * w + x - 1]);
                assert!(y == 0 || s[(y - 1) * w + (x + 1).min(w - 1)]);
                s[y * w + x] = true;
                *n += 1;
            },
            |_| {},
        );
        assert!(seen.lock().unwrap().iter().all(|&v| v));
    }
}
