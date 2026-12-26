//! The encoder's threads: a small pool whose workers sleep between jobs, and on it
//! wavefront scheduling (macroblock rows run on several threads, every row staying
//! at least `LAG` macroblocks behind the row above it) and plain parallel loops.
//!
//! Nothing here ever yields the processor in a loop. On a machine with more runnable
//! threads than processors a yielding thread goes to the back of a long queue, and a
//! pool built on yielding (as work-stealing pools are) then runs slower with threads
//! than without. A thread here either works, spins for a bounded short time, or sleeps
//! on a condition variable until it is woken.
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;

/// A job: a closure every participating thread calls once.
#[derive(Clone, Copy)]
struct Job(*const (dyn Fn() + Sync));

// SAFETY: the closure is `Sync`, so calling it from another thread is allowed; the
// pointer stays valid for as long as a worker can hold it (see `Crew::run`).
unsafe impl Send for Job {}

#[derive(Default)]
struct State {
    job: Option<Job>,
    /// How many more workers may take up the job.
    open: usize,
    /// Workers inside the job.
    busy: usize,
    panic: Option<Box<dyn std::any::Any + Send>>,
    shutdown: bool,
}

#[derive(Default)]
struct Shared {
    state: Mutex<State>,
    work: Condvar,
    idle: Condvar,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Worker threads that run one job at a time together with the thread that posts it.
struct Crew {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
}

/// Closes a job: no worker may take it up any more, and the ones inside are waited
/// for. Runs when the posting thread is done with its share, also by unwinding.
struct Close<'a>(&'a Shared);

impl Close<'_> {
    /// Returns how many of the offered places no worker took.
    fn close(&self) -> usize {
        let mut st = self.0.lock();
        let unused = std::mem::take(&mut st.open);
        while st.busy > 0 {
            st = self.0.idle.wait(st).unwrap_or_else(|e| e.into_inner());
        }
        st.job = None;
        unused
    }
}

impl Drop for Close<'_> {
    fn drop(&mut self) {
        self.close();
    }
}

impl Crew {
    fn new(n: usize, name: &str) -> std::io::Result<Crew> {
        let shared = Arc::new(Shared::default());
        let mut crew = Crew { shared: shared.clone(), threads: Vec::new() };
        for i in 0..n {
            let sh = shared.clone();
            let worker = move || loop {
                let job = {
                    let mut st = sh.lock();
                    while st.open == 0 && !st.shutdown {
                        st = sh.work.wait(st).unwrap_or_else(|e| e.into_inner());
                    }
                    if st.shutdown {
                        return;
                    }
                    st.open -= 1;
                    st.busy += 1;
                    st.job.expect("an open job")
                };
                // SAFETY: `busy` was raised under the lock while the job was open, and
                // the thread that posted the job does not return from `post` / `run`
                // (not even by unwinding) before `busy` is back to zero; so the
                // closure the pointer refers to is alive during this call.
                let result = catch_unwind(AssertUnwindSafe(|| unsafe { (*job.0)() }));
                let mut st = sh.lock();
                if let Err(e) = result {
                    st.panic.get_or_insert(e);
                }
                st.busy -= 1;
                if st.busy == 0 {
                    sh.idle.notify_all();
                }
            };
            // The threads made so far end through `Drop` if a later one cannot start.
            crew.threads.push(std::thread::Builder::new().name(format!("{name}-{i}")).spawn(worker)?);
        }
        Ok(crew)
    }

    /// Offer `f` to up to `places` workers. The job stays open until the returned
    /// guard is closed or dropped.
    fn post<'a>(&'a self, places: usize, f: &'a (dyn Fn() + Sync)) -> Close<'a> {
        // SAFETY: only the lifetime changes. The pointer is handed out to workers
        // while the job is open, and `Close` (which the caller receives and cannot
        // outlive `f` with) withdraws it and waits for every worker inside the job.
        let job = Job(unsafe { std::mem::transmute::<&'a (dyn Fn() + Sync), &'static (dyn Fn() + Sync)>(f) });
        let places = places.min(self.threads.len());
        let mut st = self.shared.lock();
        debug_assert!(st.job.is_none() && st.busy == 0, "one job at a time");
        st.job = Some(job);
        st.open = places;
        drop(st);
        if places == 1 {
            self.shared.work.notify_one();
        } else if places > 1 {
            self.shared.work.notify_all();
        }
        Close(&self.shared)
    }

    fn rethrow(&self) {
        if let Some(e) = self.shared.lock().panic.take() {
            resume_unwind(e);
        }
    }

    /// Call `f` on this thread and on up to `helpers` workers at the same time.
    /// Workers that have not started when this thread's call returns are let off:
    /// `f` must be a loop over shared work that ends when the work is gone.
    fn run(&self, helpers: usize, f: &(dyn Fn() + Sync)) {
        let guard = self.post(helpers, f);
        f();
        drop(guard);
        self.rethrow();
    }
}

impl Drop for Crew {
    fn drop(&mut self) {
        self.shared.lock().shutdown = true;
        self.shared.work.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

/// The threads of one encoder.
pub struct Pool {
    /// `threads - 1` workers: the calling thread is the last one.
    crew: Crew,
    /// One more for the task that runs beside a parallel section in [`Pool::join`].
    side: Crew,
}

impl Pool {
    /// A pool for `threads` threads in total (at least 2).
    pub fn new(threads: usize) -> std::io::Result<Pool> {
        Ok(Pool { crew: Crew::new(threads.max(2) - 1, "fffh264")?, side: Crew::new(1, "fffh264-side")? })
    }

    /// Threads a parallel section can use, the calling one included.
    pub fn threads(&self) -> usize {
        self.crew.threads.len() + 1
    }

    /// Run `a` and `b` at the same time and return what they return: `b` on this
    /// thread (it may use the pool), `a` on another one, or on this thread after `b`
    /// when the other one has not got round to it by then.
    pub fn join<A: Send, B>(&self, a: impl FnOnce() -> A + Send, b: impl FnOnce() -> B) -> (A, B) {
        let slot: Mutex<(Option<_>, Option<A>)> = Mutex::new((Some(a), None));
        let run_a = || {
            let f = slot.lock().unwrap_or_else(|e| e.into_inner()).0.take();
            if let Some(f) = f {
                let r = f();
                slot.lock().unwrap_or_else(|e| e.into_inner()).1 = Some(r);
            }
        };
        let guard = self.side.post(1, &run_a);
        let rb = b();
        let unused = guard.close();
        drop(guard);
        self.side.rethrow();
        if unused > 0 {
            run_a();
        }
        let ra = slot.into_inner().unwrap_or_else(|e| e.into_inner()).1.expect("the first task ran");
        (ra, rb)
    }
}

/// How far a row stays behind the row above: the above-right neighbour must be done.
const LAG: usize = 2;

/// How long a waiting row keeps looking before it goes to sleep. The row above
/// normally delivers within one macroblock's time; a row that is still not there
/// after this long belongs to a thread that lost its processor, and then sleeping is
/// right: a thread that merely yields goes to the back of the run queue on a busy
/// machine, and one that keeps spinning takes the processor from the row it waits for.
const SPIN_TIME: std::time::Duration = std::time::Duration::from_micros(100);

/// How many macroblocks beyond the one it needs a sleeping row asks for, so that it
/// wakes up to a stretch of work.
const BATCH: usize = 8;

/// Progress of one macroblock row and the row below waiting for it.
#[derive(Default)]
struct Row {
    /// Macroblocks done.
    done: AtomicUsize,
    /// Progress the sleeping row below wants to be woken at (0: nobody sleeps).
    wanted: AtomicUsize,
    lock: Mutex<()>,
    wake: Condvar,
}

impl Row {
    /// Record that `n` macroblocks of the row are done.
    #[inline(always)]
    fn advance(&self, n: usize) {
        // `SeqCst` on both sides: either this load sees the sleeper's request or the
        // sleeper's check sees this progress.
        self.done.store(n, Ordering::SeqCst);
        let wanted = self.wanted.load(Ordering::SeqCst);
        if wanted != 0 && n >= wanted {
            // Taking the lock orders the notification after the sleeper's `wait`.
            drop(self.lock.lock());
            self.wake.notify_one();
        }
    }

    /// Wait until `need` macroblocks of the row (which has `w`) are done. Returns
    /// false when another worker failed.
    #[inline(always)]
    fn wait_for(&self, need: usize, w: usize, failed: &AtomicBool) -> bool {
        let mut spins = 0u32;
        let mut since = None;
        loop {
            if self.done.load(Ordering::Acquire) >= need {
                return true;
            }
            spins += 1;
            if !spins.is_multiple_of(64) {
                std::hint::spin_loop();
                continue;
            }
            let start = *since.get_or_insert_with(std::time::Instant::now);
            if start.elapsed() < SPIN_TIME {
                continue;
            }
            if failed.load(Ordering::Acquire) {
                return false;
            }
            let target = (need + BATCH).min(w);
            let mut guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            self.wanted.store(target, Ordering::SeqCst);
            while self.done.load(Ordering::SeqCst) < target && !failed.load(Ordering::Acquire) {
                // The timeout only bounds how long a failure elsewhere goes unnoticed.
                guard = self
                    .wake
                    .wait_timeout(guard, std::time::Duration::from_millis(20))
                    .unwrap_or_else(|e| e.into_inner())
                    .0;
            }
            self.wanted.store(0, Ordering::SeqCst);
            since = None;
        }
    }
}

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
    pool: Option<&Pool>,
    w: usize,
    h: usize,
    init: impl Fn() -> C + Sync,
    f: impl Fn(&mut C, usize, usize) + Sync,
    done: impl Fn(C) + Sync,
) {
    let workers = pool.map_or(1, |p| p.threads()).min(h.div_ceil(2)).max(1);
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
    let rows: Vec<Row> = (0..h).map(|_| Row::default()).collect();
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
                if y > 0 && !rows[y - 1].wait_for((x + LAG).min(w), w, &failed) {
                    return;
                }
                f(&mut c, x, y);
                rows[y].advance(x + 1);
            }
        }
        done(c);
    };
    pool.unwrap().crew.run(workers - 1, &work);
}

/// Call `f(i)` for `i` in `0..n`, on the pool when there is one.
pub fn for_each(pool: Option<&Pool>, n: usize, f: impl Fn(usize) + Sync) {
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
            p.crew.run(p.threads().min(n) - 1, &work);
        }
        _ => (0..n).for_each(f),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wavefront_respects_dependencies() {
        let pool = Pool::new(4).unwrap();
        for round in 0..50 {
            let (w, h) = (13 + round % 5, 9 + round % 3);
            let seen = Mutex::new(vec![false; w * h]);
            let contexts = AtomicUsize::new(0);
            wavefront(
                Some(&pool),
                w,
                h,
                || 0usize,
                |n, x, y| {
                    let mut s = seen.lock().unwrap();
                    assert!(x == 0 || s[y * w + x - 1]);
                    assert!(y == 0 || s[(y - 1) * w + (x + 1).min(w - 1)]);
                    assert!(!s[y * w + x], "({x}, {y}) ran twice");
                    s[y * w + x] = true;
                    *n += 1;
                },
                |n| {
                    contexts.fetch_add(n, Ordering::Relaxed);
                },
            );
            assert!(seen.lock().unwrap().iter().all(|&v| v));
            assert_eq!(contexts.load(Ordering::Relaxed), w * h, "every context is handed back");
        }
    }

    #[test]
    fn loops_and_joins_cover_everything_once() {
        let pool = Pool::new(5).unwrap();
        for n in [0usize, 1, 2, 7, 100, 1000] {
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            for_each(Some(&pool), n, |i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1), "n = {n}");
        }
        for round in 0..200usize {
            let data: Vec<usize> = (0..round).collect();
            let total = AtomicUsize::new(0);
            // The second task uses the pool while the first one runs beside it.
            let (a, b) = pool.join(
                || data.iter().sum::<usize>(),
                || {
                    for_each(Some(&pool), data.len(), |i| {
                        total.fetch_add(data[i], Ordering::Relaxed);
                    });
                    round
                },
            );
            assert_eq!((a, b), (total.load(Ordering::Relaxed), round));
        }
    }

    #[test]
    fn a_panic_in_a_worker_reaches_the_caller() {
        let pool = Pool::new(3).unwrap();
        let r = catch_unwind(AssertUnwindSafe(|| {
            wavefront(Some(&pool), 8, 8, || (), |_, x, y| assert!((x, y) != (5, 5), "boom"), |_| ())
        }));
        assert!(r.is_err());
        // The pool is still usable.
        let n = AtomicUsize::new(0);
        for_each(Some(&pool), 10, |_| {
            n.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(n.load(Ordering::Relaxed), 10);
    }
}
