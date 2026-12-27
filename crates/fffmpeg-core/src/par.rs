//! Sharing the work of one picture with the thread pool.

/// Run `f` over every task, sharing them with the thread pool. The calling thread takes
/// part in the work, so a frame never waits for a pool thread to wake up.
///
/// Every worker starts in a region of its own and walks forward over the tasks,
/// claiming the ones nobody took: a worker handles neighbouring tasks in order (which
/// lets `f` keep per-thread state between them), and one that runs on a slow core or
/// woke up late simply ends up with fewer tasks.
pub fn run_tasks<T: Send>(tasks: Vec<T>, f: impl Fn(T) + Sync) {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Mutex;
    let n = tasks.len();
    let helpers = rayon::current_num_threads().min(n).saturating_sub(1);
    if helpers == 0 {
        tasks.into_iter().for_each(f);
        return;
    }
    // A task belongs to whoever flips its flag first, so its mutex is never contended.
    let slots: Vec<(AtomicBool, Mutex<Option<T>>)> =
        tasks.into_iter().map(|t| (AtomicBool::new(false), Mutex::new(Some(t)))).collect();
    let joined = AtomicUsize::new(0);
    let left = AtomicUsize::new(n);
    let worker = || {
        let first = joined.fetch_add(1, Ordering::Relaxed) % (helpers + 1) * n / (helpers + 1);
        for k in 0..n {
            if left.load(Ordering::Relaxed) == 0 {
                break;
            }
            let (taken, slot) = &slots[(first + k) % n];
            if taken.load(Ordering::Relaxed) || taken.swap(true, Ordering::AcqRel) {
                continue;
            }
            left.fetch_sub(1, Ordering::Relaxed);
            let task = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some(t) = task {
                f(t);
            }
        }
    };
    share_with_pool(&worker, helpers);
}

/// Call `f` on the current thread and, concurrently, on up to `helpers` pool threads.
/// `f` must hand out its own work and return when none is left (see [`run_tasks`]).
///
/// Unlike a `rayon` scope this does not wait for pool threads that have not started
/// `f` by the time the caller's own call returns: under load some helpers show up
/// long after a frame's few hundred microseconds of work are done, and waiting for
/// each of them to find that out would cost more than they contribute.
fn share_with_pool(f: &(dyn Fn() + Sync), helpers: usize) {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Arc;

    /// The borrowed job with its lifetime erased.
    struct JobRef(*const (dyn Fn() + Sync));
    // SAFETY: the pointee is `Sync`; `Withdraw` below keeps it alive while it is used.
    unsafe impl Send for JobRef {}
    unsafe impl Sync for JobRef {}
    /// Bit 0 of `state`: the call is closed, no helper may enter any more. The other
    /// bits count the helpers currently running the job.
    const CLOSED: usize = 1;
    const HELPER: usize = 2;
    struct Call {
        job: JobRef,
        state: AtomicUsize,
        panicked: AtomicBool,
        caller: std::thread::Thread,
    }
    /// Closes the call and waits for the helpers inside it, also when unwinding.
    struct Withdraw<'a>(&'a Call);
    impl Drop for Withdraw<'_> {
        fn drop(&mut self) {
            self.0.state.fetch_or(CLOSED, Ordering::AcqRel);
            // Helpers still inside are finishing a task: usually a few microseconds.
            let mut spins = 0u32;
            while self.0.state.load(Ordering::Acquire) != CLOSED {
                if spins < 4000 {
                    spins += 1;
                    std::hint::spin_loop();
                } else {
                    // The last helper to leave a closed call wakes the caller.
                    std::thread::park();
                }
            }
        }
    }

    if helpers == 0 {
        return f();
    }
    // SAFETY: only the lifetime changes. A helper dereferences the pointer strictly
    // between registering in `state` (refused once CLOSED is set) and leaving it
    // again, and `Withdraw` sets CLOSED and waits until no helper is registered before
    // this function returns or unwinds — so the pointer is never used after `f` is gone.
    let job =
        JobRef(unsafe { std::mem::transmute::<*const (dyn Fn() + Sync + '_), *const (dyn Fn() + Sync + 'static)>(f) });
    let call = Arc::new(Call {
        job,
        state: AtomicUsize::new(0),
        panicked: AtomicBool::new(false),
        caller: std::thread::current(),
    });
    let guard = Withdraw(&call);
    for _ in 0..helpers {
        let call = Arc::clone(&call);
        rayon::spawn(move || {
            let mut cur = call.state.load(Ordering::Acquire);
            loop {
                if cur & CLOSED != 0 {
                    return;
                }
                match call.state.compare_exchange_weak(cur, cur + HELPER, Ordering::AcqRel, Ordering::Acquire) {
                    Ok(_) => break,
                    Err(now) => cur = now,
                }
            }
            // SAFETY: see above — the call was open when this helper registered.
            if catch_unwind(AssertUnwindSafe(|| unsafe { (*call.job.0)() })).is_err() {
                call.panicked.store(true, Ordering::Release);
            }
            if call.state.fetch_sub(HELPER, Ordering::AcqRel) - HELPER == CLOSED {
                call.caller.unpark();
            }
        });
    }
    f();
    drop(guard);
    if call.panicked.load(Ordering::Acquire) {
        panic!("a video filter worker panicked");
    }
}
