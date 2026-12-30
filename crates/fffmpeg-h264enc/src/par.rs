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

type StageJob<R> = Box<dyn FnOnce() -> R + Send>;

/// Threads that run jobs for a stage of work that must not hold up the caller. The
/// results are collected in the order the jobs were handed in.
pub struct Stage<R: Send + 'static> {
    jobs: Option<std::sync::mpsc::Sender<(u64, StageJob<R>)>>,
    results: std::sync::mpsc::Receiver<(u64, std::thread::Result<R>)>,
    threads: Vec<JoinHandle<()>>,
    submitted: std::cell::Cell<u64>,
    collected: u64,
    /// Results that arrived before their turn.
    early: std::collections::BTreeMap<u64, std::thread::Result<R>>,
}

impl<R: Send + 'static> Stage<R> {
    pub fn new(name: &str, threads: usize) -> std::io::Result<Stage<R>> {
        let (jobs, todo) = std::sync::mpsc::channel::<(u64, StageJob<R>)>();
        let todo = Arc::new(Mutex::new(todo));
        let (done, results) = std::sync::mpsc::channel();
        let mut stage = Stage {
            jobs: Some(jobs),
            results,
            threads: Vec::new(),
            submitted: std::cell::Cell::new(0),
            collected: 0,
            early: std::collections::BTreeMap::new(),
        };
        for i in 0..threads.max(1) {
            let (todo, done) = (todo.clone(), done.clone());
            let worker = move || loop {
                // The lock is held while waiting for a job and released before it runs.
                let next = todo.lock().unwrap_or_else(|e| e.into_inner()).recv();
                let Ok((id, job)) = next else { break };
                if done.send((id, catch_unwind(AssertUnwindSafe(job)))).is_err() {
                    break;
                }
            };
            // The threads made so far end through `Drop` if a later one cannot start.
            stage.threads.push(std::thread::Builder::new().name(format!("{name}-{i}")).spawn(worker)?);
        }
        Ok(stage)
    }

    /// Queue a job.
    pub fn submit(&self, job: impl FnOnce() -> R + Send + 'static) {
        let id = self.submitted.get();
        self.submitted.set(id + 1);
        // The threads only end when the sender is gone.
        let _ = self.jobs.as_ref().expect("the stage is open").send((id, Box::new(job)));
    }

    /// The result of the oldest job not yet collected; waits for it. A panic of the
    /// job continues here.
    pub fn collect(&mut self) -> R {
        let id = self.collected;
        assert!(id < self.submitted.get(), "nothing to collect");
        self.collected += 1;
        let result = loop {
            if let Some(r) = self.early.remove(&id) {
                break r;
            }
            match self.results.recv() {
                Ok((i, r)) if i == id => break r,
                Ok((i, r)) => {
                    self.early.insert(i, r);
                }
                Err(_) => panic!("the stage threads are gone"),
            }
        };
        match result {
            Ok(r) => r,
            Err(panic) => resume_unwind(panic),
        }
    }
}

impl<R: Send + 'static> Drop for Stage<R> {
    fn drop(&mut self) {
        self.jobs = None;
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

/// Work that several threads can take part in, see [`Flow`].
pub trait Task: Send + Sync {
    /// Is there something to do right now that nobody is at? (Without `long`: something short.)
    fn open(&self, long: bool) -> bool;
    /// Do what there is to do, for as long as there is something. `nudge` is to be called when
    /// something else has become possible.
    fn work(&self, long: bool, nudge: &dyn Fn());
}

#[derive(Default)]
struct FlowShared {
    /// Oldest first: that is the order in which the threads look for work.
    tasks: Mutex<Vec<Arc<dyn Task>>>,
    sleepers: AtomicUsize,
    lock: Mutex<()>,
    wake: Condvar,
    shutdown: AtomicBool,
    failed: AtomicBool,
    panic: Mutex<Option<Box<dyn std::any::Any + Send>>>,
}

impl FlowShared {
    fn nudge(&self) {
        if self.sleepers.load(Ordering::Relaxed) > 0 {
            self.wake.notify_one();
        }
    }

    /// Work until `until` says so. Returns early when a task has panicked.
    fn serve(&self, long: bool, until: &dyn Fn() -> bool) {
        let mut since = None;
        while !until() && !self.failed.load(Ordering::Acquire) {
            let next = {
                let tasks = self.tasks.lock().unwrap_or_else(|e| e.into_inner());
                tasks.iter().find(|t| t.open(long)).cloned()
            };
            if let Some(t) = next {
                if let Err(e) = catch_unwind(AssertUnwindSafe(|| t.work(long, &|| self.nudge()))) {
                    self.panic.lock().unwrap_or_else(|e| e.into_inner()).get_or_insert(e);
                    self.failed.store(true, Ordering::Release);
                    self.wake.notify_all();
                }
                since = None;
                continue;
            }
            for _ in 0..64 {
                std::hint::spin_loop();
            }
            if since.get_or_insert_with(std::time::Instant::now).elapsed() < SPIN_TIME {
                continue;
            }
            let guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            self.sleepers.fetch_add(1, Ordering::Relaxed);
            // (longer with nothing to do at all)
            let idle = self.tasks.lock().unwrap_or_else(|e| e.into_inner()).is_empty();
            drop(self.wake.wait_timeout(guard, if idle { 20 * NAP } else { NAP }).unwrap_or_else(|e| e.into_inner()));
            self.sleepers.fetch_sub(1, Ordering::Relaxed);
            since = None;
        }
    }
}

/// Threads for tasks that depend on each other and begin at any time (pictures that refer to
/// pictures which are still being coded). A thread takes what the oldest task has to offer.
pub struct Flow {
    shared: Arc<FlowShared>,
    threads: Vec<JoinHandle<()>>,
}

impl Flow {
    /// A flow for `threads` threads in total: the calling one helps while it waits.
    pub fn new(threads: usize) -> std::io::Result<Flow> {
        let mut flow = Flow { shared: Default::default(), threads: Vec::new() };
        for i in 1..threads.max(2) {
            let sh = flow.shared.clone();
            let worker = move || sh.serve(true, &|| sh.shutdown.load(Ordering::Acquire));
            // The threads made so far end through `Drop` if a later one cannot start.
            flow.threads.push(std::thread::Builder::new().name(format!("fffh264-flow-{i}")).spawn(worker)?);
        }
        Ok(flow)
    }

    /// Threads that work, the calling one included.
    pub fn threads(&self) -> usize {
        self.threads.len() + 1
    }

    pub fn add(&self, t: Arc<dyn Task>) {
        self.shared.tasks.lock().unwrap_or_else(|e| e.into_inner()).push(t);
        self.shared.wake.notify_all();
    }

    /// Forget the oldest task, which is done.
    pub fn retire(&self) {
        self.shared.tasks.lock().unwrap_or_else(|e| e.into_inner()).remove(0);
    }

    /// Help until `done`. A panic in a task continues here.
    pub fn wait(&self, done: &dyn Fn() -> bool) {
        if done() {
            return;
        }
        self.shared.serve(false, done);
        if self.shared.failed.load(Ordering::Acquire) {
            match self.shared.panic.lock().unwrap_or_else(|e| e.into_inner()).take() {
                Some(e) => resume_unwind(e),
                None => panic!("an earlier picture failed"),
            }
        }
    }
}

impl Drop for Flow {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        self.shared.wake.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

/// The rows of a picture as [`wavefront`] runs them, with `follow` where `sections` is 2, for
/// threads that come and go.
pub struct Grid {
    w: usize,
    section: usize,
    rows: Vec<Row>,
    first: [AtomicUsize; 2],
    left: AtomicUsize,
}

/// A row must have this many macroblocks ready for a thread to come to its picture.
const COME: usize = 6;

impl Grid {
    pub fn new(w: usize, section: usize, sections: usize) -> Grid {
        let n = section * sections;
        Grid {
            w,
            section,
            rows: (0..n).map(|_| Row::default()).collect(),
            first: [AtomicUsize::new(0), AtomicUsize::new(section)],
            left: AtomicUsize::new(n),
        }
    }

    /// One past the last macroblock of row `y` that may run now. `may(y)`: does what is outside of
    /// the picture allow row `y`?
    fn ready(&self, y: usize, may: &impl Fn(usize) -> bool) -> usize {
        let (w, n) = (self.w, self.section);
        let done = |y: usize| self.rows[y].done.load(Ordering::Acquire);
        let mut most = w;
        if y >= n {
            if done(y - n) < w {
                return 0;
            }
            if y + 1 < 2 * n {
                let below = done(y + 1 - n);
                most = if below == w { w } else { below.saturating_sub(1) };
            }
        } else if !may(y) {
            return 0;
        }
        if y.is_multiple_of(n) {
            return most;
        }
        let above = done(y - 1);
        if above == w {
            most
        } else {
            most.min(above.saturating_sub(LAG - 1))
        }
    }

    fn find<T>(&self, may: &impl Fn(usize) -> bool, take: impl Fn(usize, &Row) -> Option<T>) -> Option<T> {
        // What others wait for comes first.
        for s in (0..self.rows.len() / self.section).rev() {
            let end = (s + 1) * self.section;
            let mut top = self.first[s].load(Ordering::Relaxed);
            while top < end && self.rows[top].done.load(Ordering::Acquire) == self.w {
                top += 1;
            }
            self.first[s].fetch_max(top, Ordering::Relaxed);
            for y in top..end {
                let row = &self.rows[y];
                let x0 = row.done.load(Ordering::Acquire);
                if x0 == self.w {
                    continue;
                }
                if !row.busy.load(Ordering::Relaxed) && self.ready(y, may) >= (x0 + COME).min(self.w) {
                    if let Some(t) = take(y, row) {
                        return Some(t);
                    }
                }
                if x0 == 0 {
                    // Nothing below a row that has not started can run.
                    break;
                }
            }
        }
        None
    }

    pub fn open(&self, may: impl Fn(usize) -> bool) -> bool {
        self.find(&may, |_, _| Some(())).is_some()
    }

    /// Call `f(x, y)` for the macroblocks that are ready, until there are none. Returns whether
    /// the last one of all was among them.
    pub fn work(&self, may: impl Fn(usize) -> bool, nudge: &dyn Fn(), mut f: impl FnMut(usize, usize)) -> bool {
        let mut last = false;
        while let Some(y) = self.find(&may, |y, row| (!row.busy.swap(true, Ordering::Acquire)).then_some(y)) {
            let row = &self.rows[y];
            // The row is this thread's: nobody else moves `done` now. (Another one may have finished
            // it since `find` looked at it, and has counted it then.)
            let mut x = row.done.load(Ordering::Acquire);
            let left = x < self.w;
            let mut lim = self.ready(y, &may);
            while x < lim {
                f(x, y);
                x += 1;
                if x == lim || x.is_multiple_of(STRIDE) {
                    row.done.store(x, Ordering::Release);
                    if x == lim {
                        lim = self.ready(y, &may);
                    }
                }
                if x.is_multiple_of(COME) {
                    nudge();
                }
            }
            row.busy.store(false, Ordering::Release);
            nudge();
            if left && x == self.w {
                last |= self.left.fetch_sub(1, Ordering::AcqRel) == 1;
            }
        }
        last
    }
}

/// How far a row stays behind the row above: the above-right neighbour must be done.
const LAG: usize = 2;

/// How long a worker without a row keeps looking before it goes to sleep. Work
/// normally turns up within a few macroblocks' time; when it does not, the rows are
/// with threads that lost their processors, and then sleeping is right: a thread that
/// merely yields goes to the back of the run queue on a busy machine, and one that
/// keeps spinning takes the processor from the threads it waits for.
const SPIN_TIME: std::time::Duration = std::time::Duration::from_micros(20);

/// The longest a sleeping worker stays asleep: wake-ups are not guaranteed (the
/// sleeper count is read without the lock), this bounds what a missed one costs.
const NAP: std::time::Duration = std::time::Duration::from_micros(300);

/// A row publishes its progress every so many macroblocks (and when its worker lets
/// go of it): the cache line that holds the counter then stops travelling between
/// processors all the time.
const STRIDE: usize = 2;

/// A worker only takes up a row that has this many macroblocks ready (less in narrow
/// pictures), so that it does not change rows after every macroblock. Not more: where the
/// costly macroblocks of a picture lie close together hardly any rows can run beside each other as it
/// is (8 took 8 % more time with four threads on a test pattern).
const RUN: usize = 2;

/// How many macroblocks a worker does before it gives its row up for reassignment.
const STRETCH: usize = 16;

/// Progress of one macroblock row. Aligned so that two rows never share a cache line.
#[derive(Default)]
#[repr(align(128))]
struct Row {
    /// Macroblocks done, as far as published.
    done: AtomicUsize,
    /// A worker is on the row.
    busy: AtomicBool,
}

struct Abort<'a>(&'a AtomicBool);

impl Drop for Abort<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.store(true, Ordering::Release);
        }
    }
}

/// Call `f(ctx, x, y)` for every macroblock of a grid `w` wide and `sections` times
/// `section` rows high such that `(x, y)` only runs after `(x - 1, y)` and, unless
/// `y` is the first row of a section, `(x + 1, y - 1)` (and everything before those)
/// are done: the sections are pictures that do not depend on each other. Every worker makes its own context with `init` and hands it to `done` at the
/// end; a context carries nothing from one call of `f` to the next that the result
/// depends on, because the rows change hands: a worker stays on a row for as long as
/// the row above allows and then takes the topmost row that has work, so a slow
/// processor (or a thread that lost its processor) holds up its stretch of a row and
/// not everything below it. Without a pool everything runs on the calling thread.
///
/// With `follow` the second section belongs to the first: `(x, y)` of it only runs after row
/// `y` and `(x + 1, y + 1)` of the first section.
///
/// The order of the calls differs between runs, the set of calls and what each of
/// them may observe do not.
pub fn wavefront<C>(
    pool: Option<&Pool>,
    w: usize,
    section: usize,
    sections: usize,
    follow: bool,
    window: usize,
    init: impl Fn() -> C + Sync,
    f: impl Fn(&mut C, usize, usize) + Sync,
    done: impl Fn(C) + Sync,
) {
    let h = section * sections;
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
    let run = (w / (workers + 1)).clamp(1, RUN);
    let stride = STRIDE.min(run);
    let rows: Vec<Row> = (0..h).map(|_| Row::default()).collect();
    let first = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let sleepers = AtomicUsize::new(0);
    let lock = Mutex::new(());
    let wake = Condvar::new();
    // One past the last macroblock of row `y` that may run now.
    let ready = |y: usize| -> usize {
        let mut most = w;
        if follow && y / section == 1 {
            let done = |y: usize| rows[y].done.load(Ordering::Acquire);
            if done(y - section) < w {
                return 0;
            }
            if y + 1 < 2 * section {
                let below = done(y + 1 - section);
                most = if below == w { w } else { below.saturating_sub(1) };
            }
        }
        if y.is_multiple_of(section) {
            return most;
        }
        if y % section >= window && rows[y - window].done.load(Ordering::Acquire) < w {
            return 0;
        }
        let above = rows[y - 1].done.load(Ordering::Acquire);
        if above == w {
            most
        } else {
            most.min(above.saturating_sub(LAG - 1))
        }
    };
    let nudge = || {
        if sleepers.load(Ordering::Relaxed) > 0 {
            wake.notify_one();
        }
    };
    let work = || {
        let _guard = Abort(&failed);
        let mut c = init();
        let mut looks = 0u32;
        let mut since = None;
        loop {
            let mut top = first.load(Ordering::Relaxed);
            while top < h && rows[top].done.load(Ordering::Acquire) == w {
                top += 1;
            }
            if top >= h {
                break;
            }
            first.fetch_max(top, Ordering::Relaxed);
            let mut ran = false;
            let mut skip = 0;
            for y in top..h {
                if y < skip {
                    continue;
                }
                let row = &rows[y];
                let x0 = row.done.load(Ordering::Acquire);
                if x0 == w {
                    continue;
                }
                // The topmost unfinished row always qualifies once nobody is on it.
                if ready(y) < (x0 + run).min(w) || row.busy.swap(true, Ordering::Acquire) {
                    if x0 == 0 {
                        // Nothing below a row that has not started can run, up to
                        // the next section.
                        skip = (y / section + 1) * section;
                    }
                    continue;
                }
                // The row is this worker's: nobody else moves `done` now.
                let mut x = row.done.load(Ordering::Acquire);
                // After a stretch the worker looks again from the top: a row is not
                // tied to a slow processor for longer than that.
                let end = (x + STRETCH).min(w);
                let mut lim = ready(y).min(end);
                while x < lim {
                    f(&mut c, x, y);
                    x += 1;
                    if x == lim {
                        row.done.store(x, Ordering::Release);
                        nudge();
                        lim = ready(y).min(end);
                    } else if x.is_multiple_of(stride) {
                        row.done.store(x, Ordering::Release);
                        nudge();
                    }
                }
                row.busy.store(false, Ordering::Release);
                nudge();
                ran = true;
                break;
            }
            if ran {
                looks = 0;
                since = None;
                continue;
            }
            if failed.load(Ordering::Acquire) {
                return;
            }
            looks += 1;
            if !looks.is_multiple_of(16) {
                std::hint::spin_loop();
                continue;
            }
            let start = *since.get_or_insert_with(std::time::Instant::now);
            if start.elapsed() < SPIN_TIME {
                continue;
            }
            let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            sleepers.fetch_add(1, Ordering::Relaxed);
            drop(wake.wait_timeout(guard, NAP).unwrap_or_else(|e| e.into_inner()));
            sleepers.fetch_sub(1, Ordering::Relaxed);
            since = None;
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
    fn a_stage_returns_results_in_order() {
        let mut stage = Stage::new("test", 3).unwrap();
        for i in 0..20u64 {
            stage.submit(move || {
                std::thread::sleep(std::time::Duration::from_micros(200 * ((20 - i) % 4)));
                i * i
            });
        }
        for i in 0..20u64 {
            assert_eq!(stage.collect(), i * i);
        }
        stage.submit(|| panic!("boom"));
        assert!(catch_unwind(AssertUnwindSafe(|| stage.collect())).is_err());
        stage.submit(|| 7);
        assert_eq!(stage.collect(), 7);
    }

    #[test]
    fn wavefront_respects_dependencies() {
        let pool = Pool::new(4).unwrap();
        for round in 0..50 {
            let (w, h) = (13 + round % 5, 9 + round % 3);
            let window = [usize::MAX, 3, 1][round % 3];
            let (sections, follow) = [(1, false), (2, true), (4, true), (3, false)][round % 4];
            let seen = Mutex::new(vec![false; w * h * sections]);
            let contexts = AtomicUsize::new(0);
            wavefront(
                Some(&pool),
                w,
                h,
                sections,
                follow,
                window,
                || 0usize,
                |n, x, y| {
                    let mut s = seen.lock().unwrap();
                    assert!(x == 0 || s[y * w + x - 1]);
                    assert!(y % h == 0 || s[(y - 1) * w + (x + 1).min(w - 1)]);
                    assert!(y % h < window || s[(y - window) * w..][..w].iter().all(|&d| d));
                    if follow && y / h == 1 {
                        assert!(s[(y - h) * w..][..w].iter().all(|&d| d));
                        assert!(y % h == h - 1 || s[(y + 1 - h) * w + (x + 1).min(w - 1)]);
                    }
                    assert!(!s[y * w + x], "({x}, {y}) ran twice");
                    s[y * w + x] = true;
                    *n += 1;
                },
                |n| {
                    contexts.fetch_add(n, Ordering::Relaxed);
                },
            );
            assert!(seen.lock().unwrap().iter().all(|&v| v));
            assert_eq!(contexts.load(Ordering::Relaxed), w * h * sections, "every context is handed back");
        }
    }

    /// A picture of a flow: every one refers to the one before it, `REACH` rows down.
    struct Layer {
        grid: Grid,
        seen: Vec<AtomicBool>,
        /// Rows that went through the second section.
        ready: AtomicUsize,
        before: Option<Arc<Layer>>,
        size: (usize, usize),
        long: AtomicUsize,
    }

    const REACH: usize = 3;

    impl Layer {
        fn may(&self, y: usize) -> bool {
            let rows = (y + 1 + REACH).min(self.size.1);
            self.before.as_ref().is_none_or(|b| b.ready.load(Ordering::Acquire) >= rows)
        }
    }

    impl Task for Layer {
        fn open(&self, long: bool) -> bool {
            self.grid.open(|y| self.may(y)) || long && self.long.load(Ordering::Acquire) == 1
        }

        fn work(&self, long: bool, nudge: &dyn Fn()) {
            let (w, h) = self.size;
            let seen = |x: usize, y: usize| self.seen[y * w + x].load(Ordering::Acquire);
            let last = self.grid.work(
                |y| self.may(y),
                nudge,
                |x, y| {
                    assert!(x == 0 || seen(x - 1, y));
                    assert!(y % h == 0 || seen((x + 1).min(w - 1), y - 1));
                    if y >= h {
                        assert!(seen(w - 1, y - h) && (y + 1 == 2 * h || seen((x + 1).min(w - 1), y + 1 - h)));
                    } else {
                        assert!(self.may(y));
                    }
                    assert!(!self.seen[y * w + x].swap(true, Ordering::AcqRel), "({x}, {y}) ran twice");
                    if y >= h && x + 1 == w {
                        assert_eq!(self.ready.swap(y - h + 1, Ordering::AcqRel), y - h, "rows end in order");
                    }
                },
            );
            if last {
                self.long.store(1, Ordering::Release);
            }
            if long && self.long.compare_exchange(1, 2, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
                assert!(self.seen.iter().all(|s| s.load(Ordering::Acquire)));
                self.long.store(3, Ordering::Release);
            }
        }
    }

    #[test]
    fn a_flow_respects_dependencies() {
        for round in 0..100 {
            let flow = Flow::new(3 + round % 6).unwrap();
            let size = (3 + round % 13, 8 + round % 5);
            let mut under_way: std::collections::VecDeque<Arc<Layer>> = Default::default();
            for _ in 0..30 {
                let layer = Arc::new(Layer {
                    grid: Grid::new(size.0, size.1, 2),
                    seen: (0..size.0 * size.1 * 2).map(|_| AtomicBool::new(false)).collect(),
                    ready: AtomicUsize::new(0),
                    before: under_way.back().cloned(),
                    size,
                    long: AtomicUsize::new(0),
                });
                flow.add(layer.clone());
                under_way.push_back(layer);
                if under_way.len() > 5 {
                    let first = under_way.pop_front().unwrap();
                    flow.wait(&|| first.long.load(Ordering::Acquire) == 3);
                    flow.retire();
                }
            }
            // (The rest is dropped with the flow, wherever it is.)
        }
    }

    #[test]
    fn a_panic_in_a_flow_reaches_the_caller() {
        struct Bad;
        impl Task for Bad {
            fn open(&self, _: bool) -> bool {
                true
            }
            fn work(&self, _: bool, _: &dyn Fn()) {
                panic!("boom")
            }
        }
        let flow = Flow::new(3).unwrap();
        flow.add(Arc::new(Bad));
        assert!(catch_unwind(AssertUnwindSafe(|| flow.wait(&|| false))).is_err());
        assert!(catch_unwind(AssertUnwindSafe(|| flow.wait(&|| false))).is_err());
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
            wavefront(
                Some(&pool),
                8,
                8,
                1,
                false,
                usize::MAX,
                || (),
                |_, x, y| assert!((x, y) != (5, 5), "boom"),
                |_| (),
            )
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
