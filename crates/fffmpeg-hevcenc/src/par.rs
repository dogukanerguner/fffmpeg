//! Threads for pictures that depend on each other, and the wavefront within a picture.
use std::panic::{catch_unwind, resume_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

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
    /// The most urgent first: that is the order in which the threads look for work.
    tasks: Mutex<Vec<(i64, Arc<dyn Task>)>>,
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
                tasks.iter().find(|t| t.1.open(long)).map(|t| t.1.clone())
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
/// pictures which are still being coded). A thread takes what the most urgent task has to offer.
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
            flow.threads.push(std::thread::Builder::new().name(format!("fffh265-{i}")).spawn(worker)?);
        }
        Ok(flow)
    }

    /// Threads that work, the calling one included.
    pub fn threads(&self) -> usize {
        self.threads.len() + 1
    }

    /// `rank`: the lowest goes first.
    pub fn add(&self, t: Arc<dyn Task>, rank: i64) {
        let mut tasks = self.shared.tasks.lock().unwrap_or_else(|e| e.into_inner());
        let at = tasks.partition_point(|t| t.0 <= rank);
        tasks.insert(at, (rank, t));
        drop(tasks);
        self.shared.wake.notify_all();
    }

    /// Forget the task of this rank, which is done.
    pub fn retire(&self, rank: i64) {
        self.shared.tasks.lock().unwrap_or_else(|e| e.into_inner()).retain(|t| t.0 != rank);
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

/// The threads for what goes on beside the coding of pictures: the look-ahead and the filter for noise.
/// As many as there are processors would take them from the threads that code: with a third of that the encoder
/// took 0.4 to 2.3 % fewer cycles in nine of ten cases (five clips, `ultrafast` to `medium`) and 3 % more in one.
fn crew() -> Option<&'static rayon::ThreadPool> {
    static CREW: std::sync::OnceLock<Option<rayon::ThreadPool>> = std::sync::OnceLock::new();
    CREW.get_or_init(|| {
        let n = std::thread::available_parallelism().map_or(1, |n| n.get()).div_ceil(3);
        rayon::ThreadPoolBuilder::new().num_threads(n).thread_name(|i| format!("fffh265-beside-{i}")).build().ok()
    })
    .as_ref()
}

/// Runs `f`; what is parallel in it, by those threads.
pub fn beside<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    match crew() {
        Some(c) => c.install(f),
        None => f(),
    }
}

/// Runs `f` on one of them, some time.
pub fn spawn(f: impl FnOnce() + Send + 'static) {
    match crew() {
        Some(c) => c.spawn(f),
        None => rayon::spawn(f),
    }
}

/// How long a worker without a row keeps looking before it goes to sleep. Work
/// normally turns up within a few macroblocks' time; when it does not, the rows are
/// with threads that lost their processors, and then sleeping is right: a thread that
/// merely yields goes to the back of the run queue on a busy machine, and one that
/// keeps spinning takes the processor from the threads it waits for.
const SPIN_TIME: std::time::Duration = std::time::Duration::from_micros(20);

/// The longest a sleeping worker stays asleep: wake-ups are not guaranteed (the
/// sleeper count is read without the lock), this bounds what a missed one costs.
const NAP: std::time::Duration = std::time::Duration::from_micros(300);

/// Progress of a row of tree blocks. Aligned so that two rows never share a cache line.
#[derive(Default)]
#[repr(align(128))]
struct Row {
    done: AtomicUsize,
    /// A thread is on the row.
    busy: AtomicBool,
}

/// The rows of a picture: a tree block runs after the one to its left and the one to the upper right.
pub struct Wave {
    pub w: usize,
    rows: Vec<Row>,
    first: AtomicUsize,
}

impl Wave {
    pub fn new(w: usize, h: usize) -> Wave {
        Wave { w, rows: (0..h).map(|_| Row::default()).collect(), first: AtomicUsize::new(0) }
    }

    pub fn complete(&self, y: usize) -> bool {
        self.rows[y].done.load(Ordering::Acquire) == self.w
    }

    /// One past the last block of row `y` that may run now. `may(y)`: does what is outside of the picture
    /// allow the row?
    fn ready(&self, y: usize, may: &impl Fn(usize) -> bool) -> usize {
        if !may(y) {
            return 0;
        }
        if y == 0 || self.complete(y - 1) {
            return self.w;
        }
        self.rows[y - 1].done.load(Ordering::Acquire).saturating_sub(1)
    }

    fn find<T>(&self, may: &impl Fn(usize) -> bool, take: impl Fn(usize, &Row) -> Option<T>) -> Option<T> {
        let mut top = self.first.load(Ordering::Relaxed);
        while top < self.rows.len() && self.complete(top) {
            top += 1;
        }
        self.first.fetch_max(top, Ordering::Relaxed);
        for y in top..self.rows.len() {
            let row = &self.rows[y];
            let x = row.done.load(Ordering::Acquire);
            if x < self.w && !row.busy.load(Ordering::Relaxed) && self.ready(y, may) > x {
                if let Some(t) = take(y, row) {
                    return Some(t);
                }
            }
            if x == 0 {
                // nothing below a row that has not started can run
                break;
            }
        }
        None
    }

    pub fn open(&self, may: impl Fn(usize) -> bool) -> bool {
        self.find(&may, |_, _| Some(())).is_some()
    }

    /// Calls `f(x, y)` for the blocks of one row that are ready. Returns whether there were any.
    pub fn work(&self, may: impl Fn(usize) -> bool, nudge: &dyn Fn(), mut f: impl FnMut(usize, usize)) -> bool {
        let Some(y) = self.find(&may, |y, row| (!row.busy.swap(true, Ordering::Acquire)).then_some(y)) else {
            return false;
        };
        let row = &self.rows[y];
        // the row is this thread's: nobody else moves `done` now
        let mut x = row.done.load(Ordering::Acquire);
        while x < self.ready(y, &may) {
            f(x, y);
            x += 1;
            row.done.store(x, Ordering::Release);
            nudge();
        }
        row.busy.store(false, Ordering::Release);
        true
    }
}
