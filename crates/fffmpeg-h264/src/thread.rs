//! Frame threading: one job per picture, run by a pool of worker threads.
//!
//! The decoder thread parses headers, manages the reference pictures and hands every
//! slice to the job of its picture. A worker decodes all slices of one picture. It may
//! predict from pictures that other workers are still decoding: each picture publishes
//! how many rows are final and readers wait for the rows they need (see
//! [`crate::pic::PicBuf`]). A picture only depends on pictures that precede it in
//! decoding order, and every job publishes completion on all paths (errors and panics
//! included), so the waits always end.
//!
//! The two fields of a frame are two pictures with a job each, decoding into the same
//! storage; the second field may predict from the first one like from any other
//! picture.
use crate::ctx::{alloc_frame_planes, copy_planes, finish_frame_planes, Ctx, PicStart, PICT_FRAME};
use crate::dsp::Dsp;
use crate::pic::{PicBuf, DONE};
use crate::slice::SliceTask;
use fffmpeg_core::{Error, Plane};
use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

struct JobQueue {
    /// The picture to decode into; taken by the worker and released before the job is
    /// reported as done, so that the decoder thread can recycle it. `None`: the picture
    /// is decoded straight into its output planes.
    pic: Option<Arc<PicBuf>>,
    slices: VecDeque<SliceTask>,
    /// No more slices will be added.
    closed: bool,
    /// The worker has stopped taking slices.
    finished: bool,
}

/// The decoding of one picture.
pub struct Job {
    queue: Mutex<JobQueue>,
    cond: Condvar,
    mb_w: usize,
    mb_h: usize,
    start: PicStart,
    /// The finished picture becomes an output frame (for a field: the frame it
    /// completes).
    want_frame: bool,
    crop: [usize; 4],
    dsp: Dsp,
    /// Test aid, see `H264Decoder::set_poison`.
    poison: bool,
    /// Set under the pool lock when the job has ended.
    done: AtomicBool,
    /// The picture has been decoded to its end: it can be shown.
    frame_ready: AtomicBool,
    /// For a picture without a buffer (`pic` is `None`). Before the job runs: empty
    /// planes with room for the output frame, the decoding target. Afterwards: the
    /// output frame, if one is wanted.
    planes: Mutex<Option<Vec<Plane>>>,
}

impl Job {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        pic: Option<Arc<PicBuf>>,
        mb_w: usize,
        mb_h: usize,
        start: PicStart,
        want_frame: bool,
        planes: Option<Vec<Plane>>,
        crop: [usize; 4],
        dsp: Dsp,
        poison: bool,
    ) -> Job {
        Job {
            queue: Mutex::new(JobQueue { pic, slices: VecDeque::new(), closed: false, finished: false }),
            cond: Condvar::new(),
            mb_w,
            mb_h,
            start,
            want_frame,
            crop,
            dsp,
            poison,
            done: AtomicBool::new(false),
            frame_ready: AtomicBool::new(false),
            planes: Mutex::new(planes),
        }
    }

    /// Add a slice of the picture. Slices arriving after the worker has finished the
    /// picture are dropped.
    pub fn push_slice(&self, task: SliceTask) {
        let mut q = lock(&self.queue);
        if q.finished || q.closed {
            return;
        }
        q.slices.push_back(task);
        drop(q);
        self.cond.notify_one();
    }

    /// The picture has no more slices.
    pub fn close(&self) {
        lock(&self.queue).closed = true;
        self.cond.notify_one();
    }

    pub fn is_done(&self) -> bool {
        self.done.load(Ordering::Acquire)
    }

    /// The job has ended and its picture can be shown (it was not cut short).
    pub fn frame_ready(&self) -> bool {
        self.frame_ready.load(Ordering::Acquire)
    }

    /// The output planes of a finished job (once), if it was given planes.
    pub fn take_planes(&self) -> Option<Vec<Plane>> {
        lock(&self.planes).take()
    }

    fn next_slice(&self) -> Option<SliceTask> {
        let mut q = lock(&self.queue);
        loop {
            if let Some(t) = q.slices.pop_front() {
                return Some(t);
            }
            if q.closed {
                return None;
            }
            q = self.cond.wait(q).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// The copy of a decoded picture out of its buffer into output planes, made by a
/// worker shortly before the picture is output (see `H264Decoder::start_copies`).
pub struct CopyTask {
    /// The picture and its cropping; released before the task is reported as done.
    source: Mutex<Option<(Arc<PicBuf>, [usize; 4])>>,
    planes: Mutex<Option<Vec<Plane>>>,
    /// Set under the pool lock when the task has ended.
    done: AtomicBool,
}

impl CopyTask {
    pub fn is_done(&self) -> bool {
        self.done.load(Ordering::Acquire)
    }

    /// The output planes (once); `None` if the copy could not be made.
    pub fn take_planes(&self) -> Option<Vec<Plane>> {
        lock(&self.planes).take()
    }
}

/// Marks a copy as ended when dropped, whatever happened to it.
struct FinishCopy<'a> {
    shared: &'a Shared,
    task: &'a CopyTask,
}

impl Drop for FinishCopy<'_> {
    fn drop(&mut self) {
        // The decoder thread must see the picture as released when the task is done.
        *lock(&self.task.source) = None;
        let mut s = lock(&self.shared.state);
        self.task.done.store(true, Ordering::Release);
        s.in_flight -= 1;
        drop(s);
        self.shared.done.notify_all();
    }
}

fn run_copy(shared: &Shared, task: &CopyTask) {
    let _fin = FinishCopy { shared, task };
    let source = lock(&task.source).take();
    if let Some((buf, crop)) = source {
        let mut planes = alloc_frame_planes(buf.mb_w, buf.mb_h);
        copy_planes(&buf, crop, &mut planes, true);
        *lock(&task.planes) = Some(planes);
    }
}

enum Work {
    Decode(Arc<Job>),
    Copy(Arc<CopyTask>),
}

struct PoolState {
    jobs: VecDeque<Arc<Job>>,
    /// Copies are short and what the output waits for: they go before the jobs.
    copies: VecDeque<Arc<CopyTask>>,
    /// Jobs and copies submitted and not yet done.
    in_flight: usize,
    shutdown: bool,
    /// The first error reported by a job since the last query.
    error: Option<Error>,
}

struct Shared {
    state: Mutex<PoolState>,
    work: Condvar,
    done: Condvar,
    /// Jobs skip their remaining work (reset and shutdown).
    abort: AtomicBool,
}

/// Marks a job as ended when dropped, whatever happened to it.
struct Finish<'a> {
    shared: &'a Shared,
    job: &'a Job,
    pic: Option<Arc<PicBuf>>,
    error: Option<Error>,
}

impl Drop for Finish<'_> {
    fn drop(&mut self) {
        // Wake everything that waits for rows of this picture.
        if let Some(pic) = &self.pic {
            match self.job.start.structure {
                PICT_FRAME => pic.publish(DONE),
                s => pic.publish_field(s as usize - 1, DONE),
            }
        }
        // Release the reference pictures held by unprocessed slices, and the picture.
        let leftover = {
            let mut q = lock(&self.job.queue);
            q.finished = true;
            std::mem::take(&mut q.slices)
        };
        drop(leftover);
        self.pic = None;
        let mut s = lock(&self.shared.state);
        self.job.done.store(true, Ordering::Release);
        s.in_flight -= 1;
        if s.error.is_none() {
            s.error = self.error.take();
        }
        drop(s);
        self.shared.done.notify_all();
    }
}

fn run_job(ctx: &mut Ctx, shared: &Shared, job: &Job) {
    // `fin` holds this thread's only reference to the picture: when the job is reported
    // as done, the decoder thread must already see the picture as released.
    let mut fin = Finish { shared, job, pic: lock(&job.queue).pic.take(), error: None };
    fin.error = decode_picture(ctx, shared, job, fin.pic.as_deref());
}

/// Decode all slices of the job's picture; returns the first error.
fn decode_picture(ctx: &mut Ctx, shared: &Shared, job: &Job, pic: Option<&PicBuf>) -> Option<Error> {
    let mut error = None;
    ctx.dsp = job.dsp;
    ctx.poison = job.poison;
    let mut planes = lock(&job.planes).take();
    match (pic, &mut planes) {
        (Some(pic), _) => ctx.begin_picture(pic, &job.start),
        (None, Some(planes)) => ctx.begin_frame(planes, job.mb_w, job.mb_h, &job.start),
        (None, None) => return None,
    }
    while let Some(task) = job.next_slice() {
        if shared.abort.load(Ordering::Relaxed) {
            break;
        }
        if let Err(e) = ctx.run_slice(&task) {
            error.get_or_insert(e);
        }
        // Releases the reference pictures of the slice.
        drop(task);
        if ctx.picture_complete() {
            break;
        }
    }
    if shared.abort.load(Ordering::Relaxed) {
        ctx.abandon_picture();
        return error;
    }
    ctx.end_picture();
    if job.want_frame {
        match (pic, planes) {
            // Copied from the buffer when the frame is about to be output.
            (Some(pic), _) => {
                if job.start.structure != PICT_FRAME {
                    // The other field was started before this one; its job always ends.
                    pic.wait_field(2 - job.start.structure as usize, DONE);
                }
            }
            (None, Some(mut planes)) => {
                // SAFETY: `end_picture` has returned for the picture decoded into `planes`.
                unsafe { finish_frame_planes(&mut planes, job.mb_h, job.crop) };
                *lock(&job.planes) = Some(planes);
            }
            (None, None) => return error,
        }
        job.frame_ready.store(true, Ordering::Release);
    }
    error
}

fn worker(shared: Arc<Shared>) {
    let mut ctx = Box::new(Ctx::new(Dsp::scalar()));
    loop {
        let work = {
            let mut s = lock(&shared.state);
            loop {
                if let Some(c) = s.copies.pop_front() {
                    break Work::Copy(c);
                }
                // Queued jobs are run even during shutdown: other jobs may wait for them.
                if let Some(j) = s.jobs.pop_front() {
                    break Work::Decode(j);
                }
                if s.shutdown {
                    return;
                }
                s = shared.work.wait(s).unwrap_or_else(|e| e.into_inner());
            }
        };
        let job = match work {
            Work::Decode(job) => job,
            Work::Copy(task) => {
                // A copy that fails leaves no planes: that picture is lost.
                let _ = catch_unwind(AssertUnwindSafe(|| run_copy(&shared, &task)));
                continue;
            }
        };
        let run = catch_unwind(AssertUnwindSafe(|| run_job(&mut ctx, &shared, &job)));
        if run.is_err() {
            // The context may be in any state: start from a fresh one.
            *ctx = Ctx::new(Dsp::scalar());
            let mut s = lock(&shared.state);
            if s.error.is_none() {
                s.error = Some(Error::invalid("H.264: internal error while decoding a picture"));
            }
        }
    }
}

/// The worker threads of one decoder.
pub struct Pool {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
    size: usize,
}

impl Pool {
    pub fn new(size: usize) -> Pool {
        let shared = Arc::new(Shared {
            state: Mutex::new(PoolState {
                jobs: VecDeque::new(),
                copies: VecDeque::new(),
                in_flight: 0,
                shutdown: false,
                error: None,
            }),
            work: Condvar::new(),
            done: Condvar::new(),
            abort: AtomicBool::new(false),
        });
        let mut threads = Vec::with_capacity(size);
        for i in 0..size {
            let s = shared.clone();
            let t = std::thread::Builder::new().name(format!("h264-{i}")).spawn(move || worker(s));
            match t {
                Ok(t) => threads.push(t),
                Err(_) => break,
            }
        }
        let size = threads.len();
        Pool { shared, threads, size }
    }

    /// Number of worker threads that could be started.
    pub fn size(&self) -> usize {
        self.size
    }

    /// Queue a job; blocks while as many jobs as there are workers are unfinished.
    pub fn submit(&self, job: Arc<Job>) {
        let mut s = lock(&self.shared.state);
        while s.in_flight >= self.size {
            s = self.shared.done.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        s.in_flight += 1;
        s.jobs.push_back(job);
        drop(s);
        self.shared.work.notify_one();
    }

    /// Have a worker copy the picture in `buf` into output planes. Does not block.
    pub fn submit_copy(&self, buf: Arc<PicBuf>, crop: [usize; 4]) -> Arc<CopyTask> {
        let task = Arc::new(CopyTask {
            source: Mutex::new(Some((buf, crop))),
            planes: Mutex::new(None),
            done: AtomicBool::new(false),
        });
        let mut s = lock(&self.shared.state);
        s.in_flight += 1;
        s.copies.push_back(task.clone());
        drop(s);
        self.shared.work.notify_one();
        task
    }

    /// Block until `task` has ended.
    pub fn wait_copy(&self, task: &CopyTask) {
        let mut s = lock(&self.shared.state);
        while !task.is_done() {
            s = self.shared.done.wait(s).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Block until `job` has ended.
    pub fn wait_job(&self, job: &Job) {
        let mut s = lock(&self.shared.state);
        while !job.is_done() {
            s = self.shared.done.wait(s).unwrap_or_else(|e| e.into_inner());
        }
    }

    /// Block until one more job has ended; `false` when none is running.
    pub fn wait_any(&self) -> bool {
        let s = lock(&self.shared.state);
        if s.in_flight == 0 {
            return false;
        }
        let n = s.in_flight;
        let _s = self.shared.done.wait_while(s, |s| s.in_flight >= n).unwrap_or_else(|e| e.into_inner());
        true
    }

    /// Make all unfinished jobs end as soon as possible and wait for them. Jobs that
    /// are still open must have been closed.
    pub fn cancel_all(&self) {
        self.shared.abort.store(true, Ordering::Relaxed);
        let s = lock(&self.shared.state);
        let mut s = self.shared.done.wait_while(s, |s| s.in_flight > 0).unwrap_or_else(|e| e.into_inner());
        s.error = None;
        drop(s);
        self.shared.abort.store(false, Ordering::Relaxed);
    }

    /// The first error reported by a job since the last call.
    pub fn take_error(&self) -> Option<Error> {
        lock(&self.shared.state).error.take()
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.abort.store(true, Ordering::Relaxed);
        lock(&self.shared.state).shutdown = true;
        self.shared.work.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}
