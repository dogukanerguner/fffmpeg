//! The decoding of one picture as a job, and the worker threads that run several at a time.
//!
//! The decoder thread parses the headers and manages the reference pictures; a job has all
//! slices of its picture. It may predict from pictures other jobs are still decoding: every
//! picture publishes which rows are final, and readers wait for those they need. Jobs are
//! started in decoding order, a picture depends on earlier ones only, and a job publishes the
//! end of its picture whatever happens to it, so all waits end.
use crate::cabac::SliceData;
use crate::ctu::{Info, Reference, Scratch, SliceDecoder, SliceInput};
use crate::decoder::Md5;
use crate::filter::Filter;
use crate::pic::{Motion, Picture, Pixel, Samples, Shared, DONE};
use crate::ps::{Layout, Pps, Sps};
use crate::slice::SliceHeader;
use fffmpeg_core::{Error, Result};
use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;

pub struct Slice {
    pub header: Arc<SliceHeader>,
    pub refs: [Vec<Reference>; 2],
    pub data: SliceData,
}

/// Pictures whose hash was right, and wrong.
#[derive(Default)]
pub struct Checked {
    pub right: AtomicUsize,
    pub wrong: AtomicUsize,
}

pub struct Job {
    pub sps: Arc<Sps>,
    pub pps: Arc<Pps>,
    pub layout: Arc<Layout>,
    pub pic: Arc<Picture>,
    pub poc: i32,
    pub slices: Vec<Slice>,
    /// Where missing blocks are taken from.
    pub substitute: Option<Arc<Picture>>,
    /// The hash of the picture by the stream, how to compare it and where to count.
    pub hash: Option<(u8, Vec<u8>, Md5, Arc<Checked>)>,
}

fn invalid(what: &str) -> Error {
    Error::invalid(format!("hevc: {what}"))
}

/// The buffers of a thread that decodes pictures.
#[derive(Default)]
pub struct Worker {
    info: Option<Info>,
    eight: Option<Box<Scratch<u8>>>,
    high: Option<Box<Scratch<u16>>>,
}

/// Publishes the end of a picture when dropped.
struct Finish<'a>(&'a Picture);

impl Drop for Finish<'_> {
    fn drop(&mut self) {
        self.0.publish(DONE);
    }
}

impl Worker {
    pub fn run(&mut self, job: &Job, abort: &AtomicBool) -> Result<()> {
        let finish = Finish(&job.pic);
        let mut info = self.info.take().filter(|i| i.fits(&job.sps)).unwrap_or_else(|| Info::new(&job.sps));
        info.reset();
        let r = match &job.pic.samples {
            Samples::Eight(p) => {
                let s = self.eight.get_or_insert_with(|| Box::new(Scratch::new()));
                decode(job, p, &mut info, s, abort, |s| match s {
                    Samples::Eight(p) => Some(p),
                    _ => None,
                })
            }
            Samples::High(p) => {
                let s = self.high.get_or_insert_with(|| Box::new(Scratch::new()));
                decode(job, p, &mut info, s, abort, |s| match s {
                    Samples::High(p) => Some(p),
                    _ => None,
                })
            }
        };
        self.info = Some(info);
        drop(finish);
        if let Some((method, want, md5, checked)) = &job.hash {
            let good = job.pic.hash(*method, &job.sps, *md5).is_some_and(|h| want.starts_with(&h));
            if good { &checked.right } else { &checked.wrong }.fetch_add(1, Ordering::Relaxed);
        }
        r
    }
}

fn decode<P: Pixel>(
    job: &Job,
    planes: &[Shared<P>; 3],
    info: &mut Info,
    scratch: &mut Scratch<P>,
    abort: &AtomicBool,
    of: impl Fn(&Samples) -> Option<&[Shared<P>; 3]>,
) -> Result<()> {
    let mut result = Ok(());
    scratch.lines.restart(&job.sps);
    for slice in &job.slices {
        if abort.load(Ordering::Relaxed) {
            return Ok(());
        }
        let mut ref_planes = [Vec::new(), Vec::new()];
        for (l, out) in ref_planes.iter_mut().enumerate() {
            for r in &slice.refs[l] {
                out.push(of(&r.pic.samples).ok_or_else(|| invalid("reference picture of another kind"))?);
            }
        }
        info.headers.push(slice.header.clone());
        let input = SliceInput {
            sps: &job.sps,
            pps: &job.pps,
            layout: &job.layout,
            header: &slice.header,
            refs: &slice.refs,
            poc: job.poc,
        };
        let r = SliceDecoder::new(&input, &slice.data, ref_planes, &job.pic, planes, info, scratch).run();
        result = result.and(r);
    }
    if info.done < job.layout.ts_to_rs.len() {
        result = result.and(Err(invalid("parts of a picture are missing")));
        let from = job.substitute.as_ref().and_then(|p| {
            p.wait(DONE);
            of(&p.samples)
        });
        for ctb in 0..job.layout.ts_to_rs.len() {
            if info.slice_addr[ctb] == u32::MAX {
                substitute(job, planes, info, from, ctb);
            }
        }
        for row in info.rows..job.sps.ctb_h {
            let (sps, pps, layout) = (&*job.sps, &*job.pps, &*job.layout);
            Filter { sps, pps, layout, info, pic: &job.pic }.row_done(planes, row, &mut scratch.lines);
        }
    }
    result
}

/// Fill in a coding tree block that is missing with the one of another picture, or grey.
fn substitute<P: Pixel>(
    job: &Job,
    planes: &[Shared<P>; 3],
    info: &mut Info,
    from: Option<&[Shared<P>; 3]>,
    ctb: usize,
) {
    let s = &*job.sps;
    let (cx, cy) = (ctb % s.ctb_w, ctb / s.ctb_w);
    for c in 0..s.planes() {
        let (across, down) = s.sub(c);
        let (w, h) = job.pic.size[c];
        let (x0, x1) = (cx << (s.log2_ctb - across), ((cx + 1) << (s.log2_ctb - across)).min(w));
        let log2 = s.log2_ctb - down;
        let depth = if c == 0 { s.bit_depth_luma } else { s.bit_depth_chroma };
        for y in cy << log2..((cy + 1) << log2).min(h) {
            // SAFETY: this row of blocks was not complete and so is not published; the other
            // picture is finished.
            unsafe {
                let to = planes[c].get_mut(y * w + x0..y * w + x1);
                match from {
                    Some(p) => to.copy_from_slice(p[c].get(y * w + x0..y * w + x1)),
                    None => to.fill(P::new(1 << (depth - 1))),
                }
            }
        }
    }
    info.forget(s, cx, cy);
    let units = s.width / 4;
    let shift = s.log2_ctb - 2;
    for y in cy << shift..((cy + 1) << shift).min(s.height / 4) {
        let row = y * units + (cx << shift)..y * units + ((cx + 1) << shift).min(units);
        // SAFETY: as above.
        unsafe { job.pic.motion.get_mut(row) }.fill(Motion::NONE);
    }
    // SAFETY: as above.
    unsafe { job.pic.slice_of.get_mut(ctb..ctb + 1)[0] = 0 };
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

struct State {
    jobs: VecDeque<Job>,
    /// Jobs that have not ended.
    open: usize,
    shutdown: bool,
    /// The first error since the last query.
    error: Option<Error>,
}

struct Common {
    state: Mutex<State>,
    work: Condvar,
    done: Condvar,
    /// Jobs skip what is left of their work.
    abort: AtomicBool,
}

/// The worker threads of a decoder.
pub struct Pool {
    common: Arc<Common>,
    threads: Vec<JoinHandle<()>>,
}

fn work(common: &Common) {
    let mut worker = Worker::default();
    loop {
        let job = {
            let mut s = lock(&common.state);
            loop {
                // (also during shutdown: other jobs may wait for this one)
                if let Some(j) = s.jobs.pop_front() {
                    break j;
                }
                if s.shutdown {
                    return;
                }
                s = common.work.wait(s).unwrap_or_else(|e| e.into_inner());
            }
        };
        let r = catch_unwind(AssertUnwindSafe(|| worker.run(&job, &common.abort))).unwrap_or_else(|_| {
            worker = Worker::default();
            Err(invalid("internal error while decoding a picture"))
        });
        // let go of the pictures before the job counts as done
        drop(job);
        let mut s = lock(&common.state);
        s.open -= 1;
        if let Err(e) = r {
            s.error.get_or_insert(e);
        }
        drop(s);
        common.done.notify_all();
    }
}

impl Pool {
    pub fn new(size: usize) -> Pool {
        let state = Mutex::new(State { jobs: VecDeque::new(), open: 0, shutdown: false, error: None });
        let common =
            Arc::new(Common { state, work: Condvar::new(), done: Condvar::new(), abort: AtomicBool::new(false) });
        let threads = (0..size)
            .map_while(|i| {
                let c = common.clone();
                std::thread::Builder::new().name(format!("hevc-{i}")).spawn(move || work(&c)).ok()
            })
            .collect();
        Pool { common, threads }
    }

    pub fn size(&self) -> usize {
        self.threads.len()
    }

    /// Queue a job, once there are fewer than threads.
    pub fn submit(&self, job: Job) {
        let mut s = lock(&self.common.state);
        while s.open >= self.threads.len() {
            s = self.common.done.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        s.open += 1;
        s.jobs.push_back(job);
        drop(s);
        self.common.work.notify_one();
    }

    pub fn take_error(&self) -> Option<Error> {
        lock(&self.common.state).error.take()
    }

    /// Wait until all jobs have ended.
    pub fn finish(&self) {
        let s = lock(&self.common.state);
        drop(self.common.done.wait_while(s, |s| s.open > 0).unwrap_or_else(|e| e.into_inner()));
    }

    /// End all jobs as soon as possible, and forget their errors.
    pub fn cancel(&self) {
        self.common.abort.store(true, Ordering::Relaxed);
        self.finish();
        self.common.abort.store(false, Ordering::Relaxed);
        self.take_error();
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.common.abort.store(true, Ordering::Relaxed);
        lock(&self.common.state).shutdown = true;
        self.common.work.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}
