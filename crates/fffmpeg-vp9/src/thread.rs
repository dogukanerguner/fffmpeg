//! Worker threads that each turn the bytes of a frame into a picture.
//!
//! Most frames need of earlier ones only rows that are far enough above: of the pictures they predict
//! from, and of the blocks whose motion or segments they start from. A job waits for those rows. Jobs
//! start in decoding order, depend on earlier ones only, and announce the end of their frame whatever
//! happens, so all waits end.
//!
//! Columns of tiles of a frame are done side by side. A frame that needs the probabilities the one
//! before ends with can start once all of that is read; such frames are read before they are predicted.
use crate::recon::{lock, Job, Worker};
use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

#[derive(Default)]
struct State {
    /// Parts of jobs.
    work: VecDeque<(Arc<Job>, usize)>,
    /// Parts that have not ended.
    open: usize,
    shutdown: bool,
}

#[derive(Default)]
struct Common {
    state: Mutex<State>,
    work: Condvar,
    done: Condvar,
}

pub struct Pool {
    common: Arc<Common>,
    threads: Vec<JoinHandle<()>>,
}

fn work(common: &Common) {
    let mut worker = Worker::default();
    loop {
        let (job, part) = {
            let mut s = lock(&common.state);
            loop {
                // (also during shutdown: others may wait for this one)
                if let Some(j) = s.work.pop_front() {
                    break j;
                }
                if s.shutdown {
                    return;
                }
                s = common.work.wait(s).unwrap_or_else(|e| e.into_inner());
            }
        };
        if catch_unwind(AssertUnwindSafe(|| worker.run(&job, part))).is_err() {
            worker = Worker::default();
        }
        // let go of the pictures before the job counts as done
        drop(job);
        let mut s = lock(&common.state);
        s.open -= 1;
        drop(s);
        common.done.notify_all();
    }
}

impl Pool {
    pub fn new(size: usize) -> Pool {
        let common = Arc::new(Common::default());
        let threads = (0..size)
            .map_while(|i| {
                let c = common.clone();
                std::thread::Builder::new().name(format!("vp9-{i}")).spawn(move || work(&c)).ok()
            })
            .collect();
        Pool { common, threads }
    }

    pub fn size(&self) -> usize {
        self.threads.len()
    }

    /// Queues a job, once not every thread has something to do.
    pub fn submit(&self, job: Job) {
        let parts = job.parts.len();
        let job = Arc::new(job);
        let mut s = lock(&self.common.state);
        while s.open >= self.threads.len() {
            s = self.common.done.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        s.open += parts;
        s.work.extend((0..parts).map(|i| (job.clone(), i)));
        drop(s);
        match parts {
            1 => self.common.work.notify_one(),
            _ => self.common.work.notify_all(),
        }
    }

    /// Waits until all jobs have ended.
    pub fn finish(&self) {
        let s = lock(&self.common.state);
        drop(self.common.done.wait_while(s, |s| s.open > 0).unwrap_or_else(|e| e.into_inner()));
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        lock(&self.common.state).shutdown = true;
        self.common.work.notify_all();
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}
