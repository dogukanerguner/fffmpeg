//! Worker threads that each turn a parsed frame into a picture.
//!
//! Frames are parsed one after the other, as each needs the probabilities the one before ends
//! with; the rest of the work runs side by side. A job may predict from pictures other jobs still
//! work on: it waits for the rows it needs. Jobs start in decoding order, depend on earlier ones
//! only, and announce the end of their picture whatever happens, so all waits end.
use crate::recon::{Job, Worker};
use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;

#[derive(Default)]
struct State {
    jobs: VecDeque<Job>,
    /// Jobs that have not ended.
    open: usize,
    shutdown: bool,
    /// Lists of finished jobs, to fill again.
    used: Vec<Vec<crate::parse::TileData>>,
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

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn work(common: &Common) {
    let mut worker = Worker::default();
    loop {
        let mut job = {
            let mut s = lock(&common.state);
            loop {
                // (also during shutdown: others may wait for this one)
                if let Some(j) = s.jobs.pop_front() {
                    break j;
                }
                if s.shutdown {
                    return;
                }
                s = common.work.wait(s).unwrap_or_else(|e| e.into_inner());
            }
        };
        if catch_unwind(AssertUnwindSafe(|| worker.run(&job))).is_err() {
            worker = Worker::default();
        }
        let tiles = std::mem::take(&mut job.tiles);
        // let go of the pictures before the job counts as done
        drop(job);
        let mut s = lock(&common.state);
        s.open -= 1;
        s.used.push(tiles);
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

    /// Queues a job, once there are fewer than threads. Gives lists to fill again.
    pub fn submit(&self, job: Job) -> Option<Vec<crate::parse::TileData>> {
        let mut s = lock(&self.common.state);
        while s.open >= self.threads.len() {
            s = self.common.done.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        s.open += 1;
        s.jobs.push_back(job);
        let used = s.used.pop();
        drop(s);
        self.common.work.notify_one();
        used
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
