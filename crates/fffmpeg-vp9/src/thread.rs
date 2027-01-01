//! Worker threads that each turn the bytes of a frame into a picture.
//!
//! Most frames need of earlier ones only rows that are far enough above: of the pictures they predict
//! from, and of the blocks whose motion or segments they start from. A job waits for those rows. Jobs
//! start in decoding order, depend on earlier ones only, and announce the end of their frame whatever
//! happens, so all waits end.
//!
//! A frame that needs the probabilities the one before ends with can start once all of that is read.
//! Such frames are therefore read before they are predicted, columns of tiles side by side by
//! whichever threads have nothing else to do ([`Work::Help`]).
use crate::parse::TileData;
use crate::recon::{lock, Job, Worker};
use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

enum Work {
    Frame(Arc<Job>),
    /// Read tiles of a frame whose own thread has started.
    Help(Arc<Job>),
}

#[derive(Default)]
struct State {
    work: VecDeque<Work>,
    /// Frames that have not ended.
    open: usize,
    shutdown: bool,
    /// Lists of finished jobs, to fill again.
    used: Vec<Vec<TileData>>,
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
        let work = {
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
        let job = match work {
            Work::Frame(j) => j,
            Work::Help(j) => {
                let _ = catch_unwind(AssertUnwindSafe(|| j.read_columns()));
                continue;
            }
        };
        if catch_unwind(AssertUnwindSafe(|| worker.run(&job))).is_err() {
            worker = Worker::default();
        }
        // let go of the pictures before the job counts as done (a helper that comes late does so soon)
        let used = Arc::into_inner(job).map(|mut j| j.used()).filter(|u| !u.is_empty());
        let mut s = lock(&common.state);
        s.open -= 1;
        s.used.extend(used);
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

    /// Lists of an earlier job.
    pub fn used(&self) -> Vec<TileData> {
        lock(&self.common.state).used.pop().unwrap_or_default()
    }

    /// Queues a job, once there are fewer than threads. `helpers`: how many threads may read it beside
    /// its own.
    pub fn submit(&self, job: Job, helpers: usize) {
        let job = Arc::new(job);
        let mut s = lock(&self.common.state);
        while s.open >= self.threads.len() {
            s = self.common.done.wait(s).unwrap_or_else(|e| e.into_inner());
        }
        s.open += 1;
        let help = (0..helpers.min(self.threads.len() - 1)).map(|_| Work::Help(job.clone())).collect::<Vec<_>>();
        s.work.push_back(Work::Frame(job));
        s.work.extend(help);
        drop(s);
        match helpers {
            0 => self.common.work.notify_one(),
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
