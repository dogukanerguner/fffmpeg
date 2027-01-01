//! Pictures: planes of samples, and how far they are decoded.
use crate::header::Format;
use crate::shared::Shared;
use crate::watch::PlaneWatch;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};

/// The progress of a finished picture.
pub const DONE: usize = usize::MAX;

pub enum Samples {
    Eight([Shared<u8>; 3]),
    High([Shared<u16>; 3]),
}

/// The width and height are those of the frame; the planes go on to whole superblocks.
pub struct Picture {
    pub width: usize,
    pub height: usize,
    pub format: Format,
    pub samples: Samples,
    pub strides: [usize; 3],
    pub progress: Progress,
    /// Which samples belong to whom, by plane.
    pub watch: [PlaneWatch; 3],
}

impl Picture {
    pub fn new(width: usize, height: usize, format: Format) -> Picture {
        let (aw, ah) = (width.next_multiple_of(64), height.next_multiple_of(64));
        let strides = [aw, aw >> format.sub_x, aw >> format.sub_x];
        let lens = [strides[0] * ah, strides[1] * (ah >> format.sub_y), strides[2] * (ah >> format.sub_y)];
        let samples = if format.bit_depth == 8 {
            Samples::Eight(lens.map(Shared::new))
        } else {
            Samples::High(lens.map(Shared::new))
        };
        let mut p = Picture {
            width,
            height,
            format,
            samples,
            strides,
            progress: Progress::default(),
            watch: Default::default(),
        };
        p.watch = std::array::from_fn(|i| PlaneWatch::new(strides[i], lens[i] / strides[i], p.plane_size(i)));
        p
    }

    /// Back to the start, for another frame.
    pub fn restart(&mut self) {
        self.progress.restart();
        self.watch.iter_mut().for_each(|w| w.restart());
    }

    /// Announces rows of luma, and the samples of the other planes that belong to them: nobody writes them any more.
    pub fn publish(&self, rows: usize) {
        for (i, w) in self.watch.iter().enumerate() {
            w.done(if i > 0 { rows >> self.format.sub_y } else { rows });
        }
        self.progress.publish(rows);
    }

    /// Visible width and height of a plane.
    pub fn plane_size(&self, plane: usize) -> (usize, usize) {
        let (sx, sy) = if plane > 0 { (self.format.sub_x, self.format.sub_y) } else { (0, 0) };
        ((self.width + sx as usize) >> sx, (self.height + sy as usize) >> sy)
    }
}

/// How many rows are final: of luma for those who predict from a picture meanwhile, or of blocks.
pub struct Progress {
    rows: AtomicUsize,
    /// The fewest rows somebody waits for; `DONE`: nobody waits.
    wanted: AtomicUsize,
    lock: Mutex<()>,
    changed: Condvar,
}

impl Default for Progress {
    fn default() -> Self {
        Progress {
            rows: AtomicUsize::new(0),
            wanted: AtomicUsize::new(DONE),
            lock: Mutex::default(),
            changed: Condvar::new(),
        }
    }
}

/// Sets a number while `when` holds for what it is. (`fetch_max` and `fetch_min` would do, but ThreadSanitizer does
/// not see those, and would take all that they order for races.)
fn change(a: &AtomicUsize, to: usize, when: impl Fn(usize) -> bool) {
    let mut now = a.load(Ordering::SeqCst);
    while when(now) {
        match a.compare_exchange_weak(now, to, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(_) => break,
            Err(n) => now = n,
        }
    }
}

impl Progress {
    pub fn restart(&mut self) {
        *self.rows.get_mut() = 0;
        *self.wanted.get_mut() = DONE;
    }

    pub fn publish(&self, rows: usize) {
        change(&self.rows, rows, |now| now < rows);
        let wanted = self.wanted.load(Ordering::SeqCst);
        if wanted != DONE && wanted <= rows {
            // (those who want more say so again)
            let guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            self.wanted.store(DONE, Ordering::SeqCst);
            drop(guard);
            self.changed.notify_all();
        }
    }

    pub fn finished(&self) -> bool {
        self.rows.load(Ordering::Acquire) == DONE
    }

    /// Waits until `rows` rows are final; how many are.
    #[inline]
    pub fn wait(&self, rows: usize) -> usize {
        let there = self.rows.load(Ordering::Acquire);
        if there >= rows {
            there
        } else {
            self.block(rows)
        }
    }

    #[cold]
    fn block(&self, rows: usize) -> usize {
        for _ in 0..200 {
            std::hint::spin_loop();
            let there = self.rows.load(Ordering::Acquire);
            if there >= rows {
                return there;
            }
        }
        let mut guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let wanted = rows.min(DONE - 1);
            change(&self.wanted, wanted, |now| now > wanted);
            let there = self.rows.load(Ordering::SeqCst);
            if there >= rows {
                return there;
            }
            guard = self.changed.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }
}
