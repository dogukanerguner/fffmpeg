//! Pictures: planes of samples, and how far they are decoded.
use crate::header::Format;
use crate::shared::Shared;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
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
        Picture { width, height, format, samples, strides, progress: Progress::default() }
    }

    /// Visible width and height of a plane.
    pub fn plane_size(&self, plane: usize) -> (usize, usize) {
        let (sx, sy) = if plane > 0 { (self.format.sub_x, self.format.sub_y) } else { (0, 0) };
        ((self.width + sx as usize) >> sx, (self.height + sy as usize) >> sy)
    }
}

/// How many rows are final: of luma for those who predict from a picture meanwhile, or of blocks.
#[derive(Default)]
pub struct Progress {
    rows: AtomicUsize,
    waiting: AtomicBool,
    lock: Mutex<()>,
    changed: Condvar,
}

impl Progress {
    pub fn restart(&mut self) {
        *self.rows.get_mut() = 0;
        *self.waiting.get_mut() = false;
    }

    pub fn publish(&self, rows: usize) {
        self.rows.fetch_max(rows, Ordering::SeqCst);
        if self.waiting.swap(false, Ordering::SeqCst) {
            drop(self.lock.lock().unwrap_or_else(|e| e.into_inner()));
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
            self.waiting.store(true, Ordering::SeqCst);
            let there = self.rows.load(Ordering::SeqCst);
            if there >= rows {
                return there;
            }
            guard = self.changed.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }
}
