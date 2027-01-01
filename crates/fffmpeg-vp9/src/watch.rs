//! Who may touch which part of a frame when, and in debug builds a check of it.
//!
//! The samples of a picture, its blocks ([`crate::block::Grid`]), its map of segments and the contexts from above
//! are written by several threads through raw pointers ([`crate::shared`]), without a lock. What keeps them apart:
//!
//! | what | who writes it | who else reads it | what orders that |
//! |---|---|---|---|
//! | contexts from above | each part its columns of tiles | nobody | a part is one thread from its start to its end |
//! | lists of blocks and coefficients, the line above before the filter | each thread its own | nobody | they belong to the thread ([`crate::recon::Worker`]) |
//! | blocks and segments, until they are announced | each part its columns, when it reads a row of superblocks | nobody | as above |
//! | the same, rows announced | nobody | every part, the filter, later frames | `Parts::read` of each part (stored after the row is written), then `Progress` of the grid or the map: [`publish`](crate::picture::Progress::publish) by whoever sees that all parts have read the row, [`wait`](crate::picture::Progress::wait) by the later frame before it reads a row of its own. The filter comes after `Parts::predicted` of the row, which each part stores after `Parts::read` |
//! | samples of a row of superblocks, until all parts have predicted it | each part its columns. It reads only those, and nothing above the row: for that it has kept the last line as it was before the filter | nobody | as above |
//! | the same row, and the 8 samples above it in each plane, after that | the one thread that filters | nobody: a part at the next row has its copy of the last line | `Parts::predicted` of each part, stored after the line is kept, loaded by the filter; from one filtering thread to the next `Parts::filtering`, which is taken with a swap and given back with a store, and `Parts::filter`, the next row |
//! | samples of rows announced: all above the last 16 of luma (and what belongs to them) of a row of superblocks that is filtered, and everything after the last | nobody | frames that predict from the picture, the alpha and the output | `Progress` of the picture: `publish` by the filter, `wait` before a block is predicted for the lowest row the prediction reaches |
//!
//! All stores and loads of `Parts` are `SeqCst`, `publish` is as well and `wait` at least `Acquire`, so what a
//! thread wrote before is seen behind them. In the filter's loop a thread that has predicted a row and finds another
//! at work leaves: the other looks at `Parts::predicted` again after it has given back `Parts::filtering`, and as
//! both orders are `SeqCst`, one of the two sees the row.
//!
//! The end of a frame: the last part (`Parts::open`, counted down by each when it touches nothing any more) announces
//! all rows, whether or not they were decoded. Nobody writes them after that. What later frames make of a damaged
//! picture is thrown away.
//!
//! A picture or grid is used again only when nobody else holds it (`Arc::get_mut`): not a job, whose thread lets go
//! of it before the job counts as done, nor the output, nor a slot for references. Only then it goes back to the start.
//!
//! The encoder has its own order (rows that wait for the one above) and is not checked.
//!
//! In debug builds every 8x8 samples of a plane, and every block, context and segment, has a state: nobody's yet,
//! written by this part of this job, with the filter of this job, or announced. Each access is held against it, and one
//! that the table does not allow panics. The states are not synchronised themselves, so that they do not hide an order
//! that is missing. Where the order of the table is kept, nothing panics; an access that is too early is found if it is
//! too early in that run. Single samples of the same 8x8, and samples that a transform or filter reads in the block it
//! is at, are not told apart.
use std::ops::Range;
#[cfg(debug_assertions)]
use std::sync::atomic::{AtomicU32, Ordering};

/// Announced: everybody may read, nobody may write.
#[cfg(debug_assertions)]
const DONE: u32 = u32::MAX;
/// The lowest byte of the filter's states; those of the parts count from 1.
#[cfg(debug_assertions)]
const FILTER: u32 = 255;

#[cfg(debug_assertions)]
thread_local! {
    /// As what this thread works: the job in the upper bits, part or filter in the lowest byte. 0: not checked.
    static ROLE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// A number for a job that none of those near it has. (0 in release builds.)
pub fn job() -> u32 {
    #[cfg(debug_assertions)]
    {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        return NEXT.fetch_add(1, Ordering::Relaxed) % 0xff_fffe + 1;
    }
    #[cfg(not(debug_assertions))]
    0
}

/// While it is there, the thread works as a part or as the filter of a job.
pub struct Role {
    #[cfg(debug_assertions)]
    before: u32,
}

impl Role {
    #[inline(always)]
    pub fn part(_job: u32, _part: usize) -> Role {
        #[cfg(debug_assertions)]
        {
            assert!(_part < FILTER as usize - 1);
            return Role { before: ROLE.replace(_job << 8 | (_part as u32 + 1)) };
        }
        #[cfg(not(debug_assertions))]
        Role {}
    }

    #[inline(always)]
    pub fn filter(_job: u32) -> Role {
        #[cfg(debug_assertions)]
        return Role { before: ROLE.replace(_job << 8 | FILTER) };
        #[cfg(not(debug_assertions))]
        Role {}
    }
}

#[cfg(debug_assertions)]
impl Drop for Role {
    fn drop(&mut self) {
        ROLE.set(self.before);
    }
}

/// The states of some memory. Nothing in release builds.
#[derive(Default)]
pub struct Watch {
    #[cfg(debug_assertions)]
    states: Box<[AtomicU32]>,
    /// What was never written may be read: it is 0.
    #[cfg(debug_assertions)]
    zeros: bool,
}

#[cfg(debug_assertions)]
impl Watch {
    pub fn new(n: usize, zeros: bool) -> Watch {
        Watch { states: (0..n).map(|_| AtomicU32::new(0)).collect(), zeros }
    }

    pub fn restart(&mut self) {
        self.states.iter_mut().for_each(|s| *s.get_mut() = 0);
    }

    fn role(&self) -> Option<u32> {
        Some(ROLE.get()).filter(|r| *r != 0 && !self.states.is_empty())
    }

    /// This thread reads these.
    pub fn read(&self, at: Range<usize>) {
        let Some(role) = self.role() else { return };
        for i in at {
            let s = self.states[i].load(Ordering::Relaxed);
            let fine = s == DONE || s == role || s == 0 && self.zeros;
            assert!(fine, "{i} is read by {role:#x} while it is {s:#x}");
        }
    }

    /// This thread writes these.
    pub fn write(&self, at: Range<usize>) {
        let Some(role) = self.role() else { return };
        for i in at {
            let before = self.states[i].swap(role, Ordering::Relaxed);
            assert!(before == 0 || before == role, "{i} is written by {role:#x} while it is {before:#x}");
        }
    }

    /// The filter takes these from the parts, which have `all` written, or has (`!fresh`) had them before.
    pub fn take(&self, at: Range<usize>, fresh: bool, all: bool) {
        let Some(role) = self.role() else { return };
        for i in at {
            let before = self.states[i].swap(role, Ordering::Relaxed);
            let fine = match fresh {
                true => before >> 8 == role >> 8 && before != role && before != DONE || before == 0 && !all,
                false => before == role,
            };
            assert!(fine, "{i} is taken by {role:#x} while it is {before:#x}");
        }
    }

    /// Nobody writes these any more. To be said before others can know.
    pub fn done(&self, at: Range<usize>) {
        self.states[at.start.min(self.states.len())..at.end.min(self.states.len())]
            .iter()
            .for_each(|s| s.store(DONE, Ordering::Relaxed));
    }

    /// Everything was announced.
    pub fn finished(&self) {
        assert!(self.states.iter().all(|s| s.load(Ordering::Relaxed) == DONE), "not finished");
    }
}

#[cfg(not(debug_assertions))]
#[rustfmt::skip]
impl Watch {
    #[inline(always)] pub fn new(_: usize, _: bool) -> Watch { Watch {} }
    #[inline(always)] pub fn restart(&mut self) {}
    #[inline(always)] pub fn read(&self, _: Range<usize>) {}
    #[inline(always)] pub fn write(&self, _: Range<usize>) {}
    #[inline(always)] pub fn take(&self, _: Range<usize>, _: bool, _: bool) {}
    #[inline(always)] pub fn done(&self, _: Range<usize>) {}
    #[inline(always)] pub fn finished(&self) {}
}

/// The states of a plane of samples, one for 8x8 of them.
#[derive(Default)]
pub struct PlaneWatch {
    watch: Watch,
    /// How many there are side by side, and how many of those have samples of the picture in them, across and down.
    stride: usize,
    inside: (usize, usize),
}

impl PlaneWatch {
    /// For a plane of `stride` by `rows` samples, `width` by `height` of them visible.
    pub fn new(stride: usize, rows: usize, (width, height): (usize, usize)) -> PlaneWatch {
        PlaneWatch {
            watch: Watch::new(stride / 8 * (rows / 8), false),
            stride: stride / 8,
            inside: (width.div_ceil(8), height.div_ceil(8)),
        }
    }

    pub fn restart(&mut self) {
        self.watch.restart();
    }

    #[inline(always)]
    fn each(&self, x: usize, y: usize, w: usize, h: usize, f: impl Fn(Range<usize>)) {
        if cfg!(debug_assertions) && w > 0 && h > 0 {
            assert!(x + w <= self.stride * 8);
            (y / 8..(y + h).div_ceil(8))
                .for_each(|r| f(r * self.stride + x / 8..r * self.stride + (x + w).div_ceil(8)));
        }
    }

    /// This thread reads `w` by `h` samples from (`x`, `y`) on.
    #[inline(always)]
    pub fn read(&self, x: usize, y: usize, w: usize, h: usize) {
        self.each(x, y, w, h, |r| self.watch.read(r));
    }

    /// This thread writes `w` by `h` samples from (`x`, `y`) on.
    #[inline(always)]
    pub fn write(&self, x: usize, y: usize, w: usize, h: usize) {
        self.each(x, y, w, h, |r| self.watch.write(r));
    }

    /// The filter takes rows of samples from `y` on, and the 8 above, which it had before.
    #[inline(always)]
    pub fn take(&self, y: usize, rows: usize) {
        if cfg!(debug_assertions) {
            for r in y / 8..(y + rows) / 8 {
                let (at, inside) = (r * self.stride, if r < self.inside.1 { self.inside.0 } else { 0 });
                self.watch.take(at..at + inside, true, true);
                // (behind the picture there may be samples or not)
                self.watch.take(at + inside..at + self.stride, true, false);
            }
            if y > 0 {
                let at = (y / 8 - 1) * self.stride;
                self.watch.take(at..at + self.stride, false, true);
            }
        }
    }

    /// Nobody writes the rows above `rows` any more.
    #[inline(always)]
    pub fn done(&self, rows: usize) {
        self.watch.done(0..(rows / 8).saturating_mul(self.stride));
    }

    #[inline(always)]
    pub fn finished(&self) {
        self.watch.finished();
    }
}

#[cfg(all(test, debug_assertions))]
mod tests {
    use super::*;

    fn panics(f: impl FnOnce()) -> bool {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err()
    }

    /// A plane of two rows of superblocks, done by two parts, and everything that is not allowed on the way.
    #[test]
    fn the_order() {
        let p = PlaneWatch::new(128, 128, (100, 100));
        let (me, other) = (job(), job());
        let part = |i| Role::part(me, i);
        {
            let _role = part(0);
            p.write(0, 0, 64, 64);
            p.read(63, 63, 1, 1);
            assert!(panics(|| p.read(63, 0, 2, 1)), "read before it is written");
        }
        {
            let _role = part(1);
            assert!(panics(|| p.read(60, 0, 8, 1)), "read from another part");
            p.write(64, 0, 40, 64);
        }
        {
            let _role = Role::filter(other);
            assert!(panics(|| p.take(0, 64)), "filtered by another frame");
        }
        let p = PlaneWatch::new(128, 128, (100, 100));
        for i in 0..2 {
            let _role = part(i);
            p.write(64 * i, 0, 64, 64);
        }
        {
            let _role = Role::part(other, 0);
            assert!(panics(|| p.read(0, 0, 8, 8)), "read before it is announced");
        }
        {
            let _role = Role::filter(me);
            p.take(0, 64);
            p.done(48);
        }
        {
            let _role = Role::part(other, 0);
            p.read(0, 0, 128, 48);
            assert!(panics(|| p.read(0, 41, 8, 8)), "read beyond what is announced");
        }
        {
            let _role = part(0);
            p.write(0, 64, 64, 64);
            assert!(panics(|| p.read(0, 63, 8, 1)), "read above, where the filter is");
            assert!(panics(|| p.write(0, 40, 8, 8)), "written after it was announced");
        }
        {
            let _role = Role::filter(me);
            assert!(panics(|| p.take(64, 64)), "filtered before all parts are there");
        }
        assert!(panics(|| p.finished()));
    }

    #[test]
    fn two_writers() {
        let w = Watch::new(8, true);
        let (a, b) = (job(), job());
        {
            let _role = Role::part(a, 0);
            w.read(0..8);
            w.write(0..4);
        }
        let _role = Role::part(a, 1);
        w.write(4..8);
        assert!(panics(|| w.write(3..4)));
        let _role = Role::part(b, 0);
        assert!(panics(|| w.write(7..8)));
    }
}
