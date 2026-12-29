//! Large blocks of memory on macOS, for the program's allocator.
//!
//! Pictures are megabytes each, allocated by the thread that decodes them and let go by the one
//! that has used them. The system's allocator keeps what it got back in several places (one
//! per processor, and a cache of large blocks) and cuts new blocks out of others, so that a
//! decoder with ten threads held a third more memory than it used. Here such blocks come from
//! the system one by one and go back to it, but for a few that the next picture can have.
use std::alloc::{GlobalAlloc, Layout, System};
use std::ffi::{c_int, c_void};
use std::ptr::null_mut;
use std::sync::Mutex;

/// Blocks from this size on are kept here, the others are the system allocator's.
const LARGE: usize = 256 << 10;
/// The unit of memory management; that of Intel processors, 4 KiB, divides it.
const PAGE: usize = 16 << 10;
/// Idle blocks that are kept, and how many bytes they may have together.
const IDLE: usize = 8;
const IDLE_BYTES: usize = 12 << 20;

extern "C" {
    fn mmap(at: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
    fn munmap(at: *mut c_void, len: usize) -> c_int;
}
const PROT_READ_WRITE: c_int = 1 | 2;
const MAP_PRIVATE_ANON: c_int = 0x0002 | 0x1000;

/// Address and length of the idle blocks, the oldest first.
struct Idle([(usize, usize); IDLE]);

pub struct Blocks {
    idle: Mutex<Idle>,
}

impl Blocks {
    #[allow(clippy::new_without_default)]
    pub const fn new() -> Blocks {
        Blocks { idle: Mutex::new(Idle([(0, 0); IDLE])) }
    }

    fn idle<R>(&self, f: impl FnOnce(&mut Idle) -> R) -> R {
        f(&mut self.idle.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// A block, and whether it is new (all zero).
    fn take(&self, size: usize) -> (*mut u8, bool) {
        let Some(len) = pages(size) else { return (null_mut(), false) };
        if let Some(at) = self.idle(|i| i.take(len)) {
            return (at as *mut u8, false);
        }
        // SAFETY: new memory at a place of the system's choice.
        let p = unsafe { mmap(null_mut(), len, PROT_READ_WRITE, MAP_PRIVATE_ANON, -1, 0) };
        if p as isize == -1 {
            return (null_mut(), false);
        }
        (p.cast(), true)
    }
}

/// The length in whole pages.
fn pages(size: usize) -> Option<usize> {
    Some(size.checked_add(PAGE - 1)? & !(PAGE - 1))
}

fn is_ours(l: &Layout) -> bool {
    // (the system's pages may be the smaller ones)
    l.size() >= LARGE && l.align() <= 4096
}

impl Idle {
    fn take(&mut self, len: usize) -> Option<usize> {
        // the one used last: more of it is in the caches
        let i = self.0.iter().rposition(|b| b.1 == len)?;
        let at = self.0[i].0;
        self.0[..=i].rotate_right(1);
        self.0[0] = (0, 0);
        Some(at)
    }

    /// Keep a block. What has to go for it: the oldest ones.
    fn put(&mut self, at: usize, len: usize) -> [(usize, usize); IDLE] {
        let mut gone = [(0, 0); IDLE];
        gone[0] = std::mem::replace(&mut self.0[0], (at, len));
        self.0.rotate_left(1);
        let mut bytes: usize = self.0.iter().map(|b| b.1).sum();
        for (b, gone) in self.0.iter_mut().zip(&mut gone[1..]) {
            if bytes <= IDLE_BYTES {
                break;
            }
            bytes -= b.1;
            *gone = std::mem::take(b);
        }
        gone
    }
}

// SAFETY: large blocks are mappings of their own, at least as long as asked for and aligned to
// pages; a block is either handed out or idle, never both. `is_ours` depends on nothing but the
// layout, so a block comes back to where it is from.
unsafe impl GlobalAlloc for Blocks {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if is_ours(&l) {
            self.take(l.size()).0
        } else {
            // SAFETY: the caller's promise.
            unsafe { System.alloc(l) }
        }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        if !is_ours(&l) {
            // SAFETY: the caller's promise.
            return unsafe { System.alloc_zeroed(l) };
        }
        let (p, new) = self.take(l.size());
        if !new && !p.is_null() {
            // SAFETY: the block has this size.
            unsafe { p.write_bytes(0, l.size()) };
        }
        p
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        if !is_ours(&l) {
            // SAFETY: the caller's promise.
            return unsafe { System.dealloc(p, l) };
        }
        let Some(len) = pages(l.size()) else { return };
        let gone = if len > IDLE_BYTES {
            let mut gone = [(0, 0); IDLE];
            gone[0] = (p as usize, len);
            gone
        } else {
            self.idle(|i| i.put(p as usize, len))
        };
        for (at, len) in gone {
            if len > 0 {
                // SAFETY: a mapping made by `take`, which nobody has any more.
                unsafe { munmap(at as *mut c_void, len) };
            }
        }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, size: usize) -> *mut u8 {
        // SAFETY: the caller promises that `size` is a possible one.
        let new = unsafe { Layout::from_size_align_unchecked(size, l.align()) };
        match (is_ours(&l), is_ours(&new)) {
            // SAFETY: the caller's promise.
            (false, false) => return unsafe { System.realloc(p, l, size) },
            (true, true) if pages(l.size()) == pages(size) => return p,
            _ => {}
        }
        // SAFETY: both blocks have the shorter of the two lengths.
        unsafe {
            let to = self.alloc(new);
            if !to.is_null() {
                to.copy_from_nonoverlapping(p, l.size().min(size));
                self.dealloc(p, l);
            }
            to
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_are_recycled_and_zeroed() {
        let blocks = Blocks::new();
        let l = |n: usize| Layout::from_size_align(n, 64).unwrap();
        // SAFETY: every block is used within its size and let go once.
        unsafe {
            let a = blocks.alloc(l(3 << 20));
            a.write_bytes(7, 3 << 20);
            blocks.dealloc(a, l(3 << 20));
            let b = blocks.alloc_zeroed(l((3 << 20) - 5));
            assert_eq!(a, b);
            assert!(std::slice::from_raw_parts(b, (3 << 20) - 5).iter().all(|v| *v == 0));
            // across the limit, and back
            b.write(9);
            let c = blocks.realloc(b, l((3 << 20) - 5), 1000);
            assert_eq!(c.read(), 9);
            let d = blocks.realloc(c, l(1000), 1 << 20);
            assert_eq!(d.read(), 9);
            assert_eq!(blocks.realloc(d, l(1 << 20), (1 << 20) - 100), d);
            blocks.dealloc(d, l((1 << 20) - 100));
        }
    }

    #[test]
    fn few_blocks_stay_idle() {
        let mut idle = Idle([(0, 0); IDLE]);
        let mut held = 0;
        for i in 1..100usize {
            let len = (1 + i % 5) << 20;
            held += len;
            for (at, len) in idle.put(i, len) {
                assert!((at == 0) == (len == 0));
                held -= len;
            }
            assert_eq!(held, idle.0.iter().map(|b| b.1).sum::<usize>());
            assert!(held <= IDLE_BYTES);
            assert_eq!(idle.0[IDLE - 1], (i, len));
            if i % 7 == 0 {
                assert_eq!(idle.take(len), Some(i));
                held -= len;
            }
        }
        assert_eq!(idle.take(123), None);
    }
}
