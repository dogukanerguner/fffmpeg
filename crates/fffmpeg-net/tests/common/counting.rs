//! An allocator that counts what is in use (included with `#[path]`).
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicIsize, Ordering::Relaxed};

pub struct Counting;

static BYTES: AtomicIsize = AtomicIsize::new(0);
static BLOCKS: AtomicIsize = AtomicIsize::new(0);

#[global_allocator]
static COUNTING: Counting = Counting;

// SAFETY: everything is passed on to the system's allocator as it is; counting does not allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        BYTES.fetch_add(l.size() as isize, Relaxed);
        BLOCKS.fetch_add(1, Relaxed);
        // SAFETY: the caller's promises are those that `System` asks for.
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        BYTES.fetch_sub(l.size() as isize, Relaxed);
        BLOCKS.fetch_sub(1, Relaxed);
        // SAFETY: as above.
        unsafe { System.dealloc(p, l) }
    }
}

/// Runs `session` some times to warm up and then 20 times more: the memory in use is the same.
pub fn stays_flat(session: impl Fn(usize)) {
    let now = || (BYTES.load(Relaxed), BLOCKS.load(Relaxed));
    (0..6).for_each(&session);
    let before = now();
    for n in 0..20 {
        session(n);
        if std::env::var_os("GROWTH").is_some() {
            let (bytes, blocks) = now();
            eprintln!("{n}: {} bytes, {} blocks", bytes - before.0, blocks - before.1);
        }
    }
    let after = now();
    let (bytes, blocks) = (after.0 - before.0, after.1 - before.1);
    assert!(bytes < 20_000 && blocks < 20, "20 sessions leave {bytes} bytes in {blocks} blocks");
}
