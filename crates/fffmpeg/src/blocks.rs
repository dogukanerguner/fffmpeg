//! Large blocks of memory on macOS, for the program's allocator.
//!
//! Pictures are megabytes each, allocated by the thread that decodes them and let go by the one
//! that has used them. The system's allocator keeps what it got back in several places (one
//! per processor, and a cache of large blocks) and cuts new blocks out of others, so that a
//! decoder with ten threads held a third more memory than it used. Here such blocks come from
//! the system one by one and go back to it, but for a few that the next picture can have.
//!
//! `FFFMPEG_BLOCKS=off` in the environment leaves everything to the system's allocator, to rule
//! this one out. `FFFMPEG_BLOCKS=check` looks for mistakes in the program (and here): there is a
//! page before and one behind every block, the bytes behind its end and all of a freed block have
//! a pattern that must still be there later, and the memory of a block that is gone is never
//! used again. What is found ends the program with a message.
use std::alloc::{GlobalAlloc, Layout, System};
use std::ffi::{c_char, c_int, c_void, CStr};
use std::ptr::null_mut;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering::Relaxed};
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
    fn mprotect(at: *mut c_void, len: usize, prot: c_int) -> c_int;
    fn getenv(name: *const c_char) -> *const c_char;
    fn write(fd: c_int, from: *const c_void, len: usize) -> isize;
}
const PROT_NONE: c_int = 0;
const PROT_READ_WRITE: c_int = 1 | 2;
const MAP_PRIVATE_ANON: c_int = 0x0002 | 0x1000;
const MAP_FIXED: c_int = 0x0010;

/// What `FFFMPEG_BLOCKS` asks for; it is looked at once.
#[derive(Clone, Copy, PartialEq)]
#[repr(u8)]
enum Mode {
    Unknown,
    Off,
    On,
    Check,
}
const VARIABLE: &CStr = c"FFFMPEG_BLOCKS";

/// The bytes behind the end of a block, those of a new one, and those of a freed one.
const BEHIND: u8 = 0xa5;
const NEW: u8 = 0xc7;
const FREED: u8 = 0xdb;
/// What the page before a block begins with, while it is in use and when it is not.
const IN_USE: u64 = 0x6b6f_6c62_7573_6564;
const NOT_IN_USE: u64 = 0x6b6f_6c62_6672_6565;

/// Address and length of the idle blocks, the oldest first.
struct Idle([(usize, usize); IDLE]);

pub struct Blocks {
    idle: Mutex<Idle>,
    mode: AtomicU8,
    /// With `Check`: blocks handed out and got back.
    count: [AtomicU64; 2],
}

/// End the program. (Nothing here may ask for memory.)
#[cold]
fn stop(what: &str, at: *mut u8) -> ! {
    let mut digits = [b'0'; 18];
    digits[1] = b'x';
    for (i, d) in digits[2..].iter_mut().enumerate() {
        *d = b"0123456789abcdef"[at as usize >> (60 - 4 * i) & 15];
    }
    for part in [b"FFFMPEG_BLOCKS=check: ", what.as_bytes(), b": block ", &digits, b"\n"] {
        // SAFETY: a slice, to standard error.
        unsafe { write(2, part.as_ptr().cast(), part.len()) };
    }
    std::process::abort()
}

/// The first bytes of the page before a block that is checked.
#[repr(C)]
struct Header {
    state: u64,
    size: usize,
}

/// # Safety
/// `at` is a block that `new_checked` has made, and still mapped.
unsafe fn header(at: *mut u8) -> *mut Header {
    unsafe { at.sub(PAGE).cast() }
}

/// # Safety
/// The bytes can be read.
unsafe fn all(at: *mut u8, len: usize, value: u8) -> bool {
    // SAFETY: the caller's promise.
    unsafe { std::slice::from_raw_parts(at, len) }.iter().all(|b| *b == value)
}

/// A block between two pages: the one before it says what it is, the one behind it cannot be
/// touched.
fn new_checked(len: usize) -> *mut u8 {
    let Some(whole) = len.checked_add(2 * PAGE) else { return null_mut() };
    // SAFETY: new memory at a place of the system's choice, and a part of it.
    unsafe {
        let p = mmap(null_mut(), whole, PROT_READ_WRITE, MAP_PRIVATE_ANON, -1, 0);
        if p as isize == -1 {
            return null_mut();
        }
        let at = p.cast::<u8>().add(PAGE);
        if mprotect(at.add(len).cast(), PAGE, PROT_NONE) != 0 {
            stop("no guard page", at);
        }
        at
    }
}

impl Blocks {
    #[allow(clippy::new_without_default)]
    pub const fn new() -> Blocks {
        Blocks::with(Mode::Unknown)
    }

    const fn with(mode: Mode) -> Blocks {
        Blocks {
            idle: Mutex::new(Idle([(0, 0); IDLE])),
            mode: AtomicU8::new(mode as u8),
            count: [AtomicU64::new(0), AtomicU64::new(0)],
        }
    }

    /// To be called before there are threads: the environment is not to be read while it changes.
    pub fn start(&self) {
        self.mode();
    }

    /// (never `Unknown`, and always the same)
    #[inline]
    fn mode(&self) -> Mode {
        match self.mode.load(Relaxed) {
            m if m == Mode::On as u8 => Mode::On,
            m if m == Mode::Off as u8 => Mode::Off,
            m if m == Mode::Check as u8 => Mode::Check,
            _ => self.look(),
        }
    }

    #[cold]
    fn look(&self) -> Mode {
        // SAFETY: the name is a C string, and so is what comes back, if anything.
        let value = unsafe {
            let p = getenv(VARIABLE.as_ptr());
            if p.is_null() {
                &[]
            } else {
                CStr::from_ptr(p).to_bytes()
            }
        };
        let mode = match value {
            b"off" | b"0" => Mode::Off,
            b"check" => Mode::Check,
            _ => Mode::On,
        };
        // (blocks go back to where they are from: the first answer is the one that counts)
        match self.mode.compare_exchange(Mode::Unknown as u8, mode as u8, Relaxed, Relaxed) {
            Ok(_) => mode,
            Err(_) => self.mode(),
        }
    }

    fn is_ours(&self, l: &Layout) -> bool {
        // (the system's pages may be the smaller ones)
        l.size() >= LARGE && l.align() <= 4096 && self.mode() != Mode::Off
    }

    /// With `FFFMPEG_BLOCKS=check`: look at the idle blocks, and say how many there were.
    pub fn report(&self) {
        if self.mode() != Mode::Check {
            return;
        }
        self.idle(|i| {
            for (at, len) in i.0.iter().filter(|b| b.1 > 0) {
                // SAFETY: an idle block is mapped, and nobody else's.
                unsafe { still_freed(*at as *mut u8, *len) };
            }
        });
        let [out, back] = [0, 1].map(|i| self.count[i].load(Relaxed));
        eprintln!("FFFMPEG_BLOCKS=check: {out} blocks, {back} freed, nothing found");
    }

    fn idle<R>(&self, f: impl FnOnce(&mut Idle) -> R) -> R {
        f(&mut self.idle.lock().unwrap_or_else(|e| e.into_inner()))
    }

    /// A block, and whether it is new (all zero).
    fn take(&self, size: usize) -> (*mut u8, bool) {
        let Some(len) = pages(size) else { return (null_mut(), false) };
        let idle = self.idle(|i| i.take(len)).map(|at| at as *mut u8);
        if self.mode() == Mode::Check {
            return (self.take_checked(idle, size, len), false);
        }
        if let Some(at) = idle {
            return (at, false);
        }
        // SAFETY: new memory at a place of the system's choice.
        let p = unsafe { mmap(null_mut(), len, PROT_READ_WRITE, MAP_PRIVATE_ANON, -1, 0) };
        if p as isize == -1 {
            return (null_mut(), false);
        }
        (p.cast(), true)
    }

    fn take_checked(&self, idle: Option<*mut u8>, size: usize, len: usize) -> *mut u8 {
        let at = idle.unwrap_or_else(|| new_checked(len));
        if at.is_null() {
            return at;
        }
        // SAFETY: a block of `len` bytes that is nobody's, with a page before it.
        unsafe {
            if idle.is_some() {
                still_freed(at, len);
            }
            header(at).write(Header { state: IN_USE, size });
            at.write_bytes(NEW, size);
            at.add(size).write_bytes(BEHIND, len - size);
        }
        self.count[0].fetch_add(1, Relaxed);
        at
    }

    /// What must be true of a block that comes back. All of it is filled then.
    ///
    /// # Safety
    /// `at` is what `take_checked` returned for `size` bytes (or else this may crash, which is
    /// as good as a message).
    unsafe fn check_freed(&self, at: *mut u8, size: usize, len: usize) {
        // SAFETY: the caller's promise.
        unsafe {
            let h = header(at).read();
            match h.state {
                IN_USE => {}
                NOT_IN_USE => stop("freed twice", at),
                _ => stop("written before its beginning, or no block", at),
            }
            if h.size != size {
                stop("freed with another size", at);
            }
            if !all(at.add(size), len - size, BEHIND) {
                stop("written behind its end", at);
            }
            (*header(at)).state = NOT_IN_USE;
            at.write_bytes(FREED, len);
        }
        self.count[1].fetch_add(1, Relaxed);
    }
}

/// # Safety
/// An idle block of `len` bytes, still mapped.
unsafe fn still_freed(at: *mut u8, len: usize) {
    // SAFETY: the caller's promise.
    unsafe {
        if header(at).read().state != NOT_IN_USE || !all(at, len, FREED) {
            stop("written after it was freed", at);
        }
    }
}

/// The length in whole pages.
fn pages(size: usize) -> Option<usize> {
    Some(size.checked_add(PAGE - 1)? & !(PAGE - 1))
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
// layout and the mode, which never changes, so a block comes back to where it is from.
unsafe impl GlobalAlloc for Blocks {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        if self.is_ours(&l) {
            self.take(l.size()).0
        } else {
            // SAFETY: the caller's promise.
            unsafe { System.alloc(l) }
        }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        if !self.is_ours(&l) {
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
        if !self.is_ours(&l) {
            // SAFETY: the caller's promise.
            return unsafe { System.dealloc(p, l) };
        }
        let Some(len) = pages(l.size()) else { return };
        let check = self.mode() == Mode::Check;
        if check {
            // SAFETY: the caller's promise.
            unsafe { self.check_freed(p, l.size(), len) };
        }
        let gone = if len > IDLE_BYTES {
            let mut gone = [(0, 0); IDLE];
            gone[0] = (p as usize, len);
            gone
        } else {
            self.idle(|i| i.put(p as usize, len))
        };
        for (at, len) in gone {
            if len > 0 && check {
                // SAFETY: a mapping made by `new_checked`. Its place stays taken, and nobody can
                // touch it: who still tries is found out.
                unsafe {
                    still_freed(at as *mut u8, len);
                    let first = (at as *mut u8).sub(PAGE).cast();
                    mmap(first, len + 2 * PAGE, PROT_NONE, MAP_PRIVATE_ANON | MAP_FIXED, -1, 0);
                }
            } else if len > 0 {
                // SAFETY: a mapping made by `take`, which nobody has any more.
                unsafe { munmap(at as *mut c_void, len) };
            }
        }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, size: usize) -> *mut u8 {
        // SAFETY: the caller promises that `size` is a possible one.
        let new = unsafe { Layout::from_size_align_unchecked(size, l.align()) };
        match (self.is_ours(&l), self.is_ours(&new)) {
            // SAFETY: the caller's promise.
            (false, false) => return unsafe { System.realloc(p, l, size) },
            // (when checking, a block that grows always moves)
            (true, true) if pages(l.size()) == pages(size) && self.mode() == Mode::On => return p,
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
        let blocks = Blocks::with(Mode::On);
        let l = |n: usize| Layout::from_size_align(n, 64).unwrap();
        // SAFETY: every block is used within its size and let go once.
        unsafe {
            let a = blocks.alloc(l(3 << 20));
            a.write_bytes(7, 3 << 20);
            blocks.dealloc(a, l(3 << 20));
            let b = blocks.alloc_zeroed(l((3 << 20) - 5));
            assert_eq!(a, b);
            assert!(std::slice::from_raw_parts(b, (3 << 20) - 5)
                .iter()
                .step_by(if cfg!(miri) { 997 } else { 1 })
                .all(|v| *v == 0));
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

    #[test]
    fn a_block_goes_back_to_where_it_is_from() {
        for mode in [Mode::Off, Mode::On, Mode::Check] {
            let blocks = Blocks::with(mode);
            let (small, large) = (Layout::from_size_align(LARGE - 1, 16), Layout::from_size_align(LARGE, 16));
            assert!(!blocks.is_ours(&small.unwrap()));
            assert_eq!(blocks.is_ours(&large.unwrap()), mode != Mode::Off);
            // more than the system's pages are aligned to
            assert!(!blocks.is_ours(&Layout::from_size_align(LARGE, 1 << 16).unwrap()));
        }
    }

    /// Several threads that allocate, fill, grow, hand over and free blocks at random.
    fn stress(mode: Mode, rounds: u32) {
        let blocks = Blocks::with(mode);
        let (tx, rx) = std::sync::mpsc::sync_channel::<(usize, Layout, u8)>(8);
        let rx = Mutex::new(rx);
        let check = |p: *mut u8, l: &Layout, tag: u8| {
            // SAFETY: a block of this layout, filled by `fill`.
            for i in (0..l.size()).step_by(4093).chain([l.size() - 1]) {
                assert_eq!(unsafe { p.add(i).read() }, tag.wrapping_add(i as u8));
            }
        };
        let fill = |p: *mut u8, l: &Layout, tag: u8| {
            for i in (0..l.size()).step_by(4093).chain([l.size() - 1]) {
                // SAFETY: within the block.
                unsafe { p.add(i).write(tag.wrapping_add(i as u8)) };
            }
        };
        std::thread::scope(|scope| {
            for t in 0..4u32 {
                let (tx, rx, blocks) = (tx.clone(), &rx, &blocks);
                scope.spawn(move || {
                    let mut seed = 77 + t;
                    let mut any = |n: usize| {
                        seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
                        (seed >> 8) as usize % n
                    };
                    for _ in 0..rounds {
                        let size = [LARGE - 5000, LARGE, LARGE + 40_000, 3 * LARGE][any(4)] + any(3);
                        let (l, tag) = (Layout::from_size_align(size, 64).unwrap(), any(256) as u8);
                        // SAFETY: blocks are used within their size and let go once.
                        unsafe {
                            let p = if any(2) == 0 {
                                let p = blocks.alloc_zeroed(l);
                                assert_eq!((p.read(), p.add(size / 2).read(), p.add(size - 1).read()), (0, 0, 0));
                                p
                            } else {
                                blocks.alloc(l)
                            };
                            fill(p, &l, tag);
                            let mut mine = (p, l);
                            if any(3) == 0 {
                                let size = size - 10_000 + any(20_000);
                                let p = blocks.realloc(p, l, size);
                                mine = (p, Layout::from_size_align(size, 64).unwrap());
                                for i in (0..size.min(l.size())).step_by(4093) {
                                    assert_eq!(p.add(i).read(), tag.wrapping_add(i as u8));
                                }
                                fill(p, &mine.1, tag);
                            }
                            // to another thread, if it does not have too many
                            if tx.try_send((mine.0 as usize, mine.1, tag)).is_err() {
                                check(mine.0, &mine.1, tag);
                                blocks.dealloc(mine.0, mine.1);
                            }
                            let got = rx.lock().unwrap().try_recv();
                            if let Ok((p, l, tag)) = got {
                                check(p as *mut u8, &l, tag);
                                blocks.dealloc(p as *mut u8, l);
                            }
                        }
                    }
                });
            }
        });
        while let Ok((p, l, tag)) = rx.lock().unwrap().try_recv() {
            check(p as *mut u8, &l, tag);
            // SAFETY: a block nobody has let go.
            unsafe { blocks.dealloc(p as *mut u8, l) };
        }
        if mode == Mode::Check {
            assert_eq!(blocks.count[0].load(Relaxed), blocks.count[1].load(Relaxed));
        }
        blocks.report();
    }

    #[test]
    fn threads_do_not_get_the_same_block() {
        let rounds = if cfg!(miri) { 12 } else { 2000 };
        stress(Mode::On, rounds);
        stress(Mode::Off, rounds);
        // (Miri has no `mprotect`)
        if !cfg!(miri) {
            stress(Mode::Check, rounds / 4);
        }
    }

    /// What `FFFMPEG_BLOCKS=check` is for; each ends the process, so it is another one.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn mistakes_are_found() {
        const NAME: &str = "blocks::tests::mistakes_are_found";
        const WHICH: &str = "FFFMPEG_TEST_MISTAKE";
        let l = Layout::from_size_align(LARGE + 100, 16).unwrap();
        if let Ok(which) = std::env::var(WHICH) {
            let blocks = Blocks::with(Mode::Check);
            // SAFETY: none, that is the point.
            unsafe {
                let p = blocks.alloc(l);
                match which.as_str() {
                    "freed twice" => {
                        blocks.dealloc(p, l);
                        blocks.dealloc(p, l);
                    }
                    "written behind its end" => {
                        p.add(l.size()).write(0);
                        blocks.dealloc(p, l);
                    }
                    "written before its beginning" => {
                        p.sub(PAGE).write(0);
                        blocks.dealloc(p, l);
                    }
                    "written after it was freed" => {
                        blocks.dealloc(p, l);
                        p.add(5000).write(0);
                        blocks.alloc(l);
                    }
                    "freed with another size" => {
                        blocks.dealloc(p, Layout::from_size_align(l.size() - 1, 16).unwrap());
                    }
                    // these two have no message
                    "far behind" => p.add(pages(l.size()).unwrap()).write(0),
                    "gone" => {
                        let big = Layout::from_size_align(IDLE_BYTES + 1, 16).unwrap();
                        let p = blocks.alloc(big);
                        blocks.dealloc(p, big);
                        std::hint::black_box(p.read_volatile());
                    }
                    _ => {}
                }
            }
            return;
        }
        let run = |which: &str| {
            let exe = std::env::current_exe().unwrap();
            let args = [NAME, "--exact", "--nocapture"];
            std::process::Command::new(exe).args(args).env(WHICH, which).output().unwrap()
        };
        assert!(run("none").status.success());
        for which in [
            "freed twice",
            "written behind its end",
            "written before its beginning",
            "written after it was freed",
            "freed with another size",
            "far behind",
            "gone",
        ] {
            let o = run(which);
            let text = String::from_utf8_lossy(&o.stderr);
            assert!(!o.status.success(), "{which}: not found");
            assert!(matches!(which, "far behind" | "gone") || text.contains(which), "{which}: {text}");
        }
    }
}
