//! Memory that several threads write, each its own part.
use crate::watch::Watch;
use std::cell::UnsafeCell;

/// A slice whose elements are reached through raw pointers.
///
/// Who writes which element when is agreed on in [`crate::watch`]. Accesses to single elements and `own` are
/// checked against that in debug builds, if the slice is a watched one; who uses `ptr` has to do it.
pub struct Shared<T> {
    data: Box<[UnsafeCell<T>]>,
    pub watch: Watch,
}

// SAFETY: access is through raw pointers whose users keep to the agreement above.
unsafe impl<T: Send> Send for Shared<T> {}
// SAFETY: as above.
unsafe impl<T: Send + Sync> Sync for Shared<T> {}

impl<T: Copy + Default> Shared<T> {
    pub fn new(n: usize) -> Shared<T> {
        Shared { data: (0..n).map(|_| UnsafeCell::new(T::default())).collect(), watch: Watch::default() }
    }

    /// One whose accesses are checked. `zeros`: elements may be read before they are written.
    pub fn watched(n: usize, zeros: bool) -> Shared<T> {
        Shared { watch: Watch::new(n, zeros), ..Shared::new(n) }
    }
}

impl<T> Shared<T> {
    pub fn len(&self) -> usize {
        self.data.len()
    }
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }
    #[inline(always)]
    pub fn ptr(&self) -> *mut T {
        // (`UnsafeCell<T>` is laid out like `T`)
        self.data.as_ptr() as *mut T
    }
    /// # Safety
    /// `i` is in range and nobody writes the element meanwhile.
    #[inline(always)]
    pub unsafe fn at(&self, i: usize) -> &T {
        debug_assert!(i < self.data.len());
        self.watch.read(i..i + 1);
        // SAFETY: by the caller.
        unsafe { &*self.ptr().add(i) }
    }
    /// # Safety
    /// `i` is in range and the element is the caller's alone.
    #[inline(always)]
    pub unsafe fn set(&self, i: usize, v: T) {
        debug_assert!(i < self.data.len());
        self.watch.write(i..i + 1);
        // SAFETY: by the caller.
        unsafe { self.ptr().add(i).write(v) }
    }
    /// Some elements, to read and write.
    ///
    /// # Safety
    /// The range is within the slice, and its elements are the caller's alone.
    #[inline(always)]
    pub unsafe fn own(&self, at: usize, n: usize) -> *mut T {
        debug_assert!(at + n <= self.data.len());
        self.watch.write(at..at + n);
        // SAFETY: by the caller.
        unsafe { self.ptr().add(at) }
    }
    /// # Safety
    /// The range is within the slice, and nobody writes it meanwhile.
    #[inline(always)]
    pub unsafe fn slice(&self, at: usize, n: usize) -> &[T] {
        debug_assert!(at + n <= self.data.len());
        self.watch.read(at..at + n);
        // SAFETY: by the caller.
        unsafe { std::slice::from_raw_parts(self.ptr().add(at), n) }
    }
    pub fn get_mut(&mut self) -> &mut [T] {
        // SAFETY: exclusive access.
        unsafe { std::slice::from_raw_parts_mut(self.ptr(), self.data.len()) }
    }
}
