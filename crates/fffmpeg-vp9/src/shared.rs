//! Memory that several threads write, each its own part.
use std::cell::UnsafeCell;

/// A slice whose elements are reached through raw pointers.
///
/// Who writes which element when is agreed on elsewhere: tiles of a frame own disjoint columns of
/// blocks, and rows of a picture are read by others only after they were announced as final
/// (`Progress`).
pub struct Shared<T>(Box<[UnsafeCell<T>]>);

// SAFETY: access is through raw pointers whose users keep to the agreement above.
unsafe impl<T: Send> Send for Shared<T> {}
// SAFETY: as above.
unsafe impl<T: Send + Sync> Sync for Shared<T> {}

impl<T: Copy + Default> Shared<T> {
    pub fn new(n: usize) -> Shared<T> {
        Shared((0..n).map(|_| UnsafeCell::new(T::default())).collect())
    }
}

impl<T> Shared<T> {
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    #[inline(always)]
    pub fn ptr(&self) -> *mut T {
        // (`UnsafeCell<T>` is laid out like `T`)
        self.0.as_ptr() as *mut T
    }
    /// # Safety
    /// `i` is in range and nobody writes the element meanwhile.
    #[inline(always)]
    pub unsafe fn at(&self, i: usize) -> &T {
        debug_assert!(i < self.0.len());
        // SAFETY: by the caller.
        unsafe { &*self.ptr().add(i) }
    }
    /// # Safety
    /// `i` is in range and the element is the caller's alone.
    #[inline(always)]
    pub unsafe fn set(&self, i: usize, v: T) {
        debug_assert!(i < self.0.len());
        // SAFETY: by the caller.
        unsafe { self.ptr().add(i).write(v) }
    }
    /// # Safety
    /// The range is within the slice, and nobody writes it meanwhile.
    #[inline(always)]
    pub unsafe fn slice(&self, at: usize, n: usize) -> &[T] {
        debug_assert!(at + n <= self.0.len());
        // SAFETY: by the caller.
        unsafe { std::slice::from_raw_parts(self.ptr().add(at), n) }
    }
    pub fn get_mut(&mut self) -> &mut [T] {
        // SAFETY: exclusive access.
        unsafe { std::slice::from_raw_parts_mut(self.ptr(), self.0.len()) }
    }
}
