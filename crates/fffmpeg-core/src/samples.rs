//! The samples of a plane: a buffer of its own, or a part of a decoder's picture.
//!
//! Decoders keep pictures that later ones refer to, so they cannot give their buffers away.
//! Instead of copying every picture they lend it: the plane keeps the picture alive, and
//! whoever writes to such a plane gets a copy first.
use std::any::Any;
use std::ops::{Deref, DerefMut};
use std::sync::Arc;

pub struct Samples(Repr);

enum Repr {
    Own(Vec<u8>),
    Lent(Lent),
}

#[derive(Clone)]
struct Lent {
    start: *const u8,
    len: usize,
    _owner: Arc<dyn Any + Send + Sync>,
}

// SAFETY: the bytes are only read, and by the contract of `Samples::lent` nobody writes them.
unsafe impl Send for Lent {}
// SAFETY: as above.
unsafe impl Sync for Lent {}

impl Samples {
    /// `len` bytes from `start` on, which belong to `owner`.
    ///
    /// # Safety
    /// The bytes are initialised, and stay where they are and as they are for as long as
    /// `owner` or a clone of it exists.
    pub unsafe fn lent(start: *const u8, len: usize, owner: Arc<dyn Any + Send + Sync>) -> Samples {
        Samples(Repr::Lent(Lent { start, len, _owner: owner }))
    }

    /// Whether writing to them would copy them.
    pub fn is_lent(&self) -> bool {
        matches!(self.0, Repr::Lent(_))
    }

    /// The buffer, copied if it is not this plane's own.
    pub fn to_mut(&mut self) -> &mut Vec<u8> {
        if self.is_lent() {
            let mut own = crate::planepool::take(self.len());
            own.extend_from_slice(self);
            self.0 = Repr::Own(own);
        }
        match &mut self.0 {
            Repr::Own(v) => v,
            Repr::Lent(_) => unreachable!("copied above"),
        }
    }

    pub fn into_vec(mut self) -> Vec<u8> {
        std::mem::take(self.to_mut())
    }

    /// The buffer to use again, if it is this plane's own.
    pub fn reclaim(self) -> Option<Vec<u8>> {
        match self.0 {
            Repr::Own(v) => Some(v),
            Repr::Lent(_) => None,
        }
    }

    /// The bytes that could be written without a new allocation (none of a lent plane).
    pub fn capacity(&self) -> usize {
        match &self.0 {
            Repr::Own(v) => v.capacity(),
            Repr::Lent(_) => 0,
        }
    }

    pub fn truncate(&mut self, len: usize) {
        match &mut self.0 {
            Repr::Own(v) => v.truncate(len),
            Repr::Lent(l) => l.len = l.len.min(len),
        }
    }
}

impl Deref for Samples {
    type Target = [u8];
    #[inline]
    fn deref(&self) -> &[u8] {
        match &self.0 {
            Repr::Own(v) => v,
            // SAFETY: by the contract of `lent`; the owner is held here.
            Repr::Lent(l) => unsafe { std::slice::from_raw_parts(l.start, l.len) },
        }
    }
}

impl DerefMut for Samples {
    #[inline]
    fn deref_mut(&mut self) -> &mut [u8] {
        self.to_mut()
    }
}

impl From<Vec<u8>> for Samples {
    fn from(v: Vec<u8>) -> Samples {
        Samples(Repr::Own(v))
    }
}

impl FromIterator<u8> for Samples {
    fn from_iter<I: IntoIterator<Item = u8>>(bytes: I) -> Samples {
        Vec::from_iter(bytes).into()
    }
}

impl AsRef<[u8]> for Samples {
    fn as_ref(&self) -> &[u8] {
        self
    }
}

impl Default for Samples {
    fn default() -> Samples {
        Samples(Repr::Own(Vec::new()))
    }
}

impl Clone for Samples {
    fn clone(&self) -> Samples {
        Samples(match &self.0 {
            Repr::Own(v) => Repr::Own(v.clone()),
            Repr::Lent(l) => Repr::Lent(l.clone()),
        })
    }
}

impl std::fmt::Debug for Samples {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.deref().fmt(f)
    }
}

impl<'a> IntoIterator for &'a Samples {
    type Item = &'a u8;
    type IntoIter = std::slice::Iter<'a, u8>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a> IntoIterator for &'a mut Samples {
    type Item = &'a mut u8;
    type IntoIter = std::slice::IterMut<'a, u8>;
    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

impl PartialEq for Samples {
    fn eq(&self, other: &Samples) -> bool {
        **self == **other
    }
}

impl PartialEq<Vec<u8>> for Samples {
    fn eq(&self, other: &Vec<u8>) -> bool {
        **self == **other
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lent_samples_are_copied_before_a_write() {
        let picture: Arc<Vec<u8>> = Arc::new((0..100).collect());
        // SAFETY: the vector is not touched while it is shared.
        let mut a = unsafe { Samples::lent(picture.as_ptr().add(10), 50, picture.clone()) };
        let b = a.clone();
        assert!(a.is_lent() && b.is_lent() && a == b);
        assert_eq!(Arc::strong_count(&picture), 3);
        a[0] = 77;
        assert!(!a.is_lent() && a.len() == 50);
        assert_eq!((a[0], a[1], b[0], picture[10]), (77, 11, 10, 10));
        drop(a);
        let mut c = b.clone();
        c.truncate(3);
        assert_eq!(c.into_vec(), [10, 11, 12]);
        drop(b);
        assert_eq!(Arc::strong_count(&picture), 1);
    }
}
