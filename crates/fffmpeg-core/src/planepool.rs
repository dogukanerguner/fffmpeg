//! Picture planes on their way back from the encoder to the decoder.
//!
//! A decoder allocates the planes of every picture on one thread and an encoder frees them
//! on another. General allocators keep a good part of what is freed like that (macOS: some
//! 25 MiB with 720p pictures); planes that are used again cost nothing and stay in the cache.
use crate::frame::{Frame, Plane};
use std::sync::Mutex;

/// Idle planes kept per size.
const IDLE: usize = 8;
/// Sizes known at a time (luma and chroma of two streams).
const SIZES: usize = 4;
/// Smaller planes are not worth it.
const SMALLEST: usize = 64 << 10;

struct Shelf {
    size: usize,
    planes: Vec<Vec<u8>>,
}

static SHELVES: Mutex<Vec<Shelf>> = Mutex::new(Vec::new());

/// An empty vector with room for at least `size` bytes, often one that was used before.
pub fn take(size: usize) -> Vec<u8> {
    if size < SMALLEST {
        return Vec::with_capacity(size);
    }
    let mut shelves = SHELVES.lock().unwrap_or_else(|e| e.into_inner());
    match shelves.iter_mut().find(|s| s.size == size) {
        Some(s) => {
            if let Some(p) = s.planes.pop() {
                return p;
            }
        }
        None => {
            if shelves.len() == SIZES {
                // the size asked for first is the one no longer in use
                shelves.remove(0);
            }
            shelves.push(Shelf { size, planes: Vec::new() });
        }
    }
    drop(shelves);
    Vec::with_capacity(size)
}

/// The planes of a picture nobody needs any more. Kept if [`take`] is asked for their size.
pub fn give(frame: Frame) {
    let Frame::Video(v) = frame else { return };
    if v.planes.iter().all(|p| p.data.capacity() < SMALLEST) {
        return;
    }
    let mut shelves = SHELVES.lock().unwrap_or_else(|e| e.into_inner());
    for Plane { data, .. } in v.planes {
        let Some(mut data) = data.reclaim() else { continue };
        if let Some(s) = shelves.iter_mut().find(|s| s.size == data.capacity() && s.planes.len() < IDLE) {
            data.clear();
            s.planes.push(data);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::VideoFrame;

    #[test]
    fn planes_come_back() {
        let size = 200_003;
        let mut a = take(size);
        assert!(a.is_empty() && a.capacity() >= size);
        a.resize(size, 7);
        let at = a.as_ptr();
        let mut f = VideoFrame::new(crate::PixelFormat::Yuv420p, 16, 16);
        f.planes[0].data = a.into();
        give(Frame::Video(f));
        let b = take(size);
        assert!(b.is_empty() && b.as_ptr() == at);
        // the next one is new, and small ones are never kept
        let c = take(size);
        assert_ne!(c.as_ptr(), at);
        assert_eq!(take(100).capacity(), 100);
    }
}
