//! What to leave out of a stream that is too large for the way when no encoder can make it
//! smaller (`-c copy`): first the pictures that no other one needs, then all up to the next key
//! picture. What arrives is whole, and not late.
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    Key,
    /// Others are made from it.
    Needed,
    Free,
}

/// So many seconds of what the way can take may wait: before a picture that nobody needs, and
/// before any other. (More would fill the time up to the next key picture better, but whoever
/// watches would see it later.)
const FREE: f64 = 0.3;
const MOST: f64 = 0.8;

#[derive(Default)]
pub struct Fit {
    /// Bits that the way has not had time for yet, and since when that is so.
    level: f64,
    at: Option<Instant>,
    /// Nothing goes out before the next key picture.
    is_skipping: bool,
    /// Bits per second of the pictures that come: of the last seconds, and what is being counted.
    rate: f64,
    counted: (Option<Instant>, f64),
    /// Pictures left out since there was enough room, and all pictures since then.
    pub missing: (u32, u32),
}

impl Fit {
    /// Whether this picture of so many bytes goes out. `limit`: bits per second for pictures.
    pub fn takes(&mut self, limit: Option<f64>, size: usize, kind: Kind, now: Instant) -> bool {
        let bits = size as f64 * 8.0;
        let since = *self.counted.0.get_or_insert(now);
        let time = now.saturating_duration_since(since).as_secs_f64();
        if time >= 4.0 {
            self.rate = self.counted.1 / time;
            self.counted = (Some(now), 0.0);
        }
        self.counted.1 += bits;
        let passed = self.at.replace(now).map_or(0.0, |a| now.saturating_duration_since(a).as_secs_f64());
        let takes = match limit {
            Some(limit) => {
                self.level = (self.level - passed * limit).max(0.0);
                let wait = self.level / limit.max(1.0);
                match kind {
                    Kind::Key => wait <= MOST,
                    _ if self.is_skipping => false,
                    Kind::Free if wait > FREE => {
                        self.missing.0 += 1;
                        self.missing.1 += 1;
                        return false;
                    }
                    _ => wait <= MOST,
                }
            }
            None => {
                self.level = 0.0;
                kind == Kind::Key || !self.is_skipping
            }
        };
        self.is_skipping = !takes;
        if limit.is_some() || self.is_skipping {
            self.missing.0 += !takes as u32;
            self.missing.1 += 1;
        }
        if takes && limit.is_some() {
            self.level += bits;
        }
        takes
    }

    /// Bits per second of the whole stream; 0: not known yet.
    pub fn rate(&self) -> f64 {
        self.rate
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    /// Ten seconds of 4 Mbit/s, a key picture every two; every other picture is needed by nobody
    /// if `free`. What went out, as (time, kind, size).
    fn run(limit: impl Fn(f64) -> Option<f64>, free: bool) -> (Vec<(usize, Kind)>, f64, Fit) {
        let (begun, mut f, mut out, mut bits) = (Instant::now(), Fit::default(), Vec::new(), 0.0);
        for i in 0..300 {
            let t = i as f64 / 30.0;
            let (kind, size) = match i % 60 {
                0 => (Kind::Key, 80_000),
                n if free && n % 2 == 1 => (Kind::Free, 8_000),
                _ => (Kind::Needed, if free { 22_000 } else { 15_000 }),
            };
            if f.takes(limit(t), size, kind, begun + Duration::from_secs_f64(t)) {
                out.push((i, kind));
                bits += size as f64 * 8.0;
            }
        }
        (out, bits / 10.0, f)
    }

    #[test]
    fn everything_or_what_fits() {
        let (out, _, f) = run(|_| None, true);
        assert_eq!((out.len(), f.missing), (300, (0, 0)));
        assert!((3.8e6..4.2e6).contains(&f.rate()), "{}", f.rate());
        // a bit too large: only the free ones are missing
        let (out, bits, f) = run(|_| Some(3.4e6), true);
        assert_eq!(out.iter().filter(|o| o.1 == Kind::Needed).count(), 145);
        assert!(bits < 3.8e6 && (20..150).contains(&f.missing.0), "{bits} {:?}", f.missing);
        // much too large: the beginning of each group, without holes
        for free in [true, false] {
            let (out, bits, f) = run(|_| Some(1.5e6), free);
            assert!((0.8e6..1.6e6).contains(&bits), "{bits}");
            assert_eq!(out.iter().filter(|o| o.1 == Kind::Key).count(), 5);
            assert_eq!(f.missing, (300 - out.len() as u32, 300));
            let needed: Vec<_> = out.iter().filter(|o| o.1 != Kind::Free).map(|o| o.0).collect();
            let step = 1 + free as usize;
            assert!(needed.windows(2).all(|w| w[1] - w[0] == step || w[1] % 60 == 0), "{needed:?}");
        }
    }

    #[test]
    fn room_again_in_the_middle_of_a_group() {
        let (out, _, _) = run(|t| (t < 5.0).then_some(1e6), false);
        assert!(!out.iter().any(|o| (150..180).contains(&o.0)), "not before the next key picture");
        assert_eq!(out.iter().filter(|o| o.0 >= 180).count(), 120);
    }
}
