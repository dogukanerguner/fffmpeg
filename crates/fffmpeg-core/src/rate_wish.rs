//! Fewer bits while the network has no room for them: an output says how much it can take,
//! and the video encoder in front of it goes down to that and up again.
use crate::options::Options;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// The option by which an encoder finds the output: any name that both have. (The output gets it
/// as `force_key::REQUESTS`; encoders have this one only if the output can ask for fewer bits.)
pub const WISHES: &str = "rate_wishes";

/// What an output and its video encoder tell each other, in bits per second.
#[derive(Default)]
pub struct Shared {
    /// By the output: the most that gets through; 0: no limit.
    pub limit: AtomicU64,
    /// By the encoder: the rate it was set up for; 0: none that can change its rate.
    pub full: AtomicU64,
}

/// `name`: the value of the option [`WISHES`].
pub fn shared(name: &str) -> Arc<Shared> {
    static ALL: Mutex<Option<HashMap<String, Arc<Shared>>>> = Mutex::new(None);
    let mut all = ALL.lock().unwrap_or_else(|e| e.into_inner());
    let all = all.get_or_insert_default();
    all.retain(|n, f| n == name || Arc::strong_count(f) > 1);
    all.entry(name.to_string()).or_default().clone()
}

/// The encoder's end.
pub struct RateWish {
    shared: Option<Arc<Shared>>,
    full: u64,
    now: u64,
}

impl RateWish {
    /// `full`: the rate that the options ask for, 0 if the encoder has none or cannot change it.
    pub fn new(options: &Options, full: u64) -> RateWish {
        let shared = options.get(WISHES).filter(|_| full > 0).map(shared);
        if let Some(s) = &shared {
            s.full.store(full, Ordering::Relaxed);
        }
        RateWish { shared, full, now: full }
    }

    /// The part of the full rate at which the encoder is to go on, if it is to change.
    pub fn changed(&mut self) -> Option<f64> {
        let limit = self.shared.as_ref()?.limit.load(Ordering::Relaxed);
        let new = if limit == 0 { self.full } else { limit.min(self.full) };
        // (small steps are not worth the trouble, but it must come back to the top)
        if new == self.now || new != self.full && new.abs_diff(self.now) * 50 < self.now {
            return None;
        }
        self.now = new;
        Some(new as f64 / self.full as f64)
    }
}

impl Drop for RateWish {
    fn drop(&mut self) {
        if let Some(s) = &self.shared {
            s.full.store(0, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn down_and_up() {
        let mut o = Options::new();
        assert_eq!(RateWish::new(&o, 1000).changed(), None);
        o.set(WISHES, "a rate");
        let mut w = RateWish::new(&o, 1000);
        let s = shared("a rate");
        assert_eq!((s.full.load(Ordering::Relaxed), w.changed()), (1000, None));
        let mut set = |n| {
            s.limit.store(n, Ordering::Relaxed);
            w.changed()
        };
        assert_eq!([500, 505, 2000, 990, 0].map(&mut set), [Some(0.5), None, Some(1.0), None, None]);
        drop(w);
        assert_eq!(s.full.load(Ordering::Relaxed), 0);
    }
}
