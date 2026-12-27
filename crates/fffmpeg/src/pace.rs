//! `-re` and `-readrate`: reading an input no faster than a multiple of real time.
//!
//! A packet is released when the clock has reached its timestamp, counted from the start of
//! the input and not from the packet before, so errors of single waits do not add up. Two
//! settings of ffmpeg shape the start and the time behind a stall: the input may run
//! `burst` ahead of the clock (0.5 s), and an input that fell behind catches up at a
//! slightly higher rate instead of all at once, which a streaming server would see as a
//! burst.
use std::time::Duration;

/// Behind the clock by more than this counts as having fallen behind.
const LAG: f64 = 0.3;

pub struct Pacer {
    rate: f64,
    burst: f64,
    catchup: f64,
    /// Timestamp of the first packet (seconds).
    first: Option<f64>,
    /// While catching up: where on the clock and in the media that began (seconds).
    behind: Option<(f64, f64)>,
}

impl Pacer {
    /// `catchup`: `None` for ffmpeg's default, 5 % above the rate.
    pub fn new(rate: f64, burst: f64, catchup: Option<f64>) -> Pacer {
        let catchup = catchup.unwrap_or(rate * 1.05).max(rate);
        Pacer { rate, burst: burst.max(0.0), catchup, first: None, behind: None }
    }

    /// How long to hold back a packet with timestamp `ts_us`, when `elapsed` has passed
    /// since reading began.
    pub fn wait(&mut self, ts_us: i64, elapsed: Duration) -> Duration {
        let (ts, now) = (ts_us as f64 / 1e6, elapsed.as_secs_f64());
        // (what a seek delivers in front of the position is not held back)
        let media = ts - *self.first.get_or_insert(ts.max(0.0));
        // The clock time at which the packet is due without any delay.
        let due = ((media - self.burst) / self.rate).max(0.0);
        if self.behind.is_none() && now - due > LAG && due > 0.0 {
            self.behind = Some((now, media));
        }
        if let Some((since, from)) = self.behind {
            let at = since + (media - from) / self.catchup;
            if at > due {
                return Duration::from_secs_f64((at - now).max(0.0));
            }
            self.behind = None;
        }
        Duration::from_secs_f64((due - now).max(0.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Run packets of 40 ms through a pacer against a simulated clock. Returns the clock
    /// time at which each one is released.
    fn run(p: &mut Pacer, n: i64, stall: impl Fn(i64) -> f64) -> Vec<f64> {
        let mut now = 0.0;
        (0..n)
            .map(|i| {
                now += p.wait(1_000_000 + i * 40_000, Duration::from_secs_f64(now)).as_secs_f64();
                now += stall(i);
                now
            })
            .collect()
    }

    #[test]
    fn real_time_without_drift() {
        // every wait oversleeps by 2 ms
        let t = run(&mut Pacer::new(1.0, 0.5, None), 25 * 3600, |_| 0.002);
        assert!(t[12] < 0.05, "the burst: {}", t[12]);
        let end = 3600.0 - 0.04 - 0.5;
        assert!((t.last().unwrap() - end).abs() < 0.01, "{}", t.last().unwrap());
        let t = run(&mut Pacer::new(2.0, 0.0, None), 1001, |_| 0.0);
        assert!((t[1000] - 20.0).abs() < 1e-6);
    }

    #[test]
    fn catches_up_without_a_burst() {
        // three seconds of stall after ten seconds
        let t = run(&mut Pacer::new(1.0, 0.5, None), 25 * 120, |i| if i == 250 { 3.0 } else { 0.0 });
        let gaps: Vec<f64> = t[251..].windows(2).map(|w| w[1] - w[0]).collect();
        assert!(gaps.iter().all(|g| *g > 0.037), "smallest gap {:?}", gaps.iter().cloned().fold(1.0, f64::min));
        // three seconds at 5 % more take a minute, then it is on time again
        assert!((t[25 * 119] - (119.0 - 0.5)).abs() < 0.01, "{}", t[25 * 119]);
        assert!(t[25 * 40] - (40.0 - 0.5) > 1.0);
    }

    #[test]
    fn a_slow_source_is_not_held_back() {
        // every packet arrives late: a live input read with -re
        let mut p = Pacer::new(1.0, 0.5, None);
        for i in 0..1000i64 {
            let now = i as f64 * 0.04 + 5.0;
            assert!(p.wait(i * 40_000, Duration::from_secs_f64(now)).as_secs_f64() < 0.002);
        }
    }
}
