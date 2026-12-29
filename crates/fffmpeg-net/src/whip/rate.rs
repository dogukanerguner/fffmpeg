//! How much the network can take. The server says when each packet has arrived (transport-wide
//! congestion control, draft-holmer-rmcat-transport-wide-cc-extensions-01), or what it thinks
//! of the matter itself (REMB, draft-alvestrand-rmcat-remb-03).
//!
//! There is no limit until packets begin to wait in a queue on the way or get lost. Then it is
//! what has come through, less a bit so that the queue empties, and from there it rises again.
use std::collections::VecDeque;
use std::time::{Duration, Instant};

/// One judgement in this time.
const WINDOW: Duration = Duration::from_millis(500);
/// Packets that wait longer than this all the time stand in a queue (seconds).
const QUEUE: f64 = 0.06;
/// After a change the encoder and the queue need so long until the next one can be judged.
const SETTLE: Duration = Duration::from_millis(1500);
/// Less lost than this is let pass.
const LOSS: f64 = 0.04;
/// This many packets are looked at for that, and at least for so many windows: key pictures lose
/// more than others.
const SAMPLE: (u32, u32) = (100, 4);
/// When fewer bits do not help against the losses, it is not tried again within this time.
const RANDOM: Duration = Duration::from_secs(60);
/// The shortest way is looked for anew in this time, because clocks differ and ways change.
const SHORTEST: Duration = Duration::from_secs(20);
/// Never less (bits per second).
const LEAST: f64 = 100_000.0;

/// Whether each packet from the first number on has arrived, and when (seconds of a clock that
/// begins anew at `CYCLE`).
#[derive(Debug, PartialEq)]
pub struct Arrivals {
    pub first: u16,
    pub times: Vec<Option<f64>>,
}

/// The time of a report has 24 bits and counts 64 ms.
const CYCLE: f64 = (1u32 << 24) as f64 * 0.064;

impl Arrivals {
    /// 3.1, from the first number on.
    pub fn parse(b: &[u8]) -> Option<Arrivals> {
        let [f0, f1, n0, n1, t0, t1, t2, _, rest @ ..] = b else { return None };
        let count = u16::from_be_bytes([*n0, *n1]) as usize;
        let mut time = u32::from_be_bytes([0, *t0, *t1, *t2]) as f64 * 0.064;
        let (mut rest, mut kinds) = (rest, Vec::with_capacity(count));
        while kinds.len() < count {
            let ([a, b], more) = rest.split_first_chunk()?;
            rest = more;
            let c = u16::from_be_bytes([*a, *b]);
            match c >> 14 {
                0 | 1 => kinds.extend(std::iter::repeat_n(c >> 13 & 3, (c & 0x1fff).max(1) as usize)),
                2 => kinds.extend((0..14).rev().map(|i| c >> i & 1)),
                _ => kinds.extend((0..7).rev().map(|i| c >> (2 * i) & 3)),
            }
        }
        kinds.truncate(count);
        let mut times = Vec::with_capacity(count);
        for k in kinds {
            let step = match k {
                1 => {
                    let ([a], more) = rest.split_first_chunk()?;
                    rest = more;
                    *a as f64
                }
                2 => {
                    let (d, more) = rest.split_first_chunk()?;
                    rest = more;
                    i16::from_be_bytes(*d) as f64
                }
                _ => {
                    times.push(None);
                    continue;
                }
            };
            time += step * 0.00025;
            times.push(Some(time));
        }
        Some(Arrivals { first: u16::from_be_bytes([*f0, *f1]), times })
    }
}

/// The bitrate in a message of REMB (from `REMB` on).
pub fn remb(b: &[u8]) -> Option<f64> {
    let [b'R', b'E', b'M', b'B', _, x, y, z, ..] = b else { return None };
    let mantissa = u32::from_be_bytes([0, x & 3, *y, *z]);
    Some(mantissa as f64 * 2f64.powi((x >> 2) as i32))
}

/// Since the last judgement.
#[derive(Default)]
struct Window {
    since: Option<Instant>,
    arrived: u32,
    lost: u32,
    bits: f64,
    /// Sent without a number of its own, so that nobody says whether it has arrived.
    unnumbered: f64,
    /// The first and the last arrival, and the shortest time that a packet took.
    times: Option<(f64, f64, f64)>,
}

pub struct Rate {
    /// Packets that nothing has been heard of yet: when, how long. They are numbered without gaps.
    way: VecDeque<(Instant, usize)>,
    next: u16,
    begun: Instant,
    window: Window,
    /// Packets lost, all of them, windows, and the sum of what got through (bits/s in each), over a
    /// longer time: a few say little.
    losses: (u32, u32, u32, f64),
    /// The shortest time that a packet took, now and in the time before, and since when.
    shortest: [f64; 2],
    turned: Instant,
    /// Of the clock of the arrivals.
    last_arrival: Option<f64>,
    cycles: f64,
    limit: Option<f64>,
    /// Bits per second at the last cut: there it goes on slowly.
    knee: f64,
    changed: Option<Instant>,
    /// Windows in a row in which it went on above that.
    clear: u32,
    /// The queue at the last cut (seconds).
    queue: f64,
    /// Since there is a limit, packets have waited in a queue.
    waited: bool,
    /// Cuts because of losses: how many there were before the first and the last one, and the
    /// limit then.
    trial: Option<(f64, f64, Option<f64>)>,
    /// Losses that fewer bits do not help against: since when, how many.
    random: Option<(Instant, f64)>,
    /// What was sent lately, for servers that only tell a number.
    sent: (Instant, f64, f64),
}

impl Rate {
    pub fn new(now: Instant) -> Rate {
        Rate {
            way: VecDeque::new(),
            next: 0,
            begun: now,
            window: Window::default(),
            losses: (0, 0, 0, 0.0),
            shortest: [f64::MAX; 2],
            turned: now,
            last_arrival: None,
            cycles: 0.0,
            limit: None,
            knee: 0.0,
            changed: None,
            clear: 0,
            queue: f64::MAX,
            waited: false,
            trial: None,
            random: None,
            sent: (now, 0.0, 0.0),
        }
    }

    /// Bits per second that get through, everything included; `None`: as many as we like.
    pub fn limit(&self) -> Option<f64> {
        self.limit
    }

    /// The limit is above everything that will ever be sent.
    pub fn release(&mut self) {
        (self.limit, self.waited) = (None, false);
    }

    /// A packet goes out again just as it was.
    pub fn sent_again(&mut self, size: usize) {
        self.window.unnumbered += size as f64 * 8.0;
    }

    /// Packets get lost because there are too many of them.
    pub fn is_tight(&self) -> bool {
        // (not while it is only being tried whether fewer packets help)
        self.queue < f64::MAX || self.limit.is_some() && self.random.is_none() && self.trial.is_none()
    }

    /// The way is too narrow for certain, since packets have waited, and it stays so until the limit
    /// is gone. (Losses alone say that only if fewer bits have been tried, which needs an encoder.)
    pub fn is_narrow(&self) -> bool {
        self.waited && self.limit.is_some()
    }

    /// A packet goes out: its number.
    pub fn sent(&mut self, size: usize, now: Instant) -> u16 {
        if self.way.len() >= 1 << 14 {
            self.way.pop_front();
        }
        self.way.push_back((now, size));
        let n = self.next;
        self.next = n.wrapping_add(1);
        let (since, bits, _) = &mut self.sent;
        *bits += size as f64 * 8.0;
        let time = now.saturating_duration_since(*since).as_secs_f64();
        if time >= 1.0 {
            self.sent = (now, 0.0, *bits / time);
        }
        n
    }

    pub fn arrivals(&mut self, a: &Arrivals, now: Instant) {
        // (ours that are still on the list begin with this number)
        let oldest = self.next.wrapping_sub(self.way.len() as u16);
        let skip = a.first.wrapping_sub(oldest) as i16;
        if skip > 0 {
            // a report was lost: nobody knows what happened to these
            self.way.drain(..(skip as usize).min(self.way.len()));
        }
        for t in a.times.iter().skip(usize::from(skip.min(0).unsigned_abs())) {
            let Some((when, size)) = self.way.pop_front() else { break };
            let w = &mut self.window;
            let Some(t) = t else {
                w.lost += 1;
                continue;
            };
            if self.last_arrival.is_some_and(|l| t - l < -CYCLE / 2.0) {
                self.cycles += CYCLE;
            }
            self.last_arrival = Some(*t);
            let t = t + self.cycles;
            let took = t - when.saturating_duration_since(self.begun).as_secs_f64();
            w.arrived += 1;
            w.bits += size as f64 * 8.0;
            let (first, last, least) = w.times.unwrap_or((t, t, took));
            w.times = Some((first.min(t), last.max(t), least.min(took)));
        }
        let since = *self.window.since.get_or_insert(now);
        if now.saturating_duration_since(since) >= WINDOW && self.window.arrived + self.window.lost >= 10 {
            let w = std::mem::take(&mut self.window);
            self.window.since = Some(now);
            self.judge(w, now);
        }
    }

    fn judge(&mut self, w: Window, now: Instant) {
        let Some((first, last, least)) = w.times else { return };
        if now.saturating_duration_since(self.turned) >= SHORTEST {
            (self.shortest, self.turned) = ([f64::MAX, self.shortest[0]], now);
        }
        self.shortest[0] = self.shortest[0].min(least);
        let queue = least - self.shortest[0].min(self.shortest[1]);
        let share = w.arrived as f64 / (w.arrived + w.lost) as f64;
        let through = (w.bits + w.unnumbered * share) / (last - first).max(WINDOW.as_secs_f64() * 0.8);
        let settled = self.changed.is_none_or(|c| now.saturating_duration_since(c) >= SETTLE);
        if queue > QUEUE {
            if settled {
                self.trial = None;
                let before = std::mem::replace(&mut self.queue, queue);
                if queue < before * 0.8 && before < f64::MAX {
                    // It gets shorter: that takes its time.
                    self.changed = Some(now);
                    return;
                }
                // What got through at any time since it began is what the way can take. (Repetitions
                // without a number do not count for that: nobody knows how many arrived.)
                let sure = w.bits / (last - first).max(WINDOW.as_secs_f64() * 0.8);
                let (through, knee) = match before < f64::MAX {
                    true => (sure.max(self.knee), sure.max(self.knee)),
                    false => (through, sure),
                };
                // (the longer the queue is, the more room it needs to get empty)
                let mut to = through * (0.9 - queue / 3.0).clamp(0.5, 0.85);
                if before < f64::MAX {
                    to = to.min(self.limit.unwrap_or(to) * 0.85);
                }
                self.cut(to, knee, now);
                self.waited = true;
            }
            return;
        }
        if std::mem::replace(&mut self.queue, f64::MAX) < f64::MAX {
            // It is gone: no need to be that careful any more.
            self.limit = self.limit.map(|l| l.max(self.knee * 0.8));
            self.changed = Some(now);
            return;
        }
        if !settled {
            self.losses = (0, 0, 0, 0.0);
            return;
        }
        let (lost, all, windows, sum) = self.losses;
        self.losses = (lost + w.lost, all + w.lost + w.arrived, windows + 1, sum + through);
        if self.losses.1 >= SAMPLE.0 && self.losses.2 >= SAMPLE.1 {
            let loss = self.losses.0 as f64 / self.losses.1 as f64;
            // (single windows have a key picture in them or not)
            let through = self.losses.3 / self.losses.2 as f64;
            self.losses = (0, 0, 0, 0.0);
            let (first, last, full) = self.trial.take().unwrap_or((f64::MAX, f64::MAX, self.limit));
            if loss > first * 0.6 {
                // They have nothing to do with us.
                (self.limit, self.random) = (full, Some((now, loss)));
                self.waited &= full.is_some();
            } else if loss > last * 0.6 {
                // Nor has what is left of them.
                self.random = Some((now, loss));
            }
            if loss > LOSS && !self.is_random(loss, now) {
                self.trial = Some((if first == f64::MAX { loss } else { first }, loss, full));
                // An encoder that sends less than it may for the moment is no measure.
                let to = through.max(self.limit.map_or(0.0, |l| l * 0.75));
                self.cut(to * 0.95, to, now);
                return;
            }
        }
        let loss = w.lost as f64 / (w.lost + w.arrived) as f64;
        if loss > LOSS && !self.is_random(loss, now) {
            return;
        }
        let is_clean = loss < 0.01;
        if !is_clean {
            self.clear = 0;
        }
        if let Some(l) = &mut self.limit {
            // Slowly where it was too much the last time. Who gets past that without a queue has more
            // room than before: then faster with every window.
            *l *= match *l / self.knee {
                0.0..0.85 => 1.08,
                0.85..1.1 => 1.03,
                _ if !is_clean => 1.05,
                _ => {
                    self.clear += 1;
                    1.02 + 0.04 * self.clear.min(7) as f64
                }
            };
        }
    }

    fn is_random(&self, loss: f64, now: Instant) -> bool {
        // (more than that is something new)
        self.random.is_some_and(|(r, l)| now.saturating_duration_since(r) < RANDOM && loss < l * 1.5 + 0.03)
    }

    fn cut(&mut self, to: f64, knee: f64, now: Instant) {
        self.limit = Some(self.limit.map_or(to, |l| l.min(to)).max(LEAST));
        (self.knee, self.changed, self.random, self.clear) = (knee, Some(now), None, 0);
    }

    /// The server has an opinion. It knows only what it gets, so that a number above that is no limit.
    pub fn told(&mut self, bits: f64, now: Instant) {
        let sending = self.sent.2;
        if sending <= 0.0 || bits <= 0.0 {
            return;
        }
        let time = self.changed.map_or(1.0, |c| now.saturating_duration_since(c).as_secs_f64());
        self.changed = Some(now);
        if bits < sending {
            self.limit = Some(self.limit.map_or(bits, |l| l.min(bits)).max(LEAST));
        } else if let Some(l) = &mut self.limit {
            *l = (*l * (1.0 + 0.08 * time.min(1.0))).max(bits);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages() {
        // three of one kind, a vector of one bit, a vector of two
        let all = [
            &[0xff, 0xfe, 0, 24, 0, 0, 100, 7][..],
            &[0x20, 3],
            &[0x80 | 0x20, 0],
            &[0xc0 | 0x20, 0],
            &[4, 8, 0, 40],
            &[0xff, 0xf8],
        ]
        .concat();
        let a = Arrivals::parse(&all).unwrap();
        assert_eq!((a.first, a.times.len()), (65_534, 24));
        let there: Vec<_> = a.times.iter().enumerate().filter_map(|(i, t)| t.map(|t| (i, t))).collect();
        let near = |a: f64, b: f64| (a - b).abs() < 1e-9;
        assert_eq!(there.iter().map(|t| t.0).collect::<Vec<_>>(), [0, 1, 2, 3, 17]);
        assert!(near(there[0].1, 6.401) && near(there[2].1, 6.403) && near(there[3].1, 6.413), "{there:?}");
        assert!(near(there[4].1, 6.411), "back in time");
        for n in 0..all.len() {
            assert!(Arrivals::parse(&all[..n]).is_none(), "{n}");
        }
        assert_eq!(remb(&[b'R', b'E', b'M', b'B', 1, 0x0a, 0x12, 0x34]), Some((0x21234 * 4) as f64));
        assert_eq!(remb(b"REM"), None);
    }

    /// A way with `room` bits per second (by the second), a queue of `most` seconds and random
    /// losses, and an encoder that wants 4 Mbit/s and answers half a second late. Returns the
    /// rate sent and the longest wait in each second.
    fn simulate(seconds: usize, most: f64, random: u32, room: impl Fn(usize) -> f64) -> Vec<(f64, f64)> {
        let start = Instant::now();
        let mut r = Rate::new(start);
        let (mut free, mut x, mut report) = (0.0f64, 1u32, Vec::new());
        let mut rest = 0.0;
        let (mut late, mut result) = (VecDeque::from([4e6; 15]), Vec::new());
        for second in 0..seconds {
            let (mut sent, mut wait) = (0.0, 0.0f64);
            for f in 0..30 {
                let t = second as f64 + f as f64 / 30.0;
                late.push_back(r.limit().unwrap_or(4e6).min(4e6));
                let rate = late.pop_front().unwrap();
                // (a key picture every two seconds is five times as long)
                rest += rate / 30.0 / 9600.0 * if second % 2 == 0 && f == 0 { 5.0 } else { 0.93 };
                let count = rest as usize;
                rest -= count as f64;
                for i in 0..count {
                    let at = t + i as f64 * 0.0001;
                    let n = r.sent(1200, start + Duration::from_secs_f64(at));
                    sent += 9600.0;
                    let queue = (free - at).max(0.0);
                    (x, wait) = (x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223), wait.max(queue));
                    let gone = queue > most || (x >> 8) % 100 < random;
                    if !gone {
                        free = at + queue + 9600.0 / room(second);
                    }
                    // (its clock runs a bit faster)
                    report.push((n, (!gone).then_some((free + 0.02) * 1.0001 + 1000.0)));
                }
                if f % 3 == 2 && !report.is_empty() {
                    let first = report[0].0;
                    let times = report.drain(..).map(|(_, t)| t).collect();
                    r.arrivals(&Arrivals { first, times }, start + Duration::from_secs_f64(t + 0.03));
                }
            }
            result.push((sent, wait));
        }
        result
    }

    fn mean(all: &[(f64, f64)]) -> f64 {
        all.iter().map(|s| s.0).sum::<f64>() / all.len() as f64
    }

    #[test]
    fn enough_room() {
        let s = simulate(60, 1.0, 0, |_| 20e6);
        assert!(mean(&s) > 3.9e6, "{s:?}");
    }

    #[test]
    fn less_room_for_a_while() {
        let s = simulate(150, 2.0, 0, |s| if (20..80).contains(&s) { 1.5e6 } else { 20e6 });
        assert!((0.9e6..1.5e6).contains(&mean(&s[30..80])), "{s:?}");
        assert!(mean(&s[88..92]) > 3.7e6, "within ten seconds: {s:?}");
        let long = s[30..80].iter().filter(|s| s.1 > 0.6).count();
        assert!(long <= 5, "{long} seconds with a long queue: {s:?}");
        assert!(mean(&s[130..]) > 3.8e6, "back to the top: {s:?}");
    }

    #[test]
    fn less_room_and_a_queue_that_overflows() {
        let s = simulate(150, 0.4, 0, |s| if (20..80).contains(&s) { 1.5e6 } else { 20e6 });
        assert!((0.9e6..1.5e6).contains(&mean(&s[30..80])), "{s:?}");
        assert!(mean(&s[130..]) > 3.8e6, "back to the top: {s:?}");
    }

    #[test]
    fn a_short_queue_that_loses() {
        let s = simulate(120, 0.05, 0, |_| 2e6);
        assert!((1.2e6..2.3e6).contains(&mean(&s[30..])), "{s:?}");
    }

    #[test]
    fn losses_that_are_not_ours() {
        let s = simulate(180, 1.0, 10, |_| 20e6);
        assert!(mean(&s) > 3.6e6, "{s:?}");
    }

    /// Some of the limits are found by chance: with little to go by, no cut may be for good.
    #[test]
    fn few_packets_and_random_losses() {
        let start = Instant::now();
        let (mut r, mut x, mut worst) = (Rate::new(start), 7u32, f64::MAX);
        for i in 0..1800u64 {
            // ten packets in a tenth of a second: 0.96 Mbit/s
            let now = start + Duration::from_millis(i * 100);
            let first = r.sent(1200, now);
            for _ in 1..10 {
                r.sent(1200, now);
            }
            let times = (0..10).map(|n| {
                x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((x >> 8) % 10 != 0).then_some(i as f64 * 0.1 + n as f64 * 0.009 + 0.02)
            });
            r.arrivals(&Arrivals { first, times: times.collect() }, now + Duration::from_millis(95));
            worst = r.limit().unwrap_or(f64::MAX).min(worst);
            assert!(!r.is_narrow(), "nothing waits here");
        }
        assert!(worst > 5e5, "{worst}");
        assert!(r.limit().is_none_or(|l| l > 9e5), "{:?}", r.limit());
    }

    #[test]
    fn a_number() {
        let start = Instant::now();
        let mut r = Rate::new(start);
        for i in 0..30u64 {
            let now = start + Duration::from_millis(i * 100);
            r.sent(12_500, now);
            // (a megabit per second is sent)
            r.told(if i < 20 { 2e6 } else { 6e5 }, now);
        }
        assert_eq!(r.limit(), Some(6e5));
    }
}
