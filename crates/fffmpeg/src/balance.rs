//! Holding back the inputs that are ahead.
//!
//! A muxer writes packets in the order of their time, so it has to keep what one stream
//! delivers until the slowest one has got there. Streams of one input keep together by
//! themselves, but a sound file next to a picture that takes long to encode is read and
//! encoded in a moment, and would then wait in memory as a whole. Here every muxer reports how
//! far its streams have got, and whatever feeds only streams that are ahead has to wait: the
//! reader of an input file, or a filter graph that makes its frames itself.
//!
//! Nothing can lock up: inputs that meet in a filter graph are held or let go together (one
//! may be needed for the other to get on), and the stream that is furthest behind never has
//! to wait, nor does anything it is made of.
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

/// A stream may be this far ahead of the slowest one in its output (microseconds). It only
/// has to outlast the change from one thread to the other.
const AHEAD: i64 = 500_000;
/// A pipe is read a little further when nothing at all has moved for so long: the program that
/// writes to it may be the same that writes the input everything waits for.
const STUCK: Duration = Duration::from_millis(200);
/// So many packets are read then.
const SOME: u32 = 32;

/// What a source is like.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// Read as fast as it is needed.
    File,
    /// `-re`: does not run away.
    Paced,
    /// Another program writes it.
    Pipe,
    /// Cannot wait: what is not read is lost, or the sender gives up. May also fall silent.
    Live,
}

struct Lane {
    /// Subtitles and data, which nobody waits for.
    sparse: bool,
    ended: bool,
    /// How far it is (microseconds); nothing has come yet: `None`.
    at: Option<i64>,
    /// The sources it is made of.
    of: Vec<usize>,
}

struct State {
    outputs: Vec<Vec<Lane>>,
    /// Counts the packets that arrive.
    moves: u64,
}

pub struct Balance {
    kinds: Vec<Kind>,
    held: Vec<AtomicBool>,
    state: Mutex<State>,
    changed: Condvar,
    stop: Box<dyn Fn() -> bool + Send + Sync>,
}

/// Sources and streams, collected while the conversion is planned.
pub struct Plan {
    /// Inputs that meet in a graph share a source.
    group: Vec<usize>,
    kinds: Vec<Kind>,
    outputs: Vec<Vec<Lane>>,
}

impl Plan {
    /// `inputs`: the input files.
    pub fn new(inputs: Vec<Kind>, outputs: usize) -> Plan {
        Plan { group: (0..inputs.len()).collect(), kinds: inputs, outputs: (0..outputs).map(|_| Vec::new()).collect() }
    }

    /// These input files are needed together.
    pub fn join(&mut self, files: impl IntoIterator<Item = usize>) {
        let mut files = files.into_iter();
        let Some(first) = files.next() else { return };
        for f in files {
            let (a, b) = (self.group[first], self.group[f]);
            self.group.iter_mut().filter(|g| **g == b).for_each(|g| *g = a);
        }
    }

    /// One more source, which is no input file.
    pub fn source(&mut self) -> usize {
        self.kinds.push(Kind::File);
        self.group.push(self.kinds.len() - 1);
        self.kinds.len() - 1
    }

    /// The next stream of an output, made of `sources`.
    pub fn stream(&mut self, output: usize, sparse: bool, sources: Vec<usize>) {
        self.outputs[output].push(Lane { sparse, ended: false, at: None, of: sources });
    }

    pub fn finish(self, stop: impl Fn() -> bool + Send + Sync + 'static) -> Arc<Balance> {
        let Plan { group, mut kinds, mut outputs } = self;
        // The most careful treatment that one of them needs counts for all.
        for i in 0..kinds.len() {
            let one = |k: Kind| (0..group.len()).any(|j| group[j] == group[i] && kinds[j] == k);
            kinds[i] = [Kind::Live, Kind::Pipe, Kind::Paced].into_iter().find(|k| one(*k)).unwrap_or(Kind::File);
        }
        for lane in outputs.iter_mut().flatten() {
            let mut all: Vec<usize> =
                (0..group.len()).filter(|i| lane.of.iter().any(|s| group[*s] == group[*i])).collect();
            std::mem::swap(&mut lane.of, &mut all);
        }
        Arc::new(Balance {
            held: kinds.iter().map(|_| AtomicBool::new(false)).collect(),
            kinds,
            state: Mutex::new(State { outputs, moves: 0 }),
            changed: Condvar::new(),
            stop: Box::new(stop),
        })
    }
}

impl Balance {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Work out anew who has to wait.
    fn settle(&self, s: &State) {
        let n = self.kinds.len();
        // (streams it feeds that have to be waited for; whether one of them is behind)
        let (mut feeds, mut needed) = (vec![false; n], vec![false; n]);
        for lanes in &s.outputs {
            let open = || lanes.iter().filter(|l| !l.sparse && !l.ended);
            let last = open().map(|l| l.at.unwrap_or(i64::MIN)).min().unwrap_or(i64::MIN);
            let behind = |l: &Lane| l.at.unwrap_or(i64::MIN) <= last.saturating_add(AHEAD);
            // What a clock drives does not wait for a camera that says nothing any more.
            let live = open().any(|l| behind(l) && l.of.iter().any(|s| self.kinds[*s] == Kind::Live));
            for l in open() {
                for &i in &l.of {
                    feeds[i] = true;
                    needed[i] |= behind(l) || live && self.kinds[i] == Kind::Paced;
                }
            }
        }
        let mut woken = false;
        for i in 0..n {
            let hold = feeds[i] && !needed[i] && self.kinds[i] != Kind::Live;
            woken |= self.held[i].swap(hold, Ordering::Relaxed) && !hold;
        }
        if woken {
            self.changed.notify_all();
        }
    }

    /// A packet of a stream has reached its muxer.
    pub fn arrived(&self, output: usize, stream: usize, at: Option<i64>) {
        let mut s = self.lock();
        s.moves += 1;
        if s.outputs[output].len() < 2 {
            return;
        }
        let Some(l) = s.outputs[output].get_mut(stream).filter(|_| at.is_some()) else { return };
        if at > l.at {
            l.at = at;
            self.settle(&s);
        }
    }

    /// Nothing more comes in a stream.
    pub fn ended(&self, output: usize, stream: usize) {
        let mut s = self.lock();
        if let Some(l) = s.outputs[output].get_mut(stream) {
            l.ended = true;
        }
        self.settle(&s);
    }

    /// The muxer is gone.
    pub fn closed(&self, output: usize) {
        let mut s = self.lock();
        s.outputs[output].iter_mut().for_each(|l| l.ended = true);
        self.settle(&s);
    }

    /// Those of the streams `have` that need not wait for ever for one of `missing`: it comes
    /// from the same source, which has perhaps just nothing for it, or from one that may have
    /// fallen silent. Any other source is only slower.
    pub fn no_reason_to_wait(&self, output: usize, missing: &[usize], have: &[usize]) -> Vec<usize> {
        let s = self.lock();
        let of = |i: usize| s.outputs[output].get(i).map_or(&[][..], |l| &l.of[..]);
        let silent = |m: &usize| of(*m).is_empty() || of(*m).iter().any(|x| self.kinds[*x] == Kind::Live);
        if missing.iter().any(silent) {
            return have.to_vec();
        }
        let same = |h: usize| missing.iter().any(|m| of(*m).iter().any(|x| of(h).contains(x)));
        have.iter().copied().filter(|h| same(*h)).collect()
    }

    /// Is `source` ahead?
    #[inline]
    pub fn must_wait(&self, source: usize) -> bool {
        self.held[source].load(Ordering::Relaxed)
    }

    /// Wait as long as `source` is ahead. `spare` belongs to the caller: what it may read
    /// although it is.
    #[inline]
    pub fn wait(&self, source: usize, spare: &mut u32) {
        if self.held[source].load(Ordering::Relaxed) {
            self.wait_held(source, spare);
        }
    }

    #[cold]
    fn wait_held(&self, source: usize, spare: &mut u32) {
        if *spare > 0 {
            *spare -= 1;
            return;
        }
        let mut s = self.lock();
        let (mut moves, mut since) = (s.moves, Instant::now());
        while self.held[source].load(Ordering::Relaxed) && !(self.stop)() {
            // (a request to stop does not wake anybody)
            s = self.changed.wait_timeout(s, Duration::from_millis(50)).unwrap_or_else(|e| e.into_inner()).0;
            if s.moves != moves {
                (moves, since) = (s.moves, Instant::now());
            } else if self.kinds[source] == Kind::Pipe && since.elapsed() >= STUCK {
                *spare = SOME;
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn held(b: &Balance) -> Vec<bool> {
        b.held.iter().map(|h| h.load(Ordering::Relaxed)).collect()
    }

    /// One output with a stream of each of the inputs.
    fn one_each(kinds: &[Kind]) -> Arc<Balance> {
        let mut p = Plan::new(kinds.to_vec(), 1);
        (0..kinds.len()).for_each(|i| p.stream(0, false, vec![i]));
        p.finish(|| false)
    }

    #[test]
    fn who_is_ahead_waits() {
        let b = one_each(&[Kind::File, Kind::File]);
        assert_eq!(held(&b), [false, false]);
        // nothing is known of the first one
        b.arrived(0, 1, Some(0));
        assert_eq!(held(&b), [false, true]);
        b.arrived(0, 0, Some(0));
        assert_eq!(held(&b), [false, false]);
        b.arrived(0, 0, Some(AHEAD + 1));
        assert_eq!(held(&b), [true, false]);
        b.arrived(0, 1, Some(1));
        assert_eq!(held(&b), [false, false]);
        b.arrived(0, 1, Some(9_000_000));
        assert_eq!(held(&b), [false, true]);
        b.ended(0, 0);
        assert_eq!(held(&b), [false, false]);
    }

    #[test]
    fn what_others_need_goes_on() {
        // the second input also feeds a second output, which has got less far
        let mut p = Plan::new(vec![Kind::File; 3], 2);
        p.stream(0, false, vec![0]);
        p.stream(0, false, vec![1]);
        p.stream(1, false, vec![1]);
        p.stream(1, false, vec![2]);
        let b = p.finish(|| false);
        b.arrived(0, 0, Some(0));
        b.arrived(0, 1, Some(5_000_000));
        // (the last one is ahead of the second output's other stream)
        b.arrived(1, 1, Some(5_000_000));
        assert_eq!(held(&b), [false, false, true]);
        // level with the slowest one is not ahead
        b.arrived(1, 0, Some(5_000_000));
        assert_eq!(held(&b), [false, false, false]);
        b.arrived(1, 0, Some(6_000_000));
        assert_eq!(held(&b), [false, true, false]);
        b.arrived(0, 0, Some(5_000_000));
        assert_eq!(held(&b), [false, false, false]);
        b.closed(1);
        b.arrived(0, 1, Some(7_000_000));
        assert_eq!(held(&b), [false, true, false]);
    }

    #[test]
    fn inputs_of_one_graph_go_together() {
        let mut p = Plan::new(vec![Kind::File; 3], 1);
        p.join([0, 1]);
        p.stream(0, false, vec![0]);
        p.stream(0, false, vec![1]);
        p.stream(0, false, vec![2]);
        let b = p.finish(|| false);
        b.arrived(0, 0, Some(0));
        b.arrived(0, 1, Some(5_000_000));
        b.arrived(0, 2, Some(5_000_000));
        assert_eq!(held(&b), [false, false, true]);
        assert_eq!(b.no_reason_to_wait(0, &[0], &[1, 2]), [1]);
    }

    #[test]
    fn subtitles_are_not_waited_for() {
        let mut p = Plan::new(vec![Kind::File; 3], 1);
        p.stream(0, false, vec![0]);
        p.stream(0, false, vec![1]);
        p.stream(0, true, vec![2]);
        let b = p.finish(|| false);
        b.arrived(0, 0, Some(0));
        b.arrived(0, 1, Some(0));
        b.arrived(0, 2, Some(60_000_000));
        assert_eq!(held(&b), [false, false, false]);
        assert!(b.no_reason_to_wait(0, &[0], &[1]).is_empty());
    }

    #[test]
    fn a_silent_camera() {
        let b = one_each(&[Kind::Live, Kind::Paced, Kind::File]);
        b.arrived(0, 1, Some(3_000_000));
        b.arrived(0, 2, Some(3_000_000));
        assert_eq!(held(&b), [false, false, true]);
        assert_eq!(b.no_reason_to_wait(0, &[0], &[1, 2]), [1, 2]);
        assert!(b.no_reason_to_wait(0, &[1], &[2]).is_empty());
        // a live input is never held
        b.arrived(0, 0, Some(30_000_000));
        assert_eq!(held(&b), [false, false, false]);
    }

    #[test]
    fn a_pipe_is_read_on_when_nothing_moves() {
        let b = one_each(&[Kind::File, Kind::Pipe]);
        b.arrived(0, 1, Some(3_000_000));
        let (begun, mut spare) = (Instant::now(), 0);
        for _ in 0..=SOME {
            b.wait(1, &mut spare);
        }
        assert!(begun.elapsed() >= STUCK && spare == 0);
    }
}
