//! Opus decoding on several cores, with the samples of a sequential decode.
//!
//! An Opus decoder remembers its past through recursive filters (the CELT band energies
//! are predicted from the previous frame, the output runs through a de-emphasis filter,
//! SILK has its synthesis filters), so there is no number of packets after which a
//! decoder that started cold is *known* to be in the state of one that decoded the whole
//! stream. It gets there quickly all the same, because every one of these filters
//! forgets, and in floating point "nearly equal" soon becomes "equal".
//!
//! So the stream is cut into chunks that are decoded at the same time, each by a decoder
//! that has first been given the packets before the chunk, and the assumption is then
//! *checked*: the last packets of that run-up are also the last packets of the chunk
//! before, and both decoders must have produced the same bits for them. When they have
//! not, the decoder of the chunk before simply carries on into the new chunk until the
//! two agree, and what it produced replaces the guess.
//!
//! As in [`fffmpeg_audio::chunkdec`], decoding starts sequentially and returns to it
//! when packets arrive slowly, and `threads=1` switches all of this off.
use std::collections::VecDeque;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc::{channel, Receiver, Sender, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use fffmpeg_core::{AudioData, Decoder, Error, Frame, Packet, Result};

use crate::util::{end_keep, DecoderOutput};

const RATE: u32 = 48_000;
/// Packets decoded sequentially before the arrival rate is judged.
const PROBE_PACKETS: usize = 16;
/// Chunks are decoded in parallel while audio arrives this much faster than real time.
const FAST: f64 = 10.0;
/// Length of the first chunk and of the later ones, in samples. Longer ones spend less
/// time on run-ups (400 packets: 6 to 8 % less in all) and need more memory (5.1 on four
/// cores: about 70 MB instead of 50).
const FIRST_CHUNK: usize = 50 * 960;
const CHUNK: usize = 200 * 960;
/// Bound for the decoded audio of all chunks in flight.
const MAX_BUFFERED_BYTES: usize = 64 << 20;
/// The run-up before a chunk, in units of 1/100 of a 20 ms CELT frame (which halves the
/// influence of what was before it).
const RUN_UP: usize = 4000;
/// No run-up is longer than this many packets.
const MAX_RUN_UP: usize = 400;
/// The end of the run-up that has to agree with the chunk before: so many samples, and
/// at least two packets.
const CHECK: usize = 4 * 960;

/// The PCM of one packet, planar.
pub(crate) type Pcm = Vec<Vec<f32>>;

/// The packet decoder that is run in several copies.
pub(crate) trait Kernel: Send + 'static {
    fn reset(&mut self);
    /// Decode a packet, into the buffers of `reuse` if it has any.
    fn decode(&mut self, data: &[u8], reuse: Pcm) -> Result<Pcm>;
}

type Make<K> = Arc<dyn Fn() -> Result<K> + Send + Sync>;

fn samples(p: &Packet) -> usize {
    opus_pure::packet::samples_48k(&p.data).unwrap_or(960)
}

/// How much one packet contributes to [`RUN_UP`]: a frame of 2.5, 5, 10 or 20 ms scales
/// the previous band energies by 0.90, 0.80, 0.65 or 0.5.
fn forgetting(p: &Packet) -> usize {
    let frame = opus_pure::packet::samples_per_frame(&p.data, RATE as i32).unwrap_or(960).max(120);
    let per_frame = match frame {
        ..=120 => 15,
        ..=240 => 32,
        ..=480 => 62,
        _ => 100 * (frame / 960).max(1),
    };
    per_frame * (samples(p) / frame).max(1)
}

/// The number of packets at the end of `context` to decode before a chunk.
fn run_up(context: &[Packet]) -> usize {
    let mut sum = 0;
    for (n, p) in context.iter().rev().enumerate() {
        sum += forgetting(p);
        if sum >= RUN_UP {
            return n + 1;
        }
    }
    context.len()
}

/// The number of packets at the end of `context` whose output is compared.
fn check_len(context: &[Packet]) -> usize {
    let mut sum = 0;
    for (n, p) in context.iter().rev().enumerate() {
        sum += samples(p);
        if sum >= CHECK && n >= 1 {
            return n + 1;
        }
    }
    context.len()
}

fn same_bits(a: &Pcm, b: &Pcm) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(a, b)| {
            a.len() == b.len() && a.iter().zip(b).fold(0, |d, (a, b)| d | (a.to_bits() ^ b.to_bits())) == 0
        })
}

/// What a worker reports of its chunk, in this order. The channel closes without
/// [`Part::Done`] when the worker failed: the rest is then decoded sequentially.
enum Part<K> {
    /// Output for the last packets of the run-up; `None` when one of them failed.
    Check(Option<Vec<Pcm>>),
    /// Output for the next packets of the chunk.
    Out(Vec<Result<Pcm>>),
    /// The decoder, in the state after the chunk.
    Done(K),
}

/// Packets per [`Part::Out`].
const PART: usize = 8;

/// Buffers whose samples have been handed on, for the workers to fill again. Many small
/// blocks that one thread allocates and another one frees would leave the heap several
/// times as large as what is in use.
#[derive(Default)]
struct Used(Mutex<Vec<Pcm>>);

impl Used {
    /// More than this many are given back to the system.
    const MOST: usize = 256;

    fn take(&self) -> Pcm {
        self.0.lock().ok().and_then(|mut u| u.pop()).unwrap_or_default()
    }

    fn put(&self, pcm: Pcm) {
        if let Ok(mut u) = self.0.lock() {
            if u.len() < Self::MOST {
                u.push(pcm);
            }
        }
    }
}

struct Chunk<K> {
    /// The run-up followed by the packets of the chunk.
    packets: Arc<Vec<Packet>>,
    start: usize,
    /// How many packets at the end of the run-up are compared.
    check: usize,
    rx: Receiver<Part<K>>,
}

/// How far the oldest chunk in flight has been taken over.
#[derive(Default)]
struct Progress {
    /// Packets handed on.
    pos: usize,
    /// Packets that `ParallelDecoder::tail` has decoded.
    tail_pos: usize,
    /// The decoder of the chunk is known to be in the right state.
    switched: bool,
    /// The last packets, and their samples, for which it agreed with `tail`.
    run: usize,
    run_samples: usize,
}

fn run_chunk<K: Kernel>(
    mut kernel: K,
    packets: &[Packet],
    start: usize,
    check: usize,
    used: &Used,
    tx: &Sender<Part<K>>,
) {
    kernel.reset();
    let mut checked = Some(Vec::with_capacity(check));
    for (i, p) in packets[..start].iter().enumerate() {
        let r = kernel.decode(&p.data, Pcm::new());
        if i + check >= start {
            match (r, &mut checked) {
                (Ok(pcm), Some(c)) => c.push(pcm),
                _ => checked = None,
            }
        }
    }
    // (nobody listens when the decoder has been dropped)
    let _ = tx.send(Part::Check(checked));
    for part in packets[start..].chunks(PART) {
        let _ = tx.send(Part::Out(part.iter().map(|p| kernel.decode(&p.data, used.take())).collect()));
    }
    let _ = tx.send(Part::Done(kernel));
}

pub(crate) struct ParallelDecoder<K: Kernel> {
    make: Make<K>,
    threads: usize,
    /// Bytes of output per sample (all channels).
    sample_bytes: usize,
    /// The decoder in the state after the last packet whose output was handed on.
    tail: K,
    /// Output for the last packets given to `tail`, for the comparison.
    recent: VecDeque<Pcm>,
    /// The last packets decoded or handed to a worker.
    history: VecDeque<Packet>,
    spare: Arc<Mutex<Vec<K>>>,
    used: Arc<Used>,
    parallel: bool,
    /// Packets and samples since `since`, which measure the arrival rate.
    count: usize,
    arrived: usize,
    since: Instant,
    pending: Vec<Packet>,
    pending_samples: usize,
    dispatched: usize,
    in_flight: VecDeque<Chunk<K>>,
    /// Of the first of `in_flight`.
    front: Progress,
    out: DecoderOutput,
    errors: VecDeque<Error>,
    flushed: bool,
    #[cfg(test)]
    pub(crate) stats: Stats,
}

/// What became of the chunks.
#[cfg(test)]
#[derive(Default, Debug)]
pub(crate) struct Stats {
    pub chunks: usize,
    /// Chunks whose run-up did not end in agreement.
    pub repaired: usize,
    /// Packets decoded again for that reason.
    pub redone: usize,
}

impl<K: Kernel> ParallelDecoder<K> {
    pub(crate) fn new(
        make: impl Fn() -> Result<K> + Send + Sync + 'static,
        channels: usize,
        out: DecoderOutput,
        threads: usize,
    ) -> Result<Self> {
        Ok(ParallelDecoder {
            tail: make()?,
            make: Arc::new(make),
            threads: threads.max(1),
            sample_bytes: channels * 4,
            recent: VecDeque::new(),
            history: VecDeque::new(),
            spare: Arc::default(),
            used: Arc::default(),
            parallel: false,
            count: 0,
            arrived: 0,
            since: Instant::now(),
            pending: Vec::new(),
            pending_samples: 0,
            dispatched: 0,
            in_flight: VecDeque::new(),
            front: Progress::default(),
            out,
            errors: VecDeque::new(),
            flushed: false,
            #[cfg(test)]
            stats: Stats::default(),
        })
    }

    fn remember(&mut self, packet: &Packet) {
        if self.history.len() >= MAX_RUN_UP {
            self.history.pop_front();
        }
        self.history.push_back(packet.clone());
    }

    fn emit(&mut self, packet: &Packet, pcm: Pcm) {
        self.out.begin_packet(packet);
        let keep = end_keep(packet, RATE, pcm.first().map_or(0, Vec::len));
        self.out.push(AudioData::F32(pcm), RATE, keep);
    }

    fn decode_now(&mut self, packet: &Packet) -> Result<()> {
        let r = self.tail.decode(&packet.data, Pcm::new());
        if self.threads > 1 {
            self.remember(packet);
            match &r {
                Ok(pcm) => {
                    // (32 packets of 2.5 ms make up CHECK)
                    if self.recent.len() >= 32 {
                        self.recent.pop_front();
                    }
                    self.recent.push_back(pcm.clone());
                }
                Err(_) => self.recent.clear(),
            }
        }
        let pcm = r?;
        self.emit(packet, pcm);
        Ok(())
    }

    /// Chunks that may be in flight for chunks of `samples`.
    fn max_in_flight(&self, samples: usize) -> usize {
        (MAX_BUFFERED_BYTES / (samples * self.sample_bytes).max(1)).clamp(2, self.threads + 1)
    }

    /// Start decoding the pending packets.
    fn dispatch(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        while self.in_flight.len() >= self.max_in_flight(self.pending_samples) {
            self.collect(true);
        }
        let chunk = std::mem::take(&mut self.pending);
        self.pending_samples = 0;
        self.dispatched += 1;
        let context = self.history.make_contiguous();
        let start = run_up(context);
        let check = check_len(&context[context.len() - start..]);
        let mut packets = Vec::with_capacity(start + chunk.len());
        packets.extend_from_slice(&context[context.len() - start..]);
        for p in &chunk {
            self.remember(p);
        }
        packets.extend(chunk);
        let packets = Arc::new(packets);
        let (tx, rx) = channel();
        let (make, spare, shared) = (self.make.clone(), self.spare.clone(), packets.clone());
        let used = self.used.clone();
        rayon::spawn(move || {
            let run = || {
                if let Ok(kernel) = spare.lock().ok().and_then(|mut s| s.pop()).map_or_else(|| make(), Ok) {
                    run_chunk(kernel, &shared, start, check, &used, &tx);
                }
            };
            let _ = catch_unwind(AssertUnwindSafe(run));
        });
        self.in_flight.push_back(Chunk { packets, start, check, rx });
    }

    /// Take over what the workers have finished, in order. With `wait` at least one part
    /// is awaited.
    fn collect(&mut self, mut wait: bool) {
        while let Some(front) = self.in_flight.front() {
            let part = if wait {
                front.rx.recv().ok()
            } else {
                match front.rx.try_recv() {
                    Ok(p) => Some(p),
                    Err(TryRecvError::Empty) => return,
                    Err(TryRecvError::Disconnected) => None,
                }
            };
            wait = false;
            let packets = front.packets.clone();
            let (packets, check) = (&packets[front.start..], front.check);
            match part {
                Some(Part::Check(c)) => self.begin_chunk(check, c),
                Some(Part::Out(out)) => self.accept_part(packets, out),
                Some(Part::Done(kernel)) => {
                    self.in_flight.pop_front();
                    let done = std::mem::take(&mut self.front);
                    let idle = if done.switched { std::mem::replace(&mut self.tail, kernel) } else { kernel };
                    if let Ok(mut s) = self.spare.lock() {
                        s.push(idle);
                    }
                }
                None => {
                    self.in_flight.pop_front();
                    let Progress { pos, tail_pos, .. } = std::mem::take(&mut self.front);
                    for (i, p) in packets.iter().enumerate().skip(tail_pos) {
                        let r = self.tail.decode(&p.data, Pcm::new());
                        if i >= pos {
                            self.hand_on(p, r);
                        }
                    }
                    self.recent.clear();
                }
            }
        }
    }

    fn begin_chunk(&mut self, check: usize, output: Option<Vec<Pcm>>) {
        #[cfg(test)]
        {
            self.stats.chunks += 1;
        }
        let agreed = output.is_some_and(|c| {
            c.len() == check
                && self.recent.len() >= check
                && c.iter().zip(self.recent.iter().skip(self.recent.len() - check)).all(|(a, b)| same_bits(a, b))
        });
        #[cfg(test)]
        {
            self.stats.repaired += !agreed as usize;
        }
        self.front.switched = agreed;
        self.recent.clear();
    }

    fn accept_part(&mut self, packets: &[Packet], out: Vec<Result<Pcm>>) {
        for mut r in out {
            let p = &packets[self.front.pos];
            if !self.front.switched {
                // Without agreement the previous decoder carries on until there is.
                let right = self.tail.decode(&p.data, Pcm::new());
                self.front.tail_pos += 1;
                #[cfg(test)]
                {
                    self.stats.redone += 1;
                }
                match (&right, &r) {
                    (Ok(a), Ok(b)) if same_bits(a, b) => {
                        self.front.run += 1;
                        self.front.run_samples += samples(p);
                    }
                    _ => (self.front.run, self.front.run_samples) = (0, 0),
                }
                self.front.switched = self.front.run >= 2 && self.front.run_samples >= CHECK;
                r = right;
            }
            self.front.pos += 1;
            // The end of this chunk is what the next one is compared with.
            if self.front.pos + 32 > packets.len() {
                match &r {
                    Ok(pcm) => self.recent.push_back(pcm.clone()),
                    Err(_) => self.recent.clear(),
                }
            }
            match r {
                Ok(pcm) => {
                    self.emit(p, pcm.clone());
                    self.used.put(pcm);
                }
                Err(e) => self.errors.push_back(e),
            }
        }
    }

    fn hand_on(&mut self, packet: &Packet, r: Result<Pcm>) {
        match r {
            Ok(pcm) => self.emit(packet, pcm),
            Err(e) => self.errors.push_back(e),
        }
    }

    fn restart_clock(&mut self) {
        (self.count, self.arrived, self.since) = (0, 0, Instant::now());
    }

    fn arrives_fast(&self) -> bool {
        self.arrived as f64 > self.since.elapsed().as_secs_f64() * RATE as f64 * FAST
    }

    fn accept(&mut self, packet: &Packet) -> Result<()> {
        if self.count == 0 {
            self.since = Instant::now();
        }
        self.count += 1;
        self.arrived += samples(packet);
        let judge = self.count >= PROBE_PACKETS;
        let fast = !judge || self.arrives_fast();
        if judge {
            self.restart_clock();
        }
        if !self.parallel {
            // The output of earlier chunks must leave first.
            while !self.in_flight.is_empty() {
                self.collect(true);
            }
            self.parallel = judge && fast;
            if self.parallel {
                self.dispatched = 0;
            }
            return self.decode_now(packet);
        }
        self.pending_samples += samples(packet);
        self.pending.push(packet.clone());
        // The first chunks differ in length, so that the workers finish one after the other
        // from then on: the chunk being handed on is never far ahead of the others, whose
        // output has to be kept.
        let target = (CHUNK * (self.dispatched + 1) / self.threads).clamp(FIRST_CHUNK, CHUNK);
        if !fast {
            self.dispatch();
            self.parallel = false;
        } else if self.pending_samples >= target {
            self.dispatch();
            // (waiting for a worker says nothing about the arrival rate)
            self.restart_clock();
        }
        Ok(())
    }
}

impl<K: Kernel> Decoder for ParallelDecoder<K> {
    /// A packet that fails in the background is reported by a later call; the packet
    /// passed to that call is decoded normally.
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        if packet.data.is_empty() {
            return Ok(());
        }
        if self.threads <= 1 {
            return self.decode_now(packet);
        }
        self.collect(false);
        self.accept(packet)?;
        self.errors.pop_front().map_or(Ok(()), Err)
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        loop {
            match self.out.pop() {
                Err(Error::Again) => {}
                done => return done,
            }
            if !self.flushed {
                self.collect(false);
                return self.out.pop();
            }
            if self.in_flight.is_empty() {
                // (the failures of the last chunks; no packet is left to report them)
                return Err(self.errors.pop_front().unwrap_or(Error::Eof));
            }
            self.collect(true);
        }
    }

    fn flush(&mut self) -> Result<()> {
        self.dispatch();
        self.flushed = true;
        Ok(())
    }

    fn reset(&mut self) {
        // Let the running chunks finish (their decoders are used again), drop the results.
        while let Some(c) = self.in_flight.pop_front() {
            for part in c.rx {
                if let (Part::Done(kernel), Ok(mut s)) = (part, self.spare.lock()) {
                    s.push(kernel);
                }
            }
        }
        self.front = Progress::default();
        self.pending.clear();
        self.pending_samples = 0;
        self.history.clear();
        self.recent.clear();
        self.errors.clear();
        self.tail.reset();
        self.out.reset();
        self.parallel = false;
        self.flushed = false;
        self.restart_clock();
    }
}

impl<K: Kernel> Drop for ParallelDecoder<K> {
    fn drop(&mut self) {
        // Workers only hold `Arc`s, so nothing dangles; waiting keeps shutdown orderly.
        while let Some(c) = self.in_flight.pop_front() {
            for _ in c.rx {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fffmpeg_core::Rational;

    /// A leaky integrator over the packet bytes, with a coefficient per instance type.
    /// `SLOW` never forgets, so that every chunk has to be repaired.
    struct Toy<const SLOW: bool> {
        state: f32,
    }

    impl<const SLOW: bool> Kernel for Toy<SLOW> {
        fn reset(&mut self) {
            self.state = 0.0;
        }
        fn decode(&mut self, data: &[u8], _: Pcm) -> Result<Pcm> {
            if data[1] == 13 {
                return Err(Error::invalid("toy: bad packet"));
            }
            self.state = if SLOW { self.state + data[1] as f32 } else { self.state * 0.5 + data[1] as f32 };
            Ok(vec![vec![self.state; 960]])
        }
    }

    fn stream(n: usize, bad: bool) -> Vec<Packet> {
        (0..n)
            .map(|i| {
                let v = (i * 7 % 251) as u8;
                // TOC byte: CELT, 20 ms, one frame.
                let mut p = Packet::new(0, vec![31 << 3, if v == 13 && !bad { 14 } else { v }]);
                p.pts = Some(i as i64 * 960);
                p.time_base = Rational::new(1, 48000);
                p
            })
            .collect()
    }

    /// The frames, the number of errors and what became of the chunks.
    fn run<const SLOW: bool>(threads: usize, packets: &[Packet]) -> (Vec<(i64, u32)>, usize, Stats) {
        let make = || Ok(Toy::<SLOW> { state: 0.0 });
        let mut d = ParallelDecoder::new(make, 1, DecoderOutput::new(0), threads).unwrap();
        let (mut got, mut errors) = (Vec::new(), 0);
        let mut drain = |d: &mut ParallelDecoder<Toy<SLOW>>| loop {
            match d.receive_frame() {
                Ok(Frame::Audio(f)) => match &f.data {
                    AudioData::F32(p) => got.push((f.pts.unwrap(), p[0][0].to_bits())),
                    _ => unreachable!(),
                },
                Err(Error::InvalidData(_)) => errors += 1,
                _ => break,
            }
        };
        let mut refused = 0;
        for p in packets {
            refused += d.send_packet(p).is_err() as usize;
            drain(&mut d);
        }
        d.flush().unwrap();
        drain(&mut d);
        (got, errors + refused, std::mem::take(&mut d.stats))
    }

    #[test]
    fn chunks_give_the_sequential_output() {
        for n in [0, 1, 16, 17, 116, 117, 500, 3000] {
            for bad in [false, true] {
                let packets = stream(n, bad);
                let one = run::<false>(1, &packets);
                let many = run::<false>(6, &packets);
                assert_eq!((&one.0, one.1), (&many.0, many.1), "{n} packets");
                if !bad {
                    assert_eq!(many.2.repaired, 0, "{:?}", many.2);
                }
            }
        }
    }

    #[test]
    fn a_wrong_guess_is_repaired() {
        let packets = stream(3000, false);
        let one = run::<true>(1, &packets);
        let many = run::<true>(6, &packets);
        assert!(one.0 == many.0);
        assert!(many.2.chunks > 3 && many.2.repaired > 0, "{:?}", many.2);
    }

    #[test]
    fn reset_starts_a_fresh_stream() {
        let packets = stream(900, false);
        let make = || Ok(Toy::<false> { state: 0.0 });
        let mut d = ParallelDecoder::new(make, 1, DecoderOutput::new(0), 4).unwrap();
        for p in &packets[..500] {
            d.send_packet(p).unwrap();
        }
        d.reset();
        d.send_packet(&packets[600]).unwrap();
        let f = d.receive_frame().unwrap().into_audio().unwrap();
        assert_eq!(f.pts, Some(600 * 960));
        assert_eq!(f.data, AudioData::F32(vec![vec![packets[600].data[1] as f32; 960]]));
    }
}
