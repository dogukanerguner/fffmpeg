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
use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use fffmpeg_core::{AudioData, Decoder, Error, Frame, Packet, Result};

use crate::util::{end_keep, DecoderOutput};

const RATE: u32 = 48_000;
/// Packets decoded sequentially before the arrival rate is judged.
const PROBE_PACKETS: usize = 16;
/// Chunks are decoded in parallel while audio arrives this much faster than real time.
const FAST: f64 = 10.0;
/// Length of the first chunks (one per thread) and of the later ones, in samples.
const FIRST_CHUNK: usize = 100 * 960;
const CHUNK: usize = 400 * 960;
/// Bound for the decoded audio of all chunks in flight.
const MAX_BUFFERED_BYTES: usize = 64 << 20;
/// The run-up before a chunk, in units of 1/100 of a 20 ms CELT frame (which halves the
/// influence of what was before it).
const RUN_UP: usize = 4800;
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
    fn decode(&mut self, data: &[u8]) -> Result<Pcm>;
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

struct ChunkResult<K> {
    /// The decoder, in the state after the chunk.
    kernel: K,
    /// Output for the last packets of the run-up; `None` when one of them failed.
    check: Option<Vec<Pcm>>,
    out: Vec<Result<Pcm>>,
}

struct Chunk<K> {
    /// The run-up followed by the packets of the chunk.
    packets: Arc<Vec<Packet>>,
    start: usize,
    /// How many packets at the end of the run-up are compared.
    check: usize,
    /// `None` when the worker failed: the chunk is then decoded sequentially.
    rx: Receiver<Option<ChunkResult<K>>>,
}

fn run_chunk<K: Kernel>(mut kernel: K, packets: &[Packet], start: usize, check: usize) -> ChunkResult<K> {
    kernel.reset();
    let mut checked = Some(Vec::with_capacity(check));
    for (i, p) in packets[..start].iter().enumerate() {
        let r = kernel.decode(&p.data);
        if i + check >= start {
            match (r, &mut checked) {
                (Ok(pcm), Some(c)) => c.push(pcm),
                _ => checked = None,
            }
        }
    }
    let out = packets[start..].iter().map(|p| kernel.decode(&p.data)).collect();
    ChunkResult { kernel, check: checked, out }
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
    parallel: bool,
    /// Packets and samples since `since`, which measure the arrival rate.
    count: usize,
    arrived: usize,
    since: Instant,
    pending: Vec<Packet>,
    pending_samples: usize,
    dispatched: usize,
    in_flight: VecDeque<Chunk<K>>,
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
            parallel: false,
            count: 0,
            arrived: 0,
            since: Instant::now(),
            pending: Vec::new(),
            pending_samples: 0,
            dispatched: 0,
            in_flight: VecDeque::new(),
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
        let r = self.tail.decode(&packet.data);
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
        rayon::spawn(move || {
            let run = || {
                let kernel = spare.lock().ok().and_then(|mut s| s.pop()).map_or_else(|| make(), Ok).ok()?;
                Some(run_chunk(kernel, &shared, start, check))
            };
            let _ = tx.send(catch_unwind(AssertUnwindSafe(run)).unwrap_or(None));
        });
        self.in_flight.push_back(Chunk { packets, start, check, rx });
    }

    /// Take over finished chunks, oldest first. With `wait` the oldest one is awaited.
    fn collect(&mut self, mut wait: bool) {
        while let Some(front) = self.in_flight.front() {
            let result = if wait {
                front.rx.recv().unwrap_or(None)
            } else {
                match front.rx.try_recv() {
                    Ok(r) => r,
                    Err(TryRecvError::Empty) => return,
                    Err(TryRecvError::Disconnected) => None,
                }
            };
            wait = false;
            if let Some(chunk) = self.in_flight.pop_front() {
                self.accept_chunk(&chunk.packets[chunk.start..], chunk.check, result);
            }
        }
    }

    fn accept_chunk(&mut self, packets: &[Packet], check: usize, result: Option<ChunkResult<K>>) {
        #[cfg(test)]
        {
            self.stats.chunks += 1;
        }
        let Some(mut result) = result else {
            for p in packets {
                let r = self.tail.decode(&p.data);
                self.hand_on(p, r);
            }
            self.recent.clear();
            return;
        };
        let agreed = result.check.as_ref().is_some_and(|c| {
            c.len() == check
                && self.recent.len() >= check
                && c.iter().zip(self.recent.iter().skip(self.recent.len() - check)).all(|(a, b)| same_bits(a, b))
        });
        // Without agreement the previous decoder carries on until there is.
        let mut switched = agreed;
        if !agreed {
            let (mut run, mut run_samples) = (0, 0);
            for (p, guess) in packets.iter().zip(&mut result.out) {
                let r = self.tail.decode(&p.data);
                #[cfg(test)]
                {
                    self.stats.redone += 1;
                }
                match (&r, &*guess) {
                    (Ok(a), Ok(b)) if same_bits(a, b) => {
                        run += 1;
                        run_samples += samples(p);
                    }
                    _ => (run, run_samples) = (0, 0),
                }
                *guess = r;
                if run >= 2 && run_samples >= CHECK {
                    switched = true;
                    break;
                }
            }
            #[cfg(test)]
            {
                self.stats.repaired += 1;
            }
        }
        // The end of this chunk is what the next one is compared with.
        self.recent.clear();
        for r in result.out.iter().rev().take(32) {
            match r {
                Ok(pcm) => self.recent.push_front(pcm.clone()),
                Err(_) => break,
            }
        }
        let idle = if switched { std::mem::replace(&mut self.tail, result.kernel) } else { result.kernel };
        if let Ok(mut s) = self.spare.lock() {
            s.push(idle);
        }
        for (p, r) in packets.iter().zip(result.out) {
            self.hand_on(p, r);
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
        let target = if self.dispatched < self.threads { FIRST_CHUNK } else { CHUNK };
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
            if let (Ok(Some(r)), Ok(mut s)) = (c.rx.recv(), self.spare.lock()) {
                s.push(r.kernel);
            }
        }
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
            let _ = c.rx.recv();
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
        fn decode(&mut self, data: &[u8]) -> Result<Pcm> {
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
