//! Multi-core decoding for audio codecs whose packets are *not* independent
//! (MP3, AAC, ...), without changing a single output sample.
//!
//! Such codecs carry state from one packet to the next (overlap-add tails, filterbank
//! history, a bit reservoir), but only a short stretch of it: after decoding a few
//! packets a decoder that started cold is in exactly the same state as one that has
//! decoded the whole stream. So the packet stream is cut into chunks, every chunk is
//! decoded by its own [`Kernel`] on the rayon pool after *priming* that kernel with the
//! packets right before the chunk (their output is thrown away), and the results are
//! put back in order.
//!
//! State that priming cannot rebuild — a random generator that has been running since
//! the first packet, say — is handled by decoding in two passes: an order-independent
//! [`Kernel::parse`] of every packet tells how the packet advances that state (the
//! *carry*), the carries are chained in stream order, and [`Kernel::render`] then
//! produces the samples of each chunk from the right starting value.
//!
//! The decoder adapts to its input:
//!
//! * it starts sequentially, so the first frames come out immediately;
//! * while packets arrive much faster than real time (file transcoding) they are
//!   collected into batches that are decoded in the background, at most
//!   [`MAX_IN_FLIGHT`] at a time;
//! * when packets trickle in (live sources, `-re`, a slow consumer downstream) it
//!   falls back to sequential decoding, so no latency is added where it would hurt.
//!
//! `threads=1` in the decoder options disables all of it.
use fffmpeg_core::{AudioData, Decoder, Error, Frame, Options, Packet, Result};
use rayon::prelude::*;
use std::any::Any;
use std::collections::VecDeque;
use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Packets decoded sequentially before the arrival rate is judged.
const PROBE_PACKETS: usize = 16;
/// Arrival rate (packets per second) above which batches are decoded in parallel.
/// Audio packets last 20–40 ms, so this is roughly ten times real time.
const FAST_PACKETS_PER_SEC: f64 = 300.0;
const FIRST_BATCH: usize = 32;
/// Largest batch. Together with [`MAX_IN_FLIGHT`] this bounds how far the output can
/// lag behind the input.
const MAX_BATCH: usize = 128;
/// Batches decoding in the background at the same time.
const MAX_IN_FLIGHT: usize = 2;

/// What one packet decoded to.
#[derive(Default)]
pub struct Decoded {
    /// Decoded blocks in order, each with its sample rate.
    pub blocks: Vec<(AudioData, u32)>,
    /// The packet (or a part of it) could not be decoded.
    pub error: Option<Error>,
    /// Work the kernel left for the [`Stage`], in order: the part of a codec whose state
    /// no priming restores (it runs on the caller's thread, strictly in packet order,
    /// while the rest is decoded in chunks). Handed to [`Stage::emit_deferred`].
    pub deferred: Vec<Box<dyn Any + Send>>,
}

/// A packet → PCM decoding kernel, split into an order-independent bitstream pass and
/// the stateful synthesis. Codecs that cannot be split use `Parsed = ()` and do
/// everything in [`Kernel::render`].
pub trait Kernel: Send + 'static {
    /// Result of the first pass over one packet.
    type Parsed: Send + Sync + 'static;
    /// Whether the codec has a carried state at all (saves the chaining when not).
    const HAS_CARRY: bool = false;
    /// The carry at the start of a stream.
    const INITIAL_CARRY: u64 = 0;

    /// Forget all inter-packet state (as after a seek). The carry is not part of it.
    fn reset(&mut self);
    /// First pass. Must give the same result whatever was parsed before.
    fn parse(&mut self, packet: &Packet) -> Self::Parsed;
    /// The carry after a packet, given the carry before it.
    fn carry_after(carry: u64, _parsed: &Self::Parsed) -> u64 {
        carry
    }
    /// Second pass: decode the packet. `carry` is the carried state before it.
    fn render(&mut self, packet: &Packet, parsed: &Self::Parsed, carry: u64) -> Decoded;
    /// Second pass for its effect on the state only.
    fn prime(&mut self, packet: &Packet, parsed: &Self::Parsed, carry: u64) {
        let _ = self.render(packet, parsed, carry);
    }
}

/// Turns decoded blocks into timestamped frames (pts tracking, priming removal). Runs
/// on the caller's thread, strictly in packet order.
pub trait Stage: Send {
    fn emit(&mut self, packet: &Packet, blocks: Vec<(AudioData, u32)>, out: &mut VecDeque<Frame>);
    /// [`Stage::emit`] with what the kernel deferred for this packet
    /// ([`Decoded::deferred`]). The default has nothing to finish.
    fn emit_deferred(
        &mut self,
        packet: &Packet,
        blocks: Vec<(AudioData, u32)>,
        deferred: Vec<Box<dyn Any + Send>>,
        out: &mut VecDeque<Frame>,
    ) {
        drop(deferred);
        self.emit(packet, blocks, out)
    }
    /// Called with the decoded packets of a batch before they are emitted one by one: a
    /// chance to finish what was deferred on several cores.
    fn finish_batch(&mut self, _decoded: &mut [Decoded]) {}
    fn reset(&mut self);
}

/// How a codec is cut into chunks.
#[derive(Clone, Copy)]
pub struct ChunkConfig {
    /// Upper bound of [`ChunkConfig::warmup`].
    pub max_warmup: usize,
    /// Given the packets right before a chunk (at most `max_warmup`, oldest first), how
    /// many of the last ones must be decoded to bring a cold kernel into the exact
    /// state of an uninterrupted decode.
    pub warmup: fn(&[Packet]) -> usize,
    /// Smallest chunk worth a worker (keeps the priming overhead low).
    pub min_chunk: usize,
}

type MakeKernel<K> = Arc<dyn Fn() -> Result<K> + Send + Sync>;

/// The carried state around the end of a batch: the carry before each of its last
/// `max_warmup` packets and the carry after the last one.
#[derive(Clone, Default)]
struct Tail {
    before: Vec<u64>,
    end: u64,
}

struct BatchResult {
    decoded: Vec<Decoded>,
    tail: Tail,
}

struct Batch {
    /// Priming context followed by the packets of the batch.
    packets: Arc<Vec<Packet>>,
    /// Index of the first packet of the batch in `packets`.
    start: usize,
    rx: Receiver<BatchResult>,
}

enum Mode {
    /// Decode packet by packet; `(packets, since)` measure the arrival rate.
    Sequential(usize, Instant),
    Parallel,
}

/// Hands the [`Tail`] of one batch to the batch after it. Workers must never block on
/// each other (a rayon worker waiting inside one batch may pick up the next one), so a
/// batch that is dispatched before its predecessor's tail is known is parked here and
/// started by the predecessor.
enum Slot {
    Empty,
    Ready(Tail),
    Waiting(Box<dyn FnOnce(Tail) + Send>),
}

type Chain = Arc<Mutex<Slot>>;

fn lock(chain: &Chain) -> std::sync::MutexGuard<'_, Slot> {
    chain.lock().unwrap_or_else(|e| e.into_inner())
}

fn publish(chain: &Chain, tail: Tail) {
    let mut slot = lock(chain);
    match std::mem::replace(&mut *slot, Slot::Empty) {
        Slot::Waiting(next) => {
            drop(slot);
            rayon::spawn(move || next(tail));
        }
        _ => *slot = Slot::Ready(tail),
    }
}

/// The adaptive sequential / chunk-parallel decoder. See the module documentation.
pub struct ChunkedDecoder<K: Kernel, S: Stage> {
    make: MakeKernel<K>,
    cfg: ChunkConfig,
    /// Worker budget; 1 = always sequential.
    threads: usize,
    main: K,
    /// `main` is in the state that follows the last packet of `history`.
    main_synced: bool,
    /// The last `max_warmup` packets handed to a kernel or a batch.
    history: VecDeque<Packet>,
    /// Carried state of `history`; `None` while the last batch is still in flight.
    tail: Option<Tail>,
    /// Receives the `Tail` of the newest batch.
    chain: Option<Chain>,
    pool: Arc<Mutex<Vec<K>>>,
    stage: S,
    mode: Mode,
    pending: Vec<Packet>,
    pending_since: Instant,
    batch_target: usize,
    in_flight: VecDeque<Batch>,
    frames: VecDeque<Frame>,
    /// Errors of packets decoded in the background, reported by later `send_packet`s.
    errors: VecDeque<Error>,
    flushed: bool,
}

/// Worker budget from the `threads` decoder option (absent or 0 = all cores).
pub fn thread_budget(opts: &Options) -> usize {
    let cores = rayon::current_num_threads().max(1);
    match opts.get("threads").and_then(|v| v.parse::<usize>().ok()) {
        Some(0) | None => cores,
        Some(n) => n.min(cores),
    }
}

/// Run `f` with a kernel from the pool; `None` when no kernel could be made or `f`
/// panicked (the kernel is then dropped: its state is unknown).
fn with_kernel<K: Kernel, T>(make: &MakeKernel<K>, pool: &Mutex<Vec<K>>, f: impl FnOnce(&mut K) -> T) -> Option<T> {
    let cached = pool.lock().ok().and_then(|mut p| p.pop());
    let mut kernel = cached.map_or_else(|| make(), Ok).ok()?;
    let out = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&mut kernel))).ok()?;
    if let Ok(mut p) = pool.lock() {
        p.push(kernel);
    }
    Some(out)
}

/// Everything a batch job needs.
struct Job<K: Kernel> {
    make: MakeKernel<K>,
    pool: Arc<Mutex<Vec<K>>>,
    cfg: ChunkConfig,
    packets: Arc<Vec<Packet>>,
    start: usize,
    chunks: usize,
}

impl<K: Kernel> Job<K> {
    fn failed(n: usize, tail: Tail) -> BatchResult {
        let decoded = (0..n)
            .map(|_| Decoded {
                blocks: Vec::new(),
                error: Some(Error::invalid("decoder worker failed")),
                deferred: Vec::new(),
            })
            .collect();
        BatchResult { decoded, tail }
    }

    /// Decode the batch. `before_in` is the carried state of the packets before it;
    /// `next` receives the one for the batch after it as soon as it is known.
    fn run(self, before_in: Tail, next: &Chain) -> BatchResult {
        let Job { make, pool, cfg, packets, start, chunks } = self;
        let n = packets.len() - start;
        let per = n.div_ceil(chunks);
        let ranges: Vec<(usize, usize)> =
            (0..chunks).map(|c| (start + c * per, (start + (c + 1) * per).min(packets.len()))).collect();
        let ranges: Vec<(usize, usize)> = ranges.into_iter().filter(|(a, b)| a < b).collect();

        // Pass 1: parse every packet.
        let parts: Vec<Option<Vec<K::Parsed>>> = ranges
            .par_iter()
            .map(|&(from, to)| with_kernel(&make, &pool, |k| packets[from..to].iter().map(|p| k.parse(p)).collect()))
            .collect();
        if parts.iter().any(|p| p.is_none()) {
            // Without the parse results the carry is lost; restart it.
            let tail = Tail { before: vec![K::INITIAL_CARRY; cfg.max_warmup], end: K::INITIAL_CARRY };
            publish(next, tail.clone());
            return Self::failed(n, tail);
        }
        let parsed: Vec<K::Parsed> = parts.into_iter().flatten().flatten().collect();

        // Chain the carried state through the batch: `carries[i]` is the carry before packet `i`.
        let mut carries: Vec<u64> = vec![K::INITIAL_CARRY; start];
        let known = before_in.before.len().min(start);
        carries[start - known..].copy_from_slice(&before_in.before[before_in.before.len() - known..]);
        let mut carry = before_in.end;
        for p in &parsed {
            carries.push(carry);
            carry = K::carry_after(carry, p);
        }
        let keep = cfg.max_warmup.min(carries.len());
        let tail = Tail { before: carries[carries.len() - keep..].to_vec(), end: carry };
        publish(next, tail.clone());

        // Pass 2: synthesis, every chunk primed with the packets before it.
        let parts: Vec<Option<Vec<Decoded>>> = ranges
            .par_iter()
            .map(|&(from, to)| {
                with_kernel(&make, &pool, |k| {
                    k.reset();
                    let first = from.saturating_sub(cfg.max_warmup);
                    let warm = (cfg.warmup)(&packets[first..from]).min(from - first);
                    for i in from - warm..from {
                        if i >= start {
                            k.prime(&packets[i], &parsed[i - start], carries[i]);
                        } else {
                            let again = k.parse(&packets[i]);
                            k.prime(&packets[i], &again, carries[i]);
                        }
                    }
                    (from..to).map(|i| k.render(&packets[i], &parsed[i - start], carries[i])).collect()
                })
            })
            .collect();
        if parts.iter().any(|p| p.is_none()) {
            return Self::failed(n, tail);
        }
        BatchResult { decoded: parts.into_iter().flatten().flatten().collect(), tail }
    }
}

impl<K: Kernel, S: Stage> ChunkedDecoder<K, S> {
    pub fn new(
        make: impl Fn() -> Result<K> + Send + Sync + 'static,
        stage: S,
        cfg: ChunkConfig,
        threads: usize,
    ) -> Result<Self> {
        let make: MakeKernel<K> = Arc::new(make);
        let main = make()?;
        Ok(ChunkedDecoder {
            make,
            cfg,
            threads: threads.max(1),
            main,
            main_synced: true,
            history: VecDeque::new(),
            tail: Some(Tail { before: Vec::new(), end: K::INITIAL_CARRY }),
            chain: None,
            pool: Arc::new(Mutex::new(Vec::new())),
            stage,
            mode: Mode::Sequential(0, Instant::now()),
            pending: Vec::new(),
            pending_since: Instant::now(),
            batch_target: FIRST_BATCH,
            in_flight: VecDeque::new(),
            frames: VecDeque::new(),
            errors: VecDeque::new(),
            flushed: false,
        })
    }

    /// Collect finished batches, oldest first. With `wait` the oldest one is awaited.
    fn collect(&mut self, mut wait: bool) {
        while let Some(front) = self.in_flight.front() {
            let result = if wait {
                front.rx.recv().ok()
            } else {
                match front.rx.try_recv() {
                    Ok(r) => Some(r),
                    Err(TryRecvError::Empty) => return,
                    Err(TryRecvError::Disconnected) => None,
                }
            };
            wait = false;
            let batch = self.in_flight.pop_front().unwrap();
            let n = batch.packets.len() - batch.start;
            let mut result = result.unwrap_or_else(|| {
                Job::<K>::failed(n, Tail { before: vec![K::INITIAL_CARRY; self.cfg.max_warmup], end: K::INITIAL_CARRY })
            });
            self.stage.finish_batch(&mut result.decoded);
            for (packet, d) in batch.packets[batch.start..].iter().zip(result.decoded) {
                self.stage.emit_deferred(packet, d.blocks, d.deferred, &mut self.frames);
                self.errors.extend(d.error);
            }
            if self.in_flight.is_empty() {
                self.tail = Some(result.tail);
                self.chain = None;
            }
        }
    }

    /// Hand the pending packets to the worker pool.
    fn dispatch(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        while self.in_flight.len() >= MAX_IN_FLIGHT {
            self.collect(true);
        }
        let batch = std::mem::take(&mut self.pending);
        let start = self.history.len();
        let mut packets: Vec<Packet> = Vec::with_capacity(start + batch.len());
        packets.extend(self.history.iter().cloned());
        packets.extend(batch);
        // The tail of this batch primes the next one.
        let keep = self.cfg.max_warmup.min(packets.len());
        self.history.clear();
        self.history.extend(packets[packets.len() - keep..].iter().cloned());
        self.main_synced = false;

        let n = packets.len() - start;
        let chunks = (n / self.cfg.min_chunk.max(1)).clamp(1, self.threads);
        let packets = Arc::new(packets);
        let job = Job::<K> {
            make: self.make.clone(),
            pool: self.pool.clone(),
            cfg: self.cfg,
            packets: packets.clone(),
            start,
            chunks,
        };
        let (tx, rx) = channel();
        let next: Chain = Arc::new(Mutex::new(Slot::Empty));
        let chain = next.clone();
        let run = move |before: Tail| {
            let _ = tx.send(job.run(before, &chain));
        };
        let fresh = Tail { before: Vec::new(), end: K::INITIAL_CARRY };
        match (self.tail.take(), self.chain.replace(next)) {
            (Some(tail), _) => rayon::spawn(move || run(tail)),
            (None, Some(prev)) if K::HAS_CARRY => {
                let mut slot = lock(&prev);
                match std::mem::replace(&mut *slot, Slot::Empty) {
                    Slot::Ready(tail) => rayon::spawn(move || run(tail)),
                    _ => *slot = Slot::Waiting(Box::new(run)),
                }
            }
            (None, _) => rayon::spawn(move || run(fresh)),
        }
        self.in_flight.push_back(Batch { packets, start, rx });
    }

    /// Decode one packet on the calling thread. No batch may be in flight.
    fn decode_now(&mut self, packet: &Packet) -> Result<()> {
        let tail = self.tail.get_or_insert_with(|| Tail { before: Vec::new(), end: K::INITIAL_CARRY });
        if !self.main_synced {
            self.main.reset();
            let context = self.history.make_contiguous();
            let warm = (self.cfg.warmup)(context).min(context.len());
            for (i, p) in context.iter().enumerate().skip(context.len() - warm) {
                // `before` is aligned with the end of the history.
                let carry = (i + tail.before.len())
                    .checked_sub(context.len())
                    .and_then(|j| tail.before.get(j).copied())
                    .unwrap_or(K::INITIAL_CARRY);
                let parsed = self.main.parse(p);
                self.main.prime(p, &parsed, carry);
            }
            self.main_synced = true;
        }
        let parsed = self.main.parse(packet);
        let carry = tail.end;
        let d = self.main.render(packet, &parsed, carry);
        tail.end = K::carry_after(carry, &parsed);
        if self.cfg.max_warmup > 0 {
            if self.history.len() >= self.cfg.max_warmup {
                self.history.pop_front();
            }
            self.history.push_back(packet.clone());
            if tail.before.len() >= self.cfg.max_warmup {
                tail.before.remove(0);
            }
            tail.before.push(carry);
        }
        self.stage.emit_deferred(packet, d.blocks, d.deferred, &mut self.frames);
        d.error.map_or(Ok(()), Err)
    }

    fn accept(&mut self, packet: &Packet) -> Result<()> {
        match &mut self.mode {
            Mode::Sequential(count, since) => {
                if *count == 0 {
                    *since = Instant::now();
                }
                *count += 1;
                if *count >= PROBE_PACKETS {
                    let fast = *count as f64 > since.elapsed().as_secs_f64() * FAST_PACKETS_PER_SEC;
                    *count = 0;
                    if fast {
                        self.mode = Mode::Parallel;
                        self.batch_target = FIRST_BATCH;
                    }
                }
                // Frames of earlier batches must leave first.
                while !self.in_flight.is_empty() {
                    self.collect(true);
                }
                self.decode_now(packet)
            }
            Mode::Parallel => {
                if self.pending.is_empty() {
                    self.pending_since = Instant::now();
                }
                self.pending.push(packet.clone());
                let n = self.pending.len();
                let slow = n >= PROBE_PACKETS
                    && n % PROBE_PACKETS == 0
                    && (n as f64) < self.pending_since.elapsed().as_secs_f64() * FAST_PACKETS_PER_SEC;
                if slow {
                    self.dispatch();
                    self.mode = Mode::Sequential(0, Instant::now());
                } else if n >= self.batch_target {
                    self.dispatch();
                    self.batch_target = (self.batch_target * 2).min(MAX_BATCH);
                }
                Ok(())
            }
        }
    }
}

impl<K: Kernel, S: Stage> Decoder for ChunkedDecoder<K, S> {
    /// A packet that fails in a background batch is reported as the error of a later
    /// call (one error per failed packet, as in sequential decoding); the packet passed
    /// to that call is decoded normally.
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
            if let Some(f) = self.frames.pop_front() {
                return Ok(f);
            }
            if self.flushed {
                self.dispatch();
                if self.in_flight.is_empty() {
                    // (the failures of the last batches; no packet is left to report them)
                    return Err(self.errors.pop_front().unwrap_or(Error::Eof));
                }
                self.collect(true);
            } else {
                self.collect(false);
                if self.frames.is_empty() {
                    return Err(Error::Again);
                }
            }
        }
    }

    fn flush(&mut self) -> Result<()> {
        self.flushed = true;
        self.dispatch();
        Ok(())
    }

    fn reset(&mut self) {
        // Let running batches finish (their kernels go back to the pool), drop the results.
        while let Some(b) = self.in_flight.pop_front() {
            let _ = b.rx.recv();
        }
        self.history.clear();
        self.frames.clear();
        self.errors.clear();
        self.main.reset();
        self.main_synced = true;
        // The carried state runs on across a seek, as it does in a sequential decoder.
        let mut end = match (self.tail.take(), self.chain.take()) {
            (Some(t), _) => t.end,
            // every batch has finished, so the newest one has published its tail
            (None, Some(chain)) => match &*lock(&chain) {
                Slot::Ready(t) => t.end,
                _ => K::INITIAL_CARRY,
            },
            (None, None) => K::INITIAL_CARRY,
        };
        for p in std::mem::take(&mut self.pending) {
            if K::HAS_CARRY {
                end = K::carry_after(end, &self.main.parse(&p));
            }
        }
        self.tail = Some(Tail { before: Vec::new(), end });
        self.stage.reset();
        self.mode = Mode::Sequential(0, Instant::now());
        self.flushed = false;
    }
}

impl<K: Kernel, S: Stage> Drop for ChunkedDecoder<K, S> {
    fn drop(&mut self) {
        // Workers only hold `Arc`s, so nothing dangles; waiting keeps shutdown orderly.
        while let Some(b) = self.in_flight.pop_front() {
            let _ = b.rx.recv();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fffmpeg_core::{AudioFrame, Rational};

    /// A toy codec with one packet of memory and a generator that runs through the
    /// whole stream: sample = this byte + previous byte + generator state, where every
    /// even byte steps the generator.
    struct Toy {
        prev: f32,
    }

    impl Kernel for Toy {
        type Parsed = u8;
        const HAS_CARRY: bool = true;
        const INITIAL_CARRY: u64 = 5;

        fn reset(&mut self) {
            self.prev = 0.0;
        }
        fn parse(&mut self, packet: &Packet) -> u8 {
            packet.data[0]
        }
        fn carry_after(carry: u64, parsed: &u8) -> u64 {
            if *parsed != 13 && *parsed % 2 == 0 {
                (carry * 31 + 7) % 1009
            } else {
                carry
            }
        }
        fn render(&mut self, _packet: &Packet, parsed: &u8, carry: u64) -> Decoded {
            let v = *parsed as f32;
            if *parsed == 13 {
                // undecodable, and it does not update the state
                return Decoded {
                    blocks: Vec::new(),
                    error: Some(Error::invalid("toy: bad packet")),
                    deferred: Vec::new(),
                };
            }
            let out = v + self.prev + carry as f32;
            self.prev = v;
            Decoded { blocks: vec![(AudioData::F32(vec![vec![out; 4]]), 8000)], error: None, deferred: Vec::new() }
        }
    }

    struct ToyStage;

    impl Stage for ToyStage {
        fn emit(&mut self, packet: &Packet, blocks: Vec<(AudioData, u32)>, out: &mut VecDeque<Frame>) {
            for (data, rate) in blocks {
                let mut f = AudioFrame::new(data, rate);
                f.pts = packet.pts;
                f.time_base = Rational::new(1, rate as i64);
                out.push_back(Frame::Audio(f));
            }
        }
        fn reset(&mut self) {}
    }

    fn cfg() -> ChunkConfig {
        // A failed packet leaves the state alone, so prime with two packets.
        ChunkConfig { max_warmup: 2, warmup: |ctx| ctx.len().min(2), min_chunk: 4 }
    }

    /// `(pts, first sample)` of every frame and the number of errors, in arrival order.
    fn run(threads: usize, packets: &[Packet]) -> (Vec<(i64, f32)>, usize) {
        let mut d = ChunkedDecoder::new(|| Ok(Toy { prev: 0.0 }), ToyStage, cfg(), threads).unwrap();
        let mut got = Vec::new();
        let (mut errors, mut refused) = (0, 0);
        let mut drain = |d: &mut ChunkedDecoder<Toy, ToyStage>, eof: bool| loop {
            match d.receive_frame() {
                Ok(Frame::Audio(f)) => {
                    let v = match &f.data {
                        AudioData::F32(p) => p[0][0],
                        _ => unreachable!(),
                    };
                    got.push((f.pts.unwrap(), v));
                }
                Ok(_) => unreachable!(),
                Err(Error::Again) if !eof => break,
                Err(Error::Eof) => break,
                // (a failure of the last batches, told behind the last frame)
                Err(Error::InvalidData(_)) if eof => errors += 1,
                Err(e) => panic!("{e}"),
            }
        };
        for p in packets {
            refused += d.send_packet(p).is_err() as usize;
            drain(&mut d, false);
        }
        d.flush().unwrap();
        drain(&mut d, true);
        (got, refused + errors)
    }

    fn stream(n: usize) -> Vec<Packet> {
        (0..n)
            .map(|i| {
                let mut p = Packet::new(0, vec![(i * 7 % 251) as u8]);
                p.pts = Some(i as i64 * 4);
                p
            })
            .collect()
    }

    #[test]
    fn parallel_output_equals_sequential_output() {
        for n in [0usize, 1, 15, 16, 17, 47, 48, 49, 500, 2000] {
            let packets = stream(n);
            let (seq, seq_err) = run(1, &packets);
            let (par, par_err) = run(8, &packets);
            assert_eq!(seq.len() + seq_err, n);
            assert_eq!(seq, par, "{n} packets");
            assert_eq!(seq_err, par_err);
        }
    }

    #[test]
    fn reset_starts_a_fresh_stream() {
        let packets = stream(300);
        let mut d = ChunkedDecoder::new(|| Ok(Toy { prev: 0.0 }), ToyStage, cfg(), 8).unwrap();
        for p in &packets[..200] {
            let _ = d.send_packet(p);
        }
        d.reset();
        let mut first = None;
        for p in &packets[100..] {
            let _ = d.send_packet(p);
            while let Ok(f) = d.receive_frame() {
                first.get_or_insert(f);
            }
        }
        let f = first.unwrap().into_audio().unwrap();
        assert_eq!(f.pts, Some(400));
        // no memory of the packets before the reset, but the generator ran on
        let mut carry = Toy::INITIAL_CARRY;
        for p in &packets[..200] {
            carry = Toy::carry_after(carry, &p.data[0]);
        }
        assert_eq!(f.data, AudioData::F32(vec![vec![packets[100].data[0] as f32 + carry as f32; 4]]));
    }
}
