//! GOP-parallel decoding for single-threaded inter-frame decoders.
//!
//! A closed GOP (everything from one IDR picture up to the next) decodes independently
//! of the rest of the stream. Whole GOPs are handed to worker threads, each with its own
//! decoder instance, and the frames are re-sequenced. A single-threaded decoder then
//! scales with the number of cores.
//!
//! Streams without regular IDR pictures (intra refresh, one endless GOP) fall back to a
//! single ordinary decoder, so nothing is buffered without bound.
use crossbeam_channel::{bounded, unbounded, Receiver, Sender};
use fffmpeg_core::h26x::h264_is_keyframe;
use fffmpeg_core::registry::MakeDecoderFn;
use fffmpeg_core::traits::Decoder;
use fffmpeg_core::{CodecId, CodecParameters, Error, Frame, Options, Packet, Result};
use std::collections::{BTreeMap, VecDeque};
use std::thread::JoinHandle;

/// Packets in one GOP before we give up on GOP parallelism for this stream.
const MAX_GOP_PACKETS: usize = 600;
/// Upper bound for decoded frames held in memory, in bytes.
const MEMORY_BUDGET: usize = 3 << 29;

type Job = (u64, Vec<Packet>);
type Done = (u64, Vec<Result<Frame>>);

pub fn is_supported(id: CodecId) -> bool {
    id == CodecId::H264
}

pub struct GopParallelDecoder {
    make: MakeDecoderFn,
    params: CodecParameters,
    opts: Options,
    mp4_form: bool,
    nal_len: usize,
    max_workers: usize,
    workers: Vec<JoinHandle<()>>,
    tx_jobs: Option<Sender<Job>>,
    rx_jobs: Receiver<Job>,
    tx_done: Sender<Done>,
    rx_done: Receiver<Done>,
    cur: Vec<Packet>,
    next_in: u64,
    next_out: u64,
    in_flight: usize,
    done: BTreeMap<u64, Vec<Result<Frame>>>,
    ready: VecDeque<Result<Frame>>,
    /// GOPs allowed in flight + finished-but-not-consumed; shrinks for long GOPs / big frames.
    window: usize,
    serial: Option<Box<dyn Decoder>>,
    flushed: bool,
}

fn decode_gop(
    make: MakeDecoderFn,
    params: &CodecParameters,
    opts: &Options,
    packets: Vec<Packet>,
) -> Vec<Result<Frame>> {
    let mut out = Vec::with_capacity(packets.len());
    let mut dec = match make(params, opts) {
        Ok(d) => d,
        Err(e) => return vec![Err(e)],
    };
    let drain = |dec: &mut Box<dyn Decoder>, out: &mut Vec<Result<Frame>>, until_eof: bool| {
        let mut again = 0;
        loop {
            match dec.receive_frame() {
                Ok(f) => out.push(Ok(f)),
                Err(Error::Eof) => return,
                Err(Error::Again) => {
                    again += 1;
                    if !until_eof || again > 4 {
                        return;
                    }
                }
                Err(e) => {
                    out.push(Err(e));
                    return;
                }
            }
        }
    };
    for p in &packets {
        match dec.send_packet(p) {
            Ok(()) | Err(Error::Again) => {}
            Err(e) => out.push(Err(e)),
        }
        drain(&mut dec, &mut out, false);
    }
    drop(packets);
    let _ = dec.flush();
    drain(&mut dec, &mut out, true);
    out
}

impl GopParallelDecoder {
    pub fn new(
        make: MakeDecoderFn,
        params: &CodecParameters,
        opts: &Options,
        threads: usize,
    ) -> Result<GopParallelDecoder> {
        let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        let max_workers = if threads == 0 { cores } else { threads }.clamp(1, 32);
        let mut wopts = opts.clone();
        wopts.set("threads", "1");
        // Fail on the caller's thread when this decoder cannot handle the stream at all.
        drop(make(params, &wopts)?);
        let mp4_form = params.extradata.first() == Some(&1);
        let nal_len = if mp4_form && params.extradata.len() > 4 { (params.extradata[4] & 3) as usize + 1 } else { 4 };
        let (tx_jobs, rx_jobs) = bounded(0);
        let (tx_done, rx_done) = unbounded();
        Ok(GopParallelDecoder {
            make,
            params: params.clone(),
            opts: wopts,
            mp4_form,
            nal_len,
            max_workers,
            workers: Vec::new(),
            tx_jobs: Some(tx_jobs),
            rx_jobs,
            tx_done,
            rx_done,
            cur: Vec::new(),
            next_in: 0,
            next_out: 0,
            in_flight: 0,
            done: BTreeMap::new(),
            ready: VecDeque::new(),
            window: max_workers + 2,
            serial: None,
            flushed: false,
        })
    }

    fn spawn(&mut self) -> Result<()> {
        let rx = self.rx_jobs.clone();
        let tx = self.tx_done.clone();
        let (make, params, opts) = (self.make, self.params.clone(), self.opts.clone());
        let h = std::thread::Builder::new()
            .name(format!("gopdec-{}", self.workers.len()))
            .spawn(move || {
                for (seq, packets) in rx.iter() {
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        decode_gop(make, &params, &opts, packets)
                    }))
                    .unwrap_or_else(|_| vec![Err(Error::invalid("decoder panicked"))]);
                    if tx.send((seq, r)).is_err() {
                        break;
                    }
                }
            })
            .map_err(Error::Io)?;
        self.workers.push(h);
        Ok(())
    }

    fn accept(&mut self, (seq, frames): Done) {
        self.in_flight -= 1;
        self.done.insert(seq, frames);
        while let Some(frames) = self.done.remove(&self.next_out) {
            self.next_out += 1;
            self.ready.extend(frames);
        }
    }

    fn submit(&mut self) -> Result<()> {
        if self.cur.is_empty() {
            return Ok(());
        }
        // Keep the decoded data in memory bounded: long GOPs of large frames get a smaller window.
        // 4:2:0 8-bit is assumed when the container does not say; the SPS may still differ slightly.
        let frame_bytes = (self.params.width.max(16) * self.params.height.max(16) * 3 / 2).max(1 << 16);
        let by_mem = MEMORY_BUDGET / (frame_bytes * self.cur.len().max(1));
        self.window = by_mem.clamp(2, self.max_workers + 2);
        if self.in_flight >= self.workers.len() && self.workers.len() < self.max_workers.min(self.window) {
            self.spawn()?;
        }
        while self.in_flight + self.done.len() + self.ready.len() / self.cur.len().max(1) >= self.window {
            if self.in_flight == 0 {
                break; // only the consumer can make room now
            }
            let d = self.rx_done.recv().map_err(|_| Error::invalid("decoder workers died"))?;
            self.accept(d);
        }
        let packets = std::mem::take(&mut self.cur);
        let seq = self.next_in;
        self.next_in += 1;
        self.in_flight += 1;
        let tx = self.tx_jobs.as_ref().ok_or_else(|| Error::invalid("decoder already flushed"))?;
        tx.send((seq, packets)).map_err(|_| Error::invalid("decoder workers died"))
    }

    /// No IDR in sight: continue with one ordinary decoder fed in order.
    fn go_serial(&mut self) -> Result<()> {
        let mut dec = (self.make)(&self.params, &self.opts)?;
        for p in std::mem::take(&mut self.cur) {
            match dec.send_packet(&p) {
                Ok(()) | Err(Error::Again) => {}
                Err(e) => self.ready.push_back(Err(e)),
            }
            loop {
                match dec.receive_frame() {
                    Ok(f) => self.ready.push_back(Ok(f)),
                    Err(Error::Again) | Err(Error::Eof) => break,
                    Err(e) => {
                        self.ready.push_back(Err(e));
                        break;
                    }
                }
            }
        }
        self.serial = Some(dec);
        Ok(())
    }

    fn pending_parallel(&self) -> bool {
        self.in_flight > 0 || !self.done.is_empty()
    }
}

impl Decoder for GopParallelDecoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        while let Ok(d) = self.rx_done.try_recv() {
            self.accept(d);
        }
        if let Some(dec) = self.serial.as_mut() {
            return dec.send_packet(packet);
        }
        let idr = packet.key && h264_is_keyframe(&packet.data, self.mp4_form, self.nal_len);
        if idr {
            self.submit()?;
        }
        self.cur.push(packet.clone());
        if self.cur.len() > MAX_GOP_PACKETS {
            self.go_serial()?;
        }
        Ok(())
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        loop {
            if let Some(r) = self.ready.pop_front() {
                return r;
            }
            if self.pending_parallel() {
                // Frames of earlier GOPs come first, also after a switch to the serial decoder.
                if self.flushed || self.serial.is_some() {
                    let d = self.rx_done.recv().map_err(|_| Error::invalid("decoder workers died"))?;
                    self.accept(d);
                    continue;
                }
                match self.rx_done.try_recv() {
                    Ok(d) => {
                        self.accept(d);
                        continue;
                    }
                    Err(_) => return Err(Error::Again),
                }
            }
            return match self.serial.as_mut() {
                Some(dec) => dec.receive_frame(),
                None if self.flushed => Err(Error::Eof),
                None => Err(Error::Again),
            };
        }
    }

    fn flush(&mut self) -> Result<()> {
        if !self.flushed {
            if let Some(dec) = self.serial.as_mut() {
                dec.flush()?;
            } else {
                self.submit()?;
            }
            self.flushed = true;
            self.tx_jobs = None;
        }
        Ok(())
    }
}

impl Drop for GopParallelDecoder {
    fn drop(&mut self) {
        self.tx_jobs = None;
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}
