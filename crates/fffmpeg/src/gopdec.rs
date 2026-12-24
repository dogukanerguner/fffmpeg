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
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

/// Packets in one GOP before we give up on GOP parallelism for this stream.
const MAX_GOP_PACKETS: usize = 600;
/// Default upper bound for decoded frames held in memory, in bytes (`-gop_memory <MiB>` before `-i`).
const MEMORY_BUDGET: usize = 9 << 28;

/// One GOP handed to a worker, and the channel its frames are streamed back on.
struct Gop {
    packets: Vec<Packet>,
    /// `None` once the GOP is complete or its consumer is gone.
    out: Mutex<Option<Sender<Result<Frame>>>>,
}

impl Gop {
    /// False when nobody is listening any more: stop decoding.
    fn deliver(&self, item: Result<Frame>) -> bool {
        let mut g = self.out.lock().unwrap();
        match g.as_ref() {
            Some(tx) if tx.send(item).is_ok() => true,
            _ => {
                *g = None;
                false
            }
        }
    }

    fn complete(&self) {
        *self.out.lock().unwrap() = None;
    }
}

type Job = Arc<Gop>;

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
    /// Upper bound for decoded frames waiting in memory, in bytes.
    budget: usize,
    workers: Vec<JoinHandle<()>>,
    tx_jobs: Option<Sender<Job>>,
    rx_jobs: Receiver<Job>,
    cur: Vec<Packet>,
    /// Frame channels of the GOPs handed out and not yet fully consumed, oldest first.
    gops: VecDeque<Receiver<Result<Frame>>>,
    /// Frames taken off the oldest GOP early to make room for a new one.
    ready: VecDeque<Result<Frame>>,
    /// GOPs allowed in flight; shrinks for long GOPs of big frames.
    window: usize,
    serial: Option<Box<dyn Decoder>>,
    flushed: bool,
}

/// Decodes `gop` with `dec`, streaming the frames to its channel.
fn decode_gop(dec: &mut Box<dyn Decoder>, gop: &Gop) {
    fn drain(dec: &mut Box<dyn Decoder>, gop: &Gop, until_eof: bool) -> bool {
        let mut again = 0;
        loop {
            match dec.receive_frame() {
                Ok(f) => {
                    if !gop.deliver(Ok(f)) {
                        return false;
                    }
                }
                Err(Error::Eof) => return true,
                Err(Error::Again) => {
                    again += 1;
                    if !until_eof || again > 4 {
                        return true;
                    }
                }
                Err(e) => return gop.deliver(Err(e)),
            }
        }
    }
    for p in &gop.packets {
        match dec.send_packet(p) {
            Ok(()) | Err(Error::Again) => {}
            Err(e) => {
                if !gop.deliver(Err(e)) {
                    return;
                }
            }
        }
        if !drain(dec, gop, false) {
            return;
        }
    }
    let _ = dec.flush();
    drain(dec, gop, true);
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
        let (tx_jobs, rx_jobs) = bounded(max_workers + 2);
        Ok(GopParallelDecoder {
            make,
            params: params.clone(),
            opts: wopts,
            mp4_form,
            nal_len,
            max_workers,
            budget: opts
                .get("gop_memory")
                .and_then(|v| v.parse::<usize>().ok())
                .map_or(MEMORY_BUDGET, |mb| mb.max(64) << 20),
            workers: Vec::new(),
            tx_jobs: Some(tx_jobs),
            rx_jobs,
            cur: Vec::new(),
            gops: VecDeque::new(),
            ready: VecDeque::new(),
            window: max_workers + 1,
            serial: None,
            flushed: false,
        })
    }

    fn spawn(&mut self) -> Result<()> {
        let rx = self.rx_jobs.clone();
        let (make, params, opts) = (self.make, self.params.clone(), self.opts.clone());
        let h = std::thread::Builder::new()
            .name(format!("gopdec-{}", self.workers.len()))
            .spawn(move || {
                // One decoder per worker, reused from GOP to GOP so its picture buffers stay warm.
                let mut dec: Option<Box<dyn Decoder>> = None;
                for gop in rx.iter() {
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        if dec.is_none() {
                            match make(&params, &opts) {
                                Ok(d) => dec = Some(d),
                                Err(e) => {
                                    gop.deliver(Err(e));
                                    return;
                                }
                            }
                        }
                        let d = dec.as_mut().unwrap();
                        decode_gop(d, &gop);
                        d.reset();
                    }));
                    if r.is_err() {
                        dec = None;
                        gop.deliver(Err(Error::invalid("decoder panicked")));
                    }
                    // Closing the channel tells the consumer that this GOP is complete.
                    gop.complete();
                }
            })
            .map_err(Error::Io)?;
        self.workers.push(h);
        Ok(())
    }

    /// Moves every remaining frame of the oldest GOP into `ready`, waiting for its worker.
    fn finish_oldest(&mut self) {
        if let Some(rx) = self.gops.pop_front() {
            self.ready.extend(rx.iter());
        }
    }

    fn submit(&mut self) -> Result<()> {
        if self.cur.is_empty() {
            return Ok(());
        }
        // Keep the decoded data in memory bounded: long GOPs of large frames get a smaller window.
        // 4:2:0 8-bit is assumed when the container does not say; the SPS may still differ slightly.
        let frame_bytes = (self.params.width.max(16) * self.params.height.max(16) * 3 / 2).max(1 << 16);
        let by_mem = self.budget / (frame_bytes * self.cur.len().max(1));
        self.window = by_mem.clamp(2, self.max_workers + 1);
        while self.gops.len() >= self.window {
            self.finish_oldest();
        }
        if self.gops.len() >= self.workers.len() && self.workers.len() < self.max_workers.min(self.window) {
            self.spawn()?;
        }
        let packets = std::mem::take(&mut self.cur);
        let (tx, rx) = unbounded();
        self.gops.push_back(rx);
        let gop = Arc::new(Gop { packets, out: Mutex::new(Some(tx)) });
        let jobs = self.tx_jobs.as_ref().ok_or_else(|| Error::invalid("decoder already flushed"))?;
        jobs.send(gop).map_err(|_| Error::invalid("decoder workers died"))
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
}

impl Decoder for GopParallelDecoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        self.send_packet_owned(packet.clone())
    }

    fn send_packet_owned(&mut self, packet: Packet) -> Result<()> {
        if let Some(dec) = self.serial.as_mut() {
            return dec.send_packet_owned(packet);
        }
        let idr = packet.key && h264_is_keyframe(&packet.data, self.mp4_form, self.nal_len);
        if idr {
            self.submit()?;
        }
        self.cur.push(packet);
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
            // Frames of earlier GOPs come first, also after a switch to the serial decoder.
            if let Some(rx) = self.gops.front() {
                let wait = self.flushed || self.serial.is_some();
                let got = if wait {
                    rx.recv().ok()
                } else {
                    match rx.try_recv() {
                        Ok(f) => Some(f),
                        Err(crossbeam_channel::TryRecvError::Empty) => return Err(Error::Again),
                        Err(crossbeam_channel::TryRecvError::Disconnected) => None,
                    }
                };
                match got {
                    Some(r) => return r,
                    None => {
                        self.gops.pop_front();
                        continue;
                    }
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
        // Workers blocked on a full pipeline see their frame channel close and stop.
        self.gops.clear();
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}
