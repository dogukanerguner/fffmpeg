//! Order-preserving parallel decoding for codecs whose packets are independent
//! (still-image codecs, MJPEG, FLAC ...).
//!
//! Every worker thread owns its own decoder instance. Packets are handed out round
//! robin style through a rendezvous channel and the decoded frames are re-sequenced, so
//! the caller sees exactly what a single decoder would have produced — only sooner.
use crossbeam_channel::{bounded, unbounded, Receiver, Sender};
use fffmpeg_core::registry::MakeDecoderFn;
use fffmpeg_core::traits::Decoder;
use fffmpeg_core::{CodecId, CodecParameters, Error, Frame, Options, Packet, Result};
use std::collections::{BTreeMap, VecDeque};
use std::thread::JoinHandle;

type Done = (u64, Result<Vec<Frame>>);

/// Codecs where each packet decodes on its own, with no state carried between packets.
pub fn is_independent(id: CodecId) -> bool {
    use CodecId::*;
    matches!(id, Mjpeg | Png | Bmp | Ppm | Pgm | Pbm | Pam | Tga | Tiff | Qoi | ProRes | Flac)
}

pub struct ParallelDecoder {
    make: MakeDecoderFn,
    params: CodecParameters,
    opts: Options,
    max_workers: usize,
    workers: Vec<JoinHandle<()>>,
    tx_jobs: Option<Sender<(u64, Packet)>>,
    rx_jobs: Receiver<(u64, Packet)>,
    tx_done: Sender<Done>,
    rx_done: Receiver<Done>,
    next_in: u64,
    next_out: u64,
    in_flight: usize,
    done: BTreeMap<u64, Result<Vec<Frame>>>,
    ready: VecDeque<Result<Frame>>,
    flushed: bool,
}

fn decode_one(dec: &mut Box<dyn Decoder>, pkt: &Packet) -> Result<Vec<Frame>> {
    let mut out = Vec::with_capacity(1);
    match dec.send_packet(pkt) {
        Ok(()) | Err(Error::Again) => {}
        Err(e) => return Err(e),
    }
    loop {
        match dec.receive_frame() {
            Ok(f) => out.push(f),
            Err(Error::Again) | Err(Error::Eof) => return Ok(out),
            Err(e) => return if out.is_empty() { Err(e) } else { Ok(out) },
        }
    }
}

impl ParallelDecoder {
    pub fn new(
        make: MakeDecoderFn,
        params: &CodecParameters,
        opts: &Options,
        threads: usize,
    ) -> Result<ParallelDecoder> {
        let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        let max_workers = if threads == 0 { cores } else { threads }.clamp(1, 32);
        // The parallelism lives here: each worker's decoder stays single-threaded.
        let mut wopts = opts.clone();
        wopts.set("threads", "1");
        let opts = &wopts;
        // Fail early (and on the caller's thread) when the decoder cannot be opened at all.
        let first = make(params, opts)?;
        // (`send_packet` lets no more wait; a worker finds the next packet without anyone waking up)
        let (tx_jobs, rx_jobs) = bounded(max_workers * 2);
        let (tx_done, rx_done) = unbounded();
        let mut d = ParallelDecoder {
            make,
            params: params.clone(),
            opts: opts.clone(),
            max_workers,
            workers: Vec::new(),
            tx_jobs: Some(tx_jobs),
            rx_jobs,
            tx_done,
            rx_done,
            next_in: 0,
            next_out: 0,
            in_flight: 0,
            done: BTreeMap::new(),
            ready: VecDeque::new(),
            flushed: false,
        };
        d.spawn(Some(first))?;
        Ok(d)
    }

    fn spawn(&mut self, dec: Option<Box<dyn Decoder>>) -> Result<()> {
        let mut dec = match dec {
            Some(d) => d,
            None => (self.make)(&self.params, &self.opts)?,
        };
        let rx = self.rx_jobs.clone();
        let tx = self.tx_done.clone();
        let h = std::thread::Builder::new()
            .name(format!("pardec-{}", self.workers.len()))
            .spawn(move || {
                for (seq, pkt) in rx.iter() {
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| decode_one(&mut dec, &pkt)))
                        .unwrap_or_else(|_| Err(Error::invalid("decoder panicked")));
                    if tx.send((seq, r)).is_err() {
                        break;
                    }
                }
            })
            .map_err(Error::Io)?;
        self.workers.push(h);
        Ok(())
    }

    fn accept(&mut self, (seq, r): Done) {
        self.in_flight -= 1;
        self.done.insert(seq, r);
        while let Some(r) = self.done.remove(&self.next_out) {
            self.next_out += 1;
            match r {
                Ok(frames) => self.ready.extend(frames.into_iter().map(Ok)),
                Err(e) => self.ready.push_back(Err(e)),
            }
        }
    }
}

impl Decoder for ParallelDecoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        while let Ok(d) = self.rx_done.try_recv() {
            self.accept(d);
        }
        // Grow the pool while every worker is busy.
        if self.in_flight >= self.workers.len() && self.workers.len() < self.max_workers {
            self.spawn(None)?;
        }
        // Bound the amount of decoded data waiting to be consumed.
        while self.in_flight >= self.workers.len() * 2 || self.done.len() > self.max_workers * 4 {
            let d = self.rx_done.recv().map_err(|_| Error::invalid("decoder workers died"))?;
            self.accept(d);
        }
        let seq = self.next_in;
        self.next_in += 1;
        self.in_flight += 1;
        let tx = self.tx_jobs.as_ref().ok_or_else(|| Error::invalid("decoder already flushed"))?;
        tx.send((seq, packet.clone())).map_err(|_| Error::invalid("decoder workers died"))
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        loop {
            if let Some(r) = self.ready.pop_front() {
                return r;
            }
            if self.flushed {
                if self.in_flight == 0 {
                    return Err(Error::Eof);
                }
                let d = self.rx_done.recv().map_err(|_| Error::invalid("decoder workers died"))?;
                self.accept(d);
            } else {
                match self.rx_done.try_recv() {
                    Ok(d) => self.accept(d),
                    Err(_) => return Err(Error::Again),
                }
            }
        }
    }

    fn flush(&mut self) -> Result<()> {
        self.flushed = true;
        self.tx_jobs = None;
        Ok(())
    }
}

impl Drop for ParallelDecoder {
    fn drop(&mut self) {
        self.tx_jobs = None;
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fffmpeg_core::{PixelFormat, Rational, VideoFrame};

    #[test]
    fn frames_come_out_in_order_and_complete() {
        let params = CodecParameters::video(CodecId::RawVideo, 8, 8, PixelFormat::Gray8);
        let mut d = ParallelDecoder::new(fffmpeg_raw::rawvideo::make_decoder, &params, &Options::new(), 6).unwrap();
        let mut got = Vec::new();
        for n in 0..500i64 {
            let mut f = VideoFrame::new(PixelFormat::Gray8, 8, 8);
            f.planes[0].data.fill((n % 251) as u8);
            let mut p = Packet::new(0, f.to_packed_bytes());
            p.pts = Some(n);
            p.time_base = Rational::new(1, 25);
            d.send_packet(&p).unwrap();
            while let Ok(Frame::Video(v)) = d.receive_frame() {
                got.push((v.pts, v.planes[0].data[0]));
            }
        }
        d.flush().unwrap();
        loop {
            match d.receive_frame() {
                Ok(Frame::Video(v)) => got.push((v.pts, v.planes[0].data[0])),
                Err(Error::Eof) => break,
                other => panic!("unexpected {:?}", other.map(|_| ())),
            }
        }
        assert_eq!(got.len(), 500);
        for (n, (pts, v)) in got.iter().enumerate() {
            assert_eq!(*pts, Some(n as i64));
            assert_eq!(*v, (n % 251) as u8);
        }
    }
}
