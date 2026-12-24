//! Chunk-parallel encoding (an FFFmpeg extension, `-chunks auto|N`).
//!
//! The frame stream is cut into chunks of N frames. Each chunk is encoded by its own
//! encoder instance on a worker thread and the resulting packets are stitched back
//! together in order. Every chunk starts with a keyframe, so the output is a normal
//! stream — but encoders that do not scale across cores by themselves (software AV1,
//! H.264 ...) now use all of them.
//!
//! Only meant for encoders whose packets come out in presentation order (no B-frames)
//! and whose stream headers depend only on the configuration.
use crossbeam_channel::{bounded, unbounded, Receiver, Sender};
use fffmpeg_core::registry::MakeEncoderFn;
use fffmpeg_core::traits::{Encoder, EncoderConfig};
use fffmpeg_core::{CodecParameters, Error, Frame, Packet, Result};
use std::collections::{BTreeMap, VecDeque};
use std::thread::JoinHandle;

type Job = (u64, Vec<Frame>);
type Done = (u64, Result<Vec<Packet>>);

pub struct ChunkedEncoder {
    params: CodecParameters,
    chunk_len: usize,
    cur: Vec<Frame>,
    next_chunk: u64,
    next_out: u64,
    tx_jobs: Option<Sender<Job>>,
    rx_done: Receiver<Done>,
    done: BTreeMap<u64, Vec<Packet>>,
    out: VecDeque<Packet>,
    in_flight: usize,
    max_in_flight: usize,
    workers: Vec<JoinHandle<()>>,
    flushed: bool,
}

fn encode_chunk(make: MakeEncoderFn, cfg: &EncoderConfig, frames: Vec<Frame>) -> Result<Vec<Packet>> {
    let mut enc = make(cfg)?;
    let mut out = Vec::with_capacity(frames.len());
    let drain = |enc: &mut Box<dyn Encoder>, out: &mut Vec<Packet>, until_eof: bool| -> Result<()> {
        let mut again = 0;
        loop {
            match enc.receive_packet() {
                Ok(p) => out.push(p),
                Err(Error::Eof) => return Ok(()),
                Err(Error::Again) => {
                    again += 1;
                    if !until_eof || again > 4 {
                        return Ok(());
                    }
                }
                Err(e) => return Err(e),
            }
        }
    };
    for f in &frames {
        enc.send_frame(f)?;
        drain(&mut enc, &mut out, false)?;
    }
    drop(frames);
    enc.flush()?;
    drain(&mut enc, &mut out, true)?;
    if let Some(first) = out.first_mut() {
        first.key = true;
    }
    Ok(out)
}

impl ChunkedEncoder {
    /// `chunk_len` = frames per chunk (0 = choose automatically), `workers` = parallel encoders (0 = auto).
    pub fn new(make: MakeEncoderFn, cfg: &EncoderConfig, chunk_len: usize, workers: usize) -> Result<ChunkedEncoder> {
        let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        let workers = if workers == 0 { cores } else { workers }.clamp(1, 64);
        // A throw-away instance provides the stream parameters (extradata).
        let params = make(cfg)?.params().clone();
        let fps = if cfg.params.frame_rate.is_valid() { cfg.params.frame_rate.as_f64() } else { 25.0 };
        let frame_bytes = cfg.params.pix_fmt.map_or(0, |f| f.image_size(cfg.params.width, cfg.params.height)).max(1);
        let chunk_len = if chunk_len > 0 {
            chunk_len
        } else {
            // ~1 second per chunk, but keep the frames held in memory under ~1.5 GiB.
            let by_time = fps.round() as usize;
            let by_mem = (1536usize << 20) / (frame_bytes * (workers + 1));
            by_time.min(by_mem).clamp(8, 600)
        };
        // Each worker encoder gets a small thread budget of its own (two threads each keeps the
        // cores busy while a short input yields fewer chunks than workers).
        let mut wcfg = cfg.clone();
        wcfg.threads = (cores / workers).max(2);
        let (tx_jobs, rx_jobs) = bounded::<Job>(0);
        let (tx_done, rx_done) = unbounded::<Done>();
        let mut handles = Vec::new();
        for i in 0..workers {
            let rx = rx_jobs.clone();
            let tx = tx_done.clone();
            let wcfg = wcfg.clone();
            let h = std::thread::Builder::new()
                .name(format!("chunk-enc-{i}"))
                .spawn(move || {
                    for (idx, frames) in rx.iter() {
                        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            encode_chunk(make, &wcfg, frames)
                        }))
                        .unwrap_or_else(|_| Err(Error::invalid("chunk encoder panicked")));
                        if tx.send((idx, r)).is_err() {
                            break;
                        }
                    }
                })
                .map_err(Error::Io)?;
            handles.push(h);
        }
        Ok(ChunkedEncoder {
            params,
            chunk_len,
            cur: Vec::with_capacity(chunk_len),
            next_chunk: 0,
            next_out: 0,
            tx_jobs: Some(tx_jobs),
            rx_done,
            done: BTreeMap::new(),
            out: VecDeque::new(),
            in_flight: 0,
            max_in_flight: workers,
            workers: handles,
            flushed: false,
        })
    }

    pub fn chunk_len(&self) -> usize {
        self.chunk_len
    }

    fn accept(&mut self, d: Done) -> Result<()> {
        let (idx, r) = d;
        self.in_flight -= 1;
        self.done.insert(idx, r?);
        while let Some(pkts) = self.done.remove(&self.next_out) {
            self.out.extend(pkts);
            self.next_out += 1;
        }
        Ok(())
    }

    fn submit(&mut self) -> Result<()> {
        if self.cur.is_empty() {
            return Ok(());
        }
        // Limit how far ahead of the output we may run (bounds memory).
        while self.in_flight >= self.max_in_flight {
            let d = self.rx_done.recv().map_err(|_| Error::invalid("chunk workers died"))?;
            self.accept(d)?;
        }
        let frames = std::mem::replace(&mut self.cur, Vec::with_capacity(self.chunk_len));
        let idx = self.next_chunk;
        self.next_chunk += 1;
        self.in_flight += 1;
        self.tx_jobs
            .as_ref()
            .ok_or_else(|| Error::invalid("encoder already flushed"))?
            .send((idx, frames))
            .map_err(|_| Error::invalid("chunk workers died"))
    }
}

impl Encoder for ChunkedEncoder {
    fn params(&self) -> &CodecParameters {
        &self.params
    }
    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        self.cur.push(frame.clone());
        if self.cur.len() >= self.chunk_len {
            self.submit()?;
        }
        Ok(())
    }
    fn receive_packet(&mut self) -> Result<Packet> {
        loop {
            if let Some(p) = self.out.pop_front() {
                return Ok(p);
            }
            if self.flushed {
                if self.in_flight == 0 {
                    return Err(Error::Eof);
                }
                let d = self.rx_done.recv().map_err(|_| Error::invalid("chunk workers died"))?;
                self.accept(d)?;
            } else {
                match self.rx_done.try_recv() {
                    Ok(d) => self.accept(d)?,
                    Err(_) => return Err(Error::Again),
                }
            }
        }
    }
    fn flush(&mut self) -> Result<()> {
        if !self.flushed {
            self.submit()?;
            self.flushed = true;
            self.tx_jobs = None;
        }
        Ok(())
    }
}

impl Drop for ChunkedEncoder {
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
    use fffmpeg_core::{CodecId, PixelFormat, Rational, VideoFrame};

    #[test]
    fn output_is_identical_to_serial_for_intra_codecs() {
        let mut params = CodecParameters::video(CodecId::RawVideo, 16, 8, PixelFormat::Yuv420p);
        params.frame_rate = Rational::new(25, 1);
        let cfg = EncoderConfig::new(params, Rational::new(1, 25));
        let frames: Vec<Frame> = (0..53)
            .map(|n| {
                let mut f = VideoFrame::new(PixelFormat::Yuv420p, 16, 8);
                f.planes[0].data.fill(n as u8);
                f.pts = Some(n);
                f.time_base = Rational::new(1, 25);
                Frame::Video(f)
            })
            .collect();
        let run = |enc: &mut dyn Encoder| -> Vec<Packet> {
            let mut out = Vec::new();
            for f in &frames {
                enc.send_frame(f).unwrap();
                while let Ok(p) = enc.receive_packet() {
                    out.push(p);
                }
            }
            enc.flush().unwrap();
            loop {
                match enc.receive_packet() {
                    Ok(p) => out.push(p),
                    Err(Error::Eof) => break,
                    Err(e) => panic!("{e}"),
                }
            }
            out
        };
        let mut serial = fffmpeg_raw::rawvideo::make_encoder(&cfg).unwrap();
        let a = run(serial.as_mut());
        let mut chunked = ChunkedEncoder::new(fffmpeg_raw::rawvideo::make_encoder, &cfg, 7, 4).unwrap();
        let b = run(&mut chunked);
        assert_eq!(a.len(), 53);
        assert_eq!(b.len(), 53);
        for (x, y) in a.iter().zip(&b) {
            assert_eq!(x.pts, y.pts);
            assert_eq!(x.data, y.data);
        }
    }
}
