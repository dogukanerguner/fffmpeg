//! The `lavfi` virtual input: a filtergraph made of source filters, exposed as a demuxer
//! (`-f lavfi -i "testsrc=size=1280x720:rate=30"`).
use crate::graph::Graph;
use fffmpeg_core::sample::interleave;
use fffmpeg_core::traits::Demuxer;
use fffmpeg_core::{
    CodecId, CodecParameters, Error, Frame, Input, MediaType, Metadata, Options, Packet, Rational, Result,
    SampleFormat, Stream,
};
use std::collections::VecDeque;

pub struct LavfiDemuxer {
    graph: Graph,
    streams: Vec<Stream>,
    meta: Metadata,
    queue: VecDeque<Packet>,
    done: bool,
}

pub fn open(input: Input, _opts: &Options) -> Result<Box<dyn Demuxer>> {
    let desc = input.name().to_string();
    let mut graph = Graph::parse(&desc, crate::registry())?;
    if !graph.inputs.is_empty() {
        return Err(Error::arg(format!("lavfi graph '{desc}' has unconnected inputs; it must consist of sources")));
    }
    if graph.outputs.is_empty() {
        return Err(Error::arg(format!("lavfi graph '{desc}' has no outputs")));
    }
    graph.configure(&[])?;
    let mut streams = Vec::new();
    for (i, o) in graph.outputs.iter().enumerate() {
        let info = o.info.clone().ok_or_else(|| Error::invalid("lavfi: output not configured"))?;
        let st = match info.media {
            MediaType::Video => {
                let mut p = CodecParameters::video(CodecId::RawVideo, info.width, info.height, info.pix_fmt);
                p.frame_rate = info.frame_rate;
                p.sar = info.sar;
                p.color = info.color;
                let mut st = Stream::new(i, p, info.time_base);
                st.start_time = Some(0);
                st
            }
            MediaType::Audio => {
                let mut p =
                    CodecParameters::audio(CodecId::PcmF32le, info.sample_rate, info.channels, SampleFormat::F32);
                p.bits_per_sample = 32;
                p.block_align = 4 * info.channels as u32;
                p.bit_rate = info.sample_rate as u64 * info.channels as u64 * 32;
                let mut st = Stream::new(i, p, Rational::new(1, info.sample_rate.max(1) as i64));
                st.start_time = Some(0);
                st
            }
            _ => return Err(Error::unsupported("lavfi: only audio and video outputs are supported")),
        };
        streams.push(st);
    }
    Ok(Box::new(LavfiDemuxer { graph, streams, meta: Metadata::new(), queue: VecDeque::new(), done: false }))
}

impl LavfiDemuxer {
    fn convert(&self, idx: usize, frame: Frame) -> Packet {
        let tb = self.streams[idx].time_base;
        match frame {
            Frame::Video(v) => {
                let mut p = Packet::new(idx, v.to_packed_bytes());
                let pts = v.pts.map(|t| fffmpeg_core::rescale(t, v.time_base, tb));
                p.pts = pts;
                p.dts = pts;
                p.duration = if v.duration > 0 { fffmpeg_core::rescale(v.duration, v.time_base, tb).max(1) } else { 1 };
                p.time_base = tb;
                p.key = true;
                p
            }
            Frame::Audio(a) => {
                let n = a.samples() as i64;
                let planes = a.data.to_f32();
                let inter = interleave(&planes);
                let mut bytes = Vec::with_capacity(inter.len() * 4);
                for s in inter {
                    bytes.extend_from_slice(&s.to_le_bytes());
                }
                let mut p = Packet::new(idx, bytes);
                let pts = a.pts.map(|t| fffmpeg_core::rescale(t, a.time_base, tb));
                p.pts = pts;
                p.dts = pts;
                p.duration = n;
                p.time_base = tb;
                p.key = true;
                p
            }
        }
    }
}

impl Demuxer for LavfiDemuxer {
    fn streams(&self) -> &[Stream] {
        &self.streams
    }
    fn metadata(&self) -> &Metadata {
        &self.meta
    }
    fn read_packet(&mut self) -> Result<Packet> {
        loop {
            if let Some(p) = self.queue.pop_front() {
                return Ok(p);
            }
            if self.done {
                return Err(Error::Eof);
            }
            let active = self.graph.pull_sources(None)?;
            let mut out: Vec<Packet> = self.graph.take_outputs().into_iter().map(|(i, f)| self.convert(i, f)).collect();
            // keep streams roughly interleaved by time
            out.sort_by(|a, b| {
                let ta = a.pts.unwrap_or(0) as f64 * a.time_base.as_f64();
                let tb = b.pts.unwrap_or(0) as f64 * b.time_base.as_f64();
                ta.partial_cmp(&tb).unwrap_or(std::cmp::Ordering::Equal)
            });
            self.queue.extend(out);
            if !active {
                self.done = true;
            }
        }
    }
}
