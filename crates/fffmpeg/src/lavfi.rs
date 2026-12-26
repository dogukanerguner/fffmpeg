//! The `lavfi` virtual input: a filtergraph made of source filters, exposed as a demuxer
//! (`-f lavfi -i "testsrc=size=1280x720:rate=30"`).
use crate::graph::Graph;
use fffmpeg_core::sample::{interleave, AudioData};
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
    // The sample format of an audio output is the one its frames arrive in (ffmpeg's
    // sources have their own: s16 for `sine`, doubles for `aevalsrc` ...), so the first
    // frames are produced here.
    let n_out = graph.outputs.len();
    let audio_out: Vec<bool> =
        graph.outputs.iter().map(|o| o.info.as_ref().is_some_and(|i| i.media == MediaType::Audio)).collect();
    let mut first: Vec<(usize, Frame)> = Vec::new();
    let mut fmts: Vec<Option<SampleFormat>> = vec![None; n_out];
    let mut done = false;
    if audio_out.iter().any(|a| *a) {
        for _ in 0..64 {
            let active = graph.pull_sources(None)?;
            for (i, f) in graph.take_outputs() {
                if let (Frame::Audio(a), Some(slot)) = (&f, fmts.get_mut(i)) {
                    slot.get_or_insert(a.data.format());
                }
                first.push((i, f));
            }
            if !active {
                done = true;
                break;
            }
            if (0..n_out).all(|i| !audio_out[i] || fmts[i].is_some()) {
                break;
            }
        }
    }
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
                let fmt = fmts[i].unwrap_or(SampleFormat::F32);
                let codec = match fmt {
                    SampleFormat::U8 => CodecId::PcmU8,
                    SampleFormat::S16 => CodecId::PcmS16le,
                    SampleFormat::S32 => CodecId::PcmS32le,
                    SampleFormat::F32 => CodecId::PcmF32le,
                    SampleFormat::F64 => CodecId::PcmF64le,
                };
                let bits = 8 * fmt.bytes() as u32;
                let mut p = CodecParameters::audio(codec, info.sample_rate, info.channels, fmt);
                p.bits_per_sample = bits;
                p.block_align = fmt.bytes() as u32 * info.channels as u32;
                p.bit_rate = info.sample_rate as u64 * info.channels as u64 * bits as u64;
                let mut st = Stream::new(i, p, Rational::new(1, info.sample_rate.max(1) as i64));
                st.start_time = Some(0);
                st
            }
            _ => return Err(Error::unsupported("lavfi: only audio and video outputs are supported")),
        };
        streams.push(st);
    }
    let mut d = LavfiDemuxer { graph, streams, meta: Metadata::new(), queue: VecDeque::new(), done };
    let mut out: Vec<Packet> = first.into_iter().map(|(i, f)| d.convert(i, f)).collect();
    sort_by_time(&mut out);
    d.queue.extend(out);
    Ok(Box::new(d))
}

/// Keep streams roughly interleaved by time.
fn sort_by_time(out: &mut [Packet]) {
    out.sort_by(|a, b| {
        let ta = a.pts.unwrap_or(0) as f64 * a.time_base.as_f64();
        let tb = b.pts.unwrap_or(0) as f64 * b.time_base.as_f64();
        ta.partial_cmp(&tb).unwrap_or(std::cmp::Ordering::Equal)
    });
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
                let fmt = self.streams[idx].params.sample_fmt.unwrap_or(SampleFormat::F32);
                let bytes = match a.data.convert(fmt) {
                    AudioData::U8(p) => interleave(&p),
                    AudioData::S16(p) => interleave(&p).iter().flat_map(|s| s.to_le_bytes()).collect(),
                    AudioData::S32(p) => interleave(&p).iter().flat_map(|s| s.to_le_bytes()).collect(),
                    AudioData::F32(p) => interleave(&p).iter().flat_map(|s| s.to_le_bytes()).collect(),
                    AudioData::F64(p) => interleave(&p).iter().flat_map(|s| s.to_le_bytes()).collect(),
                };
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
            sort_by_time(&mut out);
            self.queue.extend(out);
            if !active {
                self.done = true;
            }
        }
    }
}
