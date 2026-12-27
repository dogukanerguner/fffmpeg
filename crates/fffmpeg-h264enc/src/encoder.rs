//! The encoder object: picture scheduling, reference management, packet output.
use crate::bits::write_nal;
use crate::cabac::CabacEncoder;
use crate::config::{Params, RateControl};
use crate::deblock::Deblock;
use crate::frame::{Picture, Plane, Recon};
use crate::headers::{self, SliceHeader};
use crate::lookahead::{self, Est, LowRes};
use crate::mbenc::{FrameEnc, MbEnc, SLICE_B, SLICE_I, SLICE_P};
use crate::par;
use crate::ratecontrol::{FirstPass, Planned, RateCtl};
use crate::slice;
use crate::state::*;
use crate::transform::quant_tables;
use fffmpeg_core::force_key::ForcedKeys;
use fffmpeg_core::h26x::AvcConfig;
use fffmpeg_core::{
    rescale, CodecId, CodecParameters, Decoder, Encoder, EncoderConfig, Error, Frame, Packet, PixelFormat, Rational,
    Result, VideoFrame,
};
use fffmpeg_h264dsp::Dsp;
use std::collections::{BTreeMap, VecDeque};
use std::io::{Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// A picture waiting to be coded.
struct InFrame {
    pic: Picture,
    low: Option<Arc<LowRes>>,
    /// Cost estimate against the picture displayed just before this one.
    adj: Option<Arc<Est>>,
    /// Other cost estimates, by the display indices of their references.
    ests: Vec<((i64, i64), Arc<Est>)>,
    display: i64,
    pts: i64,
    duration: i64,
    /// The caller wants a key picture here.
    force_key: bool,
}

/// Compares the encoder's reconstruction with what the native decoder makes of the packets.
struct Verifier {
    dec: fffmpeg_h264::H264Decoder,
    recon: BTreeMap<i64, Vec<u8>>,
    next: i64,
}

type LastLook = (Arc<LowRes>, Option<Arc<Est>>);

/// What the look-ahead stage hands back: the picture and its look-ahead data.
type Looked = (Picture, Arc<LowRes>, Option<Arc<Est>>);

/// What the entropy coder hands back: the slice data and the CABAC context states
/// at its end.
type Coded = (Vec<u8>, Box<crate::cabac::States>);

/// A picture between the decisions about it as a whole and its entropy coding.
struct Job {
    inp: InFrame,
    slice_type: u8,
    idr: bool,
    is_ref: bool,
    /// Position in coding order.
    coded: u64,
    /// Look-ahead cost.
    cost: u64,
    /// Macroblock tree QP offsets.
    tree: Option<Vec<f32>>,
    rec: Recon,
    l0: Vec<Arc<Recon>>,
    l1: Vec<Arc<Recon>>,
    /// Display indices of the references.
    ref_ids: [Vec<i32>; 2],
    /// QP before the adaptive offsets.
    base_qp: f64,
    hint: Option<Arc<Est>>,
    hint_scale: [i32; 2],
    st: Arc<MbState>,
    qp_mb: Vec<u8>,
    hdr: SliceHeader,
    /// Context states the rate estimates start from (none: the initial ones).
    ctx: Option<Box<crate::cabac::States>>,
    /// Intra macroblocks, skipped macroblocks, cost.
    stats: [u64; 3],
    avg_qp: f64,
}

/// A picture whose packet is not out yet.
struct Pending {
    /// Position in coding order.
    coded: u64,
    /// The slice, unless the entropy stage still has it.
    slice: Option<Coded>,
    st: Arc<MbState>,
    slice_type: u8,
    idr: bool,
    is_ref: bool,
    display: i64,
    qp: i32,
    avg_qp: f64,
    base_qp: f64,
    cost: u64,
    stats: [u64; 3],
    hist: [u32; 8],
    pts: i64,
    dts: i64,
    duration: i64,
}

pub struct H264Encoder {
    p: Arc<Params>,
    params: CodecParameters,
    /// Macroblock states and quantiser maps that no picture uses at the moment.
    free_sts: Vec<Arc<MbState>>,
    free_qp: Vec<Vec<u8>>,
    /// Pictures coded so far.
    coded: u64,
    /// Entropy coding beside the analysis of the next picture (with threads, and
    /// when rate control can do without the size of the picture).
    stage: Option<par::Stage<Coded>>,
    pending: VecDeque<Pending>,
    /// Context states of coded pictures (coding position, slice type) that are not
    /// in `ctx_est` yet.
    ctx_staged: Vec<(u64, u8, Box<crate::cabac::States>)>,
    dsp: Dsp,
    queue: VecDeque<InFrame>,
    next_display: i64,
    /// Presentation timestamps of all pictures not yet used as a decode timestamp, display order.
    pts_fifo: VecDeque<i64>,
    packets_out: u64,
    first_pts: Option<i64>,
    frame_duration: i64,
    next_pts: i64,
    dpb: Vec<Arc<Recon>>,
    pool: Vec<Recon>,
    /// Source pictures and look-ahead planes to use again (fresh memory is slow).
    pics: Vec<Picture>,
    low_planes: Vec<[Plane; 4]>,
    /// Look-ahead pictures that were encoded; their planes return to `low_planes`
    /// once nothing else refers to them.
    retired: Vec<Arc<LowRes>>,
    frame_num: u32,
    idr_pic_id: u32,
    last_idr_display: i64,
    /// Length of the last run of B pictures.
    last_run: usize,
    headers: Vec<u8>,
    out: VecDeque<Packet>,
    eof: bool,
    dump: Option<std::fs::File>,
    verifier: Option<Verifier>,
    threads: Option<Arc<par::Pool>>,
    rc: RateCtl,
    /// `-force_key_frames`.
    forced: ForcedKeys,
    /// The look-ahead estimates costs (needed by some of the enabled tools).
    use_est: bool,
    /// Low resolution version of the picture that arrived last.
    /// The look-ahead data of the picture that arrived last: its low resolution
    /// version and its estimate against the one before.
    last: Arc<std::sync::Mutex<Option<LastLook>>>,
    /// Look-ahead beside the encoding (with three threads or more, unless the delay
    /// of a few pictures is unwanted), and the pictures that are in it.
    look_stage: Option<par::Stage<Looked>>,
    arriving: VecDeque<InFrame>,
    /// Low resolution version and display index of the last coded I or P picture.
    anchor_low: Option<Arc<LowRes>>,
    anchor: Option<i64>,
    print_stats: bool,
    /// Statistics for a second pass.
    stats_out: Option<std::io::BufWriter<std::fs::File>>,
    /// Wall-clock time per stage (printed with `FFFH264_TIMES`): load, low resolution
    /// and adjacent estimate, analysis, entropy + filter, everything.
    times: Option<[std::time::Duration; 5]>,
    /// CABAC context states at the end of the last picture of each slice type, of the
    /// pictures at least two before the current one in coding order (the one right
    /// before it may still be in the entropy stage).
    ctx_est: [Option<Box<crate::cabac::States>>; 3],
}

/// Weight of the look-ahead cost of a B picture against that of a P picture: B
/// pictures are coded coarser and their residual is mostly dropped (measured).
const B_COST: f64 = 0.5;

/// Weight of the QP the reference pictures' macroblocks ended up with, against the one
/// rate control gave them, in the QP of a B picture (measured).
const B_FOLLOWS: f64 = 0.3;

/// Strength of the macroblock tree at `qcomp` 0 (measured).
const TREE_STRENGTH: f32 = 4.0;

/// Weight of the list 1 prediction in implicit weighted bi-prediction, in 64ths
/// (clause 8.4.2.3.1).
fn implicit_weight(cur: i32, poc0: i32, poc1: i32) -> i32 {
    let tb = (cur - poc0).clamp(-128, 127);
    let td = (poc1 - poc0).clamp(-128, 127);
    if td == 0 {
        return 32;
    }
    let tx = (16384 + (td / 2).abs()) / td;
    let scale = ((tb * tx + 32) >> 6).clamp(-1024, 1023) >> 2;
    if (-64..=128).contains(&scale) {
        scale
    } else {
        32
    }
}

pub fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    Ok(Box::new(H264Encoder::new(cfg)?))
}

impl H264Encoder {
    pub fn new(cfg: &EncoderConfig) -> Result<H264Encoder> {
        let p = Arc::new(Params::from_config(cfg)?);
        let mut headers = Vec::new();
        write_nal(&mut headers, true, true, 3, 7, &headers::sps(&p));
        write_nal(&mut headers, true, true, 3, 8, &headers::pps(&p));
        let avc = AvcConfig::from_annexb(&headers).ok_or_else(|| Error::invalid("libfffh264: bad parameter sets"))?;
        let mut params = CodecParameters::video(CodecId::H264, p.width, p.height, PixelFormat::Yuv420p);
        params.frame_rate = p.fps;
        params.sar = cfg.params.sar;
        params.color = cfg.params.color;
        params.profile = Some(p.profile.idc() as i32);
        params.level = Some(p.level_idc as i32);
        params.bit_rate = match p.rc {
            RateControl::Abr(b) => b,
            _ => 0,
        };
        params.extradata = if p.annexb { avc.to_annexb() } else { avc.to_avcc_full() };
        let frame_duration = rescale(1, Rational::new(p.fps.den, p.fps.num), p.time_base).max(1);
        let dump = match &p.dump_recon {
            Some(path) => Some(std::fs::File::create(path)?),
            None => None,
        };
        let verifier = if p.verify {
            let mut dp = params.clone();
            dp.extradata = avc.to_annexb();
            Some(Verifier { dec: fffmpeg_h264::H264Decoder::with_threads(&dp, 1)?, recon: BTreeMap::new(), next: 0 })
        } else {
            None
        };
        let nthreads = if p.threads == 0 {
            std::thread::available_parallelism().map_or(1, |n| n.get()).min(16)
        } else {
            p.threads
        };
        let threads = if nthreads > 1 {
            Some(Arc::new(
                par::Pool::new(nthreads)
                    .map_err(|e| Error::invalid(format!("libfffh264: cannot start threads: {e}")))?,
            ))
        } else {
            None
        };
        let first_pass = match &p.stats {
            Some(path) if p.pass & 2 != 0 => {
                let text = std::fs::read_to_string(path).map_err(|e| {
                    Error::arg(format!("libfffh264: cannot read the statistics of the first pass ({path}): {e}"))
                })?;
                Some(FirstPass::parse(&text, &p)?)
            }
            _ => None,
        };
        let stats_out = match &p.stats {
            Some(path) if p.pass & 1 != 0 => {
                let f = std::fs::File::create(path)
                    .map_err(|e| Error::arg(format!("libfffh264: cannot write the statistics file {path}: {e}")))?;
                let mut f = std::io::BufWriter::new(f);
                f.write_all(FirstPass::header(&p).as_bytes())?;
                Some(f)
            }
            _ => None,
        };
        let rc = RateCtl::new(&p, first_pass);
        let stage = if threads.is_some() && !rc.needs_bits() {
            Some(
                par::Stage::new("fffh264-entropy", (nthreads / 3).clamp(1, 4))
                    .map_err(|e| Error::invalid(format!("libfffh264: cannot start threads: {e}")))?,
            )
        } else {
            None
        };
        let use_est = p.scenecut > 0 || (p.b_adapt && p.bframes > 0) || !matches!(p.rc, RateControl::Cqp(_));
        let look_stage = if nthreads >= 3 && !p.zerolatency {
            Some(
                par::Stage::new("fffh264-look", 1)
                    .map_err(|e| Error::invalid(format!("libfffh264: cannot start threads: {e}")))?,
            )
        } else {
            None
        };
        Ok(H264Encoder {
            threads,
            rc,
            stats_out,
            forced: ForcedKeys::parse(&cfg.options, "libfffh264")?,
            use_est,
            last: Default::default(),
            look_stage,
            arriving: VecDeque::new(),
            anchor_low: None,
            anchor: None,
            ctx_est: [None, None, None],
            print_stats: std::env::var_os("FFFH264_STATS").is_some(),
            times: std::env::var_os("FFFH264_TIMES").map(|_| Default::default()),
            free_sts: Vec::new(),
            free_qp: Vec::new(),
            coded: 0,
            stage,
            pending: VecDeque::new(),
            ctx_staged: Vec::new(),
            dsp: Dsp::best(),
            queue: VecDeque::new(),
            next_display: 0,
            pts_fifo: VecDeque::new(),
            packets_out: 0,
            first_pts: None,
            frame_duration,
            next_pts: 0,
            dpb: Vec::new(),
            pool: Vec::new(),
            pics: Vec::new(),
            low_planes: Vec::new(),
            retired: Vec::new(),
            frame_num: 0,
            last_run: p.bframes,
            idr_pic_id: 0,
            last_idr_display: 0,
            headers,
            out: VecDeque::new(),
            eof: false,
            dump,
            verifier,
            params,
            p,
        })
    }

    fn load(&mut self, v: &VideoFrame) -> Result<Picture> {
        let p = &self.p;
        let gray = v.format == PixelFormat::Gray8;
        if v.format != PixelFormat::Yuv420p && !gray {
            return Err(Error::unsupported(format!("libfffh264: frame is {}, expected yuv420p", v.format)));
        }
        if v.width != p.width || v.height != p.height {
            return Err(Error::arg(format!(
                "libfffh264: encoder was opened for {}x{} but received a {}x{} frame",
                p.width, p.height, v.width, v.height
            )));
        }
        let planes = if gray { 1 } else { 3 };
        if v.planes.len() < planes {
            return Err(Error::invalid("libfffh264: video frame has too few planes"));
        }
        for (i, pl) in v.planes.iter().take(planes).enumerate() {
            let (w, h) = if i == 0 { (p.width, p.height) } else { (p.width / 2, p.height / 2) };
            if pl.stride < w || pl.data.len() < pl.stride * (h - 1) + w {
                return Err(Error::invalid(format!("libfffh264: video frame plane {i} is smaller than the picture")));
            }
        }
        let mut pic = self.pics.pop().unwrap_or_else(|| Picture::new(p.mb_w, p.mb_h, 0));
        pic.y.load(&v.planes[0].data, v.planes[0].stride, p.width, p.height);
        let (cw, ch) = (p.width / 2, p.height / 2);
        if gray {
            let neutral = vec![128u8; cw];
            pic.u.load(&neutral, 0, cw, ch);
            pic.v.load(&neutral, 0, cw, ch);
        } else {
            pic.u.load(&v.planes[1].data, v.planes[1].stride, cw, ch);
            pic.v.load(&v.planes[2].data, v.planes[2].stride, cw, ch);
        }
        Ok(pic)
    }

    fn take_recon(&mut self) -> Recon {
        self.pool.pop().unwrap_or_else(|| Recon::new(self.p.mb_w, self.p.mb_h))
    }

    fn key_due(&self, k: usize) -> bool {
        self.queue[k].force_key || self.queue[k].display - self.last_idr_display >= self.p.keyint as i64
    }

    /// Is picture `k` of the queue the first of a new scene?
    fn scenecut(&self, k: usize) -> bool {
        let f = &self.queue[k];
        let (Some(low), Some(adj)) = (&f.low, &f.adj) else { return false };
        if self.p.scenecut <= 0 {
            return false;
        }
        let gop = (f.display - self.last_idr_display) as f64;
        let (min_k, max_k) = (self.p.min_keyint as f64, self.p.keyint as f64);
        let t_max = self.p.scenecut as f64 / 100.0;
        let t_min = t_max * 0.25;
        let bias = if gop <= min_k / 4.0 {
            t_min / 4.0
        } else if gop <= min_k {
            t_min * gop / min_k
        } else {
            t_min + (t_max - t_min) * (gop - min_k) / (max_k - min_k).max(1.0)
        };
        adj.cost as f64 >= (1.0 - bias) * low.intra_sum as f64
    }

    /// Cost estimate of queue entry `k` predicted from `r0` (and `r1`), cached.
    fn est(&mut self, k: usize, r0: &Arc<LowRes>, r1: Option<&Arc<LowRes>>) -> Arc<Est> {
        let f = &self.queue[k];
        if r1.is_none() && r0.display == f.display - 1 {
            if let Some(a) = &f.adj {
                return a.clone();
            }
        }
        let key = (r0.display, r1.map_or(-1, |r| r.display));
        if let Some((_, e)) = f.ests.iter().find(|(k, _)| *k == key) {
            return e.clone();
        }
        let low = f.low.as_ref().expect("look-ahead data");
        // Start from the motion towards the previous picture, scaled by distance.
        let scale = [(f.display - r0.display) as i32, r1.map_or(0, |r| (f.display - r.display) as i32)];
        let hint = f.adj.as_ref().map(|a| (&**a, scale));
        let e = Arc::new(lookahead::estimate(self.threads.as_deref(), low, r0, r1.map(|r| &**r), hint));
        self.queue[k].ests.push((key, e.clone()));
        e
    }

    /// Look-ahead cost of coding queue entries `0..n` as B pictures and `n` as P.
    fn structure_cost(&mut self, anchor: &Arc<LowRes>, n: usize) -> u64 {
        let mut cost = self.est(n, anchor, None).cost;
        let r1 = self.queue[n].low.clone().unwrap();
        for k in 0..n {
            cost += (self.est(k, anchor, Some(&r1)).cost as f64 * B_COST) as u64;
        }
        cost
    }

    /// Macroblock tree QP offsets of queue entry `a`, the anchor after `a` B pictures,
    /// and of the B picture between that serves as a reference.
    ///
    /// Information flows along the references the pictures will really have: anchors
    /// predict from the anchor before, B pictures from the anchors (or the referenced B
    /// picture) around them. Later runs of B pictures are taken to be as long as this one.
    fn tree_offsets(&mut self, a: usize) -> [Option<Vec<f32>>; 2] {
        if !self.p.mbtree || matches!(self.p.rc, RateControl::Cqp(_)) {
            return [None, None];
        }
        let mut last = (self.queue.len() - 1).min(a + self.p.lookahead);
        for k in a + 1..=last {
            if self.key_due(k) || self.scenecut(k) || self.queue[k].adj.is_none() {
                last = k - 1;
                break;
            }
        }
        if a > 0 {
            self.last_run = a;
        }
        let run = if a > 0 { a } else { self.last_run };
        let n = self.p.mb_w * self.p.mb_h;
        let mut anchors = vec![a];
        while *anchors.last().unwrap() < last {
            anchors.push((anchors.last().unwrap() + run + 1).min(last));
        }
        let mut prop = vec![0f32; n];
        for w in anchors.windows(2).rev() {
            let r0 = self.queue[w[0]].low.clone().unwrap();
            let mut to = vec![0f32; n];
            self.flow_b(&r0, w[0] + 1, w[1], [&mut to, &mut prop]);
            let e = self.est(w[1], &r0, None);
            self.flow(w[1], &e, Some(&prop), None, [Some(&mut to), None]);
            prop = to;
        }
        let mut mid = None;
        if a > 0 {
            if let Some(r0) = self.anchor_low.clone() {
                mid = self.flow_b(&r0, 0, a, [&mut vec![0f32; n], &mut prop]);
            }
        }
        [Some(self.offsets(a, &prop)), mid.map(|(k, p)| self.offsets(k, &p))]
    }

    fn offsets(&self, k: usize, prop: &[f32]) -> Vec<f32> {
        let strength = TREE_STRENGTH * (1.0 - self.p.qcomp);
        let low = self.queue[k].low.as_ref().unwrap();
        let aq = self.aq_of(low);
        prop.iter()
            .zip(&low.intra)
            .enumerate()
            .map(|(i, (&p, &ic))| {
                let ic = ic.max(1) as f32 * lookahead::aq_weight(aq, i);
                -strength * crate::fmath::log2(((ic + p) / ic) as f64) as f32
            })
            .collect()
    }

    fn aq_of<'a>(&self, low: &'a LowRes) -> Option<&'a [f32]> {
        (self.p.aq_strength > 0.0).then_some(&low.aq[..])
    }

    fn flow(
        &self,
        k: usize,
        est: &Est,
        prop_in: Option<&[f32]>,
        scaled: Option<[i32; 2]>,
        out: [Option<&mut [f32]>; 2],
    ) {
        let low = self.queue[k].low.as_ref().unwrap();
        let f = lookahead::Flow { est, intra: &low.intra, aq: self.aq_of(low), prop_in, scaled };
        lookahead::propagate(&f, out, self.p.mb_w, self.p.mb_h);
    }

    /// The flow from the B pictures `from..to` of the queue to the anchors around them:
    /// `r0` before and entry `to` after. Returns what the referenced one passes on.
    fn flow_b(
        &mut self,
        r0: &Arc<LowRes>,
        from: usize,
        to: usize,
        out: [&mut Vec<f32>; 2],
    ) -> Option<(usize, Vec<f32>)> {
        let [o0, o1] = out;
        let r1 = self.queue[to].low.clone().unwrap();
        let mut mid = (self.p.b_pyramid && to - from >= 2).then(|| (from + (to - from) / 2, vec![0f32; o0.len()]));
        let mk = mid.as_ref().map(|m| m.0);
        let one =
            |s: &mut Self, k: usize, l0: &Arc<LowRes>, l1: &Arc<LowRes>, p: Option<&[f32]>, o: [&mut [f32]; 2]| {
                let [a, b] = o;
                let d = s.queue[k].display;
                // The motion between neighbours, scaled, instead of a search per pair.
                if let Some(e) = s.queue[k].adj.clone() {
                    let scale = [(d - l0.display) as i32, (d - l1.display) as i32];
                    s.flow(k, &e, p, Some(scale), [Some(a), Some(b)]);
                }
            };
        for k in from..to {
            match (&mut mid, mk) {
                (Some(_), Some(m)) if k == m => {}
                (Some((_, mp)), Some(m)) => {
                    let ml = self.queue[m].low.clone().unwrap();
                    if k < m {
                        one(self, k, r0, &ml, None, [o0, mp]);
                    } else {
                        one(self, k, &ml, &r1, None, [mp, o1]);
                    }
                }
                _ => one(self, k, r0, &r1, None, [o0, o1]),
            }
        }
        if let Some((m, mp)) = &mid {
            one(self, *m, r0, &r1, Some(mp), [o0, o1]);
        }
        mid
    }

    /// Queue a picture with its look-ahead data and encode what is ready.
    fn enqueue(&mut self, pic: Picture, pts: i64, duration: i64) -> Result<()> {
        let force_key = self.forced.wants_key(pts, self.p.time_base);
        let display = self.next_display;
        self.next_display += 1;
        let want_aq = self.p.aq_strength > 0.0 && !matches!(self.p.rc, RateControl::Cqp(_));
        let t0 = std::time::Instant::now();
        let mut frame = InFrame { pic, low: None, adj: None, ests: Vec::new(), display, pts, duration, force_key };
        if self.use_est || want_aq {
            let mut k = 0;
            while k < self.retired.len() {
                if Arc::strong_count(&self.retired[k]) == 1 {
                    if let Ok(l) = Arc::try_unwrap(self.retired.swap_remove(k)) {
                        self.low_planes.push(l.planes);
                    }
                } else {
                    k += 1;
                }
            }
            let planes = self.low_planes.pop();
            let (mb_w, mb_h, use_est, last) = (self.p.mb_w, self.p.mb_h, self.use_est, self.last.clone());
            // The low resolution picture and the estimate against the picture before.
            let look = move |pool: Option<&par::Pool>, pic: &Picture| {
                let low = Arc::new(LowRes::new(pool, pic, mb_w, mb_h, display, want_aq, planes));
                let mut adj = None;
                if use_est {
                    let mut last = last.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some((prev, prev_adj)) = &*last {
                        adj = Some(Arc::new(lookahead::estimate_adjacent(pool, &low, prev, prev_adj.as_deref())));
                    }
                    *last = Some((low.clone(), adj.clone()));
                }
                (low, adj)
            };
            if let Some(stage) = &self.look_stage {
                // It runs beside the encoding of earlier pictures, which therefore
                // start a few pictures later: the decisions stay the same.
                let InFrame { pic, .. } = std::mem::replace(
                    &mut frame,
                    InFrame {
                        pic: Picture::new(0, 0, 0),
                        low: None,
                        adj: None,
                        ests: Vec::new(),
                        display,
                        pts,
                        duration,
                        force_key,
                    },
                );
                stage.submit(move || {
                    let (low, adj) = look(None, &pic);
                    (pic, low, adj)
                });
                self.arriving.push_back(frame);
                if let Some(t) = &mut self.times {
                    t[1] += t0.elapsed();
                }
                // A group of pictures is encoded in one go when its last one is seen:
                // with a group's worth of pictures under way here, their look-ahead
                // falls into the time the group before them takes.
                return if self.arriving.len() > self.p.bframes + 1 { self.arrived() } else { Ok(()) };
            }
            let (low, adj) = look(self.threads.as_deref(), &frame.pic);
            (frame.low, frame.adj) = (Some(low), adj);
        }
        if let Some(t) = &mut self.times {
            t[1] += t0.elapsed();
        }
        self.queue.push_back(frame);
        self.process(false)
    }

    /// Take the look-ahead data of the oldest picture under way from the stage and
    /// let the encoder see the picture.
    fn arrived(&mut self) -> Result<()> {
        let Some(mut frame) = self.arriving.pop_front() else { return Ok(()) };
        let (pic, low, adj) = self.look_stage.as_mut().expect("pictures only wait for a look-ahead stage").collect();
        (frame.pic, frame.low, frame.adj) = (pic, Some(low), adj);
        self.queue.push_back(frame);
        self.process(false)
    }

    /// Code the pictures that are ready. With `flush`, everything that is queued.
    fn process(&mut self, flush: bool) -> Result<()> {
        loop {
            if self.queue.is_empty() {
                return Ok(());
            }
            let need = if self.p.zerolatency { 1 } else { self.p.lookahead.max(self.p.bframes + 1) };
            if !flush && self.queue.len() < need {
                return Ok(());
            }
            if self.anchor.is_none() || self.key_due(0) {
                self.encode_anchor(0, SLICE_I, true)?;
                continue;
            }
            if self.scenecut(0) {
                let idr = self.queue[0].display - self.last_idr_display >= self.p.min_keyint as i64;
                self.encode_anchor(0, SLICE_I, idr)?;
                continue;
            }
            // A run of B pictures followed by a P picture; the run does not cross a
            // key picture or a scene cut.
            let mut max_b = self.p.bframes.min(self.queue.len() - 1);
            for k in 1..=max_b {
                if self.key_due(k) || self.scenecut(k) {
                    max_b = k - 1;
                    break;
                }
            }
            let mut nb = max_b;
            if self.p.b_adapt && max_b > 0 {
                if let Some(anchor) = self.anchor_low.clone() {
                    // Compare against coding the same pictures as a chain of P pictures.
                    let chain = |s: &Self, n: usize| -> u64 {
                        (0..=n).map(|k| s.queue[k].adj.as_ref().map_or(0, |e| e.cost)).sum()
                    };
                    nb = 0;
                    if self.structure_cost(&anchor, max_b) < chain(self, max_b) {
                        nb = max_b;
                    } else if max_b > 1 && self.structure_cost(&anchor, 1) < chain(self, 1) {
                        nb = 1;
                    }
                }
            }
            self.encode_anchor(nb, SLICE_P, false)?;
        }
    }

    /// Code queue entry `a` as an anchor (I or P) and the `a` pictures before it as B.
    fn encode_anchor(&mut self, a: usize, slice_type: u8, idr: bool) -> Result<()> {
        let [tree, mid_tree] = self.tree_offsets(a);
        let prev_anchor = self.anchor_low.clone();
        let mut costs = vec![0u64; a + 1];
        if self.use_est {
            let low = self.queue[a].low.clone().unwrap();
            costs[a] = match (&prev_anchor, slice_type) {
                (Some(r0), SLICE_P) => self.est(a, r0, None).cost,
                _ => low.intra_sum,
            };
            if let Some(r0) = &prev_anchor {
                // The fast presets do without estimates of their B pictures: the cost
                // towards the previous picture stands in, and so does its motion.
                let light = !self.p.b_adapt;
                for (k, c) in costs.iter_mut().enumerate().take(a) {
                    *c = match &self.queue[k].adj {
                        Some(adj) if light => adj.cost,
                        _ => self.est(k, r0, Some(&low)).cost,
                    };
                }
            }
        }
        if self.rc.needs_plan() {
            self.plan(a, slice_type, idr, &costs);
        }
        let anchor = self.queue.remove(a).unwrap();
        self.anchor_low = anchor.low.clone();
        self.anchor = Some(anchor.display);
        self.encode(anchor, slice_type, idr, tree, costs[a], true)?;
        let between: Vec<(InFrame, u64)> =
            costs.iter().take(a).map(|&c| (self.queue.pop_front().unwrap(), c)).collect();
        let mut between = between;
        if self.p.b_pyramid && a >= 2 {
            // The middle one comes first and serves the others as a reference.
            let (inp, cost) = between.remove(a / 2);
            self.encode(inp, SLICE_B, false, mid_tree, cost, true)?;
        }
        self.encode_independent(between)
    }

    /// Tell rate control what is coded next: anchor `a` of the queue, the B pictures
    /// before it, and what the look-ahead holds beyond.
    fn plan(&mut self, a: usize, slice_type: u8, idr: bool, costs: &[u64]) {
        let mut plan = VecDeque::new();
        plan.push_back(Planned { slice_type, cost: costs[a] });
        plan.extend(costs.iter().take(a).map(|&cost| Planned { slice_type: SLICE_B, cost }));
        let last_key = if idr { self.queue[a].display } else { self.last_idr_display };
        let mut to_key = self.p.keyint as i64 - 1 - (self.queue[a].display - last_key);
        let mut from = a;
        let run = if a > 0 { a } else { self.last_run };
        for k in a + 1..self.queue.len() {
            let f = &self.queue[k];
            if to_key == 0 || self.key_due(k) || self.scenecut(k) {
                if to_key == 0 || f.force_key || self.scenecut(k) {
                    to_key = self.p.keyint as i64;
                }
                plan.push_back(Planned { slice_type: SLICE_I, cost: f.low.as_ref().map_or(0, |l| l.intra_sum) });
                from = k;
            } else {
                let cost = f.adj.as_ref().map_or(0, |e| e.cost);
                let slice_type = if k == from + run + 1 {
                    from = k;
                    SLICE_P
                } else {
                    SLICE_B
                };
                plan.push_back(Planned { slice_type, cost });
            }
            to_key -= 1;
        }
        self.rc.set_plan(plan, to_key.max(0) as usize);
    }

    /// Encode one picture.
    fn encode(
        &mut self,
        inp: InFrame,
        slice_type: u8,
        idr: bool,
        tree: Option<Vec<f32>>,
        cost: u64,
        is_ref: bool,
    ) -> Result<()> {
        let mut job = self.prepare(inp, slice_type, idr, tree, cost, is_ref)?;
        let mut tries = 0;
        let slice = loop {
            self.set_qp(&mut job);
            self.analyse(std::slice::from_mut(&mut job));
            match self.write(&mut job, tries < 60) {
                Ok(slice) => break slice,
                Err(step) => {
                    tries += 1;
                    job.base_qp = (job.base_qp + step).min(self.p.qmax as f64);
                }
            }
        };
        self.complete(job, slice)
    }

    /// Encode pictures that do not depend on each other (the B pictures between two
    /// anchors), all at once when rate control lets them.
    fn encode_independent(&mut self, frames: Vec<(InFrame, u64)>) -> Result<()> {
        if self.rc.needs_bits() || frames.len() < 2 {
            for (inp, cost) in frames {
                self.encode(inp, SLICE_B, false, None, cost, false)?;
            }
            return Ok(());
        }
        let mut jobs = Vec::with_capacity(frames.len());
        for (inp, cost) in frames {
            let mut job = self.prepare(inp, SLICE_B, false, None, cost, false)?;
            self.set_qp(&mut job);
            jobs.push(job);
        }
        self.analyse(&mut jobs);
        for mut job in jobs {
            let Ok(slice) = self.write(&mut job, false) else { unreachable!("no second attempt was offered") };
            self.complete(job, slice)?;
        }
        Ok(())
    }

    /// QP offset of B pictures; those that others refer to get a part of it.
    fn b_offset(&self) -> f64 {
        6.0 * crate::fmath::log2(self.p.pb_factor as f64)
    }

    /// Everything about a picture that is decided before its macroblocks.
    fn prepare(
        &mut self,
        inp: InFrame,
        slice_type: u8,
        idr: bool,
        tree: Option<Vec<f32>>,
        cost: u64,
        is_ref: bool,
    ) -> Result<Job> {
        let coded = self.coded;
        self.coded += 1;
        if is_ref {
            // The rate estimates of this picture and of the B pictures coded after it
            // start from the contexts of the pictures at least two before it; so those
            // must be through the entropy stage.
            while self.pending.len() > 1 {
                self.finish_one()?;
            }
            let mut i = 0;
            while i < self.ctx_staged.len() {
                if self.ctx_staged[i].0 + 2 <= coded {
                    let (_, t, states) = self.ctx_staged.remove(i);
                    self.ctx_est[t as usize] = Some(states);
                } else {
                    i += 1;
                }
            }
        }
        if idr {
            for r in self.dpb.drain(..) {
                if let Ok(r) = Arc::try_unwrap(r) {
                    self.pool.push(r);
                }
            }
            self.frame_num = 0;
            self.last_idr_display = inp.display;
        }
        let mut rec = self.take_recon();
        let poc = 2 * (inp.display - self.last_idr_display) as i32;
        rec.poc = poc;
        rec.frame_num = self.frame_num;
        rec.display = inp.display;
        rec.is_idr = idr;
        rec.is_b = slice_type == SLICE_B;

        // ---- reference lists
        let mut l0: Vec<Arc<Recon>> = Vec::new();
        let mut l1: Vec<Arc<Recon>> = Vec::new();
        match slice_type {
            SLICE_P => {
                l0 = self.dpb.iter().cloned().collect();
                l0.sort_by_key(|r| std::cmp::Reverse(r.poc));
                l0.truncate(self.p.refs);
            }
            SLICE_B => {
                l0 = self.dpb.iter().filter(|r| r.poc < poc).cloned().collect();
                l0.sort_by_key(|r| std::cmp::Reverse(r.poc));
                l1 = self.dpb.iter().filter(|r| r.poc > poc).cloned().collect();
                l1.sort_by_key(|r| r.poc);
                l0.truncate(self.p.refs);
                l1.truncate(1);
                if l0.is_empty() || l1.is_empty() {
                    return Err(Error::invalid("libfffh264: internal error: B picture without references"));
                }
            }
            _ => {}
        }
        let ref_ids: [Vec<i32>; 2] =
            [l0.iter().map(|r| r.display as i32).collect(), l1.iter().map(|r| r.display as i32).collect()];

        // ---- quantiser
        let cqp = matches!(self.p.rc, RateControl::Cqp(_));
        let mut base_qp = self.rc.frame_qp(slice_type, cost, inp.display);
        if slice_type == SLICE_B && !cqp {
            // Follow the quality of the references: between the QP their macroblocks ended
            // up with and the one rate control asked for.
            let avg = (l0[0].avg_qp as f64 + l1[0].avg_qp as f64) / 2.0;
            let rcq = (l0[0].rc_qp as f64 + l1[0].rc_qp as f64) / 2.0;
            let avg = avg * B_FOLLOWS + rcq * (1.0 - B_FOLLOWS);
            let off = self.b_offset();
            base_qp = (avg + off).clamp(self.p.qmin as f64, self.p.qmax as f64);
        }
        let base_qp = self.rc.limit(slice_type, cost, base_qp);
        // Look-ahead motion towards the first reference(s), if it was estimated.
        let mut hint_scale = [1i32; 2];
        let hint: Option<Arc<Est>> = match slice_type {
            SLICE_I => None,
            _ => {
                let key = (ref_ids[0][0] as i64, ref_ids[1].first().map_or(-1, |&d| d as i64));
                if key.1 < 0 && key.0 == inp.display - 1 && inp.adj.is_some() {
                    inp.adj.clone()
                } else if let Some((_, e)) = inp.ests.iter().find(|(k, _)| *k == key) {
                    Some(e.clone())
                } else if slice_type == SLICE_B && inp.adj.is_some() {
                    // No estimate towards these references: scale the motion towards
                    // the previous picture by the display distances.
                    hint_scale = [(inp.display - key.0) as i32, (inp.display - key.1) as i32];
                    inp.adj.clone()
                } else {
                    None
                }
            }
        };
        let nmb = self.p.mb_w * self.p.mb_h;
        // ---- reference order and marking, in the terms of the slice header
        let max_num = 1i32 << self.p.log2_max_frame_num();
        // `PicNum` relative to this picture's.
        let rel = |r: &Recon| -((self.frame_num as i32 - r.frame_num as i32).rem_euclid(max_num));
        let mut reorder = [0i32; 16];
        let mut num_reorder = 0;
        if slice_type == SLICE_P && l0.iter().zip(self.dpb.iter().rev()).any(|(a, b)| !Arc::ptr_eq(a, b)) {
            let mut pred = 0;
            for r in &l0 {
                reorder[num_reorder] = rel(r) - pred;
                num_reorder += 1;
                pred = rel(r);
            }
        }
        let mut drop = [0u32; 4];
        let mut num_drop = 0;
        if is_ref && slice_type != SLICE_B && !idr {
            // B pictures only serve as references until the next anchor.
            for r in self.dpb.iter().filter(|r| r.is_b) {
                drop[num_drop] = -rel(r) as u32;
                num_drop += 1;
            }
        }
        let hdr = SliceHeader {
            reorder,
            num_reorder: num_reorder as u32,
            drop,
            num_drop: num_drop as u32,
            slice_type,
            idr,
            is_ref,
            frame_num: self.frame_num,
            idr_pic_id: self.idr_pic_id,
            poc_lsb: poc as u32,
            num_ref: [l0.len().max(1) as u32, l1.len().max(1) as u32],
            qp: 26,
            cabac_init_idc: 0,
        };
        Ok(Job {
            st: self.free_sts.pop().unwrap_or_else(|| Arc::new(MbState::new(self.p.mb_w, self.p.mb_h))),
            qp_mb: self.free_qp.pop().unwrap_or_else(|| vec![26; nmb]),
            ctx: self.ctx_est[slice_type as usize].clone(),
            inp,
            slice_type,
            idr,
            is_ref,
            coded,
            cost,
            tree,
            rec,
            l0,
            l1,
            ref_ids,
            base_qp,
            hint,
            hint_scale,
            hdr,
            stats: [0; 3],
            avg_qp: 26.0,
        })
    }

    /// The quantiser of every macroblock, from the picture's and the adaptive offsets.
    fn set_qp(&self, job: &mut Job) {
        let cqp = matches!(self.p.rc, RateControl::Cqp(_));
        let aq = if cqp || self.p.aq_strength <= 0.0 { None } else { job.inp.low.as_ref().map(|l| &l.aq[..]) };
        let mut sum = 0i64;
        for (i, out) in job.qp_mb.iter_mut().enumerate() {
            let mut q = job.base_qp as f32;
            if let Some(a) = aq {
                q += a[i] * self.p.aq_strength;
            }
            if let Some(t) = &job.tree {
                q += t[i];
            }
            let q = (q.round() as i32).clamp(self.p.qmin, self.p.qmax);
            *out = q as u8;
            sum += q as i64;
        }
        job.hdr.qp = ((sum as f64 / job.qp_mb.len() as f64).round() as i32).clamp(self.p.qmin, self.p.qmax);
    }

    /// Mode decision, prediction, transform and reconstruction of all macroblocks of
    /// the pictures, which must not refer to each other.
    fn analyse(&mut self, jobs: &mut [Job]) {
        let t0 = std::time::Instant::now();
        let ctxs: Vec<crate::cabac::States> = jobs
            .iter()
            .map(|j| match &j.ctx {
                // Rate estimates start from where an earlier picture of this type ended.
                Some(c) => **c,
                None => {
                    let mut c = [0u8; crate::cabac::NUM_CTX];
                    let variant = if j.slice_type == SLICE_I { 0 } else { 1 };
                    crate::cabac::init_states(&mut c, variant, j.hdr.qp);
                    c
                }
            })
            .collect();
        let stats: Vec<[AtomicU64; 3]> = jobs.iter().map(|_| Default::default()).collect();
        {
            let fes: Vec<FrameEnc> = jobs
                .iter()
                .zip(&ctxs)
                .map(|(j, ctx)| {
                    let scaled = j.hint_scale != [1; 2];
                    FrameEnc {
                        p: &self.p,
                        st: &j.st,
                        slice_type: j.slice_type,
                        src: &j.inp.pic,
                        rec: &j.rec,
                        refs: [j.l0.iter().map(|r| &**r).collect(), j.l1.iter().map(|r| &**r).collect()],
                        qp_mb: &j.qp_mb,
                        dsp: self.dsp,
                        qt: quant_tables(),
                        hint: [
                            j.hint.as_ref().map(|e| &e.mv[0][..]),
                            j.hint.as_ref().filter(|_| j.slice_type == SLICE_B).map(|e| &e.mv[scaled as usize ^ 1][..]),
                        ],
                        hint_scale: j.hint_scale,
                        ctx,
                        weights: if self.p.weightb && j.slice_type == SLICE_B {
                            let w = |a: &Arc<Recon>, b: &Arc<Recon>| implicit_weight(j.rec.poc, a.poc, b.poc);
                            j.l0.iter().map(|a| j.l1.iter().map(|b| w(a, b)).collect()).collect()
                        } else {
                            Vec::new()
                        },
                        env: crate::syntax::SliceEnv {
                            slice_type: j.slice_type,
                            num_ref: j.hdr.num_ref,
                            t8x8: self.p.t8x8,
                        },
                    }
                })
                .collect();
            let h = self.p.mb_h;
            par::wavefront(
                self.threads.as_deref(),
                self.p.mb_w,
                h,
                fes.len(),
                || fes.iter().map(MbEnc::new).collect::<Vec<_>>(),
                |mbs, x, y| mbs[y / h].encode_mb(x, y % h),
                |mbs| {
                    for (mb, s) in mbs.iter().zip(&stats) {
                        s[0].fetch_add(mb.n_intra as u64, Ordering::Relaxed);
                        s[1].fetch_add(mb.n_skip as u64, Ordering::Relaxed);
                        s[2].fetch_add(mb.cost_sum, Ordering::Relaxed);
                    }
                },
            );
        }
        for (j, s) in jobs.iter_mut().zip(&stats) {
            j.stats = [s[0].load(Ordering::Relaxed), s[1].load(Ordering::Relaxed), s[2].load(Ordering::Relaxed)];
        }
        if let Some(t) = &mut self.times {
            t[2] += t0.elapsed();
        }
    }

    /// Entropy coding (here, or handed to the entropy stage: then there is no slice
    /// yet) and the in-loop filter. `Err` is the QP step for another attempt at a
    /// picture that does not fit the VBV buffer, which is only returned if `retry`.
    fn write(&mut self, job: &mut Job, retry: bool) -> std::result::Result<Option<Coded>, f64> {
        let t0 = std::time::Instant::now();
        let nmb = self.p.mb_w * self.p.mb_h;
        job.avg_qp = slice::resolve_qp(&job.st, job.hdr.qp) as f64 / nmb as f64;
        // In the terms of anchor pictures: the pictures between follow these.
        let off = if job.slice_type == SLICE_B { self.b_offset() } else { 0.0 };
        job.rec.avg_qp = (job.avg_qp - off) as f32;
        job.rec.rc_qp = (job.base_qp - off) as f32;
        let (st, rec, hdr, is_ref) = (&job.st, &job.rec, job.hdr, job.is_ref);
        let hpel = self.p.subme > 0;
        // A picture nothing refers to is only filtered when somebody looks at it.
        let filter = self.p.deblock && (is_ref || self.dump.is_some() || self.verifier.is_some());
        let ref_ids = &job.ref_ids;
        let post = |threads: Option<&par::Pool>| {
            if filter {
                let db = Deblock {
                    st,
                    rec,
                    dsp: self.dsp,
                    alpha_off: self.p.deblock_alpha * 2,
                    beta_off: self.p.deblock_beta * 2,
                    chroma_qp_offset: self.p.chroma_qp_offset,
                    ref_ids: ref_ids.clone(),
                };
                par::wavefront(threads, self.p.mb_w, self.p.mb_h, 1, || (), |_, x, y| db.filter_mb(x, y), |_| ());
            }
            if is_ref {
                rec.extend_borders();
                // Without sub-sample refinement every vector is a whole-sample one
                // (candidates are rounded before use), so the planes are never read.
                if hpel {
                    let (a, b) = rec.hpel_range();
                    let rows = (b - a) as usize;
                    par::for_each(threads, rows.div_ceil(16), |c| {
                        let y0 = a + (c * 16) as isize;
                        rec.hpel_rows(y0, (y0 + 16).min(b));
                    });
                }
            }
        };
        let write = |p: &Params, st: &MbState| -> Coded {
            let mut cabac = CabacEncoder::new();
            let rbsp = slice::write_slice(p, st, &hdr, &mut cabac);
            (rbsp, Box::new(cabac.states))
        };
        let slice = if self.rc.vbv || self.threads.is_none() {
            let slice = write(&self.p, st);
            // Everything that will be in the packet: escapes, start code, parameter sets.
            let extra = if hdr.idr { self.headers.len() } else { 0 } + 16;
            let bits = (slice.0.len() + crate::bits::escapes(&slice.0) + extra) as u64 * 8;
            if retry && self.rc.overflows(bits) && job.base_qp < self.p.qmax as f64 {
                return Err(self.rc.retry_step(bits));
            }
            post(self.threads.as_deref());
            Some(slice)
        } else if let Some(stage) = &self.stage {
            let (p, st2) = (self.p.clone(), st.clone());
            stage.submit(move || {
                let mut cabac = CabacEncoder::new();
                let rbsp = slice::write_slice(&p, &st2, &hdr, &mut cabac);
                (rbsp, Box::new(cabac.states))
            });
            post(self.threads.as_deref());
            None
        } else {
            let pool = self.threads.as_deref().unwrap();
            let (slice, _) = pool.join(|| write(&self.p, st), || post(Some(pool)));
            Some(slice)
        };
        if let Some(t) = &mut self.times {
            t[3] += t0.elapsed();
        }
        Ok(slice)
    }

    /// Store the reconstruction and queue the packet of a coded picture.
    fn complete(&mut self, job: Job, slice: Option<Coded>) -> Result<()> {
        let Job {
            inp,
            slice_type,
            idr,
            is_ref,
            coded,
            cost,
            mut rec,
            l0,
            l1,
            ref_ids,
            st,
            qp_mb,
            hdr,
            stats,
            avg_qp,
            base_qp,
            ..
        } = job;
        drop((l0, l1));
        self.free_qp.push(qp_mb);
        let mut hist = [0u32; 8];
        if self.print_stats {
            for i in 0..self.p.mb_w * self.p.mb_h {
                let md = st.mb.at(i);
                hist[if md.class == INTER {
                    3 + md.part.min(3) as usize
                } else {
                    [0, 1, 2, 0, 7, 7][md.class as usize]
                }] += 1;
            }
        }

        // ---- reference storage
        if self.dump.is_some() || self.verifier.is_some() {
            let (w, h) = (self.p.width, self.p.height);
            let mut yuv = Vec::with_capacity(w * h * 3 / 2);
            rec.luma[0].store(&mut yuv, w, h);
            rec.u.store(&mut yuv, w / 2, h / 2);
            rec.v.store(&mut yuv, w / 2, h / 2);
            if let Some(f) = &mut self.dump {
                f.seek(SeekFrom::Start(inp.display as u64 * yuv.len() as u64))?;
                f.write_all(&yuv)?;
            }
            if let Some(v) = &mut self.verifier {
                v.recon.insert(inp.display, yuv);
            }
        }
        if is_ref {
            {
                rec.col.dist = ref_ids.map(|l| l.iter().map(|&d| inp.display as i32 - d).collect());
                let g = st.g;
                for y in 0..g.mb_h * 4 {
                    for x in 0..g.mb_w * 4 {
                        let l = (st.refi[0].get(g.b8(x / 2, y / 2)) < 0) as usize;
                        rec.col.mv[y * g.mb_w * 4 + x] = st.mv[l].get(g.b4(x, y));
                    }
                }
                for y in 0..g.mb_h * 2 {
                    for x in 0..g.mb_w * 2 {
                        let i = g.b8(x, y);
                        let r = st.refi[0].get(i);
                        rec.col.list1[y * g.mb_w * 2 + x] = r < 0;
                        rec.col.ref_idx[y * g.mb_w * 2 + x] = if r < 0 { st.refi[1].get(i) } else { r };
                    }
                }
            }
            if slice_type != SLICE_B && !idr {
                // As the slice header says.
                let mut i = 0;
                while i < self.dpb.len() {
                    if self.dpb[i].is_b {
                        if let Ok(r) = Arc::try_unwrap(self.dpb.remove(i)) {
                            self.pool.push(r);
                        }
                    } else {
                        i += 1;
                    }
                }
            }
            self.dpb.push(Arc::new(rec));
            while self.dpb.len() > headers::dpb_frames(&self.p) as usize {
                let old = self.dpb.remove(0);
                if let Ok(r) = Arc::try_unwrap(old) {
                    self.pool.push(r);
                }
            }
            self.frame_num = (self.frame_num + 1) & ((1 << self.p.log2_max_frame_num()) - 1);
        } else {
            self.pool.push(rec);
        }
        if idr {
            self.idr_pic_id = (self.idr_pic_id + 1) & 0xffff;
        }

        // ---- timestamps
        let delay = headers::reorder_frames(&self.p) as u64;
        let first = *self.first_pts.get_or_insert(inp.pts);
        let dts = if self.packets_out < delay {
            // Nothing is popped before the first `delay` packets are out, so the queue still
            // starts with the first picture: shift by the real distance of the pictures (the
            // input may have a variable frame rate).
            let at = |i: u64| self.pts_fifo.get(i as usize).copied();
            match (at(self.packets_out), at(delay)) {
                (Some(p), Some(q)) => p - (q - first),
                _ => first - (delay - self.packets_out) as i64 * self.frame_duration,
            }
        } else {
            self.pts_fifo.pop_front().unwrap_or(inp.pts)
        };
        self.packets_out += 1;
        self.pending.push_back(Pending {
            coded,
            slice,
            st,
            slice_type,
            idr,
            is_ref,
            display: inp.display,
            qp: hdr.qp,
            avg_qp,
            base_qp,
            cost,
            stats,
            hist,
            pts: inp.pts,
            dts: dts.min(inp.pts),
            duration: inp.duration,
        });
        if self.stage.is_none() {
            self.finish_one()?;
        }
        self.pics.push(inp.pic);
        self.retired.extend(inp.low);
        Ok(())
    }

    /// Turn the oldest pending picture into a packet; waits for its slice.
    fn finish_one(&mut self) -> Result<()> {
        let Some(mut f) = self.pending.pop_front() else { return Ok(()) };
        let (rbsp, states) = match f.slice.take() {
            Some(s) => s,
            None => self.stage.as_mut().expect("a slice is only missing with an entropy stage").collect(),
        };
        // Nobody reads the macroblock state of the picture any more.
        self.free_sts.push(f.st);
        if self.p.cabac {
            self.ctx_staged.push((f.coded, f.slice_type, states));
        }
        if self.print_stats {
            eprintln!(
                "frame {:4} {} qp {:2} ({:5.2}) bytes {:7} la {:8} intra {:5} skip {:5} cost {:9} [i4 {} i8 {} i16 {} 16x16 {} 16x8 {} 8x16 {} 8x8 {} skip/direct {}]",
                f.display,
                if f.idr { "IDR" } else { ["P", "B", "I"][f.slice_type as usize] },
                f.qp,
                f.avg_qp,
                rbsp.len(),
                f.cost,
                f.stats[0],
                f.stats[1],
                f.stats[2],
                f.hist[0],
                f.hist[1],
                f.hist[2],
                f.hist[3],
                f.hist[4],
                f.hist[5],
                f.hist[6],
                f.hist[7]
            );
        }
        let annexb = self.p.annexb;
        let mut data = Vec::with_capacity(rbsp.len() + rbsp.len() / 100 + 64);
        if self.p.aud {
            let pic_type = match f.slice_type {
                SLICE_I => 0u8,
                SLICE_P => 1,
                _ => 2,
            };
            write_nal(&mut data, annexb, true, 0, 9, &[(pic_type << 5) | 0x10]);
        }
        if f.idr && annexb {
            data.extend_from_slice(&self.headers);
        }
        let ref_idc = match f.slice_type {
            SLICE_I => 3,
            SLICE_P => 2,
            _ => f.is_ref as u8,
        };
        let first_nal = data.is_empty();
        write_nal(&mut data, annexb, first_nal, ref_idc, if f.idr { 5 } else { 1 }, &rbsp);
        let mut pkt = Packet::new(0, data);
        pkt.pts = Some(f.pts);
        pkt.dts = Some(f.dts);
        pkt.duration = f.duration;
        pkt.time_base = self.p.time_base;
        pkt.key = f.idr;
        let bits = pkt.data.len() as u64 * 8;
        self.rc.update(f.slice_type, bits, f.base_qp, f.cost, f.display);
        if let Some(out) = &mut self.stats_out {
            out.write_all(FirstPass::line(f.slice_type, bits, f.base_qp, f.display).as_bytes())?;
        }
        if self.verifier.is_some() {
            self.verify(&pkt, false)?;
        }
        self.out.push_back(pkt);
        Ok(())
    }

    fn verify(&mut self, pkt: &Packet, flush: bool) -> Result<()> {
        let Some(v) = &mut self.verifier else { return Ok(()) };
        if flush {
            v.dec.flush()?;
        } else {
            let mut p = pkt.clone();
            if !self.p.annexb {
                // The decoder was opened with Annex B parameter sets.
                p.data = fffmpeg_core::h26x::length_prefixed_to_annexb(&p.data, 4)?;
                if p.key {
                    let mut d = self.headers.clone();
                    d.extend_from_slice(&p.data);
                    p.data = d;
                }
            }
            v.dec.send_packet(&p)?;
        }
        loop {
            match v.dec.receive_frame() {
                Ok(Frame::Video(f)) => {
                    let n = v.next;
                    v.next += 1;
                    let Some(want) = v.recon.remove(&n) else {
                        return Err(Error::invalid(format!(
                            "libfffh264 verify: decoder produced unexpected frame {n}"
                        )));
                    };
                    let got = f.to_packed_bytes();
                    if got != want {
                        let (w, h) = (self.p.width, self.p.height);
                        let pos = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(0);
                        let (plane, x, y) = if pos < w * h {
                            (0, pos % w, pos / w)
                        } else {
                            let q = (pos - w * h) % (w * h / 4);
                            (1 + (pos - w * h) / (w * h / 4), q % (w / 2), q / (w / 2))
                        };
                        return Err(Error::invalid(format!(
                            "libfffh264 verify: frame {n} differs from the encoder's reconstruction: plane {plane} at ({x}, {y}), macroblock ({}, {}): decoded {} vs encoder {}",
                            if plane == 0 { x / 16 } else { x / 8 },
                            if plane == 0 { y / 16 } else { y / 8 },
                            got[pos],
                            want[pos]
                        )));
                    }
                }
                Ok(_) => {}
                Err(Error::Again) | Err(Error::Eof) => break,
                Err(e) => {
                    return Err(Error::invalid(format!("libfffh264 verify: the decoder rejected the stream: {e}")))
                }
            }
        }
        if flush && !v.recon.is_empty() {
            return Err(Error::invalid(format!("libfffh264 verify: {} frames were never decoded", v.recon.len())));
        }
        Ok(())
    }
}

impl Encoder for H264Encoder {
    fn params(&self) -> &CodecParameters {
        &self.params
    }

    fn send_frame(&mut self, frame: &Frame) -> Result<()> {
        let Frame::Video(v) = frame else {
            return Err(Error::arg("libfffh264: expected a video frame"));
        };
        let t_all = std::time::Instant::now();
        let pic = self.load(v)?;
        if let Some(t) = &mut self.times {
            t[0] += t_all.elapsed();
        }
        let valid_tb = v.time_base.num > 0 && v.time_base.den > 0;
        let pts = match v.pts {
            Some(p) if valid_tb => rescale(p, v.time_base, self.p.time_base),
            Some(p) => p,
            None => self.next_pts,
        };
        let duration = if v.duration > 0 && valid_tb {
            rescale(v.duration, v.time_base, self.p.time_base).max(1)
        } else {
            self.frame_duration
        };
        self.next_pts = pts.saturating_add(duration);
        self.pts_fifo.push_back(pts);
        let r = self.enqueue(pic, pts, duration);
        if let Some(t) = &mut self.times {
            t[4] += t_all.elapsed();
        }
        r
    }

    fn receive_packet(&mut self) -> Result<Packet> {
        match self.out.pop_front() {
            Some(p) => Ok(p),
            None if self.eof => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }

    fn flush(&mut self) -> Result<()> {
        if !self.eof {
            let t0 = std::time::Instant::now();
            while !self.arriving.is_empty() {
                self.arrived()?;
            }
            self.process(true)?;
            while !self.pending.is_empty() {
                self.finish_one()?;
            }
            self.eof = true;
            if let Some(t) = &mut self.times {
                t[4] += t0.elapsed();
                let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
                eprintln!(
                    "libfffh264 times (ms): load {:.0}, low resolution {:.0}, analysis {:.0}, entropy + filter {:.0}, decisions and rest {:.0}, all {:.0}",
                    ms(t[0]),
                    ms(t[1]),
                    ms(t[2]),
                    ms(t[3]),
                    ms(t[4].saturating_sub(t[0] + t[1] + t[2] + t[3])),
                    ms(t[4])
                );
            }
            if self.verifier.is_some() {
                let dummy = Packet::new(0, Vec::new());
                self.verify(&dummy, true)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A moving, textured test picture: gradients, a drifting pattern, a moving box and
    /// a little noise, so that all prediction modes and residual paths get used.
    pub(crate) fn picture(w: usize, h: usize, n: usize) -> VideoFrame {
        let mut buf = vec![0u8; w * h * 3 / 2];
        let mut seed = 0x1234_5678u32.wrapping_add(n as u32 * 7919);
        let mut rnd = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as i32
        };
        for y in 0..h {
            for x in 0..w {
                let (sx, sy) = (x + 2 * n, y + n / 2);
                let mut v = ((sx * 3 + sy * 2) % 256) as i32 / 2 + 40;
                v += if (sx / 16 + sy / 16) % 2 == 0 { 30 } else { 0 };
                let (bx, by) = ((20 + 5 * n) % w.max(1), (10 + 3 * n) % h.max(1));
                if x >= bx && x < bx + 24 && y >= by && y < by + 20 {
                    v = 220 - ((x - bx) * 4) as i32;
                }
                v += rnd() % 5 - 2;
                buf[y * w + x] = v.clamp(0, 255) as u8;
            }
        }
        for y in 0..h / 2 {
            for x in 0..w / 2 {
                buf[w * h + y * (w / 2) + x] = (128 + ((x + n) % 64) as i32 - 32) as u8;
                buf[w * h + w * h / 4 + y * (w / 2) + x] = (128 + ((y + 2 * n) % 48) as i32 - 24) as u8;
            }
        }
        let mut f = VideoFrame::from_packed_bytes(PixelFormat::Yuv420p, w, h, &buf).unwrap();
        f.pts = Some(n as i64);
        f.time_base = Rational::new(1, 25);
        f
    }

    fn config(w: usize, h: usize, opts: &[(&str, &str)]) -> EncoderConfig {
        let mut params = CodecParameters::video(CodecId::H264, w, h, PixelFormat::Yuv420p);
        params.frame_rate = Rational::new(25, 1);
        let mut cfg = EncoderConfig::new(params, Rational::new(1, 25));
        for (k, v) in opts {
            if *k == "b" {
                cfg.params.bit_rate = v.parse().unwrap();
            } else {
                cfg.options.set(*k, *v);
            }
        }
        cfg
    }

    /// Encode `n` pictures; returns the stream and the packets' (pts, dts, key).
    fn encode(w: usize, h: usize, n: usize, opts: &[(&str, &str)]) -> (Vec<u8>, Vec<(i64, i64, bool)>) {
        let mut enc = H264Encoder::new(&config(w, h, opts)).unwrap();
        let (mut out, mut meta) = (Vec::new(), Vec::new());
        let mut drain = |enc: &mut H264Encoder| loop {
            match enc.receive_packet() {
                Ok(p) => {
                    out.extend_from_slice(&p.data);
                    meta.push((p.pts.unwrap(), p.dts.unwrap(), p.key));
                }
                Err(Error::Again) | Err(Error::Eof) => break,
                Err(e) => panic!("{opts:?}: {e}"),
            }
        };
        for i in 0..n {
            enc.send_frame(&Frame::Video(picture(w, h, i))).unwrap_or_else(|e| panic!("{opts:?}: {e}"));
            drain(&mut enc);
        }
        enc.flush().unwrap_or_else(|e| panic!("{opts:?}: {e}"));
        drain(&mut enc);
        (out, meta)
    }

    /// With `verify`, the encoder decodes its own packets with the native decoder and
    /// fails unless every picture equals its reconstruction.
    #[test]
    fn the_decoder_reproduces_the_reconstruction() {
        let cases: &[&[(&str, &str)]] = &[
            &[("preset", "ultrafast"), ("qp", "30")],
            &[("preset", "ultrafast"), ("qp", "22"), ("coder", "cavlc"), ("no-deblock", "1")],
            &[("preset", "ultrafast"), ("bf", "2"), ("refs", "2"), ("crf", "24")],
            &[("preset", "superfast"), ("crf", "26")],
            &[("preset", "medium"), ("crf", "26"), ("trellis", "1")],
            &[("preset", "veryfast"), ("crf", "24")],
            &[("preset", "veryfast"), ("crf", "30"), ("coder", "cavlc")],
            &[("preset", "faster"), ("crf", "28"), ("g", "7")],
            &[("preset", "medium"), ("crf", "22")],
            &[("preset", "medium"), ("b", "200000")],
            &[("preset", "medium"), ("b", "150000"), ("maxrate", "150000"), ("bufsize", "80000")],
            &[("preset", "slow"), ("qp", "12")],
            &[("preset", "slow"), ("qp", "45")],
            &[("preset", "veryslow"), ("crf", "27"), ("threads", "3")],
            &[("preset", "medium"), ("profile", "baseline"), ("crf", "25")],
            &[("preset", "medium"), ("profile", "main"), ("crf", "25")],
            &[("preset", "medium"), ("tune", "zerolatency"), ("crf", "25")],
            &[("preset", "fast"), ("bf", "1"), ("refs", "4"), ("crf", "25")],
            &[("preset", "fast"), ("b-adapt", "0"), ("bf", "2"), ("crf", "25"), ("scenecut", "0")],
        ];
        for opts in cases {
            let mut o = opts.to_vec();
            o.push(("verify", "1"));
            for (w, h) in [(96, 80), (50, 34)] {
                let (data, meta) = encode(w, h, 14, &o);
                assert!(!data.is_empty());
                assert_eq!(meta.len(), 14, "{opts:?}: one packet per picture");
                assert!(meta[0].2, "{opts:?}: the first packet is a key packet");
                let mut pts: Vec<i64> = meta.iter().map(|m| m.0).collect();
                pts.sort_unstable();
                assert_eq!(pts, (0..14).collect::<Vec<i64>>(), "{opts:?}: every picture appears once");
                for pair in meta.windows(2) {
                    assert!(pair[1].1 > pair[0].1, "{opts:?}: decode timestamps must increase");
                }
                assert!(meta.iter().all(|m| m.1 <= m.0), "{opts:?}: dts <= pts");
            }
        }
    }

    /// Packet sizes in bits of `n` pictures that change their character every 40: calm,
    /// noisy, fast.
    fn sizes(n: usize, opts: &[(&str, &str)]) -> Vec<f64> {
        let (w, h) = (160, 96);
        let mut enc = H264Encoder::new(&config(w, h, opts)).unwrap();
        let mut out = Vec::new();
        for i in 0..=n {
            if i < n {
                let mut f = picture(w, h, if i / 40 % 3 == 2 { i * 7 } else { i });
                if i / 40 % 3 == 1 {
                    let mut seed = i as u32 + 1;
                    for v in f.planes[0].data.iter_mut() {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        *v = v.wrapping_add((seed >> 27) as u8);
                    }
                }
                enc.send_frame(&Frame::Video(f)).unwrap();
            } else {
                enc.flush().unwrap();
            }
            while let Ok(p) = enc.receive_packet() {
                out.push(p.data.len() as f64 * 8.0);
            }
        }
        assert_eq!(out.len(), n);
        out
    }

    /// A decoder that receives `maxrate` and holds `bufsize` bits, nine tenths full at
    /// the start, always has the whole next picture when its time comes.
    #[test]
    fn the_buffer_never_underflows() {
        for opts in [
            &[("b", "300000"), ("maxrate", "300000"), ("bufsize", "600000"), ("g", "50")][..],
            &[("b", "300000"), ("maxrate", "300000"), ("bufsize", "300000"), ("g", "50"), ("tune", "zerolatency")],
            &[("b", "300000"), ("maxrate", "300000"), ("bufsize", "40000"), ("tune", "zerolatency")],
            &[("b", "150000"), ("maxrate", "250000"), ("bufsize", "200000"), ("preset", "medium")],
            &[("crf", "20"), ("maxrate", "250000"), ("bufsize", "125000")],
            &[("crf", "20"), ("maxrate", "250000"), ("bufsize", "125000"), ("preset", "ultrafast")],
        ] {
            let num = |k: &str| opts.iter().find(|o| o.0 == k).map(|o| o.1.parse::<f64>().unwrap());
            let (rate, size) = (num("maxrate").unwrap(), num("bufsize").unwrap());
            let mut fill = crate::ratecontrol::VBV_INIT * size;
            for (i, bits) in sizes(200, opts).into_iter().enumerate() {
                assert!(bits <= fill, "{opts:?}: picture {i} has {bits} bits, the buffer {fill}");
                fill = (fill - bits + rate / 25.0).min(size);
            }
        }
    }

    #[test]
    fn gray_is_full_range_with_neutral_chroma() {
        let mut cfg = config(64, 48, &[("crf", "20"), ("verify", "1")]);
        cfg.params.pix_fmt = Some(PixelFormat::Gray8);
        let mut enc = H264Encoder::new(&cfg).unwrap();
        assert!(enc.p.full_range);
        for _ in 0..3 {
            let ramp: Vec<u8> = (0..64 * 48).map(|i| (i % 64 * 4) as u8).collect();
            enc.send_frame(&Frame::Video(VideoFrame::from_packed_bytes(PixelFormat::Gray8, 64, 48, &ramp).unwrap()))
                .unwrap();
        }
        enc.flush().unwrap();
        let mut dec = fffmpeg_h264::H264Decoder::with_threads(&enc.params().clone(), 1).unwrap();
        dec.send_packet(&enc.receive_packet().unwrap()).unwrap();
        dec.flush().unwrap();
        let Frame::Video(v) = dec.receive_frame().unwrap() else { panic!("no picture") };
        assert!(v.planes[1].data.iter().chain(&v.planes[2].data).all(|&c| c == 128));
    }

    #[test]
    fn bitrates_are_met() {
        let stats = std::env::temp_dir().join(format!("fffh264-stats-{}", std::process::id()));
        let stats = stats.to_str().unwrap();
        for preset in ["ultrafast", "veryfast", "medium"] {
            let rate = |v: Vec<f64>| v.iter().sum::<f64>() / v.len() as f64 * 25.0;
            let base = [("preset", preset), ("b", "300000")];
            let one = rate(sizes(400, &base));
            // 16 seconds with changing scenes: what the last of them needed comes too late.
            assert!((one / 300e3 - 1.0).abs() < 0.08, "{preset}: one pass {one}");
            sizes(400, &[&base[..], &[("pass", "1"), ("stats", stats)]].concat());
            let two = rate(sizes(400, &[&base[..], &[("pass", "2"), ("stats", stats)]].concat()));
            assert!((two / 300e3 - 1.0).abs() < 0.02, "{preset}: two passes {two}");
        }
        std::fs::write(stats, "something else\n").unwrap();
        assert!(H264Encoder::new(&config(160, 96, &[("b", "300000"), ("pass", "2"), ("stats", stats)])).is_err());
        std::fs::remove_file(stats).unwrap();
    }

    /// Every preset with every profile, rate mode, B picture setting and thread count,
    /// over odd picture sizes and very short sequences.
    #[test]
    fn option_matrix() {
        const RATES: [&[(&str, &str)]; 6] = [
            &[("crf", "24")],
            &[("qp", "31")],
            &[("b", "300000")],
            &[("b", "200000"), ("maxrate", "200000"), ("bufsize", "100000")],
            &[("crf", "20"), ("maxrate", "400000"), ("bufsize", "300000")],
            &[("qp", "0")],
        ];
        const SIZES: [(usize, usize); 8] =
            [(2, 2), (16, 16), (18, 14), (2, 64), (66, 2), (130, 98), (82, 50), (322, 242)];
        let mut n = 0;
        for preset in crate::config::PRESETS {
            for profile in ["baseline", "main", "high"] {
                for rate in RATES {
                    for bf in ["0", "3"] {
                        // Sizes, lengths and thread counts rotate with different periods.
                        let (w, h) = SIZES[n % 8];
                        let frames = [1, 2, 9][(n / 8 + n) % 3];
                        let threads = ["1", "3", "8"][(n / 3) % 3];
                        n += 1;
                        let mut o =
                            vec![("preset", preset), ("profile", profile), ("threads", threads), ("verify", "1")];
                        o.extend_from_slice(rate);
                        if bf == "0" || profile != "baseline" {
                            o.push(("bf", bf));
                        }
                        let meta = encode(w, h, frames, &o).1;
                        assert_eq!(meta.len(), frames, "{w}x{h} {o:?}");
                        assert!(meta.windows(2).all(|p| p[1].1 > p[0].1), "{w}x{h} {o:?}: dts");
                        assert!(meta.iter().all(|m| m.1 <= m.0), "{w}x{h} {o:?}: dts <= pts");
                        if bf == "0" {
                            assert!(meta.iter().all(|m| m.1 == m.0), "{w}x{h} {o:?}: no reordering");
                        }
                    }
                }
            }
        }
        // Full HD: 1080 is not a multiple of 16.
        for threads in ["1", "0"] {
            let o = [("preset", "veryfast"), ("crf", "26"), ("threads", threads), ("verify", "1")];
            assert_eq!(encode(1920, 1088, 3, &o).1.len(), 3);
            assert_eq!(encode(1920, 1080, 3, &o).1.len(), 3);
        }
    }

    /// The stream is the same on every platform and instruction set: these fingerprints
    /// hold on x86-64 and arm64, Linux, macOS and Windows. A change that is meant to
    /// change the stream updates them.
    #[test]
    fn the_stream_does_not_depend_on_the_platform() {
        let cases: [(&[(&str, &str)], u64); 6] = [
            (&[("preset", "ultrafast"), ("crf", "23")], 0x3d7a_6c9b_13c2_7519),
            (&[("preset", "superfast"), ("crf", "30")], 0xd6aa_fc78_4a9a_7afd),
            (&[("preset", "veryfast"), ("crf", "26")], 0xc1f6_a2a9_97a8_98f0),
            (
                &[("preset", "medium"), ("b", "250000"), ("maxrate", "300000"), ("bufsize", "300000")],
                0x4c39_1a5a_b2c1_41f7,
            ),
            (&[("preset", "veryslow"), ("crf", "22"), ("trellis", "1")], 0xf45d_c5a1_6983_6cbc),
            (&[("preset", "fast"), ("profile", "baseline"), ("qp", "28")], 0x86e2_2f14_3af1_106e),
        ];
        let got: Vec<u64> = cases
            .iter()
            .map(|(opts, _)| {
                let mut o = opts.to_vec();
                o.push(("threads", "1"));
                let data = encode(178, 146, 20, &o).0;
                data.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ b as u64).wrapping_mul(0x100_0000_01b3))
            })
            .collect();
        let want: Vec<u64> = cases.iter().map(|c| c.1).collect();
        assert_eq!(got, want, "{got:#x?}");
    }

    #[test]
    fn the_stream_does_not_depend_on_the_thread_count() {
        for preset in ["ultrafast", "superfast", "veryfast", "medium", "slower"] {
            let one = encode(160, 128, 10, &[("preset", preset), ("crf", "25"), ("threads", "1")]).0;
            for threads in ["2", "4", "7"] {
                let many = encode(160, 128, 10, &[("preset", preset), ("crf", "25"), ("threads", threads)]).0;
                assert!(one == many, "preset {preset}: {threads} threads change the stream");
            }
        }
    }

    #[test]
    fn unsupported_input_is_rejected_with_a_reason() {
        let mut cfg = config(64, 48, &[]);
        cfg.params.pix_fmt = Some(PixelFormat::Yuv444p);
        let e = H264Encoder::new(&cfg).err().expect("4:4:4 must be rejected").to_string();
        assert!(e.contains("yuv420p"), "{e}");
        let e = H264Encoder::new(&config(63, 48, &[])).err().expect("odd width must be rejected").to_string();
        assert!(e.contains("even"), "{e}");
        let e = H264Encoder::new(&config(64, 48, &[("preset", "ludicrous")])).err().unwrap().to_string();
        assert!(e.contains("ultrafast"), "{e}");
        let e = H264Encoder::new(&config(64, 48, &[("profile", "high444")])).err().unwrap().to_string();
        assert!(e.contains("baseline"), "{e}");
        // A frame that does not match the opened size.
        let mut enc = H264Encoder::new(&config(64, 48, &[])).unwrap();
        assert!(enc.send_frame(&Frame::Video(picture(32, 32, 0))).is_err());
    }

    #[test]
    fn profile_constraints_are_applied() {
        let p = Params::from_config(&config(64, 48, &[("profile", "baseline")])).unwrap();
        assert!(!p.cabac && p.bframes == 0 && !p.t8x8);
        let p = Params::from_config(&config(64, 48, &[("profile", "main")])).unwrap();
        assert!(p.cabac && p.bframes > 0 && !p.t8x8);
        let p = Params::from_config(&config(64, 48, &[("tune", "zerolatency")])).unwrap();
        assert!(p.bframes == 0 && p.lookahead == 0 && !p.mbtree);
        // The level follows the picture size and rate when it is not given.
        let small = Params::from_config(&config(320, 240, &[])).unwrap();
        let big = Params::from_config(&config(1920, 1080, &[])).unwrap();
        assert!(small.level_idc < big.level_idc && big.level_idc >= 40, "{} {}", small.level_idc, big.level_idc);
    }

    #[test]
    fn x264_parameter_strings_and_limits() {
        let p = |opts: &[(&str, &str)]| Params::from_config(&config(1920, 1080, opts));
        let q = p(&[
            ("crf", "20"),
            (
                "x264-params",
                "keyint=48:min-keyint=12:bframes=2:ref=4:no-mbtree=1:cabac=0:vbv-maxrate=5000:vbv-bufsize=8000:qp=30",
            ),
        ])
        .unwrap();
        assert_eq!((q.keyint, q.min_keyint, q.bframes, q.refs, q.mbtree, q.cabac), (48, 12, 2, 4, false, false));
        assert_eq!((q.vbv_maxrate, q.vbv_bufsize), (5_000_000, 8_000_000));
        assert_eq!(q.rc, RateControl::Cqp(30), "the parameter string wins over -crf");
        assert_eq!(p(&[("x264-params", "bitrate=1500")]).unwrap().rc, RateControl::Abr(1_500_000));
        assert!(p(&[("x264-params", "no-deblock")]).is_ok_and(|p| !p.deblock));
        let e = p(&[("x264-params", "nonsense=3")]).err().unwrap().to_string();
        assert!(e.contains("nonsense"), "{e}");
        // The rate limit needs both halves; an average above the maximum comes down to it.
        assert_eq!(p(&[("maxrate", "2M")]).unwrap().vbv_maxrate, 0);
        assert_eq!(
            p(&[("b", "4000000"), ("maxrate", "2M"), ("bufsize", "2M")]).unwrap().rc,
            RateControl::Abr(2_000_000)
        );
        // An explicit level limits the preset's references, not the caller's.
        assert_eq!(p(&[("preset", "veryslow"), ("level", "4.0")]).unwrap().refs, 4);
        assert_eq!(p(&[("preset", "veryslow"), ("level", "4.0"), ("refs", "6")]).unwrap().refs, 6);
        for (k, v) in
            [("level", "9"), ("crf", "fast"), ("qp", "77"), ("tune", "speed"), ("coder", "huffman"), ("g", "x")]
        {
            assert!(p(&[(k, v)]).is_err(), "{k}={v} must be an error");
        }
    }

    #[test]
    fn forced_key_pictures() {
        for spec in ["0.2,0.36", "expr:gte(n,n_forced*5)"] {
            let want: &[i64] = if spec.starts_with('e') { &[0, 5, 10, 15] } else { &[0, 5, 9] };
            for threads in ["1", "4"] {
                let meta = encode(
                    64,
                    48,
                    20,
                    &[("preset", "veryfast"), ("force_key_frames", spec), ("threads", threads), ("verify", "1")],
                )
                .1;
                let keys: Vec<i64> = meta.iter().filter(|m| m.2).map(|m| m.0).collect();
                assert_eq!(keys, want, "{spec}, {threads} threads");
            }
        }
    }

    #[test]
    fn extradata_follows_the_container_convention() {
        let mut cfg = config(64, 48, &[]);
        let annexb = H264Encoder::new(&cfg).unwrap();
        assert_eq!(&annexb.params().extradata[..4], &[0, 0, 0, 1]);
        cfg.global_header = true;
        let avcc = H264Encoder::new(&cfg).unwrap();
        assert_eq!(avcc.params().extradata[0], 1);
    }
}
