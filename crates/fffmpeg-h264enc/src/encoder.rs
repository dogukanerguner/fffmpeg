//! The encoder object: picture scheduling, reference management, packet output.
use super::deblock::Deblock;
use super::decide::{Decider, Group, InFrame};
use super::frame::{Picture, Plane, Recon};
use super::mbenc::{Contexts, FrameEnc, Guide, MbEnc, Refresh, SLICE_B, SLICE_I, SLICE_P};
use super::px::*;
use super::transform::quant_tables;
use crate::bits::write_nal;
use crate::cabac::CabacEncoder;
use crate::config::{Hrd, Params, RateControl};
use crate::headers::{self, Sei, SliceHeader};
use crate::lookahead::{self, Est, LowRes};
use crate::par;
use crate::ratecontrol::{FirstPass, RateCtl};
use crate::slice;
use crate::state::*;
use fffmpeg_core::force_key::ForcedKeys;
use fffmpeg_core::h26x::AvcConfig;
use fffmpeg_core::rate_wish::RateWish;
use fffmpeg_core::{
    rescale, CodecId, CodecParameters, Decoder, Encoder, EncoderConfig, Error, Frame, Packet, PixelFormat, Rational,
    Result, VideoFrame,
};
use std::collections::{BTreeMap, VecDeque};
use std::io::{Seek, SeekFrom, Write};
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;

/// The formats of the pictures the encoder takes. Gray ones become the first one.
const FORMAT: PixelFormat = if DEPTH == 8 { PixelFormat::Yuv420p } else { PixelFormat::Yuv420p10le };
const FORMAT422: PixelFormat = if DEPTH == 8 { PixelFormat::Yuv422p } else { PixelFormat::Yuv422p10le };
const FORMAT444: PixelFormat = if DEPTH == 8 { PixelFormat::Yuv444p } else { PixelFormat::Yuv444p10le };
const GRAY: PixelFormat = if DEPTH == 8 { PixelFormat::Gray8 } else { PixelFormat::Gray10le };

/// The format of the stream.
fn stream_format(p: &Params) -> PixelFormat {
    match p.mb_c() {
        [16, _] => FORMAT444,
        [_, 16] => FORMAT422,
        _ => FORMAT,
    }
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

/// Attempts at a picture with hardly any residual. In the last one all is skipped that can be.
pub(crate) const MOST_BARE: u8 = 8;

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
    rec: Arc<Recon>,
    l0: Vec<Arc<Recon>>,
    l1: Vec<Arc<Recon>>,
    /// Display indices of the references.
    /// Explicit weights of `l0`, and weighted luma planes (none: as they are).
    wp: Vec<crate::weight::Planes>,
    weighted: Vec<Option<[Plane; 4]>>,
    /// Columns that are refreshed in this picture, and those of the references.
    refresh: Option<Refresh>,
    /// Look-ahead costs of the macroblock rows, for a rate limit, and the watch over it.
    row_costs: Vec<u64>,
    rows: Option<crate::ratecontrol::Rows>,
    /// Hardly any residual, see [`FrameEnc::bare`]: the last attempts at a picture that does not
    /// fit the buffer.
    bare: u8,
    ref_ids: [Vec<i32>; 2],
    /// QP before the adaptive offsets.
    base_qp: f64,
    hint: Option<Arc<Est>>,
    hint_scale: [i32; 2],
    /// Where the pictures of the source stream are here, see [`H264Encoder::guide_ids`].
    guide_ids: Option<Arc<Vec<(i32, i64)>>>,
    /// See [`FrameEnc::reach`].
    reach: usize,
    st: Arc<MbState>,
    qp_mb: Vec<u8>,
    hdr: SliceHeader,
    /// Context states the rate estimates start from (none: the initial ones).
    ctx: Option<Box<crate::cabac::States>>,
    /// Intra macroblocks, skipped macroblocks, cost.
    stats: [u64; 3],
    avg_qp: f64,
    /// The sum of the resolved QPs, once the picture went through the in-loop filter and is a
    /// reference picture with all that belongs to it.
    finished: Option<u64>,
}

/// A picture whose packet is not out yet.
struct Pending {
    /// Position in coding order.
    coded: u64,
    /// The slice, unless the entropy stage or the flight still has it.
    slice: Option<Coded>,
    flight: Option<Arc<Flight>>,
    st: Arc<MbState>,
    slice_type: u8,
    idr: bool,
    is_ref: bool,
    /// Pictures after which a decoder that starts here is right.
    recovery: Option<u32>,
    display: i64,
    qp: i32,
    avg_qp: f64,
    base_qp: f64,
    cost: u64,
    stats: [u64; 3],
    pts: i64,
    dts: i64,
    duration: i64,
}

/// A picture that is coded while others are: its macroblocks, some rows behind them the in-loop filter
/// and what else makes a reference picture, and at last the entropy coding.
struct Flight {
    p: Arc<Params>,
    dsp: Dsp,
    job: Job,
    contexts: Contexts,
    grid: par::Grid,
    /// The picture goes through the in-loop filter.
    filtered: bool,
    /// QP at the end of the rows that are resolved, and the sum of the QPs.
    last_qp: AtomicU8,
    qp_sum: AtomicU64,
    stats: [AtomicU64; 3],
    /// 0: macroblocks, 1: they are done, 2: entropy coding, 3: all is done.
    step: AtomicU8,
    slice: std::sync::Mutex<Option<Coded>>,
}

impl Flight {
    fn new(p: &Arc<Params>, dsp: Dsp, job: Job, filtered: bool) -> Flight {
        Flight {
            dsp,
            contexts: contexts(p, &job),
            grid: par::Grid::new(p.mb_w, p.mb_h, 1 + filtered as usize),
            filtered,
            last_qp: AtomicU8::new((job.hdr.qp + QP_BD) as u8),
            qp_sum: AtomicU64::new(0),
            stats: Default::default(),
            step: AtomicU8::new(0),
            slice: Default::default(),
            p: p.clone(),
            job,
        }
    }

    fn done(&self) -> bool {
        self.step.load(Ordering::Acquire) == 3
    }

    /// Are the references far enough for macroblock row `y`?
    fn may(&self, y: usize) -> bool {
        let rows = (y + 1 + self.job.reach).min(self.p.mb_h);
        self.job.l0.iter().chain(&self.job.l1).all(|r| r.ready() >= rows)
    }
}

impl par::Task for Flight {
    fn open(&self, long: bool) -> bool {
        match self.step.load(Ordering::Acquire) {
            0 => self.grid.open(|y| self.may(y)),
            1 => long,
            _ => false,
        }
    }

    fn work(&self, long: bool, nudge: &dyn Fn()) {
        let (p, j) = (&*self.p, &self.job);
        let h = p.mb_h;
        if self.step.load(Ordering::Acquire) == 0 {
            let fe = frame_enc(p, self.dsp, j, &self.contexts);
            let mut mb = MbEnc::new(&fe);
            let filter = self.filtered.then(|| deblock(p, self.dsp, &j.st, &j.rec, &j.ref_ids));
            let last = self.grid.work(
                |y| self.may(y),
                nudge,
                |x, y| match &filter {
                    Some(filter) if y >= h => behind(p, j, filter, &self.last_qp, &self.qp_sum, x, y - h),
                    _ => mb.encode_mb(x, y),
                },
            );
            for (to, n) in self.stats.iter().zip([mb.n_intra as u64, mb.n_skip as u64, mb.cost_sum]) {
                to.fetch_add(n, Ordering::AcqRel);
            }
            if last {
                self.step.store(1, Ordering::Release);
                nudge();
            }
        }
        if long && self.step.compare_exchange(1, 2, Ordering::AcqRel, Ordering::Relaxed).is_ok() {
            if !self.filtered {
                self.qp_sum.store(slice::resolve_qp(&j.st, j.hdr.qp + QP_BD), Ordering::Release);
            }
            let slice = write_slice(p, &j.st, &j.hdr);
            *self.slice.lock().unwrap_or_else(|e| e.into_inner()) = Some(slice);
            self.step.store(3, Ordering::Release);
            nudge();
        }
    }
}

/// The slice, and the context states at its end.
fn write_slice(p: &Params, st: &MbState, hdr: &SliceHeader) -> Coded {
    let mut cabac = CabacEncoder::new();
    let rbsp = slice::write_slice(p, st, hdr, &mut cabac);
    (rbsp, Box::new(cabac.states))
}

/// The average QP a picture will probably end up with, given those of its macroblocks and their average.
/// Skipped macroblocks take over the QP of the one before them, and those are the ones which the macroblock
/// tree gives a low one. Which these are is not known yet: probably those that
/// cost next to nothing in the look-ahead.
fn expected_qp(qps: &[u8], seen: Option<&Est>, mean: f64) -> f64 {
    let Some(e) = seen else { return mean };
    // The cost from which a macroblock has a residual, about the quantiser step (measured).
    static STEP: std::sync::OnceLock<[u16; 52]> = std::sync::OnceLock::new();
    let step = STEP.get_or_init(|| std::array::from_fn(|q| crate::fmath::exp2(q as f64 / 6.0).ceil() as u16));
    let mut prev = mean.round() as i32;
    let mut sum = 0i64;
    for (&q, &cost) in qps.iter().zip(&e.mb_cost) {
        let q = q as i32 - QP_BD;
        if cost as u32 >= step[q.clamp(0, 51) as usize] as u32 {
            prev = q;
        }
        sum += prev as i64;
    }
    sum as f64 / qps.len() as f64
}

/// What the rate estimates of a picture start from.
fn contexts(p: &Params, j: &Job) -> Contexts {
    let rows = if p.adapt { p.mb_h } else { 0 };
    match &j.ctx {
        // Rate estimates start from where an earlier picture of this type ended.
        Some(c) => Contexts::new(**c, rows),
        None => {
            let mut c = [0u8; crate::cabac::NUM_CTX];
            let variant = if j.slice_type == SLICE_I { 0 } else { 1 };
            crate::cabac::init_states(&mut c, variant, j.hdr.qp);
            Contexts::new(c, rows)
        }
    }
}

fn frame_enc<'a>(p: &'a Params, dsp: Dsp, j: &'a Job, contexts: &'a Contexts) -> FrameEnc<'a> {
    let scaled = j.hint_scale != [1; 2];
    FrameEnc {
        p,
        st: &j.st,
        slice_type: j.slice_type,
        src: &j.inp.pic,
        rec: &j.rec,
        refs: [j.l0.iter().map(|r| &**r).collect(), j.l1.iter().map(|r| &**r).collect()],
        wp: j.wp.clone(),
        weighted: j.weighted.iter().map(|w| w.as_ref()).collect(),
        refresh: j.refresh.clone(),
        rows: j.rows.as_ref(),
        bare: j.bare,
        qp_mb: &j.qp_mb,
        // (there are none with a constant quantiser)
        gradient: j.inp.low.as_ref().map_or(0.0, |l| l.gradient),
        aq: j.inp.low.as_ref().map(|l| &l.aq[..]).filter(|a| p.aq_strength > 0.0 && !a.is_empty()),
        dsp,
        qt: quant_tables(),
        hint: [
            j.hint.as_ref().map(|e| &e.mv[0][..]),
            j.hint.as_ref().filter(|_| j.slice_type == SLICE_B).map(|e| &e.mv[scaled as usize ^ 1][..]),
        ],
        hint_scale: j.hint_scale,
        guide: j.inp.guide.as_deref().zip(j.guide_ids.as_deref()).map(|(h, ids)| Guide {
            h,
            ids,
            stages: match (h.pict_type, j.slice_type) {
                (1, SLICE_I) | (2, SLICE_P) | (3, SLICE_B) => p.guided,
                _ if p.guided & crate::config::GUIDE_FIT != 0 => p.guided & crate::config::GUIDE_MV,
                _ => p.guided,
            },
            size8: [p.mb_w * 2, p.mb_h * 2],
        }),
        look: j.hint.as_ref().zip(j.inp.low.as_ref()).map(|(e, l)| (&e.mb_cost[..], &l.intra[..])),
        contexts,
        reach: j.reach,
        weights: if p.weightb && j.slice_type == SLICE_B {
            let w = |a: &Arc<Recon>, b: &Arc<Recon>| implicit_weight(j.rec.poc, a.poc, b.poc);
            j.l0.iter().map(|a| j.l1.iter().map(|b| w(a, b)).collect()).collect()
        } else {
            Vec::new()
        },
        env: crate::syntax::SliceEnv { full: p.full(), slice_type: j.slice_type, num_ref: j.hdr.num_ref, t8x8: p.t8x8 },
    }
}

/// The in-loop filter some rows behind the macroblocks, and what makes a reference picture.
fn behind(p: &Params, j: &Job, filter: &Deblock, last_qp: &AtomicU8, qp_sum: &AtomicU64, x: usize, y: usize) {
    if x == 0 {
        // (the rows begin one after the other)
        let mut prev = last_qp.load(Ordering::Acquire);
        qp_sum.fetch_add(slice::resolve_row(&j.st, y, &mut prev), Ordering::Relaxed);
        last_qp.store(prev, Ordering::Release);
    }
    if p.deblock {
        filter.filter_mb(x, y);
    }
    if x + 1 == p.mb_w {
        // (and end in order)
        j.rec.finish_row(&j.st, y, p.subme > 0);
    }
}

/// With [`Params::flow`] the rate estimates of a picture start from contexts of pictures at least this
/// many before it, so that so many can be under way.
const LATE: u64 = 10;

/// Pictures of the source stream whose place here is remembered, see [`H264Encoder::guide_ids`].
const GUIDE_IDS: usize = 256;

pub struct H264Encoder {
    /// By the low bits of the number a picture has in the source stream's hints: that
    /// number and the display index the picture has here.
    guide_ids: Arc<Vec<(i32, i64)>>,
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
    /// Whether the in-loop filter runs with the analysis of its picture. Where a macroblock takes next
    /// to no time (the fastest presets) handing them out one by one costs more than that gains.
    overlap: bool,
    /// Position in coding order of the last two reference pictures.
    last_refs: [u64; 2],
    /// Context states of coded pictures (coding position, slice type) that are not
    /// in `ctx_est` yet.
    ctx_staged: Vec<(u64, u8, Box<crate::cabac::States>)>,
    dsp: Dsp,
    next_display: i64,
    /// Presentation timestamps of all pictures not yet used as a decode timestamp, display order.
    pts_fifo: VecDeque<i64>,
    packets_out: u64,
    first_pts: Option<i64>,
    frame_duration: i64,
    next_pts: i64,
    dpb: Vec<Arc<Recon>>,
    pool: Vec<Recon>,
    /// Pictures that go back to `pool`, and flights whose parts are used again, once nobody has
    /// them any more.
    gone: Vec<Arc<Recon>>,
    landed: Vec<Arc<Flight>>,
    /// Several pictures at a time, also such that refer to each other.
    flow: Option<par::Flow>,
    /// Source pictures and look-ahead planes to use again (fresh memory is slow).
    pics: Vec<Picture>,
    low_planes: Vec<crate::frame::Plane>,
    /// Weighted reference planes to use again.
    weighted: Vec<[Plane; 4]>,
    /// Look-ahead pictures that were encoded; their planes return to `low_planes`
    /// once nothing else refers to them.
    retired: Vec<Arc<LowRes>>,
    frame_num: u32,
    idr_pic_id: u32,
    last_idr_display: i64,
    /// Number and first picture of the current refresh, or of the last one.
    refresh: (u32, i64),
    /// Position in coding order of the start of the buffering period.
    buffering: u64,
    headers: Vec<u8>,
    out: VecDeque<Packet>,
    eof: bool,
    dump: Option<std::fs::File>,
    verifier: Option<Verifier>,
    threads: Option<Arc<par::Pool>>,
    /// Threads for the look-ahead and for the decision stage.
    side: [Option<Arc<par::Pool>>; 2],
    rc: RateCtl,
    /// The network may want fewer bits.
    wish: RateWish,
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
    /// Picture types and the macroblock tree, on a stage of their own next to the
    /// look-ahead's, and the number of jobs that stage has.
    decider: Arc<std::sync::Mutex<Decider>>,
    decide_stage: Option<par::Stage<Vec<Group>>>,
    deciding: usize,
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

/// Weight of the QP the reference pictures' macroblocks ended up with, against the one
/// rate control gave them, in the QP of a B picture (measured).
const B_FOLLOWS: f64 = 0.3;
/// How much coarser smooth macroblocks of B pictures are, which hardly anything is predicted from
/// (measured).
const SMOOTH_B: f32 = 2.0;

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

fn deblock<'a>(p: &Params, dsp: Dsp, st: &'a MbState, rec: &'a Recon, ref_ids: &[Vec<i32>; 2]) -> Deblock<'a> {
    Deblock {
        st,
        rec,
        dsp,
        alpha_off: p.deblock_alpha * 2,
        beta_off: p.deblock_beta * 2,
        chroma_qp_offset: p.chroma_qp_offset,
        mb_c: p.mb_c(),
        ref_ids: ref_ids.clone(),
    }
}

impl H264Encoder {
    pub fn new(cfg: &EncoderConfig) -> Result<H264Encoder> {
        let p = Arc::new(Params::from_config(cfg)?);
        let mut headers = Vec::new();
        write_nal(&mut headers, true, true, 3, 7, &headers::sps(&p));
        write_nal(&mut headers, true, true, 3, 8, &headers::pps(&p));
        let avc = AvcConfig::from_annexb(&headers).ok_or_else(|| Error::invalid("libfffh264: bad parameter sets"))?;
        let mut params = CodecParameters::video(CodecId::H264, p.width, p.height, stream_format(&p));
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
        let flow = if p.flow && nthreads >= 3 && !p.zerolatency && !rc.needs_bits() {
            Some(
                par::Flow::new(nthreads)
                    .map_err(|e| Error::invalid(format!("libfffh264: cannot start threads: {e}")))?,
            )
        } else {
            None
        };
        let wish = RateWish::new(&cfg.options, rc.full_rate());
        let use_est = p.scenecut > 0 || (p.b_adapt && p.bframes > 0) || !matches!(p.rc, RateControl::Cqp(_));
        let overlap = nthreads >= 3 && !p.zerolatency && p.subme >= 4;
        let look_stage = if nthreads >= 3 && !p.zerolatency {
            Some(
                par::Stage::new("fffh264-look", 1)
                    .map_err(|e| Error::invalid(format!("libfffh264: cannot start threads: {e}")))?,
            )
        } else {
            None
        };
        // While the first pictures wait for their look-ahead there is nothing else to do.
        let side = match nthreads / 4 {
            n if n > 1 && look_stage.is_some() => {
                let pool =
                    || par::Pool::new(n).map_err(|e| Error::invalid(format!("libfffh264: cannot start threads: {e}")));
                [Some(Arc::new(pool()?)), Some(Arc::new(pool()?))]
            }
            _ => [None, None],
        };
        let decider = Decider::new(p.clone(), use_est, rc.needs_plan());
        let decide_stage = match look_stage {
            Some(_) if use_est => Some(
                par::Stage::new("fffh264-decide", 1)
                    .map_err(|e| Error::invalid(format!("libfffh264: cannot start threads: {e}")))?,
            ),
            _ => None,
        };
        Ok(H264Encoder {
            threads,
            side,
            stats_out,
            forced: ForcedKeys::parse(&cfg.options, "libfffh264")?,
            use_est,
            last: Default::default(),
            look_stage,
            rc,
            wish,
            arriving: VecDeque::new(),
            decider: Arc::new(std::sync::Mutex::new(decider)),
            decide_stage,
            deciding: 0,
            overlap,
            last_refs: [0; 2],
            ctx_est: [None, None, None],
            print_stats: std::env::var_os("FFFH264_STATS").is_some(),
            times: std::env::var_os("FFFH264_TIMES").map(|_| Default::default()),
            guide_ids: Arc::new(vec![(-1, 0); GUIDE_IDS]),
            free_sts: Vec::new(),
            free_qp: Vec::new(),
            coded: 0,
            stage,
            pending: VecDeque::new(),
            ctx_staged: Vec::new(),
            dsp: Dsp::best(p.mb_ch),
            next_display: 0,
            pts_fifo: VecDeque::new(),
            packets_out: 0,
            first_pts: None,
            frame_duration,
            next_pts: 0,
            dpb: Vec::new(),
            pool: Vec::new(),
            gone: Vec::new(),
            landed: Vec::new(),
            flow,
            pics: Vec::new(),
            low_planes: Vec::new(),
            weighted: Vec::new(),
            retired: Vec::new(),
            frame_num: 0,
            idr_pic_id: p.first_idr_pic_id,
            last_idr_display: 0,
            refresh: (0, 0),
            buffering: 0,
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
        let gray = v.format == GRAY;
        let format = stream_format(p);
        if v.format != format && !(gray && format == FORMAT) {
            return Err(Error::unsupported(format!("libfffh264: frame is {}, expected {format}", v.format)));
        }
        if v.width != p.width || v.height != p.height {
            return Err(Error::arg(format!(
                "libfffh264: encoder was opened for {}x{} but received a {}x{} frame",
                p.width, p.height, v.width, v.height
            )));
        }
        let planes = if gray { 1 } else { 3 };
        let (cw, ch) = p.chroma_size();
        if v.planes.len() < planes {
            return Err(Error::invalid("libfffh264: video frame has too few planes"));
        }
        for (i, pl) in v.planes.iter().take(planes).enumerate() {
            let (w, h) = if i == 0 { (p.width, p.height) } else { (cw, ch) };
            if pl.stride < w * BYTES || pl.data.len() < pl.stride * (h - 1) + w * BYTES {
                return Err(Error::invalid(format!("libfffh264: video frame plane {i} is smaller than the picture")));
            }
        }
        let mut pic = self.pics.pop().unwrap_or_else(|| Picture::new(p.mb_w, p.mb_h, p.mb_c(), 0));
        pic.y.load(&v.planes[0].data, v.planes[0].stride, p.width, p.height);
        if gray {
            let neutral: Vec<u8> = std::iter::repeat_n(MID.to_le_bytes(), cw).flatten().collect();
            pic.u.load(&neutral, 0, cw, ch);
            pic.v.load(&neutral, 0, cw, ch);
        } else {
            pic.u.load(&v.planes[1].data, v.planes[1].stride, cw, ch);
            pic.v.load(&v.planes[2].data, v.planes[2].stride, cw, ch);
        }
        Ok(pic)
    }

    fn take_recon(&mut self) -> Recon {
        let mut k = 0;
        while k < self.gone.len() {
            if Arc::strong_count(&self.gone[k]) > 1 {
                k += 1;
            } else if let Ok(r) = Arc::try_unwrap(self.gone.swap_remove(k)) {
                self.pool.push(r);
            }
        }
        let mut r = self.pool.pop().unwrap_or_else(|| Recon::new(self.p.mb_w, self.p.mb_h, self.p.mb_c()));
        r.restart();
        r
    }

    /// Queue a picture with its look-ahead data and encode what is ready.
    fn enqueue(
        &mut self,
        pic: Picture,
        pts: i64,
        duration: i64,
        guide: Option<Arc<fffmpeg_core::hints::MbHints>>,
    ) -> Result<()> {
        let force_key = self.forced.wants_key(pts, self.p.time_base);
        let display = self.next_display;
        self.next_display += 1;
        if let Some(g) = &guide {
            Arc::make_mut(&mut self.guide_ids)[g.id as usize % GUIDE_IDS] = (g.id, display);
        }
        let want_aq = self.p.aq_strength > 0.0 && !matches!(self.p.rc, RateControl::Cqp(_));
        let t0 = std::time::Instant::now();
        let mut frame = InFrame {
            pic,
            low: None,
            adj: None,
            ests: Vec::new(),
            display,
            pts,
            duration,
            force_key,
            guide: guide.clone(),
        };
        if self.use_est || want_aq {
            let mut k = 0;
            while k < self.retired.len() {
                if Arc::strong_count(&self.retired[k]) == 1 {
                    if let Ok(l) = Arc::try_unwrap(self.retired.swap_remove(k)) {
                        self.low_planes.push(l.plane);
                    }
                } else {
                    k += 1;
                }
            }
            let plane = self.low_planes.pop();
            let (mb_w, mb_h, use_est, last) = (self.p.mb_w, self.p.mb_h, self.use_est, self.last.clone());
            // The low resolution picture and the estimate against the picture before.
            // Nothing but sums and starting vectors are taken from it without the tree.
            let sparse = self.p.sparse_look && !self.p.mbtree;
            let stats = self.p.weightp && use_est;
            let look = move |pool: Option<&par::Pool>, pic: &Picture| {
                let low = Arc::new(LowRes::new(pool, pic, mb_w, mb_h, display, want_aq, sparse, stats, plane));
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
                        pic: Picture::new(0, 0, [8; 2], 0),
                        low: None,
                        adj: None,
                        ests: Vec::new(),
                        display,
                        pts,
                        duration,
                        force_key,
                        guide,
                    },
                );
                let side = self.side[0].clone();
                stage.submit(move || {
                    let (low, adj) = look(side.as_deref(), &pic);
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
        self.decide(frame)
    }

    /// Take the look-ahead data of the oldest picture under way from the stage and
    /// hand the picture on to the decisions.
    fn arrived(&mut self) -> Result<()> {
        let Some(mut frame) = self.arriving.pop_front() else { return Ok(()) };
        let (pic, low, adj) = self.look_stage.as_mut().expect("pictures only wait for a look-ahead stage").collect();
        (frame.pic, frame.low, frame.adj) = (pic, Some(low), adj);
        self.decide(frame)
    }

    /// Let the decisions see a picture, and code what they release.
    fn decide(&mut self, frame: InFrame) -> Result<()> {
        if let Some(stage) = &self.decide_stage {
            let decider = self.decider.clone();
            let side = self.side[1].clone();
            stage.submit(move || {
                let mut d = decider.lock().unwrap_or_else(|e| e.into_inner());
                d.push(frame);
                std::iter::from_fn(|| d.next(side.as_deref(), false)).collect()
            });
            self.deciding += 1;
            // As with the look-ahead: they are made while a group of pictures is coded.
            return if self.deciding > self.p.bframes + 1 { self.decided() } else { Ok(()) };
        }
        self.decider.lock().unwrap_or_else(|e| e.into_inner()).push(frame);
        self.encode_ready(false)
    }

    /// Code what the oldest job of the decision stage released.
    fn decided(&mut self) -> Result<()> {
        let groups = self.decide_stage.as_mut().expect("jobs are only counted with a stage").collect();
        self.deciding -= 1;
        groups.into_iter().try_for_each(|g| self.encode_group(g))
    }

    /// Decide here and code the pictures that are ready. With `flush`, all there are.
    fn encode_ready(&mut self, flush: bool) -> Result<()> {
        loop {
            let g = self.decider.lock().unwrap_or_else(|e| e.into_inner()).next(self.threads.as_deref(), flush);
            let Some(g) = g else { return Ok(()) };
            self.encode_group(g)?;
        }
    }

    /// Code a decided anchor and the B pictures before it.
    fn encode_group(&mut self, g: Group) -> Result<()> {
        if let Some(part) = self.wish.changed() {
            self.rc.set_rate(part);
        }
        if let Some((plan, to_key)) = g.plan {
            self.rc.set_plan(plan, to_key);
        }
        if let Some(cost) = g.start {
            self.rc.start_scene(cost);
        }
        self.encode(g.anchor, g.slice_type, g.idr, g.tree, g.cost, true)?;
        let mut between = g.between;
        if self.p.b_pyramid && between.len() >= 2 {
            // The middle one comes first and serves the others as a reference.
            let (inp, cost) = between.remove(between.len() / 2);
            self.encode(inp, SLICE_B, false, g.mid_tree, cost, true)?;
        }
        self.encode_independent(between)
    }

    /// The QP at which every macroblock has the highest one, whatever its adaptive offset.
    fn last_resort(&self) -> f64 {
        self.p.qmax as f64 + 16.0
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
        if self.flow.is_some() {
            self.set_qp(&mut job);
            return self.start(job);
        }
        if self.threads.is_some() && !self.rc.vbv {
            // There will be no second attempt.
            self.set_qp(&mut job);
            return self.encode_together(vec![job], is_ref && self.overlap);
        }
        let mut tries = 0;
        let slice = loop {
            self.set_qp(&mut job);
            job.rows = if job.bare > 0 { None } else { self.rc.rows(slice_type, &job.row_costs, job.base_qp) };
            self.analyse(std::slice::from_mut(&mut job), false);
            match self.write(&mut job, tries < 60) {
                Ok(slice) => break slice,
                Err(step) => {
                    tries += 1;
                    job.bare += (job.base_qp >= self.last_resort()) as u8;
                    // With the highest QP everywhere there is only one way left.
                    let spent = job.avg_qp > self.p.qmax as f64 - 0.1;
                    job.base_qp = if spent { f64::MAX } else { job.base_qp + step }.min(self.last_resort());
                }
            }
        };
        if let Some(rows) = &job.rows {
            job.base_qp += rows.mean_step();
        }
        job.base_qp = job.base_qp.min(self.p.qmax as f64);
        self.complete(job, slice)
    }

    /// Encode pictures that do not depend on each other (the B pictures between two
    /// anchors), all at once when rate control lets them.
    fn encode_independent(&mut self, frames: Vec<(InFrame, u64)>) -> Result<()> {
        if self.flow.is_some() || self.rc.needs_bits() || frames.len() < 2 {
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
        self.encode_together(jobs, false)
    }

    /// Begin a picture beside those that are under way.
    fn start(&mut self, mut job: Job) -> Result<()> {
        job.base_qp = job.base_qp.min(self.p.qmax as f64);
        let looked_at = self.dump.is_some() || self.verifier.is_some();
        let filtered = looked_at || job.is_ref;
        let flight = Arc::new(Flight::new(&self.p, self.dsp, job, filtered));
        let flow = self.flow.as_ref().expect("checked by the caller");
        flow.add(flight.clone());
        let most = (flow.threads() / 3 + 3).min(LATE as usize);
        self.store(&flight.job)?;
        self.pending.back_mut().expect("just stored").flight = Some(flight);
        while self.pending.len() > most {
            self.finish_one()?;
        }
        Ok(())
    }

    /// Analyse pictures that do not depend on each other and code them. With `anchor` the only
    /// one is a reference picture.
    fn encode_together(&mut self, mut jobs: Vec<Job>, anchor: bool) -> Result<()> {
        self.analyse(&mut jobs, anchor);
        for mut job in jobs {
            let Ok(slice) = self.write(&mut job, false) else { unreachable!("no second attempt was offered") };
            job.base_qp = job.base_qp.min(self.p.qmax as f64);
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
            let late = if self.p.flow { LATE } else { 2 };
            while self.pending.front().is_some_and(|f| f.coded + late <= coded) {
                self.finish_one()?;
            }
            // The B pictures after the last reference picture may be coded together with this one.
            let before = self.last_refs[1];
            self.last_refs = [before, coded];
            let mut i = 0;
            while i < self.ctx_staged.len() {
                if self.ctx_staged[i].0 <= before && self.ctx_staged[i].0 + late <= coded {
                    let (_, t, states) = self.ctx_staged.remove(i);
                    self.ctx_est[t as usize] = Some(states);
                } else {
                    i += 1;
                }
            }
        }
        if idr {
            self.gone.append(&mut self.dpb);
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
                l0 = self.dpb.to_vec();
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

        // ---- what the macroblock rows will take
        let refresh = self.refresh_columns(inp.display, idr);
        let (mut row_costs, mut cost) = (Vec::new(), cost);
        if self.rc.vbv {
            let nr = [l0.first(), l1.first()].map(|r| r.map_or(-1, |r| r.display));
            let est = inp.ests.iter().find(|(k, _)| *k == (nr[0], nr[1])).map(|(_, e)| e);
            let est = est.or(inp.adj.as_ref()).filter(|_| slice_type != SLICE_I).map(|e| &e.mb_cost[..]);
            let intra = inp.low.as_ref().map(|l| &l.intra[..]);
            if let Some(costs) = est.or(intra).filter(|_| cost > 0) {
                row_costs.extend(costs.chunks_exact(self.p.mb_w).map(|r| r.iter().map(|&c| c as u64).sum::<u64>()));
                if let (Some(cols), Some(intra), Some(_)) = (&refresh, intra, est) {
                    for (y, sum) in row_costs.iter_mut().enumerate() {
                        for i in cols.clone().map(|x| y * self.p.mb_w + x) {
                            *sum += (intra[i] as f64 * crate::ratecontrol::INTRA_COST) as u64 - costs[i] as u64;
                        }
                    }
                    cost = row_costs.iter().sum();
                }
            }
        }
        // ---- quantiser
        let cqp = matches!(self.p.rc, RateControl::Cqp(_));
        let mut base_qp = self.rc.frame_qp(slice_type, cost, inp.display);
        if slice_type == SLICE_B && !cqp {
            // Follow the quality of the references: between the QP their macroblocks ended
            // up with and the one rate control asked for.
            let (a, b) = (l0[0].qps(), l1[0].qps());
            let [avg, rcq] = [0, 1].map(|i| (a[i] + b[i]) / 2.0);
            let avg = avg * B_FOLLOWS + rcq * (1.0 - B_FOLLOWS);
            let off = self.b_offset();
            // (Measured: what [`expected_qp`] is off by, for files as large as with the real average.)
            let off = off + if self.p.flow { 0.25 } else { 0.0 };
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
        // ---- how far down the motion goes
        let nmb = self.p.mb_w * self.p.mb_h;
        let mut reach = self.p.reach(slice_type == SLICE_B).min(self.p.mb_h);
        if let (Some(e), true) = (&hint, reach < self.p.mb_h) {
            let scaled = hint_scale != [1; 2];
            let lists: &[(usize, i32)] = match slice_type {
                SLICE_B => &[(0, hint_scale[0]), (scaled as usize ^ 1, hint_scale[1])],
                _ => &[(0, hint_scale[0])],
            };
            for &(l, k) in lists {
                // The rows that all but few macroblocks do with, and two for the search around that.
                let mut far = vec![0usize; self.p.mb_h + 1];
                for mv in &e.mv[l] {
                    far[((mv[1] as i32 * k).max(0) as usize).div_ceil(16).min(self.p.mb_h)] += 1;
                }
                let mut few = nmb / 100;
                let rows = far.iter().rposition(|&n| {
                    let over = n > few;
                    few = few.saturating_sub(n);
                    over
                });
                let rows = rows.unwrap_or(0);
                if rows + 2 > reach {
                    reach = (rows + 2).min(self.p.mb_h);
                }
            }
        }
        // ---- weights: the look-ahead has seen that they help
        rec.stats = inp.low.as_ref().and_then(|l| l.stats);
        let (mut wp, mut weight_denom, mut weighted) = (Vec::new(), [0; 2], Vec::new());
        if slice_type == SLICE_P && hint.as_ref().is_some_and(|e| e.weight.is_some()) {
            let refs: Option<Vec<_>> = l0.iter().map(|r| r.stats).collect();
            if let (Some(cur), Some(refs)) = (&rec.stats, refs) {
                (wp, weight_denom) = crate::weight::table(cur, &refs);
                if let Some(flow) = &self.flow {
                    // The weighted copies are of whole pictures.
                    flow.wait(&|| l0.iter().zip(&wp).all(|(r, w)| w[0].is_none() || r.ready() == self.p.mb_h));
                }
                for (r, w) in l0.iter().zip(&wp) {
                    weighted.push(w[0].map(|w| {
                        let (mb_w, mb_h) = (self.p.mb_w, self.p.mb_h);
                        let to = self.weighted.pop().unwrap_or_else(|| Recon::luma_planes(mb_w, mb_h));
                        let n = if self.p.subme > 0 { 4 } else { 1 };
                        for (from, to) in r.luma.iter().zip(&to).take(n) {
                            super::frame::copy_plane(self.threads.as_deref(), &self.dsp, from, to, w);
                        }
                        to
                    }));
                }
            }
        }
        rec.col.dist = [0, 1].map(|l| ref_ids[l].iter().map(|&d| inp.display as i32 - d).collect());
        let mut weights = [[None; 3]; 16];
        weights[..wp.len()].copy_from_slice(&wp);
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
        rec.refresh = (self.refresh.0, refresh.as_ref().map_or(self.p.mb_w, |c| c.end));
        let refresh = refresh.map(|cols| {
            let of = |id: u32| {
                let n = |r: &Arc<Recon>| match r.refresh.0.wrapping_sub(id) {
                    0 => r.refresh.1,
                    1 => self.p.mb_w,
                    _ => 0,
                };
                l0.iter().map(n).collect()
            };
            Refresh { cols, fresh: of(self.refresh.0), before: of(self.refresh.0.wrapping_sub(1)) }
        });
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
            weights,
            weight_denom,
            qp: 26,
            cabac_init_idc: 0,
        };
        Ok(Job {
            st: self.free_sts.pop().unwrap_or_else(|| Arc::new(MbState::new(self.p.mb_w, self.p.mb_h, self.p.mb_c()))),
            qp_mb: self.free_qp.pop().unwrap_or_else(|| vec![26; nmb]),
            ctx: self.ctx_est[slice_type as usize].clone(),
            inp,
            slice_type,
            idr,
            is_ref,
            coded,
            cost,
            tree,
            rec: Arc::new(rec),
            l0,
            l1,
            wp,
            weighted,
            refresh,
            row_costs,
            rows: None,
            bare: 0,
            ref_ids,
            base_qp,
            hint,
            hint_scale,
            guide_ids: (self.p.guided != 0).then(|| self.guide_ids.clone()),
            reach,
            hdr,
            stats: [0; 3],
            avg_qp: 26.0,
            finished: None,
        })
    }

    /// The macroblock columns that picture `display` refreshes (none before the first refresh
    /// after a key picture; an empty range at the right edge once all are).
    fn refresh_columns(&mut self, display: i64, idr: bool) -> Option<std::ops::Range<usize>> {
        if self.p.refresh == 0 {
            return None;
        }
        if idr {
            self.refresh = (self.refresh.0 + 1, display);
            return None;
        }
        if display - self.refresh.1 >= self.p.refresh as i64 {
            self.refresh = (self.refresh.0 + 1, display);
        }
        if self.refresh.1 == self.last_idr_display {
            return None;
        }
        let (n, mb_w) = (self.p.refresh_len(), self.p.mb_w);
        let k = (display - self.refresh.1) as usize;
        Some((k * mb_w / n).min(mb_w)..((k + 1) * mb_w / n).min(mb_w))
    }

    /// The quantiser of every macroblock, from the picture's and the adaptive offsets.
    fn set_qp(&self, job: &mut Job) {
        let cqp = matches!(self.p.rc, RateControl::Cqp(_));
        let aq = if cqp || self.p.aq_strength <= 0.0 { None } else { job.inp.low.as_ref().map(|l| &l.aq[..]) };
        // In a picture that is a gradient its errors are seen, and there is little else to spend bits on.
        let low = job.inp.low.as_ref().filter(|l| l.gradient > 0.0).zip(self.p.calm_qp);
        let finer = |i: usize, a: f32| {
            low.map_or(0.0, |(l, [least, more])| {
                let by = lookahead::finer(a, job.slice_type == SLICE_B).max(least) + more;
                l.gradient * l.calm[i] * by
            })
        };
        let mut sum = 0i64;
        for (i, out) in job.qp_mb.iter_mut().enumerate() {
            let mut q = job.base_qp as f32;
            if let Some(a) = aq {
                let b = if job.slice_type == SLICE_B { lookahead::smooth(a[i]) * SMOOTH_B } else { 0.0 };
                q += (lookahead::applied(a[i]) + b - finer(i, a[i])) * self.p.aq_strength;
            }
            if let Some(t) = &job.tree {
                q += t[i];
            }
            let q = (q.round() as i32).clamp(self.p.qmin, self.p.qmax);
            *out = (q + QP_BD) as u8;
            sum += q as i64;
        }
        let mean = sum as f64 / job.qp_mb.len() as f64;
        job.hdr.qp = (mean.round() as i32).clamp(self.p.qmin, self.p.qmax);
        if self.p.flow {
            // B pictures follow the QPs their references were given, not the ones they ended up with (skipped
            // macroblocks have none of their own): then they need not wait for them.
            let off = if job.slice_type == SLICE_B { self.b_offset() } else { 0.0 };
            let mean = expected_qp(&job.qp_mb, job.hint.as_deref(), mean);
            job.rec.set_qps([mean - off, job.base_qp - off]);
        }
    }

    /// Mode decision, prediction, transform and reconstruction of all macroblocks of
    /// the pictures, which must not refer to each other. With `finish` the first one goes
    /// through the in-loop filter, some rows behind, and becomes a reference picture.
    fn analyse(&mut self, jobs: &mut [Job], finish: bool) {
        let t0 = std::time::Instant::now();
        let contexts: Vec<Contexts> = jobs.iter().map(|j| contexts(&self.p, j)).collect();
        let stats: Vec<[AtomicU64; 3]> = jobs.iter().map(|_| Default::default()).collect();
        // QP at the end of the rows that are resolved, and the sum of the QPs.
        let (last_qp, qp_sum) = (AtomicU8::new((jobs[0].hdr.qp + QP_BD) as u8), AtomicU64::new(0));
        {
            let fes: Vec<FrameEnc> =
                jobs.iter().zip(&contexts).map(|(j, contexts)| frame_enc(&self.p, self.dsp, j, contexts)).collect();
            let (w, h) = (self.p.mb_w, self.p.mb_h);
            let j = &jobs[0];
            let filter = finish.then(|| deblock(&self.p, self.dsp, &j.st, &j.rec, &j.ref_ids));
            let window = jobs.iter().filter_map(|j| j.rows.as_ref()).map(|r| r.window).min();
            par::wavefront(
                self.threads.as_deref(),
                w,
                h,
                fes.len() + finish as usize,
                finish,
                window.unwrap_or(usize::MAX),
                || fes.iter().map(MbEnc::new).collect::<Vec<_>>(),
                |mbs, x, y| match (y / h, finish) {
                    (0, _) => mbs[0].encode_mb(x, y),
                    (1, true) => behind(&self.p, j, filter.as_ref().unwrap(), &last_qp, &qp_sum, x, y - h),
                    (k, _) => mbs[k - finish as usize].encode_mb(x, y % h),
                },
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
        if finish {
            jobs[0].finished = Some(qp_sum.into_inner());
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
        let sum = job.finished.unwrap_or_else(|| slice::resolve_qp(&job.st, job.hdr.qp + QP_BD));
        job.avg_qp = sum as f64 / nmb as f64 - QP_BD as f64;
        // In the terms of anchor pictures: the pictures between follow these.
        let off = if job.slice_type == SLICE_B { self.b_offset() } else { 0.0 };
        let step = job.rows.as_ref().map_or(0.0, |r| r.mean_step());
        if !self.p.flow {
            job.rec.set_qps([job.avg_qp - off, job.base_qp + step - off]);
        }
        let (st, rec, hdr, is_ref) = (&job.st, &job.rec, job.hdr, job.is_ref);
        let hpel = self.p.subme > 0;
        // A picture nothing refers to is only filtered when somebody looks at it.
        let filter = self.p.deblock && (is_ref || self.dump.is_some() || self.verifier.is_some());
        let ref_ids = &job.ref_ids;
        let finished = job.finished.is_some();
        let post = |threads: Option<&par::Pool>| {
            if finished {
                return;
            }
            if filter {
                let db = deblock(&self.p, self.dsp, st, rec, ref_ids);
                par::wavefront(
                    threads,
                    self.p.mb_w,
                    self.p.mb_h,
                    1,
                    false,
                    usize::MAX,
                    || (),
                    |_, x, y| db.filter_mb(x, y),
                    |_| (),
                );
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
                rec.finish(st);
            }
        };
        let slice = if self.rc.vbv || self.threads.is_none() {
            let slice = write_slice(&self.p, st, &hdr);
            // Everything that will be in the packet: escapes, start code, parameter sets.
            let key = hdr.idr || self.recovery(job.inp.display).is_some();
            let sei = if self.p.hrd != Hrd::None { 48 } else { 0 } + if self.p.refresh > 0 { 16 } else { 0 };
            let extra = if key { self.headers.len() } else { 0 } + if self.p.aud { 8 } else { 0 } + sei + 16;
            let bits = (slice.0.len() + crate::bits::escapes(&slice.0) + extra) as u64 * 8;
            if let Some(rows) = &job.rows {
                self.rc.learn_unit(job.slice_type, rows.units(), bits);
            }
            if retry && self.rc.overflows(bits) && job.bare < MOST_BARE {
                return Err(self.rc.retry_step(bits));
            }
            post(self.threads.as_deref());
            Some(slice)
        } else if let Some(stage) = &self.stage {
            let (p, st2) = (self.p.clone(), st.clone());
            stage.submit(move || write_slice(&p, &st2, &hdr));
            post(self.threads.as_deref());
            None
        } else {
            let pool = self.threads.as_deref().unwrap();
            let (slice, _) = pool.join(|| write_slice(&self.p, st, &hdr), || post(Some(pool)));
            Some(slice)
        };
        if let Some(t) = &mut self.times {
            t[3] += t0.elapsed();
        }
        Ok(slice)
    }

    /// How many more pictures a refresh that starts with picture `display` takes.
    fn recovery(&self, display: i64) -> Option<u32> {
        let starts = self.p.refresh > 0 && self.refresh.1 == display && display != self.last_idr_display;
        starts.then(|| self.p.refresh_len() as u32 - 1)
    }

    /// Store the reconstruction and queue the packet of a coded picture.
    fn complete(&mut self, job: Job, slice: Option<Coded>) -> Result<()> {
        self.look(&job)?;
        self.store(&job)?;
        self.pending.back_mut().expect("just stored").slice = slice;
        self.recycle(job);
        if self.stage.is_none() {
            self.finish_one()?;
        }
        Ok(())
    }

    /// The finished reconstruction, for those that want to see it.
    fn look(&mut self, job: &Job) -> Result<()> {
        if self.dump.is_none() && self.verifier.is_none() {
            return Ok(());
        }
        let (w, h) = (self.p.width, self.p.height);
        let (cw, ch) = self.p.chroma_size();
        let mut yuv = Vec::with_capacity((w * h + 2 * cw * ch) * BYTES);
        job.rec.luma[0].store(&mut yuv, w, h);
        job.rec.u.store(&mut yuv, cw, ch);
        job.rec.v.store(&mut yuv, cw, ch);
        if let Some(f) = &mut self.dump {
            f.seek(SeekFrom::Start(job.inp.display as u64 * yuv.len() as u64))?;
            f.write_all(&yuv)?;
        }
        if let Some(v) = &mut self.verifier {
            v.recon.insert(job.inp.display, yuv);
        }
        Ok(())
    }

    /// What nobody needs of a picture that is coded is there for the next one.
    fn recycle(&mut self, job: Job) {
        self.weighted.extend(job.weighted.into_iter().flatten());
        self.free_qp.push(job.qp_mb);
        self.pics.push(job.inp.pic);
        self.retired.extend(job.inp.low);
        if !job.is_ref {
            self.gone.push(job.rec);
        }
    }

    /// Keep a reference picture for those after it, and queue the packet of the picture.
    fn store(&mut self, job: &Job) -> Result<()> {
        if job.is_ref {
            if job.slice_type != SLICE_B && !job.idr {
                // As the slice header says.
                let (b, others) = self.dpb.drain(..).partition(|r| r.is_b);
                self.dpb = others;
                self.gone.extend::<Vec<_>>(b);
            }
            self.dpb.push(job.rec.clone());
            while self.dpb.len() > headers::dpb_frames(&self.p) as usize {
                let old = self.dpb.remove(0);
                self.gone.push(old);
            }
            self.frame_num = (self.frame_num + 1) & ((1 << self.p.log2_max_frame_num()) - 1);
        }
        if job.idr {
            self.idr_pic_id = (self.idr_pic_id + 1) & 0xffff;
        }

        // ---- timestamps
        let delay = headers::reorder_frames(&self.p) as u64;
        let first = *self.first_pts.get_or_insert(job.inp.pts);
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
            self.pts_fifo.pop_front().unwrap_or(job.inp.pts)
        };
        self.packets_out += 1;
        self.pending.push_back(Pending {
            coded: job.coded,
            slice: None,
            flight: None,
            st: job.st.clone(),
            slice_type: job.slice_type,
            idr: job.idr,
            is_ref: job.is_ref,
            recovery: if job.idr { None } else { self.recovery(job.inp.display) },
            display: job.inp.display,
            qp: job.hdr.qp,
            avg_qp: job.avg_qp,
            base_qp: job.base_qp,
            cost: job.cost,
            stats: job.stats,
            pts: job.inp.pts,
            dts: dts.min(job.inp.pts),
            duration: job.inp.duration,
        });
        Ok(())
    }

    /// Turn the oldest pending picture into a packet; waits for its slice.
    fn finish_one(&mut self) -> Result<()> {
        let Some(mut f) = self.pending.pop_front() else { return Ok(()) };
        if let Some(flight) = f.flight.take() {
            let flow = self.flow.as_ref().expect("flights need a flow");
            flow.wait(&|| flight.done());
            flow.retire();
            f.slice = flight.slice.lock().unwrap_or_else(|e| e.into_inner()).take();
            let nmb = self.p.mb_w * self.p.mb_h;
            f.avg_qp = flight.qp_sum.load(Ordering::Acquire) as f64 / nmb as f64 - QP_BD as f64;
            f.stats = [0, 1, 2].map(|i| flight.stats[i].load(Ordering::Acquire));
            self.look(&flight.job)?;
            self.landed.push(flight);
            let mut k = 0;
            while k < self.landed.len() {
                if Arc::strong_count(&self.landed[k]) > 1 {
                    k += 1;
                } else if let Ok(flight) = Arc::try_unwrap(self.landed.swap_remove(k)) {
                    self.recycle(flight.job);
                }
            }
        }
        let (rbsp, states) = match f.slice.take() {
            Some(s) => s,
            None => self.stage.as_mut().expect("a slice is only missing with an entropy stage").collect(),
        };
        let mut hist = [0u32; 8];
        if self.print_stats {
            for i in 0..self.p.mb_w * self.p.mb_h {
                let md = f.st.mb.at(i);
                hist[if md.class == INTER {
                    3 + md.part.min(3) as usize
                } else {
                    [0, 1, 2, 0, 7, 7][md.class as usize]
                }] += 1;
            }
        }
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
                hist[0],
                hist[1],
                hist[2],
                hist[3],
                hist[4],
                hist[5],
                hist[6],
                hist[7]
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
        let key = f.idr || f.recovery.is_some();
        if key && annexb {
            data.extend_from_slice(&self.headers);
        }
        let mut sei = Sei { recovery: f.recovery, ..Default::default() };
        if self.p.hrd != Hrd::None {
            // Two ticks are a picture. Output waits for the pictures that are coded early.
            let removal = 2 * (f.coded - self.buffering) as u32;
            let output = 2 * (f.display + headers::reorder_frames(&self.p) as i64 - f.coded as i64).max(0) as u32;
            sei.timing = Some([removal, output]);
            if key {
                sei.buffering = Some(self.rc.delays());
                self.buffering = f.coded;
            }
        }
        if let Some(rbsp) = headers::sei(&sei) {
            let first = data.is_empty();
            write_nal(&mut data, annexb, first, 0, 6, &rbsp);
        }
        let ref_idc = match f.slice_type {
            SLICE_I => 3,
            SLICE_P => 2,
            _ => f.is_ref as u8,
        };
        let first_nal = data.is_empty();
        write_nal(&mut data, annexb, first_nal, ref_idc, if f.idr { 5 } else { 1 }, &rbsp);
        let bits = data.len() as u64 * 8;
        // Filler data: start code or length, header and trailing bits count.
        let filler = self.rc.filler(bits).div_ceil(8) as usize;
        if filler > 0 {
            let mut rbsp = vec![0xff; filler.saturating_sub(if annexb { 5 } else { 6 })];
            rbsp.push(0x80);
            write_nal(&mut data, annexb, false, 0, 12, &rbsp);
        }
        let filler = data.len() as u64 * 8 - bits;
        let mut pkt = Packet::new(0, data);
        pkt.pts = Some(f.pts);
        pkt.dts = Some(f.dts);
        pkt.duration = f.duration;
        pkt.time_base = self.p.time_base;
        pkt.key = key;
        self.rc.update(f.slice_type, bits, filler, f.base_qp, f.cost, f.display);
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
                        let pos = got.iter().zip(&want).position(|(a, b)| a != b).unwrap_or(0) / BYTES;
                        let (plane, x, y) = if pos < w * h {
                            (0, pos % w, pos / w)
                        } else {
                            let (cw, ch) = self.p.chroma_size();
                            let q = (pos - w * h) % (cw * ch);
                            (1 + (pos - w * h) / (cw * ch), q % cw, q / cw)
                        };
                        return Err(Error::invalid(format!(
                            "libfffh264 verify: frame {n} differs from the encoder's reconstruction: plane {plane} at ({x}, {y}), macroblock ({}, {}): decoded {} vs encoder {}",
                            if plane == 0 { x / 16 } else { x / self.p.mb_cw },
                            if plane == 0 { y / 16 } else { y / self.p.mb_ch },
                            got[pos * BYTES],
                            want[pos * BYTES]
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
        // Hints of another picture size are of no use, unless the picture is the source's
        // scaled down and that is to be tried.
        let guide = v.hints.as_ref().filter(|h| {
            let n = h.mb_w * h.mb_h;
            let same = (h.mb_w, h.mb_h) == (self.p.mb_w, self.p.mb_h);
            let smaller = h.mb_w >= self.p.mb_w && h.mb_h >= self.p.mb_h;
            self.p.guided != 0
                && (same || smaller && self.p.guided & crate::config::GUIDE_SCALED != 0)
                && n > 0
                && h.mb_type.len() == n
                && h.id >= 0
                && (0..2).all(|l| h.mv[l].len() == 4 * n && h.ref_id[l].len() == 4 * n)
        });
        let mut r = self.enqueue(pic, pts, duration, guide.cloned());
        // Do not keep the picture that is in the entropy stage until the next one comes.
        while self.p.zerolatency && r.is_ok() && !self.pending.is_empty() {
            r = self.finish_one();
        }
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
            while self.deciding > 0 {
                self.decided()?;
            }
            self.encode_ready(true)?;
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
            crate::prof::report();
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
        // With more bits: something in the lowest ones.
        let more = |(i, &v): (usize, &u8)| (((v as u32) << MORE) + (i as u32 * 7 >> 2) % (1 << MORE)) as Px;
        let buf: Vec<u8> = buf.iter().enumerate().flat_map(|p| more(p).to_le_bytes()).collect();
        let mut f = VideoFrame::from_packed_bytes(FORMAT, w, h, &buf).unwrap();
        f.pts = Some(n as i64);
        f.time_base = Rational::new(1, 25);
        f
    }

    fn config(w: usize, h: usize, opts: &[(&str, &str)]) -> EncoderConfig {
        let mut params = CodecParameters::video(CodecId::H264, w, h, FORMAT);
        params.frame_rate = Rational::new(25, 1);
        let mut cfg = EncoderConfig::new(params, Rational::new(1, 25));
        for (k, v) in opts {
            if *k == "b" {
                cfg.params.bit_rate = v.parse().unwrap();
            } else if DEPTH > 8 && *k == "profile" && v.len() < 5 {
                // The tools of these 8-bit profiles.
                cfg.options.set("8x8dct", ["0", "1"][(*v == "high") as usize]);
            } else if DEPTH > 8 && *k == "profile" && *v == "baseline" {
                cfg.options.set("8x8dct", "0");
                cfg.options.set("coder", "cavlc");
            } else {
                cfg.options.set(*k, *v);
            }
        }
        cfg
    }

    /// Encode `n` pictures; returns the stream and the packets' (pts, dts, key).
    fn encode(w: usize, h: usize, n: usize, opts: &[(&str, &str)]) -> (Vec<u8>, Vec<(i64, i64, bool)>) {
        encode_pictures(w, h, (0..n).map(|i| picture(w, h, i)), opts)
    }

    fn encode_pictures(
        w: usize,
        h: usize,
        pictures: impl Iterator<Item = VideoFrame>,
        opts: &[(&str, &str)],
    ) -> (Vec<u8>, Vec<(i64, i64, bool)>) {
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
        for picture in pictures {
            enc.send_frame(&Frame::Video(picture)).unwrap_or_else(|e| panic!("{opts:?}: {e}"));
            drain(&mut enc);
        }
        enc.flush().unwrap_or_else(|e| panic!("{opts:?}: {e}"));
        drain(&mut enc);
        (out, meta)
    }

    /// The last picture of `n` with the luma samples `f(x, y, picture)`, source and reconstruction.
    fn last_luma(n: usize, f: impl Fn(usize, usize, usize) -> usize, crf: &str) -> Vec<[i32; 2]> {
        let (w, h) = (160, 96);
        let source = |n: usize| {
            let luma = (0..w * h).map(|i| (f(i % w, i / w, n) as Px) << MORE);
            let data: Vec<u8> = luma.chain((0..w * h / 2).map(|_| MID)).flat_map(|v| v.to_le_bytes()).collect();
            let mut v = VideoFrame::from_packed_bytes(FORMAT, w, h, &data).unwrap();
            (v.pts, v.time_base) = (Some(n as i64), Rational::new(1, 25));
            (v, data)
        };
        let name = format!("fffh264-last-{DEPTH}-{}-{crf}-{}.yuv", std::process::id(), f(w - 1, 0, 0));
        let path = std::env::temp_dir().join(name);
        let opts = [("crf", crf), ("threads", "1"), ("dump_recon", path.to_str().unwrap())];
        encode_pictures(w, h, (0..n).map(|i| source(i).0), &opts);
        let data = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let (a, at) = (source(n - 1).1, data.len() / n * (n - 1));
        let sample = |d: &[u8], i: usize| (0..BYTES).map(|k| (d[i * BYTES + k] as i32) << (8 * k)).sum::<i32>() >> MORE;
        (0..w * h).map(|i| [sample(&a, i), sample(&data[at..], i)]).collect()
    }

    /// The deblocking filter takes a hard edge three samples in front of an intra macroblock's
    /// boundary apart, and did so again with every picture that coded it anew.
    #[test]
    fn hard_edges_near_a_boundary_survive() {
        for crf in ["20", "24"] {
            let picture = last_luma(13, |x, _, _| if x < 77 { 16 } else { 235 }, crf);
            let most = picture.iter().map(|[a, b]| (a - b).abs()).max().unwrap();
            assert!(most <= 12, "crf {crf}: {most} levels off");
        }
    }

    /// The errors of one level that a gradient leaves as it moves do not add up.
    #[test]
    fn a_moving_gradient_does_not_drift() {
        let picture = last_luma(24, |x, y, n| 60 + (x + 2 * y + 2 * n) / 11, "24");
        let sum: i32 = picture.iter().map(|[a, b]| (a - b) * (a - b)).sum();
        let mse = sum as f64 / picture.len() as f64;
        assert!(mse < 1.0, "{mse}");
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
            &[("preset", "slow"), ("crf", "24"), ("subq", "0")],
            &[("preset", "slow"), ("qp", "45")],
            &[("preset", "veryslow"), ("crf", "27"), ("threads", "3")],
            &[("preset", "medium"), ("profile", "baseline"), ("crf", "25")],
            &[("preset", "medium"), ("profile", "main"), ("crf", "25")],
            &[("preset", "medium"), ("tune", "zerolatency"), ("crf", "25")],
            &[("preset", "medium"), ("b", "150000"), ("maxrate", "150000"), ("bufsize", "80000"), ("nal-hrd", "cbr")],
            &[("preset", "medium"), ("intra-refresh", "1"), ("g", "5"), ("refs", "4"), ("crf", "25")],
            &[("preset", "ultrafast"), ("intra-refresh", "1"), ("g", "4"), ("crf", "25")],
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

    /// The pictures of a stream of ours with these options as the decoder gives them out,
    /// with hints.
    fn decoded_with_hints(w: usize, h: usize, n: usize, opts: &[(&str, &str)]) -> Vec<VideoFrame> {
        use fffmpeg_core::Decoder;
        // The source stream, one packet per picture.
        let mut enc = H264Encoder::new(&config(w, h, opts)).unwrap();
        let mut dec = fffmpeg_h264::H264Decoder::with_threads(&CodecParameters::new(CodecId::H264), 1).unwrap();
        dec.set_hints(true);
        let mut frames = Vec::new();
        let mut pump = |enc: &mut H264Encoder, dec: &mut fffmpeg_h264::H264Decoder| {
            while let Ok(p) = enc.receive_packet() {
                dec.send_packet(&p).unwrap();
                while let Ok(Frame::Video(f)) = dec.receive_frame() {
                    frames.push(f);
                }
            }
        };
        for i in 0..n {
            enc.send_frame(&Frame::Video(picture(w, h, i))).unwrap();
            pump(&mut enc, &mut dec);
        }
        enc.flush().unwrap();
        pump(&mut enc, &mut dec);
        dec.flush().unwrap();
        while let Ok(Frame::Video(f)) = dec.receive_frame() {
            frames.push(f);
        }
        assert_eq!(frames.len(), n);
        for (i, f) in frames.iter_mut().enumerate() {
            f.pts = Some(i as i64);
            f.time_base = Rational::new(1, 25);
        }
        frames
    }

    /// Pictures that come from the decoder with the decisions of their stream
    /// ([`fffmpeg_core::hints`]): without `guided` they change nothing, with it the stream is
    /// another one that the decoder reproduces as well, and hints of another picture size are
    /// passed over.
    #[test]
    fn guided_by_the_source_stream() {
        let (w, h, n) = (96, 80, 16);
        let frames = decoded_with_hints(w, h, n, &[("preset", "medium"), ("crf", "24"), ("refs", "3")]);
        for f in &frames {
            let g = f.hints.as_ref().expect("the decoder was asked for hints");
            assert_eq!((g.mb_w, g.mb_h, g.mb_type.len()), (6, 5, 30));
            assert!(g.pict_type != 0);
            assert!(g.qp.is_some_and(|q| (10.0..45.0).contains(&q)), "mean quantiser {:?}", g.qp);
        }
        assert!(
            frames.iter().any(|f| f.hints.as_ref().unwrap().ref_id[0].iter().any(|&r| r >= 0)),
            "some macroblock is predicted from another picture"
        );
        let bare = || {
            frames.iter().map(|f| {
                let mut f = f.clone();
                f.hints = None;
                f
            })
        };
        for preset in ["veryfast", "medium", "slow"] {
            let base = [("preset", preset), ("crf", "26"), ("verify", "1")];
            let plain = encode_pictures(w, h, bare(), &base).0;
            // Not asked for: the hints are not looked at.
            assert!(encode_pictures(w, h, frames.iter().cloned(), &base).0 == plain, "{preset}: hints without guided");
            let mut differs = false;
            for guided in ["1", "3", "67", "127", "auto"] {
                let mut o = base.to_vec();
                o.push(("guided", guided));
                let (data, meta) = encode_pictures(w, h, frames.iter().cloned(), &o);
                assert_eq!(meta.len(), n, "{preset} guided {guided}");
                differs |= data != plain;
                // Asked for, and there are none.
                assert!(encode_pictures(w, h, bare(), &o).0 == plain, "{preset}: guided without hints");
            }
            assert!(differs, "{preset}: guidance does something");
            let mut o = base.to_vec();
            o.push(("guided", "off"));
            assert!(encode_pictures(w, h, frames.iter().cloned(), &o).0 == plain, "{preset}: guided off");
            // Hints of pictures of another size.
            let odd = frames.iter().map(|f| {
                let mut f = f.clone();
                let mut g = (**f.hints.as_ref().unwrap()).clone();
                g.mb_w += 1;
                f.hints = Some(Arc::new(g));
                f
            });
            let mut o = base.to_vec();
            o.push(("guided", "127"));
            assert!(encode_pictures(w, h, odd, &o).0 == plain, "{preset}: hints of another size");
        }
    }

    /// `-guided auto` takes the picture types of a coarse source, not those of a fine one: a
    /// source of P pictures only costs more than our own structure.
    #[test]
    fn guided_types_have_to_pay() {
        let (w, h, n) = (96, 80, 24);
        let in_order = |source: &str, crf: &str, guided: &str| {
            let frames = decoded_with_hints(w, h, n, &[("bf", "0"), ("crf", source)]);
            let meta = encode_pictures(w, h, frames.into_iter(), &[("crf", crf), ("guided", guided)]).1;
            meta.windows(2).all(|p| p[1].0 > p[0].0)
        };
        assert!(!in_order("44", "14", "off"), "B pictures of our own");
        assert!(in_order("44", "14", "auto"), "a coarse source is followed");
        assert!(!in_order("14", "34", "auto"), "a fine one is not");
    }

    /// Fades to black and white and back, coded with explicit weights: the decoder agrees
    /// with the reconstruction, and the pictures take fewer bits than without.
    #[test]
    fn fades_are_weighted() {
        let (w, h, n) = (112, 80, 24);
        let fade = |i: usize| {
            let mut v = picture(w, h, i);
            let k = (i % 12) as i32;
            let (gain, end) = (64 - 5 * k, if i / 12 == 0 { 16 } else { 235 });
            for (pl, plane) in v.planes.iter_mut().enumerate() {
                let end = if pl == 0 { end } else { 128 } << MORE;
                let fade = |s: Px| (end + (((s as i32 - end) * gain) >> 6)).clamp(0, MAX) as Px;
                let samples = plane.data.as_chunks::<BYTES>().0;
                let data: Vec<u8> = samples.iter().flat_map(|&s| fade(Px::from_le_bytes(s)).to_le_bytes()).collect();
                plane.data = data.into();
            }
            v
        };
        let cases: &[&[(&str, &str)]] = &[
            &[("preset", "superfast"), ("crf", "26")],
            &[("preset", "veryfast"), ("crf", "24"), ("coder", "cavlc")],
            &[("preset", "medium"), ("crf", "24")],
            &[("preset", "medium"), ("crf", "24"), ("profile", "main"), ("bf", "0"), ("threads", "3")],
            &[("preset", "slow"), ("crf", "30"), ("subq", "0")],
            &[("preset", "medium"), ("b", "150000"), ("maxrate", "150000"), ("bufsize", "80000")],
        ];
        for opts in cases {
            let size = |weightp: &str| {
                let mut o = opts.to_vec();
                o.extend([("verify", "1"), ("sc_threshold", "0"), ("weightp", weightp)]);
                encode_pictures(w, h, (0..n).map(fade), &o).0.len()
            };
            let (with, without) = (size("1"), size("0"));
            // With a bit rate to meet the sizes say nothing, and with whole-sample vectors the
            // difference is lost in the noise of so few blocks: these check the decoding only.
            let sized = !opts.iter().any(|o| o.0 == "b" || o.0 == "subq");
            assert!(!sized || with < without, "{opts:?}: {with} bytes with weights, {without} without");
        }
    }

    #[test]
    fn zerolatency_has_no_delay() {
        for preset in crate::config::PRESETS.iter().copied() {
            for threads in ["1", "4"] {
                let opts = [("preset", preset), ("tune", "zerolatency"), ("threads", threads)];
                let mut enc = H264Encoder::new(&config(160, 96, &opts)).unwrap();
                for i in 0..6 {
                    enc.send_frame(&Frame::Video(picture(160, 96, i))).unwrap();
                    let p = enc.receive_packet().unwrap_or_else(|e| panic!("{opts:?}: picture {i} is held back: {e}"));
                    assert_eq!(p.pts, Some(i as i64), "{opts:?}");
                }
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
                    for v in f.planes[0].data.as_chunks_mut::<BYTES>().0 {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        let more = Px::from_le_bytes(*v).wrapping_add(((seed >> 27) << MORE) as Px);
                        *v = (more & MAX as Px).to_le_bytes();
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

    /// With `nal-hrd=cbr` the buffer of a decoder at a constant bitrate neither runs empty nor
    /// over, and the stream says what it needs.
    #[test]
    fn a_constant_bitrate_is_filled_up() {
        for (rate, size, extra) in [
            (320_000u32, 160_000u32, ("tune", "")),
            (4_000_000, 2_000_000, ("bf", "3")),
            (640_000, 40_000, ("tune", "zerolatency")),
        ] {
            let (r, b) = (rate.to_string(), size.to_string());
            let opts = [("b", &r[..]), ("maxrate", &r), ("bufsize", &b), ("nal-hrd", "cbr"), ("g", "12"), extra];
            let mut enc = H264Encoder::new(&config(96, 80, &opts)).unwrap();
            let (mut fill, mut n, mut filler) = (size as f64 * 0.9, 0, 0);
            for k in 0..=50 {
                if k < 50 {
                    enc.send_frame(&Frame::Video(picture(96, 80, k))).unwrap();
                } else {
                    enc.flush().unwrap();
                }
                while let Ok(p) = enc.receive_packet() {
                    let bits = p.data.len() as f64 * 8.0;
                    assert!(bits <= fill, "{opts:?}: picture {n} has {bits} bits, the buffer {fill}");
                    fill += rate as f64 / 25.0 - bits;
                    assert!(fill <= size as f64 + 0.5, "{opts:?}: the buffer runs over at picture {n}");
                    let nals: Vec<u8> = p.data.windows(4).filter(|w| w[..3] == [0, 0, 1]).map(|w| w[3] & 31).collect();
                    assert!(nals.contains(&6), "{opts:?}: no timing in picture {n}");
                    filler += nals.contains(&12) as u32;
                    n += 1;
                }
            }
            assert_eq!(n, 50);
            assert!(rate < 4_000_000 || filler > 20, "{filler} pictures with filler data");
        }
    }

    /// With a buffer for hardly more than a picture every picture has to have the right size.
    #[test]
    fn small_buffers_are_made_use_of() {
        let rate = [("b", "1000000"), ("maxrate", "1000000"), ("bufsize", "44000"), ("tune", "zerolatency")];
        for preset in ["ultrafast", "medium"] {
            let opts = [&rate[..], &[("preset", preset), ("intra-refresh", "1"), ("g", "25")]].concat();
            let sizes = sizes(100, &opts);
            assert!(sizes.iter().all(|&bits| bits <= 44000.0), "{opts:?}: {sizes:?}");
            let mean = sizes.iter().sum::<f64>() / sizes.len() as f64;
            assert!(mean > 0.75 * 40000.0, "{opts:?}: {mean} of 40000 bits per picture");
        }
    }

    #[test]
    fn supplemental_information_layout() {
        assert_eq!(headers::sei(&Sei::default()), None);
        let s = Sei { buffering: Some([90000, 1]), recovery: Some(4), timing: Some([6, 2]) };
        let want = [
            &[0u8, 9, 0x80, 0, 0xaf, 0xc8, 0, 0, 0, 0, 0xc0][..],
            &[1, 5, 0, 0, 0, 6, 2],
            &[6, 2, 0b0010_1100, 0b0100_0000],
            &[0x80],
        ];
        assert_eq!(headers::sei(&s).unwrap(), want.concat());
    }

    /// A decoder that starts at a recovery point has the right pictures when the refresh that
    /// starts there is through, whatever it lacked before.
    #[test]
    fn an_intra_refresh_heals_everything() {
        for (preset, refs) in [("ultrafast", "1"), ("veryfast", "3"), ("medium", "5"), ("slow", "2")] {
            let opts = [("preset", preset), ("refs", refs), ("crf", "24"), ("intra-refresh", "1"), ("g", "9")];
            let mut enc = H264Encoder::new(&config(128, 80, &opts)).unwrap();
            let mut packets = Vec::new();
            for k in 0..=45 {
                if k < 45 {
                    enc.send_frame(&Frame::Video(picture(128, 80, k))).unwrap();
                } else {
                    enc.flush().unwrap();
                }
                while let Ok(p) = enc.receive_packet() {
                    packets.push(p);
                }
            }
            let keys: Vec<usize> = (0..packets.len()).filter(|&i| packets[i].key).collect();
            assert_eq!(keys, [0, 9, 18, 27, 36], "{opts:?}");
            // Garbage in place of what was missed: the same stream decoded after another start.
            let decode = |from: usize| -> BTreeMap<i64, Vec<u8>> {
                let mut dec = fffmpeg_h264::H264Decoder::with_threads(enc.params(), 1).unwrap();
                let mut out = BTreeMap::new();
                let mut take = |dec: &mut fffmpeg_h264::H264Decoder| {
                    while let Ok(Frame::Video(f)) = dec.receive_frame() {
                        out.insert(f.pts.unwrap(), f.to_packed_bytes());
                    }
                };
                if from > 0 {
                    let mut other = H264Encoder::new(&config(128, 80, &opts)).unwrap();
                    for k in 0..from {
                        other.send_frame(&Frame::Video(picture(128, 80, 200 + 3 * k))).unwrap();
                    }
                    other.flush().unwrap();
                    while let Ok(mut p) = other.receive_packet() {
                        p.pts = p.pts.map(|t| t - 1000);
                        dec.send_packet(&p).unwrap();
                        take(&mut dec);
                    }
                }
                for p in &packets[from..] {
                    dec.send_packet(p).unwrap();
                    take(&mut dec);
                }
                dec.flush().unwrap();
                take(&mut dec);
                out
            };
            let all = decode(0);
            for from in [9, 18, 27] {
                let late = decode(from);
                for t in from as i64 + 7..45 {
                    assert!(all[&t] == late[&t], "{opts:?}: picture {t} is wrong after a start at {from}");
                }
                assert!(all[&(from as i64)] != late[&(from as i64)], "the start is not a key picture");
            }
        }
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
            // Not even the highest quantiser is enough here.
            &[("b", "40000"), ("maxrate", "40000"), ("bufsize", "2200"), ("tune", "zerolatency"), ("verify", "1")],
            &[("b", "40000"), ("maxrate", "40000"), ("bufsize", "2200"), ("preset", "ultrafast"), ("verify", "1")],
        ] {
            let num = |k: &str| opts.iter().find(|o| o.0 == k).map(|o| o.1.parse::<f64>().unwrap());
            let (rate, size) = (num("maxrate").unwrap(), num("bufsize").unwrap());
            let mut fill = 0.9 * size;
            for (i, bits) in sizes(200, opts).into_iter().enumerate() {
                assert!(bits <= fill, "{opts:?}: picture {i} has {bits} bits, the buffer {fill}");
                fill = (fill - bits + rate / 25.0).min(size);
            }
        }
    }

    #[test]
    fn gray_is_full_range_with_neutral_chroma() {
        let mut cfg = config(64, 48, &[("crf", "20"), ("verify", "1")]);
        cfg.params.pix_fmt = Some(GRAY);
        let mut enc = H264Encoder::new(&cfg).unwrap();
        assert!(enc.p.full_range);
        for _ in 0..3 {
            let ramp: Vec<u8> = (0..64 * 48).flat_map(|i| (((i % 64 * 4) as Px) << MORE).to_le_bytes()).collect();
            enc.send_frame(&Frame::Video(VideoFrame::from_packed_bytes(GRAY, 64, 48, &ramp).unwrap())).unwrap();
        }
        enc.flush().unwrap();
        let mut dec = fffmpeg_h264::H264Decoder::with_threads(&enc.params().clone(), 1).unwrap();
        dec.send_packet(&enc.receive_packet().unwrap()).unwrap();
        dec.flush().unwrap();
        let Frame::Video(v) = dec.receive_frame().unwrap() else { panic!("no picture") };
        for pl in &v.planes[1..] {
            assert!(pl.data.as_chunks::<BYTES>().0.iter().all(|&c| Px::from_le_bytes(c) == MID));
        }
    }

    #[test]
    fn bitrates_are_met() {
        let stats = std::env::temp_dir().join(format!("fffh264-stats-{DEPTH}-{}", std::process::id()));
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
            &[("qp", "1")],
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
            (&[("preset", "ultrafast"), ("crf", "23")], 0xd241_3120_387f_7409),
            (&[("preset", "superfast"), ("crf", "30")], 0x3fa8_5c83_b3e6_a519),
            (&[("preset", "veryfast"), ("crf", "26")], 0x47a0_b5a8_0b86_7f1c),
            (
                &[("preset", "medium"), ("b", "250000"), ("maxrate", "300000"), ("bufsize", "300000")],
                0x5a74_7cdf_f38d_1f57,
            ),
            (&[("preset", "veryslow"), ("crf", "22"), ("trellis", "1")], 0xd831_6a08_bb85_ce94),
            (&[("preset", "fast"), ("profile", "baseline"), ("qp", "28")], 0xc08f_23ca_de66_1d28),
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
        let deep = [
            0x725f_a452_03c2_b1eb,
            0x26b7_1707_ef81_cc23,
            0x9bde_a015_2e3f_cdf4,
            0xfec1_c530_4053_40c9,
            0x3095_9f57_8428_daf8,
            0xf27f_0e80_86fe_3f9b,
        ];
        let want: Vec<u64> = if DEPTH == 8 { cases.iter().map(|c| c.1).collect() } else { deep.to_vec() };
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
            // The quantiser of the rows follows the size of the picture.
            let live = |threads: &str| {
                let rate = [("b", "900000"), ("maxrate", "900000"), ("bufsize", "40000")];
                let more = [("preset", preset), ("tune", "zerolatency"), ("intra-refresh", "1"), ("threads", threads)];
                encode(160, 128, 10, &[&rate[..], &more[..]].concat()).0
            };
            assert!(live("1") == live("5"), "preset {preset}: threads change the stream at a constant bitrate");
        }
    }

    /// Pictures that are coded while their references are, high enough for that to happen: moving down, moving up
    /// faster than the usual reach, and fading.
    #[test]
    fn overlapping_pictures_are_right() {
        let (w, h) = (64, 720);
        let scene = |n: usize| {
            let mut f = picture(w, h, 0);
            let still = f.planes[0].data.clone();
            let stride = f.planes[0].stride;
            let by = if n < 12 { 4 * n } else { h - 40 * (n % 12) };
            for (y, row) in f.planes[0].data.chunks_mut(stride).enumerate() {
                row.copy_from_slice(&still[(y + by) % h * stride..][..stride]);
                if n >= 24 {
                    row.as_chunks_mut::<BYTES>().0.iter_mut().for_each(|v| {
                        let dark = Px::from_le_bytes(*v) as usize * (40 - n) / 16;
                        *v = (dark as Px).to_le_bytes();
                    });
                }
            }
            f.pts = Some(n as i64);
            f
        };
        for preset in ["ultrafast", "superfast", "veryfast"] {
            for more in [("bf", "3"), ("bf", "0"), ("refs", "3"), ("cabac", "0")] {
                // (`verify` compares with the decoder's pictures.)
                let run = |threads| {
                    let o = [("preset", preset), ("crf", "26"), ("threads", threads), ("verify", "1"), more];
                    encode_pictures(w, h, (0..36).map(scene), &o)
                };
                let one = run("1");
                for threads in ["3", "8"] {
                    assert!(one == run(threads), "{preset} {more:?}: {threads} threads change the stream");
                }
            }
        }
    }

    /// 4:2:2 and 4:4:4: the native decoder reproduces the reconstruction, whatever the number of
    /// threads.
    #[test]
    fn more_chroma() {
        let cases: &[&[(&str, &str)]] = &[
            &[("preset", "ultrafast"), ("crf", "23")],
            &[("preset", "superfast"), ("crf", "30")],
            &[("preset", "veryfast"), ("crf", "4")],
            &[("preset", "medium"), ("crf", "20")],
            &[("preset", "medium"), ("crf", "24"), ("coder", "cavlc")],
            &[("preset", "slower"), ("qp", "40")],
            &[("preset", "veryfast"), ("tune", "zerolatency"), ("intra-refresh", "1"), ("g", "8")],
        ];
        for (format, w, h) in [(FORMAT422, 178, 146), (FORMAT422, 178, 145), (FORMAT444, 175, 143)] {
            let cw = if format == FORMAT444 { w } else { w / 2 };
            let more = |n: usize| {
                let f = picture(w + 1 & !1, h + 1 & !1, n);
                let mut out = VideoFrame::new(format, w, h);
                for (pl, (d, s)) in out.planes.iter_mut().zip(&f.planes).enumerate() {
                    for y in 0..h {
                        // (rows and columns of chroma out of order: detail 4:2:0 could not hold)
                        let mix = |i: usize, n: usize| (i / 2 + (i & 1) * 3).min(n / 2 - 1);
                        let from = if pl == 0 { y } else { mix(y, h) };
                        for x in 0..if pl == 0 { w } else { cw } {
                            let at = if pl == 0 || format == FORMAT422 { x } else { mix(x, w) };
                            let px = &s.data[from * s.stride + at * BYTES..][..BYTES];
                            d.data[y * d.stride + x * BYTES..][..BYTES].copy_from_slice(px);
                        }
                    }
                }
                (out.pts, out.time_base) = (f.pts, f.time_base);
                out
            };
            for opts in cases {
                let run = |threads: &str| {
                    let mut o = opts.to_vec();
                    o.extend([("verify", "1"), ("threads", threads)]);
                    let mut cfg = config(w, h, &o);
                    cfg.params.pix_fmt = Some(format);
                    let mut enc = H264Encoder::new(&cfg).unwrap();
                    assert_eq!(enc.params().pix_fmt, Some(format));
                    let mut out = Vec::new();
                    for n in 0..12 {
                        enc.send_frame(&Frame::Video(more(n))).unwrap_or_else(|e| panic!("{format} {o:?}: {e}"));
                    }
                    enc.flush().unwrap_or_else(|e| panic!("{format} {o:?}: {e}"));
                    while let Ok(p) = enc.receive_packet() {
                        out.extend_from_slice(&p.data);
                    }
                    out
                };
                let one = run("1");
                assert!(!one.is_empty());
                assert!(one == run("4"), "{format} {opts:?}");
            }
            let mut cfg = config(w, h, &[]);
            cfg.params.pix_fmt = Some(format);
            cfg.options.set("profile", "high10");
            let e = H264Encoder::new(&cfg).err().expect("no such video in this profile").to_string();
            assert!(e.contains(if format == FORMAT444 { "high444" } else { "high422" }), "{e}");
        }
    }

    /// The lowest quantiser is lossless, in every format, whatever the number of threads.
    #[test]
    fn lossless() {
        for (format, w, h) in [(FORMAT, 98, 66), (FORMAT422, 98, 65), (FORMAT444, 97, 65)] {
            for preset in ["ultrafast", "superfast", "veryfast", "medium", "slower"] {
                for more in [&[][..], &[("coder", "cavlc")], &[("bf", "0"), ("refs", "3")]] {
                    let run = |threads: &str| {
                        let mut o = vec![("preset", preset), ("qp", "0"), ("threads", threads)];
                        o.extend(more);
                        let mut cfg = config(w, h, &o);
                        cfg.params.pix_fmt = Some(format);
                        let mut enc = H264Encoder::new(&cfg).unwrap();
                        assert_eq!(enc.params().profile, Some(244));
                        let mut sent = Vec::new();
                        for n in 0..6 {
                            let f = picture(w + 1 & !1, h + 1 & !1, n);
                            let mut out = VideoFrame::new(format, w, h);
                            for (d, s) in out.planes.iter_mut().zip(&f.planes) {
                                let row = d.stride.min(s.stride);
                                let rows = s.data.len() / s.stride;
                                for (y, d) in d.data.chunks_mut(d.stride).enumerate() {
                                    let s = &s.data[y % rows * s.stride..][..s.stride];
                                    // (Chroma that is wider than 4:2:0 repeats itself.)
                                    for (x, v) in d.iter_mut().enumerate() {
                                        *v = s[x % row.max(1) % s.len()];
                                    }
                                }
                            }
                            (out.pts, out.time_base) = (f.pts, f.time_base);
                            sent.push(out.to_packed_bytes());
                            enc.send_frame(&Frame::Video(out)).unwrap();
                        }
                        enc.flush().unwrap();
                        let mut dec = fffmpeg_h264::H264Decoder::new(enc.params()).unwrap();
                        let (mut stream, mut got) = (Vec::new(), Vec::new());
                        while let Ok(p) = enc.receive_packet() {
                            stream.extend_from_slice(&p.data);
                            dec.send_packet(&p).unwrap();
                        }
                        dec.flush().unwrap();
                        while let Ok(Frame::Video(f)) = dec.receive_frame() {
                            got.push(f.to_packed_bytes());
                        }
                        assert!(got == sent, "{format} {o:?}");
                        stream
                    };
                    assert!(run("1") == run("4"), "{format} {preset} {more:?}");
                }
            }
        }
        let e =
            H264Encoder::new(&config(64, 48, &[("qp", "0"), ("profile", if DEPTH > 8 { "high10" } else { "high" })]))
                .err()
                .unwrap()
                .to_string();
        assert!(e.contains("lossless"), "{e}");
        // CRF 0 is lossless with 8 bits, as with libx264.
        let p = Params::from_config(&config(64, 48, &[("crf", "0")])).unwrap();
        assert_eq!(p.lossless, DEPTH == 8);
    }

    #[test]
    fn unsupported_input_is_rejected_with_a_reason() {
        let mut cfg = config(64, 48, &[]);
        cfg.params.pix_fmt = Some(PixelFormat::Yuv411p);
        let e = H264Encoder::new(&cfg).err().expect("4:1:1 must be rejected").to_string();
        assert!(e.contains("yuv420p"), "{e}");
        let e = H264Encoder::new(&config(63, 48, &[])).err().expect("odd width must be rejected").to_string();
        assert!(e.contains("even"), "{e}");
        if DEPTH > 8 {
            for profile in ["high", "main", "baseline"] {
                let mut cfg = config(64, 48, &[]);
                cfg.options.set("profile", profile);
                let e = H264Encoder::new(&cfg).err().expect("no such profile with 10 bits").to_string();
                assert!(e.contains("high10"), "{e}");
            }
        }
        let e = H264Encoder::new(&config(64, 48, &[("preset", "ludicrous")])).err().unwrap().to_string();
        assert!(e.contains("ultrafast"), "{e}");
        let e = H264Encoder::new(&config(64, 48, &[("profile", "cavlc444")])).err().unwrap().to_string();
        assert!(e.contains("baseline"), "{e}");
        // A frame that does not match the opened size.
        let mut enc = H264Encoder::new(&config(64, 48, &[])).unwrap();
        assert!(enc.send_frame(&Frame::Video(picture(32, 32, 0))).is_err());
    }

    #[test]
    fn profile_constraints_are_applied() {
        if DEPTH > 8 {
            let p = Params::from_config(&config(64, 48, &[("preset", "ultrafast")])).unwrap();
            assert_eq!((p.profile.idc(), p.depth, p.qmin), (110, 10, -12));
            return;
        }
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
        assert_eq!(q.rc, RateControl::Cqp(30 - QP_BD), "the parameter string wins over -crf");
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
