//! One picture: its blocks, the filters, and the slice.
use crate::bits::nal_unit;
use crate::cabac::{init_contexts, Coder, Contexts, Counter, Writer};
use crate::code::Order;
use crate::code::{Code, Grid, Info};
use crate::dsp::Px;
use crate::filter::{chroma_qp, Edges, Filter};
use crate::headers::{Slice, SliceType, Stream};
use crate::mvpred::{Lists, Past, MAX_REFS};
use crate::pic::{Planes, BORDER};
use crate::plan::Plan;
use crate::rate::Watch;
use crate::search::{Above, Effort, Searcher, Shot, Source};
use crate::syntax::{settle_qp, tree_block, Sao, Tools};
use std::sync::Arc;

/// A finished picture, which others may be predicted from.
pub struct Picture<P> {
    pub planes: Planes<P>,
    /// Luma half a sample to the right, below, and both; none where nothing refers to the picture.
    pub halves: Vec<crate::pic::Plane<P>>,
    pub info: Info,
    pub display: i64,
    pub poc: i32,
    pub intra: bool,
    /// POCs of its references.
    pub refs: [[i32; MAX_REFS]; 2],
}

impl<P: Px> Picture<P> {
    pub fn new(s: &Stream) -> Picture<P> {
        let (w, h) = s.coded();
        Picture {
            planes: Planes::new(w, h, s.planes(), s.sub(1), BORDER),
            halves: Vec::new(),
            info: Info::new(w, h),
            display: 0,
            poc: 0,
            intra: true,
            refs: [[0; MAX_REFS]; 2],
        }
    }
}

/// What is needed while a picture is coded, and not after.
pub struct Workshop<P> {
    rec: Planes<P>,
    above: Above<P>,
    edges: Edges,
    offsets: Grid<[Sao; 3]>,
    codes: Vec<Code>,
    /// Differences of quantisers by unit.
    deltas: Vec<Vec<i8>>,
}

impl<P: Px> Workshop<P> {
    pub fn new(s: &Stream) -> Workshop<P> {
        let (w, h) = s.coded();
        let ctb = 1usize << s.log2_ctb;
        let (cols, rows) = (w.div_ceil(ctb), h.div_ceil(ctb));
        // (filters read past the edge)
        let rec = Planes::new(w, h, s.planes(), s.sub(1), 32);
        Workshop {
            above: Above::new(&rec, rows),
            rec,
            edges: Edges::new(w, h),
            offsets: Grid::new(cols, rows, Default::default()),
            codes: (0..cols * rows).map(|_| Code::default()).collect(),
            deltas: vec![Vec::new(); cols * rows],
        }
    }
}

/// What the numbers of a picture are made of.
#[derive(Clone, Copy, Debug)]
pub struct Tune {
    /// lambda = `lambda[kind] * 2^((qp - 12) / 3)`, for intra pictures, anchors and the layers above.
    pub lambda: [f64; 5],
}

impl Default for Tune {
    fn default() -> Tune {
        Tune { lambda: [0.57, 0.57, 0.57, 0.57, 0.57] }
    }
}

/// What came out.
pub struct Coded {
    /// The NAL unit of the slice.
    pub unit: Vec<u8>,
    pub sse: [u64; 3],
    pub qp: f32,
}

/// Codes a picture. `refs`: the pictures of the lists in `slice`. `out` gets what decoders will have.
pub fn code<P: Px>(
    stream: &Stream,
    slice: &Slice,
    plan: &Plan,
    src: &Planes<P>,
    refs: &[Vec<Arc<Picture<P>>>; 2],
    shop: &mut Workshop<P>,
    out: &mut Picture<P>,
    effort: &Effort,
    tune: &Tune,
) -> Coded {
    let (w, h) = stream.coded();
    let b = slice.kind == SliceType::B;
    let tools = Tools {
        width: w,
        height: h,
        log2_ctb: stream.log2_ctb,
        log2_max_tb: stream.log2_ctb.min(5),
        depth_inter: stream.depth_inter,
        depth_intra: stream.depth_intra,
        amp: stream.amp,
        sign_hiding: stream.sign_hiding,
        transform_skip: stream.transform_skip,
        strong_smoothing: stream.strong_smoothing,
        adaptive_qp: stream.adaptive_qp,
        log2_qg: stream.log2_ctb - stream.qp_depth,
        inter: slice.kind != SliceType::I,
        b,
        refs: [slice.refs[0].len(), slice.refs[1].len()],
        max_merge: slice.max_merge,
        mvd_l1_zero: slice.mvd_l1_zero,
        chroma: stream.format != 0,
        depth: stream.depth,
        sao: if stream.sao { slice.sao } else { [false; 2] },
    };
    let pocs = [0, 1].map(|l| std::array::from_fn(|i| slice.refs[l].get(i).copied().unwrap_or(0)));
    (out.poc, out.refs, out.intra) = (slice.poc, pocs, !tools.inter);
    let past = (stream.temporal_mvp && slice.temporal_mvp && tools.inter).then(|| {
        let p = &refs[slice.collocated.0][slice.collocated.1];
        Past { motion: &p.info.motion, poc: p.poc, refs: p.refs }
    });
    let lists = Lists {
        poc: slice.poc,
        refs: pocs,
        count: tools.refs,
        b,
        past,
        past_list: slice.collocated.0,
        no_backward: slice.refs.iter().flatten().all(|p| *p <= slice.poc),
        max_merge: slice.max_merge,
        order: Order { w: w as i32, h: h as i32, log2_ctb: stream.log2_ctb },
    };
    let kind = if !tools.inter { 0 } else { 1 + (plan.layer as usize).min(3) };
    let lambda =
        tune.lambda[kind] * crate::fmath::exp2((plan.qp as f64 - 12.0) / 3.0) * 4f64.powi(stream.depth as i32 - 8);
    let sources = [0, 1].map(|l: usize| {
        let of = |i: usize| {
            let p = &refs[l][i];
            let known = plan.refs.iter().flatten().find(|r| r.display == p.display);
            let weight = slice.weights[l].get(i).copied().flatten().map(|g| {
                std::array::from_fn(|c| {
                    let up = stream.depth - 8;
                    (slice.weight_shift[(c > 0) as usize] as u32, g.scale[c] as i32, (g.offset[c] as i32) << up)
                })
            });
            Source {
                planes: &p.planes,
                halves: &p.halves,
                cells: &p.info.cells,
                intra: p.intra,
                weight,
                vectors: known.map_or(&[][..], |r| &r.vectors[..]),
            }
        };
        (0..refs[l].len()).map(of).collect::<Vec<_>>()
    });
    let chroma_offsets = [0, 1].map(|c| stream.chroma_qp[c] as i32 + slice.chroma_qp[c] as i32);
    let initial = init_contexts(slice.init_type(), slice.qp);
    let shot = Shot {
        t: tools,
        format: stream.format,
        chroma_qp: chroma_offsets,
        src,
        rec: &shop.rec,
        above: &shop.above,
        info: &out.info,
        lists,
        refs: sources,
        slice_qp: slice.qp,
        qp: plan.qp,
        offsets: &plan.offsets,
        lambda,
        effort: *effort,
    };
    let of_chroma = chroma_qp(stream.format, (slice.qp + chroma_offsets[0]).clamp(0, 57)) - slice.qp;
    let filter = Filter {
        tools: &tools,
        format: stream.format,
        info: &out.info,
        edges: &shop.edges,
        rec: &shop.rec,
        out: &out.planes,
        src,
        refs: pocs,
        beta: 2 * stream.deblock_offsets.0 as i32,
        tc: 2 * stream.deblock_offsets.1 as i32,
        chroma_qp: stream.chroma_qp.map(|v| v as i32),
        offsets: &shop.offsets,
        lambda: [lambda, lambda * crate::fmath::exp2(of_chroma as f64 / 3.0)],
        contexts: &initial,
    };
    let ctb = 1usize << stream.log2_ctb;
    let (cols, rows) = (shop.offsets.w, shop.offsets.h);
    let mut searcher = Searcher::new(&shot);
    // the contexts behind the second block of the row above
    let mut upper: Contexts = initial;
    let mut last_qp = slice.qp;
    let mut sum_qp = 0i64;
    // where a picture must keep to a size, its rows are counted
    let mut watch = plan.rows.clone().filter(|_| tools.adaptive_qp).map(Watch::new);
    let (without, mut counter) = (Tools { sao: [false; 2], ..tools }, Counter::new(&initial));
    for row in 0..rows {
        searcher.step = watch.as_mut().map_or(0, |w| w.next());
        let mut ctx = upper;
        searcher.last_qp = slice.qp;
        for col in 0..cols {
            searcher.tree_block(col * ctb, row * ctb, &ctx);
            ctx = searcher.ctx;
            if col == 1 || cols == 1 {
                upper = ctx;
            }
            std::mem::swap(&mut shop.codes[row * cols + col], &mut searcher.code);
        }
        for i in row * cols..(row + 1) * cols {
            settle_qp(&tools, &out.info, &shop.codes[i], &mut last_qp, &mut shop.deltas[i]);
            sum_qp += shop.codes[i].cus.iter().map(|c| (c.qp as i64) << (2 * c.log2 as i64 - 6)).sum::<i64>();
        }
        if let Some(w) = &mut watch {
            let mut bits = 0.0;
            for i in row * cols..(row + 1) * cols {
                counter.bits = 0;
                let (x, y) = (i % cols * ctb, row * ctb);
                tree_block(&mut counter, &without, &out.info, &shop.offsets, &shop.codes[i], &shop.deltas[i], x, y);
                bits += crate::search::bits_of(&counter);
            }
            w.coded(bits);
        }
        if stream.deblock {
            filter.deblock(row, &shop.codes[row * cols..(row + 1) * cols].iter().collect::<Vec<_>>());
        }
        if row > 0 {
            filter.offset(row - 1);
        }
    }
    filter.offset(rows - 1);
    let mut writer = Writer::new(slice.write(stream), initial);
    for i in 0..cols * rows {
        let (x, y) = (i % cols * ctb, i / cols * ctb);
        tree_block(&mut writer, &tools, &out.info, &shop.offsets, &shop.codes[i], &shop.deltas[i], x, y);
        writer.terminate(i + 1 == cols * rows);
    }
    let mut sse = [0; 3];
    for (c, p) in out.planes.planes.iter().enumerate() {
        let (sx, sy) = stream.sub(c);
        let (w, h) = (stream.width.div_ceil(1 << sx), stream.height.div_ceil(1 << sy));
        for y in 0..h {
            // SAFETY: the picture is finished, and nobody else has it yet.
            let (a, b) = unsafe { (p.row(0, y, w), src.planes[c].row(0, y, w)) };
            sse[c] += a.iter().zip(b).map(|(a, b)| (a.get() - b.get()).pow(2) as u64).sum::<u64>();
        }
        // SAFETY: as above.
        unsafe { p.extend(0, p.h) };
    }
    if plan.reference {
        out.halves = halves(&out.planes.planes[0], stream.depth);
    }
    let unit = nal_unit(slice.nal, 0, &writer.finish());
    Coded { unit, sse, qp: sum_qp as f32 / (w * h / 64) as f32 }
}

/// The samples between those of a plane with its border, for the search.
fn halves<P: Px>(p: &crate::pic::Plane<P>, depth: u32) -> Vec<crate::pic::Plane<P>> {
    // (filters read a few samples more)
    const MORE: i32 = BORDER as i32 - 8;
    let of = |part: (usize, usize)| {
        let out = crate::pic::Plane::new(p.w, p.h, BORDER);
        let (w, h) = (p.w as i32 + MORE, p.h as i32 + MORE);
        for y in (-MORE..h).step_by(64) {
            for x in (-MORE..w).step_by(64) {
                let (w, h) = ((w - x).min(64) as usize, (h - y).min(64) as usize);
                // SAFETY: inside the border of both.
                unsafe {
                    crate::dsp::mc(
                        p.beyond(x, y),
                        p.stride,
                        part,
                        false,
                        w,
                        h,
                        depth,
                        out.beyond(x, y) as *mut P,
                        p.stride,
                    )
                };
            }
        }
        out
    };
    [(2, 0), (0, 2), (2, 2)].map(of).into()
}
