//! Slice data: turns the macroblock records of a picture into one slice NAL payload.
use crate::bits::BitWriter;
use crate::cabac::{BinSink, CabacEncoder};
use crate::config::Params;
use crate::headers::{slice_header, SliceHeader};
use crate::mbenc::SLICE_I;
use crate::state::*;
use crate::syntax::{write_mb_cabac, write_mb_cavlc, CabacMbState, SliceEnv};

/// Resolve the QP the decoder associates with every macroblock: a macroblock without
/// `mb_qp_delta` inherits the QP of the one before it. Returns the sum of the
/// effective QPs. All of them count from 0, `slice_qp` too.
pub fn resolve_qp(st: &MbState, slice_qp: i32) -> u64 {
    let mut prev = slice_qp as u8;
    (0..st.g.mb_h).map(|mby| resolve_row(st, mby, &mut prev)).sum()
}

/// [`resolve_qp`] for one row. `prev` is the QP of the macroblock before the row, and after the
/// call that of its last one.
pub fn resolve_row(st: &MbState, mby: usize, prev: &mut u8) -> u64 {
    let g = st.g;
    let mut sum = 0u64;
    for mbx in 0..g.mb_w {
        let md = st.mb.at(mby * g.mb_w + mbx);
        if md.has_qp_delta() {
            *prev = md.qp;
        }
        st.qp.set(g.mb(mbx, mby), *prev);
        sum += *prev as u64;
    }
    sum
}

#[inline(always)]
fn wrap_dqp(d: i32, qps: i32) -> i32 {
    (d + qps / 2).rem_euclid(qps) - qps / 2
}

/// Write the slice (header and data) as an RBSP. [`resolve_qp`] must have run.
pub fn write_slice(p: &Params, st: &MbState, h: &SliceHeader, cabac: &mut CabacEncoder) -> Vec<u8> {
    let g = st.g;
    let env = SliceEnv { slice_type: h.slice_type, num_ref: h.num_ref, full: p.full(), t8x8: p.t8x8 };
    let mut w = BitWriter::with_capacity(g.mb_w * g.mb_h * 16 + 64);
    slice_header(&mut w, p, h);
    let qps = 52 + p.qp_bd();
    let mut prev_qp = h.qp + p.qp_bd();
    if p.cabac {
        w.flush();
        let variant = if h.slice_type == SLICE_I { 0 } else { 1 + h.cabac_init_idc as usize };
        cabac.start(w.buf, variant, h.qp);
        let mut cs = CabacMbState::default();
        let last = g.mb_w * g.mb_h - 1;
        for mby in 0..g.mb_h {
            for mbx in 0..g.mb_w {
                let i = mby * g.mb_w + mbx;
                let md = st.mb.at(i);
                let eff = st.qp.get(g.mb(mbx, mby)) as i32;
                write_mb_cabac(cabac, st, md, mbx, mby, &env, wrap_dqp(eff - prev_qp, qps), &mut cs);
                prev_qp = eff;
                cabac.terminate((i == last) as u32);
            }
        }
        cabac.finish()
    } else {
        let mut skip_run = 0u32;
        for mby in 0..g.mb_h {
            for mbx in 0..g.mb_w {
                let md = st.mb.at(mby * g.mb_w + mbx);
                if md.class == SKIP {
                    skip_run += 1;
                    continue;
                }
                if h.slice_type != SLICE_I {
                    w.ue(skip_run);
                    skip_run = 0;
                }
                let eff = st.qp.get(g.mb(mbx, mby)) as i32;
                write_mb_cavlc(&mut w, st, md, mbx, mby, &env, wrap_dqp(eff - prev_qp, qps));
                prev_qp = eff;
            }
        }
        if skip_run > 0 {
            w.ue(skip_run);
        }
        w.trailing();
        w.into_bytes()
    }
}
