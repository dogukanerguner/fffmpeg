//! Rate control: constant QP, constant rate factor, average bitrate, and a VBV
//! (leaky bucket) constraint on top of the latter two.
use crate::config::{Params, RateControl};
use crate::mbenc::{SLICE_B, SLICE_I};

#[inline]
pub fn qp2qscale(qp: f64) -> f64 {
    0.85 * crate::fmath::exp2((qp - 12.0) / 6.0)
}

#[inline]
pub fn qscale2qp(q: f64) -> f64 {
    12.0 + 6.0 * crate::fmath::log2(q / 0.85)
}

/// CRF offset that puts the rate of macroblock tree encodes on the usual scale.
const CRF_TREE_OFFSET: f64 = 5.0;
/// Complexity (look-ahead cost per macroblock) at which CRF equals the QP.
const BASE_CPLX: f64 = 300.0;
/// Initial guess of `bits * qscale / cost` per picture type (P, B, I).
const PRED_INIT: [f64; 3] = [1.2, 0.8, 3.0];

pub struct RateCtl {
    mode: RateControl,
    fps: f64,
    mbs: f64,
    qcomp: f64,
    ip: f64,
    pb: f64,
    mbtree: bool,
    qmin: f64,
    qmax: f64,
    cplx_sum: f64,
    cplx_count: f64,
    last_rceq: f64,
    // ---- average bitrate
    bitrate: f64,
    cplxr_sum: f64,
    wanted_window: f64,
    total_bits: f64,
    wanted_bits: f64,
    started: bool,
    // ---- VBV
    pub vbv: bool,
    buf_size: f64,
    max_rate: f64,
    pub fill: f64,
    pred: [f64; 3],
    /// QP (before picture type offsets) of the last P picture.
    last_qp: f64,
}

impl RateCtl {
    pub fn new(p: &Params) -> RateCtl {
        let fps = p.fps.as_f64().max(1.0);
        let bitrate = match p.rc {
            RateControl::Abr(b) => b as f64,
            _ => 0.0,
        };
        let vbv = p.vbv_bufsize > 0 && p.vbv_maxrate > 0 && !matches!(p.rc, RateControl::Cqp(_));
        RateCtl {
            mode: p.rc,
            fps,
            mbs: (p.mb_w * p.mb_h) as f64,
            qcomp: p.qcomp as f64,
            ip: p.ip_factor as f64,
            pb: p.pb_factor as f64,
            mbtree: p.mbtree,
            qmin: p.qmin as f64,
            qmax: p.qmax as f64,
            cplx_sum: 0.0,
            cplx_count: 0.0,
            last_rceq: 1.0,
            bitrate,
            cplxr_sum: 0.0,
            wanted_window: 0.0,
            total_bits: 0.0,
            wanted_bits: 0.0,
            started: false,
            vbv,
            buf_size: p.vbv_bufsize as f64,
            max_rate: p.vbv_maxrate as f64,
            fill: p.vbv_bufsize as f64 * 0.9,
            pred: PRED_INIT,
            last_qp: 26.0,
        }
    }

    /// Uses look-ahead costs.
    pub fn needs_cost(&self) -> bool {
        match self.mode {
            RateControl::Cqp(_) => false,
            RateControl::Crf(_) => !self.mbtree || self.vbv,
            RateControl::Abr(_) => true,
        }
    }

    /// The size of a picture matters for the QP of the next one.
    pub fn needs_bits(&self) -> bool {
        self.vbv || matches!(self.mode, RateControl::Abr(_))
    }

    /// QP of the next picture (before adaptive offsets). `cost` is the look-ahead cost
    /// of the picture for its type.
    pub fn frame_qp(&mut self, slice_type: u8, cost: u64) -> f64 {
        let type_off = |s: &RateCtl| match slice_type {
            SLICE_I => -6.0 * crate::fmath::log2(s.ip),
            SLICE_B => 6.0 * crate::fmath::log2(s.pb),
            _ => 0.0,
        };
        let known = cost;
        let cost = cost.max(1) as f64;
        let mut qp = match self.mode {
            RateControl::Cqp(q) => return (q as f64 + type_off(self).round()).clamp(self.qmin, self.qmax),
            RateControl::Crf(crf) => {
                // Pictures shown for a shorter time than at 25 per second may be coarser.
                let rate = 6.0 * (1.0 - self.qcomp) * crate::fmath::log2(self.fps.clamp(10.0, 100.0) / 25.0);
                let crf = crf as f64 + rate;
                if self.mbtree {
                    crf + crate::knob("CRFO", CRF_TREE_OFFSET)
                } else if known == 0 {
                    crf
                } else if slice_type == SLICE_B {
                    self.last_qp
                } else {
                    let rceq = self.rceq(slice_type, cost);
                    qscale2qp(rceq * qp2qscale(crf) / crate::fmath::pow(BASE_CPLX, 1.0 - self.qcomp))
                }
            }
            RateControl::Abr(_) => {
                if slice_type == SLICE_B {
                    self.last_qp
                } else {
                    let rceq = self.rceq(slice_type, cost);
                    if !self.started {
                        // First picture: aim at the bits per picture with a typical
                        // inter cost of a third of the intra cost.
                        self.started = true;
                        let per_frame = self.bitrate / self.fps;
                        let q0 = (PRED_INIT[0] * cost * 0.35 / per_frame).max(0.1);
                        self.wanted_window = per_frame;
                        self.cplxr_sum = per_frame * q0 / rceq;
                    }
                    let mut q = rceq * self.cplxr_sum / self.wanted_window;
                    let buffer = 2.0 * self.bitrate;
                    let overflow = (1.0 + (self.total_bits - self.wanted_bits) / buffer).clamp(0.5, 2.0);
                    q *= overflow;
                    qscale2qp(q.max(0.01))
                }
            }
        };
        if slice_type != SLICE_B {
            self.last_qp = qp;
        }
        qp += type_off(self);
        if self.vbv {
            // Keep the predicted size inside what the buffer can give.
            let budget = self.fill * if slice_type == SLICE_I { 0.7 } else { 0.4 };
            let k = self.pred[slice_type as usize];
            let predicted = k * cost / qp2qscale(qp);
            if predicted > budget {
                qp = qscale2qp(k * cost / budget.max(1.0));
            }
        }
        qp.clamp(self.qmin, self.qmax)
    }

    fn rceq(&mut self, slice_type: u8, cost: f64) -> f64 {
        // Intra costs are on a different scale than inter costs: an I picture keeps
        // the running complexity.
        if slice_type != SLICE_I || self.cplx_count == 0.0 {
            let c = if slice_type == SLICE_I { cost * 0.35 } else { cost };
            self.cplx_sum = self.cplx_sum * 0.5 + c / self.mbs;
            self.cplx_count = self.cplx_count * 0.5 + 1.0;
        }
        self.last_rceq = crate::fmath::pow((self.cplx_sum / self.cplx_count).max(1.0), 1.0 - self.qcomp);
        self.last_rceq
    }

    /// Would a picture of `bits` underflow the buffer?
    pub fn overflows(&self, bits: u64) -> bool {
        self.vbv && bits as f64 > self.fill
    }

    /// QP increase for another attempt at a picture that came out at `bits`.
    pub fn retry_step(&self, bits: u64) -> f64 {
        (6.0 * crate::fmath::log2(bits as f64 / (self.fill * 0.8).max(1.0))).ceil().max(1.0)
    }

    /// Account for a coded picture. `qp` is its average QP.
    pub fn update(&mut self, slice_type: u8, bits: u64, qp: f64, cost: u64) {
        let bits = bits as f64;
        let q = qp2qscale(qp);
        if cost > 0 {
            let k = bits * q / cost as f64;
            let p = &mut self.pred[slice_type as usize];
            *p = *p * 0.5 + k * 0.5;
        }
        if let RateControl::Abr(_) = self.mode {
            let norm = match slice_type {
                SLICE_B => bits * q / (self.last_rceq * self.pb),
                SLICE_I => bits * q * self.ip / self.last_rceq,
                _ => bits * q / self.last_rceq,
            };
            // An I picture is far more expensive than the pictures it stands for.
            let w = if slice_type == SLICE_I { 0.25 } else { 1.0 };
            self.cplxr_sum += norm * w;
            self.wanted_window += self.bitrate / self.fps * w;
            self.total_bits += bits;
            self.wanted_bits += self.bitrate / self.fps;
        }
        if self.vbv {
            self.fill = (self.fill - bits).max(0.0);
            self.fill = (self.fill + self.max_rate / self.fps).min(self.buf_size);
        }
    }
}
