//! `yadif` and `bwdif`: motion adaptive deinterlacers sharing one 3-frame driver.
//!
//! Frame flow (same as ffmpeg): the output for frame *n* needs frames *n-1*, *n*, *n+1*.
//! The first frame is its own predecessor, the last one its own successor (emitted at
//! EOF). Timestamps are expressed in a halved time base: `pts*2` for the first field
//! and `pts + next_pts` for the second one in the field-rate modes.
//!
//! Every output row depends only on input rows, so rows are processed in parallel
//! bands; the inner loops are branch-free integer code over equal-length slices so the
//! compiler vectorises them.
use crate::common::{band_rows, by_depth, check_known, like, opt_enum, par_bands, peak, planar, Sample, VideoFilter};
use fffmpeg_core::{Error, LinkInfo, Options, PixelFormat, Rational, Result, VideoFrame};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Yadif,
    Bwdif,
}

pub struct Deint {
    kind: Kind,
    /// yadif: bit 0 = one frame per field, bit 1 = skip the spatial interlacing check.
    /// bwdif: bit 0 only.
    mode: i64,
    /// -1 auto, 0 top field first, 1 bottom field first.
    parity: i64,
    prev: Option<VideoFrame>,
    cur: Option<VideoFrame>,
    next: Option<VideoFrame>,
    /// bwdif: the next first field opens the stream (it has no past: intra-only filter).
    field_end: bool,
    /// bwdif: the stream ended, the second field of the last frame has no future.
    at_eof: bool,
}

const MODES_YADIF: &[(&str, i64)] =
    &[("send_frame", 0), ("send_field", 1), ("send_frame_nospatial", 2), ("send_field_nospatial", 3)];
const MODES_BWDIF: &[(&str, i64)] = &[("send_frame", 0), ("send_field", 1)];
const PARITIES: &[(&str, i64)] = &[("tff", 0), ("bff", 1), ("auto", -1)];
const DEINTS: &[(&str, i64)] = &[("all", 0), ("interlaced", 1)];

impl Deint {
    pub fn new(kind: Kind, o: &Options) -> Result<Deint> {
        let name = if kind == Kind::Yadif { "yadif" } else { "bwdif" };
        check_known(name, o, &["mode", "parity", "deint"])?;
        let mode = match kind {
            Kind::Yadif => opt_enum(o, &["mode"], MODES_YADIF, 0)?,
            Kind::Bwdif => opt_enum(o, &["mode"], MODES_BWDIF, 1)?,
        };
        let parity = opt_enum(o, &["parity"], PARITIES, -1)?;
        // Frames carry no interlacing flag: `deint=interlaced` treats every frame as interlaced.
        opt_enum(o, &["deint"], DEINTS, 0)?;
        Ok(Deint { kind, mode, parity, prev: None, cur: None, next: None, field_end: false, at_eof: false })
    }

    fn emit(&mut self, out: &mut Vec<VideoFrame>) {
        let (Some(prev), Some(cur), Some(next)) = (&self.prev, &self.cur, &self.next) else {
            return;
        };
        // Auto parity: what the frame says, else top field first (ffmpeg's fallback).
        let tff = if self.parity == -1 { usize::from(cur.field != 2) } else { (self.parity ^ 1) as usize };
        let half_tb = Rational::new(cur.time_base.num, cur.time_base.den.saturating_mul(2));
        let fields = if self.mode & 1 != 0 { 2 } else { 1 };
        for second in 0..fields {
            let mut o = like(cur);
            o.field = 0;
            o.time_base = half_tb;
            o.duration = if fields == 2 { cur.duration } else { cur.duration.saturating_mul(2) };
            o.pts = if second == 0 {
                cur.pts.map(|p| p.saturating_mul(2))
            } else {
                match (cur.pts, next.pts) {
                    (Some(a), Some(b)) => Some(a.saturating_add(b)),
                    _ => None,
                }
            };
            let parity = tff ^ (1 - second);
            match self.kind {
                Kind::Yadif => {
                    by_depth!(cur.format, T => render_yadif::<T>(&mut o, prev, cur, next, parity, tff, self.mode & 2 != 0))
                }
                Kind::Bwdif => {
                    let intra = if second == 0 { self.field_end } else { self.at_eof };
                    by_depth!(cur.format, T => render_bwdif::<T>(&mut o, prev, cur, next, parity, tff, intra))
                }
            }
            self.field_end = false;
            out.push(o);
        }
    }

    fn advance(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) {
        self.prev = self.cur.take();
        self.cur = self.next.take();
        self.next = Some(frame);
        if self.cur.is_none() {
            self.cur = self.next.clone();
            self.field_end = true;
        }
        self.emit(out);
    }
}

impl VideoFilter for Deint {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(planar())
    }
    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        let mut o = input.clone();
        o.time_base = Rational::new(input.time_base.num, input.time_base.den.saturating_mul(2));
        if self.mode & 1 != 0 {
            o.frame_rate = Rational::new(input.frame_rate.num.saturating_mul(2), input.frame_rate.den);
        }
        Ok(o)
    }
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        if let Some(n) = &self.next {
            if n.format != frame.format || n.width != frame.width || n.height != frame.height {
                return Err(Error::invalid("deinterlacer: frame size or format changed mid-stream"));
            }
        }
        self.advance(frame, out);
        Ok(())
    }
    fn flush(&mut self, out: &mut Vec<VideoFrame>) -> Result<()> {
        let (Some(next), Some(cur)) = (&self.next, &self.cur) else {
            return Ok(());
        };
        let mut last = next.clone();
        last.pts = match (next.pts, cur.pts) {
            (Some(n), Some(c)) => Some(n.saturating_mul(2).saturating_sub(c)),
            _ => None,
        };
        self.at_eof = true;
        self.advance(last, out);
        self.at_eof = false;
        self.prev = None;
        self.cur = None;
        self.next = None;
        Ok(())
    }
}

#[inline(always)]
fn row<T: Sample>(f: &VideoFrame, p: usize, y: usize, w: usize) -> &[T] {
    T::line(&f.planes[p], y, w)
}

// ---------------------------------------------------------------------------------------
// yadif
// ---------------------------------------------------------------------------------------

/// Edge-directed spatial prediction of one missing row from the rows above (`a`) and
/// below (`b`). The outer 3 pixels on each side use the plain vertical average.
fn yadif_spatial<T: Sample>(sp: &mut [T], a: &[T], b: &[T]) {
    let w = sp.len();
    let (a, b) = (&a[..w], &b[..w]);
    let (avg, ad) = (T::mean, T::dist);
    let edge = 3.min(w);
    for x in (0..edge).chain(w.saturating_sub(3).max(edge)..w) {
        sp[x] = avg(a[x], b[x]);
    }
    if w <= 6 {
        return;
    }
    let n = w - 6;
    let out = &mut sp[3..3 + n];
    let (a0, a1, a2, a3, a4, a5, a6) =
        (&a[..n], &a[1..n + 1], &a[2..n + 2], &a[3..n + 3], &a[4..n + 4], &a[5..n + 5], &a[6..n + 6]);
    let (b0, b1, b2, b3, b4, b5, b6) =
        (&b[..n], &b[1..n + 1], &b[2..n + 2], &b[3..n + 3], &b[4..n + 4], &b[5..n + 5], &b[6..n + 6]);
    for i in 0..n {
        let mut score = ad(a2[i], b2[i]) + ad(a3[i], b3[i]) + ad(a4[i], b4[i]) - 1;
        let mut pred = avg(a3[i], b3[i]);
        // Direction -1, and -2 only when -1 improved.
        let s = ad(a1[i], b3[i]) + ad(a2[i], b4[i]) + ad(a3[i], b5[i]);
        let m1 = s < score;
        score = if m1 { s } else { score };
        pred = if m1 { avg(a2[i], b4[i]) } else { pred };
        let s = ad(a0[i], b4[i]) + ad(a1[i], b5[i]) + ad(a2[i], b6[i]);
        let m2 = m1 & (s < score);
        score = if m2 { s } else { score };
        pred = if m2 { avg(a1[i], b5[i]) } else { pred };
        // Direction +1, and +2 only when +1 improved.
        let s = ad(a3[i], b1[i]) + ad(a4[i], b2[i]) + ad(a5[i], b3[i]);
        let p1 = s < score;
        score = if p1 { s } else { score };
        pred = if p1 { avg(a4[i], b2[i]) } else { pred };
        let s = ad(a4[i], b0[i]) + ad(a5[i], b1[i]) + ad(a6[i], b2[i]);
        let p2 = p1 & (s < score);
        pred = if p2 { avg(a5[i], b1[i]) } else { pred };
        out[i] = pred;
    }
}

/// The rows the temporal stage reads.
struct YadifRows<'a, T> {
    /// Current frame: rows above / below the missing one.
    c: &'a [T],
    e: &'a [T],
    /// Same-parity fields before / after: the missing row itself.
    p2: &'a [T],
    n2: &'a [T],
    /// Previous / next frame: rows above / below.
    pa: &'a [T],
    pb: &'a [T],
    na: &'a [T],
    nb: &'a [T],
    /// Same-parity fields two rows up / down (only read when `FULL`).
    p2m: &'a [T],
    n2m: &'a [T],
    p2p: &'a [T],
    n2p: &'a [T],
}

/// Clamp the spatial prediction `sp` around the temporal average.
fn yadif_temporal<T: Sample, const FULL: bool>(dst: &mut [T], sp: &[T], r: &YadifRows<T>) {
    let w = dst.len();
    let sp = &sp[..w];
    let (c, e, p2, n2) = (&r.c[..w], &r.e[..w], &r.p2[..w], &r.n2[..w]);
    let (pa, pb, na, nb) = (&r.pa[..w], &r.pb[..w], &r.na[..w], &r.nb[..w]);
    let (p2m, n2m, p2p, n2p) = (&r.p2m[..w], &r.n2m[..w], &r.p2p[..w], &r.n2p[..w]);
    for x in 0..w {
        let (cv, ev) = (c[x].get16(), e[x].get16());
        let (pv, nv) = (p2[x].get16(), n2[x].get16());
        let d = (pv + nv) >> 1;
        let td0 = (pv - nv).abs() >> 1;
        let td1 = ((pa[x].get16() - cv).abs() + (pb[x].get16() - ev).abs()) >> 1;
        let td2 = ((na[x].get16() - cv).abs() + (nb[x].get16() - ev).abs()) >> 1;
        let mut diff = td0.max(td1).max(td2);
        if FULL {
            let bv = ((p2m[x].get16() + n2m[x].get16()) >> 1) - cv;
            let fv = ((p2p[x].get16() + n2p[x].get16()) >> 1) - ev;
            let (dc, de) = (d - cv, d - ev);
            let mx = de.max(dc).max(bv.min(fv));
            let mn = de.min(dc).min(bv.max(fv));
            diff = diff.max(mn).max(-mx);
        }
        dst[x] = T::put((sp[x].get16()).min(d + diff).max(d - diff) as i32);
    }
}

fn render_yadif<T: Sample>(
    dst: &mut VideoFrame,
    prev: &VideoFrame,
    cur: &VideoFrame,
    next: &VideoFrame,
    parity: usize,
    tff: usize,
    nospatial_check: bool,
) {
    let fmt = cur.format;
    let n = fmt.desc().planes as usize;
    // Which neighbours hold the same-parity fields around the missing one.
    let (prev2, next2) = if parity ^ tff != 0 { (prev, cur) } else { (cur, next) };
    for p in 0..n {
        let (w, h) = (fmt.plane_width(p, cur.width), fmt.plane_height(p, cur.height));
        let stride = dst.planes[p].stride;
        par_bands(&mut dst.planes[p], h, band_rows(h), |y0, band| {
            let mut sp = vec![T::default(); w];
            for (i, drow) in band.chunks_mut(stride).enumerate() {
                let y = y0 + i;
                let drow = &mut T::row_mut(drow)[..w];
                if (y ^ parity) & 1 == 0 || h < 2 {
                    drow.copy_from_slice(row(cur, p, y, w));
                    continue;
                }
                let up = if y > 0 { y - 1 } else { 1 };
                let down = if y + 1 < h { y + 1 } else { y - 1 };
                let full = !nospatial_check && h >= 3 && y != 1 && y + 2 != h;
                let (up2, down2) = if full {
                    (if y > 0 { y - 2 } else { y + 2 }, if y + 1 < h { y + 2 } else { y - 2 })
                } else {
                    (y, y)
                };
                let rows = YadifRows {
                    c: row(cur, p, up, w),
                    e: row(cur, p, down, w),
                    p2: row(prev2, p, y, w),
                    n2: row(next2, p, y, w),
                    pa: row(prev, p, up, w),
                    pb: row(prev, p, down, w),
                    na: row(next, p, up, w),
                    nb: row(next, p, down, w),
                    p2m: row(prev2, p, up2, w),
                    n2m: row(next2, p, up2, w),
                    p2p: row(prev2, p, down2, w),
                    n2p: row(next2, p, down2, w),
                };
                yadif_spatial(&mut sp, rows.c, rows.e);
                if full {
                    yadif_temporal::<T, true>(drow, &sp, &rows);
                } else {
                    yadif_temporal::<T, false>(drow, &sp, &rows);
                }
            }
        });
    }
}

// ---------------------------------------------------------------------------------------
// bwdif
// ---------------------------------------------------------------------------------------

const LF: [i32; 2] = [4309, 213];
const HF: [i32; 3] = [5570, 3801, 1016];
const SP: [i32; 2] = [5077, 981];

/// Intra-only cubic interpolation (stream boundaries).
fn bwdif_intra<T: Sample>(dst: &mut [T], c: &[T], e: &[T], c3: &[T], e3: &[T], max: i32) {
    let w = dst.len();
    let (c, e, c3, e3) = (&c[..w], &e[..w], &c3[..w], &e3[..w]);
    for x in 0..w {
        let v = (SP[0] * (c[x].get() + e[x].get()) - SP[1] * (c3[x].get() + e3[x].get())) >> 13;
        dst[x] = T::put(v.clamp(0, max));
    }
}

struct BwdifRows<'a, T> {
    /// Current frame rows y∓1 and y∓3.
    c: &'a [T],
    e: &'a [T],
    c3: &'a [T],
    e3: &'a [T],
    /// Same-parity fields: row y, y∓2, y∓4.
    p2: &'a [T],
    n2: &'a [T],
    p2m2: &'a [T],
    n2m2: &'a [T],
    p2p2: &'a [T],
    n2p2: &'a [T],
    p2m4: &'a [T],
    n2m4: &'a [T],
    p2p4: &'a [T],
    n2p4: &'a [T],
    /// Previous / next frame rows y∓1.
    pa: &'a [T],
    pb: &'a [T],
    na: &'a [T],
    nb: &'a [T],
}

/// Stage 1 of the full filter: the spatio-temporal interpolation (32-bit maths) into `ip`.
fn bwdif_interpolate<T: Sample>(ip: &mut [i16], r: &BwdifRows<T>) {
    let w = ip.len();
    let (c, e, c3, e3) = (&r.c[..w], &r.e[..w], &r.c3[..w], &r.e3[..w]);
    let (p2, n2) = (&r.p2[..w], &r.n2[..w]);
    let (p2m2, n2m2, p2p2, n2p2) = (&r.p2m2[..w], &r.n2m2[..w], &r.p2p2[..w], &r.n2p2[..w]);
    let (p2m4, n2m4, p2p4, n2p4) = (&r.p2m4[..w], &r.n2m4[..w], &r.p2p4[..w], &r.n2p4[..w]);
    for x in 0..w {
        let (cv, ev) = (c[x].get(), e[x].get());
        let (pv, nv) = (p2[x].get(), n2[x].get());
        let outer = c3[x].get() + e3[x].get();
        let low = SP[0] * (cv + ev) - SP[1] * outer;
        let high = ((HF[0] * (pv + nv) - HF[1] * (p2m2[x].get() + n2m2[x].get() + p2p2[x].get() + n2p2[x].get())
            + HF[2] * (p2m4[x].get() + n2m4[x].get() + p2p4[x].get() + n2p4[x].get()))
            >> 2)
            + LF[0] * (cv + ev)
            - LF[1] * outer;
        let v = (if (cv - ev).abs() > (pv - nv).abs() { high } else { low }) >> 13;
        ip[x] = v.clamp(-32768, 32767) as i16;
    }
}

/// Stage 2: clamp the interpolation around the temporal average (16-bit maths).
/// `LEVEL`: 0 = edge row without the spatial check, 1 = edge row with it, 2 = full filter
/// (`ip` holds stage 1; the edge levels interpolate linearly themselves).
fn bwdif_row<T: Sample, const LEVEL: u8>(dst: &mut [T], ip: &[i16], r: &BwdifRows<T>, max: i16) {
    let w = dst.len();
    let ip = &ip[..w];
    let (c, e) = (&r.c[..w], &r.e[..w]);
    let (p2, n2) = (&r.p2[..w], &r.n2[..w]);
    let (p2m2, n2m2, p2p2, n2p2) = (&r.p2m2[..w], &r.n2m2[..w], &r.p2p2[..w], &r.n2p2[..w]);
    let (pa, pb, na, nb) = (&r.pa[..w], &r.pb[..w], &r.na[..w], &r.nb[..w]);
    for x in 0..w {
        let (cv, ev) = (c[x].get16(), e[x].get16());
        let (pv, nv) = (p2[x].get16(), n2[x].get16());
        let d = (pv + nv) >> 1;
        let td0 = (pv - nv).abs();
        let td1 = ((pa[x].get16() - cv).abs() + (pb[x].get16() - ev).abs()) >> 1;
        let td2 = ((na[x].get16() - cv).abs() + (nb[x].get16() - ev).abs()) >> 1;
        let mut diff = (td0 >> 1).max(td1).max(td2);
        let still = diff == 0;
        if LEVEL >= 1 {
            let bv = ((p2m2[x].get16() + n2m2[x].get16()) >> 1) - cv;
            let fv = ((p2p2[x].get16() + n2p2[x].get16()) >> 1) - ev;
            let (dc, de) = (d - cv, d - ev);
            let mx = de.max(dc).max(bv.min(fv));
            let mn = de.min(dc).min(bv.max(fv));
            diff = diff.max(mn).max(-mx);
        }
        let interpol = if LEVEL == 2 { ip[x] } else { (cv + ev) >> 1 };
        let v = interpol.min(d + diff).max(d - diff).clamp(0, max);
        dst[x] = T::put((if still { d } else { v }) as i32);
    }
}

fn render_bwdif<T: Sample>(
    dst: &mut VideoFrame,
    prev: &VideoFrame,
    cur: &VideoFrame,
    next: &VideoFrame,
    parity: usize,
    tff: usize,
    intra: bool,
) {
    let fmt = cur.format;
    let n = fmt.desc().planes as usize;
    let (prev2, next2) = if parity ^ tff != 0 { (prev, cur) } else { (cur, next) };
    let max = peak(fmt);
    let unit = fmt.bytes_per_sample();
    for p in 0..n {
        let (w, h) = (fmt.plane_width(p, cur.width), fmt.plane_height(p, cur.height));
        let stride = dst.planes[p].stride;
        par_bands(&mut dst.planes[p], h, band_rows(h), |y0, band| {
            let mut ip = vec![0i16; w];
            for (i, drow) in band.chunks_mut(stride).enumerate() {
                let y = y0 + i;
                let drow = &mut T::row_mut(drow)[..w];
                if (y ^ parity) & 1 == 0 || h < 2 {
                    drow.copy_from_slice(row(cur, p, y, w));
                    continue;
                }
                // (ffmpeg counts the rows near the border in bytes per sample)
                let up = if y >= unit { y - 1 } else { (y + 1).min(h - 1) };
                let down = if y + unit < h || y == 0 { y + 1 } else { y - 1 };
                // At stream boundaries the interior uses the intra-only filter; rows whose
                // outer taps would leave the picture go through the edge filter instead.
                if intra && y >= 3 && y + 3 < h {
                    bwdif_intra(
                        drow,
                        row(cur, p, up, w),
                        row(cur, p, down, w),
                        row(cur, p, if y >= 3 * unit { y - 3 } else { y + 1 }, w),
                        row(cur, p, if y + 3 * unit < h { y + 3 } else { y - 1 }, w),
                        max,
                    );
                    continue;
                }
                let edge = y < 4 || y + 5 > h;
                let spat = !(y < 2 || y + 3 > h);
                // Rows that a reduced filter level never reads fall back to row y.
                let (m2, p2r) = if spat { (y - 2, y + 2) } else { (y, y) };
                let (m3, p3, m4, p4) = if edge { (y, y, y, y) } else { (y - 3, y + 3, y - 4, y + 4) };
                let rows = BwdifRows {
                    c: row(cur, p, up, w),
                    e: row(cur, p, down, w),
                    c3: row(cur, p, m3, w),
                    e3: row(cur, p, p3, w),
                    p2: row(prev2, p, y, w),
                    n2: row(next2, p, y, w),
                    p2m2: row(prev2, p, m2, w),
                    n2m2: row(next2, p, m2, w),
                    p2p2: row(prev2, p, p2r, w),
                    n2p2: row(next2, p, p2r, w),
                    p2m4: row(prev2, p, m4, w),
                    n2m4: row(next2, p, m4, w),
                    p2p4: row(prev2, p, p4, w),
                    n2p4: row(next2, p, p4, w),
                    pa: row(prev, p, up, w),
                    pb: row(prev, p, down, w),
                    na: row(next, p, up, w),
                    nb: row(next, p, down, w),
                };
                match (edge, spat) {
                    (false, _) => {
                        bwdif_interpolate(&mut ip, &rows);
                        bwdif_row::<T, 2>(drow, &ip, &rows, max as i16)
                    }
                    (true, true) => bwdif_row::<T, 1>(drow, &ip, &rows, max as i16),
                    (true, false) => bwdif_row::<T, 0>(drow, &ip, &rows, max as i16),
                }
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use crate::testutil::*;
    use fffmpeg_core::{PixelFormat, VideoFrame};

    /// Interlaced material: every frame weaves two fields taken at different times.
    pub fn interlaced_clip(fmt: PixelFormat, w: usize, h: usize, n: usize, tff: bool) -> Vec<VideoFrame> {
        (0..n)
            .map(|i| {
                let first = pattern(fmt, w, h, i * 6);
                let second = pattern(fmt, w, h, i * 6 + 3);
                let mut f = first.clone();
                for p in 0..f.planes.len() {
                    let stride = f.planes[p].stride;
                    let ph = fmt.plane_height(p, h);
                    for y in 0..ph {
                        // Rows of the field that is displayed second come from the later picture.
                        let second_field = (y & 1 == 1) == tff;
                        if second_field {
                            f.planes[p].data[y * stride..(y + 1) * stride]
                                .copy_from_slice(&second.planes[p].data[y * stride..(y + 1) * stride]);
                        }
                    }
                }
                f.pts = Some(i as i64);
                f
            })
            .collect()
    }

    #[test]
    fn frame_counts_and_timestamps() {
        let frames = clip(PixelFormat::Yuv420p, 32, 16, 4);
        for name in ["yadif", "bwdif"] {
            let mut h = Harness::new(name, "mode=send_frame", &[&frames[0]]).unwrap();
            assert_eq!((h.out_links[0].time_base.num, h.out_links[0].time_base.den), (1, 50));
            assert_eq!((h.out_links[0].frame_rate.num, h.out_links[0].frame_rate.den), (25, 1));
            // One frame of latency, the tail arrives at EOF.
            assert_eq!(h.push(0, frames[0].clone()).unwrap().len(), 0);
            let mut out = Vec::new();
            for f in &frames[1..] {
                out.extend(h.push(0, f.clone()).unwrap());
            }
            assert_eq!(out.len(), 3);
            out.extend(h.finish().unwrap());
            assert_eq!(out.len(), 4);
            assert!(h.finish().unwrap().is_empty());
            assert_eq!(out.iter().map(|f| f.pts.unwrap()).collect::<Vec<_>>(), vec![0, 2, 4, 6]);
            assert!(out.iter().all(|f| (f.time_base.num, f.time_base.den) == (1, 50) && f.duration == 2));

            let h = Harness::new(name, "mode=send_field", &[&frames[0]]).unwrap();
            assert_eq!((h.out_links[0].frame_rate.num, h.out_links[0].frame_rate.den), (50, 1));
            let out = run_ok(name, "mode=send_field", frames.clone());
            assert_eq!(out.iter().map(|f| f.pts.unwrap()).collect::<Vec<_>>(), vec![0, 1, 2, 3, 4, 5, 6, 7]);
            assert!(out.iter().all(|f| f.duration == 1 && (f.width, f.height) == (32, 16)));
        }
        // A single frame still comes out; no frames, no output.
        assert_eq!(run_ok("yadif", "", frames[..1].to_vec()).len(), 1);
        assert_eq!(run_ok("bwdif", "", frames[..1].to_vec()).len(), 2);
        let mut h = Harness::new("yadif", "", &[&frames[0]]).unwrap();
        assert!(h.finish().unwrap().is_empty());
    }

    #[test]
    fn options() {
        let reg = registry();
        assert!(reg.make_filter("yadif", "1:0:1").is_ok());
        assert!(reg.make_filter("yadif", "mode=send_field_nospatial:parity=bff:deint=interlaced").is_ok());
        assert!(reg.make_filter("yadif", "mode=4").is_err());
        assert!(reg.make_filter("yadif", "parity=sideways").is_err());
        assert!(reg.make_filter("bwdif", "mode=2").is_err());
        assert!(reg.make_filter("bwdif", "nosuch=1").is_err());
    }

    #[test]
    fn kept_field_is_untouched_and_static_content_is_preserved() {
        for name in ["yadif", "bwdif"] {
            // Kept rows are copied bit-exactly.
            let frames = interlaced_clip(PixelFormat::Yuv420p, 48, 32, 3, true);
            for (args, keep_odd) in [("mode=0:parity=tff", false), ("mode=0:parity=bff", true)] {
                let out = run_ok(name, args, frames.clone());
                for (i, o) in out.iter().enumerate() {
                    let (a, b) = (&frames[i].planes[0], &o.planes[0]);
                    for y in (keep_odd as usize..32).step_by(2) {
                        assert_eq!(a.row(y), b.row(y), "{name} {args} frame {i} row {y}");
                    }
                }
            }
            // A flat static picture survives exactly.
            let flat = vec![solid(PixelFormat::Yuv420p, 48, 32, &[90, 100, 200]); 3];
            for o in run_ok(name, "", flat.clone()) {
                assert!(same_pixels(&o, &flat[0]), "{name}");
            }
            // A static vertical gradient is reconstructed from the other field (temporal path).
            let mut g = solid(PixelFormat::Gray8, 16, 16, &[0]);
            for y in 0..16 {
                g.planes[0].row_mut(y).fill((y * 10) as u8);
            }
            let out = run_ok(name, "mode=0", vec![g.clone(); 4]);
            assert!(same_pixels(&out[1], &g) && same_pixels(&out[2], &g), "{name}");
        }
    }

    #[test]
    fn tiny_and_odd_pictures_do_not_panic() {
        for name in ["yadif", "bwdif"] {
            for (w, h) in [(1, 1), (2, 2), (3, 3), (5, 4), (7, 5), (6, 9), (13, 7), (1, 9), (17, 2)] {
                for fmt in [PixelFormat::Yuv420p, PixelFormat::Gray8, PixelFormat::Yuva444p] {
                    for args in ["mode=0", "mode=1:parity=bff"] {
                        let out = run_ok(name, args, clip(fmt, w, h, 3));
                        assert_eq!(out.len(), if args == "mode=0" { 3 } else { 6 }, "{name} {w}x{h}");
                    }
                }
            }
        }
    }

    #[test]
    fn yadif_matches_ffmpeg_exactly() {
        for (fmt, w, h) in
            [(PixelFormat::Yuv420p, 64, 48), (PixelFormat::Yuv422p, 50, 37), (PixelFormat::Gray8, 23, 11)]
        {
            for tff in [true, false] {
                let frames = interlaced_clip(fmt, w, h, 5, tff);
                for mode in 0..4 {
                    let args = format!("mode={mode}:parity={}", if tff { "tff" } else { "bff" });
                    let Some(theirs) = ffmpeg_vf(&format!("yadif={args}"), &frames) else {
                        eprintln!("skipping: ffmpeg not found");
                        return;
                    };
                    let ours = run_ok("yadif", &args, frames.clone());
                    assert_eq!(ours.len(), theirs.len(), "yadif={args}: frame count");
                    for (i, (o, t)) in ours.iter().zip(&theirs).enumerate() {
                        assert!(
                            same_pixels(o, t),
                            "yadif={args} {fmt} {w}x{h}: frame {i} differs ({:.2} dB)",
                            psnr(o, t)
                        );
                    }
                }
            }
        }
        // parity=auto on unflagged input means top field first.
        let frames = interlaced_clip(PixelFormat::Yuv420p, 64, 48, 4, true);
        if let Some(theirs) = ffmpeg_vf("yadif", &frames) {
            let ours = run_ok("yadif", "", frames.clone());
            assert!(ours.iter().zip(&theirs).all(|(o, t)| same_pixels(o, t)));
        }
    }

    #[test]
    fn bwdif_matches_ffmpeg_exactly() {
        for (fmt, w, h) in [(PixelFormat::Yuv420p, 64, 48), (PixelFormat::Yuv444p, 33, 21), (PixelFormat::Gray8, 20, 9)]
        {
            for tff in [true, false] {
                let frames = interlaced_clip(fmt, w, h, 5, tff);
                for mode in 0..2 {
                    let args = format!("mode={mode}:parity={}", if tff { "tff" } else { "bff" });
                    let Some(theirs) = ffmpeg_vf(&format!("bwdif={args}"), &frames) else {
                        eprintln!("skipping: ffmpeg not found");
                        return;
                    };
                    let ours = run_ok("bwdif", &args, frames.clone());
                    assert_eq!(ours.len(), theirs.len(), "bwdif={args}: frame count");
                    // ffmpeg before 8.1 filters the rows next to the top and bottom edge of the
                    // first and of the last frame differently. We follow 8.1; against an older
                    // ffmpeg those two frames are compared without their 4 edge rows.
                    let old = crate::testutil::ffmpeg_older_than(8, 1);
                    if old {
                        eprintln!(
                            "note: ffmpeg older than 8.1: bwdif={args}: edge rows of the first/last frame skipped"
                        );
                    }
                    // From 8.1.3 on the first frame is another one (whichever compiler built it).
                    let new = crate::testutil::ffmpeg_release().is_some_and(|v| v >= (8, 1, 3));
                    if new {
                        eprintln!("note: ffmpeg 8.1.3 or newer: bwdif={args}: first frame skipped");
                    }
                    for (i, (o, t)) in ours.iter().zip(&theirs).enumerate().skip(new as usize) {
                        let same = if old && (i == 0 || i == ours.len() - 1) {
                            crate::testutil::interior_bytes(o, 0, 4) == crate::testutil::interior_bytes(t, 0, 4)
                        } else {
                            same_pixels(o, t)
                        };
                        assert!(same, "bwdif={args} {fmt} {w}x{h}: frame {i} differs ({:.2} dB)", psnr(o, t));
                    }
                }
            }
        }
    }

    #[test]
    fn deinterlacing_removes_combing() {
        // Combing energy: mean |row[y] - avg(row[y-1], row[y+1])| on luma.
        fn comb(f: &VideoFrame) -> f64 {
            let p = &f.planes[0];
            let mut acc = 0u64;
            for y in 1..f.height - 1 {
                for x in 0..f.width {
                    let m = (p.row(y - 1)[x] as i32 + p.row(y + 1)[x] as i32) / 2;
                    acc += (p.row(y)[x] as i32 - m).unsigned_abs() as u64;
                }
            }
            acc as f64 / (f.width * (f.height - 2)) as f64
        }
        let frames = interlaced_clip(PixelFormat::Yuv420p, 96, 64, 4, true);
        for name in ["yadif", "bwdif"] {
            let out = run_ok(name, "mode=0", frames.clone());
            assert!(comb(&out[1]) < comb(&frames[1]) * 0.7, "{name}: {} vs {}", comb(&out[1]), comb(&frames[1]));
        }
    }

    #[test]
    #[ignore]
    fn bench_fields() {
        let (w, h, n) = (1920, 1080, 60);
        for (name, args) in [("yadif", "mode=0"), ("yadif", "mode=1"), ("bwdif", "mode=0"), ("bwdif", "mode=1")] {
            let ours = bench_fps(name, args, w, h, n);
            let theirs = ffmpeg_fps(&format!("{name}={args}"), w, h, n);
            eprintln!(
                "{name}={args}: ours {ours:.1} fps (input frames), ffmpeg {}",
                theirs.map(|t| format!("{t:.1} fps")).unwrap_or_else(|| "n/a".into())
            );
        }
        let a = pattern(PixelFormat::Yuv420p, w, h, 0);
        let b = pattern(PixelFormat::Yuv420p, w, h, 1);
        let t = std::time::Instant::now();
        for _ in 0..n {
            std::hint::black_box(crate::metrics::psnr(&a, &b).unwrap());
        }
        eprintln!("metrics::psnr: {:.1} fps", n as f64 / t.elapsed().as_secs_f64());
        let t = std::time::Instant::now();
        for _ in 0..n {
            std::hint::black_box(crate::metrics::ssim(&a, &b).unwrap());
        }
        eprintln!("metrics::ssim: {:.1} fps", n as f64 / t.elapsed().as_secs_f64());
        for name in ["psnr", "ssim"] {
            eprintln!(
                "ffmpeg {name} filter: {}",
                ffmpeg_fps(&format!("split[a][b];[a][b]{name}"), w, h, n)
                    .map(|t| format!("{t:.1} fps"))
                    .unwrap_or_else(|| "n/a".into())
            );
        }
    }
}
