//! FLAC decoder (RFC 9639): all subframe types, 4–32 bits per sample, up to 8 channels.
use super::{parse_frame_header, ChannelAssignment, FrameHeader, StreamInfo};
use crate::util::crc16;
use fffmpeg_core::{
    rescale, AudioData, AudioFrame, CodecParameters, Decoder, Error, Frame, Options, Packet, Rational, Result,
};

/// MSB-first bit reader with a 64 bit window. Reading past the end yields zero bits
/// and is detected afterwards with [`Bits::overrun`].
struct Bits<'a> {
    data: &'a [u8],
    /// Next byte to load.
    pos: usize,
    /// Unread bits, left aligned.
    acc: u64,
    /// Number of valid bits in `acc`.
    n: u32,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8]) -> Bits<'a> {
        Bits { data, pos: 0, acc: 0, n: 0 }
    }

    #[inline]
    fn refill(&mut self) {
        if self.pos + 8 <= self.data.len() {
            let w = u64::from_be_bytes(self.data[self.pos..self.pos + 8].try_into().unwrap());
            self.acc |= w.checked_shr(self.n).unwrap_or(0);
            let take = (64 - self.n) >> 3;
            self.pos += take as usize;
            self.n += take * 8;
            if self.n < 64 {
                // Keep the bits below the valid window clear (read_unary relies on it).
                self.acc &= !0u64 << (64 - self.n);
            }
        } else {
            while self.n <= 56 {
                let b = self.data.get(self.pos).copied().unwrap_or(0);
                self.acc |= (b as u64) << (56 - self.n);
                self.pos += 1;
                self.n += 8;
            }
        }
    }

    /// Read `k` (0..=32) bits.
    #[inline]
    fn read(&mut self, k: u32) -> u32 {
        if k == 0 {
            return 0;
        }
        if self.n < k {
            self.refill();
        }
        let v = (self.acc >> (64 - k)) as u32;
        self.acc <<= k;
        self.n -= k;
        v
    }

    /// Read a `k` (1..=33) bit two's complement value.
    #[inline]
    fn read_signed(&mut self, k: u32) -> i64 {
        let v = if k > 32 {
            let hi = self.read(k - 32) as u64;
            (hi << 32) | self.read(32) as u64
        } else {
            self.read(k) as u64
        };
        ((v << (64 - k)) as i64) >> (64 - k)
    }

    /// Count zero bits up to the next one bit and consume them and the one bit.
    #[inline]
    fn read_unary(&mut self) -> Result<u32> {
        let mut count = 0u32;
        loop {
            if self.n == 0 {
                self.refill();
            }
            if self.acc != 0 {
                let lz = self.acc.leading_zeros();
                // `acc` has zeros below the valid bits, so lz < n here.
                self.acc = (self.acc << lz) << 1;
                self.n -= lz + 1;
                return Ok(count + lz);
            }
            count += self.n;
            self.n = 0;
            if self.pos > self.data.len() {
                return Err(Error::invalid("FLAC: residual runs past the end of the frame"));
            }
        }
    }

    /// Decode `dst.len()` Rice codes with parameter `k` (at most [`RICE_FAST_MAX`]).
    ///
    /// The window is topped up before every code, so a code whose unary part is not
    /// extreme is a count-leading-zeros and two shifts. Long codes and the last bytes
    /// of the frame go through the careful readers.
    fn read_rice(&mut self, k: u32, dst: &mut [i32]) -> Result<()> {
        debug_assert!(k <= RICE_FAST_MAX);
        let data = self.data;
        let mut done = 0;
        while done < dst.len() {
            let (mut pos, mut acc, mut n) = (self.pos, self.acc, self.n);
            for v in dst[done..].iter_mut() {
                if n <= 56 {
                    let Some(next) = data.get(pos..pos + 8) else { break };
                    // Bits below the valid ones now hold the (correct) bits that follow.
                    acc |= u64::from_be_bytes(next.try_into().unwrap()) >> n;
                    pos += ((63 - n) >> 3) as usize;
                    n |= 56;
                }
                let zeros = acc.leading_zeros();
                if zeros + 1 + k > n {
                    break;
                }
                let rest = (acc << zeros) << 1;
                let u = (zeros << k) | ((rest >> 1) >> (63 - k)) as u32;
                acc = rest << k;
                n -= zeros + 1 + k;
                *v = ((u >> 1) as i32) ^ -((u & 1) as i32);
                done += 1;
            }
            // Back to the invariant of the careful readers: nothing below the valid bits.
            self.pos = pos;
            self.n = n;
            self.acc = if n == 0 { 0 } else { acc & (!0u64 << (64 - n)) };
            // A long code or the end of the data: one code the careful way.
            if let Some(v) = dst.get_mut(done) {
                let q = self.read_unary()?;
                let u = (q.wrapping_shl(k)) | self.read(k);
                if q >= (1u32 << (32 - k).min(31)) && k != 0 {
                    return Err(Error::invalid("FLAC: residual out of range"));
                }
                *v = ((u >> 1) as i32) ^ -((u & 1) as i32);
                done += 1;
            }
        }
        Ok(())
    }

    /// Bytes consumed, after discarding the bits up to the next byte boundary.
    fn byte_pos(&self) -> usize {
        self.pos - (self.n / 8) as usize
    }

    fn overrun(&self) -> bool {
        self.byte_pos() > self.data.len()
    }
}

/// Largest Rice parameter of the fast decoding loop: with at least 56 bits in the window
/// a code with up to 30 leading zeros fits, and such a code cannot overflow 32 bits.
const RICE_FAST_MAX: u32 = 25;

/// Decode a residual section into `out` (`out.len()` = block size - predictor order).
fn decode_residual(br: &mut Bits, block_size: usize, order: usize, out: &mut [i32]) -> Result<()> {
    let method = br.read(2);
    if method > 1 {
        return Err(Error::invalid("FLAC: reserved residual coding method"));
    }
    let param_bits = 4 + method;
    let escape = (1u32 << param_bits) - 1;
    let part_order = br.read(4);
    let parts = 1usize << part_order;
    if block_size % parts != 0 {
        return Err(Error::invalid("FLAC: block size is not divisible by the partition count"));
    }
    let part_len = block_size >> part_order;
    if part_len < order {
        return Err(Error::invalid("FLAC: residual partition shorter than the predictor order"));
    }
    let mut idx = 0usize;
    for p in 0..parts {
        let n = if p == 0 { part_len - order } else { part_len };
        let dst = out.get_mut(idx..idx + n).ok_or_else(|| Error::invalid("FLAC: residual overflow"))?;
        idx += n;
        let k = br.read(param_bits);
        if k == escape {
            let bits = br.read(5);
            if bits == 0 {
                dst.fill(0);
            } else {
                for v in dst.iter_mut() {
                    *v = br.read_signed(bits) as i32;
                }
            }
        } else if k <= RICE_FAST_MAX {
            br.read_rice(k, dst)?;
        } else {
            for v in dst.iter_mut() {
                let q = br.read_unary()?;
                let u = (q.wrapping_shl(k)) | br.read(k);
                if q >= (1u32 << (32 - k).min(31)) {
                    return Err(Error::invalid("FLAC: residual out of range"));
                }
                *v = ((u >> 1) as i32) ^ -((u & 1) as i32);
            }
        }
        if br.overrun() {
            return Err(Error::invalid("FLAC: frame is truncated"));
        }
    }
    if idx != out.len() {
        return Err(Error::invalid("FLAC: residual size mismatch"));
    }
    Ok(())
}

/// Undo a fixed predictor in place. Wrapping arithmetic is exact here because the
/// true result fits the sample type and only additions are involved.
#[inline]
fn restore_fixed<T: Copy>(
    buf: &mut [T],
    order: usize,
    wadd: impl Fn(T, T) -> T + Copy,
    wsub: impl Fn(T, T) -> T + Copy,
) {
    match order {
        1 => {
            for i in 1..buf.len() {
                buf[i] = wadd(buf[i], buf[i - 1]);
            }
        }
        2 => {
            for i in 2..buf.len() {
                // 2a - b
                let p = wsub(wadd(buf[i - 1], buf[i - 1]), buf[i - 2]);
                buf[i] = wadd(buf[i], p);
            }
        }
        3 => {
            for i in 3..buf.len() {
                // 3a - 3b + c
                let d = wsub(buf[i - 1], buf[i - 2]);
                let p = wadd(wadd(wadd(d, d), d), buf[i - 3]);
                buf[i] = wadd(buf[i], p);
            }
        }
        4 => {
            for i in 4..buf.len() {
                // 4a - 6b + 4c - d
                let ac = wadd(buf[i - 1], buf[i - 3]);
                let ac4 = wadd(wadd(ac, ac), wadd(ac, ac));
                let b2 = wadd(buf[i - 2], buf[i - 2]);
                let b6 = wadd(wadd(b2, b2), b2);
                let p = wsub(wsub(ac4, b6), buf[i - 4]);
                buf[i] = wadd(buf[i], p);
            }
        }
        _ => {}
    }
}

/// Undo an LPC predictor of at most `N` taps in place, in transposed form: instead of
/// summing `order` products for every sample, each restored sample is multiplied by all
/// coefficients at once and added to the running predictions of the samples that
/// follow. All products of a step share one factor, so the step is a handful of vector
/// operations whatever the order, and the loop-carried dependency is one multiply-add.
///
/// `coefs_rev[j]` multiplies the sample `order - j` positions back. Sums wrap exactly
/// like the direct form (the terms are the same, only their order differs).
macro_rules! restore_lpc_transposed {
    ($name:ident, $acc:ty) => {
        #[inline(always)]
        fn $name<const N: usize>(buf: &mut [i32], coefs_rev: &[i32], shift: u32) {
            let order = coefs_rev.len();
            if order == 0 || order > N || buf.len() < order {
                return;
            }
            // back[d]: coefficient of the sample d + 1 positions back
            let mut back = [0 as $acc; N];
            for (b, &c) in back.iter_mut().zip(coefs_rev.iter().rev()) {
                *b = c as $acc;
            }
            // acc[d]: what the samples restored so far predict for the sample d ahead
            let mut acc = [0 as $acc; N];
            let (warm, rest) = buf.split_at_mut(order);
            for (i, &x) in warm.iter().enumerate() {
                for d in order - 1 - i..order {
                    acc[d + i + 1 - order] = acc[d + i + 1 - order].wrapping_add(back[d].wrapping_mul(x as $acc));
                }
            }
            for v in rest.iter_mut() {
                let x = v.wrapping_add((acc[0] >> shift) as i32);
                *v = x;
                for d in 0..N - 1 {
                    acc[d] = acc[d + 1].wrapping_add(back[d].wrapping_mul(x as $acc));
                }
                acc[N - 1] = back[N - 1].wrapping_mul(x as $acc);
            }
        }
    };
}
restore_lpc_transposed!(restore_lpc_narrow, i32);
restore_lpc_transposed!(restore_lpc_wide_acc, i64);

/// Undo an LPC predictor in place; with `wide` the accumulation is 64 bit (otherwise the
/// caller guarantees that 32 bits do not overflow).
fn restore_lpc(buf: &mut [i32], coefs_rev: &[i32], shift: u32, wide: bool) {
    macro_rules! by_order {
        ($($n:literal)*) => {
            match (coefs_rev.len(), wide) {
                $(($n, false) => restore_lpc_narrow::<$n>(buf, coefs_rev, shift),
                  ($n, true) => restore_lpc_wide_acc::<$n>(buf, coefs_rev, shift),)*
                (_, false) => restore_lpc_narrow::<32>(buf, coefs_rev, shift),
                (_, true) => restore_lpc_wide_acc::<32>(buf, coefs_rev, shift),
            }
        };
    }
    by_order!(1 2 3 4 5 6 7 8 9 10 11 12)
}

/// The direct form: the reference the fast version is tested against.
#[cfg(test)]
pub(crate) fn restore_lpc_direct(buf: &mut [i32], coefs_rev: &[i32], shift: u32, wide: bool) {
    let order = coefs_rev.len();
    for i in order..buf.len() {
        let (hist, rest) = buf.split_at_mut(i);
        if wide {
            let mut sum = 0i64;
            for (c, h) in coefs_rev.iter().zip(&hist[i - order..]) {
                sum += *c as i64 * *h as i64;
            }
            rest[0] = (rest[0] as i64).wrapping_add(sum >> shift) as i32;
        } else {
            let mut sum = 0i32;
            for (c, h) in coefs_rev.iter().zip(&hist[i - order..]) {
                sum = sum.wrapping_add(c.wrapping_mul(*h));
            }
            rest[0] = rest[0].wrapping_add(sum >> shift);
        }
    }
}

#[cfg(test)]
pub(crate) fn restore_lpc_for_tests(buf: &mut [i32], coefs_rev: &[i32], shift: u32, wide: bool) {
    restore_lpc(buf, coefs_rev, shift, wide)
}

fn restore_lpc_wide(buf: &mut [i64], coefs_rev: &[i32], shift: u32) {
    let order = coefs_rev.len();
    for i in order..buf.len() {
        let (hist, rest) = buf.split_at_mut(i);
        let mut sum = 0i64;
        for (c, h) in coefs_rev.iter().zip(&hist[i - order..]) {
            sum = sum.wrapping_add((*c as i64).wrapping_mul(*h));
        }
        rest[0] = rest[0].wrapping_add(sum >> shift);
    }
}

/// Decode one subframe of `bps` (1..=33) bits per sample.
///
/// Samples go to `out` when `bps <= 32`, otherwise (the 33 bit side channel of 32 bit
/// stereo) to `wide`; `out` is then used as scratch space for the residual.
fn decode_subframe(br: &mut Bits, bps: u32, out: &mut [i32], wide: &mut Vec<i64>) -> Result<()> {
    let n = out.len();
    if br.read(1) != 0 {
        return Err(Error::invalid("FLAC: subframe padding bit is set"));
    }
    let kind = br.read(6);
    let mut wasted = 0u32;
    if br.read(1) != 0 {
        wasted = br.read_unary()? + 1;
    }
    if wasted >= bps {
        return Err(Error::invalid("FLAC: too many wasted bits"));
    }
    let is_wide = bps > 32;
    let bps = bps - wasted;
    if is_wide {
        wide.clear();
        wide.resize(n, 0);
    }
    match kind {
        0 => {
            let v = br.read_signed(bps);
            if is_wide {
                wide.fill(v);
            } else {
                out.fill(v as i32);
            }
        }
        1 => {
            if is_wide {
                for v in wide.iter_mut() {
                    *v = br.read_signed(bps);
                }
            } else {
                for v in out.iter_mut() {
                    *v = br.read_signed(bps) as i32;
                }
            }
        }
        8..=12 | 32..=63 => {
            let (order, lpc) = if kind >= 32 { ((kind - 31) as usize, true) } else { ((kind - 8) as usize, false) };
            if order > n {
                return Err(Error::invalid("FLAC: predictor order exceeds the block size"));
            }
            for i in 0..order {
                let v = br.read_signed(bps);
                if is_wide {
                    wide[i] = v;
                } else {
                    out[i] = v as i32;
                }
            }
            let mut coefs_rev = [0i32; 32];
            let mut shift = 0u32;
            if lpc {
                let precision = br.read(4) + 1;
                if precision == 16 {
                    return Err(Error::invalid("FLAC: invalid LPC precision"));
                }
                let s = br.read_signed(5);
                if s < 0 {
                    return Err(Error::invalid("FLAC: negative LPC shift"));
                }
                shift = s as u32;
                for i in 0..order {
                    coefs_rev[order - 1 - i] = br.read_signed(precision) as i32;
                }
            }
            decode_residual(br, n, order, &mut out[order..])?;
            if is_wide {
                for i in order..n {
                    wide[i] = out[i] as i64;
                }
                if lpc {
                    restore_lpc_wide(wide, &coefs_rev[..order], shift);
                } else {
                    restore_fixed(wide, order, i64::wrapping_add, i64::wrapping_sub);
                }
            } else if lpc {
                let abs_sum: u64 = coefs_rev[..order].iter().map(|c| c.unsigned_abs() as u64).sum();
                // |sample| < 2^(bps-1): the accumulator fits 32 bits when the bound below holds.
                let wide = bps >= 32 || abs_sum << (bps - 1) >= (1u64 << 31);
                restore_lpc(out, &coefs_rev[..order], shift, wide);
            } else {
                restore_fixed(out, order, i32::wrapping_add, i32::wrapping_sub);
            }
        }
        _ => return Err(Error::invalid("FLAC: reserved subframe type")),
    }
    if br.overrun() {
        return Err(Error::invalid("FLAC: frame is truncated"));
    }
    if wasted > 0 {
        if is_wide {
            for v in wide.iter_mut() {
                *v <<= wasted;
            }
        } else {
            for v in out.iter_mut() {
                *v = v.wrapping_shl(wasted);
            }
        }
    }
    Ok(())
}

/// Decode one complete FLAC frame (header through CRC-16) into right-justified
/// integer samples in `channels` (buffers are reused between calls). `info` supplies
/// the sample rate / depth when the frame header defers to STREAMINFO. Returns the
/// header, the sample rate and the bit depth.
pub fn decode_frame(
    data: &[u8],
    info: Option<&StreamInfo>,
    channels: &mut Vec<Vec<i32>>,
) -> Result<(FrameHeader, u32, u32)> {
    let header = match parse_frame_header(data) {
        Ok(h) => h,
        Err(Error::Eof) => return Err(Error::invalid("FLAC: truncated frame header")),
        Err(e) => return Err(e),
    };
    let sample_rate = if header.sample_rate != 0 { header.sample_rate } else { info.map_or(0, |i| i.sample_rate) };
    let bps = if header.bits_per_sample != 0 {
        header.bits_per_sample as u32
    } else {
        info.map_or(0, |i| i.bits_per_sample as u32)
    };
    if !(4..=32).contains(&bps) {
        return Err(Error::invalid("FLAC: unknown or invalid bit depth"));
    }
    let n = header.block_size as usize;
    let nch = header.channels();
    // Constant subframes can be tiny, so the allocation is only bounded by the format
    // limit (65536 samples x 8 channels).
    channels.resize_with(nch, Vec::new);
    for c in channels.iter_mut() {
        c.clear();
        c.resize(n, 0);
    }
    let mut br = Bits::new(&data[header.header_len..]);
    let mut wide: Vec<i64> = Vec::new();
    for (c, buf) in channels.iter_mut().enumerate() {
        let side = match header.channel_assignment {
            ChannelAssignment::LeftSide | ChannelAssignment::MidSide => c == 1,
            ChannelAssignment::SideRight => c == 0,
            ChannelAssignment::Independent(_) => false,
        };
        let sub_bps = bps + side as u32;
        decode_subframe(&mut br, sub_bps, buf, &mut wide)?;
    }
    // Footer: byte alignment + CRC-16 over everything before it.
    let end = header.header_len + br.byte_pos();
    if end + 2 > data.len() {
        return Err(Error::invalid("FLAC: frame is truncated"));
    }
    let stored = u16::from_be_bytes([data[end], data[end + 1]]);
    if crc16(&data[..end]) != stored {
        return Err(Error::invalid("FLAC: frame CRC-16 mismatch"));
    }
    // Undo inter-channel decorrelation.
    if bps == 32 && !matches!(header.channel_assignment, ChannelAssignment::Independent(_)) {
        // 32 bit audio: the 33 bit side channel was decoded into `wide`.
        let side = wide;
        if side.len() != n {
            return Err(Error::invalid("FLAC: internal side channel mismatch"));
        }
        let (a, b) = channels.split_at_mut(1);
        let (c0, c1) = (&mut a[0], &mut b[0]);
        match header.channel_assignment {
            ChannelAssignment::LeftSide => {
                for i in 0..n {
                    c1[i] = (c0[i] as i64 - side[i]) as i32;
                }
            }
            ChannelAssignment::SideRight => {
                for i in 0..n {
                    c0[i] = (side[i] + c1[i] as i64) as i32;
                }
            }
            _ => {
                for i in 0..n {
                    let s = side[i];
                    let m = ((c0[i] as i64) << 1) | (s & 1);
                    c0[i] = ((m + s) >> 1) as i32;
                    c1[i] = ((m - s) >> 1) as i32;
                }
            }
        }
    } else {
        match header.channel_assignment {
            ChannelAssignment::Independent(_) => {}
            ChannelAssignment::LeftSide => {
                let (a, b) = channels.split_at_mut(1);
                for (r, l) in b[0].iter_mut().zip(a[0].iter()) {
                    *r = l.wrapping_sub(*r);
                }
            }
            ChannelAssignment::SideRight => {
                let (a, b) = channels.split_at_mut(1);
                for (s, r) in a[0].iter_mut().zip(b[0].iter()) {
                    *s = s.wrapping_add(*r);
                }
            }
            ChannelAssignment::MidSide => {
                let (a, b) = channels.split_at_mut(1);
                for (m, s) in a[0].iter_mut().zip(b[0].iter_mut()) {
                    let side = *s;
                    let mid = (m.wrapping_shl(1)) | (side & 1);
                    *m = mid.wrapping_add(side) >> 1;
                    *s = mid.wrapping_sub(side) >> 1;
                }
            }
        }
    }
    Ok((header, sample_rate, bps))
}

/// The `flac` decoder: S16 output up to 16 bits per sample, S32 above; both left-justified.
pub struct FlacDecoder {
    info: Option<StreamInfo>,
    scratch: Vec<Vec<i32>>,
    pending: Option<Frame>,
    next_pts: Option<i64>,
    flushed: bool,
}

/// Decoder factory registered for [`fffmpeg_core::CodecId::Flac`].
pub fn make_decoder(params: &CodecParameters, _opts: &Options) -> Result<Box<dyn Decoder>> {
    let info = if params.extradata.is_empty() { None } else { StreamInfo::from_extradata(&params.extradata).ok() };
    Ok(Box::new(FlacDecoder { info, scratch: Vec::new(), pending: None, next_pts: None, flushed: false }))
}

impl Decoder for FlacDecoder {
    fn send_packet(&mut self, packet: &Packet) -> Result<()> {
        if packet.data.is_empty() {
            return Ok(());
        }
        let (header, sample_rate, bps) = decode_frame(&packet.data, self.info.as_ref(), &mut self.scratch)?;
        if sample_rate == 0 {
            return Err(Error::invalid("FLAC: unknown sample rate"));
        }
        let data = if bps <= 16 {
            let sh = 16 - bps;
            AudioData::S16(self.scratch.iter().map(|c| c.iter().map(|&v| (v << sh) as i16).collect()).collect())
        } else {
            let sh = 32 - bps;
            AudioData::S32(self.scratch.iter().map(|c| c.iter().map(|&v| v << sh).collect()).collect())
        };
        let tb = if packet.time_base.den != 0 && packet.time_base.num != 0 {
            packet.time_base
        } else {
            Rational::new(1, sample_rate as i64)
        };
        let pts = packet.pts.or(self.next_pts).unwrap_or(0);
        self.next_pts = Some(pts + rescale(header.block_size as i64, Rational::new(1, sample_rate as i64), tb));
        let mut frame = AudioFrame::new(data, sample_rate);
        frame.pts = Some(pts);
        frame.time_base = tb;
        self.pending = Some(Frame::Audio(frame));
        Ok(())
    }

    fn receive_frame(&mut self) -> Result<Frame> {
        match self.pending.take() {
            Some(f) => Ok(f),
            None if self.flushed => Err(Error::Eof),
            None => Err(Error::Again),
        }
    }

    fn flush(&mut self) -> Result<()> {
        self.flushed = true;
        Ok(())
    }

    fn reset(&mut self) {
        self.pending = None;
        self.next_pts = None;
        self.flushed = false;
    }
}
