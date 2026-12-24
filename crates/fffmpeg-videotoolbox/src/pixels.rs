//! Row copy / (de)interleave kernels between CoreVideo bi-planar buffers and our planar
//! frames. All safe code over slices.
//!
//! These run single threaded on purpose: measured on Apple Silicon at 1080p and 4K,
//! splitting the rows across a thread pool never beat the plain loops (the copies are
//! memory-bandwidth bound and VideoToolbox already overlaps them with its own work),
//! and under machine load it halved the throughput.

/// Copy `rows` rows of `row_bytes` bytes between buffers with different strides.
pub fn copy_rows(src: &[u8], src_stride: usize, dst: &mut [u8], dst_stride: usize, row_bytes: usize, rows: usize) {
    if rows == 0 || row_bytes == 0 {
        return;
    }
    if src_stride == row_bytes && dst_stride == row_bytes {
        let n = row_bytes * rows;
        dst[..n].copy_from_slice(&src[..n]);
        return;
    }
    let body = |(d, s): (&mut [u8], &[u8])| d[..row_bytes].copy_from_slice(&s[..row_bytes]);
    dst.chunks_mut(dst_stride).zip(src.chunks(src_stride)).take(rows).for_each(body);
}

/// Split interleaved 8-bit `UVUV..` rows into separate U and V planes (tight strides `cw`).
pub fn deinterleave8(src: &[u8], src_stride: usize, u: &mut [u8], v: &mut [u8], cw: usize, rows: usize) {
    if rows == 0 || cw == 0 {
        return;
    }
    let body = |((ur, vr), s): ((&mut [u8], &mut [u8]), &[u8])| {
        for ((p, a), b) in s[..cw * 2].chunks_exact(2).zip(ur.iter_mut()).zip(vr.iter_mut()) {
            *a = p[0];
            *b = p[1];
        }
    };
    u.chunks_exact_mut(cw).zip(v.chunks_exact_mut(cw)).zip(src.chunks(src_stride)).take(rows).for_each(body);
}

/// Merge separate 8-bit U and V planes into interleaved `UVUV..` rows.
#[allow(clippy::too_many_arguments)]
pub fn interleave8(
    u: &[u8],
    u_stride: usize,
    v: &[u8],
    v_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    cw: usize,
    rows: usize,
) {
    if rows == 0 || cw == 0 {
        return;
    }
    let body = |((d, ur), vr): ((&mut [u8], &[u8]), &[u8])| {
        for ((p, a), b) in d[..cw * 2].chunks_exact_mut(2).zip(ur[..cw].iter()).zip(vr[..cw].iter()) {
            p[0] = *a;
            p[1] = *b;
        }
    };
    dst.chunks_mut(dst_stride).zip(u.chunks(u_stride)).zip(v.chunks(v_stride)).take(rows).for_each(body);
}

/// Copy rows of 16-bit little-endian samples, shifting each sample right (`shift > 0`:
/// MSB-aligned 10-bit → LSB-aligned) or left (`shift < 0`).
pub fn shift_rows16(
    src: &[u8],
    src_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    samples: usize,
    rows: usize,
    shift: i32,
) {
    if rows == 0 || samples == 0 {
        return;
    }
    let body = |(d, s): (&mut [u8], &[u8])| {
        let it = d[..samples * 2].chunks_exact_mut(2).zip(s[..samples * 2].chunks_exact(2));
        if shift >= 0 {
            for (o, i) in it {
                o.copy_from_slice(&(u16::from_le_bytes([i[0], i[1]]) >> shift).to_le_bytes());
            }
        } else {
            for (o, i) in it {
                o.copy_from_slice(&(u16::from_le_bytes([i[0], i[1]]) << (-shift)).to_le_bytes());
            }
        }
    };
    dst.chunks_mut(dst_stride).zip(src.chunks(src_stride)).take(rows).for_each(body);
}

/// Split interleaved 16-bit `UVUV..` rows into planar U / V (tight strides), shifting right.
#[allow(clippy::too_many_arguments)]
pub fn deinterleave16(src: &[u8], src_stride: usize, u: &mut [u8], v: &mut [u8], cw: usize, rows: usize, shift: u32) {
    if rows == 0 || cw == 0 {
        return;
    }
    let body = |((ur, vr), s): ((&mut [u8], &mut [u8]), &[u8])| {
        for ((p, a), b) in s[..cw * 4].chunks_exact(4).zip(ur.chunks_exact_mut(2)).zip(vr.chunks_exact_mut(2)) {
            a.copy_from_slice(&(u16::from_le_bytes([p[0], p[1]]) >> shift).to_le_bytes());
            b.copy_from_slice(&(u16::from_le_bytes([p[2], p[3]]) >> shift).to_le_bytes());
        }
    };
    u.chunks_exact_mut(cw * 2).zip(v.chunks_exact_mut(cw * 2)).zip(src.chunks(src_stride)).take(rows).for_each(body);
}

/// Merge planar 16-bit U / V into interleaved rows, shifting left.
#[allow(clippy::too_many_arguments)]
pub fn interleave16(
    u: &[u8],
    u_stride: usize,
    v: &[u8],
    v_stride: usize,
    dst: &mut [u8],
    dst_stride: usize,
    cw: usize,
    rows: usize,
    shift: u32,
) {
    if rows == 0 || cw == 0 {
        return;
    }
    let body = |((d, ur), vr): ((&mut [u8], &[u8]), &[u8])| {
        for ((p, a), b) in
            d[..cw * 4].chunks_exact_mut(4).zip(ur[..cw * 2].chunks_exact(2)).zip(vr[..cw * 2].chunks_exact(2))
        {
            p[..2].copy_from_slice(&(u16::from_le_bytes([a[0], a[1]]) << shift).to_le_bytes());
            p[2..].copy_from_slice(&(u16::from_le_bytes([b[0], b[1]]) << shift).to_le_bytes());
        }
    };
    dst.chunks_mut(dst_stride).zip(u.chunks(u_stride)).zip(v.chunks(v_stride)).take(rows).for_each(body);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleave_round_trip() {
        {
            let (cw, rows, stride) = (7usize, 5usize, 20usize);
            let u: Vec<u8> = (0..cw * rows).map(|i| i as u8).collect();
            let v: Vec<u8> = (0..cw * rows).map(|i| 200 - i as u8).collect();
            let mut uv = vec![0xeeu8; stride * (rows - 1) + cw * 2];
            interleave8(&u, cw, &v, cw, &mut uv, stride, cw, rows);
            assert_eq!(&uv[stride..stride + 4], &[u[cw], v[cw], u[cw + 1], v[cw + 1]]);
            assert_eq!(uv[cw * 2], 0xee, "padding must stay untouched");
            let (mut u2, mut v2) = (vec![0u8; cw * rows], vec![0u8; cw * rows]);
            deinterleave8(&uv, stride, &mut u2, &mut v2, cw, rows);
            assert_eq!((u2, v2), (u.clone(), v.clone()));

            let u16s: Vec<u8> = (0..cw * rows).flat_map(|i| ((i * 13 % 1024) as u16).to_le_bytes()).collect();
            let v16s: Vec<u8> = (0..cw * rows).flat_map(|i| ((1023 - i * 7 % 1024) as u16).to_le_bytes()).collect();
            let stride16 = cw * 4 + 8;
            let mut uv16 = vec![0u8; stride16 * (rows - 1) + cw * 4];
            interleave16(&u16s, cw * 2, &v16s, cw * 2, &mut uv16, stride16, cw, rows, 6);
            assert_eq!(u16::from_le_bytes([uv16[0], uv16[1]]), u16::from_le_bytes([u16s[0], u16s[1]]) << 6);
            let (mut ub, mut vb) = (vec![0u8; cw * rows * 2], vec![0u8; cw * rows * 2]);
            deinterleave16(&uv16, stride16, &mut ub, &mut vb, cw, rows, 6);
            assert_eq!((ub, vb), (u16s.clone(), v16s.clone()));

            let mut y16 = vec![0u8; stride16 * (rows - 1) + cw * 2];
            shift_rows16(&u16s, cw * 2, &mut y16, stride16, cw, rows, -6);
            let mut back = vec![0u8; cw * rows * 2];
            shift_rows16(&y16, stride16, &mut back, cw * 2, cw, rows, 6);
            assert_eq!(back, u16s);

            let mut y = vec![0u8; stride * (rows - 1) + cw];
            copy_rows(&u, cw, &mut y, stride, cw, rows);
            let mut y2 = vec![0u8; cw * rows];
            copy_rows(&y, stride, &mut y2, cw, cw, rows);
            assert_eq!(y2, u);
        }
    }
}
