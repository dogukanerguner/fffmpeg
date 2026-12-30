//! CAVLC residual block parsing (ITU-T H.264 clause 9.2).
use crate::ctx::{Ctx, R};
use crate::vlc::tables;

/// What the number of coefficients of a block is predicted from.
#[derive(Clone, Copy)]
pub enum Nc {
    /// The neighbours of this entry of `nnz_cache`.
    Near(usize),
    /// The same in `nnzc_cache` of Cb (0) or Cr (1).
    NearC(usize, usize),
    /// Nothing: chroma DC of 4:2:0, of 4:2:2.
    Dc420,
    Dc422,
}

/// Store a coefficient: `X` as `i32`, else as `i16`.
///
/// # Safety
/// `out` must be valid for a write of that type at index `pos`.
#[inline(always)]
pub unsafe fn put_coef<const X: bool>(out: *mut i16, pos: usize, v: i32) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        if X {
            *(out as *mut i32).add(pos) = v;
        } else {
            *out.add(pos) = v as i16;
        }
    }
}

impl Ctx {
    /// Parse one residual block.
    ///
    /// * `nc`: selects the VLC table.
    /// * `scan`: positions for coefficients `0..max_coeff`.
    /// * `qmul`: dequantisation factors by position, or null to store raw levels.
    ///
    /// Returns the number of non-zero coefficients.
    ///
    /// # Safety
    /// `out` must be valid for every position in `scan`; `qmul` (if not null) too. With
    /// `X` it points to `i32` values.
    #[inline(always)]
    pub unsafe fn cavlc_residual<const X: bool>(
        &mut self,
        nc: Nc,
        out: *mut i16,
        scan: &[u8],
        qmul: *const i32,
        max_coeff: usize,
    ) -> R<usize> {
        let t = tables();
        let br = &mut self.br;
        let near = |c: &[u8], idx: usize| Some(c[idx - 1] as usize + c[idx - 8] as usize);
        let sum = match nc {
            Nc::Near(idx) => near(&self.nnz_cache, idx),
            Nc::NearC(p, idx) => near(&self.nnzc_cache[p], idx),
            _ => None,
        };
        let token = match sum {
            Some(s) => {
                let n = (if s < 64 { (s + 1) >> 1 } else { s }) & 31;
                let tab = match n {
                    0 | 1 => 0,
                    2 | 3 => 1,
                    4..=7 => 2,
                    _ => 3,
                };
                t.coeff_token[tab].get(br)
            }
            None if matches!(nc, Nc::Dc422) => t.chroma422_dc_token.get(br),
            None => t.chroma_dc_token.get(br),
        }
        .ok_or("invalid coeff_token")? as usize;
        let total = token >> 2;
        let trailing = token & 3;
        if total == 0 {
            return Ok(0);
        }
        if total > max_coeff {
            return Err("too many coefficients in a block");
        }

        let mut level = [0i32; 16];
        // Trailing ones: one sign bit each.
        let signs = br.peek(3);
        for (i, l) in level.iter_mut().enumerate().take(trailing) {
            *l = 1 - 2 * ((signs >> (2 - i)) & 1) as i32;
        }
        br.skip(trailing as u32);

        let mut suffix_len = if total > 10 && trailing < 3 { 1u32 } else { 0 };
        for i in trailing..total {
            let prefix = br.peek32().leading_zeros();
            if prefix > 25 {
                return Err("invalid level prefix");
            }
            br.skip(prefix + 1);
            let mut code = (prefix.min(15) << suffix_len) as i32;
            if suffix_len > 0 || prefix >= 14 {
                let size = if prefix == 14 && suffix_len == 0 {
                    4
                } else if prefix >= 15 {
                    prefix - 3
                } else {
                    suffix_len
                };
                code += br.read(size) as i32;
            }
            if prefix >= 15 && suffix_len == 0 {
                code += 15;
            }
            if prefix >= 16 {
                code += (1 << (prefix - 3)) - 4096;
            }
            if i == trailing && trailing < 3 {
                code += 2;
            }
            let v = if code & 1 == 0 { (code + 2) >> 1 } else { (-code - 1) >> 1 };
            level[i] = v;
            if suffix_len == 0 {
                suffix_len = 1;
            }
            if v.unsigned_abs() > (3u32 << (suffix_len - 1)) && suffix_len < 6 {
                suffix_len += 1;
            }
        }

        let mut zeros_left = if total < max_coeff {
            let vlc = match nc {
                Nc::Dc420 => &t.chroma_dc_total_zeros[total - 1],
                Nc::Dc422 => &t.chroma422_dc_total_zeros[total - 1],
                _ => &t.total_zeros[total - 1],
            };
            vlc.get(br).ok_or("invalid total_zeros")? as usize
        } else {
            0
        };
        if total + zeros_left > max_coeff {
            return Err("coefficients beyond the end of a block");
        }

        // Coefficients are transmitted from the highest frequency down.
        let mut pos = total + zeros_left - 1;
        let store = |pos: usize, v: i32| {
            // SAFETY: `pos < max_coeff <= scan.len()`; the caller vouches for `out` / `qmul`.
            unsafe {
                let p = *scan.get_unchecked(pos) as usize;
                let v = if qmul.is_null() { v } else { v.wrapping_mul(*qmul.add(p)).wrapping_add(32) >> 6 };
                put_coef::<X>(out, p, v);
            }
        };
        store(pos, level[0]);
        for &l in level.iter().take(total).skip(1) {
            if zeros_left > 0 {
                let run = t.run[zeros_left.min(7) - 1].get(br).ok_or("invalid run_before")? as usize;
                if run > zeros_left {
                    return Err("run_before exceeds the remaining zeros");
                }
                zeros_left -= run;
                pos -= run;
            }
            pos -= 1;
            store(pos, l);
        }
        Ok(total)
    }
}
