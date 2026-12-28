//! Randomised comparison of the SIMD kernels (NEON on aarch64; on x86-64 every
//! tier the running CPU supports) against the scalar reference, including
//! guard-page checks of the documented read margins and checks that nothing
//! outside the destination block is written.
#![cfg(all(
    any(target_arch = "aarch64", target_arch = "x86_64"),
    any(target_os = "macos", target_os = "linux", target_os = "windows")
))]
#![allow(clippy::needless_range_loop, clippy::type_complexity)]

use fffmpeg_h264dsp::{scalar, Dsp};

/// The kernel tables under test, with a name for messages.
fn simd_tables() -> Vec<(String, Dsp)> {
    #[cfg(target_arch = "aarch64")]
    {
        vec![("neon".to_string(), Dsp::neon())]
    }
    #[cfg(target_arch = "x86_64")]
    {
        use fffmpeg_core::cpu::{self, Tier};
        // SSE4.1 uses the SSSE3 table.
        let tiers: Vec<Tier> = cpu::available().filter(|t| !matches!(t, Tier::Scalar | Tier::Sse41)).collect();
        assert!(tiers.contains(&Tier::Sse2));
        for t in [Tier::Ssse3, Tier::Avx2] {
            if !tiers.contains(&t) {
                println!("this CPU has no {}: its kernels are not tested", t.name());
            }
        }
        tiers.into_iter().map(|t| (t.name().to_string(), Dsp::x86(t))).collect()
    }
}

// --- deterministic RNG -----------------------------------------------------

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: u32) -> u32 {
        (((self.next() >> 32) * n as u64) >> 32) as u32
    }
    fn range(&mut self, lo: i32, hi: i32) -> i32 {
        lo + self.below((hi - lo + 1) as u32) as i32
    }
    /// Fills `buf` with one of several pixel distributions.
    fn pixels(&mut self, buf: &mut [u8]) {
        match self.below(8) {
            0 => buf.iter_mut().for_each(|v| *v = if self.next() & 1 == 0 { 0 } else { 255 }),
            1 => buf.fill(255),
            2 => buf.fill(0),
            3 => {
                // Smooth random walk: makes the deblocking conditions fire.
                let mut v = self.range(0, 255);
                for b in buf.iter_mut() {
                    v = (v + self.range(-3, 3)).clamp(0, 255);
                    *b = v as u8;
                }
            }
            4 => {
                let base = self.range(0, 255);
                let amp = self.range(1, 12);
                for b in buf.iter_mut() {
                    *b = (base + self.range(-amp, amp)).clamp(0, 255) as u8;
                }
            }
            _ => buf.iter_mut().for_each(|v| *v = self.next() as u8),
        }
    }
}

// --- guard pages -----------------------------------------------------------

mod guard {
    #[cfg(unix)]
    mod sys {
        use std::ffi::c_void;
        extern "C" {
            fn mmap(a: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
            fn mprotect(a: *mut c_void, len: usize, prot: i32) -> i32;
            fn munmap(a: *mut c_void, len: usize) -> i32;
            fn getpagesize() -> i32;
        }
        const PROT_NONE: i32 = 0;
        const PROT_RW: i32 = 3;
        const MAP_PRIVATE: i32 = 2;
        #[cfg(target_os = "macos")]
        const MAP_ANON: i32 = 0x1000;
        #[cfg(target_os = "linux")]
        const MAP_ANON: i32 = 0x20;

        pub unsafe fn page_size() -> usize {
            getpagesize() as usize
        }
        /// Maps `len` bytes read/write.
        pub unsafe fn map(len: usize) -> *mut u8 {
            let map = mmap(std::ptr::null_mut(), len, PROT_RW, MAP_PRIVATE | MAP_ANON, -1, 0) as *mut u8;
            assert!(!map.is_null() && map as isize != -1, "mmap failed");
            map
        }
        /// Makes `len` bytes at `p` inaccessible.
        pub unsafe fn protect(p: *mut u8, len: usize) {
            assert_eq!(mprotect(p as *mut c_void, len, PROT_NONE), 0);
        }
        pub unsafe fn unmap(p: *mut u8, len: usize) {
            munmap(p as *mut c_void, len);
        }
    }

    #[cfg(windows)]
    mod sys {
        use std::ffi::c_void;
        extern "system" {
            fn VirtualAlloc(addr: *mut c_void, size: usize, kind: u32, protect: u32) -> *mut c_void;
            fn VirtualProtect(addr: *mut c_void, size: usize, protect: u32, old: *mut u32) -> i32;
            fn VirtualFree(addr: *mut c_void, size: usize, kind: u32) -> i32;
        }
        const MEM_COMMIT: u32 = 0x1000;
        const MEM_RESERVE: u32 = 0x2000;
        const MEM_RELEASE: u32 = 0x8000;
        const PAGE_NOACCESS: u32 = 0x01;
        const PAGE_READWRITE: u32 = 0x04;

        pub unsafe fn page_size() -> usize {
            4096
        }
        pub unsafe fn map(len: usize) -> *mut u8 {
            let map = VirtualAlloc(std::ptr::null_mut(), len, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) as *mut u8;
            assert!(!map.is_null(), "VirtualAlloc failed");
            map
        }
        pub unsafe fn protect(p: *mut u8, len: usize) {
            let mut old = 0u32;
            assert_ne!(VirtualProtect(p as *mut c_void, len, PAGE_NOACCESS, &mut old), 0);
        }
        pub unsafe fn unmap(p: *mut u8, _len: usize) {
            VirtualFree(p as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// A read/write region with an inaccessible page directly before `start`
    /// and directly after `end`.
    pub struct Guarded {
        map: *mut u8,
        total: usize,
        pub start: *mut u8,
        pub end: *mut u8,
    }

    impl Guarded {
        pub fn new(min_len: usize) -> Self {
            unsafe {
                let ps = sys::page_size();
                let pages = min_len.div_ceil(ps);
                let total = (pages + 2) * ps;
                let map = sys::map(total);
                sys::protect(map, ps);
                sys::protect(map.add((pages + 1) * ps), ps);
                Guarded { map, total, start: map.add(ps), end: map.add((pages + 1) * ps) }
            }
        }
        /// A region of `len` bytes touching the trailing (`at_end`) or the
        /// leading guard page.
        #[allow(clippy::mut_from_ref)]
        pub fn region(&self, len: usize, at_end: bool) -> &mut [u8] {
            unsafe {
                assert!(len <= self.end as usize - self.start as usize);
                let p = if at_end { self.end.sub(len) } else { self.start };
                std::slice::from_raw_parts_mut(p, len)
            }
        }
    }

    impl Drop for Guarded {
        fn drop(&mut self) {
            unsafe {
                sys::unmap(self.map, self.total);
            }
        }
    }
}

use guard::Guarded;

const STRIDE: usize = 48;
const PAD: usize = 8; // guard band around destination blocks

/// Destination buffer with guard bands; returns (buffer, offset of block).
fn dst_buf(rng: &mut Rng, h: usize) -> (Vec<u8>, usize) {
    let mut v = vec![0u8; (h + 2 * PAD) * STRIDE];
    rng.pixels(&mut v);
    (v, PAD * STRIDE + PAD)
}

fn assert_outside_untouched(init: &[u8], got: &[u8], off: usize, w: usize, h: usize, what: &str) {
    for (i, (&a, &b)) in init.iter().zip(got).enumerate() {
        let (y, x) = (i / STRIDE, i % STRIDE);
        let inside = (PAD..PAD + h).contains(&y) && (PAD..PAD + w).contains(&x);
        if !inside {
            assert_eq!(a, b, "{what}: write outside block at x={x} y={y}");
        }
    }
    let _ = off;
}

// --- qpel ------------------------------------------------------------------

#[test]
fn qpel_all_positions() {
    for (tier, n) in simd_tables() {
        println!("qpel_all_positions: {tier}");
        qpel_all_positions_tier(n);
    }
}

fn qpel_all_positions_tier(n: Dsp) {
    let s = Dsp::scalar();
    let g = Guarded::new(64 * STRIDE);
    let mut rng = Rng(0x1234_5678_9ABC_DEF1);
    let mut tables: Vec<(String, _, _, usize, usize)> = Vec::new();
    for (i, wh) in [(16, 16), (8, 8), (4, 4)].iter().enumerate() {
        tables.push((format!("put {wh:?}"), s.put_qpel[i], n.put_qpel[i], wh.0, wh.1));
        tables.push((format!("avg {wh:?}"), s.avg_qpel[i], n.avg_qpel[i], wh.0, wh.1));
    }
    for (i, wh) in [(16, 8), (8, 16), (8, 4), (4, 8)].iter().enumerate() {
        tables.push((format!("put {wh:?}"), s.put_qpel_rect[i], n.put_qpel_rect[i], wh.0, wh.1));
        tables.push((format!("avg {wh:?}"), s.avg_qpel_rect[i], n.avg_qpel_rect[i], wh.0, wh.1));
    }
    for (name, st, nt, w, h) in &tables {
        let (w, h) = (*w, *h);
        for pos in 0..16 {
            let (mx, my) = (pos & 3, pos >> 2);
            // Exactly the documented readable region.
            let (l, r) = if mx != 0 { (2, 3) } else { (0, 0) };
            let (t, b) = if my != 0 { (2, 3) } else { (0, 0) };
            let len = (h - 1 + t + b) * STRIDE + l + w + r;
            for iter in 0..120 {
                let region = g.region(len, iter & 1 == 0);
                rng.pixels(region);
                let src = unsafe { region.as_ptr().add(t * STRIDE + l) };
                let (init, off) = dst_buf(&mut rng, h);
                let mut ds = init.clone();
                let mut dn = init.clone();
                unsafe {
                    st[pos](ds.as_mut_ptr().add(off), src, STRIDE as isize);
                    nt[pos](dn.as_mut_ptr().add(off), src, STRIDE as isize);
                }
                assert_eq!(ds, dn, "{name} mx={mx} my={my} iter={iter}");
                assert_outside_untouched(&init, &dn, off, w, h, name);
            }
        }
    }
}

// --- chroma ----------------------------------------------------------------

#[test]
fn chroma_all_fractions() {
    for (tier, n) in simd_tables() {
        println!("chroma_all_fractions: {tier}");
        chroma_all_fractions_tier(n);
    }
}

fn chroma_all_fractions_tier(n: Dsp) {
    let s = Dsp::scalar();
    let g = Guarded::new(64 * STRIDE);
    let mut rng = Rng(0xC0FF_EE00_1234_5678);
    for (i, &w) in [8usize, 4, 2].iter().enumerate() {
        for avg in [false, true] {
            let (sf, nf) = if avg { (s.avg_chroma[i], n.avg_chroma[i]) } else { (s.put_chroma[i], n.put_chroma[i]) };
            for h in 1..=16usize {
                for my in 0..8 {
                    for mx in 0..8 {
                        let cols = w + (mx != 0) as usize;
                        let rows = h + (my != 0) as usize;
                        let len = (rows - 1) * STRIDE + cols;
                        for iter in 0..6 {
                            let region = g.region(len, iter & 1 == 0);
                            rng.pixels(region);
                            let (init, off) = dst_buf(&mut rng, h);
                            let mut ds = init.clone();
                            let mut dn = init.clone();
                            unsafe {
                                sf(ds.as_mut_ptr().add(off), region.as_ptr(), STRIDE as isize, h as i32, mx, my);
                                nf(dn.as_mut_ptr().add(off), region.as_ptr(), STRIDE as isize, h as i32, mx, my);
                            }
                            assert_eq!(ds, dn, "chroma w={w} avg={avg} h={h} mx={mx} my={my}");
                            assert_outside_untouched(&init, &dn, off, w, h, "chroma");
                        }
                    }
                }
            }
        }
    }
}

// --- weighted prediction ---------------------------------------------------

#[test]
fn weight_full_domain() {
    for (tier, n) in simd_tables() {
        println!("weight_full_domain: {tier}");
        weight_full_domain_tier(n);
    }
}

fn weight_full_domain_tier(n: Dsp) {
    let s = Dsp::scalar();
    let mut rng = Rng(0xDEAD_BEEF_0BAD_F00D);
    for (i, &w) in [16usize, 8, 4, 2].iter().enumerate() {
        for ld in 0..=7 {
            for weight in -128..=128 {
                for iter in 0..4 {
                    let offset = match iter {
                        0 => rng.range(-128, 127),
                        1 => *[-128, 127, 0, -1, 1, 255, -255, 256, -256].get(rng.below(9) as usize).unwrap(),
                        2 => rng.range(-300, 300),
                        _ => rng.range(-32768, 32767),
                    };
                    let h = *[2usize, 4, 8, 16, 1, 3].get(rng.below(6) as usize).unwrap();
                    let (init, off) = dst_buf(&mut rng, h);
                    let mut ds = init.clone();
                    let mut dn = init.clone();
                    unsafe {
                        (s.weight[i])(ds.as_mut_ptr().add(off), STRIDE as isize, h as i32, ld, weight, offset);
                        (n.weight[i])(dn.as_mut_ptr().add(off), STRIDE as isize, h as i32, ld, weight, offset);
                    }
                    assert_eq!(ds, dn, "weight w={w} ld={ld} weight={weight} offset={offset}");
                    assert_outside_untouched(&init, &dn, off, w, h, "weight");
                }
            }
        }
    }
}

#[test]
fn biweight_full_domain() {
    for (tier, n) in simd_tables() {
        println!("biweight_full_domain: {tier}");
        biweight_full_domain_tier(n);
    }
}

fn biweight_full_domain_tier(n: Dsp) {
    let s = Dsp::scalar();
    let g = Guarded::new(64 * STRIDE);
    let mut rng = Rng(0xFEED_FACE_CAFE_BABE);
    let edge = [-128, -127, -65, -64, -1, 0, 1, 31, 32, 63, 64, 127, 128];
    for (i, &w) in [16usize, 8, 4, 2].iter().enumerate() {
        for ld in 0..=7 {
            for iter in 0..4000 {
                let (wd, ws) = match iter % 4 {
                    0 => (edge[rng.below(13) as usize], edge[rng.below(13) as usize]),
                    1 => {
                        // Implicit weights: ws in -64..=128, wd = 64 - ws.
                        let ws = rng.range(-64, 128);
                        (64 - ws, ws)
                    }
                    _ => (rng.range(-128, 128), rng.range(-128, 128)),
                };
                let offset = match iter % 5 {
                    0 => rng.range(-128, 127),
                    1 => 0,
                    2 => *[255, -255, 256, -256, 1, -1].get(rng.below(6) as usize).unwrap(),
                    3 => rng.range(-300, 300),
                    _ => rng.range(-32768, 32767),
                };
                let h = *[2usize, 4, 8, 16, 1, 5].get(rng.below(6) as usize).unwrap();
                let len = (h - 1) * STRIDE + w;
                let region = g.region(len, iter & 1 == 0);
                rng.pixels(region);
                let (init, off) = dst_buf(&mut rng, h);
                let mut ds = init.clone();
                let mut dn = init.clone();
                unsafe {
                    (s.biweight[i])(
                        ds.as_mut_ptr().add(off),
                        region.as_ptr(),
                        STRIDE as isize,
                        h as i32,
                        ld,
                        wd,
                        ws,
                        offset,
                    );
                    (n.biweight[i])(
                        dn.as_mut_ptr().add(off),
                        region.as_ptr(),
                        STRIDE as isize,
                        h as i32,
                        ld,
                        wd,
                        ws,
                        offset,
                    );
                }
                assert_eq!(ds, dn, "biweight w={w} ld={ld} wd={wd} ws={ws} offset={offset}");
                assert_outside_untouched(&init, &dn, off, w, h, "biweight");
            }
        }
    }
}

// --- inverse transforms ----------------------------------------------------

/// Random coefficient block with a random magnitude profile.
fn coeffs(rng: &mut Rng, b: &mut [i16]) {
    b.fill(0);
    let kind = rng.below(6);
    let bits = rng.range(1, 15);
    let amp = (1i32 << bits) - 1;
    for (i, v) in b.iter_mut().enumerate() {
        let keep = match kind {
            0 => true,
            1 => rng.below(4) == 0,
            2 => i < 3,
            3 => rng.below(16) == 0,
            _ => rng.below(2) == 0,
        };
        if keep {
            *v = if kind == 5 && rng.below(4) == 0 {
                // Exact extremes.
                [i16::MIN, i16::MAX, -1, 1][rng.below(4) as usize]
            } else {
                rng.range(-amp - 1, amp) as i16
            };
        }
    }
    if kind == 3 {
        let n = b.len() as u32;
        b[rng.below(n) as usize] = rng.range(-32768, 32767) as i16;
    }
}

fn transpose(b: &[i16], n: usize) -> Vec<i16> {
    let mut t = vec![0i16; n * n];
    for y in 0..n {
        for x in 0..n {
            t[x * n + y] = b[y * n + x];
        }
    }
    t
}

#[test]
fn idct_matches_on_16bit_domain() {
    for (tier, n) in simd_tables() {
        println!("idct_matches_on_16bit_domain: {tier}");
        idct_matches_on_16bit_domain_tier(n);
    }
}

fn idct_matches_on_16bit_domain_tier(n: Dsp) {
    let s = Dsp::scalar();
    let mut rng = Rng(0x0123_4567_89AB_CDEF);
    for &size in &[4usize, 8] {
        let nn = size * size;
        let (sf, nf, sft, nft) = if size == 4 {
            (s.idct4_add, n.idct4_add, s.idct4_add_tr, n.idct4_add_tr)
        } else {
            (s.idct8_add, n.idct8_add, s.idct8_add_tr, n.idct8_add_tr)
        };
        let (mut in_domain, mut large_in_domain, mut out_domain, mut out_mismatch) = (0, 0, 0, 0);
        for _ in 0..400_000 {
            let mut blk = vec![0i16; nn + 16];
            coeffs(&mut rng, &mut blk[8..8 + nn]);
            blk[..8].fill(0x5A5A);
            blk[8 + nn..].fill(0x5A5A);
            let fits = if size == 4 {
                scalar::idct4_fits_i16(blk[8..24].try_into().unwrap())
            } else {
                scalar::idct8_fits_i16(blk[8..72].try_into().unwrap())
            };
            let max = blk[8..8 + nn].iter().map(|v| v.unsigned_abs()).max().unwrap();
            let (init, off) = dst_buf(&mut rng, size);
            for tr in [false, true] {
                let mut bs = if tr {
                    let mut t = blk.clone();
                    t[8..8 + nn].copy_from_slice(&transpose(&blk[8..8 + nn], size));
                    t
                } else {
                    blk.clone()
                };
                let mut bn = bs.clone();
                let mut ds = init.clone();
                let mut dn = init.clone();
                unsafe {
                    (if tr { sft } else { sf })(ds.as_mut_ptr().add(off), STRIDE as isize, bs.as_mut_ptr().add(8));
                    (if tr { nft } else { nf })(dn.as_mut_ptr().add(off), STRIDE as isize, bn.as_mut_ptr().add(8));
                }
                // Block zeroed, neighbours of the block untouched.
                assert!(bn[8..8 + nn].iter().all(|&v| v == 0));
                assert!(bn[..8].iter().chain(&bn[8 + nn..]).all(|&v| v == 0x5A5A));
                assert_eq!(bs, bn);
                assert_outside_untouched(&init, &dn, off, size, size, "idct");
                if fits {
                    assert_eq!(ds, dn, "idct{size} tr={tr} block={:?}", &blk[8..8 + nn]);
                } else if ds != dn {
                    out_mismatch += 1;
                }
                if !tr {
                    // The transposed entry must equal the plain one (reference).
                    let mut b2 = blk.clone();
                    let mut d2 = init.clone();
                    unsafe { sf(d2.as_mut_ptr().add(off), STRIDE as isize, b2.as_mut_ptr().add(8)) };
                    assert_eq!(d2, ds);
                } else {
                    let mut b2 = blk.clone();
                    let mut d2 = init.clone();
                    unsafe { sf(d2.as_mut_ptr().add(off), STRIDE as isize, b2.as_mut_ptr().add(8)) };
                    assert_eq!(d2, ds, "scalar transposed entry differs");
                }
            }
            if fits {
                in_domain += 1;
                if max >= 4096 {
                    large_in_domain += 1;
                }
            } else {
                out_domain += 1;
            }
        }
        println!(
            "idct{size}: {in_domain} in-domain blocks ({large_in_domain} with |coef| >= 4096) all equal; \
             {out_domain} out-of-domain blocks, {out_mismatch} of their runs differ"
        );
        assert!(in_domain > 100_000 && large_in_domain > 5_000);
    }
}

#[test]
fn idct_dc_any_value() {
    for (tier, n) in simd_tables() {
        println!("idct_dc_any_value: {tier}");
        idct_dc_any_value_tier(n);
    }
}

fn idct_dc_any_value_tier(n: Dsp) {
    let s = Dsp::scalar();
    let mut rng = Rng(0x1111_2222_3333_4444);
    for &size in &[4usize, 8] {
        let (sf, nf) = if size == 4 { (s.idct4_dc_add, n.idct4_dc_add) } else { (s.idct8_dc_add, n.idct8_dc_add) };
        for dc in i16::MIN..=i16::MAX {
            let (init, off) = dst_buf(&mut rng, size);
            let mut ds = init.clone();
            let mut dn = init.clone();
            let mut bs = [dc, 0x1234];
            let mut bn = [dc, 0x1234];
            unsafe {
                sf(ds.as_mut_ptr().add(off), STRIDE as isize, bs.as_mut_ptr());
                nf(dn.as_mut_ptr().add(off), STRIDE as isize, bn.as_mut_ptr());
            }
            assert_eq!(ds, dn, "idct{size}_dc dc={dc}");
            assert_eq!(bn, [0, 0x1234]);
            assert_outside_untouched(&init, &dn, off, size, size, "idct dc");
        }
    }
}

// --- deblocking ------------------------------------------------------------

fn pick_ab(rng: &mut Rng) -> (i32, i32) {
    let a = match rng.below(6) {
        0 => 0,
        1 => 255,
        2 => rng.range(1, 8),
        _ => rng.range(0, 255),
    };
    let b = match rng.below(6) {
        0 => 0,
        1 => 255,
        2 => rng.range(1, 4),
        3 => rng.range(0, 255),
        _ => rng.range(0, 18),
    };
    (a, b)
}

fn pick_tc0(rng: &mut Rng, max: i32) -> [i8; 4] {
    let mut t = [0i8; 4];
    for v in t.iter_mut() {
        *v = match rng.below(8) {
            0 => -1,
            1 => 0,
            2 => max as i8,
            3 => -128,
            4 => rng.range(-128, max) as i8,
            _ => rng.range(0, 25) as i8,
        };
    }
    if rng.below(16) == 0 {
        t = [-1; 4];
    }
    t
}

/// Runs one edge filter inside a guarded region that covers exactly the
/// samples the kernel may touch, and compares with the reference.
#[allow(clippy::too_many_arguments)]
fn deblock_case(
    g: &Guarded,
    rng: &mut Rng,
    name: &str,
    vertical_edge: bool,
    lines: usize,  // samples along the edge
    before: usize, // samples readable before the edge
    after: usize,  // samples readable after the edge
    iter: usize,
    run_s: &dyn Fn(*mut u8),
    run_n: &dyn Fn(*mut u8),
) {
    // Region: for a horizontal edge, rows -before..after of `lines` samples;
    // for a vertical edge, `lines` rows of columns -before..after.
    let (len, pix_off) = if vertical_edge {
        ((lines - 1) * STRIDE + before + after, before)
    } else {
        ((before + after - 1) * STRIDE + lines, before * STRIDE)
    };
    let region = g.region(len, iter & 1 == 0);
    rng.pixels(region);
    if rng.below(3) == 0 {
        // Make every line a clean step so that most lanes are filtered.
        let (a, b) = (rng.range(0, 255), rng.range(-12, 12));
        for i in 0..len {
            let (y, x) = (i / STRIDE, i % STRIDE);
            let k = if vertical_edge { x } else { y };
            let v = if k < before { a } else { a + b };
            region[i] = (v + rng.range(-1, 1)).clamp(0, 255) as u8;
        }
    }
    let mut reference = region.to_vec();
    let init = reference.clone();
    run_s(unsafe { reference.as_mut_ptr().add(pix_off) });
    run_n(unsafe { region.as_mut_ptr().add(pix_off) });
    assert_eq!(&reference[..], &region[..], "{name} iter={iter}");
    // Bytes between the lines (vertical edge) must be untouched.
    if vertical_edge {
        for i in 0..len {
            if i % STRIDE >= before + after {
                assert_eq!(region[i], init[i], "{name}: stray write");
            }
        }
    } else {
        for i in 0..len {
            if i % STRIDE >= lines {
                assert_eq!(region[i], init[i], "{name}: stray write");
            }
        }
    }
}

#[test]
fn deblock_all() {
    for (tier, n) in simd_tables() {
        println!("deblock_all: {tier}");
        deblock_all_tier(n);
    }
}

fn deblock_all_tier(n: Dsp) {
    let s = Dsp::scalar();
    let g = Guarded::new(64 * STRIDE);
    let mut rng = Rng(0xABCD_EF01_2345_6789);
    let st = STRIDE as isize;
    for iter in 0..60_000 {
        let (alpha, beta) = pick_ab(&mut rng);
        // Luma tc0 <= 125, chroma tc0 <= 126 (documented domain).
        let tl = pick_tc0(&mut rng, 125);
        let tc = pick_tc0(&mut rng, 126);
        unsafe {
            deblock_case(
                &g,
                &mut rng,
                "luma_v",
                false,
                16,
                3,
                3,
                iter,
                &|p| (s.loop_luma_v)(p, st, alpha, beta, tl.as_ptr()),
                &|p| (n.loop_luma_v)(p, st, alpha, beta, tl.as_ptr()),
            );
            deblock_case(
                &g,
                &mut rng,
                "luma_h",
                true,
                16,
                4,
                4,
                iter,
                &|p| (s.loop_luma_h)(p, st, alpha, beta, tl.as_ptr()),
                &|p| (n.loop_luma_h)(p, st, alpha, beta, tl.as_ptr()),
            );
            deblock_case(
                &g,
                &mut rng,
                "luma_intra_v",
                false,
                16,
                4,
                4,
                iter,
                &|p| (s.loop_luma_intra_v)(p, st, alpha, beta),
                &|p| (n.loop_luma_intra_v)(p, st, alpha, beta),
            );
            deblock_case(
                &g,
                &mut rng,
                "luma_intra_h",
                true,
                16,
                4,
                4,
                iter,
                &|p| (s.loop_luma_intra_h)(p, st, alpha, beta),
                &|p| (n.loop_luma_intra_h)(p, st, alpha, beta),
            );
            deblock_case(
                &g,
                &mut rng,
                "chroma_v",
                false,
                8,
                2,
                2,
                iter,
                &|p| (s.loop_chroma_v)(p, st, alpha, beta, tc.as_ptr()),
                &|p| (n.loop_chroma_v)(p, st, alpha, beta, tc.as_ptr()),
            );
            deblock_case(
                &g,
                &mut rng,
                "chroma_h",
                true,
                8,
                2,
                2,
                iter,
                &|p| (s.loop_chroma_h)(p, st, alpha, beta, tc.as_ptr()),
                &|p| (n.loop_chroma_h)(p, st, alpha, beta, tc.as_ptr()),
            );
            // Cb and Cr next to each other along the edge.
            deblock_case(
                &g,
                &mut rng,
                "chroma_pair_v",
                false,
                16,
                2,
                2,
                iter,
                &|p| (s.loop_chroma_pair_v)(p, p.add(8), st, alpha, beta, tc.as_ptr()),
                &|p| (n.loop_chroma_pair_v)(p, p.add(8), st, alpha, beta, tc.as_ptr()),
            );
            // Cb and Cr next to each other along the edge.
            deblock_case(
                &g,
                &mut rng,
                "chroma_pair_h",
                true,
                16,
                2,
                2,
                iter,
                &|p| (s.loop_chroma_pair_h)(p, p.add(8 * STRIDE), st, alpha, beta, tc.as_ptr()),
                &|p| (n.loop_chroma_pair_h)(p, p.add(8 * STRIDE), st, alpha, beta, tc.as_ptr()),
            );
            deblock_case(
                &g,
                &mut rng,
                "chroma_intra_v",
                false,
                8,
                2,
                2,
                iter,
                &|p| (s.loop_chroma_intra_v)(p, st, alpha, beta),
                &|p| (n.loop_chroma_intra_v)(p, st, alpha, beta),
            );
            deblock_case(
                &g,
                &mut rng,
                "chroma_intra_h",
                true,
                8,
                2,
                2,
                iter,
                &|p| (s.loop_chroma_intra_h)(p, st, alpha, beta),
                &|p| (n.loop_chroma_intra_h)(p, st, alpha, beta),
            );
        }
    }
}

/// The filters must actually fire in the randomised test above; count how
/// many lines change for typical parameters so a dead mask cannot hide bugs.
#[test]
fn deblock_fires() {
    for (tier, n) in simd_tables() {
        println!("deblock_fires: {tier}");
        deblock_fires_tier(n);
    }
}

fn deblock_fires_tier(n: Dsp) {
    let mut rng = Rng(0x5555_AAAA_5555_AAAA);
    let mut changed = 0usize;
    for _ in 0..2000 {
        let mut buf = vec![0u8; 16 * STRIDE];
        let a = rng.range(20, 200);
        for (i, v) in buf.iter_mut().enumerate() {
            *v = (a + if i / STRIDE >= 8 { 6 } else { 0 } + rng.range(-1, 1)) as u8;
        }
        let before = buf.clone();
        let tc0 = [3i8, 1, 0, 2];
        unsafe { (n.loop_luma_v)(buf.as_mut_ptr().add(8 * STRIDE), STRIDE as isize, 40, 8, tc0.as_ptr()) };
        changed += before.iter().zip(&buf).filter(|(a, b)| a != b).count();
    }
    assert!(changed > 20_000, "only {changed} samples changed");
}
