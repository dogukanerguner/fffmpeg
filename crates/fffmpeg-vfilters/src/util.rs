//! Helpers shared by the filters: option access, plane geometry, colour fills, blits.
use fffmpeg_core::{ColorInfo, Error, Options, PixelFormat, PixelKind, Rational, Result, VideoFrame};

/// First option present among `names`.
pub fn get<'a>(o: &'a Options, names: &[&str]) -> Option<&'a str> {
    names.iter().find_map(|n| o.get(n))
}

pub fn get_i64(o: &Options, names: &[&str], default: i64) -> Result<i64> {
    match get(o, names) {
        None => Ok(default),
        Some(v) => {
            let v = v.trim();
            if let Ok(i) = v.parse::<i64>() {
                return Ok(i);
            }
            let f = fffmpeg_core::expr::eval_str(v, &[])
                .map_err(|_| Error::arg(format!("invalid value '{v}' for option '{}'", names[0])))?;
            if !f.is_finite() {
                return Err(Error::arg(format!("invalid value '{v}' for option '{}'", names[0])));
            }
            Ok(f.round() as i64)
        }
    }
}

pub fn get_f64(o: &Options, names: &[&str], default: f64) -> Result<f64> {
    match get(o, names) {
        None => Ok(default),
        Some(v) => fffmpeg_core::expr::eval_str(v.trim(), &[])
            .map_err(|_| Error::arg(format!("invalid value '{v}' for option '{}'", names[0]))),
    }
}

pub fn get_bool(o: &Options, names: &[&str], default: bool) -> bool {
    match get(o, names) {
        None => default,
        Some(v) => matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on" | "y" | "enable"),
    }
}

/// Parse a duration option (ffmpeg time syntax) into microseconds.
pub fn get_time_us(o: &Options, names: &[&str]) -> Result<Option<i64>> {
    match get(o, names) {
        None => Ok(None),
        Some(v) => fffmpeg_core::rational::parse_time(v)
            .map(Some)
            .ok_or_else(|| Error::arg(format!("invalid duration '{v}' for option '{}'", names[0]))),
    }
}

/// ffmpeg's named video sizes.
const SIZE_NAMES: &[(&str, usize, usize)] = &[
    ("ntsc", 720, 480),
    ("pal", 720, 576),
    ("qntsc", 352, 240),
    ("qpal", 352, 288),
    ("sntsc", 640, 480),
    ("spal", 768, 576),
    ("film", 352, 240),
    ("ntsc-film", 352, 240),
    ("sqcif", 128, 96),
    ("qcif", 176, 144),
    ("cif", 352, 288),
    ("4cif", 704, 576),
    ("16cif", 1408, 1152),
    ("qqvga", 160, 120),
    ("qvga", 320, 240),
    ("vga", 640, 480),
    ("svga", 800, 600),
    ("xga", 1024, 768),
    ("uxga", 1600, 1200),
    ("qxga", 2048, 1536),
    ("sxga", 1280, 1024),
    ("qsxga", 2560, 2048),
    ("hsxga", 5120, 4096),
    ("wvga", 852, 480),
    ("wxga", 1366, 768),
    ("wsxga", 1600, 1024),
    ("wuxga", 1920, 1200),
    ("woxga", 2560, 1600),
    ("wqhd", 2560, 1440),
    ("wqsxga", 3200, 2048),
    ("wquxga", 3840, 2400),
    ("whsxga", 6400, 4096),
    ("whuxga", 7680, 4800),
    ("cga", 320, 200),
    ("ega", 640, 350),
    ("hd480", 852, 480),
    ("hd720", 1280, 720),
    ("hd1080", 1920, 1080),
    ("quadhd", 2560, 1440),
    ("2k", 2048, 1080),
    ("2kdci", 2048, 1080),
    ("2kflat", 1998, 1080),
    ("2kscope", 2048, 858),
    ("4k", 4096, 2160),
    ("4kdci", 4096, 2160),
    ("4kflat", 3996, 2160),
    ("4kscope", 4096, 1716),
    ("nhd", 640, 360),
    ("hqvga", 240, 160),
    ("wqvga", 400, 240),
    ("fwqvga", 432, 240),
    ("hvga", 480, 320),
    ("qhd", 960, 540),
    ("uhd2160", 3840, 2160),
    ("uhd4320", 7680, 4320),
];

/// Largest picture dimension any filter will allocate.
pub const MAX_DIM: usize = 32768;

/// Parse `WxH` or a named size (`hd720`, `vga`, ...).
pub fn parse_video_size(s: &str) -> Result<(usize, usize)> {
    let t = s.trim();
    if let Some(&(_, w, h)) = SIZE_NAMES.iter().find(|e| e.0.eq_ignore_ascii_case(t)) {
        return Ok((w, h));
    }
    if let Some((a, b)) = t.split_once(['x', 'X']) {
        if let (Ok(w), Ok(h)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>()) {
            if w > 0 && h > 0 && w <= MAX_DIM && h <= MAX_DIM {
                return Ok((w, h));
            }
        }
    }
    Err(Error::arg(format!("invalid video size '{s}'")))
}

/// Check picture dimensions computed from user expressions.
pub fn check_dims(w: i64, h: i64, what: &str) -> Result<(usize, usize)> {
    if w <= 0 || h <= 0 || w > MAX_DIM as i64 || h > MAX_DIM as i64 {
        return Err(Error::arg(format!("{what}: invalid output size {w}x{h}")));
    }
    Ok((w as usize, h as usize))
}

/// Layout of one plane relative to the picture.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlaneInfo {
    /// log2 horizontal subsampling of the plane's addressable units.
    pub hs: u32,
    /// log2 vertical subsampling.
    pub vs: u32,
    /// Bytes per addressable unit ("pixel") of this plane.
    pub px: usize,
}

/// Per-plane geometry of every byte-addressable format (everything but mono / pal8).
pub fn plane_infos(fmt: PixelFormat) -> Vec<PlaneInfo> {
    let d = fmt.desc();
    let bps = fmt.bytes_per_sample();
    let full = PlaneInfo { hs: 0, vs: 0, px: bps };
    match d.kind {
        PixelKind::PlanarYuv => (0..d.planes as usize)
            .map(|p| {
                if p == 1 || p == 2 {
                    PlaneInfo { hs: d.log2_cw as u32, vs: d.log2_ch as u32, px: bps }
                } else {
                    full
                }
            })
            .collect(),
        PixelKind::SemiPlanarYuv => vec![full, PlaneInfo { hs: 1, vs: 1, px: 2 * bps }],
        PixelKind::PackedYuv => vec![PlaneInfo { hs: 1, vs: 0, px: 4 }],
        // (from the bits per pixel, which count the unused byte of bgr0)
        PixelKind::Gray | PixelKind::PackedRgb => vec![PlaneInfo { hs: 0, vs: 0, px: d.bpp as usize / 8 }],
        PixelKind::PlanarRgb => vec![full; d.planes as usize],
        PixelKind::Palette => vec![PlaneInfo { hs: 0, vs: 0, px: 1 }],
        PixelKind::Mono => vec![PlaneInfo { hs: 0, vs: 0, px: 1 }],
    }
}

/// Formats whose planes are addressable in whole bytes per pixel (no mono, no palette).
pub fn byte_formats() -> Vec<PixelFormat> {
    PixelFormat::ALL
        .iter()
        .copied()
        .filter(|f| !matches!(f.desc().kind, PixelKind::Mono | PixelKind::Palette))
        .collect()
}

/// (log2 horizontal, log2 vertical) chroma subsampling, 0 for non-subsampled formats.
pub fn chroma_shifts(fmt: PixelFormat) -> (u32, u32) {
    let d = fmt.desc();
    (d.log2_cw as u32, d.log2_ch as u32)
}

/// A colour resolved to the sample bytes of each plane of a format.
#[derive(Clone, Debug)]
pub struct Fill {
    pub format: PixelFormat,
    /// One "pixel" worth of bytes per plane (`PlaneInfo::px` bytes).
    pub px: Vec<Vec<u8>>,
}

/// RGB (0..255) → (Y, Cb, Cr) on a 0..255 float scale for the given colorimetry.
pub fn rgb_to_yuv_f(rgb: [u8; 3], color: &ColorInfo) -> [f64; 3] {
    let (kr, kb) = color.matrix.coefficients();
    let kg = 1.0 - kr - kb;
    let (r, g, b) = (rgb[0] as f64 / 255.0, rgb[1] as f64 / 255.0, rgb[2] as f64 / 255.0);
    let y = kr * r + kg * g + kb * b;
    let cb = (b - y) / (2.0 * (1.0 - kb));
    let cr = (r - y) / (2.0 * (1.0 - kr));
    if color.is_full() {
        [y * 255.0, cb * 255.0 + 128.0, cr * 255.0 + 128.0]
    } else {
        [y * 219.0 + 16.0, cb * 224.0 + 128.0, cr * 224.0 + 128.0]
    }
}

/// Resolve an RGBA colour for `fmt` (YUV conversion follows `color`, BT.601 limited by default).
pub fn fill_color(fmt: PixelFormat, color: &ColorInfo, rgba: [u8; 4]) -> Fill {
    let d = fmt.desc();
    let depth = d.depth as u32;
    let maxv = ((1u32 << depth) - 1) as f64;
    let wide = depth > 8;
    let q = |v: f64| -> u16 { (v * maxv / 255.0).round().clamp(0.0, maxv) as u16 };
    let put = |v: u16| -> Vec<u8> {
        if wide {
            v.to_le_bytes().to_vec()
        } else {
            vec![v as u8]
        }
    };
    let rgb = [rgba[0], rgba[1], rgba[2]];
    let a = q(rgba[3] as f64);
    let yuv = rgb_to_yuv_f(rgb, color);
    let (y, u, v) = (q(yuv[0]), q(yuv[1]), q(yuv[2]));
    let px: Vec<Vec<u8>> = match d.kind {
        PixelKind::PlanarYuv => {
            let mut p = vec![put(y), put(u), put(v)];
            if d.alpha {
                p.push(put(a));
            }
            p
        }
        PixelKind::SemiPlanarYuv => match fmt {
            PixelFormat::Nv21 => vec![put(y), vec![v as u8, u as u8]],
            PixelFormat::P010le => {
                let mut c = (u << 6).to_le_bytes().to_vec();
                c.extend_from_slice(&(v << 6).to_le_bytes());
                vec![(y << 6).to_le_bytes().to_vec(), c]
            }
            _ => vec![put(y), vec![u as u8, v as u8]],
        },
        PixelKind::PackedYuv => {
            if fmt == PixelFormat::Yuyv422 {
                vec![vec![y as u8, u as u8, y as u8, v as u8]]
            } else {
                vec![vec![u as u8, y as u8, v as u8, y as u8]]
            }
        }
        PixelKind::Gray | PixelKind::Mono | PixelKind::Palette => {
            let full = ColorInfo { range: fffmpeg_core::ColorRange::Full, ..*color };
            let l = q(rgb_to_yuv_f(rgb, &full)[0]);
            let mut p = put(l);
            if fmt == PixelFormat::Ya8 {
                p.push(rgba[3]);
            }
            vec![p]
        }
        PixelKind::PackedRgb => {
            let (r, g, b) = (q(rgba[0] as f64), q(rgba[1] as f64), q(rgba[2] as f64));
            let order: Vec<u16> = match fmt {
                PixelFormat::Rgb24 | PixelFormat::Rgb48le => vec![r, g, b],
                PixelFormat::Bgr24 => vec![b, g, r],
                PixelFormat::Rgba | PixelFormat::Rgba64le => vec![r, g, b, a],
                PixelFormat::Bgra => vec![b, g, r, a],
                PixelFormat::Bgr0 => vec![b, g, r, 255],
                PixelFormat::Argb => vec![a, r, g, b],
                _ => vec![a, b, g, r],
            };
            vec![order.into_iter().flat_map(put).collect()]
        }
        PixelKind::PlanarRgb => {
            let mut p = vec![put(q(rgba[1] as f64)), put(q(rgba[2] as f64)), put(q(rgba[0] as f64))];
            if d.alpha {
                p.push(put(a));
            }
            p
        }
    };
    Fill { format: fmt, px }
}

/// Fill the rectangle `(x, y, w, h)` (picture coordinates, clipped) with a colour.
pub fn fill_rect(frame: &mut VideoFrame, fill: &Fill, x: usize, y: usize, w: usize, h: usize) {
    if fill.format != frame.format || w == 0 || h == 0 {
        return;
    }
    let infos = plane_infos(frame.format);
    let (fw, fh) = (frame.width, frame.height);
    let x1 = (x + w).min(fw);
    let y1 = (y + h).min(fh);
    if x >= x1 || y >= y1 {
        return;
    }
    for (p, info) in infos.iter().enumerate() {
        let Some(plane) = frame.planes.get_mut(p) else { break };
        let px0 = x >> info.hs;
        let px1 = ((x1 + (1 << info.hs) - 1) >> info.hs).min(frame.format.plane_row_bytes(p, fw) / info.px);
        let py0 = y >> info.vs;
        let py1 = ((y1 + (1 << info.vs) - 1) >> info.vs).min(frame.format.plane_height(p, fh));
        if px0 >= px1 || py0 >= py1 {
            continue;
        }
        let pat = &fill.px[p];
        let stride = plane.stride;
        let (b0, b1) = (px0 * info.px, px1 * info.px);
        // Build the first row, then replicate it.
        {
            let row = &mut plane.data[py0 * stride + b0..py0 * stride + b1];
            if pat.len() == 1 {
                row.fill(pat[0]);
            } else {
                for c in row.chunks_exact_mut(pat.len()) {
                    c.copy_from_slice(pat);
                }
            }
        }
        for yy in py0 + 1..py1 {
            let (head, tail) = plane.data.split_at_mut(yy * stride);
            tail[b0..b1].copy_from_slice(&head[py0 * stride + b0..py0 * stride + b1]);
        }
    }
}

pub fn fill_frame(frame: &mut VideoFrame, fill: &Fill) {
    let (w, h) = (frame.width, frame.height);
    fill_rect(frame, fill, 0, 0, w, h);
}

/// Copy `src` into `dst` with its top-left corner at `(x, y)` (clipped). Both frames
/// must have the same format; `(x, y)` should be chroma aligned.
pub fn blit(dst: &mut VideoFrame, src: &VideoFrame, x: usize, y: usize) {
    if dst.format != src.format || x >= dst.width || y >= dst.height {
        return;
    }
    let infos = plane_infos(dst.format);
    let w = src.width.min(dst.width - x);
    let h = src.height.min(dst.height - y);
    for (p, info) in infos.iter().enumerate() {
        let (Some(dp), Some(sp)) = (dst.planes.get_mut(p), src.planes.get(p)) else { break };
        let dx = (x >> info.hs) * info.px;
        let dy = y >> info.vs;
        let rb = ((w + (1 << info.hs) - 1) >> info.hs) * info.px;
        let rows = (h + (1 << info.vs) - 1) >> info.vs;
        let drb = dst.format.plane_row_bytes(p, dst.width);
        let dh = dst.format.plane_height(p, dst.height);
        let rb = rb.min(drb.saturating_sub(dx)).min(sp.stride);
        for r in 0..rows.min(dh.saturating_sub(dy)) {
            let s = &sp.data[r * sp.stride..r * sp.stride + rb];
            let o = (dy + r) * dp.stride + dx;
            dp.data[o..o + rb].copy_from_slice(s);
        }
    }
}

/// Run `f` over every task, sharing them with the thread pool. The calling thread takes
/// part in the work, so a frame never waits for a pool thread to wake up.
///
/// Every worker starts in a region of its own and walks forward over the tasks,
/// claiming the ones nobody took: a worker handles neighbouring tasks in order (which
/// lets `f` keep per-thread state between them), and one that runs on a slow core or
/// woke up late simply ends up with fewer tasks.
pub fn run_tasks<T: Send>(tasks: Vec<T>, f: impl Fn(T) + Sync) {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Mutex;
    let n = tasks.len();
    let helpers = rayon::current_num_threads().min(n).saturating_sub(1);
    if helpers == 0 {
        tasks.into_iter().for_each(f);
        return;
    }
    // A task belongs to whoever flips its flag first, so its mutex is never contended.
    let slots: Vec<(AtomicBool, Mutex<Option<T>>)> =
        tasks.into_iter().map(|t| (AtomicBool::new(false), Mutex::new(Some(t)))).collect();
    let joined = AtomicUsize::new(0);
    let left = AtomicUsize::new(n);
    let worker = || {
        let first = joined.fetch_add(1, Ordering::Relaxed) % (helpers + 1) * n / (helpers + 1);
        for k in 0..n {
            if left.load(Ordering::Relaxed) == 0 {
                break;
            }
            let (taken, slot) = &slots[(first + k) % n];
            if taken.load(Ordering::Relaxed) || taken.swap(true, Ordering::AcqRel) {
                continue;
            }
            left.fetch_sub(1, Ordering::Relaxed);
            let task = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
            if let Some(t) = task {
                f(t);
            }
        }
    };
    share_with_pool(&worker, helpers);
}

/// Call `f` on the current thread and, concurrently, on up to `helpers` pool threads.
/// `f` must hand out its own work and return when none is left (see [`run_tasks`]).
///
/// Unlike a `rayon` scope this does not wait for pool threads that have not started
/// `f` by the time the caller's own call returns: under load some helpers show up
/// long after a frame's few hundred microseconds of work are done, and waiting for
/// each of them to find that out would cost more than they contribute.
fn share_with_pool(f: &(dyn Fn() + Sync), helpers: usize) {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Arc;

    /// The borrowed job with its lifetime erased.
    struct JobRef(*const (dyn Fn() + Sync));
    // SAFETY: the pointee is `Sync`; `Withdraw` below keeps it alive while it is used.
    unsafe impl Send for JobRef {}
    unsafe impl Sync for JobRef {}
    /// Bit 0 of `state`: the call is closed, no helper may enter any more. The other
    /// bits count the helpers currently running the job.
    const CLOSED: usize = 1;
    const HELPER: usize = 2;
    struct Call {
        job: JobRef,
        state: AtomicUsize,
        panicked: AtomicBool,
        caller: std::thread::Thread,
    }
    /// Closes the call and waits for the helpers inside it, also when unwinding.
    struct Withdraw<'a>(&'a Call);
    impl Drop for Withdraw<'_> {
        fn drop(&mut self) {
            self.0.state.fetch_or(CLOSED, Ordering::AcqRel);
            // Helpers still inside are finishing a task: usually a few microseconds.
            let mut spins = 0u32;
            while self.0.state.load(Ordering::Acquire) != CLOSED {
                if spins < 4000 {
                    spins += 1;
                    std::hint::spin_loop();
                } else {
                    // The last helper to leave a closed call wakes the caller.
                    std::thread::park();
                }
            }
        }
    }

    if helpers == 0 {
        return f();
    }
    // SAFETY: only the lifetime changes. A helper dereferences the pointer strictly
    // between registering in `state` (refused once CLOSED is set) and leaving it
    // again, and `Withdraw` sets CLOSED and waits until no helper is registered before
    // this function returns or unwinds — so the pointer is never used after `f` is gone.
    let job =
        JobRef(unsafe { std::mem::transmute::<*const (dyn Fn() + Sync + '_), *const (dyn Fn() + Sync + 'static)>(f) });
    let call = Arc::new(Call {
        job,
        state: AtomicUsize::new(0),
        panicked: AtomicBool::new(false),
        caller: std::thread::current(),
    });
    let guard = Withdraw(&call);
    for _ in 0..helpers {
        let call = Arc::clone(&call);
        rayon::spawn(move || {
            let mut cur = call.state.load(Ordering::Acquire);
            loop {
                if cur & CLOSED != 0 {
                    return;
                }
                match call.state.compare_exchange_weak(cur, cur + HELPER, Ordering::AcqRel, Ordering::Acquire) {
                    Ok(_) => break,
                    Err(now) => cur = now,
                }
            }
            // SAFETY: see above — the call was open when this helper registered.
            if catch_unwind(AssertUnwindSafe(|| unsafe { (*call.job.0)() })).is_err() {
                call.panicked.store(true, Ordering::Release);
            }
            if call.state.fetch_sub(HELPER, Ordering::AcqRel) - HELPER == CLOSED {
                call.caller.unpark();
            }
        });
    }
    f();
    drop(guard);
    if call.panicked.load(Ordering::Acquire) {
        panic!("a video filter worker panicked");
    }
}

/// `n` bytes with unspecified contents, for buffers that are overwritten completely
/// before anything reads them. Skipping the zero fill matters for full frames: zeroed
/// megabyte-sized blocks come back from the allocator as untouched pages and every
/// one of them faults on first use.
pub fn bytes_for_overwrite(n: usize) -> Vec<u8> {
    let mut v: Vec<u8> = Vec::with_capacity(n);
    // SAFETY: the capacity is `n` and `u8` has no invalid values or destructor; callers
    // write every byte before the buffer is read (see the call sites).
    #[allow(clippy::uninit_vec)]
    unsafe {
        v.set_len(n)
    };
    v
}

/// A frame with tight strides whose pixels are unspecified: the caller must overwrite
/// every plane completely. Plane buffers are taken from `pool` when one fits (its
/// previous contents are as good as anything else).
pub fn frame_for_overwrite(format: PixelFormat, width: usize, height: usize, pool: &mut Vec<Vec<u8>>) -> VideoFrame {
    let mut f = VideoFrame::new(format, 0, 0);
    f.width = width;
    f.height = height;
    for (p, plane) in f.planes.iter_mut().enumerate() {
        let stride = format.plane_row_bytes(p, width);
        let n = stride * format.plane_height(p, height);
        // The smallest pooled buffer that is large enough, unless it would pin far more
        // memory than the plane needs.
        let best = pool
            .iter()
            .enumerate()
            .filter(|(_, b)| buffer_fits(b.len(), b.capacity(), n))
            .min_by_key(|(_, b)| b.capacity())
            .map(|(i, _)| i);
        plane.data = match best {
            Some(i) => {
                let mut b = pool.swap_remove(i);
                b.truncate(n);
                b
            }
            None => bytes_for_overwrite(n),
        };
        plane.stride = stride;
    }
    f
}

/// A pooled buffer of `len` bytes (capacity `cap`) can serve a plane of `n` bytes: it
/// is large enough and does not pin far more memory than the plane needs.
fn buffer_fits(len: usize, cap: usize, n: usize) -> bool {
    len >= n && cap <= n.saturating_mul(4).max(1 << 16)
}

/// Give the plane buffers of a frame that is no longer needed to `pool`, as far as
/// they can serve planes of the sizes in `wanted`; the rest is freed. The pool is
/// bounded to two frames' worth of buffers.
pub fn recycle_frame(f: VideoFrame, pool: &mut Vec<Vec<u8>>, wanted: &[usize]) {
    for p in f.planes {
        let useful = wanted.iter().any(|&n| n != 0 && buffer_fits(p.data.len(), p.data.capacity(), n));
        if useful && pool.len() < 2 * wanted.len() {
            pool.push(p.data);
        }
    }
}

/// Cut the rectangle `(x, y, w, h)` out of `f` without allocating: the rows are moved
/// to the front of their planes, which become tightly packed. Returns false (leaving
/// the frame untouched) when the rectangle does not fit the planes.
pub fn crop_in_place(f: &mut VideoFrame, x: usize, y: usize, w: usize, h: usize) -> bool {
    let infos = plane_infos(f.format);
    let n = infos.len().min(f.planes.len());
    let geom = |p: usize| {
        let info = &infos[p];
        ((x >> info.hs) * info.px, y >> info.vs, f.format.plane_row_bytes(p, w), f.format.plane_height(p, h))
    };
    for p in 0..n {
        let (sx, sy, rb, rows) = geom(p);
        let pl = &f.planes[p];
        if rb == 0 || rows == 0 || sx + rb > pl.stride || pl.data.len() < (sy + rows - 1) * pl.stride + sx + rb {
            return false;
        }
    }
    for p in 0..n {
        let (sx, sy, rb, rows) = geom(p);
        let pl = &mut f.planes[p];
        let stride = pl.stride;
        if sx != 0 || sy != 0 || stride != rb {
            // Row `r` moves towards the start of the buffer, so going top-down never
            // overwrites a row that is still to be moved.
            for r in 0..rows {
                let o = (sy + r) * stride + sx;
                pl.data.copy_within(o..o + rb, r * rb);
            }
        }
        pl.data.truncate(rb * rows);
        pl.stride = rb;
    }
    f.width = w;
    f.height = h;
    true
}

/// Copy the rectangle `(x, y, w, h)` of `src` into a new frame (properties copied).
pub fn crop_frame(src: &VideoFrame, x: usize, y: usize, w: usize, h: usize) -> VideoFrame {
    let mut out = VideoFrame::new(src.format, w, h);
    out.copy_props(src);
    out.color = src.color;
    let infos = plane_infos(src.format);
    for (p, info) in infos.iter().enumerate() {
        let (Some(dp), Some(sp)) = (out.planes.get_mut(p), src.planes.get(p)) else { break };
        let sx = (x >> info.hs) * info.px;
        let sy = y >> info.vs;
        let rb = dp.stride;
        if rb == 0 {
            continue;
        }
        for (r, drow) in dp.data.chunks_exact_mut(rb).enumerate() {
            let o = (sy + r) * sp.stride + sx;
            drow.copy_from_slice(&sp.data[o..o + rb]);
        }
    }
    out
}

/// Presentation time of a frame in seconds (NaN when it has no pts).
pub fn frame_time(f: &VideoFrame) -> f64 {
    match f.pts {
        Some(p) => p as f64 * f.time_base.as_f64(),
        None => f64::NAN,
    }
}

/// Square SAR for "unknown" (0/x) values.
pub fn sar_or_one(sar: Rational) -> Rational {
    if sar.num <= 0 || sar.den <= 0 {
        Rational::new(1, 1)
    } else {
        sar
    }
}

/// Reduce a rational so both terms fit comfortably (keeps the value approximately).
pub fn reduce_rational(r: Rational) -> Rational {
    let r = r.reduced();
    if r.num.abs() > i32::MAX as i64 || r.den.abs() > i32::MAX as i64 {
        Rational::from_f64(r.as_f64(), 1_000_000)
    } else {
        r
    }
}

/// Make sure a frame has the format / size the filter was configured for.
pub fn check_frame(f: &VideoFrame, what: &str) -> Result<()> {
    let n = f.format.desc().planes as usize;
    if f.width == 0 || f.height == 0 || f.planes.len() < n {
        return Err(Error::invalid(format!("{what}: malformed video frame")));
    }
    for p in 0..n {
        let rb = f.format.plane_row_bytes(p, f.width);
        let ph = f.format.plane_height(p, f.height);
        let pl = &f.planes[p];
        if pl.stride < rb || pl.data.len() < pl.stride * ph.saturating_sub(1) + rb {
            return Err(Error::invalid(format!("{what}: video frame plane {p} is too small")));
        }
    }
    Ok(())
}

/// Return a frame whose planes are tightly packed (stride == row bytes), cloning only when needed.
pub fn tight(f: VideoFrame) -> VideoFrame {
    let n = f.format.desc().planes as usize;
    let ok = (0..n).all(|p| {
        f.planes[p].stride == f.format.plane_row_bytes(p, f.width)
            && f.planes[p].data.len() == f.planes[p].stride * f.format.plane_height(p, f.height)
    });
    if ok {
        return f;
    }
    let mut out = VideoFrame::new(f.format, f.width, f.height);
    out.copy_props(&f);
    out.color = f.color;
    for p in 0..n {
        let rb = out.planes[p].stride;
        if rb == 0 {
            continue;
        }
        let ss = f.planes[p].stride;
        for (r, drow) in out.planes[p].data.chunks_exact_mut(rb).enumerate() {
            drow.copy_from_slice(&f.planes[p].data[r * ss..r * ss + rb]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Every task runs exactly once, on whichever thread, and `run_tasks` only returns
    /// when all of them are finished — thousands of times in a row.
    #[test]
    fn run_tasks_runs_everything_once() {
        for round in 0..3000usize {
            let n = 1 + round % 37;
            let mut cells = vec![0u32; n];
            let calls = AtomicUsize::new(0);
            let tasks: Vec<(usize, &mut u32)> = cells.iter_mut().enumerate().collect();
            run_tasks(tasks, |(i, cell)| {
                *cell += i as u32 + 1;
                calls.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(calls.load(Ordering::Relaxed), n);
            assert!(cells.iter().enumerate().all(|(i, c)| *c == i as u32 + 1), "round {round}");
        }
    }

    /// Pool threads do join in when the tasks take long enough for them to arrive.
    #[test]
    fn run_tasks_uses_the_pool() {
        if rayon::current_num_threads() < 2 {
            return;
        }
        let ids = std::sync::Mutex::new(std::collections::HashSet::new());
        run_tasks((0..64usize).collect(), |_| {
            ids.lock().unwrap().insert(std::thread::current().id());
            std::thread::sleep(std::time::Duration::from_millis(2));
        });
        assert!(ids.lock().unwrap().len() >= 2);
    }

    #[test]
    fn run_tasks_propagates_panics() {
        let r = std::panic::catch_unwind(|| {
            run_tasks((0..64usize).collect(), |i| {
                if i == 40 {
                    panic!("boom");
                }
            })
        });
        assert!(r.is_err());
        // The pool still works afterwards.
        let done = AtomicUsize::new(0);
        run_tasks((0..64usize).collect(), |_| {
            done.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(done.load(Ordering::Relaxed), 64);
    }

    #[test]
    fn pooled_frames() {
        let mut pool = vec![vec![1u8; 100], vec![2u8; 5000], vec![3u8; 30]];
        let f = frame_for_overwrite(PixelFormat::Gray8, 10, 10, &mut pool);
        // The 100 byte buffer fits exactly; the others stay.
        assert_eq!((f.planes[0].data.len(), f.planes[0].stride), (100, 10));
        assert!(f.planes[0].data.iter().all(|v| *v == 1));
        assert_eq!(pool.len(), 2);
        let g = frame_for_overwrite(PixelFormat::Gray8, 20, 20, &mut pool);
        assert_eq!(g.planes[0].data.len(), 400);
        assert!(g.planes[0].data.iter().all(|v| *v == 2));
        // Only buffers that can serve a wanted plane are kept, up to two frames' worth.
        let mut pool = Vec::new();
        recycle_frame(VideoFrame::new(PixelFormat::Yuv420p, 64, 64), &mut pool, &[1024, 256, 256]);
        assert_eq!(pool.len(), 3);
        recycle_frame(VideoFrame::new(PixelFormat::Yuv420p, 8, 8), &mut pool, &[1024, 256, 256]);
        assert_eq!(pool.len(), 3);
    }
}
