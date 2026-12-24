//! Small helpers shared by the encoder bridges.
use fffmpeg_core::options::parse_size;
use fffmpeg_core::{rescale, EncoderConfig, Error, Options, Plane, Rational, Result, VideoFrame};

/// The frame rate an encoder should assume: the declared one, else the inverse of the
/// time base when that is a plausible frame rate, else 25 fps.
pub fn frame_rate_of(cfg: &EncoderConfig) -> Rational {
    let fr = cfg.params.frame_rate;
    if fr.num > 0 && fr.den > 0 {
        return fr.reduced();
    }
    let tb = cfg.time_base;
    if tb.num > 0 && tb.den > 0 {
        let fps = tb.den as f64 / tb.num as f64;
        if (1.0..=240.0).contains(&fps) {
            return Rational::new(tb.den, tb.num).reduced();
        }
    }
    Rational::new(25, 1)
}

/// A usable packet time base (falls back to 1/fps when the configured one is invalid).
pub fn time_base_of(cfg: &EncoderConfig, fps: Rational) -> Rational {
    let tb = cfg.time_base;
    if tb.num > 0 && tb.den > 0 {
        tb
    } else {
        Rational::new(fps.den, fps.num)
    }
}

/// Duration of one frame at `fps`, in `tb` units (at least 1).
pub fn frame_duration(fps: Rational, tb: Rational) -> i64 {
    rescale(1, Rational::new(fps.den, fps.num), tb).max(1)
}

/// Look an option up under several spellings (`tile-columns` / `tile_columns`).
pub fn opt<'a>(opts: &'a Options, names: &[&str]) -> Option<&'a str> {
    names.iter().find_map(|n| opts.get(n)).map(str::trim).filter(|v| !v.is_empty())
}

/// Parse a numeric option. Absent → `Ok(None)`; present but malformed → an error.
pub fn opt_num<T: std::str::FromStr>(opts: &Options, names: &[&str]) -> Result<Option<T>> {
    match opt(opts, names) {
        None => Ok(None),
        Some(v) => {
            v.parse::<T>().map(Some).map_err(|_| Error::arg(format!("invalid value '{v}' for option '{}'", names[0])))
        }
    }
}

/// Parse a bitrate option such as `2M` or `800k`.
pub fn opt_bitrate(opts: &Options, names: &[&str]) -> Result<Option<u64>> {
    match opt(opts, names) {
        None => Ok(None),
        Some(v) => parse_size(v)
            .map(Some)
            .ok_or_else(|| Error::arg(format!("invalid bitrate '{v}' for option '{}'", names[0]))),
    }
}

/// Thread budget: explicit option, then the pipeline's budget, then all cores.
pub fn thread_budget(cfg: &EncoderConfig) -> Result<usize> {
    let n = match opt_num::<usize>(&cfg.options, &["threads"])? {
        Some(n) => n,
        None => cfg.threads,
    };
    Ok(if n == 0 { std::thread::available_parallelism().map_or(1, |n| n.get()) } else { n }.clamp(1, 256))
}

/// Timestamp bookkeeping shared by the video encoders: converts incoming frame
/// timestamps to the packet time base and invents them when frames carry none.
pub struct Clock {
    pub time_base: Rational,
    pub frame_duration: i64,
    next: i64,
}

impl Clock {
    pub fn new(time_base: Rational, fps: Rational) -> Clock {
        Clock { time_base, frame_duration: frame_duration(fps, time_base), next: 0 }
    }

    /// `(pts, duration)` of `frame` in the packet time base.
    pub fn stamp(&mut self, frame: &VideoFrame) -> (i64, i64) {
        let valid_tb = frame.time_base.num > 0 && frame.time_base.den > 0;
        let pts = match frame.pts {
            Some(p) if valid_tb => rescale(p, frame.time_base, self.time_base),
            Some(p) => p,
            None => self.next,
        };
        let duration = if frame.duration > 0 && valid_tb {
            rescale(frame.duration, frame.time_base, self.time_base).max(1)
        } else {
            self.frame_duration
        };
        self.next = pts.saturating_add(duration);
        (pts, duration)
    }
}

/// Check that `frame` really holds a `w`×`h` picture with every plane large enough.
pub fn check_planes(frame: &VideoFrame, w: usize, h: usize) -> Result<()> {
    if frame.width != w || frame.height != h {
        return Err(Error::arg(format!(
            "encoder was opened for {w}x{h} but received a {}x{} frame",
            frame.width, frame.height
        )));
    }
    let fmt = frame.format;
    let n = fmt.desc().planes as usize;
    if frame.planes.len() < n {
        return Err(Error::invalid("video frame has too few planes"));
    }
    for (i, p) in frame.planes.iter().take(n).enumerate() {
        let rb = fmt.plane_row_bytes(i, w);
        let ph = fmt.plane_height(i, h);
        if ph == 0 || rb == 0 || p.stride < rb || p.data.len() < p.stride * (ph - 1) + rb {
            return Err(Error::invalid(format!("video frame plane {i} is smaller than the picture")));
        }
    }
    Ok(())
}

/// Copies `rows` rows of `row_bytes` bytes from a strided source into a frame plane.
/// Fails (instead of panicking) when either side is too small.
pub fn copy_rows(dst: &mut Plane, src: &[u8], src_stride: usize, rows: usize, row_bytes: usize) -> Result<()> {
    if rows == 0 || row_bytes == 0 {
        return Ok(());
    }
    let need_src = src_stride.checked_mul(rows - 1).and_then(|n| n.checked_add(row_bytes));
    let need_dst = dst.stride.checked_mul(rows - 1).and_then(|n| n.checked_add(row_bytes));
    match (need_src, need_dst) {
        (Some(s), Some(d))
            if src_stride >= row_bytes && dst.stride >= row_bytes && src.len() >= s && dst.data.len() >= d => {}
        _ => return Err(Error::invalid("decoder returned a plane smaller than the picture")),
    }
    for r in 0..rows {
        dst.data[r * dst.stride..r * dst.stride + row_bytes]
            .copy_from_slice(&src[r * src_stride..r * src_stride + row_bytes]);
    }
    Ok(())
}
