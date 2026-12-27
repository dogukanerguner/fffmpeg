//! Video frame timing in front of an encoder: ffmpeg's `-fps_mode` (`-vsync`).
//!
//! Frames leave a filter graph with timestamps in the graph's time base. The encoder
//! works in its own, normally one tick per frame of the output frame rate. This module
//! decides, frame by frame, on which tick a frame lands, whether it is left out and
//! whether it (or the frame before it) is repeated to keep a constant rate.
//!
//! The rules are ffmpeg's, reproduced from its documented behaviour and from what it
//! outputs (frame counts and timestamps of `-r`, of sped-up and of variable frame rate
//! material are compared with ffmpeg's in the compatibility corpus):
//!
//! * `cfr`: one frame per tick. A frame more than 1.1 ticks early is dropped; one more
//!   than 1.1 ticks late is preceded by repeats.
//! * `vfr`: timestamps are kept (rounded to ticks); a frame is only dropped when it
//!   would land 0.6 ticks or more before the tick that is due.
//! * `passthrough`: every frame is passed on with its rounded timestamp.
//! * `vscfr`: `cfr`, except that the stream may start late without the gap being filled.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Cfr,
    Vscfr,
    Vfr,
    Passthrough,
    /// `drop` (deprecated): the times are thrown away, one frame follows the other.
    Drop,
}

impl Mode {
    /// Value of `-fps_mode`. `None` for `auto`.
    pub fn parse(s: &str) -> Result<Option<Mode>, ()> {
        Ok(Some(match s {
            "passthrough" => Mode::Passthrough,
            "cfr" => Mode::Cfr,
            "vfr" => Mode::Vfr,
            "drop" => Mode::Drop,
            "auto" => return Ok(None),
            _ => return Err(()),
        }))
    }

    /// What ffmpeg chooses for a muxer when nothing is requested: formats that store a
    /// timestamp per frame keep variable frame rates, the others get a constant rate.
    pub fn for_format(name: &str) -> Mode {
        match name {
            "null" => Mode::Passthrough,
            "avi" | "mp4" | "mov" | "matroska" | "webm" | "mpegts" | "flv" | "gif" | "nut" | "framecrc"
            | "framemd5" | "framehash" | "md5" | "hash" | "streamhash" | "webp" | "apng" | "ogg" => Mode::Vfr,
            _ => Mode::Cfr,
        }
    }

    pub fn constant(self) -> bool {
        matches!(self, Mode::Cfr | Mode::Vscfr | Mode::Drop)
    }
}

/// Where a frame goes: `prev` more copies of the frame before it, then `count - prev`
/// copies of the frame itself, on consecutive ticks starting at `first_pts`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Slot {
    pub first_pts: i64,
    pub prev: i64,
    pub count: i64,
    /// Duration to put on each emitted frame, in ticks.
    pub duration: i64,
}

#[derive(Clone, Debug)]
pub struct VideoSync {
    pub mode: Mode,
    next_pts: i64,
    frames_out: u64,
    /// How often the previous frame was repeated at the last three frames.
    history: [i64; 3],
    /// The last frame that came in was left out.
    last_dropped: bool,
    pub dup: u64,
    pub drop: u64,
}

fn median3(a: i64, b: i64, c: i64) -> i64 {
    a.max(b).min(a.min(b).max(c))
}

impl VideoSync {
    pub fn new(mode: Mode) -> VideoSync {
        VideoSync { mode, next_pts: 0, frames_out: 0, history: [0; 3], last_dropped: false, dup: 0, drop: 0 }
    }

    /// Place a frame whose timestamp is `ipts` ticks (fractional) and that lasts `duration` ticks.
    pub fn frame(&mut self, ipts: f64, duration: f64) -> Slot {
        let mut ipts = ipts;
        let mut duration = duration;
        // how far the frame is from the tick that is due, and where it ends
        let mut delta0 = ipts - self.next_pts as f64;
        let mut delta = delta0 + duration;
        let mut prev = 0i64;
        let mut count = 1i64;
        if delta0 < 0.0 && delta > 0.0 && self.mode != Mode::Passthrough {
            // starts a little early but reaches into the tick: clip it
            ipts = self.next_pts as f64;
            duration += delta0;
            delta0 = 0.0;
        }
        let mut out_duration = duration.round() as i64;
        match self.mode {
            Mode::Cfr | Mode::Vscfr => {
                if self.mode == Mode::Vscfr && self.frames_out == 0 && delta0 >= 0.5 {
                    // a late start is not filled with copies of the first frame
                    delta = duration;
                    delta0 = 0.0;
                    self.next_pts = ipts.round() as i64;
                }
                if delta < -1.1 {
                    count = 0;
                } else if delta > 1.1 {
                    count = delta.round() as i64;
                    if delta0 > 1.1 {
                        prev = (delta0 - 0.6).round() as i64;
                    }
                }
                out_duration = 1;
            }
            Mode::Vfr => {
                if delta <= -0.6 {
                    count = 0;
                } else if delta > 0.6 {
                    self.next_pts = ipts.round() as i64;
                }
            }
            Mode::Passthrough => self.next_pts = ipts.round() as i64,
            Mode::Drop => out_duration = 1,
        }
        let prev = prev.min(count).max(0);
        self.history = [prev, self.history[0], self.history[1]];
        let slot = Slot { first_pts: self.next_pts, prev, count, duration: out_duration.max(0) };
        self.last_dropped = count == 0;
        if count == 0 {
            self.drop += 1;
        } else {
            self.dup += (count - 1) as u64;
        }
        self.next_pts += count;
        self.frames_out += count as u64;
        slot
    }

    /// At the end of the stream: how many more copies of the last frame a constant rate needs.
    pub fn finish(&mut self) -> i64 {
        let constant = self.mode.constant() && self.mode != Mode::Drop;
        let n = if constant { median3(self.history[0], self.history[1], self.history[2]).max(0) } else { 0 };
        if n == 0 && self.last_dropped {
            // ffmpeg counts such a frame twice
            self.drop += 1;
        }
        self.dup += n as u64;
        self.next_pts += n;
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(mode: Mode, n: usize, step: f64, duration: f64) -> Vec<i64> {
        let mut v = VideoSync::new(mode);
        let mut out = Vec::new();
        for i in 0..n {
            let s = v.frame(i as f64 * step, duration);
            for k in 0..s.count {
                out.push(s.first_pts + k);
            }
        }
        out
    }

    #[test]
    fn rate_conversion_counts_match_ffmpeg() {
        // 100 frames at 25 fps to `-r 15`: ffmpeg writes 62 frames
        assert_eq!(run(Mode::Cfr, 100, 0.6, 0.6).len(), 62);
        // ... and to `-r 1` (image sequence): 6 frames
        assert_eq!(run(Mode::Vscfr, 100, 0.04, 0.04), vec![0, 1, 2, 3, 4, 5]);
        // `setpts=0.5*PTS` into a format that keeps timestamps: 52 frames
        assert_eq!(run(Mode::Vfr, 100, 0.5, 1.0).len(), 52);
        // same rate in and out: one to one
        assert_eq!(run(Mode::Cfr, 50, 1.0, 1.0), (0..50).collect::<Vec<i64>>());
        assert_eq!(run(Mode::Vfr, 50, 1.0, 1.0), (0..50).collect::<Vec<i64>>());
    }

    #[test]
    fn slower_source_is_filled_in_constant_mode() {
        // 10 fps into 25 fps: every frame covers 2.5 ticks
        let out = run(Mode::Cfr, 10, 2.5, 2.5);
        assert_eq!(out, (0..out.len() as i64).collect::<Vec<i64>>());
        assert!((24..=26).contains(&out.len()), "{}", out.len());
        // ... and keeps its timestamps in variable mode
        assert_eq!(run(Mode::Vfr, 4, 2.5, 2.5), vec![0, 3, 5, 8]);
    }

    #[test]
    fn gaps_are_filled_with_the_previous_frame() {
        let mut v = VideoSync::new(Mode::Cfr);
        assert_eq!(v.frame(0.0, 1.0), Slot { first_pts: 0, prev: 0, count: 1, duration: 1 });
        // the next frame arrives four ticks late: three copies of the previous one first
        let s = v.frame(5.0, 1.0);
        assert_eq!((s.first_pts, s.count), (1, 5));
        assert!(s.prev >= 3);
        assert_eq!(v.dup, 4);
    }

    #[test]
    fn late_start() {
        let mut v = VideoSync::new(Mode::Vscfr);
        assert_eq!(v.frame(10.0, 1.0), Slot { first_pts: 10, prev: 0, count: 1, duration: 1 });
        let mut v = VideoSync::new(Mode::Cfr);
        assert_eq!(v.frame(10.0, 1.0).count, 11);
    }

    /// Which muxers ffmpeg 8.1 gives a constant rate.
    #[test]
    fn default_modes() {
        for f in ["md5", "hash", "streamhash", "framemd5", "framecrc", "mp4", "mov", "matroska", "nut", "mpegts"] {
            assert_eq!(Mode::for_format(f), Mode::Vfr, "{f}");
        }
        for f in ["crc", "rawvideo", "h264", "hls", "dash", "segment", "tee", "ipod", "3gp", "yuv4mpegpipe", "image2"] {
            assert_eq!(Mode::for_format(f), Mode::Cfr, "{f}");
        }
        assert_eq!(Mode::for_format("null"), Mode::Passthrough);
        assert_eq!(Mode::parse("auto"), Ok(None));
        assert!(Mode::parse("1").is_err());
    }
}
