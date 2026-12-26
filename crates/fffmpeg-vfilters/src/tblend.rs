//! `tblend`: blend every frame with the one before it. The new frame is the top layer
//! (`A`), the previous one the bottom layer (`B`); the first frame produces no output.
//! The blending itself is the `blend` filter's.
use crate::multi::make_blend;
use fffmpeg_core::{Error, Filter, FilterOutput, Frame, LinkInfo, MediaType, Options, PixelFormat, Rational, Result};
use std::collections::VecDeque;

pub struct TBlend {
    blend: Box<dyn Filter>,
    prev: Option<fffmpeg_core::VideoFrame>,
    /// Timing of the outputs still inside `blend` (it releases a pair one step late).
    stamps: VecDeque<(Option<i64>, i64, Rational)>,
    counter: i64,
}

pub fn make_tblend(o: &Options) -> Result<Box<dyn Filter>> {
    for k in ["shortest", "repeatlast", "eof_action"] {
        if o.contains(k) {
            return Err(Error::arg(format!("tblend: Option '{k}' not found")));
        }
    }
    Ok(Box::new(TBlend { blend: make_blend(o)?, prev: None, stamps: VecDeque::new(), counter: 0 }))
}

impl TBlend {
    fn restamp(&mut self, tmp: &mut FilterOutput, out: &mut FilterOutput) {
        for (_, f) in tmp.drain(..) {
            if let Frame::Video(mut v) = f {
                if let Some((pts, dur, tb)) = self.stamps.pop_front() {
                    (v.pts, v.duration, v.time_base) = (pts, dur, tb);
                }
                out.push((0, Frame::Video(v)));
            }
        }
    }
}

impl Filter for TBlend {
    fn inputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video]
    }
    fn outputs(&self) -> Vec<MediaType> {
        vec![MediaType::Video]
    }
    fn accepted_pix_fmts(&self, _pad: usize) -> Option<Vec<PixelFormat>> {
        self.blend.accepted_pix_fmts(0)
    }
    fn configure(&mut self, inputs: &[LinkInfo]) -> Result<Vec<LinkInfo>> {
        let Some(inp) = inputs.first() else {
            return Err(Error::arg("tblend: needs one input"));
        };
        self.prev = None;
        self.stamps.clear();
        self.counter = 0;
        self.blend.configure(&[inp.clone(), inp.clone()])
    }
    fn push(&mut self, _pad: usize, frame: Frame, out: &mut FilterOutput) -> Result<()> {
        let cur = frame.into_video()?;
        let Some(mut bottom) = self.prev.replace(cur.clone()) else {
            return Ok(());
        };
        if (bottom.format, bottom.width, bottom.height) != (cur.format, cur.width, cur.height) {
            return Ok(());
        }
        // Inside `blend` the pair travels under a private, strictly increasing
        // timestamp so that its frame pairing cannot pick another partner.
        self.stamps.push_back((cur.pts, cur.duration, cur.time_base));
        let mut top = cur;
        self.counter += 1;
        top.pts = Some(self.counter);
        bottom.pts = Some(self.counter);
        bottom.time_base = top.time_base;
        let mut tmp = FilterOutput::new();
        self.blend.push(1, Frame::Video(bottom), &mut tmp)?;
        self.blend.push(0, Frame::Video(top), &mut tmp)?;
        self.restamp(&mut tmp, out);
        Ok(())
    }
    fn flush(&mut self, out: &mut FilterOutput) -> Result<()> {
        let mut tmp = FilterOutput::new();
        self.blend.flush(&mut tmp)?;
        self.restamp(&mut tmp, out);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fffmpeg_core::VideoFrame;

    fn solid(v: u8, pts: i64) -> VideoFrame {
        let mut f = VideoFrame::new(PixelFormat::Gray8, 8, 4);
        f.planes[0].data.fill(v);
        f.pts = Some(pts);
        f.time_base = Rational::new(1, 25);
        f
    }

    fn run(args: &str, vals: &[u8]) -> Vec<(i64, u8)> {
        let o = fffmpeg_core::registry::parse_filter_args(args, &[]);
        let mut f = make_tblend(&o).unwrap();
        let link = LinkInfo::video(8, 4, PixelFormat::Gray8, Rational::new(25, 1), Rational::new(1, 25));
        f.configure(&[link]).unwrap();
        let mut out = FilterOutput::new();
        for (i, v) in vals.iter().enumerate() {
            f.push(0, Frame::Video(solid(*v, 10 * i as i64)), &mut out).unwrap();
        }
        f.flush(&mut out).unwrap();
        out.into_iter()
            .map(|(_, f)| {
                let v = f.into_video().unwrap();
                (v.pts.unwrap(), v.planes[0].data[0])
            })
            .collect()
    }

    #[test]
    fn pairs_and_timestamps() {
        // Reference values from ffmpeg: average of (10,200) = 105, (200,37) = 118, ...
        let vals = [10u8, 200, 37, 90, 255, 0, 128, 77];
        assert_eq!(
            run("all_mode=average", &vals),
            vec![(10, 105), (20, 118), (30, 63), (40, 172), (50, 127), (60, 64), (70, 102)]
        );
        // The new frame is the top layer.
        assert_eq!(run("all_mode=normal", &vals).iter().map(|x| x.1).collect::<Vec<_>>(), vals[1..].to_vec());
        assert_eq!(run("all_mode=subtract", &[50, 20, 90]), vec![(10, 0), (20, 70)]);
        assert!(run("", &[5]).is_empty());
        let o = fffmpeg_core::registry::parse_filter_args("shortest=1", &[]);
        assert!(make_tblend(&o).is_err());
    }
}
