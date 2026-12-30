//! `-debug_ts`: the timestamps of packets and frames on their way through the program, in
//! ffmpeg's words, one line per station.

use crate::fail::ctx;
use crate::log_info;
use fffmpeg_core::{rescale, Frame, MediaType, Packet, PictureType, Rational};
use std::sync::atomic::{AtomicBool, Ordering};

static ON: AtomicBool = AtomicBool::new(false);

pub fn set(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// Six decimals, or six digits of a time below one second, without the zeros at the end.
fn seconds(v: f64) -> String {
    let small = if v == 0.0 { 0 } else { (-v.abs().log10().floor()).max(0.0) as usize };
    let s = format!("{:.*}", 5 + small.max(1), v);
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

/// A timestamp, and the same in seconds.
fn both(t: Option<i64>, tb: Rational) -> (String, String) {
    match t {
        Some(t) => (t.to_string(), seconds(t as f64 * tb.as_f64())),
        None => (String::from("NOPTS"), String::from("NOPTS")),
    }
}

/// `pts:.. pts_time:.. dts:.. dts_time:.. duration:.. duration_time:..`
fn times(p: &Packet, prefix: &str) -> String {
    let (pts, pts_t) = both(p.pts, p.time_base);
    let (dts, dts_t) = both(p.dts, p.time_base);
    let (d, d_t) = both(Some(p.duration), p.time_base);
    format!(
        "{prefix}pts:{pts} {prefix}pts_time:{pts_t} {prefix}dts:{dts} {prefix}dts_time:{dts_t} duration:{d} \
         duration_time:{d_t}"
    )
}

/// `demuxer ->`: a packet as the file has it (`stage` 0), with the start of the file taken
/// off (1), and as the program goes on with it (2, with the sum of all shifts).
pub fn demuxed(stage: usize, file: usize, media: MediaType, codec: &str, p: &Packet, offset_us: i64) {
    let name = ["demuxer", "demuxer+tsfixup", "demuxer+ffmpeg"][stage.min(2)];
    let off = match stage {
        2 => format!(" off:{offset_us} off_time:{}", both(Some(offset_us), Rational::MICROS).1),
        _ => String::new(),
    };
    let s = p.stream_index;
    log_info!(
        "{} {name} -> ist_index:{file}:{s} type:{} {}{off}",
        ctx(&format!("{}ist#{file}:{s}/{codec}", media.letter())),
        media.name(),
        times(p, "pkt_")
    );
}

/// The name of a codec behind the slash of a stream's label.
fn codec_of(label: &str) -> &str {
    label.split_once('/').map_or("", |(_, c)| c)
}

pub fn decoded(label: &str, f: &Frame) {
    let tb = f.time_base();
    let (pts, pts_t) = both(f.pts(), tb);
    let (duration, more) = match f {
        Frame::Video(v) => {
            let kind = match v.pict_type {
                PictureType::Unknown => 0,
                PictureType::I => 1,
                PictureType::P => 2,
                PictureType::B => 3,
                PictureType::S => 4,
            };
            (v.duration, format!(" keyframe:{} frame_type:{kind}", u8::from(v.key)))
        }
        Frame::Audio(a) => {
            (rescale(a.samples() as i64, Rational::new(1, a.sample_rate.max(1) as i64), tb), String::new())
        }
    };
    log_info!(
        "{} {} decoder -> pts:{pts} pts_time:{pts_t} duration:{duration} duration_time:{}{more} time_base:{}/{}",
        ctx(label),
        ctx(&format!("dec:{}", codec_of(label))),
        both(Some(duration), tb).1,
        tb.num,
        tb.den
    );
}

fn encoder(label: &str) -> String {
    format!("{} {}", ctx(label), ctx(&format!("enc:{}", codec_of(label))))
}

pub fn encoder_takes(label: &str, f: &Frame) {
    let (tb, kind) = (f.time_base(), if f.is_video() { "video" } else { "audio" });
    let (pts, pts_t) = both(f.pts(), tb);
    let c = encoder(label);
    log_info!("{c} encoder <- type:{kind} frame_pts:{pts} frame_pts_time:{pts_t} time_base:{}/{}", tb.num, tb.den);
}

pub fn encoder_gives(label: &str, media: MediaType, p: &Packet) {
    log_info!("{} encoder -> type:{} {}", encoder(label), media.name(), times(p, "pkt_"));
}

pub fn muxed(label: &str, p: &Packet) {
    log_info!("{} muxer <- {} size:{}", ctx(label), times(p, ""), p.size());
}

/// A frame that leaves the filters for output stream `file`:`o`.
pub fn filtered(file: usize, o: usize, f: &Frame) {
    let tb = f.time_base();
    let (pts, pts_t) = both(f.pts(), tb);
    let c = ctx(&format!("{}f#{file}:{o}", if f.is_video() { 'v' } else { 'a' }));
    log_info!("{c} filter_raw -> pts:{pts} pts_time:{pts_t} time_base:{}/{}", tb.num, tb.den);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wording() {
        let p = Packet {
            pts: Some(1536),
            dts: None,
            duration: 512,
            time_base: Rational::new(1, 12800),
            ..Default::default()
        };
        assert_eq!(
            times(&p, "pkt_"),
            "pkt_pts:1536 pkt_pts_time:0.12 pkt_dts:NOPTS pkt_dts_time:NOPTS duration:512 duration_time:0.04"
        );
        assert_eq!(both(Some(4180), Rational::new(1, 90000)).1, "0.0464444");
        assert_eq!(both(Some(-3020), Rational::new(1, 90000)).1, "-0.0335556");
        assert_eq!(both(Some(-11_376_778), Rational::MICROS).1, "-11.376778");
        assert_eq!((seconds(0.0), seconds(10.0), seconds(0.286_444_4)), ("0".into(), "10".into(), "0.286444".into()));
    }
}
