//! `lut`, `lutyuv`, `lutrgb`: per-component lookup tables computed from expressions.
use super::{apply_rgb_luts, non_identity};
use crate::common::{self, VideoFilter};
use fffmpeg_core::expr::Expr;
use fffmpeg_core::{Error, Filter, LinkInfo, Options, PixelFormat, Registry, Result, VideoFrame};

const POSITIONAL: &[&str] = &["c0", "c1", "c2", "c3", "y", "u", "v", "r", "g", "b", "a"];
const VARS: &[&str] = &["w", "h", "val", "maxval", "minval", "negval", "clipval"];

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Any,
    Yuv,
    Rgb,
}

pub fn register(reg: &mut Registry) {
    common::add(reg, "lut", "Compute and apply a lookup table to the RGB/YUV input video.", POSITIONAL, |o| {
        make(o, Mode::Any, "lut")
    });
    common::add(reg, "lutyuv", "Compute and apply a lookup table to the YUV input video.", POSITIONAL, |o| {
        make(o, Mode::Yuv, "lutyuv")
    });
    common::add(reg, "lutrgb", "Compute and apply a lookup table to the RGB input video.", POSITIONAL, |o| {
        make(o, Mode::Rgb, "lutrgb")
    });
}

fn is_ident(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

/// Split the text of a call's argument list (after the opening parenthesis) into its
/// top-level arguments; returns them and the index just past the closing parenthesis.
fn split_args(s: &str) -> Option<(Vec<&str>, usize)> {
    let b = s.as_bytes();
    let (mut depth, mut start, mut args) = (0usize, 0usize, Vec::new());
    for (i, &c) in b.iter().enumerate() {
        match c {
            b'(' => depth += 1,
            b')' if depth == 0 => {
                args.push(&s[start..i]);
                return Some((args, i + 1));
            }
            b')' => depth -= 1,
            b',' if depth == 0 => {
                args.push(&s[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    None
}

/// The lut filters add `clip(x)`, `gammaval(g)` and `gammaval709(g)` to the expression
/// language. The core evaluator has no user functions, so expand them textually.
fn expand_functions(s: &str, depth: usize) -> Result<String> {
    if depth > 32 {
        return Err(Error::arg("lut: expression nested too deeply"));
    }
    let b = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < b.len() {
        if b[i].is_ascii_alphabetic() || b[i] == b'_' {
            let start = i;
            while i < b.len() && is_ident(b[i]) {
                i += 1;
            }
            let name = &s[start..i];
            let mut j = i;
            while j < b.len() && b[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < b.len() && b[j] == b'(' {
                let (args, used) = split_args(&s[j + 1..]).ok_or_else(|| Error::arg("lut: unbalanced parentheses"))?;
                let args: Vec<String> = args.iter().map(|a| expand_functions(a, depth + 1)).collect::<Result<_>>()?;
                i = j + 1 + used;
                let span = "(maxval-minval)";
                let level = format!("((clipval-minval)/{span})");
                match (name, args.len()) {
                    ("clip", 1) => out.push_str(&format!("clip({},minval,maxval)", args[0])),
                    ("gammaval", 1) => out.push_str(&format!("(pow({level},({}))*{span}+minval)", args[0])),
                    ("gammaval709", 1) => out.push_str(&format!(
                        "(if(lt({level},0.018),4.5*{level},1.099*pow({level},1/({}))-0.099)*{span}+minval)",
                        args[0]
                    )),
                    _ => {
                        out.push_str(name);
                        out.push('(');
                        out.push_str(&args.join(","));
                        out.push(')');
                    }
                }
            } else {
                out.push_str(name);
            }
        } else {
            // Push the whole (possibly multi-byte) character.
            let ch_len = s[i..].chars().next().map_or(1, |c| c.len_utf8());
            out.push_str(&s[i..i + ch_len]);
            i += ch_len;
        }
    }
    Ok(out)
}

fn make(o: &Options, mode: Mode, name: &'static str) -> Result<Box<dyn Filter>> {
    common::check_known(name, o, POSITIONAL)?;
    let aliases: [&[&str]; 4] = [&["c0", "y", "r"], &["c1", "u", "g"], &["c2", "v", "b"], &["c3", "a"]];
    let mut exprs = Vec::with_capacity(4);
    for names in aliases {
        match common::opt(o, names) {
            Some(s) if s.trim() != "clipval" || mode == Mode::Any => {
                let text = expand_functions(s, 0)?;
                let e =
                    Expr::parse(&text, VARS).map_err(|e| Error::arg(format!("{name}: option '{}': {e}", names[0])))?;
                exprs.push(Some(e));
            }
            Some(_) => exprs.push(Some(Expr::parse("clipval", VARS)?)),
            None => exprs.push(None),
        }
    }
    Ok(common::wrap(Lut { mode, name, exprs, luts: [None; 4], deep: Default::default() }))
}

struct Lut {
    mode: Mode,
    name: &'static str,
    /// `None` = default (`clipval`).
    exprs: Vec<Option<Expr>>,
    luts: [Option<[u8; 256]>; 4],
    /// The tables of formats with more than eight bits.
    deep: [Vec<u16>; 4],
}

impl VideoFilter for Lut {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        // Gray is handled as its luma plane (ffmpeg converts it to full range 4:4:4 first,
        // which leaves the same luma).
        let yuv: &[&[PixelFormat]] = &[
            common::YUV8,
            common::YUVA8,
            &[PixelFormat::Gray8],
            common::YUV10,
            common::YUV12,
            common::YUVA10,
            common::YUVA12,
        ];
        let rgb: &[&[PixelFormat]] = &[common::RGB8, common::GBR8, common::GBR_DEEP];
        Some(match self.mode {
            Mode::Yuv => common::fmts(yuv),
            Mode::Rgb => common::fmts(rgb),
            Mode::Any => {
                let deep: &[&[PixelFormat]] =
                    &[common::YUV10, common::YUV12, common::YUVA10, common::YUVA12, common::GRAY_DEEP];
                common::fmts(&[&yuv[..3], rgb, deep].concat())
            }
        })
    }
    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        let fmt = input.pix_fmt;
        let limited = fmt.is_yuv() && !input.color.is_full();
        let default = Expr::parse("clipval", VARS)?;
        for c in 0..4 {
            let unit = (1 << (fmt.desc().depth - 8)) as f64;
            let peak = common::peak(fmt) as f64;
            // (of planar RGB and gray with more bits ffmpeg only uses the values up to white with eight)
            let top = if fmt.is_yuv() { peak } else { 255.0 * unit };
            let (min, max) = match (limited, c) {
                (true, 0) => (16.0 * unit, 235.0 * unit),
                (true, 1) | (true, 2) => (16.0 * unit, 240.0 * unit),
                _ => (0.0, top),
            };
            let e = self.exprs[c].as_ref().unwrap_or(&default);
            let mut lut = vec![0u16; common::peak(fmt) as usize + 1];
            for (i, out) in lut.iter_mut().enumerate() {
                let val = i as f64;
                let clipval = val.clamp(min, max);
                let negval = (min + max - val).clamp(min, max);
                let r = e.eval(&[input.width as f64, input.height as f64, val, max, min, negval, clipval]);
                if r.is_nan() {
                    return Err(Error::arg(format!(
                        "{}: expression for component {c} evaluates to NaN for val={i}",
                        self.name
                    )));
                }
                *out = r.clamp(0.0, top) as u16;
            }
            if fmt.desc().depth > 8 {
                self.deep[c] = lut;
            } else {
                self.luts[c] = non_identity(std::array::from_fn(|i| lut[i] as u8));
            }
        }
        Ok(input.clone())
    }
    fn filter(&mut self, mut frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let fmt = frame.format;
        if fmt.desc().depth > 8 {
            for p in 0..frame.planes.len().min(4) {
                // (planes G, B, R, A)
                let lut = &self.deep[if fmt.is_rgb() { [1, 2, 0, 3][p] } else { p }];
                let (w, h) = common::plane_dims(fmt, p, frame.width, frame.height);
                common::apply_table(&mut frame.planes[p], w, h, true, lut);
            }
        } else if fmt.is_rgb() {
            apply_rgb_luts(&mut frame, &self.luts);
        } else {
            for p in 0..frame.planes.len().min(4) {
                if let Some(l) = &self.luts[p] {
                    let (w, h) = common::plane_dims(fmt, p, frame.width, frame.height);
                    super::apply_lut(&mut frame.planes[p], w, h, l);
                }
            }
        }
        out.push(frame);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::expand_functions;
    use crate::testutil::*;
    use fffmpeg_core::PixelFormat;

    #[test]
    fn expansion() {
        assert_eq!(expand_functions("clip(val*2)", 0).unwrap(), "clip(val*2,minval,maxval)");
        assert_eq!(expand_functions("clip(val,1,2)+min(a,b)", 0).unwrap(), "clip(val,1,2)+min(a,b)");
        assert!(expand_functions("gammaval(0.5)", 0).unwrap().starts_with("(pow("));
        assert!(expand_functions("clip(val", 0).is_err());
    }

    #[test]
    fn identity_and_timestamps() {
        assert_identity("lutrgb", "", PixelFormat::Rgb24);
        assert_identity("lut", "c0=val:c1=val:c2=val", PixelFormat::Yuv420p);
        assert_identity("lutrgb", "r=val:g=clipval", PixelFormat::Gbrp);
        // In-range limited YUV passes the default clipval untouched.
        assert_identity("lutyuv", "", PixelFormat::Yuv420p);
        assert_timestamps("lutyuv", "y=negval", PixelFormat::Yuv420p);
    }

    #[test]
    fn known_values() {
        let out = run_ok("lutyuv", "y=negval:u=128:v=val+3", vec![solid(PixelFormat::Yuv420p, 8, 8, &[20, 99, 100])]);
        assert_eq!((out[0].planes[0].data[0], out[0].planes[1].data[0], out[0].planes[2].data[0]), (231, 128, 103));
        let out = run_ok("lutrgb", "r=negval:g=val/2:b=maxval", vec![solid(PixelFormat::Bgr24, 8, 8, &[10, 21, 30])]);
        assert_eq!(&out[0].planes[0].data[..3], &[255, 10, 225]);
        let out = run_ok("lutrgb", "0:val*2:a=7", vec![solid(PixelFormat::Rgba, 8, 8, &[10, 200, 30, 40])]);
        assert_eq!(&out[0].planes[0].data[..4], &[0, 255, 30, 7]);
        let out = run_ok("lut", "c0=gammaval(0.5)", vec![solid(PixelFormat::Gray8, 8, 8, &[64])]);
        assert_eq!(out[0].planes[0].data[0], 127);
        let out = run_ok("lutyuv", "y=clip(val-100)", vec![solid(PixelFormat::Yuv444p, 8, 8, &[110, 128, 128])]);
        assert_eq!(out[0].planes[0].data[0], 16);
        assert!(run("lutyuv", "y=bogus(1)", clip(PixelFormat::Yuv420p, 8, 8, 1)).is_err());
    }

    #[test]
    fn matches_ffmpeg() {
        let yuv = clip(PixelFormat::Yuv420p, 96, 64, 2);
        for a in [
            "y=negval:u=negval:v=negval",
            "y=gammaval(0.5)",
            "y=val*1.3-20:u=clip(val+40\\,minval\\,maxval)",
            "y=gammaval709(2.2)",
        ] {
            assert_matches_ffmpeg("lutyuv", a, &format!("lutyuv={a}"), &yuv, 99.0);
        }
        assert_matches_ffmpeg("lut", "c0=val/2:c2=255-val", "lut=c0=val/2:c2=255-val", &yuv, 99.0);
        let rgb = clip(PixelFormat::Rgb24, 96, 64, 2);
        for a in ["r=negval:g=val*0.5:b=gammaval(2)", "r=0", "g=if(gt(val\\,128)\\,255\\,0)"] {
            assert_matches_ffmpeg("lutrgb", a, &format!("lutrgb={a}"), &rgb, 99.0);
        }
        let bgr = clip(PixelFormat::Bgr24, 96, 64, 1);
        assert_matches_ffmpeg("lut", "c0=0", "lut=c0=0", &bgr, 99.0);
    }
}
