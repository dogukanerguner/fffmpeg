//! `-c:v smart` with filters that are on for a part of the time (`enable='between(t,5,8)'`, or
//! `fade`): the pictures they change are filtered and coded anew, the others stay as they are.
//!
//! Only the pictures for which a filter is on go through the graph, so every filter on the way
//! from the input to the output has to make one picture of one picture, and must not remember or
//! count them. Chains that begin in a source (`movie=logo.png`) are free: they go by the time.
use crate::graph::{parse_graph, Graph, ParsedFilter};
use fffmpeg_core::expr::Expr;
use fffmpeg_core::rational::parse_time;
use fffmpeg_core::traits::LinkInfo;
use fffmpeg_core::{Error, Frame, PixelFormat, Rational, Result, VideoFrame};

/// Filters that make one picture of one picture and know nothing of the others.
const PER_PICTURE: &[&str] = &[
    "avgblur",
    "boxblur",
    "chromashift",
    "colorbalance",
    "colorchannelmixer",
    "colorhold",
    "colorize",
    "colorlevels",
    "colorspace",
    "colortemperature",
    "convolution",
    "curves",
    "delogo",
    "drawbox",
    "drawgrid",
    "drawtext",
    "edgedetect",
    "eq",
    "fade",
    "fillborders",
    "gblur",
    "haldclut",
    "hflip",
    "histeq",
    "hue",
    "lenscorrection",
    "limiter",
    "lut",
    "lut3d",
    "lutrgb",
    "lutyuv",
    "monochrome",
    "negate",
    "overlay",
    "perspective",
    "pixelize",
    "rgbashift",
    "rotate",
    "smartblur",
    "sobel",
    "swapuv",
    "unsharp",
    "vflip",
    "vibrance",
    "vignette",
];

/// Options whose values are texts and names, not expressions.
const TEXTS: &[&str] = &["text", "textfile", "fontfile", "font", "file", "f", "enable", "filename", "color", "c"];

/// When a filter changes the picture shown at `t` seconds.
struct Switch {
    enable: Option<Expr>,
    /// `fade`: up to here (`in`), or from here on (`out`).
    until: Option<f64>,
    from: Option<f64>,
}

impl Switch {
    fn on(&self, t: f64, w: usize, h: usize) -> bool {
        self.enable.as_ref().is_none_or(|e| e.eval(&[t, f64::NAN, w as f64, h as f64]) != 0.0)
            && self.until.is_none_or(|e| t <= e)
            && self.from.is_none_or(|s| t >= s)
    }
}

pub struct RangeFilter {
    desc: String,
    switches: Vec<Switch>,
    size: (usize, usize),
    graph: Option<Graph>,
    /// Ticks added to the times of the file, for the filters.
    pub shift: i64,
    pub tb: Rational,
    label: String,
}

/// Does an expression name the number of the picture?
fn counts(text: &str) -> bool {
    let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    text.split(|c| !word(c)).any(|w| matches!(w, "n" | "N"))
}

impl RangeFilter {
    pub fn new(desc: &str, size: (usize, usize), tb: Rational, label: &str) -> Result<RangeFilter> {
        let no = |why: String| Error::arg(format!("{label} -c:v smart with a filter: {why}"));
        let chains = parse_graph(desc)?;
        let mut switches = Vec::new();
        for f in main_way(&chains).map_err(&no)? {
            let name = &f.name;
            if !PER_PICTURE.contains(&&name[..]) {
                return Err(no(format!(
                    "'{name}' does not work picture by picture, so nothing could be copied. Name an encoder."
                )));
            }
            let opts = crate::graph::filter_args(name, &f.args);
            if opts.iter().any(|(k, v)| {
                k == "timecode" || v.contains("%{n}") || v.contains("%{frame_num") || !TEXTS.contains(&k) && counts(v)
            }) {
                return Err(no(format!("'{name}' counts pictures, and it does not see all of them; use t, the time.")));
            }
            let enable = match opts.get("enable") {
                Some(e) => Some(Expr::parse(e, &["t", "pos", "w", "h"]).map_err(|e| {
                    no(format!("the enable expression of '{name}' has to go by t, the time in seconds ({e})"))
                })?),
                None => None,
            };
            let mut switch = Switch { enable, until: None, from: None };
            if name == "fade" {
                let get = |names: [&str; 2]| names.iter().find_map(|n| opts.get(n));
                if get(["start_frame", "s"]).is_some() || get(["nb_frames", "n"]).is_some() {
                    return Err(no(String::from("'fade' counts pictures here; give the times: fade=in:st=0:d=1.")));
                }
                let time = |names: [&str; 2]| -> Result<Option<f64>> {
                    get(names)
                        .map(|v| {
                            parse_time(v).map(|t| t as f64 / 1e6).ok_or_else(|| no(format!("'{v}' is not a time")))
                        })
                        .transpose()
                };
                let start = time(["start_time", "st"])?.unwrap_or(0.0);
                let Some(d) = time(["duration", "d"])? else {
                    return Err(no(String::from("'fade' needs its duration: fade=in:st=0:d=1.")));
                };
                match get(["type", "t"]) {
                    Some("out" | "1") => switch.from = Some(start),
                    _ => switch.until = Some(start + d),
                }
            } else if switch.enable.is_none() {
                return Err(no(format!(
                    "'{name}' changes every picture. Say when it is on ({name}=...:enable='between(t,5,8)'), or name \
                     an encoder."
                )));
            }
            switches.push(switch);
        }
        // (what the graph itself refuses is refused before anything is written)
        let graph = Graph::parse(desc, crate::registry())?;
        if graph.inputs.len() != 1 || graph.outputs.len() != 1 {
            return Err(no(String::from("the graph has to have one input and one output")));
        }
        Ok(RangeFilter {
            desc: desc.to_string(),
            switches,
            size,
            graph: Some(graph),
            shift: 0,
            tb,
            label: label.to_string(),
        })
    }

    fn secs(&self, pts: i64) -> f64 {
        (pts + self.shift) as f64 * self.tb.as_f64()
    }

    /// Is the picture shown at `pts` one that changes?
    pub fn changes(&self, pts: i64) -> bool {
        let t = self.secs(pts);
        self.switches.iter().any(|s| s.on(t, self.size.0, self.size.1))
    }

    /// The picture as the filters make it.
    pub fn apply(&mut self, mut v: VideoFrame, rate: Rational) -> Result<VideoFrame> {
        let no = |why: &str| Error::invalid(format!("{} -c:v smart: the filter '{}' {why}", self.label, self.desc));
        let pts = v.pts.unwrap_or(0);
        let t = self.secs(pts);
        let (format, w, h) = (v.format, v.width, v.height);
        let Some(graph) = &mut self.graph else { return Err(no("has ended")) };
        if !graph.is_configured() {
            let mut link = LinkInfo::video(w, h, format, rate, self.tb);
            (link.sar, link.color) = (v.sar, v.color);
            graph.outputs[0].accept = Some(vec![format]);
            graph.configure(&[link])?;
        }
        let (duration, sar, color) = (v.duration, v.sar, v.color);
        v.pts = Some(pts + self.shift);
        v.time_base = self.tb;
        // A filter that joins two streams holds the last picture back while the other goes on. The
        // same one half a tick later drives it out, and comes out itself with the next: what is
        // not shown at `t` is not wanted.
        let mut again = v.clone();
        again.pts = Some(2 * (pts + self.shift) + 1);
        again.time_base = Rational::new(self.tb.num, 2 * self.tb.den);
        let quarter = self.tb.as_f64() / 4.0;
        let found = |graph: &mut Graph| {
            graph.take_outputs().into_iter().find_map(|(_, f)| match f {
                Frame::Video(f) if (f.pts.unwrap_or(0) as f64 * f.time_base.as_f64() - t).abs() < quarter => Some(f),
                _ => None,
            })
        };
        graph.pull_sources_until(t)?;
        graph.push(0, Frame::Video(v))?;
        let mut out = found(graph);
        if out.is_none() {
            // (the next picture of a source decides which one belongs here)
            graph.push(0, Frame::Video(again))?;
            let mut ahead = 0.0;
            while out.is_none() && ahead < 60.0 {
                ahead += 0.5;
                graph.pull_sources(Some(t + ahead))?;
                out = found(graph);
            }
        }
        let Some(mut out) = out else { return Err(no("holds pictures back")) };
        if (out.format, out.width, out.height) != (format, w, h) {
            return Err(no(&format!(
                "makes pictures of {}x{} {} of {w}x{h} {}; they have to stay as they are",
                out.width,
                out.height,
                out.format.name(),
                PixelFormat::name(format)
            )));
        }
        (out.pts, out.time_base, out.duration, out.sar, out.color) = (Some(pts), self.tb, duration, sar, color);
        out.hold_us = 0;
        Ok(out)
    }
}

/// The filters between the input and the output of the graph, in order. Where several inputs
/// meet, the picture is the first.
fn main_way(chains: &[Vec<ParsedFilter>]) -> std::result::Result<Vec<&ParsedFilter>, String> {
    let source =
        |f: &ParsedFilter| matches!(&f.name[..], "movie" | "color" | "testsrc" | "testsrc2" | "nullsrc" | "smptebars");
    let made: Vec<&String> = chains.iter().flatten().flat_map(|f| &f.out_labels).collect();
    let open = |c: &&Vec<ParsedFilter>| {
        c.first().is_some_and(|f| !source(f) && f.in_labels.first().is_none_or(|l| !made.contains(&l)))
    };
    let mut starts = chains.iter().filter(open);
    let (Some(mut chain), None) = (starts.next(), starts.next()) else {
        return Err(String::from("the graph has to have one input (a logo comes from movie=logo.png in the graph)"));
    };
    let mut way: Vec<&ParsedFilter> = Vec::new();
    loop {
        for (i, f) in chain.iter().enumerate() {
            if i > 0 && !f.in_labels.is_empty() {
                return Err(format!("begin a new chain in front of '{}', whose inputs have labels", f.name));
            }
            if f.out_labels.len() > 1 {
                return Err(format!("'{}' has more than one output", f.name));
            }
            way.push(f);
        }
        let label = chain.last().and_then(|f| f.out_labels.first());
        let next = label.and_then(|l| chains.iter().find(|c| c.first().is_some_and(|f| f.in_labels.contains(l))));
        match next {
            None => return Ok(way),
            Some(c) if c[0].in_labels.first() != label => {
                return Err(format!("the picture has to be the first input of '{}'", c[0].name));
            }
            Some(_) if way.len() > 100 => return Err(String::from("the graph goes in circles")),
            Some(c) => chain = c,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make(desc: &str) -> Result<RangeFilter> {
        RangeFilter::new(desc, (64, 48), Rational::new(1, 1000), "[test]")
    }

    fn on(desc: &str) -> Vec<i64> {
        let f = make(desc).unwrap();
        (0..10).filter(|&t| f.changes(t * 1000)).collect()
    }

    #[test]
    fn the_pictures_that_change_are_known() {
        assert_eq!(on("negate=enable='between(t,2,4)'"), [2, 3, 4]);
        assert_eq!(on("negate=enable='between(t,2,3)',hflip=enable='gte(t,8)'"), [2, 3, 8, 9]);
        assert_eq!(on("fade=in:st=0:d=1.5,fade=t=out:st=8:d=1"), [0, 1, 8, 9]);
        assert_eq!(on("color=red:s=8x8[l];[in][l]overlay=enable='lt(t,1)'[out]"), [0]);
        assert_eq!(
            on("[in]negate=enable='eq(t,3)'[a];color=red:s=8x8,negate[l];[a][l]overlay=enable='eq(t,5)'"),
            [3, 5]
        );
    }

    #[test]
    fn what_cannot_go_picture_by_picture_is_refused() {
        for desc in [
            "negate",
            "tmix=frames=3:enable='lt(t,1)'",
            "scale=32:24",
            "negate=enable='between(n,2,4)'",
            "fade=in:0:30",
            "color=red:s=8x8[l];[l][in]overlay=enable='lt(t,1)'",
            "color=red:s=8x8[l];[in][l]overlay=x=n*2:enable='lt(t,1)'",
            "split[a][b];[a][b]overlay=enable='lt(t,1)'",
            "overlay=enable='lt(t,1)'",
        ] {
            assert!(make(desc).is_err(), "{desc}");
        }
    }
}
