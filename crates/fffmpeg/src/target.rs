//! `-target`: the options for the discs of the nineties in one word.
//!
//! ffmpeg's values. Those for `-b:v`, `-b:a` and `-g` are defaults (the ones on the command
//! line win wherever they stand); the others count from where `-target` stands.
use crate::cli::{CommandLine, FileOpts, Opt};
use crate::fail::Failure;
use fffmpeg_core::Rational;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Norm {
    Pal,
    Ntsc,
    Film,
}

fn failure(line: &str, value: &str, url: &str, what: &str, code: u8) -> Failure {
    Failure {
        code,
        text: format!(
            "{line}\nFailed to set value '{value}' for option 'target': {what}\nError parsing options for output file \
             {url}.\nError opening output files: {what}"
        ),
    }
}

/// The options `target` stands for. `rates`: of the video streams of the inputs.
fn options(target: &str, rates: &[Rational], url: &str) -> Result<Vec<(&'static str, &'static str, String)>, Failure> {
    let refuse = |line: &str| failure(line, target, url, "Invalid argument", 234);
    let named = [("pal-", Norm::Pal), ("ntsc-", Norm::Ntsc), ("film-", Norm::Film)]
        .iter()
        .find_map(|(prefix, norm)| target.strip_prefix(prefix).map(|rest| (Some(*norm), rest)));
    let (norm, kind) = named.unwrap_or((None, target));
    if kind.starts_with("dv") && !kind.starts_with("dvd") {
        return Err(failure(
            "FFFmpeg has no DV encoder and no DV muxer.",
            target,
            url,
            "Not yet implemented in FFFmpeg, patches welcome",
            176,
        ));
    }
    if !["vcd", "svcd", "dvd"].contains(&kind) {
        return Err(refuse(&format!("Unknown target: {target}")));
    }
    let of_input = || {
        rates.iter().find_map(|r| match (r.reduced().num, r.reduced().den) {
            (25, 1) => Some(Norm::Pal),
            (30000 | 24000, 1001) => Some(Norm::Ntsc),
            _ => None,
        })
    };
    let norm = norm.or_else(of_input).ok_or_else(|| {
        refuse(
            "Could not determine norm (PAL/NTSC/NTSC-Film) for target.\nPlease prefix target with \"pal-\", \"ntsc-\" \
             or \"film-\",\nor set a framerate with \"-r xxx\".",
        )
    })?;
    let lines = if norm == Norm::Pal { 576 } else { 480 };
    let rate = match norm {
        Norm::Pal => "25",
        Norm::Ntsc => "30000/1001",
        Norm::Film => "24000/1001",
    };
    // size, bit rates (video, its least and most, buffer), sound
    let (video, audio, size, bits, sound, sector) = match kind {
        "vcd" => {
            let bits = ["1150000", "1150000", "1150000", "327680"];
            ("mpeg1video", "mp2", format!("352x{}", lines / 2), bits, ["224000", "44100"], "2324")
        }
        "svcd" => {
            let bits = ["2040000", "0", "2516000", "1835008"];
            ("mpeg2video", "mp2", format!("480x{lines}"), bits, ["224000", "44100"], "2324")
        }
        _ => {
            let bits = ["6000000", "0", "9000000", "1835008"];
            ("mpeg2video", "ac3", format!("720x{lines}"), bits, ["448000", "48000"], "2048")
        }
    };
    let mut o = vec![
        ("c", "v", video.to_string()),
        ("c", "a", audio.to_string()),
        ("f", "", kind.to_string()),
        ("s", "", size),
        ("r", "", rate.to_string()),
        ("g", "", String::from(if norm == Norm::Pal { "15" } else { "18" })),
        ("b", "v", bits[0].to_string()),
        ("minrate", "v", bits[1].to_string()),
        ("maxrate", "v", bits[2].to_string()),
        ("bufsize", "v", bits[3].to_string()),
        ("b", "a", sound[0].to_string()),
        ("ar", "", sound[1].to_string()),
        ("packetsize", "", sector.to_string()),
    ];
    match kind {
        "vcd" => {
            o.push(("ac", "", String::from("2")));
            o.push(("muxrate", "", String::from("1411200")));
            o.push(("muxpreload", "", String::from("0.44")));
        }
        "svcd" => o.push(("scan_offset", "", String::from("1"))),
        _ => o.push(("muxrate", "", String::from("10080000"))),
    }
    Ok(o)
}

fn expand(file: &mut FileOpts, rates: &[Rational]) -> Result<(), Failure> {
    while let Some(at) = file.opts.iter().position(|o| o.name == "target") {
        let target = file.opts.remove(at).value;
        let given = |name: &str, spec: &str| {
            file.opts
                .iter()
                .any(|o| o.name == name && (o.spec.is_empty() || spec.is_empty() || o.spec.starts_with(spec)))
        };
        let new: Vec<Opt> = options(&target, rates, &file.url)?
            .into_iter()
            .filter(|(name, spec, _)| !(["b", "g"].contains(name) && given(name, spec)))
            .map(|(name, spec, value)| Opt { name: name.to_string(), spec: spec.to_string(), value })
            .collect();
        file.opts.splice(at..at, new);
    }
    Ok(())
}

/// The command line with what every `-target` stands for, if there is one.
pub fn expand_targets(cl: &CommandLine, rates: &[Rational]) -> Result<Option<CommandLine>, Failure> {
    if !cl.outputs.iter().any(|o| o.get("target").is_some()) {
        return Ok(None);
    }
    let mut cl = cl.clone();
    cl.outputs.iter_mut().try_for_each(|o| expand(o, rates))?;
    Ok(Some(cl))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(line: &str, rate: Rational) -> Result<FileOpts, String> {
        let args: Vec<String> = format!("-i a {line} out").split(' ').map(str::to_string).collect();
        let cl = CommandLine::parse(&args).unwrap();
        let done = expand_targets(&cl, &[rate]).map_err(|f| f.text)?;
        Ok(done.unwrap_or(cl).outputs.remove(0))
    }

    #[test]
    fn what_a_target_stands_for() {
        let pal = Rational::new(25, 1);
        let o = run("-s 176x144 -target vcd -g 5", pal).unwrap();
        assert_eq!(
            (o.get("s"), o.get("f"), o.get("r"), o.get("g")),
            (Some("352x288"), Some("vcd"), Some("25"), Some("5"))
        );
        // the rate of the pictures wins from anywhere, the size from behind
        let o = run("-b:v 1500k -target film-dvd -s 176x144", pal).unwrap();
        assert_eq!((o.get("s"), o.get("r"), o.get("maxrate")), (Some("176x144"), Some("24000/1001"), Some("9000000")));
        assert!(!o.opts.iter().any(|o| o.value == "6000000"));
        assert_eq!(run("-target svcd", Rational::new(24000, 1001)).unwrap().get("s"), Some("480x480"));
        assert!(run("-target dvd", Rational::new(30, 1)).unwrap_err().starts_with("Could not determine norm"));
        assert!(run("-target dvd-x", pal).unwrap_err().starts_with("Unknown target: dvd-x"));
        assert!(run("-target pal-dv50", pal).is_err());
        assert_eq!(run("-g 3", pal).unwrap().opts.len(), 1);
    }
}
