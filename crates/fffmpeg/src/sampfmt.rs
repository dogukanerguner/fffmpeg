//! Which sample format sound has behind the filters, as ffmpeg settles it. Our filters calculate in what suits
//! them; this decides what an encoder with a choice (FLAC, ALAC, WavPack, ...) is given: behind a filter that
//! works in floating point, FLAC gets 24 bits although the input had 16.
use fffmpeg_core::{Options, SampleFormat};
use SampleFormat::*;

/// The formats a filter takes in ffmpeg, where that is not all of them. (Observed with `ashowinfo` behind each
/// filter, for input in 16 and 32 bits and in floating point.)
pub(crate) fn of_filter(name: &str, options: &Options) -> Vec<SampleFormat> {
    let asked = |keys: &[&str]| {
        let text = keys.iter().find_map(|k| options.get(k)).unwrap_or("");
        text.split(['|', ',']).filter_map(|f| SampleFormat::from_name(f.trim())).collect()
    };
    match name {
        "aformat" => asked(&["sample_fmts", "f"]),
        "aresample" => asked(&["osf", "out_sample_fmt"]),
        "volume" => match options.get("precision") {
            Some("fixed" | "0") => vec![U8, S16, S32],
            Some("double" | "2") => vec![F64],
            _ => vec![F32],
        },
        "acompressor" | "acrusher" | "aeval" | "agate" | "alimiter" | "anequalizer" | "apulsator" | "asubboost"
        | "compand" | "crossfeed" | "deesser" | "dynaudnorm" | "flanger" | "haas" | "loudnorm"
        | "sidechaincompress" | "sidechaingate" | "stereotools" | "tremolo" | "vibrato" => vec![F64],
        "acrossover" | "afftdn" | "amix" | "amultiply" | "anlmdn" | "asoftclip" | "axcorrelate" | "chorus"
        | "crystalizer" | "drmeter" | "extrastereo" | "firequalizer" | "replaygain" | "silenceremove"
        | "speechnorm" | "stereowiden" | "superequalizer" => vec![F32],
        "dcshift" => vec![S32],
        "earwax" | "volumedetect" => vec![S16],
        _ => Vec::new(),
    }
}

/// The one of `accepted` (nothing: any) that is closest to `src`.
pub(crate) fn closest(src: SampleFormat, accepted: &[SampleFormat]) -> SampleFormat {
    if accepted.is_empty() || accepted.contains(&src) {
        return src;
    }
    let pref: &[SampleFormat] = match src {
        U8 => &[S16, S32, F32, F64],
        S16 => &[S32, F32, F64, U8],
        S32 => &[F64, F32, S16, U8],
        F32 => &[F64, S32, S16, U8],
        F64 => &[F32, S32, S16, U8],
    };
    pref.iter().copied().find(|f| accepted.contains(f)).unwrap_or(accepted[0])
}

#[cfg(all(test, feature = "afilters"))]
mod tests {
    use super::*;

    #[test]
    fn behind_filters() {
        let reg = crate::registry();
        for (desc, from, is) in [
            ("anull", S16, S16),
            ("afade=d=1,atempo=1.5", S16, S16),
            ("volume=0.5", S16, F32),
            ("volume=0.5:precision=fixed", S16, S16),
            ("volume=0.5:precision=fixed", F32, S32),
            ("loudnorm,volumedetect,anull", S32, S16),
            ("acompressor,volume=2", S16, F32),
            ("aformat=sample_fmts=s32", S16, S32),
            ("aformat=u8|flt", S16, F32),
            ("aresample=44100", S32, S32),
            ("[a][b]amix", S16, F32),
            ("[a]volume=2[c];[c][b]amerge", S16, F32),
            ("[a][b]amerge", S32, S32),
        ] {
            let graph = crate::graph::Graph::parse(desc, reg).unwrap();
            assert_eq!(graph.sample_format_at(0, from), is, "{desc}");
        }
        assert_eq!(closest(F32, &[S16, S32]), S32);
    }
}
