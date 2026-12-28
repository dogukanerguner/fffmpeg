//! Audio filters and sources for FFFmpeg.
//!
//! Every filter uses the ffmpeg name, option names, positional order and defaults.
//! Audio on links is planar `f32`; frames may have any length; results never depend on
//! how the stream is cut into frames.
//!
//! | module | filters |
//! |---|---|
//! | [`resample`] | `aresample`, `aformat` |
//! | [`channels`] | `pan`, `channelmap`, `channelsplit`, `join`, `amerge`, `achannels` |
//! | [`basic`] | `anull`, `acopy`, `asplit`, `volume`, `atrim`, `asetpts`, `asetrate`, `asettb`, `apad`, `adelay`, `aloop`, `areverse`, `asetnsamples` |
//! | [`mix`] | `amix`, `afade`, `acrossfade` |
//! | [`pair`] | `sidechaincompress`, `sidechaingate`, `amultiply`, `aeval` |
//! | [`tempo`] | `atempo` |
//! | [`biquad`] | `lowpass`, `highpass`, `bandpass`, `bandreject`, `allpass`, `equalizer`, `bass`, `lowshelf`, `treble`, `highshelf`, `biquad` |
//! | [`fireq`] | `firequalizer`, `superequalizer` |
//! | [`dynamics`] | `acompressor`, `agate`, `alimiter`, `compand`, `dynaudnorm` |
//! | [`loudness`] | `ebur128` |
//! | [`loudnorm`] | `loudnorm` |
//! | [`analysis`] | `volumedetect`, `astats`, `silencedetect`, `silenceremove` |
//! | [`effects`] | `aecho`, `chorus`, `flanger`, `aphaser`, `tremolo`, `vibrato`, `stereowiden`, `extrastereo`, `stereotools`, `crystalizer`, `dcshift`, `asoftclip`, `haas` |
//! | [`denoise`] | `afftdn` |
//! | [`vis`] | `showwaves`, `showwavespic`, `showspectrum`, `showspectrumpic`, `showvolume`, `showfreqs`, `avectorscope` |
//! | [`sources`] | `sine`, `anullsrc`, `anoisesrc`, `aevalsrc` |
//!
//! Reusable building blocks:
//! * [`fft`] – a dependency-free FFT (radix-2 + Bluestein) with window functions,
//! * [`resample::Resampler`] – a streaming band-limited polyphase resampler,
//! * [`channels::Remix`] – channel mixing matrices (ITU down/up-mix),
//! * [`fireq::FirConvolver`] – streaming FFT convolution,
//! * [`loudness::R128Meter`] – EBU R128 loudness measurement,
//! * [`biquad::Biquad`] – cookbook biquad sections.
use fffmpeg_core::Registry;

pub mod fft;
pub mod util;

pub mod basic;
pub mod biquad;
pub mod channels;
pub mod fireq;
pub mod mix;
pub mod pair;
pub mod resample;
mod sine_table;
pub mod sources;
pub mod swr;
pub mod swrmix;
pub mod tempo;
pub mod toys;

pub mod analysis;
pub mod dynamics;
pub mod loudness;
pub mod loudnorm;
pub mod meters;

pub mod denoise;
pub mod effects;
pub mod vis;
pub mod voice;

#[cfg(test)]
pub mod testutil;

/// Register everything this crate provides.
pub fn register(reg: &mut Registry) {
    basic::register(reg);
    biquad::register(reg);
    channels::register(reg);
    fireq::register(reg);
    mix::register(reg);
    pair::register(reg);
    toys::register(reg);
    resample::register(reg);
    sources::register(reg);
    tempo::register(reg);
    analysis::register(reg);
    dynamics::register(reg);
    loudness::register(reg);
    loudnorm::register(reg);
    denoise::register(reg);
    effects::register(reg);
    vis::register(reg);
    voice::register(reg);
    meters::register(reg);
}

#[cfg(test)]
mod tests {
    use crate::testutil::*;
    use crate::util::audio_frame;
    use fffmpeg_core::{Error, LinkInfo, MediaType};

    /// Every registered filter can be built with default arguments, configured and
    /// driven with ordinary, empty and tiny frames for 1, 2 and 6 channels without
    /// panicking; errors are fine (e.g. stereo-only filters), panics are not.
    #[test]
    fn every_filter_survives_a_smoke_run() {
        let reg = registry();
        let mut names: Vec<&str> = reg.filters.iter().map(|f| f.name).collect();
        let total = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), total, "duplicate filter names");
        assert_eq!(total, 89, "unexpected number of registered filters");
        for d in &reg.filters {
            let args = match d.name {
                "pan" => "stereo|c0=c0|c1=c0",
                "aeval" => "val(0)",
                "aevalsrc" => "sin(t):d=0.1",
                "sine" | "anullsrc" | "anoisesrc" => "d=0.1",
                "chorus" => "0.5:0.9:50|60:0.4|0.32:0.25|0.4:2|1.3",
                _ => "",
            };
            for channels in [1u16, 2, 6] {
                let mut f = match reg.make_filter(d.name, args) {
                    Ok(f) => f,
                    Err(e) => panic!("{}: cannot be built with default arguments: {e}", d.name),
                };
                let n_in = f.inputs().len();
                assert!(f.inputs().iter().all(|m| *m == MediaType::Audio), "{}: non-audio input", d.name);
                let links = vec![LinkInfo::audio(48000, channels); n_in];
                let outs = match f.configure(&links) {
                    Ok(o) => o,
                    Err(_) => continue,
                };
                assert_eq!(outs.len(), f.outputs().len(), "{}", d.name);
                let mut out = Vec::new();
                if n_in == 0 {
                    for _ in 0..1000 {
                        match f.pull(&mut out) {
                            Ok(()) => {}
                            Err(Error::Eof) => break,
                            Err(e) => panic!("{}: {e}", d.name),
                        }
                    }
                    assert!(!out.is_empty(), "{}: source produced nothing", d.name);
                    continue;
                }
                let mut pts = 0i64;
                for len in [0usize, 1, 1000, 0, 7, 4096, 3, 20000] {
                    for pad in 0..n_in {
                        let ch = vec![noise(len as u64 + pad as u64, len, 0.3); channels as usize];
                        f.push(pad, audio_frame(ch, 48000, Some(pts)), &mut out)
                            .unwrap_or_else(|e| panic!("{}: push failed: {e}", d.name));
                    }
                    pts += len as i64;
                }
                for pad in 0..n_in {
                    f.input_eof(pad, &mut out).unwrap_or_else(|e| panic!("{}: input_eof failed: {e}", d.name));
                }
                f.flush(&mut out).unwrap_or_else(|e| panic!("{}: flush failed: {e}", d.name));
                f.flush(&mut out).unwrap_or_else(|e| panic!("{}: second flush failed: {e}", d.name));
                for (pad, fr) in &out {
                    assert!(*pad < outs.len(), "{}: bad output pad", d.name);
                    if let fffmpeg_core::Frame::Audio(a) = fr {
                        // planar f32, or f64 from the filters that work in double precision
                        // (a filter may answer in another sample format: `volumedetect`
                        // works on 16-bit integers, the generators in double precision)
                        let a = &match a.data.format() {
                            fffmpeg_core::SampleFormat::F32 => a.clone(),
                            _ => {
                                let mut c = a.clone();
                                c.data = fffmpeg_core::AudioData::F32(c.data.to_f32());
                                c
                            }
                        };
                        let p = crate::util::planes(a);
                        assert_eq!(
                            p.len(),
                            outs[*pad].channels as usize,
                            "{}: channel count differs from configure()",
                            d.name
                        );
                        assert_eq!(
                            a.sample_rate, outs[*pad].sample_rate,
                            "{}: sample rate differs from configure()",
                            d.name
                        );
                        assert!(p.iter().all(|c| c.len() == p[0].len()), "{}: ragged channels", d.name);
                        assert!(p.iter().all(|c| c.iter().all(|v| v.is_finite())), "{}: non-finite samples", d.name);
                    }
                }
            }
        }
    }
}
