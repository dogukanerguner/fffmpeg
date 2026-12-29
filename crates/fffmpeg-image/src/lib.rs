//! # fffmpeg-image
//!
//! Still-image codecs and image file formats for FFFmpeg.
//!
//! | codec (`-c:v`) | decode | encode |
//! |---|---|---|
//! | `png` | all colour types / depths, Adam7, tRNS, CRC checked | adaptive filters, multi-threaded deflate |
//! | `apng` | frame compositing (blend / dispose) | full frames |
//! | `gif` | LZW, interlace, disposal, transparency | median-cut palettes, dithering, frame differencing |
//! | `bmp` | 1–32 bit, RLE4 / RLE8, bitfields | 1 / 8 / 24 / 32 bit |
//! | `ppm` `pgm` `pbm` `pam` | P1–P7, 8 / 16 bit | binary variants |
//! | `qoi` | yes | yes |
//! | `targa` | types 1/2/3/9/10/11 | 8 / 24 / 32 bit, RLE |
//! | `tiff` | strips: raw / PackBits / LZW / Deflate | raw / PackBits / Deflate |
//!
//! Formats: `image2` (single files, `%03d` sequences, globs), `image2pipe` and the
//! `*_pipe` family, `gif`, `apng`.
//!
//! Every packet of these codecs is one complete image file.
// `unsafe` is confined to the `simd` module (CPU specific kernels with portable twins).
#![deny(unsafe_code)]

mod apng;
mod bmp;
mod deflate;
mod gif;
mod image2;
mod pipe;
mod png;
mod pnm;
mod qoi;
mod quant;
mod simd;
#[cfg(test)]
mod testutil;
mod tga;
mod tiff;
mod util;
mod zlib;

use fffmpeg_core::{CodecDesc, CodecId, FormatDesc, Registry, Result, VideoFrame};

/// The stateless decode function for an image codec implemented here.
pub(crate) fn decode_fn(id: CodecId) -> Option<fn(&[u8]) -> Result<VideoFrame>> {
    Some(match id {
        CodecId::Png => png::decode,
        CodecId::Bmp => bmp::decode,
        CodecId::Ppm | CodecId::Pgm | CodecId::Pbm | CodecId::Pam => pnm::decode,
        CodecId::Qoi => qoi::decode,
        CodecId::Tga => tga::decode,
        CodecId::Tiff => tiff::decode,
        _ => return None,
    })
}

/// Decode a single still image (PNG, BMP, PNM, QOI, TGA, TIFF) held in memory.
/// The type is detected from the content; pass `hint` for formats without a magic
/// number (TGA).
pub fn decode_image(data: &[u8], hint: Option<CodecId>) -> Result<VideoFrame> {
    let id = image2::sniff(data).or(hint).ok_or_else(|| fffmpeg_core::Error::invalid("unrecognised image data"))?;
    match decode_fn(id) {
        Some(f) => f(data),
        None => Err(fffmpeg_core::Error::unsupported(format!("no still-image decoder for '{id}' in fffmpeg-image"))),
    }
}

/// Encode a frame as PNG with default settings (handy for thumbnails and tests).
pub fn encode_png(frame: &VideoFrame) -> Result<Vec<u8>> {
    let mut tmp = None;
    let f = util::conform(frame, png::ENC_FORMATS, &mut tmp)?;
    png::encode(f, &png::EncOptions::default())
}

/// The aspect ratio of the pixels of a TIFF file, when it has one.
pub fn tiff_sar(file: &[u8]) -> Option<fffmpeg_core::Rational> {
    tiff::probe_sar(file)
}

/// Register everything this crate provides.
pub fn register(reg: &mut Registry) {
    // ---- codecs ----
    reg.add_codec(CodecDesc {
        decoder: Some(png::make_decoder),
        encoder: Some(png::make_encoder),
        pix_fmts: png::ENC_FORMATS,
        ..CodecDesc::new(CodecId::Png, "png", "PNG (Portable Network Graphics) image")
    });
    reg.add_codec(CodecDesc {
        decoder: Some(png::make_apng_decoder),
        encoder: Some(apng_encoder),
        pix_fmts: png::ENC_FORMATS,
        ..CodecDesc::new(CodecId::Apng, "apng", "APNG (Animated Portable Network Graphics) image")
    });
    reg.add_codec(CodecDesc {
        decoder: Some(gif::make_decoder),
        encoder: Some(gif::make_encoder),
        pix_fmts: gif::PIX_FMTS,
        ..CodecDesc::new(CodecId::Gif, "gif", "CompuServe GIF (Graphics Interchange Format)")
    });
    reg.add_codec(CodecDesc {
        decoder: Some(bmp::make_decoder),
        encoder: Some(bmp::make_encoder),
        pix_fmts: bmp::ENC_FORMATS,
        ..CodecDesc::new(CodecId::Bmp, "bmp", "BMP (Windows and OS/2 bitmap)")
    });
    reg.add_codec(CodecDesc {
        decoder: Some(pnm::make_decoder),
        encoder: Some(pnm::make_ppm_encoder),
        pix_fmts: pnm::PPM_FORMATS,
        ..CodecDesc::new(CodecId::Ppm, "ppm", "PPM (Portable PixelMap) image")
    });
    reg.add_codec(CodecDesc {
        decoder: Some(pnm::make_decoder),
        encoder: Some(pnm::make_pgm_encoder),
        pix_fmts: pnm::PGM_FORMATS,
        ..CodecDesc::new(CodecId::Pgm, "pgm", "PGM (Portable GrayMap) image")
    });
    reg.add_codec(CodecDesc {
        decoder: Some(pnm::make_decoder),
        encoder: Some(pnm::make_pbm_encoder),
        pix_fmts: pnm::PBM_FORMATS,
        ..CodecDesc::new(CodecId::Pbm, "pbm", "PBM (Portable BitMap) image")
    });
    reg.add_codec(CodecDesc {
        decoder: Some(pnm::make_decoder),
        encoder: Some(pnm::make_pam_encoder),
        pix_fmts: pnm::PAM_FORMATS,
        ..CodecDesc::new(CodecId::Pam, "pam", "PAM (Portable AnyMap) image")
    });
    reg.add_codec(CodecDesc {
        decoder: Some(qoi::make_decoder),
        encoder: Some(qoi::make_encoder),
        pix_fmts: qoi::ENC_FORMATS,
        ..CodecDesc::new(CodecId::Qoi, "qoi", "QOI (Quite OK Image)")
    });
    reg.add_codec(CodecDesc {
        decoder: Some(tga::make_decoder),
        encoder: Some(tga::make_encoder),
        pix_fmts: tga::ENC_FORMATS,
        ..CodecDesc::new(CodecId::Tga, "targa", "Truevision Targa image")
    });
    reg.add_codec(CodecDesc {
        decoder: Some(tiff::make_decoder),
        encoder: Some(tiff::make_encoder),
        pix_fmts: tiff::ENC_FORMATS,
        ..CodecDesc::new(CodecId::Tiff, "tiff", "TIFF image")
    });

    // ---- formats ----
    reg.add_format(FormatDesc {
        extensions: image2::EXTENSIONS,
        probe: Some(image2::probe),
        demuxer: Some(image2::open),
        muxer: Some(image2::create),
        default_video: CodecId::Mjpeg,
        no_file: true,
        guess_codec: Some(image2::guess_codec),
        ..FormatDesc::new("image2", "image2 sequence")
    });
    reg.add_format(FormatDesc {
        probe: Some(pipe::probe_any),
        demuxer: Some(pipe::open_any),
        muxer: Some(pipe::create),
        default_video: CodecId::Mjpeg,
        ..FormatDesc::new("image2pipe", "piped image2 sequence")
    });
    let pipes: [(&'static str, &'static str, fffmpeg_core::registry::OpenDemuxerFn, CodecId); 8] = [
        ("png_pipe", "piped png sequence", pipe::open_png, CodecId::Png),
        ("bmp_pipe", "piped bmp sequence", pipe::open_bmp, CodecId::Bmp),
        ("ppm_pipe", "piped ppm sequence", pipe::open_ppm, CodecId::Ppm),
        ("pgm_pipe", "piped pgm sequence", pipe::open_pgm, CodecId::Pgm),
        ("pbm_pipe", "piped pbm sequence", pipe::open_pbm, CodecId::Pbm),
        ("pam_pipe", "piped pam sequence", pipe::open_pam, CodecId::Pam),
        ("qoi_pipe", "piped qoi sequence", pipe::open_qoi, CodecId::Qoi),
        ("jpeg_pipe", "piped jpeg sequence", pipe::open_jpeg, CodecId::Mjpeg),
    ];
    for (name, long_name, open, id) in pipes {
        reg.add_format(FormatDesc {
            demuxer: Some(open),
            muxer: Some(pipe::create),
            default_video: id,
            ..FormatDesc::new(name, long_name)
        });
    }
    reg.add_format(FormatDesc {
        extensions: &["gif"],
        probe: Some(gif::probe),
        demuxer: Some(gif::open),
        muxer: Some(gif::create),
        default_video: CodecId::Gif,
        codecs: &[CodecId::Gif],
        ..FormatDesc::new("gif", "CompuServe Graphics Interchange Format (GIF)")
    });
    reg.add_format(FormatDesc {
        extensions: &["apng"],
        probe: Some(apng::probe),
        demuxer: Some(apng::open),
        muxer: Some(apng::create),
        default_video: CodecId::Apng,
        codecs: &[CodecId::Apng, CodecId::Png],
        ..FormatDesc::new("apng", "Animated Portable Network Graphics")
    });
}

fn apng_encoder(cfg: &fffmpeg_core::EncoderConfig) -> Result<Box<dyn fffmpeg_core::Encoder>> {
    let mut e = png::ApngEncoder::new(png::EncOptions::from_config(cfg)?);
    util::ImageEncoder::boxed(CodecId::Apng, cfg, png::ENC_FORMATS, Box::new(move |f| e.encode(f)))
}
