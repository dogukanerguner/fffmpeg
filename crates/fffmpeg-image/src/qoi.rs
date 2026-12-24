//! QOI ("Quite OK Image") decoder and encoder.
use crate::util::{check_dims, ImageDecoder, ImageEncoder};
use fffmpeg_core::{
    CodecId, CodecParameters, Decoder, Encoder, EncoderConfig, Error, Options, PixelFormat, Result, VideoFrame,
};

pub(crate) const END: [u8; 8] = [0, 0, 0, 0, 0, 0, 0, 1];

pub(crate) fn probe_info(d: &[u8]) -> Option<(usize, usize, PixelFormat)> {
    if d.len() < 14 || &d[..4] != b"qoif" {
        return None;
    }
    let w = u32::from_be_bytes([d[4], d[5], d[6], d[7]]) as usize;
    let h = u32::from_be_bytes([d[8], d[9], d[10], d[11]]) as usize;
    let fmt = match d[12] {
        3 => PixelFormat::Rgb24,
        4 => PixelFormat::Rgba,
        _ => return None,
    };
    check_dims(w, h).ok()?;
    Some((w, h, fmt))
}

#[inline(always)]
fn hash(p: [u8; 4]) -> usize {
    (p[0] as usize * 3 + p[1] as usize * 5 + p[2] as usize * 7 + p[3] as usize * 11) & 63
}

pub(crate) fn decode(d: &[u8]) -> Result<VideoFrame> {
    let (w, h, fmt) = probe_info(d).ok_or_else(|| Error::invalid("qoi: bad header"))?;
    let ch = if fmt == PixelFormat::Rgba { 4 } else { 3 };
    let mut f = VideoFrame::new(fmt, w, h);
    let out = &mut f.planes[0].data;
    let mut index = [[0u8; 4]; 64];
    let mut px = [0u8, 0, 0, 255];
    let mut p = 14;
    let mut run = 0u32;
    if d.len() <= 14 {
        return Err(Error::invalid("qoi: no pixel data"));
    }
    for o in out.chunks_exact_mut(ch) {
        if run > 0 {
            run -= 1;
        } else if p < d.len() {
            let b = d[p];
            p += 1;
            if b == 0xFE {
                if p + 3 > d.len() {
                    break;
                }
                px[..3].copy_from_slice(&d[p..p + 3]);
                p += 3;
            } else if b == 0xFF {
                if p + 4 > d.len() {
                    break;
                }
                px.copy_from_slice(&d[p..p + 4]);
                p += 4;
            } else {
                match b >> 6 {
                    0 => px = index[b as usize],
                    1 => {
                        px[0] = px[0].wrapping_add((b >> 4 & 3).wrapping_sub(2));
                        px[1] = px[1].wrapping_add((b >> 2 & 3).wrapping_sub(2));
                        px[2] = px[2].wrapping_add((b & 3).wrapping_sub(2));
                    }
                    2 => {
                        if p >= d.len() {
                            break;
                        }
                        let b2 = d[p];
                        p += 1;
                        let dg = (b & 63).wrapping_sub(32);
                        px[0] = px[0].wrapping_add(dg.wrapping_sub(8).wrapping_add(b2 >> 4));
                        px[1] = px[1].wrapping_add(dg);
                        px[2] = px[2].wrapping_add(dg.wrapping_sub(8).wrapping_add(b2 & 15));
                    }
                    _ => run = (b & 63) as u32,
                }
            }
            index[hash(px)] = px;
        } else {
            break;
        }
        o.copy_from_slice(&px[..ch]);
    }
    Ok(f)
}

pub(crate) fn make_decoder(_p: &CodecParameters, _o: &Options) -> Result<Box<dyn Decoder>> {
    ImageDecoder::boxed(decode)
}

pub(crate) const ENC_FORMATS: &[PixelFormat] = &[PixelFormat::Rgba, PixelFormat::Rgb24];

pub(crate) fn encode(f: &VideoFrame) -> Result<Vec<u8>> {
    let (w, h) = (f.width, f.height);
    check_dims(w, h)?;
    let ch = match f.format {
        PixelFormat::Rgb24 => 3,
        PixelFormat::Rgba => 4,
        other => return Err(Error::unsupported(format!("qoi: cannot encode pixel format {other}"))),
    };
    let pl = &f.planes[0];
    if pl.stride < w * ch || pl.data.len() < pl.stride * (h - 1) + w * ch {
        return Err(Error::invalid("qoi: frame buffer too small"));
    }
    let mut out = Vec::with_capacity(w * h * ch / 2 + 64);
    out.extend_from_slice(b"qoif");
    out.extend_from_slice(&(w as u32).to_be_bytes());
    out.extend_from_slice(&(h as u32).to_be_bytes());
    out.extend_from_slice(&[ch as u8, 0]);
    let mut index = [[0u8; 4]; 64];
    let mut prev = [0u8, 0, 0, 255];
    let mut run = 0u8;
    for y in 0..h {
        for s in pl.data[y * pl.stride..][..w * ch].chunks_exact(ch) {
            let px = if ch == 4 { [s[0], s[1], s[2], s[3]] } else { [s[0], s[1], s[2], 255] };
            if px == prev {
                run += 1;
                if run == 62 {
                    out.push(0xC0 | (run - 1));
                    run = 0;
                }
                continue;
            }
            if run > 0 {
                out.push(0xC0 | (run - 1));
                run = 0;
            }
            let hi = hash(px);
            if index[hi] == px {
                out.push(hi as u8);
            } else {
                index[hi] = px;
                if px[3] == prev[3] {
                    let dr = px[0].wrapping_sub(prev[0]) as i8;
                    let dg = px[1].wrapping_sub(prev[1]) as i8;
                    let db = px[2].wrapping_sub(prev[2]) as i8;
                    let dr_dg = dr.wrapping_sub(dg);
                    let db_dg = db.wrapping_sub(dg);
                    if (-2..=1).contains(&dr) && (-2..=1).contains(&dg) && (-2..=1).contains(&db) {
                        out.push(0x40 | ((dr + 2) as u8) << 4 | ((dg + 2) as u8) << 2 | (db + 2) as u8);
                    } else if (-32..=31).contains(&dg) && (-8..=7).contains(&dr_dg) && (-8..=7).contains(&db_dg) {
                        out.push(0x80 | (dg + 32) as u8);
                        out.push(((dr_dg + 8) as u8) << 4 | (db_dg + 8) as u8);
                    } else {
                        out.extend_from_slice(&[0xFE, px[0], px[1], px[2]]);
                    }
                } else {
                    out.extend_from_slice(&[0xFF, px[0], px[1], px[2], px[3]]);
                }
            }
            prev = px;
        }
    }
    if run > 0 {
        out.push(0xC0 | (run - 1));
    }
    out.extend_from_slice(&END);
    Ok(out)
}

pub(crate) fn make_encoder(cfg: &EncoderConfig) -> Result<Box<dyn Encoder>> {
    ImageEncoder::boxed(CodecId::Qoi, cfg, ENC_FORMATS, Box::new(encode))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    #[test]
    fn roundtrip() {
        for &fmt in ENC_FORMATS {
            for (w, h) in [(1, 1), (17, 9), (200, 150)] {
                let f = test_frame(fmt, w, h);
                let b = encode(&f).unwrap();
                let d = decode(&b).unwrap();
                assert_eq!(d.format, fmt);
                assert_bytes!(d.to_packed_bytes(), f.to_packed_bytes());
                assert_eq!(probe_info(&b), Some((w, h, fmt)));
            }
            // long runs
            let f = VideoFrame::new(fmt, 300, 20);
            let b = encode(&f).unwrap();
            assert!(b.len() < 200);
            assert_bytes!(decode(&b).unwrap().to_packed_bytes(), f.to_packed_bytes());
        }
    }

    #[test]
    fn garbage_is_safe() {
        let b = encode(&test_frame(PixelFormat::Rgba, 20, 10)).unwrap();
        for n in 0..b.len() {
            let _ = decode(&b[..n]);
        }
        assert!(decode(b"qoif\xff\xff\xff\xff\xff\xff\xff\xff\x04\x00aaaa").is_err());
    }

    #[test]
    fn interop() {
        let Some(dir) = TempDir::new("qoi") else { return };
        for &fmt in ENC_FORMATS {
            let f = test_frame(fmt, 91, 47);
            let path = dir.file(&format!("o_{}.qoi", fmt.name()));
            std::fs::write(&path, encode(&f).unwrap()).unwrap();
            assert_bytes!(
                ffmpeg_decode(&path, fmt.name()).expect("ffmpeg failed on our qoi"),
                f.to_packed_bytes(),
                "{fmt}"
            );
            let path = dir.file(&format!("i_{}.qoi", fmt.name()));
            assert!(ffmpeg_make(&["-pix_fmt", fmt.name()], &path, 83, 59));
            let d = decode(&std::fs::read(&path).unwrap()).unwrap();
            assert_eq!(d.format, fmt);
            assert_bytes!(d.to_packed_bytes(), ffmpeg_decode(&path, fmt.name()).unwrap(), "{fmt}");
        }
    }
}
