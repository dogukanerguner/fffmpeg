//! The frame that MPEG-4 audio has in RTP as MP4A-LATM (RFC 6416): the AudioMuxElement of
//! ISO/IEC 14496-3 (1.7.3), as far as it carries one stream of AAC.
use fffmpeg_core::bits::{BitReader, BitWriter};
use fffmpeg_core::{Error, Result};

/// How the elements are made (StreamMuxConfig).
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// The configuration of the decoder (AudioSpecificConfig).
    pub asc: Vec<u8>,
    /// Units in an element.
    frames: u32,
}

fn unsupported<T>(what: &str) -> Result<T> {
    Err(Error::Unsupported(format!("rtsp: MP4A-LATM with {what}")))
}

/// A number of one to four bytes that says itself how long it is.
fn value(r: &mut BitReader) -> Result<u32> {
    let bytes = r.read(2)? + 1;
    (0..bytes).try_fold(0u32, |v, _| Ok(v << 8 | r.read(8)?))
}

/// Read over an AudioSpecificConfig.
fn over_asc(r: &mut BitReader) -> Result<()> {
    let kind = |r: &mut BitReader| -> Result<u32> {
        Ok(match r.read(5)? {
            31 => 32 + r.read(6)?,
            k => k,
        })
    };
    let rate = |r: &mut BitReader| -> Result<()> {
        if r.read(4)? == 15 {
            r.read(24)?;
        }
        Ok(())
    };
    let mut object = kind(r)?;
    rate(r)?;
    let channels = r.read(4)?;
    if matches!(object, 5 | 29) {
        rate(r)?;
        object = kind(r)?;
    }
    if !(1..=4).contains(&object) {
        return unsupported("something else than AAC");
    }
    r.read(1)?;
    if r.read(1)? == 1 {
        r.read(14)?;
    }
    r.read(1)?;
    if channels == 0 {
        return unsupported("a channel layout of its own");
    }
    Ok(())
}

/// So many bits, from here on; the last byte is filled with zeros.
fn bits(r: &mut BitReader, n: usize) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(n.div_ceil(8));
    for _ in 0..n / 8 {
        out.push(r.read(8)? as u8);
    }
    if !n.is_multiple_of(8) {
        out.push((r.read(n as u32 % 8)? << (8 - n % 8)) as u8);
    }
    Ok(out)
}

impl Config {
    /// From a description. Some end behind the configuration of the decoder; what is not there
    /// is taken for zero. GStreamer's go on with the extension for SBR (0x2b7) that belongs to
    /// files; as the kind of frame that would be 2, which does not exist.
    pub fn parse(b: &[u8]) -> Result<Config> {
        let r = &mut BitReader::new(b);
        let (config, version) = Config::head(r)?;
        let end = r.position();
        if r.read(11).is_ok_and(|v| v == 0x2b7) {
            return Ok(config);
        }
        r.seek_bits(end);
        match Config::rest(r, version) {
            Err(e @ Error::Unsupported(_)) => Err(e),
            _ => Ok(config),
        }
    }

    fn read(r: &mut BitReader) -> Result<Config> {
        let (config, version) = Config::head(r)?;
        Config::rest(r, version)?;
        Ok(config)
    }

    fn head(r: &mut BitReader) -> Result<(Config, u32)> {
        let version = r.read(1)?;
        if version == 1 {
            if r.read(1)? == 1 {
                return unsupported("audioMuxVersionA");
            }
            value(r)?;
        }
        // (whether all streams have the same frames says nothing about one)
        r.read(1)?;
        let frames = r.read(6)? + 1;
        if r.read(4)? != 0 || r.read(3)? != 0 {
            return unsupported("several streams");
        }
        let asc = match version {
            0 => {
                let start = r.position();
                over_asc(r)?;
                let n = r.position() - start;
                r.seek_bits(start);
                bits(r, n)?
            }
            _ => {
                let n = value(r)? as usize;
                if n > r.bits_left() {
                    return Err(Error::invalid("rtsp: the configuration of MP4A-LATM is cut off"));
                }
                bits(r, n)?
            }
        };
        Ok((Config { asc, frames }, version))
    }

    fn rest(r: &mut BitReader, version: u32) -> Result<()> {
        if r.read(3)? != 0 {
            return unsupported("frames of a fixed length");
        }
        r.read(8)?;
        // Other data at the end of an element: how much does not matter here.
        if r.read(1)? == 1 {
            if version == 1 {
                value(r)?;
            } else {
                while r.read(9)? & 0x100 != 0 {}
            }
        }
        if r.read(1)? == 1 {
            r.read(8)?;
        }
        Ok(())
    }

    /// For one unit in every element. `asc` may be longer than what is used of it.
    pub fn write(asc: &[u8]) -> Result<Vec<u8>> {
        let mut r = BitReader::new(asc);
        over_asc(&mut r)?;
        let n = r.position();
        let mut w = BitWriter::new();
        w.put(1, 0);
        w.put(1, 1);
        w.put(6 + 4 + 3, 0);
        r.seek_bits(0);
        for _ in 0..n {
            w.put(1, r.read(1)?);
        }
        w.put(3, 0);
        // (the fullness of the decoder's buffer is not said)
        w.put(8, 0xff);
        w.put(2, 0);
        Ok(w.finish())
    }
}

/// The units in an element. `inside`: the element says how it is made, or that it is made
/// like the one before. `whole`: nothing may be left over (it may be the end of an element
/// whose beginning is lost).
pub fn units(b: &[u8], inside: bool, whole: bool, config: &mut Option<Config>) -> Result<Vec<Vec<u8>>> {
    let r = &mut BitReader::new(b);
    if inside && r.read(1)? == 0 {
        *config = Some(Config::read(r)?);
    }
    // (joined in the middle)
    let Some(c) = config else { return Ok(Vec::new()) };
    let mut out = Vec::new();
    for _ in 0..c.frames {
        let mut n = 0;
        loop {
            let v = r.read(8)? as usize;
            n += v;
            if v != 255 {
                break;
            }
        }
        if n * 8 > r.bits_left() {
            return Err(Error::invalid("rtsp: a frame of MP4A-LATM is cut off"));
        }
        out.push(bits(r, n * 8)?);
    }
    if whole && r.bits_left() >= 8 {
        return Err(Error::invalid("rtsp: not a frame of MP4A-LATM"));
    }
    Ok(out)
}

/// What stands before a unit of this length.
pub fn length(n: usize) -> Vec<u8> {
    let mut out = vec![255; n / 255];
    out.push((n % 255) as u8);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The example of RFC 6416, 7.4.1 (`config=400026103FC0`): AAC LC, 48 kHz... and what we write.
    #[test]
    fn configurations() {
        let c = Config::parse(&[0x40, 0, 0x26, 0x10, 0x3f, 0xc0]).unwrap();
        assert_eq!(c, Config { asc: vec![0x13, 0x08], frames: 1 });
        for asc in [&[0x11, 0x90][..], &[0x12, 0x10], &[0x13, 0x08], &[0x2b, 0x92, 0x08, 0x00]] {
            let c = Config::parse(&Config::write(asc).unwrap()).unwrap();
            assert_eq!((&c.asc[..], c.frames), (asc, 1));
        }
        // more than what is needed: left away
        let c = Config::parse(&Config::write(&[0x12, 0x10, 0x56, 0xe5, 0]).unwrap()).unwrap();
        assert_eq!(c.asc, [0x12, 0x10]);
        // without its end; as GStreamer 1.28 writes it
        for b in [&[0x40, 0, 0x23, 0x10][..], &[0x40, 0, 0x23, 0x10, 0xad, 0xca, 0]] {
            assert_eq!(Config::parse(b).unwrap(), Config { asc: vec![0x11, 0x88], frames: 1 });
        }
        // two streams, ALS, no channels
        for bad in [&[0x40, 0x10, 0x26, 0x10][..], &[0x40, 0, 0xf8, 0x90, 0, 0], &[0x40, 0, 0x26, 0, 0, 0], &[0x40]] {
            assert!(Config::parse(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn elements() {
        let data: Vec<u8> = (0..600).map(|i| i as u8).collect();
        let mut config = Some(Config { asc: vec![0x12, 0x10], frames: 2 });
        let whole = [&length(600)[..], &data, &length(255), &data[..255]].concat();
        assert_eq!(units(&whole, false, true, &mut config).unwrap(), [&data[..], &data[..255]]);
        assert!(units(&whole[..700], false, false, &mut config).is_err());

        assert!(units(&[1, 5, 6], false, true, &mut Some(Config { asc: vec![], frames: 1 })).is_err());

        // with the configuration inside, and not aligned any more
        let mut w = BitWriter::new();
        w.put(1, 0);
        let c = Config::write(&[0x12, 0x10]).unwrap();
        // (1 + 14 + 16 + 13 bits of it)
        let mut r = BitReader::new(&c);
        for _ in 0..44 {
            w.put(1, r.read(1).unwrap());
        }
        w.put(8, 3);
        [7, 8, 9].iter().for_each(|b| w.put(8, *b));
        let first = w.finish();
        let mut config = None;
        let later = [0x81, 0x80 | 5 >> 1, 0x80];
        assert_eq!(units(&later, true, false, &mut config).unwrap(), [[0u8; 0]; 0]);
        assert_eq!(units(&first, true, false, &mut config).unwrap(), [[7, 8, 9]]);
        assert_eq!(config.as_ref().unwrap().asc, [0x12, 0x10]);
        // the same again: 1, then a byte of length (2) and two bytes, shifted by one bit
        assert_eq!(units(&[0x81, 0x02, 0x83, 0x00], true, false, &mut config).unwrap(), [[5, 6]]);
    }
}
