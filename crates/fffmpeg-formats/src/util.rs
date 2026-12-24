//! Small helpers shared by the formats in this crate, plus the remux helper used by the
//! tests and the `fmtool` example.
use fffmpeg_core::{Demuxer, Error, Input, Muxer, Options, Output, ProbeData, Registry, Result};
use std::io::Write;
use std::sync::{Arc, Mutex};

/// A clonable in-memory sink: lets tests look at what a boxed muxer wrote.
#[derive(Clone, Default)]
pub struct SharedBuf(pub Arc<Mutex<Vec<u8>>>);

impl Write for SharedBuf {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().map_err(|_| std::io::Error::other("poisoned"))?.extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl SharedBuf {
    /// A (non-seekable) [`Output`] appending to this buffer.
    pub fn output(&self) -> Output {
        Output::from_writer(Box::new(self.clone()), "memory")
    }
    /// Take everything written so far.
    pub fn take(&self) -> Vec<u8> {
        self.0.lock().map(|mut v| std::mem::take(&mut *v)).unwrap_or_default()
    }
}

/// A registry holding only this crate's formats.
pub fn registry() -> Registry {
    let mut r = Registry::new();
    crate::register(&mut r);
    r
}

/// Open a demuxer for `path`: by `format` name, or by probing content and extension.
pub fn open_demuxer(reg: &Registry, path: &str, format: Option<&str>, opts: &Options) -> Result<Box<dyn Demuxer>> {
    let mut input = Input::open(path)?;
    let desc = match format {
        Some(name) => {
            reg.demuxer_by_name(name).ok_or_else(|| Error::not_found(format!("no demuxer named '{name}'")))?
        }
        None => {
            let buf = input.peek(64 * 1024)?.to_vec();
            reg.probe(&ProbeData { buf: &buf, filename: path })
                .map(|(d, _)| d)
                .ok_or_else(|| Error::not_found(format!("cannot detect the format of '{path}'")))?
        }
    };
    (desc.demuxer.ok_or_else(|| Error::not_found("format has no demuxer"))?)(input, opts)
}

/// Create a muxer for `path`: by `format` name or from the file extension.
pub fn create_muxer(reg: &Registry, path: &str, format: Option<&str>, opts: &Options) -> Result<Box<dyn Muxer>> {
    let desc = match format {
        Some(name) => reg.muxer_by_name(name).ok_or_else(|| Error::not_found(format!("no muxer named '{name}'")))?,
        None => reg
            .muxer_for_filename(path)
            .ok_or_else(|| Error::not_found(format!("cannot guess the output format of '{path}'")))?,
    };
    (desc.muxer.ok_or_else(|| Error::not_found("format has no muxer"))?)(Output::create(path)?, opts)
}

/// Copy every packet of `demuxer` into `muxer` (stream copy). Returns the packet count.
pub fn copy_packets(demuxer: &mut dyn Demuxer, muxer: &mut dyn Muxer) -> Result<u64> {
    let streams = demuxer.streams().to_vec();
    let metadata = demuxer.metadata().clone();
    muxer.write_header(&streams, &metadata)?;
    let mut n = 0;
    loop {
        match demuxer.read_packet() {
            Ok(p) => {
                muxer.write_packet(&p)?;
                n += 1;
            }
            Err(Error::Eof) => break,
            Err(e) => return Err(e),
        }
    }
    muxer.write_trailer()?;
    Ok(n)
}

/// Stream-copy `input` into `output` (`-c copy`). Formats are detected when not named.
pub fn remux(
    reg: &Registry,
    input: &str,
    in_format: Option<&str>,
    output: &str,
    out_format: Option<&str>,
    in_opts: &Options,
    out_opts: &Options,
) -> Result<u64> {
    let mut d = open_demuxer(reg, input, in_format, in_opts)?;
    let mut m = create_muxer(reg, output, out_format, out_opts)?;
    copy_packets(d.as_mut(), m.as_mut())
}

/// Little-endian readers over a byte slice that never panic (missing bytes read as 0).
pub(crate) fn le16(b: &[u8], at: usize) -> u16 {
    match b.get(at..at + 2) {
        Some(s) => u16::from_le_bytes([s[0], s[1]]),
        None => 0,
    }
}
pub(crate) fn le32(b: &[u8], at: usize) -> u32 {
    match b.get(at..at + 4) {
        Some(s) => u32::from_le_bytes([s[0], s[1], s[2], s[3]]),
        None => 0,
    }
}
pub(crate) fn le64(b: &[u8], at: usize) -> u64 {
    match b.get(at..at + 8) {
        Some(s) => u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]),
        None => 0,
    }
}
