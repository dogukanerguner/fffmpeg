//! The `tee` muxer: the same packets to several outputs
//! (`-f tee "[f=mp4]a.mp4|[f=hls:hls_time=4]b.m3u8"`), with `select`, `onfail` and
//! per-output muxer options.
use super::{create_inner, dict, fifo, inner_format, strip_file_url};
use fffmpeg_core::force_key::REQUESTS;
use fffmpeg_core::traits::Chapter;
use fffmpeg_core::{rescale, Error, MediaType, Metadata, Muxer, Options, Output, Packet, Rational, Result, Stream};

struct Slave {
    spec: String,
    filename: String,
    format: Option<String>,
    options: Options,
    select: Option<Vec<String>>,
    ignore_failure: bool,
    /// `use_fifo`, `fifo_options`: the output on a thread of its own.
    use_fifo: Option<bool>,
    fifo_options: Option<String>,
    muxer: Option<Box<dyn Muxer>>,
    /// Outer stream index → index in this output.
    map: Vec<Option<usize>>,
    /// The output cannot store timestamps below zero: everything is moved up by this.
    shift_us: Option<i64>,
    shifts: bool,
    pts_only: bool,
    failed: bool,
}

pub struct TeeMuxer {
    slaves: Vec<Slave>,
    chapters: Vec<Chapter>,
}

/// Split at `sep` outside quotes and escapes and remove that level of escaping: a
/// backslash protects the next character, single quotes a run. With `stop`, splitting
/// ends at that character and the rest comes back untouched.
fn split_tokens(s: &str, sep: char, stop: Option<char>) -> (Vec<String>, Option<&str>) {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut it = s.char_indices();
    let mut quoted = false;
    while let Some((i, c)) = it.next() {
        match c {
            '\\' if !quoted => {
                if let Some((_, n)) = it.next() {
                    cur.push(n);
                }
            }
            '\'' => quoted = !quoted,
            c if Some(c) == stop && !quoted => {
                out.push(cur);
                return (out, Some(&s[i + c.len_utf8()..]));
            }
            c if c == sep && !quoted => out.push(std::mem::take(&mut cur)),
            c => cur.push(c),
        }
    }
    out.push(cur);
    (out, None)
}

fn truth(v: &str) -> Result<bool> {
    match v.trim() {
        "1" | "true" | "yes" | "on" | "y" => Ok(true),
        "0" | "false" | "no" | "off" | "n" => Ok(false),
        v => Err(Error::arg(format!("tee: invalid value '{v}' for option 'use_fifo'"))),
    }
}

/// One output, already without the escaping that protected `|`.
fn parse_slave(spec: &str) -> Result<Slave> {
    let spec_trim = spec.trim_start();
    let (items, name) = match spec_trim.strip_prefix('[') {
        Some(rest) => match split_tokens(rest, ':', Some(']')) {
            (items, Some(name)) => (items, name),
            (_, None) => return Err(Error::arg(format!("tee: Missing ']' in the output specification '{spec}'"))),
        },
        None => (Vec::new(), spec_trim),
    };
    let mut slave = Slave {
        spec: spec.to_string(),
        filename: strip_file_url(name).to_string(),
        format: None,
        options: Options::new(),
        select: None,
        ignore_failure: false,
        use_fifo: None,
        fifo_options: None,
        muxer: None,
        map: Vec::new(),
        shift_us: None,
        shifts: true,
        pts_only: false,
        failed: false,
    };
    if slave.filename.is_empty() {
        return Err(Error::arg(format!("tee: no file name in the output specification '{spec}'")));
    }
    for item in items.into_iter().filter(|s| !s.is_empty()) {
        let (k, v) = item.split_once('=').ok_or_else(|| {
            Error::arg(format!("tee: Missing key or no key/value separator found after key '{item}'"))
        })?;
        let v = v.to_string();
        match k {
            "f" => slave.format = Some(v),
            "select" => {
                slave.select = Some(v.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect())
            }
            "onfail" => {
                slave.ignore_failure = match v.as_str() {
                    "ignore" => true,
                    "abort" => false,
                    o => {
                        return Err(Error::arg(format!(
                            "tee: Invalid onfail option value '{o}', valid options are 'abort' and 'ignore'"
                        )))
                    }
                }
            }
            "use_fifo" => slave.use_fifo = Some(truth(&v)?),
            "fifo_options" => slave.fifo_options = Some(v),
            k if k == "bsfs" || k.starts_with("bsfs/") => {
                // the muxers here convert between the MP4 and the Annex B / ADTS forms themselves
                for b in v.split(',').map(str::trim).filter(|b| !b.is_empty()) {
                    let name = b.split('=').next().unwrap_or(b);
                    if !matches!(name, "h264_mp4toannexb" | "hevc_mp4toannexb" | "aac_adtstoasc" | "null") {
                        return Err(Error::unsupported(format!(
                            "tee: the bitstream filter '{name}' is not supported in an output specification"
                        )));
                    }
                }
            }
            _ => slave.options.set(k, v),
        }
    }
    Ok(slave)
}

/// Does `st` (the `type_index`-th of its type) match one stream specifier of `select`?
fn spec_matches(spec: &str, st: &Stream, type_index: usize) -> Result<bool> {
    let bad = || Error::arg(format!("tee: Invalid stream specifier '{spec}'"));
    let (kind, rest) = match spec.split_once(':') {
        Some((k, r)) => (k, Some(r)),
        None => (spec, None),
    };
    let media = match kind {
        "v" | "V" => MediaType::Video,
        "a" => MediaType::Audio,
        "s" => MediaType::Subtitle,
        "d" => MediaType::Data,
        "t" => MediaType::Attachment,
        n => {
            let i: usize = n.parse().map_err(|_| bad())?;
            return if rest.is_some() { Err(bad()) } else { Ok(i == st.index) };
        }
    };
    if st.media_type() != media || (kind == "V" && st.disposition.attached_pic) {
        return Ok(false);
    }
    match rest {
        None => Ok(true),
        Some(n) => Ok(n.parse::<usize>().map_err(|_| bad())? == type_index),
    }
}

pub fn create(out: Output, opts: &Options) -> Result<Box<dyn Muxer>> {
    let use_fifo = opts.get("use_fifo").map(truth).transpose()?.unwrap_or(false);
    let mut slaves = Vec::new();
    for spec in split_tokens(out.name(), '|', None).0 {
        if spec.trim().is_empty() {
            continue;
        }
        let mut slave = parse_slave(&spec)?;
        slave.use_fifo.get_or_insert(use_fifo);
        if slave.fifo_options.is_none() {
            slave.fifo_options = opts.get("fifo_options").map(str::to_string);
        }
        if let Some(name) = opts.get(REQUESTS) {
            slave.options.set(REQUESTS, name);
        }
        slaves.push(slave);
    }
    if slaves.is_empty() {
        return Err(Error::arg("tee: no outputs given"));
    }
    Ok(Box::new(TeeMuxer { slaves, chapters: Vec::new() }))
}

impl Slave {
    fn open(&mut self, streams: &[Stream], metadata: &Metadata, chapters: &[Chapter]) -> Result<()> {
        // (a queue does not change what the format behind it can take)
        let format = match self.format.as_deref() {
            Some("fifo") => {
                self.use_fifo = Some(true);
                self.options.get("fifo_format").map(str::to_string)
            }
            f => f.map(str::to_string),
        };
        let desc = inner_format(format.as_deref(), &self.filename)?;
        if desc.name == "tee" {
            return Err(Error::arg("tee: an output of tee cannot be tee"));
        }
        self.shifts = !(super::is_mov_family(desc.name) || matches!(desc.name, "dash" | "null"));
        self.pts_only = matches!(desc.name, "matroska" | "webm");
        let mut picked = Vec::new();
        self.map = vec![None; streams.len()];
        let mut counts: Vec<(MediaType, usize)> = Vec::new();
        for st in streams {
            let type_index = {
                let slot = match counts.iter_mut().find(|c| c.0 == st.media_type()) {
                    Some(c) => c,
                    None => {
                        counts.push((st.media_type(), 0));
                        counts.last_mut().unwrap()
                    }
                };
                slot.1 += 1;
                slot.1 - 1
            };
            let wanted = match &self.select {
                None => true,
                Some(specs) => {
                    let mut any = false;
                    for s in specs {
                        any |= spec_matches(s, st, type_index)?;
                    }
                    any
                }
            };
            if !wanted {
                continue;
            }
            if !desc.supports_codec(st.params.codec_id) {
                return Err(Error::arg(format!(
                    "the '{}' format cannot store '{}' streams",
                    desc.name, st.params.codec_id
                )));
            }
            let mut s = st.clone();
            s.index = picked.len();
            self.map[st.index] = Some(picked.len());
            picked.push(s);
        }
        if picked.is_empty() {
            return Err(Error::arg("no streams selected for this output"));
        }
        if matches!(desc.name, "mpegts" | "hls" | "segment") && !self.options.contains("muxdelay") {
            // only an output of its own gets the 0.7 s of the command line's -muxdelay
            self.options.set("muxdelay", "0");
        }
        let live = fifo::wants_reconnect(desc.name, &self.filename, &self.options)?;
        let mut m: Box<dyn Muxer> = if live || self.use_fifo == Some(true) {
            let mut options = self.options.clone();
            for (k, v) in dict(self.fifo_options.as_deref()).iter() {
                options.set(k, v);
            }
            Box::new(fifo::FifoMuxer::new(desc, &self.filename, &options, live)?)
        } else {
            create_inner(desc, &self.filename, &self.options)?
        };
        if !chapters.is_empty() {
            m.set_chapters(chapters);
        }
        m.write_header(&picked, metadata)?;
        self.muxer = Some(m);
        Ok(())
    }

    fn write(&mut self, packet: &Packet) -> Result<()> {
        let Some(local) = self.map.get(packet.stream_index).copied().flatten() else { return Ok(()) };
        let Some(m) = self.muxer.as_mut() else { return Ok(()) };
        if self.shifts && self.shift_us.is_none() {
            let t = if self.pts_only { packet.pts_or_dts() } else { packet.dts_or_pts() };
            let us = t.map(|t| rescale(t, packet.time_base, Rational::MICROS)).unwrap_or(0);
            self.shift_us = Some(if us < 0 { -us } else { 0 });
        }
        let shift = if self.shifts { self.shift_us.unwrap_or(0) } else { 0 };
        if local == packet.stream_index && shift == 0 {
            return m.write_packet(packet);
        }
        let mut p = packet.clone();
        p.stream_index = local;
        if shift != 0 {
            let d = rescale(shift, Rational::MICROS, p.time_base);
            p.pts = p.pts.map(|v| v + d);
            p.dts = p.dts.map(|v| v + d);
        }
        m.write_packet(&p)
    }
}

impl TeeMuxer {
    /// A failed output either ends the run or (`onfail=ignore`) is dropped.
    fn failed(&mut self, i: usize, what: &str, e: Error) -> Result<()> {
        let s = &mut self.slaves[i];
        s.failed = true;
        s.muxer = None;
        if !s.ignore_failure {
            return Err(super::with_context(format!("tee: Slave '{}': error {what}: {e}", s.spec), e));
        }
        let left = self.slaves.iter().filter(|s| !s.failed).count();
        crate::log_error!("[tee] Slave muxer #{i} failed: {e}, continuing with {left}/{} slaves.", self.slaves.len());
        if left == 0 {
            return Err(Error::invalid("tee: All tee outputs failed."));
        }
        Ok(())
    }
}

impl Muxer for TeeMuxer {
    fn set_chapters(&mut self, chapters: &[Chapter]) {
        self.chapters = chapters.to_vec();
    }

    fn write_header(&mut self, streams: &[Stream], metadata: &Metadata) -> Result<()> {
        for i in 0..self.slaves.len() {
            let chapters = self.chapters.clone();
            if let Err(e) = self.slaves[i].open(streams, metadata, &chapters) {
                self.failed(i, "opening", e)?;
            }
        }
        Ok(())
    }

    fn write_packet(&mut self, packet: &Packet) -> Result<()> {
        for i in 0..self.slaves.len() {
            if self.slaves[i].failed {
                continue;
            }
            if let Err(e) = self.slaves[i].write(packet) {
                self.failed(i, "writing a packet", e)?;
            }
        }
        Ok(())
    }

    fn idle(&mut self) -> Result<()> {
        for i in 0..self.slaves.len() {
            if let Some(Err(e)) = self.slaves[i].muxer.as_mut().map(|m| m.idle()) {
                self.failed(i, "writing", e)?;
            }
        }
        Ok(())
    }

    fn write_trailer(&mut self) -> Result<()> {
        for i in 0..self.slaves.len() {
            if self.slaves[i].failed {
                continue;
            }
            let r = match self.slaves[i].muxer.as_mut() {
                Some(m) => m.write_trailer(),
                None => Ok(()),
            };
            self.slaves[i].muxer = None;
            if let Err(e) = r {
                self.failed(i, "writing the trailer", e)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slave_specs() {
        let parts = split_tokens("[f=mp4]a.mp4|[f=hls:hls_time=4]b.m3u8|with\\|pipe.mkv", '|', None).0;
        assert_eq!(parts.len(), 3);
        let s = parse_slave(&parts[1]).unwrap();
        assert_eq!(s.format.as_deref(), Some("hls"));
        assert_eq!(s.options.get("hls_time"), Some("4"));
        assert_eq!(s.filename, "b.m3u8");
        assert_eq!(parse_slave(&parts[2]).unwrap().filename, "with|pipe.mkv");
        // the shell leaves the backslashes in: the first level turns them into quotes
        let parts = split_tokens("[select=\\'v:0,a\\':movflags=+faststart:onfail=ignore]c.mp4|d.mkv", '|', None).0;
        assert_eq!(parts[0], "[select='v:0,a':movflags=+faststart:onfail=ignore]c.mp4");
        let s = parse_slave(&parts[0]).unwrap();
        assert_eq!(s.select, Some(vec!["v:0".to_string(), "a".to_string()]));
        assert_eq!(s.options.get("movflags"), Some("+faststart"));
        assert!(s.ignore_failure);
        assert!(parse_slave("[f=mp4").is_err());
        assert!(parse_slave("[onfail=maybe]a.mp4").is_err());
        assert!(parse_slave("[bsfs/v=dump_extra]a.ts").is_err());
        assert!(parse_slave("[bsfs/v=h264_mp4toannexb]a.ts").is_ok());
        assert!(parse_slave("[f=mp4]").is_err());
    }

    #[test]
    fn selection() {
        use fffmpeg_core::{CodecId, CodecParameters};
        let v = Stream::new(0, CodecParameters::new(CodecId::H264), Rational::new(1, 90000));
        let a = Stream::new(1, CodecParameters::new(CodecId::Aac), Rational::new(1, 48000));
        assert!(spec_matches("v", &v, 0).unwrap());
        assert!(spec_matches("v:0", &v, 0).unwrap());
        assert!(!spec_matches("v:1", &v, 0).unwrap());
        assert!(spec_matches("a", &a, 0).unwrap());
        assert!(spec_matches("1", &a, 0).unwrap());
        assert!(!spec_matches("0", &a, 0).unwrap());
        assert!(spec_matches("x", &a, 0).is_err());
    }
}
