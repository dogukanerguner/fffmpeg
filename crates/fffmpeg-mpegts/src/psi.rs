//! Program Specific Information: section reassembly, PAT / PMT / SDT parsing and writing.
use crate::crc::crc32_mpeg2;

pub const PID_PAT: u16 = 0x0000;
pub const PID_SDT: u16 = 0x0011;
pub const PID_NULL: u16 = 0x1FFF;

pub const TID_PAT: u8 = 0x00;
pub const TID_PMT: u8 = 0x02;
pub const TID_SDT: u8 = 0x42;

/// Reassembles sections from the payloads of one PID.
#[derive(Clone, Default)]
pub struct SectionBuf {
    buf: Vec<u8>,
    active: bool,
}

impl SectionBuf {
    pub fn reset(&mut self) {
        self.buf.clear();
        self.active = false;
    }

    /// Feed one TS payload. Complete, CRC-checked sections are passed to `f`.
    pub fn push(&mut self, payload: &[u8], pusi: bool, mut f: impl FnMut(&[u8])) {
        let mut data = payload;
        if pusi {
            let Some((&ptr, rest)) = data.split_first() else { return };
            let ptr = ptr as usize;
            if ptr > rest.len() {
                self.reset();
                return;
            }
            if self.active {
                self.buf.extend_from_slice(&rest[..ptr]);
                self.drain(&mut f);
            }
            self.buf.clear();
            self.active = true;
            data = &rest[ptr..];
        } else if !self.active {
            return;
        }
        self.buf.extend_from_slice(data);
        self.drain(&mut f);
    }

    fn drain(&mut self, f: &mut impl FnMut(&[u8])) {
        let mut pos = 0;
        loop {
            let b = &self.buf[pos..];
            if b.is_empty() {
                break;
            }
            if b[0] == 0xFF {
                // Stuffing until the end of the packet.
                pos = self.buf.len();
                self.active = false;
                break;
            }
            if b.len() < 3 {
                break;
            }
            let len = 3 + ((((b[1] & 0x0F) as usize) << 8) | b[2] as usize);
            if b.len() < len {
                break;
            }
            let sec = &b[..len];
            // Long sections (section_syntax_indicator) carry a CRC.
            if sec[1] & 0x80 == 0 || (len >= 12 && crc32_mpeg2(sec) == 0) {
                f(sec);
            }
            pos += len;
        }
        self.buf.drain(..pos);
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct PmtStream {
    pub stream_type: u8,
    pub pid: u16,
    pub descriptors: Vec<u8>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pmt {
    pub program: u16,
    pub version: u8,
    pub pcr_pid: u16,
    pub program_info: Vec<u8>,
    pub streams: Vec<PmtStream>,
}

/// Parse a PAT section into `(program_number, pmt_pid)` pairs (the NIT entry is skipped).
pub fn parse_pat(sec: &[u8]) -> Option<Vec<(u16, u16)>> {
    if sec.len() < 12 || sec[0] != TID_PAT || sec[1] & 0x80 == 0 {
        return None;
    }
    let body = &sec[8..sec.len() - 4];
    let mut out = Vec::with_capacity(body.len() / 4);
    for e in body.chunks_exact(4) {
        let prog = u16::from_be_bytes([e[0], e[1]]);
        let pid = u16::from_be_bytes([e[2], e[3]]) & 0x1FFF;
        if prog != 0 {
            out.push((prog, pid));
        }
    }
    Some(out)
}

pub fn parse_pmt(sec: &[u8]) -> Option<Pmt> {
    if sec.len() < 16 || sec[0] != TID_PMT || sec[1] & 0x80 == 0 {
        return None;
    }
    let end = sec.len() - 4;
    let mut pmt = Pmt {
        program: u16::from_be_bytes([sec[3], sec[4]]),
        version: (sec[5] >> 1) & 0x1F,
        pcr_pid: u16::from_be_bytes([sec[8], sec[9]]) & 0x1FFF,
        ..Default::default()
    };
    let pil = (((sec[10] & 0x0F) as usize) << 8) | sec[11] as usize;
    let mut i = 12;
    if i + pil > end {
        return None;
    }
    pmt.program_info = sec[i..i + pil].to_vec();
    i += pil;
    while i + 5 <= end {
        let stream_type = sec[i];
        let pid = u16::from_be_bytes([sec[i + 1], sec[i + 2]]) & 0x1FFF;
        let dl = (((sec[i + 3] & 0x0F) as usize) << 8) | sec[i + 4] as usize;
        i += 5;
        if i + dl > end {
            break;
        }
        pmt.streams.push(PmtStream { stream_type, pid, descriptors: sec[i..i + dl].to_vec() });
        i += dl;
    }
    Some(pmt)
}

/// Iterate over `(tag, body)` of a descriptor loop.
pub fn descriptors(mut d: &[u8]) -> impl Iterator<Item = (u8, &[u8])> {
    std::iter::from_fn(move || {
        if d.len() < 2 {
            return None;
        }
        let (tag, len) = (d[0], d[1] as usize);
        if 2 + len > d.len() {
            d = &[];
            return None;
        }
        let body = &d[2..2 + len];
        d = &d[2 + len..];
        Some((tag, body))
    })
}

/// Decode a DVB text field (EN 300 468 annex A), best effort.
pub fn dvb_text(b: &[u8]) -> String {
    let Some(&first) = b.first() else { return String::new() };
    let s = if first == 0x15 {
        String::from_utf8_lossy(&b[1..]).into_owned()
    } else if first == 0x10 {
        b.get(3..).unwrap_or(&[]).iter().map(|&c| c as char).collect()
    } else if first < 0x20 {
        b[1..].iter().map(|&c| c as char).collect()
    } else if std::str::from_utf8(b).is_ok() {
        String::from_utf8_lossy(b).into_owned()
    } else {
        b.iter().map(|&c| c as char).collect()
    };
    s.chars().filter(|c| !c.is_control()).collect::<String>().trim().to_string()
}

/// Parse an SDT section into `(service_id, provider, name)`.
pub fn parse_sdt(sec: &[u8]) -> Option<Vec<(u16, String, String)>> {
    if sec.len() < 15 || sec[0] != TID_SDT || sec[1] & 0x80 == 0 {
        return None;
    }
    let end = sec.len() - 4;
    let mut out = Vec::new();
    let mut i = 11;
    while i + 5 <= end {
        let sid = u16::from_be_bytes([sec[i], sec[i + 1]]);
        let dl = (((sec[i + 3] & 0x0F) as usize) << 8) | sec[i + 4] as usize;
        i += 5;
        if i + dl > end {
            break;
        }
        for (tag, body) in descriptors(&sec[i..i + dl]) {
            if tag == 0x48 && body.len() >= 3 {
                let pl = body[1] as usize;
                if 2 + pl < body.len() {
                    let provider = dvb_text(&body[2..2 + pl]);
                    let nl = body[2 + pl] as usize;
                    let ns = 3 + pl;
                    if ns + nl <= body.len() {
                        out.push((sid, provider, dvb_text(&body[ns..ns + nl])));
                    }
                }
            }
        }
        i += dl;
    }
    Some(out)
}

// ---------------------------------------------------------------------------------
// Writing
// ---------------------------------------------------------------------------------

/// Wrap a long-form section body (everything after the `last_section_number` byte).
fn make_section(table_id: u8, ext_id: u16, version: u8, private: bool, body: &[u8]) -> Vec<u8> {
    let len = 5 + body.len() + 4;
    let mut s = Vec::with_capacity(3 + len);
    s.push(table_id);
    s.push(0x80 | if private { 0x40 } else { 0 } | 0x30 | ((len >> 8) as u8 & 0x0F));
    s.push(len as u8);
    s.extend_from_slice(&ext_id.to_be_bytes());
    s.push(0xC0 | ((version & 0x1F) << 1) | 1);
    s.push(0);
    s.push(0);
    s.extend_from_slice(body);
    let crc = crc32_mpeg2(&s);
    s.extend_from_slice(&crc.to_be_bytes());
    s
}

pub fn make_pat(tsid: u16, version: u8, programs: &[(u16, u16)]) -> Vec<u8> {
    let mut body = Vec::with_capacity(programs.len() * 4);
    for &(prog, pid) in programs {
        body.extend_from_slice(&prog.to_be_bytes());
        body.extend_from_slice(&(0xE000 | pid).to_be_bytes());
    }
    make_section(TID_PAT, tsid, version, false, &body)
}

pub fn make_pmt(pmt: &Pmt) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&(0xE000 | pmt.pcr_pid).to_be_bytes());
    body.extend_from_slice(&(0xF000 | pmt.program_info.len() as u16).to_be_bytes());
    body.extend_from_slice(&pmt.program_info);
    for s in &pmt.streams {
        body.push(s.stream_type);
        body.extend_from_slice(&(0xE000 | s.pid).to_be_bytes());
        body.extend_from_slice(&(0xF000 | s.descriptors.len() as u16).to_be_bytes());
        body.extend_from_slice(&s.descriptors);
    }
    make_section(TID_PMT, pmt.program, pmt.version, false, &body)
}

pub fn make_sdt(tsid: u16, onid: u16, service_id: u16, provider: &str, name: &str) -> Vec<u8> {
    fn text(s: &str) -> Vec<u8> {
        let mut v = Vec::new();
        if !s.is_ascii() {
            v.push(0x15);
        }
        v.extend_from_slice(s.as_bytes());
        v.truncate(120);
        v
    }
    let (p, n) = (text(provider), text(name));
    let mut desc = vec![0x48, (3 + p.len() + n.len()) as u8, 0x01, p.len() as u8];
    desc.extend_from_slice(&p);
    desc.push(n.len() as u8);
    desc.extend_from_slice(&n);
    let mut body = Vec::new();
    body.extend_from_slice(&onid.to_be_bytes());
    body.push(0xFF);
    body.extend_from_slice(&service_id.to_be_bytes());
    body.push(0xFC);
    // running_status = 4 (running), free_CA_mode = 0
    body.extend_from_slice(&(0x8000 | desc.len() as u16).to_be_bytes());
    body.extend_from_slice(&desc);
    make_section(TID_SDT, tsid, 0, true, &body)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pat_pmt_sdt_roundtrip() {
        let pat = make_pat(1, 0, &[(1, 0x1000), (2, 0x1001)]);
        assert_eq!(crc32_mpeg2(&pat), 0);
        assert_eq!(parse_pat(&pat).unwrap(), vec![(1, 0x1000), (2, 0x1001)]);
        let pmt = Pmt {
            program: 1,
            version: 3,
            pcr_pid: 0x100,
            program_info: vec![],
            streams: vec![
                PmtStream { stream_type: 0x1B, pid: 0x100, descriptors: vec![] },
                PmtStream { stream_type: 0x0F, pid: 0x101, descriptors: vec![0x0A, 4, b'e', b'n', b'g', 0] },
            ],
        };
        let sec = make_pmt(&pmt);
        assert_eq!(parse_pmt(&sec).unwrap(), pmt);
        let d: Vec<_> = descriptors(&pmt.streams[1].descriptors).collect();
        assert_eq!(d, vec![(0x0A, &b"eng\0"[..])]);
        let sdt = make_sdt(1, 0xFF01, 1, "FFFmpeg", "Türkçe");
        assert_eq!(parse_sdt(&sdt).unwrap(), vec![(1, "FFFmpeg".to_string(), "Türkçe".to_string())]);
    }

    #[test]
    fn section_reassembly() {
        let pat = make_pat(1, 0, &[(1, 0x1000)]);
        // Split a section over two payloads, the second one also starting a new section.
        let mut a = vec![0u8];
        a.extend_from_slice(&pat[..5]);
        let mut b = vec![(pat.len() - 5) as u8];
        b.extend_from_slice(&pat[5..]);
        b.extend_from_slice(&pat);
        b.extend_from_slice(&[0xFF; 20]);
        let mut sb = SectionBuf::default();
        let mut got = Vec::new();
        sb.push(&a, true, |s| got.push(s.to_vec()));
        assert!(got.is_empty());
        sb.push(&b, true, |s| got.push(s.to_vec()));
        assert_eq!(got, vec![pat.clone(), pat.clone()]);
        // Corrupt CRC is rejected.
        let mut bad = vec![0u8];
        bad.extend_from_slice(&pat);
        bad[6] ^= 1;
        got.clear();
        sb.push(&bad, true, |s| got.push(s.to_vec()));
        assert!(got.is_empty());
    }
}
