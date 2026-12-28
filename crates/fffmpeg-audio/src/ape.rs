//! APEv2 tags at the end of a file: a header, `(length, flags, key, value)` items, a footer.
use fffmpeg_core::{Input, Metadata};

const MAGIC: &[u8; 8] = b"APETAGEX";
const VERSION: u32 = 2000;
const HAS_HEADER: u32 = 1 << 31;
const IS_HEADER: u32 = 1 << 29;

fn edge(size: u32, count: u32, flags: u32) -> Vec<u8> {
    let mut v = MAGIC.to_vec();
    for n in [VERSION, size, count, flags, 0, 0] {
        v.extend_from_slice(&n.to_le_bytes());
    }
    v
}

/// The whole tag; nothing without metadata.
pub(crate) fn render(m: &Metadata) -> Vec<u8> {
    let mut items = Vec::new();
    let mut count = 0;
    for (k, v) in m.iter() {
        // keys: 2 to 255 printable characters
        if (2..=255).contains(&k.len()) && k.bytes().all(|b| (0x20..0x7f).contains(&b)) {
            items.extend_from_slice(&(v.len() as u32).to_le_bytes());
            items.extend_from_slice(&[0; 4]);
            items.extend_from_slice(k.as_bytes());
            items.push(0);
            items.extend_from_slice(v.as_bytes());
            count += 1;
        }
    }
    if count == 0 {
        return items;
    }
    let size = items.len() as u32 + 32;
    let mut tag = edge(size, count, HAS_HEADER | IS_HEADER);
    tag.append(&mut items);
    tag.extend_from_slice(&edge(size, count, HAS_HEADER));
    tag
}

/// Read the text items of the tag at the end of a seekable input. The position is lost.
pub(crate) fn read(input: &mut Input, m: &mut Metadata) {
    let _ = try_read(input, m);
}

fn try_read(input: &mut Input, m: &mut Metadata) -> Option<()> {
    let end = input.size()?;
    input.seek(end.checked_sub(32)?).ok()?;
    let foot = input.read_vec(32).ok()?;
    let u32at = |d: &[u8], i: usize| Some(u32::from_le_bytes(d.get(i..i + 4)?.try_into().ok()?));
    let (size, count) = (u32at(&foot, 12)?, u32at(&foot, 16)?);
    if &foot[..8] != MAGIC || !(32..1 << 24).contains(&size) || u32at(&foot, 20)? & IS_HEADER != 0 {
        return None;
    }
    input.seek(end.checked_sub(size as u64)?).ok()?;
    let body = input.read_vec(size as usize - 32).ok()?;
    let mut d = &body[..];
    for _ in 0..count.min(65_536) {
        let (len, flags) = (u32at(d, 0)? as usize, u32at(d, 4)?);
        d = &d[8..];
        let key = d.iter().position(|b| *b == 0)?;
        let name = String::from_utf8_lossy(&d[..key]).to_string();
        let value = d.get(key + 1..(key + 1).checked_add(len)?)?;
        // (binary items, such as covers, are left out)
        if flags >> 1 & 3 == 0 {
            m.set(name, String::from_utf8_lossy(value).to_string());
        }
        d = &d[key + 1 + len..];
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn there_and_back() {
        let mut m = Metadata::new();
        m.set("artist", "me");
        m.set("title", "hi");
        m.set("encoder", "Lavf62.12.102");
        let tag = render(&m);
        // the footer ffmpeg writes for these
        assert_eq!(&tag[tag.len() - 32..], b"APETAGEX\xd0\x07\0\0\x5e\0\0\0\x03\0\0\0\0\0\0\x80\0\0\0\0\0\0\0\0");
        assert_eq!(&tag[32..51], b"\x02\0\0\0\0\0\0\0artist\0me\x02\0");
        let mut back = Metadata::new();
        read(&mut Input::from_memory(tag.clone(), "x"), &mut back);
        assert_eq!((back.get_ci("title"), back.get_ci("artist")), (Some("hi"), Some("me")));
        for n in 0..tag.len() {
            let mut bad = tag.clone();
            bad[n] ^= 0xff;
            read(&mut Input::from_memory(bad, "x"), &mut Metadata::new());
            read(&mut Input::from_memory(tag[..n].to_vec(), "x"), &mut Metadata::new());
        }
        assert!(render(&Metadata::new()).is_empty());
    }
}
