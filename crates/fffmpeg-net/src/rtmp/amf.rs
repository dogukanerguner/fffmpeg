//! AMF0 (Action Message Format), the encoding of RTMP commands and metadata.

/// An AMF0 value.
#[derive(Clone, Debug, PartialEq)]
pub enum Amf {
    Number(f64),
    Bool(bool),
    String(String),
    Object(Vec<(String, Amf)>),
    /// An associative array: an object with a (meaningless) element count in front.
    EcmaArray(Vec<(String, Amf)>),
    Array(Vec<Amf>),
    Null,
    Undefined,
}

/// Nesting deeper than this is not read.
const MAX_DEPTH: u32 = 16;

impl Amf {
    pub fn str(s: impl Into<String>) -> Amf {
        Amf::String(s.into())
    }

    /// Property `key` of an object or associative array.
    pub fn get(&self, key: &str) -> Option<&Amf> {
        match self {
            Amf::Object(v) | Amf::EcmaArray(v) => v.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Amf::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Amf::Number(n) => Some(*n),
            _ => None,
        }
    }

    /// Append the encoded value to `out`.
    pub fn write(&self, out: &mut Vec<u8>) {
        match self {
            Amf::Number(n) => {
                out.push(0);
                out.extend_from_slice(&n.to_be_bytes());
            }
            Amf::Bool(b) => out.extend_from_slice(&[1, *b as u8]),
            Amf::String(s) if s.len() <= 0xffff => {
                out.push(2);
                write_key(out, s);
            }
            Amf::String(s) => {
                out.push(12);
                out.extend_from_slice(&(s.len() as u32).to_be_bytes());
                out.extend_from_slice(s.as_bytes());
            }
            Amf::Object(v) => {
                out.push(3);
                write_properties(out, v);
            }
            Amf::EcmaArray(v) => {
                out.push(8);
                out.extend_from_slice(&(v.len() as u32).to_be_bytes());
                write_properties(out, v);
            }
            Amf::Array(v) => {
                out.push(10);
                out.extend_from_slice(&(v.len() as u32).to_be_bytes());
                for x in v {
                    x.write(out);
                }
            }
            Amf::Null => out.push(5),
            Amf::Undefined => out.push(6),
        }
    }
}

/// A string without its type marker. Longer than 65535 bytes is cut at a character.
fn write_key(out: &mut Vec<u8>, s: &str) {
    let mut n = s.len().min(0xffff);
    while !s.is_char_boundary(n) {
        n -= 1;
    }
    out.extend_from_slice(&(n as u16).to_be_bytes());
    out.extend_from_slice(&s.as_bytes()[..n]);
}

fn write_properties(out: &mut Vec<u8>, v: &[(String, Amf)]) {
    for (k, x) in v {
        write_key(out, k);
        x.write(out);
    }
    out.extend_from_slice(&[0, 0, 9]);
}

/// Encode a sequence of values.
pub fn encode(values: &[Amf]) -> Vec<u8> {
    let mut out = Vec::new();
    for v in values {
        v.write(&mut out);
    }
    out
}

struct Reader<'a> {
    d: &'a [u8],
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        if n > self.d.len() {
            return None;
        }
        let (a, b) = self.d.split_at(n);
        self.d = b;
        Some(a)
    }
    fn u8(&mut self) -> Option<u8> {
        self.take(1).map(|s| s[0])
    }
    fn u32(&mut self) -> Option<usize> {
        self.take(4).map(|s| u32::from_be_bytes([s[0], s[1], s[2], s[3]]) as usize)
    }
    fn f64(&mut self) -> Option<f64> {
        Some(f64::from_be_bytes(self.take(8)?.try_into().ok()?))
    }
    fn short_string(&mut self) -> Option<String> {
        let n = self.take(2).map(|s| u16::from_be_bytes([s[0], s[1]]) as usize)?;
        Some(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn properties(&mut self, depth: u32) -> Option<Vec<(String, Amf)>> {
        let mut out = Vec::new();
        loop {
            let key = self.short_string()?;
            if key.is_empty() && self.d.first() == Some(&9) {
                self.d = &self.d[1..];
                return Some(out);
            }
            out.push((key, self.value(depth + 1)?));
        }
    }
    fn value(&mut self, depth: u32) -> Option<Amf> {
        if depth > MAX_DEPTH {
            return None;
        }
        Some(match self.u8()? {
            0 => Amf::Number(self.f64()?),
            1 => Amf::Bool(self.u8()? != 0),
            2 => Amf::String(self.short_string()?),
            3 => Amf::Object(self.properties(depth)?),
            5 => Amf::Null,
            6 | 13 => Amf::Undefined,
            8 => {
                self.u32()?; // the count is only a hint
                Amf::EcmaArray(self.properties(depth)?)
            }
            10 => {
                // The count is not trusted: elements are added as they are found.
                let n = self.u32()?;
                let mut v = Vec::new();
                for _ in 0..n {
                    v.push(self.value(depth + 1)?);
                }
                Amf::Array(v)
            }
            11 => {
                // A date: milliseconds and a (reserved) time zone.
                let ms = self.f64()?;
                self.take(2)?;
                Amf::Number(ms)
            }
            12 | 15 => {
                let n = self.u32()?;
                Amf::String(String::from_utf8_lossy(self.take(n)?).into_owned())
            }
            16 => {
                self.short_string()?; // the class name
                Amf::Object(self.properties(depth)?)
            }
            _ => return None,
        })
    }
}

/// Decode a sequence of values. What follows a malformed or unknown value is left out.
pub fn decode(data: &[u8]) -> Vec<Amf> {
    let mut r = Reader { d: data };
    let mut out = Vec::new();
    while !r.d.is_empty() {
        match r.value(0) {
            Some(v) => out.push(v),
            None => break,
        }
    }
    out
}

/// The first value when it is a string, and the bytes behind it.
pub fn split_name(data: &[u8]) -> Option<(String, &[u8])> {
    let mut r = Reader { d: data };
    match r.value(0)? {
        Amf::String(s) => Some((s, r.d)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rtmp::testutil::Rng;

    fn sample() -> Vec<Amf> {
        vec![
            Amf::str("connect"),
            Amf::Number(1.0),
            Amf::Object(vec![
                ("app".into(), Amf::str("live")),
                ("fpad".into(), Amf::Bool(false)),
                ("caps".into(), Amf::Number(15.5)),
                ("list".into(), Amf::Array(vec![Amf::str("hvc1"), Amf::Null, Amf::Undefined])),
                ("nested".into(), Amf::EcmaArray(vec![("ü".into(), Amf::Bool(true))])),
            ]),
            Amf::String("x".repeat(70_000)),
            Amf::Null,
        ]
    }

    #[test]
    fn round_trip() {
        let v = sample();
        assert_eq!(decode(&encode(&v)), v);
        assert_eq!(v[2].get("app").and_then(Amf::as_str), Some("live"));
        assert_eq!(v[2].get("caps").and_then(Amf::as_f64), Some(15.5));
        assert_eq!(v[2].get("nope"), None);
    }

    #[test]
    fn known_bytes() {
        assert_eq!(encode(&[Amf::Number(1.0)]), [0, 0x3f, 0xf0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(encode(&[Amf::str("ab"), Amf::Bool(true), Amf::Null]), [2, 0, 2, b'a', b'b', 1, 1, 5]);
        assert_eq!(encode(&[Amf::Object(vec![("a".into(), Amf::Null)])]), [3, 0, 1, b'a', 5, 0, 0, 9]);
        // date, typed object
        assert_eq!(decode(&[11, 0x3f, 0xf0, 0, 0, 0, 0, 0, 0, 0, 0]), [Amf::Number(1.0)]);
        assert_eq!(decode(&[16, 0, 1, b'C', 0, 1, b'a', 5, 0, 0, 9]), [Amf::Object(vec![("a".into(), Amf::Null)])]);
        let (name, rest) = split_name(&[2, 0, 1, b'n', 5]).unwrap();
        assert_eq!((name.as_str(), rest), ("n", &[5u8][..]));
        assert!(split_name(&[5]).is_none() && split_name(&[]).is_none());
    }

    #[test]
    fn malformed_input_never_panics() {
        let good = encode(&sample());
        for n in 0..good.len().min(400) {
            decode(&good[..n]);
        }
        let mut rng = Rng(7);
        for _ in 0..20_000 {
            let mut d = good[..200].to_vec();
            for _ in 0..1 + rng.next() % 6 {
                let i = rng.next() as usize % d.len();
                d[i] = rng.next() as u8;
            }
            decode(&d);
            split_name(&d);
            let junk: Vec<u8> = (0..rng.next() % 64).map(|_| rng.next() as u8 % 17).collect();
            decode(&junk);
        }
        // a huge element count, and nesting without end
        assert!(decode(&[10, 0xff, 0xff, 0xff, 0xff, 5, 5]).is_empty());
        assert!(decode(&[10, 0, 0, 0, 1].repeat(5000)).is_empty());
    }
}
