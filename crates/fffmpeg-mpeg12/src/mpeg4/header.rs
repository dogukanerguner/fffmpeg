//! The headers of the layers above the macroblocks.
use super::tables::{INTER_WEIGHTS, INTRA_WEIGHTS};
use crate::bits::Bits;
use crate::tables::ZIGZAG;
use fffmpeg_core::{Error, PictureType, Rational, Result};

/// How a video object layer is coded.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct Layer {
    pub width: usize,
    pub height: usize,
    pub sar: Option<Rational>,
    /// Ticks of a second, and how many bits it takes to count them.
    pub ticks: u32,
    pub tick_bits: u32,
    /// Whether pictures are shown as they come; None if the stream does not say.
    pub low_delay: Option<bool>,
    pub interlaced: bool,
    /// Pictures can move as a whole: how many points say where to, and in which parts of a
    /// sample (2 to 16).
    pub sprite: Option<(usize, i32)>,
    /// The weights of intra blocks and of others, by rows; without them quantisation is the one
    /// of H.263.
    pub weights: Option<[[u8; 64]; 2]>,
    pub quarter: bool,
    pub resync: bool,
    pub partitioned: bool,
}

/// What encoders did in their own ways, by the name they left in the stream. Each was measured
/// on what ffmpeg makes of the same stream with other names in it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Habits {
    /// The inverse DCT is the one of Xvid.
    pub xvid: bool,
    /// Vectors of quarter samples for the chroma of whole macroblocks: 1 and 2 for two ways to
    /// round them.
    pub chroma: u8,
    /// Vectors of half samples for the chroma of fields are rounded down.
    pub fields: bool,
    /// Pictures go on beyond what is shown, not beyond the last macroblock.
    pub edge: bool,
    /// Global motion is written in a way of its own (DivX 5.0.0 before build 481).
    pub early: bool,
    /// Which name counts if there are several.
    pub rank: u8,
}

impl Habits {
    /// From the tag that a container has for the codec: what calls itself Xvid and does not say
    /// which one is taken for the first.
    pub fn of_tag(tag: u32) -> Habits {
        match &tag.to_le_bytes().map(|c| c.to_ascii_uppercase()) {
            b"XVID" | b"XVIX" | b"RMP4" => Habits { xvid: true, chroma: 1, edge: true, ..Habits::default() },
            _ => Habits::default(),
        }
    }

    /// From user data, if there is a known name in it.
    pub fn of(user: &[u8]) -> Option<Habits> {
        let number = |s: &[u8]| {
            let n = s.iter().take_while(|c| c.is_ascii_digit()).count().min(9);
            (n > 0).then(|| (s[..n].iter().fold(0u32, |v, c| v * 10 + u32::from(c - b'0')), n))
        };
        if let Some(rest) = user.strip_prefix(b"XviD") {
            let (build, _) = number(rest)?;
            return Some(Habits {
                xvid: true,
                chroma: u8::from(build <= 1),
                edge: build <= 12,
                rank: 3,
                ..Habits::default()
            });
        }
        if let Some(rest) = user.strip_prefix(b"Lavc") {
            return number(rest).map(|_| Habits { rank: 1, ..Habits::default() });
        }
        let rest = user.strip_prefix(b"DivX")?;
        let (version, n) = number(rest)?;
        let rest = &rest[n..];
        let (build, _) = number(rest.strip_prefix(b"Build").or(rest.strip_prefix(b"b"))?)?;
        let chroma = match version {
            _ if build >= 1814 => 0,
            500..=502 => 1,
            503.. => 2,
            _ => 0,
        };
        Some(Habits {
            xvid: false,
            chroma,
            fields: true,
            edge: version < 500,
            early: version == 500 && build < 481,
            rank: 2,
        })
    }

    /// Refuse what would not give the pictures that ffmpeg makes of it.
    pub fn check(&self, tag: u32, layer: &Layer) -> Result<()> {
        let (w, h) = (layer.width, layer.height);
        if self.edge && (w % 2 != 0 || h % 2 != 0 || layer.interlaced && h % 4 != 0) {
            return Err(unsupported("this size in a stream of Xvid before 1.0 or DivX 4"));
        }
        if self.early && layer.sprite.is_some() {
            return Err(unsupported("the global motion of early DivX 5"));
        }
        if layer.interlaced && tag.to_le_bytes().eq_ignore_ascii_case(b"XVIX") {
            return Err(unsupported("an interlaced stream with the tag XVIX"));
        }
        Ok(())
    }
}

/// Whether the user data are those of DivX with a `p` at the end, for packed B pictures. (Xvid
/// writes them, too, when it packs.)
pub(super) fn packed(user: &[u8]) -> bool {
    let end = user.iter().position(|&c| c == 0).unwrap_or(user.len());
    user.starts_with(b"DivX") && Habits::of(user).is_some() && user[..end].ends_with(b"p")
}

fn unsupported(what: &str) -> Error {
    Error::unsupported(format!("mpeg4: {what} is not supported"))
}

pub(super) fn damaged() -> Error {
    Error::invalid("mpeg4: damaged header")
}

impl Layer {
    pub fn across(&self) -> usize {
        self.width.div_ceil(16)
    }

    pub fn down(&self) -> usize {
        self.height.div_ceil(16)
    }

    pub fn parse(b: &mut Bits) -> Result<Layer> {
        b.skip(1 + 8);
        let mut version = 1;
        if b.flag() {
            version = b.get(4);
            b.skip(3);
        }
        let sar = match b.get(4) {
            15 => {
                let (w, h) = (b.get(8), b.get(8));
                (w > 0 && h > 0).then(|| Rational::new(w.into(), h.into()))
            }
            1 => Some(Rational::new(1, 1)),
            n @ 2..=5 => {
                Some([(12, 11), (10, 11), (16, 11), (40, 33)][n as usize - 2]).map(|(n, d)| Rational::new(n, d))
            }
            _ => None,
        };
        let mut low_delay = None;
        if b.flag() {
            if b.get(2) != 1 {
                return Err(unsupported("anything but 4:2:0"));
            }
            low_delay = Some(b.flag());
            if b.flag() {
                b.skip(32);
                b.skip(32);
                b.skip(15);
            }
        }
        if b.get(2) != 0 {
            return Err(unsupported("a shape"));
        }
        b.skip(1);
        let ticks = b.get(16);
        b.skip(1);
        let tick_bits = (32 - ticks.saturating_sub(1).leading_zeros()).max(1);
        if b.flag() {
            b.skip(tick_bits);
        }
        b.skip(1);
        let width = b.get(13) as usize;
        b.skip(1);
        let height = b.get(13) as usize;
        b.skip(1);
        if ticks == 0 || width == 0 || height == 0 {
            return Err(damaged());
        }
        let interlaced = b.flag();
        b.skip(1);
        let sprite = match b.get(if version == 1 { 1 } else { 2 }) {
            0 => None,
            2 => {
                let points = b.get(6) as usize;
                let parts = 2 << b.get(2);
                if b.flag() || points > 3 {
                    return Err(unsupported("this kind of global motion"));
                }
                Some((points, parts))
            }
            _ => return Err(unsupported("a static sprite")),
        };
        if b.flag() {
            return Err(unsupported("a depth other than 8 bits"));
        }
        let weights =
            b.flag().then(|| [INTRA_WEIGHTS, INTER_WEIGHTS].map(|usual| if b.flag() { matrix(b) } else { usual }));
        let quarter = version != 1 && b.flag();
        if !b.flag() {
            return Err(unsupported("complexity estimation"));
        }
        let resync = !b.flag();
        let partitioned = b.flag();
        if partitioned && b.flag() {
            return Err(unsupported("coefficients with reversible codes"));
        }
        if version != 1 && (b.flag() || b.flag()) {
            return Err(unsupported("a change of the reference or the resolution"));
        }
        if b.flag() {
            return Err(unsupported("scalability"));
        }
        if b.overrun() {
            return Err(damaged());
        }
        Ok(Layer {
            width,
            height,
            sar,
            ticks,
            tick_bits,
            low_delay,
            interlaced,
            sprite,
            weights,
            quarter,
            resync,
            partitioned,
        })
    }
}

/// Weights in zigzag order; after a zero the last one goes on.
fn matrix(b: &mut Bits) -> [u8; 64] {
    let (mut m, mut last, mut ended) = ([0; 64], 8, false);
    for place in ZIGZAG {
        if !ended {
            match b.get(8) as u8 {
                0 => ended = true,
                v => last = v,
            }
        }
        m[usize::from(place)] = last;
    }
    m
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    I,
    P,
    B,
    /// P with global motion.
    S,
}

impl Kind {
    pub fn shown(self) -> PictureType {
        match self {
            Kind::I => PictureType::I,
            Kind::P => PictureType::P,
            Kind::B => PictureType::B,
            Kind::S => PictureType::S,
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct Picture {
    pub kind: Kind,
    /// Ticks from the reference shown before to this one, and to the one shown after it (B only).
    pub distance: [i32; 2],
    /// The same in fields.
    pub fields: [i32; 2],
    /// Means are rounded down (P and S).
    pub down: bool,
    /// From this quantiser on the DC coefficients of intra blocks are coded like the others.
    pub dc_limit: u32,
    pub top_first: bool,
    pub vertical: bool,
    pub quant: u32,
    /// The range of the vectors, forward and backward (`f_code`).
    pub range: [u32; 2],
    /// How far the corners move, in half samples.
    pub trail: [[i32; 2]; 3],
}

/// The time of the pictures.
#[derive(Clone, Copy, Default, Debug)]
pub(super) struct Clock {
    /// Whole seconds of the last reference and of the one before.
    seconds: [i64; 2],
    /// The time of these two in ticks.
    shown: [i64; 2],
    /// How long a picture is shown: as long as from a reference to the first B picture of all.
    period: i64,
}

impl Clock {
    /// A group starts at this second.
    pub fn group(&mut self, b: &mut Bits) {
        let (h, m) = (b.get(5), b.get(6));
        b.skip(1);
        self.seconds[0] = i64::from(h * 3600 + m * 60 + b.get(6));
    }
}

impl Picture {
    /// None if the picture is not coded.
    pub fn parse(b: &mut Bits, layer: &Layer, clock: &mut Clock) -> Result<Option<Picture>> {
        let kind = [Kind::I, Kind::P, Kind::B, Kind::S][b.get(2) as usize];
        let mut more = 0;
        while b.flag() {
            more += 1;
            if b.overrun() {
                return Err(damaged());
            }
        }
        b.skip(1);
        let ticks = i64::from(b.get(layer.tick_bits));
        b.skip(1);
        let (mut distance, mut fields) = ([0; 2], [0; 2]);
        if kind == Kind::B {
            let now = (clock.seconds[1] + more) * i64::from(layer.ticks) + ticks;
            distance = [(now - clock.shown[1]) as i32, (clock.shown[0] - clock.shown[1]) as i32];
            if clock.period <= 0 {
                clock.period = (now - clock.shown[1]).max(1);
            }
            let at = [clock.shown[1], now, clock.shown[0]].map(|t| (t + clock.period / 2).div_euclid(clock.period));
            fields = [(at[1] - at[0]) as i32 * 2, (at[2] - at[0]) as i32 * 2];
            // what is not shown between its two references is left out
            let between = |d: [i32; 2]| 0 < d[0] && d[0] < d[1];
            if !between(distance) || layer.interlaced && !between(fields) {
                return Ok(None);
            }
        } else {
            clock.seconds = [clock.seconds[0] + more, clock.seconds[0]];
            clock.shown = [clock.seconds[0] * i64::from(layer.ticks) + ticks, clock.shown[0]];
        }
        if !b.flag() {
            return Ok(None);
        }
        let mut p = Picture {
            kind,
            distance,
            fields,
            down: matches!(kind, Kind::P | Kind::S) && b.flag(),
            dc_limit: [32, 13, 15, 17, 19, 21, 23, 0][b.get(3) as usize],
            top_first: layer.interlaced && b.flag(),
            vertical: layer.interlaced && b.flag(),
            quant: 0,
            range: [1; 2],
            trail: [[0; 2]; 3],
        };
        if kind == Kind::S {
            let Some((points, _)) = layer.sprite else { return Err(damaged()) };
            p.trail = trail(b, points)?;
        }
        p.quant = b.get(5);
        if kind != Kind::I {
            p.range[0] = b.get(3);
        }
        if kind == Kind::B {
            p.range[1] = b.get(3);
        }
        if p.quant == 0 || p.range.contains(&0) || b.overrun() {
            return Err(damaged());
        }
        Ok(Some(p))
    }
}

/// Where the points of a sprite move to.
pub(super) fn trail(b: &mut Bits, points: usize) -> Result<[[i32; 2]; 3]> {
    let mut trail = [[0; 2]; 3];
    for v in trail.iter_mut().take(points).flatten() {
        // 00, 010 to 110, then one 1 more each time
        let len = match b.get(2) {
            0 => 0,
            n => {
                let n = n << 1 | b.get(1);
                if n < 7 {
                    n - 1
                } else {
                    let mut len = 6;
                    while b.flag() {
                        len += 1;
                        if len > 14 {
                            return Err(damaged());
                        }
                    }
                    len
                }
            }
        };
        *v = signed(b, len);
        b.skip(1);
    }
    Ok(trail)
}

/// A number of `len` bits; those that begin with 0 are negative.
#[inline(always)]
pub(super) fn signed(b: &mut Bits, len: u32) -> i32 {
    if len == 0 {
        return 0;
    }
    let v = b.get(len) as i32;
    if v >> (len - 1) == 0 {
        v - (1 << len) + 1
    } else {
        v
    }
}
