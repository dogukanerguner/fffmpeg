//! `hqx`: enlarge pixel art two, three or four times.
//!
//! Which of the eight neighbours of a pixel look different from it (in Y'CbCr, with a
//! threshold for each component) makes a pattern of eight bits; the pattern, and whether
//! neighbours next to each other differ, choose how an output pixel is mixed from the pixel,
//! its nearest neighbours above and beside, and the one between these two.
//!
//! The tables were measured: pictures with all patterns went through the reference program,
//! and each output pixel was matched with the mixes that give its value for every sample.
use crate::common::*;
use fffmpeg_core::{Error, Filter, LinkInfo, Options, PixelFormat, Registry, Result, VideoFrame};
use rayon::prelude::*;

/// Sixteenths of the centre, the corner neighbour, the one above and the one beside.
#[rustfmt::skip]
const MIXES: [[u8; 4]; 25] = [
    [8, 0, 4, 4],
    [8, 4, 0, 4],
    [12, 0, 0, 4],
    [8, 4, 4, 0],
    [12, 0, 4, 0],
    [4, 0, 6, 6],
    [10, 0, 4, 2],
    [12, 4, 0, 0],
    [12, 0, 2, 2],
    [14, 0, 1, 1],
    [10, 0, 2, 4],
    [16, 0, 0, 0],
    [2, 0, 7, 7],
    [0, 0, 8, 8],
    [14, 0, 2, 0],
    [4, 0, 12, 0],
    [10, 6, 0, 0],
    [10, 0, 0, 6],
    [10, 0, 6, 0],
    [14, 0, 0, 2],
    [10, 2, 4, 0],
    [8, 0, 8, 0],
    [0, 0, 10, 6],
    [4, 0, 8, 4],
    [14, 2, 0, 0],
];
/// Mixes for the eight combinations of "above and left differ" (1), "above and right differ"
/// (2), "below and left differ" (4), as letters.
#[rustfmt::skip]
const RULES: [&[u8; 8]; 51] = [
    b"aaaaaaaa",
    b"bbbbbbbb",
    b"cccccccc",
    b"dddddddd",
    b"eeeeeeee",
    b"ahahahah",
    b"alalalal",
    b"fhfhfhfh",
    b"flflflfl",
    b"ggccggcc",
    b"hhhhhhhh",
    b"ihihihih",
    b"jljljljl",
    b"kkkkeeee",
    b"mhmhmhmh",
    b"mlmlmlml",
    b"nhnhnhnh",
    b"nlnlnlnl",
    b"aaccaacc",
    b"aaaaeeee",
    b"llllllll",
    b"olololol",
    b"plplplpl",
    b"oollooll",
    b"ppllppll",
    b"elelelel",
    b"eelleell",
    b"qqqqqqqq",
    b"rrrrrrrr",
    b"ssssssss",
    b"nqnqnqnq",
    b"eerreerr",
    b"aqaqaqaq",
    b"ccccssss",
    b"gggggggg",
    b"tttttttt",
    b"uuuuuuuu",
    b"vhvhvhvh",
    b"vlvlvlvl",
    b"whwhwhwh",
    b"wlwlwlwl",
    b"ppttpptt",
    b"xhxhxhxh",
    b"xlxlxlxl",
    b"eheheheh",
    b"iiiiiiii",
    b"yyyyyyyy",
    b"oooooooo",
    b"lylylyly",
    b"iyiyiyiy",
    b"ilililil",
];
// The rule of each pattern for the output pixels of the upper left quarter, as letters.
const X2: &[u8; 256] = b"\
    AABCAABCDEFGDEHIAABJAABJDEGGDEKGAABCAABCDEHIDELMAABJAABJDELGDEKM\
    AABCAABCDNGGDNLGAABCAABCDELGDELGAABCAABCDNKGDNKMAABCAABJDELGDNKM\
    AABCAABCDEFGDEHIAABCAABCDELGDELGAABCAABCDEHIDELMAABCAABCDELIDEKM\
    AABCAABCDELGDELIAABCAABCDELGDEKGAABCAABCDELGDEKMAABCAABCDEKGDEKM\
";
const X3_CORNER: &[u8; 256] = b"\
    AAKCAAKCKEOPKEQRAAKSAAKSKEPPKEKPAAKCAAKCKEQRKEFGAAKSAAKSKEFPKEKG\
    AAKCAAKCKTPPKTFPAAKCAAKCKEFPKEFPAAKCAAKCKTKPKTKGAAKCAAKSKEFPKTKG\
    AAKCAAKCKEOPKEQRAAKCAAKCKEFPKEFPAAKCAAKCKEQRKEFGAAKCAAKCKEFRKEKG\
    AAKCAAKCKEFPKEFRAAKCAAKCKEFPKEKPAAKCAAKCKEFPKEKGAAKCAAKCKEKPKEKG\
";
const X3_EDGE: &[u8; 256] = b"\
    EEUUEEUUEEVVEEWWEEXYEEXYEEUVEEXUEEUUEEUUEEZZEEUUEEXYEEXYEEUVEEXU\
    EEUUEEUUEEVVEEUVEEXUEEXXEEUVEEXUEEUUEEUUEEUVEEUUEEUUEEXYEEUVEEXV\
    EEUUEEUUEEVVEEWWEEaUEEaUEEUVEEXUEEUUEEUUEEZZEEUUEEaUEEaUEEUZEEaU\
    EEUUEEUUEEUVEEUWEEUUEEXUEEUVEEXXEEUUEEUUEEUVEEUUEEUUEEXUEEUVEEXU\
";
const X4_CORNER: &[u8; 256] = b"\
    AAbcAAbcbdeRbdeRAAbfAAbfbdRRbdbRAAbcAAbcbdeRbdgGAAbfAAbfbdgRbdbG\
    AAbcAAbcbhRRbhgRAAbcAAbcbdgRbdgRAAbcAAbcbhbRbhbGAAbcAAbfbdgRbhbG\
    AAbcAAbcbdeRbdeRAAbcAAbcbdgRbdgRAAbcAAbcbdeRbdgGAAbcAAbcbdgRbdbG\
    AAbcAAbcbdgRbdgRAAbcAAbcbdgRbdbRAAbcAAbcbdgRbdbGAAbcAAbcbdbRbdbG\
";
const X4_EDGE: &[u8; 256] = b"\
    iiKjiiKjkdlmkdnoiiKpiiKpkdmmkdKmiiKjiiKjkdqrkdsUiiKpiiKpkdsmkdKU\
    iiKjiiKjkdmmkdsmiiKjiiKjkdsmkdsmiiKjiiKjkdKmkdKUiiKjiiKpkdsmkdKU\
    iiKjiiKjkdlmkdnoiiKjiiKjkdsmkdsmiiKjiiKjkdqrkdsUiiKjiiKjkdsrkdKU\
    iiKjiiKjkdsmkdsoiiKjiiKjkdsmkdKmiiKjiiKjkdsmkdKUiiKjiiKjkdKmkdKU\
";
const X4_INNER: &[u8; 256] = b"\
    ttujttujuvwUuvxyttujttujuvUUuvuUttujttujuvxyuvwUttujttujuvwUuvuU\
    ttujttujuvUUuvwUttujttujuvwUuvwUttujttujuvuUuvuUttujttujuvwUuvuU\
    ttujttujuvwUuvxyttujttujuvwUuvwUttujttujuvxyuvwUttujttujuvwyuvuU\
    ttujttujuvwUuvwyttujttujuvwUuvuUttujttujuvwUuvuUttujttujuvuUuvuU\
";

/// Do two pixels (B, G, R) look different?
fn differ(a: [u8; 4], b: [u8; 4]) -> bool {
    let yuv = |p: [u8; 4]| {
        let [b, g, r, _] = p.map(i32::from);
        [
            (299 * r + 587 * g + 114 * b) / 1000,
            (500 * b - 169 * r - 331 * g) / 1000,
            (500 * r - 419 * g - 81 * b) / 1000,
        ]
    };
    if a[..3] == b[..3] {
        return false;
    }
    let (a, b) = (yuv(a), yuv(b));
    (a[0] - b[0]).abs() > 48 || (a[1] - b[1]).abs() > 7 || (a[2] - b[2]).abs() > 6
}

/// Bit of a neighbour in the pattern, by its place in the 3x3 square.
const BIT: [u8; 9] = [0, 1, 2, 3, 8, 4, 5, 6, 7];

/// A way to look at the 3x3 square such that an output pixel is in its upper left quarter:
/// the places that stand for upper left, above, upper right, left, centre and so on.
struct View {
    at: [usize; 9],
    table: &'static [u8; 256],
}

/// The view for output pixel (`x`, `y`) of `n` x `n`; `None`: the pixel is copied.
fn view(n: usize, x: usize, y: usize) -> Option<View> {
    let (fx, fy) = (2 * x >= n, 2 * y >= n);
    let (qx, qy) = (if fx { n - 1 - x } else { x }, if fy { n - 1 - y } else { y });
    // only the pixels above the diagonal are in the tables
    let turn = qy > qx;
    let table = match (n, qx.max(qy), qx.min(qy)) {
        (2, ..) => X2,
        (3, 0, _) => X3_CORNER,
        (3, 1, 0) => X3_EDGE,
        (4, 0, _) => X4_CORNER,
        (4, 1, 0) => X4_EDGE,
        (4, ..) => X4_INNER,
        _ => return None,
    };
    let at = std::array::from_fn(|i| {
        let (mut c, mut r) = (i % 3, i / 3);
        if turn {
            (c, r) = (r, c);
        }
        let c = if fx { 2 - c } else { c };
        let r = if fy { 2 - r } else { r };
        r * 3 + c
    });
    Some(View { at, table })
}

struct Hqx {
    n: usize,
}

impl VideoFilter for Hqx {
    fn formats(&self) -> Option<Vec<PixelFormat>> {
        Some(vec![PixelFormat::Bgra])
    }
    fn configure(&mut self, input: &LinkInfo) -> Result<LinkInfo> {
        enlarged(input, self.n)
    }
    fn filter(&mut self, frame: VideoFrame, out: &mut Vec<VideoFrame>) -> Result<()> {
        let (n, w, h) = (self.n, frame.width, frame.height);
        let src = pixels(&frame);
        let mut dst = enlarged_frame(&frame, n);
        let stride = dst.planes[0].stride;
        let views: Vec<Option<View>> = (0..n * n).map(|i| view(n, i % n, i / n)).collect();
        dst.planes[0].data.par_chunks_mut(stride * n).take(h).enumerate().for_each(|(y, rows)| {
            for x in 0..w {
                let px: [[u8; 4]; 9] = std::array::from_fn(|i| {
                    let c = (x + i % 3).saturating_sub(1).min(w - 1);
                    let r = (y + i / 3).saturating_sub(1).min(h - 1);
                    src[r * w + c]
                });
                let far: [bool; 9] = px.map(|p| differ(p, px[4]));
                // above-left, above-right, below-left, below-right
                let sides = [differ(px[1], px[3]), differ(px[1], px[5]), differ(px[7], px[3]), differ(px[7], px[5])];
                let side =
                    |a: usize, b: usize| sides[usize::from(a == 7 || b == 7) * 2 + usize::from(a == 5 || b == 5)];
                for (i, v) in views.iter().enumerate() {
                    let to = i / n * stride + (x * n + i % n) * 4;
                    let to = &mut rows[to..to + 4];
                    let Some(View { at, table }) = v else {
                        to.copy_from_slice(&px[4]);
                        continue;
                    };
                    let pattern = (0..9).filter(|k| *k != 4 && far[at[*k]]).fold(0usize, |p, k| p | 1 << BIT[k]);
                    let c = table[pattern];
                    let rule = if c >= b'a' { c - b'a' + 26 } else { c - b'A' } as usize;
                    let extra = side(at[1], at[3]) as usize
                        | (side(at[1], at[5]) as usize) << 1
                        | (side(at[7], at[3]) as usize) << 2;
                    let mix = MIXES[(RULES[rule][extra] - b'a') as usize];
                    for (k, d) in to.iter_mut().enumerate() {
                        let v = |i: usize| px[at[i]][k] as u32;
                        let sum =
                            mix[0] as u32 * v(4) + mix[1] as u32 * v(0) + mix[2] as u32 * v(1) + mix[3] as u32 * v(3);
                        *d = (sum >> 4) as u8;
                    }
                }
            }
        });
        out.push(dst);
        Ok(())
    }
}

/// The link behind a filter that makes the picture `n` times as large.
pub(crate) fn enlarged(input: &LinkInfo, n: usize) -> Result<LinkInfo> {
    let mut o = input.clone();
    let side = |v: usize| v.checked_mul(n).filter(|v| *v <= 65535).ok_or_else(|| Error::arg("picture too large"));
    (o.width, o.height) = (side(input.width)?, side(input.height)?);
    Ok(o)
}

/// An empty frame `n` times as large.
pub(crate) fn enlarged_frame(src: &VideoFrame, n: usize) -> VideoFrame {
    let mut f = VideoFrame::new(src.format, src.width * n, src.height * n);
    f.copy_props(src);
    f
}

/// The pixels of a frame with four bytes each.
pub(crate) fn pixels(f: &VideoFrame) -> Vec<[u8; 4]> {
    let p = &f.planes[0];
    let row =
        |y: usize| p.data[y * p.stride..][..f.width * 4].as_chunks::<4>().0.iter().map(|c| [c[0], c[1], c[2], c[3]]);
    (0..f.height).flat_map(row).collect()
}

pub fn register(reg: &mut Registry) {
    fn make(o: &Options) -> Result<Box<dyn Filter>> {
        check_known("hqx", o, &["n"])?;
        Ok(wrap(Hqx { n: opt_i64_range(o, &["n"], 3, 2, 4)? as usize }))
    }
    add(reg, "hqx", "Scale the input by 2, 3 or 4 using the hq*x magnification algorithm.", &["n"], make);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    #[test]
    fn mixes_are_whole() {
        assert!(MIXES.iter().all(|m| m.iter().map(|v| *v as u32).sum::<u32>() == 16));
        for t in [X2, X3_CORNER, X3_EDGE, X4_CORNER, X4_EDGE, X4_INNER] {
            for c in t {
                let i = if *c >= b'a' { c - b'a' + 26 } else { c - b'A' } as usize;
                assert!(RULES[i].iter().all(|m| ((m - b'a') as usize) < MIXES.len()));
            }
        }
    }

    #[test]
    fn flat_pictures_and_tiny_ones() {
        for n in 2..=4 {
            let f = solid(PixelFormat::Bgra, 3, 2, &[10, 20, 30, 40]);
            let got = run_ok("hqx", &format!("n={n}"), vec![f]);
            assert_eq!((got[0].width, got[0].height), (3 * n, 2 * n));
            assert!(got[0].planes[0].data.chunks(4).all(|p| p == [10, 20, 30, 40]));
            assert_eq!(run_ok("hqx", &format!("{n}"), clip(PixelFormat::Bgra, 1, 1, 1)).len(), 1);
        }
        assert!(run("hqx", "5", clip(PixelFormat::Bgra, 4, 4, 1)).is_err());
    }
}
