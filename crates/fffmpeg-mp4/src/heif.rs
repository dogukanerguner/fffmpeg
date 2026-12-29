//! Still pictures in the ISO base media file format (HEIF, ISO/IEC 23008-12): HEIC and AVIF.
//!
//! As in ffmpeg, every coded picture of the file is a stream of one packet at one frame per
//! second, and a picture cut into tiles is a group of such streams ([`TileGrid`]).
use crate::boxes::{boxes, find, Rd};
use fffmpeg_core::{Attached, Error, Orientation, Result, TileGrid};

/// A picture of the file that is coded in one piece.
pub(crate) struct Item {
    pub id: u32,
    pub kind: [u8; 4],
    pub width: usize,
    pub height: usize,
    /// `hvcC`, `av1C`, `avcC`: tag and contents.
    pub config: Option<([u8; 4], Vec<u8>)>,
    pub colr: Option<Vec<u8>>,
    pub sar: Option<(u32, u32)>,
    pub orientation: Orientation,
    /// Top, bottom, left, right.
    pub crop: [usize; 4],
    /// Offsets and lengths in the file (`None`: to its end), or in `idat`.
    pub extents: Vec<(u64, Option<u64>)>,
    /// The contents, for a picture kept in the header.
    pub inline: Option<Vec<u8>>,
    pub primary: bool,
    /// Part of a grid.
    pub tile: bool,
    pub name: String,
    pub attached: Attached,
}

pub(crate) struct Pictures {
    pub items: Vec<Item>,
    pub grids: Vec<TileGrid>,
}

/// More items than any real file has: 8K by 8K in tiles of 128, and what belongs to them.
const MAX_ITEMS: usize = 1 << 14;

struct Location {
    in_header: bool,
    extents: Vec<(u64, Option<u64>)>,
}

fn sized(r: &mut Rd, n: u8) -> Result<u64> {
    match n {
        0 => Ok(0),
        4 => r.u32().map(u64::from),
        8 => r.u64(),
        _ => Err(Error::invalid("heif: bad field size in the item locations")),
    }
}

/// `iloc`: where the contents of the items are.
fn locations(b: &[u8]) -> Result<Vec<(u32, Location)>> {
    let mut r = Rd::new(b);
    let (version, _) = r.full()?;
    let sizes = r.u16()?;
    let field = |shift: u16| (sizes >> shift & 15) as u8;
    let (offset, length, base) = (field(12), field(8), field(4));
    let index = if version == 1 || version == 2 { field(0) } else { 0 };
    let count = if version < 2 { r.u16()? as usize } else { r.u32()? as usize };
    let mut all = Vec::new();
    for _ in 0..count.min(MAX_ITEMS) {
        let id = if version < 2 { r.u16()? as u32 } else { r.u32()? };
        let method = if version == 1 || version == 2 { r.u16()? & 15 } else { 0 };
        let elsewhere = r.u16()? != 0;
        let base = sized(&mut r, base)?;
        let mut extents = Vec::new();
        for _ in 0..r.u16()? {
            sized(&mut r, index)?;
            let at = base.checked_add(sized(&mut r, offset)?).ok_or_else(|| Error::invalid("heif: bad offset"))?;
            let n = sized(&mut r, length)?;
            extents.push((at, (n > 0).then_some(n)));
        }
        if method < 2 && !elsewhere {
            all.push((id, Location { in_header: method == 1, extents }));
        }
    }
    Ok(all)
}

/// `iinf`: the items, their types and names.
fn kinds(b: &[u8]) -> Result<Vec<(u32, [u8; 4], String)>> {
    let mut r = Rd::new(b);
    let (version, _) = r.full()?;
    r.skip(if version == 0 { 2 } else { 4 })?;
    let mut all = Vec::new();
    for (tag, b, _) in boxes(r.rest()).take(MAX_ITEMS) {
        let mut r = Rd::new(b);
        let (version, _) = r.full()?;
        if &tag == b"infe" && version >= 2 {
            let id = if version == 2 { r.u16()? as u32 } else { r.u32()? };
            r.skip(2)?;
            let kind = r.tag()?;
            let name = r.rest().split(|c| *c == 0).next().unwrap_or(&[]);
            all.push((id, kind, String::from_utf8_lossy(name).into_owned()));
        }
    }
    Ok(all)
}

/// `iref`: references of one kind, such as the tiles of every grid (`dimg`).
fn references(b: &[u8], kind: &[u8; 4]) -> Result<Vec<(u32, Vec<u32>)>> {
    let mut r = Rd::new(b);
    let (version, _) = r.full()?;
    let mut all = Vec::new();
    for (tag, b, _) in boxes(r.rest()).take(MAX_ITEMS) {
        if &tag != kind {
            continue;
        }
        let mut r = Rd::new(b);
        let mut id = || if version == 0 { r.u16().map(u32::from) } else { r.u32() };
        let from = id()?;
        let count = id()? >> if version == 0 { 0 } else { 16 };
        // (the count has 16 bits in both versions)
        let mut r = Rd::new(&b[if version == 0 { 4 } else { 6 }..]);
        let to = (0..count).map(|_| if version == 0 { r.u16().map(u32::from) } else { r.u32() }).collect::<Result<_>>();
        all.push((from, to?));
    }
    Ok(all)
}

/// `ipma`: which properties belong to an item, in their order.
fn associations(b: &[u8], all: &mut Vec<(u32, Vec<usize>)>) -> Result<()> {
    let mut r = Rd::new(b);
    let (version, flags) = r.full()?;
    for _ in 0..(r.u32()? as usize).min(MAX_ITEMS) {
        let id = if version < 1 { r.u16()? as u32 } else { r.u32()? };
        let count = r.u8()?;
        let mut list = Vec::with_capacity(count as usize);
        for _ in 0..count {
            list.push(if flags & 1 != 0 { r.u16()? & 0x7fff } else { (r.u8()? & 0x7f) as u16 } as usize);
        }
        all.push((id, list));
    }
    Ok(())
}

/// `irot`: quarter turns to the left, after what the properties before it said.
fn turned(o: Orientation, quarters: u8) -> Orientation {
    // an orientation is a turn, then a reflection left to right: a turn behind the reflection
    // is the opposite one in front of it
    let d = 90.0 * (quarters & 3) as f64;
    Orientation::new(if o.mirrored { o.degrees + d } else { o.degrees - d }, o.mirrored)
}

/// `imir`: top and bottom change places (0), or left and right do (1).
fn mirrored(o: Orientation, axis: u8) -> Orientation {
    Orientation::new(o.degrees + if axis & 1 == 0 { 180.0 } else { 0.0 }, !o.mirrored)
}

/// `clap`: a rectangle of whole samples, as offsets from the edges.
fn clean_aperture(b: &[u8], width: usize, height: usize) -> Option<[usize; 4]> {
    let mut r = Rd::new(b);
    let mut v = [0i64; 8];
    for v in &mut v {
        *v = r.i32().ok()? as i64;
    }
    if v[1] <= 0 || v[3] <= 0 || v[5] <= 0 || v[7] <= 0 {
        return None;
    }
    let edges = |size: usize, n: i64, d: i64, off_n: i64, off_d: i64| {
        let want = n / d;
        // the centre of the rectangle, from that of the picture; in halves of a sample
        let first = (size as i64 - want) as i128 * off_d as i128 + 2 * off_n as i128;
        let first = first.div_euclid(2 * off_d as i128);
        let last = size as i128 - want as i128 - first;
        (want > 0 && first >= 0 && last >= 0).then_some((first as usize, last as usize))
    };
    let (left, right) = edges(width, v[0], v[1], v[4], v[5])?;
    let (top, bottom) = edges(height, v[2], v[3], v[6], v[7])?;
    Some([top, bottom, left, right])
}

/// Is this `meta` box the description of still pictures?
pub(crate) fn is_pictures(meta: &[u8]) -> bool {
    meta.get(4..).and_then(|m| find(m, b"hdlr")).is_some_and(|h| h.get(8..12) == Some(b"pict"))
}

/// The pictures that a `meta` box at the top level of a file describes. `read` gets the
/// contents of an item from the file.
pub(crate) fn parse(meta: &[u8], mut read: impl FnMut(&[(u64, Option<u64>)]) -> Result<Vec<u8>>) -> Result<Pictures> {
    let meta = meta.get(4..).ok_or_else(|| Error::invalid("heif: truncated header"))?;
    let need = |tag: &[u8; 4]| {
        find(meta, tag).ok_or_else(|| Error::invalid(format!("heif: no {} box", String::from_utf8_lossy(tag))))
    };
    let primary = match find(meta, b"pitm") {
        Some(b) => {
            let mut r = Rd::new(b);
            let (version, _) = r.full()?;
            Some(if version == 0 { r.u16()? as u32 } else { r.u32()? })
        }
        None => None,
    };
    let kinds = kinds(need(b"iinf")?)?;
    let mut places = locations(need(b"iloc")?)?;
    let iref = |kind| find(meta, b"iref").map_or(Ok(Vec::new()), |b| references(b, kind));
    let (tiles, about) = (iref(b"dimg")?, iref(b"cdsc")?);
    let idat = find(meta, b"idat").unwrap_or(&[]);
    let iprp = need(b"iprp")?;
    let props: Vec<([u8; 4], &[u8])> =
        find(iprp, b"ipco").map_or(Vec::new(), |b| boxes(b).map(|(t, b, _)| (t, b)).collect());
    let mut links = Vec::new();
    for (_, b, _) in boxes(iprp).filter(|(t, _, _)| t == b"ipma") {
        associations(b, &mut links)?;
    }

    // (contents of a grid's item, to be read once all pictures are known)
    let mut plans: Vec<(Item, Vec<u32>)> = Vec::new();
    let mut items: Vec<Item> = Vec::new();
    let exif: Vec<u32> = kinds.iter().filter(|k| &k.1 == b"Exif").map(|k| k.0).collect();
    // (metadata that cannot be read is no reason to refuse the picture)
    let exif: Vec<(u32, usize)> = exif
        .into_iter()
        .filter_map(|id| {
            let place = &places.iter().find(|p| p.0 == id)?.1;
            let b = if place.in_header { return None } else { read(&place.extents).ok()? };
            // the place of the TIFF header, counted from behind this number
            let skip = Rd::new(&b).u32().ok()? as usize;
            Some((id, b.len().checked_sub(4)?.checked_sub(skip)?))
        })
        .collect();
    for (id, kind, name) in kinds {
        let grid = &kind == b"grid";
        if !grid && !matches!(&kind, b"hvc1" | b"av01" | b"avc1" | b"jpeg") {
            continue;
        }
        let Some(at) = places.iter().position(|p| p.0 == id) else { continue };
        let place = places.swap_remove(at).1;
        let mut item = Item {
            id,
            kind,
            width: 0,
            height: 0,
            config: None,
            colr: None,
            sar: None,
            orientation: Orientation::new(0.0, false),
            crop: [0; 4],
            extents: Vec::new(),
            inline: None,
            primary: primary == Some(id),
            tile: tiles.iter().any(|(_, t)| t.contains(&id)),
            name,
            attached: Attached::default(),
        };
        if let Some(e) = exif.iter().find(|e| about.iter().any(|(from, to)| *from == e.0 && to.contains(&id))) {
            item.attached.exif = e.1;
        }
        let own = links.iter().filter(|l| l.0 == id).flat_map(|l| &l.1);
        for (tag, b) in own.filter_map(|&n| props.get(n.checked_sub(1)?)) {
            let mut r = Rd::new(b);
            match tag {
                b"ispe" => {
                    r.full()?;
                    (item.width, item.height) = (r.u32()? as usize, r.u32()? as usize);
                }
                b"hvcC" | b"av1C" | b"avcC" => item.config = Some((*tag, b.to_vec())),
                // (an ICC profile may stand next to the numbers, which count)
                b"colr" if b.starts_with(b"nclx") => item.colr = Some(b.to_vec()),
                b"colr" if b.starts_with(b"prof") || b.starts_with(b"rICC") => item.attached.icc = b.len() - 4,
                b"clli" => item.attached.light = Some((r.u16()?, r.u16()?)),
                b"pasp" => item.sar = Some((r.u32()?, r.u32()?)),
                b"clap" => {
                    if let Some(c) = clean_aperture(b, item.width, item.height) {
                        item.crop = c;
                    }
                }
                b"irot" => item.orientation = turned(item.orientation, r.u8()?),
                b"imir" => item.orientation = mirrored(item.orientation, r.u8()?),
                _ => {}
            }
        }
        if place.in_header {
            let mut data = Vec::new();
            for (at, n) in place.extents {
                let rest = idat.get(at as usize..).ok_or_else(|| Error::invalid("heif: item outside of idat"))?;
                let n = n.map_or(rest.len(), |n| n.min(usize::MAX as u64) as usize);
                data.extend(rest.get(..n).ok_or_else(|| Error::invalid("heif: item outside of idat"))?);
            }
            item.inline = Some(data);
        } else {
            item.extents = place.extents;
        }
        if grid {
            let parts = tiles.iter().find(|t| t.0 == id).map(|t| t.1.clone()).unwrap_or_default();
            plans.push((item, parts));
        } else {
            items.push(item);
        }
    }

    let mut grids = Vec::new();
    for (item, parts) in plans {
        let b = match item.inline {
            Some(b) => b,
            None => read(&item.extents)?,
        };
        let mut r = Rd::new(&b);
        r.skip(1)?;
        let wide = r.u8()? & 1 != 0;
        let (rows, columns) = (r.u8()? as usize + 1, r.u8()? as usize + 1);
        let mut size = || if wide { r.u32().map(|v| v as usize) } else { r.u16().map(usize::from) };
        let (width, height) = (size()?, size()?);
        if parts.len() != rows * columns {
            return Err(Error::invalid(format!("heif: a grid of {rows}x{columns} with {} tiles", parts.len())));
        }
        let mut grid = TileGrid {
            id: item.id as u64,
            width,
            height,
            coded_width: 0,
            coded_height: 0,
            tiles: Vec::with_capacity(parts.len()),
            default: item.primary,
            orientation: item.orientation,
            crop: item.crop,
            attached: item.attached,
        };
        let mut y = 0;
        for row in parts.chunks(columns) {
            let (mut x, mut tall) = (0usize, 0);
            for id in row {
                let s = items.iter().position(|i| i.id == *id);
                let s = s.ok_or_else(|| Error::unsupported("heif: a grid of something else than coded pictures"))?;
                grid.tiles.push((s, x, y));
                x = x.saturating_add(items[s].width);
                tall = tall.max(items[s].height);
            }
            grid.coded_width = grid.coded_width.max(x);
            y = y.saturating_add(tall);
        }
        grid.coded_height = y;
        if width == 0 || height == 0 || width > grid.coded_width || height > grid.coded_height {
            return Err(Error::invalid("heif: the tiles of a grid do not cover it"));
        }
        grids.push(grid);
    }
    Ok(Pictures { items, grids })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turns_and_reflections_in_their_order() {
        let up = Orientation::new(0.0, false);
        let is =
            |o: Orientation, degrees: f64, mirrored: bool| assert_eq!((o.degrees, o.mirrored), (degrees, mirrored));
        is(turned(up, 1), 270.0, false);
        is(mirrored(up, 0), 180.0, true);
        is(mirrored(mirrored(up, 1), 1), 0.0, false);
        // a quarter turn to the left and top against bottom, and the other way round
        is(mirrored(turned(up, 1), 0), 90.0, true);
        is(turned(mirrored(up, 0), 1), 270.0, true);
    }

    #[test]
    fn clean_apertures() {
        let clap = |v: [i32; 8]| v.iter().flat_map(|v| v.to_be_bytes()).collect::<Vec<u8>>();
        assert_eq!(clean_aperture(&clap([200, 1, 100, 1, 0, 1, 0, 1]), 400, 300), Some([100, 100, 100, 100]));
        assert_eq!(clean_aperture(&clap([399, 1, 299, 1, -1, 2, 1, 2]), 400, 300), Some([1, 0, 0, 1]));
        assert_eq!(clean_aperture(&clap([500, 1, 100, 1, 0, 1, 0, 1]), 400, 300), None);
        assert_eq!(clean_aperture(&clap([200, 0, 100, 1, 0, 1, 0, 1]), 400, 300), None);
    }
}
