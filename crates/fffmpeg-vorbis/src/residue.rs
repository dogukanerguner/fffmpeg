//! Residues (Vorbis I specification, section 8): the spectrum divided by its envelope,
//! as sums of codebook vectors in up to eight passes.
use crate::bits::Bits;
use crate::codebook::Codebook;
use fffmpeg_core::{Error, Result};

pub struct Residue {
    kind: u32,
    begin: usize,
    end: usize,
    partition: usize,
    classbook: usize,
    /// Per class, the codebook of every pass.
    books: Vec<[Option<u16>; 8]>,
    /// The classes of consecutive partitions that an entry of the class book stands
    /// for, `per_word` per entry.
    words: Vec<u8>,
    per_word: usize,
    /// Number of passes that have a book at all.
    passes: usize,
}

/// The packet has ended in the middle of the residue: what was decoded counts.
struct Ended;

/// Decode vectors of `D` numbers and add them to `out` one after the other. Without
/// `CHECK` the packet is known to be long enough for all of them.
#[inline(always)]
fn add_vectors<const D: usize, const CHECK: bool>(
    b: &mut Bits,
    book: &Codebook,
    out: &mut [f32],
) -> std::result::Result<(), Ended> {
    // (A copy whose fields can stay in registers.)
    let mut r = *b;
    let (vectors, _) = book.values.as_chunks::<D>();
    let (chunks, _) = out.as_chunks_mut::<D>();
    for o in chunks {
        let e = book.decode(&mut r);
        if CHECK && r.overrun() {
            return Err(Ended);
        }
        if let Some(v) = vectors.get(e) {
            for (o, v) in o.iter_mut().zip(v) {
                *o += *v;
            }
        }
    }
    *b = r;
    Ok(())
}

/// Any vector length, and vectors that reach over the end of `out`.
#[inline(never)]
fn add_vectors_any(b: &mut Bits, book: &Codebook, out: &mut [f32]) -> std::result::Result<(), Ended> {
    for o in out.chunks_mut(book.dims) {
        let e = book.decode(b);
        if b.overrun() {
            return Err(Ended);
        }
        for (o, v) in o.iter_mut().zip(book.values.iter().skip(e * book.dims)) {
            *o += *v;
        }
    }
    Ok(())
}

/// The numbers of a partition in order (residue types 1 and 2).
#[inline(always)]
fn add_partition(b: &mut Bits, book: &Codebook, out: &mut [f32]) -> std::result::Result<(), Ended> {
    if out.len() % book.dims != 0 {
        return add_vectors_any(b, book, out);
    }
    let long_enough = b.left() >= out.len() / book.dims * 32;
    match (book.dims, long_enough) {
        (1, true) => add_vectors::<1, false>(b, book, out),
        (2, true) => add_vectors::<2, false>(b, book, out),
        (4, true) => add_vectors::<4, false>(b, book, out),
        (8, true) => add_vectors::<8, false>(b, book, out),
        (1, false) => add_vectors::<1, true>(b, book, out),
        (2, false) => add_vectors::<2, true>(b, book, out),
        (4, false) => add_vectors::<4, true>(b, book, out),
        (8, false) => add_vectors::<8, true>(b, book, out),
        _ => add_vectors_any(b, book, out),
    }
}

/// Residue type 0: the numbers of a vector are spread over the partition.
fn add_partition_spread(b: &mut Bits, book: &Codebook, out: &mut [f32]) -> std::result::Result<(), Ended> {
    let step = out.len() / book.dims;
    for i in 0..step {
        let e = book.decode(b);
        if b.overrun() {
            return Err(Ended);
        }
        for (o, v) in out[i..].iter_mut().step_by(step).zip(book.values.iter().skip(e * book.dims).take(book.dims)) {
            *o += *v;
        }
    }
    Ok(())
}

impl Residue {
    pub fn read(b: &mut Bits, books: &[Codebook]) -> Result<Residue> {
        let bad = |what: &str| Error::invalid(format!("vorbis: residue: {what}"));
        let kind = b.get(16);
        if kind > 2 {
            return Err(bad("unknown type"));
        }
        let (begin, end) = (b.get(24) as usize, b.get(24) as usize);
        let partition = b.get(24) as usize + 1;
        let classes = b.get(6) as usize + 1;
        let classbook = b.get(8) as usize;
        if end < begin || classbook >= books.len() {
            return Err(bad("bad header"));
        }
        let cascades: Vec<u32> = (0..classes)
            .map(|_| {
                let low = b.get(3);
                low | if b.flag() { b.get(5) << 3 } else { 0 }
            })
            .collect();
        let mut class_books = vec![[None; 8]; classes];
        for (books_of, cascade) in class_books.iter_mut().zip(cascades) {
            for (pass, book) in books_of.iter_mut().enumerate() {
                if cascade >> pass & 1 != 0 {
                    let k = b.get(8) as usize;
                    if books.get(k).is_none_or(|k| k.values.is_empty()) {
                        return Err(bad("bad codebook number"));
                    }
                    *book = Some(k as u16);
                }
            }
        }
        if b.overrun() {
            return Err(bad("truncated"));
        }
        let per_word = books[classbook].dims;
        let entries = books[classbook].entries;
        if entries.checked_mul(per_word).is_none_or(|n| n > 1 << 22) {
            return Err(bad("too many classes"));
        }
        let mut words = vec![0u8; entries * per_word];
        for (e, w) in words.chunks_exact_mut(per_word).enumerate() {
            let mut rest = e;
            for c in w.iter_mut().rev() {
                *c = (rest % classes) as u8;
                rest /= classes;
            }
        }
        let passes = (0..8).rev().find(|&p| class_books.iter().any(|c| c[p].is_some())).map_or(0, |p| p + 1);
        Ok(Residue { kind, begin, end, partition, classbook, books: class_books, words, per_word, passes })
    }

    /// Decode the residues of `channels` into `out[c][..n]`, which must be zero.
    /// Channels with `silent` set have none. `class_of` and `scratch` are work space.
    #[allow(clippy::too_many_arguments)]
    pub fn decode(
        &self,
        b: &mut Bits,
        books: &[Codebook],
        n: usize,
        channels: &[usize],
        silent: &[bool],
        out: &mut [Vec<f32>],
        class_of: &mut Vec<u8>,
        scratch: &mut Vec<f32>,
    ) {
        let active: Vec<usize> = channels.iter().copied().filter(|&c| !silent[c]).collect();
        if active.is_empty() {
            return;
        }
        // (The end of the packet is not an error.)
        if self.kind != 2 {
            let _ = self.passes(b, books, n, active.len(), class_of, |b, book, j, at| {
                let part = &mut out[active[j]][at];
                if self.kind == 0 {
                    add_partition_spread(b, book, part)
                } else {
                    add_partition(b, book, part)
                }
            });
            return;
        }
        // Type 2: the channels are interleaved into one vector.
        let ch = channels.len();
        if let [c] = *channels {
            let _ = self.passes(b, books, n, 1, class_of, |b, book, _, at| add_partition(b, book, &mut out[c][at]));
            return;
        }
        scratch.clear();
        scratch.resize(n * ch, 0.0);
        let _ = self.passes(b, books, n * ch, 1, class_of, |b, book, _, at| add_partition(b, book, &mut scratch[at]));
        let from = self.begin.min(n * ch) / ch;
        let to = self.end.min(n * ch).div_ceil(ch);
        if let [l, r] = *channels {
            if let Ok([l, r]) = out.get_disjoint_mut([l, r]) {
                let (pairs, _) = scratch[from * 2..to * 2].as_chunks::<2>();
                for ((l, r), p) in l[from..to].iter_mut().zip(&mut r[from..to]).zip(pairs) {
                    (*l, *r) = (p[0], p[1]);
                }
            }
            return;
        }
        for (j, &c) in channels.iter().enumerate() {
            for (o, v) in out[c][from..to].iter_mut().zip(scratch[from * ch + j..].iter().step_by(ch)) {
                *o = *v;
            }
        }
    }

    /// Walk over the partitions of `vectors` vectors of `len` numbers in all passes;
    /// `add(reader, book, vector, range)` decodes one partition.
    #[inline(always)]
    fn passes(
        &self,
        b: &mut Bits,
        books: &[Codebook],
        len: usize,
        vectors: usize,
        class_of: &mut Vec<u8>,
        mut add: impl FnMut(&mut Bits, &Codebook, usize, std::ops::Range<usize>) -> std::result::Result<(), Ended>,
    ) -> std::result::Result<(), Ended> {
        let (begin, end) = (self.begin.min(len), self.end.min(len));
        let parts = (end - begin) / self.partition;
        // Room for the classes of the last code word, which may reach over the end.
        let row = parts.next_multiple_of(self.per_word);
        class_of.clear();
        class_of.resize(row * vectors, 0);
        for pass in 0..self.passes {
            let mut p = 0;
            while p < parts {
                if pass == 0 {
                    for j in 0..vectors {
                        let e = books[self.classbook].decode(b);
                        if b.overrun() {
                            return Err(Ended);
                        }
                        let word = &self.words[e * self.per_word..][..self.per_word];
                        class_of[j * row + p..][..self.per_word].copy_from_slice(word);
                    }
                }
                let next = (p + self.per_word).min(parts);
                for q in p..next {
                    for j in 0..vectors {
                        if let Some(k) = self.books[class_of[j * row + q] as usize][pass] {
                            let at = begin + q * self.partition;
                            add(b, &books[k as usize], j, at..at + self.partition)?;
                        }
                    }
                }
                p = next;
            }
        }
        Ok(())
    }
}
