//! Looks at the pictures ahead at half the size: where a scene ends, and how much of each block the
//! pictures coded after it will be predicted from.
//!
//! A block that others are predicted from passes its error on to them. What they take of it is
//! followed backwards through the pictures in the order of coding, as published for x264's
//! macroblock tree and used by many encoders since.
use crate::kernels::{sad, satd};
use crate::pic::{Pic, Plane};
use fffmpeg_vp9::pixel::Pixel;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

/// Samples of a block in the small picture; twice that in the real one.
const N: usize = 8;

/// A picture at half the size with 8 bits.
pub struct Small {
    plane: Plane<u8>,
    /// In blocks.
    pub cols: usize,
    pub rows: usize,
    /// What the blocks cost predicted from their surroundings.
    pub intra: Vec<u16>,
}

/// Blocks predicted from another picture: cost and vector in halves of small samples.
pub struct Match {
    pub cost: Vec<u16>,
    mv: Vec<(i16, i16)>,
}

impl Small {
    pub fn new<P: Pixel>(pic: &Pic<P>, bit_depth: u8) -> Small {
        let y = &pic.planes[0];
        let (w, h) = (y.width.div_ceil(2), y.height.div_ceil(2));
        let full = (w.next_multiple_of(N), h.next_multiple_of(N));
        let mut plane = Plane::<u8>::new(w, h, full, 32);
        for j in 0..h {
            // SAFETY: a finished picture, whose border has what is beyond the last sample.
            let (a, b) = unsafe { (y.row(0, 2 * j, 2 * w), y.row(0, 2 * j + 1, 2 * w)) };
            let shift = bit_depth - 6;
            for ((o, a), b) in plane.row_mut(j).iter_mut().zip(a.chunks_exact(2)).zip(b.chunks_exact(2)) {
                *o = ((a[0].int() + a[1].int() + b[0].int() + b[1].int() + 2) >> shift).min(255) as u8;
            }
        }
        // SAFETY: nobody else has it.
        unsafe { plane.extend() };
        let (cols, rows) = (full.0 / N, full.1 / N);
        let mut intra = vec![0; cols * rows];
        let mut pred = [0u8; N * N];
        for r in 0..rows {
            for c in 0..cols {
                let at = plane.at(c * N, r * N);
                // SAFETY: inside, with the border.
                unsafe {
                    let above = &*at.sub(plane.stride).cast::<[u8; N]>();
                    let left: [u8; N] = std::array::from_fn(|i| *at.add(i * plane.stride).sub(1));
                    let sum: u32 = above.iter().chain(&left).map(|v| *v as u32).sum();
                    pred.fill(((sum + N as u32) / (2 * N as u32)) as u8);
                    let mut best = satd(at, plane.stride, pred.as_ptr(), N, N, N);
                    for p in pred.chunks_exact_mut(N) {
                        p.copy_from_slice(above);
                    }
                    best = best.min(satd(at, plane.stride, pred.as_ptr(), N, N, N));
                    for (p, l) in pred.chunks_exact_mut(N).zip(left) {
                        p.fill(l);
                    }
                    best = best.min(satd(at, plane.stride, pred.as_ptr(), N, N, N));
                    intra[r * cols + c] = best.min(65535) as u16;
                }
            }
        }
        Small { plane, cols, rows, intra }
    }

    /// Predicts the blocks from another picture.
    pub fn search(&self, from: &Small) -> Match {
        let n = self.cols * self.rows;
        let mut m = Match { cost: vec![0; n], mv: vec![(0, 0); n] };
        let (a, b) = (&self.plane, &from.plane);
        for r in 0..self.rows {
            for c in 0..self.cols {
                let i = r * self.cols + c;
                let s = a.at(c * N, r * N);
                let to = b.at(c * N, r * N) as *const u8;
                // the border is 32 wide
                let rows = (-((r * N) as i32 + 16), ((self.rows - r) * N) as i32 + 8);
                let cols = (-((c * N) as i32 + 16), ((self.cols - c) * N) as i32 + 8);
                let has = |m: (i32, i32)| m.0 > rows.0 && m.0 < rows.1 && m.1 > cols.0 && m.1 < cols.1;
                let place = |m: (i32, i32)| to.wrapping_offset(m.0 as isize * b.stride as isize + m.1 as isize);
                // SAFETY: vectors are kept where the border is.
                unsafe {
                    let cost = |m| sad(s, a.stride, place(m), b.stride, N, N) + 2 * (m != (0, 0)) as u32;
                    let whole = |i: usize| (m.mv[i].0 as i32 >> 1, m.mv[i].1 as i32 >> 1);
                    let mut now = (0, 0);
                    let mut least = cost(now);
                    let seeds = [
                        if c > 0 { whole(i - 1) } else { (0, 0) },
                        if r > 0 { whole(i - self.cols) } else { (0, 0) },
                        if r > 0 && c + 1 < self.cols { whole(i - self.cols + 1) } else { (0, 0) },
                    ];
                    for m in seeds {
                        if m != now && has(m) {
                            let v = cost(m);
                            if v < least {
                                (now, least) = (m, v);
                            }
                        }
                    }
                    let mut step = if least > 8 * (N * N) as u32 { 8 } else { 2 };
                    while step > 0 && least > 0 {
                        for _ in 0..8 {
                            let at = now;
                            for (y, x) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                                let m = (at.0 + y * step, at.1 + x * step);
                                if has(m) {
                                    let v = cost(m);
                                    if v < least {
                                        (now, least) = (m, v);
                                    }
                                }
                            }
                            if now == at {
                                break;
                            }
                        }
                        step >>= 1;
                    }
                    // halves of samples
                    let mut best = satd(s, a.stride, place(now), b.stride, N, N);
                    let mut mv = (now.0 * 2, now.1 * 2);
                    let mut buffer = [0u8; N * N];
                    if best > (N * N / 4) as u32 {
                        for (y, x) in [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)] {
                            let m = (now.0 * 2 + y, now.1 * 2 + x);
                            half(place((m.0 >> 1, m.1 >> 1)), b.stride, m, &mut buffer);
                            let v = satd(s, a.stride, buffer.as_ptr(), N, N, N);
                            if v < best {
                                (mv, best) = (m, v);
                            }
                        }
                    }
                    m.cost[i] = best.min(65535) as u16;
                    m.mv[i] = (mv.0 as i16, mv.1 as i16);
                }
            }
        }
        m
    }

    /// What the blocks cost predicted from the average of two.
    pub fn both(&self, from: [&Small; 2], by: [&Match; 2]) -> Vec<u16> {
        let mut out = vec![0; self.cols * self.rows];
        let mut p = [[0u8; N * N]; 2];
        for r in 0..self.rows {
            for c in 0..self.cols {
                let i = r * self.cols + c;
                // SAFETY: the vectors are those of the search.
                unsafe {
                    for k in 0..2 {
                        let t = &from[k].plane;
                        let m = (by[k].mv[i].0 as i32, by[k].mv[i].1 as i32);
                        let at =
                            t.at(c * N, r * N).offset((m.0 as isize >> 1) * t.stride as isize + (m.1 as isize >> 1));
                        half(at, t.stride, m, &mut p[k]);
                    }
                    let mut mean = [0u8; N * N];
                    for i in 0..N * N {
                        mean[i] = ((p[0][i] as u16 + p[1][i] as u16 + 1) >> 1) as u8;
                    }
                    let s = self.plane.at(c * N, r * N);
                    out[i] = satd(s, self.plane.stride, mean.as_ptr(), N, N, N).min(65535) as u16;
                }
            }
        }
        out
    }
}

/// A block between samples: `mv` says in which directions.
unsafe fn half(from: *const u8, stride: usize, mv: (i32, i32), to: &mut [u8; N * N]) {
    let (dy, dx) = ((mv.0 & 1) as usize * stride, (mv.1 & 1) as usize);
    for y in 0..N {
        // SAFETY: by the caller, there is one more row and column.
        unsafe {
            let at = from.add(y * stride);
            let r = [0, dx, dy, dx + dy].map(|o| *at.add(o).cast::<[u8; N]>());
            for x in 0..N {
                to[y * N + x] = ((r[0][x] as u16 + r[1][x] as u16 + r[2][x] as u16 + r[3][x] as u16 + 2) >> 2) as u8;
            }
        }
    }
}

/// Which pictures one is predicted from.
#[derive(Clone, Copy, Debug)]
pub struct Link {
    pub number: u64,
    pub from: [Option<u64>; 2],
    /// Whether it may be predicted from the average of them.
    pub both: bool,
}

/// Work for the threads that look at pictures as they come in.
type Job = Box<dyn FnOnce() -> Seen + Send>;

/// A picture at half the size, and how it follows from the one before.
struct Seen {
    number: u64,
    small: Arc<Small>,
    found: Option<Match>,
}

/// Those threads, and how many pictures they have not given back.
struct Scouts {
    jobs: Option<Sender<Job>>,
    seen: Receiver<Seen>,
    out: usize,
    threads: Vec<JoinHandle<()>>,
}

impl Scouts {
    fn new(n: usize) -> Option<Scouts> {
        let (jobs, todo) = channel::<Job>();
        let todo = Arc::new(Mutex::new(todo));
        let (done, seen) = channel();
        let threads: Vec<_> = (0..n)
            .filter_map(|_| {
                let (todo, done) = (todo.clone(), done.clone());
                let work = move || loop {
                    let job = todo.lock().unwrap_or_else(|e| e.into_inner()).recv();
                    let Ok(job) = job else { break };
                    if done.send(job()).is_err() {
                        break;
                    }
                };
                std::thread::Builder::new().name("vp9 look-ahead".into()).spawn(work).ok()
            })
            .collect();
        (!threads.is_empty()).then_some(Scouts { jobs: Some(jobs), seen, out: 0, threads })
    }
}

impl Drop for Scouts {
    fn drop(&mut self) {
        self.jobs = None;
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

/// Runs `f` for every number below `n`, on several threads; the results in order.
fn side_by_side<T: Send>(threads: usize, n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    if threads < 2 || n < 2 {
        return (0..n).map(f).collect();
    }
    let next = AtomicUsize::new(0);
    let done: Vec<Mutex<Option<T>>> = (0..n).map(|_| Mutex::new(None)).collect();
    let work = || loop {
        let i = next.fetch_add(1, Ordering::Relaxed);
        let Some(to) = done.get(i) else { break };
        let v = f(i);
        *to.lock().unwrap_or_else(|e| e.into_inner()) = Some(v);
    };
    std::thread::scope(|s| {
        for _ in 1..threads.min(n) {
            s.spawn(work);
        }
        work();
    });
    done.into_iter().filter_map(|d| d.into_inner().unwrap_or_else(|e| e.into_inner())).collect()
}

/// Remembers the pictures and the searches while they are needed.
#[derive(Default)]
pub struct Look {
    scouts: Option<Scouts>,
    /// Where the latest picture comes from, for the next to be compared with.
    last: Option<Receiver<Arc<Small>>>,
    small: HashMap<u64, Arc<Small>>,
    found: HashMap<(u64, u64), Arc<Match>>,
    /// Costs of a picture from the average of two.
    pairs: HashMap<(u64, [u64; 2]), Arc<Vec<u16>>>,
}

impl Look {
    /// The next picture, whose border is filled. With more than one thread it is looked at beside what
    /// else goes on.
    pub fn add<P: Pixel>(&mut self, number: u64, pic: Arc<Pic<P>>, bit_depth: u8, threads: usize) {
        let (to, here) = channel();
        let before = self.last.replace(here);
        // (jobs are begun in this order, so that none waits for one that waits for a thread)
        let job = move || {
            let small = Arc::new(Small::new(&pic, bit_depth));
            drop(pic);
            let _ = to.send(small.clone());
            let found = before.and_then(|b| b.recv().ok()).map(|b| small.search(&b));
            Seen { number, small, found }
        };
        if threads > 1 && self.scouts.is_none() {
            self.scouts = Scouts::new(threads);
        }
        match self.scouts.as_mut() {
            Some(Scouts { jobs: Some(jobs), out, .. }) => {
                *out += 1;
                jobs.send(Box::new(job)).expect("the look-ahead goes on");
            }
            _ => self.put(job()),
        }
    }

    fn put(&mut self, s: Seen) {
        self.small.insert(s.number, s.small);
        if let (Some(m), true) = (s.found, s.number > 0) {
            self.found.insert((s.number, s.number - 1), Arc::new(m));
        }
    }

    /// Waits until a picture that was added has been looked at.
    fn wait(&mut self, number: u64) {
        while !self.small.contains_key(&number) {
            let Some(s) = self.scouts.as_mut().filter(|s| s.out > 0) else { break };
            let seen = s.seen.recv().expect("the look-ahead goes on");
            s.out -= 1;
            self.put(seen);
        }
    }

    /// What the blocks of a picture cost by themselves.
    pub fn intra(&self, number: u64) -> Option<&[u16]> {
        self.small.get(&number).map(|s| &s.intra[..])
    }

    /// Forgets pictures.
    pub fn keep(&mut self, f: impl Fn(u64) -> bool) {
        self.small.retain(|n, _| f(*n));
        self.found.retain(|(a, b), _| f(*a) && f(*b));
        self.pairs.retain(|(a, b), _| f(*a) && f(b[0]) && f(b[1]));
    }

    fn search(&mut self, a: u64, b: u64) -> Option<Arc<Match>> {
        if let Some(m) = self.found.get(&(a, b)) {
            return Some(m.clone());
        }
        let m = Arc::new(self.small.get(&a)?.search(self.small.get(&b)?));
        self.found.insert((a, b), m.clone());
        Some(m)
    }

    /// Runs the searches that will be needed, side by side.
    pub fn prepare(&mut self, links: &[Link], threads: usize) {
        let mut todo: Vec<(u64, u64)> = Vec::new();
        for l in links {
            for r in l.from.iter().flatten() {
                let k = (l.number, *r);
                if !self.found.contains_key(&k)
                    && !todo.contains(&k)
                    && self.small.contains_key(&k.0)
                    && self.small.contains_key(r)
                {
                    todo.push(k);
                }
            }
        }
        let found = side_by_side(threads, todo.len(), |i| {
            let (a, b) = todo[i];
            Arc::new(self.small[&a].search(&self.small[&b]))
        });
        self.found.extend(todo.into_iter().zip(found));
        // and the averages of two
        let mut todo = Vec::new();
        for l in links {
            let (true, [Some(a), Some(b)]) = (l.both, l.from) else { continue };
            let k = (l.number, [a, b]);
            if self.pairs.contains_key(&k) || todo.iter().any(|t: &(_, _, _)| t.0 == k) {
                continue;
            }
            let get = |r: u64| Some((self.small.get(&r)?, self.found.get(&(l.number, r))?));
            if let (Some(s), Some(a), Some(b)) = (self.small.get(&l.number), get(a), get(b)) {
                todo.push((k, s, [a, b]));
            }
        }
        let pairs = side_by_side(threads, todo.len(), |i| {
            let (_, s, [a, b]) = &todo[i];
            Arc::new(s.both([a.0, b.0], [a.1, b.1]))
        });
        let keys: Vec<_> = todo.iter().map(|t| t.0).collect();
        self.pairs.extend(keys.into_iter().zip(pairs));
    }

    /// What a picture costs with the better of its references.
    pub fn inter_cost(&mut self, l: &Link) -> Option<f64> {
        let s = self.small.get(&l.number)?.clone();
        let mut least = s.intra.clone();
        for r in l.from.iter().flatten() {
            if let Some(m) = self.search(l.number, *r) {
                least.iter_mut().zip(&m.cost).for_each(|(a, b)| *a = (*a).min(*b));
            }
        }
        Some(least.iter().map(|v| *v as f64).sum())
    }

    /// Whether a picture begins something new: predicting it from the one before is of little use.
    pub fn is_cut(&mut self, number: u64) -> bool {
        if number == 0 {
            return true;
        }
        self.wait(number);
        let Some(m) = self.search(number, number - 1) else { return false };
        let s = &self.small[&number];
        let (mut intra, mut inter) = (0u64, 0u64);
        for (a, b) in s.intra.iter().zip(&m.cost) {
            intra += *a as u64;
            inter += (*a).min(*b) as u64;
        }
        // (noise and little detail cost the same both ways)
        inter * 100 > intra * 85 && inter > (s.intra.len() * N * N / 4) as u64
    }

    /// For pictures in the order of coding: what every block of them is worth to those after, as the
    /// logarithm (to the base 2) of (itself and others) / itself.
    pub fn worth(&mut self, links: &[Link], threads: usize) -> HashMap<u64, Vec<f32>> {
        links.iter().for_each(|l| self.wait(l.number));
        self.prepare(links, threads);
        let mut passed: HashMap<u64, Vec<f32>> = HashMap::new();
        let mut out = HashMap::new();
        for l in links.iter().rev() {
            let Some(s) = self.small.get(&l.number).cloned() else { continue };
            let n = s.cols * s.rows;
            let own = passed.remove(&l.number).unwrap_or_else(|| vec![0.0; n]);
            out.insert(
                l.number,
                own.iter().zip(&s.intra).map(|(p, i)| ((p + *i as f32 + 8.0) / (*i as f32 + 8.0)).log2()).collect(),
            );
            let found =
                l.from.map(|r| r.and_then(|r| Some((r, self.search(l.number, r)?, self.small.get(&r)?.clone()))));
            let both = match &found {
                [Some(a), Some(b)] if l.both => Some(
                    self.pairs
                        .entry((l.number, [a.0, b.0]))
                        .or_insert_with(|| Arc::new(s.both([&a.2, &b.2], [&a.1, &b.1])))
                        .clone(),
                ),
                _ => None,
            };
            for i in 0..n {
                let intra = s.intra[i] as f32;
                let cost = |k: usize| found[k].as_ref().map_or(f32::MAX, |f| f.1.cost[i] as f32);
                let (a, b) = (cost(0), cost(1));
                let two = both.as_ref().map_or(f32::MAX, |b| b[i] as f32);
                let least = a.min(b).min(two);
                if least >= intra {
                    continue;
                }
                let amount = (own[i] + intra) * (1.0 - least / intra);
                let share = if two <= a.min(b) {
                    [0.5, 0.5]
                } else if a <= b {
                    [1.0, 0.0]
                } else {
                    [0.0, 1.0]
                };
                for k in 0..2 {
                    let (Some((r, m, _)), true) = (&found[k], share[k] > 0.0) else { continue };
                    let to = passed.entry(*r).or_insert_with(|| vec![0.0; n]);
                    // to the four blocks it lies over
                    let size = 2 * N as i32;
                    let y = (i / s.cols) as i32 * size + m.mv[i].0 as i32;
                    let x = (i % s.cols) as i32 * size + m.mv[i].1 as i32;
                    let (r0, c0) = (y.div_euclid(size), x.div_euclid(size));
                    let (fy, fx) = (y.rem_euclid(size), x.rem_euclid(size));
                    for (dy, wy) in [(0, size - fy), (1, fy)] {
                        for (dx, wx) in [(0, size - fx), (1, fx)] {
                            let (r, c) = (r0 + dy, c0 + dx);
                            if wy * wx > 0 && r >= 0 && c >= 0 && r < s.rows as i32 && c < s.cols as i32 {
                                to[r as usize * s.cols + c as usize] +=
                                    amount * share[k] * (wy * wx) as f32 / (size * size) as f32;
                            }
                        }
                    }
                }
            }
        }
        out
    }
}
