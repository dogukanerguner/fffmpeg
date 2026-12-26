//! HE-AAC tests: spectral band replication and parametric stereo.
//!
//! The judge is the system `ffmpeg` (its native `aac` decoder). Two kinds of streams
//! are decoded by both and compared sample by sample:
//!
//! * what Apple's encoder produces (through ffmpeg's `aac_at`, when present): HE-AAC
//!   mono / stereo / 5.1 and HE-AAC v2;
//! * streams built here: AAC-LC frames of our encoder with SBR extension payloads
//!   written by [`SbrGen`], a generator of random but valid SBR and PS data. It uses
//!   the parts of the syntax an encoder rarely or never picks (every frame class, all
//!   frequency scales, coupling, sinusoids, 34 band PS, IPD / OPD, header changes).

use super::*;
use crate::decoder::{stream_info, StreamInfo, ToolStats};
use crate::sbr::{test_tables, FreqTables};
use crate::sbr_tables::*;

// ------------------------------------------------------------------ bit writer

#[derive(Default, Clone)]
struct Bits(Vec<bool>);

impl Bits {
    fn put(&mut self, n: u32, v: u32) {
        for i in (0..n).rev() {
            self.0.push(v >> i & 1 != 0);
        }
    }
    fn code(&mut self, book: &[(u32, u8)], symbol: i32) {
        let (code, len) = book[symbol as usize];
        self.put(len as u32, code);
    }
    fn len(&self) -> usize {
        self.0.len()
    }
    fn extend(&mut self, other: &Bits) {
        self.0.extend_from_slice(&other.0);
    }
    fn pad_to(&mut self, len: usize) {
        assert!(self.0.len() <= len);
        self.0.resize(len, false);
    }
    fn from_bytes(data: &[u8]) -> Bits {
        Bits(data.iter().flat_map(|b| (0..8).rev().map(move |i| b >> i & 1 != 0)).collect())
    }
    fn bytes(&self) -> Vec<u8> {
        self.0.chunks(8).map(|c| c.iter().enumerate().fold(0u8, |a, (i, &b)| a | (b as u8) << (7 - i))).collect()
    }
}

// ------------------------------------------------------------------ SBR generator

fn lav(book: &[(u32, u8)]) -> i32 {
    (book.len() as i32 - 1) / 2
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct GenHeader {
    amp_res: u32,
    start: u32,
    stop: u32,
    xover: u32,
    /// freq_scale, alter_scale, noise_bands
    extra1: Option<(u32, u32, u32)>,
    /// limiter_bands, limiter_gains, interpol_freq, smoothing_mode
    extra2: Option<(u32, u32, u32, u32)>,
}

impl GenHeader {
    fn tables(&self, rate: u32) -> Option<FreqTables> {
        let (scale, alter, noise) = self.extra1.unwrap_or((2, 1, 2));
        let limiter = self.extra2.map_or(2, |e| e.0);
        test_tables(
            rate,
            [self.start as i8, self.stop as i8, self.xover as i8, scale as i8, alter as i8, noise as i8],
            limiter as u8,
        )
    }

    fn write(&self, w: &mut Bits) {
        w.put(1, self.amp_res);
        w.put(4, self.start);
        w.put(4, self.stop);
        w.put(3, self.xover);
        w.put(2, 0);
        w.put(1, self.extra1.is_some() as u32);
        w.put(1, self.extra2.is_some() as u32);
        if let Some((scale, alter, noise)) = self.extra1 {
            w.put(2, scale);
            w.put(1, alter);
            w.put(2, noise);
        }
        if let Some((bands, gains, interpol, smoothing)) = self.extra2 {
            w.put(2, bands);
            w.put(2, gains);
            w.put(1, interpol);
            w.put(1, smoothing);
        }
    }
}

/// What the decoder remembers of a channel, mirrored.
#[derive(Clone)]
struct GenChan {
    num_env: usize,
    num_noise: usize,
    /// `[0]` is the last envelope of the previous frame.
    freq_res: [u8; 6],
    amp_res: bool,
    env: [[i32; 48]; 6],
    noise: [[i32; 5]; 3],
    /// Stop border of the previous frame.
    trail: i32,
}

/// What kinds of frames a generator makes.
#[derive(Clone, Copy)]
struct GenStyle {
    /// Send a header every this many frames; the first one in frame `first_header`.
    header_period: usize,
    first_header: usize,
    /// Switch to a new random header every this many frames (0 = never).
    change_period: usize,
    crc: bool,
    ps: bool,
    /// Only parametric stereo with 10 / 20 bands and no phase parameters.
    ps_baseline: bool,
}

struct SbrGen {
    rng: Lcg,
    /// Output rate (twice the core rate).
    rate: u32,
    style: GenStyle,
    hdr: GenHeader,
    tabs: FreqTables,
    ch: [GenChan; 2],
    ps: PsGen,
    frame: usize,
    /// Frames written per class, envelopes with sinusoids, coupled frames.
    classes: [usize; 4],
    coupled: usize,
    harmonics: usize,
}

const CEIL_LOG2: [u32; 6] = [0, 1, 2, 2, 3, 3];

impl SbrGen {
    fn new(seed: u32, rate: u32, style: GenStyle) -> SbrGen {
        let mut rng = Lcg(seed);
        let (hdr, tabs) = Self::random_header(&mut rng, rate);
        let chan = GenChan {
            num_env: 0,
            num_noise: 0,
            freq_res: [0; 6],
            amp_res: false,
            env: [[0; 48]; 6],
            noise: [[0; 5]; 3],
            trail: 16,
        };
        SbrGen {
            rng,
            rate,
            style,
            hdr,
            tabs,
            ch: [chan.clone(), chan],
            ps: PsGen::default(),
            frame: 0,
            classes: [0; 4],
            coupled: 0,
            harmonics: 0,
        }
    }

    fn random_header(rng: &mut Lcg, rate: u32) -> (GenHeader, FreqTables) {
        loop {
            let hdr = GenHeader {
                amp_res: rng.next() % 2,
                start: rng.next() % 16,
                stop: rng.next() % 16,
                xover: rng.next() % 4,
                extra1: (rng.next() % 4 != 0).then(|| (rng.next() % 4, rng.next() % 2, rng.next() % 4)),
                extra2: (rng.next() % 4 != 0).then(|| (rng.next() % 4, rng.next() % 4, rng.next() % 2, rng.next() % 2)),
            };
            if let Some(tabs) = hdr.tables(rate) {
                // a high band worth the name
                if tabs.m >= 6 && tabs.n[0] >= 2 {
                    return (hdr, tabs);
                }
            }
        }
    }

    fn r(&mut self, n: u32) -> u32 {
        self.rng.next() % n
    }

    /// sbr_grid() of channel `c`.
    fn grid(&mut self, w: &mut Bits, c: usize) {
        let lead = self.ch[c].trail - 16;
        let amp_res_header = self.hdr.amp_res != 0;
        let prev_last = self.ch[c].freq_res[self.ch[c].num_env];
        loop {
            let class = if lead == 0 { self.r(4) } else { 2 + self.r(2) };
            let mut b = Bits::default();
            b.put(2, class);
            let mut t = [0i32; 6];
            let mut res = [0u8; 6];
            let num_env;
            let mut amp_res = amp_res_header;
            match class {
                0 => {
                    let idx = self.r(3);
                    num_env = 1usize << idx;
                    b.put(2, idx);
                    let r = self.r(2) as u8;
                    b.put(1, r as u32);
                    for e in 1..=num_env {
                        res[e] = r;
                        t[e] = (16 * e / num_env) as i32;
                    }
                    if num_env == 1 {
                        amp_res = false;
                    }
                }
                1 => {
                    let a = self.r(4);
                    let rels: Vec<u32> = (0..self.r(4)).map(|_| self.r(4)).collect();
                    num_env = rels.len() + 1;
                    b.put(2, a);
                    b.put(2, rels.len() as u32);
                    t[num_env] = 16 + a as i32;
                    for (i, &rel) in rels.iter().enumerate() {
                        b.put(2, rel);
                        t[num_env - 1 - i] = t[num_env - i] - 2 * rel as i32 - 2;
                    }
                    let bits = CEIL_LOG2[num_env];
                    b.put(bits, self.r((num_env as u32 + 2).min(1 << bits)));
                    for i in 0..num_env {
                        res[num_env - i] = self.r(2) as u8;
                        b.put(1, res[num_env - i] as u32);
                    }
                }
                2 => {
                    let rels: Vec<u32> = (0..self.r(4)).map(|_| self.r(4)).collect();
                    num_env = rels.len() + 1;
                    b.put(2, lead as u32);
                    b.put(2, rels.len() as u32);
                    t[0] = lead;
                    t[num_env] = 16;
                    for (i, &rel) in rels.iter().enumerate() {
                        b.put(2, rel);
                        t[i + 1] = t[i] + 2 * rel as i32 + 2;
                    }
                    let bits = CEIL_LOG2[num_env];
                    b.put(bits, self.r((num_env as u32 + 2).min(1 << bits)));
                    for e in 1..=num_env {
                        res[e] = self.r(2) as u8;
                        b.put(1, res[e] as u32);
                    }
                }
                _ => {
                    let a = self.r(4);
                    let leads: Vec<u32> = (0..self.r(4)).map(|_| self.r(4)).collect();
                    let trails: Vec<u32> = (0..self.r(4)).map(|_| self.r(4)).collect();
                    num_env = leads.len() + trails.len() + 1;
                    if num_env > 5 {
                        continue;
                    }
                    b.put(2, lead as u32);
                    b.put(2, a);
                    b.put(2, leads.len() as u32);
                    b.put(2, trails.len() as u32);
                    t[0] = lead;
                    t[num_env] = 16 + a as i32;
                    for (i, &rel) in leads.iter().enumerate() {
                        b.put(2, rel);
                        t[i + 1] = t[i] + 2 * rel as i32 + 2;
                    }
                    for (i, &rel) in trails.iter().enumerate() {
                        b.put(2, rel);
                        t[num_env - 1 - i] = t[num_env - i] - 2 * rel as i32 - 2;
                    }
                    let bits = CEIL_LOG2[num_env];
                    b.put(bits, self.r((num_env as u32 + 2).min(1 << bits)));
                    for e in 1..=num_env {
                        res[e] = self.r(2) as u8;
                        b.put(1, res[e] as u32);
                    }
                }
            }
            if (1..=num_env).any(|e| t[e - 1] >= t[e]) {
                continue;
            }
            w.extend(&b);
            self.classes[class as usize] += 1;
            let ch = &mut self.ch[c];
            res[0] = prev_last;
            ch.freq_res = res;
            ch.num_env = num_env;
            ch.num_noise = (num_env > 1) as usize + 1;
            ch.amp_res = amp_res;
            ch.trail = t[num_env];
            return;
        }
    }

    /// The grid of the second channel of a coupled pair is the first one's.
    fn copy_grid(&mut self) {
        let prev_last = self.ch[1].freq_res[self.ch[1].num_env];
        let (a, b) = self.ch.split_at_mut(1);
        let (src, dst) = (&a[0], &mut b[0]);
        dst.freq_res = src.freq_res;
        dst.freq_res[0] = prev_last;
        dst.num_env = src.num_env;
        dst.num_noise = src.num_noise;
        dst.amp_res = src.amp_res;
        dst.trail = src.trail;
    }

    /// Envelope scalefactors of channel `c`: the delta coding flags and the data.
    fn envelopes(&mut self, c: usize, balance: bool) -> (Vec<bool>, Bits) {
        let step = if balance { 2 } else { 1 };
        let amp_res = self.ch[c].amp_res;
        let (start_bits, t_book, f_book, lo, hi): (u32, &[(u32, u8)], &[(u32, u8)], i32, i32) = match (balance, amp_res)
        {
            (true, true) => (5, &T_HUFFMAN_ENV_BAL_3_0DB, &F_HUFFMAN_ENV_BAL_3_0DB, 0, 24),
            (true, false) => (6, &T_HUFFMAN_ENV_BAL_1_5DB, &F_HUFFMAN_ENV_BAL_1_5DB, 0, 48),
            (false, true) => (6, &T_HUFFMAN_ENV_3_0DB, &F_HUFFMAN_ENV_3_0DB, 6, 19),
            (false, false) => (7, &T_HUFFMAN_ENV_1_5DB, &F_HUFFMAN_ENV_1_5DB, 12, 38),
        };
        let n = self.tabs.n;
        let odd = n[1] & 1;
        let mut flags = Vec::new();
        let mut w = Bits::default();
        for i in 0..self.ch[c].num_env {
            let (res, prev_res) = (self.ch[c].freq_res[i + 1], self.ch[c].freq_res[i]);
            let bands = n[res as usize];
            let prev: Vec<i32> = (0..bands)
                .map(|j| {
                    let k = if res == prev_res {
                        j
                    } else if res != 0 {
                        (j + odd) >> 1
                    } else if j > 0 {
                        2 * j - odd
                    } else {
                        0
                    };
                    self.ch[c].env[i][k]
                })
                .collect();
            let mut cur = vec![0i32; bands];
            // time direction: small steps from the previous envelope, if they stay legal
            let mut dt = self.r(3) == 0;
            if dt {
                for j in 0..bands {
                    let d = self.r(5) as i32 - 2;
                    let v = prev[j] + step * d;
                    cur[j] = if (0..=hi.max(prev[j])).contains(&v) { v } else { prev[j] };
                    dt &= ((cur[j] - prev[j]) / step).abs() <= lav(t_book) && cur[j] <= 127;
                }
            }
            if dt {
                for j in 0..bands {
                    w.code(t_book, (cur[j] - prev[j]) / step + lav(t_book));
                }
            } else {
                let start = lo / step + self.r(((hi - lo) / step + 1) as u32) as i32;
                assert!(start < 1 << start_bits);
                cur[0] = start * step;
                w.put(start_bits, start as u32);
                for j in 1..bands {
                    let d = self.r(9) as i32 - 4;
                    let v = cur[j - 1] + step * d;
                    cur[j] = if (lo..=hi).contains(&v) { v } else { cur[j - 1] };
                    w.code(f_book, (cur[j] - cur[j - 1]) / step + lav(f_book));
                }
            }
            flags.push(dt);
            self.ch[c].env[i + 1][..bands].copy_from_slice(&cur);
        }
        let last = self.ch[c].num_env;
        self.ch[c].env[0] = self.ch[c].env[last];
        (flags, w)
    }

    /// Noise floor scalefactors of channel `c`.
    fn noise(&mut self, c: usize, balance: bool) -> (Vec<bool>, Bits) {
        let step = if balance { 2 } else { 1 };
        let (t_book, f_book, hi): (&[(u32, u8)], &[(u32, u8)], i32) = if balance {
            (&T_HUFFMAN_NOISE_BAL_3_0DB, &F_HUFFMAN_ENV_BAL_3_0DB, 24)
        } else {
            (&T_HUFFMAN_NOISE_3_0DB, &F_HUFFMAN_ENV_3_0DB, 30)
        };
        let n_q = self.tabs.n_q;
        let mut flags = Vec::new();
        let mut w = Bits::default();
        for i in 0..self.ch[c].num_noise {
            let prev = self.ch[c].noise[i];
            let mut cur = [0i32; 5];
            let mut dt = self.r(3) == 0;
            if dt {
                for j in 0..n_q {
                    let v = prev[j] + step * (self.r(5) as i32 - 2);
                    cur[j] = if (0..=hi).contains(&v) { v } else { prev[j] };
                    dt &= ((cur[j] - prev[j]) / step).abs() <= lav(t_book) && (0..=30).contains(&cur[j]);
                }
            }
            if dt {
                for j in 0..n_q {
                    w.code(t_book, (cur[j] - prev[j]) / step + lav(t_book));
                }
            } else {
                let start = self.r((hi / step + 1) as u32) as i32;
                cur = [0; 5];
                cur[0] = start * step;
                w.put(5, start as u32);
                for j in 1..n_q {
                    let v = cur[j - 1] + step * (self.r(7) as i32 - 3);
                    cur[j] = if (0..=hi).contains(&v) { v } else { cur[j - 1] };
                    w.code(f_book, (cur[j] - cur[j - 1]) / step + lav(f_book));
                }
            }
            flags.push(dt);
            self.ch[c].noise[i + 1][..n_q].copy_from_slice(&cur[..n_q]);
        }
        let last = self.ch[c].num_noise;
        self.ch[c].noise[0] = self.ch[c].noise[last];
        (flags, w)
    }

    fn invf(&mut self, w: &mut Bits) {
        for _ in 0..self.tabs.n_q {
            let v = self.r(4);
            w.put(2, v);
        }
    }

    fn harmonics(&mut self, w: &mut Bits) {
        let on = self.r(4) == 0;
        w.put(1, on as u32);
        if on {
            self.harmonics += 1;
            for _ in 0..self.tabs.n[1] {
                let v = (self.r(6) == 0) as u32;
                w.put(1, v);
            }
        }
    }

    fn flags(w: &mut Bits, flags: &[bool]) {
        for &f in flags {
            w.put(1, f as u32);
        }
    }

    /// One sbr_extension_data() payload for a single channel (`pair` = false) or a
    /// channel pair element. Returns the extension type and the bits after it.
    fn payload(&mut self, pair: bool) -> (u32, Bits) {
        let mut w = Bits::default();
        let style = self.style;
        if style.crc {
            let v = self.r(1024);
            w.put(10, v);
        }
        let frame = self.frame;
        self.frame += 1;
        let mut header = frame >= style.first_header && (frame - style.first_header) % style.header_period == 0;
        if style.change_period > 0 && frame > style.first_header && frame % style.change_period == 0 {
            (self.hdr, self.tabs) = Self::random_header(&mut self.rng, self.rate);
            header = true;
        }
        w.put(1, header as u32);
        if header {
            self.hdr.write(&mut w);
        }
        if frame < style.first_header {
            // no header yet: the decoder skips whatever follows
            return (if style.crc { 0xe } else { 0xd }, w);
        }
        // bs_data_extra and its reserved bits
        let extra = self.r(8) == 0;
        w.put(1, extra as u32);
        if extra {
            w.put(if pair { 8 } else { 4 }, 0);
        }
        if !pair {
            self.grid(&mut w, 0);
            let (env_flags, env) = self.envelopes(0, false);
            let (noise_flags, noise) = self.noise(0, false);
            Self::flags(&mut w, &env_flags);
            Self::flags(&mut w, &noise_flags);
            self.invf(&mut w);
            w.extend(&env);
            w.extend(&noise);
            self.harmonics(&mut w);
            // extended data: parametric stereo
            let ps = style.ps && self.r(8) != 0;
            w.put(1, ps as u32);
            if ps {
                let mut ext = Bits::default();
                ext.put(2, 2); // EXTENSION_ID_PS
                let data = self.ps.frame(&mut self.rng, style.ps_baseline);
                ext.extend(&data);
                let count = ext.len().div_ceil(8);
                if count < 15 {
                    w.put(4, count as u32);
                } else {
                    w.put(4, 15);
                    w.put(8, (count - 15) as u32);
                }
                ext.pad_to(count * 8);
                w.extend(&ext);
            }
        } else {
            // a coupled pair shares one grid, which has to continue both channels' last frames
            let coupling = self.r(2) == 0 && self.ch[0].trail == self.ch[1].trail;
            w.put(1, coupling as u32);
            self.coupled += coupling as usize;
            if coupling {
                self.grid(&mut w, 0);
                self.copy_grid();
                let (env_flags0, env0) = self.envelopes(0, false);
                let (noise_flags0, noise0) = self.noise(0, false);
                let (env_flags1, env1) = self.envelopes(1, true);
                let (noise_flags1, noise1) = self.noise(1, true);
                Self::flags(&mut w, &env_flags0);
                Self::flags(&mut w, &noise_flags0);
                Self::flags(&mut w, &env_flags1);
                Self::flags(&mut w, &noise_flags1);
                self.invf(&mut w);
                w.extend(&env0);
                w.extend(&noise0);
                w.extend(&env1);
                w.extend(&noise1);
            } else {
                self.grid(&mut w, 0);
                self.grid(&mut w, 1);
                let (env_flags0, env0) = self.envelopes(0, false);
                let (noise_flags0, noise0) = self.noise(0, false);
                let (env_flags1, env1) = self.envelopes(1, false);
                let (noise_flags1, noise1) = self.noise(1, false);
                Self::flags(&mut w, &env_flags0);
                Self::flags(&mut w, &noise_flags0);
                Self::flags(&mut w, &env_flags1);
                Self::flags(&mut w, &noise_flags1);
                self.invf(&mut w);
                self.invf(&mut w);
                w.extend(&env0);
                w.extend(&env1);
                w.extend(&noise0);
                w.extend(&noise1);
            }
            self.harmonics(&mut w);
            self.harmonics(&mut w);
            w.put(1, 0); // no extended data
        }
        (if style.crc { 0xe } else { 0xd }, w)
    }
}

// ------------------------------------------------------------------ PS generator

/// Writer of ps_data() that mirrors what the decoder keeps between frames.
struct PsGen {
    started: bool,
    enable_iid: bool,
    iid_mode: usize,
    enable_icc: bool,
    icc_mode: usize,
    enable_ext: bool,
    enable_ipdopd: bool,
    nr_iid: usize,
    nr_icc: usize,
    nr_ipdopd: usize,
    num_env: usize,
    iid: [[i32; 34]; 5],
    icc: [[i32; 34]; 5],
    ipd: [[i32; 34]; 5],
    opd: [[i32; 34]; 5],
    frames_34: usize,
    frames_ipdopd: usize,
    frames: usize,
}

impl Default for PsGen {
    fn default() -> PsGen {
        PsGen {
            started: false,
            enable_iid: false,
            iid_mode: 0,
            enable_icc: false,
            icc_mode: 0,
            enable_ext: false,
            enable_ipdopd: false,
            nr_iid: 0,
            nr_icc: 0,
            nr_ipdopd: 0,
            num_env: 0,
            iid: [[0; 34]; 5],
            icc: [[0; 34]; 5],
            ipd: [[0; 34]; 5],
            opd: [[0; 34]; 5],
            frames_34: 0,
            frames_ipdopd: 0,
            frames: 0,
        }
    }
}

const NR_IIDICC: [usize; 6] = [10, 20, 34, 10, 20, 34];
const NR_IPDOPD: [usize; 6] = [5, 11, 17, 5, 11, 17];

impl PsGen {
    fn frame(&mut self, rng: &mut Lcg, baseline: bool) -> Bits {
        let mut w = Bits::default();
        let mut r = |n: u32| rng.next() % n;
        let header = !self.started || r(6) == 0;
        self.started = true;
        w.put(1, header as u32);
        if header {
            let modes = if baseline { 2 } else { 3 };
            self.enable_iid = r(8) != 0;
            w.put(1, self.enable_iid as u32);
            if self.enable_iid {
                self.iid_mode = (r(modes) + 3 * r(2)) as usize;
                w.put(3, self.iid_mode as u32);
                self.nr_iid = NR_IIDICC[self.iid_mode];
                self.nr_ipdopd = NR_IPDOPD[self.iid_mode];
            }
            self.enable_icc = r(8) != 0;
            w.put(1, self.enable_icc as u32);
            if self.enable_icc {
                self.icc_mode = (r(modes) + 3 * if baseline { 0 } else { r(2) }) as usize;
                w.put(3, self.icc_mode as u32);
                self.nr_icc = NR_IIDICC[self.icc_mode];
            }
            self.enable_ext = !baseline && r(2) == 0;
            w.put(1, self.enable_ext as u32);
        }
        let frame_class = r(3) == 0;
        w.put(1, frame_class as u32);
        let num_env_old = self.num_env;
        let idx = r(4) as usize;
        w.put(2, idx as u32);
        let mut num_env = [[0, 1, 2, 4], [1, 2, 3, 4]][frame_class as usize][idx];
        let mut last_border = 31;
        if frame_class {
            // strictly rising borders
            let mut borders: Vec<u32> = Vec::new();
            while borders.len() < num_env {
                let b = r(32);
                if !borders.contains(&b) {
                    borders.push(b);
                }
            }
            borders.sort_unstable();
            for &b in &borders {
                w.put(5, b);
            }
            last_border = *borders.last().unwrap();
        }
        let prev_env = |e: usize| if e > 0 { e - 1 } else { num_env_old.saturating_sub(1) };
        if self.enable_iid {
            let fine = self.iid_mode > 2;
            let (df, dt): (&[(u32, u8)], &[(u32, u8)]) =
                if fine { (&PS_HUFF_IID_DF_FINE, &PS_HUFF_IID_DT_FINE) } else { (&PS_HUFF_IID_DF, &PS_HUFF_IID_DT) };
            for e in 0..num_env {
                let time = r(3) == 0;
                w.put(1, time as u32);
                let prev = self.iid[prev_env(e)];
                let mut last = 0;
                for b in 0..self.nr_iid {
                    // values that are legal with both quantisers
                    let v = (if time { prev[b] } else { last } + r(5) as i32 - 2).clamp(-7, 7);
                    let book = if time { dt } else { df };
                    w.code(book, v - if time { prev[b] } else { last } + lav(book));
                    last = v;
                    self.iid[e][b] = v;
                }
            }
        } else {
            self.iid = [[0; 34]; 5];
        }
        if self.enable_icc {
            for e in 0..num_env {
                let time = r(3) == 0;
                w.put(1, time as u32);
                let prev = self.icc[prev_env(e)];
                let mut last = 0;
                for b in 0..self.nr_icc {
                    let v = (if time { prev[b] } else { last } + r(5) as i32 - 2).clamp(0, 7);
                    let book: &[(u32, u8)] = if time { &PS_HUFF_ICC_DT } else { &PS_HUFF_ICC_DF };
                    w.code(book, v - if time { prev[b] } else { last } + lav(book));
                    last = v;
                    self.icc[e][b] = v;
                }
            }
        } else {
            self.icc = [[0; 34]; 5];
        }
        if self.enable_ext {
            let mut ext = Bits::default();
            ext.put(2, 0); // ps_extension_id
            self.enable_ipdopd = r(4) != 0;
            ext.put(1, self.enable_ipdopd as u32);
            if self.enable_ipdopd {
                for e in 0..num_env {
                    for opd in [false, true] {
                        let time = r(3) == 0;
                        ext.put(1, time as u32);
                        let par = if opd { &mut self.opd } else { &mut self.ipd };
                        let prev = par[prev_env(e)];
                        let mut last = 0;
                        for b in 0..self.nr_ipdopd {
                            let v = r(8) as i32;
                            let from = if time { prev[b] } else { last };
                            let book: &[(u32, u8)] = match (opd, time) {
                                (false, false) => &PS_HUFF_IPD_DF,
                                (false, true) => &PS_HUFF_IPD_DT,
                                (true, false) => &PS_HUFF_OPD_DF,
                                (true, true) => &PS_HUFF_OPD_DT,
                            };
                            ext.code(book, (v - from) & 7);
                            last = v;
                            par[e][b] = v;
                        }
                    }
                }
            }
            ext.put(1, 0); // reserved_ps
            let count = ext.len().div_ceil(8);
            if count < 15 {
                w.put(4, count as u32);
            } else {
                w.put(4, 15);
                w.put(8, (count - 15) as u32);
            }
            ext.pad_to(count * 8);
            w.extend(&ext);
        }
        // the decoder appends an envelope when the last one stops before the frame does
        if num_env == 0 || last_border < 31 {
            let source = if num_env > 0 { num_env as i32 - 1 } else { num_env_old as i32 - 1 };
            if source >= 0 && source as usize != num_env {
                let source = source as usize;
                if self.enable_iid {
                    self.iid[num_env] = self.iid[source];
                }
                if self.enable_icc {
                    self.icc[num_env] = self.icc[source];
                }
                if self.enable_ipdopd {
                    self.ipd[num_env] = self.ipd[source];
                    self.opd[num_env] = self.opd[source];
                }
            }
            num_env += 1;
        }
        self.num_env = num_env;
        if !self.enable_ipdopd {
            self.ipd = [[0; 34]; 5];
            self.opd = [[0; 34]; 5];
        }
        self.frames += 1;
        self.frames_34 += ((self.enable_iid && self.nr_iid == 34) || (self.enable_icc && self.nr_icc == 34)) as usize;
        self.frames_ipdopd += self.enable_ipdopd as usize;
        w
    }
}

// ------------------------------------------------------------------ stream building

/// Insert a fill element with the extension payload `(type, bits)` before the END
/// element of a raw_data_block.
fn append_fill(frame: &[u8], payload: &(u32, Bits)) -> Vec<u8> {
    let mut bits = Bits::from_bytes(frame);
    // END is three ones followed by zero padding: it ends at the last set bit
    let last = bits.0.iter().rposition(|&b| b).expect("an END element");
    assert!(bits.0[last - 2..=last].iter().all(|&b| b));
    bits.0.truncate(last - 2);
    let count = (4 + payload.1.len()).div_ceil(8);
    assert!(count <= 269, "payload too large for one fill element");
    bits.put(3, 6); // ID_FIL
    if count < 15 {
        bits.put(4, count as u32);
    } else {
        bits.put(4, 15);
        bits.put(8, (count - 14) as u32);
    }
    let end = bits.len() + count * 8;
    bits.put(4, payload.0);
    bits.extend(&payload.1);
    bits.pad_to(end);
    bits.put(3, 7); // ID_END
    bits.bytes()
}

/// An HE-AAC stream: AAC-LC frames of our encoder at `core_rate` with generated SBR
/// payloads, as ADTS frames.
fn synthetic_stream(seed: u32, core_rate: u32, ch: usize, frames: usize, style: GenStyle) -> (Vec<Vec<u8>>, SbrGen) {
    let secs = frames as f32 * 1024.0 / core_rate as f32;
    let x = mix(
        &mix(&tone_signal(core_rate, secs, ch), &noise_signal(core_rate, secs, ch, seed), 0.25),
        &click_signal(core_rate, secs, ch),
        0.5,
    );
    let e = encode(&x, core_rate, 24_000 * ch as u64);
    let mut gen = SbrGen::new(seed, 2 * core_rate, style);
    let out = e
        .frames()
        .iter()
        .map(|f| {
            let raw = append_fill(f, &gen.payload(ch == 2));
            let mut adts = adts_header(core_rate, ch as u8, raw.len()).unwrap().to_vec();
            adts.extend_from_slice(&raw);
            adts
        })
        .collect();
    (out, gen)
}

/// Decode ADTS frames (or raw frames with `asc`) with the sequential decoder.
fn decode_he(asc: &[u8], frames: &[Vec<u8>], opts: &Options) -> (Vec<Vec<f32>>, u32, ToolStats, usize) {
    let mut params = CodecParameters::new(CodecId::Aac);
    params.extradata = asc.to_vec();
    let mut dec = AacDecoder::new(&params, opts).unwrap();
    let mut out: Vec<Vec<f32>> = Vec::new();
    let mut rate = 0;
    let mut errors = 0;
    for f in frames {
        errors += dec.send_packet(&Packet::new(0, f.clone())).is_err() as usize;
        while let Ok(Frame::Audio(a)) = dec.receive_frame() {
            rate = a.sample_rate;
            let AudioData::F32(p) = a.data else { panic!("not f32") };
            if out.is_empty() {
                out = vec![Vec::new(); p.len()];
            }
            assert_eq!(out.len(), p.len(), "channel count changed");
            for (o, c) in out.iter_mut().zip(&p) {
                o.extend_from_slice(c);
            }
        }
    }
    (out, rate, dec.stats, errors)
}

/// Decode an ADTS file with ffmpeg's native decoder; the channel count and rate are
/// taken from what it reports.
fn ffmpeg_decode_he(ffmpeg: &PathBuf, file: &PathBuf) -> (Vec<Vec<f32>>, u32, String) {
    let wav = file.with_extension("ref.wav");
    let out = Command::new(ffmpeg)
        .args(["-hide_banner", "-v", "warning", "-y", "-c:a", "aac", "-i"])
        .arg(file)
        .args(["-c:a", "pcm_f32le"])
        .arg(&wav)
        .output()
        .unwrap();
    let log = String::from_utf8_lossy(&out.stderr).to_string();
    let data = std::fs::read(&wav).unwrap_or_default();
    assert!(data.len() > 44 && &data[..4] == b"RIFF", "ffmpeg produced no output: {log}");
    // walk the chunks
    let (mut ch, mut rate, mut pcm) = (0usize, 0u32, Vec::new());
    let mut off = 12;
    while off + 8 <= data.len() {
        let size = u32::from_le_bytes(data[off + 4..off + 8].try_into().unwrap()) as usize;
        let body = &data[off + 8..(off + 8 + size).min(data.len())];
        match &data[off..off + 4] {
            b"fmt " => {
                ch = u16::from_le_bytes([body[2], body[3]]) as usize;
                rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
            }
            b"data" => pcm = f32le(body),
            _ => {}
        }
        off += 8 + size + (size & 1);
    }
    (deinterleave(&pcm, ch), rate, log)
}

/// Agreement of two decodes over all channels in dB, and the worst 2048 sample block.
fn agreement(reference: &[Vec<f32>], test: &[Vec<f32>]) -> (f64, f64) {
    let (mut s, mut e) = (0.0f64, 0.0f64);
    let mut worst = f64::MAX;
    for (r, t) in reference.iter().zip(test) {
        for (x, y) in r.chunks(2048).zip(t.chunks(2048)) {
            let bs: f64 = x.iter().map(|v| (*v as f64).powi(2)).sum();
            let be: f64 = x.iter().zip(y).map(|(p, q)| (*p as f64 - *q as f64).powi(2)).sum();
            s += bs;
            e += be;
            if bs > 1e-6 {
                worst = worst.min(if be == 0.0 { 200.0 } else { 10.0 * (bs / be).log10() });
            }
        }
    }
    (if e == 0.0 { 200.0 } else { 10.0 * (s / e).log10() }, worst)
}

fn write_adts(dir: &TempDir, name: &str, frames: &[Vec<u8>]) -> PathBuf {
    let path = dir.path(name);
    std::fs::write(&path, frames.concat()).unwrap();
    path
}

/// Does this ffmpeg have Apple's encoder?
fn has_aac_at(ffmpeg: &PathBuf) -> bool {
    Command::new(ffmpeg)
        .args(["-hide_banner", "-encoders"])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).contains("aac_at"))
        .unwrap_or(false)
}

/// Encode interleaved f32 PCM to HE-AAC ADTS with Apple's encoder. `profile`: 4 =
/// HE-AAC, 28 = HE-AAC v2. `None` if the encoder refuses the combination.
fn encode_apple(
    ffmpeg: &PathBuf,
    dir: &TempDir,
    name: &str,
    x: &[Vec<f32>],
    rate: u32,
    profile: u32,
    bit_rate: &str,
) -> Option<PathBuf> {
    let raw = dir.path(&format!("{name}.f32"));
    std::fs::write(&raw, interleave_bytes(x)).unwrap();
    let out = dir.path(&format!("{name}.aac"));
    let st = Command::new(ffmpeg)
        .args(["-hide_banner", "-v", "error", "-y", "-f", "f32le"])
        .args(["-ar", &rate.to_string(), "-ac", &x.len().to_string(), "-i"])
        .arg(&raw)
        .args(["-c:a", "aac_at", "-profile:a", &profile.to_string(), "-b:a", bit_rate, "-f", "adts"])
        .arg(&out)
        .status()
        .unwrap();
    (st.success() && out.exists()).then_some(out)
}

fn test_signal(rate: u32, secs: f32, ch: usize) -> Vec<Vec<f32>> {
    mix(&mix(&tone_signal(rate, secs, ch), &noise_signal(rate, secs, ch, 3), 0.3), &click_signal(rate, secs, ch), 0.6)
}

// ------------------------------------------------------------------ tests

/// The streams the generator writes are valid and exercise what they are meant to.
#[test]
fn generated_streams_use_the_whole_syntax() {
    let style =
        GenStyle { header_period: 8, first_header: 0, change_period: 40, crc: false, ps: true, ps_baseline: false };
    let (frames, gen) = synthetic_stream(11, 24000, 1, 200, style);
    let (out, rate, stats, errors) = decode_he(&[], &frames, &Options::new());
    assert_eq!((out.len(), rate, errors), (2, 48000, 0));
    assert_eq!(out[0].len(), frames.len() * 2048);
    assert_eq!(stats.sbr_frames, frames.len() as u64);
    // every frame was parsed without falling back to plain upsampling
    assert_eq!(stats.sbr_hf_elements, frames.len() as u64, "{stats:?}");
    assert!(gen.classes.iter().all(|&c| c > 10), "{:?}", gen.classes);
    assert!(gen.harmonics > 10);
    assert!(stats.ps_frames > 150 && gen.ps.frames_34 > 20 && gen.ps.frames_ipdopd > 20, "{stats:?}");
    // parametric stereo makes the channels differ
    assert!(snr(&out[0], &out[1], 0) < 20.0);

    let style = GenStyle { ps: false, crc: true, ..style };
    let (frames, gen) = synthetic_stream(12, 22050, 2, 200, style);
    let (out, rate, stats, errors) = decode_he(&[], &frames, &Options::new());
    assert_eq!((out.len(), rate, errors), (2, 44100, 0));
    assert_eq!(stats.sbr_hf_elements, frames.len() as u64, "{stats:?}");
    assert!(gen.coupled > 50 && gen.coupled < 150);
}

/// Random valid SBR / PS data on top of an AAC-LC core decodes as with ffmpeg.
#[test]
fn synthetic_sbr_streams_decode_like_ffmpeg() {
    let Some(ffmpeg) = tool("ffmpeg") else {
        eprintln!("ffmpeg not found: skipping");
        return;
    };
    let dir = TempDir::new("he-syn");
    let base =
        GenStyle { header_period: 6, first_header: 0, change_period: 0, crc: false, ps: false, ps_baseline: false };
    let cases: Vec<(&str, u32, usize, u32, GenStyle)> = vec![
        ("mono", 24000, 1, 1, base),
        ("mono with PS", 24000, 1, 2, GenStyle { ps: true, ..base }),
        ("mono with baseline PS", 22050, 1, 3, GenStyle { ps: true, ps_baseline: true, ..base }),
        ("mono with PS, 16 kHz core", 16000, 1, 4, GenStyle { ps: true, crc: true, ..base }),
        ("stereo", 24000, 2, 5, base),
        ("stereo, 22.05 kHz core", 22050, 2, 6, GenStyle { crc: true, ..base }),
        ("stereo, 16 kHz core", 16000, 2, 7, base),
        ("stereo, 12 kHz core", 12000, 2, 8, base),
        ("stereo, 32 kHz core", 32000, 2, 9, base),
        ("stereo, 48 kHz core", 48000, 2, 10, base),
        ("stereo, late header", 24000, 2, 11, GenStyle { first_header: 9, header_period: 50, ..base }),
        ("stereo, changing headers", 24000, 2, 12, GenStyle { change_period: 16, ..base }),
        ("mono with PS, changing headers", 24000, 1, 13, GenStyle { ps: true, change_period: 12, ..base }),
    ];
    for (what, core_rate, ch, seed, style) in cases {
        let (frames, _) = synthetic_stream(seed, core_rate, ch, 150, style);
        let file = write_adts(&dir, &format!("syn{seed}.aac"), &frames);
        let (reference, ref_rate, log) = ffmpeg_decode_he(&ffmpeg, &file);
        let (out, rate, stats, errors) = decode_he(&[], &frames, &Options::new());
        assert_eq!(errors, 0, "{what}");
        assert_eq!((out.len(), rate), (reference.len(), ref_rate), "{what}: channels and rate");
        assert_eq!((out.len(), rate), (2, 2 * core_rate), "{what}");
        assert_eq!(out[0].len(), reference[0].len(), "{what}: sample count");
        assert!(stats.sbr_hf_elements >= frames.len() as u64 - style.first_header as u64, "{what}: {stats:?}");
        let (total, worst) = agreement(&reference, &out);
        eprintln!("{what}: {total:.1} dB against ffmpeg, worst block {worst:.1} dB");
        assert!(total > 60.0 && worst > 35.0, "{what}: {total:.1} dB, worst block {worst:.1} dB\n{log}");
    }
}

fn timed_packets(frames: &[Vec<u8>], rate: u32, samples: i64) -> Vec<Packet> {
    frames
        .iter()
        .enumerate()
        .map(|(i, d)| {
            let mut p = Packet::new(0, d.clone());
            p.pts = Some(i as i64 * samples);
            p.time_base = Rational::new(1, rate as i64);
            p
        })
        .collect()
}

/// HE-AAC and HE-AAC v2 streams of Apple's encoder decode as with ffmpeg, are reported
/// with the right profile, and decode to the same samples on any number of cores.
#[test]
fn apple_he_streams_decode_like_ffmpeg() {
    let Some(ffmpeg) = tool("ffmpeg") else {
        eprintln!("ffmpeg not found: skipping");
        return;
    };
    if !has_aac_at(&ffmpeg) {
        eprintln!("this ffmpeg has no aac_at encoder: skipping");
        return;
    }
    let dir = TempDir::new("he-at");
    // name, output rate, channels, profile, bit rate
    let cases: [(&str, u32, usize, u32, &str); 9] = [
        ("he1 stereo 48k", 48000, 2, 4, "64k"),
        ("he1 stereo 44.1k", 44100, 2, 4, "48k"),
        ("he1 stereo 32k", 32000, 2, 4, "32k"),
        ("he1 stereo 24k", 24000, 2, 4, "32k"),
        ("he1 mono 48k", 48000, 1, 4, "32k"),
        ("he1 mono 44.1k", 44100, 1, 4, "24k"),
        ("he1 5.1 48k", 48000, 6, 4, "160k"),
        ("he2 48k", 48000, 2, 28, "32k"),
        ("he2 44.1k", 44100, 2, 28, "24k"),
    ];
    let mut decoded = 0;
    for (i, (what, rate, ch, profile, bit_rate)) in cases.into_iter().enumerate() {
        let x = test_signal(rate, 6.0, ch);
        let Some(file) = encode_apple(&ffmpeg, &dir, &format!("at{i}"), &x, rate, profile, bit_rate) else {
            eprintln!("{what}: the encoder refused, skipping");
            continue;
        };
        let frames = split_adts(&std::fs::read(&file).unwrap());
        assert!(frames.len() > 60, "{what}");
        let (reference, ref_rate, log) = ffmpeg_decode_he(&ffmpeg, &file);
        let (out, out_rate, stats, errors) = decode_he(&[], &frames, &Options::new());
        assert_eq!(errors, 0, "{what}");
        // a mono core is played as stereo (parametric stereo or not), like ffmpeg does
        let out_ch = ch.max(2);
        assert_eq!((out.len(), out_rate), (out_ch, rate), "{what}");
        assert_eq!((reference.len(), ref_rate), (out_ch, rate), "{what}: ffmpeg\n{log}");
        assert_eq!(out[0].len(), reference[0].len(), "{what}: sample count");
        assert_eq!(out[0].len(), frames.len() * 2048, "{what}");
        assert_eq!(stats.sbr_frames, frames.len() as u64, "{what}: {stats:?}");
        if profile == 28 && ch == 2 {
            assert!(stats.ps_frames > frames.len() as u64 / 2, "{what}: {stats:?}");
        } else {
            assert_eq!(stats.ps_frames, 0, "{what}");
        }
        let (total, worst) = agreement(&reference, &out);
        eprintln!("{what}: {total:.1} dB against ffmpeg, worst block {worst:.1} dB");
        assert!(total > 60.0 && worst > 35.0, "{what}: {total:.1} dB, worst block {worst:.1} dB");

        // what a prober is told
        let info = stream_info(&CodecParameters::new(CodecId::Aac), &frames[0]).unwrap();
        // (an ADTS stream cannot say that a mono stream has no parametric stereo: like
        // ffmpeg, it is taken for HE-AAC v2)
        let profile = if ch == 1 { 28 } else { profile as i32 };
        let expected = StreamInfo { profile, sample_rate: rate, channels: out_ch as u16 };
        assert_eq!(info, expected, "{what}");

        // the registered decoder on one and on several cores
        let packets = timed_packets(&frames, rate, 2048);
        let (pts_seq, seq) = decode_registered(&CodecParameters::new(CodecId::Aac), "1", &packets);
        assert!(seq == out, "{what}: the registered decoder differs from the plain one");
        for threads in ["0", "3"] {
            let (pts_par, par) = decode_registered(&CodecParameters::new(CodecId::Aac), threads, &packets);
            assert_eq!(pts_par, pts_seq, "{what}: timestamps with threads={threads}");
            assert!(par == seq, "{what}: samples differ with threads={threads}");
        }
        decoded += 1;
    }
    assert!(decoded >= 6, "only {decoded} streams could be made");
}

/// Chunks decoded on several cores join without a seam: the same samples as the
/// sequential decoder for streams that use every part of the SBR syntax.
#[test]
fn parallel_sbr_decode_is_bit_identical_to_sequential() {
    let base =
        GenStyle { header_period: 6, first_header: 0, change_period: 0, crc: false, ps: false, ps_baseline: false };
    for (what, ch, style) in [
        ("stereo", 2usize, base),
        ("stereo, changing headers", 2, GenStyle { change_period: 23, header_period: 40, ..base }),
        ("mono", 1, base),
        ("mono with PS", 1, GenStyle { ps: true, ..base }),
        ("mono, changing headers", 1, GenStyle { change_period: 23, header_period: 40, ..base }),
        ("mono with baseline PS", 1, GenStyle { ps: true, ps_baseline: true, ..base }),
        ("mono with PS, changing headers", 1, GenStyle { ps: true, change_period: 23, header_period: 40, ..base }),
    ] {
        let (frames, _) = synthetic_stream(31, 24000, ch, 700, style);
        let packets = timed_packets(&frames, 48000, 2048);
        let params = CodecParameters::new(CodecId::Aac);
        let (pts_seq, seq) = decode_registered(&params, "1", &packets);
        let (plain, rate, _, errors) = decode_he(&[], &frames, &Options::new());
        assert_eq!((rate, errors, plain.len()), (48000, 0, 2), "{what}");
        assert!(plain == seq, "{what}: threads=1 differs from the plain decoder");
        assert_eq!(pts_seq.iter().map(|p| p.1).sum::<usize>(), frames.len() * 2048, "{what}");
        assert_eq!(pts_seq[0].0, Some(0), "{what}");
        for threads in ["0", "2", "5"] {
            let (pts_par, par) = decode_registered(&params, threads, &packets);
            assert_eq!(pts_par, pts_seq, "{what}: timestamps with threads={threads}");
            assert!(par == seq, "{what}: samples differ with threads={threads}");
        }
        // Joined between two SBR headers: whether a mono stream carries parametric
        // stereo shows only with the header, which may be far.
        let joined = &frames[3..];
        let packets = timed_packets(joined, 48000, 2048);
        let (plain, _, _, _) = decode_he(&[], joined, &Options::new());
        for threads in ["1", "4"] {
            let (pts, out) = decode_registered(&params, threads, &packets);
            assert!(out == plain, "{what}, joined mid-way, threads={threads}");
            assert_eq!(pts.len(), joined.len(), "{what}");
            assert!(pts.iter().enumerate().all(|(i, p)| p.0 == Some(i as i64 * 2048)), "{what}: timestamps");
        }
        // ... also when the stream ends before a header came
        let stub = &frames[3..5];
        let (plain, _, _, _) = decode_he(&[], stub, &Options::new());
        let (pts, out) = decode_registered(&params, "4", &timed_packets(stub, 48000, 2048));
        assert!(out == plain && pts.len() == 2, "{what}, two frames without a header");
    }
}

fn rate_index(rate: u32) -> u32 {
    fffmpeg_core::h26x::AAC_SAMPLE_RATES.iter().position(|&r| r == rate).unwrap() as u32
}

/// The start of an AudioSpecificConfig: `aot`, the frequency index of `rate` and the
/// channel configuration.
fn asc_bits(aot: u32, rate: u32, ch: u32) -> Bits {
    let mut w = Bits::default();
    w.put(5, aot);
    w.put(4, rate_index(rate));
    w.put(4, ch);
    w
}

/// Every way a container can announce SBR and PS leads to the same decode as the
/// self-describing ADTS stream.
#[test]
fn explicit_signalling_in_the_audio_specific_config() {
    let style =
        GenStyle { header_period: 5, first_header: 0, change_period: 0, crc: false, ps: true, ps_baseline: false };
    for ch in [1usize, 2] {
        let core = 22050;
        let (adts, _) = synthetic_stream(40 + ch as u32, core, ch, 60, GenStyle { ps: ch == 1, ..style });
        let raw: Vec<Vec<u8>> = adts.iter().map(|f| f[7..].to_vec()).collect();
        let (reference, rate, ref_stats, _) = decode_he(&[], &adts, &Options::new());
        assert_eq!((reference.len(), rate), (2, 2 * core));
        let he_profile = if ch == 1 { 28 } else { 4 };

        // implicit: a plain AAC-LC config
        let mut plain = asc_bits(2, core, ch as u32);
        plain.put(3, 0);
        // hierarchical: AOT 5 (or 29) around AAC-LC
        let hierarchical = |aot: u32| {
            let mut w = asc_bits(aot, core, ch as u32);
            w.put(4, rate_index(2 * core));
            w.put(5, 2);
            w.put(3, 0);
            w
        };
        // backward compatible: sync extension 0x2b7 after the AAC-LC config
        let sync = |sbr: bool, ext_rate: u32, ps: Option<bool>| {
            let mut w = plain.clone();
            w.put(11, 0x2b7);
            w.put(5, 5);
            w.put(1, sbr as u32);
            if sbr {
                w.put(4, rate_index(ext_rate));
                if let Some(ps) = ps {
                    w.put(11, 0x548);
                    w.put(1, ps as u32);
                }
            }
            w
        };
        let mut configs: Vec<(&str, Bits, i32)> = vec![
            ("implicit", plain.clone(), he_profile),
            ("AOT 5", hierarchical(5), he_profile),
            ("sync extension", sync(true, 2 * core, None), he_profile),
        ];
        if ch == 1 {
            configs.push(("AOT 29", hierarchical(29), 28));
            configs.push(("sync extension with PS", sync(true, 2 * core, Some(true)), 28));
        }
        for (what, asc, profile) in configs {
            let asc = asc.bytes();
            let (out, out_rate, stats, errors) = decode_he(&asc, &raw, &Options::new());
            assert_eq!((errors, out_rate), (0, rate), "{what}, {ch} ch");
            assert!(out == reference, "{what}, {ch} ch: samples differ from the ADTS decode");
            assert_eq!(stats.ps_frames, ref_stats.ps_frames, "{what}");
            let mut params = CodecParameters::new(CodecId::Aac);
            params.extradata = asc;
            let info = stream_info(&params, &raw[0]).unwrap();
            assert_eq!(info, StreamInfo { profile, sample_rate: rate, channels: 2 }, "{what}, {ch} ch");
        }

        // "no SBR" said explicitly: the core alone, whatever the frames carry
        let asc = sync(false, 0, None).bytes();
        let (out, out_rate, stats, errors) = decode_he(&asc, &raw, &Options::new());
        assert_eq!((errors, out_rate, out.len(), stats.sbr_frames), (0, core, ch, 0), "explicit no SBR");
        assert_eq!(out[0].len(), raw.len() * 1024);
        let mut params = CodecParameters::new(CodecId::Aac);
        params.extradata = asc;
        let info = stream_info(&params, &raw[0]).unwrap();
        assert_eq!(info, StreamInfo { profile: 1, sample_rate: core, channels: ch as u16 });

        // the same samples when the caller asks for the core only
        let mut opts = Options::new();
        opts.set("ignore_sbr", "1");
        let (core_only, core_rate, stats, errors) = decode_he(&hierarchical(5).bytes(), &raw, &opts);
        assert_eq!((errors, core_rate, stats.sbr_frames), (0, core, 0));
        assert!(core_only == out, "ignore_sbr differs from the core decode");
    }
}

/// A stream joined in the middle is upsampled until the first SBR header and matches
/// ffmpeg from the first sample; so does a stream that lost frames.
#[test]
fn streams_joined_mid_way_decode_like_ffmpeg() {
    let Some(ffmpeg) = tool("ffmpeg") else {
        eprintln!("ffmpeg not found: skipping");
        return;
    };
    let dir = TempDir::new("he-cut");
    let style =
        GenStyle { header_period: 12, first_header: 0, change_period: 0, crc: false, ps: false, ps_baseline: false };
    for (what, ch, seed, ps) in
        [("stereo", 2usize, 51u32, false), ("mono", 1, 52, false), ("mono with PS", 1, 53, true)]
    {
        let (frames, _) = synthetic_stream(seed, 24000, ch, 120, GenStyle { ps, ..style });
        // joined 5 frames after a header; and with a hole later on
        let mut cut: Vec<Vec<u8>> = frames[5..60].to_vec();
        cut.extend_from_slice(&frames[77..]);
        let file = write_adts(&dir, &format!("cut{seed}.aac"), &cut);
        let (reference, ref_rate, _) = ffmpeg_decode_he(&ffmpeg, &file);
        let (out, rate, stats, errors) = decode_he(&[], &cut, &Options::new());
        assert_eq!(errors, 0, "{what}");
        assert_eq!((out.len(), rate), (reference.len(), ref_rate), "{what}");
        assert_eq!(out[0].len(), reference[0].len(), "{what}");
        // the frames before the first header are upsampled only
        assert!(stats.sbr_hf_elements <= cut.len() as u64 - 7, "{what}: {stats:?}");
        assert!(stats.sbr_hf_elements >= cut.len() as u64 / 2, "{what}: {stats:?}");
        let (total, worst) = agreement(&reference, &out);
        eprintln!("{what}, joined mid-way: {total:.1} dB against ffmpeg, worst block {worst:.1} dB");
        assert!(total > 60.0 && worst > 35.0, "{what}: {total:.1} dB, worst block {worst:.1} dB");
    }
}

/// Damaged SBR data never panics and never changes the amount of audio: a frame whose
/// extension cannot be used is upsampled.
#[test]
fn damaged_sbr_data_is_concealed() {
    let style =
        GenStyle { header_period: 4, first_header: 0, change_period: 0, crc: false, ps: true, ps_baseline: false };
    let mut rng = Lcg(77);
    for ch in [1usize, 2] {
        let (frames, _) = synthetic_stream(60 + ch as u32, 24000, ch, 80, style);
        for round in 0..40 {
            let mut damaged = frames.clone();
            for f in damaged.iter_mut().skip(1) {
                match rng.next() % 4 {
                    // flip bits in the back half of the frame, where the fill element is
                    0 | 1 => {
                        for _ in 0..1 + rng.next() % 4 {
                            let at = f.len() / 2 + rng.next() as usize % (f.len() - f.len() / 2);
                            f[at] ^= 1 << (rng.next() % 8);
                        }
                    }
                    // random bytes there
                    2 if round % 2 == 0 => {
                        let from = 7 + (f.len() - 7) * 3 / 4;
                        for b in f.iter_mut().skip(from) {
                            *b = rng.next() as u8;
                        }
                    }
                    _ => {}
                }
            }
            let (out, rate, _, errors) = decode_he(&[], &damaged, &Options::new());
            assert_eq!((out.len(), rate), (2, 48000));
            // every frame that decoded gave a full block
            assert_eq!(out[0].len(), (damaged.len() - errors) * 2048, "round {round}");
            assert!(out.iter().flatten().all(|v| v.is_finite()), "round {round}");
        }
        // truncated frames
        for cut in [1usize, 3, 9, 30] {
            let short: Vec<Vec<u8>> = frames
                .iter()
                .enumerate()
                .map(|(i, f)| if i % 3 == 1 { f[7..f.len() - cut.min(f.len() - 8)].to_vec() } else { f[7..].to_vec() })
                .collect();
            let mut asc = asc_bits(2, 24000, ch as u32);
            asc.put(3, 0);
            let (out, _, _, errors) = decode_he(&asc.bytes(), &short, &Options::new());
            assert_eq!(out[0].len(), (short.len() - errors) * 2048, "cut {cut}");
        }
    }
}

/// Implicit SBR that first shows up after the first frame is not switched on: the
/// stream keeps its sample rate and layout.
#[test]
fn late_implicit_sbr_keeps_the_output_format() {
    let style =
        GenStyle { header_period: 4, first_header: 0, change_period: 0, crc: false, ps: false, ps_baseline: false };
    let (he, _) = synthetic_stream(71, 24000, 2, 40, style);
    let secs = 20.0 * 1024.0 / 24000.0;
    let lc = encode(&tone_signal(24000, secs, 2), 24000, 48_000);
    let mut frames: Vec<Vec<u8>> = lc
        .frames()
        .iter()
        .map(|f| {
            let mut a = adts_header(24000, 2, f.len()).unwrap().to_vec();
            a.extend_from_slice(f);
            a
        })
        .collect();
    let lc_frames = frames.len();
    frames.extend_from_slice(&he);
    let (out, rate, stats, errors) = decode_he(&[], &frames, &Options::new());
    assert_eq!((out.len(), rate, errors, stats.sbr_frames), (2, 24000, 0, 0));
    assert_eq!(out[0].len(), frames.len() * 1024);
    // the other way round the stream stays at the SBR rate: the plain frames are upsampled
    let mut frames = he.clone();
    let tail: Vec<Vec<u8>> = lc
        .frames()
        .iter()
        .map(|f| {
            let mut a = adts_header(24000, 2, f.len()).unwrap().to_vec();
            a.extend_from_slice(f);
            a
        })
        .collect();
    frames.extend_from_slice(&tail);
    let (out, rate, stats, errors) = decode_he(&[], &frames, &Options::new());
    assert_eq!((out.len(), rate, errors), (2, 48000, 0));
    assert_eq!(out[0].len(), frames.len() * 2048);
    assert_eq!(stats.sbr_frames, frames.len() as u64);
    assert_eq!(stats.sbr_hf_elements, he.len() as u64, "{lc_frames} plain frames are only upsampled");
}

/// A LOAS / LATM stream (as MPEG-TS carries it) decodes to the samples of the ADTS
/// stream it was made from.
#[test]
fn loas_streams_decode_like_adts() {
    let Some(ffmpeg) = tool("ffmpeg") else {
        eprintln!("ffmpeg not found: skipping");
        return;
    };
    let dir = TempDir::new("he-latm");
    let style =
        GenStyle { header_period: 6, first_header: 0, change_period: 0, crc: false, ps: false, ps_baseline: false };
    for (ch, ps) in [(2usize, false), (1, true)] {
        let (frames, _) = synthetic_stream(80 + ch as u32, 24000, ch, 90, GenStyle { ps, ..style });
        let adts = write_adts(&dir, &format!("in{ch}.aac"), &frames);
        let loas = dir.path(&format!("out{ch}.latm"));
        let st = Command::new(&ffmpeg)
            .args(["-hide_banner", "-v", "error", "-y", "-i"])
            .arg(&adts)
            .args(["-c:a", "copy", "-f", "latm"])
            .arg(&loas)
            .status()
            .unwrap();
        assert!(st.success());
        let data = std::fs::read(&loas).unwrap();
        let units = crate::latm::loas_frames(&data).expect("LOAS framing");
        assert_eq!(units.len(), frames.len());
        // packets as a transport stream demuxer hands them over: whole LOAS frames,
        // here three per packet
        let mut packets = Vec::new();
        let mut off = 0;
        for (i, group) in units.chunks(3).enumerate() {
            let len: usize = group.iter().map(|u| u.len() + 3).sum();
            let mut p = Packet::new(0, data[off..off + len].to_vec());
            p.pts = Some(i as i64 * 3 * 2048);
            p.time_base = Rational::new(1, 48000);
            packets.push(p);
            off += len;
        }
        assert_eq!(off, data.len());
        let params = CodecParameters::new(CodecId::Aac);
        let reference =
            decode_registered(&CodecParameters::new(CodecId::Aac), "1", &timed_packets(&frames, 48000, 2048)).1;
        for threads in ["1", "4"] {
            let (_, out) = decode_registered(&params, threads, &packets);
            assert_eq!(out.len(), 2);
            assert!(out == reference, "{ch} ch, threads={threads}: LOAS decode differs from ADTS");
        }
        let info = stream_info(&params, &packets[0].data).unwrap();
        assert_eq!(info, StreamInfo { profile: if ps { 28 } else { 4 }, sample_rate: 48000, channels: 2 });
    }
}
