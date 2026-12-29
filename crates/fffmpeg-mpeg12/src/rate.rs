//! The quantiser of every picture.

/// Limits and wishes from the command line.
#[derive(Clone, Debug)]
pub(crate) struct Wishes {
    /// `-q:v`: the same quantiser throughout.
    pub fixed: Option<f64>,
    pub bit_rate: f64,
    pub frame_rate: f64,
    pub qmin: f64,
    pub qmax: f64,
    /// Rate and size (bits) of the decoder's buffer.
    pub buffer: Option<(f64, f64)>,
    /// The buffer fills at a constant rate.
    pub constant: bool,
}

pub(crate) struct Rate {
    w: Wishes,
    /// Bits in the decoder's buffer.
    full: f64,
}

impl Rate {
    pub fn new(w: Wishes) -> Rate {
        let full = w.buffer.map_or(0.0, |b| b.1 * 0.75);
        Rate { w, full }
    }

    /// The quantiser for a picture of type `kind`, whose blocks have `variance` in sum.
    pub fn quantiser(&mut self, _kind: u8, _variance: f64) -> f64 {
        match self.w.fixed {
            Some(q) => q,
            None => 4.0f64.clamp(self.w.qmin, self.w.qmax),
        }
    }

    /// How long, in 90 kHz ticks, the buffer takes to fill to where it is.
    pub fn delay(&self) -> u16 {
        match self.w.buffer {
            Some((rate, _)) if self.w.constant && rate > 0.0 => {
                (self.full * 90_000.0 / rate).clamp(0.0, 65534.0) as u16
            }
            _ => 0xffff,
        }
    }

    /// The picture took so many bits.
    pub fn coded(&mut self, _kind: u8, _q: f64, bits: f64) {
        if let Some((rate, size)) = self.w.buffer {
            self.full = (self.full - bits + rate / self.w.frame_rate).min(size);
        }
    }
}
