//! Forced keyframes (`-force_key_frames`), shared by the encoders that place their own.
use crate::error::{Error, Result};
use crate::options::Options;
use crate::rational::Rational;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// The option by which an output and its encoders find each other: any name that both have.
pub const REQUESTS: &str = "key_requests";

/// Whether somebody who watches the output `name` asks for a key picture now. The output
/// sets it, and an encoder that sees it takes it back.
pub fn requests(name: &str) -> Arc<AtomicBool> {
    static ALL: Mutex<Option<HashMap<String, Arc<AtomicBool>>>> = Mutex::new(None);
    let mut all = ALL.lock().unwrap_or_else(|e| e.into_inner());
    let all = all.get_or_insert_default();
    all.retain(|n, f| n == name || Arc::strong_count(f) > 1);
    all.entry(name.to_string()).or_default().clone()
}

/// ffmpeg's `-force_key_frames`: a list of times, or `expr:` evaluated per picture with
/// `n`, `n_forced`, `prev_forced_n`, `prev_forced_t` and `t`.
pub enum ForcedKeys {
    None,
    /// Sorted times in microseconds and the next one to honour.
    Times(Vec<i64>, usize),
    Expr {
        expr: crate::expr::Expr,
        n: f64,
        n_forced: f64,
        prev_forced_n: f64,
        prev_forced_t: f64,
        first_pts: Option<i64>,
    },
    /// Whenever a viewer asks, besides the others.
    Requested(Arc<AtomicBool>, Box<ForcedKeys>),
}

impl ForcedKeys {
    /// The `force_key_frames` option, if there is one. `who` names the encoder in errors.
    pub fn parse(opts: &Options, who: &str) -> Result<ForcedKeys> {
        let times = ForcedKeys::parse_times(opts, who)?;
        Ok(match opts.get(REQUESTS) {
            Some(name) => ForcedKeys::Requested(requests(name), Box::new(times)),
            None => times,
        })
    }

    fn parse_times(opts: &Options, who: &str) -> Result<ForcedKeys> {
        let Some(spec) = opts.get("force_key_frames").map(str::trim).filter(|v| !v.is_empty()) else {
            return Ok(ForcedKeys::None);
        };
        if let Some(text) = spec.strip_prefix("expr:") {
            let expr = crate::expr::Expr::parse(text, &["n", "n_forced", "prev_forced_n", "prev_forced_t", "t"])
                .map_err(|e| Error::arg(format!("{who}: invalid force_key_frames expression '{text}': {e}")))?;
            return Ok(ForcedKeys::Expr {
                expr,
                n: 0.0,
                n_forced: 0.0,
                prev_forced_n: f64::NAN,
                prev_forced_t: f64::NAN,
                first_pts: None,
            });
        }
        let mut times = Vec::new();
        for item in spec.split(',') {
            let t = crate::rational::parse_time(item).ok_or_else(|| {
                Error::unsupported(format!(
                    "{who}: force_key_frames entry '{item}' is not a time (lists of times and expr: are supported)"
                ))
            })?;
            times.push(t);
        }
        times.sort_unstable();
        Ok(ForcedKeys::Times(times, 0))
    }

    /// Is the picture stamped `pts` (in `tb`) to be a keyframe?
    pub fn wants_key(&mut self, pts: i64, tb: Rational) -> bool {
        match self {
            ForcedKeys::None => false,
            ForcedKeys::Requested(flag, times) => times.wants_key(pts, tb) | flag.swap(false, Ordering::Relaxed),
            ForcedKeys::Times(times, next) => {
                let due = times.get(*next).is_some_and(|t| {
                    i128::from(pts) * i128::from(tb.num) * 1_000_000 >= i128::from(*t) * i128::from(tb.den)
                });
                if due {
                    *next += 1;
                }
                due
            }
            ForcedKeys::Expr { expr, n, n_forced, prev_forced_n, prev_forced_t, first_pts } => {
                let t = (pts - *first_pts.get_or_insert(pts)) as f64 * tb.as_f64();
                let hit = expr.eval(&[*n, *n_forced, *prev_forced_n, *prev_forced_t, t]) != 0.0;
                if hit {
                    *prev_forced_n = *n;
                    *prev_forced_t = t;
                    *n_forced += 1.0;
                }
                *n += 1.0;
                hit
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times_and_expressions() {
        let tb = Rational::new(1, 10);
        let keys = |spec: &str| -> Vec<i64> {
            let mut o = Options::new();
            o.set("force_key_frames", spec);
            let mut f = ForcedKeys::parse(&o, "test").unwrap();
            (0..20).filter(|&i| f.wants_key(i, tb)).collect()
        };
        assert_eq!(keys("0.45,1.2"), [5, 12]);
        assert_eq!(keys("expr:gte(t,n_forced*0.5)"), [0, 5, 10, 15]);
        let mut o = Options::new();
        o.set("force_key_frames", "0.5");
        o.set(REQUESTS, "a test");
        let mut f = ForcedKeys::parse(&o, "test").unwrap();
        let asked = |i| {
            if i == 3 {
                requests("a test").store(true, Ordering::Relaxed);
            }
            i
        };
        assert_eq!((0..20).filter(|&i| f.wants_key(asked(i), tb)).collect::<Vec<_>>(), [3, 5]);
        let mut o = Options::new();
        assert!(matches!(ForcedKeys::parse(&o, "test").unwrap(), ForcedKeys::None));
        o.set("force_key_frames", "source");
        assert!(ForcedKeys::parse(&o, "test").is_err());
    }
}
