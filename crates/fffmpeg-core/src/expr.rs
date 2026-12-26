//! Arithmetic expression evaluator compatible with ffmpeg's `libavutil/eval` syntax
//! (used by `scale=iw/2:-2`, `setpts=PTS/2`, `volume=0.5*sin(t)` ...).
//!
//! ```
//! use fffmpeg_core::expr::Expr;
//! let e = Expr::parse("if(gt(iw,ih), iw/2, ih/2) + 2k", &["iw", "ih"]).unwrap();
//! assert_eq!(e.eval(&[1920.0, 1080.0]), 2960.0);
//! ```
use crate::error::{Error, Result};

#[derive(Clone, Debug)]
enum Node {
    Num(f64),
    Var(usize),
    Neg(Box<Node>),
    Not(Box<Node>),
    Bin(u8, Box<Node>, Box<Node>),
    Call(Func, Vec<Node>),
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Func {
    Abs,
    Min,
    Max,
    Floor,
    Ceil,
    Round,
    Trunc,
    Sqrt,
    Pow,
    Exp,
    Log,
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Atan2,
    Sinh,
    Cosh,
    Tanh,
    If,
    IfNot,
    Gt,
    Gte,
    Lt,
    Lte,
    Eq,
    Between,
    Clip,
    Mod,
    NotF,
    IsNan,
    IsInf,
    Hypot,
    Gcd,
    Sgn,
    St,
    Ld,
    Random,
    Squish,
    Gauss,
    Lerp,
    BitAnd,
    BitOr,
    While,
    Print,
    Log2,
    Log10,
    Cbrt,
}

fn func_by_name(name: &str) -> Option<(Func, usize, usize)> {
    use Func::*;
    Some(match name {
        "abs" => (Abs, 1, 1),
        "min" => (Min, 2, 64),
        "max" => (Max, 2, 64),
        "floor" => (Floor, 1, 1),
        "ceil" => (Ceil, 1, 1),
        "round" => (Round, 1, 1),
        "trunc" => (Trunc, 1, 1),
        "sqrt" => (Sqrt, 1, 1),
        "cbrt" => (Cbrt, 1, 1),
        "pow" => (Pow, 2, 2),
        "exp" => (Exp, 1, 1),
        "log" => (Log, 1, 1),
        "log2" => (Log2, 1, 1),
        "log10" => (Log10, 1, 1),
        "sin" => (Sin, 1, 1),
        "cos" => (Cos, 1, 1),
        "tan" => (Tan, 1, 1),
        "asin" => (Asin, 1, 1),
        "acos" => (Acos, 1, 1),
        "atan" => (Atan, 1, 1),
        "atan2" => (Atan2, 2, 2),
        "sinh" => (Sinh, 1, 1),
        "cosh" => (Cosh, 1, 1),
        "tanh" => (Tanh, 1, 1),
        "if" => (If, 2, 3),
        "ifnot" => (IfNot, 2, 3),
        "gt" => (Gt, 2, 2),
        "gte" => (Gte, 2, 2),
        "lt" => (Lt, 2, 2),
        "lte" => (Lte, 2, 2),
        "eq" => (Eq, 2, 2),
        "between" => (Between, 3, 3),
        "clip" => (Clip, 3, 3),
        "mod" => (Mod, 2, 2),
        "not" => (NotF, 1, 1),
        "isnan" => (IsNan, 1, 1),
        "isinf" => (IsInf, 1, 1),
        "hypot" => (Hypot, 2, 2),
        "gcd" => (Gcd, 2, 2),
        "sgn" => (Sgn, 1, 1),
        "st" => (St, 2, 2),
        "ld" => (Ld, 1, 1),
        "random" => (Random, 1, 1),
        "squish" => (Squish, 1, 1),
        "gauss" => (Gauss, 1, 1),
        "lerp" => (Lerp, 3, 3),
        "bitand" => (BitAnd, 2, 2),
        "bitor" => (BitOr, 2, 2),
        "while" => (While, 2, 2),
        "print" => (Print, 1, 2),
        _ => return None,
    })
}

/// A parsed expression.
#[derive(Clone, Debug)]
pub struct Expr {
    root: Node,
    nvars: usize,
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
    vars: &'a [&'a str],
    /// The next number literal carries a minus sign that applies to its `dB` value.
    neg_db: bool,
}

impl<'a> Parser<'a> {
    fn ws(&mut self) {
        while self.i < self.s.len() && self.s[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }
    fn peek(&mut self) -> Option<u8> {
        self.ws();
        self.s.get(self.i).copied()
    }
    fn eat(&mut self, c: u8) -> bool {
        if self.peek() == Some(c) {
            self.i += 1;
            true
        } else {
            false
        }
    }
    fn eat2(&mut self, a: u8, b: u8) -> bool {
        self.ws();
        if self.s.get(self.i) == Some(&a) && self.s.get(self.i + 1) == Some(&b) {
            self.i += 2;
            true
        } else {
            false
        }
    }
    fn err<T>(&self, msg: &str) -> Result<T> {
        Err(Error::arg(format!(
            "expression error at offset {}: {} in '{}'",
            self.i,
            msg,
            String::from_utf8_lossy(self.s)
        )))
    }

    // sequence: a ; b  (value of the last)
    fn sequence(&mut self) -> Result<Node> {
        let mut n = self.logic()?;
        while self.eat(b';') {
            if self.peek().is_none() {
                break;
            }
            let r = self.logic()?;
            n = Node::Bin(b';', Box::new(n), Box::new(r));
        }
        Ok(n)
    }
    fn logic(&mut self) -> Result<Node> {
        let mut n = self.compare()?;
        loop {
            if self.eat2(b'&', b'&') {
                let r = self.compare()?;
                n = Node::Bin(b'&', Box::new(n), Box::new(r));
            } else if self.eat2(b'|', b'|') {
                let r = self.compare()?;
                n = Node::Bin(b'|', Box::new(n), Box::new(r));
            } else {
                return Ok(n);
            }
        }
    }
    fn compare(&mut self) -> Result<Node> {
        let n = self.additive()?;
        let op = if self.eat2(b'<', b'=') {
            b'l'
        } else if self.eat2(b'>', b'=') {
            b'g'
        } else if self.eat2(b'=', b'=') {
            b'='
        } else if self.eat2(b'!', b'=') {
            b'!'
        } else if self.eat(b'<') {
            b'<'
        } else if self.eat(b'>') {
            b'>'
        } else {
            return Ok(n);
        };
        let r = self.additive()?;
        Ok(Node::Bin(op, Box::new(n), Box::new(r)))
    }
    fn additive(&mut self) -> Result<Node> {
        let mut n = self.term()?;
        loop {
            if self.eat(b'+') {
                let r = self.term()?;
                n = Node::Bin(b'+', Box::new(n), Box::new(r));
            } else if self.eat(b'-') {
                // ffmpeg reads `-6dB` as one literal (0.501...): the sign belongs to
                // the decibel value, so `1-6dB` is `1 + 0.501`
                let db = self.db_literal_ahead();
                self.neg_db = db;
                let r = self.term()?;
                n = Node::Bin(if db { b'+' } else { b'-' }, Box::new(n), Box::new(r));
            } else {
                return Ok(n);
            }
        }
    }
    /// True when the next token is a number literal with a `dB` suffix.
    fn db_literal_ahead(&mut self) -> bool {
        self.ws();
        let mut j = self.i;
        let digits = |s: &[u8], mut j: usize| {
            while j < s.len() && (s[j].is_ascii_digit() || s[j] == b'.') {
                j += 1;
            }
            j
        };
        let k = digits(self.s, j);
        if k == j {
            return false;
        }
        j = k;
        if j < self.s.len() && (self.s[j] == b'e' || self.s[j] == b'E') {
            let mut e = j + 1;
            if e < self.s.len() && (self.s[e] == b'+' || self.s[e] == b'-') {
                e += 1;
            }
            let k = digits(self.s, e);
            if k > e {
                j = k;
            }
        }
        self.s.get(j) == Some(&b'd') && self.s.get(j + 1) == Some(&b'B')
    }
    fn term(&mut self) -> Result<Node> {
        let mut n = self.unary()?;
        loop {
            if self.eat(b'*') {
                let r = self.unary()?;
                n = Node::Bin(b'*', Box::new(n), Box::new(r));
            } else if self.eat(b'/') {
                let r = self.unary()?;
                n = Node::Bin(b'/', Box::new(n), Box::new(r));
            } else if self.eat(b'%') {
                let r = self.unary()?;
                n = Node::Bin(b'%', Box::new(n), Box::new(r));
            } else {
                return Ok(n);
            }
        }
    }
    fn unary(&mut self) -> Result<Node> {
        if self.eat(b'-') {
            if self.db_literal_ahead() {
                self.neg_db = true;
                return self.power();
            }
            return Ok(Node::Neg(Box::new(self.unary()?)));
        }
        if self.eat(b'+') {
            return self.unary();
        }
        if self.peek() == Some(b'!') && self.s.get(self.i + 1) != Some(&b'=') {
            self.i += 1;
            return Ok(Node::Not(Box::new(self.unary()?)));
        }
        self.power()
    }
    fn power(&mut self) -> Result<Node> {
        let base = self.primary()?;
        if self.eat(b'^') {
            let exp = self.unary()?; // right associative
            return Ok(Node::Bin(b'^', Box::new(base), Box::new(exp)));
        }
        Ok(base)
    }
    fn primary(&mut self) -> Result<Node> {
        match self.peek() {
            None => self.err("unexpected end"),
            Some(b'(') => {
                self.i += 1;
                let n = self.sequence()?;
                if !self.eat(b')') {
                    return self.err("missing ')'");
                }
                Ok(n)
            }
            Some(c) if c.is_ascii_digit() || c == b'.' => self.number(),
            Some(c) if c.is_ascii_alphabetic() || c == b'_' => {
                let start = self.i;
                while self.i < self.s.len() && (self.s[self.i].is_ascii_alphanumeric() || self.s[self.i] == b'_') {
                    self.i += 1;
                }
                let name = std::str::from_utf8(&self.s[start..self.i]).unwrap();
                if self.peek() == Some(b'(') {
                    let Some((f, min, max)) = func_by_name(name) else {
                        return self.err(&format!("unknown function '{name}'"));
                    };
                    self.i += 1;
                    let mut args = Vec::new();
                    if !self.eat(b')') {
                        loop {
                            args.push(self.sequence()?);
                            if self.eat(b',') {
                                continue;
                            }
                            if self.eat(b')') {
                                break;
                            }
                            return self.err("expected ',' or ')'");
                        }
                    }
                    if args.len() < min || args.len() > max {
                        return self.err(&format!("wrong number of arguments for '{name}'"));
                    }
                    return Ok(Node::Call(f, args));
                }
                if let Some(idx) = self.vars.iter().position(|v| *v == name) {
                    return Ok(Node::Var(idx));
                }
                match name {
                    "PI" => Ok(Node::Num(std::f64::consts::PI)),
                    "E" => Ok(Node::Num(std::f64::consts::E)),
                    "PHI" => Ok(Node::Num((1.0 + 5f64.sqrt()) / 2.0)),
                    "NAN" | "nan" => Ok(Node::Num(f64::NAN)),
                    "INF" | "inf" => Ok(Node::Num(f64::INFINITY)),
                    _ => self.err(&format!("unknown variable '{name}'")),
                }
            }
            Some(c) => self.err(&format!("unexpected character '{}'", c as char)),
        }
    }
    fn number(&mut self) -> Result<Node> {
        let start = self.i;
        while self.i < self.s.len() && (self.s[self.i].is_ascii_digit() || self.s[self.i] == b'.') {
            self.i += 1;
        }
        // exponent
        if self.i < self.s.len() && (self.s[self.i] == b'e' || self.s[self.i] == b'E') {
            let mut j = self.i + 1;
            if j < self.s.len() && (self.s[j] == b'+' || self.s[j] == b'-') {
                j += 1;
            }
            if j < self.s.len() && self.s[j].is_ascii_digit() {
                while j < self.s.len() && self.s[j].is_ascii_digit() {
                    j += 1;
                }
                self.i = j;
            }
        }
        let txt = std::str::from_utf8(&self.s[start..self.i]).unwrap();
        let mut v: f64 = match txt.parse() {
            Ok(v) => v,
            Err(_) => return self.err("bad number"),
        };
        // decibels: `6dB` is 10^(6/20)
        let neg_db = std::mem::replace(&mut self.neg_db, false);
        if self.s.get(self.i) == Some(&b'd') && self.s.get(self.i + 1) == Some(&b'B') {
            self.i += 2;
            let db = if neg_db { -v } else { v };
            return Ok(Node::Num(10f64.powf(db / 20.0)));
        }
        // SI postfixes
        if let Some(&c) = self.s.get(self.i) {
            let next_is_ident =
                |s: &[u8], i: usize| s.get(i).map_or(false, |c| c.is_ascii_alphanumeric() || *c == b'_');
            let mul = match c {
                b'k' | b'K' => Some(1e3),
                b'M' => Some(1e6),
                b'G' => Some(1e9),
                b'T' => Some(1e12),
                b'm' => Some(1e-3),
                b'u' => Some(1e-6),
                b'n' => Some(1e-9),
                b'c' => Some(1e-2),
                b'd' => Some(1e-1),
                b'h' => Some(1e2),
                _ => None,
            };
            if let Some(mut m) = mul {
                if self.s.get(self.i + 1) == Some(&b'i') && !next_is_ident(self.s, self.i + 2) {
                    m = match c {
                        b'k' | b'K' => 1024.0,
                        b'M' => 1048576.0,
                        b'G' => 1073741824.0,
                        _ => m,
                    };
                    self.i += 2;
                    v *= m;
                } else if !next_is_ident(self.s, self.i + 1) {
                    self.i += 1;
                    v *= m;
                }
            }
        }
        Ok(Node::Num(v))
    }
}

struct State {
    mem: [f64; 10],
    rng: u64,
}

fn truthy(v: f64) -> bool {
    v != 0.0 && !v.is_nan()
}
fn b(v: bool) -> f64 {
    v as u8 as f64
}

fn eval(n: &Node, vars: &[f64], st: &mut State) -> f64 {
    match n {
        Node::Num(v) => *v,
        Node::Var(i) => vars.get(*i).copied().unwrap_or(f64::NAN),
        Node::Neg(a) => -eval(a, vars, st),
        Node::Not(a) => b(!truthy(eval(a, vars, st))),
        Node::Bin(op, l, r) => {
            let a = eval(l, vars, st);
            match op {
                b'&' => return b(truthy(a) && truthy(eval(r, vars, st))),
                b'|' => return b(truthy(a) || truthy(eval(r, vars, st))),
                _ => {}
            }
            let c = eval(r, vars, st);
            match op {
                b'+' => a + c,
                b'-' => a - c,
                b'*' => a * c,
                b'/' => a / c,
                b'%' => a % c,
                b'^' => a.powf(c),
                b'<' => b(a < c),
                b'>' => b(a > c),
                b'l' => b(a <= c),
                b'g' => b(a >= c),
                b'=' => b(a == c),
                b'!' => b(a != c),
                _ => c, // ';'
            }
        }
        Node::Call(f, args) => {
            use Func::*;
            let a0 = |st: &mut State| eval(&args[0], vars, st);
            match f {
                If => {
                    if truthy(a0(st)) {
                        eval(&args[1], vars, st)
                    } else {
                        args.get(2).map_or(0.0, |e| eval(e, vars, st))
                    }
                }
                IfNot => {
                    if !truthy(a0(st)) {
                        eval(&args[1], vars, st)
                    } else {
                        args.get(2).map_or(0.0, |e| eval(e, vars, st))
                    }
                }
                While => {
                    let mut last = f64::NAN;
                    let mut guard = 0;
                    while truthy(a0(st)) && guard < 1_000_000 {
                        last = eval(&args[1], vars, st);
                        guard += 1;
                    }
                    last
                }
                St => {
                    let idx = a0(st);
                    let v = eval(&args[1], vars, st);
                    if idx >= 0.0 && idx < 10.0 {
                        st.mem[idx as usize] = v;
                    }
                    v
                }
                Ld => {
                    let idx = a0(st);
                    if idx >= 0.0 && idx < 10.0 {
                        st.mem[idx as usize]
                    } else {
                        f64::NAN
                    }
                }
                Random => {
                    let idx = (a0(st).clamp(0.0, 9.0)) as usize;
                    let mut s = st.mem[idx].to_bits() ^ st.rng;
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    st.rng = s;
                    st.mem[idx] = f64::from_bits(s);
                    (s >> 11) as f64 / (1u64 << 53) as f64
                }
                Min => args.iter().map(|e| eval(e, vars, st)).fold(f64::INFINITY, f64::min),
                Max => args.iter().map(|e| eval(e, vars, st)).fold(f64::NEG_INFINITY, f64::max),
                _ => {
                    let x = a0(st);
                    let y = args.get(1).map_or(0.0, |e| eval(e, vars, st));
                    let z = args.get(2).map_or(0.0, |e| eval(e, vars, st));
                    match f {
                        Abs => x.abs(),
                        Floor => x.floor(),
                        Ceil => x.ceil(),
                        Round => x.round(),
                        Trunc => x.trunc(),
                        Sqrt => x.sqrt(),
                        Cbrt => x.cbrt(),
                        Pow => x.powf(y),
                        Exp => x.exp(),
                        Log => x.ln(),
                        Log2 => x.log2(),
                        Log10 => x.log10(),
                        Sin => x.sin(),
                        Cos => x.cos(),
                        Tan => x.tan(),
                        Asin => x.asin(),
                        Acos => x.acos(),
                        Atan => x.atan(),
                        Atan2 => x.atan2(y),
                        Sinh => x.sinh(),
                        Cosh => x.cosh(),
                        Tanh => x.tanh(),
                        Gt => b(x > y),
                        Gte => b(x >= y),
                        Lt => b(x < y),
                        Lte => b(x <= y),
                        Eq => b(x == y),
                        Between => b(x >= y && x <= z),
                        Clip => x.max(y).min(z),
                        Mod => x % y,
                        NotF => b(!truthy(x)),
                        IsNan => b(x.is_nan()),
                        IsInf => b(x.is_infinite()),
                        Hypot => x.hypot(y),
                        Gcd => {
                            let (mut p, mut q) = (x.abs() as i64, y.abs() as i64);
                            while q != 0 {
                                let t = p % q;
                                p = q;
                                q = t;
                            }
                            p as f64
                        }
                        Sgn => {
                            if x > 0.0 {
                                1.0
                            } else if x < 0.0 {
                                -1.0
                            } else {
                                0.0
                            }
                        }
                        Squish => 1.0 / (1.0 + (4.0 * x).exp()),
                        Gauss => (-x * x / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt(),
                        Lerp => x + (y - x) * z,
                        BitAnd => ((x as i64) & (y as i64)) as f64,
                        BitOr => ((x as i64) | (y as i64)) as f64,
                        Print => {
                            eprintln!("{x}");
                            x
                        }
                        _ => f64::NAN,
                    }
                }
            }
        }
    }
}

impl Expr {
    /// Parse `s`. `vars` are the variable names; values are supplied to [`Expr::eval`]
    /// in the same order.
    pub fn parse(s: &str, vars: &[&str]) -> Result<Expr> {
        let mut p = Parser { s: s.as_bytes(), i: 0, vars, neg_db: false };
        let root = p.sequence()?;
        if p.peek().is_some() {
            return p.err("trailing characters");
        }
        Ok(Expr { root, nvars: vars.len() })
    }

    /// Evaluate with the given variable values.
    pub fn eval(&self, values: &[f64]) -> f64 {
        debug_assert!(values.len() >= self.nvars);
        let mut st = State { mem: [0.0; 10], rng: 0x9E3779B97F4A7C15 };
        eval(&self.root, values, &mut st)
    }

    /// Is the expression a plain constant?
    pub fn is_const(&self) -> bool {
        fn c(n: &Node) -> bool {
            match n {
                Node::Num(_) => true,
                Node::Var(_) => false,
                Node::Neg(a) | Node::Not(a) => c(a),
                Node::Bin(_, a, b) => c(a) && c(b),
                Node::Call(f, args) => !matches!(f, Func::Random | Func::Print) && args.iter().all(c),
            }
        }
        c(&self.root)
    }
}

/// Parse and evaluate in one go.
pub fn eval_str(s: &str, vars: &[(&str, f64)]) -> Result<f64> {
    let names: Vec<&str> = vars.iter().map(|v| v.0).collect();
    let values: Vec<f64> = vars.iter().map(|v| v.1).collect();
    Ok(Expr::parse(s, &names)?.eval(&values))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn basics() {
        assert_eq!(eval_str("1+2*3", &[]).unwrap(), 7.0);
        assert_eq!(eval_str("-2^2", &[]).unwrap(), -4.0);
        assert_eq!(eval_str("2^3^2", &[]).unwrap(), 512.0);
        assert_eq!(eval_str("(1+2)*3", &[]).unwrap(), 9.0);
        assert_eq!(eval_str("iw/2", &[("iw", 1920.0)]).unwrap(), 960.0);
        assert_eq!(eval_str("trunc(ih*0.5/2)*2", &[("ih", 1081.0)]).unwrap(), 540.0);
        assert_eq!(eval_str("if(gt(a,b),a,b)", &[("a", 3.0), ("b", 5.0)]).unwrap(), 5.0);
        assert_eq!(eval_str("min(4, 2, 9)", &[]).unwrap(), 2.0);
        assert_eq!(eval_str("2k + 1Ki", &[]).unwrap(), 3024.0);
        // decibel literals, with ffmpeg's rule that a minus sign belongs to the value
        let near = |e: &str, want: f64| {
            let v = eval_str(e, &[]).unwrap();
            assert!((v - want).abs() < 1e-6, "{e} = {v}, expected {want}");
        };
        near("6dB", 1.995262);
        near("-6dB", 0.501187);
        near("- 20dB", 0.1);
        near("1-6dB", 1.501187);
        near("2*-6dB", 1.002374);
        near("-(6dB)", -1.995262);
        near("-6dB^2", 0.251189);
        near("--6dB", -0.501187);
        near("3dB*2", 2.825075);
        assert!(eval_str("-6db", &[]).is_err());
        assert_eq!(eval_str("st(0, 5); ld(0)*2", &[]).unwrap(), 10.0);
        assert_eq!(eval_str("between(5,1,10)*clip(20,0,7)", &[]).unwrap(), 7.0);
        assert_eq!(eval_str("3 > 2 && 1 <= 1", &[]).unwrap(), 1.0);
        assert!((eval_str("sin(PI/2)", &[]).unwrap() - 1.0).abs() < 1e-12);
        assert!(eval_str("foo+1", &[]).is_err());
        assert!(eval_str("1+", &[]).is_err());
        assert_eq!(eval_str("1.5e2", &[]).unwrap(), 150.0);
    }
}
