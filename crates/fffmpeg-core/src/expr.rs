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
    /// A function of the caller (`p(x,y)` of `geq`, `val(ch)` of `aeval`): its index.
    User(usize, Vec<Node>),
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
    /// Functions of the caller: name and number of arguments.
    funcs: &'a [(&'a str, usize)],
    /// The decibel literal being read has a minus sign in front.
    neg_db: bool,
}

/// Decibels to a factor, computed as ffmpeg's result shows: 2^(log2(10) * dB/20), which
/// is not always the same double as 10^(dB/20).
pub fn db_to_gain(db: f64) -> f64 {
    (std::f64::consts::LOG2_10 * (db / 20.0)).exp2()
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
                // ffmpeg reads `2-20dB` as 2 + (-20 dB): the sign goes with the decibels
                if self.db_literal_ahead() {
                    self.i -= 1;
                    let r = self.term()?;
                    n = Node::Bin(b'+', Box::new(n), Box::new(r));
                    continue;
                }
                let r = self.term()?;
                n = Node::Bin(b'-', Box::new(n), Box::new(r));
            } else {
                return Ok(n);
            }
        }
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
    /// Is a number with a `dB` suffix next (`20dB`, `1.5e1dB`)?
    fn db_literal_ahead(&mut self) -> bool {
        self.ws();
        let mut j = self.i;
        let digits = |j: &mut usize, s: &[u8]| {
            let start = *j;
            while *j < s.len() && (s[*j].is_ascii_digit() || s[*j] == b'.') {
                *j += 1;
            }
            *j > start
        };
        if !digits(&mut j, self.s) {
            return false;
        }
        if j < self.s.len() && (self.s[j] == b'e' || self.s[j] == b'E') {
            let mut k = j + 1;
            if k < self.s.len() && (self.s[k] == b'+' || self.s[k] == b'-') {
                k += 1;
            }
            if digits(&mut k, self.s) {
                j = k;
            }
        }
        self.s.get(j) == Some(&b'd') && self.s.get(j + 1) == Some(&b'B')
    }
    fn unary(&mut self) -> Result<Node> {
        if self.eat(b'-') {
            // the sign belongs to the decibels: -20dB is a tenth, not minus ten
            if self.db_literal_ahead() {
                self.neg_db = true;
                let n = self.number();
                self.neg_db = false;
                return n;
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
                    let user = self.funcs.iter().position(|(n, _)| *n == name);
                    let (f, min, max) = match (user, func_by_name(name)) {
                        (Some(u), _) => (Func::Abs, self.funcs[u].1, self.funcs[u].1),
                        (None, Some(f)) => f,
                        (None, None) => return self.err(&format!("unknown function '{name}'")),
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
                    if let Some(u) = user {
                        return Ok(Node::User(u, args));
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
        // decibels: 10^(v/20)
        if self.s.get(self.i) == Some(&b'd')
            && self.s.get(self.i + 1) == Some(&b'B')
            && !self.s.get(self.i + 2).is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_')
        {
            self.i += 2;
            return Ok(Node::Num(db_to_gain(if self.neg_db { -v } else { v })));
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

/// What an expression keeps between evaluations: the variables of `st()` / `ld()` and
/// the random generator. ffmpeg keeps them for the life of the expression, so
/// `st(1, ld(1)+1)` counts across frames.
#[derive(Clone, Debug)]
pub struct ExprState {
    mem: [f64; 10],
    rng: u64,
}

impl Default for ExprState {
    fn default() -> Self {
        ExprState { mem: [0.0; 10], rng: 0x9E3779B97F4A7C15 }
    }
}

impl ExprState {
    pub fn new() -> Self {
        Self::default()
    }
    /// The variable `ld(i)` reads.
    pub fn var(&self, i: usize) -> f64 {
        self.mem.get(i).copied().unwrap_or(f64::NAN)
    }
    pub fn set_var(&mut self, i: usize, v: f64) {
        if let Some(m) = self.mem.get_mut(i) {
            *m = v;
        }
    }
}

/// The caller's functions: index (in the list given to the parser) and arguments.
type UserFn<'a> = &'a mut dyn FnMut(usize, &[f64]) -> f64;

fn truthy(v: f64) -> bool {
    v != 0.0 && !v.is_nan()
}
fn b(v: bool) -> f64 {
    v as u8 as f64
}

struct Ctx<'a, 'b> {
    s: &'a mut ExprState,
    user: Option<UserFn<'b>>,
}

fn eval(n: &Node, vars: &[f64], st: &mut Ctx<'_, '_>) -> f64 {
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
        Node::User(idx, args) => {
            let mut v = [0.0f64; 8];
            let n = args.len().min(8);
            for (slot, a) in v.iter_mut().zip(args.iter()) {
                *slot = eval(a, vars, st);
            }
            match st.user.as_mut() {
                Some(f) => f(*idx, &v[..n]),
                None => f64::NAN,
            }
        }
        Node::Call(f, args) => {
            use Func::*;
            let a0 = |st: &mut Ctx<'_, '_>| eval(&args[0], vars, st);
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
                        st.s.mem[idx as usize] = v;
                    }
                    v
                }
                Ld => {
                    let idx = a0(st);
                    if idx >= 0.0 && idx < 10.0 {
                        st.s.mem[idx as usize]
                    } else {
                        f64::NAN
                    }
                }
                Random => {
                    let idx = (a0(st).clamp(0.0, 9.0)) as usize;
                    let mut s = st.s.mem[idx].to_bits() ^ st.s.rng;
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    st.s.rng = s;
                    st.s.mem[idx] = f64::from_bits(s);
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
        Self::parse_with(s, vars, &[])
    }

    /// Parse `s` with functions of the caller: `funcs` are their names and argument
    /// counts; [`Expr::eval_full`] calls back with the index into this list.
    pub fn parse_with(s: &str, vars: &[&str], funcs: &[(&str, usize)]) -> Result<Expr> {
        let mut p = Parser { s: s.as_bytes(), i: 0, vars, funcs, neg_db: false };
        let root = p.sequence()?;
        if p.peek().is_some() {
            return p.err("trailing characters");
        }
        Ok(Expr { root, nvars: vars.len() })
    }

    /// Evaluate with the given variable values.
    pub fn eval(&self, values: &[f64]) -> f64 {
        debug_assert!(values.len() >= self.nvars);
        let mut st = ExprState::default();
        eval(&self.root, values, &mut Ctx { s: &mut st, user: None })
    }

    /// Evaluate keeping the `st()` variables and the random state in `state`, as
    /// ffmpeg does from one evaluation of an expression to the next.
    pub fn eval_state(&self, values: &[f64], state: &mut ExprState) -> f64 {
        eval(&self.root, values, &mut Ctx { s: state, user: None })
    }

    /// Evaluate with state and with the caller's functions (see [`Expr::parse_with`]).
    pub fn eval_full(&self, values: &[f64], state: &mut ExprState, user: &mut dyn FnMut(usize, &[f64]) -> f64) -> f64 {
        eval(&self.root, values, &mut Ctx { s: state, user: Some(user) })
    }

    /// Is the expression a plain constant?
    pub fn is_const(&self) -> bool {
        fn c(n: &Node) -> bool {
            match n {
                Node::Num(_) => true,
                Node::Var(_) => false,
                Node::Neg(a) | Node::Not(a) => c(a),
                Node::Bin(_, a, b) => c(a) && c(b),
                Node::Call(f, args) => {
                    !matches!(f, Func::Random | Func::Print | Func::St | Func::Ld) && args.iter().all(c)
                }
                Node::User(..) => false,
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
    fn decibels_state_and_user_functions() {
        assert_eq!(eval_str("-20dB", &[]).unwrap(), 0.1);
        // the doubles ffmpeg's volume filter shows for these
        assert_eq!(eval_str("-6dB", &[]).unwrap(), 0.5011872336272724);
        assert_eq!(eval_str("6dB", &[]).unwrap(), 1.9952623149688795);
        assert_eq!(eval_str("-1.5dB", &[]).unwrap(), 0.8413951416451951);
        assert!((eval_str("6dB*2", &[]).unwrap() - 2.0 * 10f64.powf(0.3)).abs() < 1e-12);
        assert!((eval_str("2-20dB", &[]).unwrap() - 2.1).abs() < 1e-12);
        assert_eq!(eval_str("2-20", &[]).unwrap(), -18.0);
        assert_eq!(eval_str("3d", &[]).unwrap(), 0.30000000000000004);
        // st() / ld() survive from one evaluation to the next
        let e = Expr::parse("st(1, ld(1)+x)", &["x"]).unwrap();
        let mut st = ExprState::new();
        assert_eq!(e.eval_state(&[2.0], &mut st), 2.0);
        assert_eq!(e.eval_state(&[3.0], &mut st), 5.0);
        assert_eq!(st.var(1), 5.0);
        assert!(!e.is_const());
        // functions of the caller
        let e = Expr::parse_with("p(X+1, 2)*2 + q()", &["X"], &[("p", 2), ("q", 0)]).unwrap();
        let mut f = |i: usize, a: &[f64]| if i == 0 { a[0] * 10.0 + a[1] } else { 0.5 };
        assert_eq!(e.eval_full(&[3.0], &mut st, &mut f), 84.5);
        assert!(e.eval(&[3.0]).is_nan());
        assert!(Expr::parse_with("p(1)", &[], &[("p", 2)]).is_err());
        assert!(Expr::parse("p(1)", &[]).is_err());
    }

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
        assert_eq!(eval_str("st(0, 5); ld(0)*2", &[]).unwrap(), 10.0);
        assert_eq!(eval_str("between(5,1,10)*clip(20,0,7)", &[]).unwrap(), 7.0);
        assert_eq!(eval_str("3 > 2 && 1 <= 1", &[]).unwrap(), 1.0);
        assert!((eval_str("sin(PI/2)", &[]).unwrap() - 1.0).abs() < 1e-12);
        assert!(eval_str("foo+1", &[]).is_err());
        assert!(eval_str("1+", &[]).is_err());
        assert_eq!(eval_str("1.5e2", &[]).unwrap(), 150.0);
    }
}
