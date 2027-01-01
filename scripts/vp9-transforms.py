#!/usr/bin/env python3
"""Writes crates/fffmpeg-vp9/src/txfm_gen.rs: the one-dimensional transforms of VP9 as straight code.

The steps are those of sections 8.7.1.2 to 8.7.1.8 of the VP9 bitstream specification, carried out on
names instead of numbers: exchanges and permutations cost nothing, and what is known to be zero (the
high frequencies of most blocks) drops out. The forward transforms are the same graphs run backwards
(the transpose), which the specification leaves to the encoder.
"""
import math
import os


def cos64(a):
    return round(16384 * math.cos(a * math.pi / 64))


def sin64(a):
    return round(16384 * math.sin(a * math.pi / 64))


def brev(bits, x):
    return sum((x >> i & 1) << (bits - 1 - i) for i in range(bits))


def dct_steps(n):
    n0, n1, n2, n3 = 1 << n, 1 << (n - 1), 1 << (n - 2), (1 << n) >> 3
    s = [("B", 0, 1, 16, 1)] if n == 2 else dct_steps(n - 1)
    s += [("B", n1 + i, n0 - 1 - i, 32 - brev(5, n1 + i), 0) for i in range(n2)]
    if n >= 3:
        s += [("H", n1 + 4 * i + 2 * j, n1 + 1 + 4 * i + 2 * j, j) for i in range(n3) for j in range(2)]
    if n == 5:
        s += [
            ("B", n0 - n + 3 - n2 * j - 4 * i, n1 + n - 4 + n2 * j + 4 * i, 28 - 16 * i + 56 * j, 1)
            for i in range(2)
            for j in range(2)
        ]
        s += [("H", n1 + n3 * j + i, n1 + n2 - 5 + n3 * j - i, j & 1) for i in range(2) for j in range(4)]
    if n >= 4:
        s += [
            ("B", n0 - n + 2 - i - n2 * j, n1 + n - 3 + i + n2 * j, 24 + 48 * j, 1)
            for i in range(1 + (n == 5))
            for j in range(2)
        ]
        s += [("H", n1 + n2 * j + i, n1 + n2 - 1 + n2 * j - i, j & 1) for i in range(2 * n - 6) for j in range(2)]
    if n >= 3:
        s += [("B", n0 - n3 - 1 - i, n1 + n3 + i, 16, 1) for i in range(n3)]
    return s + [("H", i, n0 - 1 - i, 0) for i in range(n1)]


def dct(n):
    return [("P", [brev(n, i) for i in range(1 << n)])] + dct_steps(n)


def adst_in(n):
    p = [0] * (1 << n)
    for i in range(1 << (n - 1)):
        p[2 * i] = (1 << n) - 1 - 2 * i
        p[2 * i + 1] = 2 * i
    return ("P", p)


def adst_out(n):
    p = []
    for i in range(1 << n):
        if n == 4:
            a, b, c, d = i >> 3 & 1, i >> 2 & 1, i >> 1 & 1, i & 1
            p.append(8 * (d ^ c) + 4 * (c ^ b) + 2 * (b ^ a) + a)
        else:
            a, b, c = i >> 2 & 1, i >> 1 & 1, i & 1
            p.append(4 * (c ^ b) + 2 * (b ^ a) + a)
    return ("P", p)


def adst8():
    s = [adst_in(3)]
    s += [("SB", 2 * i, 1 + 2 * i, 30 - 8 * i, 1) for i in range(4)]
    s += [("SH", i, 4 + i) for i in range(4)]
    s += [("SB", 4 + 3 * i, 5 + i, 24 - 16 * i, 1) for i in range(2)]
    s += [("SH", 4 + i, 6 + i) for i in range(2)]
    s += [("H", i, 2 + i, 0) for i in range(2)]
    s += [("B", 2 + 4 * i, 3 + 4 * i, 16, 1) for i in range(2)]
    return s + [adst_out(3)] + [("N", 1 + 2 * i) for i in range(4)]


def adst16():
    s = [adst_in(4)]
    s += [("SB", 2 * i, 1 + 2 * i, 31 - 4 * i, 1) for i in range(8)]
    s += [("SH", i, 8 + i) for i in range(8)]
    s += [("SB", 8 + 2 * i, 9 + 2 * i, 28 - 16 * i, 1) for i in range(4)]
    s += [("SH", 8 + i, 12 + i) for i in range(4)]
    s += [("H", i, 4 + i, 0) for i in range(4)]
    s += [("SB", 4 + 8 * i + 3 * j, 5 + 8 * i + j, 24 - 16 * j, 1) for i in range(2) for j in range(2)]
    s += [("SH", 4 + 8 * j + i, 6 + 8 * j + i) for i in range(2) for j in range(2)]
    s += [("H", 8 * j + i, 2 + 8 * j + i, 0) for i in range(2) for j in range(2)]
    s += [("B", 2 + 4 * j + 8 * i, 3 + 4 * j + 8 * i, 48 + 64 * (i ^ j), 0) for i in range(2) for j in range(2)]
    return s + [adst_out(4)] + [("N", 1 + 12 * j + 2 * i) for i in range(2) for j in range(2)]


class Code:
    def __init__(self):
        self.lines = []
        self.n = 0

    def let(self, expr):
        self.n += 1
        self.lines.append(f"let t{self.n} = {expr};")
        return f"t{self.n}"

    def dot(self, a, c, b, s):
        """a * c + b * s before rounding"""
        if a is None and b is None:
            return None
        if a is None:
            return self.let(f"{b}.mul({s})")
        if b is None:
            return self.let(f"{a}.mul({c})")
        return self.let(f"L::dot({a}, {c}, {b}, {s})")

    def add(self, a, b, f="add"):
        if b is None:
            return a
        if a is None:
            return b
        return self.let(f"{a}.{f}({b})")

    def sub(self, a, b, f="sub"):
        if b is None:
            return a
        if a is None:
            return self.let(f"{b}.neg()") if f == "sub" else self.let(f"L::wneg({b})")
        return self.let(f"{a}.{f}({b})")

    def round(self, w):
        return None if w is None else self.let(f"L::round({w})")

    def wide(self, a, b, f):
        if a is None and b is None:
            return None
        if b is None:
            return a
        if a is None:
            return b if f == "wadd" else self.let(f"L::wneg({b})")
        return self.let(f"L::{f}({a}, {b})")


def inverse(steps, size, inputs):
    c = Code()
    t = [f"x[{i}]" if i < inputs else None for i in range(size)]
    s = [None] * size
    for step in steps:
        op = step[0]
        if op == "P":
            t = [t[i] for i in step[1]]
        elif op == "N":
            t[step[1]] = c.sub(None, t[step[1]]) if t[step[1]] else None
        elif op in ("B", "SB"):
            _, a, b, angle, flip = step
            x = c.dot(t[a], cos64(angle), t[b], -sin64(angle))
            y = c.dot(t[a], sin64(angle), t[b], cos64(angle))
            if flip:
                x, y = y, x
            if op == "B":
                t[a], t[b] = c.round(x), c.round(y)
            else:
                s[a], s[b] = x, y
        elif op == "SH":
            _, a, b = step
            t[a], t[b] = c.round(c.wide(s[a], s[b], "wadd")), c.round(c.wide(s[a], s[b], "wsub"))
        else:
            _, a, b, flip = step
            if flip:
                a, b = b, a
            t[a], t[b] = c.add(t[a], t[b]), c.sub(t[a], t[b])
    return c, t


def forward(steps, size):
    c = Code()
    t = [f"x[{i}]" for i in range(size)]
    for step in reversed(steps):
        op = step[0]
        if op == "P":
            u = [None] * size
            for i, p in enumerate(step[1]):
                u[p] = t[i]
            t = u
        elif op == "N":
            t[step[1]] = c.sub(None, t[step[1]])
        elif op in ("B", "SB"):
            _, a, b, angle, flip = step
            x, y = (t[b], t[a]) if flip else (t[a], t[b])
            t[a] = c.round(c.dot(x, cos64(angle), y, sin64(angle)))
            t[b] = c.round(c.dot(x, -sin64(angle), y, cos64(angle)))
        elif op == "SH":
            _, a, b = step
            t[a], t[b] = c.add(t[a], t[b]), c.sub(t[a], t[b])
        else:
            _, a, b, flip = step
            if flip:
                a, b = b, a
            t[a], t[b] = c.add(t[a], t[b]), c.sub(t[a], t[b])
    return c, t


def function(name, doc, size, code):
    c, t = code
    out = [f"/// {doc}", "#[inline(always)]", f"pub fn {name}<L: Lane>(x: &mut [L; {size}]) {{"]
    out += ["    " + l for l in c.lines]
    out.append("    *x = [")
    out += [f"        {v}," for v in t]
    out += ["    ];", "}", ""]
    return out


out = [
    "//! One-dimensional transforms, written by `scripts/vp9-transforms.py`: do not edit.",
    "#![allow(clippy::redundant_static_lifetimes)]",
    "use crate::txfm::Lane;",
    "",
]
for n in range(2, 6):
    size = 1 << n
    for inputs in [size >> k for k in range(3) if size >> k >= 4]:
        name = f"idct{size}" + ("" if inputs == size else f"_{inputs}")
        doc = f"Inverse DCT of {size} values (8.7.1.3)" + ("." if inputs == size else f", those from {inputs} on zero.")
        out += function(name, doc, size, inverse(dct(n), size, inputs))
    out += function(f"fdct{size}", f"The transpose of [`idct{size}`].", size, forward(dct(n), size))
for size, steps in [(8, adst8()), (16, adst16())]:
    out += function(f"iadst{size}", f"Inverse ADST of {size} values (8.7.1.{7 if size == 8 else 8}).", size, inverse(steps, size, size))
    out += function(f"fadst{size}", f"The transpose of [`iadst{size}`].", size, forward(steps, size))
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "crates", "fffmpeg-vp9", "src", "txfm_gen.rs")
open(path, "w").write("\n".join(out))
