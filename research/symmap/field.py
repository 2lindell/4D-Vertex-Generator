"""The number field a symmetry's surfaces live in, as one root s for Singular (GUIDE 1.1).

Q(sqrt d) is s with s^2 - d (the package's first fields: sqrt2 for F4, sqrt5 for H4). Q(sqrt2, sqrt5), which ixoic's
elements need (their entries are (a + b sqrt2 + c sqrt5 + d sqrt10) / 4), is one primitive element
s = sqrt2 + sqrt5, with s^4 - 14 s^2 + 9 = 0; then sqrt2 = (s^3 - 11 s) / 6 and sqrt5 = (17 s - s^3) / 6. Singular
factors over it with that minpoly (checked: a quartic wall polynomial of ixoic's sheet 0 in well under a second), and
its solutions are kept where s is the real root s = 3.6503..., not just the positive one (the quartic has two).

    F = field("sqrt2,sqrt5")
    F.to_s(e)      a sympy expression in sqrt2, sqrt5, sqrt10 -> a polynomial in s of degree < deg, exactly
    F.root         s as a sympy number (sqrt(2) + sqrt(5)); F.rootval its float; F.minpoly Singular's text
"""
from __future__ import annotations

import sympy as sp

S = sp.Symbol("s")


class Field:
    def __init__(self, name):
        self.name = name
        parts = [] if name in ("Q", None) else [p.strip() for p in str(name).split(",")]
        self.ds = [int(p.replace("sqrt", "")) for p in parts]
        if not self.ds:
            self.deg, self.root, self.minpoly, self.subs = 1, None, None, {}
        elif len(self.ds) == 1:
            d = self.ds[0]
            self.deg, self.root, self.minpoly = 2, sp.sqrt(d), f"s^2-{d}"
            self.subs = {sp.sqrt(d): S}
        elif sorted(self.ds) == [2, 5]:
            self.deg, self.root, self.minpoly = 4, sp.sqrt(2) + sp.sqrt(5), "s^4-14*s^2+9"
            r2, r5 = (S ** 3 - 11 * S) / 6, (17 * S - S ** 3) / 6
            self.subs = {sp.sqrt(10): r2 * r5, sp.sqrt(2): r2, sp.sqrt(5): r5}
        else:
            raise ValueError(f"field {name}: not set up (add its primitive element here)")
        self.rootval = float(self.root) if self.root is not None else None
        self._min = sp.Poly(sp.sympify(self.minpoly.replace("^", "**"), locals={"s": S}), S) if self.root is not None \
            else None

    def __bool__(self):
        return self.root is not None

    def to_s(self, e):
        """e (sympy, its coefficients in the field written with square roots) as a polynomial in s reduced by the
        minimal polynomial: one form for each value, so equal coefficients compare equal."""
        e = sp.expand(e)
        for r in sorted(self.subs, key=lambda r: -int(r ** 2)):      # (sqrt10 before sqrt2 and sqrt5)
            e = sp.expand(e.subs(r, self.subs[r]))
        if self._min is None or not e.has(S):
            return e
        gens = sorted(e.free_symbols - {S}, key=str)
        P = sp.Poly(e, S, *gens)
        out = 0
        for mon, c in P.terms():
            out += sp.Poly(S ** mon[0], S).rem(self._min).as_expr() * c * sp.Mul(*[g ** k for g, k in zip(gens, mon[1:])])
        return sp.expand(out)

    def from_s(self, e):
        return sp.expand(e.subs(S, self.root)) if self.root is not None else e

    def zero(self, e):
        """e == 0 in the field, exactly."""
        return sp.expand(self.to_s(e)) == 0

    def keep(self, s_value):
        """a solution's s: the field's root (the real one Singular's minpoly means), not a conjugate."""
        return abs(s_value.imag) < 1e-12 and abs(s_value.real - self.rootval) < 1e-9


def field(name) -> Field:
    if isinstance(name, Field):
        return name
    if isinstance(name, int):
        return Field(f"sqrt{name}")
    return Field(name)
